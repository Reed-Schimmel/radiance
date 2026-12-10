/* Derived from libr4d/r4d_gdn_chunk_scan_k128_v128_c64_bf16.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_gdn: the gated-delta-net chunked scan, gfx1201 WMMA. Entry point
// r2d_gdn_chunk_scan_k128_v128_c64_bf16 -- head_k 128, head_v 128, chunk 64, bf16 in.
// Used by prefill and chunked prefill; decode uses the recurrent update kernel. Replaces FLA's
// recompute_w_u_fwd + chunk_gated_delta_rule_fwd_h + chunk_fwd_o: the recurrent state stays in
// WMMA accumulators across the chunk loop, so h / w / u / v_new never touch HBM.
//
// Invariant: every decay factor formed is <= 1. The intra-chunk gate span reaches 558 nats on
// real Qwen3.8 prefill activations, so splitting the exponent about a per-chunk reference c
// (e^{g_i-c} * e^{c-g_j}) overflows fp32 on one side and underflows on the other for any c.
// e^{g_i-g_j} (j <= i) and e^{g_last-g_j} stay in (0, 1].
//
//   ge[j]=e^{g_j}   gg[j]=g_j   gs[j]=e^{g_last-g_j}
//   U  = K@S            W  = beta*(V - ge*U)      V' = A@W          (undecayed)
//   P  = Q@K^T          sA = scale*e^{g_i-g_j}*tril(P)
//   O  = scale*ge*(Q@S) + sA@V'
//   S  = e^{g_last}*S + V'^T@(gs*K)
// A is FLA's solve_tril output (decay folded in), so no decay enters W or V'. The (i,j) weight
// is applied per element in the score step (eight __expf per tile), and the state's
// e^{g_last-g_j} is applied to K, which is otherwise dead by then. V' stays undecayed because its
// consumers need different references (e^{g_i-g_j} for the output, e^{g_last-g_j} for the state),
// and serving both from one scaling would need the unsafe split.
#include <hip/hip_runtime.h>
#include <algorithm>
#include "r2d.h"
#include "r2d_common.h"
#include "r2d_gdn_args.h"
#include "r2d_gdn_wmma.h"
// Barriers are lds_barrier(): __syncthreads() fences all address spaces, so the barrier after the
// global O store would wait on s_wait_storecnt_dscnt 0x0.
//
// ---- gfx1151 port notes ---------------------------------------------------------------------
// r2d_gdn_wmma.h carries the fragment layer, so the *gathers* port by themselves: rowP/rowG lose
// libr4d's `4*(lane>>4)` k term and fragP reads the lane's whole 16-wide k run. What does NOT port
// is every accumulator write-out: on gfx11 element e is D[2e + (lane>>4)][lane & 15], not
// D[8*(lane>>4) + e][lane & 15], so
//
//   * a transposed stage (s.S, s.A's score tile, s.W, s.D's V') keeps libr4d's destination and
//     takes its eight values from accPackX(), after scaling them per element -- the two halves of
//     the wave own different rows, so nothing can be scaled after the exchange;
//   * O needs nothing: its hardware row is the v dim, so accPackX()'s eight consecutive rows are
//     eight consecutive v of one token -- the contiguous HBM direction -- and both O loops, the
//     per-lane scale and the store stay exactly as libr4d wrote them.
// The per-lane state (St[]) is the one place the wider fragment scatters: a lane's eight k values
// are two apart, so h0/ht go through an f32 LDS tile (see SF) rather than straight to HBM.

// libr4d's rounding helpers (r4d_gdn_wmma.h) -- f2bf / f2bf2 / bf2f -- are r2d_gdn_wmma.h's
// (included above): f2bf is round-half-AWAY, one add, so the bf16 stages keep libr4d's bits.
// gfx1151 has no v_cvt_pk_bf16_f32 either.

// One accumulator stage: the eight elements accPackX() assembles, as two 8-byte stores (every
// buffer here is only 8-byte aligned, so a 16-byte store would be misaligned on odd rows).
// accPackX() packs with r2d::pk_bf16's round-to-nearest-even, as accPack() does, where libr4d's
// f2bf4 rounds half away; the two differ only on an exact bf16 tie. It is accPack()'s values
// without its ds_bpermute exchange and per-pack branches (see r2d_gdn_wmma.h). Both operand
// shapes are offered so a call site reads the same whether it holds a v8f or a float[8].
__device__ __forceinline__ uint4 accPk(v8f v, int lane) {
  union { v8f f; float s[8]; } u;
  u.f = v;
  return accPackX(u.s, lane);
}
__device__ __forceinline__ void accSt(unsigned short* dst, v8f v, int lane) {
  const uint4 w = accPk(v, lane);
  *(uint2*)dst       = make_uint2(w.x, w.y);
  *(uint2*)(dst + 4) = make_uint2(w.z, w.w);
}
__device__ __forceinline__ void accSt(unsigned short* dst, const float v[8], int lane) {
  const uint4 w = accPackX(v, lane);
  *(uint2*)dst       = make_uint2(w.x, w.y);
  *(uint2*)(dst + 4) = make_uint2(w.z, w.w);
}

#define BT   64
#define KD  128
#define VD  128
#define BV   64                 // V per workgroup; also halves the Q@K^T redundancy
// Row pitches are multiples of 8 shorts (16 B) because r2d_gdn_wmma.h's fragP reads a lane's whole
// 16-wide k run as two 16-byte LDS loads. They used KP = 132 / AP = 68 on gfx12, where a fragment is
// two 8-byte reads 16 bytes apart and 8-byte alignment suffices; on gfx1151 a buffer whose pitch is
// 136 B or 264 B puts every odd row 8 bytes off a 16-byte boundary, and a misaligned ds_load_b128
// returns garbage -- silently, and only for some register allocations (measured: infs in a
// trailing partial chunk with the gfx12 pitches, none with these).
#define KP  136                 // row pitch of the [.][KD] buffers, in shorts (272 B)
#define AP   72                 // row pitch of the [.][BT] buffers, in shorts (144 B)
#define WP  AP
// Waves per workgroup. The [4 token][4 v] tile grid is fixed by BT and BV, so 8 waves carry two
// tiles each.
#define NW    8
#define NTHR (NW * 32)
#define NTV   2                 // n tiles per wave in the main / V' / O loops
// A wave's slice of the 8 k-tile x 4 v-tile state grid is 2 x 2.
#define SKT   2
#define SVT   2
#define NST (SKT * SVT)         // state tiles per wave

// gfx1151 register plan. libr4d's plan (state, k/v prefetch, six main-loop accumulators) fits
// gfx12's 4-VGPR fragment; ported as is, with gfx11's 8-VGPR fragment, every instantiation sat at
// 256 VGPRs with 357-379 spilled (1.3 KB of scratch a lane: loop-invariant LDS addresses -- fragT's
// sixteen per-row addresses for the transposed K above all -- hoisted out of the chunk loop and
// reloaded inside it), and ~100 us a chunk. Measured on gfx1151 (kbench, M=512, the two fixture
// head counts: 820 / 493 us before, 155 / 118 after), what replaced it:
//   * the state update reads gs*K from a transposed copy, s.KT, written by the pass that used to
//     scale K in place, so every fragment in the kernel is a fragP. s.KT shares storage with the
//     bf16 state s.S, whose last reader (the main loop) retires at barrier (2); the state is
//     restaged at the top of the next chunk, after barrier (4) has retired the s.KT reads, so the
//     alias costs no barrier.
//   * every per-lane LDS address is one base plus immediates (a wave-uniform term goes in the
//     base, never in a per-element index), so nothing is left for LICM to hoist.
//   * no divergent branch on the chunk path: the accumulator write-outs use accPackX() (accPack()
//     lowers to ds_bpermute + an LDS wait + a branch per pack), the score mask is a select after
//     the exp, and the prefetch's zero fill is a select at consumption (-12% together).
//   * the triangular work stops at the diagonal (P^T tiles, V' and O += sA@V' k steps): 544
//     WMMAs a chunk instead of 640, and the kernel is WMMA-throughput bound now (dropping P^T
//     entirely saved its full share).
//   * the first q fragments and the V' A fragments are issued ahead of the barrier that precedes
//     their loop, so the first WMMAs do not wait out an HBM round trip (-13% / -4%).
//   * h0 / ht pass through LDS (see SF): with element-wise HBM access the state traffic was ~45%
//     of a one-chunk call.
// The result is 239-248 VGPRs, no spills, with ROCm 7.2.3 and 7.2.4. The margin is not wide: the
// main loop with its P^T count fixed (one all-tiles body instead of the three below) spills ~150.
// 16 waves of one tile each (<= 192 VGPRs, so two workgroups per WGP still fit) is ~12% slower.
struct Smem {
  unsigned short k[BT][KP];     // A: K   /  B: K^T for P=Q@K^T
  unsigned short A[BT][AP];     // B-source for sA (written as [i][j])
  union {
    unsigned short S[BV][KP];   // B: state, V-major (matches FLA's [V,K] layout); main loop only
    unsigned short KT[KD][AP];  // A: gs*K, transposed ([k][token]); state update only
  };
  unsigned short W[BV][WP];     // B: W (transposed)
  unsigned short D[BV][AP];     // staged V as [token][v]; then V' as [v][token].
                                // V dies in the W update; V' is written after barrier (2).
  float ge[BT], gv[BT], gg[BT], bt[BT];   // gv = gs, gg = raw g
};

// Choices measured against their alternatives on gfx1201, kept so they are not undone:
//   - LDS rows in the main loop are opaque 32-bit byte offsets (fragO), global q / A fragments a
//     32-bit offset off a uniform base (fragGo).
//   - k and v are staged eight shorts per lane (global_load_b128), issued as a block before the
//     main loop: interleaving them into it is ~5% slower.
//   - Every bf16 pack rounds (f2bf2 / accPackX). Truncating W, sA and V' is ~2% faster but
//     roughly triples the fp64-oracle error, since they feed the recurrence.
// And on gfx1151: prefetching the gates (g, beta, g_last) with k / v, and sched_barrier fences
// in the main loop, measured neutral; more q fragments ahead of barrier (1) than QP spill.
// Byte offset, from the base of the shared block, of the fragment row this lane reads out of
// buf[base + (lane&15)][...]. r2d_gdn_wmma.h's rowO is libr4d's ROWO without the `4*hi` k term:
// on gfx1151 the half-wave no longer selects which quarter of the k run a lane holds.
#define ROWO(buf, pitch, base) \
  rowO((unsigned)((const char*)&(buf)[0][0] - (const char*)&s), (pitch), (base), lane)

// SDT is the state cache's element type (0 = fp32, 1 = fp16) and nothing else; all arithmetic is
// fp32. The cache is shared with the recurrent update (whose time is the state traffic, so it
// favours fp16) and allocated from vLLM's --mamba-ssm-cache-dtype, so both kernels must agree.
template <int SDT> struct cs_state { using T = float; };
template <> struct cs_state<1>     { using T = _Float16; };

// H0 / HT: whether the optional initial and final state operands are present (template parameters,
// so the common both-present form has no runtime test). As in libref, no initial state starts from
// zero and no final state stores nothing.
template <int SDT, bool H0 = true, bool HT = true>
__global__ __launch_bounds__(NTHR) void r2d_gdn_chunk_scan_kernel(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v, const unsigned short* __restrict__ Amat,
    const float* __restrict__ gcs, const float* __restrict__ beta,
    const typename cs_state<SDT>::T* __restrict__ h0, unsigned short* __restrict__ o,
    typename cs_state<SDT>::T* __restrict__ ht, const int* __restrict__ cu,
    const int* __restrict__ sidx, long sidx_stride, long st_slot, long st_head,
    int H, int Hg, float scale)
{
  __shared__ Smem s;
  const int bv = blockIdx.x, hv = blockIdx.y, nq = blockIdx.z;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int hq = hv / (H / Hg), v0 = bv * BV;
  const int tb = cu[nq], te = cu[nq + 1];
  // The state slot comes from the cache manager (sidx), not the batch position; without sidx the
  // kernel uses state[nq], valid only while slots match batch order. A row may name several slots
  // (speculative decode adds scratch slots); column 0 is the state and the only one used here.
  const long si = sidx ? (long)sidx[(size_t)nq * sidx_stride] : (long)nq;
  if (si < 0) return;                                        // a padded row owns no state
  const size_t st_base = (size_t)si * st_slot + (size_t)hv * st_head;
  const int nchunk = (te - tb + BT - 1) / BT;
  const int lo = lane & 15, hi = lane >> 4;

  // [BT][BV]: 2 tiles/wave. The token tile mt sets the wave's share of the triangular work (P^T,
  // V', O += sA@V' all stop at the diagonal), so waves w and w+4 -- likely one SIMD -- pair
  // mt with 3 - mt, and the n-tile pair is chosen to even out the P^T tiles (3, 2, 3, 2).
  const int mt = (w >> 1) ^ (w >> 2), ntb = ((w ^ (w >> 2)) & 1) * 2;
  // The state accumulator is held transposed, C[m=k-dim][n=v]. A and B fragments share a lane
  // layout, so swapping the state update's operands is free, and k-dim becomes the per-lane
  // contiguous axis: the per-chunk writeback to s.S is four 8-short stores instead of 32 scalar.
  const int kt0 = (w >> 1) * 2, vt0 = (w & 1) * 2;           // 2 x 2

#define PFW 8                   // shorts staged per lane per step
#define NKB (BT * KD / (NTHR * PFW))
#define NVB (BT * BV / (NTHR * PFW))
  uint4 kb[NKB], vb[NVB];
  // Staging index, split into a wave-uniform row and a loop-invariant lane column. As
  // `i = tid*4 + u*NTHR*4; r = i>>7` the row looks divergent to LLVM and each load costs ~13
  // instructions of 64-bit address math; readfirstlane makes the row provably uniform (SALU).
  // Identities (exact, since u*NTHR*8 is a multiple of both 128 and 64):
  //   k: r = 2*(tid>>5) + kh + KRU*u   c = (tid*8) & 127   kh = (tid>>4) & 1
  //   v: r = 4*(tid>>5) + vh + VRU*u   c = (tid*8) & 63    vh = (tid>>3) & 3
  const int wu = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int kc = (tid * PFW) & (KD - 1), vc = (tid * PFW) & (BV - 1);
  const int kr0 = 2 * wu + ((tid >> 4) & 1), vr0 = 4 * wu + ((tid >> 3) & 3);
#define KRU (2 * NW)
#define VRU (4 * NW)
  // Do not change: staged rows past the chunk end are zeroed, not clamped to the last live row
  // (~4% faster). A clamp looks harmless (beta and gv are 0 there, the tril mask drops padding j,
  // the O store is guarded), yet with it any prompt whose trailing chunk is not a multiple of 16
  // tokens returns one repeated token. Zeroing k alone fixes it, so the leak is through some
  // consumer of s.k whose path is not yet understood.
  // The load itself is clamped (pnv >= 1 wherever this runs) and the zero selected when the
  // staging store consumes it (PFSEL, against that chunk's nval): straight-line code, and a select
  // at issue would make the prefetch wait for its own loads.
#define PFSTORE(dst, val)                                                            \
  do {                                                                               \
    unsigned short* dp_ = (dst);                                                     \
    *(uint2*)dp_ = make_uint2((val).x, (val).y);                                      \
    *(uint2*)(dp_ + 4) = make_uint2((val).z, (val).w);                                \
  } while (0)
#define PFSEL(r, val)                                                                \
  make_uint4((r) < nval ? (val).x : 0u, (r) < nval ? (val).y : 0u,                   \
             (r) < nval ? (val).z : 0u, (r) < nval ? (val).w : 0u)
#define PREFETCH(CH)                                                                 \
  {                                                                                  \
    const int pc0 = tb + (CH) * BT, pnv = min(BT, te - pc0);                         \
    const unsigned short* kb_ = k + ((size_t)pc0 * Hg + hq) * KD;                   \
    const unsigned short* vb_ = v + ((size_t)pc0 * H + hv) * VD + v0;               \
    _Pragma("unroll") for (int u = 0; u < NKB; ++u) {                                \
      const int r = kr0 + KRU * u, rc = min(r, pnv - 1);                             \
      kb[u] = *(const uint4*)(kb_ + (unsigned)(rc * (Hg * KD)) + kc);                \
    }                                                                                \
    _Pragma("unroll") for (int u = 0; u < NVB; ++u) {                                \
      const int r = vr0 + VRU * u, rc = min(r, pnv - 1);                             \
      vb[u] = *(const uint4*)(vb_ + (unsigned)(rc * (H * VD)) + vc);                 \
    }                                                                                \
  }

  v8f St[NST];                  // state: SKT k-tiles x SVT v-tiles
#define KT(t) (kt0 + (t) / SVT)
#define VT(t) (vt0 + (t) % SVT)
// State element e is v = VT*16 + lo, k = KT*16 + 2e + hi on gfx1151 (NOT 8*hi + e): a lane's eight
// values are two apart in the [v][k] state. Read straight from HBM that is 32 scalar loads a lane,
// each wave load touching sixteen rows for 8 bytes apiece; at one or two chunks the state traffic
// is half the kernel. So h0 and ht pass through LDS (free before the chunk loop and after barrier
// (4)) as an f32 [v][k] tile: coalesced 16-byte global accesses on one side, the accumulator
// layout on the other (pitch FP: lanes lo / hi land on banks 4*lo + hi, no conflict).
#define FP (KD + 4)
  static_assert(sizeof(Smem) >= sizeof(float) * BV * FP, "the f32 state tile overlays Smem");
  float (*const F)[FP] = reinterpret_cast<float (*)[FP]>(&s);
#define SF(t, e) F[VT(t) * 16 + lo][KT(t) * 16 + 2 * (e) + hi]
  if constexpr (!H0) {
#pragma unroll
    for (int t = 0; t < NST; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e) St[t][e] = 0.0f;
  } else {
    const typename cs_state<SDT>::T* p = h0 + st_base + (size_t)v0 * KD;
    if constexpr (SDT == 0) {             // a row is 32 float4: wave wu takes rows wu + NW*u
      float4 r[BV / NW];
#pragma unroll
      for (int u = 0; u < BV / NW; ++u) r[u] = *(const float4*)(p + (wu + NW * u) * KD + lane * 4);
#pragma unroll
      for (int u = 0; u < BV / NW; ++u) *(float4*)&F[wu + NW * u][lane * 4] = r[u];
    } else {                              // a row is 16 x 8 halves: rows tid/16 + (NTHR/16)*u
      const int r0 = tid >> 4, c = (tid & 15) * 8;
      uint4 r[BV * 16 / NTHR];
#pragma unroll
      for (int u = 0; u < BV * 16 / NTHR; ++u)
        r[u] = *(const uint4*)(p + (r0 + (NTHR / 16) * u) * KD + c);
#pragma unroll
      for (int u = 0; u < BV * 16 / NTHR; ++u) {
        union { uint4 w; _Float16 h[8]; } x;
        x.w = r[u];
        float* d = &F[r0 + (NTHR / 16) * u][c];
        *(float4*)d       = make_float4(x.h[0], x.h[1], x.h[2], x.h[3]);
        *(float4*)(d + 4) = make_float4(x.h[4], x.h[5], x.h[6], x.h[7]);
      }
    }
    lds_barrier();
#pragma unroll
    for (int t = 0; t < NST; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e) St[t][e] = SF(t, e);
    lds_barrier();                        // the chunk loop's staging overwrites the tile
  }
  if (nchunk > 0) PREFETCH(0);

  const char* const sbase = (const char*)&s;
  // scale goes inside the score exponent, exp(g_i + log(scale) - g_j), saving eight multiplies
  // per tile.
  const float lgs = __logf(scale);
  for (int ci = 0; ci < nchunk; ++ci) {
    const int c0 = tb + ci * BT, nval = min(BT, te - c0);
    const int lim = nval - 1;
    const unsigned short* qg = q + ((size_t)c0 * Hg + hq) * KD;
    const unsigned short* ag = Amat + ((size_t)c0 * H + hv) * BT;
    const size_t qrs = (size_t)Hg * KD, ars = (size_t)H * BT;
    const float gl = gcs[(size_t)(c0 + lim) * H + hv];

    // Issued before the staging stores so the LDS writes cover their latency. Only waves 0-1
    // (tid < BT) run this; the others wait at (1).
    float ggr = 0.f, btr = 0.f;
    if (tid < BT) {
      bool ok = tid < nval;
      ggr = ok ? gcs[(size_t)(c0 + tid) * H + hv] : 0.f;
      btr = ok ? beta[(size_t)(c0 + tid) * H + hv] : 0.f;
    }
    // The main loop's first QP q fragments, issued ahead of the staging and barrier (1) so the
    // first WMMAs do not wait out a full HBM round trip.
#define QP 4
    const unsigned qo = rowGo((unsigned)qrs, mt * 16, lim, lane);
    v16bf aq0[QP];
#pragma unroll
    for (int sk = 0; sk < QP; ++sk) aq0[sk] = fragGo(qg, qo + sk * 16);
    // The bf16 state for this chunk's U and O. s.S aliases s.KT, whose last reads (the previous
    // chunk's state update) retired at barrier (4).
#pragma unroll
    for (int t = 0; t < NST; ++t)
      accSt(&s.S[VT(t) * 16 + lo][KT(t) * 16 + 8 * hi], St[t], lane);
    { // consume the previous iteration's prefetch, issued a whole chunk of compute ago
#pragma unroll
      for (int u = 0; u < NKB; ++u) PFSTORE(&s.k[kr0 + KRU * u][kc], PFSEL(kr0 + KRU * u, kb[u]));
#pragma unroll
      for (int u = 0; u < NVB; ++u) PFSTORE(&s.D[vr0 + VRU * u][vc], PFSEL(vr0 + VRU * u, vb[u]));
    }
    if (tid < BT) {
      bool ok = tid < nval;
      s.bt[tid] = btr;
      s.ge[tid] = __expf(ggr);
      // g is a within-chunk cumsum of log-sigmoid gates, so it is non-increasing and gl is its
      // minimum: gl - ggr <= 0, and gs underflowing to 0 is correct.
      // A padding row gets gl, not 0: it is scored against live j with very negative g_j, and
      // g_i = 0 would give exp(+400) = inf in s.A. With gl (the chunk minimum) the exponent
      // stays in (0, scale]. The row is discarded anyway (O store is guarded).
      s.gg[tid] = ok ? ggr : gl;
      s.gv[tid] = ok ? __expf(gl - ggr) : 0.f;                           // gs
    }
    lds_barrier();                                           // (1)
    if (ci + 1 < nchunk) PREFETCH(ci + 1);   // issue only; consumed next iteration

    // ---- U = K@S, O^T = S@Q^T and P^T = K@Q^T share the q and k fragments.
    // P^T tiles above the diagonal are skipped (sA masks them). On gfx12 that was 2.4% slower --
    // some wave still carries two tiles, so the barrier arrival does not move -- but here the
    // kernel is throughput bound with two workgroups per WGP, so the WMMAs saved are time saved.
    v8f O[NTV], u[NTV], p[NTV];
#pragma unroll
    for (int i = 0; i < NTV; ++i) { O[i] = (v8f){}; u[i] = (v8f){}; p[i] = (v8f){}; }
    {
      const char* sb = sbase;
      // The two n tiles are 16 rows apart, so one base per buffer serves both (an immediate).
      unsigned okm = ROWO(s.k, KP, mt * 16), oSn = ROWO(s.S, KP, ntb * 16),
               okn = ROWO(s.k, KP, ntb * 16);
      LDSOPAQUE(okm); LDSOPAQUE(oSn); LDSOPAQUE(okn);
#define pSnf(i, ko) fragO(sb, oSn + ((i) * 16 * KP + (ko)) * 2u)
#define pkmf(ko)    fragO(sb, okm + (ko) * 2u)
#define pknf(i, ko) fragO(sb, okn + ((i) * 16 * KP + (ko)) * 2u)
#define pqf(ko) ((ko) / 16 < QP ? aq0[min((ko) / 16, QP - 1)] : fragGo(qg, qo + (ko)))
      // P^T tile ntb+i is wholly above the diagonal (masked in sA) when ntb + i > mt: only the
      // first np tiles are computed. np is wave-uniform, so each count gets its own loop.
      auto mainloop = [&](auto npc) {
        constexpr int NP = decltype(npc)::value;
#pragma unroll
        for (int sk = 0; sk < KD / 16; ++sk) {
          const int ko = sk * 16;
          v16bf ak = pkmf(ko), aq = pqf(ko);
#pragma unroll
          for (int i = 0; i < NTV; ++i) {
            v16bf b = pSnf(i, ko);
            u[i] = mma(ak, b, u[i]);                     // U: m = token, n = v-tile
            O[i] = mma(b, aq, O[i]);                     // O^T: m = v-tile, n = token-tile
            if (i < NP) p[i] = mma(pknf(i, ko), aq, p[i]);   // P^T: m = j
          }
        }
      };
      const int np = __builtin_amdgcn_readfirstlane(min(max(mt - ntb + 1, 0), NTV));
      if (np == NTV)  mainloop(std::integral_constant<int, NTV>{});
      else if (np)    mainloop(std::integral_constant<int, 1>{});
      else            mainloop(std::integral_constant<int, 0>{});
    }
    {
      // O's hardware row is the v dim and its column the token, which is the one place gfx1151 and
      // gfx12 agree: accPackX()'s eight consecutive rows are eight consecutive v of one token, so
      // this is libr4d's scale and store unchanged (a lane's token is mt*16 + lo).
      float g = scale * s.ge[mt * 16 + lo];             // token index is constant per lane
#pragma unroll
      for (int i = 0; i < NTV; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) O[i][e] *= g;
    }
    // The V' loop's A fragments come from HBM/L2: issued here, their latency is covered by the
    // W / sA epilogue and barrier (2) instead of stalling the first V' WMMA.
    v16bf af[BT / 16];
    {
      const unsigned ao = rowGo((unsigned)ars, mt * 16, lim, lane);
#pragma unroll
      for (int sk = 0; sk < BT / 16; ++sk) af[sk] = fragGo(ag, ao + sk * 16);
    }
    // W = beta * (V - ge*U)   (beta folded here: (A*beta_col)@W == A@(beta_row*W))
    {
      // Element e is token mt*16 + 2e + hi: one row pointer per lane, e and i are immediates.
      const unsigned short* dv = &s.D[mt * 16 + hi][ntb * 16 + lo];
      const float* bp = &s.bt[mt * 16 + hi];
      const float* gp = &s.ge[mt * 16 + hi];
      float wa[NTV][8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {           // beta / ge read once for both tiles
        const float f = bp[2 * e], g = gp[2 * e];
#pragma unroll
        for (int i = 0; i < NTV; ++i)
          wa[i][e] = f * (bf2f(dv[2 * e * AP + i * 16]) - g * u[i][e]);
      }
#pragma unroll
      for (int i = 0; i < NTV; ++i)
        accSt(&s.W[(ntb + i) * 16 + lo][mt * 16 + 8 * hi], wa[i], lane);
    }
    // sA = scale * e^{g_i-g_j} * tril(P). Row ii is constant per lane and the eight g_j are
    // uniform per 16 lanes: eight broadcast LDS reads, v_sub and v_exp per tile (log(scale) is
    // in the exponent). Where kept, g_i - g_j <= 0, so the exp cannot overflow.
    // gfx1151: element e is the key (ntb+i)*16 + 2e + hi, so j and its mask are per element; the
    // 16 consecutive keys of the row are reassembled by accPackX().
    {
      const int ii = mt * 16 + lo;
      const float gis = s.gg[ii] + lgs;
      const float* gj = &s.gg[ntb * 16 + hi];
#pragma unroll
      for (int i = 0; i < NTV; ++i) {
        // The exp is taken for every element and the mask applied as a select after it: written
        // as one conditional expression it lowers to a divergent branch around each LDS read
        // and exp. Above the diagonal the exponent may overflow; the select discards it.
        float a[8], x[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          x[e] = p[i][e] * __expf(gis - gj[i * 16 + 2 * e]);
          asm volatile("" : "+v"(x[e]));      // keeps MachineSink from re-forming the branch
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int j = (ntb + i) * 16 + 2 * e + hi;
          a[e] = (j <= ii) ? x[e] : 0.f;
        }
        accSt(&s.A[ii][(ntb + i) * 16 + 8 * hi], a, lane);
      }
    }
    lds_barrier();                                           // (2)

    // ---- V' = gv * (A @ W)  -> D (transposed store is one contiguous pair of dwords)
    {
      v8f d[NTV];
#pragma unroll
      for (int i = 0; i < NTV; ++i) d[i] = (v8f){};
      const unsigned short* pwn = rowP(&s.W[0][0], WP, ntb * 16, lane);
#define pwnf(i, ko) fragP(pwn + (i) * 16 * WP + (ko))
#pragma unroll
      for (int sk = 0; sk < BT / 16; ++sk) {
        if (sk <= mt) {                       // A is lower triangular: A[mt][sk > mt] = 0
          const int ko = sk * 16;
#pragma unroll
          for (int i = 0; i < NTV; ++i) d[i] = mma(af[sk], pwnf(i, ko), d[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < NTV; ++i)
        accSt(&s.D[(ntb + i) * 16 + lo][mt * 16 + 8 * hi], d[i], lane);
    }
    // KT = (gs * K)^T, for the state's V'^T @ K: (diag(gs) V')^T K == V'^T (diag(gs) K). All raw-K
    // reads (U, P) and s.S reads retired before barrier (2); barrier (3) publishes KT. A lane
    // takes a token pair and eight k: two 16-byte row reads, eight dword stores of a [k] row
    // (32 lanes, 32 consecutive dwords: no bank conflict). Same rounding as the old in-place
    // scale: one f2bf of bf16(k) * gs per element.
    {
      const int t0 = 2 * lane;
      const float f0 = s.gv[t0], f1 = s.gv[t0 + 1];
#pragma unroll
      for (int it = 0; it < KD / (8 * NW); ++it) {
        const int c = (it * NW + wu) * 8;
        const uint4 a = *(const uint4*)&s.k[t0][c], b = *(const uint4*)&s.k[t0 + 1][c];
        const unsigned av[4] = { a.x, a.y, a.z, a.w }, bw[4] = { b.x, b.y, b.z, b.w };
        unsigned* kt = (unsigned*)&s.KT[c][t0];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const float a0 = __builtin_bit_cast(float, av[h] << 16);
          const float a1 = __builtin_bit_cast(float, av[h] & 0xffff0000u);
          const float b0 = __builtin_bit_cast(float, bw[h] << 16);
          const float b1 = __builtin_bit_cast(float, bw[h] & 0xffff0000u);
          kt[(2 * h) * (AP / 2)]     = f2bf2(a0 * f0, b0 * f1);
          kt[(2 * h + 1) * (AP / 2)] = f2bf2(a1 * f0, b1 * f1);
        }
      }
    }
    lds_barrier();                                           // (3)

    // ---- O += sA @ V' ; store.  V' also feeds the state update, unchanged.
    {
      const unsigned short* pA = rowP(&s.A[0][0], AP, mt * 16, lane);
      const unsigned short* pdn = rowP(&s.D[0][0], AP, ntb * 16, lane);
#define pAf(ko)     fragP(pA + (ko))
#define pdnf(i, ko) fragP(pdn + (i) * 16 * AP + (ko))
#pragma unroll
      for (int sk = 0; sk < BT / 16; ++sk) {
        if (sk <= mt) {                       // sA is masked to j <= i
          const int ko = sk * 16;
          v16bf b = pAf(ko);
#pragma unroll
          for (int i = 0; i < NTV; ++i) O[i] = mma(pdnf(i, ko), b, O[i]);
        }
      }
    }
    {
      // The half-wave exchange accPackX() does is a wave-wide lane operation (v_permlanex16), so it is
      // taken for the whole wave and only the stores are guarded. A trailing partial chunk leaves
      // lanes without a token, and a lane op under a divergent exec mask reads an inactive partner:
      // measured as infinities in exactly those lanes' rows (see the pitch note above).
      const int tok = mt * 16 + lo;
      uint4 w[NTV];
#pragma unroll
      for (int i = 0; i < NTV; ++i) w[i] = accPk(O[i], lane);
      if (tok < nval) {
        // O's eight packed values are eight consecutive v of row tok (see the scale above).
        unsigned short* op = o + ((size_t)(c0 + tok) * H + hv) * VD + v0;
#pragma unroll
        for (int i = 0; i < NTV; ++i)
          *(uint4*)(op + (ntb + i) * 16 + 8 * hi) = w[i];
      }
    }

    // ---- S = e^{gl} * S + V'^T @ (gs*K)   (A = KT rows, B = V' rows: both k-contiguous)
    {
      const float ec = __expf(gl);            // gl <= 0: no lam, the decay is already on K
#pragma unroll
      for (int t = 0; t < NST; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) St[t][e] *= ec;
      const unsigned short* pvn = rowP(&s.D[0][0], AP, vt0 * 16, lane);
      const unsigned short* pkt = rowP(&s.KT[0][0], AP, kt0 * 16, lane);
#pragma unroll
      for (int sk = 0; sk < BT / 16; ++sk) {
        v16bf bv[SVT];
#pragma unroll
        for (int j = 0; j < SVT; ++j) bv[j] = fragP(pvn + j * 16 * AP + sk * 16);
#pragma unroll
        for (int ki = 0; ki < SKT; ++ki) {
          v16bf ak = fragP(pkt + ki * 16 * AP + sk * 16);          // K^T: m = k-dim
#pragma unroll
          for (int j = 0; j < SVT; ++j)
            St[ki * SVT + j] = mma(ak, bv[j], St[ki * SVT + j]);
        }
      }
    }
    lds_barrier();                                           // (4)
  }

  if constexpr (!HT) return;
  // Barrier (4) (or, with no chunk, the h0 load's last barrier) has retired every LDS read.
#pragma unroll
  for (int t = 0; t < NST; ++t)
#pragma unroll
    for (int e = 0; e < 8; ++e) SF(t, e) = St[t][e];
  lds_barrier();
  typename cs_state<SDT>::T* p = ht + st_base + (size_t)v0 * KD;
  if constexpr (SDT == 0) {
#pragma unroll
    for (int u = 0; u < BV / NW; ++u)
      *(float4*)(p + (wu + NW * u) * KD + lane * 4) = *(const float4*)&F[wu + NW * u][lane * 4];
  } else {
    const int r0 = tid >> 4, c = (tid & 15) * 8;
#pragma unroll
    for (int u = 0; u < BV * 16 / NTHR; ++u) {
      const float* d = &F[r0 + (NTHR / 16) * u][c];
      const float4 a = *(const float4*)d, b = *(const float4*)(d + 4);
      union { uint4 w; _Float16 h[8]; } x;
      x.h[0] = (_Float16)a.x; x.h[1] = (_Float16)a.y; x.h[2] = (_Float16)a.z; x.h[3] = (_Float16)a.w;
      x.h[4] = (_Float16)b.x; x.h[5] = (_Float16)b.y; x.h[6] = (_Float16)b.z; x.h[7] = (_Float16)b.w;
      *(uint4*)(p + (r0 + (NTHR / 16) * u) * KD + c) = x.w;
    }
  }
}

// Slot-indexed form (the one radiance calls). `sidx` names each batch row's state slot; without
// it the cache is indexed by row. `st_slot` and `st_head` are the cache strides in elements, which
// may exceed H*V*K when a caller pads its slots (vLLM pads to the attention page size). Pass
// sidx = null and strides 0 for the packed [N, H, V, K] layout.
extern "C" int r2d_gdn_chunk_scan_k128_v128_c64_bf16_sidx(
    const void* q, const void* k, const void* v, const void* A, const void* g,
    const void* beta, const void* h0, void* o, void* ht, const void* cu,
    const void* ssm_state_indices, long indices_stride, long state_slot_stride,
    long state_head_stride,
    int N, int H, int Hg, int K, int V, int bt, float scale, int state_fp16, void* stream)
{
  if (K != KD || V != VD || bt != BT) return -1;
  // hq = hv / (H / Hg) truncates: H not a multiple of Hg would silently map v heads to the wrong
  // k heads. Refused with -2, as in the kkt_solve and recurrent_update siblings.
  if (Hg <= 0 || H % Hg) return -2;
  const long st_head = state_head_stride > 0 ? state_head_stride : (long)VD * KD;
  const long st_slot = state_slot_stride > 0 ? state_slot_stride : (long)H * VD * KD;
  dim3 grid(V / BV, H, N), blk(NTHR);
#define CS_LAUNCH(SDTC, H0C, HTC)                                                          \
  hipLaunchKernelGGL((r2d_gdn_chunk_scan_kernel<SDTC, H0C, HTC>), grid, blk, 0,            \
      (hipStream_t)stream,                                                                 \
      (const unsigned short*)q, (const unsigned short*)k, (const unsigned short*)v,        \
      (const unsigned short*)A, (const float*)g, (const float*)beta,                       \
      (const cs_state<SDTC>::T*)h0, (unsigned short*)o, (cs_state<SDTC>::T*)ht,            \
      (const int*)cu, (const int*)ssm_state_indices, (indices_stride > 0 ? indices_stride : 1),  \
      st_slot, st_head, H, Hg, scale)
#define CS_PICK(SDTC)                                                                      \
  do { if (h0 && ht) CS_LAUNCH(SDTC, true, true);                                          \
       else if (h0)  CS_LAUNCH(SDTC, true, false);                                         \
       else if (ht)  CS_LAUNCH(SDTC, false, true);                                         \
       else          CS_LAUNCH(SDTC, false, false); } while (0)
  if (state_fp16) CS_PICK(1); else CS_PICK(0);
#undef CS_PICK
#undef CS_LAUNCH
  return (int)hipGetLastError();
}

// Packed-layout entry point for the out-of-tree vLLM caller: one state per batch row,
// [N, H, V, K].
extern "C" int r2d_gdn_chunk_scan_k128_v128_c64_bf16(
    const void* q, const void* k, const void* v, const void* A, const void* g,
    const void* beta, const void* h0, void* o, void* ht, const void* cu,
    int N, int H, int Hg, int K, int V, int bt, float scale, int state_fp16, void* stream)
{
  return r2d_gdn_chunk_scan_k128_v128_c64_bf16_sidx(q, k, v, A, g, beta, h0, o, ht, cu,
                                                    nullptr, 0, 0, 0, N, H, Hg, K, V, bt, scale,
                                                    state_fp16, stream);
}

// The compiled geometry, so callers can check a model's GDN shape against it.
extern "C" void r2d_gdn_dims(int* head_k, int* head_v, int* chunk) {
  if (head_k) *head_k = KD;
  if (head_v) *head_v = VD;
  if (chunk)  *chunk  = BT;
}

// ============================================================== 2-stage non-DPP GDN prefill
// Stage 1 (gdn_chunk_h_kernel): 192+ blocks at TP=4 (VD/8 x H x N, 64 threads), holds state
// in FP32 registers and runs pure v_fmac_f32 (full BF16 exponent range, zero DPP emulation).
// Writes per-chunk BF16 state snapshots S_all[chunk_id, hv, V, K] and V'_all[T, H, V].
// Stage 2 (gdn_chunk_o_kernel): 768+ blocks at TP=4 (VD/64 x nchunks_ub x H, 128 threads),
// computes Q@K^T, Q@S, and sA@V' in 64x64 non-DPP v_fmac_f32 tiles fully parallel over chunks.

__device__ __forceinline__ float gdn_bf2f_lo(uint32_t u) {
  return __uint_as_float(u << 16);
}
__device__ __forceinline__ float gdn_bf2f_hi(uint32_t u) {
  return __uint_as_float(u & 0xffff0000u);
}
typedef _Float16 gdn_f16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint32_t gdn_f16x2_pk(float a, float b) {
  return __builtin_bit_cast(uint32_t, (gdn_f16x2)__builtin_amdgcn_cvt_pkrtz(a, b));
}
__device__ __forceinline__ uint32_t gdn_bf2_to_f16x2(uint32_t bf2) {
  return gdn_f16x2_pk(__uint_as_float(bf2 << 16), __uint_as_float(bf2 & 0xffff0000u));
}
__device__ __forceinline__ float gdn_fdot2(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(gdn_f16x2, a),
                                __builtin_bit_cast(gdn_f16x2, b), c, false);
}

template <int SDT, bool H0 = true, bool HT = true>
__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 8)))
void gdn_chunk_h_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ Amat, const float* __restrict__ gcs,
    const float* __restrict__ beta,
    const typename cs_state<SDT>::T* __restrict__ h0,
    typename cs_state<SDT>::T* __restrict__ ht,
    uint16_t* __restrict__ S_all, uint16_t* __restrict__ Vp_all,
    const int* __restrict__ cu, const int* __restrict__ sidx, long sidx_stride,
    long st_slot, long st_head, int N, int H, int Hg)
{
  const int bv = (int)blockIdx.x, hv = (int)blockIdx.y, nq = (int)blockIdx.z;
  const int hq = hv / (H / Hg), v0 = bv * 16;
  const long si = sidx ? (long)sidx[(size_t)nq * sidx_stride] : (long)nq;
  if (si < 0) return;

  const int tb = cu[nq], te = cu[nq + 1];
  const int nchunk = (te - tb + BT - 1) / BT;
  int chunk_base = 0;
  for (int i = 0; i < nq; ++i) chunk_base += (cu[i + 1] - cu[i] + BT - 1) / BT;

  const size_t st_base = (size_t)si * st_slot + (size_t)hv * st_head;
  const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int sv_base = wave * 4;
  const int sk_base = lane * 4;

  float st[4][4];
  if constexpr (!H0) {
#pragma unroll
    for (int vi = 0; vi < 4; ++vi) {
      st[vi][0] = 0.0f; st[vi][1] = 0.0f; st[vi][2] = 0.0f; st[vi][3] = 0.0f;
    }
  } else {
    const typename cs_state<SDT>::T* hp = h0 + st_base + (size_t)(v0 + sv_base) * KD + sk_base;
    if constexpr (SDT == 0) {
#pragma unroll
      for (int vi = 0; vi < 4; ++vi) {
        const float4 a = *(const float4*)(hp + (size_t)vi * KD);
        st[vi][0] = a.x; st[vi][1] = a.y; st[vi][2] = a.z; st[vi][3] = a.w;
      }
    } else {
#pragma unroll
      for (int vi = 0; vi < 4; ++vi) {
        const uint2 w2 = *(const uint2*)(hp + (size_t)vi * KD);
        union { uint32_t w; _Float16 h[2]; } x0, x1;
        x0.w = w2.x; x1.w = w2.y;
        st[vi][0] = (float)x0.h[0]; st[vi][1] = (float)x0.h[1];
        st[vi][2] = (float)x1.h[0]; st[vi][3] = (float)x1.h[1];
      }
    }
  }

  __shared__ __attribute__((aligned(16))) uint32_t sK[BT][64];
  __shared__ __attribute__((aligned(16))) union {
    uint32_t sS[64][16];
    uint16_t sGvp_h[16][BT];
  } su;
  __shared__ __attribute__((aligned(16))) uint16_t sW[16][BT];
  __shared__ float s_ge[BT], s_gv[BT], s_bt[BT];

  const int k_st_k4 = tid & 15;
  const int k_st_r0 = tid >> 4;
  const int k_st_kc = k_st_k4 * 8;
  const size_t krs = (size_t)Hg * KD, vrs = (size_t)H * VD, ars = (size_t)H * BT;

  const int kp0 = lane * 2;
  const int s_vsw = (wave ^ (lane & 3)) * 4;
  const int t0 = tid >> 2;
  const int t1_s3 = t0 + 32;
  const int t1_s4 = 63 - t0;
  const int vg = tid & 3;
  const int st_k4 = lane >> 1;
  const int st_dw2 = (lane & 1) * 2;

  for (int ci = 0; ci < nchunk; ++ci) {
    const int c0 = tb + ci * BT;
    const int nval = min(BT, te - c0);
    const int lim = nval - 1;
    const float gl = gcs[(size_t)(c0 + lim) * H + hv];

    if (tid < BT) {
      const bool ok = tid < nval;
      const float ggr = ok ? gcs[(size_t)(c0 + tid) * H + hv] : 0.0f;
      const float btr = ok ? beta[(size_t)(c0 + tid) * H + hv] : 0.0f;
      s_bt[tid] = btr;
      s_ge[tid] = ok ? __expf(ggr) : 0.0f;
      s_gv[tid] = ok ? __expf(gl - ggr) : 0.0f;
    }

    // ---- Step 1/2: save S_all (bf16) + stage su.sS[64][16] (swizzled f16x2) ----
    {
      uint16_t* sd = S_all + ((size_t)(chunk_base + ci) * H + hv) * ((size_t)VD * KD) +
                     (size_t)(v0 + sv_base) * KD + sk_base;
#pragma unroll
      for (int vi = 0; vi < 4; ++vi) {
        const uint2 pk = make_uint2(r2d::pk_bf16(st[vi][0], st[vi][1]),
                                    r2d::pk_bf16(st[vi][2], st[vi][3]));
        *(uint2*)(sd + (size_t)vi * KD) = pk;
        su.sS[kp0][s_vsw + vi]     = gdn_f16x2_pk(st[vi][0], st[vi][1]);
        su.sS[kp0 + 1][s_vsw + vi] = gdn_f16x2_pk(st[vi][2], st[vi][3]);
      }
    }

    // ---- Stage K into sK[BT][64] (XOR swizzled on row & 7, converted to f16x2) ----
    {
      const uint16_t* kg = k + (size_t)c0 * krs + (size_t)hq * KD + k_st_kc;
#pragma unroll 2
      for (int u = 0; u < 8; ++u) {
        const int row = k_st_r0 + u * 8;
        const uint4 kv = (row < nval) ? *(const uint4*)(kg + (size_t)row * krs) : make_uint4(0u, 0u, 0u, 0u);
        *(uint4*)&sK[row][(k_st_k4 ^ (row & 7)) * 4] = make_uint4(
            gdn_bf2_to_f16x2(kv.x), gdn_bf2_to_f16x2(kv.y),
            gdn_bf2_to_f16x2(kv.z), gdn_bf2_to_f16x2(kv.w));
      }
    }
    lds_barrier();

    // ---- Step 3: U = K @ S (2x4 tile, su.sS packed f16x2) + W -> sW (fp32) ----
    {
      float u0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      float u1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

#pragma unroll 1
      for (int k4 = 0; k4 < 16; ++k4) {
        const uint4 kv0 = *(const uint4*)&sK[t0][(k4 ^ (t0 & 7)) * 4];
        const uint4 kv1 = *(const uint4*)&sK[t1_s3][(k4 ^ (t1_s3 & 7)) * 4];
        const uint32_t k0d[4] = { kv0.x, kv0.y, kv0.z, kv0.w };
        const uint32_t k1d[4] = { kv1.x, kv1.y, kv1.z, kv1.w };
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const int kp = k4 * 4 + d;
          const int sw_v = ((k4 & 1) << 1) | (d >> 1);
          const uint4 sv = *(const uint4*)&su.sS[kp][(vg ^ sw_v) * 4];
          u0[0] = gdn_fdot2(k0d[d], sv.x, u0[0]);
          u0[1] = gdn_fdot2(k0d[d], sv.y, u0[1]);
          u0[2] = gdn_fdot2(k0d[d], sv.z, u0[2]);
          u0[3] = gdn_fdot2(k0d[d], sv.w, u0[3]);
          u1[0] = gdn_fdot2(k1d[d], sv.x, u1[0]);
          u1[1] = gdn_fdot2(k1d[d], sv.y, u1[1]);
          u1[2] = gdn_fdot2(k1d[d], sv.z, u1[2]);
          u1[3] = gdn_fdot2(k1d[d], sv.w, u1[3]);
        }
      }

      auto write_w = [&](int tok, const float (&u)[4]) {
        if (tok < nval) {
          const uint2 vv = *(const uint2*)(v + (size_t)(c0 + tok) * vrs + (size_t)hv * VD + v0 + vg * 4);
          const float bt = s_bt[tok], ge = s_ge[tok];
          const float w0 = bt * (gdn_bf2f_lo(vv.x) - ge * u[0]);
          const float w1 = bt * (gdn_bf2f_hi(vv.x) - ge * u[1]);
          const float w2 = bt * (gdn_bf2f_lo(vv.y) - ge * u[2]);
          const float w3 = bt * (gdn_bf2f_hi(vv.y) - ge * u[3]);
          sW[vg * 4 + 0][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)w0);
          sW[vg * 4 + 1][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)w1);
          sW[vg * 4 + 2][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)w2);
          sW[vg * 4 + 3][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)w3);
        } else {
          sW[vg * 4 + 0][tok] = 0;
          sW[vg * 4 + 1][tok] = 0;
          sW[vg * 4 + 2][tok] = 0;
          sW[vg * 4 + 3][tok] = 0;
        }
      };
      write_w(t0, u0);
      write_w(t1_s3, u1);
    }
    lds_barrier();

    // ---- Step 4: V' = A @ W (load-balanced (t0, 63 - t0) 2x4 tile, f16 sW + gdn_fdot2) ----
    {
      float vp0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      float vp1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 1
      for (int jb = 0; jb < 8; ++jb) {
        const int j_base = jb * 8;
        if (j_base >= nval || j_base > t1_s4) break;
        const uint4 a0 = (t0 < nval && j_base <= t0)
            ? *(const uint4*)(Amat + (size_t)(c0 + t0) * ars + (size_t)hv * BT + j_base)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a1 = (t1_s4 < nval && j_base <= t1_s4)
            ? *(const uint4*)(Amat + (size_t)(c0 + t1_s4) * ars + (size_t)hv * BT + j_base)
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t a0p[4] = { gdn_bf2_to_f16x2(a0.x), gdn_bf2_to_f16x2(a0.y),
                            gdn_bf2_to_f16x2(a0.z), gdn_bf2_to_f16x2(a0.w) };
        uint32_t a1p[4] = { gdn_bf2_to_f16x2(a1.x), gdn_bf2_to_f16x2(a1.y),
                            gdn_bf2_to_f16x2(a1.z), gdn_bf2_to_f16x2(a1.w) };
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int j0 = j_base + 2 * p;
          if (j0 > t0) a0p[p] = 0u;
          else if (j0 + 1 > t0) a0p[p] &= 0xFFFFu;
          if (j0 > t1_s4) a1p[p] = 0u;
          else if (j0 + 1 > t1_s4) a1p[p] &= 0xFFFFu;
        }
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const uint4 wv = *(const uint4*)&sW[vg * 4 + d][j_base];
          vp0[d] = gdn_fdot2(a0p[0], wv.x, vp0[d]);
          vp0[d] = gdn_fdot2(a0p[1], wv.y, vp0[d]);
          vp0[d] = gdn_fdot2(a0p[2], wv.z, vp0[d]);
          vp0[d] = gdn_fdot2(a0p[3], wv.w, vp0[d]);
          vp1[d] = gdn_fdot2(a1p[0], wv.x, vp1[d]);
          vp1[d] = gdn_fdot2(a1p[1], wv.y, vp1[d]);
          vp1[d] = gdn_fdot2(a1p[2], wv.z, vp1[d]);
          vp1[d] = gdn_fdot2(a1p[3], wv.w, vp1[d]);
        }
      }

      auto write_vp = [&](int tok, const float (&vp)[4]) {
        if (tok < nval) {
          const uint2 vpk = make_uint2(r2d::pk_bf16(vp[0], vp[1]), r2d::pk_bf16(vp[2], vp[3]));
          *(uint2*)(Vp_all + (size_t)(c0 + tok) * vrs + (size_t)hv * VD + v0 + vg * 4) = vpk;
          const float gv_t = s_gv[tok];
          su.sGvp_h[vg * 4 + 0][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)(gv_t * vp[0]));
          su.sGvp_h[vg * 4 + 1][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)(gv_t * vp[1]));
          su.sGvp_h[vg * 4 + 2][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)(gv_t * vp[2]));
          su.sGvp_h[vg * 4 + 3][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)(gv_t * vp[3]));
        } else {
          su.sGvp_h[vg * 4 + 0][tok] = 0;
          su.sGvp_h[vg * 4 + 1][tok] = 0;
          su.sGvp_h[vg * 4 + 2][tok] = 0;
          su.sGvp_h[vg * 4 + 3][tok] = 0;
        }
      };
      write_vp(t0, vp0);
      write_vp(t1_s4, vp1);
    }
    lds_barrier();

    // ---- Step 5: S = exp(gl) * S + (gv * V')^T @ K (4x4 tile per thread, fdot2) ----
    {
      const float ec = __expf(gl);
#pragma unroll
      for (int vi = 0; vi < 4; ++vi) {
        st[vi][0] *= ec; st[vi][1] *= ec; st[vi][2] *= ec; st[vi][3] *= ec;
      }

#pragma unroll 2
      for (int tr0 = 0; tr0 < nval; tr0 += 2) {
        const int tr1 = tr0 + 1;
        const uint32_t gvp0 = *(const uint32_t*)&su.sGvp_h[sv_base + 0][tr0];
        const uint32_t gvp1 = *(const uint32_t*)&su.sGvp_h[sv_base + 1][tr0];
        const uint32_t gvp2 = *(const uint32_t*)&su.sGvp_h[sv_base + 2][tr0];
        const uint32_t gvp3 = *(const uint32_t*)&su.sGvp_h[sv_base + 3][tr0];
        const uint2 kv0 = *(const uint2*)&sK[tr0][(st_k4 ^ (tr0 & 7)) * 4 + st_dw2];
        const uint2 kv1 = *(const uint2*)&sK[tr1][(st_k4 ^ (tr1 & 7)) * 4 + st_dw2];
        const uint32_t kp0 = __builtin_amdgcn_perm(kv1.x, kv0.x, 0x05040100u);
        const uint32_t kp1 = __builtin_amdgcn_perm(kv1.x, kv0.x, 0x07060302u);
        const uint32_t kp2 = __builtin_amdgcn_perm(kv1.y, kv0.y, 0x05040100u);
        const uint32_t kp3 = __builtin_amdgcn_perm(kv1.y, kv0.y, 0x07060302u);

        st[0][0] = gdn_fdot2(gvp0, kp0, st[0][0]); st[0][1] = gdn_fdot2(gvp0, kp1, st[0][1]);
        st[0][2] = gdn_fdot2(gvp0, kp2, st[0][2]); st[0][3] = gdn_fdot2(gvp0, kp3, st[0][3]);

        st[1][0] = gdn_fdot2(gvp1, kp0, st[1][0]); st[1][1] = gdn_fdot2(gvp1, kp1, st[1][1]);
        st[1][2] = gdn_fdot2(gvp1, kp2, st[1][2]); st[1][3] = gdn_fdot2(gvp1, kp3, st[1][3]);

        st[2][0] = gdn_fdot2(gvp2, kp0, st[2][0]); st[2][1] = gdn_fdot2(gvp2, kp1, st[2][1]);
        st[2][2] = gdn_fdot2(gvp2, kp2, st[2][2]); st[2][3] = gdn_fdot2(gvp2, kp3, st[2][3]);

        st[3][0] = gdn_fdot2(gvp3, kp0, st[3][0]); st[3][1] = gdn_fdot2(gvp3, kp1, st[3][1]);
        st[3][2] = gdn_fdot2(gvp3, kp2, st[3][2]); st[3][3] = gdn_fdot2(gvp3, kp3, st[3][3]);
      }
    }
    if (ci + 1 < nchunk) lds_barrier();
  }

  if constexpr (!HT) return;
  typename cs_state<SDT>::T* hp = ht + st_base + (size_t)(v0 + sv_base) * KD + sk_base;
  if constexpr (SDT == 0) {
#pragma unroll
    for (int vi = 0; vi < 4; ++vi)
      *(float4*)(hp + (size_t)vi * KD) = make_float4(st[vi][0], st[vi][1], st[vi][2], st[vi][3]);
  } else {
#pragma unroll
    for (int vi = 0; vi < 4; ++vi) {
      union { uint32_t w; _Float16 h[2]; } x0, x1;
      x0.h[0] = (_Float16)st[vi][0]; x0.h[1] = (_Float16)st[vi][1];
      x1.h[0] = (_Float16)st[vi][2]; x1.h[1] = (_Float16)st[vi][3];
      *(uint2*)(hp + (size_t)vi * KD) = make_uint2(x0.w, x1.w);
    }
  }
}

__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 8)))
void gdn_chunk_o_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const float* __restrict__ gcs, const uint16_t* __restrict__ S_all,
    const uint16_t* __restrict__ Vp_all, uint16_t* __restrict__ o,
    const int* __restrict__ cu, const int* __restrict__ sidx, long sidx_stride,
    int N, int H, int Hg, float scale)
{
  int nq = -1, tb = 0, te = 0, ci = 0;
  {
    int acc = 0;
    const int want = (int)blockIdx.y;
    for (int i = 0; i < N; ++i) {
      const int b = cu[i], e = cu[i + 1];
      const int nc = (e - b + BT - 1) / BT;
      if (want < acc + nc) { nq = i; tb = b; te = e; ci = want - acc; break; }
      acc += nc;
    }
    if (nq < 0) return;
  }
  const long si = sidx ? (long)sidx[(size_t)nq * sidx_stride] : (long)nq;
  if (si < 0) return;

  const int c0 = tb + ci * BT;
  const int nval = min(BT, te - c0);
  if (nval <= 0) return;
  const int lim = nval - 1;
  const int chunk_id = (int)blockIdx.y, hv = (int)blockIdx.z, hq = hv / (H / Hg);

  __shared__ __attribute__((aligned(16))) uint32_t sQ[64][64];
  __shared__ __attribute__((aligned(16))) union {
    uint32_t sB[16][64];
    uint32_t sVp[16][64];
  } sm;
  __shared__ __attribute__((aligned(16))) uint32_t sA[32][64];
  __shared__ float s_gg[BT], s_ge[BT];

  const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave >> 1, wn = wave & 1;
  const int lm = lane >> 2, ln = lane & 3;
  const int a_col = wm * 32 + lm * 4;
  const int b_col0 = wn * 32 + ln * 4;
  const int b_col1 = b_col0 + 16;

  if (tid < BT) {
    const float gl = gcs[(size_t)(c0 + lim) * H + hv];
    const bool ok = tid < nval;
    const float ggr = ok ? gcs[(size_t)(c0 + tid) * H + hv] : 0.0f;
    s_gg[tid] = ok ? ggr : gl;
    s_ge[tid] = ok ? __expf(ggr) : 0.0f;
  }

  const size_t qrs = (size_t)Hg * KD, vrs = (size_t)H * VD;
  const int ld_r0 = tid >> 2, ld_r1 = ld_r0 + 32, ld_kg = tid & 3;
  const int sw_ld = ld_kg << 3;
  const uint16_t* qp0 = q + (size_t)(c0 + min(ld_r0, lim)) * qrs + (size_t)hq * KD + ld_kg * 8;
  const uint16_t* qp1 = q + (size_t)(c0 + min(ld_r1, lim)) * qrs + (size_t)hq * KD + ld_kg * 8;
  const uint16_t* kp0 = k + (size_t)(c0 + min(ld_r0, lim)) * qrs + (size_t)hq * KD + ld_kg * 8;
  const uint16_t* kp1 = k + (size_t)(c0 + min(ld_r1, lim)) * qrs + (size_t)hq * KD + ld_kg * 8;
  const bool ld_ok0 = ld_r0 < nval, ld_ok1 = ld_r1 < nval;

  // Stage full Q[128][64] once into sQ[64][64] (eliminates 2/3 of Q HBM loads & conversions)
  for (int kt = 0; kt < 4; ++kt) {
    const int k0 = kt * 32;
    const uint4 qv0 = ld_ok0 ? *(const uint4*)(qp0 + k0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 qv1 = ld_ok1 ? *(const uint4*)(qp1 + k0) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t qd0[4] = { qv0.x, qv0.y, qv0.z, qv0.w };
    const uint32_t qd1[4] = { qv1.x, qv1.y, qv1.z, qv1.w };
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      sQ[kt * 16 + ld_kg * 4 + d][ld_r0 ^ sw_ld] = gdn_bf2_to_f16x2(qd0[d]);
      sQ[kt * 16 + ld_kg * 4 + d][ld_r1 ^ sw_ld] = gdn_bf2_to_f16x2(qd1[d]);
    }
  }

  // ---- Phase A1: P = Q @ K^T -> sA (scaled causal weight matrix) ----
  {
    float acc[4][8];
#pragma unroll
    for (int im = 0; im < 4; ++im)
#pragma unroll
      for (int in = 0; in < 8; ++in) acc[im][in] = 0.0f;

    const bool tri_active = !(wm == 0 && wn == 1);
    uint4 kv0 = ld_ok0 ? *(const uint4*)(kp0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 kv1 = ld_ok1 ? *(const uint4*)(kp1) : make_uint4(0u, 0u, 0u, 0u);
    for (int kt = 0; kt < 4; ++kt) {
      const uint32_t kd0[4] = { kv0.x, kv0.y, kv0.z, kv0.w };
      const uint32_t kd1[4] = { kv1.x, kv1.y, kv1.z, kv1.w };
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        sm.sB[ld_kg * 4 + d][ld_r0 ^ sw_ld] = gdn_bf2_to_f16x2(kd0[d]);
        sm.sB[ld_kg * 4 + d][ld_r1 ^ sw_ld] = gdn_bf2_to_f16x2(kd1[d]);
      }
      lds_barrier();
      if (kt + 1 < 4) {
        const int knext = (kt + 1) * 32;
        kv0 = ld_ok0 ? *(const uint4*)(kp0 + knext) : make_uint4(0u, 0u, 0u, 0u);
        kv1 = ld_ok1 ? *(const uint4*)(kp1 + knext) : make_uint4(0u, 0u, 0u, 0u);
      }

      if (tri_active) {
#pragma unroll 1
        for (int kg = 0; kg < 4; ++kg) {
          const int sw = kg << 3;
          const uint32_t* pa = &sQ[kt * 16 + kg * 4][a_col ^ sw];
          const uint32_t* pb0 = &sm.sB[kg * 4][b_col0 ^ sw];
          const uint32_t* pb1 = &sm.sB[kg * 4][b_col1 ^ sw];
#pragma unroll 2
          for (int d = 0; d < 4; ++d) {
            const uint4 av = *(const uint4*)(pa + d * 64);
            const uint4 bv0 = *(const uint4*)(pb0 + d * 64);
            const uint4 bv1 = *(const uint4*)(pb1 + d * 64);
            const uint32_t au[4] = { av.x, av.y, av.z, av.w };
            const uint32_t bu[8] = { bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w };
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
              for (int in = 0; in < 8; ++in)
                acc[im][in] = gdn_fdot2(au[im], bu[in], acc[im][in]);
          }
        }
      }
      if (kt < 3) lds_barrier();
    }

    const int jp0 = b_col0 >> 1, jp1 = b_col1 >> 1;
    const int sw0 = (jp0 >> 2) << 3, sw1 = (jp1 >> 2) << 3;
    if (!tri_active) {
      *(uint4*)&sA[jp0 + 0][a_col ^ sw0] = make_uint4(0u, 0u, 0u, 0u);
      *(uint4*)&sA[jp0 + 1][a_col ^ sw0] = make_uint4(0u, 0u, 0u, 0u);
      *(uint4*)&sA[jp1 + 0][a_col ^ sw1] = make_uint4(0u, 0u, 0u, 0u);
      *(uint4*)&sA[jp1 + 1][a_col ^ sw1] = make_uint4(0u, 0u, 0u, 0u);
    } else {
      float gi[4], gj[8];
#pragma unroll
      for (int im = 0; im < 4; ++im) gi[im] = s_gg[a_col + im];
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        gj[in]     = s_gg[b_col0 + in];
        gj[in + 4] = s_gg[b_col1 + in];
      }
      uint32_t pk[4][4];
#pragma unroll
      for (int im = 0; im < 4; ++im) {
        const int ii = a_col + im;
        float vals[8];
#pragma unroll
        for (int in = 0; in < 8; ++in) {
          float x = acc[im][in] * (scale * __expf(gi[im] - gj[in]));
          asm volatile("" : "+v"(x));
          const int jj = (in < 4) ? (b_col0 + in) : (b_col1 + in - 4);
          vals[in] = (ii < nval && jj < nval && jj <= ii) ? x : 0.0f;
        }
        pk[0][im] = gdn_f16x2_pk(vals[0], vals[1]);
        pk[1][im] = gdn_f16x2_pk(vals[2], vals[3]);
        pk[2][im] = gdn_f16x2_pk(vals[4], vals[5]);
        pk[3][im] = gdn_f16x2_pk(vals[6], vals[7]);
      }
      *(uint4*)&sA[jp0 + 0][a_col ^ sw0] = make_uint4(pk[0][0], pk[0][1], pk[0][2], pk[0][3]);
      *(uint4*)&sA[jp0 + 1][a_col ^ sw0] = make_uint4(pk[1][0], pk[1][1], pk[1][2], pk[1][3]);
      *(uint4*)&sA[jp1 + 0][a_col ^ sw1] = make_uint4(pk[2][0], pk[2][1], pk[2][2], pk[2][3]);
      *(uint4*)&sA[jp1 + 1][a_col ^ sw1] = make_uint4(pk[3][0], pk[3][1], pk[3][2], pk[3][3]);
    }
    lds_barrier();
  }

  // ---- Phases A2 + B across vh = 0..1 (v0 = vh * 64) reusing sA & sQ ----
#pragma unroll 1
  for (int vh = 0; vh < 2; ++vh) {
    const int v0 = vh * 64;

    // ---- Phase A2: O = (scale * ge) * (Q @ S_all^T) ----
    float acc[4][8];
#pragma unroll
    for (int im = 0; im < 4; ++im)
#pragma unroll
      for (int in = 0; in < 8; ++in) acc[im][in] = 0.0f;

    const uint16_t* sp_base = S_all + ((size_t)chunk_id * H + hv) * ((size_t)VD * KD) +
                              (size_t)v0 * KD + ld_kg * 8;
    const uint16_t* sp0 = sp_base + (size_t)ld_r0 * KD;
    const uint16_t* sp1 = sp_base + (size_t)ld_r1 * KD;

    uint4 sv0 = *(const uint4*)(sp0);
    uint4 sv1 = *(const uint4*)(sp1);
    for (int kt = 0; kt < 4; ++kt) {
      const uint32_t sd0[4] = { sv0.x, sv0.y, sv0.z, sv0.w };
      const uint32_t sd1[4] = { sv1.x, sv1.y, sv1.z, sv1.w };
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        sm.sB[ld_kg * 4 + d][ld_r0 ^ sw_ld] = gdn_bf2_to_f16x2(sd0[d]);
        sm.sB[ld_kg * 4 + d][ld_r1 ^ sw_ld] = gdn_bf2_to_f16x2(sd1[d]);
      }
      lds_barrier();
      if (kt + 1 < 4) {
        const int knext = (kt + 1) * 32;
        sv0 = *(const uint4*)(sp0 + knext);
        sv1 = *(const uint4*)(sp1 + knext);
      }

#pragma unroll 1
      for (int kg = 0; kg < 4; ++kg) {
        const int sw = kg << 3;
        const uint32_t* pa = &sQ[kt * 16 + kg * 4][a_col ^ sw];
        const uint32_t* pb0 = &sm.sB[kg * 4][b_col0 ^ sw];
        const uint32_t* pb1 = &sm.sB[kg * 4][b_col1 ^ sw];
#pragma unroll 2
        for (int d = 0; d < 4; ++d) {
          const uint4 av = *(const uint4*)(pa + d * 64);
          const uint4 bv0 = *(const uint4*)(pb0 + d * 64);
          const uint4 bv1 = *(const uint4*)(pb1 + d * 64);
          const uint32_t au[4] = { av.x, av.y, av.z, av.w };
          const uint32_t bu[8] = { bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w };
#pragma unroll
          for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 8; ++in)
              acc[im][in] = gdn_fdot2(au[im], bu[in], acc[im][in]);
        }
      }
      lds_barrier();
    }

    {
#pragma unroll
      for (int im = 0; im < 4; ++im) {
        const float f = scale * s_ge[a_col + im];
#pragma unroll
        for (int in = 0; in < 8; ++in) acc[im][in] *= f;
      }
    }

    // ---- Phase B: stage Vp_all into sm.sVp[16][64] (2 passes of 32 tokens) & O += sA @ Vp ----
    {
      const int vp_v4 = (tid & 15) * 4;
      const int vp_j0_base = (tid >> 4) * 2;
      const uint16_t* vpp = Vp_all + (size_t)hv * VD + v0 + vp_v4;
      uint2 r0[2], r1[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int j0 = u * 16 + vp_j0_base;
        r0[u] = (j0 < nval) ? *(const uint2*)(vpp + (size_t)(c0 + j0) * vrs) : make_uint2(0u, 0u);
        r1[u] = (j0 + 1 < nval) ? *(const uint2*)(vpp + (size_t)(c0 + j0 + 1) * vrs) : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int jp = u * 8 + (tid >> 4);
        const uint32_t pk0 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].x, r0[u].x, 0x05040100u));
        const uint32_t pk1 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].x, r0[u].x, 0x07060302u));
        const uint32_t pk2 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].y, r0[u].y, 0x05040100u));
        const uint32_t pk3 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].y, r0[u].y, 0x07060302u));
        *(uint4*)&sm.sVp[jp][vp_v4 ^ ((jp >> 2) << 3)] = make_uint4(pk0, pk1, pk2, pk3);
      }
      lds_barrier();
      if (nval > 32) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int j0 = 32 + u * 16 + vp_j0_base;
          r0[u] = (j0 < nval) ? *(const uint2*)(vpp + (size_t)(c0 + j0) * vrs) : make_uint2(0u, 0u);
          r1[u] = (j0 + 1 < nval) ? *(const uint2*)(vpp + (size_t)(c0 + j0 + 1) * vrs) : make_uint2(0u, 0u);
        }
      }
#pragma unroll 1
      for (int kg = 0; kg < 4; ++kg) {
        const int sw = kg << 3;
        const uint32_t* pa = &sA[kg * 4][a_col ^ sw];
        const uint32_t* pb0 = &sm.sVp[kg * 4][b_col0 ^ sw];
        const uint32_t* pb1 = &sm.sVp[kg * 4][b_col1 ^ sw];
#pragma unroll 2
        for (int d = 0; d < 4; ++d) {
          const uint4 av = *(const uint4*)(pa + d * 64);
          const uint4 bv0 = *(const uint4*)(pb0 + d * 64);
          const uint4 bv1 = *(const uint4*)(pb1 + d * 64);
          const uint32_t au[4] = { av.x, av.y, av.z, av.w };
          const uint32_t bu[8] = { bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w };
#pragma unroll
          for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 8; ++in)
              acc[im][in] = gdn_fdot2(au[im], bu[in], acc[im][in]);
        }
      }
      if (nval > 32) {
        lds_barrier();
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int jp = u * 8 + (tid >> 4);
          const uint32_t pk0 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].x, r0[u].x, 0x05040100u));
          const uint32_t pk1 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].x, r0[u].x, 0x07060302u));
          const uint32_t pk2 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].y, r0[u].y, 0x05040100u));
          const uint32_t pk3 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].y, r0[u].y, 0x07060302u));
          *(uint4*)&sm.sVp[jp][vp_v4 ^ ((jp >> 2) << 3)] = make_uint4(pk0, pk1, pk2, pk3);
        }
        lds_barrier();
        if (wm == 1) {
#pragma unroll 1
          for (int kg = 0; kg < 4; ++kg) {
            const int sw_a = (4 + kg) << 3, sw_b = kg << 3;
            const uint32_t* pa = &sA[(4 + kg) * 4][a_col ^ sw_a];
            const uint32_t* pb0 = &sm.sVp[kg * 4][b_col0 ^ sw_b];
            const uint32_t* pb1 = &sm.sVp[kg * 4][b_col1 ^ sw_b];
#pragma unroll 2
            for (int d = 0; d < 4; ++d) {
              const uint4 av = *(const uint4*)(pa + d * 64);
              const uint4 bv0 = *(const uint4*)(pb0 + d * 64);
              const uint4 bv1 = *(const uint4*)(pb1 + d * 64);
              const uint32_t au[4] = { av.x, av.y, av.z, av.w };
              const uint32_t bu[8] = { bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w };
#pragma unroll
              for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 8; ++in)
                  acc[im][in] = gdn_fdot2(au[im], bu[in], acc[im][in]);
            }
          }
        }
      }
    }

    // ---- Global store O[c0 + a_col + im, hv, v0 + b_col] ----
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      const int tok = a_col + im;
      if (tok < nval) {
        uint16_t* op = o + (size_t)(c0 + tok) * vrs + (size_t)hv * VD + v0;
        *(uint2*)(op + b_col0) = make_uint2(r2d::pk_bf16(acc[im][0], acc[im][1]),
                                            r2d::pk_bf16(acc[im][2], acc[im][3]));
        *(uint2*)(op + b_col1) = make_uint2(r2d::pk_bf16(acc[im][4], acc[im][5]),
                                            r2d::pk_bf16(acc[im][6], acc[im][7]));
      }
    }
    if (vh == 0) lds_barrier();
  }
}

static size_t gdn_pf_s_bytes(int nchunks_ub, long long H) {
  return (((size_t)nchunks_ub * (size_t)H * VD * KD * 2u) + 255u) & ~(size_t)255u;
}
static size_t gdn_pf_vp_bytes(long long T, long long H) {
  return (((size_t)T * (size_t)H * VD * 2u) + 255u) & ~(size_t)255u;
}

extern "C" int64_t r2d_rad_gdn_chunk_scan_scratch(const RadArgs* a) {
  if (!a) return 0;
  const long long M = r2d_geti_or(a, "M", 0);
  if (M <= 0) return 0;
  const long long ws = a->world_size > 0 ? a->world_size : 1;
  const long long H_est = std::max(16LL, (64LL + ws - 1) / ws);
  const long long n_est = std::max(8LL, std::min(M, 64LL));
  const int nchunks_est = (int)((M + BT - 1) / BT + n_est);
  return (int64_t)(gdn_pf_s_bytes(nchunks_est, H_est) + gdn_pf_vp_bytes(M, H_est));
}

// ============================================================== the plugin ABI entry points
// Shared operand helpers: r2d_gdn_args.h.
/* ------------------------------------------------------------------ chunk scan */

enum { CS_Q = 0, CS_K, CS_V, CS_A, CS_G, CS_BETA, CS_H0, CS_CU, CS_O, CS_HT, CS_SIDX };

extern "C" int r2d_rad_gdn_chunk_scan(const RadArgs* a, RadStream s) {
    if (gdn_dims_ok() != RAD_OK) return R2D_NO(RAD_E_SHAPE);
    const RadTensor* q  = r2d_opt(a, CS_Q);
    const RadTensor* k  = r2d_opt(a, CS_K);
    const RadTensor* v  = r2d_opt(a, CS_V);
    const RadTensor* A  = r2d_opt(a, CS_A);
    const RadTensor* g  = r2d_opt(a, CS_G);
    const RadTensor* bt = r2d_opt(a, CS_BETA);
    const RadTensor* h0 = r2d_opt(a, CS_H0);
    const RadTensor* cu = r2d_opt(a, CS_CU);
    const RadTensor* o  = r2d_opt(a, CS_O);
    const RadTensor* ht = r2d_opt(a, CS_HT);
    const RadTensor* sidx = r2d_opt(a, CS_SIDX);
    if (!q || !k || !v || !A || !g || !bt || !cu || !o) return R2D_NO(RAD_E_INVAL);
    if (q->rank != 3 || k->rank != 3 || v->rank != 3 || o->rank != 3) return R2D_NO(RAD_E_SHAPE);
    if (A->rank != 3 || g->rank != 2 || bt->rank != 2) return R2D_NO(RAD_E_SHAPE);

    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;

    /* The entry point takes no pitches: everything must be dense. */
    if (!r2d_contig(q) || !r2d_contig(k) || !r2d_contig(v) || !r2d_contig(A) ||
        !r2d_contig(g) || !r2d_contig(bt) || !r2d_contig(o)) return R2D_NO(RAD_E_STRIDE);

    /* bf16 q/k/v/A/out, fp32 gate/beta. */
    R2D_DT(q, RAD_BF16); R2D_DT(k, RAD_BF16); R2D_DT(v, RAD_BF16); R2D_DT(A, RAD_BF16);
    R2D_DT(o, RAD_BF16); R2D_DT(g, RAD_F32);  R2D_DT(bt, RAD_F32);
    /* The state cache is f32 or f16, taken from the operand's dtype (a property of the
     * allocation), so this kernel and the recurrent update, which share the cache, agree on it. */
    const uint32_t st_dt = h0 ? h0->dtype : (ht ? ht->dtype : (uint32_t)RAD_F32);
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return R2D_NO(RAD_E_DTYPE);
    if (h0) R2D_DT(h0, st_dt);
    if (ht) R2D_DT(ht, st_dt);
    /* Slot strides come from the tensor, not from H, V and K, so a cache with padded slots is
     * served too; the engine's own state cache is dense ([n_states, H, V, K] per layer). h0 and
     * ht must share strides, since the kernel uses one base offset for both. */
    long long st_slot = 0, st_head = 0;
    if (h0) {
        if (h0->rank < 2) return R2D_NO(RAD_E_SHAPE);
        st_slot = h0->stride[0];
        st_head = h0->stride[1];
    }
    if (ht) {
        if (ht->rank < 2) return R2D_NO(RAD_E_SHAPE);
        if (h0 && (ht->stride[0] != st_slot || ht->stride[1] != st_head))
            return R2D_NO(RAD_E_STRIDE);
        st_slot = ht->stride[0];
        st_head = ht->stride[1];
    }
    if (sidx) {
        R2D_DT(sidx, RAD_I32);
        if (sidx->rank < 1 || sidx->shape[0] != N) return R2D_NO(RAD_E_SHAPE);
        if (sidx->stride[sidx->rank - 1] != 1) return R2D_NO(RAD_E_STRIDE);
    }

    const long long T  = q->shape[0];
    const long long Hg = q->shape[1];
    const long long K  = q->shape[2];
    const long long H  = v->shape[1];
    const long long V  = v->shape[2];
    const long long bt_chunk = A->shape[2];
    if (k->shape[0] != T || k->shape[1] != Hg || k->shape[2] != K) return R2D_NO(RAD_E_SHAPE);
    if (v->shape[0] != T || o->shape[0] != T || o->shape[1] != H || o->shape[2] != V)
        return R2D_NO(RAD_E_SHAPE);
    if (A->shape[0] != T || A->shape[1] != H) return R2D_NO(RAD_E_SHAPE);
    if (g->shape[0] != T || g->shape[1] != H) return R2D_NO(RAD_E_SHAPE);
    if (bt->shape[0] != T || bt->shape[1] != H) return R2D_NO(RAD_E_SHAPE);
    if (H == 0 || Hg == 0 || H % Hg) return R2D_NO(RAD_E_SHAPE);

    const float scale = (float)r2d_getf(a, "scale", 1.0);
    const int state_fp16 = st_dt == RAD_F16;

    const int nchunks_ub = (int)((T + BT - 1) / BT + N);
    const size_t s_bytes = gdn_pf_s_bytes(nchunks_ub, H);
    const size_t vp_bytes = gdn_pf_vp_bytes(T, H);
    const size_t need = s_bytes + vp_bytes;
    if (a->scratch && (size_t)a->scratch_bytes >= need) {
        const long use_st_head = st_head > 0 ? (long)st_head : (long)VD * KD;
        const long use_st_slot = st_slot > 0 ? (long)st_slot : (long)H * VD * KD;
        const long si_stride = sidx && sidx->rank >= 2 ? (long)sidx->stride[0] : 1;
        uint16_t* S_all = (uint16_t*)a->scratch;
        uint16_t* Vp_all = (uint16_t*)((uint8_t*)a->scratch + s_bytes);
        hipStream_t hs = (hipStream_t)s;
        dim3 hgrid((unsigned)(VD / 16), (unsigned)H, (unsigned)N);
#define H_LAUNCH(SDTC, H0C, HTC)                                                                \
        hipLaunchKernelGGL((gdn_chunk_h_kernel<SDTC, H0C, HTC>), hgrid, dim3(128), 0, hs,       \
            (const uint16_t*)k->data, (const uint16_t*)v->data, (const uint16_t*)A->data,      \
            (const float*)g->data, (const float*)bt->data,                                      \
            (const cs_state<SDTC>::T*)(h0 ? h0->data : nullptr),                                \
            (cs_state<SDTC>::T*)(ht ? ht->data : nullptr),                                      \
            S_all, Vp_all, (const int*)cu->data,                                                \
            (const int*)(sidx ? sidx->data : nullptr), si_stride, use_st_slot, use_st_head,     \
            N, (int)H, (int)Hg)
#define H_PICK(SDTC)                                                                            \
        do { if (h0 && ht) H_LAUNCH(SDTC, true, true);                                          \
             else if (h0)  H_LAUNCH(SDTC, true, false);                                         \
             else if (ht)  H_LAUNCH(SDTC, false, true);                                         \
             else          H_LAUNCH(SDTC, false, false); } while (0)
        if (state_fp16) H_PICK(1); else H_PICK(0);
#undef H_PICK
#undef H_LAUNCH
        if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);

        dim3 ogrid(1u, (unsigned)nchunks_ub, (unsigned)H);
        hipLaunchKernelGGL(gdn_chunk_o_kernel, ogrid, dim3(128), 0, hs,
            (const uint16_t*)q->data, (const uint16_t*)k->data, (const float*)g->data,
            S_all, Vp_all, (uint16_t*)o->data, (const int*)cu->data,
            (const int*)(sidx ? sidx->data : nullptr), si_stride,
            N, (int)H, (int)Hg, scale);
        return R2D_RAW((int)hipGetLastError());
    }

    return R2D_RAW(r2d_gdn_chunk_scan_k128_v128_c64_bf16_sidx(
        q->data, k->data, v->data, A->data, g->data, bt->data,
        h0 ? h0->data : nullptr, o->data, ht ? ht->data : nullptr, cu->data,
        sidx ? sidx->data : nullptr, sidx && sidx->rank >= 2 ? (long)sidx->stride[0] : 1,
        (long)st_slot, (long)st_head,
        N, (int)H, (int)Hg, (int)K, (int)V, (int)bt_chunk, scale, state_fp16, s));
}

