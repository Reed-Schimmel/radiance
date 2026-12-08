/* cdna_gdn_recurrent.hip -- the gated-delta-net decode recurrence (`gdn_recurrent_update`) for AMD
 * CDNA1 (gfx908, Instinct MI100, Wave64).
 *
 * Per token and value head, with q and k l2-normalised and the state S shaped [head_v, head_k]:
 *
 *     g    = -exp(A_log) . softplus(a + dt_bias)        beta = sigmoid(b)
 *     S   *= e^g
 *     u    = beta . (v - S k)          S += u k^T          o = S q
 *
 * followed by the folded gated RMS norm over the head's 128 outputs (o * rsqrt(mean(o^2) + eps) *
 * norm_w * act(z)) and, optionally, the per-(token, head) E4M3 quantiser of the stored bf16 `o`.
 * Semantics and the anchor cache layout are libref's (ref_gdn.cpp `ref_gdn_recurrent_update`,
 * `AnchorLayout`), which are libr4d's, so either library can continue a cache the other wrote.
 *
 * Mapping. One 1024-thread workgroup per (sequence, value head) owns the head's whole 128 x 128
 * state, so the norm's row reduction stays inside the workgroup. The state is held in registers in
 * load order: access j (0..3) of thread tid is the 16 bytes at element j*4096 + 4*tid of the head
 * block, so every wave instruction reads or writes one contiguous 1 KB run (a per-thread contiguous
 * slice runs at about half the bandwidth on MI100). That puts row 32*j + tid/32 and k elements
 * 4*(tid%32) .. +3 in access j: a half-wave owns a row, every row of a thread sees the same four k
 * and q elements, and access j is exactly the anchor layout's 32-row group j. The state is read
 * once and written once per step (once per candidate token under `per_candidate`).
 *
 * Per token, S k and S q are taken together against the undecayed state and closed by one
 * eight-value butterfly over the half-wave; the output is then o = e^g (S q) + u (k.q), which is
 * S' q without a second pass or reduction. A token costs ~130 VALU instructions a wave; at 16
 * waves a CU that, not memory, bounds a long verify window.
 *
 * Per-token operands (normalised q and k, k.q, v, act(z), the decay and beta) are staged into LDS a
 * chunk of up to 8 tokens at a time, their loads issued behind the state's, so the token loop's
 * critical path is LDS and VALU only; the anchor replay stages its factor records the same way.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

constexpr int kGK = 128;   /* head_k */
constexpr int kGV = 128;   /* head_v */
constexpr int kTC = 8;     /* tokens staged in LDS per chunk */

/* The anchor layout (ref_gdn.cpp AnchorLayout at K = V = 128): per token a record of four k copies
 * (one per 32-row group), the raw v row, then (g, beta) per group; 16 records, the stamp after. */
constexpr int kGrp  = kGV / 32;
constexpr int kFstr = kGrp * kGK + kGV + 2 * kGrp;   /* 648 */
constexpr int kFvb  = kGrp * kGK;                    /* 512 */
constexpr int kFgb  = kGrp * kGK + kGV;              /* 640 */
constexpr int kTmax = 16;
constexpr int kMark = kTmax * kFstr;                 /* 10368 */

struct GdnRuArgs {
    const uint16_t* q; const uint16_t* k; const uint16_t* v;
    long q_ld, k_ld, v_ld;
    const void* a; const void* b; long a_ld, b_ld; int ab_f32;
    const float* alog; const float* dtb;
    void* state; long st_slot, st_head;
    const int* cu; const int* sidx; long sidx_ld; int sw; const int* nacc;
    const uint16_t* z; long z_ld;
    const void* nw; int nw_f32;
    uint16_t* o; long o_ld;
    uint8_t* oq; long oq_ld; float* os; long os_ld; int oq_i8;
    int H, grp;
    float scale, l2eps, neps, spthr;
    int act;
};

using v4h = _Float16 [[clang::ext_vector_type(4)]];

template <int SDT> struct gdn_st { using T = float; };
template <> struct gdn_st<1> { using T = _Float16; };

/* Four contiguous state elements to and from registers: 16 bytes in f32, 8 in f16. */
template <int SDT>
__device__ __forceinline__ void st_ld4(float* d, const typename gdn_st<SDT>::T* p)
{
    if constexpr (SDT) {
        const v4h t = *(const v4h*)p;
#pragma unroll
        for (int e = 0; e < 4; ++e) d[e] = (float)t[e];
    } else {
        *(v4float*)d = *(const v4float*)p;
    }
}

template <int SDT>
__device__ __forceinline__ void st_st4(typename gdn_st<SDT>::T* p, const float* d)
{
    if constexpr (SDT) {
        v4h t;
#pragma unroll
        for (int e = 0; e < 4; ++e) t[e] = (_Float16)d[e];
        *(v4h*)p = t;
    } else {
        *(v4float*)p = *(const v4float*)d;
    }
}

/* base[off] with a uniform 64-bit base and a 32-bit per-lane byte offset, the form global loads and
 * stores take as (saddr, voffset): one VGPR an address instead of two, which keeps the prologue's
 * loads in VGPRs at the 64-VGPR budget of a 1024-thread workgroup. */
template <class T> __device__ __forceinline__ const T* at32(const T* base, uint32_t idx)
{
    return (const T*)((const char*)base + idx * (uint32_t)sizeof(T));
}
template <class T> __device__ __forceinline__ T* at32(T* base, uint32_t idx)
{
    return (T*)((char*)base + idx * (uint32_t)sizeof(T));
}

/* Wave64 butterflies over the 32 lanes of a half-wave (one state row's k range). b0, b1, b2 are
 * bits 0..2 of the lane. */
template <int M> __device__ __forceinline__ float swz(float v)
{
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), M));
}

/* Eight partial dots a lane holds (S k for its four rows, then S q) to their half-wave totals in
 * three halving exchanges and two plain ones: lane (b0, b1, b2) ends with the k dot (b0 = 0) or the
 * q dot (b0 = 1) of access 2*b1 + b2. Seven exchanges instead of forty. */
__device__ __forceinline__ float bfly8(const float* x, int b0, int b1, int b2)
{
    float y[4], z[2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        y[i] = (b0 ? x[i + 4] : x[i]) + cdna_xor_lane<1>(b0 ? x[i] : x[i + 4]);
#pragma unroll
    for (int i = 0; i < 2; ++i)
        z[i] = (b1 ? y[i + 2] : y[i]) + cdna_xor_lane<2>(b1 ? y[i] : y[i + 2]);
    float w = (b2 ? z[1] : z[0]) + cdna_xor_lane<4>(b2 ? z[0] : z[1]);
    w += cdna_xor_lane<8>(w);
    w += cdna_xor_lane<16>(w);
    return w;
}

/* Four partial k dots to totals: lane (b0, b1) ends with access 2*b0 + b1's. */
__device__ __forceinline__ float bfly4(const float* x, int b0, int b1)
{
    float y[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
        y[i] = (b0 ? x[i + 2] : x[i]) + cdna_xor_lane<1>(b0 ? x[i] : x[i + 2]);
    float w = (b1 ? y[1] : y[0]) + cdna_xor_lane<2>(b1 ? y[0] : y[1]);
    w += cdna_xor_lane<4>(w);
    w += cdna_xor_lane<8>(w);
    w += cdna_xor_lane<16>(w);
    return w;
}

/* ds_swizzle bitmask offsets fetching, for every lane, the value of the lane in its half-wave whose
 * bits select access j: (b1, b2) = (j >> 1, j & 1) after bfly8, (b0, b1) after bfly4. */
#define GDN_SWZ(and_, or_) ((and_) | ((or_) << 5))
constexpr int kBc8[4] = { GDN_SWZ(0x19, 0), GDN_SWZ(0x19, 4), GDN_SWZ(0x19, 2), GDN_SWZ(0x19, 6) };
constexpr int kBc4[4] = { GDN_SWZ(0x1c, 0), GDN_SWZ(0x1c, 2), GDN_SWZ(0x1c, 1), GDN_SWZ(0x1c, 3) };

/* A workgroup barrier that orders LDS only (composable_kernel's block_sync_lds). __syncthreads(), and
 * on gfx908 even a bare __builtin_amdgcn_s_barrier (the target has no back-off barrier, so the
 * waitcnt pass drains every counter), waits for all outstanding global stores, which in the token
 * loop stalls each token on the previous token's 64 KB state write. Nothing in a launch reads back
 * global memory another thread of the workgroup wrote: the factor records and states it writes are
 * read by the next launch, and every global read a later write could clobber has returned its
 * value before the barrier. */
__device__ __forceinline__ void lds_barrier()
{
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#endif
}

__device__ __forceinline__ float gdn_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float gdn_softplus(float x, float thr)
{
    if (x > thr) return x;
    return x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x));
}

constexpr int kTHR = 1024;                           /* threads per (sequence, head) */
constexpr int kNJ  = kGV * kGK / (4 * kTHR);         /* 4 state accesses (rows) per thread */
constexpr int kNWV = kTHR / kWave;
static_assert(kNJ == 4, "the butterflies assume four rows a thread");
static_assert(kTC * kGK <= kTHR, "one (q, k, v, z) element per thread per staged chunk");

template <int SDT, int ANC, int ABF>
__global__ __launch_bounds__(kTHR)
void gdn_recurrent_kernel(const GdnRuArgs p)
{
    using ST = typename gdn_st<SDT>::T;
    constexpr int RPJ = kTHR / 32;               /* rows one access covers; row = j*RPJ + r0 */

    __shared__ __attribute__((aligned(16))) float sqk[kTC * 2 * kGK];   /* q*qs | k*ks */
    __shared__ float sv[kTC * kGV], sz[kTC * kGV];
    __shared__ float spart[kTC * 2 * 3];
    __shared__ float seg[kTC], sg[kTC], sbt[kTC], skq[kTC];
    __shared__ float wred[2][kNWV];
    __shared__ __attribute__((aligned(16))) float srec[ANC ? kTmax * kFstr : 4];

    const int n = blockIdx.x, h = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wv = tid / kWave;
    const int hl = tid & 31, b0 = hl & 1, b1 = (hl >> 1) & 1, b2 = (hl >> 2) & 1;
    const int k0 = 4 * hl;
    const int r0 = tid >> 5;
    const uint32_t eoff = 4u * tid;              /* element of access j: j * 4 * kTHR + eoff */
    const int jf = 2 * b1 + b2;                  /* the access whose totals bfly8 leaves here */
    const int rowf = jf * RPJ + r0;
    const bool lead = (hl & 0x19) == 0;          /* one lane per (row, half-wave) after bfly8 */

    /* Every index load up front, so their latencies overlap. */
    const int bos = p.cu[n], T = p.cu[n + 1] - bos;
    const int na = p.nacc ? p.nacc[n] : 1;
    int col[6] = { 0, 0, 0, 0, 0, 0 };
    if (ANC) {
#pragma unroll
        for (int c = 0; c < 6; ++c) col[c] = p.sidx[(size_t)n * p.sidx_ld + c];
    }
    const int rd = na > 0 ? na - 1 : 0;
    const int pc_in = ANC ? 0 : p.sidx[(size_t)n * p.sidx_ld + (rd < p.sw ? rd : p.sw - 1)];
    if (!ANC && (T <= 0 || pc_in < 0)) return;
    if (ANC) {
        bool pad = false;
#pragma unroll
        for (int c = 0; c < 6; ++c) pad |= col[c] < 0;
        if (pad) return;
        /* libref refuses a window or accepted prefix past the 16 records the block holds; the
         * counts live on the device here, so such a sequence is skipped instead. */
        if (T > kTmax || na > kTmax) return;
    }

    const int hk = h / p.grp;
    ST* const S = (ST*)p.state;
    const size_t hoff = (size_t)h * p.st_head;
    ST* fbs[3] = { nullptr, nullptr, nullptr };
    if (ANC) {
        fbs[0] = S + (size_t)col[3] * p.st_slot + hoff;
        fbs[1] = S + (size_t)col[4] * p.st_slot + hoff;
        fbs[2] = S + (size_t)col[5] * p.st_slot + hoff;
    }

    const float ealog = expf(p.alog[h]);
    const float dtb = p.dtb[h];
    /* Absent z and norm_w read a valid stand-in (v, the state) and are replaced by a select: a load
     * in a branch is waited on at the branch, which serialises the prologue's loads. */
    const uint16_t* zp = p.z ? p.z : p.v;
    const long z_ld = p.z ? p.z_ld : p.v_ld;

    /* One token chunk's operands: thread tid holds element e = tid % 128 of token tid / 128. */
    using ABT = typename std::conditional<ABF, float, uint16_t>::type;
    const uint16_t* qb = p.q + (size_t)bos * p.q_ld + (size_t)hk * kGK;
    const uint16_t* kb = p.k + (size_t)bos * p.k_ld + (size_t)hk * kGK;
    const uint16_t* vb = p.v + (size_t)bos * p.v_ld + (size_t)h * kGV;
    const uint16_t* zb = zp + (size_t)bos * z_ld + (size_t)h * kGV;
    const ABT* ab = (const ABT*)p.a + (size_t)bos * p.a_ld + h;
    const ABT* bb = (const ABT*)p.b + (size_t)bos * p.b_ld + h;
    /* Loads go straight to LDS: held in registers across the state load they would be parked in
     * AGPRs, and each parking waits on its load. */
    auto stage_load = [&](int t0, int nt) {
        if (tid < nt * kGK) {
            const uint32_t tt = (uint32_t)(t0 + (tid >> 7)), e = tid & 127;
            /* Every lane of the token reads a (even e) or b (odd e) in the same block, so the
             * gates' latency overlaps the rest; a token's lanes share the two addresses. */
            const ABT* gp = (e & 1) ? at32(bb, tt * (uint32_t)p.b_ld) : at32(ab, tt * (uint32_t)p.a_ld);
            const ABT g = *gp;
            const uint16_t q = *at32(qb, tt * (uint32_t)p.q_ld + e);
            const uint16_t k = *at32(kb, tt * (uint32_t)p.k_ld + e);
            const uint16_t v = *at32(vb, tt * (uint32_t)p.v_ld + e);
            const uint16_t z = *at32(zb, tt * (uint32_t)z_ld + e);
            sqk[(tid >> 7) * 2 * kGK + e]       = bf16_to_f32(q);
            sqk[(tid >> 7) * 2 * kGK + kGK + e] = bf16_to_f32(k);
            sv[tid] = bf16_to_f32(v);
            sz[tid] = bf16_to_f32(z);
            float gf;
            if constexpr (ABF) gf = g; else gf = bf16_to_f32(g);
            if (e == 0) sg[tid >> 7] = gf;
            if (e == 1) sbt[tid >> 7] = gf;
        }
        lds_barrier();
    };
    /* Normalise q and k (and form k.q for the output), apply the gate's activation, form the decay
     * and beta. Ends on a barrier with the chunk in LDS. */
    auto stage_finish = [&](int nt) {
        if (tid < nt * kGK) {
            const int tt = tid >> 7, e = tid & 127;
            const float xq = sqk[tt * 2 * kGK + e], xk = sqk[tt * 2 * kGK + kGK + e];
            const float s0 = wave_sum(xq * xq), s1 = wave_sum(xk * xk), s2 = wave_sum(xq * xk);
            if (lane == 0) {
                spart[(tid >> 6) * 3 + 0] = s0;
                spart[(tid >> 6) * 3 + 1] = s1;
                spart[(tid >> 6) * 3 + 2] = s2;
            }
            if (p.z) {
                const float xz = sz[tid];
                sz[tid] = p.act ? gdn_sigmoid(xz) : xz * gdn_sigmoid(xz);
            } else {
                sz[tid] = 1.0f;
            }
        }
        if (tid < nt) {
            const float g = -ealog * gdn_softplus(sg[tid] + dtb, p.spthr);
            sg[tid]  = g;
            seg[tid] = expf(g);
            sbt[tid] = gdn_sigmoid(sbt[tid]);
        }
        lds_barrier();
        if (tid < nt * kGK) {
            const int tt = tid >> 7, e = tid & 127;
            const float* sp = spart + tt * 6;
            const float qs = 1.0f / sqrtf(sp[0] + sp[3] + p.l2eps) * p.scale;
            const float ks = 1.0f / sqrtf(sp[1] + sp[4] + p.l2eps);
            sqk[tt * 2 * kGK + e]       *= qs;
            sqk[tt * 2 * kGK + kGK + e] *= ks;
            if (e == 0) skq[tt] = (sp[2] + sp[5]) * qs * ks;
        }
        lds_barrier();
    };

    /* The anchor's column comes from the stamp, a dependent load; the state is read from column 2
     * (no page shift, and every column of a non-paged caller) while the stamp is in flight, and
     * read again in the rare case the stamp names another slot. */
    float hs[kNJ][4];
    {
        const ST* src = S + (size_t)(ANC ? col[2] : pc_in) * p.st_slot + hoff;
#pragma unroll
        for (int j = 0; j < kNJ; ++j) st_ld4<SDT>(hs[j], at32(src, (uint32_t)(j * 4 * kTHR) + (uint32_t)eoff));
    }
    const uint32_t* nwp = (const uint32_t*)(p.nw ? p.nw : p.state);
    const uint32_t nw_word = *at32(nwp, (uint32_t)(p.nw_f32 || !p.nw ? rowf : (rowf >> 1)));
    if (T > 0) stage_load(0, T < kTC ? T : kTC);
    if (ANC) {
        const float mk = (float)fbs[1][kMark];
        const int m = (int)(mk + 0.5f) - 1;
        const int slot_in = col[3 - ((m >= 0 && m <= 2) ? m : 1)];
        if (slot_in != col[2]) {
            const ST* src = S + (size_t)slot_in * p.st_slot + hoff;
#pragma unroll
            for (int j = 0; j < kNJ; ++j)
                st_ld4<SDT>(hs[j], at32(src, (uint32_t)(j * 4 * kTHR) + (uint32_t)eoff));
        }
    }

    /* The replay records, behind the state in the load queue (the replay needs both). */
    if (ANC) {
        constexpr int RM = (kTmax * kFstr + kTHR - 1) / kTHR;
        ST rec[RM];
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const int i = tid + r * kTHR;
            rec[r] = *at32(fbs[1], (uint32_t)(i < na * kFstr ? i : 0));
        }
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const int i = tid + r * kTHR;
            if (i < na * kFstr) srec[i] = (float)rec[r];
        }
    }
    if (T > 0) stage_finish(T < kTC ? T : kTC);
    else if (ANC) lds_barrier();

    if (ANC) {
        /* Replay the previous step's accepted prefix from its records. Each 32-row group (access
         * j here) reads its own k copy and (g, beta), as libref and libr4d do. */
        const int jr = 2 * b0 + b1;
        for (int t = 0; t < na; ++t) {
            const float* f = srec + t * kFstr;
            float x[kNJ], eg[kNJ];
            v4float kj[kNJ];
#pragma unroll
            for (int j = 0; j < kNJ; ++j) {
                kj[j] = *(const v4float*)(f + j * kGK + k0);
                eg[j] = expf(f[kFgb + 2 * j]);
                float d = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) d += hs[j][e] * kj[j][e];
                x[j] = d;
            }
            const float w = bfly4(x, b0, b1);
            const int rowr = jr * RPJ + r0;
            const float egr = expf(f[kFgb + 2 * jr]);
            const float u = f[kFgb + 2 * jr + 1] * (f[kFvb + rowr] - egr * w);
            float uj[kNJ];
            uj[0] = swz<kBc4[0]>(u); uj[1] = swz<kBc4[1]>(u);
            uj[2] = swz<kBc4[2]>(u); uj[3] = swz<kBc4[3]>(u);
#pragma unroll
            for (int j = 0; j < kNJ; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) hs[j][e] = hs[j][e] * eg[j] + uj[j] * kj[j][e];
        }
        /* Publish the advanced anchor at column 2. */
        {
            ST* dst = S + (size_t)col[2] * p.st_slot + hoff;
#pragma unroll
            for (int j = 0; j < kNJ; ++j)
                st_st4<SDT>(at32(dst, (uint32_t)(j * 4 * kTHR) + (uint32_t)eoff), hs[j]);
        }
        /* Every read of the factor block (records and stamp) has returned before this point; the
         * stamps and this step's records are written after it. */
        if (tid == 0) {
            fbs[0][kMark] = (ST)1.0f;
            fbs[1][kMark] = (ST)2.0f;
            fbs[2][kMark] = (ST)3.0f;
        }
        if (T <= 0) return;
    }

    const float nwf = !p.nw ? 1.0f
                    : p.nw_f32 ? __uint_as_float(nw_word)
                               : bf16_to_f32((uint16_t)((rowf & 1) ? (nw_word >> 16) : (nw_word & 0xffffu)));
    const bool dup_f = ANC && (col[3] != col[4] || col[5] != col[4]);
    const bool has_oq = p.oq != nullptr;
    int step = 0;

    for (int t0 = 0; t0 < T; t0 += kTC) {
        const int nt = (T - t0) < kTC ? (T - t0) : kTC;
        if (t0 > 0) {
            lds_barrier();                         /* every wave is done with the last chunk */
            stage_load(t0, nt);
            stage_finish(nt);
        }

        for (int tt = 0; tt < nt; ++tt, ++step) {
            const int t = t0 + tt;
            const size_t tok = (size_t)(bos + t);
            const v4float qq = *(const v4float*)(sqk + tt * 2 * kGK + k0);
            const v4float kk = *(const v4float*)(sqk + tt * 2 * kGK + kGK + k0);
            const float eg = seg[tt], bt = sbt[tt], kq = skq[tt];

            /* S k and S q against the undecayed state; o = e^g S q + u (k.q) is S' q. */
            float x[2 * kNJ];
#pragma unroll
            for (int j = 0; j < kNJ; ++j) {
                float dk = 0.0f, dq = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) { dk += hs[j][e] * kk[e]; dq += hs[j][e] * qq[e]; }
                x[j] = dk;
                x[kNJ + j] = dq;
            }
            const float w = bfly8(x, b0, b1, b2);
            const float wo = cdna_xor_lane<1>(w);
            const float dk = b0 ? wo : w, dq = b0 ? w : wo;
            const float vr = sv[tt * kGV + rowf];
            const float u = bt * (vr - eg * dk);
            const float on = eg * dq + u * kq;
            float uj[kNJ];
            uj[0] = swz<kBc8[0]>(u); uj[1] = swz<kBc8[1]>(u);
            uj[2] = swz<kBc8[2]>(u); uj[3] = swz<kBc8[3]>(u);
#pragma unroll
            for (int j = 0; j < kNJ; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) hs[j][e] = hs[j][e] * eg + uj[j] * kk[e];

            if (ANC) {
                /* This token's record for the next step's replay: the first row of each 32-row
                 * group (r0 == 0) writes the group's k copy, thread 0 the (g, beta) pairs, and each
                 * row's lead lane its v. */
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    if (c != 1 && !dup_f) continue;
                    ST* f = fbs[c] + (size_t)t * kFstr;
                    if (r0 == 0) {
                        const float k4[4] = { kk[0], kk[1], kk[2], kk[3] };
#pragma unroll
                        for (int j = 0; j < kNJ; ++j) st_st4<SDT>(f + j * kGK + k0, k4);
                    }
                    if (tid == 0) {
#pragma unroll
                        for (int j = 0; j < kGrp; ++j) {
                            f[kFgb + 2 * j]     = (ST)sg[tt];
                            f[kFgb + 2 * j + 1] = (ST)bt;
                        }
                    }
                    if (lead) f[kFvb + rowf] = (ST)vr;
                }
            }

            /* The gated RMS norm over the head's 128 outputs. */
            const int buf = step & 1;
            const float ss = wave_sum(lead ? on * on : 0.0f);
            if (lane == 0) wred[buf][wv] = ss;
            lds_barrier();
            float tot = 0.0f;
#pragma unroll
            for (int i = 0; i < kNWV; ++i) tot += wred[buf][i];
            const float sc = 1.0f / sqrtf(tot / (float)kGV + p.neps);
            const uint16_t ob = f32_to_bf16(on * sc * nwf * sz[tt * kGV + rowf]);
            if (lead) *at32(p.o + (size_t)tok * p.o_ld + (size_t)h * kGV, (uint32_t)rowf) = ob;

            if (has_oq) {
                /* The E4M3 quantiser over the stored bf16 row: one group per (token, head). */
                const float ov = bf16_to_f32(ob);
                const float am = wave_max(lead ? fabsf(ov) : 0.0f);
                lds_barrier();                     /* every wave has read wred[buf] */
                if (lane == 0) wred[buf][wv] = am;
                lds_barrier();
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < kNWV; ++i) amax = fmaxf(amax, wred[buf][i]);
                const float top = p.oq_i8 ? 127.0f : 448.0f;
                const float qsc = amax > 0.0f ? amax / top : 1.0f;
                const float inv = 1.0f / qsc;
                if (tid == 0) p.os[tok * p.os_ld + h] = qsc;
                if (lead) {
                    const float c = fminf(fmaxf(ov * inv, -top), top);
                    p.oq[tok * p.oq_ld + (size_t)h * kGV + rowf] =
                        p.oq_i8 ? (uint8_t)f32_to_i8_rne(c) : f32_to_e4m3(c);
                }
            }

            if (!ANC) {
                const int so = p.sidx[(size_t)n * p.sidx_ld + (t < p.sw ? t : p.sw - 1)];
                if (so >= 0) {
                    ST* dst = S + (size_t)so * p.st_slot + hoff;
#pragma unroll
                    for (int j = 0; j < kNJ; ++j)
                        st_st4<SDT>(at32(dst, (uint32_t)(j * 4 * kTHR) + (uint32_t)eoff), hs[j]);
                }
            }
        }
    }
}

/* Token pitch of a per-token activation holding `width` elements a token, or -1. */
long long gdn_pitch(const RadTensor* t, long long width, long long* rows)
{
    if (!t || t->rank < 1 || width <= 0) return -1;
    if (t->stride[t->rank - 1] != 1 && t->shape[t->rank - 1] != 1) return -1;
    return cdna_rows_pitch(t, width, rows);
}

}  // namespace

/* Operands, in libref's order. */
enum { GRU_Q = 0, GRU_K, GRU_V, GRU_A, GRU_B, GRU_ALOG, GRU_DTB, GRU_STATE, GRU_SIDX, GRU_NACC,
       GRU_CU, GRU_Z, GRU_NW, GRU_O, GRU_OQ, GRU_OS };

extern "C" int cdna_rad_gdn_recurrent_update(const RadArgs* a, RadStream stream)
{
    if (!a || a->n_t < 14) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* q     = cdna_opt(a, GRU_Q);
    const RadTensor* k     = cdna_opt(a, GRU_K);
    const RadTensor* v     = cdna_opt(a, GRU_V);
    const RadTensor* ta    = cdna_opt(a, GRU_A);
    const RadTensor* tb    = cdna_opt(a, GRU_B);
    const RadTensor* alog  = cdna_opt(a, GRU_ALOG);
    const RadTensor* dtb   = cdna_opt(a, GRU_DTB);
    const RadTensor* state = cdna_opt(a, GRU_STATE);
    const RadTensor* sidx  = cdna_opt(a, GRU_SIDX);
    const RadTensor* nacc  = cdna_opt(a, GRU_NACC);
    const RadTensor* cu    = cdna_opt(a, GRU_CU);
    const RadTensor* z     = cdna_opt(a, GRU_Z);
    const RadTensor* nw    = cdna_opt(a, GRU_NW);
    const RadTensor* o     = cdna_opt(a, GRU_O);
    const RadTensor* oq    = a->n_t > GRU_OQ ? cdna_opt(a, GRU_OQ) : nullptr;
    const RadTensor* os    = a->n_t > GRU_OS ? cdna_opt(a, GRU_OS) : nullptr;
    if (!q || !k || !v || !ta || !tb || !alog || !dtb || !state || !sidx || !cu || !o)
        return CDNA_NO(RAD_E_INVAL);
    if ((oq != nullptr) != (os != nullptr)) return CDNA_NO(RAD_E_INVAL);

    const char* sf = cdna_gets(a, "state_form");
    int anc = 0;
    if (sf && std::strcmp(sf, "anchor") == 0) anc = 1;
    else if (sf && std::strcmp(sf, "per_candidate") != 0) return CDNA_NO(RAD_E_UNSUPPORTED);

    const long long K = cdna_geti_or(a, "head_k", 0), V = cdna_geti_or(a, "head_v", 0);
    if (K != kGK || V != kGV) return CDNA_NO(RAD_E_SHAPE);
    const char* act = cdna_gets(a, "act");
    int nact = 0;
    if (act && std::strcmp(act, "sigmoid") == 0) nact = 1;
    else if (act && std::strcmp(act, "silu") != 0) return CDNA_NO(RAD_E_INVAL);

    /* Dtypes: bf16 activations and output, bf16 or f32 gates, f32 A_log and dt_bias, f32 or bf16
     * norm gain, f32 or f16 state (the operand's dtype decides, as in libref). */
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || o->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    if (z && z->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (ta->dtype != tb->dtype || (ta->dtype != RAD_BF16 && ta->dtype != RAD_F32))
        return CDNA_NO(RAD_E_DTYPE);
    if (alog->dtype != RAD_F32 || dtb->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
    if (nw && nw->dtype != RAD_F32 && nw->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (state->dtype != RAD_F32 && state->dtype != RAD_F16) return CDNA_NO(RAD_E_DTYPE);
    if (cu->dtype != RAD_I32 || sidx->dtype != RAD_I32 || (nacc && nacc->dtype != RAD_I32))
        return CDNA_NO(RAD_E_DTYPE);
    /* E4M3 codes at 448 or int8 at 127, the code dtype picking the quantiser as the arch states
     * (rad_block_gdn_q.h). libref and libavx quantise int8 at 448 too, saturating most codes:
     * this side does not copy that. */
    if (oq && ((oq->dtype != RAD_F8E4M3 && oq->dtype != RAD_I8) || os->dtype != RAD_F32))
        return CDNA_NO(RAD_E_UNSUPPORTED);

    /* Head counts from the operands; `n_head_v` must agree when given. */
    long long Tk = 0, Tq = 0, Tkk = 0, To = 0;
    long long vw = 1;
    for (uint32_t i = 1; i < v->rank; ++i) vw *= v->shape[i];
    const long long nhv = cdna_geti_or(a, "n_head_v", 0);
    long long Hv = nhv > 0 ? nhv : (v->rank >= 3 ? v->shape[v->rank - 2] : vw / V);
    if (Hv <= 0) return CDNA_NO(RAD_E_SHAPE);
    const long long v_ld = gdn_pitch(v, Hv * V, &Tk);
    if (v_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (Tk <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long qw = cdna_numel(q) / Tk;
    if (qw <= 0 || qw % K) return CDNA_NO(RAD_E_SHAPE);
    const long long Hg = qw / K;
    if (Hv % Hg) return CDNA_NO(RAD_E_SHAPE);
    const long long q_ld = gdn_pitch(q, Hg * K, &Tq);
    const long long k_ld = gdn_pitch(k, Hg * K, &Tkk);
    const long long o_ld = gdn_pitch(o, Hv * V, &To);
    if (q_ld < 0 || k_ld < 0 || o_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (Tq != Tk || Tkk != Tk || To < Tk) return CDNA_NO(RAD_E_SHAPE);
    long long Ta = 0, Tb = 0;
    const long long a_ld = gdn_pitch(ta, Hv, &Ta), b_ld = gdn_pitch(tb, Hv, &Tb);
    if (a_ld < 0 || b_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (Ta < Tk || Tb < Tk) return CDNA_NO(RAD_E_SHAPE);
    long long z_ld = 0;
    if (z) {
        long long Tz = 0;
        z_ld = gdn_pitch(z, Hv * V, &Tz);
        if (z_ld < 0) return CDNA_NO(RAD_E_STRIDE);
        if (Tz < Tk) return CDNA_NO(RAD_E_SHAPE);
    }
    /* The kernel addresses a sequence's rows by 32-bit byte offsets from the sequence's first. */
    {
        long long ld = q_ld > k_ld ? q_ld : k_ld;
        ld = ld > v_ld ? ld : v_ld;
        ld = ld > z_ld ? ld : z_ld;
        ld = ld > a_ld ? ld : a_ld;
        ld = ld > b_ld ? ld : b_ld;
        if (Tk * ld * 4 >= (1LL << 32)) return CDNA_NO(RAD_E_SHAPE);
    }
    if (cdna_numel(alog) < Hv || cdna_numel(dtb) < Hv) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_contig(alog) || !cdna_contig(dtb)) return CDNA_NO(RAD_E_STRIDE);
    if (nw && (cdna_numel(nw) < V || !cdna_contig(nw))) return CDNA_NO(RAD_E_SHAPE);
    if (nw && !cdna_aligned(nw->data, 4)) return CDNA_NO(RAD_E_STRIDE);
    long long oq_ld = 0, os_ld = 0;
    if (oq) {
        long long Tq8 = 0, Ts = 0;
        oq_ld = gdn_pitch(oq, Hv * V, &Tq8);
        os_ld = gdn_pitch(os, Hv, &Ts);
        if (oq_ld < 0 || os_ld < 0) return CDNA_NO(RAD_E_STRIDE);
        if (Tq8 < Tk || Ts < Tk) return CDNA_NO(RAD_E_SHAPE);
    }

    /* Sequences from cu ([N+1]); state_idx is [N, W]. */
    if (cu->rank != 1 || cu->shape[0] < 2 || !cdna_contig(cu)) return CDNA_NO(RAD_E_SHAPE);
    const long long N = cu->shape[0] - 1;
    if (N > 65535 || Hv > 65535) return CDNA_NO(RAD_E_SHAPE);
    long long sw = 1, sidx_ld = 1;
    if (sidx->rank >= 2) {
        sw = sidx->shape[sidx->rank - 1];
        if (sidx->stride[sidx->rank - 1] != 1 && sw != 1) return CDNA_NO(RAD_E_STRIDE);
        sidx_ld = sidx->stride[sidx->rank - 2];
        if (cdna_numel(sidx) / sw < N) return CDNA_NO(RAD_E_SHAPE);
    } else {
        if (!cdna_contig(sidx) || cdna_numel(sidx) < N) return CDNA_NO(RAD_E_SHAPE);
        sw = cdna_numel(sidx) / N;
        sidx_ld = sw;
    }
    if (sw < 1) return CDNA_NO(RAD_E_SHAPE);
    if (nacc && (cdna_numel(nacc) < N || !cdna_contig(nacc))) return CDNA_NO(RAD_E_SHAPE);
    if (anc && sw < 6) return CDNA_NO(RAD_E_SHAPE);

    /* State [slots, Hv, V, K] with dense head blocks; slot and head strides come off the tensor so
     * a padded paged cache is served. */
    long long st_slot, st_head;
    if (state->rank >= 4) {
        const int r = (int)state->rank;
        if (state->shape[r - 1] != K || state->shape[r - 2] != V || state->shape[r - 3] != Hv)
            return CDNA_NO(RAD_E_SHAPE);
        if (state->stride[r - 1] != 1 || state->stride[r - 2] != K) return CDNA_NO(RAD_E_STRIDE);
        st_head = state->stride[r - 3];
        st_slot = state->stride[r - 4];
    } else {
        if (!cdna_contig(state) || cdna_numel(state) % (Hv * V * K)) return CDNA_NO(RAD_E_SHAPE);
        st_head = V * K;
        st_slot = Hv * V * K;
    }
    const int sdt = state->dtype == RAD_F16;
    const long long vec = 4;
    if (st_head % vec || st_slot % vec || !cdna_aligned(state->data, sdt ? 8 : 16)) return CDNA_NO(RAD_E_STRIDE);
    if (st_head < V * K) return CDNA_NO(RAD_E_STRIDE);

    GdnRuArgs p{};
    p.q = (const uint16_t*)q->data; p.k = (const uint16_t*)k->data; p.v = (const uint16_t*)v->data;
    p.q_ld = (long)q_ld; p.k_ld = (long)k_ld; p.v_ld = (long)v_ld;
    p.a = ta->data; p.b = tb->data; p.a_ld = (long)a_ld; p.b_ld = (long)b_ld;
    p.ab_f32 = ta->dtype == RAD_F32;
    p.alog = (const float*)alog->data; p.dtb = (const float*)dtb->data;
    p.state = state->data; p.st_slot = (long)st_slot; p.st_head = (long)st_head;
    p.cu = (const int*)cu->data; p.sidx = (const int*)sidx->data; p.sidx_ld = (long)sidx_ld;
    p.sw = (int)sw; p.nacc = nacc ? (const int*)nacc->data : nullptr;
    p.z = z ? (const uint16_t*)z->data : nullptr; p.z_ld = (long)z_ld;
    p.nw = nw ? nw->data : nullptr; p.nw_f32 = nw ? nw->dtype == RAD_F32 : 0;
    p.o = (uint16_t*)o->data; p.o_ld = (long)o_ld;
    p.oq = oq ? (uint8_t*)oq->data : nullptr; p.oq_ld = (long)oq_ld;
    p.oq_i8 = oq && oq->dtype == RAD_I8;
    p.os = os ? (float*)os->data : nullptr; p.os_ld = (long)os_ld;
    p.H = (int)Hv; p.grp = (int)(Hv / Hg);
    p.scale = (float)cdna_getf_or(a, "scale", 1.0);
    p.l2eps = (float)cdna_getf_or(a, "l2_eps", 1e-6);
    p.neps  = (float)cdna_getf_or(a, "eps", 1e-6);
    p.spthr = (float)cdna_getf_or(a, "softplus_thr", 20.0);
    p.act = nact;

    const dim3 grid((unsigned)N, (unsigned)Hv), block(kTHR);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
#define GRU_LAUNCH(SD, AN, AB) \
    CDNA_KLAUNCH(CDNA_KNAME((gdn_recurrent_kernel<SD, AN, AB>)), grid, block, s, p)
#define GRU_LAUNCH_AB(SD, AN) \
    do { if (p.ab_f32) GRU_LAUNCH(SD, AN, 1); else GRU_LAUNCH(SD, AN, 0); } while (0)
    if (sdt) { if (anc) GRU_LAUNCH_AB(1, 1); else GRU_LAUNCH_AB(1, 0); }
    else     { if (anc) GRU_LAUNCH_AB(0, 1); else GRU_LAUNCH_AB(0, 0); }
#undef GRU_LAUNCH_AB
#undef GRU_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
