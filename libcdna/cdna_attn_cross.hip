/* cdna_attn_cross.hip -- MFMA flash attention over unpaged varlen rows for AMD CDNA1 (gfx908,
 * Instinct MI100, Wave64): `attn_cross` (each entry's queries reading a key run of their own,
 * cu_k) and a fast path for `attn_dense` (keys = the entry's own rows).
 *
 * Serves:
 *   - head_dim = 64, 128, 192, 256; any gqa; causal 0 or 1 (counted from each run's start)
 *   - bf16 q, k, v and out; i32 cu_seqlens (and cu_k); rows pitched (column slices of a fused
 *     projection) or packed; f32 softmax
 *   - attn_dense only without window / window_right / block / cu_div != 1; anything else goes to
 *     the scalar cdna_rad_attn_dense (cdna_attn_paged.hip).
 *
 * One block = 4 waves = (entry, query head, 64 * RW query rows); a wave owns 16 * RW rows. Keys
 * are staged KT at a time into LDS as f16, K as [key][dim] and V transposed as [dim][key]; the
 * next tile's global loads are issued into registers before the current tile's math.
 *
 * As in attn_prefill_mfma_kernel the products are transposed so a row's softmax state stays in
 * its four lanes (r, g = 0..3):
 *   S^T = K Q^T   (A = K fragment from LDS, B = Q fragment in registers, Q pre-scaled by
 *                  scale * log2 e so the softmax runs on exp2);
 *   O^T += V^T P^T (A = V^T fragment from LDS, B = P, which is already the S^T tile's layout).
 * Within a 32-dim block a lane reads dims 8g .. 8g+7 for two MFMA steps (the same permutation of
 * the dot product's terms for Q and K). P is rounded to f16 for the PV product; the row sum uses
 * the unrounded f32 exponentials.
 *
 * Grid: x = query tiles of all entries (an entry's tiles contiguous; a block finds its entry by a
 * wave-wide prefix sum over cu), y = query heads. Nothing is read back to the host.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

constexpr int kXWaves   = 4;
constexpr int kXThreads = kXWaves * kWave;

__device__ __forceinline__ uint4 xload8(const uint16_t* p, bool vec)
{
    if (vec) return *(const uint4*)p;
    uint4 r;
    r.x = (uint32_t)p[0] | ((uint32_t)p[1] << 16);
    r.y = (uint32_t)p[2] | ((uint32_t)p[3] << 16);
    r.z = (uint32_t)p[4] | ((uint32_t)p[5] << 16);
    r.w = (uint32_t)p[6] | ((uint32_t)p[7] << 16);
    return r;
}

__device__ __forceinline__ _Float16 bf_lo(uint32_t w) { return (_Float16)bf16_to_f32((uint16_t)(w & 0xffffu)); }
__device__ __forceinline__ _Float16 bf_hi(uint32_t w) { return (_Float16)bf16_to_f32((uint16_t)(w >> 16)); }

/* The entry and its first tile for flat query tile `tile`: entry s owns ceil(len_s / ROWS) tiles.
 * Wave-uniform; every wave computes it independently. Returns -1 past the last tile. */
__device__ __forceinline__ int xfind_entry(const int32_t* __restrict__ cu, int n_seq, int rows,
                                           int tile, int* tile_in_seq)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    int base = 0;
    for (int s0 = 0; s0 < n_seq; s0 += kWave) {
        const int s = s0 + lane;
        int nt = 0;
        if (s < n_seq) {
            const int len = cu[s + 1] - cu[s];
            nt = len > 0 ? (len + rows - 1) / rows : 0;
        }
        int incl = nt;
#pragma unroll
        for (int off = 1; off < kWave; off <<= 1) {
            const int o = __shfl_up(incl, off, kWave);
            if (lane >= off) incl += o;
        }
        const int total = __shfl(incl, kWave - 1, kWave);
        if (tile < base + total) {
            const unsigned long long hit = __ballot(base + incl > tile);
            const int first = __ffsll((long long)hit) - 1;
            const int excl = __shfl(incl - nt, first, kWave);
            *tile_in_seq = tile - base - excl;
            return s0 + first;
        }
        base += total;
    }
    return -1;
}

template <int HD, int RW, int KT>
__global__ void __launch_bounds__(kXThreads) CDNA_WAVES(HD <= 128 ? 2 : 1)
attn_xmfma_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                  const uint16_t* __restrict__ v, const int32_t* __restrict__ cu,
                  const int32_t* __restrict__ cuk, uint16_t* __restrict__ out,
                  int n_seq, int gqa, long long q_ld, long long k_ld, long long v_ld,
                  long long o_ld, float qscale, int causal, int vec)
{
    constexpr int ROWS = 16 * RW * kXWaves;
    constexpr int KP   = HD + 8;          /* sK row pitch in halves */
    constexpr int VP   = KT + 4;          /* sVt row pitch in halves */
    constexpr int NJ   = HD / 32;         /* 32-dim blocks: two S MFMA steps each */
    constexpr int NCH  = HD / 16;         /* 16-dim output chunks */
    constexpr int NT   = KT / 16;         /* 16-key subtiles a tile */
    constexpr int UPR  = HD / 8;          /* 8-dim units a key row */
    constexpr int NU   = KT * UPR / kXThreads;
    static_assert(KT * UPR % kXThreads == 0, "tile not a whole number of thread units");
    constexpr bool VPAIR = NU % 2 == 0;
    __shared__ __align__(16) _Float16 sK[KT * KP];
    __shared__ __align__(16) _Float16 sVt[HD * VP];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;
    const int r    = lane & 15, g = lane >> 4;
    const int h_q  = (int)blockIdx.y;
    const int h_kv = h_q / gqa;
    const bool vecq = vec & 1, veck = vec & 2, vecv = vec & 4, veco = vec & 8;

    int tis = 0;
    const int seq = xfind_entry(cu, n_seq, ROWS, (int)blockIdx.x, &tis);
    if (seq < 0) return;
    const int q0 = cu[seq], qlen = cu[seq + 1] - q0;
    const int k0 = cuk[seq];
    const int klen_all = cuk[seq + 1] - k0;
    const int tb = tis * ROWS;                        /* first row of the tile, in the entry */
    const int tl = (qlen - tb < ROWS) ? (qlen - tb) : ROWS;
    int kend = klen_all > 0 ? klen_all : 0;
    if (causal && tb + tl < kend) kend = tb + tl;     /* the tile's last row sees keys <= it */
    /* keys every row of the tile sees unmasked: below this, no mask is needed */
    int kfull = kend;
    if (causal && tb + 1 < kfull) kfull = tb + 1;

    /* Q fragments for this lane's rows: dims 32j + 8g .. +7, bf16 -> f16 scaled. */
    v4half qf[RW][NJ][2];
    int  qi[RW];
    bool rok[RW];
#pragma unroll
    for (int w = 0; w < RW; ++w) {
        qi[w]  = tb + wid * 16 * RW + w * 16 + r;
        rok[w] = qi[w] < qlen;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (rok[w])
                raw = xload8(q + (long long)(q0 + qi[w]) * q_ld + (long long)h_q * HD + 32 * j + 8 * g, vecq);
            const uint32_t w4[4] = { raw.x, raw.y, raw.z, raw.w };
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                qf[w][j][h][0] = (_Float16)(bf16_to_f32((uint16_t)(w4[2 * h] & 0xffffu)) * qscale);
                qf[w][j][h][1] = (_Float16)(bf16_to_f32((uint16_t)(w4[2 * h] >> 16)) * qscale);
                qf[w][j][h][2] = (_Float16)(bf16_to_f32((uint16_t)(w4[2 * h + 1] & 0xffffu)) * qscale);
                qf[w][j][h][3] = (_Float16)(bf16_to_f32((uint16_t)(w4[2 * h + 1] >> 16)) * qscale);
            }
        }
    }

    float m_i[RW], l_i[RW];
    v4float o[RW][NCH];
#pragma unroll
    for (int w = 0; w < RW; ++w) {
        m_i[w] = -INFINITY;
        l_i[w] = 0.0f;
#pragma unroll
        for (int c = 0; c < NCH; ++c) o[w][c] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint16_t* kbase = k + (long long)k0 * k_ld + (long long)h_kv * HD;
    const uint16_t* vbase = v + (long long)k0 * v_ld + (long long)h_kv * HD;

    /* Register prefetch of one tile: K units row-major (dim-fastest, coalesced), V units
     * key-fastest (so the transposed LDS stores of a wave land on consecutive keys). */
    uint4 pk[NU], pv[NU];
    /* V unit u's key and first dim. With an even unit count a thread owns key pairs (2 tp, 2 tp + 1)
     * so the transposed stores are 4 bytes. */
    auto vunit = [&](int u, int& t, int& d0) {
        if constexpr (VPAIR) {
            const int pi = tid + (u >> 1) * kXThreads;
            t  = 2 * (pi % (KT / 2)) + (u & 1);
            d0 = (pi / (KT / 2)) * 8;
        } else {
            const int idx = tid + u * kXThreads;
            t  = idx % KT;
            d0 = (idx / KT) * 8;
        }
    };
    auto fetch = [&](int kt0) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + u * kXThreads;
            {
                const int t = idx / UPR, d0 = (idx % UPR) * 8;
                pk[u] = (kt0 + t < kend) ? xload8(kbase + (long long)(kt0 + t) * k_ld + d0, veck)
                                         : make_uint4(0u, 0u, 0u, 0u);
            }
            {
                int t, d0;
                vunit(u, t, d0);
                pv[u] = (kt0 + t < kend) ? xload8(vbase + (long long)(kt0 + t) * v_ld + d0, vecv)
                                         : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if (kend > 0) fetch(0);
    for (int kt0 = 0; kt0 < kend; kt0 += KT) {
        __syncthreads();                              /* the previous tile's readers are done */
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + u * kXThreads;
            {
                const int t = idx / UPR, d0 = (idx % UPR) * 8;
                const uint32_t w4[4] = { pk[u].x, pk[u].y, pk[u].z, pk[u].w };
                v4half a, b;
                a[0] = bf_lo(w4[0]); a[1] = bf_hi(w4[0]); a[2] = bf_lo(w4[1]); a[3] = bf_hi(w4[1]);
                b[0] = bf_lo(w4[2]); b[1] = bf_hi(w4[2]); b[2] = bf_lo(w4[3]); b[3] = bf_hi(w4[3]);
                *(v4half*)(sK + t * KP + d0)     = a;
                *(v4half*)(sK + t * KP + d0 + 4) = b;
            }
            if constexpr (!VPAIR) {
                int t, d0;
                vunit(u, t, d0);
                const uint32_t w4[4] = { pv[u].x, pv[u].y, pv[u].z, pv[u].w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    sVt[(d0 + 2 * e) * VP + t]     = bf_lo(w4[e]);
                    sVt[(d0 + 2 * e + 1) * VP + t] = bf_hi(w4[e]);
                }
            }
        }
        if constexpr (VPAIR) {
#pragma unroll
            for (int u = 0; u < NU; u += 2) {
                int t, d0;
                vunit(u, t, d0);
                const uint32_t a4[4] = { pv[u].x, pv[u].y, pv[u].z, pv[u].w };
                const uint32_t b4[4] = { pv[u + 1].x, pv[u + 1].y, pv[u + 1].z, pv[u + 1].w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    v2half lo, hi;
                    lo[0] = bf_lo(a4[e]); lo[1] = bf_lo(b4[e]);
                    hi[0] = bf_hi(a4[e]); hi[1] = bf_hi(b4[e]);
                    *(v2half*)(sVt + (d0 + 2 * e) * VP + t)     = lo;
                    *(v2half*)(sVt + (d0 + 2 * e + 1) * VP + t) = hi;
                }
            }
        }
        __syncthreads();
        if (kt0 + KT < kend) fetch(kt0 + KT);         /* in flight under this tile's math */

        /* S^T for the tile. */
        v4float sc[RW][NT];
#pragma unroll
        for (int w = 0; w < RW; ++w)
#pragma unroll
            for (int t = 0; t < NT; ++t) sc[w][t] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const _Float16* kp = sK + (16 * t + r) * KP + 32 * j + 8 * g;
                const v4half ka = *(const v4half*)kp, kb = *(const v4half*)(kp + 4);
#pragma unroll
                for (int w = 0; w < RW; ++w) {
                    sc[w][t] = mfma_f16(ka, qf[w][j][0], sc[w][t]);
                    sc[w][t] = mfma_f16(kb, qf[w][j][1], sc[w][t]);
                }
            }
        }

        const bool need_mask = kt0 + KT > kfull;      /* block-uniform */
        v4half pf[RW][NT];
#pragma unroll
        for (int w = 0; w < RW; ++w) {
            if (need_mask) {
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int kj = kt0 + 16 * t + 4 * g + e;
                        const bool ok = kj < kend && (!causal || kj <= qi[w]);
                        sc[w][t][e] = ok ? sc[w][t][e] : -INFINITY;
                    }
            }
            float tmax = -INFINITY;
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int e = 0; e < 4; ++e) tmax = fmaxf(tmax, sc[w][t][e]);
            tmax = fmaxf(tmax, __shfl_xor(tmax, 16, kWave));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 32, kWave));
            const float m_new = fmaxf(m_i[w], tmax);
            const bool  dead  = m_new == -INFINITY;
            const float alpha = dead ? 1.0f : exp2f(m_i[w] - m_new);
            float psum = 0.0f;
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float p = dead ? 0.0f : exp2f(sc[w][t][e] - m_new);
                    psum += p;
                    pf[w][t][e] = (_Float16)p;
                }
            l_i[w] = l_i[w] * alpha + psum;
            m_i[w] = m_new;
            if (__ballot(alpha != 1.0f)) {
#pragma unroll
                for (int c = 0; c < NCH; ++c) o[w][c] *= alpha;
            }
        }

        /* O^T += V^T P^T. */
#pragma unroll
        for (int c = 0; c < NCH; ++c)
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const v4half va = *(const v4half*)(sVt + (16 * c + r) * VP + 16 * t + 4 * g);
#pragma unroll
                for (int w = 0; w < RW; ++w) o[w][c] = mfma_f16(va, pf[w][t], o[w][c]);
            }
    }

#pragma unroll
    for (int w = 0; w < RW; ++w) {
        float l = l_i[w];
        l += __shfl_xor(l, 16, kWave);
        l += __shfl_xor(l, 32, kWave);
        if (!rok[w]) continue;
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        uint16_t* dst = out + (long long)(q0 + qi[w]) * o_ld + (long long)h_q * HD;
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            const int d = 16 * c + 4 * g;
            const uint16_t b0 = f32_to_bf16(o[w][c][0] * inv_l), b1 = f32_to_bf16(o[w][c][1] * inv_l);
            const uint16_t b2 = f32_to_bf16(o[w][c][2] * inv_l), b3 = f32_to_bf16(o[w][c][3] * inv_l);
            if (veco) {
                *(uint2*)(dst + d) = make_uint2((uint32_t)b0 | ((uint32_t)b1 << 16),
                                                (uint32_t)b2 | ((uint32_t)b3 << 16));
            } else {
                dst[d] = b0; dst[d + 1] = b1; dst[d + 2] = b2; dst[d + 3] = b3;
            }
        }
    }
}

struct XAttn {
    const RadTensor *q, *k, *v, *cu, *cuk, *o;
    long long hd, gqa, causal, total, nh, hk, q_ld, k_ld, v_ld, o_ld;
    long long tk, tv, to, hv, ho;
    float scale;
};

/* Validate and launch. Returns RAD_E_UNSUPPORTED (nothing launched) for a head size it does not
 * compile. */
static int xattn_launch(const XAttn& x, RadStream stream)
{
    const int n_seq = (int)(x.cu->shape[0] - 1);
    const int hd = (int)x.hd;
    auto al = [](const RadTensor* t, long long ld) {
        return cdna_aligned(cdna_p(t), 16) && (ld % 8) == 0;
    };
    const int vec = (al(x.q, x.q_ld) ? 1 : 0) | (al(x.k, x.k_ld) ? 2 : 0) |
                    (al(x.v, x.v_ld) ? 4 : 0) | ((cdna_aligned(cdna_p(x.o), 8) && x.o_ld % 4 == 0) ? 8 : 0);
    const float qscale = x.scale * 1.44269504088896340736f;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    /* 64 rows a block, 32 keys a tile: measured best at head_dim 128 on MI100 (RW = 2 or KT = 64
     * cost occupancy). */
#define XLAUNCH(HDV, RWV, KTV)                                                                    \
    do {                                                                                          \
        constexpr int rows = 16 * (RWV) * kXWaves;                                                \
        const dim3 grid((unsigned)((x.total + rows - 1) / rows + n_seq), (unsigned)x.nh);          \
        CDNA_KLAUNCH(CDNA_KNAME((attn_xmfma_kernel<HDV, RWV, KTV>)), grid, dim3(kXThreads), s,     \
                     (const uint16_t*)cdna_p(x.q), (const uint16_t*)cdna_p(x.k),                  \
                     (const uint16_t*)cdna_p(x.v), (const int32_t*)cdna_p(x.cu),                  \
                     (const int32_t*)cdna_p(x.cuk), (uint16_t*)cdna_p(x.o), n_seq, (int)x.gqa,    \
                     x.q_ld, x.k_ld, x.v_ld, x.o_ld, qscale, (int)x.causal, vec);                 \
    } while (0)
    switch (hd) {
    case 64:  XLAUNCH(64, 1, 32); break;
    case 128: XLAUNCH(128, 1, 32); break;
    case 192: XLAUNCH(192, 1, 32); break;
    case 256: XLAUNCH(256, 1, 32); break;
    default:  return RAD_E_UNSUPPORTED;
    }
#undef XLAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

static bool xattn_heads(XAttn& x)
{
    return cdna_head_rows(x.q, x.hd, &x.total, &x.nh, &x.q_ld) &&
           cdna_head_rows(x.k, x.hd, &x.tk, &x.hk, &x.k_ld) &&
           cdna_head_rows(x.v, x.hd, &x.tv, &x.hv, &x.v_ld) &&
           cdna_head_rows(x.o, x.hd, &x.to, &x.ho, &x.o_ld);
}

}  // namespace

/* attn_cross: q, k, v, cu_seqlens, cu_k, out. */
extern "C" int cdna_rad_attn_cross(const RadArgs* a, RadStream stream)
{
    XAttn x{};
    x.q = cdna_opt(a, 0); x.k = cdna_opt(a, 1); x.v = cdna_opt(a, 2);
    x.cu = cdna_opt(a, 3); x.cuk = cdna_opt(a, 4); x.o = cdna_opt(a, 5);
    if (!x.q || !x.k || !x.v || !x.cu || !x.cuk || !x.o) return CDNA_NO(RAD_E_INVAL);
    if (x.q->dtype != RAD_BF16 || x.k->dtype != RAD_BF16 || x.v->dtype != RAD_BF16 ||
        x.o->dtype != RAD_BF16 || x.cu->dtype != RAD_I32 || x.cuk->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);
    if (!cdna_contig(x.cu) || x.cu->rank != 1 || x.cu->shape[0] < 2 || !cdna_contig(x.cuk) ||
        cdna_numel(x.cuk) < x.cu->shape[0])
        return CDNA_NO(RAD_E_SHAPE);
    x.hd     = cdna_geti_or(a, "head_dim", 0);
    x.gqa    = cdna_geti_or(a, "gqa", 1);
    x.causal = cdna_geti_or(a, "causal", 0);
    if (x.hd <= 0 || x.gqa <= 0 || x.causal < 0 || x.causal > 1) return CDNA_NO(RAD_E_SHAPE);
    if (x.hd != 64 && x.hd != 128 && x.hd != 192 && x.hd != 256) return CDNA_NO(RAD_E_UNSUPPORTED);
    if (!xattn_heads(x)) return CDNA_NO(RAD_E_STRIDE);
    if (x.hv != x.hk || x.ho != x.nh || x.hk * x.gqa != x.nh || x.to < x.total || x.total <= 0)
        return CDNA_NO(RAD_E_SHAPE);
    x.scale = (float)cdna_getf_or(a, "scale", 1.0 / sqrt((double)x.hd));
    return xattn_launch(x, stream);
}

/* attn_dense through the MFMA kernel (keys = the entry's own rows, cu_k = cu_seqlens) when it
 * asks for nothing the kernel lacks; otherwise the scalar kernel. */
extern "C" int cdna_rad_attn_dense_mfma(const RadArgs* a, RadStream stream)
{
    XAttn x{};
    x.q = cdna_opt(a, 0); x.k = cdna_opt(a, 1); x.v = cdna_opt(a, 2);
    x.cu = cdna_opt(a, 3); x.cuk = x.cu; x.o = cdna_opt(a, 4);
    if (!x.q || !x.k || !x.v || !x.cu || !x.o) return CDNA_NO(RAD_E_INVAL);
    x.hd     = cdna_geti_or(a, "head_dim", 0);
    x.gqa    = cdna_geti_or(a, "gqa", 1);
    x.causal = cdna_geti_or(a, "causal", 0);
    const bool plain = cdna_geti_or(a, "window", 0) == 0 && cdna_geti_or(a, "window_right", 0) == 0 &&
                       cdna_geti_or(a, "block", 0) == 0 && cdna_geti_or(a, "cu_div", 1) == 1;
    const bool hd_ok = x.hd == 64 || x.hd == 128 || x.hd == 192 || x.hd == 256;
    if (!plain || !hd_ok || x.gqa <= 0 || x.causal < 0 || x.causal > 1 ||
        x.q->dtype != RAD_BF16 || x.k->dtype != RAD_BF16 || x.v->dtype != RAD_BF16 ||
        x.o->dtype != RAD_BF16 || x.cu->dtype != RAD_I32 || !cdna_contig(x.cu) ||
        x.cu->rank != 1 || x.cu->shape[0] < 2 || !xattn_heads(x))
        return cdna_rad_attn_dense(a, stream);
    if (x.hv != x.hk || x.ho != x.nh || x.hk * x.gqa != x.nh || x.tk < x.total ||
        x.tv < x.total || x.to < x.total || x.total <= 0)
        return cdna_rad_attn_dense(a, stream);
    x.scale = (float)cdna_getf_or(a, "scale", 1.0 / sqrt((double)x.hd));
    return xattn_launch(x, stream);
}
