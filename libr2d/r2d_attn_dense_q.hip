/* r2d_attn_dense_q.hip -- query-tiled dense attention on RDNA2 (attn_dense, bf16, non-causal).
 *
 * What r2d_attn_dense.hip is not: that kernel gives one wave a (query row, query head) and splits
 * the head over the lanes, so every key it reads serves one row. Measured on gfx1031 at 4096
 * patches (a 1024 x 1024 image) it costs 63 ms an encoder layer against 4.7 TFLOP/s of GEMM in the
 * same layer, because the layer streams 100 MB of K and V rather than amortizing them.
 *
 * This kernel turns the mapping around: one *thread* owns one query row and the head's whole
 * head_dim lives in its registers (q, the f32 accumulator, the running max and sum), while the
 * lanes of a wave are 32 consecutive rows of one head, all at the same key at the same time. A key
 * is therefore one address for the whole wave -- a broadcast load, not 32 reads -- and the dot is
 * a serial f32 chain inside the lane with no cross-lane reduction at all, which is the one shape
 * that spends nothing on shuffles. 16 query rows to a wave of dots and 8 rows of loads come out of
 * it: the same encoder pass measured 8 to 10 ms a layer.
 *
 * The mask stays exactly r2d_attn_dense.hip's, per row rather than per wave: a thread resolves its
 * own segment from `cu`, its causal bound, `window`, `window_right` and `block` as bounds, and
 * `cu_div` as the scale on `cu`. Only the non-causal geometry claims this row (a tower's), because
 * that is where every lane walks the same key range; a causal one keeps the wave-a-row kernel,
 * where the bounds are uniform and the tail lanes are not idle.
 *
 * Head 72 -- Qwen3.5-9B's vision tower, the width a lane split cannot serve -- is this same shape
 * with 72 for 64, because a shape that keeps the head whole in a thread never divides the head by
 * the wave's width: 72 is not a multiple of 32 and nothing here asks it to be, and no element is
 * padded, loaded past or masked out at a lane. 72 is nine whole 16-byte reads, so the nine
 * `row_load` / `row_dot` / `row_axpy` steps cover the head exactly.
 *
 * The two designs a lane split would offer for this width both lose here, and by the geometry
 * rather than by taste. Eight lanes a head, nine elements a lane and four heads a wave does put
 * all 32 lanes to work, but a wave then holds four heads of ONE query row, so the key row serves
 * that row alone: 1152 bytes of K and V buy 576 multiply-adds there against 4608 here out of 288,
 * one thirty-second the arithmetic a byte, and the lane's dot becomes eight partial chains that
 * total in an order libref's does not use. Padding the head to 128 and reusing the four elements
 * a lane width is worse still: 72 is 18 lanes of four, so 14 of 32 lanes idle and 512 bytes buy
 * 144 multiply-adds, and the q, k and v reads have to be guarded at the tail as well. A non-causal
 * tower has every row reading every key, which is exactly the geometry where the head belongs in a
 * thread and the keys belong to the wave.
 *
 * Numerics: q and k are widened exactly, the dot is an f32 chain in ascending element order, the
 * softmax is f32 with exp2 (the hardware transcendental) and the log2(e) factor, and only the
 * output is rounded, once. libref takes a max pass and then an exp pass; a one-pass online softmax
 * differs from it in the last bits of the rescale, not in the method. The dot and the value
 * accumulation themselves are libref's order element for element, at 72 as at 64: the whole width
 * is in one lane, so no butterfly reorders the sum.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"

namespace {

constexpr float kLog2e = 1.4426950408889634f;

/* A head's bf16 into floats, eight at a time: HD / 8 16-byte reads when the pitch allows, HD / 2
 * four-byte ones otherwise (a head that is a column slice of an odd-width plane). */
template <int HD, bool VEC>
__device__ __forceinline__ void row_load(const uint16_t* __restrict__ p, float* __restrict__ v) {
    if constexpr (VEC) {
        static_assert(HD % 8 == 0, "16-byte reads take eight elements");
#pragma unroll
        for (int i = 0; i < HD / 8; ++i) {
            const r2d_u32x4 w = *(const __attribute__((address_space(1))) r2d_u32x4*)(p + 8 * i);
            v[8 * i + 0] = bf16w_lo(w.x);  v[8 * i + 1] = bf16w_hi(w.x);
            v[8 * i + 2] = bf16w_lo(w.y);  v[8 * i + 3] = bf16w_hi(w.y);
            v[8 * i + 4] = bf16w_lo(w.z);  v[8 * i + 5] = bf16w_hi(w.z);
            v[8 * i + 6] = bf16w_lo(w.w);  v[8 * i + 7] = bf16w_hi(w.w);
        }
    } else {
#pragma unroll
        for (int i = 0; i < HD / 2; ++i) {
            const uint32_t w = ldg_u32((const uint32_t*)(p + 2 * i));
            v[2 * i]     = bf16w_lo(w);
            v[2 * i + 1] = bf16w_hi(w);
        }
    }
}

/* The dot of a key row against the row's q, in ascending element order. The key is streamed eight
 * elements at a time, so only eight of its registers are live. */
template <int HD, bool VEC>
__device__ __forceinline__ float row_dot(const uint16_t* __restrict__ p, const float* __restrict__ q) {
    float s = 0.0f;
    if constexpr (VEC) {
#pragma unroll
        for (int i = 0; i < HD / 8; ++i) {
            const r2d_u32x4 w = *(const __attribute__((address_space(1))) r2d_u32x4*)(p + 8 * i);
            s = s + q[8 * i + 0] * bf16w_lo(w.x);
            s = s + q[8 * i + 1] * bf16w_hi(w.x);
            s = s + q[8 * i + 2] * bf16w_lo(w.y);
            s = s + q[8 * i + 3] * bf16w_hi(w.y);
            s = s + q[8 * i + 4] * bf16w_lo(w.z);
            s = s + q[8 * i + 5] * bf16w_hi(w.z);
            s = s + q[8 * i + 6] * bf16w_lo(w.w);
            s = s + q[8 * i + 7] * bf16w_hi(w.w);
        }
    } else {
#pragma unroll
        for (int i = 0; i < HD / 2; ++i) {
            const uint32_t w = ldg_u32((const uint32_t*)(p + 2 * i));
            s = s + q[2 * i] * bf16w_lo(w);
            s = s + q[2 * i + 1] * bf16w_hi(w);
        }
    }
    return s;
}

/* acc += p * row, the value accumulation, eight elements at a time. */
template <int HD, bool VEC>
__device__ __forceinline__ void row_axpy(float* __restrict__ acc, const uint16_t* __restrict__ p,
                                         float w) {
    if constexpr (VEC) {
#pragma unroll
        for (int i = 0; i < HD / 8; ++i) {
            const r2d_u32x4 v = *(const __attribute__((address_space(1))) r2d_u32x4*)(p + 8 * i);
            acc[8 * i + 0] = acc[8 * i + 0] + w * bf16w_lo(v.x);
            acc[8 * i + 1] = acc[8 * i + 1] + w * bf16w_hi(v.x);
            acc[8 * i + 2] = acc[8 * i + 2] + w * bf16w_lo(v.y);
            acc[8 * i + 3] = acc[8 * i + 3] + w * bf16w_hi(v.y);
            acc[8 * i + 4] = acc[8 * i + 4] + w * bf16w_lo(v.z);
            acc[8 * i + 5] = acc[8 * i + 5] + w * bf16w_hi(v.z);
            acc[8 * i + 6] = acc[8 * i + 6] + w * bf16w_lo(v.w);
            acc[8 * i + 7] = acc[8 * i + 7] + w * bf16w_hi(v.w);
        }
    } else {
#pragma unroll
        for (int i = 0; i < HD / 2; ++i) {
            const uint32_t v = ldg_u32((const uint32_t*)(p + 2 * i));
            acc[2 * i]     = acc[2 * i]     + w * bf16w_lo(v);
            acc[2 * i + 1] = acc[2 * i + 1] + w * bf16w_hi(v);
        }
    }
}

__device__ __forceinline__ float q_exp(float x) { return __builtin_amdgcn_exp2f(x * kLog2e); }

/* One thread a query row, its head's whole width in registers. `unit` orders rows inside a head,
 * so the lanes of a wave are consecutive rows of one head and a key row is one address for all of
 * them. */
template <int HD, bool VEC>
__global__ __launch_bounds__(256) void attn_dense_q_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const int32_t* __restrict__ cus,
    uint16_t* __restrict__ out, int rows, int q_heads, int kv_heads, int gqa, int hd,
    int causal, int window, int wright, int block, int cdiv, float scale,
    int n_seq, int q_len, int q_hs, int q_ts, int kv_hs, int kv_ts, int o_hs, int o_ts) {
    const int unit = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int h    = unit / rows;
    const int tok  = unit % rows;
    if (h >= q_heads) return;
    const int kh = h / gqa;

    /* The owning segment, its bounds, and this row's index inside it. */
    int s = 0, b0 = 0, b1 = 0;
    if (cus) {
        while (s + 1 < n_seq && *(const volatile int32_t*)(cus + s + 1) / cdiv <= tok) ++s;
        b0 = *(const volatile int32_t*)(cus + s) / cdiv;
        b1 = *(const volatile int32_t*)(cus + s + 1) / cdiv;
    } else {
        const int seg = q_len > 0 ? q_len : rows;
        s  = tok / seg;
        b0 = s * seg;
        b1 = b0 + seg;
    }
    if (b0 < 0) b0 = 0;
    if (b1 > rows) b1 = rows;
    if (tok < b0 || tok >= b1) return;

    long long jlo = b0;
    long long jhi = causal ? (long long)tok + 1 : (long long)b1;
    if (window > 0) {
        const long long lo = (long long)tok - window + 1;
        if (lo > jlo) jlo = lo;
        if (!causal) {
            const long long hi = (long long)tok + (wright > 0 ? wright : window);
            if (hi < jhi) jhi = hi;
        }
    }
    if (block > 0) {
        const long long blk = b0 + ((long long)tok - b0) / block * block;
        if (blk > jlo) jlo = blk;
        const long long bhi = blk + block;
        if (bhi < jhi) jhi = bhi;
    }
    if (jlo < b0) jlo = b0;
    if (jhi > b1) jhi = b1;

    uint16_t* op = out + (long long)tok * o_ts + (long long)h * o_hs;
    if (jhi <= jlo) {
#pragma unroll
        for (int d = 0; d < HD; ++d) op[d] = 0;
        return;
    }

    float qf[HD];
    row_load<HD, VEC>(q + (long long)tok * q_ts + (long long)h * q_hs, qf);

    float acc[HD];
#pragma unroll
    for (int d = 0; d < HD; ++d) acc[d] = 0.0f;
    float m = -INFINITY, l = 0.0f;

    const long long k_base = (long long)kh * kv_hs;
    for (long long j = jlo; j < jhi; ++j) {
        const uint16_t* kp = k + j * kv_ts + k_base;
        const float dot = row_dot<HD, VEC>(kp, qf) * scale;

        /* Online softmax: a new maximum rescales what has been accumulated. */
        if (dot > m) {
            const float corr = q_exp(m - dot);
#pragma unroll
            for (int d = 0; d < HD; ++d) acc[d] = acc[d] * corr;
            l *= corr;
            m = dot;
        }
        const float p = q_exp(dot - m);
        l += p;
        row_axpy<HD, VEC>(acc, v + j * kv_ts + k_base, p);
    }

    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
    for (int d = 0; d < HD; d += 2) {
        const uint32_t w = (uint32_t)f32_to_bf16(acc[d] * inv) |
                           ((uint32_t)f32_to_bf16(acc[d + 1] * inv) << 16);
        ((uint32_t*)op)[d / 2] = w;
    }
}

}  /* namespace */

/* attn_dense schema: [q, k, v, cu_seqlens, out]. Same operands, pitches and mask as
 * r2d_rad_attn_dense; this entry is the query-tiled shape at the two head widths it is instantiated
 * for, 64 and a tower's 72, and the row's constraints keep it to the non-causal geometry such a
 * tower issues. */
extern "C" int r2d_rad_attn_dense_q(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const RadTensor* Q  = r2d_opt(a, 0);
    const RadTensor* K  = r2d_opt(a, 1);
    const RadTensor* V  = r2d_opt(a, 2);
    const RadTensor* CU = r2d_opt(a, 3);
    const RadTensor* O  = r2d_opt(a, 4);
    if (!Q || !K || !V || !O) return R2D_NO(RAD_E_INVAL);
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 ||
        O->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);

    const char* dts = r2d_gets(a, "dtype");
    if (dts && rad_dtype_parse(dts) != (uint32_t)RAD_BF16) return R2D_NO(RAD_E_DTYPE);

    const long long hd    = r2d_geti_or(a, "head_dim", r2d_dim(Q, -1));
    const long long gqa   = r2d_geti_or(a, "gqa", 1);
    const long long causal = r2d_geti_or(a, "causal", 0);
    const long long window = r2d_geti_or(a, "window", 0);
    const long long wright = r2d_geti_or(a, "window_right", 0);
    const long long block  = r2d_geti_or(a, "block", 0);
    const long long cdiv   = r2d_geti_or(a, "cu_div", 1);
    /* The two widths this shape is instantiated for. Nothing here divides the head, so a width
     * that is not a multiple of the wave is not a case to pad -- it is simply another width. */
    if (hd != 64 && hd != 72) return R2D_NO(RAD_E_UNSUPPORTED);
    if (gqa < 1 || window < 0 || wright < 0 || block < 0 || cdiv < 1) return R2D_NO(RAD_E_SHAPE);
    if (wright > 0 && (causal || window == 0)) return R2D_NO(RAD_E_SHAPE);

    long long rows = 0, qh = 0, q_hs = 0, q_ts = 0;
    long long rows_k = 0, kvh = 0, k_hs = 0, k_ts = 0;
    long long rows_v = 0, kvhv = 0, v_hs = 0, v_ts = 0;
    long long rows_o = 0, oh = 0, o_hs = 0, o_ts = 0;
    if (!r2d_plane3(Q, hd, &rows, &qh, &q_hs, &q_ts)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_plane3(K, hd, &rows_k, &kvh, &k_hs, &k_ts)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_plane3(V, hd, &rows_v, &kvhv, &v_hs, &v_ts)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_plane3(O, hd, &rows_o, &oh, &o_hs, &o_ts)) return R2D_NO(RAD_E_SHAPE);
    if (kvh != kvhv || rows_k != rows || rows_v != rows || rows_o != rows || oh != qh)
        return R2D_NO(RAD_E_SHAPE);
    if (rows <= 0 || qh <= 0 || kvh <= 0 || qh % gqa != 0 || qh / gqa != kvh)
        return R2D_NO(RAD_E_SHAPE);
    if ((q_hs | q_ts | k_hs | k_ts | v_hs | v_ts | o_hs | o_ts) & 1) return R2D_NO(RAD_E_STRIDE);
    /* One pair of pitches walks both, since a lane reaches k and v at the same (row, head). A
     * caller that cuts them from planes of different pitches gets the row that reads each at its
     * own. */
    if (k_hs != v_hs || k_ts != v_ts) return R2D_NO(RAD_E_STRIDE);
    if (rows * qh > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);

    long long n_seq = 1, q_len = rows;
    if (CU) {
        if (CU->dtype != RAD_I32 && CU->dtype != RAD_U32) return R2D_NO(RAD_E_DTYPE);
        if (CU->rank < 1 || CU->stride[CU->rank - 1] != 1) return R2D_NO(RAD_E_STRIDE);
        const long long n = CU->shape[CU->rank - 1];
        if (n < 2) return R2D_NO(RAD_E_SHAPE);
        n_seq = n - 1;
        q_len = 0;
    }

    const float dflt_scale = 1.0f / std::sqrt((float)hd);
    const float scale = (float)rad_args_getf_or(a, "scale", (double)dflt_scale);

    /* A 16-byte read wants the row and head pitches in whole eights and the base aligned. */
    const bool vec = (q_ts % 8) == 0 && (k_ts % 8) == 0 && (q_hs % 8) == 0 && (k_hs % 8) == 0 &&
                     r2d_aligned(r2d_p(Q), 16) && r2d_aligned(r2d_p(K), 16) &&
                     r2d_aligned(r2d_p(V), 16);

    const long long units = rows * qh;
    const dim3 grid((unsigned)((units + 255) / 256));
    const dim3 blk(256u);
    const hipStream_t st = (hipStream_t)stream;
#define R2D_DENSE_Q(HD, VECP)                                                                   \
    attn_dense_q_kernel<HD, VECP><<<grid, blk, 0, st>>>(                                         \
        (const uint16_t*)Q->data, (const uint16_t*)K->data, (const uint16_t*)V->data,             \
        CU ? (const int32_t*)CU->data : nullptr, (uint16_t*)O->data, (int)rows, (int)qh,          \
        (int)kvh, (int)gqa, (int)hd, (int)causal, (int)window, (int)wright, (int)block,           \
        (int)cdiv, scale, (int)n_seq, (int)q_len, (int)q_hs, (int)q_ts, (int)k_hs, (int)k_ts,     \
        (int)o_hs, (int)o_ts)
    if (hd == 64) {
        if (vec) { R2D_DENSE_Q(64, true); } else { R2D_DENSE_Q(64, false); }
    } else {
        if (vec) { R2D_DENSE_Q(72, true); } else { R2D_DENSE_Q(72, false); }
    }
#undef R2D_DENSE_Q

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
