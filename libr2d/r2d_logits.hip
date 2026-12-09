/* r2d_logits.hip -- the lm-head GEMM on RDNA2 (logits_gemm: bf16 activations and head, f32 logits).
 *
 *   logits[M, n_vocab] = hout[M, n_embd] @ head[n_vocab, n_embd]^T, f32 accumulate, f32 store.
 *
 * The sampler wants the head's plane uncollapsed, so this is its own kernel rather than a dtype on
 * the trunk GEMM: M is a handful of rows, n_vocab is the whole vocabulary, and every decode step
 * reads the entire head -- 508 MB at Qwen3.5's 248k x 1024. The kernel is shaped by that read: one
 * wave a vocabulary row, its K bf16 streamed through the lanes and dotted against the M activation
 * rows, which are staged once per block in LDS and reused by the block's eight waves.
 *
 * Numerics: f32 MACs in ascending k with no reassociation inside a lane, -ffp-contract=off, the
 * lanes' partial sums combined by a wave butterfly. libref sums a whole row in ascending k in one
 * thread; the butterfly differs from it in the last bits, which is what the op's f32 tolerance
 * covers. Only f32 is written and nothing is rounded below it.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"

namespace {

/* The widest activation row a block stages; a head wider than this is refused rather than tiled,
 * since every model this library serves has n_embd well inside it. */
constexpr int kLogitsMaxK = 2048;
/* 8 waves a block: 32 vocabulary rows at once. */
constexpr int kLogitsThreads = 256;
constexpr int kLogitsWaves   = kLogitsThreads / kWave;

/* One lane's 8 bf16 at k, as four dwords, zero past the end of the row. */
__device__ __forceinline__ void logits_row8(const uint16_t* __restrict__ p, int k, int K,
                                            bool aligned, uint32_t d[4]) {
    if (k + 8 <= K && aligned) {
        const r2d_u32x4 v = *(const __attribute__((address_space(1))) r2d_u32x4*)p;
        d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
        return;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = (k + 2 * i < K) ? ldg_u16(p + 2 * i) : 0u;
        const uint32_t hi = (k + 2 * i + 1 < K) ? ldg_u16(p + 2 * i + 1) : 0u;
        d[i] = lo | (hi << 16);
    }
}

/* MT activation rows at a time, one wave a vocabulary row. */
template <int MT, bool ALIGNED>
__global__ __launch_bounds__(kLogitsThreads) void logits_gemm_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, float* __restrict__ Y,
    int M, int NV, int K, int a_ld, int b_ld, int y_ld, int mbase) {
    __shared__ __align__(16) uint32_t sA[MT][kLogitsMaxK / 2];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int n    = (int)blockIdx.x * kLogitsWaves + wave;

    /* The block's activation stage: MT rows x K bf16, zero-padded to the 8-element (4-dword)
     * vector width so tail r2d_u32x4 loads never read uninitialized LDS bytes (NaN/Inf * 0 -> NaN). */
    const int stage_w = ((K + 7) / 8) * 4;
    for (int idx = tid; idx < MT * stage_w; idx += kLogitsThreads) {
        const int r = idx / stage_w;
        const int c = idx % stage_w;
        const int m = mbase + r;
        uint32_t w = 0u;
        if (m < M && c * 2 < K) {
            const uint16_t* ap = A + (size_t)m * a_ld + c * 2;
            const uint32_t lo = ldg_u16(ap);
            const uint32_t hi = (c * 2 + 1 < K) ? ldg_u16(ap + 1) : 0u;
            w = lo | (hi << 16);
        }
        sA[r][c] = w;
    }
    __syncthreads();

    if (n >= NV) return;

    const uint16_t* __restrict__ b_row = B + (size_t)n * b_ld;
    float acc[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) acc[r] = 0.0f;

    constexpr int kStepK = kWave * 8;
    for (int k0 = lane * 8; k0 < K; k0 += kStepK) {
        uint32_t bw[4];
        logits_row8(b_row + k0, k0, K, ALIGNED, bw);
        const int c0 = k0 / 2;
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            const r2d_u32x4 aw = *(const r2d_u32x4*)(&sA[r][c0]);
            float v = acc[r];
            v = v + bf16w_lo(aw.x) * bf16w_lo(bw[0]);
            v = v + bf16w_hi(aw.x) * bf16w_hi(bw[0]);
            v = v + bf16w_lo(aw.y) * bf16w_lo(bw[1]);
            v = v + bf16w_hi(aw.y) * bf16w_hi(bw[1]);
            v = v + bf16w_lo(aw.z) * bf16w_lo(bw[2]);
            v = v + bf16w_hi(aw.z) * bf16w_hi(bw[2]);
            v = v + bf16w_lo(aw.w) * bf16w_lo(bw[3]);
            v = v + bf16w_hi(aw.w) * bf16w_hi(bw[3]);
            acc[r] = v;
        }
    }

    /* Every lane runs the butterfly; lane 0 keeps the answer. */
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        const float tot = r2d_wave_sum(acc[r]);
        const int m = mbase + r;
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n] = tot;
    }
}

}  /* namespace */

/* logits_gemm schema: [x, lm_head, logits]. */
extern "C" int r2d_rad_logits_gemm(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dts = r2d_gets(a, "dtype");
    if (dts && std::strcmp(dts, "bf16") != 0) return R2D_NO(RAD_E_DTYPE);

    const RadTensor* X  = r2d_opt(a, 0);
    const RadTensor* H  = r2d_opt(a, 1);
    const RadTensor* LG = r2d_opt(a, 2);
    if (!X || !H || !LG) return R2D_NO(RAD_E_INVAL);
    if (!r2d_is_bf16(X) || !r2d_is_bf16(H)) return R2D_NO(RAD_E_DTYPE);
    if (LG->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);

    const long long NV = r2d_geti_or(a, "n_vocab", r2d_dim(H, (int)H->rank - 2));
    const long long K  = r2d_geti_or(a, "n_embd", r2d_dim(H, (int)H->rank - 1));
    if (NV < 1 || K < 1 || NV > 0x7fffffffLL || K > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if (K > kLogitsMaxK) return R2D_NO(RAD_E_UNSUPPORTED);

    const long long nel = r2d_numel(LG);
    if (nel < NV || nel % NV != 0) return R2D_NO(RAD_E_SHAPE);
    const long long M = nel / NV;
    if (M < 1) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(X) < M * K || r2d_numel(H) < NV * K) return R2D_NO(RAD_E_SHAPE);

    long long xrows = 0, hrows = 0, lrows = 0;
    const long long a_ld = r2d_rows_pitch(X, K, &xrows);
    const long long b_ld = r2d_rows_pitch(H, K, &hrows);
    const long long y_ld = r2d_rows_pitch(LG, NV, &lrows);
    if (a_ld < K || b_ld < K || y_ld < NV) return R2D_NO(RAD_E_STRIDE);
    if (xrows < M || hrows < NV || lrows < M) return R2D_NO(RAD_E_SHAPE);

    const bool aligned = r2d_aligned(r2d_p(X), 16) && r2d_aligned(r2d_p(H), 16) &&
                         ((a_ld % 8) == 0) && ((b_ld % 8) == 0);
    const hipStream_t st = (hipStream_t)stream;
    const unsigned grid = (unsigned)((NV + kLogitsWaves - 1) / kLogitsWaves);

#define R2D_LOGITS(MTV)                                                                           \
    do {                                                                                          \
        for (long long mb = 0; mb < M; mb += (MTV)) {                                             \
            if (aligned) {                                                                        \
                logits_gemm_kernel<MTV, true><<<grid, kLogitsThreads, 0, st>>>(                    \
                    (const uint16_t*)r2d_p(X), (const uint16_t*)r2d_p(H), (float*)r2d_wp(LG),      \
                    (int)M, (int)NV, (int)K, (int)a_ld, (int)b_ld, (int)y_ld, (int)mb);            \
            } else {                                                                              \
                logits_gemm_kernel<MTV, false><<<grid, kLogitsThreads, 0, st>>>(                   \
                    (const uint16_t*)r2d_p(X), (const uint16_t*)r2d_p(H), (float*)r2d_wp(LG),      \
                    (int)M, (int)NV, (int)K, (int)a_ld, (int)b_ld, (int)y_ld, (int)mb);            \
            }                                                                                     \
        }                                                                                         \
    } while (0)

    if (M <= 1)       R2D_LOGITS(1);
    else if (M <= 2)  R2D_LOGITS(2);
    else if (M <= 4)  R2D_LOGITS(4);
    else              R2D_LOGITS(8);
#undef R2D_LOGITS

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
