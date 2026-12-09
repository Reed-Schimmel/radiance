/* r2d_logits_i8.hip -- the lm head over an int8 head on RDNA2 (logits_gemm, bf16 activations,
 * i8 codes with a bf16 scale per 128 columns, f32 logits).
 *
 *   logits[M, n_vocab] = hout[M, n_embd] @ head[n_vocab, n_embd]^T
 *
 * The head is the model's largest single read: 248320 rows of 4096 int8 codes is 1.03 GB, 12.8% of
 * a decode step's weight traffic in one launch, so the kernel is shaped by that read -- one wave a
 * vocabulary row, its row streamed through the lanes sixteen bytes (sixteen codes) at a time, and
 * the M activation rows staged once a block in LDS and shared by the block's eight waves. There is
 * no tile to build and no second pass: every byte of the head is read exactly once per launch and
 * is consumed by the wave that reads it.
 *
 * Why bf16 activations: the head's encoding is affine int8 codes under a bf16 scale per (row, 128)
 * with no transform, which is what every IQ8R container stores for `output.weight` (a rotated
 * trunk, an unrotated head). An int8 activation cannot meet it -- the trunk's codes stand for
 * H*x, and <w, H*x> is not <w, x> unless the head's rows were rotated too -- so the op this row
 * serves is the one `logits_gemm` declares: bf16 `x`, in place.
 *
 * Numerics: a lane sums its sixteen codes against their sixteen bf16 activations in ascending k,
 * widening each code exactly and accumulating in f32 with -ffp-contract=off; the eight lanes that
 * share a 128-column group are then folded and the group's one bf16 scale applied once, and the
 * wave's four group sums are folded at the end. libref decodes each weight to f32 (code * scale,
 * exact) and sums ascending k in one thread; the two differ in where the scaling enters and in the
 * butterfly's order, which is what the op's f32 tolerance covers. Only f32 is written and nothing
 * is rounded below it.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"
#include "r2d_lm_row.h"

namespace {

/* 32 KiB of activation staged a block: two workgroups a CU on RDNA2's 64 KiB, and four activation
 * rows at n_embd 4096. The M rows are staged once a block and read by its eight waves, so the
 * budget buys reuse, not occupancy. */
constexpr int kStageBytes = 32 * 1024;
/* 8 waves a block: 32 vocabulary rows at once. */
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
/* Sixteen codes a lane a step: one 16-byte load, and sixteen columns inside one 128-column group,
 * so a step costs a group one bf16 scale and no straddle. */
constexpr int kCodes = 16;
constexpr int kStepK = kWave * kCodes;

/* The largest K a head can have here: one activation row must fit the stage. */
constexpr int kMaxK = kStageBytes / 2;

/* One lane's sixteen codes at k0, as four dwords. A lane only enters the loop for a k0 below K,
 * and K is a multiple of 128 while k0 steps by 16 from a multiple of 16, so all sixteen exist and
 * the load is one uint4: the row starts on a 16-byte boundary (it is a whole number of 16-byte
 * strides from a base the loader aligned) and so does every k0. */
__device__ __forceinline__ void logits_i8_codes(const uint8_t* __restrict__ p, uint32_t d[4]) {
    const r2d_u32x4 v = *(const __attribute__((address_space(1))) r2d_u32x4*)p;
    d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
}

/* MT activation rows at a time, one wave a vocabulary row. */
template <int MT, bool A_PACKED>
__global__ __launch_bounds__(kThreads) void logits_i8_kernel(
    const uint16_t* __restrict__ A, const uint8_t* __restrict__ W, float* __restrict__ Y,
    int M, int NV, int K, int a_ld, int w_ld, int y_ld, int mbase) {
    /* MT rows x K bf16, two elements a dword; the launcher sizes this so MT * 2 * K <= the
     * budget, and row r starts at r * (K / 2) dwords (K is a multiple of 128). */
    extern __shared__ __align__(16) uint32_t sA[];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int n    = (int)blockIdx.x * kWaves + wave;

    /* The block's activation stage: MT rows x K bf16. */
    const int stage_w = K / 2;
    for (int idx = tid; idx < MT * stage_w; idx += kThreads) {
        const int r = idx / stage_w;
        const int c = idx % stage_w;
        const int m = mbase + r;
        uint32_t w = 0u;
        if (m < M) {
            const uint16_t* ap = A + (size_t)m * a_ld + c * 2;
            if (A_PACKED) {
                w = ldg_u32((const uint32_t*)ap);
            } else {
                w = ldg_u16(ap) | (ldg_u16(ap + 1) << 16);
            }
        }
        sA[r * stage_w + c] = w;
    }
    __syncthreads();

    if (n >= NV) return;

    const uint8_t* __restrict__ codes = W + (size_t)n * w_ld;
    const uint16_t* __restrict__ wsc  = (const uint16_t*)(codes + r2d_lm::row_scales(K));

    float acc[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) acc[r] = 0.0f;

    for (int k0 = lane * kCodes; k0 < K; k0 += kStepK) {
        /* The row's scales are bf16 in its tail, one per 128 columns: this lane's sixteen codes
         * are inside one group, so one scale covers the step for all MT rows. */
        uint32_t cw[4];
        logits_i8_codes(codes + k0, cw);
        const float s = bf16_to_f32((uint16_t)ldg_u16(wsc + (k0 >> 7)));

#pragma unroll
        for (int r = 0; r < MT; ++r) {
            const uint32_t* sp = sA + r * stage_w + (k0 >> 1);
            const uint32_t a0 = sp[0], a1 = sp[1], a2 = sp[2], a3 = sp[3];
            const uint32_t a4 = sp[4], a5 = sp[5], a6 = sp[6], a7 = sp[7];
            float v = 0.0f;
            /* Ascending k, eight dwords of two bf16 each. */
            v += (float)(int8_t)(cw[0] & 0xffu)      * bf16w_lo(a0);
            v += (float)(int8_t)((cw[0] >> 8) & 0xffu)  * bf16w_hi(a0);
            v += (float)(int8_t)((cw[0] >> 16) & 0xffu) * bf16w_lo(a1);
            v += (float)(int8_t)((cw[0] >> 24) & 0xffu) * bf16w_hi(a1);
            v += (float)(int8_t)(cw[1] & 0xffu)      * bf16w_lo(a2);
            v += (float)(int8_t)((cw[1] >> 8) & 0xffu)  * bf16w_hi(a2);
            v += (float)(int8_t)((cw[1] >> 16) & 0xffu) * bf16w_lo(a3);
            v += (float)(int8_t)((cw[1] >> 24) & 0xffu) * bf16w_hi(a3);
            v += (float)(int8_t)(cw[2] & 0xffu)      * bf16w_lo(a4);
            v += (float)(int8_t)((cw[2] >> 8) & 0xffu)  * bf16w_hi(a4);
            v += (float)(int8_t)((cw[2] >> 16) & 0xffu) * bf16w_lo(a5);
            v += (float)(int8_t)((cw[2] >> 24) & 0xffu) * bf16w_hi(a5);
            v += (float)(int8_t)(cw[3] & 0xffu)      * bf16w_lo(a6);
            v += (float)(int8_t)((cw[3] >> 8) & 0xffu)  * bf16w_hi(a6);
            v += (float)(int8_t)((cw[3] >> 16) & 0xffu) * bf16w_lo(a7);
            v += (float)(int8_t)((cw[3] >> 24) & 0xffu) * bf16w_hi(a7);
            /* The eight lanes sharing this 128-column group fold here; the first of them applies
             * the group's scale. */
            v = r2d_xor_sum<8>(v);
            if ((lane & 7) == 0) acc[r] += v * s;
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
extern "C" int r2d_rad_logits_gemm_i8(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dts = r2d_gets(a, "dtype");
    if (dts && std::strcmp(dts, "bf16") != 0) return R2D_NO(RAD_E_DTYPE);

    const RadTensor* X  = r2d_opt(a, 0);
    const RadTensor* H  = r2d_opt(a, 1);
    const RadTensor* LG = r2d_opt(a, 2);
    if (!X || !H || !LG) return R2D_NO(RAD_E_INVAL);
    if (!r2d_is_bf16(X)) return R2D_NO(RAD_E_DTYPE);
    /* The head arrives as the stored plane (r2d_layout_i8.cpp laid it out): one int8 row a
     * vocabulary row, its scales in its tail, at the declared [n_vocab, n_embd] shape. */
    if (H->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    if (LG->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);

    const long long NV = r2d_geti_or(a, "n_vocab", r2d_dim(H, 0));
    const long long K  = r2d_geti_or(a, "n_embd", r2d_dim(H, 1));
    if (NV < 1 || K < 1 || NV > 0x7fffffffLL || K > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if ((K % r2d_lm::kScaleGroup) != 0) return R2D_NO(RAD_E_SHAPE);
    if (K > kMaxK) return R2D_NO(RAD_E_UNSUPPORTED);

    const long long nel = r2d_numel(LG);
    if (nel < NV || nel % NV != 0) return R2D_NO(RAD_E_SHAPE);
    const long long M = nel / NV;
    if (M < 1) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(X) < M * K) return R2D_NO(RAD_E_SHAPE);
    /* A weight's descriptor is the declared shape, not the stored one: the stored pitch follows
     * from the layout (r2d_lm_row.h), so it is derived here and the two must agree. */
    if (H->rank != 2 || H->shape[0] != NV || H->shape[1] != K) return R2D_NO(RAD_E_SHAPE);

    long long xrows = 0, lrows = 0;
    const long long a_ld = r2d_rows_pitch(X, K, &xrows);
    const long long y_ld = r2d_rows_pitch(LG, NV, &lrows);
    if (a_ld < K || y_ld < NV) return R2D_NO(RAD_E_STRIDE);
    if (xrows < M || lrows < M) return R2D_NO(RAD_E_SHAPE);
    if (a_ld > 0x7fffffffLL || y_ld > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);

    const long long w_ld = r2d_lm::row_bytes(K);
    if (w_ld > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    /* The row's codes are read a lane at a time as one 16-byte load, so a row must start aligned
     * (the layout hook asks the loader for 16). */
    if (!r2d_aligned(r2d_p(H), 16)) return R2D_NO(RAD_E_ALIGN);

    /* Activation rows staged per launch: the widest whole number of rows (a power of two, up to
     * eight) the stage budget holds for this K, and no more than M. A taller M is served by
     * repeated launches, each reading the head again -- the band a speculative verify lands in. */
    int mt = 1;
    while (mt < 8 && (long long)mt * 2 * 2 * K <= (long long)kStageBytes) mt *= 2;
    while (mt > 1 && (long long)mt > M) mt /= 2;

    const bool a_aligned = r2d_aligned(r2d_p(X), 4) && ((a_ld % 2) == 0);
    const hipStream_t st = (hipStream_t)stream;
    const unsigned grid = (unsigned)((NV + kWaves - 1) / kWaves);

#define R2D_LOGITS_I8(MTV)                                                                        \
    do {                                                                                          \
        for (long long mb = 0; mb < M; mb += (MTV)) {                                              \
            const size_t lds = (size_t)(MTV) * (size_t)K * 2;                                      \
            if (a_aligned) {                                                                      \
                logits_i8_kernel<MTV, true><<<grid, kThreads, lds, st>>>(                          \
                    (const uint16_t*)r2d_p(X), (const uint8_t*)r2d_p(H), (float*)r2d_wp(LG),       \
                    (int)M, (int)NV, (int)K, (int)a_ld, (int)w_ld, (int)y_ld, (int)mb);            \
            } else {                                                                              \
                logits_i8_kernel<MTV, false><<<grid, kThreads, lds, st>>>(                         \
                    (const uint16_t*)r2d_p(X), (const uint8_t*)r2d_p(H), (float*)r2d_wp(LG),       \
                    (int)M, (int)NV, (int)K, (int)a_ld, (int)w_ld, (int)y_ld, (int)mb);            \
            }                                                                                     \
        }                                                                                         \
    } while (0)

    switch (mt) {
        case 2:  R2D_LOGITS_I8(2); break;
        case 4:  R2D_LOGITS_I8(4); break;
        case 8:  R2D_LOGITS_I8(8); break;
        default: R2D_LOGITS_I8(1); break;
    }
#undef R2D_LOGITS_I8

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
