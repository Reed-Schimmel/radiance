/* r2d_gemm_bias_bf16.hip -- gemm_nt_bias on RDNA2, dtype="bf16": the vision tower's whole body.
 *
 *   y[M, N] = res[M, N] + act(a[M, K] @ b[N, K]^T + bias[N])
 *
 * Every linear of a Qwen-VL tower (patch embedding, qkv, projection, both MLP halves, both merger
 * halves) is this op with a different `act`, and the residual is usually the output's own buffer:
 * block `l.proj` and `l.down` read b_x and write b_x. The three steps are rounded the way the
 * unfused chain of three tensors rounds them (libref's gemm_epilogue):
 *
 *   t = bf16(acc + bias)        the biased product, one f32 add and one narrowing
 *   t = bf16(act(t))            the activation of that stored value
 *   t = bf16(res + t)           the residual add, in f32, narrowed once
 *
 * so an element this kernel writes is what a separate gemm_nt, an activation kernel and an add
 * would leave in the same bytes. `res` may be `y`: the epilogue runs in the thread that owns the
 * element, after the whole product is in its registers, and each element is visited once.
 *
 * The GEMM is r2d_tile64.h's 64 x 64 tile, unaided by the decode arm: the tower is only ever
 * walked over a whole picture's patches, where M is in the hundreds or thousands. The K tail is
 * staged as zeros, so K need not be a multiple of the tile, and `bias` is bf16 or f32.
 *
 * The activations are OCML's erff / tanhf, where libref evaluates the same functions in double and
 * rounds once (abi/rad_host_common.h). A gelu stage therefore differs from libref's by up to a
 * bf16 step on an element whose f32 value sits near a rounding boundary, and the tanh stage by
 * less; `act: none` and the residual add are exact.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"
#include "r2d_tile64.h"

namespace {

__device__ __forceinline__ float act_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}
__device__ __forceinline__ float act_gelu_tanh(float x) {
    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x * x * x)));
}

/* ACT: 0 none, 1 exact GELU, 2 tanh GELU. RES: the residual operand is present. BF32B: the bias
 * stream is f32 (a converted container's) rather than bf16 (the checkpoint's own). */
template <int ACT, bool RES, bool BF32B>
struct StoreBiased {
    const void*     bias;
    const uint16_t* res;
    int             r_ld;

    __device__ __forceinline__ uint16_t operator()(int m, int n, float acc) const {
        float bv;
        if constexpr (BF32B) bv = ((const float*)bias)[n];
        else                 bv = bf16_to_f32(((const uint16_t*)bias)[n]);
        uint16_t t = f32_to_bf16(acc + bv);
        if constexpr (ACT == 1)      t = f32_to_bf16(act_gelu(bf16_to_f32(t)));
        else if constexpr (ACT == 2) t = f32_to_bf16(act_gelu_tanh(bf16_to_f32(t)));
        if constexpr (RES)
            t = f32_to_bf16(bf16_to_f32(res[(size_t)m * r_ld + n]) + bf16_to_f32(t));
        return t;
    }
};

/* The whole tile, picked over the epilogue and the two alignment cases. */
template <int ACT, bool BF32B>
void launch(const uint16_t* Ap, const uint16_t* Bp, const void* bias, const uint16_t* Rp,
            int r_ld, uint16_t* Yp, int M, int N, int K, long long a_ld, long long b_ld,
            long long y_ld, bool aligned16, bool has_res, hipStream_t st) {
    const dim3 grid((unsigned)((N + r2d::kTileTN - 1) / r2d::kTileTN),
                    (unsigned)((M + r2d::kTileTM - 1) / r2d::kTileTM));
    const dim3 block((unsigned)r2d::kTileThreads);
#define R2D_BIAS_LAUNCH(AL, RS)                                                                  \
    r2d::tile64_kernel<AL, StoreBiased<ACT, RS, BF32B>><<<grid, block, 0, st>>>(                 \
        Ap, Bp, Yp, M, N, K, (int)a_ld, (int)b_ld, (int)y_ld,                                    \
        StoreBiased<ACT, RS, BF32B>{ bias, Rp, r_ld })
    if (has_res) {
        if (aligned16) { R2D_BIAS_LAUNCH(true, true); } else { R2D_BIAS_LAUNCH(false, true); }
    } else {
        if (aligned16) { R2D_BIAS_LAUNCH(true, false); } else { R2D_BIAS_LAUNCH(false, false); }
    }
#undef R2D_BIAS_LAUNCH
}

}  /* namespace */

/* 5-operand gemm_nt_bias schema: [a, b, bias, res?, y]. */
extern "C" int r2d_rad_gemm_nt_bias(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dt = r2d_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return R2D_NO(RAD_E_DTYPE);

    static const char* kActs[] = { "none", "gelu", "gelu_tanh" };
    int act = 0;
    const char* as = r2d_gets(a, "act");
    if (as && *as) {
        act = -1;
        for (int i = 0; i < 3; ++i)
            if (std::strcmp(as, kActs[i]) == 0) act = i;
        if (act < 0) return R2D_NO(RAD_E_INVAL);
    }

    const RadTensor* A = r2d_opt(a, 0);
    const RadTensor* B = r2d_opt(a, 1);
    const RadTensor* Bs = r2d_opt(a, 2);
    const RadTensor* R = r2d_opt(a, 3);
    const RadTensor* Y = r2d_opt(a, 4);
    if (!A || !B || !Bs || !Y) return R2D_NO(RAD_E_INVAL);
    if (!r2d_is_bf16(A) || !r2d_is_bf16(B) || !r2d_is_bf16(Y)) return R2D_NO(RAD_E_DTYPE);
    if (R && !r2d_is_bf16(R)) return R2D_NO(RAD_E_DTYPE);
    const bool bf32 = Bs->dtype == RAD_F32;
    if (!bf32 && Bs->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);

    const long long N = r2d_geti_or(a, "N", B->rank >= 2 ? r2d_dim(B, (int)B->rank - 2) : 0);
    const long long K = r2d_geti_or(a, "K", B->rank >= 2 ? r2d_dim(B, (int)B->rank - 1) : 0);
    if (N < 1 || K < 1 || N > 0x7fffffffLL || K > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);

    const long long ynel = r2d_numel(Y);
    if (ynel < N || (ynel % N) != 0) return R2D_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    if (M < 1 || M > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(A) < M * K || r2d_numel(B) < N * K) return R2D_NO(RAD_E_SHAPE);

    long long arows = 0, brows = 0, yrows = 0, rrows = 0, nrows = 0;
    const long long a_ld = r2d_rows_pitch(A, K, &arows);
    const long long b_ld = r2d_rows_pitch(B, K, &brows);
    const long long y_ld = r2d_rows_pitch(Y, N, &yrows);
    const long long n_ld = r2d_rows_pitch(Bs, N, &nrows);
    if (a_ld < K || b_ld < K || y_ld < N) return R2D_NO(RAD_E_STRIDE);
    if (arows < M || brows < N || yrows < M) return R2D_NO(RAD_E_SHAPE);
    if (n_ld < 0 || nrows < 1) return R2D_NO(RAD_E_STRIDE);
    long long r_ld = 0;
    if (R) {
        r_ld = r2d_rows_pitch(R, N, &rrows);
        if (r_ld < N || rrows < M) return R2D_NO(RAD_E_STRIDE);
    }

    const bool aligned16 = r2d_aligned(r2d_p(A), 16) && r2d_aligned(r2d_p(B), 16) &&
                           ((a_ld % 8) == 0) && ((b_ld % 8) == 0);
    const hipStream_t st = (hipStream_t)stream;

    const uint16_t* Ap = (const uint16_t*)r2d_p(A);
    const uint16_t* Bp = (const uint16_t*)r2d_p(B);
    const uint16_t* Rp = R ? (const uint16_t*)r2d_p(R) : nullptr;
    uint16_t*       Yp = (uint16_t*)r2d_wp(Y);
    const void*     bp = r2d_p(Bs);

    if (bf32) {
        if (act == 0)      launch<0, true >(Ap, Bp, bp, Rp, (int)r_ld, Yp, (int)M, (int)N, (int)K,
                                            a_ld, b_ld, y_ld, aligned16, R != nullptr, st);
        else if (act == 1) launch<1, true >(Ap, Bp, bp, Rp, (int)r_ld, Yp, (int)M, (int)N, (int)K,
                                            a_ld, b_ld, y_ld, aligned16, R != nullptr, st);
        else               launch<2, true >(Ap, Bp, bp, Rp, (int)r_ld, Yp, (int)M, (int)N, (int)K,
                                            a_ld, b_ld, y_ld, aligned16, R != nullptr, st);
    } else {
        if (act == 0)      launch<0, false>(Ap, Bp, bp, Rp, (int)r_ld, Yp, (int)M, (int)N, (int)K,
                                            a_ld, b_ld, y_ld, aligned16, R != nullptr, st);
        else if (act == 1) launch<1, false>(Ap, Bp, bp, Rp, (int)r_ld, Yp, (int)M, (int)N, (int)K,
                                            a_ld, b_ld, y_ld, aligned16, R != nullptr, st);
        else               launch<2, false>(Ap, Bp, bp, Rp, (int)r_ld, Yp, (int)M, (int)N, (int)K,
                                            a_ld, b_ld, y_ld, aligned16, R != nullptr, st);
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
