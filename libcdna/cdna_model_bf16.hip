/* cdna_model_bf16.hip -- fused RMSNorm + FP8 / Wave64-FWHT-i8g activation quantisers for
 * AMD CDNA (gfx908, Instinct MI100, Wave64). Hardware-neutral elementwise, norm, RoPE, KV store,
 * and row-gather ops are served by libgeneric.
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

enum : int { kNThreads = 256, kNWaves = kNThreads / kWave };

__device__ __forceinline__ float dt_load(const uint16_t* p, int f16)
{
    const uint16_t v = *p;
    return f16 ? f16_to_f32(v) : bf16_to_f32(v);
}

__device__ __forceinline__ float w_load(const void* w, int i, int wf, int f16)
{
    if (wf == 1) return ((const float*)w)[i];
    if (wf == 2) return f16_to_f32(((const uint16_t*)w)[i]);
    if (wf == 3) return bf16_to_f32(((const uint16_t*)w)[i]);
    return dt_load((const uint16_t*)w + i, f16);
}

/* ========================================================================== rmsnorm_quant_fp8 */

template <int GROUP, bool HAS_RES, bool HAS_OUT, int WF>
__global__ void __launch_bounds__(kNThreads)
rmsnorm_quant_fp8_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ res,
                         const void* __restrict__ w, uint8_t* __restrict__ q,
                         float* __restrict__ scale, uint16_t* __restrict__ out_bf16,
                         int n, long long x_ld, long long r_ld, long long q_ld,
                         long long s_ld, long long o_ld, float eps, float wadd)
{
    static_assert(GROUP % 4 == 0 && GROUP <= 512, "bad group");
    constexpr int kColsPerLane = 4;
    constexpr int kWaveCols    = kWave * kColsPerLane;          /* 256 on Wave64 */
    constexpr int kSub         = GROUP >= kWaveCols ? GROUP / kWaveCols : 1;
    constexpr int kPer         = GROUP <  kWaveCols ? kWaveCols / GROUP : 1;
    constexpr int kLanes       = GROUP <  kWaveCols ? GROUP / kColsPerLane : (int)kWave;
    constexpr int kGroupsWave  = kPer;                          /* 2 when GROUP=128 */
    constexpr int kGroupsPass  = kNWaves * kGroupsWave;         /* 8 groups = 1024 cols per pass */

    __shared__ float smem[kNWaves];
    const int row  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;

    const uint16_t* xr = x + (long long)row * x_ld;
    uint16_t*       rr = HAS_RES ? (res + (long long)row * r_ld) : nullptr;
    uint8_t*        qr = q + (long long)row * q_ld;
    float*          sr = scale + (long long)row * s_ld;
    uint16_t*       orow = HAS_OUT ? (out_bf16 + (long long)row * o_ld) : nullptr;

    float sq = 0.0f;
    for (int i = tid; i < n; i += kNThreads) {
        float v = bf16_to_f32(xr[i]);
        if constexpr (HAS_RES) {
            v += bf16_to_f32(rr[i]);
            const uint16_t rb = f32_to_bf16(v);
            rr[i] = rb;
            v = bf16_to_f32(rb);
        }
        sq += v * v;
    }
    const float sum = block_sum<kNThreads>(sq, smem);
    const float s   = rsqrtf(sum / (float)n + eps);

    const int ng = (n + GROUP - 1) / GROUP;
    for (int g_base = 0; g_base < ng; g_base += kGroupsPass) {
        const int g0 = g_base + wid * kGroupsWave;
        if (g0 >= ng) break;

        float vals[kSub][4];
        float amax = 0.0f;

#pragma unroll
        for (int sg = 0; sg < kSub; ++sg) {
            const int c0 = g0 * GROUP + sg * kWaveCols + lane * kColsPerLane;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c0 + j;
                float y = 0.0f;
                if (c < n) {
                    const float xv = HAS_RES ? bf16_to_f32(rr[c]) : bf16_to_f32(xr[c]);
                    const float wi = w_load(w, c, WF, 0) + wadd;
                    const uint16_t yb = f32_to_bf16(xv * s * wi);
                    if constexpr (HAS_OUT) orow[c] = yb;
                    y = bf16_to_f32(yb);
                }
                vals[sg][j] = y;
                amax = fmaxf(amax, fabsf(y));
            }
        }

        amax = cdna_xor_max<kLanes>(amax);
        const float sc  = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        const int g = g0 + (kPer > 1 ? lane / kLanes : 0);
        if ((lane & (kLanes - 1)) == 0 && g < ng)
            sr[g] = sc;

#pragma unroll
        for (int sg = 0; sg < kSub; ++sg) {
            const int c0 = g0 * GROUP + sg * kWaveCols + lane * kColsPerLane;
            if (c0 < n) {
                const uint8_t b0 = f32_to_e4m3(vals[sg][0] * inv);
                const uint8_t b1 = (c0 + 1 < n) ? f32_to_e4m3(vals[sg][1] * inv) : 0;
                const uint8_t b2 = (c0 + 2 < n) ? f32_to_e4m3(vals[sg][2] * inv) : 0;
                const uint8_t b3 = (c0 + 3 < n) ? f32_to_e4m3(vals[sg][3] * inv) : 0;
                *(uint32_t*)(qr + c0) = (uint32_t)b0 | ((uint32_t)b1 << 8) |
                                        ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
            }
        }
    }
}

/* ====================================================================== rmsnorm_had_quant_i8g */

__device__ __forceinline__ void fwht128_wave64_norm(float& v0, float& v1, int lane)
{
    {
        const float a = v0, b = v1;
        v0 = a + b;
        v1 = a - b;
    }
    #define FWHT_STAGE(MASK)                                        \
        do {                                                        \
            const float p0 = cdna_xor_lane<MASK>(v0);               \
            const float p1 = cdna_xor_lane<MASK>(v1);               \
            const bool  hi = (lane & (MASK)) != 0;                  \
            v0 = hi ? (p0 - v0) : (v0 + p0);                        \
            v1 = hi ? (p1 - v1) : (v1 + p1);                        \
        } while (0)
    FWHT_STAGE(1);
    FWHT_STAGE(2);
    FWHT_STAGE(4);
    FWHT_STAGE(8);
    FWHT_STAGE(16);
    FWHT_STAGE(32);
    #undef FWHT_STAGE
}

/* NTH threads a row: 256, or 1024 when the rows are fewer than the CUs (decode: M = 1). One block
 * walks the row's groups wave by wave, each a 6-stage cross-lane FWHT, so at M = 1 four waves
 * did 10 groups of a 5120-wide row in series on one CU: 35 us a call, ~13% of Qwen 3.8's decode. */
template <int GROUP, bool HAS_RES, bool HAS_OUT, int WF, int NTH>
__global__ void __launch_bounds__(NTH)
rmsnorm_had_quant_i8g_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ res,
                             const void* __restrict__ w, int8_t* __restrict__ q,
                             float* __restrict__ scale, uint16_t* __restrict__ out_bf16,
                             int n, long long x_ld, long long r_ld, long long q_ld,
                             long long s_ld, long long o_ld, float eps, float wadd)
{
    static_assert(GROUP == 128 || GROUP == 256, "GROUP must be 128 or 256");
    constexpr int kBlocks = GROUP / 128;

    constexpr int kNW = NTH / kWave;
    __shared__ float smem[kNW];
    const int row  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;

    const uint16_t* xr   = x + (long long)row * x_ld;
    uint16_t*       rr   = HAS_RES ? (res + (long long)row * r_ld) : nullptr;
    int8_t*         qr   = q + (long long)row * q_ld;
    float*          sr   = scale + (long long)row * s_ld;
    uint16_t*       orow = HAS_OUT ? (out_bf16 + (long long)row * o_ld) : nullptr;

    float sq = 0.0f;
    for (int i = tid; i < n; i += NTH) {
        float v = bf16_to_f32(xr[i]);
        if constexpr (HAS_RES) {
            v += bf16_to_f32(rr[i]);
            const uint16_t rb = f32_to_bf16(v);
            rr[i] = rb;
            v = bf16_to_f32(rb);
        }
        sq += v * v;
    }
    const float sum = block_sum<NTH>(sq, smem);
    const float s   = rsqrtf(sum / (float)n + eps);

    const int ng = n / GROUP;
    for (int g = wid; g < ng; g += kNW) {
        float v0[kBlocks], v1[kBlocks];
        float amax = 0.0f;

#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int c = g * GROUP + b * 128 + 2 * lane;
            const float xv0 = HAS_RES ? bf16_to_f32(rr[c])     : bf16_to_f32(xr[c]);
            const float xv1 = HAS_RES ? bf16_to_f32(rr[c + 1]) : bf16_to_f32(xr[c + 1]);
            const float wi0 = w_load(w, c,     WF, 0) + wadd;
            const float wi1 = w_load(w, c + 1, WF, 0) + wadd;
            const uint16_t yb0 = f32_to_bf16(xv0 * s * wi0);
            const uint16_t yb1 = f32_to_bf16(xv1 * s * wi1);
            if constexpr (HAS_OUT) {
                orow[c]     = yb0;
                orow[c + 1] = yb1;
            }
            v0[b] = bf16_to_f32(yb0);
            v1[b] = bf16_to_f32(yb1);
            fwht128_wave64_norm(v0[b], v1[b], lane);
            amax = fmaxf(amax, fmaxf(fabsf(v0[b]), fabsf(v1[b])));
        }

        amax = wave_max(amax);
        const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0)
            sr[g] = sc;

#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int c = g * GROUP + b * 128 + 2 * lane;
            const uint8_t q0 = (uint8_t)f32_to_i8_rne(v0[b] * inv);
            const uint8_t q1 = (uint8_t)f32_to_i8_rne(v1[b] * inv);
            *(uint16_t*)(qr + c) = (uint16_t)q0 | ((uint16_t)q1 << 8);
        }
    }
}

int weight_fmt(uint32_t dt, int act_f16)
{
    if (dt == RAD_F32)  return 1;
    if (dt == RAD_F16)  return act_f16 ? 0 : 2;
    if (dt == RAD_BF16) return act_f16 ? 3 : 0;
    return -1;
}

}  // namespace

/* ============================================================================ RadLaunchFn shims */

extern "C" int cdna_rad_rmsnorm_quant_fp8(const RadArgs* a, RadStream stream)
{
    const RadTensor* X   = cdna_opt(a, 0);
    const RadTensor* Res = cdna_opt(a, 1);
    const RadTensor* W   = cdna_opt(a, 2);
    const RadTensor* Q   = cdna_opt(a, 3);
    const RadTensor* S   = cdna_opt(a, 4);
    const RadTensor* Out = cdna_opt(a, 5);
    if (!X || !W || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (Res && Res->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (Out && Out->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    const int wf = weight_fmt(W->dtype, 0);
    if (wf < 0) return CDNA_NO(RAD_E_DTYPE);

    const long long n     = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    const long long group = cdna_geti_or(a, "group", 128);
    if (n <= 0 || (n % 4) != 0 || group != 128) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(W) < n || !cdna_contig(W)) return CDNA_NO(RAD_E_SHAPE);
    const long long ng = (n + group - 1) / group;

    long long M = 0, mr = 0, mq = 0, ms = 0, mo = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long r_ld = Res ? cdna_rows_pitch(Res, n, &mr) : n;
    const long long q_ld = cdna_rows_pitch(Q, n, &mq);
    const long long s_ld = cdna_rows_pitch(S, ng, &ms);
    const long long o_ld = Out ? cdna_rows_pitch(Out, n, &mo) : n;
    if (x_ld < 0 || r_ld < 0 || q_ld < 0 || s_ld < 0 || o_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || mq != M || ms != M || (Res && mr != M) || (Out && mo != M))
        return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(Q), 4) || (q_ld % 4) != 0) return CDNA_NO(RAD_E_ALIGN);

    const float eps  = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kNThreads);

#define LAUNCH_RQ(HR, HO, WFV) \
    CDNA_KLAUNCH(CDNA_KNAME((rmsnorm_quant_fp8_kernel<128, HR, HO, WFV>)), grid, block, s, \
                 (const uint16_t*)cdna_p(X), Res ? (uint16_t*)cdna_p(Res) : nullptr, cdna_p(W), \
                 (uint8_t*)cdna_p(Q), (float*)cdna_p(S), Out ? (uint16_t*)cdna_p(Out) : nullptr, \
                 (int)n, x_ld, r_ld, q_ld, s_ld, o_ld, eps, wadd)
#define LAUNCH_RQ_WF(HR, HO) \
    do { if (wf == 0) LAUNCH_RQ(HR, HO, 0); else if (wf == 1) LAUNCH_RQ(HR, HO, 1); else LAUNCH_RQ(HR, HO, 2); } while (0)
    if (Res) {
        if (Out) LAUNCH_RQ_WF(true, true);
        else     LAUNCH_RQ_WF(true, false);
    } else {
        if (Out) LAUNCH_RQ_WF(false, true);
        else     LAUNCH_RQ_WF(false, false);
    }
#undef LAUNCH_RQ_WF
#undef LAUNCH_RQ
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream stream)
{
    const RadTensor* X   = cdna_opt(a, 0);
    const RadTensor* Res = cdna_opt(a, 1);
    const RadTensor* W   = cdna_opt(a, 2);
    const RadTensor* Q   = cdna_opt(a, 3);
    const RadTensor* S   = cdna_opt(a, 4);
    const RadTensor* Out = cdna_opt(a, 5);
    if (!X || !W || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_I8 || S->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (Res && Res->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (Out && Out->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    const int wf = weight_fmt(W->dtype, 0);
    if (wf < 0) return CDNA_NO(RAD_E_DTYPE);

    const long long n     = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    const long long group = cdna_geti_or(a, "group", 128);
    if (n <= 0 || (group != 128 && group != 256) || (n % group) != 0)
        return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(W) < n || !cdna_contig(W)) return CDNA_NO(RAD_E_SHAPE);
    const long long ng = n / group;

    long long M = 0, mr = 0, mq = 0, ms = 0, mo = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long r_ld = Res ? cdna_rows_pitch(Res, n, &mr) : n;
    const long long q_ld = cdna_rows_pitch(Q, n, &mq);
    const long long s_ld = cdna_rows_pitch(S, ng, &ms);
    const long long o_ld = Out ? cdna_rows_pitch(Out, n, &mo) : n;
    if (x_ld < 0 || r_ld < 0 || q_ld < 0 || s_ld < 0 || o_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || mq != M || ms != M || (Res && mr != M) || (Out && mo != M))
        return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(Q), 2) || (q_ld % 2) != 0) return CDNA_NO(RAD_E_ALIGN);

    const float eps  = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const bool wide = M < 120;                         /* fewer rows than CUs */
    const dim3 grid((unsigned)M), block(wide ? 1024 : kNThreads);

#define LAUNCH_RHQ(G, HR, HO, WFV) \
    do { if (wide) LAUNCH_RHQ_T(G, HR, HO, WFV, 1024); else LAUNCH_RHQ_T(G, HR, HO, WFV, kNThreads); } while (0)
#define LAUNCH_RHQ_T(G, HR, HO, WFV, NTV) \
    CDNA_KLAUNCH(CDNA_KNAME((rmsnorm_had_quant_i8g_kernel<G, HR, HO, WFV, NTV>)), grid, block, s, \
                 (const uint16_t*)cdna_p(X), Res ? (uint16_t*)cdna_p(Res) : nullptr, cdna_p(W), \
                 (int8_t*)cdna_p(Q), (float*)cdna_p(S), Out ? (uint16_t*)cdna_p(Out) : nullptr, \
                 (int)n, x_ld, r_ld, q_ld, s_ld, o_ld, eps, wadd)
#define LAUNCH_RHQ_WF(G, HR, HO) \
    do { if (wf == 0) LAUNCH_RHQ(G, HR, HO, 0); else if (wf == 1) LAUNCH_RHQ(G, HR, HO, 1); else LAUNCH_RHQ(G, HR, HO, 2); } while (0)
#define LAUNCH_RHQ_G(G)                         \
    do {                                        \
        if (Res) {                              \
            if (Out) LAUNCH_RHQ_WF(G, true, true);  \
            else     LAUNCH_RHQ_WF(G, true, false); \
        } else {                                \
            if (Out) LAUNCH_RHQ_WF(G, false, true); \
            else     LAUNCH_RHQ_WF(G, false, false);\
        }                                       \
    } while (0)
    if (group == 128) LAUNCH_RHQ_G(128);
    else              LAUNCH_RHQ_G(256);
#undef LAUNCH_RHQ_G
#undef LAUNCH_RHQ_WF
#undef LAUNCH_RHQ
#undef LAUNCH_RHQ_T
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
