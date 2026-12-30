/* r2d_nemochonk.hip -- gfx1030 (RDNA2, wave32) kernels for Mistral 5 / NemoChonk ops:
 *   - wide_res_init:         broadcast [M, n] -> [M, streams * n] FP32 wide residual
 *   - wide_res_read_rmsnorm: sigmoid-weighted sum of streams + RMSNorm
 *   - wide_res_write:        in-place wide residual update with retention discount and write scale
 *   - clamped_relu2:         y = (max(0, C * tanh(x / C)))^2
 *   - gdp_conv_step:         causal depthwise conv1d (width=2..16, no bias) + SiLU + rolling state
 *   - gdp_recurrence:        register-resident wave32 N_H-step Householder GDP recurrence
 *   - gdp_rmsnorm_gated:     Mamba2-order gated RMSNorm: RMSNorm(o * SiLU(z), eps) * w
 *   - quant_fp8_pow2:        per-row E4M3 quantization with upward power-of-two scale (no WHT)
 *   - dsa_index_store:       scatter FP8 indexer keys + F32 scales into paged U8 cache
 *   - dsa_token_score:       wave32 software-E4M3 Lightning Indexer ReLU dot-product scoring
 *   - dsa_token_select:      wave32 deterministic 4-pass radix top-k union local window -> slots
 *   - sparse_mqa_attn:       wave32 online-softmax NoPE Sparse MQA (H_kv=1, BF16 or FP8 KV cache)
 */
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_chain.h"
#include "r2d_emit.h"
#include "r2d_fp8_wmma.h"
#include "r2d_plugin.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* -------------------------------------------------------------------------- device helpers */

__device__ __forceinline__ float nc_ld(const void* p, long idx, bool is_bf16) {
    return is_bf16 ? bf16_to_f32(((const uint16_t*)p)[idx]) : ((const float*)p)[idx];
}

__device__ __forceinline__ void nc_st(void* p, long idx, float v, bool is_bf16) {
    if (is_bf16) ((uint16_t*)p)[idx] = f32_to_bf16(v);
    else         ((float*)p)[idx] = v;
}

__device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_silu(float x) {
    return x * nc_sigmoid(x);
}

__device__ __forceinline__ float nc_wave_max(float v) {
    v = fmaxf(v, r2d_xor_lane<16>(v));
    v = fmaxf(v, r2d_xor_lane<8>(v));
    v = fmaxf(v, r2d_xor_lane<4>(v));
    v = fmaxf(v, r2d_xor_lane<2>(v));
    v = fmaxf(v, r2d_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ uint32_t nc_wave_prefix_u32(uint32_t v, int lane) {
#ifdef __HIP_DEVICE_COMPILE__
    v += __builtin_amdgcn_update_dpp(0u, v, 0x111, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x112, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x114, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x118, 0xf, 0xf, true);
    const uint32_t hi_add = (uint32_t)__builtin_amdgcn_readlane((int)v, 15);
    if (lane >= 16) v += hi_add;
    return v;
#else
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t u = __shfl_up(v, d, 32);
        if (lane >= d) v += u;
    }
    return v;
#endif
}

__device__ __forceinline__ uint32_t nc_wave_suffix_u32(uint32_t v, int lane) {
#ifdef __HIP_DEVICE_COMPILE__
    v += __builtin_amdgcn_update_dpp(0u, v, 0x101, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x102, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x104, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x108, 0xf, 0xf, true);
    const uint32_t lo_add = (uint32_t)__builtin_amdgcn_readlane((int)v, 16);
    if (lane < 16) v += lo_add;
    return v;
#else
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t u = __shfl_down(v, d, 32);
        if (lane + d < 32) v += u;
    }
    return v;
#endif
}

__device__ __forceinline__ uint32_t nc_bytes4(const uint8_t* p) {
    if (!((uintptr_t)p & 3u)) return *(const uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline bool is_bf16_or_f32(uint32_t dt) {
    return dt == (uint32_t)RAD_BF16 || dt == (uint32_t)RAD_F32;
}

/* ========================================================================== wide_res_init */

__global__ __launch_bounds__(256) void wide_res_init_kernel(
    const void* __restrict__ x, void* __restrict__ r,
    int M, int n, int S, long xr, long xc, long rr, long rc,
    int x_bf16, int r_bf16) {
    const long idx = (long)blockIdx.x * 256 + (long)threadIdx.x;
    const long total = (long)M * n;
    if (idx >= total) return;
    const int m = (int)(idx / n);
    const int d = (int)(idx % n);
    const float v = nc_ld(x, (long)m * xr + (long)d * xc, x_bf16 != 0);
    for (int s = 0; s < S; ++s)
        nc_st(r, (long)m * rr + (long)(s * n + d) * rc, v, r_bf16 != 0);
}

/* ========================================================================== wide_res_read_rmsnorm */

__global__ __launch_bounds__(256) void wide_res_read_rmsnorm_kernel(
    const void* __restrict__ r, const float* __restrict__ rl,
    const void* __restrict__ nw, void* __restrict__ y,
    int n, int S, float eps, long rr, long rc, long rls, long nws, long yr, long yc,
    int r_bf16, int nw_bf16, int y_bf16) {
    __shared__ float sf[8];
    __shared__ float wsum[8];
    const int m    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    if (tid < S) sf[tid] = nc_sigmoid(rl[(long)tid * rls]);
    __syncthreads();

    float ss = 0.0f;
    if (n <= 6144) {
        /* Cache the weighted sum in registers (<= 24 floats/thread) so r[m, S*n] is read ONCE. */
        float vals[24];
        int k = 0;
        for (int d = tid; d < n; d += 256, ++k) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s)
                acc += sf[s] * nc_ld(r, (long)m * rr + (long)(s * n + d) * rc, r_bf16 != 0);
            vals[k] = acc;
            ss += acc * acc;
        }
        ss = r2d_wave_sum(ss);
        if (lane == 0) wsum[wave] = ss;
        __syncthreads();
        if (wave == 0) {
            float total_ss = lane < 8 ? wsum[lane] : 0.0f;
            total_ss = r2d_wave_sum(total_ss);
            if (lane == 0) wsum[0] = rsqrtf(total_ss / (float)n + eps);
        }
        __syncthreads();
        const float inv = wsum[0];
        k = 0;
        for (int d = tid; d < n; d += 256, ++k) {
            const float wv = nc_ld(nw, (long)d * nws, nw_bf16 != 0);
            nc_st(y, (long)m * yr + (long)d * yc, vals[k] * inv * wv, y_bf16 != 0);
        }
    } else {
        for (int d = tid; d < n; d += 256) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s)
                acc += sf[s] * nc_ld(r, (long)m * rr + (long)(s * n + d) * rc, r_bf16 != 0);
            ss += acc * acc;
        }
        ss = r2d_wave_sum(ss);
        if (lane == 0) wsum[wave] = ss;
        __syncthreads();
        if (wave == 0) {
            float total_ss = lane < 8 ? wsum[lane] : 0.0f;
            total_ss = r2d_wave_sum(total_ss);
            if (lane == 0) wsum[0] = rsqrtf(total_ss / (float)n + eps);
        }
        __syncthreads();
        const float inv = wsum[0];
        for (int d = tid; d < n; d += 256) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s)
                acc += sf[s] * nc_ld(r, (long)m * rr + (long)(s * n + d) * rc, r_bf16 != 0);
            const float wv = nc_ld(nw, (long)d * nws, nw_bf16 != 0);
            nc_st(y, (long)m * yr + (long)d * yc, acc * inv * wv, y_bf16 != 0);
        }
    }
}

/* ========================================================================== wide_res_write */

__global__ __launch_bounds__(256) void wide_res_write_kernel(
    void* __restrict__ r, const void* __restrict__ u,
    const float* __restrict__ wl, const float* __restrict__ ret,
    int M, int n, int S, float max_forget,
    long rr, long rc, long ur, long uc, long wls, long rets,
    int r_bf16, int u_bf16) {
    __shared__ float sw[8];
    __shared__ float srho[8];
    const int tid = (int)threadIdx.x;
    if (tid < S) {
        sw[tid]   = 2.0f * nc_sigmoid(wl[(long)tid * wls]);
        srho[tid] = 1.0f - max_forget * nc_sigmoid(-ret[(long)tid * rets]);
    }
    __syncthreads();

    const long idx = (long)blockIdx.x * 256 + (long)tid;
    const long total = (long)M * n;
    if (idx >= total) return;
    const int m = (int)(idx / n);
    const int d = (int)(idx % n);

    const float uv = nc_ld(u, (long)m * ur + (long)d * uc, u_bf16 != 0);
    for (int s = 0; s < S; ++s) {
        const long ri  = (long)m * rr + (long)(s * n + d) * rc;
        const float rv = nc_ld(r, ri, r_bf16 != 0);
        nc_st(r, ri, srho[s] * rv + sw[s] * uv, r_bf16 != 0);
    }
}

/* ========================================================================== clamped_relu2 */

__global__ __launch_bounds__(256) void clamped_relu2_kernel(
    const void* __restrict__ x, void* __restrict__ y,
    int M, int n, float C, float invC, long xr, long xc, long yr, long yc,
    int x_bf16, int y_bf16) {
    const long idx = (long)blockIdx.x * 256 + (long)threadIdx.x;
    const long total = (long)M * n;
    if (idx >= total) return;
    const int m = (int)(idx / n);
    const int c = (int)(idx % n);
    const float v = nc_ld(x, (long)m * xr + (long)c * xc, x_bf16 != 0);
    const float cl = C * tanhf(v * invC);
    const float pos = cl > 0.0f ? cl : 0.0f;
    nc_st(y, (long)m * yr + (long)c * yc, pos * pos, y_bf16 != 0);
}

/* ========================================================================== gdp_conv_step */

__global__ __launch_bounds__(256) void gdp_conv_step_kernel(
    const void* __restrict__ x, const void* __restrict__ w, void* __restrict__ state,
    const int32_t* __restrict__ cu, const int32_t* __restrict__ slots,
    const int32_t* __restrict__ pos, void* __restrict__ y,
    int C, int width, int n_slots,
    long xr, long xc, long wr, long wc, long s0, long s1, long s2,
    long cu_s, long sl_s, long pos_s, long yr, long yc,
    int x_bf16, int w_bf16, int st_bf16, int y_bf16) {
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int s = (int)blockIdx.y;
    if (c >= C) return;

    const int t0 = cu[(long)s * cu_s];
    const int t1 = cu[(long)(s + 1) * cu_s];
    if (t1 <= t0) return;
    const int slot = slots[(long)s * sl_s];
    if (slot < 0 || slot >= n_slots) return;

    const int hist_len = width - 1;
    float wt[16];
    float hist[16];
    for (int k = 0; k < width; ++k)
        wt[k] = nc_ld(w, (long)c * wr + (long)k * wc, w_bf16 != 0);
    for (int k = 0; k < hist_len; ++k)
        hist[k] = nc_ld(state, (long)slot * s0 + (long)c * s1 + (long)k * s2, st_bf16 != 0);

    for (int t = t0; t < t1; ++t) {
        if (pos[(long)t * pos_s] == 0) {
            for (int k = 0; k < hist_len; ++k) hist[k] = 0.0f;
        }
        const float cur = nc_ld(x, (long)t * xr + (long)c * xc, x_bf16 != 0);
        float acc = 0.0f;
        for (int k = 0; k < hist_len; ++k) acc += hist[k] * wt[k];
        acc += cur * wt[width - 1];
        nc_st(y, (long)t * yr + (long)c * yc, nc_silu(acc), y_bf16 != 0);
        for (int k = 0; k + 1 < hist_len; ++k) hist[k] = hist[k + 1];
        hist[hist_len - 1] = cur;
    }
    for (int k = 0; k < hist_len; ++k)
        nc_st(state, (long)slot * s0 + (long)c * s1 + (long)k * s2, hist[k], st_bf16 != 0);
}

/* ========================================================================== gdp_recurrence */

struct GdpRecMeta {
    long qr, qc, kr, kc, vr, vc, ar, ac, br, bc, al_s, dt_s;
    long st0, st1, st2, st3, cu_s, sl_s, sl_c, acc_s, pos_s, or_, oc;
    int  H, dk, dv, nh, n_slots, has_lb, pitch, verify, anchor, fstr, fstep, tmax;
    float lb, q_scale;
    int  q_bf16, k_bf16, v_bf16, a_bf16, b_bf16, o_bf16;
};

__device__ __forceinline__ long gdp_factor_off(int scratch_slot, int h, int idx, const GdpRecMeta& m) {
    return (long)scratch_slot * m.st0 + (long)h * m.st1 +
           (long)(idx / m.dk) * m.st2 + (long)(idx % m.dk) * m.st3;
}

/* Phase-1 anchor replay for split GDP recurrence: replays the previous verify step's accepted
 * prefix from scratch_slot onto the committed anchor slot (column 0) and publishes it.
 * Launched ahead of the split verify kernel so an implicit stream barrier separates reads of the
 * old scratch factors from writes of the new window's factors across all z-blocks. */
template <int MAX_KC>
__global__ __launch_bounds__(128) void gdp_anchor_replay_split_kernel(
    float* __restrict__ state, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ accepted, GdpRecMeta m) {
    const int lane = (int)threadIdx.x;
    const int wave = (int)threadIdx.y;
    const int h    = (int)blockIdx.x;
    const int s    = (int)blockIdx.y;
    const int vi   = (int)blockIdx.z * 4 + wave;
    if (vi >= m.dv) return;

    const int t0 = cu[(long)s * m.cu_s];
    const int t1 = cu[(long)(s + 1) * m.cu_s];
    if (t1 <= t0) return;
    const int a_slot = slots[(long)s * m.sl_s];
    const int b_slot = slots[(long)s * m.sl_s + (long)(m.pitch / 2) * m.sl_c];
    if (a_slot < 0 || a_slot >= m.n_slots || b_slot < 0 || b_slot >= m.n_slots || b_slot == a_slot)
        return;

    const int cnt = (int)state[gdp_factor_off(b_slot, h, 0, m)];
    if (cnt <= 0) return;
    int na = accepted ? accepted[(long)s * m.acc_s] : 1;
    if (na < 1) na = 1;
    if (na > cnt) na = cnt;
    if (na > m.tmax) na = m.tmax;

    const long st_base = (long)a_slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2;
    float S[MAX_KC];
#pragma unroll
    for (int c = 0; c < MAX_KC; ++c) {
        const int ki = lane + 32 * c;
        S[c] = (ki < m.dk) ? state[st_base + (long)ki * m.st3] : 0.0f;
    }

    for (int r = 0; r < na; ++r) {
        const int f = 1 + r * m.fstr;
        const float dec = state[gdp_factor_off(b_slot, h, f, m)];
        if (dec < 0.0f) {
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) S[c] = 0.0f;
        } else {
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) S[c] *= dec;
        }
        for (int j = 0; j < m.nh; ++j) {
            const int fj = f + 1 + j * m.fstep;
            float kr[MAX_KC];
            float sk = 0.0f;
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) {
                const int ki = lane + 32 * c;
                kr[c] = (ki < m.dk) ? state[gdp_factor_off(b_slot, h, fj + ki, m)] : 0.0f;
                sk += S[c] * kr[c];
            }
            sk = r2d_wave_sum(sk);
            const float vv   = state[gdp_factor_off(b_slot, h, fj + m.dk + vi, m)];
            const float beta = state[gdp_factor_off(b_slot, h, fj + m.dk + m.dv, m)];
            const float delta = beta * (vv - sk);
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) S[c] = fmaf(delta, kr[c], S[c]);
        }
    }

#pragma unroll
    for (int c = 0; c < MAX_KC; ++c) {
        const int ki = lane + 32 * c;
        if (ki < m.dk) state[st_base + (long)ki * m.st3] = S[c];
    }
}

/* Register-resident wave32 GDP recurrence split across dv (4 waves = 4 rows of S per block):
 * Used when H * n_seqs is small (decode or single-seq prefill on TP4), creating 16 blocks/head
 * to saturate all 72 CUs with only 4 floats/lane of S (~28 VGPRs). */
template <int MAX_KC>
__global__ __launch_bounds__(128) void gdp_recurrence_split_kernel(
    const void* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
    const void* __restrict__ adec, const void* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ accepted, void* __restrict__ o, GdpRecMeta m) {
    const int lane = (int)threadIdx.x;
    const int wave = (int)threadIdx.y;
    const int h    = (int)blockIdx.x;
    const int s    = (int)blockIdx.y;
    const int vi   = (int)blockIdx.z * 4 + wave;
    if (vi >= m.dv) return;

    const int t0 = cu[(long)s * m.cu_s];
    const int t1 = cu[(long)(s + 1) * m.cu_s];
    if (t1 <= t0) return;
    int na = (!m.anchor && m.verify && accepted) ? accepted[(long)s * m.acc_s] : 1;
    if (na < 1) na = 1;
    if (na > m.pitch) na = m.pitch;
    const int slot = slots[(long)s * m.sl_s + ((!m.anchor && m.verify) ? (long)(na - 1) * m.sl_c : 0L)];
    const int b_slot = m.anchor ? slots[(long)s * m.sl_s + (long)(m.pitch / 2) * m.sl_c] : -1;
    if (slot < 0 || slot >= m.n_slots) return;
    if (m.anchor && (b_slot < 0 || b_slot >= m.n_slots || b_slot == slot)) return;
    const bool is_head_leader = (blockIdx.z == 0 && wave == 0);

    const float a_exp = expf(A_log[(long)h * m.al_s]);
    const float dt_b  = dt_bias[(long)h * m.dt_s];
    constexpr float kL2Eps = 1e-6f;

    const long st_base = (long)slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2;
    float S[MAX_KC];
#pragma unroll
    for (int c = 0; c < MAX_KC; ++c) {
        const int ki = lane + 32 * c;
        S[c] = (ki < m.dk) ? state[st_base + (long)ki * m.st3] : 0.0f;
    }

    for (int t = t0; t < t1; ++t) {
        const int p = pos[(long)t * m.pos_s];
        if (p == 0) {
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) S[c] = 0.0f;
        }

        const float av = nc_ld(adec, (long)t * m.ar + (long)h * m.ac, m.a_bf16 != 0);
        const float x_sp = av + dt_b;
        float g = -a_exp * (x_sp > 20.0f ? x_sp : log1pf(expf(x_sp)));
        if (m.has_lb && g < m.lb) g = m.lb;
        const float decay = expf(g);
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) S[c] *= decay;

        const int step_i = t - t0;
        const bool rec_store = (m.anchor && m.verify && step_i < m.tmax);
        const int rec_base = rec_store ? (1 + step_i * m.fstr) : 0;
        if (rec_store && is_head_leader && lane == 0)
            state[gdp_factor_off(b_slot, h, rec_base, m)] = (p == 0) ? -1.0f : decay;

        for (int j = 0; j < m.nh; ++j) {
            float kr[MAX_KC];
            float kn2 = 0.0f;
            const long kb = (long)t * m.kr + (long)((h * m.nh + j) * m.dk) * m.kc;
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) {
                const int ki = lane + 32 * c;
                const float kv = (ki < m.dk) ? nc_ld(k, kb + (long)ki * m.kc, m.k_bf16 != 0) : 0.0f;
                kr[c] = kv;
                kn2 += kv * kv;
            }
            kn2 = r2d_wave_sum(kn2);
            const float kinv = rsqrtf(kn2 + kL2Eps);
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) kr[c] *= kinv;

            const float bv = nc_ld(b, (long)t * m.br + (long)(h * m.nh + j) * m.bc, m.b_bf16 != 0);
            const float beta = nc_sigmoid(bv);
            const long vb = (long)t * m.vr + (long)((h * m.nh + j) * m.dv) * m.vc;

            float sk = 0.0f;
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) sk += S[c] * kr[c];
            sk = r2d_wave_sum(sk);
            const float vv = nc_ld(v, vb + (long)vi * m.vc, m.v_bf16 != 0);
            if (rec_store) {
                const int fj = rec_base + 1 + j * m.fstep;
                if (is_head_leader) {
#pragma unroll
                    for (int c = 0; c < MAX_KC; ++c) {
                        const int ki = lane + 32 * c;
                        if (ki < m.dk) state[gdp_factor_off(b_slot, h, fj + ki, m)] = kr[c];
                    }
                    if (lane == 0) state[gdp_factor_off(b_slot, h, fj + m.dk + m.dv, m)] = beta;
                }
                if (lane == 0) state[gdp_factor_off(b_slot, h, fj + m.dk + vi, m)] = vv;
            }
            const float delta = beta * (vv - sk);
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) S[c] = fmaf(delta, kr[c], S[c]);
        }

        float qr[MAX_KC];
        float qn2 = 0.0f;
        const long qb = (long)t * m.qr + (long)(h * m.dk) * m.qc;
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) {
            const int ki = lane + 32 * c;
            const float qv = (ki < m.dk) ? nc_ld(q, qb + (long)ki * m.qc, m.q_bf16 != 0) : 0.0f;
            qr[c] = qv;
            qn2 += qv * qv;
        }
        qn2 = r2d_wave_sum(qn2);
        const float qinv = m.q_scale * rsqrtf(qn2 + kL2Eps);

        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) acc = fmaf(S[c], qr[c] * qinv, acc);
        acc = r2d_wave_sum(acc);
        if (lane == 0) {
            const long ob = (long)t * m.or_ + (long)(h * m.dv) * m.oc;
            nc_st(o, ob + (long)vi * m.oc, acc, m.o_bf16 != 0);
        }
        if (!m.anchor && m.verify) {
            if (step_i < m.pitch) {
                const int w_slot = slots[(long)s * m.sl_s + (long)step_i * m.sl_c];
                if (w_slot >= 0 && w_slot < m.n_slots) {
                    const long wb = (long)w_slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2;
#pragma unroll
                    for (int c = 0; c < MAX_KC; ++c) {
                        const int ki = lane + 32 * c;
                        if (ki < m.dk) state[wb + (long)ki * m.st3] = S[c];
                    }
                }
            }
        }
    }

    if (!m.verify) {
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) {
            const int ki = lane + 32 * c;
            if (ki < m.dk) state[st_base + (long)ki * m.st3] = S[c];
        }
        if (m.anchor && is_head_leader && lane == 0)
            state[gdp_factor_off(b_slot, h, 0, m)] = 0.0f;
    } else if (m.anchor && is_head_leader && lane == 0) {
        const int n_rec = (t1 - t0) < m.tmax ? (t1 - t0) : m.tmax;
        state[gdp_factor_off(b_slot, h, 0, m)] = (float)n_rec;
    }
}

/* Vectorized BF16 dk==128 split GDP recurrence: 128-bit float4 state loads/stores and
 * 64-bit uint2 (4x BF16) contiguous q/k loads per lane (d = lane*4 + 0..3) with zero
 * inner-loop dtype branches. Used on all Nano-95B and Flash-422B single-seq prefills and decode. */
__global__ __launch_bounds__(128) void gdp_recurrence_split_bf16_dk128_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ adec, const uint16_t* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ accepted, uint16_t* __restrict__ o, GdpRecMeta m) {
    const int lane = (int)threadIdx.x;
    const int wave = (int)threadIdx.y;
    const int h    = (int)blockIdx.x;
    const int s    = (int)blockIdx.y;
    const int vi   = (int)blockIdx.z * 4 + wave;
    if (vi >= m.dv) return;

    const int t0 = cu[(long)s * m.cu_s];
    const int t1 = cu[(long)(s + 1) * m.cu_s];
    if (t1 <= t0) return;
    int na = (!m.anchor && m.verify && accepted) ? accepted[(long)s * m.acc_s] : 1;
    if (na < 1) na = 1;
    if (na > m.pitch) na = m.pitch;
    const int slot = slots[(long)s * m.sl_s + ((!m.anchor && m.verify) ? (long)(na - 1) * m.sl_c : 0L)];
    const int b_slot = m.anchor ? slots[(long)s * m.sl_s + (long)(m.pitch / 2) * m.sl_c] : -1;
    if (slot < 0 || slot >= m.n_slots) return;
    if (m.anchor && (b_slot < 0 || b_slot >= m.n_slots || b_slot == slot)) return;
    const bool is_head_leader = (blockIdx.z == 0 && wave == 0);

    const float a_exp = expf(A_log[(long)h * m.al_s]);
    const float dt_b  = dt_bias[(long)h * m.dt_s];
    constexpr float kL2Eps = 1e-6f;
    const int ki0 = lane * 4;

    const long st_base = (long)slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2 + ki0;
    float4 sv;
    __builtin_memcpy(&sv, state + st_base, 16);
    float S0 = sv.x, S1 = sv.y, S2 = sv.z, S3 = sv.w;

    for (int t = t0; t < t1; ++t) {
        const int p = pos[(long)t * m.pos_s];
        if (p == 0) {
            S0 = 0.0f; S1 = 0.0f; S2 = 0.0f; S3 = 0.0f;
        }

        const float av = bf16_to_f32(adec[(long)t * m.ar + h]);
        const float x_sp = av + dt_b;
        float g = -a_exp * (x_sp > 20.0f ? x_sp : log1pf(expf(x_sp)));
        if (m.has_lb && g < m.lb) g = m.lb;
        const float decay = expf(g);
        S0 *= decay; S1 *= decay; S2 *= decay; S3 *= decay;

        const int step_i = t - t0;
        const bool rec_store = (m.anchor && m.verify && step_i < m.tmax);
        const int rec_base = rec_store ? (1 + step_i * m.fstr) : 0;
        if (rec_store && is_head_leader && lane == 0)
            state[gdp_factor_off(b_slot, h, rec_base, m)] = (p == 0) ? -1.0f : decay;

        for (int j = 0; j < m.nh; ++j) {
            const long kb = (long)t * m.kr + (long)(h * m.nh + j) * 128L + ki0;
            uint2 kw;
            __builtin_memcpy(&kw, k + kb, 8);
            float k0 = bf16_to_f32((uint16_t)(kw.x & 0xFFFFu));
            float k1 = bf16_to_f32((uint16_t)(kw.x >> 16));
            float k2 = bf16_to_f32((uint16_t)(kw.y & 0xFFFFu));
            float k3 = bf16_to_f32((uint16_t)(kw.y >> 16));
            float kn2 = fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)));
            kn2 = r2d_wave_sum(kn2);
            const float kinv = rsqrtf(kn2 + kL2Eps);
            k0 *= kinv; k1 *= kinv; k2 *= kinv; k3 *= kinv;

            const float beta = nc_sigmoid(bf16_to_f32(b[(long)t * m.br + (h * m.nh + j)]));
            const float vv   = bf16_to_f32(v[(long)t * m.vr + (long)(h * m.nh + j) * m.dv + vi]);
            if (rec_store) {
                const int fj = rec_base + 1 + j * m.fstep;
                if (is_head_leader) {
                    state[gdp_factor_off(b_slot, h, fj + ki0 + 0, m)] = k0;
                    state[gdp_factor_off(b_slot, h, fj + ki0 + 1, m)] = k1;
                    state[gdp_factor_off(b_slot, h, fj + ki0 + 2, m)] = k2;
                    state[gdp_factor_off(b_slot, h, fj + ki0 + 3, m)] = k3;
                    if (lane == 0) state[gdp_factor_off(b_slot, h, fj + 128 + m.dv, m)] = beta;
                }
                if (lane == 0) state[gdp_factor_off(b_slot, h, fj + 128 + vi, m)] = vv;
            }
            float sk = fmaf(S0, k0, fmaf(S1, k1, fmaf(S2, k2, S3 * k3)));
            sk = r2d_wave_sum(sk);
            const float delta = beta * (vv - sk);
            S0 = fmaf(delta, k0, S0);
            S1 = fmaf(delta, k1, S1);
            S2 = fmaf(delta, k2, S2);
            S3 = fmaf(delta, k3, S3);
        }

        const long qb = (long)t * m.qr + (long)h * 128L + ki0;
        uint2 qw;
        __builtin_memcpy(&qw, q + qb, 8);
        const float q0 = bf16_to_f32((uint16_t)(qw.x & 0xFFFFu));
        const float q1 = bf16_to_f32((uint16_t)(qw.x >> 16));
        const float q2 = bf16_to_f32((uint16_t)(qw.y & 0xFFFFu));
        const float q3 = bf16_to_f32((uint16_t)(qw.y >> 16));
        float qn2 = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
        qn2 = r2d_wave_sum(qn2);
        const float qinv = m.q_scale * rsqrtf(qn2 + kL2Eps);

        float acc = fmaf(S0, q0 * qinv, fmaf(S1, q1 * qinv, fmaf(S2, q2 * qinv, S3 * (q3 * qinv))));
        acc = r2d_wave_sum(acc);
        if (lane == 0) o[(long)t * m.or_ + (long)h * m.dv + vi] = f32_to_bf16(acc);

        if (!m.anchor && m.verify) {
            if (step_i < m.pitch) {
                const int w_slot = slots[(long)s * m.sl_s + (long)step_i * m.sl_c];
                if (w_slot >= 0 && w_slot < m.n_slots) {
                    const long wb = (long)w_slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2 + ki0;
                    const float4 out_v = make_float4(S0, S1, S2, S3);
                    __builtin_memcpy(state + wb, &out_v, 16);
                }
            }
        }
    }

    if (!m.verify) {
        const float4 out_v = make_float4(S0, S1, S2, S3);
        __builtin_memcpy(state + st_base, &out_v, 16);
        if (m.anchor && is_head_leader && lane == 0)
            state[gdp_factor_off(b_slot, h, 0, m)] = 0.0f;
    } else if (m.anchor && is_head_leader && lane == 0) {
        const int n_rec = (t1 - t0) < m.tmax ? (t1 - t0) : m.tmax;
        state[gdp_factor_off(b_slot, h, 0, m)] = (float)n_rec;
    }
}

/* Full-head wave32 GDP recurrence (8 waves = full dv per block):
 * Used for large multi-sequence prefill where H * n_seqs already saturates the CUs, reading
 * k/q once per head instead of 16x. */
template <int MAX_VR, int MAX_KC>
__global__ __launch_bounds__(256) void gdp_recurrence_full_kernel(
    const void* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
    const void* __restrict__ adec, const void* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ accepted, void* __restrict__ o, GdpRecMeta m) {
    const int lane = (int)threadIdx.x;
    const int wave = (int)threadIdx.y;
    const int h    = (int)blockIdx.x;
    const int s    = (int)blockIdx.y;

    const int t0 = cu[(long)s * m.cu_s];
    const int t1 = cu[(long)(s + 1) * m.cu_s];
    if (t1 <= t0) return;
    int na = (m.verify && accepted) ? accepted[(long)s * m.acc_s] : 1;
    if (na < 1) na = 1;
    if (!m.anchor && na > m.pitch) na = m.pitch;
    const int slot = slots[(long)s * m.sl_s + ((!m.anchor && m.verify) ? (long)(na - 1) * m.sl_c : 0L)];
    const int b_slot = m.anchor ? slots[(long)s * m.sl_s + (long)(m.pitch / 2) * m.sl_c] : -1;
    if (slot < 0 || slot >= m.n_slots) return;
    if (m.anchor && (b_slot < 0 || b_slot >= m.n_slots || b_slot == slot)) return;

    const float a_exp = expf(A_log[(long)h * m.al_s]);
    const float dt_b  = dt_bias[(long)h * m.dt_s];
    constexpr float kL2Eps = 1e-6f;

    float S[MAX_VR][MAX_KC];
#pragma unroll
    for (int r = 0; r < MAX_VR; ++r) {
        const int vi = wave + 8 * r;
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) {
            const int ki = lane + 32 * c;
            S[r][c] = (vi < m.dv && ki < m.dk)
                ? state[(long)slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2 + (long)ki * m.st3]
                : 0.0f;
        }
    }

    if (m.anchor && m.verify) {
        const int cnt = (int)state[gdp_factor_off(b_slot, h, 0, m)];
        int n_rep = (cnt > 0) ? (na < cnt ? na : cnt) : 0;
        if (n_rep > m.tmax) n_rep = m.tmax;
        for (int rep = 0; rep < n_rep; ++rep) {
            const int f = 1 + rep * m.fstr;
            const float dec = state[gdp_factor_off(b_slot, h, f, m)];
            if (dec < 0.0f) {
#pragma unroll
                for (int r = 0; r < MAX_VR; ++r)
#pragma unroll
                    for (int c = 0; c < MAX_KC; ++c) S[r][c] = 0.0f;
            } else {
#pragma unroll
                for (int r = 0; r < MAX_VR; ++r)
#pragma unroll
                    for (int c = 0; c < MAX_KC; ++c) S[r][c] *= dec;
            }
            for (int j = 0; j < m.nh; ++j) {
                const int fj = f + 1 + j * m.fstep;
                float kr[MAX_KC];
#pragma unroll
                for (int c = 0; c < MAX_KC; ++c) {
                    const int ki = lane + 32 * c;
                    kr[c] = (ki < m.dk) ? state[gdp_factor_off(b_slot, h, fj + ki, m)] : 0.0f;
                }
                const float beta = state[gdp_factor_off(b_slot, h, fj + m.dk + m.dv, m)];
#pragma unroll
                for (int r = 0; r < MAX_VR; ++r) {
                    const int vi = wave + 8 * r;
                    if (vi < m.dv) {
                        float sk = 0.0f;
#pragma unroll
                        for (int c = 0; c < MAX_KC; ++c) sk += S[r][c] * kr[c];
                        sk = r2d_wave_sum(sk);
                        const float vv = state[gdp_factor_off(b_slot, h, fj + m.dk + vi, m)];
                        const float delta = beta * (vv - sk);
#pragma unroll
                        for (int c = 0; c < MAX_KC; ++c) S[r][c] = fmaf(delta, kr[c], S[r][c]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < MAX_VR; ++r) {
            const int vi = wave + 8 * r;
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) {
                const int ki = lane + 32 * c;
                if (vi < m.dv && ki < m.dk)
                    state[(long)slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2 + (long)ki * m.st3] =
                        S[r][c];
            }
        }
        __syncthreads();
    }

    for (int t = t0; t < t1; ++t) {
        const int p = pos[(long)t * m.pos_s];
        if (p == 0) {
#pragma unroll
            for (int r = 0; r < MAX_VR; ++r)
#pragma unroll
                for (int c = 0; c < MAX_KC; ++c) S[r][c] = 0.0f;
        }

        const float av = nc_ld(adec, (long)t * m.ar + (long)h * m.ac, m.a_bf16 != 0);
        const float x_sp = av + dt_b;
        float g = -a_exp * (x_sp > 20.0f ? x_sp : log1pf(expf(x_sp)));
        if (m.has_lb && g < m.lb) g = m.lb;
        const float decay = expf(g);
#pragma unroll
        for (int r = 0; r < MAX_VR; ++r)
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) S[r][c] *= decay;

        const int step_i = t - t0;
        const bool rec_store = (m.anchor && m.verify && step_i < m.tmax);
        const int rec_base = rec_store ? (1 + step_i * m.fstr) : 0;
        if (rec_store && wave == 0 && lane == 0)
            state[gdp_factor_off(b_slot, h, rec_base, m)] = (p == 0) ? -1.0f : decay;

        for (int j = 0; j < m.nh; ++j) {
            float kr[MAX_KC];
            float kn2 = 0.0f;
            const long kb = (long)t * m.kr + (long)((h * m.nh + j) * m.dk) * m.kc;
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) {
                const int ki = lane + 32 * c;
                const float kv = (ki < m.dk) ? nc_ld(k, kb + (long)ki * m.kc, m.k_bf16 != 0) : 0.0f;
                kr[c] = kv;
                kn2 += kv * kv;
            }
            kn2 = r2d_wave_sum(kn2);
            const float kinv = rsqrtf(kn2 + kL2Eps);
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) kr[c] *= kinv;

            const float bv = nc_ld(b, (long)t * m.br + (long)(h * m.nh + j) * m.bc, m.b_bf16 != 0);
            const float beta = nc_sigmoid(bv);
            const long vb = (long)t * m.vr + (long)((h * m.nh + j) * m.dv) * m.vc;
            const int fj = rec_store ? (rec_base + 1 + j * m.fstep) : 0;
            if (rec_store && wave == 0) {
#pragma unroll
                for (int c = 0; c < MAX_KC; ++c) {
                    const int ki = lane + 32 * c;
                    if (ki < m.dk) state[gdp_factor_off(b_slot, h, fj + ki, m)] = kr[c];
                }
                if (lane == 0) state[gdp_factor_off(b_slot, h, fj + m.dk + m.dv, m)] = beta;
            }

#pragma unroll
            for (int r = 0; r < MAX_VR; ++r) {
                const int vi = wave + 8 * r;
                if (vi < m.dv) {
                    float sk = 0.0f;
#pragma unroll
                    for (int c = 0; c < MAX_KC; ++c) sk += S[r][c] * kr[c];
                    sk = r2d_wave_sum(sk);
                    const float vv = nc_ld(v, vb + (long)vi * m.vc, m.v_bf16 != 0);
                    if (rec_store && lane == 0) state[gdp_factor_off(b_slot, h, fj + m.dk + vi, m)] = vv;
                    const float delta = beta * (vv - sk);
#pragma unroll
                    for (int c = 0; c < MAX_KC; ++c) S[r][c] = fmaf(delta, kr[c], S[r][c]);
                }
            }
        }

        float qr[MAX_KC];
        float qn2 = 0.0f;
        const long qb = (long)t * m.qr + (long)(h * m.dk) * m.qc;
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) {
            const int ki = lane + 32 * c;
            const float qv = (ki < m.dk) ? nc_ld(q, qb + (long)ki * m.qc, m.q_bf16 != 0) : 0.0f;
            qr[c] = qv;
            qn2 += qv * qv;
        }
        qn2 = r2d_wave_sum(qn2);
        const float qinv = m.q_scale * rsqrtf(qn2 + kL2Eps);
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) qr[c] *= qinv;

        const long ob = (long)t * m.or_ + (long)(h * m.dv) * m.oc;
#pragma unroll
        for (int r = 0; r < MAX_VR; ++r) {
            const int vi = wave + 8 * r;
            if (vi < m.dv) {
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < MAX_KC; ++c) acc = fmaf(S[r][c], qr[c], acc);
                acc = r2d_wave_sum(acc);
                if (lane == 0) nc_st(o, ob + (long)vi * m.oc, acc, m.o_bf16 != 0);
            }
        }
        if (!m.anchor && m.verify) {
            if (step_i < m.pitch) {
                const int w_slot = slots[(long)s * m.sl_s + (long)step_i * m.sl_c];
                if (w_slot >= 0 && w_slot < m.n_slots) {
#pragma unroll
                    for (int r = 0; r < MAX_VR; ++r) {
                        const int vi = wave + 8 * r;
#pragma unroll
                        for (int c = 0; c < MAX_KC; ++c) {
                            const int ki = lane + 32 * c;
                            if (vi < m.dv && ki < m.dk)
                                state[(long)w_slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2 +
                                      (long)ki * m.st3] = S[r][c];
                        }
                    }
                }
            }
        }
    }

    if (!m.verify) {
#pragma unroll
        for (int r = 0; r < MAX_VR; ++r) {
            const int vi = wave + 8 * r;
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) {
                const int ki = lane + 32 * c;
                if (vi < m.dv && ki < m.dk)
                    state[(long)slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2 + (long)ki * m.st3] =
                        S[r][c];
            }
        }
        if (m.anchor && wave == 0 && lane == 0)
            state[gdp_factor_off(b_slot, h, 0, m)] = 0.0f;
    } else if (m.anchor && wave == 0 && lane == 0) {
        const int n_rec = (t1 - t0) < m.tmax ? (t1 - t0) : m.tmax;
        state[gdp_factor_off(b_slot, h, 0, m)] = (float)n_rec;
    }
}

/* ========================================================================== gdp_rmsnorm_gated */

template <int MAX_DC>
__global__ __launch_bounds__(128) void gdp_rmsnorm_gated_kernel(
    const void* __restrict__ o, const void* __restrict__ z,
    const void* __restrict__ w, void* __restrict__ y,
    int H, int D, float eps,
    long or_, long oc, long zr, long zc, long ws, long yr, long yc,
    int o_bf16, int z_bf16, int w_bf16, int y_bf16) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int h    = (int)blockIdx.x * 4 + wave;
    const int m    = (int)blockIdx.y;
    if (h >= H) return;

    const long off = (long)h * D;
    float g[MAX_DC];
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < MAX_DC; ++c) {
        const int d = lane + 32 * c;
        if (d < D) {
            const float ov = nc_ld(o, (long)m * or_ + (off + d) * oc, o_bf16 != 0);
            const float zv = nc_ld(z, (long)m * zr + (off + d) * zc, z_bf16 != 0);
            const float gv = ov * nc_silu(zv);
            g[c] = gv;
            ss += gv * gv;
        } else {
            g[c] = 0.0f;
        }
    }
    ss = r2d_wave_sum(ss);
    const float inv = rsqrtf(ss / (float)D + eps);
#pragma unroll
    for (int c = 0; c < MAX_DC; ++c) {
        const int d = lane + 32 * c;
        if (d < D) {
            const float wv = nc_ld(w, (off + d) * ws, w_bf16 != 0);
            nc_st(y, (long)m * yr + (off + d) * yc, g[c] * inv * wv, y_bf16 != 0);
        }
    }
}

/* ========================================================================== quant_fp8_pow2 */

__global__ __launch_bounds__(128) void quant_fp8_pow2_kernel(
    const void* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    int M, int n, long xr, long xc, long qr, long qc, long sr, int x_bf16) {
    const int lane = (int)threadIdx.x & 31;
    const int r    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (r >= M) return;

    float am = 0.0f;
    for (int d = lane; d < n; d += 32)
        am = fmaxf(am, fabsf(nc_ld(x, (long)r * xr + (long)d * xc, x_bf16 != 0)));
    am = nc_wave_max(am);

    float sc = 0.0f;
    float inv = 0.0f;
    if (am > 0.0f) {
        if (isfinite(am)) {
            int exponent = 0;
            const float frac = frexpf(am * (1.0f / 448.0f), &exponent);
            sc = ldexpf(1.0f, exponent - (frac == 0.5f ? 1 : 0));
            inv = 1.0f / sc;
        } else {
            sc = am;
            inv = 0.0f;
        }
    }
    if (lane == 0) s[(long)r * sr] = sc;

    for (int d = lane; d < n; d += 32) {
        const float raw = nc_ld(x, (long)r * xr + (long)d * xc, x_bf16 != 0);
        float v = (am > 0.0f) ? (raw * inv) : (isnan(raw) ? raw : 0.0f);
        if (isnan(v)) v = fabsf(v);
        else if (v > 448.0f) v = 448.0f;
        else if (v < -448.0f) v = -448.0f;
        q[(long)r * qr + (long)d * qc] = (uint8_t)r2d_fp8::f32_to_e4m3(v);
    }
}

/* ========================================================================== dsa_index_store */

__device__ __forceinline__ void dsa_index_store_body(
    const uint8_t* __restrict__ k, const float* __restrict__ ks,
    const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    int M, int n, int bs, long pages, long kp, long ksp, long smp, long cp, long ct) {
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m >= M) return;

    const int32_t slot = sm[(long)m * smp];
    if (slot < 0 || (long)slot >= pages * bs) return;

    const long page = (long)(slot / bs), off = (long)(slot % bs);
    uint8_t* dst = cache + page * cp + off * ct;
    for (int d = lane * 4; d < n; d += 128)
        *(uint32_t*)(dst + d) = nc_bytes4(k + (long)m * kp + d);
    if (lane == 0) *(float*)(dst + n) = ks[(long)m * ksp];
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(128) void dsa_index_store_kernel(
    const uint8_t* __restrict__ k, const float* __restrict__ ks,
    const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    int M, int n, int bs, long pages, long kp, long ksp, long smp, long cp, long ct) {
    if constexpr (CH::on) r2d_chain_wait();
    dsa_index_store_body(k, ks, sm, cache, M, n, bs, pages, kp, ksp, smp, cp, ct);
    if constexpr (CH::on) r2d_chain_done();
}

/* ========================================================================== dsa_token_score */

struct DsaScoreMeta {
    long qr, qh, qsr, qsc, gr, gc, kp, kt, btr, btc, cur, pos_s, op;
    int  rows, cols, seqs, pages, bs, window, row0, heads, n;
    float norm;
};

__global__ __launch_bounds__(64) void dsa_rebase_cu_kernel(
    const int32_t* __restrict__ cu, int32_t* __restrict__ out,
    long cs, long os, int count, int row0) {
    for (int i = (int)threadIdx.x; i < count; i += (int)blockDim.x)
        out[(long)i * os] = cu[(long)i * cs] - row0;
}

typedef _Float16 nc_f16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float nc_fdot2(float acc, uint32_t a, uint32_t b) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(nc_f16x2, a),
                                  __builtin_bit_cast(nc_f16x2, b), acc, false);
}
__device__ __forceinline__ uint16_t nc_e4m3_to_f16(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 8;
    const uint32_t a = b & 0x7Fu;
    const uint32_t norm = (a << 7) + 0x2000u;
#ifdef __HIP_DEVICE_COMPILE__
    const uint32_t sub = __builtin_amdgcn_perm(0x23222120u, 0x1e1c1800u, a & 7u) << 8;
#else
    const uint32_t tbl = (a < 4u) ? 0x1e1c1800u : 0x23222120u;
    const uint32_t sub = ((tbl >> ((a & 3u) << 3)) & 0xFFu) << 8;
#endif
    const uint32_t m = (a < 8u) ? sub : norm;
    return (uint16_t)(s | ((a == 0x7Fu) ? 0x7e00u : m));
}
__device__ __forceinline__ uint32_t nc_e4m3_pair_f16x2(uint32_t lo, uint32_t hi) {
    return (uint32_t)nc_e4m3_to_f16(lo) | ((uint32_t)nc_e4m3_to_f16(hi) << 16);
}
#ifdef __HIP_DEVICE_COMPILE__
__device__ __forceinline__ uint32_t nc_lut_pair_d16(const uint16_t* lut, uint32_t b0, uint32_t b1) {
    uint32_t out;
    const uint32_t a0 = (uint32_t)(uintptr_t)(lut + b0);
    const uint32_t a1 = (uint32_t)(uintptr_t)(lut + b1);
    asm volatile("ds_read_u16 %0, %1\n\t"
                 "ds_read_u16_d16_hi %0, %2"
                 : "=&v"(out)
                 : "v"(a0), "v"(a1));
    return out;
}
#else
__device__ __forceinline__ uint32_t nc_lut_pair_d16(const uint16_t* lut, uint32_t b0, uint32_t b1) {
    return (uint32_t)lut[b0] | ((uint32_t)lut[b1] << 16);
}
#endif

/* 2D register-tiled prefill kernel for NemoChonk DSA (heads=4, n=128, rows>=16):
 * QT=8 query rows x KT=4 keys/lane (512 keys/WG, blockDim=128).
 * Eliminates sh_k staging & inner-loop barriers, uses a 512 B E4M3->FP16 LDS LUT
 * to keep VALU focused on v_dot2c_f32_f16, and swizzles grid(Q_tiles, K_tiles)
 * so all query tiles share each 512-key block hot in L2 cache (~2.5x vs 1lpk<8>). */
__global__ __launch_bounds__(128) void dsa_token_score_h4_n128_2d_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, DsaScoreMeta m) {
    constexpr int QT = 8;
    constexpr int KT = 4;
    constexpr int kBlockKeys = 128 * KT;

    __shared__ uint32_t sh_q[QT][4][64];
    __shared__ float    sh_cf[QT][4];
    __shared__ uint16_t sh_lut[256];
    __shared__ int      sh_seq[QT], sh_rem[QT], sh_all_same, sh_max_rem;

    const int tid  = (int)threadIdx.x;
    const int o_r0 = (int)blockIdx.x * QT;
    const int nq   = min(QT, m.rows - o_r0);
    const int tb   = (int)blockIdx.y * kBlockKeys;

    if (tid < QT) {
        int s = -1, rem = 0;
        if (tid < nq) {
            const int r = m.row0 + o_r0 + tid;
            for (int i = 0; i < m.seqs; ++i) {
                if (r >= cu[(long)i * m.cur] && r < cu[(long)(i + 1) * m.cur]) {
                    s = i;
                    break;
                }
            }
            const int p = (s >= 0) ? pos[(long)r * m.pos_s] : -1;
            rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
        }
        sh_seq[tid] = s;
        sh_rem[tid] = rem;
    }
    lds_barrier();

    if (tid == 0) {
        int s0 = sh_seq[0];
        bool same = (s0 >= 0);
        int mrem = 0;
        for (int qi = 0; qi < nq; ++qi) {
            if (sh_rem[qi] > mrem) mrem = sh_rem[qi];
            if (sh_seq[qi] != s0) same = false;
        }
        sh_all_same = same ? 1 : 0;
        sh_max_rem  = mrem;
    }
    lds_barrier();

    const int max_rem = sh_max_rem;
    if (tb >= max_rem) {
        for (int qi = 0; qi < nq; ++qi) {
            for (int t = tid; t < kBlockKeys; t += 128) {
                const int tok = tb + t;
                if (tok < m.cols) out[(long)(o_r0 + qi) * m.op + tok] = -INFINITY;
            }
        }
        return;
    }

    const int bs = m.bs;
    const bool bs_pow2  = (bs & (bs - 1)) == 0;
    const int  bs_shift = bs_pow2 ? __builtin_ctz((unsigned)bs) : 0;
    const int  bs_mask  = bs - 1;
    const bool fast_b16 = (bs == 16 && m.btc == 1);

    if (sh_all_same) {
        sh_lut[tid]       = nc_e4m3_to_f16((uint32_t)tid);
        sh_lut[tid + 128] = nc_e4m3_to_f16((uint32_t)(tid + 128));

        for (int idx = tid; idx < QT * 4 * 32; idx += 128) {
            const int c  = idx & 31;
            const int h  = (idx >> 5) & 3;
            const int qi = idx >> 7;
            uint32_t x = 0u, y = 0u;
            if (qi < nq) {
                const int r = m.row0 + o_r0 + qi;
                const uint32_t qw = nc_bytes4(q + (long)r * m.qr + (long)h * m.qh + c * 4);
                x = nc_e4m3_pair_f16x2(qw & 0xffu, (qw >> 8) & 0xffu);
                y = nc_e4m3_pair_f16x2((qw >> 16) & 0xffu, qw >> 24);
            }
            sh_q[qi][h][c * 2 + 0] = x;
            sh_q[qi][h][c * 2 + 1] = y;
        }
        if (tid < QT * 4) {
            const int qi = tid >> 2;
            const int h  = tid & 3;
            if (qi < nq) {
                const int r = m.row0 + o_r0 + qi;
                sh_cf[qi][h] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                               gate[(long)r * m.gr + (long)h * m.gc];
            } else {
                sh_cf[qi][h] = 0.0f;
            }
        }
        lds_barrier();

        const int32_t* bt_row = bt + (long)sh_seq[0] * m.btr;
        const uint8_t* kp_ptr[KT];
        float ksc[KT];
        int my_tok[KT];
#pragma unroll
        for (int k = 0; k < KT; ++k) {
            const int tok = tb + k * 128 + tid;
            my_tok[k] = tok;
            int p = -1;
            if (tok < m.cols && tok < max_rem) {
                if (fast_b16) {
                    p = bt_row[(long)(tok >> 4)];
                } else {
                    const int blk = bs_pow2 ? (tok >> bs_shift) : (tok / bs);
                    p = bt_row[(long)blk * m.btc];
                }
                if (p >= m.pages) p = -1;
            }
            if (p >= 0) {
                const int off = fast_b16 ? (tok & 15) : (bs_pow2 ? (tok & bs_mask) : (tok % bs));
                const uint8_t* ptr = cache + (long)p * m.kp + (long)off * m.kt;
                kp_ptr[k] = ptr;
                std::memcpy(&ksc[k], ptr + 128, 4);
            } else {
                kp_ptr[k] = nullptr;
                ksc[k] = 0.0f;
            }
        }

        float acc[QT][4][KT];
#pragma unroll
        for (int qi = 0; qi < QT; ++qi)
#pragma unroll
            for (int h = 0; h < 4; ++h)
#pragma unroll
                for (int k = 0; k < KT; ++k)
                    acc[qi][h][k] = 0.0f;

#pragma unroll 1
        for (int iter = 0; iter < 8; ++iter) {
            uint4 kv[KT];
#pragma unroll
            for (int k = 0; k < KT; ++k) {
                if (kp_ptr[k]) std::memcpy(&kv[k], kp_ptr[k] + iter * 16, 16);
                else kv[k] = make_uint4(0u, 0u, 0u, 0u);
            }
            const int qb = iter * 8;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t kh[KT][2];
#pragma unroll
                for (int k = 0; k < KT; ++k) {
                    const uint32_t w = (r == 0) ? kv[k].x
                                     : (r == 1) ? kv[k].y
                                     : (r == 2) ? kv[k].z : kv[k].w;
                    kh[k][0] = nc_lut_pair_d16(sh_lut, w & 0xffu, (w >> 8) & 0xffu);
                    kh[k][1] = nc_lut_pair_d16(sh_lut, (w >> 16) & 0xffu, w >> 24);
                }
                const int qo = qb + r * 2;
#pragma unroll
                for (int qi = 0; qi < QT; ++qi) {
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        uint2 qv;
                        std::memcpy(&qv, &sh_q[qi][h][qo], 8);
#pragma unroll
                        for (int k = 0; k < KT; ++k) {
                            float a = acc[qi][h][k];
                            a = nc_fdot2(a, qv.x, kh[k][0]);
                            a = nc_fdot2(a, qv.y, kh[k][1]);
                            acc[qi][h][k] = a;
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int k = 0; k < KT; ++k) {
            const int tok = my_tok[k];
            if (tok < m.cols) {
                const float kn = ksc[k] * m.norm;
#pragma unroll
                for (int qi = 0; qi < QT; ++qi) {
                    if (qi < nq) {
                        if (!kp_ptr[k] || tok >= sh_rem[qi]) {
                            out[(long)(o_r0 + qi) * m.op + tok] = -INFINITY;
                        } else {
                            const float sum = fmaxf(acc[qi][0][k], 0.0f) * sh_cf[qi][0]
                                            + fmaxf(acc[qi][1][k], 0.0f) * sh_cf[qi][1]
                                            + fmaxf(acc[qi][2][k], 0.0f) * sh_cf[qi][2]
                                            + fmaxf(acc[qi][3][k], 0.0f) * sh_cf[qi][3];
                            out[(long)(o_r0 + qi) * m.op + tok] = sum * kn;
                        }
                    }
                }
            }
        }
        return;
    }

    /* Mixed-seq boundary fallback (non-unrolled to keep hot-path ISA compact). */
    const int lane = tid & 31;
    const int d = lane << 2;
    for (int qi = 0; qi < nq; ++qi) {
        const int o_r = o_r0 + qi;
        const int seq = sh_seq[qi];
        const int rem = sh_rem[qi];
        if (seq < 0 || tb >= rem) {
            for (int t = tid; t < kBlockKeys; t += 128) {
                const int tok = tb + t;
                if (tok < m.cols) out[(long)o_r * m.op + tok] = -INFINITY;
            }
            continue;
        }
        const int r = m.row0 + o_r;
        const uint8_t* q_row = q + (long)r * m.qr + d;
        uint32_t qh[4][2];
        float cf[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t qw = nc_bytes4(q_row + (long)h * m.qh);
            qh[h][0] = nc_e4m3_pair_f16x2(qw & 0xffu, (qw >> 8) & 0xffu);
            qh[h][1] = nc_e4m3_pair_f16x2((qw >> 16) & 0xffu, qw >> 24);
            cf[h] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                    gate[(long)r * m.gr + (long)h * m.gc];
        }
        const int32_t* bt_row = bt + (long)seq * m.btr;
        const int wave = tid >> 5;
        for (int kb = wave; kb < kBlockKeys; kb += 4) {
            const int tok = tb + kb;
            if (tok >= m.cols) continue;
            int p = -1;
            if (tok < rem) {
                const int blk = bs_pow2 ? (tok >> bs_shift) : (tok / bs);
                p = bt_row[(long)blk * m.btc];
                if (p >= m.pages) p = -1;
            }
            if (p < 0) {
                if (lane == 0) out[(long)o_r * m.op + tok] = -INFINITY;
                continue;
            }
            const int off = bs_pow2 ? (tok & bs_mask) : (tok % bs);
            const uint8_t* kp = cache + (long)p * m.kp + (long)off * m.kt;
            const uint32_t kw = nc_bytes4(kp + d);
            const uint32_t kh0 = nc_e4m3_pair_f16x2(kw & 0xffu, (kw >> 8) & 0xffu);
            const uint32_t kh1 = nc_e4m3_pair_f16x2((kw >> 16) & 0xffu, kw >> 24);
            float d0 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[0][0], kh0), qh[0][1], kh1));
            float d1 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[1][0], kh0), qh[1][1], kh1));
            float d2 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[2][0], kh0), qh[2][1], kh1));
            float d3 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[3][0], kh0), qh[3][1], kh1));
            if (lane == 0) {
                float ksc;
                std::memcpy(&ksc, kp + 128, 4);
                const float sum = fmaxf(d0, 0.0f) * cf[0] + fmaxf(d1, 0.0f) * cf[1]
                                + fmaxf(d2, 0.0f) * cf[2] + fmaxf(d3, 0.0f) * cf[3];
                out[(long)o_r * m.op + tok] = sum * ksc * m.norm;
            }
        }
    }
}

/* Templated zero-sh_k, zero-inner-barrier 2D sh_lut kernel for decode/verify (rows < 16).
 * KT=2 (256 keys/WG) doubles WG count at 16K-131K ctx and lowers VGPR pressure vs 1lpk. */
template <int QT, int KT>
__global__ __launch_bounds__(128) void dsa_token_score_h4_n128_dec2d_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, DsaScoreMeta m) {
    constexpr int kBlockKeys = 128 * KT;

    __shared__ uint32_t sh_q[QT][4][64];
    __shared__ float    sh_cf[QT][4];
    __shared__ uint16_t sh_lut[256];
    __shared__ int      sh_seq[QT], sh_rem[QT], sh_all_same, sh_max_rem;

    const int tid  = (int)threadIdx.x;
    const int o_r0 = (int)blockIdx.x * QT;
    const int nq   = min(QT, m.rows - o_r0);
    const int tb   = (int)blockIdx.y * kBlockKeys;

    if (tid < QT) {
        int s = -1, rem = 0;
        if (tid < nq) {
            const int r = m.row0 + o_r0 + tid;
            for (int i = 0; i < m.seqs; ++i) {
                if (r >= cu[(long)i * m.cur] && r < cu[(long)(i + 1) * m.cur]) {
                    s = i;
                    break;
                }
            }
            const int p = (s >= 0) ? pos[(long)r * m.pos_s] : -1;
            rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
        }
        sh_seq[tid] = s;
        sh_rem[tid] = rem;
    }
    lds_barrier();

    if (tid == 0) {
        int s0 = sh_seq[0];
        bool same = (s0 >= 0);
        int mrem = 0;
        for (int qi = 0; qi < nq; ++qi) {
            if (sh_rem[qi] > mrem) mrem = sh_rem[qi];
            if (sh_seq[qi] != s0) same = false;
        }
        sh_all_same = same ? 1 : 0;
        sh_max_rem  = mrem;
    }
    lds_barrier();

    const int max_rem = sh_max_rem;
    if (tb >= max_rem) {
        for (int qi = 0; qi < nq; ++qi) {
            for (int t = tid; t < kBlockKeys; t += 128) {
                const int tok = tb + t;
                if (tok < m.cols) out[(long)(o_r0 + qi) * m.op + tok] = -INFINITY;
            }
        }
        return;
    }

    const int bs = m.bs;
    const bool bs_pow2  = (bs & (bs - 1)) == 0;
    const int  bs_shift = bs_pow2 ? __builtin_ctz((unsigned)bs) : 0;
    const int  bs_mask  = bs - 1;
    const bool fast_b16 = (bs == 16 && m.btc == 1);

    if (sh_all_same) {
        sh_lut[tid]       = nc_e4m3_to_f16((uint32_t)tid);
        sh_lut[tid + 128] = nc_e4m3_to_f16((uint32_t)(tid + 128));

        for (int idx = tid; idx < QT * 4 * 32; idx += 128) {
            const int c  = idx & 31;
            const int h  = (idx >> 5) & 3;
            const int qi = idx >> 7;
            uint32_t x = 0u, y = 0u;
            if (qi < nq) {
                const int r = m.row0 + o_r0 + qi;
                const uint32_t qw = nc_bytes4(q + (long)r * m.qr + (long)h * m.qh + c * 4);
                x = nc_e4m3_pair_f16x2(qw & 0xffu, (qw >> 8) & 0xffu);
                y = nc_e4m3_pair_f16x2((qw >> 16) & 0xffu, qw >> 24);
            }
            sh_q[qi][h][c * 2 + 0] = x;
            sh_q[qi][h][c * 2 + 1] = y;
        }
        if (tid < QT * 4) {
            const int qi = tid >> 2;
            const int h  = tid & 3;
            if (qi < nq) {
                const int r = m.row0 + o_r0 + qi;
                sh_cf[qi][h] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                               gate[(long)r * m.gr + (long)h * m.gc];
            } else {
                sh_cf[qi][h] = 0.0f;
            }
        }
        lds_barrier();

        const int32_t* bt_row = bt + (long)sh_seq[0] * m.btr;
        const uint8_t* kp_ptr[KT];
        float ksc[KT];
        int my_tok[KT];
#pragma unroll
        for (int k = 0; k < KT; ++k) {
            const int tok = tb + k * 128 + tid;
            my_tok[k] = tok;
            int p = -1;
            if (tok < m.cols && tok < max_rem) {
                if (fast_b16) {
                    p = bt_row[(long)(tok >> 4)];
                } else {
                    const int blk = bs_pow2 ? (tok >> bs_shift) : (tok / bs);
                    p = bt_row[(long)blk * m.btc];
                }
                if (p >= m.pages) p = -1;
            }
            if (p >= 0) {
                const int off = fast_b16 ? (tok & 15) : (bs_pow2 ? (tok & bs_mask) : (tok % bs));
                const uint8_t* ptr = cache + (long)p * m.kp + (long)off * m.kt;
                kp_ptr[k] = ptr;
                std::memcpy(&ksc[k], ptr + 128, 4);
            } else {
                kp_ptr[k] = nullptr;
                ksc[k] = 0.0f;
            }
        }

        float acc[QT][4][KT];
#pragma unroll
        for (int qi = 0; qi < QT; ++qi)
#pragma unroll
            for (int h = 0; h < 4; ++h)
#pragma unroll
                for (int k = 0; k < KT; ++k)
                    acc[qi][h][k] = 0.0f;

#pragma unroll 1
        for (int iter = 0; iter < 8; ++iter) {
            uint4 kv[KT];
#pragma unroll
            for (int k = 0; k < KT; ++k) {
                if (kp_ptr[k]) std::memcpy(&kv[k], kp_ptr[k] + iter * 16, 16);
                else kv[k] = make_uint4(0u, 0u, 0u, 0u);
            }
            const int qb = iter * 8;
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                uint32_t kh[2][KT][2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int k = 0; k < KT; ++k) {
                        const uint32_t w = (s2 * 2 + r == 0) ? kv[k].x
                                         : (s2 * 2 + r == 1) ? kv[k].y
                                         : (s2 * 2 + r == 2) ? kv[k].z : kv[k].w;
                        kh[r][k][0] = (uint32_t)sh_lut[w & 0xffu]
                                    | ((uint32_t)sh_lut[(w >> 8) & 0xffu] << 16);
                        kh[r][k][1] = (uint32_t)sh_lut[(w >> 16) & 0xffu]
                                    | ((uint32_t)sh_lut[w >> 24] << 16);
                    }
                }
                const int qo = qb + s2 * 4;
#pragma unroll
                for (int qi = 0; qi < QT; ++qi) {
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        uint4 qv;
                        std::memcpy(&qv, &sh_q[qi][h][qo], 16);
#pragma unroll
                        for (int k = 0; k < KT; ++k) {
                            float a = acc[qi][h][k];
                            a = nc_fdot2(a, qv.x, kh[0][k][0]);
                            a = nc_fdot2(a, qv.y, kh[0][k][1]);
                            a = nc_fdot2(a, qv.z, kh[1][k][0]);
                            a = nc_fdot2(a, qv.w, kh[1][k][1]);
                            acc[qi][h][k] = a;
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int k = 0; k < KT; ++k) {
            const int tok = my_tok[k];
            if (tok < m.cols) {
                const float kn = ksc[k] * m.norm;
#pragma unroll
                for (int qi = 0; qi < QT; ++qi) {
                    if (qi < nq) {
                        if (!kp_ptr[k] || tok >= sh_rem[qi]) {
                            out[(long)(o_r0 + qi) * m.op + tok] = -INFINITY;
                        } else {
                            const float sum = fmaxf(acc[qi][0][k], 0.0f) * sh_cf[qi][0]
                                            + fmaxf(acc[qi][1][k], 0.0f) * sh_cf[qi][1]
                                            + fmaxf(acc[qi][2][k], 0.0f) * sh_cf[qi][2]
                                            + fmaxf(acc[qi][3][k], 0.0f) * sh_cf[qi][3];
                            out[(long)(o_r0 + qi) * m.op + tok] = sum * kn;
                        }
                    }
                }
            }
        }
        return;
    }

    const int lane = tid & 31;
    const int d = lane << 2;
    for (int qi = 0; qi < nq; ++qi) {
        const int o_r = o_r0 + qi;
        const int seq = sh_seq[qi];
        const int rem = sh_rem[qi];
        if (seq < 0 || tb >= rem) {
            for (int t = tid; t < kBlockKeys; t += 128) {
                const int tok = tb + t;
                if (tok < m.cols) out[(long)o_r * m.op + tok] = -INFINITY;
            }
            continue;
        }
        const int r = m.row0 + o_r;
        const uint8_t* q_row = q + (long)r * m.qr + d;
        uint32_t qh[4][2];
        float cf[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t qw = nc_bytes4(q_row + (long)h * m.qh);
            qh[h][0] = nc_e4m3_pair_f16x2(qw & 0xffu, (qw >> 8) & 0xffu);
            qh[h][1] = nc_e4m3_pair_f16x2((qw >> 16) & 0xffu, qw >> 24);
            cf[h] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                    gate[(long)r * m.gr + (long)h * m.gc];
        }
        const int32_t* bt_row = bt + (long)seq * m.btr;
        const int wave = tid >> 5;
        for (int kb = wave; kb < kBlockKeys; kb += 4) {
            const int tok = tb + kb;
            if (tok >= m.cols) continue;
            int p = -1;
            if (tok < rem) {
                const int blk = bs_pow2 ? (tok >> bs_shift) : (tok / bs);
                p = bt_row[(long)blk * m.btc];
                if (p >= m.pages) p = -1;
            }
            if (p < 0) {
                if (lane == 0) out[(long)o_r * m.op + tok] = -INFINITY;
                continue;
            }
            const int off = bs_pow2 ? (tok & bs_mask) : (tok % bs);
            const uint8_t* kp = cache + (long)p * m.kp + (long)off * m.kt;
            const uint32_t kw = nc_bytes4(kp + d);
            const uint32_t kh0 = nc_e4m3_pair_f16x2(kw & 0xffu, (kw >> 8) & 0xffu);
            const uint32_t kh1 = nc_e4m3_pair_f16x2((kw >> 16) & 0xffu, kw >> 24);
            float d0 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[0][0], kh0), qh[0][1], kh1));
            float d1 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[1][0], kh0), qh[1][1], kh1));
            float d2 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[2][0], kh0), qh[2][1], kh1));
            float d3 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[3][0], kh0), qh[3][1], kh1));
            if (lane == 0) {
                float ksc;
                std::memcpy(&ksc, kp + 128, 4);
                const float sum = fmaxf(d0, 0.0f) * cf[0] + fmaxf(d1, 0.0f) * cf[1]
                                + fmaxf(d2, 0.0f) * cf[2] + fmaxf(d3, 0.0f) * cf[3];
                out[(long)o_r * m.op + tok] = sum * ksc * m.norm;
            }
        }
    }
}

/* 1-lane-per-key (1lpk) Q-tiled kernel for NemoChonk DSA (heads=4, n=128).
 * Block 128 (4 waves x 32 lanes): each wave handles 32 consecutive keys (1 key/lane),
 * so one WG covers 128 keys x QT query rows with zero wave shuffles and 100% coalesced
 * 128-byte output stores. Eliminates both the prefill rows<512 q4 cliff (64K-1M ctx)
 * and decode M=4..8 K-cache re-reading. */
template <int QT>
__global__ __launch_bounds__(128, (QT <= 4) ? 4 : 3) void dsa_token_score_h4_n128_1lpk_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, DsaScoreMeta m) {
    constexpr int kBlockKeys = 128;
    __shared__ uint32_t sh_q[QT][4][64];
    __shared__ float    sh_cf[QT][4];
    __shared__ uint32_t sh_k[4][32][17];
    __shared__ float    sh_ksc[4][32];
    __shared__ int      sh_seq[QT], sh_rem[QT], sh_all_same, sh_max_rem;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int o_r0 = (int)blockIdx.y * QT;
    const int nq   = min(QT, m.rows - o_r0);
    const int tb   = (int)blockIdx.x * kBlockKeys;

    if (tid < QT) {
        int s = -1, rem = 0;
        if (tid < nq) {
            const int r = m.row0 + o_r0 + tid;
            for (int i = 0; i < m.seqs; ++i) {
                if (r >= cu[(long)i * m.cur] && r < cu[(long)(i + 1) * m.cur]) {
                    s = i;
                    break;
                }
            }
            const int p = (s >= 0) ? pos[(long)r * m.pos_s] : -1;
            rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
        }
        sh_seq[tid] = s;
        sh_rem[tid] = rem;
    }
    lds_barrier();

    if (tid == 0) {
        int s0 = sh_seq[0];
        bool same = (s0 >= 0);
        int mrem = 0;
        for (int qi = 0; qi < nq; ++qi) {
            if (sh_rem[qi] > mrem) mrem = sh_rem[qi];
            if (sh_seq[qi] != s0) same = false;
        }
        sh_all_same = same ? 1 : 0;
        sh_max_rem  = mrem;
    }
    lds_barrier();

    const int max_rem = sh_max_rem;
    if (tb >= max_rem) {
        for (int qi = 0; qi < nq; ++qi) {
            const int tok = tb + tid;
            if (tok < m.cols) out[(long)(o_r0 + qi) * m.op + tok] = -INFINITY;
        }
        return;
    }

    const int bs = m.bs;
    const bool bs_pow2  = (bs & (bs - 1)) == 0;
    const int  bs_shift = bs_pow2 ? __builtin_ctz((unsigned)bs) : 0;
    const int  bs_mask  = bs - 1;
    const int  wbase    = tb + wave * 32;

    if (sh_all_same) {
        /* Stage unpacked FP16x2 queries for all QT rows x 4 heads cooperatively. */
        for (int idx = tid; idx < QT * 4 * 32; idx += 128) {
            const int p_idx = idx & 31;
            const int h     = (idx >> 5) & 3;
            const int qi    = idx >> 7;
            if (qi < nq) {
                const int r = m.row0 + o_r0 + qi;
                const uint32_t qw = nc_bytes4(q + (long)r * m.qr + (long)h * m.qh + p_idx * 4);
                sh_q[qi][h][p_idx * 2 + 0] = nc_e4m3_pair_f16x2(qw & 0xffu, (qw >> 8) & 0xffu);
                sh_q[qi][h][p_idx * 2 + 1] = nc_e4m3_pair_f16x2((qw >> 16) & 0xffu, qw >> 24);
            } else {
                sh_q[qi][h][p_idx * 2 + 0] = 0u;
                sh_q[qi][h][p_idx * 2 + 1] = 0u;
            }
        }
        if (tid < QT * 4) {
            const int qi = tid >> 2;
            const int h  = tid & 3;
            if (qi < nq) {
                const int r = m.row0 + o_r0 + qi;
                sh_cf[qi][h] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                               gate[(long)r * m.gr + (long)h * m.gc];
            } else {
                sh_cf[qi][h] = 0.0f;
            }
        }

        const int32_t* bt_row = bt + (long)sh_seq[0] * m.btr;
        const bool fast_b16 = (bs == 16 && m.btc == 1);
        int pg0 = -1, pg1 = -1;
        if (fast_b16) {
            if (wbase < m.cols && wbase < max_rem) {
                const int p = bt_row[(long)(wbase >> 4)];
                pg0 = (p >= 0 && p < m.pages) ? p : -1;
            }
            if (wbase + 16 < m.cols && wbase + 16 < max_rem) {
                const int p = bt_row[(long)((wbase >> 4) + 1)];
                pg1 = (p >= 0 && p < m.pages) ? p : -1;
            }
        }

        auto lookup_pg = [&](int tok) -> int {
            if (tok >= m.cols || tok >= max_rem) return -1;
            if (fast_b16) return ((tok - wbase) < 16) ? pg0 : pg1;
            const int blk = bs_pow2 ? (tok >> bs_shift) : (tok / bs);
            const int p = bt_row[(long)blk * m.btc];
            return (p >= 0 && p < m.pages) ? p : -1;
        };

        const int my_tok = wbase + lane;
        const int my_pg  = lookup_pg(my_tok);

        float acc[QT][4];
#pragma unroll
        for (int qi = 0; qi < QT; ++qi)
#pragma unroll
            for (int h = 0; h < 4; ++h)
                acc[qi][h] = 0.0f;

        const int sub = lane >> 2;
        const int sl  = lane & 3;
        const int lim = min(32, min(m.cols, max_rem) - wbase);

        if (lim > 0) {
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
#pragma unroll 1
                for (int it = 0; it < 4; ++it) {
                    const int k_idx = it * 8 + sub;
                    const int tok = wbase + k_idx;
                    const int p = lookup_pg(tok);
                    if (p >= 0) {
                        const int off = bs_pow2 ? (tok & bs_mask) : (tok % bs);
                        const uint8_t* kp = cache + (long)p * m.kp + (long)off * m.kt;
                        uint4 kv;
                        std::memcpy(&kv, kp + half * 64 + sl * 16, 16);
                        sh_k[wave][k_idx][sl * 4 + 0] = kv.x;
                        sh_k[wave][k_idx][sl * 4 + 1] = kv.y;
                        sh_k[wave][k_idx][sl * 4 + 2] = kv.z;
                        sh_k[wave][k_idx][sl * 4 + 3] = kv.w;
                        if (half == 0 && sl == 0) {
                            float sc;
                            std::memcpy(&sc, kp + 128, 4);
                            sh_ksc[wave][k_idx] = sc;
                        }
                    }
                }
                lds_barrier();

                if (my_pg >= 0) {
                    const int q_base = half * 32;
#pragma unroll 1
                    for (int c = 0; c < 8; ++c) {
                        const uint32_t w0 = sh_k[wave][lane][c * 2 + 0];
                        const uint32_t w1 = sh_k[wave][lane][c * 2 + 1];
                        const uint32_t kh0 = nc_e4m3_pair_f16x2(w0 & 0xffu, (w0 >> 8) & 0xffu);
                        const uint32_t kh1 = nc_e4m3_pair_f16x2((w0 >> 16) & 0xffu, w0 >> 24);
                        const uint32_t kh2 = nc_e4m3_pair_f16x2(w1 & 0xffu, (w1 >> 8) & 0xffu);
                        const uint32_t kh3 = nc_e4m3_pair_f16x2((w1 >> 16) & 0xffu, w1 >> 24);
                        const int q_off = q_base + c * 4;
#pragma unroll
                        for (int qi = 0; qi < QT; ++qi) {
#pragma unroll
                            for (int h = 0; h < 4; ++h) {
                                float a = acc[qi][h];
                                const uint32_t q0 = sh_q[qi][h][q_off + 0];
                                const uint32_t q1 = sh_q[qi][h][q_off + 1];
                                const uint32_t q2 = sh_q[qi][h][q_off + 2];
                                const uint32_t q3 = sh_q[qi][h][q_off + 3];
                                a = nc_fdot2(a, q0, kh0);
                                a = nc_fdot2(a, q1, kh1);
                                a = nc_fdot2(a, q2, kh2);
                                a = nc_fdot2(a, q3, kh3);
                                acc[qi][h] = a;
                            }
                        }
                    }
                }
                if (half == 0) lds_barrier();
            }
        } else {
            lds_barrier();
        }

        if (my_tok < m.cols) {
            const float kn = (my_pg >= 0) ? (sh_ksc[wave][lane] * m.norm) : 0.0f;
#pragma unroll
            for (int qi = 0; qi < QT; ++qi) {
                if (qi < nq) {
                    if (my_pg < 0 || my_tok >= sh_rem[qi]) {
                        out[(long)(o_r0 + qi) * m.op + my_tok] = -INFINITY;
                    } else {
                        const float sum = fmaxf(acc[qi][0], 0.0f) * sh_cf[qi][0]
                                        + fmaxf(acc[qi][1], 0.0f) * sh_cf[qi][1]
                                        + fmaxf(acc[qi][2], 0.0f) * sh_cf[qi][2]
                                        + fmaxf(acc[qi][3], 0.0f) * sh_cf[qi][3];
                        out[(long)(o_r0 + qi) * m.op + my_tok] = sum * kn;
                    }
                }
            }
        }
        return;
    }

    /* Mixed-seq boundary fallback: process each row with its own block table. */
    const int d = lane << 2;
    for (int qi = 0; qi < nq; ++qi) {
        const int o_r = o_r0 + qi;
        const int seq = sh_seq[qi];
        const int rem = sh_rem[qi];
        if (seq < 0 || tb >= rem) {
            const int tok = tb + tid;
            if (tok < m.cols) out[(long)o_r * m.op + tok] = -INFINITY;
            continue;
        }
        const int r = m.row0 + o_r;
        const uint8_t* q_row = q + (long)r * m.qr + d;
        uint32_t qh[4][2];
        float cf[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t qw = nc_bytes4(q_row + (long)h * m.qh);
            qh[h][0] = nc_e4m3_pair_f16x2(qw & 0xffu, (qw >> 8) & 0xffu);
            qh[h][1] = nc_e4m3_pair_f16x2((qw >> 16) & 0xffu, qw >> 24);
            cf[h] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                    gate[(long)r * m.gr + (long)h * m.gc];
        }
        const int32_t* bt_row = bt + (long)seq * m.btr;
        for (int kb = 0; kb < 32; kb += 4) {
            int tok[4], pg[4];
            uint32_t kw[4];
            float ksc[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                tok[t] = wbase + kb + t;
                int p = -1;
                if (tok[t] < m.cols && tok[t] < rem) {
                    const int blk = bs_pow2 ? (tok[t] >> bs_shift) : (tok[t] / bs);
                    p = bt_row[(long)blk * m.btc];
                    if (p >= m.pages) p = -1;
                }
                pg[t] = p;
                if (p >= 0) {
                    const int off = bs_pow2 ? (tok[t] & bs_mask) : (tok[t] % bs);
                    const uint8_t* kp = cache + (long)p * m.kp + (long)off * m.kt;
                    kw[t] = nc_bytes4(kp + d);
                    std::memcpy(&ksc[t], kp + 128, 4);
                } else {
                    kw[t] = 0u;
                    ksc[t] = 0.0f;
                }
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (tok[t] >= m.cols) continue;
                if (pg[t] < 0) {
                    if (lane == 0) out[(long)o_r * m.op + tok[t]] = -INFINITY;
                    continue;
                }
                const uint32_t kh0 = nc_e4m3_pair_f16x2(kw[t] & 0xffu, (kw[t] >> 8) & 0xffu);
                const uint32_t kh1 = nc_e4m3_pair_f16x2((kw[t] >> 16) & 0xffu, kw[t] >> 24);
                float d0 = nc_fdot2(nc_fdot2(0.0f, qh[0][0], kh0), qh[0][1], kh1);
                float d1 = nc_fdot2(nc_fdot2(0.0f, qh[1][0], kh0), qh[1][1], kh1);
                float d2 = nc_fdot2(nc_fdot2(0.0f, qh[2][0], kh0), qh[2][1], kh1);
                float d3 = nc_fdot2(nc_fdot2(0.0f, qh[3][0], kh0), qh[3][1], kh1);
                d0 = r2d_wave_sum(d0);
                d1 = r2d_wave_sum(d1);
                d2 = r2d_wave_sum(d2);
                d3 = r2d_wave_sum(d3);
                if (lane == 0) {
                    const float sum = fmaxf(d0, 0.0f) * cf[0] + fmaxf(d1, 0.0f) * cf[1]
                                    + fmaxf(d2, 0.0f) * cf[2] + fmaxf(d3, 0.0f) * cf[3];
                    out[(long)o_r * m.op + tok[t]] = sum * ksc[t] * m.norm;
                }
            }
        }
    }
}

/* Wave32 software-E4M3 Lightning Indexer scoring:
 * 4 waves per block, 1 block handles 32 key tokens of one query row (8 keys/wave).
 * Query row [heads, n] + combined head coefficients [heads] are staged once in LDS. */
__global__ __launch_bounds__(128) void dsa_token_score_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, DsaScoreMeta m) {
    constexpr int kKeysPerWave = 8;
    constexpr int kBlockKeys   = 4 * kKeysPerWave;
    __shared__ float coeffs[64];
    __shared__ float sh_e4m3[256];
    __shared__ int   sh_seq, sh_rem;
    extern __shared__ uint8_t qa[]; /* m.heads * m.n bytes */

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int o_r  = (int)blockIdx.y;
    const int r    = m.row0 + o_r;
    const int tb   = (int)blockIdx.x * kBlockKeys;

    sh_e4m3[tid]       = r2d_fp8::e4m3((uint32_t)tid);
    sh_e4m3[tid + 128] = r2d_fp8::e4m3((uint32_t)(tid + 128));

    if (tid == 0) {
        int s = -1;
        for (int i = 0; i < m.seqs; ++i) {
            if (r >= cu[(long)i * m.cur] && r < cu[(long)(i + 1) * m.cur]) {
                s = i;
                break;
            }
        }
        sh_seq = s;
        const int p = (s >= 0) ? pos[(long)r * m.pos_s] : -1;
        sh_rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
    }
    __syncthreads();

    const int seq = sh_seq;
    const int rem = sh_rem;
    if (tb >= rem || seq < 0) {
        for (int i = tid; i < kBlockKeys; i += 128)
            if (tb + i < m.cols) out[(long)o_r * m.op + tb + i] = -INFINITY;
        return;
    }

    if (tid < m.heads)
        coeffs[tid] = qs[(long)r * m.qsr + (long)tid * m.qsc] *
                      gate[(long)r * m.gr + (long)tid * m.gc];

    const int n4 = m.n >> 2;
    const int total_q4 = m.heads * n4;
    for (int j = tid; j < total_q4; j += 128) {
        const int h = j / n4;
        const int d = (j % n4) << 2;
        *(uint32_t*)(qa + h * m.n + d) = nc_bytes4(q + (long)r * m.qr + (long)h * m.qh + d);
    }
    __syncthreads();

    for (int ki = 0; ki < kKeysPerWave; ++ki) {
        const int tok = tb + wave * kKeysPerWave + ki;
        if (tok >= m.cols) continue;
        if (tok >= rem) {
            if (lane == 0) out[(long)o_r * m.op + tok] = -INFINITY;
            continue;
        }
        const int pg = bt[(long)seq * m.btr + (long)(tok / m.bs) * m.btc];
        if (pg < 0 || pg >= m.pages) {
            if (lane == 0) out[(long)o_r * m.op + tok] = -INFINITY;
            continue;
        }
        const uint8_t* kp = cache + (long)pg * m.kp + (long)(tok % m.bs) * m.kt;
        const float k_sc = *(const float*)(kp + m.n);

        if (m.n <= 128) {
            const int d = lane << 2;
            const uint32_t kw = (d < m.n) ? nc_bytes4(kp + d) : 0u;
            const float k0 = (d < m.n) ? sh_e4m3[kw & 0xffu] : 0.0f;
            const float k1 = (d < m.n) ? sh_e4m3[(kw >> 8) & 0xffu] : 0.0f;
            const float k2 = (d < m.n) ? sh_e4m3[(kw >> 16) & 0xffu] : 0.0f;
            const float k3 = (d < m.n) ? sh_e4m3[(kw >> 24) & 0xffu] : 0.0f;

            float sum = 0.0f;
            for (int h = 0; h < m.heads; ++h) {
                const uint32_t qw = (d < m.n) ? *(const uint32_t*)(qa + h * m.n + d) : 0u;
                float dot = 0.0f;
                if (d < m.n) {
                    dot = fmaf(k0, sh_e4m3[qw & 0xffu],
                          fmaf(k1, sh_e4m3[(qw >> 8) & 0xffu],
                          fmaf(k2, sh_e4m3[(qw >> 16) & 0xffu],
                               k3 * sh_e4m3[(qw >> 24) & 0xffu])));
                }
                dot = r2d_wave_sum(dot);
                sum += fmaxf(dot, 0.0f) * coeffs[h];
            }
            if (lane == 0) out[(long)o_r * m.op + tok] = sum * k_sc * m.norm;
        } else {
            float sum = 0.0f;
            for (int h = 0; h < m.heads; ++h) {
                float dot = 0.0f;
                for (int d = lane << 2; d < m.n; d += 128) {
                    const uint32_t kw = nc_bytes4(kp + d);
                    const uint32_t qw = *(const uint32_t*)(qa + h * m.n + d);
                    dot += sh_e4m3[kw & 0xffu] * sh_e4m3[qw & 0xffu]
                         + sh_e4m3[(kw >> 8) & 0xffu] * sh_e4m3[(qw >> 8) & 0xffu]
                         + sh_e4m3[(kw >> 16) & 0xffu] * sh_e4m3[(qw >> 16) & 0xffu]
                         + sh_e4m3[(kw >> 24) & 0xffu] * sh_e4m3[(qw >> 24) & 0xffu];
                }
                dot = r2d_wave_sum(dot);
                sum += fmaxf(dot, 0.0f) * coeffs[h];
            }
            if (lane == 0) out[(long)o_r * m.op + tok] = sum * k_sc * m.norm;
        }
    }
}

/* ========================================================================== dsa_token_select */

constexpr int kSelThreads = 256;
constexpr int kSelWave    = 32;
constexpr int kSelWaves   = kSelThreads / kSelWave;
constexpr int kSelBins    = 256;
constexpr int kSelLdsCap  = 8192;

static inline int select_lds_cap() {
    static const int cap = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return 0;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return 0;
        const size_t stat = 4096;
        if (pr.sharedMemPerBlock <= stat) return 0;
        const size_t room = (pr.sharedMemPerBlock - stat) / sizeof(uint32_t);
        return (int)(room < (size_t)kSelLdsCap ? room : (size_t)kSelLdsCap);
    }();
    return cap;
}

__device__ __forceinline__ uint32_t dsa_keyof(float v, int32_t slot) {
    if (slot < 0 || !__builtin_isfinite(v)) return 0u;
    const uint32_t bits = (v == 0.0f) ? 0u : __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void sel_bin_suffix(const uint32_t* hist, uint32_t* suf, uint32_t* wt) {
    const int t = (int)threadIdx.x, lane = t & 31, wave = t >> 5;
    uint32_t x = 0;
    if (t < kSelBins) {
        x = nc_wave_suffix_u32(hist[t], lane);
        if (lane == 0) wt[wave] = x;
    }
    __syncthreads();
    if (t < kSelBins) {
        uint32_t above = 0;
        for (int w = wave + 1; w < kSelBins / kSelWave; ++w) above += wt[w];
        suf[t] = x + above;
    }
    __syncthreads();
}

__device__ __forceinline__ void sel_counts_before(const uint32_t* wsum, int lane, int wave,
                                                  uint32_t* before, uint32_t* total) {
    const uint32_t c   = lane < kSelWaves ? wsum[lane] : 0u;
    const uint32_t inc = nc_wave_prefix_u32(c, lane);
    const int w        = __builtin_amdgcn_readfirstlane(wave);
    *before = (uint32_t)__builtin_amdgcn_readlane((int)(inc - c), w);
    *total  = (uint32_t)__builtin_amdgcn_readlane((int)inc, kSelWaves - 1);
}

__device__ __forceinline__ void dsa_token_select_body(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s, int cap,
    uint32_t* sh_key) {
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t sh_T, sh_need, sh_out;
    __shared__ int      sh_seq;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    if (t == 0) sh_seq = -1;
    __syncthreads();
    for (int i = t; i < nseq; i += kSelThreads)
        if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) sh_seq = i;
    __syncthreads();

    const int seq = sh_seq;
    const int p   = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    int32_t* ou   = slots + (size_t)m * o_ld;

    if (seq < 0 || p < 0) {
        for (int i = t; i < topk + win; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = 0;
        return;
    }

    const int max_tok = nb * bs;
    const int win_lo  = max(0, p - win + 1);
    const int win_hi  = min(p + 1, max_tok);
    const int sc_lim  = scores ? min(s_cols, max_tok) : max_tok;
    const int rem_end = min(win_lo, sc_lim);

    const float*   sc = scores ? (scores + (size_t)m * s_ld) : nullptr;
    const int32_t* tb = bt + (size_t)seq * bt_rs;

    auto slot_at = [&](int tok) -> int32_t {
        const int32_t pg = tb[(long)(tok / bs) * bt_cs];
        return (pg >= 0) ? (int32_t)(pg * bs + (tok % bs)) : -1;
    };
    auto key_at = [&](int tok) -> uint32_t {
        return dsa_keyof(sc ? sc[tok] : 0.0f, slot_at(tok));
    };

    if (!scores && rem_end <= topk && win == 0) {
        if (t == 0) sh_out = 0;
        __syncthreads();
        for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
            const int b = b0 + t;
            int32_t sl = -1;
            if (b < rem_end) sl = slot_at(b);
            const bool valid = (b < rem_end) && (sl >= 0);
            const unsigned long long mv = __ballot(valid);
            const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
            if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
            __syncthreads();
            uint32_t before_v = 0, tot_v = 0;
            sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
            const uint32_t base_v = sh_out + before_v;
            if (valid) ou[base_v + rv] = sl;
            __syncthreads();
            if (t == 0) sh_out += tot_v;
            __syncthreads();
        }
        const uint32_t total_out = sh_out;
        for (int i = t + (int)total_out; i < topk; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
        return;
    }

    const bool cached = (cap > 0 && rem_end <= cap);
    if (cached) {
        for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
            const int b = b0 + t;
            if (b < rem_end) sh_key[b] = key_at(b);
        }
        __syncthreads();
    }

    uint32_t T = 0, need = 0;
    if (rem_end > topk) {
        uint32_t fixed = 0, want = (uint32_t)topk;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0;
            __syncthreads();
            const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int b = t; b < rem_end; b += kSelThreads) {
                const uint32_t k = cached ? sh_key[b] : key_at(b);
                if (k != 0u && (k & mask) == (fixed & mask))
                    atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            const bool every = (shift == 24) && (suf[0] <= want);
            fixed = every ? 0u : sh_T;
            want  = sh_need;
            if (every) break;
        }
        T    = fixed;
        need = want;
    }

    __syncthreads();
    if (t == 0) sh_out = 0;
    __syncthreads();

    uint32_t taken_eq = 0;
    for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
        const int b = b0 + t;
        uint32_t k = 0;
        if (b < rem_end) k = cached ? sh_key[b] : key_at(b);
        const bool hi = (k != 0u) && (rem_end <= topk || k > T);
        const bool eq = (k != 0u) && (rem_end > topk) && (k == T);

        const unsigned long long mh = __ballot(hi), me = __ballot(eq);
        const uint32_t rh = (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
        const uint32_t re = (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mh);
        __syncthreads();
        uint32_t before_h = 0, tot_h = 0;
        sel_counts_before(wsum, lane, wave, &before_h, &tot_h);
        const uint32_t base_h = sh_out + before_h;
        __syncthreads();
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(me);
        __syncthreads();
        uint32_t before_e = 0, tot_e = 0;
        sel_counts_before(wsum, lane, wave, &before_e, &tot_e);
        const uint32_t base_e = taken_eq + before_e;

        if (hi) {
            const uint32_t sl_idx = base_h + rh;
            if (sl_idx < (uint32_t)topk) ou[sl_idx] = slot_at(b);
        }
        if (eq) {
            const uint32_t rnk = base_e + re;
            if (rnk < need) {
                const uint32_t sl_idx = (uint32_t)topk - need + rnk;
                ou[sl_idx] = slot_at(b);
            }
        }
        __syncthreads();
        if (t == 0) sh_out += tot_h;
        taken_eq += tot_e;
        __syncthreads();
    }

    if (t == 0) {
        if (rem_end > topk && T != 0u) sh_out = (uint32_t)topk;
    }
    __syncthreads();

    for (int b0 = win_lo; b0 < win_hi; b0 += kSelThreads) {
        const int b = b0 + t;
        int32_t sl = -1;
        if (b < win_hi) sl = slot_at(b);
        const bool valid = (b < win_hi) && (sl >= 0);
        const unsigned long long mv = __ballot(valid);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0, tot_v = 0;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        const uint32_t base_v = sh_out + before_v;
        if (valid) ou[base_v + rv] = sl;
        __syncthreads();
        if (t == 0) sh_out += tot_v;
        __syncthreads();
    }

    const uint32_t total_out = sh_out;
    for (int i = t + (int)total_out; i < topk + win; i += kSelThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_token_select_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s, int cap) {
    extern __shared__ uint32_t sh_key[];
    if constexpr (CH::on) r2d_chain_wait();
    dsa_token_select_body(scores, bt, pos, cu, slots, length, nb, bs, topk, win, nseq, s_cols,
                          s_ld, bt_rs, bt_cs, o_ld, pos_s, cu_s, len_s, cap, sh_key);
    if constexpr (CH::on) r2d_chain_done();
}

/* ========================================================================== dsa_token_select split-K
 * 2-scan 12-bit Split-K + exact refinement for decode (M <= 32, max_rem > kSelLdsCap, topk <= 4096).
 * Keeps bounded scratch independent of context length (<= ~4.75 MiB at topk=2048 up to 512K+ ctx).
 * Preserves 100% bit-exact ordering & ascending-index tie-breaking against dsa_token_select_body.
 */
constexpr int kSelSplitMaxM      = 32;
constexpr int kSelSplitMaxSplits = 32;
constexpr int kSelSplitTargetWgs = 144;  /* 72 CUs * 2 WGs/CU on gfx1030 */
constexpr int kSelSplitBins      = 4096; /* 12-bit top radix: k >> 20 */
constexpr int kSelSplitMaxTopk   = 4096;
constexpr int kSelSplitCandCap   = 8192;

enum : int {
    kSelModeEmpty    = 0,
    kSelModeAll      = 1,
    kSelModeFast     = 2,
    kSelModeFallback = 3,
};

struct DsaSelSplitRow {
    int seq;
    int p;
    int win_lo;
    int win_hi;
    int rem_end;
    int blk_per_split;
    int mode;
    int b0;
    int b_min;
    uint32_t want0;
    uint32_t n_cand;
    uint32_t pad;
};

static inline int dsa_sel_choose_splits(int M, long max_rem) {
    if (M < 1 || M > kSelSplitMaxM || max_rem <= kSelLdsCap) return 1;
    int s = kSelSplitTargetWgs / M;
    if (s > kSelSplitMaxSplits) s = kSelSplitMaxSplits;
    long by_len = (max_rem + 2047L) / 2048L;
    if ((long)s > by_len) s = (int)by_len;
    if (s < 2) return 1;
    return s;
}

static inline size_t dsa_sel_align16(size_t x) { return (x + 15u) & ~size_t(15u); }

struct DsaSelScratchLayout {
    size_t cand_off;
    size_t hist_off;
    size_t off_cand_off;
    size_t row_st_off;
    size_t total;
    int    cand_stride;
};

static inline DsaSelScratchLayout dsa_sel_scratch_layout(int M, int S, int topk) {
    DsaSelScratchLayout L{};
    L.cand_stride = topk + kSelSplitCandCap;
    L.cand_off = 0u;
    size_t cur = dsa_sel_align16((size_t)M * (size_t)L.cand_stride * sizeof(uint64_t));
    L.hist_off = cur;
    cur += dsa_sel_align16((size_t)M * (size_t)S * (size_t)kSelSplitBins * sizeof(uint32_t));
    L.off_cand_off = cur;
    cur += dsa_sel_align16((size_t)M * (size_t)S * sizeof(uint32_t));
    L.row_st_off = cur;
    cur += dsa_sel_align16((size_t)M * sizeof(DsaSelSplitRow));
    L.total = cur;
    return L;
}

/* Kernel 1: Grid (S, M), Block 256, 16 KB LDS. First (and possibly only) full scan of scores. */
__device__ __forceinline__ void dsa_sel_split_p1_body(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    uint32_t* __restrict__ part_hist, DsaSelSplitRow* __restrict__ row_st,
    int nb, int bs, int win, int nseq, int s_cols, int S,
    long s_ld, long bt_rs, long bt_cs, long pos_s, long cu_s) {
    __shared__ uint32_t sh_hist[kSelSplitBins];
    __shared__ int sh_seq;

    const int s = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int t = (int)threadIdx.x;

    if (t == 0) sh_seq = -1;
    __syncthreads();
    for (int i = t; i < nseq; i += kSelThreads)
        if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) sh_seq = i;
    __syncthreads();

    const int seq = sh_seq;
    const int p   = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    if (seq < 0 || p < 0) {
        if (s == 0 && t == 0) {
            DsaSelSplitRow r{};
            r.seq = seq;
            r.p = p;
            r.mode = kSelModeEmpty;
            row_st[m] = r;
        }
        return;
    }

    const int max_tok = nb * bs;
    const int win_lo  = max(0, p - win + 1);
    const int win_hi  = min(p + 1, max_tok);
    const int sc_lim  = min(s_cols, max_tok);
    const int rem_end = min(win_lo, sc_lim);
    const int n_blks  = (rem_end + bs - 1) / bs;
    const int bps     = (n_blks + S - 1) / S;

    if (s == 0 && t == 0) {
        DsaSelSplitRow r{};
        r.seq = seq;
        r.p = p;
        r.win_lo = win_lo;
        r.win_hi = win_hi;
        r.rem_end = rem_end;
        r.blk_per_split = bps;
        r.mode = kSelModeAll;
        row_st[m] = r;
    }

    for (int i = t; i < kSelSplitBins; i += kSelThreads) sh_hist[i] = 0u;
    __syncthreads();

    const int blk_lo = s * bps;
    const int blk_hi = min(blk_lo + bps, n_blks);
    const int tok_lo = blk_lo * bs;
    const int tok_hi = min(blk_hi * bs, rem_end);

    if (tok_lo < tok_hi) {
        const float*   sc = scores + (size_t)m * (size_t)s_ld;
        const int32_t* tb = bt + (size_t)seq * (size_t)bt_rs;
        const bool vec4_ok = (bs == 16 && bt_cs == 1 && (((uintptr_t)sc & 15u) == 0u) &&
                              ((tok_lo & 3) == 0));
        if (vec4_ok) {
            const int g4_lo = tok_lo >> 2;
            const int g4_hi = (tok_hi + 3) >> 2;
            for (int g4 = g4_lo + t; g4 < g4_hi; g4 += kSelThreads) {
                const int tok0 = g4 << 2;
                const int32_t pg = tb[(long)(tok0 >> 4)];
                if (pg < 0) continue;
                if (tok0 + 4 <= tok_hi) {
                    const float4 v = *(const float4*)(sc + (size_t)tok0);
                    const uint32_t k0 = dsa_keyof(v.x, 0);
                    const uint32_t k1 = dsa_keyof(v.y, 0);
                    const uint32_t k2 = dsa_keyof(v.z, 0);
                    const uint32_t k3 = dsa_keyof(v.w, 0);
                    if (k0 != 0u) atomicAdd(&sh_hist[k0 >> 20], 1u);
                    if (k1 != 0u) atomicAdd(&sh_hist[k1 >> 20], 1u);
                    if (k2 != 0u) atomicAdd(&sh_hist[k2 >> 20], 1u);
                    if (k3 != 0u) atomicAdd(&sh_hist[k3 >> 20], 1u);
                } else {
                    for (int tok = tok0; tok < tok_hi; ++tok) {
                        const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                        if (k != 0u) atomicAdd(&sh_hist[k >> 20], 1u);
                    }
                }
            }
        } else {
            for (int tok = tok_lo + t; tok < tok_hi; tok += kSelThreads) {
                const int32_t pg = tb[(long)(tok / bs) * bt_cs];
                if (pg < 0) continue;
                const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                if (k != 0u) atomicAdd(&sh_hist[k >> 20], 1u);
            }
        }
        __syncthreads();
    }

    uint32_t* dst = part_hist + ((size_t)m * (size_t)S + (size_t)s) * (size_t)kSelSplitBins;
    for (int i = t; i < kSelSplitBins; i += kSelThreads) dst[i] = sh_hist[i];
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_sel_split_p1_hist12(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    uint32_t* __restrict__ part_hist, DsaSelSplitRow* __restrict__ row_st,
    int nb, int bs, int win, int nseq, int s_cols, int S,
    long s_ld, long bt_rs, long bt_cs, long pos_s, long cu_s) {
    if constexpr (CH::on) r2d_chain_wait();
    dsa_sel_split_p1_body(scores, bt, pos, cu, part_hist, row_st,
                          nb, bs, win, nseq, s_cols, S,
                          s_ld, bt_rs, bt_cs, pos_s, cu_s);
    if constexpr (CH::on) r2d_chain_done();
}

/* Kernel 2: Grid (M,), Block 256, ~16.4 KB LDS. Reduces histograms, finds boundary bin B0,
 * and computes exclusive per-split candidate offsets (strict ascending order, zero atomics). */
__device__ __forceinline__ void dsa_sel_split_p2_body(
    const uint32_t* __restrict__ part_hist,
    uint32_t* __restrict__ off_cand, DsaSelSplitRow* __restrict__ row_st,
    int topk, int S) {
    __shared__ uint32_t sh_suf[kSelSplitBins];
    __shared__ uint32_t sh_wave_tot[kSelWaves];
    __shared__ uint32_t sh_part_cnt[kSelSplitMaxSplits];
    __shared__ int      sh_mode, sh_b0, sh_b_min;
    __shared__ uint32_t sh_want0;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    const DsaSelSplitRow rs = row_st[m];
    if (rs.mode == kSelModeEmpty) return;

    const size_t row_off = (size_t)m * (size_t)S * (size_t)kSelSplitBins;
    const bool h_v4 = (((uintptr_t)(part_hist + row_off) & 15u) == 0u);
    if (h_v4) {
        const int n4 = kSelSplitBins >> 2;
        for (int i4 = t; i4 < n4; i4 += kSelThreads) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            for (int s = 0; s < S; ++s) {
                const uint4 v = *(const uint4*)(part_hist + row_off + (size_t)s * (size_t)kSelSplitBins + (size_t)(i4 << 2));
                a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
            }
            *(uint4*)(sh_suf + (i4 << 2)) = make_uint4(a0, a1, a2, a3);
        }
    } else {
        for (int i = t; i < kSelSplitBins; i += kSelThreads) {
            uint32_t acc = 0u;
            for (int s = 0; s < S; ++s)
                acc += part_hist[row_off + (size_t)s * (size_t)kSelSplitBins + (size_t)i];
            sh_suf[i] = acc;
        }
    }
    __syncthreads();

    /* In-place 4096-bin suffix sum: each thread owns 16 contiguous bins [t*16, t*16+16). */
    const int base = t * 16;
    const uint4 v0 = *(const uint4*)(sh_suf + base + 0);
    const uint4 v1 = *(const uint4*)(sh_suf + base + 4);
    const uint4 v2 = *(const uint4*)(sh_suf + base + 8);
    const uint4 v3 = *(const uint4*)(sh_suf + base + 12);
    const uint32_t lsum =
        (v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w) +
        (v2.x + v2.y) + (v2.z + v2.w) + (v3.x + v3.y) + (v3.z + v3.w);
    const uint32_t w_suf = nc_wave_suffix_u32(lsum, lane);
    if (lane == 0) sh_wave_tot[wave] = w_suf;
    __syncthreads();

    uint32_t carry = w_suf - lsum;
    for (int w = wave + 1; w < kSelWaves; ++w) carry += sh_wave_tot[w];
    uint4 o3, o2, o1, o0;
    carry += v3.w; o3.w = carry; carry += v3.z; o3.z = carry;
    carry += v3.y; o3.y = carry; carry += v3.x; o3.x = carry;
    carry += v2.w; o2.w = carry; carry += v2.z; o2.z = carry;
    carry += v2.y; o2.y = carry; carry += v2.x; o2.x = carry;
    carry += v1.w; o1.w = carry; carry += v1.z; o1.z = carry;
    carry += v1.y; o1.y = carry; carry += v1.x; o1.x = carry;
    carry += v0.w; o0.w = carry; carry += v0.z; o0.z = carry;
    carry += v0.y; o0.y = carry; carry += v0.x; o0.x = carry;
    *(uint4*)(sh_suf + base + 0)  = o0;
    *(uint4*)(sh_suf + base + 4)  = o1;
    *(uint4*)(sh_suf + base + 8)  = o2;
    *(uint4*)(sh_suf + base + 12) = o3;
    __syncthreads();

    if (t == 0) {
        sh_mode = kSelModeFallback;
        sh_b0 = 0;
        sh_b_min = 0;
        sh_want0 = 0u;
        if (rs.rem_end <= topk || sh_suf[0] <= (uint32_t)topk) {
            sh_mode = kSelModeAll;
            sh_b_min = 0;
        }
    }
    __syncthreads();

    if (sh_mode != kSelModeAll) {
        const uint32_t want = (uint32_t)topk;
        for (int b = t; b < kSelSplitBins; b += kSelThreads) {
            const uint32_t s_cur = sh_suf[b];
            const uint32_t s_nxt = (b + 1 < kSelSplitBins) ? sh_suf[b + 1] : 0u;
            if (s_cur >= want && s_nxt < want) {
                const uint32_t cnt0 = s_cur - s_nxt;
                sh_b0 = b;
                sh_b_min = b;
                sh_want0 = want - s_nxt;
                sh_mode = (cnt0 <= (uint32_t)kSelSplitCandCap) ? kSelModeFast : kSelModeFallback;
            }
        }
    }
    __syncthreads();

    const int mode = sh_mode;
    if (mode == kSelModeAll || mode == kSelModeFast) {
        const int b_min = sh_b_min;
        const int b_aligned = (b_min + 3) & ~3;
        for (int s0 = 0; s0 < S; s0 += kSelWaves) {
            const int s = s0 + wave;
            uint32_t c = 0u;
            if (s < S) {
                const uint32_t* h = part_hist + row_off + (size_t)s * (size_t)kSelSplitBins;
                if (h_v4 && b_aligned < kSelSplitBins) {
                    if (b_min + lane < b_aligned) c += h[b_min + lane];
                    const int i4_lo = b_aligned >> 2;
                    const int i4_hi = kSelSplitBins >> 2;
                    for (int i4 = i4_lo + lane; i4 < i4_hi; i4 += 32) {
                        const uint4 v = *(const uint4*)(h + (i4 << 2));
                        c += (v.x + v.y) + (v.z + v.w);
                    }
                } else {
                    for (int b = b_min + lane; b < kSelSplitBins; b += 32) c += h[b];
                }
            }
            c = nc_wave_prefix_u32(c, lane);
            if (s < S && lane == 31) sh_part_cnt[s] = c;
        }
        __syncthreads();
        if (t == 0) {
            uint32_t run = 0u;
            for (int s = 0; s < S; ++s) {
                off_cand[(size_t)m * (size_t)S + (size_t)s] = run;
                run += sh_part_cnt[s];
            }
            DsaSelSplitRow out_r = rs;
            out_r.mode = mode;
            out_r.b0 = sh_b0;
            out_r.b_min = b_min;
            out_r.want0 = sh_want0;
            out_r.n_cand = run;
            row_st[m] = out_r;
        }
    } else if (t == 0) {
        DsaSelSplitRow out_r = rs;
        out_r.mode = mode;
        out_r.b0 = sh_b0;
        out_r.b_min = sh_b_min;
        out_r.want0 = sh_want0;
        out_r.n_cand = 0u;
        row_st[m] = out_r;
    }
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_sel_split_p2_red12(
    const uint32_t* __restrict__ part_hist,
    uint32_t* __restrict__ off_cand, DsaSelSplitRow* __restrict__ row_st,
    int topk, int S) {
    if constexpr (CH::on) r2d_chain_wait();
    dsa_sel_split_p2_body(part_hist, off_cand, row_st, topk, S);
    if constexpr (CH::on) r2d_chain_done();
}

/* Kernel 3: Grid (S, M), Block 256, ~36 B LDS. Second & final scan of scores.
 * Splits with zero matching candidates return immediately without touching scores. */
__device__ __forceinline__ void dsa_sel_split_p3_body(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const uint32_t* __restrict__ off_cand, const DsaSelSplitRow* __restrict__ row_st,
    uint64_t* __restrict__ cand,
    int nb, int bs, int S, int cand_stride,
    long s_ld, long bt_rs, long bt_cs) {
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t wsum2[2][kSelWaves];
    __shared__ uint32_t sh_out;

    const int s    = (int)blockIdx.x;
    const int m    = (int)blockIdx.y;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    const DsaSelSplitRow rs = row_st[m];
    if (rs.mode != kSelModeAll && rs.mode != kSelModeFast) return;

    const uint32_t my_off = off_cand[(size_t)m * (size_t)S + (size_t)s];
    const uint32_t my_end = (s + 1 < S)
        ? off_cand[(size_t)m * (size_t)S + (size_t)(s + 1)]
        : rs.n_cand;
    if (my_off >= my_end) return;

    const int n_blks = (rs.rem_end + bs - 1) / bs;
    const int blk_lo = s * rs.blk_per_split;
    const int blk_hi = min(blk_lo + rs.blk_per_split, n_blks);
    const int tok_lo = blk_lo * bs;
    const int tok_hi = min(blk_hi * bs, rs.rem_end);
    if (tok_lo >= tok_hi) return;

    const bool all_valid = (rs.mode == kSelModeAll);
    const int  b_min     = rs.b_min;
    const float*   sc    = scores + (size_t)m * (size_t)s_ld;
    const int32_t* tb    = bt + (size_t)rs.seq * (size_t)bt_rs;
    uint64_t* cand_row   = cand + (size_t)m * (size_t)cand_stride;
    const bool vec4_ok   = (bs == 16 && bt_cs == 1 && (((uintptr_t)sc & 15u) == 0u) &&
                            ((tok_lo & 3) == 0));

    if (vec4_ok) {
        uint32_t cur_base = my_off;
        int buf = 0;
        for (int c0 = tok_lo; c0 < tok_hi && cur_base < my_end; c0 += 1024) {
            const int tok0 = c0 + t * 4;
            int32_t pg = -1;
            if (tok0 < tok_hi) pg = tb[(long)(tok0 >> 4)];
            uint32_t kk[4] = {0u, 0u, 0u, 0u};
            bool keep[4] = {false, false, false, false};
            if (pg >= 0) {
                if (tok0 + 4 <= tok_hi) {
                    const float4 v = *(const float4*)(sc + (size_t)tok0);
                    kk[0] = dsa_keyof(v.x, 0);
                    kk[1] = dsa_keyof(v.y, 0);
                    kk[2] = dsa_keyof(v.z, 0);
                    kk[3] = dsa_keyof(v.w, 0);
                } else {
                    for (int j = 0; j < 4; ++j)
                        if (tok0 + j < tok_hi) kk[j] = dsa_keyof(sc[(size_t)(tok0 + j)], 0);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    keep[j] = (tok0 + j < tok_hi) && (kk[j] != 0u) &&
                              (all_valid || ((kk[j] >> 20) >= (uint32_t)b_min));
            }
            const uint32_t cnt4 = (uint32_t)keep[0] + (uint32_t)keep[1]
                                + (uint32_t)keep[2] + (uint32_t)keep[3];
            const uint32_t inc = nc_wave_prefix_u32(cnt4, lane);
            if (lane == 31) wsum2[buf][wave] = inc;
            __syncthreads();
            uint32_t before_w = 0u, tot_c = 0u;
#pragma unroll
            for (int w = 0; w < kSelWaves; ++w) {
                const uint32_t wc = wsum2[buf][w];
                if (w < wave) before_w += wc;
                tot_c += wc;
            }
            uint32_t dst = cur_base + before_w + (inc - cnt4);
            const int32_t base_sl = pg * 16 + (tok0 & 15);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (keep[j]) {
                    if (dst < my_end)
                        cand_row[dst] = ((uint64_t)(uint32_t)(base_sl + j) << 32) | (uint64_t)kk[j];
                    ++dst;
                }
            }
            cur_base += tot_c;
            buf ^= 1;
        }
        return;
    }

    if (t == 0) sh_out = my_off;
    __syncthreads();

    for (int b0 = tok_lo; b0 < tok_hi; b0 += kSelThreads) {
        const uint32_t cur_base = sh_out;
        if (cur_base >= my_end) break;

        const int b = b0 + t;
        int32_t sl = -1;
        uint32_t k = 0u;
        if (b < tok_hi) {
            const int32_t pg = (bs == 16 && bt_cs == 1)
                ? tb[(long)(b >> 4)]
                : tb[(long)(b / bs) * bt_cs];
            if (pg >= 0) {
                sl = (bs == 16) ? (int32_t)(pg * 16 + (b & 15))
                                : (int32_t)(pg * bs + (b % bs));
                k = dsa_keyof(sc[(size_t)b], sl);
            }
        }
        const bool keep = (b < tok_hi) && (k != 0u) && (all_valid || ((k >> 20) >= (uint32_t)b_min));
        const unsigned long long mv = __ballot(keep);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0u, tot_v = 0u;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        if (keep) {
            const uint32_t dst_idx = cur_base + before_v + rv;
            if (dst_idx < my_end)
                cand_row[dst_idx] = ((uint64_t)(uint32_t)sl << 32) | (uint64_t)k;
        }
        __syncthreads();
        if (t == 0) sh_out = cur_base + tot_v;
        __syncthreads();
    }
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_sel_split_p3_collect(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const uint32_t* __restrict__ off_cand, const DsaSelSplitRow* __restrict__ row_st,
    uint64_t* __restrict__ cand,
    int nb, int bs, int S, int cand_stride,
    long s_ld, long bt_rs, long bt_cs) {
    if constexpr (CH::on) r2d_chain_wait();
    dsa_sel_split_p3_body(scores, bt, off_cand, row_st, cand,
                          nb, bs, S, cand_stride, s_ld, bt_rs, bt_cs);
    if constexpr (CH::on) r2d_chain_done();
}

/* Kernel 4: Grid (M,), Block 256, ~2.1 KB LDS. Resolves remaining 20 bits of T inside cand,
 * emits top-k in strict ascending token order, appends local window, pads -1, writes length. */
__device__ __forceinline__ void dsa_sel_split_p4_body(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    const uint64_t* __restrict__ cand, const DsaSelSplitRow* __restrict__ row_st,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols, int cand_stride,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s) {
    __shared__ uint32_t sh_suf[kSelSplitBins];
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t wsum2[2][kSelWaves];
    __shared__ uint32_t sh_T, sh_need, sh_out;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    const DsaSelSplitRow rs = row_st[m];
    int32_t* ou = slots + (size_t)m * (size_t)o_ld;

    if (rs.mode == kSelModeEmpty) {
        for (int i = t; i < topk + win; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = 0;
        return;
    }

    if (rs.mode == kSelModeFallback) {
        const float*   sc = scores + (size_t)m * (size_t)s_ld;
        const int32_t* tb = bt + (size_t)rs.seq * (size_t)bt_rs;
        const bool vec4_ok = (bs == 16 && bt_cs == 1 && (((uintptr_t)sc & 15u) == 0u));
        if (!vec4_ok) {
            dsa_token_select_body(scores, bt, pos, cu, slots, length,
                                  nb, bs, topk, win, nseq, s_cols,
                                  s_ld, bt_rs, bt_cs, o_ld, pos_s, cu_s, len_s, 0, nullptr);
            return;
        }
        const int rem_end = rs.rem_end;
        const int g4_hi = (rem_end + 3) >> 2;
        const uint32_t b0_u = (uint32_t)rs.b0;
        const uint32_t want0 = rs.want0;
        for (int i = t; i < kSelSplitBins; i += kSelThreads) sh_suf[i] = 0u;
        __syncthreads();
        for (int g4 = t; g4 < g4_hi; g4 += kSelThreads) {
            const int tok0 = g4 << 2;
            const int32_t pg = tb[(long)(tok0 >> 4)];
            if (pg < 0) continue;
            if (tok0 + 4 <= rem_end) {
                const float4 v = *(const float4*)(sc + (size_t)tok0);
                const uint32_t k0 = dsa_keyof(v.x, 0);
                const uint32_t k1 = dsa_keyof(v.y, 0);
                const uint32_t k2 = dsa_keyof(v.z, 0);
                const uint32_t k3 = dsa_keyof(v.w, 0);
                if (k0 != 0u && (k0 >> 20) == b0_u) atomicAdd(&sh_suf[(k0 >> 8) & 0xFFFu], 1u);
                if (k1 != 0u && (k1 >> 20) == b0_u) atomicAdd(&sh_suf[(k1 >> 8) & 0xFFFu], 1u);
                if (k2 != 0u && (k2 >> 20) == b0_u) atomicAdd(&sh_suf[(k2 >> 8) & 0xFFFu], 1u);
                if (k3 != 0u && (k3 >> 20) == b0_u) atomicAdd(&sh_suf[(k3 >> 8) & 0xFFFu], 1u);
            } else {
                for (int tok = tok0; tok < rem_end; ++tok) {
                    const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                    if (k != 0u && (k >> 20) == b0_u) atomicAdd(&sh_suf[(k >> 8) & 0xFFFu], 1u);
                }
            }
        }
        __syncthreads();
        {
            const int base = t * 16;
            const uint4 v0 = *(const uint4*)(sh_suf + base + 0);
            const uint4 v1 = *(const uint4*)(sh_suf + base + 4);
            const uint4 v2 = *(const uint4*)(sh_suf + base + 8);
            const uint4 v3 = *(const uint4*)(sh_suf + base + 12);
            const uint32_t lsum =
                (v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w) +
                (v2.x + v2.y) + (v2.z + v2.w) + (v3.x + v3.y) + (v3.z + v3.w);
            const uint32_t w_suf = nc_wave_suffix_u32(lsum, lane);
            if (lane == 0) hist[wave] = w_suf;
            __syncthreads();
            uint32_t carry = w_suf - lsum;
            for (int w = wave + 1; w < kSelWaves; ++w) carry += hist[w];
            uint4 o3, o2, o1, o0;
            carry += v3.w; o3.w = carry; carry += v3.z; o3.z = carry;
            carry += v3.y; o3.y = carry; carry += v3.x; o3.x = carry;
            carry += v2.w; o2.w = carry; carry += v2.z; o2.z = carry;
            carry += v2.y; o2.y = carry; carry += v2.x; o2.x = carry;
            carry += v1.w; o1.w = carry; carry += v1.z; o1.z = carry;
            carry += v1.y; o1.y = carry; carry += v1.x; o1.x = carry;
            carry += v0.w; o0.w = carry; carry += v0.z; o0.z = carry;
            carry += v0.y; o0.y = carry; carry += v0.x; o0.x = carry;
            *(uint4*)(sh_suf + base + 0)  = o0;
            *(uint4*)(sh_suf + base + 4)  = o1;
            *(uint4*)(sh_suf + base + 8)  = o2;
            *(uint4*)(sh_suf + base + 12) = o3;
            __syncthreads();
        }
        if (t == 0) { sh_T = b0_u << 20; sh_need = want0; }
        __syncthreads();
        for (int b = t; b < kSelSplitBins; b += kSelThreads) {
            const uint32_t s_cur = sh_suf[b];
            const uint32_t s_nxt = (b + 1 < kSelSplitBins) ? sh_suf[b + 1] : 0u;
            if (s_cur >= want0 && s_nxt < want0) {
                sh_T    = (b0_u << 20) | ((uint32_t)b << 8);
                sh_need = want0 - s_nxt;
            }
        }
        __syncthreads();
        const uint32_t b24_fixed = sh_T;
        const uint32_t want24    = sh_need;
        const uint32_t b24_hi    = b24_fixed >> 8;
        for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
        __syncthreads();
        for (int g4 = t; g4 < g4_hi; g4 += kSelThreads) {
            const int tok0 = g4 << 2;
            const int32_t pg = tb[(long)(tok0 >> 4)];
            if (pg < 0) continue;
            if (tok0 + 4 <= rem_end) {
                const float4 v = *(const float4*)(sc + (size_t)tok0);
                const uint32_t k0 = dsa_keyof(v.x, 0);
                const uint32_t k1 = dsa_keyof(v.y, 0);
                const uint32_t k2 = dsa_keyof(v.z, 0);
                const uint32_t k3 = dsa_keyof(v.w, 0);
                if (k0 != 0u && (k0 >> 8) == b24_hi) atomicAdd(&hist[k0 & 255u], 1u);
                if (k1 != 0u && (k1 >> 8) == b24_hi) atomicAdd(&hist[k1 & 255u], 1u);
                if (k2 != 0u && (k2 >> 8) == b24_hi) atomicAdd(&hist[k2 & 255u], 1u);
                if (k3 != 0u && (k3 >> 8) == b24_hi) atomicAdd(&hist[k3 & 255u], 1u);
            } else {
                for (int tok = tok0; tok < rem_end; ++tok) {
                    const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                    if (k != 0u && (k >> 8) == b24_hi) atomicAdd(&hist[k & 255u], 1u);
                }
            }
        }
        __syncthreads();
        sel_bin_suffix(hist, suf, wsum);
        if (t == 0) { sh_T = b24_fixed; sh_need = want24 - suf[0]; }
        __syncthreads();
        {
            const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
            if (suf[t] >= want24 && after < want24) {
                sh_T    = b24_fixed | (uint32_t)t;
                sh_need = want24 - after;
            }
        }
        __syncthreads();
        const uint32_t T = sh_T, need = sh_need;
        uint32_t cur_h = 0u, cur_e = 0u;
        int buf = 0;
        for (int c0 = 0; c0 < rem_end; c0 += 1024) {
            const int tok0 = c0 + t * 4;
            int32_t pg = -1;
            if (tok0 < rem_end) pg = tb[(long)(tok0 >> 4)];
            uint32_t kk[4] = {0u, 0u, 0u, 0u};
            bool hi[4] = {false, false, false, false};
            bool eq[4] = {false, false, false, false};
            if (pg >= 0) {
                if (tok0 + 4 <= rem_end) {
                    const float4 v = *(const float4*)(sc + (size_t)tok0);
                    kk[0] = dsa_keyof(v.x, 0);
                    kk[1] = dsa_keyof(v.y, 0);
                    kk[2] = dsa_keyof(v.z, 0);
                    kk[3] = dsa_keyof(v.w, 0);
                } else {
                    for (int j = 0; j < 4; ++j)
                        if (tok0 + j < rem_end) kk[j] = dsa_keyof(sc[(size_t)(tok0 + j)], 0);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (tok0 + j < rem_end && kk[j] != 0u) {
                        hi[j] = (kk[j] > T);
                        eq[j] = (kk[j] == T);
                    }
                }
            }
            const uint32_t ch = (uint32_t)hi[0] + (uint32_t)hi[1] + (uint32_t)hi[2] + (uint32_t)hi[3];
            const uint32_t ce = (uint32_t)eq[0] + (uint32_t)eq[1] + (uint32_t)eq[2] + (uint32_t)eq[3];
            const uint32_t inch = nc_wave_prefix_u32(ch, lane);
            const uint32_t ince = nc_wave_prefix_u32(ce, lane);
            if (lane == 31) wsum2[buf][wave] = (inch << 16) | ince;
            __syncthreads();
            uint32_t before_h = 0u, tot_h = 0u, before_e = 0u, tot_e = 0u;
#pragma unroll
            for (int w = 0; w < kSelWaves; ++w) {
                const uint32_t pk = wsum2[buf][w];
                const uint32_t wh = pk >> 16;
                const uint32_t we = pk & 0xFFFFu;
                if (w < wave) { before_h += wh; before_e += we; }
                tot_h += wh;
                tot_e += we;
            }
            uint32_t dh = cur_h + before_h + (inch - ch);
            uint32_t de = cur_e + before_e + (ince - ce);
            const int32_t base_sl = pg * 16 + (tok0 & 15);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (hi[j]) {
                    if (dh < (uint32_t)topk) ou[dh] = base_sl + j;
                    ++dh;
                }
                if (eq[j]) {
                    if (de < need) ou[(uint32_t)topk - need + de] = base_sl + j;
                    ++de;
                }
            }
            cur_h += tot_h;
            cur_e += tot_e;
            buf ^= 1;
        }
        if (t == 0) sh_out = (uint32_t)topk;
        __syncthreads();
    }

    const uint64_t* cand_row = cand + (size_t)m * (size_t)cand_stride;
    const int n_cand = (int)rs.n_cand;

    if (rs.mode == kSelModeAll) {
        for (int i = t; i < n_cand; i += kSelThreads) ou[i] = (int32_t)(cand_row[i] >> 32);
        if (t == 0) sh_out = (uint32_t)n_cand;
        __syncthreads();
    } else if (rs.mode == kSelModeFast) {
        /* ModeFast: refine remaining 20 bits of T starting from b0 << 20 and want0. */
        uint32_t fixed = (uint32_t)rs.b0 << 20;
        uint32_t want  = rs.want0;
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = (pass == 0) ? 16 : ((pass == 1) ? 8 : 0);
            const uint32_t mask = (pass == 0) ? 0xFFF00000u : (0xFFFFFFFFu << (shift + 8));
            const uint32_t bin_mask = (pass == 0) ? 15u : 255u;
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
            __syncthreads();
            for (int b = t; b < n_cand; b += kSelThreads) {
                const uint32_t k = (uint32_t)cand_row[b];
                if ((k & mask) == (fixed & mask))
                    atomicAdd(&hist[(k >> shift) & bin_mask], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            fixed = sh_T;
            want  = sh_need;
        }
        const uint32_t T    = fixed;
        const uint32_t need = want;

        uint32_t cur_h = 0u, cur_e = 0u;
        int buf = 0;
        for (int b0 = 0; b0 < n_cand; b0 += kSelThreads) {
            const int b = b0 + t;
            uint32_t k = 0u;
            int32_t sl = -1;
            if (b < n_cand) {
                const uint64_t cv = cand_row[b];
                k  = (uint32_t)cv;
                sl = (int32_t)(cv >> 32);
            }
            const bool hi = (b < n_cand) && (k > T);
            const bool eq = (b < n_cand) && (k == T);

            const unsigned long long mh = __ballot(hi), me = __ballot(eq);
            const uint32_t rh = (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
            const uint32_t re = (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
            if (lane == 0)
                wsum2[buf][wave] = ((uint32_t)__popcll(mh) << 16) | (uint32_t)__popcll(me);
            __syncthreads();
            uint32_t before_h = 0u, tot_h = 0u, before_e = 0u, tot_e = 0u;
#pragma unroll
            for (int w = 0; w < kSelWaves; ++w) {
                const uint32_t pk = wsum2[buf][w];
                const uint32_t wh = pk >> 16;
                const uint32_t we = pk & 0xFFFFu;
                if (w < wave) { before_h += wh; before_e += we; }
                tot_h += wh;
                tot_e += we;
            }
            if (hi) {
                const uint32_t sl_idx = cur_h + before_h + rh;
                if (sl_idx < (uint32_t)topk) ou[sl_idx] = sl;
            }
            if (eq) {
                const uint32_t rnk = cur_e + before_e + re;
                if (rnk < need) ou[(uint32_t)topk - need + rnk] = sl;
            }
            cur_h += tot_h;
            cur_e += tot_e;
            buf ^= 1;
        }
        if (t == 0) sh_out = (uint32_t)topk;
        __syncthreads();
    }

    const int32_t* tb = bt + (size_t)rs.seq * (size_t)bt_rs;
    for (int b0 = rs.win_lo; b0 < rs.win_hi; b0 += kSelThreads) {
        const int b = b0 + t;
        int32_t sl = -1;
        if (b < rs.win_hi) {
            const int32_t pg = tb[(long)(b / bs) * bt_cs];
            sl = (pg >= 0) ? (int32_t)(pg * bs + (b % bs)) : -1;
        }
        const bool valid = (b < rs.win_hi) && (sl >= 0);
        const unsigned long long mv = __ballot(valid);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0u, tot_v = 0u;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        const uint32_t base_v = sh_out + before_v;
        if (valid) ou[base_v + rv] = sl;
        __syncthreads();
        if (t == 0) sh_out += tot_v;
        __syncthreads();
    }

    const uint32_t total_out = sh_out;
    for (int i = t + (int)total_out; i < topk + win; i += kSelThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_sel_split_p4_finalize(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    const uint64_t* __restrict__ cand, const DsaSelSplitRow* __restrict__ row_st,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols, int cand_stride,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s) {
    if constexpr (CH::on) r2d_chain_wait();
    dsa_sel_split_p4_body(scores, bt, pos, cu, cand, row_st, slots, length,
                          nb, bs, topk, win, nseq, s_cols, cand_stride,
                          s_ld, bt_rs, bt_cs, o_ld, pos_s, cu_s, len_s);
    if constexpr (CH::on) r2d_chain_done();
}

/* ========================================================================== dsa_token_select prefill12
 * Zero-scratch, 1-WG-per-row 12-bit + float4 coalesced prefill selection (max_rem > 8192, topk <= 3584).
 * Strictly <= 32 KB LDS (30,816 B -> 2 WGs/CU on gfx1030).
 * 4-tier exact resolution:
 *   Tier 1 (total_valid <= topk): 2 coalesced scans (hist + direct emit).
 *   Tier 2 (n_cand <= 3584):      2 coalesced scans (hist + compact key/slot in LDS + in-LDS refine/emit).
 *   Tier 3 (cnt0 <= 7168):        3 coalesced scans (hist + compact boundary keys + emit).
 *   Tier 4 (cnt0 > 7168):         remaining 3 radix passes over [0, rem_end) + emit.
 */
constexpr int kSelPfCandCap = 3584; /* 3584 * 8 B = 28,672 B */
constexpr int kSelPfKeyCap  = 7168; /* 7168 * 4 B = 28,672 B */

__device__ __forceinline__ void dsa_token_select_prefill12_body(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s) {
    __shared__ union {
        uint32_t suf[kSelSplitBins];
        struct {
            uint32_t key[kSelPfCandCap];
            int32_t  slot[kSelPfCandCap];
        } cand;
        uint32_t key_only[kSelPfKeyCap];
    } u_lds;
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t wsum2[2][kSelWaves];
    __shared__ uint32_t sh_T, sh_need, sh_out, sh_tot, sh_ncand, sh_cnt0, sh_want0;
    __shared__ int      sh_seq, sh_b0, sh_tier;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    if (t == 0) sh_seq = -1;
    __syncthreads();
    for (int i = t; i < nseq; i += kSelThreads)
        if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) sh_seq = i;
    __syncthreads();

    const int seq = sh_seq;
    const int p   = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    int32_t* ou   = slots + (size_t)m * (size_t)o_ld;

    if (seq < 0 || p < 0) {
        for (int i = t; i < topk + win; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = 0;
        return;
    }

    const int max_tok = nb * bs;
    const int win_lo  = max(0, p - win + 1);
    const int win_hi  = min(p + 1, max_tok);
    const int sc_lim  = min(s_cols, max_tok);
    const int rem_end = min(win_lo, sc_lim);

    const float*   sc = scores + (size_t)m * (size_t)s_ld;
    const int32_t* tb = bt + (size_t)seq * (size_t)bt_rs;
    const bool vec4_ok = (bs == 16 && bt_cs == 1 && (((uintptr_t)sc & 15u) == 0u));

    auto slot_at = [&](int tok) -> int32_t {
        const int32_t pg = (bs == 16 && bt_cs == 1)
            ? tb[(long)(tok >> 4)]
            : tb[(long)(tok / bs) * bt_cs];
        return (pg >= 0)
            ? ((bs == 16) ? (int32_t)(pg * 16 + (tok & 15))
                          : (int32_t)(pg * bs + (tok % bs)))
            : -1;
    };

    /* Pass 1: 12-bit coarse histogram over [0, rem_end). */
    for (int i = t; i < kSelSplitBins; i += kSelThreads) u_lds.suf[i] = 0u;
    __syncthreads();

    if (vec4_ok) {
        const int g4_hi = (rem_end + 3) >> 2;
        for (int g4 = t; g4 < g4_hi; g4 += kSelThreads) {
            const int tok0 = g4 << 2;
            const int32_t pg = tb[(long)(tok0 >> 4)];
            if (pg < 0) continue;
            if (tok0 + 4 <= rem_end) {
                const float4 v = *(const float4*)(sc + (size_t)tok0);
                const uint32_t k0 = dsa_keyof(v.x, 0);
                const uint32_t k1 = dsa_keyof(v.y, 0);
                const uint32_t k2 = dsa_keyof(v.z, 0);
                const uint32_t k3 = dsa_keyof(v.w, 0);
                if (k0 != 0u) atomicAdd(&u_lds.suf[k0 >> 20], 1u);
                if (k1 != 0u) atomicAdd(&u_lds.suf[k1 >> 20], 1u);
                if (k2 != 0u) atomicAdd(&u_lds.suf[k2 >> 20], 1u);
                if (k3 != 0u) atomicAdd(&u_lds.suf[k3 >> 20], 1u);
            } else {
                for (int tok = tok0; tok < rem_end; ++tok) {
                    const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                    if (k != 0u) atomicAdd(&u_lds.suf[k >> 20], 1u);
                }
            }
        }
    } else {
        for (int tok = t; tok < rem_end; tok += kSelThreads) {
            const int32_t sl = slot_at(tok);
            if (sl < 0) continue;
            const uint32_t k = dsa_keyof(sc[(size_t)tok], sl);
            if (k != 0u) atomicAdd(&u_lds.suf[k >> 20], 1u);
        }
    }
    __syncthreads();

    /* Helper: in-place 4096-bin suffix sum in u_lds.suf, using hist[0..7] for wave totals. */
    auto suf4096 = [&]() {
        const int base = t * 16;
        const uint4 v0 = *(const uint4*)(u_lds.suf + base + 0);
        const uint4 v1 = *(const uint4*)(u_lds.suf + base + 4);
        const uint4 v2 = *(const uint4*)(u_lds.suf + base + 8);
        const uint4 v3 = *(const uint4*)(u_lds.suf + base + 12);
        const uint32_t lsum =
            (v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w) +
            (v2.x + v2.y) + (v2.z + v2.w) + (v3.x + v3.y) + (v3.z + v3.w);
        const uint32_t w_suf = nc_wave_suffix_u32(lsum, lane);
        if (lane == 0) hist[wave] = w_suf;
        __syncthreads();

        uint32_t carry = w_suf - lsum;
        for (int w = wave + 1; w < kSelWaves; ++w) carry += hist[w];
        uint4 o3, o2, o1, o0;
        carry += v3.w; o3.w = carry; carry += v3.z; o3.z = carry;
        carry += v3.y; o3.y = carry; carry += v3.x; o3.x = carry;
        carry += v2.w; o2.w = carry; carry += v2.z; o2.z = carry;
        carry += v2.y; o2.y = carry; carry += v2.x; o2.x = carry;
        carry += v1.w; o1.w = carry; carry += v1.z; o1.z = carry;
        carry += v1.y; o1.y = carry; carry += v1.x; o1.x = carry;
        carry += v0.w; o0.w = carry; carry += v0.z; o0.z = carry;
        carry += v0.y; o0.y = carry; carry += v0.x; o0.x = carry;
        *(uint4*)(u_lds.suf + base + 0)  = o0;
        *(uint4*)(u_lds.suf + base + 4)  = o1;
        *(uint4*)(u_lds.suf + base + 8)  = o2;
        *(uint4*)(u_lds.suf + base + 12) = o3;
        __syncthreads();
    };

    /* In-place 4096-bin suffix sum (16 contiguous bins/thread), using hist[0..7] for wave totals. */
    suf4096();

    if (t == 0) {
        const uint32_t tot = u_lds.suf[0];
        sh_tot = tot;
        sh_b0 = 0;
        sh_ncand = tot;
        sh_cnt0 = 0u;
        sh_want0 = 0u;
        sh_tier = (rem_end <= topk || tot <= (uint32_t)topk) ? 1 : 4;
    }
    __syncthreads();

    if (sh_tier != 1) {
        const uint32_t want = (uint32_t)topk;
        for (int b = t; b < kSelSplitBins; b += kSelThreads) {
            const uint32_t s_cur = u_lds.suf[b];
            const uint32_t s_nxt = (b + 1 < kSelSplitBins) ? u_lds.suf[b + 1] : 0u;
            if (s_cur >= want && s_nxt < want) {
                const uint32_t cnt0 = s_cur - s_nxt;
                sh_b0    = b;
                sh_ncand = s_cur;
                sh_cnt0  = cnt0;
                sh_want0 = want - s_nxt;
                sh_tier  = (s_cur <= (uint32_t)kSelPfCandCap)
                    ? 2
                    : ((cnt0 <= (uint32_t)kSelPfKeyCap) ? 3 : 4);
            }
        }
    }
    __syncthreads();

    const int tier     = sh_tier;
    const int b0_bin   = sh_b0;
    const uint32_t n_cand = sh_ncand;
    const uint32_t cnt0   = sh_cnt0;
    const uint32_t want0  = sh_want0;
    const uint32_t tot_v  = sh_tot;

    /* Helper: emit hi (k > T) and eq (k == T) directly from scores -> ou[0..topk-1].
     * Slot-identical ascending order with 1 packed barrier per 1024 tokens (double-buffered wsum2). */
    auto emit_from_scores = [&](uint32_t T, uint32_t need) {
        uint32_t cur_h = 0u, cur_e = 0u;
        int buf = 0;
        if (vec4_ok) {
            for (int c0 = 0; c0 < rem_end; c0 += 1024) {
                const int tok0 = c0 + t * 4;
                int32_t pg = -1;
                if (tok0 < rem_end) pg = tb[(long)(tok0 >> 4)];
                uint32_t kk[4] = {0u, 0u, 0u, 0u};
                bool hi[4] = {false, false, false, false};
                bool eq[4] = {false, false, false, false};
                if (pg >= 0) {
                    if (tok0 + 4 <= rem_end) {
                        const float4 v = *(const float4*)(sc + (size_t)tok0);
                        kk[0] = dsa_keyof(v.x, 0);
                        kk[1] = dsa_keyof(v.y, 0);
                        kk[2] = dsa_keyof(v.z, 0);
                        kk[3] = dsa_keyof(v.w, 0);
                    } else {
                        for (int j = 0; j < 4; ++j)
                            if (tok0 + j < rem_end) kk[j] = dsa_keyof(sc[(size_t)(tok0 + j)], 0);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (tok0 + j < rem_end && kk[j] != 0u) {
                            hi[j] = (kk[j] > T);
                            eq[j] = (kk[j] == T);
                        }
                    }
                }
                const uint32_t ch = (uint32_t)hi[0] + (uint32_t)hi[1] + (uint32_t)hi[2] + (uint32_t)hi[3];
                const uint32_t ce = (uint32_t)eq[0] + (uint32_t)eq[1] + (uint32_t)eq[2] + (uint32_t)eq[3];
                const uint32_t inch = nc_wave_prefix_u32(ch, lane);
                const uint32_t ince = nc_wave_prefix_u32(ce, lane);
                if (lane == 31) wsum2[buf][wave] = (inch << 16) | ince;
                __syncthreads();
                uint32_t before_h = 0u, tot_h = 0u, before_e = 0u, tot_e = 0u;
#pragma unroll
                for (int w = 0; w < kSelWaves; ++w) {
                    const uint32_t pk = wsum2[buf][w];
                    const uint32_t wh = pk >> 16;
                    const uint32_t we = pk & 0xFFFFu;
                    if (w < wave) { before_h += wh; before_e += we; }
                    tot_h += wh;
                    tot_e += we;
                }
                uint32_t dh = cur_h + before_h + (inch - ch);
                uint32_t de = cur_e + before_e + (ince - ce);
                const int32_t base_sl = pg * 16 + (tok0 & 15);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (hi[j]) {
                        if (dh < (uint32_t)topk) ou[dh] = base_sl + j;
                        ++dh;
                    }
                    if (eq[j]) {
                        if (de < need) ou[(uint32_t)topk - need + de] = base_sl + j;
                        ++de;
                    }
                }
                cur_h += tot_h;
                cur_e += tot_e;
                buf ^= 1;
            }
            if (t == 0) sh_out = (uint32_t)topk;
            __syncthreads();
            return;
        }
        if (t == 0) sh_out = 0u;
        __syncthreads();
        uint32_t taken_eq = 0u;
        {
            for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
                const int b = b0 + t;
                int32_t sl = -1;
                uint32_t k = 0u;
                if (b < rem_end) {
                    sl = slot_at(b);
                    k = dsa_keyof(sc[(size_t)b], sl);
                }
                const bool hi = (b < rem_end) && (k != 0u) && (k > T);
                const bool eq = (b < rem_end) && (k != 0u) && (k == T);
                const unsigned long long mh = __ballot(hi), me = __ballot(eq);
                const uint32_t rh = (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
                const uint32_t re = (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
                if (lane == 0) wsum[wave] = (uint32_t)__popcll(mh);
                __syncthreads();
                uint32_t before_h = 0u, tot_h = 0u;
                sel_counts_before(wsum, lane, wave, &before_h, &tot_h);
                const uint32_t base_h = sh_out + before_h;
                __syncthreads();
                if (lane == 0) wsum[wave] = (uint32_t)__popcll(me);
                __syncthreads();
                uint32_t before_e = 0u, tot_e = 0u;
                sel_counts_before(wsum, lane, wave, &before_e, &tot_e);
                const uint32_t base_e = taken_eq + before_e;
                if (hi) {
                    const uint32_t sl_idx = base_h + rh;
                    if (sl_idx < (uint32_t)topk) ou[sl_idx] = sl;
                }
                if (eq) {
                    const uint32_t rnk = base_e + re;
                    if (rnk < need) ou[(uint32_t)topk - need + rnk] = sl;
                }
                __syncthreads();
                if (t == 0) sh_out += tot_h;
                taken_eq += tot_e;
                __syncthreads();
            }
        }
        if (t == 0) sh_out = (uint32_t)topk;
        __syncthreads();
    };

    if (tier == 1) {
        /* Tier 1: every valid remote token fits in topk -> 1-barrier ordered coalesced emit. */
        if (t == 0) sh_out = 0u;
        __syncthreads();
        if (tot_v > 0u) {
            if (vec4_ok) {
                uint32_t cur_base = 0u;
                int buf = 0;
                for (int c0 = 0; c0 < rem_end && cur_base < tot_v; c0 += 1024) {
                    const int tok0 = c0 + t * 4;
                    int32_t pg = -1;
                    if (tok0 < rem_end) pg = tb[(long)(tok0 >> 4)];
                    bool keep[4] = {false, false, false, false};
                    if (pg >= 0) {
                        if (tok0 + 4 <= rem_end) {
                            const float4 v = *(const float4*)(sc + (size_t)tok0);
                            keep[0] = (dsa_keyof(v.x, 0) != 0u);
                            keep[1] = (dsa_keyof(v.y, 0) != 0u);
                            keep[2] = (dsa_keyof(v.z, 0) != 0u);
                            keep[3] = (dsa_keyof(v.w, 0) != 0u);
                        } else {
                            for (int j = 0; j < 4; ++j)
                                if (tok0 + j < rem_end)
                                    keep[j] = (dsa_keyof(sc[(size_t)(tok0 + j)], 0) != 0u);
                        }
                    }
                    const uint32_t cnt4 = (uint32_t)keep[0] + (uint32_t)keep[1]
                                        + (uint32_t)keep[2] + (uint32_t)keep[3];
                    const uint32_t inc = nc_wave_prefix_u32(cnt4, lane);
                    if (lane == 31) wsum2[buf][wave] = inc;
                    __syncthreads();
                    uint32_t before_w = 0u, tot_c = 0u;
#pragma unroll
                    for (int w = 0; w < kSelWaves; ++w) {
                        const uint32_t wc = wsum2[buf][w];
                        if (w < wave) before_w += wc;
                        tot_c += wc;
                    }
                    uint32_t dst = cur_base + before_w + (inc - cnt4);
                    const int32_t base_sl = pg * 16 + (tok0 & 15);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (keep[j]) {
                            if (dst < (uint32_t)topk) ou[dst] = base_sl + j;
                            ++dst;
                        }
                    }
                    cur_base += tot_c;
                    buf ^= 1;
                }
                if (t == 0) sh_out = cur_base;
                __syncthreads();
            } else {
                for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
                    const uint32_t cur_base = sh_out;
                    if (cur_base >= tot_v) break;
                    const int b = b0 + t;
                    int32_t sl = -1;
                    uint32_t k = 0u;
                    if (b < rem_end) {
                        sl = slot_at(b);
                        k = dsa_keyof(sc[(size_t)b], sl);
                    }
                    const bool keep = (b < rem_end) && (k != 0u);
                    const unsigned long long mv = __ballot(keep);
                    const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
                    if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
                    __syncthreads();
                    uint32_t before_w = 0u, tot_c = 0u;
                    sel_counts_before(wsum, lane, wave, &before_w, &tot_c);
                    if (keep && cur_base + before_w + rv < (uint32_t)topk)
                        ou[cur_base + before_w + rv] = sl;
                    __syncthreads();
                    if (t == 0) sh_out = cur_base + tot_c;
                    __syncthreads();
                }
            }
        }
    } else if (tier == 2) {
        /* Tier 2 (2-scan hot path): 1-barrier ordered compact (k >> 20) >= b0_bin into u_lds.cand. */
        if (vec4_ok) {
            uint32_t cur_base = 0u;
            int buf = 0;
            for (int c0 = 0; c0 < rem_end && cur_base < n_cand; c0 += 1024) {
                const int tok0 = c0 + t * 4;
                int32_t pg = -1;
                if (tok0 < rem_end) pg = tb[(long)(tok0 >> 4)];
                uint32_t kk[4] = {0u, 0u, 0u, 0u};
                bool keep[4] = {false, false, false, false};
                if (pg >= 0) {
                    if (tok0 + 4 <= rem_end) {
                        const float4 v = *(const float4*)(sc + (size_t)tok0);
                        kk[0] = dsa_keyof(v.x, 0);
                        kk[1] = dsa_keyof(v.y, 0);
                        kk[2] = dsa_keyof(v.z, 0);
                        kk[3] = dsa_keyof(v.w, 0);
                    } else {
                        for (int j = 0; j < 4; ++j)
                            if (tok0 + j < rem_end) kk[j] = dsa_keyof(sc[(size_t)(tok0 + j)], 0);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        keep[j] = (tok0 + j < rem_end) && (kk[j] != 0u) && ((kk[j] >> 20) >= (uint32_t)b0_bin);
                }
                const uint32_t cnt4 = (uint32_t)keep[0] + (uint32_t)keep[1]
                                    + (uint32_t)keep[2] + (uint32_t)keep[3];
                const uint32_t inc = nc_wave_prefix_u32(cnt4, lane);
                if (lane == 31) wsum2[buf][wave] = inc;
                __syncthreads();
                uint32_t before_w = 0u, tot_c = 0u;
#pragma unroll
                for (int w = 0; w < kSelWaves; ++w) {
                    const uint32_t wc = wsum2[buf][w];
                    if (w < wave) before_w += wc;
                    tot_c += wc;
                }
                uint32_t dst = cur_base + before_w + (inc - cnt4);
                const int32_t base_sl = pg * 16 + (tok0 & 15);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (keep[j]) {
                        if (dst < (uint32_t)kSelPfCandCap) {
                            u_lds.cand.key[dst]  = kk[j];
                            u_lds.cand.slot[dst] = base_sl + j;
                        }
                        ++dst;
                    }
                }
                cur_base += tot_c;
                buf ^= 1;
            }
            __syncthreads();
        } else {
            if (t == 0) sh_out = 0u;
            __syncthreads();
            for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
                const uint32_t cur_base = sh_out;
                if (cur_base >= n_cand) break;
                const int b = b0 + t;
                int32_t sl = -1;
                uint32_t k = 0u;
                if (b < rem_end) {
                    sl = slot_at(b);
                    k = dsa_keyof(sc[(size_t)b], sl);
                }
                const bool keep = (b < rem_end) && (k != 0u) && ((k >> 20) >= (uint32_t)b0_bin);
                const unsigned long long mv = __ballot(keep);
                const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
                if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
                __syncthreads();
                uint32_t before_w = 0u, tot_c = 0u;
                sel_counts_before(wsum, lane, wave, &before_w, &tot_c);
                const uint32_t dst = cur_base + before_w + rv;
                if (keep && dst < (uint32_t)kSelPfCandCap) {
                    u_lds.cand.key[dst]  = k;
                    u_lds.cand.slot[dst] = sl;
                }
                __syncthreads();
                if (t == 0) sh_out = cur_base + tot_c;
                __syncthreads();
            }
        }

        /* 3 in-LDS refinement passes over u_lds.cand.key[0..n_cand-1]. */
        const int nc = (int)n_cand;
        uint32_t fixed = (uint32_t)b0_bin << 20;
        uint32_t want  = want0;
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = (pass == 0) ? 16 : ((pass == 1) ? 8 : 0);
            const uint32_t mask = (pass == 0) ? 0xFFF00000u : (0xFFFFFFFFu << (shift + 8));
            const uint32_t bin_mask = (pass == 0) ? 15u : 255u;
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
            __syncthreads();
            for (int b = t; b < nc; b += kSelThreads) {
                const uint32_t k = u_lds.cand.key[b];
                if ((k & mask) == (fixed & mask))
                    atomicAdd(&hist[(k >> shift) & bin_mask], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            fixed = sh_T;
            want  = sh_need;
        }
        const uint32_t T = fixed, need = want;

        /* 1-barrier ordered emit over u_lds.cand using double-buffered packed wsum2. */
        {
            uint32_t cur_h = 0u, cur_e = 0u;
            int buf = 0;
            for (int b0 = 0; b0 < nc; b0 += kSelThreads) {
                const int b = b0 + t;
                const uint32_t k = (b < nc) ? u_lds.cand.key[b] : 0u;
                const bool hi = (b < nc) && (k > T);
                const bool eq = (b < nc) && (k == T);
                const unsigned long long mh = __ballot(hi), me = __ballot(eq);
                const uint32_t rh = (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
                const uint32_t re = (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
                if (lane == 0)
                    wsum2[buf][wave] = ((uint32_t)__popcll(mh) << 16) | (uint32_t)__popcll(me);
                __syncthreads();
                uint32_t before_h = 0u, tot_h = 0u, before_e = 0u, tot_e = 0u;
#pragma unroll
                for (int w = 0; w < kSelWaves; ++w) {
                    const uint32_t pk = wsum2[buf][w];
                    const uint32_t wh = pk >> 16;
                    const uint32_t we = pk & 0xFFFFu;
                    if (w < wave) { before_h += wh; before_e += we; }
                    tot_h += wh;
                    tot_e += we;
                }
                if (hi) {
                    const uint32_t sl_idx = cur_h + before_h + rh;
                    if (sl_idx < (uint32_t)topk) ou[sl_idx] = u_lds.cand.slot[b];
                }
                if (eq) {
                    const uint32_t rnk = cur_e + before_e + re;
                    if (rnk < need) ou[(uint32_t)topk - need + rnk] = u_lds.cand.slot[b];
                }
                cur_h += tot_h;
                cur_e += tot_e;
                buf ^= 1;
            }
            if (t == 0) sh_out = (uint32_t)topk;
            __syncthreads();
        }
    } else if (tier == 3) {
        /* Tier 3 (3-scan): barrier-free collect boundary bin (k >> 20) == b0_bin into u_lds.key_only. */
        if (t == 0) sh_out = 0u;
        __syncthreads();
        if (vec4_ok) {
            const int g4_hi = (rem_end + 3) >> 2;
            for (int g4 = t; g4 < g4_hi; g4 += kSelThreads) {
                const int tok0 = g4 << 2;
                const int32_t pg = tb[(long)(tok0 >> 4)];
                uint32_t kk[4] = {0u, 0u, 0u, 0u};
                bool keep[4] = {false, false, false, false};
                if (pg >= 0) {
                    if (tok0 + 4 <= rem_end) {
                        const float4 v = *(const float4*)(sc + (size_t)tok0);
                        kk[0] = dsa_keyof(v.x, 0);
                        kk[1] = dsa_keyof(v.y, 0);
                        kk[2] = dsa_keyof(v.z, 0);
                        kk[3] = dsa_keyof(v.w, 0);
                    } else {
                        for (int j = 0; j < 4; ++j)
                            if (tok0 + j < rem_end) kk[j] = dsa_keyof(sc[(size_t)(tok0 + j)], 0);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        keep[j] = (tok0 + j < rem_end) && (kk[j] != 0u) && ((kk[j] >> 20) == (uint32_t)b0_bin);
                }
                const uint32_t cnt4 = (uint32_t)keep[0] + (uint32_t)keep[1]
                                    + (uint32_t)keep[2] + (uint32_t)keep[3];
                const uint32_t inc = nc_wave_prefix_u32(cnt4, lane);
                const uint32_t w_tot = __shfl(inc, 31, 32);
                if (w_tot > 0u) {
                    uint32_t w_base = 0u;
                    if (lane == 31) w_base = atomicAdd(&sh_out, w_tot);
                    w_base = __shfl(w_base, 31, 32);
                    uint32_t dst = w_base + (inc - cnt4);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (keep[j]) {
                            if (dst < (uint32_t)kSelPfKeyCap) u_lds.key_only[dst] = kk[j];
                            ++dst;
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
                const uint32_t cur_base = sh_out;
                if (cur_base >= cnt0) break;
                const int b = b0 + t;
                uint32_t k = 0u;
                if (b < rem_end) {
                    const int32_t sl = slot_at(b);
                    k = dsa_keyof(sc[(size_t)b], sl);
                }
                const bool keep = (b < rem_end) && (k != 0u) && ((k >> 20) == (uint32_t)b0_bin);
                const unsigned long long mv = __ballot(keep);
                const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
                if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
                __syncthreads();
                uint32_t before_w = 0u, tot_c = 0u;
                sel_counts_before(wsum, lane, wave, &before_w, &tot_c);
                const uint32_t dst = cur_base + before_w + rv;
                if (keep && dst < (uint32_t)kSelPfKeyCap) u_lds.key_only[dst] = k;
                __syncthreads();
                if (t == 0) sh_out = cur_base + tot_c;
                __syncthreads();
            }
        }

        const int nc = (int)cnt0;
        uint32_t fixed = (uint32_t)b0_bin << 20;
        uint32_t want  = want0;
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = (pass == 0) ? 16 : ((pass == 1) ? 8 : 0);
            const uint32_t mask = (pass == 0) ? 0xFFF00000u : (0xFFFFFFFFu << (shift + 8));
            const uint32_t bin_mask = (pass == 0) ? 15u : 255u;
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
            __syncthreads();
            for (int b = t; b < nc; b += kSelThreads) {
                const uint32_t k = u_lds.key_only[b];
                if ((k & mask) == (fixed & mask))
                    atomicAdd(&hist[(k >> shift) & bin_mask], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            fixed = sh_T;
            want  = sh_need;
        }
        emit_from_scores(fixed, want);
    } else {
        /* Tier 4 (clustered/repetitive scores): coalesced float4 12-bit pass (bits 19..8) +
         * coalesced float4 8-bit pass (bits 7..0), replacing 3 scalar scans. */
        if (vec4_ok) {
            const int g4_hi = (rem_end + 3) >> 2;
            const uint32_t b0_u = (uint32_t)b0_bin;
            for (int i = t; i < kSelSplitBins; i += kSelThreads) u_lds.suf[i] = 0u;
            __syncthreads();
            for (int g4 = t; g4 < g4_hi; g4 += kSelThreads) {
                const int tok0 = g4 << 2;
                const int32_t pg = tb[(long)(tok0 >> 4)];
                if (pg < 0) continue;
                if (tok0 + 4 <= rem_end) {
                    const float4 v = *(const float4*)(sc + (size_t)tok0);
                    const uint32_t k0 = dsa_keyof(v.x, 0);
                    const uint32_t k1 = dsa_keyof(v.y, 0);
                    const uint32_t k2 = dsa_keyof(v.z, 0);
                    const uint32_t k3 = dsa_keyof(v.w, 0);
                    if (k0 != 0u && (k0 >> 20) == b0_u) atomicAdd(&u_lds.suf[(k0 >> 8) & 0xFFFu], 1u);
                    if (k1 != 0u && (k1 >> 20) == b0_u) atomicAdd(&u_lds.suf[(k1 >> 8) & 0xFFFu], 1u);
                    if (k2 != 0u && (k2 >> 20) == b0_u) atomicAdd(&u_lds.suf[(k2 >> 8) & 0xFFFu], 1u);
                    if (k3 != 0u && (k3 >> 20) == b0_u) atomicAdd(&u_lds.suf[(k3 >> 8) & 0xFFFu], 1u);
                } else {
                    for (int tok = tok0; tok < rem_end; ++tok) {
                        const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                        if (k != 0u && (k >> 20) == b0_u) atomicAdd(&u_lds.suf[(k >> 8) & 0xFFFu], 1u);
                    }
                }
            }
            __syncthreads();
            suf4096();
            if (t == 0) { sh_T = b0_u << 20; sh_need = want0; }
            __syncthreads();
            for (int b = t; b < kSelSplitBins; b += kSelThreads) {
                const uint32_t s_cur = u_lds.suf[b];
                const uint32_t s_nxt = (b + 1 < kSelSplitBins) ? u_lds.suf[b + 1] : 0u;
                if (s_cur >= want0 && s_nxt < want0) {
                    sh_T    = (b0_u << 20) | ((uint32_t)b << 8);
                    sh_need = want0 - s_nxt;
                }
            }
            __syncthreads();
            const uint32_t b24_fixed = sh_T;
            const uint32_t want24    = sh_need;
            const uint32_t b24_hi    = b24_fixed >> 8;
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
            __syncthreads();
            for (int g4 = t; g4 < g4_hi; g4 += kSelThreads) {
                const int tok0 = g4 << 2;
                const int32_t pg = tb[(long)(tok0 >> 4)];
                if (pg < 0) continue;
                if (tok0 + 4 <= rem_end) {
                    const float4 v = *(const float4*)(sc + (size_t)tok0);
                    const uint32_t k0 = dsa_keyof(v.x, 0);
                    const uint32_t k1 = dsa_keyof(v.y, 0);
                    const uint32_t k2 = dsa_keyof(v.z, 0);
                    const uint32_t k3 = dsa_keyof(v.w, 0);
                    if (k0 != 0u && (k0 >> 8) == b24_hi) atomicAdd(&hist[k0 & 255u], 1u);
                    if (k1 != 0u && (k1 >> 8) == b24_hi) atomicAdd(&hist[k1 & 255u], 1u);
                    if (k2 != 0u && (k2 >> 8) == b24_hi) atomicAdd(&hist[k2 & 255u], 1u);
                    if (k3 != 0u && (k3 >> 8) == b24_hi) atomicAdd(&hist[k3 & 255u], 1u);
                } else {
                    for (int tok = tok0; tok < rem_end; ++tok) {
                        const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                        if (k != 0u && (k >> 8) == b24_hi) atomicAdd(&hist[k & 255u], 1u);
                    }
                }
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = b24_fixed; sh_need = want24 - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want24 && after < want24) {
                    sh_T    = b24_fixed | (uint32_t)t;
                    sh_need = want24 - after;
                }
            }
            __syncthreads();
            emit_from_scores(sh_T, sh_need);
        } else {
            uint32_t fixed = (uint32_t)b0_bin << 20;
            uint32_t want  = want0;
            for (int pass = 0; pass < 3; ++pass) {
                const int shift = (pass == 0) ? 16 : ((pass == 1) ? 8 : 0);
                const uint32_t mask = (pass == 0) ? 0xFFF00000u : (0xFFFFFFFFu << (shift + 8));
                const uint32_t bin_mask = (pass == 0) ? 15u : 255u;
                for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
                __syncthreads();
                for (int b = t; b < rem_end; b += kSelThreads) {
                    const int32_t sl = slot_at(b);
                    if (sl < 0) continue;
                    const uint32_t k = dsa_keyof(sc[(size_t)b], sl);
                    if (k != 0u && (k & mask) == (fixed & mask))
                        atomicAdd(&hist[(k >> shift) & bin_mask], 1u);
                }
                __syncthreads();
                sel_bin_suffix(hist, suf, wsum);
                if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
                __syncthreads();
                {
                    const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                    if (suf[t] >= want && after < want) {
                        sh_T    = fixed | ((uint32_t)t << shift);
                        sh_need = want - after;
                    }
                }
                __syncthreads();
                fixed = sh_T;
                want  = sh_need;
            }
            emit_from_scores(fixed, want);
        }
    }

    /* Common tail: append valid local window slots, pad -1, write length. */
    for (int b0 = win_lo; b0 < win_hi; b0 += kSelThreads) {
        const int b = b0 + t;
        int32_t sl = -1;
        if (b < win_hi) sl = slot_at(b);
        const bool valid = (b < win_hi) && (sl >= 0);
        const unsigned long long mv = __ballot(valid);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0u, tot_v = 0u;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        const uint32_t base_v = sh_out + before_v;
        if (valid) ou[base_v + rv] = sl;
        __syncthreads();
        if (t == 0) sh_out += tot_v;
        __syncthreads();
    }

    const uint32_t total_out = sh_out;
    for (int i = t + (int)total_out; i < topk + win; i += kSelThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_token_select_prefill12_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s) {
    if constexpr (CH::on) r2d_chain_wait();
    dsa_token_select_prefill12_body(scores, bt, pos, cu, slots, length,
                                    nb, bs, topk, win, nseq, s_cols,
                                    s_ld, bt_rs, bt_cs, o_ld, pos_s, cu_s, len_s);
    if constexpr (CH::on) r2d_chain_done();
}

template <int MAX_DC, bool KV_FP8>
__global__ __launch_bounds__(128) void sparse_mqa_attn_kernel(
    const void* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ len,
    void* __restrict__ o,
    int H, int D, int max_sel, int bs, long max_slots, float scale,
    long qr, long qc, long kp0, long kp2, long kp3, long sl_r, long sl_c,
    long ln_s, long or_, long oc, int q_bf16, int o_bf16) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int h    = (int)blockIdx.x * 4 + wave;
    const int m    = (int)blockIdx.y;
    if (h >= H) return;

    const int raw_cnt = len[(long)m * ln_s];
    const int cnt = raw_cnt < 0 ? 0 : (raw_cnt > max_sel ? max_sel : raw_cnt);

    float qv[MAX_DC];
    float acc[MAX_DC];
    const long qb = (long)m * qr + (long)(h * D) * qc;
#pragma unroll
    for (int c = 0; c < MAX_DC; ++c) {
        const int d = lane + 32 * c;
        qv[c] = (d < D) ? nc_ld(q, qb + (long)d * qc, q_bf16 != 0) : 0.0f;
        acc[c] = 0.0f;
    }

    float max_s = -INFINITY;
    float denom = 0.0f;
    const int32_t* srow = slots + (long)m * sl_r;

    for (int i = 0; i < cnt; ++i) {
        const int32_t sl = srow[(long)i * sl_c];
        if (sl < 0 || (long)sl >= max_slots) continue;
        const long pg = (long)(sl / bs), off = (long)(sl % bs);
        const long ko = pg * kp0 + off * kp2;
        const long vo = ko + (long)D * kp3;

        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_DC; ++c) {
            const int d = lane + 32 * c;
            if (d < D) {
                const float kv_k = KV_FP8
                    ? r2d_fp8::e4m3(((const uint8_t*)kv)[ko + (long)d * kp3])
                    : bf16_to_f32(((const uint16_t*)kv)[ko + (long)d * kp3]);
                dot += qv[c] * kv_k;
            }
        }
        dot = r2d_wave_sum(dot);
        const float sc = dot * scale;

        if (sc > max_s) {
            const float corr = __builtin_isfinite(max_s) ? expf(max_s - sc) : 0.0f;
            denom = denom * corr + 1.0f;
#pragma unroll
            for (int c = 0; c < MAX_DC; ++c) {
                const int d = lane + 32 * c;
                if (d < D) {
                    const float kv_v = KV_FP8
                        ? r2d_fp8::e4m3(((const uint8_t*)kv)[vo + (long)d * kp3])
                        : bf16_to_f32(((const uint16_t*)kv)[vo + (long)d * kp3]);
                    acc[c] = acc[c] * corr + kv_v;
                }
            }
            max_s = sc;
        } else {
            const float p = expf(sc - max_s);
            denom += p;
#pragma unroll
            for (int c = 0; c < MAX_DC; ++c) {
                const int d = lane + 32 * c;
                if (d < D) {
                    const float kv_v = KV_FP8
                        ? r2d_fp8::e4m3(((const uint8_t*)kv)[vo + (long)d * kp3])
                        : bf16_to_f32(((const uint16_t*)kv)[vo + (long)d * kp3]);
                    acc[c] += p * kv_v;
                }
            }
        }
    }

    const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
    const long ob = (long)m * or_ + (long)(h * D) * oc;
#pragma unroll
    for (int c = 0; c < MAX_DC; ++c) {
        const int d = lane + 32 * c;
        if (d < D) nc_st(o, ob + (long)d * oc, acc[c] * inv, o_bf16 != 0);
    }
}

/* Fast D==256 Sparse MQA kernel with 4-head LDS K/V reuse, 128-bit/64-bit coalesced loads,
 * and optional Split-KV across blockIdx.z for small M (decode / small batch).
 * Layout per lane: d = lane * 8 + c (c = 0..7) -> 8 consecutive elements = 1x uint4 (BF16) or
 * 1x uint2 (FP8 E4M3). 4 waves cooperatively load 4 selected slots per tile into bank-conflict-free
 * LDS, so K & V are loaded once from HBM2 and shared across all 4 query heads in the block. */
constexpr int kMqaPartStride = 258; /* 256 acc floats + max_s + denom */

template <bool KV_FP8, bool SPLIT>
__global__ __launch_bounds__(128) void sparse_mqa_d256_kernel(
    const void* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ len,
    void* __restrict__ o, float* __restrict__ partials,
    int H, int max_sel, int bs, long max_slots, float scale,
    long qr, long kp0, long kp2, long sl_r, long ln_s, long or_,
    int q_bf16, int o_bf16, int n_splits) {
    __shared__ uint4 sh_k_bf16[KV_FP8 ? 1 : 4][32];
    __shared__ uint4 sh_v_bf16[KV_FP8 ? 1 : 4][32];
    __shared__ uint2 sh_k_fp8 [KV_FP8 ? 4 : 1][32];
    __shared__ uint2 sh_v_fp8 [KV_FP8 ? 4 : 1][32];
    __shared__ float sh_e4m3  [KV_FP8 ? 256 : 1];
    __shared__ int   sh_ok[4];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int h    = (int)blockIdx.x * 4 + wave;
    const int m    = (int)blockIdx.y;
    const int sp   = SPLIT ? (int)blockIdx.z : 0;

    if constexpr (KV_FP8) {
        sh_e4m3[tid]       = r2d_fp8::e4m3((uint32_t)tid);
        sh_e4m3[tid + 128] = r2d_fp8::e4m3((uint32_t)(tid + 128));
        __syncthreads();
    }

    const int raw_cnt = len[(long)m * ln_s];
    const int cnt = raw_cnt < 0 ? 0 : (raw_cnt > max_sel ? max_sel : raw_cnt);

    int i0 = 0, i1 = cnt;
    if constexpr (SPLIT) {
        const int chunk = (cnt + n_splits - 1) / n_splits;
        i0 = sp * chunk;
        i1 = min(cnt, i0 + chunk);
    }

    float qv[8];
    float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    if (h < H) {
        const long qb = (long)m * qr + (long)h * 256 + (long)lane * 8;
        if (q_bf16) {
            uint4 qw;
            __builtin_memcpy(&qw, (const uint16_t*)q + qb, 16);
            const uint32_t u[4] = { qw.x, qw.y, qw.z, qw.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[2 * j]     = bf16_to_f32((uint16_t)(u[j] & 0xFFFFu)) * scale;
                qv[2 * j + 1] = bf16_to_f32((uint16_t)(u[j] >> 16)) * scale;
            }
        } else {
            const float* qp = (const float*)q + qb;
#pragma unroll
            for (int c = 0; c < 8; ++c) qv[c] = qp[c] * scale;
        }
    }

    float max_s = -INFINITY;
    float denom = 0.0f;
    const int32_t* srow = slots + (long)m * sl_r;

    for (int base = i0; base < i1; base += 4) {
        const int idx = base + wave;
        int ok = 0;
        if (idx < i1) {
            const int32_t sl = srow[idx];
            if (sl >= 0 && (long)sl < max_slots) {
                ok = 1;
                const long pg  = (long)(sl / bs);
                const long off = (long)(sl % bs);
                const long ko  = pg * kp0 + off * kp2 + (long)lane * 8;
                const long vo  = ko + 256;
                if constexpr (KV_FP8) {
                    uint2 kk, vv;
                    __builtin_memcpy(&kk, (const uint8_t*)kv + ko, 8);
                    __builtin_memcpy(&vv, (const uint8_t*)kv + vo, 8);
                    sh_k_fp8[wave][lane] = kk;
                    sh_v_fp8[wave][lane] = vv;
                } else {
                    uint4 kk, vv;
                    __builtin_memcpy(&kk, (const uint16_t*)kv + ko, 16);
                    __builtin_memcpy(&vv, (const uint16_t*)kv + vo, 16);
                    sh_k_bf16[wave][lane] = kk;
                    sh_v_bf16[wave][lane] = vv;
                }
            }
        }
        if (lane == 0) sh_ok[wave] = ok;
        __syncthreads();

        if (h < H) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (!sh_ok[t]) continue;
                float dot = 0.0f;
                if constexpr (KV_FP8) {
                    const uint2 kk = sh_k_fp8[t][lane];
                    const uint32_t k0 = kk.x, k1 = kk.y;
                    dot = fmaf(qv[0], sh_e4m3[k0 & 0xFFu], dot);
                    dot = fmaf(qv[1], sh_e4m3[(k0 >> 8) & 0xFFu], dot);
                    dot = fmaf(qv[2], sh_e4m3[(k0 >> 16) & 0xFFu], dot);
                    dot = fmaf(qv[3], sh_e4m3[(k0 >> 24) & 0xFFu], dot);
                    dot = fmaf(qv[4], sh_e4m3[k1 & 0xFFu], dot);
                    dot = fmaf(qv[5], sh_e4m3[(k1 >> 8) & 0xFFu], dot);
                    dot = fmaf(qv[6], sh_e4m3[(k1 >> 16) & 0xFFu], dot);
                    dot = fmaf(qv[7], sh_e4m3[(k1 >> 24) & 0xFFu], dot);
                } else {
                    const uint4 kk = sh_k_bf16[t][lane];
                    const uint32_t u[4] = { kk.x, kk.y, kk.z, kk.w };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dot = fmaf(qv[2 * j],     bf16_to_f32((uint16_t)(u[j] & 0xFFFFu)), dot);
                        dot = fmaf(qv[2 * j + 1], bf16_to_f32((uint16_t)(u[j] >> 16)), dot);
                    }
                }
                const float sc = r2d_wave_sum(dot);

                float vv_f[8];
                if constexpr (KV_FP8) {
                    const uint2 vv = sh_v_fp8[t][lane];
                    const uint32_t v0 = vv.x, v1 = vv.y;
                    vv_f[0] = sh_e4m3[v0 & 0xFFu];
                    vv_f[1] = sh_e4m3[(v0 >> 8) & 0xFFu];
                    vv_f[2] = sh_e4m3[(v0 >> 16) & 0xFFu];
                    vv_f[3] = sh_e4m3[(v0 >> 24) & 0xFFu];
                    vv_f[4] = sh_e4m3[v1 & 0xFFu];
                    vv_f[5] = sh_e4m3[(v1 >> 8) & 0xFFu];
                    vv_f[6] = sh_e4m3[(v1 >> 16) & 0xFFu];
                    vv_f[7] = sh_e4m3[(v1 >> 24) & 0xFFu];
                } else {
                    const uint4 vv = sh_v_bf16[t][lane];
                    const uint32_t u[4] = { vv.x, vv.y, vv.z, vv.w };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        vv_f[2 * j]     = bf16_to_f32((uint16_t)(u[j] & 0xFFFFu));
                        vv_f[2 * j + 1] = bf16_to_f32((uint16_t)(u[j] >> 16));
                    }
                }

                if (sc > max_s) {
                    const float corr = __builtin_isfinite(max_s) ? expf(max_s - sc) : 0.0f;
                    denom = denom * corr + 1.0f;
#pragma unroll
                    for (int c = 0; c < 8; ++c) acc[c] = fmaf(acc[c], corr, vv_f[c]);
                    max_s = sc;
                } else {
                    const float p = expf(sc - max_s);
                    denom += p;
#pragma unroll
                    for (int c = 0; c < 8; ++c) acc[c] = fmaf(p, vv_f[c], acc[c]);
                }
            }
        }
        __syncthreads();
    }

    if (h >= H) return;
    if constexpr (SPLIT) {
        float* dst = partials + ((long)m * H * n_splits + (long)h * n_splits + sp) * kMqaPartStride;
#pragma unroll
        for (int c = 0; c < 8; ++c) dst[lane * 8 + c] = acc[c];
        if (lane == 0) {
            dst[256] = max_s;
            dst[257] = denom;
        }
    } else {
        const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
        const long ob = (long)m * or_ + (long)h * 256 + (long)lane * 8;
        if (o_bf16) {
            uint32_t u[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t lo = (uint32_t)f32_to_bf16(acc[2 * j] * inv);
                const uint32_t hi = (uint32_t)f32_to_bf16(acc[2 * j + 1] * inv);
                u[j] = lo | (hi << 16);
            }
            const uint4 ow = make_uint4(u[0], u[1], u[2], u[3]);
            __builtin_memcpy((uint16_t*)o + ob, &ow, 16);
        } else {
            float* op = (float*)o + ob;
#pragma unroll
            for (int c = 0; c < 8; ++c) op[c] = acc[c] * inv;
        }
    }
}

__global__ __launch_bounds__(32) void sparse_mqa_reduce_d256_kernel(
    const float* __restrict__ partials, void* __restrict__ o,
    int H, int n_splits, long or_, int o_bf16) {
    const int lane = (int)threadIdx.x;
    const int h    = (int)blockIdx.x;
    const int m    = (int)blockIdx.y;
    const float* base = partials + ((long)m * H + h) * n_splits * kMqaPartStride;

    float m_glob = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float ms = base[(long)sp * kMqaPartStride + 256];
        const float ds = base[(long)sp * kMqaPartStride + 257];
        if (ds > 0.0f) m_glob = fmaxf(m_glob, ms);
    }

    float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    float d_glob = 0.0f;
    if (__builtin_isfinite(m_glob)) {
        for (int sp = 0; sp < n_splits; ++sp) {
            const float* src = base + (long)sp * kMqaPartStride;
            const float ds = src[257];
            if (ds <= 0.0f) continue;
            const float w = expf(src[256] - m_glob);
            d_glob += ds * w;
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[c] = fmaf(w, src[lane * 8 + c], acc[c]);
        }
    }

    const float inv = d_glob > 0.0f ? (1.0f / d_glob) : 0.0f;
    const long ob = (long)m * or_ + (long)h * 256 + (long)lane * 8;
    if (o_bf16) {
        uint32_t u[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t lo = (uint32_t)f32_to_bf16(acc[2 * j] * inv);
            const uint32_t hi = (uint32_t)f32_to_bf16(acc[2 * j + 1] * inv);
            u[j] = lo | (hi << 16);
        }
        const uint4 ow = make_uint4(u[0], u[1], u[2], u[3]);
        __builtin_memcpy((uint16_t*)o + ob, &ow, 16);
    } else {
        float* op = (float*)o + ob;
#pragma unroll
        for (int c = 0; c < 8; ++c) op[c] = acc[c] * inv;
    }
}

}  /* namespace */

/* ========================================================================== C ABI entry points */

extern "C" int r2d_rad_wide_res_init(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return R2D_NO(RAD_E_INVAL);
    const RadTensor &x = a->t[0], &r = a->t[1];
    const long n = r2d_geti_or(a, "n", 0), S = r2d_geti_or(a, "streams", 3);
    if (!is_bf16_or_f32(x.dtype) || !is_bf16_or_f32(r.dtype)) return R2D_NO(RAD_E_DTYPE);
    if (n < 1 || S < 1 || S > 8 || !x.data || !r.data ||
        x.rank != 2 || r.rank != 2 || x.shape[0] < 1 || r.shape[0] != x.shape[0] ||
        x.shape[1] != n || r.shape[1] != S * n)
        return R2D_NO(RAD_E_SHAPE);
    const long total = x.shape[0] * n;
    const dim3 grid((unsigned)((total + 255) / 256));
    return R2D_EMIT(stream, wide_res_init_kernel, grid, dim3(256), 0,
                    x.data, r.data, (int)x.shape[0], (int)n, (int)S,
                    x.stride[0], x.stride[1], r.stride[0], r.stride[1],
                    x.dtype == RAD_BF16 ? 1 : 0, r.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_wide_res_read_rmsnorm(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R2D_NO(RAD_E_INVAL);
    const RadTensor &r = a->t[0], &rl = a->t[1], &nw = a->t[2], &y = a->t[3];
    const long n = r2d_geti_or(a, "n", 0), S = r2d_geti_or(a, "streams", 3);
    const float eps = (float)r2d_getf(a, "eps", 1e-5);
    if (!is_bf16_or_f32(r.dtype) || rl.dtype != RAD_F32 ||
        !is_bf16_or_f32(nw.dtype) || !is_bf16_or_f32(y.dtype))
        return R2D_NO(RAD_E_DTYPE);
    if (n < 1 || S < 1 || S > 8 || !std::isfinite(eps) || eps <= 0.0f ||
        !r.data || !rl.data || !nw.data || !y.data ||
        r.rank != 2 || y.rank != 2 || rl.rank != 1 || nw.rank != 1 ||
        r.shape[0] < 1 || y.shape[0] != r.shape[0] || r.shape[1] != S * n ||
        y.shape[1] != n || rl.shape[0] != S || nw.shape[0] != n)
        return R2D_NO(RAD_E_SHAPE);
    return R2D_EMIT(stream, wide_res_read_rmsnorm_kernel, dim3((unsigned)r.shape[0]), dim3(256), 0,
                    r.data, (const float*)rl.data, nw.data, y.data,
                    (int)n, (int)S, eps,
                    r.stride[0], r.stride[1], rl.stride[0], nw.stride[0],
                    y.stride[0], y.stride[1],
                    r.dtype == RAD_BF16 ? 1 : 0, nw.dtype == RAD_BF16 ? 1 : 0,
                    y.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_wide_res_write(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R2D_NO(RAD_E_INVAL);
    const RadTensor &r = a->t[0], &u = a->t[1], &wl = a->t[2], &ret = a->t[3];
    const long n = r2d_geti_or(a, "n", 0), S = r2d_geti_or(a, "streams", 3);
    const float max_forget = (float)r2d_getf(a, "max_forget", 0.1);
    if (!is_bf16_or_f32(r.dtype) || !is_bf16_or_f32(u.dtype) ||
        wl.dtype != RAD_F32 || ret.dtype != RAD_F32)
        return R2D_NO(RAD_E_DTYPE);
    if (n < 1 || S < 1 || S > 8 || !std::isfinite(max_forget) ||
        !r.data || !u.data || !wl.data || !ret.data ||
        r.rank != 2 || u.rank != 2 || wl.rank != 1 || ret.rank != 1 ||
        r.shape[0] < 1 || u.shape[0] != r.shape[0] || r.shape[1] != S * n ||
        u.shape[1] != n || wl.shape[0] != S || ret.shape[0] != S)
        return R2D_NO(RAD_E_SHAPE);
    const long total = r.shape[0] * n;
    const dim3 grid((unsigned)((total + 255) / 256));
    return R2D_EMIT(stream, wide_res_write_kernel, grid, dim3(256), 0,
                    r.data, u.data, (const float*)wl.data, (const float*)ret.data,
                    (int)r.shape[0], (int)n, (int)S, max_forget,
                    r.stride[0], r.stride[1], u.stride[0], u.stride[1],
                    wl.stride[0], ret.stride[0],
                    r.dtype == RAD_BF16 ? 1 : 0, u.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_clamped_relu2(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return R2D_NO(RAD_E_INVAL);
    const RadTensor &x = a->t[0], &y = a->t[1];
    const long n = r2d_geti_or(a, "n", 0);
    const float C = (float)r2d_getf(a, "clamp_scale", 16.0);
    if (!is_bf16_or_f32(x.dtype) || !is_bf16_or_f32(y.dtype)) return R2D_NO(RAD_E_DTYPE);
    if (n < 1 || !std::isfinite(C) || C <= 0.0f || !x.data || !y.data ||
        x.rank != 2 || y.rank != 2 || x.shape[0] < 1 || x.shape[0] != y.shape[0] ||
        x.shape[1] != n || y.shape[1] != n)
        return R2D_NO(RAD_E_SHAPE);
    const long total = x.shape[0] * n;
    const dim3 grid((unsigned)((total + 255) / 256));
    return R2D_EMIT(stream, clamped_relu2_kernel, grid, dim3(256), 0,
                    x.data, y.data, (int)x.shape[0], (int)n, C, 1.0f / C,
                    x.stride[0], x.stride[1], y.stride[0], y.stride[1],
                    x.dtype == RAD_BF16 ? 1 : 0, y.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_gdp_conv_step(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return R2D_NO(RAD_E_INVAL);
    const RadTensor &x = a->t[0], &w = a->t[1], &state = a->t[2];
    const RadTensor &cu = a->t[3], &slots = a->t[4], &pos = a->t[5], &y = a->t[6];
    const long C = r2d_geti_or(a, "channels", 0), width = r2d_geti_or(a, "width", 4);
    if (!is_bf16_or_f32(x.dtype) || !is_bf16_or_f32(w.dtype) ||
        !is_bf16_or_f32(state.dtype) || !is_bf16_or_f32(y.dtype) ||
        cu.dtype != RAD_I32 || slots.dtype != RAD_I32 || pos.dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);
    if (C < 1 || width < 2 || width > 16 || !x.data || !w.data || !state.data ||
        !cu.data || !slots.data || !pos.data || !y.data ||
        x.rank != 2 || y.rank != 2 || x.shape[0] < 1 || x.shape[0] != y.shape[0] ||
        x.shape[1] != C || y.shape[1] != C ||
        w.rank != 2 || w.shape[0] != C || w.shape[1] != width ||
        state.rank != 3 || state.shape[0] < 1 || state.shape[1] != C || state.shape[2] != width - 1 ||
        cu.rank != 1 || cu.shape[0] < 2 || (slots.rank != 1 && slots.rank != 2) ||
        slots.shape[0] < cu.shape[0] - 1 || pos.rank != 1 || pos.shape[0] < x.shape[0])
        return R2D_NO(RAD_E_SHAPE);
    const long n_seqs = cu.shape[0] - 1;
    if (n_seqs < 1 || n_seqs > 65535) return R2D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)((C + 255) / 256), (unsigned)n_seqs);
    return R2D_EMIT(stream, gdp_conv_step_kernel, grid, dim3(256), 0,
                    x.data, w.data, state.data, (const int32_t*)cu.data,
                    (const int32_t*)slots.data, (const int32_t*)pos.data, y.data,
                    (int)C, (int)width, (int)state.shape[0],
                    x.stride[0], x.stride[1], w.stride[0], w.stride[1],
                    state.stride[0], state.stride[1], state.stride[2],
                    cu.stride[0], slots.stride[0], pos.stride[0],
                    y.stride[0], y.stride[1],
                    x.dtype == RAD_BF16 ? 1 : 0, w.dtype == RAD_BF16 ? 1 : 0,
                    state.dtype == RAD_BF16 ? 1 : 0, y.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_gdp_recurrence(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 12) return R2D_NO(RAD_E_INVAL);
    const RadTensor &q = a->t[0], &k = a->t[1], &v = a->t[2], &adec = a->t[3], &b = a->t[4];
    const RadTensor &A_log = a->t[5], &dt_bias = a->t[6], &state = a->t[7];
    const RadTensor &cu = a->t[8], &slots = a->t[9], &pos = a->t[10], &o = a->t[11];

    const long H  = r2d_geti_or(a, "n_heads", 0);
    const long dk = r2d_geti_or(a, "k_dim", 0);
    const long dv = r2d_geti_or(a, "v_dim", 0);
    const long nh = r2d_geti_or(a, "num_householder", 3);
    const int has_lb = (int)(r2d_geti_or(a, "has_lower_bound", 0) != 0);
    const float lb   = (float)r2d_getf(a, "lower_bound", -20.0);
    const char* sf   = r2d_gets(a, "state_form");
    const bool anchor = sf && std::strcmp(sf, "anchor") == 0;
    if (sf && !anchor && std::strcmp(sf, "per_candidate") != 0)
        return R2D_NO(RAD_E_INVAL);

    if (!is_bf16_or_f32(q.dtype) || !is_bf16_or_f32(k.dtype) || !is_bf16_or_f32(v.dtype) ||
        !is_bf16_or_f32(adec.dtype) || !is_bf16_or_f32(b.dtype) || !is_bf16_or_f32(o.dtype) ||
        A_log.dtype != RAD_F32 || dt_bias.dtype != RAD_F32 || state.dtype != RAD_F32 ||
        cu.dtype != RAD_I32 || slots.dtype != RAD_I32 || pos.dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);

    for (int i = 0; i < 12; ++i)
        if (!a->t[i].data) return R2D_NO(RAD_E_INVAL);
    const long M = q.shape[0];
    if (H < 1 || dk < 1 || dk > 128 || dv < 1 || dv > 64 || nh < 1 || nh > 8 ||
        q.rank != 2 || M < 1 || q.shape[1] != H * dk ||
        k.rank != 2 || k.shape[0] != M || k.shape[1] != H * nh * dk ||
        v.rank != 2 || v.shape[0] != M || v.shape[1] != H * nh * dv ||
        adec.rank != 2 || adec.shape[0] != M || adec.shape[1] != H ||
        b.rank != 2 || b.shape[0] != M || b.shape[1] != H * nh ||
        A_log.rank != 1 || A_log.shape[0] != H ||
        dt_bias.rank != 1 || dt_bias.shape[0] != H ||
        state.rank != 4 || state.shape[0] < 1 || state.shape[1] != H ||
        state.shape[2] != dv || state.shape[3] != dk ||
        cu.rank != 1 || cu.shape[0] < 2 || (slots.rank != 1 && slots.rank != 2) ||
        slots.shape[0] < cu.shape[0] - 1 || pos.rank != 1 || pos.shape[0] < M ||
        o.rank != 2 || o.shape[0] != M || o.shape[1] != H * dv)
        return R2D_NO(RAD_E_SHAPE);

    GdpRecMeta meta{};
    meta.qr = q.stride[0]; meta.qc = q.stride[1];
    meta.kr = k.stride[0]; meta.kc = k.stride[1];
    meta.vr = v.stride[0]; meta.vc = v.stride[1];
    meta.ar = adec.stride[0]; meta.ac = adec.stride[1];
    meta.br = b.stride[0]; meta.bc = b.stride[1];
    meta.al_s = A_log.stride[0]; meta.dt_s = dt_bias.stride[0];
    meta.st0 = state.stride[0]; meta.st1 = state.stride[1];
    meta.st2 = state.stride[2]; meta.st3 = state.stride[3];
    const long n_seqs = cu.shape[0] - 1;
    if (n_seqs < 1 || n_seqs > 65535) return R2D_NO(RAD_E_SHAPE);
    const RadTensor* acc_t = (a->n_t >= 13 && a->t[12].data) ? &a->t[12] : nullptr;
    if (acc_t && (acc_t->dtype != RAD_I32 || acc_t->shape[0] < n_seqs))
        return R2D_NO(RAD_E_SHAPE);
    const int pitch = (slots.rank == 2) ? (int)slots.shape[1] : 1;
    const int fstep = (int)(dk + dv + 1);
    const int fstr  = (int)(1 + nh * fstep);
    const int tmax  = anchor ? (int)std::min<long>(32, (dv * dk - 1) / fstr) : 0;
    if (anchor && (pitch < 2 || tmax < 1)) return R2D_NO(RAD_E_SHAPE);
    meta.cu_s = cu.stride[0]; meta.sl_s = slots.stride[0];
    meta.sl_c = (slots.rank == 2) ? slots.stride[1] : 0;
    meta.acc_s = acc_t ? acc_t->stride[0] : 0;
    meta.pos_s = pos.stride[0];
    meta.or_ = o.stride[0]; meta.oc = o.stride[1];
    meta.H = (int)H; meta.dk = (int)dk; meta.dv = (int)dv; meta.nh = (int)nh;
    meta.n_slots = (int)state.shape[0];
    meta.has_lb = has_lb; meta.lb = lb;
    meta.pitch = pitch;
    meta.verify = (acc_t != nullptr && pitch > 1) ? 1 : 0;
    meta.anchor = anchor ? 1 : 0;
    meta.fstr = fstr; meta.fstep = fstep; meta.tmax = tmax;
    meta.q_scale = 1.0f / std::sqrt((float)dk);
    meta.q_bf16 = q.dtype == RAD_BF16 ? 1 : 0;
    meta.k_bf16 = k.dtype == RAD_BF16 ? 1 : 0;
    meta.v_bf16 = v.dtype == RAD_BF16 ? 1 : 0;
    meta.a_bf16 = adec.dtype == RAD_BF16 ? 1 : 0;
    meta.b_bf16 = b.dtype == RAD_BF16 ? 1 : 0;
    meta.o_bf16 = o.dtype == RAD_BF16 ? 1 : 0;

    const int32_t* acc_ptr = acc_t ? (const int32_t*)acc_t->data : nullptr;
    const bool use_full = (H * n_seqs >= 32) && (q.shape[0] > n_seqs * 8);
    if (use_full) {
        const dim3 grid((unsigned)H, (unsigned)n_seqs);
        const dim3 blk(32, 8);
        if (dv <= 16 && dk <= 32)
            return R2D_EMIT(stream, (gdp_recurrence_full_kernel<2, 1>), grid, blk, 0,
                            q.data, k.data, v.data, adec.data, b.data,
                            (const float*)A_log.data, (const float*)dt_bias.data,
                            (float*)state.data, (const int32_t*)cu.data,
                            (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr, o.data, meta);
        if (dv <= 64 && dk <= 128)
            return R2D_EMIT(stream, (gdp_recurrence_full_kernel<8, 4>), grid, blk, 0,
                            q.data, k.data, v.data, adec.data, b.data,
                            (const float*)A_log.data, (const float*)dt_bias.data,
                            (float*)state.data, (const int32_t*)cu.data,
                            (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr, o.data, meta);
        return R2D_EMIT(stream, (gdp_recurrence_full_kernel<16, 4>), grid, blk, 0,
                        q.data, k.data, v.data, adec.data, b.data,
                        (const float*)A_log.data, (const float*)dt_bias.data,
                        (float*)state.data, (const int32_t*)cu.data,
                        (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr, o.data, meta);
    }
    const dim3 grid((unsigned)H, (unsigned)n_seqs, (unsigned)((dv + 3) / 4));
    const dim3 blk(32, 4);
    if (meta.anchor && meta.verify) {
        int rc = RAD_OK;
        if (dk <= 32)
            rc = R2D_EMIT(stream, (gdp_anchor_replay_split_kernel<1>), grid, blk, 0,
                          (float*)state.data, (const int32_t*)cu.data,
                          (const int32_t*)slots.data, acc_ptr, meta);
        else if (dk <= 64)
            rc = R2D_EMIT(stream, (gdp_anchor_replay_split_kernel<2>), grid, blk, 0,
                          (float*)state.data, (const int32_t*)cu.data,
                          (const int32_t*)slots.data, acc_ptr, meta);
        else
            rc = R2D_EMIT(stream, (gdp_anchor_replay_split_kernel<4>), grid, blk, 0,
                          (float*)state.data, (const int32_t*)cu.data,
                          (const int32_t*)slots.data, acc_ptr, meta);
        if (rc != RAD_OK) return rc;
    }
    const bool vec_aligned =
        (((uintptr_t)state.data & 15u) == 0) &&
        ((meta.st0 & 3) == 0) && ((meta.st1 & 3) == 0) && ((meta.st2 & 3) == 0) && (meta.st3 == 1) &&
        (((uintptr_t)q.data & 7u) == 0) && ((meta.qr & 3) == 0) && (meta.qc == 1) &&
        (((uintptr_t)k.data & 7u) == 0) && ((meta.kr & 3) == 0) && (meta.kc == 1);
    if (dk == 128 && vec_aligned && meta.q_bf16 && meta.k_bf16 && meta.v_bf16 && meta.a_bf16 &&
        meta.b_bf16 && meta.o_bf16 && meta.vc == 1 && meta.ac == 1 && meta.bc == 1 && meta.oc == 1)
        return R2D_EMIT(stream, gdp_recurrence_split_bf16_dk128_kernel, grid, blk, 0,
                        (const uint16_t*)q.data, (const uint16_t*)k.data, (const uint16_t*)v.data,
                        (const uint16_t*)adec.data, (const uint16_t*)b.data,
                        (const float*)A_log.data, (const float*)dt_bias.data,
                        (float*)state.data, (const int32_t*)cu.data,
                        (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr,
                        (uint16_t*)o.data, meta);
    if (dk <= 32)
        return R2D_EMIT(stream, (gdp_recurrence_split_kernel<1>), grid, blk, 0,
                        q.data, k.data, v.data, adec.data, b.data,
                        (const float*)A_log.data, (const float*)dt_bias.data,
                        (float*)state.data, (const int32_t*)cu.data,
                        (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr, o.data, meta);
    if (dk <= 64)
        return R2D_EMIT(stream, (gdp_recurrence_split_kernel<2>), grid, blk, 0,
                        q.data, k.data, v.data, adec.data, b.data,
                        (const float*)A_log.data, (const float*)dt_bias.data,
                        (float*)state.data, (const int32_t*)cu.data,
                        (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr, o.data, meta);
    return R2D_EMIT(stream, (gdp_recurrence_split_kernel<4>), grid, blk, 0,
                    q.data, k.data, v.data, adec.data, b.data,
                    (const float*)A_log.data, (const float*)dt_bias.data,
                    (float*)state.data, (const int32_t*)cu.data,
                    (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr, o.data, meta);
}

extern "C" int r2d_rad_gdp_rmsnorm_gated(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R2D_NO(RAD_E_INVAL);
    const RadTensor &o = a->t[0], &z = a->t[1], &w = a->t[2], &y = a->t[3];
    const long H = r2d_geti_or(a, "n_heads", 0), D = r2d_geti_or(a, "head_dim", 0);
    const float eps = (float)r2d_getf(a, "eps", 1e-5);
    if (!is_bf16_or_f32(o.dtype) || !is_bf16_or_f32(z.dtype) ||
        !is_bf16_or_f32(w.dtype) || !is_bf16_or_f32(y.dtype))
        return R2D_NO(RAD_E_DTYPE);
    const long N = H * D;
    if (H < 1 || D < 1 || D > 256 || !std::isfinite(eps) || eps <= 0.0f ||
        !o.data || !z.data || !w.data || !y.data ||
        o.rank != 2 || z.rank != 2 || y.rank != 2 || w.rank != 1 ||
        o.shape[0] < 1 || o.shape[0] > 65535 || z.shape[0] != o.shape[0] || y.shape[0] != o.shape[0] ||
        o.shape[1] != N || z.shape[1] != N || y.shape[1] != N || w.shape[0] != N)
        return R2D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)((H + 3) / 4), (unsigned)o.shape[0]);
    if (D <= 64)
        return R2D_EMIT(stream, (gdp_rmsnorm_gated_kernel<2>), grid, dim3(128), 0,
                        o.data, z.data, w.data, y.data, (int)H, (int)D, eps,
                        o.stride[0], o.stride[1], z.stride[0], z.stride[1],
                        w.stride[0], y.stride[0], y.stride[1],
                        o.dtype == RAD_BF16 ? 1 : 0, z.dtype == RAD_BF16 ? 1 : 0,
                        w.dtype == RAD_BF16 ? 1 : 0, y.dtype == RAD_BF16 ? 1 : 0);
    return R2D_EMIT(stream, (gdp_rmsnorm_gated_kernel<8>), grid, dim3(128), 0,
                    o.data, z.data, w.data, y.data, (int)H, (int)D, eps,
                    o.stride[0], o.stride[1], z.stride[0], z.stride[1],
                    w.stride[0], y.stride[0], y.stride[1],
                    o.dtype == RAD_BF16 ? 1 : 0, z.dtype == RAD_BF16 ? 1 : 0,
                    w.dtype == RAD_BF16 ? 1 : 0, y.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_quant_fp8_pow2(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R2D_NO(RAD_E_INVAL);
    RadTensor x = a->t[0];
    const RadTensor &q = a->t[1], &s = a->t[2];
    const long n = r2d_geti_or(a, "n", 0);
    if (!is_bf16_or_f32(x.dtype) || q.dtype != RAD_F8E4M3 || s.dtype != RAD_F32)
        return R2D_NO(RAD_E_DTYPE);
    if (n < 1 || !x.data || !q.data || !s.data) return R2D_NO(RAD_E_SHAPE);
    if (x.rank == 2 && x.shape[1] > n && (x.shape[1] % n) == 0 && x.stride[1] == 1 &&
        x.stride[0] == x.shape[1]) {
        x.shape[0] *= x.shape[1] / n;
        x.shape[1] = n;
        x.stride[0] = n;
    }
    if (x.rank != 2 || q.rank != 2 || s.rank != 2 ||
        x.shape[0] < 1 || q.shape[0] != x.shape[0] || s.shape[0] != x.shape[0] ||
        x.shape[1] != n || q.shape[1] != n || s.shape[1] != 1)
        return R2D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)((x.shape[0] + 3) / 4));
    return R2D_EMIT(stream, quant_fp8_pow2_kernel, grid, dim3(128), 0,
                    x.data, (uint8_t*)q.data, (float*)s.data,
                    (int)x.shape[0], (int)n,
                    x.stride[0], x.stride[1], q.stride[0], q.stride[1], s.stride[0],
                    x.dtype == RAD_BF16 ? 1 : 0);
}


/* Fused LayerNorm + pow2-E4M3 quant + paged index cache store (ported from libr4d/r4d_ernie_dsa.hip) */
__device__ __forceinline__ float dsa_isf_ceil_pow2(float x) {
    if (x <= 0.0f) return 0.0f;
    uint32_t u = __float_as_uint(x);
    if ((u & 0x007fffffu) != 0u) u = (u & 0xff800000u) + 0x00800000u;
    return __uint_as_float(u);
}
__device__ __forceinline__ float dsa_isf_pow2_rcp(float sc) {
    if (sc <= 0.0f) return 0.0f;
    uint32_t u = __float_as_uint(sc);
    return __uint_as_float((254u << 23) - (u & 0x7f800000u));
}
__device__ __forceinline__ float dsa_isf_clamp448(float x) {
    return fminf(fmaxf(x, -448.0f), 448.0f);
}
__device__ __forceinline__ float dsa_isf_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return __uint_as_float(r);
}

__device__ __forceinline__ void dsa_index_store_fused_body(
    const uint16_t* __restrict__ k, const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    const float* __restrict__ norm_w, const float* __restrict__ norm_b,
    const uint16_t* __restrict__ gate_in, float* __restrict__ gate_out,
    int M, int bs, int gate_cols, float eps, long pages, long kp, long smp, long cp, long ct,
    long gip, long gop) {
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m >= M) return;

    const float w0 = norm_w[lane * 4 + 0];
    const float w1 = norm_w[lane * 4 + 1];
    const float w2 = norm_w[lane * 4 + 2];
    const float w3 = norm_w[lane * 4 + 3];
    const bool has_b = norm_b != nullptr;
    const float b0 = has_b ? norm_b[lane * 4 + 0] : 0.0f;
    const float b1 = has_b ? norm_b[lane * 4 + 1] : 0.0f;
    const float b2 = has_b ? norm_b[lane * 4 + 2] : 0.0f;
    const float b3 = has_b ? norm_b[lane * 4 + 3] : 0.0f;

    const int32_t slot = __builtin_amdgcn_readfirstlane(sm[(long)m * smp]);
    const uint16_t* xp = k + (long)m * kp + lane * 4;
    const float x0 = __uint_as_float((uint32_t)xp[0] << 16);
    const float x1 = __uint_as_float((uint32_t)xp[1] << 16);
    const float x2 = __uint_as_float((uint32_t)xp[2] << 16);
    const float x3 = __uint_as_float((uint32_t)xp[3] << 16);

    if (gate_in && gate_out) {
        const uint16_t* gp = gate_in + (long)m * gip;
        float* op          = gate_out + (long)m * gop;
        for (int j = lane; j < gate_cols; j += 32)
            op[j] = __uint_as_float((uint32_t)gp[j] << 16);
    }

    if (slot < 0 || (long)slot >= pages * bs) return;

    const float mean = r2d_wave_sum((x0 + x1) + (x2 + x3)) * (1.0f / 128.0f);
    const float d0 = x0 - mean, d1 = x1 - mean, d2 = x2 - mean, d3 = x3 - mean;
    const float var = r2d_wave_sum((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) * (1.0f / 128.0f);
    const float inv_std = rsqrtf(var + eps);

    float y0 = d0 * inv_std * w0 + b0;
    float y1 = d1 * inv_std * w1 + b1;
    float y2 = d2 * inv_std * w2 + b2;
    float y3 = d3 * inv_std * w3 + b3;

    y0 = dsa_isf_bf16_rne(y0);
    y1 = dsa_isf_bf16_rne(y1);
    y2 = dsa_isf_bf16_rne(y2);
    y3 = dsa_isf_bf16_rne(y3);

    const float amax = r2d_wave_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)),
                                          fmaxf(fabsf(y2), fabsf(y3))));
    const float sc  = dsa_isf_ceil_pow2(__fdiv_rn(amax, 448.0f));
    const float inv = dsa_isf_pow2_rcp(sc);

    int pk = r2d_fp8::cvt_pk_fp8_f32(dsa_isf_clamp448(y0 * inv), dsa_isf_clamp448(y1 * inv), 0, false);
    pk = r2d_fp8::cvt_pk_fp8_f32(dsa_isf_clamp448(y2 * inv), dsa_isf_clamp448(y3 * inv), pk, true);

    const long page = (long)(bs == 16 ? (slot >> 4) : (slot / bs));
    const long off  = (long)(bs == 16 ? (slot & 15) : (slot % bs));
    uint8_t* dst    = cache + page * cp + off * ct;
    *(uint32_t*)(dst + lane * 4) = (uint32_t)pk;
    if (lane == 0) *(float*)(dst + 128) = sc;
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(128) void dsa_index_store_fused_kernel(
    const uint16_t* __restrict__ k, const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    const float* __restrict__ norm_w, const float* __restrict__ norm_b,
    const uint16_t* __restrict__ gate_in, float* __restrict__ gate_out,
    int M, int bs, int gate_cols, float eps, long pages, long kp, long smp, long cp, long ct,
    long gip, long gop) {
    if constexpr (CH::on) r2d_chain_wait();
    dsa_index_store_fused_body(k, sm, cache, norm_w, norm_b, gate_in, gate_out,
                               M, bs, gate_cols, eps, pages, kp, smp, cp, ct, gip, gop);
    if constexpr (CH::on) r2d_chain_done();
}

extern "C" int r2d_rad_dsa_index_store(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R2D_NO(RAD_E_INVAL);
    const RadTensor* k_t  = r2d_opt(a, 0);
    const RadTensor* ks_t = r2d_opt(a, 1);
    const RadTensor* sm_t = r2d_opt(a, 2);
    const RadTensor* ca_t = r2d_opt(a, 3);
    const RadTensor* nw_t = r2d_opt(a, 4);
    const RadTensor* nb_t = r2d_opt(a, 5);
    const RadTensor* gi_t = r2d_opt(a, 6);
    const RadTensor* go_t = r2d_opt(a, 7);
    if (k_t && k_t->dtype == RAD_BF16) {
        if (!sm_t || !ca_t || ks_t || !nw_t || ((gi_t != nullptr) != (go_t != nullptr)))
            return R2D_NO(RAD_E_INVAL);
        if (sm_t->dtype != RAD_I32 || ca_t->dtype != RAD_U8 || nw_t->dtype != RAD_F32 ||
            (nb_t && nb_t->dtype != RAD_F32) || (gi_t && (gi_t->dtype != RAD_BF16 || go_t->dtype != RAD_F32)))
            return R2D_NO(RAD_E_DTYPE);
        const long M_t = sm_t->rank >= 1 ? sm_t->shape[0] : 0;
        const long M_b = (long)r2d_geti_or(a, "M", M_t);
        const long M   = std::min(M_t, M_b);
        const long n   = (long)r2d_geti_or(a, "n", 0);
        const long bs  = (long)r2d_geti_or(a, "block_size", 0);
        const float eps = (float)r2d_getf(a, "eps", 1e-6);
        if (!std::isfinite(eps) || eps <= 0.0f) return R2D_NO(RAD_E_SHAPE);
        if (M_t < 1 || M_b < 1 || M < 1 || M > (long)INT_MAX - 3 || n != 128 || bs < 1 ||
            !k_t->data || !sm_t->data || !ca_t->data || !nw_t->data ||
            (nb_t && !nb_t->data) || (gi_t && (!gi_t->data || !go_t->data)) ||
            k_t->rank != 2 || k_t->shape[0] < M || k_t->shape[1] < 128 ||
            k_t->stride[1] != 1 || k_t->stride[0] < 128 ||
            sm_t->rank != 1 || sm_t->shape[0] < M || sm_t->stride[0] < 1 ||
            nw_t->rank != 1 || nw_t->shape[0] < 128 || nw_t->stride[0] != 1 ||
            (nb_t && (nb_t->rank != 1 || nb_t->shape[0] < 128 || nb_t->stride[0] != 1)) ||
            ca_t->rank != 4 || ca_t->shape[0] < 1 || ca_t->shape[1] != 1 ||
            ca_t->shape[2] != bs || ca_t->shape[3] < 132 || (ca_t->shape[3] % 4) != 0 ||
            ca_t->stride[3] != 1 || ca_t->stride[2] < 132 || (ca_t->stride[2] % 4) != 0 ||
            ca_t->stride[0] < bs * ca_t->stride[2] || (ca_t->stride[0] % 4) != 0 ||
            ((uintptr_t)ca_t->data & 3u) != 0)
            return R2D_NO(RAD_E_SHAPE);
        int gate_cols = 0; long gip = 0, gop = 0;
        if (gi_t) {
            if (gi_t->rank != 2 || go_t->rank != 2 ||
                gi_t->shape[0] < M || go_t->shape[0] < M ||
                gi_t->shape[1] < 1 || gi_t->shape[1] > INT_MAX - 32 ||
                gi_t->shape[1] != go_t->shape[1] ||
                gi_t->stride[1] != 1 || go_t->stride[1] != 1 ||
                gi_t->stride[0] < gi_t->shape[1] || go_t->stride[0] < go_t->shape[1])
                return R2D_NO(RAD_E_SHAPE);
            gate_cols = (int)gi_t->shape[1];
            gip = (long)gi_t->stride[0];
            gop = (long)go_t->stride[0];
        }
        const bool chain = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
        const dim3 grid((unsigned)((M + 3) / 4));
        const unsigned blk_thr = (M <= 4) ? (unsigned)(M * 32) : 128u;
        return chain
            ? R2D_EMIT(stream, dsa_index_store_fused_kernel<r4dchain>, grid, dim3(blk_thr), 0,
                       (const uint16_t*)k_t->data, (const int32_t*)sm_t->data, (uint8_t*)ca_t->data,
                       (const float*)nw_t->data, nb_t ? (const float*)nb_t->data : nullptr,
                       gi_t ? (const uint16_t*)gi_t->data : nullptr,
                       go_t ? (float*)go_t->data : nullptr,
                       (int)M, (int)bs, gate_cols, eps, (long)ca_t->shape[0],
                       (long)k_t->stride[0], (long)sm_t->stride[0],
                       (long)ca_t->stride[0], (long)ca_t->stride[2], gip, gop)
            : R2D_EMIT(stream, dsa_index_store_fused_kernel<R2dUnchained>, grid, dim3(blk_thr), 0,
                       (const uint16_t*)k_t->data, (const int32_t*)sm_t->data, (uint8_t*)ca_t->data,
                       (const float*)nw_t->data, nb_t ? (const float*)nb_t->data : nullptr,
                       gi_t ? (const uint16_t*)gi_t->data : nullptr,
                       go_t ? (float*)go_t->data : nullptr,
                       (int)M, (int)bs, gate_cols, eps, (long)ca_t->shape[0],
                       (long)k_t->stride[0], (long)sm_t->stride[0],
                       (long)ca_t->stride[0], (long)ca_t->stride[2], gip, gop);
    }
    if (nw_t || nb_t || gi_t || go_t)
        return R2D_NO(RAD_E_UNSUPPORTED);
    const RadTensor &k = a->t[0], &ks = a->t[1], &sm = a->t[2], &cache = a->t[3];
    if (k.dtype != RAD_F8E4M3 || ks.dtype != RAD_F32 ||
        sm.dtype != RAD_I32 || cache.dtype != RAD_U8)
        return R2D_NO(RAD_E_DTYPE);
    const long M_t = sm.rank >= 1 ? sm.shape[0] : 0;
    const long M_b = (long)r2d_geti_or(a, "M", M_t);
    const long M   = std::min(M_t, M_b);
    const long n   = (long)r2d_geti_or(a, "n", 0);
    const long bs  = (long)r2d_geti_or(a, "block_size", 0);
    if (M_t < 1 || M_b < 1 || M < 1 || n < 4 || (n % 4) != 0 || bs < 1 ||
        !k.data || !ks.data || !sm.data || !cache.data ||
        k.rank != 2 || k.shape[0] < M || k.shape[1] != n || k.stride[1] != 1 || k.stride[0] < n ||
        sm.rank != 1 || sm.shape[0] < M || sm.stride[0] < 1 ||
        cache.rank != 4 || cache.shape[0] < 1 || cache.shape[1] != 1 || cache.shape[2] != bs ||
        cache.shape[3] < n + 4 || (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 ||
        cache.stride[2] < cache.shape[3] || (cache.stride[2] % 4) != 0 ||
        cache.stride[0] < bs * cache.stride[2] || (cache.stride[0] % 4) != 0 ||
        ((uintptr_t)cache.data & 3u) != 0)
        return R2D_NO(RAD_E_SHAPE);
    if (ks.rank == 1) {
        if (ks.shape[0] < M || ks.stride[0] < 1) return R2D_NO(RAD_E_SHAPE);
    } else if (ks.rank == 2) {
        if (ks.shape[0] < M || ks.shape[1] != 1 || ks.stride[0] < 1) return R2D_NO(RAD_E_SHAPE);
    } else {
        return R2D_NO(RAD_E_SHAPE);
    }
    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
    const dim3 grid((unsigned)((M + 3) / 4));
    return chain
        ? R2D_EMIT(stream, dsa_index_store_kernel<r4dchain>, grid, dim3(128), 0,
                   (const uint8_t*)k.data, (const float*)ks.data, (const int32_t*)sm.data,
                   (uint8_t*)cache.data, (int)M, (int)n, (int)bs, (long)cache.shape[0],
                   (long)k.stride[0], (long)ks.stride[0], (long)sm.stride[0],
                   (long)cache.stride[0], (long)cache.stride[2])
        : R2D_EMIT(stream, dsa_index_store_kernel<R2dUnchained>, grid, dim3(128), 0,
                   (const uint8_t*)k.data, (const float*)ks.data, (const int32_t*)sm.data,
                   (uint8_t*)cache.data, (int)M, (int)n, (int)bs, (long)cache.shape[0],
                   (long)k.stride[0], (long)ks.stride[0], (long)sm.stride[0],
                   (long)cache.stride[0], (long)cache.stride[2]);
}

extern "C" int r2d_rad_dsa_token_score(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 8) return R2D_NO(RAD_E_INVAL);
    RadTensor q = a->t[0], qs = a->t[1];
    const RadTensor &gate = a->t[2], &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6], &out = a->t[7];
    const RadTensor* cu_part = (a->n_t > 8 && a->t[8].data) ? &a->t[8] : nullptr;

    const long n      = (long)r2d_geti_or(a, "n", 0);
    const long h      = (long)r2d_geti_or(a, "heads", 0);
    const long win    = (long)r2d_geti_or(a, "window", -1);
    const long bs     = (long)r2d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r2d_geti_or(a, "seqs", 0);
    const long part   = (long)r2d_geti_or(a, "row_part", -1);
    const long M_t    = out.rank == 2 ? (long)out.shape[0]
                                      : (out.rank == 1 && gate.rank >= 1 ? (long)gate.shape[0] : 0);
    const long M_b    = (long)r2d_geti_or(a, "M", M_t);
    const long rows   = std::min(M_t, M_b);
    const long row0   = part > 0 ? part * rows : 0;

    if (h > 0 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
        q.shape[0] == gate.shape[0] * h && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = gate.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = h;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= h;
        qs.shape[0] = gate.shape[0];
        qs.shape[1] = h;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= h;
    }

    if (q.dtype != RAD_F8E4M3 || qs.dtype != RAD_F32 || gate.dtype != RAD_F32 ||
        cache.dtype != RAD_U8 || bt.dtype != RAD_I32 || pos.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || out.dtype != RAD_F32)
        return R2D_NO(RAD_E_DTYPE);
    if (cu_part && (part < 0 || cu_part->dtype != RAD_I32)) return R2D_NO(RAD_E_INVAL);
    if (M_t < 1 || M_b < 1 || rows < 1 || rows > 65535 || n < 4 || n > 256 || (n % 4) != 0 ||
        h < 1 || h > 64 || win < 0 || bs < 1 || seqs_p < 1 ||
        !q.data || !qs.data || !gate.data || !cache.data || !bt.data || !pos.data || !cu.data || !out.data ||
        (out.rank != 2 && out.rank != 1) ||
        (out.rank == 2 && (out.shape[0] < rows || out.shape[1] < 1 || out.stride[1] != 1 || out.stride[0] < out.shape[1])) ||
        (out.rank == 1 && (out.stride[0] != 1 || (long)out.shape[0] < rows * (long)bt.shape[1] * bs)) ||
        q.rank != 3 || q.shape[0] < row0 + rows || q.shape[1] != h || q.shape[2] != n ||
        q.stride[2] != 1 || q.stride[1] < n || q.stride[0] < h * q.stride[1] ||
        qs.rank != 2 || qs.shape[0] < row0 + rows || qs.shape[1] != h ||
        qs.stride[1] < 1 || qs.stride[0] < h * qs.stride[1] ||
        gate.rank != 2 || gate.shape[0] < row0 + rows || gate.shape[1] != h ||
        gate.stride[1] < 1 || gate.stride[0] < h * gate.stride[1] ||
        pos.rank != 1 || pos.shape[0] < row0 + rows || pos.stride[0] < 1 ||
        cache.rank != 4 || cache.shape[0] < 1 || cache.shape[1] != 1 || cache.shape[2] != bs ||
        cache.shape[3] < n + 4 || (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 ||
        cache.stride[2] < cache.shape[3] || (cache.stride[2] % 4) != 0 ||
        cache.stride[0] < bs * cache.stride[2] || (cache.stride[0] % 4) != 0 ||
        ((uintptr_t)cache.data & 3u) != 0 ||
        bt.rank != 2 || bt.shape[0] < 1 || bt.shape[1] < 1 || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1] ||
        cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1 ||
        (out.rank == 2 && out.shape[1] > bt.shape[1] * bs))
        return R2D_NO(RAD_E_SHAPE);
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return R2D_NO(RAD_E_SHAPE);

    if (cu_part) {
        const int rc = R2D_EMIT(stream, dsa_rebase_cu_kernel, dim3(1), dim3(64), 0,
                                (const int32_t*)cu.data, (int32_t*)cu_part->data,
                                (long)cu.stride[0], (long)cu_part->stride[0],
                                (int)cu.shape[0], (int)row0);
        if (rc != RAD_OK) return rc;
    }

    DsaScoreMeta meta{};
    meta.qr = q.stride[0]; meta.qh = q.stride[1];
    meta.qsr = qs.stride[0]; meta.qsc = qs.stride[1];
    meta.gr = gate.stride[0]; meta.gc = gate.stride[1];
    meta.kp = cache.stride[0]; meta.kt = cache.stride[2];
    meta.btr = bt.stride[0]; meta.btc = bt.stride[1];
    meta.cur = cu.stride[0]; meta.pos_s = pos.stride[0];
    const long out_cols   = out.rank == 2 ? (long)out.shape[1] : (long)bt.shape[1] * bs;
    const long out_stride = out.rank == 2 ? (long)out.stride[0] : out_cols;
    meta.op = out_stride;
    meta.rows = (int)rows; meta.cols = (int)out_cols;
    meta.seqs = (int)bt.shape[0]; meta.pages = (int)cache.shape[0];
    meta.bs = (int)bs; meta.window = (int)win; meta.row0 = (int)row0;
    meta.heads = (int)h; meta.n = (int)n;
    meta.norm = 1.0f / std::sqrt((float)(h * n));

    if (h == 4 && n == 128) {
        if (rows >= 16) {
            const dim3 grid((unsigned)((rows + 7) / 8), (unsigned)((out_cols + 511) / 512));
            return R2D_EMIT(stream, dsa_token_score_h4_n128_2d_kernel, grid, dim3(128), 0,
                            (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
                            (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
                            (const int32_t*)cu.data, (float*)out.data, meta);
        }
        if (rows >= 5) {
            const dim3 grid((unsigned)((rows + 7) / 8), (unsigned)((out_cols + 255) / 256));
            return R2D_EMIT(stream, (dsa_token_score_h4_n128_dec2d_kernel<8, 2>), grid, dim3(128), 0,
                            (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
                            (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
                            (const int32_t*)cu.data, (float*)out.data, meta);
        }
        if (rows >= 2) {
            const dim3 grid((unsigned)((rows + 3) / 4), (unsigned)((out_cols + 255) / 256));
            return R2D_EMIT(stream, (dsa_token_score_h4_n128_dec2d_kernel<4, 2>), grid, dim3(128), 0,
                            (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
                            (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
                            (const int32_t*)cu.data, (float*)out.data, meta);
        }
        const unsigned gx = (unsigned)((out_cols + 127) / 128);
        const dim3 grid(gx, (unsigned)rows);
        return R2D_EMIT(stream, dsa_token_score_h4_n128_1lpk_kernel<1>, grid, dim3(128), 0,
                        (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
                        (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
                        (const int32_t*)cu.data, (float*)out.data, meta);
    }
    const uint32_t shmem = (uint32_t)(h * n);
    const dim3 grid((unsigned)((out_cols + 31) / 32), (unsigned)rows);
    return R2D_EMIT(stream, dsa_token_score_kernel, grid, dim3(128), shmem,
                    (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
                    (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
                    (const int32_t*)cu.data, (float*)out.data, meta);
}

extern "C" int64_t r2d_rad_dsa_token_select_scratch(const RadArgs* a) {
    if (!a) return 0;
    const long topk = (long)r2d_geti_or(a, "topk", 0);
    long M = (long)r2d_geti_or(a, "M", 0);
    if (M <= 0 && a->t && a->n_t > 4 && a->t[4].rank >= 2) M = (long)a->t[4].shape[0];
    if (M < 1 || topk < 1 || topk > kSelSplitMaxTopk) return 0;
    if (a->t && a->n_t >= 6) {
        if (!a->t[0].data || M > kSelSplitMaxM) return 0;
        const long bs = (long)r2d_geti_or(a, "block_size", 0);
        if (bs < 1) return 0;
        const long live_cols = (long)a->t[1].shape[1] * bs;
        const long s_cols = (a->t[0].rank == 2) ? (long)a->t[0].shape[1] : live_cols;
        const long max_rem = std::min(s_cols, live_cols);
        if (max_rem <= kSelLdsCap) return 0;
        const int S = dsa_sel_choose_splits((int)M, max_rem);
        if (S < 2) return 0;
        return (int64_t)dsa_sel_scratch_layout((int)M, S, (int)topk).total;
    }
    /* Engine Registry::scratch_size passes a->t == nullptr with bucket upper bound M.
     * Return the max across all 1 <= m <= min(M, kSelSplitMaxM) so every decode step fits. */
    const int m_cap = (int)std::min<long>(M, kSelSplitMaxM);
    size_t need = 0u;
    for (int m = 1; m <= m_cap; ++m) {
        const int S = dsa_sel_choose_splits(m, 524288L);
        if (S >= 2) {
            const size_t t = dsa_sel_scratch_layout(m, S, (int)topk).total;
            if (t > need) need = t;
        }
    }
    return (int64_t)need;
}

extern "C" int r2d_rad_dsa_token_select(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 6) return R2D_NO(RAD_E_INVAL);
    const RadTensor* scores = a->t[0].data ? &a->t[0] : nullptr;
    const RadTensor &bt = a->t[1], &pos = a->t[2], &cu = a->t[3],
                    &slots = a->t[4], &length = a->t[5];
    if ((scores && scores->dtype != RAD_F32) || bt.dtype != RAD_I32 || pos.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || slots.dtype != RAD_I32 || length.dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);

    const long topk   = (long)r2d_geti_or(a, "topk", 0);
    const long win    = (long)r2d_geti_or(a, "window", -1);
    const long bs     = (long)r2d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r2d_geti_or(a, "seqs", 0);
    const long M_t    = slots.rank >= 2 ? (long)slots.shape[0] : 0;
    const long M_b    = (long)r2d_geti_or(a, "M", M_t);
    const long M      = std::min(M_t, M_b);
    if (M_t < 1 || M_b < 1 || M < 1 || topk < 1 || win < 0 || bs < 1 || seqs_p < 1 ||
        !bt.data || !pos.data || !cu.data || !slots.data || !length.data ||
        bt.rank != 2 || bt.shape[0] < 1 || bt.shape[1] < 1 || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1] ||
        cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1 ||
        pos.rank != 1 || pos.shape[0] < M || pos.stride[0] < 1 ||
        slots.rank != 2 || slots.shape[0] < M || slots.shape[1] < topk + win ||
        slots.stride[1] != 1 || slots.stride[0] < slots.shape[1] ||
        length.rank != 1 || length.shape[0] < M || length.stride[0] < 1)
        return R2D_NO(RAD_E_SHAPE);
    const long live_cols = (long)bt.shape[1] * bs;
    if (scores) {
        if (scores->rank == 2) {
            if (scores->shape[0] < M || scores->shape[1] < 1 ||
                scores->stride[1] != 1 || scores->stride[0] < scores->shape[1])
                return R2D_NO(RAD_E_SHAPE);
        } else if (scores->rank == 1) {
            if (scores->stride[0] != 1 || (long)scores->shape[0] < M * live_cols)
                return R2D_NO(RAD_E_SHAPE);
        } else {
            return R2D_NO(RAD_E_SHAPE);
        }
    }

    const int cap = select_lds_cap();
    const int s_cols = scores ? (scores->rank == 2 ? (int)scores->shape[1] : (int)live_cols) : (int)live_cols;
    const long s_stride = scores ? (scores->rank == 2 ? (long)scores->stride[0] : live_cols) : 0L;
    const long max_rem_l = std::min<long>((long)s_cols, live_cols);
    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;

    if (scores && M <= kSelSplitMaxM && max_rem_l > kSelLdsCap && topk <= kSelSplitMaxTopk) {
        const int S = dsa_sel_choose_splits((int)M, max_rem_l);
        if (S >= 2 && a->scratch && a->scratch_bytes > 0) {
            const DsaSelScratchLayout L = dsa_sel_scratch_layout((int)M, S, (int)topk);
            if ((size_t)a->scratch_bytes >= L.total) {
                uint8_t* base = (uint8_t*)a->scratch;
                uint64_t* cand       = (uint64_t*)(base + L.cand_off);
                uint32_t* part_hist  = (uint32_t*)(base + L.hist_off);
                uint32_t* off_cand   = (uint32_t*)(base + L.off_cand_off);
                DsaSelSplitRow* rows = (DsaSelSplitRow*)(base + L.row_st_off);
                const dim3 g_sm((unsigned)S, (unsigned)M);
                const dim3 g_m((unsigned)M);
                const dim3 blk(kSelThreads);
                int rc;
                if (chain) {
                    rc = R2D_EMIT(stream, dsa_sel_split_p1_hist12<r4dchain>, g_sm, blk, 0,
                                  (const float*)scores->data, (const int32_t*)bt.data,
                                  (const int32_t*)pos.data, (const int32_t*)cu.data,
                                  part_hist, rows,
                                  (int)bt.shape[1], (int)bs, (int)win, (int)bt.shape[0], s_cols, S,
                                  s_stride, (long)bt.stride[0], (long)bt.stride[1],
                                  (long)pos.stride[0], (long)cu.stride[0]);
                    if (rc != RAD_OK) return rc;
                    rc = R2D_EMIT(stream, dsa_sel_split_p2_red12<r4dchain>, g_m, blk, 0,
                                  part_hist, off_cand, rows, (int)topk, S);
                    if (rc != RAD_OK) return rc;
                    rc = R2D_EMIT(stream, dsa_sel_split_p3_collect<r4dchain>, g_sm, blk, 0,
                                  (const float*)scores->data, (const int32_t*)bt.data,
                                  off_cand, rows, cand,
                                  (int)bt.shape[1], (int)bs, S, L.cand_stride,
                                  s_stride, (long)bt.stride[0], (long)bt.stride[1]);
                    if (rc != RAD_OK) return rc;
                    return R2D_EMIT(stream, dsa_sel_split_p4_finalize<r4dchain>, g_m, blk, 0,
                                    (const float*)scores->data, (const int32_t*)bt.data,
                                    (const int32_t*)pos.data, (const int32_t*)cu.data,
                                    cand, rows, (int32_t*)slots.data, (int32_t*)length.data,
                                    (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0],
                                    s_cols, L.cand_stride,
                                    s_stride, (long)bt.stride[0], (long)bt.stride[1],
                                    (long)slots.stride[0], (long)pos.stride[0], (long)cu.stride[0],
                                    (long)length.stride[0]);
                } else {
                    rc = R2D_EMIT(stream, dsa_sel_split_p1_hist12<R2dUnchained>, g_sm, blk, 0,
                                  (const float*)scores->data, (const int32_t*)bt.data,
                                  (const int32_t*)pos.data, (const int32_t*)cu.data,
                                  part_hist, rows,
                                  (int)bt.shape[1], (int)bs, (int)win, (int)bt.shape[0], s_cols, S,
                                  s_stride, (long)bt.stride[0], (long)bt.stride[1],
                                  (long)pos.stride[0], (long)cu.stride[0]);
                    if (rc != RAD_OK) return rc;
                    rc = R2D_EMIT(stream, dsa_sel_split_p2_red12<R2dUnchained>, g_m, blk, 0,
                                  part_hist, off_cand, rows, (int)topk, S);
                    if (rc != RAD_OK) return rc;
                    rc = R2D_EMIT(stream, dsa_sel_split_p3_collect<R2dUnchained>, g_sm, blk, 0,
                                  (const float*)scores->data, (const int32_t*)bt.data,
                                  off_cand, rows, cand,
                                  (int)bt.shape[1], (int)bs, S, L.cand_stride,
                                  s_stride, (long)bt.stride[0], (long)bt.stride[1]);
                    if (rc != RAD_OK) return rc;
                    return R2D_EMIT(stream, dsa_sel_split_p4_finalize<R2dUnchained>, g_m, blk, 0,
                                    (const float*)scores->data, (const int32_t*)bt.data,
                                    (const int32_t*)pos.data, (const int32_t*)cu.data,
                                    cand, rows, (int32_t*)slots.data, (int32_t*)length.data,
                                    (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0],
                                    s_cols, L.cand_stride,
                                    s_stride, (long)bt.stride[0], (long)bt.stride[1],
                                    (long)slots.stride[0], (long)pos.stride[0], (long)cu.stride[0],
                                    (long)length.stride[0]);
                }
            }
        }
    }

    if (scores && max_rem_l > kSelLdsCap && topk <= kSelPfCandCap) {
        return chain
            ? R2D_EMIT(stream, dsa_token_select_prefill12_kernel<r4dchain>, dim3((unsigned)M), dim3(kSelThreads), 0,
                       (const float*)scores->data,
                       (const int32_t*)bt.data, (const int32_t*)pos.data, (const int32_t*)cu.data,
                       (int32_t*)slots.data, (int32_t*)length.data,
                       (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0], s_cols,
                       s_stride,
                       (long)bt.stride[0], (long)bt.stride[1], (long)slots.stride[0],
                       (long)pos.stride[0], (long)cu.stride[0], (long)length.stride[0])
            : R2D_EMIT(stream, dsa_token_select_prefill12_kernel<R2dUnchained>, dim3((unsigned)M), dim3(kSelThreads), 0,
                       (const float*)scores->data,
                       (const int32_t*)bt.data, (const int32_t*)pos.data, (const int32_t*)cu.data,
                       (int32_t*)slots.data, (int32_t*)length.data,
                       (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0], s_cols,
                       s_stride,
                       (long)bt.stride[0], (long)bt.stride[1], (long)slots.stride[0],
                       (long)pos.stride[0], (long)cu.stride[0], (long)length.stride[0]);
    }

    const int max_rem = (int)max_rem_l;
    const int use_cap = (cap > 0 && max_rem <= cap) ? max_rem : 0;
    const uint32_t shmem = (uint32_t)use_cap * (uint32_t)sizeof(uint32_t);
    return chain
        ? R2D_EMIT(stream, dsa_token_select_kernel<r4dchain>, dim3((unsigned)M), dim3(kSelThreads), shmem,
                   scores ? (const float*)scores->data : nullptr,
                   (const int32_t*)bt.data, (const int32_t*)pos.data, (const int32_t*)cu.data,
                   (int32_t*)slots.data, (int32_t*)length.data,
                   (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0], s_cols,
                   s_stride,
                   (long)bt.stride[0], (long)bt.stride[1], (long)slots.stride[0],
                   (long)pos.stride[0], (long)cu.stride[0], (long)length.stride[0], use_cap)
        : R2D_EMIT(stream, dsa_token_select_kernel<R2dUnchained>, dim3((unsigned)M), dim3(kSelThreads), shmem,
                   scores ? (const float*)scores->data : nullptr,
                   (const int32_t*)bt.data, (const int32_t*)pos.data, (const int32_t*)cu.data,
                   (int32_t*)slots.data, (int32_t*)length.data,
                   (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0], s_cols,
                   s_stride,
                   (long)bt.stride[0], (long)bt.stride[1], (long)slots.stride[0],
                   (long)pos.stride[0], (long)cu.stride[0], (long)length.stride[0], use_cap);
}

extern "C" int64_t r2d_rad_sparse_mqa_attn_scratch(const RadArgs* a) {
    const long H = r2d_geti_or(a, "n_head", 0);
    const long D = r2d_geti_or(a, "head_dim", 0);
    if (H < 1 || D != 256) return 0;
    /* Enough for up to 64 splits at M=1 (or 64 total blocks across M*H at small M). */
    const long max_partials = std::max<long>(64L * H, 512L);
    return (int64_t)max_partials * kMqaPartStride * (int64_t)sizeof(float);
}

extern "C" int r2d_rad_sparse_mqa_attn(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R2D_NO(RAD_E_INVAL);
    const RadTensor &q = a->t[0], &kv = a->t[1], &slots = a->t[2], &len = a->t[3], &o = a->t[4];
    const long H       = (long)r2d_geti_or(a, "n_head", 0);
    const long D       = (long)r2d_geti_or(a, "head_dim", 0);
    const long max_sel = (long)r2d_geti_or(a, "max_sel", 0);
    const long bs      = (long)r2d_geti_or(a, "block_size", 0);
    const float scale  = (float)r2d_getf(a, "scale", D > 0 ? 1.0 / std::sqrt((double)D) : 0.0);

    if (!is_bf16_or_f32(q.dtype) || !is_bf16_or_f32(o.dtype) ||
        (kv.dtype != RAD_BF16 && kv.dtype != RAD_F8E4M3) ||
        slots.dtype != RAD_I32 || len.dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);
    for (int i = 0; i < 5; ++i)
        if (!a->t[i].data) return R2D_NO(RAD_E_INVAL);
    const long M = q.shape[0];
    if (H < 1 || D < 1 || D > 512 || max_sel < 1 || bs < 1 || !std::isfinite(scale) || scale <= 0.0f ||
        q.rank != 2 || M < 1 || M > 65535 || q.shape[1] != H * D ||
        o.rank != 2 || o.shape[0] != M || o.shape[1] != H * D ||
        kv.rank != 4 || kv.shape[0] < 1 || kv.shape[1] != 1 || kv.shape[2] != bs || kv.shape[3] < 2 * D ||
        slots.rank != 2 || slots.shape[0] < M || slots.shape[1] < max_sel ||
        len.rank != 1 || len.shape[0] < M)
        return R2D_NO(RAD_E_SHAPE);

    const long max_slots = kv.shape[0] * bs;
    const long n_hblk = (H + 3) / 4;
    const int q_bf16 = q.dtype == RAD_BF16 ? 1 : 0;
    const int o_bf16 = o.dtype == RAD_BF16 ? 1 : 0;
    const bool kv_fp8 = (kv.dtype == RAD_F8E4M3);

    /* Fast path for NemoChonk production shape (D=256, contiguous innermost dims). */
    if (D == 256 && q.stride[1] == 1 && o.stride[1] == 1 &&
        kv.stride[3] == 1 && slots.stride[1] == 1) {
        int n_splits = 1;
        if (a->scratch && a->scratch_bytes > 0 && max_sel >= 128 && M * n_hblk < 64) {
            const long want = (M == 1)
                ? std::min<long>(64, std::max<long>(1, (max_sel + 31) / 32))
                : std::min<long>(32, std::max<long>(1, std::min<long>(64 / (M * n_hblk),
                                                                      (max_sel + 63) / 64)));
            const long bytes_per_split = M * H * kMqaPartStride * (long)sizeof(float);
            const long fit = bytes_per_split > 0 ? (long)(a->scratch_bytes / (size_t)bytes_per_split) : 1;
            n_splits = (int)std::min(want, std::max<long>(1, fit));
        }
        if (n_splits > 1) {
            const dim3 grid((unsigned)n_hblk, (unsigned)M, (unsigned)n_splits);
            const int rc = kv_fp8
                ? R2D_EMIT(stream, (sparse_mqa_d256_kernel<true, true>), grid, dim3(128), 0,
                           q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data,
                           o.data, (float*)a->scratch,
                           (int)H, (int)max_sel, (int)bs, max_slots, scale,
                           q.stride[0], kv.stride[0], kv.stride[2],
                           slots.stride[0], len.stride[0], o.stride[0],
                           q_bf16, o_bf16, n_splits)
                : R2D_EMIT(stream, (sparse_mqa_d256_kernel<false, true>), grid, dim3(128), 0,
                           q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data,
                           o.data, (float*)a->scratch,
                           (int)H, (int)max_sel, (int)bs, max_slots, scale,
                           q.stride[0], kv.stride[0], kv.stride[2],
                           slots.stride[0], len.stride[0], o.stride[0],
                           q_bf16, o_bf16, n_splits);
            if (rc != RAD_OK) return rc;
            return R2D_EMIT(stream, sparse_mqa_reduce_d256_kernel,
                            dim3((unsigned)H, (unsigned)M), dim3(32), 0,
                            (const float*)a->scratch, o.data,
                            (int)H, n_splits, o.stride[0], o_bf16);
        }
        const dim3 grid((unsigned)n_hblk, (unsigned)M);
        return kv_fp8
            ? R2D_EMIT(stream, (sparse_mqa_d256_kernel<true, false>), grid, dim3(128), 0,
                       q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data,
                       o.data, (float*)nullptr,
                       (int)H, (int)max_sel, (int)bs, max_slots, scale,
                       q.stride[0], kv.stride[0], kv.stride[2],
                       slots.stride[0], len.stride[0], o.stride[0],
                       q_bf16, o_bf16, 1)
            : R2D_EMIT(stream, (sparse_mqa_d256_kernel<false, false>), grid, dim3(128), 0,
                       q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data,
                       o.data, (float*)nullptr,
                       (int)H, (int)max_sel, (int)bs, max_slots, scale,
                       q.stride[0], kv.stride[0], kv.stride[2],
                       slots.stride[0], len.stride[0], o.stride[0],
                       q_bf16, o_bf16, 1);
    }

    const dim3 grid((unsigned)n_hblk, (unsigned)M);

    if (D <= 64) {
        return kv_fp8
            ? R2D_EMIT(stream, (sparse_mqa_attn_kernel<2, true>), grid, dim3(128), 0,
                       q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data, o.data,
                       (int)H, (int)D, (int)max_sel, (int)bs, max_slots, scale,
                       q.stride[0], q.stride[1], kv.stride[0], kv.stride[2], kv.stride[3],
                       slots.stride[0], slots.stride[1], len.stride[0], o.stride[0], o.stride[1],
                       q_bf16, o_bf16)
            : R2D_EMIT(stream, (sparse_mqa_attn_kernel<2, false>), grid, dim3(128), 0,
                       q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data, o.data,
                       (int)H, (int)D, (int)max_sel, (int)bs, max_slots, scale,
                       q.stride[0], q.stride[1], kv.stride[0], kv.stride[2], kv.stride[3],
                       slots.stride[0], slots.stride[1], len.stride[0], o.stride[0], o.stride[1],
                       q_bf16, o_bf16);
    }
    if (D <= 256) {
        return kv_fp8
            ? R2D_EMIT(stream, (sparse_mqa_attn_kernel<8, true>), grid, dim3(128), 0,
                       q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data, o.data,
                       (int)H, (int)D, (int)max_sel, (int)bs, max_slots, scale,
                       q.stride[0], q.stride[1], kv.stride[0], kv.stride[2], kv.stride[3],
                       slots.stride[0], slots.stride[1], len.stride[0], o.stride[0], o.stride[1],
                       q_bf16, o_bf16)
            : R2D_EMIT(stream, (sparse_mqa_attn_kernel<8, false>), grid, dim3(128), 0,
                       q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data, o.data,
                       (int)H, (int)D, (int)max_sel, (int)bs, max_slots, scale,
                       q.stride[0], q.stride[1], kv.stride[0], kv.stride[2], kv.stride[3],
                       slots.stride[0], slots.stride[1], len.stride[0], o.stride[0], o.stride[1],
                       q_bf16, o_bf16);
    }
    return kv_fp8
        ? R2D_EMIT(stream, (sparse_mqa_attn_kernel<16, true>), grid, dim3(128), 0,
                   q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data, o.data,
                   (int)H, (int)D, (int)max_sel, (int)bs, max_slots, scale,
                   q.stride[0], q.stride[1], kv.stride[0], kv.stride[2], kv.stride[3],
                   slots.stride[0], slots.stride[1], len.stride[0], o.stride[0], o.stride[1],
                   q_bf16, o_bf16)
        : R2D_EMIT(stream, (sparse_mqa_attn_kernel<16, false>), grid, dim3(128), 0,
                   q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data, o.data,
                   (int)H, (int)D, (int)max_sel, (int)bs, max_slots, scale,
                   q.stride[0], q.stride[1], kv.stride[0], kv.stride[2], kv.stride[3],
                   slots.stride[0], slots.stride[1], len.stride[0], o.stride[0], o.stride[1],
                   q_bf16, o_bf16);
}
