/* cdna_dat_ops.hip -- DAT's (the Dual Aggregation Transformer upscaler's) ops for AMD CDNA1 (gfx908,
 * Instinct MI100, Wave64): the depthwise convolution with its GELU and gate (conv2d_dw), the
 * shifted-window attention with a position-bias table (attn_swin), the channel attention's map and
 * its application (attn_xca_map, attn_xca_apply) and the adaptive interaction's gated mix
 * (gate_mix). libref/ref_gen.cpp states each op; these follow it with f32 arithmetic and one
 * rounding to the output's dtype. Reductions run in another order (a wave or block tree, a
 * streaming softmax), so results agree with libref to rounding, not bit for bit.
 *
 * Activations are bf16; weights bf16 or f32; the channel attention's map f32.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include <cstring>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"

#pragma clang fp contract(off)

namespace {

enum : int { kDT = 256 };

__device__ __forceinline__ float ldw(const uint16_t* p, long long i) { return bf16_to_f32(p[i]); }
__device__ __forceinline__ float ldw(const float* p, long long i) { return p[i]; }

/* ================================================================== pool_rows over long windows
 * pool_rows with few, long windows (a global mean, DAT's channel gate): libgeneric's kernel walks
 * a window a thread, so a 256 x 256 tile's mean is 65536 serial loads. Here a block takes 32
 * columns of one window, 32 lanes of rows a column each summing a strided share, then a tree over
 * the lanes in LDS. The sum's order differs from libref's, so the mean agrees to rounding. */
__global__ void __launch_bounds__(1024)
pool_rows_wide_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ y, int n, int k,
                      float mult, long long x_ld, long long y_ld)
{
    __shared__ float part[32][33];
    const int cx = threadIdx.x & 31, ly = threadIdx.x >> 5;
    const int c = (int)blockIdx.x * 32 + cx;
    const int r = (int)blockIdx.y;
    float acc = 0.0f;
    if (c < n)
        for (int j = ly; j < k; j += 32)
            acc += bf16_to_f32(x[((long long)r * k + j) * x_ld + c]);
    part[ly][cx] = acc;
    __syncthreads();
    for (int w = 16; w >= 1; w >>= 1) {
        if (ly < w) part[ly][cx] += part[ly + w][cx];
        __syncthreads();
    }
    if (ly == 0 && c < n) {
        const float mean = bf16_to_f32(f32_to_bf16(part[0][cx] * (1.0f / (float)k)));
        y[(long long)r * y_ld + c] = f32_to_bf16(mean * mult);
    }
}

/* ================================================================== conv2d_dw
 * A thread an output element (pixel r, channel c): the k x k taps in libref's order (bias first,
 * then row by row), then GELU and the gate. */
template <typename TW>
__global__ __launch_bounds__(kDT) void conv2d_dw_kernel(
    const uint16_t* __restrict__ x, const TW* __restrict__ w, const TW* __restrict__ b,
    const uint16_t* __restrict__ g, uint16_t* __restrict__ y, long long total, int n, int width,
    int H, int k, int act, long long x_ld, long long g_ld, long long y_ld)
{
    const long long t = (long long)blockIdx.x * kDT + threadIdx.x;
    if (t >= total) return;
    const long long r = t / n;
    const int c = (int)(t - r * n);
    const int py = (int)(r / width), px = (int)(r - (long long)py * width), pad = k / 2;
    float acc = b ? ldw(b, c) : 0.0f;
    for (int ky = 0; ky < k; ++ky) {
        const int sy = py + ky - pad;
        if (sy < 0 || sy >= H) continue;
        for (int kx = 0; kx < k; ++kx) {
            const int sx = px + kx - pad;
            if (sx < 0 || sx >= width) continue;
            acc = __fadd_rn(acc, __fmul_rn(bf16_to_f32(x[((long long)sy * width + sx) * x_ld + c]),
                                           ldw(w, (long long)c * k * k + ky * k + kx)));
        }
    }
    if (act == 1) acc = 0.5f * acc * (1.0f + erff(acc * 0.70710678118654752f));
    if (g) acc = __fmul_rn(acc, bf16_to_f32(g[r * g_ld + c]));
    y[r * y_ld + c] = f32_to_bf16(acc);
}

/* ================================================================== attn_swin
 * A block a (window, head). The window's keys and values go to LDS as bf16 rows padded to HD (zero
 * beyond head_dim, so a row reads as HD / 8 16-byte words); the bias table's head column beside
 * them. A thread a query, a streaming softmax over the window's keys. The tokens are walked as
 * (row, column) of the window so the bias index and the shift regions come without divisions. */
template <int HD, typename TB>
__global__ __launch_bounds__(kDT) void attn_swin_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const TB* __restrict__ bias, uint16_t* __restrict__ out, int hd, int nh, int width, int H,
    int wh, int ww, int sh, int sw, float scale, long long q_ld, long long k_ld, long long v_ld,
    long long o_ld)
{
    extern __shared__ __align__(16) unsigned char swin_smem[];
    const int N = wh * ww, T = (2 * wh - 1) * (2 * ww - 1);
    uint16_t* Ks = (uint16_t*)swin_smem;
    uint16_t* Vs = Ks + (size_t)N * HD;
    float* Bs = (float*)(Vs + (size_t)N * HD);
    const int nwx = width / ww;
    const int wy = (int)blockIdx.x / nwx, wx = (int)blockIdx.x - wy * nwx;
    const int h = (int)blockIdx.y;
    const bool shifted = sh > 0 || sw > 0;
    auto row_of = [&](int t) -> long long {
        const int yr = wy * wh + t / ww, xr = wx * ww + t % ww;
        return (long long)((yr + sh) % H) * width + (xr + sw) % width;
    };
    for (int idx = threadIdx.x; idx < N * HD; idx += kDT) {
        const int t = idx / HD, e = idx - t * HD;
        uint16_t kv = 0, vv = 0;
        if (e < hd) {
            const long long r = row_of(t);
            kv = k[r * k_ld + h * hd + e];
            vv = v[r * v_ld + h * hd + e];
        }
        Ks[idx] = kv;
        Vs[idx] = vv;
    }
    for (int i = threadIdx.x; i < T; i += kDT) Bs[i] = ldw(bias, (long long)i * nh + h);
    __syncthreads();

    const int H_wh = H - wh, H_sh = H - sh, W_ww = width - ww, W_sw = width - sw;
    for (int i = threadIdx.x; i < N; i += kDT) {
        const int iy = i / ww, ix = i - iy * ww;
        const long long ri = row_of(i);
        float qv[HD], acc[HD];
#pragma unroll
        for (int e = 0; e < HD; ++e) {
            qv[e] = e < hd ? bf16_to_f32(q[ri * q_ld + h * hd + e]) : 0.0f;
            acc[e] = 0.0f;
        }
        const int yi = wy * wh + iy, xi = wx * ww + ix;
        const int regi = shifted ? (yi < H_wh ? 0 : yi < H_sh ? 1 : 2) * 3 +
                                   (xi < W_ww ? 0 : xi < W_sw ? 1 : 2) : 0;
        float m = -INFINITY, l = 0.0f;
        for (int jy = 0; jy < wh; ++jy) {
            const int yj = wy * wh + jy;
            const int ry = shifted ? (yj < H_wh ? 0 : yj < H_sh ? 1 : 2) * 3 : 0;
            const float* brow = Bs + (iy - jy + wh - 1) * (2 * ww - 1) + ix + ww - 1;
            for (int jx = 0; jx < ww; ++jx) {
                const int j = jy * ww + jx;
                const uint4* kr = (const uint4*)(Ks + (size_t)j * HD);
                float d = 0.0f;
#pragma unroll
                for (int c = 0; c < HD / 8; ++c) {
                    const uint4 wv = kr[c];
                    const uint32_t u[4] = { wv.x, wv.y, wv.z, wv.w };
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        d = __fadd_rn(d, __fmul_rn(qv[c * 8 + 2 * p], __uint_as_float(u[p] << 16)));
                        d = __fadd_rn(d, __fmul_rn(qv[c * 8 + 2 * p + 1],
                                                   __uint_as_float(u[p] & 0xffff0000u)));
                    }
                }
                float s = __fadd_rn(__fmul_rn(d, scale), brow[-jx]);
                if (shifted) {
                    const int xj = wx * ww + jx;
                    const int regj = ry + (xj < W_ww ? 0 : xj < W_sw ? 1 : 2);
                    if (regj != regi) s = __fadd_rn(s, -100.0f);
                }
                if (s > m) {
                    const float corr = expf(m - s);
                    l = __fmul_rn(l, corr);
#pragma unroll
                    for (int e = 0; e < HD; ++e) acc[e] = __fmul_rn(acc[e], corr);
                    m = s;
                }
                const float p = expf(s - m);
                l = __fadd_rn(l, p);
                const uint4* vr = (const uint4*)(Vs + (size_t)j * HD);
#pragma unroll
                for (int c = 0; c < HD / 8; ++c) {
                    const uint4 wv = vr[c];
                    const uint32_t u[4] = { wv.x, wv.y, wv.z, wv.w };
#pragma unroll
                    for (int pp = 0; pp < 4; ++pp) {
                        acc[c * 8 + 2 * pp] =
                            __fadd_rn(acc[c * 8 + 2 * pp], __fmul_rn(p, __uint_as_float(u[pp] << 16)));
                        acc[c * 8 + 2 * pp + 1] =
                            __fadd_rn(acc[c * 8 + 2 * pp + 1],
                                      __fmul_rn(p, __uint_as_float(u[pp] & 0xffff0000u)));
                    }
                }
            }
        }
        const float inv = 1.0f / l;
#pragma unroll
        for (int e = 0; e < HD; ++e)
            if (e < hd) out[ri * o_ld + h * hd + e] = f32_to_bf16(__fmul_rn(acc[e], inv));
    }
}

/* ================================================================== attn_xca_map
 * A block a (head, channel i): its threads stride over the rows, each holding q_i's square sum and
 * its products and k's square sums for the head's channels; a block reduction, then one thread
 * makes the row of the map. */
template <int HD, typename TT>
__global__ __launch_bounds__(kDT) void attn_xca_map_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const TT* __restrict__ temp,
    float* __restrict__ A, long long M, int hd, long long q_ld, long long k_ld)
{
    __shared__ float red[kDT / kWave][2 * HD + 1];
    const int ci = (int)blockIdx.x;
    const int h = ci / hd;
    float g[HD], nk[HD], nq = 0.0f;
#pragma unroll
    for (int j = 0; j < HD; ++j) { g[j] = 0.0f; nk[j] = 0.0f; }
    for (long long r = threadIdx.x; r < M; r += kDT) {
        const float qi = bf16_to_f32(q[r * q_ld + ci]);
        nq = __fadd_rn(nq, __fmul_rn(qi, qi));
        const uint16_t* kr = k + r * k_ld + (long long)h * hd;
#pragma unroll
        for (int j = 0; j < HD; ++j) {
            if (j < hd) {
                const float kj = bf16_to_f32(kr[j]);
                g[j] = __fadd_rn(g[j], __fmul_rn(qi, kj));
                nk[j] = __fadd_rn(nk[j], __fmul_rn(kj, kj));
            }
        }
    }
    const int lane = threadIdx.x & (kWave - 1), wid = threadIdx.x / kWave;
#pragma unroll
    for (int j = 0; j < HD; ++j) {
        const float a = cdna_xor_sum<64>(g[j]);
        const float b = cdna_xor_sum<64>(nk[j]);
        if (lane == 0) { red[wid][j] = a; red[wid][HD + j] = b; }
    }
    {
        const float a = cdna_xor_sum<64>(nq);
        if (lane == 0) red[wid][2 * HD] = a;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    float qs = 0.0f;
    for (int w = 0; w < kDT / kWave; ++w) qs = __fadd_rn(qs, red[w][2 * HD]);
    const float qn = fmaxf(sqrtf(qs), 1e-12f);
    const float t = ldw(temp, h);
    float s[HD];
    float mx = -INFINITY;
    for (int j = 0; j < hd; ++j) {
        float gj = 0.0f, kj = 0.0f;
        for (int w = 0; w < kDT / kWave; ++w) {
            gj = __fadd_rn(gj, red[w][j]);
            kj = __fadd_rn(kj, red[w][HD + j]);
        }
        s[j] = __fdiv_rn(__fmul_rn(t, gj), __fmul_rn(qn, fmaxf(sqrtf(kj), 1e-12f)));
        mx = fmaxf(mx, s[j]);
    }
    float sum = 0.0f;
    for (int j = 0; j < hd; ++j) { s[j] = expf(s[j] - mx); sum = __fadd_rn(sum, s[j]); }
    for (int j = 0; j < hd; ++j) A[(long long)ci * hd + j] = __fdiv_rn(s[j], sum);
}

/* ================================================================== attn_xca_apply
 * A block 64 rows, the map in LDS; a thread an output element at a time. */
enum : int { kXcaRows = 64 };
__global__ __launch_bounds__(kDT) void attn_xca_apply_kernel(
    const float* __restrict__ A, const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
    long long M, int C, int hd, long long v_ld, long long o_ld)
{
    extern __shared__ float xca_a[];
    for (int i = threadIdx.x; i < C * hd; i += kDT) xca_a[i] = A[i];
    __syncthreads();
    const long long r0 = (long long)blockIdx.x * kXcaRows;
    const long long nrow = (M - r0) < kXcaRows ? (M - r0) : kXcaRows;
    for (long long idx = threadIdx.x; idx < nrow * C; idx += kDT) {
        const long long r = r0 + idx / C;
        const int c = (int)(idx % C), h = c / hd;
        const uint16_t* vr = v + r * v_ld + (long long)h * hd;
        const float* ar = xca_a + c * hd;
        float acc = 0.0f;
        for (int j = 0; j < hd; ++j) acc = __fadd_rn(acc, __fmul_rn(ar[j], bf16_to_f32(vr[j])));
        out[r * o_ld + c] = f32_to_bf16(acc);
    }
}

/* ================================================================== gate_mix */
__global__ __launch_bounds__(kDT) void gate_mix_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ gc, const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ gr, uint16_t* __restrict__ y, long long total, int n,
    long long a_ld, long long gc_s, long long b_ld, long long gr_ld, long long y_ld)
{
    const long long t = (long long)blockIdx.x * kDT + threadIdx.x;
    if (t >= total) return;
    const long long r = t / n;
    const int c = (int)(t - r * n);
    const float v = __fadd_rn(__fmul_rn(bf16_to_f32(a[r * a_ld + c]), bf16_to_f32(gc[c * gc_s])),
                              __fmul_rn(bf16_to_f32(b[r * b_ld + c]), bf16_to_f32(gr[r * gr_ld])));
    y[r * y_ld + c] = f32_to_bf16(v);
}

/* ================================================================== host helpers */
inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE); }
inline unsigned blocks_for(long long total) { return (unsigned)((total + kDT - 1) / kDT); }
inline hipStream_t hs(RadStream s) { return (hipStream_t)(uintptr_t)s; }
inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
inline bool is_wt(const RadTensor* t) { return t && (t->dtype == RAD_BF16 || t->dtype == RAD_F32); }
inline bool rows_of(const RadTensor* t, long long n, long long* rows, long long* ld)
{
    *ld = cdna_rows_pitch(t, n, rows);
    return *ld >= 0;
}

}  // namespace

/* conv2d_dw: x, w, b?, g?, y; x, g, y bf16 (rows at their pitch), w and b bf16 or f32 (one dtype). */
extern "C" int cdna_rad_conv2d_dw(const RadArgs* a, RadStream s)
{
    if (a->n_t < 5) return CDNA_NO(RAD_E_INVAL);
    const RadTensor *x = cdna_opt(a, 0), *w = cdna_opt(a, 1), *b = cdna_opt(a, 2),
                    *g = cdna_opt(a, 3), *y = cdna_opt(a, 4);
    if (!x || !w || !y) return CDNA_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(y) || (g && !is_bf16(g)) || !is_wt(w) ||
        (b && b->dtype != w->dtype))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0), width = cdna_geti_or(a, "width", 0);
    const long long k = cdna_geti_or(a, "k", 3);
    const char* act_s = cdna_gets(a, "act");
    int act = 0;
    if (act_s && *act_s) {
        if (!std::strcmp(act_s, "gelu")) act = 1;
        else if (std::strcmp(act_s, "none") != 0) return CDNA_NO(RAD_E_SCHEMA);
    }
    if (n <= 0 || width <= 0 || k <= 0 || k % 2 == 0) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_contig(w) || (b && !cdna_contig(b))) return CDNA_NO(RAD_E_STRIDE);
    long long ry = 0, yl = 0, rx = 0, xl = 0, rg = 0, gl = 0;
    if (!rows_of(y, n, &ry, &yl) || !rows_of(x, n, &rx, &xl) || (g && !rows_of(g, n, &rg, &gl)))
        return CDNA_NO(RAD_E_STRIDE);
    if (ry <= 0 || ry % width || rx < ry || (g && rg < ry) || cdna_numel(w) < n * k * k ||
        (b && cdna_numel(b) < n))
        return CDNA_NO(RAD_E_SHAPE);
    const long long total = ry * n;
    const int H = (int)(ry / width);
#define CDNA_DW(TW)                                                                                \
    CDNA_KLAUNCH((conv2d_dw_kernel<TW>), dim3(blocks_for(total)), dim3(kDT), hs(s),                \
                 (const uint16_t*)x->data, (const TW*)w->data, b ? (const TW*)b->data : nullptr,   \
                 g ? (const uint16_t*)g->data : nullptr, (uint16_t*)y->data, total, (int)n,       \
                 (int)width, H, (int)k, act, xl, gl, yl)
    if (is_bf16(w)) CDNA_DW(uint16_t);
    else            CDNA_DW(float);
#undef CDNA_DW
    return st_of(hipGetLastError());
}

/* attn_swin: q, k, v, bias, out; q/k/v/out bf16 at their pitch, bias bf16 or f32 [T, n_head]. */
extern "C" int cdna_rad_attn_swin(const RadArgs* a, RadStream s)
{
    const RadTensor *q = cdna_opt(a, 0), *k = cdna_opt(a, 1), *v = cdna_opt(a, 2),
                    *bias = cdna_opt(a, 3), *o = cdna_opt(a, 4);
    if (!q || !k || !v || !bias || !o) return CDNA_NO(RAD_E_INVAL);
    if (!is_bf16(q) || !is_bf16(k) || !is_bf16(v) || !is_bf16(o) || !is_wt(bias))
        return CDNA_NO(RAD_E_DTYPE);
    const long long hd = cdna_geti_or(a, "head_dim", 0), nh = cdna_geti_or(a, "n_head", 0);
    const long long width = cdna_geti_or(a, "width", 0);
    const long long wh = cdna_geti_or(a, "win_h", 0), ww = cdna_geti_or(a, "win_w", 0);
    const long long sh = cdna_geti_or(a, "shift_h", 0), sw = cdna_geti_or(a, "shift_w", 0);
    const float scale = (float)cdna_getf_or(a, "scale", 1.0);
    if (hd <= 0 || hd > 64 || nh <= 0 || width <= 0 || wh <= 0 || ww <= 0 || sh < 0 || sw < 0 ||
        sh >= wh || sw >= ww)
        return CDNA_NO(RAD_E_SHAPE);
    const long long C = hd * nh;
    long long ro = 0, ol = 0, rq = 0, ql = 0, rk = 0, kl = 0, rv = 0, vl = 0;
    if (!rows_of(o, C, &ro, &ol) || !rows_of(q, C, &rq, &ql) || !rows_of(k, C, &rk, &kl) ||
        !rows_of(v, C, &rv, &vl))
        return CDNA_NO(RAD_E_STRIDE);
    if (!cdna_contig(bias)) return CDNA_NO(RAD_E_STRIDE);
    if (ro <= 0 || ro % width) return CDNA_NO(RAD_E_SHAPE);
    const long long H = ro / width;
    const long long T = (2 * wh - 1) * (2 * ww - 1);
    if (H % wh || width % ww || rq < ro || rk < ro || rv < ro || cdna_numel(bias) < T * nh)
        return CDNA_NO(RAD_E_SHAPE);
    const int HD = hd <= 32 ? 32 : 64;
    const size_t lds = (size_t)2 * wh * ww * HD * 2 + (size_t)T * 4;
    if (lds > 65536) return CDNA_NO(RAD_E_UNSUPPORTED);
    const dim3 grid((unsigned)((H / wh) * (width / ww)), (unsigned)nh);
#define CDNA_SW(HDV, TB)                                                                           \
    CDNA_KLAUNCH_SHM((attn_swin_kernel<HDV, TB>), grid, dim3(kDT), lds, hs(s),                     \
                 (const uint16_t*)q->data, (const uint16_t*)k->data, (const uint16_t*)v->data,    \
                 (const TB*)bias->data, (uint16_t*)o->data, (int)hd, (int)nh, (int)width, (int)H, \
                 (int)wh, (int)ww, (int)sh, (int)sw, scale, ql, kl, vl, ol)
    if (HD == 32) { if (is_bf16(bias)) CDNA_SW(32, uint16_t); else CDNA_SW(32, float); }
    else          { if (is_bf16(bias)) CDNA_SW(64, uint16_t); else CDNA_SW(64, float); }
#undef CDNA_SW
    return st_of(hipGetLastError());
}

/* attn_xca_map: q, k, temp, A; q/k bf16 at their pitch, temp bf16 or f32, A f32 [C, hd]. */
extern "C" int cdna_rad_attn_xca_map(const RadArgs* a, RadStream s)
{
    const RadTensor *q = cdna_opt(a, 0), *k = cdna_opt(a, 1), *temp = cdna_opt(a, 2),
                    *A = cdna_opt(a, 3);
    if (!q || !k || !temp || !A) return CDNA_NO(RAD_E_INVAL);
    if (!is_bf16(q) || !is_bf16(k) || !is_wt(temp) || A->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    const long long hd = cdna_geti_or(a, "head_dim", 0), nh = cdna_geti_or(a, "n_head", 0);
    if (hd <= 0 || hd > 64 || nh <= 0) return CDNA_NO(RAD_E_SHAPE);
    const long long C = hd * nh;
    long long rq = 0, ql = 0, rk = 0, kl = 0;
    if (!rows_of(q, C, &rq, &ql) || !rows_of(k, C, &rk, &kl)) return CDNA_NO(RAD_E_STRIDE);
    if (!cdna_contig(A) || !cdna_contig(temp)) return CDNA_NO(RAD_E_STRIDE);
    if (rq <= 0 || rk < rq || cdna_numel(temp) < nh || cdna_numel(A) < C * hd)
        return CDNA_NO(RAD_E_SHAPE);
#define CDNA_XM(HDV, TT)                                                                           \
    CDNA_KLAUNCH((attn_xca_map_kernel<HDV, TT>), dim3((unsigned)C), dim3(kDT), hs(s),             \
                 (const uint16_t*)q->data, (const uint16_t*)k->data, (const TT*)temp->data,       \
                 (float*)A->data, rq, (int)hd, ql, kl)
    if (hd <= 32) { if (is_bf16(temp)) CDNA_XM(32, uint16_t); else CDNA_XM(32, float); }
    else          { if (is_bf16(temp)) CDNA_XM(64, uint16_t); else CDNA_XM(64, float); }
#undef CDNA_XM
    return st_of(hipGetLastError());
}

/* attn_xca_apply: A, v, out; A f32 [C, hd], v/out bf16 at their pitch. */
extern "C" int cdna_rad_attn_xca_apply(const RadArgs* a, RadStream s)
{
    const RadTensor *A = cdna_opt(a, 0), *v = cdna_opt(a, 1), *o = cdna_opt(a, 2);
    if (!A || !v || !o) return CDNA_NO(RAD_E_INVAL);
    if (A->dtype != RAD_F32 || !is_bf16(v) || !is_bf16(o)) return CDNA_NO(RAD_E_DTYPE);
    const long long hd = cdna_geti_or(a, "head_dim", 0), nh = cdna_geti_or(a, "n_head", 0);
    if (hd <= 0 || nh <= 0) return CDNA_NO(RAD_E_SHAPE);
    const long long C = hd * nh;
    if (C * hd * 4 > 65536) return CDNA_NO(RAD_E_UNSUPPORTED);
    long long ro = 0, ol = 0, rv = 0, vl = 0;
    if (!rows_of(o, C, &ro, &ol) || !rows_of(v, C, &rv, &vl) || !cdna_contig(A))
        return CDNA_NO(RAD_E_STRIDE);
    if (ro <= 0 || rv < ro || cdna_numel(A) < C * hd) return CDNA_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)((ro + kXcaRows - 1) / kXcaRows));
    CDNA_KLAUNCH_SHM(attn_xca_apply_kernel, grid, dim3(kDT), (size_t)(C * hd * 4), hs(s),
                 (const float*)A->data, (const uint16_t*)v->data, (uint16_t*)o->data, ro, (int)C,
                 (int)hd, vl, ol);
    return st_of(hipGetLastError());
}

/* gate_mix: a, gc, b, gr, y; all bf16, gc one row [1, n], gr a column [M, 1] at its pitch. */
extern "C" int cdna_rad_gate_mix(const RadArgs* a, RadStream s)
{
    const RadTensor *A = cdna_opt(a, 0), *gc = cdna_opt(a, 1), *B = cdna_opt(a, 2),
                    *gr = cdna_opt(a, 3), *y = cdna_opt(a, 4);
    if (!A || !gc || !B || !gr || !y) return CDNA_NO(RAD_E_INVAL);
    if (!is_bf16(A) || !is_bf16(gc) || !is_bf16(B) || !is_bf16(gr) || !is_bf16(y))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0);
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long ry = 0, yl = 0, ra = 0, al = 0, rb = 0, bl = 0;
    if (!rows_of(y, n, &ry, &yl) || !rows_of(A, n, &ra, &al) || !rows_of(B, n, &rb, &bl))
        return CDNA_NO(RAD_E_STRIDE);
    if (gr->rank < 1 || gc->rank < 1) return CDNA_NO(RAD_E_SHAPE);
    const long long gr_ld = gr->stride[0], gc_s = gc->stride[gc->rank - 1];
    if (ry <= 0 || ra < ry || rb < ry || gr->shape[0] < ry || cdna_numel(gc) < n)
        return CDNA_NO(RAD_E_SHAPE);
    const long long total = ry * n;
    CDNA_KLAUNCH(gate_mix_kernel, dim3(blocks_for(total)), dim3(kDT), hs(s),
                 (const uint16_t*)A->data, (const uint16_t*)gc->data, (const uint16_t*)B->data,
                 (const uint16_t*)gr->data, (uint16_t*)y->data, total, (int)n, al, gc_s, bl, gr_ld,
                 yl);
    return st_of(hipGetLastError());
}

/* pool_rows (k >= 1024): x [rows k, n] and y [rows, n], bf16, row pitches honoured. */
extern "C" int cdna_rad_pool_rows_wide(const RadArgs* a, RadStream s)
{
    const RadTensor *X = cdna_opt(a, 0), *Y = cdna_opt(a, 1);
    if (!X || !Y) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Y->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0), k = cdna_geti_or(a, "k", 0);
    if (n <= 0 || k <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long Mx = 0, My = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &Mx), y_ld = cdna_rows_pitch(Y, n, &My);
    if (x_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (Mx <= 0 || Mx % k || My < Mx / k || Mx / k > 65535) return CDNA_NO(RAD_E_SHAPE);
    const float mult = (float)cdna_getf_or(a, "mult", 1.0);
    const dim3 gw((unsigned)((n + 31) / 32), (unsigned)(Mx / k));
    CDNA_KLAUNCH(pool_rows_wide_kernel, gw, dim3(1024), (hipStream_t)(uintptr_t)s,
                 (const uint16_t*)X->data, (uint16_t*)Y->data, (int)n, (int)k, mult, x_ld, y_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
