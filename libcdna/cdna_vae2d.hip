/* cdna_vae2d.hip -- the 2-D image VAE's ops on gfx908 (MI100, Wave64): conv2d_nhwc, group_norm,
 * d2s_add and s2d_avg_add (arch/common/rad_vae2d.h; libref/ref_gen.cpp and ref_video.cpp are the
 * contracts).
 *
 * conv2d_nhwc is an implicit GEMM on the bf16 MFMA (16x16x8, exact bf16 products, f32
 * accumulation, the bias added after the product, one RTNE rounding): y[pixel][co] = sum over
 * (tap, ci) of x_virtual[pixel's tap][ci] * w[co][ci][tap]. The weight is read as PyTorch stores
 * it, [cout][cin][k][k]: a K stage covers 8 CG input channels and every tap, and for one output
 * channel that is the contiguous run w[co][c0 .. c0 + 8 CG)[0 .. k k) -- S = CG k k sixteen-byte
 * chunks. Staging into LDS deals each element to column (sub-step, channel), sub-step = (channel
 * group, tap), so both operands are [row][S x 8] in LDS and a sub-step is 8 channels of one tap:
 * one 16-byte read of an NHWC input row on the image side. No relayout hook, no im2col buffer.
 *
 * Each thread's image chunks are the same (pixel, sub-step) pairs at every stage, so the receptive
 * field arithmetic -- `up` (nearest upsampling: x[iy / up][ix / up]), `pad` (same, down, causal)
 * and the stride -- is done once per launch: a chunk is an element offset, or -1 in the padding.
 * The weights are the MFMA's A operand (rows = output channels) and the pixels its B (columns),
 * so a lane's accumulator holds four consecutive output channels of one pixel: 8-byte stores.
 * The next stage's global loads are in flight under the current stage's MFMAs.
 *
 * Anything the implicit GEMM does not take (k other than 1 or 3, cin % 8, misaligned operands)
 * runs a direct kernel: a thread an output element, f32 in libref's (kh, kw, ci) order.
 */
#include "cdna_args.h"
#include "cdna_common.h"
#include "cdna_launch.h"
#include "cdna_plugin.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>

namespace {

constexpr int kVT = 256;   /* threads a block for every kernel here */

inline unsigned blocks_for(long long n) { return (unsigned)((n + kVT - 1) / kVT); }

inline int vae_status() { return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE); }

/* A dense [H, W * c] image operand; `pitched` allows a row pitch wider than the row. */
inline bool image_of(const RadTensor* t, long long c, long long* H, long long* W, bool pitched)
{
    if (!t || t->rank != 2 || c <= 0 || t->shape[1] % c || t->stride[1] != 1 ||
        (pitched ? t->stride[0] < t->shape[1] : t->stride[0] != t->shape[1]))
        return false;
    *H = t->shape[0];
    *W = t->shape[1] / c;
    return true;
}

/* =========================================================================== conv2d_nhwc */

struct ConvGeo {
    int Hv, Wv;        /* the virtual (upsampled) input */
    int cin, cout, k, stride, up, pt, pl;
    int Wo, M;         /* output columns and pixels */
    int ldx, ldy;      /* row pitches, elements */
};

/* BM pixels x BN output channels a block of four waves laid WM x WN, each wave (BM / WM) x
 * (BN / WN) in 16 x 16 tiles. KS the kernel size (1 or 3), CG the channel groups of 8 a stage. */
template <int BM, int BN, int WM, int WN, int KS, int CG>
__global__ void __launch_bounds__(kVT)
conv_igemm_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                  const uint16_t* __restrict__ bias, uint16_t* __restrict__ y, ConvGeo g)
{
    static_assert(WM * WN == 4, "four waves");
    constexpr int KK  = KS * KS;
    constexpr int S   = CG * KK;               /* sub-steps (8 K each) a stage */
    constexpr int KC  = S * 8;
    constexpr int LP  = KC + 2;                /* odd dword pitch: conflict-light b32 fragment reads */
    constexpr int WTM = BM / WM, WTN = BN / WN;
    constexpr int TP  = WTM / 16, TC = WTN / 16;
    constexpr int NXC = (BM * S + kVT - 1) / kVT;
    constexpr int NWC = (BN * S + kVT - 1) / kVT;
    static_assert(WTM % 16 == 0 && WTN % 16 == 0, "16 x 16 tiles");

    __shared__ __align__(16) uint16_t sX[BM * LP];
    __shared__ __align__(16) uint16_t sW[BN * LP];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;
    const int r    = lane & 15, q = lane >> 4;
    const int wm   = wid / WN, wn = wid % WN;
    const int co0  = (int)blockIdx.x * BN;
    const int m0   = (int)blockIdx.y * BM;
    const int KKc  = KK * g.cin;               /* one output channel's weight row */

    /* The image chunks: element offset of channel 0 of the chunk's tap, or -1. */
    int xoff[NXC];
#pragma unroll
    for (int i = 0; i < NXC; ++i) {
        const int idx = i * kVT + tid;
        xoff[i] = -1;
        if (idx < BM * S) {
            const int p = idx / S, s = idx - (idx / S) * S;
            const int tap = s % KK, cg = s / KK;
            const int m = m0 + p;
            if (m < g.M) {
                const int oy = m / g.Wo, ox = m - (m / g.Wo) * g.Wo;
                const int iy = oy * g.stride + tap / KS - g.pt;
                const int ix = ox * g.stride + tap % KS - g.pl;
                if (iy >= 0 && iy < g.Hv && ix >= 0 && ix < g.Wv)
                    xoff[i] = (iy / g.up) * g.ldx + (ix / g.up) * g.cin + cg * 8;
            }
        }
    }
    int woff[NWC];
#pragma unroll
    for (int i = 0; i < NWC; ++i) {
        const int idx = i * kVT + tid;
        woff[i] = -1;
        if (idx < BN * S) {
            const int c = idx / S, j = idx - (idx / S) * S;
            if (co0 + c < g.cout) woff[i] = (co0 + c) * KKc + j * 8;
        }
    }

    uint4 rx[NXC], rw[NWC];
    auto gload = [&](int c0) {
#pragma unroll
        for (int i = 0; i < NXC; ++i)
            rx[i] = xoff[i] >= 0 ? *(const uint4*)(x + xoff[i] + c0) : make_uint4(0u, 0u, 0u, 0u);
        const int wc = c0 * KK;
#pragma unroll
        for (int i = 0; i < NWC; ++i)
            rw[i] = woff[i] >= 0 ? *(const uint4*)(w + woff[i] + wc) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto sstore = [&]() {
#pragma unroll
        for (int i = 0; i < NXC; ++i) {
            const int idx = i * kVT + tid;
            if (idx < BM * S) {
                const int p = idx / S, s = idx - (idx / S) * S;
                uint32_t* d = (uint32_t*)&sX[p * LP + s * 8];
                d[0] = rx[i].x; d[1] = rx[i].y; d[2] = rx[i].z; d[3] = rx[i].w;
            }
        }
#pragma unroll
        for (int i = 0; i < NWC; ++i) {
            const int idx = i * kVT + tid;
            if (idx < BN * S) {
                const int c = idx / S, j = idx - (idx / S) * S;
                if constexpr (KK == 1) {
                    uint32_t* d = (uint32_t*)&sW[c * LP + j * 8];
                    d[0] = rw[i].x; d[1] = rw[i].y; d[2] = rw[i].z; d[3] = rw[i].w;
                } else {
                    const uint32_t v[4] = { rw[i].x, rw[i].y, rw[i].z, rw[i].w };
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int el = j * 8 + e;          /* (channel, tap) in the stored row */
                        const int ci = el / KK, tap = el % KK;
                        const int col = ((ci >> 3) * KK + tap) * 8 + (ci & 7);
                        sW[c * LP + col] = (uint16_t)(v[e >> 1] >> (16 * (e & 1)));
                    }
                }
            }
        }
    };

    v4float acc[TC][TP];
#pragma unroll
    for (int a = 0; a < TC; ++a)
#pragma unroll
        for (int b = 0; b < TP; ++b) acc[a][b] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const int nst = g.cin / (8 * CG);
    gload(0);
    for (int st = 0; st < nst; ++st) {
        __syncthreads();
        sstore();
        __syncthreads();
        if (st + 1 < nst) gload((st + 1) * 8 * CG);
        const uint16_t* wb = &sW[(wn * WTN + r) * LP + 2 * q];
        const uint16_t* xb = &sX[(wm * WTM + r) * LP + 2 * q];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            uint32_t wf[TC], xf[TP];
#pragma unroll
            for (int a = 0; a < TC; ++a) wf[a] = *(const uint32_t*)(wb + a * 16 * LP + s * 8);
#pragma unroll
            for (int b = 0; b < TP; ++b) xf[b] = *(const uint32_t*)(xb + b * 16 * LP + s * 8);
#pragma unroll
            for (int a = 0; a < TC; ++a)
#pragma unroll
                for (int b = 0; b < TP; ++b)
                    acc[a][b] = mfma_bf16(__builtin_bit_cast(v2short, wf[a]),
                                          __builtin_bit_cast(v2short, xf[b]), acc[a][b]);
        }
    }

    /* A lane holds output channels co .. co + 3 (rows 4q + e) of pixel column r. */
    const bool vec = (g.cout & 3) == 0 && (g.ldy & 3) == 0;
#pragma unroll
    for (int b = 0; b < TP; ++b) {
        const int m = m0 + wm * WTM + b * 16 + r;
        if (m >= g.M) continue;
        const int oy = m / g.Wo, ox = m - (m / g.Wo) * g.Wo;
        uint16_t* yp = y + (size_t)oy * g.ldy + (size_t)ox * g.cout;
#pragma unroll
        for (int a = 0; a < TC; ++a) {
            const int co = co0 + wn * WTN + a * 16 + 4 * q;
            if (co >= g.cout) continue;
            if (vec) {
                const uint2 bb = *(const uint2*)(bias + co);
                const float o0 = acc[a][b][0] + bf16_to_f32((uint16_t)(bb.x & 0xffffu));
                const float o1 = acc[a][b][1] + bf16_to_f32((uint16_t)(bb.x >> 16));
                const float o2 = acc[a][b][2] + bf16_to_f32((uint16_t)(bb.y & 0xffffu));
                const float o3 = acc[a][b][3] + bf16_to_f32((uint16_t)(bb.y >> 16));
                *(uint2*)(yp + co) = make_uint2((uint32_t)f32_to_bf16(o0) | ((uint32_t)f32_to_bf16(o1) << 16),
                                                (uint32_t)f32_to_bf16(o2) | ((uint32_t)f32_to_bf16(o3) << 16));
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    if (co + e < g.cout)
                        yp[co + e] = f32_to_bf16(acc[a][b][e] + bf16_to_f32(bias[co + e]));
            }
        }
    }
}

/* The direct form: a thread one output element, f32 in libref's (kh, kw, ci) order. */
__global__ void __launch_bounds__(kVT)
conv_direct_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                   const uint16_t* __restrict__ bias, uint16_t* __restrict__ y, ConvGeo g,
                   long long total)
{
    const long long i = (long long)blockIdx.x * kVT + threadIdx.x;
    if (i >= total) return;
    const int co = (int)(i % g.cout);
    const long long m = i / g.cout;
    const int oy = (int)(m / g.Wo), ox = (int)(m % g.Wo);
    float acc = 0.0f;
    for (int kh = 0; kh < g.k; ++kh) {
        const int iy = oy * g.stride + kh - g.pt;
        if (iy < 0 || iy >= g.Hv) continue;
        for (int kw = 0; kw < g.k; ++kw) {
            const int ix = ox * g.stride + kw - g.pl;
            if (ix < 0 || ix >= g.Wv) continue;
            const uint16_t* xp = x + (size_t)(iy / g.up) * g.ldx + (size_t)(ix / g.up) * g.cin;
            const uint16_t* wp = w + (size_t)co * g.cin * g.k * g.k + (size_t)kh * g.k + kw;
            for (int ci = 0; ci < g.cin; ++ci)
                acc += bf16_to_f32(wp[(size_t)ci * g.k * g.k]) * bf16_to_f32(xp[ci]);
        }
    }
    y[(size_t)oy * g.ldy + (size_t)ox * g.cout + co] = f32_to_bf16(acc + bf16_to_f32(bias[co]));
}

template <int BM, int BN, int WM, int WN, int KS, int CG>
int conv_launch(const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* y,
                const ConvGeo& g, hipStream_t st)
{
    const dim3 grid((unsigned)((g.cout + BN - 1) / BN), (unsigned)((g.M + BM - 1) / BM));
    CDNA_KLAUNCH(CDNA_KNAME((conv_igemm_kernel<BM, BN, WM, WN, KS, CG>)), grid, dim3(kVT), st,
                 x, w, b, y, g);
    return vae_status();
}

/* The tile for a channel count: the widest of 192, 128 and 96 that divides cout (a 96 tile
 * takes 256 pixels in four row-stacked waves), 16 for the RGB head and the latent's 16, else
 * 64 with the last tile partly idle. */
template <int KS, int CG>
int conv_pick(const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* y,
              const ConvGeo& g, hipStream_t st)
{
    if (g.cout % 192 == 0) return conv_launch<128, 192, 2, 2, KS, CG>(x, w, b, y, g, st);
    if (g.cout % 128 == 0) return conv_launch<128, 128, 2, 2, KS, CG>(x, w, b, y, g, st);
    if (g.cout % 96 == 0)  return conv_launch<256, 96, 4, 1, KS, CG>(x, w, b, y, g, st);
    if (g.cout <= 16)      return conv_launch<256, 16, 4, 1, KS, CG>(x, w, b, y, g, st);
    return conv_launch<256, 64, 4, 1, KS, CG>(x, w, b, y, g, st);
}


}  // namespace

/* ================================================================ the plugin ABI entry points */

extern "C" int cdna_rad_conv2d_nhwc(const RadArgs* a, RadStream s)
{
    const RadTensor *x = cdna_opt(a, 0), *w = cdna_opt(a, 1), *b = cdna_opt(a, 2), *y = cdna_opt(a, 3);
    if (!x || !w || !b || !y) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || b->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    const long long cin = cdna_geti_or(a, "cin", 0), cout = cdna_geti_or(a, "cout", 0);
    const long long k = cdna_geti_or(a, "k", 0), stride = cdna_geti_or(a, "stride", 1);
    const long long up = cdna_geti_or(a, "up", 1);
    const char* pad = cdna_gets(a, "pad");
    const bool down = pad && !std::strcmp(pad, "down");
    const bool causal = pad && !std::strcmp(pad, "causal");
    if (pad && !down && !causal && std::strcmp(pad, "same")) return CDNA_NO(RAD_E_INVAL);
    if (cin <= 0 || cout <= 0 || k <= 0 || stride <= 0 || up <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long Hin = 0, Win = 0, Ho = 0, Wo = 0;
    /* x's rows may be pitched (a band's view of a whole buffer); y may be a column slice. */
    if (!image_of(x, cin, &Hin, &Win, true) || !image_of(y, cout, &Ho, &Wo, true))
        return CDNA_NO(RAD_E_SHAPE);
    const long long Hv = Hin * up, Wv = Win * up;
    const long long pt = down ? 0 : causal ? k - 1 : k / 2, pb = down ? 1 : causal ? 0 : k / 2;
    const long long pl = down ? 0 : k / 2, pr = down ? 1 : k / 2;
    if ((Hv + pt + pb - k) / stride + 1 != Ho || (Wv + pl + pr - k) / stride + 1 != Wo)
        return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(w) < cout * cin * k * k || cdna_numel(b) < cout) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_contig(w) || !cdna_contig(b)) return CDNA_NO(RAD_E_STRIDE);
    const long long M = Ho * Wo;
    /* 32-bit element offsets on both images and the weight. */
    if (M <= 0 || Hin * x->stride[0] >= (1ll << 31) || Ho * y->stride[0] >= (1ll << 31) ||
        cout * cin * k * k >= (1ll << 31))
        return CDNA_NO(RAD_E_SHAPE);

    ConvGeo g;
    g.Hv = (int)Hv; g.Wv = (int)Wv;
    g.cin = (int)cin; g.cout = (int)cout; g.k = (int)k; g.stride = (int)stride; g.up = (int)up;
    g.pt = (int)pt; g.pl = (int)pl;
    g.Wo = (int)Wo; g.M = (int)M;
    g.ldx = (int)x->stride[0]; g.ldy = (int)y->stride[0];

    hipStream_t st = (hipStream_t)s;
    const uint16_t* xp = (const uint16_t*)x->data;
    const uint16_t* wp = (const uint16_t*)w->data;
    const uint16_t* bp = (const uint16_t*)b->data;
    uint16_t* yp = (uint16_t*)y->data;
    const bool igemm = (k == 1 || k == 3) && cin % 8 == 0 && g.ldx % 8 == 0 &&
                       cdna_aligned(xp, 16) && cdna_aligned(wp, 16) &&
                       (cout % 4 || (cdna_aligned(yp, 8) && cdna_aligned(bp, 8)));
    if (!igemm) {
        const long long total = M * cout;
        CDNA_KLAUNCH(conv_direct_kernel, dim3(blocks_for(total)), dim3(kVT), st, xp, wp, bp, yp, g,
                     total);
        return vae_status();
    }
    if (k == 3) return conv_pick<3, 1>(xp, wp, bp, yp, g, st);
    if (cin % 32 == 0) return conv_pick<1, 4>(xp, wp, bp, yp, g, st);
    if (cin % 16 == 0) return conv_pick<1, 2>(xp, wp, bp, yp, g, st);
    return conv_pick<1, 1>(xp, wp, bp, yp, g, st);
}


/* ================================================================ operand shapes (RadShapeFn)
 * libref's geometry (ref_shapes.cpp): sizes read off the operands, M output pixels, eight
 * columns where M allows. */
namespace {

int64_t vgi(const RadParam* p, int n_p, const char* k, int64_t d) { return rad_param_getdim(p, n_p, k, d); }
const char* vgs(const RadParam* p, int n_p, const char* k) { return rad_param_gets(p, n_p, k, nullptr); }

uint32_t vdt(const RadParam* p, int n_p)
{
    const char* d = vgs(p, n_p, "dtype");
    if (d && !std::strcmp(d, "f32")) return (uint32_t)RAD_F32;
    if (d && !std::strcmp(d, "f16")) return (uint32_t)RAD_F16;
    return (uint32_t)RAD_BF16;
}

RadOpdDesc vopd(uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0, int64_t d3 = 0)
{
    RadOpdDesc d{};
    d.dtype = dt;
    d.fill = RAD_FILL_NORMAL;
    d.idx_const = -1;
    const int64_t e[4] = { d0, d1, d2, d3 };
    for (int i = 0; i < 4 && e[i] != 0; ++i) d.shape[d.rank++] = e[i];
    return d;
}

int vpick(RadOpdDesc* out, int operand, const RadOpdDesc* list, int n)
{
    if (!out) return RAD_E_INVAL;
    for (int i = 0; i < n; ++i)
        for (uint32_t d = 0; d < list[i].rank; ++d)
            if (list[i].shape[d] <= 0) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = list[operand];
    return RAD_OK;
}

int64_t cols_for(int64_t M, int64_t mult)
{
    for (int64_t w = 8; w >= 1; w /= 2)
        if (w % mult == 0 && M % w == 0 && (M / w) % mult == 0) return w;
    return 0;
}

}  // namespace

extern "C" int cdna_shape_conv2d_nhwc(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = vgi(p, n_p, "M", 0), cin = vgi(p, n_p, "cin", 0), cout = vgi(p, n_p, "cout", 0);
    const int64_t k = vgi(p, n_p, "k", 0), stride = vgi(p, n_p, "stride", 1), up = vgi(p, n_p, "up", 1);
    const char* pad = vgs(p, n_p, "pad");
    if (M <= 0 || cin <= 0 || cout <= 0 || k <= 0 || stride <= 0 || up <= 0) return RAD_E_UNSUPPORTED;
    const bool down = pad && !std::strcmp(pad, "down");
    const int64_t pads = down ? 1 : 2 * (k / 2);
    const int64_t Wo = cols_for(M, 1), Ho = Wo ? M / Wo : 0;
    if (!Wo) return RAD_E_UNSUPPORTED;
    const int64_t Hv = (Ho - 1) * stride + k - pads, Wv = (Wo - 1) * stride + k - pads;
    if (Hv <= 0 || Wv <= 0 || Hv % up || Wv % up) return RAD_E_UNSUPPORTED;
    if ((Hv + pads - k) / stride + 1 != Ho || (Wv + pads - k) / stride + 1 != Wo)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = vdt(p, n_p);
    const RadOpdDesc list[] = { vopd(D, Hv / up, (Wv / up) * cin), vopd(D, cout, cin, k, k),
                                vopd(D, cout), vopd(D, Ho, Wo * cout) };
    return vpick(out, operand, list, 4);
}
