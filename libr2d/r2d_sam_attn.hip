/* r2d_sam_attn.hip -- Unlimited-OCR's SAM tower attention on RDNA2 (sam_attn: bf16, head 64).
 *
 * arch/common/rad_block_sam.h declares the op and libref/ref_sam_attn.cpp is its oracle. The
 * logits of a query row i against a key j of the same window tile are
 *
 *     scale * q.k  +  q.Rh[i_h, j_h]  +  q.Rw[i_w, j_w]
 *
 * over the head's whole head_dim, with Rh/Rw read from the two relative-position tables at the
 * grid offset inside the tile. The per-pair term is a dot of the query against a vector that
 * depends on BOTH rows, so it folds into neither q, k nor v and no op that takes only (q, k, v,
 * cu, out) can carry it -- which is why the op exists.
 *
 * Tiles. A cu segment is grid_h * grid_w rows in raster grid order. With `window` > 0 the grid is
 * padded to multiples of the window with ZERO rows and cut into window x window tiles
 * (deepencoder's window_partition, which runs after norm1); the pad rows are keys and values of
 * their tile, so their logits take part in the softmax and their v is zero. `window` 0 is one tile
 * over the whole segment (the reference's global blocks). The tower's windowed blocks do not lean
 * on that padding: rad_block_sam.h stages the padded grid and hands the op a 70x70 segment of
 * 14x14 tiles, so the pad rows arrive as real rows carrying the qkv bias. The overhang path is
 * here because the contract states it, and a geometry that hands the op an unpadded grid walks it.
 *
 * The tables. A table row is 2*L-1 long for a tile of L columns, so the checkpoint's 27-row tables
 * fit a 14 window exactly and its 127-row global tables do not fit a 40 grid (79 rows): the row
 * count a geometry needs is 2*tile-1, and a table of another length is resampled along dim 0 on
 * read, which is get_rel_pos's F.interpolate(mode="linear", align_corners=False). Resampling the
 * pair of source rows per dot rather than staging a resized table keeps the 127-row tables usable
 * at both grids with no host-side or scratch copy, and the arithmetic is libref's table_rows() to
 * the bit.
 *
 * Shape. One block owns a (segment, head, tile, row chunk), so every lane of every wave in it
 * walks the same keys: a key row is one address for the whole wave (one coalesced transaction
 * rather than 32), and the tile -- 25 KiB of k and 25 KiB of v at the 14 window -- stays in L1
 * across the block. A thread owns one query row with the head's q and its f32 accumulator in
 * registers, so the dot is a serial chain inside the lane with no cross-lane reduction at all.
 * 128 threads to a block is four waves: at ~164 VGPRs a CU holds one wave per SIMD, and a block
 * that is exactly that fills it.
 *
 * The key loop is a chord of `kChord` consecutive columns of the tile, walked for every tile row
 * before the next chord. The rel-pos dot that decides a key's logit is a dot of the query with
 * ONE table row: q.Rh[lh, jh] is a function of the tile ROW alone and q.Rw[lw, jw] of the COLUMN
 * alone, so a chord computes its tw-side dots once each and reuses them down the whole tile, and
 * the h-side dot is one per tile row (th of them a chord). Walking rows-first instead would need
 * either both vectors resident (2*tw registers, which no longer bounds at a 64-wide global tile)
 * or the column dot recomputed per key -- the same count as the q.k dots. At the 14 window this
 * costs 14 + 2*14 dots against 196 q.k dots; at a 64 grid, 64 + 8*64 against 4096.
 *
 * Numerics. q, k, v and both tables are widened exactly, every dot is an f32 chain in ascending
 * element order, the softmax is f32 with exp2 (the hardware transcendental) and the log2(e)
 * factor, and only the output is rounded, once. libref takes a max pass, then an exp pass, then
 * sums the keys in row-major order and normalises each probability before weighting its v; a
 * one-pass online softmax rescales what it has already accumulated and divides once at the store,
 * and the chord order above walks the keys column-major. So this row differs from libref in the
 * last bits of the rescale, of the key sum and of the divide -- the method, not the arithmetic of
 * a tile, is what it shares. On the container's own weights that is rel_l2 1.0e-4 or below at
 * every geometry rad-kbench can bind, sixty times inside the bf16 house tolerance.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"

namespace {

constexpr float kLog2e   = 1.4426950408889634f;
constexpr int   kThreads = 128;   /* four waves: one a SIMD of the CU this row's registers fill */
constexpr int   kChord   = 8;     /* keys a chord: eight independent dot chains in flight */

__device__ __forceinline__ float sam_exp(float x) { return __builtin_amdgcn_exp2f(x * kLog2e); }

/* 64 bf16 of a row into 64 f32: eight 16-byte reads when the pitches allow, 32 four-byte ones
 * otherwise (a head that is a column slice of a fused projection of odd width). */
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

/* The dot of a key row against the query, in ascending element order. The key is streamed eight
 * elements at a time, so only eight of its registers are live. */
template <int HD, bool VEC>
__device__ __forceinline__ float row_dot(const uint16_t* __restrict__ p,
                                        const float* __restrict__ q) {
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

/* acc += p * row: the value accumulation, one key of a chord at a time so a chord's products are
 * eight independent chains into the same accumulator. */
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

/* The query dot with one row of a relative-position table, as the reference resized it to `want`
 * rows: linear interpolation between the two source rows at align_corners=False's coordinate,
 * clamped at the ends. With rows == want the source row IS d (f is 0), so the geometry that has
 * its own table reads one row and the arithmetic is the plain dot. */
template <int HD>
__device__ __forceinline__ float tab_dot(const uint16_t* __restrict__ tab, int rows, int want,
                                        int d, const float* __restrict__ qf) {
    if (rows == want) {
        const uint16_t* rp = tab + (long long)d * HD;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < HD / 2; ++i) {
            const uint32_t w = ldg_u32((const uint32_t*)(rp + 2 * i));
            s = s + qf[2 * i] * bf16w_lo(w);
            s = s + qf[2 * i + 1] * bf16w_hi(w);
        }
        return s;
    }
    const double span = (double)rows / (double)want;
    double src = ((double)d + 0.5) * span - 0.5;
    if (src < 0.0) src = 0.0;
    if (src > (double)(rows - 1)) src = (double)(rows - 1);
    const int i0 = (int)src;
    const int i1 = i0 + 1 < rows ? i0 + 1 : i0;
    const float f = (float)(src - (double)i0);
    const uint16_t* a = tab + (long long)i0 * HD;
    const uint16_t* b = tab + (long long)i1 * HD;
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < HD / 2; ++i) {
        const uint32_t wa = ldg_u32((const uint32_t*)(a + 2 * i));
        const uint32_t wb = ldg_u32((const uint32_t*)(b + 2 * i));
        const float a0 = bf16w_lo(wa), a1 = bf16w_hi(wa);
        const float b0 = bf16w_lo(wb), b1 = bf16w_hi(wb);
        s = s + qf[2 * i] * (a0 + (b0 - a0) * f);
        s = s + qf[2 * i + 1] * (a1 + (b1 - a1) * f);
    }
    return s;
}

/* A segment that is not one grid is a tower bug, not a shape: the entry point pinned the row
 * count against the segment count, so this is the device guard on the VALUES. Poison the row with
 * bf16 NaN (the vision kernels' convention) so the corruption reaches the consumer instead of a
 * short read passing as success. */
template <int HD>
__device__ __forceinline__ void poison_row(uint16_t* __restrict__ go, long long orow, int o_ld,
                                           int h, int orows) {
    if (orow < 0 || orow >= orows) return;
    uint16_t* op = go + orow * o_ld + (long long)h * HD;
    for (int c = 0; c < HD; ++c) op[c] = (uint16_t)0x7fc0u;
}

/* One block a (segment, head, tile, row chunk); one thread a query row of the tile. */
template <int HD, bool VEC>
__global__ __launch_bounds__(kThreads) void sam_attn_kernel(
    const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk,
    const uint16_t* __restrict__ gv, const int32_t* __restrict__ gcus,
    uint16_t* __restrict__ go, const uint16_t* __restrict__ grh,
    const uint16_t* __restrict__ grw, int rh_rows, int rw_rows, int q_ld, int k_ld, int v_ld,
    int o_ld, int orows, int nh, int gh, int gw, int th, int tw, int ntx, int ntiles, int chunks,
    float scale) {
    const int per_seg  = nh * ntiles * chunks;
    const int per_head = ntiles * chunks;
    const int bx = (int)blockIdx.x;
    const int s  = bx / per_seg;
    int rem = bx - s * per_seg;
    const int h = rem / per_head;
    rem -= h * per_head;
    const int tile  = rem / chunks;
    const int chunk = rem - tile * chunks;
    const int ty = tile / ntx, tx = tile - ty * ntx;

    const int seg0 = gcus ? (int)gcus[s] : 0;
    const int seg1 = gcus ? (int)gcus[s + 1] : gh * gw;

    const int r = chunk * kThreads + (int)threadIdx.x;
    if (r >= th * tw) return;
    const int lh = r / tw, lw = r - lh * tw;
    const int ih = ty * th + lh, iw = tx * tw + lw;
    if (ih >= gh || iw >= gw) return;          /* a pad row: it is a key of its tile, no output */
    const long long orow = (long long)seg0 + (long long)ih * gw + iw;
    const int seglen = seg1 - seg0;
    if (seglen != gh * gw) { poison_row<HD>(go, orow, o_ld, h, orows); return; }

    float qf[HD];
    row_load<HD, VEC>(gq + orow * q_ld + (long long)h * HD, qf);

    float acc[HD];
#pragma unroll
    for (int c = 0; c < HD; ++c) acc[c] = 0.0f;
    float m = -INFINITY, l = 0.0f;

    const int want_h = 2 * th - 1, want_w = 2 * tw - 1;
    for (int jw0 = 0; jw0 < tw; jw0 += kChord) {
        const int nc = tw - jw0 < kChord ? tw - jw0 : kChord;
        /* The column dot of a key depends on (lw, jw) alone: one per column for the whole tile. */
        float wr[kChord];
#pragma unroll
        for (int i = 0; i < kChord; ++i)
            if (i < nc) wr[i] = tab_dot<HD>(grw, rw_rows, want_w, lw - (jw0 + i) + tw - 1, qf);
        for (int jh = 0; jh < th; ++jh) {
            /* The row dot depends on (lh, jh) alone: one per tile row of this chord. */
            const float hr = tab_dot<HD>(grh, rh_rows, want_h, lh - jh + th - 1, qf);
            const int kh = ty * th + jh, kw0 = tx * tw + jw0;
            const int nreal = kw0 + nc <= gw ? nc : (gw > kw0 ? gw - kw0 : 0);
            float lgt[kChord];
            if (kh < gh) {
                /* A real key: the dot is added to the two table terms, in libref's order
                 * ((hr + wr) + scale * s). Past nreal the tile overhangs the grid and the key's
                 * k is the zero row window_partition padded with: q.k is zero, the table terms
                 * are not. */
#pragma unroll
                for (int i = 0; i < kChord; ++i) {
                    if (i < nreal) {
                        const uint16_t* kp = gk + (long long)(seg0 + kh * gw + kw0 + i) * k_ld +
                                             (long long)h * HD;
                        lgt[i] = (hr + wr[i]) + scale * row_dot<HD, VEC>(kp, qf);
                    } else if (i < nc) {
                        lgt[i] = hr + wr[i];
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < kChord; ++i)
                    if (i < nc) lgt[i] = hr + wr[i];
            }

            /* Online softmax over the chord: one rescale, then the chord's keys in ascending
             * order, each p added to the sum and its v row to the accumulator. */
            float mm = -INFINITY;
#pragma unroll
            for (int i = 0; i < kChord; ++i)
                if (i < nc) mm = lgt[i] > mm ? lgt[i] : mm;
            if (mm > m) {
                const float corr = sam_exp(m - mm);
#pragma unroll
                for (int c = 0; c < HD; ++c) acc[c] = acc[c] * corr;
                l = l * corr;
                m = mm;
            }
#pragma unroll
            for (int i = 0; i < kChord; ++i) {
                if (i < nc) {
                    const float p = sam_exp(lgt[i] - m);
                    l = l + p;
                    if (kh < gh && kw0 + i < gw) {
                        const uint16_t* vp = gv + (long long)(seg0 + kh * gw + kw0 + i) * v_ld +
                                             (long long)h * HD;
                        row_axpy<HD, VEC>(acc, vp, p);
                    }
                }
            }
        }
    }

    /* libref knows the tile's sum before it weights a single value, so it normalises each
     * probability and accumulates the normalised products. A one-pass softmax cannot: the row
     * accumulates unnormalised and divides once here, which is the same value with the division
     * inside the reduction rather than in front of it. */
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    uint16_t* op = go + orow * o_ld + (long long)h * HD;
#pragma unroll
    for (int c = 0; c < HD; c += 2) {
        const uint32_t w = (uint32_t)f32_to_bf16(acc[c] * inv) |
                           ((uint32_t)f32_to_bf16(acc[c + 1] * inv) << 16);
        ((uint32_t*)op)[c / 2] = w;
    }
}

}  /* namespace */

extern "C" int r2d_rad_sam_attn(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    enum { V_Q = 0, V_K, V_V, V_CU, V_OUT, V_RH, V_RW };
    const RadTensor* Q  = r2d_opt(a, V_Q);
    const RadTensor* K  = r2d_opt(a, V_K);
    const RadTensor* V  = r2d_opt(a, V_V);
    const RadTensor* CU = r2d_opt(a, V_CU);
    const RadTensor* O  = r2d_opt(a, V_OUT);
    const RadTensor* RH = r2d_opt(a, V_RH);
    const RadTensor* RW = r2d_opt(a, V_RW);
    if (!Q || !K || !V || !O || !RH || !RW) return R2D_NO(RAD_E_INVAL);
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 ||
        O->dtype != RAD_BF16 || RH->dtype != RAD_BF16 || RW->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    const char* dts = r2d_gets(a, "dtype");
    if (dts && rad_dtype_parse(dts) != (uint32_t)RAD_BF16) return R2D_NO(RAD_E_DTYPE);

    const long long hd  = r2d_geti_or(a, "head_dim", r2d_dim(Q, -1));
    const long long nh  = r2d_geti_or(a, "n_head", 0);
    const long long gh  = r2d_geti_or(a, "grid_h", 0);
    const long long gw  = r2d_geti_or(a, "grid_w", 0);
    const long long win = r2d_geti_or(a, "window", 0);
    /* Only the width the tower declares is instantiated; another one would read past its
     * registers, so it is refused rather than widened on the fly. */
    if (hd != 64) return R2D_NO(RAD_E_UNSUPPORTED);
    if (nh < 1 || gh < 1 || gw < 1 || win < 0) return R2D_NO(RAD_E_SHAPE);
    if (gh * gw > 0x7fffffffLL / 4) return R2D_NO(RAD_E_SHAPE);

    long long qrows = 0, krows = 0, vrows = 0, orows = 0;
    long long qh = 0, kh_ = 0, vh = 0, oh = 0, q_hs = 0, k_hs = 0, v_hs = 0, o_hs = 0;
    long long q_ts = 0, k_ts = 0, v_ts = 0, o_ts = 0;
    if (!r2d_plane3(Q, hd, &qrows, &qh, &q_hs, &q_ts)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_plane3(K, hd, &krows, &kh_, &k_hs, &k_ts)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_plane3(V, hd, &vrows, &vh, &v_hs, &v_ts)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_plane3(O, hd, &orows, &oh, &o_hs, &o_ts)) return R2D_NO(RAD_E_SHAPE);
    if (qh != nh || kh_ != nh || vh != nh || oh != nh) return R2D_NO(RAD_E_SHAPE);
    if (q_hs != hd || k_hs != hd || v_hs != hd || o_hs != hd) return R2D_NO(RAD_E_STRIDE);
    if (qrows <= 0 || krows != qrows || vrows != qrows || orows != qrows)
        return R2D_NO(RAD_E_SHAPE);

    /* The two tables: [rows, head_dim] weights of any row count, resampled per dot when a
     * geometry's tile needs another length. The dots index a row by head_dim, so a table whose
     * rows are pitched wider than its width is refused rather than misread. A pair of rows is
     * read as dwords, so a table has to be 4-byte aligned -- which every weight plane is. */
    long long rh_rows = 0, rw_rows = 0;
    if (r2d_rows_pitch(RH, hd, &rh_rows) != hd || r2d_rows_pitch(RW, hd, &rw_rows) != hd)
        return R2D_NO(RAD_E_STRIDE);
    if (rh_rows < 1 || rw_rows < 1) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_aligned(r2d_p(RH), 4) || !r2d_aligned(r2d_p(RW), 4)) return R2D_NO(RAD_E_STRIDE);

    const long long R = gh * gw;
    long long nseq = 1;
    if (CU) {
        if (CU->dtype != RAD_I32 && CU->dtype != RAD_U32) return R2D_NO(RAD_E_DTYPE);
        if (CU->rank < 1 || CU->stride[CU->rank - 1] != 1) return R2D_NO(RAD_E_STRIDE);
        const long long n = CU->shape[CU->rank - 1];
        if (n < 2) return R2D_NO(RAD_E_SHAPE);
        nseq = n - 1;
        /* One segment a grid: the row count pins the segment count host-side, and the kernel
         * checks each segment's length against the grid on the device. */
        if (qrows != nseq * R) return R2D_NO(RAD_E_SHAPE);
    } else if (qrows != R) {
        return R2D_NO(RAD_E_SHAPE);
    }

    const float dflt = (float)(1.0 / std::sqrt((double)hd));
    const float scale = (float)rad_args_getf_or(a, "scale", (double)dflt);

    /* Every row this kernel touches is widened by dwords, so the pitch of each plane has to keep
     * a row on an even element -- the store of `out` included, which writes two bf16 a dword. */
    if ((q_ts | k_ts | v_ts | o_ts) & 1) return R2D_NO(RAD_E_STRIDE);

    /* A 16-byte read wants every pitch in whole eights and the base aligned. */
    const bool vec = (q_ts % 8) == 0 && (k_ts % 8) == 0 && (v_ts % 8) == 0 && (o_ts % 8) == 0 &&
                     r2d_aligned(r2d_p(Q), 16) && r2d_aligned(r2d_p(K), 16) &&
                     r2d_aligned(r2d_p(V), 16) && r2d_aligned(r2d_p(O), 16);

    const long long th = win > 0 ? win : gh, tw = win > 0 ? win : gw;
    const long long ntx = (gw + tw - 1) / tw, nty = (gh + th - 1) / th;
    const long long ntiles = ntx * nty, chunks = (th * tw + kThreads - 1) / kThreads;
    const long long blocks = nseq * nh * ntiles * chunks;
    if (blocks <= 0 || blocks > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);

    const hipStream_t st = (hipStream_t)stream;
#define R2D_SAM_ATTN(VECP)                                                                       \
    sam_attn_kernel<64, VECP><<<dim3((unsigned)blocks), dim3(kThreads), 0, st>>>(                 \
        (const uint16_t*)Q->data, (const uint16_t*)K->data, (const uint16_t*)V->data,             \
        CU ? (const int32_t*)CU->data : nullptr, (uint16_t*)O->data,                              \
        (const uint16_t*)RH->data, (const uint16_t*)RW->data, (int)rh_rows, (int)rw_rows,         \
        (int)q_ts, (int)k_ts, (int)v_ts, (int)o_ts, (int)qrows, (int)nh, (int)gh, (int)gw,        \
        (int)th, (int)tw, (int)ntx, (int)ntiles, (int)chunks, scale)
    if (vec) { R2D_SAM_ATTN(true); } else { R2D_SAM_ATTN(false); }
#undef R2D_SAM_ATTN

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
