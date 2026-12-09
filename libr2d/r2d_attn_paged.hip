/* r2d_attn_paged.hip -- paged attention on RDNA2 (attn_paged: bf16 query, bf16 or int8 KV cache).
 *
 * The op every decode step issues, and the one no hardware-neutral library can carry: on a card
 * without matrix cores an attention row is a wave32 kernel whose per-key work is a head_dim-wide
 * dot product followed by an online softmax, and whose cost is the KV bytes it reads.
 *
 *   q          [rows, q_heads, head_dim]      bf16, row-major, head_dim contiguous
 *   kv_cache   [blocks, kv_heads, block_size, 2 * head_dim] bf16, K at [0, hd), V at [hd, 2hd)
 *              or [blocks, kv_heads, block_size, 2 * head_dim + 4] i8: the same two halves of
 *              codes, then the f16 scales they are read at, K's first
 *   block_table[n_seq, max_blocks]            i32, a block id or -1 (unmapped)
 *   seqused    [n_seq]                        i32, each sequence's context length
 *   cu_seqlens [n_seq + 1]                    i32, optional: ragged query rows
 *   out        [rows, q_heads, head_dim]      bf16
 *
 * One wave handles one (query row, query head): the lanes split the head, EPL = head_dim / 32
 * elements each, so a key is one dword load a lane group and the dot is one wave reduction. The
 * key loop is a single pass -- running max, running sum, and the value accumulator rescaled by
 * exp(m_old - m_new) -- so each KV byte is read once, which is what a decode is bound by.
 *
 * The mask is applied as bounds, not per key: causal and window both cut a contiguous range of key
 * positions, so the loop runs over [jlo, jhi) and reads nothing it would discard.
 *
 * The int8 cache keeps that kernel: the cache form is the template parameter, so what changes is
 * how a K or V element is fetched and widened -- a bf16 shifted into an f32, or a code widened and
 * multiplied by the f16 scale its key's own row carries -- while the bounds, the online softmax,
 * the rescale and the store stay one body, instantiated per (head width, cache form). An int8 code
 * is one element, so a cache stride, which arrives in elements, and the offset the loop computes
 * from it are the same numbers here as in the bf16 form, and adding that offset to an int8 pointer
 * steps the byte it names: nothing is converted. Each key's row is head_dim K codes, head_dim V
 * codes and two f16 scales -- K's, then V's, at the end of the row (libref's kv_i8_scale) -- and
 * with a per-key scale in the rows there is no per-(sequence, head) descale to apply, so libref
 * ignores k_descale/v_descale on this cache (1.0) and so does this.
 *
 * Numerics: q and K are widened exactly (bf16 -> f32 by a shift), the dot is f32 with the lanes'
 * partial sums combined by a wave butterfly, the softmax is f32 with the reference's exp, and the
 * output is narrowed once. The reference accumulates the dot in one sequential d order and the
 * softmax in two passes; the values here differ from it in the last bits, not in the method. An
 * int8 value is its code times its key's scale in that order, as libref multiplies them, so the
 * widenings agree bit for bit and only the summation order moves.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"

namespace {

/* exp() as libref evaluates it (f32, one rounding): ex2(x * log2 e) on the device. */
__device__ __forceinline__ float attn_exp(float x) { return __builtin_amdgcn_exp2f(x * 1.4426950408889634f); }

template <int EPL>
__device__ __forceinline__ void load_bf16_row(const uint16_t* __restrict__ p, float* __restrict__ v) {
    const uint32_t* q = (const uint32_t*)p;
#pragma unroll
    for (int i = 0; i < EPL / 2; ++i) {
        const uint32_t w = ldg_u32(q + i);
        v[2 * i]     = bf16w_lo(w);
        v[2 * i + 1] = bf16w_hi(w);
    }
}

/* The cache's element, per form. A bf16 is two bytes and an int8 code one, so the same element
 * offset lands on the same key and element in both and the pointer's type is the only difference:
 * the cache's strides are elements, bytes here. */
template <bool I8> struct KvElem;
template <> struct KvElem<false> { using T = uint16_t; };
template <> struct KvElem<true>  { using T = int8_t; };

/* A key's row in elements: the K codes, the V codes, and in the int8 form the two f16 scales. */
constexpr long long kv_row_elems(long long hd, bool i8) { return 2 * hd + (i8 ? 4 : 0); }

/* One lane's EPL elements of a key's K or V, widened. `sc` is that half's scale, which the int8
 * form multiplies each code by -- libref's code * scale, in that order -- and the bf16 form has
 * none of (a bf16 is widened by a shift, exactly).
 *
 * The int8 half is read a pair of codes at a time, like the bf16 form's dword, because EPL is
 * head_dim / 32 and head 64 leaves two elements a lane: the pair is the narrowest whole load that
 * serves every head width, and a wave's pairs are one contiguous run of bytes either way. */
template <int EPL, bool I8>
__device__ __forceinline__ void load_kv_row(const void* __restrict__ p, float sc,
                                            float* __restrict__ v) {
    if constexpr (I8) {
        const uint8_t* const c = (const uint8_t*)p;
#pragma unroll
        for (int i = 0; i < EPL / 2; ++i) {
            const uint32_t w = ldg_u16((const uint16_t*)(c + 2 * i));
            v[2 * i]     = (float)(int8_t)(w & 0xffu) * sc;
            v[2 * i + 1] = (float)(int8_t)(w >> 8) * sc;
        }
    } else {
        load_bf16_row<EPL>((const uint16_t*)p, v);
    }
}

/* rows * q_heads work items, 8 waves a block. */
template <int EPL, bool I8>
__global__ __launch_bounds__(256) void attn_paged_kernel(
    const uint16_t* __restrict__ q, const typename KvElem<I8>::T* __restrict__ kv,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
    const int32_t* __restrict__ cus, uint16_t* __restrict__ out,
    int rows, int q_heads, int kv_heads, int gqa, int hd,
    int block_size, int causal, int window, float scale,
    int n_seq, int q_len, long long jcap,
    long long q_rs, long long q_hs, long long o_rs, long long o_hs,
    long long bt_rs, long long bt_cs,
    long long sb, long long sh, long long so) {
    constexpr int kEpl = EPL;
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wave = (int)threadIdx.x / kWave;
    const int unit = (int)blockIdx.x * 8 + wave;
    if (unit >= rows * q_heads) return;

    const int tok = unit / q_heads;
    const int h   = unit % q_heads;
    const int kh  = h / gqa;

    /* The owning sequence and the row's index within its query chunk. */
    int s = 0, i = 0, qlen = 0;
    if (cus) {
        /* n_seq is small (a step's sequences); a linear scan of the cu offsets is what the
         * scheduler's batches cost. */
        s = 0;
        while (s + 1 < n_seq && *(const volatile int32_t*)(cus + s + 1) <= tok) ++s;
        const int lo = *(const volatile int32_t*)(cus + s);
        const int hi = *(const volatile int32_t*)(cus + s + 1);
        i = tok - lo;
        qlen = hi - lo;
    } else {
        s = tok / (q_len > 0 ? q_len : 1);
        i = tok - s * q_len;
        qlen = q_len;
    }
    if (s >= n_seq || qlen <= 0 || i < 0 || i >= qlen) return;

    const long long ctx = (long long)*(const volatile int32_t*)(su + s);
    const long long pos = ctx - qlen + i;

    /* The visible key range, as bounds. */
    long long jlo = 0, jhi = ctx < jcap ? ctx : jcap;
    if (causal && pos + 1 < jhi) jhi = pos + 1;
    if (window > 0) {
        const long long lo = pos - window + 1;
        if (lo > jlo) jlo = lo;
        if (!causal) {
            const long long hi = pos + window;
            if (hi < jhi) jhi = hi;
        }
    }
    if (jhi <= jlo) {
        /* No visible key: the reference stores zeros. */
        uint16_t* op = out + (long long)tok * o_rs + (long long)h * o_hs + lane * kEpl;
#pragma unroll
        for (int d = 0; d < kEpl; ++d) op[d] = 0;
        return;
    }

    /* The query, widened once. */
    float qv[kEpl];
    load_bf16_row<EPL>(q + (long long)tok * q_rs + (long long)h * q_hs + lane * kEpl, qv);

    float acc[kEpl];
#pragma unroll
    for (int d = 0; d < kEpl; ++d) acc[d] = 0.0f;

    float m = -INFINITY, l = 0.0f;
    const long long bt_row = (long long)s * bt_rs;
    const long long kv_tok = (long long)kh * sh + lane * kEpl;

    for (long long j = jlo; j < jhi; ++j) {
        const int blk = *(const volatile int32_t*)(bt + bt_row + (j / block_size) * bt_cs);
        if (blk < 0) continue;
        const long long base = (long long)blk * sb + kv_tok + (j % block_size) * so;

        /* The key's own two scales, in the last four bytes of its row, K's then V's. Every lane
         * reads the same pair of addresses, so the row's start is the one this lane's codes are
         * at minus its own share of the head. */
        float ks = 1.0f, vs = 1.0f;
        if constexpr (I8) {
            const uint16_t* const sw = (const uint16_t*)(kv + (base - lane * kEpl) + 2 * hd);
            ks = f16_to_f32((uint16_t)ldg_u16(sw));
            vs = f16_to_f32((uint16_t)ldg_u16(sw + 1));
        }

        float kv_[kEpl];
        load_kv_row<EPL, I8>(kv + base, ks, kv_);
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < kEpl; ++d) dot = dot + qv[d] * kv_[d];
        dot = r2d_wave_sum(dot) * scale;

        /* Online softmax: rescale the running sum and the accumulator by exp(m - m_new). */
        const float mn = dot > m ? dot : m;
        const float a  = attn_exp(m - mn);
        l = l * a + attn_exp(dot - mn);
        m = mn;
        load_kv_row<EPL, I8>(kv + base + hd, vs, kv_);
#pragma unroll
        for (int d = 0; d < kEpl; ++d) acc[d] = acc[d] * a + attn_exp(dot - mn) * kv_[d];
    }

    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    uint16_t* op = out + (long long)tok * o_rs + (long long)h * o_hs + lane * kEpl;
#pragma unroll
    for (int d = 0; d < kEpl; d += 2) {
        const uint32_t w = (uint32_t)f32_to_bf16(acc[d] * inv) |
                           ((uint32_t)f32_to_bf16(acc[d + 1] * inv) << 16);
        ((uint32_t*)op)[d / 2] = w;
    }
}

}  /* namespace */

/* attn_paged schema: [q, kv_cache, block_table, seqused, k_descale?, v_descale?, cu_seqlens?, out].
 *
 * One body for both cache forms: `I8` decides the cache's dtype, the width of a cache row and
 * which kernel is instantiated, and every other question -- the mask's parameters, the strides,
 * the launch geometry -- is asked of the same rank of operands. */
template <bool I8>
static int attn_paged_run(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const RadTensor* Q  = r2d_opt(a, 0);
    const RadTensor* KV = r2d_opt(a, 1);
    const RadTensor* BT = r2d_opt(a, 2);
    const RadTensor* SU = r2d_opt(a, 3);
    const RadTensor* KD = r2d_opt(a, 4);
    const RadTensor* VD = r2d_opt(a, 5);
    const RadTensor* CU = r2d_opt(a, 6);
    const RadTensor* O  = r2d_opt(a, 7);
    if (!Q || !KV || !BT || !SU || !O || !Q->data || !KV->data || !BT->data || !SU->data || !O->data)
        return R2D_NO(RAD_E_INVAL);
    constexpr uint32_t kKvDt = I8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_BF16;
    if (Q->dtype != RAD_BF16 || KV->dtype != kKvDt || O->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    /* Per-(sequence, head) descales: the bf16 cache carries none. The int8 cache's scales are per
     * key, in the key's own row, so libref reads the descales as 1.0 for it rather than applying
     * them; a descale is ignored here for the same reason instead of being refused. */
    const bool des = (KD && KD->data) || (VD && VD->data);
    if (!I8 && des) return R2D_NO(RAD_E_UNSUPPORTED);

    const long long hd = r2d_geti_or(a, "head_dim", r2d_dim(Q, (int)Q->rank - 1));
    const long long gqa = r2d_geti_or(a, "gqa", 1);
    const long long causal = r2d_geti_or(a, "causal", 1);
    const long long window = r2d_geti_or(a, "window", 0);
    if (hd != 64 && hd != 128 && hd != 256) return R2D_NO(RAD_E_UNSUPPORTED);
    if (gqa < 1) return R2D_NO(RAD_E_SHAPE);

    /* q and out are [rows, q_heads, head_dim] at whatever pitches: the engine hands a step's query
     * as the buffer's own view, which carries unit extents and its row pitch. */
    long long rows = 0, q_heads = 0, q_hs = 0, q_rs = 0;
    long long orows = 0, o_heads = 0, o_hs = 0, o_rs = 0;
    if (!r2d_plane3(Q, hd, &rows, &q_heads, &q_hs, &q_rs)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_plane3(O, hd, &orows, &o_heads, &o_hs, &o_rs)) return R2D_NO(RAD_E_SHAPE);
    if (orows != rows || o_heads != q_heads || rows < 1) return R2D_NO(RAD_E_SHAPE);

    /* The cache is [blocks, kv_heads, block_size, 2 * head_dim]: K at [0, hd) of each row, V at
     * [hd, 2hd), with the element dimension contiguous. The int8 form is those four extents with
     * the two f16 scales after the codes -- four wider, and rank four exactly (libref's i8 branch).
     * Every stride here is in elements, which for that cache is one byte. */
    const int kn = (int)KV->rank;
    if (kn < 3 || q_heads % gqa != 0) return R2D_NO(RAD_E_SHAPE);
    if (I8 && (kn != 4 || KV->shape[kn - 1] != 2 * hd + 4)) return R2D_NO(RAD_E_SHAPE);
    const long long kv_heads = KV->shape[kn - 3];
    const long long block_size = KV->shape[kn - 2];
    if (block_size < 1 || kv_heads < 1 || q_heads != gqa * kv_heads) return R2D_NO(RAD_E_SHAPE);
    if (KV->shape[kn - 1] < 2 * hd || KV->stride[kn - 1] != 1) return R2D_NO(RAD_E_SHAPE);
    const long long kv_sh = KV->stride[kn - 3];
    const long long kv_so = KV->stride[kn - 2];
    long long kv_sb = kv_heads * block_size * kv_row_elems(hd, I8);
    if (kn >= 4) kv_sb = KV->stride[kn - 4];

    const long long n_seq = r2d_numel(SU);
    if (n_seq < 1) return R2D_NO(RAD_E_SHAPE);

    const long long bt_rs = BT->rank >= 2 ? BT->stride[BT->rank - 2] : 0;
    const long long bt_cs = BT->rank >= 2 ? BT->stride[BT->rank - 1] : 1;
    if (BT->rank < 2) return R2D_NO(RAD_E_SHAPE);
    const long long max_blocks = BT->shape[BT->rank - 1];
    const long long jcap = max_blocks * block_size;

    const long long q_len = (CU && CU->data) ? 0 : (rows / n_seq);
    if (!(CU && CU->data) && (q_len * n_seq != rows)) return R2D_NO(RAD_E_SHAPE);
    if (CU && CU->data && r2d_numel(CU) != n_seq + 1) return R2D_NO(RAD_E_SHAPE);

    float scale = 1.0f / std::sqrt((float)hd);
    if (const char* s = r2d_gets(a, "scale")) {
        const double d = std::strtod(s, nullptr);
        if (d > 0.0) scale = (float)d;
    } else {
        for (int i = 0; i < a->n_p; ++i)
            if (a->p[i].key && std::strcmp(a->p[i].key, "scale") == 0 && a->p[i].kind == RAD_P_F64)
                scale = (float)a->p[i].dval;
    }

    const hipStream_t st = (hipStream_t)stream;
    /* The cache operand as the form's own element type: the kernel indexes it in elements. */
    using KvT = typename KvElem<I8>::T;
#define R2D_ATTN(EPL)                                                                             \
    do {                                                                                          \
        const int units = (int)(rows * q_heads);                                                   \
        const dim3 grid((unsigned)((units + 7) / 8));                                              \
        const dim3 block(256u);                                                                    \
        attn_paged_kernel<EPL, I8><<<grid, block, 0, st>>>(                                        \
            (const uint16_t*)Q->data, (const KvT*)KV->data, (const int32_t*)BT->data,              \
            (const int32_t*)SU->data, (const int32_t*)((CU && CU->data) ? CU->data : nullptr),     \
            (uint16_t*)O->data, (int)rows, (int)q_heads, (int)kv_heads, (int)gqa, (int)hd,         \
            (int)block_size, (int)causal, (int)window, scale, (int)n_seq, (int)q_len, jcap,        \
            q_rs, q_hs, o_rs, o_hs, bt_rs, bt_cs, kv_sb, kv_sh, kv_so);                            \
    } while (0)

    if (hd == 64)       R2D_ATTN(2);
    else if (hd == 128) R2D_ATTN(4);
    else                R2D_ATTN(8);
#undef R2D_ATTN

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

/* attn_paged over the bf16 cache (rows r2d_attn_paged_h64 / h128 / h256). */
extern "C" int r2d_rad_attn_paged(const RadArgs* a, RadStream stream) {
    return attn_paged_run<false>(a, stream);
}

/* attn_paged over the int8 cache (row r2d_attn_paged_i8): a key's row is 2 * head_dim int8 codes
 * followed by the K and V f16 scales it is read at, so the inner loop widens a code where the bf16
 * form widens a bf16 and everything else -- the bounds, the online softmax, the store -- is the
 * kernel above. */
extern "C" int r2d_rad_attn_paged_i8(const RadArgs* a, RadStream stream) {
    return attn_paged_run<true>(a, stream);
}
