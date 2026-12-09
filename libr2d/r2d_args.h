/* r2d_args.h -- host+device argument, stride and dtype helpers for libr2d.
 *
 * Includes no HIP headers, so the host declaration units (r2d_rows.cpp, r2d_shapes.cpp) compile
 * without ROCm, exactly as an out-of-tree plugin against an installed prefix would.
 */
#ifndef R2D_ARGS_H
#define R2D_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static inline long long r2d_geti_or(const RadArgs* a, const char* k, long long dflt) {
    return rad_args_geti_or(a, k, dflt);
}

static inline const char* r2d_gets(const RadArgs* a, const char* k) {
    return rad_args_gets(a, k);
}

static inline const RadTensor* r2d_opt(const RadArgs* a, int i) { return rad_arg_in(a, i); }
static inline const void* r2d_p(const RadTensor* t) { return t ? t->data : nullptr; }
static inline void* r2d_wp(const RadTensor* t) { return t ? t->data : nullptr; }
static inline long long r2d_dim(const RadTensor* t, int i) {
    if (!t || i < 0 || (uint32_t)i >= t->rank) return 0;
    return t->shape[i];
}
static inline long long r2d_numel(const RadTensor* t) { return rad_tensor_numel(t); }

static inline int r2d_is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }

/* The row pitch of a [rows, n] operand, or -1 when the operand is not a plain row-major array of
 * that width. Same contract as the other device libraries: a tensor whose last dimension is
 * contiguous reports the stride above it, and a 1-D tensor reports its own width. */
static inline long long r2d_row_pitch(const RadTensor* t) {
    if (!t || t->rank == 0) return -1;
    if (t->rank == 1) return 1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[0];
}

static inline long long r2d_rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->rank >= 2 ? t->stride[t->rank - 2] : n;
    }
    if (rad_tensor_is_contiguous(t)) return n;
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    return trail == n ? r2d_row_pitch(t) : -1;
}

/* The same question for an operand that is a *column view* of a wider plane: the last extent is
 * exactly `n`, elements are contiguous, and every extent above it is uniformly spaced, so
 * [tokens, heads, n] flattens to tokens * heads rows at the head's pitch. That is the gate of a
 * gated attention, which is the second half of a [q|gate] projection: one row per (token, head) at
 * twice the head's width. A tensor that is contiguous falls back to a pitch of `n`, since a
 * [tokens, heads * n] plane is the same bytes with rows of one head. Returns the pitch, or -1 when
 * the rows are not evenly spaced (an outer axis was sliced too, so a row would read the next head's
 * values). */
static inline long long r2d_pitch_rows(const RadTensor* t, long long n) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    if (t->shape[t->rank - 1] != n) return rad_tensor_is_contiguous(t) ? n : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return n;
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

/* ================================================================== dense operand views
 *
 * The GDN and dense-attention kernels index (token, head, element) arithmetically, so an operand
 * they read has to be dense in that order: element stride 1, head stride `width`, token stride
 * heads * width. These helpers check exactly that and return the extents, which refuses an exotic
 * layout instead of reading it at the wrong offsets. Leading unit extents are dropped, so a
 * [1, T, H, D] view of the same memory is accepted.
 */

/* [tokens, heads, width], also accepted flattened as [tokens, heads * width]. Only padding above
 * three extents is dropped: a leading 1 there is a batch of one, while a leading 1 *of* the three
 * is a single token with `heads` heads, and the two read the same bytes differently. */
static inline int r2d_view3(const RadTensor* t, long long width, long long* tokens,
                            long long* heads) {
    if (!t || t->rank < 1 || width <= 0) return 0;
    int r0 = 0;
    while ((int)t->rank - r0 > 3 && t->shape[r0] == 1) ++r0;
    const int rk = (int)t->rank - r0;
    const long long n = t->shape[r0];
    if (n <= 0) return 0;
    if (rk == 1) {
        if (t->stride[r0] != 1 || n % width != 0) return 0;
        *tokens = 1;
        *heads  = n / width;
        return *heads > 0;
    }
    if (rk == 2) {
        const long long w = t->shape[r0 + 1];
        if (w <= 0 || w % width != 0 || t->stride[r0 + 1] != 1 || t->stride[r0] != w) return 0;
        *tokens = n;
        *heads  = w / width;
        return 1;
    }
    if (rk != 3) return 0;
    const long long h = t->shape[r0 + 1];
    if (h <= 0 || t->shape[r0 + 2] != width) return 0;
    if (t->stride[r0 + 2] != 1 || t->stride[r0 + 1] != width || t->stride[r0] != h * width)
        return 0;
    *tokens = n;
    *heads  = h;
    return 1;
}

/* [tokens, width] (a per-token scalar series: beta, the gate), also accepted as one row. */
static inline int r2d_view2(const RadTensor* t, long long* tokens, long long* width) {
    if (!t || t->rank < 1) return 0;
    int r0 = 0;
    while (r0 < (int)t->rank - 1 && t->shape[r0] == 1) ++r0;
    const int rk = (int)t->rank - r0;
    if (rk == 1) {
        if (t->stride[r0] != 1 || t->shape[r0] <= 0) return 0;
        *tokens = 1;
        *width  = t->shape[r0];
        return 1;
    }
    if (rk != 2) return 0;
    const long long n = t->shape[r0], w = t->shape[r0 + 1];
    if (n <= 0 || w <= 0 || t->stride[r0 + 1] != 1 || t->stride[r0] != w) return 0;
    *tokens = n;
    *width  = w;
    return 1;
}

/* [tokens, heads, width] at whatever pitches: element stride 1 and the last extent exactly
 * `width`, which is what a kernel indexing (token, head, element) needs; the head and token
 * pitches come back as declared, so a head that is a column slice of a fused projection is
 * accepted. A flattened [tokens, heads * width] is the same bytes with a head pitch of `width`. */
static inline int r2d_plane3(const RadTensor* t, long long width, long long* tokens,
                             long long* heads, long long* hstride, long long* tstride) {
    if (!t || t->rank < 1 || width <= 0) return 0;
    int r0 = 0;
    while ((int)t->rank - r0 > 3 && t->shape[r0] == 1) ++r0;
    const int rk = (int)t->rank - r0;
    const int last = (int)t->rank - 1;
    if (rk == 1) {
        const long long w = t->shape[last];
        if (w <= 0 || w % width != 0 || t->stride[last] != 1) return 0;
        *tokens  = 1;
        *heads   = w / width;
        *hstride = width;
        *tstride = 0;
        return 1;
    }
    if (rk == 2) {
        const long long w = t->shape[last];
        if (w <= 0 || w % width != 0 || t->stride[last] != 1) return 0;
        if (t->shape[r0] <= 0) return 0;
        *tokens  = t->shape[r0];
        *heads   = w / width;
        *hstride = width;
        *tstride = t->stride[r0];
        return 1;
    }
    if (rk != 3) return 0;
    if (t->shape[last] != width || t->stride[last] != 1) return 0;
    if (t->shape[r0] <= 0 || t->shape[r0 + 1] <= 0) return 0;
    *tokens  = t->shape[r0];
    *heads   = t->shape[r0 + 1];
    *hstride = t->stride[r0 + 1];
    *tstride = t->stride[r0];
    return 1;
}

/* [tokens, width] at whatever row pitch (the gated delta net reads its decay and beta as columns
 * of a fused projection). */
static inline int r2d_pitch2(const RadTensor* t, long long* tokens, long long* width,
                             long long* pitch) {
    if (!t || t->rank < 1) return 0;
    int r0 = 0;
    while (r0 < (int)t->rank - 1 && t->shape[r0] == 1) ++r0;
    const int rk = (int)t->rank - r0;
    const int last = (int)t->rank - 1;
    if (rk == 1) {
        if (t->shape[last] <= 0 || t->stride[last] != 1) return 0;
        *tokens = 1;
        *width  = t->shape[last];
        *pitch  = 0;
        return 1;
    }
    if (rk != 2) return 0;
    if (t->shape[r0] <= 0 || t->shape[last] <= 0 || t->stride[last] != 1) return 0;
    *tokens = t->shape[r0];
    *width  = t->shape[last];
    *pitch  = t->stride[r0];
    return 1;
}

/* The recurrent state, [N, heads, head_v, head_k] at its own slot and head strides (a pool may
 * pad either). A per-sequence slot is meaningless when the batch is one sequence, so the
 * rank-3 / rank-2 spellings of that case are accepted with a zero slot stride. */
static inline int r2d_state_strides(const RadTensor* t, long long K, long long N, long long H,
                                    long long* slot, long long* head) {
    if (!t || t->rank < 2) return 0;
    int r0 = 0;
    while (r0 < (int)t->rank - 1 && t->shape[r0] == 1) ++r0;
    const int rk = (int)t->rank - r0;
    if (t->stride[t->rank - 1] != 1 || t->stride[t->rank - 2] != K) return 0;
    if (rk >= 4) {
        if (t->shape[r0] < N || t->shape[r0 + 1] < H || t->shape[r0 + 2] <= 0) return 0;
        *slot = t->stride[r0];
        *head = t->stride[r0 + 1];
        return 1;
    }
    if (N != 1) return 0;
    *slot = 0;
    if (rk == 3) {
        if (t->shape[r0] < H) return 0;
        *head = t->stride[r0];
        return 1;
    }
    if (H != 1) return 0;
    *head = 0;
    return 1;
}

static inline int r2d_aligned(const void* p, unsigned bytes) {
    return p ? (((uintptr_t)p & (uintptr_t)(bytes - 1)) == 0) : 1;
}

static inline int r2d_trace_on(void) {
    static int on = -1;
    if (on < 0) { const char* e = std::getenv("RAD_R2D_TRACE"); on = (e && *e && *e != '0'); }
    return on;
}
static inline int r2d_refused(int code, const char* file, int line) {
    if (r2d_trace_on()) std::fprintf(stderr, "[r2d] %s:%d refused -> %d\n", file, line, code);
    return code;
}
#define R2D_NO(code) r2d_refused((code), __FILE__, __LINE__)

enum { R2D_GEMM_NOPERAND = 3 };

#endif /* R2D_ARGS_H */
