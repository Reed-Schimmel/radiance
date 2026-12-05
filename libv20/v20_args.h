/* v20_args.h -- pure host+device argument, stride, and dtype helpers for libv20.
 *
 * Includes no HIP headers, so host declaration units (v20_rows.cpp, v20_shapes.cpp) compile
 * cleanly without ROCm.
 */
#ifndef V20_ARGS_H
#define V20_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static inline int v20_geti(const RadArgs* a, const char* k, long long* out) {
    return rad_args_geti(a, k, out);
}

static inline long long v20_geti_or(const RadArgs* a, const char* k, long long dflt) {
    return rad_args_geti_or(a, k, dflt);
}

static inline const char* v20_gets(const RadArgs* a, const char* k) {
    return rad_args_gets(a, k);
}

static inline double v20_getf(const RadArgs* a, const char* k, double dflt) {
    if (!a || !k) return dflt;
    for (int i = 0; i < a->n_p; ++i) {
        if (!a->p[i].key || std::strcmp(a->p[i].key, k) != 0) continue;
        if (a->p[i].kind == RAD_P_F64) return a->p[i].dval;
        if (a->p[i].kind == RAD_P_INT) return (double)a->p[i].ival;
        if (a->p[i].kind == RAD_P_STR && a->p[i].sval && a->p[i].sval[0]) {
            char* end = nullptr;
            const double v = std::strtod(a->p[i].sval, &end);
            return (end && end != a->p[i].sval) ? v : dflt;
        }
        return dflt;
    }
    return dflt;
}

static inline long long v20_pgeti_or(const RadParam* p, int n_p, const char* k, long long dflt) {
    return rad_param_geti(p, n_p, k, dflt);
}

static inline const char* v20_pgets(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

static inline const RadTensor* v20_opt(const RadArgs* a, int i) { return rad_arg_in(a, i); }
static inline bool v20_has(const RadTensor* t) { return t && t->data; }
static inline const void* v20_p(const RadTensor* t) { return t ? t->data : nullptr; }
static inline void* v20_wp(const RadTensor* t) { return t ? t->data : nullptr; }
static inline long long v20_dim(const RadTensor* t, int i) {
    if (!t || i < 0 || (uint32_t)i >= t->rank) return 0;
    return t->shape[i];
}
static inline long long v20_stride(const RadTensor* t, int i) {
    if (!t || i < 0 || (uint32_t)i >= t->rank) return 0;
    return t->stride[i];
}
static inline long long v20_numel(const RadTensor* t) { return rad_tensor_numel(t); }
static inline int v20_contig(const RadTensor* t) { return rad_tensor_is_contiguous(t); }

static inline int v20_rows_of(const RadTensor* t, long long* M, long long* K) {
    if (!t || t->rank < 1) return RAD_E_SHAPE;
    *K = t->shape[t->rank - 1];
    *M = 1;
    for (uint32_t i = 0; i + 1 < t->rank; ++i) *M *= t->shape[i];
    return (*M >= 1 && *K >= 1) ? RAD_OK : RAD_E_SHAPE;
}

static inline long long v20_row_pitch(const RadTensor* t) {
    if (!t || t->rank == 0) return -1;
    if (t->rank == 1) return 1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[0];
}

static inline long long v20_rows_pitch(const RadTensor* t, long long n, long long* rows) {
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
    return trail == n ? v20_row_pitch(t) : -1;
}

static inline bool v20_head_rows(const RadTensor* t, long long head_dim, long long* n_tok,
                                 long long* n_head, long long* ld) {
    long long width = 1;
    for (uint32_t i = 1; i < t->rank; ++i) width *= t->shape[i];
    if (t->rank < 2 || width % head_dim) return false;
    *n_head = width / head_dim;
    *ld = v20_rows_pitch(t, width, n_tok);
    return *ld >= 0;
}

static inline int v20_aligned(const void* p, unsigned bytes) {
    return p ? (((uintptr_t)p & (uintptr_t)(bytes - 1)) == 0) : 1;
}

static inline int v20_trace_on(void) {
    static int on = -1;
    if (on < 0) { const char* e = std::getenv("RAD_V20_TRACE"); on = (e && *e && *e != '0'); }
    return on;
}
static inline int v20_refused(int code, const char* file, int line) {
    if (v20_trace_on()) std::fprintf(stderr, "[v20] %s:%d refused -> %d\n", file, line, code);
    return code;
}
#define V20_NO(code) v20_refused((code), __FILE__, __LINE__)

static inline int v20_is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
static inline int v20_is_f16(const RadTensor* t)  { return t && t->dtype == RAD_F16; }
static inline int v20_is_f32(const RadTensor* t)  { return t && t->dtype == RAD_F32; }
static inline int v20_is_i32(const RadTensor* t)  { return t && t->dtype == RAD_I32; }
static inline int v20_is_i8(const RadTensor* t)   { return t && t->dtype == RAD_I8; }
static inline int v20_is_u8(const RadTensor* t)   { return t && t->dtype == RAD_U8; }

enum {
    V20_WAVE = 64,
    V20_ACT_GROUP = 128,
    V20_KV_BLOCK = 16,
    V20_GEMM_Q_NOPERAND = 7
};

#endif /* V20_ARGS_H */
