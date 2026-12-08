/* cdna_args.h -- RadArgs helpers for libcdna's RadLaunchFn shims.
 *
 * Host-only and inline, included by the .hip shims and by cdna_shapes.cpp.
 */
#ifndef CDNA_ARGS_H
#define CDNA_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__GNUC__)
#define CDNA_UNUSED __attribute__((unused))
#else
#define CDNA_UNUSED
#endif

static inline int cdna_no(int code, const char* fn, int line)
{
    if (getenv("CDNA_NO_TRACE")) fprintf(stderr, "cdna_no %d at %s:%d\n", code, fn, line);
    return code;
}
#define CDNA_NO(code) cdna_no((code), __func__, __LINE__)

static inline long long cdna_geti_or(const RadArgs* a, const char* key, long long def)
{
    return rad_args_geti_or(a, key, def);
}

static inline int cdna_getf(const RadArgs* a, const char* key, double* out)
{
    if (!a || !key) return 0;
    for (int i = 0; i < a->n_p; ++i) {
        if (!a->p[i].key || std::strcmp(a->p[i].key, key) != 0) continue;
        if (a->p[i].kind == RAD_P_F64) { if (out) *out = a->p[i].dval; return 1; }
        if (a->p[i].kind == RAD_P_INT) { if (out) *out = (double)a->p[i].ival; return 1; }
        return 0;
    }
    return 0;
}

static inline double cdna_getf_or(const RadArgs* a, const char* key, double def)
{
    double v = 0.0;
    return cdna_getf(a, key, &v) ? v : def;
}

static inline const char* cdna_gets(const RadArgs* a, const char* key)
{
    return rad_args_gets(a, key);
}

static inline const RadTensor* cdna_opt(const RadArgs* a, int idx)
{
    return rad_arg_in(a, idx);
}

static inline void* cdna_p(const RadTensor* t)
{
    return t ? t->data : nullptr;
}

static inline long cdna_addr(const RadTensor* t)
{
    return (long)(uintptr_t)cdna_p(t);
}

static inline bool cdna_aligned(const void* p, uintptr_t align)
{
    return (((uintptr_t)p) & (align - 1)) == 0;
}

static inline long long cdna_numel(const RadTensor* t)
{
    return rad_tensor_numel(t);
}

static inline long long cdna_dim(const RadTensor* t, int d)
{
    return (t && d >= 0 && (uint32_t)d < t->rank) ? (long long)t->shape[d] : 1;
}

static inline bool cdna_contig(const RadTensor* t)
{
    return rad_tensor_is_contiguous(t) != 0;
}

static inline long long cdna_row_pitch(const RadTensor* t)
{
    if (!t || t->rank == 0) return -1;
    if (t->rank == 1) return 1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[0];
}

static inline long long cdna_rows_pitch(const RadTensor* t, long long n, long long* out_rows)
{
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel % n) return -1;
    if (out_rows) *out_rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->rank >= 2 ? t->stride[t->rank - 2] : n;
    }
    if (rad_tensor_is_contiguous(t)) return n;
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    return trail == n ? cdna_row_pitch(t) : -1;
}

static inline bool cdna_head_rows(const RadTensor* t, long long head_dim, long long* n_tok,
                                  long long* n_head, long long* ld)
{
    if (!t || t->rank < 2 || head_dim <= 0) return false;
    long long width = 1;
    for (uint32_t i = 1; i < t->rank; ++i) width *= t->shape[i];
    if (width % head_dim) return false;
    *n_head = width / head_dim;
    *ld = cdna_rows_pitch(t, width, n_tok);
    return *ld >= 0;
}

enum { Q_A = 0, Q_ASCALE = 1, Q_B = 2, Q_BSCALE = 3, Q_Y = 4, Q_ASUM = 5, Q_BREF = 6 };

struct GemmOps {
    const RadTensor *a, *ascale, *b, *bscale, *y, *asum, *bref;
    long long M, N, K, group;
    long long lda, ldc;
};

CDNA_UNUSED static int gemm_ops(const RadArgs* a, GemmOps* g, int a_is_i8, int allow_pitched = 0)
{
    if (a->n_t < 5) return CDNA_NO(RAD_E_INVAL);
    g->a      = cdna_opt(a, Q_A);
    g->ascale = cdna_opt(a, Q_ASCALE);
    g->b      = cdna_opt(a, Q_B);
    g->bscale = cdna_opt(a, Q_BSCALE);
    g->y      = cdna_opt(a, Q_Y);
    g->asum   = cdna_opt(a, Q_ASUM);
    g->bref   = cdna_opt(a, Q_BREF);
    if (!g->a || !g->b || !g->bscale || !g->y) return CDNA_NO(RAD_E_INVAL);
    if (a_is_i8 && !g->ascale) return CDNA_NO(RAD_E_INVAL);

    g->N     = cdna_geti_or(a, "N", 0);
    g->K     = cdna_geti_or(a, "K", 0);
    g->group = cdna_geti_or(a, "group", 128);
    if (g->N <= 0 || g->K <= 0) return CDNA_NO(RAD_E_SHAPE);

    if (allow_pitched) {
        g->lda = cdna_rows_pitch(g->a, g->K, &g->M);
        long long my = 0;
        g->ldc = cdna_rows_pitch(g->y, g->N, &my);
        if (g->lda < 0 || g->ldc < 0) return CDNA_NO(RAD_E_STRIDE);
        if (g->M <= 0 || my < g->M) return CDNA_NO(RAD_E_SHAPE);
        if (!cdna_contig(g->b) || !cdna_contig(g->bscale)) return CDNA_NO(RAD_E_STRIDE);
        if (g->ascale && !cdna_contig(g->ascale)) return CDNA_NO(RAD_E_STRIDE);
    } else {
        if (!cdna_contig(g->a) || !cdna_contig(g->b) || !cdna_contig(g->bscale) || !cdna_contig(g->y))
            return CDNA_NO(RAD_E_STRIDE);
        if (g->ascale && !cdna_contig(g->ascale)) return CDNA_NO(RAD_E_STRIDE);
        if (cdna_dim(g->a, (int)g->a->rank - 1) != g->K) return CDNA_NO(RAD_E_SHAPE);
        if (cdna_dim(g->y, (int)g->y->rank - 1) != g->N) return CDNA_NO(RAD_E_SHAPE);
        g->M = cdna_numel(g->a) / g->K;
        if (g->M <= 0 || cdna_numel(g->y) != g->M * g->N) return CDNA_NO(RAD_E_SHAPE);
        g->lda = g->K;
        g->ldc = g->N;
    }

    if (g->y->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (a_is_i8) {
        if (g->a->dtype != RAD_I8 || g->ascale->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
        if (cdna_numel(g->ascale) < g->M) return CDNA_NO(RAD_E_SHAPE);
    } else {
        if (g->a->dtype != RAD_F16 && g->a->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    }
    return RAD_OK;
}

#endif /* CDNA_ARGS_H */
