#pragma once
// r2d_ar_wres.h: per-word arithmetic of the two-rank exact all-reduce fused with NemoChonk's
// wide-residual write port (wres_write) and optional local bf16 branch sum (u + u2).
//
// Matches r2d_nemochonk_elem_bf16.hip's wres_write_kernel and add_bf16 bit-for-bit:
//   - optional u2: u_local = rne(bf(u) + bf(u2)) before the all-reduce push
//   - beta_k  = rnd(2.0f * sigm(wl[k]))
//   - gamma_k = rnd(1.0f - max_forget * sigm(-rl[k]))
//   - s_k     = rne(rnd(bf(s_k) * gamma_k) + bf(U) * beta_k)
//
// A word is eight consecutive bf16 elements of one row. `n` and `sld` are multiples of 8, so a
// word never straddles a row or stream boundary.
#include <hip/hip_runtime.h>
#include "r2d_common.h"

#define R2D_ARWRES_MAX 8

struct R2dArWresCoeff {
  float beta[R2D_ARWRES_MAX];
  float gamma[R2D_ARWRES_MAX];
};

struct R2dArWresCoeff3 {
  float g0, b0, g1, b1, g2, b2;
};

struct R2dArWresPre {
  int4 h[R2D_ARWRES_MAX];
};

__device__ __forceinline__ unsigned short arw_rne(float f) {
  return (unsigned short)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float arw_bf(unsigned short h) { return bf16_to_f32(h); }
__device__ __forceinline__ float arw_rnd(float f) { return arw_bf(arw_rne(f)); }
__device__ __forceinline__ float arw_sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float arw_coef_at(const void* p, int is_bf16, long st, int k) {
  return is_bf16 ? arw_bf(((const unsigned short*)p)[(long)k * st])
                 : ((const float*)p)[(long)k * st];
}

__device__ __forceinline__ void r2d_ar_wres_load_coeffs(
    const void* __restrict__ wl, const void* __restrict__ rl, int ns, int wbf16, long wst,
    int rbf16, long rst, float mf, R2dArWresCoeff& c) {
#pragma unroll
  for (int k = 0; k < R2D_ARWRES_MAX; ++k) {
    if (k < ns) {
      c.beta[k] = arw_rnd(2.0f * arw_sigm(arw_coef_at(wl, wbf16, wst, k)));
      const float fg = mf * arw_sigm(-arw_coef_at(rl, rbf16, rst, k));
      c.gamma[k] = arw_rnd(1.0f - fg);
    } else {
      c.beta[k] = 0.0f;
      c.gamma[k] = 0.0f;
    }
  }
}

// Exact bf16 RTNE sum of two int4 words (8 bf16 elements).
__device__ __forceinline__ int4 r2d_ar_wres_add_word(int4 a, int4 b) {
  const uint32_t wa[4] = { (uint32_t)a.x, (uint32_t)a.y, (uint32_t)a.z, (uint32_t)a.w };
  const uint32_t wb[4] = { (uint32_t)b.x, (uint32_t)b.y, (uint32_t)b.z, (uint32_t)b.w };
  uint32_t o[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float s0 = arw_bf((unsigned short)wa[q]) + arw_bf((unsigned short)wb[q]);
    const float s1 = arw_bf((unsigned short)(wa[q] >> 16)) + arw_bf((unsigned short)(wb[q] >> 16));
    o[q] = (uint32_t)arw_rne(s0) | ((uint32_t)arw_rne(s1) << 16);
  }
  return make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
}

// Local message word: u[k], or exact bf16 RTNE sum u[k] + u2[k] when u2 is bound.
__device__ __forceinline__ int4 r2d_ar_wres_u_word(const int4* __restrict__ u4,
                                                   const int4* __restrict__ u2_4, int k) {
  const int4 a = u4[k];
  if (!u2_4) return a;
  return r2d_ar_wres_add_word(a, u2_4[k]);
}

// Pre-load all `ns` stream words into registers ahead of the peer handshake.
__device__ __forceinline__ void r2d_ar_wres_pre_load(
    const unsigned short* __restrict__ s, int row, int i0, int n, int ns, long sld,
    R2dArWresPre& p) {
  const unsigned short* srow = s + (long)row * sld + i0;
#pragma unroll
  for (int k = 0; k < R2D_ARWRES_MAX; ++k) {
    if (k < ns) p.h[k] = *reinterpret_cast<const int4*>(srow + (long)k * n);
  }
}

// Apply the wide-residual write from pre-loaded register words.
__device__ __forceinline__ void r2d_ar_wres_apply(
    unsigned short* __restrict__ s, int row, int i0, int n, int ns, long sld,
    int4 u_word, const R2dArWresCoeff& c, const R2dArWresPre& p) {
  const uint32_t wu[4] = { (uint32_t)u_word.x, (uint32_t)u_word.y,
                           (uint32_t)u_word.z, (uint32_t)u_word.w };
  float uv[8];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uv[2 * q] = arw_bf((unsigned short)wu[q]);
    uv[2 * q + 1] = arw_bf((unsigned short)(wu[q] >> 16));
  }
  unsigned short* srow = s + (long)row * sld + i0;
#pragma unroll
  for (int k = 0; k < R2D_ARWRES_MAX; ++k) {
    if (k < ns) {
      const float g = c.gamma[k], b = c.beta[k];
      const int4 in = p.h[k];
      const uint32_t w[4] = { (uint32_t)in.x, (uint32_t)in.y, (uint32_t)in.z, (uint32_t)in.w };
      uint32_t o[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float k0 = arw_rnd(arw_bf((unsigned short)w[q]) * g);
        const float k1 = arw_rnd(arw_bf((unsigned short)(w[q] >> 16)) * g);
        const float a0 = uv[2 * q] * b, a1 = uv[2 * q + 1] * b;
        o[q] = (uint32_t)arw_rne(k0 + a0) | ((uint32_t)arw_rne(k1 + a1) << 16);
      }
      *reinterpret_cast<int4*>(srow + (long)k * n) =
          make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
    }
  }
}

// Direct read-modify-write for multi-word / coded kernels.
__device__ __forceinline__ void r2d_ar_wres_word(
    unsigned short* __restrict__ s, int row, int i0, int n, int ns, long sld,
    int4 u_word, const R2dArWresCoeff& c) {
  const uint32_t wu[4] = { (uint32_t)u_word.x, (uint32_t)u_word.y,
                           (uint32_t)u_word.z, (uint32_t)u_word.w };
  float uv[8];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uv[2 * q] = arw_bf((unsigned short)wu[q]);
    uv[2 * q + 1] = arw_bf((unsigned short)(wu[q] >> 16));
  }
  unsigned short* srow = s + (long)row * sld + i0;
  for (int k = 0; k < ns; ++k) {
    const float g = c.gamma[k], b = c.beta[k];
    int4* sp = reinterpret_cast<int4*>(srow + (long)k * n);
    const int4 in = *sp;
    const uint32_t w[4] = { (uint32_t)in.x, (uint32_t)in.y, (uint32_t)in.z, (uint32_t)in.w };
    uint32_t o[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float k0 = arw_rnd(arw_bf((unsigned short)w[q]) * g);
      const float k1 = arw_rnd(arw_bf((unsigned short)(w[q] >> 16)) * g);
      const float a0 = uv[2 * q] * b, a1 = uv[2 * q + 1] * b;
      o[q] = (uint32_t)arw_rne(k0 + a0) | ((uint32_t)arw_rne(k1 + a1) << 16);
    }
    *sp = make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
  }
}


// Scalar 3-stream pre-load / apply (avoids R2dArWresPre array scratch promotion).
__device__ __forceinline__ void r2d_ar_wres_pre_load3(
    const unsigned short* __restrict__ s, int row, int i0, int n, long sld,
    int4& p0, int4& p1, int4& p2) {
  const unsigned short* srow = s + (long)row * sld + i0;
  p0 = *reinterpret_cast<const int4*>(srow);
  p1 = *reinterpret_cast<const int4*>(srow + (long)n);
  p2 = *reinterpret_cast<const int4*>(srow + (long)n * 2);
}

__device__ __forceinline__ void r2d_ar_wres_apply3_one(
    int4* sp, int4 in, const float uv[8], float g, float b) {
  const uint32_t w[4] = { (uint32_t)in.x, (uint32_t)in.y, (uint32_t)in.z, (uint32_t)in.w };
  uint32_t o[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float k0 = arw_rnd(arw_bf((unsigned short)w[q]) * g);
    const float k1 = arw_rnd(arw_bf((unsigned short)(w[q] >> 16)) * g);
    const float a0 = uv[2 * q] * b, a1 = uv[2 * q + 1] * b;
    o[q] = (uint32_t)arw_rne(k0 + a0) | ((uint32_t)arw_rne(k1 + a1) << 16);
  }
  *sp = make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
}

__device__ __forceinline__ void r2d_ar_wres_apply3(
    unsigned short* __restrict__ s, int row, int i0, int n, long sld,
    int4 u_word, const R2dArWresCoeff& c, int4 p0, int4 p1, int4 p2) {
  const uint32_t wu[4] = { (uint32_t)u_word.x, (uint32_t)u_word.y,
                           (uint32_t)u_word.z, (uint32_t)u_word.w };
  float uv[8];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uv[2 * q] = arw_bf((unsigned short)wu[q]);
    uv[2 * q + 1] = arw_bf((unsigned short)(wu[q] >> 16));
  }
  unsigned short* srow = s + (long)row * sld + i0;
  r2d_ar_wres_apply3_one(reinterpret_cast<int4*>(srow), p0, uv, c.gamma[0], c.beta[0]);
  r2d_ar_wres_apply3_one(reinterpret_cast<int4*>(srow + (long)n), p1, uv, c.gamma[1], c.beta[1]);
  r2d_ar_wres_apply3_one(reinterpret_cast<int4*>(srow + (long)n * 2), p2, uv, c.gamma[2], c.beta[2]);
}

// Scalar 3-stream coefficients & apply (zero array indexing -> avoids LLVM LDS/scratch promotion).
__device__ __forceinline__ void r2d_ar_wres_load_coeffs3(
    const void* __restrict__ wl, const void* __restrict__ rl, int wbf16, long wst,
    int rbf16, long rst, float mf, R2dArWresCoeff3& c) {
  c.b0 = arw_rnd(2.0f * arw_sigm(arw_coef_at(wl, wbf16, wst, 0)));
  c.g0 = arw_rnd(1.0f - mf * arw_sigm(-arw_coef_at(rl, rbf16, rst, 0)));
  c.b1 = arw_rnd(2.0f * arw_sigm(arw_coef_at(wl, wbf16, wst, 1)));
  c.g1 = arw_rnd(1.0f - mf * arw_sigm(-arw_coef_at(rl, rbf16, rst, 1)));
  c.b2 = arw_rnd(2.0f * arw_sigm(arw_coef_at(wl, wbf16, wst, 2)));
  c.g2 = arw_rnd(1.0f - mf * arw_sigm(-arw_coef_at(rl, rbf16, rst, 2)));
}

__device__ __forceinline__ void r2d_ar_wres_word3_one(
    int4* sp, const float uv[8], float g, float b) {
  const int4 in = *sp;
  const uint32_t w[4] = { (uint32_t)in.x, (uint32_t)in.y, (uint32_t)in.z, (uint32_t)in.w };
  uint32_t o[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float k0 = arw_rnd(arw_bf((unsigned short)w[q]) * g);
    const float k1 = arw_rnd(arw_bf((unsigned short)(w[q] >> 16)) * g);
    const float a0 = uv[2 * q] * b, a1 = uv[2 * q + 1] * b;
    o[q] = (uint32_t)arw_rne(k0 + a0) | ((uint32_t)arw_rne(k1 + a1) << 16);
  }
  *sp = make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
}

__device__ __forceinline__ void r2d_ar_wres_word3(
    unsigned short* __restrict__ s, int row, int i0, int n, long sld,
    int4 u_word, const R2dArWresCoeff3& c) {
  const uint32_t wu[4] = { (uint32_t)u_word.x, (uint32_t)u_word.y,
                           (uint32_t)u_word.z, (uint32_t)u_word.w };
  float uv[8];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uv[2 * q] = arw_bf((unsigned short)wu[q]);
    uv[2 * q + 1] = arw_bf((unsigned short)(wu[q] >> 16));
  }
  unsigned short* srow = s + (long)row * sld + i0;
  r2d_ar_wres_word3_one(reinterpret_cast<int4*>(srow), uv, c.g0, c.b0);
  r2d_ar_wres_word3_one(reinterpret_cast<int4*>(srow + (long)n), uv, c.g1, c.b1);
  r2d_ar_wres_word3_one(reinterpret_cast<int4*>(srow + (long)n * 2), uv, c.g2, c.b2);
}

struct R2dArWresI8gArgs {
  const void* u;
  const void* u2;
  const void* wl;
  const void* rl;
  uint16_t*   s_buf;
  const void* r[2];
  const void* w[2];
  uint8_t*    q[2];
  float*      sc[2];
  uint16_t*   y[2];
  long        sld;
  long        wst;
  long        rst;
  long        rst_p[2];
  long        qld[2];
  long        scld[2];
  long        yld[2];
  int         M;
  int         n;
  int         ns;
  int         nkb;
  int         wbf16;
  int         rbf16;
  int         pbf16[2];
  int         wf32;
  int         u2_rep;
  float       mf;
  float       eps;
  float       wadd;
};

extern "C" int r2d_ar_wres_write_read_had_quant_i8g_4rank(
    const R2dArWresI8gArgs* args,
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    int rank, int nblocks, int drain, int acq, int pub,
    int ports, int group, int chain, long stream);

extern "C" int r2d_wres_write_read_had_quant_i8g(
    const R2dArWresI8gArgs* args, int ports, int group, int chain, long stream);

extern "C" void r2d_ar_wres_write_4rank_coded_coarse_pre(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    long u, long u2, long wl, long rl, long s_buf,
    long M, long n, long ns, long sld, long wbf16, long wst, long rbf16, long rst,
    double mf, long rank, long stream, long nblocks, const int* shard_weights,
    long u2_rep, int* out_off5, long* out_meta4, int* out_nb_local);

extern "C" void r2d_ar_wres_write_4rank_coded_coarse_pre_self(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    long u, long u2, long wl, long rl, long s_buf,
    long M, long n, long ns, long sld, long wbf16, long wst, long rbf16, long rst,
    double mf, long rank, long stream, long nblocks, const int* shard_weights,
    long u2_rep, int* out_off5, long* out_meta4, int* out_nb_local);

extern "C" int r2d_ar_wres_assemble_read_i8g_4rank(
    const R2dArWresI8gArgs* args,
    const char* my_scratch, const unsigned int* seq_ctrs,
    const int* off5, const long* meta4,
    int rank, int nb_local, int ports, int group, long stream);

extern "C" int r2d_ar_twoshot_coded_coarse_ok(
    long n_elem, long dtype, long slot_stride16, const int* shard_weights);

extern "C" void r2d_ar_twoshot_4rank_coded_coarse_pre(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    long inp, long n_elem, long rank, long stream, long nblocks,
    const int* shard_weights, int* out_off5, long* out_meta4, int* out_nb_local);

extern "C" int r2d_ar_rmsnorm_assemble_i8g_4rank(
    const char* my_scratch, const unsigned int* seq_ctrs,
    const int* off5, const long* meta4,
    long x_out, long w, long q, long sc, long y,
    int M, int n, int nkb, float eps, float wadd, int w_f32,
    long yp, long qp, long sp,
    int rank, int nb_local, int group, long stream);
