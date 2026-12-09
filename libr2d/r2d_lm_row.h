/* r2d_lm_row.h -- the stored row geometry of the 8-bit lm_head on RDNA2 (logits_gemm, i8).
 *
 * Pure C++ (no HIP, no r2d.h) so the layout hook (r2d_layout_i8.cpp), the kernel
 * (r2d_logits_i8.hip) and the row table derive a row's width from one definition.
 *
 * `logits_gemm` carries one weight operand, so a head whose encoding is affine (int8 codes under a
 * bf16 scale per 128 columns) is stored here with those scales in each row's tail: a row is
 *
 *     [ n_embd int8 codes ][ n_embd / 128 bf16 scales ][ pad to 16 bytes ]
 *
 * and the vocabulary's rows follow one another. That is libr4d's r4d.i8lm.r128 arrangement
 * (libr4d/r4d_lm_row.h) byte for byte, so one container serves either library and the stored form
 * is named by the same tag: a layout name denotes an arrangement, not a library.
 *
 * Why the tail and not the planes as they lie: a row then has one pointer and one stream, which is
 * what the head's read is -- at 248320 rows of 4096 codes, 12.8% of a decode step's weight traffic
 * in one launch -- and a row-sharded (vocabulary-split) head stays a plain byte range.
 *
 * Padding: the row's width unpadded is K + 2*(K/128), which is a multiple of 16 only when K is a
 * multiple of 1024 (128m + 2m = 130m, and 16 | 130m iff 8 | m). The kernel reads a lane's sixteen
 * codes as one 16-byte load at `row * w_ld + (a multiple of 16)`, so the row is padded up to 16
 * bytes: under 16 bytes a row (0.4% at n_embd 4096, nothing at 1024/2048/4096 where the pad is
 * empty) instead of refusing a head whose width is a multiple of 128 but not of 1024.
 */
#ifndef R2D_LM_ROW_H
#define R2D_LM_ROW_H

#include <cstdint>

namespace r2d_lm {

/* The scale block along K: one bf16 scale a row a 128 columns, which is the group a stored int8
 * head is quantised at (libquant's `codes=i8 group=128 scale=bf16`). */
constexpr int64_t kScaleGroup = 128;

/* Bytes one stored row uses before the alignment tail, and the width the plane is written at.
 * `constexpr` rather than `inline` so device code can call them. */
constexpr int64_t row_used(int64_t K) { return K + 2 * (K / kScaleGroup); }
constexpr int64_t row_bytes(int64_t K) { return (row_used(K) + 15) & ~(int64_t)15; }

/* Where a row's scales start: the codes, then the row's own scales. */
constexpr int64_t row_scales(int64_t K) { return K; }

}  /* namespace r2d_lm */

#endif /* R2D_LM_ROW_H */
