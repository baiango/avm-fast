/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include <arm_neon.h>
#include <assert.h>
#include <string.h>

#include "config/av2_rtcd.h"
#include "config/avm_config.h"
#include "config/avm_dsp_rtcd.h"

#include "av2/common/av2_txfm.h"
#include "av2/common/txb_common.h"
#include "av2/encoder/hybrid_fwd_txfm.h"
#include "avm_dsp/txfm_common.h"
#include "avm_ports/mem.h"

void fwd_txfm_dct2_size32_c(const int *src, int *dst, int shift, int line,
                            int skip_line, int zero_line);
void fwd_txfm_dct2_size16_c(const int *src, int *dst, int shift, int line,
                            int skip_line, int zero_line);

// ---------------------------------------------------------------------------
// 32-point forward DCT-II.
//
// The scalar kernel forms the same butterfly tree but then evaluates every
// output as a dot product of one of the butterfly stages (g/h: 2 terms,
// f: 4 terms, d: 8 terms, b: 16 terms) with a row of tx_kernel_dct2_size32.
// We vectorise across four independent lines ("j"), keeping the exact same
// 32-bit integer multiply/accumulate order-independent arithmetic (no
// overflow occurs for the valid input range), then transpose 4x4 blocks before
// storing the per-line contiguous coefficients.
// ---------------------------------------------------------------------------

static INLINE int32x4_t dot2(const int32x4_t *x, const int *m,
                             int32x4_t addv, int32x4_t neg_shift) {
  const int32x4_t w = vld1q_s32(m);
  int32x4_t acc = vmlaq_laneq_s32(addv, x[0], w, 0);
  acc = vmlaq_laneq_s32(acc, x[1], w, 1);
  return vshlq_s32(acc, neg_shift);
}

static INLINE int32x4_t dot4(const int32x4_t *x, const int *m,
                             int32x4_t addv, int32x4_t neg_shift) {
  const int32x4_t w = vld1q_s32(m);
  int32x4_t acc = vmlaq_laneq_s32(addv, x[0], w, 0);
  acc = vmlaq_laneq_s32(acc, x[1], w, 1);
  acc = vmlaq_laneq_s32(acc, x[2], w, 2);
  acc = vmlaq_laneq_s32(acc, x[3], w, 3);
  return vshlq_s32(acc, neg_shift);
}

static INLINE int32x4_t dot8(const int32x4_t *x, const int *m,
                             int32x4_t addv, int32x4_t neg_shift) {
  const int32x4_t w0 = vld1q_s32(m);
  const int32x4_t w1 = vld1q_s32(m + 4);
  int32x4_t acc = vmlaq_laneq_s32(addv, x[0], w0, 0);
  acc = vmlaq_laneq_s32(acc, x[1], w0, 1);
  acc = vmlaq_laneq_s32(acc, x[2], w0, 2);
  acc = vmlaq_laneq_s32(acc, x[3], w0, 3);
  acc = vmlaq_laneq_s32(acc, x[4], w1, 0);
  acc = vmlaq_laneq_s32(acc, x[5], w1, 1);
  acc = vmlaq_laneq_s32(acc, x[6], w1, 2);
  acc = vmlaq_laneq_s32(acc, x[7], w1, 3);
  return vshlq_s32(acc, neg_shift);
}

static INLINE int32x4_t dot16(const int32x4_t *x, const int *m,
                              int32x4_t addv, int32x4_t neg_shift) {
  int32x4_t acc = addv;
  for (int i = 0; i < 16; i += 4) {
    const int32x4_t w = vld1q_s32(m + i);
    acc = vmlaq_laneq_s32(acc, x[i + 0], w, 0);
    acc = vmlaq_laneq_s32(acc, x[i + 1], w, 1);
    acc = vmlaq_laneq_s32(acc, x[i + 2], w, 2);
    acc = vmlaq_laneq_s32(acc, x[i + 3], w, 3);
  }
  return vshlq_s32(acc, neg_shift);
}

static INLINE void transpose4x4_s32(int32x4_t *r0, int32x4_t *r1,
                                    int32x4_t *r2, int32x4_t *r3) {
  int32x4x2_t t0 = vtrnq_s32(*r0, *r1);
  int32x4x2_t t1 = vtrnq_s32(*r2, *r3);
  int32x4_t o0 =
      vcombine_s32(vget_low_s32(t0.val[0]), vget_low_s32(t1.val[0]));
  int32x4_t o1 =
      vcombine_s32(vget_low_s32(t0.val[1]), vget_low_s32(t1.val[1]));
  int32x4_t o2 =
      vcombine_s32(vget_high_s32(t0.val[0]), vget_high_s32(t1.val[0]));
  int32x4_t o3 =
      vcombine_s32(vget_high_s32(t0.val[1]), vget_high_s32(t1.val[1]));
  *r0 = o0;
  *r1 = o1;
  *r2 = o2;
  *r3 = o3;
}

#define NO_SCALE(v) (v)
static INLINE int32x4_t sqrt2_scale_vec(int32x4_t v) {
  const int64x2_t bias = vdupq_n_s64(1 << (NewSqrt2Bits - 1));
  int64x2_t lo = vmlal_n_s32(bias, vget_low_s32(v), NewSqrt2);
  int64x2_t hi = vmlal_n_s32(bias, vget_high_s32(v), NewSqrt2);
  lo = vshrq_n_s64(lo, NewSqrt2Bits);
  hi = vshrq_n_s64(hi, NewSqrt2Bits);
  return vcombine_s32(vmovn_s64(lo), vmovn_s64(hi));
}
#define SQRT2_SCALE(v) sqrt2_scale_vec(v)

#define LOAD_BFLY_32_I32(K)                                            \
  do {                                                                 \
    const int32x4_t s0_ = vld1q_s32(src + (K) * line + j);             \
    const int32x4_t s1_ = vld1q_s32(src + (31 - (K)) * line + j);      \
    a[K] = vaddq_s32(s0_, s1_);                                        \
    b[K] = vsubq_s32(s0_, s1_);                                        \
  } while (0)

#define LOAD_BFLY_32_I16(K)                                            \
  do {                                                                 \
    const int16x4_t s0_ = vld1_s16(src + (K) * stride + j);            \
    const int16x4_t s1_ = vld1_s16(src + (31 - (K)) * stride + j);     \
    a[K] = vaddl_s16(s0_, s1_);                                        \
    b[K] = vsubl_s16(s0_, s1_);                                        \
  } while (0)

#define DCT32_LOOP(LOAD_BFLY, SCALE_OUT)                               \
  for (; j + 4 <= nz_line; j += 4) {                                   \
    int32x4_t a[16], b[16];                                            \
    int32x4_t c[8], d[8];                                              \
    int32x4_t e[4], f[4];                                              \
    int32x4_t g[2], h[2];                                              \
    int32x4_t out[32];                                                 \
    for (int k = 0; k < 16; k++) {                                     \
      LOAD_BFLY(k);                                                    \
    }                                                                  \
    int32x4_t b_any = b[0];                                            \
    for (int k = 1; k < 16; k++) b_any = vorrq_s32(b_any, b[k]);       \
    for (int k = 0; k < 8; k++) {                                      \
      c[k] = vaddq_s32(a[k], a[15 - k]);                               \
      d[k] = vsubq_s32(a[k], a[15 - k]);                               \
    }                                                                  \
    for (int k = 0; k < 4; k++) {                                      \
      e[k] = vaddq_s32(c[k], c[7 - k]);                                \
      f[k] = vsubq_s32(c[k], c[7 - k]);                                \
    }                                                                  \
    g[0] = vaddq_s32(e[0], e[3]);                                      \
    h[0] = vsubq_s32(e[0], e[3]);                                      \
    g[1] = vaddq_s32(e[1], e[2]);                                      \
    h[1] = vsubq_s32(e[1], e[2]);                                      \
    out[0] = dot2(g, tx_mat + 0 * 32, addv, neg_shift);                \
    out[16] = dot2(g, tx_mat + 16 * 32, addv, neg_shift);              \
    out[8] = dot2(h, tx_mat + 8 * 32, addv, neg_shift);                \
    out[24] = dot2(h, tx_mat + 24 * 32, addv, neg_shift);              \
    for (int k = 4; k < 32; k += 8) {                                  \
      out[k] = dot4(f, tx_mat + k * 32, addv, neg_shift);              \
    }                                                                  \
    for (int k = 2; k < 32; k += 4) {                                  \
      out[k] = dot8(d, tx_mat + k * 32, addv, neg_shift);              \
    }                                                                  \
    if (vmaxvq_u32(vreinterpretq_u32_s32(b_any)) == 0) {               \
      const int32x4_t zero_ = vdupq_n_s32(0);                          \
      for (int k = 1; k < 32; k += 2) out[k] = zero_;                  \
    } else {                                                           \
      for (int k = 1; k < 32; k += 2) {                                \
        out[k] = dot16(b, tx_mat + k * 32, addv, neg_shift);           \
      }                                                                \
    }                                                                  \
    for (int k = 0; k < 32; k += 4) {                                  \
      int32x4_t r0 = SCALE_OUT(out[k + 0]);                            \
      int32x4_t r1 = SCALE_OUT(out[k + 1]);                            \
      int32x4_t r2 = SCALE_OUT(out[k + 2]);                            \
      int32x4_t r3 = SCALE_OUT(out[k + 3]);                            \
      transpose4x4_s32(&r0, &r1, &r2, &r3);                            \
      vst1q_s32(dst + (j + 0) * 32 + k, r0);                           \
      vst1q_s32(dst + (j + 1) * 32 + k, r1);                           \
      vst1q_s32(dst + (j + 2) * 32 + k, r2);                           \
      vst1q_s32(dst + (j + 3) * 32 + k, r3);                           \
    }                                                                  \
  }

void fwd_txfm_dct2_size32_neon(const int *src, int *dst, int shift, int line,
                               int skip_line, int zero_line) {
  (void)zero_line;
  const int add = (shift > 0) ? (1 << (shift - 1)) : 0;
  const int nz_line = line - skip_line;
  const int *tx_mat = tx_kernel_dct2_size32[FWD_TXFM][0];
  const int32x4_t addv = vdupq_n_s32(add);
  const int32x4_t neg_shift = vdupq_n_s32(-shift);
  int j = 0;
  DCT32_LOOP(LOAD_BFLY_32_I32, NO_SCALE);

  // Leftover lines (and the skip_line tail) are handled by the scalar kernel.
  if (j < nz_line) {
    fwd_txfm_dct2_size32_c(src + j, dst + j * 32, shift, line, skip_line + j,
                           zero_line);
  }
  if (skip_line) {
    memset(dst + nz_line * 32, 0, sizeof(int) * 32 * skip_line);
  }
}

// Full-line kernel fed directly from strided int16 residual rows.
void fwd_txfm_dct2_size32_neon_i16(const int16_t *src, int *dst,
                                          int shift, int line, int stride) {
  const int add = (shift > 0) ? (1 << (shift - 1)) : 0;
  const int nz_line = line;
  const int *tx_mat = tx_kernel_dct2_size32[FWD_TXFM][0];
  const int32x4_t addv = vdupq_n_s32(add);
  const int32x4_t neg_shift = vdupq_n_s32(-shift);
  int j = 0;
  DCT32_LOOP(LOAD_BFLY_32_I16, NO_SCALE);
}

void fwd_txfm_dct2_size32_neon_scaled(const int *src, int *dst, int shift,
                                      int line, int skip_line, int zero_line) {
  (void)zero_line;
  const int add = (shift > 0) ? (1 << (shift - 1)) : 0;
  const int nz_line = line - skip_line;
  const int *tx_mat = tx_kernel_dct2_size32[FWD_TXFM][0];
  const int32x4_t addv = vdupq_n_s32(add);
  const int32x4_t neg_shift = vdupq_n_s32(-shift);
  int j = 0;
  DCT32_LOOP(LOAD_BFLY_32_I32, SQRT2_SCALE);
  if (j < nz_line) {
    fwd_txfm_dct2_size32_c(src + j, dst + j * 32, shift, line, skip_line + j,
                           zero_line);
    for (int i = j * 32; i < nz_line * 32; i++)
      dst[i] = round_shift((int64_t)dst[i] * NewSqrt2, NewSqrt2Bits);
  }
  if (skip_line) {
    memset(dst + nz_line * 32, 0, sizeof(int) * 32 * skip_line);
  }
}

// ---------------------------------------------------------------------------
// 16-point forward DCT-II, same structure as the 32-point kernel above:
// butterfly stages feed 2/4/8-term matrix rows, vectorised across four lines.
// ---------------------------------------------------------------------------
#define LOAD_BFLY_16_I32(K)                                            \
  do {                                                                 \
    const int32x4_t s0_ = vld1q_s32(src + (K) * line + j);             \
    const int32x4_t s1_ = vld1q_s32(src + (15 - (K)) * line + j);      \
    a[K] = vaddq_s32(s0_, s1_);                                        \
    b[K] = vsubq_s32(s0_, s1_);                                        \
  } while (0)

#define LOAD_BFLY_16_I16(K)                                            \
  do {                                                                 \
    const int16x4_t s0_ = vld1_s16(src + (K) * stride + j);            \
    const int16x4_t s1_ = vld1_s16(src + (15 - (K)) * stride + j);     \
    a[K] = vaddl_s16(s0_, s1_);                                        \
    b[K] = vsubl_s16(s0_, s1_);                                        \
  } while (0)

#define DCT16_LOOP(LOAD_BFLY, SCALE_OUT)                               \
  for (; j + 4 <= nz_line; j += 4) {                                   \
    int32x4_t a[8], b[8];                                              \
    int32x4_t c[4], d[4];                                              \
    int32x4_t e[2], f[2];                                              \
    int32x4_t out[16];                                                 \
    for (int k = 0; k < 8; k++) {                                      \
      LOAD_BFLY(k);                                                    \
    }                                                                  \
    for (int k = 0; k < 4; k++) {                                      \
      c[k] = vaddq_s32(a[k], a[7 - k]);                                \
      d[k] = vsubq_s32(a[k], a[7 - k]);                                \
    }                                                                  \
    e[0] = vaddq_s32(c[0], c[3]);                                      \
    f[0] = vsubq_s32(c[0], c[3]);                                      \
    e[1] = vaddq_s32(c[1], c[2]);                                      \
    f[1] = vsubq_s32(c[1], c[2]);                                      \
    out[0] = dot2(e, tx_mat + 0 * 16, addv, neg_shift);                \
    out[8] = dot2(e, tx_mat + 8 * 16, addv, neg_shift);                \
    out[4] = dot2(f, tx_mat + 4 * 16, addv, neg_shift);                \
    out[12] = dot2(f, tx_mat + 12 * 16, addv, neg_shift);              \
    for (int k = 2; k < 16; k += 4) {                                  \
      out[k] = dot4(d, tx_mat + k * 16, addv, neg_shift);              \
    }                                                                  \
    for (int k = 1; k < 16; k += 2) {                                  \
      out[k] = dot8(b, tx_mat + k * 16, addv, neg_shift);              \
    }                                                                  \
    for (int k = 0; k < 16; k += 4) {                                  \
      int32x4_t r0 = SCALE_OUT(out[k + 0]);                            \
      int32x4_t r1 = SCALE_OUT(out[k + 1]);                            \
      int32x4_t r2 = SCALE_OUT(out[k + 2]);                            \
      int32x4_t r3 = SCALE_OUT(out[k + 3]);                            \
      transpose4x4_s32(&r0, &r1, &r2, &r3);                            \
      vst1q_s32(dst + (j + 0) * 16 + k, r0);                           \
      vst1q_s32(dst + (j + 1) * 16 + k, r1);                           \
      vst1q_s32(dst + (j + 2) * 16 + k, r2);                           \
      vst1q_s32(dst + (j + 3) * 16 + k, r3);                           \
    }                                                                  \
  }

void fwd_txfm_dct2_size16_neon(const int *src, int *dst, int shift, int line,
                               int skip_line, int zero_line) {
  (void)zero_line;
  const int add = (shift > 0) ? (1 << (shift - 1)) : 0;
  const int nz_line = line - skip_line;
  const int *tx_mat = tx_kernel_dct2_size16[FWD_TXFM][0];
  const int32x4_t addv = vdupq_n_s32(add);
  const int32x4_t neg_shift = vdupq_n_s32(-shift);
  int j = 0;
  DCT16_LOOP(LOAD_BFLY_16_I32, NO_SCALE);

  if (j < nz_line) {
    fwd_txfm_dct2_size16_c(src + j, dst + j * 16, shift, line, skip_line + j,
                           zero_line);
  }
  if (skip_line) {
    memset(dst + nz_line * 16, 0, sizeof(int) * 16 * skip_line);
  }
}

void fwd_txfm_dct2_size16_neon_i16(const int16_t *src, int *dst,
                                          int shift, int line, int stride) {
  const int add = (shift > 0) ? (1 << (shift - 1)) : 0;
  const int nz_line = line;
  const int *tx_mat = tx_kernel_dct2_size16[FWD_TXFM][0];
  const int32x4_t addv = vdupq_n_s32(add);
  const int32x4_t neg_shift = vdupq_n_s32(-shift);
  int j = 0;
  DCT16_LOOP(LOAD_BFLY_16_I16, NO_SCALE);
}

void fwd_txfm_dct2_size16_neon_scaled(const int *src, int *dst, int shift,
                                      int line, int skip_line, int zero_line) {
  (void)zero_line;
  const int add = (shift > 0) ? (1 << (shift - 1)) : 0;
  const int nz_line = line - skip_line;
  const int *tx_mat = tx_kernel_dct2_size16[FWD_TXFM][0];
  const int32x4_t addv = vdupq_n_s32(add);
  const int32x4_t neg_shift = vdupq_n_s32(-shift);
  int j = 0;
  DCT16_LOOP(LOAD_BFLY_16_I32, SQRT2_SCALE);
  if (j < nz_line) {
    fwd_txfm_dct2_size16_c(src + j, dst + j * 16, shift, line, skip_line + j,
                           zero_line);
    for (int i = j * 16; i < nz_line * 16; i++)
      dst[i] = round_shift((int64_t)dst[i] * NewSqrt2, NewSqrt2Bits);
  }
  if (skip_line) {
    memset(dst + nz_line * 16, 0, sizeof(int) * 16 * skip_line);
  }
}

// ---------------------------------------------------------------------------
// Forward cross-chroma transform: a 2x2 rotation by (cos, sin) evaluated in
// 64-bit, rounded to CCTX_PREC_BITS with the signed rounding macro used by
// the C code (i.e. sign * ((abs(v) + 128) >> 8)), then clamped to 8+bd bits.
// Two coefficients are handled per 64-bit lane.
// ---------------------------------------------------------------------------
static INLINE int64x2_t round_pow2_signed_64(int64x2_t v) {
  const int64x2_t sign = vshrq_n_s64(v, 63);
  const int64x2_t abs_v = vsubq_s64(veorq_s64(v, sign), sign);
  const int64x2_t bias = vdupq_n_s64((1 << CCTX_PREC_BITS) >> 1);
  const int64x2_t r = vshrq_n_s64(vaddq_s64(abs_v, bias), CCTX_PREC_BITS);
  return vsubq_s64(veorq_s64(r, sign), sign);
}

static INLINE int32x4_t cctx_2x4(int32x4_t a, int32x4_t b, int m0, int m1,
                                 int32x2_t min_v, int32x2_t max_v) {
  const int32x2_t a_lo = vget_low_s32(a);
  const int32x2_t a_hi = vget_high_s32(a);
  const int32x2_t b_lo = vget_low_s32(b);
  const int32x2_t b_hi = vget_high_s32(b);

  int64x2_t lo = vmull_n_s32(a_lo, m0);
  lo = vmlal_n_s32(lo, b_lo, m1);
  int64x2_t hi = vmull_n_s32(a_hi, m0);
  hi = vmlal_n_s32(hi, b_hi, m1);

  int32x2_t r_lo = vmovn_s64(round_pow2_signed_64(lo));
  int32x2_t r_hi = vmovn_s64(round_pow2_signed_64(hi));
  r_lo = vmin_s32(vmax_s32(r_lo, min_v), max_v);
  r_hi = vmin_s32(vmax_s32(r_hi, min_v), max_v);
  return vcombine_s32(r_lo, r_hi);
}

static INLINE int32x4_t cctx_round_clamp_s32(int32x4_t v, int32x4_t min_v,
                                             int32x4_t max_v) {
  const int32x4_t sign = vshrq_n_s32(v, 31);
  const int32x4_t abs_v = vsubq_s32(veorq_s32(v, sign), sign);
  const int32x4_t r = vshrq_n_s32(
      vaddq_s32(abs_v, vdupq_n_s32((1 << CCTX_PREC_BITS) >> 1)),
      CCTX_PREC_BITS);
  const int32x4_t sr = vsubq_s32(veorq_s32(r, sign), sign);
  return vminq_s32(vmaxq_s32(sr, min_v), max_v);
}

static INLINE int32x4_t cctx_2x4_s32(int32x4_t a, int32x4_t b, int m0, int m1,
                                     int32x4_t min_v, int32x4_t max_v) {
  int32x4_t v = vmulq_n_s32(a, m0);
  v = vmlaq_n_s32(v, b, m1);
  return cctx_round_clamp_s32(v, min_v, max_v);
}

static INLINE int32x4_t cctx_2x4_s32_eq(int32x4_t a, int32x4_t b, int m0,
                                        int s, int32x4_t min_v,
                                        int32x4_t max_v) {
  const int32x4_t u = s > 0 ? vaddq_s32(a, b) : vsubq_s32(a, b);
  return cctx_round_clamp_s32(vmulq_n_s32(u, m0), min_v, max_v);
}

static INLINE int32x4_t cctx_2x4_eq(int32x4_t a, int32x4_t b, int m0, int s,
                                    int32x2_t min_v, int32x2_t max_v) {
  const int32x4_t u = s > 0 ? vaddq_s32(a, b) : vsubq_s32(a, b);
  int32x2_t r_lo =
      vmovn_s64(round_pow2_signed_64(vmull_n_s32(vget_low_s32(u), m0)));
  int32x2_t r_hi =
      vmovn_s64(round_pow2_signed_64(vmull_n_s32(vget_high_s32(u), m0)));
  r_lo = vmin_s32(vmax_s32(r_lo, min_v), max_v);
  r_hi = vmin_s32(vmax_s32(r_hi, min_v), max_v);
  return vcombine_s32(r_lo, r_hi);
}

void av2_fwd_cross_chroma_tx_block_neon(tran_low_t *coeff_c1,
                                        tran_low_t *coeff_c2, TX_SIZE tx_size,
                                        CctxType cctx_type, const int bd) {
  if (cctx_type == CCTX_NONE) return;
  const int ncoeffs = av2_get_max_eob(tx_size);
  int32_t *src_c1 = (int32_t *)coeff_c1;
  int32_t *src_c2 = (int32_t *)coeff_c2;

  const int angle_idx = cctx_type - CCTX_START;
  const int m0 = cctx_mtx[angle_idx][0];
  const int m1 = cctx_mtx[angle_idx][1];
  const int32x2_t min_v = vdup_n_s32(-(1 << (7 + bd)));
  const int32x2_t max_v = vdup_n_s32((1 << (7 + bd)) - 1);

  // Bound both rotated outputs: the row absolute sums are equal for a
  // rotation, so a single shared maximum magnitude certifies 32-bit rounding.
  uint32x4_t vmax = vdupq_n_u32(0);
  int i = 0;
  for (; i + 4 <= ncoeffs; i += 4) {
    const int32x4_t c1 = vld1q_s32(src_c1 + i);
    const int32x4_t c2 = vld1q_s32(src_c2 + i);
    vmax = vmaxq_u32(vmax, vreinterpretq_u32_s32(vabsq_s32(c1)));
    vmax = vmaxq_u32(vmax, vreinterpretq_u32_s32(vabsq_s32(c2)));
  }
  uint64_t max_abs = vmaxvq_u32(vmax);
  for (; i < ncoeffs; i++) {
    int64_t a = src_c1[i];
    int64_t b = src_c2[i];
    uint64_t ma = a < 0 ? (uint64_t)(-a) : (uint64_t)a;
    uint64_t mb = b < 0 ? (uint64_t)(-b) : (uint64_t)b;
    if (ma > max_abs) max_abs = ma;
    if (mb > max_abs) max_abs = mb;
  }
  const uint64_t row_abs_sum = (uint64_t)(m0 < 0 ? -m0 : m0) +
                               (uint64_t)(m1 < 0 ? -m1 : m1);
  const uint64_t bias = (uint64_t)1 << (CCTX_PREC_BITS - 1);
  const int use_s32 =
      row_abs_sum * max_abs + bias <= (uint64_t)INT32_MAX;
  const int equal_abs = (m0 < 0 ? -m0 : m0) == (m1 < 0 ? -m1 : m1);
  const int eq_s0 = (m0 == m1) ? 1 : -1;
  const int eq_wide = equal_abs && max_abs <= (uint64_t)(INT32_MAX / 2);

  i = 0;
  if (use_s32) {
    const int32x4_t min_v4 = vdupq_n_s32(-(1 << (7 + bd)));
    const int32x4_t max_v4 = vdupq_n_s32((1 << (7 + bd)) - 1);
    if (equal_abs) {
      for (; i + 4 <= ncoeffs; i += 4) {
        const int32x4_t c1 = vld1q_s32(src_c1 + i);
        const int32x4_t c2 = vld1q_s32(src_c2 + i);
        if (vmaxvq_u32(vreinterpretq_u32_s32(vorrq_s32(c1, c2))) == 0)
          continue;
        vst1q_s32(src_c1 + i,
                  cctx_2x4_s32_eq(c1, c2, m0, eq_s0, min_v4, max_v4));
        vst1q_s32(src_c2 + i,
                  cctx_2x4_s32_eq(c1, c2, -m1, -eq_s0, min_v4, max_v4));
      }
    } else {
      for (; i + 4 <= ncoeffs; i += 4) {
        const int32x4_t c1 = vld1q_s32(src_c1 + i);
        const int32x4_t c2 = vld1q_s32(src_c2 + i);
        if (vmaxvq_u32(vreinterpretq_u32_s32(vorrq_s32(c1, c2))) == 0)
          continue;
        vst1q_s32(src_c1 + i, cctx_2x4_s32(c1, c2, m0, m1, min_v4, max_v4));
        vst1q_s32(src_c2 + i, cctx_2x4_s32(c1, c2, -m1, m0, min_v4, max_v4));
      }
    }
  } else {
    if (eq_wide) {
      for (; i + 4 <= ncoeffs; i += 4) {
        const int32x4_t c1 = vld1q_s32(src_c1 + i);
        const int32x4_t c2 = vld1q_s32(src_c2 + i);
        if (vmaxvq_u32(vreinterpretq_u32_s32(vorrq_s32(c1, c2))) == 0)
          continue;
        vst1q_s32(src_c1 + i,
                  cctx_2x4_eq(c1, c2, m0, eq_s0, min_v, max_v));
        vst1q_s32(src_c2 + i,
                  cctx_2x4_eq(c1, c2, -m1, -eq_s0, min_v, max_v));
      }
    } else {
      for (; i + 4 <= ncoeffs; i += 4) {
        const int32x4_t c1 = vld1q_s32(src_c1 + i);
        const int32x4_t c2 = vld1q_s32(src_c2 + i);
        if (vmaxvq_u32(vreinterpretq_u32_s32(vorrq_s32(c1, c2))) == 0)
          continue;
        vst1q_s32(src_c1 + i, cctx_2x4(c1, c2, m0, m1, min_v, max_v));
        vst1q_s32(src_c2 + i, cctx_2x4(c1, c2, -m1, m0, min_v, max_v));
      }
    }
  }
  for (; i < ncoeffs; i++) {
    if (src_c1[i] == 0 && src_c2[i] == 0) continue;
    const int64_t tmp0 = (int64_t)m0 * (int64_t)src_c1[i] +
                         (int64_t)m1 * (int64_t)src_c2[i];
    const int64_t tmp1 = (int64_t)-m1 * (int64_t)src_c1[i] +
                         (int64_t)m0 * (int64_t)src_c2[i];
    src_c1[i] = (int32_t)ROUND_POWER_OF_TWO_SIGNED_64(tmp0, CCTX_PREC_BITS);
    src_c2[i] = (int32_t)ROUND_POWER_OF_TWO_SIGNED_64(tmp1, CCTX_PREC_BITS);
    src_c1[i] = clamp_value(src_c1[i], 8 + bd);
    src_c2[i] = clamp_value(src_c2[i], 8 + bd);
  }
}

void fwd_transform_1d_neon(const int *src, int *dst, int shift, int line,
                           int skip_line, int zero_line, const int tx_type_index,
                           const int size_index) {
  if (size_index == 3 && tx_type_index == 0) {
    fwd_txfm_dct2_size32_neon(src, dst, shift, line, skip_line, zero_line);
    return;
  }
  if (size_index == 2 && tx_type_index == 0) {
    fwd_txfm_dct2_size16_neon(src, dst, shift, line, skip_line, zero_line);
    return;
  }
  fwd_transform_1d_c(src, dst, shift, line, skip_line, zero_line, tx_type_index,
                     size_index);
}

void fwd_txfm_neon(const int16_t *resi, tran_low_t *coeff, int diff_stride,
                   TxfmParam *txfm_param) {
  const TX_SIZE tx_size = txfm_param->tx_size;

  const int width = tx_size_wide[tx_size];
  const int height = tx_size_high[tx_size];

  PRIMARY_TX_TYPE primary_tx_type = txfm_param->primary_tx_type;

  if (txfm_param->lossless) {
    assert(primary_tx_type == DCT_DCT);
    av2_highbd_fwht4x4(resi, coeff, diff_stride);
    return;
  }

  int tx_type_row = g_hor_tx_type[primary_tx_type];
  int tx_type_col = g_ver_tx_type[primary_tx_type];

  if (txfm_param->use_ddt) {
    const int use_ddt_row = (width == 4 && REPLACE_ADST4) ||
                            (width == 8 && REPLACE_ADST8) ||
                            (width == 16 && REPLACE_ADST16);
    if (use_ddt_row && (tx_type_row == DST7 || tx_type_row == DCT8)) {
      tx_type_row = (tx_type_row == DST7) ? DDTX : FDDT;
    }
    const int use_ddt_col = (height == 4 && REPLACE_ADST4) ||
                            (height == 8 && REPLACE_ADST8) ||
                            (height == 16 && REPLACE_ADST16);
    if (use_ddt_col && (tx_type_col == DST7 || tx_type_col == DCT8)) {
      tx_type_col = (tx_type_col == DST7) ? DDTX : FDDT;
    }
  }

  int buf[MAX_TX_SQUARE];
  assert(width >= 4 && height >= 4);

  // For 64-length dimensions, downsample the residual by 2 along such
  // dimensions, then apply 32-point kernels. Otherwise a full-resolution
  // DCT16/32 first stage reads the int16 residual directly.
  int w, h;
  const int direct_input =
      (width <= 32 && height <= 32 && tx_type_col == DCT_DCT &&
       (height == 16 || height == 32) &&
       (width < 32 || tx_type_row == DCT_DCT || tx_type_row == IDTX));
  if (direct_input) {
    w = width;
    h = height;
  } else {
    av2_fwd_txfm_downsample_input(resi, diff_stride, tx_size, coeff, &w, &h);
  }
  const uint32_t tx_wide_index =
      AVMMIN(MAX_TX_SIZE_LOG2 - 1, tx_size_wide_log2[tx_size]) - 2;
  const uint32_t tx_high_index =
      AVMMIN(MAX_TX_SIZE_LOG2 - 1, tx_size_high_log2[tx_size]) - 2;

  const int shift_1st = fwd_tx_shift[tx_size][0];
  const int shift_2nd = fwd_tx_shift[tx_size][1];

  if (direct_input) {
    if (height == 32) {
      fwd_txfm_dct2_size32_neon_i16(resi, buf, shift_1st, width, diff_stride);
    } else {
      fwd_txfm_dct2_size16_neon_i16(resi, buf, shift_1st, width, diff_stride);
    }
  } else {
    fwd_transform_1d_neon(coeff, buf, shift_1st, w, 0, 0, tx_type_col,
                          tx_high_index);
  }
  const int log2width = tx_size_wide_log2[tx_size];
  const int log2height = tx_size_high_log2[tx_size];
  const int sqrt2 = ((log2width + log2height) & 1) ? 1 : 0;
  int scaled = 0;
  if (sqrt2 && tx_type_row == DCT_DCT &&
      (tx_wide_index == 2 || tx_wide_index == 3)) {
    if (tx_wide_index == 3)
      fwd_txfm_dct2_size32_neon_scaled(buf, coeff, shift_2nd, h, 0, 0);
    else
      fwd_txfm_dct2_size16_neon_scaled(buf, coeff, shift_2nd, h, 0, 0);
    scaled = 1;
  } else {
    fwd_transform_1d_neon(buf, coeff, shift_2nd, h, 0, 0, tx_type_row,
                          tx_wide_index);
  }
  if (sqrt2 && !scaled) {
    for (int i = 0; i < w * h; i++) {
      coeff[i] = round_shift((int64_t)coeff[i] * NewSqrt2, NewSqrt2Bits);
    }
  }
}

static void transpose4x4(int16x8_t in[2], int16x4_t out[4]) {
  int32x4x2_t b0 =
      vtrnq_s32(vreinterpretq_s32_s16(in[0]), vreinterpretq_s32_s16(in[1]));
  int16x4x2_t c0 = vtrn_s16(vreinterpret_s16_s32(vget_low_s32(b0.val[0])),
                            vreinterpret_s16_s32(vget_high_s32(b0.val[0])));
  int16x4x2_t c1 = vtrn_s16(vreinterpret_s16_s32(vget_low_s32(b0.val[1])),
                            vreinterpret_s16_s32(vget_high_s32(b0.val[1])));
  out[0] = c0.val[0];
  out[1] = c0.val[1];
  out[2] = c1.val[0];
  out[3] = c1.val[1];
}

void av2_fwht4x4_neon(const int16_t *input, tran_low_t *output, int stride) {
  // Load the 4x4 source in transposed form.
  int16x4_t a1, b1, c1, d1, e;
  a1 = vld1_s16(&input[0]);
  b1 = vld1_s16(&input[1 * stride]);
  c1 = vld1_s16(&input[2 * stride]);
  d1 = vld1_s16(&input[3 * stride]);

  // WHT.

  // Row transforms.
  a1 = vadd_s16(a1, b1);
  d1 = vsub_s16(d1, c1);
  e = vhsub_s16(a1, d1);
  b1 = vsub_s16(e, b1);
  c1 = vsub_s16(e, c1);
  a1 = vsub_s16(a1, c1);
  d1 = vadd_s16(d1, b1);

  int16x8_t x[2];
  x[0] = vcombine_s16(a1, c1);
  x[1] = vcombine_s16(d1, b1);

  int16x4_t s[4];
  transpose4x4(x, s);

  a1 = s[0];
  b1 = s[1];
  c1 = s[2];
  d1 = s[3];

  // Row transforms.
  a1 = vadd_s16(a1, b1);
  d1 = vsub_s16(d1, c1);
  e = vhsub_s16(a1, d1);
  b1 = vsub_s16(e, b1);
  c1 = vsub_s16(e, c1);
  a1 = vsub_s16(a1, c1);
  d1 = vadd_s16(d1, b1);

  x[0] = vcombine_s16(a1, c1);
  x[1] = vcombine_s16(d1, b1);

  transpose4x4(x, s);

  vst1q_s32(&output[0], vshll_n_s16(s[0], UNIT_QUANT_SHIFT));
  vst1q_s32(&output[4], vshll_n_s16(s[1], UNIT_QUANT_SHIFT));
  vst1q_s32(&output[8], vshll_n_s16(s[2], UNIT_QUANT_SHIFT));
  vst1q_s32(&output[12], vshll_n_s16(s[3], UNIT_QUANT_SHIFT));
}

void av2_highbd_fwht4x4_neon(const int16_t *input, tran_low_t *output,
                             int stride) {
  av2_fwht4x4_neon(input, output, stride);
}
