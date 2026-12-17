/*
 *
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

#include "avm/avm_integer.h"
#include "avm_dsp/blend.h"
#include "avm_ports/mem.h"
#include "avm_dsp/arm/mem_neon.h"
#include "av2/common/blockd.h"
#include "av2/common/reconinter.h"
#include "config/av2_rtcd.h"

void av2_build_compound_diffwtd_mask_d16_neon(
    uint8_t *mask, DIFFWTD_MASK_TYPE mask_type, const CONV_BUF_TYPE *src0,
    int src0_stride, const CONV_BUF_TYPE *src1, int src1_stride, int h, int w,
    ConvolveParams *conv_params, int bd) {
  assert(h >= 4);
  assert(w >= 4);
  assert((mask_type == DIFFWTD_38_INV) || (mask_type == DIFFWTD_38));
  const int round =
      2 * FILTER_BITS - conv_params->round_0 - conv_params->round_1 + (bd - 8);
  uint16x8_t diff_q, tmp0, tmp1;
  uint8x8_t diff_d, diff_select;
  const CONV_BUF_TYPE *src0_1, *src1_1;
  const int16x8_t dup_round = vdupq_n_s16((int16_t)(-round));
  const uint8x8_t dup_38 = vdup_n_u8(38);
  const uint8x8_t dup_64 = vdup_n_u8(AVM_BLEND_A64_MAX_ALPHA);
  if (mask_type == DIFFWTD_38) {
    diff_select = vdup_n_u8(255);
  } else {
    diff_select = vdup_n_u8(0);
  }
  if (w >= 8) {
    for (int i = 0; i < h; ++i) {
      src0_1 = src0;
      src1_1 = src1;
      for (int j = 0; j < w; j += 8) {
        __builtin_prefetch(src0_1);
        __builtin_prefetch(src1_1);
        diff_q = vabdq_u16(vld1q_u16(src0_1), vld1q_u16(src1_1));
        diff_q = vrshlq_u16(diff_q, dup_round);
        diff_d = vshrn_n_u16(diff_q, DIFF_FACTOR_LOG2);
        diff_d = vmin_u8(vadd_u8(diff_d, dup_38), dup_64);
        diff_d = vbsl_u8(diff_select, diff_d, vsub_u8(dup_64, diff_d));
        vst1_u8(mask, diff_d);
        src0_1 += 8;
        src1_1 += 8;
        mask += 8;
      }
      src0 += src0_stride;
      src1 += src1_stride;
    }
  } else if (w == 4) {
    for (int i = 0; i < h; i += 2) {
      src0_1 = src0;
      src1_1 = src1;
      __builtin_prefetch(src0_1 + 0 * src0_stride);
      __builtin_prefetch(src0_1 + 1 * src0_stride);
      __builtin_prefetch(src1_1 + 0 * src1_stride);
      __builtin_prefetch(src1_1 + 1 * src1_stride);
      tmp0 = vcombine_u16(vld1_u16(src0_1 + (0 * src0_stride)),
                          vld1_u16(src0_1 + (1 * src0_stride)));
      tmp1 = vcombine_u16(vld1_u16(src1_1 + (0 * src1_stride)),
                          vld1_u16(src1_1 + (1 * src1_stride)));
      diff_q = vabdq_u16(tmp0, tmp1);
      diff_q = vrshlq_u16(diff_q, dup_round);
      diff_d = vshrn_n_u16(diff_q, DIFF_FACTOR_LOG2);
      diff_d = vmin_u8(vadd_u8(diff_d, dup_38), dup_64);
      diff_d = vbsl_u8(diff_select, diff_d, vsub_u8(dup_64, diff_d));
      vst1_u8(mask, diff_d);
      src0 += src0_stride * 2;
      src1 += src1_stride * 2;
      mask += w * 2;
    }
  }
}

// ---------------------------------------------------------------------------
// Optical-flow bicubic gradient (OPFL_BICUBIC_GRAD).
//
//   gx[j] = c0 * (p[j+d] - p[j-d]) + c1 * (p[j+2d] - p[j-2d])
//
// with the taps clamped at the block edge and a larger coefficient pair on the
// boundary columns/rows, then a signed round-by-7 and a symmetric clamp.
// ---------------------------------------------------------------------------

// The rounding shift has to be an immediate, so mirror bicubic_bits here.
enum { kGradBits = 7 };

static inline int16x8_t grad_round_clamp(int32x4_t lo, int32x4_t hi) {
  const int32x4_t zero = vdupq_n_s32(0);
  const int32x4_t rnd = vdupq_n_s32(1 << (kGradBits - 1));
  const int32x4_t cl = vdupq_n_s32(OPFL_GRAD_CLAMP_VAL);
  const int32x4_t lo_neg = vcltq_s32(lo, zero);
  const int32x4_t hi_neg = vcltq_s32(hi, zero);
  int32x4_t lo_r = vminq_s32(
      vshrq_n_s32(vaddq_s32(vabsq_s32(lo), rnd), kGradBits), cl);
  int32x4_t hi_r = vminq_s32(
      vshrq_n_s32(vaddq_s32(vabsq_s32(hi), rnd), kGradBits), cl);
  lo_r = vbslq_s32(lo_neg, vnegq_s32(lo_r), lo_r);
  hi_r = vbslq_s32(hi_neg, vnegq_s32(hi_r), hi_r);
  return vcombine_s16(vmovn_s32(lo_r), vmovn_s32(hi_r));
}

// Accumulates c0 * (a0 - b0) + c1 * (a1 - b1) over four int16 lanes.
static inline int32x4_t grad_acc(int16x4_t a0, int16x4_t b0, int16x4_t a1,
                                 int16x4_t b1, int32_t c0, int32_t c1) {
  int32x4_t acc = vmull_n_s16(a0, (int16_t)c0);
  acc = vmlsl_n_s16(acc, b0, (int16_t)c0);
  acc = vmlal_n_s16(acc, a1, (int16_t)c1);
  acc = vmlsl_n_s16(acc, b1, (int16_t)c1);
  return acc;
}

static inline int16_t grad_scalar(const int16_t *s, int ia0, int ib0, int ia1,
                                  int ib1, int32_t c0, int32_t c1) {
  const int32_t temp = c0 * (int32_t)(s[ia0] - s[ib0]) +
                       c1 * (int32_t)(s[ia1] - s[ib1]);
  const int32_t mag = (temp < 0 ? -temp : temp) + (1 << (kGradBits - 1));
  int32_t r = mag >> kGradBits;
  if (r > OPFL_GRAD_CLAMP_VAL) r = OPFL_GRAD_CLAMP_VAL;
  return (int16_t)(temp < 0 ? -r : r);
}

// One horizontal-gradient column with the C's tap clamping and the boundary
// coefficient pair selected exactly as in the reference.
static inline int16_t grad_x_col(const int16_t *row, int j, int bw, int32_t c0b,
                                 int32_t c1b, int32_t c0i, int32_t c1i) {
  const int in = AVMMIN(j + 1, bw - 1), ip = AVMMAX(j - 1, 0);
  const int in2 = AVMMIN(j + 2, bw - 1), ip2 = AVMMAX(j - 2, 0);
  const int isb = (j + 1 > bw - 1 || j - 1 < 0);
  return grad_scalar(row, in, ip, in2, ip2, isb ? c0b : c0i,
                     isb ? c1b : c1i);
}

void av2_bicubic_grad_interpolation_highbd_neon(const int16_t *pred_src,
                                                int16_t *x_grad,
                                                int16_t *y_grad,
                                                const int stride, const int bw,
                                                const int bh) {
  assert(bicubic_bits == kGradBits);
  const int32_t c0i = coeffs_bicubic[SUBPEL_GRAD_DELTA_BITS][0][0];
  const int32_t c1i = coeffs_bicubic[SUBPEL_GRAD_DELTA_BITS][1][0];
  const int32_t c0b = coeffs_bicubic[SUBPEL_GRAD_DELTA_BITS][0][1];
  const int32_t c1b = coeffs_bicubic[SUBPEL_GRAD_DELTA_BITS][1][1];

  for (int i = 0; i < bh; ++i) {
    const int16_t *const row = pred_src + i * stride;
    int16_t *const xr = x_grad + i * stride;

    // ---- horizontal gradient -------------------------------------------
    // The C clamps each tap to [0, bw-1] at every column, so only
    // 2 <= j <= bw-3 is free of clamping; the boundary pair of coefficients is
    // selected for j == 0 and j == bw-1.
    if (bw <= 5) {
      for (int j = 0; j < bw; ++j)
        xr[j] = grad_x_col(row, j, bw, c0b, c1b, c0i, c1i);
    } else {
      xr[0] = grad_x_col(row, 0, bw, c0b, c1b, c0i, c1i);
      xr[1] = grad_x_col(row, 1, bw, c0b, c1b, c0i, c1i);
      int j = 2;
      for (; j + 8 <= bw - 2; j += 8) {
        const int16x8_t p1 = vld1q_s16(row + j + 1);
        const int16x8_t m1 = vld1q_s16(row + j - 1);
        const int16x8_t p2 = vld1q_s16(row + j + 2);
        const int16x8_t m2 = vld1q_s16(row + j - 2);
        const int32x4_t lo = grad_acc(vget_low_s16(p1), vget_low_s16(m1),
                                      vget_low_s16(p2), vget_low_s16(m2), c0i,
                                      c1i);
        const int32x4_t hi = grad_acc(vget_high_s16(p1), vget_high_s16(m1),
                                      vget_high_s16(p2), vget_high_s16(m2), c0i,
                                      c1i);
        vst1q_s16(xr + j, grad_round_clamp(lo, hi));
      }
      for (; j <= bw - 3; ++j) {
        xr[j] = grad_scalar(row, j + 1, j - 1, j + 2, j - 2, c0i, c1i);
      }
      xr[bw - 2] = grad_x_col(row, bw - 2, bw, c0b, c1b, c0i, c1i);
      xr[bw - 1] = grad_x_col(row, bw - 1, bw, c0b, c1b, c0i, c1i);
    }

    // ---- vertical gradient ---------------------------------------------
    const int ip1 = AVMMIN(i + 1, bh - 1);
    const int ip2 = AVMMIN(i + 2, bh - 1);
    const int im1 = AVMMAX(i - 1, 0);
    const int im2 = AVMMAX(i - 2, 0);
    const int32_t c0 = (i + 1 > bh - 1 || i - 1 < 0) ? c0b : c0i;
    const int32_t c1 = (i + 1 > bh - 1 || i - 1 < 0) ? c1b : c1i;
    const int16_t *const rp1 = pred_src + ip1 * stride;
    const int16_t *const rp2 = pred_src + ip2 * stride;
    const int16_t *const rm1 = pred_src + im1 * stride;
    const int16_t *const rm2 = pred_src + im2 * stride;
    int16_t *const yr = y_grad + i * stride;
    int j = 0;
    for (; j + 8 <= bw; j += 8) {
      const int32x4_t lo =
          grad_acc(vget_low_s16(vld1q_s16(rp1 + j)),
                   vget_low_s16(vld1q_s16(rm1 + j)),
                   vget_low_s16(vld1q_s16(rp2 + j)),
                   vget_low_s16(vld1q_s16(rm2 + j)), c0, c1);
      const int32x4_t hi =
          grad_acc(vget_high_s16(vld1q_s16(rp1 + j)),
                   vget_high_s16(vld1q_s16(rm1 + j)),
                   vget_high_s16(vld1q_s16(rp2 + j)),
                   vget_high_s16(vld1q_s16(rm2 + j)), c0, c1);
      vst1q_s16(yr + j, grad_round_clamp(lo, hi));
    }
    for (; j < bw; ++j) {
      const int32_t temp =
          c0 * (int32_t)(rp1[j] - rm1[j]) + c1 * (int32_t)(rp2[j] - rm2[j]);
      const int32_t mag = (temp < 0 ? -temp : temp) + (1 << (kGradBits - 1));
      int32_t r = mag >> kGradBits;
      if (r > OPFL_GRAD_CLAMP_VAL) r = OPFL_GRAD_CLAMP_VAL;
      yr[j] = (int16_t)(temp < 0 ? -r : r);
    }
  }
}

void av2_build_compound_diffwtd_mask_highbd_neon(
    uint8_t *mask, DIFFWTD_MASK_TYPE mask_type, const uint16_t *src0,
    int src0_stride, const uint16_t *src1, int src1_stride, int h, int w,
    int bd) {
  assert(bd == 8 || bd == 10 || bd == 12);
  assert(mask_type == DIFFWTD_38 || mask_type == DIFFWTD_38_INV);
  const int shift = bd - 4;
  const int16x8_t vshift = vdupq_n_s16((int16_t)(-shift));
  const uint16x8_t vmax_diff = vdupq_n_u16(64 - 38);
  const uint8x8_t v38 = vdup_n_u8(38);
  const uint8x8_t v64 = vdup_n_u8(AVM_BLEND_A64_MAX_ALPHA);
  const uint8x8_t inv_sel =
      mask_type == DIFFWTD_38 ? vdup_n_u8(255) : vdup_n_u8(0);
  for (int i = 0; i < h; ++i) {
    int j = 0;
    for (; j + 16 <= w; j += 16) {
      uint16x8_t d0 = vabdq_u16(vld1q_u16(src0 + j), vld1q_u16(src1 + j));
      uint16x8_t d1 =
          vabdq_u16(vld1q_u16(src0 + j + 8), vld1q_u16(src1 + j + 8));
      d0 = vminq_u16(vshlq_u16(d0, vshift), vmax_diff);
      d1 = vminq_u16(vshlq_u16(d1, vshift), vmax_diff);
      uint8x8_t m0 = vmin_u8(vadd_u8(vmovn_u16(d0), v38), v64);
      uint8x8_t m1 = vmin_u8(vadd_u8(vmovn_u16(d1), v38), v64);
      m0 = vbsl_u8(inv_sel, m0, vsub_u8(v64, m0));
      m1 = vbsl_u8(inv_sel, m1, vsub_u8(v64, m1));
      vst1q_u8(mask + j, vcombine_u8(m0, m1));
    }
    for (; j + 8 <= w; j += 8) {
      uint16x8_t diff =
          vabdq_u16(vld1q_u16(src0 + j), vld1q_u16(src1 + j));
      diff = vminq_u16(vshlq_u16(diff, vshift), vmax_diff);
      uint8x8_t m = vmin_u8(vadd_u8(vmovn_u16(diff), v38), v64);
      m = vbsl_u8(inv_sel, m, vsub_u8(v64, m));
      vst1_u8(mask + j, m);
    }
    for (; j < w; ++j) {
      const int bd_shift = bd - 8;
      const int diff =
          (abs((int)src0[j] - (int)src1[j]) >> bd_shift) / DIFF_FACTOR;
      unsigned int m = (unsigned int)(38 + diff);
      if (m > AVM_BLEND_A64_MAX_ALPHA) m = AVM_BLEND_A64_MAX_ALPHA;
      mask[j] = (uint8_t)(mask_type == DIFFWTD_38
                              ? m
                              : AVM_BLEND_A64_MAX_ALPHA - m);
    }
    src0 += src0_stride;
    src1 += src1_stride;
    mask += w;
  }
}
