/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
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
#include <stdint.h>

#include "config/avm_config.h"
#include "config/avm_dsp_rtcd.h"

#include "avm_dsp/avm_dsp_common.h"

#include "av2/common/av2_common_int.h"

#if CONFIG_AV2_ENCODER

void avm_highbd_comp_avg_upsampled_pred_neon(
    MACROBLOCKD *xd, const struct AV2Common *const cm, int mi_row, int mi_col,
    const MV *const mv, uint16_t *comp_pred, const uint16_t *pred, int width,
    int height, int subpel_x_q3, int subpel_y_q3, const uint16_t *ref,
    int ref_stride, int bd, int subpel_search, int is_scaled_ref) {
  avm_highbd_upsampled_pred(xd, cm, mi_row, mi_col, mv, comp_pred, width,
                            height, subpel_x_q3, subpel_y_q3, ref, ref_stride,
                            bd, subpel_search, is_scaled_ref);
  assert(!(width * height & 7));
  const int n = width * height;
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const uint16x8_t s = vld1q_u16(comp_pred + i);
    const uint16x8_t p = vld1q_u16(pred + i);
    vst1q_u16(comp_pred + i, vrhaddq_u16(s, p));
  }
  for (; i < n; ++i) {
    comp_pred[i] = ROUND_POWER_OF_TWO(pred[i] + comp_pred[i], 1);
  }
}

void avm_highbd_cwp_upsampled_neon(
    MACROBLOCKD *xd, const struct AV2Common *const cm, int mi_row, int mi_col,
    const MV *const mv, uint16_t *comp_pred, const uint16_t *pred, int width,
    int height, int subpel_x_q3, int subpel_y_q3, const uint16_t *ref,
    int ref_stride, int bd, const CWP_PARAMS *cwp_param, int subpel_search,
    int is_scaled_ref) {
  avm_highbd_upsampled_pred(xd, cm, mi_row, mi_col, mv, comp_pred, width,
                            height, subpel_x_q3, subpel_y_q3, ref, ref_stride,
                            bd, subpel_search, is_scaled_ref);
  assert(!(width * height & 7));
  const int fwd_offset = cwp_param->fwd_offset;
  const int bck_offset = cwp_param->bck_offset;
  const int16x4_t fwd = vdup_n_s16((int16_t)fwd_offset);
  const int16x4_t bck = vdup_n_s16((int16_t)bck_offset);
  const int32x4_t round = vdupq_n_s32(1 << (DIST_PRECISION_BITS - 1));
  const int n = width * height;
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const int16x8_t sv = vreinterpretq_s16_u16(vld1q_u16(comp_pred + i));
    const int16x8_t pv = vreinterpretq_s16_u16(vld1q_u16(pred + i));

    int32x4_t lo = vmull_s16(vget_low_s16(pv), bck);
    lo = vmlal_s16(lo, vget_low_s16(sv), fwd);
    lo = vshrq_n_s32(vaddq_s32(lo, round), DIST_PRECISION_BITS);

    int32x4_t hi = vmull_s16(vget_high_s16(pv), bck);
    hi = vmlal_s16(hi, vget_high_s16(sv), fwd);
    hi = vshrq_n_s32(vaddq_s32(hi, round), DIST_PRECISION_BITS);

    const uint16x8_t result =
        vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(lo)),
                     vmovn_u32(vreinterpretq_u32_s32(hi)));
    vst1q_u16(comp_pred + i, result);
  }
  for (; i < n; ++i) {
    int tmp = pred[i] * bck_offset + comp_pred[i] * fwd_offset;
    comp_pred[i] = (uint16_t)ROUND_POWER_OF_TWO(tmp, DIST_PRECISION_BITS);
  }
}

/* Fixed-size CDEF block kernels for encoder-certified <= 12-bit samples.
 * Every squared difference is at most 4095^2 and an 8x8 block has only 64
 * samples, so the whole-block 32-bit lane sums stay below 2^31 and need a
 * single final reduction. */
static INLINE uint64_t highbd_mse_4x4_neon(const uint16_t *d, int dstride,
                                           const uint16_t *s, int sstride) {
  const int16x4_t e0 = vreinterpret_s16_u16(vsub_u16(vld1_u16(d), vld1_u16(s)));
  const int16x4_t e1 = vreinterpret_s16_u16(
      vsub_u16(vld1_u16(d + (size_t)dstride), vld1_u16(s + (size_t)sstride)));
  int32x4_t a0 = vmull_s16(e0, e0);
  int32x4_t a1 = vmull_s16(e1, e1);
  const int16x4_t e2 = vreinterpret_s16_u16(
      vsub_u16(vld1_u16(d + (size_t)2 * dstride),
               vld1_u16(s + (size_t)2 * sstride)));
  const int16x4_t e3 = vreinterpret_s16_u16(
      vsub_u16(vld1_u16(d + (size_t)3 * dstride),
               vld1_u16(s + (size_t)3 * sstride)));
  a0 = vmlal_s16(a0, e2, e2);
  a1 = vmlal_s16(a1, e3, e3);
  /* The sum (< 2^31) never saturates; the saturating combine keeps the two
   * accumulation chains independent. */
  const uint32x4_t sum =
      vreinterpretq_u32_s32(vqaddq_s32(a0, a1));
#if defined(__aarch64__)
  return vaddvq_u32(sum);
#else
  const uint64x2_t wide = vpaddlq_u32(sum);
  return vgetq_lane_u64(wide, 0) + vgetq_lane_u64(wide, 1);
#endif
}

static INLINE uint64_t highbd_mse_8x8_neon(const uint16_t *d, int dstride,
                                           const uint16_t *s, int sstride) {
#define MSE8_LOAD(R)                                                           \
  vreinterpretq_s16_u16(vsubq_u16(                                          \
      vld1q_u16(d + (size_t)(R) * dstride),                                 \
      vld1q_u16(s + (size_t)(R) * sstride)))
  const int16x8_t e0 = MSE8_LOAD(0);
  const int16x8_t e1 = MSE8_LOAD(1);
  int32x4_t lo0 = vmull_s16(vget_low_s16(e0), vget_low_s16(e0));
  int32x4_t hi0 = vmull_s16(vget_high_s16(e0), vget_high_s16(e0));
  int32x4_t lo1 = vmull_s16(vget_low_s16(e1), vget_low_s16(e1));
  int32x4_t hi1 = vmull_s16(vget_high_s16(e1), vget_high_s16(e1));
#define MSE8_ACC(R, LO, HI)                                                    \
  do {                                                                         \
    const int16x8_t e = MSE8_LOAD(R);                                          \
    LO = vmlal_s16(LO, vget_low_s16(e), vget_low_s16(e));                      \
    HI = vmlal_s16(HI, vget_high_s16(e), vget_high_s16(e));                    \
  } while (0)
  MSE8_ACC(2, lo0, hi0);
  MSE8_ACC(3, lo1, hi1);
  MSE8_ACC(4, lo0, hi0);
  MSE8_ACC(5, lo1, hi1);
  MSE8_ACC(6, lo0, hi0);
  MSE8_ACC(7, lo1, hi1);
#undef MSE8_ACC
#undef MSE8_LOAD
  /* Each lane holds at most 16 * 4095^2; the four lanes total 64 products,
   * still below 2^31, so the saturating combines never clamp. */
  const int32x4_t sum0 = vqaddq_s32(lo0, hi0);
  const int32x4_t sum1 = vqaddq_s32(lo1, hi1);
  const uint32x4_t sum =
      vreinterpretq_u32_s32(vqaddq_s32(sum0, sum1));
#if defined(__aarch64__)
  return vaddvq_u32(sum);
#else
  const uint64x2_t wide = vpaddlq_u32(sum);
  return vgetq_lane_u64(wide, 0) + vgetq_lane_u64(wide, 1);
#endif
}

uint64_t avm_mse_wxh_16bit_highbd_neon(uint16_t *dst, int dstride,
                                       uint16_t *src, int sstride, int w,
                                       int h) {
  if (w == 8 && h == 8) {
    return highbd_mse_8x8_neon(dst, dstride, src, sstride);
  }
  if (w == 4 && h == 4) {
    return highbd_mse_4x4_neon(dst, dstride, src, sstride);
  }
  // CDEF's block search uses 4x4 .. 8x8 only; anything else goes to C.
  if (w > 64 || (w & 3) != 0) {
    return avm_mse_wxh_16bit_highbd_c(dst, dstride, src, sstride, w, h);
  }
  uint64x2_t acc64 = vdupq_n_u64(0);
  for (int i = 0; i < h; ++i) {
    const uint16_t *d = dst + (size_t)i * dstride;
    const uint16_t *s = src + (size_t)i * sstride;
    uint32x4_t row = vdupq_n_u32(0);
    int j = 0;
    for (; j + 8 <= w; j += 8) {
      const int16x8_t e = vreinterpretq_s16_u16(
          vsubq_u16(vld1q_u16(d + j), vld1q_u16(s + j)));
      row = vaddq_u32(row, vreinterpretq_u32_s32(
                               vmull_s16(vget_low_s16(e), vget_low_s16(e))));
      row = vaddq_u32(
          row, vreinterpretq_u32_s32(vmull_high_s16(e, e)));
    }
    for (; j + 4 <= w; j += 4) {
      const int16x4_t e = vreinterpret_s16_u16(
          vsub_u16(vld1_u16(d + j), vld1_u16(s + j)));
      row = vaddq_u32(row,
                      vreinterpretq_u32_s32(vmull_s16(e, e)));
    }
    // Widen per row so the 32-bit lanes cannot overflow for any w h <= 64.
    acc64 = vaddq_u64(acc64, vmovl_u32(vget_low_u32(row)));
    acc64 = vaddq_u64(acc64, vmovl_u32(vget_high_u32(row)));
  }
  return vgetq_lane_u64(acc64, 0) + vgetq_lane_u64(acc64, 1);
}

#endif  // CONFIG_AV2_ENCODER
