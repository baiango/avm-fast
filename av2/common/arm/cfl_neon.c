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
#include <stdint.h>

#include "config/av2_rtcd.h"

#include "av2/common/cfl.h"

static INLINE void vldsubstq_s16(int16_t *dst, const uint16_t *src, int offset,
                                 int16x8_t sub) {
  vst1q_s16(dst + offset,
            vsubq_s16(vreinterpretq_s16_u16(vld1q_u16(src + offset)), sub));
}

static INLINE uint16x8_t vldaddq_u16(const uint16_t *buf, size_t offset) {
  return vaddq_u16(vld1q_u16(buf), vld1q_u16(buf + offset));
}

// Store half of a vector.
static INLINE void vsth_u16(uint16_t *ptr, uint16x4_t val) {
  *((uint32_t *)ptr) = vreinterpret_u32_u16(val)[0];
}

#ifndef __aarch64__
uint16x8_t vpaddq_u16(uint16x8_t a, uint16x8_t b) {
  return vcombine_u16(vpadd_u16(vget_low_u16(a), vget_high_u16(a)),
                      vpadd_u16(vget_low_u16(b), vget_high_u16(b)));
}
#endif

static void cfl_luma_subsampling_420_hbd_neon(const uint16_t *input,
                                              int input_stride,
                                              uint16_t *pred_buf_q3, int width,
                                              int height) {
  const uint16_t *end = pred_buf_q3 + (height >> 1) * CFL_BUF_LINE;
  const int luma_stride = input_stride << 1;
  do {
    if (width == 4) {
      const uint16x4_t top = vld1_u16(input);
      const uint16x4_t bot = vld1_u16(input + input_stride);
      const uint16x4_t sum = vadd_u16(top, bot);
      const uint16x4_t hsum = vpadd_u16(sum, sum);
      vsth_u16(pred_buf_q3, vshl_n_u16(hsum, 1));
    } else if (width < 32) {
      const uint16x8_t top = vld1q_u16(input);
      const uint16x8_t bot = vld1q_u16(input + input_stride);
      const uint16x8_t sum = vaddq_u16(top, bot);
      if (width == 8) {
        const uint16x4_t hsum = vget_low_u16(vpaddq_u16(sum, sum));
        vst1_u16(pred_buf_q3, vshl_n_u16(hsum, 1));
      } else {
        const uint16x8_t top_1 = vld1q_u16(input + 8);
        const uint16x8_t bot_1 = vld1q_u16(input + 8 + input_stride);
        const uint16x8_t sum_1 = vaddq_u16(top_1, bot_1);
        const uint16x8_t hsum = vpaddq_u16(sum, sum_1);
        vst1q_u16(pred_buf_q3, vshlq_n_u16(hsum, 1));
      }
    } else {
      const uint16x8x4_t top = vld4q_u16(input);
      const uint16x8x4_t bot = vld4q_u16(input + input_stride);
      // equivalent to a vpaddq_u16 (because vld4q interleaves)
      const uint16x8_t top_0 = vaddq_u16(top.val[0], top.val[1]);
      // equivalent to a vpaddq_u16 (because vld4q interleaves)
      const uint16x8_t bot_0 = vaddq_u16(bot.val[0], bot.val[1]);
      // equivalent to a vpaddq_u16 (because vld4q interleaves)
      const uint16x8_t top_1 = vaddq_u16(top.val[2], top.val[3]);
      // equivalent to a vpaddq_u16 (because vld4q interleaves)
      const uint16x8_t bot_1 = vaddq_u16(bot.val[2], bot.val[3]);
      uint16x8x2_t sum;
      sum.val[0] = vshlq_n_u16(vaddq_u16(top_0, bot_0), 1);
      sum.val[1] = vshlq_n_u16(vaddq_u16(top_1, bot_1), 1);
      vst2q_u16(pred_buf_q3, sum);
    }
    input += luma_stride;
  } while ((pred_buf_q3 += CFL_BUF_LINE) < end);
}

static void cfl_luma_subsampling_422_hbd_neon(const uint16_t *input,
                                              int input_stride,
                                              uint16_t *pred_buf_q3, int width,
                                              int height) {
  const uint16_t *end = pred_buf_q3 + height * CFL_BUF_LINE;
  do {
    if (width == 4) {
      const uint16x4_t top = vld1_u16(input);
      const uint16x4_t hsum = vpadd_u16(top, top);
      vsth_u16(pred_buf_q3, vshl_n_u16(hsum, 2));
    } else if (width == 8) {
      const uint16x4x2_t top = vld2_u16(input);
      // equivalent to a vpadd_u16 (because vld2 interleaves)
      const uint16x4_t hsum = vadd_u16(top.val[0], top.val[1]);
      vst1_u16(pred_buf_q3, vshl_n_u16(hsum, 2));
    } else if (width == 16) {
      const uint16x8x2_t top = vld2q_u16(input);
      // equivalent to a vpaddq_u16 (because vld2q interleaves)
      const uint16x8_t hsum = vaddq_u16(top.val[0], top.val[1]);
      vst1q_u16(pred_buf_q3, vshlq_n_u16(hsum, 2));
    } else {
      const uint16x8x4_t top = vld4q_u16(input);
      // equivalent to a vpaddq_u16 (because vld4q interleaves)
      const uint16x8_t hsum_0 = vaddq_u16(top.val[0], top.val[1]);
      // equivalent to a vpaddq_u16 (because vld4q interleaves)
      const uint16x8_t hsum_1 = vaddq_u16(top.val[2], top.val[3]);
      uint16x8x2_t result = { { vshlq_n_u16(hsum_0, 2),
                                vshlq_n_u16(hsum_1, 2) } };
      vst2q_u16(pred_buf_q3, result);
    }
    input += input_stride;
  } while ((pred_buf_q3 += CFL_BUF_LINE) < end);
}

static void cfl_luma_subsampling_444_hbd_neon(const uint16_t *input,
                                              int input_stride,
                                              uint16_t *pred_buf_q3, int width,
                                              int height) {
  const uint16_t *end = pred_buf_q3 + height * CFL_BUF_LINE;
  do {
    if (width == 4) {
      const uint16x4_t top = vld1_u16(input);
      vst1_u16(pred_buf_q3, vshl_n_u16(top, 3));
    } else if (width == 8) {
      const uint16x8_t top = vld1q_u16(input);
      vst1q_u16(pred_buf_q3, vshlq_n_u16(top, 3));
    } else if (width == 16) {
      uint16x8x2_t top = vld2q_u16(input);
      top.val[0] = vshlq_n_u16(top.val[0], 3);
      top.val[1] = vshlq_n_u16(top.val[1], 3);
      vst2q_u16(pred_buf_q3, top);
    } else {
      uint16x8x4_t top = vld4q_u16(input);
      top.val[0] = vshlq_n_u16(top.val[0], 3);
      top.val[1] = vshlq_n_u16(top.val[1], 3);
      top.val[2] = vshlq_n_u16(top.val[2], 3);
      top.val[3] = vshlq_n_u16(top.val[3], 3);
      vst4q_u16(pred_buf_q3, top);
    }
    input += input_stride;
  } while ((pred_buf_q3 += CFL_BUF_LINE) < end);
}

CFL_GET_SUBSAMPLE_FUNCTION_NEON(neon)

static INLINE void subtract_average_neon(const uint16_t *src, int16_t *dst,
                                         int width, int height,
                                         int round_offset,
                                         const int num_pel_log2) {
  const uint16_t *const end = src + height * CFL_BUF_LINE;

  // Round offset is not needed, because NEON will handle the rounding.
  (void)round_offset;

  // To optimize the use of the CPU pipeline, we process 4 rows per iteration
  const int step = 4 * CFL_BUF_LINE;

  // At this stage, the prediction buffer contains scaled reconstructed luma
  // pixels, which are positive integer and only require 15 bits. By using
  // unsigned integer for the sum, we can do one addition operation inside 16
  // bits (8 lanes) before having to convert to 32 bits (4 lanes).
  const uint16_t *sum_buf = src;
  uint32x4_t sum_32x4 = { 0, 0, 0, 0 };
  do {
    // For all widths, we load, add and combine the data so it fits in 4 lanes.
    if (width == 4) {
      const uint16x4_t a0 =
          vadd_u16(vld1_u16(sum_buf), vld1_u16(sum_buf + CFL_BUF_LINE));
      const uint16x4_t a1 = vadd_u16(vld1_u16(sum_buf + 2 * CFL_BUF_LINE),
                                     vld1_u16(sum_buf + 3 * CFL_BUF_LINE));
      sum_32x4 = vaddq_u32(sum_32x4, vaddl_u16(a0, a1));
    } else if (width == 8) {
      const uint16x8_t a0 = vldaddq_u16(sum_buf, CFL_BUF_LINE);
      const uint16x8_t a1 =
          vldaddq_u16(sum_buf + 2 * CFL_BUF_LINE, CFL_BUF_LINE);
      sum_32x4 = vpadalq_u16(sum_32x4, a0);
      sum_32x4 = vpadalq_u16(sum_32x4, a1);
    } else {
      const uint16x8_t row0 = vldaddq_u16(sum_buf, 8);
      const uint16x8_t row1 = vldaddq_u16(sum_buf + CFL_BUF_LINE, 8);
      const uint16x8_t row2 = vldaddq_u16(sum_buf + 2 * CFL_BUF_LINE, 8);
      const uint16x8_t row3 = vldaddq_u16(sum_buf + 3 * CFL_BUF_LINE, 8);
      sum_32x4 = vpadalq_u16(sum_32x4, row0);
      sum_32x4 = vpadalq_u16(sum_32x4, row1);
      sum_32x4 = vpadalq_u16(sum_32x4, row2);
      sum_32x4 = vpadalq_u16(sum_32x4, row3);

      if (width == 32) {
        const uint16x8_t row0_1 = vldaddq_u16(sum_buf + 16, 8);
        const uint16x8_t row1_1 = vldaddq_u16(sum_buf + CFL_BUF_LINE + 16, 8);
        const uint16x8_t row2_1 =
            vldaddq_u16(sum_buf + 2 * CFL_BUF_LINE + 16, 8);
        const uint16x8_t row3_1 =
            vldaddq_u16(sum_buf + 3 * CFL_BUF_LINE + 16, 8);

        sum_32x4 = vpadalq_u16(sum_32x4, row0_1);
        sum_32x4 = vpadalq_u16(sum_32x4, row1_1);
        sum_32x4 = vpadalq_u16(sum_32x4, row2_1);
        sum_32x4 = vpadalq_u16(sum_32x4, row3_1);
      }
    }
    sum_buf += step;
  } while (sum_buf < end);

  // Permute and add in such a way that each lane contains the block sum.
  // [A+C+B+D, B+D+A+C, C+A+D+B, D+B+C+A]
#ifdef __aarch64__
  sum_32x4 = vpaddq_u32(sum_32x4, sum_32x4);
  sum_32x4 = vpaddq_u32(sum_32x4, sum_32x4);
#else
  uint32x4_t flip =
      vcombine_u32(vget_high_u32(sum_32x4), vget_low_u32(sum_32x4));
  sum_32x4 = vaddq_u32(sum_32x4, flip);
  sum_32x4 = vaddq_u32(sum_32x4, vrev64q_u32(sum_32x4));
#endif

  // Computing the average could be done using scalars, but getting off the NEON
  // engine introduces latency, so we use vqrshrn.
  int16x4_t avg_16x4;
  // Constant propagation makes for some ugly code.
  switch (num_pel_log2) {
    case 4: avg_16x4 = vreinterpret_s16_u16(vqrshrn_n_u32(sum_32x4, 4)); break;
    case 5: avg_16x4 = vreinterpret_s16_u16(vqrshrn_n_u32(sum_32x4, 5)); break;
    case 6: avg_16x4 = vreinterpret_s16_u16(vqrshrn_n_u32(sum_32x4, 6)); break;
    case 7: avg_16x4 = vreinterpret_s16_u16(vqrshrn_n_u32(sum_32x4, 7)); break;
    case 8: avg_16x4 = vreinterpret_s16_u16(vqrshrn_n_u32(sum_32x4, 8)); break;
    case 9: avg_16x4 = vreinterpret_s16_u16(vqrshrn_n_u32(sum_32x4, 9)); break;
    case 10:
      avg_16x4 = vreinterpret_s16_u16(vqrshrn_n_u32(sum_32x4, 10));
      break;
    case 11:
      avg_16x4 = vreinterpret_s16_u16(vqrshrn_n_u32(sum_32x4, 11));
      break;
    case 12:
      avg_16x4 = vreinterpret_s16_u16(vqrshrn_n_u32(sum_32x4, 12));
      break;
    default: assert(0);
  }

  if (width == 4) {
    do {
      vst1_s16(dst, vsub_s16(vreinterpret_s16_u16(vld1_u16(src)), avg_16x4));
      src += CFL_BUF_LINE;
      dst += CFL_BUF_LINE;
    } while (src < end);
  } else {
    const int16x8_t avg_16x8 = vcombine_s16(avg_16x4, avg_16x4);
    do {
      vldsubstq_s16(dst, src, 0, avg_16x8);
      vldsubstq_s16(dst, src, CFL_BUF_LINE, avg_16x8);
      vldsubstq_s16(dst, src, 2 * CFL_BUF_LINE, avg_16x8);
      vldsubstq_s16(dst, src, 3 * CFL_BUF_LINE, avg_16x8);

      if (width > 8) {
        vldsubstq_s16(dst, src, 8, avg_16x8);
        vldsubstq_s16(dst, src, 8 + CFL_BUF_LINE, avg_16x8);
        vldsubstq_s16(dst, src, 8 + 2 * CFL_BUF_LINE, avg_16x8);
        vldsubstq_s16(dst, src, 8 + 3 * CFL_BUF_LINE, avg_16x8);
      }
      if (width == 32) {
        vldsubstq_s16(dst, src, 16, avg_16x8);
        vldsubstq_s16(dst, src, 16 + CFL_BUF_LINE, avg_16x8);
        vldsubstq_s16(dst, src, 16 + 2 * CFL_BUF_LINE, avg_16x8);
        vldsubstq_s16(dst, src, 16 + 3 * CFL_BUF_LINE, avg_16x8);
        vldsubstq_s16(dst, src, 24, avg_16x8);
        vldsubstq_s16(dst, src, 24 + CFL_BUF_LINE, avg_16x8);
        vldsubstq_s16(dst, src, 24 + 2 * CFL_BUF_LINE, avg_16x8);
        vldsubstq_s16(dst, src, 24 + 3 * CFL_BUF_LINE, avg_16x8);
      }
      src += step;
      dst += step;
    } while (src < end);
  }
}

CFL_SUB_AVG_FN(neon)

// Saturating negate 16-bit integers in a when the corresponding signed 16-bit
// integer in b is negative.
// Notes:
//   * Negating INT16_MIN results in INT16_MIN. However, this cannot occur in
//   practice, as scaled_luma is the multiplication of two absolute values.
//   * In the Intel equivalent, elements in a are zeroed out when the
//   corresponding elements in b are zero. Because vsign is used twice in a
//   row, with b in the first call becoming a in the second call, there's no
//   impact from not zeroing out.
static int16x4_t vsign_s16(int16x4_t a, int16x4_t b) {
  const int16x4_t mask = vshr_n_s16(b, 15);
  return veor_s16(vadd_s16(a, mask), mask);
}

// Saturating negate 16-bit integers in a when the corresponding signed 16-bit
// integer in b is negative.
// Notes:
//   * Negating INT16_MIN results in INT16_MIN. However, this cannot occur in
//   practice, as scaled_luma is the multiplication of two absolute values.
//   * In the Intel equivalent, elements in a are zeroed out when the
//   corresponding elements in b are zero. Because vsignq is used twice in a
//   row, with b in the first call becoming a in the second call, there's no
//   impact from not zeroing out.
static int16x8_t vsignq_s16(int16x8_t a, int16x8_t b) {
  const int16x8_t mask = vshrq_n_s16(b, 15);
  return veorq_s16(vaddq_s16(a, mask), mask);
}

static INLINE int16x4_t predict_w4(const int16_t *pred_buf_q3,
                                   int16x4_t alpha_sign, int abs_alpha_q12,
                                   int16x4_t dc) {
  const int16x4_t ac_q3 = vld1_s16(pred_buf_q3);
  const int16x4_t ac_sign = veor_s16(alpha_sign, ac_q3);
  int16x4_t scaled_luma = vqrdmulh_n_s16(vabs_s16(ac_q3), abs_alpha_q12);
  return vadd_s16(vsign_s16(scaled_luma, ac_sign), dc);
}

static INLINE int16x8_t predict_w8(const int16_t *pred_buf_q3,
                                   int16x8_t alpha_sign, int abs_alpha_q12,
                                   int16x8_t dc) {
  const int16x8_t ac_q3 = vld1q_s16(pred_buf_q3);
  const int16x8_t ac_sign = veorq_s16(alpha_sign, ac_q3);
  int16x8_t scaled_luma = vqrdmulhq_n_s16(vabsq_s16(ac_q3), abs_alpha_q12);
  return vaddq_s16(vsignq_s16(scaled_luma, ac_sign), dc);
}

static INLINE int16x8x2_t predict_w16(const int16_t *pred_buf_q3,
                                      int16x8_t alpha_sign, int abs_alpha_q12,
                                      int16x8_t dc) {
  // vld2q_s16 interleaves, which is not useful for prediction. vst1q_s16_x2
  // does not interleave, but is not currently available in the compilier used
  // by the AVM build system.
  const int16x8x2_t ac_q3 = vld2q_s16(pred_buf_q3);
  const int16x8_t ac_sign_0 = veorq_s16(alpha_sign, ac_q3.val[0]);
  const int16x8_t ac_sign_1 = veorq_s16(alpha_sign, ac_q3.val[1]);
  const int16x8_t scaled_luma_0 =
      vqrdmulhq_n_s16(vabsq_s16(ac_q3.val[0]), abs_alpha_q12);
  const int16x8_t scaled_luma_1 =
      vqrdmulhq_n_s16(vabsq_s16(ac_q3.val[1]), abs_alpha_q12);
  int16x8x2_t result;
  result.val[0] = vaddq_s16(vsignq_s16(scaled_luma_0, ac_sign_0), dc);
  result.val[1] = vaddq_s16(vsignq_s16(scaled_luma_1, ac_sign_1), dc);
  return result;
}

static INLINE int16x8x4_t predict_w32(const int16_t *pred_buf_q3,
                                      int16x8_t alpha_sign, int abs_alpha_q12,
                                      int16x8_t dc) {
  // vld4q_s16 interleaves, which is not useful for prediction. vst1q_s16_x4
  // does not interleave, but is not currently available in the compilier used
  // by the AVM build system.
  const int16x8x4_t ac_q3 = vld4q_s16(pred_buf_q3);
  const int16x8_t ac_sign_0 = veorq_s16(alpha_sign, ac_q3.val[0]);
  const int16x8_t ac_sign_1 = veorq_s16(alpha_sign, ac_q3.val[1]);
  const int16x8_t ac_sign_2 = veorq_s16(alpha_sign, ac_q3.val[2]);
  const int16x8_t ac_sign_3 = veorq_s16(alpha_sign, ac_q3.val[3]);
  const int16x8_t scaled_luma_0 =
      vqrdmulhq_n_s16(vabsq_s16(ac_q3.val[0]), abs_alpha_q12);
  const int16x8_t scaled_luma_1 =
      vqrdmulhq_n_s16(vabsq_s16(ac_q3.val[1]), abs_alpha_q12);
  const int16x8_t scaled_luma_2 =
      vqrdmulhq_n_s16(vabsq_s16(ac_q3.val[2]), abs_alpha_q12);
  const int16x8_t scaled_luma_3 =
      vqrdmulhq_n_s16(vabsq_s16(ac_q3.val[3]), abs_alpha_q12);
  int16x8x4_t result;
  result.val[0] = vaddq_s16(vsignq_s16(scaled_luma_0, ac_sign_0), dc);
  result.val[1] = vaddq_s16(vsignq_s16(scaled_luma_1, ac_sign_1), dc);
  result.val[2] = vaddq_s16(vsignq_s16(scaled_luma_2, ac_sign_2), dc);
  result.val[3] = vaddq_s16(vsignq_s16(scaled_luma_3, ac_sign_3), dc);
  return result;
}

static INLINE uint16x4_t clamp_s16(int16x4_t a, int16x4_t max) {
  return vreinterpret_u16_s16(vmax_s16(vmin_s16(a, max), vdup_n_s16(0)));
}

static INLINE uint16x8_t clampq_s16(int16x8_t a, int16x8_t max) {
  return vreinterpretq_u16_s16(vmaxq_s16(vminq_s16(a, max), vdupq_n_s16(0)));
}

static INLINE uint16x8x2_t clamp2q_s16(int16x8x2_t a, int16x8_t max) {
  uint16x8x2_t result;
  result.val[0] = vreinterpretq_u16_s16(
      vmaxq_s16(vminq_s16(a.val[0], max), vdupq_n_s16(0)));
  result.val[1] = vreinterpretq_u16_s16(
      vmaxq_s16(vminq_s16(a.val[1], max), vdupq_n_s16(0)));
  return result;
}

static INLINE uint16x8x4_t clamp4q_s16(int16x8x4_t a, int16x8_t max) {
  uint16x8x4_t result;
  result.val[0] = vreinterpretq_u16_s16(
      vmaxq_s16(vminq_s16(a.val[0], max), vdupq_n_s16(0)));
  result.val[1] = vreinterpretq_u16_s16(
      vmaxq_s16(vminq_s16(a.val[1], max), vdupq_n_s16(0)));
  result.val[2] = vreinterpretq_u16_s16(
      vmaxq_s16(vminq_s16(a.val[2], max), vdupq_n_s16(0)));
  result.val[3] = vreinterpretq_u16_s16(
      vmaxq_s16(vminq_s16(a.val[3], max), vdupq_n_s16(0)));
  return result;
}

static INLINE void av2_cfl_predict_hbd_neon(const int16_t *pred_buf_q3,
                                            uint16_t *dst, int dst_stride,
                                            int alpha_q3, int bd, int width,
                                            int height) {
  const int max = (1 << bd) - 1;
  const int16_t abs_alpha_q12 = abs(alpha_q3) << (9 - CFL_ADD_BITS_ALPHA);
  const int16_t *const end = pred_buf_q3 + height * CFL_BUF_LINE;
  if (width == 4) {
    const int16x4_t alpha_sign = vdup_n_s16(alpha_q3);
    const int16x4_t dc = vdup_n_s16(*dst);
    const int16x4_t max_16x4 = vdup_n_s16(max);
    do {
      const int16x4_t scaled_luma =
          predict_w4(pred_buf_q3, alpha_sign, abs_alpha_q12, dc);
      vst1_u16(dst, clamp_s16(scaled_luma, max_16x4));
      dst += dst_stride;
    } while ((pred_buf_q3 += CFL_BUF_LINE) < end);
  } else {
    const int16x8_t alpha_sign = vdupq_n_s16(alpha_q3);
    const int16x8_t dc = vdupq_n_s16(*dst);
    const int16x8_t max_16x8 = vdupq_n_s16(max);
    do {
      if (width == 8) {
        const int16x8_t pred =
            predict_w8(pred_buf_q3, alpha_sign, abs_alpha_q12, dc);
        vst1q_u16(dst, clampq_s16(pred, max_16x8));
      } else if (width == 16) {
        const int16x8x2_t pred =
            predict_w16(pred_buf_q3, alpha_sign, abs_alpha_q12, dc);
        vst2q_u16(dst, clamp2q_s16(pred, max_16x8));
      } else {
        const int16x8x4_t pred =
            predict_w32(pred_buf_q3, alpha_sign, abs_alpha_q12, dc);
        vst4q_u16(dst, clamp4q_s16(pred, max_16x8));
      }
      dst += dst_stride;
    } while ((pred_buf_q3 += CFL_BUF_LINE) < end);
  }
}

static INLINE int16x8x2_t predict_w16_dc(const int16_t *pred_buf_q3,
                                         int16x8_t alpha_sign,
                                         int abs_alpha_q12,
                                         int16x8x2_t dc) {
  const int16x8x2_t ac_q3 = vld2q_s16(pred_buf_q3);
  const int16x8_t ac_sign_0 = veorq_s16(alpha_sign, ac_q3.val[0]);
  const int16x8_t ac_sign_1 = veorq_s16(alpha_sign, ac_q3.val[1]);
  const int16x8_t scaled_luma_0 =
      vqrdmulhq_n_s16(vabsq_s16(ac_q3.val[0]), abs_alpha_q12);
  const int16x8_t scaled_luma_1 =
      vqrdmulhq_n_s16(vabsq_s16(ac_q3.val[1]), abs_alpha_q12);
  int16x8x2_t result;
  result.val[0] = vaddq_s16(vsignq_s16(scaled_luma_0, ac_sign_0), dc.val[0]);
  result.val[1] = vaddq_s16(vsignq_s16(scaled_luma_1, ac_sign_1), dc.val[1]);
  return result;
}

static INLINE int16x8x4_t predict_w32_dc(const int16_t *pred_buf_q3,
                                         int16x8_t alpha_sign,
                                         int abs_alpha_q12,
                                         int16x8x4_t dc) {
  const int16x8x4_t ac_q3 = vld4q_s16(pred_buf_q3);
  const int16x8_t ac_sign_0 = veorq_s16(alpha_sign, ac_q3.val[0]);
  const int16x8_t ac_sign_1 = veorq_s16(alpha_sign, ac_q3.val[1]);
  const int16x8_t ac_sign_2 = veorq_s16(alpha_sign, ac_q3.val[2]);
  const int16x8_t ac_sign_3 = veorq_s16(alpha_sign, ac_q3.val[3]);
  const int16x8_t scaled_luma_0 =
      vqrdmulhq_n_s16(vabsq_s16(ac_q3.val[0]), abs_alpha_q12);
  const int16x8_t scaled_luma_1 =
      vqrdmulhq_n_s16(vabsq_s16(ac_q3.val[1]), abs_alpha_q12);
  const int16x8_t scaled_luma_2 =
      vqrdmulhq_n_s16(vabsq_s16(ac_q3.val[2]), abs_alpha_q12);
  const int16x8_t scaled_luma_3 =
      vqrdmulhq_n_s16(vabsq_s16(ac_q3.val[3]), abs_alpha_q12);
  int16x8x4_t result;
  result.val[0] = vaddq_s16(vsignq_s16(scaled_luma_0, ac_sign_0), dc.val[0]);
  result.val[1] = vaddq_s16(vsignq_s16(scaled_luma_1, ac_sign_1), dc.val[1]);
  result.val[2] = vaddq_s16(vsignq_s16(scaled_luma_2, ac_sign_2), dc.val[2]);
  result.val[3] = vaddq_s16(vsignq_s16(scaled_luma_3, ac_sign_3), dc.val[3]);
  return result;
}

CFL_PREDICT_FN(neon, hbd)

void av2_cfl_predict_hbd_dc_neon(const int16_t *pred_buf_q3,
                                 const uint16_t *dc_base, uint16_t *dst,
                                 int dst_stride, int alpha_q3, int bd,
                                 int width, int height) {
  const int max = (1 << bd) - 1;
  const int16_t abs_alpha_q12 = abs(alpha_q3) << (9 - CFL_ADD_BITS_ALPHA);
  const int16_t *const end = pred_buf_q3 + height * CFL_BUF_LINE;
  if (width == 4) {
    const int16x4_t alpha_sign = vdup_n_s16(alpha_q3);
    const int16x4_t dc = vreinterpret_s16_u16(vld1_u16(dc_base));
    const int16x4_t max_16x4 = vdup_n_s16(max);
    do {
      const int16x4_t scaled_luma =
          predict_w4(pred_buf_q3, alpha_sign, abs_alpha_q12, dc);
      vst1_u16(dst, clamp_s16(scaled_luma, max_16x4));
      dst += dst_stride;
    } while ((pred_buf_q3 += CFL_BUF_LINE) < end);
  } else if (width == 8) {
    const int16x8_t alpha_sign = vdupq_n_s16(alpha_q3);
    const int16x8_t dc = vreinterpretq_s16_u16(vld1q_u16(dc_base));
    const int16x8_t max_16x8 = vdupq_n_s16(max);
    do {
      const int16x8_t pred =
          predict_w8(pred_buf_q3, alpha_sign, abs_alpha_q12, dc);
      vst1q_u16(dst, clampq_s16(pred, max_16x8));
      dst += dst_stride;
    } while ((pred_buf_q3 += CFL_BUF_LINE) < end);
  } else if (width == 16) {
    const int16x8_t alpha_sign = vdupq_n_s16(alpha_q3);
    const uint16x8x2_t dc_u = vld2q_u16(dc_base);
    int16x8x2_t dc;
    dc.val[0] = vreinterpretq_s16_u16(dc_u.val[0]);
    dc.val[1] = vreinterpretq_s16_u16(dc_u.val[1]);
    const int16x8_t max_16x8 = vdupq_n_s16(max);
    do {
      const int16x8x2_t pred =
          predict_w16_dc(pred_buf_q3, alpha_sign, abs_alpha_q12, dc);
      vst2q_u16(dst, clamp2q_s16(pred, max_16x8));
      dst += dst_stride;
    } while ((pred_buf_q3 += CFL_BUF_LINE) < end);
  } else {
    const int16x8_t alpha_sign = vdupq_n_s16(alpha_q3);
    const uint16x8x4_t dc_u = vld4q_u16(dc_base);
    int16x8x4_t dc;
    dc.val[0] = vreinterpretq_s16_u16(dc_u.val[0]);
    dc.val[1] = vreinterpretq_s16_u16(dc_u.val[1]);
    dc.val[2] = vreinterpretq_s16_u16(dc_u.val[2]);
    dc.val[3] = vreinterpretq_s16_u16(dc_u.val[3]);
    const int16x8_t max_16x8 = vdupq_n_s16(max);
    do {
      const int16x8x4_t pred =
          predict_w32_dc(pred_buf_q3, alpha_sign, abs_alpha_q12, dc);
      vst4q_u16(dst, clamp4q_s16(pred, max_16x8));
      dst += dst_stride;
    } while ((pred_buf_q3 += CFL_BUF_LINE) < end);
  }
}

// ---------------------------------------------------------------------------
// MHCCP luma->chroma prediction: a 3-parameter model evaluated per pixel.
//
//   convolve() = sum_k mul_fixed32_adapt(alpha_q3[k], v[k], 16)
//   v = { C|T|L, NON_LINEAR(luma >> 3), mid }
//
// mul_fixed32_adapt drops (bits_a + bits_b - 29) >> 1 bits from each operand
// before the multiply so the 32-bit product cannot overflow.  When
// bits_a + bits_b <= 29 that drop is zero and the whole expression is
// sign(a) * ((|a| * b + 32768) >> 16).  The bit lengths below are upper bounds
// on bits_a and bits_b for the whole call; when they do not fit, the call goes
// to the scalar kernel, so no input can reach a shortcut.
// ---------------------------------------------------------------------------

// Upper bound on ilog2_32(v) + 1, i.e. on the bit length mul_fixed32_adapt
// uses.  ilog2_32(0) is zero there, so the bit length of 0 is one.
static inline int bitlen32(uint32_t v) {
  return v ? 32 - __builtin_clz(v) : 1;
}

static inline int32_t mhccp_param_term(int32_t a, int32_t b) {
  // exact mul_fixed32_adapt(a, b, 16) when bits_a + bits_b <= 29
  const uint32_t mag = a < 0 ? (uint32_t)(-a) : (uint32_t)a;
  const int32_t r = (int32_t)((mag * (uint32_t)b + (1u << 15)) >> 16);
  return a < 0 ? -r : r;
}

static inline int32_t mhccp_param_term_half(int16_t ah, int32_t b) {
  const int32_t p = (int32_t)ah * b;
  return (p + 16384) >> 15;
}

static inline uint32x4_t mhccp_term4(uint16x4_t b, uint32_t A, int neg,
                                     uint32x4_t rnd) {
  uint32x4_t t =
      vshrq_n_u32(vaddq_u32(vmulq_n_u32(vmovl_u16(b), A), rnd), 16);
  if (neg) t = vsubq_u32(vdupq_n_u32(0), t);
  return t;
}

// NON_LINEAR(v) = (v * v + mid) >> bd
static inline uint16x8_t mhccp_nonlinear8(uint16x8_t v, uint32_t mid, int bd) {
  const int32x4_t shift = vdupq_n_s32(-bd);
  const uint32x4_t vmid = vdupq_n_u32(mid);
  uint32x4_t lo = vmovl_u16(vget_low_u16(v));
  uint32x4_t hi = vmovl_u16(vget_high_u16(v));
  lo = vshlq_u32(vaddq_u32(vmulq_u32(lo, lo), vmid), shift);
  hi = vshlq_u32(vaddq_u32(vmulq_u32(hi, hi), vmid), shift);
  return vcombine_u16(vmovn_u32(lo), vmovn_u32(hi));
}

void mhccp_predict_hv_hbd_neon(const uint16_t *input, uint16_t *dst,
                               bool have_top, bool have_left, int dst_stride,
                               int32_t *alpha_q3, int bit_depth, int width,
                               int height, int dir) {
  const uint32_t mid = 1u << (bit_depth - 1);
  const int32_t a[3] = { alpha_q3[0], alpha_q3[1], alpha_q3[2] };
  // Unsigned negation so INT32_MIN does not overflow; an |a| that large makes
  // the bit-length guard below fail anyway.
  const uint32_t Amag[3] = { a[0] < 0 ? 0u - (uint32_t)a[0] : (uint32_t)a[0],
                             a[1] < 0 ? 0u - (uint32_t)a[1] : (uint32_t)a[1],
                             a[2] < 0 ? 0u - (uint32_t)a[2] : (uint32_t)a[2] };
  const int Aneg[3] = { a[0] < 0, a[1] < 0, a[2] < 0 };

  // Proven Q3 luma input range: every fetch path produces a weighted sum of
  // reconstructed samples with nonnegative weights summing to 8, and
  // reconstructed samples are clipped to [0, (1 << bd) - 1], so input >> 3 is
  // at most (1 << bd) - 1.  mid = 1 << (bd - 1) has bit length bd, and both
  // vs and NON_LINEAR(vs) also have bit length at most bd, so the call-wide
  // bits_b is exactly bd and no input scan is needed.  The shortcut is exact
  // only when bits_a + bits_b <= 29; otherwise fall back to the scalar path.
  const int bits_b = bit_depth;
  int bits_a = 0;
  for (int k = 0; k < 3; ++k)
    if (bitlen32(Amag[k]) > bits_a) bits_a = bitlen32(Amag[k]);

  if (bits_a + bits_b > 29) {
    mhccp_predict_hv_hbd_c(input, dst, have_top, have_left, dst_stride, alpha_q3,
                           bit_depth, width, height, dir);
    return;
  }

  // Encoder-only screening: round the model coefficients to half scale so the
  // three terms fit signed 16-bit halves and can be evaluated with wider
  // vector multiply-high batches.  Only for low-dynamic-range 8/10-bit trial
  // blocks whose three coefficients fit [-65534, 65534].
  if (av2_mhccp_trial_approx && bit_depth <= 10 && Amag[0] <= 65534u &&
      Amag[1] <= 65534u && Amag[2] <= 65534u) {
    int16_t ah[3];
    for (int k = 0; k < 3; ++k) {
      const int32_t h = (int32_t)((Amag[k] + 1u) >> 1);
      ah[k] = (int16_t)(a[k] < 0 ? -h : h);
    }
    const int32_t c2h = mhccp_param_term_half(ah[2], (int32_t)mid);
    const int16x8_t acc = vdupq_n_s16((int16_t)c2h);
    const int16x8_t ah0 = vdupq_n_s16(ah[0]);
    const int16x8_t ah1 = vdupq_n_s16(ah[1]);
    const int16x8_t vmax16 = vdupq_n_s16((int16_t)((1 << bit_depth) - 1));
    const int16x8_t vzero16 = vdupq_n_s16(0);
    for (int j = 0; j < height; ++j) {
      const uint16_t *const row = input + j * CFL_BUF_LINE * 2;
      const uint16_t *const arow =
          (j == 0 && !have_top) ? row : row - CFL_BUF_LINE * 2;
      uint16_t *d = dst;
      int i = 0;
      for (; i + 8 <= width; i += 8) {
        const uint16x8_t v = vshrq_n_u16(vld1q_u16(row + i), 3);
        uint16x8_t nl;
#if defined(__aarch64__)
        if (av2_mhccp_trial_approx) {
          const uint16_t vmin = vminvq_u16(v);
          const uint16_t vmax = vmaxvq_u16(v);
          if ((uint16_t)(vmax - vmin) <= 1) {
            const uint32_t vsum = vaddvq_u16(v);
            const uint32_t vmean = (vsum + 4u) >> 3;
            const uint32_t nlm = (vmean * vmean + mid) >> bit_depth;
            nl = vdupq_n_u16((uint16_t)nlm);
          } else {
            nl = mhccp_nonlinear8(v, mid, bit_depth);
          }
        } else
#endif
        {
          nl = mhccp_nonlinear8(v, mid, bit_depth);
        }
        uint16x8_t v0;
        if (dir == 1) {
          v0 = vshrq_n_u16(vld1q_u16(arow + i), 3);
        } else if (dir == 2) {
          if (i == 0 && !have_left) {
            v0 = vextq_u16(vdupq_n_u16(0), v, 7);
            v0 = vsetq_lane_u16(vgetq_lane_u16(v, 0), v0, 0);
          } else {
            v0 = vshrq_n_u16(vld1q_u16(row + i - 1), 3);
          }
        } else {
          v0 = v;
        }
        const int16x8_t t0 =
            vqrdmulhq_s16(ah0, vreinterpretq_s16_u16(v0));
        const int16x8_t t1 =
            vqrdmulhq_s16(ah1, vreinterpretq_s16_u16(nl));
        int16x8_t s = vaddq_s16(vaddq_s16(acc, t0), t1);
        s = vmaxq_s16(vminq_s16(s, vmax16), vzero16);
        vst1q_u16(d + i, vreinterpretq_u16_s16(s));
      }
      for (; i < width; ++i) {
        const uint32_t v = row[i] >> 3;
        int32_t v0;
        if (dir == 1) {
          v0 = (int32_t)(arow[i] >> 3);
        } else if (dir == 2) {
          v0 = (i == 0 && !have_left) ? (int32_t)v
                                      : (int32_t)(row[i - 1] >> 3);
        } else {
          v0 = (int32_t)v;
        }
        const int32_t nl = (int32_t)((v * v + mid) >> bit_depth);
        int32_t s = c2h + mhccp_param_term_half(ah[0], v0) +
                    mhccp_param_term_half(ah[1], nl);
        if (s < 0) s = 0;
        if (s > (1 << bit_depth) - 1) s = (1 << bit_depth) - 1;
        d[i] = (uint16_t)s;
      }
      dst += dst_stride;
    }
    return;
  }

  const int trial_nl = av2_mhccp_trial_approx && bit_depth <= 10;
  const uint32x4_t rnd = vdupq_n_u32(1u << 15);
  // The third parameter's contribution is a per-call constant.
  const int32_t c2 = mhccp_param_term(a[2], (int32_t)mid);
  const int32x4_t acc2 = vdupq_n_s32(c2);
  const int32x4_t vmaxp = vdupq_n_s32((1 << bit_depth) - 1);
  const int32x4_t vzero = vdupq_n_s32(0);

  for (int j = 0; j < height; ++j) {
    const uint16_t *const row = input + j * CFL_BUF_LINE * 2;
    const uint16_t *const arow =
        (j == 0 && !have_top) ? row : row - CFL_BUF_LINE * 2;
    uint16_t *d = dst;
    int i = 0;
    for (; i + 8 <= width; i += 8) {
      const uint16x8_t v = vshrq_n_u16(vld1q_u16(row + i), 3);
      uint16x8_t nl;
#if defined(__aarch64__)
      if (trial_nl) {
        const uint16_t vmin = vminvq_u16(v);
        const uint16_t vmax = vmaxvq_u16(v);
        if ((uint16_t)(vmax - vmin) <= 1) {
          const uint32_t vsum = vaddvq_u16(v);
          const uint32_t vmean = (vsum + 4u) >> 3;
          const uint32_t nlm = (vmean * vmean + mid) >> bit_depth;
          nl = vdupq_n_u16((uint16_t)nlm);
        } else {
          nl = mhccp_nonlinear8(v, mid, bit_depth);
        }
      } else
#endif
      {
        nl = mhccp_nonlinear8(v, mid, bit_depth);
      }
      uint16x8_t v0;
      if (dir == 1) {
        v0 = vshrq_n_u16(vld1q_u16(arow + i), 3);
      } else if (dir == 2) {
        if (i == 0 && !have_left) {
          // No left neighbour: sample 0 repeats its own value, and the C never
          // reads input[-1], so shift the row up instead of loading below it.
          v0 = vextq_u16(vdupq_n_u16(0), v, 7);
          v0 = vsetq_lane_u16(vgetq_lane_u16(v, 0), v0, 0);
        } else {
          v0 = vshrq_n_u16(vld1q_u16(row + i - 1), 3);
        }
      } else {
        v0 = v;
      }
      int32x4_t lo = acc2, hi = acc2;
      lo = vaddq_s32(lo, vreinterpretq_s32_u32(
                              mhccp_term4(vget_low_u16(v0), Amag[0], Aneg[0],
                                          rnd)));
      hi = vaddq_s32(hi, vreinterpretq_s32_u32(
                              mhccp_term4(vget_high_u16(v0), Amag[0], Aneg[0],
                                          rnd)));
      lo = vaddq_s32(lo, vreinterpretq_s32_u32(
                              mhccp_term4(vget_low_u16(nl), Amag[1], Aneg[1],
                                          rnd)));
      hi = vaddq_s32(hi, vreinterpretq_s32_u32(
                              mhccp_term4(vget_high_u16(nl), Amag[1], Aneg[1],
                                          rnd)));
      lo = vminq_s32(vmaxq_s32(lo, vzero), vmaxp);
      hi = vminq_s32(vmaxq_s32(hi, vzero), vmaxp);
      vst1q_u16(d + i, vreinterpretq_u16_s16(
                           vcombine_s16(vmovn_s32(lo), vmovn_s32(hi))));
    }
    for (; i < width; ++i) {
      const uint32_t v = row[i] >> 3;
      int32_t v0;
      if (dir == 1) {
        v0 = (int32_t)(arow[i] >> 3);
      } else if (dir == 2) {
        v0 = (i == 0 && !have_left) ? (int32_t)v : (int32_t)(row[i - 1] >> 3);
      } else {
        v0 = (int32_t)v;
      }
      const int32_t nl = (int32_t)((v * v + mid) >> bit_depth);
      int32_t s = c2 + mhccp_param_term(a[0], v0) + mhccp_param_term(a[1], nl);
      if (s < 0) s = 0;
      if (s > (1 << bit_depth) - 1) s = (1 << bit_depth) - 1;
      d[i] = (uint16_t)s;
    }
    dst += dst_stride;
  }
}
