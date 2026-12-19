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

#include "avm_dsp/arm/mem_neon.h"
#include "config/avm_dsp_rtcd.h"

static INLINE uint32x4_t sum_squares_i16_4x4_neon(const int16_t *src,
                                                  int stride) {
  const int16x4_t v_val_01_lo = vld1_s16(src + 0 * stride);
  const int16x4_t v_val_01_hi = vld1_s16(src + 1 * stride);
  const int16x4_t v_val_23_lo = vld1_s16(src + 2 * stride);
  const int16x4_t v_val_23_hi = vld1_s16(src + 3 * stride);
  int32x4_t v_sq_01_d = vmull_s16(v_val_01_lo, v_val_01_lo);
  v_sq_01_d = vmlal_s16(v_sq_01_d, v_val_01_hi, v_val_01_hi);
  int32x4_t v_sq_23_d = vmull_s16(v_val_23_lo, v_val_23_lo);
  v_sq_23_d = vmlal_s16(v_sq_23_d, v_val_23_hi, v_val_23_hi);
#if defined(__aarch64__)
  return vreinterpretq_u32_s32(vpaddq_s32(v_sq_01_d, v_sq_23_d));
#else
  return vreinterpretq_u32_s32(vcombine_s32(
      vqmovn_s64(vpaddlq_s32(v_sq_01_d)), vqmovn_s64(vpaddlq_s32(v_sq_23_d))));
#endif
}

uint64_t avm_sum_squares_2d_i16_4x4_neon(const int16_t *src, int stride) {
  const uint32x4_t v_sum_0123_d = sum_squares_i16_4x4_neon(src, stride);
#if defined(__aarch64__)
  return (uint64_t)vaddvq_u32(v_sum_0123_d);
#else
  uint64x2_t v_sum_d = vpaddlq_u32(v_sum_0123_d);
  v_sum_d = vaddq_u64(v_sum_d, vextq_u64(v_sum_d, v_sum_d, 1));
  return vgetq_lane_u64(v_sum_d, 0);
#endif
}

uint64_t avm_sum_squares_2d_i16_4xn_neon(const int16_t *src, int stride,
                                         int height) {
  int r = 0;
  uint32x4_t v_acc_q = vdupq_n_u32(0);
  if (stride == 4) {
    /* Rows are contiguous: load two rows per vector and keep four independent
     * 32-bit lane accumulators (one per row class) to avoid serial chains. */
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
    for (; r + 4 <= height; r += 4) {
      const int16x8_t v01 = vld1q_s16(src);
      const int16x8_t v23 = vld1q_s16(src + 8);
      const int16x4_t r0 = vget_low_s16(v01);
      const int16x4_t r1 = vget_high_s16(v01);
      const int16x4_t r2 = vget_low_s16(v23);
      const int16x4_t r3 = vget_high_s16(v23);
      a0 = vmlal_s16(a0, r0, r0);
      a1 = vmlal_s16(a1, r1, r1);
      a2 = vmlal_s16(a2, r2, r2);
      a3 = vmlal_s16(a3, r3, r3);
      src += 16;
    }
    if (r + 2 <= height) {
      const int16x8_t v01 = vld1q_s16(src);
      const int16x4_t r0 = vget_low_s16(v01);
      const int16x4_t r1 = vget_high_s16(v01);
      a0 = vmlal_s16(a0, r0, r0);
      a1 = vmlal_s16(a1, r1, r1);
      src += 8;
      r += 2;
    }
    if (r < height) {
      const int16x4_t r0 = vld1_s16(src);
      a0 = vmlal_s16(a0, r0, r0);
    }
    v_acc_q = vaddq_u32(
        vreinterpretq_u32_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3))),
        v_acc_q);
  } else {
    do {
      const uint32x4_t v_acc_d = sum_squares_i16_4x4_neon(src, stride);
      v_acc_q = vaddq_u32(v_acc_q, v_acc_d);
      src += stride << 2;
      r += 4;
    } while (r < height);
  }

  uint64x2_t v_acc_64 = vpaddlq_u32(v_acc_q);
#if defined(__aarch64__)
  return vaddvq_u64(v_acc_64);
#else
  v_acc_64 = vaddq_u64(v_acc_64, vextq_u64(v_acc_64, v_acc_64, 1));
  return vgetq_lane_u64(v_acc_64, 0);
#endif
}

static INLINE uint32x4_t sum_squares_i16_4x8_neon(const int16_t *b,
                                                  int stride) {
  const int16x8_t v_val_0 = vld1q_s16(b + 0 * stride);
  const int16x8_t v_val_1 = vld1q_s16(b + 1 * stride);
  const int16x8_t v_val_2 = vld1q_s16(b + 2 * stride);
  const int16x8_t v_val_3 = vld1q_s16(b + 3 * stride);
  const int16x4_t v_val_0_lo = vget_low_s16(v_val_0);
  const int16x4_t v_val_1_lo = vget_low_s16(v_val_1);
  const int16x4_t v_val_2_lo = vget_low_s16(v_val_2);
  const int16x4_t v_val_3_lo = vget_low_s16(v_val_3);
  int32x4_t v_sum_01 = vmull_s16(v_val_0_lo, v_val_0_lo);
  v_sum_01 = vmlal_s16(v_sum_01, v_val_1_lo, v_val_1_lo);
  int32x4_t v_sum_23 = vmull_s16(v_val_2_lo, v_val_2_lo);
  v_sum_23 = vmlal_s16(v_sum_23, v_val_3_lo, v_val_3_lo);
#if defined(__aarch64__)
  v_sum_01 = vmlal_high_s16(v_sum_01, v_val_0, v_val_0);
  v_sum_01 = vmlal_high_s16(v_sum_01, v_val_1, v_val_1);
  v_sum_23 = vmlal_high_s16(v_sum_23, v_val_2, v_val_2);
  v_sum_23 = vmlal_high_s16(v_sum_23, v_val_3, v_val_3);
  const int32x4_t v_sum = vpaddq_s32(v_sum_01, v_sum_23);
#else
  const int16x4_t v_val_0_hi = vget_high_s16(v_val_0);
  const int16x4_t v_val_1_hi = vget_high_s16(v_val_1);
  const int16x4_t v_val_2_hi = vget_high_s16(v_val_2);
  const int16x4_t v_val_3_hi = vget_high_s16(v_val_3);
  v_sum_01 = vmlal_s16(v_sum_01, v_val_0_hi, v_val_0_hi);
  v_sum_01 = vmlal_s16(v_sum_01, v_val_1_hi, v_val_1_hi);
  v_sum_23 = vmlal_s16(v_sum_23, v_val_2_hi, v_val_2_hi);
  v_sum_23 = vmlal_s16(v_sum_23, v_val_3_hi, v_val_3_hi);
  const int32x4_t v_sum =
      vcombine_s32(vqmovn_s64(vpaddlq_s32(v_sum_01)),
                   vqmovn_s64(vpaddlq_s32(v_sum_23)));
#endif
  return vreinterpretq_u32_s32(v_sum);
}

uint64_t avm_sum_squares_2d_i16_nxn_neon(const int16_t *src, int stride,
                                         int width, int height) {
  int r = 0;
  const int32x4_t zero = vdupq_n_s32(0);
  uint64x2_t v_acc_q = vreinterpretq_u64_s32(zero);
  do {
    uint32x4_t v_sum;
    int c = 0;
    if (width >= 16) {
      uint32x4_t v_sum_even = sum_squares_i16_4x8_neon(src, stride);
      uint32x4_t v_sum_odd = sum_squares_i16_4x8_neon(src + 8, stride);
      for (c = 16; c + 16 <= width; c += 16) {
        v_sum_even = vaddq_u32(
            v_sum_even, sum_squares_i16_4x8_neon(src + c, stride));
        v_sum_odd = vaddq_u32(
            v_sum_odd, sum_squares_i16_4x8_neon(src + c + 8, stride));
      }
      if (c < width)
        v_sum_even = vaddq_u32(
            v_sum_even, sum_squares_i16_4x8_neon(src + c, stride));
      v_sum = vaddq_u32(v_sum_even, v_sum_odd);
    } else {
      v_sum = sum_squares_i16_4x8_neon(src, stride);
    }
    v_acc_q = vpadalq_u32(v_acc_q, v_sum);

    src += 4 * stride;
    r += 4;
  } while (r < height);
#if defined(__aarch64__)
  return vaddvq_u64(v_acc_q);
#else
  v_acc_q = vaddq_u64(v_acc_q, vextq_u64(v_acc_q, v_acc_q, 1));
  return vgetq_lane_u64(v_acc_q, 0);
#endif
}

uint64_t avm_sum_sse_2d_i16_neon(const int16_t *src, int src_stride,
                                 int width, int height, int *sum) {
  assert(width > 0 && height > 0);
  uint64x2_t v_ss0 = vdupq_n_u64(0);
  uint64x2_t v_ss1 = vdupq_n_u64(0);
  uint32x4_t v_sum0 = vdupq_n_u32(0);
  uint32x4_t v_sum1 = vdupq_n_u32(0);
  uint32_t sum_tail = 0;
  uint64_t ss_tail = 0;

  if (width == 4) {
    int r = 0;
    for (; r + 2 <= height; r += 2) {
      const int16x4_t v = vld1_s16(src);
      const int16x4_t v2 = vld1_s16(src + src_stride);
      const uint32x4_t sq = vreinterpretq_u32_s32(vmull_s16(v, v));
      const uint32x4_t sq2 = vreinterpretq_u32_s32(vmull_s16(v2, v2));
      v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(sq));
      v_ss1 = vaddq_u64(v_ss1, vpaddlq_u32(sq2));
      v_sum0 = vaddq_u32(v_sum0, vreinterpretq_u32_s32(vmovl_s16(v)));
      v_sum1 = vaddq_u32(v_sum1, vreinterpretq_u32_s32(vmovl_s16(v2)));
      src += 2 * src_stride;
    }
    if (r < height) {
      const int16x4_t v = vld1_s16(src);
      const uint32x4_t sq = vreinterpretq_u32_s32(vmull_s16(v, v));
      v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(sq));
      v_sum0 = vaddq_u32(v_sum0, vreinterpretq_u32_s32(vmovl_s16(v)));
    }
  } else {
    for (int r = 0; r < height; r++) {
      int c = 0;
      for (; c + 16 <= width; c += 16) {
        const int16x8_t va = vld1q_s16(src + c);
        const int16x8_t vb = vld1q_s16(src + c + 8);
        const int16x4_t va_lo = vget_low_s16(va);
        const int16x4_t va_hi = vget_high_s16(va);
        const int16x4_t vb_lo = vget_low_s16(vb);
        const int16x4_t vb_hi = vget_high_s16(vb);
        v_ss0 = vaddq_u64(
            v_ss0, vpaddlq_u32(vreinterpretq_u32_s32(vmull_s16(va_lo, va_lo))));
        v_ss1 = vaddq_u64(
            v_ss1, vpaddlq_u32(vreinterpretq_u32_s32(vmull_s16(va_hi, va_hi))));
        v_ss0 = vaddq_u64(
            v_ss0, vpaddlq_u32(vreinterpretq_u32_s32(vmull_s16(vb_lo, vb_lo))));
        v_ss1 = vaddq_u64(
            v_ss1, vpaddlq_u32(vreinterpretq_u32_s32(vmull_s16(vb_hi, vb_hi))));
        v_sum0 = vaddq_u32(v_sum0, vreinterpretq_u32_s32(vmovl_s16(va_lo)));
        v_sum1 = vaddq_u32(v_sum1, vreinterpretq_u32_s32(vmovl_s16(va_hi)));
        v_sum0 = vaddq_u32(v_sum0, vreinterpretq_u32_s32(vmovl_s16(vb_lo)));
        v_sum1 = vaddq_u32(v_sum1, vreinterpretq_u32_s32(vmovl_s16(vb_hi)));
      }
      for (; c + 8 <= width; c += 8) {
        const int16x8_t v = vld1q_s16(src + c);
        const int16x4_t v_lo = vget_low_s16(v);
        const int16x4_t v_hi = vget_high_s16(v);
        v_ss0 = vaddq_u64(
            v_ss0, vpaddlq_u32(vreinterpretq_u32_s32(vmull_s16(v_lo, v_lo))));
        v_ss1 = vaddq_u64(
            v_ss1, vpaddlq_u32(vreinterpretq_u32_s32(vmull_s16(v_hi, v_hi))));
        v_sum0 = vaddq_u32(v_sum0, vreinterpretq_u32_s32(vmovl_s16(v_lo)));
        v_sum1 = vaddq_u32(v_sum1, vreinterpretq_u32_s32(vmovl_s16(v_hi)));
      }
      if (c + 4 <= width) {
        const int16x4_t v = vld1_s16(src + c);
        const uint32x4_t sq =
            vreinterpretq_u32_s32(vmull_s16(v, v));
        v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(sq));
        v_sum0 = vaddq_u32(v_sum0, vreinterpretq_u32_s32(vmovl_s16(v)));
        c += 4;
      }
      for (; c < width; c++) {
        const int16_t v = src[c];
        const int32_t vi = v;
        sum_tail += (uint32_t)vi;
        ss_tail += (uint64_t)(vi * vi);
      }
      src += src_stride;
    }
  }

  const uint64x2_t v_ss = vaddq_u64(v_ss0, v_ss1);
#if defined(__aarch64__)
  uint64_t ss = vaddvq_u64(v_ss);
#else
  uint64_t ss = vgetq_lane_u64(v_ss, 0) + vgetq_lane_u64(v_ss, 1);
#endif
  ss += ss_tail;
  const uint32x4_t v_sum = vaddq_u32(v_sum0, v_sum1);
#if defined(__aarch64__)
  uint32_t total_sum = vaddvq_u32(v_sum) + sum_tail;
#else
  uint32_t total_sum =
      vgetq_lane_u32(v_sum, 0) + vgetq_lane_u32(v_sum, 1) +
      vgetq_lane_u32(v_sum, 2) + vgetq_lane_u32(v_sum, 3) + sum_tail;
#endif
  *sum = (int32_t)((uint32_t)*sum + total_sum);
  return ss;
}

uint64_t avm_sum_squares_2d_i16_neon(const int16_t *src, int stride, int width,
                                     int height) {
  assert(width > 0 && height > 0);
  // 4 elements per row only requires half an SIMD register, so this
  // must be a special case, but also note that over 75% of all calls
  // are with size == 4, so it is also the common case.
  if (LIKELY(width == 4 && height == 4)) {
    return avm_sum_squares_2d_i16_4x4_neon(src, stride);
  } else if (LIKELY(width == 4 && (height & 3) == 0)) {
    return avm_sum_squares_2d_i16_4xn_neon(src, stride, height);
  } else if (LIKELY((width & 7) == 0 && (height & 3) == 0)) {
    // Generic case
    return avm_sum_squares_2d_i16_nxn_neon(src, stride, width, height);
  } else {
    return avm_sum_squares_2d_i16_c(src, stride, width, height);
  }
}

/* Encoder-only variant for bounded residuals (|v| <= 4095, e.g. 12-bit pixel
 * differences).  Four independent signed 32-bit accumulators collect up to 64
 * products per lane (64 * 4095^2 < 2^31) before widening into 64-bit sums.
 * Narrow blocks keep the existing full-range kernel. */
uint64_t avm_sum_sse_2d_i16_neon_bounded(const int16_t *src, int src_stride,
                                         int width, int height, int *sum) {
  assert(width > 0 && height > 0);
  if (width < 32) {
    return avm_sum_sse_2d_i16_neon(src, src_stride, width, height, sum);
  }
  uint64x2_t v_ss0 = vdupq_n_u64(0);
  uint64x2_t v_ss1 = vdupq_n_u64(0);
  uint32x4_t v_sum0 = vdupq_n_u32(0);
  uint32x4_t v_sum1 = vdupq_n_u32(0);
  uint64_t ss_tail = 0;
  uint32_t sum_tail = 0;
  int pending = 0;
  int32x4_t q0 = vdupq_n_s32(0), q1 = q0, q2 = q0, q3 = q0;
  for (int r = 0; r < height; r++) {
    int c = 0;
    for (; c + 16 <= width; c += 16) {
      const int16x8_t va = vld1q_s16(src + c);
      const int16x8_t vb = vld1q_s16(src + c + 8);
      q0 = vmlal_s16(q0, vget_low_s16(va), vget_low_s16(va));
      q1 = vmlal_s16(q1, vget_high_s16(va), vget_high_s16(va));
      q2 = vmlal_s16(q2, vget_low_s16(vb), vget_low_s16(vb));
      q3 = vmlal_s16(q3, vget_high_s16(vb), vget_high_s16(vb));
      v_sum0 = vpadalq_s16(v_sum0, va);
      v_sum1 = vpadalq_s16(v_sum1, vb);
      if (__builtin_expect(++pending == 64, 0)) {
        v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(vreinterpretq_u32_s32(q0)));
        v_ss1 = vaddq_u64(v_ss1, vpaddlq_u32(vreinterpretq_u32_s32(q1)));
        v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(vreinterpretq_u32_s32(q2)));
        v_ss1 = vaddq_u64(v_ss1, vpaddlq_u32(vreinterpretq_u32_s32(q3)));
        q0 = q1 = q2 = q3 = vdupq_n_s32(0);
        pending = 0;
      }
    }
    for (; c + 8 <= width; c += 8) {
      const int16x8_t v = vld1q_s16(src + c);
      q0 = vmlal_s16(q0, vget_low_s16(v), vget_low_s16(v));
      q1 = vmlal_s16(q1, vget_high_s16(v), vget_high_s16(v));
      v_sum0 = vpadalq_s16(v_sum0, v);
      if (__builtin_expect(++pending == 64, 0)) {
        v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(vreinterpretq_u32_s32(q0)));
        v_ss1 = vaddq_u64(v_ss1, vpaddlq_u32(vreinterpretq_u32_s32(q1)));
        v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(vreinterpretq_u32_s32(q2)));
        v_ss1 = vaddq_u64(v_ss1, vpaddlq_u32(vreinterpretq_u32_s32(q3)));
        q0 = q1 = q2 = q3 = vdupq_n_s32(0);
        pending = 0;
      }
    }
    if (c + 4 <= width) {
      const int16x4_t v = vld1_s16(src + c);
      q0 = vmlal_s16(q0, v, v);
      v_sum0 = vpadalq_s16(v_sum0, vcombine_s16(v, vdup_n_s16(0)));
      if (__builtin_expect(++pending == 64, 0)) {
        v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(vreinterpretq_u32_s32(q0)));
        v_ss1 = vaddq_u64(v_ss1, vpaddlq_u32(vreinterpretq_u32_s32(q1)));
        v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(vreinterpretq_u32_s32(q2)));
        v_ss1 = vaddq_u64(v_ss1, vpaddlq_u32(vreinterpretq_u32_s32(q3)));
        q0 = q1 = q2 = q3 = vdupq_n_s32(0);
        pending = 0;
      }
      c += 4;
    }
    for (; c < width; c++) {
      const int16_t v = src[c];
      const int32_t vi = v;
      sum_tail += (uint32_t)vi;
      ss_tail += (uint64_t)(vi * vi);
    }
    src += src_stride;
  }
  v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(vreinterpretq_u32_s32(q0)));
  v_ss1 = vaddq_u64(v_ss1, vpaddlq_u32(vreinterpretq_u32_s32(q1)));
  v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(vreinterpretq_u32_s32(q2)));
  v_ss1 = vaddq_u64(v_ss1, vpaddlq_u32(vreinterpretq_u32_s32(q3)));

  const uint64x2_t v_ss = vaddq_u64(v_ss0, v_ss1);
#if defined(__aarch64__)
  uint64_t ss = vaddvq_u64(v_ss) + ss_tail;
  uint32_t total_sum =
      vaddvq_u32(vaddq_u32(v_sum0, v_sum1)) + sum_tail;
#else
  uint64_t ss = vgetq_lane_u64(v_ss, 0) + vgetq_lane_u64(v_ss, 1) + ss_tail;
  const uint32x4_t v_sum = vaddq_u32(v_sum0, v_sum1);
  uint32_t total_sum = vgetq_lane_u32(v_sum, 0) + vgetq_lane_u32(v_sum, 1) +
                       vgetq_lane_u32(v_sum, 2) + vgetq_lane_u32(v_sum, 3) +
                       sum_tail;
#endif
  *sum = (int32_t)((uint32_t)*sum + total_sum);
  return ss;
}

/* Encoder fused variant: consume two pixel planes, write their int16 residual
 * and return exact signed sum and SSE without rereading the residual. */
uint64_t avm_sum_sse_subtract_2d_i16_neon(const uint16_t *src, int src_stride,
                                          const uint16_t *pred, int pred_stride,
                                          int16_t *diff, int diff_stride,
                                          int width, int height, int *sum) {
  assert(width > 0 && height > 0);
  uint64x2_t v_ss0 = vdupq_n_u64(0);
  uint64x2_t v_ss1 = vdupq_n_u64(0);
  uint32_t sum_tail = 0;
  uint64_t ss_tail = 0;

  if (width == 4) {
    int y = 0;
    int32x4_t sum_v = vdupq_n_s32(0);
    if (diff_stride == 4) {
      /* Tight output rows can be paired into one eight-sample store when the
       * destination does not overlap either input plane. */
      const uintptr_t s_lo = (uintptr_t)src;
      const uintptr_t s_hi =
          s_lo + ((size_t)(height - 1) * (size_t)src_stride + 4) *
                     sizeof(uint16_t);
      const uintptr_t p_lo = (uintptr_t)pred;
      const uintptr_t p_hi =
          p_lo + ((size_t)(height - 1) * (size_t)pred_stride + 4) *
                     sizeof(uint16_t);
      const uintptr_t d_lo = (uintptr_t)diff;
      const uintptr_t d_hi =
          d_lo + (size_t)height * 4 * sizeof(int16_t);
      if (!(d_lo < s_hi && s_lo < d_hi) &&
          !(d_lo < p_hi && p_lo < d_hi)) {
        while (y < height) {
          int r = height - y;
          if (r > 128) r = 128;
          uint32x4_t sq_lo = vdupq_n_u32(0), sq_hi = sq_lo;
          int ri = 0;
          for (; ri + 2 <= r; ri += 2) {
            const uint16x8_t va =
                vcombine_u16(vld1_u16(src), vld1_u16(src + src_stride));
            const uint16x8_t vb =
                vcombine_u16(vld1_u16(pred), vld1_u16(pred + pred_stride));
            const int16x8_t d = vreinterpretq_s16_u16(vsubq_u16(va, vb));
            vst1q_s16(diff, d);
            const int16x4_t dl = vget_low_s16(d);
            const int16x4_t dh = vget_high_s16(d);
            sq_lo =
                vaddq_u32(sq_lo, vreinterpretq_u32_s32(vmull_s16(dl, dl)));
            sq_hi =
                vaddq_u32(sq_hi, vreinterpretq_u32_s32(vmull_s16(dh, dh)));
            sum_v = vpadalq_s16(sum_v, d);
            src += 2 * src_stride;
            pred += 2 * pred_stride;
            diff += 8;
          }
          if (ri < r) {
            const int16x4_t d = vreinterpret_s16_u16(
                vsub_u16(vld1_u16(src), vld1_u16(pred)));
            vst1_s16(diff, d);
            sq_lo =
                vaddq_u32(sq_lo, vreinterpretq_u32_s32(vmull_s16(d, d)));
            sum_v = vpadalq_s16(sum_v, vcombine_s16(d, vdup_n_s16(0)));
            src += src_stride;
            pred += pred_stride;
            diff += 4;
          }
          v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(sq_lo));
          v_ss1 = vaddq_u64(v_ss1, vpaddlq_u32(sq_hi));
          y += r;
        }
        const uint64x2_t v_ss = vaddq_u64(v_ss0, v_ss1);
#if defined(__aarch64__)
        const uint64_t ss = vaddvq_u64(v_ss);
        const uint32_t total_sum = (uint32_t)vaddvq_s32(sum_v) + sum_tail;
#else
        const uint64_t ss =
            vgetq_lane_u64(v_ss, 0) + vgetq_lane_u64(v_ss, 1);
        const uint32_t total_sum =
            (uint32_t)(vgetq_lane_s32(sum_v, 0) + vgetq_lane_s32(sum_v, 1) +
                       vgetq_lane_s32(sum_v, 2) + vgetq_lane_s32(sum_v, 3)) +
            sum_tail;
#endif
        *sum = (int32_t)((uint32_t)*sum + total_sum);
        return ss;
      }
    }
    while (y < height) {
      int r = height - y;
      if (r > 128) r = 128;
      uint32x4_t sq = vdupq_n_u32(0);
      for (int ri = 0; ri < r; ++ri) {
        const uint16x4_t va = vld1_u16(src);
        const uint16x4_t vb = vld1_u16(pred);
        const int16x4_t d = vreinterpret_s16_u16(vsub_u16(va, vb));
        vst1_s16(diff, d);
        sq = vaddq_u32(sq, vreinterpretq_u32_s32(vmull_s16(d, d)));
        sum_v = vaddq_s32(sum_v, vmovl_s16(d));
        src += src_stride;
        pred += pred_stride;
        diff += diff_stride;
      }
      v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(sq));
      y += r;
    }
    const uint64x2_t v_ss = vaddq_u64(v_ss0, v_ss1);
#if defined(__aarch64__)
    const uint64_t ss = vaddvq_u64(v_ss);
    const uint32_t total_sum = (uint32_t)vaddvq_s32(sum_v) + sum_tail;
#else
    const uint64_t ss = vgetq_lane_u64(v_ss, 0) + vgetq_lane_u64(v_ss, 1);
    const uint32_t total_sum =
        (uint32_t)(vgetq_lane_s32(sum_v, 0) + vgetq_lane_s32(sum_v, 1) +
                   vgetq_lane_s32(sum_v, 2) + vgetq_lane_s32(sum_v, 3)) +
        sum_tail;
#endif
    *sum = (int32_t)((uint32_t)*sum + total_sum);
    return ss;
  }

  int rchunk;
  switch (width) {
    case 8: rchunk = 128; break;
    case 16: rchunk = 64; break;
    case 32: rchunk = 32; break;
    default: {
      const int chunks = (width + 7) >> 3;
      rchunk = chunks > 0 ? (128 / chunks > 0 ? 128 / chunks : 1) : 1;
      break;
    }
  }
  int y = 0;
  int32x4_t sum_v = vdupq_n_s32(0);
  while (y < height) {
    int r = height - y;
    if (r > rchunk) r = rchunk;
    uint32x4_t sq_lo = vdupq_n_u32(0), sq_hi = vdupq_n_u32(0);
    for (int ri = 0; ri < r; ++ri) {
      int c = 0;
      for (; c + 8 <= width; c += 8) {
        const uint16x8_t va = vld1q_u16(src + c);
        const uint16x8_t vb = vld1q_u16(pred + c);
        const int16x8_t d = vreinterpretq_s16_u16(vsubq_u16(va, vb));
        vst1q_s16(diff + c, d);
        const int16x4_t dl = vget_low_s16(d);
        const int16x4_t dh = vget_high_s16(d);
        sq_lo = vaddq_u32(sq_lo,
                          vreinterpretq_u32_s32(vmull_s16(dl, dl)));
        sq_hi = vaddq_u32(sq_hi,
                          vreinterpretq_u32_s32(vmull_s16(dh, dh)));
        sum_v = vpadalq_s16(sum_v, d);
      }
      for (; c < width; ++c) {
        const int16_t v = (int16_t)((int)src[c] - (int)pred[c]);
        diff[c] = v;
        const int32_t vi = v;
        sum_tail += (uint32_t)vi;
        ss_tail += (uint64_t)(vi * vi);
      }
      src += src_stride;
      pred += pred_stride;
      diff += diff_stride;
    }
    v_ss0 = vaddq_u64(v_ss0, vpaddlq_u32(sq_lo));
    v_ss1 = vaddq_u64(v_ss1, vpaddlq_u32(sq_hi));
    y += r;
  }
  const uint64x2_t v_ss = vaddq_u64(v_ss0, v_ss1);
#if defined(__aarch64__)
  uint64_t ss = vaddvq_u64(v_ss) + ss_tail;
  uint32_t total_sum = (uint32_t)vaddvq_s32(sum_v) + sum_tail;
#else
  uint64_t ss = vgetq_lane_u64(v_ss, 0) + vgetq_lane_u64(v_ss, 1) + ss_tail;
  uint32_t total_sum =
      (uint32_t)(vgetq_lane_s32(sum_v, 0) + vgetq_lane_s32(sum_v, 1) +
                 vgetq_lane_s32(sum_v, 2) + vgetq_lane_s32(sum_v, 3)) +
      sum_tail;
#endif
  *sum = (int32_t)((uint32_t)*sum + total_sum);
  return ss;
}
