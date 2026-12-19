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

#ifndef AVM_AV2_ENCODER_TEMPORAL_FILTER_KERNELS_H_
#define AVM_AV2_ENCODER_TEMPORAL_FILTER_KERNELS_H_

// Small, self-contained temporal-filter pixel kernels shared by the encoder
// and by differential tests against the scalar C reference.

#include <stdint.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define TF_NOISE_EDGE_THRESHOLD 50

static inline int tf_noise_abs_int(int v) { return v < 0 ? -v : v; }

static inline int tf_round_power_of_two_int(int v, int n) {
  return (v + ((1 << n) >> 1)) >> n;
}

static inline void tf_noise_accumulate_plane_scalar_range(
    const uint16_t *src, int width, int height, int stride, int bit_depth,
    int row_begin, int row_end, int64_t *accum_io, int *count_io) {
  int64_t accum = 0;
  int count = 0;
  const int r0 = row_begin < 1 ? 1 : row_begin;
  int r1 = row_end > height - 1 ? height - 1 : row_end;
  if (r1 < r0) r1 = r0;
  for (int i = r0; i < r1; ++i) {
    for (int j = 1; j < width - 1; ++j) {
      const int center_idx = i * stride + j;
      int mat[3][3];
      for (int ii = -1; ii <= 1; ++ii) {
        for (int jj = -1; jj <= 1; ++jj) {
          const int idx = center_idx + ii * stride + jj;
          mat[ii + 1][jj + 1] = src[idx];
        }
      }
      const int Gx = (mat[0][0] - mat[0][2]) + (mat[2][0] - mat[2][2]) +
                     2 * (mat[1][0] - mat[1][2]);
      const int Gy = (mat[0][0] - mat[2][0]) + (mat[0][2] - mat[2][2]) +
                     2 * (mat[0][1] - mat[2][1]);
      const int Ga = tf_round_power_of_two_int(
          tf_noise_abs_int(Gx) + tf_noise_abs_int(Gy), bit_depth - 8);
      if (Ga < TF_NOISE_EDGE_THRESHOLD) {
        const int v = 4 * mat[1][1] -
                      2 * (mat[0][1] + mat[2][1] + mat[1][0] + mat[1][2]) +
                      (mat[0][0] + mat[0][2] + mat[2][0] + mat[2][2]);
        accum += tf_round_power_of_two_int(tf_noise_abs_int(v),
                                           bit_depth - 8);
        ++count;
      }
    }
  }
  *accum_io += accum;
  *count_io += count;
}

static inline double tf_noise_estimate_plane_scalar(const uint16_t *src,
                                                    int width, int height,
                                                    int stride,
                                                    int bit_depth) {
  int64_t accum = 0;
  int count = 0;
  tf_noise_accumulate_plane_scalar_range(src, width, height, stride,
                                         bit_depth, 1, height - 1, &accum,
                                         &count);
  return (count < 16) ? -1.0 : (double)accum / (6 * count) * 1.25331413732;
}

#if defined(__ARM_NEON)
static inline void tf_noise_accumulate8(
    const int16x8_t tL, const int16x8_t tC, const int16x8_t tR,
    const int16x8_t mL, const int16x8_t mC, const int16x8_t mR,
    const int16x8_t bL, const int16x8_t bC, const int16x8_t bR,
    const int32x4_t vshift, const int32x4_t vrnd,
    const int32x4_t vthreshold, uint32x4_t *const sum_lo,
    uint32x4_t *const sum_hi, uint32x4_t *const count_lo,
    uint32x4_t *const count_hi) {
  const int16x8_t gx =
      vaddq_s16(vaddq_s16(vsubq_s16(tL, tR), vsubq_s16(bL, bR)),
                vshlq_n_s16(vsubq_s16(mL, mR), 1));
  const int16x8_t gy =
      vaddq_s16(vaddq_s16(vsubq_s16(tL, bL), vsubq_s16(tR, bR)),
                vshlq_n_s16(vsubq_s16(tC, bC), 1));
  const int16x8_t agx = vabsq_s16(gx);
  const int16x8_t agy = vabsq_s16(gy);
  const int32x4_t ga_lo = vshlq_s32(
      vaddq_s32(vaddl_s16(vget_low_s16(agx), vget_low_s16(agy)), vrnd),
      vshift);
  const int32x4_t ga_hi = vshlq_s32(
      vaddq_s32(vaddl_s16(vget_high_s16(agx), vget_high_s16(agy)), vrnd),
      vshift);
  const uint32x4_t mask_lo = vcltq_s32(ga_lo, vthreshold);
  const uint32x4_t mask_hi = vcltq_s32(ga_hi, vthreshold);

  const int16x8_t neighbor_sum =
      vaddq_s16(vaddq_s16(tC, bC), vaddq_s16(mL, mR));
  const int16x8_t corner_sum =
      vaddq_s16(vaddq_s16(tL, tR), vaddq_s16(bL, bR));
  const int16x8_t lap =
      vaddq_s16(vsubq_s16(vshlq_n_s16(mC, 2),
                          vshlq_n_s16(neighbor_sum, 1)),
                corner_sum);
  const int16x8_t alap = vabsq_s16(lap);
  const int32x4_t lap_lo =
      vshlq_s32(vaddq_s32(vmovl_s16(vget_low_s16(alap)), vrnd), vshift);
  const int32x4_t lap_hi =
      vshlq_s32(vaddq_s32(vmovl_s16(vget_high_s16(alap)), vrnd), vshift);

  *sum_lo =
      vaddq_u32(*sum_lo, vandq_u32(vreinterpretq_u32_s32(lap_lo), mask_lo));
  *sum_hi =
      vaddq_u32(*sum_hi, vandq_u32(vreinterpretq_u32_s32(lap_hi), mask_hi));
  const uint32x4_t vone = vdupq_n_u32(1);
  *count_lo = vaddq_u32(*count_lo, vandq_u32(mask_lo, vone));
  *count_hi = vaddq_u32(*count_hi, vandq_u32(mask_hi, vone));
}

static inline void tf_noise_accumulate_plane_neon_range(
    const uint16_t *src, int width, int height, int stride, int bit_depth,
    int row_begin, int row_end, int64_t *accum_io, int *count_io) {
  const int shift = bit_depth - 8;
  const int rnd = (shift > 0) ? (1 << (shift - 1)) : 0;
  const int32x4_t vshift = vdupq_n_s32(-shift);
  const int32x4_t vrnd = vdupq_n_s32(rnd);
  const int32x4_t vthreshold = vdupq_n_s32(TF_NOISE_EDGE_THRESHOLD);
  uint32x4_t count_lo = vdupq_n_u32(0);
  uint32x4_t count_hi = vdupq_n_u32(0);
  int64_t accum = 0;
  int tail_count = 0;
  const int r0 = row_begin < 1 ? 1 : row_begin;
  int r1 = row_end > height - 1 ? height - 1 : row_end;
  if (r1 < r0) r1 = r0;

  for (int i = r0; i < r1; ++i) {
    const uint16_t *const top = src + (i - 1) * stride;
    const uint16_t *const mid = src + i * stride;
    const uint16_t *const bot = src + (i + 1) * stride;
    uint32x4_t sum_lo = vdupq_n_u32(0);
    uint32x4_t sum_hi = vdupq_n_u32(0);
    int j = 1;
    if (width >= 16) {
      uint16x8_t tL = vld1q_u16(top);
      uint16x8_t mL = vld1q_u16(mid);
      uint16x8_t bL = vld1q_u16(bot);
      for (; j <= width - 15; j += 8) {
        const uint16x8_t tN = vld1q_u16(top + j + 7);
        const uint16x8_t mN = vld1q_u16(mid + j + 7);
        const uint16x8_t bN = vld1q_u16(bot + j + 7);
        const int16x8_t tL16 = vreinterpretq_s16_u16(tL);
        const int16x8_t mL16 = vreinterpretq_s16_u16(mL);
        const int16x8_t bL16 = vreinterpretq_s16_u16(bL);
        const int16x8_t tC = vreinterpretq_s16_u16(vextq_u16(tL, tN, 1));
        const int16x8_t tR = vreinterpretq_s16_u16(vextq_u16(tL, tN, 2));
        const int16x8_t mC = vreinterpretq_s16_u16(vextq_u16(mL, mN, 1));
        const int16x8_t mR = vreinterpretq_s16_u16(vextq_u16(mL, mN, 2));
        const int16x8_t bC = vreinterpretq_s16_u16(vextq_u16(bL, bN, 1));
        const int16x8_t bR = vreinterpretq_s16_u16(vextq_u16(bL, bN, 2));
        tf_noise_accumulate8(tL16, tC, tR, mL16, mC, mR, bL16, bC, bR,
                             vshift, vrnd, vthreshold, &sum_lo, &sum_hi,
                             &count_lo, &count_hi);
        tL = tN;
        mL = mN;
        bL = bN;
      }
    }
    if (j <= width - 9) {
      const uint16x8_t tL = vld1q_u16(top + j - 1);
      const uint16x8_t tC = vld1q_u16(top + j);
      const uint16x8_t tR = vld1q_u16(top + j + 1);
      const uint16x8_t mL = vld1q_u16(mid + j - 1);
      const uint16x8_t mC = vld1q_u16(mid + j);
      const uint16x8_t mR = vld1q_u16(mid + j + 1);
      const uint16x8_t bL = vld1q_u16(bot + j - 1);
      const uint16x8_t bC = vld1q_u16(bot + j);
      const uint16x8_t bR = vld1q_u16(bot + j + 1);
      tf_noise_accumulate8(
          vreinterpretq_s16_u16(tL), vreinterpretq_s16_u16(tC),
          vreinterpretq_s16_u16(tR), vreinterpretq_s16_u16(mL),
          vreinterpretq_s16_u16(mC), vreinterpretq_s16_u16(mR),
          vreinterpretq_s16_u16(bL), vreinterpretq_s16_u16(bC),
          vreinterpretq_s16_u16(bR), vshift, vrnd, vthreshold, &sum_lo,
          &sum_hi, &count_lo, &count_hi);
      j += 8;
    }
    accum += (int64_t)vaddvq_u64(
        vaddq_u64(vpaddlq_u32(sum_lo), vpaddlq_u32(sum_hi)));
    for (; j < width - 1; ++j) {
      const int tL = top[j - 1], tC = top[j], tR = top[j + 1];
      const int mL = mid[j - 1], mC = mid[j], mR = mid[j + 1];
      const int bL = bot[j - 1], bC = bot[j], bR = bot[j + 1];
      const int gx = (tL - tR) + (bL - bR) + 2 * (mL - mR);
      const int gy = (tL - bL) + (tR - bR) + 2 * (tC - bC);
      const int ga = (tf_noise_abs_int(gx) + tf_noise_abs_int(gy) + rnd) >>
                     shift;
      if (ga < TF_NOISE_EDGE_THRESHOLD) {
        const int v =
            4 * mC - 2 * (tC + bC + mL + mR) + (tL + tR + bL + bR);
        accum += (tf_noise_abs_int(v) + rnd) >> shift;
        ++tail_count;
      }
    }
  }
  const int count =
      (int)vaddvq_u64(vaddq_u64(vpaddlq_u32(count_lo),
                                vpaddlq_u32(count_hi))) +
      tail_count;
  *accum_io += accum;
  *count_io += count;
}

static inline double tf_noise_estimate_plane_neon(const uint16_t *src,
                                                  int width, int height,
                                                  int stride, int bit_depth) {
  int64_t accum = 0;
  int count = 0;
  tf_noise_accumulate_plane_neon_range(src, width, height, stride, bit_depth,
                                       1, height - 1, &accum, &count);
  return (count < 16) ? -1.0 : (double)accum / (6 * count) * 1.25331413732;
}
#endif

static inline void tf_square_diff_scalar(const uint16_t *ref, int ref_stride,
                                         const uint16_t *tgt, int tgt_stride,
                                         int height, int width,
                                         uint32_t *square_diff) {
  int ref_idx = 0;
  int tgt_idx = 0;
  int idx = 0;
  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; ++j) {
      const uint16_t ref_value = ref[ref_idx];
      const uint16_t tgt_value = tgt[tgt_idx];
      const uint32_t diff = (ref_value > tgt_value) ? (ref_value - tgt_value)
                                                    : (tgt_value - ref_value);
      square_diff[idx] = diff * diff;
      ++ref_idx;
      ++tgt_idx;
      ++idx;
    }
    ref_idx += (ref_stride - width);
    tgt_idx += (tgt_stride - width);
  }
}

#if defined(__ARM_NEON)
static inline void tf_square_diff_neon(const uint16_t *ref, int ref_stride,
                                       const uint16_t *tgt, int tgt_stride,
                                       int height, int width,
                                       uint32_t *square_diff) {
  int idx = 0;
  for (int i = 0; i < height; ++i) {
    int j = 0;
    for (; j + 8 <= width; j += 8) {
      const uint16x8_t r = vld1q_u16(ref + j);
      const uint16x8_t t = vld1q_u16(tgt + j);
      const uint16x8_t d = vabdq_u16(r, t);
      const uint32x4_t d_lo = vmovl_u16(vget_low_u16(d));
      const uint32x4_t d_hi = vmovl_u16(vget_high_u16(d));
      vst1q_u32(square_diff + idx + j, vmulq_u32(d_lo, d_lo));
      vst1q_u32(square_diff + idx + j + 4, vmulq_u32(d_hi, d_hi));
    }
    for (; j < width; ++j) {
      const uint16_t ref_value = ref[j];
      const uint16_t tgt_value = tgt[j];
      const uint32_t diff = (ref_value > tgt_value) ? (ref_value - tgt_value)
                                                    : (tgt_value - ref_value);
      square_diff[idx + j] = diff * diff;
    }
    ref += ref_stride;
    tgt += tgt_stride;
    idx += width;
  }
}
#endif

static inline uint32_t tf_div_recip(uint32_t n, uint32_t d, uint64_t inv) {
  uint32_t q = (uint32_t)(((uint64_t)n * inv) >> 32);
  q += (n - q * d >= d);
  return q;
}

#endif  // AVM_AV2_ENCODER_TEMPORAL_FILTER_KERNELS_H_
