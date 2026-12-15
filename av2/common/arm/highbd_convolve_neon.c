/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause
 * Clear License was not distributed with this source code in the LICENSE file,
 * you can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.
 * If the Alliance for Open Media Patent License 1.0 was not distributed with
 * this source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include <arm_neon.h>
#include <assert.h>

#include "config/av2_rtcd.h"

#include "av2/common/convolve.h"
#include "av2/common/filter.h"
#include "avm_dsp/avm_dsp_common.h"
#include "avm_dsp/avm_filter.h"

typedef struct HighbdFilterPhaseInfo {
  const int16_t *filter;
  uint8_t tap_class[SUBPEL_SHIFTS];
  uint8_t sym[SUBPEL_SHIFTS];
  uint16_t pos_sum[SUBPEL_SHIFTS];
  uint16_t neg_sum[SUBPEL_SHIFTS];
} HighbdFilterPhaseInfo;

// Immutable phase properties for the built-in interpolation tables. Unknown
// filters fall back to the tap scans and worst-case range proof at dispatch.
static const HighbdFilterPhaseInfo highbd_filter_phase_info[6] = {
  { (const int16_t *)av2_sub_pel_filters_8,
    { 2, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6 },
    { 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 },
    { 128, 136, 142, 148, 152, 154, 156, 154, 156, 154, 156, 154, 152, 148, 142, 136 },
    { 0, 8, 14, 20, 24, 26, 28, 26, 28, 26, 28, 26, 24, 20, 14, 8 } },
  { (const int16_t *)av2_sub_pel_filters_4,
    { 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 },
    { 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 },
    { 128, 134, 140, 144, 148, 150, 152, 150, 152, 150, 152, 150, 148, 144, 140, 134 },
    { 0, 6, 12, 16, 20, 22, 24, 22, 24, 22, 24, 22, 20, 16, 12, 6 } },
  { (const int16_t *)av2_sub_pel_filters_8smooth,
    { 2, 6, 4, 4, 4, 4, 4, 6, 6, 6, 4, 4, 4, 4, 4, 6 },
    { 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 },
    { 128, 128, 128, 128, 128, 128, 128, 130, 132, 130, 128, 128, 128, 128, 128, 128 },
    { 0, 0, 0, 0, 0, 0, 0, 2, 4, 2, 0, 0, 0, 0, 0, 0 } },
  { (const int16_t *)av2_sub_pel_filters_8sharp,
    { 2, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8 },
    { 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 },
    { 128, 138, 150, 160, 170, 174, 178, 180, 184, 180, 178, 174, 170, 160, 150, 138 },
    { 0, 10, 22, 32, 42, 46, 50, 52, 56, 52, 50, 46, 42, 32, 22, 10 } },
  { (const int16_t *)av2_bilinear_filters,
    { 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 },
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128 },
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
  { (const int16_t *)av2_sub_pel_filters_4smooth,
    { 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 },
    { 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 },
    { 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128 },
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } }
};

static INLINE const HighbdFilterPhaseInfo *highbd_find_filter_phase_info(
    const InterpFilterParams *filter_params) {
  if (filter_params->taps != SUBPEL_TAPS) return NULL;
  const int16_t *const filter = filter_params->filter_ptr;
  switch (filter_params->interp_filter) {
    case EIGHTTAP_REGULAR:
      if (filter == (const int16_t *)av2_sub_pel_filters_8)
        return &highbd_filter_phase_info[0];
      if (filter == (const int16_t *)av2_sub_pel_filters_4)
        return &highbd_filter_phase_info[1];
      break;
    case EIGHTTAP_SMOOTH:
      if (filter == (const int16_t *)av2_sub_pel_filters_8smooth)
        return &highbd_filter_phase_info[2];
      if (filter == (const int16_t *)av2_sub_pel_filters_4smooth)
        return &highbd_filter_phase_info[5];
      break;
    case MULTITAP_SHARP:
      if (filter == (const int16_t *)av2_sub_pel_filters_8sharp)
        return &highbd_filter_phase_info[3];
      if (filter == (const int16_t *)av2_sub_pel_filters_4)
        return &highbd_filter_phase_info[1];
      break;
    case BILINEAR:
      if (filter == (const int16_t *)av2_bilinear_filters)
        return &highbd_filter_phase_info[4];
      break;
    default: break;
  }
  return NULL;
}

static INLINE int32x4_t x_sr_round_r3b4(int32x4_t v) {
  // Two rounding shifts by 3 then 4 equal (v + 68) >> 7.  Callers seed
  // each accumulator with 4, so a single rounding shift by 7 is exact.
  return vrshrq_n_s32(v, 7);
}

static INLINE int32x4_t x_sr_round_r5b2(int32x4_t v) {
  v = vrshrq_n_s32(v, 5);
  v = vrshrq_n_s32(v, 2);
  return v;
}

static INLINE int32x4_t x_sr_round_dyn(int32x4_t v, const int32x4_t r0_shift,
                                       const int32x4_t bits_shift) {
  v = vrshlq_s32(v, r0_shift);
  v = vrshlq_s32(v, bits_shift);
  return v;
}
static INLINE uint16x8_t x_sr_finish_8_r3b4(int32x4_t sum_lo,
    int32x4_t sum_hi, const int16x8_t zero, const int16x8_t max_val) {
  sum_lo = x_sr_round_r3b4(sum_lo);
  sum_hi = x_sr_round_r3b4(sum_hi);
  int16x8_t res = vcombine_s16(vqmovn_s32(sum_lo), vqmovn_s32(sum_hi));
  res = vmaxq_s16(res, zero);
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}

static INLINE uint16x4_t x_sr_finish_4_r3b4(int32x4_t sum, const int16x4_t zero, const int16x4_t max_val) {
  sum = x_sr_round_r3b4(sum);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, zero);
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}
static INLINE uint16x8_t x_sr_8_2tap_r3b4(const int16_t *s,
    const int16x8_t x_filter, const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum_lo = vdupq_n_s32(4);
  int32x4_t sum_hi = vdupq_n_s32(4);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s3), f_lo, 3);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s4), f_hi, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s4), f_hi, 0);
  return x_sr_finish_8_r3b4(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_2tap_r3b4(const int16_t *s,
    const int16x8_t x_filter, const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum = vdupq_n_s32(4);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  return x_sr_finish_4_r3b4(sum, zero, max_val);
}

static INLINE uint16x8_t x_sr_8_4tap_r3b4(const int16_t *s,
    const int16x8_t x_filter, const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum_lo = vdupq_n_s32(4);
  int32x4_t sum_hi = vdupq_n_s32(4);
  const int16x8_t s2 = vld1q_s16(s + 2);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  const int16x8_t s5 = vld1q_s16(s + 5);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s2), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s2), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s3), f_lo, 3);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s4), f_hi, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s4), f_hi, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s5), f_hi, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s5), f_hi, 1);
  return x_sr_finish_8_r3b4(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_4tap_r3b4(const int16_t *s,
    const int16x8_t x_filter, const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum = vdupq_n_s32(4);
  const int16x4_t s2 = vld1_s16(s + 2);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  const int16x4_t s5 = vld1_s16(s + 5);
  sum = vmlal_lane_s16(sum, s2, f_lo, 2);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vmlal_lane_s16(sum, s5, f_hi, 1);
  return x_sr_finish_4_r3b4(sum, zero, max_val);
}

static INLINE uint16x8_t x_sr_8_6tap_r3b4(const int16_t *s,
    const int16x8_t x_filter, const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum_lo = vdupq_n_s32(4);
  int32x4_t sum_hi = vdupq_n_s32(4);
  const int16x8_t s1 = vld1q_s16(s + 1);
  const int16x8_t s2 = vld1q_s16(s + 2);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  const int16x8_t s5 = vld1q_s16(s + 5);
  const int16x8_t s6 = vld1q_s16(s + 6);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s1), f_lo, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s1), f_lo, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s2), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s2), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s3), f_lo, 3);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s4), f_hi, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s4), f_hi, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s5), f_hi, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s5), f_hi, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s6), f_hi, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s6), f_hi, 2);
  return x_sr_finish_8_r3b4(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_6tap_r3b4(const int16_t *s,
    const int16x8_t x_filter, const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum = vdupq_n_s32(4);
  const int16x4_t s1 = vld1_s16(s + 1);
  const int16x4_t s2 = vld1_s16(s + 2);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  const int16x4_t s5 = vld1_s16(s + 5);
  const int16x4_t s6 = vld1_s16(s + 6);
  sum = vmlal_lane_s16(sum, s1, f_lo, 1);
  sum = vmlal_lane_s16(sum, s2, f_lo, 2);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vmlal_lane_s16(sum, s5, f_hi, 1);
  sum = vmlal_lane_s16(sum, s6, f_hi, 2);
  return x_sr_finish_4_r3b4(sum, zero, max_val);
}

static INLINE uint16x8_t x_sr_8_8tap_r3b4(const int16_t *s,
    const int16x8_t x_filter, const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum_lo = vdupq_n_s32(4);
  int32x4_t sum_hi = vdupq_n_s32(4);
  const int16x8_t s0 = vld1q_s16(s + 0);
  const int16x8_t s1 = vld1q_s16(s + 1);
  const int16x8_t s2 = vld1q_s16(s + 2);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  const int16x8_t s5 = vld1q_s16(s + 5);
  const int16x8_t s6 = vld1q_s16(s + 6);
  const int16x8_t s7 = vld1q_s16(s + 7);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s0), f_lo, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s0), f_lo, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s1), f_lo, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s1), f_lo, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s2), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s2), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s3), f_lo, 3);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s4), f_hi, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s4), f_hi, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s5), f_hi, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s5), f_hi, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s6), f_hi, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s6), f_hi, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s7), f_hi, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s7), f_hi, 3);
  return x_sr_finish_8_r3b4(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_8tap_r3b4(const int16_t *s,
    const int16x8_t x_filter, const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum = vdupq_n_s32(4);
  const int16x4_t s0 = vld1_s16(s + 0);
  const int16x4_t s1 = vld1_s16(s + 1);
  const int16x4_t s2 = vld1_s16(s + 2);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  const int16x4_t s5 = vld1_s16(s + 5);
  const int16x4_t s6 = vld1_s16(s + 6);
  const int16x4_t s7 = vld1_s16(s + 7);
  sum = vmlal_lane_s16(sum, s0, f_lo, 0);
  sum = vmlal_lane_s16(sum, s1, f_lo, 1);
  sum = vmlal_lane_s16(sum, s2, f_lo, 2);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vmlal_lane_s16(sum, s5, f_hi, 1);
  sum = vmlal_lane_s16(sum, s6, f_hi, 2);
  sum = vmlal_lane_s16(sum, s7, f_hi, 3);
  return x_sr_finish_4_r3b4(sum, zero, max_val);
}

static INLINE uint16x8_t x_sr_finish_8_r5b2(int32x4_t sum_lo,
    int32x4_t sum_hi, const int16x8_t zero, const int16x8_t max_val) {
  sum_lo = x_sr_round_r5b2(sum_lo);
  sum_hi = x_sr_round_r5b2(sum_hi);
  int16x8_t res = vcombine_s16(vqmovn_s32(sum_lo), vqmovn_s32(sum_hi));
  res = vmaxq_s16(res, zero);
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}

static INLINE uint16x4_t x_sr_finish_4_r5b2(int32x4_t sum, const int16x4_t zero, const int16x4_t max_val) {
  sum = x_sr_round_r5b2(sum);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, zero);
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}
static INLINE uint16x8_t x_sr_8_2tap_r5b2(const int16_t *s,
    const int16x8_t x_filter, const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s3), f_lo, 3);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s4), f_hi, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s4), f_hi, 0);
  return x_sr_finish_8_r5b2(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_2tap_r5b2(const int16_t *s,
    const int16x8_t x_filter, const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum = vdupq_n_s32(0);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  return x_sr_finish_4_r5b2(sum, zero, max_val);
}

static INLINE uint16x8_t x_sr_8_4tap_r5b2(const int16_t *s,
    const int16x8_t x_filter, const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  const int16x8_t s2 = vld1q_s16(s + 2);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  const int16x8_t s5 = vld1q_s16(s + 5);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s2), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s2), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s3), f_lo, 3);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s4), f_hi, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s4), f_hi, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s5), f_hi, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s5), f_hi, 1);
  return x_sr_finish_8_r5b2(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_4tap_r5b2(const int16_t *s,
    const int16x8_t x_filter, const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum = vdupq_n_s32(0);
  const int16x4_t s2 = vld1_s16(s + 2);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  const int16x4_t s5 = vld1_s16(s + 5);
  sum = vmlal_lane_s16(sum, s2, f_lo, 2);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vmlal_lane_s16(sum, s5, f_hi, 1);
  return x_sr_finish_4_r5b2(sum, zero, max_val);
}

static INLINE uint16x8_t x_sr_8_6tap_r5b2(const int16_t *s,
    const int16x8_t x_filter, const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  const int16x8_t s1 = vld1q_s16(s + 1);
  const int16x8_t s2 = vld1q_s16(s + 2);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  const int16x8_t s5 = vld1q_s16(s + 5);
  const int16x8_t s6 = vld1q_s16(s + 6);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s1), f_lo, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s1), f_lo, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s2), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s2), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s3), f_lo, 3);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s4), f_hi, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s4), f_hi, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s5), f_hi, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s5), f_hi, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s6), f_hi, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s6), f_hi, 2);
  return x_sr_finish_8_r5b2(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_6tap_r5b2(const int16_t *s,
    const int16x8_t x_filter, const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum = vdupq_n_s32(0);
  const int16x4_t s1 = vld1_s16(s + 1);
  const int16x4_t s2 = vld1_s16(s + 2);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  const int16x4_t s5 = vld1_s16(s + 5);
  const int16x4_t s6 = vld1_s16(s + 6);
  sum = vmlal_lane_s16(sum, s1, f_lo, 1);
  sum = vmlal_lane_s16(sum, s2, f_lo, 2);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vmlal_lane_s16(sum, s5, f_hi, 1);
  sum = vmlal_lane_s16(sum, s6, f_hi, 2);
  return x_sr_finish_4_r5b2(sum, zero, max_val);
}

static INLINE uint16x8_t x_sr_8_8tap_r5b2(const int16_t *s,
    const int16x8_t x_filter, const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  const int16x8_t s0 = vld1q_s16(s + 0);
  const int16x8_t s1 = vld1q_s16(s + 1);
  const int16x8_t s2 = vld1q_s16(s + 2);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  const int16x8_t s5 = vld1q_s16(s + 5);
  const int16x8_t s6 = vld1q_s16(s + 6);
  const int16x8_t s7 = vld1q_s16(s + 7);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s0), f_lo, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s0), f_lo, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s1), f_lo, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s1), f_lo, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s2), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s2), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s3), f_lo, 3);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s4), f_hi, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s4), f_hi, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s5), f_hi, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s5), f_hi, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s6), f_hi, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s6), f_hi, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s7), f_hi, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s7), f_hi, 3);
  return x_sr_finish_8_r5b2(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_8tap_r5b2(const int16_t *s,
    const int16x8_t x_filter, const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum = vdupq_n_s32(0);
  const int16x4_t s0 = vld1_s16(s + 0);
  const int16x4_t s1 = vld1_s16(s + 1);
  const int16x4_t s2 = vld1_s16(s + 2);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  const int16x4_t s5 = vld1_s16(s + 5);
  const int16x4_t s6 = vld1_s16(s + 6);
  const int16x4_t s7 = vld1_s16(s + 7);
  sum = vmlal_lane_s16(sum, s0, f_lo, 0);
  sum = vmlal_lane_s16(sum, s1, f_lo, 1);
  sum = vmlal_lane_s16(sum, s2, f_lo, 2);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vmlal_lane_s16(sum, s5, f_hi, 1);
  sum = vmlal_lane_s16(sum, s6, f_hi, 2);
  sum = vmlal_lane_s16(sum, s7, f_hi, 3);
  return x_sr_finish_4_r5b2(sum, zero, max_val);
}

static INLINE uint16x8_t x_sr_finish_8_dyn(int32x4_t sum_lo,
    int32x4_t sum_hi, const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  sum_lo = x_sr_round_dyn(sum_lo, r0_shift, bits_shift);
  sum_hi = x_sr_round_dyn(sum_hi, r0_shift, bits_shift);
  int16x8_t res = vcombine_s16(vqmovn_s32(sum_lo), vqmovn_s32(sum_hi));
  res = vmaxq_s16(res, zero);
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}

static INLINE uint16x4_t x_sr_finish_4_dyn(int32x4_t sum, const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  sum = x_sr_round_dyn(sum, r0_shift, bits_shift);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, zero);
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}
static INLINE uint16x8_t x_sr_8_2tap_dyn(const int16_t *s,
    const int16x8_t x_filter, const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s3), f_lo, 3);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s4), f_hi, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s4), f_hi, 0);
  return x_sr_finish_8_dyn(sum_lo, sum_hi, r0_shift, bits_shift, zero,
                             max_val);
}
static INLINE uint16x4_t x_sr_4_2tap_dyn(const int16_t *s,
    const int16x8_t x_filter, const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum = vdupq_n_s32(0);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  return x_sr_finish_4_dyn(sum, r0_shift, bits_shift, zero, max_val);
}

static INLINE uint16x8_t x_sr_8_4tap_dyn(const int16_t *s,
    const int16x8_t x_filter, const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  const int16x8_t s2 = vld1q_s16(s + 2);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  const int16x8_t s5 = vld1q_s16(s + 5);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s2), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s2), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s3), f_lo, 3);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s4), f_hi, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s4), f_hi, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s5), f_hi, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s5), f_hi, 1);
  return x_sr_finish_8_dyn(sum_lo, sum_hi, r0_shift, bits_shift, zero,
                             max_val);
}
static INLINE uint16x4_t x_sr_4_4tap_dyn(const int16_t *s,
    const int16x8_t x_filter, const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum = vdupq_n_s32(0);
  const int16x4_t s2 = vld1_s16(s + 2);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  const int16x4_t s5 = vld1_s16(s + 5);
  sum = vmlal_lane_s16(sum, s2, f_lo, 2);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vmlal_lane_s16(sum, s5, f_hi, 1);
  return x_sr_finish_4_dyn(sum, r0_shift, bits_shift, zero, max_val);
}

static INLINE uint16x8_t x_sr_8_6tap_dyn(const int16_t *s,
    const int16x8_t x_filter, const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  const int16x8_t s1 = vld1q_s16(s + 1);
  const int16x8_t s2 = vld1q_s16(s + 2);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  const int16x8_t s5 = vld1q_s16(s + 5);
  const int16x8_t s6 = vld1q_s16(s + 6);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s1), f_lo, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s1), f_lo, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s2), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s2), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s3), f_lo, 3);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s4), f_hi, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s4), f_hi, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s5), f_hi, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s5), f_hi, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s6), f_hi, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s6), f_hi, 2);
  return x_sr_finish_8_dyn(sum_lo, sum_hi, r0_shift, bits_shift, zero,
                             max_val);
}
static INLINE uint16x4_t x_sr_4_6tap_dyn(const int16_t *s,
    const int16x8_t x_filter, const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum = vdupq_n_s32(0);
  const int16x4_t s1 = vld1_s16(s + 1);
  const int16x4_t s2 = vld1_s16(s + 2);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  const int16x4_t s5 = vld1_s16(s + 5);
  const int16x4_t s6 = vld1_s16(s + 6);
  sum = vmlal_lane_s16(sum, s1, f_lo, 1);
  sum = vmlal_lane_s16(sum, s2, f_lo, 2);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vmlal_lane_s16(sum, s5, f_hi, 1);
  sum = vmlal_lane_s16(sum, s6, f_hi, 2);
  return x_sr_finish_4_dyn(sum, r0_shift, bits_shift, zero, max_val);
}

static INLINE uint16x8_t x_sr_8_8tap_dyn(const int16_t *s,
    const int16x8_t x_filter, const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  const int16x8_t s0 = vld1q_s16(s + 0);
  const int16x8_t s1 = vld1q_s16(s + 1);
  const int16x8_t s2 = vld1q_s16(s + 2);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  const int16x8_t s5 = vld1q_s16(s + 5);
  const int16x8_t s6 = vld1q_s16(s + 6);
  const int16x8_t s7 = vld1q_s16(s + 7);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s0), f_lo, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s0), f_lo, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s1), f_lo, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s1), f_lo, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s2), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s2), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s3), f_lo, 3);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s4), f_hi, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s4), f_hi, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s5), f_hi, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s5), f_hi, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s6), f_hi, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s6), f_hi, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(s7), f_hi, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(s7), f_hi, 3);
  return x_sr_finish_8_dyn(sum_lo, sum_hi, r0_shift, bits_shift, zero,
                             max_val);
}
static INLINE uint16x4_t x_sr_4_8tap_dyn(const int16_t *s,
    const int16x8_t x_filter, const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  int32x4_t sum = vdupq_n_s32(0);
  const int16x4_t s0 = vld1_s16(s + 0);
  const int16x4_t s1 = vld1_s16(s + 1);
  const int16x4_t s2 = vld1_s16(s + 2);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  const int16x4_t s5 = vld1_s16(s + 5);
  const int16x4_t s6 = vld1_s16(s + 6);
  const int16x4_t s7 = vld1_s16(s + 7);
  sum = vmlal_lane_s16(sum, s0, f_lo, 0);
  sum = vmlal_lane_s16(sum, s1, f_lo, 1);
  sum = vmlal_lane_s16(sum, s2, f_lo, 2);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vmlal_lane_s16(sum, s5, f_hi, 1);
  sum = vmlal_lane_s16(sum, s6, f_hi, 2);
  sum = vmlal_lane_s16(sum, s7, f_hi, 3);
  return x_sr_finish_4_dyn(sum, r0_shift, bits_shift, zero, max_val);
}

static INLINE uint16x8_t x_sr_8_sym_4tap_r3b4(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x8_t p0 = vaddq_s16(vld1q_s16(s + 2), vld1q_s16(s + 5));
  const int16x8_t p1 = vaddq_s16(vld1q_s16(s + 3), vld1q_s16(s + 4));
  int32x4_t sum_lo = vdupq_n_s32(4);
  int32x4_t sum_hi = vdupq_n_s32(4);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p0), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p0), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p1), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p1), f_lo, 3);
  return x_sr_finish_8_r3b4(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_sym_4tap_r3b4(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t p0 = vadd_s16(vld1_s16(s + 2), vld1_s16(s + 5));
  const int16x4_t p1 = vadd_s16(vld1_s16(s + 3), vld1_s16(s + 4));
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(4), p0, f_lo, 2);
  sum = vmlal_lane_s16(sum, p1, f_lo, 3);
  return x_sr_finish_4_r3b4(sum, zero, max_val);
}
static INLINE uint16x8_t x_sr_8_sym_4tap_r5b2(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x8_t p0 = vaddq_s16(vld1q_s16(s + 2), vld1q_s16(s + 5));
  const int16x8_t p1 = vaddq_s16(vld1q_s16(s + 3), vld1q_s16(s + 4));
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p0), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p0), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p1), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p1), f_lo, 3);
  return x_sr_finish_8_r5b2(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_sym_4tap_r5b2(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t p0 = vadd_s16(vld1_s16(s + 2), vld1_s16(s + 5));
  const int16x4_t p1 = vadd_s16(vld1_s16(s + 3), vld1_s16(s + 4));
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(0), p0, f_lo, 2);
  sum = vmlal_lane_s16(sum, p1, f_lo, 3);
  return x_sr_finish_4_r5b2(sum, zero, max_val);
}
static INLINE uint16x8_t x_sr_8_sym_4tap_dyn(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x8_t p0 = vaddq_s16(vld1q_s16(s + 2), vld1q_s16(s + 5));
  const int16x8_t p1 = vaddq_s16(vld1q_s16(s + 3), vld1q_s16(s + 4));
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p0), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p0), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p1), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p1), f_lo, 3);
  return x_sr_finish_8_dyn(sum_lo, sum_hi, r0_shift, bits_shift,
                             zero, max_val);
}
static INLINE uint16x4_t x_sr_4_sym_4tap_dyn(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t p0 = vadd_s16(vld1_s16(s + 2), vld1_s16(s + 5));
  const int16x4_t p1 = vadd_s16(vld1_s16(s + 3), vld1_s16(s + 4));
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(0), p0, f_lo, 2);
  sum = vmlal_lane_s16(sum, p1, f_lo, 3);
  return x_sr_finish_4_dyn(sum, r0_shift, bits_shift, zero, max_val);
}
static INLINE uint16x8_t x_sr_8_sym_6tap_r3b4(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x8_t p0 = vaddq_s16(vld1q_s16(s + 1), vld1q_s16(s + 6));
  const int16x8_t p1 = vaddq_s16(vld1q_s16(s + 2), vld1q_s16(s + 5));
  const int16x8_t p2 = vaddq_s16(vld1q_s16(s + 3), vld1q_s16(s + 4));
  int32x4_t sum_lo = vdupq_n_s32(4);
  int32x4_t sum_hi = vdupq_n_s32(4);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p0), f_lo, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p0), f_lo, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p1), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p1), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p2), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p2), f_lo, 3);
  return x_sr_finish_8_r3b4(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_sym_6tap_r3b4(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t p0 = vadd_s16(vld1_s16(s + 1), vld1_s16(s + 6));
  const int16x4_t p1 = vadd_s16(vld1_s16(s + 2), vld1_s16(s + 5));
  const int16x4_t p2 = vadd_s16(vld1_s16(s + 3), vld1_s16(s + 4));
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(4), p0, f_lo, 1);
  sum = vmlal_lane_s16(sum, p1, f_lo, 2);
  sum = vmlal_lane_s16(sum, p2, f_lo, 3);
  return x_sr_finish_4_r3b4(sum, zero, max_val);
}
static INLINE uint16x8_t x_sr_8_sym_6tap_r5b2(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x8_t p0 = vaddq_s16(vld1q_s16(s + 1), vld1q_s16(s + 6));
  const int16x8_t p1 = vaddq_s16(vld1q_s16(s + 2), vld1q_s16(s + 5));
  const int16x8_t p2 = vaddq_s16(vld1q_s16(s + 3), vld1q_s16(s + 4));
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p0), f_lo, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p0), f_lo, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p1), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p1), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p2), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p2), f_lo, 3);
  return x_sr_finish_8_r5b2(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_sym_6tap_r5b2(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t p0 = vadd_s16(vld1_s16(s + 1), vld1_s16(s + 6));
  const int16x4_t p1 = vadd_s16(vld1_s16(s + 2), vld1_s16(s + 5));
  const int16x4_t p2 = vadd_s16(vld1_s16(s + 3), vld1_s16(s + 4));
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(0), p0, f_lo, 1);
  sum = vmlal_lane_s16(sum, p1, f_lo, 2);
  sum = vmlal_lane_s16(sum, p2, f_lo, 3);
  return x_sr_finish_4_r5b2(sum, zero, max_val);
}
static INLINE uint16x8_t x_sr_8_sym_6tap_dyn(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x8_t p0 = vaddq_s16(vld1q_s16(s + 1), vld1q_s16(s + 6));
  const int16x8_t p1 = vaddq_s16(vld1q_s16(s + 2), vld1q_s16(s + 5));
  const int16x8_t p2 = vaddq_s16(vld1q_s16(s + 3), vld1q_s16(s + 4));
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p0), f_lo, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p0), f_lo, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p1), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p1), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p2), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p2), f_lo, 3);
  return x_sr_finish_8_dyn(sum_lo, sum_hi, r0_shift, bits_shift,
                             zero, max_val);
}
static INLINE uint16x4_t x_sr_4_sym_6tap_dyn(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t p0 = vadd_s16(vld1_s16(s + 1), vld1_s16(s + 6));
  const int16x4_t p1 = vadd_s16(vld1_s16(s + 2), vld1_s16(s + 5));
  const int16x4_t p2 = vadd_s16(vld1_s16(s + 3), vld1_s16(s + 4));
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(0), p0, f_lo, 1);
  sum = vmlal_lane_s16(sum, p1, f_lo, 2);
  sum = vmlal_lane_s16(sum, p2, f_lo, 3);
  return x_sr_finish_4_dyn(sum, r0_shift, bits_shift, zero, max_val);
}
static INLINE uint16x8_t x_sr_8_sym_8tap_r3b4(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x8_t p0 = vaddq_s16(vld1q_s16(s + 0), vld1q_s16(s + 7));
  const int16x8_t p1 = vaddq_s16(vld1q_s16(s + 1), vld1q_s16(s + 6));
  const int16x8_t p2 = vaddq_s16(vld1q_s16(s + 2), vld1q_s16(s + 5));
  const int16x8_t p3 = vaddq_s16(vld1q_s16(s + 3), vld1q_s16(s + 4));
  int32x4_t sum_lo = vdupq_n_s32(4);
  int32x4_t sum_hi = vdupq_n_s32(4);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p0), f_lo, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p0), f_lo, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p1), f_lo, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p1), f_lo, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p2), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p2), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p3), f_lo, 3);
  return x_sr_finish_8_r3b4(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_sym_8tap_r3b4(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t p0 = vadd_s16(vld1_s16(s + 0), vld1_s16(s + 7));
  const int16x4_t p1 = vadd_s16(vld1_s16(s + 1), vld1_s16(s + 6));
  const int16x4_t p2 = vadd_s16(vld1_s16(s + 2), vld1_s16(s + 5));
  const int16x4_t p3 = vadd_s16(vld1_s16(s + 3), vld1_s16(s + 4));
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(4), p0, f_lo, 0);
  sum = vmlal_lane_s16(sum, p1, f_lo, 1);
  sum = vmlal_lane_s16(sum, p2, f_lo, 2);
  sum = vmlal_lane_s16(sum, p3, f_lo, 3);
  return x_sr_finish_4_r3b4(sum, zero, max_val);
}
static INLINE uint16x8_t x_sr_8_sym_8tap_r5b2(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x8_t p0 = vaddq_s16(vld1q_s16(s + 0), vld1q_s16(s + 7));
  const int16x8_t p1 = vaddq_s16(vld1q_s16(s + 1), vld1q_s16(s + 6));
  const int16x8_t p2 = vaddq_s16(vld1q_s16(s + 2), vld1q_s16(s + 5));
  const int16x8_t p3 = vaddq_s16(vld1q_s16(s + 3), vld1q_s16(s + 4));
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p0), f_lo, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p0), f_lo, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p1), f_lo, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p1), f_lo, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p2), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p2), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p3), f_lo, 3);
  return x_sr_finish_8_r5b2(sum_lo, sum_hi, zero, max_val);
}
static INLINE uint16x4_t x_sr_4_sym_8tap_r5b2(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t p0 = vadd_s16(vld1_s16(s + 0), vld1_s16(s + 7));
  const int16x4_t p1 = vadd_s16(vld1_s16(s + 1), vld1_s16(s + 6));
  const int16x4_t p2 = vadd_s16(vld1_s16(s + 2), vld1_s16(s + 5));
  const int16x4_t p3 = vadd_s16(vld1_s16(s + 3), vld1_s16(s + 4));
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(0), p0, f_lo, 0);
  sum = vmlal_lane_s16(sum, p1, f_lo, 1);
  sum = vmlal_lane_s16(sum, p2, f_lo, 2);
  sum = vmlal_lane_s16(sum, p3, f_lo, 3);
  return x_sr_finish_4_r5b2(sum, zero, max_val);
}
static INLINE uint16x8_t x_sr_8_sym_8tap_dyn(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x8_t p0 = vaddq_s16(vld1q_s16(s + 0), vld1q_s16(s + 7));
  const int16x8_t p1 = vaddq_s16(vld1q_s16(s + 1), vld1q_s16(s + 6));
  const int16x8_t p2 = vaddq_s16(vld1q_s16(s + 2), vld1q_s16(s + 5));
  const int16x8_t p3 = vaddq_s16(vld1q_s16(s + 3), vld1q_s16(s + 4));
  int32x4_t sum_lo = vdupq_n_s32(0);
  int32x4_t sum_hi = vdupq_n_s32(0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p0), f_lo, 0);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p0), f_lo, 0);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p1), f_lo, 1);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p1), f_lo, 1);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p2), f_lo, 2);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p2), f_lo, 2);
  sum_lo = vmlal_lane_s16(sum_lo, vget_low_s16(p3), f_lo, 3);
  sum_hi = vmlal_lane_s16(sum_hi, vget_high_s16(p3), f_lo, 3);
  return x_sr_finish_8_dyn(sum_lo, sum_hi, r0_shift, bits_shift,
                             zero, max_val);
}
static INLINE uint16x4_t x_sr_4_sym_8tap_dyn(
    const int16_t *s, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x4_t zero, const int16x4_t max_val) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t p0 = vadd_s16(vld1_s16(s + 0), vld1_s16(s + 7));
  const int16x4_t p1 = vadd_s16(vld1_s16(s + 1), vld1_s16(s + 6));
  const int16x4_t p2 = vadd_s16(vld1_s16(s + 2), vld1_s16(s + 5));
  const int16x4_t p3 = vadd_s16(vld1_s16(s + 3), vld1_s16(s + 4));
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(0), p0, f_lo, 0);
  sum = vmlal_lane_s16(sum, p1, f_lo, 1);
  sum = vmlal_lane_s16(sum, p2, f_lo, 2);
  sum = vmlal_lane_s16(sum, p3, f_lo, 3);
  return x_sr_finish_4_dyn(sum, r0_shift, bits_shift, zero, max_val);
}

#define DEFINE_X_SR_ROWS_SYM(NAME, KERNEL8, KERNEL4)                          \
  static inline void NAME(                                                    \
      const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w, \
      int h, int fo_horiz, const int16x8_t x_filter,                          \
      const int32x4_t r0_shift, const int32x4_t bits_shift,                   \
      const int16x8_t zero_s16, const int16x8_t max_val) {                    \
    const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);                      \
    const int16x4_t max_val_4 = vget_low_s16(max_val);                        \
    for (int y = 0; y < h; ++y) {                                             \
      const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;    \
      uint16_t *d = dst + y * dst_stride;                                     \
      int x = 0;                                                              \
      for (; x + 8 <= w; x += 8) {                                            \
        vst1q_u16(d + x, KERNEL8(s + x, x_filter, r0_shift, bits_shift,       \
                                 zero_s16, max_val));                         \
      }                                                                       \
      if (x + 4 <= w) {                                                       \
        vst1_u16(d + x, KERNEL4(s + x, x_filter, r0_shift, bits_shift,        \
                                zero_s16_4, max_val_4));                      \
      }                                                                       \
    }                                                                         \
  }

DEFINE_X_SR_ROWS_SYM(x_sr_rows_r3b4_sym_4tap, x_sr_8_sym_4tap_r3b4,
                     x_sr_4_sym_4tap_r3b4)
DEFINE_X_SR_ROWS_SYM(x_sr_rows_r3b4_sym_6tap, x_sr_8_sym_6tap_r3b4,
                     x_sr_4_sym_6tap_r3b4)
DEFINE_X_SR_ROWS_SYM(x_sr_rows_r3b4_sym_8tap, x_sr_8_sym_8tap_r3b4,
                     x_sr_4_sym_8tap_r3b4)
DEFINE_X_SR_ROWS_SYM(x_sr_rows_r5b2_sym_4tap, x_sr_8_sym_4tap_r5b2,
                     x_sr_4_sym_4tap_r5b2)
DEFINE_X_SR_ROWS_SYM(x_sr_rows_r5b2_sym_6tap, x_sr_8_sym_6tap_r5b2,
                     x_sr_4_sym_6tap_r5b2)
DEFINE_X_SR_ROWS_SYM(x_sr_rows_r5b2_sym_8tap, x_sr_8_sym_8tap_r5b2,
                     x_sr_4_sym_8tap_r5b2)
DEFINE_X_SR_ROWS_SYM(x_sr_rows_dyn_sym_4tap, x_sr_8_sym_4tap_dyn,
                     x_sr_4_sym_4tap_dyn)
DEFINE_X_SR_ROWS_SYM(x_sr_rows_dyn_sym_6tap, x_sr_8_sym_6tap_dyn,
                     x_sr_4_sym_6tap_dyn)
DEFINE_X_SR_ROWS_SYM(x_sr_rows_dyn_sym_8tap, x_sr_8_sym_8tap_dyn,
                     x_sr_4_sym_8tap_dyn)

static inline void x_sr_rows_r3b4_2tap(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, int fo_horiz, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero_s16, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);
  const int16x4_t max_val_4 = vget_low_s16(max_val);
  for (int y = 0; y < h; ++y) {
    const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
    uint16_t *d = dst + y * dst_stride;
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      vst1q_u16(d + x, x_sr_8_2tap_r3b4(s + x, x_filter, zero_s16, max_val));
    }
    if (x + 4 <= w) {
      vst1_u16(d + x, x_sr_4_2tap_r3b4(s + x, x_filter, zero_s16_4, max_val_4));
      x += 4;
    }
  }
}

static inline void x_sr_rows_r3b4_4tap(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, int fo_horiz, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero_s16, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);
  const int16x4_t max_val_4 = vget_low_s16(max_val);
  for (int y = 0; y < h; ++y) {
    const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
    uint16_t *d = dst + y * dst_stride;
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      vst1q_u16(d + x, x_sr_8_4tap_r3b4(s + x, x_filter, zero_s16, max_val));
    }
    if (x + 4 <= w) {
      vst1_u16(d + x, x_sr_4_4tap_r3b4(s + x, x_filter, zero_s16_4, max_val_4));
      x += 4;
    }
  }
}

static inline void x_sr_rows_r3b4_6tap(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, int fo_horiz, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero_s16, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);
  const int16x4_t max_val_4 = vget_low_s16(max_val);
  for (int y = 0; y < h; ++y) {
    const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
    uint16_t *d = dst + y * dst_stride;
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      vst1q_u16(d + x, x_sr_8_6tap_r3b4(s + x, x_filter, zero_s16, max_val));
    }
    if (x + 4 <= w) {
      vst1_u16(d + x, x_sr_4_6tap_r3b4(s + x, x_filter, zero_s16_4, max_val_4));
      x += 4;
    }
  }
}

static inline void x_sr_rows_r3b4_8tap(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, int fo_horiz, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero_s16, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);
  const int16x4_t max_val_4 = vget_low_s16(max_val);
  for (int y = 0; y < h; ++y) {
    const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
    uint16_t *d = dst + y * dst_stride;
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      vst1q_u16(d + x, x_sr_8_8tap_r3b4(s + x, x_filter, zero_s16, max_val));
    }
    if (x + 4 <= w) {
      vst1_u16(d + x, x_sr_4_8tap_r3b4(s + x, x_filter, zero_s16_4, max_val_4));
      x += 4;
    }
  }
}

static inline void x_sr_rows_r5b2_2tap(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, int fo_horiz, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero_s16, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);
  const int16x4_t max_val_4 = vget_low_s16(max_val);
  for (int y = 0; y < h; ++y) {
    const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
    uint16_t *d = dst + y * dst_stride;
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      vst1q_u16(d + x, x_sr_8_2tap_r5b2(s + x, x_filter, zero_s16, max_val));
    }
    if (x + 4 <= w) {
      vst1_u16(d + x, x_sr_4_2tap_r5b2(s + x, x_filter, zero_s16_4, max_val_4));
      x += 4;
    }
  }
}

static inline void x_sr_rows_r5b2_4tap(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, int fo_horiz, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero_s16, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);
  const int16x4_t max_val_4 = vget_low_s16(max_val);
  for (int y = 0; y < h; ++y) {
    const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
    uint16_t *d = dst + y * dst_stride;
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      vst1q_u16(d + x, x_sr_8_4tap_r5b2(s + x, x_filter, zero_s16, max_val));
    }
    if (x + 4 <= w) {
      vst1_u16(d + x, x_sr_4_4tap_r5b2(s + x, x_filter, zero_s16_4, max_val_4));
      x += 4;
    }
  }
}

static inline void x_sr_rows_r5b2_6tap(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, int fo_horiz, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero_s16, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);
  const int16x4_t max_val_4 = vget_low_s16(max_val);
  for (int y = 0; y < h; ++y) {
    const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
    uint16_t *d = dst + y * dst_stride;
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      vst1q_u16(d + x, x_sr_8_6tap_r5b2(s + x, x_filter, zero_s16, max_val));
    }
    if (x + 4 <= w) {
      vst1_u16(d + x, x_sr_4_6tap_r5b2(s + x, x_filter, zero_s16_4, max_val_4));
      x += 4;
    }
  }
}

static inline void x_sr_rows_r5b2_8tap(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, int fo_horiz, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero_s16, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);
  const int16x4_t max_val_4 = vget_low_s16(max_val);
  for (int y = 0; y < h; ++y) {
    const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
    uint16_t *d = dst + y * dst_stride;
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      vst1q_u16(d + x, x_sr_8_8tap_r5b2(s + x, x_filter, zero_s16, max_val));
    }
    if (x + 4 <= w) {
      vst1_u16(d + x, x_sr_4_8tap_r5b2(s + x, x_filter, zero_s16_4, max_val_4));
      x += 4;
    }
  }
}

static inline void x_sr_rows_dyn_2tap(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, int fo_horiz, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero_s16, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);
  const int16x4_t max_val_4 = vget_low_s16(max_val);
  for (int y = 0; y < h; ++y) {
    const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
    uint16_t *d = dst + y * dst_stride;
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      vst1q_u16(d + x, x_sr_8_2tap_dyn(s + x, x_filter, r0_shift, bits_shift, zero_s16, max_val));
    }
    if (x + 4 <= w) {
      vst1_u16(d + x, x_sr_4_2tap_dyn(s + x, x_filter, r0_shift, bits_shift, zero_s16_4, max_val_4));
      x += 4;
    }
  }
}

static inline void x_sr_rows_dyn_4tap(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, int fo_horiz, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero_s16, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);
  const int16x4_t max_val_4 = vget_low_s16(max_val);
  for (int y = 0; y < h; ++y) {
    const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
    uint16_t *d = dst + y * dst_stride;
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      vst1q_u16(d + x, x_sr_8_4tap_dyn(s + x, x_filter, r0_shift, bits_shift, zero_s16, max_val));
    }
    if (x + 4 <= w) {
      vst1_u16(d + x, x_sr_4_4tap_dyn(s + x, x_filter, r0_shift, bits_shift, zero_s16_4, max_val_4));
      x += 4;
    }
  }
}

static inline void x_sr_rows_dyn_6tap(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, int fo_horiz, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero_s16, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);
  const int16x4_t max_val_4 = vget_low_s16(max_val);
  for (int y = 0; y < h; ++y) {
    const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
    uint16_t *d = dst + y * dst_stride;
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      vst1q_u16(d + x, x_sr_8_6tap_dyn(s + x, x_filter, r0_shift, bits_shift, zero_s16, max_val));
    }
    if (x + 4 <= w) {
      vst1_u16(d + x, x_sr_4_6tap_dyn(s + x, x_filter, r0_shift, bits_shift, zero_s16_4, max_val_4));
      x += 4;
    }
  }
}

static inline void x_sr_rows_dyn_8tap(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, int fo_horiz, const int16x8_t x_filter,
    const int32x4_t r0_shift, const int32x4_t bits_shift,
    const int16x8_t zero_s16, const int16x8_t max_val) {
  (void)r0_shift;
  (void)bits_shift;
  const int16x4_t zero_s16_4 = vget_low_s16(zero_s16);
  const int16x4_t max_val_4 = vget_low_s16(max_val);
  for (int y = 0; y < h; ++y) {
    const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
    uint16_t *d = dst + y * dst_stride;
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      vst1q_u16(d + x, x_sr_8_8tap_dyn(s + x, x_filter, r0_shift, bits_shift, zero_s16, max_val));
    }
    if (x + 4 <= w) {
      vst1_u16(d + x, x_sr_4_8tap_dyn(s + x, x_filter, r0_shift, bits_shift, zero_s16_4, max_val_4));
      x += 4;
    }
  }
}

void av2_highbd_convolve_x_sr_neon(const uint16_t *src, int src_stride,
                                   uint16_t *dst, int dst_stride, int w, int h,
                                   const InterpFilterParams *filter_params_x,
                                   const int subpel_x_qn,
                                   ConvolveParams *conv_params, int bd) {
  if (filter_params_x->taps > SUBPEL_TAPS) {
    av2_highbd_convolve_x_sr_c(src, src_stride, dst, dst_stride, w, h,
                               filter_params_x, subpel_x_qn, conv_params, bd);
    return;
  }
  const int fo_horiz = filter_params_x->taps / 2 - 1;
  const int bits = FILTER_BITS - conv_params->round_0;
  assert(bits >= 0);
  const int16_t *x_filter_ptr = av2_get_interp_filter_subpel_kernel(
      filter_params_x, subpel_x_qn & SUBPEL_MASK);
  const int16x8_t zero_s16 = vdupq_n_s16(0);
  const int16x8_t max_val = vdupq_n_s16((1 << bd) - 1);
  const int32x4_t r0_shift = vdupq_n_s32(-conv_params->round_0);
  const int32x4_t bits_shift = vdupq_n_s32(-bits);
  const int16x8_t x_filter = vld1q_s16(x_filter_ptr);
  const int round_0 = conv_params->round_0;
  int x_tap_class = 8;
  if (x_filter_ptr[0] == 0 && x_filter_ptr[1] == 0 &&
      x_filter_ptr[6] == 0 && x_filter_ptr[7] == 0) {
    if (x_filter_ptr[2] == 0 && x_filter_ptr[5] == 0) {
      x_tap_class = 2;
    } else {
      x_tap_class = 4;
    }
  } else if (x_filter_ptr[0] == 0 && x_filter_ptr[7] == 0) {
    x_tap_class = 6;
  }
  const bool x_sym =
      x_tap_class == 4
          ? (x_filter_ptr[2] == x_filter_ptr[5] &&
             x_filter_ptr[3] == x_filter_ptr[4])
          : x_tap_class == 6
                ? (x_filter_ptr[1] == x_filter_ptr[6] &&
                   x_filter_ptr[2] == x_filter_ptr[5] &&
                   x_filter_ptr[3] == x_filter_ptr[4])
                : x_tap_class == 8
                      ? (x_filter_ptr[0] == x_filter_ptr[7] &&
                         x_filter_ptr[1] == x_filter_ptr[6] &&
                         x_filter_ptr[2] == x_filter_ptr[5] &&
                         x_filter_ptr[3] == x_filter_ptr[4])
                      : false;
  if (round_0 == 3 && bits == 4) {
    if (x_tap_class == 2) {
      x_sr_rows_r3b4_2tap(src, src_stride, dst, dst_stride, w, h,
                            fo_horiz, x_filter, r0_shift, bits_shift,
                            zero_s16, max_val);
    } else if (x_tap_class == 4) {
      if (x_sym) {
        x_sr_rows_r3b4_sym_4tap(src, src_stride, dst, dst_stride, w, h,
                                fo_horiz, x_filter, r0_shift, bits_shift,
                                zero_s16, max_val);
      } else {
        x_sr_rows_r3b4_4tap(src, src_stride, dst, dst_stride, w, h,
                            fo_horiz, x_filter, r0_shift, bits_shift,
                            zero_s16, max_val);
      }
    } else if (x_tap_class == 6) {
      if (x_sym) {
        x_sr_rows_r3b4_sym_6tap(src, src_stride, dst, dst_stride, w, h,
                                fo_horiz, x_filter, r0_shift, bits_shift,
                                zero_s16, max_val);
      } else {
        x_sr_rows_r3b4_6tap(src, src_stride, dst, dst_stride, w, h,
                            fo_horiz, x_filter, r0_shift, bits_shift,
                            zero_s16, max_val);
      }
    } else if (x_tap_class == 8) {
      if (x_sym) {
        x_sr_rows_r3b4_sym_8tap(src, src_stride, dst, dst_stride, w, h,
                                fo_horiz, x_filter, r0_shift, bits_shift,
                                zero_s16, max_val);
      } else {
        x_sr_rows_r3b4_8tap(src, src_stride, dst, dst_stride, w, h,
                            fo_horiz, x_filter, r0_shift, bits_shift,
                            zero_s16, max_val);
      }
    }
  } else if (round_0 == 5 && bits == 2) {
    if (x_tap_class == 2) {
      x_sr_rows_r5b2_2tap(src, src_stride, dst, dst_stride, w, h,
                            fo_horiz, x_filter, r0_shift, bits_shift,
                            zero_s16, max_val);
    } else if (x_tap_class == 4) {
      if (x_sym) {
        x_sr_rows_r5b2_sym_4tap(src, src_stride, dst, dst_stride, w, h,
                                fo_horiz, x_filter, r0_shift, bits_shift,
                                zero_s16, max_val);
      } else {
        x_sr_rows_r5b2_4tap(src, src_stride, dst, dst_stride, w, h,
                            fo_horiz, x_filter, r0_shift, bits_shift,
                            zero_s16, max_val);
      }
    } else if (x_tap_class == 6) {
      if (x_sym) {
        x_sr_rows_r5b2_sym_6tap(src, src_stride, dst, dst_stride, w, h,
                                fo_horiz, x_filter, r0_shift, bits_shift,
                                zero_s16, max_val);
      } else {
        x_sr_rows_r5b2_6tap(src, src_stride, dst, dst_stride, w, h,
                            fo_horiz, x_filter, r0_shift, bits_shift,
                            zero_s16, max_val);
      }
    } else if (x_tap_class == 8) {
      if (x_sym) {
        x_sr_rows_r5b2_sym_8tap(src, src_stride, dst, dst_stride, w, h,
                                fo_horiz, x_filter, r0_shift, bits_shift,
                                zero_s16, max_val);
      } else {
        x_sr_rows_r5b2_8tap(src, src_stride, dst, dst_stride, w, h,
                            fo_horiz, x_filter, r0_shift, bits_shift,
                            zero_s16, max_val);
      }
    }
  } else {
    if (x_tap_class == 2) {
      x_sr_rows_dyn_2tap(src, src_stride, dst, dst_stride, w, h,
                            fo_horiz, x_filter, r0_shift, bits_shift,
                            zero_s16, max_val);
    } else if (x_tap_class == 4) {
      if (x_sym) {
        x_sr_rows_dyn_sym_4tap(src, src_stride, dst, dst_stride, w, h,
                               fo_horiz, x_filter, r0_shift, bits_shift,
                               zero_s16, max_val);
      } else {
        x_sr_rows_dyn_4tap(src, src_stride, dst, dst_stride, w, h,
                            fo_horiz, x_filter, r0_shift, bits_shift,
                            zero_s16, max_val);
      }
    } else if (x_tap_class == 6) {
      if (x_sym) {
        x_sr_rows_dyn_sym_6tap(src, src_stride, dst, dst_stride, w, h,
                               fo_horiz, x_filter, r0_shift, bits_shift,
                               zero_s16, max_val);
      } else {
        x_sr_rows_dyn_6tap(src, src_stride, dst, dst_stride, w, h,
                            fo_horiz, x_filter, r0_shift, bits_shift,
                            zero_s16, max_val);
      }
    } else if (x_tap_class == 8) {
      if (x_sym) {
        x_sr_rows_dyn_sym_8tap(src, src_stride, dst, dst_stride, w, h,
                               fo_horiz, x_filter, r0_shift, bits_shift,
                               zero_s16, max_val);
      } else {
        x_sr_rows_dyn_8tap(src, src_stride, dst, dst_stride, w, h,
                            fo_horiz, x_filter, r0_shift, bits_shift,
                            zero_s16, max_val);
      }
    }
  }
  const int x_done = (w / 8) * 8 + ((w % 8) >= 4 ? 4 : 0);
  if (x_done < w) {
    for (int y = 0; y < h; ++y) {
      const int16_t *s = (const int16_t *)src + y * src_stride - fo_horiz;
      uint16_t *d = dst + y * dst_stride;
      for (int x = x_done; x < w; ++x) {
        int32_t res = 0;
        for (int k = 0; k < filter_params_x->taps; ++k) {
          res += x_filter_ptr[k] * s[x + k];
        }
        res = ROUND_POWER_OF_TWO(res, conv_params->round_0);
        d[x] = clip_pixel_highbd(ROUND_POWER_OF_TWO(res, bits), bd);
      }
    }
  }
}

static INLINE uint16x8_t highbd_convolve_y_8wide_4tap(
    const int16x8_t s0, const int16x8_t s1, const int16x8_t s2,
    const int16x8_t s3, const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t round_shift, const int16x8_t zero,
    const int16x8_t max_val) {
  int32x4_t lo = vmlal_lane_s16(vdupq_n_s32(0), vget_low_s16(s0), f_lo, 2);
  lo = vmlal_lane_s16(lo, vget_low_s16(s1), f_lo, 3);
  lo = vmlal_lane_s16(lo, vget_low_s16(s2), f_hi, 0);
  lo = vmlal_lane_s16(lo, vget_low_s16(s3), f_hi, 1);
  int32x4_t hi = vmlal_lane_s16(vdupq_n_s32(0), vget_high_s16(s0), f_lo, 2);
  hi = vmlal_lane_s16(hi, vget_high_s16(s1), f_lo, 3);
  hi = vmlal_lane_s16(hi, vget_high_s16(s2), f_hi, 0);
  hi = vmlal_lane_s16(hi, vget_high_s16(s3), f_hi, 1);
  lo = vrshlq_s32(lo, round_shift);
  hi = vrshlq_s32(hi, round_shift);
  int16x8_t res = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
  res = vmaxq_s16(res, zero);
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}

static INLINE uint16x8_t highbd_convolve_y_8wide_6tap(
    const int16x8_t s0, const int16x8_t s1, const int16x8_t s2,
    const int16x8_t s3, const int16x8_t s4, const int16x8_t s5,
    const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t round_shift, const int16x8_t zero,
    const int16x8_t max_val) {
  int32x4_t lo = vmlal_lane_s16(vdupq_n_s32(0), vget_low_s16(s0), f_lo, 1);
  lo = vmlal_lane_s16(lo, vget_low_s16(s1), f_lo, 2);
  lo = vmlal_lane_s16(lo, vget_low_s16(s2), f_lo, 3);
  lo = vmlal_lane_s16(lo, vget_low_s16(s3), f_hi, 0);
  lo = vmlal_lane_s16(lo, vget_low_s16(s4), f_hi, 1);
  lo = vmlal_lane_s16(lo, vget_low_s16(s5), f_hi, 2);
  int32x4_t hi = vmlal_lane_s16(vdupq_n_s32(0), vget_high_s16(s0), f_lo, 1);
  hi = vmlal_lane_s16(hi, vget_high_s16(s1), f_lo, 2);
  hi = vmlal_lane_s16(hi, vget_high_s16(s2), f_lo, 3);
  hi = vmlal_lane_s16(hi, vget_high_s16(s3), f_hi, 0);
  hi = vmlal_lane_s16(hi, vget_high_s16(s4), f_hi, 1);
  hi = vmlal_lane_s16(hi, vget_high_s16(s5), f_hi, 2);
  lo = vrshlq_s32(lo, round_shift);
  hi = vrshlq_s32(hi, round_shift);
  int16x8_t res = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
  res = vmaxq_s16(res, zero);
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}

static INLINE uint16x4_t highbd_convolve_y_4wide_4tap(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t s2,
    const int16x4_t s3, const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t round_shift, const int16x4_t max_val) {
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(0), s0, f_lo, 2);
  sum = vmlal_lane_s16(sum, s1, f_lo, 3);
  sum = vmlal_lane_s16(sum, s2, f_hi, 0);
  sum = vmlal_lane_s16(sum, s3, f_hi, 1);
  sum = vrshlq_s32(sum, round_shift);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, vdup_n_s16(0));
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}

static INLINE uint16x4_t highbd_convolve_y_4wide_6tap(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t s2,
    const int16x4_t s3, const int16x4_t s4, const int16x4_t s5,
    const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t round_shift, const int16x4_t max_val) {
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(0), s0, f_lo, 1);
  sum = vmlal_lane_s16(sum, s1, f_lo, 2);
  sum = vmlal_lane_s16(sum, s2, f_lo, 3);
  sum = vmlal_lane_s16(sum, s3, f_hi, 0);
  sum = vmlal_lane_s16(sum, s4, f_hi, 1);
  sum = vmlal_lane_s16(sum, s5, f_hi, 2);
  sum = vrshlq_s32(sum, round_shift);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, vdup_n_s16(0));
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}

static INLINE uint16x8_t highbd_convolve_y_8wide_4tap_sym(
    const int16x8_t s0, const int16x8_t s1, const int16x8_t s2,
    const int16x8_t s3, const int16x4_t f_lo, const int32x4_t round_shift,
    const int16x8_t zero, const int16x8_t max_val) {
  const int16x8_t p0 = vaddq_s16(s0, s3);
  const int16x8_t p1 = vaddq_s16(s1, s2);
  int32x4_t lo = vmlal_lane_s16(vdupq_n_s32(0), vget_low_s16(p0), f_lo, 2);
  lo = vmlal_lane_s16(lo, vget_low_s16(p1), f_lo, 3);
  int32x4_t hi = vmlal_lane_s16(vdupq_n_s32(0), vget_high_s16(p0), f_lo, 2);
  hi = vmlal_lane_s16(hi, vget_high_s16(p1), f_lo, 3);
  lo = vrshlq_s32(lo, round_shift);
  hi = vrshlq_s32(hi, round_shift);
  int16x8_t res = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
  res = vmaxq_s16(res, zero);
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}

static INLINE uint16x4_t highbd_convolve_y_4wide_4tap_sym(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t s2,
    const int16x4_t s3, const int16x4_t f_lo, const int32x4_t round_shift,
    const int16x4_t max_val) {
  const int16x4_t p0 = vadd_s16(s0, s3);
  const int16x4_t p1 = vadd_s16(s1, s2);
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(0), p0, f_lo, 2);
  sum = vmlal_lane_s16(sum, p1, f_lo, 3);
  sum = vrshlq_s32(sum, round_shift);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, vdup_n_s16(0));
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}

static INLINE uint16x8_t highbd_convolve_y_8wide_6tap_sym(
    const int16x8_t s0, const int16x8_t s1, const int16x8_t s2,
    const int16x8_t s3, const int16x8_t s4, const int16x8_t s5,
    const int16x4_t f_lo, const int32x4_t round_shift, const int16x8_t zero,
    const int16x8_t max_val) {
  const int16x8_t p0 = vaddq_s16(s0, s5);
  const int16x8_t p1 = vaddq_s16(s1, s4);
  const int16x8_t p2 = vaddq_s16(s2, s3);
  int32x4_t lo = vmlal_lane_s16(vdupq_n_s32(0), vget_low_s16(p0), f_lo, 1);
  lo = vmlal_lane_s16(lo, vget_low_s16(p1), f_lo, 2);
  lo = vmlal_lane_s16(lo, vget_low_s16(p2), f_lo, 3);
  int32x4_t hi = vmlal_lane_s16(vdupq_n_s32(0), vget_high_s16(p0), f_lo, 1);
  hi = vmlal_lane_s16(hi, vget_high_s16(p1), f_lo, 2);
  hi = vmlal_lane_s16(hi, vget_high_s16(p2), f_lo, 3);
  lo = vrshlq_s32(lo, round_shift);
  hi = vrshlq_s32(hi, round_shift);
  int16x8_t res = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
  res = vmaxq_s16(res, zero);
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}

static INLINE uint16x4_t highbd_convolve_y_4wide_6tap_sym(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t s2,
    const int16x4_t s3, const int16x4_t s4, const int16x4_t s5,
    const int16x4_t f_lo, const int32x4_t round_shift,
    const int16x4_t max_val) {
  const int16x4_t p0 = vadd_s16(s0, s5);
  const int16x4_t p1 = vadd_s16(s1, s4);
  const int16x4_t p2 = vadd_s16(s2, s3);
  int32x4_t sum = vmlal_lane_s16(vdupq_n_s32(0), p0, f_lo, 1);
  sum = vmlal_lane_s16(sum, p1, f_lo, 2);
  sum = vmlal_lane_s16(sum, p2, f_lo, 3);
  sum = vrshlq_s32(sum, round_shift);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, vdup_n_s16(0));
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}

static INLINE uint16x8_t highbd_convolve_y_8wide_2tap_dyadic(
    const int16x8_t s0, const int16x8_t s1, const int16x8_t zero,
    const int16x8_t max_val) {
  int16x8_t res = vrshrq_n_s16(vaddq_s16(s0, s1), 1);
  res = vmaxq_s16(res, zero);
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}

static INLINE uint16x4_t highbd_convolve_y_4wide_2tap_dyadic(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t max_val) {
  int16x4_t res = vrshr_n_s16(vadd_s16(s0, s1), 1);
  res = vmax_s16(res, vdup_n_s16(0));
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}

void av2_highbd_convolve_y_sr_neon(const uint16_t *src, int src_stride,
                                   uint16_t *dst, int dst_stride, int w, int h,
                                   const InterpFilterParams *filter_params_y,
                                   const int subpel_y_qn, int bd) {
  if (filter_params_y->taps > SUBPEL_TAPS) {
    av2_highbd_convolve_y_sr_c(src, src_stride, dst, dst_stride, w, h,
                               filter_params_y, subpel_y_qn, bd);
    return;
  }
  const int fo_vert = filter_params_y->taps / 2 - 1;
  const int16_t *y_filter_ptr = av2_get_interp_filter_subpel_kernel(
      filter_params_y, subpel_y_qn & SUBPEL_MASK);

  if (w < 4 || h < 4 || (h % 4) != 0) {
    for (int y = 0; y < h; ++y) {
      uint16_t *d = dst + y * dst_stride;
      for (int x = 0; x < w; ++x) {
        int32_t res = 0;
        for (int k = 0; k < filter_params_y->taps; ++k) {
          res += y_filter_ptr[k] *
                 ((const int16_t *)src)[(y - fo_vert + k) * src_stride + x];
        }
        d[x] = clip_pixel_highbd(ROUND_POWER_OF_TWO(res, FILTER_BITS), bd);
      }
    }
    return;
  }
  assert(h % 4 == 0);

  int first_tap = 0;
  while (first_tap < 8 && y_filter_ptr[first_tap] == 0) ++first_tap;
  int last_tap = 7;
  while (last_tap >= 0 && y_filter_ptr[last_tap] == 0) --last_tap;

  const int16x8_t filter = vld1q_s16(y_filter_ptr);
  const int16x4_t f_lo = vget_low_s16(filter);
  const int16x4_t f_hi = vget_high_s16(filter);
  const int32x4_t round_shift = vdupq_n_s32(-FILTER_BITS);
  const int16x8_t zero_q = vdupq_n_s16(0);
  const int16x8_t max_val_q = vdupq_n_s16((1 << bd) - 1);
  const int16x4_t max_val_d = vdup_n_s16((1 << bd) - 1);

  int tap_class = 8;
  int first_row = 0;
  if (first_tap >= 2 && last_tap <= 5) {
    tap_class = 4;
    first_row = 2;
  } else if (first_tap >= 1 && last_tap <= 6) {
    tap_class = 6;
    first_row = 1;
  }

  const int16_t *src_col =
      (const int16_t *)src + (first_row - fo_vert) * src_stride;
  int col = 0;

  // A short filter with two nonzero power-of-two taps that sum to the
  // normalization (64/64 here) reduces to an exact rounding average.
  const bool y_dyadic_2tap =
      tap_class == 4 && y_filter_ptr[2] == 0 && y_filter_ptr[5] == 0 &&
      y_filter_ptr[3] == 64 && y_filter_ptr[4] == 64;
  if (y_dyadic_2tap) {
    for (; col + 8 <= w; col += 8) {
      const int16_t *s = src_col + col + src_stride;
      uint16_t *d = dst + col;
      int16x8_t s0 = vld1q_s16(s);
      s += src_stride;
      int height = h;
      do {
        int16x8_t s1 = vld1q_s16(s);
        s += src_stride;
        int16x8_t s2 = vld1q_s16(s);
        s += src_stride;
        int16x8_t s3 = vld1q_s16(s);
        s += src_stride;
        int16x8_t s4 = vld1q_s16(s);
        s += src_stride;
        vst1q_u16(d, highbd_convolve_y_8wide_2tap_dyadic(s0, s1, zero_q,
                                                         max_val_q));
        d += dst_stride;
        vst1q_u16(d, highbd_convolve_y_8wide_2tap_dyadic(s1, s2, zero_q,
                                                         max_val_q));
        d += dst_stride;
        vst1q_u16(d, highbd_convolve_y_8wide_2tap_dyadic(s2, s3, zero_q,
                                                         max_val_q));
        d += dst_stride;
        vst1q_u16(d, highbd_convolve_y_8wide_2tap_dyadic(s3, s4, zero_q,
                                                         max_val_q));
        d += dst_stride;
        s0 = s4;
        height -= 4;
      } while (height > 0);
    }
    for (; col + 4 <= w; col += 4) {
      const int16_t *s = src_col + col + src_stride;
      uint16_t *d = dst + col;
      int16x4_t s0 = vld1_s16(s);
      s += src_stride;
      int height = h;
      do {
        int16x4_t s1 = vld1_s16(s);
        s += src_stride;
        int16x4_t s2 = vld1_s16(s);
        s += src_stride;
        int16x4_t s3 = vld1_s16(s);
        s += src_stride;
        int16x4_t s4 = vld1_s16(s);
        s += src_stride;
        vst1_u16(d, highbd_convolve_y_4wide_2tap_dyadic(s0, s1, max_val_d));
        d += dst_stride;
        vst1_u16(d, highbd_convolve_y_4wide_2tap_dyadic(s1, s2, max_val_d));
        d += dst_stride;
        vst1_u16(d, highbd_convolve_y_4wide_2tap_dyadic(s2, s3, max_val_d));
        d += dst_stride;
        vst1_u16(d, highbd_convolve_y_4wide_2tap_dyadic(s3, s4, max_val_d));
        d += dst_stride;
        s0 = s4;
        height -= 4;
      } while (height > 0);
    }
  } else if (tap_class == 4) {
    if (y_filter_ptr[2] == y_filter_ptr[5] &&
        y_filter_ptr[3] == y_filter_ptr[4]) {
      for (; col + 8 <= w; col += 8) {
        const int16_t *s = src_col + col;
        uint16_t *d = dst + col;
        int16x8_t s0 = vld1q_s16(s + 0 * src_stride);
        int16x8_t s1 = vld1q_s16(s + 1 * src_stride);
        int16x8_t s2 = vld1q_s16(s + 2 * src_stride);
        s += 3 * src_stride;
        int height = h;
        do {
          int16x8_t s3 = vld1q_s16(s + 0 * src_stride);
          int16x8_t s4 = vld1q_s16(s + 1 * src_stride);
          int16x8_t s5 = vld1q_s16(s + 2 * src_stride);
          int16x8_t s6 = vld1q_s16(s + 3 * src_stride);
          s += 4 * src_stride;
          vst1q_u16(d, highbd_convolve_y_8wide_4tap_sym(
                            s0, s1, s2, s3, f_lo, round_shift, zero_q,
                            max_val_q));
          d += dst_stride;
          vst1q_u16(d, highbd_convolve_y_8wide_4tap_sym(
                            s1, s2, s3, s4, f_lo, round_shift, zero_q,
                            max_val_q));
          d += dst_stride;
          vst1q_u16(d, highbd_convolve_y_8wide_4tap_sym(
                            s2, s3, s4, s5, f_lo, round_shift, zero_q,
                            max_val_q));
          d += dst_stride;
          vst1q_u16(d, highbd_convolve_y_8wide_4tap_sym(
                            s3, s4, s5, s6, f_lo, round_shift, zero_q,
                            max_val_q));
          d += dst_stride;
          s0 = s4;
          s1 = s5;
          s2 = s6;
          height -= 4;
        } while (height > 0);
      }
      for (; col + 4 <= w; col += 4) {
        const int16_t *s = src_col + col;
        uint16_t *d = dst + col;
        int16x4_t s0 = vld1_s16(s + 0 * src_stride);
        int16x4_t s1 = vld1_s16(s + 1 * src_stride);
        int16x4_t s2 = vld1_s16(s + 2 * src_stride);
        s += 3 * src_stride;
        int height = h;
        do {
          int16x4_t s3 = vld1_s16(s + 0 * src_stride);
          int16x4_t s4 = vld1_s16(s + 1 * src_stride);
          int16x4_t s5 = vld1_s16(s + 2 * src_stride);
          int16x4_t s6 = vld1_s16(s + 3 * src_stride);
          s += 4 * src_stride;
          vst1_u16(d, highbd_convolve_y_4wide_4tap_sym(
                           s0, s1, s2, s3, f_lo, round_shift, max_val_d));
          d += dst_stride;
          vst1_u16(d, highbd_convolve_y_4wide_4tap_sym(
                           s1, s2, s3, s4, f_lo, round_shift, max_val_d));
          d += dst_stride;
          vst1_u16(d, highbd_convolve_y_4wide_4tap_sym(
                           s2, s3, s4, s5, f_lo, round_shift, max_val_d));
          d += dst_stride;
          vst1_u16(d, highbd_convolve_y_4wide_4tap_sym(
                           s3, s4, s5, s6, f_lo, round_shift, max_val_d));
          d += dst_stride;
          s0 = s4;
          s1 = s5;
          s2 = s6;
          height -= 4;
        } while (height > 0);
      }
    } else {
    for (; col + 8 <= w; col += 8) {
      const int16_t *s = src_col + col;
      uint16_t *d = dst + col;
      int16x8_t s0 = vld1q_s16(s + 0 * src_stride);
      int16x8_t s1 = vld1q_s16(s + 1 * src_stride);
      int16x8_t s2 = vld1q_s16(s + 2 * src_stride);
      s += 3 * src_stride;
      int height = h;
      do {
        int16x8_t s3 = vld1q_s16(s + 0 * src_stride);
        int16x8_t s4 = vld1q_s16(s + 1 * src_stride);
        int16x8_t s5 = vld1q_s16(s + 2 * src_stride);
        int16x8_t s6 = vld1q_s16(s + 3 * src_stride);
        s += 4 * src_stride;
        vst1q_u16(d, highbd_convolve_y_8wide_4tap(
                          s0, s1, s2, s3, f_lo, f_hi, round_shift, zero_q,
                          max_val_q));
        d += dst_stride;
        vst1q_u16(d, highbd_convolve_y_8wide_4tap(
                          s1, s2, s3, s4, f_lo, f_hi, round_shift, zero_q,
                          max_val_q));
        d += dst_stride;
        vst1q_u16(d, highbd_convolve_y_8wide_4tap(
                          s2, s3, s4, s5, f_lo, f_hi, round_shift, zero_q,
                          max_val_q));
        d += dst_stride;
        vst1q_u16(d, highbd_convolve_y_8wide_4tap(
                          s3, s4, s5, s6, f_lo, f_hi, round_shift, zero_q,
                          max_val_q));
        d += dst_stride;
        s0 = s4;
        s1 = s5;
        s2 = s6;
        height -= 4;
      } while (height > 0);
    }
    for (; col + 4 <= w; col += 4) {
      const int16_t *s = src_col + col;
      uint16_t *d = dst + col;
      int16x4_t s0 = vld1_s16(s + 0 * src_stride);
      int16x4_t s1 = vld1_s16(s + 1 * src_stride);
      int16x4_t s2 = vld1_s16(s + 2 * src_stride);
      s += 3 * src_stride;
      int height = h;
      do {
        int16x4_t s3 = vld1_s16(s + 0 * src_stride);
        int16x4_t s4 = vld1_s16(s + 1 * src_stride);
        int16x4_t s5 = vld1_s16(s + 2 * src_stride);
        int16x4_t s6 = vld1_s16(s + 3 * src_stride);
        s += 4 * src_stride;
        vst1_u16(d, highbd_convolve_y_4wide_4tap(
                         s0, s1, s2, s3, f_lo, f_hi, round_shift, max_val_d));
        d += dst_stride;
        vst1_u16(d, highbd_convolve_y_4wide_4tap(
                         s1, s2, s3, s4, f_lo, f_hi, round_shift, max_val_d));
        d += dst_stride;
        vst1_u16(d, highbd_convolve_y_4wide_4tap(
                         s2, s3, s4, s5, f_lo, f_hi, round_shift, max_val_d));
        d += dst_stride;
        vst1_u16(d, highbd_convolve_y_4wide_4tap(
                         s3, s4, s5, s6, f_lo, f_hi, round_shift, max_val_d));
        d += dst_stride;
        s0 = s4;
        s1 = s5;
        s2 = s6;
        height -= 4;
      } while (height > 0);
    }
    }
  } else if (tap_class == 6) {
    if (y_filter_ptr[1] == y_filter_ptr[6] &&
        y_filter_ptr[2] == y_filter_ptr[5] &&
        y_filter_ptr[3] == y_filter_ptr[4]) {
      for (; col + 8 <= w; col += 8) {
        const int16_t *s = src_col + col;
        uint16_t *d = dst + col;
        int16x8_t s0 = vld1q_s16(s + 0 * src_stride);
        int16x8_t s1 = vld1q_s16(s + 1 * src_stride);
        int16x8_t s2 = vld1q_s16(s + 2 * src_stride);
        int16x8_t s3 = vld1q_s16(s + 3 * src_stride);
        int16x8_t s4 = vld1q_s16(s + 4 * src_stride);
        s += 5 * src_stride;
        int height = h;
        do {
          int16x8_t s5 = vld1q_s16(s + 0 * src_stride);
          int16x8_t s6 = vld1q_s16(s + 1 * src_stride);
          int16x8_t s7 = vld1q_s16(s + 2 * src_stride);
          int16x8_t s8 = vld1q_s16(s + 3 * src_stride);
          s += 4 * src_stride;
          vst1q_u16(d, highbd_convolve_y_8wide_6tap_sym(
                            s0, s1, s2, s3, s4, s5, f_lo, round_shift,
                            zero_q, max_val_q));
          d += dst_stride;
          vst1q_u16(d, highbd_convolve_y_8wide_6tap_sym(
                            s1, s2, s3, s4, s5, s6, f_lo, round_shift,
                            zero_q, max_val_q));
          d += dst_stride;
          vst1q_u16(d, highbd_convolve_y_8wide_6tap_sym(
                            s2, s3, s4, s5, s6, s7, f_lo, round_shift,
                            zero_q, max_val_q));
          d += dst_stride;
          vst1q_u16(d, highbd_convolve_y_8wide_6tap_sym(
                            s3, s4, s5, s6, s7, s8, f_lo, round_shift,
                            zero_q, max_val_q));
          d += dst_stride;
          s0 = s4;
          s1 = s5;
          s2 = s6;
          s3 = s7;
          s4 = s8;
          height -= 4;
        } while (height > 0);
      }
      for (; col + 4 <= w; col += 4) {
        const int16_t *s = src_col + col;
        uint16_t *d = dst + col;
        int16x4_t s0 = vld1_s16(s + 0 * src_stride);
        int16x4_t s1 = vld1_s16(s + 1 * src_stride);
        int16x4_t s2 = vld1_s16(s + 2 * src_stride);
        int16x4_t s3 = vld1_s16(s + 3 * src_stride);
        int16x4_t s4 = vld1_s16(s + 4 * src_stride);
        s += 5 * src_stride;
        int height = h;
        do {
          int16x4_t s5 = vld1_s16(s + 0 * src_stride);
          int16x4_t s6 = vld1_s16(s + 1 * src_stride);
          int16x4_t s7 = vld1_s16(s + 2 * src_stride);
          int16x4_t s8 = vld1_s16(s + 3 * src_stride);
          s += 4 * src_stride;
          vst1_u16(d, highbd_convolve_y_4wide_6tap_sym(
                           s0, s1, s2, s3, s4, s5, f_lo, round_shift,
                           max_val_d));
          d += dst_stride;
          vst1_u16(d, highbd_convolve_y_4wide_6tap_sym(
                           s1, s2, s3, s4, s5, s6, f_lo, round_shift,
                           max_val_d));
          d += dst_stride;
          vst1_u16(d, highbd_convolve_y_4wide_6tap_sym(
                           s2, s3, s4, s5, s6, s7, f_lo, round_shift,
                           max_val_d));
          d += dst_stride;
          vst1_u16(d, highbd_convolve_y_4wide_6tap_sym(
                           s3, s4, s5, s6, s7, s8, f_lo, round_shift,
                           max_val_d));
          d += dst_stride;
          s0 = s4;
          s1 = s5;
          s2 = s6;
          s3 = s7;
          s4 = s8;
          height -= 4;
        } while (height > 0);
      }
    } else {
    for (; col + 8 <= w; col += 8) {
      const int16_t *s = src_col + col;
      uint16_t *d = dst + col;
      int16x8_t s0 = vld1q_s16(s + 0 * src_stride);
      int16x8_t s1 = vld1q_s16(s + 1 * src_stride);
      int16x8_t s2 = vld1q_s16(s + 2 * src_stride);
      int16x8_t s3 = vld1q_s16(s + 3 * src_stride);
      int16x8_t s4 = vld1q_s16(s + 4 * src_stride);
      s += 5 * src_stride;
      int height = h;
      do {
        int16x8_t s5 = vld1q_s16(s + 0 * src_stride);
        int16x8_t s6 = vld1q_s16(s + 1 * src_stride);
        int16x8_t s7 = vld1q_s16(s + 2 * src_stride);
        int16x8_t s8 = vld1q_s16(s + 3 * src_stride);
        s += 4 * src_stride;
        vst1q_u16(d, highbd_convolve_y_8wide_6tap(
                          s0, s1, s2, s3, s4, s5, f_lo, f_hi, round_shift,
                          zero_q, max_val_q));
        d += dst_stride;
        vst1q_u16(d, highbd_convolve_y_8wide_6tap(
                          s1, s2, s3, s4, s5, s6, f_lo, f_hi, round_shift,
                          zero_q, max_val_q));
        d += dst_stride;
        vst1q_u16(d, highbd_convolve_y_8wide_6tap(
                          s2, s3, s4, s5, s6, s7, f_lo, f_hi, round_shift,
                          zero_q, max_val_q));
        d += dst_stride;
        vst1q_u16(d, highbd_convolve_y_8wide_6tap(
                          s3, s4, s5, s6, s7, s8, f_lo, f_hi, round_shift,
                          zero_q, max_val_q));
        d += dst_stride;
        s0 = s4;
        s1 = s5;
        s2 = s6;
        s3 = s7;
        s4 = s8;
        height -= 4;
      } while (height > 0);
    }
    for (; col + 4 <= w; col += 4) {
      const int16_t *s = src_col + col;
      uint16_t *d = dst + col;
      int16x4_t s0 = vld1_s16(s + 0 * src_stride);
      int16x4_t s1 = vld1_s16(s + 1 * src_stride);
      int16x4_t s2 = vld1_s16(s + 2 * src_stride);
      int16x4_t s3 = vld1_s16(s + 3 * src_stride);
      int16x4_t s4 = vld1_s16(s + 4 * src_stride);
      s += 5 * src_stride;
      int height = h;
      do {
        int16x4_t s5 = vld1_s16(s + 0 * src_stride);
        int16x4_t s6 = vld1_s16(s + 1 * src_stride);
        int16x4_t s7 = vld1_s16(s + 2 * src_stride);
        int16x4_t s8 = vld1_s16(s + 3 * src_stride);
        s += 4 * src_stride;
        vst1_u16(d, highbd_convolve_y_4wide_6tap(
                         s0, s1, s2, s3, s4, s5, f_lo, f_hi, round_shift,
                         max_val_d));
        d += dst_stride;
        vst1_u16(d, highbd_convolve_y_4wide_6tap(
                         s1, s2, s3, s4, s5, s6, f_lo, f_hi, round_shift,
                         max_val_d));
        d += dst_stride;
        vst1_u16(d, highbd_convolve_y_4wide_6tap(
                         s2, s3, s4, s5, s6, s7, f_lo, f_hi, round_shift,
                         max_val_d));
        d += dst_stride;
        vst1_u16(d, highbd_convolve_y_4wide_6tap(
                         s3, s4, s5, s6, s7, s8, f_lo, f_hi, round_shift,
                         max_val_d));
        d += dst_stride;
        s0 = s4;
        s1 = s5;
        s2 = s6;
        s3 = s7;
        s4 = s8;
        height -= 4;
      } while (height > 0);
    }
    }
  } else {
  for (; col + 8 <= w; col += 8) {
    const int16_t *s = src_col + col;
    uint16_t *d = dst + col;

    int16x8_t s0 = vld1q_s16(s + 0 * src_stride);
    int16x8_t s1 = vld1q_s16(s + 1 * src_stride);
    int16x8_t s2 = vld1q_s16(s + 2 * src_stride);
    int16x8_t s3 = vld1q_s16(s + 3 * src_stride);
    int16x8_t s4 = vld1q_s16(s + 4 * src_stride);
    int16x8_t s5 = vld1q_s16(s + 5 * src_stride);
    int16x8_t s6 = vld1q_s16(s + 6 * src_stride);
    s += 7 * src_stride;

    int height = h;
    do {
      int16x8_t s7 = vld1q_s16(s + 0 * src_stride);
      int16x8_t s8 = vld1q_s16(s + 1 * src_stride);
      int16x8_t s9 = vld1q_s16(s + 2 * src_stride);
      int16x8_t s10 = vld1q_s16(s + 3 * src_stride);
      s += 4 * src_stride;

      int32x4_t lo, hi;
      int16x8_t res;

      lo = vmlal_lane_s16(vdupq_n_s32(0), vget_low_s16(s0), f_lo, 0);
      lo = vmlal_lane_s16(lo, vget_low_s16(s1), f_lo, 1);
      lo = vmlal_lane_s16(lo, vget_low_s16(s2), f_lo, 2);
      lo = vmlal_lane_s16(lo, vget_low_s16(s3), f_lo, 3);
      lo = vmlal_lane_s16(lo, vget_low_s16(s4), f_hi, 0);
      lo = vmlal_lane_s16(lo, vget_low_s16(s5), f_hi, 1);
      lo = vmlal_lane_s16(lo, vget_low_s16(s6), f_hi, 2);
      lo = vmlal_lane_s16(lo, vget_low_s16(s7), f_hi, 3);
      hi = vmlal_lane_s16(vdupq_n_s32(0), vget_high_s16(s0), f_lo, 0);
      hi = vmlal_lane_s16(hi, vget_high_s16(s1), f_lo, 1);
      hi = vmlal_lane_s16(hi, vget_high_s16(s2), f_lo, 2);
      hi = vmlal_lane_s16(hi, vget_high_s16(s3), f_lo, 3);
      hi = vmlal_lane_s16(hi, vget_high_s16(s4), f_hi, 0);
      hi = vmlal_lane_s16(hi, vget_high_s16(s5), f_hi, 1);
      hi = vmlal_lane_s16(hi, vget_high_s16(s6), f_hi, 2);
      hi = vmlal_lane_s16(hi, vget_high_s16(s7), f_hi, 3);
      lo = vrshlq_s32(lo, round_shift);
      hi = vrshlq_s32(hi, round_shift);
      res = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
      res = vmaxq_s16(res, vdupq_n_s16(0));
      res = vminq_s16(res, max_val_q);
      vst1q_u16(d, vreinterpretq_u16_s16(res));
      d += dst_stride;

      lo = vmlal_lane_s16(vdupq_n_s32(0), vget_low_s16(s1), f_lo, 0);
      lo = vmlal_lane_s16(lo, vget_low_s16(s2), f_lo, 1);
      lo = vmlal_lane_s16(lo, vget_low_s16(s3), f_lo, 2);
      lo = vmlal_lane_s16(lo, vget_low_s16(s4), f_lo, 3);
      lo = vmlal_lane_s16(lo, vget_low_s16(s5), f_hi, 0);
      lo = vmlal_lane_s16(lo, vget_low_s16(s6), f_hi, 1);
      lo = vmlal_lane_s16(lo, vget_low_s16(s7), f_hi, 2);
      lo = vmlal_lane_s16(lo, vget_low_s16(s8), f_hi, 3);
      hi = vmlal_lane_s16(vdupq_n_s32(0), vget_high_s16(s1), f_lo, 0);
      hi = vmlal_lane_s16(hi, vget_high_s16(s2), f_lo, 1);
      hi = vmlal_lane_s16(hi, vget_high_s16(s3), f_lo, 2);
      hi = vmlal_lane_s16(hi, vget_high_s16(s4), f_lo, 3);
      hi = vmlal_lane_s16(hi, vget_high_s16(s5), f_hi, 0);
      hi = vmlal_lane_s16(hi, vget_high_s16(s6), f_hi, 1);
      hi = vmlal_lane_s16(hi, vget_high_s16(s7), f_hi, 2);
      hi = vmlal_lane_s16(hi, vget_high_s16(s8), f_hi, 3);
      lo = vrshlq_s32(lo, round_shift);
      hi = vrshlq_s32(hi, round_shift);
      res = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
      res = vmaxq_s16(res, vdupq_n_s16(0));
      res = vminq_s16(res, max_val_q);
      vst1q_u16(d, vreinterpretq_u16_s16(res));
      d += dst_stride;

      lo = vmlal_lane_s16(vdupq_n_s32(0), vget_low_s16(s2), f_lo, 0);
      lo = vmlal_lane_s16(lo, vget_low_s16(s3), f_lo, 1);
      lo = vmlal_lane_s16(lo, vget_low_s16(s4), f_lo, 2);
      lo = vmlal_lane_s16(lo, vget_low_s16(s5), f_lo, 3);
      lo = vmlal_lane_s16(lo, vget_low_s16(s6), f_hi, 0);
      lo = vmlal_lane_s16(lo, vget_low_s16(s7), f_hi, 1);
      lo = vmlal_lane_s16(lo, vget_low_s16(s8), f_hi, 2);
      lo = vmlal_lane_s16(lo, vget_low_s16(s9), f_hi, 3);
      hi = vmlal_lane_s16(vdupq_n_s32(0), vget_high_s16(s2), f_lo, 0);
      hi = vmlal_lane_s16(hi, vget_high_s16(s3), f_lo, 1);
      hi = vmlal_lane_s16(hi, vget_high_s16(s4), f_lo, 2);
      hi = vmlal_lane_s16(hi, vget_high_s16(s5), f_lo, 3);
      hi = vmlal_lane_s16(hi, vget_high_s16(s6), f_hi, 0);
      hi = vmlal_lane_s16(hi, vget_high_s16(s7), f_hi, 1);
      hi = vmlal_lane_s16(hi, vget_high_s16(s8), f_hi, 2);
      hi = vmlal_lane_s16(hi, vget_high_s16(s9), f_hi, 3);
      lo = vrshlq_s32(lo, round_shift);
      hi = vrshlq_s32(hi, round_shift);
      res = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
      res = vmaxq_s16(res, vdupq_n_s16(0));
      res = vminq_s16(res, max_val_q);
      vst1q_u16(d, vreinterpretq_u16_s16(res));
      d += dst_stride;

      lo = vmlal_lane_s16(vdupq_n_s32(0), vget_low_s16(s3), f_lo, 0);
      lo = vmlal_lane_s16(lo, vget_low_s16(s4), f_lo, 1);
      lo = vmlal_lane_s16(lo, vget_low_s16(s5), f_lo, 2);
      lo = vmlal_lane_s16(lo, vget_low_s16(s6), f_lo, 3);
      lo = vmlal_lane_s16(lo, vget_low_s16(s7), f_hi, 0);
      lo = vmlal_lane_s16(lo, vget_low_s16(s8), f_hi, 1);
      lo = vmlal_lane_s16(lo, vget_low_s16(s9), f_hi, 2);
      lo = vmlal_lane_s16(lo, vget_low_s16(s10), f_hi, 3);
      hi = vmlal_lane_s16(vdupq_n_s32(0), vget_high_s16(s3), f_lo, 0);
      hi = vmlal_lane_s16(hi, vget_high_s16(s4), f_lo, 1);
      hi = vmlal_lane_s16(hi, vget_high_s16(s5), f_lo, 2);
      hi = vmlal_lane_s16(hi, vget_high_s16(s6), f_lo, 3);
      hi = vmlal_lane_s16(hi, vget_high_s16(s7), f_hi, 0);
      hi = vmlal_lane_s16(hi, vget_high_s16(s8), f_hi, 1);
      hi = vmlal_lane_s16(hi, vget_high_s16(s9), f_hi, 2);
      hi = vmlal_lane_s16(hi, vget_high_s16(s10), f_hi, 3);
      lo = vrshlq_s32(lo, round_shift);
      hi = vrshlq_s32(hi, round_shift);
      res = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
      res = vmaxq_s16(res, vdupq_n_s16(0));
      res = vminq_s16(res, max_val_q);
      vst1q_u16(d, vreinterpretq_u16_s16(res));
      d += dst_stride;

      s0 = s4;
      s1 = s5;
      s2 = s6;
      s3 = s7;
      s4 = s8;
      s5 = s9;
      s6 = s10;
      height -= 4;
    } while (height > 0);
  }

  for (; col + 4 <= w; col += 4) {
    const int16_t *s = src_col + col;
    uint16_t *d = dst + col;

    int16x4_t s0 = vld1_s16(s + 0 * src_stride);
    int16x4_t s1 = vld1_s16(s + 1 * src_stride);
    int16x4_t s2 = vld1_s16(s + 2 * src_stride);
    int16x4_t s3 = vld1_s16(s + 3 * src_stride);
    int16x4_t s4 = vld1_s16(s + 4 * src_stride);
    int16x4_t s5 = vld1_s16(s + 5 * src_stride);
    int16x4_t s6 = vld1_s16(s + 6 * src_stride);
    s += 7 * src_stride;

    int height = h;
    do {
      int16x4_t s7 = vld1_s16(s + 0 * src_stride);
      int16x4_t s8 = vld1_s16(s + 1 * src_stride);
      int16x4_t s9 = vld1_s16(s + 2 * src_stride);
      int16x4_t s10 = vld1_s16(s + 3 * src_stride);
      s += 4 * src_stride;

      int32x4_t sum;
      int16x4_t res;

      sum = vmlal_lane_s16(vdupq_n_s32(0), s0, f_lo, 0);
      sum = vmlal_lane_s16(sum, s1, f_lo, 1);
      sum = vmlal_lane_s16(sum, s2, f_lo, 2);
      sum = vmlal_lane_s16(sum, s3, f_lo, 3);
      sum = vmlal_lane_s16(sum, s4, f_hi, 0);
      sum = vmlal_lane_s16(sum, s5, f_hi, 1);
      sum = vmlal_lane_s16(sum, s6, f_hi, 2);
      sum = vmlal_lane_s16(sum, s7, f_hi, 3);
      sum = vrshlq_s32(sum, round_shift);
      res = vqmovn_s32(sum);
      res = vmax_s16(res, vdup_n_s16(0));
      res = vmin_s16(res, max_val_d);
      vst1_u16(d, vreinterpret_u16_s16(res));
      d += dst_stride;

      sum = vmlal_lane_s16(vdupq_n_s32(0), s1, f_lo, 0);
      sum = vmlal_lane_s16(sum, s2, f_lo, 1);
      sum = vmlal_lane_s16(sum, s3, f_lo, 2);
      sum = vmlal_lane_s16(sum, s4, f_lo, 3);
      sum = vmlal_lane_s16(sum, s5, f_hi, 0);
      sum = vmlal_lane_s16(sum, s6, f_hi, 1);
      sum = vmlal_lane_s16(sum, s7, f_hi, 2);
      sum = vmlal_lane_s16(sum, s8, f_hi, 3);
      sum = vrshlq_s32(sum, round_shift);
      res = vqmovn_s32(sum);
      res = vmax_s16(res, vdup_n_s16(0));
      res = vmin_s16(res, max_val_d);
      vst1_u16(d, vreinterpret_u16_s16(res));
      d += dst_stride;

      sum = vmlal_lane_s16(vdupq_n_s32(0), s2, f_lo, 0);
      sum = vmlal_lane_s16(sum, s3, f_lo, 1);
      sum = vmlal_lane_s16(sum, s4, f_lo, 2);
      sum = vmlal_lane_s16(sum, s5, f_lo, 3);
      sum = vmlal_lane_s16(sum, s6, f_hi, 0);
      sum = vmlal_lane_s16(sum, s7, f_hi, 1);
      sum = vmlal_lane_s16(sum, s8, f_hi, 2);
      sum = vmlal_lane_s16(sum, s9, f_hi, 3);
      sum = vrshlq_s32(sum, round_shift);
      res = vqmovn_s32(sum);
      res = vmax_s16(res, vdup_n_s16(0));
      res = vmin_s16(res, max_val_d);
      vst1_u16(d, vreinterpret_u16_s16(res));
      d += dst_stride;

      sum = vmlal_lane_s16(vdupq_n_s32(0), s3, f_lo, 0);
      sum = vmlal_lane_s16(sum, s4, f_lo, 1);
      sum = vmlal_lane_s16(sum, s5, f_lo, 2);
      sum = vmlal_lane_s16(sum, s6, f_lo, 3);
      sum = vmlal_lane_s16(sum, s7, f_hi, 0);
      sum = vmlal_lane_s16(sum, s8, f_hi, 1);
      sum = vmlal_lane_s16(sum, s9, f_hi, 2);
      sum = vmlal_lane_s16(sum, s10, f_hi, 3);
      sum = vrshlq_s32(sum, round_shift);
      res = vqmovn_s32(sum);
      res = vmax_s16(res, vdup_n_s16(0));
      res = vmin_s16(res, max_val_d);
      vst1_u16(d, vreinterpret_u16_s16(res));
      d += dst_stride;

      s0 = s4;
      s1 = s5;
      s2 = s6;
      s3 = s7;
      s4 = s8;
      s5 = s9;
      s6 = s10;
      height -= 4;
    } while (height > 0);
  }

  }

  for (int y = 0; y < h; ++y) {
    uint16_t *d = dst + y * dst_stride;
    for (int x = col; x < w; ++x) {
      int32_t res = 0;
      for (int k = 0; k < filter_params_y->taps; ++k) {
        res += y_filter_ptr[k] *
               ((const int16_t *)src)[(y - fo_vert + k) * src_stride + x];
      }
      d[x] = clip_pixel_highbd(ROUND_POWER_OF_TWO(res, FILTER_BITS), bd);
    }
  }
}

static inline int16x8_t highbd_convolve8_8_2d_h(
    const int16x8_t s0, const int16x8_t s1, const int16x8_t s2,
    const int16x8_t s3, const int16x8_t s4, const int16x8_t s5,
    const int16x8_t s6, const int16x8_t s7, const int16x8_t x_filter,
    const int32x4_t offset, const int32x4_t round_shift) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);

  int32x4_t sum0 = vmlal_lane_s16(offset, vget_low_s16(s0), f_lo, 0);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s1), f_lo, 1);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s2), f_lo, 2);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s3), f_lo, 3);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s4), f_hi, 0);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s5), f_hi, 1);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s6), f_hi, 2);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s7), f_hi, 3);

  int32x4_t sum1 = vmlal_lane_s16(offset, vget_high_s16(s0), f_lo, 0);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s1), f_lo, 1);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s2), f_lo, 2);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s3), f_lo, 3);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s4), f_hi, 0);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s5), f_hi, 1);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s6), f_hi, 2);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s7), f_hi, 3);

  sum0 = vrshlq_s32(sum0, round_shift);
  sum1 = vrshlq_s32(sum1, round_shift);
  return vcombine_s16(vmovn_s32(sum0), vmovn_s32(sum1));
}

static inline int16x4_t highbd_convolve8_4_2d_h(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t s2,
    const int16x4_t s3, const int16x4_t s4, const int16x4_t s5,
    const int16x4_t s6, const int16x4_t s7, const int16x4_t x_filter_lo,
    const int16x4_t x_filter_hi, const int32x4_t offset,
    const int32x4_t round_shift) {
  int32x4_t sum = vmlal_lane_s16(offset, s0, x_filter_lo, 0);
  sum = vmlal_lane_s16(sum, s1, x_filter_lo, 1);
  sum = vmlal_lane_s16(sum, s2, x_filter_lo, 2);
  sum = vmlal_lane_s16(sum, s3, x_filter_lo, 3);
  sum = vmlal_lane_s16(sum, s4, x_filter_hi, 0);
  sum = vmlal_lane_s16(sum, s5, x_filter_hi, 1);
  sum = vmlal_lane_s16(sum, s6, x_filter_hi, 2);
  sum = vmlal_lane_s16(sum, s7, x_filter_hi, 3);
  sum = vrshlq_s32(sum, round_shift);
  return vmovn_s32(sum);
}

static inline int16x8_t highbd_convolve8_8_2d_h_2tap(
    const int16_t *s, const int16x8_t x_filter, const int32x4_t offset,
    const int32x4_t round_shift) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  int32x4_t sum0 = vmlal_lane_s16(offset, vget_low_s16(s3), f_lo, 3);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s4), f_hi, 0);
  int32x4_t sum1 = vmlal_lane_s16(offset, vget_high_s16(s3), f_lo, 3);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s4), f_hi, 0);
  sum0 = vrshlq_s32(sum0, round_shift);
  sum1 = vrshlq_s32(sum1, round_shift);
  return vcombine_s16(vmovn_s32(sum0), vmovn_s32(sum1));
}

static inline int16x8_t highbd_convolve8_8_2d_h_4tap(
    const int16_t *s, const int16x8_t x_filter, const int32x4_t offset,
    const int32x4_t round_shift) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  const int16x8_t s2 = vld1q_s16(s + 2);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  const int16x8_t s5 = vld1q_s16(s + 5);
  int32x4_t sum0 = vmlal_lane_s16(offset, vget_low_s16(s2), f_lo, 2);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s3), f_lo, 3);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s4), f_hi, 0);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s5), f_hi, 1);
  int32x4_t sum1 = vmlal_lane_s16(offset, vget_high_s16(s2), f_lo, 2);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s3), f_lo, 3);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s4), f_hi, 0);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s5), f_hi, 1);
  sum0 = vrshlq_s32(sum0, round_shift);
  sum1 = vrshlq_s32(sum1, round_shift);
  return vcombine_s16(vmovn_s32(sum0), vmovn_s32(sum1));
}

static inline int16x8_t highbd_convolve8_8_2d_h_6tap(
    const int16_t *s, const int16x8_t x_filter, const int32x4_t offset,
    const int32x4_t round_shift) {
  const int16x4_t f_lo = vget_low_s16(x_filter);
  const int16x4_t f_hi = vget_high_s16(x_filter);
  const int16x8_t s1 = vld1q_s16(s + 1);
  const int16x8_t s2 = vld1q_s16(s + 2);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  const int16x8_t s5 = vld1q_s16(s + 5);
  const int16x8_t s6 = vld1q_s16(s + 6);
  int32x4_t sum0 = vmlal_lane_s16(offset, vget_low_s16(s1), f_lo, 1);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s2), f_lo, 2);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s3), f_lo, 3);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s4), f_hi, 0);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s5), f_hi, 1);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s6), f_hi, 2);
  int32x4_t sum1 = vmlal_lane_s16(offset, vget_high_s16(s1), f_lo, 1);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s2), f_lo, 2);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s3), f_lo, 3);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s4), f_hi, 0);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s5), f_hi, 1);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s6), f_hi, 2);
  sum0 = vrshlq_s32(sum0, round_shift);
  sum1 = vrshlq_s32(sum1, round_shift);
  return vcombine_s16(vmovn_s32(sum0), vmovn_s32(sum1));
}

static inline int16x8_t highbd_convolve8_8_2d_h_8tap(
    const int16_t *s, const int16x8_t x_filter, const int32x4_t offset,
    const int32x4_t round_shift) {
  const int16x8_t s0 = vld1q_s16(s + 0);
  const int16x8_t s1 = vld1q_s16(s + 1);
  const int16x8_t s2 = vld1q_s16(s + 2);
  const int16x8_t s3 = vld1q_s16(s + 3);
  const int16x8_t s4 = vld1q_s16(s + 4);
  const int16x8_t s5 = vld1q_s16(s + 5);
  const int16x8_t s6 = vld1q_s16(s + 6);
  const int16x8_t s7 = vld1q_s16(s + 7);
  return highbd_convolve8_8_2d_h(s0, s1, s2, s3, s4, s5, s6, s7, x_filter,
                                 offset, round_shift);
}

#define DEFINE_HORIZ_8WIDE(NAME, COMPUTE)                                     \
  static inline void NAME(                                                    \
      const uint16_t *src, int src_stride, int16_t *im, int im_stride, int w, \
      int h, const int16x8_t x_filter, const int32x4_t offset,                \
      const int32x4_t round_shift) {                                          \
    do {                                                                      \
      int width = w;                                                          \
      const int16_t *s = (const int16_t *)src;                                \
      int16_t *d = im;                                                        \
      do {                                                                    \
        vst1q_s16(d, COMPUTE(s, x_filter, offset, round_shift));              \
        s += 8;                                                               \
        d += 8;                                                               \
        width -= 8;                                                           \
      } while (width > 0);                                                    \
      src += src_stride;                                                      \
      im += im_stride;                                                        \
    } while (--h > 0);                                                        \
  }

DEFINE_HORIZ_8WIDE(highbd_convolve_2d_sr_horiz_8wide_2tap_neon,
                    highbd_convolve8_8_2d_h_2tap)
DEFINE_HORIZ_8WIDE(highbd_convolve_2d_sr_horiz_8wide_4tap_neon,
                    highbd_convolve8_8_2d_h_4tap)
DEFINE_HORIZ_8WIDE(highbd_convolve_2d_sr_horiz_8wide_6tap_neon,
                    highbd_convolve8_8_2d_h_6tap)

static inline int16x8_t highbd_convolve8_8_2d_h_8tap_ext(
    const int16x8_t lo, const int16x8_t hi, const int16x8_t x_filter,
    const int32x4_t offset, const int32x4_t round_shift) {
  return highbd_convolve8_8_2d_h(
      lo, vextq_s16(lo, hi, 1), vextq_s16(lo, hi, 2), vextq_s16(lo, hi, 3),
      vextq_s16(lo, hi, 4), vextq_s16(lo, hi, 5), vextq_s16(lo, hi, 6),
      vextq_s16(lo, hi, 7), x_filter, offset, round_shift);
}

static inline void highbd_convolve_2d_sr_horiz_8wide_neon(
    const uint16_t *src, int src_stride, int16_t *im, int im_stride, int w,
    int h, const int16x8_t x_filter, const int32x4_t offset,
    const int32x4_t round_shift) {
  do {
    int width = w;
    const int16_t *s = (const int16_t *)src;
    int16_t *d = im;
    if (width > 8) {
      int16x8_t lo = vld1q_s16(s);
      do {
        const int16x8_t hi = vld1q_s16(s + 8);
        vst1q_s16(d, highbd_convolve8_8_2d_h_8tap_ext(lo, hi, x_filter, offset,
                                                      round_shift));
        s += 8;
        d += 8;
        width -= 8;
        lo = hi;
      } while (width > 8);
    }
    vst1q_s16(d, highbd_convolve8_8_2d_h_8tap(s, x_filter, offset,
                                              round_shift));
    src += src_stride;
    im += im_stride;
  } while (--h > 0);
}

static inline int16x4_t highbd_convolve8_4_2d_h_2tap(
    const int16_t *s, const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t offset, const int32x4_t round_shift) {
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  int32x4_t sum = vmlal_lane_s16(offset, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vrshlq_s32(sum, round_shift);
  return vmovn_s32(sum);
}

static inline int16x4_t highbd_convolve8_4_2d_h_4tap(
    const int16_t *s, const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t offset, const int32x4_t round_shift) {
  const int16x4_t s2 = vld1_s16(s + 2);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  const int16x4_t s5 = vld1_s16(s + 5);
  int32x4_t sum = vmlal_lane_s16(offset, s2, f_lo, 2);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vmlal_lane_s16(sum, s5, f_hi, 1);
  sum = vrshlq_s32(sum, round_shift);
  return vmovn_s32(sum);
}

static inline int16x4_t highbd_convolve8_4_2d_h_6tap(
    const int16_t *s, const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t offset, const int32x4_t round_shift) {
  const int16x4_t s1 = vld1_s16(s + 1);
  const int16x4_t s2 = vld1_s16(s + 2);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  const int16x4_t s5 = vld1_s16(s + 5);
  const int16x4_t s6 = vld1_s16(s + 6);
  int32x4_t sum = vmlal_lane_s16(offset, s1, f_lo, 1);
  sum = vmlal_lane_s16(sum, s2, f_lo, 2);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vmlal_lane_s16(sum, s5, f_hi, 1);
  sum = vmlal_lane_s16(sum, s6, f_hi, 2);
  sum = vrshlq_s32(sum, round_shift);
  return vmovn_s32(sum);
}

static inline int16x4_t highbd_convolve8_4_2d_h_8tap(
    const int16_t *s, const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t offset, const int32x4_t round_shift) {
  const int16x4_t s0 = vld1_s16(s + 0);
  const int16x4_t s1 = vld1_s16(s + 1);
  const int16x4_t s2 = vld1_s16(s + 2);
  const int16x4_t s3 = vld1_s16(s + 3);
  const int16x4_t s4 = vld1_s16(s + 4);
  const int16x4_t s5 = vld1_s16(s + 5);
  const int16x4_t s6 = vld1_s16(s + 6);
  const int16x4_t s7 = vld1_s16(s + 7);
  return highbd_convolve8_4_2d_h(s0, s1, s2, s3, s4, s5, s6, s7, f_lo, f_hi,
                                 offset, round_shift);
}

#define DEFINE_HORIZ_4WIDE(NAME, COMPUTE)                                     \
  static inline void NAME(                                                    \
      const uint16_t *src, int src_stride, int16_t *im, int im_stride, int h, \
      const int16x4_t f_lo, const int16x4_t f_hi, const int32x4_t offset,     \
      const int32x4_t round_shift) {                                          \
    do {                                                                      \
      const int16_t *s = (const int16_t *)src;                                \
      vst1_s16(im, COMPUTE(s, f_lo, f_hi, offset, round_shift));              \
      src += src_stride;                                                      \
      im += im_stride;                                                        \
    } while (--h > 0);                                                        \
  }

DEFINE_HORIZ_4WIDE(highbd_convolve_2d_sr_horiz_4wide_2tap_neon,
                    highbd_convolve8_4_2d_h_2tap)
DEFINE_HORIZ_4WIDE(highbd_convolve_2d_sr_horiz_4wide_4tap_neon,
                    highbd_convolve8_4_2d_h_4tap)
DEFINE_HORIZ_4WIDE(highbd_convolve_2d_sr_horiz_4wide_6tap_neon,
                    highbd_convolve8_4_2d_h_6tap)
DEFINE_HORIZ_4WIDE(highbd_convolve_2d_sr_horiz_4wide_neon,
                    highbd_convolve8_4_2d_h_8tap)

static inline uint16x8_t highbd_convolve8_8_2d_v(
    const int16x8_t s0, const int16x8_t s1, const int16x8_t s2,
    const int16x8_t s3, const int16x8_t s4, const int16x8_t s5,
    const int16x8_t s6, const int16x8_t s7, const int16x4_t f_lo,
    const int16x4_t f_hi, const int32x4_t offset, const int32x4_t round_shift,
    const int16x8_t max_val) {
  int32x4_t sum0 = vmlal_lane_s16(offset, vget_low_s16(s0), f_lo, 0);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s1), f_lo, 1);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s2), f_lo, 2);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s3), f_lo, 3);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s4), f_hi, 0);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s5), f_hi, 1);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s6), f_hi, 2);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s7), f_hi, 3);

  int32x4_t sum1 = vmlal_lane_s16(offset, vget_high_s16(s0), f_lo, 0);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s1), f_lo, 1);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s2), f_lo, 2);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s3), f_lo, 3);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s4), f_hi, 0);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s5), f_hi, 1);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s6), f_hi, 2);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s7), f_hi, 3);

  sum0 = vrshlq_s32(sum0, round_shift);
  sum1 = vrshlq_s32(sum1, round_shift);

  int16x8_t res = vcombine_s16(vqmovn_s32(sum0), vqmovn_s32(sum1));
  res = vmaxq_s16(res, vdupq_n_s16(0));
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}

static inline uint16x4_t highbd_convolve8_4_2d_v(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t s2,
    const int16x4_t s3, const int16x4_t s4, const int16x4_t s5,
    const int16x4_t s6, const int16x4_t s7, const int16x4_t f_lo,
    const int16x4_t f_hi, const int32x4_t offset, const int32x4_t round_shift,
    const int16x4_t max_val) {
  int32x4_t sum = vmlal_lane_s16(offset, s0, f_lo, 0);
  sum = vmlal_lane_s16(sum, s1, f_lo, 1);
  sum = vmlal_lane_s16(sum, s2, f_lo, 2);
  sum = vmlal_lane_s16(sum, s3, f_lo, 3);
  sum = vmlal_lane_s16(sum, s4, f_hi, 0);
  sum = vmlal_lane_s16(sum, s5, f_hi, 1);
  sum = vmlal_lane_s16(sum, s6, f_hi, 2);
  sum = vmlal_lane_s16(sum, s7, f_hi, 3);

  sum = vrshlq_s32(sum, round_shift);

  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, vdup_n_s16(0));
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}

static inline uint16x8_t highbd_convolve8_8_2d_v_2tap(
    const int16x8_t s0, const int16x8_t s1, const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t offset, const int32x4_t round_shift,
    const int16x8_t max_val) {
  int32x4_t sum0 = offset;
  int32x4_t sum1 = offset;
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s0), f_lo, 3);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s0), f_lo, 3);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s1), f_hi, 0);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s1), f_hi, 0);
  sum0 = vrshlq_s32(sum0, round_shift);
  sum1 = vrshlq_s32(sum1, round_shift);
  int16x8_t res = vcombine_s16(vqmovn_s32(sum0), vqmovn_s32(sum1));
  res = vmaxq_s16(res, vdupq_n_s16(0));
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}

static inline uint16x8_t highbd_convolve8_8_2d_v_4tap(
    const int16x8_t s0, const int16x8_t s1, const int16x8_t s2, const int16x8_t s3, const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t offset, const int32x4_t round_shift,
    const int16x8_t max_val) {
  int32x4_t sum0 = offset;
  int32x4_t sum1 = offset;
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s0), f_lo, 2);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s0), f_lo, 2);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s1), f_lo, 3);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s1), f_lo, 3);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s2), f_hi, 0);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s2), f_hi, 0);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s3), f_hi, 1);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s3), f_hi, 1);
  sum0 = vrshlq_s32(sum0, round_shift);
  sum1 = vrshlq_s32(sum1, round_shift);
  int16x8_t res = vcombine_s16(vqmovn_s32(sum0), vqmovn_s32(sum1));
  res = vmaxq_s16(res, vdupq_n_s16(0));
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}

static inline uint16x8_t highbd_convolve8_8_2d_v_6tap(
    const int16x8_t s0, const int16x8_t s1, const int16x8_t s2, const int16x8_t s3, const int16x8_t s4, const int16x8_t s5, const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t offset, const int32x4_t round_shift,
    const int16x8_t max_val) {
  int32x4_t sum0 = offset;
  int32x4_t sum1 = offset;
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s0), f_lo, 1);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s0), f_lo, 1);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s1), f_lo, 2);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s1), f_lo, 2);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s2), f_lo, 3);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s2), f_lo, 3);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s3), f_hi, 0);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s3), f_hi, 0);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s4), f_hi, 1);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s4), f_hi, 1);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(s5), f_hi, 2);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(s5), f_hi, 2);
  sum0 = vrshlq_s32(sum0, round_shift);
  sum1 = vrshlq_s32(sum1, round_shift);
  int16x8_t res = vcombine_s16(vqmovn_s32(sum0), vqmovn_s32(sum1));
  res = vmaxq_s16(res, vdupq_n_s16(0));
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}

static inline uint16x4_t highbd_convolve8_4_2d_v_2tap(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t offset, const int32x4_t round_shift,
    const int16x4_t max_val) {
  int32x4_t sum = offset;
  sum = vmlal_lane_s16(sum, s0, f_lo, 3);
  sum = vmlal_lane_s16(sum, s1, f_hi, 0);
  sum = vrshlq_s32(sum, round_shift);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, vdup_n_s16(0));
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}

static inline uint16x4_t highbd_convolve8_4_2d_v_4tap(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t s2, const int16x4_t s3, const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t offset, const int32x4_t round_shift,
    const int16x4_t max_val) {
  int32x4_t sum = offset;
  sum = vmlal_lane_s16(sum, s0, f_lo, 2);
  sum = vmlal_lane_s16(sum, s1, f_lo, 3);
  sum = vmlal_lane_s16(sum, s2, f_hi, 0);
  sum = vmlal_lane_s16(sum, s3, f_hi, 1);
  sum = vrshlq_s32(sum, round_shift);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, vdup_n_s16(0));
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}

static inline uint16x4_t highbd_convolve8_4_2d_v_6tap(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t s2, const int16x4_t s3, const int16x4_t s4, const int16x4_t s5, const int16x4_t f_lo, const int16x4_t f_hi,
    const int32x4_t offset, const int32x4_t round_shift,
    const int16x4_t max_val) {
  int32x4_t sum = offset;
  sum = vmlal_lane_s16(sum, s0, f_lo, 1);
  sum = vmlal_lane_s16(sum, s1, f_lo, 2);
  sum = vmlal_lane_s16(sum, s2, f_lo, 3);
  sum = vmlal_lane_s16(sum, s3, f_hi, 0);
  sum = vmlal_lane_s16(sum, s4, f_hi, 1);
  sum = vmlal_lane_s16(sum, s5, f_hi, 2);
  sum = vrshlq_s32(sum, round_shift);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, vdup_n_s16(0));
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}

static inline void highbd_convolve_2d_sr_vert_8wide_2tap_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x8_t max_val = vdupq_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  const int16x4_t f_hi = vget_high_s16(y_filter);
  const int16_t *src_base = src;
  do {
    int height = h;
    const int16_t *s = src_base;
    uint16_t *d = dst;
    int16x8_t s0 = vld1q_s16(s);
    s += src_stride;
    do {
      int16x8_t s1 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s2 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s3 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s4 = vld1q_s16(s);
      s += src_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_2tap(s0, s1, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_2tap(s1, s2, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_2tap(s2, s3, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_2tap(s3, s4, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      s0 = s4;
      height -= 4;
    } while (height > 0);
    src_base += 8;
    dst += 8;
    w -= 8;
  } while (w > 0);
}

static inline void highbd_convolve_2d_sr_vert_8wide_4tap_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x8_t max_val = vdupq_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  const int16x4_t f_hi = vget_high_s16(y_filter);
  const int16_t *src_base = src;
  do {
    int height = h;
    const int16_t *s = src_base;
    uint16_t *d = dst;
    int16x8_t s0 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s1 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s2 = vld1q_s16(s);
    s += src_stride;
    do {
      int16x8_t s3 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s4 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s5 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s6 = vld1q_s16(s);
      s += src_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_4tap(s0, s1, s2, s3, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_4tap(s1, s2, s3, s4, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_4tap(s2, s3, s4, s5, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_4tap(s3, s4, s5, s6, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      s0 = s4;
      s1 = s5;
      s2 = s6;
      height -= 4;
    } while (height > 0);
    src_base += 8;
    dst += 8;
    w -= 8;
  } while (w > 0);
}

static inline void highbd_convolve_2d_sr_vert_8wide_6tap_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x8_t max_val = vdupq_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  const int16x4_t f_hi = vget_high_s16(y_filter);
  const int16_t *src_base = src;
  do {
    int height = h;
    const int16_t *s = src_base;
    uint16_t *d = dst;
    int16x8_t s0 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s1 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s2 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s3 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s4 = vld1q_s16(s);
    s += src_stride;
    do {
      int16x8_t s5 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s6 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s7 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s8 = vld1q_s16(s);
      s += src_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_6tap(s0, s1, s2, s3, s4, s5, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_6tap(s1, s2, s3, s4, s5, s6, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_6tap(s2, s3, s4, s5, s6, s7, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_6tap(s3, s4, s5, s6, s7, s8, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      s0 = s4;
      s1 = s5;
      s2 = s6;
      s3 = s7;
      s4 = s8;
      height -= 4;
    } while (height > 0);
    src_base += 8;
    dst += 8;
    w -= 8;
  } while (w > 0);
}

static inline void highbd_convolve_2d_sr_vert_8wide_8tap_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x8_t max_val = vdupq_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  const int16x4_t f_hi = vget_high_s16(y_filter);

  do {
    int height = h;
    const int16_t *s = src;
    uint16_t *d = dst;

    int16x8_t s0 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s1 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s2 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s3 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s4 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s5 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s6 = vld1q_s16(s);
    s += src_stride;

    do {
      int16x8_t s7 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s8 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s9 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s10 = vld1q_s16(s);
      s += src_stride;

      uint16x8_t d0 =
          highbd_convolve8_8_2d_v(s0, s1, s2, s3, s4, s5, s6, s7, f_lo, f_hi,
                                  offset, round_shift, max_val);
      uint16x8_t d1 =
          highbd_convolve8_8_2d_v(s1, s2, s3, s4, s5, s6, s7, s8, f_lo, f_hi,
                                  offset, round_shift, max_val);
      uint16x8_t d2 =
          highbd_convolve8_8_2d_v(s2, s3, s4, s5, s6, s7, s8, s9, f_lo, f_hi,
                                  offset, round_shift, max_val);
      uint16x8_t d3 =
          highbd_convolve8_8_2d_v(s3, s4, s5, s6, s7, s8, s9, s10, f_lo, f_hi,
                                  offset, round_shift, max_val);

      vst1q_u16(d, d0);
      d += dst_stride;
      vst1q_u16(d, d1);
      d += dst_stride;
      vst1q_u16(d, d2);
      d += dst_stride;
      vst1q_u16(d, d3);
      d += dst_stride;

      s0 = s4;
      s1 = s5;
      s2 = s6;
      s3 = s7;
      s4 = s8;
      s5 = s9;
      s6 = s10;
      height -= 4;
    } while (height > 0);
    src += 8;
    dst += 8;
    w -= 8;
  } while (w > 0);
}

static inline uint16x8_t highbd_convolve8_8_2d_v_sym_4tap(
    const int16x8_t s0, const int16x8_t s1, const int16x8_t s2, const int16x8_t s3,
    const int16x4_t f_lo, const int32x4_t offset,
    const int32x4_t round_shift, 
    const int16x8_t max_val) {
  const int16x8_t p0 = vaddq_s16(s0, s3);
  const int16x8_t p1 = vaddq_s16(s1, s2);
  int32x4_t sum0 = vmlal_lane_s16(offset, vget_low_s16(p0), f_lo, 2);
  int32x4_t sum1 = vmlal_lane_s16(offset, vget_high_s16(p0), f_lo, 2);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(p1), f_lo, 3);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(p1), f_lo, 3);
  sum0 = vrshlq_s32(sum0, round_shift);
  sum1 = vrshlq_s32(sum1, round_shift);
  int16x8_t res = vcombine_s16(vqmovn_s32(sum0), vqmovn_s32(sum1));
  res = vmaxq_s16(res, vdupq_n_s16(0));
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}
static inline uint16x4_t highbd_convolve8_4_2d_v_sym_4tap(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t s2, const int16x4_t s3,
    const int16x4_t f_lo, const int32x4_t offset,
    const int32x4_t round_shift, 
    const int16x4_t max_val) {
  const int16x4_t p0 = vadd_s16(s0, s3);
  const int16x4_t p1 = vadd_s16(s1, s2);
  int32x4_t sum = vmlal_lane_s16(offset, p0, f_lo, 2);
  sum = vmlal_lane_s16(sum, p1, f_lo, 3);
  sum = vrshlq_s32(sum, round_shift);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, vdup_n_s16(0));
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}
static inline uint16x8_t highbd_convolve8_8_2d_v_sym_6tap(
    const int16x8_t s0, const int16x8_t s1, const int16x8_t s2, const int16x8_t s3, const int16x8_t s4, const int16x8_t s5,
    const int16x4_t f_lo, const int32x4_t offset,
    const int32x4_t round_shift, 
    const int16x8_t max_val) {
  const int16x8_t p0 = vaddq_s16(s0, s5);
  const int16x8_t p1 = vaddq_s16(s1, s4);
  const int16x8_t p2 = vaddq_s16(s2, s3);
  int32x4_t sum0 = vmlal_lane_s16(offset, vget_low_s16(p0), f_lo, 1);
  int32x4_t sum1 = vmlal_lane_s16(offset, vget_high_s16(p0), f_lo, 1);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(p1), f_lo, 2);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(p1), f_lo, 2);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(p2), f_lo, 3);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(p2), f_lo, 3);
  sum0 = vrshlq_s32(sum0, round_shift);
  sum1 = vrshlq_s32(sum1, round_shift);
  int16x8_t res = vcombine_s16(vqmovn_s32(sum0), vqmovn_s32(sum1));
  res = vmaxq_s16(res, vdupq_n_s16(0));
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}
static inline uint16x4_t highbd_convolve8_4_2d_v_sym_6tap(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t s2, const int16x4_t s3, const int16x4_t s4, const int16x4_t s5,
    const int16x4_t f_lo, const int32x4_t offset,
    const int32x4_t round_shift, 
    const int16x4_t max_val) {
  const int16x4_t p0 = vadd_s16(s0, s5);
  const int16x4_t p1 = vadd_s16(s1, s4);
  const int16x4_t p2 = vadd_s16(s2, s3);
  int32x4_t sum = vmlal_lane_s16(offset, p0, f_lo, 1);
  sum = vmlal_lane_s16(sum, p1, f_lo, 2);
  sum = vmlal_lane_s16(sum, p2, f_lo, 3);
  sum = vrshlq_s32(sum, round_shift);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, vdup_n_s16(0));
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}
static inline uint16x8_t highbd_convolve8_8_2d_v_sym_8tap(
    const int16x8_t s0, const int16x8_t s1, const int16x8_t s2, const int16x8_t s3, const int16x8_t s4, const int16x8_t s5, const int16x8_t s6, const int16x8_t s7,
    const int16x4_t f_lo, const int32x4_t offset,
    const int32x4_t round_shift, 
    const int16x8_t max_val) {
  const int16x8_t p0 = vaddq_s16(s0, s7);
  const int16x8_t p1 = vaddq_s16(s1, s6);
  const int16x8_t p2 = vaddq_s16(s2, s5);
  const int16x8_t p3 = vaddq_s16(s3, s4);
  int32x4_t sum0 = vmlal_lane_s16(offset, vget_low_s16(p0), f_lo, 0);
  int32x4_t sum1 = vmlal_lane_s16(offset, vget_high_s16(p0), f_lo, 0);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(p1), f_lo, 1);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(p1), f_lo, 1);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(p2), f_lo, 2);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(p2), f_lo, 2);
  sum0 = vmlal_lane_s16(sum0, vget_low_s16(p3), f_lo, 3);
  sum1 = vmlal_lane_s16(sum1, vget_high_s16(p3), f_lo, 3);
  sum0 = vrshlq_s32(sum0, round_shift);
  sum1 = vrshlq_s32(sum1, round_shift);
  int16x8_t res = vcombine_s16(vqmovn_s32(sum0), vqmovn_s32(sum1));
  res = vmaxq_s16(res, vdupq_n_s16(0));
  res = vminq_s16(res, max_val);
  return vreinterpretq_u16_s16(res);
}
static inline uint16x4_t highbd_convolve8_4_2d_v_sym_8tap(
    const int16x4_t s0, const int16x4_t s1, const int16x4_t s2, const int16x4_t s3, const int16x4_t s4, const int16x4_t s5, const int16x4_t s6, const int16x4_t s7,
    const int16x4_t f_lo, const int32x4_t offset,
    const int32x4_t round_shift, 
    const int16x4_t max_val) {
  const int16x4_t p0 = vadd_s16(s0, s7);
  const int16x4_t p1 = vadd_s16(s1, s6);
  const int16x4_t p2 = vadd_s16(s2, s5);
  const int16x4_t p3 = vadd_s16(s3, s4);
  int32x4_t sum = vmlal_lane_s16(offset, p0, f_lo, 0);
  sum = vmlal_lane_s16(sum, p1, f_lo, 1);
  sum = vmlal_lane_s16(sum, p2, f_lo, 2);
  sum = vmlal_lane_s16(sum, p3, f_lo, 3);
  sum = vrshlq_s32(sum, round_shift);
  int16x4_t res = vqmovn_s32(sum);
  res = vmax_s16(res, vdup_n_s16(0));
  res = vmin_s16(res, max_val);
  return vreinterpret_u16_s16(res);
}

static inline void highbd_convolve_2d_sr_vert_8wide_4tap_sym_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x8_t max_val = vdupq_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  do {
    int height = h;
    const int16_t *s = src;
    uint16_t *d = dst;
    int16x8_t s0 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s1 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s2 = vld1q_s16(s);
    s += src_stride;
    do {
      int16x8_t s3 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s4 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s5 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s6 = vld1q_s16(s);
      s += src_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_sym_4tap(s0, s1, s2, s3, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_sym_4tap(s1, s2, s3, s4, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_sym_4tap(s2, s3, s4, s5, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_sym_4tap(s3, s4, s5, s6, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      s0 = s4;
      s1 = s5;
      s2 = s6;
      height -= 4;
    } while (height > 0);
    src += 8;
    dst += 8;
    w -= 8;
  } while (w > 0);
}

static inline void highbd_convolve_2d_sr_vert_8wide_6tap_sym_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x8_t max_val = vdupq_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  do {
    int height = h;
    const int16_t *s = src;
    uint16_t *d = dst;
    int16x8_t s0 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s1 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s2 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s3 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s4 = vld1q_s16(s);
    s += src_stride;
    do {
      int16x8_t s5 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s6 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s7 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s8 = vld1q_s16(s);
      s += src_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_sym_6tap(s0, s1, s2, s3, s4, s5, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_sym_6tap(s1, s2, s3, s4, s5, s6, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_sym_6tap(s2, s3, s4, s5, s6, s7, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_sym_6tap(s3, s4, s5, s6, s7, s8, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      s0 = s4;
      s1 = s5;
      s2 = s6;
      s3 = s7;
      s4 = s8;
      height -= 4;
    } while (height > 0);
    src += 8;
    dst += 8;
    w -= 8;
  } while (w > 0);
}

static inline void highbd_convolve_2d_sr_vert_8wide_8tap_sym_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x8_t max_val = vdupq_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  do {
    int height = h;
    const int16_t *s = src;
    uint16_t *d = dst;
    int16x8_t s0 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s1 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s2 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s3 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s4 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s5 = vld1q_s16(s);
    s += src_stride;
    int16x8_t s6 = vld1q_s16(s);
    s += src_stride;
    do {
      int16x8_t s7 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s8 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s9 = vld1q_s16(s);
      s += src_stride;
      int16x8_t s10 = vld1q_s16(s);
      s += src_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_sym_8tap(s0, s1, s2, s3, s4, s5, s6, s7, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_sym_8tap(s1, s2, s3, s4, s5, s6, s7, s8, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_sym_8tap(s2, s3, s4, s5, s6, s7, s8, s9, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1q_u16(d, highbd_convolve8_8_2d_v_sym_8tap(s3, s4, s5, s6, s7, s8, s9, s10, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      s0 = s4;
      s1 = s5;
      s2 = s6;
      s3 = s7;
      s4 = s8;
      s5 = s9;
      s6 = s10;
      height -= 4;
    } while (height > 0);
    src += 8;
    dst += 8;
    w -= 8;
  } while (w > 0);
}

static inline void highbd_convolve_2d_sr_vert_8wide_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int w,
    int h, const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd,
    int y_tap_class, int y_sym) {
  if (y_tap_class == 2) {
    highbd_convolve_2d_sr_vert_8wide_2tap_neon(
        src, src_stride, dst, dst_stride, w, h, y_filter, offset, round_shift,
        bd);
  } else if (y_tap_class == 4) {
    if (y_sym) {
      highbd_convolve_2d_sr_vert_8wide_4tap_sym_neon(
          src, src_stride, dst, dst_stride, w, h, y_filter, offset,
          round_shift, bd);
    } else {
      highbd_convolve_2d_sr_vert_8wide_4tap_neon(
          src, src_stride, dst, dst_stride, w, h, y_filter, offset,
          round_shift, bd);
    }
  } else if (y_tap_class == 6) {
    if (y_sym) {
      highbd_convolve_2d_sr_vert_8wide_6tap_sym_neon(
          src, src_stride, dst, dst_stride, w, h, y_filter, offset,
          round_shift, bd);
    } else {
      highbd_convolve_2d_sr_vert_8wide_6tap_neon(
          src, src_stride, dst, dst_stride, w, h, y_filter, offset,
          round_shift, bd);
    }
  } else {
    if (y_sym) {
      highbd_convolve_2d_sr_vert_8wide_8tap_sym_neon(
          src, src_stride, dst, dst_stride, w, h, y_filter, offset,
          round_shift, bd);
    } else {
      highbd_convolve_2d_sr_vert_8wide_8tap_neon(
          src, src_stride, dst, dst_stride, w, h, y_filter, offset,
          round_shift, bd);
    }
  }
}

static inline void highbd_convolve_2d_sr_vert_4wide_2tap_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int h,
    const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x4_t max_val = vdup_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  const int16x4_t f_hi = vget_high_s16(y_filter);

  const int16_t *src_base = src;
  do {
    int height = h;
    const int16_t *s = src_base;
    uint16_t *d = dst;
    int16x4_t s0 = vld1_s16(s);
    s += src_stride;
    do {
      int16x4_t s1 = vld1_s16(s);
      s += src_stride;
      int16x4_t s2 = vld1_s16(s);
      s += src_stride;
      int16x4_t s3 = vld1_s16(s);
      s += src_stride;
      int16x4_t s4 = vld1_s16(s);
      s += src_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_2tap(s0, s1, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_2tap(s1, s2, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_2tap(s2, s3, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_2tap(s3, s4, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      s0 = s4;
      height -= 4;
    } while (height > 0);
  } while (0);
}

static inline void highbd_convolve_2d_sr_vert_4wide_4tap_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int h,
    const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x4_t max_val = vdup_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  const int16x4_t f_hi = vget_high_s16(y_filter);

  const int16_t *src_base = src;
  do {
    int height = h;
    const int16_t *s = src_base;
    uint16_t *d = dst;
    int16x4_t s0 = vld1_s16(s);
    s += src_stride;
    int16x4_t s1 = vld1_s16(s);
    s += src_stride;
    int16x4_t s2 = vld1_s16(s);
    s += src_stride;
    do {
      int16x4_t s3 = vld1_s16(s);
      s += src_stride;
      int16x4_t s4 = vld1_s16(s);
      s += src_stride;
      int16x4_t s5 = vld1_s16(s);
      s += src_stride;
      int16x4_t s6 = vld1_s16(s);
      s += src_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_4tap(s0, s1, s2, s3, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_4tap(s1, s2, s3, s4, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_4tap(s2, s3, s4, s5, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_4tap(s3, s4, s5, s6, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      s0 = s4;
      s1 = s5;
      s2 = s6;
      height -= 4;
    } while (height > 0);
  } while (0);
}

static inline void highbd_convolve_2d_sr_vert_4wide_6tap_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int h,
    const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x4_t max_val = vdup_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  const int16x4_t f_hi = vget_high_s16(y_filter);

  const int16_t *src_base = src;
  do {
    int height = h;
    const int16_t *s = src_base;
    uint16_t *d = dst;
    int16x4_t s0 = vld1_s16(s);
    s += src_stride;
    int16x4_t s1 = vld1_s16(s);
    s += src_stride;
    int16x4_t s2 = vld1_s16(s);
    s += src_stride;
    int16x4_t s3 = vld1_s16(s);
    s += src_stride;
    int16x4_t s4 = vld1_s16(s);
    s += src_stride;
    do {
      int16x4_t s5 = vld1_s16(s);
      s += src_stride;
      int16x4_t s6 = vld1_s16(s);
      s += src_stride;
      int16x4_t s7 = vld1_s16(s);
      s += src_stride;
      int16x4_t s8 = vld1_s16(s);
      s += src_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_6tap(s0, s1, s2, s3, s4, s5, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_6tap(s1, s2, s3, s4, s5, s6, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_6tap(s2, s3, s4, s5, s6, s7, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_6tap(s3, s4, s5, s6, s7, s8, f_lo, f_hi, offset, round_shift, max_val));
      d += dst_stride;
      s0 = s4;
      s1 = s5;
      s2 = s6;
      s3 = s7;
      s4 = s8;
      height -= 4;
    } while (height > 0);
  } while (0);
}

static inline void highbd_convolve_2d_sr_vert_4wide_8tap_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int h,
    const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x4_t max_val = vdup_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  const int16x4_t f_hi = vget_high_s16(y_filter);

  const int16_t *s = src;
  uint16_t *d = dst;

  int16x4_t s0 = vld1_s16(s);
  s += src_stride;
  int16x4_t s1 = vld1_s16(s);
  s += src_stride;
  int16x4_t s2 = vld1_s16(s);
  s += src_stride;
  int16x4_t s3 = vld1_s16(s);
  s += src_stride;
  int16x4_t s4 = vld1_s16(s);
  s += src_stride;
  int16x4_t s5 = vld1_s16(s);
  s += src_stride;
  int16x4_t s6 = vld1_s16(s);
  s += src_stride;

  do {
    int16x4_t s7 = vld1_s16(s);
    s += src_stride;
    int16x4_t s8 = vld1_s16(s);
    s += src_stride;
    int16x4_t s9 = vld1_s16(s);
    s += src_stride;
    int16x4_t s10 = vld1_s16(s);
    s += src_stride;

    uint16x4_t d0 =
        highbd_convolve8_4_2d_v(s0, s1, s2, s3, s4, s5, s6, s7, f_lo, f_hi,
                                offset, round_shift, max_val);
    uint16x4_t d1 =
        highbd_convolve8_4_2d_v(s1, s2, s3, s4, s5, s6, s7, s8, f_lo, f_hi,
                                offset, round_shift, max_val);
    uint16x4_t d2 =
        highbd_convolve8_4_2d_v(s2, s3, s4, s5, s6, s7, s8, s9, f_lo, f_hi,
                                offset, round_shift, max_val);
    uint16x4_t d3 =
        highbd_convolve8_4_2d_v(s3, s4, s5, s6, s7, s8, s9, s10, f_lo, f_hi,
                                offset, round_shift, max_val);

    vst1_u16(d, d0);
    d += dst_stride;
    vst1_u16(d, d1);
    d += dst_stride;
    vst1_u16(d, d2);
    d += dst_stride;
    vst1_u16(d, d3);
    d += dst_stride;

    s0 = s4;
    s1 = s5;
    s2 = s6;
    s3 = s7;
    s4 = s8;
    s5 = s9;
    s6 = s10;
    h -= 4;
  } while (h > 0);
}

static inline void highbd_convolve_2d_sr_vert_4wide_4tap_sym_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int h,
    const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x4_t max_val = vdup_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  do {
    int height = h;
    const int16_t *s = src;
    uint16_t *d = dst;
    int16x4_t s0 = vld1_s16(s);
    s += src_stride;
    int16x4_t s1 = vld1_s16(s);
    s += src_stride;
    int16x4_t s2 = vld1_s16(s);
    s += src_stride;
    do {
      int16x4_t s3 = vld1_s16(s);
      s += src_stride;
      int16x4_t s4 = vld1_s16(s);
      s += src_stride;
      int16x4_t s5 = vld1_s16(s);
      s += src_stride;
      int16x4_t s6 = vld1_s16(s);
      s += src_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_sym_4tap(s0, s1, s2, s3, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_sym_4tap(s1, s2, s3, s4, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_sym_4tap(s2, s3, s4, s5, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_sym_4tap(s3, s4, s5, s6, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      s0 = s4;
      s1 = s5;
      s2 = s6;
      height -= 4;
    } while (height > 0);
  } while (0);
}

static inline void highbd_convolve_2d_sr_vert_4wide_6tap_sym_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int h,
    const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x4_t max_val = vdup_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  do {
    int height = h;
    const int16_t *s = src;
    uint16_t *d = dst;
    int16x4_t s0 = vld1_s16(s);
    s += src_stride;
    int16x4_t s1 = vld1_s16(s);
    s += src_stride;
    int16x4_t s2 = vld1_s16(s);
    s += src_stride;
    int16x4_t s3 = vld1_s16(s);
    s += src_stride;
    int16x4_t s4 = vld1_s16(s);
    s += src_stride;
    do {
      int16x4_t s5 = vld1_s16(s);
      s += src_stride;
      int16x4_t s6 = vld1_s16(s);
      s += src_stride;
      int16x4_t s7 = vld1_s16(s);
      s += src_stride;
      int16x4_t s8 = vld1_s16(s);
      s += src_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_sym_6tap(s0, s1, s2, s3, s4, s5, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_sym_6tap(s1, s2, s3, s4, s5, s6, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_sym_6tap(s2, s3, s4, s5, s6, s7, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_sym_6tap(s3, s4, s5, s6, s7, s8, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      s0 = s4;
      s1 = s5;
      s2 = s6;
      s3 = s7;
      s4 = s8;
      height -= 4;
    } while (height > 0);
  } while (0);
}

static inline void highbd_convolve_2d_sr_vert_4wide_8tap_sym_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int h,
    const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd) {
  const int16x4_t max_val = vdup_n_s16((1 << bd) - 1);
  const int16x4_t f_lo = vget_low_s16(y_filter);
  do {
    int height = h;
    const int16_t *s = src;
    uint16_t *d = dst;
    int16x4_t s0 = vld1_s16(s);
    s += src_stride;
    int16x4_t s1 = vld1_s16(s);
    s += src_stride;
    int16x4_t s2 = vld1_s16(s);
    s += src_stride;
    int16x4_t s3 = vld1_s16(s);
    s += src_stride;
    int16x4_t s4 = vld1_s16(s);
    s += src_stride;
    int16x4_t s5 = vld1_s16(s);
    s += src_stride;
    int16x4_t s6 = vld1_s16(s);
    s += src_stride;
    do {
      int16x4_t s7 = vld1_s16(s);
      s += src_stride;
      int16x4_t s8 = vld1_s16(s);
      s += src_stride;
      int16x4_t s9 = vld1_s16(s);
      s += src_stride;
      int16x4_t s10 = vld1_s16(s);
      s += src_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_sym_8tap(s0, s1, s2, s3, s4, s5, s6, s7, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_sym_8tap(s1, s2, s3, s4, s5, s6, s7, s8, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_sym_8tap(s2, s3, s4, s5, s6, s7, s8, s9, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      vst1_u16(d, highbd_convolve8_4_2d_v_sym_8tap(s3, s4, s5, s6, s7, s8, s9, s10, f_lo, offset, round_shift, max_val));
      d += dst_stride;
      s0 = s4;
      s1 = s5;
      s2 = s6;
      s3 = s7;
      s4 = s8;
      s5 = s9;
      s6 = s10;
      height -= 4;
    } while (height > 0);
  } while (0);
}

static inline void highbd_convolve_2d_sr_vert_4wide_neon(
    const int16_t *src, int src_stride, uint16_t *dst, int dst_stride, int h,
    const int16x8_t y_filter, const int32x4_t offset,
    const int32x4_t round_shift, int bd,
    int y_tap_class, int y_sym) {
  if (y_tap_class == 2) {
    highbd_convolve_2d_sr_vert_4wide_2tap_neon(
        src, src_stride, dst, dst_stride, h, y_filter, offset, round_shift,
        bd);
  } else if (y_tap_class == 4) {
    if (y_sym) {
      highbd_convolve_2d_sr_vert_4wide_4tap_sym_neon(
          src, src_stride, dst, dst_stride, h, y_filter, offset, round_shift,
          bd);
    } else {
      highbd_convolve_2d_sr_vert_4wide_4tap_neon(
          src, src_stride, dst, dst_stride, h, y_filter, offset, round_shift,
          bd);
    }
  } else if (y_tap_class == 6) {
    if (y_sym) {
      highbd_convolve_2d_sr_vert_4wide_6tap_sym_neon(
          src, src_stride, dst, dst_stride, h, y_filter, offset, round_shift,
          bd);
    } else {
      highbd_convolve_2d_sr_vert_4wide_6tap_neon(
          src, src_stride, dst, dst_stride, h, y_filter, offset, round_shift,
          bd);
    }
  } else {
    if (y_sym) {
      highbd_convolve_2d_sr_vert_4wide_8tap_sym_neon(
          src, src_stride, dst, dst_stride, h, y_filter, offset, round_shift,
          bd);
    } else {
      highbd_convolve_2d_sr_vert_4wide_8tap_neon(
          src, src_stride, dst, dst_stride, h, y_filter, offset, round_shift,
          bd);
    }
  }
}

void av2_highbd_convolve_2d_sr_neon(const uint16_t *src, int src_stride,
                                    uint16_t *dst, int dst_stride, int w, int h,
                                    const InterpFilterParams *filter_params_x,
                                    const InterpFilterParams *filter_params_y,
                                    const int subpel_x_qn,
                                    const int subpel_y_qn,
                                    ConvolveParams *conv_params, int bd) {
  if (filter_params_x->taps > SUBPEL_TAPS ||
      filter_params_y->taps > SUBPEL_TAPS) {
    av2_highbd_convolve_2d_sr_c(src, src_stride, dst, dst_stride, w, h,
                                filter_params_x, filter_params_y, subpel_x_qn,
                                subpel_y_qn, conv_params, bd);
    return;
  }
  if (w < 4 || h < 4 || (w % 4) != 0 || (h % 4) != 0) {
    av2_highbd_convolve_2d_sr_c(src, src_stride, dst, dst_stride, w, h,
                                filter_params_x, filter_params_y, subpel_x_qn,
                                subpel_y_qn, conv_params, bd);
    return;
  }

  enum { SLAB_W = 32 };
  int16_t im_block[(MAX_SB_SIZE + MAX_FILTER_TAP) * SLAB_W];
  const int im_stride = (w <= SLAB_W) ? w : SLAB_W;
  assert(w <= MAX_SB_SIZE && h <= MAX_SB_SIZE);
  assert((w % 4) == 0);
  assert(h % 4 == 0);
  assert(bd + FILTER_BITS + 2 - conv_params->round_0 <= 16);

  const int fo_vert = filter_params_y->taps / 2 - 1;
  const int fo_horiz = filter_params_x->taps / 2 - 1;

  const int16_t *x_filter_ptr = av2_get_interp_filter_subpel_kernel(
      filter_params_x, subpel_x_qn & SUBPEL_MASK);
  const int16_t *y_filter_ptr = av2_get_interp_filter_subpel_kernel(
      filter_params_y, subpel_y_qn & SUBPEL_MASK);

  const int32_t horiz_offset = 1 << (bd + FILTER_BITS - 1);
  const int32x4_t horiz_offset_v = vdupq_n_s32(horiz_offset);
  const int32x4_t horiz_round_shift = vdupq_n_s32(-conv_params->round_0);

  const int offset_bits = bd + 2 * FILTER_BITS - conv_params->round_0;
  // Folding the post-shift subtraction into the pre-shift offset is exact:
  // round((x - c*2^r), r) == round(x, r) - c for integer c.  The previous
  // constant was 2^offset_bits with c = 2^(ob-r1) + 2^(ob-r1-1), leaving
  // -2^(offset_bits-1) before the rounding shift.
  const int32_t vert_offset = -(1 << (offset_bits - 1));
  const int32x4_t vert_offset_v = vdupq_n_s32(vert_offset);
  const int32x4_t round_shift = vdupq_n_s32(-conv_params->round_1);

  const int16x8_t x_filter = vld1q_s16(x_filter_ptr);
  const int16x8_t y_filter = vld1q_s16(y_filter_ptr);

  const int x_phase = subpel_x_qn & SUBPEL_MASK;
  const int y_phase = subpel_y_qn & SUBPEL_MASK;
  const HighbdFilterPhaseInfo *const x_info =
      highbd_find_filter_phase_info(filter_params_x);
  const HighbdFilterPhaseInfo *const y_info =
      highbd_find_filter_phase_info(filter_params_y);
  int x_tap_class = x_info ? x_info->tap_class[x_phase] : 8;
  if (!x_info) {
    if (x_filter_ptr[0] == 0 && x_filter_ptr[1] == 0 &&
        x_filter_ptr[6] == 0 && x_filter_ptr[7] == 0) {
      if (x_filter_ptr[2] == 0 && x_filter_ptr[5] == 0) {
        x_tap_class = 2;
      } else {
        x_tap_class = 4;
      }
    } else if (x_filter_ptr[0] == 0 && x_filter_ptr[7] == 0) {
      x_tap_class = 6;
    }
  }
  int y_tap_class = y_info ? y_info->tap_class[y_phase] : 8;
  if (!y_info) {
    if (y_filter_ptr[0] == 0 && y_filter_ptr[1] == 0 &&
        y_filter_ptr[6] == 0 && y_filter_ptr[7] == 0) {
      if (y_filter_ptr[2] == 0 && y_filter_ptr[5] == 0) {
        y_tap_class = 2;
      } else {
        y_tap_class = 4;
      }
    } else if (y_filter_ptr[0] == 0 && y_filter_ptr[7] == 0) {
      y_tap_class = 6;
    }
  }
  const int y_taps = y_tap_class == 2 ? 2
                    : y_tap_class == 4 ? 4
                    : y_tap_class == 6 ? 6
                                       : 8;
  const int y_first_row = y_tap_class == 2 ? 3
                          : y_tap_class == 4 ? 2
                          : y_tap_class == 6 ? 1
                                             : 0;
  const int im_h = h + y_taps - 1;
  const uint16_t *src_horiz =
      src + (y_first_row - fo_vert) * src_stride - fo_horiz;

  const bool y_sym_phase =
      y_info ? y_info->sym[y_phase]
             : y_tap_class == 4
                   ? (y_filter_ptr[2] == y_filter_ptr[5] &&
                      y_filter_ptr[3] == y_filter_ptr[4])
                   : y_tap_class == 6
                         ? (y_filter_ptr[1] == y_filter_ptr[6] &&
                            y_filter_ptr[2] == y_filter_ptr[5] &&
                            y_filter_ptr[3] == y_filter_ptr[4])
                         : y_tap_class == 8
                               ? (y_filter_ptr[0] == y_filter_ptr[7] &&
                                  y_filter_ptr[1] == y_filter_ptr[6] &&
                                  y_filter_ptr[2] == y_filter_ptr[5] &&
                                  y_filter_ptr[3] == y_filter_ptr[4])
                               : false;
  // Paired intermediates are only added in 16-bit lanes when the full
  // intermediate range provably fits. For built-in filters use the exact
  // positive/negative coefficient sums of the immutable x phase; unknown
  // filters keep the conservative worst-case bound.
  bool y_sym = false;
  if (y_sym_phase && conv_params->round_0 > 0 && conv_params->round_0 < 16) {
    if (x_info) {
      const long long max_val = (1LL << bd) - 1;
      const long long bias = 1LL << (bd + FILTER_BITS - 1);
      const long long rnd = 1LL << (conv_params->round_0 - 1);
      const long long max_sum =
          bias + max_val * x_info->pos_sum[x_phase];
      const long long min_sum =
          bias - max_val * x_info->neg_sum[x_phase];
      const long long max_im =
          (max_sum + rnd) >> conv_params->round_0;
      const long long min_im =
          (min_sum + rnd) >> conv_params->round_0;
      y_sym = max_im <= 16383 && min_im >= -16384;
    } else {
      const long long max_sum =
          (1LL << (bd + FILTER_BITS + 1)) - 1;
      const long long max_im =
          (max_sum + (1LL << (conv_params->round_0 - 1))) >>
          conv_params->round_0;
      y_sym = 2 * max_im <= 32767;
    }
  }

  const int16x4_t xf_lo = vget_low_s16(x_filter);
  const int16x4_t xf_hi = vget_high_s16(x_filter);
  for (int x0 = 0; x0 < w; x0 += SLAB_W) {
    const int slab_w = (w - x0 < SLAB_W) ? (w - x0) : SLAB_W;
    const uint16_t *src_slab = src_horiz + x0;
    int slab_w8 = 0;
    if (slab_w == 4) {
      if (x_tap_class == 2) {
        highbd_convolve_2d_sr_horiz_4wide_2tap_neon(
            src_slab, src_stride, im_block, im_stride, im_h, xf_lo, xf_hi,
            horiz_offset_v, horiz_round_shift);
      } else if (x_tap_class == 4) {
        highbd_convolve_2d_sr_horiz_4wide_4tap_neon(
            src_slab, src_stride, im_block, im_stride, im_h, xf_lo, xf_hi,
            horiz_offset_v, horiz_round_shift);
      } else if (x_tap_class == 6) {
        highbd_convolve_2d_sr_horiz_4wide_6tap_neon(
            src_slab, src_stride, im_block, im_stride, im_h, xf_lo, xf_hi,
            horiz_offset_v, horiz_round_shift);
      } else {
        highbd_convolve_2d_sr_horiz_4wide_neon(
            src_slab, src_stride, im_block, im_stride, im_h, xf_lo, xf_hi,
            horiz_offset_v, horiz_round_shift);
      }
    } else {
      slab_w8 = slab_w & ~7;
      if (x_tap_class == 2) {
        highbd_convolve_2d_sr_horiz_8wide_2tap_neon(
            src_slab, src_stride, im_block, im_stride, slab_w8, im_h,
            x_filter, horiz_offset_v, horiz_round_shift);
      } else if (x_tap_class == 4) {
        highbd_convolve_2d_sr_horiz_8wide_4tap_neon(
            src_slab, src_stride, im_block, im_stride, slab_w8, im_h,
            x_filter, horiz_offset_v, horiz_round_shift);
      } else if (x_tap_class == 6) {
        highbd_convolve_2d_sr_horiz_8wide_6tap_neon(
            src_slab, src_stride, im_block, im_stride, slab_w8, im_h,
            x_filter, horiz_offset_v, horiz_round_shift);
      } else {
        highbd_convolve_2d_sr_horiz_8wide_neon(src_slab, src_stride, im_block,
                                               im_stride, slab_w8, im_h,
                                               x_filter, horiz_offset_v,
                                               horiz_round_shift);
      }
      if (slab_w8 != slab_w) {
        if (x_tap_class == 2) {
          highbd_convolve_2d_sr_horiz_4wide_2tap_neon(
              src_slab + slab_w8, src_stride, im_block + slab_w8, im_stride,
              im_h, xf_lo, xf_hi, horiz_offset_v, horiz_round_shift);
        } else if (x_tap_class == 4) {
          highbd_convolve_2d_sr_horiz_4wide_4tap_neon(
              src_slab + slab_w8, src_stride, im_block + slab_w8, im_stride,
              im_h, xf_lo, xf_hi, horiz_offset_v, horiz_round_shift);
        } else if (x_tap_class == 6) {
          highbd_convolve_2d_sr_horiz_4wide_6tap_neon(
              src_slab + slab_w8, src_stride, im_block + slab_w8, im_stride,
              im_h, xf_lo, xf_hi, horiz_offset_v, horiz_round_shift);
        } else {
          highbd_convolve_2d_sr_horiz_4wide_neon(
              src_slab + slab_w8, src_stride, im_block + slab_w8, im_stride,
              im_h, xf_lo, xf_hi, horiz_offset_v, horiz_round_shift);
        }
      }
    }
    if (slab_w == 4) {
      highbd_convolve_2d_sr_vert_4wide_neon(
          im_block, im_stride, dst + x0, dst_stride, h, y_filter,
          vert_offset_v, round_shift, bd, y_tap_class, y_sym);
    } else {
      highbd_convolve_2d_sr_vert_8wide_neon(
          im_block, im_stride, dst + x0, dst_stride, slab_w8, h, y_filter,
          vert_offset_v, round_shift, bd, y_tap_class, y_sym);
      if (slab_w8 != slab_w) {
        highbd_convolve_2d_sr_vert_4wide_neon(
            im_block + slab_w8, im_stride, dst + x0 + slab_w8, dst_stride, h,
            y_filter, vert_offset_v, round_shift, bd, y_tap_class,
            y_sym);
      }
    }
  }
}
