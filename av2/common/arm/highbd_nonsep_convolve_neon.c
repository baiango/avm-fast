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

#include <assert.h>
#include <arm_neon.h>

#include "config/av2_rtcd.h"

#include "avm_dsp/avm_dsp_common.h"
#include "avm_ports/mem.h"
#include "av2/common/convolve.h"

// Round a signed 32-bit vector by `shift` bits, rounding half away from zero.
// This matches ROUND_POWER_OF_TWO_SIGNED() used by the C implementation.
static INLINE int32x4_t round_power_of_two_signed_s32(int32x4_t v, int shift) {
  const int32x4_t sign = vshrq_n_s32(v, 31);
  int32x4_t a = vabsq_s32(v);
  if (shift > 0) {
    a = vaddq_s32(a, vdupq_n_s32(1 << (shift - 1)));
    a = vshlq_s32(a, vdupq_n_s32(-shift));
  }
  return vsubq_s32(veorq_s32(a, sign), sign);
}

static INLINE void store_clipped_u16(uint16_t *dst, int32x4_t lo, int32x4_t hi,
                                     int bit_depth) {
  const int32x4_t zero = vdupq_n_s32(0);
  const int32x4_t max_val = vdupq_n_s32((1 << bit_depth) - 1);
  lo = vminq_s32(vmaxq_s32(lo, zero), max_val);
  hi = vminq_s32(vmaxq_s32(hi, zero), max_val);
  const int16x8_t res = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
  vst1q_u16(dst, vreinterpretq_u16_s16(res));
}

static INLINE void store_clipped_u16_4(uint16_t *dst, int32x4_t v,
                                       int bit_depth) {
  const int32x4_t zero = vdupq_n_s32(0);
  const int32x4_t max_val = vdupq_n_s32((1 << bit_depth) - 1);
  v = vminq_s32(vmaxq_s32(v, zero), max_val);
  vst1_u16(dst, vreinterpret_u16_s16(vqmovn_s32(v)));
}

void av2_convolve_symmetric_highbd_neon(
    const uint16_t *dgd, int stride, const NonsepFilterConfig *filter_config,
    const int16_t *filter, uint16_t *dst, int dst_stride, int bit_depth,
    int block_row_begin, int block_row_end, int block_col_begin,
    int block_col_end) {
  assert(!filter_config->subtract_center);
  int num_sym_taps = filter_config->num_pixels / 2;
  int32_t singleton_tap = 1 << filter_config->prec_bits;
  if (filter_config->num_pixels % 2) {
    const int singleton_tap_index =
        filter_config->config[filter_config->num_pixels - 1][NONSEP_BUF_POS];
    singleton_tap += filter[singleton_tap_index];
  }

  assert(num_sym_taps <= 24);
  int pixel_offset_diffs[24];
  int16_t tap_vals[24];
  int num_taps = 0;
  for (int k = 0; k < num_sym_taps; ++k) {
    const int16_t tap =
        filter[filter_config->config[2 * k][NONSEP_BUF_POS]];
    if (tap == 0) continue;
    const int r = filter_config->config[2 * k][NONSEP_ROW_ID];
    const int c = filter_config->config[2 * k][NONSEP_COL_ID];
    pixel_offset_diffs[num_taps] = r * stride + c;
    tap_vals[num_taps] = tap;
    ++num_taps;
  }
  num_sym_taps = num_taps;

  const int32x4_t singleton = vdupq_n_s32(singleton_tap);

  for (int r = block_row_begin; r < block_row_end; ++r) {
    const uint16_t *src = dgd + r * stride;
    uint16_t *d = dst + r * dst_stride;
    int c = block_col_begin;

    for (; c + 16 <= block_col_end; c += 16) {
      const uint16_t *base = src + c;
      const int16x8_t center0 = vreinterpretq_s16_u16(vld1q_u16(base));
      const int16x8_t center1 = vreinterpretq_s16_u16(vld1q_u16(base + 8));
      int32x4_t lo0 = vmulq_s32(vmovl_s16(vget_low_s16(center0)), singleton);
      int32x4_t hi0 = vmulq_s32(vmovl_s16(vget_high_s16(center0)), singleton);
      int32x4_t lo1 = vmulq_s32(vmovl_s16(vget_low_s16(center1)), singleton);
      int32x4_t hi1 = vmulq_s32(vmovl_s16(vget_high_s16(center1)), singleton);
      for (int k = 0; k < num_sym_taps; ++k) {
        const int diff = pixel_offset_diffs[k];
        const int16_t tap = tap_vals[k];
        const int16x8_t a0 = vreinterpretq_s16_u16(vld1q_u16(base - diff));
        const int16x8_t b0 = vreinterpretq_s16_u16(vld1q_u16(base + diff));
        const int16x8_t cb0 = vaddq_s16(a0, b0);
        lo0 = vmlal_n_s16(lo0, vget_low_s16(cb0), tap);
        hi0 = vmlal_n_s16(hi0, vget_high_s16(cb0), tap);
        const int16x8_t a1 = vreinterpretq_s16_u16(vld1q_u16(base + 8 - diff));
        const int16x8_t b1 = vreinterpretq_s16_u16(vld1q_u16(base + 8 + diff));
        const int16x8_t cb1 = vaddq_s16(a1, b1);
        lo1 = vmlal_n_s16(lo1, vget_low_s16(cb1), tap);
        hi1 = vmlal_n_s16(hi1, vget_high_s16(cb1), tap);
      }
      const int prec = filter_config->prec_bits;
      lo0 = round_power_of_two_signed_s32(lo0, prec);
      hi0 = round_power_of_two_signed_s32(hi0, prec);
      lo1 = round_power_of_two_signed_s32(lo1, prec);
      hi1 = round_power_of_two_signed_s32(hi1, prec);
      store_clipped_u16(d + c, lo0, hi0, bit_depth);
      store_clipped_u16(d + c + 8, lo1, hi1, bit_depth);
    }
    for (; c + 8 <= block_col_end; c += 8) {
      const uint16_t *base = src + c;
      const int16x8_t center = vreinterpretq_s16_u16(vld1q_u16(base));
      // Two independent accumulator pairs: the 16 taps were a single
      // multiply-accumulate chain (~3-4 cycles per link), which limited
      // throughput well before the vector units were busy.
      int32x4_t sum_lo0 =
          vmulq_s32(vmovl_s16(vget_low_s16(center)), singleton);
      int32x4_t sum_hi0 =
          vmulq_s32(vmovl_s16(vget_high_s16(center)), singleton);
      int32x4_t sum_lo1 = vdupq_n_s32(0);
      int32x4_t sum_hi1 = vdupq_n_s32(0);

      int k = 0;
      for (; k + 1 < num_sym_taps; k += 2) {
        const int diff0 = pixel_offset_diffs[k];
        const int16x8_t a0 = vreinterpretq_s16_u16(vld1q_u16(base - diff0));
        const int16x8_t b0 = vreinterpretq_s16_u16(vld1q_u16(base + diff0));
        const int16x8_t cb0 = vaddq_s16(a0, b0);
        sum_lo0 = vmlal_n_s16(sum_lo0, vget_low_s16(cb0), tap_vals[k]);
        sum_hi0 = vmlal_n_s16(sum_hi0, vget_high_s16(cb0), tap_vals[k]);

        const int diff1 = pixel_offset_diffs[k + 1];
        const int16x8_t a1 = vreinterpretq_s16_u16(vld1q_u16(base - diff1));
        const int16x8_t b1 = vreinterpretq_s16_u16(vld1q_u16(base + diff1));
        const int16x8_t cb1 = vaddq_s16(a1, b1);
        sum_lo1 = vmlal_n_s16(sum_lo1, vget_low_s16(cb1), tap_vals[k + 1]);
        sum_hi1 = vmlal_n_s16(sum_hi1, vget_high_s16(cb1), tap_vals[k + 1]);
      }
      if (k < num_sym_taps) {
        const int diff = pixel_offset_diffs[k];
        const int16x8_t a = vreinterpretq_s16_u16(vld1q_u16(base - diff));
        const int16x8_t b = vreinterpretq_s16_u16(vld1q_u16(base + diff));
        const int16x8_t cb = vaddq_s16(a, b);
        sum_lo0 = vmlal_n_s16(sum_lo0, vget_low_s16(cb), tap_vals[k]);
        sum_hi0 = vmlal_n_s16(sum_hi0, vget_high_s16(cb), tap_vals[k]);
      }
      int32x4_t sum_lo = vaddq_s32(sum_lo0, sum_lo1);
      int32x4_t sum_hi = vaddq_s32(sum_hi0, sum_hi1);

      const int prec = filter_config->prec_bits;
      sum_lo = round_power_of_two_signed_s32(sum_lo, prec);
      sum_hi = round_power_of_two_signed_s32(sum_hi, prec);
      store_clipped_u16(d + c, sum_lo, sum_hi, bit_depth);
    }
    for (; c + 4 <= block_col_end; c += 4) {
      const uint16_t *base = src + c;
      const int16x4_t center = vreinterpret_s16_u16(vld1_u16(base));
      int32x4_t sum0 = vmulq_s32(vmovl_s16(center), singleton);
      int32x4_t sum1 = vdupq_n_s32(0);

      int k = 0;
      for (; k + 1 < num_sym_taps; k += 2) {
        const int diff0 = pixel_offset_diffs[k];
        const int16x4_t a0 = vreinterpret_s16_u16(vld1_u16(base - diff0));
        const int16x4_t b0 = vreinterpret_s16_u16(vld1_u16(base + diff0));
        const int16x4_t cb0 = vadd_s16(a0, b0);
        sum0 = vmlal_n_s16(sum0, cb0, tap_vals[k]);

        const int diff1 = pixel_offset_diffs[k + 1];
        const int16x4_t a1 = vreinterpret_s16_u16(vld1_u16(base - diff1));
        const int16x4_t b1 = vreinterpret_s16_u16(vld1_u16(base + diff1));
        const int16x4_t cb1 = vadd_s16(a1, b1);
        sum1 = vmlal_n_s16(sum1, cb1, tap_vals[k + 1]);
      }
      if (k < num_sym_taps) {
        const int diff = pixel_offset_diffs[k];
        const int16x4_t a = vreinterpret_s16_u16(vld1_u16(base - diff));
        const int16x4_t b = vreinterpret_s16_u16(vld1_u16(base + diff));
        const int16x4_t cb = vadd_s16(a, b);
        sum0 = vmlal_n_s16(sum0, cb, tap_vals[k]);
      }
      int32x4_t sum = vaddq_s32(sum0, sum1);
      const int prec = filter_config->prec_bits;
      sum = round_power_of_two_signed_s32(sum, prec);
      store_clipped_u16_4(d + c, sum, bit_depth);
    }

    // Scalar tail, replicating av2_convolve_symmetric_highbd_c exactly.
    for (; c < block_col_end; ++c) {
      const int dgd_id = r * stride + c;
      int16_t compute_buffer[24];
      for (int k = 0; k < num_sym_taps; ++k) {
        compute_buffer[k] = (int16_t)dgd[dgd_id - pixel_offset_diffs[k]];
      }
      for (int k = 0; k < num_sym_taps; ++k) {
        compute_buffer[k] += (int16_t)dgd[dgd_id + pixel_offset_diffs[k]];
      }
      int32_t tmp = singleton_tap * dgd[dgd_id];
      for (int k = 0; k < num_sym_taps; ++k) {
        tmp += (int32_t)tap_vals[k] * compute_buffer[k];
      }
      tmp = ROUND_POWER_OF_TWO_SIGNED(tmp, filter_config->prec_bits);
      d[c] = (uint16_t)clip_pixel_highbd(tmp, bit_depth);
    }
  }
}

void av2_convolve_symmetric_dual_highbd_neon(
    const uint16_t *dgd, int dgd_stride, const uint16_t *dgd_dual,
    int dgd_dual_stride, const NonsepFilterConfig *filter_config,
    const int16_t *filter, uint16_t *dst, int dst_stride, int bit_depth,
    int block_row_begin, int block_row_end, int block_col_begin,
    int block_col_end) {
  assert(!filter_config->subtract_center);
  const int num_sym_taps = filter_config->num_pixels / 2;
  const int num_taps_dual = filter_config->num_pixels2 & ~1;
  int32_t singleton_tap = 1 << filter_config->prec_bits;
  if (filter_config->num_pixels % 2) {
    const int singleton_tap_index =
        filter_config->config[filter_config->num_pixels - 1][NONSEP_BUF_POS];
    singleton_tap += filter[singleton_tap_index];
  }

  assert(num_sym_taps <= 24);
  int pixel_offset_diffs[24];
  int16_t tap_vals[24];
  int n_primary = 0;
  for (int k = 0; k < num_sym_taps; ++k) {
    const int16_t tap =
        filter[filter_config->config[2 * k][NONSEP_BUF_POS]];
    if (tap == 0) continue;
    const int r = filter_config->config[2 * k][NONSEP_ROW_ID];
    const int c = filter_config->config[2 * k][NONSEP_COL_ID];
    pixel_offset_diffs[n_primary] = r * dgd_stride + c;
    tap_vals[n_primary] = tap;
    ++n_primary;
  }

  assert(num_taps_dual <= 24);
  int pixel_offset_diffs_dual[24];
  int16_t tap_vals_dual[24];
  int n_dual = 0;
  for (int k = 0; k < num_taps_dual; ++k) {
    const int16_t tap =
        filter[filter_config->config2[k][NONSEP_BUF_POS]];
    if (tap == 0) continue;
    const int r = filter_config->config2[k][NONSEP_ROW_ID];
    const int c = filter_config->config2[k][NONSEP_COL_ID];
    pixel_offset_diffs_dual[n_dual] = r * dgd_dual_stride + c;
    tap_vals_dual[n_dual] = tap;
    ++n_dual;
  }

  int32_t singleton_tap_dual = 0;
  if (filter_config->num_pixels2 % 2) {
    const int last_config = filter_config->num_pixels2 - 1;
    assert(filter_config->config2[last_config][NONSEP_ROW_ID] == 0 &&
           filter_config->config2[last_config][NONSEP_COL_ID] == 0);
    const int singleton_tap_index =
        filter_config->config2[last_config][NONSEP_BUF_POS];
    singleton_tap_dual += filter[singleton_tap_index];
  }

  const int32x4_t singleton = vdupq_n_s32(singleton_tap);
  const int32x4_t singleton_dual = vdupq_n_s32(singleton_tap_dual);
  const int prec = filter_config->prec_bits;

  for (int r = block_row_begin; r < block_row_end; ++r) {
    const uint16_t *src = dgd + r * dgd_stride;
    const uint16_t *src_dual = dgd_dual + r * dgd_dual_stride;
    uint16_t *d = dst + r * dst_stride;
    int c = block_col_begin;

    for (; c + 8 <= block_col_end; c += 8) {
      const uint16_t *base = src + c;
      const uint16_t *base_dual = src_dual + c;
      const int16x8_t center = vreinterpretq_s16_u16(vld1q_u16(base));
      const int16x8_t center_dual =
          vreinterpretq_s16_u16(vld1q_u16(base_dual));
      int32x4_t prim_lo =
          vmulq_s32(vmovl_s16(vget_low_s16(center)), singleton);
      int32x4_t prim_hi =
          vmulq_s32(vmovl_s16(vget_high_s16(center)), singleton);
      int32x4_t dual_lo =
          vmulq_s32(vmovl_s16(vget_low_s16(center_dual)), singleton_dual);
      int32x4_t dual_hi =
          vmulq_s32(vmovl_s16(vget_high_s16(center_dual)), singleton_dual);

      int k = 0;
      int m = 0;
      for (; k < n_primary && m < n_dual; ++k, ++m) {
        const int diff = pixel_offset_diffs[k];
        const int16x8_t a = vreinterpretq_s16_u16(vld1q_u16(base - diff));
        const int16x8_t b = vreinterpretq_s16_u16(vld1q_u16(base + diff));
        const int16x8_t cb = vaddq_s16(a, b);
        const int16_t tap = tap_vals[k];
        prim_lo = vmlal_n_s16(prim_lo, vget_low_s16(cb), tap);
        prim_hi = vmlal_n_s16(prim_hi, vget_high_s16(cb), tap);

        const int diff_d = pixel_offset_diffs_dual[m];
        const int16x8_t cb_d =
            vreinterpretq_s16_u16(vld1q_u16(base_dual + diff_d));
        const int16_t tap_d = tap_vals_dual[m];
        dual_lo = vmlal_n_s16(dual_lo, vget_low_s16(cb_d), tap_d);
        dual_hi = vmlal_n_s16(dual_hi, vget_high_s16(cb_d), tap_d);
      }
      for (; k < n_primary; ++k) {
        const int diff = pixel_offset_diffs[k];
        const int16x8_t a = vreinterpretq_s16_u16(vld1q_u16(base - diff));
        const int16x8_t b = vreinterpretq_s16_u16(vld1q_u16(base + diff));
        const int16x8_t cb = vaddq_s16(a, b);
        const int16_t tap = tap_vals[k];
        prim_lo = vmlal_n_s16(prim_lo, vget_low_s16(cb), tap);
        prim_hi = vmlal_n_s16(prim_hi, vget_high_s16(cb), tap);
      }
      for (; m < n_dual; ++m) {
        const int diff = pixel_offset_diffs_dual[m];
        const int16x8_t cb =
            vreinterpretq_s16_u16(vld1q_u16(base_dual + diff));
        const int16_t tap = tap_vals_dual[m];
        dual_lo = vmlal_n_s16(dual_lo, vget_low_s16(cb), tap);
        dual_hi = vmlal_n_s16(dual_hi, vget_high_s16(cb), tap);
      }
      int32x4_t sum_lo = vaddq_s32(prim_lo, dual_lo);
      int32x4_t sum_hi = vaddq_s32(prim_hi, dual_hi);
      sum_lo = round_power_of_two_signed_s32(sum_lo, prec);
      sum_hi = round_power_of_two_signed_s32(sum_hi, prec);
      store_clipped_u16(d + c, sum_lo, sum_hi, bit_depth);
    }

    for (; c + 4 <= block_col_end; c += 4) {
      const uint16_t *base = src + c;
      const uint16_t *base_dual = src_dual + c;
      const int16x4_t center = vreinterpret_s16_u16(vld1_u16(base));
      const int16x4_t center_dual =
          vreinterpret_s16_u16(vld1_u16(base_dual));
      int32x4_t prim = vmulq_s32(vmovl_s16(center), singleton);
      int32x4_t dual = vmulq_s32(vmovl_s16(center_dual), singleton_dual);

      int k = 0;
      int m = 0;
      for (; k < n_primary && m < n_dual; ++k, ++m) {
        const int diff = pixel_offset_diffs[k];
        const int16x4_t a = vreinterpret_s16_u16(vld1_u16(base - diff));
        const int16x4_t b = vreinterpret_s16_u16(vld1_u16(base + diff));
        const int16x4_t cb = vadd_s16(a, b);
        prim = vmlal_n_s16(prim, cb, tap_vals[k]);

        const int diff_d = pixel_offset_diffs_dual[m];
        const int16x4_t cb_d =
            vreinterpret_s16_u16(vld1_u16(base_dual + diff_d));
        dual = vmlal_n_s16(dual, cb_d, tap_vals_dual[m]);
      }
      for (; k < n_primary; ++k) {
        const int diff = pixel_offset_diffs[k];
        const int16x4_t a = vreinterpret_s16_u16(vld1_u16(base - diff));
        const int16x4_t b = vreinterpret_s16_u16(vld1_u16(base + diff));
        const int16x4_t cb = vadd_s16(a, b);
        prim = vmlal_n_s16(prim, cb, tap_vals[k]);
      }
      for (; m < n_dual; ++m) {
        const int diff = pixel_offset_diffs_dual[m];
        const int16x4_t cb =
            vreinterpret_s16_u16(vld1_u16(base_dual + diff));
        dual = vmlal_n_s16(dual, cb, tap_vals_dual[m]);
      }
      int32x4_t sum = vaddq_s32(prim, dual);
      sum = round_power_of_two_signed_s32(sum, prec);
      store_clipped_u16_4(d + c, sum, bit_depth);
    }

    for (; c < block_col_end; ++c) {
      const int dgd_id = r * dgd_stride + c;
      const int dgd_dual_id = r * dgd_dual_stride + c;
      int16_t compute_buffer[24];
      int16_t compute_buffer_dual[24];
      for (int k = 0; k < n_primary; ++k) {
        compute_buffer[k] = (int16_t)dgd[dgd_id - pixel_offset_diffs[k]];
      }
      for (int k = 0; k < n_primary; ++k) {
        compute_buffer[k] += (int16_t)dgd[dgd_id + pixel_offset_diffs[k]];
      }
      for (int k = 0; k < n_dual; ++k) {
        compute_buffer_dual[k] =
            (int16_t)dgd_dual[dgd_dual_id + pixel_offset_diffs_dual[k]];
      }
      int32_t tmp = singleton_tap * dgd[dgd_id];
      for (int k = 0; k < n_primary; ++k) {
        tmp += (int32_t)tap_vals[k] * compute_buffer[k];
      }
      tmp += singleton_tap_dual * dgd_dual[dgd_dual_id];
      for (int k = 0; k < n_dual; ++k) {
        tmp += (int32_t)tap_vals_dual[k] * compute_buffer_dual[k];
      }
      tmp = ROUND_POWER_OF_TWO_SIGNED(tmp, filter_config->prec_bits);
      d[c] = (uint16_t)clip_pixel_highbd(tmp, bit_depth);
    }
  }
}

// 8x8 block dispatcher: reuse the generic symmetric implementation.
void av2_convolve_symmetric_blk8x8_highbd_neon(
    const uint16_t *dgd, int stride, const NonsepFilterConfig *filter_config,
    const int16_t *filter, uint16_t *dst, int dst_stride, int bit_depth,
    int block_row_begin, int block_row_end, int block_col_begin,
    int block_col_end) {
  av2_convolve_symmetric_highbd(dgd, stride, filter_config, filter, dst,
                                dst_stride, bit_depth, block_row_begin,
                                block_row_end, block_col_begin, block_col_end);
}
