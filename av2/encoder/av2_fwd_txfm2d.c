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

#include <assert.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "config/avm_dsp_rtcd.h"
#include "config/av2_rtcd.h"

#include "avm_dsp/txfm_common.h"
#include "av2/common/enums.h"
#include "av2/common/av2_txfm.h"
#include "av2/encoder/hybrid_fwd_txfm.h"

#if defined(__ARM_NEON)
// Packed forward secondary kernels for arm64. For each panel of eight output
// rows, entries are ordered by input coordinate and hold the eight int32
// weights for that input contiguously. The height-20 class (IST_8x8_HEIGHT_RED
// / IST_ADST_NZ_CNT) uses two eight-row panels plus a four-row final panel;
// height 32 uses four eight-row panels.
static int32_t stx_pack4[IST_4x4_SET_SIZE][STX_TYPES - 1][IST_4x4_WIDTH][8]
    __attribute__((aligned(32)));
static int32_t stx_pack8_20a[IST_8x8_SET_SIZE][STX_TYPES - 1][2][IST_8x8_WIDTH][8]
    __attribute__((aligned(32)));
static int32_t stx_pack8_20b[IST_8x8_SET_SIZE][STX_TYPES - 1][IST_8x8_WIDTH][4]
    __attribute__((aligned(16)));
static int32_t stx_pack8_32[IST_8x8_SET_SIZE][STX_TYPES - 1][4][IST_8x8_WIDTH][8]
    __attribute__((aligned(32)));

void av2_init_stxfm_packed(void) {
  const int type_max = STX_TYPES - 1;
  for (int set = 0; set < IST_4x4_SET_SIZE; set++) {
    for (int type = 0; type < type_max; type++) {
      const int16_t (*k)[IST_4x4_WIDTH] = ist_4x4_kernel[set][type];
      for (int j = 0; j < IST_4x4_HEIGHT; j++) {
        for (int i = 0; i < IST_4x4_WIDTH; i++) {
          stx_pack4[set][type][i][j] = (int32_t)k[j][i];
        }
      }
    }
  }
  for (int set = 0; set < IST_8x8_SET_SIZE; set++) {
    for (int type = 0; type < type_max; type++) {
      const int16_t (*k)[IST_8x8_WIDTH] = ist_8x8_kernel[set][type];
      for (int j = 0; j < IST_8x8_HEIGHT_MAX; j++) {
        const int panel = j >> 3;
        const int lane = j & 7;
        for (int i = 0; i < IST_8x8_WIDTH; i++) {
          stx_pack8_32[set][type][panel][i][lane] = (int32_t)k[j][i];
          if (j < 16) {
            stx_pack8_20a[set][type][panel][i][lane] = (int32_t)k[j][i];
          } else if (j < IST_8x8_HEIGHT_RED) {
            stx_pack8_20b[set][type][i][j - 16] = (int32_t)k[j][i];
          }
        }
      }
    }
  }
}

static INLINE int32x4_t stx_round_clamp(int32x4_t v, int32x4_t vround,
                                        int32x4_t vshift, int32x4_t vmax,
                                        int32x4_t vmin) {
  int32x4_t r = vshlq_s32(vaddq_s32(vabsq_s32(v), vround), vshift);
  r = vbslq_s32(vcltq_s32(v, vdupq_n_s32(0)), vnegq_s32(r), r);
  return vmaxq_s32(vminq_s32(r, vmax), vmin);
}

static INLINE uint64_t stx_panel8_neon(const tran_low_t *src,
                                       const int32_t *pack, tran_low_t *out,
                                       int width, int shift, int bd,
                                       int need_energy) {
  int32x4_t lo = vdupq_n_s32(0);
  int32x4_t hi = vdupq_n_s32(0);
  for (int i = 0; i < width; i++) {
    const int32x4_t sv = vdupq_n_s32(src[i]);
    lo = vmlaq_s32(lo, vld1q_s32(pack + i * 8), sv);
    hi = vmlaq_s32(hi, vld1q_s32(pack + i * 8 + 4), sv);
  }
  const int max_value = (1 << (8 + bd - 1)) - 1;
  const int min_value = -(1 << (8 + bd - 1));
  const int32x4_t vmax = vdupq_n_s32(max_value);
  const int32x4_t vmin = vdupq_n_s32(min_value);
  const int32x4_t vround = vdupq_n_s32(1 << (shift - 1));
  const int32x4_t vshift = vdupq_n_s32(-shift);
  lo = stx_round_clamp(lo, vround, vshift, vmax, vmin);
  hi = stx_round_clamp(hi, vround, vshift, vmax, vmin);
  vst1q_s32(out, lo);
  vst1q_s32(out + 4, hi);
  if (!need_energy) return 0;
  int64x2_t sq = vdupq_n_s64(0);
  sq = vmlal_s32(sq, vget_low_s32(lo), vget_low_s32(lo));
  sq = vmlal_s32(sq, vget_high_s32(lo), vget_high_s32(lo));
  sq = vmlal_s32(sq, vget_low_s32(hi), vget_low_s32(hi));
  sq = vmlal_s32(sq, vget_high_s32(hi), vget_high_s32(hi));
  return (uint64_t)(vgetq_lane_s64(sq, 0) + vgetq_lane_s64(sq, 1));
}

static INLINE uint64_t stx_panel4_neon(const tran_low_t *src,
                                       const int32_t *pack, tran_low_t *out,
                                       int width, int shift, int bd,
                                       int need_energy) {
  int32x4_t acc = vdupq_n_s32(0);
  for (int i = 0; i < width; i++) {
    acc = vmlaq_s32(acc, vld1q_s32(pack + i * 4), vdupq_n_s32(src[i]));
  }
  const int max_value = (1 << (8 + bd - 1)) - 1;
  const int min_value = -(1 << (8 + bd - 1));
  const int32x4_t vmax = vdupq_n_s32(max_value);
  const int32x4_t vmin = vdupq_n_s32(min_value);
  const int32x4_t vround = vdupq_n_s32(1 << (shift - 1));
  const int32x4_t vshift = vdupq_n_s32(-shift);
  acc = stx_round_clamp(acc, vround, vshift, vmax, vmin);
  vst1q_s32(out, acc);
  if (!need_energy) return 0;
  int64x2_t sq = vdupq_n_s64(0);
  sq = vmlal_s32(sq, vget_low_s32(acc), vget_low_s32(acc));
  sq = vmlal_s32(sq, vget_high_s32(acc), vget_high_s32(acc));
  return (uint64_t)(vgetq_lane_s64(sq, 0) + vgetq_lane_s64(sq, 1));
}

uint64_t fwd_stxfm_c_energy(tran_low_t *src, tran_low_t *dst,
                            const PREDICTION_MODE mode, const uint8_t stx_idx,
                            const int size, const int bd) {
  assert(stx_idx < STX_TYPES - 1);
  const int shift = 7;
  uint64_t energy = 0;
  if (size == 0) {
    energy = stx_panel8_neon(src, &stx_pack4[mode][stx_idx][0][0], dst,
                             IST_4x4_WIDTH, shift, bd, 1);
  } else if (size == 1 || size == 3) {
    energy += stx_panel8_neon(src, &stx_pack8_20a[mode][stx_idx][0][0][0],
                              dst, IST_8x8_WIDTH, shift, bd, 1);
    energy += stx_panel8_neon(src, &stx_pack8_20a[mode][stx_idx][1][0][0],
                              dst + 8, IST_8x8_WIDTH, shift, bd, 1);
    energy += stx_panel4_neon(src, &stx_pack8_20b[mode][stx_idx][0][0],
                              dst + 16, IST_8x8_WIDTH, shift, bd, 1);
  } else {
    for (int panel = 0; panel < 4; panel++) {
      energy += stx_panel8_neon(src, &stx_pack8_32[mode][stx_idx][panel][0][0],
                                dst + panel * 8, IST_8x8_WIDTH, shift, bd, 1);
    }
  }
  return energy;
}
#else
void av2_init_stxfm_packed(void) {}
#endif

void fwd_stxfm_c(tran_low_t *src, tran_low_t *dst, const PREDICTION_MODE mode,
                 const uint8_t stx_idx, const int size, const int bd) {
  assert(stx_idx < STX_TYPES - 1);
  const int16_t *kernel = (size == 0) ? ist_4x4_kernel[mode][stx_idx][0]
                                      : ist_8x8_kernel[mode][stx_idx][0];
  int *out = dst;
  const int shift = 7;

  int reduced_width, reduced_height;
  if (size == 0) {
    reduced_height = IST_4x4_HEIGHT;
    reduced_width = IST_4x4_WIDTH;
  } else {
    reduced_height = (size == 1)
                         ? IST_8x8_HEIGHT_RED
                         : ((size == 3) ? IST_ADST_NZ_CNT : IST_8x8_HEIGHT);
    reduced_width = IST_8x8_WIDTH;
  }
#if defined(__ARM_NEON)
  (void)kernel;
  (void)reduced_height;
  if (size == 0) {
    stx_panel8_neon(src, &stx_pack4[mode][stx_idx][0][0], dst, reduced_width,
                    shift, bd, 0);
  } else if (size == 1 || size == 3) {
    stx_panel8_neon(src, &stx_pack8_20a[mode][stx_idx][0][0][0], dst,
                    reduced_width, shift, bd, 0);
    stx_panel8_neon(src, &stx_pack8_20a[mode][stx_idx][1][0][0], dst + 8,
                    reduced_width, shift, bd, 0);
    stx_panel4_neon(src, &stx_pack8_20b[mode][stx_idx][0][0], dst + 16,
                    reduced_width, shift, bd, 0);
  } else {
    for (int panel = 0; panel < 4; panel++) {
      stx_panel8_neon(src, &stx_pack8_32[mode][stx_idx][panel][0][0],
                      dst + panel * 8, reduced_width, shift, bd, 0);
    }
  }
  return;
#endif
  // Each dot product keeps the original left-to-right accumulation order and
  // Each dot product keeps the original left-to-right accumulation order and
  // 32-bit accumulator width (the scalar and x86 SIMD kernels also accumulate
  // in 32 bits). Process eight kernel rows per source pass to share source
  // loads and expose independent dependency chains; 20 rows use an 8-row pass
  // plus a 4-row tail.
  int j = 0;
  for (; j + 8 <= reduced_height; j += 8) {
    const int16_t *k0 = kernel;
    const int16_t *k1 = kernel + reduced_width;
    const int16_t *k2 = kernel + 2 * reduced_width;
    const int16_t *k3 = kernel + 3 * reduced_width;
    const int16_t *k4 = kernel + 4 * reduced_width;
    const int16_t *k5 = kernel + 5 * reduced_width;
    const int16_t *k6 = kernel + 6 * reduced_width;
    const int16_t *k7 = kernel + 7 * reduced_width;
    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int32_t c4 = 0, c5 = 0, c6 = 0, c7 = 0;
    for (int i = 0; i < reduced_width; i++) {
      const int32_t s = src[i];
      c0 += s * k0[i];
      c1 += s * k1[i];
      c2 += s * k2[i];
      c3 += s * k3[i];
      c4 += s * k4[i];
      c5 += s * k5[i];
      c6 += s * k6[i];
      c7 += s * k7[i];
    }
    out[0] = clamp_value(ROUND_POWER_OF_TWO_SIGNED(c0, shift), 8 + bd);
    out[1] = clamp_value(ROUND_POWER_OF_TWO_SIGNED(c1, shift), 8 + bd);
    out[2] = clamp_value(ROUND_POWER_OF_TWO_SIGNED(c2, shift), 8 + bd);
    out[3] = clamp_value(ROUND_POWER_OF_TWO_SIGNED(c3, shift), 8 + bd);
    out[4] = clamp_value(ROUND_POWER_OF_TWO_SIGNED(c4, shift), 8 + bd);
    out[5] = clamp_value(ROUND_POWER_OF_TWO_SIGNED(c5, shift), 8 + bd);
    out[6] = clamp_value(ROUND_POWER_OF_TWO_SIGNED(c6, shift), 8 + bd);
    out[7] = clamp_value(ROUND_POWER_OF_TWO_SIGNED(c7, shift), 8 + bd);
    out += 8;
    kernel += 8 * reduced_width;
  }
  for (; j < reduced_height; j += 4) {
    const int16_t *k0 = kernel;
    const int16_t *k1 = kernel + reduced_width;
    const int16_t *k2 = kernel + 2 * reduced_width;
    const int16_t *k3 = kernel + 3 * reduced_width;
    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int i = 0; i < reduced_width; i++) {
      const int32_t s = src[i];
      c0 += s * k0[i];
      c1 += s * k1[i];
      c2 += s * k2[i];
      c3 += s * k3[i];
    }
    out[0] = clamp_value(ROUND_POWER_OF_TWO_SIGNED(c0, shift), 8 + bd);
    out[1] = clamp_value(ROUND_POWER_OF_TWO_SIGNED(c1, shift), 8 + bd);
    out[2] = clamp_value(ROUND_POWER_OF_TWO_SIGNED(c2, shift), 8 + bd);
    out[3] = clamp_value(ROUND_POWER_OF_TWO_SIGNED(c3, shift), 8 + bd);
    out += 4;
    kernel += 4 * reduced_width;
  }
}
