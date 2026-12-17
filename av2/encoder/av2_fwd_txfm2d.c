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

#include "config/avm_dsp_rtcd.h"
#include "config/av2_rtcd.h"

#include "avm_dsp/txfm_common.h"
#include "av2/common/enums.h"
#include "av2/common/av2_txfm.h"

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
