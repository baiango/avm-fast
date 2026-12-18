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

#include "config/av2_rtcd.h"

void calc_wienerns_ds_luma_420_neon(const uint16_t *src, int src_stride,
                                    uint16_t *const dst, int dst_stride,
                                    int ds_type, int height_uv, int width_uv,
                                    int ss_x, int ss_y, int col_start) {
  assert(ss_x == 1 && ss_y == 1);
  if (ds_type == 1) {
    for (int r = 0; r < height_uv; ++r) {
      const uint16_t *row0 = src + 2 * r * src_stride;
      const uint16_t *row1 = src + (2 * r + 1) * src_stride;
      uint16_t *dst_row = dst + r * dst_stride;
      int c = col_start;
      for (; c + 8 <= width_uv; c += 8) {
        uint16x8x2_t a = vld2q_u16(row0 + 2 * c);
        uint16x8x2_t b = vld2q_u16(row1 + 2 * c);
        uint16x8_t avg = vshrq_n_u16(vaddq_u16(a.val[0], b.val[0]), 1);
        vst1q_u16(dst_row + c, avg);
      }
      for (; c < width_uv; ++c) {
        dst_row[c] = (row0[2 * c] + row1[2 * c]) >> 1;
      }
    }
  } else if (ds_type == 2) {
    const int row_mul = 1 + ss_y;
    const int col_mul = 1 + ss_x;
    for (int r = 0; r < height_uv; ++r) {
      const uint16_t *row0 = src + row_mul * r * src_stride;
      uint16_t *dst_row = dst + r * dst_stride;
      int c = col_start;
      for (; c + 8 <= width_uv; c += 8) {
        uint16x8x2_t a = vld2q_u16(row0 + col_mul * c);
        vst1q_u16(dst_row + c, a.val[0]);
      }
      for (; c < width_uv; ++c) {
        dst_row[c] = row0[col_mul * c];
      }
    }
  } else {
    for (int r = 0; r < height_uv; ++r) {
      const uint16_t *row0 = src + 2 * r * src_stride;
      const uint16_t *row1 = src + (2 * r + 1) * src_stride;
      uint16_t *dst_row = dst + r * dst_stride;
      int c = col_start;
      for (; c + 8 <= width_uv; c += 8) {
        // Four samples are summed per output; for <= 12-bit input the
        // halfword pairwise sums stay below 2^16.
        const uint16x8_t r0a = vld1q_u16(row0 + 2 * c);
        const uint16x8_t r0b = vld1q_u16(row0 + 2 * c + 8);
        const uint16x8_t r1a = vld1q_u16(row1 + 2 * c);
        const uint16x8_t r1b = vld1q_u16(row1 + 2 * c + 8);
        const uint16x8_t p0 = vpaddq_u16(r0a, r0b);
        const uint16x8_t p1 = vpaddq_u16(r1a, r1b);
        const uint16x8_t sum = vaddq_u16(p0, p1);
        vst1q_u16(dst_row + c, vshrq_n_u16(sum, 2));
      }
      for (; c < width_uv; ++c) {
        dst_row[c] = (row0[2 * c] + row0[2 * c + 1] + row1[2 * c] +
                      row1[2 * c + 1]) >>
                     2;
      }
    }
  }
}
