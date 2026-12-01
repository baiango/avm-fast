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

#include "av2/common/blockd.h"
#include "av2/common/enums.h"

// ---------------------------------------------------------------------------
// MHCCP chroma reference fetch: a row-wise copy of the (clipped) reference
// region, with a one-sample horizontal shift on column 0 when the left edge is
// a superblock boundary and a per-row vertical offset.
// ---------------------------------------------------------------------------

void av2_mhccp_implicit_fetch_neighbor_chroma_neon(
    const uint16_t *input, int input_stride, TX_SIZE tx_size, int above_lines,
    int left_lines, int is_top_sb_boundary, int ref_width, int ref_height,
    uint16_t *output_q3) {
  const int width = tx_size_wide[tx_size];
  const int height = tx_size_high[tx_size];
  const int output_stride = CFL_BUF_LINE * 2;
  if (!(above_lines || left_lines)) return;

  for (int h = 0; h < ref_height; ++h) {
    int wlim = ref_width;
    if (h >= above_lines) {
      wlim = (h >= above_lines + height) ? left_lines : left_lines + width;
      if (wlim > ref_width) wlim = ref_width;
    }
    if (wlim > 0) {
      int ref_h_offset = 0;
      if (above_lines == (LINE_NUM + 1)) {
        if (is_top_sb_boundary && (h < above_lines)) {
          ref_h_offset = (LINE_NUM + 1) - (h + 1);
        } else if (h == 0) {
          ref_h_offset = 1;
        }
      }
      const int ref_w_offset = (left_lines == (LINE_NUM + 1)) ? 1 : 0;
      const uint16_t *const src = input + ref_h_offset * input_stride;
      if (ref_w_offset) {
        output_q3[0] = src[1];
        int w = 1;
        for (; w + 8 <= wlim; w += 8)
          vst1q_u16(output_q3 + w, vld1q_u16(src + w));
        for (; w < wlim; ++w) output_q3[w] = src[w];
      } else {
        int w = 0;
        for (; w + 8 <= wlim; w += 8)
          vst1q_u16(output_q3 + w, vld1q_u16(src + w));
        for (; w < wlim; ++w) output_q3[w] = src[w];
      }
    }
    output_q3 += output_stride;
    input += input_stride;
  }
}

// ---------------------------------------------------------------------------
// MHCCP 4:2:0 luma reference fetch: a 2x2 decimation with one of three
// down-sampling filters.  All three are separable into a horizontal 3-tap on
// the current row plus a contribution from the row below, and every
// intermediate stays below 32760, so the whole thing runs in 16 bits.
// ---------------------------------------------------------------------------

void av2_mhccp_implicit_fetch_neighbor_luma_420_neon(
    const uint16_t *input, int input_stride, int above_lines, int left_lines,
    int is_top_sb_boundary, int ref_width, int ref_height, int sub_y,
    uint8_t cfl_ds_filter_index, int width, int height, uint16_t *output_q3,
    int output_stride) {
  const int is_top = above_lines == ((LINE_NUM + 1) << sub_y);
  for (int h = 0; h < ref_height; h += 2) {
    int wlim = ref_width;
    if (h >= above_lines) {
      wlim = (h >= above_lines + height) ? left_lines : left_lines + width;
      if (wlim > ref_width) wlim = ref_width;
    }
    const int n = (wlim + 1) >> 1;  // output samples on this row
    if (n > 0) {
      int ref_h_t_off = 0, ref_h_c_off = 0, ref_h_b_off = 0;
      if (is_top) {
        if (is_top_sb_boundary && (h < above_lines)) {
          ref_h_t_off = h != 0 ? above_lines - h : above_lines - (h + 1);
          ref_h_c_off = above_lines - (h + 1);
          ref_h_b_off = above_lines - (h + 2);
        }
      }
      const uint16_t *const cur = input + ref_h_c_off * input_stride;
      const uint16_t *const bot = input + input_stride + ref_h_b_off * input_stride;
      const uint16_t *const top =
          (h != 0 ? input - input_stride : input) + ref_h_t_off * input_stride;

      int k = 0;
      for (; k + 8 <= n; k += 8) {
        const int w0 = 2 * k;
        const uint16x8x2_t cv = vld2q_u16(cur + w0);
        const uint16x8x2_t bv = vld2q_u16(bot + w0);
        // in[w-1] with the w == 0 tap clamped to in[0].
        uint16x8_t cprev, bprev;
        if (w0 == 0) {
          // Lane 0 repeats in[0]; lanes 1.. are the previous odd sample.
          cprev = vextq_u16(vdupq_n_u16(0), cv.val[1], 7);
          cprev = vsetq_lane_u16(vgetq_lane_u16(cv.val[0], 0), cprev, 0);
          bprev = vextq_u16(vdupq_n_u16(0), bv.val[1], 7);
          bprev = vsetq_lane_u16(vgetq_lane_u16(bv.val[0], 0), bprev, 0);
        } else {
          cprev = vextq_u16(vdupq_n_u16(cur[w0 - 1]), cv.val[1], 7);
          bprev = vextq_u16(vdupq_n_u16(bot[w0 - 1]), bv.val[1], 7);
        }
        uint16x8_t out;
        if (cfl_ds_filter_index == 1) {
          uint16x8_t c = vaddq_u16(vaddq_u16(cprev, cv.val[1]),
                                   vshlq_n_u16(cv.val[0], 1));
          uint16x8_t b = vaddq_u16(vaddq_u16(bprev, bv.val[1]),
                                   vshlq_n_u16(bv.val[0], 1));
          out = vaddq_u16(c, b);
        } else if (cfl_ds_filter_index == 2) {
          uint16x8_t c = vaddq_u16(vaddq_u16(cprev, cv.val[1]),
                                   vshlq_n_u16(cv.val[0], 2));
          const uint16x8x2_t tv = vld2q_u16(top + w0);
          out = vaddq_u16(vaddq_u16(c, bv.val[0]), tv.val[0]);
        } else {
          out = vshlq_n_u16(vaddq_u16(vaddq_u16(cv.val[0], cv.val[1]),
                                      vaddq_u16(bv.val[0], bv.val[1])),
                            1);
        }
        vst1q_u16(output_q3 + k, out);
      }
      for (; k < n; ++k) {
        const int w = 2 * k;
        const int cp = (w == 0) ? cur[0] : cur[w - 1];
        const int bp = (w == 0) ? bot[0] : bot[w - 1];
        int v;
        if (cfl_ds_filter_index == 1) {
          v = cp + 2 * cur[w] + cur[w + 1] + bp + 2 * bot[w] + bot[w + 1];
        } else if (cfl_ds_filter_index == 2) {
          v = cp + 4 * cur[w] + cur[w + 1] + top[w] + bot[w];
        } else {
          v = (cur[w] + cur[w + 1] + bot[w] + bot[w + 1]) << 1;
        }
        output_q3[k] = (uint16_t)v;
      }
    }
    output_q3 += output_stride;
    input += (input_stride << 1);
  }
}
