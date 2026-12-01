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

#include "avm_dsp/avm_dsp_common.h"
#include "av2/common/intra_matrix.h"

// ---------------------------------------------------------------------------
// DIP matrix multiplication: 11-element feature vector times a 64x16 matrix.
// ---------------------------------------------------------------------------

void av2_dip_matrix_multiplication_neon(const uint16_t *A, const uint16_t *B,
                                        uint16_t *C, int bd) {
  // B has DIP_FEATURES (11) live entries; the matrix rows use DIP_COLS (16)
  // columns, the last five of which are zero.  Read B through a zero-padded
  // local copy so the 16-wide loads never leave the caller's array, and so a
  // non-zero tail of B can never leak into the dot product.
  uint16_t b_pad[DIP_COLS] = { 0 };
  int sum = 0;
  for (int j = 0; j < DIP_FEATURES; ++j) {
    b_pad[j] = B[j];
    sum += B[j];
  }

  const uint16x8_t b0 = vld1q_u16(b_pad);
  const uint16x8_t b1 = vld1q_u16(b_pad + 8);

  const int32x4_t scale = vdupq_n_s32(DIP_SCALE);
  const int32x4_t neg_sum = vdupq_n_s32(-sum);
  const int32x4_t zero = vdupq_n_s32(0);
  const int32x4_t maxval = vdupq_n_s32((1 << bd) - 1);

  for (int i = 0; i < DIP_ROWS; i += 4) {
    // Four independent 32-bit accumulators, one per matrix row.
    uint32x4_t acc[4];
    for (int r = 0; r < 4; ++r) {
      const uint16_t *row = &A[(i + r) * DIP_COLS];
      const uint16x8_t a0 = vld1q_u16(row);
      const uint16x8_t a1 = vld1q_u16(row + 8);
      uint32x4_t t = vmull_u16(vget_low_u16(a0), vget_low_u16(b0));
      t = vmlal_high_u16(t, a0, b0);
      t = vmlal_u16(t, vget_low_u16(a1), vget_low_u16(b1));
      acc[r] = t;
    }

    // [d0,d1,d2,d3] = the four row dot products.
    const uint32x4_t h01 = vpaddq_u32(acc[0], acc[1]);
    const uint32x4_t h23 = vpaddq_u32(acc[2], acc[3]);
    const uint32x4_t dot = vpaddq_u32(h01, h23);

    // ((DIP_SCALE * dot + DIP_OFFSET) >> DIP_BITS) - sum
    int32x4_t v = vmulq_s32(vreinterpretq_s32_u32(dot), scale);
    v = vrshrq_n_s32(v, DIP_BITS);
    v = vaddq_s32(v, neg_sum);
    v = vmaxq_s32(v, zero);
    v = vminq_s32(v, maxval);
    vst1_u16(&C[i], vreinterpret_u16_s16(vmovn_s32(v)));
  }
}

// ---------------------------------------------------------------------------
// DIP resample: upsample or decimate the 8x8 prediction block to the transform
// block size, horizontally then vertically.
// ---------------------------------------------------------------------------

// dst[x] = (p0[x] * w0 + p1[x] * w1) >> upy_log2 for a full row.
// w0 + w1 <= 8 and the samples are <= 12 bits, so the intermediate is at most
// 4095 * 8 = 32760 and stays inside 16 bits.
static inline void resample_vert_blend_4(uint16_t *dst, const uint16_t *p0,
                                         const uint16_t *p1, uint16_t w0,
                                         uint16_t w1, int16x4_t neg_shift) {
  uint16x4_t s = vmul_n_u16(vld1_u16(p0), w0);
  s = vmla_n_u16(s, vld1_u16(p1), w1);
  vst1_u16(dst, vshl_u16(s, neg_shift));
}

static inline void resample_vert_blend_8(uint16_t *dst, const uint16_t *p0,
                                         const uint16_t *p1, uint16_t w0,
                                         uint16_t w1, int16x8_t neg_shift) {
  uint16x8_t s = vmulq_n_u16(vld1q_u16(p0), w0);
  s = vmlaq_n_u16(s, vld1q_u16(p1), w1);
  vst1q_u16(dst, vshlq_u16(s, neg_shift));
}

static inline void resample_vert_blend(uint16_t *dst, const uint16_t *p0,
                                       const uint16_t *p1, int w, uint16_t w0,
                                       uint16_t w1, int upy_log2) {
  const int16x8_t neg_shift8 = vdupq_n_s16((int16_t)-upy_log2);
  if (w == 4) {
    resample_vert_blend_4(dst, p0, p1, w0, w1,
                          vdup_n_s16((int16_t)-upy_log2));
    return;
  }
  int x = 0;
  for (; x + 8 <= w; x += 8) {
    resample_vert_blend_8(dst + x, p0 + x, p1 + x, w0, w1, neg_shift8);
  }
  if (x < w) {
    // Widths used by the encoder are 4/8/16/32/64, so this is defensive only.
    for (; x < w; ++x) {
      dst[x] = (uint16_t)((p0[x] * w0 + p1[x] * w1) >> upy_log2);
    }
  }
}

// Broadcast each up-sampling group's rightmost sample across the group, so the
// horizontal blend can be evaluated eight lanes at a time.  Groups are 8, 4 or
// 2 samples wide, and a chunk is always eight samples.
static inline uint16x8_t resample_bcast_group(const uint16x8_t v, int mx) {
  if (mx == 8) return vdupq_laneq_u16(v, 7);
  if (mx == 4) {
    return vcombine_u16(vdup_lane_u16(vget_low_u16(v), 3),
                        vdup_lane_u16(vget_high_u16(v), 3));
  }
  // mx == 2: vtrn(dv) keeps the odd lanes duplicated.
  return vtrnq_u16(v, v).val[1];
}

// dst[x] = (prev_group_last * (mx - k) + this_group_last * k) >> upx_log2,
// k = 1..mx within each group.  Lane mx-1 is the group's own corner sample, so
// the chunk may be stored in full without disturbing the copy stage's values.
static inline void resample_horiz_row(uint16_t *row, int bw, int mx,
                                      uint16_t first_prev, int16x8_t neg_shift) {
  assert(bw % 8 == 0);
  const uint16_t w1_tab[3][8] = {
    { 1, 2, 3, 4, 5, 6, 7, 8 },  // mx == 8
    { 1, 2, 3, 4, 1, 2, 3, 4 },  // mx == 4
    { 1, 2, 1, 2, 1, 2, 1, 2 },  // mx == 2
  };
  const int idx = (mx == 8) ? 0 : (mx == 4) ? 1 : 2;
  const uint16x8_t w1 = vld1q_u16(w1_tab[idx]);
  const uint16x8_t w0 = vsubq_u16(vdupq_n_u16((uint16_t)mx), w1);
  uint16x8_t bb = vdupq_n_u16(first_prev);
  const int shift = 8 - mx;
  for (int x = 0; x < bw; x += 8) {
    const uint16x8_t cur = vld1q_u16(row + x);
    const uint16x8_t a = resample_bcast_group(cur, mx);
    // Shift the broadcast previous-group value in below this chunk's groups.
    const uint16x8_t b = (shift == 0)   ? bb
                         : (shift == 4) ? vextq_u16(bb, a, 4)
                                        : vextq_u16(bb, a, 6);
    uint16x8_t r = vmulq_u16(b, w0);
    r = vmlaq_u16(r, a, w1);
    vst1q_u16(row + x, vshlq_u16(r, neg_shift));
    bb = vdupq_laneq_u16(a, 7);
  }
}

void resample_output_neon(uint16_t *dst, int dst_stride,
                          const uint16_t *above_row, const uint16_t *left_col,
                          uint16_t *ml_output, int bw_log2, int bh_log2,
                          int transpose) {
  const int pred_x = 8;
  const int pred_y = 8;
  int upx_log2 = bw_log2 - 3;
  int upy_log2 = bh_log2 - 3;
  int downx_log2 = 0;
  int downy_log2 = 0;
  if (upx_log2 < 0) {
    downx_log2 = -upx_log2;
    upx_log2 = 0;
  }
  if (upy_log2 < 0) {
    downy_log2 = -upy_log2;
    upy_log2 = 0;
  }
  const int mx = 1 << upx_log2;
  const int my = 1 << upy_log2;
  const int downx = 1 << downx_log2;
  const int downy = 1 << downy_log2;
  const int bw = 1 << bw_log2;
  const int bx = pred_x >> downx_log2;
  const int by = pred_y >> downy_log2;

  // Copy ml_output[] into dst[] (one sample per source group, at the group's
  // last column and row).
  for (int i = 0; i < by; i++) {
    const int y = i * my + (my - 1);
    for (int j = 0; j < bx; j++) {
      const int x = j * mx + (mx - 1);
      const int i1 = i * downy;
      const int j1 = j * downx;
      const int ii = transpose ? j1 : i1;
      const int jj = transpose ? i1 : j1;
      dst[y * dst_stride + x] = ml_output[ii * pred_x + jj];
    }
  }

  // Interpolate horizontally.
  if (mx > 1) {
    const int16x8_t neg_shift = vdupq_n_s16((int16_t)-upx_log2);
    for (int i = 0; i < by; i++) {
      const int y = i * my + (my - 1);
      resample_horiz_row(&dst[y * dst_stride], bw, mx, left_col[y], neg_shift);
    }
  }

  // Interpolate vertically, one destination row at a time.
  for (int i = 0; i < by; i++) {
    const int y = i * my;
    const uint16_t *p0_row = (y == 0) ? above_row : &dst[(y - 1) * dst_stride];
    const uint16_t *p1_row = &dst[(y + my - 1) * dst_stride];
    for (int k = 0; k < my - 1; k++) {
      const int k1 = k + 1;
      resample_vert_blend(&dst[(y + k) * dst_stride], p0_row, p1_row, bw,
                          (uint16_t)(my - k1), (uint16_t)k1, upy_log2);
    }
  }
}
