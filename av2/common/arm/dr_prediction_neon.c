/*
 * Copyright (c) 2026, Alliance for Open Media. All Rights Reserved.
 *
 * Use of this source code is governed by a BSD-style license
 * that can be found in the LICENSE file in the root of the source
 * tree. An additional intellectual property rights grant can be found
 * in the file PATENTS. All contributing project authors may
 * be found in the AUTHORS file in the root of the source tree.
 */

#include <arm_neon.h>
#include <assert.h>

#include "config/av2_rtcd.h"

#include "avm/avm_integer.h"
#include "avm_ports/mem.h"
#include "avm_dsp/avm_dsp_common.h"
#include "av2/common/reconintra.h"

// Directional intra prediction with the 4-tap interpolation filter (IDIF).
//
// The C reference evaluates, for every output pixel,
//   val = f0 * ref[-1] + f1 * ref[0] + f2 * ref[1] + f3 * ref[2]
//   dst = clip_pixel_highbd(ROUND_POWER_OF_TWO(val, POWER_DR_INTERP_FILTER), bd)
// with a per-row (z1, z2-above), per-column (z3) or per-pixel (z2-left) filter
// phase. The NEON code below reproduces this bit-exactly using 32-bit
// accumulators (the 16-bit products can exceed int16 range for bd == 8 since
// the positive filter taps sum to up to 152).

#define DR_FRAC_BITS 6

static INLINE int dr_filter4(const uint16_t *ref, int shift) {
  return av2_dr_interp_filter[shift][0] * ref[0] +
         av2_dr_interp_filter[shift][1] * ref[1] +
         av2_dr_interp_filter[shift][2] * ref[2] +
         av2_dr_interp_filter[shift][3] * ref[3];
}

static INLINE int dr_clip_round(int val, int bd) {
  return clip_pixel_highbd(
      ROUND_POWER_OF_TWO(val, POWER_DR_INTERP_FILTER), bd);
}

// Filter 8 consecutive output pixels sharing the same filter phase.
static INLINE uint16x8_t dr_filter8_q(const uint16x8_t r[4],
                                      const int16x4_t f[4],
                                      const int32x4_t vmax) {
  const int16x8_t a0 = vreinterpretq_s16_u16(r[0]);
  const int16x8_t a1 = vreinterpretq_s16_u16(r[1]);
  const int16x8_t a2 = vreinterpretq_s16_u16(r[2]);
  const int16x8_t a3 = vreinterpretq_s16_u16(r[3]);
  int32x4_t lo = vmull_s16(vget_low_s16(a0), f[0]);
  int32x4_t hi = vmull_s16(vget_high_s16(a0), f[0]);
  lo = vmlal_s16(lo, vget_low_s16(a1), f[1]);
  hi = vmlal_s16(hi, vget_high_s16(a1), f[1]);
  lo = vmlal_s16(lo, vget_low_s16(a2), f[2]);
  hi = vmlal_s16(hi, vget_high_s16(a2), f[2]);
  lo = vmlal_s16(lo, vget_low_s16(a3), f[3]);
  hi = vmlal_s16(hi, vget_high_s16(a3), f[3]);
  lo = vrshrq_n_s32(lo, POWER_DR_INTERP_FILTER);
  hi = vrshrq_n_s32(hi, POWER_DR_INTERP_FILTER);
  lo = vminq_s32(vmaxq_s32(lo, vdupq_n_s32(0)), vmax);
  hi = vminq_s32(vmaxq_s32(hi, vdupq_n_s32(0)), vmax);
  return vreinterpretq_u16_s16(
      vcombine_s16(vmovn_s32(lo), vmovn_s32(hi)));
}

static INLINE void dr_load_coefs(int shift, int16x4_t f[4]) {
  f[0] = vdup_n_s16(av2_dr_interp_filter[shift][0]);
  f[1] = vdup_n_s16(av2_dr_interp_filter[shift][1]);
  f[2] = vdup_n_s16(av2_dr_interp_filter[shift][2]);
  f[3] = vdup_n_s16(av2_dr_interp_filter[shift][3]);
}

// Filter 8 consecutive output pixels starting at ref (ref[0] == tap -1).
static INLINE uint16x8_t dr_filter_run(const uint16_t *ref, const int16x4_t f[4],
                                       const int32x4_t vmax) {
  uint16x8_t r[4];
  r[0] = vld1q_u16(ref);
  r[1] = vld1q_u16(ref + 1);
  r[2] = vld1q_u16(ref + 2);
  r[3] = vld1q_u16(ref + 3);
  return dr_filter8_q(r, f, vmax);
}

static INLINE void transpose_8x8_u16(uint16x8_t *c) {
  uint16x8x2_t a0 = vtrnq_u16(c[0], c[1]);
  uint16x8x2_t a1 = vtrnq_u16(c[2], c[3]);
  uint16x8x2_t a2 = vtrnq_u16(c[4], c[5]);
  uint16x8x2_t a3 = vtrnq_u16(c[6], c[7]);
  uint32x4x2_t b0 =
      vtrnq_u32(vreinterpretq_u32_u16(a0.val[0]),
                vreinterpretq_u32_u16(a1.val[0]));
  uint32x4x2_t b1 =
      vtrnq_u32(vreinterpretq_u32_u16(a0.val[1]),
                vreinterpretq_u32_u16(a1.val[1]));
  uint32x4x2_t b2 =
      vtrnq_u32(vreinterpretq_u32_u16(a2.val[0]),
                vreinterpretq_u32_u16(a3.val[0]));
  uint32x4x2_t b3 =
      vtrnq_u32(vreinterpretq_u32_u16(a2.val[1]),
                vreinterpretq_u32_u16(a3.val[1]));
  const uint64x2_t d0 = vzip1q_u64(vreinterpretq_u64_u32(b0.val[0]),
                                   vreinterpretq_u64_u32(b2.val[0]));
  const uint64x2_t d1 = vzip1q_u64(vreinterpretq_u64_u32(b1.val[0]),
                                   vreinterpretq_u64_u32(b3.val[0]));
  const uint64x2_t d2 = vzip2q_u64(vreinterpretq_u64_u32(b0.val[0]),
                                   vreinterpretq_u64_u32(b2.val[0]));
  const uint64x2_t d3 = vzip2q_u64(vreinterpretq_u64_u32(b1.val[0]),
                                   vreinterpretq_u64_u32(b3.val[0]));
  const uint64x2_t d4 = vzip1q_u64(vreinterpretq_u64_u32(b0.val[1]),
                                   vreinterpretq_u64_u32(b2.val[1]));
  const uint64x2_t d5 = vzip1q_u64(vreinterpretq_u64_u32(b1.val[1]),
                                   vreinterpretq_u64_u32(b3.val[1]));
  const uint64x2_t d6 = vzip2q_u64(vreinterpretq_u64_u32(b0.val[1]),
                                   vreinterpretq_u64_u32(b2.val[1]));
  const uint64x2_t d7 = vzip2q_u64(vreinterpretq_u64_u32(b1.val[1]),
                                   vreinterpretq_u64_u32(b3.val[1]));
  c[0] = vreinterpretq_u16_u64(d0);
  c[1] = vreinterpretq_u16_u64(d1);
  c[2] = vreinterpretq_u16_u64(d4);
  c[3] = vreinterpretq_u16_u64(d5);
  c[4] = vreinterpretq_u16_u64(d2);
  c[5] = vreinterpretq_u16_u64(d3);
  c[6] = vreinterpretq_u16_u64(d6);
  c[7] = vreinterpretq_u16_u64(d7);
}

// Directional prediction, zone 1: 0 < angle < 90, IDIF.
void av2_highbd_dr_prediction_z1_idif_neon(uint16_t *dst, ptrdiff_t stride,
                                           int bw, int bh,
                                           const uint16_t *above,
                                           const uint16_t *left, int dx, int dy,
                                           int bd, int mrl_index) {
  (void)left;
  (void)dy;
  assert(dy == 1);
  assert(dx > 0);

  const int max_base_x = (bw + bh) - 1 + (mrl_index << 1);
  const int32x4_t vmax = vdupq_n_s32((1 << bd) - 1);
  int x = dx * (1 + mrl_index);

  for (int r = 0; r < bh; ++r, dst += stride, x += dx) {
    int base = x >> DR_FRAC_BITS;
    const int shift = (x & 0x3F) >> 1;

    if (base > max_base_x) {
      for (int i = r; i < bh; ++i) {
        avm_memset16(dst, above[max_base_x], bw);
        dst += stride;
      }
      return;
    }

    const uint16_t *ref = above + base - 1;
    const uint16_t fill = above[max_base_x];
    int n = max_base_x - base + 1;
    if (n > bw) n = bw;

    int c = 0;
    if (n >= 8) {
      int16x4_t f[4];
      dr_load_coefs(shift, f);
      for (; c <= n - 8; c += 8) {
        vst1q_u16(dst + c, dr_filter_run(ref + c, f, vmax));
      }
    }
    for (; c < n; ++c) {
      dst[c] = (uint16_t)dr_clip_round(dr_filter4(ref + c, shift), bd);
    }
    for (; c < bw; ++c) dst[c] = fill;
  }
}

// Directional prediction, zone 2: 90 < angle < 180, IDIF.
void av2_highbd_dr_prediction_z2_idif_neon(uint16_t *dst, ptrdiff_t stride,
                                           int bw, int bh,
                                           const uint16_t *above,
                                           const uint16_t *left, int dx, int dy,
                                           int bd, int mrl_index) {
  assert(dx > 0);
  assert(dy > 0);

  const int min_base_x = -1 - mrl_index;
  const int32x4_t vmax = vdupq_n_s32((1 << bd) - 1);
  int c0tab[MAX_TX_SIZE];  // first column using the above reference in row r

  // Pass 1: rows, above reference. For every row the tap position increases by
  // one per column and the filter phase is constant, so columns vectorize.
  int c0 = 0;  // non-decreasing in r
  for (int r = 0; r < bh; ++r) {
    const int xoff = -(r + 1 + mrl_index) * dx;
    while (c0 < bw &&
           (((c0 << DR_FRAC_BITS) + xoff) >> DR_FRAC_BITS) < min_base_x)
      ++c0;
    c0tab[r] = c0;
    int c = c0;

    if (c < bw) {
      uint16_t *d = dst + (ptrdiff_t)r * stride;
      const int cstart = c;
      const int shift = (xoff & 0x3F) >> 1;
      const uint16_t *ref =
          above + ((((cstart << DR_FRAC_BITS) + xoff) >> DR_FRAC_BITS) - 1);
      if (bw - c >= 8) {
        int16x4_t f[4];
        dr_load_coefs(shift, f);
        for (; c <= bw - 8; c += 8) {
          vst1q_u16(d + c, dr_filter_run(ref + (c - cstart), f, vmax));
        }
      }
      for (; c < bw; ++c) {
        d[c] = (uint16_t)dr_clip_round(dr_filter4(ref + (c - cstart), shift),
                                       bd);
      }
    }
  }

  // Pass 2: rows that fall on the left reference. For a fixed column the tap
  // position moves by exactly one per row, so rows vectorize (strided store).
  int r1 = 0;  // non-decreasing in c
  for (int c = 0; c < bw; ++c) {
    while (r1 < bh && c0tab[r1] <= c) ++r1;
    if (r1 >= bh) break;

    const int yl = (r1 << DR_FRAC_BITS) - (c + 1 + mrl_index) * dy;
    const int base_y = yl >> DR_FRAC_BITS;
    const int shift = (yl & 0x3F) >> 1;
    const uint16_t *ref = left + base_y - 1;
    int16x4_t f[4];
    dr_load_coefs(shift, f);

    int r = r1;
    if (bh - r >= 8) {
      for (; r <= bh - 8; r += 8) {
        const uint16x8_t v = dr_filter_run(ref + (r - r1), f, vmax);
        uint16_t *d = dst + (ptrdiff_t)r * stride + c;
        vst1q_lane_u16(d, v, 0);
        vst1q_lane_u16(d + stride, v, 1);
        vst1q_lane_u16(d + 2 * stride, v, 2);
        vst1q_lane_u16(d + 3 * stride, v, 3);
        vst1q_lane_u16(d + 4 * stride, v, 4);
        vst1q_lane_u16(d + 5 * stride, v, 5);
        vst1q_lane_u16(d + 6 * stride, v, 6);
        vst1q_lane_u16(d + 7 * stride, v, 7);
      }
    }
    for (; r < bh; ++r) {
      dst[(ptrdiff_t)r * stride + c] =
          (uint16_t)dr_clip_round(dr_filter4(ref + (r - r1), shift), bd);
    }
  }
}

// Directional prediction, zone 3: 180 < angle < 270, IDIF.
void av2_highbd_dr_prediction_z3_idif_neon(uint16_t *dst, ptrdiff_t stride,
                                           int bw, int bh,
                                           const uint16_t *above,
                                           const uint16_t *left, int dx, int dy,
                                           int bd, int mrl_index) {
  (void)above;
  (void)dx;
  assert(dx == 1);
  assert(dy > 0);

  const int max_base_y = (bw + bh) - 1 + (mrl_index << 1);
  const int32x4_t vmax = vdupq_n_s32((1 << bd) - 1);
  const int y0 = dy * (1 + mrl_index);

  if ((bw & 7) || (bh & 7)) {
    // Small blocks (bw == 4 or bh == 4): scalar reference path.
    for (int c = 0; c < bw; ++c) {
      const int y = y0 + c * dy;
      const int base = y >> DR_FRAC_BITS;
      const int shift = (y & 0x3F) >> 1;
      int r = 0;
      if (base > max_base_y) {
        for (; r < bh; ++r) dst[r * stride + c] = left[max_base_y];
        continue;
      }
      const uint16_t *ref = left + base - 1;
      for (; r < bh && base + r <= max_base_y; ++r) {
        dst[r * stride + c] =
            (uint16_t)dr_clip_round(dr_filter4(ref + r, shift), bd);
      }
      for (; r < bh; ++r) dst[r * stride + c] = left[max_base_y];
    }
    return;
  }

  const uint16x8_t vfill = vdupq_n_u16(left[max_base_y]);

  for (int c0 = 0; c0 < bw; c0 += 8) {
    // Per-column starting tap position and filter phase.
    int cbase[8];
    int16x4_t f[8][4];
    int16_t nrows[8];
    for (int j = 0; j < 8; ++j) {
      const int y = y0 + (c0 + j) * dy;
      const int base = y >> DR_FRAC_BITS;
      const int shift = (y & 0x3F) >> 1;
      int n = max_base_y - base + 1;
      n = n < 0 ? 0 : (n > bh ? bh : n);
      nrows[j] = (int16_t)n;
      cbase[j] = base;
      dr_load_coefs(shift, f[j]);
    }
    const int16x8_t vnrows = vld1q_s16(nrows);
    const int nrows_min = vminvq_s16(vnrows);

    for (int r0 = 0; r0 < bh; r0 += 8) {
      uint16x8_t v[8];
      for (int j = 0; j < 8; ++j) {
        // Columns whose taps would fall past the reference end are entirely
        // masked below; clamp the loads so they stay inside the buffer.
        const int tap = cbase[j] + r0 > max_base_y ? max_base_y : cbase[j] + r0;
        v[j] = dr_filter_run(left + tap - 1, f[j], vmax);
      }
      // v[j] holds rows r0..r0+7 of column (c0 + j); transpose to row order.
      transpose_8x8_u16(v);
      if (nrows_min < r0 + 8) {
        for (int r = 0; r < 8; ++r) {
          const uint16x8_t m = vreinterpretq_u16_s16(
              vcgtq_s16(vnrows, vdupq_n_s16((int16_t)(r0 + r))));
          v[r] = vbslq_u16(m, v[r], vfill);
        }
      }
      for (int r = 0; r < 8; ++r) {
        vst1q_u16(dst + (r0 + r) * stride + c0, v[r]);
      }
    }
  }
}

// Blended IDIF variants for the second MRL reference line: the destination
// already holds the first-line prediction and each second-line value is
// rounded-averaged into it as it is produced, avoiding a temporary block.

static INLINE void dr_blend_store(uint16_t *p, uint16_t v) {
  *p = (uint16_t)((*p + v + 1) >> 1);
}

static INLINE void dr_blend_store8(uint16_t *p, uint16x8_t v) {
  const uint16x8_t old = vld1q_u16(p);
  vst1q_u16(p, vrshrq_n_u16(vaddq_u16(old, v), 1));
}

void av2_highbd_dr_prediction_z1_idif_neon_blend(
    uint16_t *dst, ptrdiff_t stride, int bw, int bh, const uint16_t *above,
    const uint16_t *left, int dx, int dy, int bd, int mrl_index) {
  (void)left;
  (void)dy;
  assert(dy == 1);
  assert(dx > 0);

  const int max_base_x = (bw + bh) - 1 + (mrl_index << 1);
  const int32x4_t vmax = vdupq_n_s32((1 << bd) - 1);
  int x = dx * (1 + mrl_index);

  for (int r = 0; r < bh; ++r, dst += stride, x += dx) {
    int base = x >> DR_FRAC_BITS;
    const int shift = (x & 0x3F) >> 1;

    if (base > max_base_x) {
      const uint16_t fill = above[max_base_x];
      for (int i = r; i < bh; ++i) {
        for (int c = 0; c < bw; ++c) dr_blend_store(dst + c, fill);
        dst += stride;
      }
      return;
    }

    const uint16_t *ref = above + base - 1;
    const uint16_t fill = above[max_base_x];
    int n = max_base_x - base + 1;
    if (n > bw) n = bw;

    int c = 0;
    if (n >= 8) {
      int16x4_t f[4];
      dr_load_coefs(shift, f);
      for (; c <= n - 8; c += 8) {
        dr_blend_store8(dst + c, dr_filter_run(ref + c, f, vmax));
      }
    }
    for (; c < n; ++c) {
      dr_blend_store(dst + c,
                     (uint16_t)dr_clip_round(dr_filter4(ref + c, shift), bd));
    }
    for (; c < bw; ++c) dr_blend_store(dst + c, fill);
  }
}

void av2_highbd_dr_prediction_z2_idif_neon_blend(
    uint16_t *dst, ptrdiff_t stride, int bw, int bh, const uint16_t *above,
    const uint16_t *left, int dx, int dy, int bd, int mrl_index) {
  assert(dx > 0);
  assert(dy > 0);

  const int min_base_x = -1 - mrl_index;
  const int32x4_t vmax = vdupq_n_s32((1 << bd) - 1);
  int c0tab[MAX_TX_SIZE];

  int c0 = 0;
  for (int r = 0; r < bh; ++r) {
    const int xoff = -(r + 1 + mrl_index) * dx;
    while (c0 < bw &&
           (((c0 << DR_FRAC_BITS) + xoff) >> DR_FRAC_BITS) < min_base_x)
      ++c0;
    c0tab[r] = c0;
    int c = c0;

    if (c < bw) {
      uint16_t *d = dst + (ptrdiff_t)r * stride;
      const int cstart = c;
      const int shift = (xoff & 0x3F) >> 1;
      const uint16_t *ref =
          above + ((((cstart << DR_FRAC_BITS) + xoff) >> DR_FRAC_BITS) - 1);
      if (bw - c >= 8) {
        int16x4_t f[4];
        dr_load_coefs(shift, f);
        for (; c <= bw - 8; c += 8) {
          dr_blend_store8(d + c, dr_filter_run(ref + (c - cstart), f, vmax));
        }
      }
      for (; c < bw; ++c) {
        dr_blend_store(d + c,
                       (uint16_t)dr_clip_round(
                           dr_filter4(ref + (c - cstart), shift), bd));
      }
    }
  }

  int r1 = 0;
  for (int c = 0; c < bw; ++c) {
    while (r1 < bh && c0tab[r1] <= c) ++r1;
    if (r1 >= bh) break;

    const int yl = (r1 << DR_FRAC_BITS) - (c + 1 + mrl_index) * dy;
    const int base_y = yl >> DR_FRAC_BITS;
    const int shift = (yl & 0x3F) >> 1;
    const uint16_t *ref = left + base_y - 1;
    int16x4_t f[4];
    dr_load_coefs(shift, f);

    int r = r1;
    if (bh - r >= 8) {
      for (; r <= bh - 8; r += 8) {
        const uint16x8_t v = dr_filter_run(ref + (r - r1), f, vmax);
        uint16_t *d = dst + (ptrdiff_t)r * stride + c;
        dr_blend_store(d, vgetq_lane_u16(v, 0));
        dr_blend_store(d + stride, vgetq_lane_u16(v, 1));
        dr_blend_store(d + 2 * stride, vgetq_lane_u16(v, 2));
        dr_blend_store(d + 3 * stride, vgetq_lane_u16(v, 3));
        dr_blend_store(d + 4 * stride, vgetq_lane_u16(v, 4));
        dr_blend_store(d + 5 * stride, vgetq_lane_u16(v, 5));
        dr_blend_store(d + 6 * stride, vgetq_lane_u16(v, 6));
        dr_blend_store(d + 7 * stride, vgetq_lane_u16(v, 7));
      }
    }
    for (; r < bh; ++r) {
      dr_blend_store(
          dst + (ptrdiff_t)r * stride + c,
          (uint16_t)dr_clip_round(dr_filter4(ref + (r - r1), shift), bd));
    }
  }
}

void av2_highbd_dr_prediction_z3_idif_neon_blend(
    uint16_t *dst, ptrdiff_t stride, int bw, int bh, const uint16_t *above,
    const uint16_t *left, int dx, int dy, int bd, int mrl_index) {
  (void)above;
  (void)dx;
  assert(dx == 1);
  assert(dy > 0);

  const int max_base_y = (bw + bh) - 1 + (mrl_index << 1);
  const int32x4_t vmax = vdupq_n_s32((1 << bd) - 1);
  const int y0 = dy * (1 + mrl_index);

  if ((bw & 7) || (bh & 7)) {
    for (int c = 0; c < bw; ++c) {
      const int y = y0 + c * dy;
      const int base = y >> DR_FRAC_BITS;
      const int shift = (y & 0x3F) >> 1;
      int r = 0;
      if (base > max_base_y) {
        const uint16_t fill = left[max_base_y];
        for (; r < bh; ++r) dr_blend_store(dst + r * stride + c, fill);
        continue;
      }
      const uint16_t *ref = left + base - 1;
      for (; r < bh && base + r <= max_base_y; ++r) {
        dr_blend_store(
            dst + r * stride + c,
            (uint16_t)dr_clip_round(dr_filter4(ref + r, shift), bd));
      }
      for (; r < bh; ++r)
        dr_blend_store(dst + r * stride + c, left[max_base_y]);
    }
    return;
  }

  const uint16x8_t vfill = vdupq_n_u16(left[max_base_y]);

  for (int c0 = 0; c0 < bw; c0 += 8) {
    int cbase[8];
    int16x4_t f[8][4];
    int16_t nrows[8];
    for (int j = 0; j < 8; ++j) {
      const int y = y0 + (c0 + j) * dy;
      const int base = y >> DR_FRAC_BITS;
      const int shift = (y & 0x3F) >> 1;
      int n = max_base_y - base + 1;
      n = n < 0 ? 0 : (n > bh ? bh : n);
      nrows[j] = (int16_t)n;
      cbase[j] = base;
      dr_load_coefs(shift, f[j]);
    }
    const int16x8_t vnrows = vld1q_s16(nrows);
    const int nrows_min = vminvq_s16(vnrows);

    for (int r0 = 0; r0 < bh; r0 += 8) {
      uint16x8_t v[8];
      for (int j = 0; j < 8; ++j) {
        const int tap = cbase[j] + r0 > max_base_y ? max_base_y : cbase[j] + r0;
        v[j] = dr_filter_run(left + tap - 1, f[j], vmax);
      }
      transpose_8x8_u16(v);
      if (nrows_min < r0 + 8) {
        for (int r = 0; r < 8; ++r) {
          const uint16x8_t m = vreinterpretq_u16_s16(
              vcgtq_s16(vnrows, vdupq_n_s16((int16_t)(r0 + r))));
          v[r] = vbslq_u16(m, v[r], vfill);
        }
      }
      for (int r = 0; r < 8; ++r) {
        dr_blend_store8(dst + (r0 + r) * stride + c0, v[r]);
      }
    }
  }
}

// Model-only IDIF variants with early truncation into constant replicated
// reference tails for rough mode ranking.

void av2_highbd_dr_prediction_z1_idif_model_neon(
    uint16_t *dst, ptrdiff_t stride, int bw, int bh, const uint16_t *above,
    const uint16_t *left, int dx, int dy, int bd, int mrl_index,
    int trunc_base, uint16_t fill) {
  (void)left;
  (void)dy;
  assert(dy == 1);
  assert(dx > 0);

  const int32x4_t vmax = vdupq_n_s32((1 << bd) - 1);
  int x = dx * (1 + mrl_index);

  for (int r = 0; r < bh; ++r, dst += stride, x += dx) {
    const int base = x >> DR_FRAC_BITS;
    const int shift = (x & 0x3F) >> 1;
    if (base >= trunc_base) {
      for (int i = r; i < bh; ++i) {
        avm_memset16(dst, fill, bw);
        dst += stride;
      }
      return;
    }
    int n = trunc_base - base;
    if (n > bw) n = bw;
    if (n < 0) n = 0;
    const uint16_t *ref = above + base - 1;
    int c = 0;
    if (n >= 8) {
      int16x4_t f[4];
      dr_load_coefs(shift, f);
      for (; c <= n - 8; c += 8) {
        vst1q_u16(dst + c, dr_filter_run(ref + c, f, vmax));
      }
    }
    for (; c < n; ++c) {
      dst[c] = (uint16_t)dr_clip_round(dr_filter4(ref + c, shift), bd);
    }
    for (; c < bw; ++c) dst[c] = fill;
  }
}

void av2_highbd_dr_prediction_z2_idif_model_neon(
    uint16_t *dst, ptrdiff_t stride, int bw, int bh, const uint16_t *above,
    const uint16_t *left, int dx, int dy, int bd, int mrl_index,
    int trunc_above, int trunc_left, uint16_t fill_above,
    uint16_t fill_left) {
  assert(dx > 0);
  assert(dy > 0);

  const int min_base_x = -1 - mrl_index;
  const int32x4_t vmax = vdupq_n_s32((1 << bd) - 1);
  int c0tab[MAX_TX_SIZE];

  int c0 = 0;
  for (int r = 0; r < bh; ++r) {
    const int xoff = -(r + 1 + mrl_index) * dx;
    while (c0 < bw &&
           (((c0 << DR_FRAC_BITS) + xoff) >> DR_FRAC_BITS) < min_base_x)
      ++c0;
    c0tab[r] = c0;
    int c = c0;
    if (c < bw) {
      uint16_t *d = dst + (ptrdiff_t)r * stride;
      const int cstart = c;
      const int shift = (xoff & 0x3F) >> 1;
      const int base_start =
          ((cstart << DR_FRAC_BITS) + xoff) >> DR_FRAC_BITS;
      const uint16_t *ref = above + base_start - 1;
      int n = trunc_above - base_start;
      if (n > bw - cstart) n = bw - cstart;
      if (n < 0) n = 0;
      const int cend = cstart + n;
      if (n >= 8) {
        int16x4_t f[4];
        dr_load_coefs(shift, f);
        for (; c <= cend - 8; c += 8) {
          vst1q_u16(d + c, dr_filter_run(ref + (c - cstart), f, vmax));
        }
      }
      for (; c < cend; ++c) {
        d[c] = (uint16_t)dr_clip_round(
            dr_filter4(ref + (c - cstart), shift), bd);
      }
      for (; c < bw; ++c) d[c] = fill_above;
    }
  }

  int r1 = 0;
  for (int c = 0; c < bw; ++c) {
    while (r1 < bh && c0tab[r1] <= c) ++r1;
    if (r1 >= bh) break;

    const int yl = (r1 << DR_FRAC_BITS) - (c + 1 + mrl_index) * dy;
    const int base_y = yl >> DR_FRAC_BITS;
    const int shift = (yl & 0x3F) >> 1;
    const uint16_t *ref = left + base_y - 1;
    int16x4_t f[4];
    dr_load_coefs(shift, f);
    int n = trunc_left - base_y;
    if (n > bh - r1) n = bh - r1;
    if (n < 0) n = 0;
    const int rend = r1 + n;
    int r = r1;
    if (rend - r >= 8) {
      for (; r <= rend - 8; r += 8) {
        const uint16x8_t v = dr_filter_run(ref + (r - r1), f, vmax);
        uint16_t *d = dst + (ptrdiff_t)r * stride + c;
        vst1q_lane_u16(d, v, 0);
        vst1q_lane_u16(d + stride, v, 1);
        vst1q_lane_u16(d + 2 * stride, v, 2);
        vst1q_lane_u16(d + 3 * stride, v, 3);
        vst1q_lane_u16(d + 4 * stride, v, 4);
        vst1q_lane_u16(d + 5 * stride, v, 5);
        vst1q_lane_u16(d + 6 * stride, v, 6);
        vst1q_lane_u16(d + 7 * stride, v, 7);
      }
    }
    for (; r < rend; ++r) {
      dst[(ptrdiff_t)r * stride + c] = (uint16_t)dr_clip_round(
          dr_filter4(ref + (r - r1), shift), bd);
    }
    for (; r < bh; ++r) dst[(ptrdiff_t)r * stride + c] = fill_left;
  }
}

void av2_highbd_dr_prediction_z3_idif_model_neon(
    uint16_t *dst, ptrdiff_t stride, int bw, int bh, const uint16_t *above,
    const uint16_t *left, int dx, int dy, int bd, int mrl_index,
    int trunc_base, uint16_t fill) {
  (void)above;
  (void)dx;
  assert(dx == 1);
  assert(dy > 0);

  const int max_base_y = (bw + bh) - 1 + (mrl_index << 1);
  const int32x4_t vmax = vdupq_n_s32((1 << bd) - 1);
  const int y0 = dy * (1 + mrl_index);

  if ((bw & 7) || (bh & 7)) {
    for (int c = 0; c < bw; ++c) {
      const int y = y0 + c * dy;
      const int base = y >> DR_FRAC_BITS;
      const int shift = (y & 0x3F) >> 1;
      int n = trunc_base - base;
      if (n > bh) n = bh;
      if (n < 0) n = 0;
      const uint16_t *ref = left + base - 1;
      int r = 0;
      for (; r < n; ++r) {
        dst[r * stride + c] = (uint16_t)dr_clip_round(dr_filter4(ref + r, shift), bd);
      }
      for (; r < bh; ++r) dst[r * stride + c] = fill;
    }
    return;
  }

  const uint16x8_t vfill = vdupq_n_u16(fill);

  for (int c0 = 0; c0 < bw; c0 += 8) {
    int cbase[8];
    int16x4_t f[8][4];
    int16_t nrows[8];
    for (int j = 0; j < 8; ++j) {
      const int y = y0 + (c0 + j) * dy;
      const int base = y >> DR_FRAC_BITS;
      const int shift = (y & 0x3F) >> 1;
      int n = trunc_base - base;
      n = n < 0 ? 0 : (n > bh ? bh : n);
      nrows[j] = (int16_t)n;
      cbase[j] = base;
      dr_load_coefs(shift, f[j]);
    }
    const int16x8_t vnrows = vld1q_s16(nrows);
    const int nrows_min = vminvq_s16(vnrows);

    for (int r0 = 0; r0 < bh; r0 += 8) {
      uint16x8_t v[8];
      for (int j = 0; j < 8; ++j) {
        const int tap = cbase[j] + r0 > max_base_y ? max_base_y : cbase[j] + r0;
        v[j] = dr_filter_run(left + tap - 1, f[j], vmax);
      }
      transpose_8x8_u16(v);
      if (nrows_min < r0 + 8) {
        for (int r = 0; r < 8; ++r) {
          const uint16x8_t m = vreinterpretq_u16_s16(
              vcgtq_s16(vnrows, vdupq_n_s16((int16_t)(r0 + r))));
          v[r] = vbslq_u16(m, v[r], vfill);
        }
      }
      for (int r = 0; r < 8; ++r) {
        vst1q_u16(dst + (r0 + r) * stride + c0, v[r]);
      }
    }
  }
}
