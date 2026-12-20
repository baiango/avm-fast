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
#include <math.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "config/avm_dsp_rtcd.h"

#include "avm_dsp/psnr.h"
#include "avm_scale/yv12config.h"

#define MIN_SSE 0.5

double avm_sse_to_psnr(double samples, double peak, double sse) {
  const bool zero_sse = (sse < MIN_SSE);
  if (zero_sse) sse = MIN_SSE;
  assert(sse > 0.0);
  double psnr = 10.0 * log10(samples * peak * peak / sse);
  if (zero_sse) psnr = ceil(psnr);
  return psnr;
}

static int64_t highbd_get_sse_shift(const uint16_t *a, int a_stride,
                                    const uint16_t *b, int b_stride, int width,
                                    int height, unsigned int down_shift,
                                    int bit_depth) {
  (void)bit_depth;
  int64_t total_sse = 0;
  int x, y;
  for (y = 0; y < height; ++y) {
    for (x = 0; x < width; ++x) {
      int64_t diff;
      uint16_t av = (uint16_t)ROUND_POWER_OF_TWO(a[x], down_shift);
      av = (uint16_t)clip_pixel_highbd(av, bit_depth);
      uint16_t bv = (uint16_t)ROUND_POWER_OF_TWO(b[x], down_shift);
      bv = (uint16_t)clip_pixel_highbd(bv, bit_depth);
      diff = (av - bv);
      total_sse += diff * diff;
    }
    a += a_stride;
    b += b_stride;
  }
  return total_sse;
}

// Sum squared differences over a rectangular region in 64 bits. The 16x16
// blocks of highbd_get_sse can be summed directly: for 12-bit input each tile
// contributes at most 256 * 4095^2 = 4292870400, which fits in uint32_t, so
// this matches the sum of the original per-tile uint32_t results.
#if defined(__aarch64__)
static inline uint64x2_t highbd_sse_flush(uint64x2_t sse64, int32x4_t q0,
                                          int32x4_t q1, int32x4_t q2,
                                          int32x4_t q3) {
  sse64 = vpadalq_u32(sse64, vreinterpretq_u32_s32(q0));
  sse64 = vpadalq_u32(sse64, vreinterpretq_u32_s32(q1));
  sse64 = vpadalq_u32(sse64, vreinterpretq_u32_s32(q2));
  sse64 = vpadalq_u32(sse64, vreinterpretq_u32_s32(q3));
  return sse64;
}
#endif

static uint64_t highbd_get_sse_batch(const uint16_t *a, int a_stride,
                                     const uint16_t *b, int b_stride,
                                     int width, int height) {
#if defined(__aarch64__)
  uint64x2_t sse64 = vdupq_n_u64(0);
  int32x4_t q0 = vdupq_n_s32(0);
  int32x4_t q1 = vdupq_n_s32(0);
  int32x4_t q2 = vdupq_n_s32(0);
  int32x4_t q3 = vdupq_n_s32(0);
  int pending = 0;
  uint64_t tail_sse = 0;
  uint64x2_t tail64 = vdupq_n_u64(0);
  for (int y = 0; y < height; ++y) {
    int x = 0;
    while (x + 8 <= width) {
      if (pending == 0 && width - x >= 256) {
        // Consume complete 32-vector groups with a fixed trip count.
        for (int i = 0; i < 16; ++i) {
          const int16x8_t d0 = vsubq_s16(
              vreinterpretq_s16_u16(vld1q_u16(a + x)),
              vreinterpretq_s16_u16(vld1q_u16(b + x)));
          const int16x8_t d1 = vsubq_s16(
              vreinterpretq_s16_u16(vld1q_u16(a + x + 8)),
              vreinterpretq_s16_u16(vld1q_u16(b + x + 8)));
          const int16x4_t d0l = vget_low_s16(d0);
          const int16x4_t d1l = vget_low_s16(d1);
          q0 = vmlal_s16(q0, d0l, d0l);
          q1 = vmlal_high_s16(q1, d0, d0);
          q2 = vmlal_s16(q2, d1l, d1l);
          q3 = vmlal_high_s16(q3, d1, d1);
          x += 16;
        }
        sse64 = highbd_sse_flush(sse64, q0, q1, q2, q3);
        q0 = vdupq_n_s32(0);
        q1 = vdupq_n_s32(0);
        q2 = vdupq_n_s32(0);
        q3 = vdupq_n_s32(0);
      } else if (x + 16 <= width) {
        const int16x8_t d0 = vsubq_s16(
            vreinterpretq_s16_u16(vld1q_u16(a + x)),
            vreinterpretq_s16_u16(vld1q_u16(b + x)));
        const int16x8_t d1 = vsubq_s16(
            vreinterpretq_s16_u16(vld1q_u16(a + x + 8)),
            vreinterpretq_s16_u16(vld1q_u16(b + x + 8)));
        const int16x4_t d0l = vget_low_s16(d0);
        const int16x4_t d1l = vget_low_s16(d1);
        q0 = vmlal_s16(q0, d0l, d0l);
        q1 = vmlal_high_s16(q1, d0, d0);
        q2 = vmlal_s16(q2, d1l, d1l);
        q3 = vmlal_high_s16(q3, d1, d1);
        x += 16;
        pending += 2;
        if (pending >= 32) {
          sse64 = highbd_sse_flush(sse64, q0, q1, q2, q3);
          q0 = vdupq_n_s32(0);
          q1 = vdupq_n_s32(0);
          q2 = vdupq_n_s32(0);
          q3 = vdupq_n_s32(0);
          pending = 0;
        }
      } else {
        const int16x8_t d = vsubq_s16(
            vreinterpretq_s16_u16(vld1q_u16(a + x)),
            vreinterpretq_s16_u16(vld1q_u16(b + x)));
        const int16x4_t dl = vget_low_s16(d);
        if (pending & 1) {
          q2 = vmlal_s16(q2, dl, dl);
          q3 = vmlal_high_s16(q3, d, d);
        } else {
          q0 = vmlal_s16(q0, dl, dl);
          q1 = vmlal_high_s16(q1, d, d);
        }
        x += 8;
        ++pending;
        if (pending >= 32) {
          sse64 = highbd_sse_flush(sse64, q0, q1, q2, q3);
          q0 = vdupq_n_s32(0);
          q1 = vdupq_n_s32(0);
          q2 = vdupq_n_s32(0);
          q3 = vdupq_n_s32(0);
          pending = 0;
        }
      }
    }
    if (x + 4 <= width) {
      const int32x4_t d = vsubq_s32(
          vreinterpretq_s32_u32(vmovl_u16(vld1_u16(a + x))),
          vreinterpretq_s32_u32(vmovl_u16(vld1_u16(b + x))));
      const int64x2_t slo = vmull_s32(vget_low_s32(d), vget_low_s32(d));
      const int64x2_t shi = vmull_s32(vget_high_s32(d), vget_high_s32(d));
      tail64 = vaddq_u64(tail64, vreinterpretq_u64_s64(slo));
      tail64 = vaddq_u64(tail64, vreinterpretq_u64_s64(shi));
      x += 4;
    }
    for (; x < width; ++x) {
      const int diff = (int)a[x] - (int)b[x];
      tail_sse += (uint64_t)((int64_t)diff * diff);
    }
    a += a_stride;
    b += b_stride;
  }
  if (pending > 0) {
    sse64 = highbd_sse_flush(sse64, q0, q1, q2, q3);
  }
  return tail_sse + vgetq_lane_u64(tail64, 0) + vgetq_lane_u64(tail64, 1) +
         vgetq_lane_u64(sse64, 0) + vgetq_lane_u64(sse64, 1);
#else
  uint64_t sse = 0;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int diff = (int)a[x] - (int)b[x];
      sse += (uint64_t)((int64_t)diff * diff);
    }
    a += a_stride;
    b += b_stride;
  }
  return sse;
#endif
}

int64_t avm_highbd_get_sse_right_edge(const uint16_t *a, int a_stride,
                                      const uint16_t *b, int b_stride,
                                      int width, int row_start, int row_end) {
  const int dw = width % 16;
  if (dw == 0 || row_end <= row_start) return 0;
  return (uint32_t)highbd_get_sse_batch(
      &a[row_start * a_stride + width - dw], a_stride,
      &b[row_start * b_stride + width - dw], b_stride, dw,
      row_end - row_start);
}

int64_t avm_highbd_get_sse_bottom_edge(const uint16_t *a, int a_stride,
                                       const uint16_t *b, int b_stride,
                                       int height, int col_start, int col_end) {
  const int dh = height % 16;
  if (dh == 0 || col_end <= col_start) return 0;
  return (uint32_t)highbd_get_sse_batch(
      &a[(height - dh) * a_stride + col_start], a_stride,
      &b[(height - dh) * b_stride + col_start], b_stride,
      col_end - col_start, dh);
}

int64_t avm_highbd_get_sse_edges(const uint16_t *a, int a_stride,
                                 const uint16_t *b, int b_stride, int width,
                                 int height) {
  return avm_highbd_get_sse_right_edge(a, a_stride, b, b_stride, width, 0,
                                       height) +
         avm_highbd_get_sse_bottom_edge(a, a_stride, b, b_stride, height, 0,
                                        width - width % 16);
}

int64_t avm_highbd_get_sse_block_rows(const uint16_t *a, int a_stride,
                                      const uint16_t *b, int b_stride,
                                      int width, int row16_start,
                                      int row16_end) {
  if (row16_end <= row16_start) return 0;
  const int w16 = (width / 16) * 16;
  if (w16 <= 0) return 0;
  const uint16_t *pa = a + row16_start * 16 * a_stride;
  const uint16_t *pb = b + row16_start * 16 * b_stride;
  return (int64_t)highbd_get_sse_batch(
      pa, a_stride, pb, b_stride, w16, (row16_end - row16_start) * 16);
}


static int64_t highbd_get_sse(const uint16_t *a, int a_stride,
                              const uint16_t *b, int b_stride, int width,
                              int height) {
  return avm_highbd_get_sse_edges(a, a_stride, b, b_stride, width, height) +
         avm_highbd_get_sse_block_rows(a, a_stride, b, b_stride, width, 0,
                                       height / 16);
}

uint64_t avm_highbd_get_y_var(const YV12_BUFFER_CONFIG *a, int hstart,
                              int width, int vstart, int height) {
  return avm_var_2d_u16(a->y_buffer + vstart * a->y_stride + hstart,
                        a->y_stride, width, height) /
         (width * height);
}

uint64_t avm_highbd_get_u_var(const YV12_BUFFER_CONFIG *a, int hstart,
                              int width, int vstart, int height) {
  return avm_var_2d_u16(a->u_buffer + vstart * a->uv_stride + hstart,
                        a->uv_stride, width, height) /
         (width * height);
}

uint64_t avm_highbd_get_v_var(const YV12_BUFFER_CONFIG *a, int hstart,
                              int width, int vstart, int height) {
  return avm_var_2d_u16(a->v_buffer + vstart * a->uv_stride + hstart,
                        a->uv_stride, width, height) /
         (width * height);
}

int64_t avm_highbd_get_y_sse_part(const YV12_BUFFER_CONFIG *a,
                                  const YV12_BUFFER_CONFIG *b, int hstart,
                                  int width, int vstart, int height) {
  return highbd_get_sse(
      a->y_buffer + vstart * a->y_stride + hstart, a->y_stride,
      b->y_buffer + vstart * b->y_stride + hstart, b->y_stride, width, height);
}

int64_t avm_highbd_get_y_sse(const YV12_BUFFER_CONFIG *a,
                             const YV12_BUFFER_CONFIG *b) {
  assert(a->y_crop_width == b->y_crop_width);
  assert(a->y_crop_height == b->y_crop_height);

  return highbd_get_sse(a->y_buffer, a->y_stride, b->y_buffer, b->y_stride,
                        a->y_crop_width, a->y_crop_height);
}

int64_t avm_highbd_get_u_sse_part(const YV12_BUFFER_CONFIG *a,
                                  const YV12_BUFFER_CONFIG *b, int hstart,
                                  int width, int vstart, int height) {
  return highbd_get_sse(a->u_buffer + vstart * a->uv_stride + hstart,
                        a->uv_stride,
                        b->u_buffer + vstart * b->uv_stride + hstart,
                        b->uv_stride, width, height);
}

int64_t avm_highbd_get_u_sse(const YV12_BUFFER_CONFIG *a,
                             const YV12_BUFFER_CONFIG *b) {
  assert(a->uv_crop_width == b->uv_crop_width);
  assert(a->uv_crop_height == b->uv_crop_height);

  return highbd_get_sse(a->u_buffer, a->uv_stride, b->u_buffer, b->uv_stride,
                        a->uv_crop_width, a->uv_crop_height);
}

int64_t avm_highbd_get_v_sse_part(const YV12_BUFFER_CONFIG *a,
                                  const YV12_BUFFER_CONFIG *b, int hstart,
                                  int width, int vstart, int height) {
  return highbd_get_sse(a->v_buffer + vstart * a->uv_stride + hstart,
                        a->uv_stride,
                        b->v_buffer + vstart * b->uv_stride + hstart,
                        b->uv_stride, width, height);
}

int64_t avm_highbd_get_v_sse(const YV12_BUFFER_CONFIG *a,
                             const YV12_BUFFER_CONFIG *b) {
  assert(a->uv_crop_width == b->uv_crop_width);
  assert(a->uv_crop_height == b->uv_crop_height);

  return highbd_get_sse(a->v_buffer, a->uv_stride, b->v_buffer, b->uv_stride,
                        a->uv_crop_width, a->uv_crop_height);
}

int64_t avm_get_sse_plane(const YV12_BUFFER_CONFIG *a,
                          const YV12_BUFFER_CONFIG *b, int plane) {
  switch (plane) {
    case 0: return avm_highbd_get_y_sse(a, b);
    case 1: return avm_highbd_get_u_sse(a, b);
    case 2: return avm_highbd_get_v_sse(a, b);
    default: assert(plane >= 0 && plane <= 2); return 0;
  }
}

int64_t avm_get_sse_plane_available(const YV12_BUFFER_CONFIG *a,
                                    const YV12_BUFFER_CONFIG *b, int plane,
                                    const uint8_t *active_map,
                                    const int active_map_stride,
                                    const int unit_cols, const int unit_rows,
                                    const int unit_w, const int unit_h) {
  // act is in bru unit size
  // unit_w , unit_h are subsampled
  const uint8_t *act = active_map;
  int64_t total_err = 0;
  for (int r = 0; r < unit_rows; r++) {
    for (int c = 0; c < unit_cols; c++) {
      // need to check both active and support
      if (act[c]) {
        const int h_start = c * unit_w;
        const int v_start = r * unit_h;
        const int width = AVMMIN(
            unit_w, (plane > 0 ? a->uv_crop_width : a->y_crop_width) - h_start);
        const int height =
            AVMMIN(unit_h, (plane > 0 ? a->uv_crop_height : a->y_crop_height) -
                               v_start);
        switch (plane) {
          case 0:
            total_err += avm_highbd_get_y_sse_part(a, b, h_start, width,
                                                   v_start, height);
            break;
          case 1:
            total_err += avm_highbd_get_u_sse_part(a, b, h_start, width,
                                                   v_start, height);
            break;
          case 2:
            total_err += avm_highbd_get_v_sse_part(a, b, h_start, width,
                                                   v_start, height);
            break;
          default: assert(plane >= 0 && plane <= 2); break;
        }
      }
    }
    act += active_map_stride;
  }
  return total_err;
}
void avm_calc_highbd_psnr(const YV12_BUFFER_CONFIG *a,
                          const YV12_BUFFER_CONFIG *b, PSNR_STATS *psnr,
                          uint32_t bit_depth, uint32_t in_bit_depth,
                          bool lossless) {
  assert(a->y_crop_width == b->y_crop_width);
  assert(a->y_crop_height == b->y_crop_height);
  assert(a->uv_crop_width == b->uv_crop_width);
  assert(a->uv_crop_height == b->uv_crop_height);
  const int widths[3] = { a->y_crop_width, a->uv_crop_width, a->uv_crop_width };
  const int heights[3] = { a->y_crop_height, a->uv_crop_height,
                           a->uv_crop_height };
  const int a_strides[3] = { a->y_stride, a->uv_stride, a->uv_stride };
  const int b_strides[3] = { b->y_stride, b->uv_stride, b->uv_stride };
  int i;
  uint64_t total_sse = 0;
  uint32_t total_samples = 0;
  double peak = (double)(255 << (in_bit_depth - 8));
  const unsigned int input_shift = bit_depth - in_bit_depth;

  for (i = 0; i < 3; ++i) {
    const int w = widths[i];
    const int h = heights[i];
    const uint32_t samples = w * h;
    uint64_t sse;
    if (input_shift) {
      sse = highbd_get_sse_shift(a->buffers[i], a_strides[i], b->buffers[i],
                                 b_strides[i], w, h, input_shift, in_bit_depth);
    } else {
      sse = highbd_get_sse(a->buffers[i], a_strides[i], b->buffers[i],
                           b_strides[i], w, h);
    }

    psnr->sse[1 + i] = sse;
    psnr->samples[1 + i] = samples;
    psnr->psnr[1 + i] = avm_sse_to_psnr(samples, peak, (double)sse);

    total_sse += sse;
    total_samples += samples;
  }

  if (in_bit_depth >= bit_depth) {
    if (lossless && total_sse) {
      fprintf(stderr, "Non-zero SSE observed in lossless frame!\n");
      assert(0);
    }
  }

  psnr->sse[0] = total_sse;
  psnr->samples[0] = total_samples;
  psnr->psnr[0] =
      avm_sse_to_psnr((double)total_samples, peak, (double)total_sse);

  // Compute PSNR based on stream bit depth
  if (in_bit_depth < bit_depth) {
    peak = (double)(255 << (bit_depth - 8));
    total_sse = 0;
    total_samples = 0;
    for (i = 0; i < 3; ++i) {
      const int w = widths[i];
      const int h = heights[i];
      const uint32_t samples = w * h;
      uint64_t sse;
      sse = highbd_get_sse(a->buffers[i], a_strides[i], b->buffers[i],
                           b_strides[i], w, h);
      psnr->sse_hbd[1 + i] = sse;
      psnr->samples_hbd[1 + i] = samples;
      psnr->psnr_hbd[1 + i] = avm_sse_to_psnr(samples, peak, (double)sse);
      total_sse += sse;
      total_samples += samples;
    }

    if (lossless && total_sse) {
      fprintf(stderr, "Non-zero SSE observed in lossless frame!\n");
      assert(0);
    }

    psnr->sse_hbd[0] = total_sse;
    psnr->samples_hbd[0] = total_samples;
    psnr->psnr_hbd[0] =
        avm_sse_to_psnr((double)total_samples, peak, (double)total_sse);
  }
}
