/*
 *  Copyright (c) 2020, Alliance for Open Media. All Rights Reserved.
 *
 *  Use of this source code is governed by a BSD-style license
 *  that can be found in the LICENSE file in the root of the source
 *  tree. An additional intellectual property rights grant can be found
 *  in the file PATENTS.  All contributing project authors may
 *  be found in the AUTHORS file in the root of the source tree.
 */

#include <arm_neon.h>
#include <stdint.h>

#include "config/avm_dsp_rtcd.h"

static INLINE uint64x2_t sse_widen_add_u32(uint64x2_t acc, uint32x4_t v) {
  return vaddq_u64(acc, vaddl_u32(vget_low_u32(v), vget_high_u32(v)));
}

/* Fixed-width row chunk: accumulate up to 32 vectors (256 pixels) in 32-bit
 * lanes, then widen once into the 64-bit accumulator.  Lo/hi each receive one
 * product per lane per 8-pixel vector, which stays under 12-bit limits for 32
 * vectors (32 * 4095^2 < 2^32). */
#define HIGHBD_SSE_FIXED(W)                                                  \
  do {                                                                       \
    const int vpr = (W) / 8;                                                 \
    const int rchunk = 32 / vpr;                                             \
    int y = 0;                                                               \
    while (y < height) {                                                     \
      const int r = (height - y) < rchunk ? (height - y) : rchunk;           \
      lo = vdupq_n_u32(0);                                                   \
      hi = lo;                                                               \
      for (int ri = 0; ri < r; ++ri) {                                       \
        const uint16_t *pa = a + (size_t)(y + ri) * a_stride;                \
        const uint16_t *pb = b + (size_t)(y + ri) * b_stride;                \
        for (int x = 0; x < (W); x += 8) {                                   \
          const uint16x8_t d = vabdq_u16(vld1q_u16(pa + x), vld1q_u16(pb + x)); \
          const uint16x4_t dl = vget_low_u16(d);                             \
          const uint16x4_t dh = vget_high_u16(d);                            \
          lo = vmlal_u16(lo, dl, dl);                                        \
          hi = vmlal_u16(hi, dh, dh);                                        \
        }                                                                    \
      }                                                                      \
      acc = sse_widen_add_u32(acc, lo);                                      \
      acc = sse_widen_add_u32(acc, hi);                                      \
      y += r;                                                                \
    }                                                                        \
  } while (0)

static INLINE uint32_t highbd_sse_W8x1_neon(uint16x8_t q2, uint16x8_t q3) {
  uint32_t sse;
  const uint32_t sse1 = 0;
  const uint32x4_t q1 = vld1q_dup_u32(&sse1);

  uint16x8_t q4 = vabdq_u16(q2, q3);  // diff = abs(a[x] - b[x])
  uint16x4_t d0 = vget_low_u16(q4);
  uint16x4_t d1 = vget_high_u16(q4);

  uint32x4_t q6 = vmlal_u16(q1, d0, d0);
  uint32x4_t q7 = vmlal_u16(q1, d1, d1);

  uint32x2_t d4 = vadd_u32(vget_low_u32(q6), vget_high_u32(q6));
  uint32x2_t d5 = vadd_u32(vget_low_u32(q7), vget_high_u32(q7));

  uint32x2_t d6 = vadd_u32(d4, d5);

  sse = vget_lane_u32(d6, 0);
  sse += vget_lane_u32(d6, 1);

  return sse;
}

int64_t avm_highbd_sse_neon(const uint16_t *a, int a_stride, const uint16_t *b,
                            int b_stride, int width, int height) {
  uint64x2_t acc = vdupq_n_u64(0);
  uint32x4_t lo = vdupq_n_u32(0);
  uint32x4_t hi = lo;
  uint64_t scalar_sse = 0;

  switch (width) {
    case 4: {
      int64_t sse = 0;
      int y = 0;
      for (; y + 2 <= height; y += 2) {
        const uint16x8_t va =
            vcombine_u16(vld1_u16(a), vld1_u16(a + a_stride));
        const uint16x8_t vb =
            vcombine_u16(vld1_u16(b), vld1_u16(b + b_stride));
        sse += highbd_sse_W8x1_neon(va, vb);
        a += 2 * a_stride;
        b += 2 * b_stride;
      }
      if (y < height) {
        const uint16x4_t d = vabd_u16(vld1_u16(a), vld1_u16(b));
        acc = sse_widen_add_u32(acc, vmull_u16(d, d));
      }
      scalar_sse += (uint64_t)sse;
      break;
    }
    case 8:
      HIGHBD_SSE_FIXED(8);
      break;
    case 16:
      HIGHBD_SSE_FIXED(16);
      break;
    case 32:
      HIGHBD_SSE_FIXED(32);
      break;
    case 64:
      HIGHBD_SSE_FIXED(64);
      break;
    case 128:
      HIGHBD_SSE_FIXED(128);
      break;
    default: {
      const uint16_t *pa = a;
      const uint16_t *pb = b;
      int pending = 0;
      for (int y = 0; y < height; ++y) {
        int x = 0;
        while (x + 8 <= width) {
          int nvec = (width - x) >> 3;
          const int room = 32 - pending;
          if (nvec > room) nvec = room;
          const int x_end = x + (nvec << 3);
          for (; x < x_end; x += 8) {
            const uint16x8_t d =
                vabdq_u16(vld1q_u16(pa + x), vld1q_u16(pb + x));
            const uint16x4_t dl = vget_low_u16(d);
            const uint16x4_t dh = vget_high_u16(d);
            lo = vmlal_u16(lo, dl, dl);
            hi = vmlal_u16(hi, dh, dh);
          }
          pending += nvec;
          if (pending == 32) {
            acc = sse_widen_add_u32(acc, lo);
            acc = sse_widen_add_u32(acc, hi);
            lo = vdupq_n_u32(0);
            hi = lo;
            pending = 0;
          }
        }
        const int rem = width - x;
        if (rem == 4) {
          const uint16x4_t d = vabd_u16(vld1_u16(pa + x), vld1_u16(pb + x));
          acc = sse_widen_add_u32(acc, vmull_u16(d, d));
        } else if (rem > 0) {
          for (int k = 0; k < rem; ++k) {
            const int diff = (int)pa[x + k] - (int)pb[x + k];
            scalar_sse += (uint64_t)((int64_t)diff * diff);
          }
        }
        pa += a_stride;
        pb += b_stride;
      }
      if (pending > 0) {
        acc = sse_widen_add_u32(acc, lo);
        acc = sse_widen_add_u32(acc, hi);
      }
      break;
    }
  }

  const uint64x1_t sum = vadd_u64(vget_low_u64(acc), vget_high_u64(acc));
  return (int64_t)(vget_lane_u64(sum, 0) + scalar_sse);
}
