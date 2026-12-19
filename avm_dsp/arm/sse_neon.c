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

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

#include "config/avm_dsp_rtcd.h"

static INLINE uint64x2_t sse_widen_add_u32(uint64x2_t acc, uint32x4_t v) {
  return vaddq_u64(acc, vaddl_u32(vget_low_u32(v), vget_high_u32(v)));
}

/* Maximum number of squares of `max_diff`-bounded differences that keep a
 * signed 32-bit lane accumulator in range (the accumulators are widened with
 * unsigned adds, but staying below 2^31 leaves a safe margin and reproduces
 * the existing 128-product interval for 12-bit samples). */
static INLINE int highbd_sse_max_products(int max_diff) {
  return (int)(0x7FFFFFFFULL /
               ((uint64_t)max_diff * (uint64_t)max_diff));
}

/* Fixed-width row chunk using four independent 32-bit accumulator pairs.  Each
 * lane of each pair receives at most 128 products (128 * 4095^2 < 2^32) before
 * widening into the 64-bit accumulator.  Multiple pairs keep enough
 * independent multiply-add chains to cover latency while reducing widening
 * frequency. */
#define HIGHBD_SSE_FIXED4(W)                                                   \
  do {                                                                         \
    const int ppr = (W) / 32;                                                  \
    const int rchunk = max_products / ppr;                                     \
    int y = 0;                                                                 \
    while (y < height) {                                                       \
      const int r = (height - y) < rchunk ? (height - y) : rchunk;             \
      uint32x4_t lo0 = vdupq_n_u32(0), hi0 = lo0;                              \
      uint32x4_t lo1 = lo0, hi1 = lo0, lo2 = lo0, hi2 = lo0;                   \
      uint32x4_t lo3 = lo0, hi3 = lo0;                                         \
      for (int ri = 0; ri < r; ++ri) {                                         \
        const uint16_t *pa = a + (size_t)(y + ri) * a_stride;                  \
        const uint16_t *pb = b + (size_t)(y + ri) * b_stride;                  \
        for (int x = 0; x < (W); x += 32) {                                    \
          const uint16x8_t d0 =                                                \
              vabdq_u16(vld1q_u16(pa + x), vld1q_u16(pb + x));                 \
          const uint16x8_t d1 =                                                \
              vabdq_u16(vld1q_u16(pa + x + 8), vld1q_u16(pb + x + 8));         \
          const uint16x8_t d2 =                                                \
              vabdq_u16(vld1q_u16(pa + x + 16), vld1q_u16(pb + x + 16));       \
          const uint16x8_t d3 =                                                \
              vabdq_u16(vld1q_u16(pa + x + 24), vld1q_u16(pb + x + 24));       \
          lo0 = vmlal_u16(lo0, vget_low_u16(d0), vget_low_u16(d0));            \
          hi0 = vmlal_u16(hi0, vget_high_u16(d0), vget_high_u16(d0));          \
          lo1 = vmlal_u16(lo1, vget_low_u16(d1), vget_low_u16(d1));            \
          hi1 = vmlal_u16(hi1, vget_high_u16(d1), vget_high_u16(d1));          \
          lo2 = vmlal_u16(lo2, vget_low_u16(d2), vget_low_u16(d2));            \
          hi2 = vmlal_u16(hi2, vget_high_u16(d2), vget_high_u16(d2));          \
          lo3 = vmlal_u16(lo3, vget_low_u16(d3), vget_low_u16(d3));            \
          hi3 = vmlal_u16(hi3, vget_high_u16(d3), vget_high_u16(d3));          \
        }                                                                      \
      }                                                                        \
      acc = sse_widen_add_u32(acc, lo0);                                       \
      acc = sse_widen_add_u32(acc, hi0);                                       \
      acc = sse_widen_add_u32(acc, lo1);                                       \
      acc = sse_widen_add_u32(acc, hi1);                                       \
      acc = sse_widen_add_u32(acc, lo2);                                       \
      acc = sse_widen_add_u32(acc, hi2);                                       \
      acc = sse_widen_add_u32(acc, lo3);                                       \
      acc = sse_widen_add_u32(acc, hi3);                                       \
      y += r;                                                                  \
    }                                                                          \
  } while (0)

/* Fixed-width aligned row chunk: `width` is a multiple of 32 and at most
 * 4096.  Each lane of each 32-bit accumulator pair receives at most 128
 * products (128 * 4095^2 < 2^32) before widening into the 64-bit sum. */
static INLINE uint64x2_t highbd_sse_wide_chunk_neon(
    const uint16_t *a, int a_stride, const uint16_t *b, int b_stride,
    int width, int height, uint64x2_t acc, int max_diff) {
  const int chunks = width >> 5;
  const int max_products = highbd_sse_max_products(max_diff);
  int rchunk = max_products / chunks;
  if (rchunk < 1) rchunk = 1;
  int y = 0;
  while (y < height) {
    const int r = (height - y) < rchunk ? (height - y) : rchunk;
    uint32x4_t lo0 = vdupq_n_u32(0), hi0 = lo0;
    uint32x4_t lo1 = lo0, hi1 = lo0, lo2 = lo0, hi2 = lo0;
    uint32x4_t lo3 = lo0, hi3 = lo0;
    for (int ri = 0; ri < r; ++ri) {
      const uint16_t *pa = a + (size_t)(y + ri) * a_stride;
      const uint16_t *pb = b + (size_t)(y + ri) * b_stride;
      for (int x = 0; x < width; x += 32) {
        const uint16x8_t d0 = vabdq_u16(vld1q_u16(pa + x), vld1q_u16(pb + x));
        const uint16x8_t d1 =
            vabdq_u16(vld1q_u16(pa + x + 8), vld1q_u16(pb + x + 8));
        const uint16x8_t d2 =
            vabdq_u16(vld1q_u16(pa + x + 16), vld1q_u16(pb + x + 16));
        const uint16x8_t d3 =
            vabdq_u16(vld1q_u16(pa + x + 24), vld1q_u16(pb + x + 24));
        lo0 = vmlal_u16(lo0, vget_low_u16(d0), vget_low_u16(d0));
        hi0 = vmlal_u16(hi0, vget_high_u16(d0), vget_high_u16(d0));
        lo1 = vmlal_u16(lo1, vget_low_u16(d1), vget_low_u16(d1));
        hi1 = vmlal_u16(hi1, vget_high_u16(d1), vget_high_u16(d1));
        lo2 = vmlal_u16(lo2, vget_low_u16(d2), vget_low_u16(d2));
        hi2 = vmlal_u16(hi2, vget_high_u16(d2), vget_high_u16(d2));
        lo3 = vmlal_u16(lo3, vget_low_u16(d3), vget_low_u16(d3));
        hi3 = vmlal_u16(hi3, vget_high_u16(d3), vget_high_u16(d3));
      }
    }
    acc = sse_widen_add_u32(acc, lo0);
    acc = sse_widen_add_u32(acc, hi0);
    acc = sse_widen_add_u32(acc, lo1);
    acc = sse_widen_add_u32(acc, hi1);
    acc = sse_widen_add_u32(acc, lo2);
    acc = sse_widen_add_u32(acc, hi2);
    acc = sse_widen_add_u32(acc, lo3);
    acc = sse_widen_add_u32(acc, hi3);
    y += r;
  }
  return acc;
}

static int64_t highbd_sse_neon_impl(const uint16_t *a, int a_stride,
                                    const uint16_t *b, int b_stride, int width,
                                    int height, int max_diff) {
  uint64x2_t acc = vdupq_n_u64(0);
  uint32x4_t lo = vdupq_n_u32(0);
  uint32x4_t hi = lo;
  uint64_t scalar_sse = 0;
  const int max_products = highbd_sse_max_products(max_diff);

  switch (width) {
    case 4: {
      int y = 0;
      const int rchunk = max_products > 0 ? max_products : 1;
      while (y < height) {
        const int r = (height - y) < rchunk ? (height - y) : rchunk;
        uint32x4_t sq0 = vdupq_n_u32(0);
        uint32x4_t sq1 = sq0;
        int ri = 0;
        for (; ri + 2 <= r; ri += 2) {
          const uint16x4_t d0 = vabd_u16(
              vld1_u16(a + (size_t)(y + ri) * a_stride),
              vld1_u16(b + (size_t)(y + ri) * b_stride));
          const uint16x4_t d1 = vabd_u16(
              vld1_u16(a + (size_t)(y + ri + 1) * a_stride),
              vld1_u16(b + (size_t)(y + ri + 1) * b_stride));
          sq0 = vaddq_u32(sq0, vmull_u16(d0, d0));
          sq1 = vaddq_u32(sq1, vmull_u16(d1, d1));
        }
        if (ri < r) {
          const uint16x4_t d0 = vabd_u16(
              vld1_u16(a + (size_t)(y + ri) * a_stride),
              vld1_u16(b + (size_t)(y + ri) * b_stride));
          sq0 = vaddq_u32(sq0, vmull_u16(d0, d0));
        }
        acc = sse_widen_add_u32(acc, sq0);
        acc = sse_widen_add_u32(acc, sq1);
        y += r;
      }
      break;
    }
    case 8: {
      int y = 0;
      const int max_rows = 2 * max_products;
      while (y < height) {
        const int r = (height - y) < max_rows ? (height - y) : max_rows;
        uint32x4_t lo0 = vdupq_n_u32(0), hi0 = lo0;
        uint32x4_t lo1 = lo0, hi1 = lo0;
        int ri = 0;
        for (; ri + 2 <= r; ri += 2) {
          const uint16_t *pa0 = a + (size_t)(y + ri) * a_stride;
          const uint16_t *pb0 = b + (size_t)(y + ri) * b_stride;
          const uint16x8_t d0 =
              vabdq_u16(vld1q_u16(pa0), vld1q_u16(pb0));
          const uint16_t *pa1 = pa0 + a_stride;
          const uint16_t *pb1 = pb0 + b_stride;
          const uint16x8_t d1 =
              vabdq_u16(vld1q_u16(pa1), vld1q_u16(pb1));
          lo0 = vmlal_u16(lo0, vget_low_u16(d0), vget_low_u16(d0));
          hi0 = vmlal_u16(hi0, vget_high_u16(d0), vget_high_u16(d0));
          lo1 = vmlal_u16(lo1, vget_low_u16(d1), vget_low_u16(d1));
          hi1 = vmlal_u16(hi1, vget_high_u16(d1), vget_high_u16(d1));
        }
        if (ri < r) {
          const uint16_t *pa0 = a + (size_t)(y + ri) * a_stride;
          const uint16_t *pb0 = b + (size_t)(y + ri) * b_stride;
          const uint16x8_t d0 =
              vabdq_u16(vld1q_u16(pa0), vld1q_u16(pb0));
          lo0 = vmlal_u16(lo0, vget_low_u16(d0), vget_low_u16(d0));
          hi0 = vmlal_u16(hi0, vget_high_u16(d0), vget_high_u16(d0));
        }
        acc = sse_widen_add_u32(acc, lo0);
        acc = sse_widen_add_u32(acc, hi0);
        acc = sse_widen_add_u32(acc, lo1);
        acc = sse_widen_add_u32(acc, hi1);
        y += r;
      }
      break;
    }
    case 16: {
      int y = 0;
      while (y < height) {
        const int r = (height - y) < max_products ? (height - y) : max_products;
        uint32x4_t lo0 = vdupq_n_u32(0), hi0 = lo0;
        uint32x4_t lo1 = lo0, hi1 = lo0;
        for (int ri = 0; ri < r; ++ri) {
          const uint16_t *pa = a + (size_t)(y + ri) * a_stride;
          const uint16_t *pb = b + (size_t)(y + ri) * b_stride;
          const uint16x8_t d0 =
              vabdq_u16(vld1q_u16(pa), vld1q_u16(pb));
          const uint16x8_t d1 =
              vabdq_u16(vld1q_u16(pa + 8), vld1q_u16(pb + 8));
          lo0 = vmlal_u16(lo0, vget_low_u16(d0), vget_low_u16(d0));
          hi0 = vmlal_u16(hi0, vget_high_u16(d0), vget_high_u16(d0));
          lo1 = vmlal_u16(lo1, vget_low_u16(d1), vget_low_u16(d1));
          hi1 = vmlal_u16(hi1, vget_high_u16(d1), vget_high_u16(d1));
        }
        acc = sse_widen_add_u32(acc, lo0);
        acc = sse_widen_add_u32(acc, hi0);
        acc = sse_widen_add_u32(acc, lo1);
        acc = sse_widen_add_u32(acc, hi1);
        y += r;
      }
      break;
    }
    case 32:
      HIGHBD_SSE_FIXED4(32);
      break;
    case 64:
      HIGHBD_SSE_FIXED4(64);
      break;
    case 128:
      HIGHBD_SSE_FIXED4(128);
      break;
    default: {
      if ((width & 31) == 0) {
        if (width <= 4096) {
          acc = highbd_sse_wide_chunk_neon(a, a_stride, b, b_stride, width,
                                           height, acc, max_diff);
        } else {
          /* Split wide rows into at most 4096-pixel aligned chunks and add
           * each chunk total in 64 bits. */
          for (int x = 0; x < width; x += 4096) {
            const int cw = (width - x) < 4096 ? (width - x) : 4096;
            acc = highbd_sse_wide_chunk_neon(a + x, a_stride, b + x, b_stride,
                                             cw, height, acc, max_diff);
          }
        }
        break;
      }
      const uint16_t *pa = a;
      const uint16_t *pb = b;
      const int pending_limit = max_diff > 1023 ? 32 : max_products;
      int pending = 0;
      for (int y = 0; y < height; ++y) {
        int x = 0;
        while (x + 8 <= width) {
          int nvec = (width - x) >> 3;
          const int room = pending_limit - pending;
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
          if (pending == pending_limit) {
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

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
static int highbd_sse_dotprod_cached(void) {
  static int cached = -1;
  int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
  if (v >= 0) return v;
#if defined(__APPLE__)
  int feat = 0;
  size_t len = sizeof(feat);
  v = (sysctlbyname("hw.optional.arm.FEAT_DotProd", &feat, &len, NULL, 0) ==
           0 &&
       feat != 0);
#elif defined(__linux__)
  v = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#else
  v = 0;
#endif
  __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
  return v;
}

int avm_highbd_sse_neon_have_dotprod(void) {
  return highbd_sse_dotprod_cached();
}

static INLINE uint8x16_t highbd_sse_diff16_u8(const uint16_t *pa,
                                              const uint16_t *pb) {
  const uint16x8_t d0 = vabdq_u16(vld1q_u16(pa), vld1q_u16(pb));
  const uint16x8_t d1 = vabdq_u16(vld1q_u16(pa + 8), vld1q_u16(pb + 8));
  return vcombine_u8(vmovn_u16(d0), vmovn_u16(d1));
}

/* Leaf kernels for certified eight-bit planes: every absolute difference fits
 * in a byte, so narrow losslessly and accumulate 16 products per UDOT.  Each
 * epoch is bounded to at most 16384 pixels (<= 4096 products per 32-bit lane,
 * far below 2^31).  Width classes are separate noinline functions so the
 * hot loops avoid callee-saved register spills. */
#define AVM_NOINLINE __attribute__((noinline))
#define SSE8_ARGS                                                              \
  const uint16_t *a, int a_stride, const uint16_t *b, int b_stride, int width, \
      int height

static AVM_NOINLINE int64_t highbd_sse_bits8_wmult16(SSE8_ARGS) {
  uint64x2_t acc64 = vdupq_n_u64(0);
  int max_rows = 16384 / width;
  if (max_rows < 1) max_rows = 1;
  int y = 0;
  while (y < height) {
    int rows = height - y;
    if (rows > max_rows) rows = max_rows;
    uint32x4_t acc0 = vdupq_n_u32(0), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    const uint16_t *pa = a + (size_t)y * a_stride;
    const uint16_t *pb = b + (size_t)y * b_stride;
    if (width == 32) {
      int ri = 0;
      for (; ri + 2 <= rows; ri += 2) {
        const uint8x16_t d0 = highbd_sse_diff16_u8(pa, pb);
        const uint8x16_t d1 = highbd_sse_diff16_u8(pa + 16, pb + 16);
        acc0 = vdotq_u32(acc0, d0, d0);
        acc1 = vdotq_u32(acc1, d1, d1);
        const uint16_t *pa1 = pa + a_stride;
        const uint16_t *pb1 = pb + b_stride;
        const uint8x16_t d2 = highbd_sse_diff16_u8(pa1, pb1);
        const uint8x16_t d3 = highbd_sse_diff16_u8(pa1 + 16, pb1 + 16);
        acc2 = vdotq_u32(acc2, d2, d2);
        acc3 = vdotq_u32(acc3, d3, d3);
        pa += 2 * a_stride;
        pb += 2 * b_stride;
      }
      if (ri < rows) {
        const uint8x16_t d0 = highbd_sse_diff16_u8(pa, pb);
        const uint8x16_t d1 = highbd_sse_diff16_u8(pa + 16, pb + 16);
        acc0 = vdotq_u32(acc0, d0, d0);
        acc1 = vdotq_u32(acc1, d1, d1);
      }
    } else {
      for (int ri = 0; ri < rows; ++ri) {
        int x = 0;
        for (; x + 64 <= width; x += 64) {
          const uint8x16_t d0 = highbd_sse_diff16_u8(pa + x, pb + x);
          const uint8x16_t d1 = highbd_sse_diff16_u8(pa + x + 16, pb + x + 16);
          const uint8x16_t d2 = highbd_sse_diff16_u8(pa + x + 32, pb + x + 32);
          const uint8x16_t d3 = highbd_sse_diff16_u8(pa + x + 48, pb + x + 48);
          acc0 = vdotq_u32(acc0, d0, d0);
          acc1 = vdotq_u32(acc1, d1, d1);
          acc2 = vdotq_u32(acc2, d2, d2);
          acc3 = vdotq_u32(acc3, d3, d3);
        }
        for (; x + 32 <= width; x += 32) {
          const uint8x16_t d0 = highbd_sse_diff16_u8(pa + x, pb + x);
          const uint8x16_t d1 = highbd_sse_diff16_u8(pa + x + 16, pb + x + 16);
          acc0 = vdotq_u32(acc0, d0, d0);
          acc1 = vdotq_u32(acc1, d1, d1);
        }
        if (x < width) {
          const uint8x16_t d0 = highbd_sse_diff16_u8(pa + x, pb + x);
          acc0 = vdotq_u32(acc0, d0, d0);
        }
        pa += a_stride;
        pb += b_stride;
      }
    }
    if (width <= 16384) {
      /* An epoch holds at most 16384 pixels, so all four word chains total
       * less than 16384 * 255^2 and can be merged before one widening. */
      const uint32x4_t sum =
          vaddq_u32(vaddq_u32(acc0, acc1), vaddq_u32(acc2, acc3));
      acc64 = vaddq_u64(acc64, vpaddlq_u32(sum));
    } else {
      acc64 = vaddq_u64(acc64, vpaddlq_u32(acc0));
      acc64 = vaddq_u64(acc64, vpaddlq_u32(acc1));
      acc64 = vaddq_u64(acc64, vpaddlq_u32(acc2));
      acc64 = vaddq_u64(acc64, vpaddlq_u32(acc3));
    }
    y += rows;
  }
#if defined(__aarch64__)
  return (int64_t)vaddvq_u64(acc64);
#else
  return (int64_t)(vgetq_lane_u64(acc64, 0) + vgetq_lane_u64(acc64, 1));
#endif
}

static AVM_NOINLINE int64_t highbd_sse_bits8_scalar(SSE8_ARGS) {
  uint64_t scalar = 0;
  for (int y = 0; y < height; ++y) {
    const uint16_t *pa = a + (size_t)y * a_stride;
    const uint16_t *pb = b + (size_t)y * b_stride;
    for (int x = 0; x < width; ++x) {
      const int diff = (int)pa[x] - (int)pb[x];
      scalar += (uint64_t)(diff * diff);
    }
  }
  return (int64_t)scalar;
}

int64_t avm_highbd_sse_neon_bits8_dotprod(const uint16_t *a, int a_stride,
                                          const uint16_t *b, int b_stride,
                                          int width, int height) {
  if (width >= 32 && (width & 15) == 0)
    return highbd_sse_bits8_wmult16(a, a_stride, b, b_stride, width, height);
  return highbd_sse_bits8_scalar(a, a_stride, b, b_stride, width, height);
}
#endif

int64_t avm_highbd_sse_neon(const uint16_t *a, int a_stride, const uint16_t *b,
                            int b_stride, int width, int height) {
  return highbd_sse_neon_impl(a, a_stride, b, b_stride, width, height, 4095);
}

/* Encoder entry for callers that can certify the sample bit depth: pixels
 * are in [0, (1 << bd) - 1], so 32-bit accumulators can hold more products
 * before widening.  Unknown depths keep the full 12-bit intervals. */
int64_t avm_highbd_sse_neon_bd(const uint16_t *a, int a_stride,
                               const uint16_t *b, int b_stride, int width,
                               int height, int bd) {
  int max_diff;
  switch (bd) {
    case 8:
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
      if (width >= 32 && (width & 15) == 0 && highbd_sse_dotprod_cached()) {
        return avm_highbd_sse_neon_bits8_dotprod(a, a_stride, b, b_stride,
                                                 width, height);
      }
#endif
      max_diff = 255;
      break;
    case 10: max_diff = 1023; break;
    case 12: max_diff = 4095; break;
    default:
      return highbd_sse_neon_impl(a, a_stride, b, b_stride, width, height,
                                  4095);
  }
  return highbd_sse_neon_impl(a, a_stride, b, b_stride, width, height,
                              max_diff);
}

int64_t avm_highbd_sse_neon_bits8(const uint16_t *a, int a_stride,
                                  const uint16_t *b, int b_stride, int width,
                                  int height) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  if (width >= 32 && (width & 15) == 0 && highbd_sse_dotprod_cached()) {
    return avm_highbd_sse_neon_bits8_dotprod(a, a_stride, b, b_stride, width,
                                             height);
  }
#endif
  return highbd_sse_neon_impl(a, a_stride, b, b_stride, width, height, 255);
}
