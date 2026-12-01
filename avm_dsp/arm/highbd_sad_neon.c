/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved.
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include <arm_neon.h>
#include <stdint.h>

#include "config/avm_config.h"
#include "config/avm_dsp_rtcd.h"

#if CONFIG_AV2_ENCODER

/* Sum of absolute differences of a width x height block, width a multiple of
 * 4.  Every pixel is 16 bit, the difference of two is at most 65535, and the
 * per-lane 32-bit accumulators cannot overflow for any block size: the worst
 * case (256 x 256) sums ~6.7e8 before the x2 of the caller.
 *
 * Four rows are walked together and each row feeds two accumulators (one per
 * half of a 16-pixel step), so eight independent vpadalq_u16 chains hide its
 * latency.  With a single accumulator the loop is latency-bound and comes out
 * ~2.5x slower than the auto-vectorised C; with eight it is 1.3-1.4x faster
 * at 256x256 and ~2x at 128x128 / 64x64 (C's vectoriser unrolls less well on
 * the smaller sizes). */
static INLINE uint32_t highbd_sad_neon(const uint16_t *src, int src_stride,
                                       const uint16_t *ref, int ref_stride,
                                       int width, int height) {
  uint32x4_t s0 = vdupq_n_u32(0);
  uint32x4_t s1 = s0, s2 = s0, s3 = s0;
  uint32x4_t t0 = s0, t1 = s0, t2 = s0, t3 = s0;
  int y = 0;

  for (; y + 4 <= height; y += 4) {
    const uint16_t *r0 = src;
    const uint16_t *r1 = src + src_stride;
    const uint16_t *r2 = src + 2 * src_stride;
    const uint16_t *r3 = src + 3 * src_stride;
    const uint16_t *q0 = ref;
    const uint16_t *q1 = ref + ref_stride;
    const uint16_t *q2 = ref + 2 * ref_stride;
    const uint16_t *q3 = ref + 3 * ref_stride;
    int x = 0;
    for (; x + 16 <= width; x += 16) {
      s0 = vpadalq_u16(s0, vabdq_u16(vld1q_u16(r0 + x), vld1q_u16(q0 + x)));
      s1 = vpadalq_u16(s1, vabdq_u16(vld1q_u16(r1 + x), vld1q_u16(q1 + x)));
      s2 = vpadalq_u16(s2, vabdq_u16(vld1q_u16(r2 + x), vld1q_u16(q2 + x)));
      s3 = vpadalq_u16(s3, vabdq_u16(vld1q_u16(r3 + x), vld1q_u16(q3 + x)));
      t0 = vpadalq_u16(t0,
                       vabdq_u16(vld1q_u16(r0 + x + 8), vld1q_u16(q0 + x + 8)));
      t1 = vpadalq_u16(t1,
                       vabdq_u16(vld1q_u16(r1 + x + 8), vld1q_u16(q1 + x + 8)));
      t2 = vpadalq_u16(t2,
                       vabdq_u16(vld1q_u16(r2 + x + 8), vld1q_u16(q2 + x + 8)));
      t3 = vpadalq_u16(t3,
                       vabdq_u16(vld1q_u16(r3 + x + 8), vld1q_u16(q3 + x + 8)));
    }
    for (; x + 8 <= width; x += 8) {
      s0 = vpadalq_u16(s0, vabdq_u16(vld1q_u16(r0 + x), vld1q_u16(q0 + x)));
      s1 = vpadalq_u16(s1, vabdq_u16(vld1q_u16(r1 + x), vld1q_u16(q1 + x)));
      s2 = vpadalq_u16(s2, vabdq_u16(vld1q_u16(r2 + x), vld1q_u16(q2 + x)));
      s3 = vpadalq_u16(s3, vabdq_u16(vld1q_u16(r3 + x), vld1q_u16(q3 + x)));
    }
    if (x < width) { /* width % 8 == 4 */
      s0 = vaddw_u16(s0, vabd_u16(vld1_u16(r0 + x), vld1_u16(q0 + x)));
      s1 = vaddw_u16(s1, vabd_u16(vld1_u16(r1 + x), vld1_u16(q1 + x)));
      s2 = vaddw_u16(s2, vabd_u16(vld1_u16(r2 + x), vld1_u16(q2 + x)));
      s3 = vaddw_u16(s3, vabd_u16(vld1_u16(r3 + x), vld1_u16(q3 + x)));
    }
    src += 4 * src_stride;
    ref += 4 * ref_stride;
  }
  for (; y < height; ++y) {
    int x = 0;
    for (; x + 16 <= width; x += 16) {
      s0 = vpadalq_u16(s0, vabdq_u16(vld1q_u16(src + x), vld1q_u16(ref + x)));
      t0 = vpadalq_u16(t0, vabdq_u16(vld1q_u16(src + x + 8),
                                     vld1q_u16(ref + x + 8)));
    }
    for (; x + 8 <= width; x += 8)
      s0 = vpadalq_u16(s0, vabdq_u16(vld1q_u16(src + x), vld1q_u16(ref + x)));
    if (x < width)
      s0 = vaddw_u16(s0, vabd_u16(vld1_u16(src + x), vld1_u16(ref + x)));
    src += src_stride;
    ref += ref_stride;
  }

  const uint32x4_t sum =
      vaddq_u32(vaddq_u32(vaddq_u32(s0, s1), vaddq_u32(s2, s3)),
                vaddq_u32(vaddq_u32(t0, t1), vaddq_u32(t2, t3)));
#if defined(__aarch64__)
  return vaddvq_u32(sum);
#else
  const uint32x2_t s = vadd_u32(vget_low_u32(sum), vget_high_u32(sum));
  return vget_lane_u32(vpadd_u32(s, s), 0);
#endif
}

/* Skip SAD: every other row, starting at row 0, doubled.  Identical result to
 * the C version in avm_dsp/sad4d.c (2 * highbd_sad(src, 2 * src_stride, ...,
 * height / 2)). */
#define highbd_sad_skip_neon(m, n)                                            \
  unsigned int avm_highbd_sad_skip_##m##x##n##_neon(                          \
      const uint16_t *src, int src_stride, const uint16_t *ref,               \
      int ref_stride) {                                                       \
    return 2 * highbd_sad_neon(src, 2 * src_stride, ref, 2 * ref_stride, (m), \
                               (n) / 2);                                      \
  }

#define highbd_sad_skip_x4d_neon(m, n)                                        \
  void avm_highbd_sad_skip_##m##x##n##x4d_neon(                               \
      const uint16_t *src, int src_stride, const uint16_t *const ref_array[], \
      int ref_stride, uint32_t *sad_array) {                                  \
    for (int i = 0; i < 4; ++i) {                                             \
      sad_array[i] = 2 * highbd_sad_neon(src, 2 * src_stride, ref_array[i],   \
                                         2 * ref_stride, (m), (n) / 2);       \
    }                                                                         \
  }

highbd_sad_skip_neon(256, 256);
highbd_sad_skip_neon(256, 128);
highbd_sad_skip_neon(128, 256);
highbd_sad_skip_neon(128, 128);
highbd_sad_skip_neon(128, 64);
highbd_sad_skip_neon(64, 128);
highbd_sad_skip_neon(64, 64);
highbd_sad_skip_neon(64, 32);
highbd_sad_skip_neon(32, 64);
highbd_sad_skip_neon(32, 32);
highbd_sad_skip_neon(32, 16);
highbd_sad_skip_neon(16, 64);
highbd_sad_skip_neon(16, 32);
highbd_sad_skip_neon(16, 16);
highbd_sad_skip_neon(16, 8);
highbd_sad_skip_neon(8, 16);
highbd_sad_skip_neon(8, 8);
highbd_sad_skip_neon(4, 8);
highbd_sad_skip_neon(4, 16);
highbd_sad_skip_neon(16, 4);
highbd_sad_skip_neon(8, 32);
highbd_sad_skip_neon(32, 8);
highbd_sad_skip_neon(64, 16);
highbd_sad_skip_neon(4, 32);
highbd_sad_skip_neon(32, 4);
highbd_sad_skip_neon(8, 64);
highbd_sad_skip_neon(64, 8);
highbd_sad_skip_neon(4, 64);
highbd_sad_skip_neon(64, 4);

highbd_sad_skip_x4d_neon(256, 256);
highbd_sad_skip_x4d_neon(256, 128);
highbd_sad_skip_x4d_neon(128, 256);
highbd_sad_skip_x4d_neon(128, 128);
highbd_sad_skip_x4d_neon(128, 64);
highbd_sad_skip_x4d_neon(64, 128);
highbd_sad_skip_x4d_neon(64, 64);
highbd_sad_skip_x4d_neon(64, 32);
highbd_sad_skip_x4d_neon(32, 64);
highbd_sad_skip_x4d_neon(32, 32);
highbd_sad_skip_x4d_neon(32, 16);
highbd_sad_skip_x4d_neon(16, 32);
highbd_sad_skip_x4d_neon(16, 16);
highbd_sad_skip_x4d_neon(16, 8);
highbd_sad_skip_x4d_neon(8, 16);
highbd_sad_skip_x4d_neon(8, 8);
highbd_sad_skip_x4d_neon(4, 8);
highbd_sad_skip_x4d_neon(4, 16);
highbd_sad_skip_x4d_neon(16, 4);
highbd_sad_skip_x4d_neon(8, 32);
highbd_sad_skip_x4d_neon(32, 8);
highbd_sad_skip_x4d_neon(16, 64);
highbd_sad_skip_x4d_neon(64, 16);
highbd_sad_skip_x4d_neon(4, 32);
highbd_sad_skip_x4d_neon(32, 4);
highbd_sad_skip_x4d_neon(8, 64);
highbd_sad_skip_x4d_neon(64, 8);
highbd_sad_skip_x4d_neon(4, 64);
highbd_sad_skip_x4d_neon(64, 4);

#endif  // CONFIG_AV2_ENCODER
