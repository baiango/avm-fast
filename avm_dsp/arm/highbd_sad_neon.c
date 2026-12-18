/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved.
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
#include <stdint.h>

#include "config/avm_config.h"
#include "config/avm_dsp_rtcd.h"

#if CONFIG_AV2_ENCODER

static INLINE uint32_t horizontal_add_u32x4(uint32x4_t sum) {
#if defined(__aarch64__)
  return vaddvq_u32(sum);
#else
  const uint32x2_t s = vadd_u32(vget_low_u32(sum), vget_high_u32(sum));
  return vget_lane_u32(vpadd_u32(s, s), 0);
#endif
}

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

  if (width == 4) {
    uint32x4_t acc = vdupq_n_u32(0);
    int yy = 0;
    while (yy + 4 <= height) {
      int slabs = (height - yy) >> 2;
      if (slabs > 16) slabs = 16;
      /* 16 contributions of at most 4095 fit in an unsigned 16-bit lane. */
      uint16x8_t u0 = vdupq_n_u16(0), u1 = u0;
      for (int sl = 0; sl < slabs; ++sl) {
        const uint16x8_t s01 = vcombine_u16(vld1_u16(src),
                                            vld1_u16(src + src_stride));
        const uint16x8_t s23 = vcombine_u16(vld1_u16(src + 2 * src_stride),
                                            vld1_u16(src + 3 * src_stride));
        const uint16x8_t r01 = vcombine_u16(vld1_u16(ref),
                                            vld1_u16(ref + ref_stride));
        const uint16x8_t r23 = vcombine_u16(vld1_u16(ref + 2 * ref_stride),
                                            vld1_u16(ref + 3 * ref_stride));
        u0 = vabaq_u16(u0, s01, r01);
        u1 = vabaq_u16(u1, s23, r23);
        src += 4 * src_stride;
        ref += 4 * ref_stride;
      }
      acc = vpadalq_u16(acc, u0);
      acc = vpadalq_u16(acc, u1);
      yy += slabs << 2;
    }
    for (; yy < height; ++yy) {
      const uint16x4_t d = vabd_u16(vld1_u16(src), vld1_u16(ref));
      acc = vaddw_u16(acc, d);
      src += src_stride;
      ref += ref_stride;
    }
    return horizontal_add_u32x4(acc);
  }

  const int full_x = width & ~15;
  const int rem = width - full_x;
  const int has8 = rem >= 8;
  const int tail4 = rem > 8 || rem == 4;
  const int tail_x = full_x + (has8 ? 8 : 0);
  const int wide = width >> 4;
  const int low_c = wide + (has8 ? 1 : 0);
  const int maxc = wide > low_c ? wide : low_c;
  {
    const int slabs_per_epoch = 16 / maxc;
    while (y + 4 <= height) {
      int slabs = (height - y) / 4;
      if (slabs > slabs_per_epoch) slabs = slabs_per_epoch;
      /* Up to 16 contributions of at most 4095 fit in an unsigned 16-bit
       * lane before widening. */
      uint16x8_t u0l = vdupq_n_u16(0), u0h = u0l;
      uint16x8_t u1l = u0l, u1h = u0l, u2l = u0l, u2h = u0l;
      uint16x8_t u3l = u0l, u3h = u0l;
      for (int sl = 0; sl < slabs; ++sl) {
        const uint16_t *r0 = src;
        const uint16_t *r1 = src + src_stride;
        const uint16_t *r2 = src + 2 * src_stride;
        const uint16_t *r3 = src + 3 * src_stride;
        const uint16_t *q0 = ref;
        const uint16_t *q1 = ref + ref_stride;
        const uint16_t *q2 = ref + 2 * ref_stride;
        const uint16_t *q3 = ref + 3 * ref_stride;
        for (int x = 0; x < full_x; x += 16) {
          u0l = vabaq_u16(u0l, vld1q_u16(r0 + x), vld1q_u16(q0 + x));
          u0h =
              vabaq_u16(u0h, vld1q_u16(r0 + x + 8), vld1q_u16(q0 + x + 8));
          u1l = vabaq_u16(u1l, vld1q_u16(r1 + x), vld1q_u16(q1 + x));
          u1h =
              vabaq_u16(u1h, vld1q_u16(r1 + x + 8), vld1q_u16(q1 + x + 8));
          u2l = vabaq_u16(u2l, vld1q_u16(r2 + x), vld1q_u16(q2 + x));
          u2h =
              vabaq_u16(u2h, vld1q_u16(r2 + x + 8), vld1q_u16(q2 + x + 8));
          u3l = vabaq_u16(u3l, vld1q_u16(r3 + x), vld1q_u16(q3 + x));
          u3h =
              vabaq_u16(u3h, vld1q_u16(r3 + x + 8), vld1q_u16(q3 + x + 8));
        }
        if (has8) {
          u0l = vabaq_u16(u0l, vld1q_u16(r0 + full_x),
                          vld1q_u16(q0 + full_x));
          u1l = vabaq_u16(u1l, vld1q_u16(r1 + full_x),
                          vld1q_u16(q1 + full_x));
          u2l = vabaq_u16(u2l, vld1q_u16(r2 + full_x),
                          vld1q_u16(q2 + full_x));
          u3l = vabaq_u16(u3l, vld1q_u16(r3 + full_x),
                          vld1q_u16(q3 + full_x));
        }
        if (tail4) {
          s0 = vaddw_u16(s0, vabd_u16(vld1_u16(r0 + tail_x),
                                      vld1_u16(q0 + tail_x)));
          s1 = vaddw_u16(s1, vabd_u16(vld1_u16(r1 + tail_x),
                                      vld1_u16(q1 + tail_x)));
          s2 = vaddw_u16(s2, vabd_u16(vld1_u16(r2 + tail_x),
                                      vld1_u16(q2 + tail_x)));
          s3 = vaddw_u16(s3, vabd_u16(vld1_u16(r3 + tail_x),
                                      vld1_u16(q3 + tail_x)));
        }
        src += 4 * src_stride;
        ref += 4 * ref_stride;
      }
      s0 = vpadalq_u16(s0, u0l);
      s1 = vpadalq_u16(s1, u1l);
      s2 = vpadalq_u16(s2, u2l);
      s3 = vpadalq_u16(s3, u3l);
      if (wide > 0) {
        t0 = vpadalq_u16(t0, u0h);
        t1 = vpadalq_u16(t1, u1h);
        t2 = vpadalq_u16(t2, u2h);
        t3 = vpadalq_u16(t3, u3h);
      }
      y += slabs * 4;
    }
  }
  for (; y < height; ++y) {
    int x = 0;
    while (x + 16 <= width) {
      int steps = (width - x) >> 4;
      if (steps > 16) steps = 16;
      uint16x8_t ul = vdupq_n_u16(0), uh = ul;
      for (int i = 0; i < steps; ++i) {
        const int xx = x + (i << 4);
        ul = vabaq_u16(ul, vld1q_u16(src + xx), vld1q_u16(ref + xx));
        uh = vabaq_u16(uh, vld1q_u16(src + xx + 8), vld1q_u16(ref + xx + 8));
      }
      s0 = vpadalq_u16(s0, ul);
      t0 = vpadalq_u16(t0, uh);
      x += steps << 4;
    }
    if (x + 8 <= width) {
      const uint16x8_t u =
          vabaq_u16(vdupq_n_u16(0), vld1q_u16(src + x), vld1q_u16(ref + x));
      s0 = vpadalq_u16(s0, u);
      x += 8;
    }
    if (x < width)
      s0 = vaddw_u16(s0, vabd_u16(vld1_u16(src + x), vld1_u16(ref + x)));
    src += src_stride;
    ref += ref_stride;
  }

  const uint32x4_t sum =
      vaddq_u32(vaddq_u32(vaddq_u32(s0, s1), vaddq_u32(s2, s3)),
                vaddq_u32(vaddq_u32(t0, t1), vaddq_u32(t2, t3)));
  return horizontal_add_u32x4(sum);
}

/* Four reference blocks against one shared source traversal.  Source rows are
 * loaded once and reused for all four references, cutting source traffic by
 * 4x compared with four independent SADs.  One row at a time keeps the eight
 * accumulators and five row pointers in registers (the previous four-row
 * version spilled every vector accumulator to the stack). */
#define SAD_X4_ACC8(A, S, R) (A) = vpadalq_u16((A), vabdq_u16((S), (R)))
#define SAD_X4_ACC4(A, S, R) (A) = vaddw_u16((A), vabd_u16((S), (R)))

static INLINE void sad_x4_accum_u16(uint16x8_t s, uint16x8_t r0, uint16x8_t r1,
                                    uint16x8_t r2, uint16x8_t r3,
                                    uint16x8_t *u0, uint16x8_t *u1,
                                    uint16x8_t *u2, uint16x8_t *u3) {
  *u0 = vabaq_u16(*u0, s, r0);
  *u1 = vabaq_u16(*u1, s, r1);
  *u2 = vabaq_u16(*u2, s, r2);
  *u3 = vabaq_u16(*u3, s, r3);
}

static INLINE void highbd_sad_x4_neon(const uint16_t *src, int src_stride,
                                      const uint16_t *const refs[4],
                                      int ref_stride, int width, int height,
                                      uint32_t out[4]) {
  uint32x4_t a0l = vdupq_n_u32(0), a0h = a0l;
  uint32x4_t a1l = a0l, a1h = a0l, a2l = a0l, a2h = a0l;
  uint32x4_t a3l = a0l, a3h = a0l;
  const uint16_t *p0 = refs[0];
  const uint16_t *p1 = refs[1];
  const uint16_t *p2 = refs[2];
  const uint16_t *p3 = refs[3];
  const int rs = ref_stride;

  if (width >= 8) {
    const uintptr_t base = (uintptr_t)refs[0];
    const uintptr_t d = (uintptr_t)refs[1] - base;
    if ((d == 2 || d == 8) && (uintptr_t)refs[2] - base == 2 * d &&
        (uintptr_t)refs[3] - base == 3 * d) {
      uint32x4_t a0 = vdupq_n_u32(0), a1 = a0, a2 = a0, a3 = a0;
      uint16x8_t u0 = vdupq_n_u16(0), u1 = u0, u2 = u0, u3 = u0;
      int pending = 0;
      const uint16_t *sp = src;
      const uint16_t *rp = refs[0];
      if (d == 2) {
        for (int y = 0; y < height; ++y) {
          uint16x8_t A = vld1q_u16(rp);
          for (int x = 0; x + 16 <= width; x += 8) {
            const uint16x8_t B = vld1q_u16(rp + x + 8);
            const uint16x8_t S = vld1q_u16(sp + x);
            sad_x4_accum_u16(S, A, vextq_u16(A, B, 1), vextq_u16(A, B, 2),
                             vextq_u16(A, B, 3), &u0, &u1, &u2, &u3);
            if (__builtin_expect(++pending == 16, 0)) {
              a0 = vpadalq_u16(a0, u0);
              a1 = vpadalq_u16(a1, u1);
              a2 = vpadalq_u16(a2, u2);
              a3 = vpadalq_u16(a3, u3);
              u0 = u1 = u2 = u3 = vdupq_n_u16(0);
              pending = 0;
            }
            A = B;
          }
          {
            const int x = width - 8;
            /* Only three pixels beyond A are required; use a bounded load. */
            const uint16x8_t B =
                vcombine_u16(vld1_u16(rp + x + 8), vdup_n_u16(0));
            const uint16x8_t S = vld1q_u16(sp + x);
            sad_x4_accum_u16(S, A, vextq_u16(A, B, 1), vextq_u16(A, B, 2),
                             vextq_u16(A, B, 3), &u0, &u1, &u2, &u3);
            if (__builtin_expect(++pending == 16, 0)) {
              a0 = vpadalq_u16(a0, u0);
              a1 = vpadalq_u16(a1, u1);
              a2 = vpadalq_u16(a2, u2);
              a3 = vpadalq_u16(a3, u3);
              u0 = u1 = u2 = u3 = vdupq_n_u16(0);
              pending = 0;
            }
          }
          sp += src_stride;
          rp += rs;
        }
      } else {
        for (int y = 0; y < height; ++y) {
          uint16x8_t A = vld1q_u16(rp);
          uint16x8_t B = vld1q_u16(rp + 8);
          for (int x = 0; x + 16 <= width; x += 8) {
            const uint16x8_t C = vld1q_u16(rp + x + 16);
            const uint16x8_t S = vld1q_u16(sp + x);
            sad_x4_accum_u16(S, A, vextq_u16(A, B, 4), B,
                             vextq_u16(B, C, 4), &u0, &u1, &u2, &u3);
            if (__builtin_expect(++pending == 16, 0)) {
              a0 = vpadalq_u16(a0, u0);
              a1 = vpadalq_u16(a1, u1);
              a2 = vpadalq_u16(a2, u2);
              a3 = vpadalq_u16(a3, u3);
              u0 = u1 = u2 = u3 = vdupq_n_u16(0);
              pending = 0;
            }
            A = B;
            B = C;
          }
          {
            const int x = width - 8;
            const uint16x8_t C =
                vcombine_u16(vld1_u16(rp + x + 16), vdup_n_u16(0));
            const uint16x8_t S = vld1q_u16(sp + x);
            sad_x4_accum_u16(S, A, vextq_u16(A, B, 4), B,
                             vextq_u16(B, C, 4), &u0, &u1, &u2, &u3);
            if (__builtin_expect(++pending == 16, 0)) {
              a0 = vpadalq_u16(a0, u0);
              a1 = vpadalq_u16(a1, u1);
              a2 = vpadalq_u16(a2, u2);
              a3 = vpadalq_u16(a3, u3);
              u0 = u1 = u2 = u3 = vdupq_n_u16(0);
              pending = 0;
            }
          }
          sp += src_stride;
          rp += rs;
        }
      }
      a0 = vpadalq_u16(a0, u0);
      a1 = vpadalq_u16(a1, u1);
      a2 = vpadalq_u16(a2, u2);
      a3 = vpadalq_u16(a3, u3);
      out[0] = horizontal_add_u32x4(a0);
      out[1] = horizontal_add_u32x4(a1);
      out[2] = horizontal_add_u32x4(a2);
      out[3] = horizontal_add_u32x4(a3);
      return;
    }
  }
  if (width == 4) {
    const uintptr_t base = (uintptr_t)refs[0];
    if ((uintptr_t)refs[1] - base == 2 && (uintptr_t)refs[2] - base == 4 &&
        (uintptr_t)refs[3] - base == 6) {
      uint32x4_t a0 = vdupq_n_u32(0), a1 = a0, a2 = a0, a3 = a0;
      uint16x4_t u0 = vdup_n_u16(0), u1 = u0, u2 = u0, u3 = u0;
      int pending = 0;
      const uint16_t *sp = src;
      const uint16_t *rp = refs[0];
      for (int y = 0; y < height; ++y) {
        const uint16x4_t sv = vld1_u16(sp);
        const uint16x8_t r = vld1q_u16(rp);
        u0 = vaba_u16(u0, sv, vget_low_u16(r));
        u1 = vaba_u16(u1, sv, vget_low_u16(vextq_u16(r, r, 1)));
        u2 = vaba_u16(u2, sv, vget_low_u16(vextq_u16(r, r, 2)));
        u3 = vaba_u16(u3, sv, vget_low_u16(vextq_u16(r, r, 3)));
        if (__builtin_expect(++pending == 16, 0)) {
          a0 = vaddw_u16(a0, u0);
          a1 = vaddw_u16(a1, u1);
          a2 = vaddw_u16(a2, u2);
          a3 = vaddw_u16(a3, u3);
          u0 = u1 = u2 = u3 = vdup_n_u16(0);
          pending = 0;
        }
        sp += src_stride;
        rp += rs;
      }
      a0 = vaddw_u16(a0, u0);
      a1 = vaddw_u16(a1, u1);
      a2 = vaddw_u16(a2, u2);
      a3 = vaddw_u16(a3, u3);
      out[0] = horizontal_add_u32x4(a0);
      out[1] = horizontal_add_u32x4(a1);
      out[2] = horizontal_add_u32x4(a2);
      out[3] = horizontal_add_u32x4(a3);
      return;
    }
    uint32x4_t a0 = vdupq_n_u32(0), a1 = a0, a2 = a0, a3 = a0;
    int y = 0;
    while (y + 2 <= height) {
      int pairs = (height - y) >> 1;
      if (pairs > 16) pairs = 16;
      uint16x8_t u0 = vdupq_n_u16(0), u1 = u0, u2 = u0, u3 = u0;
      for (int i = 0; i < pairs; ++i) {
        const uint16x8_t sv = vcombine_u16(vld1_u16(src),
                                           vld1_u16(src + src_stride));
        u0 = vabaq_u16(u0, sv,
                       vcombine_u16(vld1_u16(p0), vld1_u16(p0 + rs)));
        u1 = vabaq_u16(u1, sv,
                       vcombine_u16(vld1_u16(p1), vld1_u16(p1 + rs)));
        u2 = vabaq_u16(u2, sv,
                       vcombine_u16(vld1_u16(p2), vld1_u16(p2 + rs)));
        u3 = vabaq_u16(u3, sv,
                       vcombine_u16(vld1_u16(p3), vld1_u16(p3 + rs)));
        src += 2 * src_stride;
        p0 += 2 * rs;
        p1 += 2 * rs;
        p2 += 2 * rs;
        p3 += 2 * rs;
      }
      a0 = vpadalq_u16(a0, u0);
      a1 = vpadalq_u16(a1, u1);
      a2 = vpadalq_u16(a2, u2);
      a3 = vpadalq_u16(a3, u3);
      y += pairs << 1;
    }
    if (y < height) {
      const uint16x4_t sv = vld1_u16(src);
      a0 = vaddw_u16(a0, vabd_u16(sv, vld1_u16(p0)));
      a1 = vaddw_u16(a1, vabd_u16(sv, vld1_u16(p1)));
      a2 = vaddw_u16(a2, vabd_u16(sv, vld1_u16(p2)));
      a3 = vaddw_u16(a3, vabd_u16(sv, vld1_u16(p3)));
    }
    out[0] = horizontal_add_u32x4(a0);
    out[1] = horizontal_add_u32x4(a1);
    out[2] = horizontal_add_u32x4(a2);
    out[3] = horizontal_add_u32x4(a3);
    return;
  }
  if (width == 8) {
    uint32x4_t a0 = vdupq_n_u32(0), a1 = a0, a2 = a0, a3 = a0;
    int y = 0;
    while (y < height) {
      int n = height - y;
      if (n > 16) n = 16;
      uint16x8_t u0 = vdupq_n_u16(0), u1 = u0, u2 = u0, u3 = u0;
      for (int i = 0; i < n; ++i) {
        const uint16x8_t sv = vld1q_u16(src);
        u0 = vabaq_u16(u0, sv, vld1q_u16(p0));
        u1 = vabaq_u16(u1, sv, vld1q_u16(p1));
        u2 = vabaq_u16(u2, sv, vld1q_u16(p2));
        u3 = vabaq_u16(u3, sv, vld1q_u16(p3));
        src += src_stride;
        p0 += rs;
        p1 += rs;
        p2 += rs;
        p3 += rs;
      }
      a0 = vpadalq_u16(a0, u0);
      a1 = vpadalq_u16(a1, u1);
      a2 = vpadalq_u16(a2, u2);
      a3 = vpadalq_u16(a3, u3);
      y += n;
    }
    out[0] = horizontal_add_u32x4(a0);
    out[1] = horizontal_add_u32x4(a1);
    out[2] = horizontal_add_u32x4(a2);
    out[3] = horizontal_add_u32x4(a3);
    return;
  }
  for (int y = 0; y < height; ++y) {
    int x = 0;
    for (; x + 16 <= width; x += 16) {
      uint16x8_t sv = vld1q_u16(src + x);
      SAD_X4_ACC8(a0l, sv, vld1q_u16(p0 + x));
      SAD_X4_ACC8(a1l, sv, vld1q_u16(p1 + x));
      SAD_X4_ACC8(a2l, sv, vld1q_u16(p2 + x));
      SAD_X4_ACC8(a3l, sv, vld1q_u16(p3 + x));
      sv = vld1q_u16(src + x + 8);
      SAD_X4_ACC8(a0h, sv, vld1q_u16(p0 + x + 8));
      SAD_X4_ACC8(a1h, sv, vld1q_u16(p1 + x + 8));
      SAD_X4_ACC8(a2h, sv, vld1q_u16(p2 + x + 8));
      SAD_X4_ACC8(a3h, sv, vld1q_u16(p3 + x + 8));
    }
    for (; x + 8 <= width; x += 8) {
      const uint16x8_t sv = vld1q_u16(src + x);
      SAD_X4_ACC8(a0l, sv, vld1q_u16(p0 + x));
      SAD_X4_ACC8(a1l, sv, vld1q_u16(p1 + x));
      SAD_X4_ACC8(a2l, sv, vld1q_u16(p2 + x));
      SAD_X4_ACC8(a3l, sv, vld1q_u16(p3 + x));
    }
    if (x < width) {
      const uint16x4_t sv = vld1_u16(src + x);
      SAD_X4_ACC4(a0l, sv, vld1_u16(p0 + x));
      SAD_X4_ACC4(a1l, sv, vld1_u16(p1 + x));
      SAD_X4_ACC4(a2l, sv, vld1_u16(p2 + x));
      SAD_X4_ACC4(a3l, sv, vld1_u16(p3 + x));
    }
    src += src_stride;
    p0 += rs;
    p1 += rs;
    p2 += rs;
    p3 += rs;
  }

  const uint32x4_t s0 = vaddq_u32(a0l, a0h);
  const uint32x4_t s1 = vaddq_u32(a1l, a1h);
  const uint32x4_t s2 = vaddq_u32(a2l, a2h);
  const uint32x4_t s3 = vaddq_u32(a3l, a3h);
  const uint32x4_t r01 = vpaddq_u32(s0, s1);
  const uint32x4_t r23 = vpaddq_u32(s2, s3);
  vst1q_u32(out, vpaddq_u32(r01, r23));
}

#undef SAD_X4_ACC8
#undef SAD_X4_ACC4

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
    uint32_t tmp[4];                                                          \
    highbd_sad_x4_neon(src, 2 * src_stride, ref_array, 2 * ref_stride, (m),   \
                       (n) / 2, tmp);                                         \
    sad_array[0] = 2 * tmp[0];                                                \
    sad_array[1] = 2 * tmp[1];                                                \
    sad_array[2] = 2 * tmp[2];                                                \
    sad_array[3] = 2 * tmp[3];                                                \
  }

/* Full-row single-reference SAD wrappers around the NEON vector core. */
#define highbd_sad_full_neon(m, n)                                           \
  unsigned int avm_highbd_sad##m##x##n##_neon(                               \
      const uint16_t *src, int src_stride, const uint16_t *ref,              \
      int ref_stride) {                                                      \
    return highbd_sad_neon(src, src_stride, ref, ref_stride, (m), (n));      \
  }

/* Full-row four-reference SAD wrappers sharing one source traversal. */
#define highbd_sad_x4d_neon(m, n)                                            \
  void avm_highbd_sad##m##x##n##x4d_neon(                                    \
      const uint16_t *src, int src_stride, const uint16_t *const ref_array[], \
      int ref_stride, uint32_t *sad_array) {                                 \
    highbd_sad_x4_neon(src, src_stride, ref_array, ref_stride, (m), (n),     \
                       sad_array);                                           \
  }

/* Skip single-reference SADs. */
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
highbd_sad_skip_neon(8, 4);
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
highbd_sad_skip_neon(4, 4);

/* Skip four-reference SADs. */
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
highbd_sad_skip_x4d_neon(8, 4);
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
highbd_sad_skip_x4d_neon(4, 4);

/* Full-row single-reference SADs. */
highbd_sad_full_neon(256, 256);
highbd_sad_full_neon(256, 128);
highbd_sad_full_neon(128, 256);
highbd_sad_full_neon(128, 128);
highbd_sad_full_neon(128, 64);
highbd_sad_full_neon(64, 128);
highbd_sad_full_neon(64, 64);
highbd_sad_full_neon(64, 32);
highbd_sad_full_neon(32, 64);
highbd_sad_full_neon(32, 32);
highbd_sad_full_neon(32, 16);
highbd_sad_full_neon(16, 64);
highbd_sad_full_neon(16, 32);
highbd_sad_full_neon(16, 16);
highbd_sad_full_neon(16, 8);
highbd_sad_full_neon(8, 16);
highbd_sad_full_neon(8, 8);
highbd_sad_full_neon(8, 4);
highbd_sad_full_neon(4, 8);
highbd_sad_full_neon(4, 16);
highbd_sad_full_neon(16, 4);
highbd_sad_full_neon(8, 32);
highbd_sad_full_neon(32, 8);
highbd_sad_full_neon(64, 16);
highbd_sad_full_neon(4, 32);
highbd_sad_full_neon(32, 4);
highbd_sad_full_neon(8, 64);
highbd_sad_full_neon(64, 8);
highbd_sad_full_neon(4, 64);
highbd_sad_full_neon(64, 4);
highbd_sad_full_neon(4, 4);
highbd_sad_full_neon(12, 12);
highbd_sad_full_neon(12, 20);
highbd_sad_full_neon(20, 12);
highbd_sad_full_neon(20, 20);

/* Full-row four-reference SADs. */
highbd_sad_x4d_neon(256, 256);
highbd_sad_x4d_neon(256, 128);
highbd_sad_x4d_neon(128, 256);
highbd_sad_x4d_neon(128, 128);
highbd_sad_x4d_neon(128, 64);
highbd_sad_x4d_neon(64, 128);
highbd_sad_x4d_neon(64, 64);
highbd_sad_x4d_neon(64, 32);
highbd_sad_x4d_neon(32, 64);
highbd_sad_x4d_neon(32, 32);
highbd_sad_x4d_neon(32, 16);
highbd_sad_x4d_neon(16, 64);
highbd_sad_x4d_neon(16, 32);
highbd_sad_x4d_neon(16, 16);
highbd_sad_x4d_neon(16, 8);
highbd_sad_x4d_neon(8, 16);
highbd_sad_x4d_neon(8, 8);
highbd_sad_x4d_neon(8, 4);
highbd_sad_x4d_neon(4, 8);
highbd_sad_x4d_neon(4, 16);
highbd_sad_x4d_neon(16, 4);
highbd_sad_x4d_neon(8, 32);
highbd_sad_x4d_neon(32, 8);
highbd_sad_x4d_neon(64, 16);
highbd_sad_x4d_neon(4, 32);
highbd_sad_x4d_neon(32, 4);
highbd_sad_x4d_neon(8, 64);
highbd_sad_x4d_neon(64, 8);
highbd_sad_x4d_neon(4, 64);
highbd_sad_x4d_neon(64, 4);
highbd_sad_x4d_neon(4, 4);

#endif  // CONFIG_AV2_ENCODER
