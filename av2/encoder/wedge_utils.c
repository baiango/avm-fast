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

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "avm/avm_integer.h"

#include "avm_ports/mem.h"

#include "avm_dsp/avm_dsp_common.h"

#include "av2/common/reconinter.h"

#define MAX_MASK_VALUE (1 << WEDGE_WEIGHT_BITS)

#if defined(__ARM_NEON)
static AVM_INLINE uint64x2_t wedge_sse_vec8(const int16_t *r1,
                                            const int16_t *d,
                                            const uint8_t *m) {
  const int16x8_t r1_v = vld1q_s16(r1);
  const int16x8_t d_v = vld1q_s16(d);
  const int16x8_t m_v = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(m)));

  int32x4_t t_lo = vshll_n_s16(vget_low_s16(r1_v), WEDGE_WEIGHT_BITS);
  int32x4_t t_hi = vshll_n_s16(vget_high_s16(r1_v), WEDGE_WEIGHT_BITS);
  t_lo = vmlal_s16(t_lo, vget_low_s16(m_v), vget_low_s16(d_v));
  t_hi = vmlal_s16(t_hi, vget_high_s16(m_v), vget_high_s16(d_v));

  const int16x8_t t = vcombine_s16(vqmovn_s32(t_lo), vqmovn_s32(t_hi));
  const int32x4_t sq_lo = vmull_s16(vget_low_s16(t), vget_low_s16(t));
  const int32x4_t sq_hi = vmull_s16(vget_high_s16(t), vget_high_s16(t));
  return vaddq_u64(vpaddlq_u32(vreinterpretq_u32_s32(sq_lo)),
                   vpaddlq_u32(vreinterpretq_u32_s32(sq_hi)));
}
#endif

/**
 * Computes SSE of a compound predictor constructed from 2 fundamental
 * predictors p0 and p1 using blending with mask.
 *
 * r1:  Residuals of p1.
 *      (source - p1)
 * d:   Difference of p1 and p0.
 *      (p1 - p0)
 * m:   The blending mask
 * N:   Number of pixels
 *
 * 'r1', 'd', and 'm' are contiguous.
 *
 * Computes:
 *  Sum((MAX_MASK_VALUE*r1 + mask*d)**2), which is equivalent to:
 *  Sum((mask*r0 + (MAX_MASK_VALUE-mask)*r1)**2),
 *    where r0 is (source - p0), and r1 is (source - p1), which is in turn
 *    is equivalent to:
 *  Sum((source*MAX_MASK_VALUE - (mask*p0 + (MAX_MASK_VALUE-mask)*p1))**2),
 *    which is the SSE of the residuals of the compound predictor scaled up by
 *    MAX_MASK_VALUE**2.
 *
 * Note that we clamp the partial term in the loop to 16 bits signed. This is
 * to facilitate equivalent SIMD implementation. It should have no effect if
 * residuals are within 16 - WEDGE_WEIGHT_BITS (=10) signed, which always
 * holds for 8 bit input, and on real input, it should hold practically always,
 * as residuals are expected to be small.
 */
uint64_t av2_wedge_sse_from_residuals_c(const int16_t *r1, const int16_t *d,
                                        const uint8_t *m, int N) {
  uint64_t csse = 0;
  int i = 0;

#if defined(__ARM_NEON)
  if (N >= 8) {
    uint64x2_t acc0 = vdupq_n_u64(0);
    uint64x2_t acc1 = vdupq_n_u64(0);
    for (; i + 16 <= N; i += 16) {
      acc0 = vaddq_u64(acc0, wedge_sse_vec8(r1 + i, d + i, m + i));
      acc1 =
          vaddq_u64(acc1, wedge_sse_vec8(r1 + i + 8, d + i + 8, m + i + 8));
    }
    if (i + 8 <= N) {
      acc0 = vaddq_u64(acc0, wedge_sse_vec8(r1 + i, d + i, m + i));
      i += 8;
    }
    csse = vaddvq_u64(vaddq_u64(acc0, acc1));
  }
#endif

  for (; i < N; i++) {
    int32_t t = MAX_MASK_VALUE * r1[i] + m[i] * d[i];
    t = clamp(t, INT16_MIN, INT16_MAX);
    csse += t * t;
  }
  return ROUND_POWER_OF_TWO(csse, 2 * WEDGE_WEIGHT_BITS);
}

/**
 * Choose the mask sign for a compound predictor.
 *
 * ds:    Difference of the squares of the residuals.
 *        r0**2 - r1**2
 * m:     The blending mask
 * N:     Number of pixels
 * limit: Pre-computed threshold value.
 *        MAX_MASK_VALUE/2 * (sum(r0**2) - sum(r1**2))
 *
 * 'ds' and 'm' are contiguous.
 *
 * Returns true if the negated mask has lower SSE compared to the positive
 * mask. Computation is based on:
 *  Sum((mask*r0 + (MAX_MASK_VALUE-mask)*r1)**2)
 *                                     >
 *                                Sum(((MAX_MASK_VALUE-mask)*r0 + mask*r1)**2)
 *
 *  which can be simplified to:
 *
 *  Sum(mask*(r0**2 - r1**2)) > MAX_MASK_VALUE/2 * (sum(r0**2) - sum(r1**2))
 *
 *  The right hand side does not depend on the mask, and needs to be passed as
 *  the 'limit' parameter.
 *
 *  After pre-computing (r0**2 - r1**2), which is passed in as 'ds', the left
 *  hand side is simply a scalar product between an int16_t and uint8_t vector.
 *
 *  Note that for efficiency, ds is stored on 16 bits. Real input residuals
 *  being small, this should not cause a noticeable issue.
 */
int8_t av2_wedge_sign_from_residuals_c(const int16_t *ds, const uint8_t *m,
                                       int N, int64_t limit) {
  int64_t acc = 0;

  do {
    acc += *ds++ * *m++;
  } while (--N);

  return acc > limit;
}

/**
 * Compute the element-wise difference of the squares of 2 arrays.
 *
 * d: Difference of the squares of the inputs: a**2 - b**2
 * a: First input array
 * b: Second input array
 * N: Number of elements
 *
 * 'd', 'a', and 'b' are contiguous.
 *
 * The result is saturated to signed 16 bits.
 */
void av2_wedge_compute_delta_squares_c(int16_t *d, const int16_t *a,
                                       const int16_t *b, int N) {
  int i;

  for (i = 0; i < N; i++)
    d[i] = clamp(a[i] * a[i] - b[i] * b[i], INT16_MIN, INT16_MAX);
}
