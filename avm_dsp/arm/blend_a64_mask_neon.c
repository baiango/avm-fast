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

#include <arm_neon.h>
#include <assert.h>
#include <string.h>

#include "avm/avm_integer.h"
#include "avm_dsp/avm_dsp_common.h"
#include "avm_dsp/blend.h"
#include "avm_dsp/arm/blend_neon.h"
#include "avm_dsp/arm/mem_neon.h"
#include "avm_ports/mem.h"
#include "config/avm_dsp_rtcd.h"
#include "av2/common/convolve.h"

uint8x8_t alpha_blend_a64_d16_u16x8(uint16x8_t m, uint16x8_t a, uint16x8_t b,
                                    uint16x8_t round_offset) {
  const uint16x8_t m_inv = vsubq_u16(vdupq_n_u16(AVM_BLEND_A64_MAX_ALPHA), m);
  uint32x4_t blend_u32_lo = vmull_u16(vget_low_u16(m), vget_low_u16(a));
  uint32x4_t blend_u32_hi = vmull_u16(vget_high_u16(m), vget_high_u16(a));
  blend_u32_lo = vmlal_u16(blend_u32_lo, vget_low_u16(m_inv), vget_low_u16(b));
  blend_u32_hi =
      vmlal_u16(blend_u32_hi, vget_high_u16(m_inv), vget_high_u16(b));
  uint16x4_t blend_u16_lo = vshrn_n_u32(blend_u32_lo, AVM_BLEND_A64_ROUND_BITS);
  uint16x4_t blend_u16_hi = vshrn_n_u32(blend_u32_hi, AVM_BLEND_A64_ROUND_BITS);
  uint16x8_t res = vcombine_u16(blend_u16_lo, blend_u16_hi);
  res = vqsubq_u16(res, round_offset);
  return vqrshrn_n_u16(res,
                       2 * FILTER_BITS - ROUND0_BITS - COMPOUND_ROUND1_BITS);
}

void avm_lowbd_blend_a64_d16_mask_neon(
    uint8_t *dst, uint32_t dst_stride, const CONV_BUF_TYPE *src0,
    uint32_t src0_stride, const CONV_BUF_TYPE *src1, uint32_t src1_stride,
    const uint8_t *mask, uint32_t mask_stride, int w, int h, int subw, int subh,
    ConvolveParams *conv_params) {
  (void)conv_params;
  const int bd = 8;
  const int offset_bits = bd + 2 * FILTER_BITS - ROUND0_BITS;
  const int round_offset = (1 << (offset_bits - COMPOUND_ROUND1_BITS)) +
                           (1 << (offset_bits - COMPOUND_ROUND1_BITS - 1));
  const uint16x8_t offset_vec = vdupq_n_u16(round_offset);
  assert(IMPLIES((void *)src0 == dst, src0_stride == dst_stride));
  assert(IMPLIES((void *)src1 == dst, src1_stride == dst_stride));
  assert(h >= 4);
  assert(w >= 4);
  assert(IS_POWER_OF_TWO(h));
  assert(IS_POWER_OF_TWO(w));
  if (subw == 0 && subh == 0) {
    if (w >= 8) {
      do {
        int i = 0;
        do {
          uint16x8_t m0 = vmovl_u8(vld1_u8(mask + i));
          uint16x8_t s0 = vld1q_u16(src0 + i);
          uint16x8_t s1 = vld1q_u16(src1 + i);
          uint8x8_t blend = alpha_blend_a64_d16_u16x8(m0, s0, s1, offset_vec);
          vst1_u8(dst + i, blend);
          i += 8;
        } while (i < w);
        mask += mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      } while (--h != 0);
    } else {
      do {
        uint16x8_t m0 = vmovl_u8(load_unaligned_u8_4x2(mask, mask_stride));
        uint16x8_t s0 = load_unaligned_u16_4x2(src0, src0_stride);
        uint16x8_t s1 = load_unaligned_u16_4x2(src1, src1_stride);
        uint8x8_t blend = alpha_blend_a64_d16_u16x8(m0, s0, s1, offset_vec);
        store_u8x4_strided_x2(dst, dst_stride, blend);
        mask += 2 * mask_stride;
        src0 += 2 * src0_stride;
        src1 += 2 * src1_stride;
        dst += 2 * dst_stride;
        h -= 2;
      } while (h != 0);
    }
  } else if (subw == 1 && subh == 1) {
    if (w >= 8) {
      do {
        int i = 0;
        do {
          uint8x8_t m0 = vld1_u8(mask + 0 * mask_stride + 2 * i);
          uint8x8_t m1 = vld1_u8(mask + 1 * mask_stride + 2 * i);
          uint8x8_t m2 = vld1_u8(mask + 0 * mask_stride + 2 * i + 8);
          uint8x8_t m3 = vld1_u8(mask + 1 * mask_stride + 2 * i + 8);
          uint16x8_t s0 = vld1q_u16(src0 + i);
          uint16x8_t s1 = vld1q_u16(src1 + i);
          uint16x8_t m_avg =
              vmovl_u8(avg_blend_pairwise_u8x8_4(m0, m1, m2, m3));
          uint8x8_t blend =
              alpha_blend_a64_d16_u16x8(m_avg, s0, s1, offset_vec);
          vst1_u8(dst + i, blend);
          i += 8;
        } while (i < w);
        mask += 2 * mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      } while (--h != 0);
    } else {
      do {
        uint8x8_t m0 = vld1_u8(mask + 0 * mask_stride);
        uint8x8_t m1 = vld1_u8(mask + 1 * mask_stride);
        uint8x8_t m2 = vld1_u8(mask + 2 * mask_stride);
        uint8x8_t m3 = vld1_u8(mask + 3 * mask_stride);
        uint16x8_t s0 = load_unaligned_u16_4x2(src0, src0_stride);
        uint16x8_t s1 = load_unaligned_u16_4x2(src1, src1_stride);
        uint16x8_t m_avg = vmovl_u8(avg_blend_pairwise_u8x8_4(m0, m1, m2, m3));
        uint8x8_t blend = alpha_blend_a64_d16_u16x8(m_avg, s0, s1, offset_vec);
        store_u8x4_strided_x2(dst, dst_stride, blend);
        mask += 4 * mask_stride;
        src0 += 2 * src0_stride;
        src1 += 2 * src1_stride;
        dst += 2 * dst_stride;
        h -= 2;
      } while (h != 0);
    }
  } else if (subw == 1 && subh == 0) {
    if (w >= 8) {
      do {
        int i = 0;
        do {
          uint8x8_t m0 = vld1_u8(mask + 2 * i);
          uint8x8_t m1 = vld1_u8(mask + 2 * i + 8);
          uint16x8_t s0 = vld1q_u16(src0 + i);
          uint16x8_t s1 = vld1q_u16(src1 + i);
          uint16x8_t m_avg = vmovl_u8(avg_blend_pairwise_u8x8(m0, m1));
          uint8x8_t blend =
              alpha_blend_a64_d16_u16x8(m_avg, s0, s1, offset_vec);
          vst1_u8(dst + i, blend);
          i += 8;
        } while (i < w);
        mask += mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      } while (--h != 0);
    } else {
      do {
        uint8x8_t m0 = vld1_u8(mask + 0 * mask_stride);
        uint8x8_t m1 = vld1_u8(mask + 1 * mask_stride);
        uint16x8_t s0 = load_unaligned_u16_4x2(src0, src0_stride);
        uint16x8_t s1 = load_unaligned_u16_4x2(src1, src1_stride);
        uint16x8_t m_avg = vmovl_u8(avg_blend_pairwise_u8x8(m0, m1));
        uint8x8_t blend = alpha_blend_a64_d16_u16x8(m_avg, s0, s1, offset_vec);
        store_u8x4_strided_x2(dst, dst_stride, blend);
        mask += 2 * mask_stride;
        src0 += 2 * src0_stride;
        src1 += 2 * src1_stride;
        dst += 2 * dst_stride;
        h -= 2;
      } while (h != 0);
    }
  } else {
    if (w >= 8) {
      do {
        int i = 0;
        do {
          uint8x8_t m0 = vld1_u8(mask + 0 * mask_stride + i);
          uint8x8_t m1 = vld1_u8(mask + 1 * mask_stride + i);
          uint16x8_t s0 = vld1q_u16(src0 + i);
          uint16x8_t s1 = vld1q_u16(src1 + i);
          uint16x8_t m_avg = vmovl_u8(avg_blend_u8x8(m0, m1));
          uint8x8_t blend =
              alpha_blend_a64_d16_u16x8(m_avg, s0, s1, offset_vec);
          vst1_u8(dst + i, blend);
          i += 8;
        } while (i < w);
        mask += 2 * mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      } while (--h != 0);
    } else {
      do {
        uint8x8_t m0_2 =
            load_unaligned_u8_4x2(mask + 0 * mask_stride, 2 * mask_stride);
        uint8x8_t m1_3 =
            load_unaligned_u8_4x2(mask + 1 * mask_stride, 2 * mask_stride);
        uint16x8_t s0 = load_unaligned_u16_4x2(src0, src0_stride);
        uint16x8_t s1 = load_unaligned_u16_4x2(src1, src1_stride);
        uint16x8_t m_avg = vmovl_u8(avg_blend_u8x8(m0_2, m1_3));
        uint8x8_t blend = alpha_blend_a64_d16_u16x8(m_avg, s0, s1, offset_vec);
        store_u8x4_strided_x2(dst, dst_stride, blend);
        mask += 4 * mask_stride;
        src0 += 2 * src0_stride;
        src1 += 2 * src1_stride;
        dst += 2 * dst_stride;
        h -= 2;
      } while (h != 0);
    }
  }
}

void avm_blend_a64_mask_neon(uint8_t *dst, uint32_t dst_stride,
                             const uint8_t *src0, uint32_t src0_stride,
                             const uint8_t *src1, uint32_t src1_stride,
                             const uint8_t *mask, uint32_t mask_stride, int w,
                             int h, int subw, int subh) {
  assert(IMPLIES(src0 == dst, src0_stride == dst_stride));
  assert(IMPLIES(src1 == dst, src1_stride == dst_stride));
  assert(h >= 1);
  assert(w >= 1);
  assert(IS_POWER_OF_TWO(h));
  assert(IS_POWER_OF_TWO(w));
  if ((subw | subh) == 0) {
    if (w > 8) {
      do {
        int i = 0;
        do {
          uint8x16_t m0 = vld1q_u8(mask + i);
          uint8x16_t s0 = vld1q_u8(src0 + i);
          uint8x16_t s1 = vld1q_u8(src1 + i);
          uint8x16_t blend = alpha_blend_a64_u8x16(m0, s0, s1);
          vst1q_u8(dst + i, blend);
          i += 16;
        } while (i < w);
        mask += mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      } while (--h != 0);
    } else if (w == 8) {
      do {
        uint8x8_t m0 = vld1_u8(mask);
        uint8x8_t s0 = vld1_u8(src0);
        uint8x8_t s1 = vld1_u8(src1);
        uint8x8_t blend = alpha_blend_a64_u8x8(m0, s0, s1);
        vst1_u8(dst, blend);
        mask += mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      } while (--h != 0);
    } else {
      do {
        uint8x8_t m0 = load_unaligned_u8_4x2(mask, mask_stride);
        uint8x8_t s0 = load_unaligned_u8_4x2(src0, src0_stride);
        uint8x8_t s1 = load_unaligned_u8_4x2(src1, src1_stride);
        uint8x8_t blend = alpha_blend_a64_u8x8(m0, s0, s1);
        store_u8x4_strided_x2(dst, dst_stride, blend);
        mask += 2 * mask_stride;
        src0 += 2 * src0_stride;
        src1 += 2 * src1_stride;
        dst += 2 * dst_stride;
        h -= 2;
      } while (h != 0);
    }
  } else if ((subw & subh) == 1) {
    if (w > 8) {
      do {
        int i = 0;
        do {
          uint8x16_t m0 = vld1q_u8(mask + 0 * mask_stride + 2 * i);
          uint8x16_t m1 = vld1q_u8(mask + 1 * mask_stride + 2 * i);
          uint8x16_t m2 = vld1q_u8(mask + 0 * mask_stride + 2 * i + 16);
          uint8x16_t m3 = vld1q_u8(mask + 1 * mask_stride + 2 * i + 16);
          uint8x16_t s0 = vld1q_u8(src0 + i);
          uint8x16_t s1 = vld1q_u8(src1 + i);
          uint8x16_t m_avg = avg_blend_pairwise_u8x16_4(m0, m1, m2, m3);
          uint8x16_t blend = alpha_blend_a64_u8x16(m_avg, s0, s1);
          vst1q_u8(dst + i, blend);
          i += 16;
        } while (i < w);
        mask += 2 * mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      } while (--h != 0);
    } else if (w == 8) {
      do {
        uint8x8_t m0 = vld1_u8(mask + 0 * mask_stride);
        uint8x8_t m1 = vld1_u8(mask + 1 * mask_stride);
        uint8x8_t m2 = vld1_u8(mask + 0 * mask_stride + 8);
        uint8x8_t m3 = vld1_u8(mask + 1 * mask_stride + 8);
        uint8x8_t s0 = vld1_u8(src0);
        uint8x8_t s1 = vld1_u8(src1);
        uint8x8_t m_avg = avg_blend_pairwise_u8x8_4(m0, m1, m2, m3);
        uint8x8_t blend = alpha_blend_a64_u8x8(m_avg, s0, s1);
        vst1_u8(dst, blend);
        mask += 2 * mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      } while (--h != 0);
    } else {
      do {
        uint8x8_t m0 = vld1_u8(mask + 0 * mask_stride);
        uint8x8_t m1 = vld1_u8(mask + 1 * mask_stride);
        uint8x8_t m2 = vld1_u8(mask + 2 * mask_stride);
        uint8x8_t m3 = vld1_u8(mask + 3 * mask_stride);
        uint8x8_t s0 = load_unaligned_u8_4x2(src0, src0_stride);
        uint8x8_t s1 = load_unaligned_u8_4x2(src1, src1_stride);
        uint8x8_t m_avg = avg_blend_pairwise_u8x8_4(m0, m1, m2, m3);
        uint8x8_t blend = alpha_blend_a64_u8x8(m_avg, s0, s1);
        store_u8x4_strided_x2(dst, dst_stride, blend);
        mask += 4 * mask_stride;
        src0 += 2 * src0_stride;
        src1 += 2 * src1_stride;
        dst += 2 * dst_stride;
        h -= 2;
      } while (h != 0);
    }
  } else if (subw == 1 && subh == 0) {
    if (w > 8) {
      do {
        int i = 0;
        do {
          uint8x16_t m0 = vld1q_u8(mask + 2 * i);
          uint8x16_t m1 = vld1q_u8(mask + 2 * i + 16);
          uint8x16_t s0 = vld1q_u8(src0 + i);
          uint8x16_t s1 = vld1q_u8(src1 + i);
          uint8x16_t m_avg = avg_blend_pairwise_u8x16(m0, m1);
          uint8x16_t blend = alpha_blend_a64_u8x16(m_avg, s0, s1);
          vst1q_u8(dst + i, blend);
          i += 16;
        } while (i < w);
        mask += mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      } while (--h != 0);
    } else if (w == 8) {
      do {
        uint8x8_t m0 = vld1_u8(mask);
        uint8x8_t m1 = vld1_u8(mask + 8);
        uint8x8_t s0 = vld1_u8(src0);
        uint8x8_t s1 = vld1_u8(src1);
        uint8x8_t m_avg = avg_blend_pairwise_u8x8(m0, m1);
        uint8x8_t blend = alpha_blend_a64_u8x8(m_avg, s0, s1);
        vst1_u8(dst, blend);
        mask += mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      } while (--h != 0);
    } else {
      do {
        uint8x8_t m0 = vld1_u8(mask + 0 * mask_stride);
        uint8x8_t m1 = vld1_u8(mask + 1 * mask_stride);
        uint8x8_t s0 = load_unaligned_u8_4x2(src0, src0_stride);
        uint8x8_t s1 = load_unaligned_u8_4x2(src1, src1_stride);
        uint8x8_t m_avg = avg_blend_pairwise_u8x8(m0, m1);
        uint8x8_t blend = alpha_blend_a64_u8x8(m_avg, s0, s1);
        store_u8x4_strided_x2(dst, dst_stride, blend);
        mask += 2 * mask_stride;
        src0 += 2 * src0_stride;
        src1 += 2 * src1_stride;
        dst += 2 * dst_stride;
        h -= 2;
      } while (h != 0);
    }
  } else {
    if (w > 8) {
      do {
        int i = 0;
        do {
          uint8x16_t m0 = vld1q_u8(mask + 0 * mask_stride + i);
          uint8x16_t m1 = vld1q_u8(mask + 1 * mask_stride + i);
          uint8x16_t s0 = vld1q_u8(src0 + i);
          uint8x16_t s1 = vld1q_u8(src1 + i);
          uint8x16_t m_avg = avg_blend_u8x16(m0, m1);
          uint8x16_t blend = alpha_blend_a64_u8x16(m_avg, s0, s1);
          vst1q_u8(dst + i, blend);
          i += 16;
        } while (i < w);
        mask += 2 * mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      } while (--h != 0);
    } else if (w == 8) {
      do {
        uint8x8_t m0 = vld1_u8(mask + 0 * mask_stride);
        uint8x8_t m1 = vld1_u8(mask + 1 * mask_stride);
        uint8x8_t s0 = vld1_u8(src0);
        uint8x8_t s1 = vld1_u8(src1);
        uint8x8_t m_avg = avg_blend_u8x8(m0, m1);
        uint8x8_t blend = alpha_blend_a64_u8x8(m_avg, s0, s1);
        vst1_u8(dst, blend);
        mask += 2 * mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      } while (--h != 0);
    } else {
      do {
        uint8x8_t m0_2 =
            load_unaligned_u8_4x2(mask + 0 * mask_stride, 2 * mask_stride);
        uint8x8_t m1_3 =
            load_unaligned_u8_4x2(mask + 1 * mask_stride, 2 * mask_stride);
        uint8x8_t s0 = load_unaligned_u8_4x2(src0, src0_stride);
        uint8x8_t s1 = load_unaligned_u8_4x2(src1, src1_stride);
        uint8x8_t m_avg = avg_blend_u8x8(m0_2, m1_3);
        uint8x8_t blend = alpha_blend_a64_u8x8(m_avg, s0, s1);
        store_u8x4_strided_x2(dst, dst_stride, blend);
        mask += 4 * mask_stride;
        src0 += 2 * src0_stride;
        src1 += 2 * src1_stride;
        dst += 2 * dst_stride;
        h -= 2;
      } while (h != 0);
    }
  }
}

// ---------------------------------------------------------------------------
// High-bit-depth A64 d16 mask blend.
// ---------------------------------------------------------------------------

static INLINE uint16x4_t load_mask_u8x4_to_u16x4(const uint8_t *p) {
  uint32_t v;
  memcpy(&v, p, sizeof(v));
  const uint8x8_t b = vreinterpret_u8_u32(vdup_n_u32(v));
  return vget_low_u16(vmovl_u8(b));
}

static INLINE void load_mask_pair_u8x8_to_u16x8(const uint8_t *p,
                                                uint16x8_t *even,
                                                uint16x8_t *odd) {
  const uint8x8x2_t d = vld2_u8(p);
  *even = vmovl_u8(d.val[0]);
  *odd = vmovl_u8(d.val[1]);
}

static INLINE void load_mask_pair_u8x4_to_u16x4(const uint8_t *p,
                                                uint16x4_t *even,
                                                uint16x4_t *odd) {
  const uint8x8_t b = vld1_u8(p);
  const uint8x8_t ev8 = vuzp1_u8(b, b);
  const uint8x8_t od8 = vuzp2_u8(b, b);
  *even = vget_low_u16(vmovl_u8(ev8));
  *odd = vget_low_u16(vmovl_u8(od8));
}

static INLINE int16x4_t highbd_d16_4(uint16x4_t m, uint16x4_t a,
                                     uint16x4_t b, int32x4_t v_bias,
                                     int32x4_t v_negshift, int16x4_t v_zero,
                                     int16x4_t v_sat) {
  const uint16x4_t m_inv = vsub_u16(vdup_n_u16(AVM_BLEND_A64_MAX_ALPHA), m);
  uint32x4_t sum = vmull_u16(m, a);
  sum = vmlal_u16(sum, m_inv, b);
  int32x4_t res = vreinterpretq_s32_u32(
      vshrq_n_u32(sum, AVM_BLEND_A64_ROUND_BITS));
  res = vshlq_s32(vsubq_s32(res, v_bias), v_negshift);
  int16x4_t r = vqmovn_s32(res);
  r = vmax_s16(r, v_zero);
  r = vmin_s16(r, v_sat);
  return r;
}

static INLINE int16x8_t highbd_d16_8(uint16x8_t m, uint16x8_t a,
                                     uint16x8_t b, int32x4_t v_bias,
                                     int32x4_t v_negshift, int16x8_t v_zero,
                                     int16x8_t v_sat) {
  const uint16x8_t m_inv = vsubq_u16(vdupq_n_u16(AVM_BLEND_A64_MAX_ALPHA), m);
  uint32x4_t sum_lo = vmull_u16(vget_low_u16(m), vget_low_u16(a));
  uint32x4_t sum_hi = vmull_u16(vget_high_u16(m), vget_high_u16(a));
  sum_lo = vmlal_u16(sum_lo, vget_low_u16(m_inv), vget_low_u16(b));
  sum_hi = vmlal_u16(sum_hi, vget_high_u16(m_inv), vget_high_u16(b));
  int32x4_t res_lo = vreinterpretq_s32_u32(
      vshrq_n_u32(sum_lo, AVM_BLEND_A64_ROUND_BITS));
  int32x4_t res_hi = vreinterpretq_s32_u32(
      vshrq_n_u32(sum_hi, AVM_BLEND_A64_ROUND_BITS));
  res_lo = vshlq_s32(vsubq_s32(res_lo, v_bias), v_negshift);
  res_hi = vshlq_s32(vsubq_s32(res_hi, v_bias), v_negshift);
  int16x8_t r = vcombine_s16(vqmovn_s32(res_lo), vqmovn_s32(res_hi));
  r = vmaxq_s16(r, v_zero);
  r = vminq_s16(r, v_sat);
  return r;
}

// Blend two 4-wide rows together in eight lanes and split the stores.
static INLINE void highbd_d16_4x2(uint16_t *dst, uint32_t dst_stride,
                                  const CONV_BUF_TYPE *src0,
                                  uint32_t src0_stride,
                                  const CONV_BUF_TYPE *src1,
                                  uint32_t src1_stride, uint16x4_t m0,
                                  uint16x4_t m1, int32x4_t v_bias,
                                  int32x4_t v_negshift, int16x8_t v_zero,
                                  int16x8_t v_sat) {
  const uint16x8_t m = vcombine_u16(m0, m1);
  const uint16x8_t s0 =
      vcombine_u16(vld1_u16(src0), vld1_u16(src0 + src0_stride));
  const uint16x8_t s1 =
      vcombine_u16(vld1_u16(src1), vld1_u16(src1 + src1_stride));
  const int16x8_t r =
      highbd_d16_8(m, s0, s1, v_bias, v_negshift, v_zero, v_sat);
  vst1_u16(dst, vget_low_u16(vreinterpretq_u16_s16(r)));
  vst1_u16(dst + dst_stride, vget_high_u16(vreinterpretq_u16_s16(r)));
}

static INLINE uint16_t highbd_d16_scalar(int m, uint16_t s0, uint16_t s1,
                                         int32_t round_offset, int round_bits,
                                         unsigned int saturation_value) {
  int32_t res = ((m * s0 + (AVM_BLEND_A64_MAX_ALPHA - m) * s1) >>
                 AVM_BLEND_A64_ROUND_BITS);
  res -= round_offset;
  const unsigned int v = negative_to_zero(ROUND_POWER_OF_TWO(res, round_bits));
  return (uint16_t)AVMMIN(v, saturation_value);
}

void avm_highbd_blend_a64_d16_mask_neon(
    uint16_t *dst, uint32_t dst_stride, const CONV_BUF_TYPE *src0,
    uint32_t src0_stride, const CONV_BUF_TYPE *src1, uint32_t src1_stride,
    const uint8_t *mask, uint32_t mask_stride, int w, int h, int subw, int subh,
    ConvolveParams *conv_params, const int bd) {
  const int offset_bits = bd + 2 * FILTER_BITS - conv_params->round_0;
  const int round_offset = (1 << (offset_bits - conv_params->round_1)) +
                           (1 << (offset_bits - conv_params->round_1 - 1));
  const int round_bits =
      2 * FILTER_BITS - conv_params->round_0 - conv_params->round_1;

  assert(IMPLIES(src0 == dst, src0_stride == dst_stride));
  assert(IMPLIES(src1 == dst, src1_stride == dst_stride));
  assert(h >= 1);
  assert(w >= 1);
  assert(IS_POWER_OF_TWO(h));
  assert(IS_POWER_OF_TWO(w));

  unsigned int saturation_value;
  switch (bd) {
    case 8:
    default: saturation_value = 255; break;
    case 10: saturation_value = 1023; break;
    case 12: saturation_value = 4095; break;
  }
  const int half = round_bits > 0 ? 1 << (round_bits - 1) : 0;
  const int32x4_t v_bias = vdupq_n_s32(round_offset - half);
  const int32x4_t v_negshift = vdupq_n_s32(-round_bits);
  const int16x8_t v_zero8 = vdupq_n_s16(0);
  const int16x4_t v_zero4 = vdup_n_s16(0);
  const int16x8_t v_sat8 = vdupq_n_s16((int16_t)saturation_value);
  const int16x4_t v_sat4 = vdup_n_s16((int16_t)saturation_value);

  if (subw == 0 && subh == 0) {
    if (w == 4 && h >= 2) {
      for (int i = 0; i < h; i += 2) {
        const uint16x4_t m0 = load_mask_u8x4_to_u16x4(mask);
        const uint16x4_t m1 = load_mask_u8x4_to_u16x4(mask + mask_stride);
        highbd_d16_4x2(dst, dst_stride, src0, src0_stride, src1, src1_stride,
                       m0, m1, v_bias, v_negshift, v_zero8, v_sat8);
        mask += 2 * mask_stride;
        src0 += 2 * src0_stride;
        src1 += 2 * src1_stride;
        dst += 2 * dst_stride;
      }
      return;
    }
    for (int i = 0; i < h; ++i) {
      int j = 0;
      for (; j + 8 <= w; j += 8) {
        const uint16x8_t m = vmovl_u8(vld1_u8(mask + j));
        const uint16x8_t s0 = vld1q_u16(src0 + j);
        const uint16x8_t s1 = vld1q_u16(src1 + j);
        const int16x8_t r =
            highbd_d16_8(m, s0, s1, v_bias, v_negshift, v_zero8, v_sat8);
        vst1q_u16(dst + j, vreinterpretq_u16_s16(r));
      }
      if (j + 4 <= w) {
        const uint16x4_t m = load_mask_u8x4_to_u16x4(mask + j);
        const uint16x4_t s0 = vld1_u16(src0 + j);
        const uint16x4_t s1 = vld1_u16(src1 + j);
        const int16x4_t r =
            highbd_d16_4(m, s0, s1, v_bias, v_negshift, v_zero4, v_sat4);
        vst1_u16(dst + j, vreinterpret_u16_s16(r));
        j += 4;
      }
      for (; j < w; ++j) {
        dst[j] = highbd_d16_scalar(mask[j], src0[j], src1[j], round_offset,
                                   round_bits, saturation_value);
      }
      mask += mask_stride;
      src0 += src0_stride;
      src1 += src1_stride;
      dst += dst_stride;
    }
  } else if (subw == 1 && subh == 1) {
    if (w == 4 && h >= 2) {
      for (int i = 0; i < h; i += 2) {
        uint16x4_t e0, o0, e1, o1, e2, o2, e3, o3;
        load_mask_pair_u8x4_to_u16x4(mask + 0 * mask_stride, &e0, &o0);
        load_mask_pair_u8x4_to_u16x4(mask + 1 * mask_stride, &e1, &o1);
        load_mask_pair_u8x4_to_u16x4(mask + 2 * mask_stride, &e2, &o2);
        load_mask_pair_u8x4_to_u16x4(mask + 3 * mask_stride, &e3, &o3);
        const uint16x4_t m0 = vrshr_n_u16(
            vadd_u16(vadd_u16(e0, o0), vadd_u16(e1, o1)), 2);
        const uint16x4_t m1 = vrshr_n_u16(
            vadd_u16(vadd_u16(e2, o2), vadd_u16(e3, o3)), 2);
        highbd_d16_4x2(dst, dst_stride, src0, src0_stride, src1, src1_stride,
                       m0, m1, v_bias, v_negshift, v_zero8, v_sat8);
        mask += 4 * mask_stride;
        src0 += 2 * src0_stride;
        src1 += 2 * src1_stride;
        dst += 2 * dst_stride;
      }
      return;
    }
    for (int i = 0; i < h; ++i) {
      int j = 0;
      for (; j + 8 <= w; j += 8) {
        uint16x8_t e0, o0, e1, o1;
        load_mask_pair_u8x8_to_u16x8(mask + 2 * j, &e0, &o0);
        load_mask_pair_u8x8_to_u16x8(mask + mask_stride + 2 * j, &e1, &o1);
        const uint16x8_t m = vrshrq_n_u16(
            vaddq_u16(vaddq_u16(e0, o0), vaddq_u16(e1, o1)), 2);
        const uint16x8_t s0 = vld1q_u16(src0 + j);
        const uint16x8_t s1 = vld1q_u16(src1 + j);
        const int16x8_t r =
            highbd_d16_8(m, s0, s1, v_bias, v_negshift, v_zero8, v_sat8);
        vst1q_u16(dst + j, vreinterpretq_u16_s16(r));
      }
      if (j + 4 <= w) {
        uint16x4_t e0, o0, e1, o1;
        load_mask_pair_u8x4_to_u16x4(mask + 2 * j, &e0, &o0);
        load_mask_pair_u8x4_to_u16x4(mask + mask_stride + 2 * j, &e1, &o1);
        const uint16x4_t m =
            vrshr_n_u16(vadd_u16(vadd_u16(e0, o0), vadd_u16(e1, o1)), 2);
        const uint16x4_t s0 = vld1_u16(src0 + j);
        const uint16x4_t s1 = vld1_u16(src1 + j);
        const int16x4_t r =
            highbd_d16_4(m, s0, s1, v_bias, v_negshift, v_zero4, v_sat4);
        vst1_u16(dst + j, vreinterpret_u16_s16(r));
        j += 4;
      }
      for (; j < w; ++j) {
        const int m = ROUND_POWER_OF_TWO(
            mask[2 * j] + mask[2 * j + 1] + mask[mask_stride + 2 * j] +
                mask[mask_stride + 2 * j + 1],
            2);
        dst[j] = highbd_d16_scalar(m, src0[j], src1[j], round_offset,
                                   round_bits, saturation_value);
      }
      mask += 2 * mask_stride;
      src0 += src0_stride;
      src1 += src1_stride;
      dst += dst_stride;
    }
  } else if (subw == 1 && subh == 0) {
    if (w == 4 && h >= 2) {
      for (int i = 0; i < h; i += 2) {
        uint16x4_t e0, o0, e1, o1;
        load_mask_pair_u8x4_to_u16x4(mask, &e0, &o0);
        load_mask_pair_u8x4_to_u16x4(mask + mask_stride, &e1, &o1);
        const uint16x4_t m0 = vrshr_n_u16(vadd_u16(e0, o0), 1);
        const uint16x4_t m1 = vrshr_n_u16(vadd_u16(e1, o1), 1);
        highbd_d16_4x2(dst, dst_stride, src0, src0_stride, src1, src1_stride,
                       m0, m1, v_bias, v_negshift, v_zero8, v_sat8);
        mask += 2 * mask_stride;
        src0 += 2 * src0_stride;
        src1 += 2 * src1_stride;
        dst += 2 * dst_stride;
      }
      return;
    }
    for (int i = 0; i < h; ++i) {
      int j = 0;
      for (; j + 8 <= w; j += 8) {
        uint16x8_t e0, o0;
        load_mask_pair_u8x8_to_u16x8(mask + 2 * j, &e0, &o0);
        const uint16x8_t m = vrshrq_n_u16(vaddq_u16(e0, o0), 1);
        const uint16x8_t s0 = vld1q_u16(src0 + j);
        const uint16x8_t s1 = vld1q_u16(src1 + j);
        const int16x8_t r =
            highbd_d16_8(m, s0, s1, v_bias, v_negshift, v_zero8, v_sat8);
        vst1q_u16(dst + j, vreinterpretq_u16_s16(r));
      }
      if (j + 4 <= w) {
        uint16x4_t e0, o0;
        load_mask_pair_u8x4_to_u16x4(mask + 2 * j, &e0, &o0);
        const uint16x4_t m = vrshr_n_u16(vadd_u16(e0, o0), 1);
        const uint16x4_t s0 = vld1_u16(src0 + j);
        const uint16x4_t s1 = vld1_u16(src1 + j);
        const int16x4_t r =
            highbd_d16_4(m, s0, s1, v_bias, v_negshift, v_zero4, v_sat4);
        vst1_u16(dst + j, vreinterpret_u16_s16(r));
        j += 4;
      }
      for (; j < w; ++j) {
        const int m = AVM_BLEND_AVG(mask[2 * j], mask[2 * j + 1]);
        dst[j] = highbd_d16_scalar(m, src0[j], src1[j], round_offset,
                                   round_bits, saturation_value);
      }
      mask += mask_stride;
      src0 += src0_stride;
      src1 += src1_stride;
      dst += dst_stride;
    }
  } else {
    if (w == 4 && h >= 2) {
      for (int i = 0; i < h; i += 2) {
        const uint16x4_t m0 = vrshr_n_u16(
            vadd_u16(load_mask_u8x4_to_u16x4(mask),
                     load_mask_u8x4_to_u16x4(mask + mask_stride)),
            1);
        const uint16x4_t m1 = vrshr_n_u16(
            vadd_u16(load_mask_u8x4_to_u16x4(mask + 2 * mask_stride),
                     load_mask_u8x4_to_u16x4(mask + 3 * mask_stride)),
            1);
        highbd_d16_4x2(dst, dst_stride, src0, src0_stride, src1, src1_stride,
                       m0, m1, v_bias, v_negshift, v_zero8, v_sat8);
        mask += 4 * mask_stride;
        src0 += 2 * src0_stride;
        src1 += 2 * src1_stride;
        dst += 2 * dst_stride;
      }
      return;
    }
    for (int i = 0; i < h; ++i) {
      int j = 0;
      for (; j + 8 <= w; j += 8) {
        const uint16x8_t m = vrshrq_n_u16(
            vaddq_u16(vmovl_u8(vld1_u8(mask + j)),
                      vmovl_u8(vld1_u8(mask + mask_stride + j))),
            1);
        const uint16x8_t s0 = vld1q_u16(src0 + j);
        const uint16x8_t s1 = vld1q_u16(src1 + j);
        const int16x8_t r =
            highbd_d16_8(m, s0, s1, v_bias, v_negshift, v_zero8, v_sat8);
        vst1q_u16(dst + j, vreinterpretq_u16_s16(r));
      }
      if (j + 4 <= w) {
        const uint16x4_t m = vrshr_n_u16(
            vadd_u16(load_mask_u8x4_to_u16x4(mask + j),
                     load_mask_u8x4_to_u16x4(mask + mask_stride + j)),
            1);
        const uint16x4_t s0 = vld1_u16(src0 + j);
        const uint16x4_t s1 = vld1_u16(src1 + j);
        const int16x4_t r =
            highbd_d16_4(m, s0, s1, v_bias, v_negshift, v_zero4, v_sat4);
        vst1_u16(dst + j, vreinterpret_u16_s16(r));
        j += 4;
      }
      for (; j < w; ++j) {
        const int m = AVM_BLEND_AVG(mask[j], mask[mask_stride + j]);
        dst[j] = highbd_d16_scalar(m, src0[j], src1[j], round_offset,
                                   round_bits, saturation_value);
      }
      mask += 2 * mask_stride;
      src0 += src0_stride;
      src1 += src1_stride;
      dst += dst_stride;
    }
  }
}


static INLINE uint16x4_t load_mask_u8x4_exact_u16x4(const uint8_t *p) {
  uint32_t v;
  memcpy(&v, p, sizeof(v));
  return vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(v))));
}

void avm_highbd_blend_a64_mask_neon(uint16_t *dst, uint32_t dst_stride,
                                    const uint16_t *src0, uint32_t src0_stride,
                                    const uint16_t *src1, uint32_t src1_stride,
                                    const uint8_t *mask, uint32_t mask_stride,
                                    int w, int h, int subw, int subh, int bd) {
  (void)bd;
  assert(IMPLIES(src0 == dst, src0_stride == dst_stride));
  assert(IMPLIES(src1 == dst, src1_stride == dst_stride));
  assert(h >= 1);
  assert(w >= 1);
  assert(bd == 8 || bd == 10 || bd == 12);

  if (subw == 0 && subh == 0) {
    // Long opaque or equal-weight spans avoid the blend products.
    if (w >= 32) {
      const uint8x16_t half_mask =
          vdupq_n_u8(AVM_BLEND_A64_MAX_ALPHA / 2);
      for (int i = 0; i < h; ++i) {
        int j = 0;
        for (; j + 16 <= w; j += 16) {
          const uint8x16_t mp = vld1q_u8(mask + j);
          if (vminvq_u8(vceqq_u8(mp, half_mask)) == 0xff) {
            // Equal weights need only a rounded halving add. Load both
            // source halves before storing so in-place aliasing stays safe.
            const uint16x8_t a0 = vld1q_u16(src0 + j);
            const uint16x8_t a1 = vld1q_u16(src0 + j + 8);
            const uint16x8_t b0 = vld1q_u16(src1 + j);
            const uint16x8_t b1 = vld1q_u16(src1 + j + 8);
            vst1q_u16(dst + j, vrhaddq_u16(a0, b0));
            vst1q_u16(dst + j + 8, vrhaddq_u16(a1, b1));
          } else {
            const uint16_t sum = vaddlvq_u8(mp);
            if (sum == 0) {
              const uint16x8_t c0 = vld1q_u16(src1 + j);
              const uint16x8_t c1 = vld1q_u16(src1 + j + 8);
              vst1q_u16(dst + j, c0);
              vst1q_u16(dst + j + 8, c1);
            } else if (sum == 16 * AVM_BLEND_A64_MAX_ALPHA) {
              const uint16x8_t c0 = vld1q_u16(src0 + j);
              const uint16x8_t c1 = vld1q_u16(src0 + j + 8);
              vst1q_u16(dst + j, c0);
              vst1q_u16(dst + j + 8, c1);
            } else {
              const uint16x8_t m0 = vmovl_u8(vget_low_u8(mp));
              const uint16x8_t m1 = vmovl_u8(vget_high_u8(mp));
              vst1q_u16(dst + j,
                        alpha_blend_a64_u16x8(m0, vld1q_u16(src0 + j),
                                              vld1q_u16(src1 + j)));
              vst1q_u16(dst + j + 8,
                        alpha_blend_a64_u16x8(m1, vld1q_u16(src0 + j + 8),
                                              vld1q_u16(src1 + j + 8)));
            }
          }
        }
        for (; j + 8 <= w; j += 8) {
          const uint16x8_t m = vmovl_u8(vld1_u8(mask + j));
          const uint16x8_t s0 = vld1q_u16(src0 + j);
          const uint16x8_t s1 = vld1q_u16(src1 + j);
          vst1q_u16(dst + j, alpha_blend_a64_u16x8(m, s0, s1));
        }
        if (j + 4 <= w) {
          const uint16x4_t m = load_mask_u8x4_exact_u16x4(mask + j);
          const uint16x4_t s0 = vld1_u16(src0 + j);
          const uint16x4_t s1 = vld1_u16(src1 + j);
          vst1_u16(dst + j, alpha_blend_a64_u16x4(m, s0, s1));
          j += 4;
        }
        for (; j < w; ++j) {
          dst[j] = (uint16_t)AVM_BLEND_A64(mask[j], src0[j], src1[j]);
        }
        mask += mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      }
    } else {
      for (int i = 0; i < h; ++i) {
        int j = 0;
        for (; j + 8 <= w; j += 8) {
          const uint16x8_t m = vmovl_u8(vld1_u8(mask + j));
          const uint16x8_t s0 = vld1q_u16(src0 + j);
          const uint16x8_t s1 = vld1q_u16(src1 + j);
          vst1q_u16(dst + j, alpha_blend_a64_u16x8(m, s0, s1));
        }
        if (j + 4 <= w) {
          const uint16x4_t m = load_mask_u8x4_exact_u16x4(mask + j);
          const uint16x4_t s0 = vld1_u16(src0 + j);
          const uint16x4_t s1 = vld1_u16(src1 + j);
          vst1_u16(dst + j, alpha_blend_a64_u16x4(m, s0, s1));
          j += 4;
        }
        for (; j < w; ++j) {
          dst[j] = (uint16_t)AVM_BLEND_A64(mask[j], src0[j], src1[j]);
        }
        mask += mask_stride;
        src0 += src0_stride;
        src1 += src1_stride;
        dst += dst_stride;
      }
    }
  } else if (subw == 1 && subh == 1) {
    for (int i = 0; i < h; ++i) {
      int j = 0;
      for (; j + 8 <= w; j += 8) {
        const uint16x8_t m0 = vpaddlq_u8(vld1q_u8(mask + 2 * j));
        const uint16x8_t m1 =
            vpaddlq_u8(vld1q_u8(mask + mask_stride + 2 * j));
        const uint16x8_t m = vrshrq_n_u16(vaddq_u16(m0, m1), 2);
        const uint16x8_t s0 = vld1q_u16(src0 + j);
        const uint16x8_t s1 = vld1q_u16(src1 + j);
        vst1q_u16(dst + j, alpha_blend_a64_u16x8(m, s0, s1));
      }
      if (j + 4 <= w) {
        const uint16x4_t m0 = vpaddl_u8(vld1_u8(mask + 2 * j));
        const uint16x4_t m1 = vpaddl_u8(vld1_u8(mask + mask_stride + 2 * j));
        const uint16x4_t m = vrshr_n_u16(vadd_u16(m0, m1), 2);
        const uint16x4_t s0 = vld1_u16(src0 + j);
        const uint16x4_t s1 = vld1_u16(src1 + j);
        vst1_u16(dst + j, alpha_blend_a64_u16x4(m, s0, s1));
        j += 4;
      }
      for (; j < w; ++j) {
        const int m = ROUND_POWER_OF_TWO(
            mask[2 * j] + mask[2 * j + 1] + mask[mask_stride + 2 * j] +
                mask[mask_stride + 2 * j + 1],
            2);
        dst[j] = (uint16_t)AVM_BLEND_A64(m, src0[j], src1[j]);
      }
      mask += 2 * mask_stride;
      src0 += src0_stride;
      src1 += src1_stride;
      dst += dst_stride;
    }
  } else if (subw == 1 && subh == 0) {
    for (int i = 0; i < h; ++i) {
      int j = 0;
      for (; j + 8 <= w; j += 8) {
        uint16x8_t e0, o0;
        load_mask_pair_u8x8_to_u16x8(mask + 2 * j, &e0, &o0);
        const uint16x8_t m = vrshrq_n_u16(vaddq_u16(e0, o0), 1);
        const uint16x8_t s0 = vld1q_u16(src0 + j);
        const uint16x8_t s1 = vld1q_u16(src1 + j);
        vst1q_u16(dst + j, alpha_blend_a64_u16x8(m, s0, s1));
      }
      if (j + 4 <= w) {
        uint16x4_t e0, o0;
        load_mask_pair_u8x4_to_u16x4(mask + 2 * j, &e0, &o0);
        const uint16x4_t m = vrshr_n_u16(vadd_u16(e0, o0), 1);
        const uint16x4_t s0 = vld1_u16(src0 + j);
        const uint16x4_t s1 = vld1_u16(src1 + j);
        vst1_u16(dst + j, alpha_blend_a64_u16x4(m, s0, s1));
        j += 4;
      }
      for (; j < w; ++j) {
        const int m = AVM_BLEND_AVG(mask[2 * j], mask[2 * j + 1]);
        dst[j] = (uint16_t)AVM_BLEND_A64(m, src0[j], src1[j]);
      }
      mask += mask_stride;
      src0 += src0_stride;
      src1 += src1_stride;
      dst += dst_stride;
    }
  } else {
    for (int i = 0; i < h; ++i) {
      int j = 0;
      for (; j + 8 <= w; j += 8) {
        const uint16x8_t m = vrshrq_n_u16(
            vaddq_u16(vmovl_u8(vld1_u8(mask + j)),
                      vmovl_u8(vld1_u8(mask + mask_stride + j))),
            1);
        const uint16x8_t s0 = vld1q_u16(src0 + j);
        const uint16x8_t s1 = vld1q_u16(src1 + j);
        vst1q_u16(dst + j, alpha_blend_a64_u16x8(m, s0, s1));
      }
      if (j + 4 <= w) {
        const uint16x4_t m =
            vrshr_n_u16(vadd_u16(load_mask_u8x4_exact_u16x4(mask + j),
                                 load_mask_u8x4_exact_u16x4(mask + mask_stride + j)),
                        1);
        const uint16x4_t s0 = vld1_u16(src0 + j);
        const uint16x4_t s1 = vld1_u16(src1 + j);
        vst1_u16(dst + j, alpha_blend_a64_u16x4(m, s0, s1));
        j += 4;
      }
      for (; j < w; ++j) {
        const int m = AVM_BLEND_AVG(mask[j], mask[mask_stride + j]);
        dst[j] = (uint16_t)AVM_BLEND_A64(m, src0[j], src1[j]);
      }
      mask += 2 * mask_stride;
      src0 += src0_stride;
      src1 += src1_stride;
      dst += dst_stride;
    }
  }
}
