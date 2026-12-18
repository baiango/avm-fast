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

#include "config/avm_dsp_rtcd.h"
#include "config/avm_config.h"

#include "avm/avm_integer.h"
#include "avm_dsp/arm/mem_neon.h"
#include "avm_dsp/arm/transpose_neon.h"
#include "avm_dsp/avm_dsp_common.h"
#include "avm_dsp/loopfilter.h"

static INLINE uint8x8_t lpf_mask(uint8x8_t p3q3, uint8x8_t p2q2, uint8x8_t p1q1,
                                 uint8x8_t p0q0, const uint8_t blimit,
                                 const uint8_t limit) {
  // Calculate mask values for four samples
  uint32x2x2_t p0q0_p1q1;
  uint16x8_t temp_16x8;
  uint16x4_t temp0_16x4, temp1_16x4;
  uint8x8_t mask_8x8, temp_8x8;
  const uint8x8_t limit_8x8 = vdup_n_u8(limit);
  const uint16x4_t blimit_16x4 = vdup_n_u16((uint16_t)blimit);

  mask_8x8 = vabd_u8(p3q3, p2q2);
  mask_8x8 = vmax_u8(mask_8x8, vabd_u8(p2q2, p1q1));
  mask_8x8 = vmax_u8(mask_8x8, vabd_u8(p1q1, p0q0));
  mask_8x8 = vcle_u8(mask_8x8, limit_8x8);

  temp_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(mask_8x8)));
  mask_8x8 = vand_u8(mask_8x8, temp_8x8);

  p0q0_p1q1 = vtrn_u32(vreinterpret_u32_u8(p0q0), vreinterpret_u32_u8(p1q1));
  temp_8x8 = vabd_u8(vreinterpret_u8_u32(p0q0_p1q1.val[0]),
                     vreinterpret_u8_u32(p0q0_p1q1.val[1]));
  temp_16x8 = vmovl_u8(temp_8x8);
  temp0_16x4 = vshl_n_u16(vget_low_u16(temp_16x8), 1);
  temp1_16x4 = vshr_n_u16(vget_high_u16(temp_16x8), 1);
  temp0_16x4 = vadd_u16(temp0_16x4, temp1_16x4);
  temp0_16x4 = vcle_u16(temp0_16x4, blimit_16x4);
  temp_8x8 = vmovn_u16(vcombine_u16(temp0_16x4, temp0_16x4));

  mask_8x8 = vand_u8(mask_8x8, temp_8x8);

  return mask_8x8;
}

static INLINE uint8x8_t lpf_mask2(uint8x8_t p1q1, uint8x8_t p0q0,
                                  const uint8_t blimit, const uint8_t limit) {
  uint32x2x2_t p0q0_p1q1;
  uint16x8_t temp_16x8;
  uint16x4_t temp0_16x4, temp1_16x4;
  const uint16x4_t blimit_16x4 = vdup_n_u16(blimit);
  const uint8x8_t limit_8x8 = vdup_n_u8(limit);
  uint8x8_t mask_8x8, temp_8x8;

  mask_8x8 = vabd_u8(p1q1, p0q0);
  mask_8x8 = vcle_u8(mask_8x8, limit_8x8);

  temp_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(mask_8x8)));
  mask_8x8 = vand_u8(mask_8x8, temp_8x8);

  p0q0_p1q1 = vtrn_u32(vreinterpret_u32_u8(p0q0), vreinterpret_u32_u8(p1q1));
  temp_8x8 = vabd_u8(vreinterpret_u8_u32(p0q0_p1q1.val[0]),
                     vreinterpret_u8_u32(p0q0_p1q1.val[1]));
  temp_16x8 = vmovl_u8(temp_8x8);
  temp0_16x4 = vshl_n_u16(vget_low_u16(temp_16x8), 1);
  temp1_16x4 = vshr_n_u16(vget_high_u16(temp_16x8), 1);
  temp0_16x4 = vadd_u16(temp0_16x4, temp1_16x4);
  temp0_16x4 = vcle_u16(temp0_16x4, blimit_16x4);
  temp_8x8 = vmovn_u16(vcombine_u16(temp0_16x4, temp0_16x4));

  mask_8x8 = vand_u8(mask_8x8, temp_8x8);

  return mask_8x8;
}

static INLINE uint8x8_t lpf_flat_mask4(uint8x8_t p3q3, uint8x8_t p2q2,
                                       uint8x8_t p1q1, uint8x8_t p0q0) {
  const uint8x8_t thresh_8x8 = vdup_n_u8(1);  // for bd==8 threshold is always 1
  uint8x8_t flat_8x8, temp_8x8;

  flat_8x8 = vabd_u8(p1q1, p0q0);
  flat_8x8 = vmax_u8(flat_8x8, vabd_u8(p2q2, p0q0));
  flat_8x8 = vmax_u8(flat_8x8, vabd_u8(p3q3, p0q0));
  flat_8x8 = vcle_u8(flat_8x8, thresh_8x8);

  temp_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(flat_8x8)));
  flat_8x8 = vand_u8(flat_8x8, temp_8x8);

  return flat_8x8;
}

static INLINE uint8x8_t lpf_flat_mask3(uint8x8_t p2q2, uint8x8_t p1q1,
                                       uint8x8_t p0q0) {
  const uint8x8_t thresh_8x8 = vdup_n_u8(1);  // for bd==8 threshold is always 1
  uint8x8_t flat_8x8, temp_8x8;

  flat_8x8 = vabd_u8(p1q1, p0q0);
  flat_8x8 = vmax_u8(flat_8x8, vabd_u8(p2q2, p0q0));
  flat_8x8 = vcle_u8(flat_8x8, thresh_8x8);

  temp_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(flat_8x8)));
  flat_8x8 = vand_u8(flat_8x8, temp_8x8);

  return flat_8x8;
}

static INLINE uint8x8_t lpf_mask3_chroma(uint8x8_t p2q2, uint8x8_t p1q1,
                                         uint8x8_t p0q0, const uint8_t blimit,
                                         const uint8_t limit) {
  // Calculate mask3 values for four samples
  uint32x2x2_t p0q0_p1q1;
  uint16x8_t temp_16x8;
  uint16x4_t temp0_16x4, temp1_16x4;
  uint8x8_t mask_8x8, temp_8x8;
  const uint8x8_t limit_8x8 = vdup_n_u8(limit);
  const uint16x4_t blimit_16x4 = vdup_n_u16((uint16_t)blimit);

  mask_8x8 = vabd_u8(p2q2, p1q1);
  mask_8x8 = vmax_u8(mask_8x8, vabd_u8(p1q1, p0q0));
  mask_8x8 = vcle_u8(mask_8x8, limit_8x8);

  temp_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(mask_8x8)));
  mask_8x8 = vand_u8(mask_8x8, temp_8x8);

  p0q0_p1q1 = vtrn_u32(vreinterpret_u32_u8(p0q0), vreinterpret_u32_u8(p1q1));
  temp_8x8 = vabd_u8(vreinterpret_u8_u32(p0q0_p1q1.val[0]),
                     vreinterpret_u8_u32(p0q0_p1q1.val[1]));
  temp_16x8 = vmovl_u8(temp_8x8);
  temp0_16x4 = vshl_n_u16(vget_low_u16(temp_16x8), 1);
  temp1_16x4 = vshr_n_u16(vget_high_u16(temp_16x8), 1);
  temp0_16x4 = vadd_u16(temp0_16x4, temp1_16x4);
  temp0_16x4 = vcle_u16(temp0_16x4, blimit_16x4);
  temp_8x8 = vmovn_u16(vcombine_u16(temp0_16x4, temp0_16x4));

  mask_8x8 = vand_u8(mask_8x8, temp_8x8);

  return mask_8x8;
}

static void lpf_14_neon(uint8x8_t *p6q6, uint8x8_t *p5q5, uint8x8_t *p4q4,
                        uint8x8_t *p3q3, uint8x8_t *p2q2, uint8x8_t *p1q1,
                        uint8x8_t *p0q0, const uint8_t blimit,
                        const uint8_t limit, const uint8_t thresh) {
  uint16x8_t out;
  uint8x8_t out_f14_pq0, out_f14_pq1, out_f14_pq2, out_f14_pq3, out_f14_pq4,
      out_f14_pq5;
  uint8x8_t out_f7_pq0, out_f7_pq1, out_f7_pq2;
  uint8x8_t out_f4_pq0, out_f4_pq1;
  uint8x8_t mask_8x8, flat_8x8, flat2_8x8;
  uint8x8_t q0p0, q1p1, q2p2;

  // Calculate filter masks
  mask_8x8 = lpf_mask(*p3q3, *p2q2, *p1q1, *p0q0, blimit, limit);
  flat_8x8 = lpf_flat_mask4(*p3q3, *p2q2, *p1q1, *p0q0);
  flat2_8x8 = lpf_flat_mask4(*p6q6, *p5q5, *p4q4, *p0q0);
  {
    // filter 4
    int32x2x2_t ps0_qs0, ps1_qs1;
    int16x8_t filter_s16;
    const uint8x8_t thresh_f4 = vdup_n_u8(thresh);
    uint8x8_t temp0_8x8, temp1_8x8;
    int8x8_t ps0_s8, ps1_s8, qs0_s8, qs1_s8, temp_s8;
    int8x8_t op0, oq0, op1, oq1;
    int8x8_t pq_s0, pq_s1;
    int8x8_t filter_s8, filter1_s8, filter2_s8;
    int8x8_t hev_8x8;
    const int8x8_t sign_mask = vdup_n_s8(0x80);
    const int8x8_t val_4 = vdup_n_s8(4);
    const int8x8_t val_3 = vdup_n_s8(3);

    pq_s0 = veor_s8(vreinterpret_s8_u8(*p0q0), sign_mask);
    pq_s1 = veor_s8(vreinterpret_s8_u8(*p1q1), sign_mask);

    ps0_qs0 = vtrn_s32(vreinterpret_s32_s8(pq_s0), vreinterpret_s32_s8(pq_s0));
    ps1_qs1 = vtrn_s32(vreinterpret_s32_s8(pq_s1), vreinterpret_s32_s8(pq_s1));
    ps0_s8 = vreinterpret_s8_s32(ps0_qs0.val[0]);
    qs0_s8 = vreinterpret_s8_s32(ps0_qs0.val[1]);
    ps1_s8 = vreinterpret_s8_s32(ps1_qs1.val[0]);
    qs1_s8 = vreinterpret_s8_s32(ps1_qs1.val[1]);

    // hev_mask
    temp0_8x8 = vcgt_u8(vabd_u8(*p0q0, *p1q1), thresh_f4);
    temp1_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(temp0_8x8)));
    hev_8x8 = vreinterpret_s8_u8(vorr_u8(temp0_8x8, temp1_8x8));

    // add outer taps if we have high edge variance
    filter_s8 = vqsub_s8(ps1_s8, qs1_s8);
    filter_s8 = vand_s8(filter_s8, hev_8x8);

    // inner taps
    temp_s8 = vqsub_s8(qs0_s8, ps0_s8);
    filter_s16 = vmovl_s8(filter_s8);
    filter_s16 = vmlal_s8(filter_s16, temp_s8, val_3);
    filter_s8 = vqmovn_s16(filter_s16);
    filter_s8 = vand_s8(filter_s8, vreinterpret_s8_u8(mask_8x8));

    filter1_s8 = vqadd_s8(filter_s8, val_4);
    filter2_s8 = vqadd_s8(filter_s8, val_3);
    filter1_s8 = vshr_n_s8(filter1_s8, 3);
    filter2_s8 = vshr_n_s8(filter2_s8, 3);

    oq0 = veor_s8(vqsub_s8(qs0_s8, filter1_s8), sign_mask);
    op0 = veor_s8(vqadd_s8(ps0_s8, filter2_s8), sign_mask);

    hev_8x8 = vmvn_s8(hev_8x8);
    filter_s8 = vrshr_n_s8(filter1_s8, 1);
    filter_s8 = vand_s8(filter_s8, hev_8x8);

    oq1 = veor_s8(vqsub_s8(qs1_s8, filter_s8), sign_mask);
    op1 = veor_s8(vqadd_s8(ps1_s8, filter_s8), sign_mask);

    out_f4_pq0 = vreinterpret_u8_s8(vext_s8(op0, oq0, 4));
    out_f4_pq1 = vreinterpret_u8_s8(vext_s8(op1, oq1, 4));
  }
  // reverse p and q
  q0p0 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(*p0q0)));
  q1p1 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(*p1q1)));
  q2p2 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(*p2q2)));
  {
    // filter 8
    uint16x8_t out_pq0, out_pq1, out_pq2;
    out = vaddl_u8(*p3q3, *p2q2);
    out = vaddw_u8(out, *p1q1);
    out = vaddw_u8(out, *p0q0);

    out = vaddw_u8(out, q0p0);
    out_pq1 = vaddw_u8(out, *p3q3);
    out_pq2 = vaddw_u8(out_pq1, *p3q3);
    out_pq2 = vaddw_u8(out_pq2, *p2q2);
    out_pq1 = vaddw_u8(out_pq1, *p1q1);
    out_pq1 = vaddw_u8(out_pq1, q1p1);

    out_pq0 = vaddw_u8(out, *p0q0);
    out_pq0 = vaddw_u8(out_pq0, q1p1);
    out_pq0 = vaddw_u8(out_pq0, q2p2);

    out_f7_pq0 = vrshrn_n_u16(out_pq0, 3);
    out_f7_pq1 = vrshrn_n_u16(out_pq1, 3);
    out_f7_pq2 = vrshrn_n_u16(out_pq2, 3);
  }
  {
    // filter 14
    uint16x8_t out_pq0, out_pq1, out_pq2, out_pq3, out_pq4, out_pq5;
    uint16x8_t p6q6_2, p6q6_temp, qp_sum;
    uint8x8_t qp_rev;

    out = vaddw_u8(out, *p4q4);
    out = vaddw_u8(out, *p5q5);
    out = vaddw_u8(out, *p6q6);

    out_pq5 = vaddw_u8(out, *p4q4);
    out_pq4 = vaddw_u8(out_pq5, *p3q3);
    out_pq3 = vaddw_u8(out_pq4, *p2q2);

    out_pq5 = vaddw_u8(out_pq5, *p5q5);
    out_pq4 = vaddw_u8(out_pq4, *p5q5);

    out_pq0 = vaddw_u8(out, *p1q1);
    out_pq1 = vaddw_u8(out_pq0, *p2q2);
    out_pq2 = vaddw_u8(out_pq1, *p3q3);

    out_pq0 = vaddw_u8(out_pq0, *p0q0);
    out_pq1 = vaddw_u8(out_pq1, *p0q0);

    out_pq1 = vaddw_u8(out_pq1, *p6q6);
    p6q6_2 = vaddl_u8(*p6q6, *p6q6);
    out_pq2 = vaddq_u16(out_pq2, p6q6_2);
    p6q6_temp = vaddw_u8(p6q6_2, *p6q6);
    out_pq3 = vaddq_u16(out_pq3, p6q6_temp);
    p6q6_temp = vaddw_u8(p6q6_temp, *p6q6);
    out_pq4 = vaddq_u16(out_pq4, p6q6_temp);
    p6q6_temp = vaddq_u16(p6q6_temp, p6q6_2);
    out_pq5 = vaddq_u16(out_pq5, p6q6_temp);

    out_pq4 = vaddw_u8(out_pq4, q1p1);

    qp_sum = vaddl_u8(q2p2, q1p1);
    out_pq3 = vaddq_u16(out_pq3, qp_sum);

    qp_rev = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(*p3q3)));
    qp_sum = vaddw_u8(qp_sum, qp_rev);
    out_pq2 = vaddq_u16(out_pq2, qp_sum);

    qp_rev = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(*p4q4)));
    qp_sum = vaddw_u8(qp_sum, qp_rev);
    out_pq1 = vaddq_u16(out_pq1, qp_sum);

    qp_rev = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(*p5q5)));
    qp_sum = vaddw_u8(qp_sum, qp_rev);
    out_pq0 = vaddq_u16(out_pq0, qp_sum);

    out_pq0 = vaddw_u8(out_pq0, q0p0);

    out_f14_pq0 = vrshrn_n_u16(out_pq0, 4);
    out_f14_pq1 = vrshrn_n_u16(out_pq1, 4);
    out_f14_pq2 = vrshrn_n_u16(out_pq2, 4);
    out_f14_pq3 = vrshrn_n_u16(out_pq3, 4);
    out_f14_pq4 = vrshrn_n_u16(out_pq4, 4);
    out_f14_pq5 = vrshrn_n_u16(out_pq5, 4);
  }
  {
    uint8x8_t filter4_cond, filter8_cond, filter14_cond;
    filter8_cond = vand_u8(flat_8x8, mask_8x8);
    filter4_cond = vmvn_u8(filter8_cond);
    filter14_cond = vand_u8(filter8_cond, flat2_8x8);

    // filter4 outputs
    *p0q0 = vbsl_u8(filter4_cond, out_f4_pq0, *p0q0);
    *p1q1 = vbsl_u8(filter4_cond, out_f4_pq1, *p1q1);

    // filter8 outputs
    *p0q0 = vbsl_u8(filter8_cond, out_f7_pq0, *p0q0);
    *p1q1 = vbsl_u8(filter8_cond, out_f7_pq1, *p1q1);
    *p2q2 = vbsl_u8(filter8_cond, out_f7_pq2, *p2q2);

    // filter14 outputs
    *p0q0 = vbsl_u8(filter14_cond, out_f14_pq0, *p0q0);
    *p1q1 = vbsl_u8(filter14_cond, out_f14_pq1, *p1q1);
    *p2q2 = vbsl_u8(filter14_cond, out_f14_pq2, *p2q2);
    *p3q3 = vbsl_u8(filter14_cond, out_f14_pq3, *p3q3);
    *p4q4 = vbsl_u8(filter14_cond, out_f14_pq4, *p4q4);
    *p5q5 = vbsl_u8(filter14_cond, out_f14_pq5, *p5q5);
  }
}

static void lpf_8_neon(uint8x8_t *p3q3, uint8x8_t *p2q2, uint8x8_t *p1q1,
                       uint8x8_t *p0q0, const uint8_t blimit,
                       const uint8_t limit, const uint8_t thresh) {
  uint16x8_t out;
  uint8x8_t out_f7_pq0, out_f7_pq1, out_f7_pq2;
  uint8x8_t out_f4_pq0, out_f4_pq1;
  uint8x8_t mask_8x8, flat_8x8;

  // Calculate filter masks
  mask_8x8 = lpf_mask(*p3q3, *p2q2, *p1q1, *p0q0, blimit, limit);
  flat_8x8 = lpf_flat_mask4(*p3q3, *p2q2, *p1q1, *p0q0);
  {
    // filter 4
    int32x2x2_t ps0_qs0, ps1_qs1;
    int16x8_t filter_s16;
    const uint8x8_t thresh_f4 = vdup_n_u8(thresh);
    uint8x8_t temp0_8x8, temp1_8x8;
    int8x8_t ps0_s8, ps1_s8, qs0_s8, qs1_s8, temp_s8;
    int8x8_t op0, oq0, op1, oq1;
    int8x8_t pq_s0, pq_s1;
    int8x8_t filter_s8, filter1_s8, filter2_s8;
    int8x8_t hev_8x8;
    const int8x8_t sign_mask = vdup_n_s8(0x80);
    const int8x8_t val_4 = vdup_n_s8(4);
    const int8x8_t val_3 = vdup_n_s8(3);

    pq_s0 = veor_s8(vreinterpret_s8_u8(*p0q0), sign_mask);
    pq_s1 = veor_s8(vreinterpret_s8_u8(*p1q1), sign_mask);

    ps0_qs0 = vtrn_s32(vreinterpret_s32_s8(pq_s0), vreinterpret_s32_s8(pq_s0));
    ps1_qs1 = vtrn_s32(vreinterpret_s32_s8(pq_s1), vreinterpret_s32_s8(pq_s1));
    ps0_s8 = vreinterpret_s8_s32(ps0_qs0.val[0]);
    qs0_s8 = vreinterpret_s8_s32(ps0_qs0.val[1]);
    ps1_s8 = vreinterpret_s8_s32(ps1_qs1.val[0]);
    qs1_s8 = vreinterpret_s8_s32(ps1_qs1.val[1]);

    // hev_mask
    temp0_8x8 = vcgt_u8(vabd_u8(*p0q0, *p1q1), thresh_f4);
    temp1_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(temp0_8x8)));
    hev_8x8 = vreinterpret_s8_u8(vorr_u8(temp0_8x8, temp1_8x8));

    // add outer taps if we have high edge variance
    filter_s8 = vqsub_s8(ps1_s8, qs1_s8);
    filter_s8 = vand_s8(filter_s8, hev_8x8);

    // inner taps
    temp_s8 = vqsub_s8(qs0_s8, ps0_s8);
    filter_s16 = vmovl_s8(filter_s8);
    filter_s16 = vmlal_s8(filter_s16, temp_s8, val_3);
    filter_s8 = vqmovn_s16(filter_s16);
    filter_s8 = vand_s8(filter_s8, vreinterpret_s8_u8(mask_8x8));

    filter1_s8 = vqadd_s8(filter_s8, val_4);
    filter2_s8 = vqadd_s8(filter_s8, val_3);
    filter1_s8 = vshr_n_s8(filter1_s8, 3);
    filter2_s8 = vshr_n_s8(filter2_s8, 3);

    oq0 = veor_s8(vqsub_s8(qs0_s8, filter1_s8), sign_mask);
    op0 = veor_s8(vqadd_s8(ps0_s8, filter2_s8), sign_mask);

    hev_8x8 = vmvn_s8(hev_8x8);
    filter_s8 = vrshr_n_s8(filter1_s8, 1);
    filter_s8 = vand_s8(filter_s8, hev_8x8);

    oq1 = veor_s8(vqsub_s8(qs1_s8, filter_s8), sign_mask);
    op1 = veor_s8(vqadd_s8(ps1_s8, filter_s8), sign_mask);

    out_f4_pq0 = vreinterpret_u8_s8(vext_s8(op0, oq0, 4));
    out_f4_pq1 = vreinterpret_u8_s8(vext_s8(op1, oq1, 4));
  }
  {
    // filter 8
    uint16x8_t out_pq0, out_pq1, out_pq2;
    uint8x8_t q0p0, q1p1, q2p2;

    out = vaddl_u8(*p3q3, *p2q2);
    out = vaddw_u8(out, *p1q1);
    out = vaddw_u8(out, *p0q0);

    // reverse p and q
    q0p0 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(*p0q0)));
    q1p1 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(*p1q1)));
    q2p2 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(*p2q2)));

    out = vaddw_u8(out, q0p0);
    out_pq1 = vaddw_u8(out, *p3q3);
    out_pq2 = vaddw_u8(out_pq1, *p3q3);
    out_pq2 = vaddw_u8(out_pq2, *p2q2);
    out_pq1 = vaddw_u8(out_pq1, *p1q1);
    out_pq1 = vaddw_u8(out_pq1, q1p1);

    out_pq0 = vaddw_u8(out, *p0q0);
    out_pq0 = vaddw_u8(out_pq0, q1p1);
    out_pq0 = vaddw_u8(out_pq0, q2p2);

    out_f7_pq0 = vrshrn_n_u16(out_pq0, 3);
    out_f7_pq1 = vrshrn_n_u16(out_pq1, 3);
    out_f7_pq2 = vrshrn_n_u16(out_pq2, 3);
  }
  {
    uint8x8_t filter4_cond, filter8_cond;
    filter8_cond = vand_u8(flat_8x8, mask_8x8);
    filter4_cond = vmvn_u8(filter8_cond);

    // filter4 outputs
    *p0q0 = vbsl_u8(filter4_cond, out_f4_pq0, *p0q0);
    *p1q1 = vbsl_u8(filter4_cond, out_f4_pq1, *p1q1);

    // filter8 outputs
    *p0q0 = vbsl_u8(filter8_cond, out_f7_pq0, *p0q0);
    *p1q1 = vbsl_u8(filter8_cond, out_f7_pq1, *p1q1);
    *p2q2 = vbsl_u8(filter8_cond, out_f7_pq2, *p2q2);
  }
}

static void lpf_6_neon(uint8x8_t *p2q2, uint8x8_t *p1q1, uint8x8_t *p0q0,
                       const uint8_t blimit, const uint8_t limit,
                       const uint8_t thresh) {
  uint16x8_t out;
  uint8x8_t out_f6_pq0, out_f6_pq1;
  uint8x8_t out_f4_pq0, out_f4_pq1;
  uint8x8_t mask_8x8, flat_8x8;

  // Calculate filter masks
  mask_8x8 = lpf_mask3_chroma(*p2q2, *p1q1, *p0q0, blimit, limit);
  flat_8x8 = lpf_flat_mask3(*p2q2, *p1q1, *p0q0);
  {
    // filter 4
    int32x2x2_t ps0_qs0, ps1_qs1;
    int16x8_t filter_s16;
    const uint8x8_t thresh_f4 = vdup_n_u8(thresh);
    uint8x8_t temp0_8x8, temp1_8x8;
    int8x8_t ps0_s8, ps1_s8, qs0_s8, qs1_s8, temp_s8;
    int8x8_t op0, oq0, op1, oq1;
    int8x8_t pq_s0, pq_s1;
    int8x8_t filter_s8, filter1_s8, filter2_s8;
    int8x8_t hev_8x8;
    const int8x8_t sign_mask = vdup_n_s8(0x80);
    const int8x8_t val_4 = vdup_n_s8(4);
    const int8x8_t val_3 = vdup_n_s8(3);

    pq_s0 = veor_s8(vreinterpret_s8_u8(*p0q0), sign_mask);
    pq_s1 = veor_s8(vreinterpret_s8_u8(*p1q1), sign_mask);

    ps0_qs0 = vtrn_s32(vreinterpret_s32_s8(pq_s0), vreinterpret_s32_s8(pq_s0));
    ps1_qs1 = vtrn_s32(vreinterpret_s32_s8(pq_s1), vreinterpret_s32_s8(pq_s1));
    ps0_s8 = vreinterpret_s8_s32(ps0_qs0.val[0]);
    qs0_s8 = vreinterpret_s8_s32(ps0_qs0.val[1]);
    ps1_s8 = vreinterpret_s8_s32(ps1_qs1.val[0]);
    qs1_s8 = vreinterpret_s8_s32(ps1_qs1.val[1]);

    // hev_mask
    temp0_8x8 = vcgt_u8(vabd_u8(*p0q0, *p1q1), thresh_f4);
    temp1_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(temp0_8x8)));
    hev_8x8 = vreinterpret_s8_u8(vorr_u8(temp0_8x8, temp1_8x8));

    // add outer taps if we have high edge variance
    filter_s8 = vqsub_s8(ps1_s8, qs1_s8);
    filter_s8 = vand_s8(filter_s8, hev_8x8);

    // inner taps
    temp_s8 = vqsub_s8(qs0_s8, ps0_s8);
    filter_s16 = vmovl_s8(filter_s8);
    filter_s16 = vmlal_s8(filter_s16, temp_s8, val_3);
    filter_s8 = vqmovn_s16(filter_s16);
    filter_s8 = vand_s8(filter_s8, vreinterpret_s8_u8(mask_8x8));

    filter1_s8 = vqadd_s8(filter_s8, val_4);
    filter2_s8 = vqadd_s8(filter_s8, val_3);
    filter1_s8 = vshr_n_s8(filter1_s8, 3);
    filter2_s8 = vshr_n_s8(filter2_s8, 3);

    oq0 = veor_s8(vqsub_s8(qs0_s8, filter1_s8), sign_mask);
    op0 = veor_s8(vqadd_s8(ps0_s8, filter2_s8), sign_mask);

    filter_s8 = vrshr_n_s8(filter1_s8, 1);
    filter_s8 = vbic_s8(filter_s8, hev_8x8);

    oq1 = veor_s8(vqsub_s8(qs1_s8, filter_s8), sign_mask);
    op1 = veor_s8(vqadd_s8(ps1_s8, filter_s8), sign_mask);

    out_f4_pq0 = vreinterpret_u8_s8(vext_s8(op0, oq0, 4));
    out_f4_pq1 = vreinterpret_u8_s8(vext_s8(op1, oq1, 4));
  }
  {
    // filter 6
    uint16x8_t out_pq0, out_pq1;
    uint8x8_t pq_rev;

    out = vaddl_u8(*p0q0, *p1q1);
    out = vaddq_u16(out, out);
    out = vaddw_u8(out, *p2q2);

    pq_rev = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(*p0q0)));
    out = vaddw_u8(out, pq_rev);

    out_pq0 = vaddw_u8(out, pq_rev);
    pq_rev = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(*p1q1)));
    out_pq0 = vaddw_u8(out_pq0, pq_rev);

    out_pq1 = vaddw_u8(out, *p2q2);
    out_pq1 = vaddw_u8(out_pq1, *p2q2);

    out_f6_pq0 = vrshrn_n_u16(out_pq0, 3);
    out_f6_pq1 = vrshrn_n_u16(out_pq1, 3);
  }
  {
    uint8x8_t filter4_cond, filter6_cond;
    filter6_cond = vand_u8(flat_8x8, mask_8x8);
    filter4_cond = vmvn_u8(filter6_cond);

    // filter4 outputs
    *p0q0 = vbsl_u8(filter4_cond, out_f4_pq0, *p0q0);
    *p1q1 = vbsl_u8(filter4_cond, out_f4_pq1, *p1q1);

    // filter6 outputs
    *p0q0 = vbsl_u8(filter6_cond, out_f6_pq0, *p0q0);
    *p1q1 = vbsl_u8(filter6_cond, out_f6_pq1, *p1q1);
  }
}

static void lpf_4_neon(uint8x8_t *p1q1, uint8x8_t *p0q0, const uint8_t blimit,
                       const uint8_t limit, const uint8_t thresh) {
  int32x2x2_t ps0_qs0, ps1_qs1;
  int16x8_t filter_s16;
  const uint8x8_t thresh_f4 = vdup_n_u8(thresh);
  uint8x8_t mask_8x8, temp0_8x8, temp1_8x8;
  int8x8_t ps0_s8, ps1_s8, qs0_s8, qs1_s8, temp_s8;
  int8x8_t op0, oq0, op1, oq1;
  int8x8_t pq_s0, pq_s1;
  int8x8_t filter_s8, filter1_s8, filter2_s8;
  int8x8_t hev_8x8;
  const int8x8_t sign_mask = vdup_n_s8(0x80);
  const int8x8_t val_4 = vdup_n_s8(4);
  const int8x8_t val_3 = vdup_n_s8(3);

  // Calculate filter mask
  mask_8x8 = lpf_mask2(*p1q1, *p0q0, blimit, limit);

  pq_s0 = veor_s8(vreinterpret_s8_u8(*p0q0), sign_mask);
  pq_s1 = veor_s8(vreinterpret_s8_u8(*p1q1), sign_mask);

  ps0_qs0 = vtrn_s32(vreinterpret_s32_s8(pq_s0), vreinterpret_s32_s8(pq_s0));
  ps1_qs1 = vtrn_s32(vreinterpret_s32_s8(pq_s1), vreinterpret_s32_s8(pq_s1));
  ps0_s8 = vreinterpret_s8_s32(ps0_qs0.val[0]);
  qs0_s8 = vreinterpret_s8_s32(ps0_qs0.val[1]);
  ps1_s8 = vreinterpret_s8_s32(ps1_qs1.val[0]);
  qs1_s8 = vreinterpret_s8_s32(ps1_qs1.val[1]);

  // hev_mask
  temp0_8x8 = vcgt_u8(vabd_u8(*p0q0, *p1q1), thresh_f4);
  temp1_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(temp0_8x8)));
  hev_8x8 = vreinterpret_s8_u8(vorr_u8(temp0_8x8, temp1_8x8));

  // add outer taps if we have high edge variance
  filter_s8 = vqsub_s8(ps1_s8, qs1_s8);
  filter_s8 = vand_s8(filter_s8, hev_8x8);

  // inner taps
  temp_s8 = vqsub_s8(qs0_s8, ps0_s8);
  filter_s16 = vmovl_s8(filter_s8);
  filter_s16 = vmlal_s8(filter_s16, temp_s8, val_3);
  filter_s8 = vqmovn_s16(filter_s16);
  filter_s8 = vand_s8(filter_s8, vreinterpret_s8_u8(mask_8x8));

  filter1_s8 = vqadd_s8(filter_s8, val_4);
  filter2_s8 = vqadd_s8(filter_s8, val_3);
  filter1_s8 = vshr_n_s8(filter1_s8, 3);
  filter2_s8 = vshr_n_s8(filter2_s8, 3);

  oq0 = veor_s8(vqsub_s8(qs0_s8, filter1_s8), sign_mask);
  op0 = veor_s8(vqadd_s8(ps0_s8, filter2_s8), sign_mask);

  filter_s8 = vrshr_n_s8(filter1_s8, 1);
  filter_s8 = vbic_s8(filter_s8, hev_8x8);

  oq1 = veor_s8(vqsub_s8(qs1_s8, filter_s8), sign_mask);
  op1 = veor_s8(vqadd_s8(ps1_s8, filter_s8), sign_mask);

  *p0q0 = vreinterpret_u8_s8(vext_s8(op0, oq0, 4));
  *p1q1 = vreinterpret_u8_s8(vext_s8(op1, oq1, 4));
}

void avm_lpf_vertical_14_neon(uint8_t *src, int stride, const uint8_t *blimit,
                              const uint8_t *limit, const uint8_t *thresh) {
  uint8x16_t row0, row1, row2, row3;
  uint8x8_t pxp3, p6p2, p5p1, p4p0;
  uint8x8_t q0q4, q1q5, q2q6, q3qy;
  uint32x2x2_t p6q6_p2q2, p5q5_p1q1, p4q4_p0q0, pxqx_p3q3;
  uint32x2_t pq_rev;
  uint8x8_t p0q0, p1q1, p2q2, p3q3, p4q4, p5q5, p6q6;
  // row0: x p6 p5 p4 p3 p2 p1 p0 | q0 q1 q2 q3 q4 q5 q6 y
  // row1: x p6 p5 p4 p3 p2 p1 p0 | q0 q1 q2 q3 q4 q5 q6 y
  // row2: x p6 p5 p4 p3 p2 p1 p0 | q0 q1 q2 q3 q4 q5 q6 y
  // row3: x p6 p5 p4 p3 p2 p1 p0 | q0 q1 q2 q3 q4 q5 q6 y
  load_u8_16x4(src - 8, stride, &row0, &row1, &row2, &row3);
  pxp3 = vget_low_u8(row0);
  p6p2 = vget_low_u8(row1);
  p5p1 = vget_low_u8(row2);
  p4p0 = vget_low_u8(row3);
  transpose_elems_inplace_u8_8x4(&pxp3, &p6p2, &p5p1, &p4p0);
  q0q4 = vget_high_u8(row0);
  q1q5 = vget_high_u8(row1);
  q2q6 = vget_high_u8(row2);
  q3qy = vget_high_u8(row3);
  transpose_elems_inplace_u8_8x4(&q0q4, &q1q5, &q2q6, &q3qy);
  pq_rev = vrev64_u32(vreinterpret_u32_u8(q3qy));
  pxqx_p3q3 = vtrn_u32(vreinterpret_u32_u8(pxp3), pq_rev);
  pq_rev = vrev64_u32(vreinterpret_u32_u8(q1q5));
  p5q5_p1q1 = vtrn_u32(vreinterpret_u32_u8(p5p1), pq_rev);
  pq_rev = vrev64_u32(vreinterpret_u32_u8(q0q4));
  p4q4_p0q0 = vtrn_u32(vreinterpret_u32_u8(p4p0), pq_rev);
  pq_rev = vrev64_u32(vreinterpret_u32_u8(q2q6));
  p6q6_p2q2 = vtrn_u32(vreinterpret_u32_u8(p6p2), pq_rev);
  p0q0 = vreinterpret_u8_u32(p4q4_p0q0.val[1]);
  p1q1 = vreinterpret_u8_u32(p5q5_p1q1.val[1]);
  p2q2 = vreinterpret_u8_u32(p6q6_p2q2.val[1]);
  p3q3 = vreinterpret_u8_u32(pxqx_p3q3.val[1]);
  p4q4 = vreinterpret_u8_u32(p4q4_p0q0.val[0]);
  p5q5 = vreinterpret_u8_u32(p5q5_p1q1.val[0]);
  p6q6 = vreinterpret_u8_u32(p6q6_p2q2.val[0]);
  lpf_14_neon(&p6q6, &p5q5, &p4q4, &p3q3, &p2q2, &p1q1, &p0q0, *blimit, *limit,
              *thresh);
  pxqx_p3q3 = vtrn_u32(pxqx_p3q3.val[0], vreinterpret_u32_u8(p3q3));
  p5q5_p1q1 = vtrn_u32(vreinterpret_u32_u8(p5q5), vreinterpret_u32_u8(p1q1));
  p4q4_p0q0 = vtrn_u32(vreinterpret_u32_u8(p4q4), vreinterpret_u32_u8(p0q0));
  p6q6_p2q2 = vtrn_u32(vreinterpret_u32_u8(p6q6), vreinterpret_u32_u8(p2q2));
  pxqx_p3q3.val[1] = vrev64_u32(pxqx_p3q3.val[1]);
  p5q5_p1q1.val[1] = vrev64_u32(p5q5_p1q1.val[1]);
  p4q4_p0q0.val[1] = vrev64_u32(p4q4_p0q0.val[1]);
  p6q6_p2q2.val[1] = vrev64_u32(p6q6_p2q2.val[1]);
  q0q4 = vreinterpret_u8_u32(p4q4_p0q0.val[1]);
  q1q5 = vreinterpret_u8_u32(p5q5_p1q1.val[1]);
  q2q6 = vreinterpret_u8_u32(p6q6_p2q2.val[1]);
  q3qy = vreinterpret_u8_u32(pxqx_p3q3.val[1]);
  transpose_elems_inplace_u8_8x4(&q0q4, &q1q5, &q2q6, &q3qy);
  pxp3 = vreinterpret_u8_u32(pxqx_p3q3.val[0]);
  p6p2 = vreinterpret_u8_u32(p6q6_p2q2.val[0]);
  p5p1 = vreinterpret_u8_u32(p5q5_p1q1.val[0]);
  p4p0 = vreinterpret_u8_u32(p4q4_p0q0.val[0]);
  transpose_elems_inplace_u8_8x4(&pxp3, &p6p2, &p5p1, &p4p0);
  row0 = vcombine_u8(pxp3, q0q4);
  row1 = vcombine_u8(p6p2, q1q5);
  row2 = vcombine_u8(p5p1, q2q6);
  row3 = vcombine_u8(p4p0, q3qy);
  store_u8_16x4(src - 8, stride, row0, row1, row2, row3);
}

void avm_lpf_vertical_14_dual_neon(
    uint8_t *s, int pitch, const uint8_t *blimit0, const uint8_t *limit0,
    const uint8_t *thresh0, const uint8_t *blimit1, const uint8_t *limit1,
    const uint8_t *thresh1) {
  avm_lpf_vertical_14_neon(s, pitch, blimit0, limit0, thresh0);
  avm_lpf_vertical_14_neon(s + 4 * pitch, pitch, blimit1, limit1, thresh1);
}

void avm_lpf_vertical_14_quad_neon(uint8_t *s, int pitch, const uint8_t *blimit,
                                   const uint8_t *limit,
                                   const uint8_t *thresh) {
  avm_lpf_vertical_14_dual_neon(s, pitch, blimit, limit, thresh, blimit, limit,
                                thresh);
  avm_lpf_vertical_14_dual_neon(s + 2 * MI_SIZE * pitch, pitch, blimit, limit,
                                thresh, blimit, limit, thresh);
}

void avm_lpf_vertical_8_neon(uint8_t *src, int stride, const uint8_t *blimit,
                             const uint8_t *limit, const uint8_t *thresh) {
  uint32x2x2_t p2q2_p1q1, p3q3_p0q0;
  uint32x2_t pq_rev;
  uint8x8_t p3q0, p2q1, p1q2, p0q3;
  uint8x8_t p0q0, p1q1, p2q2, p3q3;
  // row0: p3 p2 p1 p0 | q0 q1 q2 q3
  // row1: p3 p2 p1 p0 | q0 q1 q2 q3
  // row2: p3 p2 p1 p0 | q0 q1 q2 q3
  // row3: p3 p2 p1 p0 | q0 q1 q2 q3
  load_u8_8x4(src - 4, stride, &p3q0, &p2q1, &p1q2, &p0q3);
  transpose_elems_inplace_u8_8x4(&p3q0, &p2q1, &p1q2, &p0q3);
  pq_rev = vrev64_u32(vreinterpret_u32_u8(p0q3));
  p3q3_p0q0 = vtrn_u32(vreinterpret_u32_u8(p3q0), pq_rev);
  pq_rev = vrev64_u32(vreinterpret_u32_u8(p1q2));
  p2q2_p1q1 = vtrn_u32(vreinterpret_u32_u8(p2q1), pq_rev);
  p0q0 = vreinterpret_u8_u32(vrev64_u32(p3q3_p0q0.val[1]));
  p1q1 = vreinterpret_u8_u32(vrev64_u32(p2q2_p1q1.val[1]));
  p2q2 = vreinterpret_u8_u32(p2q2_p1q1.val[0]);
  p3q3 = vreinterpret_u8_u32(p3q3_p0q0.val[0]);
  lpf_8_neon(&p3q3, &p2q2, &p1q1, &p0q0, *blimit, *limit, *thresh);
  pq_rev = vrev64_u32(vreinterpret_u32_u8(p0q0));
  p3q3_p0q0 = vtrn_u32(vreinterpret_u32_u8(p3q3), pq_rev);
  pq_rev = vrev64_u32(vreinterpret_u32_u8(p1q1));
  p2q2_p1q1 = vtrn_u32(vreinterpret_u32_u8(p2q2), pq_rev);
  p0q3 = vreinterpret_u8_u32(vrev64_u32(p3q3_p0q0.val[1]));
  p1q2 = vreinterpret_u8_u32(vrev64_u32(p2q2_p1q1.val[1]));
  p2q1 = vreinterpret_u8_u32(p2q2_p1q1.val[0]);
  p3q0 = vreinterpret_u8_u32(p3q3_p0q0.val[0]);
  transpose_elems_inplace_u8_8x4(&p3q0, &p2q1, &p1q2, &p0q3);
  store_u8_8x4(src - 4, stride, p3q0, p2q1, p1q2, p0q3);
}

void avm_lpf_vertical_8_dual_neon(uint8_t *s, int pitch, const uint8_t *blimit0,
                                  const uint8_t *limit0, const uint8_t *thresh0,
                                  const uint8_t *blimit1, const uint8_t *limit1,
                                  const uint8_t *thresh1) {
  avm_lpf_vertical_8_neon(s, pitch, blimit0, limit0, thresh0);
  avm_lpf_vertical_8_neon(s + 4 * pitch, pitch, blimit1, limit1, thresh1);
}

void avm_lpf_vertical_8_quad_neon(uint8_t *s, int pitch, const uint8_t *blimit,
                                  const uint8_t *limit, const uint8_t *thresh) {
  avm_lpf_vertical_8_dual_neon(s, pitch, blimit, limit, thresh, blimit, limit,
                               thresh);
  avm_lpf_vertical_8_dual_neon(s + 2 * MI_SIZE * pitch, pitch, blimit, limit,
                               thresh, blimit, limit, thresh);
}
void avm_lpf_vertical_6_neon(uint8_t *src, int stride, const uint8_t *blimit,
                             const uint8_t *limit, const uint8_t *thresh) {
  uint32x2x2_t p2q2_p1q1, pxqy_p0q0;
  uint32x2_t pq_rev;
  uint8x8_t pxq0, p2q1, p1q2, p0qy;
  uint8x8_t p0q0, p1q1, p2q2, pxqy;
  // row0: px p2 p1 p0 | q0 q1 q2 qy
  // row1: px p2 p1 p0 | q0 q1 q2 qy
  // row2: px p2 p1 p0 | q0 q1 q2 qy
  // row3: px p2 p1 p0 | q0 q1 q2 qy
  load_u8_8x4(src - 4, stride, &pxq0, &p2q1, &p1q2, &p0qy);
  transpose_elems_inplace_u8_8x4(&pxq0, &p2q1, &p1q2, &p0qy);
  pq_rev = vrev64_u32(vreinterpret_u32_u8(p0qy));
  pxqy_p0q0 = vtrn_u32(vreinterpret_u32_u8(pxq0), pq_rev);
  pq_rev = vrev64_u32(vreinterpret_u32_u8(p1q2));
  p2q2_p1q1 = vtrn_u32(vreinterpret_u32_u8(p2q1), pq_rev);
  p0q0 = vreinterpret_u8_u32(vrev64_u32(pxqy_p0q0.val[1]));
  p1q1 = vreinterpret_u8_u32(vrev64_u32(p2q2_p1q1.val[1]));
  p2q2 = vreinterpret_u8_u32(p2q2_p1q1.val[0]);
  pxqy = vreinterpret_u8_u32(pxqy_p0q0.val[0]);
  lpf_6_neon(&p2q2, &p1q1, &p0q0, *blimit, *limit, *thresh);
  pq_rev = vrev64_u32(vreinterpret_u32_u8(p0q0));
  pxqy_p0q0 = vtrn_u32(vreinterpret_u32_u8(pxqy), pq_rev);
  pq_rev = vrev64_u32(vreinterpret_u32_u8(p1q1));
  p2q2_p1q1 = vtrn_u32(vreinterpret_u32_u8(p2q2), pq_rev);
  p0qy = vreinterpret_u8_u32(vrev64_u32(pxqy_p0q0.val[1]));
  p1q2 = vreinterpret_u8_u32(vrev64_u32(p2q2_p1q1.val[1]));
  p2q1 = vreinterpret_u8_u32(p2q2_p1q1.val[0]);
  pxq0 = vreinterpret_u8_u32(pxqy_p0q0.val[0]);
  transpose_elems_inplace_u8_8x4(&pxq0, &p2q1, &p1q2, &p0qy);
  store_u8_8x4(src - 4, stride, pxq0, p2q1, p1q2, p0qy);
}

void avm_lpf_vertical_6_dual_neon(uint8_t *s, int pitch, const uint8_t *blimit0,
                                  const uint8_t *limit0, const uint8_t *thresh0,
                                  const uint8_t *blimit1, const uint8_t *limit1,
                                  const uint8_t *thresh1) {
  avm_lpf_vertical_6_neon(s, pitch, blimit0, limit0, thresh0);
  avm_lpf_vertical_6_neon(s + 4 * pitch, pitch, blimit1, limit1, thresh1);
}

void avm_lpf_vertical_6_quad_neon(uint8_t *s, int pitch, const uint8_t *blimit,
                                  const uint8_t *limit, const uint8_t *thresh) {
  avm_lpf_vertical_6_dual_neon(s, pitch, blimit, limit, thresh, blimit, limit,
                               thresh);
  avm_lpf_vertical_6_dual_neon(s + 2 * MI_SIZE * pitch, pitch, blimit, limit,
                               thresh, blimit, limit, thresh);
}

void avm_lpf_vertical_4_neon(uint8_t *src, int stride, const uint8_t *blimit,
                             const uint8_t *limit, const uint8_t *thresh) {
  uint32x2x2_t p1q0_p0q1, p1q1_p0q0, p1p0_q1q0;
  uint32x2_t pq_rev;
  uint8x8_t p1p0, q0q1;
  uint8x8_t p0q0, p1q1;
  // row0: p1 p0 | q0 q1
  // row1: p1 p0 | q0 q1
  // row2: p1 p0 | q0 q1
  // row3: p1 p0 | q0 q1
  load_unaligned_u8_4x4(src - 2, stride, &p1p0, &q0q1);
  transpose_elems_inplace_u8_4x4(&p1p0, &q0q1);
  p1q0_p0q1 = vtrn_u32(vreinterpret_u32_u8(p1p0), vreinterpret_u32_u8(q0q1));
  pq_rev = vrev64_u32(p1q0_p0q1.val[1]);
  p1q1_p0q0 = vtrn_u32(p1q0_p0q1.val[0], pq_rev);
  p1q1 = vreinterpret_u8_u32(p1q1_p0q0.val[0]);
  p0q0 = vreinterpret_u8_u32(p1q1_p0q0.val[1]);
  lpf_4_neon(&p1q1, &p0q0, *blimit, *limit, *thresh);
  p1p0_q1q0 = vtrn_u32(vreinterpret_u32_u8(p1q1), vreinterpret_u32_u8(p0q0));
  p1p0 = vreinterpret_u8_u32(p1p0_q1q0.val[0]);
  q0q1 = vreinterpret_u8_u32(vrev64_u32(p1p0_q1q0.val[1]));
  transpose_elems_inplace_u8_4x4(&p1p0, &q0q1);
  store_u8x4_strided_x2(src - 2, 2 * stride, p1p0);
  store_u8x4_strided_x2(src + stride - 2, 2 * stride, q0q1);
}

void avm_lpf_vertical_4_dual_neon(uint8_t *s, int pitch, const uint8_t *blimit0,
                                  const uint8_t *limit0, const uint8_t *thresh0,
                                  const uint8_t *blimit1, const uint8_t *limit1,
                                  const uint8_t *thresh1) {
  avm_lpf_vertical_4_neon(s, pitch, blimit0, limit0, thresh0);
  avm_lpf_vertical_4_neon(s + 4 * pitch, pitch, blimit1, limit1, thresh1);
}

void avm_lpf_vertical_4_quad_neon(uint8_t *s, int pitch, const uint8_t *blimit,
                                  const uint8_t *limit, const uint8_t *thresh) {
  avm_lpf_vertical_4_dual_neon(s, pitch, blimit, limit, thresh, blimit, limit,
                               thresh);
  avm_lpf_vertical_4_dual_neon(s + 2 * MI_SIZE * pitch, pitch, blimit, limit,
                               thresh, blimit, limit, thresh);
}

void avm_lpf_horizontal_14_neon(uint8_t *src, int stride, const uint8_t *blimit,
                                const uint8_t *limit, const uint8_t *thresh) {
  uint8x8_t p6q6 = load_u8_4x2(src - 7 * stride, 13 * stride);
  uint8x8_t p5q5 = load_u8_4x2(src - 6 * stride, 11 * stride);
  uint8x8_t p4q4 = load_u8_4x2(src - 5 * stride, 9 * stride);
  uint8x8_t p3q3 = load_u8_4x2(src - 4 * stride, 7 * stride);
  uint8x8_t p2q2 = load_u8_4x2(src - 3 * stride, 5 * stride);
  uint8x8_t p1q1 = load_u8_4x2(src - 2 * stride, 3 * stride);
  uint8x8_t p0q0 = load_u8_4x2(src - 1 * stride, 1 * stride);

  lpf_14_neon(&p6q6, &p5q5, &p4q4, &p3q3, &p2q2, &p1q1, &p0q0, *blimit, *limit,
              *thresh);
  store_u8x4_strided_x2(src - 1 * stride, 1 * stride, p0q0);
  store_u8x4_strided_x2(src - 2 * stride, 3 * stride, p1q1);
  store_u8x4_strided_x2(src - 3 * stride, 5 * stride, p2q2);
  store_u8x4_strided_x2(src - 4 * stride, 7 * stride, p3q3);
  store_u8x4_strided_x2(src - 5 * stride, 9 * stride, p4q4);
  store_u8x4_strided_x2(src - 6 * stride, 11 * stride, p5q5);
}

void avm_lpf_horizontal_14_dual_neon(
    uint8_t *s, int pitch, const uint8_t *blimit0, const uint8_t *limit0,
    const uint8_t *thresh0, const uint8_t *blimit1, const uint8_t *limit1,
    const uint8_t *thresh1) {
  avm_lpf_horizontal_14_neon(s, pitch, blimit0, limit0, thresh0);
  avm_lpf_horizontal_14_neon(s + 4, pitch, blimit1, limit1, thresh1);
}

// TODO(any): Rewrite in NEON (similar to quad SSE2 functions) for better speed
// up.
void avm_lpf_horizontal_14_quad_neon(uint8_t *s, int pitch,
                                     const uint8_t *blimit,
                                     const uint8_t *limit,
                                     const uint8_t *thresh) {
  avm_lpf_horizontal_14_dual_neon(s, pitch, blimit, limit, thresh, blimit,
                                  limit, thresh);
  avm_lpf_horizontal_14_dual_neon(s + 2 * MI_SIZE, pitch, blimit, limit, thresh,
                                  blimit, limit, thresh);
}

void avm_lpf_horizontal_8_neon(uint8_t *src, int stride, const uint8_t *blimit,
                               const uint8_t *limit, const uint8_t *thresh) {
  uint8x8_t p0q0, p1q1, p2q2, p3q3;

  p3q3 = vreinterpret_u8_u32(vld1_dup_u32((uint32_t *)(src - 4 * stride)));
  p2q2 = vreinterpret_u8_u32(vld1_dup_u32((uint32_t *)(src - 3 * stride)));
  p1q1 = vreinterpret_u8_u32(vld1_dup_u32((uint32_t *)(src - 2 * stride)));
  p0q0 = vreinterpret_u8_u32(vld1_dup_u32((uint32_t *)(src - 1 * stride)));
  p0q0 = vreinterpret_u8_u32(vld1_lane_u32((uint32_t *)(src + 0 * stride),
                                           vreinterpret_u32_u8(p0q0), 1));
  p1q1 = vreinterpret_u8_u32(vld1_lane_u32((uint32_t *)(src + 1 * stride),
                                           vreinterpret_u32_u8(p1q1), 1));
  p2q2 = vreinterpret_u8_u32(vld1_lane_u32((uint32_t *)(src + 2 * stride),
                                           vreinterpret_u32_u8(p2q2), 1));
  p3q3 = vreinterpret_u8_u32(vld1_lane_u32((uint32_t *)(src + 3 * stride),
                                           vreinterpret_u32_u8(p3q3), 1));

  lpf_8_neon(&p3q3, &p2q2, &p1q1, &p0q0, *blimit, *limit, *thresh);

  vst1_lane_u32((uint32_t *)(src - 4 * stride), vreinterpret_u32_u8(p3q3), 0);
  vst1_lane_u32((uint32_t *)(src - 3 * stride), vreinterpret_u32_u8(p2q2), 0);
  vst1_lane_u32((uint32_t *)(src - 2 * stride), vreinterpret_u32_u8(p1q1), 0);
  vst1_lane_u32((uint32_t *)(src - 1 * stride), vreinterpret_u32_u8(p0q0), 0);
  vst1_lane_u32((uint32_t *)(src + 0 * stride), vreinterpret_u32_u8(p0q0), 1);
  vst1_lane_u32((uint32_t *)(src + 1 * stride), vreinterpret_u32_u8(p1q1), 1);
  vst1_lane_u32((uint32_t *)(src + 2 * stride), vreinterpret_u32_u8(p2q2), 1);
  vst1_lane_u32((uint32_t *)(src + 3 * stride), vreinterpret_u32_u8(p3q3), 1);
}

void avm_lpf_horizontal_6_neon(uint8_t *src, int stride, const uint8_t *blimit,
                               const uint8_t *limit, const uint8_t *thresh) {
  uint8x8_t p0q0, p1q1, p2q2;

  p2q2 = vreinterpret_u8_u32(vld1_dup_u32((uint32_t *)(src - 3 * stride)));
  p1q1 = vreinterpret_u8_u32(vld1_dup_u32((uint32_t *)(src - 2 * stride)));
  p0q0 = vreinterpret_u8_u32(vld1_dup_u32((uint32_t *)(src - 1 * stride)));
  p0q0 = vreinterpret_u8_u32(vld1_lane_u32((uint32_t *)(src + 0 * stride),
                                           vreinterpret_u32_u8(p0q0), 1));
  p1q1 = vreinterpret_u8_u32(vld1_lane_u32((uint32_t *)(src + 1 * stride),
                                           vreinterpret_u32_u8(p1q1), 1));
  p2q2 = vreinterpret_u8_u32(vld1_lane_u32((uint32_t *)(src + 2 * stride),
                                           vreinterpret_u32_u8(p2q2), 1));

  lpf_6_neon(&p2q2, &p1q1, &p0q0, *blimit, *limit, *thresh);

  vst1_lane_u32((uint32_t *)(src - 3 * stride), vreinterpret_u32_u8(p2q2), 0);
  vst1_lane_u32((uint32_t *)(src - 2 * stride), vreinterpret_u32_u8(p1q1), 0);
  vst1_lane_u32((uint32_t *)(src - 1 * stride), vreinterpret_u32_u8(p0q0), 0);
  vst1_lane_u32((uint32_t *)(src + 0 * stride), vreinterpret_u32_u8(p0q0), 1);
  vst1_lane_u32((uint32_t *)(src + 1 * stride), vreinterpret_u32_u8(p1q1), 1);
  vst1_lane_u32((uint32_t *)(src + 2 * stride), vreinterpret_u32_u8(p2q2), 1);
}

void avm_lpf_horizontal_4_neon(uint8_t *src, int stride, const uint8_t *blimit,
                               const uint8_t *limit, const uint8_t *thresh) {
  uint8x8_t p1q1 = load_u8_4x2(src - 2 * stride, 3 * stride);
  uint8x8_t p0q0 = load_u8_4x2(src - 1 * stride, 1 * stride);

  lpf_4_neon(&p1q1, &p0q0, *blimit, *limit, *thresh);

  store_u8x4_strided_x2(src - 1 * stride, 1 * stride, p0q0);
  store_u8x4_strided_x2(src - 2 * stride, 3 * stride, p1q1);
}

// ---------------------------------------------------------------------------
// High-bit-depth generic edge filters.
// ---------------------------------------------------------------------------

static INLINE int hbd_lpf_maxval(int bd) {
  switch (bd) {
    case 10: return 1023;
    case 12: return 4095;
    case 8:
    default: return 255;
  }
}

static INLINE int32x4_t hbd_lpf_round_shift11(int32x4_t v) {
  return vshlq_s32(vaddq_s32(v, vdupq_n_s32(1 << (3 + DF_SHIFT - 1))),
                   vdupq_n_s32(-(3 + DF_SHIFT)));
}

static INLINE uint16x4_t hbd_lpf_clip_u16(int32x4_t v, int32x4_t v_max) {
  v = vminq_s32(vmaxq_s32(v, vdupq_n_s32(0)), v_max);
  return vmovn_u32(vreinterpretq_u32_s32(v));
}

// floor(1023 / x) for x in [1, 1023]; x > 1023 has a zero quotient.
static const uint16_t k_hbd_zero_weight[1024] = {
  0, 1023, 511, 341, 255, 204, 170, 146, 127, 113, 102, 93, 85, 78, 73, 68,
  63, 60, 56, 53, 51, 48, 46, 44, 42, 40, 39, 37, 36, 35, 34, 33,
  31, 31, 30, 29, 28, 27, 26, 26, 25, 24, 24, 23, 23, 22, 22, 21,
  21, 20, 20, 20, 19, 19, 18, 18, 18, 17, 17, 17, 17, 16, 16, 16,
  15, 15, 15, 15, 15, 14, 14, 14, 14, 14, 13, 13, 13, 13, 13, 12,
  12, 12, 12, 12, 12, 12, 11, 11, 11, 11, 11, 11, 11, 11, 10, 10,
  10, 10, 10, 10, 10, 10, 10, 9, 9, 9, 9, 9, 9, 9, 9, 9,
  9, 9, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
  7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
  7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
  6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5,
  5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
  5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4,
  4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
  4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
  4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
  3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
  3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
  3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
  3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
  3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
  3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
};

static INLINE int hbd_lpf_active_taps(int32x4_t delta_side, int width) {
  const int max_abs =
      (int)vmaxvq_u32(vreinterpretq_u32_s32(vabsq_s32(delta_side)));
  if (max_abs == 0) return width;
  // Products with magnitude <= 1023 round to zero in hbd_lpf_round_shift11().
  const int zero_weight = max_abs <= 1023 ? k_hbd_zero_weight[max_abs] : 0;
  const int active = width - zero_weight;
  return active > 0 ? active : 0;
}

typedef struct {
  int width;
  int width_neg;
  int width_pos;
  int q_thresh_clamp;
  int delta_neg_mult;
  int delta_pos_mult;
  int32x4_t v_clamp;
  int32x4_t v_max;
} HbdHorizParams;

static INLINE void hbd_lpf_horiz_prepare(int q_threshold, int width_neg,
                                         int width_pos, int bd,
                                         HbdHorizParams *p) {
  p->width = AVMMAX(width_neg, width_pos);
  p->width_neg = width_neg;
  p->width_pos = width_pos;
  p->q_thresh_clamp = q_threshold * q_thresh_mults[p->width - 1];
  p->delta_neg_mult = w_mult[width_neg - 1];
  p->delta_pos_mult = w_mult[width_pos - 1];
  p->v_clamp = vdupq_n_s32(p->q_thresh_clamp);
  p->v_max = vdupq_n_s32(hbd_lpf_maxval(bd));
}

static INLINE void hbd_lpf_asym_horizontal_4cols_prepared(
    const HbdHorizParams *p, uint16_t *s, int pitch, int is_lossless_neg,
    int is_lossless_pos) {
  const int width_neg = p->width_neg;
  const int width_pos = p->width_pos;
  const int width = p->width;
  const int32x4_t v_clamp = p->v_clamp;
  const int32x4_t v_max = p->v_max;

  const int32x4_t c0 = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(s)));
  const int32x4_t cm1 =
      vreinterpretq_s32_u32(vmovl_u16(vld1_u16(s - pitch)));
  const int32x4_t cp1 =
      vreinterpretq_s32_u32(vmovl_u16(vld1_u16(s + pitch)));
  const int32x4_t cm2 =
      vreinterpretq_s32_u32(vmovl_u16(vld1_u16(s - 2 * pitch)));

  int32x4_t delta = vsubq_s32(vmulq_n_s32(vsubq_s32(c0, cm1), 3),
                              vsubq_s32(cp1, cm2));
  delta = vshlq_n_s32(delta, 2);
  delta = vmaxq_s32(vminq_s32(delta, v_clamp), vnegq_s32(v_clamp));
  if (vmaxvq_u32(vreinterpretq_u32_s32(vabsq_s32(delta))) == 0) return;

  if (width_neg == width_pos && !is_lossless_neg && !is_lossless_pos) {
    const int w = width_neg;
    const int32x4_t delta_side = vmulq_n_s32(delta, p->delta_neg_mult);
    const int active = hbd_lpf_active_taps(delta_side, w);
    if (active > 0) {
      const int32x4_t adj0 = hbd_lpf_round_shift11(vmulq_n_s32(delta_side, w));
      vst1_u16(s - pitch, hbd_lpf_clip_u16(vaddq_s32(cm1, adj0), v_max));
      vst1_u16(s, hbd_lpf_clip_u16(vsubq_s32(c0, adj0), v_max));
      if (active > 1) {
        const int32x4_t adj1 =
            hbd_lpf_round_shift11(vmulq_n_s32(delta_side, w - 1));
        vst1_u16(s - 2 * pitch,
                 hbd_lpf_clip_u16(vaddq_s32(cm2, adj1), v_max));
        vst1_u16(s + pitch, hbd_lpf_clip_u16(vsubq_s32(cp1, adj1), v_max));
        for (int i = 2; i < active; i++) {
          uint16_t *pn = s + (-(i + 1)) * pitch;
          uint16_t *pp = s + i * pitch;
          const int32x4_t cur_n =
              vreinterpretq_s32_u32(vmovl_u16(vld1_u16(pn)));
          const int32x4_t cur_p =
              vreinterpretq_s32_u32(vmovl_u16(vld1_u16(pp)));
          const int32x4_t adj =
              hbd_lpf_round_shift11(vmulq_n_s32(delta_side, w - i));
          vst1_u16(pn, hbd_lpf_clip_u16(vaddq_s32(cur_n, adj), v_max));
          vst1_u16(pp, hbd_lpf_clip_u16(vsubq_s32(cur_p, adj), v_max));
        }
      }
    }
    return;
  }

  if (!is_lossless_neg) {
    const int32x4_t delta_neg = vmulq_n_s32(delta, p->delta_neg_mult);
    const int active = hbd_lpf_active_taps(delta_neg, width_neg);
    if (active > 0) {
      const int32x4_t adj0 =
          hbd_lpf_round_shift11(vmulq_n_s32(delta_neg, width_neg));
      vst1_u16(s - pitch, hbd_lpf_clip_u16(vaddq_s32(cm1, adj0), v_max));
      if (active > 1) {
        const int32x4_t adj1 =
            hbd_lpf_round_shift11(vmulq_n_s32(delta_neg, width_neg - 1));
        vst1_u16(s - 2 * pitch,
                 hbd_lpf_clip_u16(vaddq_s32(cm2, adj1), v_max));
        for (int i = 2; i < active; i++) {
          uint16_t *p_row = s + (-(i + 1)) * pitch;
          const int32x4_t cur =
              vreinterpretq_s32_u32(vmovl_u16(vld1_u16(p_row)));
          const int32x4_t adj =
              hbd_lpf_round_shift11(vmulq_n_s32(delta_neg, width_neg - i));
          vst1_u16(p_row, hbd_lpf_clip_u16(vaddq_s32(cur, adj), v_max));
        }
      }
    }
  }
  if (!is_lossless_pos) {
    const int32x4_t delta_pos = vmulq_n_s32(delta, p->delta_pos_mult);
    const int active = hbd_lpf_active_taps(delta_pos, width_pos);
    if (active > 0) {
      const int32x4_t adj0 =
          hbd_lpf_round_shift11(vmulq_n_s32(delta_pos, width_pos));
      vst1_u16(s, hbd_lpf_clip_u16(vsubq_s32(c0, adj0), v_max));
      if (active > 1) {
        const int32x4_t adj1 =
            hbd_lpf_round_shift11(vmulq_n_s32(delta_pos, width_pos - 1));
        vst1_u16(s + pitch, hbd_lpf_clip_u16(vsubq_s32(cp1, adj1), v_max));
        for (int i = 2; i < active; i++) {
          uint16_t *p_row = s + i * pitch;
          const int32x4_t cur =
              vreinterpretq_s32_u32(vmovl_u16(vld1_u16(p_row)));
          const int32x4_t adj =
              hbd_lpf_round_shift11(vmulq_n_s32(delta_pos, width_pos - i));
          vst1_u16(p_row, hbd_lpf_clip_u16(vsubq_s32(cur, adj), v_max));
        }
      }
    }
  }
  (void)width;
}

static INLINE void hbd_lpf_asym_horizontal_4cols(
    int q_threshold, int width_neg, int width_pos, uint16_t *s, int pitch,
    int bd, int is_lossless_neg, int is_lossless_pos) {
  if (width_neg < 1 || width_pos < 1) return;
  HbdHorizParams params;
  hbd_lpf_horiz_prepare(q_threshold, width_neg, width_pos, bd, &params);
  hbd_lpf_asym_horizontal_4cols_prepared(&params, s, pitch, is_lossless_neg,
                                         is_lossless_pos);
}

void avm_highbd_lpf_horizontal_generic_pair_neon(
    uint16_t *s0, uint16_t *s1, int pitch, int filt_width_neg,
    int filt_width_pos, const uint16_t *q_thresh,
    const uint16_t *side_thresh, int bd, int is_lossless_neg,
    int is_lossless_pos) {
  const int filt_neg = (filt_width_neg >> 1) - 1;
  const int filter0 = filt_choice_highbd(s0, pitch, filt_width_neg,
                                         filt_width_pos, *q_thresh,
                                         *side_thresh, s0 + 4 - 1);
  const int width_neg0 = AVMMIN(filter0, filt_neg);
  const int valid0 = filter0 >= 1 && width_neg0 >= 1;
  const int filter1 = filt_choice_highbd(s1, pitch, filt_width_neg,
                                         filt_width_pos, *q_thresh,
                                         *side_thresh, s1 + 4 - 1);
  const int width_neg1 = AVMMIN(filter1, filt_neg);
  const int valid1 = filter1 >= 1 && width_neg1 >= 1;
  if (!valid0 && !valid1) return;

  HbdHorizParams p0, p1;
  if (!valid0) {
    hbd_lpf_horiz_prepare(*q_thresh, width_neg1, filter1, bd, &p1);
    hbd_lpf_asym_horizontal_4cols_prepared(&p1, s1, pitch, is_lossless_neg,
                                           is_lossless_pos);
    return;
  }
  if (!valid1) {
    hbd_lpf_horiz_prepare(*q_thresh, width_neg0, filter0, bd, &p0);
    hbd_lpf_asym_horizontal_4cols_prepared(&p0, s0, pitch, is_lossless_neg,
                                           is_lossless_pos);
    return;
  }
  if (filter0 == filter1 && width_neg0 == width_neg1) {
    hbd_lpf_horiz_prepare(*q_thresh, width_neg0, filter0, bd, &p0);
    hbd_lpf_asym_horizontal_4cols_prepared(&p0, s0, pitch, is_lossless_neg,
                                           is_lossless_pos);
    hbd_lpf_asym_horizontal_4cols_prepared(&p0, s1, pitch, is_lossless_neg,
                                           is_lossless_pos);
    return;
  }
  hbd_lpf_horiz_prepare(*q_thresh, width_neg0, filter0, bd, &p0);
  hbd_lpf_asym_horizontal_4cols_prepared(&p0, s0, pitch, is_lossless_neg,
                                         is_lossless_pos);
  hbd_lpf_horiz_prepare(*q_thresh, width_neg1, filter1, bd, &p1);
  hbd_lpf_asym_horizontal_4cols_prepared(&p1, s1, pitch, is_lossless_neg,
                                         is_lossless_pos);
}

void avm_highbd_lpf_horizontal_generic_neon(
    uint16_t *s, int pitch, int filt_width_neg, int filt_width_pos,
    const uint16_t *q_thresh, const uint16_t *side_thresh, int bd,
    int is_lossless_neg, int is_lossless_pos) {
  if (*q_thresh == 0 || *side_thresh == 0) return;
  const int filt_neg = (filt_width_neg >> 1) - 1;
  const int filter = filt_choice_highbd(s, pitch, filt_width_neg,
                                        filt_width_pos, *q_thresh,
                                        *side_thresh, s + 4 - 1);
  const int width_neg = AVMMIN(filter, filt_neg);
  if (filter < 1 || width_neg < 1) return;
  hbd_lpf_asym_horizontal_4cols(*q_thresh, width_neg, filter, s, pitch, bd,
                                is_lossless_neg, is_lossless_pos);
}

static const int32_t k_hbd_neg_mul[9][8] = {
  { 0, 0, 0, 0, 0, 0, 0, 0 },
  { 0, 0, 0, 0, 0, 0, 0, 1 },
  { 0, 0, 0, 0, 0, 0, 1, 2 },
  { 0, 0, 0, 0, 0, 1, 2, 3 },
  { 0, 0, 0, 0, 1, 2, 3, 4 },
  { 0, 0, 0, 1, 2, 3, 4, 5 },
  { 0, 0, 1, 2, 3, 4, 5, 6 },
  { 0, 1, 2, 3, 4, 5, 6, 7 },
  { 1, 2, 3, 4, 5, 6, 7, 8 }
};
static const int32_t k_hbd_pos_mul[9][8] = {
  { 0, 0, 0, 0, 0, 0, 0, 0 },
  { 1, 0, 0, 0, 0, 0, 0, 0 },
  { 2, 1, 0, 0, 0, 0, 0, 0 },
  { 3, 2, 1, 0, 0, 0, 0, 0 },
  { 4, 3, 2, 1, 0, 0, 0, 0 },
  { 5, 4, 3, 2, 1, 0, 0, 0 },
  { 6, 5, 4, 3, 2, 1, 0, 0 },
  { 7, 6, 5, 4, 3, 2, 1, 0 },
  { 8, 7, 6, 5, 4, 3, 2, 1 }
};
static const uint16_t k_hbd_neg_mask[9][8] = {
  { 0, 0, 0, 0, 0, 0, 0, 0 },
  { 0, 0, 0, 0, 0, 0, 0, 0xffff },
  { 0, 0, 0, 0, 0, 0, 0xffff, 0xffff },
  { 0, 0, 0, 0, 0, 0xffff, 0xffff, 0xffff },
  { 0, 0, 0, 0, 0xffff, 0xffff, 0xffff, 0xffff },
  { 0, 0, 0, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff },
  { 0, 0, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff },
  { 0, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff },
  { 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff }
};
static const uint16_t k_hbd_pos_mask[9][8] = {
  { 0, 0, 0, 0, 0, 0, 0, 0 },
  { 0xffff, 0, 0, 0, 0, 0, 0, 0 },
  { 0xffff, 0xffff, 0, 0, 0, 0, 0, 0 },
  { 0xffff, 0xffff, 0xffff, 0, 0, 0, 0, 0 },
  { 0xffff, 0xffff, 0xffff, 0xffff, 0, 0, 0, 0 },
  { 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0, 0, 0 },
  { 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0, 0 },
  { 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0 },
  { 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff }
};

static INLINE uint16x4_t hbd_gather_u16_4rows(const uint16_t *p, int pitch) {
  uint16x4_t v = vdup_n_u16(0);
  v = vld1_lane_u16(p + 0 * pitch, v, 0);
  v = vld1_lane_u16(p + 1 * pitch, v, 1);
  v = vld1_lane_u16(p + 2 * pitch, v, 2);
  v = vld1_lane_u16(p + 3 * pitch, v, 3);
  return v;
}

static INLINE void hbd_scatter_u16_4rows(uint16_t *p, int pitch,
                                         uint16x4_t v) {
  vst1_lane_u16(p + 0 * pitch, v, 0);
  vst1_lane_u16(p + 1 * pitch, v, 1);
  vst1_lane_u16(p + 2 * pitch, v, 2);
  vst1_lane_u16(p + 3 * pitch, v, 3);
}

static INLINE uint16x4_t hbd_lpf_apply_u16x4(uint16x4_t col, int32x4_t adj,
                                             int add, int32x4_t v_max) {
  const int32x4_t cur = vreinterpretq_s32_u32(vmovl_u16(col));
  const int32x4_t res = add ? vaddq_s32(cur, adj) : vsubq_s32(cur, adj);
  return hbd_lpf_clip_u16(res, v_max);
}

static INLINE uint16x8_t hbd_lpf_wide_apply_u16x8(uint16x8_t px,
                                                  int32x4_t adj_lo,
                                                  int32x4_t adj_hi, int add,
                                                  int32x4_t v_max, int maxval,
                                                  int safe16) {
  if (safe16) {
    const int16x8_t adj = vcombine_s16(vmovn_s32(adj_lo), vmovn_s32(adj_hi));
    const int16x8_t cur = vreinterpretq_s16_u16(px);
    const int16x8_t res = add ? vaddq_s16(cur, adj) : vsubq_s16(cur, adj);
    const uint16x8_t clamped =
        vreinterpretq_u16_s16(vmaxq_s16(res, vdupq_n_s16(0)));
    return vminq_u16(clamped, vdupq_n_u16((uint16_t)maxval));
  }
  const int32x4_t lo =
      vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(px)));
  const int32x4_t hi =
      vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(px)));
  const int32x4_t rlo = add ? vaddq_s32(lo, adj_lo) : vsubq_s32(lo, adj_lo);
  const int32x4_t rhi = add ? vaddq_s32(hi, adj_hi) : vsubq_s32(hi, adj_hi);
  return vcombine_u16(hbd_lpf_clip_u16(rlo, v_max),
                      hbd_lpf_clip_u16(rhi, v_max));
}

void avm_highbd_lpf_vertical_generic_neon(
    uint16_t *s, int pitch, int filt_width_neg, int filt_width_pos,
    const uint16_t *q_thresh, const uint16_t *side_thresh, int bd,
    int is_lossless_neg, int is_lossless_pos) {
  if (*q_thresh == 0 || *side_thresh == 0) return;
  const int filt_neg = (filt_width_neg >> 1) - 1;
  const int filter = filt_choice_highbd(
      s, 1, filt_width_neg, filt_width_pos, *q_thresh, *side_thresh,
      s + 3 * pitch);
  const int width_neg = AVMMIN(filter, filt_neg);
  const int width_pos = filter;
  if (width_neg < 1 || width_pos < 1) return;
  if (is_lossless_neg && is_lossless_pos) return;

  const int width = AVMMAX(width_neg, width_pos);
  const int q_thresh_clamp = *q_thresh * q_thresh_mults[width - 1];
  const int maxval = hbd_lpf_maxval(bd);
  const int32x4_t v_max = vdupq_n_s32(maxval);
  // |delta| <= q_thresh_clamp, and wide-side multipliers are at most 120 in
  // magnitude, so |adj| <= floor((q_thresh_clamp * 120 + 1024) / 2048) <=
  // 28652 for q_thresh_clamp <= 489000. Pixel + adj then fits in int16.
  const int wide_safe16 = q_thresh_clamp <= 489000;
  const int delta_neg_mult = w_mult[width_neg - 1];
  const int delta_pos_mult = w_mult[width_pos - 1];

  // Narrow edges: transpose four rows and apply all four updates together.
  if (width_neg <= 3 && width_pos <= 3) {
    uint16x4_t r0 = vld1_u16(s + 0 * pitch - 2);
    uint16x4_t r1 = vld1_u16(s + 1 * pitch - 2);
    uint16x4_t r2 = vld1_u16(s + 2 * pitch - 2);
    uint16x4_t r3 = vld1_u16(s + 3 * pitch - 2);
    transpose_elems_inplace_u16_4x4(&r0, &r1, &r2, &r3);
    uint16x4_t m2 = r0;
    uint16x4_t m1 = r1;
    uint16x4_t p0 = r2;
    uint16x4_t p1 = r3;

    const int32x4_t vm2 = vreinterpretq_s32_u32(vmovl_u16(m2));
    const int32x4_t vm1 = vreinterpretq_s32_u32(vmovl_u16(m1));
    const int32x4_t vp0 = vreinterpretq_s32_u32(vmovl_u16(p0));
    const int32x4_t vp1 = vreinterpretq_s32_u32(vmovl_u16(p1));
    int32x4_t delta = vsubq_s32(
        vmulq_n_s32(vsubq_s32(vp0, vm1), 3), vsubq_s32(vp1, vm2));
    delta = vshlq_n_s32(delta, 2);
    const int32x4_t v_clamp = vdupq_n_s32(q_thresh_clamp);
    delta = vmaxq_s32(vminq_s32(delta, v_clamp), vnegq_s32(v_clamp));
    if (vmaxvq_u32(vreinterpretq_u32_s32(vabsq_s32(delta))) == 0) return;

    if (width_neg == 1 && width_pos == 1) {
      const int32x4_t delta_side = vmulq_n_s32(delta, w_mult[0]);
      const int32x4_t adj0 = hbd_lpf_round_shift11(delta_side);
      if (!is_lossless_neg) {
        m1 = hbd_lpf_apply_u16x4(m1, adj0, 1, v_max);
      }
      if (!is_lossless_pos) {
        p0 = hbd_lpf_apply_u16x4(p0, adj0, 0, v_max);
      }
      const uint16x4x2_t z = vzip_u16(m1, p0);
      const uint32x2_t lo = vreinterpret_u32_u16(z.val[0]);
      const uint32x2_t hi = vreinterpret_u32_u16(z.val[1]);
      const uint32_t w0 = vget_lane_u32(lo, 0);
      const uint32_t w1 = vget_lane_u32(lo, 1);
      const uint32_t w2 = vget_lane_u32(hi, 0);
      const uint32_t w3 = vget_lane_u32(hi, 1);
      memcpy(s + 0 * pitch - 1, &w0, sizeof(w0));
      memcpy(s + 1 * pitch - 1, &w1, sizeof(w1));
      memcpy(s + 2 * pitch - 1, &w2, sizeof(w2));
      memcpy(s + 3 * pitch - 1, &w3, sizeof(w3));
      return;
    }

    if (width_neg == 2 && width_pos == 2) {
      const int32x4_t delta_side = vmulq_n_s32(delta, w_mult[1]);
      const int32x4_t adj0 =
          hbd_lpf_round_shift11(vmulq_n_s32(delta_side, 2));
      const int32x4_t adj1 = hbd_lpf_round_shift11(delta_side);
      if (!is_lossless_neg) {
        m1 = hbd_lpf_apply_u16x4(m1, adj0, 1, v_max);
        m2 = hbd_lpf_apply_u16x4(m2, adj1, 1, v_max);
      }
      if (!is_lossless_pos) {
        p0 = hbd_lpf_apply_u16x4(p0, adj0, 0, v_max);
        p1 = hbd_lpf_apply_u16x4(p1, adj1, 0, v_max);
      }
    } else {
      if (!is_lossless_neg) {
        const int32x4_t delta_neg = vmulq_n_s32(delta, delta_neg_mult);
        for (int i = 0; i < width_neg; i++) {
          const int32x4_t adj =
              hbd_lpf_round_shift11(vmulq_n_s32(delta_neg, width_neg - i));
          if (i == 0) {
            m1 = hbd_lpf_apply_u16x4(m1, adj, 1, v_max);
          } else if (i == 1) {
            m2 = hbd_lpf_apply_u16x4(m2, adj, 1, v_max);
          } else {
            const uint16x4_t m3 = hbd_lpf_apply_u16x4(
                hbd_gather_u16_4rows(s - 3, pitch), adj, 1, v_max);
            hbd_scatter_u16_4rows(s - 3, pitch, m3);
          }
        }
      }
      if (!is_lossless_pos) {
        const int32x4_t delta_pos = vmulq_n_s32(delta, delta_pos_mult);
        for (int i = 0; i < width_pos; i++) {
          const int32x4_t adj =
              hbd_lpf_round_shift11(vmulq_n_s32(delta_pos, width_pos - i));
          if (i == 0) {
            p0 = hbd_lpf_apply_u16x4(p0, adj, 0, v_max);
          } else if (i == 1) {
            p1 = hbd_lpf_apply_u16x4(p1, adj, 0, v_max);
          } else {
            const uint16x4_t p2 = hbd_lpf_apply_u16x4(
                hbd_gather_u16_4rows(s + 2, pitch), adj, 0, v_max);
            hbd_scatter_u16_4rows(s + 2, pitch, p2);
          }
        }
      }
    }

    uint16x4_t o0 = m2;
    uint16x4_t o1 = m1;
    uint16x4_t o2 = p0;
    uint16x4_t o3 = p1;
    transpose_elems_inplace_u16_4x4(&o0, &o1, &o2, &o3);
    vst1_u16(s + 0 * pitch - 2, o0);
    vst1_u16(s + 1 * pitch - 2, o1);
    vst1_u16(s + 2 * pitch - 2, o2);
    vst1_u16(s + 3 * pitch - 2, o3);
    return;
  }

  // Evaluate all four clamped deltas together in four lanes.
  uint16x4_t r0 = vld1_u16(s + 0 * pitch - 2);
  uint16x4_t r1 = vld1_u16(s + 1 * pitch - 2);
  uint16x4_t r2 = vld1_u16(s + 2 * pitch - 2);
  uint16x4_t r3 = vld1_u16(s + 3 * pitch - 2);
  transpose_elems_inplace_u16_4x4(&r0, &r1, &r2, &r3);
  const uint16x4_t vm2 = r0;
  const uint16x4_t vm1 = r1;
  const uint16x4_t vp0 = r2;
  const uint16x4_t vp1 = r3;
  int32x4_t v_delta = vsubq_s32(
      vmulq_n_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vp0)),
                            vreinterpretq_s32_u32(vmovl_u16(vm1))),
                  3),
      vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vp1)),
                vreinterpretq_s32_u32(vmovl_u16(vm2))));
  v_delta = vshlq_n_s32(v_delta, 2);
  const int32x4_t v_clamp = vdupq_n_s32(q_thresh_clamp);
  v_delta = vmaxq_s32(vminq_s32(v_delta, v_clamp), vnegq_s32(v_clamp));
  if (vmaxvq_u32(vreinterpretq_u32_s32(vabsq_s32(v_delta))) == 0) return;

  // Narrow sides of mixed-width edges update all four rows at once.
  if (!is_lossless_neg && width_neg < 4) {
    const int32x4_t v_delta_neg = vmulq_n_s32(v_delta, delta_neg_mult);
    for (int i = 0; i < width_neg; i++) {
      const int32x4_t adj = hbd_lpf_round_shift11(
          vmulq_n_s32(v_delta_neg, width_neg - i));
      const uint16x4_t col = hbd_lpf_apply_u16x4(
          hbd_gather_u16_4rows(s - (i + 1), pitch), adj, 1, v_max);
      hbd_scatter_u16_4rows(s - (i + 1), pitch, col);
    }
  }
  if (!is_lossless_pos && width_pos < 4) {
    const int32x4_t v_delta_pos = vmulq_n_s32(v_delta, delta_pos_mult);
    for (int i = 0; i < width_pos; i++) {
      const int32x4_t adj = hbd_lpf_round_shift11(
          vmulq_n_s32(v_delta_pos, width_pos - i));
      const uint16x4_t col = hbd_lpf_apply_u16x4(
          hbd_gather_u16_4rows(s + i, pitch), adj, 0, v_max);
      hbd_scatter_u16_4rows(s + i, pitch, col);
    }
  }

  if (!is_lossless_neg && width_neg >= 4) {
    const int32x4_t v_delta_neg = vmulq_n_s32(v_delta, delta_neg_mult);
    const int32x4_t v_neg_mul_lo = vld1q_s32(k_hbd_neg_mul[width_neg]);
    const int32x4_t v_neg_mul_hi = vld1q_s32(k_hbd_neg_mul[width_neg] + 4);
    if (width_neg == 8) {
#define HBD_LPF_VERTICAL_NEG_FULL(r, lane)                                   \
  do {                                                                       \
    uint16_t *base = s + (r)*pitch;                                          \
    const uint16x8_t px = vld1q_u16(base - 8);                               \
    const int32x4_t adj_lo = hbd_lpf_round_shift11(                          \
        vmulq_laneq_s32(v_neg_mul_lo, v_delta_neg, lane));                   \
    const int32x4_t adj_hi = hbd_lpf_round_shift11(                          \
        vmulq_laneq_s32(v_neg_mul_hi, v_delta_neg, lane));                   \
    vst1q_u16(base - 8, hbd_lpf_wide_apply_u16x8(                            \
              px, adj_lo, adj_hi, 1, v_max, maxval, wide_safe16));           \
  } while (0)
      HBD_LPF_VERTICAL_NEG_FULL(0, 0);
      HBD_LPF_VERTICAL_NEG_FULL(1, 1);
      HBD_LPF_VERTICAL_NEG_FULL(2, 2);
      HBD_LPF_VERTICAL_NEG_FULL(3, 3);
#undef HBD_LPF_VERTICAL_NEG_FULL
    } else {
      const uint16x8_t v_neg_mask = vld1q_u16(k_hbd_neg_mask[width_neg]);
#define HBD_LPF_VERTICAL_NEG_MASKED(r, lane)                                 \
  do {                                                                       \
    uint16_t *base = s + (r)*pitch;                                          \
    const uint16x8_t px = vld1q_u16(base - 8);                               \
    const int32x4_t adj_lo = hbd_lpf_round_shift11(                          \
        vmulq_laneq_s32(v_neg_mul_lo, v_delta_neg, lane));                   \
    const int32x4_t adj_hi = hbd_lpf_round_shift11(                          \
        vmulq_laneq_s32(v_neg_mul_hi, v_delta_neg, lane));                   \
    const uint16x8_t res = hbd_lpf_wide_apply_u16x8(                         \
        px, adj_lo, adj_hi, 1, v_max, maxval, wide_safe16);                  \
    vst1q_u16(base - 8, vbslq_u16(v_neg_mask, res, px));                     \
  } while (0)
      HBD_LPF_VERTICAL_NEG_MASKED(0, 0);
      HBD_LPF_VERTICAL_NEG_MASKED(1, 1);
      HBD_LPF_VERTICAL_NEG_MASKED(2, 2);
      HBD_LPF_VERTICAL_NEG_MASKED(3, 3);
#undef HBD_LPF_VERTICAL_NEG_MASKED
    }
  }

  if (!is_lossless_pos && width_pos >= 4) {
    const int32x4_t v_delta_pos = vmulq_n_s32(v_delta, delta_pos_mult);
    const int32x4_t v_pos_mul_lo = vld1q_s32(k_hbd_pos_mul[width_pos]);
    const int32x4_t v_pos_mul_hi = vld1q_s32(k_hbd_pos_mul[width_pos] + 4);
    if (width_pos == 8) {
#define HBD_LPF_VERTICAL_POS_FULL(r, lane)                                   \
  do {                                                                       \
    uint16_t *base = s + (r)*pitch;                                          \
    const uint16x8_t px = vld1q_u16(base);                                   \
    const int32x4_t adj_lo = hbd_lpf_round_shift11(                          \
        vmulq_laneq_s32(v_pos_mul_lo, v_delta_pos, lane));                   \
    const int32x4_t adj_hi = hbd_lpf_round_shift11(                          \
        vmulq_laneq_s32(v_pos_mul_hi, v_delta_pos, lane));                   \
    vst1q_u16(base, hbd_lpf_wide_apply_u16x8(                                \
              px, adj_lo, adj_hi, 0, v_max, maxval, wide_safe16));           \
  } while (0)
      HBD_LPF_VERTICAL_POS_FULL(0, 0);
      HBD_LPF_VERTICAL_POS_FULL(1, 1);
      HBD_LPF_VERTICAL_POS_FULL(2, 2);
      HBD_LPF_VERTICAL_POS_FULL(3, 3);
#undef HBD_LPF_VERTICAL_POS_FULL
    } else {
      const uint16x8_t v_pos_mask = vld1q_u16(k_hbd_pos_mask[width_pos]);
#define HBD_LPF_VERTICAL_POS_MASKED(r, lane)                                 \
  do {                                                                       \
    uint16_t *base = s + (r)*pitch;                                          \
    const uint16x8_t px = vld1q_u16(base);                                   \
    const int32x4_t adj_lo = hbd_lpf_round_shift11(                          \
        vmulq_laneq_s32(v_pos_mul_lo, v_delta_pos, lane));                   \
    const int32x4_t adj_hi = hbd_lpf_round_shift11(                          \
        vmulq_laneq_s32(v_pos_mul_hi, v_delta_pos, lane));                   \
    const uint16x8_t res = hbd_lpf_wide_apply_u16x8(                         \
        px, adj_lo, adj_hi, 0, v_max, maxval, wide_safe16);                  \
    vst1q_u16(base, vbslq_u16(v_pos_mask, res, px));                         \
  } while (0)
      HBD_LPF_VERTICAL_POS_MASKED(0, 0);
      HBD_LPF_VERTICAL_POS_MASKED(1, 1);
      HBD_LPF_VERTICAL_POS_MASKED(2, 2);
      HBD_LPF_VERTICAL_POS_MASKED(3, 3);
#undef HBD_LPF_VERTICAL_POS_MASKED
    }
  }
}
