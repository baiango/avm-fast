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

#include <assert.h>
#include <limits.h>
#include <arm_neon.h>

#include "config/av2_rtcd.h"

#include "avm_dsp/avm_dsp_common.h"
#include "avm_ports/mem.h"

// NEON implementation of the fast (fp) highbd quantizer. Only the qmatrix-free
// path is handled here (the facade sends qmatrix calls to the C helper).
// Coefficients are processed in raster order; eob is accumulated with iscan,
// which is equivalent to the scan-order loop in the C implementation.
void av2_highbd_quantize_fp_neon(
    const int use_tcq_deadzone_boost, const tran_low_t *coeff_ptr,
    intptr_t n_coeffs, const int32_t *zbin_ptr, const int32_t *round_ptr,
    const int32_t *quant_ptr, const int32_t *quant_shift_ptr,
    tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr, const int32_t *dequant_ptr,
    uint16_t *eob_ptr, const int16_t *scan, const int16_t *iscan,
    int log_scale) {
  (void)zbin_ptr;
  (void)quant_shift_ptr;
  (void)scan;

  const int shift = 16 - log_scale + QUANT_FP_BITS;
  const int abs_shift = 1 + log_scale + QUANT_TABLE_BITS;
  const int dq_shift = log_scale;
  const int use_tcq = use_tcq_deadzone_boost == 1;

  // Folding the rounding add into the multiplicand is exact only while the
  // log-scaled rounds are non-negative and abs(coeff) + round fits in int32.
  // External/odd parameter ranges fall back to the C helper.
  const int32_t round_half = log_scale > 0 ? (1 << (log_scale - 1)) : 0;
  if (log_scale < 0 || round_ptr[0] < 0 || round_ptr[1] < 0 ||
      (log_scale > 0 &&
       (round_ptr[0] > INT32_MAX - round_half ||
        round_ptr[1] > INT32_MAX - round_half))) {
    av2_highbd_quantize_fp_c(use_tcq_deadzone_boost, coeff_ptr, n_coeffs,
                             zbin_ptr, round_ptr, quant_ptr, quant_shift_ptr,
                             qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr, scan,
                             iscan, log_scale);
    return;
  }

  const int64x2_t shift_v = vdupq_n_s64(-shift);
  int32x4_t min_sum_acc = vdupq_n_s32(INT32_MAX);
  const int64x2_t dq_shift_v = vdupq_n_s64(-QUANT_TABLE_BITS);
  const int64x2_t dq_round = vdupq_n_s64(1 << (QUANT_TABLE_BITS - 1));
  const int64x2_t abs_shift_v = vdupq_n_s64(abs_shift);

  const int32x4_t one = vdupq_n_s32(1);
  int32x4_t eob_acc = vdupq_n_s32(0);

  // Peel the mixed DC/AC group, then run a homogeneous AC loop with
  // broadcast parameter vectors.
  const int32_t log_round0 = ROUND_POWER_OF_TWO(round_ptr[0], log_scale);
  const int32_t log_round1 = ROUND_POWER_OF_TWO(round_ptr[1], log_scale);
  const int32x4_t ac_round = vdupq_n_s32(log_round1);
  const int32x4_t ac_quant = vdupq_n_s32(quant_ptr[1]);
  const int32x4_t ac_dequant = vdupq_n_s32(dequant_ptr[1]);

#define QUANTIZE_FP_CHUNK4(IDX, V_ROUND, V_QUANT, V_DEQUANT)               \
  do {                                                                     \
    const intptr_t idx_ = (IDX);                                           \
    const int32x4_t round_ = (V_ROUND);                                    \
    const int32x4_t quant_ = (V_QUANT);                                    \
    const int32x4_t dequant_ = (V_DEQUANT);                                \
    const int32x4_t coeff_ = vld1q_s32(coeff_ptr + idx_);                  \
    const int32x4_t sign_ = vshrq_n_s32(coeff_, 31);                       \
    const int32x4_t abs_coeff_ = vabsq_s32(coeff_);                        \
    int64x2_t abs_s_lo_ =                                                  \
        vshlq_s64(vmovl_s32(vget_low_s32(abs_coeff_)), abs_shift_v);       \
    int64x2_t abs_s_hi_ =                                                  \
        vshlq_s64(vmovl_s32(vget_high_s32(abs_coeff_)), abs_shift_v);      \
    int64x2_t dq_lo_ = vmovl_s32(vget_low_s32(dequant_));                  \
    int64x2_t dq_hi_ = vmovl_s32(vget_high_s32(dequant_));                 \
    if (use_tcq) {                                                         \
      abs_s_lo_ = vaddq_s64(vshlq_n_s64(abs_s_lo_, 3), abs_s_lo_);         \
      abs_s_hi_ = vaddq_s64(vshlq_n_s64(abs_s_hi_, 3), abs_s_hi_);         \
      dq_lo_ = vaddq_s64(vshlq_n_s64(dq_lo_, 3), vshlq_n_s64(dq_lo_, 1));  \
      dq_hi_ = vaddq_s64(vshlq_n_s64(dq_hi_, 3), vshlq_n_s64(dq_hi_, 1));  \
    }                                                                      \
    const uint32x4_t keep_ =                                               \
        vcombine_u32(vmovn_u64(vcgeq_s64(abs_s_lo_, dq_lo_)),              \
                     vmovn_u64(vcgeq_s64(abs_s_hi_, dq_hi_)));             \
    const int32x4_t sum_ = vaddq_s32(abs_coeff_, round_);                 \
    min_sum_acc = vminq_s32(min_sum_acc, sum_);                            \
    const int64x2_t q_lo_ = vshlq_s64(                                     \
        vmull_s32(vget_low_s32(sum_), vget_low_s32(quant_)), shift_v);     \
    const int64x2_t q_hi_ = vshlq_s64(                                     \
        vmull_s32(vget_high_s32(sum_), vget_high_s32(quant_)), shift_v);   \
    int32x4_t abs_q_ = vcombine_s32(vmovn_s64(q_lo_), vmovn_s64(q_hi_));   \
    abs_q_ = vreinterpretq_s32_u32(                                        \
        vandq_u32(vreinterpretq_u32_s32(abs_q_), keep_));                  \
    const int64x2_t dp_lo_ =                                               \
        vmull_s32(vget_low_s32(abs_q_), vget_low_s32(dequant_));           \
    const int64x2_t dp_hi_ =                                               \
        vmull_s32(vget_high_s32(abs_q_), vget_high_s32(dequant_));         \
    const int64x2_t dq2_lo_ =                                              \
        vshlq_s64(vaddq_s64(dp_lo_, dq_round), dq_shift_v);                \
    const int64x2_t dq2_hi_ =                                              \
        vshlq_s64(vaddq_s64(dp_hi_, dq_round), dq_shift_v);                \
    int32x4_t dq_ = vcombine_s32(vmovn_s64(dq2_lo_), vmovn_s64(dq2_hi_));  \
    if (dq_shift > 0) dq_ = vshlq_s32(dq_, vdupq_n_s32(-dq_shift));        \
    const int32x4_t q_out_ = vsubq_s32(veorq_s32(abs_q_, sign_), sign_);   \
    const int32x4_t dq_out_ = vsubq_s32(veorq_s32(dq_, sign_), sign_);     \
    vst1q_s32(qcoeff_ptr + idx_, q_out_);                                  \
    vst1q_s32(dqcoeff_ptr + idx_, dq_out_);                                \
    const int16x4_t iscan16_ = vld1_s16(iscan + idx_);                     \
    const int32x4_t iscan32_ = vmovl_s16(iscan16_);                        \
    const uint32x4_t abs_q_u_ = vreinterpretq_u32_s32(abs_q_);              \
    const uint32x4_t nz_ = vtstq_u32(abs_q_u_, abs_q_u_);                  \
    const int32x4_t nz_eob_ = vandq_s32(                                        \
        vaddq_s32(iscan32_, one), vreinterpretq_s32_u32(nz_));             \
    eob_acc = vmaxq_s32(eob_acc, nz_eob_);                                 \
  } while (0)

  intptr_t i = 0;
  if (n_coeffs >= 4) {
    const int32x4_t round =
        vsetq_lane_s32(log_round0, ac_round, 0);
    const int32x4_t quant =
        vsetq_lane_s32(quant_ptr[0], ac_quant, 0);
    const int32x4_t dequant =
        vsetq_lane_s32(dequant_ptr[0], ac_dequant, 0);
    QUANTIZE_FP_CHUNK4(0, round, quant, dequant);
    i = 4;
    for (; i + 4 <= n_coeffs; i += 4) {
      QUANTIZE_FP_CHUNK4(i, ac_round, ac_quant, ac_dequant);
    }
  }
#undef QUANTIZE_FP_CHUNK4

  if (vminvq_s32(min_sum_acc) < 0) {
    av2_highbd_quantize_fp_c(use_tcq_deadzone_boost, coeff_ptr, n_coeffs,
                             zbin_ptr, round_ptr, quant_ptr, quant_shift_ptr,
                             qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr, scan,
                             iscan, log_scale);
    return;
  }

  // Scalar tail.
  uint16_t eob = (uint16_t)vmaxvq_s32(eob_acc);
  for (; i < n_coeffs; ++i) {
    const int rc01 = (i != 0);
    const int coeff = coeff_ptr[i];
    const int coeff_sign = coeff < 0 ? -1 : 0;
    const int abs_coeff = (coeff ^ coeff_sign) - coeff_sign;
    const int log_scaled_round = ROUND_POWER_OF_TWO(round_ptr[rc01], log_scale);
    const int dequant = dequant_ptr[rc01];
    const int abs_scale = use_tcq ? 9 : 1;
    const int deq_scale = use_tcq ? 10 : 1;
    if (abs_scale * ((tran_high_t)abs_coeff << abs_shift) >=
        deq_scale * (tran_high_t)dequant) {
      const int64_t tmp = (int64_t)abs_coeff + log_scaled_round;
      const int abs_q = (int)((tmp * quant_ptr[rc01]) >> shift);
      const int qs = (abs_q ^ coeff_sign) - coeff_sign;
      qcoeff_ptr[i] = qs;
      const int abs_dq =
          (int)(ROUND_POWER_OF_TWO_64((tran_high_t)abs_q * dequant,
                                      QUANT_TABLE_BITS)) >>
          log_scale;
      dqcoeff_ptr[i] = (abs_dq ^ coeff_sign) - coeff_sign;
      if (abs_q) {
        const uint16_t cand = (uint16_t)(iscan[i] + 1);
        if (cand > eob) eob = cand;
      }
    } else {
      qcoeff_ptr[i] = 0;
      dqcoeff_ptr[i] = 0;
    }
  }
  *eob_ptr = eob;
}
