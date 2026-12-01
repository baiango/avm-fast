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

  const int64x2_t shift_v = vdupq_n_s64(-shift);
  const int64x2_t dq_shift_v = vdupq_n_s64(-QUANT_TABLE_BITS);
  const int64x2_t dq_round = vdupq_n_s64(1 << (QUANT_TABLE_BITS - 1));
  const int64x2_t abs_shift_v = vdupq_n_s64(abs_shift);
  const int32x4_t one = vdupq_n_s32(1);
  int32x4_t eob_acc = vdupq_n_s32(0);

  intptr_t i = 0;
  // DC uses the scalar params at index 0, all AC coefficients use index 1.
  for (; i + 4 <= n_coeffs; i += 4) {
    int32x4_t round =
        i == 0 ? vld1q_s32(round_ptr) : vdupq_n_s32(round_ptr[1]);
    if (log_scale > 0) {
      round = vshlq_s32(
          vaddq_s32(round, vdupq_n_s32(1 << (log_scale - 1))),
          vdupq_n_s32(-log_scale));
    }
    const int32x4_t quant =
        i == 0 ? vld1q_s32(quant_ptr) : vdupq_n_s32(quant_ptr[1]);
    const int32x4_t dequant =
        i == 0 ? vld1q_s32(dequant_ptr) : vdupq_n_s32(dequant_ptr[1]);

    const int32x4_t coeff = vld1q_s32(coeff_ptr + i);
    const int32x4_t sign = vshrq_n_s32(coeff, 31);
    const int32x4_t abs_coeff = vabsq_s32(coeff);

    // Deadzone test. Use 64-bit arithmetic to match the C reference exactly.
    int64x2_t abs_s_lo = vshlq_s64(vmovl_s32(vget_low_s32(abs_coeff)),
                                   abs_shift_v);
    int64x2_t abs_s_hi = vshlq_s64(vmovl_s32(vget_high_s32(abs_coeff)),
                                   abs_shift_v);
    int64x2_t dq_lo = vmovl_s32(vget_low_s32(dequant));
    int64x2_t dq_hi = vmovl_s32(vget_high_s32(dequant));
    if (use_tcq) {
      abs_s_lo = vaddq_s64(vshlq_n_s64(abs_s_lo, 3), abs_s_lo);
      abs_s_hi = vaddq_s64(vshlq_n_s64(abs_s_hi, 3), abs_s_hi);
      dq_lo = vaddq_s64(vshlq_n_s64(dq_lo, 3), vshlq_n_s64(dq_lo, 1));
      dq_hi = vaddq_s64(vshlq_n_s64(dq_hi, 3), vshlq_n_s64(dq_hi, 1));
    }
    const uint32x4_t keep =
        vcombine_u32(vmovn_u64(vcgeq_s64(abs_s_lo, dq_lo)),
                     vmovn_u64(vcgeq_s64(abs_s_hi, dq_hi)));

    // Quantization: (abs_coeff + round) * quant >> shift, in 64-bit.
    // Compute as two 32x32->64 products to avoid needing a 64x64 multiply.
    const int32x2_t abs_coeff_lo = vget_low_s32(abs_coeff);
    const int32x2_t abs_coeff_hi = vget_high_s32(abs_coeff);
    const int32x2_t round_lo = vget_low_s32(round);
    const int32x2_t round_hi = vget_high_s32(round);
    const int32x2_t quant_lo = vget_low_s32(quant);
    const int32x2_t quant_hi = vget_high_s32(quant);
    const int64x2_t q_lo = vshlq_s64(
        vaddq_s64(vmull_s32(abs_coeff_lo, quant_lo),
                  vmull_s32(round_lo, quant_lo)),
        shift_v);
    const int64x2_t q_hi = vshlq_s64(
        vaddq_s64(vmull_s32(abs_coeff_hi, quant_hi),
                  vmull_s32(round_hi, quant_hi)),
        shift_v);
    int32x4_t abs_q =
        vcombine_s32(vmovn_s64(q_lo), vmovn_s64(q_hi));
    abs_q = vreinterpretq_s32_u32(vandq_u32(vreinterpretq_u32_s32(abs_q),
                                            keep));

    // Dequantization: ((abs_q * dequant + round) >> 3) >> log_scale.
    const int64x2_t dp_lo = vmull_s32(vget_low_s32(abs_q), vget_low_s32(dequant));
    const int64x2_t dp_hi =
        vmull_s32(vget_high_s32(abs_q), vget_high_s32(dequant));
    const int64x2_t dq2_lo =
        vshlq_s64(vaddq_s64(dp_lo, dq_round), dq_shift_v);
    const int64x2_t dq2_hi =
        vshlq_s64(vaddq_s64(dp_hi, dq_round), dq_shift_v);
    int32x4_t dq = vcombine_s32(vmovn_s64(dq2_lo), vmovn_s64(dq2_hi));
    if (dq_shift > 0) dq = vshlq_s32(dq, vdupq_n_s32(-dq_shift));

    // Apply the original coefficient sign to both outputs.
    const int32x4_t q_out = vsubq_s32(veorq_s32(abs_q, sign), sign);
    const int32x4_t dq_out = vsubq_s32(veorq_s32(dq, sign), sign);
    vst1q_s32(qcoeff_ptr + i, q_out);
    vst1q_s32(dqcoeff_ptr + i, dq_out);

    // Accumulate eob using iscan; only non-zero quantized values count.
    const int16x4_t iscan16 = vld1_s16(iscan + i);
    const int32x4_t iscan32 = vmovl_s16(iscan16);
    const uint32x4_t nz = vcgtq_s32(abs_q, vdupq_n_s32(0));
    const int32x4_t nz_eob =
        vandq_s32(vaddq_s32(iscan32, one), vreinterpretq_s32_u32(nz));
    eob_acc = vmaxq_s32(eob_acc, nz_eob);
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
