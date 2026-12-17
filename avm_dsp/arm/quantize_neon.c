/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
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
#include <limits.h>

#include "config/avm_dsp_rtcd.h"

#include "avm_dsp/avm_dsp_common.h"
#include "avm_dsp/quantize.h"
#include "avm_ports/mem.h"

static INLINE void quantize_b_fallback_c(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int32_t *zbin_ptr,
    const int32_t *round_ptr, const int32_t *quant_ptr,
    const int32_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int32_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *scan, const int16_t *iscan, const int log_scale) {
  avm_highbd_quantize_b_helper_c(coeff_ptr, n_coeffs, zbin_ptr, round_ptr,
                                 quant_ptr, quant_shift_ptr, qcoeff_ptr,
                                 dqcoeff_ptr, dequant_ptr, eob_ptr, scan,
                                 iscan, NULL, NULL, log_scale);
}

// Raster-order quantizer for the qmatrix-free B quantizer.
//
// The C oracle walks coefficients in scan order and builds a sparse index list
// before quantizing. For the standard dense scan orders (bijections covering
// every raster position) the same result is obtained by quantizing in raster
// order with the DC parameters at index 0 and the AC parameters everywhere
// else, and deriving the EOB from iscan. Unsupported (non-dense or mismatched)
// scans and parameter ranges that do not fit the widened 32->64-bit products
// fall back to the C helper.
void avm_highbd_quantize_b_neon(
    int use_tcq_deadzone_boost, const tran_low_t *coeff_ptr, intptr_t n_coeffs,
    const int32_t *zbin_ptr, const int32_t *round_ptr, const int32_t *quant_ptr,
    const int32_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int32_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *scan, const int16_t *iscan, const int log_scale) {
  (void)use_tcq_deadzone_boost;

  if (n_coeffs <= 0) {
    *eob_ptr = 0;
    return;
  }
  if (n_coeffs > 1024 || log_scale < 0 || log_scale > 16 || scan == NULL ||
      iscan == NULL) {
    quantize_b_fallback_c(coeff_ptr, n_coeffs, zbin_ptr, round_ptr, quant_ptr,
                          quant_shift_ptr, qcoeff_ptr, dqcoeff_ptr,
                          dequant_ptr, eob_ptr, scan, iscan, log_scale);
    return;
  }
  // A bijective scan/iscan pair is required for the raster fast path. Checking
  // iscan[scan[i]] == i for every in-range i also proves injectivity.
  {
    int bad = 0;
    intptr_t i = 0;
    if ((n_coeffs & (n_coeffs - 1)) == 0) {
      // All standard transform sizes (n_coeffs <= 1024) are powers of two;
      // the mask makes out-of-range indices safe to load while still failing
      // the range check below.
      const int mask = (int)n_coeffs - 1;
      for (; i + 4 <= n_coeffs; i += 4) {
        const int rc0 = scan[i + 0];
        const int rc1 = scan[i + 1];
        const int rc2 = scan[i + 2];
        const int rc3 = scan[i + 3];
        bad |= (rc0 | rc1 | rc2 | rc3) & ~mask;
        bad |= (int)iscan[rc0 & mask] != (int16_t)(i + 0);
        bad |= (int)iscan[rc1 & mask] != (int16_t)(i + 1);
        bad |= (int)iscan[rc2 & mask] != (int16_t)(i + 2);
        bad |= (int)iscan[rc3 & mask] != (int16_t)(i + 3);
      }
    }
    const unsigned un = (unsigned)n_coeffs;
    for (; i < n_coeffs; i++) {
      const unsigned urc = (unsigned)(int)scan[i];
      const unsigned in_range = urc < un;
      bad |= !in_range;
      const unsigned src = in_range ? urc : 0u;
      bad |= (unsigned)(int)iscan[src] != (unsigned)i;
    }
    if (bad) {
      quantize_b_fallback_c(coeff_ptr, n_coeffs, zbin_ptr, round_ptr,
                            quant_ptr, quant_shift_ptr, qcoeff_ptr,
                            dqcoeff_ptr, dequant_ptr, eob_ptr, scan, iscan,
                            log_scale);
      return;
    }
  }

  const int zbins[2] = { ROUND_POWER_OF_TWO(zbin_ptr[0], log_scale),
                         ROUND_POWER_OF_TWO(zbin_ptr[1], log_scale) };
  const int nzbins[2] = { zbins[0] * -1, zbins[1] * -1 };

  const int32_t q1 = quant_ptr[1];
  const int32_t rnd1 = ROUND_POWER_OF_TWO(round_ptr[1], log_scale);
  const int32_t qs1 = quant_shift_ptr[1];
  const int dequant = (dequant_ptr[1] * (1 << AVM_QM_BITS) +
                       (1 << (AVM_QM_BITS - 1))) >>
                      AVM_QM_BITS;
  const int64_t aq = q1 < 0 ? -(int64_t)q1 : (int64_t)q1;
  const int64_t arnd = rnd1 < 0 ? -(int64_t)rnd1 : (int64_t)rnd1;
  const int64_t factor = 32 + (aq >> 11) + 2;
  const int shift = 16 - log_scale + AVM_QM_BITS;

  int32x4_t eob_acc = vdupq_n_s32(0);
  int32x4_t max_abs_acc = vdupq_n_s32(0);
  int32x4_t min_abs_acc = vdupq_n_s32(INT32_MAX);

  // DC coefficient uses the index-0 parameters. Keep it scalar and exact.
  int eob = -1;
  {
    const int coeff = coeff_ptr[0];
    const int coeff_sign = AVMSIGN(coeff);
    const int abs_coeff = (coeff ^ coeff_sign) - coeff_sign;
    const int zbin_scaled = (int)((uint32_t)zbins[0] * 32u);
    const int nzbin_scaled = (int)((uint32_t)nzbins[0] * 32u);
    const int coeff_scaled = (int)((uint32_t)coeff * 32u);
    if (coeff_scaled >= zbin_scaled || coeff_scaled <= nzbin_scaled) {
      const int64_t tmp1 = (int64_t)abs_coeff +
                           ROUND_POWER_OF_TWO(round_ptr[0], log_scale);
      const int64_t tmpw = tmp1 * (1 << AVM_QM_BITS);
      const int64_t tmp2 = ((tmpw * quant_ptr[0]) >> 16) + tmpw;
      const int abs_qcoeff = (int)((tmp2 * quant_shift_ptr[0]) >> shift);
      qcoeff_ptr[0] = (tran_low_t)((abs_qcoeff ^ coeff_sign) - coeff_sign);
      const int dequant0 = (dequant_ptr[0] * (1 << AVM_QM_BITS) +
                            (1 << (AVM_QM_BITS - 1))) >>
                           AVM_QM_BITS;
      const tran_low_t abs_dqcoeff =
          (tran_low_t)ROUND_POWER_OF_TWO_64(
              (tran_high_t)abs_qcoeff * dequant0, QUANT_TABLE_BITS) >>
          log_scale;
      dqcoeff_ptr[0] = (tran_low_t)((abs_dqcoeff ^ coeff_sign) - coeff_sign);
      if (abs_qcoeff) eob = iscan[0];
    } else {
      qcoeff_ptr[0] = 0;
      dqcoeff_ptr[0] = 0;
    }
  }

  const int32x4_t v_zero32 = vdupq_n_s32(0);
  const int32x4_t v_zbin_scaled =
      vdupq_n_s32((int32_t)((uint32_t)zbins[1] * 32u));
  const int32x4_t v_nzbin_scaled =
      vdupq_n_s32((int32_t)((uint32_t)nzbins[1] * 32u));
  const int32x4_t v_round = vdupq_n_s32(rnd1);
  const int32x4_t v_quant = vdupq_n_s32(q1);
  const int32x4_t v_qshift = vdupq_n_s32(qs1);
  const int32x4_t v_dequant = vdupq_n_s32(dequant);
  const int32x4_t v_one = vdupq_n_s32(1);

#define QUANTIZE_B_CHUNK4(IDX)                                               \
  do {                                                                       \
    const intptr_t idx_ = (IDX);                                             \
    const int32x4_t v_coeff = vld1q_s32(coeff_ptr + idx_);                   \
    const int32x4_t v_sign = vshrq_n_s32(v_coeff, 31);                       \
    const int32x4_t v_abs = vsubq_s32(veorq_s32(v_coeff, v_sign), v_sign);   \
    max_abs_acc = vmaxq_s32(max_abs_acc, v_abs);                             \
    min_abs_acc = vminq_s32(min_abs_acc, v_abs);                             \
    const int32x4_t v_coeff_scaled = vreinterpretq_s32_u32(                  \
        vshlq_n_u32(vreinterpretq_u32_s32(v_coeff), AVM_QM_BITS));           \
    const uint32x4_t v_keep = vorrq_u32(                                     \
        vcgeq_s32(v_coeff_scaled, v_zbin_scaled),                            \
        vcleq_s32(v_coeff_scaled, v_nzbin_scaled));                          \
    const int32x4_t v_tmp1_32 = vaddq_s32(v_abs, v_round);                   \
    const int64x2_t v_tmp1_lo = vmovl_s32(vget_low_s32(v_tmp1_32));          \
    const int64x2_t v_tmp1_hi = vmovl_s32(vget_high_s32(v_tmp1_32));         \
    const int64x2_t v_p_lo =                                                 \
        vmull_s32(vget_low_s32(v_tmp1_32), vget_low_s32(v_quant));           \
    const int64x2_t v_p_hi =                                                 \
        vmull_s32(vget_high_s32(v_tmp1_32), vget_high_s32(v_quant));         \
    const int64x2_t v_term_lo = vshlq_s64(v_p_lo, vdupq_n_s64(-11));         \
    const int64x2_t v_term_hi = vshlq_s64(v_p_hi, vdupq_n_s64(-11));         \
    const int64x2_t v_tmp2_lo =                                              \
        vaddq_s64(v_term_lo, vshlq_n_s64(v_tmp1_lo, AVM_QM_BITS));           \
    const int64x2_t v_tmp2_hi =                                              \
        vaddq_s64(v_term_hi, vshlq_n_s64(v_tmp1_hi, AVM_QM_BITS));           \
    const int32x4_t v_tmp2_32 =                                              \
        vcombine_s32(vmovn_s64(v_tmp2_lo), vmovn_s64(v_tmp2_hi));            \
    const int64x2_t v_qp_lo =                                                \
        vmull_s32(vget_low_s32(v_tmp2_32), vget_low_s32(v_qshift));          \
    const int64x2_t v_qp_hi =                                                \
        vmull_s32(vget_high_s32(v_tmp2_32), vget_high_s32(v_qshift));        \
    const int64x2_t v_aq_lo = vshlq_s64(v_qp_lo, vdupq_n_s64(-shift));       \
    const int64x2_t v_aq_hi = vshlq_s64(v_qp_hi, vdupq_n_s64(-shift));       \
    int32x4_t v_abs_q =                                                      \
        vcombine_s32(vmovn_s64(v_aq_lo), vmovn_s64(v_aq_hi));                \
    v_abs_q = vreinterpretq_s32_u32(                                         \
        vandq_u32(vreinterpretq_u32_s32(v_abs_q), v_keep));                  \
    const int64x2_t v_dp_lo =                                                \
        vmull_s32(vget_low_s32(v_abs_q), vget_low_s32(v_dequant));           \
    const int64x2_t v_dp_hi =                                                \
        vmull_s32(vget_high_s32(v_abs_q), vget_high_s32(v_dequant));         \
    const int64x2_t v_dq_lo = vshlq_s64(                                     \
        vaddq_s64(v_dp_lo, vdupq_n_s64(1 << (QUANT_TABLE_BITS - 1))),        \
        vdupq_n_s64(-QUANT_TABLE_BITS));                                     \
    const int64x2_t v_dq_hi = vshlq_s64(                                     \
        vaddq_s64(v_dp_hi, vdupq_n_s64(1 << (QUANT_TABLE_BITS - 1))),        \
        vdupq_n_s64(-QUANT_TABLE_BITS));                                     \
    int32x4_t v_abs_dq =                                                     \
        vcombine_s32(vmovn_s64(v_dq_lo), vmovn_s64(v_dq_hi));                \
    if (log_scale > 0) {                                                     \
      v_abs_dq = vshlq_s32(v_abs_dq, vdupq_n_s32(-log_scale));               \
    }                                                                        \
    const int32x4_t v_q_out =                                                \
        vsubq_s32(veorq_s32(v_abs_q, v_sign), v_sign);                       \
    const int32x4_t v_dq_out =                                               \
        vsubq_s32(veorq_s32(v_abs_dq, v_sign), v_sign);                      \
    vst1q_s32(qcoeff_ptr + idx_, v_q_out);                                   \
    vst1q_s32(dqcoeff_ptr + idx_, v_dq_out);                                 \
    const int16x4_t v_iscan16 = vld1_s16(iscan + idx_);                      \
    const int32x4_t v_iscan = vmovl_s16(v_iscan16);                          \
    const uint32x4_t v_nz = vmvnq_u32(vceqq_s32(v_abs_q, v_zero32));         \
    const int32x4_t v_nz_eob = vreinterpretq_s32_u32(vbslq_u32(              \
        v_nz, vreinterpretq_u32_s32(vaddq_s32(v_iscan, v_one)),              \
        vreinterpretq_u32_s32(v_zero32)));                                   \
    eob_acc = vmaxq_s32(eob_acc, v_nz_eob);                                  \
  } while (0)

  intptr_t i = 1;
  for (; i + 4 <= n_coeffs; i += 4) {
    QUANTIZE_B_CHUNK4(i);
  }
  if (i < n_coeffs && n_coeffs >= 5) {
    // Handle the final partial chunk by re-quantizing an overlapping in-range
    // chunk; the recomputed entries are deterministic and EOB is a max.
    QUANTIZE_B_CHUNK4(n_coeffs - 4);
    i = n_coeffs;
  }
#undef QUANTIZE_B_CHUNK4

  // Validate that the gathered lane bounds fit the widened-product pipeline.
#if defined(__aarch64__)
  const int32_t max_abs_all = vmaxvq_s32(max_abs_acc);
  const int32_t min_abs_all = vminvq_s32(min_abs_acc);
#else
  int32_t max_abs_all = 0, min_abs_all = INT32_MAX;
  for (int k = 0; k < 4; k++) {
    max_abs_all = AVMMAX(max_abs_all, vgetq_lane_s32(max_abs_acc, k));
    min_abs_all = AVMMIN(min_abs_all, vgetq_lane_s32(min_abs_acc, k));
  }
#endif
  if (min_abs_all < 0 ||
      ((int64_t)max_abs_all + arnd) * factor > 0x7fffffffLL) {
    quantize_b_fallback_c(coeff_ptr, n_coeffs, zbin_ptr, round_ptr, quant_ptr,
                          quant_shift_ptr, qcoeff_ptr, dqcoeff_ptr,
                          dequant_ptr, eob_ptr, scan, iscan, log_scale);
    return;
  }

#if defined(__aarch64__)
  const int32_t eob_max = vmaxvq_s32(eob_acc);
#else
  int32_t eob_max = vgetq_lane_s32(eob_acc, 0);
  for (int k = 1; k < 4; k++)
    eob_max = AVMMAX(eob_max, vgetq_lane_s32(eob_acc, k));
#endif
  if (eob_max > 0) {
    const int32_t eob_vec = eob_max - 1;
    if (eob_vec > eob) eob = eob_vec;
  }

  // Tiny blocks (n_coeffs < 5) leave AC entries for the exact scalar tail.
  const int32_t zbin_scaled = (int32_t)((uint32_t)zbins[1] * 32u);
  const int32_t nzbin_scaled = (int32_t)((uint32_t)nzbins[1] * 32u);
  for (; i < n_coeffs; i++) {
    const int coeff = coeff_ptr[i];
    const int coeff_sign = AVMSIGN(coeff);
    const int abs_coeff = (coeff ^ coeff_sign) - coeff_sign;
    const int coeff_scaled = (int)((uint32_t)coeff * 32u);
    if (coeff_scaled >= zbin_scaled || coeff_scaled <= nzbin_scaled) {
      const int64_t tmp1 = (int64_t)abs_coeff + rnd1;
      const int64_t tmpw = tmp1 * (1 << AVM_QM_BITS);
      const int64_t tmp2 = ((tmpw * q1) >> 16) + tmpw;
      const int abs_qcoeff = (int)((tmp2 * qs1) >> shift);
      qcoeff_ptr[i] = (tran_low_t)((abs_qcoeff ^ coeff_sign) - coeff_sign);
      const tran_low_t abs_dqcoeff =
          (tran_low_t)ROUND_POWER_OF_TWO_64(
              (tran_high_t)abs_qcoeff * dequant, QUANT_TABLE_BITS) >>
          log_scale;
      dqcoeff_ptr[i] =
          (tran_low_t)((abs_dqcoeff ^ coeff_sign) - coeff_sign);
      if (abs_qcoeff) {
        if (iscan[i] > eob) eob = iscan[i];
      }
    } else {
      qcoeff_ptr[i] = 0;
      dqcoeff_ptr[i] = 0;
    }
  }

  *eob_ptr = (uint16_t)(eob + 1);
}
