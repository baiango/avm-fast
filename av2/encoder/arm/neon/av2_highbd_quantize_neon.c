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

#define QUANTIZE_FP_CHUNK4(IDX, V_ROUND, V_MULT, V_DEQUANT, V_DEQ_APPROX,   \
                           LOG_SCALE, CHECK_SUM)                           \
  do {                                                                     \
    const intptr_t idx_ = (IDX);                                           \
    const int32x4_t round_ = (V_ROUND);                                    \
    const int32x4_t mult_ = (V_MULT);                                      \
    const int32x4_t dequant_ = (V_DEQUANT);                                \
    const int32x4_t coeff_ = vld1q_s32(coeff_ptr + idx_);                  \
    const int32x4_t sign_ = vshrq_n_s32(coeff_, 31);                       \
    const int32x4_t abs_coeff_ = vabsq_s32(coeff_);                        \
    int64x2_t abs_s_lo_ = vshlq_n_s64(                                     \
        vmovl_s32(vget_low_s32(abs_coeff_)),                               \
        1 + (LOG_SCALE) + QUANT_TABLE_BITS);                               \
    int64x2_t abs_s_hi_ = vshlq_n_s64(                                     \
        vmovl_s32(vget_high_s32(abs_coeff_)),                              \
        1 + (LOG_SCALE) + QUANT_TABLE_BITS);                               \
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
    if (vmaxvq_u32(keep_) == 0) {                                          \
      vst1q_s32(qcoeff_ptr + idx_, zero_);                                 \
      vst1q_s32(dqcoeff_ptr + idx_, zero_);                                \
    } else {                                                               \
      const int32x4_t sum_ = vaddq_s32(abs_coeff_, round_);                \
      if (CHECK_SUM) min_sum_acc = vminq_s32(min_sum_acc, sum_);           \
      int32x4_t abs_q_ = vqdmulhq_s32(sum_, mult_);                        \
      abs_q_ = vreinterpretq_s32_u32(                                      \
          vandq_u32(vreinterpretq_u32_s32(abs_q_), keep_));                \
      int32x4_t dq_;                                                       \
      if (approx_ok && vmaxvq_s32(abs_q_) <= aq_limit) {                   \
        dq_ = vqrdmulhq_s32(vshlq_s32(abs_q_, a_shift_v_), (V_DEQ_APPROX));\
      } else {                                                             \
        const int32x2_t dq_narrow_lo_ = vrshrn_n_s64(                      \
            vmull_s32(vget_low_s32(abs_q_), vget_low_s32(dequant_)),       \
            QUANT_TABLE_BITS);                                             \
        dq_ = vrshrn_high_n_s64(                                           \
            dq_narrow_lo_,                                                 \
            vmull_s32(vget_high_s32(abs_q_), vget_high_s32(dequant_)),     \
            QUANT_TABLE_BITS);                                             \
        if ((LOG_SCALE) > 0)                                               \
          dq_ = vshlq_s32(dq_, vdupq_n_s32(-(LOG_SCALE)));                 \
      }                                                                    \
      const int32x4_t q_out_ = vsubq_s32(veorq_s32(abs_q_, sign_), sign_); \
      const int32x4_t dq_out_ = vsubq_s32(veorq_s32(dq_, sign_), sign_);   \
      vst1q_s32(qcoeff_ptr + idx_, q_out_);                                \
      vst1q_s32(dqcoeff_ptr + idx_, dq_out_);                              \
      const int16x4_t iscan16_ = vld1_s16(iscan + idx_);                   \
      const int32x4_t iscan32_ = vmovl_s16(iscan16_);                      \
      const uint32x4_t abs_q_u_ = vreinterpretq_u32_s32(abs_q_);           \
      const uint32x4_t nz_ = vtstq_u32(abs_q_u_, abs_q_u_);                \
      const int32x4_t nz_eob_ = vandq_s32(                                 \
          vaddq_s32(iscan32_, one_), vreinterpretq_s32_u32(nz_));          \
      eob_acc = vmaxq_s32(eob_acc, nz_eob_);                               \
    }                                                                      \
  } while (0)

static void quantize_fp_neon_impl(
    const int use_tcq_deadzone_boost, const tran_low_t *coeff_ptr,
    intptr_t n_coeffs, const int32_t *zbin_ptr, const int32_t *round_ptr,
    const int32_t *quant_ptr, const int32_t *quant_shift_ptr,
    tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr, const int32_t *dequant_ptr,
    uint16_t *eob_ptr, const int16_t *scan, const int16_t *iscan,
    int log_scale, int max_abs_coeff, int approx_dq) {
  (void)zbin_ptr;
  (void)quant_shift_ptr;
  (void)scan;

#define QUANTIZE_FP_SCALE(LOG_SCALE, CHECK_SUM)                             \
  do {                                                                      \
    const int shift = 16 - (LOG_SCALE) + QUANT_FP_BITS;                     \
    const int abs_shift = 1 + (LOG_SCALE) + QUANT_TABLE_BITS;               \
    const int use_tcq = use_tcq_deadzone_boost == 1;                        \
    /* Folding the rounding add into the multiplicand is exact only while   \
       the log-scaled rounds are non-negative and abs(coeff) + round fits   \
       in int32. External/odd parameter ranges fall back to C. */           \
    const int32_t round_half =                                             \
        (LOG_SCALE) > 0 ? (1 << ((LOG_SCALE) - 1)) : 0;                     \
    const int mult_shift = 31 - shift;                                      \
    if ((LOG_SCALE) < 0 || round_ptr[0] < 0 || round_ptr[1] < 0 ||          \
        quant_ptr[0] < 0 || quant_ptr[1] < 0 ||                             \
        (((int64_t)quant_ptr[0] << mult_shift) > INT32_MAX) ||              \
        (((int64_t)quant_ptr[1] << mult_shift) > INT32_MAX) ||              \
        ((LOG_SCALE) > 0 &&                                                \
         (round_ptr[0] > INT32_MAX - round_half ||                          \
          round_ptr[1] > INT32_MAX - round_half))) {                        \
      av2_highbd_quantize_fp_c(use_tcq_deadzone_boost, coeff_ptr, n_coeffs, \
                               zbin_ptr, round_ptr, quant_ptr,              \
                               quant_shift_ptr, qcoeff_ptr, dqcoeff_ptr,    \
                               dequant_ptr, eob_ptr, scan, iscan,           \
                               (LOG_SCALE));                                \
      break;                                                                \
    }                                                                       \
    int32x4_t min_sum_acc = vdupq_n_s32(INT32_MAX);                         \
    const int32x4_t one_ = vdupq_n_s32(1);                                  \
    const int32x4_t zero_ = vdupq_n_s32(0);                                 \
    int32x4_t eob_acc = vdupq_n_s32(0);                                     \
    /* Peel the mixed DC/AC group, then run a homogeneous AC loop with      \
       broadcast parameter vectors. */                                      \
    const int32_t log_round0 =                                              \
        ROUND_POWER_OF_TWO(round_ptr[0], (LOG_SCALE));                      \
    const int32_t log_round1 =                                              \
        ROUND_POWER_OF_TWO(round_ptr[1], (LOG_SCALE));                      \
    const int32x4_t ac_round = vdupq_n_s32(log_round1);                     \
    const int32x4_t ac_mult = vdupq_n_s32(                                  \
        (int32_t)((int64_t)quant_ptr[1] << mult_shift));                    \
    const int32x4_t ac_dequant = vdupq_n_s32(dequant_ptr[1]);               \
    int approx_ok = 0;                                                      \
    int deq_shift = 0;                                                      \
    int aq_shift = 0;                                                       \
    int32_t aq_limit = 0;                                                   \
    int32x4_t a_shift_v_ = vdupq_n_s32(0);                                  \
    int32x4_t ac_deq_approx = vdupq_n_s32(0);                               \
    if (approx_dq && dequant_ptr[0] >= 0 && dequant_ptr[1] >= 0 &&         \
        n_coeffs >= 256) {                                                  \
      const int32_t dmax = dequant_ptr[0] > dequant_ptr[1]                   \
                               ? dequant_ptr[0]                              \
                               : dequant_ptr[1];                             \
      if (dmax > 0) {                                                       \
        const int bits = 32 - __builtin_clz((uint32_t)dmax);                \
        deq_shift = 31 - bits;                                              \
        const int ksum = 31 - (QUANT_TABLE_BITS + (LOG_SCALE));             \
        if (ksum >= deq_shift) {                                            \
          aq_shift = ksum - deq_shift;                                      \
          if (aq_shift < 31) {                                              \
            approx_ok = 1;                                                  \
            aq_limit = INT32_MAX >> aq_shift;                               \
            a_shift_v_ = vdupq_n_s32(aq_shift);                             \
            ac_deq_approx = vdupq_n_s32((int32_t)(                          \
                (uint32_t)dequant_ptr[1] << deq_shift));                    \
          }                                                                 \
        }                                                                   \
      }                                                                     \
    }                                                                       \
    intptr_t i = 0;                                                         \
    if (n_coeffs >= 4) {                                                    \
      const int32x4_t round = vsetq_lane_s32(log_round0, ac_round, 0);      \
      const int32x4_t mult = vsetq_lane_s32(                                  \
          (int32_t)((int64_t)quant_ptr[0] << mult_shift), ac_mult, 0);      \
      const int32x4_t dequant =                                             \
          vsetq_lane_s32(dequant_ptr[0], ac_dequant, 0);                    \
      const int32x4_t deq_approx = vsetq_lane_s32(                          \
          approx_ok ? (int32_t)((uint32_t)dequant_ptr[0] << deq_shift) : 0, \
          ac_deq_approx, 0);                                                \
      QUANTIZE_FP_CHUNK4(0, round, mult, dequant, deq_approx, LOG_SCALE,    \
                         CHECK_SUM);                                        \
      i = 4;                                                                \
      for (; i + 4 <= n_coeffs; i += 4) {                                   \
        QUANTIZE_FP_CHUNK4(i, ac_round, ac_mult, ac_dequant, ac_deq_approx, \
                           LOG_SCALE, CHECK_SUM);                           \
      }                                                                     \
    }                                                                       \
    if (CHECK_SUM && vminvq_s32(min_sum_acc) < 0) {                         \
      av2_highbd_quantize_fp_c(use_tcq_deadzone_boost, coeff_ptr, n_coeffs, \
                               zbin_ptr, round_ptr, quant_ptr,              \
                               quant_shift_ptr, qcoeff_ptr, dqcoeff_ptr,    \
                               dequant_ptr, eob_ptr, scan, iscan,           \
                               (LOG_SCALE));                                \
      break;                                                                \
    }                                                                       \
    uint16_t eob = (uint16_t)vmaxvq_s32(eob_acc);                           \
    for (; i < n_coeffs; ++i) {                                             \
      const int rc01 = (i != 0);                                            \
      const int coeff = coeff_ptr[i];                                       \
      const int coeff_sign = coeff < 0 ? -1 : 0;                            \
      const int abs_coeff = (coeff ^ coeff_sign) - coeff_sign;              \
      const int log_scaled_round =                                          \
          ROUND_POWER_OF_TWO(round_ptr[rc01], (LOG_SCALE));                 \
      const int dequant = dequant_ptr[rc01];                                \
      const int abs_scale = use_tcq ? 9 : 1;                                \
      const int deq_scale = use_tcq ? 10 : 1;                               \
      if (abs_scale * ((tran_high_t)abs_coeff << abs_shift) >=              \
          deq_scale * (tran_high_t)dequant) {                               \
        const int64_t tmp = (int64_t)abs_coeff + log_scaled_round;          \
        const int abs_q = (int)((tmp * quant_ptr[rc01]) >> shift);          \
        const int qs = (abs_q ^ coeff_sign) - coeff_sign;                   \
        qcoeff_ptr[i] = qs;                                                 \
        const int abs_dq =                                                  \
            (int)(ROUND_POWER_OF_TWO_64((tran_high_t)abs_q * dequant,       \
                                        QUANT_TABLE_BITS))                  \
            >> (LOG_SCALE);                                                 \
        dqcoeff_ptr[i] = (abs_dq ^ coeff_sign) - coeff_sign;                \
        if (abs_q) {                                                        \
          const uint16_t cand = (uint16_t)(iscan[i] + 1);                   \
          if (cand > eob) eob = cand;                                       \
        }                                                                   \
      } else {                                                              \
        qcoeff_ptr[i] = 0;                                                  \
        dqcoeff_ptr[i] = 0;                                                 \
      }                                                                     \
    }                                                                       \
    *eob_ptr = eob;                                                         \
  } while (0)

  int certified = 0;
  if (max_abs_coeff >= 0 && log_scale >= 0 && log_scale <= 2 &&
      round_ptr[0] >= 0 && round_ptr[1] >= 0) {
    const int round_half = log_scale > 0 ? (1 << (log_scale - 1)) : 0;
    const int64_t r0 = ((int64_t)round_ptr[0] + round_half) >> log_scale;
    const int64_t r1 = ((int64_t)round_ptr[1] + round_half) >> log_scale;
    const int64_t limit = (int64_t)INT32_MAX - max_abs_coeff;
    certified = (r0 <= limit && r1 <= limit);
  }
  switch (log_scale) {
    case 0:
      if (certified) {
        QUANTIZE_FP_SCALE(0, 0);
      } else {
        QUANTIZE_FP_SCALE(0, 1);
      }
      break;
    case 1:
      if (certified) {
        QUANTIZE_FP_SCALE(1, 0);
      } else {
        QUANTIZE_FP_SCALE(1, 1);
      }
      break;
    case 2:
      if (certified) {
        QUANTIZE_FP_SCALE(2, 0);
      } else {
        QUANTIZE_FP_SCALE(2, 1);
      }
      break;
    default:
      av2_highbd_quantize_fp_c(use_tcq_deadzone_boost, coeff_ptr, n_coeffs,
                               zbin_ptr, round_ptr, quant_ptr, quant_shift_ptr,
                               qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr,
                               scan, iscan, log_scale);
      break;
  }
#undef QUANTIZE_FP_SCALE
}
#undef QUANTIZE_FP_CHUNK4

void av2_highbd_quantize_fp_neon(
    const int use_tcq_deadzone_boost, const tran_low_t *coeff_ptr,
    intptr_t n_coeffs, const int32_t *zbin_ptr, const int32_t *round_ptr,
    const int32_t *quant_ptr, const int32_t *quant_shift_ptr,
    tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr, const int32_t *dequant_ptr,
    uint16_t *eob_ptr, const int16_t *scan, const int16_t *iscan,
    int log_scale) {
  quantize_fp_neon_impl(use_tcq_deadzone_boost, coeff_ptr, n_coeffs, zbin_ptr,
                        round_ptr, quant_ptr, quant_shift_ptr, qcoeff_ptr,
                        dqcoeff_ptr, dequant_ptr, eob_ptr, scan, iscan,
                        log_scale, -1, 0);
}

void av2_highbd_quantize_fp_neon_bounded(
    const int use_tcq_deadzone_boost, const tran_low_t *coeff_ptr,
    intptr_t n_coeffs, const int32_t *zbin_ptr, const int32_t *round_ptr,
    const int32_t *quant_ptr, const int32_t *quant_shift_ptr,
    tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr, const int32_t *dequant_ptr,
    uint16_t *eob_ptr, const int16_t *scan, const int16_t *iscan,
    int log_scale, int max_abs_coeff) {
  quantize_fp_neon_impl(use_tcq_deadzone_boost, coeff_ptr, n_coeffs, zbin_ptr,
                        round_ptr, quant_ptr, quant_shift_ptr, qcoeff_ptr,
                        dqcoeff_ptr, dequant_ptr, eob_ptr, scan, iscan,
                        log_scale, max_abs_coeff, 0);
}

void av2_highbd_quantize_fp_neon_trial(
    const int use_tcq_deadzone_boost, const tran_low_t *coeff_ptr,
    intptr_t n_coeffs, const int32_t *zbin_ptr, const int32_t *round_ptr,
    const int32_t *quant_ptr, const int32_t *quant_shift_ptr,
    tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr, const int32_t *dequant_ptr,
    uint16_t *eob_ptr, const int16_t *scan, const int16_t *iscan,
    int log_scale, int max_abs_coeff) {
  quantize_fp_neon_impl(use_tcq_deadzone_boost, coeff_ptr, n_coeffs, zbin_ptr,
                        round_ptr, quant_ptr, quant_shift_ptr, qcoeff_ptr,
                        dqcoeff_ptr, dequant_ptr, eob_ptr, scan, iscan,
                        log_scale, max_abs_coeff, 1);
}
