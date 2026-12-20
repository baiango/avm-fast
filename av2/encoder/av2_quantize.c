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

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "config/avm_dsp_rtcd.h"

#include "avm_dsp/quantize.h"
#include "avm_mem/avm_mem.h"
#include "avm_ports/mem.h"

#include "av2/common/entropymode.h"
#include "av2/common/idct.h"
#include "av2/common/quant_common.h"
#include "av2/common/scan.h"
#include "av2/common/seg_common.h"

#include "av2/encoder/av2_quantize.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/rd.h"

#if HAVE_NEON
#include <arm_neon.h>
#endif

#if HAVE_NEON && \
    (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_BIG_ENDIAN__)
#define QUANT_WEIGHTED_NEON 1
#else
#define QUANT_WEIGHTED_NEON 0
#endif

void av2_quantize_skip(uint16_t *eob_ptr) { *eob_ptr = 0; }

// Returns 1 when iscan is the inverse of scan over [0, count): every storage
// index maps to a unique scan position in range. In that case the weighted
// quantization loop can walk coefficient storage order instead of the
// scattered scan order.
static int scan_order_is_full_inverse(const int16_t *scan, const int16_t *iscan,
                                      intptr_t count) {
  if (count <= 0 || count > 4096) return 0;
  for (intptr_t rc = 0; rc < count; ++rc) {
    const int pos = iscan[rc];
    if ((unsigned int)pos >= (unsigned int)count ||
        scan[pos] != (int16_t)rc) {
      return 0;
    }
  }
  return 1;
}

typedef struct ScanFullInverseCache {
  const int16_t *scan;
  const int16_t *iscan;
  intptr_t count;
} ScanFullInverseCache;

// Static scan tables are immutable full permutations. Match a pointer pair and
// count against the initialized static scan tables once, then remember the hit
// in a small per-thread direct-mapped cache. Dynamic scan arrays never enter
// the cache and keep the full inverse check.
static int scan_order_is_static_permutation(const int16_t *scan,
                                            const int16_t *iscan,
                                            intptr_t count) {
  for (int tx_size = 0; tx_size < TX_SIZES_ALL; ++tx_size) {
    if (av2_get_max_eob((TX_SIZE)tx_size) != count) continue;
    for (int pt = 0; pt < PRIMARY_TX_TYPES; ++pt) {
      const SCAN_ORDER *const order = &av2_scan_orders[tx_size][pt];
      if (order->scan == scan && order->iscan == iscan) return 1;
    }
  }
  for (int tx_size = 0; tx_size < TX_SIZES; ++tx_size) {
    if (av2_get_max_eob((TX_SIZE)tx_size) != count) continue;
    const SCAN_ORDER *const order = &av2_default_scan_orders[tx_size];
    if (order->scan == scan && order->iscan == iscan) return 1;
  }
  return 0;
}

static int scan_order_is_full_inverse_cached(const int16_t *scan,
                                             const int16_t *iscan,
                                             intptr_t count) {
  if (count <= 0 || count > 4096) return 0;
  enum { SCAN_CACHE_SIZE = 128 };
  static _Thread_local ScanFullInverseCache cache[SCAN_CACHE_SIZE];
  uintptr_t h = ((uintptr_t)scan >> 4) ^ ((uintptr_t)iscan >> 5) ^
                ((uintptr_t)count * (uintptr_t)0x9e3779b1u);
  h ^= h >> 9;
  ScanFullInverseCache *const entry = &cache[h & (SCAN_CACHE_SIZE - 1)];
  if (entry->scan == scan && entry->iscan == iscan && entry->count == count) {
    return 1;
  }
  if (scan_order_is_static_permutation(scan, iscan, count)) {
    entry->scan = scan;
    entry->iscan = iscan;
    entry->count = count;
    return 1;
  }
  return scan_order_is_full_inverse(scan, iscan, count);
}

#if defined(__GNUC__) || defined(__clang__)
#define QUANT_NOINLINE __attribute__((noinline))
#else
#define QUANT_NOINLINE
#endif

#if QUANT_WEIGHTED_NEON
// Load four quantizer matrix weights into 32-bit lanes (values are <= 255).
static INLINE uint32x4_t quant_load_qm4(const qm_val_t *p) {
  uint32_t packed;
  memcpy(&packed, p, sizeof(packed));
  const uint8x8_t bytes = vcreate_u8((uint64_t)packed);
  return vmovl_u16(vget_low_u16(vmovl_u8(bytes)));
}
#endif

// Defined in av2/common/quant_common.c and bumped when quantization matrices
// are regenerated, so positional weighted-quantizer tables can invalidate.
extern uint32_t av2_qm_generation;

typedef struct QuantWeightedDzEntry {
  const qm_val_t *qm;
  uint32_t *thr;
  int64_t rhs;
  int32_t abs_scale;
  int32_t count;
} QuantWeightedDzEntry;

enum { QUANT_DZ_CACHE_SIZE = 512 };

// Ceiling thresholds for the weighted deadzone test
//   abs_coeff_scale * ((abs_coeff * wt) << QUANT_TABLE_BITS) >= rhs
// i.e. abs_coeff >= ceil(rhs / (abs_coeff_scale * wt << QUANT_TABLE_BITS)),
// cached per matrix position for the active quantizer tuple.
static const uint32_t *quant_weighted_dz_thresholds(
    const qm_val_t *qm, intptr_t count, int64_t rhs, int abs_scale) {
  static _Thread_local QuantWeightedDzEntry cache[QUANT_DZ_CACHE_SIZE];
  static _Thread_local uint32_t cache_gen;
  static _Thread_local int used;
  const uint32_t gen = __atomic_load_n(&av2_qm_generation, __ATOMIC_ACQUIRE);
  if (cache_gen != gen || used >= (QUANT_DZ_CACHE_SIZE * 3) / 4) {
    for (int i = 0; i < QUANT_DZ_CACHE_SIZE; ++i) {
      if (cache[i].qm != NULL) {
        avm_free(cache[i].thr);
        cache[i].qm = NULL;
      }
    }
    used = 0;
    cache_gen = gen;
  }
  if (count <= 0 || count > 4096) return NULL;
  uint64_t h = (uint64_t)(uintptr_t)qm;
  h ^= (uint64_t)count * 0x9e3779b97f4a7c15ULL;
  h ^= (uint64_t)rhs * 0xbf58476d1ce4e5b9ULL;
  h ^= (uint64_t)(uint32_t)abs_scale * 0x94d049bb133111ebULL;
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  int idx = (int)(h & (QUANT_DZ_CACHE_SIZE - 1));
  for (;;) {
    QuantWeightedDzEntry *const e = &cache[idx];
    if (e->qm == NULL) break;
    if (e->qm == qm && e->count == (int32_t)count && e->rhs == rhs &&
        e->abs_scale == abs_scale) {
      return e->thr;
    }
    idx = (idx + 1) & (QUANT_DZ_CACHE_SIZE - 1);
  }
  uint32_t *const thr = (uint32_t *)avm_malloc((size_t)count * sizeof(*thr));
  if (thr == NULL) return NULL;
  if (rhs <= 0) {
    for (intptr_t i = 0; i < count; ++i) thr[i] = 0;
  } else {
    const uint64_t rhs_u = (uint64_t)rhs;
    const uint64_t unit = (uint64_t)abs_scale << QUANT_TABLE_BITS;
    for (intptr_t i = 0; i < count; ++i) {
      const uint32_t wt = qm[i];
      if (wt == 0) {
        thr[i] = UINT32_MAX;
      } else {
        const uint64_t denom = unit * wt;
        const uint64_t qv = rhs_u / denom + (rhs_u % denom != 0);
        thr[i] = qv > UINT32_MAX ? UINT32_MAX : (uint32_t)qv;
      }
    }
  }
  QuantWeightedDzEntry *const e = &cache[idx];
  e->qm = qm;
  e->thr = thr;
  e->rhs = rhs;
  e->abs_scale = abs_scale;
  e->count = (int32_t)count;
  ++used;
  return thr;
}

static QUANT_NOINLINE void highbd_quantize_fp_helper_c(
    const int use_deadzone_boost, const tran_low_t *coeff_ptr,
    intptr_t count, const int32_t *zbin_ptr, const int32_t *round_ptr,
    const int32_t *quant_ptr, const int32_t *quant_shift_ptr,
    tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr, const int32_t *dequant_ptr,
    uint16_t *eob_ptr, const int16_t *scan, const int16_t *iscan,
    const qm_val_t *qm_ptr, const qm_val_t *iqm_ptr, int log_scale) {
  int i;
  int eob = -1;
  const int shift = 16 - log_scale + QUANT_FP_BITS;
  // TODO(jingning) Decide the need of these arguments after the
  // quantization process is completed.
  (void)zbin_ptr;
  (void)quant_shift_ptr;
  (void)iscan;
  int abs_coeff_scale = 1;
  int dequant_ptr_scale = 1;
  if (use_deadzone_boost == 1) {  // 5/9
    abs_coeff_scale = 9;
    dequant_ptr_scale = 10;
  }
  if (qm_ptr || iqm_ptr) {
    if (qm_ptr != NULL && iqm_ptr != NULL &&
        scan_order_is_full_inverse_cached(scan, iscan, count)) {
      // The inverse scan is a full permutation, so visit coefficients in
      // storage order for sequential coefficient/matrix loads and derive the
      // end-of-block index from the maximum iscan of the nonzero outputs.
      const int q_shift = shift + AVM_QM_BITS;
      const int dq_shift_exp = AVM_QM_BITS - (1 + log_scale);
      const int32_t ac_quant = quant_ptr[1];
      const int32_t ac_round = ROUND_POWER_OF_TWO(round_ptr[1], log_scale);
      const int32_t ac_dequant_base = dequant_ptr[1];
      const tran_high_t ac_dz_rhs =
          dequant_ptr_scale *
          ((tran_high_t)ac_dequant_base << dq_shift_exp);
      const uint32_t *const ac_dz_thr = quant_weighted_dz_thresholds(
          qm_ptr, count, ac_dz_rhs, abs_coeff_scale);
      if (ac_dz_thr != NULL) {
      // DC coefficient (position 0).
      {
        const int coeff = coeff_ptr[0];
        const qm_val_t wt = qm_ptr[0];
        const qm_val_t iwt = iqm_ptr[0];
        const int dequant =
            (dequant_ptr[0] * iwt + (1 << (AVM_QM_BITS - 1))) >> AVM_QM_BITS;
        const int coeff_sign = AVMSIGN(coeff);
        const int64_t abs_coeff = (coeff ^ coeff_sign) - coeff_sign;
        if (abs_coeff_scale *
                (((tran_high_t)abs_coeff * wt) << QUANT_TABLE_BITS) >=
            dequant_ptr_scale * ((tran_high_t)dequant_ptr[0] << dq_shift_exp)) {
          const int64_t tmp =
              abs_coeff + ROUND_POWER_OF_TWO(round_ptr[0], log_scale);
          const int abs_qcoeff =
              (int)((tmp * quant_ptr[0] * wt) >> q_shift);
          qcoeff_ptr[0] =
              (tran_low_t)((abs_qcoeff ^ coeff_sign) - coeff_sign);
          const tran_low_t abs_dqcoeff =
              (tran_low_t)ROUND_POWER_OF_TWO_64(
                  (tran_high_t)abs_qcoeff * dequant, QUANT_TABLE_BITS) >>
              log_scale;
          dqcoeff_ptr[0] =
              (tran_low_t)((abs_dqcoeff ^ coeff_sign) - coeff_sign);
          if (abs_qcoeff) eob = iscan[0];
        } else {
          qcoeff_ptr[0] = 0;
          dqcoeff_ptr[0] = 0;
        }
      }
      // AC coefficients (positions 1..count-1) all share the AC quantizer
      // parameters.
      int ac_eob = eob + 1;
      intptr_t rc = 1;
#if QUANT_WEIGHTED_NEON
      // The vector loop uses 64-bit intermediates for the weighted threshold
      // and quantization product. Fall back to scalar when those could
      // overflow.
      int neon_safe = log_scale >= 0 && log_scale <= 2 &&
                      round_ptr[0] >= 0 && round_ptr[1] >= 0 &&
                      ac_quant >= 0 && ac_quant <= 8421504 &&
                      ac_dequant_base >= 0 && ac_dequant_base <= 8421504;
      if (neon_safe) {
        const int64_t max_tmp = 2147483648LL + (int64_t)ac_round;
        neon_safe = ac_quant <= 9223372036854775807LL / (255LL * max_tmp);
      }
      if (neon_safe) {
        const int32x4_t zero_v = vdupq_n_s32(0);
        const int32x4_t ac_quant_v = vdupq_n_s32(ac_quant);
        const int32x4_t ac_round_v = vdupq_n_s32(ac_round);
        const int32x4_t ac_dequant_v = vdupq_n_s32(ac_dequant_base);
        const int64x2_t dq_round_v =
            vdupq_n_s64((int64_t)1 << (QUANT_TABLE_BITS - 1));
        const int32x4_t one_v = vdupq_n_s32(1);
        const int64_t shift_right = (int64_t)q_shift;
        int32x4_t eob_acc = vdupq_n_s32(ac_eob);
        for (; rc + 4 <= count; rc += 4) {
          const int32x4_t coeff_v = vld1q_s32(coeff_ptr + rc);
          const int32x4_t sign_v = vshrq_n_s32(coeff_v, 31);
          const int32x4_t abs32_v = vabsq_s32(coeff_v);
          const uint32x4_t thr_v = vld1q_u32(ac_dz_thr + rc);
          const uint32x4_t keep = vcgeq_u32(
              vreinterpretq_u32_s32(abs32_v), thr_v);
          if (vmaxvq_u32(keep) == 0) {
            vst1q_s32(qcoeff_ptr + rc, zero_v);
            vst1q_s32(dqcoeff_ptr + rc, zero_v);
            continue;
          }
          const uint32x4_t wt32_u = quant_load_qm4(qm_ptr + rc);
          const uint32x4_t iwt32_u = quant_load_qm4(iqm_ptr + rc);
          const int32x4_t wt32 = vreinterpretq_s32_u32(wt32_u);
          const int32x4_t mt = vmulq_s32(ac_quant_v, wt32);
          const int64x2_t prod_lo = vaddq_s64(
              vmull_s32(vget_low_s32(abs32_v), vget_low_s32(mt)),
              vmull_s32(vget_low_s32(ac_round_v), vget_low_s32(mt)));
          const int64x2_t prod_hi = vaddq_s64(
              vmull_s32(vget_high_s32(abs32_v), vget_high_s32(mt)),
              vmull_s32(vget_high_s32(ac_round_v), vget_high_s32(mt)));
          const int64x2_t q_lo =
              vshlq_s64(prod_lo, vdupq_n_s64(-shift_right));
          const int64x2_t q_hi =
              vshlq_s64(prod_hi, vdupq_n_s64(-shift_right));
          int32x4_t abs_q = vcombine_s32(vmovn_s64(q_lo), vmovn_s64(q_hi));
          abs_q = vreinterpretq_s32_u32(
              vandq_u32(vreinterpretq_u32_s32(abs_q), keep));
          const int32x4_t dequant_v = vshrq_n_s32(
              vaddq_s32(vmulq_s32(ac_dequant_v,
                                  vreinterpretq_s32_u32(iwt32_u)),
                        vdupq_n_s32(1 << (AVM_QM_BITS - 1))),
              AVM_QM_BITS);
          const int64x2_t dp_lo =
              vmull_s32(vget_low_s32(abs_q), vget_low_s32(dequant_v));
          const int64x2_t dp_hi =
              vmull_s32(vget_high_s32(abs_q), vget_high_s32(dequant_v));
          const int64x2_t dr_lo = vshrq_n_s64(vaddq_s64(dp_lo, dq_round_v),
                                              QUANT_TABLE_BITS);
          const int64x2_t dr_hi = vshrq_n_s64(vaddq_s64(dp_hi, dq_round_v),
                                              QUANT_TABLE_BITS);
          int32x4_t abs_dq =
              vcombine_s32(vmovn_s64(dr_lo), vmovn_s64(dr_hi));
          if (log_scale > 0) {
            abs_dq = vshlq_s32(abs_dq, vdupq_n_s32(-log_scale));
          }
          const int32x4_t q_out =
              vsubq_s32(veorq_s32(abs_q, sign_v), sign_v);
          const int32x4_t dq_out =
              vsubq_s32(veorq_s32(abs_dq, sign_v), sign_v);
          vst1q_s32(qcoeff_ptr + rc, q_out);
          vst1q_s32(dqcoeff_ptr + rc, dq_out);
          const int16x4_t iscan16 = vld1_s16(iscan + rc);
          const int32x4_t iscan32 = vmovl_s16(iscan16);
          const uint32x4_t abs_q_u = vreinterpretq_u32_s32(abs_q);
          const uint32x4_t nz = vtstq_u32(abs_q_u, abs_q_u);
          const int32x4_t cand = vandq_s32(
              vaddq_s32(iscan32, one_v), vreinterpretq_s32_u32(nz));
          eob_acc = vmaxq_s32(eob_acc, cand);
        }
        ac_eob = vmaxvq_s32(eob_acc);
      }
#endif
      for (; rc < count; ++rc) {
        const int coeff = coeff_ptr[rc];
        const qm_val_t wt = qm_ptr[rc];
        const qm_val_t iwt = iqm_ptr[rc];
        const int coeff_sign = AVMSIGN(coeff);
        const int64_t abs_coeff = (coeff ^ coeff_sign) - coeff_sign;
        if ((uint64_t)abs_coeff >= (uint64_t)ac_dz_thr[rc]) {
          const int dequant =
              (ac_dequant_base * iwt + (1 << (AVM_QM_BITS - 1))) >>
              AVM_QM_BITS;
          const int64_t tmp = abs_coeff + ac_round;
          const int abs_qcoeff =
              (int)((tmp * ac_quant * wt) >> q_shift);
          qcoeff_ptr[rc] =
              (tran_low_t)((abs_qcoeff ^ coeff_sign) - coeff_sign);
          const tran_low_t abs_dqcoeff =
              (tran_low_t)ROUND_POWER_OF_TWO_64(
                  (tran_high_t)abs_qcoeff * dequant, QUANT_TABLE_BITS) >>
              log_scale;
          dqcoeff_ptr[rc] =
              (tran_low_t)((abs_dqcoeff ^ coeff_sign) - coeff_sign);
          if (abs_qcoeff) {
            const int pos = iscan[rc] + 1;
            if (pos > ac_eob) ac_eob = pos;
          }
        } else {
          qcoeff_ptr[rc] = 0;
          dqcoeff_ptr[rc] = 0;
        }
      }
      *eob_ptr = ac_eob;
      return;
      }
    }
    // Quantization pass: All coefficients with index >= zero_flag are
    // skippable. Note: zero_flag can be zero.
    for (i = 0; i < count; i++) {
      const int rc = scan[i];
      const int coeff = coeff_ptr[rc];
      const qm_val_t wt = qm_ptr != NULL ? qm_ptr[rc] : (1 << AVM_QM_BITS);
      const qm_val_t iwt = iqm_ptr != NULL ? iqm_ptr[rc] : (1 << AVM_QM_BITS);
      const int dequant =
          (dequant_ptr[rc != 0] * iwt + (1 << (AVM_QM_BITS - 1))) >>
          AVM_QM_BITS;
      const int coeff_sign = AVMSIGN(coeff);
      const int64_t abs_coeff = (coeff ^ coeff_sign) - coeff_sign;
      int abs_qcoeff = 0;
      // Raise deadzone threshold to 10/9 of dequant when TCQ is enabled
      if (abs_coeff_scale *
              (((tran_high_t)abs_coeff * wt) << QUANT_TABLE_BITS) >=
          dequant_ptr_scale * ((tran_high_t)dequant_ptr[rc != 0]
                               << (AVM_QM_BITS - (1 + log_scale)))) {
        const int64_t tmp =
            abs_coeff + ROUND_POWER_OF_TWO(round_ptr[rc != 0], log_scale);
        abs_qcoeff =
            (int)((tmp * quant_ptr[rc != 0] * wt) >> (shift + AVM_QM_BITS));
        qcoeff_ptr[rc] = (tran_low_t)((abs_qcoeff ^ coeff_sign) - coeff_sign);

        const tran_low_t abs_dqcoeff =
            (tran_low_t)ROUND_POWER_OF_TWO_64((tran_high_t)abs_qcoeff * dequant,
                                              QUANT_TABLE_BITS) >>
            log_scale;

        dqcoeff_ptr[rc] = (tran_low_t)((abs_dqcoeff ^ coeff_sign) - coeff_sign);
        if (abs_qcoeff) eob = i;
      } else {
        qcoeff_ptr[rc] = 0;
        dqcoeff_ptr[rc] = 0;
      }
    }
  } else {
    const int log_scaled_round_arr[2] = {
      ROUND_POWER_OF_TWO(round_ptr[0], log_scale),
      ROUND_POWER_OF_TWO(round_ptr[1], log_scale),
    };
    for (i = 0; i < count; i++) {
      const int rc = scan[i];
      const int coeff = coeff_ptr[rc];
      const int rc01 = (rc != 0);
      const int coeff_sign = AVMSIGN(coeff);
      const int abs_coeff = (coeff ^ coeff_sign) - coeff_sign;
      const int log_scaled_round = log_scaled_round_arr[rc01];
      // Raise deadzone threshold to 10/9 of dequant when TCQ is enabled
      if (abs_coeff_scale *
              ((tran_high_t)abs_coeff << (1 + log_scale + QUANT_TABLE_BITS)) >=
          dequant_ptr_scale * (tran_high_t)dequant_ptr[rc01]) {
        const int quant = quant_ptr[rc01];
        const int dequant = dequant_ptr[rc01];
        const int64_t tmp = (int64_t)abs_coeff + log_scaled_round;
        const int abs_qcoeff = (int)((tmp * quant) >> shift);
        qcoeff_ptr[rc] = (tran_low_t)((abs_qcoeff ^ coeff_sign) - coeff_sign);

        const tran_low_t abs_dqcoeff =
            (tran_low_t)ROUND_POWER_OF_TWO_64((tran_high_t)abs_qcoeff * dequant,
                                              QUANT_TABLE_BITS) >>
            log_scale;

        if (abs_qcoeff) eob = i;
        dqcoeff_ptr[rc] = (tran_low_t)((abs_dqcoeff ^ coeff_sign) - coeff_sign);
      } else {
        qcoeff_ptr[rc] = 0;
        dqcoeff_ptr[rc] = 0;
      }
    }
  }
  *eob_ptr = eob + 1;
}

#if HAVE_NEON && defined(__aarch64__)
void av2_highbd_quantize_fp_neon_bounded(
    const int use_deadzone_boost, const tran_low_t *coeff_ptr,
    intptr_t n_coeffs, const int32_t *zbin_ptr, const int32_t *round_ptr,
    const int32_t *quant_ptr, const int32_t *quant_shift_ptr,
    tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr, const int32_t *dequant_ptr,
    uint16_t *eob_ptr, const int16_t *scan, const int16_t *iscan,
    int log_scale, int max_abs_coeff);
#endif

void av2_highbd_quantize_fp_facade(const int use_deadzone_boost,
                                   const tran_low_t *coeff_ptr,
                                   intptr_t n_coeffs, const MACROBLOCK_PLANE *p,
                                   tran_low_t *qcoeff_ptr,
                                   tran_low_t *dqcoeff_ptr, uint16_t *eob_ptr,
                                   const SCAN_ORDER *sc,
                                   const QUANT_PARAM *qparam) {
  const qm_val_t *qm_ptr = qparam->qmatrix;
  const qm_val_t *iqm_ptr = qparam->iqmatrix;
  if (UNLIKELY(qm_ptr != NULL && iqm_ptr != NULL)) {
    highbd_quantize_fp_helper_c(use_deadzone_boost, coeff_ptr, n_coeffs,
                                p->zbin_QTX, p->round_fp_QTX, p->quant_fp_QTX,
                                p->quant_shift_QTX, qcoeff_ptr, dqcoeff_ptr,
                                p->dequant_QTX, eob_ptr, sc->scan, sc->iscan,
                                qm_ptr, iqm_ptr, qparam->log_scale);
    return;
  }
#if HAVE_NEON && defined(__aarch64__)
  // Forward transforms of legal <=12-bit residuals keep coefficients within
  // 2^19 (primary/WHT <= 524160, IST/CCTX clamps <= 2^(7+bd)); 2^20 proves
  // that adding either log-scaled rounding cannot overflow.
  av2_highbd_quantize_fp_neon_bounded(
      use_deadzone_boost, coeff_ptr, n_coeffs, p->zbin_QTX,
      p->round_fp_QTX, p->quant_fp_QTX, p->quant_shift_QTX, qcoeff_ptr,
      dqcoeff_ptr, p->dequant_QTX, eob_ptr, sc->scan, sc->iscan,
      qparam->log_scale, 1 << 20);
#else
  av2_highbd_quantize_fp(use_deadzone_boost, coeff_ptr, n_coeffs,
                         p->zbin_QTX, p->round_fp_QTX, p->quant_fp_QTX,
                         p->quant_shift_QTX, qcoeff_ptr, dqcoeff_ptr,
                         p->dequant_QTX, eob_ptr, sc->scan, sc->iscan,
                         qparam->log_scale);
#endif
}

// Dense rough weighted trials: all first eight ACs exceed four quantizer
// steps. Those trials are routed through FP quantization and the selected
// finalist is re-quantized normally.
static INLINE int quant_weighted_b_dense(const tran_low_t *coeff_ptr,
                                         intptr_t n_coeffs,
                                         const int32_t *dequant_ptr,
                                         const int16_t *scan,
                                         const qm_val_t *qm_ptr) {
  if (n_coeffs <= 8) return 0;
  const tran_high_t step =
      (tran_high_t)dequant_ptr[1] << (AVM_QM_BITS - QUANT_TABLE_BITS + 2);
  for (int i = 1; i <= 8; ++i) {
    const int rc = scan[i];
    const int coeff = coeff_ptr[rc];
    const int sign = AVMSIGN(coeff);
    const int64_t abs_coeff = (coeff ^ sign) - sign;
    if ((tran_high_t)abs_coeff * qm_ptr[rc] <= step) return 0;
  }
  return 1;
}

void av2_highbd_quantize_b_facade(const int use_deadzone_boost,
                                  const tran_low_t *coeff_ptr,
                                  intptr_t n_coeffs, const MACROBLOCK_PLANE *p,
                                  tran_low_t *qcoeff_ptr,
                                  tran_low_t *dqcoeff_ptr, uint16_t *eob_ptr,
                                  const SCAN_ORDER *sc,
                                  const QUANT_PARAM *qparam) {
  (void)use_deadzone_boost;
  const qm_val_t *qm_ptr = qparam->qmatrix;
  const qm_val_t *iqm_ptr = qparam->iqmatrix;
  if (qparam->use_quant_b_adapt) {
    if (qm_ptr != NULL && iqm_ptr != NULL) {
      avm_highbd_quantize_b_adaptive_helper_c(
          coeff_ptr, n_coeffs, p->zbin_QTX, p->round_QTX, p->quant_QTX,
          p->quant_shift_QTX, qcoeff_ptr, dqcoeff_ptr, p->dequant_QTX, eob_ptr,
          sc->scan, sc->iscan, qm_ptr, iqm_ptr, qparam->log_scale);
    } else {
      switch (qparam->log_scale) {
        case 0:
          avm_highbd_quantize_b_adaptive(
              coeff_ptr, n_coeffs, p->zbin_QTX, p->round_QTX, p->quant_QTX,
              p->quant_shift_QTX, qcoeff_ptr, dqcoeff_ptr, p->dequant_QTX,
              eob_ptr, sc->scan, sc->iscan);
          break;
        case 1:
          avm_highbd_quantize_b_32x32_adaptive(
              coeff_ptr, n_coeffs, p->zbin_QTX, p->round_QTX, p->quant_QTX,
              p->quant_shift_QTX, qcoeff_ptr, dqcoeff_ptr, p->dequant_QTX,
              eob_ptr, sc->scan, sc->iscan);
          break;
        case 2:
          avm_highbd_quantize_b_64x64_adaptive(
              coeff_ptr, n_coeffs, p->zbin_QTX, p->round_QTX, p->quant_QTX,
              p->quant_shift_QTX, qcoeff_ptr, dqcoeff_ptr, p->dequant_QTX,
              eob_ptr, sc->scan, sc->iscan);
          break;
        default: assert(0);
      }
    }
  } else {
    if (qm_ptr != NULL && iqm_ptr != NULL) {
      if (quant_weighted_b_dense(coeff_ptr, n_coeffs, p->dequant_QTX,
                                 sc->scan, qm_ptr)) {
        av2_highbd_quantize_fp_facade(use_deadzone_boost, coeff_ptr,
                                      n_coeffs, p, qcoeff_ptr, dqcoeff_ptr,
                                      eob_ptr, sc, qparam);
        return;
      }
      avm_highbd_quantize_b_helper_c(
          coeff_ptr, n_coeffs, p->zbin_QTX, p->round_QTX, p->quant_QTX,
          p->quant_shift_QTX, qcoeff_ptr, dqcoeff_ptr, p->dequant_QTX, eob_ptr,
          sc->scan, sc->iscan, qm_ptr, iqm_ptr, qparam->log_scale);
    } else {
      avm_highbd_quantize_b(0, coeff_ptr, n_coeffs, p->zbin_QTX, p->round_QTX,
                            p->quant_QTX, p->quant_shift_QTX, qcoeff_ptr,
                            dqcoeff_ptr, p->dequant_QTX, eob_ptr, sc->scan,
                            sc->iscan, qparam->log_scale);
    }
  }
}

static INLINE void highbd_quantize_dc(
    const tran_low_t *coeff_ptr, int skip_block, const int32_t *round_ptr,
    const int32_t quant, tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
    const int32_t dequant_ptr, uint16_t *eob_ptr, const qm_val_t *qm_ptr,
    const qm_val_t *iqm_ptr, const int log_scale) {
  int eob = -1;

  if (!skip_block) {
    const qm_val_t wt = qm_ptr != NULL ? qm_ptr[0] : (1 << AVM_QM_BITS);
    const qm_val_t iwt = iqm_ptr != NULL ? iqm_ptr[0] : (1 << AVM_QM_BITS);
    const int coeff = coeff_ptr[0];
    const int coeff_sign = AVMSIGN(coeff);
    const int abs_coeff = (coeff ^ coeff_sign) - coeff_sign;
    const int64_t tmp = abs_coeff + ROUND_POWER_OF_TWO(round_ptr[0], log_scale);
    const int64_t tmpw = tmp * wt;

    const int shift = 16 - log_scale + QUANT_FP_BITS;
    const int abs_qcoeff = (int)((tmpw * quant) >> (shift + AVM_QM_BITS));

    qcoeff_ptr[0] = (tran_low_t)((abs_qcoeff ^ coeff_sign) - coeff_sign);
    const int dequant =
        (dequant_ptr * iwt + (1 << (AVM_QM_BITS - 1))) >> AVM_QM_BITS;

    const tran_low_t abs_dqcoeff =
        (tran_low_t)ROUND_POWER_OF_TWO_64((tran_high_t)abs_qcoeff * dequant,
                                          QUANT_TABLE_BITS) >>
        log_scale;

    dqcoeff_ptr[0] = (tran_low_t)((abs_dqcoeff ^ coeff_sign) - coeff_sign);
    if (abs_qcoeff) eob = 0;
  }
  *eob_ptr = eob + 1;
}

void av2_highbd_quantize_dc_facade(const int use_deadzone_boost,
                                   const tran_low_t *coeff_ptr,
                                   intptr_t n_coeffs, const MACROBLOCK_PLANE *p,
                                   tran_low_t *qcoeff_ptr,
                                   tran_low_t *dqcoeff_ptr, uint16_t *eob_ptr,
                                   const SCAN_ORDER *sc,
                                   const QUANT_PARAM *qparam) {
  // obsolete skip_block
  const int skip_block = 0;
  const qm_val_t *qm_ptr = qparam->qmatrix;
  const qm_val_t *iqm_ptr = qparam->iqmatrix;
  (void)sc;
  (void)use_deadzone_boost;
  (void)n_coeffs;

  highbd_quantize_dc(coeff_ptr, skip_block, p->round_QTX, p->quant_fp_QTX[0],
                     qcoeff_ptr, dqcoeff_ptr, p->dequant_QTX[0], eob_ptr,
                     qm_ptr, iqm_ptr, qparam->log_scale);
}
void av2_highbd_quantize_fp_c(
    const int use_deadzone_boost, const tran_low_t *coeff_ptr, intptr_t count,
    const int32_t *zbin_ptr, const int32_t *round_ptr, const int32_t *quant_ptr,
    const int32_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int32_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *scan, const int16_t *iscan, int log_scale) {
  highbd_quantize_fp_helper_c(use_deadzone_boost, coeff_ptr, count, zbin_ptr,
                              round_ptr, quant_ptr, quant_shift_ptr, qcoeff_ptr,
                              dqcoeff_ptr, dequant_ptr, eob_ptr, scan, iscan,
                              NULL, NULL, log_scale);
}

static INLINE void highbd_quantize_fp_yrd_c_impl(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int32_t *round_ptr,
    const int32_t *quant_ptr, const int32_t *dequant_ptr, const int16_t *iscan,
    int log_scale, int bd, int compute_sse, uint16_t *eob_ptr, int *satd_ptr,
    int64_t *dist_ptr, int64_t *sse_ptr) {
  assert(compute_sse || bd == 8);
  const int q_shift = 16 - log_scale + QUANT_FP_BITS;
  const int log_scaled_round_arr[2] = {
    ROUND_POWER_OF_TWO(round_ptr[0], log_scale),
    ROUND_POWER_OF_TWO(round_ptr[1], log_scale),
  };
  int eob = 0;
  int satd = 0;
  int64_t error = 0;
  int64_t sqcoeff = 0;
  for (intptr_t i = 0; i < n_coeffs; ++i) {
    const int coeff = coeff_ptr[i];
    const int rc01 = (i != 0);
    const int abs_coeff = abs(coeff);
    const int64_t coeff_sq = compute_sse ? (int64_t)abs_coeff * abs_coeff : 0;
    if (compute_sse) sqcoeff += coeff_sq;
    if (((tran_high_t)abs_coeff << (1 + log_scale + QUANT_TABLE_BITS)) >=
        (tran_high_t)dequant_ptr[rc01]) {
      const int64_t tmp = (int64_t)abs_coeff + log_scaled_round_arr[rc01];
      const int abs_qcoeff = (int)((tmp * quant_ptr[rc01]) >> q_shift);
      if (abs_qcoeff) {
        satd += abs_qcoeff;
        const int cand_eob = iscan[i] + 1;
        if (cand_eob > eob) eob = cand_eob;
      }
      const tran_low_t abs_dqcoeff =
          (tran_low_t)ROUND_POWER_OF_TWO_64(
              (tran_high_t)abs_qcoeff * dequant_ptr[rc01], QUANT_TABLE_BITS) >>
          log_scale;
      if (compute_sse) {
        const int64_t diff = (int64_t)abs_coeff - abs_dqcoeff;
        error += diff * diff;
      } else if (abs_dqcoeff) {
        error += (int64_t)abs_dqcoeff *
                 ((int64_t)abs_dqcoeff - 2 * (int64_t)abs_coeff);
      }
    } else if (compute_sse) {
      error += coeff_sq;
    }
  }
  *eob_ptr = (uint16_t)eob;
  *satd_ptr = satd;
  if (compute_sse) {
    const int shift = 2 * (bd - 8);
    const int rounding = shift > 0 ? (1 << (shift - 1)) : 0;
    *dist_ptr = (error + rounding) >> shift;
    *sse_ptr = (sqcoeff + rounding) >> shift;
  } else {
    *dist_ptr = error;
    *sse_ptr = 0;
  }
}

void av2_highbd_quantize_fp_yrd_c(const tran_low_t *coeff_ptr,
                                  intptr_t n_coeffs, const int32_t *round_ptr,
                                  const int32_t *quant_ptr,
                                  const int32_t *dequant_ptr,
                                  const int16_t *iscan, int log_scale, int bd,
                                  uint16_t *eob_ptr, int *satd_ptr,
                                  int64_t *dist_ptr, int64_t *sse_ptr) {
  highbd_quantize_fp_yrd_c_impl(coeff_ptr, n_coeffs, round_ptr, quant_ptr,
                                dequant_ptr, iscan, log_scale, bd,
                                /*compute_sse=*/1, eob_ptr, satd_ptr, dist_ptr,
                                sse_ptr);
}

// 8-bit residual inputs (src_diff in [-255, 255]) only.
void av2_highbd_hadamard_8x8_quantize_fp_yrd_c(
    const int16_t *src_diff, ptrdiff_t src_stride, const int32_t *round_ptr,
    const int32_t *quant_ptr, const int32_t *dequant_ptr, const int16_t *iscan,
    int compute_sse, uint16_t *eob_ptr, int *satd_ptr, int64_t *dist_ptr,
    int64_t *sse_ptr) {
  DECLARE_ALIGNED(32, tran_low_t, coeff_buf[64]);
  avm_highbd_hadamard_8x8_c(src_diff, src_stride, coeff_buf);
  highbd_quantize_fp_yrd_c_impl(
      coeff_buf, 64, round_ptr, quant_ptr, dequant_ptr, iscan, /*log_scale=*/0,
      /*bd=*/8, compute_sse, eob_ptr, satd_ptr, dist_ptr, sse_ptr);
}

// 8-bit residual inputs (src_diff in [-255, 255]) only.
void av2_highbd_hadamard_16x16_quantize_fp_yrd_c(
    const int16_t *src_diff, ptrdiff_t src_stride, const int32_t *round_ptr,
    const int32_t *quant_ptr, const int32_t *dequant_ptr, const int16_t *iscan,
    uint16_t *eob_ptr, int *satd_ptr, int64_t *dist_ptr, int64_t *sse_ptr) {
  DECLARE_ALIGNED(32, tran_low_t, coeff_buf[256]);
  avm_highbd_hadamard_16x16_c(src_diff, src_stride, coeff_buf);
  highbd_quantize_fp_yrd_c_impl(coeff_buf, 256, round_ptr, quant_ptr,
                                dequant_ptr, iscan, /*log_scale=*/0, /*bd=*/8,
                                /*compute_sse=*/1, eob_ptr, satd_ptr, dist_ptr,
                                sse_ptr);
}

static void invert_quant(int32_t *quant, int32_t *shift, int d) {
  const uint32_t t = (uint32_t)d;
  const int l = 31 - __builtin_clz(t | 1u);
  // Alternative with uint64_t:
  // const int m2 = (int)(1 + ((uint64_t)1 << (16 + l)) / d);
  const int lcap = AVMMIN(l, 15);
  const int m = (int)(1 + (1U << (16 + lcap)) / (d >> (l - lcap)));

  *quant = (int32_t)(m - (1 << 16));
  *shift = 1 << (16 - l + QUANT_TABLE_BITS);
}

static int get_qzbin_factor(int q, int base_y_dc_delta_q,
                            avm_bit_depth_t bit_depth) {
  const int quant = av2_dc_quant_QTX(q, 0, base_y_dc_delta_q, bit_depth);
  switch (bit_depth) {
    case AVM_BITS_8:
      return q == 0 ? 64 : (quant < (148 << QUANT_TABLE_BITS) ? 84 : 80);
    case AVM_BITS_10:
      return q == 0 ? 64 : (quant < (592 << QUANT_TABLE_BITS) ? 84 : 80);
    case AVM_BITS_12:
      return q == 0 ? 64 : (quant < (2368 << QUANT_TABLE_BITS) ? 84 : 80);

    default:
      assert(0 && "bit_depth should be AVM_BITS_8, AVM_BITS_10 or AVM_BITS_12");
      return -1;
  }
}

typedef struct QuantYKey {
  int bit_depth;
  int base_y_dc_delta_q;
  int y_dc_delta_q;
} QuantYKey;

typedef struct QuantUVKey {
  int bit_depth;
  int base_y_dc_delta_q;
  int base_uv_dc_delta_q;
  int base_uv_ac_delta_q;
  int dc_delta_q;
  int ac_delta_q;
} QuantUVKey;

typedef struct QuantBuildCache {
  const QUANTS *quants;
  const Dequants *deq;
  int have_y, have_u, have_v;
  QuantYKey y;
  QuantUVKey u;
  QuantUVKey v;
} QuantBuildCache;

static INLINE int quant_y_key_eq(const QuantYKey *a, const QuantYKey *b) {
  return a->bit_depth == b->bit_depth &&
         a->base_y_dc_delta_q == b->base_y_dc_delta_q &&
         a->y_dc_delta_q == b->y_dc_delta_q;
}

static INLINE int quant_uv_key_eq(const QuantUVKey *a, const QuantUVKey *b) {
  return a->bit_depth == b->bit_depth &&
         a->base_y_dc_delta_q == b->base_y_dc_delta_q &&
         a->base_uv_dc_delta_q == b->base_uv_dc_delta_q &&
         a->base_uv_ac_delta_q == b->base_uv_ac_delta_q &&
         a->dc_delta_q == b->dc_delta_q && a->ac_delta_q == b->ac_delta_q;
}

static INLINE int quant_plane_entry_valid(const int32_t *quant_fp0,
                                          const int32_t *dequant0,
                                          int dc_delta_q,
                                          int base_dc_delta_q,
                                          avm_bit_depth_t bit_depth) {
  const int dc = av2_dc_quant_QTX(0, dc_delta_q, base_dc_delta_q, bit_depth);
  const int fp = (1 << (16 + QUANT_FP_BITS + QUANT_TABLE_BITS)) / dc;
  return dequant0[0] == dc && quant_fp0[0] == fp;
}

void av2_build_quantizer(avm_bit_depth_t bit_depth, int y_dc_delta_q,
                         int u_dc_delta_q, int u_ac_delta_q, int v_dc_delta_q,
                         int v_ac_delta_q, int base_y_dc_delta_q,
                         int base_uv_dc_delta_q, int base_uv_ac_delta_q,
                         QUANTS *const quants, Dequants *const deq) {
  int i, q, quant_QTX;
  const QuantYKey y_key = { (int)bit_depth, base_y_dc_delta_q, y_dc_delta_q };
  const QuantUVKey u_key = { (int)bit_depth, base_y_dc_delta_q,
                             base_uv_dc_delta_q, base_uv_ac_delta_q,
                             u_dc_delta_q, u_ac_delta_q };
  const QuantUVKey v_key = { (int)bit_depth, base_y_dc_delta_q,
                             base_uv_dc_delta_q, base_uv_ac_delta_q,
                             v_dc_delta_q, v_ac_delta_q };
  static _Thread_local QuantBuildCache cache;
  int do_y = 1, do_u = 1, do_v = 1;
  if (cache.quants == quants && cache.deq == deq) {
    if (cache.have_y && quant_y_key_eq(&cache.y, &y_key) &&
        quant_plane_entry_valid(quants->y_quant_fp[0], deq->y_dequant_QTX[0],
                                y_dc_delta_q, base_y_dc_delta_q, bit_depth)) {
      do_y = 0;
    }
    if (cache.have_u && quant_uv_key_eq(&cache.u, &u_key) &&
        quant_plane_entry_valid(quants->u_quant_fp[0], deq->u_dequant_QTX[0],
                                u_dc_delta_q, base_uv_dc_delta_q, bit_depth)) {
      do_u = 0;
    }
    // V also reads the replicated U quant lanes, so it is only clean when U is.
    if (!do_u && cache.have_v && quant_uv_key_eq(&cache.v, &v_key) &&
        quant_plane_entry_valid(quants->v_quant_fp[0], deq->v_dequant_QTX[0],
                                v_dc_delta_q, base_uv_dc_delta_q, bit_depth)) {
      do_v = 0;
    }
  } else {
    cache.quants = quants;
    cache.deq = deq;
    cache.have_y = cache.have_u = cache.have_v = 0;
  }
  if (!do_y && !do_u && !do_v) return;

  int qindex_range = (bit_depth == AVM_BITS_8    ? QINDEX_RANGE_8_BITS
                      : bit_depth == AVM_BITS_10 ? QINDEX_RANGE_10_BITS
                                                 : QINDEX_RANGE);
  const int share_uv = u_dc_delta_q == v_dc_delta_q &&
                       u_ac_delta_q == v_ac_delta_q;

  for (q = 0; q < qindex_range; q++) {
    const int qrounding_factor = q == 0 ? 64 : 48;
    const int qzbin_factor = get_qzbin_factor(q, base_y_dc_delta_q, bit_depth);
    for (i = 0; i < 2; ++i) {
      int qrounding_factor_fp = 64;
      if (do_y) {
        // y quantizer with TX scale
        quant_QTX = i == 0
                        ? av2_dc_quant_QTX(q, y_dc_delta_q, base_y_dc_delta_q,
                                           bit_depth)
                        : av2_ac_quant_QTX(q, 0, 0, bit_depth);
        invert_quant(&quants->y_quant[q][i], &quants->y_quant_shift[q][i],
                     quant_QTX);
        quants->y_quant_fp[q][i] =
            (1 << (16 + QUANT_FP_BITS + QUANT_TABLE_BITS)) / quant_QTX;
        quants->y_round_fp[q][i] =
            (qrounding_factor_fp * quant_QTX) >> (7 + QUANT_TABLE_BITS);
        quants->y_zbin[q][i] = ROUND_POWER_OF_TWO(qzbin_factor * quant_QTX,
                                                  (7 + QUANT_TABLE_BITS));
        quants->y_round[q][i] =
            (qrounding_factor * quant_QTX) >> (7 + QUANT_TABLE_BITS);
        deq->y_dequant_QTX[q][i] = quant_QTX;
      }

      if (do_u) {
        // u quantizer with TX scale
        quant_QTX =
            i == 0 ? av2_dc_quant_QTX(q, u_dc_delta_q, base_uv_dc_delta_q,
                                      bit_depth)
                   : av2_ac_quant_QTX(q, u_ac_delta_q, base_uv_ac_delta_q,
                                      bit_depth);
        invert_quant(&quants->u_quant[q][i], &quants->u_quant_shift[q][i],
                     quant_QTX);
        quants->u_quant_fp[q][i] =
            (1 << (16 + QUANT_FP_BITS + QUANT_TABLE_BITS)) / quant_QTX;
        quants->u_round_fp[q][i] =
            (qrounding_factor_fp * quant_QTX) >> (7 + QUANT_TABLE_BITS);
        quants->u_zbin[q][i] = ROUND_POWER_OF_TWO(qzbin_factor * quant_QTX,
                                                  (7 + QUANT_TABLE_BITS));
        quants->u_round[q][i] =
            (qrounding_factor * quant_QTX) >> (7 + QUANT_TABLE_BITS);
        deq->u_dequant_QTX[q][i] = quant_QTX;
      }

      if (do_v) {
        if (share_uv) {
          // Identical chroma delta tuples produce the same quantizer values:
          // replicate the U row into V without repeating reciprocal setup.
          quants->v_quant[q][i] = quants->u_quant[q][i];
          quants->v_quant_shift[q][i] = quants->u_quant_shift[q][i];
          quants->v_quant_fp[q][i] = quants->u_quant_fp[q][i];
          quants->v_round_fp[q][i] = quants->u_round_fp[q][i];
          quants->v_zbin[q][i] = quants->u_zbin[q][i];
          quants->v_round[q][i] = quants->u_round[q][i];
          deq->v_dequant_QTX[q][i] = deq->u_dequant_QTX[q][i];
        } else {
          // v quantizer with TX scale
          quant_QTX =
              i == 0 ? av2_dc_quant_QTX(q, v_dc_delta_q, base_uv_dc_delta_q,
                                        bit_depth)
                     : av2_ac_quant_QTX(q, v_ac_delta_q, base_uv_ac_delta_q,
                                        bit_depth);
          invert_quant(&quants->v_quant[q][i], &quants->v_quant_shift[q][i],
                       quant_QTX);
          quants->v_quant_fp[q][i] =
              (1 << (16 + QUANT_FP_BITS + QUANT_TABLE_BITS)) / quant_QTX;
          quants->v_round_fp[q][i] =
              (qrounding_factor_fp * quant_QTX) >> (7 + QUANT_TABLE_BITS);
          quants->v_zbin[q][i] = ROUND_POWER_OF_TWO(qzbin_factor * quant_QTX,
                                                    (7 + QUANT_TABLE_BITS));
          quants->v_round[q][i] =
              (qrounding_factor * quant_QTX) >> (7 + QUANT_TABLE_BITS);
          deq->v_dequant_QTX[q][i] = quant_QTX;
        }
      }
    }

    for (i = 2; i < 8; i++) {  // 8: SIMD width
      if (do_y) {
        quants->y_quant[q][i] = quants->y_quant[q][1];
        quants->y_quant_fp[q][i] = quants->y_quant_fp[q][1];
        quants->y_round_fp[q][i] = quants->y_round_fp[q][1];
        quants->y_quant_shift[q][i] = quants->y_quant_shift[q][1];
        quants->y_zbin[q][i] = quants->y_zbin[q][1];
        quants->y_round[q][i] = quants->y_round[q][1];
        deq->y_dequant_QTX[q][i] = deq->y_dequant_QTX[q][1];
      }
      if (do_u) {
        quants->u_quant[q][i] = quants->u_quant[q][1];
        quants->u_quant_fp[q][i] = quants->u_quant_fp[q][1];
        quants->u_round_fp[q][i] = quants->u_round_fp[q][1];
        quants->u_quant_shift[q][i] = quants->u_quant_shift[q][1];
        quants->u_zbin[q][i] = quants->u_zbin[q][1];
        quants->u_round[q][i] = quants->u_round[q][1];
        deq->u_dequant_QTX[q][i] = deq->u_dequant_QTX[q][1];
      }
      if (do_v) {
        quants->v_quant[q][i] = quants->u_quant[q][1];
        quants->v_quant_fp[q][i] = quants->v_quant_fp[q][1];
        quants->v_round_fp[q][i] = quants->v_round_fp[q][1];
        quants->v_quant_shift[q][i] = quants->v_quant_shift[q][1];
        quants->v_zbin[q][i] = quants->v_zbin[q][1];
        quants->v_round[q][i] = quants->v_round[q][1];
        deq->v_dequant_QTX[q][i] = deq->v_dequant_QTX[q][1];
      }
    }
  }
  if (do_y) {
    cache.y = y_key;
    cache.have_y = 1;
  }
  if (do_u) {
    cache.u = u_key;
    cache.have_u = 1;
  }
  if (do_v) {
    cache.v = v_key;
    cache.have_v = 1;
  }
}

void av2_init_quantizer(SequenceHeader *seq_params,
                        EncQuantDequantParams *const enc_quant_dequant_params,
                        const AV2_COMMON *const cm) {
  const CommonQuantParams *quant_params = &cm->quant_params;
  QUANTS *const quants = &enc_quant_dequant_params->quants;
  Dequants *const dequants = &enc_quant_dequant_params->dequants;
  av2_build_quantizer(seq_params->bit_depth, quant_params->y_dc_delta_q,
                      quant_params->u_dc_delta_q, quant_params->u_ac_delta_q,
                      quant_params->v_dc_delta_q, quant_params->v_ac_delta_q,
                      seq_params->base_y_dc_delta_q,
                      seq_params->base_uv_dc_delta_q,
                      seq_params->base_uv_ac_delta_q, quants, dequants);
}

static INLINE int plane_qmatrices_bound(const MACROBLOCKD_PLANE *const pd,
                                        int segment_id, int plane,
                                        const CommonQuantParams *quant_params,
                                        int use_qmatrix, int qm_index) {
  if (!use_qmatrix) {
    return pd->seg_qmatrix[segment_id][TX_4X4] == NULL &&
           pd->seg_qmatrix[segment_id][TX_16X16] == NULL &&
           pd->seg_iqmatrix[segment_id][TX_4X4] == NULL &&
           pd->seg_iqmatrix[segment_id][TX_16X16] == NULL;
  }
  const int qm_values = plane == 0   ? quant_params->qm_y[qm_index]
                        : plane == 1 ? quant_params->qm_u[qm_index]
                                     : quant_params->qm_v[qm_index];
  const int qm_values0 = plane == 0   ? quant_params->qm_y[0]
                         : plane == 1 ? quant_params->qm_u[0]
                                      : quant_params->qm_v[0];
  return pd->seg_qmatrix[segment_id][TX_4X4] ==
             quant_params->gqmatrix[qm_values][plane][TX_4X4] &&
         pd->seg_qmatrix[segment_id][TX_16X16] ==
             quant_params->gqmatrix[qm_values0][plane][TX_16X16] &&
         pd->seg_iqmatrix[segment_id][TX_4X4] ==
             quant_params->giqmatrix[qm_values][plane][TX_4X4] &&
         pd->seg_iqmatrix[segment_id][TX_16X16] ==
             quant_params->giqmatrix[qm_values0][plane][TX_16X16];
}

static INLINE void bind_plane_qmatrices(MACROBLOCKD_PLANE *const pd,
                                        int segment_id, int plane,
                                        const CommonQuantParams *quant_params,
                                        int use_qmatrix, int qm_index) {
  if (plane_qmatrices_bound(pd, segment_id, plane, quant_params, use_qmatrix,
                            qm_index)) {
    return;
  }
  if (!use_qmatrix) {
    // Inactive quantization matrices bind the default neutral view (NULL) for
    // every transform size without consulting the matrix level tables.
    for (int j = 0; j < TX_SIZES_ALL; ++j) {
      pd->seg_qmatrix[segment_id][j] = NULL;
      pd->seg_iqmatrix[segment_id][j] = NULL;
    }
    return;
  }
  const int qm_values = plane == 0   ? quant_params->qm_y[qm_index]
                        : plane == 1 ? quant_params->qm_u[qm_index]
                                     : quant_params->qm_v[qm_index];
  const int qm_values0 = plane == 0   ? quant_params->qm_y[0]
                         : plane == 1 ? quant_params->qm_u[0]
                                      : quant_params->qm_v[0];
  for (int j = 0; j < TX_SIZES_ALL; ++j) {
    const int level =
        (j > TX_8X8 && j != TX_4X8 && j != TX_8X4) ? qm_values0 : qm_values;
    pd->seg_qmatrix[segment_id][j] = quant_params->gqmatrix[level][plane][j];
    pd->seg_iqmatrix[segment_id][j] = quant_params->giqmatrix[level][plane][j];
  }
}

void av2_init_plane_quantizers(const AV2_COMP *cpi, MACROBLOCK *x,
                               int segment_id) {
  const AV2_COMMON *const cm = &cpi->common;
  const CommonQuantParams *const quant_params = &cm->quant_params;
  MACROBLOCKD *const xd = &x->e_mbd;
  const QUANTS *const quants = &cpi->enc_quant_dequant_params.quants;
  const Dequants *const dequants = &cpi->enc_quant_dequant_params.dequants;

  int current_qindex = AVMMAX(
      0, AVMMIN(cm->seq_params.bit_depth == AVM_BITS_8 ? QINDEX_RANGE_8_BITS - 1
                : cm->seq_params.bit_depth == AVM_BITS_10
                    ? QINDEX_RANGE_10_BITS - 1
                    : QINDEX_RANGE - 1,
                cm->delta_q_info.delta_q_present_flag
                    ? quant_params->base_qindex + x->delta_qindex
                    : quant_params->base_qindex));

  x->qindex_without_seg_delta = current_qindex;
  const int qindex = av2_get_qindex(&cm->seg, segment_id, current_qindex,
                                    cm->seq_params.bit_depth);

  const int rdmult =
      av2_compute_rd_mult(cpi, qindex + quant_params->y_dc_delta_q);
  const int use_qmatrix = av2_use_qmatrix(quant_params, xd, segment_id);

  const int qm_index = quant_params->qm_index[segment_id];
  const int quant_ptrs_bound =
      x->plane[0].quant_fp_QTX == quants->y_quant_fp[qindex] &&
      x->plane[1].quant_fp_QTX == quants->u_quant_fp[qindex] &&
      x->plane[2].quant_fp_QTX == quants->v_quant_fp[qindex] &&
      x->plane[0].dequant_QTX == dequants->y_dequant_QTX[qindex] &&
      x->plane[1].dequant_QTX == dequants->u_dequant_QTX[qindex] &&
      x->plane[2].dequant_QTX == dequants->v_dequant_QTX[qindex];
  if (!quant_ptrs_bound) {
    // Y
    x->plane[0].quant_QTX = quants->y_quant[qindex];
    x->plane[0].quant_fp_QTX = quants->y_quant_fp[qindex];
    x->plane[0].round_fp_QTX = quants->y_round_fp[qindex];
    x->plane[0].quant_shift_QTX = quants->y_quant_shift[qindex];
    x->plane[0].zbin_QTX = quants->y_zbin[qindex];
    x->plane[0].round_QTX = quants->y_round[qindex];
    x->plane[0].dequant_QTX = dequants->y_dequant_QTX[qindex];
    // U
    x->plane[1].quant_QTX = quants->u_quant[qindex];
    x->plane[1].quant_fp_QTX = quants->u_quant_fp[qindex];
    x->plane[1].round_fp_QTX = quants->u_round_fp[qindex];
    x->plane[1].quant_shift_QTX = quants->u_quant_shift[qindex];
    x->plane[1].zbin_QTX = quants->u_zbin[qindex];
    x->plane[1].round_QTX = quants->u_round[qindex];
    x->plane[1].dequant_QTX = dequants->u_dequant_QTX[qindex];
    // V
    x->plane[2].quant_QTX = quants->v_quant[qindex];
    x->plane[2].quant_fp_QTX = quants->v_quant_fp[qindex];
    x->plane[2].round_fp_QTX = quants->v_round_fp[qindex];
    x->plane[2].quant_shift_QTX = quants->v_quant_shift[qindex];
    x->plane[2].zbin_QTX = quants->v_zbin[qindex];
    x->plane[2].round_QTX = quants->v_round[qindex];
    x->plane[2].dequant_QTX = dequants->v_dequant_QTX[qindex];
  }
  bind_plane_qmatrices(&xd->plane[0], segment_id, 0, quant_params, use_qmatrix,
                       qm_index);
  bind_plane_qmatrices(&xd->plane[1], segment_id, 1, quant_params, use_qmatrix,
                       qm_index);
  bind_plane_qmatrices(&xd->plane[2], segment_id, 2, quant_params, use_qmatrix,
                       qm_index);
  x->seg_skip_block = segfeature_active(&cm->seg, segment_id, SEG_LVL_SKIP);
  x->qindex = qindex;
  get_qindex_with_offsets(cm, x->qindex, xd->mi[0]->final_qindex_dc,
                          xd->mi[0]->final_qindex_ac);

  MvCosts *mv_costs = &x->mv_costs;
  av2_set_error_per_bit(mv_costs, rdmult);
  av2_set_sad_per_bit(cpi, mv_costs, qindex);
}

void av2_frame_init_quantizer(AV2_COMP *cpi) {
  MACROBLOCK *const x = &cpi->td.mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  av2_init_plane_quantizers(cpi, x, xd->mi[0]->segment_id);
}

void set_frame_dc_delta_q(const AV2_COMMON *const cm, int *y_dc_delta_q,
                          int enable_chroma_deltaq, int *u_dc_delta_q,
                          int *v_dc_delta_q, int *u_ac_delta_q,
                          int *v_ac_delta_q) {
  (void)cm;
  (void)enable_chroma_deltaq;
  *y_dc_delta_q = 0;
  *u_dc_delta_q = 0;
  *v_dc_delta_q = 0;
  *u_ac_delta_q = 0;
  *v_ac_delta_q = 0;
}

// A version of set_qm_params() used when the
// AV2E_SET_FRAME_MULTI_QMATRIX_UNIT_TEST codec control is set to a nonzero
// value. Only used in quantization matrix unit test.
static void set_qm_test_params(AV2_COMMON *const cm,
                               CommonQuantParams *const quant_params,
                               int min_qmlevel, int max_qmlevel,
                               uint8_t pic_qm_num) {
  // Test qm_y/u/v
  const int qm_range = max_qmlevel + 1 - min_qmlevel;

  // Set pic_qm_num, as provided by the caller
  assert(pic_qm_num > 0);
  quant_params->pic_qm_num = pic_qm_num;

  quant_params->qm_index_bits = avm_ceil_log2(quant_params->pic_qm_num);
  const int num_planes = av2_num_planes(cm);
  for (uint8_t i = 0; i < quant_params->pic_qm_num; i++) {
    quant_params->qm_y[i] = min_qmlevel + rand() % qm_range;
    if (num_planes > 1) {
      const int qm_uv_same_as_y = rand() % 2;
      if (qm_uv_same_as_y) {
        quant_params->qm_u[i] = quant_params->qm_y[i];
        quant_params->qm_v[i] = quant_params->qm_y[i];
      } else {
        quant_params->qm_u[i] = min_qmlevel + rand() % qm_range;
        quant_params->qm_v[i] = cm->seq_params.separate_uv_delta_q
                                    ? min_qmlevel + rand() % qm_range
                                    : quant_params->qm_u[i];
      }
    }
  }

#if CONFIG_QM_DEBUG
  printf("[DEBUG] pic_qm_num=%d\n", quant_params->pic_qm_num);
  for (int i = 0; i < quant_params->pic_qm_num; i++) {
    if (num_planes > 1) {
      printf("[DEBUG] qm_y/u/v[%d]=(%d,%d,%d)\n", i, quant_params->qm_y[i],
             quant_params->qm_u[i], quant_params->qm_v[i]);
    } else {
      printf("[DEBUG] qm_y[%d]=(%d)\n", i, quant_params->qm_y[i]);
    }
  }
#endif

  /* Test qm_index */
  const int max_segments = cm->seg.enabled ? MAX_SEGMENTS : 1;
  if (max_segments == 1) {
    quant_params->qm_index[0] = 0;
  } else {
    for (int i = 0; i < max_segments; i++) {
      quant_params->qm_index[i] = rand() % quant_params->pic_qm_num;
    }
#if CONFIG_QM_DEBUG
    printf("[DEBUG] max_segments=%d\n", max_segments);
    for (int i = 0; i < max_segments; i++) {
      printf("[DEBUG] qm_index[%d]=%d\n", i, quant_params->qm_index[i]);
    }
#endif
  }
}

// Sets qm_y[i], qm_u[i], and qm_v[i] in quant_params.
// Note: This function is not fully implemented if quant_params->pic_qm_num > 1.
// In that case, this function simply sets qm_y[i] to the same value for all i.
// Similarly for qm_u[i], and qm_v[i].
// TODO(wtc): No need to set qm_u[i], and qm_v[i] if monochrome.
static void set_qm_params(AV2_COMMON *const cm,
                          CommonQuantParams *const quant_params,
                          int min_qmlevel, int max_qmlevel) {
  int qm_y = avm_get_qmlevel(quant_params->base_qindex, min_qmlevel,
                             max_qmlevel, cm->seq_params.bit_depth);
  int qm_u =
      avm_get_qmlevel(quant_params->base_qindex + quant_params->u_ac_delta_q,
                      min_qmlevel, max_qmlevel, cm->seq_params.bit_depth);

  int qm_v = qm_u;
  if (cm->seq_params.separate_uv_delta_q) {
    qm_v =
        avm_get_qmlevel(quant_params->base_qindex + quant_params->v_ac_delta_q,
                        min_qmlevel, max_qmlevel, cm->seq_params.bit_depth);
  }

  quant_params->pic_qm_num = 1;
  quant_params->qm_index_bits = 0;
  for (int i = 0; i < quant_params->pic_qm_num; i++) {
    quant_params->qm_y[i] = qm_y;
    quant_params->qm_u[i] = qm_u;
    quant_params->qm_v[i] = qm_v;
  }
}

static void set_rtc_bru_inactive_frame_quantizer(AV2_COMMON *const cm,
                                                 int enable_chroma_deltaq) {
  CommonQuantParams *const quant_params = &cm->quant_params;
  const RefCntBuffer *const bru_ref_buf =
      get_ref_frame_buf(cm, cm->bru.update_ref_idx);
  if (bru_ref_buf != NULL) {
    quant_params->base_qindex = bru_ref_buf->base_qindex;
    quant_params->u_ac_delta_q =
        (av2_num_planes(cm) > 1) ? bru_ref_buf->u_ac_delta_q : 0;
    quant_params->v_ac_delta_q =
        (av2_num_planes(cm) > 1) ? bru_ref_buf->v_ac_delta_q : 0;
  }
  int dummy_u_ac = 0, dummy_v_ac = 0;
  set_frame_dc_delta_q(cm, &quant_params->y_dc_delta_q, enable_chroma_deltaq,
                       &quant_params->u_dc_delta_q, &quant_params->v_dc_delta_q,
                       &dummy_u_ac, &dummy_v_ac);
  cm->cur_frame->base_qindex = quant_params->base_qindex;
  cm->cur_frame->u_ac_delta_q = quant_params->u_ac_delta_q;
  cm->cur_frame->v_ac_delta_q = quant_params->v_ac_delta_q;
}

void av2_set_quantizer(AV2_COMP *const cpi, int min_qmlevel, int max_qmlevel,
                       int q, int enable_chroma_deltaq) {
  AV2_COMMON *const cm = &cpi->common;

  // quantizer has to be reinitialized with av2_init_quantizer() if any
  // delta_q changes.
  CommonQuantParams *quant_params = &cm->quant_params;

  if (cpi->sf.rt_sf.rtc_enable_bru && cm->bru.enabled &&
      cm->bru.frame_inactive_flag) {
    set_rtc_bru_inactive_frame_quantizer(cm, enable_chroma_deltaq);
  } else {
    if (cpi->sf.rt_sf.rtc_enable_bru &&
        !is_lossless_requested(&cpi->oxcf.rc_cfg)) {
      assert(cm->seq_params.enable_bru);
      q = AVMMAX(q, 1);
    }
    quant_params->base_qindex =
        AVMMAX(cm->delta_q_info.delta_q_present_flag, q);
    cm->cur_frame->base_qindex = quant_params->base_qindex;
    set_frame_dc_delta_q(
        cm, &quant_params->y_dc_delta_q, enable_chroma_deltaq,
        &quant_params->u_dc_delta_q, &quant_params->v_dc_delta_q,
        &quant_params->u_ac_delta_q, &quant_params->v_ac_delta_q);
    cm->cur_frame->u_ac_delta_q = quant_params->u_ac_delta_q;
    cm->cur_frame->v_ac_delta_q = quant_params->v_ac_delta_q;
  }
  if (cpi->oxcf.unit_test_cfg.frame_multi_qmatrix_unit_test == 0) {
    set_qm_params(cm, quant_params, min_qmlevel, max_qmlevel);
  } else {
    set_qm_test_params(cm, quant_params, min_qmlevel, max_qmlevel,
                       cpi->oxcf.unit_test_cfg.frame_multi_qmatrix_unit_test);
  }
}

// Table that converts 0-63 Q-range values passed in outside to the Qindex
// range used internally.
// clang-format off
static const int quantizer_to_qindex[] = {
  0,   4,   8,   12,  16,  20,  24,  28,  32,  36,  40,  44,  48,
  52,  56,  60,  64,  68,  72,  76,  80,  84,  88,  92,  96,  100,
  104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 144, 148, 152,
  156, 160, 164, 168, 172, 176, 180, 184, 188, 192, 196, 200, 204,
  208, 212, 216, 220, 224, 228, 232, 236, 240, 244, 249, 255,
};
// clang-format on

int av2_quantizer_to_qindex(int quantizer, avm_bit_depth_t bit_depth) {
  assert(quantizer <= 63);
  switch (bit_depth) {
    case AVM_BITS_8: return quantizer_to_qindex[quantizer];
    case AVM_BITS_10:
      return (quantizer_to_qindex[quantizer] +
              qindex_10b_offset[quantizer != 0]);
    case AVM_BITS_12:
      return (quantizer_to_qindex[quantizer] +
              qindex_12b_offset[quantizer != 0]);
    default:
      assert(0 && "bit_depth should be AVM_BITS_8, AVM_BITS_10 or AVM_BITS_12");
      return -1;
  }
}

int av2_qindex_to_quantizer(int qindex, avm_bit_depth_t bit_depth) {
  int quantizer;
  for (quantizer = 0; quantizer < 64; ++quantizer)

    if (av2_quantizer_to_qindex(quantizer, bit_depth) >= qindex)
      return quantizer;

  return 63;
}
