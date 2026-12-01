/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.
 * If the Alliance for Open Media Patent License 1.0 was not distributed with
 * this source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include <arm_neon.h>

#include "config/avm_config.h"

#include "av2/encoder/trellis_quant.h"

// Track the trellis state transitions and the next-diagonal neighbour
// statistics.  The scalar code processes the TCQ_MAX_STATES (= 8) states of
// each coefficient position in turn; the eight states fit exactly in one
// 64-bit NEON vector, so the same computation is done eight states at a time
// with byte table lookups.
static INLINE uint8x8_t map_state(uint8x8_t prev_st, uint8x8_t state) {
  // state values are 0..7 or -1 (new eob).  vtbl1_u8 returns 0 for indices
  // >= 8, and lanes whose input state is negative keep the -1 marker.
  const uint8x8_t mapped = vtbl1_u8(prev_st, state);
  const uint8x8_t is_neg = vcge_u8(state, vdup_n_u8(0x80));
  return vbsl_u8(is_neg, state, mapped);
}

void av2_update_nbr_diagonal_neon(struct tcq_ctx_t *tcq_ctx, int row, int col,
                                  int bwl) {
  const int diag = row + col;
  const int idx_start = col;
  const int idx_end = AVMMIN(diag + 1, 1 << bwl);
  const int idx0 = AVMMAX(idx_start - 2, 0);

  const int max1 = diag < 5 ? 5 : 3;
  const int max2 = diag < 6 ? 5 : 3;
  static const int8_t max_tbl[4] = { 0, 8, 6, 4 };
  const int base_max = max_tbl[AVMMIN(diag, 3)];

  static const uint8_t init_st[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
  const uint8x8_t states = vld1_u8(init_st);
  const uint8x8_t orig = vld1_u8((const uint8_t *)tcq_ctx->orig_st);

  const uint16x8_t one = vdupq_n_u16(1);
  const uint16x8_t six = vdupq_n_u16(6);
  const uint16x8_t max1_v = vdupq_n_u16(max1);
  const uint16x8_t max2_v = vdupq_n_u16(max2);
  const uint16x8_t base_max_v = vdupq_n_u16(base_max);

  uint8x8_t state0 = states;
  uint8x8_t state1 =
      map_state(vld1_u8((const uint8_t *)tcq_ctx->prev_st[idx0]), state0);

  for (int i = idx0; i < idx_end; i++) {
    const uint8x8_t state2 =
        map_state(vld1_u8((const uint8_t *)tcq_ctx->prev_st[i + 1]), state1);

    const uint8x8_t lev0 =
        vtbl1_u8(vld1_u8((const uint8_t *)tcq_ctx->lev_new[i]), state0);
    const uint8x8_t lev1 =
        vtbl1_u8(vld1_u8((const uint8_t *)tcq_ctx->lev_new[i + 1]), state1);
    const uint8x8_t lev2 =
        vtbl1_u8(vld1_u8((const uint8_t *)tcq_ctx->lev_new[i + 2]), state2);

    const uint8x8_t base8 =
        vtbl1_u8(vld1_u8((const uint8_t *)tcq_ctx->mag_base[i]), orig);
    const uint8x8_t mid8 =
        vtbl1_u8(vld1_u8((const uint8_t *)tcq_ctx->mag_mid[i]), orig);

    const uint16x8_t lev0_16 = vmovl_u8(lev0);
    const uint16x8_t lev1_16 = vmovl_u8(lev1);
    const uint16x8_t lev2_16 = vmovl_u8(lev2);

    uint16x8_t base = vmovl_u8(base8);
    const uint16x8_t base_sum2 =
        vaddq_u16(vminq_u16(lev0_16, max1_v), vminq_u16(lev1_16, max1_v));
    base = vshrq_n_u16(vaddq_u16(vaddq_u16(base, base_sum2), one), 1);
    base = vminq_u16(base, base_max_v);

    uint16x8_t mid = vmovl_u8(mid8);
    mid = vshrq_n_u16(vaddq_u16(vaddq_u16(mid, vaddq_u16(lev0_16, lev1_16)),
                                one),
                      1);
    mid = vminq_u16(mid, six);

    const uint16x8_t ctx = vaddq_u16(vshlq_n_u16(mid, 4), base);
    vst1_u8(tcq_ctx->ctx[i], vmovn_u16(ctx));

    const uint16x8_t base_sum3 =
        vaddq_u16(vaddq_u16(vminq_u16(lev0_16, max2_v),
                            vminq_u16(lev1_16, max2_v)),
                  vminq_u16(lev2_16, max2_v));
    vst1_u8(tcq_ctx->mag_base[i], vmovn_u16(base_sum3));
    vst1_u8(tcq_ctx->mag_mid[i], vmovn_u16(lev1_16));

    state0 = state1;
    state1 = state2;
  }

  vst1_u8((uint8_t *)tcq_ctx->orig_st, states);
}
