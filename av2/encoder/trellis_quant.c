/*
 * Copyright (c) 2024, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include "av2/encoder/trellis_quant.h"
#include "av2/encoder/encodetxb.h"
#include "avm_ports/mem.h"
#include "av2/common/blockd.h"
#include "av2/common/cost.h"
#include "av2/common/idct.h"
#include "av2/common/pred_common.h"
#include "av2/common/reconintra.h"
#include "av2/common/scan.h"
#include "av2/encoder/bitstream.h"
#include "av2/encoder/encodeframe.h"
#include "av2/encoder/rdopt.h"
#include "av2/encoder/tokenize.h"

#include <stdatomic.h>

#if HAVE_NEON
#include <arm_neon.h>
#endif

static AVM_FORCE_INLINE void init_tcq_decision(tcq_node_t *decision) {
  static const tcq_node_t def = { INT64_MAX >> 10, 0, -1, -2 };
  for (int state = 0; state < TCQ_N_STATES; state++) {
    memcpy(&decision[state], &def, sizeof(def));
  }
}

#if HAVE_NEON
#define TCQ_SENTINEL_RD ((int64_t)(INT64_MAX >> 10))

static AVM_FORCE_INLINE int64x2_t tcq_rdcost_zero_pair(int32x2_t rate,
                                                       uint32_t rdmult) {
  int64x2_t prod = vreinterpretq_s64_u64(
      vmull_u32(vreinterpret_u32_s32(rate), vdup_n_u32(rdmult)));
  prod = vaddq_s64(prod, vdupq_n_s64((int64_t)1 << (AV2_PROB_COST_SHIFT - 1)));
  return vshrq_n_s64(prod, AV2_PROB_COST_SHIFT);
}
#endif

// Initialize coeff neighbor magnitudes to zero before starting trellis
// optimization for a coeff block.
// Initialize previous state storage to identity mapping.
// As trellis decisions are made, magnitudes and
// state transitions will be updated.
static AVM_INLINE void init_tcq_ctx(struct tcq_ctx_t *tcq_ctx,
                                    const tcq_param_t *p, int si) {
  int blk_pos = p->scan[si];
  TX_SIZE tx_size = p->tx_size;
  const int bwl = get_txb_bwl(tx_size);
  const int row = blk_pos >> bwl;
  const int col = blk_pos - (row << bwl);

  int diag = AVMMIN(row + col, MAX_DIAG) + 2;
  // Only the active transform columns and the two-column neighbor halo can be
  // read; clamp tall/narrow blocks that would otherwise clear the full array.
  diag = AVMMIN(diag, (1 << bwl) + 2);
  int ctx_array_size = diag << TCQ_N_STATES_LOG;

  static const int8_t init_st[4][TCQ_MAX_STATES] = {
    { 0, 1, 2, 3, 4, 5, 6, 7 },
    { 0, 1, 2, 3, 4, 5, 6, 7 },
    { 0, 1, 2, 3, 4, 5, 6, 7 },
    { 0, 1, 2, 3, 4, 5, 6, 7 },
  };

  memset(&tcq_ctx->mag_base, 0, ctx_array_size);
  memset(&tcq_ctx->mag_mid, 0, ctx_array_size);
  memset(&tcq_ctx->ctx, 0, ctx_array_size);
  memset(&tcq_ctx->lev_new, 0, ctx_array_size);

  for (int i = 0; i < diag; i += 4) {
    const int rows = AVMMIN(4, diag - i);
    memcpy(tcq_ctx->prev_st[i], init_st,
           (size_t)rows * TCQ_MAX_STATES);
  }
}

static AVM_FORCE_INLINE int get_dqv(const int32_t *dequant, int coeff_idx,
                                    const qm_val_t *iqmatrix) {
  int dqv = dequant[!!coeff_idx];
  if (iqmatrix != NULL)
    dqv =
        ((iqmatrix[coeff_idx] * dqv) + (1 << (AVM_QM_BITS - 1))) >> AVM_QM_BITS;
  return dqv;
}

static AVM_FORCE_INLINE int64_t get_coeff_dist(tran_low_t tcoeff,
                                               tran_low_t dqcoeff, int shift) {
  const int64_t diff = (tcoeff - dqcoeff) * (1 << shift);
  const int64_t error = diff * diff;
  return error;
}

static INLINE int get_coeff_cost_eob(int ci, tran_low_t abs_qc, int sign,
                                     int coeff_ctx, int dc_sign_ctx,
                                     const LV_MAP_COEFF_COST *txb_costs,
                                     int bwl, TX_CLASS tx_class, int32_t t_sign,
                                     int plane) {
  int cost = 0;
  const int row = ci >> bwl;
  const int col = ci - (row << bwl);
  int limits = get_lf_limits(row, col, tx_class, plane);
  const int(*base_lf_eob_cost_ptr)[LF_BASE_SYMBOLS - 1] =
      plane > 0 ? txb_costs->base_lf_eob_cost_uv : txb_costs->base_lf_eob_cost;
  const int(*base_eob_cost_ptr)[3] =
      plane > 0 ? txb_costs->base_eob_cost_uv : txb_costs->base_eob_cost;

  cost += limits ? base_lf_eob_cost_ptr[coeff_ctx]
                                       [AVMMIN(abs_qc, LF_BASE_SYMBOLS - 1) - 1]
                 : base_eob_cost_ptr[coeff_ctx][AVMMIN(abs_qc, 3) - 1];
  if (abs_qc != 0) {
    const int dc_ph_group = 0;  // PH disabled
    const bool dc_2dtx = (ci == 0);
    const bool dc_hor = (col == 0) && tx_class == TX_CLASS_HORIZ;
    const bool dc_ver = (row == 0) && tx_class == TX_CLASS_VERT;
    if (dc_2dtx || dc_hor || dc_ver) {
      if (plane == AVM_PLANE_V)
        cost += txb_costs->v_dc_sign_cost[t_sign][dc_sign_ctx][sign];
      else
        cost += txb_costs->dc_sign_cost[dc_ph_group][dc_sign_ctx][sign];
    } else {
      cost += av2_cost_literal(1);
    }
    if (plane > 0) {
      if (limits) {
        if (abs_qc > LF_NUM_BASE_LEVELS) {
          cost += get_br_lf_cost_tcq_uv(abs_qc);
        }
      } else {
        if (abs_qc > NUM_BASE_LEVELS) {
          int br_ctx = 0; /* get_br_ctx_eob_chroma */
          cost += get_br_cost_tcq(abs_qc, txb_costs->lps_cost_uv[br_ctx]);
        }
      }
    } else {
      if (limits) {
        if (abs_qc > LF_NUM_BASE_LEVELS) {
          int br_ctx = get_br_ctx_lf_eob(ci, tx_class);
          cost += get_br_lf_cost_tcq(abs_qc, txb_costs->lps_lf_cost[br_ctx]);
        }
      } else {
        if (abs_qc > NUM_BASE_LEVELS) {
          int br_ctx = 0; /* get_br_ctx_eob */
          cost += get_br_cost_tcq(abs_qc, txb_costs->lps_cost[br_ctx]);
        }
      }
    }
  }
  return cost;
}

static INLINE int get_coeff_cost_def(tran_low_t abs_qc, int coeff_ctx,
                                     int diag_ctx, int plane,
                                     const LV_MAP_COEFF_COST *txb_costs,
                                     int q_i, int t_sign, int sign) {
  (void)t_sign;
  (void)sign;
  int base_ctx = get_base_diag_ctx(diag_ctx) + get_base_ctx(coeff_ctx);
  int mid_ctx = get_mid_ctx(coeff_ctx);

  const int(*base_cost_ptr)[TCQ_CTXS][8] = txb_costs->base_cost;
  const int(*base_cost_uv_ptr)[8] = txb_costs->base_cost_uv;
  int cost = plane > 0 ? base_cost_uv_ptr[base_ctx][AVMMIN(abs_qc, 3)]
                       : base_cost_ptr[base_ctx][q_i][AVMMIN(abs_qc, 3)];

  if (abs_qc != 0) {
    cost += av2_cost_literal(1);
    if (abs_qc > NUM_BASE_LEVELS) {
      if (plane == 0) {
        cost += get_br_cost_tcq(abs_qc, txb_costs->lps_cost[mid_ctx]);
      } else {
        cost += get_br_cost_tcq(abs_qc, txb_costs->lps_cost_uv[mid_ctx]);
      }
    }
  }
  return cost;
}

static INLINE int get_coeff_cost_general(int ci, tran_low_t abs_qc, int sign,
                                         int coeff_ctx, int mid_ctx,
                                         int dc_sign_ctx,
                                         const LV_MAP_COEFF_COST *txb_costs,
                                         int bwl, TX_CLASS tx_class,
                                         const int32_t *tmp_sign, int plane,
                                         int limits, int q_i) {
  int cost = 0;
  const int(*base_lf_cost_ptr)[TCQ_CTXS][LF_BASE_SYMBOLS * 2] =
      txb_costs->base_lf_cost;
  const int(*base_lf_cost_uv_ptr)[LF_BASE_SYMBOLS * 2] =
      txb_costs->base_lf_cost_uv;
  int base_lf_cost =
      plane > 0
          ? base_lf_cost_uv_ptr[coeff_ctx][AVMMIN(abs_qc, LF_BASE_SYMBOLS - 1)]
          : base_lf_cost_ptr[coeff_ctx][q_i]
                            [AVMMIN(abs_qc, LF_BASE_SYMBOLS - 1)];

  const int(*base_cost_ptr)[TCQ_CTXS][8] = txb_costs->base_cost;
  const int(*base_cost_uv_ptr)[8] = txb_costs->base_cost_uv;
  int base_cost = plane > 0 ? base_cost_uv_ptr[coeff_ctx][AVMMIN(abs_qc, 3)]
                            : base_cost_ptr[coeff_ctx][q_i][AVMMIN(abs_qc, 3)];

  cost += limits ? base_lf_cost : base_cost;

  if (abs_qc != 0) {
    const int dc_ph_group = 0;  // PH disabled
    const int row = ci >> bwl;
    const int col = ci - (row << bwl);
    const bool dc_2dtx = (ci == 0);
    const bool dc_hor = (col == 0) && tx_class == TX_CLASS_HORIZ;
    const bool dc_ver = (row == 0) && tx_class == TX_CLASS_VERT;
    if (limits && (dc_2dtx || dc_hor || dc_ver)) {
      if (plane == AVM_PLANE_V)
        cost += txb_costs->v_dc_sign_cost[tmp_sign[ci]][dc_sign_ctx][sign];
      else
        cost += txb_costs->dc_sign_cost[dc_ph_group][dc_sign_ctx][sign];
    } else {
      cost += av2_cost_literal(1);
    }
    if (plane > 0) {
      if (limits) {
        if (abs_qc > LF_NUM_BASE_LEVELS) {
          cost += get_br_lf_cost_tcq_uv(abs_qc);
        }
      } else {
        if (abs_qc > NUM_BASE_LEVELS) {
          cost += get_br_cost_tcq(abs_qc, txb_costs->lps_cost_uv[mid_ctx]);
        }
      }
    } else {
      if (limits) {
        if (abs_qc > LF_NUM_BASE_LEVELS) {
          cost += get_br_lf_cost_tcq(abs_qc, txb_costs->lps_lf_cost[mid_ctx]);
        }
      } else {
        if (abs_qc > NUM_BASE_LEVELS) {
          cost += get_br_cost_tcq(abs_qc, txb_costs->lps_cost[mid_ctx]);
        }
      }
    }
  }
  return cost;
}

// Compare and update nodes info for current position, only used by pos eob - 1
static void update_node_eob(int64_t rdCost, int64_t distA, int64_t distB,
                            int64_t rdmult, int rateA, int rateB,
                            tran_low_t absA, tran_low_t absB, int limits,
                            int prev_rate, int prev_state,
                            tcq_node_t *decision_0, tcq_node_t *decision_1) {
  (void)limits;
  int parityA = 0;
  int parityB = 1;
  assert(parityA == tcq_parity(absA));
  assert(parityB == tcq_parity(absB));
  int64_t costA = rdCost + RDCOST(rdmult, rateA, distA);
  int64_t costB = rdCost + RDCOST(rdmult, rateB, distB);
  rateA += prev_rate;
  rateB += prev_rate;
  if (parityA) {
    if (costA < decision_1->rdCost) {
      decision_1->rdCost = costA;
      decision_1->rate = rateA;
      decision_1->prevId = prev_state;
      decision_1->absLevel = absA;
    }
  } else {
    if (costA < decision_0->rdCost) {
      decision_0->rdCost = costA;
      decision_0->rate = rateA;
      decision_0->prevId = prev_state;
      decision_0->absLevel = absA;
    }
  }

  if (parityB) {
    if (costB < decision_1->rdCost) {
      decision_1->rdCost = costB;
      decision_1->rate = rateB;
      decision_1->prevId = prev_state;
      decision_1->absLevel = absB;
    }
  } else {
    if (costB < decision_0->rdCost) {
      decision_0->rdCost = costB;
      decision_0->rate = rateB;
      decision_0->prevId = prev_state;
      decision_0->absLevel = absB;
    }
  }
}

// Compare and update nodes info for current position
static void update_node_general(int64_t costA, int64_t costB, int64_t cost_zero,
                                int rateA, int rateB, int rate_zero,
                                tran_low_t absA, tran_low_t absB, int limits,
                                int prev_rate, int prev_state,
                                tcq_node_t *decision_0,
                                tcq_node_t *decision_1) {
  assert(tcq_parity(absA) == 0);
  assert(tcq_parity(absB) == 1);

  (void)limits;
  int even_bias = 1;
  rateA += prev_rate;
  rateB += prev_rate;
  rate_zero += prev_rate;

  if (cost_zero < costA && cost_zero < decision_0->rdCost + even_bias) {
    decision_0->rdCost = cost_zero;
    decision_0->rate = rate_zero;
    decision_0->prevId = prev_state;
    decision_0->absLevel = 0;
  } else if (costA < decision_0->rdCost + even_bias) {
    decision_0->rdCost = costA;
    decision_0->rate = rateA;
    decision_0->prevId = prev_state;
    decision_0->absLevel = absA;
  }

  if (costB < decision_1->rdCost) {
    decision_1->rdCost = costB;
    decision_1->rate = rateB;
    decision_1->prevId = prev_state;
    decision_1->absLevel = absB;
  }
}

static void update_node_q1(int64_t costB, int64_t cost_zero, int rateB,
                           int rate_zero, tran_low_t absB, int limits,
                           int prev_rate, int prev_state,
                           tcq_node_t *decision_0, tcq_node_t *decision_1) {
  assert(tcq_parity(absB) == 1);

  (void)limits;
  int even_bias = 1;
  rateB += prev_rate;
  rate_zero += prev_rate;

  if (cost_zero < decision_0->rdCost + even_bias) {
    decision_0->rdCost = cost_zero;
    decision_0->rate = rate_zero;
    decision_0->prevId = prev_state;
    decision_0->absLevel = 0;
  }

  if (costB < decision_1->rdCost) {
    decision_1->rdCost = costB;
    decision_1->rate = rateB;
    decision_1->prevId = prev_state;
    decision_1->absLevel = absB;
  }
}

// Evaluate NEW_EOB at the current position
static void decide_eob(int64_t costA, int64_t costB, int rateA, int rateB,
                       tran_low_t absA, tran_low_t absB, tcq_node_t *decision_0,
                       tcq_node_t *decision_1) {
  if (costA < decision_0->rdCost) {
    decision_0->rdCost = costA;
    decision_0->rate = rateA;
    decision_0->prevId = -1;
    decision_0->absLevel = absA;
  }
  if (costB < decision_1->rdCost) {
    decision_1->rdCost = costB;
    decision_1->rate = rateB;
    decision_1->prevId = -1;
    decision_1->absLevel = absB;
  }
}

// Populate the trellis from current position to next
void av2_decide_states_c(const struct tcq_node_t *prev,
                         const struct tcq_rate_t *rd,
                         const struct prequant_t *pq, int limits, int try_eob,
                         int64_t rdmult, struct tcq_node_t *decision) {
  const int32_t *rate = rd->rate;
  const int32_t *rate_zero = rd->rate_zero;
  const int32_t *rate_eob = rd->rate_eob;
  int64_t rdCost[2 * TCQ_MAX_STATES];
  int64_t rdCost_zero[TCQ_MAX_STATES];
  int64_t rdCost_eob[2];

  // Init to 0 to avoid ASAN uninitialization warnings
  memset(rdCost, 0, sizeof(rdCost));
  memset(rdCost_zero, 0, sizeof(rdCost_zero));
  init_tcq_decision(decision);

  for (int i = 0; i < TCQ_N_STATES; i++) {
    int a0 = tcq_quant(i);
    int a1 = a0 + 2;
    int64_t dist0 = pq->deltaDist[a0];
    int64_t dist1 = pq->deltaDist[a1];
    rdCost[2 * i] = prev[i].rdCost + RDCOST(rdmult, rate[2 * i], dist0);
    rdCost[2 * i + 1] = prev[i].rdCost + RDCOST(rdmult, rate[2 * i + 1], dist1);
    rdCost_zero[i] = prev[i].rdCost + RDCOST(rdmult, rate_zero[i], 0);
  }
  rdCost_eob[0] = RDCOST(rdmult, rate_eob[0], pq->deltaDist[0]);
  rdCost_eob[1] = RDCOST(rdmult, rate_eob[1], pq->deltaDist[2]);

  update_node_general(rdCost[0], rdCost[1], rdCost_zero[0], rate[0], rate[1],
                      rate_zero[0], pq->absLevel[0], pq->absLevel[2], limits,
                      prev[0].rate, 0, &decision[0], &decision[4]);
  update_node_general(rdCost[2], rdCost[3], rdCost_zero[1], rate[2], rate[3],
                      rate_zero[1], pq->absLevel[0], pq->absLevel[2], limits,
                      prev[1].rate, 1, &decision[4], &decision[0]);
  update_node_general(rdCost[5], rdCost[4], rdCost_zero[2], rate[5], rate[4],
                      rate_zero[2], pq->absLevel[3], pq->absLevel[1], limits,
                      prev[2].rate, 2, &decision[1], &decision[5]);
  update_node_general(rdCost[7], rdCost[6], rdCost_zero[3], rate[7], rate[6],
                      rate_zero[3], pq->absLevel[3], pq->absLevel[1], limits,
                      prev[3].rate, 3, &decision[5], &decision[1]);
  update_node_general(rdCost[8], rdCost[9], rdCost_zero[4], rate[8], rate[9],
                      rate_zero[4], pq->absLevel[0], pq->absLevel[2], limits,
                      prev[4].rate, 4, &decision[6], &decision[2]);
  update_node_general(rdCost[10], rdCost[11], rdCost_zero[5], rate[10],
                      rate[11], rate_zero[5], pq->absLevel[0], pq->absLevel[2],
                      limits, prev[5].rate, 5, &decision[2], &decision[6]);
  update_node_general(rdCost[13], rdCost[12], rdCost_zero[6], rate[13],
                      rate[12], rate_zero[6], pq->absLevel[3], pq->absLevel[1],
                      limits, prev[6].rate, 6, &decision[7], &decision[3]);
  update_node_general(rdCost[15], rdCost[14], rdCost_zero[7], rate[15],
                      rate[14], rate_zero[7], pq->absLevel[3], pq->absLevel[1],
                      limits, prev[7].rate, 7, &decision[3], &decision[7]);

  if (try_eob) {
    const int state0 = 0;
    const int state1 = 4;
    decide_eob(rdCost_eob[0], rdCost_eob[1], rate_eob[0], rate_eob[1],
               pq->absLevel[0], pq->absLevel[2], &decision[state0],
               &decision[state1]);
  }
}

void av2_decide_states_q1_c(const struct tcq_node_t *prev,
                            const struct tcq_rate_t *rd,
                            const struct prequant_t *pq, int limits,
                            int try_eob, int64_t rdmult,
                            struct tcq_node_t *decision) {
  const int32_t *rate = rd->rate;
  const int32_t *rate_zero = rd->rate_zero;
  const int32_t *rate_eob = rd->rate_eob;
  int64_t rdCost[2 * TCQ_MAX_STATES];
  int64_t rdCost_zero[TCQ_MAX_STATES];

  // Init to 0 to avoid ASAN uninitialization warnings
  memset(rdCost, 0, sizeof(rdCost));
  memset(rdCost_zero, 0, sizeof(rdCost_zero));
  init_tcq_decision(decision);

  for (int i = 0; i < TCQ_N_STATES; i++) {
    int a0 = tcq_quant(i);
    int a1 = a0 + 2;
    rdCost_zero[i] = prev[i].rdCost + RDCOST(rdmult, rate_zero[i], 0);

    if (a0 == 1) {
      rdCost[2 * i] =
          prev[i].rdCost + RDCOST(rdmult, rate[2 * i], pq->deltaDist[a0]);
    } else {
      rdCost[2 * i + 1] =
          prev[i].rdCost + RDCOST(rdmult, rate[2 * i + 1], pq->deltaDist[a1]);
    }
  }

  update_node_q1(rdCost[1], rdCost_zero[0], rate[1], rate_zero[0],
                 pq->absLevel[2], limits, prev[0].rate, 0, &decision[0],
                 &decision[4]);
  update_node_q1(rdCost[3], rdCost_zero[1], rate[3], rate_zero[1],
                 pq->absLevel[2], limits, prev[1].rate, 1, &decision[4],
                 &decision[0]);
  update_node_q1(rdCost[4], rdCost_zero[2], rate[4], rate_zero[2],
                 pq->absLevel[1], limits, prev[2].rate, 2, &decision[1],
                 &decision[5]);
  update_node_q1(rdCost[6], rdCost_zero[3], rate[6], rate_zero[3],
                 pq->absLevel[1], limits, prev[3].rate, 3, &decision[5],
                 &decision[1]);
  update_node_q1(rdCost[9], rdCost_zero[4], rate[9], rate_zero[4],
                 pq->absLevel[2], limits, prev[4].rate, 4, &decision[6],
                 &decision[2]);
  update_node_q1(rdCost[11], rdCost_zero[5], rate[11], rate_zero[5],
                 pq->absLevel[2], limits, prev[5].rate, 5, &decision[2],
                 &decision[6]);
  update_node_q1(rdCost[12], rdCost_zero[6], rate[12], rate_zero[6],
                 pq->absLevel[1], limits, prev[6].rate, 6, &decision[7],
                 &decision[3]);
  update_node_q1(rdCost[14], rdCost_zero[7], rate[14], rate_zero[7],
                 pq->absLevel[1], limits, prev[7].rate, 7, &decision[3],
                 &decision[7]);

  if (try_eob) {
    const int64_t rdCost_eob = RDCOST(rdmult, rate_eob[1], pq->deltaDist[2]);
    if (rdCost_eob < decision[4].rdCost) {
      decision[4].rdCost = rdCost_eob;
      decision[4].rate = rate_eob[1];
      decision[4].prevId = -1;
      decision[4].absLevel = pq->absLevel[2];
    }
  }
}

#if HAVE_NEON
// Eight-state Q1 transition competition. Candidate RD costs are evaluated two
// lanes at a time with unsigned 32x32->64 widening multiplies; the winner for
// each destination state is then chosen with the scalar zero-first tie rule.
static AVM_FORCE_INLINE void decide_states_q1_neon_impl(
    const struct tcq_node_t *prev, const struct tcq_rate_t *rd,
    const struct prequant_t *pq, int limits, int try_eob, int64_t rdmult,
    struct tcq_node_t *decision) {
  if ((uint64_t)rdmult > UINT32_MAX) {
    av2_decide_states_q1_c(prev, rd, pq, limits, try_eob, rdmult, decision);
    return;
  }
  const uint32_t rm = (uint32_t)rdmult;
  const int64_t dt1 = pq->deltaDist[1];
  const int64_t dt2 = pq->deltaDist[2];
  (void)limits;

  int32_t odd_rate_src[8] = { rd->rate[1],  rd->rate[3],  rd->rate[4],
                              rd->rate[6],  rd->rate[9],  rd->rate[11],
                              rd->rate[12], rd->rate[14] };
  int64_t odd_dist_src[8] __attribute__((aligned(16))) = {
    dt2, dt2, dt1, dt1, dt2, dt2, dt1, dt1
  };
  const int32_t a1 = pq->absLevel[1];
  const int32_t a2 = pq->absLevel[2];
  const int64_t sent = TCQ_SENTINEL_RD;
  const int64x2_t vsent = vdupq_n_s64(sent);
  const uint64x2_t vsent_meta = vdupq_n_u64(0xFEFFFFFF00000000ULL);
  int64_t out_cost[8] __attribute__((aligned(16)));
  uint64_t out_meta[8] __attribute__((aligned(16)));
  for (int j = 0; j < 4; j++) {
    const int k = 2 * j;
    const int32_t zr0 = prev[k].rate + rd->rate_zero[k];
    const int32_t zr1 = prev[k + 1].rate + rd->rate_zero[k + 1];
    const int32_t or0 = prev[k].rate + odd_rate_src[k];
    const int32_t or1 = prev[k + 1].rate + odd_rate_src[k + 1];
    const int64x2_t prev_rd =
        vcombine_s64(vdup_n_s64(prev[k].rdCost),
                     vdup_n_s64(prev[k + 1].rdCost));
    int64x2_t zc =
        tcq_rdcost_zero_pair(vld1_s32(&rd->rate_zero[k]), rm);
    zc = vaddq_s64(zc, prev_rd);
    int64x2_t oc =
        tcq_rdcost_zero_pair(vld1_s32(&odd_rate_src[k]), rm);
    const int64x2_t od = vld1q_s64(&odd_dist_src[k]);
    oc = vaddq_s64(oc, vshlq_n_s64(od, RDDIV_BITS));
    oc = vaddq_s64(oc, prev_rd);
    // Destination pair for sources k and k+1: lane 0 gets zero from k and odd
    // from k+1, lane 1 gets zero from k+1 and odd from k.
    const int64x2_t oc_sw = vextq_s64(oc, oc, 1);
    const uint64x2_t mz =
        vandq_u64(vcleq_s64(zc, vsent), vcleq_s64(zc, oc_sw));
    const uint64x2_t mo = vbicq_u64(vcltq_s64(oc_sw, vsent), mz);
    const int64x2_t sel_cost =
        vbslq_s64(mz, zc, vbslq_s64(mo, oc_sw, vsent));
    const int32_t a_pair = (j & 1) ? a1 : a2;
    const uint32_t a_pack = (uint32_t)a_pair & 0xFFFFFFu;
    const uint64_t zmeta0 =
        (uint32_t)zr0 | ((uint64_t)(uint32_t)((k & 0xFF) << 24) << 32);
    const uint64_t zmeta1 =
        (uint32_t)zr1 |
        ((uint64_t)(uint32_t)(((k + 1) & 0xFF) << 24) << 32);
    const uint64_t ometa0 =
        (uint32_t)or1 |
        ((uint64_t)(a_pack | (uint32_t)(((k + 1) & 0xFF) << 24)) << 32);
    const uint64_t ometa1 =
        (uint32_t)or0 |
        ((uint64_t)(a_pack | (uint32_t)((k & 0xFF) << 24)) << 32);
    const uint64x2_t zmeta =
        vcombine_u64(vdup_n_u64(zmeta0), vdup_n_u64(zmeta1));
    const uint64x2_t ometa =
        vcombine_u64(vdup_n_u64(ometa0), vdup_n_u64(ometa1));
    vst1q_s64(&out_cost[2 * j], sel_cost);
    const uint64x2_t sel_meta =
        vbslq_u64(mz, zmeta, vbslq_u64(mo, ometa, vsent_meta));
    vst1q_u64(&out_meta[2 * j], sel_meta);
  }

  static const int8_t dests[4][2] = { { 0, 4 }, { 1, 5 }, { 6, 2 }, { 7, 3 } };
  for (int j = 0; j < 4; j++) {
    for (int l = 0; l < 2; l++) {
      const int st = dests[j][l];
      const int64_t rd_cost = out_cost[2 * j + l];
      const uint64_t meta = out_meta[2 * j + l];
      const uint32_t hi = (uint32_t)(meta >> 32);
      decision[st].rdCost = rd_cost;
      decision[st].rate = (int32_t)(uint32_t)meta;
      decision[st].absLevel = (int32_t)(hi << 8) >> 8;
      decision[st].prevId = (int32_t)hi >> 24;
    }
  }

  if (try_eob) {
    const int64_t rd_cost_eob =
        RDCOST(rdmult, rd->rate_eob[1], pq->deltaDist[2]);
    if (rd_cost_eob < decision[4].rdCost) {
      decision[4].rdCost = rd_cost_eob;
      decision[4].rate = rd->rate_eob[1];
      decision[4].prevId = -1;
      decision[4].absLevel = pq->absLevel[2];
    }
  }
}

void av2_decide_states_q1_neon(const struct tcq_node_t *prev,
                               const struct tcq_rate_t *rd,
                               const struct prequant_t *pq, int limits,
                               int try_eob, int64_t rdmult,
                               struct tcq_node_t *decision) {
  decide_states_q1_neon_impl(prev, rd, pq, limits, try_eob, rdmult, decision);
}

// General-path transition competition. Computes zero/even/odd RD costs in
// paired 64-bit lanes and resolves each destination with the exact scalar
// update order; uninitialized states are written once rather than seeded via
// init_tcq_decision.
static AVM_FORCE_INLINE void decide_states_neon_impl(
    const struct tcq_node_t *prev, const struct tcq_rate_t *rd,
    const struct prequant_t *pq, int limits, int try_eob, int64_t rdmult,
    struct tcq_node_t *decision) {
  if ((uint64_t)rdmult > UINT32_MAX) {
    av2_decide_states_c(prev, rd, pq, limits, try_eob, rdmult, decision);
    return;
  }
  const uint32_t rm = (uint32_t)rdmult;
  (void)limits;

  const int32_t a_rate_idx[8] = { 0, 2, 5, 7, 8, 10, 13, 15 };
  const int32_t b_rate_idx[8] = { 1, 3, 4, 6, 9, 11, 12, 14 };
  const int64_t d0 = pq->deltaDist[0];
  const int64_t d1 = pq->deltaDist[1];
  const int64_t d2 = pq->deltaDist[2];
  const int64_t d3 = pq->deltaDist[3];
  int32_t a_rate_src[8], b_rate_src[8];
  int64_t a_dist_src[8] __attribute__((aligned(16)));
  int64_t b_dist_src[8] __attribute__((aligned(16)));
  for (int k = 0; k < 8; k++) {
    a_rate_src[k] = rd->rate[a_rate_idx[k]];
    b_rate_src[k] = rd->rate[b_rate_idx[k]];
    const int q1 = (k >> 1) & 1;
    a_dist_src[k] = q1 ? d3 : d0;
    b_dist_src[k] = q1 ? d1 : d2;
  }
  int32_t zero_rate_tot[8], a_rate_tot[8], b_rate_tot[8];
  int64_t zero_cost[8] __attribute__((aligned(16)));
  int64_t a_cost[8] __attribute__((aligned(16)));
  int64_t b_cost[8] __attribute__((aligned(16)));
  for (int j = 0; j < 4; j++) {
    const int k = 2 * j;
    zero_rate_tot[k] = prev[k].rate + rd->rate_zero[k];
    zero_rate_tot[k + 1] = prev[k + 1].rate + rd->rate_zero[k + 1];
    a_rate_tot[k] = prev[k].rate + a_rate_src[k];
    a_rate_tot[k + 1] = prev[k + 1].rate + a_rate_src[k + 1];
    b_rate_tot[k] = prev[k].rate + b_rate_src[k];
    b_rate_tot[k + 1] = prev[k + 1].rate + b_rate_src[k + 1];
    const int64_t pk0 = prev[k].rdCost;
    const int64_t pk1 = prev[k + 1].rdCost;
    const int64x2_t prev_rd = vcombine_s64(vdup_n_s64(pk0), vdup_n_s64(pk1));
    int64x2_t zc = tcq_rdcost_zero_pair(vld1_s32(&rd->rate_zero[k]), rm);
    zc = vaddq_s64(zc, prev_rd);
    vst1q_s64(&zero_cost[k], zc);
    int64x2_t ac = tcq_rdcost_zero_pair(vld1_s32(&a_rate_src[k]), rm);
    ac = vaddq_s64(ac, vshlq_n_s64(vld1q_s64(&a_dist_src[k]), RDDIV_BITS));
    ac = vaddq_s64(ac, prev_rd);
    vst1q_s64(&a_cost[k], ac);
    int64x2_t bc = tcq_rdcost_zero_pair(vld1_s32(&b_rate_src[k]), rm);
    bc = vaddq_s64(bc, vshlq_n_s64(vld1q_s64(&b_dist_src[k]), RDDIV_BITS));
    bc = vaddq_s64(bc, prev_rd);
    vst1q_s64(&b_cost[k], bc);
  }

  const int32_t a_abs_src[8] = { pq->absLevel[0], pq->absLevel[0],
                                 pq->absLevel[3], pq->absLevel[3],
                                 pq->absLevel[0], pq->absLevel[0],
                                 pq->absLevel[3], pq->absLevel[3] };
  const int32_t b_abs_src[8] = { pq->absLevel[2], pq->absLevel[2],
                                 pq->absLevel[1], pq->absLevel[1],
                                 pq->absLevel[2], pq->absLevel[2],
                                 pq->absLevel[1], pq->absLevel[1] };
  static const int8_t zsrc[8] = { 0, 2, 5, 7, 1, 3, 4, 6 };
  static const int8_t bsrc[8] = { 1, 3, 4, 6, 0, 2, 5, 7 };
  const int64_t sent = TCQ_SENTINEL_RD;
  for (int st = 0; st < 8; st++) {
    const int zs = zsrc[st];
    const int bs = bsrc[st];
    const int za_first = (st == 0 || st == 1 || st == 6 || st == 7);
    int64_t cur_rd = sent;
    int cur_rate = 0;
    int cur_abs = -1;
    int cur_prev = -2;
    for (int phase = 0; phase < 2; phase++) {
      if ((phase == 0) == (za_first != 0)) {
        const int64_t zc = zero_cost[zs];
        const int64_t ac = a_cost[zs];
        const int zero_wins = zc < ac;
        const int64_t wc = zero_wins ? zc : ac;
        if (wc <= cur_rd) {
          cur_rd = wc;
          if (zero_wins) {
            cur_rate = zero_rate_tot[zs];
            cur_abs = 0;
          } else {
            cur_rate = a_rate_tot[zs];
            cur_abs = a_abs_src[zs];
          }
          cur_prev = zs;
        }
      } else {
        if (b_cost[bs] < cur_rd) {
          cur_rd = b_cost[bs];
          cur_rate = b_rate_tot[bs];
          cur_abs = b_abs_src[bs];
          cur_prev = bs;
        }
      }
    }
    decision[st].rdCost = cur_rd;
    decision[st].rate = cur_rate;
    decision[st].absLevel = cur_abs;
    decision[st].prevId = cur_prev;
  }

  if (try_eob) {
    const int64_t eob_cost0 =
        RDCOST(rdmult, rd->rate_eob[0], pq->deltaDist[0]);
    if (eob_cost0 < decision[0].rdCost) {
      decision[0].rdCost = eob_cost0;
      decision[0].rate = rd->rate_eob[0];
      decision[0].prevId = -1;
      decision[0].absLevel = pq->absLevel[0];
    }
    const int64_t eob_cost1 =
        RDCOST(rdmult, rd->rate_eob[1], pq->deltaDist[2]);
    if (eob_cost1 < decision[4].rdCost) {
      decision[4].rdCost = eob_cost1;
      decision[4].rate = rd->rate_eob[1];
      decision[4].prevId = -1;
      decision[4].absLevel = pq->absLevel[2];
    }
  }
}

void av2_decide_states_neon(const struct tcq_node_t *prev,
                            const struct tcq_rate_t *rd,
                            const struct prequant_t *pq, int limits,
                            int try_eob, int64_t rdmult,
                            struct tcq_node_t *decision) {
  decide_states_neon_impl(prev, rd, pq, limits, try_eob, rdmult, decision);
}
#endif

void av2_pre_quant_q1_c(tran_low_t tqc, struct prequant_t *pqData,
                        const int32_t *quant_ptr, int dqv, int log_scale,
                        int scan_pos) {
  // calculate qIdx
  (void)quant_ptr;
  (void)scan_pos;
  tran_low_t abs_tqc = abs(tqc);

  pqData->qIdx = 1;

  const int64_t dist0 = get_coeff_dist(abs_tqc, 0, log_scale - 1);

  tran_low_t dqca =
      (tran_low_t)ROUND_POWER_OF_TWO_64(dqv, QUANT_TABLE_BITS) >> log_scale;

  pqData->absLevel[1] = 1;
  pqData->deltaDist[1] = get_coeff_dist(abs_tqc, dqca, log_scale - 1) - dist0;

  tran_low_t dqcb =
      (tran_low_t)ROUND_POWER_OF_TWO_64(dqv << 1, QUANT_TABLE_BITS) >>
      log_scale;
  pqData->absLevel[2] = 1;
  pqData->deltaDist[2] = get_coeff_dist(abs_tqc, dqcb, log_scale - 1) - dist0;
}

// Cached Q1 dequant candidates for one (dqv, log_scale) pair.  For a plain
// (unweighted) block the AC candidates are constant for the whole block, so
// the rounded magnitudes and the squared shift factor are computed once.
typedef struct {
  tran_low_t dqca;
  tran_low_t dqcb;
  int64_t mul;
} tcq_q1_dq_t;

static AVM_FORCE_INLINE void tcq_q1_prepare_cache(int dqv, int log_scale,
                                                  tcq_q1_dq_t *q) {
  q->dqca =
      (tran_low_t)ROUND_POWER_OF_TWO_64(dqv, QUANT_TABLE_BITS) >> log_scale;
  q->dqcb = (tran_low_t)ROUND_POWER_OF_TWO_64(dqv << 1, QUANT_TABLE_BITS) >>
            log_scale;
  const int64_t scale = (int64_t)1 << (log_scale - 1);
  q->mul = scale * scale;
}

typedef struct {
  int dqv;
  int log_scale;
  int valid;
  tcq_q1_dq_t q;
} tcq_q1_cache_entry_t;

// Worker-local Q1 tables: a constant QP repeats the same dequant/log_scale
// pair across transforms, so DC and AC entries are updated independently.
static _Thread_local tcq_q1_cache_entry_t tcq_q1_dc_cache;
static _Thread_local tcq_q1_cache_entry_t tcq_q1_ac_cache;

static AVM_FORCE_INLINE void tcq_q1_get_cached(int dqv, int log_scale,
                                               tcq_q1_cache_entry_t *entry,
                                               tcq_q1_dq_t *q) {
  if (!entry->valid || entry->dqv != dqv || entry->log_scale != log_scale) {
    tcq_q1_prepare_cache(dqv, log_scale, &entry->q);
    entry->dqv = dqv;
    entry->log_scale = log_scale;
    entry->valid = 1;
  }
  *q = entry->q;
}

// Equivalent to av2_pre_quant_q1_c() with the dequant candidates supplied:
// deltaDist = ((abs - dq)^2 - abs^2) * mul = dq * (dq - 2*abs) * mul.
static AVM_FORCE_INLINE void tcq_pre_quant_q1_cached(
    tran_low_t abs_tqc, struct prequant_t *pqData, const tcq_q1_dq_t *q) {
  pqData->qIdx = 1;
  pqData->absLevel[1] = 1;
  pqData->absLevel[2] = 1;
  const int64_t abs_qc = abs_tqc;
  const int64_t dqca = q->dqca;
  const int64_t dqcb = q->dqcb;
  pqData->deltaDist[1] = dqca * (dqca - 2 * abs_qc) * q->mul;
  pqData->deltaDist[2] = dqcb * (dqcb - 2 * abs_qc) * q->mul;
}


// Prepare 4 quant candidates for each coeff
// [0] and [2] are for Q0. One is even and the other is odd
// [1] and [3] are for Q1. One is even and the other is odd
void av2_pre_quant_c(tran_low_t tqc, struct prequant_t *pqData,
                     const int32_t *quant_ptr, int dqv, int log_scale,
                     int scan_pos) {
  (void)quant_ptr;
  (void)scan_pos;
  // calculate qIdx
  tran_low_t abs_tqc = abs(tqc);
  pqData->qIdx = AVMMAX(pqData->orig_qIdx - 2, 1);
  int32_t qIdx = pqData->qIdx;

  const int64_t dist0 = get_coeff_dist(abs_tqc, 0, log_scale - 1);

  int Idx_a = qIdx & 3;

  tran_low_t dqca = (tran_low_t)ROUND_POWER_OF_TWO_64((tran_high_t)qIdx * dqv,
                                                      QUANT_TABLE_BITS) >>
                    log_scale;

  pqData->absLevel[Idx_a] = (++qIdx) >> 1;
  pqData->deltaDist[Idx_a] =
      get_coeff_dist(abs_tqc, dqca, log_scale - 1) - dist0;

  int Idx_b = qIdx & 3;

  tran_low_t dqcb = (tran_low_t)ROUND_POWER_OF_TWO_64((tran_high_t)qIdx * dqv,
                                                      QUANT_TABLE_BITS) >>
                    log_scale;

  pqData->absLevel[Idx_b] = (++qIdx) >> 1;
  pqData->deltaDist[Idx_b] =
      get_coeff_dist(abs_tqc, dqcb, log_scale - 1) - dist0;

  int Idx_c = qIdx & 3;

  tran_low_t dqcc = (tran_low_t)ROUND_POWER_OF_TWO_64((tran_high_t)qIdx * dqv,
                                                      QUANT_TABLE_BITS) >>
                    log_scale;

  pqData->absLevel[Idx_c] = (++qIdx) >> 1;
  pqData->deltaDist[Idx_c] =
      get_coeff_dist(abs_tqc, dqcc, log_scale - 1) - dist0;

  int Idx_d = qIdx & 3;

  tran_low_t dqcd = (tran_low_t)ROUND_POWER_OF_TWO_64((tran_high_t)qIdx * dqv,
                                                      QUANT_TABLE_BITS) >>
                    log_scale;

  pqData->absLevel[Idx_d] = (++qIdx) >> 1;
  pqData->deltaDist[Idx_d] =
      get_coeff_dist(abs_tqc, dqcd, log_scale - 1) - dist0;
}

static int get_coeff_cost(int ci, tran_low_t abs_qc, int sign, int coeff_ctx,
                          int mid_ctx, int dc_sign_ctx,
                          const LV_MAP_COEFF_COST *txb_costs, int bwl,
                          TX_CLASS tx_class, const int32_t *tmp_sign, int plane,
                          int limits, int q_i) {
  return get_coeff_cost_general(ci, abs_qc, sign, coeff_ctx, mid_ctx,
                                dc_sign_ctx, txb_costs, bwl, tx_class, tmp_sign,
                                plane, limits, q_i);
}

// Update neighbor coeff magnitudes state for current diagonal.
void av2_update_nbr_diagonal_c(struct tcq_ctx_t *tcq_ctx, int row, int col,
                               int bwl) {
  int diag = row + col;
  int idx_start = col;
  int idx_end = AVMMIN(diag + 1, 1 << bwl);
  int idx0 = AVMMAX(idx_start - 2, 0);

  int max1 = diag < 5 ? 5 : 3;
  int max2 = diag < 6 ? 5 : 3;
  static const int8_t max_tbl[4] = { 0, 8, 6, 4 };
  int base_max = max_tbl[AVMMIN(diag, 3)];

  int state_arr[MAX_DIAG + 8][TCQ_MAX_STATES];

  for (int st = 0; st < TCQ_MAX_STATES; st++) {
    state_arr[idx0][st] = st;
  }

  for (int i = idx0; i < idx_end + 1; i++) {
    for (int st = 0; st < TCQ_MAX_STATES; st++) {
      int cur = state_arr[i][st];
      state_arr[i + 1][st] = (cur < 0) ? -1 : tcq_ctx->prev_st[i][cur];
    }
  }

  uint8_t new_mag_base[MAX_DIAG + 8][TCQ_MAX_STATES];
  uint8_t new_mag_mid[MAX_DIAG + 8][TCQ_MAX_STATES];

  for (int st = 0; st < TCQ_MAX_STATES; st++) {
    int orig_st = tcq_ctx->orig_st[st];
    for (int i = idx0; i < idx_end; i++) {
      int base = (orig_st < 0) ? 0 : tcq_ctx->mag_base[i][orig_st];
      int mid = (orig_st < 0) ? 0 : tcq_ctx->mag_mid[i][orig_st];

      int st0 = state_arr[i][st];
      int st1 = state_arr[i + 1][st];
      int st2 = state_arr[i + 2][st];

      int lev0 = (st0 < 0) ? 0 : tcq_ctx->lev_new[i][st0];
      int lev1 = (st1 < 0) ? 0 : tcq_ctx->lev_new[i + 1][st1];
      int lev2 = (st2 < 0) ? 0 : tcq_ctx->lev_new[i + 2][st2];

      int lev0_max1 = AVMMIN(lev0, max1);
      int lev1_max1 = AVMMIN(lev1, max1);
      int base_sum2 = lev0_max1 + lev1_max1;

      base = (base + base_sum2 + 1) >> 1;
      base = AVMMIN(base, base_max);

      int mid_sum2 = lev0 + lev1;
      mid = (mid + mid_sum2 + 1) >> 1;
      mid = AVMMIN(mid, 6);

      tcq_ctx->ctx[i][st] = (mid << 4) | base;

      int lev0_max2 = AVMMIN(lev0, max2);
      int lev1_max2 = AVMMIN(lev1, max2);
      int lev2_max2 = AVMMIN(lev2, max2);
      int base_sum3 = lev0_max2 + lev1_max2 + lev2_max2;
      new_mag_base[i][st] = base_sum3;
      new_mag_mid[i][st] = lev1;
    }
  }

  for (int i = idx0; i < idx_end; i++) {
    for (int st = 0; st < TCQ_MAX_STATES; st++) {
      tcq_ctx->mag_base[i][st] = new_mag_base[i][st];
      tcq_ctx->mag_mid[i][st] = new_mag_mid[i][st];
    }
  }

  for (int st = 0; st < TCQ_MAX_STATES; st++) {
    tcq_ctx->orig_st[st] = st;
  }
}

// Process the first position
void trellis_first_pos(const tcq_param_t *p, int scan_pos, tcq_ctx_t *tcq_ctx,
                       tcq_node_t *trellis) {
  int plane = p->plane;
  TX_SIZE tx_size = p->tx_size;
  TX_CLASS tx_class = p->tx_class;
  int log_scale = p->log_scale;
  int64_t rdmult = p->rdmult;
  int dc_sign_ctx = p->dc_sign_ctx;
  const int16_t *scan = p->scan;
  const int32_t *tmp_sign = p->tmp_sign;
  const tran_low_t *qcoeff = p->qcoeff;
  const tran_low_t *tcoeff = p->tcoeff;
  const int32_t *quant = p->quant;
  const int32_t *dequant = p->dequant;
  const qm_val_t *iqmatrix = p->iqmatrix;
  const uint16_t *block_eob_rate = p->block_eob_rate;
  const LV_MAP_COEFF_COST *txb_costs = p->txb_costs;
  const int bwl = get_txb_bwl(tx_size);
  const int height = get_txb_high(tx_size);

  int blk_pos = scan[scan_pos];
  tcq_node_t *decision = &trellis[scan_pos << TCQ_N_STATES_LOG];

  prequant_t pqData;
  int tempdqv = get_dqv(dequant, scan[scan_pos], iqmatrix);
  int shift = 16 - log_scale + QUANT_FP_BITS;

  tran_low_t orig_qIdx =
      (tran_low_t)(((int64_t)abs(tcoeff[blk_pos]) * quant[scan_pos != 0]) >>
                   shift);
  pqData.orig_qIdx = orig_qIdx;

  av2_pre_quant(tcoeff[blk_pos], &pqData, quant, tempdqv, log_scale, scan_pos);

  // init state
  init_tcq_decision(decision);

  const int row = blk_pos >> bwl;
  const int col = blk_pos - (row << bwl);
  int limits = get_lf_limits(row, col, tx_class, plane);

  // calculate rate distortion
  // try to quantize first coeff to nzcoeff
  int coeff_ctx = get_lower_levels_ctx_eob(bwl, height, scan_pos);
  int eob_rate = block_eob_rate[scan_pos];
  int t_sign = tmp_sign[blk_pos];
  int rate_Q0_a =
      get_coeff_cost_eob(blk_pos, pqData.absLevel[0], (qcoeff[blk_pos] < 0),
                         coeff_ctx, dc_sign_ctx, txb_costs, bwl, tx_class,
                         t_sign, plane) +
      eob_rate;
  int rate_Q0_b =
      get_coeff_cost_eob(blk_pos, pqData.absLevel[2], (qcoeff[blk_pos] < 0),
                         coeff_ctx, dc_sign_ctx, txb_costs, bwl, tx_class,
                         t_sign, plane) +
      eob_rate;
  const int state0 = 0;
  const int state1 = 4;
  update_node_eob(0, pqData.deltaDist[0], pqData.deltaDist[2], rdmult,
                  rate_Q0_a, rate_Q0_b, pqData.absLevel[0], pqData.absLevel[2],
                  limits, 0, -1, &decision[state0], &decision[state1]);

  if (tcq_ctx) {
    for (int i = 0; i < TCQ_MAX_STATES; i++) {
      tcq_ctx->orig_st[i] = i;
      tcq_ctx->prev_st[col][i] = -1;
      tcq_ctx->lev_new[col][i] = 0;
    }
    tcq_ctx->lev_new[col][state0] =
        AVMMIN(AVMMAX(0, decision[state0].absLevel), MAX_VAL_BR_CTX);
    tcq_ctx->lev_new[col][state1] =
        AVMMIN(AVMMAX(0, decision[state1].absLevel), MAX_VAL_BR_CTX);
    if ((col == 0 && row != 0) || row == height - 1) {
      av2_update_nbr_diagonal(tcq_ctx, row, col, bwl);
    }
  }
}

void av2_get_rate_dist_lf_luma_q1_c(const struct tcq_param_t *p,
                                    const struct prequant_t *pq,
                                    const struct tcq_coeff_ctx_t *coeff_ctx,
                                    int blk_pos, int diag_ctx, int eob_rate,
                                    int coeff_sign, struct tcq_rate_t *rd) {
  const tran_low_t *absLevel = pq->absLevel;
  const LV_MAP_COEFF_COST *txb_costs = p->txb_costs;
  const int32_t *tmp_sign = p->tmp_sign;
  TX_CLASS tx_class = p->tx_class;
  int bwl = p->bwl;
  int dc_sign_ctx = p->dc_sign_ctx;
  int t_sign = tmp_sign[blk_pos];
  int plane = 0;

  for (int i = 0; i < TCQ_N_STATES; i++) {
    int q_i = tcq_quant(i);
    int base_ctx =
        get_base_diag_ctx(diag_ctx) + get_base_ctx(coeff_ctx->coef[i]);
    int mid_ctx = get_mid_diag_ctx(diag_ctx) + get_mid_ctx(coeff_ctx->coef[i]);

    rd->rate_zero[i] = txb_costs->base_lf_cost[base_ctx][q_i][0];

    if (q_i == 1) {
      int a0 = q_i;  // 1
      int cost0 = get_coeff_cost(blk_pos, absLevel[a0], coeff_sign, base_ctx,
                                 mid_ctx, dc_sign_ctx, txb_costs, bwl, tx_class,
                                 tmp_sign, plane, 1, q_i);
      rd->rate[2 * i] = cost0;
    } else {
      int a1 = q_i + 2;
      int cost1 = get_coeff_cost(blk_pos, absLevel[a1], coeff_sign, base_ctx,
                                 mid_ctx, dc_sign_ctx, txb_costs, bwl, tx_class,
                                 tmp_sign, plane, 1, q_i);
      rd->rate[2 * i + 1] = cost1;
    }
  }
  rd->rate_eob[1] =
      eob_rate + get_coeff_cost_eob(blk_pos, absLevel[2], coeff_sign,
                                    coeff_ctx->coef_eob, dc_sign_ctx, txb_costs,
                                    bwl, tx_class, t_sign, plane);
}

void av2_get_rate_dist_def_luma_q1_c(const struct tcq_param_t *p,
                                     const struct prequant_t *pq,
                                     const struct tcq_coeff_ctx_t *coeff_ctx,
                                     int blk_pos, int diag_ctx, int eob_rate,
                                     struct tcq_rate_t *rd) {
  const LV_MAP_COEFF_COST *txb_costs = p->txb_costs;
  TX_CLASS tx_class = p->tx_class;
  int bwl = p->bwl;
  const int plane = 0;
  const int t_sign = 0;
  const int sign = 0;
  const int dc_sign_ctx = 0;
  const tran_low_t *absLevel = pq->absLevel;

  for (int i = 0; i < TCQ_N_STATES; i++) {
    int q_i = tcq_quant(i);
    int base_ctx =
        get_base_diag_ctx(diag_ctx) + get_base_ctx(coeff_ctx->coef[i]);

    rd->rate_zero[i] = txb_costs->base_cost[base_ctx][q_i][0];

    if (q_i == 1) {
      int a0 = q_i;  // 1
      int cost0 = get_coeff_cost_def(absLevel[a0], coeff_ctx->coef[i], diag_ctx,
                                     plane, txb_costs, q_i, t_sign, sign);
      rd->rate[2 * i] = cost0;
    } else {
      int a1 = q_i + 2;  // 1
      int cost1 = get_coeff_cost_def(absLevel[a1], coeff_ctx->coef[i], diag_ctx,
                                     plane, txb_costs, q_i, t_sign, sign);
      rd->rate[2 * i + 1] = cost1;
    }
  }
  rd->rate_eob[1] =
      eob_rate + get_coeff_cost_eob(blk_pos, absLevel[2], sign,
                                    coeff_ctx->coef_eob, dc_sign_ctx, txb_costs,
                                    bwl, tx_class, t_sign, plane);
}

void av2_get_rate_dist_def_luma_c(const struct tcq_param_t *p,
                                  const struct prequant_t *pq,
                                  const struct tcq_coeff_ctx_t *coeff_ctx,
                                  int blk_pos, int diag_ctx, int eob_rate,
                                  struct tcq_rate_t *rd) {
  const LV_MAP_COEFF_COST *txb_costs = p->txb_costs;
  TX_CLASS tx_class = p->tx_class;
  int bwl = p->bwl;
  const int plane = 0;
  const int t_sign = 0;
  const int sign = 0;
  const int dc_sign_ctx = 0;
  const tran_low_t *absLevel = pq->absLevel;

  for (int i = 0; i < TCQ_N_STATES; i++) {
    int q_i = tcq_quant(i);
    int a0 = q_i;
    int a1 = a0 + 2;
    int base_ctx =
        get_base_diag_ctx(diag_ctx) + get_base_ctx(coeff_ctx->coef[i]);
    int cost0 = get_coeff_cost_def(absLevel[a0], coeff_ctx->coef[i], diag_ctx,
                                   plane, txb_costs, q_i, t_sign, sign);
    int cost1 = get_coeff_cost_def(absLevel[a1], coeff_ctx->coef[i], diag_ctx,
                                   plane, txb_costs, q_i, t_sign, sign);
    rd->rate_zero[i] = txb_costs->base_cost[base_ctx][q_i][0];
    rd->rate[2 * i] = cost0;
    rd->rate[2 * i + 1] = cost1;
  }
  rd->rate_eob[0] =
      eob_rate + get_coeff_cost_eob(blk_pos, absLevel[0], sign,
                                    coeff_ctx->coef_eob, dc_sign_ctx, txb_costs,
                                    bwl, tx_class, t_sign, plane);
  rd->rate_eob[1] =
      eob_rate + get_coeff_cost_eob(blk_pos, absLevel[2], sign,
                                    coeff_ctx->coef_eob, dc_sign_ctx, txb_costs,
                                    bwl, tx_class, t_sign, plane);
}

void av2_get_rate_dist_lf_luma_c(const struct tcq_param_t *p,
                                 const struct prequant_t *pq,
                                 const struct tcq_coeff_ctx_t *coeff_ctx,
                                 int blk_pos, int diag_ctx, int eob_rate,
                                 int coeff_sign, struct tcq_rate_t *rd) {
  const tran_low_t *absLevel = pq->absLevel;
  const LV_MAP_COEFF_COST *txb_costs = p->txb_costs;
  const int32_t *tmp_sign = p->tmp_sign;
  TX_CLASS tx_class = p->tx_class;
  int bwl = p->bwl;
  int dc_sign_ctx = p->dc_sign_ctx;
  int t_sign = tmp_sign[blk_pos];
  int plane = 0;

  for (int i = 0; i < TCQ_N_STATES; i++) {
    int q_i = tcq_quant(i);
    int a0 = q_i;
    int a1 = a0 + 2;
    int base_ctx =
        get_base_diag_ctx(diag_ctx) + get_base_ctx(coeff_ctx->coef[i]);
    int mid_ctx = get_mid_diag_ctx(diag_ctx) + get_mid_ctx(coeff_ctx->coef[i]);
    int cost0 = get_coeff_cost(blk_pos, absLevel[a0], coeff_sign, base_ctx,
                               mid_ctx, dc_sign_ctx, txb_costs, bwl, tx_class,
                               tmp_sign, plane, 1, q_i);
    int cost1 = get_coeff_cost(blk_pos, absLevel[a1], coeff_sign, base_ctx,
                               mid_ctx, dc_sign_ctx, txb_costs, bwl, tx_class,
                               tmp_sign, plane, 1, q_i);
    rd->rate_zero[i] = txb_costs->base_lf_cost[base_ctx][q_i][0];
    rd->rate[2 * i] = cost0;
    rd->rate[2 * i + 1] = cost1;
  }
  rd->rate_eob[0] =
      eob_rate + get_coeff_cost_eob(blk_pos, absLevel[0], coeff_sign,
                                    coeff_ctx->coef_eob, dc_sign_ctx, txb_costs,
                                    bwl, tx_class, t_sign, plane);
  rd->rate_eob[1] =
      eob_rate + get_coeff_cost_eob(blk_pos, absLevel[2], coeff_sign,
                                    coeff_ctx->coef_eob, dc_sign_ctx, txb_costs,
                                    bwl, tx_class, t_sign, plane);
}

#if HAVE_NEON
typedef struct tcq_cand_t {
  int32_t base_sym;
  int32_t nz;
  int32_t need_br;
  int32_t low;
  int32_t gol;
} tcq_cand_t;

static AVM_FORCE_INLINE tcq_cand_t tcq_prep_cand(int abs_qc, int lf) {
  tcq_cand_t c;
  c.nz = abs_qc != 0;
  c.need_br = 0;
  c.low = 0;
  c.gol = 0;
  if (lf) {
    c.base_sym = AVMMIN(abs_qc, LF_BASE_SYMBOLS - 1);
    if (abs_qc > LF_NUM_BASE_LEVELS) {
      c.need_br = 1;
      c.low = get_low_range(abs_qc, 1);
      if (c.low >= COEFF_BASE_RANGE - 1)
        c.gol = get_golomb_cost_tcq(abs_qc, 1);
    }
  } else {
    c.base_sym = AVMMIN(abs_qc, 3);
    if (abs_qc > NUM_BASE_LEVELS) {
      c.need_br = 1;
      c.low = get_low_range(abs_qc, 0);
      if (c.low >= COEFF_BASE_RANGE - 1)
        c.gol = get_golomb_cost_tcq(abs_qc, 0);
    }
  }
  return c;
}

static AVM_FORCE_INLINE int tcq_def_cost(const LV_MAP_COEFF_COST *tc,
                                         int base_ctx, int mid_ctx, int q_i,
                                         const tcq_cand_t *c) {
  int cost = tc->base_cost[base_ctx][q_i][c->base_sym];
  if (c->nz) cost += av2_cost_literal(1);
  if (c->need_br) cost += tc->lps_cost[mid_ctx][c->low] + c->gol;
  return cost;
}

static AVM_FORCE_INLINE int tcq_lf_cost(const LV_MAP_COEFF_COST *tc,
                                        int base_ctx, int mid_ctx, int q_i,
                                        const tcq_cand_t *c, int sign_cost) {
  int cost = tc->base_lf_cost[base_ctx][q_i][c->base_sym];
  if (c->nz) cost += sign_cost;
  if (c->need_br) cost += tc->lps_lf_cost[mid_ctx][c->low] + c->gol;
  return cost;
}

static AVM_FORCE_INLINE void rate_dist_def_luma_q1_neon_impl(
    const struct tcq_param_t *p, const struct prequant_t *pq,
    const struct tcq_coeff_ctx_t *coeff_ctx, int blk_pos, int diag_ctx,
    int eob_rate, struct tcq_rate_t *rd) {
  const LV_MAP_COEFF_COST *tc = p->txb_costs;
  const int base_diag = get_base_diag_ctx(diag_ctx);
  const tcq_cand_t c1 = tcq_prep_cand(pq->absLevel[1], 0);
  const tcq_cand_t c2 = tcq_prep_cand(pq->absLevel[2], 0);
  for (int i = 0; i < TCQ_N_STATES; i++) {
    const int coef = coeff_ctx->coef[i];
    const int base_ctx = base_diag + (coef & 15);
    const int mid_ctx = coef >> 4;
    const int q_i = (i >> 1) & 1;
    rd->rate_zero[i] = tc->base_cost[base_ctx][q_i][0];
    if (q_i) {
      rd->rate[2 * i] = tcq_def_cost(tc, base_ctx, mid_ctx, 1, &c1);
    } else {
      rd->rate[2 * i + 1] = tcq_def_cost(tc, base_ctx, mid_ctx, 0, &c2);
    }
  }
  rd->rate_eob[1] = eob_rate + get_coeff_cost_eob(
      blk_pos, pq->absLevel[2], 0, coeff_ctx->coef_eob, 0, tc, p->bwl,
      p->tx_class, 0, 0);
}

static AVM_FORCE_INLINE void rate_dist_def_luma_neon_impl(
    const struct tcq_param_t *p, const struct prequant_t *pq,
    const struct tcq_coeff_ctx_t *coeff_ctx, int blk_pos, int diag_ctx,
    int eob_rate, struct tcq_rate_t *rd) {
  const LV_MAP_COEFF_COST *tc = p->txb_costs;
  const int base_diag = get_base_diag_ctx(diag_ctx);
  tcq_cand_t cand[4];
  for (int c = 0; c < 4; c++)
    cand[c] = tcq_prep_cand(pq->absLevel[c], 0);
  for (int i = 0; i < TCQ_N_STATES; i++) {
    const int coef = coeff_ctx->coef[i];
    const int base_ctx = base_diag + (coef & 15);
    const int mid_ctx = coef >> 4;
    const int q_i = (i >> 1) & 1;
    rd->rate_zero[i] = tc->base_cost[base_ctx][q_i][0];
    rd->rate[2 * i] = tcq_def_cost(tc, base_ctx, mid_ctx, q_i, &cand[q_i]);
    rd->rate[2 * i + 1] =
        tcq_def_cost(tc, base_ctx, mid_ctx, q_i, &cand[q_i + 2]);
  }
  rd->rate_eob[0] = eob_rate + get_coeff_cost_eob(
      blk_pos, pq->absLevel[0], 0, coeff_ctx->coef_eob, 0, tc, p->bwl,
      p->tx_class, 0, 0);
  rd->rate_eob[1] = eob_rate + get_coeff_cost_eob(
      blk_pos, pq->absLevel[2], 0, coeff_ctx->coef_eob, 0, tc, p->bwl,
      p->tx_class, 0, 0);
}

static AVM_FORCE_INLINE void rate_dist_lf_luma_q1_neon_impl(
    const struct tcq_param_t *p, const struct prequant_t *pq,
    const struct tcq_coeff_ctx_t *coeff_ctx, int blk_pos, int diag_ctx,
    int eob_rate, int coeff_sign, struct tcq_rate_t *rd) {
  const LV_MAP_COEFF_COST *tc = p->txb_costs;
  const int base_diag = get_base_diag_ctx(diag_ctx);
  const int mid_diag = get_mid_diag_ctx(diag_ctx);
  const int bwl = p->bwl;
  const TX_CLASS tx_class = p->tx_class;
  const int row = blk_pos >> bwl;
  const int col = blk_pos - (row << bwl);
  const int dc_coeff = (blk_pos == 0) ||
                       (col == 0 && tx_class == TX_CLASS_HORIZ) ||
                       (row == 0 && tx_class == TX_CLASS_VERT);
  const int sign_cost = dc_coeff
                            ? tc->dc_sign_cost[0][p->dc_sign_ctx][coeff_sign]
                            : av2_cost_literal(1);
  const tcq_cand_t c1 = tcq_prep_cand(pq->absLevel[1], 1);
  const tcq_cand_t c2 = tcq_prep_cand(pq->absLevel[2], 1);
  for (int i = 0; i < TCQ_N_STATES; i++) {
    const int coef = coeff_ctx->coef[i];
    const int base_ctx = base_diag + (coef & 15);
    const int mid_ctx = mid_diag + (coef >> 4);
    const int q_i = (i >> 1) & 1;
    rd->rate_zero[i] = tc->base_lf_cost[base_ctx][q_i][0];
    if (q_i) {
      rd->rate[2 * i] = tcq_lf_cost(tc, base_ctx, mid_ctx, 1, &c1, sign_cost);
    } else {
      rd->rate[2 * i + 1] =
          tcq_lf_cost(tc, base_ctx, mid_ctx, 0, &c2, sign_cost);
    }
  }
  rd->rate_eob[1] =
      eob_rate + get_coeff_cost_eob(blk_pos, pq->absLevel[2], coeff_sign,
                                    coeff_ctx->coef_eob, p->dc_sign_ctx, tc,
                                    bwl, tx_class, p->tmp_sign[blk_pos], 0);
}

static AVM_FORCE_INLINE void rate_dist_lf_luma_neon_impl(
    const struct tcq_param_t *p, const struct prequant_t *pq,
    const struct tcq_coeff_ctx_t *coeff_ctx, int blk_pos, int diag_ctx,
    int eob_rate, int coeff_sign, struct tcq_rate_t *rd) {
  const LV_MAP_COEFF_COST *tc = p->txb_costs;
  const int base_diag = get_base_diag_ctx(diag_ctx);
  const int mid_diag = get_mid_diag_ctx(diag_ctx);
  const int bwl = p->bwl;
  const TX_CLASS tx_class = p->tx_class;
  const int row = blk_pos >> bwl;
  const int col = blk_pos - (row << bwl);
  const int dc_coeff = (blk_pos == 0) ||
                       (col == 0 && tx_class == TX_CLASS_HORIZ) ||
                       (row == 0 && tx_class == TX_CLASS_VERT);
  const int sign_cost = dc_coeff
                            ? tc->dc_sign_cost[0][p->dc_sign_ctx][coeff_sign]
                            : av2_cost_literal(1);
  tcq_cand_t cand[4];
  for (int c = 0; c < 4; c++)
    cand[c] = tcq_prep_cand(pq->absLevel[c], 1);
  for (int i = 0; i < TCQ_N_STATES; i++) {
    const int coef = coeff_ctx->coef[i];
    const int base_ctx = base_diag + (coef & 15);
    const int mid_ctx = mid_diag + (coef >> 4);
    const int q_i = (i >> 1) & 1;
    rd->rate_zero[i] = tc->base_lf_cost[base_ctx][q_i][0];
    rd->rate[2 * i] =
        tcq_lf_cost(tc, base_ctx, mid_ctx, q_i, &cand[q_i], sign_cost);
    rd->rate[2 * i + 1] =
        tcq_lf_cost(tc, base_ctx, mid_ctx, q_i, &cand[q_i + 2], sign_cost);
  }
  rd->rate_eob[0] =
      eob_rate + get_coeff_cost_eob(blk_pos, pq->absLevel[0], coeff_sign,
                                    coeff_ctx->coef_eob, p->dc_sign_ctx, tc,
                                    bwl, tx_class, p->tmp_sign[blk_pos], 0);
  rd->rate_eob[1] =
      eob_rate + get_coeff_cost_eob(blk_pos, pq->absLevel[2], coeff_sign,
                                    coeff_ctx->coef_eob, p->dc_sign_ctx, tc,
                                    bwl, tx_class, p->tmp_sign[blk_pos], 0);
}

void av2_get_rate_dist_def_luma_q1_neon(
    const struct tcq_param_t *p, const struct prequant_t *pq,
    const struct tcq_coeff_ctx_t *coeff_ctx, int blk_pos, int diag_ctx,
    int eob_rate, struct tcq_rate_t *rd) {
  rate_dist_def_luma_q1_neon_impl(p, pq, coeff_ctx, blk_pos, diag_ctx, eob_rate,
                                  rd);
}
void av2_get_rate_dist_def_luma_neon(
    const struct tcq_param_t *p, const struct prequant_t *pq,
    const struct tcq_coeff_ctx_t *coeff_ctx, int blk_pos, int diag_ctx,
    int eob_rate, struct tcq_rate_t *rd) {
  rate_dist_def_luma_neon_impl(p, pq, coeff_ctx, blk_pos, diag_ctx, eob_rate,
                               rd);
}
void av2_get_rate_dist_lf_luma_q1_neon(
    const struct tcq_param_t *p, const struct prequant_t *pq,
    const struct tcq_coeff_ctx_t *coeff_ctx, int blk_pos, int diag_ctx,
    int eob_rate, int coeff_sign, struct tcq_rate_t *rd) {
  rate_dist_lf_luma_q1_neon_impl(p, pq, coeff_ctx, blk_pos, diag_ctx, eob_rate,
                                 coeff_sign, rd);
}
void av2_get_rate_dist_lf_luma_neon(
    const struct tcq_param_t *p, const struct prequant_t *pq,
    const struct tcq_coeff_ctx_t *coeff_ctx, int blk_pos, int diag_ctx,
    int eob_rate, int coeff_sign, struct tcq_rate_t *rd) {
  rate_dist_lf_luma_neon_impl(p, pq, coeff_ctx, blk_pos, diag_ctx, eob_rate,
                              coeff_sign, rd);
}
#endif

void av2_update_states_c(const tcq_node_t *decision, int col,
                         struct tcq_ctx_t *tcq_ctx) {
  int8_t tmp_orig_st[TCQ_N_STATES];
  memcpy(tmp_orig_st, tcq_ctx->orig_st, sizeof(tcq_ctx->orig_st));
  for (int i = 0; i < TCQ_N_STATES; i++) {
    int prevId = decision[i].prevId;
    int absLevel = decision[i].absLevel;
    tcq_ctx->lev_new[col][i] = AVMMIN(AVMMAX(0, absLevel), MAX_VAL_BR_CTX);
    tcq_ctx->prev_st[col][i] = prevId;
    if (prevId < 0) {
      tcq_ctx->orig_st[i] = -1;
    } else {
      tcq_ctx->orig_st[i] = tmp_orig_st[prevId];
    }
  }
}

void av2_get_coeff_ctx_c(const struct tcq_ctx_t *tcq_ctx, int col,
                         struct tcq_coeff_ctx_t *coeff_ctx) {
  for (int i = 0; i < TCQ_N_STATES; i++) {
    int orig_st = tcq_ctx->orig_st[i];
    coeff_ctx->coef[i] = orig_st == -1 ? 0 : tcq_ctx->ctx[col][orig_st];
  }
}

#if HAVE_NEON
// Extract the eight absolute levels and predecessors from the packed
// tcq_node_t records with vld4, then permute the survivor origins with a byte
// table lookup. Clamping and packing are done in parallel.
static AVM_FORCE_INLINE void update_states_neon_impl(const tcq_node_t *decision,
                                                     int col,
                                                     struct tcq_ctx_t *tcq_ctx) {
  const uint32x4x4_t d0 = vld4q_u32((const uint32_t *)&decision[0]);
  const uint32x4x4_t d1 = vld4q_u32((const uint32_t *)&decision[4]);
  const uint32x4_t info0 = d0.val[3];
  const uint32x4_t info1 = d1.val[3];

  int32x4_t lev0 = vreinterpretq_s32_u32(info0);
  int32x4_t lev1 = vreinterpretq_s32_u32(info1);
  lev0 = vshrq_n_s32(vshlq_n_s32(lev0, 8), 8);
  lev1 = vshrq_n_s32(vshlq_n_s32(lev1, 8), 8);
  const int32x4_t zero = vdupq_n_s32(0);
  const int32x4_t max_lev = vdupq_n_s32(MAX_VAL_BR_CTX);
  lev0 = vminq_s32(vmaxq_s32(lev0, zero), max_lev);
  lev1 = vminq_s32(vmaxq_s32(lev1, zero), max_lev);
  const int16x8_t lev16 = vcombine_s16(vmovn_s32(lev0), vmovn_s32(lev1));
  vst1_u8(tcq_ctx->lev_new[col], vmovn_u16(vreinterpretq_u16_s16(lev16)));

  const int32x4_t prev0 = vshrq_n_s32(vreinterpretq_s32_u32(info0), 24);
  const int32x4_t prev1 = vshrq_n_s32(vreinterpretq_s32_u32(info1), 24);
  const int16x8_t prev16 = vcombine_s16(vmovn_s32(prev0), vmovn_s32(prev1));
  const int8x8_t prev8 = vmovn_s16(prev16);
  vst1_s8(tcq_ctx->prev_st[col], prev8);

  const uint8x8_t orig = vld1_u8((const uint8_t *)tcq_ctx->orig_st);
  const uint8x8_t prev_u8 = vreinterpret_u8_s8(prev8);
  const uint8x8_t mapped = vtbl1_u8(orig, prev_u8);
  const uint8x8_t is_neg = vcge_u8(prev_u8, vdup_n_u8(0x80));
  vst1_u8((uint8_t *)tcq_ctx->orig_st,
          vbsl_u8(is_neg, vdup_n_u8(0xff), mapped));
}

static AVM_FORCE_INLINE void get_coeff_ctx_neon_impl(
    const struct tcq_ctx_t *tcq_ctx, int col,
    struct tcq_coeff_ctx_t *coeff_ctx) {
  const uint8x8_t orig = vld1_u8((const uint8_t *)tcq_ctx->orig_st);
  const uint8x8_t mag = vld1_u8(tcq_ctx->ctx[col]);
  vst1_u8(coeff_ctx->coef, vtbl1_u8(mag, orig));
}

void av2_update_states_neon(const tcq_node_t *decision, int col,
                            struct tcq_ctx_t *tcq_ctx) {
  update_states_neon_impl(decision, col, tcq_ctx);
}

void av2_get_coeff_ctx_neon(const struct tcq_ctx_t *tcq_ctx, int col,
                            struct tcq_coeff_ctx_t *coeff_ctx) {
  get_coeff_ctx_neon_impl(tcq_ctx, col, coeff_ctx);
}
#endif

static AVM_FORCE_INLINE void tcq_update_states(const tcq_node_t *decision,
                                               int col,
                                               struct tcq_ctx_t *tcq_ctx) {
#if HAVE_NEON
  update_states_neon_impl(decision, col, tcq_ctx);
#else
  av2_update_states_c(decision, col, tcq_ctx);
#endif
}

static AVM_FORCE_INLINE void tcq_get_coeff_ctx(const struct tcq_ctx_t *tcq_ctx,
                                               int col,
                                               struct tcq_coeff_ctx_t *coeff_ctx) {
#if HAVE_NEON
  get_coeff_ctx_neon_impl(tcq_ctx, col, coeff_ctx);
#else
  av2_get_coeff_ctx_c(tcq_ctx, col, coeff_ctx);
#endif
}


static AVM_FORCE_INLINE void tcq_decide_states_q1(
    const struct tcq_node_t *prev, const struct tcq_rate_t *rd,
    const struct prequant_t *pq, int limits, int try_eob, int64_t rdmult,
    struct tcq_node_t *decision) {
#if HAVE_NEON
  decide_states_q1_neon_impl(prev, rd, pq, limits, try_eob, rdmult, decision);
#else
  av2_decide_states_q1_c(prev, rd, pq, limits, try_eob, rdmult, decision);
#endif
}

static AVM_FORCE_INLINE void tcq_decide_states(
    const struct tcq_node_t *prev, const struct tcq_rate_t *rd,
    const struct prequant_t *pq, int limits, int try_eob, int64_t rdmult,
    struct tcq_node_t *decision) {
#if HAVE_NEON
  decide_states_neon_impl(prev, rd, pq, limits, try_eob, rdmult, decision);
#else
  av2_decide_states_c(prev, rd, pq, limits, try_eob, rdmult, decision);
#endif
}

static AVM_FORCE_INLINE void tcq_rate_dist_def_luma_q1(
    const struct tcq_param_t *p, const struct prequant_t *pq,
    const struct tcq_coeff_ctx_t *coeff_ctx, int blk_pos, int diag_ctx,
    int eob_rate, struct tcq_rate_t *rd) {
#if HAVE_NEON
  rate_dist_def_luma_q1_neon_impl(p, pq, coeff_ctx, blk_pos, diag_ctx, eob_rate,
                                  rd);
#else
  av2_get_rate_dist_def_luma_q1_c(p, pq, coeff_ctx, blk_pos, diag_ctx, eob_rate,
                                  rd);
#endif
}

static AVM_FORCE_INLINE void tcq_rate_dist_def_luma(
    const struct tcq_param_t *p, const struct prequant_t *pq,
    const struct tcq_coeff_ctx_t *coeff_ctx, int blk_pos, int diag_ctx,
    int eob_rate, struct tcq_rate_t *rd) {
#if HAVE_NEON
  rate_dist_def_luma_neon_impl(p, pq, coeff_ctx, blk_pos, diag_ctx, eob_rate,
                               rd);
#else
  av2_get_rate_dist_def_luma_c(p, pq, coeff_ctx, blk_pos, diag_ctx, eob_rate,
                               rd);
#endif
}

static AVM_FORCE_INLINE void tcq_rate_dist_lf_luma_q1(
    const struct tcq_param_t *p, const struct prequant_t *pq,
    const struct tcq_coeff_ctx_t *coeff_ctx, int blk_pos, int diag_ctx,
    int eob_rate, int coeff_sign, struct tcq_rate_t *rd) {
#if HAVE_NEON
  rate_dist_lf_luma_q1_neon_impl(p, pq, coeff_ctx, blk_pos, diag_ctx, eob_rate,
                                 coeff_sign, rd);
#else
  av2_get_rate_dist_lf_luma_q1_c(p, pq, coeff_ctx, blk_pos, diag_ctx, eob_rate,
                                 coeff_sign, rd);
#endif
}

static AVM_FORCE_INLINE void tcq_rate_dist_lf_luma(
    const struct tcq_param_t *p, const struct prequant_t *pq,
    const struct tcq_coeff_ctx_t *coeff_ctx, int blk_pos, int diag_ctx,
    int eob_rate, int coeff_sign, struct tcq_rate_t *rd) {
#if HAVE_NEON
  rate_dist_lf_luma_neon_impl(p, pq, coeff_ctx, blk_pos, diag_ctx, eob_rate,
                              coeff_sign, rd);
#else
  av2_get_rate_dist_lf_luma_c(p, pq, coeff_ctx, blk_pos, diag_ctx, eob_rate,
                              coeff_sign, rd);
#endif
}

static AVM_FORCE_INLINE void tcq_simplify_coeff_ctx(tcq_coeff_ctx_t *coeff_ctx) {
#if HAVE_NEON
  const uint8x8_t v = vld1_u8(coeff_ctx->coef);
  const uint8_t lo = vminv_u8(v);
  const uint8_t hi = vmaxv_u8(v);
  if (hi - lo <= 1) {
    const uint8x8_t eq = vceq_u8(v, vdup_n_u8(lo));
    const int nlo = vaddv_u8(vshr_n_u8(eq, 7));
    vst1_u8(coeff_ctx->coef, vdup_n_u8(nlo >= 4 ? lo : hi));
  }
#else
  uint8_t lo = 255, hi = 0;
  for (int i = 0; i < TCQ_MAX_STATES; i++) {
    const uint8_t c = coeff_ctx->coef[i];
    if (c < lo) lo = c;
    if (c > hi) hi = c;
  }
  if (hi - lo <= 1) {
    int nlo = 0;
    for (int i = 0; i < TCQ_MAX_STATES; i++) nlo += coeff_ctx->coef[i] == lo;
    const uint8_t modal = nlo >= TCQ_MAX_STATES / 2 ? lo : hi;
    for (int i = 0; i < TCQ_MAX_STATES; i++) coeff_ctx->coef[i] = modal;
  }
#endif
}

static AVM_FORCE_INLINE void tcq_diag_q1_step(
    const tcq_param_t *p, tcq_ctx_t *tcq_ctx, tcq_node_t *trellis, int sp,
    int bp, int cur_col, int lf, int diag_ctx, int eob_rate, int coeff_sign,
    int try_eob, int64_t rdmult, tran_low_t abs_tc, tran_low_t orig_q,
    int use_cache, const tcq_q1_dq_t *q1_dq, int dqv) {
  tcq_node_t *decision = &trellis[sp << TCQ_N_STATES_LOG];
  tcq_node_t *prev_decision = &decision[TCQ_N_STATES];
  prequant_t pqData;
  pqData.orig_qIdx = orig_q;
  tcq_coeff_ctx_t coeff_ctx;
  tcq_get_coeff_ctx(tcq_ctx, cur_col, &coeff_ctx);
  if (p->leaf) tcq_simplify_coeff_ctx(&coeff_ctx);
  coeff_ctx.coef_eob = get_lower_levels_ctx_eob(p->bwl, p->txb_height, sp);
  tcq_rate_t rd;
  if (use_cache) {
    tcq_pre_quant_q1_cached(abs_tc, &pqData, q1_dq);
  } else {
    av2_pre_quant_q1_c(p->tcoeff[bp], &pqData, p->quant, dqv, p->log_scale,
                       sp);
  }
  if (lf) {
    tcq_rate_dist_lf_luma_q1(p, &pqData, &coeff_ctx, bp, diag_ctx, eob_rate,
                             coeff_sign, &rd);
  } else {
    tcq_rate_dist_def_luma_q1(p, &pqData, &coeff_ctx, bp, diag_ctx, eob_rate,
                              &rd);
  }
  tcq_decide_states_q1(prev_decision, &rd, &pqData, lf, try_eob, rdmult,
                       decision);
  tcq_update_states(decision, cur_col, tcq_ctx);
}

// Immutable scan-to-diagonal descriptors.  Each 2D transform diagonal is a
// contiguous run of scan positions; storing the geometry and contexts once per
// (tx_size) removes the per-diagonal scan lookup, shifts and context math.
typedef struct {
  uint16_t lo;
  uint16_t hi;
  uint16_t blk_pos;
  uint16_t ctx_def;
  uint16_t ctx_lf;
  uint8_t row;
  uint8_t col;
  uint8_t count;
  uint8_t lf;
} tcq_diag_desc_t;

#define TCQ_MAX_DIAGS 128
typedef struct {
  tcq_diag_desc_t desc[TCQ_MAX_DIAGS];
  uint8_t diag_of_pos[MAX_TRELLIS];
  int n_diags;
} tcq_diag_table_t;

static tcq_diag_table_t g_tcq_diag_tables[TX_SIZES_ALL];
static _Atomic int g_tcq_diag_ready[TX_SIZES_ALL];

static const tcq_diag_table_t *tcq_get_diag_table(TX_SIZE tx_size, int width,
                                                  int height) {
  if (atomic_load_explicit(&g_tcq_diag_ready[tx_size], memory_order_acquire) !=
      2) {
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(
            &g_tcq_diag_ready[tx_size], &expected, 1, memory_order_acq_rel,
            memory_order_acquire)) {
      tcq_diag_table_t *const table = &g_tcq_diag_tables[tx_size];
      int lo = 0;
      int d = 0;
      for (int diag = 0; diag < width + height - 1; diag++) {
        const int rmin = AVMMAX(0, diag - (width - 1));
        const int rmax = AVMMIN(height - 1, diag);
        const int count = rmax - rmin + 1;
        const int hi = lo + count - 1;
        const int c = diag - rmin;
        const int blk_pos = rmin * width + c;
        tcq_diag_desc_t *const ds = &table->desc[d];
        ds->lo = (uint16_t)lo;
        ds->hi = (uint16_t)hi;
        ds->blk_pos = (uint16_t)blk_pos;
        ds->row = (uint8_t)rmin;
        ds->col = (uint8_t)c;
        ds->count = (uint8_t)count;
        ds->lf = (uint8_t)(hi >= 10);
        int ctx_def;
        if (blk_pos == 0) {
          ctx_def = 0;
        } else if (diag < 6) {
          ctx_def = 0;
        } else if (diag < 8) {
          ctx_def = 5;
        } else {
          ctx_def = 10;
        }
        int ctx_lf;
        if (blk_pos == 0) {
          ctx_lf = 0;
        } else if (diag < 2) {
          ctx_lf = 9;
        } else {
          ctx_lf = 16;
        }
        if (lo > 0) ctx_lf += 7 << 8;
        ds->ctx_def = (uint16_t)ctx_def;
        ds->ctx_lf = (uint16_t)ctx_lf;
        for (int pos = lo; pos <= hi && pos < MAX_TRELLIS; pos++) {
          table->diag_of_pos[pos] = (uint8_t)d;
        }
        lo = hi + 1;
        d++;
      }
      table->n_diags = d;
      atomic_store_explicit(&g_tcq_diag_ready[tx_size], 2,
                            memory_order_release);
    } else {
      while (atomic_load_explicit(&g_tcq_diag_ready[tx_size],
                                  memory_order_acquire) != 2) {
      }
    }
  }
  return &g_tcq_diag_tables[tx_size];
}

#if HAVE_NEON
// Gather four diagonal magnitudes, form the 64-bit product with the AC quant
// step and shift them together.  Only complete groups reach this path, so all
// four scan positions use quant[1] and the DC lane is never included.
static AVM_FORCE_INLINE void tcq_gather_prequant4(
    const tran_low_t *tcoeff, int blk_pos, int blk_pos_inc, int q_ac, int shift,
    tran_low_t *abs_tc, tran_low_t *orig_q) {
  int32x4_t vt = vdupq_n_s32(0);
  vt = vsetq_lane_s32(tcoeff[blk_pos], vt, 0);
  vt = vsetq_lane_s32(tcoeff[blk_pos + blk_pos_inc], vt, 1);
  vt = vsetq_lane_s32(tcoeff[blk_pos + 2 * blk_pos_inc], vt, 2);
  vt = vsetq_lane_s32(tcoeff[blk_pos + 3 * blk_pos_inc], vt, 3);
  const int32x4_t va = vabsq_s32(vt);
  const int32x4_t vq = vdupq_n_s32(q_ac);
  const int64x2_t sh = vdupq_n_s64(-shift);
  int64x2_t prod_lo = vmull_s32(vget_low_s32(va), vget_low_s32(vq));
  int64x2_t prod_hi = vmull_s32(vget_high_s32(va), vget_high_s32(vq));
  prod_lo = vshlq_s64(prod_lo, sh);
  prod_hi = vshlq_s64(prod_hi, sh);
  const int32x2_t q_lo = vmovn_s64(prod_lo);
  const int32x2_t q_hi = vmovn_s64(prod_hi);
  vst1q_s32((int32_t *)abs_tc, va);
  vst1q_s32((int32_t *)orig_q, vcombine_s32(q_lo, q_hi));
}

// Gather the shared full 4-row groups of four neighboring top-left diagonals
// with four contiguous row loads and a 4x4 transpose.  Lane j holds the
// diagonal (diag_idx - 3 + j), preserving the scan order along each diagonal.
static AVM_FORCE_INLINE void tcq_prefetch_tile(const tran_low_t *tcoeff,
                                               int width, int diag_idx,
                                               int quant_ac, int shift,
                                               int ng,
                                               int32_t abs_buf[4][16][4],
                                               int32_t orig_buf[4][16][4]) {
  const int base_col = diag_idx - 3;
  const int32x4_t vq = vdupq_n_s32(quant_ac);
  const int64x2_t sh = vdupq_n_s64(-shift);
  for (int g = 0; g < ng; g++) {
    const int r0 = g << 2;
    int32x4_t rv[4];
    for (int i = 0; i < 4; i++) {
      const int r = r0 + i;
      const int col = base_col - r;
      rv[i] = vld1q_s32((const int32_t *)&tcoeff[r * width + col]);
    }
    const int32x4_t t0 = vtrn1q_s32(rv[0], rv[1]);
    const int32x4_t t1 = vtrn2q_s32(rv[0], rv[1]);
    const int32x4_t t2 = vtrn1q_s32(rv[2], rv[3]);
    const int32x4_t t3 = vtrn2q_s32(rv[2], rv[3]);
    int32x4_t cols[4];
    cols[0] = vreinterpretq_s32_s64(
        vtrn1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
    cols[1] = vreinterpretq_s32_s64(
        vtrn1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
    cols[2] = vreinterpretq_s32_s64(
        vtrn2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
    cols[3] = vreinterpretq_s32_s64(
        vtrn2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
    for (int j = 0; j < 4; j++) {
      const int32x4_t va = vabsq_s32(cols[j]);
      int64x2_t prod_lo = vmull_s32(vget_low_s32(va), vget_low_s32(vq));
      int64x2_t prod_hi = vmull_s32(vget_high_s32(va), vget_high_s32(vq));
      prod_lo = vshlq_s64(prod_lo, sh);
      prod_hi = vshlq_s64(prod_hi, sh);
      vst1q_s32(abs_buf[j][g], va);
      vst1q_s32(orig_buf[j][g],
                vcombine_s32(vmovn_s64(prod_lo), vmovn_s64(prod_hi)));
    }
  }
}
#endif

// TCQ 8-state for a 2D luma block. Dispatch this whole loop once per block so
// SIMD implementations do not pay indirect-call overhead for every kernel at
// every coefficient.
void av2_trellis_loop_diagonal_st8_c(const tcq_param_t *p, int scan_hi,
                                     int scan_lo, tcq_ctx_t *tcq_ctx,
                                     tcq_node_t *trellis) {
  int plane = p->plane;
  int log_scale = p->log_scale;
  int try_eob = p->sharpness == 0;
  int64_t rdmult = p->rdmult;
  const int16_t *scan = p->scan;
  const tran_low_t *tcoeff = p->tcoeff;
  const int32_t *quant = p->quant;
  const int32_t *dequant = p->dequant;
  const qm_val_t *iqmatrix = p->iqmatrix;
  const uint16_t *block_eob_rate = p->block_eob_rate;
  int bwl = p->bwl;
  int height = p->txb_height;
  assert(plane == 0);
  assert(p->tx_class == TX_CLASS_2D);
  (void)plane;

  int dc_coeff_sign = tcoeff[0] < 0;
  int blk_pos_inc = (1 << bwl) - 1;
  int blk_pos, row, col;
  int shift = 16 - log_scale + QUANT_FP_BITS;

  tcq_q1_dq_t q1_dc, q1_ac;
  const int plain_dequant = iqmatrix == NULL;
  if (plain_dequant) {
    tcq_q1_get_cached(dequant[0], log_scale, &tcq_q1_dc_cache, &q1_dc);
    tcq_q1_get_cached(dequant[1], log_scale, &tcq_q1_ac_cache, &q1_ac);
  }
  const tcq_diag_table_t *const diag_tab =
      tcq_get_diag_table(p->tx_size, 1 << bwl, height);
  int diag_idx = scan_hi >= 0 ? diag_tab->diag_of_pos[scan_hi] : 0;
#if HAVE_NEON
  int batch_base = -1;
  int batch_ng = 0;
  const int width = 1 << bwl;
  int32_t batch_abs[4][16][4] __attribute__((aligned(16)));
  int32_t batch_orig[4][16][4] __attribute__((aligned(16)));
#endif

  // Handle default region.
  while (scan_hi >= 10) {
    const tcq_diag_desc_t *const dd = &diag_tab->desc[diag_idx];
    const int delta = dd->hi - scan_hi;
    blk_pos = dd->blk_pos + delta * blk_pos_inc;
    row = dd->row + delta;
    col = dd->col - delta;
    scan_lo = dd->lo;
    int lf = 0;
    int diag_ctx = dd->ctx_def;
    assert(scan_lo >= 0);
#if HAVE_NEON
    if (batch_base >= 0 && diag_idx < batch_base - 3) batch_base = -1;
    if (batch_base < 0 && delta == 0 && diag_idx >= 6 && diag_idx < width &&
        diag_idx < height) {
      batch_base = diag_idx;
      batch_ng = (diag_idx - 2) >> 2;
      tcq_prefetch_tile(tcoeff, width, diag_idx, quant[1], shift, batch_ng,
                        batch_abs, batch_orig);
    }
#endif

    for (int scan_pos = scan_hi; scan_pos >= scan_lo;) {
      const int n = AVMMIN(4, scan_pos - scan_lo + 1);
      tran_low_t abs_tc[4];
      tran_low_t orig_q[4];
      int dqv_v[4];
#if HAVE_NEON
      if (batch_base >= 0 && n == 4 && (row & 3) == 0 &&
          (row >> 2) < batch_ng && diag_idx <= batch_base &&
          diag_idx >= batch_base - 3) {
        const int slot = diag_idx - (batch_base - 3);
        const int g = row >> 2;
        vst1q_s32((int32_t *)abs_tc, vld1q_s32(batch_abs[slot][g]));
        vst1q_s32((int32_t *)orig_q, vld1q_s32(batch_orig[slot][g]));
        if (!plain_dequant) {
          for (int k = 0; k < n; k++) {
            const int sp = scan_pos - k;
            dqv_v[k] = get_dqv(dequant, scan[sp], iqmatrix);
          }
        }
      } else if (n == 4) {
        tcq_gather_prequant4(tcoeff, blk_pos, blk_pos_inc, quant[1], shift,
                             abs_tc, orig_q);
        if (!plain_dequant) {
          for (int k = 0; k < n; k++) {
            const int sp = scan_pos - k;
            dqv_v[k] = get_dqv(dequant, scan[sp], iqmatrix);
          }
        }
      } else
#endif
      {
        for (int k = 0; k < n; k++) {
          const int sp = scan_pos - k;
          const int bp = blk_pos + k * blk_pos_inc;
          abs_tc[k] = abs(tcoeff[bp]);
          orig_q[k] =
              (tran_low_t)(((int64_t)abs_tc[k] * quant[sp != 0]) >> shift);
          if (!plain_dequant) dqv_v[k] = get_dqv(dequant, scan[sp], iqmatrix);
        }
      }
      int all_q1;
#if HAVE_NEON
      if (n == 4) {
        const int32x4_t vq = vld1q_s32((const int32_t *)orig_q);
        all_q1 = vmaxvq_s32(vq) < 2;
      } else
#endif
      {
        all_q1 = 1;
        for (int k = 0; k < n; k++) all_q1 &= orig_q[k] < 2;
      }
      if (all_q1) {
        if (plain_dequant) {
          for (int k = 0; k < n; k++) {
            const int sp = scan_pos - k;
            const int bp = blk_pos + k * blk_pos_inc;
            tcq_diag_q1_step(p, tcq_ctx, trellis, sp, bp, col - k, 0,
                             diag_ctx, block_eob_rate[sp], 0, try_eob, rdmult,
                             abs_tc[k], orig_q[k], 1, &q1_ac, 0);
          }
        } else {
          for (int k = 0; k < n; k++) {
            const int sp = scan_pos - k;
            const int bp = blk_pos + k * blk_pos_inc;
            tcq_diag_q1_step(p, tcq_ctx, trellis, sp, bp, col - k, 0,
                             diag_ctx, block_eob_rate[sp], 0, try_eob, rdmult,
                             abs_tc[k], orig_q[k], 0, NULL, dqv_v[k]);
          }
        }
      } else {
        for (int k = 0; k < n; k++) {
          const int sp = scan_pos - k;
          const int bp = blk_pos + k * blk_pos_inc;
          const int cur_col = col - k;
          tcq_node_t *decision = &trellis[sp << TCQ_N_STATES_LOG];
          tcq_node_t *prev_decision = &decision[TCQ_N_STATES];

          prequant_t pqData;
          pqData.orig_qIdx = orig_q[k];

          // Get coeff contexts
          tcq_coeff_ctx_t coeff_ctx;
          tcq_get_coeff_ctx(tcq_ctx, cur_col, &coeff_ctx);
          if (p->leaf) tcq_simplify_coeff_ctx(&coeff_ctx);
          coeff_ctx.coef_eob = get_lower_levels_ctx_eob(bwl, height, sp);
          int eob_rate = block_eob_rate[sp];
          tcq_rate_t rd;

          if (orig_q[k] < 2) {
            if (plain_dequant) {
              // The default region never contains DC (sp == 0).
              tcq_pre_quant_q1_cached(abs_tc[k], &pqData, &q1_ac);
            } else {
              av2_pre_quant_q1_c(tcoeff[bp], &pqData, quant, dqv_v[k],
                                 log_scale, sp);
            }
            tcq_rate_dist_def_luma_q1(p, &pqData, &coeff_ctx, bp, diag_ctx,
                                      eob_rate, &rd);
            tcq_decide_states_q1(prev_decision, &rd, &pqData, lf, try_eob,
                                 rdmult, decision);
          } else {
            av2_pre_quant_c(tcoeff[bp], &pqData, quant,
                            plain_dequant ? dequant[1] : dqv_v[k], log_scale,
                            sp);
            tcq_rate_dist_def_luma(p, &pqData, &coeff_ctx, bp, diag_ctx,
                                   eob_rate, &rd);

            tcq_decide_states(prev_decision, &rd, &pqData, lf, try_eob, rdmult,
                              decision);
          }

          tcq_update_states(decision, cur_col, tcq_ctx);
        }
      }
      scan_pos -= n;
      blk_pos += n * blk_pos_inc;
      col -= n;
      row += n;
    }
    av2_update_nbr_diagonal(tcq_ctx, row - 1, col + 1, bwl);
    scan_hi = scan_lo - 1;
    diag_idx--;
  }
  // Handle LF region.
  while (scan_hi >= 0) {
    const tcq_diag_desc_t *const dd = &diag_tab->desc[diag_idx];
    const int delta = dd->hi - scan_hi;
    blk_pos = dd->blk_pos + delta * blk_pos_inc;
    row = dd->row + delta;
    col = dd->col - delta;
    scan_lo = dd->lo;
    int lf = 1;
    int diag_ctx = dd->ctx_lf;
    assert(scan_lo >= 0);
#if HAVE_NEON
    if (batch_base >= 0 && diag_idx < batch_base - 3) batch_base = -1;
    if (batch_base < 0 && delta == 0 && diag_idx >= 6 && diag_idx < width &&
        diag_idx < height) {
      batch_base = diag_idx;
      batch_ng = (diag_idx - 2) >> 2;
      tcq_prefetch_tile(tcoeff, width, diag_idx, quant[1], shift, batch_ng,
                        batch_abs, batch_orig);
    }
#endif

    for (int scan_pos = scan_hi; scan_pos >= scan_lo;) {
      const int n = AVMMIN(4, scan_pos - scan_lo + 1);
      tran_low_t abs_tc[4];
      tran_low_t orig_q[4];
      int dqv_v[4];
#if HAVE_NEON
      if (batch_base >= 0 && n == 4 && (row & 3) == 0 &&
          (row >> 2) < batch_ng && diag_idx <= batch_base &&
          diag_idx >= batch_base - 3) {
        const int slot = diag_idx - (batch_base - 3);
        const int g = row >> 2;
        vst1q_s32((int32_t *)abs_tc, vld1q_s32(batch_abs[slot][g]));
        vst1q_s32((int32_t *)orig_q, vld1q_s32(batch_orig[slot][g]));
        if (!plain_dequant) {
          for (int k = 0; k < n; k++) {
            const int sp = scan_pos - k;
            dqv_v[k] = get_dqv(dequant, scan[sp], iqmatrix);
          }
        }
      } else if (n == 4) {
        tcq_gather_prequant4(tcoeff, blk_pos, blk_pos_inc, quant[1], shift,
                             abs_tc, orig_q);
        if (!plain_dequant) {
          for (int k = 0; k < n; k++) {
            const int sp = scan_pos - k;
            dqv_v[k] = get_dqv(dequant, scan[sp], iqmatrix);
          }
        }
      } else
#endif
      {
        for (int k = 0; k < n; k++) {
          const int sp = scan_pos - k;
          const int bp = blk_pos + k * blk_pos_inc;
          abs_tc[k] = abs(tcoeff[bp]);
          orig_q[k] =
              (tran_low_t)(((int64_t)abs_tc[k] * quant[sp != 0]) >> shift);
          if (!plain_dequant) dqv_v[k] = get_dqv(dequant, scan[sp], iqmatrix);
        }
      }
      int all_q1;
#if HAVE_NEON
      if (n == 4) {
        const int32x4_t vq = vld1q_s32((const int32_t *)orig_q);
        all_q1 = vmaxvq_s32(vq) < 2;
      } else
#endif
      {
        all_q1 = 1;
        for (int k = 0; k < n; k++) all_q1 &= orig_q[k] < 2;
      }
      if (all_q1) {
        if (plain_dequant) {
          for (int k = 0; k < n; k++) {
            const int sp = scan_pos - k;
            const int bp = blk_pos + k * blk_pos_inc;
            tcq_diag_q1_step(p, tcq_ctx, trellis, sp, bp, col - k, 1,
                             diag_ctx, block_eob_rate[sp], dc_coeff_sign,
                             try_eob, rdmult, abs_tc[k], orig_q[k], 1,
                             sp == 0 ? &q1_dc : &q1_ac, 0);
          }
        } else {
          for (int k = 0; k < n; k++) {
            const int sp = scan_pos - k;
            const int bp = blk_pos + k * blk_pos_inc;
            tcq_diag_q1_step(p, tcq_ctx, trellis, sp, bp, col - k, 1,
                             diag_ctx, block_eob_rate[sp], dc_coeff_sign,
                             try_eob, rdmult, abs_tc[k], orig_q[k], 0, NULL,
                             dqv_v[k]);
          }
        }
      } else {
        for (int k = 0; k < n; k++) {
          const int sp = scan_pos - k;
          const int bp = blk_pos + k * blk_pos_inc;
          const int cur_col = col - k;
          tcq_node_t *decision = &trellis[sp << TCQ_N_STATES_LOG];
          tcq_node_t *prev_decision = &decision[TCQ_N_STATES];

          prequant_t pqData;
          pqData.orig_qIdx = orig_q[k];

          // Get coeff contexts
          tcq_coeff_ctx_t coeff_ctx;
          tcq_get_coeff_ctx(tcq_ctx, cur_col, &coeff_ctx);
          if (p->leaf) tcq_simplify_coeff_ctx(&coeff_ctx);
          coeff_ctx.coef_eob = get_lower_levels_ctx_eob(bwl, height, sp);
          int eob_rate = block_eob_rate[sp];
          tcq_rate_t rd;

          if (orig_q[k] < 2) {
            if (plain_dequant) {
              tcq_pre_quant_q1_cached(abs_tc[k], &pqData,
                                      sp == 0 ? &q1_dc : &q1_ac);
            } else {
              av2_pre_quant_q1_c(tcoeff[bp], &pqData, quant, dqv_v[k],
                                 log_scale, sp);
            }
            tcq_rate_dist_lf_luma_q1(p, &pqData, &coeff_ctx, bp, diag_ctx,
                                     eob_rate, dc_coeff_sign, &rd);
            tcq_decide_states_q1(prev_decision, &rd, &pqData, lf, try_eob,
                                 rdmult, decision);
          } else {
            // Calculate rate and distortion.
            av2_pre_quant_c(tcoeff[bp], &pqData, quant,
                            plain_dequant ? (sp == 0 ? dequant[0] : dequant[1])
                                          : dqv_v[k],
                            log_scale, sp);
            tcq_rate_dist_lf_luma(p, &pqData, &coeff_ctx, bp, diag_ctx,
                                  eob_rate, dc_coeff_sign, &rd);
            tcq_decide_states(prev_decision, &rd, &pqData, lf, try_eob, rdmult,
                              decision);
          }

          tcq_update_states(decision, cur_col, tcq_ctx);
        }
      }
      scan_pos -= n;
      blk_pos += n * blk_pos_inc;
      col -= n;
      row += n;
    }
    if (scan_hi != 0) {
      av2_update_nbr_diagonal(tcq_ctx, row - 1, col + 1, bwl);
    }
    scan_hi = scan_lo - 1;
    diag_idx--;
  }
}

// Pre-calculate eob bits (rate) for each EOB candidate position from 1
// to the initial eob location. Store rate in array block_eob_rate[],
// starting with index.
void av2_calc_block_eob_rate_c(struct macroblock *x, int plane, TX_SIZE tx_size,
                               int eob, uint16_t *block_eob_rate) {
  const MACROBLOCKD *xd = &x->e_mbd;
  const MB_MODE_INFO *mbmi = xd->mi[0];
  const int is_inter = is_inter_block(mbmi, xd->tree_type);
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  const CoeffCosts *coeff_costs = &x->coeff_costs;
  const LV_MAP_COEFF_COST *txb_costs =
      &coeff_costs->coeff_costs[txs_ctx][plane_type];
  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const LV_MAP_EOB_COST *txb_eob_costs =
      &coeff_costs->eob_costs[eob_multi_size][plane_type];

  const int *tbl_eob_cost = txb_eob_costs->eob_cost[is_inter];

  block_eob_rate[0] = tbl_eob_cost[0];
  block_eob_rate[1] = tbl_eob_cost[1];
  int scan_pos = 2;
  int n_offset_bits = 0;
  while (scan_pos < eob) {
    int eob_pt_low = AVMMIN(2 + n_offset_bits, EOB_PT_INDEX_COUNT - 1);
    int eob_pt_rate = tbl_eob_cost[eob_pt_low];
    if (eob_multi_size == 4 && (eob_pt_low == EOB_PT_INDEX_COUNT - 1))
      eob_pt_rate += av2_cost_literal(1);
    else if (eob_multi_size > 4 && (eob_pt_low == EOB_PT_INDEX_COUNT - 1))
      eob_pt_rate += av2_cost_literal(2);
    for (int bit = 0; bit < 2; bit++) {
      int eob_ctx = n_offset_bits;
      int extra_bit_rate = txb_costs->eob_extra_cost[eob_ctx][bit];
      int eob_rate =
          eob_pt_rate + extra_bit_rate + av2_cost_literal(n_offset_bits);
      for (int i = 0; i < (1 << n_offset_bits); i++) {
        block_eob_rate[scan_pos++] = eob_rate;
      }
    }
    n_offset_bits++;
  }
}

// Cached equivalent of av2_calc_block_eob_rate_c().  The generated values for
// scan positions below eob do not depend on eob, so each (size, plane, inter,
// entropy context) run is extended only when a larger EOB is requested.  The
// cache is invalidated when the coefficient cost tables that feed it refresh.
static const uint16_t *tcq_get_block_eob_rate(struct macroblock *x, int plane,
                                              TX_SIZE tx_size, int eob,
                                              int is_inter) {
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  const int eob_multi_size = txsize_log2_minus4[tx_size];
  CoeffCosts *const coeff_costs = &x->coeff_costs;
  const LV_MAP_COEFF_COST *const txb_costs =
      &coeff_costs->coeff_costs[txs_ctx][plane_type];
  const LV_MAP_EOB_COST *const txb_eob_costs =
      &coeff_costs->eob_costs[eob_multi_size][plane_type];
  const int *const tbl_eob_cost = txb_eob_costs->eob_cost[is_inter];
  EobRateCache *const cache = &coeff_costs->eob_rate_cache;

  if (cache->generation == 0) {
    memset(cache->filled, 0, sizeof(cache->filled));
    cache->generation = 1;
  }
  EobRateSlice *const slice =
      &cache->filled[txs_ctx][plane_type][is_inter][eob_multi_size];
  if (slice->generation != cache->generation) {
    slice->generation = cache->generation;
    slice->filled = 0;
  }

  const int offset = ((1 << eob_multi_size) - 1) << 4;
  uint16_t *const out = &cache->rate[txs_ctx][plane_type][is_inter][offset];
  int scan_pos = slice->filled;
  if (scan_pos >= eob) return out;

  int n_offset_bits;
  if (scan_pos < 2) {
    out[0] = tbl_eob_cost[0];
    out[1] = tbl_eob_cost[1];
    scan_pos = 2;
    n_offset_bits = 0;
  } else if (scan_pos == 2) {
    n_offset_bits = 0;
  } else {
    // The filled endpoint is always a power of two >= 4.
    n_offset_bits = get_msb((unsigned int)scan_pos) - 1;
  }

  while (scan_pos < eob) {
    int eob_pt_low = AVMMIN(2 + n_offset_bits, EOB_PT_INDEX_COUNT - 1);
    int eob_pt_rate = tbl_eob_cost[eob_pt_low];
    if (eob_multi_size == 4 && (eob_pt_low == EOB_PT_INDEX_COUNT - 1))
      eob_pt_rate += av2_cost_literal(1);
    else if (eob_multi_size > 4 && (eob_pt_low == EOB_PT_INDEX_COUNT - 1))
      eob_pt_rate += av2_cost_literal(2);
    for (int bit = 0; bit < 2; bit++) {
      int eob_ctx = n_offset_bits;
      int extra_bit_rate = txb_costs->eob_extra_cost[eob_ctx][bit];
      int eob_rate =
          eob_pt_rate + extra_bit_rate + av2_cost_literal(n_offset_bits);
      const int run = 1 << n_offset_bits;
#if HAVE_NEON
      int i = 0;
      if (run >= 8) {
        const uint16x8_t eob_rate_vec = vdupq_n_u16((uint16_t)eob_rate);
        for (; i + 8 <= run; i += 8) {
          vst1q_u16(&out[scan_pos + i], eob_rate_vec);
        }
      }
      for (; i < run; i++) out[scan_pos + i] = (uint16_t)eob_rate;
      scan_pos += run;
#else
      for (int i = 0; i < run; i++) {
        out[scan_pos++] = (uint16_t)eob_rate;
      }
#endif
    }
    n_offset_bits++;
  }
  slice->filled = (uint16_t)scan_pos;
  return out;
}

// Determine the best quantization option for each coeff from DC to EOB
int av2_find_best_path_c(const struct tcq_node_t *trellis, const int16_t *scan,
                         const int32_t *dequant, const qm_val_t *iqmatrix,
                         const tran_low_t *tcoeff, int first_scan_pos,
                         int log_scale, tran_low_t *qcoeff, tran_low_t *dqcoeff,
                         int *min_rate, int64_t *min_cost) {
  const int best01 = trellis[0].rdCost <= trellis[1].rdCost ? 0 : 1;
  const int best23 = trellis[2].rdCost <= trellis[3].rdCost ? 2 : 3;
  const int best45 = trellis[4].rdCost <= trellis[5].rdCost ? 4 : 5;
  const int best67 = trellis[6].rdCost <= trellis[7].rdCost ? 6 : 7;
  const int best03 =
      trellis[best01].rdCost <= trellis[best23].rdCost ? best01 : best23;
  const int best47 =
      trellis[best45].rdCost <= trellis[best67].rdCost ? best45 : best67;
  const int best =
      trellis[best03].rdCost <= trellis[best47].rdCost ? best03 : best47;
  int64_t min_path_cost = trellis[best].rdCost;
  int trel_min_rate = trellis[best].rate;
  int prev_id = best;
  if (min_path_cost >= INT64_MAX) {
    min_path_cost = INT64_MAX;
    trel_min_rate = 0;
    prev_id = -2;
  }

  // Backtrack to reconstruct qcoeff / dqcoeff blocks.
  int scan_pos = 0;
  if (!iqmatrix) {
    int dqv = dequant[0];
    int dqv_ac = dequant[1];
    for (; prev_id >= 0; scan_pos++) {
      const tcq_node_t *decision =
          &trellis[(scan_pos << TCQ_N_STATES_LOG) + prev_id];
      prev_id = decision->prevId;
      int abs_level = decision->absLevel;
      int blk_pos = scan[scan_pos];
      if (abs_level == 0) {
        qcoeff[blk_pos] = 0;
        dqcoeff[blk_pos] = 0;
        dqv = dqv_ac;
        continue;
      }
      int sign = -(tcoeff[blk_pos] < 0);
      int q_i = prev_id >= 0 ? tcq_quant(prev_id) : 0;
      int qc = 2 * abs_level - q_i;
      int dqc = (tran_low_t)ROUND_POWER_OF_TWO_64((tran_high_t)qc * dqv,
                                                  QUANT_TABLE_BITS) >>
                log_scale;
      qcoeff[blk_pos] = (abs_level ^ sign) - sign;
      dqcoeff[blk_pos] = (dqc ^ sign) - sign;
      dqv = dqv_ac;
    }
  } else {
    for (; prev_id >= 0; scan_pos++) {
      const tcq_node_t *decision =
          &trellis[(scan_pos << TCQ_N_STATES_LOG) + prev_id];
      prev_id = decision->prevId;
      int abs_level = decision->absLevel;
      int blk_pos = scan[scan_pos];
      if (abs_level == 0) {
        qcoeff[blk_pos] = 0;
        dqcoeff[blk_pos] = 0;
        continue;
      }
      int sign = tcoeff[blk_pos] < 0;
      qcoeff[blk_pos] = sign ? -abs_level : abs_level;
      int dqv = get_dqv(dequant, blk_pos, iqmatrix);
      int q_i = prev_id >= 0 ? tcq_quant(prev_id) : 0;
      int qc = 2 * abs_level - q_i;
      int dqc = (tran_low_t)ROUND_POWER_OF_TWO_64((tran_high_t)qc * dqv,
                                                  QUANT_TABLE_BITS) >>
                log_scale;
      dqcoeff[blk_pos] = sign ? -dqc : dqc;
    }
  }
  int eob = scan_pos;

  for (; scan_pos <= first_scan_pos; scan_pos++) {
    int blk_pos = scan[scan_pos];
    qcoeff[blk_pos] = 0;
    dqcoeff[blk_pos] = 0;
  }

  *min_rate = trel_min_rate;
  *min_cost = min_path_cost;
  return eob;
}

/*
Algorithem description:
Unlike regular scaler quantization, trellis coded quant has dependency on
already coded coeffs in the decoder side. In order to correctly build the
dependency, the encoder creates a trellis and implements dependency in it.

The encoder flow:
1. Start at the first candidate EOB position and proceed towards DC (coeff[0])

2. For each of the states, the RD cost is calculated for each state transition,
keeping the best option out of the 2 (or 3) incoming candidates at each state.
the state quantizer mapping and state transition table are shown below. In
addition, it checks NEW_EOB at each of the coeff position and the next state is
0/4 in this case.

3. After the last coeff is processed, pick the lowest RD cost out of states 0-3
and all_zero, back track until it reaches eob.

* State-quantizer mapping and state transition table *
---------------------------------------------------------
| Current state | Quantizer | Parity of Qk | Next state |
|--------------------------------------------------------
|               |           |    Even      |     0      |
|       0       |     0     |----------------------------
|               |           |    Odd       |     4      |
|--------------------------------------------------------
|               |           |    Even      |     4      |
|       1       |     0     |----------------------------
|               |           |    Odd       |     0      |
|--------------------------------------------------------
|               |           |    Even      |     1      |
|       2       |     1     |----------------------------
|               |           |    Odd       |     5      |
|--------------------------------------------------------
|               |           |    Even      |     5      |
|       3       |     1     |----------------------------
|               |           |    Odd       |     1      |
|--------------------------------------------------------
|               |           |    Even      |     6      |
|       4       |     0     |----------------------------
|               |           |    Odd       |     2      |
|--------------------------------------------------------
|               |           |    Even      |     2      |
|       5       |     0     |----------------------------
|               |           |    Odd       |     6      |
|--------------------------------------------------------
|               |           |    Even      |     7      |
|       6       |     1     |----------------------------
|               |           |    Odd       |     3      |
|--------------------------------------------------------
|               |           |    Even      |     3      |
|       7       |     1     |----------------------------
|               |           |    Odd       |     7      |
|--------------------------------------------------------
*/
int av2_trellis_quant(const struct AV2_COMP *cpi, MACROBLOCK *x, int plane,
                      int block, TX_SIZE tx_size, TX_TYPE tx_type,
                      const TXB_CTX *const txb_ctx, int *rate_cost,
                      int sharpness) {
  MACROBLOCKD *xd = &x->e_mbd;
  const struct macroblock_plane *p = &x->plane[plane];

  const SCAN_ORDER *scan_order = get_scan(tx_size, tx_type.primary_tx);

  const int16_t *scan = scan_order->scan;
  int eob = p->eobs[block];

  const int32_t *dequant = p->dequant_QTX;
  const int32_t *quant = p->quant_fp_QTX;  // quant_QTX

  const qm_val_t *iqmatrix = av2_get_iqmatrix(
      &cpi->common.quant_params, xd, plane, tx_size, tx_type.primary_tx);
  const int block_offset = BLOCK_OFFSET(block);
  tran_low_t *qcoeff = p->qcoeff + block_offset;
  tran_low_t *dqcoeff = p->dqcoeff + block_offset;
  const tran_low_t *tcoeff = p->coeff + block_offset;
  const CoeffCosts *coeff_costs = &x->coeff_costs;

  // This function is not called if eob = 0.
  assert(eob > 0);

  const AV2_COMMON *cm = &cpi->common;
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);

  const TX_CLASS tx_class = tx_type_to_class[tx_type.primary_tx];

  const MB_MODE_INFO *mbmi = xd->mi[0];
  const int bwl = get_txb_bwl(tx_size);
  const int height = get_txb_high(tx_size);
  assert(get_txb_wide(tx_size) == (1 << bwl));

  const int is_inter = is_inter_block(mbmi, xd->tree_type);
  const int bob_code = p->bobs[block];
  const int is_fsc =
      ((cm->seq_params.enable_fsc &&
        xd->mi[0]->fsc_mode[xd->tree_type == CHROMA_PART] &&
        plane == PLANE_TYPE_Y) ||
       use_inter_fsc(&cpi->common, plane, tx_type.primary_tx, is_inter));
  const LV_MAP_COEFF_COST *txb_costs =
      &coeff_costs->coeff_costs[txs_ctx][plane_type];

  const int rshift =
      (sharpness +
       (cpi->oxcf.q_cfg.aq_mode == VARIANCE_AQ && mbmi->segment_id < 4
            ? 7 - mbmi->segment_id
            : 2) +
       (cpi->oxcf.q_cfg.aq_mode != VARIANCE_AQ &&
                cpi->oxcf.q_cfg.deltaq_mode == DELTA_Q_PERCEPTUAL &&
                cm->delta_q_info.delta_q_present_flag && x->sb_energy_level < 0
            ? (3 - x->sb_energy_level)
            : 0));
  int64_t rdmult = av2_compute_rdmult_for_plane(
      x->rdmult, plane_rd_mult[is_inter][plane_type], xd->bd, rshift);

  int si = eob - 1;
  // populate trellis
  assert(si < MAX_TRELLIS);
  tcq_node_t trellis[MAX_TRELLIS * TCQ_MAX_STATES];

  // Precalc block eob rate.
  const uint16_t *block_eob_rate =
      tcq_get_block_eob_rate(x, plane, tx_size, eob, is_inter);

  // Collect TCQ related parameters.
  tcq_param_t param;
  int log_scale = av2_get_tx_scale(tx_size) + 1;
  param.plane = plane;
  param.bwl = bwl;
  param.txb_height = height;
  param.tx_size = tx_size;
  param.tx_class = tx_class;
  param.sharpness = sharpness;
  param.rdmult = rdmult;
  param.log_scale = log_scale;
  param.dc_sign_ctx = txb_ctx->dc_sign_ctx;
  param.scan = scan;
  param.tmp_sign = xd->tmp_sign;
  param.qcoeff = qcoeff;
  param.tcoeff = tcoeff;
  param.quant = quant;
  param.dequant = dequant;
  param.iqmatrix = iqmatrix;
  param.block_eob_rate = block_eob_rate;
  param.txb_costs = txb_costs;
  param.leaf = get_frame_update_type(&cpi->gf_group) == LF_UPDATE;

  const int txb_skip_ctx = txb_ctx->txb_skip_ctx;
  const int pred_mode_ctx =
      (is_inter || mbmi->fsc_mode[xd->tree_type == CHROMA_PART]) ? 1 : 0;
  const int non_skip_cost =
      txb_costs->txb_skip_cost[pred_mode_ctx][txb_skip_ctx][0];
  const int skip_cost =
      txb_costs->txb_skip_cost[pred_mode_ctx][txb_skip_ctx][1];

  // On non-reference frames, screen out blocks whose provisional FP
  // reconstruction is already far from beating the skip flag + EOB price.
  if (get_frame_update_type(&cpi->gf_group) == LF_UPDATE && sharpness == 0 &&
      plane == 0) {
    int64_t dist_gain = 0;
    for (int scan_idx = 0; scan_idx < eob; scan_idx++) {
      const int ci = scan[scan_idx];
      if (dqcoeff[ci] != 0) {
        dist_gain += get_coeff_dist(tcoeff[ci], 0, log_scale - 1) -
                     get_coeff_dist(tcoeff[ci], dqcoeff[ci], log_scale - 1);
      }
    }
    const int64_t est_rate = (int64_t)non_skip_cost + block_eob_rate[si];
    const int64_t rd_cost_skip = RDCOST(rdmult, skip_cost, 0);
    const int64_t rd_cost_prov = RDCOST(rdmult, est_rate, 0);
    const int64_t net_margin =
        rd_cost_prov - rd_cost_skip - dist_gain * (1 << RDDIV_BITS);
    const int64_t deficit =
        RDCOST(rdmult, (int64_t)2 << AV2_PROB_COST_SHIFT, 0);
    if (net_margin > deficit) {
      set_bob(x, plane, block, tx_size, tx_type.primary_tx);
      for (int scan_idx = 0; scan_idx <= si; scan_idx++) {
        const int blk_idx = scan[scan_idx];
        qcoeff[blk_idx] = 0;
        dqcoeff[blk_idx] = 0;
      }
      p->eobs[block] = 0;
      p->txb_entropy_ctx[block] =
          av2_get_txb_entropy_context(qcoeff, scan_order, 0);
      *rate_cost = skip_cost;
      return 0;
    }
  }

  // Start of TCQ
  int first_scan_pos = si;
  int scan_hi = first_scan_pos - 1;

  // verify that this is a 2D luma block
  assert(plane == 0 && tx_class == TX_CLASS_2D &&
         "Expected 2D luma block for TCQ");

  // Buffers for diagonal contexts.
  tcq_ctx_t tcq_ctx;
  init_tcq_ctx(&tcq_ctx, &param, first_scan_pos);

  // Process the first position
  trellis_first_pos(&param, first_scan_pos, &tcq_ctx, trellis);

  // Speed-up version for 2D Luma by exploiting parallelism
  // Process coeffs diagonal-by-diagonal.
  if (scan_hi >= 0) {
    av2_trellis_loop_diagonal_st8(&param, scan_hi, 0, &tcq_ctx, trellis);
  }

  // find best path
  int min_rate = 0;
  int64_t min_path_cost = INT64_MAX;
  eob = av2_find_best_path(trellis, scan, dequant, iqmatrix, tcoeff,
                           first_scan_pos, log_scale, qcoeff, dqcoeff,
                           &min_rate, &min_path_cost);

  int accu_rate = 0;
  set_bob(x, plane, block, tx_size, tx_type.primary_tx);

  assert(eob > 0);
  const int tx_type_cost =
      get_tx_type_cost(x, xd, plane, tx_size, tx_type,
                       cm->features.reduced_tx_set_used, eob, bob_code, is_fsc);
  int64_t rd_cost_skip = RDCOST(rdmult, skip_cost, 0);
  accu_rate = non_skip_cost + tx_type_cost + min_rate;
  int64_t rd_cost_coded =
      min_path_cost + (int64_t)RDCOST(rdmult, non_skip_cost + tx_type_cost, 0);
  // skip block
  if ((rd_cost_coded > rd_cost_skip) && sharpness == 0) {
    for (int scan_idx = 0; scan_idx <= first_scan_pos; scan_idx++) {
      int blk_idx = scan[scan_idx];
      qcoeff[blk_idx] = 0;
      dqcoeff[blk_idx] = 0;
    }
    accu_rate = skip_cost;
    eob = 0;
  }

  p->eobs[block] = eob;
  p->txb_entropy_ctx[block] =
      av2_get_txb_entropy_context(qcoeff, scan_order, p->eobs[block]);

  *rate_cost = accu_rate;

  return eob;
}
