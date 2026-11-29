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

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config/avm_config.h"
#include "config/avm_dsp_rtcd.h"

#include "avm_dsp/avm_dsp_common.h"
#include "avm_mem/avm_mem.h"
#include "avm_ports/mem.h"

#include "av2/common/av2_common_int.h"
#include "av2/common/common.h"
#include "av2/common/filter.h"
#include "av2/common/mvref_common.h"
#include "av2/common/reconinter.h"

#include "av2/common/cost.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/encodemv.h"
#include "av2/encoder/mcomp.h"
#include "av2/encoder/rdopt.h"
#include "av2/encoder/reconinter_enc.h"

#include "avm_dsp/binary_codes_writer.h"

#if defined(AVM_GPU_HOOKS)
#include "avm_gpu/hook_field.h"
#include "avm_gpu/hook_live.h"
#include "avm_gpu/hook_sad.h"
#else
/* The batched step pricing below is plain C when no GPU hook is built; it only
 * needs the batch bound, which lives with the hook API. */
#define AVM_GPU_HOOK_MAX_BATCH 256
#endif

static INLINE void init_ms_buffers(MSBuffers *ms_buffers, const MACROBLOCK *x) {
  ms_buffers->ref = &x->e_mbd.plane[0].pre[0];
  ms_buffers->src = &x->plane[0].src;

  av2_set_ms_compound_refs(ms_buffers, NULL, NULL, 0, 0);
}

static AVM_INLINE SEARCH_METHODS
get_faster_search_method(SEARCH_METHODS search_method) {
  // Note on search method's accuracy:
  //  1. NSTEP
  //  2. DIAMOND
  //  3. BIGDIA \approx SQUARE
  //  4. HEX.
  //  5. FAST_HEX \approx FAST_DIAMOND
  switch (search_method) {
    case NSTEP: return DIAMOND;
    case DIAMOND: return BIGDIA;
    case BIGDIA: return HEX;
    case SQUARE: return HEX;
    case HEX: return FAST_HEX;
    case FAST_HEX: return FAST_HEX;
    case FAST_DIAMOND: return FAST_DIAMOND;
    case FAST_BIGDIA: return FAST_BIGDIA;
    default: assert(0 && "Invalid search method!"); return DIAMOND;
  }
}

void av2_make_default_fullpel_ms_params(
    FULLPEL_MOTION_SEARCH_PARAMS *ms_params, const struct AV2_COMP *cpi,
    const MACROBLOCK *x, BLOCK_SIZE bsize, const MV *ref_mv,
    const MvSubpelPrecision pb_mv_precision, const int is_ibc_cost,
    const search_site_config search_sites[NUM_DISTINCT_SEARCH_METHODS],
    int fine_search_interval) {
  const MV_SPEED_FEATURES *mv_sf = &cpi->sf.mv_sf;

  const MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *mbmi = xd->mi[0];

  const int is_adaptive_mvd =
      enable_adaptive_mvd_resolution(&cpi->common, mbmi);

  ms_params->xd = xd;
  // Name the frame and its references for the AV2_GPU_FIELD_SEARCH cache. The
  // field search declines if this is not set; intrabc callers set it again.
  ms_params->cm = &cpi->common;

  // High level params
  ms_params->bsize = bsize;
  ms_params->vfp = &cpi->fn_ptr[bsize];

  init_ms_buffers(&ms_params->ms_buffers, x);

  SEARCH_METHODS search_method = mv_sf->search_method;
  const int min_dim = AVMMIN(block_size_wide[bsize], block_size_high[bsize]);
  if (mv_sf->use_bsize_dependent_search_method) {
    if (min_dim >= 32) {
      search_method = get_faster_search_method(search_method);
    }
  }
  const int max_dim = AVMMAX(block_size_wide[bsize], block_size_high[bsize]);
  if (cpi->sf.mv_sf.fast_motion_estimation_on_block_256 && max_dim >= 256) {
    search_method = get_faster_search_method(search_method);
  }
  // MV search of flex MV precision is supported only for NSTEP or DIAMOND
  // search
  if (cpi->common.seq_params.enable_flex_mvres &&
      (search_method != NSTEP && search_method != DIAMOND))
    search_method = NSTEP;

  av2_set_mv_search_method(ms_params, search_sites, search_method);

  const int use_downsampled_sad =
      mv_sf->use_downsampled_sad && block_size_high[bsize] >= 16;
  if (use_downsampled_sad) {
    ms_params->sdf = ms_params->vfp->sdsf;
    ms_params->sdx4df = ms_params->vfp->sdsx4df;
  } else {
    ms_params->sdf = ms_params->vfp->sdf;
    ms_params->sdx4df = ms_params->vfp->sdx4df;
  }

  ms_params->mesh_patterns[0] = mv_sf->mesh_patterns;
  ms_params->mesh_patterns[1] = mv_sf->intrabc_mesh_patterns;
  ms_params->force_mesh_thresh = mv_sf->exhaustive_searches_thresh;
  ms_params->prune_mesh_search = mv_sf->prune_mesh_search;
  ms_params->run_mesh_search = 0;
  ms_params->fine_search_interval = fine_search_interval;
  ms_params->is_intra_mode = 0;
  ms_params->mv_limits = x->mv_limits;
  av2_set_mv_search_range(&ms_params->mv_limits, ref_mv, pb_mv_precision);

  // Mvcost params
  init_mv_cost_params(&ms_params->mv_cost_params, &x->mv_costs, is_adaptive_mvd,
                      ref_mv, pb_mv_precision, is_ibc_cost);
}

void av2_make_default_subpel_ms_params(SUBPEL_MOTION_SEARCH_PARAMS *ms_params,
                                       const struct AV2_COMP *cpi,
                                       const MACROBLOCK *x, BLOCK_SIZE bsize,
                                       const MV *ref_mv,
                                       const MvSubpelPrecision pb_mv_precision,
                                       const int is_ibc_cost,
                                       const int *cost_list) {
  const AV2_COMMON *cm = &cpi->common;

  const MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *mbmi = xd->mi[0];

  const int is_adaptive_mvd = enable_adaptive_mvd_resolution(cm, mbmi);

  // High level params
  ms_params->forced_stop = cpi->sf.mv_sf.subpel_force_stop;
  ms_params->iters_per_step = cpi->sf.mv_sf.subpel_iters_per_step;
  ms_params->cost_list = cond_cost_list_const(cpi, cost_list);

  av2_set_subpel_mv_search_range(&ms_params->mv_limits, &x->mv_limits, ref_mv,
                                 pb_mv_precision);

  // Mvcost params
  init_mv_cost_params(&ms_params->mv_cost_params, &x->mv_costs, is_adaptive_mvd,
                      ref_mv, pb_mv_precision, is_ibc_cost);

  // Subpel variance params
  ms_params->var_params.vfp = &cpi->fn_ptr[bsize];
  ms_params->var_params.subpel_search_type = cpi->sf.mv_sf.subpel_search_type;

  if (cpi->sf.mv_sf.fast_motion_estimation_on_block_256 &&
      AVMMAX(block_size_wide[bsize], block_size_high[bsize]) >= 256) {
    ms_params->var_params.subpel_search_type =
        AVMMIN(ms_params->var_params.subpel_search_type, USE_2_TAPS);
  }

  if (is_ibc_cost) {
    ms_params->var_params.subpel_search_type =
        AVMMIN(ms_params->var_params.subpel_search_type, USE_2_TAPS);
  }

  ms_params->var_params.w = block_size_wide[bsize];
  ms_params->var_params.h = block_size_high[bsize];

  // Ref and src buffers
  MSBuffers *ms_buffers = &ms_params->var_params.ms_buffers;
  init_ms_buffers(ms_buffers, x);
  assert(ms_params->var_params.subpel_search_type &&
         "Subpel type 2_TAPS_ORIG is no longer supported!");
}

static INLINE int get_offset_from_fullmv(const FULLPEL_MV *mv, int stride) {
  return mv->row * stride + mv->col;
}

static INLINE const uint16_t *get_buf_from_fullmv(const struct buf_2d *buf,
                                                  const FULLPEL_MV *mv) {
  return &buf->buf[get_offset_from_fullmv(mv, buf->stride)];
}

void av2_set_mv_search_range(FullMvLimits *mv_limits, const MV *mv,
                             MvSubpelPrecision pb_mv_precision) {
  //  We have to make sure the generated mv_limits
  //  are compatible with target precision.
  // prec_shift is the number of LSBs need to be 0 to make the mv/mv_limit
  // compatible
  const int prec_shift = (pb_mv_precision < MV_PRECISION_ONE_PEL)
                             ? (MV_PRECISION_ONE_PEL - pb_mv_precision)
                             : 0;

  const int max_full_mv = av2_lower_mv_limit(MAX_FULL_PEL_VAL, prec_shift);

  // Producing the reference mv value to the target precision
  FULLPEL_MV full_ref_mv = get_fullmv_from_mv(mv);
  MV low_prec_mv = { GET_MV_SUBPEL(full_ref_mv.row),
                     GET_MV_SUBPEL(full_ref_mv.col) };
  lower_mv_precision(&low_prec_mv, pb_mv_precision);

  // Calculate the outermost full-pixel MVs which are inside the limits set by
  // av2_set_subpel_mv_search_range().
  //
  // The subpel limits are simply mv->col +/- 8*MAX_FULL_PEL_VAL, and similar
  // for mv->row. We can then divide by 8 to find the fullpel MV limits. But
  // we have to be careful about the rounding. We want these bounds to be
  // at least as tight as the subpel limits, which means that we must round
  // the minimum values up and the maximum values down when dividing.
  int col_min = ((low_prec_mv.col + 7) >> 3) - max_full_mv;
  int row_min = ((low_prec_mv.row + 7) >> 3) - max_full_mv;
  int col_max = (low_prec_mv.col >> 3) + max_full_mv;
  int row_max = (low_prec_mv.row >> 3) + max_full_mv;

  col_min = AVMMAX(col_min, (MV_LOW >> 3) + (1 << prec_shift));
  row_min = AVMMAX(row_min, (MV_LOW >> 3) + (1 << prec_shift));
  col_max = AVMMIN(col_max, (MV_UPP >> 3) - (1 << prec_shift));
  row_max = AVMMIN(row_max, (MV_UPP >> 3) - (1 << prec_shift));

  full_pel_lower_mv_precision_one_comp(&mv_limits->col_min, pb_mv_precision, 0);
  full_pel_lower_mv_precision_one_comp(&mv_limits->row_min, pb_mv_precision, 0);
  full_pel_lower_mv_precision_one_comp(&mv_limits->col_max, pb_mv_precision, 1);
  full_pel_lower_mv_precision_one_comp(&mv_limits->row_max, pb_mv_precision, 1);

  // Get intersection of UMV window and valid MV window to reduce # of checks
  // in diamond search.
  if (mv_limits->col_min < col_min) mv_limits->col_min = col_min;
  if (mv_limits->col_max > col_max) mv_limits->col_max = col_max;
  if (mv_limits->row_min < row_min) mv_limits->row_min = row_min;
  if (mv_limits->row_max > row_max) mv_limits->row_max = row_max;

  mv_limits->col_max = AVMMAX(mv_limits->col_min, mv_limits->col_max);
  mv_limits->row_max = AVMMAX(mv_limits->row_min, mv_limits->row_max);
}

// Obtain number of iterations for optical flow based MV search.
int get_opfl_mv_iterations(const AV2_COMP *cpi, const MB_MODE_INFO *mbmi) {
  // Allowed only for screen content
  const AV2_COMMON *cm = &cpi->common;
  if (!cm->features.allow_screen_content_tools) return 0;

  if (mbmi->ref_frame[0] == NONE_FRAME) return 0;

  // Optical flow MV search is allowed for NEWMV, WARP_NEWMV, and WARPMV only,
  // since it shows little improvements in compound modes.
  if (mbmi->mode == NEWMV || mbmi->mode == WARP_NEWMV || mbmi->mode == WARPMV)
    return 3;

  return 0;
}

// Derive a MVD based on optical flow method. In the two sided optical flow
// refinement implemented in av2_get_optflow_based_mv_highbd, two predicted
// blocks (P0, P1) are used to solve a MV delta, which is scaled based on d0
// and d1 to derive MVs of src relative to P0 and P1. Alternatively, this
// routine is a one sided optical flow solver, which uses the source block (src)
// and one predicted block (P0) to derives an MV delta, which is by itself
// relative to P0.
int opfl_refine_fullpel_mv_one_sided(
    const AV2_COMMON *cm, MACROBLOCKD *xd,
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params, MB_MODE_INFO *mbmi,
    const FULLPEL_MV *const smv, int_mv *mv_refined, BLOCK_SIZE bsize) {
  (void)cm;
  (void)xd;
  (void)mbmi;
  int bw = block_size_wide[bsize];
  int bh = block_size_high[bsize];

  const struct buf_2d *const pred = ms_params->ms_buffers.ref;
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  uint16_t *pred_ptr = &pred->buf[smv->row * pred->stride + smv->col];

#if OMVS_EARLY_TERM
  // Early termination based on SAD
  // int sad = ms_params->vfp->sdf(dst0, bw, dst1, bw);
  int sad = ms_params->vfp->sdf(src->buf, src->stride, pred_ptr, pred->stride);
  if (sad < bw * bh * OMVS_SAD_THR) return 1;
#endif

  int vx0, vx1, vy0, vy1;
  int16_t *gx0, *gy0;
  uint16_t *dst0 = NULL, *dst1 = NULL;
  gx0 = (int16_t *)avm_memalign(16, bw * bh * sizeof(int16_t));
  gy0 = (int16_t *)avm_memalign(16, bw * bh * sizeof(int16_t));
  dst0 = (uint16_t *)avm_memalign(32, bw * bh * sizeof(uint16_t));
  dst1 = (uint16_t *)avm_memalign(32, bw * bh * sizeof(uint16_t));

  // Obrain Pred as dst0 and Cur as dst1
  avm_highbd_convolve_copy(pred_ptr, pred->stride, dst0, bw, bw, bh);
  avm_highbd_convolve_copy(src->buf, src->stride, dst1, bw, bw, bh);

  int grad_prec_bits;
  int16_t *tmp0 =
      (int16_t *)avm_memalign(32, MAX_SB_SIZE * MAX_SB_SIZE * sizeof(int16_t));
  int16_t *tmp1 =
      (int16_t *)avm_memalign(32, MAX_SB_SIZE * MAX_SB_SIZE * sizeof(int16_t));
  // tmp0 = (P0 + Cur) / 2, tmp1 = P0 - Cur
  if (bw < 8)
    av2_copy_pred_array_highbd_c(dst0, dst1, bw, tmp0, tmp1, bw, bh, 1, -1,
                                 xd->bd, 1);
  else
    av2_copy_pred_array_highbd(dst0, dst1, bw, tmp0, tmp1, bw, bh, 1, -1,
                               xd->bd, 1);
  // Buffers gx0 and gy0 are used to store the gradients of tmp0
  av2_compute_subpel_gradients_interp(tmp0, bw, bh, &grad_prec_bits, gx0, gy0);
  int bits = 3 + get_opfl_mv_upshift_bits(mbmi);
#if OMVS_AVG_POOLING
  int n = AVMMIN(8, AVMMIN(bw, bh));
  // TODO(kslu) Make SIMD code support it
  av2_avg_pooling_pdiff_gradients_c(tmp1, bw, gx0, gy0, bw, bw, bh, n);
  // The SIMD version performs refinement for every 4x8 or 8x8 region. It is
  // only applicable when n == 8 in optical flow based MV search
  if (n == 8)
    av2_opfl_mv_refinement_nxn(tmp1, bw, gx0, gy0, bw, n, n, n, 1, 0,
                               grad_prec_bits, bits, 0, 0,
                               cm->mi_params.mi_cols, cm->mi_params.mi_rows, 0,
                               &vx0, &vy0, &vx1, &vy1);
  else
    av2_opfl_mv_refinement(tmp1, bw, gx0, gy0, bw, n, n, 1, 0, grad_prec_bits,
                           bits, &vx0, &vy0, &vx1, &vy1);
#else
  av2_opfl_mv_refinement(tmp1, bw, gx0, gy0, bw, bw, bh, 1, 0, grad_prec_bits,
                         bits, &vx0, &vy0, &vx1, &vy1);
#endif

  avm_free(tmp0);
  avm_free(tmp1);
  avm_free(dst0);
  avm_free(dst1);
  avm_free(gx0);
  avm_free(gy0);
  mv_refined[0].as_mv.row += vy0;
  mv_refined[0].as_mv.col += vx0;
  return 0;
}

int av2_init_search_range(int size, int enable_high_motion) {
  int sr = 0;
  // Minimum search size no matter what the passed in value.
  size = AVMMAX(16, size);

  const int max_full_range =
      enable_high_motion ? MAX_FULL_PEL_VAL : LOW_MOTION_MAX_FULL_PEL_VAL;
  const int max_search_steps =
      enable_high_motion ? MAX_MVSEARCH_STEPS - 2 : MAX_MVSEARCH_STEPS - 4;
  while ((size << sr) < max_full_range) sr++;

  sr = AVMMIN(sr, max_search_steps);
  return sr;
}

// ============================================================================
//  Cost of motion vectors
// ============================================================================
// TODO(any): Adaptively adjust the regularization strength based on image size
// and motion activity instead of using hard-coded values. It seems like we
// roughly half the lambda for each increase in resolution
// These are multiplier used to perform regularization in motion compensation
// when x->mv_cost_type is set to MV_COST_L1.
// LOWRES
#define SSE_LAMBDA_LOWRES 2   // Used by mv_cost_err_fn
#define SAD_LAMBDA_LOWRES 32  // Used by mvsad_err_cost during full pixel search
// MIDRES
#define SSE_LAMBDA_MIDRES 0   // Used by mv_cost_err_fn
#define SAD_LAMBDA_MIDRES 15  // Used by mvsad_err_cost during full pixel search
// HDRES
#define SSE_LAMBDA_HDRES 1  // Used by mv_cost_err_fn
#define SAD_LAMBDA_HDRES 8  // Used by mvsad_err_cost during full pixel search

static INLINE int get_vq_col_mvd_cost(const MvCosts *mv_costs,
                                      const MvSubpelPrecision pb_mv_precision,
                                      const int max_coded_value, int col,
                                      int max_trunc_unary_value,
                                      int is_ibc_cost,
                                      const IntraBCMvCosts *dv_costs) {
  int cost = 0;
  int max_idx_bits = AVMMIN(max_coded_value, max_trunc_unary_value);
  assert(max_idx_bits > 0);
  const int coded_col =
      col > max_trunc_unary_value ? max_trunc_unary_value : col;
  cost =
      is_ibc_cost
          ? (dv_costs
                 ? dv_costs
                       ->dv_col_mv_greater_flags_costs[pb_mv_precision]
                                                      [max_idx_bits][coded_col]
                 : mv_costs
                       ->dv_col_mv_greater_flags_costs[pb_mv_precision]
                                                      [max_idx_bits][coded_col])
          : mv_costs->col_mv_greater_flags_costs[pb_mv_precision][max_idx_bits]
                                                [coded_col];
  if (max_coded_value > max_trunc_unary_value && col >= max_trunc_unary_value) {
    int remainder = col - max_trunc_unary_value;
    int remainder_max_value = max_coded_value - max_trunc_unary_value;
    int length =
        avm_count_primitive_quniform(remainder_max_value + 1, remainder);
    cost += av2_cost_literal(length);
  }
  return cost;
}

static INLINE int get_vq_amvd_cost(const MV mv_diff, const MvCosts *mv_costs) {
  int total_cost = 0;
  const MV mv_diff_index = { get_index_from_amvd_mvd(mv_diff.row),
                             get_index_from_amvd_mvd(mv_diff.col) };
  assert(abs(mv_diff_index.row) <= MAX_AMVD_INDEX);
  assert(abs(mv_diff_index.col) <= MAX_AMVD_INDEX);
  total_cost +=
      mv_costs
          ->amvd_index_mag_cost[abs(mv_diff_index.row)][abs(mv_diff_index.col)];
  if (mv_diff_index.row) {
    int sign = mv_diff_index.row < 0;
    total_cost += mv_costs->amvd_index_sign_cost[0][sign];
  }
  if (mv_diff_index.col) {
    int sign = mv_diff_index.col < 0;
    total_cost += mv_costs->amvd_index_sign_cost[1][sign];
  }
  return total_cost;
}

static INLINE int get_vq_mvd_cost(const MV mv_diff,
                                  const MvSubpelPrecision pb_mv_precision,
                                  const MvCosts *mv_costs, int is_adaptive_mvd,
                                  int is_ibc_cost,
                                  const IntraBCMvCosts *dv_costs) {
  if (is_adaptive_mvd) {
    return get_vq_amvd_cost(mv_diff, mv_costs);
  }
  int total_cost = 0;
  int start_lsb = (MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision);
  const MV scaled_mv_diff = { abs(mv_diff.row) >> start_lsb,
                              abs(mv_diff.col) >> start_lsb };

  const int shell_index = (scaled_mv_diff.row) + (scaled_mv_diff.col);
  assert(shell_index <= ((2 * MV_MAX) >> start_lsb));
  const int *nmv_joint_shell_cost =
      is_ibc_cost ? (dv_costs ? dv_costs->dv_joint_shell_cost[pb_mv_precision]
                              : mv_costs->dv_joint_shell_cost[pb_mv_precision])
                  : (mv_costs->nmv_joint_shell_cost[pb_mv_precision]);
  assert(nmv_joint_shell_cost);
  total_cost += nmv_joint_shell_cost[shell_index];

  assert(scaled_mv_diff.col <= shell_index);
  assert(IMPLIES(shell_index == 0, scaled_mv_diff.col == 0));
  // Compute cost of column
  // For a given shell_index compute the cost of col_mvd
  int col_cost = 0;
  if (shell_index > 0) {
    int max_trunc_unary_value = MAX_COL_TRUNCATED_UNARY_VAL;
    // Coding the col here
    int maximum_pair_index = shell_index >> 1;
    int this_pair_index = scaled_mv_diff.col <= maximum_pair_index
                              ? scaled_mv_diff.col
                              : shell_index - scaled_mv_diff.col;
    assert(this_pair_index <= maximum_pair_index);
    // Encode the pair index
    if (maximum_pair_index > 0) {
      col_cost += get_vq_col_mvd_cost(
          mv_costs, pb_mv_precision, maximum_pair_index, this_pair_index,
          max_trunc_unary_value, is_ibc_cost, dv_costs);
    }
    int skip_coding_col_bit =
        (this_pair_index == maximum_pair_index) && ((shell_index % 2 == 0));
    assert(
        IMPLIES(skip_coding_col_bit, scaled_mv_diff.col == maximum_pair_index));
    if (!skip_coding_col_bit) {
#ifndef NDEBUG
      int num_mv_class = get_default_num_shell_class(pb_mv_precision);
#endif
      int shell_cls_offset;
      const int shell_class =
          get_shell_class_with_precision(shell_index, &shell_cls_offset);
      assert(shell_class >= 0 && shell_class < num_mv_class);
      int context_index = shell_class < NUM_CTX_COL_MV_INDEX
                              ? shell_class
                              : NUM_CTX_COL_MV_INDEX - 1;
      assert(context_index < NUM_CTX_COL_MV_INDEX);
      col_cost +=
          is_ibc_cost
              ? (dv_costs ? dv_costs->dv_col_mv_index_cost[pb_mv_precision]
                                                          [context_index]
                                                          [scaled_mv_diff.col >
                                                           maximum_pair_index]
                          : mv_costs->dv_col_mv_index_cost[pb_mv_precision]
                                                          [context_index]
                                                          [scaled_mv_diff.col >
                                                           maximum_pair_index])

              : mv_costs->col_mv_index_cost[pb_mv_precision][context_index]
                                           [scaled_mv_diff.col >
                                            maximum_pair_index];
    }
  }
  total_cost += col_cost;

  // Add sign costs
  int sign_costs = 0;
  for (int component = 0; component < 2; component++) {
    int value = component == 0 ? mv_diff.row : mv_diff.col;
    if (value) {
      sign_costs +=
          is_ibc_cost
              ? (dv_costs
                     ? dv_costs
                           ->dv_sign_cost[pb_mv_precision][component][value < 0]
                     : mv_costs->dv_sign_cost[pb_mv_precision][component]
                                             [value < 0])
              : mv_costs->nmv_sign_cost[component][value < 0];
    }
  }
  total_cost += sign_costs;

  // printf(" total cost = %d \n", total_cost);
  return total_cost;
}

static INLINE int get_mv_cost_with_precision(
    const MV mv, const MV ref_mv, const MvSubpelPrecision pb_mv_precision,
    const int is_adaptive_mvd, const int is_ibc_cost, const MvCosts *mv_costs,
    int weight, int round_bits) {
  MV low_prec_ref_mv = ref_mv;
  if (!is_adaptive_mvd && pb_mv_precision < MV_PRECISION_HALF_PEL)
    lower_mv_precision(&low_prec_ref_mv, pb_mv_precision);
  const MV diff = { mv.row - low_prec_ref_mv.row,
                    mv.col - low_prec_ref_mv.col };
  assert(IMPLIES(!is_adaptive_mvd,
                 is_this_mv_precision_compliant(diff, pb_mv_precision)));

  return (int)ROUND_POWER_OF_TWO_64(
      (int64_t)get_vq_mvd_cost(diff, pb_mv_precision, mv_costs, is_adaptive_mvd,
                               is_ibc_cost, NULL) *
          weight,
      round_bits);
}

static INLINE int get_intrabc_mv_cost_with_precision(
    const MV diff, const IntraBCMvCosts *dv_costs, int weight, int round_bits,
    MvSubpelPrecision precision) {
  if (dv_costs) {
    return (int)ROUND_POWER_OF_TWO_64(
        (int64_t)get_vq_mvd_cost(diff, precision, NULL, 0, 1, dv_costs) *
            weight,
        round_bits);
  }
  return 0;
}

int av2_mv_sign_cost(const int sign, const int comp, const MvCosts *mv_costs,
                     int weight, int round_bit, const int is_adaptive_mvd) {
  assert(!is_adaptive_mvd);
  const int *mv_sign_cost = mv_costs->nmv_sign_cost[comp];
  (void)is_adaptive_mvd;
  if (mv_sign_cost) {
    return (int)ROUND_POWER_OF_TWO_64((int64_t)mv_sign_cost[sign] * weight,
                                      round_bit);
  }
  return 0;
}

// Returns the cost of encoding the motion vector diff := *mv - *ref. The cost
// is defined as the rate required to encode diff * weight, rounded to the
// nearest 2 ** 7.
// This is NOT used during motion compensation.
int av2_mv_bit_cost(const MV *mv, const MV *ref_mv,
                    const MvSubpelPrecision pb_mv_precision,
                    const MvCosts *mv_costs, int weight,
                    const int is_adaptive_mvd) {
  // For ibc block this function should not be called
  const int is_ibc_cost = 0;

  return get_mv_cost_with_precision(*mv, *ref_mv, pb_mv_precision,
                                    is_adaptive_mvd, is_ibc_cost, mv_costs,
                                    weight, 7);
}

int av2_intrabc_mv_bit_cost(const MV *mv, const MV *ref_mv,
                            const IntraBCMvCosts *mv_costs, int weight,
                            MvSubpelPrecision precision) {
  const MV diff = { mv->row - ref_mv->row, mv->col - ref_mv->col };
  return get_intrabc_mv_cost_with_precision(diff, mv_costs, weight, 7,
                                            precision);
}
// Returns the cost of using the current mv during the motion search. This is
// used when var is used as the error metric.
#define PIXEL_TRANSFORM_ERROR_SCALE 4
static INLINE int mv_err_cost(const MV mv,
                              const MV_COST_PARAMS *mv_cost_params) {
  const MV ref_mv = *mv_cost_params->ref_mv;
  const MvSubpelPrecision pb_mv_precision = mv_cost_params->pb_mv_precision;
  const MV_COST_TYPE mv_cost_type = mv_cost_params->mv_cost_type;
  const MvCosts *mv_costs = mv_cost_params->mv_costs;
  MV low_prec_ref_mv = ref_mv;
  if (!mv_cost_params->is_adaptive_mvd &&
      pb_mv_precision < MV_PRECISION_HALF_PEL)
    lower_mv_precision(&low_prec_ref_mv, pb_mv_precision);
  const MV diff = { mv.row - low_prec_ref_mv.row,
                    mv.col - low_prec_ref_mv.col };
  assert(IMPLIES(!mv_cost_params->is_adaptive_mvd,
                 is_this_mv_precision_compliant(diff, pb_mv_precision)));

  const MV abs_diff = { abs(diff.row), abs(diff.col) };

  switch (mv_cost_type) {
    case MV_COST_ENTROPY:
      return get_mv_cost_with_precision(
          mv, ref_mv, mv_cost_params->pb_mv_precision,
          mv_cost_params->is_adaptive_mvd, mv_cost_params->is_ibc_cost,
          mv_costs, mv_costs->errorperbit,
          RDDIV_BITS + AV2_PROB_COST_SHIFT - RD_EPB_SHIFT +
              PIXEL_TRANSFORM_ERROR_SCALE);

    case MV_COST_L1_LOWRES:
      return (SSE_LAMBDA_LOWRES * (abs_diff.row + abs_diff.col)) >> 3;
    case MV_COST_L1_MIDRES:
      return (SSE_LAMBDA_MIDRES * (abs_diff.row + abs_diff.col)) >> 3;
    case MV_COST_L1_HDRES:
      return (SSE_LAMBDA_HDRES * (abs_diff.row + abs_diff.col)) >> 3;
    case MV_COST_NONE: return 0;
    default: assert(0 && "Invalid rd_cost_type"); return 0;
  }
}

// Returns the cost of using the current mv during the motion search. This is
// only used during full pixel motion search when sad is used as the error
// metric
static INLINE int mvsad_err_cost(const FULLPEL_MV mv,
                                 const MV_COST_PARAMS *mv_cost_params) {
  MV this_mv = { GET_MV_SUBPEL(mv.row), GET_MV_SUBPEL(mv.col) };
  const MvSubpelPrecision pb_mv_precision = mv_cost_params->pb_mv_precision;

  MV ref_mv = { GET_MV_SUBPEL(mv_cost_params->full_ref_mv.row),
                GET_MV_SUBPEL(mv_cost_params->full_ref_mv.col) };

  if (!mv_cost_params->is_adaptive_mvd)
    lower_mv_precision(&ref_mv, pb_mv_precision);

  const MV diff = { (this_mv.row - ref_mv.row), (this_mv.col - ref_mv.col) };

  const MV abs_diff = { abs(diff.row), abs(diff.col) };

  const MvCosts *mv_costs = mv_cost_params->mv_costs;

  const int sad_per_bit = mv_costs->sadperbit;

  const MV_COST_TYPE mv_cost_type = mv_cost_params->mv_cost_type;

  switch (mv_cost_type) {
    case MV_COST_ENTROPY:
      return ROUND_POWER_OF_TWO(
          (unsigned)get_vq_mvd_cost(diff, pb_mv_precision, mv_costs,
                                    mv_cost_params->is_adaptive_mvd,
                                    mv_cost_params->is_ibc_cost, NULL) *
              sad_per_bit,
          AV2_PROB_COST_SHIFT);
    case MV_COST_L1_LOWRES:
      return (SAD_LAMBDA_LOWRES * (abs_diff.row + abs_diff.col)) >> 3;
    case MV_COST_L1_MIDRES:
      return (SAD_LAMBDA_MIDRES * (abs_diff.row + abs_diff.col)) >> 3;
    case MV_COST_L1_HDRES:
      return (SAD_LAMBDA_HDRES * (abs_diff.row + abs_diff.col)) >> 3;
    case MV_COST_NONE: return 0;
    default: assert(0 && "Invalid rd_cost_type"); return 0;
  }
}

// =============================================================================
//  Fullpixel Motion Search: Translational
// =============================================================================
#define MAX_PATTERN_SCALES 13
#define MAX_PATTERN_CANDIDATES 8  // max number of candidates per scale
#define PATTERN_CANDIDATES_REF 3  // number of refinement candidates

void av2_init_dsmotion_compensation(search_site_config *cfg,
                                    int enable_high_motion, int stride) {
  int num_search_steps = 0;
  cfg->enable_high_motion = enable_high_motion;
  int stage_index =
      enable_high_motion ? MAX_MVSEARCH_STEPS - 1 : MAX_MVSEARCH_STEPS - 3;
  const int init_radius =
      enable_high_motion ? MAX_FIRST_STEP : LOW_MOTION_MAX_FIRST_STEP;

  cfg->site[stage_index][0].mv.col = cfg->site[stage_index][0].mv.row = 0;
  cfg->site[stage_index][0].offset = 0;
  cfg->stride = stride;

  for (int radius = init_radius; radius > 0; radius /= 2) {
    int num_search_pts = 8;

    const FULLPEL_MV search_site_mvs[13] = {
      { 0, 0 },           { -radius, 0 },      { radius, 0 },
      { 0, -radius },     { 0, radius },       { -radius, -radius },
      { radius, radius }, { -radius, radius }, { radius, -radius },
    };

    int i;
    for (i = 0; i <= num_search_pts; ++i) {
      search_site *const site = &cfg->site[stage_index][i];
      site->mv = search_site_mvs[i];
      site->offset = get_offset_from_fullmv(&site->mv, stride);
    }
    cfg->searches_per_step[stage_index] = num_search_pts;
    cfg->radius[stage_index] = radius;
    --stage_index;
    ++num_search_steps;
  }
  cfg->num_search_steps = num_search_steps;
}

void av2_init_motion_fpf(search_site_config *cfg, int enable_high_motion,
                         int stride) {
  int num_search_steps = 0;
  cfg->enable_high_motion = enable_high_motion;
  int stage_index =
      enable_high_motion ? MAX_MVSEARCH_STEPS - 1 : MAX_MVSEARCH_STEPS - 3;
  const int init_radius =
      enable_high_motion ? MAX_FIRST_STEP : LOW_MOTION_MAX_FIRST_STEP;

  cfg->site[stage_index][0].mv.col = cfg->site[stage_index][0].mv.row = 0;
  cfg->site[stage_index][0].offset = 0;
  cfg->stride = stride;

  for (int radius = init_radius; radius > 0; radius /= 2) {
    // Generate offsets for 8 search sites per step.
    int tan_radius = AVMMAX((int)(0.41 * radius), 1);
    int num_search_pts = 12;
    if (radius == 1) num_search_pts = 8;

    const FULLPEL_MV search_site_mvs[13] = {
      { 0, 0 },
      { -radius, 0 },
      { radius, 0 },
      { 0, -radius },
      { 0, radius },
      { -radius, -tan_radius },
      { radius, tan_radius },
      { -tan_radius, radius },
      { tan_radius, -radius },
      { -radius, tan_radius },
      { radius, -tan_radius },
      { tan_radius, radius },
      { -tan_radius, -radius },
    };

    int i;
    for (i = 0; i <= num_search_pts; ++i) {
      search_site *const site = &cfg->site[stage_index][i];
      site->mv = search_site_mvs[i];
      site->offset = get_offset_from_fullmv(&site->mv, stride);
    }
    cfg->searches_per_step[stage_index] = num_search_pts;
    cfg->radius[stage_index] = radius;
    --stage_index;
    ++num_search_steps;
  }
  cfg->num_search_steps = num_search_steps;
}

// Search site initialization for NSTEP search method.
void av2_init_motion_compensation_nstep(search_site_config *cfg,
                                        int enable_high_motion, int stride) {
  int num_search_steps = 0;
  int stage_index = 0;
  cfg->stride = stride;
  int radius = 1;
  cfg->enable_high_motion = enable_high_motion;
  // 20 corresponds to 17bits mv range for NSTEP
  const int max_stage_index = enable_high_motion ? 20 : 16;

  for (stage_index = 0; stage_index < max_stage_index; ++stage_index) {
    int tan_radius = AVMMAX((int)(0.41 * radius), 1);
    int num_search_pts = 12;
    if (radius <= 5) {
      tan_radius = radius;
      num_search_pts = 8;
    }
    const FULLPEL_MV search_site_mvs[13] = {
      { 0, 0 },
      { -radius, 0 },
      { radius, 0 },
      { 0, -radius },
      { 0, radius },
      { -radius, -tan_radius },
      { radius, tan_radius },
      { -tan_radius, radius },
      { tan_radius, -radius },
      { -radius, tan_radius },
      { radius, -tan_radius },
      { tan_radius, radius },
      { -tan_radius, -radius },
    };

    for (int i = 0; i <= num_search_pts; ++i) {
      search_site *const site = &cfg->site[stage_index][i];
      site->mv = search_site_mvs[i];
      site->offset = get_offset_from_fullmv(&site->mv, stride);
    }
    cfg->searches_per_step[stage_index] = num_search_pts;
    cfg->radius[stage_index] = radius;
    ++num_search_steps;
    radius = (int)AVMMAX((radius * 1.5 + 0.5), radius + 1);
  }
  cfg->num_search_steps = num_search_steps;
}

// Search site initialization for BIGDIA / FAST_BIGDIA / FAST_DIAMOND
// search methods.
void av2_init_motion_compensation_bigdia(search_site_config *cfg,
                                         int enable_high_motion, int stride) {
  cfg->stride = stride;
  // First scale has 4-closest points, the rest have 8 points in diamond
  // shape at increasing scales
  static const int bigdia_num_candidates[MAX_PATTERN_SCALES] = {
    4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
  };

  // BIGDIA search method candidates.
  // Note that the largest candidate step at each scale is 2^scale
  /* clang-format off */
  static const FULLPEL_MV
      site_candidates[MAX_PATTERN_SCALES][MAX_PATTERN_CANDIDATES] = {
          { { 0, -1 }, { 1, 0 }, { 0, 1 }, { -1, 0 }, { 0, 0 }, { 0, 0 },
            { 0, 0 }, { 0, 0 } },
          { { -1, -1 }, { 0, -2 }, { 1, -1 }, { 2, 0 }, { 1, 1 }, { 0, 2 },
            { -1, 1 }, { -2, 0 } },
          { { -2, -2 }, { 0, -4 }, { 2, -2 }, { 4, 0 }, { 2, 2 }, { 0, 4 },
            { -2, 2 }, { -4, 0 } },
          { { -4, -4 }, { 0, -8 }, { 4, -4 }, { 8, 0 }, { 4, 4 }, { 0, 8 },
            { -4, 4 }, { -8, 0 } },
          { { -8, -8 }, { 0, -16 }, { 8, -8 }, { 16, 0 }, { 8, 8 }, { 0, 16 },
            { -8, 8 }, { -16, 0 } },
          { { -16, -16 }, { 0, -32 }, { 16, -16 }, { 32, 0 }, { 16, 16 },
            { 0, 32 }, { -16, 16 }, { -32, 0 } },
          { { -32, -32 }, { 0, -64 }, { 32, -32 }, { 64, 0 }, { 32, 32 },
            { 0, 64 }, { -32, 32 }, { -64, 0 } },
          { { -64, -64 }, { 0, -128 }, { 64, -64 }, { 128, 0 }, { 64, 64 },
            { 0, 128 }, { -64, 64 }, { -128, 0 } },
          { { -128, -128 }, { 0, -256 }, { 128, -128 }, { 256, 0 },
            { 128, 128 }, { 0, 256 }, { -128, 128 }, { -256, 0 } },
          { { -256, -256 }, { 0, -512 }, { 256, -256 }, { 512, 0 },
            { 256, 256 }, { 0, 512 }, { -256, 256 }, { -512, 0 } },
          { { -512, -512 }, { 0, -1024 }, { 512, -512 }, { 1024, 0 },
            { 512, 512 }, { 0, 1024 }, { -512, 512 }, { -1024, 0 } },
        { { -1024, -1024 }, { 0, -2048 }, { 1024, -1024 }, { 2048, 0 },
          { 1024, 1024 }, { 0, 2048 }, { -1024, 1024 }, { -2048, 0 } },
        { { -2048, -2048 }, { 0, -4096 }, { 2048, -2048 }, { 4096, 0 },
          { 2048, 2048 }, { 0, 4096 }, { -2048, 2048 }, { -4096, 0 } },
        };

  /* clang-format on */
  int radius = 1;
  cfg->enable_high_motion = enable_high_motion;
  const int max_search_steps =
      enable_high_motion ? MAX_PATTERN_SCALES : MAX_PATTERN_SCALES - 2;
  for (int i = 0; i < max_search_steps; ++i) {
    cfg->searches_per_step[i] = bigdia_num_candidates[i];
    cfg->radius[i] = radius;
    for (int j = 0; j < MAX_PATTERN_CANDIDATES; ++j) {
      search_site *const site = &cfg->site[i][j];
      site->mv = site_candidates[i][j];
      site->offset = get_offset_from_fullmv(&site->mv, stride);
    }
    radius *= 2;
  }
  cfg->num_search_steps = max_search_steps;
}

// Search site initialization for SQUARE search method.
void av2_init_motion_compensation_square(search_site_config *cfg,
                                         int enable_high_motion, int stride) {
  cfg->stride = stride;
  // All scales have 8 closest points in square shape.
  static const int square_num_candidates[MAX_PATTERN_SCALES] = {
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
  };

  // Square search method candidates.
  // Note that the largest candidate step at each scale is 2^scale.
  /* clang-format off */
    static const FULLPEL_MV
        square_candidates[MAX_PATTERN_SCALES][MAX_PATTERN_CANDIDATES] = {
             { { -1, -1 }, { 0, -1 }, { 1, -1 }, { 1, 0 }, { 1, 1 }, { 0, 1 },
               { -1, 1 }, { -1, 0 } },
             { { -2, -2 }, { 0, -2 }, { 2, -2 }, { 2, 0 }, { 2, 2 }, { 0, 2 },
               { -2, 2 }, { -2, 0 } },
             { { -4, -4 }, { 0, -4 }, { 4, -4 }, { 4, 0 }, { 4, 4 }, { 0, 4 },
               { -4, 4 }, { -4, 0 } },
             { { -8, -8 }, { 0, -8 }, { 8, -8 }, { 8, 0 }, { 8, 8 }, { 0, 8 },
               { -8, 8 }, { -8, 0 } },
             { { -16, -16 }, { 0, -16 }, { 16, -16 }, { 16, 0 }, { 16, 16 },
               { 0, 16 }, { -16, 16 }, { -16, 0 } },
             { { -32, -32 }, { 0, -32 }, { 32, -32 }, { 32, 0 }, { 32, 32 },
               { 0, 32 }, { -32, 32 }, { -32, 0 } },
             { { -64, -64 }, { 0, -64 }, { 64, -64 }, { 64, 0 }, { 64, 64 },
               { 0, 64 }, { -64, 64 }, { -64, 0 } },
             { { -128, -128 }, { 0, -128 }, { 128, -128 }, { 128, 0 },
               { 128, 128 }, { 0, 128 }, { -128, 128 }, { -128, 0 } },
             { { -256, -256 }, { 0, -256 }, { 256, -256 }, { 256, 0 },
               { 256, 256 }, { 0, 256 }, { -256, 256 }, { -256, 0 } },
             { { -512, -512 }, { 0, -512 }, { 512, -512 }, { 512, 0 },
               { 512, 512 }, { 0, 512 }, { -512, 512 }, { -512, 0 } },
             { { -1024, -1024 }, { 0, -1024 }, { 1024, -1024 }, { 1024, 0 },
               { 1024, 1024 }, { 0, 1024 }, { -1024, 1024 }, { -1024, 0 } },
          { { -2048, -2048 }, { 0, -2048 }, { 2048, -2048 }, { 2048, 0 },
            { 2048, 2048 }, { 0, 2048 }, { -2048, 2048 }, { -2048, 0 } },
          { { -4096, -4096 }, { 0, -4096 }, { 4096, -4096 }, { 4096, 0 },
            { 4096, 4096 }, { 0, 4096 }, { -4096, 4096 }, { -4096, 0 } },
    };

  /* clang-format on */
  int radius = 1;
  cfg->enable_high_motion = enable_high_motion;
  const int max_search_steps =
      enable_high_motion ? MAX_PATTERN_SCALES : MAX_PATTERN_SCALES - 2;
  for (int i = 0; i < max_search_steps; ++i) {
    cfg->searches_per_step[i] = square_num_candidates[i];
    cfg->radius[i] = radius;
    for (int j = 0; j < MAX_PATTERN_CANDIDATES; ++j) {
      search_site *const site = &cfg->site[i][j];
      site->mv = square_candidates[i][j];
      site->offset = get_offset_from_fullmv(&site->mv, stride);
    }
    radius *= 2;
  }
  cfg->num_search_steps = max_search_steps;
}

// Search site initialization for HEX / FAST_HEX search methods.
void av2_init_motion_compensation_hex(search_site_config *cfg,
                                      int enable_high_motion, int stride) {
  cfg->stride = stride;
  // First scale has 8-closest points, the rest have 6 points in hex shape
  // at increasing scales.
  static const int hex_num_candidates[MAX_PATTERN_SCALES] = {
    8, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
  };
  // Note that the largest candidate step at each scale is 2^scale.
  /* clang-format off */
    static const FULLPEL_MV
        hex_candidates[MAX_PATTERN_SCALES][MAX_PATTERN_CANDIDATES] = {
        { { -1, -1 }, { 0, -1 }, { 1, -1 }, { 1, 0 }, { 1, 1 }, { 0, 1 },
          { -1, 1 }, { -1, 0 } },
        { { -1, -2 }, { 1, -2 }, { 2, 0 }, { 1, 2 }, { -1, 2 }, { -2, 0 } },
        { { -2, -4 }, { 2, -4 }, { 4, 0 }, { 2, 4 }, { -2, 4 }, { -4, 0 } },
        { { -4, -8 }, { 4, -8 }, { 8, 0 }, { 4, 8 }, { -4, 8 }, { -8, 0 } },
        { { -8, -16 }, { 8, -16 }, { 16, 0 }, { 8, 16 },
          { -8, 16 }, { -16, 0 } },
        { { -16, -32 }, { 16, -32 }, { 32, 0 }, { 16, 32 }, { -16, 32 },
          { -32, 0 } },
        { { -32, -64 }, { 32, -64 }, { 64, 0 }, { 32, 64 }, { -32, 64 },
          { -64, 0 } },
        { { -64, -128 }, { 64, -128 }, { 128, 0 }, { 64, 128 },
          { -64, 128 }, { -128, 0 } },
        { { -128, -256 }, { 128, -256 }, { 256, 0 }, { 128, 256 },
          { -128, 256 }, { -256, 0 } },
        { { -256, -512 }, { 256, -512 }, { 512, 0 }, { 256, 512 },
          { -256, 512 }, { -512, 0 } },
        { { -512, -1024 }, { 512, -1024 }, { 1024, 0 }, { 512, 1024 },
          { -512, 1024 }, { -1024, 0 } },
          { { -1024, -2048 }, { 1024, -2048 }, { 2048, 0 }, { 1024, 2048 },
            { -1024, 2048 }, { -2048, 0 } },
          { { -2048, -4096 }, { 2048, -4096 }, { 4096, 0 }, { 2048, 4096 },
            { -2048, 4096 }, { -4096, 0 } },
    };

  /* clang-format on */
  int radius = 1;
  cfg->enable_high_motion = enable_high_motion;
  const int max_search_steps =
      enable_high_motion ? MAX_PATTERN_SCALES : MAX_PATTERN_SCALES - 2;
  for (int i = 0; i < max_search_steps; ++i) {
    cfg->searches_per_step[i] = hex_num_candidates[i];
    cfg->radius[i] = radius;
    for (int j = 0; j < hex_num_candidates[i]; ++j) {
      search_site *const site = &cfg->site[i][j];
      site->mv = hex_candidates[i][j];
      site->offset = get_offset_from_fullmv(&site->mv, stride);
    }
    radius *= 2;
  }
  cfg->num_search_steps = max_search_steps;
}

// Checks whether the mv is within range of the mv_limits
static INLINE int check_bounds(const FullMvLimits *mv_limits, int row, int col,
                               int range) {
  return ((row - range) >= mv_limits->row_min) &
         ((row + range) <= mv_limits->row_max) &
         ((col - range) >= mv_limits->col_min) &
         ((col + range) <= mv_limits->col_max);
}

int av2_get_mv_err_cost(const MV *mv, const MV_COST_PARAMS *mv_cost_params) {
  return mv_err_cost(*mv, mv_cost_params);
}

static INLINE int get_mvpred_var_cost(
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params, const FULLPEL_MV *this_mv) {
  const avm_variance_fn_ptr_t *vfp = ms_params->vfp;
  MV sub_this_mv = get_mv_from_fullmv(this_mv);
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const uint16_t *src_buf = src->buf;
  const int src_stride = src->stride;
  const int ref_stride = ref->stride;

  unsigned unused;
  int bestsme;

  bestsme = vfp->vf(src_buf, src_stride, get_buf_from_fullmv(ref, this_mv),
                    ref_stride, &unused);
  MV sub_mv_offset = { 0, 0 };
  get_phase_from_mv(*ms_params->mv_cost_params.ref_mv, &sub_mv_offset,
                    ms_params->mv_cost_params.pb_mv_precision);
  if (ms_params->mv_cost_params.pb_mv_precision >= MV_PRECISION_HALF_PEL) {
    sub_this_mv.col += sub_mv_offset.col;
    sub_this_mv.row += sub_mv_offset.row;
  }
  bestsme += mv_err_cost(sub_this_mv, &ms_params->mv_cost_params);

  return bestsme;
}

static INLINE int get_mvpred_sad(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                                 const struct buf_2d *const src,
                                 const uint16_t *const ref_address,
                                 const int ref_stride) {
  const uint16_t *src_buf = src->buf;
  const int src_stride = src->stride;

  return ms_params->sdf(src_buf, src_stride, ref_address, ref_stride);
}

static INLINE int get_mvpred_compound_var_cost(
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params, const FULLPEL_MV *this_mv) {
  const avm_variance_fn_ptr_t *vfp = ms_params->vfp;
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const uint16_t *src_buf = src->buf;
  const int src_stride = src->stride;
  const int ref_stride = ref->stride;

  const uint8_t *mask = ms_params->ms_buffers.mask;
  const uint16_t *second_pred = ms_params->ms_buffers.second_pred;
  const int mask_stride = ms_params->ms_buffers.mask_stride;
  const int invert_mask = ms_params->ms_buffers.inv_mask;
  unsigned unused;
  int bestsme;

  if (mask) {
    bestsme = vfp->msvf(get_buf_from_fullmv(ref, this_mv), ref_stride, 0, 0,
                        src_buf, src_stride, second_pred, mask, mask_stride,
                        invert_mask, &unused);
  } else if (second_pred) {
    bestsme = vfp->svaf(get_buf_from_fullmv(ref, this_mv), ref_stride, 0, 0,
                        src_buf, src_stride, &unused, second_pred);
  } else {
    bestsme = vfp->vf(src_buf, src_stride, get_buf_from_fullmv(ref, this_mv),
                      ref_stride, &unused);
  }

  MV sub_this_mv = get_mv_from_fullmv(this_mv);
  MV sub_mv_offset = { 0, 0 };
  get_phase_from_mv(*ms_params->mv_cost_params.ref_mv, &sub_mv_offset,
                    ms_params->mv_cost_params.pb_mv_precision);
  if (ms_params->mv_cost_params.pb_mv_precision >= MV_PRECISION_HALF_PEL) {
    sub_this_mv.col += sub_mv_offset.col;
    sub_this_mv.row += sub_mv_offset.row;
  }
  bestsme += mv_err_cost(sub_this_mv, &ms_params->mv_cost_params);

  return bestsme;
}

// Set weighting factor for two reference frames
static INLINE void set_cmp_weight(const MB_MODE_INFO *mi, int invert_mask,
                                  CWP_PARAMS *cwp_param) {
  int weight = get_cwp_idx(mi);
  weight = invert_mask ? (1 << CWP_WEIGHT_BITS) - weight : weight;
  cwp_param->fwd_offset = weight;
  cwp_param->bck_offset = (1 << CWP_WEIGHT_BITS) - weight;
}

static INLINE int get_mvpred_compound_sad(
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
    const struct buf_2d *const src, const uint16_t *const ref_address,
    const int ref_stride) {
  const avm_variance_fn_ptr_t *vfp = ms_params->vfp;
  const uint16_t *src_buf = src->buf;
  const int src_stride = src->stride;

  const uint8_t *mask = ms_params->ms_buffers.mask;
  const uint16_t *second_pred = ms_params->ms_buffers.second_pred;
  const int mask_stride = ms_params->ms_buffers.mask_stride;
  const int invert_mask = ms_params->ms_buffers.inv_mask;

  if (mask) {
    return vfp->msdf(src_buf, src_stride, ref_address, ref_stride, second_pred,
                     mask, mask_stride, invert_mask);
  } else if (second_pred) {
    const MB_MODE_INFO *mi = ms_params->xd->mi[0];
    if (get_cwp_idx(mi) != CWP_EQUAL) {
      CWP_PARAMS cwp_param;
      set_cmp_weight(mi, invert_mask, &cwp_param);

      return vfp->jsdaf(src_buf, src_stride, ref_address, ref_stride,
                        second_pred, &cwp_param);
    }
    return vfp->sdaf(src_buf, src_stride, ref_address, ref_stride, second_pred);
  } else {
    return ms_params->sdf(src_buf, src_stride, ref_address, ref_stride);
  }
}

// Calculates and returns a sad+mvcost list around an integer best pel during
// fullpixel motion search. The resulting list can be used to speed up subpel
// motion search later.
#define USE_SAD_COSTLIST 1

// calc_int_cost_list uses var to populate the costlist, which is more accurate
// than sad but slightly slower.
static AVM_FORCE_INLINE void calc_int_cost_list(
    const FULLPEL_MV best_mv, const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
    int *cost_list) {
  static const FULLPEL_MV neighbors[4] = {
    { 0, -1 }, { 1, 0 }, { 0, 1 }, { -1, 0 }
  };
  const int br = best_mv.row;
  const int bc = best_mv.col;
  // costlist is not supported for the 2/4 MV precision
  assert(ms_params->mv_cost_params.pb_mv_precision >= MV_PRECISION_ONE_PEL);

  cost_list[0] = get_mvpred_var_cost(ms_params, &best_mv);

  if (check_bounds(&ms_params->mv_limits, br, bc, 1)) {
    for (int i = 0; i < 4; i++) {
      const FULLPEL_MV neighbor_mv = { br + neighbors[i].row,
                                       bc + neighbors[i].col };
      cost_list[i + 1] = get_mvpred_var_cost(ms_params, &neighbor_mv);
    }
  } else {
    for (int i = 0; i < 4; i++) {
      const FULLPEL_MV neighbor_mv = { br + neighbors[i].row,
                                       bc + neighbors[i].col };
      if (!av2_is_fullmv_in_range(&ms_params->mv_limits, neighbor_mv,
                                  ms_params->mv_cost_params.pb_mv_precision)) {
        cost_list[i + 1] = INT_MAX;
      } else {
        cost_list[i + 1] = get_mvpred_var_cost(ms_params, &neighbor_mv);
      }
    }
  }
}

// calc_int_sad_list uses sad to populate the costlist, which is less accurate
// than var but faster.
static AVM_FORCE_INLINE void calc_int_sad_list(
    const FULLPEL_MV best_mv, const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
    int *cost_list, int costlist_has_sad) {
  static const FULLPEL_MV neighbors[4] = {
    { 0, -1 }, { 1, 0 }, { 0, 1 }, { -1, 0 }
  };
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const int ref_stride = ref->stride;
  const int br = best_mv.row;
  const int bc = best_mv.col;
  assert(av2_is_fullmv_in_range(&ms_params->mv_limits, best_mv,
                                ms_params->mv_cost_params.pb_mv_precision));

  // costlist is not supported for the 2/4 MV precision
  assert(ms_params->mv_cost_params.pb_mv_precision >= MV_PRECISION_ONE_PEL);

  // Refresh the costlist it does not contain valid sad
  if (!costlist_has_sad) {
    if (ms_params->is_intra_mode &&
        ms_params->cm->features.allow_local_intrabc) {
      MV sub_mv = { (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(best_mv.row),
                    (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(best_mv.col) };
      int flag = av2_is_dv_valid(sub_mv, ms_params->cm, ms_params->xd,
                                 ms_params->mi_row, ms_params->mi_col,
                                 ms_params->bsize, ms_params->mib_size_log2);
      if (flag) {
        cost_list[0] = get_mvpred_sad(
            ms_params, src, get_buf_from_fullmv(ref, &best_mv), ref_stride);
      } else {
        cost_list[0] = INT_MAX;
      }
    } else {
      cost_list[0] = get_mvpred_sad(
          ms_params, src, get_buf_from_fullmv(ref, &best_mv), ref_stride);
    }

    if (check_bounds(&ms_params->mv_limits, br, bc, 1)) {
      for (int i = 0; i < 4; i++) {
        const FULLPEL_MV this_mv = { br + neighbors[i].row,
                                     bc + neighbors[i].col };
        if (ms_params->is_intra_mode &&
            ms_params->cm->features.allow_local_intrabc) {
          MV sub_mv = { (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(this_mv.row),
                        (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(this_mv.col) };
          int flag = av2_is_dv_valid(
              sub_mv, ms_params->cm, ms_params->xd, ms_params->mi_row,
              ms_params->mi_col, ms_params->bsize, ms_params->mib_size_log2);
          if (flag) {
            cost_list[i + 1] = get_mvpred_sad(
                ms_params, src, get_buf_from_fullmv(ref, &this_mv), ref_stride);
          } else {
            cost_list[i + 1] = INT_MAX;
          }
        } else {
          cost_list[i + 1] = get_mvpred_sad(
              ms_params, src, get_buf_from_fullmv(ref, &this_mv), ref_stride);
        }
      }
    } else {
      for (int i = 0; i < 4; i++) {
        const FULLPEL_MV this_mv = { br + neighbors[i].row,
                                     bc + neighbors[i].col };
        if (!av2_is_fullmv_in_range(
                &ms_params->mv_limits, this_mv,
                ms_params->mv_cost_params.pb_mv_precision)) {
          cost_list[i + 1] = INT_MAX;
        } else {
          if (ms_params->is_intra_mode &&
              ms_params->cm->features.allow_local_intrabc) {
            MV sub_mv = { (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(this_mv.row),
                          (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(this_mv.col) };
            int flag = av2_is_dv_valid(
                sub_mv, ms_params->cm, ms_params->xd, ms_params->mi_row,
                ms_params->mi_col, ms_params->bsize, ms_params->mib_size_log2);
            if (flag) {
              cost_list[i + 1] = get_mvpred_sad(
                  ms_params, src, get_buf_from_fullmv(ref, &this_mv),
                  ref_stride);
            } else {
              cost_list[i + 1] = INT_MAX;
            }
          } else {
            cost_list[i + 1] = get_mvpred_sad(
                ms_params, src, get_buf_from_fullmv(ref, &this_mv), ref_stride);
          }
        }
      }
    }
  }

  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  cost_list[0] += mvsad_err_cost(best_mv, mv_cost_params);

  for (int idx = 0; idx < 4; idx++) {
    if (cost_list[idx + 1] != INT_MAX) {
      const FULLPEL_MV this_mv = { br + neighbors[idx].row,
                                   bc + neighbors[idx].col };
      cost_list[idx + 1] += mvsad_err_cost(this_mv, mv_cost_params);
    }
  }
}

// Computes motion vector cost and adds to the sad cost.
// Then updates the best sad and motion vectors.
// Inputs:
//   this_sad: the sad to be evaluated.
//   mv: the current motion vector.
//   mv_cost_params: a structure containing information to compute mv cost.
//   best_sad: the current best sad.
//   raw_best_sad (optional): the current best sad without calculating mv cost.
//   best_mv: the current best motion vector.
//   second_best_mv (optional): the second best motion vector up to now.
// Modifies:
//   best_sad, raw_best_sad, best_mv, second_best_mv
//   If the current sad is lower than the current best sad.
// Returns:
//   Whether the input sad (mv) is better than the current best.
static int update_mvs_and_sad(const unsigned int this_sad, const FULLPEL_MV *mv,
                              const MV_COST_PARAMS *mv_cost_params,
                              unsigned int *best_sad,
                              unsigned int *raw_best_sad, FULLPEL_MV *best_mv,
                              FULLPEL_MV *second_best_mv) {
  if (this_sad >= *best_sad) return 0;

  // Add the motion vector cost.
  const unsigned int sad = this_sad + mvsad_err_cost(*mv, mv_cost_params);
  if (sad < *best_sad) {
    if (raw_best_sad) *raw_best_sad = this_sad;
    *best_sad = sad;
    if (second_best_mv) *second_best_mv = *best_mv;
    *best_mv = *mv;
    return 1;
  }
  return 0;
}

// Prices up to n candidates around temp_best_mv. With the Vulkan hook enabled
// this is a single dispatch for the whole search step; otherwise it calls the
// per-candidate SAD function. Candidates outside the MV limits are left as
// UINT_MAX and skipped by the caller.
static void calc_sad_batch_prices(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                                  const FULLPEL_MV *temp_best_mv,
                                  int search_step, int cand_start, int n,
                                  FULLPEL_MV *mvs, unsigned int *sads) {
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const search_site *site = ms_params->search_sites->site[search_step];
  int handled = 0;
#if defined(AVM_GPU_HOOKS)
  const uint16_t *ref_ptrs[AVM_GPU_HOOK_MAX_BATCH];
  int valid = 0;
#endif

  for (int i = 0; i < n; i++) {
    mvs[i].row = temp_best_mv->row + site[cand_start + i].mv.row;
    mvs[i].col = temp_best_mv->col + site[cand_start + i].mv.col;
    sads[i] = UINT_MAX;
#if defined(AVM_GPU_HOOKS)
    ref_ptrs[i] = NULL;
    if (av2_is_fullmv_in_range(&ms_params->mv_limits, mvs[i],
                               ms_params->mv_cost_params.pb_mv_precision)) {
      ref_ptrs[i] = get_buf_from_fullmv(ref, &mvs[i]);
      valid++;
    }
#endif
  }

#if defined(AVM_GPU_HOOKS)
  if (AVM_GPU_HOOKS_LIVE() && valid > 0) {
    const BLOCK_SIZE bsize = ms_params->bsize;
    handled = avm_gpu_hook_sad_multi(src->buf, src->stride, ref_ptrs,
                                     ref->stride, block_size_wide[bsize],
                                     block_size_high[bsize], n, sads);
  }
#endif

  if (handled) return;

  for (int i = 0; i < n; i++) {
    if (!av2_is_fullmv_in_range(&ms_params->mv_limits, mvs[i],
                                ms_params->mv_cost_params.pb_mv_precision)) {
      sads[i] = UINT_MAX;
      continue;
    }
    sads[i] = ms_params->sdf(src->buf, src->stride,
                             get_buf_from_fullmv(ref, &mvs[i]), ref->stride);
  }
}

// Prices the whole candidate set of one search step in one call, then applies
// the usual best-MV updates in candidate order.
static void calc_sad_batch_update_bestmv(
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
    const MV_COST_PARAMS *mv_cost_params, FULLPEL_MV *best_mv,
    FULLPEL_MV *temp_best_mv, unsigned int *bestsad, unsigned int *raw_bestsad,
    int search_step, int *best_site, int n, int cand_start) {
  FULLPEL_MV mvs[AVM_GPU_HOOK_MAX_BATCH];
  unsigned int sads[AVM_GPU_HOOK_MAX_BATCH];
  assert(n <= AVM_GPU_HOOK_MAX_BATCH);
  calc_sad_batch_prices(ms_params, temp_best_mv, search_step, cand_start, n,
                        mvs, sads);
  for (int i = 0; i < n; i++) {
    if (sads[i] == UINT_MAX) continue;
    const int found_better_mv = update_mvs_and_sad(
        sads[i], &mvs[i], mv_cost_params, bestsad, raw_bestsad, best_mv,
        /*second_best_mv=*/NULL);
    if (found_better_mv) *best_site = cand_start + i;
  }
}

// Generic pattern search function that searches over multiple scales.
// Each scale can have a different number of candidates and shape of
// candidates as indicated in the num_candidates and candidates arrays
// passed into this function
static int pattern_search(FULLPEL_MV start_mv,
                          const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                          int search_step, const int do_init_search,
                          int *cost_list, FULLPEL_MV *best_mv) {
  static const int search_steps[MAX_MVSEARCH_STEPS] = {
    12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
  };
  int i, s, t;

  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const search_site_config *search_sites = ms_params->search_sites;
  const int *num_candidates = search_sites->searches_per_step;
  const int ref_stride = ref->stride;
  const int last_is_4 = num_candidates[0] == 4;
  int br, bc;
  unsigned int bestsad = UINT_MAX, raw_bestsad = UINT_MAX;
  int thissad;
  int k = -1;
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  search_step = AVMMIN(search_step, MAX_MVSEARCH_STEPS - 1);
  if (!search_sites->enable_high_motion) {
    search_step = AVMMAX(search_step, 2);
  }
  assert(search_step >= 0);
  assert(ms_params->mv_cost_params.pb_mv_precision >= MV_PRECISION_ONE_PEL);

  int best_init_s = search_steps[search_step];
  // adjust ref_mv to make sure it is within MV range
  clamp_fullmv(&start_mv, &ms_params->mv_limits);
  br = start_mv.row;
  bc = start_mv.col;
  if (cost_list != NULL) {
    cost_list[0] = cost_list[1] = cost_list[2] = cost_list[3] = cost_list[4] =
        INT_MAX;
  }
  int costlist_has_sad = 0;

  // Work out the start point for the search
  raw_bestsad = get_mvpred_sad(ms_params, src,
                               get_buf_from_fullmv(ref, &start_mv), ref_stride);
  bestsad = raw_bestsad + mvsad_err_cost(start_mv, mv_cost_params);

  // Search all possible scales up to the search param around the center point
  // pick the scale of the point that is best as the starting scale of
  // further steps around it.
  if (do_init_search) {
    s = best_init_s;
    best_init_s = -1;
    for (t = 0; t <= s; ++t) {
      int best_site = -1;
      FULLPEL_MV temp_best_mv;
      temp_best_mv.row = br;
      temp_best_mv.col = bc;
      calc_sad_batch_update_bestmv(ms_params, mv_cost_params, best_mv,
                                   &temp_best_mv, &bestsad, &raw_bestsad, t,
                                   &best_site, num_candidates[t], 0);
      if (best_site == -1) {
        continue;
      } else {
        best_init_s = t;
        k = best_site;
      }
    }
    if (best_init_s != -1) {
      br += search_sites->site[best_init_s][k].mv.row;
      bc += search_sites->site[best_init_s][k].mv.col;
    }
  }

  // If the center point is still the best, just skip this and move to
  // the refinement step.
  if (best_init_s != -1) {
    const int last_s = (last_is_4 && cost_list != NULL);
    int best_site = -1;
    s = best_init_s;

    for (; s >= last_s; s--) {
      // No need to search all points the 1st time if initial search was used
      if (!do_init_search || s != best_init_s) {
        FULLPEL_MV temp_best_mv;
        temp_best_mv.row = br;
        temp_best_mv.col = bc;
        calc_sad_batch_update_bestmv(ms_params, mv_cost_params, best_mv,
                                     &temp_best_mv, &bestsad, &raw_bestsad, s,
                                     &best_site, num_candidates[s], 0);

        if (best_site == -1) {
          continue;
        } else {
          br += search_sites->site[s][best_site].mv.row;
          bc += search_sites->site[s][best_site].mv.col;
          k = best_site;
        }
      }

      do {
        int next_chkpts_indices[PATTERN_CANDIDATES_REF];
        best_site = -1;
        next_chkpts_indices[0] = (k == 0) ? num_candidates[s] - 1 : k - 1;
        next_chkpts_indices[1] = k;
        next_chkpts_indices[2] = (k == num_candidates[s] - 1) ? 0 : k + 1;

        if (check_bounds(&ms_params->mv_limits, br, bc, 1 << s)) {
          for (i = 0; i < PATTERN_CANDIDATES_REF; i++) {
            const FULLPEL_MV this_mv = {
              br + search_sites->site[s][next_chkpts_indices[i]].mv.row,
              bc + search_sites->site[s][next_chkpts_indices[i]].mv.col
            };
            thissad = get_mvpred_sad(
                ms_params, src, get_buf_from_fullmv(ref, &this_mv), ref_stride);
            const int found_better_mv =
                update_mvs_and_sad(thissad, &this_mv, mv_cost_params, &bestsad,
                                   &raw_bestsad, best_mv,
                                   /*second_best_mv=*/NULL);
            if (found_better_mv) best_site = i;
          }
        } else {
          for (i = 0; i < PATTERN_CANDIDATES_REF; i++) {
            const FULLPEL_MV this_mv = {
              br + search_sites->site[s][next_chkpts_indices[i]].mv.row,
              bc + search_sites->site[s][next_chkpts_indices[i]].mv.col
            };
            if (!av2_is_fullmv_in_range(
                    &ms_params->mv_limits, this_mv,
                    ms_params->mv_cost_params.pb_mv_precision))
              continue;
            thissad = get_mvpred_sad(
                ms_params, src, get_buf_from_fullmv(ref, &this_mv), ref_stride);
            const int found_better_mv =
                update_mvs_and_sad(thissad, &this_mv, mv_cost_params, &bestsad,
                                   &raw_bestsad, best_mv,
                                   /*second_best_mv=*/NULL);
            if (found_better_mv) best_site = i;
          }
        }

        if (best_site != -1) {
          k = next_chkpts_indices[best_site];
          br += search_sites->site[s][k].mv.row;
          bc += search_sites->site[s][k].mv.col;
        }
      } while (best_site != -1);
    }

    // Note: If we enter the if below, then cost_list must be non-NULL.
    if (s == 0) {
      cost_list[0] = raw_bestsad;
      costlist_has_sad = 1;
      if (!do_init_search || s != best_init_s) {
        if (check_bounds(&ms_params->mv_limits, br, bc, 1 << s)) {
          for (i = 0; i < num_candidates[s]; i++) {
            const FULLPEL_MV this_mv = { br + search_sites->site[s][i].mv.row,
                                         bc + search_sites->site[s][i].mv.col };
            cost_list[i + 1] = thissad = get_mvpred_sad(
                ms_params, src, get_buf_from_fullmv(ref, &this_mv), ref_stride);
            const int found_better_mv =
                update_mvs_and_sad(thissad, &this_mv, mv_cost_params, &bestsad,
                                   &raw_bestsad, best_mv,
                                   /*second_best_mv=*/NULL);
            if (found_better_mv) best_site = i;
          }
        } else {
          for (i = 0; i < num_candidates[s]; i++) {
            const FULLPEL_MV this_mv = { br + search_sites->site[s][i].mv.row,
                                         bc + search_sites->site[s][i].mv.col };
            if (!av2_is_fullmv_in_range(
                    &ms_params->mv_limits, this_mv,
                    ms_params->mv_cost_params.pb_mv_precision))
              continue;
            cost_list[i + 1] = thissad = get_mvpred_sad(
                ms_params, src, get_buf_from_fullmv(ref, &this_mv), ref_stride);
            const int found_better_mv =
                update_mvs_and_sad(thissad, &this_mv, mv_cost_params, &bestsad,
                                   &raw_bestsad, best_mv,
                                   /*second_best_mv=*/NULL);
            if (found_better_mv) best_site = i;
          }
        }

        if (best_site != -1) {
          br += search_sites->site[s][best_site].mv.row;
          bc += search_sites->site[s][best_site].mv.col;
          k = best_site;
        }
      }
      while (best_site != -1) {
        int next_chkpts_indices[PATTERN_CANDIDATES_REF];
        best_site = -1;
        next_chkpts_indices[0] = (k == 0) ? num_candidates[s] - 1 : k - 1;
        next_chkpts_indices[1] = k;
        next_chkpts_indices[2] = (k == num_candidates[s] - 1) ? 0 : k + 1;
        cost_list[1] = cost_list[2] = cost_list[3] = cost_list[4] = INT_MAX;
        cost_list[((k + 2) % 4) + 1] = cost_list[0];
        cost_list[0] = raw_bestsad;

        if (check_bounds(&ms_params->mv_limits, br, bc, 1 << s)) {
          for (i = 0; i < PATTERN_CANDIDATES_REF; i++) {
            const FULLPEL_MV this_mv = {
              br + search_sites->site[s][next_chkpts_indices[i]].mv.row,
              bc + search_sites->site[s][next_chkpts_indices[i]].mv.col
            };
            cost_list[next_chkpts_indices[i] + 1] = thissad = get_mvpred_sad(
                ms_params, src, get_buf_from_fullmv(ref, &this_mv), ref_stride);
            const int found_better_mv =
                update_mvs_and_sad(thissad, &this_mv, mv_cost_params, &bestsad,
                                   &raw_bestsad, best_mv,
                                   /*second_best_mv=*/NULL);
            if (found_better_mv) best_site = i;
          }
        } else {
          for (i = 0; i < PATTERN_CANDIDATES_REF; i++) {
            const FULLPEL_MV this_mv = {
              br + search_sites->site[s][next_chkpts_indices[i]].mv.row,
              bc + search_sites->site[s][next_chkpts_indices[i]].mv.col
            };
            if (!av2_is_fullmv_in_range(
                    &ms_params->mv_limits, this_mv,
                    ms_params->mv_cost_params.pb_mv_precision)) {
              cost_list[next_chkpts_indices[i] + 1] = INT_MAX;
              continue;
            }
            cost_list[next_chkpts_indices[i] + 1] = thissad = get_mvpred_sad(
                ms_params, src, get_buf_from_fullmv(ref, &this_mv), ref_stride);
            const int found_better_mv =
                update_mvs_and_sad(thissad, &this_mv, mv_cost_params, &bestsad,
                                   &raw_bestsad, best_mv,
                                   /*second_best_mv=*/NULL);
            if (found_better_mv) best_site = i;
          }
        }

        if (best_site != -1) {
          k = next_chkpts_indices[best_site];
          br += search_sites->site[s][k].mv.row;
          bc += search_sites->site[s][k].mv.col;
        }
      }
    }
  }

  best_mv->row = br;
  best_mv->col = bc;

  // Returns the one-away integer pel cost/sad around the best as follows:
  // cost_list[0]: cost/sad at the best integer pel
  // cost_list[1]: cost/sad at delta {0, -1} (left)   from the best integer pel
  // cost_list[2]: cost/sad at delta { 1, 0} (bottom) from the best integer pel
  // cost_list[3]: cost/sad at delta { 0, 1} (right)  from the best integer pel
  // cost_list[4]: cost/sad at delta {-1, 0} (top)    from the best integer pel
  if (cost_list) {
    if (USE_SAD_COSTLIST) {
      calc_int_sad_list(*best_mv, ms_params, cost_list, costlist_has_sad);
    } else {
      calc_int_cost_list(*best_mv, ms_params, cost_list);
    }
  }
  best_mv->row = br;
  best_mv->col = bc;

  const int var_cost = get_mvpred_var_cost(ms_params, best_mv);
  return var_cost;
}

// For the following foo_search, the input arguments are:
// start_mv: where we are starting our motion search
// ms_params: a collection of motion search parameters
// search_step: how many steps to skip in our motion search. For example,
//   a value 3 suggests that 3 search steps have already taken place prior to
//   this function call, so we jump directly to step 4 of the search process
// do_init_search: if on, do an initial search of all possible scales around the
//   start_mv, and then pick the best scale.
// cond_list: used to hold the cost around the best full mv so we can use it to
//   speed up subpel search later.
// best_mv: the best mv found in the motion search
static int hex_search(const FULLPEL_MV start_mv,
                      const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                      const int search_step, const int do_init_search,
                      int *cost_list, FULLPEL_MV *best_mv) {
  return pattern_search(start_mv, ms_params, search_step, do_init_search,
                        cost_list, best_mv);
}

static int bigdia_search(const FULLPEL_MV start_mv,
                         const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                         const int search_step, const int do_init_search,
                         int *cost_list, FULLPEL_MV *best_mv) {
  return pattern_search(start_mv, ms_params, search_step, do_init_search,
                        cost_list, best_mv);
}

static int square_search(const FULLPEL_MV start_mv,
                         const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                         const int search_step, const int do_init_search,
                         int *cost_list, FULLPEL_MV *best_mv) {
  return pattern_search(start_mv, ms_params, search_step, do_init_search,
                        cost_list, best_mv);
}

static int fast_hex_search(const FULLPEL_MV start_mv,
                           const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                           const int search_step, const int do_init_search,
                           int *cost_list, FULLPEL_MV *best_mv) {
  return hex_search(start_mv, ms_params,
                    AVMMAX(MAX_MVSEARCH_STEPS - 2, search_step), do_init_search,
                    cost_list, best_mv);
}

static int fast_dia_search(const FULLPEL_MV start_mv,
                           const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                           const int search_step, const int do_init_search,
                           int *cost_list, FULLPEL_MV *best_mv) {
  return bigdia_search(start_mv, ms_params,
                       AVMMAX(MAX_MVSEARCH_STEPS - 2, search_step),
                       do_init_search, cost_list, best_mv);
}

static int fast_bigdia_search(const FULLPEL_MV start_mv,
                              const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                              const int search_step, const int do_init_search,
                              int *cost_list, FULLPEL_MV *best_mv) {
  return bigdia_search(start_mv, ms_params,
                       AVMMAX(MAX_MVSEARCH_STEPS - 3, search_step),
                       do_init_search, cost_list, best_mv);
}

#if defined(AVM_GPU_HOOKS)
/* Speculative SAD cache for the batched search.
 *
 * Every candidate of a search is an address inside the reference frame, and
 * the reference pixels (and the source block) do not change while one
 * diamond_search_sad() call runs, so the address is a sound key for that call.
 * The motion search under a Vulkan hook uses it to price the *next* step's
 * sites in the same batch as the current one: the winner of a step is the
 * current centre or one of its candidates, so sites around all of them cover
 * every position the next step can ask for, and that step then needs no
 * dispatch at all.
 */
/* M2 measurement: how many searches a block gets, i.e. the largest batch a
 * bit-exact encoder could ever assemble without asking a different block - one
 * block's RD variants are independent computations, and "all searches of one
 * block" is the upper bound a within-block speculation could fill. The encoder
 * itself batches only the candidates of one search step (57.2 measured).
 * Keyed by the source block address, which is the block's identity; AV2_GPU_SB_STATS=1
 * prints it. (Keying by mi_row/mi_col was tried first and collapsed: some calls
 * arrive with those fields zeroed, so the max cell absorbed half the frame.)
 */
#define GPU_SB_CELLS (1 << 16)
static intptr_t g_sb_keys[GPU_SB_CELLS];
static unsigned long g_sb_counts[GPU_SB_CELLS];
static unsigned long g_sb_total;
static int g_sb_registered;
static int g_sb_on = -1;

static void gpu_sb_report(void) {
  if (!getenv("AV2_GPU_SB_STATS") || !g_sb_total) return;
  unsigned long distinct = 0, mx = 0;
  for (int i = 0; i < GPU_SB_CELLS; i++) {
    if (!g_sb_keys[i]) continue;
    distinct++;
    if (g_sb_counts[i] > mx) mx = g_sb_counts[i];
  }
  fprintf(stderr,
          "avm_gpu: searches per block: %lu searches over %lu blocks, mean "
          "%.1f, max %lu\n",
          g_sb_total, distinct,
          distinct ? (double)g_sb_total / (double)distinct : 0.0, mx);
}

static void gpu_sb_add(const uint16_t *src) {
  if (g_sb_on < 0) g_sb_on = getenv("AV2_GPU_SB_STATS") != NULL;
  if (!g_sb_on || !src) return;
  if (!g_sb_registered) {
    g_sb_registered = 1;
    atexit(gpu_sb_report);
  }
  const size_t h = ((size_t)((uintptr_t)src >> 1)) & (GPU_SB_CELLS - 1);
  for (size_t i = 0; i < GPU_SB_CELLS; i++) {
    const size_t idx = (h + i) & (GPU_SB_CELLS - 1);
    if (g_sb_keys[idx] == (intptr_t)src) {
      g_sb_counts[idx]++;
      g_sb_total++;
      return;
    }
    if (!g_sb_keys[idx]) {
      g_sb_keys[idx] = (intptr_t)src;
      g_sb_counts[idx] = 1;
      g_sb_total++;
      return;
    }
  }
}

/* M2 sizing: what a "pre-price every position of a box around the start mv"
 * queue would have to cover. Counts the candidates the diamond actually prices
 * per search and how far each search strays from its start mv, so the box size
 * (and therefore the over-pricing) is a measured number. AV2_GPU_MV_STATS=1. */
#define GPU_MV_RAD_MAX 128
static unsigned long g_mv_sites, g_mv_searches, g_mv_rad[GPU_MV_RAD_MAX + 1];
static int g_mv_registered, g_mv_on = -1;

static void gpu_mv_report(void) {
  if (!getenv("AV2_GPU_MV_STATS") || !g_mv_searches) return;
  unsigned long cum = 0;
  unsigned long p50 = 0, p90 = 0, p99 = 0;
  for (int r = 0; r <= GPU_MV_RAD_MAX; r++) {
    cum += g_mv_rad[r];
    if (!p50 && cum * 2 >= g_mv_searches) p50 = (unsigned long)r;
    if (!p90 && cum * 10 >= g_mv_searches * 9) p90 = (unsigned long)r;
    if (!p99 && cum * 100 >= g_mv_searches * 99) p99 = (unsigned long)r;
  }
  fprintf(stderr,
          "avm_gpu: mv stats: %lu searches, %.1f sites/search, radius p50 %lu "
          "p90 %lu p99 %lu max %d\n",
          g_mv_searches, (double)g_mv_sites / (double)g_mv_searches, p50, p90,
          p99, GPU_MV_RAD_MAX);
}

/* M2: does a block's search start mv actually come from the neighbour
 * predictor? Records the start mvs the search loop is handed, so the
 * "blocks are not independent" claim is measured rather than assumed.
 * AV2_GPU_MVP_STATS=1 prints it. */
static unsigned long g_mvp_n, g_mvp_zero, g_mvp_nonzero, g_mvp_repeat;
static intptr_t g_mvp_block_key;
static FULLPEL_MV g_mvp_last;
static int g_mvp_registered, g_mvp_on = -1;

static void gpu_mvp_report(void) {
  if (!getenv("AV2_GPU_MVP_STATS") || !g_mvp_n) return;
  fprintf(stderr,
          "avm_gpu: start mvs: %lu searches, %lu zero (%.1f%%), %lu non-zero, "
          "%lu repeat the previous start in the same block (%.1f%%)\n",
          g_mvp_n, g_mvp_zero, 100.0 * (double)g_mvp_zero / (double)g_mvp_n,
          g_mvp_nonzero, g_mvp_repeat,
          100.0 * (double)g_mvp_repeat / (double)g_mvp_n);
}

/* AV2_GPU_QUEUE=1: the full-pel trajectory is a batched SAD-only ladder on both
 * sides - the device queue (avm_gpu_hook_search_queue) or the CPU replica
 * below when the queue declines. Selection ignores the RD term, so the stream
 * differs from a default encode; CPU and GPU must agree exactly.
 *
 * Span convention, from get_buf_from_fullmv(): a full-pel mv is an offset in
 * samples from ref->buf, so the queue's span is ref->buf shifted by
 * mv_limits->row_min, rows bounded by the limits and cols by the stride -
 * every address the kernel forms is inside a row it can prove. */
/* ---- exact memo for the queue (opt-in: AV2_GPU_QUEUE_MEMO=1) ----------- */
#define GPU_QMEMO_BITS 14
#define GPU_QMEMO_N (1 << GPU_QMEMO_BITS)
typedef struct {
  const uint16_t *src, *ref;
  int bsize, row, col, ref8r, ref8c, lo_r, hi_r, lo_c, hi_c, steps;
  uint64_t ladder, sig, csig;
  avm_gpu_queue_result res;
  int valid;
  int from_prefetch; /* stored by avm_gpu_queue_prefetch_refs() */
} gpu_qmemo_entry;
static gpu_qmemo_entry g_qmemo[GPU_QMEMO_N];
static pthread_mutex_t g_qmemo_lock = PTHREAD_MUTEX_INITIALIZER;
static unsigned long g_qmemo_hits, g_qmemo_miss;
static void gpu_qmemo_report(void) {
  const unsigned long n = g_qmemo_hits + g_qmemo_miss;
  if (!n) return;
  fprintf(stderr, "avm_gpu: queue memo: %lu lookups, %lu hits (%.1f%%)\n", n,
          g_qmemo_hits, 100.0 * (double)g_qmemo_hits / (double)n);
}
/* One switch for both the lookups in diamond_search_sad() and the prefetch
 * below: an answer stored by the prefetch is only ever read here. */
static int gpu_qmemo_on(void) {
  static int on = -1;
  if (on < 0) {
    const char *e = getenv("AV2_GPU_QUEUE_MEMO");
    on = (e && !strcmp(e, "1"));
    if (on) atexit(gpu_qmemo_report);
  }
  return on;
}
static uint64_t gpu_qmemo_hash(const gpu_qmemo_entry *k) {
  uint64_t h = (uint64_t)((uintptr_t)k->src >> 1) ^
               (uint64_t)((uintptr_t)k->ref >> 1) * 0x9e3779b97f4a7c15ull;
  const int v[10] = { k->bsize, k->row,  k->col,   k->ref8r, k->ref8c,
                      k->lo_r,  k->hi_r, k->lo_c,  k->hi_c,  k->steps };
  for (int i = 0; i < 10; i++)
    h = (h ^ (uint64_t)(unsigned)v[i]) * 0xc2b2ae3d27d4eb4full;
  h = (h ^ k->ladder) * 0x165667b19e3779f9ull;
  h = (h ^ k->sig) * 0x9e3779b97f4a7c15ull;
  h = (h ^ k->csig) * 0xc2b2ae3d27d4eb4full;
  return h ^ (h >> 29);
}
/* Source block samples plus 64 samples of the reference block at the start mv.
 * Only the start block is sampled on purpose: the full window reaches above and
 * left of the block and, in the first pass, outside the (downsampled) reference
 * buffer - ASan flagged exactly that read. The start block is inside the frame
 * by construction. */
static uint64_t gpu_qmemo_sig(const uint16_t *dense, int bw, int bh,
                              const uint16_t *ref, int ref_stride, int row0,
                              int col0) {
  uint64_t h = 0xcbf29ce484222325ull;
  const int n = bw * bh;
  for (int i = 0; i < n; i++) h = (h ^ dense[i]) * 0x100000001b3ull;
  for (int i = 0; i < 64; i++) {
    const int r = row0 + (i * 13) % bh;
    const int c = col0 + (i * 29) % bw;
    h = (h ^ ref[(size_t)r * ref_stride + c]) * 0x100000001b3ull;
  }
  return h;
}

/* AV2_GPU_QUEUE=1: the full-pel search is priced by the queue. Its trajectory
 * is diamond_search_sad()'s own (same sites, window, RD cost and stop rule), so
 * the stream is the CPU's; AV2_GPU_QUEUE_CPU=1 makes the queue decline and runs
 * the CPU mirror instead, which must give the same md5. */
/* What batch could an exact queue actually form? Count the full-pel searches
 * issued per 128x128 superblock (AV2_GPU_QUEUE_BATCH_STATS=1): the RD loop can
 * only be handed searches that belong to units it evaluates together, so this
 * is the ceiling on any dispatch. */
static unsigned long g_batch_searches, g_batch_done, g_batch_max, g_batch_hist[8];
static unsigned long g_batch_cur, g_batch_row = ~0ul, g_batch_col = ~0ul;
static void gpu_batch_report(void) {
  if (!g_batch_done) return;
  fprintf(stderr,
          "avm_gpu: batch ceiling: %lu superblocks, %lu searches, mean %.1f, "
          "max %lu, >=64 %lu, >=100 %lu\n",
          g_batch_done, g_batch_searches,
          (double)g_batch_searches / (double)g_batch_done, g_batch_max, g_batch_hist[4],
          g_batch_hist[5]);
}
static void gpu_batch_sb_add(const MACROBLOCKD *xd) {
  static int on = -1;
  if (on < 0) {
    on = getenv("AV2_GPU_QUEUE_BATCH_STATS") != NULL;
    if (on) atexit(gpu_batch_report);
  }
  if (!on || !xd) return;
  const unsigned long row = (unsigned long)xd->mi_row & ~31ul;
  const unsigned long col = (unsigned long)xd->mi_col & ~31ul;
  if (row != g_batch_row || col != g_batch_col) {
    if (g_batch_cur) {
      g_batch_done++;
      g_batch_searches += g_batch_cur;
      if (g_batch_cur > g_batch_max) g_batch_max = g_batch_cur;
      g_batch_hist[g_batch_cur >= 512 ? 7 : g_batch_cur >= 100 ? 5 : g_batch_cur >= 64 ? 4
                   : g_batch_cur >= 16 ? 3 : g_batch_cur >= 8 ? 2 : 1]++;
    }
    g_batch_cur = 0;
    g_batch_row = row;
    g_batch_col = col;
  }
  g_batch_cur++;
}

/* AV2_GPU_QUEUE_PROF=1: where a priced search's host time goes. The dispatch's
 * own wait is measured in the hook (AV2_GPU_QUEUE_STATS=1); this splits the
 * caller side into geometry, the dense source copy, the memo key (content
 * signature), the memo lookup and the hook call. */
#include <time.h>
static double gpu_prof_now(void) {
  struct timespec ts;
  timespec_get(&ts, TIME_UTC);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}
static struct {
  double geom, dense, key, memo, hook;
  unsigned long n;
  /* The CPU search's own time in a run where the queue is off: the cost the
   * queue has to beat. */
  double cpu;
  unsigned long cpu_n;
} g_prof;
static void gpu_prof_report(void) {
  if (g_prof.cpu_n)
    fprintf(stderr,
            "avm_gpu: cpu search: %lu calls, %.1f ms total, %.2f us/call\n",
            g_prof.cpu_n, g_prof.cpu / 1000.0,
            g_prof.cpu / (double)g_prof.cpu_n);
  if (!g_prof.n) return;
  fprintf(stderr,
          "avm_gpu: queue prof: %lu searches; per search geom %.2f us, dense "
          "%.2f us, key %.2f us, memo %.2f us, hook %.2f us\n",
          g_prof.n, g_prof.geom / g_prof.n, g_prof.dense / g_prof.n,
          g_prof.key / g_prof.n, g_prof.memo / g_prof.n,
          g_prof.hook / g_prof.n);
}
static int gpu_prof_on(void) {
  static int on = -1;
  if (on < 0) {
    on = getenv("AV2_GPU_QUEUE_PROF") != NULL;
    if (on) atexit(gpu_prof_report);
  }
  return on;
}

static int gpu_queue_on(void) {
  static int on = -1;
  if (on < 0) {
    const char *e = getenv("AV2_GPU_QUEUE");
    on = e && !strcmp(e, "1");
  }
  return on;
}

/* ---- M2: search queue ---------------------------------------------------
 * The queue prices full-pel diamond searches on the device. Its kernel is a
 * step-for-step replica of diamond_search_sad() below - same site table and
 * per-step candidate count, same mv window, same strict-< acceptance, same stop
 * rule, same second-best / num00 bookkeeping - and it compares
 * `sad + mvsad_err_cost()`, not raw SAD, so it selects exactly what the CPU
 * selects. gpu_sad_ladder() below is the CPU mirror of the same loop, used when
 * the queue declines; the two must agree bit-for-bit, and an encode with
 * AV2_GPU_QUEUE=1 must produce the CPU's stream.
 *
 * Coordinates: the reference plane (block position + mv), which keeps the span a
 * dispatch reads constant for a whole frame, so the reference stays resident.
 */
typedef struct gpu_queue_geom {
  int bw, bh;
  int row0, col0; /* the block's position inside the reference span */
  int limit_rows, limit_cols; /* pos-relative window bounds */
  int low_rows, low_cols;     /* pos-relative window origin */
  const uint16_t *span;
  const int *joint; /* shell-cost table, AVM_GPU_MV_JOINT_LEN ints */
  int sad_skip;     /* the encoder's downsampled SAD (ms_params->sdf == sdsf) */
  avm_gpu_mv_cost cost;
} gpu_queue_geom;

static unsigned long g_geom_ok, g_geom_fail;
static unsigned long g_geom_reason[8];
static void gpu_geom_report(void) {
  fprintf(stderr,
          "avm_gpu: queue geometry: %lu usable, %lu declined (plane %lu cost "
          "%lu intra %lu ibc %lu amvd %lu rowmin %lu colmin %lu colmax %lu)\n",
          g_geom_ok, g_geom_fail, g_geom_reason[0], g_geom_reason[1],
          g_geom_reason[2], g_geom_reason[3], g_geom_reason[4],
          g_geom_reason[5], g_geom_reason[6], g_geom_reason[7]);
}

static int gpu_queue_geometry(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                              gpu_queue_geom *g) {
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const MACROBLOCKD *const xd = ms_params->xd;
  const MV_COST_PARAMS *const mp = &ms_params->mv_cost_params;
  static int dbg = -1;
  if (dbg < 0) {
    dbg = getenv("AV2_GPU_QUEUE_DEBUG") != NULL;
    if (dbg) atexit(gpu_geom_report);
  }
#define GEOM_FAIL(why)                                                         \
  do {                                                                         \
    if (dbg) {                                                                 \
      g_geom_fail++;                                                           \
      g_geom_reason[(why)]++;                                                  \
    }                                                                          \
    return 0;                                                                  \
  } while (0)
  if (!ref || !ref->buf || !xd || ref->stride <= 0) GEOM_FAIL(0);
  /* Adaptive-mvd and intrabc-style costs have their own tables; leave them to
   * the CPU. is_intra_mode matters too even when the cost is an mv cost: with
   * intrabc enabled for the frame the CPU search also rejects each site with
   * av2_is_dv_valid() (a coded-region and chroma test, not a box), and the
   * kernel does not model it. Those searches are the inter ones on a frame that
   * allows intrabc - measured at 257k of 387k on the 640x360 clip - so
   * replicating that predicate is the next increment, not a detail. */
  if (ms_params->is_intra_mode || mp->is_adaptive_mvd || mp->is_ibc_cost ||
      !mp->mv_costs) {
    GEOM_FAIL(1);
  }
  /* Compound candidates price a masked / averaged SAD, not sdf. */
  if (ms_params->ms_buffers.mask || ms_params->ms_buffers.second_pred)
    GEOM_FAIL(1);
  const int bw = block_size_wide[ms_params->bsize];
  const int bh = block_size_high[ms_params->bsize];
  if (bw <= 0 || bh <= 0) return 0;

  memset(&g->cost, 0, sizeof(g->cost));
  switch (mp->mv_cost_type) {
    case MV_COST_ENTROPY: g->cost.type = 1; break;
    case MV_COST_L1_LOWRES: g->cost.type = 2; break;
    case MV_COST_L1_MIDRES: g->cost.type = 3; break;
    case MV_COST_L1_HDRES: g->cost.type = 4; break;
    case MV_COST_NONE: g->cost.type = 0; break;
    default: return 0;
  }
  const MvCosts *const mvc = mp->mv_costs;
  const MvSubpelPrecision pb = mp->pb_mv_precision;
  /* The encoder may price blocks with the downsampled SAD; the queue has to
   * use the same one or its totals differ. */
  g->sad_skip = (ms_params->vfp && ms_params->sdf == ms_params->vfp->sdsf);
  g->cost.sadperbit = mvc->sadperbit;
  g->cost.lsb = MV_PRECISION_ONE_EIGHTH_PEL - pb;
  MV ref8 = { GET_MV_SUBPEL(mp->full_ref_mv.row),
              GET_MV_SUBPEL(mp->full_ref_mv.col) };
  lower_mv_precision(&ref8, pb);
  for (int i = 0; i <= MAX_COL_TRUNCATED_UNARY_VAL; i++)
    for (int j = 0; j <= MAX_COL_TRUNCATED_UNARY_VAL; j++)
      g->cost.colg[i * 3 + j] = mvc->col_mv_greater_flags_costs[pb][i][j];
  for (int i = 0; i < NUM_CTX_COL_MV_INDEX; i++)
    for (int j = 0; j < 2; j++)
      g->cost.coli[i * 2 + j] = mvc->col_mv_index_cost[pb][i][j];
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++)
      g->cost.sign[i * 2 + j] = mvc->nmv_sign_cost[i][j];
  g->joint = g->cost.type == 1 ? &mvc->nmv_joint_shell_cost[pb][0] : NULL;

  /* Frame-stable span and position: ref->buf is the block's place in the
   * reference frame, so removing the block's own offset leaves the same base
   * for every block of the frame. (buf0 is not usable here: the encoder leaves
   * it equal to buf.) */
  /* The mv window reaches above and left of the block, so the span is anchored
   * that far above the plane's visible origin - inside the frame border, and
   * still the same anchor for every block of the frame (the block offset
   * cancels), which is what keeps the reference resident. */
  const int margin_r = 256;
  const int margin_c = 32;
  const int bx = xd->mi_col * MI_SIZE;
  const int by = xd->mi_row * MI_SIZE;
  g->span = ref->buf - (size_t)(by + margin_r) * ref->stride - (bx + margin_c);
  g->bw = bw;
  g->bh = bh;
  g->row0 = by + margin_r;
  g->col0 = bx + margin_c;
  /* The kernel accepts a position when 0 <= row < limit_rows and 0 <= col <
   * limit_cols, which has to be exactly the encoder's mv window. */
  if (g->row0 + ms_params->mv_limits.row_min < 0) {
    if (dbg) {
      static int once;
      if (once++ < 4)
        fprintf(stderr,
                "avm_gpu: geom rowmin: by %d bx %d row %d..%d col %d..%d bh %d "
                "stride %d\n",
                g->row0, g->col0, ms_params->mv_limits.row_min,
                ms_params->mv_limits.row_max, ms_params->mv_limits.col_min,
                ms_params->mv_limits.col_max, g->bh, ref->stride);
    }
    GEOM_FAIL(5);
  }
  if (g->col0 + ms_params->mv_limits.col_min < 0) GEOM_FAIL(6);
  g->limit_rows = g->row0 + ms_params->mv_limits.row_max + 1;
  g->limit_cols = g->col0 + ms_params->mv_limits.col_max + 1;
  g->low_rows = g->row0 + ms_params->mv_limits.row_min;
  g->low_cols = g->col0 + ms_params->mv_limits.col_min;
  /* The kernel's positions are plane-absolute, so the reference mv is too. */
  g->cost.ref_row8 = ref8.row + g->row0 * 8;
  g->cost.ref_col8 = ref8.col + g->col0 * 8;
  if (g->limit_cols > ref->stride) GEOM_FAIL(7);
#undef GEOM_FAIL
  if (dbg) g_geom_ok++;
  return 1;
}

/* diamond_search_sad()'s site table for `steps` steps, in search-site mv units
 * scaled to the encoder's precision: [step][AVM_GPU_Q_STEP_MAX][2] ints.
 * Returns 0 when a step has more candidates than the table holds. */
static int gpu_queue_fill_sites(const search_site_config *cfg, int steps,
                                int prec_multiplier, int *sites) {
  for (int k = 0; k < steps; k++) {
    const search_site *st = cfg->site[k];
    const int nk = cfg->searches_per_step[k];
    if (nk > AVM_GPU_Q_STEP_MAX) return 0;
    for (int i = 0; i < nk; i++) {
      sites[k * 2 * AVM_GPU_Q_STEP_MAX + i * 2] =
          st[1 + i].mv.row * prec_multiplier;
      sites[k * 2 * AVM_GPU_Q_STEP_MAX + i * 2 + 1] =
          st[1 + i].mv.col * prec_multiplier;
    }
  }
  return 1;
}

/* The caller's source block as one dense bw x bh buffer. Thread-local, grown
 * only: the queue's every entry point hands it the same layout. */
static uint16_t *gpu_queue_dense(const struct buf_2d *src, int bw, int bh) {
  static _Thread_local uint16_t *dense;
  static _Thread_local size_t dense_cap;
  const size_t need = (size_t)bw * (size_t)bh;
  if (need > dense_cap) {
    uint16_t *p2 = (uint16_t *)realloc(dense, need * sizeof(uint16_t));
    if (!p2) return NULL;
    dense = p2;
    dense_cap = need;
  }
  for (int y = 0; y < bh; y++)
    memcpy(dense + (size_t)y * bw, src->buf + (size_t)y * src->stride,
           (size_t)bw * sizeof(uint16_t));
  return dense;
}

/* The exact memo's key for one plane's search: everything the kernel prices
 * with, plus a content signature that samples the source block and the
 * reference block at the start mv. Shared by the lookups in
 * diamond_search_sad() and the prefetch, so a prefetched answer is found by
 * exactly the search it priced. */
static void gpu_qmemo_key(gpu_qmemo_entry *key,
                          const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                          const gpu_queue_geom *g, const uint16_t *span,
                          int row0, int col0, const int *sites, int steps,
                          int ref_stride, FULLPEL_MV start,
                          const uint16_t *dense) {
  memset(key, 0, sizeof(*key));
  key->src = ms_params->ms_buffers.src->buf;
  key->ref = span;
  key->bsize = (int)ms_params->bsize;
  key->row = start.row;
  key->col = start.col;
  key->ref8r = g->cost.ref_row8;
  key->ref8c = g->cost.ref_col8;
  key->lo_r = g->low_rows - g->row0;
  key->hi_r = g->limit_rows - 1 - g->row0;
  key->lo_c = g->low_cols - g->col0;
  key->hi_c = g->limit_cols - 1 - g->col0;
  key->steps = steps;
  for (int k = 0; k < steps; k++)
    for (int i = 0; i < ms_params->search_sites->searches_per_step[k] * 2; i++)
      key->ladder =
          (key->ladder ^
           (uint64_t)(unsigned)sites[k * 2 * AVM_GPU_Q_STEP_MAX + i]) *
          0x100000001b3ull;
  key->sig = gpu_qmemo_sig(dense, g->bw, g->bh, span, ref_stride,
                           row0 + start.row, col0 + start.col);
  key->csig = (uint64_t)(unsigned)g->cost.sadperbit ^
              (uint64_t)(unsigned)g->cost.lsb << 8 ^
              (uint64_t)(unsigned)g->cost.type << 16 ^
              (uint64_t)(unsigned)g->sad_skip << 24;
  for (int i = 0; i < 9; i++)
    key->csig = (key->csig ^ (uint64_t)(unsigned)g->cost.colg[i]) *
                0x100000001b3ull;
  for (int i = 0; i < 8; i++)
    key->csig = (key->csig ^ (uint64_t)(unsigned)g->cost.coli[i]) *
                0x100000001b3ull;
  for (int i = 0; i < 4; i++)
    key->csig = (key->csig ^ (uint64_t)(unsigned)g->cost.sign[i]) *
                0x100000001b3ull;
  if (g->joint)
    for (int i = 0; i < AVM_GPU_MV_JOINT_LEN; i += 997)
      key->csig = (key->csig ^ (uint64_t)(unsigned)g->joint[i]) *
                  0x100000001b3ull;
  key->valid = 1;
}

/* AV2_GPU_QUEUE_DEFER_SB=1: price one block's full-pel diamond search for both
 * materialised reference planes in a single queue call, before the caller's
 * per-reference searches run, and leave both answers in the exact memo keyed
 * by plane. Nothing else changes: the caller still issues its searches in its
 * own order, each one looking the memo up first, so an answer nobody asks for
 * is never read. The memo is the only reader, so the prefetch only runs with
 * AV2_GPU_QUEUE_MEMO=1. */
enum {
  QPREF_PLANES,
  QPREF_STEPS,
  QPREF_GEOM0,
  QPREF_GEOM1,
  QPREF_SAME,
  QPREF_SITES,
  QPREF_DENSE,
  QPREF_QUEUE,
  QPREF_N
};
static const char *const k_qpref[QPREF_N] = { "planes", "steps", "geom0",
                                              "geom1",  "same",  "sites",
                                              "dense",  "queue" };
static unsigned long g_qpref_blocks, g_qpref_planes, g_qpref_used,
    g_qpref_declined[QPREF_N];
static void gpu_qpref_report(void) {
  const unsigned long priced = g_qpref_blocks;
  unsigned long declined = 0;
  for (int i = 0; i < QPREF_N; i++) declined += g_qpref_declined[i];
  if (!priced && !declined) return;
  fprintf(stderr,
          "avm_gpu: defer_sb: %lu blocks, %lu planes priced, %lu answers used, "
          "declines:",
          priced, g_qpref_planes, g_qpref_used);
  for (int i = 0; i < QPREF_N; i++)
    if (g_qpref_declined[i])
      fprintf(stderr, " %s %lu", k_qpref[i], g_qpref_declined[i]);
  fprintf(stderr, "\n");
}
int avm_gpu_queue_prefetch_refs(const void *ms_params_v, FULLPEL_MV start_mv,
                                const struct buf_2d *const pre[2]) {
  const FULLPEL_MOTION_SEARCH_PARAMS *ms =
      (const FULLPEL_MOTION_SEARCH_PARAMS *)ms_params_v;
  static int defer_sb_on = -1;
  if (defer_sb_on < 0) {
    defer_sb_on = getenv("AV2_GPU_QUEUE_DEFER_SB") != NULL;
    if (defer_sb_on) atexit(gpu_qpref_report);
  }
  if (!defer_sb_on || !gpu_queue_on() || !gpu_qmemo_on()) return 0;
  if (!ms || !pre || !pre[0] || !pre[1] || !pre[0]->buf || !pre[1]->buf ||
      pre[0]->stride != pre[1]->stride || !ms->search_sites || !ms->xd) {
    g_qpref_declined[QPREF_PLANES]++;
    return 0;
  }
  const search_site_config *cfg = ms->search_sites;
  const int steps = cfg->num_search_steps;
  if (steps <= 0 || steps > 32) {
    g_qpref_declined[QPREF_STEPS]++;
    return 0;
  }
  /* The queue prices one cost table for every search in a dispatch, so both
   * planes are priced with this block's own mv cost and window. Anything the
   * queue would decline (compound SAD, intra, ibc) is declined here: a
   * declined dispatch would hide behind the prefetch. */
  FULLPEL_MOTION_SEARCH_PARAMS p = *ms;
  p.ms_buffers.mask = NULL;
  p.ms_buffers.second_pred = NULL;
  gpu_queue_geom g[2];
  for (int k = 0; k < 2; k++) {
    p.ms_buffers.ref = pre[k];
    if (!gpu_queue_geometry(&p, &g[k])) {
      g_qpref_declined[k ? QPREF_GEOM1 : QPREF_GEOM0]++;
      return 0;
    }
  }
  /* One dispatch addresses both spans with the same positions, so the block's
   * place in both and the window must coincide. */
  if (g[1].row0 != g[0].row0 || g[1].col0 != g[0].col0 ||
      g[1].limit_rows != g[0].limit_rows ||
      g[1].limit_cols != g[0].limit_cols || g[1].span == g[0].span) {
    g_qpref_declined[QPREF_SAME]++;
    return 0;
  }
  const int ref_stride = pre[0]->stride;
  const int bw = g[0].bw, bh = g[0].bh;
  const int prec_shift =
      (p.mv_cost_params.pb_mv_precision >= MV_PRECISION_ONE_PEL)
          ? 0
          : (MV_PRECISION_ONE_PEL - p.mv_cost_params.pb_mv_precision);
  int sites[32 * 2 * AVM_GPU_Q_STEP_MAX];
  if (!gpu_queue_fill_sites(cfg, steps, 1 << prec_shift, sites)) {
    g_qpref_declined[QPREF_SITES]++;
    return 0;
  }
  const uint16_t *dense = gpu_queue_dense(p.ms_buffers.src, bw, bh);
  if (!dense) {
    g_qpref_declined[QPREF_DENSE]++;
    return 0;
  }
  clamp_fullmv(&start_mv, &p.mv_limits);
  const uint16_t *spans[2] = { g[0].span, g[1].span };
  int searches[6 * 2];
  for (int k = 0; k < 2; k++) {
    searches[k * 6 + 0] = g[k].row0 + start_mv.row;
    searches[k * 6 + 1] = g[k].col0 + start_mv.col;
    searches[k * 6 + 2] = g[k].limit_rows;
    searches[k * 6 + 3] = g[k].limit_cols;
    searches[k * 6 + 4] = g[k].low_rows;
    searches[k * 6 + 5] = g[k].low_cols;
  }
  avm_gpu_queue_result res[2];
  memset(res, 0, sizeof(res));
  if (avm_gpu_hook_search_queue(dense, 0, bw, bh, spans[0], ref_stride,
                                searches, 2, sites, steps,
                                cfg->searches_per_step, cfg->radius,
                                g[0].sad_skip, g[0].joint, &g[0].cost, res,
                                NULL, NULL, spans, NULL, NULL) != 0) {
    g_qpref_declined[QPREF_QUEUE]++;
    return 0;
  }
  for (int k = 0; k < 2; k++) {
    gpu_qmemo_entry key;
    gpu_qmemo_key(&key, &p, &g[k], spans[k], g[k].row0, g[k].col0, sites, steps,
                  ref_stride, start_mv, dense);
    key.res = res[k];
    key.from_prefetch = 1;
    gpu_qmemo_entry *slot = &g_qmemo[gpu_qmemo_hash(&key) & (GPU_QMEMO_N - 1)];
    pthread_mutex_lock(&g_qmemo_lock);
    *slot = key;
    pthread_mutex_unlock(&g_qmemo_lock);
  }
  g_qpref_blocks++;
  g_qpref_planes += 2;
  return 2;
}

/* AV2_GPU_QUEUE_TPL=1: a temporal-propagation block's full-pel searches are
 * independent. Every one of them prices the same source block against its own
 * reference plane from its own centre mv, with the block's mv window; the
 * neighbour statistics that seed the centres belong to earlier blocks, so all of
 * them are known before any of them runs. They go out in one dispatch and their
 * answers land in the exact memo, keyed exactly as the searches themselves will
 * look them up. Nothing else changes: the caller issues its searches in its own
 * order and compares them as before, so an answer nobody asks for is never read,
 * and a batch can only add hits. */
enum { QBLK_MAX = 64 };
static unsigned long g_qblk_blocks, g_qblk_searches, g_qblk_declined;
static void gpu_qblk_report(void) {
  if (!g_qblk_blocks && !g_qblk_declined) return;
  fprintf(stderr,
          "avm_gpu: queue tpl: %lu blocks, %lu searches (%.2f per dispatch), "
          "%lu declined\n",
          g_qblk_blocks, g_qblk_searches,
          g_qblk_blocks ? (double)g_qblk_searches / (double)g_qblk_blocks : 0.0,
          g_qblk_declined);
}
/* The dispatch prices one mv-cost table for the whole batch, so the searches
 * may differ only in their reference mv, plane and window. */
static int gpu_qblk_same_cost(const avm_gpu_mv_cost *a,
                              const avm_gpu_mv_cost *b) {
  return a->type == b->type && a->sadperbit == b->sadperbit && a->lsb == b->lsb &&
         !memcmp(a->colg, b->colg, sizeof(a->colg)) &&
         !memcmp(a->coli, b->coli, sizeof(a->coli)) &&
         !memcmp(a->sign, b->sign, sizeof(a->sign));
}
int avm_gpu_queue_prefetch_block(const void *const *ms_params_v,
                                 const struct buf_2d *const *ref,
                                 const FULLPEL_MV *start, const int *search_step,
                                 int n) {
  static int on = -1;
  if (on < 0) {
    const char *e = getenv("AV2_GPU_QUEUE_TPL");
    on = e && !strcmp(e, "1");
    if (on) atexit(gpu_qblk_report);
  }
  if (!on || !gpu_queue_on() || !gpu_qmemo_on()) return 0;
  if (!ms_params_v || !ref || !start || !search_step || n < 2 || n > QBLK_MAX) {
    if (on) g_qblk_declined++;
    return 0;
  }
  const FULLPEL_MOTION_SEARCH_PARAMS *const ms0 =
      (const FULLPEL_MOTION_SEARCH_PARAMS *)ms_params_v[0];
  if (!ms0 || !ms0->search_sites || !ms0->xd || !ms0->ms_buffers.src ||
      !ms0->ms_buffers.src->buf || !ref[0] || !ref[0]->buf) {
    g_qblk_declined++;
    return 0;
  }
  const search_site_config *const cfg = ms0->search_sites;
  /* Each search's own ladder: full_pixel_diamond() enters diamond_search_sad()
   * with a step_param, and that call prices num_search_steps - step_param
   * steps. Keying on the full table instead would never be read, so the depth
   * is per search and the site table is built for the deepest one. */
  int steps_of[QBLK_MAX];
  int steps = 0;
  for (int k = 0; k < n; k++) {
    steps_of[k] = cfg->num_search_steps - search_step[k];
    if (steps_of[k] <= 0 || steps_of[k] > 32) {
      g_qblk_declined++;
      return 0;
    }
    if (steps_of[k] > steps) steps = steps_of[k];
  }
  const int bw = block_size_wide[ms0->bsize];
  const int bh = block_size_high[ms0->bsize];
  if (bw <= 0 || bh <= 0) {
    g_qblk_declined++;
    return 0;
  }
  const int ref_stride = ref[0]->stride;
  const int prec_shift = (ms0->mv_cost_params.pb_mv_precision >=
                          MV_PRECISION_ONE_PEL)
                             ? 0
                             : (MV_PRECISION_ONE_PEL -
                                ms0->mv_cost_params.pb_mv_precision);
  int sites[32 * 2 * AVM_GPU_Q_STEP_MAX];
  if (!gpu_queue_fill_sites(cfg, steps, 1 << prec_shift, sites)) {
    g_qblk_declined++;
    return 0;
  }
  const uint16_t *const dense = gpu_queue_dense(ms0->ms_buffers.src, bw, bh);
  if (!dense) {
    g_qblk_declined++;
    return 0;
  }
  gpu_queue_geom g[QBLK_MAX];
  int searches[QBLK_MAX * 6];
  int ref8[QBLK_MAX * 2];
  const uint16_t *spans[QBLK_MAX];
  FULLPEL_MV s[QBLK_MAX];
  gpu_qmemo_entry key[QBLK_MAX];
  for (int k = 0; k < n; k++) {
    const FULLPEL_MOTION_SEARCH_PARAMS *const ms =
        (const FULLPEL_MOTION_SEARCH_PARAMS *)ms_params_v[k];
    if (!ms || ms->bsize != ms0->bsize || ms->xd != ms0->xd ||
        ms->search_sites != cfg ||
        ms->ms_buffers.src != ms0->ms_buffers.src ||
        !ref[k] || !ref[k]->buf || ref[k]->stride != ref_stride ||
        ms->mv_cost_params.pb_mv_precision !=
            ms0->mv_cost_params.pb_mv_precision ||
        ms->mv_cost_params.mv_costs != ms0->mv_cost_params.mv_costs) {
      g_qblk_declined++;
      return 0;
    }
    FULLPEL_MOTION_SEARCH_PARAMS p = *ms;
    p.ms_buffers.ref = ref[k];
    p.ms_buffers.mask = NULL;
    p.ms_buffers.second_pred = NULL;
    if (!gpu_queue_geometry(&p, &g[k])) {
      g_qblk_declined++;
      return 0;
    }
    if (g[k].bw != bw || g[k].bh != bh || g[k].joint != g[0].joint ||
        g[k].sad_skip != g[0].sad_skip ||
        !gpu_qblk_same_cost(&g[k].cost, &g[0].cost)) {
      g_qblk_declined++;
      return 0;
    }
    s[k] = start[k];
    clamp_fullmv(&s[k], &ms->mv_limits);
    spans[k] = g[k].span;
    searches[k * 6 + 0] = g[k].row0 + s[k].row;
    searches[k * 6 + 1] = g[k].col0 + s[k].col;
    searches[k * 6 + 2] = g[k].limit_rows;
    searches[k * 6 + 3] = g[k].limit_cols;
    searches[k * 6 + 4] = g[k].low_rows;
    searches[k * 6 + 5] = g[k].low_cols;
    ref8[k * 2 + 0] = g[k].cost.ref_row8;
    ref8[k * 2 + 1] = g[k].cost.ref_col8;
    gpu_qmemo_key(&key[k], ms, &g[k], spans[k], g[k].row0, g[k].col0, sites,
                  steps_of[k], ref_stride, s[k], dense);
  }
  avm_gpu_queue_result res[QBLK_MAX];
  memset(res, 0, sizeof(res));
  if (avm_gpu_hook_search_queue(dense, 0, bw, bh, spans[0], ref_stride, searches,
                                n, sites, steps, cfg->searches_per_step,
                                cfg->radius, g[0].sad_skip, g[0].joint,
                                &g[0].cost, res, NULL, NULL, spans, ref8,
                                steps_of) != 0) {
    g_qblk_declined++;
    return 0;
  }
  for (int k = 0; k < n; k++) {
    key[k].res = res[k];
    key[k].from_prefetch = 1;
    gpu_qmemo_entry *slot = &g_qmemo[gpu_qmemo_hash(&key[k]) & (GPU_QMEMO_N - 1)];
    pthread_mutex_lock(&g_qmemo_lock);
    *slot = key[k];
    pthread_mutex_unlock(&g_qmemo_lock);
  }
  g_qblk_blocks++;
  g_qblk_searches += (unsigned long)n;
  return n;
}

/* The CPU mirror of avm_gpu_cuda_diamond_multi(): diamond_search_sad()'s loop
 * with the RD term, in mv space. Every rule here is duplicated in the kernel;
 * keep them in step. */
static unsigned int gpu_sad_ladder(const uint16_t *src_dense, const uint16_t *ref,
                                   int ref_stride, int bw, int bh,
                                   const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                                   const int *sites, int steps, int start_r,
                                   int start_c, int mv_r0, int mv_c0,
                                   int limit_rows, int limit_cols, int *out_r,
                                   int *out_c, int *out_sr,
                                   int *out_sc, int *out_num00,
                                   int *out_improved) {
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  (void)bh;
  const avm_sad_fn_t sdf = ms_params->sdf;
  unsigned int best = sdf(src_dense, bw, ref + (size_t)start_r * ref_stride +
                                                start_c, ref_stride);
  int row = start_r, col = start_c;
  int best_r = row, best_c = col, second_r = row, second_c = col;
  FULLPEL_MV mv = { (MV_COMP_DATA_TYPE)(row - mv_r0),
                    (MV_COMP_DATA_TYPE)(col - mv_c0) };
  int best_total = (int)best + mvsad_err_cost(mv, &ms_params->mv_cost_params);
  int off_center = 0, num00 = 0;
  const int *const nstep = ms_params->search_sites->searches_per_step;
  const int *const radius = ms_params->search_sites->radius;
  int next_step_size = steps > 2 ? radius[steps - 2] : 1;
  for (int step = steps - 1; step >= 0; --step) {
    int best_site = 0;
    if (step > 0) next_step_size = radius[step - 1];
    for (int idx = 0; idx < nstep[step]; idx++) {
      const int r = row + sites[step * 2 * AVM_GPU_Q_STEP_MAX + idx * 2];
      const int c = col + sites[step * 2 * AVM_GPU_Q_STEP_MAX + idx * 2 + 1];
      /* the encoder's mv window, in plane coordinates */
      if (r - mv_r0 < ms_params->mv_limits.row_min ||
          r - mv_r0 > ms_params->mv_limits.row_max ||
          c - mv_c0 < ms_params->mv_limits.col_min ||
          c - mv_c0 > ms_params->mv_limits.col_max)
        continue;
      if (r >= limit_rows || c >= limit_cols) continue;
      const unsigned int sad =
          sdf(src_dense, bw, ref + (size_t)r * ref_stride + c, ref_stride);
      if (sad >= (unsigned int)best_total) continue;
      const FULLPEL_MV this_mv = { (MV_COMP_DATA_TYPE)(r - mv_r0),
                                   (MV_COMP_DATA_TYPE)(c - mv_c0) };
      const unsigned int total =
          sad + (unsigned int)mvsad_err_cost(this_mv, &ms_params->mv_cost_params);
      if ((int)total < best_total) {
        best_total = (int)total;
        best_site = idx + 1;
      }
    }
    if (best_site != 0) {
      second_r = row;
      second_c = col;
      row += sites[step * 2 * AVM_GPU_Q_STEP_MAX + (best_site - 1) * 2];
      col += sites[step * 2 * AVM_GPU_Q_STEP_MAX + (best_site - 1) * 2 + 1];
      best_r = row;
      best_c = col;
      off_center = 1;
    }
    if (off_center == 0) num00++;
    if (best_site == 0) {
      while (step > 2 && next_step_size == radius[step]) {
        num00++;
        step--;
        next_step_size = radius[step - 1];
      }
    }
  }
  (void)src;
  *out_r = best_r;
  *out_c = best_c;
  *out_sr = second_r;
  *out_sc = second_c;
  *out_num00 = num00;
  *out_improved = off_center;
  return (unsigned int)best_total;
}

int avm_gpu_queue_enabled(void) { return 0; }

#define GPU_SAD_CACHE_SIZE 256

static int gpu_sad_lookup(const intptr_t *keys, const unsigned int *sads,
                          intptr_t key, unsigned int *sad) {
  if (!key) return 0;
  const int h = (int)(((uintptr_t)key >> 1) % GPU_SAD_CACHE_SIZE);
  for (int probe = 0; probe < GPU_SAD_CACHE_SIZE; probe++) {
    const int i = (h + probe) % GPU_SAD_CACHE_SIZE;
    if (keys[i] == key) {
      *sad = sads[i];
      return 1;
    }
    if (!keys[i]) return 0;
  }
  return 0;
}

/* Membership set for the positions a step queues: the lookahead expansion used
 * to scan every entry already queued, which is O(n^2) over up to
 * AVM_GPU_HOOK_MAX_BATCH entries and measured ~50 us of the ~89 us a forced
 * dispatch cost. Insert returns 1 when the key was new. */
#define GPU_PRICE_SEEN 512

static int gpu_price_seen_put(intptr_t *tbl, intptr_t key) {
  const size_t h = ((size_t)((uintptr_t)key >> 2)) & (GPU_PRICE_SEEN - 1);
  for (size_t i = 0; i < GPU_PRICE_SEEN; i++) {
    const size_t idx = (h + i) & (GPU_PRICE_SEEN - 1);
    if (tbl[idx] == key) return 0;
    if (tbl[idx] == 0) {
      tbl[idx] = key;
      return 1;
    }
  }
  return 1;
}

static void gpu_sad_insert(intptr_t *keys, unsigned int *sads, intptr_t key,
                           unsigned int sad) {
  if (!key) return;
  const int h = (int)(((uintptr_t)key >> 1) % GPU_SAD_CACHE_SIZE);
  for (int probe = 0; probe < GPU_SAD_CACHE_SIZE; probe++) {
    const int i = (h + probe) % GPU_SAD_CACHE_SIZE;
    if (keys[i] == key) {
      sads[i] = sad;
      return;
    }
    if (!keys[i]) {
      keys[i] = key;
      sads[i] = sad;
      return;
    }
  }
}
#else
/* No GPU hook is built: the prefetch has no queue to price with. */
int avm_gpu_queue_prefetch_refs(const void *ms_params_v, FULLPEL_MV start_mv,
                                const struct buf_2d *const pre[2]) {
  (void)ms_params_v;
  (void)start_mv;
  (void)pre;
  return 0;
}
int avm_gpu_queue_prefetch_block(const void *const *ms_params_v,
                                 const struct buf_2d *const *ref,
                                 const FULLPEL_MV *start, const int *search_step,
                                 int n) {
  (void)ms_params_v;
  (void)ref;
  (void)start;
  (void)search_step;
  (void)n;
  return 0;
}
#endif  // AVM_GPU_HOOKS

static unsigned long g_qchk_calls, g_qchk_bad;
static void gpu_queue_check_report(void) {
  fprintf(stderr, "avm_gpu: queue check: %lu searches, %lu mismatches\n",
          g_qchk_calls, g_qchk_bad);
}

/* ===========================================================================
 * AV2_GPU_FIELD_SEARCH=1: dual-basin full-pel search over a pixel-only field.
 *
 * The field is the phase-1 candidate field: a deterministic, start-independent
 * function of (source block, reference plane, BLOCK_SIZE, mv window). It is
 * plain C with no GPU/hook dependency, so phase 2's kernel can reproduce every
 * entry bit for bit.
 *
 * Field definition (unchanged from phase 1c; K only selects how many visited
 * positions survive, never which pixels are read):
 *
 *   level 1: the 17x17 grid of positions at a 4-pel step over [-32, 32] in
 *            both components, i.e. dy,dx in {-32,-28,...,32}. These are the
 *            289 sites motion_field.cu visits with mf_level(..., 4, 17).
 *   level 2: the 3x3 neighbours of the level-1 winner at a 2-pel step.
 *   level 3: the 3x3 neighbours of the level-2 winner at a 1-pel step.
 *
 * 289 + 9 + 9 = 307 sites, exactly the "3-level 4/2/1" shape of
 * avm_gpu/cuda/kernels/motion_field.cu. The entry stores the K best positions
 * by SAD over all 307 visited sites (duplicates ignored), ascending by SAD
 * with equal SADs in visit order; K defaults to AVM_FIELD_DEFAULT_K (8, which
 * the phase-1c sweep found identical to 16/32 in the final stream and faster).
 * Arithmetic copied from that kernel:
 *
 *   - Candidates are visited row-major (index i = dy_index * n + dx_index) and
 *     accepted on strict '<' against the running (whole-search) minimum, so
 *     the winner is the first minimum in that order. The incumbent carries
 *     over between levels.
 *   - A candidate is skipped, in that same order, when its reference block
 *     would read outside the reference plane:
 *         row + dy < 0 || col + dx < 0 ||
 *         row + dy + h > frame_h || col + dx + w > frame_w
 *     Here w = block_size_wide[bsize] and h = block_size_high[bsize] (the
 *     field declines blocks that do not fit inside the frame, so w,h are never
 *     clipped - see below). This is motion_field.cu's mf_level() check.
 *   - The encoder's mv_limits are applied as an additional skip: dy in
 *     [row_min,row_max], dx in [col_min,col_max]. motion_field.cu has no mv
 *     window of its own (the frame check is its only bound); phase 2 must be
 *     handed these limits so that its candidate set is identical.
 *
 * SAD choice. A candidate is priced with ms_params->sdf(src, src_stride, ref,
 * ref_stride) when the parameters provide it (they always do for the encoder's
 * full-pel searches; it is sdf or the downsampled sdsf, the same function
 * diamond_search_sad() uses). If it is absent, a plain four-accumulator C SAD
 * over the full block is used instead. The field is only served for blocks
 * that lie entirely inside the reference frame, so sdf reads exactly the block
 * and nothing from the encoder's source/reference padding.
 *
 * The field winner for a request is the position minimising
 * SAD + mvsad_err_cost(mv, &ms_params->mv_cost_params) over the clamped start
 * mv plus the K stored candidates, scanning start first then SAD order with
 * strict '<'. That winner is only a second basin for the search:
 *
 *   Tail A: the existing diamond ladder from the clamped predictor start -
 *           exactly today's search, unchanged code and bookkeeping.
 *   Tail B: the same ladder from the field winner, run only when the winner
 *           differs from the start mv.
 *
 * diamond_search_sad_impl() runs A and B and keeps the lower total
 * (SAD + mv cost); ties keep A, so the baseline result always survives. It
 * copies that tail's best_mv, second_best_mv and num00.
 *
 * Cache: one field per (current frame_number, reference plane, BLOCK_SIZE).
 * The source plane origin and both strides are part of the identity as well,
 * because a field is only meaningful for one source/reference pixel pair. Both
 * origins are recovered from the block's own buf pointer and (mi_row, mi_col),
 * not from buf0: the TPL and temporal-filter callers assign src.buf directly
 * and leave buf0 stale. Entries are filled lazily per block position on first
 * request and reused for the rest of the frame. A mutex makes the cache safe
 * if the encoder ever searches from more than one thread. Per block the entry
 * costs about 40 bytes plus 12 bytes per stored candidate (K=8: ~136 B).
 *
 * Declines (each counted and reported at exit; a decline means Tail A only):
 * no AV2_COMMON to name the frame or its references (ms_params->cm); reference
 * plane not one of cm->ref_frame_map[]'s unscaled inter references (scaled
 * references, TPL, first pass, intrabc); source plane not the current source
 * frame (TPL/temporal filter/first pass); block geometry inconsistent with
 * (mi_row, mi_col); block not wholly inside the reference frame (phase 2 must
 * decline the same block-edge positions); an incoming mv window that differs
 * from the one the entry was priced with; or an allocation failure.
 * ======================================================================== */

#include <time.h>

#define AVM_FIELD_L1_STEP 4
#define AVM_FIELD_L1_N 17 /* 4-pel grid over [-32, 32]: 17x17 = 289 sites */
#define AVM_FIELD_L2_STEP 2
#define AVM_FIELD_L2_N 3
#define AVM_FIELD_L3_STEP 1
#define AVM_FIELD_L3_N 3

#define AVM_FIELD_MAX_FIELDS 512
#define AVM_FIELD_MAX_CAND 32
#define AVM_FIELD_DEFAULT_K 8
#define AVM_FIELD_DEFAULT_MARGIN 20

/* One stored position: pixel-only (the field never sees an mv cost). */
typedef struct {
  int mv_row, mv_col;
  uint32_t sad;
} avm_field_cand;

/* The K candidates of one block, ascending by SAD with ties in visit order, so
 * the stored order is the deterministic scan order at lookup. */
typedef struct {
  avm_field_cand c[AVM_FIELD_MAX_CAND];
  int n, k;
} avm_field_topk;

typedef struct {
  int row, col; /* luma position of the block, relative to the frame */
  int first, n; /* slice of the field's candidate array */
  FullMvLimits lim; /* the window the entry was priced with */
  int used;
  int gpu; /* filled by the GPU kernel: lim is the redundant frame window */
} avm_field_entry;

typedef struct avm_field {
  struct avm_field *next;
  unsigned int frame_number;
  BLOCK_SIZE bsize;
  const uint16_t *src_plane, *ref_plane;
  int src_stride, ref_stride;
  int frame_w, frame_h, bw, bh;
  int cap, n;
  avm_field_entry *tab;
  int cap_cand, n_cand;
  avm_field_cand *cand;
  int gpu_filled; /* 0 = not tried, 1 = GPU-filled, -1 = CPU lazily */
} avm_field;

static pthread_mutex_t g_field_lock = PTHREAD_MUTEX_INITIALIZER;
static avm_field *g_fields;
static int g_field_nfields;

enum {
  AVM_FIELD_SERVED = 0,
  AVM_FIELD_DECLINE_NO_CM,
  AVM_FIELD_DECLINE_NOT_INTER_REF,
  AVM_FIELD_DECLINE_GEOMETRY,
  AVM_FIELD_DECLINE_SRC_NOT_CURRENT,
  AVM_FIELD_DECLINE_EDGE,
  AVM_FIELD_DECLINE_WINDOW,
  AVM_FIELD_DECLINE_NO_SITE,
  AVM_FIELD_DECLINE_ALLOC,
  AVM_FIELD_REASONS
};
static const char *const avm_field_reason_name[AVM_FIELD_REASONS] = {
  "served",
  "no cm (frame/reference identity unknown)",
  "not an unscaled inter reference (scaled/TPL/first pass/intrabc)",
  "block geometry inconsistent with (mi_row, mi_col)",
  "source is not the current frame (TPL/temporal filter/first pass)",
  "block not wholly inside the reference frame",
  "mv window differs from the cached entry's",
  "no legal candidate",
  "allocation failure"
};
static unsigned long g_field_reason[AVM_FIELD_REASONS];
static int g_field_report_registered;

/* Dual-basin accounting: Tail A is the baseline diamond, Tail B the diamond
 * from the field winner. g_field_saved is summed over searches where B won. */
static unsigned long g_field_b_same, g_field_b_run, g_field_b_chosen;
static unsigned long g_field_batch_n;
static unsigned long long g_field_saved;
/* Phase 3a row-batch predictor: how often the row-above mv was used and the
 * row width it makes independent, in units of searches. */
static unsigned long g_rowb_used, g_rowb_fallback, g_rowb_batch_sum;
static unsigned long g_rowb_big;
/* CPU time in the two halves of a flag-on search, for the CPU-vs-GPU bar. */
static double g_field_us_field, g_field_us_tail;
/* Field fills (phase 1g): GPU dispatches vs lazy CPU fills, their time, and the
 * optional entry-for-entry GPU-vs-C check. */
static unsigned long g_field_fill_gpu, g_field_fill_cpu, g_field_fill_disp;
static double g_field_us_gpu_fill, g_field_us_cpu_fill;
static double g_field_us_gpu_call, g_field_us_check;
static unsigned long g_field_check_entries, g_field_check_bad;

static double avm_field_now_us(void) {
  struct timespec ts;
  timespec_get(&ts, TIME_UTC);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

/* How many candidates each block stores. A field entry is pixel-only; K only
 * controls how many of the visited positions survive. AV2_GPU_FIELD_K lets a
 * sweep run one binary at several K; the shipped default is
 * AVM_FIELD_DEFAULT_K and phase 2 should use that value. */
static int avm_field_k(void) {
  static int k = -1;
  if (k < 0) {
    const char *e = getenv("AV2_GPU_FIELD_K");
    k = (e && *e) ? atoi(e) : AVM_FIELD_DEFAULT_K;
    if (k < 1) k = 1;
    if (k > AVM_FIELD_MAX_CAND) k = AVM_FIELD_MAX_CAND;
  }
  return k;
}

/* Tail B gate (phase 1e). B must beat A by a margin before the search leaves
 * the baseline basin:
 *   AV2_GPU_FIELD_MARGIN=p:  cost_B * 100 < cost_A * (100 - p)  (percent)
 *   AV2_GPU_FIELD_MARGIN_SAD=k: cost_B + k * sadperbit < cost_A  (lambda-scaled)
 * margin 0 is phase-1d behaviour; the default is the sweep's winner. When
 * AV2_GPU_FIELD_MARGIN_SAD is set it replaces the percent rule. */
static int avm_field_margin(void) {
  static int m = -1;
  if (m < 0) {
    const char *e = getenv("AV2_GPU_FIELD_MARGIN");
    m = (e && *e) ? atoi(e) : AVM_FIELD_DEFAULT_MARGIN;
    if (m < 0) m = 0;
    if (m > 100) m = 100;
  }
  return m;
}

static int avm_field_margin_sad(void) {
  static int m = -1;
  if (m < 0) {
    const char *e = getenv("AV2_GPU_FIELD_MARGIN_SAD");
    m = (e && *e) ? atoi(e) : 0;
    if (m < 0) m = 0;
  }
  return m;
}

static void avm_field_report(void) {
  unsigned long total = 0, declined = 0;
  for (int i = 0; i < AVM_FIELD_REASONS; i++) {
    total += g_field_reason[i];
    if (i != AVM_FIELD_SERVED) declined += g_field_reason[i];
  }
  fprintf(stderr,
          "avm_gpu: field search: K=%d, %lu searches, %lu served (%.1f%%), %lu "
          "declined (%.1f%%)\n",
          avm_field_k(), total, g_field_reason[AVM_FIELD_SERVED],
          total ? 100.0 * (double)g_field_reason[AVM_FIELD_SERVED] / (double)total
                : 0.0,
          declined, total ? 100.0 * (double)declined / (double)total : 0.0);
  for (int i = 1; i < AVM_FIELD_REASONS; i++) {
    if (g_field_reason[i])
      fprintf(stderr, "avm_gpu: field search:   declined %lu: %s\n",
              g_field_reason[i], avm_field_reason_name[i]);
  }
  fprintf(stderr,
          "avm_gpu: field dual: margin %d%% (sad-margin %d), %lu same start, "
          "%lu Tail B run, %lu Tail B chosen, RD saved %llu (%.3f per served "
          "search, %.2f per choice)\n",
          avm_field_margin(), avm_field_margin_sad(), g_field_b_same,
          g_field_b_run, g_field_b_chosen, g_field_saved,
          g_field_reason[AVM_FIELD_SERVED]
              ? (double)g_field_saved / (double)g_field_reason[AVM_FIELD_SERVED]
              : 0.0,
          g_field_b_chosen ? (double)g_field_saved / (double)g_field_b_chosen
                           : 0.0);
  fprintf(stderr, "avm_gpu: field batch: %lu dual searches ran batched\n",
          g_field_batch_n);
  if (g_rowb_used || g_rowb_fallback)
    fprintf(stderr,
            "avm_gpu: field rowb: %lu used, %lu fallback (%.1f%%), mean row "
            "batch %.2f, %lu used with batch >= 8\n",
            g_rowb_used, g_rowb_fallback,
            g_rowb_used + g_rowb_fallback
                ? 100.0 * (double)g_rowb_fallback /
                      (double)(g_rowb_used + g_rowb_fallback)
                : 0.0,
            g_rowb_used ? (double)g_rowb_batch_sum / (double)g_rowb_used : 0.0,
            g_rowb_big);
  if (g_field_fill_gpu || g_field_fill_cpu || g_field_check_entries)
    fprintf(stderr,
            "avm_gpu: field fill: gpu %lu fields / %lu dispatches (call %.1f "
            "ms, total %.1f ms), cpu %lu fields (%.1f ms), check %.1f ms / "
            "%lu entries %lu mismatches\n",
            g_field_fill_gpu, g_field_fill_disp, g_field_us_gpu_call / 1e3,
            g_field_us_gpu_fill / 1e3, g_field_fill_cpu,
            g_field_us_cpu_fill / 1e3, g_field_us_check / 1e3,
            g_field_check_entries, g_field_check_bad);
  fprintf(stderr,
          "avm_gpu: field cpu: field lookup+fill %.1f ms, both tails %.1f ms\n",
          g_field_us_field / 1e3, g_field_us_tail / 1e3);
}

static int avm_field_on(void) {
  static int on = -1;
  if (on < 0) {
    const char *e = getenv("AV2_GPU_FIELD_SEARCH");
    on = (e && !strcmp(e, "1"));
    if (on && !g_field_report_registered) {
      g_field_report_registered = 1;
      atexit(avm_field_report);
    }
  }
  return on;
}

/* AV2_GPU_FIELD_GPU=1: fill the field with one dispatch per (frame, reference,
 * bsize) instead of the lazy CPU compute. Requires AV2_GPU_FIELD_SEARCH=1.
 * AV2_GPU_FIELD_GPU_CHECK=1 also computes the C reference and compares every
 * entry. */
static int avm_field_gpu_on(void) {
  static int on = -1;
  if (on < 0) {
    const char *g = getenv("AV2_GPU_FIELD_GPU");
    const char *c = getenv("AV2_GPU_FIELD_GPU_CHECK");
    on = (g && !strcmp(g, "1")) || (c && !strcmp(c, "1"));
  }
  return on;
}

static int avm_field_gpu_check(void) {
  static int on = -1;
  if (on < 0) {
    const char *e = getenv("AV2_GPU_FIELD_GPU_CHECK");
    on = (e && !strcmp(e, "1"));
  }
  return on;
}

/* True when lim cannot remove any candidate the frame-bound test would accept
 * for this full block, so a field entry priced without lim is still exact. */
static int avm_field_lim_redundant(const FullMvLimits *lim, int row, int col,
                                   int bw, int bh, int frame_w, int frame_h) {
  return lim->row_min <= -row && lim->row_max >= frame_h - row - bh &&
         lim->col_min <= -col && lim->col_max >= frame_w - col - bw;
}

/* The SAD this path prices candidates with: the encoder's full-pel SAD when
 * one is configured, else a plain C SAD over the whole block. */
static unsigned int avm_field_sad(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                                  const uint16_t *src, int src_stride,
                                  const uint16_t *ref, int ref_stride) {
  if (ms_params->sdf) return ms_params->sdf(src, src_stride, ref, ref_stride);
  const int w = block_size_wide[ms_params->bsize];
  const int h = block_size_high[ms_params->bsize];
  unsigned int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int y = 0; y < h; y++) {
    const uint16_t *p = src + (size_t)y * src_stride;
    const uint16_t *q = ref + (size_t)y * ref_stride;
    int x = 0;
    for (; x + 4 <= w; x += 4) {
      const int d0 = (int)p[x + 0] - (int)q[x + 0];
      const int d1 = (int)p[x + 1] - (int)q[x + 1];
      const int d2 = (int)p[x + 2] - (int)q[x + 2];
      const int d3 = (int)p[x + 3] - (int)q[x + 3];
      s0 += (unsigned int)(d0 < 0 ? -d0 : d0);
      s1 += (unsigned int)(d1 < 0 ? -d1 : d1);
      s2 += (unsigned int)(d2 < 0 ? -d2 : d2);
      s3 += (unsigned int)(d3 < 0 ? -d3 : d3);
    }
    for (; x < w; x++) {
      const int d = (int)p[x] - (int)q[x];
      s0 += (unsigned int)(d < 0 ? -d : d);
    }
  }
  return s0 + s1 + s2 + s3;
}

/* Keep the K smallest SADs seen, first visit winning ties. The list stays
 * ascending by SAD with equal SADs in visit order, so lookup can scan it
 * directly. A duplicate position is ignored: it was already visited. */
static void avm_field_topk_add(avm_field_topk *t, int mv_row, int mv_col,
                               unsigned int sad) {
  for (int i = 0; i < t->n; i++) {
    if (t->c[i].mv_row == mv_row && t->c[i].mv_col == mv_col) return;
  }
  int pos;
  if (t->n < t->k) {
    pos = t->n;
    t->n++;
  } else {
    if (!(sad < t->c[t->n - 1].sad)) return;
    pos = t->n - 1;
  }
  int j = 0;
  while (j < pos && !(t->c[j].sad > sad)) j++;
  for (int m = pos; m > j; m--) t->c[m] = t->c[m - 1];
  t->c[j].mv_row = mv_row;
  t->c[j].mv_col = mv_col;
  t->c[j].sad = sad;
}

/* One level, mirroring mf_level(): an n x n grid of step-`step` candidates
 * centred on the current best (bd_row, bd_col), row-major, strict '<', skipped
 * when outside the mv window or when the reference block leaves the frame.
 * Every legal site is also offered to the top-K list, so the candidates are
 * chosen over the union of everything the hierarchy visits. */
static void avm_field_level(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                            const uint16_t *src, int src_stride,
                            const uint16_t *ref_plane, int ref_stride, int row,
                            int col, int w, int h, int frame_h, int frame_w,
                            const FullMvLimits *lim, int step, int n,
                            unsigned int *best, int *bd_row, int *bd_col,
                            avm_field_topk *topk) {
  const int base_r = *bd_row, base_c = *bd_col;
  const int n2 = n * n;
  for (int i = 0; i < n2; i++) {
    const int j = i / n;
    const int k = i - j * n;
    const int dy = base_r + (j - n / 2) * step;
    const int dx = base_c + (k - n / 2) * step;
    if (dy < lim->row_min || dy > lim->row_max || dx < lim->col_min ||
        dx > lim->col_max)
      continue;
    const int rr = row + dy, cc = col + dx;
    if (rr < 0 || cc < 0 || rr + h > frame_h || cc + w > frame_w) continue;
    const unsigned int s =
        avm_field_sad(ms_params, src, src_stride,
                      ref_plane + (size_t)rr * ref_stride + cc, ref_stride);
    avm_field_topk_add(topk, dy, dx, s);
    if (s < *best) {
      *best = s;
      *bd_row = dy;
      *bd_col = dx;
    }
  }
}

static unsigned int avm_field_hash(int row, int col) {
  return (unsigned int)row * 73856093u ^ (unsigned int)col * 19349663u;
}

/* Open-addressing table: the entry for (row, col), or the first free slot. */
static avm_field_entry *avm_field_slot(avm_field *f, int row, int col) {
  if (f->cap == 0) return NULL;
  const unsigned int mask = (unsigned int)f->cap - 1u;
  const unsigned int h = avm_field_hash(row, col) & mask;
  for (unsigned int i = 0; i < (unsigned int)f->cap; i++) {
    avm_field_entry *const e = &f->tab[(h + i) & mask];
    if (!e->used) return e;
    if (e->row == row && e->col == col) return e;
  }
  return NULL;
}

static int avm_field_reserve_cand(avm_field *f, int need) {
  if (f->n_cand + need <= f->cap_cand) return 1;
  int cap = f->cap_cand ? f->cap_cand : 256;
  while (cap < f->n_cand + need) cap *= 2;
  avm_field_cand *const p =
      (avm_field_cand *)realloc(f->cand, (size_t)cap * sizeof(*p));
  if (!p) return 0;
  f->cand = p;
  f->cap_cand = cap;
  return 1;
}

static int avm_field_grow(avm_field *f) {
  const int new_cap = f->cap ? f->cap * 2 : 256;
  avm_field_entry *const nt =
      (avm_field_entry *)calloc((size_t)new_cap, sizeof(*nt));
  if (!nt) return 0;
  avm_field_entry *const old = f->tab;
  const int old_cap = f->cap;
  f->tab = nt;
  f->cap = new_cap;
  for (int i = 0; i < old_cap; i++) {
    if (!old[i].used) continue;
    avm_field_entry *const e = avm_field_slot(f, old[i].row, old[i].col);
    if (e) *e = old[i];
  }
  free(old);
  return 1;
}

/* Price one block: the 4/2/1 hierarchy above. The result is the K best SADs
 * over all visited sites, not just the hierarchy winner. Returns 0 when no
 * candidate is legal (the field declines that search rather than inventing an
 * answer). Pixel-only: no mv cost is involved here. */
static int avm_field_compute(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                             const avm_field *f, int row, int col,
                             const FullMvLimits *lim, avm_field_topk *topk) {
  const uint16_t *const src =
      f->src_plane + (size_t)row * f->src_stride + col;
  unsigned int best = UINT_MAX;
  int dy = 0, dx = 0;
  topk->n = 0;
  topk->k = avm_field_k();
  avm_field_level(ms_params, src, f->src_stride, f->ref_plane, f->ref_stride,
                  row, col, f->bw, f->bh, f->frame_h, f->frame_w, lim,
                  AVM_FIELD_L1_STEP, AVM_FIELD_L1_N, &best, &dy, &dx, topk);
  avm_field_level(ms_params, src, f->src_stride, f->ref_plane, f->ref_stride,
                  row, col, f->bw, f->bh, f->frame_h, f->frame_w, lim,
                  AVM_FIELD_L2_STEP, AVM_FIELD_L2_N, &best, &dy, &dx, topk);
  avm_field_level(ms_params, src, f->src_stride, f->ref_plane, f->ref_stride,
                  row, col, f->bw, f->bh, f->frame_h, f->frame_w, lim,
                  AVM_FIELD_L3_STEP, AVM_FIELD_L3_N, &best, &dy, &dx, topk);
  return best != UINT_MAX && topk->n > 0;
}

#if defined(AVM_GPU_HOOKS)
/* Compare every GPU entry against the C reference (same frame-bound window the
 * kernel uses). Counts entries and mismatches; prints the first mismatch. */
static void avm_field_check_gpu(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                                const avm_field *f,
                                const avm_gpu_field_block *blocks,
                                const avm_gpu_field_result *res, int nblocks) {
  for (int b = 0; b < nblocks; b++) {
    const int row = blocks[b].row, col = blocks[b].col;
    FullMvLimits flim;
    flim.row_min = -row;
    flim.row_max = f->frame_h - row - f->bh;
    flim.col_min = -col;
    flim.col_max = f->frame_w - col - f->bw;
    avm_field_topk topk;
    if (!avm_field_compute(ms_params, f, row, col, &flim, &topk)) continue;
    g_field_check_entries++;
    int bad = topk.n != res[b].n;
    int bi = 0;
    if (!bad) {
      for (int i = 0; i < topk.n; i++) {
        if (topk.c[i].mv_row != res[b].mv_row[i] ||
            topk.c[i].mv_col != res[b].mv_col[i] ||
            topk.c[i].sad != res[b].sad[i]) {
          bad = 1;
          bi = i;
          break;
        }
      }
    }
    if (bad) {
      if (g_field_check_bad == 0) {
        const int i = bi;
        const uint16_t *const sb =
            f->src_plane + (size_t)row * f->src_stride + col;
        unsigned int dg = 0, dc = 0;
        if (i < res[b].n) {
          const uint16_t *const rb = f->ref_plane +
                                     (size_t)(row + res[b].mv_row[i]) *
                                         f->ref_stride +
                                     col + res[b].mv_col[i];
          dg = ms_params->sdf(sb, f->src_stride, rb, f->ref_stride);
        }
        if (i < topk.n) {
          const uint16_t *const rb = f->ref_plane +
                                     (size_t)(row + topk.c[i].mv_row) *
                                         f->ref_stride +
                                     col + topk.c[i].mv_col;
          dc = ms_params->sdf(sb, f->src_stride, rb, f->ref_stride);
        }
        fprintf(stderr,
                "avm_gpu: field CHECK MISMATCH block %d,%d ref %p bsize %d at "
                "%d: gpu n=%d %d,%d sad=%u (direct %u) | cpu n=%d %d,%d "
                "sad=%u (direct %u)\n",
                row, col, (void *)f->ref_plane, (int)f->bsize, i, res[b].n,
                i < res[b].n ? res[b].mv_row[i] : 0,
                i < res[b].n ? res[b].mv_col[i] : 0,
                i < res[b].n ? res[b].sad[i] : 0u, dg, topk.n,
                i < topk.n ? topk.c[i].mv_row : 0,
                i < topk.n ? topk.c[i].mv_col : 0,
                i < topk.n ? (unsigned)topk.c[i].sad : 0u, dc);
      }
      g_field_check_bad++;
    }
  }
}

/* One dispatch for the whole (frame, reference, bsize) grid. The kernel uses
 * the frame-bound window; the caller only takes this path when the request's
 * mv_limits are redundant for that bound. */
static int avm_field_fill_gpu(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                              avm_field *f, const FullMvLimits *lim) {
  const int nbx = f->frame_w / f->bw;
  const int nby = f->frame_h / f->bh;
  if (nbx <= 0 || nby <= 0) return 0;
  const int nblocks = nbx * nby;
  avm_gpu_field_block *blocks =
      (avm_gpu_field_block *)malloc((size_t)nblocks * sizeof(*blocks));
  avm_gpu_field_result *res =
      (avm_gpu_field_result *)malloc((size_t)nblocks * sizeof(*res));
  if (!blocks || !res) {
    free(blocks);
    free(res);
    return 0;
  }
  int nb = 0;
  for (int y = 0; y < nby; y++)
    for (int x = 0; x < nbx; x++) {
      blocks[nb].row = y * f->bh;
      blocks[nb].col = x * f->bw;
      nb++;
    }
  const int sad_skip =
      ms_params->vfp && ms_params->sdf == ms_params->vfp->sdsf;
  char err[AVM_GPU_FIELD_ERR_LEN];
  const int k = avm_field_k();
  const double tg0 = avm_field_now_us();
  const int gpu_rc =
      avm_gpu_field_fill(f->src_plane, f->src_stride, f->ref_plane,
                         f->ref_stride, f->frame_w, f->frame_h, blocks,
                         nblocks, f->bw, f->bh, sad_skip, k, res, err);
  g_field_us_gpu_call += avm_field_now_us() - tg0;
  if (gpu_rc != 0) {
    free(blocks);
    free(res);
    return 0;
  }

  while (f->cap < nblocks * 2)
    if (!avm_field_grow(f)) {
      free(blocks);
      free(res);
      return 0;
    }
  if (!avm_field_reserve_cand(f, nblocks * k)) {
    free(blocks);
    free(res);
    return 0;
  }
  for (int b = 0; b < nblocks; b++) {
    avm_field_entry *const e = avm_field_slot(f, blocks[b].row, blocks[b].col);
    if (!e || e->used) continue;
    e->row = blocks[b].row;
    e->col = blocks[b].col;
    e->lim = *lim;
    e->first = f->n_cand;
    e->n = res[b].n;
    e->used = 1;
    e->gpu = 1;
    for (int i = 0; i < res[b].n; i++) {
      f->cand[f->n_cand + i].mv_row = res[b].mv_row[i];
      f->cand[f->n_cand + i].mv_col = res[b].mv_col[i];
      f->cand[f->n_cand + i].sad = res[b].sad[i];
    }
    f->n_cand += res[b].n;
    f->n++;
  }
  if (avm_field_gpu_check()) {
    const double tc0 = avm_field_now_us();
    avm_field_check_gpu(ms_params, f, blocks, res, nblocks);
    g_field_us_check += avm_field_now_us() - tc0;
  }
  free(blocks);
  free(res);
  return 1;
}
#else
static int avm_field_fill_gpu(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                              avm_field *f, const FullMvLimits *lim) {
  (void)ms_params;
  (void)f;
  (void)lim;
  return 0;
}
#endif

static avm_field *avm_field_find(unsigned int frame_number, BLOCK_SIZE bsize,
                                 const uint16_t *src_plane,
                                 const uint16_t *ref_plane, int src_stride,
                                 int ref_stride, int frame_w, int frame_h,
                                 int bw, int bh) {
  avm_field **pp = &g_fields;
  while (*pp) {
    avm_field *const f = *pp;
    if (f->frame_number == frame_number && f->bsize == bsize &&
        f->src_plane == src_plane && f->ref_plane == ref_plane &&
        f->src_stride == src_stride && f->ref_stride == ref_stride &&
        f->frame_w == frame_w && f->frame_h == frame_h && f->bw == bw &&
        f->bh == bh) {
      if (pp != &g_fields) { /* move to front: reuse is within one frame */
        *pp = f->next;
        f->next = g_fields;
        g_fields = f;
      }
      return f;
    }
    pp = &f->next;
  }
  return NULL;
}

static void avm_field_evict_one(void) {
  avm_field **pp = &g_fields;
  if (!*pp) return;
  while ((*pp)->next) pp = &(*pp)->next;
  avm_field *const f = *pp;
  *pp = NULL;
  free(f->tab);
  free(f->cand);
  free(f);
  g_field_nfields--;
}

static avm_field *avm_field_create(unsigned int frame_number, BLOCK_SIZE bsize,
                                   const uint16_t *src_plane,
                                   const uint16_t *ref_plane, int src_stride,
                                   int ref_stride, int frame_w, int frame_h,
                                   int bw, int bh) {
  while (g_field_nfields >= AVM_FIELD_MAX_FIELDS) avm_field_evict_one();
  avm_field *const f = (avm_field *)calloc(1, sizeof(*f));
  if (!f) return NULL;
  f->frame_number = frame_number;
  f->bsize = bsize;
  f->src_plane = src_plane;
  f->ref_plane = ref_plane;
  f->src_stride = src_stride;
  f->ref_stride = ref_stride;
  f->frame_w = frame_w;
  f->frame_h = frame_h;
  f->bw = bw;
  f->bh = bh;
  if (!avm_field_grow(f)) {
    free(f);
    return NULL;
  }
  f->next = g_fields;
  g_fields = f;
  g_field_nfields++;
  return f;
}

/* The lookup. Returns 1 and fills *field_mv (the field's RD-ranked position,
 * the start of Tail B) when the field serves the request, 0 when it declines
 * (the caller then runs Tail A only). */
static int avm_field_search(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                            const FULLPEL_MV start_mv, FULLPEL_MV *field_mv) {
  const AV2_COMMON *const cm = ms_params->cm;
  const MACROBLOCKD *const xd = ms_params->xd;
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
#define FIELD_DECLINE(why)                                                     \
  do {                                                                         \
    g_field_reason[(why)]++;                                                   \
    return 0;                                                                  \
  } while (0)

  if (!cm) FIELD_DECLINE(AVM_FIELD_DECLINE_NO_CM);
  if (!xd || !src || !ref || !src->buf || !ref->buf || src->stride <= 0 ||
      ref->stride <= 0)
    FIELD_DECLINE(AVM_FIELD_DECLINE_GEOMETRY);

  const int bw = block_size_wide[ms_params->bsize];
  const int bh = block_size_high[ms_params->bsize];
  const int frame_w = ref->crop_width;
  const int frame_h = ref->crop_height;
  const int row = xd->mi_row * MI_SIZE;
  const int col = xd->mi_col * MI_SIZE;
  if (bw <= 0 || bh <= 0 || frame_w <= 0 || frame_h <= 0)
    FIELD_DECLINE(AVM_FIELD_DECLINE_GEOMETRY);
  /* Recover each plane's origin from the block's own pointer, which is the one
   * thing every caller sets. (buf0 is left stale by the TPL and temporal-filter
   * callers, which assign src.buf directly and never call setup_pred_plane().)
   * An unscaled reference has origin == its frame buffer; a scaled reference,
   * TPL or first-pass buffer has some other origin, or a stride mismatch. */
  const uint16_t *const src_origin =
      src->buf - (size_t)row * src->stride - col;
  const uint16_t *const ref_origin =
      ref->buf - (size_t)row * ref->stride - col;

  /* Only the frame being encoded is in the field. TPL and temporal-filter
   * callers point src.buf at their own buffers without setting cur_buf to
   * match; they fall through to Tail A. */
  if (!xd->cur_buf || src_origin != xd->cur_buf->buffers[0])
    FIELD_DECLINE(AVM_FIELD_DECLINE_SRC_NOT_CURRENT);

  /* The reference plane has to be one of this frame's unscaled reference
   * buffers. Scaled references, TPL/first-pass buffers and intrabc's own frame
   * are different pointers and fall through here. */
  int ref_stride_ok = 0;
  for (int i = 0; i < REF_FRAMES; i++) {
    const RefCntBuffer *const rb = cm->ref_frame_map[i];
    if (rb && rb->buf.buffers[0] == ref_origin) {
      ref_stride_ok = (rb->buf.strides[0] == ref->stride);
      break;
    }
  }
  if (!ref_stride_ok) FIELD_DECLINE(AVM_FIELD_DECLINE_NOT_INTER_REF);

  /* Only blocks wholly inside the reference frame are served, so the SAD is
   * exactly the block and the candidate legality test needs no clipping. */
  if (row < 0 || col < 0 || row + bh > frame_h || col + bw > frame_w)
    FIELD_DECLINE(AVM_FIELD_DECLINE_EDGE);

  const FullMvLimits *const lim = &ms_params->mv_limits;
  pthread_mutex_lock(&g_field_lock);
  avm_field *f = avm_field_find(cm->current_frame.frame_number,
                                ms_params->bsize, src_origin, ref_origin,
                                src->stride, ref->stride, frame_w, frame_h, bw,
                                bh);
  if (!f) {
    f = avm_field_create(cm->current_frame.frame_number, ms_params->bsize,
                         src_origin, ref_origin, src->stride, ref->stride,
                         frame_w, frame_h, bw, bh);
  }
  if (!f) {
    pthread_mutex_unlock(&g_field_lock);
    FIELD_DECLINE(AVM_FIELD_DECLINE_ALLOC);
  }

  if (!f->gpu_filled) {
    if (avm_field_gpu_on() &&
        avm_field_lim_redundant(lim, row, col, bw, bh, frame_w, frame_h)) {
      const double t0 = avm_field_now_us();
      const int ok = avm_field_fill_gpu(ms_params, f, lim);
      g_field_us_gpu_fill += avm_field_now_us() - t0;
      if (ok) {
        f->gpu_filled = 1;
        g_field_fill_gpu++;
        g_field_fill_disp++;
      } else {
        f->gpu_filled = -1;
        g_field_fill_cpu++;
      }
    } else {
      f->gpu_filled = -1;
      g_field_fill_cpu++;
    }
  }

  avm_field_entry *e = avm_field_slot(f, row, col);
  if (!e) {
    pthread_mutex_unlock(&g_field_lock);
    FIELD_DECLINE(AVM_FIELD_DECLINE_ALLOC);
  }
  if (e->used) {
    if (e->lim.row_min != lim->row_min || e->lim.row_max != lim->row_max ||
        e->lim.col_min != lim->col_min || e->lim.col_max != lim->col_max) {
      if (!e->gpu ||
          !avm_field_lim_redundant(lim, row, col, bw, bh, frame_w, frame_h)) {
        pthread_mutex_unlock(&g_field_lock);
        FIELD_DECLINE(AVM_FIELD_DECLINE_WINDOW);
      }
    }
  } else {
    avm_field_topk topk;
    const double t_c0 = avm_field_now_us();
    const int computed = avm_field_compute(ms_params, f, row, col, lim, &topk);
    g_field_us_cpu_fill += avm_field_now_us() - t_c0;
    if (!computed) {
      pthread_mutex_unlock(&g_field_lock);
      FIELD_DECLINE(AVM_FIELD_DECLINE_NO_SITE);
    }
    if ((f->n + 1) * 2 >= f->cap && !avm_field_grow(f)) {
      pthread_mutex_unlock(&g_field_lock);
      FIELD_DECLINE(AVM_FIELD_DECLINE_ALLOC);
    }
    if (!avm_field_reserve_cand(f, topk.n)) {
      pthread_mutex_unlock(&g_field_lock);
      FIELD_DECLINE(AVM_FIELD_DECLINE_ALLOC);
    }
    e = avm_field_slot(f, row, col);
    if (!e) {
      pthread_mutex_unlock(&g_field_lock);
      FIELD_DECLINE(AVM_FIELD_DECLINE_ALLOC);
    }
    e->row = row;
    e->col = col;
    e->lim = *lim;
    e->first = f->n_cand;
    e->n = topk.n;
    e->used = 1;
    e->gpu = 0;
    memcpy(f->cand + f->n_cand, topk.c, (size_t)topk.n * sizeof(*topk.c));
    f->n_cand += topk.n;
    f->n++;
  }

  /* Rank by RD cost, not raw SAD: the clamped start mv first, then the K
   * stored candidates in their SAD-ascending order. Strict '<' keeps the
   * earlier position on ties. The field itself stays pixel-only; the mv cost is
   * the request's, applied here. */
  FULLPEL_MV start = start_mv;
  clamp_fullmv(&start, &ms_params->mv_limits);
  FULLPEL_MV best = start;
  int best_cost =
      (int)(avm_field_sad(ms_params, src->buf, src->stride,
                          get_buf_from_fullmv(ref, &start), ref->stride) +
            mvsad_err_cost(best, &ms_params->mv_cost_params));
  for (int i = 0; i < e->n; i++) {
    const avm_field_cand *const c = &f->cand[e->first + i];
    const FULLPEL_MV mv = { c->mv_row, c->mv_col };
    const int mv_cost =
        (int)(c->sad + mvsad_err_cost(mv, &ms_params->mv_cost_params));
    if (mv_cost < best_cost) {
      best = mv;
      best_cost = mv_cost;
    }
  }
  *field_mv = best;
  pthread_mutex_unlock(&g_field_lock);
  g_field_reason[AVM_FIELD_SERVED]++;
  return 1;
#undef FIELD_DECLINE
}

/* AV2_GPU_FIELD_ROWB=1: predictor and mv-cost reference from the block
 * directly above (same column, previous block row inside the 128x128
 * superblock), instead of the coded neighbour predictor. That makes every
 * search in one block row independent of the others in that row, so the row's
 * 128/bw searches can be handed to avm_tail_batch() together. The mv-cost term
 * must reference the SAME mv as the search, otherwise mvsad_err_cost() would
 * price the difference from one predictor while the search starts at another;
 * both start_mv and full_ref_mv are therefore set to the row-above mv. If the
 * above block is missing, uncoded, or does not use the current reference, the
 * normal coded predictor is kept (fallback). */
static int avm_field_rowb_on(void) {
  static int on = -1;
  if (on < 0) {
    const char *e = getenv("AV2_GPU_FIELD_ROWB");
    on = (e && !strcmp(e, "1"));
  }
  return on;
}

static int avm_field_rowb_mv(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                             FULLPEL_MV *out) {
  const MACROBLOCKD *const xd = ms_params->xd;
  const AV2_COMMON *const cm = ms_params->cm;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  if (!cm || !ref || !ref->buf || !xd || !xd->mi || !xd->mi[0] ||
      xd->mi_stride <= 0)
    return 0;
  /* Identify the reference by its plane, not by mbmi->ref_frame: during the
   * RD loop the current mbmi's reference field is not necessarily populated. */
  const uint16_t *const ref_origin =
      ref->buf - (size_t)(xd->mi_row * MI_SIZE) * ref->stride -
      xd->mi_col * MI_SIZE;
  /* Only the row above inside the same 128x128 superblock (32 mi rows). */
  if ((xd->mi_row & 31) < 1) return 0;
  const MB_MODE_INFO *const above = xd->mi[-xd->mi_stride];
  if (!above) return 0;
  for (int i = 0; i < 2; i++) {
    const RefCntBuffer *const rb = get_ref_frame_buf(cm, above->ref_frame[i]);
    if (rb && rb->buf.buffers[0] == ref_origin) {
      *out = get_fullmv_from_mv(&above->mv[i].as_mv);
      return 1;
    }
  }
  return 0;
}

/* One unchanged diamond ladder ("tail") from `start_mv`: the body of the
 * original diamond_search_sad_impl(), with the AV2_GPU_FIELD_SEARCH seam moved
 * out to the dual-basin wrapper below. */
static int diamond_tail(FULLPEL_MV start_mv,
                        const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                        const int search_step, int *num00, FULLPEL_MV *best_mv,
                        FULLPEL_MV *second_best_mv) {
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;

  const int ref_stride = ref->stride;
  const uint16_t *best_address;

  const uint8_t *mask = ms_params->ms_buffers.mask;
  const uint16_t *second_pred = ms_params->ms_buffers.second_pred;
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;

  const search_site_config *cfg = ms_params->search_sites;
  const int prec_shift =
      (ms_params->mv_cost_params.pb_mv_precision >= MV_PRECISION_ONE_PEL)
          ? 0
          : (MV_PRECISION_ONE_PEL - ms_params->mv_cost_params.pb_mv_precision);
  const int prec_multiplier = (1 << prec_shift);

  assert(is_this_mv_precision_compliant(
      get_mv_from_fullmv(&start_mv),
      ms_params->mv_cost_params.pb_mv_precision));

#if defined(AVM_GPU_HOOKS)
  gpu_sb_add(src->buf);
#endif

  unsigned int bestsad = INT_MAX;
  int best_site = 0;
  int is_off_center = 0;

#if defined(AVM_GPU_HOOKS)
  /* Device-resident search (opt-in, AV2_GPU_SEARCH=1): the whole search box is
   * priced in one launch and comes back as one best mv. It replaces the diamond
   * trajectory, so by construction the stream differs from the CPU's. The
   * enable test comes first: the default path must not pay the radius lookup or
   * the clamping for a search it will run on the CPU. */
  if (avm_gpu_hook_search_enabled()) {
    int gpu_col = 0, gpu_row = 0;
    unsigned int gpu_sad = 0;
    const char *rad_env = getenv("AV2_GPU_SEARCH_RADIUS");
    const int rad = rad_env && *rad_env ? atoi(rad_env) : 16;
    int c = start_mv.col, r = start_mv.row;
    if (c < ms_params->mv_limits.col_min) c = ms_params->mv_limits.col_min;
    if (c > ms_params->mv_limits.col_max) c = ms_params->mv_limits.col_max;
    if (r < ms_params->mv_limits.row_min) r = ms_params->mv_limits.row_min;
    if (r > ms_params->mv_limits.row_max) r = ms_params->mv_limits.row_max;
    int cmin = c - rad, cmax = c + rad, rmin = r - rad, rmax = r + rad;
    if (cmin < ms_params->mv_limits.col_min) cmin = ms_params->mv_limits.col_min;
    if (cmax > ms_params->mv_limits.col_max) cmax = ms_params->mv_limits.col_max;
    if (rmin < ms_params->mv_limits.row_min) rmin = ms_params->mv_limits.row_min;
    if (rmax > ms_params->mv_limits.row_max) rmax = ms_params->mv_limits.row_max;
    if (avm_gpu_hook_search(
            src->buf, src->stride, ref->buf, ref->stride,
            block_size_wide[ms_params->bsize], block_size_high[ms_params->bsize],
            cmin, cmax, rmin, rmax, &gpu_col, &gpu_row, &gpu_sad)) {
      best_mv->row = gpu_row;
      best_mv->col = gpu_col;
      /* second_best_mv is optional, as in the CPU search's own writes. */
      if (second_best_mv) *second_best_mv = *best_mv;
      if (num00) *num00 = 0;
      avm_gpu_hook_sad_scope_end();
      return (int)gpu_sad;
    }
  }
#endif

  clamp_fullmv(&start_mv, &ms_params->mv_limits);

  // search_step determines the length of the initial step and hence the number
  // of iterations.
  const int tot_steps = cfg->num_search_steps - search_step;

  *num00 = 0;
  *best_mv = start_mv;

#if defined(AVM_GPU_HOOKS)
  static int gpu_queue_check = -1;
  if (gpu_queue_check < 0) {
    gpu_queue_check = getenv("AV2_GPU_QUEUE_CHECK") != NULL;
    if (gpu_queue_check) atexit(gpu_queue_check_report);
  }
  int q_total = 0, q_row = 0, q_col = 0, q_num00 = 0, q_improved = 0;
  int q_valid = 0;
  gpu_batch_sb_add(ms_params->xd);
  if (gpu_queue_on()) {
    gpu_queue_geom g;
    const int steps = tot_steps;
    int sites[32 * 2 * AVM_GPU_Q_STEP_MAX];
    int ran = 0;
    const int prof = gpu_prof_on();
    double pt = prof ? gpu_prof_now() : 0.0;
    if (steps > 0 && steps <= 32 && gpu_queue_geometry(ms_params, &g) &&
        gpu_queue_fill_sites(cfg, steps, prec_multiplier, sites)) {
      if (prof) {
        g_prof.geom += gpu_prof_now() - pt;
        pt = gpu_prof_now();
      }
      const int bw = g.bw, bh = g.bh;
      const uint16_t *dense = gpu_queue_dense(src, bw, bh);
      if (prof) {
        g_prof.dense += gpu_prof_now() - pt;
        pt = gpu_prof_now();
      }
      if (dense) {
        const int searches[6] = { g.row0 + best_mv->row,
                                  g.col0 + best_mv->col,
                                  g.limit_rows,
                                  g.limit_cols,
                                  g.low_rows,
                                  g.low_cols };
        avm_gpu_queue_result res;
        memset(&res, 0, sizeof(res));
        const int memo_on = gpu_qmemo_on();
        gpu_qmemo_entry key;
        gpu_qmemo_entry *slot = NULL;
        int memo_hit = 0;
        if (memo_on) {
          gpu_qmemo_key(&key, ms_params, &g, g.span, g.row0, g.col0, sites,
                        steps, ref_stride, *best_mv, dense);
          if (prof) {
            g_prof.key += gpu_prof_now() - pt;
            pt = gpu_prof_now();
          }
          slot = &g_qmemo[gpu_qmemo_hash(&key) & (GPU_QMEMO_N - 1)];
          pthread_mutex_lock(&g_qmemo_lock);
          memo_hit = slot->valid &&
                     memcmp(&slot->src, &key.src,
                            (size_t)((const char *)&slot->res -
                                     (const char *)&slot->src)) == 0;
          if (memo_hit) {
            res = slot->res;
            g_qmemo_hits++;
            if (slot->from_prefetch) g_qpref_used++;
          } else {
            g_qmemo_miss++;
          }
          pthread_mutex_unlock(&g_qmemo_lock);
        }
        if (prof) {
          g_prof.memo += gpu_prof_now() - pt;
          pt = gpu_prof_now();
          g_prof.n++;
        }
        /* AV2_GPU_QUEUE_DEFER: price xd->plane[0].pre[1] - the only second
         * per-block reference plane this tree exposes - in the same dispatch
         * and leave its answer in the memo. Its span is anchored on its own
         * plane base (buf0), so the key's signature samples the right pixels. */
        const uint16_t *spans[2];
        int searches_multi[6 * 2];
        avm_gpu_queue_result res_multi[2];
        int nq = 1;
        {
          static int defer_on = -1;
          if (defer_on < 0) defer_on = getenv("AV2_GPU_QUEUE_DEFER") != NULL;
          const struct buf_2d *const p1 = ms_params->xd
                                               ? &ms_params->xd->plane[0].pre[1]
                                               : NULL;
          if (defer_on && !memo_hit && p1 && p1->buf && p1->buf0 &&
              p1->stride == ref_stride) {
            spans[0] = g.span;
            spans[1] = p1->buf0 - (size_t)256 * p1->stride - 32;
            memcpy(searches_multi, searches, sizeof(int) * 6);
            memcpy(searches_multi + 6, searches, sizeof(int) * 6);
            nq = 2;
          }
        }
        if (!memo_hit) {
          if (avm_gpu_hook_search_queue(dense, 0, bw, bh, g.span, ref_stride,
                                        nq > 1 ? searches_multi : searches, nq,
                                        sites, steps, cfg->searches_per_step,
                                        cfg->radius, g.sad_skip, g.joint,
                                        &g.cost, nq > 1 ? res_multi : &res,
                                        NULL, NULL, nq > 1 ? spans : NULL,
                                        NULL, NULL) != 0) {
            res.total = gpu_sad_ladder(
                dense, g.span, ref_stride, bw, bh, ms_params, sites, steps,
                g.row0 + best_mv->row, g.col0 + best_mv->col, g.row0, g.col0,
                g.limit_rows, g.limit_cols, &res.best_row, &res.best_col,
                &res.second_row, &res.second_col, &res.num00, &res.improved);
          }
          if (nq > 1) res = res_multi[0];
          if (slot) {
            key.res = res;
            key.valid = 1;
            pthread_mutex_lock(&g_qmemo_lock);
            *slot = key;
            pthread_mutex_unlock(&g_qmemo_lock);
          }
          if (nq > 1) {
            gpu_qmemo_entry k2 = key;
            k2.ref = spans[1];
            k2.sig = gpu_qmemo_sig(dense, bw, bh, spans[1], ref_stride,
                                   g.row0 + best_mv->row,
                                   g.col0 + best_mv->col);
            k2.res = res_multi[1];
            k2.valid = 1;
            gpu_qmemo_entry *s2 =
                &g_qmemo[gpu_qmemo_hash(&k2) & (GPU_QMEMO_N - 1)];
            pthread_mutex_lock(&g_qmemo_lock);
            *s2 = k2;
            pthread_mutex_unlock(&g_qmemo_lock);
          }
        }
        if (prof) g_prof.hook += gpu_prof_now() - pt;
        best_mv->row = (MV_COMP_DATA_TYPE)(res.best_row - g.row0);
        best_mv->col = (MV_COMP_DATA_TYPE)(res.best_col - g.col0);
        if (res.improved && second_best_mv) {
          second_best_mv->row = (MV_COMP_DATA_TYPE)(res.second_row - g.row0);
          second_best_mv->col = (MV_COMP_DATA_TYPE)(res.second_col - g.col0);
        }
        *num00 = res.num00;
        ran = 1;
        if (!gpu_queue_check) return (int)res.total;
        /* AV2_GPU_QUEUE_CHECK: keep the queue's answer, run the CPU loop as
         * well, and report every search the two disagree on. */
        q_total = (int)res.total;
        q_row = best_mv->row;
        q_col = best_mv->col;
        q_num00 = *num00;
        q_improved = res.improved;
        q_valid = 1;
        /* Restart the CPU loop exactly as the function does: without this the
         * original loop would begin at the queue's answer and its result would
         * be the queue's plus one more step - which showed up as the "cpu mv is
         * twice the queue's" pattern. */
        *best_mv = start_mv;
        *num00 = 0;
        if (g_qchk_bad < 1) {
          static int once;
          if (!once++) {
            fprintf(stderr, "avm_gpu: cfg steps %d per-step:", tot_steps);
            for (int k = 0; k < tot_steps; k++)
              fprintf(stderr, " %d/r%d", cfg->searches_per_step[k],
                      cfg->radius[k]);
            fprintf(stderr, "\n");
          }
        }
      }
    }
  }
#endif

#if defined(AVM_GPU_HOOKS)
  if (g_mvp_on < 0) g_mvp_on = getenv("AV2_GPU_MVP_STATS") != NULL;
  if (g_mvp_on) {
    if (!g_mvp_registered) {
      g_mvp_registered = 1;
      atexit(gpu_mvp_report);
    }
    FULLPEL_MV s0 = start_mv;
    clamp_fullmv(&s0, &ms_params->mv_limits);
    if (!s0.row && !s0.col) {
      g_mvp_zero++;
    } else {
      g_mvp_nonzero++;
    }
    if ((intptr_t)src->buf == g_mvp_block_key && s0.row == g_mvp_last.row &&
        s0.col == g_mvp_last.col) {
      g_mvp_repeat++;
    }
    g_mvp_block_key = (intptr_t)src->buf;
    g_mvp_last = s0;
    g_mvp_n++;
  }
  if (g_mv_on < 0) g_mv_on = getenv("AV2_GPU_MV_STATS") != NULL;
  int mv_max_r = 0;
  unsigned long mv_sites = 0;
  FULLPEL_MV mv_centre = start_mv;
  /* Would the seam price a block this size? When the break-even gate declines
   * it, the CPU prices every candidate anyway, so the scope, the lookahead
   * cache and the batch queue below are all dead work for this search. */
  const int gpu_sad_on =
      avm_gpu_hook_sad_wants((int)block_size_wide[ms_params->bsize],
                             (int)block_size_high[ms_params->bsize]);
  // One scope per search: the source block is the same for every candidate
  // priced below, so the Vulkan hook keeps it resident instead of re-uploading
  // it on each step (see avm_gpu/vulkan_hook.h).
  if (gpu_sad_on) avm_gpu_hook_sad_scope_begin();
#endif

  // Check the starting position

  if (ms_params->is_intra_mode && ms_params->cm->features.allow_local_intrabc) {
    MV sub_mv = { (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(start_mv.row),
                  (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(start_mv.col) };
    if (av2_is_dv_valid(sub_mv, ms_params->cm, ms_params->xd, ms_params->mi_row,
                        ms_params->mi_col, ms_params->bsize,
                        ms_params->mib_size_log2)) {
      best_address = get_buf_from_fullmv(ref, &start_mv);
      bestsad =
          get_mvpred_compound_sad(ms_params, src, best_address, ref_stride);
      bestsad += mvsad_err_cost(*best_mv, &ms_params->mv_cost_params);
    } else {
      best_address = get_buf_from_fullmv(ref, &start_mv);
      bestsad = INT_MAX;
    }
  } else {
    best_address = get_buf_from_fullmv(ref, &start_mv);
    bestsad = get_mvpred_compound_sad(ms_params, src, best_address, ref_stride);
    bestsad += mvsad_err_cost(*best_mv, &ms_params->mv_cost_params);
  }

#if defined(AVM_GPU_HOOKS)
  /* Lookahead state, see gpu_sad_lookup() above. AV2_GPU_SAD_LOOKAHEAD=0
   * turns the speculative pricing off (the gate uses it to A/B the search).
   * Both the lookup and the array clears are skipped for a block the seam
   * declines, which is most blocks under the break-even gate. */
  int lookahead_on = 0;
  int la_parity = 0;
  int la_area = 0;
  intptr_t la_keys[GPU_SAD_CACHE_SIZE];
  unsigned int la_sads[GPU_SAD_CACHE_SIZE];
  int gpu_seen = 0; /* the hook priced at least one batch in this search */
  if (gpu_sad_on) {
    const char *la_env = getenv("AV2_GPU_SAD_LOOKAHEAD");
    lookahead_on = !(la_env && !strcmp(la_env, "0"));
    la_area = (int)block_size_wide[ms_params->bsize] *
              (int)block_size_high[ms_params->bsize];
    /* Only every other step spends slots on lookahead, otherwise a step whose
     * own candidates were all cached would immediately dispatch again for the
     * step after it. */
    la_parity = (tot_steps - 1) & 1;
    memset(la_keys, 0, sizeof(la_keys));
  }
#endif

  int next_step_size = tot_steps > 2 ? cfg->radius[tot_steps - 2] : 1;
  for (int step = tot_steps - 1; step >= 0; --step) {
    const search_site *site = cfg->site[step];
    best_site = 0;
    if (step > 0) next_step_size = cfg->radius[step - 1];

    int all_in = 1, j;
    // Trap illegal vectors

    all_in &= best_mv->row + (site[1].mv.row * prec_multiplier) >=
              ms_params->mv_limits.row_min;
    all_in &= best_mv->row + (site[2].mv.row * prec_multiplier) <=
              ms_params->mv_limits.row_max;
    all_in &= best_mv->col + (site[3].mv.col * prec_multiplier) >=
              ms_params->mv_limits.col_min;
    all_in &= best_mv->col + (site[4].mv.col * prec_multiplier) <=
              ms_params->mv_limits.col_max;

    if (ms_params->is_intra_mode &&
        ms_params->cm->features.allow_local_intrabc) {
      for (j = 0; j < 4; j++) {
        MV sub_mv = {
          (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(best_mv->row + site[1 + j].mv.row),
          (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(best_mv->col + site[1 + j].mv.col)
        };
        all_in &= av2_is_dv_valid(sub_mv, ms_params->cm, ms_params->xd,
                                  ms_params->mi_row, ms_params->mi_col,
                                  ms_params->bsize, ms_params->mib_size_log2);
      }
    }
    // TODO(anyone): Implement 4 points search for msdf&sdaf
    if (all_in && gpu_sad_on && !mask && !second_pred) {
      const uint16_t *src_buf = src->buf;
      const int src_stride = src->stride;
      const int bw = block_size_wide[ms_params->bsize];
      const int bh = block_size_high[ms_params->bsize];
      /* Price the whole search step in one go: the candidates are
       * independent (same centre, same block size), so a single batched
       * dispatch replaces the 4-candidate groups of sdx4df. */
      const int n_cand = cfg->searches_per_step[step];
      assert(n_cand <= AVM_GPU_HOOK_MAX_BATCH);
      uint16_t const *cand_off[AVM_GPU_HOOK_MAX_BATCH];
      unsigned int cand_sad[AVM_GPU_HOOK_MAX_BATCH];
      int cand_ok[AVM_GPU_HOOK_MAX_BATCH];

      for (j = 0; j < n_cand; j++) {
        const int idx = j + 1;
        const FULLPEL_MV this_mv = {
          best_mv->row + (site[idx].mv.row * prec_multiplier),
          best_mv->col + (site[idx].mv.col * prec_multiplier)
        };
        /* Same acceptance rule as the scalar loop below, so a batched step
         * prices exactly the positions the CPU path would. */
        int valid = av2_is_fullmv_in_range(&ms_params->mv_limits, this_mv,
                                           ms_params->mv_cost_params
                                               .pb_mv_precision);
        if (valid && ms_params->is_intra_mode &&
            ms_params->cm->features.allow_local_intrabc) {
          MV sub_mv = { (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(this_mv.row),
                        (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(this_mv.col) };
          valid = av2_is_dv_valid(sub_mv, ms_params->cm, ms_params->xd,
                                  ms_params->mi_row, ms_params->mi_col,
                                  ms_params->bsize, ms_params->mib_size_log2);
        }
        cand_ok[j] = valid;
        cand_sad[j] = UINT_MAX;
        if (g_mv_on) {
          const int dr = labs((long)this_mv.row - (long)mv_centre.row);
          const int dc = labs((long)this_mv.col - (long)mv_centre.col);
          const int m = dr > dc ? dr : dc;
          if (m > mv_max_r) mv_max_r = m;
          mv_sites++;
        }
        if (valid) {
          const int row = site[idx].mv.row * prec_multiplier;
          const int col = site[idx].mv.col * prec_multiplier;
          cand_off[j] = (row * ref_stride + col) + best_address;
        } else {
          cand_off[j] = NULL;
        }
      }

      /* One queue for the batch: the step's candidates plus, every other
       * step, the next step's sites around every possible winner. Entries
       * already in the cache cost nothing. */
      uint16_t const *price_off[AVM_GPU_HOOK_MAX_BATCH];
      intptr_t price_key[AVM_GPU_HOOK_MAX_BATCH];
      intptr_t seen[GPU_PRICE_SEEN];
      memset(seen, 0, sizeof(seen));
      unsigned int price_sad[AVM_GPU_HOOK_MAX_BATCH];
      int price_slot[AVM_GPU_HOOK_MAX_BATCH]; /* j, or -1 for lookahead */
      int n_price = 0;
      int n_cached = 0;

      for (j = 0; j < n_cand; j++) {
        if (!cand_ok[j]) continue;
#if defined(AVM_GPU_HOOKS)
        (void)gpu_price_seen_put(seen, (intptr_t)cand_off[j]);
        unsigned int cached = 0;
        if (gpu_seen && lookahead_on &&
            gpu_sad_lookup(la_keys, la_sads, (intptr_t)cand_off[j], &cached)) {
          cand_sad[j] = cached;
          n_cached++;
          continue;
        }
#endif
        price_off[n_price] = cand_off[j];
        price_key[n_price] = (intptr_t)cand_off[j];
        price_slot[n_price] = j;
        n_price++;
      }

#if defined(AVM_GPU_HOOKS)
      const int la_wanted = lookahead_on && step > 0 && la_area <= 1024 &&
                            (step & 1) == la_parity &&
                            n_price < AVM_GPU_HOOK_MAX_BATCH;
      if (la_wanted) {
        const search_site *nsite = cfg->site[step - 1];
        const int n_next = cfg->searches_per_step[step - 1];
        for (int c = 0; c <= n_cand && n_price < AVM_GPU_HOOK_MAX_BATCH; c++) {
          if (c > 0 && !cand_ok[c - 1]) continue;
          const int crow = c == 0 ? 0 : site[c].mv.row * prec_multiplier;
          const int ccol = c == 0 ? 0 : site[c].mv.col * prec_multiplier;
          for (int k = 1;
               k <= n_next && n_price < AVM_GPU_HOOK_MAX_BATCH; k++) {
            const int row = crow + nsite[k].mv.row * prec_multiplier;
            const int col = ccol + nsite[k].mv.col * prec_multiplier;
            const FULLPEL_MV this_mv = { best_mv->row + row,
                                         best_mv->col + col };
            if (!av2_is_fullmv_in_range(&ms_params->mv_limits, this_mv,
                                        ms_params->mv_cost_params
                                            .pb_mv_precision)) {
              continue;
            }
            if (ms_params->is_intra_mode &&
                ms_params->cm->features.allow_local_intrabc) {
              MV sub_mv = { (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(this_mv.row),
                            (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(this_mv.col) };
              if (!av2_is_dv_valid(sub_mv, ms_params->cm, ms_params->xd,
                                   ms_params->mi_row, ms_params->mi_col,
                                   ms_params->bsize,
                                   ms_params->mib_size_log2)) {
                continue;
              }
            }
            const uint16_t *const off = (row * ref_stride + col) + best_address;
            unsigned int cached = 0;
            if (gpu_sad_lookup(la_keys, la_sads, (intptr_t)off, &cached)) {
              continue;
            }
            if (!gpu_price_seen_put(seen, (intptr_t)off)) continue;
            price_off[n_price] = off;
            price_key[n_price] = (intptr_t)off;
            price_slot[n_price] = -1;
            n_price++;
          }
        }
      }
#endif

      int gpu_handled = 0;
#if defined(AVM_GPU_HOOKS)
      if (n_price > 0) {
        gpu_handled = avm_gpu_hook_sad_multi(
            src_buf, src_stride, (const uint16_t *const *)price_off,
            ref_stride, bw, bh, n_price, price_sad);
      } else {
        /* Every candidate came from the speculative cache. */
        gpu_handled = gpu_seen;
      }
      gpu_seen = gpu_handled;
#endif
      if (!gpu_handled) {
        /* CPU fallback: price the candidates only, the speculative entries
         * are never looked up once the hook is out of the picture. */
        for (j = 0; j < n_price; j++) {
          if (price_slot[j] < 0) continue;
          price_sad[j] = ms_params->sdf(src_buf, src_stride, price_off[j],
                                        ref_stride);
        }
      }

      for (j = 0; j < n_price; j++) {
        if (price_slot[j] < 0) {
#if defined(AVM_GPU_HOOKS)
          if (gpu_handled) {
            gpu_sad_insert(la_keys, la_sads, price_key[j], price_sad[j]);
          }
#endif
        } else {
          cand_sad[price_slot[j]] = price_sad[j];
        }
      }
      (void)n_cached;
      (void)bw;
      (void)bh;

      for (j = 0; j < n_cand; j++) {
        if (!cand_ok[j]) continue;
        const int idx = j + 1;
        if (cand_sad[j] < bestsad) {
          const FULLPEL_MV this_mv = {
            best_mv->row + (site[idx].mv.row * prec_multiplier),
            best_mv->col + (site[idx].mv.col * prec_multiplier)
          };
          unsigned int thissad =
              cand_sad[j] + mvsad_err_cost(this_mv, mv_cost_params);
          if (thissad < bestsad) {
            bestsad = thissad;
            best_site = idx;
          }
        }
      }
    } else {
      for (int idx = 1; idx <= cfg->searches_per_step[step]; idx++) {
        const FULLPEL_MV this_mv = {
          best_mv->row + (site[idx].mv.row * prec_multiplier),
          best_mv->col + (site[idx].mv.col * prec_multiplier)
        };

        if (av2_is_fullmv_in_range(&ms_params->mv_limits, this_mv,
                                   ms_params->mv_cost_params.pb_mv_precision)) {
          if (g_mv_on) {
            const int dr = labs((long)this_mv.row - (long)mv_centre.row);
            const int dc = labs((long)this_mv.col - (long)mv_centre.col);
            const int m = dr > dc ? dr : dc;
            if (m > mv_max_r) mv_max_r = m;
            mv_sites++;
          }
          if (ms_params->is_intra_mode &&
              ms_params->cm->features.allow_local_intrabc) {
            MV sub_mv = { (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(this_mv.row),
                          (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(this_mv.col) };
            int valid = av2_is_dv_valid(
                sub_mv, ms_params->cm, ms_params->xd, ms_params->mi_row,
                ms_params->mi_col, ms_params->bsize, ms_params->mib_size_log2);
            if (!valid) continue;
          }

          int r = (site[idx].mv.row * prec_multiplier);
          int c = (site[idx].mv.col * prec_multiplier);
          const uint16_t *const check_here =
              (r * ref_stride + c) + best_address;
          unsigned int thissad;

          thissad =
              get_mvpred_compound_sad(ms_params, src, check_here, ref_stride);

          assert(is_this_mv_precision_compliant(
              get_mv_from_fullmv(&this_mv),
              ms_params->mv_cost_params.pb_mv_precision));

          if (thissad < bestsad) {
            thissad += mvsad_err_cost(this_mv, mv_cost_params);
            if (thissad < bestsad) {
              bestsad = thissad;
              best_site = idx;
            }
          }
        }
      }
    }

    if (best_site != 0) {
      if (second_best_mv) {
        *second_best_mv = *best_mv;
      }
      best_mv->row += (site[best_site].mv.row * prec_multiplier);
      best_mv->col += (site[best_site].mv.col * prec_multiplier);
      best_address += (site[best_site].mv.row * prec_multiplier) * ref_stride +
                      (site[best_site].mv.col * prec_multiplier);

      is_off_center = 1;
    }

    if (is_off_center == 0) (*num00)++;

    if (best_site == 0) {
      while (next_step_size == cfg->radius[step] && step > 2) {
        ++(*num00);
        --step;
        next_step_size = cfg->radius[step - 1];
      }
    }
  }

#if defined(AVM_GPU_HOOKS)
  if (gpu_sad_on) avm_gpu_hook_sad_scope_end();
  if (g_mv_on) {
    if (!g_mv_registered) {
      g_mv_registered = 1;
      atexit(gpu_mv_report);
    }
    g_mv_sites += mv_sites;
    if (mv_max_r > GPU_MV_RAD_MAX) mv_max_r = GPU_MV_RAD_MAX;
    g_mv_rad[mv_max_r]++;
    g_mv_searches++;
  }
#endif

  if (q_valid) {
    g_qchk_calls++;
    if ((int)bestsad != q_total || best_mv->row != q_row ||
        best_mv->col != q_col || *num00 != q_num00 || is_off_center != q_improved) {
      if (g_qchk_bad < 3) {
        const uint16_t *rp = ref->buf + (size_t)q_row * ref->stride + q_col;
        const unsigned int sp =
            ms_params->vfp->sdf(src->buf, src->stride, rp, ref->stride);
        const unsigned int ss = ms_params->vfp->sdsf
                                    ? ms_params->vfp->sdsf(src->buf, src->stride,
                                                           rp, ref->stride)
                                    : 0u;
        FULLPEL_MV qmv = { (MV_COMP_DATA_TYPE)q_row, (MV_COMP_DATA_TYPE)q_col };
        fprintf(stderr,
                "avm_gpu: at queue mv %d,%d: sdf %u sdsf %u cost %d q_total %d "
                "(sdf==sdsf %d sdf==sdf %d)\n",
                q_row, q_col, sp, ss,
                mvsad_err_cost(qmv, &ms_params->mv_cost_params), q_total,
                ms_params->sdf == ms_params->vfp->sdsf,
                ms_params->sdf == ms_params->vfp->sdf);
        fprintf(stderr,
                "avm_gpu: queue check MISMATCH bsize %d start %d,%d ref %d,%d "
                "lim %d..%d %d..%d steps %d | cpu tot %d mv %d,%d n0 %d imp %d"
                " | queue tot %d mv %d,%d n0 %d imp %d\n",
                (int)ms_params->bsize, (int)start_mv.row, (int)start_mv.col,
                (int)ms_params->mv_cost_params.full_ref_mv.row,
                (int)ms_params->mv_cost_params.full_ref_mv.col,
                ms_params->mv_limits.row_min, ms_params->mv_limits.row_max,
                ms_params->mv_limits.col_min, ms_params->mv_limits.col_max,
                tot_steps, (int)bestsad, (int)best_mv->row, (int)best_mv->col,
                *num00, is_off_center, q_total, q_row, q_col, q_num00,
                q_improved);
      }
      g_qchk_bad++;
    }
  }
  return bestsad;
}

/* AV2_GPU_FIELD_BATCH=1 (default): run the dual basin's two tails in one
 * lockstep pass, rung by rung, pricing all candidates of all active searches
 * together. AV2_GPU_FIELD_BATCH=0 forces the old one-at-a-time path. This is
 * scheduling only: each search keeps its own centre, bestsad, rung, num00,
 * second_best and off-centre state, and applies the same site table, strict
 * '<' and early-exit rules in the same order, so the result is bit-identical.
 * Only the plain-SAD, non-intrabc, non-GPU-hook case is batched; anything else
 * falls back to two diamond_tail() calls. */
#define AVM_TAIL_BATCH_MAX 2
#define AVM_TAIL_BATCH_CAND 64

typedef struct {
  FULLPEL_MV best_mv;
  const uint16_t *best_address;
  unsigned int bestsad;
  int num00;
  int is_off_center;
  int cur_step;
  int next_step_size;
  FULLPEL_MV *second_best; /* may be NULL */
} avm_tail_state;

static int avm_tail_batch_on(void) {
  static int on = -1;
  if (on < 0) {
    const char *e = getenv("AV2_GPU_FIELD_BATCH");
    on = !(e && !strcmp(e, "0"));
  }
  return on;
}

static int avm_tail_batch_eligible(
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params) {
  if (!avm_tail_batch_on()) return 0;
  if (!ms_params->sdf) return 0;
  if (ms_params->ms_buffers.mask || ms_params->ms_buffers.second_pred) return 0;
  if (ms_params->is_intra_mode) return 0;
#if defined(AVM_GPU_HOOKS)
  if (g_mv_on) return 0;
#endif
  /* Any of the hook paths must keep its own scheduling. */
  if (getenv("AV2_GPU_QUEUE") || getenv("AV2_GPU_SEARCH") ||
      getenv("AV2_GPU_SAD"))
    return 0;
  const search_site_config *const cfg = ms_params->search_sites;
  if (!cfg) return 0;
  for (int st = 0; st < cfg->num_search_steps; st++)
    if (cfg->searches_per_step[st] > AVM_TAIL_BATCH_CAND) return 0;
  return 1;
}

/* Price all in-range candidates at one rung for all active searches, then let
 * each search apply them with its own state. Identical addresses (e.g. the two
 * centres' overlapping candidates) are priced once. */
static void avm_tail_batch(avm_tail_state *s, int n,
                           const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                           const int search_step) {
  const search_site_config *const cfg = ms_params->search_sites;
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const int ref_stride = ref->stride;
  const MV_COST_PARAMS *const mv_cost_params = &ms_params->mv_cost_params;
  const int prec_shift =
      (mv_cost_params->pb_mv_precision >= MV_PRECISION_ONE_PEL)
          ? 0
          : (MV_PRECISION_ONE_PEL - mv_cost_params->pb_mv_precision);
  const int prec_multiplier = (1 << prec_shift);
  const int tot_steps = cfg->num_search_steps - search_step;

  for (int i = 0; i < n; i++) {
    s[i].cur_step = tot_steps - 1;
    s[i].next_step_size = tot_steps > 2 ? cfg->radius[tot_steps - 2] : 1;
  }

  for (int step = tot_steps - 1; step >= 0; --step) {
    int act[AVM_TAIL_BATCH_MAX];
    int nact = 0;
    for (int i = 0; i < n; i++)
      if (s[i].cur_step == step) act[nact++] = i;
    if (!nact) continue;

    const search_site *const site = cfg->site[step];
    const int n_cand = cfg->searches_per_step[step];
    const uint16_t
        *cand_addr[AVM_TAIL_BATCH_MAX * AVM_TAIL_BATCH_CAND];
    int cand_slot[AVM_TAIL_BATCH_MAX][AVM_TAIL_BATCH_CAND];
    int ncand = 0;
    for (int ai = 0; ai < nact; ai++) {
      const int i = act[ai];
      if (step > 0) s[i].next_step_size = cfg->radius[step - 1];
      for (int idx = 1; idx <= n_cand; idx++) {
        cand_slot[ai][idx - 1] = -1;
        const FULLPEL_MV this_mv = {
          s[i].best_mv.row + (site[idx].mv.row * prec_multiplier),
          s[i].best_mv.col + (site[idx].mv.col * prec_multiplier)
        };
        if (!av2_is_fullmv_in_range(&ms_params->mv_limits, this_mv,
                                    mv_cost_params->pb_mv_precision))
          continue;
        const int r = site[idx].mv.row * prec_multiplier;
        const int c = site[idx].mv.col * prec_multiplier;
        assert(ncand < (int)(sizeof(cand_addr) / sizeof(cand_addr[0])));
        cand_addr[ncand] = s[i].best_address + r * ref_stride + c;
        cand_slot[ai][idx - 1] = ncand;
        ncand++;
      }
    }

    unsigned int cand_sad[AVM_TAIL_BATCH_MAX * AVM_TAIL_BATCH_CAND];
    for (int k = 0; k < ncand;) {
      if (ms_params->sdx4df && k + 4 <= ncand) {
        const uint16_t *const b4[4] = { cand_addr[k], cand_addr[k + 1],
                                        cand_addr[k + 2], cand_addr[k + 3] };
        ms_params->sdx4df(src->buf, src->stride, b4, ref_stride, &cand_sad[k]);
        k += 4;
      } else {
        cand_sad[k] =
            ms_params->sdf(src->buf, src->stride, cand_addr[k], ref_stride);
        k++;
      }
    }

    for (int ai = 0; ai < nact; ai++) {
      const int i = act[ai];
      int best_site = 0;
      for (int idx = 1; idx <= n_cand; idx++) {
        const int k = cand_slot[ai][idx - 1];
        if (k < 0) continue;
        unsigned int thissad = cand_sad[k];
        if (thissad < s[i].bestsad) {
          const FULLPEL_MV this_mv = {
            s[i].best_mv.row + (site[idx].mv.row * prec_multiplier),
            s[i].best_mv.col + (site[idx].mv.col * prec_multiplier)
          };
          thissad += mvsad_err_cost(this_mv, mv_cost_params);
          if (thissad < s[i].bestsad) {
            s[i].bestsad = thissad;
            best_site = idx;
          }
        }
      }

      if (best_site != 0) {
        if (s[i].second_best) *s[i].second_best = s[i].best_mv;
        s[i].best_mv.row += site[best_site].mv.row * prec_multiplier;
        s[i].best_mv.col += site[best_site].mv.col * prec_multiplier;
        s[i].best_address +=
            (site[best_site].mv.row * prec_multiplier) * ref_stride +
            (site[best_site].mv.col * prec_multiplier);
        s[i].is_off_center = 1;
      }

      if (s[i].is_off_center == 0) s[i].num00++;

      int st = step;
      if (best_site == 0) {
        while (s[i].next_step_size == cfg->radius[st] && st > 2) {
          s[i].num00++;
          --st;
          s[i].next_step_size = cfg->radius[st - 1];
        }
      }
      s[i].cur_step = st - 1;
    }
  }
}

/* AV2_GPU_FIELD_SEARCH=1: dual-basin wrapper.
 *
 * Tail A is the unchanged diamond_tail() from the caller's start mv - exactly
 * today's search. Tail B, when the field serves and its RD-ranked winner
 * differs from the clamped start, runs the same diamond_tail() from that
 * winner. The lower total (SAD + mv cost) wins; on ties Tail A is kept, so the
 * baseline result is never lost. The chosen tail's num00 / best_mv /
 * second_best_mv are copied out unchanged. */
static int diamond_search_sad_impl(FULLPEL_MV start_mv,
                                   const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                                   const int search_step, int *num00,
                                   FULLPEL_MV *best_mv,
                                   FULLPEL_MV *second_best_mv) {
  if (!avm_field_on())
    return diamond_tail(start_mv, ms_params, search_step, num00, best_mv,
                        second_best_mv);

  /* AV2_GPU_FIELD_ROWB=1: use the row-above block's mv as both the search
   * start and the mv-cost reference, so a whole block row shares a fixed
   * predictor and can be batched. Falls back to the caller's predictor. */
  FULLPEL_MOTION_SEARCH_PARAMS rowb_params;
  int rowb_ok = 0;
  const int rowb_bw = block_size_wide[ms_params->bsize];
  const unsigned rowb_batch = rowb_bw > 0 ? (unsigned)(128 / rowb_bw) : 1u;
  /* Only use the row predictor where the row actually meets the 8-search
   * break-even; larger blocks keep the normal predictor (and are not batched). */
  if (avm_field_rowb_on() && rowb_batch >= 8) {
    FULLPEL_MV rowb_mv;
    if (avm_field_rowb_mv(ms_params, &rowb_mv)) {
      rowb_params = *ms_params;
      rowb_params.mv_cost_params.full_ref_mv = rowb_mv;
      ms_params = &rowb_params;
      start_mv = rowb_mv;
      rowb_ok = 1;
    }
  }

  const FULLPEL_MV never = { 0x7fffffff, 0x7fffffff };

  const double t_field0 = avm_field_now_us();
  FULLPEL_MV field_mv;
  const int served = avm_field_search(ms_params, start_mv, &field_mv);
  g_field_us_field += avm_field_now_us() - t_field0;
  if (served && avm_field_rowb_on()) {
    const int bw = block_size_wide[ms_params->bsize];
    const unsigned batch = bw > 0 ? (unsigned)(128 / bw) : 1u;
    if (rowb_ok) {
      g_rowb_used++;
      g_rowb_batch_sum += batch ? batch : 1u;
      if (batch >= 8) g_rowb_big++;
    } else {
      g_rowb_fallback++;
    }
  }

  FULLPEL_MV start_a = start_mv;
  clamp_fullmv(&start_a, &ms_params->mv_limits);

  const int run_b =
      served && (field_mv.row != start_a.row || field_mv.col != start_a.col);
  const int batched = run_b && avm_tail_batch_eligible(ms_params);

  int num_a = 0, num_b = 0, cost_a = 0, cost_b = 0;
  FULLPEL_MV best_a = start_a, best_b = field_mv;
  FULLPEL_MV second_a = never, second_b = never;

  if (batched) {
    const struct buf_2d *const src = ms_params->ms_buffers.src;
    const struct buf_2d *const ref = ms_params->ms_buffers.ref;
    avm_tail_state st[2];
    memset(st, 0, sizeof(st));
    FULLPEL_MV start_b = field_mv;
    clamp_fullmv(&start_b, &ms_params->mv_limits);
    st[0].best_mv = start_a;
    st[1].best_mv = start_b;
    st[0].best_address = get_buf_from_fullmv(ref, &start_a);
    st[1].best_address = get_buf_from_fullmv(ref, &start_b);
    st[0].bestsad =
        ms_params->sdf(src->buf, src->stride, st[0].best_address, ref->stride) +
        mvsad_err_cost(st[0].best_mv, &ms_params->mv_cost_params);
    st[1].bestsad =
        ms_params->sdf(src->buf, src->stride, st[1].best_address, ref->stride) +
        mvsad_err_cost(st[1].best_mv, &ms_params->mv_cost_params);
    st[0].second_best = &second_a;
    st[1].second_best = &second_b;
    const double tb0 = avm_field_now_us();
    avm_tail_batch(st, 2, ms_params, search_step);
    g_field_us_tail += avm_field_now_us() - tb0;
    cost_a = (int)st[0].bestsad;
    best_a = st[0].best_mv;
    num_a = st[0].num00;
    cost_b = (int)st[1].bestsad;
    best_b = st[1].best_mv;
    num_b = st[1].num00;
    g_field_b_run++;
    g_field_batch_n++;
  } else {
    /* Tail A: the baseline search, always. */
    const double t_a0 = avm_field_now_us();
    cost_a = diamond_tail(start_mv, ms_params, search_step, &num_a, &best_a,
                          &second_a);
    g_field_us_tail += avm_field_now_us() - t_a0;
    if (run_b) {
      g_field_b_run++;
      const double t_b0 = avm_field_now_us();
      cost_b = diamond_tail(field_mv, ms_params, search_step, &num_b, &best_b,
                            &second_b);
      g_field_us_tail += avm_field_now_us() - t_b0;
    }
  }
  if (served && !run_b) g_field_b_same++;

  int use_b = 0;
  if (run_b && cost_b < cost_a) {
    const int margin = avm_field_margin();
    const int margin_sad = avm_field_margin_sad();
    if (margin_sad > 0) {
      const int spb = ms_params->mv_cost_params.mv_costs
                          ? ms_params->mv_cost_params.mv_costs->sadperbit
                          : 0;
      use_b =
          (long long)cost_b + (long long)margin_sad * spb < (long long)cost_a;
    } else {
      /* margin=0 is the phase-1d rule; ties keep Tail A. */
      use_b =
          (long long)cost_b * 100 < (long long)cost_a * (100 - margin);
    }
  }
  if (use_b) {
    g_field_b_chosen++;
    g_field_saved += (unsigned long long)(cost_a - cost_b);
  }

  if (use_b) {
    *num00 = num_b;
    *best_mv = best_b;
    if (second_best_mv && second_b.row != never.row)
      *second_best_mv = second_b;
    return cost_b;
  }
  *num00 = num_a;
  *best_mv = best_a;
  if (second_best_mv && second_a.row != never.row)
    *second_best_mv = second_a;
  return cost_a;
}

#if defined(AVM_GPU_HOOKS)
/* AV2_GPU_QUEUE_PROF: the CPU search's own cost, which is what the queue has to
 * beat. Only timed in a run where the queue is off, so the number is not
 * inflated by the queue path it is being compared with. */
static int diamond_search_sad(FULLPEL_MV start_mv,
                              const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                              const int search_step, int *num00,
                              FULLPEL_MV *best_mv, FULLPEL_MV *second_best_mv) {
  if (!gpu_prof_on() || gpu_queue_on())
    return diamond_search_sad_impl(start_mv, ms_params, search_step, num00,
                                   best_mv, second_best_mv);
  const double t0 = gpu_prof_now();
  const int rc = diamond_search_sad_impl(start_mv, ms_params, search_step,
                                        num00, best_mv, second_best_mv);
  g_prof.cpu += gpu_prof_now() - t0;
  g_prof.cpu_n++;
  return rc;
}
#endif

/* do_refine: If last step (1-away) of n-step search doesn't pick the center
              point as the best match, we will do a final 1-away diamond
              refining search  */
static int full_pixel_diamond(const FULLPEL_MV start_mv,
                              const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                              const int step_param, int *cost_list,
                              FULLPEL_MV *best_mv, FULLPEL_MV *second_best_mv) {
  const search_site_config *cfg = ms_params->search_sites;
  int thissme, n, num00 = 0;
  int bestsme = diamond_search_sad(start_mv, ms_params, step_param, &n, best_mv,
                                   second_best_mv);

  if (bestsme < INT_MAX) {
    bestsme = get_mvpred_compound_var_cost(ms_params, best_mv);
  }

  // If there won't be more n-step search, check to see if refining search is
  // needed.
  const int further_steps = cfg->num_search_steps - 1 - step_param;
  while (n < further_steps) {
    ++n;

    if (num00) {
      num00--;
    } else {
      // TODO(chiyotsai@google.com): There is another bug here where the second
      // best mv gets incorrectly overwritten. Fix it later.
      FULLPEL_MV tmp_best_mv;
      thissme = diamond_search_sad(start_mv, ms_params, step_param + n, &num00,
                                   &tmp_best_mv, second_best_mv);

      if (thissme < INT_MAX) {
        thissme = get_mvpred_compound_var_cost(ms_params, &tmp_best_mv);
      }

      if (thissme < bestsme) {
        bestsme = thissme;
        *best_mv = tmp_best_mv;
      }
    }
  }

  // Return cost list.
  if (cost_list) {
    if (USE_SAD_COSTLIST) {
      const int costlist_has_sad = 0;
      calc_int_sad_list(*best_mv, ms_params, cost_list, costlist_has_sad);
    } else {
      calc_int_cost_list(*best_mv, ms_params, cost_list);
    }
  }
  return bestsme;
}

// Exhaustive motion search around a given centre position with a given
// step size.
static int exhaustive_mesh_search(FULLPEL_MV start_mv,
                                  const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                                  const int range, const int step,
                                  FULLPEL_MV *best_mv,
                                  FULLPEL_MV *second_best_mv) {
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const int ref_stride = ref->stride;
  unsigned int best_sad = INT_MAX;
  int r, c, i;
  int start_col, end_col, start_row, end_row;
  const int col_step = (step > 1) ? step : 4;

  assert(step >= 1);

  clamp_fullmv(&start_mv, &ms_params->mv_limits);
  *best_mv = start_mv;
  if (ms_params->is_intra_mode && ms_params->cm->features.allow_local_intrabc) {
    const MV sub_mv = { (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(start_mv.row),
                        (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(start_mv.col) };
    if (av2_is_dv_valid(sub_mv, ms_params->cm, ms_params->xd, ms_params->mi_row,
                        ms_params->mi_col, ms_params->bsize,
                        ms_params->mib_size_log2)) {
      best_sad = get_mvpred_sad(
          ms_params, src, get_buf_from_fullmv(ref, &start_mv), ref_stride);
      best_sad += mvsad_err_cost(start_mv, mv_cost_params);

    } else {
      best_sad = INT_MAX;
    }
  } else {
    best_sad = get_mvpred_sad(ms_params, src,
                              get_buf_from_fullmv(ref, &start_mv), ref_stride);
    best_sad += mvsad_err_cost(start_mv, mv_cost_params);
  }

  start_row = AVMMAX(-range, ms_params->mv_limits.row_min - start_mv.row);
  start_col = AVMMAX(-range, ms_params->mv_limits.col_min - start_mv.col);
  end_row = AVMMIN(range, ms_params->mv_limits.row_max - start_mv.row);
  end_col = AVMMIN(range, ms_params->mv_limits.col_max - start_mv.col);

  if (ms_params->is_intra_mode && ms_params->cm->features.allow_local_intrabc) {
    int part_size = 65;
    int part_start_row;
    int part_start_col;
    int part_end_row;
    int part_end_col;
    FULLPEL_MV best_valid_mv = start_mv;
    unsigned int best_valid_sad = best_sad;
    for (part_start_row = start_row; part_start_row <= end_row;
         part_start_row += part_size) {
      part_end_row = AVMMIN(part_start_row + part_size - 1, end_row);
      for (part_start_col = start_col; part_start_col <= end_col;
           part_start_col += part_size) {
        part_end_col = AVMMIN(part_start_col + part_size - 1, end_col);
        for (r = part_start_row; r <= part_end_row; r += step) {
          for (c = part_start_col; c <= part_end_col; c += col_step) {
            // Step > 1 means we are not checking every location in this pass.
            if (step > 1) {
              const FULLPEL_MV mv = { start_mv.row + r, start_mv.col + c };
              unsigned int sad = get_mvpred_sad(
                  ms_params, src, get_buf_from_fullmv(ref, &mv), ref_stride);
              update_mvs_and_sad(sad, &mv, mv_cost_params, &best_sad,
                                 /*raw_best_sad=*/NULL, best_mv,
                                 second_best_mv);
            } else {
              // 4 sads in a single call if we are checking every location
              if (c + 3 <= part_end_col) {
                unsigned int sads[4];
                const uint16_t *addrs[4];
                for (i = 0; i < 4; ++i) {
                  const FULLPEL_MV mv = { start_mv.row + r,
                                          start_mv.col + c + i };
                  addrs[i] = get_buf_from_fullmv(ref, &mv);
                }

                ms_params->sdx4df(src->buf, src->stride, addrs, ref_stride,
                                  sads);

                for (i = 0; i < 4; ++i) {
                  if (sads[i] < best_sad) {
                    const FULLPEL_MV mv = { start_mv.row + r,
                                            start_mv.col + c + i };
                    update_mvs_and_sad(sads[i], &mv, mv_cost_params, &best_sad,
                                       /*raw_best_sad=*/NULL, best_mv,
                                       second_best_mv);
                  }
                }
              } else {
                for (i = 0; i < part_end_col - c; ++i) {
                  const FULLPEL_MV mv = { start_mv.row + r,
                                          start_mv.col + c + i };
                  unsigned int sad =
                      get_mvpred_sad(ms_params, src,
                                     get_buf_from_fullmv(ref, &mv), ref_stride);
                  update_mvs_and_sad(sad, &mv, mv_cost_params, &best_sad,
                                     /*raw_best_sad=*/NULL, best_mv,
                                     second_best_mv);
                }
              }
            }
          }
        }

        // stores the best valid mv
        if (best_valid_mv.row != best_mv->row ||
            best_valid_mv.col != best_mv->col) {
          const MV sub_mv = { (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(best_mv->row),
                              (MV_COMP_DATA_TYPE)GET_MV_SUBPEL(best_mv->col) };
          if (av2_is_dv_valid(sub_mv, ms_params->cm, ms_params->xd,
                              ms_params->mi_row, ms_params->mi_col,
                              ms_params->bsize, ms_params->mib_size_log2)) {
            best_valid_mv = *best_mv;
            best_valid_sad = best_sad;
          }
        }
        *best_mv = best_valid_mv;
        best_sad = best_valid_sad;
      }
    }
    return best_sad;
  }

  for (r = start_row; r <= end_row; r += step) {
    for (c = start_col; c <= end_col; c += col_step) {
      // Step > 1 means we are not checking every location in this pass.
      if (step > 1) {
        const FULLPEL_MV mv = { start_mv.row + r, start_mv.col + c };
        unsigned int sad = get_mvpred_sad(
            ms_params, src, get_buf_from_fullmv(ref, &mv), ref_stride);
        update_mvs_and_sad(sad, &mv, mv_cost_params, &best_sad,
                           /*raw_best_sad=*/NULL, best_mv, second_best_mv);
      } else {
        // 4 sads in a single call if we are checking every location
        if (c + 3 <= end_col) {
          unsigned int sads[4];
          const uint16_t *addrs[4];
          for (i = 0; i < 4; ++i) {
            const FULLPEL_MV mv = { start_mv.row + r, start_mv.col + c + i };
            addrs[i] = get_buf_from_fullmv(ref, &mv);
          }

          ms_params->sdx4df(src->buf, src->stride, addrs, ref_stride, sads);

          for (i = 0; i < 4; ++i) {
            if (sads[i] < best_sad) {
              const FULLPEL_MV mv = { start_mv.row + r, start_mv.col + c + i };
              update_mvs_and_sad(sads[i], &mv, mv_cost_params, &best_sad,
                                 /*raw_best_sad=*/NULL, best_mv,
                                 second_best_mv);
            }
          }
        } else {
          for (i = 0; i < end_col - c; ++i) {
            const FULLPEL_MV mv = { start_mv.row + r, start_mv.col + c + i };
            unsigned int sad = get_mvpred_sad(
                ms_params, src, get_buf_from_fullmv(ref, &mv), ref_stride);
            update_mvs_and_sad(sad, &mv, mv_cost_params, &best_sad,
                               /*raw_best_sad=*/NULL, best_mv, second_best_mv);
          }
        }
      }
    }
  }

  return best_sad;
}

// Runs an limited range exhaustive mesh search using a pattern set
// according to the encode speed profile.
static int full_pixel_exhaustive(const FULLPEL_MV start_mv,
                                 const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                                 const struct MESH_PATTERN *const mesh_patterns,
                                 int *cost_list, FULLPEL_MV *best_mv,
                                 FULLPEL_MV *second_best_mv) {
  const int kMinRange = 7;
  const int kMaxRange = 256;
  const int kMinInterval = 1;

  int bestsme;
  int i;
  int interval = mesh_patterns[0].interval;
  int range = mesh_patterns[0].range;
  int baseline_interval_divisor;

  *best_mv = start_mv;

  // Trap illegal values for interval and range for this function.
  if ((range < kMinRange) || (range > kMaxRange) || (interval < kMinInterval) ||
      (interval > range))
    return INT_MAX;

  baseline_interval_divisor = range / interval;

  // Check size of proposed first range against magnitude of the centre
  // value used as a starting point.
  range = AVMMAX(range, (5 * AVMMAX(abs(best_mv->row), abs(best_mv->col))) / 4);
  range = AVMMIN(range, kMaxRange);
  interval = AVMMAX(interval, range / baseline_interval_divisor);
  // Use a small search step/interval for certain kind of clips.
  // For example, screen content clips with a lot of texts.
  // Large interval could lead to a false matching position, and it can't find
  // the best global candidate in following iterations due to reduced search
  // range. The solution here is to use a small search iterval in the beginning
  // and thus reduces the chance of missing the best candidate.
  if (ms_params->fine_search_interval) {
    interval = AVMMIN(interval, 4);
  }

  // initial search
  bestsme = exhaustive_mesh_search(*best_mv, ms_params, range, interval,
                                   best_mv, second_best_mv);

  if ((interval > kMinInterval) && (range > kMinRange)) {
    // Progressive searches with range and step size decreasing each time
    // till we reach a step size of 1. Then break out.
    for (i = 1; i < MAX_MESH_STEP; ++i) {
      // First pass with coarser step and longer range
      bestsme = exhaustive_mesh_search(
          *best_mv, ms_params, mesh_patterns[i].range,
          mesh_patterns[i].interval, best_mv, second_best_mv);

      if (mesh_patterns[i].interval == 1) break;
    }
  }

  if (bestsme < INT_MAX) {
    bestsme = get_mvpred_var_cost(ms_params, best_mv);
  }

  // Return cost list.
  if (cost_list) {
    if (USE_SAD_COSTLIST) {
      const int costlist_has_sad = 0;
      calc_int_sad_list(*best_mv, ms_params, cost_list, costlist_has_sad);
    } else {
      calc_int_cost_list(*best_mv, ms_params, cost_list);
    }
  }
  return bestsme;
}

// This function is called when we do joint motion search in comp_inter_inter
// mode, or when searching for one component of an ext-inter compound mode.
int av2_refining_search_8p_c(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                             const FULLPEL_MV start_mv, FULLPEL_MV *best_mv) {
  static const search_neighbors neighbors[8] = {
    { { -1, 0 }, -1 * SEARCH_GRID_STRIDE_8P + 0 },
    { { 0, -1 }, 0 * SEARCH_GRID_STRIDE_8P - 1 },
    { { 0, 1 }, 0 * SEARCH_GRID_STRIDE_8P + 1 },
    { { 1, 0 }, 1 * SEARCH_GRID_STRIDE_8P + 0 },
    { { -1, -1 }, -1 * SEARCH_GRID_STRIDE_8P - 1 },
    { { 1, -1 }, 1 * SEARCH_GRID_STRIDE_8P - 1 },
    { { -1, 1 }, -1 * SEARCH_GRID_STRIDE_8P + 1 },
    { { 1, 1 }, 1 * SEARCH_GRID_STRIDE_8P + 1 }
  };

  uint8_t do_refine_search_grid[SEARCH_GRID_STRIDE_8P *
                                SEARCH_GRID_STRIDE_8P] = { 0 };
  int grid_center = SEARCH_GRID_CENTER_8P;
  int grid_coord = grid_center;

  assert(ms_params->mv_cost_params.pb_mv_precision >= MV_PRECISION_ONE_PEL);

  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const FullMvLimits *mv_limits = &ms_params->mv_limits;
  const MSBuffers *ms_buffers = &ms_params->ms_buffers;
  const struct buf_2d *src = ms_buffers->src;
  const struct buf_2d *ref = ms_buffers->ref;
  const int ref_stride = ref->stride;

  *best_mv = start_mv;
  clamp_fullmv(best_mv, mv_limits);

  unsigned int best_sad = get_mvpred_compound_sad(
      ms_params, src, get_buf_from_fullmv(ref, best_mv), ref_stride);
  best_sad += mvsad_err_cost(*best_mv, mv_cost_params);

  do_refine_search_grid[grid_coord] = 1;

  for (int i = 0; i < SEARCH_RANGE_8P; ++i) {
    int best_site = -1;

    for (int j = 0; j < 8; ++j) {
      grid_coord = grid_center + neighbors[j].coord_offset;
      if (do_refine_search_grid[grid_coord] == 1) {
        continue;
      }
      const FULLPEL_MV mv = { best_mv->row + neighbors[j].coord.row,
                              best_mv->col + neighbors[j].coord.col };

      do_refine_search_grid[grid_coord] = 1;
      if (av2_is_fullmv_in_range(mv_limits, mv,
                                 ms_params->mv_cost_params.pb_mv_precision)) {
        unsigned int sad;
        sad = get_mvpred_compound_sad(
            ms_params, src, get_buf_from_fullmv(ref, &mv), ref_stride);
        if (sad < best_sad) {
          sad += mvsad_err_cost(mv, mv_cost_params);

          if (sad < best_sad) {
            best_sad = sad;
            best_site = j;
          }
        }
      }
    }

    if (best_site == -1) {
      break;
    } else {
      best_mv->row += neighbors[best_site].coord.row;
      best_mv->col += neighbors[best_site].coord.col;
      grid_center += neighbors[best_site].coord_offset;
    }
  }
  return best_sad;
}

// This function is called when precision of motion vector is lower than inter
// pel. This function is called when we do joint motion search in
// comp_inter_inter mode, or when searching for one component of an ext-inter
// compound mode.
int av2_refining_search_8p_c_low_precision(
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params, const FULLPEL_MV start_mv,
    FULLPEL_MV *best_mv, int fast_mv_refinement) {
  assert(ms_params->mv_cost_params.pb_mv_precision < MV_PRECISION_ONE_PEL);
  const int search_range =
      1 << (MV_PRECISION_ONE_PEL - ms_params->mv_cost_params.pb_mv_precision);
  const int search_grid_stride = (2 * search_range + 1);
  const search_neighbors neighbors[8] = {
    { { -search_range, 0 }, -search_range * search_grid_stride + 0 },
    { { 0, -search_range }, 0 * search_grid_stride - search_range },
    { { 0, search_range }, 0 * search_grid_stride + search_range },
    { { search_range, 0 }, search_range * search_grid_stride + 0 },
    { { -search_range, -search_range },
      -search_range * search_grid_stride - search_range },
    { { search_range, -search_range },
      search_range * search_grid_stride - search_range },
    { { -search_range, search_range },
      -search_range * search_grid_stride + search_range },
    { { search_range, search_range },
      search_range * search_grid_stride + search_range }
  };

  const int num_of_search_steps = fast_mv_refinement ? 1 : 3;

  assert(ms_params->mv_cost_params.pb_mv_precision < MV_PRECISION_ONE_PEL);
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const FullMvLimits *mv_limits = &ms_params->mv_limits;
  const MSBuffers *ms_buffers = &ms_params->ms_buffers;
  const struct buf_2d *src = ms_buffers->src;
  const struct buf_2d *ref = ms_buffers->ref;
  const int ref_stride = ref->stride;

  *best_mv = start_mv;
  clamp_fullmv(best_mv, mv_limits);

  unsigned int best_sad = get_mvpred_compound_sad(
      ms_params, src, get_buf_from_fullmv(ref, best_mv), ref_stride);
  best_sad += mvsad_err_cost(*best_mv, mv_cost_params);

  for (int step = 0; step < num_of_search_steps; step++) {
    int best_site = -1;
    // TODO(Mohammed): remove retundant search points to reduce complexity
    for (int j = 0; j < 8; ++j) {
      const FULLPEL_MV mv = { best_mv->row + neighbors[j].coord.row,
                              best_mv->col + neighbors[j].coord.col };

      if (av2_is_fullmv_in_range(mv_limits, mv,
                                 ms_params->mv_cost_params.pb_mv_precision)) {
        unsigned int sad;
        sad = get_mvpred_compound_sad(
            ms_params, src, get_buf_from_fullmv(ref, &mv), ref_stride);
        if (sad < best_sad) {
          sad += mvsad_err_cost(mv, mv_cost_params);
          if (sad < best_sad) {
            best_sad = sad;
            best_site = j;
          }
        }
      }
    }

    if (best_site == -1) {
      break;
    } else {
      best_mv->row += neighbors[best_site].coord.row;
      best_mv->col += neighbors[best_site].coord.col;
    }
  }

  return best_sad;
}

int av2_full_pixel_search(const FULLPEL_MV start_mv,
                          const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                          const int step_param, int *cost_list,
                          FULLPEL_MV *best_mv, FULLPEL_MV *second_best_mv) {
  const BLOCK_SIZE bsize = ms_params->bsize;
  const SEARCH_METHODS search_method = ms_params->search_method;

  const int is_intra_mode = ms_params->is_intra_mode;
  int run_mesh_search = ms_params->run_mesh_search;

  assert(is_this_mv_precision_compliant(
      get_mv_from_fullmv(&start_mv),
      ms_params->mv_cost_params.pb_mv_precision));

  int var = 0;
  MARK_MV_INVALID(best_mv);
  if (second_best_mv) {
    MARK_MV_INVALID(second_best_mv);
  }

  assert(ms_params->ms_buffers.second_pred == NULL &&
         ms_params->ms_buffers.mask == NULL &&
         "av2_full_pixel_search does not support compound pred");

  if (cost_list) {
    cost_list[0] = INT_MAX;
    cost_list[1] = INT_MAX;
    cost_list[2] = INT_MAX;
    cost_list[3] = INT_MAX;
    cost_list[4] = INT_MAX;
  }

  switch (search_method) {
    case FAST_BIGDIA:
      var = fast_bigdia_search(start_mv, ms_params, step_param, 0, cost_list,
                               best_mv);
      break;
    case FAST_DIAMOND:
      var = fast_dia_search(start_mv, ms_params, step_param, 0, cost_list,
                            best_mv);
      break;
    case FAST_HEX:
      var = fast_hex_search(start_mv, ms_params, step_param, 0, cost_list,
                            best_mv);
      break;
    case HEX:
      var = hex_search(start_mv, ms_params, step_param, 1, cost_list, best_mv);
      break;
    case SQUARE:
      var =
          square_search(start_mv, ms_params, step_param, 1, cost_list, best_mv);
      break;
    case BIGDIA:
      var =
          bigdia_search(start_mv, ms_params, step_param, 1, cost_list, best_mv);
      break;
    case NSTEP:
    case DIAMOND:
      var = full_pixel_diamond(start_mv, ms_params, step_param, cost_list,
                               best_mv, second_best_mv);
      break;
    default: assert(0 && "Invalid search method.");
  }
#if CONFIG_DEBUG
  if (best_mv) {
    assert(is_this_mv_precision_compliant(
        get_mv_from_fullmv(best_mv),
        ms_params->mv_cost_params.pb_mv_precision));
  }
  if (second_best_mv) {
    assert(is_this_mv_precision_compliant(
        get_mv_from_fullmv(second_best_mv),
        ms_params->mv_cost_params.pb_mv_precision));
  }
  assert((!(ms_params->mv_cost_params.pb_mv_precision < MV_PRECISION_ONE_PEL &&
            search_method != NSTEP && search_method != DIAMOND)));
#endif

  // Should we allow a follow on exhaustive search?
  if (!run_mesh_search && search_method == NSTEP) {
    int exhaustive_thr = ms_params->force_mesh_thresh;
    const int right_shift =
        10 - (mi_size_wide_log2[bsize] + mi_size_high_log2[bsize]);
    if (right_shift >= 0) {
      exhaustive_thr >>= right_shift;
    } else {
      exhaustive_thr <<= (-right_shift);
    }
    // Threshold variance for an exhaustive full search.
    if (var > exhaustive_thr) run_mesh_search = 1;
  }

  // TODO(yunqing): the following is used to reduce mesh search in temporal
  // filtering. Can extend it to intrabc.
  if (!is_intra_mode && ms_params->prune_mesh_search) {
    const int full_pel_mv_diff = AVMMAX(abs(start_mv.row - best_mv->row),
                                        abs(start_mv.col - best_mv->col));
    if (full_pel_mv_diff <= 4) {
      run_mesh_search = 0;
    }
  }

  if ((ms_params->sdf != ms_params->vfp->sdf) &&
      (ms_params->mv_cost_params.pb_mv_precision >= MV_PRECISION_ONE_PEL)) {
    // If we are skipping rows when we perform the motion search, we need to
    // check the quality of skipping. If it's bad, then we run mesh search with
    // skip row features off.
    // TODO(chiyotsai@google.com): Handle the case where we have a vertical
    // offset of 1 before we hit this statement to avoid having to redo
    // motion search.
    const struct buf_2d *src = ms_params->ms_buffers.src;
    const struct buf_2d *ref = ms_params->ms_buffers.ref;
    const int src_stride = src->stride;
    const int ref_stride = ref->stride;

    const uint16_t *src_address = src->buf;
    const uint16_t *best_address = get_buf_from_fullmv(ref, best_mv);
    const int sad =
        ms_params->vfp->sdf(src_address, src_stride, best_address, ref_stride);
    const int skip_sad =
        ms_params->vfp->sdsf(src_address, src_stride, best_address, ref_stride);
    // We will keep the result of skipping rows if it's good enough. Here, good
    // enough means the error is less than 1 per pixel.
    const int kSADThresh =
        1 << (mi_size_wide_log2[bsize] + mi_size_high_log2[bsize]);
    if (sad > kSADThresh && abs(skip_sad - sad) * 10 >= AVMMAX(sad, 1) * 9) {
      // There is a large discrepancy between skipping and not skipping, so we
      // need to redo the motion search.
      FULLPEL_MOTION_SEARCH_PARAMS new_ms_params = *ms_params;
      new_ms_params.sdf = new_ms_params.vfp->sdf;
      new_ms_params.sdx4df = new_ms_params.vfp->sdx4df;

      return av2_full_pixel_search(start_mv, &new_ms_params, step_param,
                                   cost_list, best_mv, second_best_mv);
    }
  }

  if (run_mesh_search &&
      (ms_params->mv_cost_params.pb_mv_precision >= MV_PRECISION_ONE_PEL)) {
    int var_ex;
    FULLPEL_MV tmp_mv_ex;
    // Pick the mesh pattern for exhaustive search based on the toolset (intraBC
    // or non-intraBC)
    // TODO(chiyotsai@google.com):  There is a bug here where the second best mv
    // gets overwritten without actually comparing the rdcost.
    const MESH_PATTERN *const mesh_patterns =
        ms_params->mesh_patterns[is_intra_mode];
    // TODO(chiyotsai@google.com): the second best mv is not set correctly by
    // full_pixel_exhaustive, which can incorrectly override it.
    var_ex = full_pixel_exhaustive(*best_mv, ms_params, mesh_patterns,
                                   cost_list, &tmp_mv_ex, second_best_mv);
    assert(is_this_mv_precision_compliant(
        get_mv_from_fullmv(&tmp_mv_ex),
        ms_params->mv_cost_params.pb_mv_precision));

    if (var_ex < var) {
      var = var_ex;
      *best_mv = tmp_mv_ex;
    }
  }

  return var;
}

// Get the cost for compound weighted prediction
int av2_get_cwp_idx_cost(int8_t cwp_idx, const AV2_COMMON *const cm,
                         const MACROBLOCK *x) {
  assert(cwp_idx >= CWP_MIN && cwp_idx <= CWP_MAX);
  const MACROBLOCKD *xd = &x->e_mbd;
  MB_MODE_INFO *mi = xd->mi[0];
  int cost = 0;
  int bit_cnt = 0;
  const int ctx = 0;

  const int8_t final_idx = get_cwp_coding_idx(cwp_idx, 1, cm, mi);
  for (int idx = 0; idx < MAX_CWP_NUM - 1; ++idx) {
    cost += x->mode_costs.cwp_idx_cost[ctx][bit_cnt][final_idx != idx];
    if (final_idx == idx) return cost;
    ++bit_cnt;
  }
  return cost;
}

void av2_init_ref_mv(MV_COST_PARAMS *mv_cost_params, const MV *ref_mv) {
  mv_cost_params->ref_mv = ref_mv;
  mv_cost_params->full_ref_mv = get_fullmv_from_mv(ref_mv);
}

void get_default_ref_bv(int_mv *cur_ref_bv,
                        const FULLPEL_MOTION_SEARCH_PARAMS *fullms_params) {
  if (cur_ref_bv->as_int == 0 || cur_ref_bv->as_int == INVALID_MV) {
    cur_ref_bv->as_int = 0;
  }
  if (cur_ref_bv->as_int == 0) {
    const TileInfo *const tile = &fullms_params->xd->tile;
    const AV2_COMMON *cm = fullms_params->cm;
    const int mi_row = fullms_params->mi_row;
    av2_find_ref_dv(cur_ref_bv, tile, cm->mib_size, mi_row);
  }
  is_this_mv_precision_compliant(cur_ref_bv->as_mv,
                                 fullms_params->mv_cost_params.pb_mv_precision);
}

int av2_get_intrabc_drl_idx_cost(int max_ref_bv_num, int intrabc_drl_idx) {
  assert(intrabc_drl_idx < max_ref_bv_num);
  int cost = 0;
  for (int idx = 0; idx < max_ref_bv_num - 1; ++idx) {
    cost += av2_cost_literal(1);
    if (intrabc_drl_idx == idx) return cost;
  }
  return cost;
}

int av2_get_ref_bv_rate_cost(int intrabc_mode, int intrabc_drl_idx,
                             int max_bvp_drl_bits, MACROBLOCK *x,
                             int errorperbit, int ref_bv_cnt) {
  (void)ref_bv_cnt;
  int ref_bv_cost = 0;
  ref_bv_cost += x->mode_costs.intrabc_mode_cost[intrabc_mode];
  ref_bv_cost +=
      av2_get_intrabc_drl_idx_cost(max_bvp_drl_bits + 1, intrabc_drl_idx);
  ref_bv_cost = (int)ROUND_POWER_OF_TWO_64(
      (int64_t)ref_bv_cost * errorperbit,
      RDDIV_BITS + AV2_PROB_COST_SHIFT - RD_EPB_SHIFT + 4);

  return ref_bv_cost;
}

int av2_pick_ref_bv(FULLPEL_MV *best_full_mv, int max_bvp_drl_bits,
                    const FULLPEL_MOTION_SEARCH_PARAMS *fullms_params) {
  MACROBLOCK *x = fullms_params->x;
  const MACROBLOCKD *const xd = fullms_params->xd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  int ref_bv_cnt = fullms_params->ref_bv_cnt;
  int cur_intrabc_drl_idx = 0;
  int_mv cur_ref_bv;
  cur_ref_bv.as_int = 0;
  int cur_ref_bv_cost = INT_MAX;
  MV best_mv = get_mv_from_fullmv(best_full_mv);
  int best_ref_bv_cost = INT_MAX;
  FULLPEL_MOTION_SEARCH_PARAMS ref_bv_ms_params = *fullms_params;

  for (cur_intrabc_drl_idx = 0; cur_intrabc_drl_idx < ref_bv_cnt;
       cur_intrabc_drl_idx++) {
    if (cur_intrabc_drl_idx > max_bvp_drl_bits) break;
    cur_ref_bv = xd->ref_mv_stack[INTRA_FRAME][cur_intrabc_drl_idx].this_mv;
    get_default_ref_bv(&cur_ref_bv, fullms_params);

    ref_bv_ms_params.mv_limits = fullms_params->mv_limits;
    av2_init_ref_mv(&ref_bv_ms_params.mv_cost_params, &cur_ref_bv.as_mv);

    // ref_mv value is changed. mv_limits need to recalculate
    av2_set_mv_search_range(&ref_bv_ms_params.mv_limits, &cur_ref_bv.as_mv,
                            mbmi->pb_mv_precision);
    if (!av2_is_fullmv_in_range(&ref_bv_ms_params.mv_limits, *best_full_mv,
                                mbmi->pb_mv_precision))
      continue;

    cur_ref_bv_cost =
        av2_get_ref_bv_rate_cost(
            0, cur_intrabc_drl_idx, max_bvp_drl_bits, x,
            ref_bv_ms_params.mv_cost_params.mv_costs->errorperbit, ref_bv_cnt) +
        av2_get_mv_err_cost(&best_mv, &ref_bv_ms_params.mv_cost_params);

    if (cur_ref_bv_cost < best_ref_bv_cost) {
      best_ref_bv_cost = cur_ref_bv_cost;
      mbmi->intrabc_mode = 0;
      mbmi->intrabc_drl_idx = cur_intrabc_drl_idx;
      mbmi->ref_bv = cur_ref_bv;
    }
  }

  if (best_ref_bv_cost != INT_MAX) {
    assert(mbmi->intrabc_drl_idx >= 0);
    return best_ref_bv_cost;
  }
  return INT_MAX;
}

int av2_intrabc_hash_search(const AV2_COMP *cpi, const MACROBLOCKD *xd,
                            const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                            IntraBCHashInfo *intrabc_hash_info,
                            FULLPEL_MV *best_mv) {
  if (!av2_use_hash_me(cpi)) return INT_MAX;

  const BLOCK_SIZE bsize = ms_params->bsize;
  const int block_width = block_size_wide[bsize];
  const int block_height = block_size_high[bsize];

  if (block_width != block_height) return INT_MAX;

  const FullMvLimits *mv_limits = &ms_params->mv_limits;
  const MSBuffers *ms_buffer = &ms_params->ms_buffers;

  const uint16_t *src = ms_buffer->src->buf;
  const int src_stride = ms_buffer->src->stride;

  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;
  const int x_pos = mi_col * MI_SIZE;
  const int y_pos = mi_row * MI_SIZE;

  uint32_t hash_value1, hash_value2;
  int best_hash_cost = INT_MAX;
  int best_intrabc_mode = 0;
  int best_intrabc_drl_idx = 0;
  int_mv best_ref_bv;
  best_ref_bv.as_mv = *ms_params->mv_cost_params.ref_mv;
  MB_MODE_INFO *mbmi = xd->mi[0];

  // for the hashMap
  hash_table *ref_frame_hash = &intrabc_hash_info->intrabc_hash_table;

  av2_get_block_hash_value(intrabc_hash_info, src, src_stride, block_width,
                           &hash_value1, &hash_value2);

  const int count = av2_hash_table_count(ref_frame_hash, hash_value1);
  if (count <= 1) {
    return INT_MAX;
  }

  Iterator iterator = av2_hash_get_first_iterator(ref_frame_hash, hash_value1);
  for (int i = 0; i < count; i++, avm_iterator_increment(&iterator)) {
    block_hash ref_block_hash = *(block_hash *)(avm_iterator_get(&iterator));
    if (hash_value2 == ref_block_hash.hash_value2) {
      // Make sure the prediction is from valid area.
      const MV dv = { GET_MV_SUBPEL(ref_block_hash.y - y_pos),
                      GET_MV_SUBPEL(ref_block_hash.x - x_pos) };
      if (!av2_is_dv_valid(dv, &cpi->common, xd, mi_row, mi_col, bsize,
                           cpi->common.mib_size_log2))
        continue;

      FULLPEL_MV hash_mv;
      hash_mv.col = ref_block_hash.x - x_pos;
      hash_mv.row = ref_block_hash.y - y_pos;
      if (!av2_is_fullmv_in_range(mv_limits, hash_mv,
                                  ms_params->mv_cost_params.pb_mv_precision))
        continue;
      int refCost = get_mvpred_var_cost(ms_params, &hash_mv);
      int cur_intrabc_mode = 0;
      int cur_intrabc_drl_idx = 0;
      int_mv cur_ref_bv;
      cur_ref_bv.as_mv = *(ms_params->mv_cost_params.ref_mv);
      int_mv cur_bv;
      cur_bv.as_mv = get_mv_from_fullmv(&hash_mv);

      int cur_dist = refCost - av2_get_mv_err_cost(&cur_bv.as_mv,
                                                   &ms_params->mv_cost_params);
      int cur_rate = av2_pick_ref_bv(
          &hash_mv, cpi->common.features.max_bvp_drl_bits, ms_params);
      if (cur_rate != INT_MAX) {
        cur_ref_bv.as_mv = mbmi->ref_bv.as_mv;
        cur_intrabc_drl_idx = mbmi->intrabc_drl_idx;
        cur_intrabc_mode = mbmi->intrabc_mode;
        assert(cur_intrabc_mode == 0);
        refCost = cur_dist + cur_rate;
      }
      if (refCost < best_hash_cost) {
        best_hash_cost = refCost;
        *best_mv = hash_mv;
        best_intrabc_mode = cur_intrabc_mode;
        best_intrabc_drl_idx = cur_intrabc_drl_idx;
        best_ref_bv = cur_ref_bv;
      }
    }
  }
  mbmi->ref_bv = best_ref_bv;
  mbmi->intrabc_drl_idx = best_intrabc_drl_idx;
  mbmi->intrabc_mode = best_intrabc_mode;
  return best_hash_cost;
}

// =============================================================================
//  Subpixel Motion Search: Translational
// =============================================================================
#define INIT_SUBPEL_STEP_SIZE (4)
/*
 * To avoid the penalty for crossing cache-line read, preload the reference
 * area in a small buffer, which is aligned to make sure there won't be crossing
 * cache-line read while reading from this buffer. This reduced the cpu
 * cycles spent on reading ref data in sub-pixel filter functions.
 * TODO: Currently, since sub-pixel search range here is -3 ~ 3, copy 22 rows x
 * 32 cols area that is enough for 16x16 macroblock. Later, for SPLITMV, we
 * could reduce the area.
 */

// Returns the subpel offset used by various subpel variance functions [m]sv[a]f
static INLINE int get_subpel_part(int x) { return x & 7; }

// Gets the address of the ref buffer at subpel location (r, c), rounded to the
// nearest fullpel precision toward - \infty

static INLINE const uint16_t *get_buf_from_mv(const struct buf_2d *buf,
                                              const MV mv) {
  const int offset = (mv.row >> 3) * buf->stride + (mv.col >> 3);
  return &buf->buf[offset];
}

// Estimates the variance of prediction residue using bilinear filter for fast
// search.
static INLINE int estimated_pref_error(
    const MV *this_mv, const SUBPEL_SEARCH_VAR_PARAMS *var_params,
    unsigned int *sse) {
  const avm_variance_fn_ptr_t *vfp = var_params->vfp;

  const MSBuffers *ms_buffers = &var_params->ms_buffers;
  const uint16_t *src = ms_buffers->src->buf;
  const uint16_t *ref = get_buf_from_mv(ms_buffers->ref, *this_mv);
  const int src_stride = ms_buffers->src->stride;
  const int ref_stride = ms_buffers->ref->stride;
  const uint16_t *second_pred = ms_buffers->second_pred;
  const uint8_t *mask = ms_buffers->mask;
  const int mask_stride = ms_buffers->mask_stride;
  const int invert_mask = ms_buffers->inv_mask;

  const int subpel_x_q3 = get_subpel_part(this_mv->col);
  const int subpel_y_q3 = get_subpel_part(this_mv->row);

  if (second_pred == NULL) {
    return vfp->svf(ref, ref_stride, subpel_x_q3, subpel_y_q3, src, src_stride,
                    sse);
  } else if (mask) {
    return vfp->msvf(ref, ref_stride, subpel_x_q3, subpel_y_q3, src, src_stride,
                     second_pred, mask, mask_stride, invert_mask, sse);
  } else {
    return vfp->svaf(ref, ref_stride, subpel_x_q3, subpel_y_q3, src, src_stride,
                     sse, second_pred);
  }
}

// Calculates the variance of prediction residue.
int upsampled_pref_error(MACROBLOCKD *xd, const AV2_COMMON *cm,
                         const MV *this_mv,
                         const SUBPEL_SEARCH_VAR_PARAMS *var_params,
                         unsigned int *sse) {
  const avm_variance_fn_ptr_t *vfp = var_params->vfp;
  const SUBPEL_SEARCH_TYPE subpel_search_type = var_params->subpel_search_type;

  const MSBuffers *ms_buffers = &var_params->ms_buffers;
  const uint16_t *src = ms_buffers->src->buf;
  const uint16_t *ref = get_buf_from_mv(ms_buffers->ref, *this_mv);
  const int src_stride = ms_buffers->src->stride;
  const int ref_stride = ms_buffers->ref->stride;
  uint16_t *pred = xd->tmp_upsample_pred;
  const uint16_t *second_pred = ms_buffers->second_pred;
  const uint8_t *mask = ms_buffers->mask;
  const int mask_stride = ms_buffers->mask_stride;
  const int invert_mask = ms_buffers->inv_mask;
  const int w = var_params->w;
  const int h = var_params->h;

  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;
  const int subpel_x_q3 = get_subpel_part(this_mv->col);
  const int subpel_y_q3 = get_subpel_part(this_mv->row);

  unsigned int besterr;
  const int is_scaled_ref =
      ms_buffers->src->width == ms_buffers->ref->crop_width &&
      ms_buffers->src->height == ms_buffers->ref->crop_height;

  if (second_pred != NULL) {
    if (mask) {
      avm_highbd_comp_mask_upsampled_pred(
          xd, cm, mi_row, mi_col, this_mv, pred, second_pred, w, h, subpel_x_q3,
          subpel_y_q3, ref, ref_stride, mask, mask_stride, invert_mask, xd->bd,
          subpel_search_type, is_scaled_ref);
    } else {
      if (get_cwp_idx(xd->mi[0]) != CWP_EQUAL) {
        CWP_PARAMS cwp_param;
        set_cmp_weight(xd->mi[0], invert_mask, &cwp_param);

        avm_highbd_cwp_upsampled(xd, cm, mi_row, mi_col, this_mv, pred,
                                 second_pred, w, h, subpel_x_q3, subpel_y_q3,
                                 ref, ref_stride, xd->bd, &cwp_param,
                                 subpel_search_type, is_scaled_ref);
      } else

        avm_highbd_comp_avg_upsampled_pred(xd, cm, mi_row, mi_col, this_mv,
                                           pred, second_pred, w, h, subpel_x_q3,
                                           subpel_y_q3, ref, ref_stride, xd->bd,
                                           subpel_search_type, is_scaled_ref);
    }
  } else {
    avm_highbd_upsampled_pred(xd, cm, mi_row, mi_col, this_mv, pred, w, h,
                              subpel_x_q3, subpel_y_q3, ref, ref_stride, xd->bd,
                              subpel_search_type, is_scaled_ref);
  }
  besterr = vfp->vf(pred, w, src, src_stride, sse);

  return besterr;
}

// Estimates whether this_mv is better than best_mv. This function incorporates
// both prediction error and residue into account. It is suffixed "fast" because
// it uses bilinear filter to estimate the prediction.
static INLINE unsigned int check_better_fast(
    MACROBLOCKD *xd, const AV2_COMMON *cm, const MV *this_mv, MV *best_mv,
    const SubpelMvLimits *mv_limits, const SUBPEL_SEARCH_VAR_PARAMS *var_params,
    const MV_COST_PARAMS *mv_cost_params, unsigned int *besterr,
    unsigned int *sse1, int *distortion, int *has_better_mv, int is_scaled) {
  unsigned int cost;
  if (av2_is_subpelmv_in_range(mv_limits, *this_mv)) {
    unsigned int sse;
    int thismse;
    if (is_scaled) {
      thismse = upsampled_pref_error(xd, cm, this_mv, var_params, &sse);
    } else {
      thismse = estimated_pref_error(this_mv, var_params, &sse);
    }
    cost = mv_err_cost(*this_mv, mv_cost_params);
    cost += thismse;

    if (cost < *besterr) {
      *besterr = cost;
      *best_mv = *this_mv;
      *distortion = thismse;
      *sse1 = sse;
      *has_better_mv |= 1;
    }
  } else {
    cost = INT_MAX;
  }
  return cost;
}

// Checks whether this_mv is better than best_mv. This function incorporates
// both prediction error and residue into account.
static AVM_FORCE_INLINE unsigned int check_better(
    MACROBLOCKD *xd, const AV2_COMMON *cm, const MV *this_mv, MV *best_mv,
    const SubpelMvLimits *mv_limits, const SUBPEL_SEARCH_VAR_PARAMS *var_params,
    const MV_COST_PARAMS *mv_cost_params, unsigned int *besterr,
    unsigned int *sse1, int *distortion, int *is_better) {
  unsigned int cost;
  if (av2_is_subpelmv_in_range(mv_limits, *this_mv)) {
    unsigned int sse;
    int thismse;
    thismse = upsampled_pref_error(xd, cm, this_mv, var_params, &sse);
    cost = mv_err_cost(*this_mv, mv_cost_params);
    cost += thismse;
    if (cost < *besterr) {
      *besterr = cost;
      *best_mv = *this_mv;
      *distortion = thismse;
      *sse1 = sse;
      *is_better |= 1;
    }
  } else {
    cost = INT_MAX;
  }
  return cost;
}

static INLINE MV get_best_diag_step(int step_size, unsigned int left_cost,
                                    unsigned int right_cost,
                                    unsigned int up_cost,
                                    unsigned int down_cost) {
  const MV diag_step = { up_cost <= down_cost ? -step_size : step_size,
                         left_cost <= right_cost ? -step_size : step_size };

  return diag_step;
}

// Searches the four cardinal direction for a better mv, then follows up with a
// search in the best quadrant. This uses bilinear filter to speed up the
// calculation.
static AVM_FORCE_INLINE MV first_level_check_fast(
    MACROBLOCKD *xd, const AV2_COMMON *cm, const MV this_mv, MV *best_mv,
    int hstep, const SubpelMvLimits *mv_limits,
    const SUBPEL_SEARCH_VAR_PARAMS *var_params,
    const MV_COST_PARAMS *mv_cost_params, unsigned int *besterr,
    unsigned int *sse1, int *distortion, int is_scaled) {
  // Check the four cardinal directions
  const MV left_mv = { this_mv.row, this_mv.col - hstep };
  int dummy = 0;
  const unsigned int left = check_better_fast(
      xd, cm, &left_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr,
      sse1, distortion, &dummy, is_scaled);

  const MV right_mv = { this_mv.row, this_mv.col + hstep };
  const unsigned int right = check_better_fast(
      xd, cm, &right_mv, best_mv, mv_limits, var_params, mv_cost_params,
      besterr, sse1, distortion, &dummy, is_scaled);

  const MV top_mv = { this_mv.row - hstep, this_mv.col };
  const unsigned int up = check_better_fast(
      xd, cm, &top_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr,
      sse1, distortion, &dummy, is_scaled);

  const MV bottom_mv = { this_mv.row + hstep, this_mv.col };
  const unsigned int down = check_better_fast(
      xd, cm, &bottom_mv, best_mv, mv_limits, var_params, mv_cost_params,
      besterr, sse1, distortion, &dummy, is_scaled);

  const MV diag_step = get_best_diag_step(hstep, left, right, up, down);
  const MV diag_mv = { this_mv.row + diag_step.row,
                       this_mv.col + diag_step.col };

  // Check the diagonal direction with the best mv
  check_better_fast(xd, cm, &diag_mv, best_mv, mv_limits, var_params,
                    mv_cost_params, besterr, sse1, distortion, &dummy,
                    is_scaled);

  return diag_step;
}

// Performs a following up search after first_level_check_fast is called. This
// performs two extra chess pattern searches in the best quadrant.
static AVM_FORCE_INLINE void second_level_check_fast(
    MACROBLOCKD *xd, const AV2_COMMON *cm, const MV this_mv, const MV diag_step,
    MV *best_mv, int hstep, const SubpelMvLimits *mv_limits,
    const SUBPEL_SEARCH_VAR_PARAMS *var_params,
    const MV_COST_PARAMS *mv_cost_params, unsigned int *besterr,
    unsigned int *sse1, int *distortion, int is_scaled) {
  assert(diag_step.row == hstep || diag_step.row == -hstep);
  assert(diag_step.col == hstep || diag_step.col == -hstep);
  const int tr = this_mv.row;
  const int tc = this_mv.col;
  const int br = best_mv->row;
  const int bc = best_mv->col;
  int dummy = 0;
  if (tr != br && tc != bc) {
    assert(diag_step.col == bc - tc);
    assert(diag_step.row == br - tr);
    const MV chess_mv_1 = { br, bc + diag_step.col };
    const MV chess_mv_2 = { br + diag_step.row, bc };
    check_better_fast(xd, cm, &chess_mv_1, best_mv, mv_limits, var_params,
                      mv_cost_params, besterr, sse1, distortion, &dummy,
                      is_scaled);

    check_better_fast(xd, cm, &chess_mv_2, best_mv, mv_limits, var_params,
                      mv_cost_params, besterr, sse1, distortion, &dummy,
                      is_scaled);
  } else if (tr == br && tc != bc) {
    assert(diag_step.col == bc - tc);
    // Continue searching in the best direction
    const MV bottom_long_mv = { br + hstep, bc + diag_step.col };
    const MV top_long_mv = { br - hstep, bc + diag_step.col };
    check_better_fast(xd, cm, &bottom_long_mv, best_mv, mv_limits, var_params,
                      mv_cost_params, besterr, sse1, distortion, &dummy,
                      is_scaled);
    check_better_fast(xd, cm, &top_long_mv, best_mv, mv_limits, var_params,
                      mv_cost_params, besterr, sse1, distortion, &dummy,
                      is_scaled);

    // Search in the direction opposite of the best quadrant
    const MV rev_mv = { br - diag_step.row, bc };
    check_better_fast(xd, cm, &rev_mv, best_mv, mv_limits, var_params,
                      mv_cost_params, besterr, sse1, distortion, &dummy,
                      is_scaled);
  } else if (tr != br && tc == bc) {
    assert(diag_step.row == br - tr);
    // Continue searching in the best direction
    const MV right_long_mv = { br + diag_step.row, bc + hstep };
    const MV left_long_mv = { br + diag_step.row, bc - hstep };
    check_better_fast(xd, cm, &right_long_mv, best_mv, mv_limits, var_params,
                      mv_cost_params, besterr, sse1, distortion, &dummy,
                      is_scaled);
    check_better_fast(xd, cm, &left_long_mv, best_mv, mv_limits, var_params,
                      mv_cost_params, besterr, sse1, distortion, &dummy,
                      is_scaled);

    // Search in the direction opposite of the best quadrant
    const MV rev_mv = { br, bc - diag_step.col };
    check_better_fast(xd, cm, &rev_mv, best_mv, mv_limits, var_params,
                      mv_cost_params, besterr, sse1, distortion, &dummy,
                      is_scaled);
  }
}

// Combines first level check and second level check when applicable. This first
// searches the four cardinal directions, and perform several
// diagonal/chess-pattern searches in the best quadrant.
static AVM_FORCE_INLINE void two_level_checks_fast(
    MACROBLOCKD *xd, const AV2_COMMON *cm, const MV this_mv, MV *best_mv,
    int hstep, const SubpelMvLimits *mv_limits,
    const SUBPEL_SEARCH_VAR_PARAMS *var_params,
    const MV_COST_PARAMS *mv_cost_params, unsigned int *besterr,
    unsigned int *sse1, int *distortion, int iters, int is_scaled) {
  const MV diag_step = first_level_check_fast(
      xd, cm, this_mv, best_mv, hstep, mv_limits, var_params, mv_cost_params,
      besterr, sse1, distortion, is_scaled);
  if (iters > 1) {
    second_level_check_fast(xd, cm, this_mv, diag_step, best_mv, hstep,
                            mv_limits, var_params, mv_cost_params, besterr,
                            sse1, distortion, is_scaled);
  }
}

static AVM_FORCE_INLINE MV
first_level_check(MACROBLOCKD *xd, const AV2_COMMON *const cm, const MV this_mv,
                  MV *best_mv, const int hstep, const SubpelMvLimits *mv_limits,
                  const SUBPEL_SEARCH_VAR_PARAMS *var_params,
                  const MV_COST_PARAMS *mv_cost_params, unsigned int *besterr,
                  unsigned int *sse1, int *distortion) {
  int dummy = 0;
  const MV left_mv = { this_mv.row, this_mv.col - hstep };
  const MV right_mv = { this_mv.row, this_mv.col + hstep };
  const MV top_mv = { this_mv.row - hstep, this_mv.col };
  const MV bottom_mv = { this_mv.row + hstep, this_mv.col };

  const unsigned int left =
      check_better(xd, cm, &left_mv, best_mv, mv_limits, var_params,
                   mv_cost_params, besterr, sse1, distortion, &dummy);
  const unsigned int right =
      check_better(xd, cm, &right_mv, best_mv, mv_limits, var_params,
                   mv_cost_params, besterr, sse1, distortion, &dummy);
  const unsigned int up =
      check_better(xd, cm, &top_mv, best_mv, mv_limits, var_params,
                   mv_cost_params, besterr, sse1, distortion, &dummy);
  const unsigned int down =
      check_better(xd, cm, &bottom_mv, best_mv, mv_limits, var_params,
                   mv_cost_params, besterr, sse1, distortion, &dummy);

  const MV diag_step = get_best_diag_step(hstep, left, right, up, down);
  const MV diag_mv = { this_mv.row + diag_step.row,
                       this_mv.col + diag_step.col };

  // Check the diagonal direction with the best mv
  check_better(xd, cm, &diag_mv, best_mv, mv_limits, var_params, mv_cost_params,
               besterr, sse1, distortion, &dummy);

  return diag_step;
}
// A newer version of second level check that gives better quality.
// TODO(chiyotsai@google.com): evaluate this on subpel_search_types different
// from av2_find_best_sub_pixel_tree

static AVM_FORCE_INLINE void second_level_check_v2(
    MACROBLOCKD *xd, const AV2_COMMON *const cm, const MV this_mv, MV diag_step,
    MV *best_mv, const SubpelMvLimits *mv_limits,
    const SUBPEL_SEARCH_VAR_PARAMS *var_params,
    const MV_COST_PARAMS *mv_cost_params, unsigned int *besterr,
    unsigned int *sse1, int *distortion) {
  assert(best_mv->row == this_mv.row + diag_step.row ||
         best_mv->col == this_mv.col + diag_step.col);
  if (CHECK_MV_EQUAL(this_mv, *best_mv)) {
    return;
  } else if (this_mv.row == best_mv->row) {
    // Search away from diagonal step since diagonal search did not provide any
    // improvement
    diag_step.row *= -1;
  } else if (this_mv.col == best_mv->col) {
    diag_step.col *= -1;
  }

  const MV row_bias_mv = { best_mv->row + diag_step.row, best_mv->col };
  const MV col_bias_mv = { best_mv->row, best_mv->col + diag_step.col };
  const MV diag_bias_mv = { best_mv->row + diag_step.row,
                            best_mv->col + diag_step.col };
  int has_better_mv = 0;

  check_better(xd, cm, &row_bias_mv, best_mv, mv_limits, var_params,
               mv_cost_params, besterr, sse1, distortion, &has_better_mv);
  check_better(xd, cm, &col_bias_mv, best_mv, mv_limits, var_params,
               mv_cost_params, besterr, sse1, distortion, &has_better_mv);

  // Do an additional search if the second iteration gives a better mv
  if (has_better_mv) {
    check_better(xd, cm, &diag_bias_mv, best_mv, mv_limits, var_params,
                 mv_cost_params, besterr, sse1, distortion, &has_better_mv);
  }
}

// Gets the error at the beginning when the mv has fullpel precision
static unsigned int setup_center_error(
    const MACROBLOCKD *xd, const MV *bestmv,
    const SUBPEL_SEARCH_VAR_PARAMS *var_params,
    const MV_COST_PARAMS *mv_cost_params, unsigned int *sse1, int *distortion) {
  (void)xd;
  const avm_variance_fn_ptr_t *vfp = var_params->vfp;
  const int w = var_params->w;
  const int h = var_params->h;

  const MSBuffers *ms_buffers = &var_params->ms_buffers;
  const uint16_t *src = ms_buffers->src->buf;
  const uint16_t *y = get_buf_from_mv(ms_buffers->ref, *bestmv);
  const int src_stride = ms_buffers->src->stride;
  const int y_stride = ms_buffers->ref->stride;
  const uint16_t *second_pred = ms_buffers->second_pred;
  const uint8_t *mask = ms_buffers->mask;
  const int mask_stride = ms_buffers->mask_stride;
  const int invert_mask = ms_buffers->inv_mask;

  unsigned int besterr;

  if (second_pred != NULL) {
    DECLARE_ALIGNED(16, uint16_t, comp_pred[MAX_SB_SQUARE]);
    if (mask) {
      avm_highbd_comp_mask_pred(comp_pred, second_pred, w, h, y, y_stride, mask,
                                mask_stride, invert_mask);
    } else {
      avm_highbd_comp_avg_pred(comp_pred, second_pred, w, h, y, y_stride);
    }
    besterr = vfp->vf(comp_pred, w, src, src_stride, sse1);
  } else {
    besterr = vfp->vf(y, y_stride, src, src_stride, sse1);
  }
  *distortion = besterr;
  besterr += mv_err_cost(*bestmv, mv_cost_params);

  return besterr;
}

// Gets the error at the beginning when the mv has fullpel precision
static unsigned int upsampled_setup_center_error(
    MACROBLOCKD *xd, const AV2_COMMON *const cm, const MV *bestmv,
    const SUBPEL_SEARCH_VAR_PARAMS *var_params,
    const MV_COST_PARAMS *mv_cost_params, unsigned int *sse1, int *distortion) {
  unsigned int besterr = upsampled_pref_error(xd, cm, bestmv, var_params, sse1);
  *distortion = besterr;
  besterr += mv_err_cost(*bestmv, mv_cost_params);
  return besterr;
}

static INLINE int divide_and_round(int n, int d) {
  return ((n < 0) ^ (d < 0)) ? ((n - d / 2) / d) : ((n + d / 2) / d);
}

static INLINE int is_cost_list_wellbehaved(const int *cost_list) {
  return cost_list[0] < cost_list[1] && cost_list[0] < cost_list[2] &&
         cost_list[0] < cost_list[3] && cost_list[0] < cost_list[4];
}

// Returns surface minima estimate at given precision in 1/2^n bits.
// Assume a model for the cost surface: S = A(x - x0)^2 + B(y - y0)^2 + C
// For a given set of costs S0, S1, S2, S3, S4 at points
// (y, x) = (0, 0), (0, -1), (1, 0), (0, 1) and (-1, 0) respectively,
// the solution for the location of the minima (x0, y0) is given by:
// x0 = 1/2 (S1 - S3)/(S1 + S3 - 2*S0),
// y0 = 1/2 (S4 - S2)/(S4 + S2 - 2*S0).
// The code below is an integerized version of that.
static AVM_INLINE void get_cost_surf_min(const int *cost_list, int *ir, int *ic,
                                         int bits) {
  *ic = divide_and_round((cost_list[1] - cost_list[3]) * (1 << (bits - 1)),
                         (cost_list[1] - 2 * cost_list[0] + cost_list[3]));
  *ir = divide_and_round((cost_list[4] - cost_list[2]) * (1 << (bits - 1)),
                         (cost_list[4] - 2 * cost_list[0] + cost_list[2]));
}

// Checks the list of mvs searched in the last iteration and see if we are
// repeating it. If so, return 1. Otherwise we update the last_mv_search_list
// with current_mv and return 0.
static INLINE int check_repeated_mv_and_update(int_mv *last_mv_search_list,
                                               const MV current_mv, int iter) {
  if (last_mv_search_list) {
    if (CHECK_MV_EQUAL(last_mv_search_list[iter].as_mv, current_mv)) {
      return 1;
    }

    last_mv_search_list[iter].as_mv = current_mv;
  }
  return 0;
}

static AVM_INLINE int setup_center_error_facade(
    MACROBLOCKD *xd, const AV2_COMMON *cm, const MV *bestmv,
    const SUBPEL_SEARCH_VAR_PARAMS *var_params,
    const MV_COST_PARAMS *mv_cost_params, unsigned int *sse1, int *distortion,
    int is_scaled) {
  if (is_scaled) {
    return upsampled_setup_center_error(xd, cm, bestmv, var_params,
                                        mv_cost_params, sse1, distortion);
  } else {
    return setup_center_error(xd, bestmv, var_params, mv_cost_params, sse1,
                              distortion);
  }
}

// motion search for joint mvd coding
int joint_mvd_search(const AV2_COMMON *const cm, MACROBLOCKD *xd,
                     SUBPEL_MOTION_SEARCH_PARAMS *ms_params, MV ref_mv,
                     MV *start_mv, MV *bestmv, int *distortion,
                     unsigned int *sse1, int ref_idx, MV *other_mv,
                     MV *best_other_mv, uint16_t *second_pred,
                     InterPredParams *inter_pred_params,
                     int_mv *last_mv_search_list) {
  const int forced_stop = ms_params->forced_stop;
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const SUBPEL_SEARCH_VAR_PARAMS *var_params = &ms_params->var_params;
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;

  MB_MODE_INFO *const mbmi = xd->mi[0];
  // perform prediction for second MV
  const BLOCK_SIZE bsize = mbmi->sb_type[PLANE_TYPE_Y];

  if (mbmi->pb_mv_precision < MV_PRECISION_HALF_PEL)
    lower_mv_precision(&ref_mv, mbmi->pb_mv_precision);
  // We are not signaling other_mv. So frame level precision should be okay.

  // How many steps to take. A round of 0 means fullpel search only, 1 means
  // half-pel, and so on.
  const int round = (mbmi->pb_mv_precision >= MV_PRECISION_ONE_PEL)
                        ? AVMMIN(FULL_PEL - forced_stop,
                                 mbmi->pb_mv_precision - MV_PRECISION_ONE_PEL)
                        : 0;

  int hstep = INIT_SUBPEL_STEP_SIZE;  // Step size, initialized to 4/8=1/2 pel

  unsigned int besterr = INT_MAX;

  *bestmv = *start_mv;
  *best_other_mv = *other_mv;

  if (mbmi->pb_mv_precision >= MV_PRECISION_HALF_PEL) {
    FULLPEL_MV tmp_full_bestmv = get_fullmv_from_mv(bestmv);
    *bestmv = get_mv_from_fullmv(&tmp_full_bestmv);
    MV sub_mv_offset = { 0, 0 };
    get_phase_from_mv(ref_mv, &sub_mv_offset, mbmi->pb_mv_precision);
    bestmv->col += sub_mv_offset.col;
    bestmv->row += sub_mv_offset.row;
  }

  const int same_side = is_ref_frame_same_side(cm, mbmi);

  const int cur_ref_dist =
      cm->ref_frame_relative_dist[mbmi->ref_frame[ref_idx]];
  int other_ref_dist =
      cm->ref_frame_relative_dist[mbmi->ref_frame[1 - ref_idx]];

  other_ref_dist = same_side ? other_ref_dist : -other_ref_dist;

  int dummy = 0;

  // full-pel search for one list
  static const search_neighbors neighbors[9] = {
    { { 0, 0 }, 0 * SEARCH_GRID_STRIDE_8P + 0 },
    { { -8, 0 }, -1 * SEARCH_GRID_STRIDE_8P + 0 },
    { { 0, -8 }, 0 * SEARCH_GRID_STRIDE_8P - 1 },
    { { 0, 8 }, 0 * SEARCH_GRID_STRIDE_8P + 1 },
    { { 8, 0 }, 1 * SEARCH_GRID_STRIDE_8P + 0 },
    { { -8, -8 }, -1 * SEARCH_GRID_STRIDE_8P - 1 },
    { { 8, -8 }, 1 * SEARCH_GRID_STRIDE_8P - 1 },
    { { -8, 8 }, -1 * SEARCH_GRID_STRIDE_8P + 1 },
    { { 8, 8 }, 1 * SEARCH_GRID_STRIDE_8P + 1 }
  };

  uint8_t do_refine_search_grid[SEARCH_GRID_STRIDE_8P *
                                SEARCH_GRID_STRIDE_8P] = { 0 };
  int grid_center = SEARCH_GRID_CENTER_8P;
  int grid_coord;

  // do_refine_search_grid[grid_coord] = 0;

  for (int i = 0; i < SEARCH_RANGE_8P; ++i) {
    int best_site = -1;

    for (int j = 0; j < 9; ++j) {
      grid_coord = grid_center + neighbors[j].coord_offset;
      if (do_refine_search_grid[grid_coord] == 1) {
        continue;
      }
      const MV cur_mv = { bestmv->row + neighbors[j].coord.row,
                          bestmv->col + neighbors[j].coord.col };

      const MV cur_mvd = { cur_mv.row - ref_mv.row, cur_mv.col - ref_mv.col };
      MV other_mvd = { 0, 0 };
      MV other_cand_mv = { 0, 0 };
      if (mbmi->use_amvd) {
        if (!check_mvd_valid_amvd(cur_mvd)) continue;
      }
      do_refine_search_grid[grid_coord] = 1;
      if (av2_is_subpelmv_in_range(mv_limits, cur_mv)) {
        // fprintf(stdout, "has happened\n");
        get_mv_projection(&other_mvd, cur_mvd, other_ref_dist, cur_ref_dist);
        scale_other_mvd(&other_mvd, mbmi->jmvd_scale_mode, mbmi->mode,
                        mbmi->use_amvd);

        other_cand_mv.row = (int)(other_mv->row + other_mvd.row);
        other_cand_mv.col = (int)(other_mv->col + other_mvd.col);
        if (av2_is_subpelmv_in_range(mv_limits, other_cand_mv) == 0) continue;
        av2_enc_build_one_inter_predictor(second_pred, block_size_wide[bsize],
                                          &other_cand_mv, inter_pred_params);
        unsigned int sad =
            check_better(xd, cm, &cur_mv, bestmv, mv_limits, var_params,
                         mv_cost_params, &besterr, sse1, distortion, &dummy);

        if (sad == besterr && bestmv->row == cur_mv.row &&
            bestmv->col == cur_mv.col) {
          best_site = j;
          // best mv on the other reference list
          best_other_mv->row = other_cand_mv.row;
          best_other_mv->col = other_cand_mv.col;
        }
      }
    }
    if (best_site == -1) {
      break;
    } else {
      grid_center += neighbors[best_site].coord_offset;
    }
  }

  if (besterr == INT_MAX) {
    bestmv->row = ref_mv.row;
    bestmv->col = ref_mv.col;
    start_mv->row = ref_mv.row;
    start_mv->col = ref_mv.col;
  }

  // If forced_stop is FULL_PEL, return.
  if (round == 0) return besterr;
  // fractional motion search

  const int cand_pos[4][2] = {
    { 0, -1 },  // left
    { 0, +1 },  // right
    { -1, 0 },  // up
    { +1, 0 }   // down
  };

  for (int iter = 0; iter < round; ++iter) {
    MV iter_center_mv = *bestmv;
    if (check_repeated_mv_and_update(last_mv_search_list, iter_center_mv,
                                     iter)) {
      return INT_MAX;
    }
    MV candidate_mv[2];
    MV cur_mvd = { 0, 0 };
    // mv cost of top, left, right, bottom
    int mvcost[5] = { INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX };
    for (int i = 0; i < 5; ++i) {
      if (av2_is_subpelmv_in_range(mv_limits, iter_center_mv) == 0) continue;
      if (i < 4) {
        cur_mvd.row = cand_pos[i][0] * hstep;
        cur_mvd.col = cand_pos[i][1] * hstep;
      } else {
        cur_mvd = get_best_diag_step(hstep, mvcost[0], mvcost[1], mvcost[2],
                                     mvcost[3]);
      }
      MV other_mvd = { 0, 0 };
      candidate_mv[0].row = iter_center_mv.row + cur_mvd.row;
      candidate_mv[0].col = iter_center_mv.col + cur_mvd.col;
      if (av2_is_subpelmv_in_range(mv_limits, candidate_mv[0]) == 0) continue;

      const MV final_mvd = { candidate_mv[0].row - ref_mv.row,
                             candidate_mv[0].col - ref_mv.col };
      if (mbmi->use_amvd) {
        if (!check_mvd_valid_amvd(final_mvd)) continue;
      }
      get_mv_projection(&other_mvd, final_mvd, other_ref_dist, cur_ref_dist);
      scale_other_mvd(&other_mvd, mbmi->jmvd_scale_mode, mbmi->mode,
                      mbmi->use_amvd);

      candidate_mv[1].row = (int)(other_mv->row + other_mvd.row);
      candidate_mv[1].col = (int)(other_mv->col + other_mvd.col);
      if (av2_is_subpelmv_in_range(mv_limits, candidate_mv[1]) == 0) continue;
      av2_enc_build_one_inter_predictor(second_pred, block_size_wide[bsize],
                                        &candidate_mv[1], inter_pred_params);
      mvcost[i] =
          check_better(xd, cm, &candidate_mv[0], bestmv, mv_limits, var_params,
                       mv_cost_params, &besterr, sse1, distortion, &dummy);

      // best mv on the other reference list
      if (bestmv->row == candidate_mv[0].row &&
          bestmv->col == candidate_mv[0].col) {
        // fprintf(stdout, "has selected\n");
        best_other_mv->row = candidate_mv[1].row;
        best_other_mv->col = candidate_mv[1].col;
      }
    }
    hstep >>= 1;
  }
  if (av2_is_subpelmv_in_range(&ms_params->mv_limits, *bestmv) == 0)
    besterr = INT_MAX;
  return besterr;
}

// motion search for 2/4/8 pel precision for joint mvd coding
int low_precision_joint_mvd_search(const AV2_COMMON *const cm, MACROBLOCKD *xd,
                                   SUBPEL_MOTION_SEARCH_PARAMS *ms_params,
                                   MV ref_mv, MV *start_mv, MV *bestmv,
                                   int *distortion, unsigned int *sse1,
                                   int ref_idx, MV *other_mv, MV *best_other_mv,
                                   uint16_t *second_pred,
                                   InterPredParams *inter_pred_params) {
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const SUBPEL_SEARCH_VAR_PARAMS *var_params = &ms_params->var_params;
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;

  MB_MODE_INFO *const mbmi = xd->mi[0];
  // perform prediction for second MV
  const BLOCK_SIZE bsize = mbmi->sb_type[PLANE_TYPE_Y];

  if (mbmi->pb_mv_precision < MV_PRECISION_HALF_PEL)
    lower_mv_precision(&ref_mv, mbmi->pb_mv_precision);
  // We are not signaling other_mv. So frame level precision should be okay.

  unsigned int besterr = INT_MAX;

  *bestmv = *start_mv;
  *best_other_mv = *other_mv;

  const int same_side = is_ref_frame_same_side(cm, mbmi);

  const int cur_ref_dist =
      cm->ref_frame_relative_dist[mbmi->ref_frame[ref_idx]];
  int other_ref_dist =
      cm->ref_frame_relative_dist[mbmi->ref_frame[1 - ref_idx]];

  other_ref_dist = same_side ? other_ref_dist : -other_ref_dist;

  int dummy = 0;

  const int search_range = 1 << (MV_PRECISION_ONE_PEL - mbmi->pb_mv_precision);
  const int search_grid_stride = (2 * search_range + 1);
  const search_neighbors neighbors[9] = {
    { { 0, 0 }, 0 * search_grid_stride + 0 },
    { { -search_range, 0 }, -search_range * search_grid_stride + 0 },
    { { 0, -search_range }, 0 * search_grid_stride - search_range },
    { { 0, search_range }, 0 * search_grid_stride + search_range },
    { { search_range, 0 }, search_range * search_grid_stride + 0 },
    { { -search_range, -search_range },
      -search_range * search_grid_stride - search_range },
    { { search_range, -search_range },
      search_range * search_grid_stride - search_range },
    { { -search_range, search_range },
      -search_range * search_grid_stride + search_range },
    { { search_range, search_range },
      search_range * search_grid_stride + search_range }
  };

  const int num_of_search_steps = 3;

  for (int i = 0; i < num_of_search_steps; ++i) {
    int best_site = -1;

    for (int j = 0; j < 9; ++j) {
      const MV cur_mv = { (bestmv->row + (neighbors[j].coord.row * 8)),
                          (bestmv->col + (neighbors[j].coord.col * 8)) };

      const MV cur_mvd = { cur_mv.row - ref_mv.row, cur_mv.col - ref_mv.col };
      MV other_mvd = { 0, 0 };
      MV other_cand_mv = { 0, 0 };

      if (av2_is_subpelmv_in_range(mv_limits, cur_mv)) {
        get_mv_projection(&other_mvd, cur_mvd, other_ref_dist, cur_ref_dist);
        scale_other_mvd(&other_mvd, mbmi->jmvd_scale_mode, mbmi->mode,
                        mbmi->use_amvd);

        other_cand_mv.row = (int)(other_mv->row + other_mvd.row);
        other_cand_mv.col = (int)(other_mv->col + other_mvd.col);
        if (av2_is_subpelmv_in_range(mv_limits, other_cand_mv) == 0) continue;
        av2_enc_build_one_inter_predictor(second_pred, block_size_wide[bsize],
                                          &other_cand_mv, inter_pred_params);
        unsigned int sad =
            check_better(xd, cm, &cur_mv, bestmv, mv_limits, var_params,
                         mv_cost_params, &besterr, sse1, distortion, &dummy);

        if (sad == besterr && bestmv->row == cur_mv.row &&
            bestmv->col == cur_mv.col) {
          best_site = j;
          // best mv on the other reference list
          best_other_mv->row = other_cand_mv.row;
          best_other_mv->col = other_cand_mv.col;
        }
      }
    }
    if (best_site == -1) {
      break;
    }
  }

  if (besterr == INT_MAX) {
    bestmv->row = ref_mv.row;
    bestmv->col = ref_mv.col;
    start_mv->row = ref_mv.row;
    start_mv->col = ref_mv.col;
  }

#if CONFIG_DEBUG
  const MV xxmv = { bestmv->row, bestmv->col };
  assert(is_this_mv_precision_compliant(xxmv, mbmi->pb_mv_precision));
  (void)xxmv;
#endif

  return besterr;
}

void av2_amvd_joint_motion_search(const AV2_COMP *cpi, MACROBLOCK *x,
                                  BLOCK_SIZE bsize, int_mv *cur_mv,
                                  const uint8_t *mask, int mask_stride,
                                  int *rate_mv) {
  const AV2_COMMON *const cm = &cpi->common;
  const int num_planes = av2_num_planes(cm);
  const int pw = block_size_wide[bsize];
  const int ph = block_size_high[bsize];
  const int plane = 0;
  MACROBLOCKD *xd = &x->e_mbd;
  MB_MODE_INFO *mbmi = xd->mi[0];
  // This function should only ever be called for compound modes
  assert(has_second_ref(mbmi));

  const int is_adaptive_mvd = enable_adaptive_mvd_resolution(cm, mbmi);
  assert(!is_pb_mv_precision_active(cm, mbmi, bsize));
  set_amvd_mv_precision(mbmi, mbmi->max_mv_precision);

  const MvSubpelPrecision pb_mv_precision = mbmi->pb_mv_precision;

  const int cand_pos[4][2] = {
    { 0, -1 },  // left
    { 0, +1 },  // right
    { -1, 0 },  // above
    { +1, 0 }   // down
  };

  const MV_REFERENCE_FRAME refs[2] = { mbmi->ref_frame[0], mbmi->ref_frame[1] };
  const MvCosts *mv_costs = &x->mv_costs;
  int_mv ref_mv[2];
  int ite, ref;
  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;

  // Do joint motion search in compound mode to get more accurate mv.
  struct buf_2d backup_yv12[2][MAX_MB_PLANE];
  unsigned int last_besterr[2] = { UINT_MAX, UINT_MAX };
  const YV12_BUFFER_CONFIG *const scaled_ref_frame[2] = {
    av2_get_scaled_ref_frame(cpi, refs[0]),
    av2_get_scaled_ref_frame(cpi, refs[1])
  };

  // Prediction buffer from second frame.
  DECLARE_ALIGNED(16, uint16_t, second_pred[MAX_SB_SQUARE]);
  int_mv best_mv;

  cur_mv[0] = av2_get_ref_mv(x, 0);
  cur_mv[1] = av2_get_ref_mv(x, 1);

  // Allow joint search multiple times iteratively for each reference frame
  // and break out of the search loop if it couldn't find a better mv.
  for (ite = 0; ite < 4; ite++) {
    struct buf_2d ref_yv12[2];
    unsigned int bestsme = UINT_MAX;
    // Even iterations search in the first reference frame, odd iterations
    // search in the second. The predictor found for the 'other' reference
    // frame is factored in.
    int id = ite % 2;

    for (ref = 0; ref < 2; ++ref) {
      ref_mv[ref] = av2_get_ref_mv(x, ref);
      // Swap out the reference frame for a version that's been scaled to
      // match the resolution of the current frame, allowing the existing
      // motion search code to be used without additional modifications.
      if (scaled_ref_frame[ref]) {
        int i;
        for (i = 0; i < num_planes; i++)
          backup_yv12[ref][i] = xd->plane[i].pre[ref];
        av2_setup_pre_planes(xd, ref, scaled_ref_frame[ref], mi_row, mi_col,
                             NULL, num_planes, &mbmi->chroma_ref_info);
      }
    }

    assert(IMPLIES(scaled_ref_frame[0] != NULL,
                   cm->width == scaled_ref_frame[0]->y_crop_width &&
                       cm->height == scaled_ref_frame[0]->y_crop_height));
    assert(IMPLIES(scaled_ref_frame[1] != NULL,
                   cm->width == scaled_ref_frame[1]->y_crop_width &&
                       cm->height == scaled_ref_frame[1]->y_crop_height));

    // Initialize based on (possibly scaled) prediction buffers.
    ref_yv12[0] = xd->plane[plane].pre[0];
    ref_yv12[1] = xd->plane[plane].pre[1];

    InterPredParams inter_pred_params;
    const InterpFilter interp_filters = EIGHTTAP_REGULAR;

    av2_init_inter_params(&inter_pred_params, pw, ph, mi_row * MI_SIZE,
                          mi_col * MI_SIZE, 0, 0, xd->bd, 0, &cm->sf_identity,
                          &ref_yv12[!id], interp_filters);
    inter_pred_params.conv_params = get_conv_params(0, 0, xd->bd);

    // Since we have scaled the reference frames to match the size of the
    // current frame we must use a unit scaling factor during mode selection.
    av2_enc_build_one_inter_predictor(second_pred, pw, &cur_mv[!id].as_mv,
                                      &inter_pred_params);
    // Do full-pixel compound motion search on the current reference frame.
    if (id) {
      xd->plane[plane].pre[0] = ref_yv12[id];
      const struct scale_factors *tmp_sf = xd->block_ref_scale_factors[0];
      xd->block_ref_scale_factors[0] = xd->block_ref_scale_factors[id];
      xd->block_ref_scale_factors[id] = tmp_sf;
    }
    const int is_ibc_cost = 0;
    // Make motion search params
    FULLPEL_MOTION_SEARCH_PARAMS full_ms_params;
    av2_make_default_fullpel_ms_params(&full_ms_params, cpi, x, bsize,
                                       &ref_mv[id].as_mv, pb_mv_precision,
                                       is_ibc_cost, NULL,
                                       /*fine_search_interval=*/0);

    av2_set_ms_compound_refs(&full_ms_params.ms_buffers, second_pred, mask,
                             mask_stride, id);

    // Restore the pointer to the first (possibly scaled) prediction buffer.
    if (id) xd->plane[plane].pre[0] = ref_yv12[0];

    for (ref = 0; ref < 2; ++ref) {
      if (scaled_ref_frame[ref]) {
        // Swap back the original buffers for subpel motion search.
        for (int i = 0; i < num_planes; i++) {
          xd->plane[i].pre[ref] = backup_yv12[ref][i];
        }
        // Re-initialize based on unscaled prediction buffers.
        ref_yv12[ref] = xd->plane[plane].pre[ref];
      }
    }

    // Do sub-pixel compound motion search on the current reference frame.
    if (id) xd->plane[plane].pre[0] = ref_yv12[id];

    SUBPEL_MOTION_SEARCH_PARAMS ms_params;
    av2_make_default_subpel_ms_params(
        &ms_params, cpi, x, bsize, &ref_mv[id].as_mv, pb_mv_precision, 0, NULL);
    av2_set_ms_compound_refs(&ms_params.var_params.ms_buffers, second_pred,
                             mask, mask_stride, id);
    ms_params.forced_stop = EIGHTH_PEL;

    for (int curr_index = 1; curr_index <= MAX_AMVD_INDEX; curr_index++) {
      MV candidate_mv[2];
      int dummy = 0;
      // loop 4 directions, left, right, above, and right
      for (int i = 0; i < 4; ++i) {
        const MV cur_mvd_idx = { cand_pos[i][0] * curr_index,
                                 cand_pos[i][1] * curr_index };
        //  printf("curr_index = %d row = %d col = %d \n ", curr_index
        //  ,cur_mvd_idx.row, cur_mvd_idx.col);

        const MV cur_mvd = { get_mvd_from_amvd_index(cur_mvd_idx.row),
                             get_mvd_from_amvd_index(cur_mvd_idx.col) };
        candidate_mv[0].row = ref_mv[id].as_mv.row + cur_mvd.row;
        candidate_mv[0].col = ref_mv[id].as_mv.col + cur_mvd.col;
        assert(is_valid_amvd_mvd(cur_mvd));

        unsigned int sse1;
        int distortion;
        (void)sse1;
        (void)distortion;
        check_better(xd, cm, &candidate_mv[0], &best_mv.as_mv,
                     &ms_params.mv_limits, &ms_params.var_params,
                     &ms_params.mv_cost_params, &bestsme, &sse1, &distortion,
                     &dummy);
      }
    }

    // Restore the pointer to the first prediction buffer.
    if (id) {
      xd->plane[plane].pre[0] = ref_yv12[0];
      const struct scale_factors *tmp_sf = xd->block_ref_scale_factors[0];
      xd->block_ref_scale_factors[0] = xd->block_ref_scale_factors[id];
      xd->block_ref_scale_factors[id] = tmp_sf;
    }
    if (bestsme < last_besterr[id]) {
      cur_mv[id] = best_mv;
      last_besterr[id] = bestsme;
    } else {
      break;
    }
  }

  *rate_mv = 0;
  for (ref = 0; ref < 2; ++ref) {
    const int_mv curr_ref_mv = av2_get_ref_mv(x, ref);
    *rate_mv += av2_mv_bit_cost(&cur_mv[ref].as_mv, &curr_ref_mv.as_mv,
                                mbmi->pb_mv_precision, mv_costs, MV_COST_WEIGHT,
                                is_adaptive_mvd);
  }
}

// motion search for near_new and new_near mode when adaptive MVD resolution is
// applied
int adaptive_mvd_search(const AV2_COMMON *const cm, MACROBLOCKD *xd,
                        SUBPEL_MOTION_SEARCH_PARAMS *ms_params, MV start_mv,
                        MV *bestmv, int *distortion, unsigned int *sse1) {
  // const int iters_per_step = ms_params->iters_per_step;
  MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const SUBPEL_SEARCH_VAR_PARAMS *var_params = &ms_params->var_params;
  const SUBPEL_SEARCH_TYPE subpel_search_type =
      ms_params->var_params.subpel_search_type;
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;

  MB_MODE_INFO *const mbmi = xd->mi[0];
  set_amvd_mv_precision(mbmi, mbmi->max_mv_precision);
  mv_cost_params->pb_mv_precision = mbmi->pb_mv_precision;

  unsigned int besterr = INT_MAX;

  MV this_mvd;
  get_adaptive_mvd_from_ref_mv(start_mv, *ms_params->mv_cost_params.ref_mv,
                               &this_mvd);
  if (is_valid_amvd_mvd(this_mvd)) {
    *bestmv = start_mv;

    if (subpel_search_type != FILTER_UNUSED) {
      besterr = upsampled_setup_center_error(xd, cm, bestmv, var_params,
                                             mv_cost_params, sse1, distortion);
    } else {
      besterr = setup_center_error(xd, bestmv, var_params, mv_cost_params, sse1,
                                   distortion);
    }
  }

  MV iter_center_mv = start_mv;
  const int cand_pos[4][2] = {
    { 0, -1 },  // left
    { 0, +1 },  // right
    { -1, 0 },  // above
    { +1, 0 }   // down
  };

  for (int curr_index = 1; curr_index <= MAX_AMVD_INDEX; curr_index++) {
    MV candidate_mv[2];
    int dummy = 0;
    // loop 4 directions, left, right, above, and right
    for (int i = 0; i < 4; ++i) {
      const MV cur_mvd_idx = { cand_pos[i][0] * curr_index,
                               cand_pos[i][1] * curr_index };
      //  printf("curr_index = %d row = %d col = %d \n ", curr_index
      //  ,cur_mvd_idx.row, cur_mvd_idx.col);

      const MV cur_mvd = { get_mvd_from_amvd_index(cur_mvd_idx.row),
                           get_mvd_from_amvd_index(cur_mvd_idx.col) };
      candidate_mv[0].row = iter_center_mv.row + cur_mvd.row;
      candidate_mv[0].col = iter_center_mv.col + cur_mvd.col;
      assert(is_valid_amvd_mvd(cur_mvd));

      check_better(xd, cm, &candidate_mv[0], bestmv, mv_limits, var_params,
                   mv_cost_params, &besterr, sse1, distortion, &dummy);
    }
    int abs_mvd_from_idx = get_mvd_from_amvd_index(curr_index);

    if (abs_mvd_from_idx >= 16) {
      if (abs(bestmv->row - start_mv.row) <= abs_mvd_from_idx / 4 &&
          abs(bestmv->col - start_mv.col) <= abs_mvd_from_idx / 4)
        break;
    }
  }
  return besterr;
}

int av2_joint_amvd_motion_search(const AV2_COMMON *const cm, MACROBLOCKD *xd,
                                 SUBPEL_MOTION_SEARCH_PARAMS *ms_params,
                                 const MV *start_mv, MV *bestmv,
                                 int *distortion, unsigned int *sse1,
                                 int ref_idx, MV *other_mv, MV *best_other_mv,
                                 uint16_t *second_pred,
                                 InterPredParams *inter_pred_params) {
  // const int iters_per_step = ms_params->iters_per_step;
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const SUBPEL_SEARCH_VAR_PARAMS *var_params = &ms_params->var_params;
  const SUBPEL_SEARCH_TYPE subpel_search_type =
      ms_params->var_params.subpel_search_type;
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;

  MB_MODE_INFO *const mbmi = xd->mi[0];
  // perform prediction for second MV
  const BLOCK_SIZE bsize = mbmi->sb_type[PLANE_TYPE_Y];

  set_amvd_mv_precision(mbmi, mbmi->max_mv_precision);

  unsigned int besterr = INT_MAX;
  MV this_mvd;
  get_adaptive_mvd_from_ref_mv(*start_mv, *mv_cost_params->ref_mv, &this_mvd);
  if (is_valid_amvd_mvd(this_mvd)) {
    *bestmv = *start_mv;
    *best_other_mv = *other_mv;

    if (subpel_search_type != FILTER_UNUSED) {
      besterr = upsampled_setup_center_error(xd, cm, bestmv, var_params,
                                             mv_cost_params, sse1, distortion);
    } else {
      besterr = setup_center_error(xd, bestmv, var_params, mv_cost_params, sse1,
                                   distortion);
    }
  }

  MV iter_center_mv = *start_mv;
  const int cand_pos[4][2] = {
    { 0, -1 },  // left
    { 0, +1 },  // right
    { -1, 0 },  // above
    { +1, 0 }   // down
  };

  const int same_side = is_ref_frame_same_side(cm, mbmi);

  const int cur_ref_dist =
      cm->ref_frame_relative_dist[mbmi->ref_frame[ref_idx]];
  int other_ref_dist =
      cm->ref_frame_relative_dist[mbmi->ref_frame[1 - ref_idx]];

  other_ref_dist = same_side ? other_ref_dist : -other_ref_dist;

  for (int curr_index = 1; curr_index <= MAX_AMVD_INDEX; curr_index++) {
    int dummy = 0;
    MV candidate_mv[2];
    // loop left, right, above, bottom directions
    for (int i = 0; i < 4; ++i) {
      const MV cur_mvd_idx = { cand_pos[i][0] * curr_index,
                               cand_pos[i][1] * curr_index };
      //  printf("curr_index = %d row = %d col = %d \n ", curr_index
      //  ,cur_mvd_idx.row, cur_mvd_idx.col);
      const MV cur_mvd = { get_mvd_from_amvd_index(cur_mvd_idx.row),
                           get_mvd_from_amvd_index(cur_mvd_idx.col) };
      assert(is_valid_amvd_mvd(cur_mvd));

      MV other_mvd = { 0, 0 };
      candidate_mv[0].row = iter_center_mv.row + cur_mvd.row;
      candidate_mv[0].col = iter_center_mv.col + cur_mvd.col;

      get_mv_projection(&other_mvd, cur_mvd, other_ref_dist, cur_ref_dist);
      scale_other_mvd(&other_mvd, mbmi->jmvd_scale_mode, mbmi->mode,
                      mbmi->use_amvd);

      candidate_mv[1].row = (int)(other_mv->row + other_mvd.row);
      candidate_mv[1].col = (int)(other_mv->col + other_mvd.col);
      if (av2_is_subpelmv_in_range(mv_limits, candidate_mv[1]) == 0) continue;
      av2_enc_build_one_inter_predictor(second_pred, block_size_wide[bsize],
                                        &candidate_mv[1], inter_pred_params);
      check_better(xd, cm, &candidate_mv[0], bestmv, mv_limits, var_params,
                   mv_cost_params, &besterr, sse1, distortion, &dummy);

      // best mv on the other reference list
      if (bestmv->row == candidate_mv[0].row &&
          bestmv->col == candidate_mv[0].col) {
        best_other_mv->row = candidate_mv[1].row;
        best_other_mv->col = candidate_mv[1].col;
      }
    }
    int abs_mvd_from_idx = get_mvd_from_amvd_index(curr_index);

    if (abs_mvd_from_idx >= 16) {
      if (abs(bestmv->row - start_mv->row) <= abs_mvd_from_idx / 4 &&
          abs(bestmv->col - start_mv->col) <= abs_mvd_from_idx / 4)
        break;
    }
  }
  return besterr;
}

int av2_find_best_sub_pixel_tree_pruned_evenmore(
    MACROBLOCKD *xd, const AV2_COMMON *const cm,
    const SUBPEL_MOTION_SEARCH_PARAMS *ms_params, MV start_mv, MV *bestmv,
    int *distortion, unsigned int *sse1, int_mv *last_mv_search_list) {
  (void)cm;
  const int iters_per_step = ms_params->iters_per_step;
  const int *cost_list = ms_params->cost_list;
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const SUBPEL_SEARCH_VAR_PARAMS *var_params = &ms_params->var_params;
  const MvSubpelPrecision pb_mv_precision = mv_cost_params->pb_mv_precision;
  const int forced_stop =
      (pb_mv_precision >= MV_PRECISION_ONE_PEL)
          ? AVMMAX(ms_params->forced_stop,
                   MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision)
          : FULL_PEL;

  // The iteration we are current searching for. Iter 0 corresponds to fullpel
  // mv, iter 1 to half pel, and so on
  int iter = 0;
  int hstep = INIT_SUBPEL_STEP_SIZE;  // Step size, initialized to 4/8=1/2 pel
  unsigned int besterr = INT_MAX;
  *bestmv = start_mv;
  const struct scale_factors *const sf =
      is_intrabc_block(xd->mi[0], xd->tree_type)
          ? &cm->sf_identity
          : xd->block_ref_scale_factors[0];
  const int is_scaled = av2_is_scaled(sf);
  besterr = setup_center_error_facade(
      xd, cm, bestmv, var_params, mv_cost_params, sse1, distortion, is_scaled);

  // If forced_stop is FULL_PEL, return.
  if (forced_stop == FULL_PEL) return besterr;

  if (check_repeated_mv_and_update(last_mv_search_list, *bestmv, iter)) {
    return INT_MAX;
  }
  iter++;

  if (cost_list && cost_list[0] != INT_MAX && cost_list[1] != INT_MAX &&
      cost_list[2] != INT_MAX && cost_list[3] != INT_MAX &&
      cost_list[4] != INT_MAX && is_cost_list_wellbehaved(cost_list)) {
    int ir, ic;
    int dummy = 0;
    get_cost_surf_min(cost_list, &ir, &ic, 2);
    if (ir != 0 || ic != 0) {
      const MV this_mv = { start_mv.row + 2 * ir, start_mv.col + 2 * ic };
      check_better_fast(xd, cm, &this_mv, bestmv, mv_limits, var_params,
                        mv_cost_params, &besterr, sse1, distortion, &dummy,
                        is_scaled);
    }
  } else {
    two_level_checks_fast(xd, cm, start_mv, bestmv, hstep, mv_limits,
                          var_params, mv_cost_params, &besterr, sse1,
                          distortion, iters_per_step, is_scaled);

    // Each subsequent iteration checks at least one point in common with
    // the last iteration could be 2 ( if diag selected) 1/4 pel
    if (forced_stop < HALF_PEL) {
      if (check_repeated_mv_and_update(last_mv_search_list, *bestmv, iter)) {
        return INT_MAX;
      }
      iter++;

      hstep >>= 1;
      start_mv = *bestmv;
      two_level_checks_fast(xd, cm, start_mv, bestmv, hstep, mv_limits,
                            var_params, mv_cost_params, &besterr, sse1,
                            distortion, iters_per_step, is_scaled);
    }
  }

  if (forced_stop == EIGHTH_PEL) {
    if (check_repeated_mv_and_update(last_mv_search_list, *bestmv, iter)) {
      return INT_MAX;
    }
    iter++;

    hstep >>= 1;
    start_mv = *bestmv;
    two_level_checks_fast(xd, cm, start_mv, bestmv, hstep, mv_limits,
                          var_params, mv_cost_params, &besterr, sse1,
                          distortion, iters_per_step, is_scaled);
  }

  return besterr;
}

int av2_find_best_sub_pixel_tree_pruned_more(
    MACROBLOCKD *xd, const AV2_COMMON *const cm,
    const SUBPEL_MOTION_SEARCH_PARAMS *ms_params, MV start_mv, MV *bestmv,
    int *distortion, unsigned int *sse1, int_mv *last_mv_search_list) {
  (void)cm;
  const int iters_per_step = ms_params->iters_per_step;
  const int *cost_list = ms_params->cost_list;
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const SUBPEL_SEARCH_VAR_PARAMS *var_params = &ms_params->var_params;
  const MvSubpelPrecision pb_mv_precision = mv_cost_params->pb_mv_precision;
  const int forced_stop =
      (pb_mv_precision >= MV_PRECISION_ONE_PEL)
          ? AVMMAX(ms_params->forced_stop,
                   MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision)
          : FULL_PEL;

  // The iteration we are current searching for. Iter 0 corresponds to fullpel
  // mv, iter 1 to half pel, and so on
  int iter = 0;
  int hstep = INIT_SUBPEL_STEP_SIZE;  // Step size, initialized to 4/8=1/2 pel
  unsigned int besterr = INT_MAX;
  *bestmv = start_mv;
  const struct scale_factors *const sf =
      is_intrabc_block(xd->mi[0], xd->tree_type)
          ? &cm->sf_identity
          : xd->block_ref_scale_factors[0];
  const int is_scaled = av2_is_scaled(sf);
  besterr = setup_center_error_facade(
      xd, cm, bestmv, var_params, mv_cost_params, sse1, distortion, is_scaled);

  // If forced_stop is FULL_PEL, return.
  if (forced_stop == FULL_PEL) return besterr;

  if (check_repeated_mv_and_update(last_mv_search_list, *bestmv, iter)) {
    return INT_MAX;
  }
  iter++;

  if (cost_list && cost_list[0] != INT_MAX && cost_list[1] != INT_MAX &&
      cost_list[2] != INT_MAX && cost_list[3] != INT_MAX &&
      cost_list[4] != INT_MAX && is_cost_list_wellbehaved(cost_list)) {
    int ir, ic;
    get_cost_surf_min(cost_list, &ir, &ic, 1);
    if (ir != 0 || ic != 0) {
      const MV this_mv = { start_mv.row + ir * hstep,
                           start_mv.col + ic * hstep };
      int dummy = 0;
      check_better_fast(xd, cm, &this_mv, bestmv, mv_limits, var_params,
                        mv_cost_params, &besterr, sse1, distortion, &dummy,
                        is_scaled);
    }
  } else {
    two_level_checks_fast(xd, cm, start_mv, bestmv, hstep, mv_limits,
                          var_params, mv_cost_params, &besterr, sse1,
                          distortion, iters_per_step, is_scaled);
  }

  // Each subsequent iteration checks at least one point in common with
  // the last iteration could be 2 ( if diag selected) 1/4 pel
  if (forced_stop < HALF_PEL) {
    if (check_repeated_mv_and_update(last_mv_search_list, *bestmv, iter)) {
      return INT_MAX;
    }
    iter++;

    hstep >>= 1;
    start_mv = *bestmv;
    two_level_checks_fast(xd, cm, start_mv, bestmv, hstep, mv_limits,
                          var_params, mv_cost_params, &besterr, sse1,
                          distortion, iters_per_step, is_scaled);
  }
  if (forced_stop == EIGHTH_PEL) {
    if (check_repeated_mv_and_update(last_mv_search_list, *bestmv, iter)) {
      return INT_MAX;
    }
    iter++;

    hstep >>= 1;
    start_mv = *bestmv;
    two_level_checks_fast(xd, cm, start_mv, bestmv, hstep, mv_limits,
                          var_params, mv_cost_params, &besterr, sse1,
                          distortion, iters_per_step, is_scaled);
  }

  return besterr;
}

int av2_find_best_sub_pixel_tree_pruned(
    MACROBLOCKD *xd, const AV2_COMMON *const cm,
    const SUBPEL_MOTION_SEARCH_PARAMS *ms_params, MV start_mv, MV *bestmv,
    int *distortion, unsigned int *sse1, int_mv *last_mv_search_list) {
  (void)cm;
  const int iters_per_step = ms_params->iters_per_step;
  const int *cost_list = ms_params->cost_list;
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const SUBPEL_SEARCH_VAR_PARAMS *var_params = &ms_params->var_params;
  const MvSubpelPrecision pb_mv_precision = mv_cost_params->pb_mv_precision;
  const int forced_stop =
      (pb_mv_precision >= MV_PRECISION_ONE_PEL)
          ? AVMMAX(ms_params->forced_stop,
                   MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision)
          : FULL_PEL;

  // The iteration we are current searching for. Iter 0 corresponds to fullpel
  // mv, iter 1 to half pel, and so on
  int iter = 0;
  int hstep = INIT_SUBPEL_STEP_SIZE;  // Step size, initialized to 4/8=1/2 pel
  unsigned int besterr = INT_MAX;
  *bestmv = start_mv;
  const struct scale_factors *const sf =
      is_intrabc_block(xd->mi[0], xd->tree_type)
          ? &cm->sf_identity
          : xd->block_ref_scale_factors[0];
  const int is_scaled = av2_is_scaled(sf);
  besterr = setup_center_error_facade(
      xd, cm, bestmv, var_params, mv_cost_params, sse1, distortion, is_scaled);

  // If forced_stop is FULL_PEL, return.
  if (forced_stop == FULL_PEL) return besterr;

  if (check_repeated_mv_and_update(last_mv_search_list, *bestmv, iter)) {
    return INT_MAX;
  }
  iter++;

  if (cost_list && cost_list[0] != INT_MAX && cost_list[1] != INT_MAX &&
      cost_list[2] != INT_MAX && cost_list[3] != INT_MAX &&
      cost_list[4] != INT_MAX) {
    const unsigned int whichdir = (cost_list[1] < cost_list[3] ? 0 : 1) +
                                  (cost_list[2] < cost_list[4] ? 0 : 2);

    const MV left_mv = { start_mv.row, start_mv.col - hstep };
    const MV right_mv = { start_mv.row, start_mv.col + hstep };
    const MV bottom_mv = { start_mv.row + hstep, start_mv.col };
    const MV top_mv = { start_mv.row - hstep, start_mv.col };

    const MV bottom_left_mv = { start_mv.row + hstep, start_mv.col - hstep };
    const MV bottom_right_mv = { start_mv.row + hstep, start_mv.col + hstep };
    const MV top_left_mv = { start_mv.row - hstep, start_mv.col - hstep };
    const MV top_right_mv = { start_mv.row - hstep, start_mv.col + hstep };

    int dummy = 0;

    switch (whichdir) {
      case 0:  // bottom left quadrant
        check_better_fast(xd, cm, &left_mv, bestmv, mv_limits, var_params,
                          mv_cost_params, &besterr, sse1, distortion, &dummy,
                          is_scaled);
        check_better_fast(xd, cm, &bottom_mv, bestmv, mv_limits, var_params,
                          mv_cost_params, &besterr, sse1, distortion, &dummy,
                          is_scaled);
        check_better_fast(xd, cm, &bottom_left_mv, bestmv, mv_limits,
                          var_params, mv_cost_params, &besterr, sse1,
                          distortion, &dummy, is_scaled);
        break;
      case 1:  // bottom right quadrant
        check_better_fast(xd, cm, &right_mv, bestmv, mv_limits, var_params,
                          mv_cost_params, &besterr, sse1, distortion, &dummy,
                          is_scaled);
        check_better_fast(xd, cm, &bottom_mv, bestmv, mv_limits, var_params,
                          mv_cost_params, &besterr, sse1, distortion, &dummy,
                          is_scaled);
        check_better_fast(xd, cm, &bottom_right_mv, bestmv, mv_limits,
                          var_params, mv_cost_params, &besterr, sse1,
                          distortion, &dummy, is_scaled);
        break;
      case 2:  // top left quadrant
        check_better_fast(xd, cm, &left_mv, bestmv, mv_limits, var_params,
                          mv_cost_params, &besterr, sse1, distortion, &dummy,
                          is_scaled);
        check_better_fast(xd, cm, &top_mv, bestmv, mv_limits, var_params,
                          mv_cost_params, &besterr, sse1, distortion, &dummy,
                          is_scaled);
        check_better_fast(xd, cm, &top_left_mv, bestmv, mv_limits, var_params,
                          mv_cost_params, &besterr, sse1, distortion, &dummy,
                          is_scaled);
        break;
      case 3:  // top right quadrant
        check_better_fast(xd, cm, &right_mv, bestmv, mv_limits, var_params,
                          mv_cost_params, &besterr, sse1, distortion, &dummy,
                          is_scaled);
        check_better_fast(xd, cm, &top_mv, bestmv, mv_limits, var_params,
                          mv_cost_params, &besterr, sse1, distortion, &dummy,
                          is_scaled);
        check_better_fast(xd, cm, &top_right_mv, bestmv, mv_limits, var_params,
                          mv_cost_params, &besterr, sse1, distortion, &dummy,
                          is_scaled);
        break;
    }
  } else {
    two_level_checks_fast(xd, cm, start_mv, bestmv, hstep, mv_limits,
                          var_params, mv_cost_params, &besterr, sse1,
                          distortion, iters_per_step, is_scaled);
  }

  // Each subsequent iteration checks at least one point in common with
  // the last iteration could be 2 ( if diag selected) 1/4 pel
  if (forced_stop < HALF_PEL) {
    if (check_repeated_mv_and_update(last_mv_search_list, *bestmv, iter)) {
      return INT_MAX;
    }
    iter++;

    hstep >>= 1;
    start_mv = *bestmv;
    two_level_checks_fast(xd, cm, start_mv, bestmv, hstep, mv_limits,
                          var_params, mv_cost_params, &besterr, sse1,
                          distortion, iters_per_step, is_scaled);
  }

  if (forced_stop == EIGHTH_PEL) {
    if (check_repeated_mv_and_update(last_mv_search_list, *bestmv, iter)) {
      return INT_MAX;
    }
    iter++;

    hstep >>= 1;
    start_mv = *bestmv;
    two_level_checks_fast(xd, cm, start_mv, bestmv, hstep, mv_limits,
                          var_params, mv_cost_params, &besterr, sse1,
                          distortion, iters_per_step, is_scaled);
  }

  return besterr;
}

int av2_find_best_sub_pixel_tree(MACROBLOCKD *xd, const AV2_COMMON *const cm,
                                 const SUBPEL_MOTION_SEARCH_PARAMS *ms_params,
                                 MV start_mv, MV *bestmv, int *distortion,
                                 unsigned int *sse1,
                                 int_mv *last_mv_search_list) {
  const int forced_stop = ms_params->forced_stop;
  const int iters_per_step = ms_params->iters_per_step;
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const SUBPEL_SEARCH_VAR_PARAMS *var_params = &ms_params->var_params;
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;

  // How many steps to take. A round of 0 means fullpel search only, 1 means
  // half-pel, and so on.

  const int round =
      (mv_cost_params->pb_mv_precision >= MV_PRECISION_ONE_PEL)
          ? AVMMIN(FULL_PEL - forced_stop,
                   mv_cost_params->pb_mv_precision - MV_PRECISION_ONE_PEL)
          : 0;

  int hstep = INIT_SUBPEL_STEP_SIZE;  // Step size, initialized to 4/8=1/2 pel

  unsigned int besterr = INT_MAX;

  *bestmv = start_mv;
  besterr = upsampled_setup_center_error(xd, cm, bestmv, var_params,
                                         mv_cost_params, sse1, distortion);

  // If forced_stop is FULL_PEL, return.
  if (!round) return besterr;

  for (int iter = 0; iter < round; ++iter) {
    MV iter_center_mv = *bestmv;
    if (check_repeated_mv_and_update(last_mv_search_list, iter_center_mv,
                                     iter)) {
      return INT_MAX;
    }

    MV diag_step;
    diag_step = first_level_check(xd, cm, iter_center_mv, bestmv, hstep,
                                  mv_limits, var_params, mv_cost_params,
                                  &besterr, sse1, distortion);

    // Check diagonal sub-pixel position
    if (!CHECK_MV_EQUAL(iter_center_mv, *bestmv) && iters_per_step > 1) {
      second_level_check_v2(xd, cm, iter_center_mv, diag_step, bestmv,
                            mv_limits, var_params, mv_cost_params, &besterr,
                            sse1, distortion);
    }

    hstep >>= 1;
  }

  return besterr;
}

// Check the diagonal MVS at the second level of search
static AVM_FORCE_INLINE void second_level_check_v2_intraBC(
    MACROBLOCKD *xd, const AV2_COMMON *const cm, const MV iter_center_mv,
    MV diag_step, MV *best_mv, const SubpelMvLimits *sub_pel_mv_limits,
    FullMvLimits *full_pel_mv_limits,
    const SUBPEL_SEARCH_VAR_PARAMS *var_params,
    const MV_COST_PARAMS *mv_cost_params, unsigned int *besterr,
    unsigned int *sse1, int *distortion, BLOCK_SIZE bsize) {
  assert(best_mv->row == iter_center_mv.row + diag_step.row ||
         best_mv->col == iter_center_mv.col + diag_step.col);
  if (CHECK_MV_EQUAL(iter_center_mv, *best_mv)) {
    return;
  } else if (iter_center_mv.row == best_mv->row) {
    // Search away from diagonal step since diagonal search did not provide any
    // improvement
    diag_step.row *= -1;
  } else if (iter_center_mv.col == best_mv->col) {
    diag_step.col *= -1;
  }

  const MV row_bias_mv = { best_mv->row + diag_step.row, best_mv->col };
  const MV col_bias_mv = { best_mv->row, best_mv->col + diag_step.col };
  const MV diag_bias_mv = { best_mv->row + diag_step.row,
                            best_mv->col + diag_step.col };
  int has_better_mv = 0;

  if (is_sub_pel_bv_valid(row_bias_mv, cm, xd, xd->mi_row, xd->mi_col, bsize,
                          sub_pel_mv_limits, full_pel_mv_limits,
                          mv_cost_params->pb_mv_precision)) {
    check_better(xd, cm, &row_bias_mv, best_mv, sub_pel_mv_limits, var_params,
                 mv_cost_params, besterr, sse1, distortion, &has_better_mv);
  }

  if (is_sub_pel_bv_valid(col_bias_mv, cm, xd, xd->mi_row, xd->mi_col, bsize,
                          sub_pel_mv_limits, full_pel_mv_limits,
                          mv_cost_params->pb_mv_precision)) {
    check_better(xd, cm, &col_bias_mv, best_mv, sub_pel_mv_limits, var_params,
                 mv_cost_params, besterr, sse1, distortion, &has_better_mv);
  }

  // Do an additional search if the second iteration gives a better mv
  if (has_better_mv) {
    if (is_sub_pel_bv_valid(diag_bias_mv, cm, xd, xd->mi_row, xd->mi_col, bsize,
                            sub_pel_mv_limits, full_pel_mv_limits,
                            mv_cost_params->pb_mv_precision)) {
      check_better(xd, cm, &diag_bias_mv, best_mv, sub_pel_mv_limits,
                   var_params, mv_cost_params, besterr, sse1, distortion,
                   &has_better_mv);
    }
  }
}

// Search around best integer pixel position
int av2_find_best_sub_pixel_intraBC_dv(
    MACROBLOCKD *xd, const AV2_COMMON *const cm,
    const SUBPEL_MOTION_SEARCH_PARAMS *ms_params, MV start_mv, MV *bestmv,
    int *distortion, unsigned int *sse1, FullMvLimits *full_pel_mv_limits,
    BLOCK_SIZE bsize) {
  const int forced_stop = ms_params->forced_stop;
  const int iters_per_step = ms_params->iters_per_step;
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const SUBPEL_SEARCH_VAR_PARAMS *var_params = &ms_params->var_params;
  const SubpelMvLimits *sub_pel_mv_limits = &ms_params->mv_limits;
  assert(mv_cost_params->is_ibc_cost);
  assert(is_this_mv_precision_compliant(start_mv,
                                        mv_cost_params->pb_mv_precision));
  assert(is_sub_pel_bv_valid(start_mv, cm, xd, xd->mi_row, xd->mi_col, bsize,
                             sub_pel_mv_limits, full_pel_mv_limits,
                             mv_cost_params->pb_mv_precision));
  assert(av2_is_fullmv_in_range(full_pel_mv_limits,
                                get_fullmv_from_mv(&start_mv),
                                mv_cost_params->pb_mv_precision));

  // How many steps to take. A round of 0 means fullpel search only, 1 means
  // half-pel, and so on.

  const int round =
      (mv_cost_params->pb_mv_precision >= MV_PRECISION_ONE_PEL)
          ? AVMMIN(FULL_PEL - forced_stop,
                   mv_cost_params->pb_mv_precision - MV_PRECISION_ONE_PEL)
          : 0;

  int hstep = INIT_SUBPEL_STEP_SIZE;  // Step size, initialized to 4/8=1/2 pel

  unsigned int besterr = INT_MAX;

  *bestmv = start_mv;
  besterr = upsampled_setup_center_error(xd, cm, bestmv, var_params,
                                         mv_cost_params, sse1, distortion);

  // printf(" subpel_search_type = %d \n", var_params->subpel_search_type);

  // If forced_stop is FULL_PEL, return.
  if (!round) return besterr;

  for (int iter = 0; iter < round; ++iter) {
    MV iter_center_mv = *bestmv;

    int dummy = 0;
    unsigned int costs[4] = { INT_MAX, INT_MAX, INT_MAX, INT_MAX };
    const MV neighbor_mvs[4] = {
      { iter_center_mv.row, iter_center_mv.col - hstep },  // left
      { iter_center_mv.row, iter_center_mv.col + hstep },  // right
      { iter_center_mv.row - hstep, iter_center_mv.col },  // top
      { iter_center_mv.row + hstep, iter_center_mv.col }   // bottom
    };

    for (int k = 0; k < 4; k++) {
      if (is_sub_pel_bv_valid(neighbor_mvs[k], cm, xd, xd->mi_row, xd->mi_col,
                              bsize, sub_pel_mv_limits, full_pel_mv_limits,
                              mv_cost_params->pb_mv_precision)) {
        costs[k] = check_better(xd, cm, &neighbor_mvs[k], bestmv,
                                sub_pel_mv_limits, var_params, mv_cost_params,
                                &besterr, sse1, distortion, &dummy);
      }
    }

    const MV diag_step =
        get_best_diag_step(hstep, costs[0], costs[1], costs[2], costs[3]);
    const MV diag_mv = { iter_center_mv.row + diag_step.row,
                         iter_center_mv.col + diag_step.col };

    // Check the diagonal direction with the best mv
    if (is_sub_pel_bv_valid(diag_mv, cm, xd, xd->mi_row, xd->mi_col, bsize,
                            sub_pel_mv_limits, full_pel_mv_limits,
                            mv_cost_params->pb_mv_precision)) {
      check_better(xd, cm, &diag_mv, bestmv, sub_pel_mv_limits, var_params,
                   mv_cost_params, &besterr, sse1, distortion, &dummy);
    }

    // Check diagonal sub-pixel position
    if (!CHECK_MV_EQUAL(iter_center_mv, *bestmv) && iters_per_step > 1) {
      second_level_check_v2_intraBC(xd, cm, iter_center_mv, diag_step, bestmv,
                                    sub_pel_mv_limits, full_pel_mv_limits,
                                    var_params, mv_cost_params, &besterr, sse1,
                                    distortion, bsize);
    }
    hstep >>= 1;
  }

  return besterr;
}

int av2_refine_low_precision_intraBC_dv(
    MACROBLOCKD *xd, const AV2_COMMON *const cm,
    const SUBPEL_MOTION_SEARCH_PARAMS *ms_params, MV start_mv, MV *bestmv,
    int *distortion, unsigned int *sse1, FullMvLimits *full_pel_mv_limits,
    BLOCK_SIZE bsize) {
  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const SUBPEL_SEARCH_VAR_PARAMS *var_params = &ms_params->var_params;
  const SubpelMvLimits *sub_pel_mv_limits = &ms_params->mv_limits;
  assert(mv_cost_params->is_ibc_cost);
  assert(is_this_mv_precision_compliant(start_mv,
                                        mv_cost_params->pb_mv_precision));

  const int hstep =
      (1 << (MV_PRECISION_ONE_EIGHTH_PEL - mv_cost_params->pb_mv_precision));
  unsigned int besterr = INT_MAX;

  *bestmv = start_mv;
  if (is_sub_pel_bv_valid(start_mv, cm, xd, xd->mi_row, xd->mi_col, bsize,
                          sub_pel_mv_limits, full_pel_mv_limits,
                          mv_cost_params->pb_mv_precision)) {
    besterr = upsampled_setup_center_error(xd, cm, bestmv, var_params,
                                           mv_cost_params, sse1, distortion);
  }

  MV iter_center_mv = *bestmv;
  int num_of_search_steps = 3;
  for (int step = 0; step < num_of_search_steps; step++) {
    int best_site = -1;

    MV neighbor_mvs[8] = {
      { iter_center_mv.row, iter_center_mv.col - hstep },  // left
      { iter_center_mv.row, iter_center_mv.col + hstep },  // right
      { iter_center_mv.row - hstep, iter_center_mv.col },  // top
      { iter_center_mv.row + hstep, iter_center_mv.col },  // bottom
      { iter_center_mv.row + hstep, iter_center_mv.col - hstep },
      { iter_center_mv.row + hstep, iter_center_mv.col + hstep },
      { iter_center_mv.row - hstep, iter_center_mv.col - hstep },
      { iter_center_mv.row - hstep, iter_center_mv.col + hstep }
    };

    for (int k = 0; k < 8; k++) {
      MV this_mv = neighbor_mvs[k];
      assert(is_this_mv_precision_compliant(this_mv,
                                            mv_cost_params->pb_mv_precision));

      if (is_sub_pel_bv_valid(this_mv, cm, xd, xd->mi_row, xd->mi_col, bsize,
                              sub_pel_mv_limits, full_pel_mv_limits,
                              mv_cost_params->pb_mv_precision)) {
        unsigned int sse;
        unsigned int this_cost =
            upsampled_pref_error(xd, cm, &this_mv, var_params, &sse);
        this_cost += mv_err_cost(this_mv, mv_cost_params);
        if (this_cost < besterr) {
          besterr = this_cost;
          *bestmv = this_mv;
          best_site = k;
        }
      }
    }

    if (best_site == -1) {
      break;
    } else {
      iter_center_mv.row = bestmv->row;
      iter_center_mv.col = bestmv->col;
      assert(bestmv->row == neighbor_mvs[best_site].row);
      assert(bestmv->col == neighbor_mvs[best_site].col);
    }
  }

  return besterr;
}

// Note(yunqingwang): The following 2 functions are only used in the motion
// vector unit test, which return extreme motion vectors allowed by the MV
// limits.
// Returns the maximum MV.
int av2_return_max_sub_pixel_mv(MACROBLOCKD *xd, const AV2_COMMON *const cm,
                                const SUBPEL_MOTION_SEARCH_PARAMS *ms_params,
                                MV start_mv, MV *bestmv, int *distortion,
                                unsigned int *sse1,
                                int_mv *last_mv_search_list) {
  (void)xd;
  (void)cm;
  (void)start_mv;
  (void)sse1;
  (void)distortion;
  (void)last_mv_search_list;

  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;

  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const MvSubpelPrecision pb_mv_precision = mv_cost_params->pb_mv_precision;
  MV sub_mv_offset = { 0, 0 };
  get_phase_from_mv(start_mv, &sub_mv_offset, pb_mv_precision);
  bestmv->row = mv_limits->row_max;
  bestmv->col = mv_limits->col_max;
  MV diff = { 0, 0 };
  diff.row = bestmv->row - start_mv.row;
  diff.col = bestmv->col - start_mv.col;
  bool check_row =
      diff.row & ((1 << (MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision)) - 1);
  bool check_col =
      diff.col & ((1 << (MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision)) - 1);
  if (check_row) {
    bestmv->row -= abs(sub_mv_offset.row);
  }
  if (check_col) {
    bestmv->col -= abs(sub_mv_offset.col);
  }

  unsigned int besterr = 0;

  return besterr;
}

// Returns the minimum MV.
int av2_return_min_sub_pixel_mv(MACROBLOCKD *xd, const AV2_COMMON *const cm,
                                const SUBPEL_MOTION_SEARCH_PARAMS *ms_params,
                                MV start_mv, MV *bestmv, int *distortion,
                                unsigned int *sse1,
                                int_mv *last_mv_search_list) {
  (void)xd;
  (void)cm;
  (void)start_mv;
  (void)sse1;
  (void)distortion;
  (void)last_mv_search_list;

  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;

  const MV_COST_PARAMS *mv_cost_params = &ms_params->mv_cost_params;
  const MvSubpelPrecision pb_mv_precision = mv_cost_params->pb_mv_precision;
  MV sub_mv_offset = { 0, 0 };
  get_phase_from_mv(start_mv, &sub_mv_offset, pb_mv_precision);
  bestmv->row = mv_limits->row_min;
  bestmv->col = mv_limits->col_min;
  MV diff = { 0, 0 };
  diff.row = bestmv->row - start_mv.row;
  diff.col = bestmv->col - start_mv.col;
  bool check_row =
      diff.row & ((1 << (MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision)) - 1);
  bool check_col =
      diff.col & ((1 << (MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision)) - 1);
  if (check_row) {
    bestmv->row += abs(sub_mv_offset.row);
  }
  if (check_col) {
    bestmv->col += abs(sub_mv_offset.col);
  }

  return 0;
}

// Computes the cost of the current predictor by going through the whole
// av2_enc_build_inter_predictor pipeline. This is mainly used by warped mv
// during motion_mode_rd. We are going through the whole
// av2_enc_build_inter_predictor because we might have changed the interpolation
// filter, etc before motion_mode_rd is called.
static INLINE unsigned int compute_motion_cost(
    MACROBLOCKD *xd, const AV2_COMMON *const cm,
    const SUBPEL_MOTION_SEARCH_PARAMS *ms_params, BLOCK_SIZE bsize,
    const MV *this_mv, int compute_mvcost) {
  unsigned int mse;
  unsigned int sse;
  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;

  set_default_interp_filters(xd->mi[0], cm, xd, cm->features.interp_filter);
  av2_enc_build_inter_predictor(cm, xd, mi_row, mi_col, NULL, bsize,
                                AVM_PLANE_Y, AVM_PLANE_Y);

  const SUBPEL_SEARCH_VAR_PARAMS *var_params = &ms_params->var_params;
  const MSBuffers *ms_buffers = &var_params->ms_buffers;

  const uint16_t *const src = ms_buffers->src->buf;
  const int src_stride = ms_buffers->src->stride;
  const uint16_t *const dst = xd->plane[0].dst.buf;
  const int dst_stride = xd->plane[0].dst.stride;
  const avm_variance_fn_ptr_t *vfp = ms_params->var_params.vfp;

  mse = vfp->vf(dst, dst_stride, src, src_stride, &sse);
  if (compute_mvcost) {
    mse += mv_err_cost(*this_mv, &ms_params->mv_cost_params);
  }
  return mse;
}

// Macros to build bitmasks which help us avoid redundant computations
// during warp refinement (av2_refine_warped_mv and
// av2_refine_mv_for_warp_extend)
//
// To explain the idea here, imagine that on the first iteration of the
// loop below, we step rightwards. Then, on the second iteration, the neighbors
// to consider are:
//     . . .
//     0 1 .
//     . . .
// Where 0 is the initial search point, 1 is the best candidate found in the
// first iteration, and the dots are the other neighbors of point 1.
//
// Naively, we would now need to scan all 8 neighbors of point 1 (point 0 and
// the seven points marked with dots), and compare them to see where to move
// next. However, we already evaluated 5 of those 8 neighbors in the last
// iteration, and decided that they are worse than point 1. So we don't need
// to re-consider these points. We only really need to consider the three
// points which are adjacent to point 1 but *not* to point 0.
//
// As the algorithm goes on, there are other ways that redundant evaluations
// can happen, if the search path curls back around on itself.
//
// To avoid all possible redundancies, we'd have to build a set containing
// every point we have already checked, and this be quite expensive.
//
// So instead, we apply a 95%-effective solution with a much lower overhead:
// we prune out the points which were considered during the previous
// iteration, but we don't worry about any prior iteration. This can be done
// as follows:
//
// We build a static table, called neighbor_mask, which answers the question
// "if we moved in direction X last time, which neighbors are new, and which
//  were scanned last iteration?"
// Then we can query this table to quickly determine which points we need to
// evaluate, and which we can skip.
//
// To query the table, the logic is simply:
// neighbor_mask[i] & (1 << j) == "if we moved in direction i last iteration,
//                             do we need to scan neighbor j this iteration?"
#define NEIGHBOR_MASK4(a, b, c, d) (a | (b << 1) | (c << 2) | (d << 3))

#define NEIGHBOR_MASK8(a, b, c, d, e, f, g, h)                           \
  (a | (b << 1) | (c << 2) | (d << 3) | (e << 4) | (f << 5) | (g << 6) | \
   (h << 7))

static const warp_search_config warp_search_info[WARP_SEARCH_METHODS] = {
  // WARP_SEARCH_DIAMOND
  {
    .num_neighbors = 4,
    .neighbors = { { 0, -1 }, { 1, 0 }, { 0, 1 },   { -1, 0 } },
    .neighbor_mask = {
      // If we stepped left last time, consider all points except right
      NEIGHBOR_MASK4(1, 1, 0, 1),
      // If we stepped down last time, consider all points except up
      NEIGHBOR_MASK4(1, 1, 1, 0),
      // Stepped right last time
      NEIGHBOR_MASK4(0, 1, 1, 1),
      // Stepped up last time
      NEIGHBOR_MASK4(1, 0, 1, 1),
    },
  },
  // WARP_SEARCH_SQUARE
  {
    .num_neighbors = 8,
    .neighbors = { { 0, -1 }, { 1, 0 }, { 0, 1 },   { -1, 0 },
               { 1, -1 }, { 1, 1 }, { -1, -1 }, { -1, 1 } },
    .neighbor_mask = {
      // If we stepped left last time, then we only need to consider 3 points:
      // left, up+left, down+left
      NEIGHBOR_MASK8(1, 0, 0, 0, 1, 0, 1, 0),
      // If we stepped down last time, then we only need to consider 3 points:
      // down, down+left, down+right
      NEIGHBOR_MASK8(0, 1, 0, 0, 1, 1, 0, 0),
      // Stepped right last time
      NEIGHBOR_MASK8(0, 0, 1, 0, 0, 1, 0, 1),
      // Stepped up last time
      NEIGHBOR_MASK8(0, 0, 0, 1, 0, 0, 1, 1),

      // If we stepped down+left last time, then we need to consider 5 points:
      // down+left, left, up+left, down, down+right
      NEIGHBOR_MASK8(1, 1, 0, 0, 1, 1, 1, 0),
      // Stepped down+right last time
      NEIGHBOR_MASK8(0, 1, 1, 0, 1, 1, 0, 1),
      // Stepped up+left last time
      NEIGHBOR_MASK8(1, 0, 0, 1, 1, 0, 1, 1),
      // Stepped up+right last time
      NEIGHBOR_MASK8(0, 0, 1, 1, 0, 1, 1, 1),
    },
  },
};

// Checks if the warped motion vector refinement search can be terminated early.
static AVM_INLINE bool early_terminate_refine_warped_mv(
    uint64_t best_rd, uint64_t best_rd_prev, bool center_best_so_far,
    bool do_early_terminate) {
  if (center_best_so_far) return true;

  if (do_early_terminate && (best_rd > 0.95 * best_rd_prev)) return true;

  return false;
}

// Refines MV in a small range
unsigned int av2_refine_warped_mv(MACROBLOCKD *xd, const AV2_COMMON *const cm,
                                  const SUBPEL_MOTION_SEARCH_PARAMS *ms_params,
                                  BLOCK_SIZE bsize, const int *pts0,
                                  const int *pts_inref0, int total_samples,
                                  int8_t ref, WARP_SEARCH_METHOD search_method,
                                  int num_iterations,
                                  bool warp_mv_refine_early_term) {
  MB_MODE_INFO *mbmi = xd->mi[0];

  const MV *neighbors = warp_search_info[search_method].neighbors;
  const int num_neighbors = warp_search_info[search_method].num_neighbors;
  const uint8_t *neighbor_mask = warp_search_info[search_method].neighbor_mask;

  MV *best_mv = &mbmi->mv[ref].as_mv;
  WarpedMotionParams best_wm_params = mbmi->wm_params[ref];
  int best_num_proj_ref = mbmi->num_proj_ref[ref];
  unsigned int bestmse;
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;

  const int mv_shift =
      (MV_PRECISION_ONE_EIGHTH_PEL - ms_params->mv_cost_params.pb_mv_precision);

  // Calculate the center position's error
  assert(av2_is_subpelmv_in_range(mv_limits, *best_mv));
  bestmse = compute_motion_cost(xd, cm, ms_params, bsize, best_mv, 1);

  // MV search
  int pts[SAMPLES_ARRAY_SIZE], pts_inref[SAMPLES_ARRAY_SIZE];
  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;

  // First iteration always scans all neighbors
  uint8_t valid_neighbors = UINT8_MAX;
  unsigned int bestmse_prev = bestmse;

  for (int ite = 0; ite < num_iterations; ++ite) {
    int best_idx = -1;

    for (int idx = 0; idx < num_neighbors; ++idx) {
      if ((valid_neighbors & (1 << idx)) == 0) {
        continue;
      }

      unsigned int thismse;

      MV this_mv = { best_mv->row + neighbors[idx].row * (1 << mv_shift),
                     best_mv->col + neighbors[idx].col * (1 << mv_shift) };

      if (mbmi->use_amvd) {
        MV diff_mv = { this_mv.row - ms_params->mv_cost_params.ref_mv->row,
                       this_mv.col - ms_params->mv_cost_params.ref_mv->col };
        if (!check_mvd_valid_amvd(diff_mv)) continue;
      }

      if (av2_is_subpelmv_in_range(mv_limits, this_mv)) {
        memcpy(pts, pts0, total_samples * 2 * sizeof(*pts0));
        memcpy(pts_inref, pts_inref0, total_samples * 2 * sizeof(*pts_inref0));
        if (total_samples > 1) mbmi->num_proj_ref[ref] = total_samples;

        av2_find_projection(
            mbmi->num_proj_ref[ref], pts, pts_inref, bsize, this_mv,
            &mbmi->wm_params[ref], mi_row, mi_col,
            get_ref_scale_factors((AV2_COMMON *const)cm, mbmi->ref_frame[ref]));
        thismse = compute_motion_cost(xd, cm, ms_params, bsize, &this_mv, 1);

        if (thismse < bestmse) {
          best_idx = idx;
          best_wm_params = mbmi->wm_params[ref];
          best_num_proj_ref = mbmi->num_proj_ref[ref];
          bestmse = thismse;
        }
      }
    }

    if (best_idx >= 0) {
      best_mv->row += neighbors[best_idx].row * (1 << mv_shift);
      best_mv->col += neighbors[best_idx].col * (1 << mv_shift);
      valid_neighbors = neighbor_mask[best_idx];
    }

    if (early_terminate_refine_warped_mv(
            bestmse, bestmse_prev, (best_idx == -1), warp_mv_refine_early_term))
      break;

    bestmse_prev = bestmse;
  }

  mbmi->wm_params[ref] = best_wm_params;
  mbmi->num_proj_ref[ref] = best_num_proj_ref;
  return bestmse;
}

// This function check if the MV adjust is required  for MVD sign derivation
uint8_t need_mv_adjustment(MACROBLOCKD *xd, const AV2_COMMON *const cm,
                           MACROBLOCK *const x, MB_MODE_INFO *mbmi,
                           BLOCK_SIZE bsize, MV *mv_diffs, MV *ref_mvs,
                           MvSubpelPrecision pb_mv_precision,
                           int *num_signaled_mvd, int *start_signaled_mvd_idx,
                           int *num_nonzero_mvd) {
  uint16_t sum_mvd = 0;
  int last_ref = 0;
  int last_comp = 0;
  int num_nonzero_mvd_comp = 0;
  int precision_shift = MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision;
  int th_for_num_nonzero = get_derive_sign_nzero_th(mbmi);
  const int is_adaptive_mvd = enable_adaptive_mvd_resolution(cm, mbmi);
  const int jmvd_base_ref_list = get_joint_mvd_base_ref_list(cm, mbmi);

  if (num_signaled_mvd) *num_signaled_mvd = 0;
  if (start_signaled_mvd_idx) *start_signaled_mvd_idx = 0;

  if (mbmi->mode == WARPMV && mbmi->warpmv_with_mvd_flag) {
    WarpedMotionParams ref_warp_model =
        x->mbmi_ext
            ->warp_param_stack[av2_ref_frame_type(mbmi->ref_frame)]
                              [mbmi->warp_ref_idx]
            .wm_params;
    int_mv ref_mv = get_mv_from_wrl(xd, &ref_warp_model, mbmi->pb_mv_precision,
                                    bsize, xd->mi_col, xd->mi_row);
    ref_mvs[0] = ref_mv.as_mv;
    get_mvd_from_ref_mv(mbmi->mv[0].as_mv, ref_mv.as_mv, is_adaptive_mvd,
                        pb_mv_precision, &mv_diffs[0]);
    if (num_signaled_mvd) *num_signaled_mvd = 1;
    for (int comp = 0; comp < 2; comp++) {
      int this_mvd_comp = comp == 0 ? mv_diffs[0].row : mv_diffs[0].col;
      if (this_mvd_comp) {
        last_ref = 0;
        last_comp = comp;
        sum_mvd += (abs(this_mvd_comp) >> precision_shift);
        num_nonzero_mvd_comp++;
      }
    }
  } else if (have_newmv_in_each_reference(mbmi->mode)) {
    if (num_signaled_mvd) *num_signaled_mvd = 1 + has_second_ref(mbmi);
    for (int ref = 0; ref < 1 + has_second_ref(mbmi); ++ref) {
      const int_mv ref_mv = av2_get_ref_mv(x, ref);
      get_mvd_from_ref_mv(mbmi->mv[ref].as_mv, ref_mv.as_mv, is_adaptive_mvd,
                          pb_mv_precision, &mv_diffs[ref]);
      ref_mvs[ref] = ref_mv.as_mv;
      for (int comp = 0; comp < 2; comp++) {
        int this_mvd_comp = comp == 0 ? mv_diffs[ref].row : mv_diffs[ref].col;
        if (this_mvd_comp) {
          last_ref = ref;
          last_comp = comp;
          sum_mvd += (abs(this_mvd_comp) >> precision_shift);
          num_nonzero_mvd_comp++;
        }
      }
    }
  } else if (mbmi->mode == NEAR_NEWMV || mbmi->mode == NEAR_NEWMV_OPTFLOW ||
             (is_joint_mvd_coding_mode(mbmi->mode) &&
              jmvd_base_ref_list == 1)) {
    const int_mv ref_mv = av2_get_ref_mv(x, 1);
    get_mvd_from_ref_mv(mbmi->mv[1].as_mv, ref_mv.as_mv, is_adaptive_mvd,
                        pb_mv_precision, &mv_diffs[1]);
    ref_mvs[1] = ref_mv.as_mv;
    if (start_signaled_mvd_idx) *start_signaled_mvd_idx = 1;
    if (num_signaled_mvd) *num_signaled_mvd = 1;
    for (int comp = 0; comp < 2; comp++) {
      int this_mvd_comp = comp == 0 ? mv_diffs[1].row : mv_diffs[1].col;
      if (this_mvd_comp) {
        last_ref = 1;
        last_comp = comp;
        sum_mvd += (abs(this_mvd_comp) >> precision_shift);
        num_nonzero_mvd_comp++;
      }
    }
  } else if (mbmi->mode == NEW_NEARMV || mbmi->mode == NEW_NEARMV_OPTFLOW ||
             (is_joint_mvd_coding_mode(mbmi->mode) &&
              jmvd_base_ref_list == 0)) {
    const int_mv ref_mv = av2_get_ref_mv(x, 0);
    get_mvd_from_ref_mv(mbmi->mv[0].as_mv, ref_mv.as_mv, is_adaptive_mvd,
                        pb_mv_precision, &mv_diffs[0]);
    ref_mvs[0] = ref_mv.as_mv;
    if (num_signaled_mvd) *num_signaled_mvd = 1;
    for (int comp = 0; comp < 2; comp++) {
      int this_mvd_comp = comp == 0 ? mv_diffs[0].row : mv_diffs[0].col;
      if (this_mvd_comp) {
        last_ref = 0;
        last_comp = comp;
        sum_mvd += (abs(this_mvd_comp) >> precision_shift);
        num_nonzero_mvd_comp++;
      }
    }
  }

  *num_nonzero_mvd = num_nonzero_mvd_comp;
  if (num_nonzero_mvd_comp < th_for_num_nonzero) return 0;
  int last_mvd_comp_value =
      (last_comp == 0) ? mv_diffs[last_ref].row : mv_diffs[last_ref].col;
  assert(last_mvd_comp_value != 0);
  int last_sign = last_mvd_comp_value < 0;
  int sum_parity = sum_mvd & 0x1;
  return (last_sign == sum_parity) ? 0 : 1;
}

#define MAX_WARP_DELTA_ITERS_EXT 14
#define MAX_WARP_DELTA_ITERS 8
// This function is used to search the translational MV part of the warp model
// and only invoked when delta parameters are signaled for warp-delta mode.
static void refine_translational_mv(
    const AV2_COMMON *const cm, MACROBLOCKD *xd,
    const SUBPEL_MOTION_SEARCH_PARAMS *ms_params, MB_MODE_INFO *mbmi,
    WarpedMotionParams *params, WarpedMotionParams *base_params,
    WarpedMotionParams *best_wm_params, MV *best_mv,
    int warp_precision_idx_rate, const ModeCosts *mode_costs, int step_size,
    int max_coded_index, int num_neighbors, int num_mv_iterations,
    uint64_t *best_rd, const float cost_cmp_thr_speed) {
  static const MV neighbors[8] = { { 0, -1 }, { 1, 0 }, { 0, 1 },   { -1, 0 },
                                   { 1, -1 }, { 1, 1 }, { -1, -1 }, { -1, 1 } };

  const int mv_shift =
      (MV_PRECISION_ONE_EIGHTH_PEL - ms_params->mv_cost_params.pb_mv_precision);
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;
  const int error_per_bit = ms_params->mv_cost_params.mv_costs->errorperbit;

  // Load non-translational part of the warp model
  // This part will not be changed in the following loop,
  // and the shear part has already been calculated (and is known to
  // be valid), which saves us a lot of recalculation.

  // Cost up the non-translational part of the model. Again, this will
  // not change between iterations of the following loop
  int rate = warp_precision_idx_rate +
             av2_cost_model_param(mbmi, mode_costs, step_size, max_coded_index,
                                  base_params);

  for (int iterations = 0; iterations < num_mv_iterations; iterations++) {
    int best_idx = -1;
    for (int idx = 0; idx < num_neighbors; ++idx) {
      MV this_mv = { best_mv->row + neighbors[idx].row * (1 << mv_shift),
                     best_mv->col + neighbors[idx].col * (1 << mv_shift) };

      if (mbmi->use_amvd) {
        MV diff_mv = { this_mv.row - ms_params->mv_cost_params.ref_mv->row,
                       this_mv.col - ms_params->mv_cost_params.ref_mv->col };
        if (!check_mvd_valid_amvd(diff_mv)) continue;
      }

      if (av2_is_subpelmv_in_range(mv_limits, this_mv)) {
        // Update model and costs according to the motion vector which
        // is being tried out this iteration
        av2_set_warp_translation(xd->mi_row, xd->mi_col,
                                 mbmi->sb_type[PLANE_TYPE_Y], this_mv, params);

        unsigned int this_sse = compute_motion_cost(
            xd, cm, ms_params, mbmi->sb_type[PLANE_TYPE_Y], &this_mv, 1);
        uint64_t this_rd =
            this_sse + (int)ROUND_POWER_OF_TWO_64(
                           (int64_t)rate * error_per_bit,
                           RDDIV_BITS + AV2_PROB_COST_SHIFT - RD_EPB_SHIFT +
                               PIXEL_TRANSFORM_ERROR_SCALE);

        if (this_rd < *best_rd) {
          best_idx = idx;
          *best_wm_params = *params;
          if (cost_cmp_thr_speed != 0.f) {
            if (this_rd * cost_cmp_thr_speed >= *best_rd) {
              *best_rd = this_rd;
              break;
            }
          }
          *best_rd = this_rd;
        }
      }
    }

    if (best_idx >= 0) {
      // Commit to this motion vector
      best_mv->row += neighbors[best_idx].row * (1 << mv_shift);
      best_mv->col += neighbors[best_idx].col * (1 << mv_shift);
    } else {
      // Skip rest of the iterations if the center is the best one
      return;
    }
  }  // (int iterations = 0; iterations < 2; iterations++) {
}

// During searching of the warp-model in the encoder, a circular buffer is
// maintained to store previously searched warp models. Later on during the
// warp-model search, if there is any valid model is found from the buffer,
// refinement is done around that model.

// This function initialize the buffer to all models are invalid.
void reset_warp_stats_buffer(warp_mode_info_array *warp_stats) {
  warp_stats->model_count = 0;
  warp_stats->model_start_idx = 0;
  for (int k = 0; k < WARP_STATS_BUFFER_SIZE; k++) {
    warp_stats->warp_param_info[k].is_valid = 0;
  }
}

// At the end of the warp parameter search (end of the function
// av2_pick_warp_delta) the best warp model is inserted to the end of the
// buffer.
void update_warp_stats_buffer(const warp_mode_info *const this_warp_stats,
                              warp_mode_info_array *warp_stats) {
  warp_mode_info *queue = warp_stats->warp_param_info;
  const int start_idx = warp_stats->model_start_idx;
  const int count = warp_stats->model_count;

  // append new stats at end of the buffer, and update the count and start_idx
  // accordingly.
  const int idx = (start_idx + count) % WARP_STATS_BUFFER_SIZE;
  queue[idx] = *this_warp_stats;

  if (count < WARP_STATS_BUFFER_SIZE) {
    ++warp_stats->model_count;
  } else {
    ++warp_stats->model_start_idx;
  }
}

// At the beginning of the search, encoder check if there is any valid model
// found in the buffer. If the valid model is found return 1; otherwise return
// 0. If the valid model is found, this function output the cand_best_model.
static int get_valid_model_from_warp_stats_buffer(
    warp_mode_info_array *prev_best_models, MB_MODE_INFO *mbmi,
    warp_mode_info *cand_best_model) {
  if (!prev_best_models) return 0;

  warp_mode_info *queue = prev_best_models->warp_param_info;
  const int start_idx = prev_best_models->model_start_idx;
  const int count = prev_best_models->model_count;

  // Search the buffer to find the valid model
  for (int idx_bank = 0; idx_bank < count; ++idx_bank) {
    const int idx = (start_idx + count - 1 - idx_bank) % WARP_STATS_BUFFER_SIZE;
    MB_MODE_INFO *ref_mbmi = &queue[idx].mbmi_stats;
    int is_same_model_type = (ref_mbmi->warp_ref_idx == mbmi->warp_ref_idx) &&
                             (ref_mbmi->six_param_warp_model_flag ==
                              mbmi->six_param_warp_model_flag);

    if (mbmi->warp_precision_idx) {
      is_same_model_type &=
          ((mbmi->ref_mv_idx[0] == ref_mbmi->ref_mv_idx[0]) &&
           (ref_mbmi->warp_precision_idx == (mbmi->warp_precision_idx - 1)));
    }

    if (is_same_model_type && queue[idx].is_valid) {
      *cand_best_model = queue[idx];
      return 1;
    }
  }

  return 0;
}

uint64_t get_warp_delta_param_cost(
    const AV2_COMMON *const cm, MACROBLOCKD *xd, MB_MODE_INFO *mbmi,
    const SUBPEL_MOTION_SEARCH_PARAMS *ms_params, const ModeCosts *mode_costs,
    WarpedMotionParams *base_params, WarpedMotionParams *params,
    const struct scale_factors *sf, const BLOCK_SIZE bsize, int mi_row,
    int mi_col, const int_mv center_mv, MV *best_mv, int step_size,
    int max_coded_index, bool can_refine_mv, const int error_per_bit,
    const int warp_precision_idx_rate) {
  int rate;
  unsigned int sse;
  uint64_t rd;
  int valid;
  valid = av2_is_warp_model_reduced(params);
  av2_get_shear_params(params, sf);
  if (valid) {
    av2_set_warp_translation(mi_row, mi_col, bsize, center_mv.as_mv, params);
    rate = warp_precision_idx_rate +
           av2_cost_model_param(mbmi, mode_costs, step_size, max_coded_index,
                                base_params);
    sse = compute_motion_cost(xd, cm, ms_params, bsize, best_mv, can_refine_mv);
    rd = sse + (int)ROUND_POWER_OF_TWO_64((int64_t)rate * error_per_bit,
                                          RDDIV_BITS + AV2_PROB_COST_SHIFT -
                                              RD_EPB_SHIFT +
                                              PIXEL_TRANSFORM_ERROR_SCALE);
  } else {
    rd = UINT64_MAX;
  }
  return rd;
}

static AVM_INLINE void search_warp_translational_params(
    const AV2_COMMON *const cm, MACROBLOCKD *xd, MB_MODE_INFO *mbmi,
    const SUBPEL_MOTION_SEARCH_PARAMS *ms_params, const ModeCosts *mode_costs,
    const float cost_cmp_thr_speed, WarpedMotionParams *best_wm_params,
    WarpedMotionParams base_params, WarpedMotionParams *params, MV *best_mv,
    const int warp_precision_idx_rate, uint64_t *best_rd, int_mv *center_mv,
    int num_neighbors, int num_mv_iterations, int step_size,
    int max_coded_index, bool skip_mv_search) {
  bool can_refine_mv = (mbmi->mode == WARP_NEWMV);
  if (can_refine_mv && !skip_mv_search) {
    *params = *best_wm_params;
    refine_translational_mv(
        cm, xd, ms_params, mbmi, params, &base_params, best_wm_params, best_mv,
        warp_precision_idx_rate, mode_costs, step_size, max_coded_index,
        num_neighbors, num_mv_iterations, best_rd, cost_cmp_thr_speed);
    center_mv->as_mv = *best_mv;
  }
}

static AVM_INLINE void search_warp_delta_params(
    const AV2_COMMON *const cm, MACROBLOCKD *xd, MB_MODE_INFO *mbmi,
    const SUBPEL_MOTION_SEARCH_PARAMS *ms_params, const ModeCosts *mode_costs,
    const float cost_cmp_thr_speed, WarpedMotionParams *best_wm_params,
    WarpedMotionParams *base_params, WarpedMotionParams *params, MV *best_mv,
    const int warp_precision_idx_rate, const int error_per_bit,
    uint64_t *best_rd, int_mv center_mv, int step_size, int max_coded_index,
    int number_of_iterations, const int max_warp_delta_value,
    int param_index_test) {
  const BLOCK_SIZE bsize = mbmi->sb_type[PLANE_TYPE_Y];
  int mi_row = xd->mi_row;
  int mi_col = xd->mi_col;
  const struct scale_factors *sf =
      get_ref_scale_factors_const(cm, mbmi->ref_frame[0]);
  int delta;
  uint64_t inc_rd, dec_rd;
  bool can_refine_mv = (mbmi->mode == WARP_NEWMV);

  const float cost_cmp_thr = cost_cmp_thr_speed;
  for (int iter = 0; iter < number_of_iterations; iter++) {
    int center_best_so_far = 1;

    int param_index = param_index_test;
    // Try increasing the parameter
    *params = *best_wm_params;
    params->wmmat[param_index] += step_size;
    delta = params->wmmat[param_index] - base_params->wmmat[param_index];
    if (abs(delta) > max_warp_delta_value) {
      inc_rd = UINT64_MAX;
    } else {
      if (!mbmi->six_param_warp_model_flag) {
        params->wmmat[4] = -params->wmmat[3];
        params->wmmat[5] = params->wmmat[2];
      }
      inc_rd = get_warp_delta_param_cost(
          cm, xd, mbmi, ms_params, mode_costs, base_params, params, sf, bsize,
          mi_row, mi_col, center_mv, best_mv, step_size, max_coded_index,
          can_refine_mv, error_per_bit, warp_precision_idx_rate);
    }
    WarpedMotionParams inc_params = *params;

    // Try decreasing the parameter
    *params = *best_wm_params;
    params->wmmat[param_index] -= step_size;
    delta = params->wmmat[param_index] - base_params->wmmat[param_index];
    if (abs(delta) > max_warp_delta_value) {
      dec_rd = UINT64_MAX;
    } else {
      if (!mbmi->six_param_warp_model_flag) {
        params->wmmat[4] = -params->wmmat[3];
        params->wmmat[5] = params->wmmat[2];
      }
      dec_rd = get_warp_delta_param_cost(
          cm, xd, mbmi, ms_params, mode_costs, base_params, params, sf, bsize,
          mi_row, mi_col, center_mv, best_mv, step_size, max_coded_index,
          can_refine_mv, error_per_bit, warp_precision_idx_rate);
    }
    WarpedMotionParams dec_params = *params;

    // Pick the best parameter value at this level
    if (inc_rd < *best_rd) {
      if (dec_rd < inc_rd) {
        // Decreasing is best
        if (dec_rd * cost_cmp_thr < *best_rd) center_best_so_far = 0;
        *best_wm_params = dec_params;
        *best_rd = dec_rd;
      } else {
        // Increasing is best
        if (inc_rd * cost_cmp_thr < *best_rd) center_best_so_far = 0;
        *best_wm_params = inc_params;
        *best_rd = inc_rd;
      }
    } else if (dec_rd < *best_rd) {
      // Decreasing is best
      if (dec_rd * cost_cmp_thr < *best_rd) center_best_so_far = 0;
      *best_wm_params = dec_params;
      *best_rd = dec_rd;
    }

    if (center_best_so_far) {
      break;
    }
  }
}

// Returns 1 if able to select a good model, 0 if not
// TODO(rachelbarker):
// This function cannot use the same neighbor pruning used in the other warp
// search functions, due to the way that it alternates MV and warp parameter
// refinement. Need to revisit this function in phase 2 and revisit whether
// there is a good way to do something similar.
int av2_pick_warp_delta(
    const AV2_COMMON *const cm, MACROBLOCKD *xd, MB_MODE_INFO *mbmi,
    const SUBPEL_MOTION_SEARCH_PARAMS *ms_params, const ModeCosts *mode_costs,
    warp_mode_info_array *prev_best_models, WARP_CANDIDATE *warp_param_stack,
    const int fast_decoupled_search, bool early_term_warp_delta_refine) {
  WarpedMotionParams *params = &mbmi->wm_params[0];
  const BLOCK_SIZE bsize = mbmi->sb_type[PLANE_TYPE_Y];
  int mi_row = xd->mi_row;
  int mi_col = xd->mi_col;

  const struct scale_factors *sf =
      get_ref_scale_factors_const(cm, mbmi->ref_frame[0]);

  bool skip_mv_search = 0;
  const float cost_cmp_thr = fast_decoupled_search ? 1.005f : 0.f;
  int enable_fast_model_search = prev_best_models && mbmi->warp_precision_idx;
  // Note(rachelbarker): Technically we can refine MVs for the AMVDNEWMV mode
  // too, but it requires more complex logic for less payoff compared to
  // refinement for NEWMV. So we don't do that currently.
  bool can_refine_mv = (mbmi->mode == WARP_NEWMV);
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;

  WarpedMotionParams base_params;

  // Motion vector to use at the center of the block.
  // This is the MV which should be passed into av2_set_warp_translation()
  // to determine the translational part of the model, and may differ from
  // `best_mv`, which is the signaled MV (mbmi->mv[0]) and is passed into
  // compute_motion_cost() to calculate the motion vector cost.
  //
  // For (AMVD)NEWMV, this will be the same as mbmi->mv[0], and will need to
  // be updated if we refine that motion vector.
  // For NEARMV and GLOBALMV, this will be derived from the base warp model,
  // and may differ from mbmi->mv[0]. But in these cases it won't be refined.
  int_mv center_mv;

  av2_get_warp_base_params(cm, mbmi, &base_params, &center_mv,
                           warp_param_stack);

  MV *best_mv = &mbmi->mv[0].as_mv;
  WarpedMotionParams best_wm_params;
  int rate, sse;
  int delta;
  uint64_t best_rd, inc_rd, dec_rd;
  int valid;

  int num_neighbors = fast_decoupled_search ? 4 : 8;
  int num_mv_iterations = 1;
  const int error_per_bit = ms_params->mv_cost_params.mv_costs->errorperbit;

  int step_size = 0;
  int max_coded_index = 0;
  get_warp_model_steps(mbmi, &step_size, &max_coded_index);
  const int max_warp_delta_value = step_size * max_coded_index;
  WarpedMotionParams start_params = base_params;

  WarpedMotionParams prev_wm_params;
  if (enable_fast_model_search) {
    warp_mode_info *prev_best_model = NULL;

    warp_mode_info cand_best_model;
    if (get_valid_model_from_warp_stats_buffer(prev_best_models, mbmi,
                                               &cand_best_model)) {
      prev_best_model = &cand_best_model;
    }

    if (prev_best_model && prev_best_model->is_valid) {
      prev_wm_params = prev_best_model->prev_wm_params;

      for (int param_index = 2;
           param_index < (mbmi->six_param_warp_model_flag ? 6 : 4);
           param_index++) {
        int actual_delta =
            prev_wm_params.wmmat[param_index] - base_params.wmmat[param_index];
        int round_offset = step_size >> 1;
        int truncated_delta =
            ((abs(actual_delta) + round_offset) / step_size) * step_size;
        if (truncated_delta > max_warp_delta_value)
          truncated_delta = max_warp_delta_value;
        truncated_delta = actual_delta < 0 ? -truncated_delta : truncated_delta;
        prev_wm_params.wmmat[param_index] =
            truncated_delta + base_params.wmmat[param_index];
      }
      if (!mbmi->six_param_warp_model_flag) {
        prev_wm_params.wmmat[4] = -prev_wm_params.wmmat[3];
        prev_wm_params.wmmat[5] = prev_wm_params.wmmat[2];
      }
      start_params = prev_wm_params;

      if (can_refine_mv && mbmi->warp_precision_idx) {
        int_mv first_pass_start_mv = prev_best_model->mbmi_stats.mv[0];
        if (mbmi->pb_mv_precision < MV_PRECISION_HALF_PEL)
          lower_mv_precision(&first_pass_start_mv.as_mv, mbmi->pb_mv_precision);
        if (av2_is_subpelmv_in_range(mv_limits, first_pass_start_mv.as_mv)) {
          mbmi->mv[0] = first_pass_start_mv;
          best_mv->row = first_pass_start_mv.as_mv.row;
          best_mv->col = first_pass_start_mv.as_mv.col;
          center_mv = first_pass_start_mv;
          skip_mv_search = 1;  // Don't search MV if MV is already found
        }
      }

    } else {
      enable_fast_model_search = 0;
    }
  }

  int number_of_iterations = (max_coded_index >= WARP_DELTA_NUMSYMBOLS_LOW)
                                 ? MAX_WARP_DELTA_ITERS_EXT
                                 : MAX_WARP_DELTA_ITERS;

  if (enable_fast_model_search) {
    number_of_iterations = 2;
  }

  // Set up initial model by copying global motion model
  // and adjusting for the chosen motion vector
  params->wmtype = mbmi->six_param_warp_model_flag ? AFFINE : ROTZOOM;
  params->wmmat[2] = start_params.wmmat[2];
  params->wmmat[3] = start_params.wmmat[3];
  if (mbmi->six_param_warp_model_flag) {
    params->wmmat[4] = start_params.wmmat[4];
    params->wmmat[5] = start_params.wmmat[5];
  } else {
    params->wmmat[4] = -params->wmmat[3];
    params->wmmat[5] = params->wmmat[2];
  }
  av2_reduce_warp_model(params);
  av2_get_shear_params(params, sf);
  params->invalid = 0;

  const int warp_precision_idx_rate =
      mode_costs
          ->warp_precision_idx_cost[mbmi->sb_type[xd->tree_type == CHROMA_PART]]
                                   [mbmi->warp_precision_idx];

  av2_set_warp_translation(mi_row, mi_col, bsize, center_mv.as_mv, params);

  // Calculate initial error
  best_wm_params = *params;
  rate = warp_precision_idx_rate +
         av2_cost_model_param(mbmi, mode_costs, step_size, max_coded_index,
                              &base_params);
  sse = compute_motion_cost(xd, cm, ms_params, bsize, best_mv, can_refine_mv);
  best_rd = sse + (int)ROUND_POWER_OF_TWO_64((int64_t)rate * error_per_bit,
                                             RDDIV_BITS + AV2_PROB_COST_SHIFT -
                                                 RD_EPB_SHIFT +
                                                 PIXEL_TRANSFORM_ERROR_SCALE);

  // Refine model, by making a few passes through the available
  // parameters and trying to increase/decrease them
  if (!fast_decoupled_search) {
    uint64_t best_rd_prev = best_rd;
    for (int iter = 0; iter < number_of_iterations; iter++) {
      bool center_best_so_far = true;

      if (can_refine_mv && !skip_mv_search) {
        *params = best_wm_params;
        refine_translational_mv(cm, xd, ms_params, mbmi, params, &base_params,
                                &best_wm_params, best_mv,
                                warp_precision_idx_rate, mode_costs, step_size,
                                max_coded_index, num_neighbors,
                                num_mv_iterations, &best_rd, cost_cmp_thr);
        center_mv.as_mv = *best_mv;
      }

      for (int param_index = 2;
           param_index < (mbmi->six_param_warp_model_flag ? 6 : 4);
           param_index++) {
        // Try increasing the parameter
        *params = best_wm_params;
        params->wmmat[param_index] += step_size;
        delta = params->wmmat[param_index] - base_params.wmmat[param_index];
        if (abs(delta) > max_warp_delta_value) {
          inc_rd = UINT64_MAX;
        } else {
          if (!mbmi->six_param_warp_model_flag) {
            params->wmmat[4] = -params->wmmat[3];
            params->wmmat[5] = params->wmmat[2];
          }
          valid = av2_is_warp_model_reduced(params);
          av2_get_shear_params(params, sf);

          if (valid) {
            av2_set_warp_translation(mi_row, mi_col, bsize, center_mv.as_mv,
                                     params);
            rate = warp_precision_idx_rate +
                   av2_cost_model_param(mbmi, mode_costs, step_size,
                                        max_coded_index, &base_params);
            sse = compute_motion_cost(xd, cm, ms_params, bsize, best_mv,
                                      can_refine_mv);
            inc_rd = sse + (int)ROUND_POWER_OF_TWO_64(
                               (int64_t)rate * error_per_bit,
                               RDDIV_BITS + AV2_PROB_COST_SHIFT - RD_EPB_SHIFT +
                                   PIXEL_TRANSFORM_ERROR_SCALE);
          } else {
            inc_rd = UINT64_MAX;
          }
        }
        WarpedMotionParams inc_params = *params;

        // Try decreasing the parameter
        *params = best_wm_params;
        params->wmmat[param_index] -= step_size;
        delta = params->wmmat[param_index] - base_params.wmmat[param_index];
        if (abs(delta) > max_warp_delta_value) {
          dec_rd = UINT64_MAX;
        } else {
          if (!mbmi->six_param_warp_model_flag) {
            params->wmmat[4] = -params->wmmat[3];
            params->wmmat[5] = params->wmmat[2];
          }
          valid = av2_is_warp_model_reduced(params);
          av2_get_shear_params(params, sf);
          if (valid) {
            av2_set_warp_translation(mi_row, mi_col, bsize, center_mv.as_mv,
                                     params);
            rate = warp_precision_idx_rate +
                   av2_cost_model_param(mbmi, mode_costs, step_size,
                                        max_coded_index, &base_params);
            sse = compute_motion_cost(xd, cm, ms_params, bsize, best_mv,
                                      can_refine_mv);
            dec_rd = sse + (int)ROUND_POWER_OF_TWO_64(
                               (int64_t)rate * error_per_bit,
                               RDDIV_BITS + AV2_PROB_COST_SHIFT - RD_EPB_SHIFT +
                                   PIXEL_TRANSFORM_ERROR_SCALE);
          } else {
            dec_rd = UINT64_MAX;
          }
        }
        WarpedMotionParams dec_params = *params;

        // Pick the best parameter value at this level
        if (inc_rd < best_rd) {
          if (dec_rd < inc_rd) {
            // Decreasing is best
            best_wm_params = dec_params;
            best_rd = dec_rd;
            center_best_so_far = false;
          } else {
            // Increasing is best
            best_wm_params = inc_params;
            best_rd = inc_rd;
            center_best_so_far = false;
          }
        } else if (dec_rd < best_rd) {
          // Decreasing is best
          best_wm_params = dec_params;
          best_rd = dec_rd;
          center_best_so_far = false;
        } else {
          // Current is best
          // No need to change anything
        }
      }

      if (early_terminate_refine_warped_mv(best_rd, best_rd_prev,
                                           center_best_so_far,
                                           early_term_warp_delta_refine)) {
        break;
      }

      best_rd_prev = best_rd;
    }
  } else {
    search_warp_translational_params(
        cm, xd, mbmi, ms_params, mode_costs, cost_cmp_thr, &best_wm_params,
        base_params, params, best_mv, warp_precision_idx_rate, &best_rd,
        &center_mv, num_neighbors, num_mv_iterations, step_size,
        max_coded_index, skip_mv_search);
    search_warp_delta_params(cm, xd, mbmi, ms_params, mode_costs, cost_cmp_thr,
                             &best_wm_params, &base_params, params, best_mv,
                             warp_precision_idx_rate, error_per_bit, &best_rd,
                             center_mv, step_size, max_coded_index,
                             number_of_iterations, max_warp_delta_value, 2);
    search_warp_delta_params(cm, xd, mbmi, ms_params, mode_costs, cost_cmp_thr,
                             &best_wm_params, &base_params, params, best_mv,
                             warp_precision_idx_rate, error_per_bit, &best_rd,
                             center_mv, step_size, max_coded_index,
                             number_of_iterations, max_warp_delta_value, 3);
    if (mbmi->six_param_warp_model_flag) {
      search_warp_delta_params(
          cm, xd, mbmi, ms_params, mode_costs, cost_cmp_thr, &best_wm_params,
          &base_params, params, best_mv, warp_precision_idx_rate, error_per_bit,
          &best_rd, center_mv, step_size, max_coded_index, number_of_iterations,
          max_warp_delta_value, 4);
      search_warp_delta_params(
          cm, xd, mbmi, ms_params, mode_costs, cost_cmp_thr, &best_wm_params,
          &base_params, params, best_mv, warp_precision_idx_rate, error_per_bit,
          &best_rd, center_mv, step_size, max_coded_index, number_of_iterations,
          max_warp_delta_value, 5);
    }
  }

  if (prev_best_models) {
    warp_mode_info this_warp_stats;
    this_warp_stats.is_valid = 1;
    this_warp_stats.step_size = step_size;
    this_warp_stats.prev_wm_params = best_wm_params;
    this_warp_stats.mbmi_stats = *mbmi;
    update_warp_stats_buffer(&this_warp_stats, prev_best_models);
  }

  mbmi->wm_params[0] = best_wm_params;

  return 1;
}

// Returns 1 if able to select a good model, 0 if not
int av2_refine_mv_for_base_param_warp_model(
    const AV2_COMMON *const cm, MACROBLOCKD *xd, MB_MODE_INFO *mbmi,
    const MB_MODE_INFO_EXT *mbmi_ext,
    const SUBPEL_MOTION_SEARCH_PARAMS *ms_params,
    WARP_SEARCH_METHOD search_method, int num_iterations,
    bool warp_mv_refine_early_term) {
  WarpedMotionParams *params = &mbmi->wm_params[0];
  const BLOCK_SIZE bsize = mbmi->sb_type[PLANE_TYPE_Y];
  int mi_row = xd->mi_row;
  int mi_col = xd->mi_col;

  assert(IMPLIES(mbmi->warpmv_with_mvd_flag, mbmi->mode == WARPMV));

  bool can_refine_mv = (mbmi->mode == WARP_NEWMV ||
                        (mbmi->mode == WARPMV && mbmi->warpmv_with_mvd_flag));
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;

  // get the base parameters
  WarpedMotionParams base_params;
  int_mv center_mv;
  av2_get_warp_base_params(
      cm, mbmi, &base_params, &center_mv,
      mbmi_ext->warp_param_stack[av2_ref_frame_type(mbmi->ref_frame)]);

  *params = base_params;

  av2_set_warp_translation(mi_row, mi_col, bsize, center_mv.as_mv, params);
  av2_get_shear_params(params,
                       get_ref_scale_factors_const(cm, mbmi->ref_frame[0]));
  params->invalid = 0;

  // parameters are valid however, mv refinement is not supported
  if (!can_refine_mv) return 1;  // returning 1 means valid model is found

  WarpedMotionParams best_wm_params;
  int sse;
  uint64_t best_rd;
  MV *best_mv = &mbmi->mv[0].as_mv;

  const MV *neighbors = warp_search_info[search_method].neighbors;
  const int num_neighbors = warp_search_info[search_method].num_neighbors;
  const uint8_t *neighbor_mask = warp_search_info[search_method].neighbor_mask;

  const int mv_shift =
      (MV_PRECISION_ONE_EIGHTH_PEL - ms_params->mv_cost_params.pb_mv_precision);

  // Calculate initial error
  best_wm_params = *params;

  sse = compute_motion_cost(xd, cm, ms_params, bsize, best_mv, can_refine_mv);
  best_rd = sse;

  // First iteration always scans all neighbors
  uint8_t valid_neighbors = UINT8_MAX;
  uint64_t best_rd_prev = best_rd;

  for (int ite = 0; ite < num_iterations; ++ite) {
    int best_idx = -1;
    *params = base_params;  // best_wm_params;

    for (int idx = 0; idx < num_neighbors; ++idx) {
      if ((valid_neighbors & (1 << idx)) == 0) {
        continue;
      }

      MV this_mv = { best_mv->row + neighbors[idx].row * (1 << mv_shift),
                     best_mv->col + neighbors[idx].col * (1 << mv_shift) };

      if (mbmi->use_amvd) {
        MV diff_mv = { this_mv.row - ms_params->mv_cost_params.ref_mv->row,
                       this_mv.col - ms_params->mv_cost_params.ref_mv->col };
        if (!check_mvd_valid_amvd(diff_mv)) continue;
      }

      if (av2_is_subpelmv_in_range(mv_limits, this_mv)) {
        // Update model and costs according to the motion vector which
        // is being tried out this iteration
        av2_set_warp_translation(mi_row, mi_col, bsize, this_mv, params);
        av2_get_shear_params(
            params, get_ref_scale_factors_const(cm, mbmi->ref_frame[0]));

        unsigned int this_sse = compute_motion_cost(xd, cm, ms_params, bsize,
                                                    &this_mv, can_refine_mv);
        uint64_t this_rd = this_sse;

        if (this_rd < best_rd) {
          best_idx = idx;
          best_wm_params = *params;
          best_rd = this_rd;
        }
      }
    }

    if (best_idx >= 0) {
      // Commit to this motion vector
      best_mv->row += neighbors[best_idx].row * (1 << mv_shift);
      best_mv->col += neighbors[best_idx].col * (1 << mv_shift);
      center_mv.as_mv = *best_mv;
      valid_neighbors = neighbor_mask[best_idx];
    }

    if (early_terminate_refine_warped_mv(
            best_rd, best_rd_prev, (best_idx == -1), warp_mv_refine_early_term))
      break;

    best_rd_prev = best_rd;
  }

  mbmi->wm_params[0] = best_wm_params;

  return 1;
}

// Try to improve the motion vector over the one determined by NEWMV search,
// by running the full WARP_EXTEND prediction pipeline.
// For now, this uses the same method as av2_refine_warped_mv()
// TODO(rachelbarker): See if we can improve this and av2_refine_warped_mv().
void av2_refine_mv_for_warp_extend(const AV2_COMMON *cm, MACROBLOCKD *xd,
                                   const SUBPEL_MOTION_SEARCH_PARAMS *ms_params,
                                   bool neighbor_is_above, BLOCK_SIZE bsize,
                                   const WarpedMotionParams *neighbor_params,
                                   WARP_SEARCH_METHOD search_method,
                                   int num_iterations,
                                   bool warp_mv_refine_early_term) {
  MB_MODE_INFO *mbmi = xd->mi[0];

  const MV *neighbors = warp_search_info[search_method].neighbors;
  const int num_neighbors = warp_search_info[search_method].num_neighbors;
  const uint8_t *neighbor_mask = warp_search_info[search_method].neighbor_mask;

  const int mv_shift =
      (MV_PRECISION_ONE_EIGHTH_PEL - ms_params->mv_cost_params.pb_mv_precision);

  MV *best_mv = &mbmi->mv[0].as_mv;

  WarpedMotionParams best_wm_params = mbmi->wm_params[0];
  unsigned int bestmse;
  const SubpelMvLimits *mv_limits = &ms_params->mv_limits;

  // Before this function is called, motion_mode_rd will have selected a valid
  // warp model, and stored it into mbmi->wm_params, but we have not yet
  // actually built and evaluated the resulting prediction
  assert(av2_is_subpelmv_in_range(mv_limits, *best_mv));
  bestmse = compute_motion_cost(xd, cm, ms_params, bsize, best_mv, 1);

  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;

  // First iteration always scans all neighbors
  uint8_t valid_neighbors = UINT8_MAX;
  unsigned int bestmse_prev = bestmse;

  for (int ite = 0; ite < num_iterations; ++ite) {
    int best_idx = -1;

    for (int idx = 0; idx < num_neighbors; ++idx) {
      if ((valid_neighbors & (1 << idx)) == 0) {
        continue;
      }

      unsigned int thismse;

      MV this_mv = { best_mv->row + neighbors[idx].row * (1 << mv_shift),
                     best_mv->col + neighbors[idx].col * (1 << mv_shift) };

      if (mbmi->use_amvd) {
        MV diff_mv = { this_mv.row - ms_params->mv_cost_params.ref_mv->row,
                       this_mv.col - ms_params->mv_cost_params.ref_mv->col };
        if (!check_mvd_valid_amvd(diff_mv)) continue;
      }

      if (av2_is_subpelmv_in_range(mv_limits, this_mv)) {
        if (!av2_extend_warp_model(
                neighbor_is_above, bsize, &this_mv, mi_row, mi_col,
                neighbor_params, &mbmi->wm_params[0],
                get_ref_scale_factors_const(cm, mbmi->ref_frame[0]))) {
          thismse = compute_motion_cost(xd, cm, ms_params, bsize, &this_mv, 1);

          if (thismse < bestmse) {
            best_idx = idx;
            best_wm_params = mbmi->wm_params[0];
            bestmse = thismse;
          }
        }
      }
    }

    if (best_idx >= 0) {
      best_mv->row += neighbors[best_idx].row * (1 << mv_shift);
      best_mv->col += neighbors[best_idx].col * (1 << mv_shift);
      valid_neighbors = neighbor_mask[best_idx];
    }

    if (early_terminate_refine_warped_mv(
            bestmse, bestmse_prev, (best_idx == -1), warp_mv_refine_early_term))
      break;

    bestmse_prev = bestmse;
  }

  mbmi->wm_params[0] = best_wm_params;
}

// =============================================================================
//  Public cost function: mv_cost + pred error
// =============================================================================
int av2_get_mvpred_sse(const MV_COST_PARAMS *mv_cost_params,
                       const FULLPEL_MV best_mv,
                       const avm_variance_fn_ptr_t *vfp,
                       const struct buf_2d *src, const struct buf_2d *pre) {
  MV mv = get_mv_from_fullmv(&best_mv);
  MV sub_mv_offset = { 0, 0 };
  get_phase_from_mv(*mv_cost_params->ref_mv, &sub_mv_offset,
                    mv_cost_params->pb_mv_precision);
  if (mv_cost_params->pb_mv_precision >= MV_PRECISION_HALF_PEL) {
    mv.col += sub_mv_offset.col;
    mv.row += sub_mv_offset.row;
  }
  unsigned int sse, var;

  var = vfp->vf(src->buf, src->stride, get_buf_from_fullmv(pre, &best_mv),
                pre->stride, &sse);
  (void)var;
  return sse + mv_err_cost(mv, mv_cost_params);
}
