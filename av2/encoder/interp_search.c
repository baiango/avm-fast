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

#include "av2/common/pred_common.h"
#include "av2/encoder/interp_search.h"
#include "av2/encoder/model_rd.h"
#include "av2/encoder/rdopt_utils.h"
#include "av2/encoder/reconinter_enc.h"

#include <string.h>

#define INTERP_BUDGET_TILES 16
#define INTERP_BUDGET_REFS SINGLE_REF_FRAMES
typedef struct {
  uint32_t win_hist[SWITCHABLE_FILTERS - 1];
  uint8_t window_count[SWITCHABLE_FILTERS - 1];
  uint8_t cooldown[SWITCHABLE_FILTERS - 1];
} InterpRefBudget;
typedef struct {
  const void *tile_key;
  unsigned int frame_number;
  int valid;
  InterpRefBudget refs[INTERP_BUDGET_REFS];
} InterpTileBudget;
static InterpTileBudget g_interp_tile_budgets[INTERP_BUDGET_TILES];

static InterpTileBudget *get_interp_tile_budget(const TileDataEnc *tile_data,
                                                unsigned int frame_number) {
  const size_t slot = ((size_t)(uintptr_t)tile_data >> 5) &
                      (INTERP_BUDGET_TILES - 1);
  InterpTileBudget *budget = &g_interp_tile_budgets[slot];
  if (!budget->valid || budget->tile_key != (const void *)tile_data ||
      budget->frame_number != frame_number) {
    memset(budget, 0, sizeof(*budget));
    budget->tile_key = tile_data;
    budget->frame_number = frame_number;
    budget->valid = 1;
  }
  return budget;
}

// return mv_diff
static INLINE int is_interp_filter_good_match(
    const INTERPOLATION_FILTER_STATS *st, MB_MODE_INFO *const mi,
    int skip_level) {
  const int is_comp = has_second_ref(mi);
  int i;

  for (i = 0; i < 1 + is_comp; ++i) {
    if (st->ref_frames[i] != mi->ref_frame[i]) return INT_MAX;
  }

  if (skip_level == 1 && is_comp) {
    if (st->comp_type != mi->interinter_comp.type) return INT_MAX;
  }

  if (skip_level == 1) {
    // Threshold is zero at this level: only an exact MV match qualifies.
    for (i = 0; i < 1 + is_comp; ++i) {
      if (st->mv[i].as_int != mi->mv[i].as_int) return INT_MAX;
    }
    return 0;
  }

  int mv_diff = 0;
  for (i = 0; i < 1 + is_comp; ++i) {
    mv_diff += abs(st->mv[i].as_mv.row - mi->mv[i].as_mv.row) +
               abs(st->mv[i].as_mv.col - mi->mv[i].as_mv.col);
  }
  return mv_diff;
}

static INLINE int save_interp_filter_search_stat(
    MB_MODE_INFO *const mbmi, int64_t rd, unsigned int pred_sse,
    INTERPOLATION_FILTER_STATS *interp_filter_stats,
    int interp_filter_stats_idx, uint8_t *ref_index_list,
    uint8_t *ref_index_count) {
  if (interp_filter_stats_idx < MAX_INTERP_FILTER_STATS) {
    INTERPOLATION_FILTER_STATS stat = { mbmi->interp_fltr,
                                        { mbmi->mv[0], mbmi->mv[1] },
                                        { mbmi->ref_frame[0],
                                          mbmi->ref_frame[1] },
                                        mbmi->interinter_comp.type,
                                        rd,
                                        pred_sse };
    interp_filter_stats[interp_filter_stats_idx] = stat;
    const int ref_idx = COMPACT_INDEX0_NRS(mbmi->ref_frame[0]);
    assert(ref_idx >= 0 && ref_idx < SINGLE_REF_FRAMES);
    if ((unsigned int)ref_idx < SINGLE_REF_FRAMES) {
      ref_index_list[*ref_index_count] = (uint8_t)interp_filter_stats_idx;
      ++(*ref_index_count);
    }
    interp_filter_stats_idx++;
  }
  return interp_filter_stats_idx;
}

static INLINE int find_interp_filter_in_stats(
    MB_MODE_INFO *const mbmi, const INTERPOLATION_FILTER_STATS *interp_filter_stats,
    const uint8_t *ref_index_list, int ref_index_count, int skip_level) {
  // [skip_levels][single or comp]
  const int thr[2][2] = { { 0, 0 }, { 3, 7 } };
  const int is_comp = has_second_ref(mbmi);

  // Find good enough match.
  // TODO(yunqing): Separate single-ref mode and comp mode stats for fast
  // search.
  int best = INT_MAX;
  int match = -1;
  for (int k = 0; k < ref_index_count; ++k) {
    const int j = ref_index_list[k];
    const INTERPOLATION_FILTER_STATS *st = &interp_filter_stats[j];
    const int mv_diff = is_interp_filter_good_match(st, mbmi, skip_level);
    // Exact match is found.
    if (mv_diff == 0) {
      match = j;
      break;
    } else if (mv_diff < best && mv_diff <= thr[skip_level - 1][is_comp]) {
      best = mv_diff;
      match = j;
    }
  }

  if (match != -1) {
    mbmi->interp_fltr = interp_filter_stats[match].interp_fltr;
    return match;
  }
  return -1;  // no match result found
}

int av2_find_interp_filter_match(
    MB_MODE_INFO *const mbmi, const AV2_COMP *const cpi,
    const InterpFilter assign_filter, const int need_search,
    HandleInterModeArgs *args, MACROBLOCKD *xd) {
  int match_found_idx = -1;
  if (cpi->sf.interp_sf.use_interp_filter && need_search) {
    const int ref_idx = COMPACT_INDEX0_NRS(mbmi->ref_frame[0]);
    assert(ref_idx >= 0 && ref_idx < SINGLE_REF_FRAMES);
    if ((unsigned int)ref_idx < SINGLE_REF_FRAMES) {
      match_found_idx = find_interp_filter_in_stats(
          mbmi, args->interp_filter_stats,
          args->interp_filter_stats_by_ref[ref_idx],
          args->interp_filter_stats_ref_count[ref_idx],
          cpi->sf.interp_sf.use_interp_filter);
    }
  }

  if (!need_search || match_found_idx == -1)
    set_default_interp_filters(mbmi, &cpi->common, xd, assign_filter);
  return match_found_idx;
}

static INLINE void swap_dst_buf_range(MACROBLOCKD *xd,
                                       const BUFFER_SET *dst_bufs[2],
                                       int first_plane, int num_planes) {
  const BUFFER_SET *buf0 = dst_bufs[0];
  dst_bufs[0] = dst_bufs[1];
  dst_bufs[1] = buf0;
  for (int i = first_plane; i < num_planes; ++i) {
    xd->plane[i].dst.buf = dst_bufs[0]->plane[i];
    xd->plane[i].dst.stride = dst_bufs[0]->stride[i];
  }
}

static INLINE void swap_dst_buf(MACROBLOCKD *xd, const BUFFER_SET *dst_bufs[2],
                                int num_planes) {
  swap_dst_buf_range(xd, dst_bufs, 0, num_planes);
}

static INLINE int is_split_luma_uv(const MB_MODE_INFO *mbmi,
                                   int num_planes, int skip_pred) {
  // A chroma-only trial (luma phase integer) can keep the already-valid luma
  // destination while only the UV planes alternate. Compound diff-weight masks
  // couple the two predictions, so keep the coupled path there.
  return num_planes > 1 && skip_pred == INTERP_SKIP_LUMA_EVAL_CHROMA &&
         !(has_second_ref(mbmi) &&
           mbmi->interinter_comp.type == COMPOUND_DIFFWTD);
}

static INLINE int get_switchable_rate(MACROBLOCK *const x,
                                      const InterpFilter interp_fltr,
                                      const int ctx) {
  // When optical flow refinement is used, interp filter type is always set
  // to MULTITAP_SHARP, and thus is not switchable.
  assert(x->e_mbd.mi[0]->mode < NEAR_NEARMV_OPTFLOW);
  assert(!x->e_mbd.mi[0]->refinemv_flag);
  const int inter_filter_cost =
      x->mode_costs.switchable_interp_costs[ctx][interp_fltr];
  return SWITCHABLE_INTERP_RATE_FACTOR * inter_filter_cost;
}

// Build inter predictor and calculate model rd
// for a given plane.
static INLINE void interp_model_rd_eval(
    MACROBLOCK *const x, const AV2_COMP *const cpi, BLOCK_SIZE bsize,
    const BUFFER_SET *const orig_dst, int plane_from, int plane_to,
    RD_STATS *rd_stats, int is_skip_build_pred) {
  const AV2_COMMON *cm = &cpi->common;
  MACROBLOCKD *const xd = &x->e_mbd;
  const int direct_luma =
      plane_from == AVM_PLANE_Y && cpi->sf.interp_sf.skip_model_rd_uv;
  RD_STATS tmp_rd_stats;
  if (!direct_luma) av2_init_rd_stats(&tmp_rd_stats);

  // Skip inter predictor if the predictor is already available.
  if (!is_skip_build_pred) {
    const int mi_row = xd->mi_row;
    const int mi_col = xd->mi_col;
    av2_enc_build_inter_predictor(cm, xd, mi_row, mi_col, orig_dst, bsize,
                                  plane_from, plane_to);
  }

  // The chroma can have different bsize than luma, so they need to taken care
  // of separately.
  assert(IMPLIES(plane_from == AVM_PLANE_Y, plane_to == AVM_PLANE_Y));
  if (plane_from > AVM_PLANE_Y) {
    bsize = get_bsize_base(xd, xd->mi[0], AVM_PLANE_U);
  }

  RD_STATS *const out_stats = direct_luma ? rd_stats : &tmp_rd_stats;
  model_rd_for_sb_with_curvfit(
      cpi, bsize, x, xd, plane_from, plane_to, &out_stats->rate,
      &out_stats->dist, &out_stats->skip_txfm, &out_stats->sse, NULL, NULL,
      NULL);
  if (!direct_luma) av2_merge_rd_stats(rd_stats, &tmp_rd_stats);
}

// calculate the rdcost of given interpolation_filter
static INLINE int64_t interpolation_filter_rd(
    MACROBLOCK *const x, const AV2_COMP *const cpi,
    const TileDataEnc *tile_data, BLOCK_SIZE bsize,
    const BUFFER_SET *const orig_dst, int64_t *const rd,
    RD_STATS *rd_stats_luma, RD_STATS *rd_stats, int *const switchable_rate,
    const BUFFER_SET *dst_bufs[2], int filter_idx, const int switchable_ctx,
    const int skip_pred, const int zero_switchable_rate) {
  const AV2_COMMON *cm = &cpi->common;
  const InterpSearchFlags *interp_search_flags = &cpi->interp_search_flags;
  const int num_planes = av2_num_planes(cm);
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  RD_STATS this_rd_stats_luma, this_rd_stats;
  const InterpFilter last_best = mbmi->interp_fltr;
  mbmi->interp_fltr = filter_idx;
  const int tmp_rs =
      zero_switchable_rate
          ? 0
          : get_switchable_rate(x, mbmi->interp_fltr, switchable_ctx);

  int64_t min_rd = RDCOST(x->rdmult, tmp_rs, 0);
  if (min_rd > *rd) {
    mbmi->interp_fltr = last_best;
    return 0;
  }

  // When the skip masks cover every evaluated plane, alternate filters leave
  // the predictor and model statistics unchanged. Compare syntax prices
  // directly without touching destination buffers or RD_STATS.
  if (skip_pred == interp_search_flags->default_interp_skip_flags) {
    const int64_t tmp_rd =
        RDCOST(x->rdmult, tmp_rs + rd_stats->rate, rd_stats->dist);
    if (tmp_rd < *rd) {
      *rd = tmp_rd;
      *switchable_rate = tmp_rs;
      return 1;
    }
    mbmi->interp_fltr = last_best;
    return 0;
  }

  // Initialize rd_stats structures to default values.
  av2_init_rd_stats(&this_rd_stats_luma);
  this_rd_stats = *rd_stats_luma;

  (void)tile_data;

  assert((rd_stats_luma->rate >= 0) && (rd_stats->rate >= 0));
  assert((rd_stats_luma->dist >= 0) && (rd_stats->dist >= 0));
  assert((rd_stats_luma->sse >= 0) && (rd_stats->sse >= 0));
  assert((rd_stats_luma->skip_txfm == 0) || (rd_stats_luma->skip_txfm == 1));
  assert((rd_stats->skip_txfm == 0) || (rd_stats->skip_txfm == 1));
  assert((skip_pred >= 0) &&
         (skip_pred <= interp_search_flags->default_interp_skip_flags));

  // When skip_txfm pred is equal to default_interp_skip_flags,
  // skip both luma and chroma MC.
  // For mono-chrome images:
  // num_planes = 1 and cpi->default_interp_skip_flags = 1,
  // skip_pred = 1: skip both luma and chroma
  // skip_pred = 0: Evaluate luma and as num_planes=1,
  // skip chroma evaluation
  int tmp_skip_pred =
      (skip_pred == interp_search_flags->default_interp_skip_flags)
          ? INTERP_SKIP_LUMA_SKIP_CHROMA
          : skip_pred;
  assert(IMPLIES(tmp_skip_pred == INTERP_EVAL_LUMA_SKIP_CHROMA,
                 cpi->sf.interp_sf.skip_model_rd_uv));

  if (tmp_skip_pred == INTERP_SKIP_LUMA_SKIP_CHROMA) {
    // Both luma and chroma evaluations are skipped.
    this_rd_stats = *rd_stats;
  } else {
    // Evaluate Luma
    if (tmp_skip_pred == INTERP_EVAL_LUMA_EVAL_CHROMA ||
        tmp_skip_pred == INTERP_EVAL_LUMA_SKIP_CHROMA) {
      interp_model_rd_eval(x, cpi, bsize, orig_dst, AVM_PLANE_Y, AVM_PLANE_Y,
                           &this_rd_stats_luma, 0);
      this_rd_stats = this_rd_stats_luma;
#if CONFIG_COLLECT_RD_STATS == 3
      RD_STATS rd_stats_y;
      av2_pick_recursive_tx_size_type_yrd(cpi, x, &rd_stats_y, bsize,
                                          INT64_MAX);
      PrintPredictionUnitStats(cpi, tile_data, x, &rd_stats_y, bsize);
#endif  // CONFIG_COLLECT_RD_STATS == 3
    }
    // Evaluate Chroma
    if (tmp_skip_pred == INTERP_EVAL_LUMA_EVAL_CHROMA ||
        tmp_skip_pred == INTERP_SKIP_LUMA_EVAL_CHROMA) {
      for (int plane = 1; plane < num_planes; ++plane) {
        int64_t tmp_rd =
            RDCOST(x->rdmult, tmp_rs + this_rd_stats.rate, this_rd_stats.dist);
        if (tmp_rd >= *rd) {
          mbmi->interp_fltr = last_best;
          return 0;
        }
        interp_model_rd_eval(x, cpi, bsize, orig_dst, plane, plane,
                             &this_rd_stats, 0);
      }
    }
  }
  int64_t tmp_rd =
      RDCOST(x->rdmult, tmp_rs + this_rd_stats.rate, this_rd_stats.dist);

  const int split_luma_uv = is_split_luma_uv(mbmi, num_planes, skip_pred);
  if (tmp_rd < *rd) {
    *rd = tmp_rd;
    *switchable_rate = tmp_rs;
    if (skip_pred != interp_search_flags->default_interp_skip_flags) {
      if (skip_pred == INTERP_EVAL_LUMA_EVAL_CHROMA) {
        // Overwrite the data as current filter is the best one
        *rd_stats_luma = this_rd_stats_luma;
        *rd_stats = this_rd_stats;
        // As luma MC data is computed, no need to recompute after the search
        x->recalc_luma_mc_data = 0;
      } else if (skip_pred == INTERP_SKIP_LUMA_EVAL_CHROMA) {
        // As luma MC data is not computed, update of luma data can be skipped
        *rd_stats = this_rd_stats;
        if (!split_luma_uv) {
          // As luma MC data is not recomputed and current filter is the best,
          // indicate the possibility of recomputing MC data
          // If current buffer contains valid MC data, toggle to indicate that
          // luma MC data needs to be recomputed
          x->recalc_luma_mc_data ^= 1;
        }
      }
      if (split_luma_uv) {
        swap_dst_buf_range(xd, dst_bufs, 1, num_planes);
      } else {
        swap_dst_buf(xd, dst_bufs, num_planes);
      }
    }
    return 1;
  }
  mbmi->interp_fltr = last_best;
  return 0;
}

static INLINE int filter_axis_taps_equal(InterpFilter f0, InterpFilter f1,
                                         int axis_size, int phase) {
  if (f0 == f1) return 1;
  const InterpFilterParams *p0 =
      av2_get_interp_filter_params_with_block_size(f0, axis_size);
  const InterpFilterParams *p1 =
      av2_get_interp_filter_params_with_block_size(f1, axis_size);
  if (p0->filter_ptr == p1->filter_ptr && p0->taps == p1->taps) return 1;
  const int taps = AVMMIN(p0->taps, p1->taps);
  const int16_t *k0 = p0->filter_ptr + p0->taps * phase;
  const int16_t *k1 = p1->filter_ptr + p1->taps * phase;
  for (int i = 0; i < taps; ++i) {
    if (k0[i] != k1[i]) return 0;
  }
  return 1;
}

// Return 1 when two filter labels generate identical predictors for every
// reference and evaluated plane at the current block size and MV phases.
static INLINE int interp_filter_maps_equal(const AV2_COMMON *cm,
                                           const MACROBLOCKD *xd,
                                           const MB_MODE_INFO *mbmi,
                                           InterpFilter f0, InterpFilter f1,
                                           int check_chroma) {
  if (f0 == f1) return 1;
  const int is_comp = has_second_ref(mbmi);
  for (int ref = 0; ref < 1 + is_comp; ++ref) {
    const struct scale_factors *const sf =
        get_ref_scale_factors_const(cm, mbmi->ref_frame[ref]);
    if (av2_is_scaled(sf)) return 0;
  }
  const int num_planes = check_chroma ? av2_num_planes(cm) : 1;
  for (int ref = 0; ref < 1 + is_comp; ++ref) {
    for (int plane = 0; plane < num_planes; ++plane) {
      const struct macroblockd_plane *const pd = &xd->plane[plane];
      const MV mv_q4 = clamp_mv_to_umv_border_sb(
          xd, &mbmi->mv[ref].as_mv, pd->width, pd->height, 0,
          pd->subsampling_x, pd->subsampling_y);
      if (!filter_axis_taps_equal(f0, f1, pd->width,
                                  mv_q4.col & SUBPEL_MASK) ||
          !filter_axis_taps_equal(f0, f1, pd->height,
                                  mv_q4.row & SUBPEL_MASK))
        return 0;
    }
  }
  return 1;
}

// Find the best interp filter if dual_interp_filter = 0
static INLINE void find_best_non_dual_interp_filter(
    MACROBLOCK *const x, const AV2_COMP *const cpi,
    const TileDataEnc *tile_data, BLOCK_SIZE bsize,
    const BUFFER_SET *const orig_dst, int64_t *const rd, RD_STATS *rd_stats_y,
    RD_STATS *rd_stats, int *const switchable_rate,
    const BUFFER_SET *dst_bufs[2], const int switchable_ctx, const int skip_ver,
    const int skip_hor, const int zero_switchable_rate,
    const int skip_filter_mask) {
  const AV2_COMMON *const cm = &cpi->common;
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  const int num_planes = av2_num_planes(cm);
  const int skip_pred = (skip_hor & skip_ver);
  const int default_skip_flags =
      cpi->interp_search_flags.default_interp_skip_flags;
  const InterpFilter def_filter = mbmi->interp_fltr;
  const RD_STATS def_rd_stats_luma = *rd_stats_y;
  const int default_rs = *switchable_rate;
  const int64_t default_residual =
      RDCOST(x->rdmult, rd_stats->rate, rd_stats->dist);
  const int high_qp = cm->quant_params.base_qindex >= 180;
  int default_slot = 1;
  for (int i = EIGHTTAP_REGULAR + 1; i < SWITCHABLE_FILTERS; ++i) {
    if (skip_filter_mask & (1 << i)) continue;
    const int tmp_rs =
        zero_switchable_rate
            ? 0
            : get_switchable_rate(x, (InterpFilter)i, switchable_ctx);
    if (high_qp) {
      const int64_t added =
          RDCOST(x->rdmult, tmp_rs, 0) - RDCOST(x->rdmult, default_rs, 0);
      if (added * 4 > default_residual * 3) continue;
    }
    if (skip_pred == INTERP_EVAL_LUMA_SKIP_CHROMA &&
        interp_filter_maps_equal(cm, xd, mbmi, def_filter, (InterpFilter)i,
                                 !cpi->sf.interp_sf.skip_model_rd_uv)) {
      const int64_t min_rd = RDCOST(x->rdmult, tmp_rs, 0);
      if (min_rd > *rd) continue;
      const int64_t tmp_rd = RDCOST(x->rdmult,
                                    tmp_rs + def_rd_stats_luma.rate,
                                    def_rd_stats_luma.dist);
      if (tmp_rd < *rd) {
        *rd = tmp_rd;
        *switchable_rate = tmp_rs;
        mbmi->interp_fltr = (InterpFilter)i;
        // The reused predictor bytes are the default filter's buffer. Keep
        // that buffer as the winner and only swap when it is the current
        // destination slot.
        if (default_slot == 0) {
          swap_dst_buf(xd, dst_bufs, num_planes);
          default_slot = 1;
        }
      }
      continue;
    }
    if (interpolation_filter_rd(x, cpi, tile_data, bsize, orig_dst, rd,
                                rd_stats_y, rd_stats, switchable_rate,
                                dst_bufs, i, switchable_ctx, skip_pred,
                                zero_switchable_rate) &&
        skip_pred != default_skip_flags) {
      default_slot ^= 1;
    }
  }
}

static INLINE void calc_interp_skip_pred_flag(MACROBLOCK *const x,
                                              const AV2_COMP *const cpi,
                                              int *skip_hor, int *skip_ver) {
  const AV2_COMMON *cm = &cpi->common;
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  const int num_planes = av2_num_planes(cm);
  const int is_compound = has_second_ref(mbmi);
  assert(is_intrabc_block(mbmi, xd->tree_type) == 0);
  // For unscaled 4:2:0, luma and chroma clamp limits can be intersected once
  // in 1/8-pel units. A vector inside both intervals keeps its subpel phase in
  // the original Q3 components, so integrality is just a pair of bit masks.
  const int fast_420 =
      num_planes > 2 && xd->plane[0].subsampling_x == 0 &&
      xd->plane[0].subsampling_y == 0 && xd->plane[1].subsampling_x == 1 &&
      xd->plane[1].subsampling_y == 1;
  int mv_col_min = 0, mv_col_max = -1;
  int mv_row_min = 0, mv_row_max = -1;
  if (fast_420) {
    const int luma_w = (AVM_INTERP_EXTEND + xd->plane[0].width)
                       << (SUBPEL_BITS - 1);
    const int luma_h = (AVM_INTERP_EXTEND + xd->plane[0].height)
                       << (SUBPEL_BITS - 1);
    const int chroma_w =
        (AVM_INTERP_EXTEND + xd->plane[1].width) << SUBPEL_BITS;
    const int chroma_h =
        (AVM_INTERP_EXTEND + xd->plane[1].height) << SUBPEL_BITS;
    mv_col_min = AVMMAX(xd->mb_to_left_edge - luma_w,
                        xd->mb_to_left_edge - chroma_w);
    mv_col_max = AVMMIN(xd->mb_to_right_edge + luma_w - (SUBPEL_SHIFTS >> 1),
                        xd->mb_to_right_edge + chroma_w - SUBPEL_SHIFTS);
    mv_row_min = AVMMAX(xd->mb_to_top_edge - luma_h,
                        xd->mb_to_top_edge - chroma_h);
    mv_row_max = AVMMIN(xd->mb_to_bottom_edge + luma_h - (SUBPEL_SHIFTS >> 1),
                        xd->mb_to_bottom_edge + chroma_h - SUBPEL_SHIFTS);
  }
  for (int ref = 0; ref < 1 + is_compound; ++ref) {
    const struct scale_factors *const sf =
        get_ref_scale_factors_const(cm, mbmi->ref_frame[ref]);
    // TODO(any): Refine skip flag calculation considering scaling
    if (av2_is_scaled(sf)) {
      *skip_hor = 0;
      *skip_ver = 0;
      break;
    }
    const MV mv = mbmi->mv[ref].as_mv;
    if (fast_420 && mv.col >= mv_col_min && mv.col <= mv_col_max &&
        mv.row >= mv_row_min && mv.row <= mv_row_max) {
      const int skip_hor_plane =
          (((unsigned int)mv.col & 7u) == 0) |
          ((((unsigned int)mv.col & 15u) == 0) << 1);
      const int skip_ver_plane =
          (((unsigned int)mv.row & 7u) == 0) |
          ((((unsigned int)mv.row & 15u) == 0) << 1);
      *skip_hor &= skip_hor_plane;
      *skip_ver &= skip_ver_plane;
    } else {
      int skip_hor_plane = 0;
      int skip_ver_plane = 0;
      for (int plane_idx = 0; plane_idx < AVMMAX(1, (num_planes - 1));
           ++plane_idx) {
        struct macroblockd_plane *const pd = &xd->plane[plane_idx];
        const int bw = pd->width;
        const int bh = pd->height;
        const MV mv_q4 = clamp_mv_to_umv_border_sb(
            xd, &mv, bw, bh, 0, pd->subsampling_x, pd->subsampling_y);
        const int sub_x = (mv_q4.col & SUBPEL_MASK) << SCALE_EXTRA_BITS;
        const int sub_y = (mv_q4.row & SUBPEL_MASK) << SCALE_EXTRA_BITS;
        skip_hor_plane |= ((sub_x == 0) << plane_idx);
        skip_ver_plane |= ((sub_y == 0) << plane_idx);
      }
      *skip_hor &= skip_hor_plane;
      *skip_ver &= skip_ver_plane;
    }
    // It is not valid that "luma MV is sub-pel, whereas chroma MV is not"
    assert(*skip_hor != 2);
    assert(*skip_ver != 2);
    // Zero is absorbing under the intersection above.
    if (*skip_hor == 0 && *skip_ver == 0) break;
  }
  // When compond prediction type is compound segment wedge, luma MC and chroma
  // MC need to go hand in hand as mask generated during luma MC is reuired for
  // chroma MC. If skip_hor = 0 and skip_ver = 1, mask used for chroma MC during
  // vertical filter decision may be incorrect as temporary MC evaluation
  // overwrites the mask. Make skip_ver as 0 for this case so that mask is
  // populated during luma MC
  if (is_compound && mbmi->interinter_comp.type == COMPOUND_DIFFWTD) {
    assert(mbmi->comp_group_idx == 1);
    if (*skip_hor == 0 && *skip_ver == 1) *skip_ver = 0;
  }

  // Configure flags to skip chroma RD evaluation when skip_model_rd_uv is
  // enabled
  if (cpi->sf.interp_sf.skip_model_rd_uv && num_planes > 1) {
    *skip_hor |= INTERP_EVAL_LUMA_SKIP_CHROMA;
    *skip_ver |= INTERP_EVAL_LUMA_SKIP_CHROMA;
  }
}

/*!\brief AV2 interpolation filter search
 *
 * \ingroup inter_mode_search
 *
 * \param[in]     cpi               Top-level encoder structure.
 * \param[in]     tile_data         Pointer to struct holding adaptive
 *                                  data/contexts/models for the tile during
 *                                  encoding.
 * \param[in]     x                 Pointer to struc holding all the data for
 *                                  the current macroblock.
 * \param[in]     bsize             Current block size.
 * \param[in]     tmp_dst           A temporary prediction buffer to hold a
 *                                  computed prediction.
 * \param[in,out] orig_dst          A prediction buffer to hold a computed
 *                                  prediction. This will eventually hold the
 *                                  final prediction, and the tmp_dst info will
 *                                  be copied here.
 * \param[in,out] rd                The RD cost associated with the selected
 *                                  interpolation filter parameters.
 * \param[in,out] switchable_rate   The rate associated with using a SWITCHABLE
 *                                  filter mode.
 * \param[in,out] skip_build_pred   Indicates whether or not to build the inter
 *                                  predictor. If this is 3, the inter predictor
 *                                  has already been built and thus we can avoid
 *                                  repeating computation.
 * \param[in]     args              HandleInterModeArgs struct holding
 *                                  miscellaneous arguments for inter mode
 *                                  search. See the documentation for this
 *                                  struct for a description of each member.
 * \param[in]     ref_best_rd       Best RD found so far for this block.
 *                                  It is used for early termination of this
 *                                  search if the RD exceeds this value.
 *
 * \return Returns INT64_MAX if the filter parameters are invalid and the
 * current motion mode being tested should be skipped. It returns 0 if the
 * parameter search is a success.
 */
int64_t av2_interpolation_filter_search(
    MACROBLOCK *const x, const AV2_COMP *const cpi,
    const TileDataEnc *tile_data, BLOCK_SIZE bsize,
    const BUFFER_SET *const tmp_dst, const BUFFER_SET *const orig_dst,
    int64_t *const rd, int *const switchable_rate, int *skip_build_pred,
    HandleInterModeArgs *args, int64_t ref_best_rd) {
  const AV2_COMMON *cm = &cpi->common;
  const InterpSearchFlags *interp_search_flags = &cpi->interp_search_flags;
  const int num_planes = av2_num_planes(cm);
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  const int need_search = av2_is_interp_needed(cm, xd);
  const int ref_frame = COMPACT_INDEX0_NRS(xd->mi[0]->ref_frame[0]);
  const int skip_model_rd_uv = cpi->sf.interp_sf.skip_model_rd_uv;
  RD_STATS rd_stats_luma, rd_stats;

  if (mbmi->mode == WARPMV) return 0;

  int match_found_idx = -1;
  const InterpFilter assign_filter = cm->features.interp_filter;

  match_found_idx = av2_find_interp_filter_match(mbmi, cpi, assign_filter,
                                                 need_search, args, xd);

  if (match_found_idx != -1) {
    *rd = args->interp_filter_stats[match_found_idx].rd;
    x->pred_sse[ref_frame] =
        args->interp_filter_stats[match_found_idx].pred_sse;
    *skip_build_pred = INTERP_EVAL_LUMA_EVAL_CHROMA;
    return 0;
  }

  // Direct luma model evaluation overwrites every live statistic; only the
  // bytes not read by this search are cleared here.
  if (skip_model_rd_uv) {
    rd_stats_luma.rdcost = 0;
    rd_stats_luma.zero_rate = 0;
  } else {
    av2_init_rd_stats(&rd_stats_luma);
    if (num_planes > 1) av2_init_rd_stats(&rd_stats);
  }

  const int zero_switchable_rate =
      opfl_allowed_cur_pred_mode(cm, xd, mbmi) || mbmi->refinemv_flag ||
      is_tip_ref_frame(mbmi->ref_frame[0]);
  int switchable_ctx = 0;
  *switchable_rate =
      zero_switchable_rate
          ? 0
          : get_switchable_rate(
                x, mbmi->interp_fltr,
                switchable_ctx = av2_get_pred_context_switchable_interp(xd));

  // Do MC evaluation for default filter_type.
  // Luma MC
  interp_model_rd_eval(x, cpi, bsize, orig_dst, AVM_PLANE_Y, AVM_PLANE_Y,
                       &rd_stats_luma, *skip_build_pred);

#if CONFIG_COLLECT_RD_STATS == 3
  RD_STATS rd_stats_y;
  av2_pick_recursive_tx_size_type_yrd(cpi, x, &rd_stats_y, bsize, INT64_MAX);
  PrintPredictionUnitStats(cpi, tile_data, x, &rd_stats_y, bsize);
#endif  // CONFIG_COLLECT_RD_STATS == 3
  // Chroma MC
  if (num_planes > 1 && !skip_model_rd_uv) {
    interp_model_rd_eval(x, cpi, bsize, orig_dst, AVM_PLANE_U, AVM_PLANE_V,
                         &rd_stats, *skip_build_pred);
    av2_merge_rd_stats(&rd_stats, &rd_stats_luma);
  } else {
    rd_stats = rd_stats_luma;
  }
  *skip_build_pred = num_planes > 1 && skip_model_rd_uv
                         ? INTERP_SKIP_LUMA_EVAL_CHROMA
                         : INTERP_SKIP_LUMA_SKIP_CHROMA;

  assert(rd_stats.rate >= 0);

  *rd = RDCOST(x->rdmult, *switchable_rate + rd_stats.rate, rd_stats.dist);
  x->pred_sse[ref_frame] = (unsigned int)(rd_stats_luma.sse >> 4);

  // Dry pass: keep the default interpolation filter instead of searching for
  // one. The prediction above was already built with it.
  if (x->apply_dry_pass_shortcuts) {
    return 0;
  }

  if (assign_filter != SWITCHABLE || match_found_idx != -1) {
    return 0;
  }
  if (!need_search) {
    assert(mbmi->interp_fltr ==
           ((opfl_allowed_cur_pred_mode(cm, xd, mbmi) || mbmi->refinemv_flag ||
             is_tip_ref_frame(mbmi->ref_frame[0]))
                ? MULTITAP_SHARP
                : EIGHTTAP_REGULAR));
    return 0;
  }

  // When both neighbors agree with the default filter and the default luma
  // residual is below one level per pixel, avoid the alternative filter trials
  // and keep the already evaluated default result.
  if (!has_second_ref(mbmi)) {
    const int num_pix = 1 << num_pels_log2_lookup[bsize];
    if ((rd_stats_luma.sse >> 4) < (int64_t)num_pix) {
      const struct scale_factors *const sf =
          get_ref_scale_factors_const(cm, mbmi->ref_frame[0]);
      if (!av2_is_scaled(sf)) {
        const MV_REFERENCE_FRAME ref_frame = mbmi->ref_frame[0];
        const MB_MODE_INFO *const nb0 = xd->neighbors[0];
        const MB_MODE_INFO *const nb1 = xd->neighbors[1];
        const int match0 =
            nb0 && (nb0->ref_frame[0] == ref_frame ||
                    nb0->ref_frame[1] == ref_frame) &&
            nb0->interp_fltr == mbmi->interp_fltr;
        const int match1 =
            nb1 && (nb1->ref_frame[0] == ref_frame ||
                    nb1->ref_frame[1] == ref_frame) &&
            nb1->interp_fltr == mbmi->interp_fltr;
        if (match0 && match1) {
          return 0;
        }
      }
    }
  }
  if (args->modelled_rd != NULL) {
    int use_default_filter = mbmi->refinemv_flag ||
                             opfl_allowed_cur_pred_mode(cm, xd, mbmi) ||
                             is_tip_ref_frame(mbmi->ref_frame[0]);
    if (has_second_ref(mbmi) && !use_default_filter) {
      MV_REFERENCE_FRAME *refs = mbmi->ref_frame;
      const int mode0 = compound_ref0_mode(mbmi->mode);
      const int mode1 = compound_ref1_mode(mbmi->mode);
      const int64_t mrd =
          AVMMIN(args->modelled_rd[mode0][get_ref_mv_idx(mbmi, 0)][refs[0]],
                 args->modelled_rd[mode1][get_ref_mv_idx(mbmi, 1)][refs[1]]);

      if ((*rd >> 1) > mrd && ref_best_rd < INT64_MAX) {
        return INT64_MAX;
      }
    }
  }

  // On unboosted low-gradient single-reference blocks with a near-integer
  // one-axis phase, the alternate filters rarely change the prediction. Keep
  // the default regular filter when it already has the lowest syntax price.
  if (!has_second_ref(mbmi) && !frame_is_kf_gf_arf(cpi) &&
      x->source_variance < 128) {
    const struct scale_factors *const sf =
        get_ref_scale_factors_const(cm, mbmi->ref_frame[0]);
    if (!av2_is_scaled(sf)) {
      const int pc = mbmi->mv[0].as_mv.col & 7;
      const int pr = mbmi->mv[0].as_mv.row & 7;
      const int near_c = (pc == 1 || pc == 7);
      const int near_r = (pr == 1 || pr == 7);
      if ((near_c && pr == 0) || (near_r && pc == 0) ||
          (near_c && near_r)) {
        int regular_lowest = 1;
        if (!zero_switchable_rate) {
          const int reg_cost =
              x->mode_costs
                  .switchable_interp_costs[switchable_ctx][EIGHTTAP_REGULAR];
          for (int f = EIGHTTAP_REGULAR + 1; f < SWITCHABLE_FILTERS; ++f) {
            if (x->mode_costs.switchable_interp_costs[switchable_ctx][f] <
                reg_cost) {
              regular_lowest = 0;
              break;
            }
          }
        }
        if (regular_lowest) return 0;
      }
    }
  }
  int skip_filter_mask = 0;
  InterpRefBudget *ref_budget = NULL;
  if (ref_frame >= 0 && ref_frame < SINGLE_REF_FRAMES) {
    InterpTileBudget *tile_budget = get_interp_tile_budget(
        tile_data, cm->current_frame.frame_number);
    ref_budget = &tile_budget->refs[ref_frame];
    for (int f = EIGHTTAP_REGULAR + 1; f < SWITCHABLE_FILTERS; ++f) {
      const int k = f - 1;
      if (ref_budget->window_count[k] >= 32 &&
          ref_budget->win_hist[k] == 0 && ref_budget->cooldown[k] > 0) {
        skip_filter_mask |= 1 << f;
        ref_budget->cooldown[k]--;
      }
    }
  }
  x->recalc_luma_mc_data = 0;
  // skip_flag=xx (in binary form)
  // Setting 0th flag corresonds to skipping luma MC and setting 1st bt
  // corresponds to skipping chroma MC  skip_flag=0 corresponds to "Don't skip
  // luma and chroma MC"  Skip flag=1 corresponds to "Skip Luma MC only"
  // Skip_flag=2 corresponds to "Skip chroma MC only". This is valid only when
  // skip_model_rd_uv speed feature is enabled
  int skip_hor = interp_search_flags->default_interp_skip_flags;
  int skip_ver = interp_search_flags->default_interp_skip_flags;
  calc_interp_skip_pred_flag(x, cpi, &skip_hor, &skip_ver);

  // do interp_filter search
  const int skip_pred = skip_hor & skip_ver;
  const int split_luma_uv = is_split_luma_uv(mbmi, num_planes, skip_pred);
  if (skip_pred == interp_search_flags->default_interp_skip_flags) {
    // No alternate filter can change the predictor; keep destinations as-is
    // and let interpolation_filter_rd() compare syntax prices only.
  } else if (split_luma_uv) {
    // Keep the valid luma destination in orig_dst; only UV alternates.
    restore_dst_buf(xd, *orig_dst, 1);
    for (int plane = 1; plane < num_planes; ++plane) {
      xd->plane[plane].dst.buf = tmp_dst->plane[plane];
      xd->plane[plane].dst.stride = tmp_dst->stride[plane];
    }
  } else {
    restore_dst_buf(xd, *tmp_dst, num_planes);
  }
  const BUFFER_SET *dst_bufs[2] = { tmp_dst, orig_dst };
  find_best_non_dual_interp_filter(
      x, cpi, tile_data, bsize, orig_dst, rd, &rd_stats_luma, &rd_stats,
      switchable_rate, dst_bufs, switchable_ctx, skip_ver, skip_hor,
      zero_switchable_rate, skip_filter_mask);
  if (skip_pred == interp_search_flags->default_interp_skip_flags) {
    // Destinations were never switched.
  } else {
    if (split_luma_uv) {
      swap_dst_buf_range(xd, dst_bufs, 1, num_planes);
    } else {
      swap_dst_buf(xd, dst_bufs, num_planes);
    }
    // Recompute final MC data if required
    if (x->recalc_luma_mc_data == 1) {
      // Recomputing final luma MC data is required only if the same was skipped
      // in either of the directions  Condition below is necessary, but not
      // sufficient
      assert((skip_hor == 1) || (skip_ver == 1));
      const int mi_row = xd->mi_row;
      const int mi_col = xd->mi_col;
      av2_enc_build_inter_predictor(cm, xd, mi_row, mi_col, orig_dst, bsize,
                                    AVM_PLANE_Y, AVM_PLANE_Y);
    }
  }
  if (ref_budget) {
    for (int f = EIGHTTAP_REGULAR + 1; f < SWITCHABLE_FILTERS; ++f) {
      const int k = f - 1;
      if (skip_filter_mask & (1 << f)) continue;
      const int won = (mbmi->interp_fltr == f);
      if (ref_budget->window_count[k] < 32) ref_budget->window_count[k]++;
      ref_budget->win_hist[k] =
          (ref_budget->win_hist[k] << 1) | (won ? 1u : 0u);
      if (ref_budget->window_count[k] >= 32 &&
          ref_budget->win_hist[k] == 0) {
        if (ref_budget->cooldown[k] == 0) ref_budget->cooldown[k] = 8;
      } else if (won) {
        ref_budget->cooldown[k] = 0;
      }
    }
  }
  x->pred_sse[ref_frame] = (unsigned int)(rd_stats_luma.sse >> 4);

  // save search results
  if (cpi->sf.interp_sf.use_interp_filter) {
    assert(match_found_idx == -1);
    const int ref_idx = COMPACT_INDEX0_NRS(mbmi->ref_frame[0]);
    assert(ref_idx >= 0 && ref_idx < SINGLE_REF_FRAMES);
    if ((unsigned int)ref_idx < SINGLE_REF_FRAMES) {
      args->interp_filter_stats_idx = save_interp_filter_search_stat(
          mbmi, *rd, x->pred_sse[ref_frame], args->interp_filter_stats,
          args->interp_filter_stats_idx,
          args->interp_filter_stats_by_ref[ref_idx],
          &args->interp_filter_stats_ref_count[ref_idx]);
    }
  }
  return 0;
}
