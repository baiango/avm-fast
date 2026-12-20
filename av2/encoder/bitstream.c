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

#include <assert.h>
#include <limits.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include <windows.h>
#else
#include <sched.h>
#endif

#include "av2/encoder/ratectrl.h"
#include "avm/avm_encoder.h"
#include "avm_dsp/avm_dsp_common.h"
#include "av2/common/banding_metadata.h"
#include "avm_dsp/binary_codes_writer.h"
#include "avm_dsp/bitwriter_buffer.h"
#include "avm_mem/avm_mem.h"
#include "avm_ports/bitops.h"
#include "avm_ports/mem_ops.h"
#include "avm_ports/system_state.h"
#include "avm_util/avm_thread.h"
#include "av2/common/alloccommon.h"
#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/bru.h"
#include "av2/common/enums.h"
#if CONFIG_BITSTREAM_DEBUG
#include "avm_util/debug_util.h"
#endif  // CONFIG_BITSTREAM_DEBUG

#include "common/md5_utils.h"
#include "common/rawenc.h"

#include "av2/common/cdef.h"
#include "av2/common/ccso.h"
#include "av2/common/cfl.h"
#include "av2/common/entropy.h"
#include "av2/common/entropymode.h"
#include "av2/common/entropymv.h"
#include "av2/common/intra_dip.h"
#include "av2/common/mvref_common.h"
#include "av2/common/obu_util.h"
#include "av2/common/pred_common.h"
#include "av2/common/quant_common.h"
#include "av2/common/reconinter.h"
#include "av2/common/reconintra.h"
#include "av2/common/secondary_tx.h"
#include "av2/common/seg_common.h"
#include "av2/common/tile_common.h"

#include "av2/encoder/bitstream.h"
#include "av2/common/cost.h"
#include "av2/encoder/encodemv.h"
#include "av2/encoder/encodetxb.h"
#include "av2/encoder/encode_strategy.h"
#include "av2/encoder/ethread.h"
#include "av2/encoder/mcomp.h"
#include "av2/encoder/palette.h"
#include "av2/encoder/pickrst.h"
#include "av2/encoder/segmentation.h"
#include "av2/encoder/tokenize.h"

#include "av2/common/gdf.h"

#include "av2/av2_iface_common.h"

#define ENC_MISMATCH_DEBUG 0

typedef struct TileCoeffPrep TileCoeffPrep;

static _Thread_local TileCoeffPrep *tl_tile_coeff_prep = NULL;

static int tile_coeff_prep_replay(TileCoeffPrep *prep, AV2_COMMON *cm,
                                  MACROBLOCK *x, avm_writer *w);
static void write_tokens_b_impl(const AV2_COMMON *cm, MACROBLOCK *x,
                                avm_writer *w, const TokenExtra **tok,
                                const TokenExtra *const tok_end);

static INLINE void avm_worker_yield(void) {
#if defined(_WIN32)
  SwitchToThread();
#else
  sched_yield();
#endif
}

static INLINE void write_uniform(avm_writer *w, int n, int v) {
  const int l = get_unsigned_bits(n);
  const int m = (1 << l) - n;
  if (l == 0) return;
  if (v < m) {
    avm_write_literal(w, v, l - 1);
  } else {
    avm_write_literal(w, m + ((v - m) >> 1), l - 1);
    avm_write_literal(w, (v - m) & 1, 1);
  }
}

static AVM_INLINE void loop_restoration_write_sb_coeffs(
    AV2_COMMON *cm, MACROBLOCKD *xd, const RestorationUnitInfo *rui,
    avm_writer *const w, int plane, FRAME_COUNTS *counts);

static AVM_INLINE void write_wienerns_framefilters_hdr(
    AV2_COMMON *cm, int plane, struct avm_write_bit_buffer *wb);

static AVM_INLINE void write_intrabc_info(
    int max_bvp_drl_bits, const AV2_COMMON *const cm, MACROBLOCKD *xd,
    const MB_MODE_INFO_EXT_FRAME *mbmi_ext_frame, avm_writer *w);

static AVM_INLINE void write_inter_mode(
    avm_writer *w, PREDICTION_MODE mode, FRAME_CONTEXT *ec_ctx,
    const int16_t mode_ctx, const AV2_COMMON *const cm, const MACROBLOCKD *xd,
    const MB_MODE_INFO *mbmi, BLOCK_SIZE bsize) {
  if (is_tip_ref_frame(mbmi->ref_frame[0])) {
    const int tip_pred_index =
        tip_pred_mode_to_index[mode - SINGLE_INTER_MODE_START];
    avm_write_symbol(w, tip_pred_index, ec_ctx->tip_pred_mode_cdf,
                     TIP_PRED_MODES);
    return;
  }

  if (is_warpmv_mode_allowed(cm, mbmi, bsize)) {
    const int16_t iswarpmvmode_ctx = inter_warpmv_mode_ctx(cm, xd, mbmi);
    const int is_warpmv_or_warp_newmv = (mode == WARPMV || mode == WARP_NEWMV);
    avm_write_symbol(w, is_warpmv_or_warp_newmv,
                     ec_ctx->inter_warp_mode_cdf[iswarpmvmode_ctx], 2);
    if (is_warpmv_or_warp_newmv) {
      if (is_warp_newmv_allowed(cm, xd, mbmi, bsize)) {
        avm_write_symbol(w, mode == WARPMV, ec_ctx->is_warpmv_or_warp_newmv_cdf,
                         2);
      }
      return;
    }
  } else {
    assert(mode != WARPMV);
  }

  const int16_t ismode_ctx = inter_single_mode_ctx(mode_ctx);
  avm_write_symbol(w, mode - SINGLE_INTER_MODE_START,
                   ec_ctx->inter_single_mode_cdf[ismode_ctx],
                   INTER_SINGLE_MODES);
}

bool av2_encoder_decoder_model_accumulate_frame_symbols(
    uint64_t *frame_symbols, uint64_t tile_group_symbols) {
  if (frame_symbols == NULL ||
      tile_group_symbols > UINT64_MAX - *frame_symbols) {
    return false;
  }
  *frame_symbols += tile_group_symbols;
  return true;
}

static void write_drl_idx(int max_drl_bits, const int16_t mode_ctx,
                          FRAME_CONTEXT *ec_ctx, const MB_MODE_INFO *mbmi,
                          const MB_MODE_INFO_EXT_FRAME *mbmi_ext_frame,
                          avm_writer *w) {
  (void)mbmi_ext_frame;
  assert(IMPLIES(mbmi->mode == WARPMV, 0));
  // Write the DRL index as a sequence of bits encoding a decision tree:
  // 0 -> 0   10 -> 1   110 -> 2    111 -> 3
  // Also use the number of reference MVs for a frame type to reduce the
  // number of bits written if there are less than 4 valid DRL indices.

  if (!mbmi->skip_mode && mbmi->ref_frame[0] == mbmi->ref_frame[1] &&
      has_second_drl(mbmi) && mbmi->mode == NEAR_NEARMV)
    assert(mbmi->ref_mv_idx[0] < mbmi->ref_mv_idx[1]);
  if (mbmi->skip_mode)
    assert(mbmi->ref_mv_idx[0] <
           mbmi_ext_frame->skip_mvp_candidate_list.ref_mv_count);
  else
    assert(mbmi->ref_mv_idx[0] < mbmi_ext_frame->ref_mv_count[0]);
  if (has_second_drl(mbmi))
    assert(mbmi->ref_mv_idx[1] < mbmi_ext_frame->ref_mv_count[1]);
  assert(mbmi->ref_mv_idx[0] < max_drl_bits + 1);
  if (has_second_drl(mbmi)) assert(mbmi->ref_mv_idx[1] < max_drl_bits + 1);
  for (int ref = 0; ref < 1 + has_second_drl(mbmi); ref++) {
    for (int idx = 0; idx < max_drl_bits; ++idx) {
      if (ref && !mbmi->skip_mode && mbmi->ref_frame[0] == mbmi->ref_frame[1] &&
          mbmi->mode == NEAR_NEARMV && idx <= mbmi->ref_mv_idx[0])
        continue;
      avm_cdf_prob *drl_cdf = av2_get_drl_cdf(mbmi, ec_ctx, mode_ctx, idx);
      avm_write_symbol(w, mbmi->ref_mv_idx[ref] != idx, drl_cdf, 2);
      if (mbmi->ref_mv_idx[ref] == idx) break;
    }
  }
}

static void write_warp_ref_idx(FRAME_CONTEXT *ec_ctx, const MB_MODE_INFO *mbmi,
                               avm_writer *w) {
  assert(mbmi->warp_ref_idx < mbmi->max_num_warp_candidates);
  assert(mbmi->max_num_warp_candidates <= MAX_WARP_REF_CANDIDATES);

  if (mbmi->max_num_warp_candidates <= 1) {
    return;
  }
  int max_idx_bits = mbmi->max_num_warp_candidates - 1;
  for (int bit_idx = 0; bit_idx < max_idx_bits; ++bit_idx) {
    avm_cdf_prob *warp_ref_idx_cdf = av2_get_warp_ref_idx_cdf(ec_ctx, bit_idx);
    avm_write_symbol(w, mbmi->warp_ref_idx != bit_idx, warp_ref_idx_cdf, 2);

    if (mbmi->warp_ref_idx == bit_idx) break;
  }
}

static void write_warpmv_with_mvd_flag(FRAME_CONTEXT *ec_ctx,
                                       const MB_MODE_INFO *mbmi,
                                       avm_writer *w) {
  avm_write_symbol(w, mbmi->warpmv_with_mvd_flag,
                   ec_ctx->warpmv_with_mvd_flag_cdf, 2);
}

// Write scale mode flag for joint mvd coding mode
static AVM_INLINE void write_jmvd_scale_mode(MACROBLOCKD *xd, avm_writer *w,
                                             const MB_MODE_INFO *const mbmi) {
  if (!is_joint_mvd_coding_mode(mbmi->mode)) return;
  const int is_joint_amvd_mode =
      is_joint_amvd_coding_mode(mbmi->mode, mbmi->use_amvd);
  avm_cdf_prob *jmvd_scale_mode_cdf =
      is_joint_amvd_mode ? xd->tile_ctx->jmvd_amvd_scale_mode_cdf
                         : xd->tile_ctx->jmvd_scale_mode_cdf;
  const int jmvd_scale_cnt = is_joint_amvd_mode ? JOINT_AMVD_SCALE_FACTOR_CNT
                                                : JOINT_NEWMV_SCALE_FACTOR_CNT;

  avm_write_symbol(w, mbmi->jmvd_scale_mode, jmvd_scale_mode_cdf,
                   jmvd_scale_cnt);
}

// Write the index for the weighting factor of compound weighted prediction
static AVM_INLINE void write_cwp_idx(MACROBLOCKD *xd, avm_writer *w,
                                     const AV2_COMMON *const cm,
                                     const MB_MODE_INFO *const mbmi) {
  const int8_t final_idx = get_cwp_coding_idx(mbmi->cwp_idx, 1, cm, mbmi);

  int bit_cnt = 0;
  const int ctx = 0;
  for (int idx = 0; idx < MAX_CWP_NUM - 1; ++idx) {
    avm_write_symbol(w, final_idx != idx,
                     xd->tile_ctx->cwp_idx_cdf[ctx][bit_cnt], 2);
    if (final_idx == idx) break;
    ++bit_cnt;
  }
}

static AVM_INLINE void write_inter_compound_mode(MACROBLOCKD *xd, avm_writer *w,
                                                 PREDICTION_MODE mode,
                                                 const AV2_COMMON *cm,
                                                 const MB_MODE_INFO *const mbmi,
                                                 const int16_t mode_ctx) {
  assert(is_inter_compound_mode(mode));

  const int comp_mode_idx = opfl_get_comp_idx(mode);
  if (is_new_nearmv_pred_mode_disallowed(mbmi)) {
    assert(comp_mode_idx <= INTER_COMPOUND_SAME_REFS_TYPES);
    const int signal_mode_idx = comp_mode_idx_to_mode_signal_idx[comp_mode_idx];
    avm_write_symbol(w, signal_mode_idx,
                     xd->tile_ctx->inter_compound_mode_same_refs_cdf[mode_ctx],
                     INTER_COMPOUND_SAME_REFS_TYPES);
  } else {
    const bool is_joint = (comp_mode_idx == INTER_COMPOUND_OFFSET(JOINT_NEWMV));
    avm_write_symbol(w, is_joint,
                     xd->tile_ctx->inter_compound_mode_is_joint_cdf
                         [get_inter_compound_mode_is_joint_context(cm, mbmi)],
                     NUM_OPTIONS_IS_JOINT);

    if (!is_joint) {
      avm_write_symbol(
          w, comp_mode_idx,
          xd->tile_ctx->inter_compound_mode_non_joint_type_cdf[mode_ctx],
          NUM_OPTIONS_NON_JOINT_TYPE);
    }
  }

  if (cm->features.opfl_refine_type == REFINE_SWITCHABLE &&
      opfl_allowed_cur_refs_bsize(cm, xd, mbmi)) {
    const int use_optical_flow = mode >= NEAR_NEARMV_OPTFLOW;
    const int allow_translational_refinement =
        is_translational_refinement_allowed(
            cm, mbmi->sb_type[xd->tree_type == CHROMA_PART], xd,
            comp_idx_to_opfl_mode[comp_mode_idx]);
    if (allow_translational_refinement) {
      const int opfl_ctx =
          get_optflow_context(comp_idx_to_opfl_mode[comp_mode_idx]);
      avm_write_symbol(w, use_optical_flow,
                       xd->tile_ctx->use_optflow_cdf[opfl_ctx], 2);
    }
  }
}

static void write_tx_partition(MACROBLOCKD *xd, const MB_MODE_INFO *mbmi,
                               TX_SIZE max_tx_size, int blk_row, int blk_col,
                               avm_writer *w) {
  int plane_type = (xd->tree_type == CHROMA_PART);
  const int max_blocks_high = max_block_high(xd, mbmi->sb_type[plane_type], 0);
  const int max_blocks_wide = max_block_wide(xd, mbmi->sb_type[plane_type], 0);
  const BLOCK_SIZE bsize = mbmi->sb_type[plane_type];
  const int is_inter = is_inter_block(mbmi, xd->tree_type);
  const int is_fsc = (xd->mi[0]->fsc_mode[xd->tree_type == CHROMA_PART] &&
                      plane_type == PLANE_TYPE_Y);
  const int txb_size_index =
      is_inter ? av2_get_txb_size_index(bsize, blk_row, blk_col) : 0;
  if (blk_row >= max_blocks_high || blk_col >= max_blocks_wide) return;
  FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
  if (is_inter || (!is_inter && block_signals_txsize(bsize))) {
    const TX_PARTITION_TYPE partition = mbmi->tx_partition_type[txb_size_index];
    const int allow_horz = allow_tx_horz_split(bsize, max_tx_size);
    const int allow_vert = allow_tx_vert_split(bsize, max_tx_size);
    const int bsize_group = size_to_tx_part_group_lookup[bsize];
    const int txsize_group_h_and_v = get_vert_and_horz_group(bsize);
    const int txsize_group_h_or_v = get_vert_or_horz_group(bsize);
    assert(!(txsize_group_h_and_v == BLOCK_INVALID &&
             txsize_group_h_or_v == BLOCK_INVALID));
    int do_partition = 0;
    if (allow_horz || allow_vert) {
      do_partition = (partition != TX_PARTITION_NONE);
      avm_cdf_prob *do_partition_cdf =
          ec_ctx->txfm_do_partition_cdf[is_fsc][is_inter][bsize_group];
      avm_write_symbol(w, do_partition, do_partition_cdf, 2);
    }

    if (do_partition) {
      if (allow_horz && allow_vert) {
        assert(txsize_group_h_or_v > 0);
        avm_cdf_prob *partition_type_cdf =
            ec_ctx->txfm_4way_partition_type_cdf[is_fsc][is_inter]
                                                [txsize_group_h_and_v];
        avm_write_symbol(w, partition - 1, partition_type_cdf,
                         TX_PARTITION_TYPE_NUM);
      } else if (allow_horz || allow_vert) {
        int has_first_split = 0;
        if (partition == TX_PARTITION_VERT4 || partition == TX_PARTITION_HORZ4)
          has_first_split = 1;
        if (txsize_group_h_or_v && !xd->reduced_tx_part_set) {
          avm_cdf_prob *partition_type_cdf =
              ec_ctx->txfm_2or3_way_partition_type_cdf[is_fsc][is_inter]
                                                      [txsize_group_h_or_v - 1];
          avm_write_symbol(w, has_first_split, partition_type_cdf, 2);
        }
      }
    }
  }
}

static int write_skip(const AV2_COMMON *cm, const MACROBLOCKD *xd,
                      int segment_id, const MB_MODE_INFO *mi, avm_writer *w) {
  if (segfeature_active(&cm->seg, segment_id, SEG_LVL_SKIP)) {
    return 1;
  } else {
    const int skip_txfm = mi->skip_txfm[xd->tree_type == CHROMA_PART];
    const int ctx = av2_get_skip_txfm_context(xd);
    FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
    avm_write_symbol(w, skip_txfm, ec_ctx->skip_txfm_cdfs[ctx], 2);
    return skip_txfm;
  }
}

static BruActiveMode write_bru_mode(const AV2_COMMON *cm,
                                    const TileInfo *const tile,
                                    const int mi_col, const int mi_row,
                                    FRAME_CONTEXT *tile_ctx, avm_writer *w) {
  if (!cm->bru.enabled) return (BRU_ACTIVE_SB);
  BruActiveMode sb_active_mode = enc_get_cur_sb_active_mode(cm, mi_col, mi_row);
  if (tile->tile_active_mode == 0) {
    assert(sb_active_mode == BRU_INACTIVE_SB);
    return (BRU_INACTIVE_SB);
  }
  if (is_sb_start_mi(cm, mi_col, mi_row)) {
    avm_write_symbol(w, sb_active_mode, tile_ctx->bru_mode_cdf, 3);
  }
  return sb_active_mode;
}

static int write_skip_mode(const AV2_COMMON *cm, const MACROBLOCKD *xd,
                           const MB_MODE_INFO *mi, avm_writer *w) {
  if (!is_skip_mode_allowed(cm, xd)) return 0;

  const int skip_mode = mi->skip_mode;
  const int ctx = av2_get_skip_mode_context(xd);
  avm_write_symbol(w, skip_mode, xd->tile_ctx->skip_mode_cdfs[ctx], 2);
  return skip_mode;
}

static AVM_INLINE void write_is_inter(const AV2_COMMON *cm,
                                      const MACROBLOCKD *xd, int segment_id,
                                      avm_writer *w, const int is_inter) {
  MB_MODE_INFO *const mbmi = xd->mi[0];
  if (mbmi->sb_type[PLANE_TYPE_Y] == BLOCK_4X4) {
    assert(!is_inter);
    return;
  }
  if (mbmi->region_type == INTRA_REGION) return;
  if (segfeature_active(&cm->seg, segment_id, SEG_LVL_GLOBALMV)) {
    assert(is_inter);
    return;
  }
  if (mbmi->tree_type == SHARED_PART &&
      mbmi->region_type == MIXED_INTER_INTRA_REGION &&
      mbmi->chroma_ref_info.offset_started) {
    assert(is_inter);
    return;
  }
  const int ctx = av2_get_intra_inter_context(xd);
  FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
  avm_write_symbol(w, is_inter, ec_ctx->intra_inter_cdf[ctx], 2);
}

static void write_wedge_mode(avm_writer *w, FRAME_CONTEXT *ec_ctx,
                             const BLOCK_SIZE bsize, const int8_t wedge_index) {
  (void)bsize;
  const int wedge_angle = wedge_index_2_angle[wedge_index];
  const int wedge_dist = wedge_index_2_dist[wedge_index];
  const int wedge_quad = (wedge_angle / QUAD_WEDGE_ANGLES);
  const int wedge_angle_in_quad = (wedge_angle % QUAD_WEDGE_ANGLES);
  avm_write_symbol(w, wedge_quad, ec_ctx->wedge_quad_cdf, WEDGE_QUADS);
  avm_write_symbol(w, wedge_angle_in_quad, ec_ctx->wedge_angle_cdf[wedge_quad],
                   QUAD_WEDGE_ANGLES);
  if ((wedge_angle >= H_WEDGE_ANGLES) ||
      (wedge_angle == WEDGE_90 || wedge_angle == WEDGE_0)) {
    assert(wedge_dist != 0);
    avm_write_symbol(w, wedge_dist - 1, ec_ctx->wedge_dist_cdf2,
                     NUM_WEDGE_DIST - 1);
  } else {
    avm_write_symbol(w, wedge_dist, ec_ctx->wedge_dist_cdf, NUM_WEDGE_DIST);
  }
}

static void write_warp_delta_param(const MACROBLOCKD *xd, int index,
                                   int coded_value, avm_writer *w,
                                   int max_coded_index) {
  assert(2 <= index && index <= 5);
  int index_type = (index == 2 || index == 5) ? 0 : 1;
  int coded_value_low_max = (WARP_DELTA_NUMSYMBOLS_LOW - 1);
  avm_write_symbol(
      w, coded_value >= coded_value_low_max ? coded_value_low_max : coded_value,
      xd->tile_ctx->warp_delta_param_cdf[index_type],
      WARP_DELTA_NUMSYMBOLS_LOW);
  if (max_coded_index >= WARP_DELTA_NUMSYMBOLS_LOW &&
      coded_value >= coded_value_low_max) {
    avm_write_symbol(w, coded_value - 7,
                     xd->tile_ctx->warp_delta_param_high_cdf[index_type],
                     WARP_DELTA_NUMSYMBOLS_HIGH);
  }
}

static void write_warp_delta(const AV2_COMMON *cm, const MACROBLOCKD *xd,
                             const MB_MODE_INFO *mbmi,
                             const MB_MODE_INFO_EXT_FRAME *mbmi_ext_frame,
                             avm_writer *w) {
  assert(mbmi->warp_ref_idx < mbmi->max_num_warp_candidates);
  if (!allow_warp_parameter_signaling(cm, mbmi)) {
    return;
  }

  const WarpedMotionParams *params = &mbmi->wm_params[0];
  WarpedMotionParams base_params;
  av2_get_warp_base_params(cm, mbmi, &base_params, NULL,
                           mbmi_ext_frame->warp_param_stack);

  // The RDO stage should not give us a model which is not warpable.
  // Such models can still be signalled, but are effectively useless
  // as we'll just fall back to translational motion
  assert(!params->invalid);
  assert(mbmi->six_param_warp_model_flag ==
         get_default_six_param_flag(cm, mbmi));

  avm_write_symbol(
      w, mbmi->warp_precision_idx,
      xd->tile_ctx->warp_precision_idx_cdf[mbmi->sb_type[PLANE_TYPE_Y]],
      NUM_WARP_PRECISION_MODES);

  int32_t coded_delta_param[6] = { 0, 0, 0, 0, 0, 0 };
  int step_size = 0;
  int max_coded_index = 0;
  get_warp_model_steps(mbmi, &step_size, &max_coded_index);

  for (uint8_t index = 2; index < (mbmi->six_param_warp_model_flag ? 6 : 4);
       index++) {
    int32_t value = params->wmmat[index] - base_params.wmmat[index];
    coded_delta_param[index] = (value / step_size);
    assert(coded_delta_param[index] * step_size == value);
    write_warp_delta_param(xd, index, abs(coded_delta_param[index]), w,
                           max_coded_index);
    // Code sign
    if (coded_delta_param[index]) {
      avm_write_symbol(w, coded_delta_param[index] < 0,
                       xd->tile_ctx->warp_param_sign_cdf, 2);
    }
  }
}

static AVM_INLINE void write_motion_mode(
    const AV2_COMMON *cm, MACROBLOCKD *xd, const MB_MODE_INFO *mbmi,
    const MB_MODE_INFO_EXT_FRAME *mbmi_ext_frame, avm_writer *w) {
  const BLOCK_SIZE bsize = mbmi->sb_type[PLANE_TYPE_Y];
  const int allowed_motion_modes =
      motion_mode_allowed(cm, xd, mbmi_ext_frame->ref_mv_stack[0], mbmi);
  assert((allowed_motion_modes & (1 << mbmi->motion_mode)) != 0);
  assert((cm->features.enabled_motion_modes & (1 << mbmi->motion_mode)) != 0);

  MOTION_MODE motion_mode = mbmi->motion_mode;

  if (mbmi->mode == WARPMV) {
    assert(mbmi->motion_mode == WARP_DELTA);
    return;
  }

  if (is_warp_newmv_allowed(cm, xd, mbmi, bsize) && mbmi->mode == WARP_NEWMV) {
    if (!((allowed_motion_modes & (1 << WARP_CAUSAL)) ||
          (allowed_motion_modes & (1 << WARP_DELTA))))
      return;

    if (allowed_motion_modes & (1 << WARP_EXTEND)) {
      const int ctx = av2_get_warp_extend_ctx(xd);
      avm_write_symbol(w, motion_mode == WARP_EXTEND,
                       xd->tile_ctx->warp_extend_cdf[ctx], 2);
      if (motion_mode == WARP_EXTEND) {
        return;
      }
    }

    if (!(allowed_motion_modes & (1 << WARP_DELTA))) return;

    if (allowed_motion_modes & (1 << WARP_CAUSAL)) {
      const int ctx = av2_get_warp_causal_ctx(xd);
      avm_write_symbol(w, motion_mode == WARP_CAUSAL,
                       xd->tile_ctx->warp_causal_cdf[ctx], 2);
      if (motion_mode == WARP_CAUSAL) {
        return;
      }
    }

    return;
  }

  if (allowed_motion_modes & (1 << INTERINTRA)) {
    const int bsize_group = size_group_lookup[bsize];
    avm_write_symbol(w, motion_mode == INTERINTRA,
                     xd->tile_ctx->interintra_cdf[bsize_group], 2);
    if (motion_mode == INTERINTRA) {
      avm_write_symbol(w, mbmi->interintra_mode,
                       xd->tile_ctx->interintra_mode_cdf[bsize_group],
                       INTERINTRA_MODES);
      if (av2_is_wedge_used(bsize)) {
        avm_write_symbol(w, mbmi->use_wedge_interintra,
                         xd->tile_ctx->wedge_interintra_cdf, 2);
        if (mbmi->use_wedge_interintra) {
          write_wedge_mode(w, xd->tile_ctx, bsize,
                           mbmi->interintra_wedge_index);
        }
      }
      return;
    }
  }

  if (allowed_motion_modes & (1 << WARP_CAUSAL)) {
    const int ctx = av2_get_warp_causal_ctx(xd);
    avm_write_symbol(w, motion_mode == WARP_CAUSAL,
                     xd->tile_ctx->warp_causal_cdf[ctx], 2);

    if (motion_mode == WARP_CAUSAL) {
      return;
    }
  }
}

static AVM_INLINE void write_delta_qindex(const MACROBLOCKD *xd,
                                          int delta_qindex, avm_writer *w) {
  int sign = delta_qindex < 0;
  int abs = sign ? -delta_qindex : delta_qindex;
  int rem_bits, thr;
  int smallval = abs < DELTA_Q_SMALL ? 1 : 0;
  FRAME_CONTEXT *ec_ctx = xd->tile_ctx;

  avm_write_symbol(w, AVMMIN(abs, DELTA_Q_SMALL), ec_ctx->delta_q_cdf,
                   DELTA_Q_PROBS + 1);

  if (!smallval) {
    rem_bits = get_msb(abs - DELTA_Q_SMALL_MINUS_2);
    thr = (1 << rem_bits) + DELTA_Q_SMALL_MINUS_2;
    avm_write_literal(w, rem_bits - 1, 3);
    avm_write_literal(w, abs - thr, rem_bits);
  }
  if (abs > 0) {
    avm_write_bit(w, sign);
  }
}

static AVM_INLINE void pack_map_tokens(const MACROBLOCKD *xd, avm_writer *w,
                                       const TokenExtra **tp, int n, int cols,
                                       int rows, int plane,
                                       const bool direction_allowed) {
  const TokenExtra *p = *tp;
  const int direction = (direction_allowed) ? p->direction : 0;
  if (direction_allowed) {
    avm_write_bit(w, p->direction);
  }
  const int ax1_limit = direction ? rows : cols;
  const int ax2_limit = direction ? cols : rows;
  if (ax2_limit > 0) {
    // First row: the first token is coded as a uniform literal.
    assert(p->identity_row_ctx >= 0 &&
           p->identity_row_ctx < PALETTE_ROW_FLAG_CONTEXTS);
    const int identity_row_flag = p->identity_row_flag;
    const int ctx = p->identity_row_ctx;
    avm_cdf_prob *identity_row_cdf =
        plane ? xd->tile_ctx->identity_row_cdf_uv[ctx]
              : xd->tile_ctx->identity_row_cdf_y[ctx];
    avm_write_symbol(w, identity_row_flag, identity_row_cdf, 3);
    write_uniform(w, n, p->token);
    p++;
    if (identity_row_flag == 0) {
      for (int ax1 = 1; ax1 < ax1_limit; ax1++, p++) {
        assert(p->color_map_palette_size_idx >= 0 &&
               p->color_map_ctx_idx >= 0);
        avm_cdf_prob *color_map_pb_cdf =
            xd->tile_ctx
                ->palette_y_color_index_cdf[p->color_map_palette_size_idx]
                                           [p->color_map_ctx_idx];
        avm_write_symbol(w, p->token, color_map_pb_cdf, n);
      }
    } else {
      p += ax1_limit - 1;
    }
    // Remaining rows: identity flag 1 codes only the first token, identity
    // flag 2 copies the whole row; skip their implicit tokens in bulk.
    for (int ax2 = 1; ax2 < ax2_limit; ax2++) {
      assert(p->identity_row_ctx >= 0 &&
             p->identity_row_ctx < PALETTE_ROW_FLAG_CONTEXTS);
      const int row_flag = p->identity_row_flag;
      const int row_ctx = p->identity_row_ctx;
      avm_cdf_prob *row_cdf =
          plane ? xd->tile_ctx->identity_row_cdf_uv[row_ctx]
                : xd->tile_ctx->identity_row_cdf_y[row_ctx];
      avm_write_symbol(w, row_flag, row_cdf, 3);
      if (row_flag == 2) {
        p += ax1_limit;
      } else if (row_flag == 1) {
        assert(p->color_map_palette_size_idx >= 0 &&
               p->color_map_ctx_idx >= 0);
        avm_cdf_prob *color_map_pb_cdf =
            xd->tile_ctx
                ->palette_y_color_index_cdf[p->color_map_palette_size_idx]
                                           [p->color_map_ctx_idx];
        avm_write_symbol(w, p->token, color_map_pb_cdf, n);
        p += ax1_limit;
      } else {
        for (int ax1 = 0; ax1 < ax1_limit; ax1++, p++) {
          assert(p->color_map_palette_size_idx >= 0 &&
                 p->color_map_ctx_idx >= 0);
          avm_cdf_prob *color_map_pb_cdf =
              xd->tile_ctx
                  ->palette_y_color_index_cdf[p->color_map_palette_size_idx]
                                             [p->color_map_ctx_idx];
          avm_write_symbol(w, p->token, color_map_pb_cdf, n);
        }
      }
    }
  }
  *tp = p;
}

static AVM_INLINE void av2_write_coeffs_txb_facade(
    avm_writer *w, const AV2_COMMON *cm, MACROBLOCK *const x, MACROBLOCKD *xd,
    MB_MODE_INFO *mbmi, int plane, int block, int blk_row, int blk_col,
    TX_SIZE tx_size) {
  // code significance and TXB
  const int code_rest =
      av2_write_sig_txtype(cm, x, w, blk_row, blk_col, plane, block, tx_size);
  const TX_TYPE tx_type =
      av2_get_tx_type(xd, get_plane_type(plane), blk_row, blk_col, tx_size,
                      is_reduced_tx_set_used(cm, get_plane_type(plane)));
  const int is_inter = is_inter_block(mbmi, xd->tree_type);
  if (code_rest) {
    if (((cm->seq_params.enable_fsc &&
          mbmi->fsc_mode[xd->tree_type == CHROMA_PART] &&
          tx_type.primary_tx == IDTX && plane == PLANE_TYPE_Y) ||
         use_inter_fsc(cm, plane, tx_type.primary_tx, is_inter))) {
      av2_write_coeffs_txb_skip(cm, x, w, blk_row, blk_col, plane, block,
                                tx_size);
    } else {
      av2_write_coeffs_txb(cm, x, w, blk_row, blk_col, plane, block, tx_size);
    }
  }
}

static AVM_INLINE void pack_txb_tokens(
    avm_writer *w, const AV2_COMMON *cm, MACROBLOCK *const x,
    const TokenExtra **tp, const TokenExtra *const tok_end, MACROBLOCKD *xd,
    MB_MODE_INFO *mbmi, int plane, BLOCK_SIZE plane_bsize,
    avm_bit_depth_t bit_depth, int block, int blk_row, int blk_col,
    TX_SIZE tx_size, TOKEN_STATS *token_stats) {
  const int max_blocks_high = max_block_high(xd, plane_bsize, plane);
  const int max_blocks_wide = max_block_wide(xd, plane_bsize, plane);

  if (blk_row >= max_blocks_high || blk_col >= max_blocks_wide) return;

  const int index = av2_get_txb_size_index(plane_bsize, blk_row, blk_col);

  if (mbmi->tx_partition_type[index] == TX_PARTITION_NONE || plane) {
    av2_write_coeffs_txb_facade(w, cm, x, xd, mbmi, plane, block, blk_row,
                                blk_col, tx_size);
#if CONFIG_RD_DEBUG
    TOKEN_STATS tmp_token_stats;
    init_token_stats(&tmp_token_stats);
    token_stats->txb_coeff_cost_map[blk_row][blk_col] = tmp_token_stats.cost;
    token_stats->cost += tmp_token_stats.cost;
#endif
  } else {
    (void)tp;
    (void)tok_end;
    (void)token_stats;
    (void)bit_depth;
    TX_SIZE sub_txs[MAX_TX_PARTITIONS] = { 0 };
    TXB_POS_INFO txb_pos;
    get_tx_partition_sizes(mbmi->tx_partition_type[index], tx_size, &txb_pos,
                           sub_txs, xd->error_info);
    for (int txb_idx = 0; txb_idx < txb_pos.n_partitions; ++txb_idx) {
      const TX_SIZE sub_tx = sub_txs[txb_idx];
      const int bsw = tx_size_wide_unit[sub_tx];
      const int bsh = tx_size_high_unit[sub_tx];
      const int sub_step = bsw * bsh;
      const int offsetr = blk_row + txb_pos.row_offset[txb_idx];
      const int offsetc = blk_col + txb_pos.col_offset[txb_idx];
      if (offsetr >= max_blocks_high || offsetc >= max_blocks_wide) continue;
      av2_write_coeffs_txb_facade(w, cm, x, xd, mbmi, plane, block, offsetr,
                                  offsetc, sub_tx);
#if CONFIG_RD_DEBUG
      TOKEN_STATS tmp_token_stats;
      init_token_stats(&tmp_token_stats);
      token_stats->txb_coeff_cost_map[offsetr][offsetc] = tmp_token_stats.cost;
      token_stats->cost += tmp_token_stats.cost;
#endif
      block += sub_step;
    }
  }
}

static INLINE void set_spatial_segment_id(
    const CommonModeInfoParams *const mi_params, uint8_t *segment_ids,
    BLOCK_SIZE bsize, int mi_row, int mi_col, int segment_id) {
  const int mi_offset = mi_row * mi_params->mi_cols + mi_col;
  const int bw = mi_size_wide[bsize];
  const int bh = mi_size_high[bsize];
  const int xmis = AVMMIN(mi_params->mi_cols - mi_col, bw);
  const int ymis = AVMMIN(mi_params->mi_rows - mi_row, bh);

  for (int y = 0; y < ymis; ++y) {
    for (int x = 0; x < xmis; ++x) {
      segment_ids[mi_offset + y * mi_params->mi_cols + x] = segment_id;
    }
  }
}

int av2_neg_interleave(int x, int ref, int max) {
  assert(x < max);
  const int diff = x - ref;
  if (!ref) return x;
  if (ref >= (max - 1)) return -x + max - 1;
  if (2 * ref < max) {
    if (abs(diff) <= ref) {
      if (diff > 0)
        return (diff << 1) - 1;
      else
        return ((-diff) << 1);
    }
    return x;
  } else {
    if (abs(diff) < (max - ref)) {
      if (diff > 0)
        return (diff << 1) - 1;
      else
        return ((-diff) << 1);
    }
    return (max - x) - 1;
  }
}

static AVM_INLINE void write_segment_id(AV2_COMP *cpi,
                                        const MB_MODE_INFO *const mbmi,
                                        avm_writer *w,
                                        const struct segmentation *seg,
                                        struct segmentation_probs *segp,
                                        int skip_txfm) {
  if (!seg->enabled || !seg->update_map) return;

  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCKD *const xd = &cpi->td.mb.e_mbd;
  int cdf_num;
  const int pred = av2_get_spatial_seg_pred(cm, xd, &cdf_num, 0);
  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;

  // Avoid change of segment_id for a lossless segment, as well as change
  // to a lossless segment as this could lead to invalid tx_size.
  // In other words, lossless segments remain pure. No lossless
  // segment can be switched, and no non-lossless segment can be changed
  // to a lossless one.
  if (skip_txfm && !cm->features.has_lossless_segment) {
    assert(is_inter_block(mbmi, xd->tree_type) ||
           !cpi->enc_seg.has_lossless_segment);
    set_spatial_segment_id(&cm->mi_params, cm->cur_frame->seg_map,
                           mbmi->sb_type[xd->tree_type == CHROMA_PART], mi_row,
                           mi_col, pred);
    set_spatial_segment_id(&cm->mi_params, cpi->enc_seg.map,
                           mbmi->sb_type[xd->tree_type == CHROMA_PART], mi_row,
                           mi_col, pred);
    /* mbmi is read only but we need to update segment_id */
    ((MB_MODE_INFO *)mbmi)->segment_id = pred;
    return;
  }

  const int coded_id =
      av2_neg_interleave(mbmi->segment_id, pred, seg->last_active_segid + 1);

  avm_cdf_prob *pred_cdf = NULL;
  avm_cdf_prob *seg_id_ext_flag_cdf = segp->seg_id_ext_flag_cdf[cdf_num];

  if (seg->enable_ext_seg == 1) {
    if (coded_id < MAX_SEGMENTS_8) {
      avm_write_symbol(w, 0, seg_id_ext_flag_cdf, 2);
      // use cdf0
      pred_cdf = segp->spatial_pred_seg_cdf[cdf_num];
    } else {
      avm_write_symbol(w, 1, seg_id_ext_flag_cdf, 2);
      // use cdf1
      pred_cdf = segp->spatial_pred_seg_cdf1[cdf_num];
    }
  } else {
    pred_cdf = segp->spatial_pred_seg_cdf[cdf_num];
  }

  avm_write_symbol(
      w, (coded_id < MAX_SEGMENTS_8) ? coded_id : (coded_id - MAX_SEGMENTS_8),
      pred_cdf, MAX_SEGMENTS_8);

  set_spatial_segment_id(&cm->mi_params, cm->cur_frame->seg_map,
                         mbmi->sb_type[xd->tree_type == CHROMA_PART], mi_row,
                         mi_col, mbmi->segment_id);
}

static AVM_INLINE void write_single_ref(
    const MACROBLOCKD *xd, const RefFramesInfo *const ref_frames_info,
    avm_writer *w) {
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  MV_REFERENCE_FRAME ref = mbmi->ref_frame[0];
  // NOTE:num_valid_refs_with_restricted_ref may be the same as num_total_refs
  const int n_refs = ref_frames_info->num_valid_refs_with_restricted_ref;
  assert(ref < n_refs);
  for (int i = 0; i < n_refs - 1; i++) {
    const int bit = ref == i;
    avm_write_symbol(w, bit, av2_get_pred_cdf_single_ref(xd, i, n_refs), 2);
    if (bit) return;
  }
  assert(ref == (n_refs - 1));
}

static AVM_INLINE void write_compound_ref(
    const MACROBLOCKD *xd, const RefFramesInfo *const ref_frames_info,
    avm_writer *w) {
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  MV_REFERENCE_FRAME ref0 = mbmi->ref_frame[0];
  MV_REFERENCE_FRAME ref1 = mbmi->ref_frame[1];
  // NOTE:num_valid_refs_with_restricted_ref may be the same as num_total_refs
  const int n_refs = ref_frames_info->num_valid_refs_with_restricted_ref;
  int may_have_same_ref_comp = ref_frames_info->num_same_ref_compound > 0;
  if (ref_frames_info->num_same_ref_compound > 0) {
    assert(n_refs >= 1);
    assert(ref0 <= ref1);
  } else {
    assert(n_refs >= 2);
    assert(ref0 < ref1);
  }
  int n_bits = 0;

  for (int i = 0;
       (i < n_refs + n_bits - 2 || may_have_same_ref_comp) && n_bits < 2; i++) {
    const int bit =
        ((n_bits == 0) && (ref0 == i)) || ((n_bits == 1) && (ref1 == i));
    // bit_type: -1 for ref0, 0 for opposite sided ref1, 1 for same sided ref1
    const int bit_type =
        n_bits == 0 ? -1
                    : av2_get_compound_ref_bit_type(ref_frames_info, ref0, i);
    // Implicitly signal a 1 in either case:
    // 1) ref0 = RANKED_REF0_TO_PRUNE - 1
    // 2) no reference is signaled yet, the next ref is not allowed for same
    //    ref compound, and there are only two references left (this case
    //    should only be met when same ref compound is on, where the
    //    following bit may be 0 or 1).
    int implicit_ref_bit = n_bits == 0 && i >= RANKED_REF0_TO_PRUNE - 1;
    implicit_ref_bit |= n_bits == 0 && i >= n_refs - 2 &&
                        i + 1 >= ref_frames_info->num_same_ref_compound;
    assert(IMPLIES(n_bits == 0 && i >= n_refs - 2,
                   i < ref_frames_info->num_same_ref_compound));
    if (!implicit_ref_bit) {
      avm_write_symbol(
          w, bit,
          av2_get_pred_cdf_compound_ref(xd, i, n_bits, bit_type, n_refs), 2);
    }
    n_bits += bit;
    if (i < ref_frames_info->num_same_ref_compound && may_have_same_ref_comp) {
      may_have_same_ref_comp =
          !bit && i + 1 < ref_frames_info->num_same_ref_compound;
      i -= bit;
    } else {
      may_have_same_ref_comp = 0;
    }
  }
  assert(IMPLIES(n_bits < 2, ref1 == n_refs - 1));
  if (ref_frames_info->num_same_ref_compound == 0)
    assert(IMPLIES(n_bits < 1, ref0 == n_refs - 2));
}

// This function encodes the reference frame
static AVM_INLINE void write_ref_frames(const AV2_COMMON *cm,
                                        const MACROBLOCKD *xd, avm_writer *w) {
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  const int is_compound = has_second_ref(mbmi);
  const int segment_id = mbmi->segment_id;

  // If segment level coding of this signal is disabled...
  // or the segment allows multiple reference frame options
  if (segfeature_active(&cm->seg, segment_id, SEG_LVL_SKIP) ||
      segfeature_active(&cm->seg, segment_id, SEG_LVL_GLOBALMV)) {
    assert(mbmi->ref_frame[0] == get_closest_pastcur_ref_or_ref0(cm));
    assert(!is_compound);
  } else {
    // does the feature use compound prediction or not
    // (if not specified at the frame/segment level)
    if (cm->current_frame.reference_mode == REFERENCE_MODE_SELECT) {
      if (is_comp_ref_allowed(mbmi->sb_type[PLANE_TYPE_Y]))
        avm_write_symbol(w, is_compound, av2_get_reference_mode_cdf(cm, xd), 2);
    } else {
      assert((!is_compound) ==
             (cm->current_frame.reference_mode == SINGLE_REFERENCE));
    }

    if (is_compound) {
      write_compound_ref(xd, &cm->ref_frames_info, w);
    } else {
      write_single_ref(xd, &cm->ref_frames_info, w);
    }
  }
}

static AVM_INLINE void write_intra_dip_mode_info(const AV2_COMMON *cm,
                                                 const MACROBLOCKD *xd,
                                                 const MB_MODE_INFO *const mbmi,
                                                 avm_writer *w) {
  if (av2_intra_dip_allowed(cm, mbmi) && xd->tree_type != CHROMA_PART) {
    BLOCK_SIZE bsize = mbmi->sb_type[xd->tree_type == CHROMA_PART];
    int ctx = get_intra_dip_ctx(xd->neighbors[0], xd->neighbors[1], bsize);
    avm_cdf_prob *cdf = xd->tile_ctx->intra_dip_cdf[ctx];
    avm_write_symbol(w, mbmi->use_intra_dip, cdf, 2);
    if (mbmi->use_intra_dip) {
      // Write transpose bit + mode
      int n_modes = av2_intra_dip_modes(bsize);
      int has_transpose = av2_intra_dip_has_transpose(bsize);
      if (has_transpose) {
        avm_write_literal(w, (mbmi->intra_dip_mode >> 4) & 1, 1);
      }
      avm_cdf_prob *mode_cdf = xd->tile_ctx->intra_dip_mode_n6_cdf;
      avm_write_symbol(w, mbmi->intra_dip_mode & 15, mode_cdf, n_modes);
    }
  }
}

static AVM_INLINE void write_mb_interp_filter(AV2_COMMON *const cm,
                                              const MACROBLOCKD *xd,
                                              avm_writer *w) {
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  FRAME_CONTEXT *ec_ctx = xd->tile_ctx;

  if (!av2_is_interp_needed(cm, xd)) {
#if CONFIG_DEBUG
    // Sharp filter is always used whenever optical flow refinement is applied.
    int mb_interp_filter =
        (opfl_allowed_cur_pred_mode(cm, xd, mbmi) || mbmi->refinemv_flag ||
         (cm->bru.enabled && xd->sbi->sb_active_mode != BRU_ACTIVE_SB) ||
         is_tip_ref_frame(mbmi->ref_frame[0]))
            ? MULTITAP_SHARP
            : cm->features.interp_filter;
    assert(mbmi->interp_fltr == av2_unswitchable_filter(mb_interp_filter));
    (void)mb_interp_filter;
#endif  // CONFIG_DEBUG
    return;
  }
  if (cm->features.interp_filter == SWITCHABLE) {
    if (opfl_allowed_cur_pred_mode(cm, xd, mbmi) || mbmi->refinemv_flag ||
        is_tip_ref_frame(mbmi->ref_frame[0])) {
      assert(mbmi->interp_fltr == MULTITAP_SHARP);
      return;
    }
    const int ctx = av2_get_pred_context_switchable_interp(xd);
    const InterpFilter filter = mbmi->interp_fltr;
    avm_write_symbol(w, filter, ec_ctx->switchable_interp_cdf[ctx],
                     SWITCHABLE_FILTERS);
    ++cm->cur_frame->interp_filter_selected[filter];
  }
}

// Transmit color values with delta encoding. Write the first value as
// literal, and the deltas between each value and the previous one. "min_val" is
// the smallest possible value of the deltas.
static AVM_INLINE void delta_encode_palette_colors(const int *colors, int num,
                                                   int bit_depth, int min_val,
                                                   avm_writer *w) {
  if (num <= 0) return;
  assert(colors[0] < (1 << bit_depth));
  avm_write_literal(w, colors[0], bit_depth);
  if (num == 1) return;
  int max_delta = 0;
  int deltas[PALETTE_MAX_SIZE];
  memset(deltas, 0, sizeof(deltas));
  for (int i = 1; i < num; ++i) {
    assert(colors[i] < (1 << bit_depth));
    const int delta = colors[i] - colors[i - 1];
    deltas[i - 1] = delta;
    assert(delta >= min_val);
    if (delta > max_delta) max_delta = delta;
  }
  const int min_bits = bit_depth - 3;
  int bits = AVMMAX(avm_ceil_log2(max_delta + 1 - min_val), min_bits);
  assert(bits <= bit_depth);
  int range = (1 << bit_depth) - colors[0] - min_val;
  avm_write_literal(w, bits - min_bits, 2);
  for (int i = 0; i < num - 1; ++i) {
    avm_write_literal(w, deltas[i] - min_val, bits);
    range -= deltas[i];
    bits = AVMMIN(bits, avm_ceil_log2(range));
  }
}

// Transmit luma palette color values. First signal if each color in the color
// cache is used. Those colors that are not in the cache are transmitted with
// delta encoding.
static AVM_INLINE void write_palette_colors_y(
    const MACROBLOCKD *const xd, const PALETTE_MODE_INFO *const pmi,
    int bit_depth, avm_writer *w) {
  const int n = pmi->palette_size[0];
  uint16_t color_cache[2 * PALETTE_MAX_SIZE];
  const int n_cache = av2_get_palette_cache(xd, 0, color_cache);
  int out_cache_colors[PALETTE_MAX_SIZE];
  uint8_t cache_color_found[2 * PALETTE_MAX_SIZE];
  const int n_out_cache =
      av2_index_color_cache(color_cache, n_cache, pmi->palette_colors, n,
                            cache_color_found, out_cache_colors);
  int n_in_cache = 0;
  for (int i = 0; i < n_cache && n_in_cache < n; ++i) {
    const int found = cache_color_found[i];
    avm_write_bit(w, found);
    n_in_cache += found;
  }
  assert(n_in_cache + n_out_cache == n);
  delta_encode_palette_colors(out_cache_colors, n_out_cache, bit_depth, 1, w);
}

static AVM_INLINE void write_palette_mode_info(const AV2_COMMON *cm,
                                               const MACROBLOCKD *xd,
                                               const MB_MODE_INFO *const mbmi,
                                               avm_writer *w) {
  const BLOCK_SIZE bsize = mbmi->sb_type[xd->tree_type == CHROMA_PART];
  assert(av2_allow_palette(PLANE_TYPE_Y,
                           cm->features.allow_screen_content_tools, bsize));
  (void)bsize;
  const PALETTE_MODE_INFO *const pmi = &mbmi->palette_mode_info;
  if (mbmi->mode == DC_PRED && xd->tree_type != CHROMA_PART) {
    const int n = pmi->palette_size[0];
    avm_write_symbol(w, n > 0, xd->tile_ctx->palette_y_mode_cdf, 2);
    if (n > 0) {
      avm_write_symbol(w, n - PALETTE_MIN_SIZE,
                       xd->tile_ctx->palette_y_size_cdf, PALETTE_SIZES);
      write_palette_colors_y(xd, pmi, cm->seq_params.bit_depth, w);
    }
  }
}

void av2_write_tx_type(const AV2_COMMON *const cm, const MACROBLOCKD *xd,
                       TX_TYPE tx_type, TX_SIZE tx_size, avm_writer *w,
                       const int plane, const int eob, const int dc_skip) {
  if (plane != PLANE_TYPE_Y || dc_skip) return;
  MB_MODE_INFO *mbmi = xd->mi[0];
  PREDICTION_MODE intra_dir;
  intra_dir = get_intra_mode(mbmi, AVM_PLANE_Y);
  const FeatureFlags *const features = &cm->features;
  const int is_inter = is_inter_block(mbmi, xd->tree_type);
  if (xd->lossless[mbmi->segment_id]) {
    if (is_inter && tx_size == TX_4X4) {
      int lossless_inter_tx_type = tx_type.primary_tx == IDTX;
      avm_write_symbol(w, lossless_inter_tx_type,
                       xd->tile_ctx->lossless_inter_tx_type_cdf, 2);
    }
    return;
  }
  if (mbmi->fsc_mode[xd->tree_type == CHROMA_PART]) {
    assert(!is_inter);
    return;
  }
  if (get_ext_tx_types(tx_size, is_inter, features->reduced_tx_set_used) > 1 &&
      !mbmi->skip_txfm[xd->tree_type == CHROMA_PART] &&
      !segfeature_active(&cm->seg, mbmi->segment_id, SEG_LVL_SKIP)) {
    FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
    const TX_SIZE tx_size_sqr_up = txsize_sqr_up_map[tx_size];
    const TX_SIZE square_tx_size = txsize_sqr_map[tx_size];
    const TxSetType tx_set_type = av2_get_ext_tx_set_type(
        tx_size, is_inter, features->reduced_tx_set_used);
    const int eset =
        get_ext_tx_set(tx_size, is_inter, features->reduced_tx_set_used);
    // eset == 0 should correspond to a set with only DCT_DCT and there
    // is no need to send the tx_type
    assert(eset > 0);
    const int size_info = av2_size_class[tx_size];
    if (!is_inter) {
      assert(av2_ext_tx_used[tx_set_type][tx_type.primary_tx]);
    }

    if (is_inter) {
      const int eob_tx_ctx = get_lp2tx_ctx(tx_size, get_txb_bwl(tx_size), eob);
      if (tx_set_type != EXT_TX_SET_LONG_SIDE_64 &&
          tx_set_type != EXT_TX_SET_LONG_SIDE_32) {
        int tx_type_idx = av2_ext_tx_ind[tx_set_type][tx_type.primary_tx];
        if (eset == 1 || eset == 2) {
          int tx_set = tx_type_idx < INTER_TX_TYPE_INDEX_COUNT ? 0 : 1;
          avm_write_symbol(
              w, tx_set,
              ec_ctx->inter_tx_type_set[eset - 1][eob_tx_ctx][square_tx_size],
              2);
          if (tx_set == 0) {
            avm_write_symbol(w, tx_type_idx,
                             ec_ctx->inter_tx_type_idx[eset - 1][eob_tx_ctx],
                             INTER_TX_TYPE_INDEX_COUNT);
          } else {
            (eset == 1)
                ? avm_write_symbol(w, tx_type_idx - INTER_TX_TYPE_INDEX_COUNT,
                                   ec_ctx->inter_tx_type_offset_1[eob_tx_ctx],
                                   INTER_TX_TYPE_OFFSET1_COUNT)
                : avm_write_symbol(w, tx_type_idx - INTER_TX_TYPE_INDEX_COUNT,
                                   ec_ctx->inter_tx_type_offset_2[eob_tx_ctx],
                                   INTER_TX_TYPE_OFFSET2_COUNT);
          }
        } else {
          avm_write_symbol(
              w, tx_type_idx,
              ec_ctx->inter_ext_tx_cdf[eset][eob_tx_ctx][square_tx_size],
              av2_num_ext_tx_set[tx_set_type]);
        }
      } else {
        bool is_long_side_dct = is_dct_type(tx_size, tx_type.primary_tx);
        if (tx_size_sqr_up == TX_32X32) {
          avm_write_symbol(w, is_long_side_dct, ec_ctx->tx_ext_32_cdf[is_inter],
                           2);
        }
        int tx_type_idx = get_idx_from_txtype_for_large_txfm(
            tx_set_type, tx_type.primary_tx,
            is_long_side_dct);  // 0: DCT_DCT, 1: ADST, 2: FLIPADST,
                                // 3: Identity

        avm_write_symbol(
            w, tx_type_idx,
            ec_ctx->inter_ext_tx_short_side_cdf[eob_tx_ctx][square_tx_size], 4);
      }
    } else {
      if (cm->features.reduced_tx_set_used == 2) {
        assert(tx_type.primary_tx == DCT_DCT);
        return;
      }
      if (tx_set_type != EXT_TX_SET_LONG_SIDE_64 &&
          tx_set_type != EXT_TX_SET_LONG_SIDE_32) {
        avm_write_symbol(
            w,
            av2_tx_type_to_idx(tx_type.primary_tx, tx_set_type, intra_dir,
                               size_info),
            ec_ctx->intra_ext_tx_cdf[eset +
                                     (features->reduced_tx_set_used ? 1 : 0)]
                                    [square_tx_size],
            features->reduced_tx_set_used
                ? av2_num_reduced_tx_set[features->reduced_tx_set_used - 1]
                : av2_num_ext_tx_set_intra[tx_set_type]);
      } else {
        int is_long_side_dct = is_dct_type(tx_size, tx_type.primary_tx);
        if (tx_size_sqr_up == TX_32X32) {
          avm_write_symbol(w, is_long_side_dct, ec_ctx->tx_ext_32_cdf[is_inter],
                           2);
        }

        int tx_type_idx = get_idx_from_txtype_for_large_txfm(
            tx_set_type, tx_type.primary_tx,
            is_long_side_dct);  // 0: DCT_DCT, 1: ADST, 2: FLIPADST,
                                // 3: Identity
        avm_write_symbol(w, tx_type_idx,
                         ec_ctx->intra_ext_tx_short_side_cdf[square_tx_size],
                         4);
      }
    }
  }
}

void av2_write_cctx_type(const AV2_COMMON *const cm, const MACROBLOCKD *xd,
                         CctxType cctx_type, TX_SIZE tx_size, avm_writer *w) {
  MB_MODE_INFO *mbmi = xd->mi[0];
  assert(xd->is_chroma_ref);
  if (!mbmi->skip_txfm[xd->tree_type == CHROMA_PART] &&
      !segfeature_active(&cm->seg, mbmi->segment_id, SEG_LVL_SKIP)) {
    FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
    (void)tx_size;
    avm_write_symbol(w, cctx_type, ec_ctx->cctx_type_cdf, CCTX_TYPES);
  }
}

// This function writes a 'secondary tx set' onto the bitstream
static void write_sec_tx_set(FRAME_CONTEXT *ec_ctx, avm_writer *w,
                             MB_MODE_INFO *mbmi, TX_SIZE tx_size,
                             TX_TYPE tx_type) {
  SEC_TX_SET stx_set_flag = tx_type.sec_set;
  assert(av2_tx_type_in_range(tx_type.primary_tx, tx_type.sec_tx, stx_set_flag,
                              tx_size_wide[tx_size], tx_size_high[tx_size]));
  if (tx_type.primary_tx == ADST_ADST) stx_set_flag -= IST_SET_SIZE;
  uint8_t intra_mode = get_intra_mode(mbmi, PLANE_TYPE_Y);
  if (tx_type.primary_tx == ADST_ADST && tx_size_wide[tx_size] >= 8 &&
      tx_size_high[tx_size] >= 8) {
    uint8_t stx_set_in_bitstream =
        most_probable_stx_mapping_ADST_ADST[intra_mode][stx_set_flag];
    avm_write_symbol(w, stx_set_in_bitstream,
                     ec_ctx->most_probable_stx_set_cdf_ADST_ADST,
                     IST_REDUCED_SET_SIZE);
  } else {
    uint8_t stx_set_in_bitstream =
        most_probable_stx_mapping[intra_mode][stx_set_flag];
    avm_write_symbol(w, stx_set_in_bitstream, ec_ctx->most_probable_stx_set_cdf,
                     IST_SET_SIZE);
  }
}

void av2_write_sec_tx_type(const AV2_COMMON *const cm, const MACROBLOCKD *xd,
                           TX_TYPE tx_type, TX_SIZE tx_size, uint16_t eob,
                           avm_writer *w) {
  MB_MODE_INFO *mbmi = xd->mi[0];
  const FeatureFlags *const features = &cm->features;
  const int is_inter = is_inter_block(mbmi, xd->tree_type);

  // IST disabled for lossless
  if (xd->lossless[mbmi->segment_id]) return;

  assert(av2_tx_type_in_range(tx_type.primary_tx, tx_type.sec_tx,
                              tx_type.sec_set, tx_size_wide[tx_size],
                              tx_size_high[tx_size]));

  if (get_ext_tx_types(tx_size, is_inter, features->reduced_tx_set_used) > 1 &&
      !mbmi->skip_txfm[xd->tree_type == CHROMA_PART] &&
      !segfeature_active(&cm->seg, mbmi->segment_id, SEG_LVL_SKIP)) {
    FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
    const TX_SIZE square_tx_size = txsize_sqr_map[tx_size];
    const SEC_TX_TYPE stx_flag = tx_type.sec_tx;
    if (block_signals_sec_tx_type(xd, tx_size, tx_type.primary_tx, eob)) {
      avm_write_symbol(w, stx_flag, ec_ctx->stx_cdf[is_inter][square_tx_size],
                       STX_TYPES);
      if (stx_flag > 0 && !is_inter) {
        write_sec_tx_set(ec_ctx, w, mbmi, tx_size, tx_type);
      }
    }
  } else {
    FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
    const TX_SIZE square_tx_size = txsize_sqr_map[tx_size];
    SEC_TX_TYPE stx_flag = tx_type.sec_tx;
    if (block_signals_sec_tx_type(xd, tx_size, tx_type.primary_tx, eob)) {
      avm_write_symbol(w, stx_flag, ec_ctx->stx_cdf[is_inter][square_tx_size],
                       STX_TYPES);
      if (stx_flag > 0 && !is_inter) {
        write_sec_tx_set(ec_ctx, w, mbmi, tx_size, tx_type);
      }
    }
  }
}

static AVM_INLINE void write_mrl_index(FRAME_CONTEXT *ec_ctx,
                                       const MB_MODE_INFO *neighbor0,
                                       const MB_MODE_INFO *neighbor1,
                                       uint8_t mrl_index, avm_writer *w) {
  int ctx = get_mrl_index_ctx(neighbor0, neighbor1);
  avm_cdf_prob *mrl_cdf = ec_ctx->mrl_index_cdf[ctx];
  avm_write_symbol(w, mrl_index, mrl_cdf, MRL_LINE_NUMBER);
}

static AVM_INLINE void write_multi_line_mrl(FRAME_CONTEXT *ec_ctx,
                                            const MB_MODE_INFO *neighbor0,
                                            const MB_MODE_INFO *neighbor1,
                                            bool multi_line_mrl,
                                            avm_writer *w) {
  int multi_line_mrl_ctx = get_multi_line_mrl_index_ctx(neighbor0, neighbor1);
  avm_cdf_prob *multi_line_mrl_cdf =
      ec_ctx->multi_line_mrl_cdf[multi_line_mrl_ctx];
  avm_write_symbol(w, multi_line_mrl, multi_line_mrl_cdf, 2);
}

static AVM_INLINE void write_dpcm_index(FRAME_CONTEXT *ec_ctx,
                                        uint8_t dpcm_mode, avm_writer *w) {
  avm_write_symbol(w, dpcm_mode, ec_ctx->dpcm_cdf, 2);
}

static AVM_INLINE void write_dpcm_vert_horz_mode(FRAME_CONTEXT *ec_ctx,
                                                 uint8_t dpcm_vert_horz_mode,
                                                 avm_writer *w) {
  avm_write_symbol(w, dpcm_vert_horz_mode, ec_ctx->dpcm_vert_horz_cdf, 2);
}

static AVM_INLINE void write_dpcm_uv_index(FRAME_CONTEXT *ec_ctx,
                                           uint8_t dpcm_uv_mode,
                                           avm_writer *w) {
  avm_write_symbol(w, dpcm_uv_mode, ec_ctx->dpcm_uv_cdf, 2);
}

static AVM_INLINE void write_dpcm_uv_vert_horz_mode(
    FRAME_CONTEXT *ec_ctx, uint8_t dpcm_uv_vert_horz_mode, avm_writer *w) {
  avm_write_symbol(w, dpcm_uv_vert_horz_mode, ec_ctx->dpcm_uv_vert_horz_cdf, 2);
}

static AVM_INLINE void write_fsc_mode(uint8_t fsc_mode, avm_writer *w,
                                      avm_cdf_prob *fsc_cdf) {
  avm_write_symbol(w, fsc_mode, fsc_cdf, FSC_MODES);
}

static AVM_INLINE void write_cfl_mhccp_switch(FRAME_CONTEXT *ec_ctx,
                                              uint8_t cfl_mhccp_switch,
                                              avm_writer *w) {
  avm_write_symbol(w, cfl_mhccp_switch, ec_ctx->cfl_mhccp_cdf,
                   CFL_MHCCP_SWITCH_NUM);
}

static AVM_INLINE void write_cfl_index(FRAME_CONTEXT *ec_ctx, uint8_t cfl_index,
                                       avm_writer *w) {
  avm_write_symbol(w, cfl_index, ec_ctx->cfl_index_cdf, CFL_TYPE_COUNT - 1);
}

// write MHCCP filter direction
static AVM_INLINE void write_mh_dir(avm_cdf_prob *mh_dir_cdf, uint8_t mh_dir,
                                    avm_writer *w) {
  avm_write_symbol(w, mh_dir, mh_dir_cdf, MHCCP_MODE_NUM);
}

static AVM_INLINE void write_cfl_alphas(FRAME_CONTEXT *const ec_ctx,
                                        uint8_t idx, int8_t joint_sign,
                                        avm_writer *w) {
  avm_write_symbol(w, joint_sign, ec_ctx->cfl_sign_cdf, CFL_JOINT_SIGNS);
  // Magnitudes are only signaled for nonzero codes.
  if (CFL_SIGN_U(joint_sign) != CFL_SIGN_ZERO) {
    avm_cdf_prob *cdf_u = ec_ctx->cfl_alpha_cdf[CFL_CONTEXT_U(joint_sign)];
    avm_write_symbol(w, CFL_IDX_U(idx), cdf_u, CFL_ALPHABET_SIZE);
  }
  if (CFL_SIGN_V(joint_sign) != CFL_SIGN_ZERO) {
    avm_cdf_prob *cdf_v = ec_ctx->cfl_alpha_cdf[CFL_CONTEXT_V(joint_sign)];
    avm_write_symbol(w, CFL_IDX_V(idx), cdf_v, CFL_ALPHABET_SIZE);
  }
}

static AVM_INLINE void write_gdf(const AV2_COMMON *cm, MACROBLOCKD *const xd,
                                 avm_writer *w) {
  if (!is_allow_gdf(cm)) return;
  if ((cm->gdf_info.gdf_mode < 2) || (cm->gdf_info.gdf_block_num <= 1)) return;
  if ((xd->mi_row % cm->mib_size != 0) || (xd->mi_col % cm->mib_size != 0))
    return;

  const int blk_size = cm->gdf_info.gdf_block_size;
  const int mi_row_end = xd->mi_row + cm->mib_size;
  const int mi_col_end = xd->mi_col + cm->mib_size;
  if (blk_size % MI_SIZE == 0) {
    const int step = blk_size >> MI_SIZE_LOG2;
    const int start_row =
        ((xd->mi_row + step - 1) / step) * step;
    const int start_col =
        ((xd->mi_col + step - 1) / step) * step;
    for (int mi_row = start_row; mi_row < mi_row_end; mi_row += step) {
      const int blk_row = (mi_row << MI_SIZE_LOG2) / blk_size;
      const int row_base = blk_row * cm->gdf_info.gdf_block_num_w;
      for (int mi_col = start_col; mi_col < mi_col_end; mi_col += step) {
        const int blk_idx =
            row_base + ((mi_col << MI_SIZE_LOG2) / blk_size);
        if (blk_idx < cm->gdf_info.gdf_block_num) {
          avm_write_symbol(w, cm->gdf_info.gdf_block_flags[blk_idx],
                           xd->tile_ctx->gdf_cdf, 2);
        }
      }
    }
    return;
  }

  for (int mi_row = xd->mi_row; mi_row < mi_row_end; mi_row++) {
    for (int mi_col = xd->mi_col; mi_col < mi_col_end; mi_col++) {
      int blk_idx =
          gdf_get_block_idx(cm, mi_row << MI_SIZE_LOG2, mi_col << MI_SIZE_LOG2);
      if (blk_idx >= 0) {
        avm_write_symbol(w, cm->gdf_info.gdf_block_flags[blk_idx],
                         xd->tile_ctx->gdf_cdf, 2);
      }
    }
  }
}

static AVM_INLINE void write_cdef(const AV2_COMMON *cm, MACROBLOCKD *const xd,
                                  avm_writer *w, int skip) {
  if (cm->features.coded_lossless) return;
  if (!cm->cdef_info.cdef_frame_enable) return;

  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;

  // At the start of a superblock, mark that we haven't yet written CDEF
  // strengths for any of the CDEF units contained in this superblock.
  const int sb_mask = (cm->mib_size - 1);
  const int mi_row_in_sb = (mi_row & sb_mask);
  const int mi_col_in_sb = (mi_col & sb_mask);
  if (mi_row_in_sb == 0 && mi_col_in_sb == 0) {
    av2_zero(xd->cdef_transmitted);
  }

  // Find index of this CDEF unit in this superblock.
  const int index = av2_get_cdef_transmitted_index(mi_row, mi_col);

  // Write CDEF strength to the first non-skip coding block in this CDEF unit.
  if (!xd->cdef_transmitted[index] &&
      (cm->cdef_info.cdef_on_skip_txfm_frame_enable == 1 || !skip)) {
    const int grid_idx = fetch_cdef_mi_grid_index(cm, xd);
    const MB_MODE_INFO *const mbmi = mi_params->mi_grid_base[grid_idx];
    if (cm->cdef_info.nb_cdef_strengths > 1) {
      const int cdef_strength_index0_ctx = av2_get_cdef_context(cm, xd);
      const int is_strength_index0 = mbmi->cdef_strength == 0;
      avm_write_symbol(
          w, is_strength_index0,
          xd->tile_ctx->cdef_strength_index0_cdf[cdef_strength_index0_ctx], 2);
      const int nb_cdef_strengths = cm->cdef_info.nb_cdef_strengths;
      if (!is_strength_index0 && nb_cdef_strengths > 2) {
        avm_write_symbol(w, mbmi->cdef_strength - 1,
                         xd->tile_ctx->cdef_cdf[nb_cdef_strengths - 3],
                         nb_cdef_strengths - 1);
      }
    }
    xd->cdef_transmitted[index] = true;
  }
}

static AVM_INLINE void write_ccso(const AV2_COMMON *cm, MACROBLOCKD *const xd,
                                  avm_writer *w) {
  if (cm->features.coded_lossless) return;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;
  const int ccso_blk_size = get_ccso_unit_size_log2_adaptive_tile(cm);
  const int blk_mask = (1 << (ccso_blk_size - MI_SIZE_LOG2)) - 1;
  if (((mi_row | mi_col) & blk_mask) != 0 ||
      (!cm->ccso_info.ccso_enable[0] && !cm->ccso_info.ccso_enable[1] &&
       !cm->ccso_info.ccso_enable[2])) {
    return;
  }
  const MB_MODE_INFO *mbmi =
      mi_params->mi_grid_base[(mi_row & ~blk_mask) * mi_params->mi_stride +
                              (mi_col & ~blk_mask)];

  if (cm->ccso_info.ccso_enable[0]) {
    if (!cm->ccso_info.sb_reuse_ccso[0]) {
      const int ccso_ctx = av2_get_ccso_context(cm, xd, 0);
      avm_write_symbol(w, mbmi->ccso_blk_y == 0 ? 0 : 1,
                       xd->tile_ctx->ccso_cdf[0][ccso_ctx], 2);
    }
    xd->ccso_blk_y = mbmi->ccso_blk_y;
  }

  if (cm->ccso_info.ccso_enable[1]) {
    if (!cm->ccso_info.sb_reuse_ccso[1]) {
      const int ccso_ctx = av2_get_ccso_context(cm, xd, 1);
      avm_write_symbol(w, mbmi->ccso_blk_u == 0 ? 0 : 1,
                       xd->tile_ctx->ccso_cdf[1][ccso_ctx], 2);
    }
    xd->ccso_blk_u = mbmi->ccso_blk_u;
  }

  if (cm->ccso_info.ccso_enable[2]) {
    if (!cm->ccso_info.sb_reuse_ccso[2]) {
      const int ccso_ctx = av2_get_ccso_context(cm, xd, 2);
      avm_write_symbol(w, mbmi->ccso_blk_v == 0 ? 0 : 1,
                       xd->tile_ctx->ccso_cdf[2][ccso_ctx], 2);
    }
    xd->ccso_blk_v = mbmi->ccso_blk_v;
  }
}

static AVM_INLINE void write_inter_segment_id(
    AV2_COMP *cpi, avm_writer *w, const struct segmentation *const seg,
    struct segmentation_probs *const segp, int skip, int preskip) {
  MACROBLOCKD *const xd = &cpi->td.mb.e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  AV2_COMMON *const cm = &cpi->common;
  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;

  if (seg->update_map) {
    if (preskip) {
      if (!seg->segid_preskip) return;
    } else {
      if (seg->segid_preskip) return;
      if (skip) {
        write_segment_id(cpi, mbmi, w, seg, segp, 1);
        if (seg->temporal_update) mbmi->seg_id_predicted = 0;
        return;
      }
    }
    if (seg->temporal_update) {
      const BLOCK_SIZE bsize = mbmi->sb_type[PLANE_TYPE_Y];
      const int pred_segment_id =
          cm->last_frame_seg_map
              ? get_segment_id(&cm->mi_params, cm->last_frame_seg_map, bsize,
                               mi_row, mi_col)
              : 0;
      const int pred_flag = (pred_segment_id == mbmi->segment_id);
      mbmi->seg_id_predicted = pred_flag;
      avm_cdf_prob *pred_cdf = av2_get_pred_cdf_seg_id(segp, xd);
      avm_write_symbol(w, pred_flag, pred_cdf, 2);
      if (!pred_flag) {
        write_segment_id(cpi, mbmi, w, seg, segp, 0);
      }
      if (pred_flag) {
        set_spatial_segment_id(&cm->mi_params, cm->cur_frame->seg_map,
                               mbmi->sb_type[PLANE_TYPE_Y], mi_row, mi_col,
                               mbmi->segment_id);
      }
    } else {
      write_segment_id(cpi, mbmi, w, seg, segp, 0);
    }
  }
}

// If delta q is present, writes delta_q index.
// Also writes delta_q loop filter levels, if present.
static AVM_INLINE void write_delta_q_params(AV2_COMP *cpi, int skip,
                                            avm_writer *w) {
  AV2_COMMON *const cm = &cpi->common;
  const DeltaQInfo *const delta_q_info = &cm->delta_q_info;

  if (delta_q_info->delta_q_present_flag) {
    MACROBLOCK *const x = &cpi->td.mb;
    MACROBLOCKD *const xd = &x->e_mbd;
    const MB_MODE_INFO *const mbmi = xd->mi[0];
    const BLOCK_SIZE bsize = mbmi->sb_type[xd->tree_type == CHROMA_PART];
    const int super_block_upper_left =
        ((xd->mi_row & (cm->mib_size - 1)) == 0) &&
        ((xd->mi_col & (cm->mib_size - 1)) == 0);

    if ((bsize != cm->sb_size || skip == 0) && super_block_upper_left) {
      assert(mbmi->current_qindex > 0);
      const int reduced_delta_qindex =
          (mbmi->current_qindex - xd->current_base_qindex) /
          delta_q_info->delta_q_res;
      write_delta_qindex(xd, reduced_delta_qindex, w);
      xd->current_base_qindex = mbmi->current_qindex;
    }
  }
}

// write mode set index and mode index in set for y component
static AVM_INLINE void write_intra_luma_mode(MACROBLOCKD *const xd,
                                             avm_writer *w) {
  FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  const int mode_idx = mbmi->y_mode_idx;
  assert(mode_idx >= 0 && mode_idx < LUMA_MODE_COUNT);
  assert(mbmi->joint_y_mode_delta_angle >= 0 &&
         mbmi->joint_y_mode_delta_angle < LUMA_MODE_COUNT);
  if (mbmi->joint_y_mode_delta_angle < NON_DIRECTIONAL_MODES_COUNT)
    assert(mbmi->joint_y_mode_delta_angle == mbmi->y_mode_idx);
  const int context = get_y_mode_idx_ctx(xd);
  int mode_set_index = mode_idx < FIRST_MODE_COUNT ? 0 : 1;
  mode_set_index += ((mode_idx - FIRST_MODE_COUNT) / SECOND_MODE_COUNT);
  avm_write_symbol(w, mode_set_index, ec_ctx->y_mode_set_cdf, INTRA_MODE_SETS);
  if (mode_set_index == 0) {
    int mode_set_low = AVMMIN(mode_idx, LUMA_INTRA_MODE_INDEX_COUNT - 1);
    avm_write_symbol(w, mode_set_low, ec_ctx->y_mode_idx_cdf[context],
                     LUMA_INTRA_MODE_INDEX_COUNT);
    if (mode_set_low == (LUMA_INTRA_MODE_INDEX_COUNT - 1))
      avm_write_symbol(w, mode_idx - mode_set_low,
                       ec_ctx->y_mode_idx_offset_cdf[context],
                       LUMA_INTRA_MODE_OFFSET_COUNT);
  } else {
    avm_write_literal(
        w,
        mode_idx - FIRST_MODE_COUNT - (mode_set_index - 1) * SECOND_MODE_COUNT,
        4);
  }
  if (mbmi->joint_y_mode_delta_angle < NON_DIRECTIONAL_MODES_COUNT)
    assert(mbmi->joint_y_mode_delta_angle == mbmi->y_mode_idx);
}

static AVM_INLINE void write_intra_uv_mode(MACROBLOCKD *const xd,
                                           CFL_ALLOWED_TYPE cfl_allowed,
                                           avm_writer *w) {
  FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  if (cfl_allowed) {
    const int cfl_ctx = get_cfl_ctx(xd);
    avm_write_symbol(w, mbmi->uv_mode == UV_CFL_PRED, ec_ctx->cfl_cdf[cfl_ctx],
                     2);
    if (mbmi->uv_mode == UV_CFL_PRED) return;
  }

  const int uv_mode_idx = mbmi->uv_mode_idx;
  assert(uv_mode_idx >= 0 && uv_mode_idx < UV_INTRA_MODES);
  const int context = av2_is_directional_mode(mbmi->mode) ? 1 : 0;
  int mode_set_low = AVMMIN(uv_mode_idx, CHROMA_INTRA_MODE_INDEX_COUNT - 1);
  avm_write_symbol(w, mode_set_low, ec_ctx->uv_mode_cdf[context],
                   CHROMA_INTRA_MODE_INDEX_COUNT);
  if (mode_set_low == (CHROMA_INTRA_MODE_INDEX_COUNT - 1))
    avm_write_literal(w, uv_mode_idx - mode_set_low, 3);
}

static AVM_INLINE void write_intra_prediction_modes(AV2_COMP *cpi,
                                                    int is_keyframe,
                                                    avm_writer *w) {
  const AV2_COMMON *const cm = &cpi->common;
  MACROBLOCK *const x = &cpi->td.mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  const PREDICTION_MODE mode = mbmi->mode;
  const BLOCK_SIZE bsize = mbmi->sb_type[xd->tree_type == CHROMA_PART];

  // Y mode.
  if (xd->tree_type != CHROMA_PART) {
    if (xd->lossless[mbmi->segment_id]) {
      write_dpcm_index(ec_ctx, mbmi->use_dpcm_y, w);
    }
    if (xd->lossless[mbmi->segment_id]) {
      if (mbmi->use_dpcm_y == 0) {
        write_intra_luma_mode(xd, w);
      } else {
        write_dpcm_vert_horz_mode(ec_ctx, mbmi->dpcm_mode_y, w);
      }
    } else {
      write_intra_luma_mode(xd, w);
    }

    if (allow_fsc_intra(cm, bsize, mbmi) && xd->tree_type != CHROMA_PART) {
      avm_cdf_prob *fsc_cdf = get_fsc_mode_cdf(xd, bsize, is_keyframe);
      write_fsc_mode(mbmi->fsc_mode[xd->tree_type == CHROMA_PART], w, fsc_cdf);
    }

    // Encoding reference line index
    if (cm->seq_params.enable_mrls && av2_is_directional_mode(mode)) {
      if (xd->lossless[mbmi->segment_id]) {
        if (mbmi->use_dpcm_y == 0) {
          write_mrl_index(ec_ctx, xd->neighbors[0], xd->neighbors[1],
                          mbmi->mrl_index, w);
          if (mbmi->mrl_index) {
            write_multi_line_mrl(ec_ctx, xd->neighbors[0], xd->neighbors[1],
                                 mbmi->multi_line_mrl, w);
          }
        }
      } else {
        write_mrl_index(ec_ctx, xd->neighbors[0], xd->neighbors[1],
                        mbmi->mrl_index, w);
        if (mbmi->mrl_index) {
          write_multi_line_mrl(ec_ctx, xd->neighbors[0], xd->neighbors[1],
                               mbmi->multi_line_mrl, w);
        }
      }
    }
  }

  // UV mode and UV angle delta.
  if (!cm->seq_params.monochrome && xd->is_chroma_ref &&
      xd->tree_type != LUMA_PART) {
    const UV_PREDICTION_MODE uv_mode = mbmi->uv_mode;
    if (xd->lossless[mbmi->segment_id]) {
      write_dpcm_uv_index(ec_ctx, mbmi->use_dpcm_uv, w);
      if (mbmi->use_dpcm_uv == 0) {
        write_intra_uv_mode(
            xd,
            is_cfl_allowed(cm->seq_params.enable_cfl_intra, xd) ||
                is_mhccp_allowed(cm, xd),
            w);
      } else {
        write_dpcm_uv_vert_horz_mode(ec_ctx, mbmi->dpcm_mode_uv, w);
      }
    } else {
      write_intra_uv_mode(xd,
                          is_cfl_allowed(cm->seq_params.enable_cfl_intra, xd) ||
                              is_mhccp_allowed(cm, xd),
                          w);
    }

    if (uv_mode == UV_CFL_PRED) {
      if (is_mhccp_allowed(cm, xd)) {
        if (cm->seq_params.enable_cfl_intra)
          write_cfl_mhccp_switch(ec_ctx, mbmi->cfl_idx == CFL_MULTI_PARAM, w);
        if (mbmi->cfl_idx != CFL_MULTI_PARAM) {
          write_cfl_index(ec_ctx, mbmi->cfl_idx, w);
        }
      } else if (cm->seq_params.enable_cfl_intra) {
        write_cfl_index(ec_ctx, mbmi->cfl_idx, w);
      }
      if (mbmi->cfl_idx == CFL_MULTI_PARAM) {
        const uint8_t mh_size_group = size_group_lookup[bsize];
        avm_cdf_prob *mh_dir_cdf = ec_ctx->filter_dir_cdf[mh_size_group];
        write_mh_dir(mh_dir_cdf, mbmi->mh_dir, w);
      }
      if (mbmi->cfl_idx == 0)
        write_cfl_alphas(ec_ctx, mbmi->cfl_alpha_idx, mbmi->cfl_alpha_signs, w);
    }
  }
  // Palette.
  if (av2_allow_palette(PLANE_TYPE_Y, cm->features.allow_screen_content_tools,
                        bsize)) {
    write_palette_mode_info(cm, xd, mbmi, w);
  }
  // Intra ML prediction
  write_intra_dip_mode_info(cm, xd, mbmi, w);
}

static INLINE int16_t mode_context_analyzer(
    const int16_t mode_context, const MV_REFERENCE_FRAME *const rf) {
  (void)rf;
  return mode_context;
}

static INLINE int_mv get_ref_mv_from_stack(
    int ref_idx, const MV_REFERENCE_FRAME *ref_frame, int ref_mv_idx,
    const MB_MODE_INFO_EXT_FRAME *mbmi_ext_frame, const MB_MODE_INFO *mbmi) {
  const int8_t ref_frame_type = av2_ref_frame_type(ref_frame);
  const CANDIDATE_MV *curr_ref_mv_stack =
      has_second_drl(mbmi) ? mbmi_ext_frame->ref_mv_stack[ref_idx]
                           : mbmi_ext_frame->ref_mv_stack[0];

  if (is_inter_ref_frame(ref_frame[1])) {
    assert(ref_idx == 0 || ref_idx == 1);
    return ref_idx && !has_second_drl(mbmi)
               ? curr_ref_mv_stack[ref_mv_idx].comp_mv
               : curr_ref_mv_stack[ref_mv_idx].this_mv;
  }

  assert(ref_idx == 0);
  if (ref_mv_idx < mbmi_ext_frame->ref_mv_count[0]) {
    return curr_ref_mv_stack[ref_mv_idx].this_mv;
  } else if (is_tip_ref_frame(ref_frame_type)) {
    int_mv zero_mv;
    zero_mv.as_int = 0;
    return zero_mv;
  } else {
    return mbmi_ext_frame->global_mvs[ref_frame_type];
  }
}

static INLINE int_mv get_ref_mv(const MACROBLOCK *x, int ref_idx) {
  const MACROBLOCKD *xd = &x->e_mbd;
  const MB_MODE_INFO *mbmi = xd->mi[0];
  const int ref_mv_idx = get_ref_mv_idx(mbmi, ref_idx);
  assert(IMPLIES(have_nearmv_newmv_in_inter_mode(mbmi->mode),
                 has_second_ref(mbmi)));
  return get_ref_mv_from_stack(ref_idx, mbmi->ref_frame, ref_mv_idx,
                               x->mbmi_ext_frame, mbmi);
}

// This function write the refinemv_flag ( if require) to the bitstream
static void write_refinemv_flag(const AV2_COMMON *const cm,
                                MACROBLOCKD *const xd, avm_writer *w,
                                BLOCK_SIZE bsize) {
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  int signal_refinemv = switchable_refinemv_flag(cm, mbmi);

  if (signal_refinemv) {
    const int refinemv_ctx = av2_get_refinemv_context(cm, xd, bsize);
    assert(mbmi->refinemv_flag < REFINEMV_NUM_MODES);
    avm_write_symbol(w, mbmi->refinemv_flag,
                     xd->tile_ctx->refinemv_flag_cdf[refinemv_ctx],
                     REFINEMV_NUM_MODES);

  } else {
    assert(mbmi->refinemv_flag == get_default_refinemv_flag(cm, mbmi));
  }
}

static void write_pb_mv_precision(const AV2_COMMON *const cm,
                                  MACROBLOCKD *const xd, avm_writer *w) {
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  assert(mbmi->pb_mv_precision <= mbmi->max_mv_precision);
  assert(mbmi->max_mv_precision == xd->sbi->sb_mv_precision);

  assert(av2_get_mbmi_max_mv_precision(cm, xd->sbi, mbmi) ==
         mbmi->max_mv_precision);

  const int down_ctx = av2_get_pb_mv_precision_down_context(cm, xd);

  assert(mbmi->most_probable_pb_mv_precision <= mbmi->max_mv_precision);
  assert(mbmi->most_probable_pb_mv_precision ==
         cm->features.most_probable_fr_mv_precision);

  // One binary symbol is used to signal if the precision is same as the most
  // probable precision.
  // mpp_flag == 1 indicates that the precision is same as the most probable
  // precision in current implementaion, the most probable precision is same as
  // the maximum precision value of the block.
  const int mpp_flag_context = av2_get_mpp_flag_context(cm, xd);
  const int mpp_flag =
      (mbmi->pb_mv_precision == mbmi->most_probable_pb_mv_precision);
  avm_write_symbol(w, mpp_flag,
                   xd->tile_ctx->pb_mv_mpp_flag_cdf[mpp_flag_context], 2);

  if (!mpp_flag) {
    const PRECISION_SET *precision_def =
        &av2_mv_precision_sets[mbmi->mb_precision_set];

    // instead of directly signaling the precision value, we signal index ( i.e.
    // down) of the precision
    int down = av2_get_pb_mv_precision_index(mbmi);
    int nsymbs = precision_def->num_precisions - 1;
    assert(down >= 0 && down <= nsymbs);
    avm_write_symbol(
        w, down,
        xd->tile_ctx->pb_mv_precision_cdf[down_ctx][mbmi->max_mv_precision -
                                                    MV_PRECISION_HALF_PEL],
        nsymbs);
  }
}

static AVM_INLINE void pack_inter_mode_mvs(AV2_COMP *cpi, avm_writer *w) {
  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCK *const x = &cpi->td.mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
  const struct segmentation *const seg = &cm->seg;
  struct segmentation_probs *const segp = &ec_ctx->seg;
  MB_MODE_INFO *mbmi = xd->mi[0];
  const MB_MODE_INFO_EXT_FRAME *const mbmi_ext_frame = x->mbmi_ext_frame;
  const PREDICTION_MODE mode = mbmi->mode;
  const int segment_id = mbmi->segment_id;
  const BLOCK_SIZE bsize = mbmi->sb_type[PLANE_TYPE_Y];
  const MvSubpelPrecision pb_mv_precision = mbmi->pb_mv_precision;

  const int is_intrabc = is_intrabc_block(mbmi, xd->tree_type);
  const int is_inter = is_inter_block(mbmi, xd->tree_type) && !is_intrabc;
  const int is_compound = has_second_ref(mbmi);
  int ref;

  // Small per-block mask of shared reference, precision and motion
  // predicates reused by the inter syntax writer below. Context-dependent
  // decisions are still evaluated only in place.
  enum {
    INTER_SYNTAX_INTER = 1 << 0,
    INTER_SYNTAX_COMPOUND = 1 << 1,
    INTER_SYNTAX_INTRABC = 1 << 2,
    INTER_SYNTAX_TIP = 1 << 3,
    INTER_SYNTAX_COMPOUND_MODE = 1 << 4,
    INTER_SYNTAX_SINGLE_MODE = 1 << 5,
    INTER_SYNTAX_HAVE_DRL = 1 << 6,
    INTER_SYNTAX_JOINT_MVD = 1 << 7,
    INTER_SYNTAX_AMVD = 1 << 8,
    INTER_SYNTAX_WARP_INTER_INTRA = 1 << 9,
    INTER_SYNTAX_PRECISION_ACTIVE = 1 << 10,
    INTER_SYNTAX_WARPMV_MVD = 1 << 11,
    INTER_SYNTAX_MOTION_VARIATION = 1 << 12,
  };
  unsigned int syntax_mask = is_intrabc ? INTER_SYNTAX_INTRABC : 0;
  if (is_inter) {
    syntax_mask |= INTER_SYNTAX_INTER;
    if (is_compound) syntax_mask |= INTER_SYNTAX_COMPOUND;
    if (is_tip_ref_frame(mbmi->ref_frame[0]))
      syntax_mask |= INTER_SYNTAX_TIP;
    if (is_inter_compound_mode(mode))
      syntax_mask |= INTER_SYNTAX_COMPOUND_MODE;
    if (is_inter_singleref_mode(mode))
      syntax_mask |= INTER_SYNTAX_SINGLE_MODE;
    if (have_drl_index(mode)) syntax_mask |= INTER_SYNTAX_HAVE_DRL;
    if (is_joint_mvd_coding_mode(mode))
      syntax_mask |= INTER_SYNTAX_JOINT_MVD;
    if (allow_amvd_mode(mode)) syntax_mask |= INTER_SYNTAX_AMVD;
    if (allow_warp_inter_intra(mbmi))
      syntax_mask |= INTER_SYNTAX_WARP_INTER_INTRA;
    if (is_pb_mv_precision_active(cm, mbmi, bsize))
      syntax_mask |= INTER_SYNTAX_PRECISION_ACTIVE;
    if (allow_warpmv_with_mvd_coding(cm, mbmi))
      syntax_mask |= INTER_SYNTAX_WARPMV_MVD;
    if (is_motion_variation_allowed_bsize(mbmi->sb_type[PLANE_TYPE_Y],
                                          xd->mi_row, xd->mi_col))
      syntax_mask |= INTER_SYNTAX_MOTION_VARIATION;
  }

  assert(IMPLIES(bsize == BLOCK_4X4, !is_inter && !mbmi->skip_mode));
  if (xd->tree_type != CHROMA_PART)
    write_inter_segment_id(cpi, w, seg, segp, 0, 1);

  write_skip_mode(cm, xd, mbmi, w);

  if (!mbmi->skip_mode) {
    write_is_inter(cm, xd, mbmi->segment_id, w, is_inter);

    if (!is_inter && av2_allow_intrabc(cm, xd, bsize) &&
        xd->tree_type != CHROMA_PART) {
      const int use_intrabc = (syntax_mask & INTER_SYNTAX_INTRABC) != 0;
      if (xd->tree_type == CHROMA_PART) assert(use_intrabc == 0);
      const int intrabc_ctx = get_intrabc_ctx(xd);
      avm_write_symbol(w, use_intrabc, ec_ctx->intrabc_cdf[intrabc_ctx], 2);
    }
  }

  int skip = 0;
  if (is_inter || (syntax_mask & INTER_SYNTAX_INTRABC)) {
    skip = write_skip(cm, xd, segment_id, mbmi, w);
    if (!skip && !bru_is_sb_active(cm, xd->mi_col, xd->mi_row)) {
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "Invalid BRU skip_txfm: only active SB has transform");
    }
  }

  if (xd->tree_type != CHROMA_PART)
    write_inter_segment_id(cpi, w, seg, segp, skip, 0);

  // check BRU inter prediction motion vector
  if (is_inter && !bru_is_valid_inter(cm, xd)) {
    avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                       "Invalid BRU inter prediction");
  }

  if (xd->tree_type != CHROMA_PART) write_gdf(cm, xd, w);

  if (xd->tree_type != CHROMA_PART) write_cdef(cm, xd, w, skip);

  if (cm->seq_params.enable_ccso && xd->tree_type != CHROMA_PART)
    write_ccso(cm, xd, w);

  if (xd->tree_type != CHROMA_PART) write_delta_q_params(cpi, skip, w);

  assert(IMPLIES(xd->lossless[mbmi->segment_id],
                 !cpi->common.delta_q_info.delta_q_present_flag));

  const int seg_qindex =
      av2_get_qindex(&cm->seg, mbmi->segment_id,
                     cpi->common.delta_q_info.delta_q_present_flag
                         ? xd->current_base_qindex
                         : cpi->common.quant_params.base_qindex,
                     cm->seq_params.bit_depth);
  get_qindex_with_offsets(cm, seg_qindex,
                          ((MB_MODE_INFO *)mbmi)->final_qindex_dc,
                          ((MB_MODE_INFO *)mbmi)->final_qindex_ac);

#ifndef NDEBUG
  const CommonQuantParams *const quant_params = &cm->quant_params;
  for (int k = 0; k < av2_num_planes(cm); k++) {
    assert(IMPLIES(
        xd->lossless[mbmi->segment_id],
        mbmi->final_qindex_dc[k] == 0 && mbmi->final_qindex_ac[k] == 0));

    assert(
        IMPLIES(!cpi->common.delta_q_info.delta_q_present_flag && !seg->enabled,
                mbmi->final_qindex_dc[k] == cm->quant_params.base_qindex &&
                    mbmi->final_qindex_ac[k] == cm->quant_params.base_qindex));

    if (cpi->common.delta_q_info.delta_q_present_flag) {
      const int dc_delta_q = k == 0 ? quant_params->y_dc_delta_q
                                    : (k == 1 ? quant_params->u_dc_delta_q
                                              : quant_params->v_dc_delta_q);
      const int ac_delta_q = k == 0 ? 0
                                    : (k == 1 ? quant_params->u_ac_delta_q
                                              : quant_params->v_ac_delta_q);
      assert(mbmi->final_qindex_dc[k] ==
             av2_q_clamped(seg_qindex, dc_delta_q,
                           k == 0 ? cm->seq_params.base_y_dc_delta_q
                                  : cm->seq_params.base_uv_dc_delta_q,
                           cm->seq_params.bit_depth));

      assert(mbmi->final_qindex_ac[k] ==
             av2_q_clamped(seg_qindex, ac_delta_q,
                           k == 0 ? 0 : cm->seq_params.base_uv_ac_delta_q,
                           cm->seq_params.bit_depth));
    }
  }
#endif  // NDEBUG

  assert(IMPLIES(mbmi->refinemv_flag,
                 mbmi->skip_mode ? is_refinemv_allowed_skip_mode(cm, mbmi)
                                 : is_refinemv_allowed(cm, mbmi, bsize)));
  if (mbmi->refinemv_flag && switchable_refinemv_flag(cm, mbmi)) {
    assert(mbmi->interinter_comp.type == COMPOUND_AVERAGE);
    assert(mbmi->comp_group_idx == 0);
    assert(mbmi->bawp_flag[0] == 0);
  }
  assert(IMPLIES(mbmi->refinemv_flag, mbmi->cwp_idx == CWP_EQUAL));
  // Just for debugging purpose
  if (mbmi->mode == WARPMV) {
    assert(mbmi->skip_mode == 0);
    assert(mbmi->motion_mode == WARP_DELTA);
    assert(get_ref_mv_idx(mbmi, 0) == 0);
    assert(get_ref_mv_idx(mbmi, 1) == 0);
    assert(!is_tip_ref_frame(mbmi->ref_frame[0]));
    assert(is_inter);
    assert(!have_drl_index(mode));
    assert(mbmi->pb_mv_precision == mbmi->max_mv_precision);
    assert(mbmi->bawp_flag[0] == 0);
  }

  if (!is_inter && av2_allow_intrabc(cm, xd, bsize) &&
      xd->tree_type != CHROMA_PART) {
    write_intrabc_info(cm->features.max_bvp_drl_bits, cm, xd, mbmi_ext_frame,
                       w);
    if (syntax_mask & INTER_SYNTAX_INTRABC) return;
  }

  if (mbmi->skip_mode) {
    av2_collect_neighbors_ref_counts(xd);
    write_drl_idx(cm->features.max_drl_bits, mbmi_ext_frame->mode_context,
                  ec_ctx, mbmi, mbmi_ext_frame, w);
    return;
  }
  if (!is_inter) {
    write_intra_prediction_modes(cpi, mbmi->region_type == INTRA_REGION, w);
  } else {
    int16_t mode_ctx;

    av2_collect_neighbors_ref_counts(xd);

    if (is_tip_allowed(cm, xd)) {
      const int tip_ctx = get_tip_ctx(xd);
      avm_write_symbol(w, (syntax_mask & INTER_SYNTAX_TIP) != 0,
                       ec_ctx->tip_cdf[tip_ctx], 2);
    }

    if (!(syntax_mask & INTER_SYNTAX_TIP)) write_ref_frames(cm, xd, w);

    mode_ctx =
        mode_context_analyzer(mbmi_ext_frame->mode_context, mbmi->ref_frame);

    const int jmvd_base_ref_list = get_joint_mvd_base_ref_list(cm, mbmi);

    // If segment skip is not enabled code the mode.
    if (!segfeature_active(seg, segment_id, SEG_LVL_SKIP)) {
      if (syntax_mask & INTER_SYNTAX_COMPOUND_MODE)
        write_inter_compound_mode(xd, w, mode, cm, mbmi, mode_ctx);
      else if (syntax_mask & INTER_SYNTAX_SINGLE_MODE)
        write_inter_mode(w, mode, ec_ctx, mode_ctx, cm, xd, mbmi, bsize);

      if (cm->seq_params.enable_adaptive_mvd &&
          (syntax_mask & INTER_SYNTAX_AMVD)) {
        int amvd_index = amvd_mode_to_index(mbmi->mode);
        assert(amvd_index >= 0);
        int amvd_ctx = get_amvd_context(xd);
        avm_write_symbol(w, mbmi->use_amvd,
                         ec_ctx->amvd_mode_cdf[amvd_index][amvd_ctx], 2);
      }
      if (cm->features.enable_bawp &&
          av2_allow_bawp(cm, mbmi, xd->mi_row, xd->mi_col)) {
        avm_write_symbol(w, mbmi->bawp_flag[0] > 0, xd->tile_ctx->bawp_cdf[0],
                         2);
        if (mbmi->bawp_flag[0] > 0 && av2_allow_explicit_bawp(mbmi)) {
          const int ctx_index =
              (mbmi->mode == NEARMV)
                  ? 0
                  : ((mbmi->mode == NEWMV && mbmi->use_amvd) ? 1 : 2);
          avm_write_symbol(w, mbmi->bawp_flag[0] > 1,
                           xd->tile_ctx->explicit_bawp_cdf[ctx_index], 2);
          if (mbmi->bawp_flag[0] > 1) {
            avm_write_symbol(w, mbmi->bawp_flag[0] - 2,
                             xd->tile_ctx->explicit_bawp_scale_cdf,
                             EXPLICIT_BAWP_SCALE_CNT);
          }
        }
      }

      if (!cm->seq_params.monochrome && xd->is_chroma_ref &&
          mbmi->bawp_flag[0]) {
        avm_write_symbol(w, mbmi->bawp_flag[1] == 1, xd->tile_ctx->bawp_cdf[1],
                         2);
      } else {
        assert(mbmi->bawp_flag[1] == 0);
      }

      if ((syntax_mask & INTER_SYNTAX_MOTION_VARIATION) &&
          !(syntax_mask & INTER_SYNTAX_TIP) && !mbmi->skip_mode &&
          (!(syntax_mask & INTER_SYNTAX_COMPOUND) ||
           is_compound_warp_causal_allowed(cm, xd, mbmi))) {
        int pts[SAMPLES_ARRAY_SIZE], pts_inref[SAMPLES_ARRAY_SIZE];
        mbmi->num_proj_ref[0] = mbmi->num_proj_ref[1] = 0;
        mbmi->num_proj_ref[0] = av2_findSamples(cm, xd, pts, pts_inref, 0);
        if (syntax_mask & INTER_SYNTAX_COMPOUND)
          mbmi->num_proj_ref[1] = av2_findSamples(cm, xd, pts, pts_inref, 1);
      }
      write_motion_mode(cm, xd, mbmi, mbmi_ext_frame, w);
      if (mbmi->motion_mode == WARP_DELTA)
        write_warp_ref_idx(xd->tile_ctx, mbmi, w);

      if (syntax_mask & INTER_SYNTAX_WARPMV_MVD) {
        write_warpmv_with_mvd_flag(xd->tile_ctx, mbmi, w);
      } else {
        assert(mbmi->warpmv_with_mvd_flag == 0);
      }

      write_jmvd_scale_mode(xd, w, mbmi);
      int max_drl_bits = cm->features.max_drl_bits;
      if (syntax_mask & INTER_SYNTAX_HAVE_DRL) {
        write_drl_idx(max_drl_bits, mbmi_ext_frame->mode_context, ec_ctx, mbmi,
                      mbmi_ext_frame, w);
      } else {
        assert(get_ref_mv_idx(mbmi, 0) == 0);
        assert(get_ref_mv_idx(mbmi, 1) == 0);
      }
      if (syntax_mask & INTER_SYNTAX_PRECISION_ACTIVE) {
        write_pb_mv_precision(cm, xd, w);
      }
    }
    MV mv_diff[2] = { kZeroMv, kZeroMv };
    const int is_adaptive_mvd = enable_adaptive_mvd_resolution(cm, mbmi);
    int num_signaled_mvd = 0;
    int start_signaled_mvd_idx = 0;
    if (mbmi->mode == WARPMV && mbmi->warpmv_with_mvd_flag) {
      nmv_context *nmvc = &ec_ctx->nmvc;
      WarpedMotionParams ref_warp_model =
          x->mbmi_ext_frame->warp_param_stack[mbmi->warp_ref_idx].wm_params;
      int_mv ref_mv =
          get_mv_from_wrl(xd, &ref_warp_model, mbmi->pb_mv_precision, bsize,
                          xd->mi_col, xd->mi_row);
      num_signaled_mvd = 1;
      start_signaled_mvd_idx = 0;

      get_mvd_from_ref_mv(mbmi->mv[0].as_mv, ref_mv.as_mv, is_adaptive_mvd,
                          pb_mv_precision, &mv_diff[0]);
      av2_encode_mv(cpi, mbmi->mv[0].as_mv, w, nmvc, mv_diff[0],
                    pb_mv_precision, is_adaptive_mvd);

    } else {
      if (have_newmv_in_each_reference(mode)) {
        num_signaled_mvd = 1 + is_compound;
        start_signaled_mvd_idx = 0;
        for (ref = 0; ref < 1 + is_compound; ++ref) {
          nmv_context *nmvc = &ec_ctx->nmvc;
          int_mv ref_mv = get_ref_mv(x, ref);

          get_mvd_from_ref_mv(mbmi->mv[ref].as_mv, ref_mv.as_mv,
                              is_adaptive_mvd, pb_mv_precision, &mv_diff[ref]);
          av2_encode_mv(cpi, mbmi->mv[ref].as_mv, w, nmvc, mv_diff[ref],
                        pb_mv_precision, is_adaptive_mvd);
        }
      } else if (mode == NEAR_NEWMV || mode == NEAR_NEWMV_OPTFLOW ||
                 ((syntax_mask & INTER_SYNTAX_JOINT_MVD) &&
                  jmvd_base_ref_list == 1)) {
        nmv_context *nmvc = &ec_ctx->nmvc;
        int_mv ref_mv = get_ref_mv(x, 1);

        num_signaled_mvd = 1;
        start_signaled_mvd_idx = 1;
        get_mvd_from_ref_mv(mbmi->mv[1].as_mv, ref_mv.as_mv, is_adaptive_mvd,
                            pb_mv_precision, &mv_diff[1]);
        av2_encode_mv(cpi, mbmi->mv[1].as_mv, w, nmvc, mv_diff[1],
                      pb_mv_precision, is_adaptive_mvd);

      } else if (mode == NEW_NEARMV || mode == NEW_NEARMV_OPTFLOW ||
                 ((syntax_mask & INTER_SYNTAX_JOINT_MVD) &&
                  jmvd_base_ref_list == 0)) {
        nmv_context *nmvc = &ec_ctx->nmvc;
        int_mv ref_mv = get_ref_mv(x, 0);
        num_signaled_mvd = 1;
        start_signaled_mvd_idx = 0;
        get_mvd_from_ref_mv(mbmi->mv[0].as_mv, ref_mv.as_mv, is_adaptive_mvd,
                            pb_mv_precision, &mv_diff[0]);
        av2_encode_mv(cpi, mbmi->mv[0].as_mv, w, nmvc, mv_diff[0],
                      pb_mv_precision, is_adaptive_mvd);
      }
    }

    // Code sign in the second pass
    if (num_signaled_mvd > 0) {
      int last_ref = -1;
      int last_comp = -1;
      uint16_t sum_mvd = 0;
      int precision_shift = MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision;
      int th_for_num_nonzero = get_derive_sign_nzero_th(mbmi);
      uint8_t num_nonzero_mvd_comp = 0;
      uint8_t enable_sign_derive = 0;
      if (is_mvd_sign_derive_allowed(cm, xd, mbmi)) {
        for (ref = start_signaled_mvd_idx;
             ref < start_signaled_mvd_idx + num_signaled_mvd; ++ref) {
          assert(ref == 0 || ref == 1);
          for (int comp = 0; comp < 2; comp++) {
            int this_mvd_comp = comp == 0 ? mv_diff[ref].row : mv_diff[ref].col;
            if (this_mvd_comp) {
              last_ref = ref;
              last_comp = comp;
              sum_mvd = sum_mvd + (abs(this_mvd_comp) >> precision_shift);
              num_nonzero_mvd_comp++;
            }
          }
        }
        if (num_nonzero_mvd_comp >= th_for_num_nonzero) enable_sign_derive = 1;
      }

      for (ref = start_signaled_mvd_idx;
           ref < start_signaled_mvd_idx + num_signaled_mvd; ++ref) {
        assert(ref == 0 || ref == 1);
        for (int comp = 0; comp < 2; comp++) {
          int this_mvd_comp = comp == 0 ? mv_diff[ref].row : mv_diff[ref].col;
          if (enable_sign_derive && (ref == last_ref && comp == last_comp)) {
            assert((this_mvd_comp < 0) == (sum_mvd & 0x1));
            continue;
          }
          if (this_mvd_comp) {
            const int sign = this_mvd_comp < 0;
            avm_write_literal(w, sign, 1);
          }
        }
      }
    }

    if (mbmi->motion_mode == WARP_DELTA) {
      write_warp_delta(cm, xd, mbmi, mbmi_ext_frame, w);
    }

    if (syntax_mask & INTER_SYNTAX_WARP_INTER_INTRA) {
      const int bsize_group = size_group_lookup[bsize];
      avm_write_symbol(w, mbmi->warp_inter_intra,
                       xd->tile_ctx->warp_interintra_cdf[bsize_group], 2);

      if (mbmi->warp_inter_intra) {
        avm_write_symbol(w, mbmi->interintra_mode,
                         xd->tile_ctx->interintra_mode_cdf[bsize_group],
                         INTERINTRA_MODES);
        if (av2_is_wedge_used(bsize)) {
          avm_write_symbol(w, mbmi->use_wedge_interintra,
                           xd->tile_ctx->wedge_interintra_cdf, 2);
          if (mbmi->use_wedge_interintra) {
            write_wedge_mode(w, xd->tile_ctx, bsize,
                             mbmi->interintra_wedge_index);
          }
        }
      }
    }

    if (!mbmi->skip_mode) {
      write_refinemv_flag(cm, xd, w, bsize);
    }

    // First write idx to indicate current compound inter prediction mode
    // group Group A (0): compound_average Group B (1): interintra,
    // compound_diffwtd, wedge.
    if ((syntax_mask & INTER_SYNTAX_COMPOUND) &&
        mbmi->mode < NEAR_NEARMV_OPTFLOW &&
        (!mbmi->refinemv_flag || !switchable_refinemv_flag(cm, mbmi)) &&
        !is_joint_amvd_coding_mode(mbmi->mode, mbmi->use_amvd)) {
      const int masked_compound_used = is_any_masked_compound_used(bsize) &&
                                       cm->seq_params.enable_masked_compound;

      if (masked_compound_used) {
        const int ctx_comp_group_idx = get_comp_group_idx_context(cm, xd);
        avm_write_symbol(w, mbmi->comp_group_idx,
                         ec_ctx->comp_group_idx_cdf[ctx_comp_group_idx], 2);
      } else {
        assert(mbmi->comp_group_idx == 0);
      }

      if (mbmi->comp_group_idx == 0) {
        assert(mbmi->interinter_comp.type == COMPOUND_AVERAGE);
      } else {
        assert(cpi->common.current_frame.reference_mode != SINGLE_REFERENCE &&
               is_inter_compound_mode(mbmi->mode) &&
               (mbmi->motion_mode == SIMPLE_TRANSLATION ||
                is_compound_warp_causal_allowed(cm, xd, mbmi)));
        assert(masked_compound_used);
        // compound_diffwtd, wedge
        assert(mbmi->interinter_comp.type == COMPOUND_WEDGE ||
               mbmi->interinter_comp.type == COMPOUND_DIFFWTD);

        if (is_interinter_compound_used(COMPOUND_WEDGE, bsize)) {
          avm_write_symbol(w, mbmi->interinter_comp.type - COMPOUND_WEDGE,
                           ec_ctx->compound_type_cdf, MASKED_COMPOUND_TYPES);
        }

        if (mbmi->interinter_comp.type == COMPOUND_WEDGE) {
          assert(is_interinter_compound_used(COMPOUND_WEDGE, bsize));
          write_wedge_mode(w, ec_ctx, bsize, mbmi->interinter_comp.wedge_index);
          avm_write_bit(w, mbmi->interinter_comp.wedge_sign);
        } else {
          assert(mbmi->interinter_comp.type == COMPOUND_DIFFWTD);
          avm_write_literal(w, mbmi->interinter_comp.mask_type,
                            MAX_DIFFWTD_MASK_BITS);
        }
      }
    }
    if (cm->features.enable_cwp && is_cwp_allowed(mbmi) && !mbmi->skip_mode)
      write_cwp_idx(xd, w, cm, mbmi);
    write_mb_interp_filter(cm, xd, w);
  }
}

static void write_intrabc_drl_idx(int max_ref_bv_num, const MB_MODE_INFO *mbmi,
                                  const MB_MODE_INFO_EXT_FRAME *mbmi_ext_frame,
                                  avm_writer *w) {
  assert(!mbmi->skip_mode);
  assert(mbmi->intrabc_drl_idx < mbmi_ext_frame->ref_mv_count[0]);
  assert(mbmi->intrabc_drl_idx < max_ref_bv_num);
  (void)mbmi_ext_frame;
  for (int idx = 0; idx < max_ref_bv_num - 1; ++idx) {
    avm_write_bit(w, mbmi->intrabc_drl_idx != idx);

    if (mbmi->intrabc_drl_idx == idx) break;
  }
}

static AVM_INLINE void write_intrabc_info(
    int max_bvp_drl_bits, const AV2_COMMON *const cm, MACROBLOCKD *xd,
    const MB_MODE_INFO_EXT_FRAME *mbmi_ext_frame, avm_writer *w) {
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  int use_intrabc = is_intrabc_block(mbmi, xd->tree_type);
  if (xd->tree_type == CHROMA_PART) assert(use_intrabc == 0);
  FRAME_CONTEXT *ec_ctx = xd->tile_ctx;

  if (use_intrabc) {
    assert(mbmi->mode == DC_PRED);
    assert(mbmi->motion_mode == SIMPLE_TRANSLATION);

    int_mv dv_ref = mbmi_ext_frame->ref_mv_stack[0][0].this_mv;

    avm_write_symbol(w, mbmi->intrabc_mode, ec_ctx->intrabc_mode_cdf, 2);
    write_intrabc_drl_idx(max_bvp_drl_bits + 1, mbmi, mbmi_ext_frame, w);

    if (is_intraBC_bv_precision_active(cm, mbmi->intrabc_mode)) {
      int index = av2_intraBc_precision_to_index[mbmi->pb_mv_precision];
      assert(index < av2_intraBc_precision_sets.num_precisions);
      assert(index < NUM_ALLOWED_BV_PRECISIONS);
      avm_write_symbol(w, index, ec_ctx->intrabc_bv_precision_cdf[0],
                       av2_intraBc_precision_sets.num_precisions);
    }

    if (!mbmi->intrabc_mode)
      av2_encode_dv(w, &mbmi->mv[0].as_mv, &dv_ref.as_mv, &ec_ctx->ndvc,
                    mbmi->pb_mv_precision);
    if (!mbmi->intrabc_mode) {
      MV low_prec_ref_mv = dv_ref.as_mv;
      if (mbmi->pb_mv_precision < MV_PRECISION_HALF_PEL)
        lower_mv_precision(&low_prec_ref_mv, mbmi->pb_mv_precision);
      const MV diff = { mbmi->mv[0].as_mv.row - low_prec_ref_mv.row,
                        mbmi->mv[0].as_mv.col - low_prec_ref_mv.col };

      assert(is_this_mv_precision_compliant(mbmi->mv[0].as_mv,
                                            mbmi->pb_mv_precision));
      assert(is_this_mv_precision_compliant(diff, mbmi->pb_mv_precision));
      if (diff.row) {
        avm_write_literal(w, diff.row < 0, 1);
      }
      if (diff.col) {
        avm_write_literal(w, diff.col < 0, 1);
      }
    }

    if (av2_allow_intrabc_morph_pred(cm)) {
      const int morph_pred_ctx = get_morph_pred_ctx(xd);
      avm_write_symbol(w, mbmi->morph_pred,
                       ec_ctx->morph_pred_cdf[morph_pred_ctx], 2);
    } else {
      assert(mbmi->morph_pred == 0);
    }
  }
}

static AVM_INLINE void write_mb_modes_kf(
    AV2_COMP *cpi, MACROBLOCKD *xd,
    const MB_MODE_INFO_EXT_FRAME *mbmi_ext_frame, avm_writer *w) {
  AV2_COMMON *const cm = &cpi->common;
  FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
  const struct segmentation *const seg = &cm->seg;
  struct segmentation_probs *const segp = &ec_ctx->seg;
  const MB_MODE_INFO *const mbmi = xd->mi[0];

  if (seg->segid_preskip && xd->tree_type != CHROMA_PART)
    write_segment_id(cpi, mbmi, w, seg, segp, 0);

  if (av2_allow_intrabc(cm, xd, mbmi->sb_type[xd->tree_type == CHROMA_PART]) &&
      xd->tree_type != CHROMA_PART) {
    const int use_intrabc = is_intrabc_block(mbmi, xd->tree_type);
    if (xd->tree_type == CHROMA_PART) assert(use_intrabc == 0);
    const int intrabc_ctx = get_intrabc_ctx(xd);
    avm_write_symbol(w, use_intrabc, ec_ctx->intrabc_cdf[intrabc_ctx], 2);
  }

  int skip = 0;
  if (is_intrabc_block(mbmi, xd->tree_type)) {
    skip = write_skip(cm, xd, mbmi->segment_id, mbmi, w);
  }

  if (!seg->segid_preskip && seg->update_map && xd->tree_type != CHROMA_PART)
    write_segment_id(cpi, mbmi, w, seg, segp, skip);

  if (xd->tree_type != CHROMA_PART) write_gdf(cm, xd, w);

  if (xd->tree_type != CHROMA_PART) write_cdef(cm, xd, w, skip);

  if (cm->seq_params.enable_ccso && xd->tree_type != CHROMA_PART)
    write_ccso(cm, xd, w);

  if (xd->tree_type != CHROMA_PART) write_delta_q_params(cpi, skip, w);
  assert(IMPLIES(xd->lossless[mbmi->segment_id],
                 !cpi->common.delta_q_info.delta_q_present_flag));
  const int seg_qindex =
      av2_get_qindex(&cm->seg, mbmi->segment_id,
                     cpi->common.delta_q_info.delta_q_present_flag
                         ? xd->current_base_qindex
                         : cpi->common.quant_params.base_qindex,
                     cm->seq_params.bit_depth);
  get_qindex_with_offsets(cm, seg_qindex,
                          ((MB_MODE_INFO *)mbmi)->final_qindex_dc,
                          ((MB_MODE_INFO *)mbmi)->final_qindex_ac);
#ifndef NDEBUG
  const CommonQuantParams *const quant_params = &cm->quant_params;
  for (int k = 0; k < av2_num_planes(cm); k++) {
    assert(IMPLIES(
        xd->lossless[mbmi->segment_id],
        mbmi->final_qindex_dc[k] == 0 && mbmi->final_qindex_ac[k] == 0));
    assert(
        IMPLIES(!cpi->common.delta_q_info.delta_q_present_flag && !seg->enabled,
                mbmi->final_qindex_dc[k] == cm->quant_params.base_qindex &&
                    mbmi->final_qindex_ac[k] == cm->quant_params.base_qindex));

    if (cpi->common.delta_q_info.delta_q_present_flag) {
      const int dc_delta_q = k == 0 ? quant_params->y_dc_delta_q
                                    : (k == 1 ? quant_params->u_dc_delta_q
                                              : quant_params->v_dc_delta_q);
      const int ac_delta_q = k == 0 ? 0
                                    : (k == 1 ? quant_params->u_ac_delta_q
                                              : quant_params->v_ac_delta_q);
      assert(mbmi->final_qindex_dc[k] ==
             av2_q_clamped(seg_qindex, dc_delta_q,
                           k == 0 ? cm->seq_params.base_y_dc_delta_q
                                  : cm->seq_params.base_uv_dc_delta_q,
                           cm->seq_params.bit_depth));

      assert(mbmi->final_qindex_ac[k] ==
             av2_q_clamped(seg_qindex, ac_delta_q,
                           k == 0 ? 0 : cm->seq_params.base_uv_ac_delta_q,
                           cm->seq_params.bit_depth));
    }
  }
#endif  // NDEBUG

  if (av2_allow_intrabc(cm, xd, mbmi->sb_type[xd->tree_type == CHROMA_PART]) &&
      xd->tree_type != CHROMA_PART) {
    write_intrabc_info(cm->features.max_bvp_drl_bits, cm, xd, mbmi_ext_frame,
                       w);
    if (is_intrabc_block(mbmi, xd->tree_type)) return;
  }

  write_intra_prediction_modes(cpi, 1, w);
}

#if CONFIG_RD_DEBUG
static AVM_INLINE void dump_mode_info(MB_MODE_INFO *mi) {
  printf("\nmi->mi_row == %d\n", mi->mi_row);
  printf("&& mi->mi_col == %d\n", mi->mi_col);
  printf("&& mi->sb_type[0] == %d\n", mi->sb_type[0]);
  printf("&& mi->sb_type[1] == %d\n", mi->sb_type[1]);
  printf("&& mi->tx_size == %d\n", mi->tx_size);
  printf("&& mi->mode == %d\n", mi->mode);
}

static int rd_token_stats_mismatch(RD_STATS *rd_stats, TOKEN_STATS *token_stats,
                                   int plane) {
  if (rd_stats->txb_coeff_cost[plane] != token_stats->cost) {
    int r, c;
    printf("\nplane %d rd_stats->txb_coeff_cost %d token_stats->cost %d\n",
           plane, rd_stats->txb_coeff_cost[plane], token_stats->cost);
    printf("rd txb_coeff_cost_map\n");
    for (r = 0; r < TXB_COEFF_COST_MAP_SIZE; ++r) {
      for (c = 0; c < TXB_COEFF_COST_MAP_SIZE; ++c) {
        printf("%d ", rd_stats->txb_coeff_cost_map[plane][r][c]);
      }
      printf("\n");
    }

    printf("pack txb_coeff_cost_map\n");
    for (r = 0; r < TXB_COEFF_COST_MAP_SIZE; ++r) {
      for (c = 0; c < TXB_COEFF_COST_MAP_SIZE; ++c) {
        printf("%d ", token_stats->txb_coeff_cost_map[r][c]);
      }
      printf("\n");
    }
    return 1;
  }
  return 0;
}
#endif

#if ENC_MISMATCH_DEBUG
static AVM_INLINE void enc_dump_logs(
    const AV2_COMMON *const cm,
    const MBMIExtFrameBufferInfo *const mbmi_ext_info, int mi_row, int mi_col) {
  const MB_MODE_INFO *const mbmi = *(
      cm->mi_params.mi_grid_base + (mi_row * cm->mi_params.mi_stride + mi_col));
  const MB_MODE_INFO_EXT_FRAME *const mbmi_ext_frame =
      mbmi_ext_info->frame_base + get_mi_ext_idx(mi_row, mi_col,
                                                 cm->mi_params.mi_alloc_bsize,
                                                 mbmi_ext_info->stride);
  if (is_inter_block(mbmi, SHARED_PART)) {
#define FRAME_TO_CHECK 11
    if (cm->current_frame.frame_number == FRAME_TO_CHECK &&
        cm->immediate_output_picture == 1) {
      const BLOCK_SIZE bsize = mbmi->sb_type;

      int_mv mv[2] = { 0 };
      const int is_comp_ref = has_second_ref(mbmi);

      for (int ref = 0; ref < 1 + is_comp_ref; ++ref)
        mv[ref].as_mv = mbmi->mv[ref].as_mv;

      if (!is_comp_ref) {
        mv[1].as_int = 0;
      }

      const int16_t mode_ctx =
          is_comp_ref ? 0
                      : mode_context_analyzer(mbmi_ext_frame->mode_context,
                                              mbmi->ref_frame);

      const int16_t newmv_ctx = mode_ctx & NEWMV_CTX_MASK;
      int16_t zeromv_ctx = -1;
      int16_t refmv_ctx = -1;

      if (mbmi->mode != NEWMV) {
        zeromv_ctx = (mode_ctx >> GLOBALMV_OFFSET) & GLOBALMV_CTX_MASK;
        if (mbmi->mode != GLOBALMV)
          refmv_ctx = (mode_ctx >> REFMV_OFFSET) & REFMV_CTX_MASK;
      }

      printf(
          "=== ENCODER ===: "
          "Frame=%d, (mi_row,mi_col)=(%d,%d), skip_mode=%d, mode=%d, bsize=%d, "
          "immediate_output_picture=%d, mv[0]=(%d,%d), mv[1]=(%d,%d), "
          "ref[0]=%d, "
          "ref[1]=%d, motion_mode=%d, mode_ctx=%d, "
          "newmv_ctx=%d, zeromv_ctx=%d, refmv_ctx=%d, tx_size=%d\n",
          cm->current_frame.frame_number, mi_row, mi_col, mbmi->skip_mode,
          mbmi->mode, bsize, cm->immediate_output_picture, mv[0].as_mv.row,
          mv[0].as_mv.col, mv[1].as_mv.row, mv[1].as_mv.col, mbmi->ref_frame[0],
          mbmi->ref_frame[1], mbmi->motion_mode, mode_ctx, newmv_ctx,
          zeromv_ctx, refmv_ctx, mbmi->tx_size);
    }
  }
}
#endif  // ENC_MISMATCH_DEBUG

static AVM_INLINE void write_mbmi_b(AV2_COMP *cpi, avm_writer *w) {
  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCKD *const xd = &cpi->td.mb.e_mbd;
  MB_MODE_INFO *m = xd->mi[0];

  if (frame_is_intra_only(cm)) {
    write_mb_modes_kf(cpi, xd, cpi->td.mb.mbmi_ext_frame, w);
  } else {
    // has_subpel_mv_component needs the ref frame buffers set up to look
    // up if they are scaled. has_subpel_mv_component is in turn needed by
    // write_switchable_interp_filter, which is called by pack_inter_mode_mvs.
    set_ref_ptrs(cm, xd, m->ref_frame[0], m->ref_frame[1]);

#if ENC_MISMATCH_DEBUG
    enc_dump_logs(cm, &cpi->mbmi_ext_info, xd->mi_row, xd->mi_col);
#endif  // ENC_MISMATCH_DEBUG

    pack_inter_mode_mvs(cpi, w);
  }
}

static AVM_INLINE void prefetch_txb_coeffs(const MACROBLOCK *const x,
                                           int plane, int block) {
  const CB_COEFF_BUFFER *const cb = x->cb_coef_buff;
  const int cb_offset = x->mbmi_ext_frame->cb_offset[plane];
  const int txb_offset = cb_offset / (TX_SIZE_W_MIN * TX_SIZE_H_MIN);
  __builtin_prefetch(cb->eobs[plane] + txb_offset + block, 0, 1);
  __builtin_prefetch(cb->bobs[plane] + txb_offset + block, 0, 1);
  __builtin_prefetch(cb->entropy_ctx[plane] + txb_offset + block, 0, 1);
  __builtin_prefetch(cb->tcoeff[plane] + cb_offset + BLOCK_OFFSET(block), 0, 1);
}

static AVM_INLINE void write_inter_txb_coeff(
    const AV2_COMMON *const cm, MACROBLOCK *const x, MB_MODE_INFO *const mbmi,
    avm_writer *w, const TokenExtra **tok, const TokenExtra *const tok_end,
    TOKEN_STATS *token_stats, const int row, const int col, int *block,
    const int plane) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblockd_plane *const pd = &xd->plane[plane];
  const int ss_x = pd->subsampling_x;
  const int ss_y = pd->subsampling_y;
  const BLOCK_SIZE plane_bsize =
      get_mb_plane_block_size(xd, mbmi, plane, ss_x, ss_y);
  assert(plane_bsize < BLOCK_SIZES_ALL);
  const TX_SIZE max_tx_size = get_vartx_max_txsize(xd, plane_bsize, plane);
  const int bkw = tx_size_wide_unit[max_tx_size];
  const int bkh = tx_size_high_unit[max_tx_size];
  const int step = bkw * bkh;
  const int lossless = xd->lossless[mbmi->segment_id];
  const BLOCK_SIZE max_unit_bsize = get_plane_block_size(
      BLOCK_64X64, lossless ? ss_x : 0, lossless ? ss_y : 0);
  const int num_4x4_w = mi_size_wide[plane_bsize];
  const int num_4x4_h = mi_size_high[plane_bsize];
  const int mu_blocks_wide = mi_size_wide[max_unit_bsize];
  const int mu_blocks_high = mi_size_high[max_unit_bsize];
  const int unit_height = AVMMIN(mu_blocks_high + (row >> ss_y), num_4x4_h);
  const int unit_width = AVMMIN(mu_blocks_wide + (col >> ss_x), num_4x4_w);

  for (int blk_row = row >> ss_y; blk_row < unit_height; blk_row += bkh) {
    for (int blk_col = col >> ss_x; blk_col < unit_width; blk_col += bkw) {
      const int next_col = blk_col + bkw;
      if (next_col < unit_width || blk_row + bkh < unit_height) {
        const int next_row = next_col < unit_width ? blk_row : blk_row + bkh;
        const int next_col_in_plane =
            next_col < unit_width ? next_col : (col >> ss_x);
        prefetch_txb_coeffs(x, plane, block[plane] + step);
        if (plane == AVM_PLANE_V && is_cctx_allowed(cm, xd)) {
          prefetch_txb_coeffs(x, AVM_PLANE_U, block[AVM_PLANE_U] + step);
        }
        const int next_index = av2_get_txb_size_index(
            plane_bsize, next_row, next_col_in_plane);
        __builtin_prefetch(&mbmi->tx_partition_type[next_index], 0, 1);
      }
      if (plane == AVM_PLANE_V && is_cctx_allowed(cm, xd)) {
        pack_txb_tokens(w, cm, x, tok, tok_end, xd, mbmi, AVM_PLANE_U,
                        plane_bsize, cm->seq_params.bit_depth,
                        block[AVM_PLANE_U], blk_row, blk_col, max_tx_size,
                        token_stats);
        block[AVM_PLANE_U] += step;
      }
      pack_txb_tokens(w, cm, x, tok, tok_end, xd, mbmi, plane, plane_bsize,
                      cm->seq_params.bit_depth, block[plane], blk_row, blk_col,
                      max_tx_size, token_stats);
      block[plane] += step;
    }
  }
}

static void write_tokens_b_impl(const AV2_COMMON *cm, MACROBLOCK *x,
                                avm_writer *w, const TokenExtra **tok,
                                const TokenExtra *const tok_end) {
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  const BLOCK_SIZE bsize = get_bsize_base(xd, mbmi, AVM_PLANE_Y);
  assert(!mbmi->skip_txfm[xd->tree_type == CHROMA_PART]);
  const int is_inter = is_inter_block(mbmi, xd->tree_type);

  if (!is_inter) {
    av2_write_intra_coeffs_mb(cm, x, w, bsize);
  } else {
    int block[MAX_MB_PLANE] = { 0 };
    assert(bsize == get_plane_block_size(bsize, xd->plane[0].subsampling_x,
                                         xd->plane[0].subsampling_y));
    const int num_4x4_w = mi_size_wide[bsize];
    const int num_4x4_h = mi_size_high[bsize];
    TOKEN_STATS token_stats;
    init_token_stats(&token_stats);

    const BLOCK_SIZE max_unit_bsize = BLOCK_64X64;
    assert(max_unit_bsize == get_plane_block_size(BLOCK_64X64,
                                                  xd->plane[0].subsampling_x,
                                                  xd->plane[0].subsampling_y));
    int mu_blocks_wide = mi_size_wide[max_unit_bsize];
    int mu_blocks_high = mi_size_high[max_unit_bsize];
    mu_blocks_wide = AVMMIN(num_4x4_w, mu_blocks_wide);
    mu_blocks_high = AVMMIN(num_4x4_h, mu_blocks_high);

    const int mu128_wide = mi_size_wide[BLOCK_128X128];
    const int mu128_high = mi_size_high[BLOCK_128X128];
    // Loop through each 128x128 block within the current coding block
    for (int row128 = 0; row128 < num_4x4_h; row128 += mu128_high) {
      for (int col128 = 0; col128 < num_4x4_w; col128 += mu128_wide) {
        // Loop through each 64x64 block within the current 128x128 block
        for (int row = row128; row < AVMMIN(row128 + mu128_high, num_4x4_h);
             row += mu_blocks_high) {
          for (int col = col128; col < AVMMIN(col128 + mu128_wide, num_4x4_w);
               col += mu_blocks_wide) {
            const int plane_start = get_partition_plane_start(xd->tree_type);
            const int plane_end =
                get_partition_plane_end(xd->tree_type, av2_num_planes(cm));
            for (int plane = plane_start; plane < plane_end; ++plane) {
              if (plane && !xd->is_chroma_ref) break;
              if (plane == AVM_PLANE_U && is_cctx_allowed(cm, xd)) continue;
              const int ss_x = xd->plane[plane].subsampling_x;
              const int ss_y = xd->plane[plane].subsampling_y;
              const bool lossless = xd->lossless[mbmi->segment_id];
              if (skip_parsing_recon(row, col, ss_x, ss_y, lossless)) {
                continue;
              }
              write_inter_txb_coeff(cm, x, mbmi, w, tok, tok_end, &token_stats,
                                    row, col, block, plane);
            }
          }
        }
      }
    }
#if CONFIG_RD_DEBUG
    for (int plane = 0; plane < av2_num_planes(cm); ++plane) {
      if (mbmi->sb_type[xd->tree_type == CHROMA_PART] >= BLOCK_8X8 &&
          rd_token_stats_mismatch(&mbmi->rd_stats, &token_stats, plane)) {
        dump_mode_info(mbmi);
        assert(0);
      }
    }
#endif  // CONFIG_RD_DEBUG
  }
}

static AVM_INLINE void write_tokens_b(AV2_COMP *cpi, avm_writer *w,
                                      const TokenExtra **tok,
                                      const TokenExtra *const tok_end) {
  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCK *const x = &cpi->td.mb;
  if (tl_tile_coeff_prep != NULL &&
      tile_coeff_prep_replay(tl_tile_coeff_prep, cm, x, w)) {
    return;
  }
  write_tokens_b_impl(cm, x, w, tok, tok_end);
}

static AVM_INLINE void write_modes_b(AV2_COMP *cpi, const TileInfo *const tile,
                                     avm_writer *w, const TokenExtra **tok,
                                     const TokenExtra *const tok_end,
                                     int mi_row, int mi_col) {
  const AV2_COMMON *cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  MACROBLOCKD *xd = &cpi->td.mb.e_mbd;
  const int grid_idx = mi_row * mi_params->mi_stride + mi_col;
  xd->mi = mi_params->mi_grid_base + grid_idx;
  cpi->td.mb.mbmi_ext_frame =
      cpi->mbmi_ext_info.frame_base +
      get_mi_ext_idx(mi_row, mi_col, cm->mi_params.mi_alloc_bsize,
                     cpi->mbmi_ext_info.stride);
  xd->tx_type_map = mi_params->tx_type_map + grid_idx;
  xd->tx_type_map_stride = mi_params->mi_stride;
  xd->cctx_type_map = mi_params->cctx_type_map + grid_idx;
  xd->cctx_type_map_stride = mi_params->mi_stride;

  MB_MODE_INFO *mbmi = xd->mi[0];
  const BLOCK_SIZE bsize = mbmi->sb_type[xd->tree_type == CHROMA_PART];
  assert(IMPLIES(xd->tree_type == SHARED_PART && av2_num_planes(cm) > 1,
                 mbmi->sb_type[PLANE_TYPE_Y] == mbmi->sb_type[PLANE_TYPE_UV]));
  assert(bsize <= cm->sb_size ||
         (bsize > BLOCK_LARGEST && bsize < BLOCK_SIZES_ALL));

  const int bh = mi_size_high[bsize];
  const int bw = mi_size_wide[bsize];
  set_mi_row_col(cm, xd, tile, mi_row, bh, mi_col, bw, mi_params->mi_rows,
                 mi_params->mi_cols, &mbmi->chroma_ref_info);
  xd->live_entropy_ctx_active =
      xd->use_live_entropy_ctx &&
      (mi_row - tile->mi_row_start) < cm->mib_size;
  if (xd->live_entropy_ctx_active) {
    set_entropy_context(xd, mi_row, mi_col, av2_num_planes(cm),
                        &mbmi->chroma_ref_info);
  }

  // For skip blocks, reset the corresponding area in cctx_type_map to
  // CCTX_NONE, which will be used as contexts for later blocks. No need to use
  // av2_get_adjusted_tx_size because uv_txsize is intended to cover the entire
  // prediction block area
  if (is_cctx_enabled(cm, xd) &&
      mbmi->skip_txfm[xd->tree_type == CHROMA_PART] &&
      xd->tree_type != LUMA_PART && xd->is_chroma_ref) {
    struct macroblockd_plane *const pd = &xd->plane[AVM_PLANE_U];
    const BLOCK_SIZE uv_bsize = get_mb_plane_block_size(
        xd, mbmi, AVM_PLANE_U, pd->subsampling_x, pd->subsampling_y);
    const TX_SIZE uv_txsize = max_txsize_rect_lookup[uv_bsize];
    int row_offset, col_offset;
    get_chroma_mi_offsets(xd, &row_offset, &col_offset);
    update_cctx_array(xd, 0, 0, row_offset, col_offset, uv_txsize, CCTX_NONE);
  }

  // move write ccso to here in order to make get_ccso_context match
  // enc need to update part ctx on inactive and ext
  // but only inactive need to return.
  if (!bru_is_sb_active(cm, mi_col, mi_row) ||
      cm->bridge_frame_info.is_bridge_frame) {
    if (!is_inter_block(mbmi, xd->tree_type)) {
      avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                         "BRU: intra prediction on inactive/support SB");
    }
    if (!cm->bru.frame_inactive_flag &&
        !cm->bridge_frame_info.is_bridge_frame) {
      if (xd->tree_type != CHROMA_PART) write_gdf(cm, xd, w);
      if (cm->seq_params.enable_ccso && xd->tree_type != CHROMA_PART) {
        write_ccso(cm, xd, w);
      }
    }
    return;
  } else
    write_mbmi_b(cpi, w);

  const int plane_start = get_partition_plane_start(xd->tree_type);
  const int plane_end =
      get_partition_plane_end(xd->tree_type, AVMMIN(2, av2_num_planes(cm)));
  for (int plane = plane_start; plane < plane_end; ++plane) {
    const uint8_t palette_size_plane =
        mbmi->palette_mode_info.palette_size[plane];
    assert(!mbmi->skip_mode || !palette_size_plane);
    if (palette_size_plane > 0) {
      assert(mbmi->use_intrabc[plane] == 0);
      assert(av2_allow_palette(plane, cm->features.allow_screen_content_tools,
                               mbmi->sb_type[plane]));
      assert(!plane || xd->is_chroma_ref);
      int rows, cols;
      av2_get_block_dimensions(mbmi->sb_type[plane], plane, xd, NULL, NULL,
                               &rows, &cols);
      assert(*tok < tok_end);

      const struct macroblockd_plane *const pd = &xd->plane[plane];
      assert(IMPLIES(plane == PLANE_TYPE_Y, pd->subsampling_x == 0));
      assert(IMPLIES(plane == PLANE_TYPE_Y, pd->subsampling_y == 0));
      const int block_height = block_size_high[bsize];
      const int block_width = block_size_wide[bsize];
      const int plane_block_width = block_width >> pd->subsampling_x;
      const int plane_block_height = block_height >> pd->subsampling_y;
      const bool direction_allowed =
          plane_block_width < 64 && plane_block_height < 64;
      pack_map_tokens(xd, w, tok, palette_size_plane, cols, rows, plane,
                      direction_allowed);
    }
  }

  xd->reduced_tx_part_set = cm->seq_params.reduced_tx_part_set;
  const int is_inter_tx = is_inter_block(mbmi, xd->tree_type);
  const int skip_txfm = mbmi->skip_txfm[xd->tree_type == CHROMA_PART];
  const int segment_id = mbmi->segment_id;
  if (xd->tree_type != CHROMA_PART) {
    if (cm->features.tx_mode == TX_MODE_SELECT && block_signals_txsize(bsize) &&
        !(is_inter_tx && skip_txfm) && !xd->lossless[segment_id]) {
      const TX_SIZE max_tx_size = get_vartx_max_txsize(xd, bsize, 0);
      if (is_inter_tx) {  // This implies skip flag is 0.
        const int txbh = tx_size_high_unit[max_tx_size];
        const int txbw = tx_size_wide_unit[max_tx_size];
        const int width = mi_size_wide[bsize];
        const int height = mi_size_high[bsize];
        for (int idy = 0; idy < height; idy += txbh) {
          for (int idx = 0; idx < width; idx += txbw) {
            write_tx_partition(xd, mbmi, max_tx_size, idy, idx, w);
          }
        }
      } else {
        write_tx_partition(xd, mbmi, max_tx_size, 0, 0, w);
      }
    }
    if (xd->lossless[segment_id]) {
      const int is_fsc = xd->mi[0]->fsc_mode[xd->tree_type == CHROMA_PART];
      if (bsize > BLOCK_4X4 && (is_inter_tx || (!is_inter_tx && is_fsc)) &&
          !skip_txfm) {
        const int bsize_group = size_group_lookup[bsize];
        avm_write_symbol(
            w, mbmi->tx_size != TX_4X4,
            xd->tile_ctx->lossless_tx_size_cdf[bsize_group][is_inter_tx], 2);
      }
    }
  }

  if (!mbmi->skip_txfm[xd->tree_type == CHROMA_PART]) {
    write_tokens_b(cpi, w, tok, tok_end);
  } else {
    if (xd->live_entropy_ctx_active) {
      av2_reset_entropy_context(xd, bsize, av2_num_planes(cm));
    }
    if (!cm->features.coded_lossless) {
      // Assert only when LR is enabled.
      assert(1 == av2_get_txk_skip(cm, xd->mi_row, xd->mi_col, xd->tree_type,
                                   &xd->mi[0]->chroma_ref_info, 0, 0, 0));
    }
  }

  av2_mark_block_as_coded(xd, bsize, cm->sb_size);
}
static AVM_INLINE PARTITION_TYPE write_partition(
    const AV2_COMMON *const cm, const MACROBLOCKD *const xd, int mi_row,
    int mi_col, PARTITION_TYPE p, BLOCK_SIZE bsize, const PARTITION_TREE *ptree,
    const PARTITION_TREE *ptree_luma, avm_writer *w) {
  const int plane = xd->tree_type == CHROMA_PART;

  const int ssx = cm->seq_params.subsampling_x;
  const int ssy = cm->seq_params.subsampling_y;
  PARTITION_TYPE derived_partition = av2_get_normative_forced_partition_type(
      &cm->mi_params, xd->tree_type, ssx, ssy, mi_row, mi_col, bsize,
      ptree_luma);

  bool partition_allowed[ALL_PARTITION_TYPES];
  init_allowed_partitions_for_signaling(
      partition_allowed, cm, xd->tree_type,
      (ptree->parent ? ptree->parent->region_type : INTRA_REGION), mi_row,
      mi_col, ssx, ssy, bsize, &ptree->chroma_ref_info);
  if (derived_partition != PARTITION_INVALID &&
      partition_allowed[derived_partition]) {
    assert(IMPLIES(bru_is_sb_active(cm, mi_col, mi_row) &&
                       !cm->bridge_frame_info.is_bridge_frame,
                   p == derived_partition));
    return derived_partition;
  }

  uint32_t allowed_mask = 0;
  for (int i = PARTITION_NONE; i < ALL_PARTITION_TYPES; ++i)
    allowed_mask |= (uint32_t)partition_allowed[i] << i;
  if (__builtin_popcount(allowed_mask) == 1) {
    derived_partition = (PARTITION_TYPE)__builtin_ctz(allowed_mask);
    assert(IMPLIES(bru_is_sb_active(cm, mi_col, mi_row) &&
                       !cm->bridge_frame_info.is_bridge_frame,
                   p == derived_partition));
    return derived_partition;
  }
  FRAME_CONTEXT *ec_ctx = xd->tile_ctx;

  bool do_split = p != PARTITION_NONE;
  if (!(allowed_mask & (1u << PARTITION_NONE))) {
    // BRU inactive won't go futher implied partition
    if (!bru_is_sb_active(cm, mi_col, mi_row)) {
      do_split = false;
    } else
      assert(do_split);
  } else {
    // if not derived partition, based on inactive/support set do_split to false
    assert(__builtin_popcount(allowed_mask) > 1);
    assert(allowed_mask & ~1u);
    if (!bru_is_sb_active(cm, mi_col, mi_row)) {
      do_split = false;
    } else {
      const int ctx =
          partition_plane_context(xd, mi_row, mi_col, bsize, 0, SPLIT_CTX_MODE);
      avm_write_symbol(w, do_split, ec_ctx->do_split_cdf[plane][ctx], 2);
    }
  }
  if (!do_split) {
    return PARTITION_NONE;
  }

  const bool do_square_split = p == PARTITION_SPLIT;
  if (partition_allowed[PARTITION_SPLIT]) {
    const int square_split_ctx = partition_plane_context(
        xd, mi_row, mi_col, bsize, 0, SQUARE_SPLIT_CTX_MODE);
    avm_write_symbol(w, do_square_split,
                     ec_ctx->do_square_split_cdf[plane][square_split_ctx], 2);
  }
  if (do_square_split) {
    return PARTITION_SPLIT;
  }

  RECT_PART_TYPE rect_type = rect_type_implied_by_bsize(bsize, xd->tree_type);
  if (rect_type == RECT_INVALID) {
    const uint32_t horz_allowed =
        allowed_mask & ((1u << PARTITION_HORZ) | (1u << PARTITION_HORZ_3) |
                        (1u << PARTITION_HORZ_4A) |
                        (1u << PARTITION_HORZ_4B));
    const uint32_t vert_allowed =
        allowed_mask & ((1u << PARTITION_VERT) | (1u << PARTITION_VERT_3) |
                        (1u << PARTITION_VERT_4A) |
                        (1u << PARTITION_VERT_4B));
    assert(horz_allowed || vert_allowed);
    if (horz_allowed && vert_allowed) {
      rect_type = RECT_INVALID;
    } else if (horz_allowed) {
      assert(!vert_allowed);
      rect_type = HORZ;
    } else {
      assert(vert_allowed);
      assert(!horz_allowed);
      rect_type = VERT;
    }
  }
  if (rect_type == RECT_INVALID) {
    rect_type = get_rect_part_type(p);
    const int ctx = partition_plane_context(xd, mi_row, mi_col, bsize, 0,
                                            RECT_TYPE_CTX_MODE);
    avm_write_symbol(w, rect_type, ec_ctx->rect_type_cdf[plane][ctx],
                     NUM_RECT_PARTS);
  } else {
    assert(rect_type == get_rect_part_type(p));
  }

  bool do_ext_partition = (p >= PARTITION_HORZ_3);
  const bool non_ext_allowed =
      (allowed_mask &
       (1u << (rect_type == HORZ ? PARTITION_HORZ : PARTITION_VERT))) != 0;
  const bool ext_allowed =
      (allowed_mask &
       (rect_type == HORZ
            ? ((1u << PARTITION_HORZ_3) | (1u << PARTITION_HORZ_4A) |
               (1u << PARTITION_HORZ_4B))
            : ((1u << PARTITION_VERT_3) | (1u << PARTITION_VERT_4A) |
               (1u << PARTITION_VERT_4B)))) != 0;
  if (!(non_ext_allowed && ext_allowed)) {
    assert(non_ext_allowed || ext_allowed);
    assert(do_ext_partition == !non_ext_allowed);
  } else {
    const int ctx = partition_plane_context(xd, mi_row, mi_col, bsize,
                                            rect_type, EXT_PART_CTX_MODE);
    avm_write_symbol(w, do_ext_partition,
                     ec_ctx->do_ext_partition_cdf[plane][0][ctx], 2);
  }
  if (do_ext_partition) {
    const bool do_uneven_4way_partition = (p >= PARTITION_HORZ_4A);
    const bool part_3_allowed =
        (allowed_mask &
         (1u << (rect_type == HORZ ? PARTITION_HORZ_3 : PARTITION_VERT_3))) !=
        0;
    const bool uneven_allowed =
        (allowed_mask &
         (rect_type == HORZ
              ? ((1u << PARTITION_HORZ_4A) | (1u << PARTITION_HORZ_4B))
              : ((1u << PARTITION_VERT_4A) | (1u << PARTITION_VERT_4B)))) !=
        0;
    if (!(part_3_allowed && uneven_allowed)) {
      assert(part_3_allowed || uneven_allowed);
      assert(do_uneven_4way_partition == !part_3_allowed);
    } else {
      const int ctx = partition_plane_context(xd, mi_row, mi_col, bsize,
                                              rect_type, FOUR_WAY_CTX_MODE);
      avm_write_symbol(w, do_uneven_4way_partition,
                       ec_ctx->do_uneven_4way_partition_cdf[plane][0][ctx], 2);
    }
    if (do_uneven_4way_partition) {
      const UNEVEN_4WAY_PART_TYPE uneven_4way_type =
          (p == PARTITION_HORZ_4A || p == PARTITION_VERT_4A) ? UNEVEN_4A
                                                             : UNEVEN_4B;
      avm_write_bit(w, uneven_4way_type);
    }
  }
  return p;
}

static AVM_INLINE void write_modes_sb(
    AV2_COMP *const cpi, const TileInfo *const tile, avm_writer *const w,
    const TokenExtra **tok, const TokenExtra *const tok_end,
    const TokenExtra **tok_chroma, const TokenExtra *const tok_chroma_end,
    PARTITION_TREE *ptree, PARTITION_TREE *ptree_luma, int mi_row, int mi_col,
    BLOCK_SIZE bsize) {
  AV2_COMMON *cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  MACROBLOCKD *const xd = &cpi->td.mb.e_mbd;
  assert(bsize < BLOCK_SIZES_ALL);
  assert(ptree);

  if (mi_row >= mi_params->mi_rows || mi_col >= mi_params->mi_cols) {
    av2_mark_block_as_pseudo_coded(xd, mi_row, mi_col, bsize, cm->sb_size);
    return;
  }
  PARTITION_TYPE partition = ptree->partition;
  BLOCK_SIZE subsize = get_partition_subsize(bsize, partition);
  // special treatment for bru boundary inactive SBs
  //  there are possible that the bsize is chagned
  if (!bru_is_sb_active(cm, mi_col, mi_row)) {
    const int grid_idx = mi_row * mi_params->mi_stride + mi_col;
    xd->mi = mi_params->mi_grid_base + grid_idx;
    xd->mi[0]->sb_type[0] = bsize;
    xd->mi[0]->sb_type[1] = bsize;
  }
  if (subsize == BLOCK_INVALID) return;

  // only signal for the first PARTITION_NONE and not implied partition
  if (cm->bru.enabled) {
#ifndef NDEBUG
    BruActiveMode sb_active_mode = xd->sbi->sb_active_mode;
    assert(sb_active_mode == enc_get_cur_sb_active_mode(cm, mi_col, mi_row));
#endif
    if (bsize == cm->seq_params.sb_size) {
      write_bru_mode(cm, tile, mi_col, mi_row, xd->tile_ctx, w);
    }
  }

  const int intra_sdp_enabled = is_sdp_enabled_in_keyframe(cm);
  const int total_loop_num =
      (intra_sdp_enabled && bsize == BLOCK_64X64) ? 2 : 1;
  if (total_loop_num == 2 && xd->tree_type == SHARED_PART) {
    xd->tree_type = LUMA_PART;
    write_modes_sb(cpi, tile, w, tok, tok_end, tok_chroma, tok_chroma_end,
                   ptree, ptree_luma, mi_row, mi_col, bsize);
    xd->tree_type = CHROMA_PART;
    assert(ptree_luma);

    write_modes_sb(cpi, tile, w, tok, tok_end, tok_chroma, tok_chroma_end,
                   ptree_luma, ptree, mi_row, mi_col, bsize);
    xd->tree_type = SHARED_PART;
    return;
  }

  const int plane_start = get_partition_plane_start(xd->tree_type);
  const int plane_end =
      get_partition_plane_end(xd->tree_type, av2_num_planes(cm));
  for (int plane = plane_start; plane < plane_end; ++plane) {
    int rcol0, rcol1, rrow0, rrow1;
    if (cm->rst_info[plane].frame_restoration_type != RESTORE_NONE &&
        !cm->bru.frame_inactive_flag &&
        !cm->bridge_frame_info.is_bridge_frame &&
        av2_loop_restoration_corners_in_sb(cm, plane, mi_row, mi_col, bsize,
                                           &rcol0, &rcol1, &rrow0, &rrow1)) {
      const int rstride = cm->rst_info[plane].horz_units_per_frame;
      for (int rrow = rrow0; rrow < rrow1; ++rrow) {
        for (int rcol = rcol0; rcol < rcol1; ++rcol) {
          const int runit_idx = rcol + rrow * rstride;
          const RestorationUnitInfo *rui =
              &cm->rst_info[plane].unit_info[runit_idx];
          loop_restoration_write_sb_coeffs(cm, xd, rui, w, plane,
                                           cpi->td.counts);
        }
      }
    }
  }

  const PARTITION_TYPE p = write_partition(cm, xd, mi_row, mi_col, partition,
                                           bsize, ptree, ptree_luma, w);
  if (partition == PARTITION_NONE)
    xd->is_cfl_allowed_in_sdp =
        ptree->is_cfl_allowed_for_this_chroma_partition |
        is_cfl_allowed_for_sdp(cm, xd, ptree_luma, partition, bsize);
  const int is_sb_root = bsize == cm->sb_size;
  PARTITION_TREE *parent = ptree->parent;
  if (!is_sb_root && !frame_is_intra_only(cm) && parent && partition &&
      parent->region_type != INTRA_REGION && ptree->extended_sdp_allowed_flag &&
      is_extended_sdp_allowed(cm->seq_params.enable_extended_sdp, parent->bsize,
                              parent->partition) &&
      is_bsize_allowed_for_extended_sdp(bsize, ptree->partition)) {
    const int ctx = get_intra_region_context(bsize);
    assert(xd->tree_type != CHROMA_PART);
    avm_write_symbol(w, ptree->region_type, xd->tile_ctx->region_type_cdf[ctx],
                     REGION_TYPES);
    if (ptree->region_type == INTRA_REGION) {
      xd->tree_type = LUMA_PART;
    }
  }
  // on BRU, the border SB are set to paritition non
  // but for decoding correclly, use the implied logic
  // change the partition accordingly
  if (!bru_is_sb_active(cm, mi_col, mi_row)) {
    if (ptree->partition != p) {
      // if partition tree changes, rebuild recursive tree
      ptree->partition = p;
      partition = p;
      if (partition != PARTITION_NONE) {
        const int num_subblocks = get_subblock_count(partition);
        for (int sub_idx = 0; sub_idx < num_subblocks; ++sub_idx) {
          ptree->sub_tree[sub_idx] = av2_alloc_ptree_node(ptree, sub_idx);
          ptree->sub_tree[sub_idx]->partition = PARTITION_NONE;
        }
      }
    }
  }
  if (partition == PARTITION_NONE) {
    bool use_chroma_tok = intra_sdp_enabled && xd->tree_type == CHROMA_PART;
    write_modes_b(cpi, tile, w, use_chroma_tok ? tok_chroma : tok,
                  use_chroma_tok ? tok_chroma_end : tok_end, mi_row, mi_col);
  } else {
    BLOCK_SIZE sub_sizes[4];
    int mi_rows[4], mi_cols[4];
    get_partition_subblock_layout(partition, bsize, mi_row, mi_col, sub_sizes,
                                  mi_rows, mi_cols);
    const int num_subblocks = get_subblock_count(partition);
    for (int sub_idx = 0; sub_idx < num_subblocks; ++sub_idx) {
      write_modes_sb(cpi, tile, w, tok, tok_end, tok_chroma, tok_chroma_end,
                     ptree->sub_tree[sub_idx],
                     get_partition_subtree_const(ptree_luma, sub_idx),
                     mi_rows[sub_idx], mi_cols[sub_idx], sub_sizes[sub_idx]);
    }
  }
  if (!is_sb_root && !frame_is_intra_only(cm) && !cm->seq_params.monochrome &&
      parent && partition && parent->region_type != INTRA_REGION &&
      ptree->region_type == INTRA_REGION) {
    // run chroma part in luma region
    xd->tree_type = CHROMA_PART;
    write_modes_b(
        cpi, tile, w,
        (intra_sdp_enabled && xd->tree_type == CHROMA_PART) ? tok_chroma : tok,
        (intra_sdp_enabled && xd->tree_type == CHROMA_PART) ? tok_chroma_end
                                                            : tok_end,
        mi_row, mi_col);
    // reset back to shared part
    xd->tree_type = SHARED_PART;
  }

  // update partition context
  update_ext_partition_context(xd, mi_row, mi_col, subsize, bsize, partition);
  if (intra_sdp_enabled && xd->tree_type == SHARED_PART) {
    xd->tree_type = CHROMA_PART;
    update_ext_partition_context(xd, mi_row, mi_col, subsize, bsize, partition);
    xd->tree_type = SHARED_PART;
  }
}

static AVM_INLINE void write_modes_range(
    AV2_COMP *const cpi, const TileInfo *const tile, avm_writer *const w,
    int token_tile_row, int token_tile_col, int token_row_start,
    int mi_row_start, int mi_row_end, int above_slot) {
  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCKD *const xd = &cpi->td.mb.e_mbd;
  const int mi_col_start = tile->mi_col_start;
  const int mi_col_end = tile->mi_col_end;
  const int num_planes = av2_num_planes(cm);
  xd->tile = *tile;

  av2_zero_above_context(cm, xd, mi_col_start, mi_col_end, above_slot);
  av2_init_above_context(&cm->above_contexts, num_planes, above_slot, xd);

  if (cpi->common.delta_q_info.delta_q_present_flag) {
    xd->current_base_qindex = cpi->common.quant_params.base_qindex;
  }

  for (int mi_row = mi_row_start; mi_row < mi_row_end; mi_row += cm->mib_size) {
    const int sb_row_in_tile = (mi_row - token_row_start) >> cm->mib_size_log2;

    const TokenExtra *tok =
        cpi->token_info.tplist[token_tile_row][token_tile_col][sb_row_in_tile]
            .start;
    const TokenExtra *tok_end =
        tok +
        cpi->token_info.tplist[token_tile_row][token_tile_col][sb_row_in_tile]
            .count;

    const TokenExtra *tok_chroma =
        cpi->token_info.tplist[token_tile_row][token_tile_col][sb_row_in_tile]
            .start_chroma;
    const TokenExtra *tok_end_chroma =
        tok_chroma +
        cpi->token_info.tplist[token_tile_row][token_tile_col][sb_row_in_tile]
            .count_chroma;
    const int intra_sdp_enabled = is_sdp_enabled_in_keyframe(cm);
    if (intra_sdp_enabled) assert(tok_end <= tok_chroma);

    av2_zero_left_context(xd);

    for (int mi_col = mi_col_start; mi_col < mi_col_end;
         mi_col += cm->mib_size) {
      av2_reset_is_mi_coded_map(xd, cm->mib_size);
      xd->sbi = av2_get_sb_info(cm, mi_row, mi_col);
      cpi->td.mb.cb_coef_buff = av2_get_cb_coeff_buffer(cpi, mi_row, mi_col);

      xd->tree_type = SHARED_PART;
      if (!bru_is_sb_active(cm, mi_col, mi_row)) {
        av2_reset_ptree_in_sbi(xd->sbi, xd->tree_type);
        xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)]->partition =
            PARTITION_NONE;
      }
      write_modes_sb(cpi, tile, w, &tok, tok_end, &tok_chroma, tok_end_chroma,
                     xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)],
                     (intra_sdp_enabled ? xd->sbi->ptree_root[1] : NULL),
                     mi_row, mi_col, cm->sb_size);
    }
    assert(tok_chroma == tok_end_chroma);
    assert(tok == tok_end);
  }
}

static AVM_INLINE void write_modes(AV2_COMP *const cpi,
                                   const TileInfo *const tile,
                                   avm_writer *const w, int tile_row,
                                   int tile_col) {
  write_modes_range(cpi, tile, w, tile_row, tile_col, tile->mi_row_start,
                    tile->mi_row_start, tile->mi_row_end, tile->tile_row);
}

// ---------------------------------------------------------------------------
// R67: parallel coefficient symbol preparation for single-tile coding.
//
// The transform classification and symbol values inside av2_write_coeffs_txb
// depend only on immutable coefficient buffers and per-block syntax state, not
// on live CDF probabilities.  Producer lanes therefore traverse a superblock
// row with a recording writer and emit compact WriterEvent descriptors.  The
// ordered tile writer replays those descriptors through the live CDFs and range
// coder, keeping adaptation order identical to direct coding.

typedef struct CoeffPrepEntry {
  uint32_t event_offset;
  uint32_t event_count;
  int mi_row;
  int mi_col;
  int tree_type;
  BLOCK_SIZE bsize;
} CoeffPrepEntry;

typedef struct CoeffPrepRow {
  avm_writer_event_buffer events;
  CoeffPrepEntry *entries;
  uint32_t entry_count;
  uint32_t entry_capacity;
  int oom;
  int ready;
} CoeffPrepRow;

struct TileCoeffPrep {
  AV2_COMP *cpi;
  TileInfo tile_storage;
  const TileInfo *tile;
  int tile_row;
  int tile_col;
  int sb_rows;
  int next_row;
  CoeffPrepRow *rows;
  int active_row;
  uint32_t next_entry;
  MACROBLOCKD base_xd;
};

static INLINE int coeff_prep_can_use(const AV2_COMMON *const cm) {
  if (cm->tiles.cols != 1 || cm->tiles.rows != 1) return 0;
  if (cm->bru.enabled || cm->bru.frame_inactive_flag ||
      cm->bridge_frame_info.is_bridge_frame)
    return 0;
  if (is_sdp_enabled_in_keyframe(cm)) return 0;
  if (cm->seq_params.enable_extended_sdp) return 0;
  if (cm->features.tip_frame_mode == TIP_FRAME_AS_OUTPUT) return 0;
  return 1;
}

static int coeff_prep_push_entry(CoeffPrepRow *const row,
                                 const CoeffPrepEntry *const entry) {
  if (row->entry_count == row->entry_capacity) {
    const uint32_t new_cap = row->entry_capacity ? row->entry_capacity * 2 : 16;
    CoeffPrepEntry *const new_entries = (CoeffPrepEntry *)realloc(
        row->entries, (size_t)new_cap * sizeof(*new_entries));
    if (new_entries == NULL) {
      row->oom = 1;
      return 0;
    }
    row->entries = new_entries;
    row->entry_capacity = new_cap;
  }
  row->entries[row->entry_count++] = *entry;
  return 1;
}

static void coeff_prep_init_block_xd(TileCoeffPrep *const prep,
                                     MACROBLOCK *const x, AV2_COMMON *const cm,
                                     int mi_row, int mi_col, BLOCK_SIZE bsize,
                                     TREE_TYPE tree_type, MB_MODE_INFO *mbmi,
                                     MB_MODE_INFO **mi0_storage) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int grid_idx = mi_row * mi_params->mi_stride + mi_col;
  const int bw = mi_size_wide[bsize];
  const int bh = mi_size_high[bsize];

  *mi0_storage = mbmi;
  xd->mi = mi0_storage;
  xd->mi_row = mi_row;
  xd->mi_col = mi_col;
  xd->width = bw;
  xd->height = bh;
  xd->up_available = mi_row > prep->tile->mi_row_start;
  xd->left_available = mi_col > prep->tile->mi_col_start;
  xd->chroma_up_available = xd->up_available;
  xd->chroma_left_available = xd->left_available;
  xd->is_chroma_ref = mbmi->chroma_ref_info.is_chroma_ref;
  xd->tree_type = tree_type;
  xd->mb_to_top_edge = -GET_MV_SUBPEL(mi_row * MI_SIZE);
  xd->mb_to_bottom_edge =
      GET_MV_SUBPEL((mi_params->mi_rows - bh - mi_row) * MI_SIZE);
  xd->mb_to_left_edge = -GET_MV_SUBPEL(mi_col * MI_SIZE);
  xd->mb_to_right_edge =
      GET_MV_SUBPEL((mi_params->mi_cols - bw - mi_col) * MI_SIZE);
  xd->mi_stride = mi_params->mi_stride;
  xd->tx_type_map = mi_params->tx_type_map + grid_idx;
  xd->tx_type_map_stride = mi_params->mi_stride;
  xd->cctx_type_map = mi_params->cctx_type_map + grid_idx;
  xd->cctx_type_map_stride = mi_params->mi_stride;
  xd->tile_ctx = &prep->cpi->tile_data[prep->tile_row * cm->tiles.cols +
                                       prep->tile_col]
                      .tctx;
  xd->sbi = av2_get_sb_info(cm, mi_row, mi_col);
  xd->eob_u_flag = 0;
  x->mbmi_ext_frame =
      prep->cpi->mbmi_ext_info.frame_base +
      get_mi_ext_idx(mi_row, mi_col, mi_params->mi_alloc_bsize,
                     prep->cpi->mbmi_ext_info.stride);
  x->cb_coef_buff = av2_get_cb_coeff_buffer(prep->cpi, mi_row, mi_col);
}

static void coeff_prep_block(TileCoeffPrep *const prep, MACROBLOCK *const x,
                             CoeffPrepRow *const row, int mi_row, int mi_col,
                             BLOCK_SIZE bsize, TREE_TYPE tree_type) {
  AV2_COMMON *const cm = &prep->cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  MB_MODE_INFO *const shared_mbmi =
      mi_params->mi_grid_base[mi_row * mi_params->mi_stride + mi_col];
  if (shared_mbmi == NULL) return;
  MB_MODE_INFO mbmi_local = *shared_mbmi;
  MB_MODE_INFO *mi0 = NULL;
  coeff_prep_init_block_xd(prep, x, cm, mi_row, mi_col, bsize, tree_type,
                           &mbmi_local, &mi0);
  if (mbmi_local.skip_txfm[tree_type == CHROMA_PART]) return;

  avm_writer rec_w;
  memset(&rec_w, 0, sizeof(rec_w));
  rec_w.allow_update_cdf = 0;
  CoeffPrepEntry entry;
  memset(&entry, 0, sizeof(entry));
  entry.event_offset = row->events.count;
  entry.mi_row = mi_row;
  entry.mi_col = mi_col;
  entry.tree_type = (int)tree_type;
  entry.bsize = get_bsize_base(&x->e_mbd, &mbmi_local, AVM_PLANE_Y);

  avm_active_event_buffer = &row->events;
  write_tokens_b_impl(cm, x, &rec_w, NULL, NULL);
  avm_active_event_buffer = NULL;

  if (row->events.oom) {
    row->oom = 1;
    return;
  }
  entry.event_count = row->events.count - entry.event_offset;
  if (!coeff_prep_push_entry(row, &entry)) row->oom = 1;
}

static void coeff_prep_sb(TileCoeffPrep *const prep, MACROBLOCK *const x,
                          CoeffPrepRow *const row, int mi_row, int mi_col,
                          BLOCK_SIZE bsize, const PARTITION_TREE *ptree,
                          TREE_TYPE tree_type) {
  AV2_COMMON *const cm = &prep->cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  assert(ptree);
  if (mi_row >= mi_params->mi_rows || mi_col >= mi_params->mi_cols) return;
  const PARTITION_TYPE partition = ptree->partition;
  const BLOCK_SIZE subsize = get_partition_subsize(bsize, partition);
  if (subsize == BLOCK_INVALID) return;
  if (partition == PARTITION_NONE) {
    coeff_prep_block(prep, x, row, mi_row, mi_col, bsize, tree_type);
    return;
  }
  BLOCK_SIZE sub_sizes[4];
  int mi_rows[4], mi_cols[4];
  get_partition_subblock_layout(partition, bsize, mi_row, mi_col, sub_sizes,
                                mi_rows, mi_cols);
  const int num_subblocks = get_subblock_count(partition);
  for (int sub_idx = 0; sub_idx < num_subblocks; ++sub_idx) {
    const PARTITION_TREE *const sub = ptree->sub_tree[sub_idx];
    if (sub == NULL) continue;
    coeff_prep_sb(prep, x, row, mi_rows[sub_idx], mi_cols[sub_idx],
                  sub_sizes[sub_idx], sub, tree_type);
  }
}

static void coeff_prep_row(TileCoeffPrep *const prep, MACROBLOCK *const x,
                           int sb_row) {
  AV2_COMMON *const cm = &prep->cpi->common;
  CoeffPrepRow *const row = &prep->rows[sb_row];
  const int mi_row = prep->tile->mi_row_start + sb_row * cm->mib_size;
  if (mi_row >= prep->tile->mi_row_end) {
    __atomic_store_n(&row->ready, 1, __ATOMIC_RELEASE);
    return;
  }
  for (int mi_col = prep->tile->mi_col_start; mi_col < prep->tile->mi_col_end;
       mi_col += cm->mib_size) {
    SB_INFO *const sbi = av2_get_sb_info(cm, mi_row, mi_col);
    const PARTITION_TREE *const ptree =
        sbi->ptree_root[av2_get_sdp_idx(SHARED_PART)];
    if (ptree == NULL) continue;
    coeff_prep_sb(prep, x, row, mi_row, mi_col, cm->sb_size, ptree,
                  SHARED_PART);
    if (row->oom) break;
  }
  __atomic_store_n(&row->ready, 1, __ATOMIC_RELEASE);
}

static int tile_coeff_prep_worker_hook(void *arg1, void *arg2) {
  TileCoeffPrep *const prep = (TileCoeffPrep *)arg1;
  (void)arg2;
  MACROBLOCK *const x = (MACROBLOCK *)avm_malloc(sizeof(*x));
  if (x == NULL) return 0;
  for (;;) {
    const int sb_row =
        __atomic_fetch_add(&prep->next_row, 1, __ATOMIC_RELAXED);
    if (sb_row >= prep->sb_rows) break;
    memset(x, 0, sizeof(*x));
    x->e_mbd = prep->base_xd;
    coeff_prep_row(prep, x, sb_row);
  }
  avm_free(x);
  return 1;
}

static void tile_coeff_prep_free_rows(TileCoeffPrep *const prep) {
  if (prep->rows == NULL) return;
  for (int i = 0; i < prep->sb_rows; ++i) {
    free(prep->rows[i].events.events);
    free(prep->rows[i].entries);
  }
  free(prep->rows);
  prep->rows = NULL;
}

static int tile_coeff_prep_replay(TileCoeffPrep *const prep,
                                  AV2_COMMON *const cm, MACROBLOCK *const x,
                                  avm_writer *const w) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const int sb_row =
      (xd->mi_row - prep->tile->mi_row_start) >> cm->mib_size_log2;
  if (sb_row < 0 || sb_row >= prep->sb_rows) return 0;
  CoeffPrepRow *const row = &prep->rows[sb_row];
  while (!__atomic_load_n(&row->ready, __ATOMIC_ACQUIRE)) avm_worker_yield();
  if (row->oom) return 0;

  if (prep->active_row != sb_row) {
    for (int r = prep->active_row >= 0 ? prep->active_row : 0; r < sb_row;
         ++r) {
      if (prep->rows[r].ready) {
        free(prep->rows[r].events.events);
        prep->rows[r].events.events = NULL;
        prep->rows[r].events.count = 0;
        free(prep->rows[r].entries);
        prep->rows[r].entries = NULL;
        prep->rows[r].entry_count = 0;
      }
    }
    prep->active_row = sb_row;
    prep->next_entry = 0;
  }
  const BLOCK_SIZE bsize = get_bsize_base(xd, xd->mi[0], AVM_PLANE_Y);
  while (prep->next_entry < row->entry_count) {
    const CoeffPrepEntry *const entry = &row->entries[prep->next_entry];
    if (entry->mi_row == xd->mi_row && entry->mi_col == xd->mi_col &&
        entry->tree_type == (int)xd->tree_type && entry->bsize == bsize) {
      ++prep->next_entry;
      avm_writer_replay_events(w, row->events.events + entry->event_offset,
                               entry->event_count);
      return 1;
    }
    if (entry->mi_row < xd->mi_row ||
        (entry->mi_row == xd->mi_row && entry->mi_col < xd->mi_col)) {
      ++prep->next_entry;
      continue;
    }
    break;
  }
  return 0;
}

// Same function as write_uniform but writing to uncompresses header wb
static AVM_INLINE void wb_write_uniform(struct avm_write_bit_buffer *wb, int n,
                                        int v) {
  const int l = get_unsigned_bits(n);
  const int m = (1 << l) - n;
  if (l == 0) return;
  if (v < m) {
    avm_wb_write_literal(wb, v, l - 1);
  } else {
    avm_wb_write_literal(wb, m + ((v - m) >> 1), l - 1);
    avm_wb_write_literal(wb, (v - m) & 1, 1);
  }
}

// Converts frame restoration type to a coded index depending on lr tools
// that are enabled for the frame for a given plane.
static int frame_restoration_type_to_index(
    const AV2_COMMON *const cm, int plane,
    RestorationType frame_restoration_type) {
  int ndx = 0;
  for (RestorationType r = RESTORE_NONE; r < frame_restoration_type; ++r) {
    if (((cm->features.lr_tools_disable_mask[plane] >> r) & 1) == 0) ndx++;
  }
  return ndx;
}

static AVM_INLINE void encode_restoration_mode(
    AV2_COMMON *cm, struct avm_write_bit_buffer *wb) {
  assert(!cm->features.all_lossless);
  if (!cm->seq_params.enable_restoration) return;
  if (cm->bridge_frame_info.is_bridge_frame) return;
  if (cm->bru.frame_inactive_flag ||
      cm->features.tip_frame_mode == TIP_FRAME_AS_OUTPUT)
    return;
  const int num_planes = av2_num_planes(cm);
  int luma_none = 1, chroma_none = 1;
  for (int p = 0; p < num_planes; ++p) {
    RestorationInfo *rsi = &cm->rst_info[p];
    rsi->frame_filters_initialized = 0;
    cm->cur_frame->rst_info[p].frame_filters_on = 0;
    assert(IMPLIES(!rsi->frame_filters_on, !rsi->temporal_pred_flag));
    if (rsi->frame_restoration_type != RESTORE_NONE) {
      luma_none &= p > 0;
      chroma_none &= p == 0;
    }
    assert(IMPLIES(cm->features.lr_tools_count[p] < 2,
                   rsi->frame_restoration_type != RESTORE_SWITCHABLE));
    const int ndx =
        frame_restoration_type_to_index(cm, p, rsi->frame_restoration_type);
    wb_write_uniform(wb, cm->features.lr_frame_tools_count[p], ndx);
    const int is_wiener_nonsep_possible =
        rsi->frame_restoration_type == RESTORE_WIENER_NONSEP ||
        rsi->frame_restoration_type == RESTORE_SWITCHABLE;
    if (is_wiener_nonsep_possible) {
      rsi->frame_filters_initialized = 0;
      avm_wb_write_literal(wb, rsi->frame_filters_on, 1);
      if (rsi->frame_filters_on) {
        const int num_ref_frames =
            (frame_is_intra_only(cm) || frame_is_sframe(cm))
                ? 0
                // NOTE: at the encoder num_total_refs may not include
                // restricted references
                : cm->ref_frames_info.num_valid_refs_with_restricted_ref;

        if (num_ref_frames > 0) avm_wb_write_bit(wb, rsi->temporal_pred_flag);
        if (rsi->temporal_pred_flag) {
          assert(cm->ref_frames_info.num_total_refs > 0);
        }
        if (rsi->temporal_pred_flag && num_ref_frames > 1)
          avm_wb_write_literal(
              wb, rsi->rst_ref_pic_idx,
              avm_ceil_log2(num_ref_frames));  // write_lr_reference_idx
      }
      if (!rsi->temporal_pred_flag) {
        if (rsi->frame_filters_on && max_num_classes(p) > 1) {
          avm_wb_write_literal(
              wb, encode_num_filter_classes(rsi->num_filter_classes),
              NUM_FILTER_CLASSES_BITS);
        }
      }
      if (rsi->frame_filters_on)
        av2_copy_rst_frame_filters(&cm->cur_frame->rst_info[p], rsi);
      if (rsi->temporal_pred_flag) {
        rsi->frame_filters_initialized = 1;
        if (!get_ref_frame_buf(cm, rsi->rst_ref_pic_idx)
                 ->rst_info[p]
                 .frame_filters_on) {
          // Frame filters are on but no ref for plane p. Must be using
          // filters from alternate plane.
          const int alternate_plane = alternate_ref_plane(p);
          (void)alternate_plane;
          assert(get_ref_frame_buf(cm, rsi->rst_ref_pic_idx)
                     ->rst_info[alternate_plane]
                     .frame_filters_on);
        }
      }
    } else {
      rsi->temporal_pred_flag = 0;
    }
  }
  int size = RESTORATION_UNITSIZE_MAX;
  if (!luma_none) {
    avm_wb_write_bit(wb, cm->rst_info[0].restoration_unit_size == size >> 1);
    if (cm->rst_info[0].restoration_unit_size != size >> 1 &&
        cm->mib_size != 64  // sb_size != 256
    ) {
      avm_wb_write_bit(wb, cm->rst_info[0].restoration_unit_size == size);
      if (cm->rst_info[0].restoration_unit_size != size &&
          cm->mib_size != 32  // sb_size != 128
      ) {
        avm_wb_write_bit(wb,
                         cm->rst_info[0].restoration_unit_size == size >> 2);
      }
    }
  }
  if (!chroma_none) {
    int s = AVMMAX(cm->seq_params.subsampling_x, cm->seq_params.subsampling_y);
    size = RESTORATION_UNITSIZE_MAX >> s;
    avm_wb_write_bit(wb, cm->rst_info[1].restoration_unit_size == size >> 1);
    if (cm->rst_info[1].restoration_unit_size != size >> 1 &&
        cm->mib_size != 64  // sb_size != 256
    ) {
      avm_wb_write_bit(wb, cm->rst_info[1].restoration_unit_size == size);
      if (cm->rst_info[1].restoration_unit_size != size &&
          cm->mib_size != 32  // sb_size != 128
      )
        avm_wb_write_bit(wb,
                         cm->rst_info[1].restoration_unit_size == size >> 2);
    }
    assert(cm->rst_info[2].restoration_unit_size ==
           cm->rst_info[1].restoration_unit_size);
  }
  for (int p = 0; p < num_planes; ++p) {
    if (to_readwrite_framefilters(&cm->rst_info[p], 0, 0)) {
      write_wienerns_framefilters_hdr(cm, p, wb);
    }
  }
}

static int check_and_write_merge_info(
    const WienerNonsepInfo *wienerns_info, const WienerNonsepInfoBank *bank,
    const WienernsFilterParameters *nsfilter_params, int wiener_class_id,
    int *ref_for_class, MACROBLOCKD *xd, avm_writer *wb) {
  const int is_equal =
      check_wienerns_bank_eq(bank, wienerns_info, nsfilter_params->ncoeffs,
                             wiener_class_id, ref_for_class);
  const int exact_match = (is_equal >= 0);
  (void)xd;
  avm_write_bit(wb, exact_match);
  if (!exact_match) {
    ref_for_class[wiener_class_id] =
        wienerns_info->bank_ref_for_class[wiener_class_id];
  }
  const int ref = ref_for_class[wiener_class_id];

  assert(ref < AVMMAX(1, bank->bank_size_for_class[wiener_class_id]));
  int match = 0;
  for (int k = 0; k < bank->bank_size_for_class[wiener_class_id] - 1; ++k) {
    match = (k == ref);
    avm_write_literal(wb, match, 1);
    if (match) break;
  }
  assert(IMPLIES(
      !match,
      ref == AVMMAX(0, bank->bank_size_for_class[wiener_class_id] - 1)));
  return exact_match;
}

static int check_and_write_exact_match_hdr(
    const WienerNonsepInfo *wienerns_info,
    const WienerNonsepInfo *ref_wienerns_info,
    const WienernsFilterParameters *nsfilter_params, int wiener_class_id,
    struct avm_write_bit_buffer *wb) {
  const int exact_match =
      check_wienerns_eq(wienerns_info, ref_wienerns_info,
                        nsfilter_params->ncoeffs, wiener_class_id);
  avm_wb_write_bit(wb, exact_match);
  return exact_match;
}

// Encodes match indices to be decoded via read_match_indices(). See comments
// therein.
static inline void write_match_indices_hdr(
    int plane, const WienerNonsepInfo *wienerns_info,
    struct avm_write_bit_buffer *wb, int nopcw) {
  assert(NUM_MATCH_GROUPS == 3);
  int group_counts[NUM_MATCH_GROUPS];
  set_group_counts(plane, wienerns_info->num_classes,
                   wienerns_info->num_ref_filters, group_counts, nopcw);
  for (int c_id = 0; c_id < wienerns_info->num_classes; ++c_id) {
    int only;
    const int pred_group =
        predict_group(c_id, wienerns_info->match_indices, group_counts, &only);
    const int group =
        index_to_group(wienerns_info->match_indices[c_id], group_counts);
    assert(IMPLIES(only, group == pred_group));
    if (group == pred_group) {
      if (!only) avm_wb_write_bit(wb, 0);
    } else {
      avm_wb_write_bit(wb, 1);
      const int other_group = 3 - (group + pred_group);
      assert(group != other_group);
      if (group_counts[other_group]) {
        if (group < other_group) {
          avm_wb_write_bit(wb, 0);
        } else {
          avm_wb_write_bit(wb, 1);
        }
      }
    }
    const int ref = predict_within_group(
        group, c_id, wienerns_info->match_indices, group_counts);
    const int base = get_group_base(group, group_counts);
    const int n = group == 0 ? c_id + 1 : group_counts[group];
    if (n > 1) {
      assert(ref >= base);
      assert(wienerns_info->match_indices[c_id] >= base);
      assert(ref - base < n);
      avm_wb_write_primitive_refsubexpfin(
          wb, n, 4, ref - base, wienerns_info->match_indices[c_id] - base);
    }
  }
}

// Write frame level wiener filters into the uncompressed frame header
static AVM_INLINE void write_wienerns_framefilters_hdr(
    AV2_COMMON *cm, int plane, struct avm_write_bit_buffer *wb) {
  const int base_qindex = cm->quant_params.base_qindex;
  RestorationInfo *rsi = &cm->rst_info[plane];
  const int nopcw = disable_pcwiener_filters_in_framefilters(&cm->seq_params);
  const int num_classes = rsi->num_filter_classes;
  if (cm->frame_filter_dictionary == NULL) {
    allocate_frame_filter_dictionary(cm);
    translate_pcwiener_filters_to_wienerns(cm);
  }
  *cm->num_ref_filters = set_frame_filter_dictionary(
      plane, cm, rsi->num_filter_classes, cm->frame_filter_dictionary,
      cm->frame_filter_dictionary_stride);
  int16_t *frame_filter_dictionary = cm->frame_filter_dictionary;
  int dict_stride = cm->frame_filter_dictionary_stride;
  assert(frame_filter_dictionary != NULL);
  assert(dict_stride > 0);

  rsi->frame_filters.num_ref_filters = *cm->num_ref_filters;
  assert(rsi->frame_filters_on && !rsi->frame_filters_initialized);
  const WienernsFilterParameters *nsfilter_params =
      get_wienerns_parameters(base_qindex, plane != AVM_PLANE_Y);
  int skip_filter_write_for_class[WIENERNS_MAX_CLASSES] = { 0 };
  assert(!rsi->temporal_pred_flag);
  write_match_indices_hdr(plane, &rsi->frame_filters, wb, nopcw);
  WienerNonsepInfoBank bank = { 0 };
  // needed to handle asserts in copy_nsfilter_taps_for_class
  bank.filter[0].num_classes = num_classes;

  fill_first_slot_of_bank_with_filter_match(
      plane, &bank, &rsi->frame_filters, rsi->frame_filters.match_indices,
      base_qindex, ALL_WIENERNS_CLASSES, frame_filter_dictionary, dict_stride,
      nopcw);
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    skip_filter_write_for_class[c_id] = check_and_write_exact_match_hdr(
        &rsi->frame_filters, av2_constref_from_wienerns_bank(&bank, 0, c_id),
        nsfilter_params, c_id, wb);
  }
  assert(num_classes <= WIENERNS_MAX_CLASSES);
  const int(*wienerns_coeffs)[WIENERNS_COEFCFG_LEN] = nsfilter_params->coeffs;

  for (int c_id = 0; c_id < num_classes; ++c_id) {
    if (skip_filter_write_for_class[c_id]) continue;
    const WienerNonsepInfo *ref_wienerns_info =
        av2_constref_from_wienerns_bank(&bank, 0, c_id);
    const int16_t *wienerns_info_nsfilter =
        const_nsfilter_taps(&rsi->frame_filters, c_id);
    const int16_t *ref_wienerns_info_nsfilter =
        const_nsfilter_taps(ref_wienerns_info, c_id);

    const int beg_feat = 0;
    int end_feat = nsfilter_params->ncoeffs;
    int ncoeffs1, ncoeffs2;
    int ncoeffs =
        config2ncoeffs(&nsfilter_params->nsfilter_config, &ncoeffs1, &ncoeffs2);
    assert(nsfilter_params->ncoeffs == ncoeffs);
    (void)ncoeffs;
    int s;
    for (s = 0; s < nsfilter_params->nsubsets; ++s) {
      int i;
      for (i = 0; i < end_feat; ++i) {
        if (nsfilter_params->subset_config[s][i] == 0 &&
            wienerns_info_nsfilter[i] != 0)
          break;
      }
      if (i == end_feat) break;
    }
    assert(s < nsfilter_params->nsubsets);
    int s_ = s;
    for (int i = 0; i < nsfilter_params->nsubsets - 1; ++i) {
      const int filter_length_bit = (s_ > 0);
      avm_wb_write_bit(wb, filter_length_bit);
      if (!filter_length_bit) break;
      s_--;
    }
    assert((end_feat & 1) == 0);

    int sym = 1;
    if (!skip_sym_bit(nsfilter_params, s)) {
      for (int i = beg_feat; i < end_feat; i++) {
        if (!nsfilter_params->subset_config[s][i]) continue;
        const int is_asym_coeff =
            (i < nsfilter_params->nsfilter_config.asymmetric ||
             (i >= ncoeffs1 &&
              i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
        if (!is_asym_coeff) continue;
        if (wienerns_info_nsfilter[i + 1] != wienerns_info_nsfilter[i]) {
          sym = 0;
          break;
        }
        i++;
      }
      assert(plane > AVM_PLANE_Y);
      avm_wb_write_bit(wb, sym);
    }

    for (int i = beg_feat; i < end_feat; ++i) {
      if (!nsfilter_params->subset_config[s][i]) continue;
      const int is_asym_coeff =
          (i < nsfilter_params->nsfilter_config.asymmetric ||
           (i >= ncoeffs1 &&
            i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
      avm_wb_write_primitive_refsubexpfin(
          wb, 1 << wienerns_coeffs[i - beg_feat][WIENERNS_BIT_ID],
          wienerns_coeffs[i - beg_feat][WIENERNS_BIT_ID] - 3,
          ref_wienerns_info_nsfilter[i] -
              wienerns_coeffs[i - beg_feat][WIENERNS_MIN_ID],
          wienerns_info_nsfilter[i] -
              wienerns_coeffs[i - beg_feat][WIENERNS_MIN_ID]);
      if (sym && is_asym_coeff) {
        // Don't code symmetrical taps
        assert(wienerns_info_nsfilter[i + 1] == wienerns_info_nsfilter[i]);
        i += 1;
      }
    }
  }
  rsi->frame_filters_initialized = 1;
  av2_copy_rst_frame_filters(&cm->cur_frame->rst_info[plane], rsi);
  return;
}

static AVM_INLINE void write_wienerns_filter(
    MACROBLOCKD *xd, int plane, const RestorationInfo *rsi,
    const WienerNonsepInfo *wienerns_info, WienerNonsepInfoBank *bank,
    avm_writer *wb) {
  const int is_uv = plane > 0;
  const WienernsFilterParameters *nsfilter_params =
      get_wienerns_parameters(xd->current_base_qindex, plane != AVM_PLANE_Y);
  int skip_filter_write_for_class[WIENERNS_MAX_CLASSES] = { 0 };
  int ref_for_class[WIENERNS_MAX_CLASSES] = { 0 };
  if (rsi->frame_filters_on) return;

  for (int c_id = 0; c_id < wienerns_info->num_classes; ++c_id) {
    skip_filter_write_for_class[c_id] = check_and_write_merge_info(
        wienerns_info, bank, nsfilter_params, c_id, ref_for_class, xd, wb);
  }
  const int num_classes = wienerns_info->num_classes;
  assert(num_classes <= WIENERNS_MAX_CLASSES);
  const int(*wienerns_coeffs)[WIENERNS_COEFCFG_LEN] = nsfilter_params->coeffs;

  for (int c_id = 0; c_id < num_classes; ++c_id) {
    if (skip_filter_write_for_class[c_id]) {
      if (bank->bank_size_for_class[c_id] == 0)
        av2_add_to_wienerns_bank(bank, wienerns_info, c_id);
      continue;
    }
    const int ref = ref_for_class[c_id];
    const WienerNonsepInfo *ref_wienerns_info =
        av2_constref_from_wienerns_bank(bank, ref, c_id);
    const int16_t *wienerns_info_nsfilter =
        const_nsfilter_taps(wienerns_info, c_id);
    const int16_t *ref_wienerns_info_nsfilter =
        const_nsfilter_taps(ref_wienerns_info, c_id);

    const int beg_feat = 0;
    int end_feat = nsfilter_params->ncoeffs;
    int ncoeffs1, ncoeffs2;
    int ncoeffs =
        config2ncoeffs(&nsfilter_params->nsfilter_config, &ncoeffs1, &ncoeffs2);
    assert(nsfilter_params->ncoeffs == ncoeffs);
    (void)ncoeffs;
    int s;
    for (s = 0; s < nsfilter_params->nsubsets; ++s) {
      int i;
      for (i = 0; i < end_feat; ++i) {
        if (nsfilter_params->subset_config[s][i] == 0 &&
            wienerns_info_nsfilter[i] != 0)
          break;
      }
      if (i == end_feat) break;
    }
    assert(s < nsfilter_params->nsubsets);
    int s_ = s;
    for (int i = 0; i < nsfilter_params->nsubsets - 1; ++i) {
      const int filter_length_bit = (s_ > 0);
      avm_write_symbol(wb, filter_length_bit,
                       xd->tile_ctx->wienerns_length_cdf[is_uv], 2);
      if (!filter_length_bit) break;
      s_--;
    }
    assert((end_feat & 1) == 0);

    int sym = 1;
    if (!skip_sym_bit(nsfilter_params, s)) {
      for (int i = beg_feat; i < end_feat; i++) {
        if (!nsfilter_params->subset_config[s][i]) continue;
        const int is_asym_coeff =
            (i < nsfilter_params->nsfilter_config.asymmetric ||
             (i >= ncoeffs1 &&
              i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
        if (!is_asym_coeff) continue;
        if (wienerns_info_nsfilter[i + 1] != wienerns_info_nsfilter[i]) {
          sym = 0;
          break;
        }
        i++;
      }
      assert(is_uv);
      avm_write_symbol(wb, sym, xd->tile_ctx->wienerns_uv_sym_cdf, 2);
    }

    for (int i = beg_feat; i < end_feat; ++i) {
      if (!nsfilter_params->subset_config[s][i]) continue;
      const int is_asym_coeff =
          (i < nsfilter_params->nsfilter_config.asymmetric ||
           (i >= ncoeffs1 &&
            i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
      avm_write_4part_wref(
          wb,
          ref_wienerns_info_nsfilter[i] -
              wienerns_coeffs[i - beg_feat][WIENERNS_MIN_ID],
          wienerns_info_nsfilter[i] -
              wienerns_coeffs[i - beg_feat][WIENERNS_MIN_ID],
          xd->tile_ctx->wienerns_4part_cdf[wienerns_coeffs[i - beg_feat]
                                                          [WIENERNS_PAR_ID]],
          wienerns_coeffs[i - beg_feat][WIENERNS_BIT_ID]);
      if (sym && is_asym_coeff) {
        // Don't code symmetrical taps
        assert(wienerns_info_nsfilter[i + 1] == wienerns_info_nsfilter[i]);
        i += 1;
      }
    }
    av2_add_to_wienerns_bank(bank, wienerns_info, c_id);
  }
  return;
}

static AVM_INLINE void loop_restoration_write_sb_coeffs(
    AV2_COMMON *cm, MACROBLOCKD *xd, const RestorationUnitInfo *rui,
    avm_writer *const w, int plane, FRAME_COUNTS *counts) {
  RestorationInfo *rsi = cm->rst_info + plane;
  RestorationType frame_rtype = rsi->frame_restoration_type;
  assert(frame_rtype != RESTORE_NONE);

  (void)counts;
  assert(!cm->features.all_lossless);

  RestorationType unit_rtype = rui->restoration_type;
  assert(((cm->features.lr_tools_disable_mask[plane] >> rui->restoration_type) &
          1) == 0);
  if (frame_rtype == RESTORE_SWITCHABLE) {
    int found = 0;
    assert(plane == AVM_PLANE_Y);
    for (int re = 0; re <= RESTORE_SWITCHABLE - 2; re++) {
      if (cm->features.lr_tools_disable_mask[plane] & (1 << re)) continue;
      found = (re == (int)unit_rtype);
      avm_write_symbol(w, found,
                       xd->tile_ctx->switchable_flex_restore_cdf[re][plane], 2);
      if (found) break;
    }
    assert(IMPLIES(!found, (int)unit_rtype == RESTORE_SWITCHABLE - 1));
    switch (unit_rtype) {
      case RESTORE_WIENER_NONSEP:
        write_wienerns_filter(xd, plane, rsi, &rui->wienerns_info,
                              &xd->wienerns_info[plane], w);
        break;
      case RESTORE_PC_WIENER:
        // No side-information for now.
        break;
      default: assert(unit_rtype == RESTORE_NONE); break;
    }
  } else if (frame_rtype == RESTORE_WIENER_NONSEP) {
    avm_write_symbol(w, unit_rtype != RESTORE_NONE,
                     xd->tile_ctx->wienerns_restore_cdf, 2);
#if CONFIG_ENTROPY_STATS
    ++counts->wienerns_restore[unit_rtype != RESTORE_NONE];
#endif  // CONFIG_ENTROPY_STATS
    if (unit_rtype != RESTORE_NONE) {
      write_wienerns_filter(xd, plane, rsi, &rui->wienerns_info,
                            &xd->wienerns_info[plane], w);
    }
  } else if (frame_rtype == RESTORE_PC_WIENER) {
    avm_write_symbol(w, unit_rtype != RESTORE_NONE,
                     xd->tile_ctx->pc_wiener_restore_cdf, 2);
#if CONFIG_ENTROPY_STATS
    ++counts->pc_wiener_restore[unit_rtype != RESTORE_NONE];
#endif  // CONFIG_ENTROPY_STATS
    if (unit_rtype != RESTORE_NONE) {
      // No side-information for now.
    }
  }
}

static AVM_INLINE void encode_loopfilter(AV2_COMMON *cm,
                                         struct avm_write_bit_buffer *wb) {
  assert(!cm->features.coded_lossless);
  CurrentFrame *const current_frame = &cm->current_frame;
  FeatureFlags *const features = &cm->features;
  if (cm->bru.frame_inactive_flag || cm->bridge_frame_info.is_bridge_frame)
    return;
  const int num_planes = av2_num_planes(cm);
  struct loopfilter *lf = &cm->lf;
  if (current_frame->frame_type == INTER_FRAME) {
    if (cm->seq_params.enable_lf_sub_pu) {
      avm_wb_write_bit(wb, features->allow_lf_sub_pu);
    }
  }

  if (features->tip_frame_mode == TIP_FRAME_AS_OUTPUT) {
    if (cm->seq_params.enable_lf_sub_pu && features->allow_lf_sub_pu) {
      avm_wb_write_bit(wb, cm->lf.apply_deblocking_filter_tip);
    }
    return;
  }

  // Encode the loop filter level and type
  if (!cm->mfh_params[cm->cur_mfh_id].mfh_deblocking_filter_update_flag) {
    avm_wb_write_bit(wb, lf->apply_deblocking_filter[0]);

    avm_wb_write_bit(wb, lf->apply_deblocking_filter[1]);

    if (num_planes > 1) {
      if (lf->apply_deblocking_filter[0] || lf->apply_deblocking_filter[1]) {
        avm_wb_write_bit(wb, lf->apply_deblocking_filter_u);
        avm_wb_write_bit(wb, lf->apply_deblocking_filter_v);
      }
    }
  }
  const uint8_t df_par_bits = cm->seq_params.df_par_bits_minus2 + 2;
  const uint8_t df_par_offset = 1 << (df_par_bits - 1);
  if (lf->apply_deblocking_filter[0]) {
    int luma_delta_q_flag = lf->delta_q_luma[0] != 0;

    avm_wb_write_bit(wb, luma_delta_q_flag);
    if (luma_delta_q_flag) {
      avm_wb_write_literal(wb, lf->delta_q_luma[0] + df_par_offset,
                           df_par_bits);
    }
    assert(lf->delta_q_luma[0] == lf->delta_side_luma[0]);
  }

  if (lf->apply_deblocking_filter[1]) {
    int luma_delta_q_flag = lf->delta_q_luma[1] != lf->delta_q_luma[0];

    avm_wb_write_bit(wb, luma_delta_q_flag);
    if (luma_delta_q_flag) {
      avm_wb_write_literal(wb, lf->delta_q_luma[1] + df_par_offset,
                           df_par_bits);
    }
    assert(lf->delta_q_luma[1] == lf->delta_side_luma[1]);
  }

  if (lf->apply_deblocking_filter_u) {
    int u_delta_q_flag = lf->delta_q_u != 0;

    avm_wb_write_bit(wb, u_delta_q_flag);
    if (u_delta_q_flag) {
      avm_wb_write_literal(wb, lf->delta_q_u + df_par_offset, df_par_bits);
    }
    assert(lf->delta_q_u == lf->delta_side_u);
  }

  if (lf->apply_deblocking_filter_v) {
    int v_delta_q_flag = lf->delta_q_v != 0;

    avm_wb_write_bit(wb, v_delta_q_flag);
    if (v_delta_q_flag) {
      avm_wb_write_literal(wb, lf->delta_q_v + df_par_offset, df_par_bits);
    }
    assert(lf->delta_q_v == lf->delta_side_v);
  }
}

static AVM_INLINE void encode_gdf(const AV2_COMMON *cm,
                                  struct avm_write_bit_buffer *wb) {
  assert(!cm->features.coded_lossless);
  if (!cm->seq_params.enable_gdf || !is_allow_gdf(cm)) return;
  if (cm->bru.frame_inactive_flag || cm->bridge_frame_info.is_bridge_frame ||
      cm->features.tip_frame_mode == TIP_FRAME_AS_OUTPUT) {
    return;
  }
  if (cm->seq_params.single_picture_header_flag) {
    assert(cm->gdf_info.gdf_mode > 0);
  } else {
    avm_wb_write_bit(wb, cm->gdf_info.gdf_mode == 0 ? 0 : 1);
  }
  if (cm->gdf_info.gdf_mode) {
    if (cm->gdf_info.gdf_block_num > 1) {
      avm_wb_write_bit(wb, cm->gdf_info.gdf_mode == 1 ? 0 : 1);
    }
    avm_wb_write_literal(wb, cm->gdf_info.gdf_pic_qp_idx, GDF_RDO_QP_NUM_LOG2);
    avm_wb_write_literal(wb, cm->gdf_info.gdf_pic_scale_idx,
                         GDF_RDO_SCALE_NUM_LOG2);
  }
}

static AVM_INLINE void encode_cdef(const AV2_COMMON *cm,
                                   struct avm_write_bit_buffer *wb) {
  assert(!cm->features.coded_lossless);
  if (!cm->seq_params.enable_cdef) return;
  const CdefInfo *const cdef_info = &cm->cdef_info;
  if (cm->bridge_frame_info.is_bridge_frame) return;
  if (cm->bru.frame_inactive_flag ||
      cm->features.tip_frame_mode == TIP_FRAME_AS_OUTPUT)
    return;
  if (cm->seq_params.single_picture_header_flag) {
    assert(cdef_info->cdef_frame_enable);
  } else {
    avm_wb_write_bit(wb, cdef_info->cdef_frame_enable);
  }
  if (!cdef_info->cdef_frame_enable) return;
  const int num_planes = av2_num_planes(cm);
  int i;
  avm_wb_write_literal(wb, cdef_info->cdef_damping - 3, 2);
  avm_wb_write_literal(wb, cdef_info->nb_cdef_strengths - 1, 3);
  if (cm->seq_params.enable_cdef_on_skip_txfm == CDEF_ON_SKIP_TXFM_ADAPTIVE) {
    avm_wb_write_bit(wb, cdef_info->cdef_on_skip_txfm_frame_enable);
  }
  for (i = 0; i < cdef_info->nb_cdef_strengths; i++) {
    avm_wb_write_bit(wb, cdef_info->cdef_strengths[i] < 4);
    if (cdef_info->cdef_strengths[i] < 4) {
      avm_wb_write_literal(wb, cdef_info->cdef_strengths[i], 2);
    } else {
      avm_wb_write_literal(wb, cdef_info->cdef_strengths[i],
                           CDEF_STRENGTH_BITS);
    }
    if (num_planes > 1) {
      avm_wb_write_bit(wb, cdef_info->cdef_uv_strengths[i] < 4);
      if (cdef_info->cdef_uv_strengths[i] < 4) {
        avm_wb_write_literal(wb, cdef_info->cdef_uv_strengths[i], 2);
      } else {
        avm_wb_write_literal(wb, cdef_info->cdef_uv_strengths[i],
                             CDEF_STRENGTH_BITS);
      }
    }
  }
}

#define CCSO_OFFSET_IDX_INVALID 0xFF

static const uint8_t ccso_offset_rev_map[4][69] = {
  {
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x07, 0xFF, 0xFF, 0x06, 0xFF, 0xFF,
    0xFF, 0x04, 0xFF, 0x02, 0x00, 0x01, 0xFF, 0x03, 0xFF, 0xFF, 0xFF, 0x05,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
  },
  {
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x07, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0x06, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x04, 0xFF,
    0xFF, 0xFF, 0x02, 0xFF, 0x00, 0xFF, 0x01, 0xFF, 0xFF, 0xFF, 0x03, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x05, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
  },
  {
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x07, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x06, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x04, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0x02, 0xFF, 0xFF, 0x00, 0xFF, 0xFF, 0x01, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0x03, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0x05, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
  },
  {
    0x07, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x06, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0x04, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x02, 0xFF, 0xFF, 0xFF, 0x00, 0xFF, 0xFF, 0xFF, 0x01, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0x03, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x05,
  },
};

static AVM_INLINE int ccso_offset_to_idx(int scale_idx, int filter_offset) {
  const int map_idx = filter_offset + 40;
  if ((unsigned)map_idx >= 69) return -1;
  const uint8_t idx = ccso_offset_rev_map[scale_idx][map_idx];
  return idx == CCSO_OFFSET_IDX_INVALID ? -1 : (int)idx;
}

// write CCSO offset idx using truncated unary coding
static const uint8_t ccso_offset_idx_code[8] = { 0,  2,  6,  14,
                                                 30, 62, 126, 127 };
static const uint8_t ccso_offset_idx_len[8] = { 1, 2, 3, 4, 5, 6, 7, 7 };
static AVM_INLINE void write_ccso_offset_idx(struct avm_write_bit_buffer *wb,
                                             int offset_idx) {
  if ((unsigned)offset_idx >= 8) offset_idx = 7;
  avm_wb_write_literal(wb, ccso_offset_idx_code[offset_idx],
                       ccso_offset_idx_len[offset_idx]);
}
static AVM_INLINE void encode_ccso(const AV2_COMMON *cm,
                                   struct avm_write_bit_buffer *wb) {
  if (cm->bridge_frame_info.is_bridge_frame) return;
  if (cm->bru.frame_inactive_flag ||
      cm->features.tip_frame_mode == TIP_FRAME_AS_OUTPUT)
    return;
  const int num_ref_frames =
      (frame_is_intra_only(cm) || frame_is_sframe(cm))
          ? 0
          // NOTE: at the encoder num_total_refs may not include restricted
          // references
          : cm->ref_frames_info.num_valid_refs_with_restricted_ref;
  if (!cm->bridge_frame_info.is_bridge_frame) {
    if (cm->seq_params.single_picture_header_flag) {
      assert(cm->ccso_info.ccso_frame_flag);
    } else {
      avm_wb_write_literal(wb, cm->ccso_info.ccso_frame_flag, 1);
    }
  }
  if (cm->ccso_info.ccso_frame_flag) {
    for (int plane = 0; plane < av2_num_planes(cm); plane++) {
      avm_wb_write_literal(wb, cm->ccso_info.ccso_enable[plane], 1);
      if (cm->ccso_info.ccso_enable[plane]) {
        if (!frame_is_intra_only(cm) && !frame_is_sframe(cm)) {
          avm_wb_write_literal(wb, cm->ccso_info.reuse_ccso[plane], 1);
          avm_wb_write_literal(wb, cm->ccso_info.sb_reuse_ccso[plane], 1);
        } else {
          assert(cm->ccso_info.reuse_ccso[plane] == 0 &&
                 cm->ccso_info.sb_reuse_ccso[plane] == 0);
        }
        if (cm->ccso_info.reuse_ccso[plane] ||
            cm->ccso_info.sb_reuse_ccso[plane]) {
          if (num_ref_frames > 1) {
            avm_wb_write_literal(wb, cm->ccso_info.ccso_ref_idx[plane],
                                 avm_ceil_log2(num_ref_frames));
          } else {
            if (cm->ref_frames_info.num_restricted_ref == 0)
              assert(cm->ccso_info.ccso_ref_idx[plane] == 0);
            else
              assert(!get_ref_frame_buf(cm, cm->ccso_info.ccso_ref_idx[plane])
                          ->is_restricted);
          }
          assert(cm->ccso_info.ccso_ref_idx[plane] <
                 cm->ref_frames_info.num_total_refs);
        }
        if (!cm->ccso_info.reuse_ccso[plane]) {
          avm_wb_write_literal(wb, cm->ccso_info.ccso_bo_only[plane], 1);
          avm_wb_write_literal(wb, cm->ccso_info.scale_idx[plane], 2);
          if (cm->ccso_info.ccso_bo_only[plane]) {
            assert(cm->ccso_info.max_band_log2[plane] <=
                   compute_log2(CCSO_BAND_NUM));
            avm_wb_write_literal(wb, cm->ccso_info.max_band_log2[plane], 3);
          } else {
            avm_wb_write_literal(wb, cm->ccso_info.quant_idx[plane], 2);
            avm_wb_write_literal(wb, cm->ccso_info.ext_filter_support[plane],
                                 3);
            if (quant_sz[cm->ccso_info.scale_idx[plane]]
                        [cm->ccso_info.quant_idx[plane]]) {
              avm_wb_write_bit(wb, cm->ccso_info.edge_clf[plane]);
            }
            avm_wb_write_literal(wb, cm->ccso_info.max_band_log2[plane], 2);
          }
          const int max_band = 1 << cm->ccso_info.max_band_log2[plane];
          const int edge_clf = cm->ccso_info.edge_clf[plane];
          const int max_edge_interval = edge_clf_to_edge_interval[edge_clf];
          const int num_edge_offset_intervals =
              cm->ccso_info.ccso_bo_only[plane] ? 1 : max_edge_interval;
          for (int d0 = 0; d0 < num_edge_offset_intervals; d0++) {
            for (int d1 = 0; d1 < num_edge_offset_intervals; d1++) {
              for (int band_num = 0; band_num < max_band; band_num++) {
                const int lut_idx_ext = (band_num << 4) + (d0 << 2) + d1;
                const int offset_idx = ccso_offset_to_idx(
                    cm->ccso_info.scale_idx[plane],
                    cm->ccso_info.filter_offset[plane][lut_idx_ext]);
                if (offset_idx >= 0) write_ccso_offset_idx(wb, offset_idx);
              }
            }
          }
        }
      }
    }
  }
}

static AVM_INLINE void write_delta_q(struct avm_write_bit_buffer *wb,
                                     int delta_q) {
  if (delta_q != 0) {
    avm_wb_write_bit(wb, 1);
    avm_wb_write_inv_signed_literal(wb, delta_q, 6);
  } else {
    avm_wb_write_bit(wb, 0);
  }
}

static AVM_INLINE void encode_quantization(
    const CommonQuantParams *const quant_params, int num_planes,
    const SequenceHeader *seq_params, struct avm_write_bit_buffer *wb) {
  const avm_bit_depth_t bit_depth = seq_params->bit_depth;
  bool separate_uv_delta_q = seq_params->separate_uv_delta_q;
  avm_wb_write_literal(
      wb, quant_params->base_qindex,
      bit_depth == AVM_BITS_8 ? QINDEX_BITS_UNEXT : QINDEX_BITS);

  if (seq_params->y_dc_delta_q_enabled)
    write_delta_q(wb, quant_params->y_dc_delta_q);
  else
    assert(quant_params->y_dc_delta_q == 0);
  if (num_planes > 1 && (seq_params->uv_dc_delta_q_enabled ||
                         seq_params->uv_ac_delta_q_enabled)) {
    int diff_uv_delta =
        (quant_params->u_dc_delta_q != quant_params->v_dc_delta_q) ||
        (quant_params->u_ac_delta_q != quant_params->v_ac_delta_q);
    if (separate_uv_delta_q) avm_wb_write_bit(wb, diff_uv_delta);
    if (!seq_params->equal_ac_dc_q) {
      if (seq_params->uv_dc_delta_q_enabled)
        write_delta_q(wb, quant_params->u_dc_delta_q);
      else
        assert(quant_params->u_dc_delta_q == 0);
    } else {
      assert(quant_params->u_dc_delta_q == quant_params->u_ac_delta_q);
    }
    if (seq_params->uv_ac_delta_q_enabled)
      write_delta_q(wb, quant_params->u_ac_delta_q);
    else
      assert(quant_params->u_ac_delta_q == 0);
    if (seq_params->equal_ac_dc_q)
      assert(quant_params->u_dc_delta_q == quant_params->u_ac_delta_q);
    if (diff_uv_delta) {
      if (!seq_params->equal_ac_dc_q) {
        if (seq_params->uv_dc_delta_q_enabled)
          write_delta_q(wb, quant_params->v_dc_delta_q);
        else
          assert(quant_params->v_dc_delta_q == 0);
      } else {
        assert(quant_params->v_dc_delta_q == quant_params->v_ac_delta_q);
      }
      if (seq_params->uv_ac_delta_q_enabled)
        write_delta_q(wb, quant_params->v_ac_delta_q);
      else
        assert(quant_params->v_ac_delta_q == 0);
      if (seq_params->equal_ac_dc_q)
        assert(quant_params->v_dc_delta_q == quant_params->v_ac_delta_q);
    }
  } else {
    assert(quant_params->u_dc_delta_q == 0);
    assert(quant_params->v_dc_delta_q == 0);
    assert(quant_params->u_ac_delta_q == 0);
    assert(quant_params->v_ac_delta_q == 0);
  }
}

static AVM_INLINE void encode_qm_params(AV2_COMMON *cm,
                                        struct avm_write_bit_buffer *wb) {
  const CommonQuantParams *quant_params = &cm->quant_params;
  avm_wb_write_bit(wb, quant_params->using_qmatrix);
  if (quant_params->using_qmatrix) {
    if (cm->seg.enabled) {
      avm_wb_write_literal(wb, quant_params->pic_qm_num - 1, 2);
    } else if (quant_params->pic_qm_num > 1) {
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "The frame does not use segmentation but uses "
                         "per-segment quantizer matrices");
    }
#if CONFIG_QM_DEBUG
    printf("[ENC-FRM] pic_qm_num: %d\n", quant_params->pic_qm_num);
#endif
    const int num_planes = av2_num_planes(cm);
    bool separate_uv_delta_q = cm->seq_params.separate_uv_delta_q;
    for (uint8_t i = 0; i < quant_params->pic_qm_num; i++) {
      avm_wb_write_literal(wb, quant_params->qm_y[i], QM_LEVEL_BITS);
      if (num_planes > 1) {
        const int qm_uv_same_as_y =
            (quant_params->qm_y[i] == quant_params->qm_u[i] &&
             quant_params->qm_u[i] == quant_params->qm_v[i]);
        avm_wb_write_bit(wb, qm_uv_same_as_y);
#if CONFIG_QM_DEBUG
        printf("[ENC-FRM] qm_uv_same_as_y: %d\n", qm_uv_same_as_y);
#endif
        if (!qm_uv_same_as_y) {
          avm_wb_write_literal(wb, quant_params->qm_u[i], QM_LEVEL_BITS);
          if (!separate_uv_delta_q) {
            assert(quant_params->qm_u[i] == quant_params->qm_v[i]);
          } else {
            avm_wb_write_literal(wb, quant_params->qm_v[i], QM_LEVEL_BITS);
          }
        }
      }
#if CONFIG_QM_DEBUG
      if (num_planes > 1) {
        printf("[ENC-FRM] qm_y/u/v[%d]: %d/%d/%d\n", i, quant_params->qm_y[i],
               quant_params->qm_u[i],
               separate_uv_delta_q ? quant_params->qm_v[i]
                                   : quant_params->qm_u[i]);
      } else {
        printf("[ENC-FRM] qm_y[%d]: %d\n", i, quant_params->qm_y[i]);
      }
#endif
    }
  }
}

static AVM_INLINE void encode_bru_active_info(AV2_COMP *cpi,
                                              struct avm_write_bit_buffer *wb) {
  AV2_COMMON *cm = &cpi->common;

  if (cm->current_frame.frame_type != INTER_FRAME) {
    return;
  }
  if (cm->bru.frame_inactive_flag || cm->bridge_frame_info.is_bridge_frame) {
    cm->features.disable_cdf_update = 1;
  }
  if (cm->bridge_frame_info.is_bridge_frame) {
    return;
  }
  if (cm->seq_params.enable_bru) {
    avm_wb_write_bit(wb, cm->bru.enabled);

    if (cm->bru.enabled) {
      avm_wb_write_literal(
          wb, cm->bru.update_ref_idx,
          // Note that num_total_refs may not include
          //  restricted references  at the encoder side,
          avm_ceil_log2(
              cm->ref_frames_info.num_valid_refs_with_restricted_ref));
      avm_wb_write_bit(wb, cm->bru.frame_inactive_flag);
      if (!cm->immediate_output_picture) {
        avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                           "Invalid immediate_output_picture: BRU frame must "
                           "be immediate_output_picture");
      }
    }
  }
  return;
}

static void write_seg_syntax_info(
    const struct SegmentationInfoSyntax *seg_params,
    struct avm_write_bit_buffer *wb) {
  avm_wb_write_bit(wb, seg_params->allow_seg_info_change);
  const int max_seg_num =
      seg_params->enable_ext_seg ? MAX_SEGMENTS : MAX_SEGMENTS_8;

  // Write the seg feature data
  for (int i = 0; i < max_seg_num; i++) {
    for (int j = 0; j < SEG_LVL_MAX; j++) {
      // int active = segfeature_active(seg_params, i, j);
      int feature_enabled = (seg_params->feature_mask[i] & (1 << j));
      avm_wb_write_bit(wb, feature_enabled);
      if (feature_enabled) {
        const int data_max = av2_seg_feature_data_max(j);
        const int data_min = -data_max;
        const int ubits = get_unsigned_bits(data_max);
        // const int data = clamp(get_segdata(seg_params, i, j), data_min,
        // data_max);
        int seg_data = seg_params->feature_data[i][j];
        const int data = clamp(seg_data, data_min, data_max);
        if (av2_is_segfeature_signed(j)) {
          avm_wb_write_inv_signed_literal(wb, data, ubits);
        } else {
          avm_wb_write_literal(wb, data, ubits);
        }
      }
    }
  }
}

static void write_seg_syntax_info_from_segmentation(
    const struct segmentation *seg, struct avm_write_bit_buffer *wb) {
  const int max_seg_num = seg->enable_ext_seg ? MAX_SEGMENTS : MAX_SEGMENTS_8;
  for (int i = 0; i < max_seg_num; i++) {
    for (int j = 0; j < SEG_LVL_MAX; j++) {
      const int active = segfeature_active(seg, i, j);
      avm_wb_write_bit(wb, active);

      if (active) {
        const int data_max = av2_seg_feature_data_max(j);
        const int data_min = -data_max;
        const int ubits = get_unsigned_bits(data_max);
        const int data = clamp(get_segdata(seg, i, j), data_min, data_max);

        if (av2_is_segfeature_signed(j)) {
          avm_wb_write_inv_signed_literal(wb, data, ubits);
        } else {
          avm_wb_write_literal(wb, data, ubits);
        }
      }
    }
  }
}

static AVM_INLINE void encode_segmentation(AV2_COMMON *cm,
                                           struct avm_write_bit_buffer *wb) {
  struct segmentation *seg = &cm->seg;
  avm_wb_write_bit(wb, seg->enabled);
  if (!seg->enabled) {
    return;
  }

  const SegmentationInfoSyntax *seg_params = find_effective_seg_params(cm);
  int reuse = 0;
  if (seg_params && is_frame_seg_config_reuse_eligible(seg_params, seg)) {
    if (seg_params->allow_seg_info_change) {
      reuse = av2_check_seg_equivalence(seg_params, seg);
      avm_wb_write_bit(wb, reuse);
    } else {
      reuse = 1;
    }
  }

  if (!reuse) {
    write_seg_syntax_info_from_segmentation(seg, wb);
  }

  if (cm->features.derived_primary_ref_frame == PRIMARY_REF_NONE) {
    assert(seg->update_map == 1);
    seg->temporal_update = 0;
    assert(seg->update_data == 1);
  } else {
    avm_wb_write_bit(wb, seg->update_map);
    if (seg->update_map) {
      if (cm->current_frame.frame_type != S_FRAME)
        avm_wb_write_bit(wb, seg->temporal_update);
      int num_ref_frames_available = 0;
      for (int ref_idx = 0; ref_idx < cm->seq_params.ref_frames; ref_idx++) {
        if (cm->ref_frame_map[ref_idx] != NULL)
          num_ref_frames_available +=
              !cm->ref_frame_map[ref_idx]->is_restricted;
      }
      if (num_ref_frames_available == 0) assert(seg->temporal_update == 0);
    }
    seg->update_data = reuse ? 0 : 1;
  }
}

static AVM_INLINE void write_frame_interp_filter(
    InterpFilter filter, struct avm_write_bit_buffer *wb) {
  avm_wb_write_bit(wb, filter == SWITCHABLE);
  if (filter != SWITCHABLE)
    avm_wb_write_literal(wb, filter, LOG_SWITCHABLE_FILTERS);
}

static AVM_INLINE void write_tile_params(
    const CommonTileParams *const tiles, struct avm_write_bit_buffer *wb,
    struct avm_internal_error_info *error_info) {
  avm_wb_write_bit(wb, tiles->uniform_spacing);

  if (tiles->uniform_spacing) {
    int ones = tiles->log2_cols - tiles->min_log2_cols;
    while (ones--) {
      avm_wb_write_bit(wb, 1);
    }
    if (tiles->log2_cols < tiles->max_log2_cols) {
      avm_wb_write_bit(wb, 0);
    }

    // rows
    ones = tiles->log2_rows - tiles->min_log2_rows;
    while (ones--) {
      avm_wb_write_bit(wb, 1);
    }
    if (tiles->log2_rows < tiles->max_log2_rows) {
      avm_wb_write_bit(wb, 0);
    }
  } else {
    int size_sb, i;

    // Explicit tiles with configurable tile widths and heights
    // columns
    int width_sb = tiles->sb_cols;
    for (i = 0; i < tiles->cols; i++) {
      size_sb = tiles->col_start_sb[i + 1] - tiles->col_start_sb[i];
      const int n = AVMMIN(width_sb, tiles->max_width_sb);
      if (size_sb < 1 || size_sb > n) {
        avm_internal_error(error_info, AVM_CODEC_ERROR,
                           "Invalid width_in_sbs_minus_1");
      }
      wb_write_uniform(wb, n, size_sb - 1);
      width_sb -= size_sb;
    }
    assert(width_sb == 0);

    // rows
    int height_sb = tiles->sb_rows;
    for (i = 0; i < tiles->rows; i++) {
      size_sb = tiles->row_start_sb[i + 1] - tiles->row_start_sb[i];
      const int n = AVMMIN(height_sb, tiles->max_height_sb);
      if (size_sb < 1 || size_sb > n) {
        avm_internal_error(error_info, AVM_CODEC_ERROR,
                           "Invalid height_in_sbs_minus_1");
      }
      wb_write_uniform(wb, n, size_sb - 1);
      height_sb -= size_sb;
    }
    assert(height_sb == 0);
  }
}

static int check_tile_equivalence(const TileInfoSyntax *const tile_params,
                                  const CommonTileParams *const tiles) {
  if (tile_params->tile_info.uniform_spacing != tiles->uniform_spacing)
    return 0;
  if (tile_params->tile_info.uniform_spacing) {
    if (tile_params->tile_info.log2_cols != tiles->log2_cols ||
        tile_params->tile_info.log2_rows != tiles->log2_rows)
      return 0;
  } else {
    for (int i = 0; i < tiles->cols; i++) {
      if (tile_params->tile_info.col_start_sb[i + 1] -
              tile_params->tile_info.col_start_sb[i] !=
          tiles->col_start_sb[i + 1] - tiles->col_start_sb[i])
        return 0;
    }
    for (int i = 0; i < tiles->rows; i++) {
      if (tile_params->tile_info.row_start_sb[i + 1] -
              tile_params->tile_info.row_start_sb[i] !=
          tiles->row_start_sb[i + 1] - tiles->row_start_sb[i])
        return 0;
    }
  }
  return 1;
}

static AVM_INLINE void write_tile_info(AV2_COMMON *const cm,
                                       struct avm_write_bit_buffer *saved_wb,
                                       struct avm_write_bit_buffer *wb) {
  if (cm->bridge_frame_info.is_bridge_frame) {
    return;
  }
  const TileInfoSyntax *const tile_params = find_effective_tile_params(cm);
  int reuse = 0;
  if (tile_params &&
      is_frame_tile_config_reuse_eligible(tile_params, &cm->tiles)) {
    if (tile_params->allow_tile_info_change) {
      reuse = check_tile_equivalence(tile_params, &cm->tiles);
      avm_wb_write_bit(wb, reuse);
    } else {
      reuse = 1;
    }
    assert(IMPLIES(reuse, check_tile_equivalence(tile_params, &cm->tiles)));
  }
  if (!reuse) write_tile_params(&cm->tiles, wb, &cm->error);
  *saved_wb = *wb;
  if (cm->tiles.rows * cm->tiles.cols > 1 &&
      cm->features.tip_frame_mode != TIP_FRAME_AS_OUTPUT) {
    if (!cm->seq_params.enable_avg_cdf || !cm->seq_params.avg_cdf_type) {
      // tile id used for cdf update
      avm_wb_write_literal(wb, 0, cm->tiles.log2_cols + cm->tiles.log2_rows);
    }
    // Number of bytes in tile size - 1
    avm_wb_write_literal(wb, 3, 2);
  }
}

// Stores the location and size of a tile's data in the bitstream.  Used for
// later identifying identical tiles
typedef struct TileBufferEnc {
  uint8_t *data;
  size_t size;
} TileBufferEnc;

static void check_lcr_frame_size_conformance_enc(const AV2_COMMON *cm,
                                                 int width, int height) {
  int max_w, max_h, layer_id;
  if (check_lcr_frame_size_conformance(cm, width, height, &max_w, &max_h,
                                       &layer_id)) {
    assert(0 && "Frame dimensions exceed LCR max expected dimensions");
  }
  (void)width;
  (void)height;
}

static AVM_INLINE void write_frame_size(const AV2_COMMON *cm,
                                        int frame_size_override,
                                        struct avm_write_bit_buffer *wb) {
  const int coded_width = cm->width - 1;
  const int coded_height = cm->height - 1;
  const SequenceHeader *seq_params = &cm->seq_params;
  int num_bits_width = seq_params->num_bits_width;
  int num_bits_height = seq_params->num_bits_height;
  if (cm->bridge_frame_info.is_bridge_frame) {
    avm_wb_write_literal(wb, cm->bridge_frame_info.bridge_frame_max_width - 1,
                         num_bits_width);
    avm_wb_write_literal(wb, cm->bridge_frame_info.bridge_frame_max_height - 1,
                         num_bits_height);
    return;
  }

  if (frame_size_override) {
    avm_wb_write_literal(wb, coded_width, num_bits_width);
    avm_wb_write_literal(wb, coded_height, num_bits_height);
  }
  check_lcr_frame_size_conformance_enc(cm, cm->width, cm->height);
}

static AVM_INLINE void write_frame_size_with_refs(
    const AV2_COMMON *const cm, const int explicit_ref_frame_map,
    struct avm_write_bit_buffer *wb) {
  int found = 0;
  const int num_refs = explicit_ref_frame_map
                           ? cm->ref_frames_info.num_total_refs
                           : cm->ref_frames_info.num_total_refs_res_indep;
  MV_REFERENCE_FRAME ref_frame;
  for (ref_frame = 0; ref_frame < num_refs; ++ref_frame) {
    const YV12_BUFFER_CONFIG *cfg =
        explicit_ref_frame_map
            ? get_ref_frame_yv12_buf(cm, ref_frame)
            : get_ref_frame_yv12_buf_res_indep(cm, ref_frame);

    if (cfg != NULL) {
      found =
          cm->width == cfg->y_crop_width && cm->height == cfg->y_crop_height;
      found &= cm->render_width == cfg->render_width &&
               cm->render_height == cfg->render_height;
    }
    const RefCntBuffer *const ref_buf =
        explicit_ref_frame_map ? get_ref_frame_buf(cm, ref_frame)
                               : get_ref_frame_buf_res_indep(cm, ref_frame);
    if (ref_buf == NULL || ref_buf->is_restricted) found = 0;
    avm_wb_write_bit(wb, found);
    if (found) {
      break;
    }
  }

  if (!found) {
    int frame_size_override = 1;  // Always equal to 1 in this function
    write_frame_size(cm, frame_size_override, wb);
  }
  check_lcr_frame_size_conformance_enc(cm, cm->width, cm->height);
}

static AVM_INLINE void write_profile(BITSTREAM_PROFILE profile,
                                     struct avm_write_bit_buffer *wb) {
  assert(profile >= 0 && profile < MAX_PROFILES &&
         !(profile >= RESERVED_PROFILES_START && profile < CONFIGURABLE));
  avm_wb_write_literal(wb, profile, PROFILE_BITS);
}

// Write sequence chroma format idc to the bitstream.
static AVM_INLINE void write_seq_chroma_format(
    const SequenceHeader *const seq_params, struct avm_write_bit_buffer *wb) {
  uint32_t seq_chroma_format_idc = CHROMA_FORMAT_420;
  avm_codec_err_t err = av2_get_chroma_format_idc(
      seq_params->subsampling_x, seq_params->subsampling_y,
      seq_params->monochrome, &seq_chroma_format_idc);
  assert(err == AVM_CODEC_OK);
  (void)err;
  avm_wb_write_uvlc(wb, seq_chroma_format_idc);
}

int av2_get_index_from_bitdepth(int bit_depth) {
  int bitdepth_lut_idx = -1;
  switch (bit_depth) {
    case AVM_BITS_10: bitdepth_lut_idx = AVM_BITDEPTH_0; break;
    case AVM_BITS_8: bitdepth_lut_idx = AVM_BITDEPTH_1; break;
    case AVM_BITS_12: bitdepth_lut_idx = AVM_BITDEPTH_2; break;
    default: break;
  }
  return bitdepth_lut_idx;
}

static AVM_INLINE void write_bitdepth(const SequenceHeader *const seq_params,
                                      struct avm_write_bit_buffer *wb) {
  const int bitdepth_lut_idx =
      av2_get_index_from_bitdepth(seq_params->bit_depth);
  assert(bitdepth_lut_idx >= 0);
  avm_wb_write_uvlc(wb, bitdepth_lut_idx);
}

// This function writes the conformance window parameters
void av2_write_conformance_window(const SequenceHeader *seq_params,
                                  struct avm_write_bit_buffer *wb) {
  const struct CropWindow *conf = &seq_params->conf;

  avm_wb_write_bit(wb, conf->conf_win_enabled_flag);
  if (conf->conf_win_enabled_flag) {
    avm_wb_write_uvlc(wb, conf->conf_win_left_offset);
    avm_wb_write_uvlc(wb, conf->conf_win_right_offset);
    avm_wb_write_uvlc(wb, conf->conf_win_top_offset);
    avm_wb_write_uvlc(wb, conf->conf_win_bottom_offset);
  }
}

static AVM_INLINE void write_chroma_format_bitdepth(
    const SequenceHeader *const seq_params, struct avm_write_bit_buffer *wb) {
  write_seq_chroma_format(seq_params, wb);
  write_bitdepth(seq_params, wb);
}

void av2_write_timing_info_header(const avm_timing_info_t *const timing_info,
                                  struct avm_write_bit_buffer *wb) {
  avm_wb_write_unsigned_literal(wb, timing_info->num_units_in_display_tick, 32);
  avm_wb_write_unsigned_literal(wb, timing_info->time_scale, 32);
  avm_wb_write_bit(wb, timing_info->equal_elemental_interval);
  if (timing_info->equal_elemental_interval) {
    avm_wb_write_uvlc(wb, timing_info->num_ticks_per_elemental_duration - 1);
  }
}

static AVM_INLINE void write_sequence_tile_config(
    const SequenceHeader *const seq_params, struct avm_write_bit_buffer *wb,
    struct avm_internal_error_info *error_info) {
  avm_wb_write_bit(wb, seq_params->seq_tile_info_present_flag);
  if (seq_params->seq_tile_info_present_flag) {
    avm_wb_write_bit(wb, seq_params->tile_params.allow_tile_info_change);
    write_tile_params(&seq_params->tile_params.tile_info, wb, error_info);
  }
}

static AVM_INLINE void encode_film_grain(const AV2_COMP *const cpi,
                                         struct avm_write_bit_buffer *wb) {
  const AV2_COMMON *const cm = &cpi->common;
  const avm_film_grain_t *const pars = &cm->cur_frame->film_grain_params;
  if (cm->seq_params.single_picture_header_flag) {
    assert(pars->apply_grain);
  } else {
    avm_wb_write_bit(wb, pars->apply_grain);
  }
  if (pars->apply_grain) {
    avm_wb_write_literal(wb, cm->fgm_id, FGM_ID_BITS);
    avm_wb_write_literal(wb, pars->random_seed, 16);
  }
}

static AVM_INLINE void write_sb_size(const SequenceHeader *const seq_params,
                                     struct avm_write_bit_buffer *wb) {
  (void)seq_params;
  (void)wb;
  assert(seq_params->mib_size == mi_size_wide[seq_params->sb_size]);
  assert(seq_params->mib_size == 1 << seq_params->mib_size_log2);

  assert(seq_params->sb_size == BLOCK_256X256 ||
         seq_params->sb_size == BLOCK_128X128 ||
         seq_params->sb_size == BLOCK_64X64);
  const bool is_256 = seq_params->sb_size == BLOCK_256X256;
  avm_wb_write_bit(wb, is_256);
  if (is_256) {
    return;
  }
  avm_wb_write_bit(wb, seq_params->sb_size == BLOCK_128X128);
}
void write_sequence_partition_group_tool_flags(
    const SequenceHeader *const seq_params, struct avm_write_bit_buffer *wb) {
  write_sb_size(seq_params, wb);
  if (!seq_params->monochrome) avm_wb_write_bit(wb, seq_params->enable_sdp);
  if (seq_params->enable_sdp) {
    if (seq_params->single_picture_header_flag) {
      assert(!seq_params->enable_extended_sdp);
    } else {
      avm_wb_write_bit(wb, seq_params->enable_extended_sdp);
    }
  }
  avm_wb_write_bit(wb, seq_params->enable_ext_partitions);
  if (seq_params->enable_ext_partitions)
    avm_wb_write_bit(wb, seq_params->enable_uneven_4way_partitions);
  avm_wb_write_bit(wb, seq_params->max_pb_aspect_ratio_log2_m1 < 2);
  if (seq_params->max_pb_aspect_ratio_log2_m1 < 2) {
    avm_wb_write_bit(wb, seq_params->max_pb_aspect_ratio_log2_m1);
  }
}

void write_sequence_intra_group_tool_flags(
    const SequenceHeader *const seq_params, struct avm_write_bit_buffer *wb) {
  avm_wb_write_bit(wb, seq_params->enable_intra_dip);
  avm_wb_write_bit(wb, seq_params->enable_intra_edge_filter);
  avm_wb_write_bit(wb, seq_params->enable_mrls);
  avm_wb_write_bit(wb, seq_params->enable_cfl_intra);
  if (!seq_params->monochrome)
    avm_wb_write_literal(wb, seq_params->cfl_ds_filter_index, 2);
  avm_wb_write_bit(wb, seq_params->enable_mhccp);
  avm_wb_write_bit(wb, seq_params->enable_ibp);
}
void write_sequence_inter_group_tool_flags(
    const SequenceHeader *const seq_params, struct avm_write_bit_buffer *wb) {
  if (!seq_params->single_picture_header_flag) {
    // Encode allowed motion modes
    // Skip SIMPLE_TRANSLATION, as that is always enabled
    int seq_enabled_motion_modes = seq_params->seq_enabled_motion_modes;
    assert((seq_enabled_motion_modes & (1 << SIMPLE_TRANSLATION)) != 0);
    uint8_t motion_mode_enabled = 0;
    uint8_t warp_delta_enabled = 0;
    for (int motion_mode = INTERINTRA; motion_mode < MOTION_MODES;
         motion_mode++) {
      int enabled =
          (seq_enabled_motion_modes & (1 << motion_mode)) != 0 ? 1 : 0;
      avm_wb_write_bit(wb, enabled);
      motion_mode_enabled |= enabled;
      if (motion_mode == WARP_DELTA && enabled) {
        warp_delta_enabled = 1;
      }
    }

    if (motion_mode_enabled) {
      avm_wb_write_bit(wb, seq_params->seq_frame_motion_modes_present_flag);
    }
    assert(IMPLIES(!motion_mode_enabled,
                   !seq_params->seq_frame_motion_modes_present_flag));
    if (warp_delta_enabled) {
      avm_wb_write_bit(wb, seq_params->enable_six_param_warp_delta);
    }
    assert(
        IMPLIES(!warp_delta_enabled, !seq_params->enable_six_param_warp_delta));
    avm_wb_write_bit(wb, seq_params->enable_masked_compound);
    avm_wb_write_bit(wb, seq_params->order_hint_info.enable_ref_frame_mvs);
    if (seq_params->order_hint_info.enable_ref_frame_mvs) {
      assert(seq_params->order_hint_info.reduced_ref_frame_mvs_mode >= 0 &&
             seq_params->order_hint_info.reduced_ref_frame_mvs_mode <= 1);
      avm_wb_write_bit(wb,
                       seq_params->order_hint_info.reduced_ref_frame_mvs_mode);
    }

    avm_wb_write_literal(
        wb, seq_params->order_hint_info.order_hint_bits_minus_1, 4);
  }

  avm_wb_write_bit(wb, seq_params->enable_refmvbank);

  const int is_drl_reorder_disable =
      (seq_params->enable_drl_reorder == DRL_REORDER_DISABLED);
  avm_wb_write_bit(wb, is_drl_reorder_disable);
  if (!is_drl_reorder_disable) {
    avm_wb_write_bit(wb,
                     seq_params->enable_drl_reorder == DRL_REORDER_CONSTRAINT);
  }

  if (seq_params->single_picture_header_flag) {
    assert(!seq_params->enable_explicit_ref_frame_map);
    assert(seq_params->ref_frames == 2);
    assert(seq_params->number_of_bits_for_lt_frame_id == 0);
    assert(seq_params->def_max_drl_bits == MIN_MAX_DRL_BITS);
    assert(!seq_params->allow_frame_max_drl_bits);
  } else {
    avm_wb_write_bit(wb, seq_params->enable_explicit_ref_frame_map);

    const int signal_dpb_explicit =
        seq_params->ref_frames != 8;  // DPB size 8 is the default value
    avm_wb_write_bit(wb, signal_dpb_explicit);
    if (signal_dpb_explicit) {
      avm_wb_write_literal(wb, seq_params->ref_frames - 1, 4);
    }
    avm_wb_write_literal(wb, seq_params->number_of_bits_for_lt_frame_id, 3);
    avm_wb_write_primitive_quniform(
        wb, MAX_MAX_DRL_BITS - MIN_MAX_DRL_BITS + 1,
        seq_params->def_max_drl_bits - MIN_MAX_DRL_BITS);
    avm_wb_write_bit(wb, seq_params->allow_frame_max_drl_bits);
  }
  avm_wb_write_primitive_quniform(
      wb, MAX_MAX_IBC_DRL_BITS - MIN_MAX_IBC_DRL_BITS + 1,
      seq_params->def_max_bvp_drl_bits - MIN_MAX_IBC_DRL_BITS);
  avm_wb_write_bit(wb, seq_params->allow_frame_max_bvp_drl_bits);

  if (seq_params->single_picture_header_flag) {
    assert(seq_params->num_same_ref_compound == 0);
    assert(seq_params->enable_tip == 0);
  } else {
    avm_wb_write_literal(wb, seq_params->num_same_ref_compound, 2);
    avm_wb_write_bit(wb, seq_params->enable_tip != 0);
  }
  if (seq_params->enable_tip) {
    avm_wb_write_bit(wb, seq_params->enable_tip != 1);
  }
  if (seq_params->enable_tip) {
    avm_wb_write_bit(wb, seq_params->enable_tip_hole_fill);
  }
  if (seq_params->single_picture_header_flag) {
    assert(!seq_params->enable_mv_traj);
  } else {
    avm_wb_write_bit(wb, seq_params->enable_mv_traj);
  }
  avm_wb_write_bit(wb, seq_params->enable_bawp);
  if (seq_params->single_picture_header_flag) {
    assert(!seq_params->enable_cwp);
    assert(!seq_params->enable_imp_msk_bld);
  } else {
    avm_wb_write_bit(wb, seq_params->enable_cwp);
    avm_wb_write_bit(wb, seq_params->enable_imp_msk_bld);
  }
  if (seq_params->single_picture_header_flag) {
    assert(!seq_params->enable_lf_sub_pu);
  } else {
    avm_wb_write_bit(wb, seq_params->enable_lf_sub_pu);
  }
  if (seq_params->enable_tip == 1 && seq_params->enable_lf_sub_pu) {
    avm_wb_write_bit(wb, seq_params->enable_tip_explicit_qp);
  }
  if (seq_params->single_picture_header_flag) {
    assert(seq_params->enable_opfl_refine == AVM_OPFL_REFINE_NONE);
    assert(!seq_params->enable_refinemv);
  } else {
    avm_wb_write_literal(wb, seq_params->enable_opfl_refine, 2);
    avm_wb_write_bit(wb, seq_params->enable_refinemv);
  }
  if (seq_params->enable_tip != 0 &&
      (seq_params->enable_opfl_refine != 0 || seq_params->enable_refinemv)) {
    avm_wb_write_bit(wb, seq_params->enable_tip_refinemv);
  }

  if (seq_params->single_picture_header_flag) {
    assert(seq_params->enable_bru == 0);
    assert(!seq_params->enable_adaptive_mvd);
    assert(!seq_params->enable_mvd_sign_derive);
    assert(!seq_params->enable_flex_mvres);
  } else {
    avm_wb_write_bit(wb, seq_params->enable_bru > 0);
    avm_wb_write_bit(wb, seq_params->enable_adaptive_mvd);
    avm_wb_write_bit(wb, seq_params->enable_mvd_sign_derive);
    avm_wb_write_bit(wb, seq_params->enable_flex_mvres);
  }

  if (seq_params->single_picture_header_flag) {
    assert(seq_params->enable_global_motion == 0);
  } else {
    avm_wb_write_bit(wb, seq_params->enable_global_motion);
  }

  if (seq_params->single_picture_header_flag) {
    assert(!seq_params->enable_short_refresh_frame_flags);
  } else {
    avm_wb_write_bit(wb, seq_params->enable_short_refresh_frame_flags);
  }
}

void write_sequence_scc_group_tool_flags(const SequenceHeader *const seq_params,
                                         struct avm_write_bit_buffer *wb) {
  if (!seq_params->single_picture_header_flag) {
    if (seq_params->force_screen_content_tools == 2) {
      avm_wb_write_bit(wb, 1);
    } else {
      avm_wb_write_bit(wb, 0);
      avm_wb_write_bit(wb, seq_params->force_screen_content_tools);
    }
    if (seq_params->force_screen_content_tools > 0) {
      if (seq_params->force_integer_mv == 2) {
        avm_wb_write_bit(wb, 1);
      } else {
        avm_wb_write_bit(wb, 0);
        avm_wb_write_bit(wb, seq_params->force_integer_mv);
      }
    } else {
      assert(seq_params->force_integer_mv == 2);
    }
  }
}

void write_sequence_filter_group_tool_flags(
    const SequenceHeader *const seq_params, struct avm_write_bit_buffer *wb) {
  avm_wb_write_bit(wb, seq_params->disable_loopfilters_across_tiles);
  avm_wb_write_bit(wb, seq_params->enable_cdef);
  avm_wb_write_bit(wb, seq_params->enable_gdf);
  if (seq_params->enable_gdf && seq_params->sb_size != BLOCK_256X256 &&
      seq_params->sb_size != BLOCK_128X128) {
    avm_wb_write_bit(wb, seq_params->gdf_unit_matches_sb_size);
  }
  avm_wb_write_bit(wb, seq_params->enable_restoration);
  if (seq_params->enable_restoration) {
    for (int i = 1; i < RESTORE_SWITCHABLE_TYPES; ++i) {
      avm_wb_write_bit(wb, (seq_params->lr_tools_disable_mask[0] >> i) & 1);
    }
    const int uv_neq_y =
        (seq_params->lr_tools_disable_mask[1] !=
         (seq_params->lr_tools_disable_mask[0] | DEF_UV_LR_TOOLS_DISABLE_MASK));
    avm_wb_write_bit(wb, uv_neq_y);
    if (uv_neq_y) {
      for (int i = 1; i < RESTORE_SWITCHABLE_TYPES; ++i) {
        if (DEF_UV_LR_TOOLS_DISABLE_MASK & (1 << i)) continue;
        avm_wb_write_bit(wb, (seq_params->lr_tools_disable_mask[1] >> i) & 1);
      }
    }
  }

  avm_wb_write_bit(wb, seq_params->enable_ccso);
  if (seq_params->enable_ccso) {
    avm_wb_write_bit(wb, seq_params->ccso_unit_matches_sb_size);
  }

  if (seq_params->single_picture_header_flag) {
    assert(seq_params->enable_cdef_on_skip_txfm == CDEF_ON_SKIP_TXFM_ADAPTIVE);
  } else {
    const int is_cdef_on_skip_txfm_always_on =
        (seq_params->enable_cdef_on_skip_txfm == CDEF_ON_SKIP_TXFM_ALWAYS_ON);
    avm_wb_write_bit(wb, is_cdef_on_skip_txfm_always_on);
    if (!is_cdef_on_skip_txfm_always_on) {
      avm_wb_write_bit(wb, seq_params->enable_cdef_on_skip_txfm ==
                               CDEF_ON_SKIP_TXFM_DISABLED);
    }
  }
  avm_wb_write_literal(wb, seq_params->df_par_bits_minus2, 2);
}

void write_sequence_transform_quant_entropy_group_tool_flags(
    const SequenceHeader *const seq_params, struct avm_write_bit_buffer *wb) {
  avm_wb_write_bit(wb, seq_params->enable_fsc);
  if (!seq_params->enable_fsc) {
    avm_wb_write_bit(wb, seq_params->enable_idtx_intra);
  }
  avm_wb_write_bit(wb, seq_params->enable_ist);
  avm_wb_write_bit(wb, seq_params->enable_inter_ist);
  if (!seq_params->monochrome)
    avm_wb_write_bit(wb, seq_params->enable_chroma_dctonly);
  if (seq_params->single_picture_header_flag) {
    assert(!seq_params->enable_inter_ddt);
  } else {
    avm_wb_write_bit(wb, seq_params->enable_inter_ddt);
  }
  avm_wb_write_bit(wb, seq_params->reduced_tx_part_set);
  if (!seq_params->monochrome) avm_wb_write_bit(wb, seq_params->enable_cctx);
  int enable_tcq = seq_params->enable_tcq;
  avm_wb_write_bit(wb, enable_tcq != 0);
  if (enable_tcq) {
    int choose_tcq_per_frame = enable_tcq - 1;
    if (seq_params->single_picture_header_flag) {
      assert(!choose_tcq_per_frame);
    } else {
      avm_wb_write_literal(wb, choose_tcq_per_frame, 1);
    }
  }
  if (enable_tcq == TCQ_DISABLE || enable_tcq >= TCQ_8ST_FR) {
    // Signal whether parity hiding is used if TCQ is
    // disabled, or enabled/disabled at frame level.
    avm_wb_write_bit(wb, seq_params->enable_parity_hiding);
  }

  if (seq_params->single_picture_header_flag) {
    assert(seq_params->enable_avg_cdf == 1);
    assert(seq_params->avg_cdf_type == 1);
  } else {
    avm_wb_write_bit(wb, seq_params->enable_avg_cdf);
    if (seq_params->enable_avg_cdf) {
      avm_wb_write_bit(wb, seq_params->avg_cdf_type);
    }
  }

  const int is_monochrome = seq_params->monochrome;
  if (!is_monochrome) {
    avm_wb_write_bit(wb, seq_params->separate_uv_delta_q);
  }

  avm_wb_write_bit(wb, seq_params->equal_ac_dc_q);
  if (!seq_params->equal_ac_dc_q) {
    assert(seq_params->base_y_dc_delta_q <= DELTA_DCQUANT_MAX);
    avm_wb_write_unsigned_literal(
        wb, seq_params->base_y_dc_delta_q - DELTA_DCQUANT_MIN,
        DELTA_DCQUANT_BITS);
    avm_wb_write_bit(wb, seq_params->y_dc_delta_q_enabled);
  } else {
    assert(seq_params->base_y_dc_delta_q == 0 &&
           seq_params->y_dc_delta_q_enabled == 0);
  }
  if (!is_monochrome) {
    if (!seq_params->equal_ac_dc_q) {
      assert(seq_params->base_uv_dc_delta_q >= DELTA_DCQUANT_MIN);
      avm_wb_write_unsigned_literal(
          wb, seq_params->base_uv_dc_delta_q - DELTA_DCQUANT_MIN,
          DELTA_DCQUANT_BITS);
      avm_wb_write_bit(wb, seq_params->uv_dc_delta_q_enabled);
    } else {
      assert(seq_params->base_uv_dc_delta_q == seq_params->base_uv_ac_delta_q &&
             seq_params->uv_dc_delta_q_enabled == 0);
    }
    assert(seq_params->base_uv_ac_delta_q >= DELTA_DCQUANT_MIN);
    avm_wb_write_unsigned_literal(
        wb, seq_params->base_uv_ac_delta_q - DELTA_DCQUANT_MIN,
        DELTA_DCQUANT_BITS);
    avm_wb_write_bit(wb, seq_params->uv_ac_delta_q_enabled);
  }
}

void write_sequence_segment_tool_flags(const SequenceHeader *const seq_params,
                                       struct avm_write_bit_buffer *wb) {
  avm_wb_write_bit(wb, seq_params->enable_ext_seg);
  // TODO: The above avm_wb_write_bit(wb, seq_params->enable_ext_seg); seems to
  // be only used for segmentation. Is it necessary anywhere else ? If not it
  // can be moved in if(seg info present flag)
  avm_wb_write_bit(wb, seq_params->seq_seg_info_present_flag);
  if (seq_params->seq_seg_info_present_flag) {
    write_seg_syntax_info(&seq_params->seg_params, wb);
  }
}

static AVM_INLINE void write_sequence_header(
    const SequenceHeader *const seq_params, struct avm_write_bit_buffer *wb,
    struct avm_internal_error_info *error_info) {
  write_sequence_partition_group_tool_flags(seq_params, wb);
  write_sequence_segment_tool_flags(seq_params, wb);
  write_sequence_intra_group_tool_flags(seq_params, wb);
  write_sequence_inter_group_tool_flags(seq_params, wb);
  write_sequence_scc_group_tool_flags(seq_params, wb);
  write_sequence_transform_quant_entropy_group_tool_flags(seq_params, wb);
  write_sequence_filter_group_tool_flags(seq_params, wb);
  write_sequence_tile_config(seq_params, wb, error_info);
}

static void write_frame_max_drl_bits(AV2_COMMON *const cm,
                                     struct avm_write_bit_buffer *wb) {
  FeatureFlags *const features = &cm->features;
  const SequenceHeader *const seq_params = &cm->seq_params;
  if (seq_params->allow_frame_max_drl_bits) {
    avm_wb_write_primitive_ref_quniform(
        wb, MAX_MAX_DRL_BITS - MIN_MAX_DRL_BITS + 1,
        seq_params->def_max_drl_bits - MIN_MAX_DRL_BITS,
        features->max_drl_bits - MIN_MAX_DRL_BITS);
  } else {
    assert(features->max_drl_bits == seq_params->def_max_drl_bits);
  }
}

static void write_frame_max_bvp_drl_bits(AV2_COMMON *const cm,
                                         struct avm_write_bit_buffer *wb) {
  FeatureFlags *const features = &cm->features;
  const SequenceHeader *const seq_params = &cm->seq_params;
  if (seq_params->allow_frame_max_bvp_drl_bits) {
    avm_wb_write_primitive_ref_quniform(
        wb, MAX_MAX_IBC_DRL_BITS - MIN_MAX_IBC_DRL_BITS + 1,
        seq_params->def_max_bvp_drl_bits - MIN_MAX_IBC_DRL_BITS,
        features->max_bvp_drl_bits - MIN_MAX_IBC_DRL_BITS);
  } else {
    assert(features->max_bvp_drl_bits == seq_params->def_max_bvp_drl_bits);
  }
}

static AVM_INLINE void write_multi_frame_header(
    const MultiFrameHeader *const mfh_param, struct avm_write_bit_buffer *wb) {
  avm_wb_write_uvlc(wb, mfh_param->mfh_seq_header_id);
  assert(mfh_param->mfh_id >= 1);
  avm_wb_write_uvlc(wb, mfh_param->mfh_id - 1);
  avm_wb_write_bit(wb, mfh_param->mfh_frame_size_present_flag);
  if (mfh_param->mfh_frame_size_present_flag) {
    const int coded_width = mfh_param->mfh_frame_width;
    const int coded_height = mfh_param->mfh_frame_height;
    avm_wb_write_literal(wb, mfh_param->mfh_frame_width_bits_minus1, 4);
    avm_wb_write_literal(wb, mfh_param->mfh_frame_height_bits_minus1, 4);
    avm_wb_write_literal(wb, coded_width - 1,
                         mfh_param->mfh_frame_width_bits_minus1 + 1);
    avm_wb_write_literal(wb, coded_height - 1,
                         mfh_param->mfh_frame_height_bits_minus1 + 1);
  }

  avm_wb_write_bit(wb, mfh_param->mfh_deblocking_filter_update_flag);
  if (mfh_param->mfh_deblocking_filter_update_flag) {
    for (int i = 0; i < 4; i++) {
      avm_wb_write_bit(wb, mfh_param->mfh_apply_deblocking_filter[i]);
    }
  }

  avm_wb_write_bit(wb, mfh_param->mfh_seg_info_present_flag);
  if (mfh_param->mfh_seg_info_present_flag) {
    avm_wb_write_bit(wb, mfh_param->mfh_ext_seg_flag);
    write_seg_syntax_info(&mfh_param->mfh_seg_params, wb);
  }
}

static AVM_INLINE void write_global_motion_params(
    const WarpedMotionParams *params, const WarpedMotionParams *ref_params,
    struct avm_write_bit_buffer *wb, MvSubpelPrecision precision) {
  const int precision_loss = get_gm_precision_loss(precision);
  (void)precision_loss;

  const TransformationType type = params->wmtype;

  avm_wb_write_bit(wb, type != IDENTITY);
  if (type != IDENTITY) {
    avm_wb_write_bit(wb, type == ROTZOOM);
    if (type != ROTZOOM) {
      assert(type == AFFINE);
    }
  }

  if (type >= ROTZOOM) {
    avm_wb_write_signed_primitive_refsubexpfin(
        wb, GM_ALPHA_MAX + 1, SUBEXPFIN_K,
        (ref_params->wmmat[2] >> GM_ALPHA_PREC_DIFF) -
            (1 << GM_ALPHA_PREC_BITS),
        (params->wmmat[2] >> GM_ALPHA_PREC_DIFF) - (1 << GM_ALPHA_PREC_BITS));
    avm_wb_write_signed_primitive_refsubexpfin(
        wb, GM_ALPHA_MAX + 1, SUBEXPFIN_K,
        (ref_params->wmmat[3] >> GM_ALPHA_PREC_DIFF),
        (params->wmmat[3] >> GM_ALPHA_PREC_DIFF));
  }

  if (type >= AFFINE) {
    avm_wb_write_signed_primitive_refsubexpfin(
        wb, GM_ALPHA_MAX + 1, SUBEXPFIN_K,
        (ref_params->wmmat[4] >> GM_ALPHA_PREC_DIFF),
        (params->wmmat[4] >> GM_ALPHA_PREC_DIFF));
    avm_wb_write_signed_primitive_refsubexpfin(
        wb, GM_ALPHA_MAX + 1, SUBEXPFIN_K,
        (ref_params->wmmat[5] >> GM_ALPHA_PREC_DIFF) -
            (1 << GM_ALPHA_PREC_BITS),
        (params->wmmat[5] >> GM_ALPHA_PREC_DIFF) - (1 << GM_ALPHA_PREC_BITS));
  }

  if (type >= TRANSLATION) {
    const int trans_prec_diff = GM_TRANS_PREC_DIFF;
    const int trans_max = GM_TRANS_MAX;

    avm_wb_write_signed_primitive_refsubexpfin(
        wb, trans_max + 1, SUBEXPFIN_K,
        (ref_params->wmmat[0] >> trans_prec_diff),
        (params->wmmat[0] >> trans_prec_diff));
    avm_wb_write_signed_primitive_refsubexpfin(
        wb, trans_max + 1, SUBEXPFIN_K,
        (ref_params->wmmat[1] >> trans_prec_diff),
        (params->wmmat[1] >> trans_prec_diff));
  }
}

static AVM_INLINE void write_global_motion(AV2_COMP *cpi,
                                           struct avm_write_bit_buffer *wb) {
  AV2_COMMON *const cm = &cpi->common;
  int num_total_refs = cm->ref_frames_info.num_total_refs;
  assert(cm->cur_frame->num_ref_frames == num_total_refs);
  int frame;

  const SequenceHeader *const seq_params = &cm->seq_params;
  if (!seq_params->enable_global_motion) {
    return;
  }

  bool use_global_motion = false;
  for (frame = 0; frame < num_total_refs; ++frame) {
    if (cm->global_motion[frame].wmtype != IDENTITY) {
      use_global_motion = true;
      break;
    }
  }

  avm_wb_write_bit(wb, use_global_motion);
  if (!use_global_motion) {
    return;
  }

  int our_ref = cpi->gm_info.base_model_our_ref;
  int their_ref = cpi->gm_info.base_model_their_ref;
  assert(IMPLIES(frame_is_sframe(cm), our_ref == num_total_refs));
  if (!frame_is_sframe(cm))
    avm_wb_write_primitive_quniform(wb, num_total_refs + 1, our_ref);
  if (our_ref >= num_total_refs) {
    // Special case: Use IDENTITY model
    // Nothing more to code
    assert(their_ref == -1);
  } else {
    RefCntBuffer *buf = get_ref_frame_buf(cm, our_ref);
    assert(buf);
    int their_num_refs = buf->num_ref_frames;
    if (their_num_refs == 0) {
      // Special case: if an intra/key frame is used as a ref, use an
      // IDENTITY model
      // Nothing more to code
      assert(their_ref == -1);
    } else {
      avm_wb_write_primitive_quniform(wb, their_num_refs, their_ref);
    }
  }

  for (frame = 0; frame < num_total_refs; ++frame) {
    int temporal_distance;
    const RefCntBuffer *const ref_buf = get_ref_frame_buf(cm, frame);
    if (ref_buf->is_restricted) {
      cm->global_motion[frame].invalid = 1;
      continue;
    }
    const int ref_order_hint = ref_buf->display_order_hint;
    const int cur_order_hint = cm->cur_frame->display_order_hint;
    temporal_distance = get_relative_dist(&seq_params->order_hint_info,
                                          cur_order_hint, ref_order_hint);

    if (temporal_distance == 0) {
      // Don't code global motion for frames at the same temporal instant
      assert(cm->global_motion[frame].wmtype == IDENTITY);
      continue;
    }

    WarpedMotionParams ref_params_;
    av2_scale_warp_model(&cm->base_global_motion_model,
                         cm->base_global_motion_distance, &ref_params_,
                         temporal_distance);
    WarpedMotionParams *ref_params = &ref_params_;

    write_global_motion_params(&cm->global_motion[frame], ref_params, wb,
                               cm->features.fr_mv_precision);
    // TODO(sarahparker, debargha): The logic in the commented out code below
    // does not work currently and causes mismatches when resize is on.
    // Fix it before turning the optimization back on.
    /*
    YV12_BUFFER_CONFIG *ref_buf = get_ref_frame_yv12_buf(cpi, frame);
    if (cpi->source->y_crop_width == ref_buf->y_crop_width &&
        cpi->source->y_crop_height == ref_buf->y_crop_height) {
      write_global_motion_params(&cm->global_motion[frame],
                                 &cm->prev_frame->global_motion[frame], wb,
                                 cm->features.allow_high_precision_mv);
    } else {
      assert(cm->global_motion[frame].wmtype == IDENTITY &&
             "Invalid warp type for frames of different resolutions");
    }
    */
    /*
    printf("Frame %d/%d: Enc Ref %d: %d %d %d %d\n",
           cm->current_frame.frame_number, cm->immediate_output_picture, frame,
           cm->global_motion[frame].wmmat[0],
           cm->global_motion[frame].wmmat[1],
    cm->global_motion[frame].wmmat[2], cm->global_motion[frame].wmmat[3]);
           */
  }
}

static AVM_INLINE void write_screen_content_params(
    AV2_COMMON *const cm, struct avm_write_bit_buffer *wb) {
  const SequenceHeader *const seq_params = &cm->seq_params;
  FeatureFlags *const features = &cm->features;
  if (seq_params->force_screen_content_tools == 2) {
    avm_wb_write_bit(wb, features->allow_screen_content_tools);
  } else {
    assert(features->allow_screen_content_tools ==
           seq_params->force_screen_content_tools);
  }

  if (features->allow_screen_content_tools) {
    if (seq_params->force_integer_mv == 2) {
      avm_wb_write_bit(wb, features->cur_frame_force_integer_mv);
    } else {
      assert(features->cur_frame_force_integer_mv ==
             seq_params->force_integer_mv);
    }
  } else {
    assert(features->cur_frame_force_integer_mv == 0);
  }
}

static AVM_INLINE void write_intrabc_params(AV2_COMMON *const cm,
                                            struct avm_write_bit_buffer *wb) {
  CurrentFrame *const current_frame = &cm->current_frame;
  FeatureFlags *const features = &cm->features;
  avm_wb_write_bit(wb, features->allow_intrabc);
  if (features->allow_intrabc) {
    if (current_frame->frame_type == KEY_FRAME ||
        current_frame->frame_type == INTRA_ONLY_FRAME) {
      avm_wb_write_bit(wb, features->allow_global_intrabc);
      if (features->allow_global_intrabc) {
        avm_wb_write_bit(wb, features->allow_local_intrabc);
      }
    }
    assert(features->max_bvp_drl_bits >= MIN_MAX_IBC_DRL_BITS &&
           features->max_bvp_drl_bits <= MAX_MAX_IBC_DRL_BITS);
    write_frame_max_bvp_drl_bits(cm, wb);
  }
}
static AVM_INLINE void write_show_existing_frame(
    AV2_COMP *cpi, struct avm_write_bit_buffer *wb) {
  AV2_COMMON *const cm = &cpi->common;
  const SequenceHeader *const seq_params = &cm->seq_params;
  avm_wb_write_literal(wb, cm->sef_ref_fb_idx, cm->seq_params.ref_frames_log2);
  avm_wb_write_bit(wb, cm->derive_sef_order_hint);
  if (!cm->derive_sef_order_hint) {
    avm_wb_write_literal(
        wb, cm->current_frame.order_hint,
        seq_params->order_hint_info.order_hint_bits_minus_1 + 1);
  }
  if (seq_params->film_grain_params_present) encode_film_grain(cpi, wb);

  return;
}

static AVM_INLINE void write_frame_opfl_refine_type(
    AV2_COMMON *const cm, struct avm_write_bit_buffer *wb) {
  if (cm->features.tip_frame_mode == TIP_FRAME_AS_OUTPUT) return;
  if (cm->seq_params.enable_opfl_refine == AVM_OPFL_REFINE_AUTO) {
    const int is_opfl_switchable =
        cm->features.opfl_refine_type == REFINE_SWITCHABLE;
    avm_wb_write_bit(wb, is_opfl_switchable);
    if (!is_opfl_switchable) {
      avm_wb_write_bit(wb, cm->features.opfl_refine_type == REFINE_ALL);
    }
  }
}

// New function based on HLS R18
static AVM_INLINE void write_uncompressed_header(
    AV2_COMP *cpi, OBU_TYPE obu_type, struct avm_write_bit_buffer *saved_wb,
    struct avm_write_bit_buffer *wb) {
  AV2_COMMON *const cm = &cpi->common;
  const SequenceHeader *const seq_params = &cm->seq_params;
  const CommonQuantParams *quant_params = &cm->quant_params;
  MACROBLOCKD *const xd = &cpi->td.mb.e_mbd;
  CurrentFrame *const current_frame = &cm->current_frame;
  FeatureFlags *const features = &cm->features;
  cm->current_frame.print_obu_type = obu_type;

  if (cm->bridge_frame_info.is_bridge_frame) {
    assert(cm->cur_mfh_id == 0);
    avm_wb_write_uvlc(wb, cm->seq_params.seq_header_id);
    avm_wb_write_literal(wb, cm->bridge_frame_info.bridge_frame_ref_idx,
                         seq_params->ref_frames_log2);
  } else {
    avm_wb_write_uvlc(wb, cm->cur_mfh_id);
    if (cm->cur_mfh_id == 0) {
      avm_wb_write_uvlc(wb, cm->seq_params.seq_header_id);
    }
  }

  if (seq_params->still_picture) {
    assert(cm->immediate_output_picture == 1);
    assert(current_frame->frame_type == KEY_FRAME);
  }

  if (!seq_params->single_picture_header_flag) {
    if (obu_type == OBU_LEADING_SEF || obu_type == OBU_REGULAR_SEF) {
      write_show_existing_frame(cpi, wb);
      return;
    }

    bool frame_type_signaled = true;
    frame_type_signaled &=
        (obu_type != OBU_CLOSED_LOOP_KEY && obu_type != OBU_OPEN_LOOP_KEY);
    frame_type_signaled &= (obu_type != OBU_SWITCH);
    frame_type_signaled &=
        (obu_type != OBU_LEADING_TIP && obu_type != OBU_REGULAR_TIP);
    frame_type_signaled &= (!cm->bridge_frame_info.is_bridge_frame);

    if (obu_type == OBU_RAS_FRAME || obu_type == OBU_SWITCH) {
      avm_wb_write_bit(wb, cm->restricted_prediction_switch);
    } else if (frame_type_signaled) {
      const int is_inter_frame = (current_frame->frame_type == INTER_FRAME);
      avm_wb_write_bit(wb, is_inter_frame);
    }

    if (current_frame->frame_type == KEY_FRAME) {
      // When long term id is not in use for the sequence coding,
      // long_term_id will be set as -1, and number_of_bits_for_lt_frame_id
      // will be 0.
      avm_wb_write_literal(wb, current_frame->long_term_id + 1,
                           seq_params->number_of_bits_for_lt_frame_id);
    }

    if ((cpi->is_ras_frame == 1 || obu_type == OBU_OPEN_LOOP_KEY) &&
        seq_params->number_of_bits_for_lt_frame_id != 0) {
      avm_wb_write_literal(wb, cm->num_ref_key_frames, 3);
      for (int i = 0; i < cm->num_ref_key_frames; i++) {
        avm_wb_write_literal(wb, cm->ref_long_term_ids[i],
                             seq_params->number_of_bits_for_lt_frame_id);
      }
    }

    // Test-only: defer output of non-KEY/non-S inter frames so they
    // accumulate in ref_frame_map for the restricted_prediction_switch path.
    const int test_modified =
        cpi->oxcf.unit_test_cfg.force_deferred_frames_for_ras_test &&
        cm->immediate_output_picture &&
        cm->current_frame.frame_type != KEY_FRAME &&
        cm->current_frame.frame_type != S_FRAME &&
        !cm->bridge_frame_info.is_bridge_frame &&
        !seq_params->monotonic_output_order_flag;
    if (test_modified) {
      cm->immediate_output_picture = 0;
      cm->implicit_output_picture = 1;
    }

    if (cm->bridge_frame_info.is_bridge_frame) {
      if (cm->immediate_output_picture) {
        avm_internal_error(&cm->error, AVM_CODEC_UNSUP_BITSTREAM,
                           "Bridge frame immediate_output_picture is 1");
      }
    } else if (obu_type != OBU_OPEN_LOOP_KEY)
      avm_wb_write_bit(wb, cm->immediate_output_picture);

    if (!cm->immediate_output_picture) {
      if (cm->bridge_frame_info.is_bridge_frame) {
        if (cm->implicit_output_picture) {
          avm_internal_error(&cm->error, AVM_CODEC_UNSUP_BITSTREAM,
                             "Bridge frame implicit_output_picture is not 0");
        }
      } else if (!seq_params->monotonic_output_order_flag) {
        avm_wb_write_bit(wb, cm->implicit_output_picture);
      }
    }
    if (cm->immediate_output_picture ||
        seq_params->monotonic_output_order_flag) {
      cm->implicit_output_picture = 0;
    }
    cm->cur_frame->immediate_output_picture = cm->immediate_output_picture;
    cm->cur_frame->implicit_output_picture = cm->implicit_output_picture;

    // Test-only: restore encoder state so subsequent encoding is unaffected.
    if (test_modified) {
      cm->immediate_output_picture = 1;
      cm->implicit_output_picture = 0;
    }

    assert(!seq_params->monotonic_output_order_flag ||
           !cm->implicit_output_picture);
  }
  int frame_size_override_flag = 0;

  if (seq_params->single_picture_header_flag) {
    assert(cm->width == seq_params->max_frame_width &&
           cm->height == seq_params->max_frame_height);
  } else {
    if (cm->width > seq_params->max_frame_width ||
        cm->height > seq_params->max_frame_height) {
      avm_internal_error(&cm->error, AVM_CODEC_UNSUP_BITSTREAM,
                         "Frame dimensions are larger than the maximum values");
    }

    if (cm->bridge_frame_info.is_bridge_frame) {
      const RefCntBuffer *ref_buf = get_ref_frame_buf(
          cm, cm->bridge_frame_info.bridge_frame_ref_idx_remapped);
      if (current_frame->order_hint != ref_buf->order_hint) {
        avm_internal_error(
            &cm->error, AVM_CODEC_UNSUP_BITSTREAM,
            "Bridge frame order_hint is not equal to ref_buf order_hint");
      }
      if (current_frame->display_order_hint != ref_buf->display_order_hint) {
        avm_internal_error(&cm->error, AVM_CODEC_UNSUP_BITSTREAM,
                           "Bridge frame display_order_hint is not equal to "
                           "ref_buf display_order_hint");
      }
      if (current_frame->frame_number != ref_buf->order_hint) {
        avm_internal_error(
            &cm->error, AVM_CODEC_UNSUP_BITSTREAM,
            "Bridge frame frame_number is not equal to ref_buf order_hint");
      }
    } else {
      // The size the decoder infers when frame_size_override_flag is 0. Must
      // stay in sync with decodeframe.c:setup_frame_size().
      int inferred_width = seq_params->max_frame_width;
      int inferred_height = seq_params->max_frame_height;
      if (cm->cur_mfh_id != 0 &&
          cm->mfh_params[cm->cur_mfh_id].mfh_frame_size_present_flag) {
        inferred_width = cm->mfh_params[cm->cur_mfh_id].mfh_frame_width;
        inferred_height = cm->mfh_params[cm->cur_mfh_id].mfh_frame_height;
      }
      frame_size_override_flag =
          frame_is_sframe(cm)
              ? 1
              : (cm->width != inferred_width || cm->height != inferred_height);
      if (!frame_is_sframe(cm)) avm_wb_write_bit(wb, frame_size_override_flag);
      avm_wb_write_literal(
          wb, current_frame->order_hint,
          seq_params->order_hint_info.order_hint_bits_minus_1 + 1);
    }

    if (!frame_is_sframe(cm) && !frame_is_intra_only(cm)) {
      if (cm->bridge_frame_info.is_bridge_frame) {
        if (cpi->signal_primary_ref_frame != 0) {
          avm_internal_error(&cm->error, AVM_CODEC_UNSUP_BITSTREAM,
                             "Bridge frame signal_primary_ref_frame is not 0");
        }
      } else {
        avm_wb_write_literal(wb, cpi->signal_primary_ref_frame, 1);
        if (obu_type != OBU_REGULAR_TIP && obu_type != OBU_LEADING_TIP)
          avm_wb_write_bit(wb, features->cross_frame_context ==
                                   CROSS_FRAME_CONTEXT_DISABLED);
        if (cpi->signal_primary_ref_frame)
          avm_wb_write_literal(wb, features->primary_ref_frame,
                               PRIMARY_REF_BITS);
        if (features->primary_ref_frame >= cm->ref_frames_info.num_total_refs &&
            features->primary_ref_frame != PRIMARY_REF_NONE)
          avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                             "Invalid primary_ref_frame");
      }
    }
  }

  if (obu_type == OBU_OPEN_LOOP_KEY) {
    cpi->olk_encountered = 1;
    cm->last_olk_disp_order_hint = cm->current_frame.display_order_hint;
    cm->last_olk_order_hint = cm->current_frame.order_hint;
    // it needs to be this way since ref_frame_map is not updated yet here not
    // as update_frame_buffers()
    // In this encoder, the OLK updates only one reference slot
    cm->olk_refresh_frame_flags[cm->mlayer_id] =
        current_frame->refresh_frame_flags;
  } else if (obu_type == OBU_CLOSED_LOOP_KEY ||
             (cm->is_leading_picture == 0 &&
              cpi->gf_group.update_type[cpi->gf_group.index] !=
                  FWD_KF_OVERLAY_UPDATE &&
              cpi->gf_group.update_type[cpi->gf_group.index] !=
                  FWD_KF_SUCCESSOR_UPDATE)) {  // first regular frame,
                                               // olk_encountered is set 0
    cpi->olk_encountered = 0;
    cm->olk_refresh_frame_flags[cm->mlayer_id] = INVALID_IDX;
    cm->olk_co_vcl_refresh_frame_flags[cm->mlayer_id] = INVALID_IDX;
    cm->prev_olk_co_vcl_refresh_frame_flags[cm->mlayer_id] = INVALID_IDX;
  } else if (cpi->olk_encountered && cm->current_frame.display_order_hint >=
                                         cm->last_olk_disp_order_hint) {
    // This is a frame within the same TU as the OLK. Cannot refresh it either.
    cm->olk_refresh_frame_flags[cm->mlayer_id] |=
        current_frame->refresh_frame_flags;
  }

  if (obu_type == OBU_CLOSED_LOOP_KEY || obu_type == OBU_OPEN_LOOP_KEY) {
    int refresh_idx = -1;
    if (obu_type == OBU_CLOSED_LOOP_KEY && seq_params->max_mlayer_id == 0) {
      if (current_frame->refresh_frame_flags !=
          ((1 << seq_params->ref_frames) - 1)) {
        avm_internal_error(
            &cm->error, AVM_CODEC_UNSUP_BITSTREAM,
            "CLK frame should have refresh_frame_flags equals to "
            "%d when max_mlayer_id = 0",
            ((1 << seq_params->ref_frames) - 1));
      }
    } else {
      if (cm->seq_params.enable_short_refresh_frame_flags) {
        for (int i = 0; i < cm->seq_params.ref_frames; ++i) {
          if ((current_frame->refresh_frame_flags >> i) & 1) {
            refresh_idx = i;
            break;
          }
        }
        avm_wb_write_literal(wb, refresh_idx, seq_params->ref_frames_log2);
      } else {
        avm_wb_write_literal(wb, current_frame->refresh_frame_flags,
                             cm->seq_params.ref_frames);
      }
    }
  } else {
    if (cm->bridge_frame_info.is_bridge_frame) {
      avm_wb_write_literal(
          wb, cm->bridge_frame_info.bridge_frame_overwrite_flag, 1);

      if (!cm->bridge_frame_info.bridge_frame_overwrite_flag) {
        if (current_frame->refresh_frame_flags !=
            (1 << cm->bridge_frame_info.bridge_frame_ref_idx)) {
          avm_internal_error(
              &cm->error, AVM_CODEC_UNSUP_BITSTREAM,
              "Bridge frame refresh_frame_flags is not equal to 1 "
              "<< bridge_frame_ref_idx");
        }
      }
    }

    if (!cm->bridge_frame_info.is_bridge_frame ||
        cm->bridge_frame_info.bridge_frame_overwrite_flag) {
      // Shown keyframes and switch-frames automatically refreshes all reference
      // frames.  For all other frame types, we need to write
      // refresh_frame_flags.
      // For RAS frames with max_mlayer_id == 0, the decoder derives the refresh
      // flags. Therefore, we do not signal them in the bitstream.
      const bool skip_refresh_flags_for_ras =
          (cpi->is_ras_frame == 1 && seq_params->max_mlayer_id == 0);
      const bool is_inter_or_sframe =
          (current_frame->frame_type == INTER_FRAME ||
           current_frame->frame_type == S_FRAME);

      if ((is_inter_or_sframe && !skip_refresh_flags_for_ras) ||
          current_frame->frame_type == INTRA_ONLY_FRAME) {
        if (cm->seq_params.enable_short_refresh_frame_flags &&
            !(current_frame->frame_type == KEY_FRAME &&
              !cm->immediate_output_picture) &&
            !frame_is_sframe(cm)) {
          const bool has_refresh_frame_flags =
              current_frame->refresh_frame_flags != 0;
          avm_wb_write_literal(wb, has_refresh_frame_flags, 1);
          if (has_refresh_frame_flags) {
            int refresh_idx = 0;
            for (int i = 0; i < cm->seq_params.ref_frames; ++i) {
              if ((current_frame->refresh_frame_flags >> i) & 1) {
                refresh_idx = i;
                break;
              }
            }
            avm_wb_write_literal(wb, refresh_idx, seq_params->ref_frames_log2);
          }
        } else {
          avm_wb_write_literal(wb, current_frame->refresh_frame_flags,
                               cm->seq_params.ref_frames);
        }
      }
    }
  }

  if (current_frame->frame_type == KEY_FRAME) {
    write_frame_size(cm, frame_size_override_flag, wb);
    write_screen_content_params(cm, wb);
    write_intrabc_params(cm, wb);
  } else {
    if (current_frame->frame_type == INTRA_ONLY_FRAME) {
      write_frame_size(cm, frame_size_override_flag, wb);
      write_screen_content_params(cm, wb);
      write_intrabc_params(cm, wb);
    } else if (current_frame->frame_type == INTER_FRAME ||
               frame_is_sframe(cm)) {
      MV_REFERENCE_FRAME ref_frame;
      // By default, no need to signal ref mapping indices in NRS because
      // decoder can derive them unless order_hint is not available. Explicit
      // signaling happens only when enabled by the command line flag or in
      // error resilient mode
      const int explicit_ref_frame_map =
          (cpi->is_ras_frame == 1 || frame_is_sframe(cm) ||
           seq_params->enable_explicit_ref_frame_map) &&
          !cm->bridge_frame_info.is_bridge_frame;
      if (!frame_is_intra_only(cm) && !frame_is_sframe(cm) &&
          seq_params->enable_explicit_ref_frame_map &&
          !cm->bridge_frame_info.is_bridge_frame)
        avm_wb_write_bit(wb, explicit_ref_frame_map);
      if (explicit_ref_frame_map) {
        const int max_num_ref_frames =
            AVMMIN(seq_params->ref_frames, INTER_REFS_PER_FRAME);
        if (cm->ref_frames_info.num_total_refs < 0 ||
            cm->ref_frames_info.num_total_refs > max_num_ref_frames)
          avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                             "Invalid num_total_refs");
        avm_wb_write_literal(wb, cm->ref_frames_info.num_total_refs,
                             MAX_REFS_PER_FRAME_LOG2);
        for (int i = 0; i < cm->ref_frames_info.num_total_refs; ++i)
          avm_wb_write_literal(wb, get_ref_frame_map_idx(cm, i),
                               cm->seq_params.ref_frames_log2);
      }

      if (!frame_is_sframe(cm) && frame_size_override_flag &&
          !cm->bridge_frame_info.is_bridge_frame) {
        write_frame_size_with_refs(cm, explicit_ref_frame_map, wb);
      } else {
        write_frame_size(cm, frame_size_override_flag, wb);
      }

      if (obu_type != OBU_REGULAR_TIP && obu_type != OBU_LEADING_TIP &&
          current_frame->frame_type == INTER_FRAME) {
        encode_bru_active_info(cpi, wb);
      }
      if (cm->bru.frame_inactive_flag ||
          cm->bridge_frame_info.is_bridge_frame) {
        cm->features.disable_cdf_update = 1;
      }
      for (ref_frame = 0; ref_frame < cm->ref_frames_info.num_total_refs;
           ++ref_frame) {
        assert(get_ref_frame_map_idx(cm, ref_frame) != INVALID_IDX);
      }

      if (frame_might_allow_ref_frame_mvs(cm)) {
        avm_wb_write_bit(wb, features->allow_ref_frame_mvs);
      } else {
        assert(features->allow_ref_frame_mvs == 0);
      }
      if (features->allow_ref_frame_mvs &&
          // NOTE: at the encoder side num_total_refs doesnot include
          // restricted reference
          cm->ref_frames_info.num_valid_refs_with_restricted_ref > 1) {
        // Write TMVP sampling mode
        if (block_size_high[seq_params->sb_size] > 64) {
          assert(cm->tmvp_sample_step == 1 || cm->tmvp_sample_step == 2);
          avm_wb_write_bit(wb, cm->tmvp_sample_step - 1);
        } else {
          assert(cm->tmvp_sample_step == 1);
        }
      }

      if (cm->seq_params.enable_tip && features->allow_ref_frame_mvs &&
          cm->ref_frames_info.num_valid_refs_with_restricted_ref >= 2 &&
          !cm->bridge_frame_info.is_bridge_frame &&
          !cm->bru.frame_inactive_flag) {
        if (cm->seq_params.enable_tip == 1) {
          if (obu_type != OBU_LEADING_TIP && obu_type != OBU_REGULAR_TIP) {
            avm_wb_write_bit(wb, features->tip_frame_mode == TIP_FRAME_AS_REF);
          }
        } else {
          avm_wb_write_bit(wb, features->tip_frame_mode == TIP_FRAME_AS_REF);
        }
        write_frame_opfl_refine_type(cm, wb);
        if (features->tip_frame_mode && cm->seq_params.enable_tip_hole_fill) {
          avm_wb_write_bit(wb, features->allow_tip_hole_fill);
        }

        if (features->tip_frame_mode && is_unequal_weighted_tip_allowed(cm)) {
          avm_wb_write_literal(wb, cm->tip_global_wtd_index, 3);
        }

        if (features->tip_frame_mode == TIP_FRAME_AS_OUTPUT) {
          avm_wb_write_bit(wb, cm->tip_global_motion.as_int == 0);
          if (cm->tip_global_motion.as_int != 0) {
            avm_wb_write_literal(wb, abs(cm->tip_global_motion.as_mv.row), 4);
            avm_wb_write_literal(wb, abs(cm->tip_global_motion.as_mv.col), 4);
            if (cm->tip_global_motion.as_mv.row != 0)
              avm_wb_write_bit(wb, cm->tip_global_motion.as_mv.row < 0);
            if (cm->tip_global_motion.as_mv.col != 0)
              avm_wb_write_bit(wb, cm->tip_global_motion.as_mv.col < 0);
          }
          avm_wb_write_bit(wb, cm->tip_interp_filter == MULTITAP_SHARP);
          if (cm->tip_interp_filter != MULTITAP_SHARP) {
            avm_wb_write_bit(wb, cm->tip_interp_filter == EIGHTTAP_REGULAR);
          }
        }
      } else {
        if (!cm->bru.frame_inactive_flag &&
            !cm->bridge_frame_info.is_bridge_frame)
          write_frame_opfl_refine_type(cm, wb);
      }

      if (!cm->bru.frame_inactive_flag &&
          !cm->bridge_frame_info.is_bridge_frame &&
          (!cm->seq_params.enable_tip ||
           features->tip_frame_mode != TIP_FRAME_AS_OUTPUT)) {
        write_screen_content_params(cm, wb);
        write_intrabc_params(cm, wb);
        write_frame_max_drl_bits(cm, wb);
        if (!features->cur_frame_force_integer_mv) {
          avm_wb_write_bit(wb,
                           features->fr_mv_precision == MV_PRECISION_QTR_PEL);
          if (features->fr_mv_precision != MV_PRECISION_QTR_PEL) {
            assert(features->fr_mv_precision == MV_PRECISION_ONE_EIGHTH_PEL ||
                   features->fr_mv_precision == MV_PRECISION_HALF_PEL);
            avm_wb_write_bit(
                wb, features->fr_mv_precision == MV_PRECISION_ONE_EIGHTH_PEL);
          }

          assert(features->fr_mv_precision ==
                 features->most_probable_fr_mv_precision);
        }
#if CONFIG_DEBUG
        else {
          assert(features->fr_mv_precision == MV_PRECISION_ONE_PEL);
        }
        assert(IMPLIES(features->cur_frame_force_integer_mv,
                       features->fr_mv_precision == MV_PRECISION_ONE_PEL));
#endif

        write_frame_interp_filter(features->interp_filter, wb);
        int seq_enabled_motion_modes = seq_params->seq_enabled_motion_modes;
        int frame_enabled_motion_modes = features->enabled_motion_modes;
        assert((frame_enabled_motion_modes & (1 << SIMPLE_TRANSLATION)) != 0);

        if (cm->seq_params.seq_frame_motion_modes_present_flag) {
          for (int motion_mode = INTERINTRA; motion_mode < MOTION_MODES;
               motion_mode++) {
            if (seq_enabled_motion_modes & (1 << motion_mode)) {
              int enabled =
                  (frame_enabled_motion_modes & (1 << motion_mode)) != 0 ? 1
                                                                         : 0;
              avm_wb_write_bit(wb, enabled);
            } else {
              assert((frame_enabled_motion_modes & (1 << motion_mode)) == 0);
            }
          }
        }
        assert(IMPLIES(!cm->seq_params.seq_frame_motion_modes_present_flag,
                       features->enabled_motion_modes ==
                           cm->seq_params.seq_enabled_motion_modes));
      }
    }
  }

  if (cm->bru.frame_inactive_flag || cm->bridge_frame_info.is_bridge_frame) {
    if (seq_params->film_grain_params_present &&
        (cm->immediate_output_picture || cm->implicit_output_picture))
      encode_film_grain(cpi, wb);

    cm->cur_frame->frame_context = *cm->fc;

    return;
  }

  if (features->tip_frame_mode != TIP_FRAME_AS_OUTPUT) {
    avm_wb_write_bit(wb, features->disable_cdf_update);
    if (seq_params->entropy_row_segments) {
      avm_wb_write_bit(wb, features->entropy_row_segments);
      if (features->entropy_row_segments) {
        avm_wb_write_uvlc(wb,
                          (uint32_t)(features->entropy_row_segments_count - 1));
      }
    }

    write_tile_info(cm, saved_wb, wb);

    encode_quantization(quant_params, av2_num_planes(cm), &cm->seq_params, wb);
    encode_segmentation(cm, wb);
    encode_qm_params(cm, wb);

    const DeltaQInfo *const delta_q_info = &cm->delta_q_info;
    if (delta_q_info->delta_q_present_flag)
      assert(quant_params->base_qindex > 0);
    if (quant_params->base_qindex > 0) {
      avm_wb_write_bit(wb, delta_q_info->delta_q_present_flag);
      if (delta_q_info->delta_q_present_flag) {
        avm_wb_write_literal(wb, get_msb(delta_q_info->delta_q_res), 2);
        xd->current_base_qindex = quant_params->base_qindex;
      }
    }

    if (quant_params->using_qmatrix) {
      const struct segmentation *seg = &cm->seg;
      const int max_seg_num =
          seg->enable_ext_seg ? MAX_SEGMENTS : MAX_SEGMENTS_8;
      for (int i = 0; i < max_seg_num; i++) {
        const int qindex = av2_get_qindex(seg, i, quant_params->base_qindex,
                                          cm->seq_params.bit_depth);

        bool lossless =
            qindex == 0 &&
            (quant_params->y_dc_delta_q + cm->seq_params.base_y_dc_delta_q <=
             0) &&
            (quant_params->u_dc_delta_q + cm->seq_params.base_uv_dc_delta_q <=
             0) &&
            (quant_params->v_dc_delta_q + cm->seq_params.base_uv_dc_delta_q <=
             0) &&
            (quant_params->u_ac_delta_q + cm->seq_params.base_uv_ac_delta_q <=
             0) &&
            (quant_params->v_ac_delta_q + cm->seq_params.base_uv_ac_delta_q <=
             0);

        if (!lossless && (quant_params->qm_index_bits > 0)) {
#if CONFIG_QM_DEBUG
          printf("[ENC-FRM] qm_index[%d]: %d\n", i, quant_params->qm_index[i]);
#endif
          avm_wb_write_literal(wb, quant_params->qm_index[i],
                               quant_params->qm_index_bits);
        }
      }
    }

    // Encode adaptive frame-level TCQ flag, if applicable.
    // Basic frame-level strategy: enable for keyframes only.
    // This can be extended in other ways (e.g., include alt-ref).
    if (features->coded_lossless) {
      assert(features->tcq_mode == 0);
    } else if (seq_params->enable_tcq >= TCQ_8ST_FR) {
      avm_wb_write_bit(wb, features->tcq_mode != 0);
    } else {
      assert(features->tcq_mode == seq_params->enable_tcq);
    }

    if (features->coded_lossless || !cm->seq_params.enable_parity_hiding ||
        features->tcq_mode) {
      assert(features->allow_parity_hiding == false);
    } else {
      avm_wb_write_bit(wb, features->allow_parity_hiding);
    }
  } else {
    if (cm->seq_params.enable_tip_explicit_qp) {
      avm_wb_write_literal(wb, quant_params->base_qindex,
                           cm->seq_params.bit_depth == AVM_BITS_8
                               ? QINDEX_BITS_UNEXT
                               : QINDEX_BITS);
      if (av2_num_planes(cm) > 1 && cm->seq_params.uv_ac_delta_q_enabled) {
        const int diff_uv_delta =
            (quant_params->u_ac_delta_q != quant_params->v_ac_delta_q);
        if (cm->seq_params.separate_uv_delta_q) {
          avm_wb_write_bit(wb, diff_uv_delta);
        }
        write_delta_q(wb, quant_params->u_ac_delta_q);
        if (diff_uv_delta) {
          write_delta_q(wb, quant_params->v_ac_delta_q);
        }
      }
    }
    assert(features->all_lossless == 0);
    assert(features->coded_lossless == 0);
  }

  if (features->all_lossless) {
  } else {
    if (!features->coded_lossless) {
      encode_loopfilter(cm, wb);

      encode_gdf(cm, wb);

      encode_cdef(cm, wb);
    }
    encode_restoration_mode(cm, wb);
    if (!features->coded_lossless && cm->seq_params.enable_ccso) {
      encode_ccso(cm, wb);
    }
  }
  if (features->tip_frame_mode == TIP_FRAME_AS_OUTPUT) {
    if (cm->seq_params.enable_lf_sub_pu && cm->features.allow_lf_sub_pu &&
        cm->lf.apply_deblocking_filter_tip) {
      write_tile_info(cm, saved_wb, wb);
    }

    if (seq_params->film_grain_params_present &&
        (cm->immediate_output_picture || cm->implicit_output_picture))
      encode_film_grain(cpi, wb);
    return;
  }

  // Write TX mode
  if (features->coded_lossless)
    assert(features->tx_mode == ONLY_4X4);
  else
    avm_wb_write_bit(wb, features->tx_mode == TX_MODE_SELECT);

  if (!frame_is_intra_only(cm)) {
    const int use_hybrid_pred =
        current_frame->reference_mode == REFERENCE_MODE_SELECT;

    avm_wb_write_bit(wb, use_hybrid_pred);
  }

  if (current_frame->skip_mode_info.skip_mode_allowed)
    avm_wb_write_bit(wb, current_frame->skip_mode_info.skip_mode_flag);

  if (!frame_is_intra_only(cm) && seq_params->enable_bawp)
    avm_wb_write_bit(wb, features->enable_bawp);

  if (!frame_is_intra_only(cm) &&
      (features->enabled_motion_modes & (1 << WARP_DELTA)) != 0) {
    avm_wb_write_bit(wb, features->allow_warpmv_mode);
  } else {
    assert(IMPLIES(!frame_is_intra_only(cm), !features->allow_warpmv_mode));
  }

  avm_wb_write_literal(wb, features->reduced_tx_set_used, 2);

  if (!frame_is_intra_only(cm)) write_global_motion(cpi, wb);

  if (seq_params->film_grain_params_present &&
      (cm->immediate_output_picture || cm->implicit_output_picture))
    encode_film_grain(cpi, wb);
}

static int choose_size_bytes(uint32_t size, int spare_msbs) {
  // Choose the number of bytes required to represent size, without
  // using the 'spare_msbs' number of most significant bits.

  // Make sure we will fit in 4 bytes to start with..
  if (spare_msbs > 0 && size >> (32 - spare_msbs) != 0) return -1;

  // Normalise to 32 bits
  size <<= spare_msbs;

  if (size >> 24 != 0)
    return 4;
  else if (size >> 16 != 0)
    return 3;
  else if (size >> 8 != 0)
    return 2;
  else
    return 1;
}

static AVM_INLINE void mem_put_varsize(uint8_t *const dst, const int sz,
                                       const int val) {
  switch (sz) {
    case 1: dst[0] = (uint8_t)(val & 0xff); break;
    case 2: mem_put_le16(dst, val); break;
    case 3: mem_put_le24(dst, val); break;
    case 4: mem_put_le32(dst, val); break;
    default: assert(0 && "Invalid size"); break;
  }
}

static AVM_INLINE void copy_tile_payload(uint8_t *dst, const uint8_t *src,
                                         int size) {
  switch (size) {
    case 1: dst[0] = src[0]; break;
    case 2: memcpy(dst, src, 2); break;
    case 3: memcpy(dst, src, 3); break;
    case 4: memcpy(dst, src, 4); break;
    case 5: memcpy(dst, src, 5); break;
    case 6: memcpy(dst, src, 6); break;
    case 7: memcpy(dst, src, 7); break;
    case 8: memcpy(dst, src, 8); break;
    case 9: memcpy(dst, src, 9); break;
    case 10: memcpy(dst, src, 10); break;
    case 11: memcpy(dst, src, 11); break;
    case 12: memcpy(dst, src, 12); break;
    case 13: memcpy(dst, src, 13); break;
    case 14: memcpy(dst, src, 14); break;
    case 15: memcpy(dst, src, 15); break;
    case 16: memcpy(dst, src, 16); break;
    default: memmove(dst, src, (size_t)size); break;
  }
}

static int remux_tiles(const CommonTileParams *const tiles, uint8_t *dst,
                       const uint32_t data_size, const uint32_t max_tile_size,
                       const uint32_t max_tile_col_size,
                       int *const tile_size_bytes,
                       int *const tile_col_size_bytes) {
  // Choose the tile size bytes (tsb) and tile column size bytes (tcsb)
  int tsb;
  int tcsb;

  tsb = choose_size_bytes(max_tile_size, 0);
  tcsb = 4;  // This is ignored
  (void)max_tile_col_size;

  assert(tsb > 0);
  assert(tcsb > 0);

  *tile_size_bytes = tsb;
  *tile_col_size_bytes = tcsb;
  if (tsb == 4 && tcsb == 4) return data_size;

  uint32_t wpos = 0;
  uint32_t rpos = 0;

  const int n_tiles = tiles->cols * tiles->rows;
  int n;

  for (n = 0; n < n_tiles; n++) {
    int tile_size;

    if (n == n_tiles - 1) {
      tile_size = data_size - rpos;
    } else {
      tile_size = mem_get_le32(dst + rpos);
      rpos += 4;
      mem_put_varsize(dst + wpos, tsb, tile_size);
      tile_size += AV2_MIN_TILE_SIZE_BYTES;
      wpos += tsb;
    }

    if (tile_size > 0 && tile_size <= 16 &&
        wpos + (uint32_t)tile_size <= rpos) {
      copy_tile_payload(dst + wpos, dst + rpos, tile_size);
    } else {
      memmove(dst + wpos, dst + rpos, tile_size);
    }

    rpos += tile_size;
    wpos += tile_size;
  }

  assert(rpos > wpos);
  assert(rpos == data_size);

  return wpos;
}

uint32_t av2_write_obu_header(OBU_TYPE obu_type, int obu_temporal,
                              int obu_layer, uint8_t *const dst) {
  assert(IMPLIES(obu_type == OBU_MULTI_STREAM_DECODER_OPERATION,
                 obu_temporal == 0 && obu_layer == GLOBAL_XLAYER_ID));
  assert(IMPLIES(obu_type == OBU_TEMPORAL_DELIMITER,
                 obu_layer == GLOBAL_XLAYER_ID));
  const int obu_header_extension_flag =
      (obu_type != OBU_MULTI_STREAM_DECODER_OPERATION &&
       obu_type != OBU_TEMPORAL_DELIMITER && obu_layer != 0);
  dst[0] = (uint8_t)((obu_header_extension_flag << 7) |
                     (((int)obu_type & 0x1f) << TLAYER_BITS) |
                     (obu_temporal & ((1 << TLAYER_BITS) - 1)));
  if (obu_header_extension_flag) {
    dst[1] = (uint8_t)obu_layer;
    return 2;
  }
  return 1;
}

int av2_write_uleb_obu_size(size_t obu_header_size, size_t obu_payload_size,
                            uint8_t *dest) {
  const size_t offset = obu_header_size;
  const uint32_t obu_size = (uint32_t)obu_payload_size;
  assert(obu_size == obu_payload_size);
  if (dest == NULL) return AVM_CODEC_ERROR;
  uint8_t *const coded = dest + offset;
  if (obu_size < 0x80) {
    coded[0] = (uint8_t)obu_size;
    return AVM_CODEC_OK;
  }
  if (obu_size < 0x4000) {
    coded[0] = (uint8_t)((obu_size & 0x7f) | 0x80);
    coded[1] = (uint8_t)(obu_size >> 7);
    return AVM_CODEC_OK;
  }
  size_t coded_obu_size = 0;
  if (avm_uleb_encode(obu_size, sizeof(obu_size), coded, &coded_obu_size) !=
      0) {
    return AVM_CODEC_ERROR;
  }
  return AVM_CODEC_OK;
}

static _Thread_local uint8_t obu_prefix_width[NUM_OBU_TYPES * 3];

static AVM_INLINE int obu_prefix_key(OBU_TYPE obu_type, int frame_class) {
  assert((int)obu_type >= 0 && (int)obu_type < NUM_OBU_TYPES);
  assert(frame_class >= 0 && frame_class < 3);
  return (int)obu_type * 3 + frame_class;
}

static AVM_INLINE size_t obu_reserve_length_key(int key) {
  const uint8_t hint = obu_prefix_width[key];
  return hint ? hint : 1;
}

static AVM_INLINE size_t obu_reserve_length(OBU_TYPE obu_type) {
  return obu_reserve_length_key(obu_prefix_key(obu_type, 0));
}

// Commits a payload written at data + obu_header_size + reserved_length.
// If the minimal ULEB length matches the reserved width, no move is needed;
// otherwise relocate the payload once to the actual prefix width.
static AVM_INLINE size_t obu_finish_length_key(int key, uint8_t *data,
                                               size_t obu_header_size,
                                               size_t obu_payload_size,
                                               size_t reserved_length) {
  const size_t length_field_size = avm_uleb_size_in_bytes(obu_payload_size);
  if (length_field_size != reserved_length) {
    memmove(data + obu_header_size + length_field_size,
            data + obu_header_size + reserved_length, obu_payload_size);
  }
  obu_prefix_width[key] = (uint8_t)length_field_size;
  return length_field_size;
}

static AVM_INLINE size_t obu_finish_length(OBU_TYPE obu_type, uint8_t *data,
                                           size_t obu_header_size,
                                           size_t obu_payload_size,
                                           size_t reserved_length) {
  return obu_finish_length_key(obu_prefix_key(obu_type, 0), data,
                               obu_header_size, obu_payload_size,
                               reserved_length);
}
void av2_add_trailing_bits(struct avm_write_bit_buffer *wb) {
  if ((wb->bit_offset & 7) == 0) {
    wb->bit_buffer[wb->bit_offset >> 3] = 0x80;
    wb->bit_offset += 8;
  } else {
    // assumes that the other bits are already 0s
    avm_wb_write_bit(wb, 1);
  }
}

static AVM_INLINE void write_bitstream_level(AV2_LEVEL seq_level_idx,
                                             struct avm_write_bit_buffer *wb) {
  assert(is_valid_seq_level_idx(seq_level_idx));
  avm_wb_write_literal(wb, seq_level_idx, LEVEL_BITS);
}

static void av2_write_tlayer_dependency_info(struct avm_write_bit_buffer *wb,
                                             const SequenceHeader *const seq) {
  const int max_mlayer_id = seq->max_mlayer_id;
  const int max_tlayer_id = seq->max_tlayer_id;
  const int multi_tlayer_flag = seq->multi_tlayer_dependency_map_present_flag;
  for (int curr_mlayer_id = 0; curr_mlayer_id <= max_mlayer_id;
       curr_mlayer_id++) {
    for (int curr_tlayer_id = 1; curr_tlayer_id <= max_tlayer_id;
         curr_tlayer_id++) {
      for (int ref_tlayer_id = curr_tlayer_id; ref_tlayer_id >= 0;
           ref_tlayer_id--) {
        if (multi_tlayer_flag > 0 || curr_mlayer_id == 0) {
          avm_wb_write_bit(
              wb, seq->tlayer_dependency_map[curr_mlayer_id][curr_tlayer_id]
                                            [ref_tlayer_id]);
        } else {
          assert(seq->tlayer_dependency_map[0][curr_tlayer_id][ref_tlayer_id] ==
                 seq->tlayer_dependency_map[curr_mlayer_id][curr_tlayer_id]
                                           [ref_tlayer_id]);
        }
      }
    }
  }
}

static void av2_write_mlayer_dependency_info(struct avm_write_bit_buffer *wb,
                                             const SequenceHeader *const seq) {
  const int max_mlayer_id = seq->max_mlayer_id;
  for (int curr_mlayer_id = 1; curr_mlayer_id <= max_mlayer_id;
       curr_mlayer_id++) {
    for (int ref_mlayer_id = curr_mlayer_id; ref_mlayer_id >= 0;
         ref_mlayer_id--) {
      avm_wb_write_bit(
          wb, seq->mlayer_dependency_map[curr_mlayer_id][ref_mlayer_id]);
    }
  }
}

#define SEQ_HEADER_CACHE_CAPACITY 2048

typedef struct {
  int valid;
  SequenceHeader params;
  uint32_t size;
  uint8_t bytes[SEQ_HEADER_CACHE_CAPACITY];
} SequenceHeaderCache;

static _Thread_local SequenceHeaderCache seq_header_cache;

uint32_t av2_write_sequence_header_obu(
    const SequenceHeader *seq_params, uint8_t *const dst,
    struct avm_internal_error_info *error_info) {
  if (seq_header_cache.valid &&
      memcmp(&seq_header_cache.params, seq_params, sizeof(*seq_params)) == 0) {
    memcpy(dst, seq_header_cache.bytes, seq_header_cache.size);
    return seq_header_cache.size;
  }
  struct avm_write_bit_buffer wb = { dst, 0 };
  uint32_t size = 0;

  avm_wb_write_uvlc(&wb, seq_params->seq_header_id);
  write_profile(seq_params->seq_profile_idc, &wb);
  avm_wb_write_bit(&wb, seq_params->single_picture_header_flag);

  write_bitstream_level(seq_params->seq_max_level_idx, &wb);
  if (seq_params->seq_max_level_idx >= SEQ_LEVEL_4_0 &&
      !seq_params->single_picture_header_flag)
    avm_wb_write_bit(&wb, seq_params->seq_tier);
  write_chroma_format_bitdepth(seq_params, &wb);

  if (!seq_params->single_picture_header_flag) {
    avm_wb_write_literal(&wb, seq_params->seq_lcr_id, 3);
    avm_wb_write_bit(&wb, seq_params->still_picture);
    avm_wb_write_literal(&wb, seq_params->max_tlayer_id, TLAYER_BITS);
    avm_wb_write_literal(&wb, seq_params->max_mlayer_id, MLAYER_BITS);
    if (seq_params->max_mlayer_id > 0) {
      int n = avm_ceil_log2(seq_params->max_mlayer_id + 1);
      avm_wb_write_literal(&wb, seq_params->seq_max_mlayer_cnt - 1, n);
    }
    avm_wb_write_bit(&wb, seq_params->monotonic_output_order_flag);
  }

  avm_wb_write_literal(&wb, seq_params->num_bits_width - 1, 4);
  avm_wb_write_literal(&wb, seq_params->num_bits_height - 1, 4);
  avm_wb_write_literal(&wb, seq_params->max_frame_width - 1,
                       seq_params->num_bits_width);
  avm_wb_write_literal(&wb, seq_params->max_frame_height - 1,
                       seq_params->num_bits_height);

  av2_write_conformance_window(seq_params, &wb);

  if (seq_params->single_picture_header_flag) {
    assert(seq_params->decoder_model_info_present_flag == 0);
    assert(seq_params->display_model_info_present_flag == 0);
  } else {
    avm_wb_write_bit(&wb, seq_params->seq_max_display_model_info_present_flag);
    if (seq_params->seq_max_display_model_info_present_flag) {
      avm_wb_write_literal(
          &wb, seq_params->seq_max_initial_display_delay_minus_1, 4);
    }
    avm_wb_write_bit(&wb, seq_params->decoder_model_info_present_flag);
    if (seq_params->decoder_model_info_present_flag) {
      avm_wb_write_unsigned_literal(
          &wb, seq_params->decoder_model_info.num_units_in_decoding_tick, 32);
      avm_wb_write_bit(&wb, seq_params->seq_max_decoder_model_present_flag);
      if (seq_params->seq_max_decoder_model_present_flag) {
        avm_wb_write_uvlc(&wb, seq_params->seq_max_decoder_buffer_delay);
        avm_wb_write_uvlc(&wb, seq_params->seq_max_encoder_buffer_delay);
        avm_wb_write_bit(&wb, seq_params->seq_max_low_delay_mode_flag);
      }
    }
  }

  // mlayer dependency description
  if (seq_params->max_mlayer_id > 0) {
    avm_wb_write_bit(&wb, seq_params->mlayer_dependency_present_flag);
    if (seq_params->mlayer_dependency_present_flag) {
      av2_write_mlayer_dependency_info(&wb, seq_params);
    }
  }

  // tlayer dependency description
  if (seq_params->max_tlayer_id > 0) {
    avm_wb_write_bit(&wb, seq_params->tlayer_dependency_present_flag);
    if (seq_params->tlayer_dependency_present_flag) {
      if (seq_params->max_mlayer_id > 0) {
        avm_wb_write_bit(&wb,
                         seq_params->multi_tlayer_dependency_map_present_flag);
      }
      av2_write_tlayer_dependency_info(&wb, seq_params);
    }
  }

  write_sequence_header(seq_params, &wb, error_info);

  avm_wb_write_bit(&wb, seq_params->film_grain_params_present);
  avm_wb_write_bit(&wb, seq_params->seq_extension_present_flag);
  if (seq_params->seq_extension_present_flag) {
    avm_wb_write_bit(&wb, seq_params->entropy_row_segments);
  }
  av2_add_trailing_bits(&wb);

  size = avm_wb_bytes_written(&wb);
  if (size <= SEQ_HEADER_CACHE_CAPACITY &&
      (error_info == NULL ||
       error_info->error_code == AVM_CODEC_OK)) {
    seq_header_cache.params = *seq_params;
    seq_header_cache.size = size;
    memcpy(seq_header_cache.bytes, dst, size);
    seq_header_cache.valid = 1;
  }
  return size;
}

uint32_t write_multi_frame_header_obu(const MultiFrameHeader *mfh_param,
                                      uint8_t *const dst) {
  struct avm_write_bit_buffer wb = { dst, 0 };
  uint32_t size = 0;

  write_multi_frame_header(mfh_param, &wb);
  avm_wb_write_bit(&wb, mfh_param->mfh_extension_present_flag);
  assert(!mfh_param->mfh_extension_present_flag);
  av2_add_trailing_bits(&wb);

  size = avm_wb_bytes_written(&wb);
  return size;
}

static AVM_INLINE void tile_encode_start(avm_writer *w, uint8_t *dst) {
  w->buffer = dst;
  w->pos = 0;
  w->frame_symbol_count = 0;
  avm_od_ec_enc_reset(&w->ec);
}

static AVM_INLINE void tile_encode_stop(avm_writer *w, size_t dst_capacity) {
  uint32_t bytes = 0;
  unsigned char *const data =
      avm_od_ec_enc_done_to(&w->ec, w->buffer, dst_capacity, &bytes);
  if (data != NULL && data != w->buffer) memcpy(w->buffer, data, bytes);
  w->pos = bytes;
}

static AVM_INLINE size_t tile_dst_capacity(const AV2_COMMON *const cm) {
  return (size_t)cm->width * (size_t)cm->height * 12;
}

typedef struct TilePayloadResult {
  uint8_t *data;
  uint32_t size;
  uint64_t symbols;
  int worker_id;
} TilePayloadResult;

typedef struct TilePackSpan {
  uint8_t *data;
  size_t capacity;
} TilePackSpan;

typedef struct TilePackTask TilePackTask;

// Persistent per-lane writer context.  The AV2_COMP prefix, its range coder
// buffers and its frame counts are allocated once and refreshed on checkout.
typedef struct TilePackLane {
  AV2_COMP *ctx;
  FRAME_COUNTS counts;
  avm_writer w;
  TilePackTask *task;
  TileCoeffPrep *coeff_prep;
  int id;
  int initialized;
} TilePackLane;

typedef struct TileOrderEntry {
  uint64_t score;
  int idx;
} TileOrderEntry;

struct TilePackTask {
  int tile_cols;
  int tile_rows;
  int num_tiles;
  int num_planes;
  int num_filter_classes[MAX_MB_PLANE];
  int *start_qindex;
  int *order;
  int next_order;
  int failed;
  TilePayloadResult *results;
  TilePackSpan *spans;
  MACROBLOCKD last_e_mbd;
  MB_MODE_INFO_EXT_FRAME *last_mbmi_ext_frame;
  CB_COEFF_BUFFER *last_cb_coef_buff;
  int is_segmented;
  CommonContexts *above_contexts;
  FRAME_CONTEXT *segment_tctx;
  const FRAME_CONTEXT *segment_seed;
};

// ---------------------------------------------------------------------------
// R64: per-row delta-Q summaries reduced to tile seeds.
// ---------------------------------------------------------------------------

typedef struct TileQSummaryTask {
  const AV2_COMP *cpi;
  int tile_cols;
  int tile_rows;
  int num_tiles;
  int max_sb_rows;
  int next_job;
  int *row_pos;
  int *row_val;
} TileQSummaryTask;

static int tile_row_find_last_qindex(const AV2_COMP *const cpi,
                                     const TileInfo *const tile, int mi_row,
                                     int *out_qindex) {
  const AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int mib_size = cm->mib_size;
  if (mi_row < tile->mi_row_start || mi_row >= tile->mi_row_end) return 0;
  const int last_sb_col =
      (tile->mi_col_end - 1 - tile->mi_col_start) / mib_size;
  for (int c = last_sb_col; c >= 0; --c) {
    const int mi_col = tile->mi_col_start + c * mib_size;
    if (mi_col >= tile->mi_col_end) continue;
    const MB_MODE_INFO *const mbmi =
        mi_params->mi_grid_base[mi_row * mi_params->mi_stride + mi_col];
    if (mbmi == NULL) continue;
    const BLOCK_SIZE bsize = mbmi->sb_type[PLANE_TYPE_Y];
    int skip = 0;
    const int seg_skip =
        segfeature_active(&cm->seg, mbmi->segment_id, SEG_LVL_SKIP);
    if (frame_is_intra_only(cm)) {
      if (is_intrabc_block(mbmi, SHARED_PART))
        skip = seg_skip ? 1 : mbmi->skip_txfm[0];
    } else if (is_inter_block(mbmi, SHARED_PART) ||
               is_intrabc_block(mbmi, SHARED_PART)) {
      skip = seg_skip ? 1 : mbmi->skip_txfm[0];
    }
    if (bsize != cm->sb_size || skip == 0) {
      *out_qindex = mbmi->current_qindex;
      return 1;
    }
  }
  return 0;
}

static int tile_q_summary_worker_hook(void *arg1, void *arg2) {
  TileQSummaryTask *const task = (TileQSummaryTask *)arg1;
  const AV2_COMP *const cpi = task->cpi;
  const AV2_COMMON *const cm = &cpi->common;
  (void)arg2;
  const int total_jobs = task->num_tiles * task->max_sb_rows;
  for (;;) {
    const int job = __atomic_fetch_add(&task->next_job, 1, __ATOMIC_RELAXED);
    if (job >= total_jobs) break;
    const int tile_idx = job / task->max_sb_rows;
    const int sb_row = job % task->max_sb_rows;
    TileInfo tile;
    av2_tile_set_row(&tile, cm, tile_idx / task->tile_cols);
    av2_tile_set_col(&tile, cm, tile_idx % task->tile_cols);
    const int rows_in_tile =
        (tile.mi_row_end - tile.mi_row_start) >> cm->mib_size_log2;
    if (sb_row >= rows_in_tile) {
      task->row_pos[job] = -1;
      task->row_val[job] = cm->quant_params.base_qindex;
      continue;
    }
    const int mi_row = tile.mi_row_start + sb_row * cm->mib_size;
    int qindex = cm->quant_params.base_qindex;
    if (tile_row_find_last_qindex(cpi, &tile, mi_row, &qindex)) {
      task->row_pos[job] = mi_row;
      task->row_val[job] = qindex;
    } else {
      task->row_pos[job] = -1;
      task->row_val[job] = qindex;
    }
  }
  return 1;
}

// ---------------------------------------------------------------------------
// R61/R62/R63/R65/R66/R69/R70: persistent tile pack cache and session.
// ---------------------------------------------------------------------------

typedef struct TilePlaceTask {
  const TilePayloadResult *results;
  const size_t *offsets;
  uint8_t *dst;
  int start;
  int end;
  int prefix_end;
  int prefix_bytes;
  int varint;
  int next;
} TilePlaceTask;

typedef struct TilePackCache {
  TilePackLane *lanes;
  int num_lanes;
  TilePackSpan *spans;
  int num_spans;
  TilePayloadResult *results;
  int num_results;
  int *start_qindex;
  int *end_qindex;
  int num_qslots;
  int *order;
  TileOrderEntry *order_entries;
  int order_capacity;
  size_t *offsets;
  int offsets_capacity;
  int *q_row_pos;
  int *q_row_val;
  int q_row_capacity;
  TileQSummaryTask q_task;
  TilePackTask task;
  TilePlaceTask place;
  uint64_t *tile_cost;
  int cost_tiles;
  int cost_tile_cols;
  int cost_tile_rows;
  int cost_width;
  int cost_height;
  int session_active;
  int session_joined;
  int session_failed;
  int session_single_tile;
  int session_single_async;
  int session_worker0_pending;
  int session_nworkers;
  int session_aux_first;
  int session_aux_count;
  int session_largest_tile_id;
  unsigned int session_max_tile_size;
  int session_use_coeff_prep;
  int coeff_prep_aux_count;
  int session_segmented;
  CommonContexts seg_above;
  int seg_above_ready;
  int seg_above_rows;
  int seg_above_cols;
  int seg_above_planes;
  FRAME_CONTEXT *segment_tctx;
  int segment_tctx_cap;
  TileCoeffPrep coeff_prep;
} TilePackCache;

static int tile_pack_span_ensure(TilePackSpan *const span, size_t need) {
  if (span->capacity >= need) return 1;
  size_t new_cap = span->capacity ? span->capacity : 16384;
  while (new_cap < need) new_cap *= 2;
  uint8_t *const new_data = (uint8_t *)realloc(span->data, new_cap);
  if (new_data == NULL) return 0;
  span->data = new_data;
  span->capacity = new_cap;
  return 1;
}

static int tile_pack_ensure_cache_arrays(TilePackCache *const cache,
                                         int num_tiles) {
  if (cache->num_spans < num_tiles) {
    TilePackSpan *const new_spans = (TilePackSpan *)realloc(
        cache->spans, (size_t)num_tiles * sizeof(*new_spans));
    if (new_spans == NULL) return 0;
    memset(new_spans + cache->num_spans, 0,
           (size_t)(num_tiles - cache->num_spans) * sizeof(*new_spans));
    cache->spans = new_spans;
    cache->num_spans = num_tiles;
  }
  if (cache->num_results < num_tiles) {
    TilePayloadResult *const new_results = (TilePayloadResult *)realloc(
        cache->results, (size_t)num_tiles * sizeof(*new_results));
    if (new_results == NULL) return 0;
    memset(new_results + cache->num_results, 0,
           (size_t)(num_tiles - cache->num_results) * sizeof(*new_results));
    cache->results = new_results;
    cache->num_results = num_tiles;
  }
  if (cache->num_qslots < num_tiles) {
    int *const new_start = (int *)realloc(
        cache->start_qindex, (size_t)num_tiles * sizeof(*new_start));
    if (new_start == NULL) return 0;
    cache->start_qindex = new_start;
    int *const new_end = (int *)realloc(
        cache->end_qindex, (size_t)num_tiles * sizeof(*new_end));
    if (new_end == NULL) return 0;
    cache->end_qindex = new_end;
    int *const new_order = (int *)realloc(
        cache->order, (size_t)num_tiles * sizeof(*new_order));
    if (new_order == NULL) return 0;
    cache->order = new_order;
    TileOrderEntry *const new_entries = (TileOrderEntry *)realloc(
        cache->order_entries, (size_t)num_tiles * sizeof(*new_entries));
    if (new_entries == NULL) return 0;
    cache->order_entries = new_entries;
    size_t *const new_offsets = (size_t *)realloc(
        cache->offsets, (size_t)num_tiles * sizeof(*new_offsets));
    if (new_offsets == NULL) return 0;
    cache->offsets = new_offsets;
    cache->num_qslots = num_tiles;
    cache->order_capacity = num_tiles;
    cache->offsets_capacity = num_tiles;
  }
  return 1;
}

static int tile_pack_lane_checkout(TilePackCache *const cache, int lane_idx,
                                   AV2_COMP *const cpi) {
  const size_t ctx_size =
      offsetof(AV2_COMP, token_info) + sizeof(((AV2_COMP *)0)->token_info);
  if (cache->num_lanes <= lane_idx) {
    const int new_count = lane_idx + 1;
    TilePackLane *const new_lanes = (TilePackLane *)realloc(
        cache->lanes, (size_t)new_count * sizeof(*new_lanes));
    if (new_lanes == NULL) return 0;
    memset(new_lanes + cache->num_lanes, 0,
           (size_t)(new_count - cache->num_lanes) * sizeof(*new_lanes));
    cache->lanes = new_lanes;
    cache->num_lanes = new_count;
  }
  TilePackLane *const lane = &cache->lanes[lane_idx];
  if (!lane->initialized) {
    lane->ctx = (AV2_COMP *)avm_malloc(ctx_size);
    if (lane->ctx == NULL) return 0;
    memset(lane->ctx, 0, ctx_size);
    avm_od_ec_enc_init(&lane->w.ec, 62025);
    if (lane->w.ec.buf == NULL || lane->w.ec.precarry_buf == NULL) {
      avm_od_ec_enc_clear(&lane->w.ec);
      avm_free(lane->ctx);
      lane->ctx = NULL;
      return 0;
    }
    lane->initialized = 1;
  }
  AV2_COMP *const wc = lane->ctx;
  memset(&lane->counts, 0, sizeof(lane->counts));
  memcpy(&wc->counts, &cpi->counts, sizeof(wc->counts));
  memcpy(&wc->mbmi_ext_info, &cpi->mbmi_ext_info, sizeof(wc->mbmi_ext_info));
  memcpy(&wc->coeff_buffer_base, &cpi->coeff_buffer_base,
         sizeof(wc->coeff_buffer_base));
  memcpy(&wc->common, &cpi->common, sizeof(wc->common));
  memcpy(&wc->enc_seg, &cpi->enc_seg, sizeof(wc->enc_seg));
  memcpy(&wc->tile_data, &cpi->tile_data, sizeof(wc->tile_data));
  memcpy(&wc->token_info, &cpi->token_info, sizeof(wc->token_info));
  const size_t mb_off = offsetof(AV2_COMP, td) + offsetof(ThreadData, mb);
  const size_t x_start = offsetof(MACROBLOCK, e_mbd);
  const size_t x_end = offsetof(MACROBLOCK, cb_coef_buff) +
                       sizeof(((MACROBLOCK *)0)->cb_coef_buff);
  memcpy((uint8_t *)wc + mb_off + x_start,
         (const uint8_t *)cpi + mb_off + x_start, x_end - x_start);
  wc->td.counts = &lane->counts;
  // Reset error state and range coder live state; immutable syntax and
  // pointers were refreshed above.
  wc->common.error.error_code = AVM_CODEC_OK;
  wc->common.error.has_detail = 0;
  wc->common.error.detail[0] = '\0';
  wc->common.error.setjmp = 0;
  wc->td.mb.e_mbd.use_live_entropy_ctx = 0;
  wc->td.mb.e_mbd.live_entropy_ctx_active = 0;
  lane->w.allow_update_cdf = 0;
  lane->w.buffer = NULL;
  lane->w.pos = 0;
  lane->w.frame_symbol_count = 0;
  avm_od_ec_enc_reset(&lane->w.ec);
  return 1;
}

static int tile_pack_bru_all_tiles_active(const AV2_COMP *const cpi,
                                          int num_tiles) {
  const AV2_COMMON *const cm = &cpi->common;
  if (cm->bru.frame_inactive_flag) return 0;
  if (cm->bridge_frame_info.is_bridge_frame) return 0;
  if (!cm->bru.enabled) return 1;
  for (int idx = 0; idx < num_tiles; ++idx) {
    const uint8_t byte = cm->tiles.tile_active_bitmap[idx >> 3];
    if (((byte >> (idx & 7)) & 1) == 0) return 0;
  }
  return 1;
}

static int tile_pack_allowed(const AV2_COMP *const cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  if (cpi->mt_info.workers == NULL || cpi->mt_info.num_workers < 1) return 0;
  if (cm->show_existing_frame) return 0;
  if (cm->features.tip_frame_mode == TIP_FRAME_AS_OUTPUT) return 0;
  if (cm->bru.frame_inactive_flag || cm->bridge_frame_info.is_bridge_frame)
    return 0;
  if (cm->bru.enabled) {
    const int num_tiles = cm->tiles.cols * cm->tiles.rows;
    if (!tile_pack_bru_all_tiles_active(cpi, num_tiles)) return 0;
  }
  return 1;
}

static int tile_order_compare(const void *a, const void *b) {
  const TileOrderEntry *const ea = (const TileOrderEntry *)a;
  const TileOrderEntry *const eb = (const TileOrderEntry *)b;
  if (ea->score != eb->score) return ea->score < eb->score ? 1 : -1;
  return ea->idx - eb->idx;
}

static void tile_pack_build_order(TilePackCache *const cache,
                                  const AV2_COMP *const cpi, int num_tiles,
                                  int tile_cols, int tile_rows) {
  const AV2_COMMON *const cm = &cpi->common;
  const int have_history =
      cache->cost_tiles == num_tiles &&
      cache->cost_tile_cols == tile_cols &&
      cache->cost_tile_rows == tile_rows &&
      cache->cost_width == cm->width && cache->cost_height == cm->height;
  for (int idx = 0; idx < num_tiles; ++idx) {
    const int tr = idx / tile_cols;
    const int tc = idx % tile_cols;
    TileInfo tile;
    av2_tile_set_row(&tile, cm, tr);
    av2_tile_set_col(&tile, cm, tc);
    const uint64_t area =
        (uint64_t)(tile.mi_row_end - tile.mi_row_start) *
        (uint64_t)(tile.mi_col_end - tile.mi_col_start);
    uint64_t token_hint = 0;
    const TokenList *const tplist = cpi->token_info.tplist[tr][tc];
    if (tplist != NULL) {
      const int sb_rows =
          (tile.mi_row_end - tile.mi_row_start) >> cm->mib_size_log2;
      for (int r = 0; r < sb_rows; ++r)
        token_hint += (uint64_t)tplist[r].count + tplist[r].count_chroma;
    }
    uint64_t score = area + token_hint * 256;
    if (have_history && cache->tile_cost[idx] > 0) {
      score = cache->tile_cost[idx] * 256 + token_hint;
    }
    cache->order_entries[idx].score = score;
    cache->order_entries[idx].idx = idx;
  }
  qsort(cache->order_entries, (size_t)num_tiles, sizeof(*cache->order_entries),
        tile_order_compare);
  for (int i = 0; i < num_tiles; ++i)
    cache->order[i] = cache->order_entries[i].idx;
}

static void tile_compute_start_qindex(TilePackCache *const cache,
                                      AV2_COMP *const cpi, int num_tiles) {
  const AV2_COMMON *const cm = &cpi->common;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  int cur_qindex = cpi->td.mb.e_mbd.current_base_qindex;
  if (!cm->delta_q_info.delta_q_present_flag) {
    for (int idx = 0; idx < num_tiles; ++idx)
      cache->start_qindex[idx] = cur_qindex;
    return;
  }
  if (num_tiles <= 1) {
    cache->start_qindex[0] = cur_qindex;
    if (num_tiles == 1) {
      TileInfo tile;
      av2_tile_set_row(&tile, cm, 0);
      av2_tile_set_col(&tile, cm, 0);
      int q = cm->quant_params.base_qindex;
      for (int mi_row = tile.mi_row_start; mi_row < tile.mi_row_end;
           mi_row += cm->mib_size) {
        int rq;
        if (tile_row_find_last_qindex(cpi, &tile, mi_row, &rq)) q = rq;
      }
      cache->end_qindex[0] = q;
    }
    return;
  }
  int max_sb_rows = 0;
  for (int idx = 0; idx < num_tiles; ++idx) {
    TileInfo tile;
    av2_tile_set_row(&tile, cm, idx / tile_cols);
    av2_tile_set_col(&tile, cm, idx % tile_cols);
    const int rows = (tile.mi_row_end - tile.mi_row_start) >> cm->mib_size_log2;
    if (rows > max_sb_rows) max_sb_rows = rows;
  }
  const int need = num_tiles * max_sb_rows;
  if (cache->q_row_capacity < need) {
    int *const new_pos = (int *)realloc(
        cache->q_row_pos, (size_t)need * sizeof(*new_pos));
    if (new_pos == NULL) {
      // Fall back to serial summary below.
    } else {
      cache->q_row_pos = new_pos;
      int *const new_val = (int *)realloc(
          cache->q_row_val, (size_t)need * sizeof(*new_val));
      if (new_val == NULL) {
        // Keep old capacity; fallback serial.
      } else {
        cache->q_row_val = new_val;
        cache->q_row_capacity = need;
      }
    }
  }
  int used_parallel = 0;
  if (cpi->mt_info.workers != NULL && cpi->mt_info.num_workers > 1 &&
      need >= 4 && cache->q_row_capacity >= need) {
    TileQSummaryTask *const task = &cache->q_task;
    task->cpi = cpi;
    task->tile_cols = tile_cols;
    task->tile_rows = tile_rows;
    task->num_tiles = num_tiles;
    task->max_sb_rows = max_sb_rows;
    task->next_job = 0;
    task->row_pos = cache->q_row_pos;
    task->row_val = cache->q_row_val;
    int nworkers = AVMMIN(cpi->mt_info.num_workers, need);
    if (nworkers < 1) nworkers = 1;
    while (nworkers > 1 &&
           cpi->mt_info.workers[nworkers - 1].status_ != OK)
      --nworkers;
    if (nworkers > 1) {
      const AVxWorkerInterface *const winterface = avm_get_worker_interface();
      AVxWorker *const workers = cpi->mt_info.workers;
      for (int i = 1; i < nworkers; ++i) {
        AVxWorker *const worker = &workers[i];
        worker->hook = tile_q_summary_worker_hook;
        worker->data1 = task;
        worker->data2 = NULL;
        worker->had_error = 0;
        winterface->launch(worker);
      }
      {
        AVxWorker *const worker = &workers[0];
        worker->hook = tile_q_summary_worker_hook;
        worker->data1 = task;
        worker->data2 = NULL;
        worker->had_error = 0;
        winterface->execute(worker);
      }
      int had_error = workers[0].had_error;
      for (int i = 1; i < nworkers; ++i)
        if (!winterface->sync(&workers[i])) had_error = 1;
      used_parallel = !had_error;
    }
  }
  if (used_parallel) {
    const int base_q = cm->quant_params.base_qindex;
    for (int idx = 0; idx < num_tiles; ++idx) {
      int best_pos = -1;
      int best_val = base_q;
      for (int r = 0; r < max_sb_rows; ++r) {
        const int job = idx * max_sb_rows + r;
        if (cache->q_row_pos[job] > best_pos) {
          best_pos = cache->q_row_pos[job];
          best_val = cache->q_row_val[job];
        }
      }
      cache->end_qindex[idx] = best_val;
    }
  } else {
    for (int idx = 0; idx < num_tiles; ++idx) {
      TileInfo tile;
      av2_tile_set_row(&tile, cm, idx / tile_cols);
      av2_tile_set_col(&tile, cm, idx % tile_cols);
      int q = cm->quant_params.base_qindex;
      for (int mi_row = tile.mi_row_start; mi_row < tile.mi_row_end;
           mi_row += cm->mib_size) {
        int rq;
        if (tile_row_find_last_qindex(cpi, &tile, mi_row, &rq)) q = rq;
      }
      cache->end_qindex[idx] = q;
    }
  }
  cur_qindex = cpi->td.mb.e_mbd.current_base_qindex;
  for (int idx = 0; idx < num_tiles; ++idx) {
    cache->start_qindex[idx] = cur_qindex;
    cur_qindex = cache->end_qindex[idx];
  }
}

static int tile_payload_worker_hook(void *arg1, void *arg2) {
  TilePackLane *const lane = (TilePackLane *)arg1;
  TilePackTask *const task = lane->task;
  AV2_COMP *const wc = lane->ctx;
  (void)arg2;
  for (;;) {
    if (__atomic_load_n(&task->failed, __ATOMIC_ACQUIRE)) break;
    const int order_pos =
        __atomic_fetch_add(&task->next_order, 1, __ATOMIC_RELAXED);
    if (order_pos >= task->num_tiles) break;
    const int idx = task->order[order_pos];
    AV2_COMMON *const cm = &wc->common;
    TileDataEnc *const this_tile =
        &wc->tile_data[task->is_segmented ? 0 : idx];
    const int tile_row = task->is_segmented ? 0 : idx / task->tile_cols;
    const int tile_col = task->is_segmented ? 0 : idx % task->tile_cols;
    TileInfo tile_info;
    avm_writer *const w = &lane->w;
    if (task->is_segmented) {
      wc->common.above_contexts = *task->above_contexts;
      wc->td.mb.e_mbd.tile_ctx = &task->segment_tctx[idx];
      *wc->td.mb.e_mbd.tile_ctx = *task->segment_seed;
      wc->td.mb.e_mbd.current_base_qindex = task->start_qindex[idx];
      av2_reset_loop_restoration(&wc->td.mb.e_mbd, 0, task->num_planes,
                                 task->num_filter_classes);
      const int sb_rows =
          (cm->mi_params.mi_rows + cm->mib_size - 1) >> cm->mib_size_log2;
      int sb_start, sb_end;
      av2_entropy_segment_sb_rows(sb_rows, task->num_tiles, idx, &sb_start,
                                   &sb_end);
      TileInfo seg_tile;
      memset(&seg_tile, 0, sizeof(seg_tile));
      seg_tile.mi_row_start = sb_start * cm->mib_size;
      seg_tile.mi_row_end = AVMMIN(sb_end * cm->mib_size, cm->mi_params.mi_rows);
      seg_tile.mi_col_start = 0;
      seg_tile.mi_col_end = cm->mi_params.mi_cols;
      seg_tile.tile_active_mode = this_tile->tile_info.tile_active_mode;
      seg_tile.tile_row = idx;
      w->allow_update_cdf = !cm->features.disable_cdf_update;
      wc->td.mb.e_mbd.use_live_entropy_ctx = 1;
      tile_encode_start(w, NULL);
      tl_tile_coeff_prep = NULL;
      write_modes_range(wc, &seg_tile, w, 0, 0, 0, seg_tile.mi_row_start,
                        seg_tile.mi_row_end, idx);
      wc->td.mb.e_mbd.use_live_entropy_ctx = 0;
    } else {
      av2_tile_set_row(&tile_info, cm, tile_row);
      av2_tile_set_col(&tile_info, cm, tile_col);
      wc->td.mb.e_mbd.tile_ctx = &this_tile->tctx;
      wc->td.mb.e_mbd.current_base_qindex = task->start_qindex[idx];
      av2_reset_loop_restoration(&wc->td.mb.e_mbd, 0, task->num_planes,
                                 task->num_filter_classes);
      tile_info.tile_active_mode = this_tile->tile_info.tile_active_mode;
      w->allow_update_cdf = !cm->features.disable_cdf_update;
      tile_encode_start(w, NULL);
      if (!cm->bru.frame_inactive_flag &&
          !cm->bridge_frame_info.is_bridge_frame) {
        tl_tile_coeff_prep = lane->coeff_prep;
        write_modes(wc, &tile_info, w, tile_row, tile_col);
        tl_tile_coeff_prep = NULL;
      }
    }
    TilePackSpan *const span = &task->spans[idx];
    const size_t bound = (size_t)w->ec.offs + 32;
    if (!tile_pack_span_ensure(span, bound)) {
      __atomic_store_n(&task->failed, 1, __ATOMIC_RELEASE);
      return 0;
    }
    uint32_t bytes = 0;
    unsigned char *data = avm_od_ec_enc_done_to(&w->ec, span->data,
                                                span->capacity, &bytes);
    if (data == NULL) {
      __atomic_store_n(&task->failed, 1, __ATOMIC_RELEASE);
      return 0;
    }
    if (data != span->data) {
      if (!tile_pack_span_ensure(span, bytes)) {
        __atomic_store_n(&task->failed, 1, __ATOMIC_RELEASE);
        return 0;
      }
      memcpy(span->data, data, bytes);
    }
    if (wc->common.error.error_code != AVM_CODEC_OK ||
        bytes < AV2_MIN_TILE_SIZE_BYTES) {
      __atomic_store_n(&task->failed, 1, __ATOMIC_RELEASE);
      return 0;
    }
    w->pos = bytes;
    TilePayloadResult *const res = &task->results[idx];
    res->data = span->data;
    res->size = bytes;
    res->symbols = w->frame_symbol_count;
    res->worker_id = lane->id;
    if (idx == task->num_tiles - 1) {
      task->last_e_mbd = wc->td.mb.e_mbd;
      task->last_mbmi_ext_frame = wc->td.mb.mbmi_ext_frame;
      task->last_cb_coef_buff = wc->td.mb.cb_coef_buff;
    }
  }
  return 1;
}

static TilePackCache *tile_pack_cache_get(AV2_COMP *const cpi) {
  if (cpi->tile_pack_cache == NULL) {
    TilePackCache *const cache = (TilePackCache *)calloc(1, sizeof(*cache));
    if (cache == NULL) return NULL;
    cpi->tile_pack_cache = cache;
  }
  return (TilePackCache *)cpi->tile_pack_cache;
}

void av2_free_tile_pack_cache(AV2_COMP *cpi) {
  if (cpi == NULL || cpi->tile_pack_cache == NULL) return;
  TilePackCache *const cache = (TilePackCache *)cpi->tile_pack_cache;
  tile_coeff_prep_free_rows(&cache->coeff_prep);
  if (cache->lanes != NULL) {
    for (int i = 0; i < cache->num_lanes; ++i) {
      if (cache->lanes[i].initialized) {
        avm_od_ec_enc_clear(&cache->lanes[i].w.ec);
        avm_free(cache->lanes[i].ctx);
      }
    }
    free(cache->lanes);
  }
  if (cache->spans != NULL) {
    for (int i = 0; i < cache->num_spans; ++i) free(cache->spans[i].data);
    free(cache->spans);
  }
  free(cache->results);
  free(cache->start_qindex);
  free(cache->end_qindex);
  free(cache->order);
  free(cache->order_entries);
  free(cache->offsets);
  free(cache->q_row_pos);
  free(cache->q_row_val);
  free(cache->tile_cost);
  if (cache->seg_above_ready)
    av2_free_above_context_buffers(&cache->seg_above);
  free(cache->segment_tctx);
  free(cache);
  cpi->tile_pack_cache = NULL;
}

// ---------------------------------------------------------------------------
// R67 single-tile coefficient preparation driver.
// ---------------------------------------------------------------------------

static int tile_pack_start_coeff_prep(TilePackCache *const cache,
                                      AV2_COMP *const cpi, int max_workers) {
  TileCoeffPrep *const prep = &cache->coeff_prep;
  const AV2_COMMON *const cm = &cpi->common;
  if (!coeff_prep_can_use(cm) || max_workers < 1) return 0;
  if (cm->tiles.cols != 1 || cm->tiles.rows != 1) return 0;
  TileInfo tile;
  av2_tile_set_row(&tile, cm, 0);
  av2_tile_set_col(&tile, cm, 0);
  const int sb_rows = (tile.mi_row_end - tile.mi_row_start) >> cm->mib_size_log2;
  if (sb_rows < 2) return 0;
  memset(prep, 0, sizeof(*prep));
  prep->cpi = cpi;
  prep->tile_storage = tile;
  prep->tile = &prep->tile_storage;
  prep->tile_row = 0;
  prep->tile_col = 0;
  prep->sb_rows = sb_rows;
  prep->next_row = 0;
  prep->active_row = -1;
  prep->rows = (CoeffPrepRow *)calloc((size_t)sb_rows,
                                      sizeof(*prep->rows));
  if (prep->rows == NULL) return 0;
  prep->base_xd = cpi->td.mb.e_mbd;
  const int naux = AVMMIN(max_workers, sb_rows);
  if (naux <= 0) {
    tile_coeff_prep_free_rows(prep);
    return 0;
  }
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  AVxWorker *const workers = cpi->mt_info.workers;
  int launched = 0;
  for (int i = 0; i < naux; ++i) {
    AVxWorker *const worker = &workers[2 + i];
    if (worker->status_ != OK) break;
    worker->hook = tile_coeff_prep_worker_hook;
    worker->data1 = prep;
    worker->data2 = NULL;
    worker->had_error = 0;
    winterface->launch(worker);
    ++launched;
  }
  if (launched == 0) {
    tile_coeff_prep_free_rows(prep);
    return 0;
  }
  cache->coeff_prep_aux_count = launched;
  cache->session_use_coeff_prep = 1;
  tl_tile_coeff_prep = NULL;
  return 1;
}

static int tile_pack_session_begin_internal(AV2_COMP *const cpi) {
  TilePackCache *const cache = tile_pack_cache_get(cpi);
  if (cache == NULL) return 0;
  cache->session_active = 0;
  cache->session_joined = 0;
  cache->session_failed = 0;
  cache->session_single_tile = 0;
  cache->session_single_async = 0;
  cache->session_worker0_pending = 0;
  cache->session_nworkers = 0;
  cache->session_aux_first = 1;
  cache->session_aux_count = 0;
  cache->session_largest_tile_id = 0;
  cache->session_max_tile_size = 0;
  cache->session_use_coeff_prep = 0;
  cache->coeff_prep_aux_count = 0;
  cache->session_segmented = 0;
  AV2_COMMON *const cm = &cpi->common;
  if (!tile_pack_allowed(cpi)) return 0;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  const int num_tiles = tile_cols * tile_rows;
  if (num_tiles < 1) return 0;
  const int num_planes = av2_num_planes(cm);
  const int seg_count =
      (num_tiles == 1 && cm->features.entropy_row_segments)
          ? cm->features.entropy_row_segments_count
          : 1;
  const int is_segmented = num_tiles == 1 && seg_count > 1;
  const int job_count = is_segmented ? seg_count : num_tiles;
  if (!tile_pack_ensure_cache_arrays(cache, job_count)) return 0;
  cache->session_segmented = is_segmented;
  if (is_segmented) {
    const int sb_rows =
        (cm->mi_params.mi_rows + cm->mib_size - 1) >> cm->mib_size_log2;
    if (seg_count > sb_rows || seg_count > MAX_TILE_ROWS) return 0;
    if (!cache->seg_above_ready || cache->seg_above_rows != seg_count ||
        cache->seg_above_cols != cm->mi_params.mi_cols ||
        cache->seg_above_planes != num_planes) {
      if (cache->seg_above_ready)
        av2_free_above_context_buffers(&cache->seg_above);
      memset(&cache->seg_above, 0, sizeof(cache->seg_above));
      if (av2_alloc_above_context_buffers(&cache->seg_above, seg_count,
                                          cm->mi_params.mi_cols, num_planes))
        return 0;
      cache->seg_above_ready = 1;
      cache->seg_above_rows = seg_count;
      cache->seg_above_cols = cm->mi_params.mi_cols;
      cache->seg_above_planes = num_planes;
    }
    if (cache->segment_tctx_cap < seg_count) {
      FRAME_CONTEXT *const new_ctx = (FRAME_CONTEXT *)realloc(
          cache->segment_tctx, (size_t)seg_count * sizeof(*new_ctx));
      if (new_ctx == NULL) return 0;
      cache->segment_tctx = new_ctx;
      cache->segment_tctx_cap = seg_count;
    }
    const int base_q = cpi->td.mb.e_mbd.current_base_qindex;
    for (int idx = 0; idx < seg_count; ++idx) {
      cache->start_qindex[idx] = base_q;
      cache->order[idx] = idx;
      cache->results[idx].data = NULL;
      cache->results[idx].size = 0;
      cache->results[idx].symbols = 0;
      cache->results[idx].worker_id = -1;
    }
  } else {
    tile_compute_start_qindex(cache, cpi, num_tiles);
    tile_pack_build_order(cache, cpi, num_tiles, tile_cols, tile_rows);
    for (int idx = 0; idx < num_tiles; ++idx) {
      cache->results[idx].data = NULL;
      cache->results[idx].size = 0;
      cache->results[idx].symbols = 0;
      cache->results[idx].worker_id = -1;
    }
  }
  TilePackTask *const task = &cache->task;
  memset(task, 0, sizeof(*task));
  task->tile_cols = tile_cols;
  task->tile_rows = tile_rows;
  task->num_tiles = job_count;
  task->is_segmented = is_segmented;
  if (is_segmented) {
    task->above_contexts = &cache->seg_above;
    task->segment_tctx = cache->segment_tctx;
    task->segment_seed = cm->fc;
  }
  task->num_planes = num_planes;
  for (int p = 0; p < num_planes; ++p)
    task->num_filter_classes[p] = cm->rst_info[p].num_filter_classes;
  task->start_qindex = cache->start_qindex;
  task->order = cache->order;
  task->next_order = 0;
  task->failed = 0;
  task->results = cache->results;
  task->spans = cache->spans;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  AVxWorker *const workers = cpi->mt_info.workers;
  const int max_workers = cpi->mt_info.num_workers;
  if (num_tiles == 1) {
    cache->session_single_tile = 1;
    if (!tile_pack_lane_checkout(cache, 0, cpi)) return 0;
    cache->lanes[0].task = task;
    cache->lanes[0].coeff_prep = NULL;
    cache->lanes[0].id = 0;
    cache->session_nworkers = 1;
    if (max_workers >= 2) {
      // Writer runs on worker 1 while the controller builds headers/metadata.
      if (!is_segmented &&
          !tile_pack_start_coeff_prep(cache, cpi, max_workers - 2)) {
        cache->session_use_coeff_prep = 0;
      }
      cache->lanes[0].coeff_prep = cache->session_use_coeff_prep
                                       ? &cache->coeff_prep
                                       : NULL;
      AVxWorker *const worker = &workers[1];
      worker->hook = tile_payload_worker_hook;
      worker->data1 = &cache->lanes[0];
      worker->data2 = NULL;
      worker->had_error = 0;
      winterface->launch(worker);
      cache->session_single_async = 1;
      cache->session_aux_first = 1;
      cache->session_aux_count = 1;
    } else {
      cache->session_worker0_pending = 1;
    }
  } else {
    int nworkers = AVMMIN(max_workers, num_tiles);
    if (nworkers < 1) nworkers = 1;
    for (int i = 0; i < nworkers; ++i) {
      if (!tile_pack_lane_checkout(cache, i, cpi)) return 0;
      cache->lanes[i].task = task;
      cache->lanes[i].coeff_prep = NULL;
      cache->lanes[i].id = i;
    }
    cache->session_nworkers = nworkers;
    // Launch auxiliaries now; lane 0 (worker 0) participates when headers and
    // metadata have been submitted on the controller.
    for (int i = 1; i < nworkers; ++i) {
      AVxWorker *const worker = &workers[i];
      worker->hook = tile_payload_worker_hook;
      worker->data1 = &cache->lanes[i];
      worker->data2 = NULL;
      worker->had_error = 0;
      winterface->launch(worker);
    }
    cache->session_aux_first = 1;
    cache->session_aux_count = nworkers - 1;
    cache->session_worker0_pending = 1;
  }
  cache->session_active = 1;
  return 1;
}

static int tile_pack_session_begin(AV2_COMP *const cpi) {
  return tile_pack_session_begin_internal(cpi);
}

static int tile_pack_session_join(AV2_COMP *const cpi) {
  TilePackCache *const cache = (TilePackCache *)cpi->tile_pack_cache;
  if (cache == NULL || !cache->session_active) return 1;
  if (cache->session_joined) return !cache->session_failed;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  AVxWorker *const workers = cpi->mt_info.workers;
  int had_error = 0;
  if (cache->session_worker0_pending) {
    AVxWorker *const worker = &workers[0];
    worker->hook = tile_payload_worker_hook;
    worker->data1 = &cache->lanes[0];
    worker->data2 = NULL;
    worker->had_error = 0;
    winterface->execute(worker);
    if (worker->had_error) had_error = 1;
  }
  for (int i = 0; i < cache->session_aux_count; ++i) {
    AVxWorker *const worker = &workers[cache->session_aux_first + i];
    if (!winterface->sync(worker)) had_error = 1;
  }
  for (int i = 0; i < cache->coeff_prep_aux_count; ++i) {
    AVxWorker *const worker = &workers[2 + i];
    if (!winterface->sync(worker)) had_error = 1;
  }
  tile_coeff_prep_free_rows(&cache->coeff_prep);
  cache->coeff_prep_aux_count = 0;
  cache->session_use_coeff_prep = 0;
  tl_tile_coeff_prep = NULL;
  const int failed =
      had_error || __atomic_load_n(&cache->task.failed, __ATOMIC_ACQUIRE);
  if (failed) {
    cache->session_failed = 1;
    cache->session_joined = 1;
    return 0;
  }
  AV2_COMMON *const cm = &cpi->common;
  unsigned int max_tile_size = 0;
  int largest_tile_idx = 0;
  for (int idx = 0; idx < cache->task.num_tiles; ++idx) {
    const TilePayloadResult *const res = &cache->results[idx];
    if (res->data == NULL || res->size < AV2_MIN_TILE_SIZE_BYTES) {
      cache->session_failed = 1;
      cache->session_joined = 1;
      return 0;
    }
    if (res->size > max_tile_size) {
      max_tile_size = res->size;
      largest_tile_idx = idx;
    }
    if (!av2_encoder_decoder_model_accumulate_frame_symbols(
            &cm->features.frame_symbol_count, res->symbols)) {
      cpi->dm_frame_symbol_count_overflow = true;
    }
  }
  cache->session_largest_tile_id = largest_tile_idx;
  cache->session_max_tile_size = max_tile_size;
  const int lanes_used = cache->session_nworkers;
  for (int w = 0; w < lanes_used; ++w)
    av2_accumulate_frame_counts(cpi->td.counts, &cache->lanes[w].counts);
  cpi->td.mb.e_mbd = cache->task.last_e_mbd;
  cpi->td.mb.mbmi_ext_frame = cache->task.last_mbmi_ext_frame;
  cpi->td.mb.cb_coef_buff = cache->task.last_cb_coef_buff;
  if (cache->task.is_segmented) {
    cpi->tile_data[0].tctx = cache->segment_tctx[0];
  }
  // Record historical symbol volume for the next frame's schedule.
  const int num_tiles = cache->task.is_segmented ? 0 : cache->task.num_tiles;
  if (num_tiles > 0) {
    if (cache->cost_tiles < num_tiles) {
      uint64_t *const new_cost = (uint64_t *)realloc(
          cache->tile_cost, (size_t)num_tiles * sizeof(*new_cost));
      if (new_cost != NULL) {
        cache->tile_cost = new_cost;
        cache->cost_tiles = num_tiles;
      }
    }
    if (cache->cost_tiles >= num_tiles) {
      for (int idx = 0; idx < num_tiles; ++idx) {
        cache->tile_cost[idx] =
            (uint64_t)cache->results[idx].size * 8 +
            cache->results[idx].symbols;
      }
      cache->cost_tiles = num_tiles;
      cache->cost_tile_cols = cache->task.tile_cols;
      cache->cost_tile_rows = cache->task.tile_rows;
      cache->cost_width = cm->width;
      cache->cost_height = cm->height;
    }
  }
  cache->session_joined = 1;
  return 1;
}

static void tile_pack_session_end(AV2_COMP *const cpi) {
  TilePackCache *const cache = (TilePackCache *)cpi->tile_pack_cache;
  if (cache == NULL) return;
  if (cache->session_active && !cache->session_joined)
    (void)tile_pack_session_join(cpi);
  if (cache->session_active) {
    tile_coeff_prep_free_rows(&cache->coeff_prep);
  }
  cache->session_active = 0;
  cache->session_joined = 0;
  cache->session_worker0_pending = 0;
  cache->session_single_async = 0;
  cache->session_aux_count = 0;
  cache->coeff_prep_aux_count = 0;
  cache->session_use_coeff_prep = 0;
  tl_tile_coeff_prep = NULL;
}

static int tile_place_worker_hook(void *arg1, void *arg2) {
  TilePlaceTask *const task = (TilePlaceTask *)arg1;
  (void)arg2;
  const int count = task->end - task->start + 1;
  for (;;) {
    const int j = __atomic_fetch_add(&task->next, 1, __ATOMIC_RELAXED);
    if (j >= count) break;
    const int idx = task->start + j;
    const TilePayloadResult *const res = &task->results[idx];
    if (idx < task->prefix_end) {
      uint8_t *const p = task->dst + task->offsets[idx] - task->prefix_bytes;
      if (task->varint) {
        mem_put_varsize(p, task->prefix_bytes,
                        (int)(res->size - AV2_MIN_TILE_SIZE_BYTES));
      } else {
        mem_put_le32(p, res->size - AV2_MIN_TILE_SIZE_BYTES);
      }
    }
    memcpy(task->dst + task->offsets[idx], res->data, res->size);
  }
  return 1;
}

static uint32_t tile_pack_session_emit_group(
    AV2_COMP *const cpi, uint8_t *const dst,
    struct avm_write_bit_buffer *saved_wb, int num_tgs, int start_tile_idx,
    int end_tile_idx, int *const largest_tile_id, size_t dst_capacity) {
  TilePackCache *const cache = (TilePackCache *)cpi->tile_pack_cache;
  AV2_COMMON *const cm = &cpi->common;
  const CommonTileParams *const tiles = &cm->tiles;
  if (cache->session_segmented) {
    const int nseg = cache->task.num_tiles;
    if (nseg < 2 || nseg > MAX_TILE_ROWS) return 0;
    size_t need = 1 + (size_t)(nseg - 1) * 4;
    for (int s = 0; s < nseg; ++s) {
      const TilePayloadResult *const res = &cache->results[s];
      if (res->data == NULL || res->size < AV2_MIN_TILE_SIZE_BYTES) return 0;
      if (res->size > dst_capacity - need) return 0;
      need += res->size;
    }
    if (need > dst_capacity) return 0;
    uint8_t *p = dst;
    *p++ = (uint8_t)nseg;
    for (int s = 0; s < nseg - 1; ++s) {
      mem_put_le32(p, cache->results[s].size);
      p += 4;
    }
    for (int s = 0; s < nseg; ++s) {
      memcpy(p, cache->results[s].data, cache->results[s].size);
      p += cache->results[s].size;
    }
    *largest_tile_id = 0;
    return (uint32_t)(p - dst);
  }
  const int num_tiles = cache->task.num_tiles;
  if (num_tiles == 1) {
    const TilePayloadResult *const res = &cache->results[0];
    if (res->data == NULL || res->size > dst_capacity) return 0;
    memcpy(dst, res->data, res->size);
    *largest_tile_id = 0;
    return res->size;
  }
  *largest_tile_id = cache->session_largest_tile_id;
  int prefix_end;
  int prefix_bytes;
  int varint;
  if (num_tgs == 1 && start_tile_idx == 0 && end_tile_idx >= num_tiles - 1) {
    prefix_end = num_tiles - 1;
    varint = 1;
    prefix_bytes = choose_size_bytes(cache->session_max_tile_size, 0);
    if (prefix_bytes < 1 || prefix_bytes > 4) return 0;
  } else {
    prefix_end = end_tile_idx;
    varint = 0;
    prefix_bytes = 4;
  }
  size_t wpos = 0;
  for (int idx = start_tile_idx; idx <= end_tile_idx; ++idx) {
    const TilePayloadResult *const res = &cache->results[idx];
    if (res->data == NULL || res->size < AV2_MIN_TILE_SIZE_BYTES) return 0;
    if (idx < prefix_end) {
      if (wpos + (size_t)prefix_bytes > dst_capacity) return 0;
      wpos += (size_t)prefix_bytes;
    }
    cache->offsets[idx] = wpos;
    if (res->size > dst_capacity - wpos) return 0;
    wpos += res->size;
  }
  if (tiles->cols * tiles->rows > 1 &&
      cm->features.tip_frame_mode != TIP_FRAME_AS_OUTPUT) {
    if (!cm->seq_params.enable_avg_cdf || !cm->seq_params.avg_cdf_type) {
      avm_wb_overwrite_literal(saved_wb, cache->session_largest_tile_id,
                               tiles->log2_cols + tiles->log2_rows);
    }
    if (num_tgs == 1) {
      avm_wb_overwrite_literal(saved_wb, prefix_bytes - 1, 2);
    }
  }
  TilePlaceTask *const place = &cache->place;
  memset(place, 0, sizeof(*place));
  place->results = cache->results;
  place->offsets = cache->offsets;
  place->dst = dst;
  place->start = start_tile_idx;
  place->end = end_tile_idx;
  place->prefix_end = prefix_end;
  place->prefix_bytes = prefix_bytes;
  place->varint = varint;
  place->next = 0;
  const int count = end_tile_idx - start_tile_idx + 1;
  int placed_parallel = 0;
  if (count > 1 && cpi->mt_info.workers != NULL &&
      cpi->mt_info.num_workers > 1) {
    const AVxWorkerInterface *const winterface = avm_get_worker_interface();
    AVxWorker *const workers = cpi->mt_info.workers;
    int nworkers = AVMMIN(cpi->mt_info.num_workers, count);
    while (nworkers > 1 &&
           workers[nworkers - 1].status_ != OK)
      --nworkers;
    if (nworkers > 1) {
      for (int i = 1; i < nworkers; ++i) {
        AVxWorker *const worker = &workers[i];
        worker->hook = tile_place_worker_hook;
        worker->data1 = place;
        worker->data2 = NULL;
        worker->had_error = 0;
        winterface->launch(worker);
      }
      AVxWorker *const worker = &workers[0];
      worker->hook = tile_place_worker_hook;
      worker->data1 = place;
      worker->data2 = NULL;
      worker->had_error = 0;
      winterface->execute(worker);
      int had_error = worker->had_error;
      for (int i = 1; i < nworkers; ++i)
        if (!winterface->sync(&workers[i])) had_error = 1;
      placed_parallel = !had_error;
    }
  }
  if (!placed_parallel) {
    place->next = 0;
    tile_place_worker_hook(place, NULL);
  }
  return (uint32_t)wpos;
}

static __attribute__((noinline)) uint32_t write_tilegroup_payload_multi(
    AV2_COMP *const cpi, uint8_t *const dst,
    struct avm_write_bit_buffer *saved_wb, int num_tgs, int start_tile_idx,
    int end_tile_idx, int *const largest_tile_id,
    const int *const num_filter_classes, int num_planes,
    size_t dst_capacity) {
  AV2_COMMON *const cm = &cpi->common;
  const CommonTileParams *const tiles = &cm->tiles;
  avm_writer mode_bc;
  avm_od_ec_enc_init(&mode_bc.ec, 62025);
  int tile_row, tile_col;
  // Store the location and size of each tile's data in the bitstream:
  TileBufferEnc tile_buffers[MAX_TILE_ROWS][MAX_TILE_COLS];
  uint32_t total_size = 0;
  const int tile_cols = tiles->cols;
  const int tile_rows = tiles->rows;
  unsigned int max_tile_size = 0;
  unsigned int max_tile_col_size = 0;

  *largest_tile_id = 0;

  int separate_tile_spans =
      tile_cols * tile_rows > 1 && num_tgs == 1 &&
      cm->features.tip_frame_mode != TIP_FRAME_AS_OUTPUT;
  uint8_t *tile_scratch = NULL;
  if (separate_tile_spans) {
    tile_scratch = (uint8_t *)avm_malloc(dst_capacity);
    if (!tile_scratch) separate_tile_spans = 0;
  }
  uint8_t *const tile_dst = separate_tile_spans ? tile_scratch : dst;
  uint8_t *const tile_data_start = tile_dst;
  int tile_idx = 0;
  for (tile_row = 0; tile_row < tile_rows; tile_row++) {
    TileInfo tile_info;
    av2_tile_set_row(&tile_info, cm, tile_row);

    for (tile_col = 0; tile_col < tile_cols; tile_col++) {
      tile_idx = tile_row * tile_cols + tile_col;
      if (tile_idx < start_tile_idx)
        continue;
      else if (tile_idx > end_tile_idx)
        break;
      TileBufferEnc *const buf = &tile_buffers[tile_row][tile_col];
      TileDataEnc *this_tile = &cpi->tile_data[tile_idx];

      av2_tile_set_col(&tile_info, cm, tile_col);
      buf->data = tile_dst + total_size;
      if (tile_idx < end_tile_idx) total_size += 4;

      cpi->td.mb.e_mbd.tile_ctx = &this_tile->tctx;
      mode_bc.allow_update_cdf = !cm->features.disable_cdf_update;
      av2_reset_loop_restoration(&cpi->td.mb.e_mbd, 0, num_planes,
                                 num_filter_classes);
      tile_info.tile_active_mode = this_tile->tile_info.tile_active_mode;
      tile_encode_start(&mode_bc, tile_dst + total_size);
      if (!cm->bru.frame_inactive_flag &&
          !cm->bridge_frame_info.is_bridge_frame)
        write_modes(cpi, &tile_info, &mode_bc, tile_row, tile_col);
      tile_encode_stop(&mode_bc, dst_capacity > total_size
                                      ? dst_capacity - total_size
                                      : 0);
      if (!av2_encoder_decoder_model_accumulate_frame_symbols(
              &cm->features.frame_symbol_count, mode_bc.frame_symbol_count)) {
        cpi->dm_frame_symbol_count_overflow = true;
      }
      unsigned int tile_size = mode_bc.pos;
      assert(tile_size >= AV2_MIN_TILE_SIZE_BYTES);

      buf->size = tile_size;
      if (tile_size > max_tile_size) {
        *largest_tile_id = tile_cols * tile_row + tile_col;
        max_tile_size = tile_size;
      }
      if (tile_idx < end_tile_idx) {
        mem_put_le32(buf->data, tile_size - AV2_MIN_TILE_SIZE_BYTES);
      }

      total_size += tile_size;
    }

    if (tile_idx < start_tile_idx)
      continue;
    else if (tile_idx > end_tile_idx)
      break;
  }

  if (tile_cols * tile_rows > 1 &&
      cm->features.tip_frame_mode != TIP_FRAME_AS_OUTPUT) {
    if (!cm->seq_params.enable_avg_cdf || !cm->seq_params.avg_cdf_type) {
      avm_wb_overwrite_literal(saved_wb, *largest_tile_id,
                               tiles->log2_cols + tiles->log2_rows);
    }
    if (num_tgs == 1) {
      int tile_size_bytes = 4, unused;
      if (separate_tile_spans) {
        tile_size_bytes = choose_size_bytes(max_tile_size, 0);
        const int n_tiles = tile_cols * tile_rows;
        uint32_t wpos = 0;
        for (int n = 0; n < n_tiles; ++n) {
          const int tr = n / tile_cols;
          const int tc = n % tile_cols;
          const TileBufferEnc *const buf = &tile_buffers[tr][tc];
          if (n < n_tiles - 1) {
            mem_put_varsize(dst + wpos, tile_size_bytes,
                            (int)(buf->size - AV2_MIN_TILE_SIZE_BYTES));
            wpos += (uint32_t)tile_size_bytes;
          }
          const uint8_t *const src = buf->data + (n < n_tiles - 1 ? 4 : 0);
          memcpy(dst + wpos, src, buf->size);
          wpos += buf->size;
        }
        total_size = wpos;
        assert(total_size <= dst_capacity);
      } else {
        const uint32_t tile_data_offset = (uint32_t)(tile_data_start - dst);
        const uint32_t tile_data_size = total_size - tile_data_offset;

        total_size =
            remux_tiles(tiles, tile_data_start, tile_data_size, max_tile_size,
                        max_tile_col_size, &tile_size_bytes, &unused);
        total_size += tile_data_offset;
      }
      assert(tile_size_bytes >= 1 && tile_size_bytes <= 4);

      avm_wb_overwrite_literal(saved_wb, tile_size_bytes - 1, 2);
    }
  }

  avm_free(tile_scratch);
  avm_od_ec_enc_clear(&mode_bc.ec);
  return total_size;
}

static uint32_t write_tilegroup_payload(AV2_COMP *const cpi, uint8_t *const dst,
                                        struct avm_write_bit_buffer *saved_wb,
                                        int num_tgs, int start_tile_idx,
                                        int end_tile_idx,
                                        int *const largest_tile_id,
                                        size_t dst_capacity) {
  AV2_COMMON *const cm = &cpi->common;
  const CommonTileParams *const tiles = &cm->tiles;
  const int tile_cols = tiles->cols;
  const int tile_rows = tiles->rows;
  TilePackCache *const cache = (TilePackCache *)cpi->tile_pack_cache;

  *largest_tile_id = 0;

  if (cache != NULL && cache->session_active) {
    if (!cache->session_joined &&
        (!cpi->level_params.keep_level_stats || is_stat_generation_stage(cpi))) {
      cm->features.frame_symbol_count = 0;
    }
    if (!tile_pack_session_join(cpi)) {
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "Failed to encode tile payloads");
      return 0;
    }
    const uint32_t size = tile_pack_session_emit_group(
        cpi, dst, saved_wb, num_tgs, start_tile_idx, end_tile_idx,
        largest_tile_id, dst_capacity);
    if (size == 0) {
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "Failed to place tile payloads");
    }
    return size;
  }

  avm_writer mode_bc;
  const int num_planes = av2_num_planes(cm);
  int num_filter_classes[MAX_MB_PLANE];
  for (int p = 0; p < num_planes; ++p)
    num_filter_classes[p] = cm->rst_info[p].num_filter_classes;

  // Level monitoring spans tile groups. Other callers use the current group.
  if (!cpi->level_params.keep_level_stats || is_stat_generation_stage(cpi)) {
    cm->features.frame_symbol_count = 0;
  }

  if (tile_cols != 1 || tile_rows != 1 || start_tile_idx != 0 ||
      end_tile_idx != 0) {
    return write_tilegroup_payload_multi(
        cpi, dst, saved_wb, num_tgs, start_tile_idx, end_tile_idx,
        largest_tile_id, num_filter_classes, num_planes, dst_capacity);
  }

  TileInfo tile_info;
  av2_tile_set_row(&tile_info, cm, 0);
  av2_tile_set_col(&tile_info, cm, 0);
  TileDataEnc *const this_tile = &cpi->tile_data[0];
  avm_od_ec_enc_init(&mode_bc.ec, 62025);
  cpi->td.mb.e_mbd.tile_ctx = &this_tile->tctx;
  mode_bc.allow_update_cdf = !cm->features.disable_cdf_update;
  av2_reset_loop_restoration(&cpi->td.mb.e_mbd, 0, num_planes,
                             num_filter_classes);
  tile_info.tile_active_mode = this_tile->tile_info.tile_active_mode;
  tile_encode_start(&mode_bc, dst);
  if (!cm->bru.frame_inactive_flag &&
      !cm->bridge_frame_info.is_bridge_frame)
    write_modes(cpi, &tile_info, &mode_bc, 0, 0);
  tile_encode_stop(&mode_bc, dst_capacity);
  if (!av2_encoder_decoder_model_accumulate_frame_symbols(
          &cm->features.frame_symbol_count, mode_bc.frame_symbol_count)) {
    cpi->dm_frame_symbol_count_overflow = true;
  }
  const unsigned int tile_size = mode_bc.pos;
  avm_od_ec_enc_clear(&mode_bc.ec);
  assert(tile_size >= AV2_MIN_TILE_SIZE_BYTES);
  return tile_size;
}

static uint32_t write_tile_indices_in_tilegroup(
    const AV2_COMMON *const cm, struct avm_write_bit_buffer *wb, int start_tile,
    int end_tile, int tiles_log2, int tile_start_and_end_present_flag) {
  uint32_t size = 0;

  if (!tiles_log2) return size;

  avm_wb_write_bit(wb, tile_start_and_end_present_flag);

  if (tile_start_and_end_present_flag) {
    avm_wb_write_literal(wb, start_tile, tiles_log2);
    avm_wb_write_literal(wb, end_tile, tiles_log2);
  }
  if (cm->bru.enabled) {
    const int num_tiles = cm->tiles.cols * cm->tiles.rows;
    if (num_tiles > 1) {
      for (int tile_idx = start_tile; tile_idx <= end_tile; tile_idx++) {
        const int active_bitmap_byte = tile_idx >> 3;
        const int active_bitmap_bit = tile_idx & 7;
        const int tile_active_mode =
            (cm->tiles.tile_active_bitmap[active_bitmap_byte] >>
             active_bitmap_bit) &
            1;
        avm_wb_write_bit(wb, tile_active_mode);
      }
    }
  }
  size = avm_wb_bytes_written(wb);
  return size;
}
static uint32_t write_tilegroup_header(AV2_COMP *cpi, OBU_TYPE obu_type,
                                       struct avm_write_bit_buffer *saved_wb,
                                       uint8_t *const dst, int num_tilegroups,
                                       int start_tile_idx, int end_tile_idx) {
  struct avm_write_bit_buffer wb = { dst, 0 };
  int first_tile_group_in_frame = start_tile_idx == 0 ? 1 : 0;
  bool send_first_tile_group_indication = true;
  send_first_tile_group_indication &= obu_type != OBU_REGULAR_SEF;
  send_first_tile_group_indication &= obu_type != OBU_LEADING_SEF;
  send_first_tile_group_indication &= obu_type != OBU_REGULAR_TIP;
  send_first_tile_group_indication &= obu_type != OBU_LEADING_TIP;
  send_first_tile_group_indication &= obu_type != OBU_BRIDGE_FRAME;

  if (send_first_tile_group_indication)
    avm_wb_write_bit(&wb, first_tile_group_in_frame);

  int send_uncompressed_header_flag = frame_is_sframe(&cpi->common);
  if (!first_tile_group_in_frame) {
    avm_wb_write_bit(&wb, send_uncompressed_header_flag);
  }
  if (first_tile_group_in_frame || send_uncompressed_header_flag)
    write_uncompressed_header(cpi, obu_type, saved_wb, &wb);

  if (first_tile_group_in_frame && cpi->level_params.keep_level_stats &&
      av2_count_frame_header_for_level(&cpi->common)) {
    ++cpi->level_params.frame_header_count;
  }

  bool skip_tile_indices = false;
  skip_tile_indices |= cpi->common.bru.frame_inactive_flag;
  skip_tile_indices |= cpi->common.bridge_frame_info.is_bridge_frame;

  skip_tile_indices |= obu_type == OBU_LEADING_SEF;
  skip_tile_indices |= obu_type == OBU_REGULAR_SEF;
  skip_tile_indices |= obu_type == OBU_LEADING_TIP;
  skip_tile_indices |= obu_type == OBU_REGULAR_TIP;
  if (skip_tile_indices) {
    av2_add_trailing_bits(&wb);
  } else {
    AV2_COMMON *const cm = &cpi->common;
    const CommonTileParams *const tiles = &cm->tiles;
    const int n_log2_tiles = tiles->log2_rows + tiles->log2_cols;
    int tile_start_and_end_present_flag = (num_tilegroups > 1);
    write_tile_indices_in_tilegroup(cm, &wb, start_tile_idx, end_tile_idx,
                                    n_log2_tiles,
                                    tile_start_and_end_present_flag);
  }

  return avm_wb_bytes_written(&wb);
}

static uint32_t write_tilegroup_obu(
    AV2_COMP *const cpi, OBU_TYPE obu_type, uint8_t *const dst,
    struct avm_write_bit_buffer *saved_wb_first_tg, int num_tgs,
    int start_tile_idx, int end_tile_idx, int *first_tg_bitoffset,
    int *largest_tile_id, size_t dst_capacity) {
  // int *const largest_tile_id,
  // int tile_idx){
  struct avm_write_bit_buffer saved_wb = { NULL, 0 };
  int curr_tg_data_size = 0;
  int curr_tg_header_size = 0;
  AV2_COMMON *const cm = &cpi->common;
  curr_tg_header_size = write_tilegroup_header(
      cpi, obu_type, &saved_wb, dst, num_tgs, start_tile_idx, end_tile_idx);

  if (start_tile_idx == 0) {
    *saved_wb_first_tg = saved_wb;  // saved_wb_first_tg = saved_wb;
    *first_tg_bitoffset = saved_wb.bit_offset;
  } else {
    saved_wb_first_tg->bit_offset = *first_tg_bitoffset;
  }
  bool skip_tilegroup_payload = false;

  skip_tilegroup_payload |= (obu_type == OBU_LEADING_SEF);
  skip_tilegroup_payload |= (obu_type == OBU_REGULAR_SEF);
  skip_tilegroup_payload |= (obu_type == OBU_LEADING_TIP);
  skip_tilegroup_payload |= (obu_type == OBU_REGULAR_TIP);
  skip_tilegroup_payload |= cm->bru.frame_inactive_flag;
  skip_tilegroup_payload |= cm->bridge_frame_info.is_bridge_frame;

  if (!skip_tilegroup_payload)
    curr_tg_data_size = write_tilegroup_payload(
        cpi, dst + curr_tg_header_size, saved_wb_first_tg, num_tgs,
        start_tile_idx, end_tile_idx, largest_tile_id,
        dst_capacity > (size_t)curr_tg_header_size
            ? dst_capacity - (size_t)curr_tg_header_size
            : 0);
  return curr_tg_header_size + curr_tg_data_size;
}

static size_t av2_write_metadata_group_header(uint8_t *const dst,
                                              const size_t count,
                                              avm_metadata_t *first_metadata) {
  assert((first_metadata->necessity_idc & 3) == first_metadata->necessity_idc);
  assert((first_metadata->application_id & 31) ==
         first_metadata->application_id);
  assert(count > 0);  // Must have at least one metadata unit
  // Ensure metadata_unit_cnt doesn't exceed 2^14 - 1 (to keep uleb128 <= 2
  // bytes)
  assert(count <= 16383);

  struct avm_write_bit_buffer wb = { dst, 0 };

  avm_wb_write_literal(&wb, first_metadata->is_suffix, 1);
  avm_wb_write_literal(&wb, first_metadata->necessity_idc, 2);
  avm_wb_write_literal(&wb, first_metadata->application_id, 5);

  size_t bytes_written = avm_wb_bytes_written(&wb);
  assert(bytes_written == 1);

  size_t coded_cnt_size = 0;
  // Spec changed from metadata_unit_cnt to metadata_unit_cnt_minus_1
  const size_t count_minus_1 = count - 1;
  if (avm_uleb_encode(count_minus_1, sizeof(count_minus_1), dst + bytes_written,
                      &coded_cnt_size) != 0) {
    return 0;
  }
  return bytes_written + coded_cnt_size;
}

static size_t av2_write_metadata_unit_header(const avm_metadata_t *metadata,
                                             uint8_t *const dst,
                                             const ObuHeader *obu_header) {
  size_t written_bytes = 0;
  size_t metadata_type_size = 0;
  if (avm_uleb_encode(metadata->type, sizeof(metadata->type),
                      dst + written_bytes, &metadata_type_size) != 0) {
    return 0;
  }
  written_bytes += metadata_type_size;

  const size_t header_size_offset = written_bytes++;

  if (!metadata->cancel_flag) {
    size_t metadata_len_size = 0;
    if (avm_uleb_encode(metadata->sz, sizeof(metadata->sz), dst + written_bytes,
                        &metadata_len_size) != 0) {
      return 0;
    }

    written_bytes += metadata_len_size;

    struct avm_write_bit_buffer wb = { dst + written_bytes, 0 };

    avm_wb_write_literal(&wb, metadata->layer_idc, 3);
    avm_wb_write_literal(&wb, metadata->persistence_idc, 3);
    avm_wb_write_literal(&wb, metadata->priority, 8);
    avm_wb_write_literal(&wb, 0, 2);  // reserved bits

    assert(avm_wb_bytes_written(&wb) == 2);

    if (metadata->layer_idc == AVM_LAYER_VALUES) {
      if (obu_header->obu_xlayer_id == 31) {
        assert((metadata->xlayer_map & (1u << 31)) == 0);
        avm_wb_write_unsigned_literal(&wb, metadata->xlayer_map, 32);
        for (int n = 0; n < 31; n++) {
          if (metadata->xlayer_map & (1u << n)) {
            avm_wb_write_unsigned_literal(&wb, metadata->mlayer_map[n], 8);
          }
        }
      } else {
        avm_wb_write_unsigned_literal(
            &wb, metadata->mlayer_map[obu_header->obu_xlayer_id], 8);
      }
    }

    written_bytes += avm_wb_bytes_written(&wb);
  }

  const size_t header_size = written_bytes - (header_size_offset + 1);
  assert(header_size < 128);

  struct avm_write_bit_buffer wb = { dst + header_size_offset, 0 };

  avm_wb_write_literal(&wb, (int)header_size, 7);
  avm_wb_write_literal(&wb, metadata->cancel_flag, 1);

  return written_bytes;
}

static size_t av2_write_metadata_unit(const avm_metadata_t *metadata,
                                      uint8_t *const dst) {
  size_t coded_metadata_size = 0;
  memcpy(dst + coded_metadata_size, metadata->payload, metadata->sz);

  coded_metadata_size += metadata->sz;
  // Write metadata_unit_remaining_bits (currently zero bits).
  // Future versions of the specification may define extension data here.
  const size_t metadata_unit_remaining_bits = 0;
  if (metadata_unit_remaining_bits > 0) {
    struct avm_write_bit_buffer wb = { dst + coded_metadata_size, 0 };
    for (size_t i = 0; i < metadata_unit_remaining_bits; i++) {
      avm_wb_write_bit(&wb, 0);
    }
    // Write byte_alignment() padding: zero bits until byte-aligned.
    while (!avm_wb_is_byte_aligned(&wb)) {
      avm_wb_write_bit(&wb, 0);
    }
    coded_metadata_size += avm_wb_bytes_written(&wb);
  }
  return (uint32_t)coded_metadata_size;
}
static size_t av2_write_metadata_obu(const avm_metadata_t *metadata,
                                     uint8_t *const dst) {
  size_t coded_metadata_size = 0;

  struct avm_write_bit_buffer wb = { dst, 0 };

  avm_wb_write_bit(&wb, metadata->is_suffix);
  avm_wb_write_literal(&wb, metadata->layer_idc, 3);
  avm_wb_write_bit(&wb, metadata->cancel_flag);
  avm_wb_write_literal(&wb, metadata->persistence_idc, 3);

  size_t bytes_written = avm_wb_bytes_written(&wb);
  assert(bytes_written == 1);

  const uint64_t metadata_type = (uint64_t)metadata->type;
  if (avm_uleb_encode(metadata_type, sizeof(metadata_type), dst + bytes_written,
                      &coded_metadata_size) != 0) {
    return 0;
  }

  if (!metadata->cancel_flag)
    memcpy(dst + coded_metadata_size + bytes_written, metadata->payload,
           metadata->sz);
  // Add trailing bits.
  dst[coded_metadata_size + bytes_written + metadata->sz] = 0x80;

  return (uint32_t)(coded_metadata_size + bytes_written +
                    (!metadata->cancel_flag) * metadata->sz + 1);
}

static size_t av2_write_metadata_array(AV2_COMP *const cpi, uint8_t *dst,
                                       const bool is_suffix,
                                       bool is_short_metadata) {
  if (!cpi->source) return 0;
  AV2_COMMON *const cm = &cpi->common;
  avm_metadata_array_t *arr = cpi->source->metadata;
  if (!arr || arr->sz == 0) return 0;
  size_t obu_header_size = 0;
  size_t obu_payload_size = 0;
  size_t total_bytes_written = 0;
  size_t length_field_size = 0;
  if (!is_short_metadata) {
    // Category is a set of metadata sharing the same `application_id` and
    // `necessity_idc`. Build first-seen category runs with stable per-category
    // links so payload order matches the insertion array order.
    typedef struct {
      int application_id;
      int necessity_idc;
      int head;
      int tail;
      int count;
    } MetadataCategory;
    MetadataCategory *categories =
        (MetadataCategory *)avm_malloc(arr->sz * sizeof(*categories));
    int *next = (int *)avm_malloc(arr->sz * sizeof(*next));
    int key_to_category[32 * 4];
    for (int i = 0; i < 32 * 4; i++) key_to_category[i] = -1;
    int num_categories = 0;

    int count = 0;
    for (size_t i = 0; i < arr->sz; i++) {
      avm_metadata_t *current_metadata = arr->metadata_array[i];
      next[i] = -1;
      if (current_metadata && current_metadata->payload &&
          current_metadata->is_suffix == is_suffix) {
        if ((cm->current_frame.frame_type == KEY_FRAME &&
             current_metadata->insert_flag == AVM_MIF_KEY_FRAME) ||
            (cm->current_frame.frame_type != KEY_FRAME &&
             current_metadata->insert_flag == AVM_MIF_NON_KEY_FRAME) ||
            current_metadata->insert_flag == AVM_MIF_ANY_FRAME) {
          count++;
          const int application_id = current_metadata->application_id;
          const int necessity_idc = current_metadata->necessity_idc;
          assert((application_id & 31) == application_id);
          assert((necessity_idc & 3) == necessity_idc);
          const int key = (application_id & 31) * 4 + (necessity_idc & 3);
          int category = key_to_category[key];
          if (category < 0) {
            category = num_categories++;
            key_to_category[key] = category;
            categories[category].application_id = application_id;
            categories[category].necessity_idc = necessity_idc;
            categories[category].head = (int)i;
            categories[category].tail = (int)i;
            categories[category].count = 0;
          } else {
            next[categories[category].tail] = (int)i;
            categories[category].tail = (int)i;
          }
          categories[category].count++;
        }
      }
    }

    if (!count) {
      avm_free(next);
      avm_free(categories);
      return 0;
    }
    ObuHeader obu_header;
    memset(&obu_header, 0, sizeof(obu_header));
    obu_header.type = OBU_METADATA_GROUP;
    obu_header.obu_tlayer_id = cm->tlayer_id;
    obu_header.obu_mlayer_id = cm->mlayer_id;
    obu_header.obu_xlayer_id = 0;

    for (int c = 0; c < num_categories; c++) {
      const MetadataCategory *const category = &categories[c];
      count = category->count;
      avm_metadata_t *metadata = arr->metadata_array[category->tail];

      const size_t reserved_length =
          obu_reserve_length(obu_header.type);
      obu_header_size = av2_write_obu_header(obu_header.type, 0, 0, dst);
      uint8_t *const payload = dst + obu_header_size + reserved_length;
      obu_payload_size =
          av2_write_metadata_group_header(payload, count, metadata);
      total_bytes_written += obu_header_size + obu_payload_size;

      for (int i = category->head; i >= 0; i = next[i]) {
        avm_metadata_t *current_metadata = arr->metadata_array[i];
        const size_t mu_header_size = av2_write_metadata_unit_header(
            current_metadata, payload + obu_payload_size, &obu_header);
        obu_payload_size += mu_header_size;
        const size_t mu_payload_size = av2_write_metadata_unit(
            current_metadata, payload + obu_payload_size);
        obu_payload_size += mu_payload_size;
        total_bytes_written += mu_header_size + mu_payload_size;
      }

      // trailing bits
      payload[obu_payload_size++] = 0x80;
      total_bytes_written++;

      length_field_size =
          obu_finish_length(obu_header.type, dst, obu_header_size,
                            obu_payload_size, reserved_length);
      if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, dst) ==
          AVM_CODEC_OK) {
        const size_t obu_size = obu_header_size + obu_payload_size;
        dst += obu_size + length_field_size;
        total_bytes_written += length_field_size;
      } else {
        avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                           "Error writing metadata OBU size");
      }
    }
    avm_free(next);
    avm_free(categories);
  } else {
    for (size_t i = 0; i < arr->sz; i++) {
      avm_metadata_t *current_metadata = arr->metadata_array[i];
      if (current_metadata && current_metadata->payload) {
        if ((cm->current_frame.frame_type == KEY_FRAME &&
             current_metadata->insert_flag == AVM_MIF_KEY_FRAME) ||
            (cm->current_frame.frame_type != KEY_FRAME &&
             current_metadata->insert_flag == AVM_MIF_NON_KEY_FRAME) ||
            current_metadata->insert_flag == AVM_MIF_ANY_FRAME) {
          const size_t reserved_length =
              obu_reserve_length(OBU_METADATA_SHORT);
          obu_header_size =
              av2_write_obu_header(OBU_METADATA_SHORT, 0, 0, dst);
          obu_payload_size = av2_write_metadata_obu(
              current_metadata, dst + obu_header_size + reserved_length);
          length_field_size = obu_finish_length(
              OBU_METADATA_SHORT, dst, obu_header_size, obu_payload_size,
              reserved_length);
          if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, dst) ==
              AVM_CODEC_OK) {
            const size_t obu_size = obu_header_size + obu_payload_size;
            dst += obu_size + length_field_size;
            total_bytes_written += obu_size + length_field_size;
          } else {
            avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                               "Error writing metadata OBU size");
          }
        }
      }
    }
  }
  return total_bytes_written;
}

static void write_frame_hash(AV2_COMP *const cpi,
                             struct avm_write_bit_buffer *wb,
                             avm_image_t *img) {
  MD5Context md5_ctx;
  unsigned char md5_digest[16];
  const int yuv[3] = { AVM_PLANE_Y, AVM_PLANE_U, AVM_PLANE_V };
  const int planes = img->monochrome ? 1 : 3;
  if (cpi->oxcf.tool_cfg.frame_hash_per_plane) {
    for (int i = 0; i < planes; i++) {
      MD5Init(&md5_ctx);
      raw_update_image_md5(img, &yuv[i], 1, &md5_ctx);
      MD5Final(md5_digest, &md5_ctx);
      for (size_t j = 0; j < sizeof(md5_digest); j++)
        avm_wb_write_literal(wb, md5_digest[j], 8);
    }
  } else {
    MD5Init(&md5_ctx);
    raw_update_image_md5(img, yuv, planes, &md5_ctx);
    MD5Final(md5_digest, &md5_ctx);
    for (size_t i = 0; i < sizeof(md5_digest); i++)
      avm_wb_write_literal(wb, md5_digest[i], 8);
  }
}

static size_t write_scan_type_metadata(AV2_COMP *const cpi, uint8_t *dst,
                                       ObuHeader *obu_header,
                                       int use_short_metadata) {
  if (!cpi->source) return 0;
  AV2_COMMON *const cm = &cpi->common;
  unsigned char payload[1];
  struct avm_write_bit_buffer wb = { payload, 0 };
  avm_wb_write_literal(&wb, cm->pic_struct_metadata_params.mps_pic_struct_type,
                       5);
  avm_wb_write_literal(
      &wb, cm->pic_struct_metadata_params.mps_source_scan_type_idc, 2);
  avm_wb_write_bit(&wb, cm->pic_struct_metadata_params.mps_duplicate_flag);
  avm_metadata_t *metadata =
      avm_img_metadata_alloc(OBU_METADATA_TYPE_SCAN_TYPE, payload,
                             avm_wb_bytes_written(&wb), AVM_MIF_ANY_FRAME);
  if (!metadata) {
    avm_internal_error(&cpi->common.error, AVM_CODEC_MEM_ERROR,
                       "Error allocating metadata");
  }

  size_t total_bytes_written = 0;
  metadata->cancel_flag = 0;
  metadata->priority = 0;
  metadata->persistence_idc = AVM_NO_PERSISTENCE;
  metadata->layer_idc = AVM_LAYER_CURRENT;
  metadata->sz = avm_wb_bytes_written(&wb);

  if (use_short_metadata) {
    metadata->is_suffix = 1;
    const size_t reserved_length =
        obu_reserve_length(OBU_METADATA_SHORT);
    size_t obu_header_size =
        av2_write_obu_header(OBU_METADATA_SHORT, 0, 0, dst);
    size_t obu_payload_size = av2_write_metadata_obu(
        metadata, dst + obu_header_size + reserved_length);
    size_t length_field_size = obu_finish_length(
        OBU_METADATA_SHORT, dst, obu_header_size, obu_payload_size,
        reserved_length);
    if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, dst) ==
        AVM_CODEC_OK) {
      const size_t obu_size = obu_header_size + obu_payload_size;
      total_bytes_written += obu_size + length_field_size;
    } else {
      avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                         "Error writing metadata OBU size");
    }
  } else {
    total_bytes_written +=
        av2_write_metadata_unit_header(metadata, dst, obu_header);
    total_bytes_written +=
        av2_write_metadata_unit(metadata, dst + total_bytes_written);
  }
  avm_img_metadata_free(metadata);

  return total_bytes_written;
}

static size_t write_temporal_point_info_metadata(AV2_COMP *const cpi,
                                                 uint8_t *dst) {
  AV2_COMMON *const cm = &cpi->common;
  unsigned char payload[5];  // Max 5 + 32 = 37 bits = 5 bytes
  struct avm_write_bit_buffer wb = { payload, 0 };

  avm_wb_write_uleb(
      &wb, cm->temporal_point_info_metadata.mtpi_frame_presentation_time);

  // Calculate actual payload size in bytes
  size_t payload_size = avm_wb_bytes_written(&wb);
  avm_metadata_t *metadata =
      avm_img_metadata_alloc(OBU_METADATA_TYPE_TEMPORAL_POINT_INFO, payload,
                             payload_size, AVM_MIF_ANY_FRAME);
  if (!metadata) {
    avm_internal_error(&cpi->common.error, AVM_CODEC_MEM_ERROR,
                       "Error allocating metadata");
  }

  // Set up metadata fields for individual OBU_METADATA
  metadata->is_suffix = 1;
  metadata->cancel_flag = 0;
  metadata->persistence_idc = AVM_NO_PERSISTENCE;
  metadata->layer_idc = AVM_LAYER_CURRENT;

  size_t total_bytes_written = 0;
  // Temporal point info metadata is only valid in SHORT format.
  assert(cpi->oxcf.tool_cfg.use_short_metadata);
  const size_t reserved_length = obu_reserve_length(OBU_METADATA_SHORT);
  size_t obu_header_size = av2_write_obu_header(OBU_METADATA_SHORT, 0, 0, dst);
  size_t obu_payload_size = av2_write_metadata_obu(
      metadata, dst + obu_header_size + reserved_length);
  size_t length_field_size = obu_finish_length(
      OBU_METADATA_SHORT, dst, obu_header_size, obu_payload_size,
      reserved_length);
  if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, dst) ==
      AVM_CODEC_OK) {
    const size_t obu_size = obu_header_size + obu_payload_size;
    total_bytes_written += obu_size + length_field_size;
  } else {
    avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                       "Error writing metadata OBU size");
  }
  avm_img_metadata_free(metadata);
  return total_bytes_written;
}

static size_t av2_write_frame_hash_metadata(
    AV2_COMP *const cpi, uint8_t *dst,
    const avm_film_grain_t *const grain_params, ObuHeader *obu_header) {
  if (!cpi->source) return 0;
  AV2_COMMON *const cm = &cpi->common;
  avm_image_t img;
  unsigned char
      payload[49];  // max three hash values per plane (48 bytes) + 1 bytes
  struct avm_write_bit_buffer wb = { payload, 0 };
  yuvconfig2image(&img, &cm->cur_frame->buf, NULL);

  avm_wb_write_literal(&wb, 0, 4);  // hash_type, 0 = md5
  avm_wb_write_literal(&wb, cpi->oxcf.tool_cfg.frame_hash_per_plane, 1);
  avm_wb_write_literal(&wb, !!grain_params, 1);
  avm_wb_write_literal(&wb, img.monochrome, 1);  // is_monochrome
  avm_wb_write_literal(&wb, 0, 1);               // reserved
  if (grain_params) {
    const int w_even = ALIGN_POWER_OF_TWO(img.d_w, 1);
    const int h_even = ALIGN_POWER_OF_TWO(img.d_h, 1);
    avm_image_t *grain_img = avm_img_alloc(NULL, img.fmt, w_even, h_even, 32);
    if (!grain_img) {
      avm_internal_error(&cpi->common.error, AVM_CODEC_MEM_ERROR,
                         "Error allocating film grain image");
    }
    if (av2_add_film_grain(grain_params, &img, grain_img)) {
      avm_internal_error(&cpi->common.error, AVM_CODEC_MEM_ERROR,
                         "Grain systhesis failed");
    }
    write_frame_hash(cpi, &wb, grain_img);
    avm_img_free(grain_img);
  } else {
    write_frame_hash(cpi, &wb, &img);
  }

  avm_metadata_t *metadata =
      avm_img_metadata_alloc(OBU_METADATA_TYPE_DECODED_FRAME_HASH, payload,
                             avm_wb_bytes_written(&wb), AVM_MIF_ANY_FRAME);
  if (!metadata) {
    avm_internal_error(&cpi->common.error, AVM_CODEC_MEM_ERROR,
                       "Error allocating metadata");
  }

  size_t total_bytes_written = 0;
  metadata->cancel_flag = 0;
  metadata->priority = 0;
  metadata->persistence_idc = AVM_NO_PERSISTENCE;
  metadata->layer_idc = AVM_LAYER_CURRENT;
  metadata->sz = avm_wb_bytes_written(&wb);
  total_bytes_written +=
      av2_write_metadata_unit_header(metadata, dst, obu_header);
  total_bytes_written +=
      av2_write_metadata_unit(metadata, dst + total_bytes_written);
  avm_img_metadata_free(metadata);

  return total_bytes_written;
}

// This function sets paramsters for MFH
static void set_multi_frame_header_with_keyframe(AV2_COMP *cpi,
                                                 MultiFrameHeader *mfh_params) {
  AV2_COMMON *cm = &cpi->common;
  SequenceHeader *const seq_params = &cpi->common.seq_params;

  mfh_params->mfh_seq_header_id = 0;
  mfh_params->mfh_id = cm->cur_mfh_id;
  mfh_params->mfh_frame_size_present_flag =
      cm->width != cm->seq_params.max_frame_width ||
      cm->height != cm->seq_params.max_frame_height;

  mfh_params->mfh_frame_height = seq_params->max_frame_height;
  mfh_params->mfh_frame_width = seq_params->max_frame_width;

  if (mfh_params->mfh_frame_size_present_flag ||
      seq_params->seq_tile_info_present_flag) {
    mfh_params->mfh_frame_width_bits_minus1 = cm->seq_params.num_bits_width - 1;
    mfh_params->mfh_frame_height_bits_minus1 =
        cm->seq_params.num_bits_height - 1;
    mfh_params->mfh_frame_width = cm->width;
    mfh_params->mfh_frame_height = cm->height;
  }
  mfh_params->mfh_extension_present_flag = 0;
}

size_t av2_write_banding_hints_metadata(
    AV2_COMP *const cpi, uint8_t *dst,
    const avm_banding_hints_metadata_t *const banding_metadata) {
  if (!cpi->source || !banding_metadata) return 0;
  AV2_COMMON *const cm = &cpi->common;

  // Encode the banding metadata to payload
  uint8_t payload[256];  // Should be sufficient for banding metadata
  size_t payload_size = sizeof(payload);

  if (avm_encode_banding_hints_metadata(banding_metadata, payload,
                                        &payload_size) != 0) {
    avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                       "Error encoding banding hints metadata");
    return 0;
  }

  avm_metadata_t *metadata =
      avm_img_metadata_alloc(OBU_METADATA_TYPE_BANDING_HINTS, payload,
                             payload_size, AVM_MIF_ANY_FRAME);
  if (!metadata) {
    avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                       "Error allocating banding hints metadata");
    return 0;
  }

  // Set up metadata fields
  metadata->is_suffix = 0;
  metadata->cancel_flag = 0;
  metadata->persistence_idc = AVM_NO_PERSISTENCE;
  metadata->layer_idc = AVM_LAYER_CURRENT;
  metadata->priority = 0;
  metadata->necessity_idc = AVM_NECESSITY_ADVISORY;
  metadata->application_id = AVM_APPID_UNDEFINED;

  size_t obu_header_size = 0;
  size_t obu_payload_size = 0;

  const OBU_TYPE obu_type = cpi->oxcf.tool_cfg.use_short_metadata
                                ? OBU_METADATA_SHORT
                                : OBU_METADATA_GROUP;
  const size_t reserved_length = obu_reserve_length(obu_type);
  if (cpi->oxcf.tool_cfg.use_short_metadata) {
    // SHORT format: use av2_write_metadata_obu which writes the short metadata
    // format (is_suffix, layer_idc, cancel_flag, persistence_idc,
    // metadata_type, payload, trailing 0x80).
    obu_header_size = av2_write_obu_header(OBU_METADATA_SHORT, 0, 0, dst);
    obu_payload_size = av2_write_metadata_obu(
        metadata, dst + obu_header_size + reserved_length);
  } else {
    // GROUP format: write group_header + unit_header + payload + trailing 0x80
    ObuHeader obu_header;
    memset(&obu_header, 0, sizeof(obu_header));
    obu_header.type = OBU_METADATA_GROUP;
    obu_header.obu_tlayer_id = cm->tlayer_id;
    obu_header.obu_mlayer_id = cm->mlayer_id;
    obu_header.obu_xlayer_id = 0;

    obu_header_size = av2_write_obu_header(OBU_METADATA_GROUP, 0, 0, dst);
    uint8_t *const payload_dst = dst + obu_header_size + reserved_length;
    obu_payload_size =
        av2_write_metadata_group_header(payload_dst, 1, metadata);
    obu_payload_size += av2_write_metadata_unit_header(
        metadata, payload_dst + obu_payload_size, &obu_header);
    obu_payload_size += av2_write_metadata_unit(
        metadata, payload_dst + obu_payload_size);

    // trailing bits
    payload_dst[obu_payload_size++] = 0x80;
  }

  size_t total_bytes_written = 0;
  size_t length_field_size =
      obu_finish_length(obu_type, dst, obu_header_size, obu_payload_size,
                        reserved_length);
  if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, dst) ==
      AVM_CODEC_OK) {
    const size_t obu_size = obu_header_size + obu_payload_size;
    total_bytes_written += obu_size + length_field_size;
  } else {
    avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                       "Error writing banding hints metadata OBU size");
  }
  avm_img_metadata_free(metadata);

  return total_bytes_written;
}

size_t av2_write_metadata_user_data_unregistered(AV2_COMP *const cpi,
                                                 uint8_t *dst,
                                                 const uint8_t *payload,
                                                 size_t payload_size) {
  if (!cpi->source || !payload || payload_size < 16) return 0;

  // Minimum size is 16 bytes for UUID (uuid_iso_iec_11578)
  if (payload_size < 16) {
    avm_internal_error(
        &cpi->common.error, AVM_CODEC_ERROR,
        "User data unregistered payload must be at least 16 bytes (UUID)");
    return 0;
  }

  avm_metadata_t *metadata =
      avm_img_metadata_alloc(OBU_METADATA_TYPE_USER_DATA_UNREGISTERED, payload,
                             payload_size, AVM_MIF_ANY_FRAME);
  if (!metadata) {
    avm_internal_error(&cpi->common.error, AVM_CODEC_MEM_ERROR,
                       "Error allocating user data unregistered metadata");
    return 0;
  }
  size_t total_bytes_written = 0;
  OBU_TYPE obu_type = cpi->oxcf.tool_cfg.use_short_metadata
                          ? OBU_METADATA_SHORT
                          : OBU_METADATA_GROUP;
  const size_t reserved_length = obu_reserve_length(obu_type);
  size_t obu_header_size = av2_write_obu_header(obu_type, 0, 0, dst);
  size_t obu_payload_size = av2_write_metadata_unit(
      metadata, dst + obu_header_size + reserved_length);
  size_t length_field_size =
      obu_finish_length(obu_type, dst, obu_header_size, obu_payload_size,
                        reserved_length);
  if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, dst) ==
      AVM_CODEC_OK) {
    const size_t obu_size = obu_header_size + obu_payload_size;
    total_bytes_written += obu_size + length_field_size;
  } else {
    avm_internal_error(
        &cpi->common.error, AVM_CODEC_ERROR,
        "Error writing user data unregistered metadata OBU size");
  }
  avm_img_metadata_free(metadata);

  return total_bytes_written;
}

// R68: decide per-frame experimental entropy row segment count. The syntax is
// negotiated by the sequence extension bit; only intra-only single-tile frames
// with independent segment boundary contexts use it.
static void av2_compute_entropy_row_segments(AV2_COMP *const cpi) {
  AV2_COMMON *const cm = &cpi->common;
  int count = 1;
  if (cm->seq_params.entropy_row_segments && frame_is_intra_only(cm) &&
      cm->tiles.cols == 1 && cm->tiles.rows == 1 && !cm->bru.enabled &&
      !cm->bru.frame_inactive_flag && !cm->bridge_frame_info.is_bridge_frame &&
      cm->features.tip_frame_mode != TIP_FRAME_AS_OUTPUT &&
      !cm->seq_params.enable_extended_sdp) {
    const int sb_rows =
        (cm->mi_params.mi_rows + cm->mib_size - 1) >> cm->mib_size_log2;
    int target = cpi->mt_info.num_workers > 1 ? cpi->mt_info.num_workers : 2;
    if (target > sb_rows) target = sb_rows;
    if (target > MAX_TILE_ROWS) target = MAX_TILE_ROWS;
    if (target >= 2 && sb_rows >= 2) count = target;
  }
  cm->features.entropy_row_segments = count > 1 ? 1 : 0;
  cm->features.entropy_row_segments_count = count;
}

// This function actually writes to the bistream. The av2_pack_bitstream()
// function is a thin wrapper around this function.
static int av2_pack_bitstream_internal(AV2_COMP *const cpi, uint8_t *dst,
                                       size_t *size,
                                       int *const largest_tile_id) {
  uint8_t *data = dst;
  av2_compute_entropy_row_segments(cpi);
  AV2_COMMON *const cm = &cpi->common;
  AV2LevelParams *const level_params = &cpi->level_params;
  uint32_t obu_header_size = 0;
  uint32_t obu_payload_size = 0;
  const int obu_temporal = cm->tlayer_id;
  const int obu_mlayer = cm->mlayer_id;
  const int obu_xlayer = cm->xlayer_id;
  const int obu_layer =
      obu_mlayer << 5 |
      obu_xlayer;  // obu_layer byte (mlayer (3-bit) | xlayer (5-bit))

  bool add_new_user_qm = false;
  // If no non-zero delta_q has been used, reset delta_q_present_flag
  if (cm->delta_q_info.delta_q_present_flag && cpi->deltaq_used == 0) {
    cm->delta_q_info.delta_q_present_flag = 0;
  }

#if CONFIG_BITSTREAM_DEBUG
  bitstream_queue_reset_write();
#endif

  level_params->frame_header_count = 0;

  // The TD is now written outside the frame encode loop
  if (av2_is_shown_keyframe(cpi, cm->current_frame.frame_type)) {
    const LayerCfg *const layer_cfg = &cpi->oxcf.layer_cfg;
    // Layer Configuration Record
    if (layer_cfg->enable_lcr) {
      int xlayer_id = 0;
      obu_header_size = av2_write_obu_header(OBU_LAYER_CONFIGURATION_RECORD, 0,
                                             xlayer_id, data);
      const size_t reserved_length =
          obu_reserve_length(OBU_LAYER_CONFIGURATION_RECORD);
      obu_payload_size = av2_write_layer_configuration_record_obu(
          cpi, xlayer_id, data + obu_header_size + reserved_length);
      const size_t length_field_size = obu_finish_length(
          OBU_LAYER_CONFIGURATION_RECORD, data, obu_header_size,
          obu_payload_size, reserved_length);
      if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, data) !=
          AVM_CODEC_OK) {
        return AVM_CODEC_ERROR;
      }
      data += obu_header_size + obu_payload_size + length_field_size;
    }

    // Operating Point Set
    if (layer_cfg->enable_ops) {
      const int num_ops = layer_cfg->num_ops > 0 ? layer_cfg->num_ops : 1;
      // Write multiple OPS OBUs, one for each OPS
      for (int ops_idx = 0; ops_idx < num_ops && ops_idx < MAX_NUM_OPS_ID;
           ops_idx++) {
        // use the xlayer id from the OPS struture
        int xlayer_id = obu_xlayer;
        cm->ops = &cpi->ops_list[xlayer_id][ops_idx];
        struct OperatingPointSet *ops = &cpi->ops_list[xlayer_id][ops_idx];
        if (!ops->valid) continue;
        obu_header_size =
            av2_write_obu_header(OBU_OPERATING_POINT_SET, 0, xlayer_id, data);
        const size_t reserved_length =
            obu_reserve_length(OBU_OPERATING_POINT_SET);
        obu_payload_size = av2_write_operating_point_set_obu(
            cpi, xlayer_id, ops_idx, data + obu_header_size + reserved_length);
        const size_t length_field_size = obu_finish_length(
            OBU_OPERATING_POINT_SET, data, obu_header_size,
            obu_payload_size, reserved_length);
        if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, data) !=
            AVM_CODEC_OK) {
          return AVM_CODEC_ERROR;
        }
        data += obu_header_size + obu_payload_size + length_field_size;
      }
      // point to the first OPS because the assumption is that this is a
      // default/primary one
      cm->ops = &cpi->ops_list[obu_xlayer][0];
    }

    // Atlas Segment
    if (layer_cfg->enable_lcr && layer_cfg->enable_atlas) {
      int xlayer_id = 0;
      struct AtlasSegmentInfo *atlas_params = &cpi->atlas_list[xlayer_id][0];
      av2_set_atlas_segment_info_params(cpi, atlas_params, xlayer_id);
      obu_header_size = av2_write_obu_header(OBU_ATLAS_SEGMENT, 0, 0, data);
      const size_t reserved_length =
          obu_reserve_length(OBU_ATLAS_SEGMENT);
      obu_payload_size = av2_write_atlas_segment_info_obu(
          cpi, data + obu_header_size + reserved_length);
      const size_t length_field_size = obu_finish_length(
          OBU_ATLAS_SEGMENT, data, obu_header_size, obu_payload_size,
          reserved_length);
      if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, data) !=
          AVM_CODEC_OK) {
        return AVM_CODEC_ERROR;
      }
      data += obu_header_size + obu_payload_size + length_field_size;
    }
  }

  // write sequence header obu if obu type is CLK or OLK, preceded by 4-byte
  // size
  if (cm->current_frame.cm_obu_type == OBU_CLOSED_LOOP_KEY ||
      cm->current_frame.cm_obu_type == OBU_OPEN_LOOP_KEY) {
    obu_header_size = av2_write_obu_header(OBU_SEQUENCE_HEADER, 0, 0, data);
    const size_t reserved_length =
        obu_reserve_length(OBU_SEQUENCE_HEADER);
    if (cm->seq_params.seq_seg_info_present_flag)
      av2_set_seq_seg_info(&cm->seq_params, &cm->seg);
    obu_payload_size = av2_write_sequence_header_obu(
        &cm->seq_params, data + obu_header_size + reserved_length, &cm->error);
    size_t length_field_size = obu_finish_length(
        OBU_SEQUENCE_HEADER, data, obu_header_size, obu_payload_size,
        reserved_length);
    if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, data) !=
        AVM_CODEC_OK) {
      return AVM_CODEC_ERROR;
    }

    data += obu_header_size + obu_payload_size + length_field_size;
  }

  if (cm->current_frame.cm_obu_type == OBU_CLOSED_LOOP_KEY) {
    size_t length_field_size;
    if (cm->current_frame.frame_type == KEY_FRAME && !cpi->no_show_fwd_kf &&
        cpi->write_ci_obu_flag) {
      obu_header_size =
          av2_write_obu_header(OBU_CONTENT_INTERPRETATION, 0, 0, data);
      const size_t reserved_length =
          obu_reserve_length(OBU_CONTENT_INTERPRETATION);
      obu_payload_size = av2_write_content_interpretation_obu(
          &cm->ci_params_encoder, data + obu_header_size + reserved_length);
      size_t length_field_size1 = obu_finish_length(
          OBU_CONTENT_INTERPRETATION, data, obu_header_size,
          obu_payload_size, reserved_length);
      if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, data) !=
          AVM_CODEC_OK) {
        return AVM_CODEC_ERROR;
      }
      data += obu_header_size + obu_payload_size + length_field_size1;
    }

    if (cm->cur_mfh_id != 0) {
      // write multi-frame header if KEY_FRAME
      set_multi_frame_header_with_keyframe(cpi,
                                           &cm->mfh_params[cm->cur_mfh_id]);
      obu_header_size =
          av2_write_obu_header(OBU_MULTI_FRAME_HEADER, 0, 0, data);
      const size_t reserved_length =
          obu_reserve_length(OBU_MULTI_FRAME_HEADER);
      obu_payload_size = write_multi_frame_header_obu(
          &cm->mfh_params[cm->cur_mfh_id],
          data + obu_header_size + reserved_length);
      length_field_size = obu_finish_length(
          OBU_MULTI_FRAME_HEADER, data, obu_header_size, obu_payload_size,
          reserved_length);
      if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, data) !=
          AVM_CODEC_OK) {
        return AVM_CODEC_ERROR;
      }
      data += obu_header_size + obu_payload_size + length_field_size;
    }

    if (av2_is_shown_keyframe(cpi, cm->current_frame.frame_type) &&
        cpi->write_brt_obu) {
      av2_set_buffer_removal_timing_params(cpi);
      obu_header_size =
          av2_write_obu_header(OBU_BUFFER_REMOVAL_TIMING, 0, 0, data);
      const size_t reserved_length =
          obu_reserve_length(OBU_BUFFER_REMOVAL_TIMING);

      obu_payload_size = av2_write_buffer_removal_timing_obu(
          &cm->brt_info, data + obu_header_size + reserved_length);
      length_field_size = obu_finish_length(
          OBU_BUFFER_REMOVAL_TIMING, data, obu_header_size,
          obu_payload_size, reserved_length);
      if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, data) !=
          AVM_CODEC_OK) {
        return AVM_CODEC_ERROR;
      }

      data += obu_header_size + obu_payload_size + length_field_size;
    }

    if (cm->quant_params.using_qmatrix) {
      if (cpi->total_signalled_qmobu_count != 0) {
        for (int qmobu_pos = 0; qmobu_pos < cpi->total_signalled_qmobu_count;
             qmobu_pos++) {
          int qm_bit_map = cpi->qmobu_list[qmobu_pos].qm_bit_map;
          for (int j = 0; j < NUM_CUSTOM_QMS; j++) {
            if (qm_bit_map == 0 || qm_bit_map & (1 << j)) {
              if (cpi->qmobu_list[qmobu_pos].qm_list[j].quantizer_matrix !=
                  NULL) {
                av2_free_qmset(
                    cpi->qmobu_list[qmobu_pos].qm_list[j].quantizer_matrix);
              }
              cpi->qmobu_list[qmobu_pos].qm_list[j].quantizer_matrix = NULL;
              cpi->qmobu_list[qmobu_pos].qm_list[j].quantizer_matrix_allocated =
                  false;
              cpi->qmobu_list[qmobu_pos].qm_bit_map = 0;
              cpi->qmobu_list[qmobu_pos].qm_chroma_info_present_flag = 0;
            }
          }
        }
      }
      cpi->total_signalled_qmobu_count = 0;
      cpi->obu_is_written = 0;
      AV2EncoderConfig *const oxcf = &cpi->oxcf;
      if (oxcf->q_cfg.using_qm && oxcf->q_cfg.user_defined_qmatrix) {
        add_new_user_qm = add_userqm_in_qmobulist(cpi);
      }
    }
  }
  if (add_new_user_qm && !cpi->obu_is_written) {
    assert(cpi->total_signalled_qmobu_count > 0);
    obu_header_size = av2_write_obu_header(OBU_QUANTIZATION_MATRIX,
                                           obu_temporal, obu_layer, data);
    const size_t reserved_length =
        obu_reserve_length(OBU_QUANTIZATION_MATRIX);
    obu_payload_size = write_qm_obu(
        cpi, cpi->total_signalled_qmobu_count - 1,
        data + obu_header_size + reserved_length);
    size_t length_field_size_qm = obu_finish_length(
        OBU_QUANTIZATION_MATRIX, data, obu_header_size, obu_payload_size,
        reserved_length);
    if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, data) !=
        AVM_CODEC_OK) {
      return AVM_CODEC_ERROR;
    }
    data += obu_header_size + obu_payload_size + length_field_size_qm;
  }

  // Film Grain Model
  if ((cm->immediate_output_picture || cm->implicit_output_picture) &&
      cm->film_grain_params.apply_grain && !cm->show_existing_frame) {
    struct film_grain_model fgm_current;
    set_film_grain_model(cpi, &fgm_current);
    int use_existing_fgm = -1;
    if (cm->current_frame.frame_type == KEY_FRAME && !cpi->no_show_fwd_kf) {
      cpi->written_fgm_num =
          0;  // clear the list, it is increased before uncompressed_header()
      fgm_current.fgm_id = 0;
      cm->fgm_id = fgm_current.fgm_id;  // precaution
      cpi->increase_fgm_counter = true;
    } else {
      int valid_fgm_num = AVMMIN(cpi->written_fgm_num, MAX_FGM_NUM);
      for (int i = 0; i < valid_fgm_num; i++) {
        fgm_current.fgm_id =
            cpi->fgm_list[i].fgm_id;  // temporary for the comparison
        if (film_grain_model_decision(i, &cpi->fgm_list[i], &fgm_current) !=
            -1) {
          use_existing_fgm = i;
          break;
        }
      }

      if (use_existing_fgm != -1) {
        fgm_current.fgm_id = cpi->fgm_list[use_existing_fgm].fgm_id;
        cpi->increase_fgm_counter = false;
        cm->fgm_id = fgm_current.fgm_id;  // Use actual FGM_ID, not index
      } else {
        fgm_current.fgm_id = cpi->written_fgm_num % MAX_FGM_NUM;
        cpi->increase_fgm_counter = true;
        cm->fgm_id = fgm_current.fgm_id;
      }
    }
    if (use_existing_fgm == -1) {
      // write the current obu off and restart a new one
      obu_header_size = av2_write_obu_header(OBU_FILM_GRAIN_MODEL, 0, 0, data);
      const size_t reserved_length =
          obu_reserve_length(OBU_FILM_GRAIN_MODEL);
      obu_payload_size = write_fgm_obu(
          cpi, &fgm_current, data + obu_header_size + reserved_length);
      const size_t length_field_size = obu_finish_length(
          OBU_FILM_GRAIN_MODEL, data, obu_header_size, obu_payload_size,
          reserved_length);
      if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, data) !=
          AVM_CODEC_OK) {
        return AVM_CODEC_ERROR;
      }
      cpi->increase_fgm_counter = true;
      data += obu_header_size + obu_payload_size + length_field_size;
    }
    cpi->fgm = fgm_current;
    cm->cur_frame->fgm_id = cm->fgm_id;
  }

  // R70: begin tile payload packing before metadata and frame headers so the
  // controller can serialize those fragments while worker lanes classify and
  // range-code tile payloads.
  (void)tile_pack_session_begin(cpi);

  // write metadata obus before the frame obu that has the
  // immediate_output_picture flag set
  if (cm->immediate_output_picture)
    data += av2_write_metadata_array(cpi, data, false,
                                     cpi->oxcf.tool_cfg.use_short_metadata);

  // Write banding hints metadata if available
  if (cpi->band_metadata_present && cm->immediate_output_picture) {
    data += av2_write_banding_hints_metadata(cpi, data, &cpi->band_metadata);
  }

  if (cpi->oxcf.tool_cfg.frame_hash_metadata) {
    const avm_film_grain_t *grain_params = &cm->film_grain_params;
    const int apply_grain =
        cm->seq_params.film_grain_params_present && grain_params->apply_grain;
    // write frame hash metadata obu for raw frames before the frame obu that
    // has the tile groups
    const int write_raw_frame_hash =
        ((cpi->oxcf.tool_cfg.frame_hash_metadata & 1) ||
         ((cpi->oxcf.tool_cfg.frame_hash_metadata & 2) && !apply_grain)) &&
        (cm->immediate_output_picture || cm->implicit_output_picture);
    // write frame hash metadata obu for frames with film grain params applied
    // before the frame obu that outputs the frame
    const int write_grain_frame_hash =
        (cpi->oxcf.tool_cfg.frame_hash_metadata & 2) &&
        cm->immediate_output_picture && apply_grain;
    if (write_raw_frame_hash || write_grain_frame_hash) {
      avm_metadata_array_t arr;
      arr.sz = (size_t)write_raw_frame_hash + (size_t)write_grain_frame_hash;
      avm_metadata_t metadata_base;
      metadata_base.is_suffix = 0;
      metadata_base.necessity_idc = AVM_NECESSITY_ADVISORY;
      metadata_base.application_id = AVM_APPID_UNDEFINED;
      ObuHeader obu_header;
      memset(&obu_header, 0, sizeof(obu_header));
      obu_header.obu_tlayer_id = cm->tlayer_id;
      obu_header.obu_mlayer_id = cm->mlayer_id;
      obu_header.obu_xlayer_id = 0;

      if (cpi->oxcf.tool_cfg.use_short_metadata) {
        // SHORT format: write each metadata as separate OBU
        if (write_raw_frame_hash) {
          obu_header.type = OBU_METADATA_SHORT;
          obu_header_size = av2_write_obu_header(obu_header.type, 0, 0, data);
          const size_t reserved_length =
              obu_reserve_length(OBU_METADATA_SHORT);
          uint8_t *const payload = data + obu_header_size + reserved_length;
          obu_payload_size = (uint32_t)av2_write_frame_hash_metadata(
              cpi, payload, NULL, &obu_header);
          // Add trailing bits
          payload[obu_payload_size++] = 0x80;
          size_t length_field_size = obu_finish_length(
              OBU_METADATA_SHORT, data, obu_header_size, obu_payload_size,
              reserved_length);
          if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size,
                                      data) == AVM_CODEC_OK) {
            data += obu_header_size + length_field_size + obu_payload_size;
          } else {
            avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                               "Error writing frame hash metadata OBU size");
          }
        }
        if (write_grain_frame_hash) {
          obu_header.type = OBU_METADATA_SHORT;
          obu_header_size = av2_write_obu_header(obu_header.type, 0, 0, data);
          const size_t reserved_length =
              obu_reserve_length(OBU_METADATA_SHORT);
          uint8_t *const payload = data + obu_header_size + reserved_length;
          obu_payload_size = (uint32_t)av2_write_frame_hash_metadata(
              cpi, payload, grain_params, &obu_header);
          // Add trailing bits
          payload[obu_payload_size++] = 0x80;
          size_t length_field_size = obu_finish_length(
              OBU_METADATA_SHORT, data, obu_header_size, obu_payload_size,
              reserved_length);
          if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size,
                                      data) == AVM_CODEC_OK) {
            data += obu_header_size + length_field_size + obu_payload_size;
          } else {
            avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                               "Error writing frame hash metadata OBU size");
          }
        }
      } else {
        // GROUP format: write all metadata units in one OBU
        obu_header.type = OBU_METADATA_GROUP;
        obu_header_size = av2_write_obu_header(obu_header.type, 0, 0, data);
        const size_t reserved_length =
            obu_reserve_length(OBU_METADATA_GROUP);
        uint8_t *const payload = data + obu_header_size + reserved_length;
        obu_payload_size = 0;
        obu_payload_size += (uint32_t)av2_write_metadata_group_header(
            payload, arr.sz, &metadata_base);
        if (write_raw_frame_hash)
          obu_payload_size += (uint32_t)av2_write_frame_hash_metadata(
              cpi, payload + obu_payload_size, NULL, &obu_header);
        if (write_grain_frame_hash)
          obu_payload_size += (uint32_t)av2_write_frame_hash_metadata(
              cpi, payload + obu_payload_size, grain_params, &obu_header);

        // trailing bits
        payload[obu_payload_size++] = 0x80;

        size_t length_field_size = obu_finish_length(
            OBU_METADATA_GROUP, data, obu_header_size, obu_payload_size,
            reserved_length);
        if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, data) ==
            AVM_CODEC_OK) {
          data += obu_header_size + length_field_size + obu_payload_size;
        } else {
          avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                             "Error writing metadata OBU size");
        }
      }
    }
  }

  OBU_TYPE obu_type = cm->is_leading_picture == 1 ? OBU_LEADING_TILE_GROUP
                                                  : OBU_REGULAR_TILE_GROUP;
  if (cm->current_frame.frame_type == KEY_FRAME)
    obu_type = cpi->no_show_fwd_kf ? OBU_OPEN_LOOP_KEY : OBU_CLOSED_LOOP_KEY;
  if (cm->current_frame.frame_type == S_FRAME)
    obu_type = (cpi->is_ras_frame == 1) ? OBU_RAS_FRAME : OBU_SWITCH;

  if (cm->current_frame.frame_type == INTER_FRAME &&
      cm->features.tip_frame_mode == TIP_FRAME_AS_OUTPUT)
    obu_type = cm->is_leading_picture == 1 ? OBU_LEADING_TIP : OBU_REGULAR_TIP;

  if (cm->bridge_frame_info.is_bridge_frame) obu_type = OBU_BRIDGE_FRAME;

  if (cm->show_existing_frame) {
    obu_type =
        (cm->is_leading_picture == 1 ? OBU_LEADING_SEF : OBU_REGULAR_SEF);
    if (cpi->oxcf.ref_frm_cfg.add_sef_for_hidden_frames &&
        cpi->oxcf.unit_test_cfg.sef_with_order_hint_test) {
      cm->derive_sef_order_hint = 0;
    }
  }

  const int num_tiles = cm->tiles.cols * cm->tiles.rows;
  const int max_tg_num = AVMMIN(cpi->num_tg, num_tiles);
  const int num_tiles_per_tg = num_tiles / max_tg_num;
  const int extra_tiles = num_tiles % max_tg_num;
  // Keep reservation history separate for key, hidden inter, and displayed
  // inter frame OBUs so alternating frame classes do not thrash the hint.
  const int frame_class =
      !cm->show_existing_frame && cm->current_frame.frame_type == INTER_FRAME
          ? ((cm->immediate_output_picture || cm->implicit_output_picture) ? 2
                                                                            : 1)
          : 0;
  const int obu_key = obu_prefix_key(obu_type, frame_class);
  struct avm_write_bit_buffer saved_wb_first_tg = { NULL, 0 };
  int first_saved_wb_bit_offset = 0;
  int start_tile_idx;
  int end_tile_idx = -1;
  for (int tg_idx = 0; tg_idx < max_tg_num; tg_idx++) {
    obu_header_size =
        av2_write_obu_header(obu_type, obu_temporal, obu_layer, data);
    start_tile_idx = end_tile_idx + 1;
    end_tile_idx = start_tile_idx + num_tiles_per_tg - 1;
    if (tg_idx < extra_tiles) end_tile_idx++;
    const size_t reserved_length = obu_reserve_length_key(obu_key);
    const size_t obu_offset = (size_t)(data - dst) + obu_header_size +
                              reserved_length;
    const size_t frame_capacity = tile_dst_capacity(cm);
    const size_t remaining_capacity =
        obu_offset < frame_capacity ? frame_capacity - obu_offset : 0;
    obu_payload_size = write_tilegroup_obu(
        cpi, obu_type, data + obu_header_size + reserved_length,
        &saved_wb_first_tg, max_tg_num, start_tile_idx, end_tile_idx,
        &first_saved_wb_bit_offset, largest_tile_id, remaining_capacity);

    const size_t length_field_size = obu_finish_length_key(
        obu_key, data, obu_header_size, obu_payload_size, reserved_length);
    if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, data) !=
        AVM_CODEC_OK) {
      tile_pack_session_end(cpi);
      return AVM_CODEC_ERROR;
    }

    if (saved_wb_first_tg.bit_buffer && tg_idx == 0) {
      if (length_field_size >= reserved_length)
        saved_wb_first_tg.bit_buffer += length_field_size - reserved_length;
      else
        saved_wb_first_tg.bit_buffer -= reserved_length - length_field_size;
    }
    data += obu_header_size + obu_payload_size + length_field_size;

    if (obu_type == OBU_LEADING_SEF || obu_type == OBU_REGULAR_SEF) break;
    if (obu_type == OBU_LEADING_TIP || obu_type == OBU_REGULAR_TIP) break;
    if (cm->bru.frame_inactive_flag) break;
    if (cm->bridge_frame_info.is_bridge_frame) break;
  }

  // write suffix metadata obus after the frame obu that has the
  // immediate_output_picture flag set
  if (cm->immediate_output_picture)
    data += av2_write_metadata_array(cpi, data, true,
                                     cpi->oxcf.tool_cfg.use_short_metadata);

  if (cpi->scan_type_info_present_flag) {
    avm_metadata_array_t arr;
    arr.sz = 1;
    avm_metadata_t metadata_base;
    metadata_base.is_suffix = 1;
    metadata_base.necessity_idc = AVM_NECESSITY_ADVISORY;
    metadata_base.application_id = AVM_APPID_UNDEFINED;
    ObuHeader obu_header;
    memset(&obu_header, 0, sizeof(obu_header));
    obu_header.obu_tlayer_id = cm->tlayer_id;
    obu_header.obu_mlayer_id = cm->mlayer_id;
    obu_header.obu_xlayer_id = 0;

    if (cpi->oxcf.tool_cfg.use_short_metadata) {
      // SHORT format: write single metadata as OBU_METADATA_SHORT
      data += write_scan_type_metadata(cpi, data, &obu_header, 1);
    } else {
      // GROUP format: write metadata in GROUP OBU
      obu_header.type = OBU_METADATA_GROUP;
      obu_header_size = av2_write_obu_header(obu_header.type, 0, 0, data);
      const size_t reserved_length =
          obu_reserve_length(OBU_METADATA_GROUP);
      uint8_t *const payload = data + obu_header_size + reserved_length;
      obu_payload_size = 0;
      obu_payload_size += (uint32_t)av2_write_metadata_group_header(
          payload, arr.sz, &metadata_base);
      obu_payload_size += (uint32_t)write_scan_type_metadata(
          cpi, payload + obu_payload_size, &obu_header, 0);

      // trailing bits
      payload[obu_payload_size++] = 0x80;

      size_t length_field_size = obu_finish_length(
          OBU_METADATA_GROUP, data, obu_header_size, obu_payload_size,
          reserved_length);
      if (av2_write_uleb_obu_size(obu_header_size, obu_payload_size, data) ==
          AVM_CODEC_OK) {
        data += obu_header_size + length_field_size + obu_payload_size;
      } else {
        avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                           "Error writing metadata OBU size");
      }
    }
  }

  int write_temporal_point_metadata =
      (cpi->write_ci_obu_flag &&
       cpi->common.ci_params_encoder.ci_timing_info_present_flag &&
       cpi->common.ci_params_encoder.timing_info.equal_elemental_interval == 0)
          ? 1
          : 0;
  if (write_temporal_point_metadata) {
    data += write_temporal_point_info_metadata(cpi, data);
  }

  tile_pack_session_end(cpi);
  *size = data - dst;
  return AVM_CODEC_OK;
}

// In addition to writing to the bitstream, this function handles the temporary
// change and restoration of some sequence-level flags when
// single_picture_header_flag is true.
//
// We need to restore these sequence-level flags because av2_pack_bitstream()
// may be called a few times during encoding (to help the encoder make encoding
// decisions) before the final av2_pack_bitstream() call. For these
// intermediate av2_pack_bitstream() calls, some frame-level flags are not set
// yet. So their initial value of 0 will force the corresponding sequence-level
// flag to 0. We need to undo that before returning, otherwise subsequently the
// encoder would be mistaken and not evaluate whether the frame-level flags
// should be set to 1.
int av2_pack_bitstream(AV2_COMP *const cpi, uint8_t *dst, size_t *size,
                       int *const largest_tile_id) {
  AV2_COMMON *const cm = &cpi->common;
  if (cpi->level_params.keep_level_stats != 0 &&
      !is_stat_generation_stage(cpi)) {
    cm->features.frame_symbol_count = 0;
    cpi->dm_frame_symbol_count_overflow = false;
  }

  // For some pairs of sequence-level and frame-level flags, if
  // single_picture_header_flag is true and the frame-level flag is 0, force
  // the sequence-level flag to 0 while writing to the bitstream.

  // Save the sequence-level flags.
  const uint8_t enable_gdf_save = cm->seq_params.enable_gdf;
  const uint8_t enable_cdef_save = cm->seq_params.enable_cdef;
  const uint8_t enable_ccso_save = cm->seq_params.enable_ccso;
  const uint8_t film_grain_params_present_save =
      cm->seq_params.film_grain_params_present;

  if (cm->seq_params.single_picture_header_flag) {
    if (cm->gdf_info.gdf_mode == 0) {
      cm->seq_params.enable_gdf = 0;
    }
    if (!cm->cdef_info.cdef_frame_enable) {
      cm->seq_params.enable_cdef = 0;
    }
    if (!cm->ccso_info.ccso_frame_flag) {
      cm->seq_params.enable_ccso = 0;
    }
    if (!cm->film_grain_params.apply_grain) {
      cm->seq_params.film_grain_params_present = 0;
    }
  }

  const int res = av2_pack_bitstream_internal(cpi, dst, size, largest_tile_id);

  // Restore the sequence-level flags.
  cm->seq_params.enable_gdf = enable_gdf_save;
  cm->seq_params.enable_cdef = enable_cdef_save;
  cm->seq_params.enable_ccso = enable_ccso_save;
  cm->seq_params.film_grain_params_present = film_grain_params_present_save;

  return res;
}
