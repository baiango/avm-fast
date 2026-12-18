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
#include <stdio.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "config/avm_dsp_rtcd.h"
#include "config/avm_scale_rtcd.h"

#include "avm_dsp/avm_dsp_common.h"
#include "avm_dsp/variance.h"
#include "avm_mem/avm_mem.h"
#include "avm_ports/mem.h"
#include "avm_ports/system_state.h"
#include "avm_scale/avm_scale.h"
#include "avm_scale/yv12config.h"

#include "av2/common/entropymv.h"
#include "av2/common/quant_common.h"
#include "av2/common/reconinter.h"  // av2_setup_dst_planes()
#include "av2/common/txb_common.h"
#include "av2/encoder/aq_variance.h"
#include "av2/encoder/av2_quantize.h"
#include "av2/encoder/block.h"
#include "av2/encoder/dwt.h"
#include "av2/encoder/encodeframe.h"
#include "av2/encoder/encodemb.h"
#include "av2/encoder/encodemv.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/encode_strategy.h"
#include "av2/encoder/ethread.h"
#include "av2/encoder/extend.h"
#include "av2/encoder/firstpass.h"
#include "av2/encoder/mcomp.h"
#include "av2/encoder/rd.h"
#include "av2/encoder/reconinter_enc.h"
#include "av2/encoder/scale.h"

#define OUTPUT_FPF 0

#define FIRST_PASS_Q 10.0
#define INTRA_MODE_PENALTY 1024
#define NEW_MV_MODE_PENALTY 32
#define DARK_THRESH 64
#define LOW_MOTION_ERROR_THRESH 25

#define NCOUNT_INTRA_THRESH 8192
#define NCOUNT_INTRA_FACTOR 3

static AVM_INLINE void output_stats(FIRSTPASS_STATS *stats,
                                    struct avm_codec_pkt_list *pktlist) {
  struct avm_codec_cx_pkt pkt;
  pkt.kind = AVM_CODEC_STATS_PKT;
  pkt.data.twopass_stats.buf = stats;
  pkt.data.twopass_stats.sz = sizeof(FIRSTPASS_STATS);
  if (pktlist != NULL) avm_codec_pkt_list_add(pktlist, &pkt);

// TEMP debug code
#if OUTPUT_FPF
  {
    FILE *fpfile;
    fpfile = fopen("firstpass.stt", "a");

    fprintf(fpfile,
            "%12.0lf %12.4lf %12.0lf %12.0lf %12.0lf %12.4lf %12.4lf"
            "%12.4lf %12.4lf %12.4lf %12.4lf %12.4lf %12.4lf %12.4lf %12.4lf"
            "%12.4lf %12.4lf %12.0lf %12.0lf %12.0lf %12.4lf %12.4lf\n",
            stats->frame, stats->weight, stats->intra_error, stats->coded_error,
            stats->sr_coded_error, stats->pcnt_inter, stats->pcnt_motion,
            stats->pcnt_second_ref, stats->pcnt_neutral, stats->intra_skip_pct,
            stats->inactive_zone_rows, stats->inactive_zone_cols, stats->MVr,
            stats->mvr_abs, stats->MVc, stats->mvc_abs, stats->MVrv,
            stats->MVcv, stats->mv_in_out_count, stats->new_mv_count,
            stats->count, stats->duration);
    fclose(fpfile);
  }
#endif
}

void av2_twopass_zero_stats(FIRSTPASS_STATS *section) {
  section->frame = 0.0;
  section->weight = 0.0;
  section->intra_error = 0.0;
  section->frame_avg_wavelet_energy = 0.0;
  section->coded_error = 0.0;
  section->sr_coded_error = 0.0;
  section->pcnt_inter = 0.0;
  section->pcnt_motion = 0.0;
  section->pcnt_second_ref = 0.0;
  section->pcnt_neutral = 0.0;
  section->intra_skip_pct = 0.0;
  section->inactive_zone_rows = 0.0;
  section->inactive_zone_cols = 0.0;
  section->MVr = 0.0;
  section->mvr_abs = 0.0;
  section->MVc = 0.0;
  section->mvc_abs = 0.0;
  section->MVrv = 0.0;
  section->MVcv = 0.0;
  section->mv_in_out_count = 0.0;
  section->new_mv_count = 0.0;
  section->count = 0.0;
  section->duration = 1.0;
}

void av2_accumulate_stats(FIRSTPASS_STATS *section,
                          const FIRSTPASS_STATS *frame) {
  section->frame += frame->frame;
  section->weight += frame->weight;
  section->intra_error += frame->intra_error;
  section->frame_avg_wavelet_energy += frame->frame_avg_wavelet_energy;
  section->coded_error += frame->coded_error;
  section->sr_coded_error += frame->sr_coded_error;
  section->pcnt_inter += frame->pcnt_inter;
  section->pcnt_motion += frame->pcnt_motion;
  section->pcnt_second_ref += frame->pcnt_second_ref;
  section->pcnt_neutral += frame->pcnt_neutral;
  section->intra_skip_pct += frame->intra_skip_pct;
  section->inactive_zone_rows += frame->inactive_zone_rows;
  section->inactive_zone_cols += frame->inactive_zone_cols;
  section->MVr += frame->MVr;
  section->mvr_abs += frame->mvr_abs;
  section->MVc += frame->MVc;
  section->mvc_abs += frame->mvc_abs;
  section->MVrv += frame->MVrv;
  section->MVcv += frame->MVcv;
  section->mv_in_out_count += frame->mv_in_out_count;
  section->new_mv_count += frame->new_mv_count;
  section->count += frame->count;
  section->duration += frame->duration;
}

void av2_end_first_pass(AV2_COMP *cpi) {
  if (cpi->twopass.stats_buf_ctx->total_stats)
    output_stats(cpi->twopass.stats_buf_ctx->total_stats, cpi->output_pkt_list);
}

static avm_variance_fn_t highbd_get_block_variance_fn(BLOCK_SIZE bsize,
                                                      int bd) {
  switch (bd) {
    default:
      switch (bsize) {
        case BLOCK_8X8: return avm_highbd_8_mse8x8;
        case BLOCK_16X8: return avm_highbd_8_mse16x8;
        case BLOCK_8X16: return avm_highbd_8_mse8x16;
        default: return avm_highbd_8_mse16x16;
      }
      break;
    case 10:
      switch (bsize) {
        case BLOCK_8X8: return avm_highbd_10_mse8x8;
        case BLOCK_16X8: return avm_highbd_10_mse16x8;
        case BLOCK_8X16: return avm_highbd_10_mse8x16;
        default: return avm_highbd_10_mse16x16;
      }
      break;
    case 12:
      switch (bsize) {
        case BLOCK_8X8: return avm_highbd_12_mse8x8;
        case BLOCK_16X8: return avm_highbd_12_mse16x8;
        case BLOCK_8X16: return avm_highbd_12_mse8x16;
        default: return avm_highbd_12_mse16x16;
      }
      break;
  }
}

static unsigned int highbd_get_prediction_error(BLOCK_SIZE bsize,
                                                const struct buf_2d *src,
                                                const struct buf_2d *ref,
                                                int bd) {
  unsigned int sse;
  const avm_variance_fn_t fn = highbd_get_block_variance_fn(bsize, bd);
  fn(src->buf, src->stride, ref->buf, ref->stride, &sse);
  return sse;
}

// Refine the motion search range according to the frame dimension
// for first pass test.
static int get_search_range(const InitialDimensions *initial_dimensions,
                            int enable_high_motion) {
  int sr = 0;
  const int dim = AVMMIN(initial_dimensions->width, initial_dimensions->height);

  const int max_full_range =
      enable_high_motion ? MAX_FULL_PEL_VAL : LOW_MOTION_MAX_FULL_PEL_VAL;
  while ((dim << sr) < max_full_range) ++sr;
  return sr;
}

typedef struct {
  const search_site_config *search_sites;
  int step_param;
  int fine_search_interval;
  MvSubpelPrecision pb_mv_precision;
  int shape_valid[5];
  FULLPEL_MOTION_SEARCH_PARAMS shape_params[5];
} FirstPassMotionSearchCache;

static AVM_INLINE int firstpass_motion_search_shape(BLOCK_SIZE bsize) {
  switch (bsize) {
    case BLOCK_16X16: return 0;
    case BLOCK_16X8: return 1;
    case BLOCK_8X16: return 2;
    case BLOCK_32X32: return 4;
    default:
      assert(bsize == BLOCK_8X8);
      return 3;
  }
}

static AVM_INLINE void init_firstpass_motion_search_cache(
    AV2_COMP *cpi, FirstPassMotionSearchCache *cache) {
  const AV2_COMMON *const cm = &cpi->common;
  const int sr = get_search_range(&cpi->initial_dimensions,
                                  cpi->oxcf.tool_cfg.enable_high_motion);
  cache->search_sites = cpi->mv_search_params.search_site_cfg[SS_CFG_FPF];
  cache->step_param = 3 + sr;
  cache->fine_search_interval =
      cpi->is_screen_content_type && cm->features.allow_intrabc;
  cache->pb_mv_precision = cm->features.fr_mv_precision;
  for (int i = 0; i < 5; ++i) cache->shape_valid[i] = 0;
}

static AVM_INLINE FULLPEL_MOTION_SEARCH_PARAMS *firstpass_get_ms_params(
    AV2_COMP *cpi, MACROBLOCK *x, const MV *ref_mv,
    FirstPassMotionSearchCache *search_cache) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const BLOCK_SIZE bsize = xd->mi[0]->sb_type[xd->tree_type == CHROMA_PART];
  const int shape = firstpass_motion_search_shape(bsize);
  FULLPEL_MOTION_SEARCH_PARAMS *ms_params = &search_cache->shape_params[shape];
  if (!search_cache->shape_valid[shape]) {
    av2_make_default_fullpel_ms_params(
        ms_params, cpi, x, bsize, ref_mv, search_cache->pb_mv_precision,
        /*is_ibc_cost=*/0, search_cache->search_sites,
        search_cache->fine_search_interval);
    av2_set_mv_search_method(ms_params, search_cache->search_sites, NSTEP);
    search_cache->shape_valid[shape] = 1;
  }
  const MvSubpelPrecision pb_mv_precision = search_cache->pb_mv_precision;
  ms_params->fine_search_interval = search_cache->fine_search_interval;
  ms_params->mv_limits = x->mv_limits;
  av2_set_mv_search_range(&ms_params->mv_limits, ref_mv, pb_mv_precision);
  ms_params->mv_cost_params.ref_mv = ref_mv;
  ms_params->mv_cost_params.full_ref_mv = get_fullmv_from_mv(ref_mv);
  return ms_params;
}

static AVM_INLINE void first_pass_motion_search(
    AV2_COMP *cpi, MACROBLOCK *x, const MV *ref_mv, FULLPEL_MV *best_mv,
    int *best_motion_err, FirstPassMotionSearchCache *search_cache) {
  const int new_mv_mode_penalty = NEW_MV_MODE_PENALTY;
  // Any completed search adds the mandatory new-vector penalty to a
  // nonnegative error, so it cannot strictly beat a collocated incumbent that
  // is already at or below that penalty. Golden and alternate reference
  // searches start from zero with exactly that collocated error.
  if (is_zero_mv(ref_mv) && *best_motion_err <= new_mv_mode_penalty) {
    return;
  }
  FULLPEL_MV start_mv = get_fullmv_from_mv(ref_mv);
  int tmp_err;
  FULLPEL_MOTION_SEARCH_PARAMS *ms_params =
      firstpass_get_ms_params(cpi, x, ref_mv, search_cache);
  const MvSubpelPrecision pb_mv_precision = search_cache->pb_mv_precision;

  full_pel_lower_mv_precision(&start_mv, pb_mv_precision);

  FULLPEL_MV this_best_mv;
  tmp_err = av2_full_pixel_search(start_mv, ms_params,
                                  search_cache->step_param, NULL,
                                  &this_best_mv, NULL);
  assert(IMPLIES(
      !enable_adaptive_mvd_resolution(&cpi->common, x->e_mbd.mi[0]),
      is_this_mv_precision_compliant(get_mv_from_fullmv(&this_best_mv),
                                     pb_mv_precision)));

  if (tmp_err < INT_MAX) {
    const MSBuffers *ms_buffers = &ms_params->ms_buffers;
    tmp_err = av2_get_mvpred_sse(&ms_params->mv_cost_params, this_best_mv,
                                 ms_params->vfp, ms_buffers->src,
                                 ms_buffers->ref) +
              new_mv_mode_penalty;
  }

  if (tmp_err < *best_motion_err) {
    *best_motion_err = tmp_err;
    *best_mv = this_best_mv;
  }
}

static BLOCK_SIZE get_bsize(const CommonModeInfoParams *const mi_params,
                            int mb_row, int mb_col) {
  if (mi_size_wide[BLOCK_16X16] * mb_col + mi_size_wide[BLOCK_8X8] <
      mi_params->mi_cols) {
    return mi_size_wide[BLOCK_16X16] * mb_row + mi_size_wide[BLOCK_8X8] <
                   mi_params->mi_rows
               ? BLOCK_16X16
               : BLOCK_16X8;
  } else {
    return mi_size_wide[BLOCK_16X16] * mb_row + mi_size_wide[BLOCK_8X8] <
                   mi_params->mi_rows
               ? BLOCK_8X16
               : BLOCK_8X8;
  }
}

static int find_fp_qindex(avm_bit_depth_t bit_depth) {
  avm_clear_system_state();
  return av2_find_qindex(FIRST_PASS_Q, bit_depth, 0,
                         bit_depth == AVM_BITS_8    ? QINDEX_RANGE_8_BITS - 1
                         : bit_depth == AVM_BITS_10 ? QINDEX_RANGE_10_BITS - 1
                                                    : QINDEX_RANGE_12_BITS - 1);
}

static double raw_motion_error_stdev_full(int *raw_motion_err_list,
                                          int raw_motion_err_counts) {
  int64_t sum_raw_err = 0;
  double raw_err_avg = 0;
  double raw_err_stdev = 0;
  if (raw_motion_err_counts == 0) return 0;

  int i;
  for (i = 0; i < raw_motion_err_counts; i++) {
    sum_raw_err += raw_motion_err_list[i];
  }
  raw_err_avg = (double)sum_raw_err / raw_motion_err_counts;
  for (i = 0; i < raw_motion_err_counts; i++) {
    raw_err_stdev += (raw_motion_err_list[i] - raw_err_avg) *
                     (raw_motion_err_list[i] - raw_err_avg);
  }
  // Calculate the standard deviation for the motion error of all the inter
  // blocks of the 0,0 motion using the last source
  // frame as the reference.
  raw_err_stdev = sqrt(raw_err_stdev / raw_motion_err_counts);
  return raw_err_stdev;
}

static double raw_motion_error_stdev(int *raw_motion_err_list,
                                     int raw_motion_err_counts, int mb_rows,
                                     int mb_cols) {
  if (raw_motion_err_counts == 0) return 0;
  if (mb_rows <= 0 || mb_cols <= 0 ||
      mb_rows * mb_cols != raw_motion_err_counts) {
    return raw_motion_error_stdev_full(raw_motion_err_list,
                                       raw_motion_err_counts);
  }
  int64_t sum_sample = 0;
  int sample_count = 0;
  for (int r = 0; r < mb_rows; r += 2) {
    for (int c = 0; c < mb_cols; c += 2) {
      sum_sample += raw_motion_err_list[r * mb_cols + c];
      ++sample_count;
    }
  }
  if (sample_count < 8 || sample_count * 8 < raw_motion_err_counts) {
    return raw_motion_error_stdev_full(raw_motion_err_list,
                                       raw_motion_err_counts);
  }
  const double avg = (double)sum_sample / sample_count;
  double var = 0;
  for (int r = 0; r < mb_rows; r += 2) {
    for (int c = 0; c < mb_cols; c += 2) {
      const double d = raw_motion_err_list[r * mb_cols + c] - avg;
      var += d * d;
    }
  }
  const double stdev = sqrt(var / sample_count);
  // The only consumer compares dispersion with MAX_RAW_ERR_VAR; fall back to
  // the full pass anywhere near that decision threshold or near zero.
  if (stdev <= 1.0 || stdev <= 2.0 * MAX_RAW_ERR_VAR) {
    return raw_motion_error_stdev_full(raw_motion_err_list,
                                       raw_motion_err_counts);
  }
  return stdev;
}

// Computes the first-level Haar high-pass terms for an 8-wide row. The deeper
// levels of the dyadic transform only touch the top-left 4x4 block, which is
// excluded by av2_haar_ac_sad(..., 8, 8, 8), so the returned AC sum depends
// only on this level.
static AVM_INLINE void firstpass_haar_row_lv0(const uint16_t *src,
                                              tran_low_t low[4],
                                              tran_low_t high[4]) {
  const tran_low_t x0 = (tran_low_t)src[0] << 2;
  const tran_low_t x1 = (tran_low_t)src[1] << 2;
  const tran_low_t x2 = (tran_low_t)src[2] << 2;
  const tran_low_t x3 = (tran_low_t)src[3] << 2;
  const tran_low_t x4 = (tran_low_t)src[4] << 2;
  const tran_low_t x5 = (tran_low_t)src[5] << 2;
  const tran_low_t x6 = (tran_low_t)src[6] << 2;
  const tran_low_t x7 = (tran_low_t)src[7] << 2;
  const tran_low_t h0 = x1 - ((x0 + x2 + 1) >> 1);
  const tran_low_t h1 = x3 - ((x2 + x4 + 1) >> 1);
  const tran_low_t h2 = x5 - ((x4 + x6 + 1) >> 1);
  const tran_low_t h3 = x7 - x6;
  high[0] = h0;
  high[1] = h1;
  high[2] = h2;
  high[3] = h3;
  low[0] = x0 * 2 + ((h0 + h0 + 1) >> 1);
  low[1] = x2 * 2 + ((h0 + h1 + 1) >> 1);
  low[2] = x4 * 2 + ((h1 + h2 + 1) >> 1);
  low[3] = x6 * 2 + ((h2 + h3 + 1) >> 1);
}

static AVM_INLINE int firstpass_haar_8x8_lv0_ac(const tran_low_t low[8][4],
                                                const tran_low_t high[8][4]) {
  int sum = 0;
  // Columns 4..7: horizontal high-pass band, all vertical outputs included.
  for (int c = 0; c < 4; ++c) {
    const tran_low_t x0 = high[0][c];
    const tran_low_t x1 = high[1][c];
    const tran_low_t x2 = high[2][c];
    const tran_low_t x3 = high[3][c];
    const tran_low_t x4 = high[4][c];
    const tran_low_t x5 = high[5][c];
    const tran_low_t x6 = high[6][c];
    const tran_low_t x7 = high[7][c];
    const tran_low_t h0 = (x1 * 2 - (x0 + x2) + 2) >> 2;
    const tran_low_t h1 = (x3 * 2 - (x2 + x4) + 2) >> 2;
    const tran_low_t h2 = (x5 * 2 - (x4 + x6) + 2) >> 2;
    const tran_low_t h3 = (x7 - x6 + 1) >> 1;
    const tran_low_t l0 = x0 + ((h0 + h0 + 1) >> 1);
    const tran_low_t l1 = x2 + ((h0 + h1 + 1) >> 1);
    const tran_low_t l2 = x4 + ((h1 + h2 + 1) >> 1);
    const tran_low_t l3 = x6 + ((h2 + h3 + 1) >> 1);
    sum += abs(l0) + abs(l1) + abs(l2) + abs(l3);
    sum += abs(h0) + abs(h1) + abs(h2) + abs(h3);
  }
  // Columns 0..3: only vertical high-pass rows 4..7 are included.
  for (int c = 0; c < 4; ++c) {
    const tran_low_t x0 = low[0][c];
    const tran_low_t x1 = low[1][c];
    const tran_low_t x2 = low[2][c];
    const tran_low_t x3 = low[3][c];
    const tran_low_t x4 = low[4][c];
    const tran_low_t x5 = low[5][c];
    const tran_low_t x6 = low[6][c];
    const tran_low_t x7 = low[7][c];
    const tran_low_t h0 = (x1 * 2 - (x0 + x2) + 2) >> 2;
    const tran_low_t h1 = (x3 * 2 - (x2 + x4) + 2) >> 2;
    const tran_low_t h2 = (x5 * 2 - (x4 + x6) + 2) >> 2;
    const tran_low_t h3 = (x7 - x6 + 1) >> 1;
    sum += abs(h0) + abs(h1) + abs(h2) + abs(h3);
  }
  return sum;
}

static int firstpass_haar_ac_sad_16x16(const uint16_t *buf, int stride) {
  int total = 0;
  for (int band = 0; band < 2; ++band) {
    tran_low_t low_l[8][4], high_l[8][4], low_r[8][4], high_r[8][4];
    for (int r = 0; r < 8; ++r) {
      const uint16_t *row = buf + (band * 8 + r) * stride;
      firstpass_haar_row_lv0(row, low_l[r], high_l[r]);
      firstpass_haar_row_lv0(row + 8, low_r[r], high_r[r]);
    }
    total += firstpass_haar_8x8_lv0_ac(low_l, high_l);
    total += firstpass_haar_8x8_lv0_ac(low_r, high_r);
  }
  return total;
}

#define UL_INTRA_THRESH 50
#define INVALID_ROW -1
// Computes and returns the intra pred error of a block.
// intra pred error: sum of squared error of the intra predicted residual.
// Inputs:
//   cpi: the encoder setting. Only a few params in it will be used.
//   this_frame: the current frame buffer.
//   tile: tile information (not used in first pass, already init to zero)
//   mb_row: row index in the unit of first pass block size.
//   mb_col: column index in the unit of first pass block size.
//   y_offset: the offset of y frame buffer, indicating the starting point of
//             the current block.
//   uv_offset: the offset of u and v frame buffer, indicating the starting
//              point of the current block.
//   fp_block_size: first pass block size.
//   qindex: quantization step size to encode the frame.
//   stats: frame encoding stats.
// Modifies:
//   stats->intra_skip_count
//   stats->image_data_start_row
//   stats->intra_factor
//   stats->brightness_factor
//   stats->intra_error
//   stats->frame_avg_wavelet_energy
// Returns:
//   this_intra_error.
static int firstpass_intra_prediction(
    AV2_COMP *cpi, ThreadData *td, YV12_BUFFER_CONFIG *const this_frame,
    const TileInfo *const tile, const int mb_row, const int mb_col,
    const int y_offset, const int uv_offset, const int src_yoffset,
    const BLOCK_SIZE fp_block_size, const int qindex,
    FRAME_STATS *const stats) {
  const AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const SequenceHeader *const seq_params = &cm->seq_params;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  const int mb_scale = mi_size_wide[fp_block_size];
  const int use_dc_pred = (mb_col || mb_row) && (!mb_col || !mb_row);
  const int num_planes = av2_num_planes(cm);
  const BLOCK_SIZE bsize = get_bsize(mi_params, mb_row, mb_col);
  const int mi_width = mi_size_wide[bsize];
  const int mi_height = mi_size_high[bsize];
  const int x_inside_boundary =
      AVMMIN(mi_width, mi_params->mi_cols - xd->mi_col);
  const int y_inside_boundary =
      AVMMIN(mi_height, mi_params->mi_rows - xd->mi_row);

  avm_clear_system_state();
  set_mi_offsets(mi_params, xd, mb_row * mb_scale, mb_col * mb_scale,
                 x_inside_boundary, y_inside_boundary);
  xd->plane[0].dst.buf = this_frame->y_buffer + y_offset;
  xd->plane[1].dst.buf = this_frame->u_buffer + uv_offset;
  xd->plane[2].dst.buf = this_frame->v_buffer + uv_offset;
  xd->left_available = (mb_col != 0);
  xd->mi[0]->sb_type[xd->tree_type == CHROMA_PART] = bsize;
  xd->mi[0]->ref_frame[0] = INTRA_FRAME;
  set_mi_row_col(cm, xd, tile, mb_row * mb_scale, mi_size_high[bsize],
                 mb_col * mb_scale, mi_size_wide[bsize], mi_params->mi_rows,
                 mi_params->mi_cols, NULL);
  set_plane_n4(xd, mi_size_wide[bsize], mi_size_high[bsize], num_planes, NULL);
  xd->mi[0]->segment_id = 0;
  xd->lossless[xd->mi[0]->segment_id] = (qindex == 0);
  xd->mi[0]->mode = DC_PRED;
  xd->mi[0]->tx_size =
      use_dc_pred ? (bsize >= fp_block_size ? TX_16X16 : TX_8X8) : TX_4X4;

  int this_intra_error;
  int use_intra_estimate = 0;
  int estimated_intra_error = 0;
  if (!frame_is_intra_only(cm) && cpi->unscaled_last_source != NULL) {
    const int bw = mi_width << MI_SIZE_LOG2;
    const int bh = mi_height << MI_SIZE_LOG2;
    const int src_stride = x->plane[0].src.stride;
    const uint16_t *const src_buf = x->plane[0].src.buf;
    const uint16_t *const prev_buf =
        cpi->unscaled_last_source->y_buffer + src_yoffset;
    const int prev_stride = cpi->unscaled_last_source->y_stride;
    uint64_t sse = 0;
    for (int yy = 0; yy < bh; ++yy) {
      const uint16_t *sr = src_buf + yy * src_stride;
      const uint16_t *pr = prev_buf + yy * prev_stride;
      for (int xx = 0; xx < bw; ++xx) {
        const int d = (int)sr[xx] - (int)pr[xx];
        sse += (uint64_t)(d * d);
      }
    }
    int raw_err = INT_MAX;
    switch (seq_params->bit_depth) {
      case AVM_BITS_8: raw_err = (int)(uint32_t)sse; break;
      case AVM_BITS_10:
        raw_err = (int)(uint32_t)ROUND_POWER_OF_TWO(sse, 4);
        break;
      case AVM_BITS_12:
        raw_err = (int)(uint32_t)ROUND_POWER_OF_TWO(sse, 8);
        break;
      default: break;
    }
    if (raw_err <= LOW_MOTION_ERROR_THRESH) {
      int bsum = 0;
      int bcount = 0;
      if (mb_row > 0) {
        const uint16_t *top = src_buf - src_stride;
        for (int xx = 0; xx < bw; ++xx) {
          bsum += top[xx];
          ++bcount;
        }
      }
      if (mb_col > 0) {
        for (int yy = 0; yy < bh; ++yy) {
          bsum += src_buf[yy * src_stride - 1];
          ++bcount;
        }
      }
      int bmean = 0;
      if (bcount > 0) {
        bmean = (bsum + bcount / 2) / bcount;
      } else {
        int64_t ssum = 0;
        for (int yy = 0; yy < bh; ++yy) {
          const uint16_t *sr = src_buf + yy * src_stride;
          for (int xx = 0; xx < bw; ++xx) ssum += sr[xx];
        }
        bmean = (int)((ssum + (bw * bh) / 2) / (bw * bh));
      }
      int64_t dc_err = 0;
      for (int yy = 0; yy < bh; ++yy) {
        const uint16_t *sr = src_buf + yy * src_stride;
        for (int xx = 0; xx < bw; ++xx) {
          const int d = (int)sr[xx] - bmean;
          dc_err += (int64_t)d * d;
        }
      }
      int est = 0;
      switch (seq_params->bit_depth) {
        case AVM_BITS_8: est = (int)dc_err; break;
        case AVM_BITS_10: est = (int)(dc_err >> 4); break;
        case AVM_BITS_12: est = (int)(dc_err >> 8); break;
        default: break;
      }
      if (est >= raw_err * 4 + 32) {
        estimated_intra_error = est;
        use_intra_estimate = 1;
      }
    }
  }
  if (use_intra_estimate) {
    this_intra_error = estimated_intra_error;
  } else {
    av2_encode_intra_block_plane(cpi, x, bsize, 0, DRY_RUN_NORMAL, 0);
    this_intra_error = avm_get_mb_ss(x->plane[0].src_diff);
    switch (seq_params->bit_depth) {
      case AVM_BITS_8: break;
      case AVM_BITS_10: this_intra_error >>= 4; break;
      case AVM_BITS_12: this_intra_error >>= 8; break;
      default:
        assert(0 &&
               "seq_params->bit_depth should be AVM_BITS_8, "
               "AVM_BITS_10 or AVM_BITS_12");
        return -1;
    }
  }

  if (this_intra_error < UL_INTRA_THRESH) {
    ++stats->intra_skip_count;
  } else if ((mb_col > 0) && (stats->image_data_start_row == INVALID_ROW)) {
    stats->image_data_start_row = mb_row;
  }

  avm_clear_system_state();
  double log_intra = log(this_intra_error + 1.0);
  if (log_intra < 10.0) {
    stats->intra_factor += 1.0 + ((10.0 - log_intra) * 0.05);
  } else {
    stats->intra_factor += 1.0;
  }

  int level_sample;
  level_sample = x->plane[0].src.buf[0];

  switch (seq_params->bit_depth) {
    case AVM_BITS_8: break;
    case AVM_BITS_10: level_sample >>= 2; break;
    case AVM_BITS_12: level_sample >>= 4; break;
    default:
      assert(0 &&
             "seq_params->bit_depth should be AVM_BITS_8, "
             "AVM_BITS_10 or AVM_BITS_12");
      return -1;
  }
  if ((level_sample < DARK_THRESH) && (log_intra < 9.0)) {
    stats->brightness_factor += 1.0 + (0.01 * (DARK_THRESH - level_sample));
  } else {
    stats->brightness_factor += 1.0;
  }

  // Intrapenalty below deals with situations where the intra and inter
  // error scores are very low (e.g. a plain black frame).
  // We do not have special cases in first pass for 0,0 and nearest etc so
  // all inter modes carry an overhead cost estimate for the mv.
  // When the error score is very low this causes us to pick all or lots of
  // INTRA modes and throw lots of key frames.
  // This penalty adds a cost matching that of a 0,0 mv to the intra case.
  this_intra_error += INTRA_MODE_PENALTY;

  // Accumulate the intra error.
  stats->intra_error += (int64_t)this_intra_error;

  const int stride = x->plane[0].src.stride;
  uint16_t *buf = x->plane[0].src.buf;
  stats->frame_avg_wavelet_energy +=
      firstpass_haar_ac_sad_16x16(buf, stride);

  return this_intra_error;
}

// Returns the sum of square error between source and reference blocks.
static int get_prediction_error_bitdepth(const int bitdepth,
                                         const BLOCK_SIZE block_size,
                                         const struct buf_2d *src,
                                         const struct buf_2d *ref) {
  return highbd_get_prediction_error(block_size, src, ref, bitdepth);
}

// Computes the prediction errors of a source block against two reference
// blocks in a single traversal of the source. Bit-depth scaling matches the
// avm_highbd_*_mse routines.
static void fused_prediction_errors(const int bitdepth,
                                    const BLOCK_SIZE block_size,
                                    const struct buf_2d *src,
                                    const struct buf_2d *ref1,
                                    const struct buf_2d *ref2, int *err1,
                                    int *err2) {
  int w, h;
  switch (block_size) {
    case BLOCK_8X8: w = 8; h = 8; break;
    case BLOCK_16X8: w = 16; h = 8; break;
    case BLOCK_8X16: w = 8; h = 16; break;
    default: w = 16; h = 16; break;
  }
  const uint16_t *s = src->buf;
  const uint16_t *r1 = ref1->buf;
  const uint16_t *r2 = ref2->buf;
  const int src_stride = src->stride;
  const int ref1_stride = ref1->stride;
  const int ref2_stride = ref2->stride;
  uint64_t sse1;
  uint64_t sse2;
#if defined(__aarch64__)
  int32x4_t q1_lo = vdupq_n_s32(0);
  int32x4_t q1_hi = vdupq_n_s32(0);
  int32x4_t q2_lo = vdupq_n_s32(0);
  int32x4_t q2_hi = vdupq_n_s32(0);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; x += 8) {
      const uint16x8_t sv = vld1q_u16(s + x);
      const int16x8_t d1 =
          vsubq_s16(vreinterpretq_s16_u16(sv),
                    vreinterpretq_s16_u16(vld1q_u16(r1 + x)));
      const int16x8_t d2 =
          vsubq_s16(vreinterpretq_s16_u16(sv),
                    vreinterpretq_s16_u16(vld1q_u16(r2 + x)));
      q1_lo = vmlal_s16(q1_lo, vget_low_s16(d1), vget_low_s16(d1));
      q1_hi = vmlal_high_s16(q1_hi, d1, d1);
      q2_lo = vmlal_s16(q2_lo, vget_low_s16(d2), vget_low_s16(d2));
      q2_hi = vmlal_high_s16(q2_hi, d2, d2);
    }
    s += src_stride;
    r1 += ref1_stride;
    r2 += ref2_stride;
  }
  uint64x2_t p1 =
      vpaddlq_u32(vreinterpretq_u32_s32(vaddq_s32(q1_lo, q1_hi)));
  sse1 = (uint64_t)vgetq_lane_u64(p1, 0) + vgetq_lane_u64(p1, 1);
  uint64x2_t p2 =
      vpaddlq_u32(vreinterpretq_u32_s32(vaddq_s32(q2_lo, q2_hi)));
  sse2 = (uint64_t)vgetq_lane_u64(p2, 0) + vgetq_lane_u64(p2, 1);
#else
  sse1 = 0;
  sse2 = 0;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const int d1 = (int)s[x] - (int)r1[x];
      const int d2 = (int)s[x] - (int)r2[x];
      sse1 += (uint64_t)(d1 * d1);
      sse2 += (uint64_t)(d2 * d2);
    }
    s += src_stride;
    r1 += ref1_stride;
    r2 += ref2_stride;
  }
#endif
  switch (bitdepth) {
    case AVM_BITS_8:
      *err1 = (int)(uint32_t)sse1;
      *err2 = (int)(uint32_t)sse2;
      break;
    case AVM_BITS_10:
      *err1 = (int)(uint32_t)ROUND_POWER_OF_TWO(sse1, 4);
      *err2 = (int)(uint32_t)ROUND_POWER_OF_TWO(sse2, 4);
      break;
    case AVM_BITS_12:
      *err1 = (int)(uint32_t)ROUND_POWER_OF_TWO(sse1, 8);
      *err2 = (int)(uint32_t)ROUND_POWER_OF_TWO(sse2, 8);
      break;
    default:
      assert(0 && "seq_params->bit_depth should be AVM_BITS_8, "
                  "AVM_BITS_10 or AVM_BITS_12");
      *err1 = 0;
      *err2 = 0;
      break;
  }
}

// Accumulates motion vector stats.
// Modifies member variables of "stats".
static void accumulate_mv_stats(const MV best_mv, const FULLPEL_MV mv,
                                const int mb_row, const int mb_col,
                                const int mb_rows, const int mb_cols,
                                MV *last_mv, FRAME_STATS *stats) {
  if (is_zero_mv(&best_mv)) return;

  ++stats->mv_count;
  // Non-zero vector, was it different from the last non zero vector?
  if (!is_equal_mv(&best_mv, last_mv)) ++stats->new_mv_count;
  *last_mv = best_mv;

  // Does each vector component point inwards or outwards? The middle row and
  // column are excluded exactly as the half-frame branch did.
  const int row_side =
      (mb_row > mb_rows / 2) - (mb_row < mb_rows / 2);
  const int col_side =
      (mb_col > mb_cols / 2) - (mb_col < mb_cols / 2);
  const int mv_row_sign = (mv.row > 0) - (mv.row < 0);
  const int mv_col_sign = (mv.col > 0) - (mv.col < 0);
  stats->sum_in_vectors +=
      row_side * mv_row_sign + col_side * mv_col_sign;
}

#define NOISE_MOTION_ERROR_CAP 65536
#define NOISE_SAMPLE_COLS 8
#define NOISE_SAMPLE_ROWS 4

// Estimates a raw-motion-error gate from the spatial sensor-noise level of the
// current source frame. The contribution is only applied when exposure and
// the sampled block means are stable between the current and previous source.
static int estimate_low_motion_error_thresh(const AV2_COMP *cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  const YV12_BUFFER_CONFIG *const src = cpi->source;
  const YV12_BUFFER_CONFIG *const last = cpi->unscaled_last_source;
  if (frame_is_intra_only(cm) || src == NULL || last == NULL) {
    return LOW_MOTION_ERROR_THRESH;
  }
  const int w = src->y_crop_width;
  const int h = src->y_crop_height;
  if (w < 16 || h < 16 || last->y_crop_width != w ||
      last->y_crop_height != h) {
    return LOW_MOTION_ERROR_THRESH;
  }
  const int src_stride = src->y_stride;
  const int last_stride = last->y_stride;
  int shift = 0;
  switch (cm->seq_params.bit_depth) {
    case AVM_BITS_10: shift = 2; break;
    case AVM_BITS_12: shift = 4; break;
    default: break;
  }
  enum {
    NUM_SAMPLES = NOISE_SAMPLE_COLS * NOISE_SAMPLE_ROWS,
    BLOCK_PIXELS = 256
  };
  int block_noise[NUM_SAMPLES];
  int64_t sum_abs_diff = 0;
  int64_t total_src = 0;
  int64_t total_last = 0;
  int n = 0;
  for (int r = 0; r < NOISE_SAMPLE_ROWS; ++r) {
    const int y = r * (h - 16) / (NOISE_SAMPLE_ROWS - 1);
    for (int c = 0; c < NOISE_SAMPLE_COLS; ++c) {
      const int x = c * (w - 16) / (NOISE_SAMPLE_COLS - 1);
      const uint16_t *const base = src->y_buffer + y * src_stride + x;
      const uint16_t *const last_base = last->y_buffer + y * last_stride + x;
      int ssum = 0;
      int lsum = 0;
      for (int yy = 0; yy < 16; ++yy) {
        const uint16_t *const srow = base + yy * src_stride;
        const uint16_t *const lrow = last_base + yy * last_stride;
        for (int xx = 0; xx < 16; ++xx) {
          ssum += (int)(srow[xx] >> shift);
          lsum += (int)(lrow[xx] >> shift);
        }
      }
      total_src += ssum;
      total_last += lsum;
      sum_abs_diff += abs(ssum - lsum);
      int lap_sum = 0;
      for (int yy = 1; yy < 15; ++yy) {
        const uint16_t *const row = base + yy * src_stride;
        const uint16_t *const up = row - src_stride;
        const uint16_t *const dn = row + src_stride;
        for (int xx = 1; xx < 15; ++xx) {
          const int p = (int)(row[xx] >> shift);
          const int u = (int)(up[xx] >> shift);
          const int d = (int)(dn[xx] >> shift);
          const int l = (int)(row[xx - 1] >> shift);
          const int ri = (int)(row[xx + 1] >> shift);
          lap_sum += abs(4 * p - u - d - l - ri);
        }
      }
      block_noise[n++] = lap_sum / (14 * 14);
    }
  }
  const int pixels_total = NUM_SAMPLES * BLOCK_PIXELS;
  int64_t diff_total = total_src - total_last;
  if (diff_total < 0) diff_total = -diff_total;
  if (diff_total > pixels_total ||
      sum_abs_diff > (int64_t)pixels_total * 3 / 2) {
    return LOW_MOTION_ERROR_THRESH;
  }
  for (int i = 1; i < NUM_SAMPLES; ++i) {
    const int v = block_noise[i];
    int j = i - 1;
    while (j >= 0 && block_noise[j] > v) {
      block_noise[j + 1] = block_noise[j];
      --j;
    }
    block_noise[j + 1] = v;
  }
  const int lap_med = (block_noise[NUM_SAMPLES / 2 - 1] +
                       block_noise[NUM_SAMPLES / 2]) / 2;
  int64_t noise_err = (int64_t)lap_med * lap_med * 34;
  if (noise_err > NOISE_MOTION_ERROR_CAP) noise_err = NOISE_MOTION_ERROR_CAP;
  return LOW_MOTION_ERROR_THRESH + (int)noise_err;
}

#define SHARED_GROUP_FLAT_THRESH 5
static AVM_INLINE int firstpass_block_is_flat(const uint16_t *buf, int stride,
                                              int shift) {
  int sum = 0;
  for (int y = 0; y < 16; ++y) {
    const uint16_t *row = buf + y * stride;
    for (int x = 0; x < 15; ++x) {
      sum += abs((int)(row[x] >> shift) - (int)(row[x + 1] >> shift));
    }
  }
  for (int y = 0; y < 15; ++y) {
    const uint16_t *row = buf + y * stride;
    const uint16_t *next = row + stride;
    for (int x = 0; x < 16; ++x) {
      sum += abs((int)(row[x] >> shift) - (int)(next[x] >> shift));
    }
  }
  return sum <= SHARED_GROUP_FLAT_THRESH * (16 * 15 + 15 * 16);
}

static AVM_INLINE int firstpass_block_raw_error(const struct buf_2d *src,
                                                const struct buf_2d *raw_ref,
                                                int bitdepth) {
  return get_prediction_error_bitdepth(bitdepth, BLOCK_16X16, src, raw_ref);
}

static int firstpass_try_shared_32x32(AV2_COMP *cpi, MACROBLOCK *x,
                                      const MV *ref_mv, const int mb_row,
                                      const int mb_col, const int mb_rows,
                                      const int mb_cols, const int src_yoffset,
                                      FirstPassMotionSearchCache *cache) {
  if ((mb_row & 1) || (mb_col & 1) || mb_col + 1 >= mb_cols ||
      mb_row + 1 >= mb_rows) {
    return 0;
  }
  const YV12_BUFFER_CONFIG *const src_frame = cpi->source;
  const YV12_BUFFER_CONFIG *const last_src = cpi->unscaled_last_source;
  if (src_frame == NULL || last_src == NULL) return 0;
  if ((mb_col + 2) * 16 > src_frame->y_crop_width ||
      (mb_row + 2) * 16 > src_frame->y_crop_height) {
    return 0;
  }
  const MACROBLOCKD *const xd = &x->e_mbd;
  const int bitdepth = xd->bd;
  int shift = 0;
  if (bitdepth == AVM_BITS_10) shift = 2;
  else if (bitdepth == AVM_BITS_12) shift = 4;
  const int src_stride = x->plane[0].src.stride;
  const int raw_stride = last_src->y_stride;
  int raw_err[4];
  int min_raw = INT_MAX, max_raw = 0;
  for (int gy = 0; gy < 2; ++gy) {
    for (int gx = 0; gx < 2; ++gx) {
      const int off = gx * 16 + gy * 16 * src_stride;
      const int roff = gx * 16 + gy * 16 * raw_stride;
      uint16_t *b = x->plane[0].src.buf + off;
      if (!firstpass_block_is_flat(b, src_stride, shift)) return 0;
      struct buf_2d sb, rb;
      sb.buf = b;
      sb.stride = src_stride;
      rb.buf = last_src->y_buffer + src_yoffset + roff;
      rb.stride = raw_stride;
      const int e = firstpass_block_raw_error(&sb, &rb, bitdepth);
      if (e <= LOW_MOTION_ERROR_THRESH) return 0;
      raw_err[gy * 2 + gx] = e;
      if (e < min_raw) min_raw = e;
      if (e > max_raw) max_raw = e;
    }
  }
  if (max_raw * 2 > min_raw * 3) return 0;
  const BLOCK_SIZE saved_bsize = xd->mi[0]->sb_type[xd->tree_type == CHROMA_PART];
  xd->mi[0]->sb_type[xd->tree_type == CHROMA_PART] = BLOCK_32X32;
  FULLPEL_MV group_mv = kZeroFullMv;
  int group_err = INT_MAX;
  first_pass_motion_search(cpi, x, ref_mv, &group_mv, &group_err, cache);
  xd->mi[0]->sb_type[xd->tree_type == CHROMA_PART] = saved_bsize;
  if (group_err >= INT_MAX) return 0;
  const int mb_idx = mb_row * mb_cols + mb_col;
  for (int gy = 0; gy < 2; ++gy) {
    for (int gx = 0; gx < 2; ++gx) {
      const int idx = mb_idx + gy * mb_cols + gx;
      cpi->firstpass_data.shared_mv_row[idx] = group_mv.row;
      cpi->firstpass_data.shared_mv_col[idx] = group_mv.col;
      cpi->firstpass_data.shared_mv_valid[idx] = 1;
    }
  }
  return 1;
}

// Computes the individual prediction error at a shared displacement.
static AVM_INLINE int firstpass_error_at_mv(AV2_COMP *cpi, MACROBLOCK *x,
                                            const MV *ref_mv,
                                            const FULLPEL_MV cand_mv,
                                            FirstPassMotionSearchCache *cache) {
  FULLPEL_MOTION_SEARCH_PARAMS *ms_params =
      firstpass_get_ms_params(cpi, x, ref_mv, cache);
  const MSBuffers *ms_buffers = &ms_params->ms_buffers;
  return av2_get_mvpred_sse(&ms_params->mv_cost_params, cand_mv,
                            ms_params->vfp, ms_buffers->src,
                            ms_buffers->ref) +
         NEW_MV_MODE_PENALTY;
}

#define PYRAMID_LARGE_OFFSET_THRESH 32

static void firstpass_downsample_half(const YV12_BUFFER_CONFIG *src,
                                      uint16_t *dst, int dst_stride,
                                      int hw, int hh) {
  const int w = src->y_crop_width;
  const int h = src->y_crop_height;
  const int stride = src->y_stride;
  for (int y = 0; y < hh; ++y) {
    const int sy = 2 * y;
    const int sy1 = AVMMIN(sy + 1, h - 1);
    const uint16_t *r0 = src->y_buffer + sy * stride;
    const uint16_t *r1 = src->y_buffer + sy1 * stride;
    uint16_t *out = dst + y * dst_stride;
    for (int x = 0; x < hw; ++x) {
      const int sx = 2 * x;
      const int sx1 = AVMMIN(sx + 1, w - 1);
      out[x] = (uint16_t)((r0[sx] + r0[sx1] + r1[sx] + r1[sx1] + 2) >> 2);
    }
  }
}

static int build_firstpass_pyramid(AV2_COMP *cpi,
                                   const YV12_BUFFER_CONFIG *last_frame) {
  AV2_COMMON *const cm = &cpi->common;
  FirstPassData *const fpd = &cpi->firstpass_data;
  const YV12_BUFFER_CONFIG *const src = cpi->source;
  if (src == NULL || last_frame == NULL) return 0;
  const int w = src->y_crop_width;
  const int h = src->y_crop_height;
  if (w < 32 || h < 32 || last_frame->y_crop_width != w ||
      last_frame->y_crop_height != h) {
    return 0;
  }
  const int hw = (w + 1) >> 1;
  const int hh = (h + 1) >> 1;
  const int frame_number = (int)cm->current_frame.frame_number;
  if (fpd->pyramid_frame == frame_number && fpd->pyramid_src != NULL &&
      fpd->pyramid_ref != NULL && fpd->pyramid_w == hw &&
      fpd->pyramid_h == hh) {
    return 1;
  }
  const int stride = (hw + 15) & ~15;
  const int need = hh * stride;
  if (fpd->pyramid_cap < need) {
    avm_free(fpd->pyramid_src);
    fpd->pyramid_src = NULL;
    avm_free(fpd->pyramid_ref);
    fpd->pyramid_ref = NULL;
    fpd->pyramid_cap = 0;
    CHECK_MEM_ERROR(cm, fpd->pyramid_src,
                    (uint16_t *)avm_malloc(need * sizeof(uint16_t)));
    CHECK_MEM_ERROR(cm, fpd->pyramid_ref,
                    (uint16_t *)avm_malloc(need * sizeof(uint16_t)));
    fpd->pyramid_cap = need;
  }
  firstpass_downsample_half(src, fpd->pyramid_src, stride, hw, hh);
  firstpass_downsample_half(last_frame, fpd->pyramid_ref, stride, hw, hh);
  fpd->pyramid_stride = stride;
  fpd->pyramid_w = hw;
  fpd->pyramid_h = hh;
  fpd->pyramid_frame = frame_number;
  return 1;
}

static AVM_INLINE int pyramid_sad8(const uint16_t *a, int a_stride,
                                   const uint16_t *b, int b_stride) {
  int sum = 0;
  for (int y = 0; y < 8; ++y) {
    const uint16_t *ar = a + y * a_stride;
    const uint16_t *br = b + y * b_stride;
    for (int x = 0; x < 8; ++x) sum += abs((int)ar[x] - (int)br[x]);
  }
  return sum;
}

static int firstpass_pyramid_coarse(const AV2_COMP *cpi, int x_px,
                                    int y_px) {
  const FirstPassData *const fpd = &cpi->firstpass_data;
  const int stride = fpd->pyramid_stride;
  const int hw = fpd->pyramid_w;
  const int hh = fpd->pyramid_h;
  const int xh = x_px >> 1;
  const int yh = y_px >> 1;
  if (xh + 8 > hw || yh + 8 > hh) return 0;
  int dx = 0, dy = 0;
  int best = pyramid_sad8(fpd->pyramid_src + yh * stride + xh, stride,
                          fpd->pyramid_ref + yh * stride + xh, stride);
  const int zero_sad = best;
  static const int dirs[8][2] = {
    { -1, -1 }, { 0, -1 }, { 1, -1 }, { 1, 0 },
    { 1, 1 },   { 0, 1 },  { -1, 1 }, { -1, 0 }
  };
  for (int step = 16; step >= 1; step >>= 1) {
    for (int iter = 0; iter < 8; ++iter) {
      int improved = 0;
      for (int d = 0; d < 8; ++d) {
        const int ndx = dx + dirs[d][0] * step;
        const int ndy = dy + dirs[d][1] * step;
        const int rx = xh + ndx;
        const int ry = yh + ndy;
        if (rx < 0 || ry < 0 || rx + 8 > hw || ry + 8 > hh) continue;
        const int sad = pyramid_sad8(fpd->pyramid_src + yh * stride + xh,
                                     stride, fpd->pyramid_ref + ry * stride + rx,
                                     stride);
        if (sad < best) {
          best = sad;
          dx = ndx;
          dy = ndy;
          improved = 1;
        }
      }
      if (!improved) break;
    }
  }
  if (dx == 0 && dy == 0) return 0;
  if (best * 4 >= zero_sad * 3) return 0;
  if (dy * 2 < -2048 || dy * 2 > 2047 || dx * 2 < -2048 || dx * 2 > 2047)
    return 0;
  return (dx << 16) | (dy & 0xffff);
}

// Computes and returns the inter prediction error from the last frame.
// Computes inter prediction errors from the golden and alt ref frams and
// Updates stats accordingly.
// Inputs:
//   cpi: the encoder setting. Only a few params in it will be used.
//   last_frame: the frame buffer of the last frame.
//   golden_frame: the frame buffer of the golden frame.
//   alt_ref_frame: the frame buffer of the alt ref frame.
//   mb_row: row index in the unit of first pass block size.
//   mb_col: column index in the unit of first pass block size.
//   recon_yoffset: the y offset of the reconstructed  frame buffer,
//                  indicating the starting point of the current block.
//   recont_uvoffset: the u/v offset of the reconstructed frame buffer,
//                    indicating the starting point of the current block.
//   src_yoffset: the y offset of the source frame buffer.
//   alt_ref_frame_offset: the y offset of the alt ref frame buffer.
//   fp_block_size: first pass block size.
//   this_intra_error: the intra prediction error of this block.
//   raw_motion_err_counts: the count of raw motion vectors.
//   raw_motion_err_list: the array that records the raw motion error.
//   best_ref_mv: best reference mv found so far.
//   last_mv: last mv.
//   stats: frame encoding stats.
//  Modifies:
//    raw_motion_err_list
//    best_ref_mv
//    last_mv
//    stats: many member params in it.
//  Returns:
//    this_inter_error
static int firstpass_inter_prediction(
    AV2_COMP *cpi, ThreadData *td, const YV12_BUFFER_CONFIG *const last_frame,
    const YV12_BUFFER_CONFIG *const golden_frame,
    const YV12_BUFFER_CONFIG *const alt_ref_frame, const int mb_row,
    const int mb_col, const int recon_yoffset, const int recon_uvoffset,
    const int src_yoffset, const int alt_ref_frame_yoffset,
    const BLOCK_SIZE fp_block_size, const int this_intra_error,
    const int raw_motion_err_counts, int *raw_motion_err_list, MV *best_ref_mv,
    MV *last_mv, FRAME_STATS *stats,
    FirstPassMotionSearchCache *search_cache) {
  int this_inter_error = this_intra_error;
  AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  CurrentFrame *const current_frame = &cm->current_frame;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  const int bitdepth = xd->bd;
  const int mb_scale = mi_size_wide[fp_block_size];
  const BLOCK_SIZE bsize = get_bsize(mi_params, mb_row, mb_col);
  const int fp_block_size_height = block_size_wide[fp_block_size];
  // Assume 0,0 motion with no mv overhead.
  FULLPEL_MV mv = kZeroFullMv;
  FULLPEL_MV tmp_mv = kZeroFullMv;
  xd->plane[0].pre[0].buf = last_frame->y_buffer + recon_yoffset;
  // Set up limit values for motion vectors to prevent them extending
  // outside the UMV borders.
  av2_set_mv_col_limits(mi_params, &x->mv_limits, (mb_col << FP_MIB_SIZE_LOG2),
                        (fp_block_size_height >> MI_SIZE_LOG2),
                        cpi->oxcf.border_in_pixels);

  // Compute the motion error of the 0,0 motion using the last source
  // frame as the reference. Skip the further motion search on
  // reconstructed frame if this error is small.
  struct buf_2d unscaled_last_source_buf_2d;
  unscaled_last_source_buf_2d.buf =
      cpi->unscaled_last_source->y_buffer + src_yoffset;
  unscaled_last_source_buf_2d.stride = cpi->unscaled_last_source->y_stride;
  int motion_error;
  int raw_motion_error;
  fused_prediction_errors(bitdepth, bsize, &x->plane[0].src,
                          &xd->plane[0].pre[0], &unscaled_last_source_buf_2d,
                          &motion_error, &raw_motion_error);
  raw_motion_err_list[raw_motion_err_counts] = raw_motion_error;

  // TODO(pengchong): Replace the hard-coded threshold
  if (raw_motion_error > cpi->firstpass_data.low_motion_error_thresh) {
    int used_shared = 0;
    if ((mb_row & 1) == 0 && (mb_col & 1) == 0) {
      firstpass_try_shared_32x32(cpi, x, best_ref_mv, mb_row, mb_col,
                                 mi_params->mb_rows, mi_params->mb_cols,
                                 src_yoffset, search_cache);
    }
    const int mb_idx = mb_row * mi_params->mb_cols + mb_col;
    if (cpi->firstpass_data.shared_mv_valid[mb_idx]) {
      FULLPEL_MV shared_mv;
      shared_mv.row = cpi->firstpass_data.shared_mv_row[mb_idx];
      shared_mv.col = cpi->firstpass_data.shared_mv_col[mb_idx];
      const int shared_err =
          firstpass_error_at_mv(cpi, x, best_ref_mv, shared_mv, search_cache);
      if (shared_err < motion_error) {
        motion_error = shared_err;
        mv = shared_mv;
        used_shared = 1;
      }
    }
    int used_pyramid = 0;
    const FULLPEL_MV ref_full_mv = get_fullmv_from_mv(best_ref_mv);
    if (!used_shared && bsize == BLOCK_16X16 &&
        (abs(ref_full_mv.row) >= PYRAMID_LARGE_OFFSET_THRESH ||
         abs(ref_full_mv.col) >= PYRAMID_LARGE_OFFSET_THRESH) &&
        build_firstpass_pyramid(cpi, last_frame)) {
      const int packed =
          firstpass_pyramid_coarse(cpi, mb_col * 16, mb_row * 16);
      if (packed != 0) {
        int py_col = (int16_t)(packed & 0xffff);
        int py_row = (int16_t)(packed >> 16);
        FULLPEL_MV start_mv;
        start_mv.row = (int16_t)(py_row * 2);
        start_mv.col = (int16_t)(py_col * 2);
        full_pel_lower_mv_precision(&start_mv, search_cache->pb_mv_precision);
        FULLPEL_MOTION_SEARCH_PARAMS *ms_params =
            firstpass_get_ms_params(cpi, x, best_ref_mv, search_cache);
        if (start_mv.col < ms_params->mv_limits.col_min)
          start_mv.col = ms_params->mv_limits.col_min;
        if (start_mv.col > ms_params->mv_limits.col_max)
          start_mv.col = ms_params->mv_limits.col_max;
        if (start_mv.row < ms_params->mv_limits.row_min)
          start_mv.row = ms_params->mv_limits.row_min;
        if (start_mv.row > ms_params->mv_limits.row_max)
          start_mv.row = ms_params->mv_limits.row_max;
        const int small_step = AVMMAX(0, search_cache->step_param - 2);
        FULLPEL_MV local_mv;
        int local_err = av2_full_pixel_search(start_mv, ms_params, small_step,
                                              NULL, &local_mv, NULL);
        if (local_err < INT_MAX) {
          local_err = firstpass_error_at_mv(cpi, x, best_ref_mv, local_mv,
                                            search_cache);
          if (local_err < motion_error) {
            motion_error = local_err;
            mv = local_mv;
            used_pyramid = 1;
          }
        }
      }
    }
    // Test last reference frame using the previous best mv as the
    // starting point (best reference) for the search.
    if (!used_shared && !used_pyramid) {
      first_pass_motion_search(cpi, x, best_ref_mv, &mv, &motion_error,
                               search_cache);
    }

    // If the current best reference mv is not centered on 0,0 then do a
    // 0,0 based search as well.
    if (!is_zero_mv(best_ref_mv)) {
      int tmp_err = INT_MAX;
      first_pass_motion_search(cpi, x, &kZeroMv, &tmp_mv, &tmp_err,
                               search_cache);

      if (tmp_err < motion_error) {
        motion_error = tmp_err;
        mv = tmp_mv;
      }
    }

    // Motion search in 2nd reference frame.
    int gf_motion_error = motion_error;
    if ((current_frame->frame_number > 1) && golden_frame != NULL) {
      // Assume 0,0 motion with no mv overhead.
      xd->plane[0].pre[0].buf = golden_frame->y_buffer + recon_yoffset;
      xd->plane[0].pre[0].stride = golden_frame->y_stride;
      gf_motion_error = get_prediction_error_bitdepth(
          bitdepth, bsize, &x->plane[0].src, &xd->plane[0].pre[0]);
      first_pass_motion_search(cpi, x, &kZeroMv, &tmp_mv, &gf_motion_error,
                               search_cache);
    }
    if (gf_motion_error < motion_error && gf_motion_error < this_intra_error) {
      ++stats->second_ref_count;
    }
    // In accumulating a score for the 2nd reference frame take the
    // best of the motion predicted score and the intra coded error
    // (just as will be done for) accumulation of "coded_error" for
    // the last frame.
    if ((current_frame->frame_number > 1) && golden_frame != NULL) {
      stats->sr_coded_error += AVMMIN(gf_motion_error, this_intra_error);
    } else {
      // TODO(chengchen): I believe logically this should also be changed to
      // stats->sr_coded_error += AVMMIN(gf_motion_error, this_intra_error).
      stats->sr_coded_error += motion_error;
    }

    // Motion search in 3rd reference frame.
    int alt_motion_error = motion_error;
    if (alt_ref_frame != NULL) {
      xd->plane[0].pre[0].buf = alt_ref_frame->y_buffer + alt_ref_frame_yoffset;
      xd->plane[0].pre[0].stride = alt_ref_frame->y_stride;
      alt_motion_error = get_prediction_error_bitdepth(
          bitdepth, bsize, &x->plane[0].src, &xd->plane[0].pre[0]);
      first_pass_motion_search(cpi, x, &kZeroMv, &tmp_mv, &alt_motion_error,
                               search_cache);
    }
    if (alt_motion_error < motion_error && alt_motion_error < gf_motion_error &&
        alt_motion_error < this_intra_error) {
      ++stats->third_ref_count;
    }
    // In accumulating a score for the 3rd reference frame take the
    // best of the motion predicted score and the intra coded error
    // (just as will be done for) accumulation of "coded_error" for
    // the last frame.
    if (alt_ref_frame != NULL) {
      stats->tr_coded_error += AVMMIN(alt_motion_error, this_intra_error);
    } else {
      // TODO(chengchen): I believe logically this should also be changed to
      // stats->tr_coded_error += AVMMIN(alt_motion_error, this_intra_error).
      stats->tr_coded_error += motion_error;
    }

    // Reset to last frame as reference buffer.
    xd->plane[0].pre[0].buf = last_frame->y_buffer + recon_yoffset;
    xd->plane[1].pre[0].buf = last_frame->u_buffer + recon_uvoffset;
    xd->plane[2].pre[0].buf = last_frame->v_buffer + recon_uvoffset;
  } else {
    stats->sr_coded_error += motion_error;
    stats->tr_coded_error += motion_error;
  }

  // Start by assuming that intra mode is best.
  best_ref_mv->row = 0;
  best_ref_mv->col = 0;

  if (motion_error <= this_intra_error) {
    avm_clear_system_state();

    // Keep a count of cases where the inter and intra were very close
    // and very low. This helps with scene cut detection for example in
    // cropped clips with black bars at the sides or top and bottom.
    if (((this_intra_error - INTRA_MODE_PENALTY) * 9 <= motion_error * 10) &&
        (this_intra_error < (2 * INTRA_MODE_PENALTY))) {
      stats->neutral_count += 1.0;
      // Also track cases where the intra is not much worse than the inter
      // and use this in limiting the GF/arf group length.
    } else if ((this_intra_error > NCOUNT_INTRA_THRESH) &&
               (this_intra_error < (NCOUNT_INTRA_FACTOR * motion_error))) {
      stats->neutral_count +=
          (double)motion_error / DOUBLE_DIVIDE_CHECK((double)this_intra_error);
    }

    const MV best_mv = get_mv_from_fullmv(&mv);
    this_inter_error = motion_error;
    xd->mi[0]->mode = NEWMV;
    xd->mi[0]->mv[0].as_mv = best_mv;
    xd->mi[0]->tx_size = TX_4X4;
    xd->mi[0]->ref_frame[0] = get_closest_pastcur_ref_or_ref0(cm);
    xd->mi[0]->ref_frame[1] = NONE_FRAME;
    xd->mi[0]->cwp_idx = CWP_EQUAL;
    av2_enc_build_inter_predictor(cm, xd, mb_row * mb_scale, mb_col * mb_scale,
                                  NULL, bsize, AVM_PLANE_Y, AVM_PLANE_Y);
    av2_encode_sby_pass1(cpi, x, bsize);
    stats->sum_mvr += best_mv.row;
    stats->sum_mvr_abs += abs(best_mv.row);
    stats->sum_mvc += best_mv.col;
    stats->sum_mvc_abs += abs(best_mv.col);
    stats->sum_mvrs += best_mv.row * best_mv.row;
    stats->sum_mvcs += best_mv.col * best_mv.col;
    ++stats->inter_count;

    *best_ref_mv = best_mv;
    accumulate_mv_stats(best_mv, mv, mb_row, mb_col, mi_params->mb_rows,
                        mi_params->mb_cols, last_mv, stats);
  }

  return this_inter_error;
}

// Updates the first pass stats of this frame.
// Input:
//   cpi: the encoder setting. Only a few params in it will be used.
//   stats: stats accumulated for this frame.
//   raw_err_stdev: the statndard deviation for the motion error of all the
//                  inter blocks of the (0,0) motion using the last source
//                  frame as the reference.
//   frame_number: current frame number.
//   ts_duration: Duration of the frame / collection of frames.
// Updates:
//   twopass->total_stats: the accumulated stats.
//   twopass->stats_buf_ctx->stats_in_end: the pointer to the current stats,
//                                         update its value and its position
//                                         in the buffer.
static void update_firstpass_stats(AV2_COMP *cpi,
                                   const FRAME_STATS *const stats,
                                   const double raw_err_stdev,
                                   const int frame_number,
                                   const int64_t ts_duration) {
  TWO_PASS *twopass = &cpi->twopass;
  AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  FIRSTPASS_STATS *this_frame_stats = twopass->stats_buf_ctx->stats_in_end;
  FIRSTPASS_STATS fps;
  // The minimum error here insures some bit allocation to frames even
  // in static regions. The allocation per MB declines for larger formats
  // where the typical "real" energy per MB also falls.
  // Initial estimate here uses sqrt(mbs) to define the min_err, where the
  // number of mbs is proportional to the image area.
  const int num_mbs = (cpi->oxcf.resize_cfg.resize_mode != RESIZE_NONE)
                          ? cpi->initial_mbs
                          : mi_params->MBs;
  const double min_err = 200 * sqrt(num_mbs);

  fps.weight = stats->intra_factor * stats->brightness_factor;
  fps.frame = frame_number;
  fps.coded_error = (double)(stats->coded_error >> 8) + min_err;
  fps.sr_coded_error = (double)(stats->sr_coded_error >> 8) + min_err;
  fps.tr_coded_error = (double)(stats->tr_coded_error >> 8) + min_err;
  fps.intra_error = (double)(stats->intra_error >> 8) + min_err;
  fps.frame_avg_wavelet_energy = (double)stats->frame_avg_wavelet_energy;
  fps.count = 1.0;
  fps.pcnt_inter = (double)stats->inter_count / num_mbs;
  fps.pcnt_second_ref = (double)stats->second_ref_count / num_mbs;
  fps.pcnt_third_ref = (double)stats->third_ref_count / num_mbs;
  fps.pcnt_neutral = (double)stats->neutral_count / num_mbs;
  fps.intra_skip_pct = (double)stats->intra_skip_count / num_mbs;
  fps.inactive_zone_rows = (double)stats->image_data_start_row;
  fps.inactive_zone_cols = (double)0;  // TODO(paulwilkins): fix
  fps.raw_error_stdev = raw_err_stdev;

  if (stats->mv_count > 0) {
    fps.MVr = (double)stats->sum_mvr / stats->mv_count;
    fps.mvr_abs = (double)stats->sum_mvr_abs / stats->mv_count;
    fps.MVc = (double)stats->sum_mvc / stats->mv_count;
    fps.mvc_abs = (double)stats->sum_mvc_abs / stats->mv_count;
    fps.MVrv = ((double)stats->sum_mvrs -
                ((double)stats->sum_mvr * stats->sum_mvr / stats->mv_count)) /
               stats->mv_count;
    fps.MVcv = ((double)stats->sum_mvcs -
                ((double)stats->sum_mvc * stats->sum_mvc / stats->mv_count)) /
               stats->mv_count;
    fps.mv_in_out_count = (double)stats->sum_in_vectors / (stats->mv_count * 2);
    fps.new_mv_count = stats->new_mv_count;
    fps.pcnt_motion = (double)stats->mv_count / num_mbs;
  } else {
    fps.MVr = 0.0;
    fps.mvr_abs = 0.0;
    fps.MVc = 0.0;
    fps.mvc_abs = 0.0;
    fps.MVrv = 0.0;
    fps.MVcv = 0.0;
    fps.mv_in_out_count = 0.0;
    fps.new_mv_count = 0.0;
    fps.pcnt_motion = 0.0;
  }

  // TODO(paulwilkins):  Handle the case when duration is set to 0, or
  // something less than the full time between subsequent values of
  // cpi->source_time_stamp.
  fps.duration = (double)ts_duration;

  // We will store the stats inside the persistent twopass struct (and NOT the
  // local variable 'fps'), and then cpi->output_pkt_list will point to it.
  *this_frame_stats = fps;
  output_stats(this_frame_stats, cpi->output_pkt_list);
  if (cpi->twopass.stats_buf_ctx->total_stats != NULL) {
    av2_accumulate_stats(cpi->twopass.stats_buf_ctx->total_stats, &fps);
  }
  /*In the case of two pass, first pass uses it as a circular buffer,
   * when LAP is enabled it is used as a linear buffer*/
  twopass->stats_buf_ctx->stats_in_end++;
  if ((cpi->oxcf.pass == 1) && (twopass->stats_buf_ctx->stats_in_end >=
                                twopass->stats_buf_ctx->stats_in_buf_end)) {
    twopass->stats_buf_ctx->stats_in_end =
        twopass->stats_buf_ctx->stats_in_start;
  }
}

static void print_reconstruction_frame(
    const YV12_BUFFER_CONFIG *const last_frame, int frame_number,
    int do_print) {
  if (!do_print) return;

  char filename[512];
  FILE *recon_file;
  snprintf(filename, sizeof(filename), "enc%04d.yuv", frame_number);

  if (frame_number == 0) {
    recon_file = fopen(filename, "wb");
  } else {
    recon_file = fopen(filename, "ab");
  }

  fwrite(last_frame->buffer_alloc, last_frame->frame_size, 1, recon_file);
  fclose(recon_file);
}

static FRAME_STATS accumulate_frame_stats(FRAME_STATS *mb_stats, int mb_rows,
                                          int mb_cols) {
  FRAME_STATS stats = { 0 };
  int i, j;

  stats.image_data_start_row = INVALID_ROW;
  for (j = 0; j < mb_rows; j++) {
    for (i = 0; i < mb_cols; i++) {
      FRAME_STATS mb_stat = mb_stats[j * mb_cols + i];
      stats.brightness_factor += mb_stat.brightness_factor;
      stats.coded_error += mb_stat.coded_error;
      stats.frame_avg_wavelet_energy += mb_stat.frame_avg_wavelet_energy;
      if (stats.image_data_start_row == INVALID_ROW &&
          mb_stat.image_data_start_row != INVALID_ROW) {
        stats.image_data_start_row = mb_stat.image_data_start_row;
      }
      stats.inter_count += mb_stat.inter_count;
      stats.intra_error += mb_stat.intra_error;
      stats.intra_factor += mb_stat.intra_factor;
      stats.intra_skip_count += mb_stat.intra_skip_count;
      stats.mv_count += mb_stat.mv_count;
      stats.neutral_count += mb_stat.neutral_count;
      stats.new_mv_count += mb_stat.new_mv_count;
      stats.second_ref_count += mb_stat.second_ref_count;
      stats.sr_coded_error += mb_stat.sr_coded_error;
      stats.sum_in_vectors += mb_stat.sum_in_vectors;
      stats.sum_mvc += mb_stat.sum_mvc;
      stats.sum_mvc_abs += mb_stat.sum_mvc_abs;
      stats.sum_mvcs += mb_stat.sum_mvcs;
      stats.sum_mvr += mb_stat.sum_mvr;
      stats.sum_mvr_abs += mb_stat.sum_mvr_abs;
      stats.sum_mvrs += mb_stat.sum_mvrs;
      stats.third_ref_count += mb_stat.third_ref_count;
      stats.tr_coded_error += mb_stat.tr_coded_error;
    }
  }
  return stats;
}

static void setup_firstpass_data(AV2_COMMON *const cm,
                                 FirstPassData *firstpass_data) {
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int mb_count = mi_params->mb_rows * mi_params->mb_cols;
  if (firstpass_data->mb_count_capacity < mb_count) {
    avm_free(firstpass_data->raw_motion_err_list);
    firstpass_data->raw_motion_err_list = NULL;
    avm_free(firstpass_data->mb_stats);
    firstpass_data->mb_stats = NULL;
    avm_free(firstpass_data->shared_mv_row);
    firstpass_data->shared_mv_row = NULL;
    avm_free(firstpass_data->shared_mv_col);
    firstpass_data->shared_mv_col = NULL;
    avm_free(firstpass_data->shared_mv_valid);
    firstpass_data->shared_mv_valid = NULL;
    firstpass_data->mb_count_capacity = 0;
    CHECK_MEM_ERROR(cm, firstpass_data->raw_motion_err_list,
                    avm_calloc(mb_count,
                               sizeof(*firstpass_data->raw_motion_err_list)));
    CHECK_MEM_ERROR(cm, firstpass_data->mb_stats,
                    avm_calloc(mb_count, sizeof(*firstpass_data->mb_stats)));
    CHECK_MEM_ERROR(cm, firstpass_data->shared_mv_row,
                    avm_malloc(mb_count * sizeof(*firstpass_data->shared_mv_row)));
    CHECK_MEM_ERROR(cm, firstpass_data->shared_mv_col,
                    avm_malloc(mb_count * sizeof(*firstpass_data->shared_mv_col)));
    CHECK_MEM_ERROR(cm, firstpass_data->shared_mv_valid,
                    avm_malloc(mb_count * sizeof(*firstpass_data->shared_mv_valid)));
    firstpass_data->mb_count_capacity = mb_count;
  } else {
    memset(firstpass_data->raw_motion_err_list, 0,
           mb_count * sizeof(*firstpass_data->raw_motion_err_list));
    memset(firstpass_data->mb_stats, 0,
           mb_count * sizeof(*firstpass_data->mb_stats));
  }
  memset(firstpass_data->shared_mv_valid, 0,
         mb_count * sizeof(*firstpass_data->shared_mv_valid));
}

void av2_free_firstpass_data(FirstPassData *firstpass_data) {
  avm_free(firstpass_data->raw_motion_err_list);
  firstpass_data->raw_motion_err_list = NULL;
  avm_free(firstpass_data->mb_stats);
  firstpass_data->mb_stats = NULL;
  avm_free(firstpass_data->shared_mv_row);
  firstpass_data->shared_mv_row = NULL;
  avm_free(firstpass_data->shared_mv_col);
  firstpass_data->shared_mv_col = NULL;
  avm_free(firstpass_data->shared_mv_valid);
  firstpass_data->shared_mv_valid = NULL;
  avm_free(firstpass_data->pyramid_src);
  firstpass_data->pyramid_src = NULL;
  avm_free(firstpass_data->pyramid_ref);
  firstpass_data->pyramid_ref = NULL;
  firstpass_data->pyramid_cap = 0;
  firstpass_data->pyramid_w = 0;
  firstpass_data->pyramid_h = 0;
  firstpass_data->pyramid_frame = -1;
  firstpass_data->mb_count_capacity = 0;
}

int av2_get_mb_rows_in_tile(TileInfo tile) {
  int mi_rows_aligned_to_mb =
      ALIGN_POWER_OF_TWO(tile.mi_row_end - tile.mi_row_start, FP_MIB_SIZE_LOG2);
  int mb_rows = mi_rows_aligned_to_mb >> FP_MIB_SIZE_LOG2;

  return mb_rows;
}

int av2_get_mb_cols_in_tile(TileInfo tile) {
  int mi_cols_aligned_to_mb =
      ALIGN_POWER_OF_TWO(tile.mi_col_end - tile.mi_col_start, FP_MIB_SIZE_LOG2);
  int mb_cols = mi_cols_aligned_to_mb >> FP_MIB_SIZE_LOG2;

  return mb_cols;
}

#define FIRST_PASS_ALT_REF_DISTANCE 16
static void first_pass_tile(AV2_COMP *cpi, ThreadData *td,
                            TileDataEnc *tile_data) {
  TileInfo *tile = &tile_data->tile_info;
  for (int mi_row = tile->mi_row_start; mi_row < tile->mi_row_end;
       mi_row += FP_MIB_SIZE) {
    av2_first_pass_row(cpi, td, tile_data, mi_row >> FP_MIB_SIZE_LOG2);
  }
}

static void first_pass_tiles(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  for (int tile_row = 0; tile_row < tile_rows; ++tile_row) {
    for (int tile_col = 0; tile_col < tile_cols; ++tile_col) {
      TileDataEnc *const tile_data =
          &cpi->tile_data[tile_row * tile_cols + tile_col];
      first_pass_tile(cpi, &cpi->td, tile_data);
    }
  }
}

// First pass inter prediction relies on last and golden frames as reference
// frames. In new reference framework, references with rank 0 and 2 are used
// as their proxies.
#define LAST_FRAME_PROXY 0
#define GOLDEN_FRAME_PROXY 2  // Any proxy index will do

void av2_first_pass_row(AV2_COMP *cpi, ThreadData *td, TileDataEnc *tile_data,
                        int mb_row) {
  MACROBLOCK *const x = &td->mb;
  AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  CurrentFrame *const current_frame = &cm->current_frame;
  const int num_planes = av2_num_planes(cm);
  MACROBLOCKD *const xd = &x->e_mbd;
  TileInfo *tile = &tile_data->tile_info;
  const int qindex = cm->quant_params.base_qindex;
  // First pass coding proceeds in raster scan order with unit size of 16x16.
  const BLOCK_SIZE fp_block_size = BLOCK_16X16;
  const int fp_block_size_width = block_size_high[fp_block_size];
  const int fp_block_size_height = block_size_wide[fp_block_size];
  int raw_motion_err_counts = 0;
  int mb_row_in_tile = mb_row - (tile->mi_row_start >> FP_MIB_SIZE_LOG2);
  int mb_col_start = tile->mi_col_start >> FP_MIB_SIZE_LOG2;
  int mb_cols_in_tile = av2_get_mb_cols_in_tile(*tile);
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &mt_info->enc_row_mt;
  AV2EncRowMultiThreadSync *const row_mt_sync = &tile_data->row_mt_sync;

  xd->tile = *tile;
  const YV12_BUFFER_CONFIG *const last_frame =
      get_ref_frame_yv12_buf(cm, LAST_FRAME_PROXY);
  const YV12_BUFFER_CONFIG *golden_frame =
      get_ref_frame_yv12_buf(cm, GOLDEN_FRAME_PROXY);
  const YV12_BUFFER_CONFIG *alt_ref_frame = NULL;
  const int alt_ref_offset =
      FIRST_PASS_ALT_REF_DISTANCE -
      (current_frame->frame_number % FIRST_PASS_ALT_REF_DISTANCE);
  if (alt_ref_offset < FIRST_PASS_ALT_REF_DISTANCE) {
    const struct lookahead_entry *const alt_ref_frame_buffer =
        av2_lookahead_peek(cpi->lookahead, alt_ref_offset,
                           cpi->compressor_stage);
    if (alt_ref_frame_buffer != NULL) {
      alt_ref_frame = &alt_ref_frame_buffer->img;
    }
  }
  YV12_BUFFER_CONFIG *const this_frame = &cm->cur_frame->buf;

  PICK_MODE_CONTEXT *ctx = td->firstpass_ctx;
  FRAME_STATS *mb_stats =
      cpi->firstpass_data.mb_stats + mb_row * mi_params->mb_cols + mb_col_start;
  int *raw_motion_err_list = cpi->firstpass_data.raw_motion_err_list +
                             mb_row * mi_params->mb_cols + mb_col_start;
  MV *first_top_mv = &tile_data->firstpass_top_mv;

  for (int i = 0; i < num_planes; ++i) {
    x->plane[i].coeff = ctx->coeff[i];
    x->plane[i].qcoeff = ctx->qcoeff[i];
    x->plane[i].eobs = ctx->eobs[i];
    x->plane[i].bobs = ctx->bobs[i];
    x->plane[i].txb_entropy_ctx = ctx->txb_entropy_ctx[i];
    x->plane[i].dqcoeff = ctx->dqcoeff[i];
  }

  const int src_y_stride = cpi->source->y_stride;
  const int recon_y_stride = this_frame->y_stride;
  const int recon_uv_stride = this_frame->uv_stride;
  const int uv_mb_height =
      fp_block_size_height >> (this_frame->y_height > this_frame->uv_height);

  MV best_ref_mv = kZeroMv;
  MV last_mv = { 0, 0 };
  FirstPassMotionSearchCache fp_search_cache;
  init_firstpass_motion_search_cache(cpi, &fp_search_cache);

  // Reset above block coeffs.
  xd->up_available = (mb_row_in_tile != 0);
  int recon_yoffset = (mb_row * recon_y_stride * fp_block_size_height) +
                      (mb_col_start * fp_block_size_width);
  int src_yoffset = (mb_row * src_y_stride * fp_block_size_height) +
                    (mb_col_start * fp_block_size_width);
  int recon_uvoffset =
      (mb_row * recon_uv_stride * uv_mb_height) + (mb_col_start * uv_mb_height);
  int alt_ref_frame_yoffset =
      (alt_ref_frame != NULL)
          ? (mb_row * alt_ref_frame->y_stride * fp_block_size_height) +
                (mb_col_start * fp_block_size_width)
          : -1;

  // Set up limit values for motion vectors to prevent them extending
  // outside the UMV borders.
  av2_set_mv_row_limits(mi_params, &x->mv_limits, (mb_row << FP_MIB_SIZE_LOG2),
                        (fp_block_size_height >> MI_SIZE_LOG2),
                        cpi->oxcf.border_in_pixels);

  av2_setup_src_planes(x, cpi->source, mb_row << FP_MIB_SIZE_LOG2,
                       tile->mi_col_start, num_planes, NULL);

  // Fix - zero the 16x16 block first. This ensures correct this_intra_error for
  // block sizes smaller than 16x16.
  av2_zero_array(x->plane[0].src_diff, 256);

  for (int mi_col = tile->mi_col_start; mi_col < tile->mi_col_end;
       mi_col += FP_MIB_SIZE) {
    int mb_col = mi_col >> FP_MIB_SIZE_LOG2;
    int mb_col_in_tile = mb_col - mb_col_start;

    (*(enc_row_mt->sync_read_ptr))(row_mt_sync, mb_row_in_tile, mb_col_in_tile);

    if (mb_col_in_tile == 0) {
      last_mv = *first_top_mv;
    }
    mb_stats->image_data_start_row = INVALID_ROW;
    int this_intra_error = firstpass_intra_prediction(
        cpi, td, this_frame, tile, mb_row, mb_col, recon_yoffset,
        recon_uvoffset, src_yoffset, fp_block_size, qindex, mb_stats);

    if (!frame_is_intra_only(cm)) {
      const int this_inter_error = firstpass_inter_prediction(
          cpi, td, last_frame, golden_frame, alt_ref_frame, mb_row, mb_col,
          recon_yoffset, recon_uvoffset, src_yoffset, alt_ref_frame_yoffset,
          fp_block_size, this_intra_error, raw_motion_err_counts,
          raw_motion_err_list, &best_ref_mv, &last_mv, mb_stats,
          &fp_search_cache);
      if (mb_col_in_tile == 0) {
        *first_top_mv = last_mv;
      }
      mb_stats->coded_error += this_inter_error;
      ++raw_motion_err_counts;
    } else {
      mb_stats->sr_coded_error += this_intra_error;
      mb_stats->tr_coded_error += this_intra_error;
      mb_stats->coded_error += this_intra_error;
    }

    // Adjust to the next column of MBs.
    x->plane[0].src.buf += fp_block_size_width;
    x->plane[1].src.buf += uv_mb_height;
    x->plane[2].src.buf += uv_mb_height;

    recon_yoffset += fp_block_size_width;
    src_yoffset += fp_block_size_width;
    recon_uvoffset += uv_mb_height;
    alt_ref_frame_yoffset += fp_block_size_width;
    mb_stats++;

    (*(enc_row_mt->sync_write_ptr))(row_mt_sync, mb_row_in_tile, mb_col_in_tile,
                                    mb_cols_in_tile);
  }
}

void av2_first_pass(AV2_COMP *cpi, const int64_t ts_duration) {
  MACROBLOCK *const x = &cpi->td.mb;
  AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  CurrentFrame *const current_frame = &cm->current_frame;
  const SequenceHeader *const seq_params = &cm->seq_params;
  const int num_planes = av2_num_planes(cm);
  MACROBLOCKD *const xd = &x->e_mbd;
  const int qindex = find_fp_qindex(seq_params->bit_depth);
  // Detect if the key frame is screen content type.
  if (frame_is_intra_only(cm)) {
    FeatureFlags *const features = &cm->features;
    av2_set_screen_content_options(cpi, features);
    cpi->is_screen_content_type = features->allow_screen_content_tools;
  }

  const bool compute_ds_filter =
      av2_is_shown_keyframe(cpi, cm->current_frame.frame_type);
  if (compute_ds_filter) {
    av2_set_downsample_filter_options(cpi);
  }

  // First pass coding proceeds in raster scan order with unit size of 16x16.
  const BLOCK_SIZE fp_block_size = BLOCK_16X16;

  setup_firstpass_data(cm, &cpi->firstpass_data);
  cpi->firstpass_data.low_motion_error_thresh =
      estimate_low_motion_error_thresh(cpi);
  int *raw_motion_err_list = cpi->firstpass_data.raw_motion_err_list;
  FRAME_STATS *mb_stats = cpi->firstpass_data.mb_stats;

  // multi threading info
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &mt_info->enc_row_mt;

  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  if (cpi->allocated_tiles < tile_cols * tile_rows) {
    av2_row_mt_mem_dealloc(cpi);
    av2_alloc_tile_data(cpi);
  }

  av2_init_tile_data(cpi);

  const YV12_BUFFER_CONFIG *const last_frame =
      get_ref_frame_yv12_buf(cm, LAST_FRAME_PROXY);
  const YV12_BUFFER_CONFIG *golden_frame =
      get_ref_frame_yv12_buf(cm, GOLDEN_FRAME_PROXY);
  YV12_BUFFER_CONFIG *const this_frame = &cm->cur_frame->buf;
  // First pass code requires valid last and new frame buffers.
  assert(this_frame != NULL);
  assert(frame_is_intra_only(cm) || (last_frame != NULL));

  av2_setup_frame_size(cpi);
  avm_clear_system_state();

  set_mi_offsets(mi_params, xd, 0, 0, 0, 0);
  xd->mi[0]->sb_type[PLANE_TYPE_Y] = fp_block_size;
  xd->mi[0]->sb_type[PLANE_TYPE_UV] = fp_block_size;

  // Do not use periodic key frames.
  cpi->rc.frames_to_key = INT_MAX;

  av2_set_quantizer(cpi, cpi->oxcf.q_cfg.qm_minlevel,
                    cpi->oxcf.q_cfg.qm_maxlevel, qindex,
                    cpi->oxcf.q_cfg.enable_chroma_deltaq);

  av2_setup_block_planes(xd, seq_params->subsampling_x,
                         seq_params->subsampling_y, num_planes);

  av2_setup_src_planes(x, cpi->source, 0, 0, num_planes, NULL);
  av2_setup_dst_planes(xd->plane, this_frame, 0, 0, 0, num_planes, NULL);

  if (!frame_is_intra_only(cm)) {
    av2_setup_pre_planes(xd, 0, last_frame, 0, 0, NULL, num_planes, NULL);
  }

  set_mi_offsets(mi_params, xd, 0, 0, 0, 0);

  // Don't store luma on the fist pass since chroma is not computed
  xd->cfl.store_y = 0;
  av2_frame_init_quantizer(cpi);

  av2_init_mv_probs(cm);
  av2_initialize_rd_consts(cpi);

  enc_row_mt->sync_read_ptr = av2_row_mt_sync_read_dummy;
  enc_row_mt->sync_write_ptr = av2_row_mt_sync_write_dummy;

  // The first-pass screen-content search mode resets the speed features.
  // Do it once per frame before any worker reads them.
  if (!frame_is_intra_only(cm) && cpi->is_screen_content_type &&
      cm->features.allow_intrabc) {
    av2_set_speed_features_framesize_independent(cpi, cpi->oxcf.speed);
  }

  if (mt_info->num_workers > 1) {
    enc_row_mt->sync_read_ptr = av2_row_mt_sync_read;
    enc_row_mt->sync_write_ptr = av2_row_mt_sync_write;
    av2_fp_encode_tiles_row_mt(cpi);
  } else {
    first_pass_tiles(cpi);
  }

  FRAME_STATS stats =
      accumulate_frame_stats(mb_stats, mi_params->mb_rows, mi_params->mb_cols);
  int total_raw_motion_err_count =
      frame_is_intra_only(cm) ? 0 : mi_params->mb_rows * mi_params->mb_cols;
  const double raw_err_stdev =
      raw_motion_error_stdev(raw_motion_err_list, total_raw_motion_err_count,
                             mi_params->mb_rows, mi_params->mb_cols);

  // Clamp the image start to rows/2. This number of rows is discarded top
  // and bottom as dead data so rows / 2 means the frame is blank.
  if ((stats.image_data_start_row > mi_params->mb_rows / 2) ||
      (stats.image_data_start_row == INVALID_ROW)) {
    stats.image_data_start_row = mi_params->mb_rows / 2;
  }
  // Exclude any image dead zone
  if (stats.image_data_start_row > 0) {
    stats.intra_skip_count =
        AVMMAX(0, stats.intra_skip_count -
                      (stats.image_data_start_row * mi_params->mb_cols * 2));
  }

  TWO_PASS *twopass = &cpi->twopass;
  const int num_mbs = (cpi->oxcf.resize_cfg.resize_mode != RESIZE_NONE)
                          ? cpi->initial_mbs
                          : mi_params->MBs;
  stats.intra_factor = stats.intra_factor / (double)num_mbs;
  stats.brightness_factor = stats.brightness_factor / (double)num_mbs;
  FIRSTPASS_STATS *this_frame_stats = twopass->stats_buf_ctx->stats_in_end;
  update_firstpass_stats(cpi, &stats, raw_err_stdev,
                         current_frame->frame_number, ts_duration);

  // Copy the previous Last Frame back into gf buffer if the prediction is good
  // enough... but also don't allow it to lag too far.
  if ((twopass->sr_update_lag > 3) ||
      ((current_frame->frame_number > 0) &&
       (this_frame_stats->pcnt_inter > 0.20) &&
       ((this_frame_stats->intra_error /
         DOUBLE_DIVIDE_CHECK(this_frame_stats->coded_error)) > 2.0))) {
    if (golden_frame != NULL) {
      int golden_frame_idx = get_ref_frame_map_idx(cm, GOLDEN_FRAME_PROXY);
      assign_frame_buffer_p(
          &cm->ref_frame_map[golden_frame_idx],
          cm->ref_frame_map[get_ref_frame_map_idx(cm, LAST_FRAME_PROXY)]);
    }
    twopass->sr_update_lag = 1;
  } else {
    ++twopass->sr_update_lag;
  }

  avm_extend_frame_borders(this_frame, num_planes, 0);

  // The frame we just compressed now becomes the last frame.
  assign_frame_buffer_p(
      &cm->ref_frame_map[get_ref_frame_map_idx(cm, LAST_FRAME_PROXY)],
      cm->cur_frame);

  // Special case for the first frame. Copy into the GF buffer as a second
  // reference.
  if (current_frame->frame_number == 0 &&
      get_ref_frame_map_idx(cm, GOLDEN_FRAME_PROXY) != INVALID_IDX) {
    assign_frame_buffer_p(
        &cm->ref_frame_map[get_ref_frame_map_idx(cm, GOLDEN_FRAME_PROXY)],
        cm->ref_frame_map[get_ref_frame_map_idx(cm, LAST_FRAME_PROXY)]);
  }

  print_reconstruction_frame(last_frame, current_frame->frame_number,
                             /*do_print=*/0);

  ++current_frame->frame_number;
}
