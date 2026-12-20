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

// First pass quantizer, in units of the unitary normalized quantization step
// size returned by av2_convert_qindex_to_q().
#define FIRST_PASS_Q 5.0
#define INTRA_MODE_PENALTY 1024
#define NEW_MV_MODE_PENALTY 32
#define DARK_THRESH 64

#define NCOUNT_INTRA_THRESH 8192
#define NCOUNT_INTRA_FACTOR 3

// First pass inter prediction relies on last and golden frames as reference
// frames. In the AV2 reference framework, proxies 0 and 2 map to dedicated
// ref_frame_map slots 0 and 2 during first pass.
#define LAST_FRAME_PROXY 0
#define GOLDEN_FRAME_PROXY 2  // Any distinct proxy index < INTER_REFS_PER_FRAME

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
  section->tr_coded_error = 0.0;
  section->pcnt_inter = 0.0;
  section->pcnt_motion = 0.0;
  section->pcnt_second_ref = 0.0;
  section->pcnt_third_ref = 0.0;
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
  section->raw_error_stdev = 0.0;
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
  section->tr_coded_error += frame->tr_coded_error;
  section->pcnt_inter += frame->pcnt_inter;
  section->pcnt_motion += frame->pcnt_motion;
  section->pcnt_second_ref += frame->pcnt_second_ref;
  section->pcnt_third_ref += frame->pcnt_third_ref;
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
  section->raw_error_stdev += frame->raw_error_stdev;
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
  int shape_valid[4];
  FULLPEL_MOTION_SEARCH_PARAMS shape_params[4];
} FirstPassMotionSearchCache;

static AVM_INLINE int firstpass_motion_search_shape(BLOCK_SIZE bsize) {
  switch (bsize) {
    case BLOCK_16X16: return 0;
    case BLOCK_16X8: return 1;
    case BLOCK_8X16: return 2;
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
  for (int i = 0; i < 4; ++i) cache->shape_valid[i] = 0;
}

static AVM_INLINE void first_pass_motion_search(
    AV2_COMP *cpi, MACROBLOCK *x, const MV *ref_mv, FULLPEL_MV *best_mv,
    int *best_motion_err, FirstPassMotionSearchCache *search_cache) {
  MACROBLOCKD *const xd = &x->e_mbd;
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
  const BLOCK_SIZE bsize = xd->mi[0]->sb_type[xd->tree_type == CHROMA_PART];
  const int shape = firstpass_motion_search_shape(bsize);
  FULLPEL_MOTION_SEARCH_PARAMS *ms_params =
      &search_cache->shape_params[shape];
  if (!search_cache->shape_valid[shape]) {
    av2_make_default_fullpel_ms_params(
        ms_params, cpi, x, bsize, ref_mv, search_cache->pb_mv_precision,
        /*is_ibc_cost=*/0, search_cache->search_sites,
        search_cache->fine_search_interval);
    av2_set_mv_search_method(ms_params, search_cache->search_sites, NSTEP);
    search_cache->shape_valid[shape] = 1;
  }

  // Patch only the per-block state; the source and reference buffer structs
  // stay at the same addresses for the whole row.
  const MvSubpelPrecision pb_mv_precision = search_cache->pb_mv_precision;
  ms_params->fine_search_interval = search_cache->fine_search_interval;
  ms_params->mv_limits = x->mv_limits;
  av2_set_mv_search_range(&ms_params->mv_limits, ref_mv, pb_mv_precision);
  ms_params->mv_cost_params.ref_mv = ref_mv;
  ms_params->mv_cost_params.full_ref_mv = get_fullmv_from_mv(ref_mv);

  full_pel_lower_mv_precision(&start_mv, pb_mv_precision);

  FULLPEL_MV this_best_mv;
  tmp_err = av2_full_pixel_search(start_mv, ms_params,
                                  search_cache->step_param, NULL,
                                  &this_best_mv, NULL);
  assert(IMPLIES(!enable_adaptive_mvd_resolution(&cpi->common, xd->mi[0]),
                 is_this_mv_precision_compliant(
                     get_mv_from_fullmv(&this_best_mv), pb_mv_precision)));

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

static int firstpass_haar_ac_sad_16x16(const uint16_t *buf, int stride,
                                       int bd_shift) {
  int total = 0;
  for (int band = 0; band < 2; ++band) {
    tran_low_t low_l[8][4], high_l[8][4], low_r[8][4], high_r[8][4];
    for (int r = 0; r < 8; ++r) {
      const uint16_t *row = buf + (band * 8 + r) * stride;
      firstpass_haar_row_lv0(row, low_l[r], high_l[r]);
      firstpass_haar_row_lv0(row + 8, low_r[r], high_r[r]);
    }
    total += firstpass_haar_8x8_lv0_ac(low_l, high_l) >> bd_shift;
    total += firstpass_haar_8x8_lv0_ac(low_r, high_r) >> bd_shift;
  }
  return total;
}

// Coarse source wavelet strips: each strip is a contiguous run of macroblocks
// inside one macroblock row. Idle row lanes can claim strips ahead of the
// dependency wavefront; row owners claim or compute inline without blocking.
#define FP_WAVELET_STRIP_MBS 8
static AVM_INLINE int firstpass_wavelet_mb_energy(const AV2_COMP *cpi,
                                                  int mb_row, int mb_col) {
  const YV12_BUFFER_CONFIG *const src = cpi->source;
  const uint16_t *buf = src->y_buffer +
                        (size_t)mb_row * FP_MIB_SIZE * MI_SIZE * src->y_stride +
                        (size_t)mb_col * FP_MIB_SIZE * MI_SIZE;
  const int bd_shift = cpi->common.seq_params.bit_depth - AVM_BITS_8;
  return firstpass_haar_ac_sad_16x16(buf, src->y_stride, bd_shift);
}

static void firstpass_wavelet_compute_strip(AV2_COMP *cpi, int strip) {
  FirstPassData *const fd = &cpi->firstpass_data;
  const int strips_per_row = fd->wavelet_strips_per_row;
  const int mb_row = strip / strips_per_row;
  const int strip_col = strip - mb_row * strips_per_row;
  const int col0 = strip_col * FP_WAVELET_STRIP_MBS;
  const int col1 = AVMMIN(col0 + FP_WAVELET_STRIP_MBS, fd->wavelet_mb_cols);
  const int base = mb_row * fd->wavelet_mb_cols;
  for (int col = col0; col < col1; ++col) {
    fd->wavelet_energy[base + col] =
        firstpass_wavelet_mb_energy(cpi, mb_row, col);
  }
}

static int firstpass_wavelet_claim_and_compute(AV2_COMP *cpi, int strip) {
  FirstPassData *const fd = &cpi->firstpass_data;
  int expected = 0;
  if (!__atomic_compare_exchange_n(&fd->wavelet_state[strip], &expected, 1,
                                   0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
    return 0;
  }
  firstpass_wavelet_compute_strip(cpi, strip);
  __atomic_store_n(&fd->wavelet_state[strip], 2, __ATOMIC_RELEASE);
  return 1;
}

// Called only by a lane that would otherwise block on the top-row dependency.
// Returns 1 after completing one strip, 0 when the queue has no unclaimed
// strips left for this call.
static int firstpass_wavelet_steal_one(AV2_COMP *cpi) {
  FirstPassData *const fd = &cpi->firstpass_data;
  if (!fd->wavelet_mt_enabled) return 0;
  const int total_strips = fd->wavelet_total_strips;
  for (;;) {
    const int ticket =
        __atomic_fetch_add(&fd->wavelet_next_strip, 1, __ATOMIC_RELAXED);
    if (ticket >= total_strips) {
      __atomic_store_n(&fd->wavelet_next_strip, total_strips, __ATOMIC_RELAXED);
      return 0;
    }
    if (__atomic_load_n(&fd->wavelet_state[ticket], __ATOMIC_ACQUIRE) == 2) {
      continue;
    }
    if (firstpass_wavelet_claim_and_compute(cpi, ticket)) return 1;
  }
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
    const int y_offset, const int uv_offset, const BLOCK_SIZE fp_block_size,
    const int qindex, FRAME_STATS *const stats) {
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
  xd->mi[0]->tx_partition_type[0] = TX_PARTITION_NONE;
  xd->mi[0]->txb_idx = 0;

  // Predict and code the luma block in units of mbmi->tx_size, in raster
  // order. Note that av2_encode_intra_block_plane() derives the luma transform
  // blocks from mbmi->tx_partition_type instead of mbmi->tx_size, which would
  // predict the whole block with a single DC predictor and inflate the intra
  // error considerably.
  {
    ENTROPY_CONTEXT ta[MAX_MIB_SIZE] = { 0 };
    ENTROPY_CONTEXT tl[MAX_MIB_SIZE] = { 0 };
    int8_t *skip_txfm = &xd->mi[0]->skip_txfm[xd->tree_type == CHROMA_PART];
    struct encode_b_args arg = {
      cpi, x, skip_txfm, ta, tl, DRY_RUN_NORMAL, NO_TRELLIS_OPT
    };
    av2_foreach_transformed_block_in_plane(xd, bsize, AVM_PLANE_Y,
                                           av2_encode_block_intra, &arg);
  }
  int this_intra_error = avm_get_mb_ss(x->plane[0].src_diff);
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

  if (this_intra_error < UL_INTRA_THRESH) {
    ++stats->intra_skip_count;
  } else if (xd->left_available &&
             (stats->image_data_start_row == INVALID_ROW)) {
    stats->image_data_start_row = mb_row;
  }

  avm_clear_system_state();
  double log_intra;
  if (this_intra_error >= 22026) {
    // log(this_intra_error + 1.0) exceeds 10 and 9; both factors take their
    // unit increments and the dark-brightness bonus cannot apply.
    log_intra = 10.0;
    stats->intra_factor += 1.0;
  } else {
    log_intra = log(this_intra_error + 1.0);
    if (log_intra < 10.0) {
      stats->intra_factor += 1.0 + ((10.0 - log_intra) * 0.05);
    } else {
      stats->intra_factor += 1.0;
    }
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
  const int bd_shift = seq_params->bit_depth - AVM_BITS_8;
  int wavelet_energy;
  if (cpi->firstpass_data.wavelet_mt_enabled) {
    FirstPassData *const fd = &cpi->firstpass_data;
    const int mb_index = mb_row * mi_params->mb_cols + mb_col;
    const int strip = mb_row * fd->wavelet_strips_per_row +
                      mb_col / FP_WAVELET_STRIP_MBS;
    if (__atomic_load_n(&fd->wavelet_state[strip], __ATOMIC_ACQUIRE) == 2) {
      wavelet_energy = fd->wavelet_energy[mb_index];
    } else if (firstpass_wavelet_claim_and_compute(cpi, strip)) {
      wavelet_energy = fd->wavelet_energy[mb_index];
    } else {
      // Another lane already claimed this strip; compute the value for this
      // macroblock locally instead of waiting for it.
      wavelet_energy = firstpass_haar_ac_sad_16x16(buf, stride, bd_shift);
    }
  } else {
    wavelet_energy = firstpass_haar_ac_sad_16x16(buf, stride, bd_shift);
  }
  stats->frame_avg_wavelet_energy += wavelet_energy;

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

// Expanded helper-work model for the first-pass (0,0) motion errors: strips of
// macroblocks inside one row are claimable by idle lanes and published into a
// bounded row cache. A row owner computes missing entries inline rather than
// waiting for an in-progress helper write.
#define FP_ZERO_MOTION_STRIP_MBS 8

static void firstpass_zero_motion_errors_raw(
    const AV2_COMP *cpi, int bitdepth, int mb_row, int mb_col,
    const uint16_t *src_buf, int src_stride, const uint16_t *last_buf,
    int last_stride, const uint16_t *unscaled_buf, int unscaled_stride,
    FirstPassZeroMotionErrors *out) {
  const CommonModeInfoParams *const mi_params = &cpi->common.mi_params;
  const BLOCK_SIZE bsize = get_bsize(mi_params, mb_row, mb_col);
  struct buf_2d src = { 0 };
  struct buf_2d last = { 0 };
  struct buf_2d unscaled = { 0 };
  src.buf = (uint16_t *)src_buf;
  src.stride = src_stride;
  last.buf = (uint16_t *)last_buf;
  last.stride = last_stride;
  unscaled.buf = (uint16_t *)unscaled_buf;
  unscaled.stride = unscaled_stride;
  fused_prediction_errors(bitdepth, bsize, &src, &last, &unscaled,
                          &out->motion_error, &out->raw_motion_error);
}

static void firstpass_zero_motion_compute_strip(AV2_COMP *cpi, int strip) {
  FirstPassData *const fd = &cpi->firstpass_data;
  const int strips_per_row = fd->zero_motion_strips_per_row;
  const int mb_row = strip / strips_per_row;
  const int strip_col = strip - mb_row * strips_per_row;
  const int col0 = strip_col * FP_ZERO_MOTION_STRIP_MBS;
  const int col1 = AVMMIN(col0 + FP_ZERO_MOTION_STRIP_MBS, fd->zero_motion_mb_cols);
  const int base = mb_row * fd->zero_motion_mb_cols;
  for (int col = col0; col < col1; ++col) {
    const int src_yoffset = mb_row * fd->zm_src_stride * 16 + col * 16;
    const int recon_yoffset = mb_row * fd->zm_recon_stride * 16 + col * 16;
    const uint16_t *const last_buf =
        (fd->zm_last_y != NULL)
            ? fd->zm_last_y + recon_yoffset
            : NULL;
    const uint16_t *const unscaled_buf =
        (fd->zm_unscaled_y != NULL)
            ? fd->zm_unscaled_y + src_yoffset
            : NULL;
    firstpass_zero_motion_errors_raw(
        cpi, fd->zm_bitdepth, mb_row, col, fd->zm_src_y + src_yoffset,
        fd->zm_src_stride, last_buf, fd->zm_last_stride, unscaled_buf,
        fd->zm_unscaled_stride, &fd->zero_motion_cache[base + col]);
  }
}

static int firstpass_zero_motion_claim_and_compute(AV2_COMP *cpi, int strip) {
  FirstPassData *const fd = &cpi->firstpass_data;
  int expected = 0;
  if (!__atomic_compare_exchange_n(&fd->zero_motion_state[strip], &expected, 1,
                                   0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
    return 0;
  }
  firstpass_zero_motion_compute_strip(cpi, strip);
  __atomic_store_n(&fd->zero_motion_state[strip], 2, __ATOMIC_RELEASE);
  return 1;
}

static int firstpass_zero_motion_steal_one(AV2_COMP *cpi) {
  FirstPassData *const fd = &cpi->firstpass_data;
  if (!fd->zero_motion_mt_enabled) return 0;
  const int total_strips = fd->zero_motion_total_strips;
  for (;;) {
    const int ticket =
        __atomic_fetch_add(&fd->zero_motion_next_strip, 1, __ATOMIC_RELAXED);
    if (ticket >= total_strips) {
      __atomic_store_n(&fd->zero_motion_next_strip, total_strips,
                       __ATOMIC_RELAXED);
      return 0;
    }
    if (__atomic_load_n(&fd->zero_motion_state[ticket], __ATOMIC_ACQUIRE) ==
        2) {
      continue;
    }
    if (firstpass_zero_motion_claim_and_compute(cpi, ticket)) return 1;
  }
}

static void firstpass_zero_motion_get(
    AV2_COMP *cpi, int bitdepth, int mb_row, int mb_col, const uint16_t *src_buf,
    int src_stride, const uint16_t *last_buf, int last_stride,
    const uint16_t *unscaled_buf, int unscaled_stride, int mb_cols,
    FirstPassZeroMotionErrors *out) {
  FirstPassData *const fd = &cpi->firstpass_data;
  if (!fd->zero_motion_mt_enabled) {
    firstpass_zero_motion_errors_raw(cpi, bitdepth, mb_row, mb_col, src_buf,
                                     src_stride, last_buf, last_stride,
                                     unscaled_buf, unscaled_stride, out);
    return;
  }
  const int strip = mb_row * fd->zero_motion_strips_per_row +
                    mb_col / FP_ZERO_MOTION_STRIP_MBS;
  const int mb_index = mb_row * mb_cols + mb_col;
  const int state = __atomic_load_n(&fd->zero_motion_state[strip], __ATOMIC_ACQUIRE);
  if (state == 2) {
    *out = fd->zero_motion_cache[mb_index];
    return;
  }
  if (firstpass_zero_motion_claim_and_compute(cpi, strip)) {
    *out = fd->zero_motion_cache[mb_index];
    return;
  }
  // Another lane owns this strip; compute this entry locally without writing
  // the shared cache (exactly-once publication stays with the owner).
  firstpass_zero_motion_errors_raw(cpi, bitdepth, mb_row, mb_col, src_buf,
                                   src_stride, last_buf, last_stride,
                                   unscaled_buf, unscaled_stride, out);
}

// Runs one independent first-pass reference evaluation using only the lane's
// private MACROBLOCK scratch, saving and restoring the mutable row-facing
// fields so a helper lane may resume its own row afterwards.
static void firstpass_ref_task_run(AV2_COMP *cpi, ThreadData *td,
                                   FirstPassRefTask *task) {
  AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  const BLOCK_SIZE bsize = (BLOCK_SIZE)task->bsize;

  const FullMvLimits saved_mv_limits = x->mv_limits;
  const struct buf_2d saved_src = x->plane[0].src;
  const struct buf_2d saved_pre = xd->plane[0].pre[0];
  MB_MODE_INFO **const saved_mi = xd->mi;

  MB_MODE_INFO mbmi;
  memset(&mbmi, 0, sizeof(mbmi));
  MB_MODE_INFO *mbmi_ptr = &mbmi;
  xd->mi = &mbmi_ptr;
  mbmi.sb_type[0] = bsize;
  mbmi.sb_type[1] = bsize;
  mbmi.mode = DC_PRED;
  mbmi.ref_frame[0] = INTRA_FRAME;
  mbmi.ref_frame[1] = NONE_FRAME;
  mbmi.use_amvd = 0;
  mbmi.tx_size = TX_4X4;

  x->plane[0].src.buf = task->src_frame->y_buffer + task->src_yoffset;
  x->plane[0].src.stride = task->src_frame->y_stride;

  av2_set_mv_row_limits(mi_params, &x->mv_limits,
                        task->mb_row << FP_MIB_SIZE_LOG2, 4,
                        cpi->oxcf.border_in_pixels);
  av2_set_mv_col_limits(mi_params, &x->mv_limits,
                        task->mb_col << FP_MIB_SIZE_LOG2, 4,
                        cpi->oxcf.border_in_pixels);

  const YV12_BUFFER_CONFIG *ref_frame = NULL;
  int ref_offset = 0;
  if (task->kind == FP_REF_TASK_LAST) {
    ref_frame = task->last_frame;
    ref_offset = task->recon_yoffset;
  } else if (task->kind == FP_REF_TASK_GOLDEN) {
    ref_frame = task->golden_frame;
    ref_offset = task->recon_yoffset;
  } else {
    ref_frame = task->alt_ref_frame;
    ref_offset = task->alt_ref_yoffset;
  }

  int motion_error = task->motion_error_in;
  FULLPEL_MV mv = kZeroFullMv;
  task->ran = 0;

  if (ref_frame != NULL) {
    xd->plane[0].pre[0].buf = ref_frame->y_buffer + ref_offset;
    xd->plane[0].pre[0].stride = ref_frame->y_stride;

    FirstPassMotionSearchCache search_cache;
    init_firstpass_motion_search_cache(cpi, &search_cache);

    if (task->kind == FP_REF_TASK_LAST) {
      first_pass_motion_search(cpi, x, &task->best_ref_mv, &mv, &motion_error,
                               &search_cache);
      if (!is_zero_mv(&task->best_ref_mv)) {
        FULLPEL_MV tmp_mv = kZeroFullMv;
        int tmp_err = INT_MAX;
        first_pass_motion_search(cpi, x, &kZeroMv, &tmp_mv, &tmp_err,
                                 &search_cache);
        if (tmp_err < motion_error) {
          motion_error = tmp_err;
          mv = tmp_mv;
        }
      }
    } else {
      motion_error = get_prediction_error_bitdepth(
          task->bitdepth, bsize, &x->plane[0].src, &xd->plane[0].pre[0]);
      first_pass_motion_search(cpi, x, &kZeroMv, &mv, &motion_error,
                               &search_cache);
    }
    task->ran = 1;
  }
  task->motion_error = motion_error;
  task->mv = mv;

  x->mv_limits = saved_mv_limits;
  x->plane[0].src = saved_src;
  xd->plane[0].pre[0] = saved_pre;
  xd->mi = saved_mi;
}

static int firstpass_ref_task_alloc_first(FirstPassData *fd) {
  const int ticket =
      __atomic_fetch_add(&fd->ref_task_alloc, 1, __ATOMIC_RELAXED);
  return ticket % fd->ref_task_capacity;
}

static void firstpass_ref_task_publish(FirstPassData *fd,
                                       FirstPassRefTask *task) {
  __atomic_fetch_add(&fd->ref_task_pending, 1, __ATOMIC_RELAXED);
  __atomic_store_n(&task->state, 1, __ATOMIC_RELEASE);
}

// Executes the owner's task pool entry, helping inline when no other lane has
// claimed it and spinning only while a helper is actively finishing it.
static void firstpass_ref_task_complete(AV2_COMP *cpi, ThreadData *td,
                                        FirstPassData *fd,
                                        FirstPassRefTask *task) {
  for (;;) {
    const int state = __atomic_load_n(&task->state, __ATOMIC_ACQUIRE);
    if (state == 3) break;
    if (state == 1) {
      int expected = 1;
      if (__atomic_compare_exchange_n(&task->state, &expected, 2, 0,
                                      __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        firstpass_ref_task_run(cpi, td, task);
        __atomic_store_n(&task->state, 3, __ATOMIC_RELEASE);
        break;
      }
    } else if (state == 2) {
      for (int spin = 0; spin < 128; ++spin) {
        __asm__ __volatile__("" ::: "memory");
      }
    }
  }
  __atomic_store_n(&task->state, 0, __ATOMIC_RELEASE);
  __atomic_fetch_sub(&fd->ref_task_pending, 1, __ATOMIC_RELAXED);
}

// A lane blocked on a row dependency can claim a pending reference search.
static int firstpass_ref_steal_one(AV2_COMP *cpi, ThreadData *td) {
  FirstPassData *const fd = &cpi->firstpass_data;
  if (!fd->ref_tasks_enabled || fd->ref_tasks == NULL) return 0;
  if (__atomic_load_n(&fd->ref_task_pending, __ATOMIC_RELAXED) <= 0) return 0;
  const int capacity = fd->ref_task_capacity;
  for (int i = 0; i < capacity; ++i) {
    FirstPassRefTask *const task = &fd->ref_tasks[i];
    if (__atomic_load_n(&task->state, __ATOMIC_ACQUIRE) != 1) continue;
    int expected = 1;
    if (!__atomic_compare_exchange_n(&task->state, &expected, 2, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      continue;
    }
    firstpass_ref_task_run(cpi, td, task);
    __atomic_store_n(&task->state, 3, __ATOMIC_RELEASE);
    return 1;
  }
  return 0;
}

static int firstpass_steal_helper_work(AV2_COMP *cpi, ThreadData *td) {
  if (firstpass_ref_steal_one(cpi, td)) return 1;
  if (firstpass_zero_motion_steal_one(cpi)) return 1;
  if (firstpass_wavelet_steal_one(cpi)) return 1;
  return 0;
}

#define LOW_MOTION_ERROR_THRESH 25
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
    const int alt_ref_frame_yoffset, const BLOCK_SIZE fp_block_size,
    const int this_intra_error, int64_t *raw_motion_err_sum,
    double *raw_motion_err_sumsq, int64_t *raw_motion_err_count,
    const int motion_error_in, const int raw_motion_error_in,
    MV *best_ref_mv, MV *last_mv, FRAME_STATS *stats,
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

  assert(last_frame != NULL);
  xd->plane[0].pre[0].buf = last_frame->y_buffer + recon_yoffset;
  // Set up limit values for motion vectors to prevent them extending
  // outside the UMV borders.
  av2_set_mv_col_limits(mi_params, &x->mv_limits, (mb_col << FP_MIB_SIZE_LOG2),
                        (fp_block_size_height >> MI_SIZE_LOG2),
                        cpi->oxcf.border_in_pixels);

  // The 0,0 motion errors were computed ahead of the row wait from explicit
  // immutable views; consume them here in macroblock order.
  int motion_error = motion_error_in;
  const int raw_motion_error = raw_motion_error_in;
  *raw_motion_err_sum += raw_motion_error;
  *raw_motion_err_sumsq += (double)raw_motion_error * raw_motion_error;
  ++*raw_motion_err_count;

  FirstPassData *const fd = &cpi->firstpass_data;
  // TODO(pengchong): Replace the hard-coded threshold
  if (raw_motion_error > LOW_MOTION_ERROR_THRESH) {
    int gf_motion_error = motion_error;
    int alt_motion_error = motion_error;
    const int have_golden =
        (current_frame->frame_number > 1) && golden_frame != NULL;
    const int have_alt = alt_ref_frame != NULL;

    if (fd->ref_tasks_enabled && fd->ref_tasks != NULL) {
      const int src_yoffset =
          mb_row * cpi->source->y_stride * fp_block_size_height +
          mb_col * block_size_wide[fp_block_size];
      int slots[3];
      int nslots = 0;
      FirstPassRefTask *tasks[3];
      const int kinds[3] = { FP_REF_TASK_LAST, FP_REF_TASK_GOLDEN,
                             FP_REF_TASK_ALT };
      const int nkinds = 1 + (have_golden ? 1 : 0) + (have_alt ? 1 : 0);
      const MV captured_best_ref_mv = *best_ref_mv;
      for (int k = 0; k < nkinds; ++k) {
        int slot = -1;
        FirstPassRefTask *task = NULL;
        for (int tries = 0; tries < 4; ++tries) {
          slot = firstpass_ref_task_alloc_first(fd);
          task = &fd->ref_tasks[slot];
          if (__atomic_load_n(&task->state, __ATOMIC_ACQUIRE) == 0) break;
          task = NULL;
        }
        if (task == NULL) break;
        memset(task, 0, sizeof(*task));
        task->kind = kinds[k];
        task->mb_row = mb_row;
        task->mb_col = mb_col;
        task->bsize = bsize;
        task->bitdepth = bitdepth;
        task->recon_yoffset = recon_yoffset;
        task->alt_ref_yoffset = alt_ref_frame_yoffset;
        task->src_yoffset = src_yoffset;
        task->src_frame = cpi->source;
        task->last_frame = last_frame;
        task->golden_frame = golden_frame;
        task->alt_ref_frame = alt_ref_frame;
        task->frame_number = current_frame->frame_number;
        task->motion_error_in = motion_error_in;
        task->best_ref_mv = captured_best_ref_mv;
        slots[nslots] = slot;
        tasks[nslots] = task;
        ++nslots;
        firstpass_ref_task_publish(fd, task);
      }
      int last_done = 0;
      int golden_done = 0;
      int alt_done = 0;
      for (int k = 0; k < nslots; ++k) {
        FirstPassRefTask *const task = tasks[k];
        firstpass_ref_task_complete(cpi, td, fd, task);
        if (task->kind == FP_REF_TASK_LAST) {
          if (task->ran) {
            motion_error = task->motion_error;
            mv = task->mv;
          }
          last_done = 1;
        } else if (task->kind == FP_REF_TASK_GOLDEN) {
          if (task->ran) gf_motion_error = task->motion_error;
          golden_done = 1;
        } else {
          if (task->ran) alt_motion_error = task->motion_error;
          alt_done = 1;
        }
        (void)slots;
      }
      if (!last_done) {
        first_pass_motion_search(cpi, x, &captured_best_ref_mv, &mv,
                                 &motion_error, search_cache);
        if (!is_zero_mv(&captured_best_ref_mv)) {
          int tmp_err = INT_MAX;
          first_pass_motion_search(cpi, x, &kZeroMv, &tmp_mv, &tmp_err,
                                   search_cache);
          if (tmp_err < motion_error) {
            motion_error = tmp_err;
            mv = tmp_mv;
          }
        }
      }
      if (have_golden && !golden_done) {
        xd->plane[0].pre[0].buf = golden_frame->y_buffer + recon_yoffset;
        xd->plane[0].pre[0].stride = golden_frame->y_stride;
        gf_motion_error = get_prediction_error_bitdepth(
            bitdepth, bsize, &x->plane[0].src, &xd->plane[0].pre[0]);
        first_pass_motion_search(cpi, x, &kZeroMv, &tmp_mv, &gf_motion_error,
                                 search_cache);
      }
      if (have_alt && !alt_done) {
        xd->plane[0].pre[0].buf =
            alt_ref_frame->y_buffer + alt_ref_frame_yoffset;
        xd->plane[0].pre[0].stride = alt_ref_frame->y_stride;
        alt_motion_error = get_prediction_error_bitdepth(
            bitdepth, bsize, &x->plane[0].src, &xd->plane[0].pre[0]);
        first_pass_motion_search(cpi, x, &kZeroMv, &tmp_mv, &alt_motion_error,
                                 search_cache);
      }
      if (!have_golden) gf_motion_error = motion_error;
      if (!have_alt) alt_motion_error = motion_error;
    } else {
      // Test last reference frame using the previous best mv as the
      // starting point (best reference) for the search.
      first_pass_motion_search(cpi, x, best_ref_mv, &mv, &motion_error,
                               search_cache);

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
      gf_motion_error = motion_error;
      if (have_golden) {
        // Assume 0,0 motion with no mv overhead.
        xd->plane[0].pre[0].buf = golden_frame->y_buffer + recon_yoffset;
        xd->plane[0].pre[0].stride = golden_frame->y_stride;
        gf_motion_error = get_prediction_error_bitdepth(
            bitdepth, bsize, &x->plane[0].src, &xd->plane[0].pre[0]);
        first_pass_motion_search(cpi, x, &kZeroMv, &tmp_mv, &gf_motion_error,
                                 search_cache);
      }

      // Motion search in 3rd reference frame.
      alt_motion_error = motion_error;
      if (have_alt) {
        xd->plane[0].pre[0].buf =
            alt_ref_frame->y_buffer + alt_ref_frame_yoffset;
        xd->plane[0].pre[0].stride = alt_ref_frame->y_stride;
        alt_motion_error = get_prediction_error_bitdepth(
            bitdepth, bsize, &x->plane[0].src, &xd->plane[0].pre[0]);
        first_pass_motion_search(cpi, x, &kZeroMv, &tmp_mv, &alt_motion_error,
                                 search_cache);
      }
    }

    if (gf_motion_error < motion_error && gf_motion_error < this_intra_error) {
      ++stats->second_ref_count;
    }
    // In accumulating a score for the 2nd reference frame take the
    // best of the motion predicted score and the intra coded error
    // (just as will be done for) accumulation of "coded_error" for
    // the last frame.
    stats->sr_coded_error += AVMMIN(gf_motion_error, this_intra_error);

    if (alt_motion_error < motion_error && alt_motion_error < gf_motion_error &&
        alt_motion_error < this_intra_error) {
      ++stats->third_ref_count;
    }
    // In accumulating a score for the 3rd reference frame take the
    // best of the motion predicted score and the intra coded error
    // (just as will be done for) accumulation of "coded_error" for
    // the last frame.
    stats->tr_coded_error += AVMMIN(alt_motion_error, this_intra_error);

    // Reset to last frame as reference buffer.
    xd->plane[0].pre[0].buf = last_frame->y_buffer + recon_yoffset;
    xd->plane[1].pre[0].buf = last_frame->u_buffer + recon_uvoffset;
    xd->plane[2].pre[0].buf = last_frame->v_buffer + recon_uvoffset;
    xd->plane[0].pre[0].stride = last_frame->y_stride;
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
    xd->mi[0]->ref_frame[0] = LAST_FRAME_PROXY;
    xd->mi[0]->ref_frame[1] = NONE_FRAME;
    xd->mi[0]->cwp_idx = CWP_EQUAL;
    av2_enc_build_inter_predictor(cm, xd, mb_row * mb_scale, mb_col * mb_scale,
                                  NULL, bsize, AVM_PLANE_Y, AVM_PLANE_Y,
                                  x->tip_unit_hooks);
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

// Merge a row-owner summary into a reduction partial. Floating terms and raw
// motion-error moments are carried alongside the integer counters; the first
// valid image-data row is selected by minimum raster row.
static AVM_INLINE void fp_partial_add_slice(FirstPassIntStats *dst,
                                            const FirstPassIntStats *src) {
  dst->intra_error += src->intra_error;
  dst->frame_avg_wavelet_energy += src->frame_avg_wavelet_energy;
  dst->coded_error += src->coded_error;
  dst->sr_coded_error += src->sr_coded_error;
  dst->tr_coded_error += src->tr_coded_error;
  dst->mv_count += src->mv_count;
  dst->inter_count += src->inter_count;
  dst->second_ref_count += src->second_ref_count;
  dst->third_ref_count += src->third_ref_count;
  dst->intra_skip_count += src->intra_skip_count;
  dst->new_mv_count += src->new_mv_count;
  dst->sum_in_vectors += src->sum_in_vectors;
  dst->sum_mvr += src->sum_mvr;
  dst->sum_mvc += src->sum_mvc;
  dst->sum_mvr_abs += src->sum_mvr_abs;
  dst->sum_mvc_abs += src->sum_mvc_abs;
  dst->sum_mvrs += src->sum_mvrs;
  dst->sum_mvcs += src->sum_mvcs;
  dst->neutral_count += src->neutral_count;
  dst->intra_factor += src->intra_factor;
  dst->brightness_factor += src->brightness_factor;
  dst->raw_motion_err_sum += src->raw_motion_err_sum;
  dst->raw_motion_err_sumsq += src->raw_motion_err_sumsq;
  dst->raw_motion_err_count += src->raw_motion_err_count;
  if (src->image_data_start_row != INVALID_ROW &&
      (dst->image_data_start_row == INVALID_ROW ||
       src->image_data_start_row < dst->image_data_start_row)) {
    dst->image_data_start_row = src->image_data_start_row;
  }
}

// Padded per-chunk partial for the fixed-order reduction tree.
typedef struct {
  FirstPassIntStats stats;
  char pad[64];
} FirstPassReducePartial;

typedef struct FirstPassReduceTask {
  const FirstPassIntStats *slices;
  int begin;
  int end;
  FirstPassIntStats *out;
} FirstPassReduceTask;

static void firstpass_reduce_range(const FirstPassIntStats *slices, int begin,
                                   int end, FirstPassIntStats *out) {
  memset(out, 0, sizeof(*out));
  out->image_data_start_row = INVALID_ROW;
  for (int i = begin; i < end; ++i) {
    fp_partial_add_slice(out, &slices[i]);
  }
}

static int firstpass_reduce_worker_hook(void *data1, void *unused) {
  (void)unused;
  FirstPassReduceTask *const task = (FirstPassReduceTask *)data1;
  firstpass_reduce_range(task->slices, task->begin, task->end, task->out);
  return 1;
}

#define FP_REDUCE_CHUNKS 4

// Combine padded row-owner partials with a bounded parallel tree. Chunk
// boundaries and the merge order are fixed so results do not depend on the
// number of available helper lanes.
static FRAME_STATS accumulate_frame_stats(AV2_COMP *cpi,
                                          double *raw_err_stdev_out) {
  AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  FirstPassData *const fd = &cpi->firstpass_data;
  const int mb_rows = mi_params->mb_rows;
  const int tile_cols = cm->tiles.cols;
  const int num_slices = mb_rows * tile_cols;

  DECLARE_ALIGNED(64, FirstPassReducePartial, partials[FP_REDUCE_CHUNKS]);
  FirstPassReduceTask tasks[FP_REDUCE_CHUNKS];
  for (int c = 0; c < FP_REDUCE_CHUNKS; ++c) {
    const int begin = (num_slices * c) / FP_REDUCE_CHUNKS;
    const int end = (num_slices * (c + 1)) / FP_REDUCE_CHUNKS;
    tasks[c].slices = fd->row_int_stats;
    tasks[c].begin = begin;
    tasks[c].end = end;
    tasks[c].out = &partials[c].stats;
    memset(&partials[c].stats, 0, sizeof(partials[c].stats));
    partials[c].stats.image_data_start_row = INVALID_ROW;
  }

  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AVxWorker *launch_workers[FP_REDUCE_CHUNKS] = { NULL };
  AVxWorkerHook saved_hooks[FP_REDUCE_CHUNKS] = { NULL };
  void *saved_data1[FP_REDUCE_CHUNKS] = { NULL };
  void *saved_data2[FP_REDUCE_CHUNKS] = { NULL };
  int launched[FP_REDUCE_CHUNKS] = { 0 };
  int launched_count = 0;
  if (mt_info->workers != NULL) {
    for (int c = 1; c < FP_REDUCE_CHUNKS; ++c) {
      if (c >= mt_info->num_workers) break;
      AVxWorker *const worker = &mt_info->workers[c];
      if (worker->impl_ == NULL || worker->status_ != OK) continue;
      saved_hooks[c] = worker->hook;
      saved_data1[c] = worker->data1;
      saved_data2[c] = worker->data2;
      worker->hook = firstpass_reduce_worker_hook;
      worker->data1 = &tasks[c];
      worker->data2 = NULL;
      winterface->launch(worker);
      launch_workers[c] = worker;
      launched[c] = 1;
      ++launched_count;
    }
  }
  // The caller computes chunk zero (and any chunks without a helper) while
  // helpers reduce their own chunks.
  firstpass_reduce_range(fd->row_int_stats, tasks[0].begin, tasks[0].end,
                         &partials[0].stats);
  for (int c = 1; c < FP_REDUCE_CHUNKS; ++c) {
    if (launched[c]) continue;
    firstpass_reduce_range(fd->row_int_stats, tasks[c].begin, tasks[c].end,
                           &partials[c].stats);
  }
  for (int c = 1; c < FP_REDUCE_CHUNKS; ++c) {
    if (!launched[c]) continue;
    const int ok = winterface->sync(launch_workers[c]);
    launch_workers[c]->hook = saved_hooks[c];
    launch_workers[c]->data1 = saved_data1[c];
    launch_workers[c]->data2 = saved_data2[c];
    if (!ok) {
      firstpass_reduce_range(fd->row_int_stats, tasks[c].begin, tasks[c].end,
                             &partials[c].stats);
    }
  }
  (void)launched_count;

  // Fixed binary tree over the four padded partials.
  FirstPassIntStats merged01;
  FirstPassIntStats merged23;
  memset(&merged01, 0, sizeof(merged01));
  memset(&merged23, 0, sizeof(merged23));
  merged01.image_data_start_row = INVALID_ROW;
  merged23.image_data_start_row = INVALID_ROW;
  fp_partial_add_slice(&merged01, &partials[0].stats);
  fp_partial_add_slice(&merged01, &partials[1].stats);
  fp_partial_add_slice(&merged23, &partials[2].stats);
  fp_partial_add_slice(&merged23, &partials[3].stats);
  fp_partial_add_slice(&merged01, &merged23);
  const FirstPassIntStats *const s = &merged01;

  FRAME_STATS stats = { 0 };
  stats.intra_error = s->intra_error;
  stats.frame_avg_wavelet_energy = s->frame_avg_wavelet_energy;
  stats.coded_error = s->coded_error;
  stats.sr_coded_error = s->sr_coded_error;
  stats.tr_coded_error = s->tr_coded_error;
  stats.mv_count = (int)s->mv_count;
  stats.inter_count = (int)s->inter_count;
  stats.second_ref_count = (int)s->second_ref_count;
  stats.third_ref_count = (int)s->third_ref_count;
  stats.intra_skip_count = (int)s->intra_skip_count;
  stats.new_mv_count = (int)s->new_mv_count;
  stats.sum_in_vectors = (int)s->sum_in_vectors;
  stats.sum_mvr = (int)s->sum_mvr;
  stats.sum_mvc = (int)s->sum_mvc;
  stats.sum_mvr_abs = (int)s->sum_mvr_abs;
  stats.sum_mvc_abs = (int)s->sum_mvc_abs;
  stats.sum_mvrs = s->sum_mvrs;
  stats.sum_mvcs = s->sum_mvcs;
  stats.image_data_start_row = s->image_data_start_row;
  stats.neutral_count = s->neutral_count;
  stats.intra_factor = s->intra_factor;
  stats.brightness_factor = s->brightness_factor;

  fd->raw_motion_err_sum = s->raw_motion_err_sum;
  double raw_stdev = 0.0;
  if (s->raw_motion_err_count > 0) {
    const double mean =
        (double)s->raw_motion_err_sum / (double)s->raw_motion_err_count;
    const double variance =
        s->raw_motion_err_sumsq / (double)s->raw_motion_err_count -
        mean * mean;
    raw_stdev = sqrt(variance > 0.0 ? variance : 0.0);
  }
  if (raw_err_stdev_out != NULL) *raw_err_stdev_out = raw_stdev;
  return stats;
}

static void setup_firstpass_data(AV2_COMMON *const cm,
                                 FirstPassData *firstpass_data) {
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int mb_count = mi_params->mb_rows * mi_params->mb_cols;
  firstpass_data->raw_motion_err_sum = 0;
  if (firstpass_data->mb_count_capacity < mb_count) {
    avm_free(firstpass_data->mb_stats);
    firstpass_data->mb_stats = NULL;
    firstpass_data->mb_count_capacity = 0;
    CHECK_MEM_ERROR(cm, firstpass_data->mb_stats,
                    avm_calloc(mb_count, sizeof(*firstpass_data->mb_stats)));
    firstpass_data->mb_count_capacity = mb_count;
  }
  const int row_slice_count = mb_count / AVMMAX(1, mi_params->mb_cols) *
                              AVMMAX(1, cm->tiles.cols);
  if (firstpass_data->row_int_stats_capacity < row_slice_count) {
    avm_free(firstpass_data->row_int_stats);
    firstpass_data->row_int_stats = NULL;
    firstpass_data->row_int_stats_capacity = 0;
    CHECK_MEM_ERROR(
        cm, firstpass_data->row_int_stats,
        avm_malloc(row_slice_count * sizeof(*firstpass_data->row_int_stats)));
    firstpass_data->row_int_stats_capacity = row_slice_count;
  }
  if (firstpass_data->fp_row_slice_capacity < row_slice_count) {
    avm_free(firstpass_data->fp_row_consumer_col);
    firstpass_data->fp_row_consumer_col = NULL;
    avm_free(firstpass_data->fp_row_publish_last);
    firstpass_data->fp_row_publish_last = NULL;
    firstpass_data->fp_row_slice_capacity = 0;
    CHECK_MEM_ERROR(cm, firstpass_data->fp_row_consumer_col,
                    avm_malloc(row_slice_count *
                               sizeof(*firstpass_data->fp_row_consumer_col)));
    CHECK_MEM_ERROR(cm, firstpass_data->fp_row_publish_last,
                    avm_malloc(row_slice_count *
                               sizeof(*firstpass_data->fp_row_publish_last)));
    firstpass_data->fp_row_slice_capacity = row_slice_count;
  }
  if (firstpass_data->slot_raw_motion_err_sum == NULL) {
    CHECK_MEM_ERROR(
        cm, firstpass_data->slot_raw_motion_err_sum,
        avm_malloc(MAX_NUM_THREADS * FP_RAW_SUM_STRIDE *
                   sizeof(*firstpass_data->slot_raw_motion_err_sum)));
  }
  firstpass_data->ref_tasks_enabled = 0;
  if (firstpass_data->ref_tasks == NULL) {
    CHECK_MEM_ERROR(cm, firstpass_data->ref_tasks,
                    avm_calloc(FP_REF_TASK_CAP,
                               sizeof(*firstpass_data->ref_tasks)));
    firstpass_data->ref_task_capacity = FP_REF_TASK_CAP;
  }
  // Retained buffers are cleared by each tile-row owner in av2_first_pass_row
  // before its macroblocks are accumulated; the compact partials are fully
  // written by those owners before the post-join reduction reads them.
}

static void setup_firstpass_wavelet(AV2_COMP *cpi, int mt_enabled) {
  AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  FirstPassData *const fd = &cpi->firstpass_data;
  fd->wavelet_mt_enabled = mt_enabled;
  if (!mt_enabled) return;
  const int mb_count = mi_params->mb_rows * mi_params->mb_cols;
  const int strips_per_row =
      (mi_params->mb_cols + FP_WAVELET_STRIP_MBS - 1) / FP_WAVELET_STRIP_MBS;
  const int total_strips = mi_params->mb_rows * strips_per_row;
  if (fd->wavelet_capacity < mb_count) {
    avm_free(fd->wavelet_energy);
    fd->wavelet_energy = NULL;
    fd->wavelet_capacity = 0;
    CHECK_MEM_ERROR(cm, fd->wavelet_energy,
                    avm_malloc(mb_count * sizeof(*fd->wavelet_energy)));
    fd->wavelet_capacity = mb_count;
  }
  if (fd->wavelet_state_capacity < total_strips) {
    avm_free(fd->wavelet_state);
    fd->wavelet_state = NULL;
    fd->wavelet_state_capacity = 0;
    CHECK_MEM_ERROR(cm, fd->wavelet_state,
                    avm_malloc(total_strips * sizeof(*fd->wavelet_state)));
    fd->wavelet_state_capacity = total_strips;
  }
  fd->wavelet_mb_rows = mi_params->mb_rows;
  fd->wavelet_mb_cols = mi_params->mb_cols;
  fd->wavelet_strips_per_row = strips_per_row;
  fd->wavelet_total_strips = total_strips;
  memset(fd->wavelet_state, 0, total_strips * sizeof(*fd->wavelet_state));
  __atomic_store_n(&fd->wavelet_next_strip, 0, __ATOMIC_RELAXED);
}

void av2_fp_begin_row_mt(AV2_COMP *cpi, int rows, int num_slices,
                         int ref_tasks_enabled) {
  AV2_COMMON *const cm = &cpi->common;
  FirstPassData *const fd = &cpi->firstpass_data;
  if (fd->fp_row_state_capacity < rows) {
    avm_free(fd->fp_row_state);
    fd->fp_row_state = NULL;
    fd->fp_row_state_capacity = 0;
    CHECK_MEM_ERROR(cm, fd->fp_row_state,
                    avm_calloc(rows, sizeof(*fd->fp_row_state)));
    fd->fp_row_state_capacity = rows;
  }
  if (fd->fp_row_generation == INT_MAX) {
    memset(fd->fp_row_state, 0,
           (size_t)fd->fp_row_state_capacity * sizeof(*fd->fp_row_state));
    fd->fp_row_generation = 1;
  } else {
    ++fd->fp_row_generation;
    if (fd->fp_row_generation <= 0) fd->fp_row_generation = 1;
  }
  fd->fp_row_rows = rows;
  for (int i = 0; i < num_slices; ++i) {
    fd->fp_row_consumer_col[i] = -1;
    fd->fp_row_publish_last[i] = -1;
  }
  if (fd->ref_tasks != NULL) {
    for (int i = 0; i < fd->ref_task_capacity; ++i) {
      __atomic_store_n(&fd->ref_tasks[i].state, 0, __ATOMIC_RELAXED);
    }
  }
  __atomic_store_n(&fd->ref_task_alloc, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&fd->ref_task_pending, 0, __ATOMIC_RELAXED);
  fd->ref_tasks_enabled = ref_tasks_enabled && fd->ref_tasks != NULL;
}

static void setup_firstpass_zero_motion(AV2_COMP *cpi, int mt_enabled,
                                        int inter_pass,
                                        const YV12_BUFFER_CONFIG *last_frame,
                                        const YV12_BUFFER_CONFIG *this_frame) {
  AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  FirstPassData *const fd = &cpi->firstpass_data;
  fd->zero_motion_mt_enabled =
      mt_enabled && inter_pass && last_frame != NULL && this_frame != NULL;
  if (!fd->zero_motion_mt_enabled) return;
  const int mb_count = mi_params->mb_rows * mi_params->mb_cols;
  const int strips_per_row =
      (mi_params->mb_cols + FP_ZERO_MOTION_STRIP_MBS - 1) /
      FP_ZERO_MOTION_STRIP_MBS;
  const int total_strips = mi_params->mb_rows * strips_per_row;
  if (fd->zero_motion_cache_capacity < mb_count) {
    avm_free(fd->zero_motion_cache);
    fd->zero_motion_cache = NULL;
    fd->zero_motion_cache_capacity = 0;
    CHECK_MEM_ERROR(cm, fd->zero_motion_cache,
                    avm_malloc(mb_count * sizeof(*fd->zero_motion_cache)));
    fd->zero_motion_cache_capacity = mb_count;
  }
  if (fd->zero_motion_state_capacity < total_strips) {
    avm_free(fd->zero_motion_state);
    fd->zero_motion_state = NULL;
    fd->zero_motion_state_capacity = 0;
    CHECK_MEM_ERROR(cm, fd->zero_motion_state,
                    avm_malloc(total_strips *
                               sizeof(*fd->zero_motion_state)));
    fd->zero_motion_state_capacity = total_strips;
  }
  fd->zero_motion_mb_rows = mi_params->mb_rows;
  fd->zero_motion_mb_cols = mi_params->mb_cols;
  fd->zero_motion_strips_per_row = strips_per_row;
  fd->zero_motion_total_strips = total_strips;
  memset(fd->zero_motion_state, 0,
         total_strips * sizeof(*fd->zero_motion_state));
  __atomic_store_n(&fd->zero_motion_next_strip, 0, __ATOMIC_RELAXED);
  fd->zm_src_y = cpi->source->y_buffer;
  fd->zm_src_stride = cpi->source->y_stride;
  fd->zm_recon_stride = this_frame->y_stride;
  fd->zm_last_y = last_frame->y_buffer;
  fd->zm_last_stride = last_frame->y_stride;
  fd->zm_unscaled_y = (cpi->unscaled_last_source != NULL)
                          ? cpi->unscaled_last_source->y_buffer
                          : NULL;
  fd->zm_unscaled_stride =
      (cpi->unscaled_last_source != NULL)
          ? cpi->unscaled_last_source->y_stride
          : 0;
  fd->zm_bitdepth = cm->seq_params.bit_depth;
}

void av2_free_firstpass_data(FirstPassData *firstpass_data) {
  avm_free(firstpass_data->mb_stats);
  firstpass_data->mb_stats = NULL;
  firstpass_data->mb_count_capacity = 0;
  avm_free(firstpass_data->fp_row_state);
  firstpass_data->fp_row_state = NULL;
  firstpass_data->fp_row_state_capacity = 0;
  avm_free(firstpass_data->fp_row_consumer_col);
  firstpass_data->fp_row_consumer_col = NULL;
  avm_free(firstpass_data->fp_row_publish_last);
  firstpass_data->fp_row_publish_last = NULL;
  firstpass_data->fp_row_slice_capacity = 0;
  avm_free(firstpass_data->wavelet_energy);
  firstpass_data->wavelet_energy = NULL;
  avm_free(firstpass_data->wavelet_state);
  firstpass_data->wavelet_state = NULL;
  firstpass_data->wavelet_capacity = 0;
  firstpass_data->wavelet_state_capacity = 0;
  firstpass_data->wavelet_mt_enabled = 0;
  avm_free(firstpass_data->zero_motion_cache);
  firstpass_data->zero_motion_cache = NULL;
  avm_free(firstpass_data->zero_motion_state);
  firstpass_data->zero_motion_state = NULL;
  firstpass_data->zero_motion_cache_capacity = 0;
  firstpass_data->zero_motion_state_capacity = 0;
  firstpass_data->zero_motion_mt_enabled = 0;
  avm_free(firstpass_data->row_int_stats);
  firstpass_data->row_int_stats = NULL;
  firstpass_data->row_int_stats_capacity = 0;
  avm_free(firstpass_data->slot_raw_motion_err_sum);
  firstpass_data->slot_raw_motion_err_sum = NULL;
  avm_free(firstpass_data->ref_tasks);
  firstpass_data->ref_tasks = NULL;
  firstpass_data->ref_task_capacity = 0;
  firstpass_data->ref_tasks_enabled = 0;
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

// Adaptive row progress publication. The producer tracks its immediate
// consumer's column cursor per edge: publish every column when the consumer is
// close, batch when it trails far behind, and always publish when a waiter has
// registered a threshold or at the terminal column. Consumers consume the
// available predecessor prefix before registering another wait.
static AVM_INLINE int fp_row_publish_due(AV2_COMP *cpi,
                                         TileDataEnc *tile_data,
                                         int mb_row, int mb_row_in_tile,
                                         int mb_col_in_tile, int mb_cols_in_tile,
                                         int slice_index, int tile_col,
                                         int rows_in_tile) {
  if (mb_col_in_tile == mb_cols_in_tile - 1) return 1;
  if (mb_col_in_tile == 0) return 0;
  if (mb_cols_in_tile <= 2) return 0;
  AV2EncRowMultiThreadSync *const sync = &tile_data->row_mt_sync;
  if (av2_fp_row_has_waiter(sync, mb_row_in_tile)) return 1;
  FirstPassData *const fd = &cpi->firstpass_data;
  const int last = fd->fp_row_publish_last[slice_index];
  if (last < 0 && mb_col_in_tile == 1) return 1;
  int interval = 8;
  if (mb_row_in_tile + 1 < rows_in_tile) {
    const int next_slice =
        (mb_row + 1) * cpi->common.tiles.cols + tile_col;
    const int consumer = __atomic_load_n(&fd->fp_row_consumer_col[next_slice],
                                         __ATOMIC_RELAXED);
    if (consumer >= 0) {
      const int gap = mb_col_in_tile - consumer;
      if (gap <= 4) interval = 1;
      else if (gap <= 12) interval = 2;
      else if (gap <= 32) interval = 4;
      else interval = 8;
    } else {
      interval = 4;
    }
  } else {
    interval = 16;
  }
  return last < 0 || mb_col_in_tile - last >= interval;
}

static int64_t first_pass_row_impl(AV2_COMP *cpi, ThreadData *td,
                                  TileDataEnc *tile_data, int mb_row) {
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
  int64_t raw_motion_err_sum = 0;
  double raw_motion_err_sumsq = 0.0;
  int64_t raw_motion_err_count = 0;
  int mb_row_in_tile = mb_row - (tile->mi_row_start >> FP_MIB_SIZE_LOG2);
  int mb_col_start = tile->mi_col_start >> FP_MIB_SIZE_LOG2;
  int mb_cols_in_tile = av2_get_mb_cols_in_tile(*tile);
  const int rows_in_tile = av2_get_mb_rows_in_tile(*tile);
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &mt_info->enc_row_mt;
  AV2EncRowMultiThreadSync *const row_mt_sync = &tile_data->row_mt_sync;
  const int parallel_sync =
      enc_row_mt->sync_read_ptr == av2_row_mt_sync_read;
  const int tile_index = (int)(tile_data - cpi->tile_data);
  const int tile_col = tile_index % cm->tiles.cols;
  const int slice_index = mb_row * cm->tiles.cols + tile_col;

  xd->tile = *tile;
  const RefCntBuffer *const last_buf = cm->ref_frame_map[LAST_FRAME_PROXY];
  const RefCntBuffer *const golden_buf = cm->ref_frame_map[GOLDEN_FRAME_PROXY];
  const YV12_BUFFER_CONFIG *const last_frame = last_buf ? &last_buf->buf : NULL;
  const YV12_BUFFER_CONFIG *golden_frame = golden_buf ? &golden_buf->buf : NULL;
  const YV12_BUFFER_CONFIG *alt_ref_frame = NULL;
  const int alt_ref_offset =
      FIRST_PASS_ALT_REF_DISTANCE -
      (current_frame->frame_number % FIRST_PASS_ALT_REF_DISTANCE);
  if (alt_ref_offset < FIRST_PASS_ALT_REF_DISTANCE) {
    const struct lookahead_entry *const alt_ref_frame_buffer =
        av2_lookahead_peek(cpi, alt_ref_offset, cpi->compressor_stage);
    if (alt_ref_frame_buffer != NULL) {
      alt_ref_frame = &alt_ref_frame_buffer->img;
    }
  }
  YV12_BUFFER_CONFIG *const this_frame = &cm->cur_frame->buf;

  PICK_MODE_CONTEXT *ctx = td->firstpass_ctx;
  FRAME_STATS *mb_stats =
      cpi->firstpass_data.mb_stats + mb_row * mi_params->mb_cols + mb_col_start;
  MV *first_top_mv = &tile_data->firstpass_top_mv;

  // The row owner first-touches its tile-row slices before any increment.
  memset(mb_stats, 0, (size_t)mb_cols_in_tile * sizeof(*mb_stats));
  FRAME_STATS *const row_mb_stats = mb_stats;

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

  const int fp_inter_pass = !frame_is_intra_only(cm);
  uint16_t *const src_row_buf = x->plane[0].src.buf;
  const int src_row_stride = x->plane[0].src.stride;
  uint16_t *const last_row_buf =
      (fp_inter_pass && last_frame != NULL)
          ? last_frame->y_buffer + recon_yoffset
          : NULL;
  const int last_row_stride = last_frame != NULL ? last_frame->y_stride : 0;
  uint16_t *const unscaled_row_buf =
      (fp_inter_pass && cpi->unscaled_last_source != NULL)
          ? cpi->unscaled_last_source->y_buffer + src_yoffset
          : NULL;
  const int unscaled_row_stride =
      cpi->unscaled_last_source != NULL
          ? cpi->unscaled_last_source->y_stride
          : 0;

  // Fix - zero the 16x16 block first. This ensures correct this_intra_error for
  // block sizes smaller than 16x16.
  av2_zero_array(x->plane[0].src_diff, 256);

  int acquired_end_col = -1;
  for (int mi_col = tile->mi_col_start; mi_col < tile->mi_col_end;
       mi_col += FP_MIB_SIZE) {
    int mb_col = mi_col >> FP_MIB_SIZE_LOG2;
    int mb_col_in_tile = mb_col - mb_col_start;

    if (parallel_sync) {
      __atomic_store_n(&cpi->firstpass_data.fp_row_consumer_col[slice_index],
                       mb_col_in_tile, __ATOMIC_RELAXED);
    }

    if (parallel_sync && mb_row_in_tile > 0 &&
        mb_col_in_tile > acquired_end_col) {
      int avail = av2_fp_row_sync_available(row_mt_sync, mb_row_in_tile);
      while (avail < mb_col_in_tile) {
        while (!av2_fp_row_sync_ready(row_mt_sync, mb_row_in_tile,
                                      mb_col_in_tile)) {
          if (!firstpass_steal_helper_work(cpi, td)) break;
          avail = av2_fp_row_sync_available(row_mt_sync, mb_row_in_tile);
          if (avail >= mb_col_in_tile) break;
        }
        if (avail >= mb_col_in_tile) break;
        (*(enc_row_mt->sync_read_ptr))(row_mt_sync, mb_row_in_tile,
                                       mb_col_in_tile);
        avail = av2_fp_row_sync_available(row_mt_sync, mb_row_in_tile);
      }
      acquired_end_col = avail;
    }

    if (mb_col_in_tile == 0) {
      last_mv = *first_top_mv;
    }
    mb_stats->image_data_start_row = INVALID_ROW;
    int this_intra_error = firstpass_intra_prediction(
        cpi, td, this_frame, tile, mb_row, mb_col, recon_yoffset,
        recon_uvoffset, fp_block_size, qindex, mb_stats);

    if (fp_inter_pass) {
      FirstPassZeroMotionErrors zm;
      const int col_off = mb_col_in_tile * fp_block_size_width;
      firstpass_zero_motion_get(
          cpi, xd->bd, mb_row, mb_col, src_row_buf + col_off, src_row_stride,
          last_row_buf != NULL ? last_row_buf + col_off : NULL,
          last_row_stride,
          unscaled_row_buf != NULL ? unscaled_row_buf + col_off : NULL,
          unscaled_row_stride, mi_params->mb_cols, &zm);
      const int this_inter_error = firstpass_inter_prediction(
          cpi, td, last_frame, golden_frame, alt_ref_frame, mb_row, mb_col,
          recon_yoffset, recon_uvoffset, alt_ref_frame_yoffset, fp_block_size,
          this_intra_error, &raw_motion_err_sum, &raw_motion_err_sumsq,
          &raw_motion_err_count, zm.motion_error, zm.raw_motion_error,
          &best_ref_mv, &last_mv, mb_stats, &fp_search_cache);
      if (mb_col_in_tile == 0) {
        *first_top_mv = last_mv;
      }
      mb_stats->coded_error += this_inter_error;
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

    if (parallel_sync &&
        fp_row_publish_due(cpi, tile_data, mb_row, mb_row_in_tile,
                           mb_col_in_tile, mb_cols_in_tile, slice_index,
                           tile_col, rows_in_tile)) {
      (*(enc_row_mt->sync_write_ptr))(row_mt_sync, mb_row_in_tile,
                                      mb_col_in_tile, mb_cols_in_tile);
      cpi->firstpass_data.fp_row_publish_last[slice_index] = mb_col_in_tile;
    }
  }
  // Fold all row statistics on the owner, including floating terms and raw
  // motion-error moments, into one padded tile-row partial.
  FirstPassIntStats int_stats = { 0 };
  int_stats.image_data_start_row = INVALID_ROW;
  for (int k = 0; k < mb_cols_in_tile; ++k) {
    const FRAME_STATS *const mb_stat = &row_mb_stats[k];
    int_stats.intra_error += mb_stat->intra_error;
    int_stats.frame_avg_wavelet_energy += mb_stat->frame_avg_wavelet_energy;
    int_stats.coded_error += mb_stat->coded_error;
    int_stats.sr_coded_error += mb_stat->sr_coded_error;
    int_stats.tr_coded_error += mb_stat->tr_coded_error;
    int_stats.mv_count += mb_stat->mv_count;
    int_stats.inter_count += mb_stat->inter_count;
    int_stats.second_ref_count += mb_stat->second_ref_count;
    int_stats.third_ref_count += mb_stat->third_ref_count;
    int_stats.intra_skip_count += mb_stat->intra_skip_count;
    int_stats.new_mv_count += mb_stat->new_mv_count;
    int_stats.sum_in_vectors += mb_stat->sum_in_vectors;
    int_stats.sum_mvr += mb_stat->sum_mvr;
    int_stats.sum_mvc += mb_stat->sum_mvc;
    int_stats.sum_mvr_abs += mb_stat->sum_mvr_abs;
    int_stats.sum_mvc_abs += mb_stat->sum_mvc_abs;
    int_stats.sum_mvrs += mb_stat->sum_mvrs;
    int_stats.sum_mvcs += mb_stat->sum_mvcs;
    if (int_stats.image_data_start_row == INVALID_ROW &&
        mb_stat->image_data_start_row != INVALID_ROW) {
      int_stats.image_data_start_row = mb_stat->image_data_start_row;
    }
    int_stats.neutral_count += mb_stat->neutral_count;
    int_stats.intra_factor += mb_stat->intra_factor;
    int_stats.brightness_factor += mb_stat->brightness_factor;
  }
  int_stats.raw_motion_err_sum = raw_motion_err_sum;
  int_stats.raw_motion_err_sumsq = raw_motion_err_sumsq;
  int_stats.raw_motion_err_count = raw_motion_err_count;
  cpi->firstpass_data.row_int_stats[slice_index] = int_stats;

  return raw_motion_err_sum;
}

void av2_first_pass_row(AV2_COMP *cpi, ThreadData *td, TileDataEnc *tile_data,
                        int mb_row) {
  const int64_t raw_motion_err_sum =
      first_pass_row_impl(cpi, td, tile_data, mb_row);
  if (raw_motion_err_sum != 0) {
    __atomic_fetch_add(&cpi->firstpass_data.raw_motion_err_sum,
                       raw_motion_err_sum, __ATOMIC_RELAXED);
  }
}

int64_t av2_first_pass_row_raw_sum(AV2_COMP *cpi, ThreadData *td,
                                   TileDataEnc *tile_data, int mb_row) {
  return first_pass_row_impl(cpi, td, tile_data, mb_row);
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
    (void)av2_set_screen_content_options(cpi, &cm->features);
  }

  const bool compute_ds_filter =
      av2_is_shown_keyframe(cpi, cm->current_frame.frame_type);
  if (compute_ds_filter) {
    av2_set_downsample_filter_options(cpi);
  }

  // First pass coding proceeds in raster scan order with unit size of 16x16.
  const BLOCK_SIZE fp_block_size = BLOCK_16X16;

  setup_firstpass_data(cm, &cpi->firstpass_data);
  setup_firstpass_wavelet(cpi, cpi->mt_info.num_workers > 1);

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

  cm->remapped_ref_idx[LAST_FRAME_PROXY] = LAST_FRAME_PROXY;
  cm->remapped_ref_idx[GOLDEN_FRAME_PROXY] =
      (cm->seq_params.ref_frames > GOLDEN_FRAME_PROXY) ? GOLDEN_FRAME_PROXY : 0;

  const YV12_BUFFER_CONFIG *const last_frame =
      !frame_is_intra_only(cm) ? &cm->ref_frame_map[LAST_FRAME_PROXY]->buf
                               : NULL;
  YV12_BUFFER_CONFIG *const this_frame = &cm->cur_frame->buf;
  // First pass code requires valid last and new frame buffers.
  assert(this_frame != NULL);
  assert(frame_is_intra_only(cm) || (last_frame != NULL));

  av2_setup_frame_size(cpi);
  setup_firstpass_zero_motion(cpi, mt_info->num_workers > 1,
                              !frame_is_intra_only(cm), last_frame,
                              this_frame);
  // av2_setup_frame_size() may call av2_get_ref_frames(); re-pin proxies.
  cm->remapped_ref_idx[LAST_FRAME_PROXY] = LAST_FRAME_PROXY;
  cm->remapped_ref_idx[GOLDEN_FRAME_PROXY] =
      (cm->seq_params.ref_frames > GOLDEN_FRAME_PROXY) ? GOLDEN_FRAME_PROXY : 0;
  avm_clear_system_state();

  if (cpi->is_screen_content_type && cm->features.allow_intrabc) {
    av2_set_speed_features_framesize_independent(cpi, cpi->oxcf.speed);
  }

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
    cpi->firstpass_data.fp_live_workers = 0;
    first_pass_tiles(cpi);
  }

  double raw_err_stdev = 0.0;
  FRAME_STATS stats = accumulate_frame_stats(cpi, &raw_err_stdev);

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
    assign_frame_buffer_p(&cm->ref_frame_map[GOLDEN_FRAME_PROXY],
                          cm->ref_frame_map[LAST_FRAME_PROXY]);
    twopass->sr_update_lag = 1;
  } else {
    ++twopass->sr_update_lag;
  }

  avm_extend_frame_borders(this_frame, num_planes, 0);

  // The frame we just compressed now becomes the last frame.
  assign_frame_buffer_p(&cm->ref_frame_map[LAST_FRAME_PROXY], cm->cur_frame);

  // Special case for the first frame. Copy into the GF buffer as a second
  // reference.
  if (current_frame->frame_number == 0) {
    assign_frame_buffer_p(&cm->ref_frame_map[GOLDEN_FRAME_PROXY],
                          cm->ref_frame_map[LAST_FRAME_PROXY]);
  }

  print_reconstruction_frame(last_frame, current_frame->frame_number,
                             /*do_print=*/0);

  ++current_frame->frame_number;
}
