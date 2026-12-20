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

#include <stdint.h>
#include <float.h>

#include "config/avm_config.h"
#include "config/avm_dsp_rtcd.h"
#include "config/avm_scale_rtcd.h"

#include "avm/avm_codec.h"
#include "avm_ports/bitops.h"
#include "avm_ports/system_state.h"

#include "av2/common/av2_common_int.h"
#include "av2/common/enums.h"
#include "av2/common/idct.h"
#include "av2/common/reconintra.h"

#include "av2/encoder/encoder.h"
#include "av2/encoder/ethread.h"
#include "av2/encoder/encode_strategy.h"
#include "av2/encoder/hybrid_fwd_txfm.h"
#include "av2/encoder/rd.h"
#include "av2/encoder/rdopt.h"
#include "av2/encoder/reconinter_enc.h"
#include "av2/encoder/tpl_model.h"
#include "avm_mem/avm_mem.h"
#include "avm_util/avm_thread.h"

// Private adapters implemented in the TPL section of ethread.c.
void av2_tpl_run_aux_job(AV2_COMP *cpi, AVxWorkerHook hook, void *job,
                         int num_workers);
int av2_tpl_row_mt_sync_progress(AV2TplRowMultiThreadSync *tpl_row_mt_sync,
                                 int r);
void *av2_tpl_group_begin(AV2_COMP *cpi);
int av2_tpl_group_dispatch_dispenser(AV2_COMP *cpi, void *handle);
int av2_tpl_group_dispatch_aux(AV2_COMP *cpi, void *handle, AVxWorkerHook hook,
                               void *job);
int av2_tpl_group_dispatch_aux_width(AV2_COMP *cpi, void *handle,
                                     AVxWorkerHook hook, void *job,
                                     int num_workers);
void av2_tpl_group_refresh_workers(AV2_COMP *cpi, void *handle);
void av2_tpl_group_end(AV2_COMP *cpi, void *handle);
void av2_tpl_run_batch_mt(AV2_COMP *cpi, AVxWorkerHook hook, void *job,
                          int num_workers);
void av2_tpl_sync_reset(AV2TplRowMultiThreadSync *tpl_sync);
void av2_tpl_alloc(AV2TplRowMultiThreadSync *tpl_sync, AV2_COMMON *cm,
                   int mb_rows);
#define TPL_MIN_BLOCKS_PER_WORKER 32
int av2_tpl_claim_row(AV2TplRowMultiThreadSync *tpl_sync, int mi_rows,
                      int mi_height);
int av2_tpl_row_sync_ready(AV2TplRowMultiThreadSync *tpl_sync, int r, int c);
int av2_tpl_dispense_batch_hook(void *arg1, void *arg2);

static AVM_INLINE void get_quantize_error(const MACROBLOCK *x, int plane,
                                          const tran_low_t *coeff,
                                          tran_low_t *qcoeff,
                                          tran_low_t *dqcoeff, TX_SIZE tx_size,
                                          uint16_t *eob, int64_t *recon_error,
                                          int64_t *sse) {
  const struct macroblock_plane *const p = &x->plane[plane];
  const MACROBLOCKD *xd = &x->e_mbd;
  const SCAN_ORDER *const scan_order = &av2_default_scan_orders[tx_size];
  const int pix_num = tx_size_2d[tx_size];
  const int shift = tx_size == TX_32X32 ? 0 : 2;

  QUANT_PARAM quant_param;
  av2_setup_quant(tx_size, 0, AV2_XFORM_QUANT_FP, 0, &quant_param);
  av2_highbd_quantize_fp_facade(0, coeff, pix_num, p, qcoeff, dqcoeff, eob,
                                scan_order, &quant_param);
  *recon_error =
      av2_highbd_block_error(coeff, dqcoeff, pix_num, sse, xd->bd) >> shift;

  *recon_error = AVMMAX(*recon_error, 1);

  *sse = (*sse) >> shift;
  *sse = AVMMAX(*sse, 1);
}

static AVM_INLINE void set_tpl_stats_block_size(uint8_t *block_mis_log2,
                                                uint8_t *tpl_bsize_1d) {
  // tpl stats bsize: 2 means 16x16
  *block_mis_log2 = 2;
  // Block size used in tpl motion estimation
  *tpl_bsize_1d = 16;
  // MIN_TPL_BSIZE_1D = 16;
  assert(*tpl_bsize_1d >= 16);
}

void setup_tpl_buffers(AV2_COMMON *const cm, TplParams *const tpl_data,
                       int enable_tpl_model, int lag_in_frames) {
  CommonModeInfoParams *const mi_params = &cm->mi_params;
  set_tpl_stats_block_size(&tpl_data->tpl_stats_block_mis_log2,
                           &tpl_data->tpl_bsize_1d);
  const uint8_t block_mis_log2 = tpl_data->tpl_stats_block_mis_log2;
  tpl_data->border_in_pixels =
      ALIGN_POWER_OF_TWO(tpl_data->tpl_bsize_1d + 2 * AVM_INTERP_EXTEND, 5);

  for (int frame = 0; frame < MAX_LENGTH_TPL_FRAME_STATS; ++frame) {
    const int mi_cols =
        ALIGN_POWER_OF_TWO(mi_params->mi_cols, MAX_MIB_SIZE_LOG2);
    const int mi_rows =
        ALIGN_POWER_OF_TWO(mi_params->mi_rows, MAX_MIB_SIZE_LOG2);

    tpl_data->tpl_stats_buffer[frame].is_valid = 0;
    tpl_data->tpl_stats_buffer[frame].width = mi_cols >> block_mis_log2;
    tpl_data->tpl_stats_buffer[frame].height = mi_rows >> block_mis_log2;
    tpl_data->tpl_stats_buffer[frame].stride =
        tpl_data->tpl_stats_buffer[frame].width;
    tpl_data->tpl_stats_buffer[frame].mi_rows = mi_params->mi_rows;
    tpl_data->tpl_stats_buffer[frame].mi_cols = mi_params->mi_cols;
  }
  tpl_data->tpl_frame = &tpl_data->tpl_stats_buffer[REF_FRAMES + 1];

  // The TPL module is not invoked for the following cases
  // 1. enable_tpl_model is equal to 0.
  // 2. lag_in_frames is less than or equal to 1.
  // Hence, dynamic memory allocations of TPL buffers are avoided for the above
  // mentioned cases.
  if (!enable_tpl_model || lag_in_frames <= 1) return;

  for (int frame = 0; frame < MAX_LAG_BUFFERS; ++frame) {
    CHECK_MEM_ERROR(
        cm, tpl_data->tpl_stats_pool[frame],
        avm_calloc(tpl_data->tpl_stats_buffer[frame].width *
                       tpl_data->tpl_stats_buffer[frame].height,
                   sizeof(*tpl_data->tpl_stats_buffer[frame].tpl_stats_ptr)));
    if (avm_alloc_frame_buffer(
            &tpl_data->tpl_rec_pool[frame], cm->width, cm->height,
            cm->seq_params.subsampling_x, cm->seq_params.subsampling_y,
            tpl_data->border_in_pixels, cm->features.byte_alignment, false))
      avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                         "Failed to allocate frame buffer");
  }
}

static AVM_INLINE void tpl_fwd_txfm(const int16_t *src_diff, int bw,
                                    tran_low_t *coeff, TX_SIZE tx_size,
                                    int bit_depth) {
  TxfmParam txfm_param;
  txfm_param.primary_tx_type = DCT_DCT;
  txfm_param.sec_tx_type = 0;
  txfm_param.tx_size = tx_size;
  txfm_param.lossless = 0;
  txfm_param.tx_set_type = EXT_TX_SET_ALL16;
  txfm_param.use_ddt = 0;

  txfm_param.bd = bit_depth;
  av2_fwd_txfm(src_diff, coeff, bw, &txfm_param);
}

// Inverse of tpl_fwd_txfm(): always a lossy DCT_DCT with no secondary
// transform. This intentionally does not go through
// av2_inverse_transform_block(), because that derives lossless / DPCM behavior
// from xd->lossless[] and xd->mi[0], which are not set up for TPL (they hold
// stale state left over from encoding a previous frame). E.g. if the previous
// frame was lossless, it would wrongly apply a 4x4 WHT (or a DPCM inverse) to
// the TPL block.
static AVM_INLINE void tpl_inv_txfm(const tran_low_t *dqcoeff, uint16_t *dst,
                                    int dst_stride, TX_SIZE tx_size, int eob,
                                    int bit_depth) {
  if (!eob) return;
  TxfmParam txfm_param;
  memset(&txfm_param, 0, sizeof(txfm_param));
  txfm_param.primary_tx_type = DCT_DCT;
  txfm_param.sec_tx_type = 0;
  txfm_param.intra_mode = DC_PRED;
  txfm_param.tx_size = tx_size;
  txfm_param.lossless = 0;
  txfm_param.tx_set_type = EXT_TX_SET_ALL16;
  txfm_param.use_ddt = 0;
  txfm_param.eob = eob;
  txfm_param.bd = bit_depth;
  av2_highbd_inv_txfm_add(dqcoeff, dst, dst_stride, &txfm_param);
}

static AVM_INLINE void tpl_subtract_block(
    const MACROBLOCKD *xd, int rows, int cols, int16_t *diff,
    ptrdiff_t diff_stride, const uint16_t *src, ptrdiff_t src_stride,
    const uint16_t *pred, ptrdiff_t pred_stride) {
  assert(rows >= 4 && cols >= 4);
  avm_highbd_subtract_block(rows, cols, diff, diff_stride, src, src_stride,
                            pred, pred_stride, xd->bd);
}

static AVM_INLINE int64_t tpl_get_satd_cost(const MACROBLOCK *x,
                                            int16_t *src_diff, int diff_stride,
                                            const uint16_t *src, int src_stride,
                                            const uint16_t *dst, int dst_stride,
                                            tran_low_t *coeff, int bw, int bh,
                                            TX_SIZE tx_size) {
  const MACROBLOCKD *xd = &x->e_mbd;
  const int pix_num = bw * bh;

  tpl_subtract_block(xd, bh, bw, src_diff, diff_stride, src, src_stride, dst,
                     dst_stride);
  tpl_fwd_txfm(src_diff, bw, coeff, tx_size, xd->bd);
  return avm_satd(coeff, pix_num);
}

static int rate_estimator(const tran_low_t *qcoeff, int eob, TX_SIZE tx_size) {
  const SCAN_ORDER *const scan_order = &av2_default_scan_orders[tx_size];

  assert(tx_size_2d[tx_size] >= eob);
  avm_clear_system_state();
  int rate_cost = 1;

  for (int idx = 0; idx < eob; ++idx) {
    const int abs_level = abs(qcoeff[scan_order->scan[idx]]);
    rate_cost += get_msb((unsigned int)abs_level + 1u) + 1;
  }

  return (rate_cost << AV2_PROB_COST_SHIFT);
}

static AVM_INLINE void txfm_quant_rdcost(
    const MACROBLOCK *x, int16_t *src_diff, int diff_stride, uint16_t *src,
    int src_stride, uint16_t *dst, int dst_stride, tran_low_t *coeff,
    tran_low_t *qcoeff, tran_low_t *dqcoeff, int bw, int bh, TX_SIZE tx_size,
    int *rate_cost, int64_t *recon_error, int64_t *sse) {
  const MACROBLOCKD *xd = &x->e_mbd;
  uint16_t eob;
  tpl_subtract_block(xd, bh, bw, src_diff, diff_stride, src, src_stride, dst,
                     dst_stride);
  tpl_fwd_txfm(src_diff, diff_stride, coeff, tx_size, xd->bd);

  get_quantize_error(x, 0, coeff, qcoeff, dqcoeff, tx_size, &eob, recon_error,
                     sse);

  *rate_cost = rate_estimator(qcoeff, eob, tx_size);

  tpl_inv_txfm(dqcoeff, dst, dst_stride, tx_size, eob, xd->bd);
}

static uint32_t motion_estimation(AV2_COMP *cpi, MACROBLOCK *x,
                                  uint16_t *cur_frame_buf,
                                  uint16_t *ref_frame_buf, int stride,
                                  int stride_ref, BLOCK_SIZE bsize,
                                  MV center_mv, int_mv *best_mv) {
  AV2_COMMON *cm = &cpi->common;
  MACROBLOCKD *const xd = &x->e_mbd;
  TPL_SPEED_FEATURES *tpl_sf = &cpi->sf.tpl_sf;
  int step_param;
  uint32_t bestsme = UINT_MAX;
  int distortion;
  uint32_t sse;
  int cost_list[5];
  FULLPEL_MV start_mv = get_fullmv_from_mv(&center_mv);

  // Setup frame pointers
  x->plane[0].src.buf = cur_frame_buf;
  x->plane[0].src.stride = stride;
  xd->plane[0].pre[0].buf = ref_frame_buf;
  xd->plane[0].pre[0].stride = stride_ref;
  xd->mi[0]->use_amvd = 0;

  step_param = tpl_sf->reduce_first_step_size;
  const int max_search_steps = cpi->oxcf.tool_cfg.enable_high_motion
                                   ? MAX_MVSEARCH_STEPS - 2
                                   : MAX_MVSEARCH_STEPS - 4;
  step_param = AVMMIN(step_param, max_search_steps);

  const search_site_config *search_site_cfg =
      cpi->mv_search_params.search_site_cfg[SS_CFG_SRC];
  if (search_site_cfg->stride != stride_ref)
    search_site_cfg = cpi->mv_search_params.search_site_cfg[SS_CFG_LOOKAHEAD];
  assert(search_site_cfg->stride == stride_ref);

  const MvSubpelPrecision pb_mv_precision = cm->features.fr_mv_precision;
  full_pel_lower_mv_precision(&start_mv, pb_mv_precision);
  const int is_ibc_cost = 0;

  // motion search parameter depends on the prediction mode
  // Set the mode to NEWMV to make sure AMVD mvcost is not used.
  xd->mi[0]->mode = NEWMV;
  FULLPEL_MOTION_SEARCH_PARAMS full_ms_params;
  av2_make_default_fullpel_ms_params(&full_ms_params, cpi, x, bsize, &center_mv,
                                     pb_mv_precision, is_ibc_cost,

                                     search_site_cfg,
                                     /*fine_search_interval=*/0);
  SEARCH_METHODS search_method = tpl_sf->search_method;
  // MV search of flex MV precision is supported only for NSTEP or DIAMOND
  // search
  if (cpi->common.seq_params.enable_flex_mvres &&
      (search_method != NSTEP && search_method != DIAMOND))
    search_method = NSTEP;

  av2_set_mv_search_method(&full_ms_params, search_site_cfg, search_method);

  av2_full_pixel_search(start_mv, &full_ms_params, step_param,
                        cond_cost_list(cpi, cost_list), &best_mv->as_fullmv,
                        NULL);

  SUBPEL_MOTION_SEARCH_PARAMS ms_params;
  av2_make_default_subpel_ms_params(&ms_params, cpi, x, bsize, &center_mv,
                                    pb_mv_precision, 0, cost_list);
  ms_params.forced_stop = tpl_sf->subpel_force_stop;
  ms_params.var_params.subpel_search_type = USE_2_TAPS;
  ms_params.mv_cost_params.mv_cost_type = MV_COST_NONE;
  MV subpel_start_mv = get_mv_from_fullmv(&best_mv->as_fullmv);
  assert(av2_is_subpelmv_in_range(&ms_params.mv_limits, subpel_start_mv));
  bestsme = cpi->mv_search_params.find_fractional_mv_step(
      xd, cm, &ms_params, subpel_start_mv, &best_mv->as_mv, &distortion, &sse,
      NULL);

  return bestsme;
}

typedef struct {
  int_mv mv;
  int sad;
} center_mv_t;

static int compare_sad(const void *a, const void *b) {
  const int diff = ((center_mv_t *)a)->sad - ((center_mv_t *)b)->sad;
  if (diff < 0)
    return -1;
  else if (diff > 0)
    return 1;
  return 0;
}

static AVM_INLINE void sort_center_mvs(center_mv_t *center_mvs, int count) {
  int has_tie = 0;
  for (int i = 0; i < count && !has_tie; ++i) {
    for (int j = i + 1; j < count; ++j) {
      if (center_mvs[i].sad == center_mvs[j].sad) {
        has_tie = 1;
        break;
      }
    }
  }
  if (has_tie) {
    qsort(center_mvs, count, sizeof(center_mvs[0]), compare_sad);
    return;
  }
  for (int i = 1; i < count; ++i) {
    const center_mv_t key = center_mvs[i];
    int j = i - 1;
    while (j >= 0 && center_mvs[j].sad > key.sad) {
      center_mvs[j + 1] = center_mvs[j];
      --j;
    }
    center_mvs[j + 1] = key;
  }
}

static int is_alike_mv(int_mv candidate_mv, center_mv_t *center_mvs,
                       int center_mvs_count, int skip_alike_starting_mv) {
  // MV difference threshold is in 1/8 precision.
  const int mv_diff_thr[3] = { 1, (8 << 3), (16 << 3) };
  int thr = mv_diff_thr[skip_alike_starting_mv];
  int i;

  for (i = 0; i < center_mvs_count; i++) {
    if (abs(center_mvs[i].mv.as_mv.col - candidate_mv.as_mv.col) < thr &&
        abs(center_mvs[i].mv.as_mv.row - candidate_mv.as_mv.row) < thr)
      return 1;
  }

  return 0;
}

#define TPL_REF_TASK_CAP (INTER_REFS_PER_FRAME * MAX_NUM_THREADS * 2)

// Independent per-reference TPL estimation task. The descriptor captures all
// immutable source/reference/neighbor state needed by a helper lane; results
// are committed to the owning row only after the row selects the winner.
typedef struct TplRefTask {
  int state;  // 0 free, 1 pending, 2 claimed, 3 done
  int mi_row;
  int mi_col;
  BLOCK_SIZE bsize;
  TX_SIZE tx_size;
  int rf_idx;
  int bitdepth;
  int keep_zero_center;
  int refmv_count;
  center_mv_t center_mvs[4];
  const YV12_BUFFER_CONFIG *ref_frame_ptr;
  const struct scale_factors *sf;
  const uint16_t *src_mb_buffer;
  int src_stride;
  int_mv best_mv;
  int64_t inter_cost;
  int64_t pred_error;
  int ran;
} TplRefTask;

static void tpl_ref_task_run(AV2_COMP *cpi, ThreadData *td, TplRefTask *task) {
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  const CommonModeInfoParams *const mi_params = &cpi->common.mi_params;
  const BLOCK_SIZE bsize = task->bsize;
  const int bw = 4 << mi_size_wide_log2[bsize];
  const int bh = 4 << mi_size_high_log2[bsize];
  const int mi_height = mi_size_high[bsize];
  const int mi_width = mi_size_wide[bsize];
  const InterpFilter kernel = EIGHTTAP_REGULAR;

  const FullMvLimits saved_mv_limits = x->mv_limits;
  const struct buf_2d saved_src = x->plane[0].src;
  const struct buf_2d saved_pre = xd->plane[0].pre[0];
  MB_MODE_INFO **const saved_mi = xd->mi;
  const struct scale_factors *const saved_sf =
      xd->block_ref_scale_factors[0];
  const int saved_left_edge = xd->mb_to_left_edge;
  const int saved_right_edge = xd->mb_to_right_edge;
  const int saved_top_edge = xd->mb_to_top_edge;
  const int saved_bottom_edge = xd->mb_to_bottom_edge;

  MB_MODE_INFO mbmi;
  memset(&mbmi, 0, sizeof(mbmi));
  MB_MODE_INFO *mbmi_ptr = &mbmi;
  xd->mi = &mbmi_ptr;
  mbmi.sb_type[0] = bsize;
  mbmi.sb_type[1] = bsize;
  mbmi.mode = NEWMV;
  mbmi.use_amvd = 0;
  mbmi.ref_frame[0] = INTRA_FRAME;
  mbmi.ref_frame[1] = NONE_FRAME;

  x->plane[0].src.buf = (uint16_t *)task->src_mb_buffer;
  x->plane[0].src.stride = task->src_stride;
  av2_set_mv_row_limits(mi_params, &x->mv_limits,
                        task->mi_row, mi_height, cpi->tpl_data.border_in_pixels);
  av2_set_mv_col_limits(mi_params, &x->mv_limits,
                        task->mi_col, mi_width, cpi->tpl_data.border_in_pixels);
  xd->block_ref_scale_factors[0] = (struct scale_factors *)task->sf;
  xd->mb_to_left_edge = -GET_MV_SUBPEL(task->mi_col * MI_SIZE);
  xd->mb_to_right_edge =
      GET_MV_SUBPEL((mi_params->mi_cols - mi_width - task->mi_col) * MI_SIZE);
  xd->mb_to_top_edge = -GET_MV_SUBPEL(task->mi_row * MI_SIZE);
  xd->mb_to_bottom_edge =
      GET_MV_SUBPEL((mi_params->mi_rows - mi_height - task->mi_row) * MI_SIZE);

  const YV12_BUFFER_CONFIG *const ref_frame_ptr = task->ref_frame_ptr;
  const int ref_mb_offset = task->mi_row * MI_SIZE * ref_frame_ptr->y_stride +
                            task->mi_col * MI_SIZE;
  uint16_t *const ref_mb = ref_frame_ptr->y_buffer + ref_mb_offset;
  const int ref_stride = ref_frame_ptr->y_stride;

  int_mv best_rfidx_mv = { 0 };
  uint32_t bestsme = UINT32_MAX;
  if (task->keep_zero_center && task->refmv_count == 1) {
    best_rfidx_mv = task->center_mvs[0].mv;
  } else {
    for (int idx = 0; idx < task->refmv_count; ++idx) {
      int_mv this_mv;
      const uint32_t thissme = motion_estimation(
          cpi, x, (uint16_t *)task->src_mb_buffer, ref_mb, task->src_stride,
          ref_stride, bsize, task->center_mvs[idx].mv.as_mv, &this_mv);
      if (thissme < bestsme) {
        bestsme = thissme;
        best_rfidx_mv = this_mv;
      }
    }
  }

  struct buf_2d ref_buf = { NULL,
                            ref_frame_ptr->y_buffer,
                            ref_frame_ptr->y_width,
                            ref_frame_ptr->y_height,
                            ref_frame_ptr->y_crop_width,
                            ref_frame_ptr->y_crop_height,
                            ref_frame_ptr->y_stride };
  InterPredParams inter_pred_params;
  av2_init_inter_params(&inter_pred_params, bw, bh, task->mi_row * MI_SIZE,
                        task->mi_col * MI_SIZE, 0, 0, task->bitdepth, 0,
                        task->sf, &ref_buf, kernel);
  inter_pred_params.conv_params = get_conv_params(0, 0, task->bitdepth);
  av2_enc_build_one_inter_predictor(td->tpl_predictor, bw,
                                    &best_rfidx_mv.as_mv, &inter_pred_params);
  const int64_t inter_cost = tpl_get_satd_cost(
      x, td->tpl_src_diff, bw, task->src_mb_buffer, task->src_stride,
      td->tpl_predictor, bw, td->tpl_coeff, bw, bh, task->tx_size);
  task->best_mv = best_rfidx_mv;
  task->inter_cost = inter_cost;
  task->pred_error = AVMMAX(1, inter_cost);
  task->ran = 1;

  x->mv_limits = saved_mv_limits;
  x->plane[0].src = saved_src;
  xd->plane[0].pre[0] = saved_pre;
  xd->mi = saved_mi;
  xd->block_ref_scale_factors[0] = saved_sf;
  xd->mb_to_left_edge = saved_left_edge;
  xd->mb_to_right_edge = saved_right_edge;
  xd->mb_to_top_edge = saved_top_edge;
  xd->mb_to_bottom_edge = saved_bottom_edge;
}

static int tpl_ref_task_alloc(TplParams *tpl_data) {
  const int ticket =
      __atomic_fetch_add(&tpl_data->ref_task_alloc, 1, __ATOMIC_RELAXED);
  return ticket % tpl_data->ref_task_capacity;
}

static void tpl_ref_task_publish(TplParams *tpl_data, TplRefTask *task) {
  __atomic_fetch_add(&tpl_data->ref_task_pending, 1, __ATOMIC_RELAXED);
  __atomic_store_n(&task->state, 1, __ATOMIC_RELEASE);
}

static void tpl_ref_task_complete(AV2_COMP *cpi, ThreadData *td,
                                  TplParams *tpl_data, TplRefTask *task) {
  for (;;) {
    const int state = __atomic_load_n(&task->state, __ATOMIC_ACQUIRE);
    if (state == 3) break;
    if (state == 1) {
      int expected = 1;
      if (__atomic_compare_exchange_n(&task->state, &expected, 2, 0,
                                      __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        tpl_ref_task_run(cpi, td, task);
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
  __atomic_fetch_sub(&tpl_data->ref_task_pending, 1, __ATOMIC_RELAXED);
}

// A lane blocked on the TPL wavefront claims a pending reference estimation.
static int tpl_ref_steal_one(AV2_COMP *cpi, ThreadData *td) {
  TplParams *const tpl_data = &cpi->tpl_data;
  if (!tpl_data->ref_tasks_enabled || tpl_data->ref_tasks == NULL) return 0;
  if (__atomic_load_n(&tpl_data->ref_task_pending, __ATOMIC_RELAXED) <= 0)
    return 0;
  const int capacity = tpl_data->ref_task_capacity;
  for (int i = 0; i < capacity; ++i) {
    TplRefTask *const task = &tpl_data->ref_tasks[i];
    if (__atomic_load_n(&task->state, __ATOMIC_ACQUIRE) != 1) continue;
    int expected = 1;
    if (!__atomic_compare_exchange_n(&task->state, &expected, 2, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      continue;
    }
    tpl_ref_task_run(cpi, td, task);
    __atomic_store_n(&task->state, 3, __ATOMIC_RELEASE);
    return 1;
  }
  return 0;
}

static AVM_INLINE void mode_estimation(AV2_COMP *cpi, MACROBLOCK *x, int mi_row,
                                       int mi_col, BLOCK_SIZE bsize,
                                       TX_SIZE tx_size, TplDepStats *tpl_stats,
                                       TplDispenseCtx *ctx) {
  AV2_COMMON *cm = &cpi->common;
  const GF_GROUP *gf_group = &cpi->gf_group;

  MACROBLOCKD *xd = &x->e_mbd;
  TplParams *tpl_data = &cpi->tpl_data;
  const int frame_idx = ctx->frame_idx;
  TplDepFrame *tpl_frame = ctx->tpl_frame;
  const int tpl_frame_boosted = is_frame_tpl_eligible(gf_group, frame_idx);
  const uint8_t block_mis_log2 = tpl_data->tpl_stats_block_mis_log2;

  const int bw = 4 << mi_size_wide_log2[bsize];
  const int bh = 4 << mi_size_high_log2[bsize];

  const InterpFilter kernel = EIGHTTAP_REGULAR;

  int64_t best_intra_cost = INT64_MAX;
  int64_t intra_cost;
  PREDICTION_MODE best_mode = DC_PRED;

  const YV12_BUFFER_CONFIG *const cur_buf = tpl_frame->gf_picture;
  int mb_y_offset = mi_row * MI_SIZE * cur_buf->y_stride + mi_col * MI_SIZE;
  uint16_t *src_mb_buffer = cur_buf->y_buffer + mb_y_offset;
  const int src_stride = cur_buf->y_stride;

  const int dst_mb_offset =
      mi_row * MI_SIZE * tpl_frame->rec_picture->y_stride + mi_col * MI_SIZE;
  uint16_t *dst_buffer = tpl_frame->rec_picture->y_buffer + dst_mb_offset;
  const int dst_buffer_stride = tpl_frame->rec_picture->y_stride;

  // Number of pixels in a tpl block
  const int tpl_block_pels = tpl_data->tpl_bsize_1d * tpl_data->tpl_bsize_1d;
  // Reuse the worker-private scratch buffers used in mode estimation for
  // standard <=16x16 TPL blocks to avoid heap lock contention, with the
  // stack-aligned / heap fallback for larger blocks.
  ThreadData *const td = (ThreadData *)x;
  assert(&td->mb == x);
  DECLARE_ALIGNED(32, uint16_t, predictor_stk[1024]);
  DECLARE_ALIGNED(32, int16_t, src_diff_stk[1024]);
  DECLARE_ALIGNED(32, tran_low_t, coeff_stk[1024]);
  DECLARE_ALIGNED(32, tran_low_t, qcoeff_stk[1024]);
  DECLARE_ALIGNED(32, tran_low_t, dqcoeff_stk[1024]);
  DECLARE_ALIGNED(32, tran_low_t, best_coeff_stk[1024]);
  const int use_thread_scratch = tpl_block_pels <= 256 && bw * bh <= 256;
  const int use_heap = !use_thread_scratch && tpl_block_pels > 1024;
  uint16_t *predictor =
      use_thread_scratch
          ? td->tpl_predictor
          : (use_heap ? avm_memalign(32, tpl_block_pels * sizeof(uint16_t))
                      : predictor_stk);
  int16_t *src_diff =
      use_thread_scratch
          ? td->tpl_src_diff
          : (use_heap ? avm_memalign(32, tpl_block_pels * sizeof(int16_t))
                      : src_diff_stk);
  tran_low_t *coeff =
      use_thread_scratch
          ? td->tpl_coeff
          : (use_heap ? avm_memalign(32, tpl_block_pels * sizeof(tran_low_t))
                      : coeff_stk);
  tran_low_t *qcoeff =
      use_thread_scratch
          ? td->tpl_qcoeff
          : (use_heap ? avm_memalign(32, tpl_block_pels * sizeof(tran_low_t))
                      : qcoeff_stk);
  tran_low_t *dqcoeff =
      use_thread_scratch
          ? td->tpl_dqcoeff
          : (use_heap ? avm_memalign(32, tpl_block_pels * sizeof(tran_low_t))
                      : dqcoeff_stk);
  tran_low_t *best_coeff =
      use_thread_scratch
          ? td->tpl_best_coeff
          : (use_heap ? avm_memalign(32, tpl_block_pels * sizeof(tran_low_t))
                      : best_coeff_stk);
  int64_t recon_error = 1, sse = 1;

  memset(tpl_stats, 0, sizeof(*tpl_stats));

  const int mi_width = mi_size_wide[bsize];
  const int mi_height = mi_size_high[bsize];
  // Each picture owns a private MI window; concurrent dispenser pictures can
  // therefore visit the same grid coordinates without sharing mutable MBMI
  // storage. Restore the lane's shared-grid views before returning so the
  // encoding stage never observes picture-local pointers.
  MB_MODE_INFO **const saved_xd_mi = xd->mi;
  const int saved_mi_stride = xd->mi_stride;
  uint8_t *const saved_tx_type_map = xd->tx_type_map;
  const int saved_tx_type_map_stride = xd->tx_type_map_stride;
  uint8_t *const saved_cctx_type_map = xd->cctx_type_map;
  const int saved_cctx_type_map_stride = xd->cctx_type_map_stride;
  MB_MODE_INFO_EXT_FRAME *const saved_mbmi_ext_frame = x->mbmi_ext_frame;
  xd->mi_stride = TPL_PRIVATE_MI_STRIDE;
  MB_MODE_INFO **const tpl_mi_base =
      &ctx->tpl_mi_window[TPL_PRIVATE_MI_BASE_ROW * TPL_PRIVATE_MI_STRIDE];
  memset(&ctx->tpl_mi_cur, 0, sizeof(ctx->tpl_mi_cur));
  tpl_mi_base[0] = &ctx->tpl_mi_cur;
  xd->mi = tpl_mi_base;
  const int tpl_map_base = TPL_PRIVATE_MI_BASE_ROW * TPL_PRIVATE_MI_STRIDE;
  xd->tx_type_map = &ctx->tpl_tx_type_map[tpl_map_base];
  xd->tx_type_map_stride = TPL_PRIVATE_MI_STRIDE;
  xd->cctx_type_map = &ctx->tpl_cctx_type_map[tpl_map_base];
  xd->cctx_type_map_stride = TPL_PRIVATE_MI_STRIDE;
  x->mbmi_ext_frame =
      cpi->mbmi_ext_info.frame_base +
      get_mi_ext_idx(mi_row, mi_col, cm->mi_params.mi_alloc_bsize,
                     cpi->mbmi_ext_info.stride);
  set_mi_row_col(cm, xd, &xd->tile, mi_row, mi_height, mi_col, mi_width,
                 cm->mi_params.mi_rows, cm->mi_params.mi_cols, NULL);
  set_plane_n4(xd, mi_size_wide[bsize], mi_size_high[bsize], av2_num_planes(cm),
               NULL);
  xd->mi[0]->sb_type[xd->tree_type == CHROMA_PART] = bsize;
  xd->mi[0]->motion_mode = SIMPLE_TRANSLATION;

  // Intra prediction search
  xd->mi[0]->ref_frame[0] = INTRA_FRAME;

  // Pre-load the bottom left line.
  if (xd->left_available &&
      mi_row + tx_size_high_unit[tx_size] < xd->tile.mi_row_end) {
    for (int i = 0; i < bw; ++i)
      dst_buffer[(bw + i) * dst_buffer_stride - 1] =
          dst_buffer[(bw - 1) * dst_buffer_stride - 1];
  }

  // if cpi->sf.tpl_sf.prune_intra_modes is on, then search only DC_PRED,
  // H_PRED, and V_PRED
  const PREDICTION_MODE last_intra_mode =
      cpi->sf.tpl_sf.prune_intra_modes ? D45_PRED : INTRA_MODE_END;
  for (PREDICTION_MODE mode = INTRA_MODE_START; mode < last_intra_mode;
       ++mode) {
    av2_predict_intra_block(
        cm, xd, block_size_wide[bsize], block_size_high[bsize], tx_size, mode,
        0, 0, dst_buffer, dst_buffer_stride, predictor, bw, 0, 0, 0);

    intra_cost = tpl_get_satd_cost(x, src_diff, bw, src_mb_buffer, src_stride,
                                   predictor, bw, coeff, bw, bh, tx_size);
    if (intra_cost < best_intra_cost) {
      best_intra_cost = intra_cost;
      best_mode = mode;
    }
    if (mode == DC_PRED && intra_cost < (int64_t)(bw * bh)) {
      int above_span = 0;
      int left_span = 0;
      if (xd->up_available) {
        int mn = dst_buffer[-dst_buffer_stride];
        int mx = mn;
        for (int i = 1; i < bw; ++i) {
          const int v = dst_buffer[-dst_buffer_stride + i];
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
        above_span = mx - mn;
      }
      if (xd->left_available) {
        int mn = dst_buffer[-1];
        int mx = mn;
        for (int i = 1; i < bh; ++i) {
          const int v = dst_buffer[i * dst_buffer_stride - 1];
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
        left_span = mx - mn;
      }
      if (above_span <= 2 && left_span <= 2) break;
    }
  }

  // Motion compensated prediction
  xd->mi[0]->ref_frame[0] = INTRA_FRAME;

  int best_rf_idx = -1;
  int_mv best_mv;
  int64_t best_inter_cost = INT64_MAX;
  best_mv.as_int = INVALID_MV;

  const int up_available = xd->up_available;
  const int left_available = xd->left_available;
  const int up_right_available =
      up_available && mi_col + mi_width < xd->tile.mi_col_end;
  const TplDepStats *const up_tpl_stats =
      up_available ? &tpl_frame->tpl_stats_ptr[av2_tpl_ptr_pos(
                         mi_row - mi_height, mi_col, tpl_frame->stride,
                         block_mis_log2)]
                   : NULL;
  const TplDepStats *const left_tpl_stats =
      left_available ? &tpl_frame->tpl_stats_ptr[av2_tpl_ptr_pos(
                           mi_row, mi_col - mi_width, tpl_frame->stride,
                           block_mis_log2)]
                     : NULL;
  const TplDepStats *const up_right_tpl_stats =
      up_right_available ? &tpl_frame->tpl_stats_ptr[av2_tpl_ptr_pos(
                               mi_row - mi_height, mi_col + mi_width,
                               tpl_frame->stride, block_mis_log2)]
                         : NULL;

  TplRefTask results[INTER_REFS_PER_FRAME];
  TplRefTask *pool_slots[INTER_REFS_PER_FRAME];
  int ref_evaluated[INTER_REFS_PER_FRAME];
  memset(results, 0, sizeof(results));
  memset(pool_slots, 0, sizeof(pool_slots));
  memset(ref_evaluated, 0, sizeof(ref_evaluated));

  for (int rf_idx = 0; rf_idx < INTER_REFS_PER_FRAME; ++rf_idx) {
    if (ctx->ref_frame[rf_idx] == NULL ||
        ctx->src_ref_frame[rf_idx] == NULL) {
      tpl_stats->mv[rf_idx].as_int = INVALID_MV;
      continue;
    }

    const YV12_BUFFER_CONFIG *ref_frame_ptr = ctx->src_ref_frame[rf_idx];
    int ref_mb_offset =
        mi_row * MI_SIZE * ref_frame_ptr->y_stride + mi_col * MI_SIZE;
    uint16_t *ref_mb = ref_frame_ptr->y_buffer + ref_mb_offset;
    int ref_stride = ref_frame_ptr->y_stride;

    center_mv_t center_mvs[4] = { { { 0 }, INT_MAX },
                                  { { 0 }, INT_MAX },
                                  { { 0 }, INT_MAX },
                                  { { 0 }, INT_MAX } };
    int refmv_count = 1;
    int idx;
    int keep_zero_center = 0;

    if (up_tpl_stats != NULL) {
      if (!is_alike_mv(up_tpl_stats->mv[rf_idx], center_mvs, refmv_count,
                       cpi->sf.tpl_sf.skip_alike_starting_mv)) {
        center_mvs[refmv_count].mv.as_int = up_tpl_stats->mv[rf_idx].as_int;
        ++refmv_count;
      }
    }

    if (left_tpl_stats != NULL) {
      if (!is_alike_mv(left_tpl_stats->mv[rf_idx], center_mvs, refmv_count,
                       cpi->sf.tpl_sf.skip_alike_starting_mv)) {
        center_mvs[refmv_count].mv.as_int = left_tpl_stats->mv[rf_idx].as_int;
        ++refmv_count;
      }
    }

    if (up_right_tpl_stats != NULL) {
      if (!is_alike_mv(up_right_tpl_stats->mv[rf_idx], center_mvs, refmv_count,
                       cpi->sf.tpl_sf.skip_alike_starting_mv)) {
        center_mvs[refmv_count].mv.as_int =
            up_right_tpl_stats->mv[rf_idx].as_int;
        ++refmv_count;
      }
    }

    // Prune starting mvs
    if (cpi->sf.tpl_sf.prune_starting_mv) {
      // Get each center mv's sad.
      if (refmv_count == 4) {
        const uint16_t *ref_ptrs[4];
        for (idx = 0; idx < 4; ++idx) {
          FULLPEL_MV mv = get_fullmv_from_mv(&center_mvs[idx].mv.as_mv);
          clamp_fullmv(&mv, &x->mv_limits);
          ref_ptrs[idx] = &ref_mb[mv.row * ref_stride + mv.col];
        }
        unsigned int sads[4];
        cpi->fn_ptr[bsize].sdx4df(src_mb_buffer, src_stride, ref_ptrs,
                                  ref_stride, sads);
        for (idx = 0; idx < 4; ++idx) center_mvs[idx].sad = (int)sads[idx];
      } else {
        for (idx = 0; idx < refmv_count; ++idx) {
          FULLPEL_MV mv = get_fullmv_from_mv(&center_mvs[idx].mv.as_mv);
          clamp_fullmv(&mv, &x->mv_limits);
          center_mvs[idx].sad = (int)cpi->fn_ptr[bsize].sdf(
              src_mb_buffer, src_stride,
              &ref_mb[mv.row * ref_stride + mv.col], ref_stride);
        }
      }

      // In stable areas the zero center and all neighboring candidates
      // collapse to one center with a very small SAD. Retain it without a
      // motion search; boosted frames keep the full search.
      if (refmv_count == 1 && !tpl_frame_boosted &&
          center_mvs[0].sad * 2 < bw * bh) {
        keep_zero_center = 1;
      }
      // Rank center_mv using sad.
      if (refmv_count > 1) {
        sort_center_mvs(center_mvs, refmv_count);
      }
      refmv_count = AVMMIN(4 - cpi->sf.tpl_sf.prune_starting_mv, refmv_count);
      // Further reduce number of refmv based on sad difference.
      if (refmv_count > 1) {
        int last_sad = center_mvs[refmv_count - 1].sad;
        int second_to_last_sad = center_mvs[refmv_count - 2].sad;
        if ((last_sad - second_to_last_sad) * 5 > second_to_last_sad)
          refmv_count--;
      }
    }

    TplRefTask *const task = &results[rf_idx];
    task->mi_row = mi_row;
    task->mi_col = mi_col;
    task->bsize = bsize;
    task->tx_size = tx_size;
    task->rf_idx = rf_idx;
    task->bitdepth = xd->bd;
    task->keep_zero_center = keep_zero_center;
    task->refmv_count = refmv_count;
    memcpy(task->center_mvs, center_mvs, sizeof(center_mvs));
    task->ref_frame_ptr = ref_frame_ptr;
    task->sf = &ctx->sf;
    task->src_mb_buffer = src_mb_buffer;
    task->src_stride = src_stride;
    task->best_mv.as_int = 0;
    task->inter_cost = 0;
    task->pred_error = 0;
    task->ran = 0;
    task->state = 0;
    ref_evaluated[rf_idx] = 1;

    TplRefTask *slot_task = NULL;
    if (tpl_data->ref_tasks_enabled && tpl_data->ref_tasks != NULL) {
      for (int tries = 0; tries < 4; ++tries) {
        const int slot = tpl_ref_task_alloc(tpl_data);
        TplRefTask *const cand = &tpl_data->ref_tasks[slot];
        if (__atomic_load_n(&cand->state, __ATOMIC_ACQUIRE) == 0) {
          slot_task = cand;
          break;
        }
      }
    }
    if (slot_task != NULL) {
      *slot_task = *task;
      slot_task->state = 0;
      pool_slots[rf_idx] = slot_task;
      tpl_ref_task_publish(tpl_data, slot_task);
    } else {
      // No spare task slot (or serial execution): evaluate inline on the row.
      tpl_ref_task_run(cpi, td, task);
    }
  }

  for (int rf_idx = 0; rf_idx < INTER_REFS_PER_FRAME; ++rf_idx) {
    if (!ref_evaluated[rf_idx]) continue;
    TplRefTask *res = &results[rf_idx];
    if (pool_slots[rf_idx] != NULL) {
      tpl_ref_task_complete(cpi, td, tpl_data, pool_slots[rf_idx]);
      *res = *pool_slots[rf_idx];
    }
    tpl_stats->mv[rf_idx].as_int = res->best_mv.as_int;
    tpl_stats->pred_error[rf_idx] = res->pred_error;
    if (res->inter_cost < best_inter_cost) {
      best_inter_cost = res->inter_cost;
      best_rf_idx = rf_idx;
      best_mv = res->best_mv;
      if (best_inter_cost < best_intra_cost) {
        best_mode = NEWMV;
        xd->mi[0]->ref_frame[0] = best_rf_idx;
        xd->mi[0]->mv[0].as_int = best_mv.as_int;
      }
    }
  }

  // Reconstruct the winning inter residual once on the owning row using the
  // source reference buffer for rate/distortion accounting.
  uint16_t best_eob = 0;
  int best_rate_cost = 0;
  if (best_inter_cost < INT64_MAX) {
    const YV12_BUFFER_CONFIG *const src_ref = ctx->src_ref_frame[best_rf_idx];
    struct buf_2d ref_buf = { NULL,
                              src_ref->y_buffer,
                              src_ref->y_width,
                              src_ref->y_height,
                              src_ref->y_crop_width,
                              src_ref->y_crop_height,
                              src_ref->y_stride };
    InterPredParams inter_pred_params;
    av2_init_inter_params(&inter_pred_params, bw, bh, mi_row * MI_SIZE,
                          mi_col * MI_SIZE, 0, 0, xd->bd, 0, &ctx->sf,
                          &ref_buf, kernel);
    inter_pred_params.conv_params = get_conv_params(0, 0, xd->bd);
    av2_enc_build_one_inter_predictor(predictor, bw, &best_mv.as_mv,
                                      &inter_pred_params);
    (void)tpl_get_satd_cost(x, src_diff, bw, src_mb_buffer, src_stride,
                            predictor, bw, best_coeff, bw, bh, tx_size);
    get_quantize_error(x, 0, best_coeff, qcoeff, dqcoeff, tx_size, &best_eob,
                       &recon_error, &sse);
    best_rate_cost = rate_estimator(qcoeff, best_eob, tx_size);
    tpl_stats->srcrf_rate = best_rate_cost << TPL_DEP_COST_SCALE_LOG2;
  }

  best_intra_cost = AVMMAX(best_intra_cost, 1);
  best_inter_cost = AVMMIN(best_intra_cost, best_inter_cost);
  tpl_stats->inter_cost = best_inter_cost << TPL_DEP_COST_SCALE_LOG2;
  tpl_stats->intra_cost = best_intra_cost << TPL_DEP_COST_SCALE_LOG2;

  tpl_stats->srcrf_dist = recon_error << (TPL_DEP_COST_SCALE_LOG2);

  // Final encode
  if (is_inter_mode(best_mode)) {
    const YV12_BUFFER_CONFIG *ref_frame_ptr = ctx->ref_frame[best_rf_idx];
    InterPredParams inter_pred_params;
    struct buf_2d ref_buf = { NULL,
                              ref_frame_ptr->y_buffer,
                              ref_frame_ptr->y_width,
                              ref_frame_ptr->y_height,
                              ref_frame_ptr->y_crop_width,
                              ref_frame_ptr->y_crop_height,
                              ref_frame_ptr->y_stride };
    av2_init_inter_params(&inter_pred_params, bw, bh, mi_row * MI_SIZE,
                          mi_col * MI_SIZE, 0, 0, xd->bd, 0, &ctx->sf,
                          &ref_buf, kernel);
    inter_pred_params.conv_params = get_conv_params(0, 0, xd->bd);
    av2_enc_build_one_inter_predictor(dst_buffer, dst_buffer_stride,
                                      &best_mv.as_mv, &inter_pred_params);
  } else {
    av2_predict_intra_block(cm, xd, block_size_wide[bsize],
                            block_size_high[bsize], tx_size, best_mode, 0, 0,
                            dst_buffer, dst_buffer_stride, dst_buffer,
                            dst_buffer_stride, 0, 0, 0);
  }

  int rate_cost;
  if (is_inter_mode(best_mode) &&
      ctx->ref_frame[best_rf_idx] == ctx->src_ref_frame[best_rf_idx]) {
    rate_cost = best_rate_cost;
    tpl_inv_txfm(dqcoeff, dst_buffer, dst_buffer_stride, tx_size, best_eob,
                 xd->bd);
  } else {
    txfm_quant_rdcost(x, src_diff, bw, src_mb_buffer, src_stride, dst_buffer,
                      dst_buffer_stride, coeff, qcoeff, dqcoeff, bw, bh,
                      tx_size, &rate_cost, &recon_error, &sse);
  }

  tpl_stats->recrf_dist = recon_error << (TPL_DEP_COST_SCALE_LOG2);
  tpl_stats->recrf_rate = rate_cost << TPL_DEP_COST_SCALE_LOG2;
  if (!is_inter_mode(best_mode)) {
    tpl_stats->srcrf_dist = recon_error << (TPL_DEP_COST_SCALE_LOG2);
    tpl_stats->srcrf_rate = rate_cost << (TPL_DEP_COST_SCALE_LOG2);
  }
  tpl_stats->recrf_dist = AVMMAX(tpl_stats->srcrf_dist, tpl_stats->recrf_dist);
  tpl_stats->recrf_rate = AVMMAX(tpl_stats->srcrf_rate, tpl_stats->recrf_rate);

  if (best_rf_idx >= 0) {
    tpl_stats->mv[best_rf_idx].as_int = best_mv.as_int;
    tpl_stats->ref_frame_index = best_rf_idx;
  }

  for (int idy = 0; idy < mi_height; ++idy) {
    for (int idx = 0; idx < mi_width; ++idx) {
      if ((xd->mb_to_right_edge >> (3 + MI_SIZE_LOG2)) + mi_width > idx &&
          (xd->mb_to_bottom_edge >> (3 + MI_SIZE_LOG2)) + mi_height > idy) {
        xd->mi[idx + idy * xd->mi_stride] = xd->mi[0];
      }
    }
  }
  xd->mi = saved_xd_mi;
  xd->mi_stride = saved_mi_stride;
  xd->tx_type_map = saved_tx_type_map;
  xd->tx_type_map_stride = saved_tx_type_map_stride;
  xd->cctx_type_map = saved_cctx_type_map;
  xd->cctx_type_map_stride = saved_cctx_type_map_stride;
  x->mbmi_ext_frame = saved_mbmi_ext_frame;
  // Free temporary buffers if heap-allocated.
  if (use_heap) {
    avm_free(predictor);
    avm_free(src_diff);
    avm_free(coeff);
    avm_free(qcoeff);
    avm_free(dqcoeff);
    avm_free(best_coeff);
  }
}

static AVM_INLINE int round_floor_log2(int ref_pos, int log2) {
  if (ref_pos < 0) return -(((-ref_pos - 1) >> log2) + 1);
  return ref_pos >> log2;
}

int av2_tpl_ptr_pos(int mi_row, int mi_col, int stride, uint8_t right_shift) {
  return (mi_row >> right_shift) * stride + (mi_col >> right_shift);
}

static int64_t delta_rate_cost(int64_t delta_rate, int64_t recrf_dist,
                               int64_t srcrf_dist, int pix_num) {
  double beta = (double)srcrf_dist / recrf_dist;
  int64_t rate_cost = delta_rate;

  if (srcrf_dist <= 128) return rate_cost;

  double dr =
      (double)(delta_rate >> (TPL_DEP_COST_SCALE_LOG2 + AV2_PROB_COST_SHIFT)) /
      pix_num;

  double log_den = log(beta) / log(2.0) + 2.0 * dr;

  if (log_den > log(10.0) / log(2.0)) {
    rate_cost = (int64_t)((log(1.0 / beta) * pix_num) / log(2.0) / 2.0);
    rate_cost <<= (TPL_DEP_COST_SCALE_LOG2 + AV2_PROB_COST_SHIFT);
    return rate_cost;
  }

  double num = pow(2.0, log_den);
  double den = num * beta + (1 - beta) * beta;

  rate_cost = (int64_t)((pix_num * log(num / den)) / log(2.0) / 2.0);

  rate_cost <<= (TPL_DEP_COST_SCALE_LOG2 + AV2_PROB_COST_SHIFT);

  return rate_cost;
}

static AVM_INLINE void tpl_model_update_b(TplParams *const tpl_data, int mi_row,
                                          int mi_col, const BLOCK_SIZE bsize,
                                          int frame_idx) {
  TplDepFrame *tpl_frame_ptr = &tpl_data->tpl_frame[frame_idx];
  TplDepStats *tpl_ptr = tpl_frame_ptr->tpl_stats_ptr;
  TplDepFrame *tpl_frame = tpl_data->tpl_frame;
  const uint8_t block_mis_log2 = tpl_data->tpl_stats_block_mis_log2;
  TplDepStats *tpl_stats_ptr = &tpl_ptr[av2_tpl_ptr_pos(
      mi_row, mi_col, tpl_frame->stride, block_mis_log2)];

  if (tpl_stats_ptr->ref_frame_index < 0) return;
  const int ref_frame_index = tpl_stats_ptr->ref_frame_index;
  TplDepFrame *ref_tpl_frame =
      &tpl_frame[tpl_frame[frame_idx].ref_map_index[ref_frame_index]];
  TplDepStats *ref_stats_ptr = ref_tpl_frame->tpl_stats_ptr;

  if (tpl_frame[frame_idx].ref_map_index[ref_frame_index] < 0) return;

  const FULLPEL_MV full_mv =
      get_fullmv_from_mv(&tpl_stats_ptr->mv[ref_frame_index].as_mv);
  const int ref_pos_row = mi_row * MI_SIZE + full_mv.row;
  const int ref_pos_col = mi_col * MI_SIZE + full_mv.col;

  const int bw_log2 = mi_size_wide_log2[bsize] + 2;
  const int bh_log2 = mi_size_high_log2[bsize] + 2;
  const int bw = 1 << bw_log2;
  const int bh = 1 << bh_log2;
  const int mi_height = mi_size_high[bsize];
  const int mi_width = mi_size_wide[bsize];
  const int pix_num = bw * bh;

  // top-left on grid block location in pixel
  const int grid_mi_row_base = round_floor_log2(ref_pos_row, bh_log2);
  const int grid_mi_col_base = round_floor_log2(ref_pos_col, bw_log2);
  const int grid_pos_row_base = grid_mi_row_base << bh_log2;
  const int grid_pos_col_base = grid_mi_col_base << bw_log2;
  const int dx = ref_pos_col - grid_pos_col_base;
  const int dy = ref_pos_row - grid_pos_row_base;
  int block;

  int64_t cur_dep_dist = tpl_stats_ptr->recrf_dist - tpl_stats_ptr->srcrf_dist;
  int64_t mc_dep_dist = (int64_t)(tpl_stats_ptr->mc_dep_dist *
                                  ((double)(tpl_stats_ptr->recrf_dist -
                                            tpl_stats_ptr->srcrf_dist) /
                                   tpl_stats_ptr->recrf_dist));
  int64_t delta_rate = tpl_stats_ptr->recrf_rate - tpl_stats_ptr->srcrf_rate;
  int64_t mc_dep_rate =
      delta_rate_cost(tpl_stats_ptr->mc_dep_rate, tpl_stats_ptr->recrf_dist,
                      tpl_stats_ptr->srcrf_dist, pix_num);

  if (dx == 0 && dy == 0) {
    // Both reference offsets are cell-aligned: only the first grid cell has
    // a non-zero overlap (the full pix_num); the other three have zero area.
    if (grid_pos_row_base >= 0 &&
        grid_pos_row_base < ref_tpl_frame->mi_rows * MI_SIZE &&
        grid_pos_col_base >= 0 &&
        grid_pos_col_base < ref_tpl_frame->mi_cols * MI_SIZE) {
      const int ref_mi_row = grid_mi_row_base * mi_height;
      const int ref_mi_col = grid_mi_col_base * mi_width;
      const int step = 1 << block_mis_log2;
      const int overlap_area = bw * bh;
      for (int idy = 0; idy < mi_height; idy += step) {
        for (int idx = 0; idx < mi_width; idx += step) {
          TplDepStats *des_stats = &ref_stats_ptr[av2_tpl_ptr_pos(
              ref_mi_row + idy, ref_mi_col + idx, ref_tpl_frame->stride,
              block_mis_log2)];
          des_stats->mc_dep_dist +=
              ((cur_dep_dist + mc_dep_dist) * overlap_area) / pix_num;
          des_stats->mc_dep_rate +=
              ((delta_rate + mc_dep_rate) * overlap_area) / pix_num;
        }
      }
    }
    return;
  }

  const int overlap_col[2] = { bw - dx, dx };
  const int overlap_row[2] = { bh - dy, dy };

  for (block = 0; block < 4; ++block) {
    const int grid_pos_row = grid_pos_row_base + bh * (block >> 1);
    const int grid_pos_col = grid_pos_col_base + bw * (block & 0x01);

    if (grid_pos_row >= 0 && grid_pos_row < ref_tpl_frame->mi_rows * MI_SIZE &&
        grid_pos_col >= 0 && grid_pos_col < ref_tpl_frame->mi_cols * MI_SIZE) {
      const int overlap_area =
          overlap_col[block & 0x01] * overlap_row[block >> 1];
      const int ref_mi_row = (grid_mi_row_base + (block >> 1)) * mi_height;
      const int ref_mi_col = (grid_mi_col_base + (block & 0x01)) * mi_width;
      const int step = 1 << block_mis_log2;

      for (int idy = 0; idy < mi_height; idy += step) {
        for (int idx = 0; idx < mi_width; idx += step) {
          TplDepStats *des_stats = &ref_stats_ptr[av2_tpl_ptr_pos(
              ref_mi_row + idy, ref_mi_col + idx, ref_tpl_frame->stride,
              block_mis_log2)];
          des_stats->mc_dep_dist +=
              ((cur_dep_dist + mc_dep_dist) * overlap_area) / pix_num;
          des_stats->mc_dep_rate +=
              ((delta_rate + mc_dep_rate) * overlap_area) / pix_num;

          assert(overlap_area >= 0);
        }
      }
    }
  }
}

static AVM_INLINE void tpl_model_update(TplParams *const tpl_data, int mi_row,
                                        int mi_col, const BLOCK_SIZE bsize,
                                        int frame_idx) {
  const int mi_height = mi_size_high[bsize];
  const int mi_width = mi_size_wide[bsize];
  const int step = 1 << tpl_data->tpl_stats_block_mis_log2;
  const BLOCK_SIZE tpl_stats_block_size =
      convert_length_to_bsize(MI_SIZE << tpl_data->tpl_stats_block_mis_log2);

  for (int idy = 0; idy < mi_height; idy += step) {
    for (int idx = 0; idx < mi_width; idx += step) {
      tpl_model_update_b(tpl_data, mi_row + idy, mi_col + idx,
                         tpl_stats_block_size, frame_idx);
    }
  }
}

static AVM_INLINE void tpl_model_store(TplDepStats *tpl_stats_ptr, int mi_row,
                                       int mi_col, BLOCK_SIZE bsize, int stride,
                                       const TplDepStats *src_stats,
                                       uint8_t block_mis_log2) {
  const int mi_height = mi_size_high[bsize];
  const int mi_width = mi_size_wide[bsize];
  const int step = 1 << block_mis_log2;

  int64_t intra_cost = src_stats->intra_cost / (mi_height * mi_width);
  int64_t inter_cost = src_stats->inter_cost / (mi_height * mi_width);
  int64_t srcrf_dist = src_stats->srcrf_dist / (mi_height * mi_width);
  int64_t recrf_dist = src_stats->recrf_dist / (mi_height * mi_width);
  int64_t srcrf_rate = src_stats->srcrf_rate / (mi_height * mi_width);
  int64_t recrf_rate = src_stats->recrf_rate / (mi_height * mi_width);

  intra_cost = AVMMAX(1, intra_cost);
  inter_cost = AVMMAX(1, inter_cost);
  srcrf_dist = AVMMAX(1, srcrf_dist);
  recrf_dist = AVMMAX(1, recrf_dist);
  srcrf_rate = AVMMAX(1, srcrf_rate);
  recrf_rate = AVMMAX(1, recrf_rate);

  for (int idy = 0; idy < mi_height; idy += step) {
    TplDepStats *tpl_ptr = &tpl_stats_ptr[av2_tpl_ptr_pos(
        mi_row + idy, mi_col, stride, block_mis_log2)];
    for (int idx = 0; idx < mi_width; idx += step) {
      tpl_ptr->intra_cost = intra_cost;
      tpl_ptr->inter_cost = inter_cost;
      tpl_ptr->srcrf_dist = srcrf_dist;
      tpl_ptr->recrf_dist = recrf_dist;
      tpl_ptr->srcrf_rate = srcrf_rate;
      tpl_ptr->recrf_rate = recrf_rate;
      memcpy(tpl_ptr->mv, src_stats->mv, sizeof(tpl_ptr->mv));
      memcpy(tpl_ptr->pred_error, src_stats->pred_error,
             sizeof(tpl_ptr->pred_error));
      tpl_ptr->ref_frame_index = src_stats->ref_frame_index;
      ++tpl_ptr;
    }
  }
}

// Reset the ref and source frame pointers of tpl_data.
static AVM_INLINE void tpl_reset_src_ref_frames(TplParams *tpl_data) {
  for (int i = 0; i < INTER_REFS_PER_FRAME; ++i) {
    tpl_data->ref_frame[i] = NULL;
    tpl_data->src_ref_frame[i] = NULL;
  }
}

static AVM_INLINE int get_gop_length(const GF_GROUP *gf_group) {
  int gop_length = AVMMIN(gf_group->size, MAX_TPL_FRAME_IDX - 1);
  return gop_length;
}

#define TPL_MAX_CONCURRENT_PICTURES 4

typedef struct TplDispenseBatch {
  AV2_COMP *cpi;
  TplDispenseCtx *ctxs[TPL_MAX_CONCURRENT_PICTURES];
  int lane_ctx[MAX_NUM_THREADS];
  int num_pictures;
  int total_lanes;
} TplDispenseBatch;

// Configure the shared frame-level quantization and motion-cost state once per
// TPL setup. Individual pictures keep their own reference pointers, scaling
// factors, row progress and row tickets in TplDispenseCtx descriptors.
static void setup_tpl_quant_context(AV2_COMP *cpi, int pframe_qindex) {
  TplParams *const tpl_data = &cpi->tpl_data;
  AV2_COMMON *const cm = &cpi->common;
  ThreadData *const td = &cpi->td;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  tpl_data->frame_idx = 0;
  tpl_reset_src_ref_frames(tpl_data);
  av2_tile_init(&xd->tile, cm, 0, 0);
  xd->tile.mi_row_end = cm->mi_params.mi_rows;
  xd->tile.mi_col_end = cm->mi_params.mi_cols;

  // Legacy default scaling factor for any compatibility caller.
  av2_setup_scale_factors_for_frame(&tpl_data->sf, cm->width, cm->height,
                                    cm->width, cm->height);
  xd->block_ref_scale_factors[0] = &tpl_data->sf;

  int rdmult = (int)av2_compute_rd_mult(cpi, pframe_qindex);
  if (rdmult < 1) rdmult = 1;
  MvCosts *const mv_costs = &x->mv_costs;
  av2_set_error_per_bit(mv_costs, rdmult);
  av2_set_sad_per_bit(cpi, mv_costs, pframe_qindex);
  av2_fill_mv_costs(cm->fc, cm->features.cur_frame_force_integer_mv,
                    cm->features.fr_mv_precision, mv_costs);
  cm->quant_params.base_qindex = pframe_qindex;
  // av2_frame_init_quantizer() reads xd->mi[0]->segment_id; the controller's
  // live MI grid may not be installed at this point in the encode pipeline.
  MB_MODE_INFO tpl_quant_mbmi;
  memset(&tpl_quant_mbmi, 0, sizeof(tpl_quant_mbmi));
  MB_MODE_INFO *tpl_quant_mbmi_ptr = &tpl_quant_mbmi;
  MB_MODE_INFO **const saved_xd_mi = xd->mi;
  xd->mi = &tpl_quant_mbmi_ptr;
  av2_frame_init_quantizer(cpi);
  xd->mi = saved_xd_mi;
}

static void init_tpl_dispense_ctx(AV2_COMP *cpi, TplDispenseCtx *ctx,
                                  int frame_idx, int pframe_qindex) {
  TplParams *const tpl_data = &cpi->tpl_data;
  TplDepFrame *const tpl_frame = &tpl_data->tpl_frame[frame_idx];
  const YV12_BUFFER_CONFIG *const this_frame = tpl_frame->gf_picture;
  GF_GROUP *const gf_group = &cpi->gf_group;
  const int ref_pruning_enabled = is_frame_eligible_for_ref_pruning(
      gf_group, cpi->sf.inter_sf.selective_ref_frame,
      cpi->sf.tpl_sf.prune_ref_frames_in_tpl, frame_idx);
  const int gop_length = get_gop_length(gf_group);
  AV2_COMMON *const cm = &cpi->common;

  memset(ctx, 0, sizeof(*ctx));
  for (int i = 0; i < TPL_PRIVATE_MI_ROWS * TPL_PRIVATE_MI_STRIDE; ++i) {
    ctx->tpl_mi_window[i] = &ctx->tpl_mi_neighbor;
  }
  ctx->frame_idx = frame_idx;
  ctx->tpl_frame = tpl_frame;
  av2_setup_scale_factors_for_frame(
      &ctx->sf, this_frame->y_crop_width, this_frame->y_crop_height,
      this_frame->y_crop_width, this_frame->y_crop_height);

  for (int idx = 0; idx < INTER_REFS_PER_FRAME; ++idx) {
    TplDepFrame *const tpl_ref_frame =
        &tpl_data->tpl_frame[tpl_frame->ref_map_index[idx]];
    ctx->ref_frame[idx] = tpl_ref_frame->rec_picture;
    ctx->src_ref_frame[idx] = tpl_ref_frame->gf_picture;
  }

  // Skip motion estimation w.r.t. reference frames which are not considered
  // in RD search, using the selective_ref_frame speed feature.
  if (ref_pruning_enabled && (frame_idx < gop_length)) {
    for (int idx = 0; idx < cm->ref_frames_info.num_total_refs; ++idx) {
      const MV_REFERENCE_FRAME refs[2] = { idx, NONE_FRAME };
      if (prune_ref_by_selective_ref_frame(cpi, NULL, refs)) {
        ctx->ref_frame[idx] = NULL;
      }
    }
  }

  tpl_frame->is_valid = 1;
  ctx->base_qindex = pframe_qindex;
  ctx->base_rdmult =
      av2_compute_rd_mult_based_on_qindex(cpi, pframe_qindex) / 6;
  tpl_frame->base_rdmult = ctx->base_rdmult;
}

static void tpl_dispense_row_ctx(AV2_COMP *cpi, MACROBLOCK *x, int mi_row,
                                 BLOCK_SIZE bsize, TX_SIZE tx_size,
                                 TplDispenseCtx *ctx) {
  AV2_COMMON *const cm = &cpi->common;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2TplRowMultiThreadInfo *const tpl_row_mt = &mt_info->tpl_row_mt;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int mi_width = mi_size_wide[bsize];
  TplParams *const tpl_data = &cpi->tpl_data;
  TplDepFrame *const tpl_frame = ctx->tpl_frame;
  MACROBLOCKD *const xd = &x->e_mbd;
  ThreadData *const td = (ThreadData *)x;
  assert(&td->mb == x);
  AV2TplRowMultiThreadSync *const sync = ctx->sync;

  const int tplb_cols_in_tile =
      ROUND_POWER_OF_TWO(mi_params->mi_cols, mi_size_wide_log2[bsize]);
  const int tplb_row = ROUND_POWER_OF_TWO(mi_row, mi_size_high_log2[bsize]);
  const int parallel_sync =
      tpl_row_mt->sync_read_ptr == av2_tpl_row_mt_sync_read;
  const int sync_range = sync != NULL ? sync->sync_range : 1;
  int acquired_col = -1;
  const struct scale_factors *const saved_block_sf =
      xd->block_ref_scale_factors[0];

  xd->block_ref_scale_factors[0] = &ctx->sf;
  for (int mi_col = 0, tplb_col_in_tile = 0; mi_col < mi_params->mi_cols;
       mi_col += mi_width, tplb_col_in_tile++) {
    if (parallel_sync && sync != NULL) {
      if (tplb_row > 0 && tplb_col_in_tile + sync_range > acquired_col) {
        if (!av2_tpl_row_sync_ready(sync, tplb_row, tplb_col_in_tile)) {
          while (!av2_tpl_row_sync_ready(sync, tplb_row, tplb_col_in_tile) &&
                 tpl_ref_steal_one(cpi, td)) {
          }
        }
        (*tpl_row_mt->sync_read_ptr)(sync, tplb_row, tplb_col_in_tile);
        acquired_col = av2_tpl_row_mt_sync_progress(sync, tplb_row);
      }
    } else if (sync != NULL) {
      (*tpl_row_mt->sync_read_ptr)(sync, tplb_row, tplb_col_in_tile);
    }
    TplDepStats tpl_stats;

    // Motion estimation column boundary
    av2_set_mv_col_limits(mi_params, &x->mv_limits, mi_col, mi_width,
                          tpl_data->border_in_pixels);
    xd->mb_to_left_edge = -GET_MV_SUBPEL(mi_col * MI_SIZE);
    xd->mb_to_right_edge =
        GET_MV_SUBPEL((mi_params->mi_cols - mi_width - mi_col) * MI_SIZE);
    mode_estimation(cpi, x, mi_row, mi_col, bsize, tx_size, &tpl_stats, ctx);

    // Motion flow dependency dispenser.
    tpl_model_store(tpl_frame->tpl_stats_ptr, mi_row, mi_col, bsize,
                    tpl_frame->stride, &tpl_stats,
                    tpl_data->tpl_stats_block_mis_log2);
    if (sync != NULL) {
      (*tpl_row_mt->sync_write_ptr)(sync, tplb_row, tplb_col_in_tile,
                                    tplb_cols_in_tile);
    }
  }
  xd->block_ref_scale_factors[0] = saved_block_sf;
}

// Legacy single-picture wrapper retained for external callers.
void av2_mc_flow_dispenser_row(AV2_COMP *cpi, MACROBLOCK *x, int mi_row,
                               BLOCK_SIZE bsize, TX_SIZE tx_size) {
  TplParams *const tpl_data = &cpi->tpl_data;
  TplDispenseCtx ctx;
  memset(&ctx, 0, sizeof(ctx));
  ctx.frame_idx = tpl_data->frame_idx;
  ctx.tpl_frame = &tpl_data->tpl_frame[ctx.frame_idx];
  ctx.sf = tpl_data->sf;
  for (int i = 0; i < INTER_REFS_PER_FRAME; ++i) {
    ctx.ref_frame[i] = tpl_data->ref_frame[i];
    ctx.src_ref_frame[i] = tpl_data->src_ref_frame[i];
  }
  ctx.sync = &tpl_data->tpl_mt_sync;
  tpl_dispense_row_ctx(cpi, x, mi_row, bsize, tx_size, &ctx);
}

// Run one assigned picture's row tickets on this lane.
int av2_tpl_dispense_batch_hook(void *arg1, void *arg2) {
  TplDispenseBatch *const batch = (TplDispenseBatch *)arg2;
  AV2_COMP *const cpi = batch->cpi;
  AV2_COMMON *const cm = &cpi->common;
  EncWorkerData *const wd = (EncWorkerData *)arg1;
  ThreadData *const td = wd != NULL ? wd->td : &cpi->td;
  const int lane = wd != NULL ? wd->thread_id : 0;
  if (lane < 0 || lane >= batch->total_lanes) return 1;
  const int pic = batch->lane_ctx[lane];
  if (pic < 0 || pic >= batch->num_pictures) return 1;
  TplDispenseCtx *const ctx = batch->ctxs[pic];
  if (ctx == NULL || ctx->sync == NULL) return 1;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  CommonModeInfoParams *const mi_params = &cm->mi_params;
  const BLOCK_SIZE bsize =
      convert_length_to_bsize(cpi->tpl_data.tpl_bsize_1d);
  const TX_SIZE tx_size = max_txsize_lookup[bsize];
  const int mi_height = mi_size_high[bsize];
  for (;;) {
    const int tpl_row =
        av2_tpl_claim_row(ctx->sync, mi_params->mi_rows, mi_height);
    if (tpl_row < 0) break;
    const int mi_row = tpl_row * mi_height;
    av2_set_mv_row_limits(mi_params, &x->mv_limits, mi_row, mi_height,
                          cpi->tpl_data.border_in_pixels);
    xd->mb_to_top_edge = -GET_MV_SUBPEL(mi_row * MI_SIZE);
    xd->mb_to_bottom_edge =
        GET_MV_SUBPEL((mi_params->mi_rows - mi_height - mi_row) * MI_SIZE);
    tpl_dispense_row_ctx(cpi, x, mi_row, bsize, tx_size, ctx);
  }
  return 1;
}

// Per-picture synchronization pool and reference-task pool management.
void av2_tpl_free_syncs(TplParams *tpl_data) {
  if (tpl_data->pic_mt_sync != NULL) {
    for (int i = 0; i < tpl_data->pic_mt_sync_count; ++i) {
      av2_tpl_dealloc(&tpl_data->pic_mt_sync[i]);
    }
    avm_free(tpl_data->pic_mt_sync);
    tpl_data->pic_mt_sync = NULL;
  }
  tpl_data->pic_mt_sync_count = 0;
  tpl_data->pic_mt_sync_rows = 0;
  avm_free(tpl_data->ref_tasks);
  tpl_data->ref_tasks = NULL;
  tpl_data->ref_task_capacity = 0;
  tpl_data->ref_task_alloc = 0;
  tpl_data->ref_task_pending = 0;
  tpl_data->ref_tasks_enabled = 0;
}

static void tpl_setup_sync_pool(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  TplParams *const tpl_data = &cpi->tpl_data;
  const int mb_rows = cm->mi_params.mb_rows;
  if (tpl_data->pic_mt_sync == NULL ||
      tpl_data->pic_mt_sync_rows != mb_rows) {
    if (tpl_data->pic_mt_sync != NULL) {
      for (int i = 0; i < tpl_data->pic_mt_sync_count; ++i) {
        av2_tpl_dealloc(&tpl_data->pic_mt_sync[i]);
      }
      avm_free(tpl_data->pic_mt_sync);
      tpl_data->pic_mt_sync = NULL;
      tpl_data->pic_mt_sync_count = 0;
      tpl_data->pic_mt_sync_rows = 0;
    }
    const int count = TPL_MAX_CONCURRENT_PICTURES;
    CHECK_MEM_ERROR(cm, tpl_data->pic_mt_sync,
                    avm_malloc(count * sizeof(*tpl_data->pic_mt_sync)));
    memset(tpl_data->pic_mt_sync, 0,
           count * sizeof(*tpl_data->pic_mt_sync));
    tpl_data->pic_mt_sync_count = count;
    for (int i = 0; i < count; ++i) {
      av2_tpl_alloc(&tpl_data->pic_mt_sync[i], cm, mb_rows);
    }
    tpl_data->pic_mt_sync_rows = mb_rows;
  }
  if (tpl_data->ref_tasks == NULL) {
    CHECK_MEM_ERROR(cm, tpl_data->ref_tasks,
                    avm_calloc(TPL_REF_TASK_CAP,
                               sizeof(*tpl_data->ref_tasks)));
    tpl_data->ref_task_capacity = TPL_REF_TASK_CAP;
  }
  for (int i = 0; i < tpl_data->ref_task_capacity; ++i) {
    __atomic_store_n(&tpl_data->ref_tasks[i].state, 0, __ATOMIC_RELAXED);
  }
  __atomic_store_n(&tpl_data->ref_task_alloc, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&tpl_data->ref_task_pending, 0, __ATOMIC_RELAXED);
  tpl_data->ref_tasks_enabled = cpi->mt_info.num_workers > 1;
}

#define TPL_SYNTH_MAX_CONTRIBS 4
#define TPL_SYNTH_MIN_BLOCKS 128
#define TPL_SYNTH_MIN_BLOCKS_PER_WORKER 32
#define TPL_SYNTH_BATCH_BLOCKS 32768
#define TPL_SYNTH_BAND_ROWS 4
#define TPL_SYNTH_CACHE_SIZE 64

typedef struct TplSynthContrib {
  TplDepStats *dst;
  int64_t dist;
  int64_t rate;
  int slot;
  int dst_row;
} TplSynthContrib;

typedef struct TplSynthBlock {
  int count;
  TplSynthContrib c[TPL_SYNTH_MAX_CONTRIBS];
} TplSynthBlock;

typedef struct TplSynthJob {
  TplParams *tpl_data;
  TplSynthBlock *blocks;
  BLOCK_SIZE stats_bsize;
  int frame_idx;
  int stats_mi;
  int num_cols;
  int row_base;
  int rows_in_batch;
  int next_row;
} TplSynthJob;

typedef struct TplSynthWork {
  TplSynthJob collect_job;
  int has_collect;
  const TplSynthBlock *reduce_blocks;
  int reduce_rows;
  int reduce_cols;
  int reduce_tasks;
  int next_reduce_task;
} TplSynthWork;

// Compute the destination-indexed deltas of one statistics cell using the
// same overlap, division and delta-rate sequence as tpl_model_update_b.
// Nothing is written here, so source cells are independent and can run in
// parallel. Destination frame slot and statistics row are recorded to allow
// destination-owned parallel reduction.
static AVM_INLINE int tpl_model_update_collect(
    TplParams *const tpl_data, int mi_row, int mi_col,
    const BLOCK_SIZE bsize, int frame_idx,
    TplSynthContrib out[TPL_SYNTH_MAX_CONTRIBS]) {
  TplDepFrame *tpl_frame_ptr = &tpl_data->tpl_frame[frame_idx];
  TplDepStats *tpl_ptr = tpl_frame_ptr->tpl_stats_ptr;
  TplDepFrame *tpl_frame = tpl_data->tpl_frame;
  const uint8_t block_mis_log2 = tpl_data->tpl_stats_block_mis_log2;
  TplDepStats *tpl_stats_ptr = &tpl_ptr[av2_tpl_ptr_pos(
      mi_row, mi_col, tpl_frame->stride, block_mis_log2)];

  if (tpl_stats_ptr->ref_frame_index < 0) return 0;
  const int ref_frame_index = tpl_stats_ptr->ref_frame_index;
  const int ref_slot = tpl_frame[frame_idx].ref_map_index[ref_frame_index];
  if (ref_slot < 0) return 0;
  TplDepFrame *ref_tpl_frame = &tpl_frame[ref_slot];
  TplDepStats *ref_stats_ptr = ref_tpl_frame->tpl_stats_ptr;

  const FULLPEL_MV full_mv =
      get_fullmv_from_mv(&tpl_stats_ptr->mv[ref_frame_index].as_mv);
  const int ref_pos_row = mi_row * MI_SIZE + full_mv.row;
  const int ref_pos_col = mi_col * MI_SIZE + full_mv.col;

  const int bw_log2 = mi_size_wide_log2[bsize] + 2;
  const int bh_log2 = mi_size_high_log2[bsize] + 2;
  const int bw = 1 << bw_log2;
  const int bh = 1 << bh_log2;
  const int mi_height = mi_size_high[bsize];
  const int mi_width = mi_size_wide[bsize];
  const int pix_num = bw * bh;

  const int grid_mi_row_base = round_floor_log2(ref_pos_row, bh_log2);
  const int grid_mi_col_base = round_floor_log2(ref_pos_col, bw_log2);
  const int grid_pos_row_base = grid_mi_row_base << bh_log2;
  const int grid_pos_col_base = grid_mi_col_base << bw_log2;
  const int dx = ref_pos_col - grid_pos_col_base;
  const int dy = ref_pos_row - grid_pos_row_base;

  int64_t cur_dep_dist = tpl_stats_ptr->recrf_dist - tpl_stats_ptr->srcrf_dist;
  int64_t mc_dep_dist = (int64_t)(tpl_stats_ptr->mc_dep_dist *
                                  ((double)(tpl_stats_ptr->recrf_dist -
                                            tpl_stats_ptr->srcrf_dist) /
                                   tpl_stats_ptr->recrf_dist));
  int64_t delta_rate = tpl_stats_ptr->recrf_rate - tpl_stats_ptr->srcrf_rate;
  int64_t mc_dep_rate =
      delta_rate_cost(tpl_stats_ptr->mc_dep_rate, tpl_stats_ptr->recrf_dist,
                      tpl_stats_ptr->srcrf_dist, pix_num);

  int count = 0;
  if (dx == 0 && dy == 0) {
    if (grid_pos_row_base >= 0 &&
        grid_pos_row_base < ref_tpl_frame->mi_rows * MI_SIZE &&
        grid_pos_col_base >= 0 &&
        grid_pos_col_base < ref_tpl_frame->mi_cols * MI_SIZE) {
      const int ref_mi_row = grid_mi_row_base * mi_height;
      const int ref_mi_col = grid_mi_col_base * mi_width;
      const int step = 1 << block_mis_log2;
      const int overlap_area = bw * bh;
      const int64_t dist_delta =
          ((cur_dep_dist + mc_dep_dist) * overlap_area) / pix_num;
      const int64_t rate_delta =
          ((delta_rate + mc_dep_rate) * overlap_area) / pix_num;
      for (int idy = 0; idy < mi_height; idy += step) {
        for (int idx = 0; idx < mi_width; idx += step) {
          TplDepStats *des_stats = &ref_stats_ptr[av2_tpl_ptr_pos(
              ref_mi_row + idy, ref_mi_col + idx, ref_tpl_frame->stride,
              block_mis_log2)];
          out[count].dst = des_stats;
          out[count].dist = dist_delta;
          out[count].rate = rate_delta;
          out[count].slot = ref_slot;
          out[count].dst_row = (ref_mi_row + idy) >> block_mis_log2;
          ++count;
        }
      }
    }
    return count;
  }

  const int overlap_col[2] = { bw - dx, dx };
  const int overlap_row[2] = { bh - dy, dy };

  for (int block = 0; block < 4; ++block) {
    const int grid_pos_row = grid_pos_row_base + bh * (block >> 1);
    const int grid_pos_col = grid_pos_col_base + bw * (block & 0x01);

    if (grid_pos_row >= 0 && grid_pos_row < ref_tpl_frame->mi_rows * MI_SIZE &&
        grid_pos_col >= 0 && grid_pos_col < ref_tpl_frame->mi_cols * MI_SIZE) {
      const int overlap_area =
          overlap_col[block & 0x01] * overlap_row[block >> 1];
      const int ref_mi_row = (grid_mi_row_base + (block >> 1)) * mi_height;
      const int ref_mi_col = (grid_mi_col_base + (block & 0x01)) * mi_width;
      const int step = 1 << block_mis_log2;
      const int64_t dist_delta =
          ((cur_dep_dist + mc_dep_dist) * overlap_area) / pix_num;
      const int64_t rate_delta =
          ((delta_rate + mc_dep_rate) * overlap_area) / pix_num;

      for (int idy = 0; idy < mi_height; idy += step) {
        for (int idx = 0; idx < mi_width; idx += step) {
          TplDepStats *des_stats = &ref_stats_ptr[av2_tpl_ptr_pos(
              ref_mi_row + idy, ref_mi_col + idx, ref_tpl_frame->stride,
              block_mis_log2)];
          out[count].dst = des_stats;
          out[count].dist = dist_delta;
          out[count].rate = rate_delta;
          out[count].slot = ref_slot;
          out[count].dst_row = (ref_mi_row + idy) >> block_mis_log2;
          ++count;
          assert(overlap_area >= 0);
        }
      }
    }
  }
  return count;
}

static void tpl_synth_collect_row(const TplSynthJob *job, int local_row) {
  const int mi_row = (job->row_base + local_row) * job->stats_mi;
  TplSynthBlock *const row_blocks =
      &job->blocks[local_row * job->num_cols];
  for (int col = 0; col < job->num_cols; ++col) {
    TplSynthBlock *const block = &row_blocks[col];
    const int mi_col = col * job->stats_mi;
    block->count = tpl_model_update_collect(
        job->tpl_data, mi_row, mi_col, job->stats_bsize, job->frame_idx,
        block->c);
  }
}

// Destination-owned reduction: each reducer owns a residue class of
// (destination frame slot, contiguous statistics row band), so no two lanes
// ever touch the same destination statistics cell. A small direct-mapped local
// accumulator combines duplicate destinations before updating mc_dep_dist and
// mc_dep_rate.
static void tpl_synth_reduce_task(const TplSynthWork *work, int owner) {
  TplSynthContrib cache[TPL_SYNTH_CACHE_SIZE];
  uint8_t valid[TPL_SYNTH_CACHE_SIZE];
  memset(valid, 0, sizeof(valid));
  const int tasks = work->reduce_tasks;
  if (tasks <= 0) return;
  for (int r = 0; r < work->reduce_rows; ++r) {
    const TplSynthBlock *const row_blocks =
        &work->reduce_blocks[r * work->reduce_cols];
    for (int col = 0; col < work->reduce_cols; ++col) {
      const TplSynthBlock *const block = &row_blocks[col];
      for (int k = 0; k < block->count; ++k) {
        const TplSynthContrib *const c = &block->c[k];
        if (c->slot < 0) continue;
        const unsigned band =
            (unsigned)(c->dst_row / TPL_SYNTH_BAND_ROWS);
        const unsigned owner_id =
            (unsigned)(((unsigned)c->slot * 64u + band) % (unsigned)tasks);
        if ((int)owner_id != owner) continue;
        const uintptr_t hp = ((uintptr_t)c->dst >> 4);
        const int h = (int)(hp & (TPL_SYNTH_CACHE_SIZE - 1));
        if (valid[h] && cache[h].dst == c->dst) {
          cache[h].dist += c->dist;
          cache[h].rate += c->rate;
        } else {
          if (valid[h]) {
            cache[h].dst->mc_dep_dist += cache[h].dist;
            cache[h].dst->mc_dep_rate += cache[h].rate;
          }
          cache[h].dst = c->dst;
          cache[h].dist = c->dist;
          cache[h].rate = c->rate;
          valid[h] = 1;
        }
      }
    }
  }
  for (int h = 0; h < TPL_SYNTH_CACHE_SIZE; ++h) {
    if (!valid[h]) continue;
    cache[h].dst->mc_dep_dist += cache[h].dist;
    cache[h].dst->mc_dep_rate += cache[h].rate;
  }
}

// Combined collection/reduction worker. Workers alternate between collecting
// the next batch's source cells and reducing the previous batch's buckets so
// double-buffered work overlaps. Collection is pure and reduction only reads
// the completed previous buffer and writes exclusive destination ranges.
static int tpl_synth_worker_hook(void *arg1, void *arg2) {
  (void)arg1;
  TplSynthWork *const work = (TplSynthWork *)arg2;
  int seq = 0;
  for (;;) {
    int did = 0;
    const int prefer_reduce = seq & 1;
    if (!prefer_reduce) {
      if (work->has_collect) {
        const int local_row =
            __atomic_fetch_add(&work->collect_job.next_row, 1,
                               __ATOMIC_RELAXED);
        if (local_row < work->collect_job.rows_in_batch) {
          tpl_synth_collect_row(&work->collect_job, local_row);
          did = 1;
        }
      }
      if (!did && work->reduce_tasks > 0) {
        const int task =
            __atomic_fetch_add(&work->next_reduce_task, 1, __ATOMIC_RELAXED);
        if (task < work->reduce_tasks) {
          tpl_synth_reduce_task(work, task);
          did = 1;
        }
      }
    } else {
      if (work->reduce_tasks > 0) {
        const int task =
            __atomic_fetch_add(&work->next_reduce_task, 1, __ATOMIC_RELAXED);
        if (task < work->reduce_tasks) {
          tpl_synth_reduce_task(work, task);
          did = 1;
        }
      }
      if (!did && work->has_collect) {
        const int local_row =
            __atomic_fetch_add(&work->collect_job.next_row, 1,
                               __ATOMIC_RELAXED);
        if (local_row < work->collect_job.rows_in_batch) {
          tpl_synth_collect_row(&work->collect_job, local_row);
          did = 1;
        }
      }
    }
    ++seq;
    if (!did) break;
  }
  return 1;
}

static int tpl_synth_dispatch_work(AV2_COMP *cpi, void *tpl_group,
                                   TplSynthWork *work, int width) {
  if (width <= 1) {
    tpl_synth_worker_hook(NULL, work);
    return 1;
  }
  if (tpl_group != NULL) {
    return av2_tpl_group_dispatch_aux_width(cpi, tpl_group,
                                            tpl_synth_worker_hook, work, width);
  }
  av2_tpl_run_aux_job(cpi, tpl_synth_worker_hook, work, width);
  return 1;
}

static int mc_flow_synthesizer(AV2_COMP *cpi, int frame_idx, void *tpl_group) {
  AV2_COMMON *cm = &cpi->common;

  TplParams *const tpl_data = &cpi->tpl_data;
  if (!frame_idx) return 1;

  const int block_mis_log2 = tpl_data->tpl_stats_block_mis_log2;
  const int stats_mi = 1 << block_mis_log2;
  const BLOCK_SIZE stats_bsize =
      convert_length_to_bsize(MI_SIZE << block_mis_log2);
  const int stats_rows =
      (cm->mi_params.mi_rows + stats_mi - 1) / stats_mi;
  const int stats_cols =
      (cm->mi_params.mi_cols + stats_mi - 1) / stats_mi;
  const MultiThreadInfo *const mt_info = &cpi->mt_info;
  int available = AVMMIN(mt_info->num_workers, mt_info->num_enc_workers);
  if (available < 1) available = 1;
  const int total_cells = stats_rows * stats_cols;
  const int parallel_ok =
      available > 1 && stats_rows > 0 && stats_cols > 0 &&
      total_cells >= TPL_SYNTH_MIN_BLOCKS &&
      mi_size_high[stats_bsize] == stats_mi &&
      mi_size_wide[stats_bsize] == stats_mi;
  if (parallel_ok) {
    int batch_rows = TPL_SYNTH_BATCH_BLOCKS / stats_cols;
    if (batch_rows < 1) batch_rows = 1;
    if (batch_rows > stats_rows) batch_rows = stats_rows;
    const size_t blocks_bytes =
        sizeof(TplSynthBlock) * (size_t)batch_rows * (size_t)stats_cols;
    TplSynthBlock *const bufs[2] = {
      (TplSynthBlock *)avm_malloc(blocks_bytes),
      (TplSynthBlock *)avm_malloc(blocks_bytes),
    };
    if (bufs[0] != NULL && bufs[1] != NULL) {
      const int num_batches = (stats_rows + batch_rows - 1) / batch_rows;
      int ok = 1;
      for (int step = 0; step <= num_batches && ok; ++step) {
        TplSynthWork work;
        memset(&work, 0, sizeof(work));
        int collect_rows = 0;
        if (step < num_batches) {
          const int row_base = step * batch_rows;
          const int rows_in_batch =
              AVMMIN(batch_rows, stats_rows - row_base);
          collect_rows = rows_in_batch;
          TplSynthJob *const job = &work.collect_job;
          job->tpl_data = tpl_data;
          job->blocks = bufs[step & 1];
          job->stats_bsize = stats_bsize;
          job->frame_idx = frame_idx;
          job->stats_mi = stats_mi;
          job->num_cols = stats_cols;
          job->row_base = row_base;
          job->rows_in_batch = rows_in_batch;
          job->next_row = 0;
          work.has_collect = 1;
        }
        if (step > 0) {
          const int prev = step - 1;
          const int row_base = prev * batch_rows;
          const int rows_in_batch =
              AVMMIN(batch_rows, stats_rows - row_base);
          work.reduce_blocks = bufs[prev & 1];
          work.reduce_rows = rows_in_batch;
          work.reduce_cols = stats_cols;
          int tasks = available;
          const int cells = rows_in_batch * stats_cols;
          if (tasks > cells) tasks = cells;
          if (tasks < 1) tasks = 1;
          work.reduce_tasks = tasks;
          work.next_reduce_task = 0;
        }
        int width = collect_rows + work.reduce_tasks;
        if (width > available) width = available;
        if (width < 1) width = 1;
        if (!tpl_synth_dispatch_work(cpi, tpl_group, &work, width)) ok = 0;
      }
      avm_free(bufs[0]);
      avm_free(bufs[1]);
      if (ok) return 1;
      return 0;
    } else {
      avm_free(bufs[0]);
      avm_free(bufs[1]);
    }
  }

  // Serial fallback over the clipped statistics grid (also covers small
  // frames whose work does not amortize parallel dispatch).
  for (int row = 0; row < stats_rows; ++row) {
    for (int col = 0; col < stats_cols; ++col) {
      tpl_model_update_b(tpl_data, row * stats_mi, col * stats_mi, stats_bsize,
                         frame_idx);
    }
  }
  return 1;
}

static AVM_INLINE void init_tpl_stats_slot(TplParams *const tpl_data,
                                           int slot) {
  TplDepStats *const stats = tpl_data->tpl_stats_pool[slot];
  if (stats == NULL) return;
  const TplDepFrame *const frame = &tpl_data->tpl_stats_buffer[slot];
  memset(stats, 0,
         frame->height * frame->width * sizeof(*frame->tpl_stats_ptr));
}

typedef struct TplInitSlotList {
  int count;
  int slots[MAX_LAG_BUFFERS];
} TplInitSlotList;

static AVM_INLINE void select_tpl_stats_slot(TplInitSlotList *list, int slot) {
  if (slot < 0 || slot >= MAX_LAG_BUFFERS) return;
  for (int i = 0; i < list->count; ++i) {
    if (list->slots[i] == slot) return;
  }
  if (list->count < MAX_LAG_BUFFERS) list->slots[list->count++] = slot;
}

// Clearing the selected slot buffers touches several megabytes; cap the
// number of lanes so the batch is memory-bandwidth bound rather than launch
// bound, and split each slot into roughly equal byte chunks per lane.
#define TPL_STATS_CLEAR_MAX_WORKERS 4
#define TPL_STATS_CLEAR_MIN_BYTES (2 * 1024 * 1024)
#define TPL_STATS_CLEAR_MAX_CHUNKS \
  (MAX_LAG_BUFFERS * TPL_STATS_CLEAR_MAX_WORKERS)

typedef struct TplStatsClearChunk {
  int slot;
  size_t offset;
  size_t len;
} TplStatsClearChunk;

typedef struct TplStatsClearJob {
  uint8_t *ptrs[MAX_LAG_BUFFERS];
  TplStatsClearChunk chunks[TPL_STATS_CLEAR_MAX_CHUNKS];
  int num_chunks;
  int next_chunk;
} TplStatsClearJob;

static int tpl_stats_clear_worker_hook(void *arg1, void *arg2) {
  (void)arg1;
  TplStatsClearJob *const job = (TplStatsClearJob *)arg2;
  for (;;) {
    const int idx = __atomic_fetch_add(&job->next_chunk, 1, __ATOMIC_RELAXED);
    if (idx >= job->num_chunks) break;
    const TplStatsClearChunk *const chunk = &job->chunks[idx];
    memset(job->ptrs[chunk->slot] + chunk->offset, 0, chunk->len);
  }
  return 1;
}

static void init_tpl_stats_slots(AV2_COMP *cpi, TplParams *const tpl_data,
                                 const TplInitSlotList *const list) {
  const MultiThreadInfo *const mt_info = &cpi->mt_info;
  const int available = AVMMIN(mt_info->num_workers, mt_info->num_enc_workers);
  size_t total_bytes = 0;
  size_t slot_bytes[MAX_LAG_BUFFERS] = { 0 };
  for (int i = 0; i < list->count; ++i) {
    const int slot = list->slots[i];
    const TplDepStats *const stats = tpl_data->tpl_stats_pool[slot];
    if (stats == NULL) continue;
    const TplDepFrame *const frame = &tpl_data->tpl_stats_buffer[slot];
    slot_bytes[slot] = (size_t)frame->height * (size_t)frame->width *
                       sizeof(*frame->tpl_stats_ptr);
    total_bytes += slot_bytes[slot];
  }
  if (available > 1 && total_bytes >= TPL_STATS_CLEAR_MIN_BYTES) {
    TplStatsClearJob job;
    int workers = AVMMIN(available, TPL_STATS_CLEAR_MAX_WORKERS);
    job.next_chunk = 0;
    job.num_chunks = 0;
    for (int i = 0; i < list->count; ++i) {
      const int slot = list->slots[i];
      if (tpl_data->tpl_stats_pool[slot] == NULL) continue;
      job.ptrs[slot] = (uint8_t *)tpl_data->tpl_stats_pool[slot];
      const size_t bytes = slot_bytes[slot];
      const size_t step = (bytes + workers - 1) / workers;
      for (size_t off = 0; off < bytes; off += step) {
        const size_t len = AVMMIN(step, bytes - off);
        job.chunks[job.num_chunks++] =
            (TplStatsClearChunk){ slot, off, len };
      }
    }
    if (job.num_chunks > 1) {
      workers = AVMMIN(workers, job.num_chunks);
      av2_tpl_run_aux_job(cpi, tpl_stats_clear_worker_hook, &job, workers);
      return;
    }
  }
  for (int i = 0; i < list->count; ++i) {
    init_tpl_stats_slot(tpl_data, list->slots[i]);
  }
}

static AVM_INLINE void update_tpl_ref_map_entry(
    const AV2_COMMON *const cm, RefFrameMapPair *const ref_frame_map_pairs,
    int refresh_mask, int refresh_frame_map_index, int true_disp, int pyr_level,
    FRAME_TYPE frame_type, int base_qindex) {
  const int num_ref_frames = cm->seq_params.ref_frames;
  if (!refresh_mask || refresh_frame_map_index >= num_ref_frames) return;
  const int clamped_disp = AVMMAX(0, true_disp);
  RefFrameMapPair *const primary =
      &ref_frame_map_pairs[refresh_frame_map_index];
  primary->frame_type = frame_type;
  primary->ref_frame_for_inference = 1;
  primary->ref_frame_restricted = 0;
  primary->pyr_level = pyr_level;
  primary->tlayer_id = cm->current_frame.tlayer_id;
  primary->mlayer_id = cm->current_frame.mlayer_id;
  primary->disp_order = clamped_disp;
  primary->disp_order_removed = clamped_disp;
  primary->base_qindex = base_qindex;
  primary->width = cm->width;
  primary->height = cm->height;
  // A shown keyframe refreshes multiple slots pointing to the same buffer;
  // match init_ref_map_pair() by keeping the first slot active (1) and marking
  // duplicate slots free (-1) so subsequent GOP frames populate them cleanly.
  for (int idx = refresh_frame_map_index + 1; idx < num_ref_frames; ++idx) {
    if ((refresh_mask >> idx) & 1) {
      ref_frame_map_pairs[idx] = *primary;
      ref_frame_map_pairs[idx].ref_frame_for_inference = -1;
    }
  }
}

static AVM_INLINE void init_gop_frames_for_tpl(
    AV2_COMP *cpi, const EncodeFrameParams *const init_frame_params,
    GF_GROUP *gf_group, int gop_eval, int *tpl_group_frames,
    TplInitSlotList *init_slots, const EncodeFrameInput *const frame_input,
    int *pframe_qindex) {
  AV2_COMMON *cm = &cpi->common;
  int cur_frame_idx = gf_group->index;
  *pframe_qindex = 0;
  const int saved_lt_ref_disp_order = cpi->rc.lt_ref_disp_order;
  const int saved_num_ref_key_frames = cm->num_ref_key_frames;
  RefFrameMapPair ref_frame_map_pairs[REF_FRAMES];
  init_ref_map_pair(cm, ref_frame_map_pairs,
                    init_frame_params->frame_type == KEY_FRAME,
                    cpi->is_ras_frame == 1, /*use_olk_tu_ref_only=*/0);

  EncodeFrameParams frame_params = *init_frame_params;
  TplParams *const tpl_data = &cpi->tpl_data;

  int ref_picture_map[REF_FRAMES];
  assert(cm->seq_params.ref_frames > 0);
  for (int i = 0; i < cm->seq_params.ref_frames; ++i) {
    if (frame_params.frame_type == KEY_FRAME || gop_eval ||
        cm->ref_frame_map[i] == NULL) {
      tpl_data->tpl_frame[-i - 1].gf_picture = NULL;
      tpl_data->tpl_frame[-i - 1].rec_picture = NULL;
      tpl_data->tpl_frame[-i - 1].frame_display_index = 0;
    } else {
      tpl_data->tpl_frame[-i - 1].gf_picture = &cm->ref_frame_map[i]->buf;
      tpl_data->tpl_frame[-i - 1].rec_picture = &cm->ref_frame_map[i]->buf;
      tpl_data->tpl_frame[-i - 1].frame_display_index =
          cm->ref_frame_map[i]->display_order_hint;
    }

    ref_picture_map[i] = -i - 1;
  }

  *tpl_group_frames = cur_frame_idx;

  int gf_index;
  int anc_frame_offset = gf_group->cur_frame_idx[cur_frame_idx];
  int process_frame_count = 0;
  const int gop_length = get_gop_length(gf_group);

  for (gf_index = cur_frame_idx; gf_index < gop_length; ++gf_index) {
    TplDepFrame *tpl_frame = &tpl_data->tpl_frame[gf_index];
    FRAME_UPDATE_TYPE frame_update_type = gf_group->update_type[gf_index];
    int frame_display_index = gf_index == gf_group->size
                                  ? cpi->rc.baseline_gf_interval
                                  : gf_group->cur_frame_idx[gf_index] +
                                        gf_group->arf_src_offset[gf_index];
    int lookahead_index = frame_display_index - anc_frame_offset;
    frame_params.immediate_output_picture =
        frame_update_type != ARF_UPDATE && frame_update_type != KFFLT_UPDATE &&
        frame_update_type != INTNL_ARF_UPDATE;
    frame_params.frame_type =
        (frame_update_type == KF_UPDATE ||
         av2_check_keyframe_arf(gf_index, gf_group, cpi->rc.frames_since_key))
            ? KEY_FRAME
            : INTER_FRAME;

    if (frame_update_type == LF_UPDATE)
      *pframe_qindex = gf_group->q_val[gf_index];

    if (gf_index == cur_frame_idx) {
      struct lookahead_entry *buf = av2_lookahead_peek(
          cpi->lookahead, lookahead_index, cpi->compressor_stage);
      tpl_frame->gf_picture = gop_eval ? &buf->img : frame_input->source;
    } else {
      struct lookahead_entry *buf = av2_lookahead_peek(
          cpi->lookahead, lookahead_index, cpi->compressor_stage);
      if (buf == NULL) break;
      tpl_frame->gf_picture = &buf->img;
    }
    // 'cm->current_frame.frame_number' is the display number
    // of the current frame.
    // 'anc_frame_offset' is the number of frames displayed so
    // far within the gf group. 'cm->current_frame.frame_number -
    // anc_frame_offset' is the offset of the first frame in the gf group.
    // 'frame display index' is frame offset within the gf group.
    // 'frame_display_index + cm->current_frame.frame_number - anc_frame_offset'
    // is the display index of the frame.
    tpl_frame->frame_display_index =
        frame_display_index + cm->current_frame.frame_number - anc_frame_offset;

    if (frame_update_type != OVERLAY_UPDATE &&
        frame_update_type != KFFLT_OVERLAY_UPDATE &&
        frame_update_type != INTNL_OVERLAY_UPDATE) {
      tpl_frame->rec_picture = &tpl_data->tpl_rec_pool[process_frame_count];
      tpl_frame->tpl_stats_ptr = tpl_data->tpl_stats_pool[process_frame_count];
      select_tpl_stats_slot(init_slots, process_frame_count);
      ++process_frame_count;
    }

    const int true_disp = (int)tpl_frame->frame_display_index;
    if (cm->seq_params.enable_explicit_ref_frame_map || frame_is_sframe(cm))
      av2_get_ref_frames_enc(cpi, true_disp, ref_frame_map_pairs);
    else
      av2_get_ref_frames(cm, true_disp, 1, 0, ref_frame_map_pairs);
    int refresh_mask =
        av2_get_refresh_frame_flags(cpi, &frame_params, frame_update_type,
                                    gf_index, true_disp, ref_frame_map_pairs);

    int refresh_frame_map_index =
        av2_get_refresh_ref_frame_map(cm, refresh_mask);
    update_tpl_ref_map_entry(
        cm, ref_frame_map_pairs, refresh_mask, refresh_frame_map_index,
        true_disp,
        get_true_pyr_level(gf_group->layer_depth[gf_index],
                           frame_params.frame_type == KEY_FRAME,
                           cpi->gf_group.max_layer_depth, 0),
        frame_params.frame_type, gf_group->q_val[gf_index]);

    for (int i = 0; i < INTER_REFS_PER_FRAME; ++i) {
      if (cm->remapped_ref_idx[i] != -1) {
        tpl_frame->ref_map_index[i] = ref_picture_map[cm->remapped_ref_idx[i]];
      } else {
        tpl_frame->ref_map_index[i] = ref_picture_map[0];
      }
    }

    if (refresh_mask) {
      for (int i = 0; i < cm->seq_params.ref_frames; ++i) {
        if ((refresh_mask >> i) & 1) ref_picture_map[i] = gf_index;
      }
    }

    ++*tpl_group_frames;
  }

  if (cpi->rc.frames_since_key == 0) {
    TplDepFrame *tpl_frame = &tpl_data->tpl_frame[cur_frame_idx];
    const int true_disp = (int)tpl_frame->frame_display_index;
    cpi->rc.lt_ref_disp_order = saved_lt_ref_disp_order;
    cm->num_ref_key_frames = saved_num_ref_key_frames;
    init_ref_map_pair(cm, ref_frame_map_pairs,
                      init_frame_params->frame_type == KEY_FRAME,
                      cpi->is_ras_frame == 1, /*use_olk_tu_ref_only=*/0);
    if (cm->seq_params.enable_explicit_ref_frame_map || frame_is_sframe(cm) ||
        cpi->is_ras_frame == 1)
      av2_get_ref_frames_enc(cpi, true_disp, ref_frame_map_pairs);
    else
      av2_get_ref_frames(cm, true_disp, 1, 0, ref_frame_map_pairs);
    return;
  }

  int extend_frame_count = 0;
  int extend_frame_length = AVMMIN(
      MAX_TPL_EXTEND, cpi->rc.frames_to_key - cpi->rc.baseline_gf_interval);
  int frame_display_index = gf_group->cur_frame_idx[gop_length - 1] +
                            gf_group->arf_src_offset[gop_length - 1] + 1;

  for (;
       gf_index < MAX_TPL_FRAME_IDX && extend_frame_count < extend_frame_length;
       ++gf_index) {
    TplDepFrame *tpl_frame = &tpl_data->tpl_frame[gf_index];
    FRAME_UPDATE_TYPE frame_update_type = LF_UPDATE;
    frame_params.immediate_output_picture =
        frame_update_type != ARF_UPDATE && frame_update_type != KFFLT_UPDATE &&
        frame_update_type != INTNL_ARF_UPDATE;
    frame_params.frame_type = INTER_FRAME;
    int lookahead_index = frame_display_index - anc_frame_offset;

    struct lookahead_entry *buf = av2_lookahead_peek(
        cpi->lookahead, lookahead_index, cpi->compressor_stage);

    if (buf == NULL) break;

    tpl_frame->gf_picture = &buf->img;
    tpl_frame->rec_picture = &tpl_data->tpl_rec_pool[process_frame_count];
    tpl_frame->tpl_stats_ptr = tpl_data->tpl_stats_pool[process_frame_count];
    select_tpl_stats_slot(init_slots, process_frame_count);
    // 'cm->current_frame.frame_number' is the display number
    // of the current frame.
    // 'anc_frame_offset' is the number of frames displayed so
    // far within the gf group. 'cm->current_frame.frame_number -
    // anc_frame_offset' is the offset of the first frame in the gf group.
    // 'frame display index' is frame offset within the gf group.
    // 'frame_display_index + cm->current_frame.frame_number - anc_frame_offset'
    // is the display index of the frame.
    tpl_frame->frame_display_index =
        frame_display_index + cm->current_frame.frame_number - anc_frame_offset;

    ++process_frame_count;

    gf_group->update_type[gf_index] = LF_UPDATE;
    gf_group->q_val[gf_index] = *pframe_qindex;

    const int true_disp = (int)tpl_frame->frame_display_index;
    if (cm->seq_params.enable_explicit_ref_frame_map || frame_is_sframe(cm) ||
        cpi->is_ras_frame == 1)
      av2_get_ref_frames_enc(cpi, true_disp, ref_frame_map_pairs);
    else
      av2_get_ref_frames(cm, true_disp, 1, 0, ref_frame_map_pairs);
    // TODO(kslu) av2_get_refresh_frame_flags()
    // will execute default behavior even when
    // subgop cfg is enabled. This should be addressed if we ever remove the
    // frame_update_type.
    int refresh_mask =
        av2_get_refresh_frame_flags(cpi, &frame_params, frame_update_type, -1,
                                    true_disp, ref_frame_map_pairs);
    int refresh_frame_map_index =
        av2_get_refresh_ref_frame_map(cm, refresh_mask);
    update_tpl_ref_map_entry(
        cm, ref_frame_map_pairs, refresh_mask, refresh_frame_map_index,
        true_disp,
        get_true_pyr_level(cpi->gf_group.max_layer_depth, 0,
                           cpi->gf_group.max_layer_depth, 0),
        frame_params.frame_type, gf_group->q_val[gf_index]);

    for (int i = 0; i < INTER_REFS_PER_FRAME; ++i) {
      if (cm->remapped_ref_idx[i] != -1) {
        tpl_frame->ref_map_index[i] = ref_picture_map[cm->remapped_ref_idx[i]];
      } else {
        tpl_frame->ref_map_index[i] = ref_picture_map[0];
      }
    }

    if (refresh_mask) {
      for (int i = 0; i < cm->seq_params.ref_frames; ++i) {
        if ((refresh_mask >> i) & 1) ref_picture_map[i] = gf_index;
      }
    }

    ++*tpl_group_frames;
    ++extend_frame_count;
    ++frame_display_index;
  }

  TplDepFrame *tpl_frame = &tpl_data->tpl_frame[cur_frame_idx];
  const int true_disp = (int)tpl_frame->frame_display_index;
  cpi->rc.lt_ref_disp_order = saved_lt_ref_disp_order;
  cm->num_ref_key_frames = saved_num_ref_key_frames;
  init_ref_map_pair(cm, ref_frame_map_pairs,
                    init_frame_params->frame_type == KEY_FRAME,
                    cpi->is_ras_frame == 1, /*use_olk_tu_ref_only=*/0);
  if (cm->seq_params.enable_explicit_ref_frame_map || frame_is_sframe(cm) ||
      cpi->is_ras_frame == 1)
    av2_get_ref_frames_enc(cpi, true_disp, ref_frame_map_pairs);
  else
    av2_get_ref_frames(cm, true_disp, 1, 0, ref_frame_map_pairs);
}

void av2_init_tpl_stats(TplParams *const tpl_data) {
  for (int frame_idx = 0; frame_idx < MAX_LENGTH_TPL_FRAME_STATS; ++frame_idx) {
    tpl_data->tpl_stats_buffer[frame_idx].is_valid = 0;
  }
  for (int frame_idx = 0; frame_idx < MAX_LAG_BUFFERS; ++frame_idx) {
    TplDepFrame *tpl_frame = &tpl_data->tpl_stats_buffer[frame_idx];
    if (tpl_data->tpl_stats_pool[frame_idx] == NULL) continue;
    memset(tpl_data->tpl_stats_pool[frame_idx], 0,
           tpl_frame->height * tpl_frame->width *
               sizeof(*tpl_frame->tpl_stats_ptr));
  }
}

#define TPL_BORDER_MAX_TASKS 512
#define TPL_BORDER_PARALLEL_MIN_BYTES (64 * 1024)

typedef struct TplBorderTask {
  int plane;
  int row_begin;
  int row_end;
  int do_top;
  int do_bottom;
} TplBorderTask;

typedef struct TplBorderExtendJob {
  const YV12_BUFFER_CONFIG *ybf;
  int num_tasks;
  int next_task;
  TplBorderTask tasks[TPL_BORDER_MAX_TASKS];
} TplBorderExtendJob;

static size_t tpl_border_work_bytes(const YV12_BUFFER_CONFIG *ybf,
                                    int num_planes) {
  const int ss_x = ybf->subsampling_x;
  const int ss_y = ybf->subsampling_y;
  size_t bytes = 0;
  for (int plane = 0; plane < num_planes; ++plane) {
    const int is_uv = plane > 0;
    const int top = ybf->border >> (is_uv ? ss_y : 0);
    const int left = ybf->border >> (is_uv ? ss_x : 0);
    const int width = ybf->widths[is_uv];
    const int height = ybf->heights[is_uv];
    bytes += (size_t)height * (size_t)(left + left) * sizeof(uint16_t);
    bytes += (size_t)(top + top) * (size_t)(left + left + width) *
             sizeof(uint16_t);
  }
  return bytes;
}

static AVM_INLINE void tpl_border_extend_task(const YV12_BUFFER_CONFIG *ybf,
                                              const TplBorderTask *task) {
  const int plane = task->plane;
  const int is_uv = plane > 0;
  const int ss_x = ybf->subsampling_x;
  const int ss_y = ybf->subsampling_y;
  const int top = ybf->border >> (is_uv ? ss_y : 0);
  const int left = ybf->border >> (is_uv ? ss_x : 0);
  const int bottom = top;
  const int right = left;
  const int stride = ybf->strides[is_uv];
  const int width = ybf->widths[is_uv];
  const int height = ybf->heights[is_uv];
  uint16_t *const base = ybf->buffers[plane];
  const int linesize = left + right + width;
  assert(linesize <= stride);
  for (int row = task->row_begin; row < task->row_end; ++row) {
    uint16_t *const src = base + (ptrdiff_t)row * stride;
    avm_memset16(src - left, src[0], left);
    avm_memset16(src + width, src[width - 1], right);
  }
  if (task->do_top) {
    const uint16_t *const src_row = base - left;
    uint16_t *dst = base - (ptrdiff_t)top * stride - left;
    for (int i = 0; i < top; ++i) {
      memcpy(dst, src_row, linesize * sizeof(uint16_t));
      dst += stride;
    }
  }
  if (task->do_bottom) {
    const uint16_t *const src_row =
        base + (ptrdiff_t)(height - 1) * stride - left;
    uint16_t *dst = base + (ptrdiff_t)height * stride - left;
    for (int i = 0; i < bottom; ++i) {
      memcpy(dst, src_row, linesize * sizeof(uint16_t));
      dst += stride;
    }
  }
}

static void tpl_build_border_job(const YV12_BUFFER_CONFIG *ybf,
                                 int num_planes, int num_workers,
                                 TplBorderExtendJob *job) {
  const int ss_x = ybf->subsampling_x;
  job->ybf = ybf;
  job->next_task = 0;
  int num_tasks = 0;
  for (int plane = 0; plane < num_planes; ++plane) {
    const int is_uv = plane > 0;
    const int left = ybf->border >> (is_uv ? ss_x : 0);
    const int height = ybf->heights[is_uv];
    if (left <= 0 || height <= 0) continue;
    if (height == 1) {
      job->tasks[num_tasks++] =
          (TplBorderTask){ plane, 0, 1, 1, 1 };
      continue;
    }
    job->tasks[num_tasks++] = (TplBorderTask){ plane, 0, 1, 1, 0 };
    job->tasks[num_tasks++] =
        (TplBorderTask){ plane, height - 1, height, 0, 1 };
    const int interior = height - 2;
    if (interior <= 0) continue;
    int chunks = interior < 2 * num_workers ? interior : 2 * num_workers;
    for (int k = 0; k < chunks; ++k) {
      const int begin = 1 + (interior * k) / chunks;
      const int end = 1 + (interior * (k + 1)) / chunks;
      if (end > begin) {
        job->tasks[num_tasks++] = (TplBorderTask){ plane, begin, end, 0, 0 };
      }
    }
  }
  job->num_tasks = num_tasks;
}

static int tpl_border_extend_worker_hook(void *arg1, void *arg2) {
  (void)arg1;
  TplBorderExtendJob *const job = (TplBorderExtendJob *)arg2;
  for (;;) {
    const int task_idx =
        __atomic_fetch_add(&job->next_task, 1, __ATOMIC_RELAXED);
    if (task_idx >= job->num_tasks) break;
    tpl_border_extend_task(job->ybf, &job->tasks[task_idx]);
  }
  return 1;
}

static int tpl_extend_frame_borders(AV2_COMP *cpi, void *tpl_group,
                                    YV12_BUFFER_CONFIG *ybf, int num_planes) {
  const MultiThreadInfo *const mt_info = &cpi->mt_info;
  const int available = AVMMIN(mt_info->num_workers, mt_info->num_enc_workers);
  const char *const par_env = getenv("AV2_TPL_BORDER_PAR");
  const int par_enabled = par_env == NULL || atoi(par_env) != 0;
  if (par_enabled && available > 1 &&
      tpl_border_work_bytes(ybf, num_planes) >=
          TPL_BORDER_PARALLEL_MIN_BYTES) {
    TplBorderExtendJob job;
    tpl_build_border_job(ybf, num_planes, available, &job);
    const int num_workers = AVMMIN(available, job.num_tasks);
    if (num_workers > 1) {
      if (tpl_group != NULL) {
        return av2_tpl_group_dispatch_aux(
            cpi, tpl_group, tpl_border_extend_worker_hook, &job);
      }
      av2_tpl_run_aux_job(cpi, tpl_border_extend_worker_hook, &job,
                          num_workers);
      return 1;
    }
  }
  avm_extend_frame_borders(ybf, num_planes, 0);
  return 1;
}

void av2_tpl_setup_stats(AV2_COMP *cpi, int gop_eval,
                         const EncodeFrameParams *const frame_params,
                         const EncodeFrameInput *const frame_input) {
  AV2_COMMON *cm = &cpi->common;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2TplRowMultiThreadInfo *const tpl_row_mt = &mt_info->tpl_row_mt;
  GF_GROUP *gf_group = &cpi->gf_group;
  int bottom_index, top_index;
  EncodeFrameParams this_frame_params = *frame_params;
  TplParams *const tpl_data = &cpi->tpl_data;

  int saved_active_best_quality[MAX_ARF_LAYERS + 1];
  memcpy(saved_active_best_quality, cpi->rc.active_best_quality,
         sizeof(saved_active_best_quality));
  const int saved_level1_qp = cpi->rc.level1_qp;
  const int saved_unresized_base_qindex = cpi->rc.unresized_base_qindex;

  cm->current_frame.frame_type = frame_params->frame_type;
  for (int gf_index = gf_group->index; gf_index < gf_group->size; ++gf_index) {
    (void)this_frame_params;
    av2_configure_buffer_updates(cpi, gf_group->update_type[gf_index]);

    cm->immediate_output_picture =
        gf_group->update_type[gf_index] != ARF_UPDATE &&
        gf_group->update_type[gf_index] != KFFLT_UPDATE &&
        gf_group->update_type[gf_index] != INTNL_ARF_UPDATE;

    const int q_pick =
        av2_rc_pick_q_and_bounds(cpi, &cpi->rc, cm->width, cm->height, gf_index,
                                 &bottom_index, &top_index);
    gf_group->q_val[gf_index] = q_pick;

    // Propagate active_best_quality across deeper pyramid layers during the
    // GOP pre-scan so L2-L6 frames see the true pyramid Q hierarchy rather
    // than stale values from the previous GOP (or KF q on GOP 0).
    const FRAME_UPDATE_TYPE ut = gf_group->update_type[gf_index];
    if (ut != OVERLAY_UPDATE && ut != INTNL_OVERLAY_UPDATE &&
        ut != KFFLT_OVERLAY_UPDATE) {
      const int pyr_lvl = gf_group->layer_depth[gf_index];
      for (int i = pyr_lvl; i <= MAX_ARF_LAYERS; ++i) {
        cpi->rc.active_best_quality[i] = q_pick;
      }
    }

    cm->current_frame.frame_type = INTER_FRAME;
  }
  memcpy(cpi->rc.active_best_quality, saved_active_best_quality,
         sizeof(saved_active_best_quality));
  cpi->rc.level1_qp = saved_level1_qp;
  cpi->rc.unresized_base_qindex = saved_unresized_base_qindex;
  realloc_bru_info(cm);
  int pframe_qindex;
  int tpl_gf_group_frames;
  TplInitSlotList init_slots;
  init_slots.count = 0;
  init_gop_frames_for_tpl(cpi, frame_params, gf_group, gop_eval,
                          &tpl_gf_group_frames, &init_slots, frame_input,
                          &pframe_qindex);
  // The reference-map setup in init_gop_frames_for_tpl only updates frame
  // pointers and never reads TPL statistics, so all newly selected,
  // non-aliased slots can be cleared here in one batch before first use.
  init_tpl_stats_slots(cpi, tpl_data, &init_slots);

  av2_init_tpl_stats(tpl_data);

  tpl_row_mt->sync_read_ptr = av2_tpl_row_mt_sync_read_dummy;
  tpl_row_mt->sync_write_ptr = av2_tpl_row_mt_sync_write_dummy;

  if (frame_params->frame_type == KEY_FRAME) {
    av2_init_mv_probs(cm);
  }
  av2_fill_mv_costs(cm->fc, cm->features.cur_frame_force_integer_mv,
                    cm->features.fr_mv_precision, &cpi->td.mb.mv_costs);

  tpl_setup_sync_pool(cpi);
  const int start_frame = gf_group->index;
  const int num_frames = tpl_gf_group_frames - start_frame;
  TplDispenseCtx *ctxs = NULL;
  uint8_t *is_disp = NULL;
  uint8_t *depends = NULL;
  int *deps_remaining = NULL;
  int *ctx_done = NULL;
  if (num_frames > 0) {
    CHECK_MEM_ERROR(cm, ctxs, avm_calloc(num_frames, sizeof(*ctxs)));
    CHECK_MEM_ERROR(cm, is_disp,
                    avm_calloc(num_frames, sizeof(*is_disp)));
    CHECK_MEM_ERROR(
        cm, depends,
        avm_calloc((size_t)num_frames * (size_t)num_frames, 1));
    CHECK_MEM_ERROR(cm, deps_remaining,
                    avm_calloc(num_frames, sizeof(*deps_remaining)));
    CHECK_MEM_ERROR(cm, ctx_done, avm_calloc(num_frames, sizeof(*ctx_done)));
  }

  setup_tpl_quant_context(cpi, pframe_qindex);
  int num_disp_frames = 0;
  for (int i = 0; i < num_frames; ++i) {
    const int frame_idx = start_frame + i;
    const FRAME_UPDATE_TYPE ut = gf_group->update_type[frame_idx];
    if (ut == INTNL_OVERLAY_UPDATE || ut == KFFLT_OVERLAY_UPDATE ||
        ut == OVERLAY_UPDATE)
      continue;
    is_disp[i] = 1;
    ++num_disp_frames;
    init_tpl_dispense_ctx(cpi, &ctxs[i], frame_idx, pframe_qindex);
  }

  // Dependency graph from reference mappings between pictures in this TPL
  // window. A picture is ready once every in-window reference picture has
  // completed dispenser rows and border extension.
  for (int i = 0; i < num_frames; ++i) {
    if (!is_disp[i]) continue;
    const int frame_idx = start_frame + i;
    TplDepFrame *const tf = &tpl_data->tpl_frame[frame_idx];
    for (int j = 0; j < INTER_REFS_PER_FRAME; ++j) {
      const int r = tf->ref_map_index[j];
      if (r >= start_frame && r < frame_idx) {
        const int ri = r - start_frame;
        if (is_disp[ri] && !depends[i * num_frames + ri]) {
          depends[i * num_frames + ri] = 1;
          ++deps_remaining[i];
        }
      }
    }
  }

  const int use_parallel = mt_info->num_workers > 1;
  if (use_parallel) {
    tpl_row_mt->sync_read_ptr = av2_tpl_row_mt_sync_read;
    tpl_row_mt->sync_write_ptr = av2_tpl_row_mt_sync_write;
  } else {
    tpl_row_mt->sync_read_ptr = av2_tpl_row_mt_sync_read_dummy;
    tpl_row_mt->sync_write_ptr = av2_tpl_row_mt_sync_write_dummy;
  }

  void *tpl_group = NULL;
  int tpl_group_failed = 0;
  const char *const group_env = getenv("AV2_TPL_GROUP");
  const int group_enabled = group_env == NULL || atoi(group_env) != 0;
  if (use_parallel && group_enabled) tpl_group = av2_tpl_group_begin(cpi);
  if (tpl_group != NULL) av2_tpl_group_refresh_workers(cpi, tpl_group);

  int team = use_parallel ? cpi->oxcf.max_threads : 1;
  if (mt_info->num_workers > 0 && mt_info->num_workers < team)
    team = mt_info->num_workers;
  if (mt_info->num_enc_workers > 0 && mt_info->num_enc_workers < team)
    team = mt_info->num_enc_workers;
  if (team < 1) team = 1;
  if (team > MAX_NUM_THREADS) team = MAX_NUM_THREADS;

  const BLOCK_SIZE tpl_bsize =
      convert_length_to_bsize(tpl_data->tpl_bsize_1d);
  const int tpl_mi_h = mi_size_high[tpl_bsize];
  const int tpl_mi_w = mi_size_wide[tpl_bsize];
  const int tpl_rows =
      (cm->mi_params.mi_rows + tpl_mi_h - 1) / tpl_mi_h;
  const int tpl_cols =
      (cm->mi_params.mi_cols + tpl_mi_w - 1) / tpl_mi_w;
  const int tpl_work = AVMMAX(1, tpl_rows * tpl_cols);

  int remaining = num_disp_frames;
  while (remaining > 0 && !tpl_group_failed) {
    int max_batch = TPL_MAX_CONCURRENT_PICTURES;
    if (team < max_batch) max_batch = team;
    if (!use_parallel) max_batch = 1;
    if (max_batch < 1) max_batch = 1;
    int ready[TPL_MAX_CONCURRENT_PICTURES];
    int nready = 0;
    for (int i = 0; i < num_frames && nready < max_batch; ++i) {
      if (is_disp[i] && !ctx_done[i] && deps_remaining[i] == 0) {
        ready[nready++] = i;
      }
    }
    if (nready == 0) {
      tpl_group_failed = 1;
      break;
    }

    int desired[TPL_MAX_CONCURRENT_PICTURES];
    int total_desired = 0;
    for (int p = 0; p < nready; ++p) {
      const int nsync = 1;
      int useful = (tpl_cols + nsync) / (nsync + 1);
      if (useful < 1) useful = 1;
      if (tpl_rows < useful) useful = tpl_rows;
      const int by_work =
          (tpl_work + TPL_MIN_BLOCKS_PER_WORKER - 1) /
          TPL_MIN_BLOCKS_PER_WORKER;
      if (by_work < useful) useful = by_work;
      if (useful < 1) useful = 1;
      desired[p] = useful;
      total_desired += useful;
    }
    int alloc[TPL_MAX_CONCURRENT_PICTURES] = { 0 };
    int width = 0;
    if (total_desired <= team) {
      for (int p = 0; p < nready; ++p) {
        alloc[p] = desired[p];
        width += alloc[p];
      }
    } else {
      for (int p = 0; p < nready; ++p) {
        alloc[p] = 1;
        width++;
      }
      while (width < team) {
        int best = -1;
        int best_score = -1;
        for (int p = 0; p < nready; ++p) {
          if (alloc[p] >= desired[p]) continue;
          const int score = tpl_work / alloc[p];
          if (score > best_score) {
            best_score = score;
            best = p;
          }
        }
        if (best < 0) break;
        ++alloc[best];
        ++width;
      }
    }
    if (width < 1) width = 1;
    if (width > team) width = team;

    TplDispenseBatch batch;
    memset(&batch, 0, sizeof(batch));
    batch.cpi = cpi;
    batch.num_pictures = nready;
    batch.total_lanes = width;
    int lane = 0;
    for (int p = 0; p < nready; ++p) {
      const int idx = ready[p];
      TplDispenseCtx *const ctx = &ctxs[idx];
      ctx->sync = &tpl_data->pic_mt_sync[p];
      av2_tpl_sync_reset(ctx->sync);
      ctx->rows = tpl_rows;
      batch.ctxs[p] = ctx;
      for (int k = 0; k < alloc[p] && lane < width; ++k) {
        batch.lane_ctx[lane++] = p;
      }
    }
    for (; lane < width; ++lane) batch.lane_ctx[lane] = 0;

    if (use_parallel) {
      if (tpl_group != NULL) {
        if (!av2_tpl_group_dispatch_aux_width(
                cpi, tpl_group, av2_tpl_dispense_batch_hook, &batch, width)) {
          tpl_group_failed = 1;
          break;
        }
      } else {
        av2_tpl_run_batch_mt(cpi, av2_tpl_dispense_batch_hook, &batch, width);
      }
    } else {
      av2_tpl_dispense_batch_hook(NULL, &batch);
    }

    for (int p = 0; p < nready; ++p) {
      const int idx = ready[p];
      if (!tpl_extend_frame_borders(
              cpi, tpl_group,
              tpl_data->tpl_frame[ctxs[idx].frame_idx].rec_picture,
              av2_num_planes(cm))) {
        tpl_group_failed = 1;
        break;
      }
    }
    if (tpl_group_failed) break;

    for (int p = 0; p < nready; ++p) {
      const int idx = ready[p];
      ctx_done[idx] = 1;
      --remaining;
      for (int j = 0; j < num_frames; ++j) {
        if (depends[j * num_frames + idx]) {
          if (deps_remaining[j] > 0) --deps_remaining[j];
        }
      }
    }
  }

  if (!tpl_group_failed) {
    for (int frame_idx = tpl_gf_group_frames - 1;
         frame_idx >= gf_group->index; --frame_idx) {
      const FRAME_UPDATE_TYPE ut = gf_group->update_type[frame_idx];
      if (ut == INTNL_OVERLAY_UPDATE || ut == KFFLT_OVERLAY_UPDATE ||
          ut == OVERLAY_UPDATE)
        continue;
      if (!mc_flow_synthesizer(cpi, frame_idx, tpl_group)) {
        tpl_group_failed = 1;
        break;
      }
    }
  }
  if (tpl_group != NULL) {
    av2_tpl_group_end(cpi, tpl_group);
    tpl_group = NULL;
  }
  avm_free(ctxs);
  avm_free(is_disp);
  avm_free(depends);
  avm_free(deps_remaining);
  avm_free(ctx_done);
  if (tpl_group_failed) {
    avm_internal_error(&cm->error, AVM_CODEC_ERROR, "TPL dispenser job failed");
  }

  av2_configure_buffer_updates(cpi, gf_group->update_type[gf_group->index]);
  cm->current_frame.frame_type = frame_params->frame_type;
  cm->immediate_output_picture = frame_params->immediate_output_picture;
}

#define TPL_RDMULT_MIN_CELLS 256

typedef struct TplRdmultJob {
  const TplDepStats *tpl_stats;
  double *out;
  double r0;
  double c;
  int tpl_stride;
  int base_rdmult;
  int mi_rows;
  int mi_cols_sr;
  int num_mi_w;
  int num_mi_h;
  int num_cols;
  int num_rows;
  int step;
  uint8_t block_mis_log2;
  int next_row;
} TplRdmultJob;

static AVM_INLINE void tpl_rdmult_compute_row(const TplRdmultJob *const job,
                                              int row) {
  for (int col = 0; col < job->num_cols; col++) {
    double intra_cost = 0.0, mc_dep_cost = 0.0;
    for (int mi_row = row * job->num_mi_h; mi_row < (row + 1) * job->num_mi_h;
         mi_row += job->step) {
      for (int mi_col = col * job->num_mi_w;
           mi_col < (col + 1) * job->num_mi_w; mi_col += job->step) {
        if (mi_row >= job->mi_rows || mi_col >= job->mi_cols_sr) continue;
        const TplDepStats *this_stats =
            &job->tpl_stats[av2_tpl_ptr_pos(mi_row, mi_col, job->tpl_stride,
                                            job->block_mis_log2)];
        const int64_t mc_dep_delta =
            RDCOST(job->base_rdmult, this_stats->mc_dep_rate,
                   this_stats->mc_dep_dist);
        intra_cost += (double)(this_stats->recrf_dist << RDDIV_BITS);
        mc_dep_cost +=
            (double)(this_stats->recrf_dist << RDDIV_BITS) + mc_dep_delta;
      }
    }
    const double rk = (intra_cost > 0.0 && mc_dep_cost > 0.0)
                          ? (intra_cost / mc_dep_cost)
                          : 1.0;
    const double r0 = (job->r0 > 1e-6) ? job->r0 : 1.0;
    const int index = row * job->num_cols + col;
    job->out[index] = rk / r0 + job->c;
  }
}

static int tpl_rdmult_worker_hook(void *arg1, void *arg2) {
  (void)arg1;
  TplRdmultJob *const job = (TplRdmultJob *)arg2;
  avm_clear_system_state();
  for (;;) {
    const int row = __atomic_fetch_add(&job->next_row, 1, __ATOMIC_RELAXED);
    if (row >= job->num_rows) break;
    tpl_rdmult_compute_row(job, row);
  }
  avm_clear_system_state();
  return 1;
}

void av2_tpl_rdmult_setup(AV2_COMP *cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  const GF_GROUP *const gf_group = &cpi->gf_group;
  const int tpl_idx = gf_group->index;

  assert(IMPLIES(gf_group->size > 0, tpl_idx < gf_group->size));

  cpi->tpl_frame_epoch++;
  if (tpl_idx >= MAX_TPL_FRAME_IDX) return;
  TplParams *const tpl_data = &cpi->tpl_data;
  const TplDepFrame *const tpl_frame = &tpl_data->tpl_frame[tpl_idx];

  if (!tpl_frame->is_valid) return;

  const TplDepStats *const tpl_stats = tpl_frame->tpl_stats_ptr;
  const int tpl_stride = tpl_frame->stride;
  const int mi_cols_sr = av2_pixels_to_mi(cm->width);

  const int block_size = BLOCK_16X16;
  const int num_mi_w = mi_size_wide[block_size];
  const int num_mi_h = mi_size_high[block_size];
  const int num_cols = (mi_cols_sr + num_mi_w - 1) / num_mi_w;
  const int num_rows = (cm->mi_params.mi_rows + num_mi_h - 1) / num_mi_h;
  const double c = 1.2;
  const int step = 1 << tpl_data->tpl_stats_block_mis_log2;

  avm_clear_system_state();

  const MultiThreadInfo *const mt_info = &cpi->mt_info;
  const int available = AVMMIN(mt_info->num_workers, mt_info->num_enc_workers);
  if (available > 1 &&
      (int64_t)num_rows * (int64_t)num_cols >= TPL_RDMULT_MIN_CELLS) {
    const int num_workers = AVMMIN(available, num_rows);
    if (num_workers > 1) {
      TplRdmultJob job;
      job.tpl_stats = tpl_stats;
      job.out = cpi->tpl_rdmult_scaling_factors;
      job.r0 = cpi->rd.r0;
      job.c = c;
      job.tpl_stride = tpl_stride;
      job.base_rdmult = tpl_frame->base_rdmult;
      job.mi_rows = cm->mi_params.mi_rows;
      job.mi_cols_sr = mi_cols_sr;
      job.num_mi_w = num_mi_w;
      job.num_mi_h = num_mi_h;
      job.num_cols = num_cols;
      job.num_rows = num_rows;
      job.step = step;
      job.block_mis_log2 = tpl_data->tpl_stats_block_mis_log2;
      job.next_row = 0;
      av2_tpl_run_aux_job(cpi, tpl_rdmult_worker_hook, &job, num_workers);
      avm_clear_system_state();
      return;
    }
  }

  // Loop through each 'block_size' X 'block_size' block.
  for (int row = 0; row < num_rows; row++) {
    for (int col = 0; col < num_cols; col++) {
      double intra_cost = 0.0, mc_dep_cost = 0.0;
      // Loop through each mi block.
      for (int mi_row = row * num_mi_h; mi_row < (row + 1) * num_mi_h;
           mi_row += step) {
        for (int mi_col = col * num_mi_w; mi_col < (col + 1) * num_mi_w;
             mi_col += step) {
          if (mi_row >= cm->mi_params.mi_rows || mi_col >= mi_cols_sr) continue;
          const TplDepStats *this_stats = &tpl_stats[av2_tpl_ptr_pos(
              mi_row, mi_col, tpl_stride, tpl_data->tpl_stats_block_mis_log2)];
          const int64_t mc_dep_delta =
              RDCOST(tpl_frame->base_rdmult, this_stats->mc_dep_rate,
                     this_stats->mc_dep_dist);
          intra_cost += (double)(this_stats->recrf_dist << RDDIV_BITS);
          mc_dep_cost +=
              (double)(this_stats->recrf_dist << RDDIV_BITS) + mc_dep_delta;
        }
      }
      const double rk = (intra_cost > 0.0 && mc_dep_cost > 0.0)
                            ? (intra_cost / mc_dep_cost)
                            : 1.0;
      const double r0 = (cpi->rd.r0 > 1e-6) ? cpi->rd.r0 : 1.0;
      const int index = row * num_cols + col;
      cpi->tpl_rdmult_scaling_factors[index] = rk / r0 + c;
    }
  }
  avm_clear_system_state();
}

void av2_tpl_rdmult_setup_sb(AV2_COMP *cpi, MACROBLOCK *const x,
                             BLOCK_SIZE sb_size, int mi_row, int mi_col) {
  AV2_COMMON *const cm = &cpi->common;
  GF_GROUP *gf_group = &cpi->gf_group;
  assert(IMPLIES(cpi->gf_group.size > 0,
                 cpi->gf_group.index < cpi->gf_group.size));
  const int tpl_idx = cpi->gf_group.index;
  if (tpl_idx >= MAX_TPL_FRAME_IDX) return;
  TplDepFrame *tpl_frame = &cpi->tpl_data.tpl_frame[tpl_idx];

  if (tpl_frame->is_valid == 0) return;
  if (!is_frame_tpl_eligible(gf_group, tpl_idx)) return;
  if (cpi->oxcf.q_cfg.aq_mode != NO_AQ) return;

  const int mi_col_sr = mi_col;
  const int mi_cols_sr = av2_pixels_to_mi(cm->width);
  const int sb_mi_width_sr = mi_size_wide[sb_size];

  const int bsize_base = BLOCK_16X16;
  const int num_mi_w = mi_size_wide[bsize_base];
  const int num_mi_h = mi_size_high[bsize_base];
  const int num_cols = (mi_cols_sr + num_mi_w - 1) / num_mi_w;
  const int num_rows = (cm->mi_params.mi_rows + num_mi_h - 1) / num_mi_h;
  const int num_bcols = (sb_mi_width_sr + num_mi_w - 1) / num_mi_w;
  const int num_brows = (mi_size_high[sb_size] + num_mi_h - 1) / num_mi_h;
  int row, col;

  double base_block_count = 0.0;
  double log_sum = 0.0;

  avm_clear_system_state();
  for (row = mi_row / num_mi_w;
       row < num_rows && row < mi_row / num_mi_w + num_brows; ++row) {
    for (col = mi_col_sr / num_mi_h;
         col < num_cols && col < mi_col_sr / num_mi_h + num_bcols; ++col) {
      const int index = row * num_cols + col;
      log_sum += log(cpi->tpl_rdmult_scaling_factors[index]);
      base_block_count += 1.0;
    }
  }

  const CommonQuantParams *quant_params = &cm->quant_params;
  const int orig_rdmult = av2_compute_rd_mult(
      cpi, quant_params->base_qindex + quant_params->y_dc_delta_q);
  const int new_rdmult =
      av2_compute_rd_mult(cpi, quant_params->base_qindex + x->delta_qindex +
                                   quant_params->y_dc_delta_q);
  const double scaling_factor = (double)new_rdmult / (double)orig_rdmult;

  double scale_adj = log(scaling_factor) - log_sum / base_block_count;
  scale_adj = exp(scale_adj);

  for (row = mi_row / num_mi_w;
       row < num_rows && row < mi_row / num_mi_w + num_brows; ++row) {
    for (col = mi_col_sr / num_mi_h;
         col < num_cols && col < mi_col_sr / num_mi_h + num_bcols; ++col) {
      const int index = row * num_cols + col;
      cpi->tpl_sb_rdmult_scaling_factors[index] =
          scale_adj * cpi->tpl_rdmult_scaling_factors[index];
      cpi->tpl_sb_rdmult_log_scaling_factors[index] =
          log(cpi->tpl_sb_rdmult_scaling_factors[index]);
    }
  }
  avm_clear_system_state();
}
