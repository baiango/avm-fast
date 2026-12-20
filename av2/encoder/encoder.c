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
#include <float.h>
#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "avm/avm_integer.h"
#include "av2/common/av2_common_int.h"
#include "av2/common/bru.h"
#include "config/avm_config.h"
#include "config/avm_dsp_rtcd.h"

#if CONFIG_DENOISE
#include "avm_dsp/grain_table.h"
#include "avm_dsp/noise_util.h"
#include "avm_dsp/noise_model.h"
#endif
#include "avm_dsp/psnr.h"
#if CONFIG_INTERNAL_STATS
#include "avm_dsp/ssim.h"
#endif
#include "avm_ports/avm_timer.h"
#include "avm_ports/mem.h"
#include "avm_ports/system_state.h"
#include "avm_scale/avm_scale.h"
#if CONFIG_BITSTREAM_DEBUG || CONFIG_MISMATCH_DEBUG
#include "avm_util/debug_util.h"
#include "avm_util/avm_thread.h"
#endif  // CONFIG_BITSTREAM_DEBUG || CONFIG_MISMATCH_DEBUG

#include "av2/common/alloccommon.h"
#include "av2/common/annexA.h"
#include "av2/common/av2_common_int.h"
#include "av2/common/filter.h"
#include "av2/common/gdf_block.h"
#include "av2/common/idct.h"
#include "av2/common/pred_common.h"
#include "av2/common/reconinter.h"
#include "av2/common/reconintra.h"
#include "av2/common/cfl.h"
#include "av2/common/resize.h"
#include "av2/common/tile_common.h"
#include "av2/common/tip.h"
#include "av2/common/av2_loopfilter.h"

#include "av2/encoder/aq_complexity.h"
#include "av2/encoder/aq_cyclicrefresh.h"
#include "av2/encoder/aq_variance.h"
#include "av2/encoder/bitstream.h"
#include "av2/encoder/bru.h"
#include "av2/encoder/context_tree.h"
#include "av2/encoder/encodeframe.h"
#include "av2/encoder/encodemv.h"
#include "av2/encoder/encode_strategy.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/lfmt.h"
#include "av2/encoder/search_threads.h"
#include "av2/encoder/encoder_alloc.h"
#include "av2/encoder/encoder_utils.h"
#include "av2/encoder/encodetxb.h"
#include "av2/encoder/ethread.h"
#include "av2/encoder/firstpass.h"
#include "av2/encoder/hash_motion.h"
#include "av2/encoder/hybrid_fwd_txfm.h"
#include "av2/encoder/intra_mode_search.h"
#include "av2/encoder/mv_prec.h"
#include "av2/encoder/pass2_strategy.h"
#include "av2/encoder/pickcdef.h"
#include "av2/encoder/banding_detection.h"
#include "av2/encoder/pickccso.h"
#include "av2/encoder/picklpf.h"
#include "av2/encoder/pickrst.h"
#include "av2/encoder/random.h"
#include "av2/encoder/ratectrl.h"
#include "av2/encoder/rc_utils.h"
#include "av2/encoder/rd.h"
#include "av2/encoder/rdopt.h"
#include "av2/encoder/reconinter_enc.h"
#include "av2/encoder/scale.h"
#include "av2/encoder/segmentation.h"
#include "av2/encoder/speed_features.h"
#include "av2/encoder/subgop.h"
#include "av2/encoder/temporal_filter.h"
#include "av2/encoder/tip_search.h"
#include "av2/encoder/tpl_model.h"

#if CONFIG_ML_PART_SPLIT
#include "av2/encoder/part_split_prune_tflite.h"
#endif  // CONFIG_ML_PART_SPLIT

#if CONFIG_DIP_EXT_PRUNING
#include "av2/encoder/intra_dip_mode_prune_tflite.h"
#endif  // CONFIG_DIP_EXT_PRUNING

void av2_release_scaled_references_cached(AV2_COMP *cpi);

#define DEFAULT_EXPLICIT_ORDER_HINT_BITS 7

#define DEF_MAX_DRL_REFMVS 4
#define DEF_MAX_DRL_REFBVS 4
#define NUM_SAME_REF_COMPOUND 2
#if CONFIG_ENTROPY_STATS
FRAME_COUNTS aggregate_fc;
#endif  // CONFIG_ENTROPY_STATS

// #define OUTPUT_YUV_REC
#ifdef OUTPUT_YUV_REC
FILE *yuv_rec_file;
#define FILE_NAME_LEN 100
#endif

static INLINE void Scale2Ratio(AVM_SCALING mode, int *hr, int *hs) {
  switch (mode) {
    case NORMAL:
      *hr = 1;
      *hs = 1;
      break;
    case FOURFIVE:
      *hr = 4;
      *hs = 5;
      break;
    case THREEFIVE:
      *hr = 3;
      *hs = 5;
      break;
    case THREEFOUR:
      *hr = 3;
      *hs = 4;
      break;
    case ONEFOUR:
      *hr = 1;
      *hs = 4;
      break;
    case ONEEIGHT:
      *hr = 1;
      *hs = 8;
      break;
    case ONETWO:
      *hr = 1;
      *hs = 2;
      break;
    default:
      *hr = 1;
      *hs = 1;
      assert(0);
      break;
  }
}

int av2_set_active_map(AV2_COMP *cpi, unsigned char *new_map_16x16, int rows,
                       int cols) {
  const CommonModeInfoParams *const mi_params = &cpi->common.mi_params;
  if (rows == mi_params->mb_rows && cols == mi_params->mb_cols) {
    unsigned char *const active_map_8x8 = cpi->active_map.map;
    const int mi_rows = mi_params->mi_rows;
    const int mi_cols = mi_params->mi_cols;
    const int row_scale = mi_size_high[BLOCK_16X16] == 2 ? 1 : 2;
    const int col_scale = mi_size_wide[BLOCK_16X16] == 2 ? 1 : 2;
    cpi->active_map.update = 1;
    if (new_map_16x16) {
      int r, c;
      for (r = 0; r < mi_rows; ++r) {
        for (c = 0; c < mi_cols; ++c) {
          active_map_8x8[r * mi_cols + c] =
              new_map_16x16[(r >> row_scale) * cols + (c >> col_scale)]
                  ? AM_SEGMENT_ID_ACTIVE
                  : AM_SEGMENT_ID_INACTIVE;
        }
      }
      cpi->active_map.enabled = 1;
    } else {
      cpi->active_map.enabled = 0;
    }
    return 0;
  } else {
    return -1;
  }
}

int av2_get_active_map(AV2_COMP *cpi, unsigned char *new_map_16x16, int rows,
                       int cols) {
  const CommonModeInfoParams *const mi_params = &cpi->common.mi_params;
  if (rows == mi_params->mb_rows && cols == mi_params->mb_cols &&
      new_map_16x16) {
    unsigned char *const seg_map_8x8 = cpi->enc_seg.map;
    const int mi_rows = mi_params->mi_rows;
    const int mi_cols = mi_params->mi_cols;
    const int row_scale = mi_size_high[BLOCK_16X16] == 2 ? 1 : 2;
    const int col_scale = mi_size_wide[BLOCK_16X16] == 2 ? 1 : 2;

    memset(new_map_16x16, !cpi->active_map.enabled, rows * cols);
    if (cpi->active_map.enabled) {
      int r, c;
      for (r = 0; r < mi_rows; ++r) {
        for (c = 0; c < mi_cols; ++c) {
          // Cyclic refresh segments are considered active despite not having
          // AM_SEGMENT_ID_ACTIVE
          new_map_16x16[(r >> row_scale) * cols + (c >> col_scale)] |=
              seg_map_8x8[r * mi_cols + c] != AM_SEGMENT_ID_INACTIVE;
        }
      }
    }
    return 0;
  } else {
    return -1;
  }
}

void av2_initialize_enc(void) {
  av2_rtcd();
  avm_dsp_rtcd();
  avm_scale_rtcd();
  av2_init_intra_predictors();
  av2_init_me_luts();
  av2_rc_init_minq_luts();
  av2_init_wedge_masks();
  init_cwp_masks();
  av2_init_stxfm_kernels();
  av2_init_stxfm_gather_maps();
}

static AVM_INLINE int mgrid_chunk_equal(MB_MODE_INFO *const *a,
                                        MB_MODE_INFO *const *b, int n) {
  for (int i = 0; i < n; ++i) {
    if (a[i] != b[i]) return 0;
  }
  return 1;
}

static void update_segmentation_map_strip(AV2_COMP *cpi, int row_start,
                                         int row_end) {
  AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int mi_cols = mi_params->mi_cols;
  const int mi_stride = mi_params->mi_stride;
  const bool reuse_prev_rows = cpi->oxcf.q_cfg.aq_mode == VARIANCE_AQ;
  MB_MODE_INFO **mi_4x4_ptr =
      mi_params->mi_grid_base + (size_t)row_start * mi_stride;
  uint8_t *cache_ptr =
      cm->cur_frame->seg_map + (size_t)row_start * mi_cols;
  MB_MODE_INFO **prev_mi_4x4 = NULL;
  uint8_t *prev_cache = NULL;
  enum { SEG_MAP_CHUNK_COLS = 8 };  // 64 bytes of row pointers.

  for (int row = row_start; row < row_end; row++) {
    MB_MODE_INFO **const mi_4x4 = mi_4x4_ptr;
    uint8_t *const cache = cache_ptr;
    if (reuse_prev_rows && row > row_start) {
      for (int col = 0; col < mi_cols; col += SEG_MAP_CHUNK_COLS) {
        const int chunk_end = AVMMIN(col + SEG_MAP_CHUNK_COLS, mi_cols);
        const int n = chunk_end - col;
        if (mgrid_chunk_equal(mi_4x4 + col, prev_mi_4x4 + col, n)) {
          memcpy(cache + col, prev_cache + col, (size_t)n);
          continue;
        }
        int c = col;
        while (c < chunk_end) {
          MB_MODE_INFO *const mi = mi_4x4[c];
          const int start = c++;
          while (c < chunk_end && mi_4x4[c] == mi) c++;
          const int run = c - start;
          if (run > 1) {
            memset(cache + start, mi->segment_id, (size_t)run);
          } else {
            cache[start] = mi->segment_id;
          }
        }
      }
    } else {
      int col = 0;
      while (col < mi_cols) {
        MB_MODE_INFO *const mi = mi_4x4[col];
        const int start = col++;
        while (col < mi_cols && mi_4x4[col] == mi) col++;
        const int run = col - start;
        if (run > 1) {
          memset(cache + start, mi->segment_id, (size_t)run);
        } else {
          cache[start] = mi->segment_id;
        }
      }
    }
    prev_mi_4x4 = mi_4x4;
    prev_cache = cache;
    mi_4x4_ptr += mi_stride;
    cache_ptr += mi_cols;
  }
}

typedef struct SegMapStripTask {
  AV2_COMP *cpi;
  const int *starts;
  int nstrips;
  int next_strip;
} SegMapStripTask;

static int seg_map_strip_worker_hook(void *arg1, void *arg2) {
  SegMapStripTask *const task = (SegMapStripTask *)arg1;
  (void)arg2;
  for (;;) {
    const int strip =
        __atomic_fetch_add(&task->next_strip, 1, __ATOMIC_RELAXED);
    if (strip >= task->nstrips) break;
    update_segmentation_map_strip(task->cpi, task->starts[strip],
                                  task->starts[strip + 1]);
  }
  return 1;
}

typedef struct SegMapRangeTask {
  AV2_COMP *cpi;
  int row_start;
  int row_end;
} SegMapRangeTask;

static int seg_map_range_task(void *arg) {
  SegMapRangeTask *const t = (SegMapRangeTask *)arg;
  update_segmentation_map_strip(t->cpi, t->row_start, t->row_end);
  return 1;
}

static void update_reference_segmentation_map(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int mi_cols = mi_params->mi_cols;
  const int mi_rows = mi_params->mi_rows;
  const int mi_stride = mi_params->mi_stride;
  const bool reuse_prev_rows = cpi->oxcf.q_cfg.aq_mode == VARIANCE_AQ;
  if (mi_rows > 1 && mi_cols > 0 && cpi->mt_info.workers != NULL &&
      cpi->mt_info.num_workers > 1) {
    int nworkers = cpi->mt_info.num_workers;
    while (nworkers > 1 &&
           cpi->mt_info.workers[nworkers - 1].status_ != OK) {
      --nworkers;
    }
    const int nstrips = AVMMIN(nworkers, mi_rows);
    if (nstrips > 1) {
      int *starts = (int *)avm_malloc((size_t)(nstrips + 1) * sizeof(*starts));
      if (starts != NULL) {
        starts[0] = 0;
        starts[nstrips] = mi_rows;
        const uint8_t *const cache_base = cm->cur_frame->seg_map;
        for (int k = 1; k < nstrips; ++k) {
          const int lo = starts[k - 1] + 1;
          const int hi = mi_rows - (nstrips - k);
          int target = (int)(((int64_t)k * mi_rows) / nstrips);
          if (target < lo) target = lo;
          if (target > hi) target = hi;
          int best = target;
          int best_diff = INT_MAX;
          for (int row = lo; row <= hi; ++row) {
            if ((((uintptr_t)cache_base + (size_t)row * mi_cols) & 63) == 0) {
              const int diff = row > target ? row - target : target - row;
              if (diff < best_diff) {
                best_diff = diff;
                best = row;
              }
            }
          }
          starts[k] = best;
        }
        AVxTaskGroup *const task_group =
            (AVxTaskGroup *)cpi->mt_info.task_group;
        if (task_group != NULL) {
          SegMapRangeTask ranges[MAX_NUM_THREADS];
          void *range_args[MAX_NUM_THREADS];
          for (int k = 0; k < nstrips; ++k) {
            ranges[k].cpi = cpi;
            ranges[k].row_start = starts[k];
            ranges[k].row_end = starts[k + 1];
            range_args[k] = &ranges[k];
          }
          const int ok = avm_task_group_run(
              task_group, seg_map_range_task, range_args, nstrips,
              cpi->mt_info.workers, nworkers);
          avm_free(starts);
          if (ok) return;
        } else {
          SegMapStripTask task;
          task.cpi = cpi;
          task.starts = starts;
          task.nstrips = nstrips;
          task.next_strip = 0;
          const AVxWorkerInterface *const winterface =
              avm_get_worker_interface();
          AVxWorker *const workers = cpi->mt_info.workers;
          for (int i = 1; i < nworkers; ++i) {
            AVxWorker *const worker = &workers[i];
            worker->hook = seg_map_strip_worker_hook;
            worker->data1 = &task;
            worker->data2 = NULL;
            worker->had_error = 0;
            winterface->launch(worker);
          }
          {
            AVxWorker *const worker = &workers[0];
            worker->hook = seg_map_strip_worker_hook;
            worker->data1 = &task;
            worker->data2 = NULL;
            worker->had_error = 0;
            winterface->execute(worker);
          }
          int had_error = workers[0].had_error;
          for (int i = 1; i < nworkers; ++i) {
            if (!winterface->sync(&workers[i])) had_error = 1;
          }
          avm_free(starts);
          if (!had_error) return;
        }
      }
    }
  }
  MB_MODE_INFO **mi_4x4_ptr = mi_params->mi_grid_base;
  uint8_t *cache_ptr = cm->cur_frame->seg_map;
  MB_MODE_INFO **prev_mi_4x4 = NULL;
  uint8_t *prev_cache = NULL;
  enum { SEG_MAP_CHUNK_COLS = 8 };  // 64 bytes of row pointers.

  for (int row = 0; row < mi_rows; row++) {
    MB_MODE_INFO **const mi_4x4 = mi_4x4_ptr;
    uint8_t *const cache = cache_ptr;
    if (reuse_prev_rows && row > 0) {
      for (int col = 0; col < mi_cols; col += SEG_MAP_CHUNK_COLS) {
        const int chunk_end = AVMMIN(col + SEG_MAP_CHUNK_COLS, mi_cols);
        const int n = chunk_end - col;
        if (mgrid_chunk_equal(mi_4x4 + col, prev_mi_4x4 + col, n)) {
          memcpy(cache + col, prev_cache + col, (size_t)n);
          continue;
        }
        int c = col;
        while (c < chunk_end) {
          MB_MODE_INFO *const mi = mi_4x4[c];
          const int start = c++;
          while (c < chunk_end && mi_4x4[c] == mi) c++;
          const int run = c - start;
          if (run > 1) {
            memset(cache + start, mi->segment_id, (size_t)run);
          } else {
            cache[start] = mi->segment_id;
          }
        }
      }
    } else {
      int col = 0;
      while (col < mi_cols) {
        MB_MODE_INFO *const mi = mi_4x4[col];
        const int start = col++;
        while (col < mi_cols && mi_4x4[col] == mi) col++;
        const int run = col - start;
        if (run > 1) {
          memset(cache + start, mi->segment_id, (size_t)run);
        } else {
          cache[start] = mi->segment_id;
        }
      }
    }
    prev_mi_4x4 = mi_4x4;
    prev_cache = cache;
    mi_4x4_ptr += mi_stride;
    cache_ptr += mi_cols;
  }
}

void av2_new_framerate(AV2_COMP *cpi, double framerate) {
  cpi->framerate = framerate < 0.1 ? 30 : framerate;
  av2_rc_update_framerate(cpi, cpi->common.width, cpi->common.height);
}

static void update_frame_size(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCKD *const xd = &cpi->td.mb.e_mbd;

  // Setup mi_params here; actual MI/SBI/mbmi_ext_info buffer allocation is
  // deferred to the encode stage via alloc_mb_mode_info_buffers().
  CommonModeInfoParams *const mi_params = &cm->mi_params;
  mi_params->set_mb_mi(mi_params, cm->width, cm->height, cpi->oxcf.speed);

  av2_init_macroblockd(cm, xd);

  const BLOCK_SIZE sb_size = av2_select_sb_size(cpi);
  if (!cpi->seq_params_locked) {
    set_sb_size(cm, sb_size);
  } else {
    av2_set_frame_sb_size(cm, sb_size);
  }
  cpi->td.sb_size = cm->sb_size;

  av2_set_tile_info(cm, &cpi->oxcf.tile_cfg, cpi->oxcf.resize_cfg.resize_mode);
  av2_tile_planner_maybe_apply(cpi);
}

static INLINE int does_level_match(int width, int height, double fps,
                                   int lvl_width, int lvl_height,
                                   double lvl_fps, int lvl_dim_mult) {
  const int64_t lvl_luma_pels = lvl_width * lvl_height;
  const double lvl_display_sample_rate = lvl_luma_pels * lvl_fps;
  const int64_t luma_pels = width * height;
  const double display_sample_rate = luma_pels * fps;
  return luma_pels <= lvl_luma_pels &&
         display_sample_rate <= lvl_display_sample_rate &&
         width <= lvl_width * lvl_dim_mult &&
         height <= lvl_height * lvl_dim_mult;
}

static INLINE int check_tile_constraints(int width, int height,
                                         const TileConfig *tile_cfg, int level,
                                         int tier) {
  // The unrestricted level (31), all tile configurations are allowed
  if (level == SEQ_LEVEL_MAX) return 1;

  // Get scaling factor
  const int tier_idx = (tier > 0) ? 1 : 0;
  const int width_scaling = av2_tile_width_scaling_factor[tier_idx][level];
  const int area_scaling = av2_tile_area_scaling_factor[tier_idx][level];

  // Calculate max tile width and area in pixels for this level/tier
  const int max_tile_width = (width_scaling * MAX_TILE_WIDTH) >> 2;
  const int max_tile_area = (area_scaling * MAX_TILE_AREA) >> 2;

  // Calculate
  if (tile_cfg->tile_width_count == 0 && tile_cfg->tile_height_count == 0) {
    const int tile_cols =
        1 << tile_cfg->tile_columns;  // tile_columns is in log 2
    const int tile_rows = 1 << tile_cfg->tile_rows;
    const int tile_width = (width + tile_cols - 1) / tile_cols;
    const int tile_height = (height + tile_rows - 1) / tile_rows;

    if (tile_width > max_tile_width) return 0;
    if ((tile_width * tile_height) > max_tile_area) return 0;
  }
  return 1;
}

static void set_bitstream_level_tier(AV2_COMP *cpi, AV2_COMMON *cm, int width,
                                     int height, double init_framerate,
                                     const TileConfig *tile_cfg) {
  // TODO(any): This is a placeholder function that only addresses dimensions
  // and max display sample rates.
  // Need to add checks for max bit rate, max decoded luma sample rate, header
  // rate, etc. that are not covered by this function.
  AV2_LEVEL level = SEQ_LEVEL_MAX;
  if (does_level_match(width, height, init_framerate, 512, 288, 30.0, 4) &&
      check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_2_0, 0)) {
    level = SEQ_LEVEL_2_0;
  } else if (does_level_match(width, height, init_framerate, 704, 396, 30.0,
                              4) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_2_1,
                                    0)) {
    level = SEQ_LEVEL_2_1;
  } else if (does_level_match(width, height, init_framerate, 1088, 612, 30.0,
                              4) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_3_0,
                                    0)) {
    level = SEQ_LEVEL_3_0;
  } else if (does_level_match(width, height, init_framerate, 1376, 774, 30.0,
                              4) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_3_1,
                                    0)) {
    level = SEQ_LEVEL_3_1;
  } else if (does_level_match(width, height, init_framerate, 2048, 1152, 30.0,
                              3) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_4_0,
                                    0)) {
    level = SEQ_LEVEL_4_0;
  } else if (does_level_match(width, height, init_framerate, 2048, 1152, 60.0,
                              3) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_4_1,
                                    0)) {
    level = SEQ_LEVEL_4_1;
  } else if (does_level_match(width, height, init_framerate, 4096, 2176, 30.0,
                              2) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_5_0,
                                    0)) {
    level = SEQ_LEVEL_5_0;
  } else if (does_level_match(width, height, init_framerate, 4096, 2176, 60.0,
                              2) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_5_1,
                                    0)) {
    level = SEQ_LEVEL_5_1;
  } else if (does_level_match(width, height, init_framerate, 4096, 2176, 120.0,
                              2) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_5_2,
                                    0)) {
    level = SEQ_LEVEL_5_2;
  } else if (does_level_match(width, height, init_framerate, 8192, 4352, 30.0,
                              2) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_6_0,
                                    0)) {
    level = SEQ_LEVEL_6_0;
  } else if (does_level_match(width, height, init_framerate, 8192, 4352, 60.0,
                              2) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_6_1,
                                    0)) {
    level = SEQ_LEVEL_6_1;
  } else if (does_level_match(width, height, init_framerate, 8192, 4352, 120.0,
                              2) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_6_2,
                                    0)) {
    level = SEQ_LEVEL_6_2;
  } else if (does_level_match(width, height, init_framerate, 16384, 8704, 30.0,
                              2) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_7_0,
                                    0)) {
    level = SEQ_LEVEL_7_0;
  } else if (does_level_match(width, height, init_framerate, 16384, 8704, 60.0,
                              2) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_7_1,
                                    0)) {
    level = SEQ_LEVEL_7_1;
  } else if (does_level_match(width, height, init_framerate, 16384, 8704, 120.0,
                              2) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_7_2,
                                    0)) {
    level = SEQ_LEVEL_7_2;
  } else if (does_level_match(width, height, init_framerate, 32768, 17408, 30.0,
                              2) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_8_0,
                                    0)) {
    level = SEQ_LEVEL_8_0;
  } else if (does_level_match(width, height, init_framerate, 32768, 17408, 60.0,
                              2) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_8_1,
                                    0)) {
    level = SEQ_LEVEL_8_1;
  } else if (does_level_match(width, height, init_framerate, 32768, 17408,
                              120.0, 2) &&
             check_tile_constraints(width, height, tile_cfg, SEQ_LEVEL_8_2,
                                    0)) {
    level = SEQ_LEVEL_8_2;
  }

  SequenceHeader *const seq_params = &cm->seq_params;
  for (int i = 0; i < MAX_NUM_OPERATING_POINTS; ++i) {
    cpi->level_idx[i] = level;
    // Set the maximum parameters for bitrate and buffer size for this profile,
    // level, and tier
    seq_params->op_params[i].bitrate = av2_max_level_bitrate(
        cm->seq_params.seq_profile_idc, cpi->level_idx[i], cpi->tier[i]);
    // Level with seq_level_idx = 31 returns a high "dummy" bitrate to pass the
    // check
    if (seq_params->op_params[i].bitrate == 0)
      avm_internal_error(
          &cm->error, AVM_CODEC_UNSUP_BITSTREAM,
          "AV2 does not support this combination of profile, level, and tier.");
    // Buffer size in bits/s is bitrate in bits/s * 1 s
    seq_params->op_params[i].buffer_size = seq_params->op_params[i].bitrate;
  }
}

void av2_init_seq_coding_tools(AV2_COMP *cpi, SequenceHeader *seq,
                               AV2_COMMON *cm, const AV2EncoderConfig *oxcf) {
  const FrameDimensionCfg *const frm_dim_cfg = &oxcf->frm_dim_cfg;
  const ToolCfg *const tool_cfg = &oxcf->tool_cfg;

  seq->still_picture =
      (tool_cfg->force_video_mode == 0) && (oxcf->input_cfg.limit == 1);
  seq->single_picture_header_flag = seq->still_picture;
  seq->single_picture_header_flag &= !tool_cfg->full_still_picture_hdr;
  seq->monotonic_output_order_flag =
      seq->still_picture || tool_cfg->monotonic_output_order;
  seq->force_screen_content_tools = 2;
  seq->force_integer_mv = 2;
  if (oxcf->kf_cfg.sframe_type == RAS_FRAME)
    seq->order_hint_info.order_hint_bits_minus_1 =
        DEFAULT_EXPLICIT_ORDER_HINT_BITS - 1;  // 7
  else if (oxcf->kf_cfg.key_freq_min == 9999 &&
           oxcf->kf_cfg.key_freq_max == 9999 && oxcf->kf_cfg.sframe_mode != 0)
    seq->order_hint_info.order_hint_bits_minus_1 =
        DEFAULT_EXPLICIT_ORDER_HINT_BITS - 4;
  else if (oxcf->kf_cfg.key_freq_min == 65 && oxcf->kf_cfg.key_freq_max == 65)
    seq->order_hint_info.order_hint_bits_minus_1 =
        DEFAULT_EXPLICIT_ORDER_HINT_BITS - 1;  // 7
  else if (oxcf->kf_cfg.key_freq_min == 0 && oxcf->kf_cfg.key_freq_max == 0)
    seq->order_hint_info.order_hint_bits_minus_1 = 0;  // 1 bit
  else
    seq->order_hint_info.order_hint_bits_minus_1 =
        DEFAULT_EXPLICIT_ORDER_HINT_BITS - 1;
  seq->enable_bru = seq->single_picture_header_flag ? 0 : tool_cfg->enable_bru;
  seq->enable_explicit_ref_frame_map =
      seq->single_picture_header_flag
          ? 0
          : oxcf->ref_frm_cfg.explicit_ref_frame_map;
  if (oxcf->tool_cfg.max_drl_refmvs == 0) {
    seq->def_max_drl_bits = DEF_MAX_DRL_REFMVS - 1;
  } else {
    seq->def_max_drl_bits = oxcf->tool_cfg.max_drl_refmvs - 1;
  }
  // Disable frame by frame update for now. Can be changed later.
  seq->allow_frame_max_drl_bits = 0;
  if (seq->single_picture_header_flag) {
    seq->def_max_drl_bits = MIN_MAX_DRL_BITS;
    seq->allow_frame_max_drl_bits = 0;
  }
  if (oxcf->tool_cfg.max_drl_refbvs == 0) {
    seq->def_max_bvp_drl_bits = DEF_MAX_DRL_REFBVS - 1;
  } else {
    seq->def_max_bvp_drl_bits = oxcf->tool_cfg.max_drl_refbvs - 1;
  }
  // Disable frame by frame update for now. Can be changed later.
  seq->allow_frame_max_bvp_drl_bits = 0;
  seq->num_same_ref_compound =
      seq->single_picture_header_flag ? 0 : NUM_SAME_REF_COMPOUND;

  seq->max_frame_width = frm_dim_cfg->forced_max_frame_width
                             ? frm_dim_cfg->forced_max_frame_width
                             : frm_dim_cfg->width;
  seq->max_frame_height = frm_dim_cfg->forced_max_frame_height
                              ? frm_dim_cfg->forced_max_frame_height
                              : frm_dim_cfg->height;
  seq->tile_params.allow_tile_info_change = 0;
  if (!seq->still_picture && oxcf->kf_cfg.key_freq_max > 0) {
    av2_set_seq_tile_info(seq, oxcf);
    seq->seq_tile_info_present_flag = 1;
  } else {
    seq->seq_tile_info_present_flag = 0;
  }

  seq->seg_params.allow_seg_info_change = 1;
  if (!seq->still_picture && oxcf->kf_cfg.key_freq_max > 0) {
    seq->seq_seg_info_present_flag = 1;
  } else {
    // For image coding turn seq level seg features off
    seq->seq_seg_info_present_flag = 0;
  }

  seq->num_bits_width =
      (seq->max_frame_width > 1) ? get_msb(seq->max_frame_width - 1) + 1 : 1;
  seq->num_bits_height =
      (seq->max_frame_height > 1) ? get_msb(seq->max_frame_height - 1) + 1 : 1;
  assert(seq->num_bits_width <= 16);
  assert(seq->num_bits_height <= 16);

  seq->order_hint_info.enable_ref_frame_mvs = tool_cfg->ref_frame_mvs_present;
  seq->order_hint_info.reduced_ref_frame_mvs_mode =
      tool_cfg->reduced_ref_frame_mvs_mode;
  seq->disable_loopfilters_across_tiles =
      tool_cfg->disable_loopfilters_across_tiles;
  {
    const char *const row_seg_env = getenv("AVM_ENTROPY_ROW_SEGMENTS");
    const int row_segments_enabled =
        row_seg_env != NULL && row_seg_env[0] != '\0' &&
        strcmp(row_seg_env, "0") != 0;
    seq->entropy_row_segments = (uint8_t)row_segments_enabled;
    seq->seq_extension_present_flag = row_segments_enabled;
  }
  seq->enable_cdef = tool_cfg->enable_cdef;
  seq->enable_gdf = tool_cfg->enable_gdf;
  seq->gdf_unit_matches_sb_size = tool_cfg->gdf_unit_matches_sb;
  seq->enable_restoration = tool_cfg->enable_restoration;
  seq->enable_ccso = tool_cfg->enable_ccso;
  seq->ccso_unit_matches_sb_size = tool_cfg->ccso_unit_matches_sb;
  seq->enable_band_metadata = tool_cfg->enable_band_metadata;
  seq->enable_lf_sub_pu =
      seq->single_picture_header_flag ? 0 : tool_cfg->enable_lf_sub_pu;
  seq->enable_opfl_refine = seq->single_picture_header_flag
                                ? AVM_OPFL_REFINE_NONE
                                : tool_cfg->enable_opfl_refine;
  seq->enable_tip = seq->single_picture_header_flag ? 0 : tool_cfg->enable_tip;
  seq->enable_tip_refinemv = tool_cfg->enable_tip_refinemv;
  seq->enable_tip_hole_fill = seq->enable_tip != 0;
  seq->enable_tip_explicit_qp = 0;
  seq->enable_mv_traj =
      seq->single_picture_header_flag ? 0 : tool_cfg->enable_mv_traj;
  seq->enable_bawp = tool_cfg->enable_bawp;
  seq->enable_cwp = seq->single_picture_header_flag ? 0 : tool_cfg->enable_cwp;
  seq->enable_imp_msk_bld =
      seq->single_picture_header_flag ? 0 : tool_cfg->enable_imp_msk_bld;
  seq->seq_enabled_motion_modes =
      oxcf->motion_mode_cfg.seq_enabled_motion_modes;

  uint8_t warp_delta_enabled =
      (seq->seq_enabled_motion_modes & (1 << WARP_DELTA)) != 0 ? 1 : 0;
  ;
  seq->seq_frame_motion_modes_present_flag = 0;  // in CTC set that flag to 0
  seq->enable_six_param_warp_delta =
      warp_delta_enabled ? oxcf->motion_mode_cfg.enable_six_param_warp_delta
                         : 0;

  seq->enable_ext_partitions = oxcf->part_cfg.enable_ext_partitions;
  seq->enable_uneven_4way_partitions =
      oxcf->part_cfg.enable_uneven_4way_partitions;
  const int max_ratio = oxcf->part_cfg.max_partition_aspect_ratio;
  seq->max_pb_aspect_ratio_log2_m1 =
      max_ratio == 2 ? 0 : (max_ratio == 4 ? 1 : 2);
  seq->enable_masked_compound = oxcf->comp_type_cfg.enable_masked_comp;
  seq->enable_intra_edge_filter = oxcf->intra_mode_cfg.enable_intra_edge_filter;
  seq->enable_intra_dip = oxcf->intra_mode_cfg.enable_intra_dip;

  seq->enable_sdp = oxcf->part_cfg.enable_sdp;
  seq->enable_extended_sdp =
      seq->single_picture_header_flag ? 0 : oxcf->part_cfg.enable_extended_sdp;
  seq->enable_mrls = oxcf->intra_mode_cfg.enable_mrls;
  seq->enable_fsc = oxcf->intra_mode_cfg.enable_fsc;
  if (!seq->enable_fsc) {
    seq->enable_idtx_intra = oxcf->intra_mode_cfg.enable_idtx_intra;
  } else {
    seq->enable_idtx_intra = 1;
  }
  seq->enable_ist = oxcf->txfm_cfg.enable_ist;
  seq->enable_inter_ist = oxcf->txfm_cfg.enable_inter_ist;
  seq->enable_chroma_dctonly = oxcf->txfm_cfg.enable_chroma_dctonly;
  seq->enable_cfl_intra = oxcf->intra_mode_cfg.enable_cfl_intra;
  seq->enable_mhccp = oxcf->intra_mode_cfg.enable_mhccp;
  seq->enable_inter_ddt =
      seq->single_picture_header_flag ? 0 : oxcf->txfm_cfg.enable_inter_ddt;
  // Note: we always keep the sequence header flag `reduced_tx_part_set` off,
  // ignoring the encoder option `oxcf->txfm_cfg.reduced_tx_part_set`. This is
  // because the restricting the transform partition types during encoder RDO
  // only has been found to be more compression-efficient than using the
  // sequence header option.
  seq->reduced_tx_part_set = 0;
  seq->enable_cctx = oxcf->txfm_cfg.enable_cctx;
  seq->enable_ibp = oxcf->intra_mode_cfg.enable_ibp;
  seq->enable_adaptive_mvd =
      seq->single_picture_header_flag ? 0 : tool_cfg->enable_adaptive_mvd;
  seq->enable_flex_mvres =
      seq->single_picture_header_flag ? 0 : tool_cfg->enable_flex_mvres;
  seq->cfl_ds_filter_index = tool_cfg->select_cfl_ds_filter;
  seq->enable_joint_mvd = tool_cfg->enable_joint_mvd;
  seq->enable_refinemv =
      seq->single_picture_header_flag ? 0 : tool_cfg->enable_refinemv;
  seq->enable_mvd_sign_derive =
      seq->single_picture_header_flag ? 0 : tool_cfg->enable_mvd_sign_derive;

  set_bitstream_level_tier(cpi, cm, frm_dim_cfg->width, frm_dim_cfg->height,
                           oxcf->input_cfg.init_framerate, &oxcf->tile_cfg);

  seq->seq_max_level_idx = cpi->level_idx[0];

  if (seq->operating_points_cnt_minus_1 == 0) {
    seq->operating_point_idc[0] = 0;
  } else {
    // Set operating_point_idc[] such that the i=0 point corresponds to the
    // highest quality operating point (all layers), and subsequent
    // operarting points (i > 0) are lower quality corresponding to
    // skip decoding enhancement  layers (temporal first).
    int i = 0;
    assert(seq->operating_points_cnt_minus_1 ==
           (int)(cm->number_mlayers * cm->number_tlayers - 1));
    for (unsigned int sl = 0; sl < cm->number_mlayers; sl++) {
      for (unsigned int tl = 0; tl < cm->number_tlayers; tl++) {
        seq->operating_point_idc[i] =
            (~(~0u << (cm->number_mlayers - sl)) << MAX_NUM_TLAYERS) |
            ~(~0u << (cm->number_tlayers - tl));
        i++;
      }
    }
  }

  // layer dependency information
  seq->max_tlayer_id = cm->number_tlayers - 1;
  seq->max_mlayer_id = cm->number_mlayers - 1;
  seq->tlayer_dependency_present_flag = 0;
  seq->mlayer_dependency_present_flag = 0;
  setup_default_temporal_layer_dependency_structure(seq);
  setup_default_embedded_layer_dependency_structure(seq);
  seq->seq_max_mlayer_cnt = cm->number_mlayers;

  // delta_q
  seq->base_y_dc_delta_q = 0;
  seq->base_uv_dc_delta_q = 0;
  // Note if equal_ac_dc_q is on, then:
  // seq->y_dc_delta_q_enabled == 0
  // seq->uv_dc_delta_q_enabled == 0
  // seq->base_uv_dc_delta_q == seq->base_uv_ac_delta_q
  seq->equal_ac_dc_q = 1;

  seq->base_uv_ac_delta_q = 0;
  seq->y_dc_delta_q_enabled = 0;
  seq->uv_dc_delta_q_enabled = 0;
  seq->uv_ac_delta_q_enabled = 0;
  const int is_360p_or_larger =
      AVMMIN(seq->max_frame_width, seq->max_frame_height) >= 360;
  const int is_720p_or_larger =
      AVMMIN(seq->max_frame_width, seq->max_frame_height) >= 720;
  if (!is_360p_or_larger) {
    seq->base_y_dc_delta_q = 0;
    seq->base_uv_dc_delta_q = 0;
    seq->base_uv_ac_delta_q = 0;
  } else if (!is_720p_or_larger) {
    seq->base_y_dc_delta_q = 0;
    seq->base_uv_dc_delta_q = 0;
    seq->base_uv_ac_delta_q = 0;
  } else {
    seq->base_y_dc_delta_q = 0;
    seq->base_uv_dc_delta_q = 0;
    seq->base_uv_ac_delta_q = 0;
  }
  assert(IMPLIES(seq->equal_ac_dc_q, seq->y_dc_delta_q_enabled == 0 &&
                                         seq->base_y_dc_delta_q == 0));
  assert(IMPLIES(seq->equal_ac_dc_q,
                 seq->uv_dc_delta_q_enabled == 0 &&
                     seq->base_uv_dc_delta_q == seq->base_uv_ac_delta_q));

  seq->enable_refmvbank = tool_cfg->enable_refmvbank;
  // Bitstream conformance: a coded video sequence containing an OBU_SWITCH
  // frame must satisfy one of the BAWP/IBC/OPFL/RefineMV constraints in the
  // spec
  seq->enable_drl_reorder = tool_cfg->enable_drl_reorder;

  seq->conf.conf_win_enabled_flag = oxcf->tool_cfg.enable_cropping_window;
  if (seq->conf.conf_win_enabled_flag) {
    seq->conf.conf_win_left_offset = oxcf->tool_cfg.crop_win_left_offset;
    seq->conf.conf_win_top_offset = oxcf->tool_cfg.crop_win_top_offset;
    seq->conf.conf_win_right_offset = oxcf->tool_cfg.crop_win_right_offset;
    seq->conf.conf_win_bottom_offset = oxcf->tool_cfg.crop_win_bottom_offset;
  } else {
    seq->conf.conf_win_left_offset = 0;
    seq->conf.conf_win_top_offset = 0;
    seq->conf.conf_win_right_offset = 0;
    seq->conf.conf_win_bottom_offset = 0;
  }

  seq->enable_cdef_on_skip_txfm = seq->single_picture_header_flag
                                      ? CDEF_ON_SKIP_TXFM_ADAPTIVE
                                      : tool_cfg->enable_cdef_on_skip_txfm;
  // If seq->single_picture_header_flag is equal to 1, setting both
  // enable_avg_cdf and avg_cdf_type to 1 allows us to omit the
  // context_update_tile_id syntax element in tile_info(), which is part of
  // uncompressed_header().
  seq->enable_avg_cdf =
      seq->single_picture_header_flag ? 1 : tool_cfg->enable_avg_cdf;
  seq->avg_cdf_type =
      seq->single_picture_header_flag ? 1 : tool_cfg->avg_cdf_type;
  seq->enable_tcq =
      is_lossless_requested(&oxcf->rc_cfg) ? 0 : tool_cfg->enable_tcq;
  if (seq->enable_tcq != TCQ_DISABLE && seq->single_picture_header_flag) {
    seq->enable_tcq = TCQ_8ST;
  }
  if (seq->enable_tcq == TCQ_DISABLE || seq->enable_tcq >= TCQ_8ST_FR) {
    seq->enable_parity_hiding = is_lossless_requested(&oxcf->rc_cfg)
                                    ? 0
                                    : tool_cfg->enable_parity_hiding;
  } else {
    seq->enable_parity_hiding = 0;
  }
  // TODO(rachelbarker): Check if cpi->sf.gm_sf.gm_search_type is set by this
  // point, and set to 0 if cpi->sf.gm_sf.gm_search_type == GM_DISABLE_SEARCH
  // if possible
  seq->enable_global_motion =
      tool_cfg->enable_global_motion && !seq->single_picture_header_flag;
  seq->enable_short_refresh_frame_flags =
      seq->single_picture_header_flag || (oxcf->kf_cfg.sframe_type == RAS_FRAME)
          ? 0
          : tool_cfg->enable_short_refresh_frame_flags;
  // Use 3 bits to signal long_term_id only if RAS frames are enabled and NOT a
  // single picture.
  seq->number_of_bits_for_lt_frame_id =
      (seq->single_picture_header_flag ||
       (cpi->oxcf.kf_cfg.sframe_type == REGULAR_S_FRAME))
          ? 0
          : 3;
  seq->enable_ext_seg = tool_cfg->enable_ext_seg;
  seq->ref_frames = seq->single_picture_header_flag ? 2 : tool_cfg->dpb_size;
  // Clamp ref_frames to the maximum allowed by the level constraints.
  const AV2_LEVEL level_idx = cpi->level_idx[0];
  if (level_idx < SEQ_LEVELS) {
    const int64_t max_level_pic_size =
        av2_level_defs[level_idx].max_picture_size;
    const int64_t cur_pic_size =
        (int64_t)seq->max_frame_width * seq->max_frame_height;
    if (max_level_pic_size > 0 && cur_pic_size > 0) {
      const int default_dpb_size = (1 << MAX_REFS_PER_FRAME_LOG2);
      const int explicit_num_ref_frames = (seq->ref_frames != default_dpb_size);
      const int max_dpb =
          (int)AVMMIN(default_dpb_size << explicit_num_ref_frames,
                      max_level_pic_size * default_dpb_size / cur_pic_size);
      seq->ref_frames = AVMMIN(seq->ref_frames, max_dpb);
    }
  }
  seq->ref_frames_log2 = avm_ceil_log2(seq->ref_frames);
}

static void set_content_interpreation_params(struct AV2_COMP *cpi,
                                             const AV2EncoderConfig *oxcf,
                                             CHROMA_FORMAT chroma_format_idc) {
  const DecoderModelCfg *const dec_model_cfg = &oxcf->dec_model_cfg;
  const ColorCfg *const color_cfg = &oxcf->color_cfg;
  cpi->oxcf = *oxcf;
  ContentInterpretation *ci_params = &cpi->common.ci_params_encoder;

  // Scan type information
  cpi->scan_type_info_present_flag = oxcf->tool_cfg.scan_type_info_present_flag;
  ci_params->ci_scan_type_idc = AVM_SCAN_TYPE_UNSPECIFIED;

  // Set color info
  ci_params->color_info.color_primaries = color_cfg->color_primaries;
  ci_params->color_info.matrix_coefficients = color_cfg->matrix_coefficients;
  ci_params->color_info.transfer_characteristics =
      color_cfg->transfer_characteristics;

  ci_params->color_info.color_description_idc = AVM_COLOR_DESC_IDC_EXPLICIT;
  if (ci_params->color_info.color_primaries == AVM_CICP_CP_BT_709 &&
      ci_params->color_info.transfer_characteristics == AVM_CICP_TC_BT_709 &&
      ci_params->color_info.matrix_coefficients == AVM_CICP_MC_BT_709) {
    ci_params->color_info.color_description_idc = AVM_COLOR_DESC_IDC_BT709SDR;
  } else if (ci_params->color_info.color_primaries == AVM_CICP_CP_BT_709 &&
             ci_params->color_info.transfer_characteristics ==
                 AVM_CICP_TC_SRGB &&
             ci_params->color_info.matrix_coefficients ==
                 AVM_CICP_MC_IDENTITY) {
    ci_params->color_info.color_description_idc = AVM_COLOR_DESC_IDC_SRGB;
  } else if (ci_params->color_info.color_primaries == AVM_CICP_CP_BT_709 &&
             ci_params->color_info.transfer_characteristics ==
                 AVM_CICP_TC_SRGB &&
             ci_params->color_info.matrix_coefficients ==
                 AVM_CICP_MC_BT_470_B_G) {
    ci_params->color_info.color_description_idc = AVM_COLOR_DESC_IDC_SYCC;
  } else if (ci_params->color_info.color_primaries == AVM_CICP_CP_BT_2020 &&
             ci_params->color_info.transfer_characteristics ==
                 AVM_CICP_TC_SMPTE_2084 &&
             ci_params->color_info.matrix_coefficients ==
                 AVM_CICP_MC_BT_2020_NCL) {
    ci_params->color_info.color_description_idc = AVM_COLOR_DESC_IDC_BT2100PQ;
  } else if (ci_params->color_info.color_primaries == AVM_CICP_CP_BT_2020 &&
             ci_params->color_info.transfer_characteristics ==
                 AVM_CICP_TC_HLG &&
             ci_params->color_info.matrix_coefficients ==
                 AVM_CICP_MC_BT_2020_NCL) {
    ci_params->color_info.color_description_idc = AVM_COLOR_DESC_IDC_BT2100HLG;
  }
  ci_params->color_info.full_range_flag = color_cfg->color_range;

  if (ci_params->color_info.color_description_idc ==
          AVM_COLOR_DESC_IDC_EXPLICIT &&
      ci_params->color_info.color_primaries == AVM_CICP_CP_UNSPECIFIED &&
      ci_params->color_info.transfer_characteristics ==
          AVM_CICP_TC_UNSPECIFIED &&
      ci_params->color_info.matrix_coefficients == AVM_CICP_MC_UNSPECIFIED &&
      ci_params->color_info.full_range_flag == 0) {
    // Skip signalling color description when EXPLICIT mode has all the default
    // values
    ci_params->ci_color_description_present_flag = 0;
  } else if ((ci_params->color_info.color_description_idc ==
              AVM_COLOR_DESC_IDC_EXPLICIT) ||
             (ci_params->color_info.color_description_idc ==
              AVM_COLOR_DESC_IDC_BT709SDR) ||
             (ci_params->color_info.color_description_idc ==
              AVM_COLOR_DESC_IDC_SRGB) ||
             (ci_params->color_info.color_description_idc ==
              AVM_COLOR_DESC_IDC_SYCC) ||
             (ci_params->color_info.color_description_idc ==
              AVM_COLOR_DESC_IDC_BT2100PQ) ||
             (ci_params->color_info.color_description_idc ==
              AVM_COLOR_DESC_IDC_BT2100HLG) ||
             (ci_params->color_info.full_range_flag != 0)) {
    ci_params->ci_color_description_present_flag = 1;
  } else {
    ci_params->ci_color_description_present_flag = 0;
  }

  ci_params->ci_chroma_sample_position_present_flag = 0;
  if (chroma_format_idc == CHROMA_FORMAT_422 ||
      chroma_format_idc == CHROMA_FORMAT_420) {
    ci_params->ci_chroma_sample_position_present_flag =
        color_cfg->chroma_sample_position != AVM_CSP_UNSPECIFIED;
    ci_params->ci_chroma_sample_position[0] = color_cfg->chroma_sample_position;
    if (ci_params->ci_scan_type_idc != 1)
      ci_params->ci_chroma_sample_position[1] =
          color_cfg->chroma_sample_position;
  }

  // SAR information
  ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_UNSPECIFIED;
  ci_params->sar_info.sar_width = 0;
  ci_params->sar_info.sar_height = 0;
  if (ci_params->sar_info.sar_width == 1 && ci_params->sar_info.sar_height == 1)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_1_TO_1;
  else if (ci_params->sar_info.sar_width == 12 &&
           ci_params->sar_info.sar_height == 11)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_12_TO_11;
  else if (ci_params->sar_info.sar_width == 10 &&
           ci_params->sar_info.sar_height == 11)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_10_TO_11;
  else if (ci_params->sar_info.sar_width == 16 &&
           ci_params->sar_info.sar_height == 11)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_16_TO_11;
  else if (ci_params->sar_info.sar_width == 40 &&
           ci_params->sar_info.sar_height == 33)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_40_TO_33;
  else if (ci_params->sar_info.sar_width == 24 &&
           ci_params->sar_info.sar_height == 11)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_24_TO_11;
  else if (ci_params->sar_info.sar_width == 20 &&
           ci_params->sar_info.sar_height == 11)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_20_TO_11;
  else if (ci_params->sar_info.sar_width == 32 &&
           ci_params->sar_info.sar_height == 11)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_32_TO_11;
  else if (ci_params->sar_info.sar_width == 80 &&
           ci_params->sar_info.sar_height == 33)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_80_TO_33;
  else if (ci_params->sar_info.sar_width == 18 &&
           ci_params->sar_info.sar_height == 11)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_18_TO_11;
  else if (ci_params->sar_info.sar_width == 15 &&
           ci_params->sar_info.sar_height == 11)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_15_TO_11;
  else if (ci_params->sar_info.sar_width == 64 &&
           ci_params->sar_info.sar_height == 33)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_64_TO_33;
  else if (ci_params->sar_info.sar_width == 160 &&
           ci_params->sar_info.sar_height == 99)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_160_TO_99;
  else if (ci_params->sar_info.sar_width == 4 &&
           ci_params->sar_info.sar_height == 3)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_4_TO_3;
  else if (ci_params->sar_info.sar_width == 3 &&
           ci_params->sar_info.sar_height == 2)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_3_TO_2;
  else if (ci_params->sar_info.sar_width == 2 &&
           ci_params->sar_info.sar_height == 1)
    ci_params->sar_info.sar_aspect_ratio_idc = AVM_SAR_IDC_2_TO_1;
  ci_params->ci_aspect_ratio_info_present_flag = 0;

  // timing information
  ci_params->ci_timing_info_present_flag = dec_model_cfg->timing_info_present;
  if (ci_params->ci_timing_info_present_flag) {
    // TODO
    ci_params->timing_info.equal_elemental_interval =
        dec_model_cfg->timing_info.equal_elemental_interval;
    ci_params->timing_info.num_ticks_per_elemental_duration =
        dec_model_cfg->timing_info.num_ticks_per_elemental_duration;
    ci_params->timing_info.num_units_in_display_tick =
        dec_model_cfg->timing_info.num_units_in_display_tick;
    ci_params->timing_info.time_scale = dec_model_cfg->timing_info.time_scale;
  }
  ci_params->ci_extension_present_flag = 0;

  if (ci_params->ci_color_description_present_flag ||
      ci_params->ci_chroma_sample_position_present_flag ||
      ci_params->ci_aspect_ratio_info_present_flag ||
      ci_params->ci_timing_info_present_flag ||
      cpi->scan_type_info_present_flag)
    cpi->write_ci_obu_flag = 1;
  else
    cpi->write_ci_obu_flag = 0;
}

static void init_config(struct AV2_COMP *cpi, AV2EncoderConfig *oxcf) {
  AV2_COMMON *const cm = &cpi->common;
  SequenceHeader *const seq_params = &cm->seq_params;
  ResizePendingParams *resize_pending_params = &cpi->resize_pending_params;
  const DecoderModelCfg *const dec_model_cfg = &oxcf->dec_model_cfg;
  const ColorCfg *const color_cfg = &oxcf->color_cfg;
  cpi->oxcf = *oxcf;
  {
    const char *const row_seg_env = getenv("AVM_ENTROPY_ROW_SEGMENTS");
    if (row_seg_env != NULL && row_seg_env[0] != '\0' &&
        strcmp(row_seg_env, "0") != 0) {
      cpi->oxcf.kf_cfg.enable_intrabc = 0;
      cpi->oxcf.kf_cfg.enable_intrabc_ext = 0;
    }
  }
  cpi->framerate = oxcf->input_cfg.init_framerate;

  //  Initialize LCR information
  // Init a 2D array [xlayer_id][lcr_id]
  memset(cpi->lcr_list, 0, sizeof(cpi->lcr_list));
  // Set up default global LCR at [GLOBAL_XLAYER_ID][1]
  cm->lcr = &cpi->lcr_list[GLOBAL_XLAYER_ID][1];
  cm->lcr->valid = 1;
  cm->lcr->is_global = true;
  cm->lcr->xlayer_id = GLOBAL_XLAYER_ID;
  cm->lcr->lcr_id = 1;
  cm->lcr->global_lcr.lcr_global_config_record_id = 1;

  // Init
  // lcr_global_id == 0 (LCR_ID_UNSPECIFIED) means no Global LCR is associated
  // with this Local LCR.
  cm->lcr_params.valid = 1;
  cm->lcr_params.is_global = false;
  cm->lcr_params.xlayer_id = 0;
  cm->lcr_params.lcr_id = 1;
  cm->lcr_params.global_lcr.lcr_global_config_record_id = 1;
  cm->lcr_params.local_lcr.lcr_global_id = 1;
  // Note that the lcr_local_id must match seq_lcr_id in the seq header for
  // proper activation
  cm->lcr_params.local_lcr.lcr_local_id = 1;
  // Store the parent global LCR for fallback when the local LCR does not
  // have embedded layer info.
  cm->global_lcr_params = cpi->lcr_list[GLOBAL_XLAYER_ID][1];

  // Initialize OPS information
  memset(&cpi->ops_list, 0, sizeof(cpi->ops_list));

  // Initialize multiple OPS structures based on the num of ops (num_ops)
  // This will help using --select-op option at the decoder
  const int num_ops = oxcf->layer_cfg.num_ops > 0 ? oxcf->layer_cfg.num_ops : 1;
  // Initialize OPS sub-structure
  for (int i = 0; i < MAX_NUM_XLAYERS; i++) {
    for (int ops_idx = 0; ops_idx < num_ops && ops_idx < MAX_NUM_OPS_ID;
         ops_idx++) {
      // Note: using ops_idx as the ops_id
      struct OperatingPointSet *ops = &cpi->ops_list[i][ops_idx];
      av2_set_ops_params(ops, i, ops_idx,
                         oxcf->tool_cfg.operating_points_count);
    }
  }

  // Initialize Atlas Segment information
  // The Atlas list is a 2D array with indices [XLAYER ID][NUM OF ATLAS]
  // An atlas is maps to an extended layer in the LCR.
  for (int i = 0; i < MAX_NUM_XLAYERS; i++) {
    for (int j = 0; j < MAX_NUM_ATLAS_SEG_ID; j++) {
      memset(&cpi->atlas_list[i][j], 0, sizeof(struct AtlasSegmentInfo));
    }
  }
  cm->atlas = &cpi->atlas_list[0][0];

  cpi->written_fgm_num = 0;

  // seq_header_id is set 0 for a single sequence bitstream
  seq_params->seq_header_id = 0;
  if (oxcf->layer_cfg.enable_lcr) {
    seq_params->seq_lcr_id = 1;
  } else {
    seq_params->seq_lcr_id = LCR_ID_UNSPECIFIED;
  }

  seq_params->seq_profile_idc = oxcf->profile;
  seq_params->bit_depth = oxcf->tool_cfg.bit_depth;
  seq_params->monochrome = oxcf->tool_cfg.enable_monochrome;
  seq_params->display_model_info_present_flag =
      dec_model_cfg->display_model_info_present_flag;
  seq_params->decoder_model_info_present_flag =
      dec_model_cfg->decoder_model_info_present_flag;
  if (dec_model_cfg->decoder_model_info_present_flag) {
    // set the decoder model parameters in schedule mode
    seq_params->decoder_model_info.num_units_in_decoding_tick =
        dec_model_cfg->num_units_in_decoding_tick;
    av2_set_avm_dec_model_info(&seq_params->decoder_model_info);
    av2_set_dec_model_op_parameters(&seq_params->op_params[0]);
  } else if (dec_model_cfg->timing_info_present &&
             dec_model_cfg->timing_info.equal_elemental_interval &&
             !dec_model_cfg->decoder_model_info_present_flag) {
    // set the decoder model parameters in resource availability mode
    av2_set_resource_availability_parameters(&seq_params->op_params[0]);
  } else {
    seq_params->op_params[0].initial_display_delay =
        10;  // Default value (not signaled)
  }

  seq_params->seq_max_display_model_info_present_flag = 0;
  seq_params->seq_max_initial_display_delay_minus_1 = 0;
  if (seq_params->decoder_model_info_present_flag) {
    seq_params->seq_max_decoder_model_present_flag = 0;
    if (seq_params->seq_max_decoder_model_present_flag) {
      seq_params->seq_max_decoder_buffer_delay = 0;
      seq_params->seq_max_encoder_buffer_delay = 0;
      seq_params->seq_max_low_delay_mode_flag = 0;
    }
  }
  {
    const char *const row_seg_env = getenv("AVM_ENTROPY_ROW_SEGMENTS");
    const int row_segments_enabled =
        row_seg_env != NULL && row_seg_env[0] != '\0' &&
        strcmp(row_seg_env, "0") != 0;
    seq_params->entropy_row_segments = (uint8_t)row_segments_enabled;
    seq_params->seq_extension_present_flag = row_segments_enabled;
  }
  if (seq_params->monochrome) {
    seq_params->subsampling_x = 1;
    seq_params->subsampling_y = 1;
  } else if (color_cfg->color_primaries == AVM_CICP_CP_BT_709 &&
             color_cfg->transfer_characteristics == AVM_CICP_TC_SRGB &&
             color_cfg->matrix_coefficients == AVM_CICP_MC_IDENTITY) {
    seq_params->subsampling_x = 0;
    seq_params->subsampling_y = 0;
  } else {
    if (seq_params->seq_profile_idc <= MAIN_420_10_IP2) {
      seq_params->subsampling_x = 1;
      seq_params->subsampling_y = 1;
    } else if (seq_params->seq_profile_idc == MAIN_422_10_IP1) {
      seq_params->subsampling_x = 1;
      seq_params->subsampling_y = 0;
    } else if (seq_params->seq_profile_idc == MAIN_444_10_IP1) {
      seq_params->subsampling_x = 0;
      seq_params->subsampling_y = 0;
#if CONFIG_12BIT_PROFILE
    } else if (seq_params->seq_profile_idc == MAIN_444C_12_IP2) {
      seq_params->subsampling_x = oxcf->input_cfg.chroma_subsampling_x;
      seq_params->subsampling_y = oxcf->input_cfg.chroma_subsampling_y;
#endif  // CONFIG_12BIT_PROFILE
    } else {
      assert(0 && "Invalid seq_params->seq_profile_idc");
    }
  }

  uint32_t seq_chroma_format_idc = 0;
  avm_codec_err_t err = av2_get_chroma_format_idc(
      seq_params->subsampling_x, seq_params->subsampling_y,
      seq_params->monochrome, &seq_chroma_format_idc);
  if (err != AVM_CODEC_OK) {
    avm_internal_error(&cm->error, err,
                       "Unsupported subsampling_x = %d, subsampling_y = %d.",
                       seq_params->subsampling_x, seq_params->subsampling_y);
  }

  set_content_interpreation_params(cpi, oxcf, seq_chroma_format_idc);

  // TODO: this part needs to be uncommented for the LCR with the encoder cli
  // Code snippet to set profile for LCR/OPS if 0 is not the default one to be
  // used
  /*if (oxcf->profile == 0 &&
      (oxcf->layer_cfg.enable_lcr || oxcf->layer_cfg.enable_ops)) {
    // Since the profile is not the default 0, figure out based on the other
    // settings what the profile needs to be
    const int num_mlayers = (cm->number_mlayers > 0) ? cm->number_mlayers : 1;
    av2_set_profile_info_for_obus(cpi, num_mlayers);
  }*/
  // Validate profile conformance for chroma format, bitdepth, and mcount
  // This is the equivalent to the decoder's
  // av2_check_profile_interop_conformance()
  if (!av2_check_profile_interop_conformance(seq_params, &cm->error, 0)) {
    // The conformance check has failed
    avm_internal_error(
        &cm->error, AVM_CODEC_INVALID_PARAM,
        "Profile conformance validation failed during encoder init.");
  }

  cm->width = oxcf->frm_dim_cfg.width;
  cm->height = oxcf->frm_dim_cfg.height;
  // set sb size before allocations
  const BLOCK_SIZE sb_size = av2_select_sb_size(cpi);
  set_sb_size(cm, sb_size);
  cpi->td.sb_size = cm->sb_size;
  alloc_compressor_data(cpi);

  av2_update_film_grain_parameters(cpi, oxcf);

  cm->cur_mfh_id = oxcf->tool_cfg.enable_mfh_obu_signaling ? 1 : 0;
  cpi->cur_mfh_params.mfh_deblocking_filter_update_flag = 0;

  // Single thread case: use counts in common.
  cpi->td.counts = &cpi->counts;

  cm->pic_struct_metadata_params.mps_pic_struct_type = AVM_PIC_FRAME;
  cm->pic_struct_metadata_params.mps_source_scan_type_idc =
      AVM_SCAN_TYPE_PROGRESSIVE;
  cm->pic_struct_metadata_params.mps_duplicate_flag = 0;

  // Set init SVC parameters.
  cm->number_tlayers = 1;
  cm->number_mlayers = 1;
  cm->number_xlayers = 1;
  cm->tlayer_id = 0;
  cm->mlayer_id = 0;
  cm->xlayer_id = 0;

  // change includes all joint functionality
  av2_change_config(cpi, oxcf);

  cm->ref_frame_flags = 0;

  // Reset resize pending flags
  resize_pending_params->width = 0;
  resize_pending_params->height = 0;
  cpi->resize_scale_denom = SCALE_NUMERATOR;
  cpi->resize_scale_denom_v = SCALE_NUMERATOR;
  cpi->resize_subgop_denom = 0;
  cpi->resize_dyn_gf_ready = 0;
  cpi->resize_dyn_prev_denom = 0;
  cpi->resize_dyn_prev_aniso_h = 0;
  cpi->resize_dyn_prev_aniso_v = 0;
  cpi->resize_dyn_have_ema_mc = 0;
  cpi->resize_dyn_have_ema_dist = 0;
  cpi->resize_dyn_causal_hold = 0;
  cpi->resize_dyn_gop_coscaled = 0;
  cpi->resize_dyn_is_screen_content = 0;
  cpi->kf_resize_dyn_is_sc = 0;
  cpi->resize_dyn_base_qindex = 0;
  cpi->resize_dyn_gf_mc_acr = -1.0;
  cpi->resize_dyn_causal_boost_qindex = 0;
  cpi->resize_dyn_causal_leaf_qindex = 0;
  cpi->resize_dyn_ema_p50 = 0.0;
  cpi->resize_dyn_ema_p50_nz = 0.0;
  cpi->resize_dyn_ema_nz = 0.0;
  cpi->resize_dyn_ema_acr = 0.0;
  memset(cpi->resize_dyn_ema_dist, 0, sizeof(cpi->resize_dyn_ema_dist));
  memset(cpi->resize_dyn_ema_ac, 0, sizeof(cpi->resize_dyn_ema_ac));
  cpi->resize_dyn_downscaled_buf = NULL;
  cpi->resize_dyn_upscaled_y = NULL;
  cpi->resize_dyn_upscaled_uv = NULL;
  cpi->resize_dyn_scratch_pels = 0;
  cpi->resize_dyn_sharp_mse = NULL;
  cpi->resize_dyn_sharp_ac = NULL;
  cpi->resize_dyn_sharp_blocks = 0;
  cpi->resize_dyn_kf_predecided = 0;
  cpi->resize_dyn_kf_denom = SCALE_NUMERATOR;
  cpi->resize_dyn_kf_denom_v = SCALE_NUMERATOR;
  memset(cpi->resize_dyn_tf_bufs, 0, sizeof(cpi->resize_dyn_tf_bufs));

  // Setup identity scale factor
  av2_setup_scale_factors_for_frame(&cm->sf_identity, 1, 1, 1, 1);

  init_buffer_indices(&cpi->force_intpel_info, cm->remapped_ref_idx);

  av2_noise_estimate_init(&cpi->noise_estimate, cm->width, cm->height);
}

int avm_strcmp(const char *a, const char *b) {
  if (a == NULL && b == NULL) return 0;
  if (a == NULL && b != NULL) return -1;
  if (a != NULL && b == NULL) return 1;
  return strcmp(a, b);
}

static void set_max_drl_bits(struct AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  // Add logic to choose this in the range [MIN_MAX_DRL_BITS, MAX_MAX_DRL_BITS]
  if (!cm->seq_params.allow_frame_max_drl_bits) {
    cm->features.max_drl_bits = cm->seq_params.def_max_drl_bits;
  } else {  // Can be changed with logic later
    if (cpi->oxcf.tool_cfg.max_drl_refmvs == 0) {
      // Spend one fewer DRL bit on low importance frames
      const int reduce_drl = cpi->sf.inter_sf.reduce_max_drl_refmvs &&
                             cm->current_frame.pyramid_level > 2 &&
                             !frame_is_kf_gf_arf(cpi);
      cm->features.max_drl_bits = DEF_MAX_DRL_REFMVS - 1 - reduce_drl;
    } else {
      cm->features.max_drl_bits = cpi->oxcf.tool_cfg.max_drl_refmvs - 1;
    }
  }
  assert(cm->features.max_drl_bits >= MIN_MAX_DRL_BITS &&
         cm->features.max_drl_bits <= MAX_MAX_DRL_BITS);
}

static void set_max_bvp_drl_bits(struct AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  // Add logic to choose this in the range [MIN_MAX_IBC_DRL_BITS,
  // MAX_MAX_IBC_DRL_BITS]
  if (!cm->seq_params.allow_frame_max_bvp_drl_bits) {
    cm->features.max_bvp_drl_bits = cm->seq_params.def_max_bvp_drl_bits;
  } else {  // Can be changed with logic later
    if (cpi->oxcf.tool_cfg.max_drl_refbvs == 0) {
      cm->features.max_bvp_drl_bits = DEF_MAX_DRL_REFBVS - 1;
    } else {
      cm->features.max_bvp_drl_bits = cpi->oxcf.tool_cfg.max_drl_refbvs - 1;
    }
  }
  assert(cm->features.max_bvp_drl_bits >= MIN_MAX_IBC_DRL_BITS &&
         cm->features.max_bvp_drl_bits <= MAX_MAX_IBC_DRL_BITS);
}

// Sets the global / local IntraBC flags of the current frame.
static void set_intrabc_tools(struct AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  FeatureFlags *const features = &cm->features;
  const KeyFrameCfg *const kf_cfg = &cpi->oxcf.kf_cfg;
  if (features->allow_intrabc) {
    // Global IntraBC stays allowed with row-mt: av2_enc_is_dv_valid() keeps
    // every DV inside the area the row-mt wavefront has already reconstructed.
    features->allow_global_intrabc =
        (kf_cfg->enable_intrabc_ext != 2) && frame_is_intra_only(cm);
    features->allow_local_intrabc = !!kf_cfg->enable_intrabc_ext;
    // On intra frames, allow_global_intrabc == 0 implies allow_local_intrabc
    // == 1 in the bitstream. Turn off IntraBC if neither can be used.
    if (frame_is_intra_only(cm) && !features->allow_global_intrabc &&
        !features->allow_local_intrabc) {
      features->allow_intrabc = 0;
    }
  }
  if (features->allow_intrabc) {
    set_max_bvp_drl_bits(cpi);
  } else {
    features->allow_global_intrabc = 0;
    features->allow_local_intrabc = 0;
  }
}

void av2_change_config(struct AV2_COMP *cpi, const AV2EncoderConfig *oxcf) {
  AV2_COMMON *const cm = &cpi->common;
  SequenceHeader *const seq_params = &cm->seq_params;
  BufferRemovalTimingInfo *const brt_info = &cm->brt_info;
  RATE_CONTROL *const rc = &cpi->rc;
  MACROBLOCK *const x = &cpi->td.mb;
  AV2LevelParams *const level_params = &cpi->level_params;
  InitialDimensions *const initial_dimensions = &cpi->initial_dimensions;
  const FrameDimensionCfg *const frm_dim_cfg = &cpi->oxcf.frm_dim_cfg;
  const DecoderModelCfg *const dec_model_cfg = &oxcf->dec_model_cfg;
  const RateControlCfg *const rc_cfg = &oxcf->rc_cfg;
  // in case of LAP, lag in frames is set according to number of lap buffers
  // calculated at init time. This stores and restores LAP's lag in frames to
  // prevent override by new cfg.
  int lap_lag_in_frames = -1;
  if (cpi->lap_enabled && cpi->compressor_stage == LAP_STAGE) {
    lap_lag_in_frames = cpi->oxcf.gf_cfg.lag_in_frames;
  }

  memset(brt_info, 0, sizeof(BufferRemovalTimingInfo));

  if (seq_params->seq_profile_idc != oxcf->profile)
    seq_params->seq_profile_idc = oxcf->profile;
  seq_params->bit_depth = oxcf->tool_cfg.bit_depth;
  uint32_t chroma_format_idc = 0;
  avm_codec_err_t err = av2_get_chroma_format_idc(
      seq_params->subsampling_x, seq_params->subsampling_y,
      seq_params->monochrome, &chroma_format_idc);
  if (err != AVM_CODEC_OK) {
    avm_internal_error(&cm->error, err,
                       "Unsupported subsampling_x = %d, subsampling_y = %d.",
                       seq_params->subsampling_x, seq_params->subsampling_y);
  }
  set_content_interpreation_params(cpi, oxcf, chroma_format_idc);

  // Validate profile conformance for chroma format, bitdepth, and mcount
  // This is the equivalent to the decoder's
  // av2_check_profile_interop_conformance()
  if (!av2_check_profile_interop_conformance(seq_params, &cm->error, 0)) {
    // The conformance check has failed
    avm_internal_error(
        &cm->error, AVM_CODEC_INVALID_PARAM,
        "Profile conformance validation failed during encoder init.");
  }

  seq_params->display_model_info_present_flag =
      dec_model_cfg->display_model_info_present_flag;
  seq_params->decoder_model_info_present_flag =
      dec_model_cfg->decoder_model_info_present_flag;
  if (dec_model_cfg->decoder_model_info_present_flag) {
    // set the decoder model parameters in schedule mode
    seq_params->decoder_model_info.num_units_in_decoding_tick =
        dec_model_cfg->num_units_in_decoding_tick;
    av2_set_avm_dec_model_info(&seq_params->decoder_model_info);
    av2_set_dec_model_op_parameters(&seq_params->op_params[0]);
  } else if (dec_model_cfg->timing_info_present &&
             dec_model_cfg->timing_info.equal_elemental_interval &&
             !dec_model_cfg->decoder_model_info_present_flag) {
    // set the decoder model parameters in resource availability mode
    av2_set_resource_availability_parameters(&seq_params->op_params[0]);
  } else {
    seq_params->op_params[0].initial_display_delay =
        10;  // Default value (not signaled)
  }

  av2_update_film_grain_parameters(cpi, oxcf);

  cpi->oxcf = *oxcf;
  {
    const char *const row_seg_env = getenv("AVM_ENTROPY_ROW_SEGMENTS");
    if (row_seg_env != NULL && row_seg_env[0] != '\0' &&
        strcmp(row_seg_env, "0") != 0) {
      cpi->oxcf.kf_cfg.enable_intrabc = 0;
      cpi->oxcf.kf_cfg.enable_intrabc_ext = 0;
    }
  }

  // Initialize multiple OPS structures based on the num of ops (num_ops)
  // This will help using --select-op option at the decoder
  const int num_ops = oxcf->layer_cfg.num_ops > 0 ? oxcf->layer_cfg.num_ops : 1;
  // Initialize OPS sub-structure
  for (int i = 0; i < MAX_NUM_XLAYERS; i++) {
    for (int ops_idx = 0; ops_idx < num_ops && ops_idx < MAX_NUM_OPS_ID;
         ops_idx++) {
      // Note: using ops_idx as the ops_id
      struct OperatingPointSet *ops = &cpi->ops_list[i][ops_idx];
      av2_set_ops_params(ops, i, ops_idx,
                         oxcf->tool_cfg.operating_points_count);
    }
  }

  x->e_mbd.bd = (int)seq_params->bit_depth;
  x->e_mbd.global_motion = cm->global_motion;

  memcpy(level_params->target_seq_level_idx, cpi->oxcf.target_seq_level_idx,
         sizeof(level_params->target_seq_level_idx));
  level_params->keep_level_stats = 0;
  for (int i = 0; i < MAX_NUM_OPERATING_POINTS; ++i) {
    if (level_params->target_seq_level_idx[i] <= SEQ_LEVELS) {
      level_params->keep_level_stats |= 1u << i;
      if (!level_params->level_info[i]) {
        CHECK_MEM_ERROR(cm, level_params->level_info[i],
                        avm_calloc(1, sizeof(*level_params->level_info[i])));
      }
    }
  }

  // TODO(huisu@): level targeting currently only works for the 0th operating
  // point, so scalable coding is not supported yet.
  if (level_params->target_seq_level_idx[0] < SEQ_LEVELS) {
    // Adjust encoder config in order to meet target level.
    config_target_level(cpi, level_params->target_seq_level_idx[0],
                        cpi->tier[0]);
  }

  // Need to call av2_rc_init() whenever any QP, lossless or related config
  // is changed after compressor creation.
  av2_rc_init(&cpi->oxcf, rc);
  rc->baseline_gf_interval = (MIN_GF_INTERVAL + MAX_GF_INTERVAL) / 2;

  cm->features.cross_frame_context = CROSS_FRAME_CONTEXT_FORWARD;

  if (x->palette_buffer == NULL) {
    CHECK_MEM_ERROR(cm, x->palette_buffer,
                    avm_memalign(16, sizeof(*x->palette_buffer)));
  }

  if (x->comp_rd_buffer.pred0 == NULL) {
    alloc_compound_type_rd_buffers(cm, &x->comp_rd_buffer);
  }

  if (x->tmp_conv_dst == NULL) {
    CHECK_MEM_ERROR(
        cm, x->tmp_conv_dst,
        avm_memalign(32, MAX_SB_SIZE * MAX_SB_SIZE * sizeof(*x->tmp_conv_dst)));
    x->e_mbd.tmp_conv_dst = x->tmp_conv_dst;
  }

  if (x->upsample_pred == NULL) {
    CHECK_MEM_ERROR(cm, x->upsample_pred,
                    avm_memalign(16, ((MAX_SB_SIZE + 16) + 16) * MAX_SB_SIZE *
                                         sizeof(*x->upsample_pred)));
    x->e_mbd.tmp_upsample_pred = x->upsample_pred;
  }

  if (x->joint_mvd_pred.buf == NULL) {
    CHECK_MEM_ERROR(cm, x->joint_mvd_pred.buf,
                    avm_memalign(32, JOINT_MVD_PRED_BUF_PELS *
                                         sizeof(*x->joint_mvd_pred.buf)));
  }

  if (x->coef_info == NULL) {
    CHECK_MEM_ERROR(cm, x->coef_info,
                    avm_malloc(MAX_TX_SQUARE * sizeof(*x->coef_info)));
  }

  if (x->dqcoeff_buf == NULL) {
    CHECK_MEM_ERROR(cm, x->dqcoeff_buf,
                    avm_memalign(32, MAX_SB_SQUARE * sizeof(*x->dqcoeff_buf)));
  }

  // Temporary buffers used during the SMVR and OPFL processing.
  if (x->opfl_vxy_bufs == NULL) {
    CHECK_MEM_ERROR(
        cm, x->opfl_vxy_bufs,
        avm_memalign(32, N_OF_OFFSETS * 4 * sizeof(*x->opfl_vxy_bufs)));
    x->e_mbd.opfl_vxy_bufs = x->opfl_vxy_bufs;
  }
  if (x->opfl_gxy_bufs == NULL) {
    CHECK_MEM_ERROR(
        cm, x->opfl_gxy_bufs,
        avm_memalign(32, MAX_SB_SQUARE * 4 * sizeof(*x->opfl_gxy_bufs)));
    x->e_mbd.opfl_gxy_bufs = x->opfl_gxy_bufs;
  }
  if (x->opfl_dst_bufs == NULL) {
    CHECK_MEM_ERROR(
        cm, x->opfl_dst_bufs,
        avm_memalign(32, MAX_SB_SQUARE * 2 * sizeof(*x->opfl_dst_bufs)));
    x->e_mbd.opfl_dst_bufs = x->opfl_dst_bufs;
  }

  if (x->tmp_pred_bufs == NULL) {
    CHECK_MEM_ERROR(cm, x->tmp_pred_bufs,
                    avm_memalign(32, MAX_MB_PLANE * MAX_SB_SQUARE *
                                         sizeof(*x->tmp_pred_bufs)));
  }

  // Scratch for the CCTX search and the one-sided OPFL MV refinement.
  if (x->cctx_scratch == NULL) {
    CHECK_MEM_ERROR(cm, x->cctx_scratch,
                    avm_memalign(32, (2 * MAX_SB_SQUARE + 4 * MAX_TX_SQUARE) *
                                         sizeof(*x->cctx_scratch)));
  }
  if (x->cctx_recon == NULL) {
    CHECK_MEM_ERROR(
        cm, x->cctx_recon,
        avm_memalign(32, 2 * MAX_TX_SQUARE * sizeof(*x->cctx_recon)));
  }
  if (x->omvs_scratch == NULL) {
    CHECK_MEM_ERROR(
        cm, x->omvs_scratch,
        avm_memalign(32, 6 * MAX_SB_SQUARE * sizeof(*x->omvs_scratch)));
  }
  if (x->resi_stat_eobs == NULL) {
    CHECK_MEM_ERROR(
        cm, x->resi_stat_eobs,
        avm_memalign(32, MAX_MIB_SQUARE * sizeof(*x->resi_stat_eobs)));
  }
  if (x->resi_stat_bobs == NULL) {
    CHECK_MEM_ERROR(
        cm, x->resi_stat_bobs,
        avm_memalign(32, MAX_MIB_SQUARE * sizeof(*x->resi_stat_bobs)));
  }
  if (x->resi_stat_txb_entropy_ctx == NULL) {
    CHECK_MEM_ERROR(
        cm, x->resi_stat_txb_entropy_ctx,
        avm_memalign(32,
                     MAX_MIB_SQUARE * sizeof(*x->resi_stat_txb_entropy_ctx)));
  }
  if (cpi->td.nmv_joint_shell_cost == NULL) {
    CHECK_MEM_ERROR(
        cm, cpi->td.nmv_joint_shell_cost,
        avm_calloc(NUM_MV_PRECISIONS, sizeof(*cpi->td.nmv_joint_shell_cost)));
  }
  x->mv_costs.nmv_joint_shell_cost = cpi->td.nmv_joint_shell_cost;
  if (cpi->td.src_diff_buf == NULL) {
    CHECK_MEM_ERROR(cm, cpi->td.src_diff_buf,
                    avm_memalign(32, MAX_MB_PLANE * MAX_SB_SQUARE *
                                         sizeof(*cpi->td.src_diff_buf)));
  }
  if (cpi->td.temp_coeff_buf == NULL) {
    CHECK_MEM_ERROR(cm, cpi->td.temp_coeff_buf,
                    avm_memalign(32, MAX_MB_PLANE * MAX_TX_SQUARE *
                                         sizeof(*cpi->td.temp_coeff_buf)));
  }
  av2_bind_plane_scratch_bufs(&cpi->td);
  if (cpi->td.mb_rd_record == NULL) {
    CHECK_MEM_ERROR(cm, cpi->td.mb_rd_record,
                    avm_calloc(1, sizeof(*cpi->td.mb_rd_record)));
  }
  x->txfm_search_info.mb_rd_record = cpi->td.mb_rd_record;
  if (cpi->td.winner_mode_stats == NULL) {
    CHECK_MEM_ERROR(
        cm, cpi->td.winner_mode_stats,
        avm_calloc(MAX_WINNER_MODE_COUNT, sizeof(*cpi->td.winner_mode_stats)));
  }
  x->winner_mode_stats = cpi->td.winner_mode_stats;

  av2_reset_segment_features(cm);

  av2_set_high_precision_mv(cpi, MV_PRECISION_ONE_EIGHTH_PEL);

  set_rc_buffer_sizes(rc, rc_cfg);

  // Under a configuration change, where maximum_buffer_size may change,
  // keep buffer level clipped to the maximum allowed buffer size.
  rc->bits_off_target = AVMMIN(rc->bits_off_target, rc->maximum_buffer_size);
  rc->buffer_level = AVMMIN(rc->buffer_level, rc->maximum_buffer_size);

  // Set up frame rate and related parameters rate control values.
  av2_new_framerate(cpi, cpi->framerate);

  // Set absolute upper and lower quality limits
  rc->worst_quality = rc_cfg->worst_allowed_q;
  rc->best_quality = rc_cfg->best_allowed_q;

  cm->features.interp_filter = SWITCHABLE;

  cm->features.opfl_refine_type = REFINE_SWITCHABLE;

  if (frm_dim_cfg->render_width > 0 && frm_dim_cfg->render_height > 0) {
    cm->render_width = frm_dim_cfg->render_width;
    cm->render_height = frm_dim_cfg->render_height;
  } else {
    cm->render_width = frm_dim_cfg->width;
    cm->render_height = frm_dim_cfg->height;
  }
  cm->width = frm_dim_cfg->width;
  cm->height = frm_dim_cfg->height;

  if (cm->lcr && cm->lcr->valid) {
    if (cm->lcr->is_global) {
      struct GlobalLayerConfigurationRecord *global_lcr = &cm->lcr->global_lcr;
      for (int i = 0; i < global_lcr->LcrMaxNumXLayerCount; i++) {
        if (global_lcr->LcrXLayerID[i] == cm->xlayer_id) {
          if (global_lcr->xlayer_info[i].lcr_rep_info_present_flag) {
            global_lcr->xlayer_info[i].rep_params.lcr_max_pic_width = cm->width;
            global_lcr->xlayer_info[i].rep_params.lcr_max_pic_height =
                cm->height;
          }
          break;
        }
      }
    } else {
      // Local LCR
      struct LocalLayerConfigurationRecord *local_lcr = &cm->lcr->local_lcr;
      if (local_lcr->xlayer_info.lcr_rep_info_present_flag) {
        local_lcr->xlayer_info.rep_params.lcr_max_pic_width = cm->width;
        local_lcr->xlayer_info.rep_params.lcr_max_pic_height = cm->height;
      }
    }
  }

  BLOCK_SIZE sb_size = cm->sb_size;
  BLOCK_SIZE new_sb_size = av2_select_sb_size(cpi);
  // Superblock size should not be updated after the first key frame.
  if (!cpi->seq_params_locked) {
    set_sb_size(cm, new_sb_size);
    for (int i = 0; i < MAX_NUM_OPERATING_POINTS; ++i)
      cpi->tier[i] = (oxcf->tier_mask >> i) & 1;
  } else {
    av2_set_frame_sb_size(cm, new_sb_size);
  }
  cpi->td.sb_size = cm->sb_size;

  if (initial_dimensions->width || sb_size != cm->sb_size) {
    if (cm->width > initial_dimensions->width ||
        cm->height > initial_dimensions->height || cm->sb_size != sb_size) {
      av2_free_context_buffers(cm);
      av2_free_shared_coeff_buffer(&cpi->td.shared_coeff_buf);
      av2_free_sms_tree(&cpi->td);
      av2_free_sms_bufs(&cpi->td);
      av2_free_pc_tree_recursive(cpi->td.pc_root, av2_num_planes(cm), 0, 0);
      cpi->td.pc_root = NULL;
#if CONFIG_ML_PART_SPLIT
      av2_part_prune_tflite_close(&(cpi->td.partition_model));
#endif  // CONFIG_ML_PART_SPLIT
#if CONFIG_DIP_EXT_PRUNING
      intra_dip_mode_prune_close(&(cpi->td.dip_pruning_model));
#endif  // CONFIG_DIP_EXT_PRUNING
      av2_free_pmc(cpi->td.firstpass_ctx, av2_num_planes(cm));
      cpi->td.firstpass_ctx = NULL;
      alloc_compressor_data(cpi);
      realloc_segmentation_maps(cpi);
      initial_dimensions->width = initial_dimensions->height = 0;
    }
  }
  update_frame_size(cpi);

  rc->is_src_frame_alt_ref = 0;

  av2_set_tile_info(cm, &cpi->oxcf.tile_cfg, cpi->oxcf.resize_cfg.resize_mode);
  av2_tile_planner_maybe_apply(cpi);

  cpi->ext_flags.refresh_frame.update_pending = 0;
  cpi->ext_flags.refresh_frame.all_ref_frames = 1;

  highbd_set_var_fns(cpi);

  // Init sequence level coding tools
  // This should not be called after the first key frame.
  if (!cpi->seq_params_locked) {
    av2_init_seq_coding_tools(cpi, &cm->seq_params, cm, oxcf);
  }

  // restore the value of lag_in_frame for LAP stage.
  if (lap_lag_in_frames != -1) {
    cpi->oxcf.gf_cfg.lag_in_frames = lap_lag_in_frames;
  }

  cpi->write_brt_obu = 0;

  bool subgop_config_changed = false;
  if (avm_strcmp(cpi->subgop_config_path, oxcf->subgop_config_path)) {
    avm_free(cpi->subgop_config_path);
    cpi->subgop_config_path = NULL;
    if (oxcf->subgop_config_path != NULL) {
      cpi->subgop_config_path =
          (char *)avm_malloc((strlen(oxcf->subgop_config_path) + 1) *
                             sizeof(*oxcf->subgop_config_path));
      strcpy(cpi->subgop_config_path, oxcf->subgop_config_path);
    }
    subgop_config_changed = true;
  }
  if (avm_strcmp(cpi->subgop_config_str, oxcf->subgop_config_str)) {
    avm_free(cpi->subgop_config_str);
    cpi->subgop_config_str = NULL;
    if (oxcf->subgop_config_str != NULL) {
      cpi->subgop_config_str =
          (char *)avm_malloc((strlen(oxcf->subgop_config_str) + 1) *
                             sizeof(*oxcf->subgop_config_str));
      strcpy(cpi->subgop_config_str, oxcf->subgop_config_str);
    }
    subgop_config_changed = true;
  }
  if (subgop_config_changed && cpi->compressor_stage == ENCODE_STAGE) {
    av2_init_subgop_config_set(&cpi->subgop_config_set);
    // Parse config file first
    av2_process_subgop_config_set_fromfile(cpi->subgop_config_path,
                                           &cpi->subgop_config_set);
    // Parse config string next, which may override config file configs
    // or append to it.
    av2_process_subgop_config_set(cpi->subgop_config_str,
                                  &cpi->subgop_config_set);
    if (cpi->print_per_frame_stats) {
      printf("Successfully processed %d subgop configs.\n",
             cpi->subgop_config_set.num_configs);
      // Print out the configuration. Note the printed configuration
      // is in fact in the config file format that can be parsed back.
      av2_print_subgop_config_set(&cpi->subgop_config_set);
    }
  }

  cpi->alloc_pyramid = oxcf->tool_cfg.enable_global_motion;
}

static INLINE void init_frame_info(FRAME_INFO *frame_info,
                                   const AV2_COMMON *const cm) {
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const SequenceHeader *const seq_params = &cm->seq_params;
  frame_info->frame_width = cm->width;
  frame_info->frame_height = cm->height;
  frame_info->mi_cols = mi_params->mi_cols;
  frame_info->mi_rows = mi_params->mi_rows;
  frame_info->mb_cols = mi_params->mb_cols;
  frame_info->mb_rows = mi_params->mb_rows;
  frame_info->num_mbs = mi_params->MBs;
  frame_info->bit_depth = seq_params->bit_depth;
  frame_info->subsampling_x = seq_params->subsampling_x;
  frame_info->subsampling_y = seq_params->subsampling_y;
}

static INLINE void init_tip_ref_frame(AV2_COMMON *const cm) {
  cm->tip_ref.tip_frame = avm_calloc(1, sizeof(*cm->tip_ref.tip_frame));
  cm->tip_ref.tmp_tip_frame = avm_calloc(1, sizeof(*cm->tip_ref.tmp_tip_frame));
}

static INLINE void free_tip_ref_frame(AV2_COMMON *const cm) {
  avm_free_frame_buffer(&cm->tip_ref.tip_frame->buf);
  avm_free(cm->tip_ref.tip_frame);
  avm_free_frame_buffer(&cm->tip_ref.tmp_tip_frame->buf);
  avm_free(cm->tip_ref.tmp_tip_frame);
}

AV2_COMP *av2_create_compressor(AV2EncoderConfig *oxcf, BufferPool *const pool,
                                FIRSTPASS_STATS *frame_stats_buf,
                                COMPRESSOR_STAGE stage, int num_lap_buffers,
                                int lap_lag_in_frames,
                                STATS_BUFFER_CTX *stats_buf_context) {
  AV2_COMP *volatile const cpi = avm_memalign(32, sizeof(AV2_COMP));
  AV2_COMMON *volatile const cm = cpi != NULL ? &cpi->common : NULL;

  if (!cm) return NULL;

  av2_zero(*cpi);
  // Unknown until the first level-1 or level-2 frame is coded
  // (sf->inter_sf.prune_bawp_by_gop_usage).
  cpi->bawp_gop_usage[0] = cpi->bawp_gop_usage[1] = -1.0;

  // The jmp_buf is valid only for the duration of the function that calls
  // setjmp(). Therefore, this function must reset the 'setjmp' field to 0
  // before it returns.
  if (setjmp(cm->error.jmp)) {
    cm->error.setjmp = 0;
    av2_remove_compressor(cpi);
    return 0;
  }

  cm->error.setjmp = 1;
  cpi->lap_enabled = num_lap_buffers > 0;
  cpi->compressor_stage = stage;
  cpi->mt_info.lfmt_tracking = (stage != LAP_STAGE);
  cpi->private_lfmt_budget = (stage == LAP_STAGE);

  CommonModeInfoParams *const mi_params = &cm->mi_params;
  mi_params->free_mi = enc_free_mi;
  mi_params->setup_mi = enc_setup_mi;
  mi_params->set_mb_mi =
      is_stat_generation_stage(cpi)
          ? stat_stage_set_mb_mi
          : (oxcf->mode == REALTIME ? enc_set_mb_mi_rt : enc_set_mb_mi);

  mi_params->mi_alloc_bsize = BLOCK_4X4;
  cm->frame_filter_dictionary_stride = 0;
  cm->frame_filter_dictionary = NULL;
  cm->translated_pcwiener_filters = NULL;
  cm->num_ref_filters = NULL;

  CHECK_MEM_ERROR(cm, cm->fc,
                  (FRAME_CONTEXT *)avm_memalign(32, sizeof(*cm->fc)));
  CHECK_MEM_ERROR(
      cm, cm->default_frame_context,
      (FRAME_CONTEXT *)avm_memalign(32, sizeof(*cm->default_frame_context)));
  memset(cm->fc, 0, sizeof(*cm->fc));
  memset(cm->default_frame_context, 0, sizeof(*cm->default_frame_context));

  cpi->common.buffer_pool = pool;

  init_config(cpi, oxcf);
  if (cpi->compressor_stage == LAP_STAGE) {
    cpi->oxcf.gf_cfg.lag_in_frames = lap_lag_in_frames;
  }

  const unsigned int limit = cpi->oxcf.input_cfg.limit;
  cpi->frames_left = limit;

  RATE_CONTROL *const rc = &cpi->rc;
  av2_rc_init(&cpi->oxcf, rc);

  // For two pass and lag_in_frames > 33 in LAP.
  cpi->rc.enable_scenecut_detection = ENABLE_SCENECUT_MODE_2;
  if (cpi->lap_enabled) {
    if ((num_lap_buffers <
         (MAX_GF_LENGTH_LAP + SCENE_CUT_KEY_TEST_INTERVAL + 1)) &&
        num_lap_buffers >= (MAX_GF_LENGTH_LAP + 3)) {
      /*
       * For lag in frames >= 19 and <33, enable scenecut
       * with limited future frame prediction.
       */
      cpi->rc.enable_scenecut_detection = ENABLE_SCENECUT_MODE_1;
    } else if (num_lap_buffers < (MAX_GF_LENGTH_LAP + 3)) {
      // Disable scenecut when lag_in_frames < 19.
      cpi->rc.enable_scenecut_detection = DISABLE_SCENECUT;
    }
  }
  init_frame_info(&cpi->frame_info, cm);

  cm->current_frame.frame_number = 0;
  cm->current_frame.key_frame_number = 0;
  cpi->seq_params_locked = 0;
  cpi->partition_search_skippable_frame = 0;
  cpi->tile_data = NULL;
  cpi->last_show_frame_buf = NULL;
  realloc_segmentation_maps(cpi);

  cpi->b_calculate_psnr = CONFIG_INTERNAL_STATS;
#if CONFIG_INTERNAL_STATS
  cpi->b_calculate_blockiness = 1;
  cpi->b_calculate_consistency = 1;
  cpi->total_inconsistency = 0;
  cpi->psnr[0].worst = 100.0;
  cpi->psnr[1].worst = 100.0;
  cpi->worst_ssim = 100.0;

  cpi->count[0] = 0;
  cpi->count[1] = 0;
  cpi->bytes = 0;
#if CONFIG_SPEED_STATS
  cpi->tx_search_count = 0;
#endif  // CONFIG_SPEED_STATS

  if (cpi->b_calculate_psnr) {
    cpi->total_sq_error[0] = 0;
    cpi->total_samples[0] = 0;
    cpi->total_sq_error[1] = 0;
    cpi->total_samples[1] = 0;
    cpi->tot_recode_hits = 0;
    cpi->summed_quality = 0;
    cpi->summed_weights = 0;
  }

  cpi->fastssim.worst = 100.0;
  cpi->psnrhvs.worst = 100.0;

  if (cpi->b_calculate_blockiness) {
    cpi->total_blockiness = 0;
    cpi->worst_blockiness = 0.0;
  }

  if (cpi->b_calculate_consistency) {
    CHECK_MEM_ERROR(
        cm, cpi->ssim_vars,
        avm_malloc(sizeof(*cpi->ssim_vars) * 4 * cpi->common.mi_params.mi_rows *
                   cpi->common.mi_params.mi_cols));
    cpi->worst_consistency = 100.0;
  }
#endif
#if CONFIG_ENTROPY_STATS
  av2_zero(aggregate_fc);
#endif  // CONFIG_ENTROPY_STATS

  cpi->time_stamps.first_ever = INT64_MAX;

#ifdef OUTPUT_YUV_REC
  yuv_rec_file = fopen("rec.yuv", "wb");
#endif

  assert(MAX_LAP_BUFFERS >= MAX_LAG_BUFFERS);
  int size = get_stats_buf_size(num_lap_buffers, MAX_LAG_BUFFERS);
  TWO_PASS *const twopass = &cpi->twopass;
  for (int i = 0; i < size; i++)
    twopass->frame_stats_arr[i] = &frame_stats_buf[i];

  twopass->stats_buf_ctx = stats_buf_context;
  twopass->stats_in = twopass->stats_buf_ctx->stats_in_start;

  if (is_stat_consumption_stage(cpi)) {
    if (!cpi->lap_enabled) {
      // Prepare first pass file.
      const size_t packet_sz = sizeof(FIRSTPASS_STATS);
      const int packets = (int)(oxcf->twopass_stats_in.sz / packet_sz);

      cpi->twopass.stats_buf_ctx->stats_in_start = oxcf->twopass_stats_in.buf;
      cpi->twopass.stats_in = cpi->twopass.stats_buf_ctx->stats_in_start;
      cpi->twopass.stats_buf_ctx->stats_in_end =
          &cpi->twopass.stats_buf_ctx->stats_in_start[packets - 1];
      av2_init_second_pass(cpi);
    } else {
      av2_init_single_pass_lap(cpi);
    }
  }

  int sb_mi_size = av2_get_sb_mi_size(cm);

  for (int x = 0; x < 2; x++)
    CHECK_MEM_ERROR(
        cm, cpi->td.mb.intrabc_hash_info.hash_value_buffer[x],
        (uint32_t *)avm_malloc(
            AVM_BUFFER_SIZE_FOR_BLOCK_HASH *
            sizeof(*cpi->td.mb.intrabc_hash_info.hash_value_buffer[0])));

  cpi->td.mb.intrabc_hash_info.crc_initialized = 0;

  CHECK_MEM_ERROR(cm, cpi->td.mb.mbmi_ext,
                  avm_calloc(sb_mi_size, sizeof(*cpi->td.mb.mbmi_ext)));

  av2_set_speed_features_framesize_independent(cpi, oxcf->speed);
  av2_set_speed_features_framesize_dependent(cpi, oxcf->speed);

  CHECK_MEM_ERROR(cm, cpi->consec_zero_mv,
                  avm_calloc((mi_params->mi_rows * mi_params->mi_cols) >> 2,
                             sizeof(*cpi->consec_zero_mv)));
  CHECK_MEM_ERROR(cm, cpi->tip_first, avm_calloc(1, sizeof(*cpi->tip_first)));
  cpi->palette_pixel_num = 0;
  {
    const BLOCK_SIZE bsize = BLOCK_16X16;
    const int w = mi_size_wide[bsize];
    const int h = mi_size_high[bsize];
    const int num_cols = (mi_params->mi_cols + w - 1) / w;
    const int num_rows = (mi_params->mi_rows + h - 1) / h;
    CHECK_MEM_ERROR(cm, cpi->tpl_rdmult_scaling_factors,
                    avm_calloc(num_rows * num_cols,
                               sizeof(*cpi->tpl_rdmult_scaling_factors)));
    CHECK_MEM_ERROR(cm, cpi->tpl_sb_rdmult_scaling_factors,
                    avm_calloc(num_rows * num_cols,
                               sizeof(*cpi->tpl_sb_rdmult_scaling_factors)));
    CHECK_MEM_ERROR(cm, cpi->tpl_sb_rdmult_log_scaling_factors,
                    avm_calloc(num_rows * num_cols,
                               sizeof(*cpi->tpl_sb_rdmult_log_scaling_factors)));
  }

  {
    const BLOCK_SIZE bsize = BLOCK_16X16;
    const int w = mi_size_wide[bsize];
    const int h = mi_size_high[bsize];
    const int num_cols = (mi_params->mi_cols + w - 1) / w;
    const int num_rows = (mi_params->mi_rows + h - 1) / h;
    CHECK_MEM_ERROR(cm, cpi->ssim_rdmult_scaling_factors,
                    avm_calloc(num_rows * num_cols,
                               sizeof(*cpi->ssim_rdmult_scaling_factors)));
  }

#if CONFIG_TUNE_VMAF
  {
    for (int i = 0; i < MAX_ARF_LAYERS; i++) {
      cpi->vmaf_info.last_frame_unsharp_amount[i] = -1.0;
      cpi->vmaf_info.last_frame_ysse[i] = -1.0;
      cpi->vmaf_info.last_frame_vmaf[i] = -1.0;
    }
    cpi->vmaf_info.original_qindex = -1;
    cpi->vmaf_info.vmaf_model = NULL;
    av2_zero(cpi->vmaf_info.neg_preprocessed_source);
  }
#endif

#if CONFIG_COLLECT_PARTITION_STATS == 2
  av2_zero(cpi->partition_stats);
#endif  // CONFIG_COLLECT_PARTITION_STATS == 2

  highbd_set_var_fns(cpi);

  /* av2_init_quantizer() is first called here. Add check in
   * av2_frame_init_quantizer() so that av2_init_quantizer is only
   * called later when needed. This will avoid unnecessary calls of
   * av2_init_quantizer() for every frame.
   */
  SequenceHeader *const seq_params = &cm->seq_params;
  av2_init_quantizer(seq_params, &cpi->enc_quant_dequant_params, cm);

  const int num_planes = av2_num_planes(cm);
  av2_qm_init(&cm->quant_params, num_planes);
  seq_params->df_par_bits_minus2 = DF_PAR_BITS - 2;
  av2_loop_filter_init(cm);

  // The buffers related to TIP are not used during LAP stage. Hence,
  // the allocation is limited to encode stage.
  if (cpi->compressor_stage == ENCODE_STAGE) init_tip_ref_frame(cm);

  cm->error.setjmp = 0;

  return cpi;
}

#if CONFIG_INTERNAL_STATS
#define SNPRINT(H, T) snprintf((H) + strlen(H), sizeof(H) - strlen(H), (T))

#define SNPRINT2(H, T, V) \
  snprintf((H) + strlen(H), sizeof(H) - strlen(H), (T), (V))
#endif  // CONFIG_INTERNAL_STATS

// This function will change the state and free the mutex of corresponding
// workers and terminate the object. The object can not be re-used unless a call
// to reset() is made.
static AVM_INLINE void terminate_worker_data(AV2_COMP *cpi) {
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  if (mt_info->workers == NULL || mt_info->num_workers <= 0) return;
  if (winterface->request_end != NULL && winterface->join != NULL) {
    for (int t = mt_info->num_workers - 1; t >= 0; --t) {
      winterface->request_end(&mt_info->workers[t]);
    }
    for (int t = mt_info->num_workers - 1; t >= 0; --t) {
      winterface->join(&mt_info->workers[t]);
    }
  } else {
    for (int t = mt_info->num_workers - 1; t >= 0; --t) {
      winterface->end(&mt_info->workers[t]);
    }
  }
}

// Deallocate allocated thread_data.
static AVM_INLINE void free_thread_data(AV2_COMP *cpi) {
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2_COMMON *cm = &cpi->common;
  if (mt_info->tile_thr_data == NULL) return;
  for (int t = 0; t < mt_info->num_workers; ++t) {
    EncWorkerData *const thread_data = &mt_info->tile_thr_data[t];
    if (thread_data->td == NULL) continue;
    avm_free(thread_data->td->tctx);
    if (t == 0) continue;
    avm_free(thread_data->td->palette_buffer);
    avm_free(thread_data->td->tmp_conv_dst);
    avm_free(thread_data->td->upsample_pred);
    avm_free(thread_data->td->joint_mvd_pred_buf);
    thread_data->td->joint_mvd_pred_buf = NULL;
    avm_free(thread_data->td->coef_info);
    avm_free(thread_data->td->dqcoeff_buf);

    // Temporary buffers used during the SMVR and OPFL processing.
    avm_free(thread_data->td->opfl_vxy_bufs);
    avm_free(thread_data->td->opfl_gxy_bufs);
    avm_free(thread_data->td->opfl_dst_bufs);
    avm_free(thread_data->td->tip_memo);
    release_compound_type_rd_buffers(&thread_data->td->comp_rd_buffer);
    avm_free(thread_data->td->tmp_pred_bufs);
    avm_free(thread_data->td->cctx_scratch);
    thread_data->td->cctx_scratch = NULL;
    avm_free(thread_data->td->cctx_recon);
    thread_data->td->cctx_recon = NULL;
    avm_free(thread_data->td->omvs_scratch);
    thread_data->td->omvs_scratch = NULL;
    avm_free(thread_data->td->resi_stat_eobs);
    thread_data->td->resi_stat_eobs = NULL;
    avm_free(thread_data->td->resi_stat_bobs);
    thread_data->td->resi_stat_bobs = NULL;
    avm_free(thread_data->td->resi_stat_txb_entropy_ctx);
    thread_data->td->resi_stat_txb_entropy_ctx = NULL;
    avm_free(thread_data->td->nmv_joint_shell_cost);
    thread_data->td->nmv_joint_shell_cost = NULL;
    avm_free(thread_data->td->dv_joint_shell_cost);
    thread_data->td->dv_joint_shell_cost = NULL;
    avm_free(thread_data->td->tx_result_cache);
    thread_data->td->tx_result_cache = NULL;
    avm_free(thread_data->td->mb_rd_record);
    thread_data->td->mb_rd_record = NULL;
    avm_free(thread_data->td->winner_mode_stats);
    thread_data->td->winner_mode_stats = NULL;
    avm_free(thread_data->td->src_diff_buf);
    thread_data->td->src_diff_buf = NULL;
    avm_free(thread_data->td->temp_coeff_buf);
    thread_data->td->temp_coeff_buf = NULL;
    av2_pmc_arena_destroy(thread_data->td->pmc_arena);
    thread_data->td->pmc_arena = NULL;
    avm_free(thread_data->td->mb.inter_modes_info);
    avm_free(thread_data->td->hash_value_buffer[0]);
    for (int x = 0; x < 2; x++) {
      thread_data->td->hash_value_buffer[x] = NULL;
    }
    avm_free(thread_data->td->counts);
    avm_free(thread_data->td->mbmi_ext);
    av2_free_pmc(thread_data->td->firstpass_ctx, av2_num_planes(cm));
    thread_data->td->firstpass_ctx = NULL;
    av2_free_shared_coeff_buffer(&thread_data->td->shared_coeff_buf);
    avm_free(thread_data->td->vt128x128);
    thread_data->td->vt128x128 = NULL;
    avm_free(thread_data->td->vt64x64);
    thread_data->td->vt64x64 = NULL;
    av2_free_sms_tree(thread_data->td);
    av2_free_sms_bufs(thread_data->td);
    av2_free_pc_tree_recursive(thread_data->td->pc_root, av2_num_planes(cm), 0,
                               0);
    thread_data->td->pc_root = NULL;
#if CONFIG_ML_PART_SPLIT
    av2_part_prune_tflite_close(&(thread_data->td->partition_model));
#endif  // CONFIG_ML_PART_SPLIT
#if CONFIG_DIP_EXT_PRUNING
    intra_dip_mode_prune_close(&(thread_data->td->dip_pruning_model));
#endif  // CONFIG_DIP_EXT_PRUNING
    avm_free(thread_data->td);
  }
}

static void free_gdf_stripe_bufs(AV2_COMP *cpi) {
  if (cpi->gdf_stripe_bufs) {
    for (int i = 0; i < cpi->num_gdf_stripe_bufs; ++i)
      gdf_free_stripe_buf(&cpi->gdf_stripe_bufs[i]);
  }
  avm_free(cpi->gdf_stripe_bufs);
  cpi->gdf_stripe_bufs = NULL;
  cpi->num_gdf_stripe_bufs = 0;
  cpi->gdf_stripe_buf_stride = 0;
}

void av2_remove_compressor(AV2_COMP *cpi) {
  if (!cpi) return;

  // Retire background frame-pipeline workers before freeing the common state
  // they read (R21-R30).
  if (cpi->lookahead != NULL) (void)av2_lookahead_flush_ingest(cpi->lookahead);
  if (cpi->source_prep != NULL) {
    av2_source_prep_destroy(cpi->source_prep);
    cpi->source_prep = NULL;
  }
  if (cpi->tf_prefetch != NULL) {
    av2_tf_prefetch_destroy(cpi->tf_prefetch);
    cpi->tf_prefetch = NULL;
  }
  if (cpi->recode_speculator != NULL) {
    av2_recode_speculator_destroy(cpi->recode_speculator);
    cpi->recode_speculator = NULL;
  }
  if (cpi->metrics_queue != NULL) {
    av2_encoder_flush_metrics(cpi);
    av2_bg_queue_destroy(cpi->metrics_queue);
    cpi->metrics_queue = NULL;
  }
  if (cpi->rc_ledger != NULL) {
    av2_rc_ledger_destroy(cpi->rc_ledger);
    cpi->rc_ledger = NULL;
  }

  AV2_COMMON *cm = &cpi->common;
  if (cm->current_frame.frame_number > 0) {
#if CONFIG_ENTROPY_STATS
    if (!is_stat_generation_stage(cpi)) {
      fprintf(stderr, "Writing counts.stt\n");
      FILE *f = fopen("counts.stt", "wb");
      fwrite(&aggregate_fc, sizeof(aggregate_fc), 1, f);
      fclose(f);
    }
#endif  // CONFIG_ENTROPY_STATS
#if CONFIG_INTERNAL_STATS
    avm_clear_system_state();

    if (!is_stat_generation_stage(cpi)) {
      char headings[512] = { 0 };
      char results[512] = { 0 };
      FILE *f = fopen("opsnr.stt", "a");
      double time_encoded =
          (cpi->time_stamps.prev_end_seen - cpi->time_stamps.first_ever) /
          10000000.000;
      double total_encode_time =
          (cpi->time_receive_data + cpi->time_compress_data) / 1000.000;
      const double dr =
          (double)cpi->bytes * (double)8 / (double)1000 / time_encoded;
      const double peak =
          (double)((1 << cpi->oxcf.input_cfg.input_bit_depth) - 1);
      const double target_rate =
          (double)cpi->oxcf.rc_cfg.target_bandwidth / 1000;
      const double rate_err = ((100.0 * (dr - target_rate)) / target_rate);

      if (cpi->b_calculate_psnr) {
        const double total_psnr =
            avm_sse_to_psnr((double)cpi->total_samples[0], peak,
                            (double)cpi->total_sq_error[0]);
        const double total_ssim =
            100 * pow(cpi->summed_quality / cpi->summed_weights, 8.0);
        snprintf(headings, sizeof(headings),
                 "Bitrate\tAVGPsnr\tGLBPsnr\tAVPsnrP\tGLPsnrP\t"
                 "AVMSSIM\tVPSSIMP\tFASTSIM\tPSNRHVS\t"
                 "WstPsnr\tWstSsim\tWstFast\tWstHVS\t"
                 "AVPsrnY\tAPsnrCb\tAPsnrCr");
        snprintf(results, sizeof(results),
                 "%7.2f\t%7.3f\t%7.3f\t%7.3f\t%7.3f\t"
                 "%7.3f\t%7.3f\t%7.3f\t%7.3f\t"
                 "%7.3f\t%7.3f\t%7.3f\t%7.3f\t"
                 "%7.3f\t%7.3f\t%7.3f",
                 dr, cpi->psnr[0].stat[STAT_ALL] / cpi->count[0], total_psnr,
                 cpi->psnr[0].stat[STAT_ALL] / cpi->count[0], total_psnr,
                 total_ssim, total_ssim,
                 cpi->fastssim.stat[STAT_ALL] / cpi->count[0],
                 cpi->psnrhvs.stat[STAT_ALL] / cpi->count[0],
                 cpi->psnr[0].worst, cpi->worst_ssim, cpi->fastssim.worst,
                 cpi->psnrhvs.worst, cpi->psnr[0].stat[STAT_Y] / cpi->count[0],
                 cpi->psnr[0].stat[STAT_U] / cpi->count[0],
                 cpi->psnr[0].stat[STAT_V] / cpi->count[0]);

        if (cpi->b_calculate_blockiness) {
          SNPRINT(headings, "\t  Block\tWstBlck");
          SNPRINT2(results, "\t%7.3f", cpi->total_blockiness / cpi->count[0]);
          SNPRINT2(results, "\t%7.3f", cpi->worst_blockiness);
        }

        if (cpi->b_calculate_consistency) {
          double consistency =
              avm_sse_to_psnr((double)cpi->total_samples[0], peak,
                              (double)cpi->total_inconsistency);

          SNPRINT(headings, "\tConsist\tWstCons");
          SNPRINT2(results, "\t%7.3f", consistency);
          SNPRINT2(results, "\t%7.3f", cpi->worst_consistency);
        }

        SNPRINT(headings, "\t   Time\tRcErr\tAbsErr");
        SNPRINT2(results, "\t%8.0f", total_encode_time);
        SNPRINT2(results, " %7.2f", rate_err);
        SNPRINT2(results, " %7.2f", fabs(rate_err));

        SNPRINT(headings, "\tAPsnr611");
        SNPRINT2(results, " %7.3f",
                 (6 * cpi->psnr[0].stat[STAT_Y] + cpi->psnr[0].stat[STAT_U] +
                  cpi->psnr[0].stat[STAT_V]) /
                     (cpi->count[0] * 8));

        const uint32_t in_bit_depth = cpi->oxcf.input_cfg.input_bit_depth;
        const uint32_t bit_depth = cpi->td.mb.e_mbd.bd;
        if (in_bit_depth < bit_depth) {
          const double peak_hbd = (double)((1 << bit_depth) - 1);
          const double total_psnr_hbd =
              avm_sse_to_psnr((double)cpi->total_samples[1], peak_hbd,
                              (double)cpi->total_sq_error[1]);
          SNPRINT(headings,
                  "\t AVGPsnrH GLBPsnrH AVPsnrPH GLPsnrPH"
                  " AVPsnrYH APsnrCbH APsnrCrH WstPsnrH");
          SNPRINT2(results, "\t%7.3f",
                   cpi->psnr[1].stat[STAT_ALL] / cpi->count[1]);
          SNPRINT2(results, "  %7.3f", total_psnr_hbd);
          SNPRINT2(results, "  %7.3f",
                   cpi->psnr[1].stat[STAT_ALL] / cpi->count[1]);
          SNPRINT2(results, "  %7.3f", total_psnr_hbd);
          SNPRINT2(results, "  %7.3f",
                   cpi->psnr[1].stat[STAT_Y] / cpi->count[1]);
          SNPRINT2(results, "  %7.3f",
                   cpi->psnr[1].stat[STAT_U] / cpi->count[1]);
          SNPRINT2(results, "  %7.3f",
                   cpi->psnr[1].stat[STAT_V] / cpi->count[1]);
          SNPRINT2(results, "  %7.3f", cpi->psnr[1].worst);
        }
        fprintf(f, "%s\n", headings);
        fprintf(f, "%s\n", results);
      }

      fclose(f);
    }
#endif  // CONFIG_INTERNAL_STATS
#if CONFIG_SPEED_STATS
    if (!is_stat_generation_stage(cpi)) {
      fprintf(stdout, "tx_search_count = %d\n", cpi->tx_search_count);
    }
#endif  // CONFIG_SPEED_STATS

#if CONFIG_COLLECT_PARTITION_STATS == 2
    if (!is_stat_generation_stage(cpi)) {
      av2_print_fr_partition_timing_stats(&cpi->partition_stats,
                                          "fr_part_timing_data.csv");
    }
#endif  // CONFIG_COLLECT_PARTITION_STATS == 2
  }

  TplParams *const tpl_data = &cpi->tpl_data;
  for (int frame = 0; frame < MAX_LAG_BUFFERS; ++frame) {
    avm_free(tpl_data->tpl_stats_pool[frame]);
    avm_free_frame_buffer(&tpl_data->tpl_rec_pool[frame]);
  }

  // Both coding and LAP stages now own their worker teams (R22).
  if (cpi->compressor_stage != LAP_STAGE || cpi->mt_info.workers != NULL) {
    // Stop loop-filter lanes while the shared worker array and hub are still
    // alive, then join the worker team and release its hub.
    av2_lfmt_pool_release(cpi);
    terminate_worker_data(cpi);
    if (cpi->mt_info.batch_hub != NULL) {
      avm_batch_hub_destroy((AVxBatchHub *)cpi->mt_info.batch_hub);
      cpi->mt_info.batch_hub = NULL;
    }
    if (cpi->mt_info.task_group != NULL) {
      avm_task_group_destroy((AVxTaskGroup *)cpi->mt_info.task_group);
      cpi->mt_info.task_group = NULL;
    }
    free_thread_data(cpi);
  }

  av2_free_lr_search_bufs(cpi);
  free_gdf_stripe_bufs(cpi);

  MultiThreadInfo *const mt_info = &cpi->mt_info;
#if CONFIG_MULTITHREAD
  pthread_mutex_t *const enc_row_mt_mutex_ = mt_info->enc_row_mt.mutex_;
  pthread_mutex_t *const gm_mt_mutex_ = mt_info->gm_sync.mutex_;
  pthread_cond_t *const gm_mt_cond_ = mt_info->gm_sync.cond_;
  if (enc_row_mt_mutex_ != NULL) {
    pthread_mutex_destroy(enc_row_mt_mutex_);
    avm_free(enc_row_mt_mutex_);
  }
  if (gm_mt_mutex_ != NULL) {
    pthread_mutex_destroy(gm_mt_mutex_);
    avm_free(gm_mt_mutex_);
  }
  if (gm_mt_cond_ != NULL) {
    pthread_cond_destroy(gm_mt_cond_);
    avm_free(gm_mt_cond_);
  }
#endif
  av2_row_mt_mem_dealloc(cpi);
  avm_free(mt_info->tile_thr_data);
  avm_free(mt_info->workers);
  if (cpi->compressor_stage != LAP_STAGE) {
    avm_free(mt_info->tip_worker_data);
    av2_tip_dealloc(&mt_info->tip_sync);
  }

  av2_tpl_dealloc(&tpl_data->tpl_mt_sync);
  av2_tpl_free_syncs(tpl_data);
  if (cpi->compressor_stage != LAP_STAGE && mt_info->num_workers > 1) {
    av2_loop_filter_dealloc(&mt_info->lf_row_sync);
    av2_loop_restoration_dealloc(&mt_info->lr_row_sync, mt_info->num_workers);
    av2_ccso_filter_dealloc(&mt_info->ccso_sync);
    av2_gm_dealloc(&mt_info->gm_sync);
  }

  dealloc_compressor_data(cpi);
  av2_free_firstpass_data(&cpi->firstpass_data);

#if CONFIG_INTERNAL_STATS
  avm_free(cpi->ssim_vars);
  cpi->ssim_vars = NULL;
#endif  // CONFIG_INTERNAL_STATS

  if (cpi->compressor_stage == ENCODE_STAGE) free_tip_ref_frame(cm);

  free_bru_info(cm);

  av2_ccso_ctx_free(cpi);
  av2_search_pool_release(cpi);
  av2_lfmt_pool_release(cpi);
  av2_tf_scratch_release(cpi);
  av2_lfmt_gdf_scratch_release(cpi);
  av2_free_tile_pack_cache(cpi);

  av2_remove_common(cm);
  av2_free_ref_frame_buffers(cm->buffer_pool);

  avm_free(cpi->subgop_config_str);
  avm_free(cpi->subgop_config_path);
  avm_free(cpi->tip_first);
  avm_thread_trace_flush_env();
  avm_free(cpi);

#ifdef OUTPUT_YUV_REC
  fclose(yuv_rec_file);
#endif
}

static void generate_psnr_packet(AV2_COMP *cpi) {
  struct avm_codec_cx_pkt pkt;
  int i;
  PSNR_STATS psnr;
  const uint32_t in_bit_depth = cpi->oxcf.input_cfg.input_bit_depth;
  const uint32_t bit_depth = cpi->td.mb.e_mbd.bd;
  const YV12_BUFFER_CONFIG *b =
      cpi->common.show_existing_frame
          ? &cpi->common.ref_frame_map[cpi->common.sef_ref_fb_idx]->buf
          : &cpi->common.cur_frame->buf;
  avm_calc_highbd_psnr(cpi->source, b, &psnr, bit_depth, in_bit_depth,
                       is_lossless_requested(&cpi->oxcf.rc_cfg));

  for (i = 0; i < 4; ++i) {
    pkt.data.psnr.samples[i] = psnr.samples[i];
    pkt.data.psnr.sse[i] = psnr.sse[i];
    pkt.data.psnr.psnr[i] = psnr.psnr[i];
  }

  if (in_bit_depth < bit_depth) {
    for (i = 0; i < 4; ++i) {
      pkt.data.psnr.samples_hbd[i] = psnr.samples_hbd[i];
      pkt.data.psnr.sse_hbd[i] = psnr.sse_hbd[i];
      pkt.data.psnr.psnr_hbd[i] = psnr.psnr_hbd[i];
    }
  }

  pkt.kind = AVM_CODEC_PSNR_PKT;
  avm_codec_pkt_list_add(cpi->output_pkt_list, &pkt);
}

int av2_use_as_reference(int *ext_ref_frame_flags, int ref_frame_flags) {
  if (ref_frame_flags > ((1 << INTER_REFS_PER_FRAME) - 1)) return -1;

  *ext_ref_frame_flags = ref_frame_flags;
  return 0;
}

int av2_copy_reference_enc(AV2_COMP *cpi, int idx, YV12_BUFFER_CONFIG *sd) {
  AV2_COMMON *const cm = &cpi->common;
  const int num_planes = av2_num_planes(cm);
  YV12_BUFFER_CONFIG *cfg = get_ref_frame(cm, idx);
  if (cfg) {
    avm_yv12_copy_frame(cfg, sd, num_planes);
    return 0;
  } else {
    return -1;
  }
}

int av2_set_reference_enc(AV2_COMP *cpi, int idx, YV12_BUFFER_CONFIG *sd) {
  AV2_COMMON *const cm = &cpi->common;
  const int num_planes = av2_num_planes(cm);
  YV12_BUFFER_CONFIG *cfg = get_ref_frame(cm, idx);
  if (cfg) {
    avm_yv12_copy_frame(sd, cfg, num_planes);
    return 0;
  } else {
    return -1;
  }
}

#ifdef OUTPUT_YUV_REC
void avm_write_one_yuv_frame(AV2_COMMON *cm, YV12_BUFFER_CONFIG *s) {
  uint16_t *src = s->y_buffer;
  int h = cm->height;
  if (yuv_rec_file == NULL) return;

  do {
    fwrite(src, s->y_width, 2, yuv_rec_file);
    src += s->y_stride;
  } while (--h);

  src = s->u_buffer;
  h = s->uv_height;

  do {
    fwrite(src, s->uv_width, 2, yuv_rec_file);
    src += s->uv_stride;
  } while (--h);

  src = s->v_buffer;
  h = s->uv_height;

  do {
    fwrite(src, s->uv_width, 2, yuv_rec_file);
    src += s->uv_stride;
  } while (--h);

  fflush(yuv_rec_file);
  return;
}
#endif  // OUTPUT_YUV_REC

static void set_mv_search_params(AV2_COMP *cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  MotionVectorSearchParams *const mv_search_params = &cpi->mv_search_params;
  const int max_mv_def = AVMMAX(cm->width, cm->height);

  // Default based on max resolution.
  mv_search_params->mv_step_param =
      av2_init_search_range(max_mv_def, cpi->oxcf.tool_cfg.enable_high_motion);

  if (cpi->sf.mv_sf.auto_mv_step_size) {
    if (frame_is_intra_only(cm)) {
      // Initialize max_mv_magnitude for use in the first INTER frame
      // after a key/intra-only frame.
      mv_search_params->max_mv_magnitude = max_mv_def;
    } else {
      // Use cpi->max_mv_magnitude == -1 to exclude first pass case.
      if (cm->immediate_output_picture &&
          mv_search_params->max_mv_magnitude != -1) {
        // Allow mv_steps to correspond to twice the max mv magnitude found
        // in the previous frame, capped by the default max_mv_magnitude based
        // on resolution.
        mv_search_params->mv_step_param = av2_init_search_range(
            AVMMIN(max_mv_def, 2 * mv_search_params->max_mv_magnitude),
            cpi->oxcf.tool_cfg.enable_high_motion);
      }
      mv_search_params->max_mv_magnitude = -1;
    }
  }
}

static void subtract_average_c(uint16_t *src, int16_t *dst, int width,
                               int height, int round_offset, int num_pel_log2) {
  int sum = round_offset;
  const uint16_t *recon = src;
  for (int j = 0; j < height; ++j) {
    for (int i = 0; i < width; ++i) {
      sum += recon[i];
    }
    recon += CFL_BUF_LINE;
  }
  const int avg = sum / num_pel_log2;
  for (int j = 0; j < height; ++j) {
    for (int i = 0; i < width; ++i) {
      dst[i] = src[i] - avg;
      src[i] = avg;
    }
    src += CFL_BUF_LINE;
    dst += CFL_BUF_LINE;
  }
}

static int64_t compute_sad(const uint16_t *src, uint16_t *src2, int width,
                           int height, int round_offset, int src2_stride) {
  int sad = round_offset;
  for (int j = 0; j < height; ++j) {
    for (int i = 0; i < width; ++i) {
      sad += abs(src[i] - src2[i]);
    }
    src += CFL_BUF_LINE;
    src2 += src2_stride;
  }
  return sad;
}

static void av2_cfl_predict_hbd_pre_analysis(const int16_t *ac_buf_q3,
                                             uint16_t *dst, int dst_stride,
                                             int alpha_q3, int bit_depth,
                                             int width, int height) {
  for (int j = 0; j < height; ++j) {
    for (int i = 0; i < width; ++i) {
      dst[i] = clip_pixel_highbd(
          get_scaled_luma_q0(alpha_q3, ac_buf_q3[i]) + dst[i], bit_depth);
    }
    dst += dst_stride;
    ac_buf_q3 += CFL_BUF_LINE;
  }
}

static int cfl_block_dc_value(const uint16_t *src, int src_stride, int width,
                              int height) {
  int dc_val = 0;
  const uint16_t *chroma = src;
  for (int i = 0; i < width; ++i) {
    dc_val += src[i];
  }

  chroma += src_stride;
  for (int j = 0; j < height; ++j) {
    dc_val += chroma[-1];
    chroma += src_stride;
  }

  return dc_val / (width + height);
}

static void av2_cfl_predict_hbd_dc(const uint16_t *src, uint16_t *dst,
                                   int src_stride, int width, int height) {
  const int dc_val = cfl_block_dc_value(src, src_stride, width, height);
  for (int j = 0; j < height; ++j) {
    for (int i = 0; i < width; ++i) {
      dst[i] = dc_val;
    }
    dst += CFL_BUF_LINE;
  }
}

static int64_t av2_cfl_predict_hbd_sad(const int16_t *ac_buf_q3,
                                       const uint16_t *src, int src_stride,
                                       int dc_val, int alpha_q3, int bit_depth,
                                       int width, int height) {
  int sad = 2;
  for (int j = 0; j < height; ++j) {
    for (int i = 0; i < width; ++i) {
      const int pred = clip_pixel_highbd(
          get_scaled_luma_q0(alpha_q3, ac_buf_q3[i]) + dc_val, bit_depth);
      sad += abs(pred - src[i]);
    }
    ac_buf_q3 += CFL_BUF_LINE;
    src += src_stride;
  }
  return sad;
}

static void cfl_luma_subsampling_420_hbd_c(const uint16_t *input,
                                           int input_stride,
                                           uint16_t *output_q3, int width,
                                           int height) {
  for (int j = 0; j < height; j += 2) {
    for (int i = 0; i < width; i += 2) {
      const int bot = i + input_stride;
      output_q3[i >> 1] =
          (input[i] + input[i + 1] + input[bot] + input[bot + 1]) << 1;
    }
    input += input_stride << 1;
    output_q3 += CFL_BUF_LINE;
  }
}

typedef struct CflDsTask {
  const AV2_COMP *cpi;
  const uint16_t *src;
  const uint16_t *src_chroma[2];
  int stride;
  int width;
  int height;
  int bd;
  int chroma_stride;
  int subsampling_x;
  int subsampling_y;
  int n_cols;
  int n_rows;
  int filter_type;
  int *dc_cache;
  int64_t *comp_cost;
  int *dc_vals;
  uint8_t *row_done;
  int next_row;
  int stop;
} CflDsTask;

static void cfl_ds_compute_row(CflDsTask *const task, const int ri,
                               uint16_t *const recon_buf_q3,
                               uint16_t *const dc_buf_q3,
                               int16_t *const ac_buf_q3) {
  const int blk_w = 16;
  const int blk_h = 16;
  const int r = 2 + ri * blk_h;
  const int ss_x = task->subsampling_x;
  const int ss_y = task->subsampling_y;
  const int filter_type = task->filter_type;
  for (int ci = 0; ci < task->n_cols; ++ci) {
    const int c = 2 + ci * blk_w;
    const uint16_t *const this_src = task->src + r * task->stride + c;
    const uint16_t *const this_src_chroma[2] = {
      task->src_chroma[0] + (r >> ss_y) * task->chroma_stride + (c >> ss_x),
      task->src_chroma[1] + (r >> ss_y) * task->chroma_stride + (c >> ss_x)
    };
    if (ss_x == 1 && ss_y == 0) {
      cfl_adaptive_luma_subsampling_422_hbd_c(
          this_src, task->stride, recon_buf_q3, blk_w, blk_h, filter_type);
    } else if (ss_x == 0 && ss_y == 0) {
      cfl_luma_subsampling_444_hbd_c(this_src, task->stride, recon_buf_q3,
                                     blk_w, blk_h);
    } else if (filter_type == 1) {
      cfl_luma_subsampling_420_hbd_121_c(this_src, task->stride, recon_buf_q3,
                                         blk_w, blk_h);
    } else if (filter_type == 2) {
      cfl_luma_subsampling_420_hbd_colocated_c(
          this_src, task->stride, recon_buf_q3, blk_w, blk_h);
    } else {
      cfl_luma_subsampling_420_hbd_c(this_src, task->stride, recon_buf_q3,
                                     blk_w, blk_h);
    }
    int alpha[2];
    cfl_derive_block_implicit_scaling_factor_2(
        recon_buf_q3, this_src_chroma[0], this_src_chroma[1], blk_w >> ss_x,
        blk_h >> ss_y, CFL_BUF_LINE, task->chroma_stride, &alpha[0], &alpha[1]);
    subtract_average_c(recon_buf_q3, ac_buf_q3, blk_w >> ss_x, blk_h >> ss_y,
                       4, (blk_w >> ss_x) * (blk_h >> ss_y));
    for (int comp = 0; comp < 2; ++comp) {
      const int64_t idx =
          ((int64_t)ri * task->n_cols + ci) * 2 + comp;
      const uint16_t *const this_chroma = this_src_chroma[comp];
      int64_t filter_cost;
      if (ss_x == 1 && ss_y == 1) {
        int dc_val;
        if (task->dc_cache != NULL && filter_type != 0) {
          dc_val = task->dc_cache[idx];
        } else {
          dc_val = cfl_block_dc_value(this_chroma - task->chroma_stride,
                                      task->chroma_stride, blk_w >> 1,
                                      blk_h >> 1);
          if (filter_type == 0) task->dc_vals[idx] = dc_val;
        }
        filter_cost = av2_cfl_predict_hbd_sad(
            ac_buf_q3, this_chroma, task->chroma_stride, dc_val, alpha[comp],
            task->bd, blk_w >> 1, blk_h >> 1);
      } else {
        av2_cfl_predict_hbd_dc(this_chroma - task->chroma_stride, dc_buf_q3,
                               task->chroma_stride, blk_w >> ss_x,
                               blk_h >> ss_y);
        av2_cfl_predict_hbd_pre_analysis(ac_buf_q3, dc_buf_q3, CFL_BUF_LINE,
                                         alpha[comp], task->bd, blk_w >> ss_x,
                                         blk_h >> ss_y);
        filter_cost = compute_sad(dc_buf_q3, this_chroma, blk_w >> 1,
                                  blk_h >> 1, 2, task->chroma_stride);
      }
      task->comp_cost[idx] = filter_cost;
    }
  }
}

static int cfl_ds_worker_hook(void *arg1, void *arg2) {
  CflDsTask *const task = (CflDsTask *)arg1;
  (void)arg2;
  uint16_t recon_buf_q3[CFL_BUF_SQUARE];
  uint16_t dc_buf_q3[CFL_BUF_SQUARE];
  int16_t ac_buf_q3[CFL_BUF_SQUARE];
  for (;;) {
    if (__atomic_load_n(&task->stop, __ATOMIC_ACQUIRE)) break;
    const int ri =
        __atomic_fetch_add(&task->next_row, 1, __ATOMIC_RELAXED);
    if (ri >= task->n_rows) break;
    cfl_ds_compute_row(task, ri, recon_buf_q3, dc_buf_q3, ac_buf_q3);
    __atomic_store_n(&task->row_done[ri], 1, __ATOMIC_RELEASE);
  }
  return 1;
}

static int cfl_ds_run_filter(CflDsTask *const task, int64_t *const cost_out,
                             const int64_t best_cost, const int nworkers,
                             AVxWorker *const workers,
                             uint16_t *const recon_buf_q3,
                             uint16_t *const dc_buf_q3,
                             int16_t *const ac_buf_q3) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  task->next_row = 0;
  task->stop = 0;
  memset(task->row_done, 0, (size_t)task->n_rows);
  for (int i = 1; i < nworkers; ++i) {
    AVxWorker *const worker = &workers[i];
    worker->hook = cfl_ds_worker_hook;
    worker->data1 = task;
    worker->data2 = NULL;
    worker->had_error = 0;
    winterface->launch(worker);
  }
  int retire_ri = 0;
  int64_t cost = 0;
  int prune = 0;
  while (retire_ri < task->n_rows) {
    if (__atomic_load_n(&task->row_done[retire_ri], __ATOMIC_ACQUIRE)) {
      for (int ci = 0; ci < task->n_cols; ++ci) {
        for (int comp = 0; comp < 2; ++comp) {
          const int64_t idx =
              ((int64_t)retire_ri * task->n_cols + ci) * 2 + comp;
          if (task->filter_type == 0 && task->dc_cache != NULL &&
              task->subsampling_x == 1 && task->subsampling_y == 1) {
            task->dc_cache[idx] = task->dc_vals[idx];
          }
          cost += task->comp_cost[idx];
          if (cost >= best_cost) {
            prune = 1;
            break;
          }
        }
        if (prune) break;
      }
      if (prune) break;
      ++retire_ri;
      continue;
    }
    const int ri =
        __atomic_fetch_add(&task->next_row, 1, __ATOMIC_RELAXED);
    if (ri < task->n_rows) {
      cfl_ds_compute_row(task, ri, recon_buf_q3, dc_buf_q3, ac_buf_q3);
      __atomic_store_n(&task->row_done[ri], 1, __ATOMIC_RELEASE);
      continue;
    }
    while (!__atomic_load_n(&task->row_done[retire_ri], __ATOMIC_ACQUIRE)) {
      sched_yield();
    }
  }
  __atomic_store_n(&task->stop, 1, __ATOMIC_RELEASE);
  int had_error = 0;
  for (int i = 1; i < nworkers; ++i) {
    if (!winterface->sync(&workers[i])) had_error = 1;
  }
  *cost_out = cost;
  return had_error ? -1 : prune;
}

static void compute_cfl_ds_filter_index(AV2_COMP *cpi,
                                         const YV12_BUFFER_CONFIG *src_buf,
                                         int use_workers, int *out_index) {
  AV2_COMMON *cm = &cpi->common;
  const uint16_t *src = src_buf->y_buffer;
  uint16_t *src_chroma_u = src_buf->u_buffer;
  uint16_t *src_chroma_v = src_buf->v_buffer;
  assert(src != NULL);
  const int stride = src_buf->y_stride;
  const int width = src_buf->y_width;
  const int height = src_buf->y_height;
  const int bd = cm->seq_params.bit_depth;

  const int chroma_stride = src_buf->uv_stride;
  const int subsampling_x = src_buf->subsampling_x;
  const int subsampling_y = src_buf->subsampling_y;

  if (subsampling_x == 0 && subsampling_y == 0) {
    // For 4:4:4 chroma format the downsampling filter is not used.
    *out_index = 0;
    return;
  }
  if (cpi->oxcf.tool_cfg.select_cfl_ds_filter < 3) {
    *out_index = cpi->oxcf.tool_cfg.select_cfl_ds_filter;
    return;
  }
  const int blk_w = 16;
  const int blk_h = 16;

  uint16_t recon_buf_q3[CFL_BUF_SQUARE];
  uint16_t dc_buf_q3[CFL_BUF_SQUARE];
  // Q3 AC contributions (reconstructed luma pixels - tx block avg)
  int16_t ac_buf_q3[CFL_BUF_SQUARE];
  const int n_blk_cols = width > 4 ? (width - 4) / blk_w : 0;
  const int n_blk_rows = height > 4 ? (height - 4) / blk_h : 0;
  int *dc_cache = NULL;
  if (subsampling_x == 1 && subsampling_y == 1 && n_blk_cols > 0 &&
      n_blk_rows > 0) {
    dc_cache = (int *)avm_malloc((size_t)n_blk_cols * n_blk_rows * 2 *
                                 sizeof(*dc_cache));
  }
  int64_t cost[3] = { 0, 0, 0 };
  int64_t best_cost = INT64_MAX;
  int best_index = 0;
  int nworkers = cpi->mt_info.num_workers;
  if (use_workers && cpi->mt_info.workers != NULL && nworkers > 1 &&
      n_blk_cols > 0 && n_blk_rows > 0) {
    while (nworkers > 1 &&
           cpi->mt_info.workers[nworkers - 1].status_ != OK) {
      --nworkers;
    }
    if (nworkers > 1) {
      const size_t n_blocks = (size_t)n_blk_cols * n_blk_rows;
      int64_t *comp_cost =
          (int64_t *)avm_malloc(n_blocks * 2 * sizeof(*comp_cost));
      int *dc_vals = (int *)avm_malloc(n_blocks * 2 * sizeof(*dc_vals));
      uint8_t *row_done = (uint8_t *)avm_malloc((size_t)n_blk_rows);
      if (comp_cost != NULL && dc_vals != NULL && row_done != NULL) {
        CflDsTask task;
        memset(&task, 0, sizeof(task));
        task.cpi = cpi;
        task.src = src;
        task.src_chroma[0] = src_chroma_u;
        task.src_chroma[1] = src_chroma_v;
        task.stride = stride;
        task.width = width;
        task.height = height;
        task.bd = bd;
        task.chroma_stride = chroma_stride;
        task.subsampling_x = subsampling_x;
        task.subsampling_y = subsampling_y;
        task.n_cols = n_blk_cols;
        task.n_rows = n_blk_rows;
        task.dc_cache = dc_cache;
        task.comp_cost = comp_cost;
        task.dc_vals = dc_vals;
        task.row_done = row_done;
        int parallel_failed = 0;
        for (int filter_type = 0; filter_type < 3; ++filter_type) {
          task.filter_type = filter_type;
          int64_t filter_cost = 0;
          const int prune = cfl_ds_run_filter(
              &task, &filter_cost, best_cost, nworkers,
              cpi->mt_info.workers, recon_buf_q3, dc_buf_q3, ac_buf_q3);
          if (prune < 0) {
            parallel_failed = 1;
            break;
          }
          cost[filter_type] = filter_cost;
          if (!prune && cost[filter_type] < best_cost) {
            best_cost = cost[filter_type];
          }
        }
        if (!parallel_failed) {
          int64_t min_cost = INT64_MAX;
          for (int i = 0; i < 3; ++i) {
            if (cost[i] < min_cost) {
              min_cost = cost[i];
              best_index = i;
            }
          }
          avm_free(row_done);
          avm_free(dc_vals);
          avm_free(comp_cost);
          if (dc_cache != NULL) avm_free(dc_cache);
          *out_index = best_index;
          return;
        }
      }
      avm_free(row_done);
      avm_free(dc_vals);
      avm_free(comp_cost);
    }
  }
  for (int filter_type = 0; filter_type < 3; ++filter_type) {
    bool prune = false;
    for (int r = 2, ri = 0; r + blk_h <= height - 2;
         r += blk_h, ++ri) {
      for (int c = 2, ci = 0; c + blk_w <= width - 2;
           c += blk_w, ++ci) {
        const uint16_t *const this_src = src + r * stride + c;
        uint16_t *const this_src_chroma[2] = {
          src_chroma_u + (r >> subsampling_y) * chroma_stride +
              (c >> subsampling_x),
          src_chroma_v + (r >> subsampling_y) * chroma_stride +
              (c >> subsampling_x)
        };

        if (subsampling_x == 1 && subsampling_y == 0) {
          cfl_adaptive_luma_subsampling_422_hbd_c(
              this_src, stride, recon_buf_q3, blk_w, blk_h, filter_type);
        } else if (subsampling_x == 0 && subsampling_y == 0) {
          cfl_luma_subsampling_444_hbd_c(this_src, stride, recon_buf_q3, blk_w,
                                         blk_h);
        } else if (filter_type == 1) {
          cfl_luma_subsampling_420_hbd_121_c(this_src, stride, recon_buf_q3,
                                             blk_w, blk_h);
        } else if (filter_type == 2) {
          cfl_luma_subsampling_420_hbd_colocated_c(this_src, stride,
                                                   recon_buf_q3, blk_w, blk_h);
        } else {
          cfl_luma_subsampling_420_hbd_c(this_src, stride, recon_buf_q3, blk_w,
                                         blk_h);
        }
        int alpha[2];
        cfl_derive_block_implicit_scaling_factor_2(
            recon_buf_q3, this_src_chroma[0], this_src_chroma[1],
            blk_w >> subsampling_x, blk_h >> subsampling_y, CFL_BUF_LINE,
            chroma_stride, &alpha[0], &alpha[1]);
        subtract_average_c(
            recon_buf_q3, ac_buf_q3, blk_w >> subsampling_x,
            blk_h >> subsampling_y, 4,
            (blk_w >> subsampling_x) * (blk_h >> subsampling_y));
        for (int comp = 0; comp < 2; comp++) {
          uint16_t *const this_chroma = this_src_chroma[comp];
          int64_t filter_cost;
          if (subsampling_x == 1 && subsampling_y == 1) {
            int dc_val;
            int *const cache =
                dc_cache ? dc_cache + (ri * n_blk_cols + ci) * 2 + comp : NULL;
            if (cache != NULL && filter_type != 0) {
              dc_val = *cache;
            } else {
              dc_val = cfl_block_dc_value(this_chroma - chroma_stride,
                                          chroma_stride, blk_w >> 1,
                                          blk_h >> 1);
              if (cache != NULL) *cache = dc_val;
            }
            filter_cost = av2_cfl_predict_hbd_sad(
                ac_buf_q3, this_chroma, chroma_stride, dc_val, alpha[comp], bd,
                blk_w >> 1, blk_h >> 1);
          } else {
            av2_cfl_predict_hbd_dc(this_chroma - chroma_stride, dc_buf_q3,
                                   chroma_stride, blk_w >> subsampling_x,
                                   blk_h >> subsampling_y);
            av2_cfl_predict_hbd_pre_analysis(ac_buf_q3, dc_buf_q3, CFL_BUF_LINE,
                                             alpha[comp], bd,
                                             blk_w >> subsampling_x,
                                             blk_h >> subsampling_y);
            filter_cost = compute_sad(dc_buf_q3, this_chroma, blk_w >> 1,
                                      blk_h >> 1, 2, chroma_stride);
          }
          cost[filter_type] = cost[filter_type] + filter_cost;
          if (cost[filter_type] >= best_cost) {
            prune = true;
            break;
          }
        }
        if (prune) break;
      }
      if (prune) break;
    }
    if (!prune && cost[filter_type] < best_cost) {
      best_cost = cost[filter_type];
    }
  }
  int64_t min_cost = INT64_MAX;
  for (int i = 0; i < 3; ++i) {
    if (cost[i] < min_cost) {
      min_cost = cost[i];
      best_index = i;
    }
  }
  if (dc_cache != NULL) avm_free(dc_cache);
  *out_index = best_index;
}

void av2_set_downsample_filter_options(AV2_COMP *cpi) {
  AV2_COMMON *cm = &cpi->common;
  const int32_t cached_index = -1;
  int idx = cached_index;
  if (cpi->source_prep != NULL && cpi->lookahead != NULL &&
      av2_source_prep_get_cfl_ds(cpi->source_prep, cpi->lookahead,
                                 cpi->unfiltered_source, &idx)) {
    cm->seq_params.cfl_ds_filter_index = idx;
    return;
  }
  compute_cfl_ds_filter_index(cpi, cpi->unfiltered_source, 1, &idx);
  cm->seq_params.cfl_ds_filter_index = idx;
}

static int count_colors_detector(const uint16_t *src, int stride, int rows,
                                 int cols, int bit_depth) {
  const int shift = bit_depth - 8;
  uint8_t colors[4];
  int num_colors = 0;
#if defined(__aarch64__)
  const uint16x8_t limit = vdupq_n_u16(256);
  for (int r = 0; r < rows; ++r) {
    const uint16_t *const row = src + r * stride;
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
      uint16x8_t v = vld1q_u16(row + c);
      if (shift == 2) {
        v = vshrq_n_u16(v, 2);
      } else if (shift == 4) {
        v = vshrq_n_u16(v, 4);
      } else if (shift != 0) {
        v = vshlq_u16(v, vdupq_n_s16((int16_t)-shift));
      }
      // Lanes at or above 256 are skipped as in the scalar path.
      uint16x8_t handled = vcgeq_u16(v, limit);
      for (int k = 0; k < num_colors; ++k) {
        handled = vorrq_u16(handled, vceqq_u16(v, vdupq_n_u16(colors[k])));
      }
      uint16x8_t pending_mask = vmvnq_u16(handled);
      uint64_t pending =
          vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(pending_mask, 8)), 0);
      while (pending) {
        // Visit the first unseen lane in row order.
        const int lane = __builtin_ctzll(pending) >> 3;
        const uint8_t this_val = (uint8_t)(row[c + lane] >> shift);
        if (num_colors == 4) return 5;
        colors[num_colors++] = this_val;
        const uint16x8_t eq = vceqq_u16(v, vdupq_n_u16(this_val));
        pending &= ~vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(eq, 8)), 0);
      }
    }
    for (; c < cols; ++c) {
      const int this_val = row[c] >> shift;
      if (this_val >= 256) continue;
      int k = 0;
      while (k < num_colors && colors[k] != this_val) ++k;
      if (k == num_colors) {
        if (num_colors == 4) return 5;
        colors[num_colors++] = (uint8_t)this_val;
      }
    }
  }
#else
  for (int r = 0; r < rows; ++r) {
    const uint16_t *const row = src + r * stride;
    for (int c = 0; c < cols; ++c) {
      const int this_val = row[c] >> shift;
      if (this_val >= 256) continue;
      int k = 0;
      while (k < num_colors && colors[k] != this_val) ++k;
      if (k == num_colors) {
        if (num_colors == 4) return 5;
        colors[num_colors++] = (uint8_t)this_val;
      }
    }
  }
#endif
  return num_colors;
}

typedef struct ScreenDetCounts {
  int num_low_color_blks;
  int num_low_color_var_blks;
  int num_high_contrast_blks;
  int num_sharp_blks;
  int num_antialiased_text_blks;
  int num_textured_photo_blks;
  int num_nonsolid_blks;
} ScreenDetCounts;

#define SCREEN_DET_NONSOLID 0x01
#define SCREEN_DET_LOW_COLOR 0x02
#define SCREEN_DET_LOW_COLOR_VAR 0x04
#define SCREEN_DET_HIGH_CONTRAST 0x08
#define SCREEN_DET_SHARP 0x10
#define SCREEN_DET_ANTIALIASED_TEXT 0x20
#define SCREEN_DET_TEXTURED_PHOTO 0x40

// Returns true when the top 4 populated 8-bit luma bins cover at least 224 of
// 256 pixels, which isolates anti-aliased text/UI from textured content.
static AVM_INLINE bool has_dense_top4_bins(const int *count_buf) {
  int top4[4] = { 0, 0, 0, 0 };
  for (int i = 0; i < 256; ++i) {
    const int cnt = count_buf[i];
    if (cnt > top4[3]) {
      top4[3] = cnt;
      for (int k = 2; k >= 0 && top4[k + 1] > top4[k]; --k) {
        const int tmp = top4[k];
        top4[k] = top4[k + 1];
        top4[k + 1] = tmp;
      }
    }
  }
  return top4[0] + top4[1] + top4[2] + top4[3] >= 224;
}

typedef struct ScreenDetTask {
  const AV2_COMP *cpi;
  const uint16_t *src;
  int stride;
  int width;
  int height;
  int bd;
  int blk_w;
  int blk_h;
  int blk_cols;
  int blk_rows;
  int color_thresh;
  unsigned int var_thresh;
  int col_factor;
  int var_factor;
  int can_stop_early;
  int enable_extended;
  int step;
  uint8_t *flags;
  uint8_t *row_done;
  int next_row;
  int stop;
} ScreenDetTask;

static uint8_t screen_det_classify_block(const ScreenDetTask *const task,
                                         const uint16_t *const this_src) {
  int n_colors;
  int count_buf[256];
  if (task->enable_extended) {
    av2_count_colors_highbd(this_src, task->stride, task->blk_w, task->blk_h,
                            task->bd, NULL, count_buf, &n_colors, NULL);
  } else {
    n_colors = count_colors_detector(this_src, task->stride, task->blk_h,
                                     task->blk_w, task->bd);
  }
  if (n_colors <= 1) return 0;
  uint8_t flags = SCREEN_DET_NONSOLID;
  if (n_colors <= task->color_thresh) {
    flags |= SCREEN_DET_LOW_COLOR;
    struct buf_2d buf;
    buf.stride = task->stride;
    buf.buf = (uint16_t *)this_src;
    const unsigned int var = av2_high_get_sby_perpixel_variance(
        task->cpi, &buf, BLOCK_16X16, task->bd);
    if (var > task->var_thresh) flags |= SCREEN_DET_LOW_COLOR_VAR;
    if (var >= 4) flags |= SCREEN_DET_HIGH_CONTRAST;
    if (var >= 8) flags |= SCREEN_DET_SHARP;
  } else if (task->enable_extended) {
    if (n_colors <= 24 && has_dense_top4_bins(count_buf)) {
      struct buf_2d buf;
      buf.stride = task->stride;
      buf.buf = (uint16_t *)this_src;
      const unsigned int var = av2_high_get_sby_perpixel_variance(
          task->cpi, &buf, BLOCK_16X16, task->bd);
      if (var >= 64) flags |= SCREEN_DET_ANTIALIASED_TEXT;
    } else if (n_colors > 40) {
      flags |= SCREEN_DET_TEXTURED_PHOTO;
    }
  }
  return flags;
}

static AVM_INLINE void screen_det_accumulate_flags(
    const uint8_t flags, ScreenDetCounts *const counts) {
  if (flags & SCREEN_DET_NONSOLID) ++counts->num_nonsolid_blks;
  if (flags & SCREEN_DET_LOW_COLOR) ++counts->num_low_color_blks;
  if (flags & SCREEN_DET_LOW_COLOR_VAR) ++counts->num_low_color_var_blks;
  if (flags & SCREEN_DET_HIGH_CONTRAST) ++counts->num_high_contrast_blks;
  if (flags & SCREEN_DET_SHARP) ++counts->num_sharp_blks;
  if (flags & SCREEN_DET_ANTIALIASED_TEXT)
    ++counts->num_antialiased_text_blks;
  if (flags & SCREEN_DET_TEXTURED_PHOTO) ++counts->num_textured_photo_blks;
}

static AVM_INLINE int screen_det_early_stop(const ScreenDetTask *const task,
                                            const ScreenDetCounts *const counts,
                                            const int processed_blocks,
                                            const int total_blocks) {
  const int remaining = total_blocks - processed_blocks;
  const int64_t area = (int64_t)task->width * task->height;
  const int64_t blk_area = (int64_t)task->blk_w * task->blk_h;
  const int allow_now = (int64_t)counts->num_low_color_blks * blk_area *
                            task->col_factor >
                        area;
  const int allow_possible =
      (int64_t)(counts->num_low_color_blks + remaining) * blk_area *
          task->col_factor >
      area;
  const int strict_now =
      (int64_t)counts->num_low_color_var_blks * blk_area * task->var_factor >
      area;
  const int strict_possible =
      (int64_t)(counts->num_low_color_var_blks + remaining) * blk_area *
          task->var_factor >
      area;
  const int trial_now =
      (int64_t)counts->num_low_color_blks * blk_area * 50 > area;
  const int trial_possible =
      (int64_t)(counts->num_low_color_blks + remaining) * blk_area * 50 >
      area;
  const int sharp_now =
      (int64_t)counts->num_sharp_blks * blk_area * 128 > area;
  const int sharp_possible =
      (int64_t)(counts->num_sharp_blks + remaining) * blk_area * 128 > area;
  return (allow_now || !allow_possible) &&
         (strict_now || !strict_possible) &&
         (trial_now || !trial_possible) && (sharp_now || !sharp_possible);
}

static void screen_det_compute_row(ScreenDetTask *const task, const int ri) {
  const int r = ri * task->blk_h;
  for (int ci = 0; ci < task->blk_cols; ++ci) {
    const int idx = ri * task->blk_cols + ci;
    if (task->step == 2 && (ri & 1) && ((ci & 1) == 0)) {
      task->flags[idx] = 0;
      continue;
    }
    const uint16_t *const this_src =
        task->src + r * task->stride + ci * task->blk_w;
    task->flags[idx] = screen_det_classify_block(task, this_src);
  }
}

static int screen_det_worker_hook(void *arg1, void *arg2) {
  ScreenDetTask *const task = (ScreenDetTask *)arg1;
  (void)arg2;
  for (;;) {
    if (__atomic_load_n(&task->stop, __ATOMIC_ACQUIRE)) break;
    const int ri =
        __atomic_fetch_add(&task->next_row, 1, __ATOMIC_RELAXED);
    if (ri >= task->blk_rows) break;
    screen_det_compute_row(task, ri);
    __atomic_store_n(&task->row_done[ri], 1, __ATOMIC_RELEASE);
  }
  return 1;
}

static int screen_det_run_parallel(ScreenDetTask *const task,
                                   const int nworkers,
                                   AVxWorker *const workers,
                                   ScreenDetCounts *const out) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  task->next_row = 0;
  task->stop = 0;
  memset(task->row_done, 0, (size_t)task->blk_rows);
  const int actual_workers = AVMMIN(nworkers, MAX_NUM_THREADS);
  for (int i = 1; i < actual_workers; ++i) {
    AVxWorker *const worker = &workers[i];
    worker->hook = screen_det_worker_hook;
    worker->data1 = task;
    worker->data2 = NULL;
    worker->had_error = 0;
    winterface->launch(worker);
  }
  const int total_blocks = task->blk_cols * task->blk_rows;
  int retire_ri = 0;
  int retire_ci = 0;
  int processed_blocks = 0;
  ScreenDetCounts counts;
  memset(&counts, 0, sizeof(counts));
  while (retire_ri < task->blk_rows) {
    if (__atomic_load_n(&task->row_done[retire_ri], __ATOMIC_ACQUIRE)) {
      const int idx = retire_ri * task->blk_cols + retire_ci;
      screen_det_accumulate_flags(task->flags[idx], &counts);
      ++processed_blocks;
      if (task->can_stop_early &&
          screen_det_early_stop(task, &counts, processed_blocks,
                                total_blocks)) {
        break;
      }
      ++retire_ci;
      if (retire_ci == task->blk_cols) {
        retire_ci = 0;
        ++retire_ri;
      }
      continue;
    }
    const int ri =
        __atomic_fetch_add(&task->next_row, 1, __ATOMIC_RELAXED);
    if (ri < task->blk_rows) {
      screen_det_compute_row(task, ri);
      __atomic_store_n(&task->row_done[ri], 1, __ATOMIC_RELEASE);
      continue;
    }
    while (!__atomic_load_n(&task->row_done[retire_ri], __ATOMIC_ACQUIRE)) {
      sched_yield();
    }
  }
  __atomic_store_n(&task->stop, 1, __ATOMIC_RELEASE);
  int had_error = 0;
  for (int i = 1; i < actual_workers; ++i) {
    if (!winterface->sync(&workers[i])) had_error = 1;
  }
  if (had_error) return -1;
  *out = counts;
  return 0;
}

static void screen_det_compute_counts(AV2_COMP *cpi,
                                      const YV12_BUFFER_CONFIG *src_buf,
                                      int use_workers,
                                      ScreenDetCounts *out_counts) {
  const AV2_COMMON *const cm = &cpi->common;
  // Estimate if the source frame is screen content, based on the portion of
  // blocks that have few luma colors.
  const uint16_t *src = src_buf->y_buffer;
  assert(src != NULL);
  const int stride = src_buf->y_stride;
  const int width = src_buf->y_width;
  const int height = src_buf->y_height;
  const int bd = cm->seq_params.bit_depth;
  const int blk_w = 16;
  const int blk_h = 16;
  // These threshold values are selected experimentally.
  const int color_thresh = 4;
  const unsigned int var_thresh = 0;
  // Enable extended spatial screen-content detection at speed >= 1 and
  // resolutions > 270p (keeping speed 0 unchanged, and avoiding photo
  // subtraction or subsampling at <= 270p where a 16x16 grid is too coarse).
  // Adds anti-aliased text/UI counting, textured-photo penalty, 50%
  // checkerboard subsampling (speed >= 4), and the speed >= 6 keyframe
  // fallback on top of the baseline 2..4-color block count.
  const bool enable_extended_scc_detect =
      cpi->oxcf.speed >= 1 && AVMMIN(cm->width, cm->height) > 270;
  const int step = (cpi->oxcf.speed >= 4 && enable_extended_scc_detect) ? 2 : 1;
  const int blk_cols = width / blk_w;
  const int blk_rows = height / blk_h;
  const int total_blocks = blk_cols * blk_rows;
  const long long max_term =
      (long long)total_blocks * blk_h * blk_w * 12;
  ScreenDetTask task;
  memset(&task, 0, sizeof(task));
  task.cpi = cpi;
  task.src = src;
  task.stride = stride;
  task.width = width;
  task.height = height;
  task.bd = bd;
  task.blk_w = blk_w;
  task.blk_h = blk_h;
  task.blk_cols = blk_cols;
  task.blk_rows = blk_rows;
  task.color_thresh = color_thresh;
  task.var_thresh = var_thresh;
  task.col_factor = 11;
  task.var_factor = 12;
  task.enable_extended = enable_extended_scc_detect;
  task.step = step;
  task.can_stop_early = !enable_extended_scc_detect &&
                        (long long)width * height <= INT_MAX &&
                        max_term <= INT_MAX;

  ScreenDetCounts counts;
  memset(&counts, 0, sizeof(counts));
  int parallel_done = 0;
  if (use_workers && cpi->mt_info.workers != NULL &&
      cpi->mt_info.num_workers > 1 &&
      blk_cols > 0 && blk_rows > 0) {
    int nworkers = cpi->mt_info.num_workers;
    while (nworkers > 1 &&
           cpi->mt_info.workers[nworkers - 1].status_ != OK) {
      --nworkers;
    }
    if (nworkers > 1) {
      const size_t n_blocks = (size_t)blk_cols * blk_rows;
      uint8_t *block_flags = (uint8_t *)avm_malloc(n_blocks);
      uint8_t *row_done = (uint8_t *)avm_malloc((size_t)blk_rows);
      if (block_flags != NULL && row_done != NULL) {
        task.flags = block_flags;
        task.row_done = row_done;
        if (screen_det_run_parallel(&task, nworkers, cpi->mt_info.workers,
                                    &counts) == 0) {
          parallel_done = 1;
        }
      }
      avm_free(row_done);
      avm_free(block_flags);
    }
  }
  if (!parallel_done) {
    memset(&counts, 0, sizeof(counts));
    int processed_blocks = 0;
    int stop_scan = 0;
    for (int ri = 0; ri < blk_rows && !stop_scan; ++ri) {
      const int r = ri * blk_h;
      for (int ci = 0; ci < blk_cols; ++ci) {
        if (step == 2 && (ri & 1) && ((ci & 1) == 0)) continue;
        const uint16_t *const this_src =
            src + r * stride + ci * blk_w;
        const uint8_t flags = screen_det_classify_block(&task, this_src);
        screen_det_accumulate_flags(flags, &counts);
        ++processed_blocks;
        if (task.can_stop_early &&
            screen_det_early_stop(&task, &counts, processed_blocks,
                                  total_blocks)) {
          stop_scan = 1;
          break;
        }
      }
    }
  }
  if (step == 2) {
    counts.num_low_color_blks *= 2;
    counts.num_low_color_var_blks *= 2;
    counts.num_high_contrast_blks *= 2;
    counts.num_sharp_blks *= 2;
    counts.num_antialiased_text_blks *= 2;
    counts.num_textured_photo_blks *= 2;
    counts.num_nonsolid_blks *= 2;
  }

  *out_counts = counts;
}

GopSccLevel av2_set_screen_content_options(AV2_COMP *cpi,
                                           FeatureFlags *features) {
  const AV2_COMMON *const cm = &cpi->common;
  const uint8_t force_sc = cm->seq_params.force_screen_content_tools;
  if (cpi->oxcf.mode == REALTIME) {
    features->allow_screen_content_tools =
        force_sc == 2 ? (cpi->oxcf.tune_cfg.content == AVM_CONTENT_SCREEN)
                      : (force_sc != 0);
    features->allow_intrabc =
        features->allow_screen_content_tools && cpi->oxcf.kf_cfg.enable_intrabc;
    cpi->is_screen_content_type = features->allow_screen_content_tools
                                      ? SCC_FRAME_STRONG
                                      : SCC_FRAME_NONE;
    cpi->resize_dyn_is_screen_content =
        (cpi->oxcf.tune_cfg.content == AVM_CONTENT_SCREEN) || (force_sc == 1);
    return features->allow_screen_content_tools ? GOP_SCC_STRONG : GOP_SCC_NONE;
  }
  // Skip the spatial scan when screen-content tools are explicitly forced.
  if (force_sc == 0) {
    features->allow_screen_content_tools = features->allow_intrabc = 0;
    cpi->is_screen_content_type = SCC_FRAME_NONE;
    cpi->resize_dyn_is_screen_content =
        is_dynamic_resize_mode(cpi->oxcf.resize_cfg.resize_mode)
            ? av2_is_unfiltered_source_resize_dyn_sc(cpi)
            : (cpi->oxcf.tune_cfg.content == AVM_CONTENT_SCREEN);
    return GOP_SCC_NONE;
  }
  if (cpi->oxcf.tune_cfg.content == AVM_CONTENT_SCREEN || force_sc == 1) {
    features->allow_screen_content_tools = features->allow_intrabc = 1;
    const bool is_screen_tune =
        cpi->oxcf.tune_cfg.content == AVM_CONTENT_SCREEN;
    cpi->is_screen_content_type =
        is_screen_tune ? SCC_FRAME_STRONG : SCC_FRAME_WEAK;
    cpi->resize_dyn_is_screen_content = 1;
    return is_screen_tune ? GOP_SCC_STRONG : GOP_SCC_WEAK_NO_PAL;
  }
  const int width = cpi->unfiltered_source->y_width;
  const int height = cpi->unfiltered_source->y_height;
  const int blk_w = 16;
  const int blk_h = 16;
  const bool enable_extended_scc_detect =
      cpi->oxcf.speed >= 1 && AVMMIN(cm->width, cm->height) > 270;
  ScreenDetCounts counts;
  memset(&counts, 0, sizeof(counts));
  int cached_counts[7] = { 0 };
  if (cpi->source_prep != NULL && cpi->lookahead != NULL &&
      av2_source_prep_get_screen(cpi->source_prep, cpi->lookahead,
                                 cpi->unfiltered_source, cached_counts)) {
    counts.num_low_color_blks = cached_counts[0];
    counts.num_low_color_var_blks = cached_counts[1];
    counts.num_high_contrast_blks = cached_counts[2];
    counts.num_sharp_blks = cached_counts[3];
    counts.num_antialiased_text_blks = cached_counts[4];
    counts.num_textured_photo_blks = cached_counts[5];
    counts.num_nonsolid_blks = cached_counts[6];
  } else {
    screen_det_compute_counts(cpi, cpi->unfiltered_source, 1, &counts);
  }

  const int64_t area = (int64_t)width * height;
  const int64_t blk_area = (int64_t)blk_h * blk_w;
  // Flag sharp low-color screen/UI/voxel content (> 1/128 ~= 0.78% of frame
  // area with 2..4 colors and 8-bit per-pixel variance >= 8) so
  // RESIZE_DYNAMIC keeps native resolution.
  cpi->resize_dyn_is_screen_content =
      (int64_t)counts.num_sharp_blks * blk_area * 128 > area;

  // Penalize counts by 1/16 of textured (> 40-color) blocks so camera sequences
  // with sparse flat areas stay clean while anti-aliased UI/text still fires.
  const int net_adjust =
      counts.num_antialiased_text_blks - counts.num_textured_photo_blks / 16;
  const int adj_low_color_blks =
      AVMMAX(0, counts.num_low_color_blks + net_adjust);
  const int adj_low_color_var_blks =
      AVMMAX(0, counts.num_low_color_var_blks + net_adjust);
  const int adj_high_contrast_blks =
      AVMMAX(0, counts.num_high_contrast_blks + net_adjust);
  const int col_factor = 11;
  const int var_factor = 12;

  // Allow looser screen tools at > 1/11 low-color blocks; require > 1/12
  // non-zero-variance low-color blocks for the stricter detector tier.
  const bool allow_sc =
      (int64_t)adj_low_color_blks * blk_area * col_factor > area;
  bool strict_sc =
      allow_sc &&
      ((int64_t)adj_low_color_var_blks * blk_area * var_factor > area);

  // When the two-pass keyframe trial is disabled (speed >= 6), rescue partial
  // screen-content keyframes just below the 1/11 threshold if they have > 1/17
  // high-contrast low-color blocks.
  if (enable_extended_scc_detect && cpi->oxcf.speed >= 6 &&
      cm->current_frame.frame_type == KEY_FRAME && !allow_sc &&
      ((int64_t)adj_high_contrast_blks * blk_area * 17 > area)) {
    strict_sc = true;
  }

  // On frames dominated by solid-color background (> 50% 1-color blocks,
  // e.g. lyrics/slides/letterboxed text), evaluate text/graphics density over
  // active non-solid blocks with the photo-block penalty so small sharp text on
  // solid backgrounds is not diluted below threshold.
  const int total_blks = (width / blk_w) * (height / blk_h);
  const bool letterbox_scc =
      enable_extended_scc_detect && total_blks > 0 &&
      counts.num_nonsolid_blks > 0 &&
      counts.num_nonsolid_blks * 2 < total_blks &&
      (counts.num_high_contrast_blks + counts.num_antialiased_text_blks) >= 4 &&
      adj_high_contrast_blks * 6 > counts.num_nonsolid_blks;
  if (letterbox_scc) {
    strict_sc = true;
  }

  features->allow_screen_content_tools = allow_sc || strict_sc;
  features->allow_intrabc = 1;
  if (strict_sc) {
    cpi->is_screen_content_type = SCC_FRAME_STRONG;
    return GOP_SCC_STRONG;
  }
  if (allow_sc) {
    cpi->is_screen_content_type = SCC_FRAME_WEAK;
    return GOP_SCC_WEAK_NO_PAL;
  }
  cpi->is_screen_content_type = SCC_FRAME_NONE;
  // Require > 2% (1/50) low-color blocks to allow the two-pass keyframe trial.
  return ((int64_t)adj_low_color_blks * blk_area * 50 > area)
             ? GOP_SCC_TRIAL_CAND
             : GOP_SCC_NONE;
}

static void av2_source_prep_compute(void *cpi_v,
                                     const YV12_BUFFER_CONFIG *src,
                                     int want_cfl_ds, int *screen_counts,
                                     int *cfl_ds_filter_index) {
  AV2_COMP *cpi = (AV2_COMP *)cpi_v;
  ScreenDetCounts counts;
  memset(&counts, 0, sizeof(counts));
  screen_det_compute_counts(cpi, src, 0, &counts);
  screen_counts[0] = counts.num_low_color_blks;
  screen_counts[1] = counts.num_low_color_var_blks;
  screen_counts[2] = counts.num_high_contrast_blks;
  screen_counts[3] = counts.num_sharp_blks;
  screen_counts[4] = counts.num_antialiased_text_blks;
  screen_counts[5] = counts.num_textured_photo_blks;
  screen_counts[6] = counts.num_nonsolid_blks;
  *cfl_ds_filter_index = -1;
  if (want_cfl_ds && cpi->oxcf.tool_cfg.select_cfl_ds_filter >= 3 &&
      !(src->subsampling_x == 0 && src->subsampling_y == 0)) {
    int idx = 0;
    compute_cfl_ds_filter_index(cpi, src, 0, &idx);
    *cfl_ds_filter_index = idx;
  }
}

void av2_encoder_attach_source_pipeline(AV2_COMP *cpi) {
  if (cpi == NULL || cpi->lookahead == NULL) return;
  if (cpi->compressor_stage != ENCODE_STAGE) return;
  // BRU mutates the lookahead ring during coding; fence speculative picture
  // preparation off for those streams.
  if (cpi->oxcf.tool_cfg.enable_bru == 0) {
    if (cpi->source_prep == NULL) {
      cpi->source_prep = av2_source_prep_create(cpi, av2_source_prep_compute,
                                                cpi->lookahead);
      if (cpi->source_prep != NULL) {
        av2_lookahead_add_publish_callback(cpi->lookahead,
                                           av2_source_prep_on_publish,
                                           cpi->source_prep);
      }
    }
    if (cpi->tf_prefetch == NULL) {
      cpi->tf_prefetch = av2_tf_prefetch_create(cpi, cpi->lookahead);
      if (cpi->tf_prefetch != NULL) {
        av2_lookahead_add_publish_callback(cpi->lookahead,
                                           av2_tf_prefetch_on_publish,
                                           cpi->tf_prefetch);
      }
    }
  }
  if (cpi->rc_ledger == NULL) {
    cpi->rc_ledger = av2_rc_ledger_create();
    cpi->rc_ledger_slot = -1;
  }
  if (cpi->recode_speculator == NULL)
    cpi->recode_speculator = av2_recode_speculator_create();
  if (cpi->metrics_queue == NULL && cpi->async_metrics)
    cpi->metrics_queue = av2_bg_queue_create(2, "metrics");
}

void av2_encoder_publish_region_rows(AV2_COMP *cpi, int rows_ready) {
  if (cpi == NULL || cpi->common.cur_frame == NULL) return;
  av2_region_publish_rows(&cpi->common.cur_frame->buf, rows_ready);
}

int av2_is_unfiltered_source_resize_dyn_sc(AV2_COMP *cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  if (cpi->oxcf.tune_cfg.content == AVM_CONTENT_SCREEN ||
      cm->seq_params.force_screen_content_tools == 1) {
    return 1;
  }
  if (cpi->oxcf.mode == REALTIME) return 0;
  if (cpi->unfiltered_source == NULL ||
      cpi->unfiltered_source->y_buffer == NULL) {
    return 0;
  }
  const uint16_t *const src = cpi->unfiltered_source->y_buffer;
  const int stride = cpi->unfiltered_source->y_stride;
  const int width = cpi->unfiltered_source->y_width;
  const int height = cpi->unfiltered_source->y_height;
  const int bd = cm->seq_params.bit_depth;
  const int blk_w = 16;
  const int blk_h = 16;
  const int color_thresh = 4;
  const unsigned int sharp_var_thresh = 8;
  const int64_t area = (int64_t)width * (int64_t)height;
  int counts_sharp = 0;
  for (int r = 0; r + blk_h <= height; r += blk_h) {
    for (int c = 0; c + blk_w <= width; c += blk_w) {
      int count_buf[1 << 8];
      const uint16_t *const this_src = src + r * stride + c;
      int n_colors;
      av2_count_colors_highbd(this_src, stride, blk_w, blk_h, bd, NULL,
                              count_buf, &n_colors, NULL);
      if (n_colors > 1 && n_colors <= color_thresh) {
        struct buf_2d buf;
        buf.stride = stride;
        buf.buf = (uint16_t *)this_src;
        const unsigned int var =
            av2_high_get_sby_perpixel_variance(cpi, &buf, BLOCK_16X16, bd);
        if (var >= sharp_var_thresh) {
          ++counts_sharp;
          if ((int64_t)counts_sharp * blk_h * blk_w * 128 > area) return 1;
        }
      }
    }
  }
  return 0;
}

// Function pointer to search site config initialization
// of different search method functions.
typedef void (*av2_init_search_site_config)(search_site_config *cfg,
                                            int enable_high_motion, int stride);

av2_init_search_site_config
    av2_init_motion_compensation[NUM_DISTINCT_SEARCH_METHODS] = {
      av2_init_dsmotion_compensation, av2_init_motion_compensation_nstep,
      av2_init_motion_compensation_hex, av2_init_motion_compensation_bigdia
    };

// Copies only the fields written by av2_init_motion_compensation[method]
// from src into an independent destination configuration.
static void copy_search_site_config(search_site_config *dst,
                                    const search_site_config *src,
                                    SEARCH_METHODS method) {
  dst->enable_high_motion = src->enable_high_motion;
  dst->stride = src->stride;
  dst->num_search_steps = src->num_search_steps;
  const int steps = src->num_search_steps;
  memcpy(dst->searches_per_step, src->searches_per_step,
         (size_t)steps * sizeof(src->searches_per_step[0]));
  memcpy(dst->radius, src->radius, (size_t)steps * sizeof(src->radius[0]));
  for (int stage = 0; stage < steps; ++stage) {
    int sites;
    switch (method) {
      case DIAMOND:
      case NSTEP: sites = src->searches_per_step[stage] + 1; break;
      case HEX: sites = src->searches_per_step[stage]; break;
      case BIGDIA: sites = 8; break;
      default:
        assert(0 && "Unexpected search method");
        sites = 0;
        break;
    }
    memcpy(dst->site[stage], src->site[stage],
           (size_t)sites * sizeof(src->site[stage][0]));
  }
}

static void init_motion_estimation(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  MotionVectorSearchParams *const mv_search_params = &cpi->mv_search_params;
  const int y_stride = cpi->scaled_source.y_stride;
  const int y_stride_src = (cpi->oxcf.frm_dim_cfg.width != cm->width ||
                            cpi->oxcf.frm_dim_cfg.height != cm->height)
                               ? y_stride
                               : cpi->lookahead->buf->img.y_stride;
  int fpf_y_stride = cm->cur_frame != NULL ? cm->cur_frame->buf.y_stride
                                           : cpi->scaled_source.y_stride;

  // Update if search_site_cfg is uninitialized or the current frame has a new
  // stride
  const int should_update =
      !mv_search_params->search_site_cfg[SS_CFG_SRC][DIAMOND].stride ||
      !mv_search_params->search_site_cfg[SS_CFG_LOOKAHEAD][DIAMOND].stride ||
      (y_stride !=
       mv_search_params->search_site_cfg[SS_CFG_SRC][DIAMOND].stride);

  if (!should_update) {
    return;
  }

  // Initialization of search_site_cfg for NUM_DISTINCT_SEARCH_METHODS.
  const bool equal_stride = y_stride == y_stride_src;
  for (SEARCH_METHODS i = DIAMOND; i < NUM_DISTINCT_SEARCH_METHODS; i++) {
    search_site_config *const src_cfg =
        &mv_search_params->search_site_cfg[SS_CFG_SRC][i];
    av2_init_motion_compensation[i](
        src_cfg, cpi->oxcf.tool_cfg.enable_high_motion, y_stride);
    if (equal_stride) {
      copy_search_site_config(
          &mv_search_params->search_site_cfg[SS_CFG_LOOKAHEAD][i], src_cfg, i);
    } else {
      av2_init_motion_compensation[i](
          &mv_search_params->search_site_cfg[SS_CFG_LOOKAHEAD][i],
          cpi->oxcf.tool_cfg.enable_high_motion, y_stride_src);
    }
  }

  // First pass search site config initialization.
  av2_init_motion_fpf(&mv_search_params->search_site_cfg[SS_CFG_FPF][DIAMOND],
                      cpi->oxcf.tool_cfg.enable_high_motion, fpf_y_stride);
  for (SEARCH_METHODS i = NSTEP; i < NUM_DISTINCT_SEARCH_METHODS; i++) {
    memcpy(&mv_search_params->search_site_cfg[SS_CFG_FPF][i],
           &mv_search_params->search_site_cfg[SS_CFG_FPF][DIAMOND],
           sizeof(search_site_config));
  }
}

static void init_ref_frame_bufs(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  int i;
  BufferPool *const pool = cm->buffer_pool;
  cm->cur_frame = NULL;
  for (i = 0; i < cm->seq_params.ref_frames; ++i) {
    cm->ref_frame_map[i] = NULL;
  }
  for (i = 0; i < FRAME_BUFFERS; ++i) {
    pool->frame_bufs[i].ref_count = 0;
  }
}

void av2_validate_crop_window_chroma_alignment(AV2_COMP *cpi, int frame_width,
                                               int frame_height) {
  AV2_COMMON *const cm = &cpi->common;
  const SequenceHeader *const seq_params = &cm->seq_params;
  const struct CropWindow *const conf = &seq_params->conf;
  if (!conf->conf_win_enabled_flag) return;

  const int SubX = seq_params->subsampling_x + 1;
  const int SubY = seq_params->subsampling_y + 1;
  // Computed in 64 bits to avoid signed integer overflow, since
  // conf_win_left_offset * frame_width can exceed INT32_MAX.
  const int LeftPosX =
      (int)(((int64_t)conf->conf_win_left_offset * frame_width) /
            seq_params->max_frame_width);
  const int TopPosY =
      (int)(((int64_t)conf->conf_win_top_offset * frame_height) /
            seq_params->max_frame_height);

  // Conformance requirement 1: LeftPosX == SubX * (LeftPosX/Subx)
  if (!seq_params->monochrome && SubX > 1 &&
      LeftPosX != SubX * (LeftPosX / SubX)) {
    avm_internal_error(&cm->error, AVM_CODEC_INVALID_PARAM,
                       "crop_win_left_offset puts the conformance window left "
                       "position %d off the chroma grid at coded width %d: it "
                       "must be a multiple of SubX=%d",
                       LeftPosX, frame_width, SubX);
  }
  // Conformance requirement 2: TopPosY == SubY * (TopPosY / SubY)
  if (!seq_params->monochrome && SubY > 1 &&
      TopPosY != SubY * (TopPosY / SubY)) {
    avm_internal_error(&cm->error, AVM_CODEC_INVALID_PARAM,
                       "crop_win_top_offset puts the conformance window top "
                       "position %d off the chroma grid at coded height %d: it "
                       "must be a multiple of SubY=%d",
                       TopPosY, frame_height, SubY);
  }
}

void av2_check_initial_width(AV2_COMP *cpi, int subsampling_x,
                             int subsampling_y) {
  AV2_COMMON *const cm = &cpi->common;
  SequenceHeader *const seq_params = &cm->seq_params;
  InitialDimensions *const initial_dimensions = &cpi->initial_dimensions;

  if (!initial_dimensions->width ||
      seq_params->subsampling_x != subsampling_x ||
      seq_params->subsampling_y != subsampling_y) {
    seq_params->subsampling_x = subsampling_x;
    seq_params->subsampling_y = subsampling_y;

    av2_set_speed_features_framesize_independent(cpi, cpi->oxcf.speed);
    av2_set_speed_features_framesize_dependent(cpi, cpi->oxcf.speed);

    if (!is_stat_generation_stage(cpi)) {
      alloc_altref_frame_buffer(cpi);
      alloc_util_frame_buffers(cpi);
    }
    init_ref_frame_bufs(cpi);

    init_motion_estimation(cpi);  // TODO(agrange) This can be removed.

    initial_dimensions->width = cm->width;
    initial_dimensions->height = cm->height;
    cpi->initial_mbs = cm->mi_params.MBs;
  }
}

// Returns 1 if the assigned width or height was <= 0.
int av2_set_size_literal(AV2_COMP *cpi, int width, int height) {
  AV2_COMMON *cm = &cpi->common;
  av2_check_initial_width(cpi, cm->seq_params.subsampling_x,
                          cm->seq_params.subsampling_y);

  if (width <= 0 || height <= 0) return 1;

  cm->width = width;
  cm->height = height;

  const BLOCK_SIZE old_sb_size = cm->sb_size;
  const BLOCK_SIZE sb_size = av2_select_sb_size(cpi);
  if (!cpi->seq_params_locked) {
    set_sb_size(cm, sb_size);
  } else {
    av2_set_frame_sb_size(cm, sb_size);
  }
  cpi->td.sb_size = cm->sb_size;

  if (cpi->alloc_width && cpi->alloc_height) {
    if (old_sb_size != cm->sb_size) {
      // Reallocate sb_size-dependent buffers if the sb_size has changed.
      reallocate_sb_size_dependent_buffers(cpi);
    } else if (cm->width > cpi->alloc_width || cm->height > cpi->alloc_height) {
      av2_free_context_buffers(cm);
      av2_free_shared_coeff_buffer(&cpi->td.shared_coeff_buf);
      av2_free_sms_tree(&cpi->td);
      av2_free_sms_bufs(&cpi->td);
      av2_free_pc_tree_recursive(cpi->td.pc_root, av2_num_planes(cm), 0, 0);
      cpi->td.pc_root = NULL;
#if CONFIG_ML_PART_SPLIT
      av2_part_prune_tflite_close(&(cpi->td.partition_model));
#endif  // CONFIG_ML_PART_SPLIT
#if CONFIG_DIP_EXT_PRUNING
      intra_dip_mode_prune_close(&(cpi->td.dip_pruning_model));
#endif  // CONFIG_DIP_EXT_PRUNING
      av2_free_pmc(cpi->td.firstpass_ctx, av2_num_planes(cm));
      cpi->td.firstpass_ctx = NULL;
      alloc_compressor_data(cpi);
      realloc_segmentation_maps(cpi);
    }
  }
  update_frame_size(cpi);
  alloc_mb_mode_info_buffers(cpi);

  return 0;
}

static void setup_tip_frame_size(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  RefCntBuffer *tip_frame = cm->tip_ref.tip_frame;
  // Reset the frame pointers to the current frame size.
  if (avm_realloc_frame_buffer(
          &tip_frame->buf, cm->width, cm->height, cm->seq_params.subsampling_x,
          cm->seq_params.subsampling_y, cpi->oxcf.border_in_pixels,
          cm->features.byte_alignment, NULL, NULL, NULL, false)) {
    avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                       "Failed to allocate frame buffer");
  }

  tip_frame->frame_type = INTER_FRAME;

  tip_frame = cm->tip_ref.tmp_tip_frame;
  if (avm_realloc_frame_buffer(
          &tip_frame->buf, cm->width, cm->height, cm->seq_params.subsampling_x,
          cm->seq_params.subsampling_y, cpi->oxcf.border_in_pixels,
          cm->features.byte_alignment, NULL, NULL, NULL, false)) {
    avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                       "Failed to allocate frame buffer");
  }
  tip_frame->frame_type = INTER_FRAME;
}

void av2_set_frame_size(AV2_COMP *cpi, int width, int height) {
  AV2_COMMON *const cm = &cpi->common;
  const SequenceHeader *const seq_params = &cm->seq_params;
  const int num_planes = av2_num_planes(cm);
  MACROBLOCKD *const xd = &cpi->td.mb.e_mbd;
  int ref_frame;

  if (width != cm->width || height != cm->height) {
    // There has been a change in the encoded frame size
    av2_set_size_literal(cpi, width, height);
    // Recalculate 'all_lossless' in case super-resolution was (un)selected.
    cm->features.all_lossless = cm->features.coded_lossless;

    av2_noise_estimate_init(&cpi->noise_estimate, cm->width, cm->height);
  }

  av2_validate_crop_window_chroma_alignment(cpi, cm->width, cm->height);

  if (cm->bridge_frame_info.is_bridge_frame) {
    cm->bridge_frame_info.bridge_frame_max_height = cm->height;
    cm->bridge_frame_info.bridge_frame_max_width = cm->width;
  }
  set_mv_search_params(cpi);

  if (is_stat_consumption_stage(cpi)) {
    av2_set_target_rate(cpi, cm->width, cm->height);
  }

  alloc_frame_mvs(cm, cm->cur_frame);

  // Allocate above context buffers
  CommonContexts *const above_contexts = &cm->above_contexts;
  if (above_contexts->num_planes < av2_num_planes(cm) ||
      above_contexts->num_mi_cols < cm->mi_params.mi_cols ||
      above_contexts->num_tile_rows < cm->tiles.rows) {
    av2_free_above_context_buffers(above_contexts);
    if (av2_alloc_above_context_buffers(above_contexts, cm->tiles.rows,
                                        cm->mi_params.mi_cols,
                                        av2_num_planes(cm)))
      avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                         "Failed to allocate context buffers");
  }

  // Reset the frame pointers to the current frame size.
  if (avm_realloc_frame_buffer(
          &cm->cur_frame->buf, cm->width, cm->height, seq_params->subsampling_x,
          seq_params->subsampling_y, cpi->oxcf.border_in_pixels,
          cm->features.byte_alignment, NULL, NULL, NULL, cpi->alloc_pyramid))
    avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                       "Failed to allocate frame buffer");
  // Don't use cm->seq_params.enable_cdef because cm->seq_params.enable_cdef may
  // be changed to 0 when encoding the frame for single_picture_header_flag.
  const int use_cdef = cpi->oxcf.tool_cfg.enable_cdef;
  if (!is_stat_generation_stage(cpi) && use_cdef) {
    MultiThreadInfo *const mt_info = &cpi->mt_info;
    const int cdef_num_workers = AVMMAX(mt_info->num_workers, 1);
    av2_alloc_cdef_buffers(cm, &mt_info->cdef_worker, &mt_info->cdef_sync,
                           cdef_num_workers);
    av2_alloc_cdef_sync(cm, &mt_info->cdef_sync, cdef_num_workers);
  }

  const int frame_width = cm->width;
  const int frame_height = cm->height;
  set_restoration_unit_size(cm, frame_width, frame_height,
                            seq_params->subsampling_x,
                            seq_params->subsampling_y, cm->rst_info);
  for (int i = 0; i < num_planes; ++i)
    cm->rst_info[i].frame_restoration_type = RESTORE_NONE;

  av2_alloc_restoration_buffers(cm);
  if (!is_stat_generation_stage(cpi)) alloc_util_frame_buffers(cpi);
  init_motion_estimation(cpi);

  for (ref_frame = 0; ref_frame < INTER_REFS_PER_FRAME; ++ref_frame) {
    RefCntBuffer *const buf = get_ref_frame_buf(cm, ref_frame);
    if (buf != NULL) {
      struct scale_factors *sf = get_ref_scale_factors(cm, ref_frame);
      av2_setup_scale_factors_for_frame(sf, buf->buf.y_crop_width,
                                        buf->buf.y_crop_height, cm->width,
                                        cm->height);
      if (av2_is_scaled(sf)) avm_extend_frame_borders(&buf->buf, num_planes, 0);
    }
  }

  if (!is_stat_generation_stage(cpi) && cm->seq_params.enable_tip) {
    setup_tip_frame_size(cpi);
    RefCntBuffer *buf = get_ref_frame_buf(cm, TIP_FRAME);

    if (buf != NULL) {
      struct scale_factors *sf = get_ref_scale_factors(cm, TIP_FRAME);
      av2_setup_scale_factors_for_frame(sf, buf->buf.y_crop_width,
                                        buf->buf.y_crop_height, cm->width,
                                        cm->height);
      if (av2_is_scaled(sf)) avm_extend_frame_borders(&buf->buf, num_planes, 0);
    }
  }

  av2_setup_scale_factors_for_frame(&cm->sf_identity, cm->width, cm->height,
                                    cm->width, cm->height);

  set_ref_ptrs(cm, xd, 0, 0);
  realloc_bru_info(cm);
}

// ---------------------------------------------------------------------------
// AV2_LFMT: block-parallel GDF cost evaluation.
//
// gdf_optimizer() evaluates every 128x128 GDF block independently: it filters
// the block's 64x64 units with each (qp, scale) candidate and accumulates
// rec_pic_error[block] / flg_pic_error[scale][qp][block]. The blocks are the
// only outputs of that phase and are disjoint, but the evaluator uses shared
// scratch (lap/class/error lookup buffers and per-worker staged stripe
// windows copied from the immutable guided frame). Each worker therefore gets
// its own GdfInfo scratch and staging window, while the guided frame itself is
// read directly and never modified. The later parameter search stays serial
// and consumes the same per-block error arrays.
// ---------------------------------------------------------------------------

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#define GDF_MAX_BLOCK_VISITS 2
#define GDF_MODE2_BATCH_MIN_BLOCKS 16
typedef struct {
  int tile_row;
  int x_pos;
  int tile_height;
  int tile_width;
  int tile_top;
  int tile_left;
  int tile_right;
  int blk_idx;
  int num_visits;
  int y_pos[GDF_MAX_BLOCK_VISITS];
  int stripe_base[GDF_MAX_BLOCK_VISITS];
} GdfBlockUnit;

typedef struct GdfTaskResult {
  int64_t rec;
  int64_t flg[GDF_RDO_SCALE_NUM][GDF_RDO_QP_NUM];
} GdfTaskResult;

typedef struct GdfEvalTask {
  const GdfBlockUnit *b;
  int visit;
  int v_pos;
  int split;
  int64_t work;
  int order;
  int task_index;
} GdfEvalTask;

typedef struct {
  AV2_COMMON *cm;
  GdfInfo *gi;
  const GdfBlockUnit *blocks;
  int num_blocks;
  const GdfEvalTask *tasks;
  int num_tasks;
  GdfTaskResult *task_results;
  int nthreads;
  int num_tile_rows;
  int block_size;
  int unit_size;
  int qp_idx_base;
  int qp_idx_start;
  int ref_dst_idx;
  int bit_depth;
  int pxl_max;
  int pxl_shift;
  int err_shift;
  int err_shift_half_pow2;
  const uint16_t *rec_pnt;
  const uint16_t *org_pnt;
  int rec_stride;
  int org_stride;
  int64_t *rec_pic_error;
  int64_t *(*flg_pic_error)[GDF_RDO_QP_NUM];
  const int *blk_id_mult;
  const int *blk_desc_count;
  const int *block_order;
  const int64_t *block_prefix;
  int64_t total_work;
  int64_t *total_flg;
  int16_t *err_pic_alt;
  size_t err_alt_elems;
  int *next_block;
  int worker;
} GdfEvalCtx;

static void gdf_lfmt_qos(void) {
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

static int gdf_trace_level(void) {
  const char *env = getenv("AV2_R5_GDF_TRACE");
  return env == NULL ? 0 : atoi(env);
}

// Prepares the list of blocks in the exact order and block-index layout used
// by the serial loop, and marks BRU-skipped blocks.
static int gdf_collect_blocks(AV2_COMMON *cm, int *bru_skip_blk, int skip_bru,
                              GdfBlockUnit **out_blocks) {
  const int block_size = cm->gdf_info.gdf_block_size;
  const int unit_size = cm->gdf_info.gdf_unit_size;
  const int num_tile_rows = cm->tiles.rows;
  const int num_tile_cols = cm->tiles.cols;
  const int rec_height = cm->cur_frame->buf.y_height;
  int cap = cm->gdf_info.gdf_block_num * 2 + 16;
  GdfBlockUnit *blocks = (GdfBlockUnit *)avm_malloc(cap * sizeof(*blocks));
  const int num_blk_slots = AVMMAX(cm->gdf_info.gdf_block_num, 1);
  int *blk_to_desc =
      (int *)avm_malloc((size_t)num_blk_slots * sizeof(*blk_to_desc));
  for (int i = 0; i < num_blk_slots; ++i) blk_to_desc[i] = -1;
  int count = 0;
  int blk_idx = 0;
  int tile_blk_stripe0 = 0;

  for (int tile_row = 0; tile_row < num_tile_rows; ++tile_row) {
    TileInfo tile_info;
    av2_tile_init(&tile_info, cm, tile_row, 0);
    AV2PixelRect tile_rect = av2_get_tile_rect(&tile_info, cm, 0);
    const int tile_height = tile_rect.bottom - tile_rect.top;
    int attach_visit = 0;
    for (int y_pos = -GDF_TEST_STRIPE_OFF, blk_idx_h = 0; y_pos < tile_height;
         y_pos += block_size, blk_idx_h++) {
      if (blk_idx_h == cm->gdf_info.gdf_vert_blks_per_tile[tile_row]) {
        blk_idx -= cm->gdf_info.gdf_block_num_w;
        attach_visit = 1;
      }
      int blk_stripe = 0;
      for (int tile_col = 0; tile_col < num_tile_cols; ++tile_col) {
        av2_tile_init(&tile_info, cm, tile_row, tile_col);
        tile_rect = av2_get_tile_rect(&tile_info, cm, 0);
        const int tile_width = tile_rect.right - tile_rect.left;
        for (int x_pos = 0; x_pos < tile_width; x_pos += block_size) {
          if (skip_bru &&
              bru_is_fu_skipped_mbmi(
                  cm, (x_pos + tile_rect.left) >> MI_SIZE_LOG2,
                  (AVMMIN(y_pos + GDF_TEST_STRIPE_OFF,
                          rec_height - GDF_TEST_FRAME_BOUNDARY_SIZE) +
                   tile_rect.left) >>
                      MI_SIZE_LOG2,
                  block_size >> MI_SIZE_LOG2, block_size >> MI_SIZE_LOG2)) {
            if (bru_skip_blk != NULL) bru_skip_blk[blk_idx] = 1;
            blk_idx++;
            continue;
          }
          blk_stripe = 0;
          for (int v_pos = y_pos;
               v_pos < y_pos + block_size && v_pos < tile_height;
               v_pos += unit_size) {
            blk_stripe++;
          }
          int desc_idx = -1;
          if (attach_visit && blk_idx >= 0 &&
              blk_idx < cm->gdf_info.gdf_block_num) {
            desc_idx = blk_to_desc[blk_idx];
          }
          if (desc_idx >= 0 &&
              blocks[desc_idx].num_visits < GDF_MAX_BLOCK_VISITS) {
            GdfBlockUnit *b = &blocks[desc_idx];
            const int v = b->num_visits++;
            b->y_pos[v] = y_pos;
            b->stripe_base[v] = tile_blk_stripe0;
          } else {
            if (count >= cap) {
              avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                                 "GDF block list overflow");
              avm_free(blocks);
              avm_free(blk_to_desc);
              *out_blocks = NULL;
              return 0;
            }
            GdfBlockUnit *b = &blocks[count];
            b->tile_row = tile_row;
            b->x_pos = x_pos;
            b->tile_height = tile_height;
            b->tile_width = tile_width;
            b->tile_top = tile_rect.top;
            b->tile_left = tile_rect.left;
            b->tile_right = tile_rect.right;
            b->blk_idx = blk_idx;
            b->num_visits = 1;
            b->y_pos[0] = y_pos;
            b->stripe_base[0] = tile_blk_stripe0;
            if (blk_idx >= 0 && blk_idx < cm->gdf_info.gdf_block_num) {
              blk_to_desc[blk_idx] = count;
            }
            count++;
          }
          blk_idx++;
        }
      }
      tile_blk_stripe0 += blk_stripe;
    }
  }
  avm_free(blk_to_desc);
  *out_blocks = blocks;
  return count;
}

#if defined(__aarch64__)
typedef struct {
  int16x8_t zero16;
  int16x8_t pxlmax16;
  int16x8_t half16;
  int16x8_t neg_shift16;
  int16x8_t half2_16;
  int16x8_t half4_16;
  int16x8_t shift2_16;
  int16x8_t shift4_16;
  int fold2;
  int fold4;
} GdfScoreVecConsts;

// Applies the signed magnitude rounding of one correction value vector whose
// magnitude is already formed and whose sign bit mask is `neg`.
static inline int16x8_t gdf_round_scaled_s16(const int16x8_t mag,
                                             const int16x8_t half,
                                             const int16x8_t shift,
                                             const int16x8_t neg) {
  const int16x8_t r = vshlq_s16(vaddq_s16(mag, half), shift);
  return vsubq_s16(veorq_s16(r, neg), neg);
}

// Scores one error vector for all four GDF scales from shared reconstructed
// and original vectors. Error values come from the int8 GDF lookup tables, so
// |err| <= 128 and all scaled magnitudes (up to 4*|err| = 512) fit int16.
static inline void gdf_score_err_vec_s16(const int16x8_t e16,
                                         const int16x8_t r16,
                                         const int16x8_t o16,
                                         const int16x8_t drec,
                                         int32x4_t flg_row_acc[GDF_RDO_SCALE_NUM],
                                         const GdfScoreVecConsts *c) {
  const int16x8_t neg = vcltzq_s16(e16);
  const int16x8_t abse = vabsq_s16(e16);
  // The scale-4 correction has the largest magnitude. If every lane rounds to
  // zero there, every scale has zero correction; clipping is then the identity
  // for reconstructed pixels in [0, pxl_max] and all scales share one residual.
  int16x8_t rnd3;
  if (c->fold4) {
    rnd3 = gdf_round_scaled_s16(abse, c->half4_16, c->shift4_16, neg);
  } else {
    const int16x8_t abse2 = vaddq_s16(abse, abse);
    rnd3 = gdf_round_scaled_s16(vaddq_s16(abse2, abse2), c->half16,
                                c->neg_shift16, neg);
  }
  if (vmaxvq_s16(vabsq_s16(rnd3)) == 0) {
    const int32x4_t d2 =
        vaddq_s32(vmull_s16(vget_low_s16(drec), vget_low_s16(drec)),
                  vmull_high_s16(drec, drec));
    for (int s = 0; s < GDF_RDO_SCALE_NUM; s++)
      flg_row_acc[s] = vaddq_s32(flg_row_acc[s], d2);
    return;
  }
  const int16x8_t abse2 = vaddq_s16(abse, abse);
  const int16x8_t rnd0 =
      gdf_round_scaled_s16(abse, c->half16, c->neg_shift16, neg);
  int16x8_t rnd1;
  if (c->fold2) {
    rnd1 = gdf_round_scaled_s16(abse, c->half2_16, c->shift2_16, neg);
  } else {
    rnd1 = gdf_round_scaled_s16(abse2, c->half16, c->neg_shift16, neg);
  }
  const int16x8_t rnd2 = gdf_round_scaled_s16(vaddq_s16(abse2, abse),
                                              c->half16, c->neg_shift16, neg);
  const int16x8_t rnd[GDF_RDO_SCALE_NUM] = { rnd0, rnd1, rnd2, rnd3 };
  for (int s = 0; s < GDF_RDO_SCALE_NUM; s++) {
    const int16x8_t clipped =
        vminq_s16(vmaxq_s16(vaddq_s16(rnd[s], r16), c->zero16), c->pxlmax16);
    const int16x8_t d = vsubq_s16(clipped, o16);
    flg_row_acc[s] =
        vmlal_s16(flg_row_acc[s], vget_low_s16(d), vget_low_s16(d));
    flg_row_acc[s] = vmlal_high_s16(flg_row_acc[s], d, d);
  }
}
#endif  // defined(__aarch64__)

// Scores two paired QP-model error buffers in one walk over reconstructed and
// original pixels. The sums, per-QP bookkeeping and scalar tail remain exactly
// those of the former separate single-buffer calls.
static void gdf_score_unit_pair_local(
    const uint16_t *rec_pnt, const uint16_t *org_pnt,
    const int rec_stride, const int org_stride, const int16_t *err_pnt0,
    const int16_t *err_pnt1, const int err_stride, const int i_min,
    const int i_max, const int j_min, const int j_max, const int pxl_max,
    const int err_shift, const int err_half, int64_t *rec_pic_error,
    int64_t *flg_pic_error0[GDF_RDO_SCALE_NUM],
    int64_t *flg_pic_error1[GDF_RDO_SCALE_NUM], const int qp_idx0,
    const int qp_idx1, int64_t *total_flg, const int total_flg_mult) {
  int64_t local_rec = 0;
  int64_t local_flg0[GDF_RDO_SCALE_NUM] = { 0 };
  int64_t local_flg1[GDF_RDO_SCALE_NUM] = { 0 };
#if defined(__aarch64__)
  GdfScoreVecConsts c;
  c.zero16 = vdupq_n_s16(0);
  c.pxlmax16 = vdupq_n_s16((int16_t)pxl_max);
  c.half16 = vdupq_n_s16((int16_t)err_half);
  c.neg_shift16 = vdupq_n_s16((int16_t)(-err_shift));
  c.half2_16 = vdupq_n_s16((int16_t)(err_half >> 1));
  c.half4_16 = vdupq_n_s16((int16_t)(err_half >> 2));
  c.shift2_16 = vdupq_n_s16((int16_t)(1 - err_shift));
  c.shift4_16 = vdupq_n_s16((int16_t)(2 - err_shift));
  c.fold2 = err_shift >= 1;
  c.fold4 = err_shift >= 2;
  int64x2_t rec_acc = vdupq_n_s64(0);
  int64x2_t flg_acc0[GDF_RDO_SCALE_NUM];
  int64x2_t flg_acc1[GDF_RDO_SCALE_NUM];
  for (int s = 0; s < GDF_RDO_SCALE_NUM; s++) {
    flg_acc0[s] = vdupq_n_s64(0);
    flg_acc1[s] = vdupq_n_s64(0);
  }
  int32x4_t rec_batch = vdupq_n_s32(0);
  int32x4_t flg_batch0[GDF_RDO_SCALE_NUM];
  int32x4_t flg_batch1[GDF_RDO_SCALE_NUM];
  for (int s = 0; s < GDF_RDO_SCALE_NUM; s++) {
    flg_batch0[s] = vdupq_n_s32(0);
    flg_batch1[s] = vdupq_n_s32(0);
  }
  const int lane_iters = ((j_max - j_min) & ~7) >> 3;
  const int64_t max_sq = (int64_t)pxl_max * pxl_max;
  int batch_rows = i_max - i_min;
  if (batch_rows < 1) batch_rows = 1;
  if (lane_iters > 0 && max_sq > 0) {
    const int64_t per_row_lane = (int64_t)2 * lane_iters * max_sq;
    const int64_t safe_rows = INT32_MAX / per_row_lane;
    if (safe_rows < batch_rows) batch_rows = (int)safe_rows;
    if (batch_rows < 1) batch_rows = 1;
  }
  int batch_rows_done = 0;
#endif
  for (int i = i_min; i < i_max; i++) {
    const uint16_t *rec_row = rec_pnt + i * rec_stride;
    const uint16_t *org_row = org_pnt + i * org_stride;
    const int16_t *err_row0 = err_pnt0 + (i - i_min) * err_stride;
    const int16_t *err_row1 = err_pnt1 + (i - i_min) * err_stride;
    int j = j_min;
#if defined(__aarch64__)
    for (; j + 8 <= j_max; j += 8) {
      const int16x8_t e16_0 = vld1q_s16(err_row0 + (j - j_min));
      const int16x8_t e16_1 = vld1q_s16(err_row1 + (j - j_min));
      const int16x8_t r16 =
          vreinterpretq_s16_u16(vld1q_u16(rec_row + j));
      const int16x8_t o16 =
          vreinterpretq_s16_u16(vld1q_u16(org_row + j));
      const int16x8_t drec = vsubq_s16(r16, o16);
      if (qp_idx0 == 0) {
        rec_batch = vmlal_s16(rec_batch, vget_low_s16(drec),
                              vget_low_s16(drec));
        rec_batch = vmlal_high_s16(rec_batch, drec, drec);
      }
      gdf_score_err_vec_s16(e16_0, r16, o16, drec, flg_batch0, &c);
      gdf_score_err_vec_s16(e16_1, r16, o16, drec, flg_batch1, &c);
    }
    batch_rows_done++;
    if (batch_rows_done >= batch_rows) {
      if (qp_idx0 == 0) {
        rec_acc = vaddq_s64(rec_acc, vpaddlq_s32(rec_batch));
        rec_batch = vdupq_n_s32(0);
      }
      for (int s = 0; s < GDF_RDO_SCALE_NUM; s++) {
        flg_acc0[s] = vaddq_s64(flg_acc0[s], vpaddlq_s32(flg_batch0[s]));
        flg_acc1[s] = vaddq_s64(flg_acc1[s], vpaddlq_s32(flg_batch1[s]));
        flg_batch0[s] = vdupq_n_s32(0);
        flg_batch1[s] = vdupq_n_s32(0);
      }
      batch_rows_done = 0;
    }
#endif
    for (; j < j_max; j++) {
      const int err_idx = j - j_min;
      if (qp_idx0 == 0) {
        const int64_t tmp_err = (int64_t)rec_row[j] - org_row[j];
        local_rec += tmp_err * tmp_err;
      }
      for (int s = 0; s < GDF_RDO_SCALE_NUM; s++) {
        int32_t tmp_val0 = (s + 1) * err_row0[err_idx];
        if (tmp_val0 > 0) {
          tmp_val0 = (tmp_val0 + err_half) >> err_shift;
        } else {
          tmp_val0 = -(((-tmp_val0) + err_half) >> err_shift);
        }
        tmp_val0 =
            CLIP(tmp_val0 + (int)rec_row[j], 0, pxl_max) - (int)org_row[j];
        local_flg0[s] += (int64_t)tmp_val0 * tmp_val0;
        int32_t tmp_val1 = (s + 1) * err_row1[err_idx];
        if (tmp_val1 > 0) {
          tmp_val1 = (tmp_val1 + err_half) >> err_shift;
        } else {
          tmp_val1 = -(((-tmp_val1) + err_half) >> err_shift);
        }
        tmp_val1 =
            CLIP(tmp_val1 + (int)rec_row[j], 0, pxl_max) - (int)org_row[j];
        local_flg1[s] += (int64_t)tmp_val1 * tmp_val1;
      }
    }
  }
#if defined(__aarch64__)
  if (batch_rows_done > 0) {
    if (qp_idx0 == 0) rec_acc = vaddq_s64(rec_acc, vpaddlq_s32(rec_batch));
    for (int s = 0; s < GDF_RDO_SCALE_NUM; s++) {
      flg_acc0[s] = vaddq_s64(flg_acc0[s], vpaddlq_s32(flg_batch0[s]));
      flg_acc1[s] = vaddq_s64(flg_acc1[s], vpaddlq_s32(flg_batch1[s]));
    }
  }
  if (qp_idx0 == 0) local_rec += vaddvq_s64(rec_acc);
  for (int s = 0; s < GDF_RDO_SCALE_NUM; s++) {
    local_flg0[s] += vaddvq_s64(flg_acc0[s]);
    local_flg1[s] += vaddvq_s64(flg_acc1[s]);
  }
#endif
  if (qp_idx0 == 0) *rec_pic_error += local_rec;
  for (int s = 0; s < GDF_RDO_SCALE_NUM; s++) {
    *flg_pic_error0[s] += local_flg0[s];
    *flg_pic_error1[s] += local_flg1[s];
    if (total_flg != NULL && total_flg_mult != 0) {
      total_flg[s * GDF_RDO_QP_NUM + qp_idx0] +=
          (int64_t)total_flg_mult * local_flg0[s];
      total_flg[s * GDF_RDO_QP_NUM + qp_idx1] +=
          (int64_t)total_flg_mult * local_flg1[s];
    }
  }
}

// Evaluate two GDF QP models from one guided-feature load and class lookup.
// Each QP keeps its own clipping, weights, accumulators, normalization and
// error table, so the result is bit-identical to two separate inference calls.

#if defined(__aarch64__)
static inline int16x8_t gdf_pair_lookup_s16(const int16_t *tab, uint8x16_t idx) {
  // The four halfwords occupy the low half of a zero-filled 16-byte table;
  // TBL1 zero-fills indices past byte 15 exactly as the former zero second
  // TBL2 vector did, without the extra register and shuffle.
  const uint8x16_t tbl =
      vreinterpretq_u8_s16(vcombine_s16(vld1_s16(tab), vdup_n_s16(0)));
  return vreinterpretq_s16_u8(vqtbl1q_u8(tbl, idx));
}

#define GDF_PAIR_NORM_SHIFT \
  (GDF_TEST_INP_PREC - GDF_TRAIN_INP_PREC + GDF_TRAIN_PAR_SCALE_LOG2)
static inline int32x4_t gdf_pair_norm_clip_i32(
    int32x4_t acc, int32x4_t bias, int32x4_t scale, int32x4_t half,
    int32x4_t idx_min, int32x4_t zero, int32x4_t max_idx) {
  const int32x4_t v = vaddq_s32(acc, bias);
  // The GDF tables bound |inp| <= 512 and |weight| <= 512 over 22 inputs, so
  // |acc| <= 5,767,168 and |v| <= 5,784,446. With nonnegative scale <= 8 the
  // product and rounded sum (half = 16384) are representable in int32.
  // For v < 0, (v * scale + half - 1) >> N equals the old signed-magnitude
  // rounding, including negative half ties; v >= 0 subtracts nothing.
  const int32x4_t neg = vreinterpretq_s32_u32(vcltzq_s32(v));
  int32x4_t t = vaddq_s32(vaddq_s32(vmulq_s32(v, scale), half), neg);
  t = vshlq_s32(t, vdupq_n_s32(-GDF_PAIR_NORM_SHIFT));
  const int32x4_t q = vsubq_s32(t, idx_min);
  return vminq_s32(vmaxq_s32(q, zero), max_idx);
}

static inline int32x4_t gdf_pair_combine_idx(int32x4_t q0, int32x4_t q1,
                                             int32x4_t q2, int32_t off0,
                                             int32_t off1) {
  return vmlaq_n_s32(vmlaq_n_s32(q2, q1, off1), q0, off0);
}

static inline int16x8_t gdf_pair_pick_s16(const int16_t *tab, uint8x16_t idx,
                                          int uniform, int cls) {
  if (uniform) return vdupq_n_s16(tab[cls]);
  return gdf_pair_lookup_s16(tab, idx);
}
#endif  // defined(__aarch64__)

static void gdf_inference_pair_unit(
    const int i_min, const int i_max, const int j_min, const int j_max,
    const int qp_idx0, const int qp_idx1, const uint16_t *rec_pnt,
    const int rec_stride, uint16_t *const *gdf_lap_pnt,
    const int gdf_lap_stride, const uint32_t *gdf_cls_pnt,
    const int gdf_cls_stride, int16_t *err_pnt0, int16_t *err_pnt1,
    const int err_stride, const int pxl_shift, const int ref_dst_idx) {
  const int blk_height = i_max - i_min;
  const int blk_width = j_max - j_min;
#if defined(__aarch64__)
  if (blk_width > 0 && (blk_width & 7) == 0) {
    const int is_intra = ref_dst_idx == 0 ? 1 : 0;
    const int gdf_frm_max =
        is_intra ? GDF_NET_LUT_IDX_INTRA_MAX : GDF_NET_LUT_IDX_INTER_MAX;
    const int gdf_idx_min = -(gdf_frm_max >> 1);
    const int gdf_idx_max = gdf_frm_max - 1 + gdf_idx_min;
    const int gdf_idx_scale = AVMMAX(-gdf_idx_min, gdf_idx_max);
    const int32_t gdf_shift_half = 1 << (GDF_PAIR_NORM_SHIFT - 1);

    const int16_t *alpha0;
    const int16_t *weight0;
    const int32_t *bias0;
    const int8_t *gdftable0;
    const int16_t *alpha1;
    const int16_t *weight1;
    const int32_t *bias1;
    const int8_t *gdftable1;
    if (is_intra) {
      alpha0 = gdf_intra_alpha_table[qp_idx0];
      weight0 = gdf_intra_weight_table[qp_idx0];
      bias0 = gdf_intra_bias_table[qp_idx0];
      gdftable0 = gdf_intra_error_table[qp_idx0];
      alpha1 = gdf_intra_alpha_table[qp_idx1];
      weight1 = gdf_intra_weight_table[qp_idx1];
      bias1 = gdf_intra_bias_table[qp_idx1];
      gdftable1 = gdf_intra_error_table[qp_idx1];
    } else {
      const int inter_ref_dst_idx = ref_dst_idx - 1;
      alpha0 = gdf_inter_alpha_table[inter_ref_dst_idx][qp_idx0];
      weight0 = gdf_inter_weight_table[inter_ref_dst_idx][qp_idx0];
      bias0 = gdf_inter_bias_table[inter_ref_dst_idx][qp_idx0];
      gdftable0 = gdf_inter_error_table[inter_ref_dst_idx][qp_idx0];
      alpha1 = gdf_inter_alpha_table[inter_ref_dst_idx][qp_idx1];
      weight1 = gdf_inter_weight_table[inter_ref_dst_idx][qp_idx1];
      bias1 = gdf_inter_bias_table[inter_ref_dst_idx][qp_idx1];
      gdftable1 = gdf_inter_error_table[inter_ref_dst_idx][qp_idx1];
    }

    int gdf_idx_offset[GDF_NET_LUT_IDX_NUM];
    for (int idx = 0; idx < GDF_NET_LUT_IDX_NUM; idx++) {
      gdf_idx_offset[idx] = 1;
      for (int r_idx = 0; r_idx < GDF_NET_LUT_IDX_NUM - 1 - idx; r_idx++) {
        gdf_idx_offset[idx] *= gdf_frm_max;
      }
    }

    const int16x8_t min_inp = vdupq_n_s16(-(1 << (GDF_TEST_INP_PREC - 1)));
    const int16x8_t max_inp =
        vdupq_n_s16((1 << (GDF_TEST_INP_PREC - 1)) - 1);
    const int16x8_t shift16 = vdupq_n_s16((int16_t)pxl_shift);
    const uint32x4_t shift32 = vdupq_n_u32((uint32_t)pxl_shift);

    // Expand the eight per-pixel classes into the byte offsets used to gather
    // each lane's 32-bit bias from the 16-byte per-index table.
    static const uint8_t cls_expand_lo[16] = { 0, 0, 0, 0, 1, 1, 1, 1,
                                               2, 2, 2, 2, 3, 3, 3, 3 };
    static const uint8_t cls_expand_hi[16] = { 4, 4, 4, 4, 5, 5, 5, 5,
                                               6, 6, 6, 6, 7, 7, 7, 7 };
    static const uint8_t bias_byte_pat[16] = { 0, 1, 2, 3, 0, 1, 2, 3,
                                               0, 1, 2, 3, 0, 1, 2, 3 };
    const uint8x16_t v_expand_lo = vld1q_u8(cls_expand_lo);
    const uint8x16_t v_expand_hi = vld1q_u8(cls_expand_hi);
    const uint8x16_t v_byte_pat = vld1q_u8(bias_byte_pat);
    const uint8x16_t bias0_v0 = vld1q_u8((const uint8_t *)bias0);
    const uint8x16_t bias0_v1 = vld1q_u8((const uint8_t *)(bias0 + 4));
    const uint8x16_t bias0_v2 = vld1q_u8((const uint8_t *)(bias0 + 8));
    const uint8x16_t bias1_v0 = vld1q_u8((const uint8_t *)bias1);
    const uint8x16_t bias1_v1 = vld1q_u8((const uint8_t *)(bias1 + 4));
    const uint8x16_t bias1_v2 = vld1q_u8((const uint8_t *)(bias1 + 8));
    const int32x4_t v_scale = vdupq_n_s32(gdf_idx_scale);
    const int32x4_t v_half = vdupq_n_s32(gdf_shift_half);
    const int32x4_t v_idx_min = vdupq_n_s32(gdf_idx_min);
    const int32x4_t v_zero = vdupq_n_s32(0);
    const int32x4_t v_max_idx = vdupq_n_s32(gdf_frm_max - 1);
    const int32_t idx_off0 = gdf_idx_offset[0];
    const int32_t idx_off1 = gdf_idx_offset[1];

    for (int i = 0; i < blk_height; i += 2) {
      const int rows = AVMMIN(2, blk_height - i);
      const uint32_t *cls_row = gdf_cls_pnt + (i >> 1) * gdf_cls_stride;
      const uint16_t *lap_row[GDF_NET_INP_GRD_NUM];
      for (int g = 0; g < GDF_NET_INP_GRD_NUM; g++) {
        lap_row[g] = gdf_lap_pnt[g] + (i >> 1) * gdf_lap_stride;
      }

      for (int j = 0; j < blk_width; j += 8) {
        const uint32x4_t cls_words = vld1q_u32(cls_row + (j >> 1));
        const uint16x4_t cls_n = vmovn_u32(cls_words);
        const uint16x8_t cls_pairs =
            vcombine_u16(vzip1_u16(cls_n, cls_n), vzip2_u16(cls_n, cls_n));
        const uint8x8_t cls8 = vmovn_u16(cls_pairs);
        const uint16x4_t cls_eq = vceq_u16(cls_n, vdup_lane_u16(cls_n, 0));
        const int uniform_cls =
            vget_lane_u64(vreinterpret_u64_u16(cls_eq), 0) == ~UINT64_C(0);
        const int uni_cls = (int)vget_lane_u16(cls_n, 0);
        const uint8x8_t idx_lo = vshl_n_u8(cls8, 1);
        const uint8x8_t idx_hi = vadd_u8(idx_lo, vdup_n_u8(1));
        const uint8x16_t idx16 =
            vcombine_u8(vzip1_u8(idx_lo, idx_hi), vzip2_u8(idx_lo, idx_hi));
        const uint8x8_t cls2 = vshl_n_u8(cls8, 2);
        const uint8x16_t cls2_16 = vcombine_u8(cls2, cls2);
        const uint8x16_t cls_idx_lo =
            vaddq_u8(vqtbl1q_u8(cls2_16, v_expand_lo), v_byte_pat);
        const uint8x16_t cls_idx_hi =
            vaddq_u8(vqtbl1q_u8(cls2_16, v_expand_hi), v_byte_pat);

        int16x8_t grad0[GDF_NET_INP_GRD_NUM];
        int16x8_t grad1[GDF_NET_INP_GRD_NUM];
        for (int k = 0; k < GDF_NET_INP_GRD_NUM; k++) {
          const int kk = GDF_NET_INP_REC_NUM + k;
          const uint16x8_t lap = vld1q_u16(lap_row[k] + j);
          uint32x4_t lo = vshlq_u32(vmovl_u16(vget_low_u16(lap)), shift32);
          uint32x4_t hi = vshlq_u32(vmovl_high_u16(lap), shift32);
          lo = vshrq_n_u32(lo, GDF_TRAIN_GRD_SHIFT);
          hi = vshrq_n_u32(hi, GDF_TRAIN_GRD_SHIFT);
          const int16x8_t s16 = vreinterpretq_s16_u16(
              vcombine_u16(vmovn_u32(lo), vmovn_u32(hi)));
          const int16x8_t clip0_0 = gdf_pair_pick_s16(
              alpha0 + kk * GDF_TRAIN_CLS_NUM, idx16, uniform_cls, uni_cls);
          grad0[k] = vminq_s16(vmaxq_s16(s16, vnegq_s16(clip0_0)), clip0_0);
          const int16x8_t clip1_0 = gdf_pair_pick_s16(
              alpha1 + kk * GDF_TRAIN_CLS_NUM, idx16, uniform_cls, uni_cls);
          grad1[k] = vminq_s16(vmaxq_s16(s16, vnegq_s16(clip1_0)), clip1_0);
        }

        for (int r = 0; r < rows; ++r) {
          const int ii = i + r;
          const uint16_t *rec_row = rec_pnt + ii * rec_stride;
          int16_t *err_row0 = err_pnt0 + ii * err_stride;
          int16_t *err_row1 = err_pnt1 + ii * err_stride;
          const uint16x8_t rec_u16 = vld1q_u16(rec_row + j);
          const int16x8_t rec16 = vreinterpretq_s16_u16(rec_u16);

          int32x4_t a0_0_lo = vdupq_n_s32(0), a0_0_hi = vdupq_n_s32(0);
          int32x4_t a0_1_lo = vdupq_n_s32(0), a0_1_hi = vdupq_n_s32(0);
          int32x4_t a0_2_lo = vdupq_n_s32(0), a0_2_hi = vdupq_n_s32(0);
          int32x4_t a1_0_lo = vdupq_n_s32(0), a1_0_hi = vdupq_n_s32(0);
          int32x4_t a1_1_lo = vdupq_n_s32(0), a1_1_hi = vdupq_n_s32(0);
          int32x4_t a1_2_lo = vdupq_n_s32(0), a1_2_hi = vdupq_n_s32(0);

          for (int k = 0; k < GDF_OPTS_INP_TOT; k++) {
            int16x8_t inp0, inp1;
            if (k < GDF_NET_INP_REC_NUM) {
              const uint16_t *s_fwd =
                  rec_row + j +
                  (gdf_guided_sample_coordinates_fwd[k][0] * rec_stride) +
                  gdf_guided_sample_coordinates_fwd[k][1];
              const uint16_t *s_bwd =
                  rec_row + j +
                  (gdf_guided_sample_coordinates_bwd[k][0] * rec_stride) +
                  gdf_guided_sample_coordinates_bwd[k][1];
              int16x8_t df =
                  vshlq_s16(vsubq_s16(vreinterpretq_s16_u16(vld1q_u16(s_fwd)),
                                      rec16),
                            shift16);
              int16x8_t db =
                  vshlq_s16(vsubq_s16(vreinterpretq_s16_u16(vld1q_u16(s_bwd)),
                                      rec16),
                            shift16);

              const int16x8_t clip0_0 = gdf_pair_pick_s16(
                  alpha0 + k * GDF_TRAIN_CLS_NUM, idx16, uniform_cls, uni_cls);
              const int16x8_t df0 = vminq_s16(vmaxq_s16(df, vnegq_s16(clip0_0)),
                                              clip0_0);
              const int16x8_t db0 = vminq_s16(vmaxq_s16(db, vnegq_s16(clip0_0)),
                                              clip0_0);
              inp0 = vminq_s16(
                  vmaxq_s16(vaddq_s16(df0, db0), min_inp), max_inp);

              const int16x8_t clip1_0 = gdf_pair_pick_s16(
                  alpha1 + k * GDF_TRAIN_CLS_NUM, idx16, uniform_cls, uni_cls);
              const int16x8_t df1 = vminq_s16(vmaxq_s16(df, vnegq_s16(clip1_0)),
                                              clip1_0);
              const int16x8_t db1 = vminq_s16(vmaxq_s16(db, vnegq_s16(clip1_0)),
                                              clip1_0);
              inp1 = vminq_s16(
                  vmaxq_s16(vaddq_s16(df1, db1), min_inp), max_inp);
            } else {
              inp0 = grad0[k - GDF_NET_INP_REC_NUM];
              inp1 = grad1[k - GDF_NET_INP_REC_NUM];
            }

            {
              const int16x4_t in_lo = vget_low_s16(inp0);
              const int16_t *w0 = weight0 + k * GDF_TRAIN_CLS_NUM;
              const int16x8_t w0v = gdf_pair_pick_s16(w0, idx16, uniform_cls,
                                                      uni_cls);
              const int16x8_t w1v = gdf_pair_pick_s16(
                  w0 + GDF_OPTS_INP_TOT * GDF_TRAIN_CLS_NUM, idx16,
                  uniform_cls, uni_cls);
              const int16x8_t w2v = gdf_pair_pick_s16(
                  w0 + 2 * GDF_OPTS_INP_TOT * GDF_TRAIN_CLS_NUM, idx16,
                  uniform_cls, uni_cls);
              a0_0_lo = vmlal_s16(a0_0_lo, in_lo, vget_low_s16(w0v));
              a0_0_hi = vmlal_high_s16(a0_0_hi, inp0, w0v);
              a0_1_lo = vmlal_s16(a0_1_lo, in_lo, vget_low_s16(w1v));
              a0_1_hi = vmlal_high_s16(a0_1_hi, inp0, w1v);
              a0_2_lo = vmlal_s16(a0_2_lo, in_lo, vget_low_s16(w2v));
              a0_2_hi = vmlal_high_s16(a0_2_hi, inp0, w2v);
            }
            {
              const int16x4_t in_lo = vget_low_s16(inp1);
              const int16_t *w0 = weight1 + k * GDF_TRAIN_CLS_NUM;
              const int16x8_t w0v = gdf_pair_pick_s16(w0, idx16, uniform_cls,
                                                      uni_cls);
              const int16x8_t w1v = gdf_pair_pick_s16(
                  w0 + GDF_OPTS_INP_TOT * GDF_TRAIN_CLS_NUM, idx16,
                  uniform_cls, uni_cls);
              const int16x8_t w2v = gdf_pair_pick_s16(
                  w0 + 2 * GDF_OPTS_INP_TOT * GDF_TRAIN_CLS_NUM, idx16,
                  uniform_cls, uni_cls);
              a1_0_lo = vmlal_s16(a1_0_lo, in_lo, vget_low_s16(w0v));
              a1_0_hi = vmlal_high_s16(a1_0_hi, inp1, w0v);
              a1_1_lo = vmlal_s16(a1_1_lo, in_lo, vget_low_s16(w1v));
              a1_1_hi = vmlal_high_s16(a1_1_hi, inp1, w1v);
              a1_2_lo = vmlal_s16(a1_2_lo, in_lo, vget_low_s16(w2v));
              a1_2_hi = vmlal_high_s16(a1_2_hi, inp1, w2v);
            }
          }

          const int32x4_t tb0_lo = gdf_pair_combine_idx(
              gdf_pair_norm_clip_i32(
                  a0_0_lo, vreinterpretq_s32_u8(vqtbl1q_u8(bias0_v0, cls_idx_lo)),
                  v_scale, v_half, v_idx_min, v_zero, v_max_idx),
              gdf_pair_norm_clip_i32(
                  a0_1_lo, vreinterpretq_s32_u8(vqtbl1q_u8(bias0_v1, cls_idx_lo)),
                  v_scale, v_half, v_idx_min, v_zero, v_max_idx),
              gdf_pair_norm_clip_i32(
                  a0_2_lo, vreinterpretq_s32_u8(vqtbl1q_u8(bias0_v2, cls_idx_lo)),
                  v_scale, v_half, v_idx_min, v_zero, v_max_idx),
              idx_off0, idx_off1);
          const int32x4_t tb0_hi = gdf_pair_combine_idx(
              gdf_pair_norm_clip_i32(
                  a0_0_hi, vreinterpretq_s32_u8(vqtbl1q_u8(bias0_v0, cls_idx_hi)),
                  v_scale, v_half, v_idx_min, v_zero, v_max_idx),
              gdf_pair_norm_clip_i32(
                  a0_1_hi, vreinterpretq_s32_u8(vqtbl1q_u8(bias0_v1, cls_idx_hi)),
                  v_scale, v_half, v_idx_min, v_zero, v_max_idx),
              gdf_pair_norm_clip_i32(
                  a0_2_hi, vreinterpretq_s32_u8(vqtbl1q_u8(bias0_v2, cls_idx_hi)),
                  v_scale, v_half, v_idx_min, v_zero, v_max_idx),
              idx_off0, idx_off1);
          const int32x4_t tb1_lo = gdf_pair_combine_idx(
              gdf_pair_norm_clip_i32(
                  a1_0_lo, vreinterpretq_s32_u8(vqtbl1q_u8(bias1_v0, cls_idx_lo)),
                  v_scale, v_half, v_idx_min, v_zero, v_max_idx),
              gdf_pair_norm_clip_i32(
                  a1_1_lo, vreinterpretq_s32_u8(vqtbl1q_u8(bias1_v1, cls_idx_lo)),
                  v_scale, v_half, v_idx_min, v_zero, v_max_idx),
              gdf_pair_norm_clip_i32(
                  a1_2_lo, vreinterpretq_s32_u8(vqtbl1q_u8(bias1_v2, cls_idx_lo)),
                  v_scale, v_half, v_idx_min, v_zero, v_max_idx),
              idx_off0, idx_off1);
          const int32x4_t tb1_hi = gdf_pair_combine_idx(
              gdf_pair_norm_clip_i32(
                  a1_0_hi, vreinterpretq_s32_u8(vqtbl1q_u8(bias1_v0, cls_idx_hi)),
                  v_scale, v_half, v_idx_min, v_zero, v_max_idx),
              gdf_pair_norm_clip_i32(
                  a1_1_hi, vreinterpretq_s32_u8(vqtbl1q_u8(bias1_v1, cls_idx_hi)),
                  v_scale, v_half, v_idx_min, v_zero, v_max_idx),
              gdf_pair_norm_clip_i32(
                  a1_2_hi, vreinterpretq_s32_u8(vqtbl1q_u8(bias1_v2, cls_idx_hi)),
                  v_scale, v_half, v_idx_min, v_zero, v_max_idx),
              idx_off0, idx_off1);

          int32_t tb_idx0[8];
          int32_t tb_idx1[8];
          vst1q_s32(tb_idx0, tb0_lo);
          vst1q_s32(tb_idx0 + 4, tb0_hi);
          vst1q_s32(tb_idx1, tb1_lo);
          vst1q_s32(tb_idx1 + 4, tb1_hi);
          for (int t = 0; t < 8; t++) {
            err_row0[j + t] = (int16_t)gdftable0[tb_idx0[t]];
            err_row1[j + t] = (int16_t)gdftable1[tb_idx1[t]];
          }
        }
      }
    }
    return;
  }
#endif  // defined(__aarch64__)
  gdf_inference_unit(i_min, i_max, j_min, j_max, qp_idx0, rec_pnt, rec_stride,
                     gdf_lap_pnt, gdf_lap_stride, gdf_cls_pnt, gdf_cls_stride,
                     err_pnt0, err_stride, pxl_shift, ref_dst_idx);
  gdf_inference_unit(i_min, i_max, j_min, j_max, qp_idx1, rec_pnt, rec_stride,
                     gdf_lap_pnt, gdf_lap_stride, gdf_cls_pnt, gdf_cls_stride,
                     err_pnt1, err_stride, pxl_shift, ref_dst_idx);
}

static void gdf_eval_block(const GdfEvalCtx *ctx, const GdfBlockUnit *b) {
  AV2_COMMON *cm = ctx->cm;
  GdfInfo *gi = ctx->gi;
  const int block_size = ctx->block_size;
  const int unit_size = ctx->unit_size;
  const int num_tile_rows = ctx->num_tile_rows;
  const int blk_mult = ctx->blk_id_mult[b->blk_idx];
  const int unique_owner =
      b->blk_idx >= 0 && b->blk_idx < cm->gdf_info.gdf_block_num &&
      ctx->blk_desc_count != NULL &&
      ctx->blk_desc_count[b->blk_idx] == 1;
  int64_t local_rec = 0;
  int64_t local_flg[GDF_RDO_SCALE_NUM][GDF_RDO_QP_NUM] = { { 0 } };
  if (unique_owner) {
    local_rec = ctx->rec_pic_error[b->blk_idx];
    for (int s = 0; s < GDF_RDO_SCALE_NUM; s++) {
      for (int q = 0; q < GDF_RDO_QP_NUM; q++) {
        local_flg[s][q] = ctx->flg_pic_error[s][q][b->blk_idx];
      }
    }
  }
  const int blk_x0 = b->tile_left + b->x_pos;
  const int blk_x1 =
      b->tile_left + AVMMIN(b->x_pos + block_size, b->tile_width);
  const int win_x0 = blk_x0 - GDF_TEST_EXTRA_HOR_BORDER;
  for (int visit = 0; visit < b->num_visits; ++visit) {
    const int visit_y_pos = b->y_pos[visit];
    const int visit_stripe_base = b->stripe_base[visit];
    int blk_stripe = 0;
    for (int v_pos = visit_y_pos;
         v_pos < visit_y_pos + block_size && v_pos < b->tile_height;
         v_pos += unit_size) {
    const int stripe_i_min =
        AVMMAX(v_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + b->tile_top;
    const int stripe_i_max =
        AVMMIN(v_pos + unit_size,
               b->tile_height - GDF_TEST_FRAME_BOUNDARY_SIZE) +
        b->tile_top;
    int i_min = stripe_i_min;
    int i_max = stripe_i_max;

    int copy_above = 1, copy_below = 1;
    if (cm->seq_params.disable_loopfilters_across_tiles == 0) {
      if (v_pos == -GDF_TEST_STRIPE_OFF && b->tile_row != 0) copy_above = 0;
      if (v_pos + unit_size >= b->tile_height &&
          b->tile_row != num_tile_rows - 1)
        copy_below = 0;
    }
    gdf_stage_guided_window(cm, gi, stripe_i_min, stripe_i_max, blk_x0,
                            blk_x1, visit_stripe_base + blk_stripe, copy_above,
                            copy_below);
    const int win_y0 = stripe_i_min - GDF_TEST_EXTRA_VER_BORDER;
    const int stripe_full =
        stripe_i_min == v_pos + b->tile_top &&
        stripe_i_max == v_pos + unit_size + b->tile_top &&
        stripe_i_max > stripe_i_min && ((stripe_i_min & 1) == 0) &&
        ((stripe_i_max & 1) == 0);
    for (int u_pos = b->x_pos;
         u_pos < b->x_pos + block_size && u_pos < b->tile_width;
         u_pos += unit_size) {
      int j_min = AVMMAX(u_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + b->tile_left;
      int j_max = AVMMIN(u_pos + unit_size,
                         b->tile_width - GDF_TEST_FRAME_BOUNDARY_SIZE) +
                  b->tile_left;
      const int unit_full =
          stripe_full && j_min == u_pos + b->tile_left &&
          j_max == u_pos + unit_size + b->tile_left && j_max > j_min &&
          ((j_min & 1) == 0) && ((j_max & 1) == 0);
      if (!bru_is_sb_active(cm, j_min >> MI_SIZE_LOG2, i_min >> MI_SIZE_LOG2)) {
        continue;
      }
      int tile_boundary_left = cm->seq_params.disable_loopfilters_across_tiles
                                   ? (j_min == b->tile_left)
                                   : (j_min == 0);
      int tile_boundary_right = cm->seq_params.disable_loopfilters_across_tiles
                                    ? (j_max == b->tile_right)
                                    : (j_max == cm->cur_frame->buf.y_width);
      if (!unit_full || tile_boundary_left || tile_boundary_right) {
        gdf_patch_guided_window(gi, win_x0, win_y0, i_min, i_max, j_min, j_max,
                                tile_boundary_left, tile_boundary_right);
      }
      int use_gdf_local =
          unit_full ? 1
                    : gdf_block_adjust_and_validate(&i_min, &i_max, &j_min,
                                                    &j_max);
      const uint16_t *win = gi->win_ptr;
      const int ws = gi->win_stride;
      if (use_gdf_local) {
        gdf_set_lap_and_cls_unit(
            i_min, i_max, j_min, j_max,
            win + (i_min - 1 - win_y0) * ws + (j_min - 1 - win_x0), ws,
            ctx->bit_depth, gi->lap_ptr, gi->lap_stride, gi->cls_ptr,
            gi->cls_stride);
      }
      if (use_gdf_local) {
        const uint16_t *win_inf =
            win + (i_min - win_y0) * ws + (j_min - win_x0);
        for (int qp_pair = 0; qp_pair < GDF_RDO_QP_NUM; qp_pair += 2) {
          const int qp0 = qp_pair;
          const int qp1 = qp_pair + 1;
          gdf_inference_pair_unit(
              i_min, i_max, j_min, j_max, qp0 + ctx->qp_idx_base,
              qp1 + ctx->qp_idx_base, win_inf, ws, gi->lap_ptr,
              gi->lap_stride, gi->cls_ptr, gi->cls_stride, gi->err_ptr,
              ctx->err_pic_alt, gi->err_stride, ctx->pxl_shift,
              ctx->ref_dst_idx);
          int64_t *flg_ptrs0[GDF_RDO_SCALE_NUM];
          int64_t *flg_ptrs1[GDF_RDO_SCALE_NUM];
          for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM;
               scale_idx++) {
            flg_ptrs0[scale_idx] =
                unique_owner ? &local_flg[scale_idx][qp0]
                             : &ctx->flg_pic_error[scale_idx][qp0][b->blk_idx];
            flg_ptrs1[scale_idx] =
                unique_owner ? &local_flg[scale_idx][qp1]
                             : &ctx->flg_pic_error[scale_idx][qp1][b->blk_idx];
          }
          gdf_score_unit_pair_local(
              ctx->rec_pnt, ctx->org_pnt, ctx->rec_stride, ctx->org_stride,
              gi->err_ptr, ctx->err_pic_alt, gi->err_stride, i_min, i_max,
              j_min, j_max, ctx->pxl_max, ctx->err_shift,
              ctx->err_shift_half_pow2,
              unique_owner ? &local_rec : &ctx->rec_pic_error[b->blk_idx],
              flg_ptrs0, flg_ptrs1, qp0, qp1, ctx->total_flg, blk_mult);
        }
      } else {
        for (int qp_idx = 0; qp_idx < GDF_RDO_QP_NUM; qp_idx++) {
            int64_t old_flg[GDF_RDO_SCALE_NUM];
            for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM;
                 scale_idx++) {
              old_flg[scale_idx] =
                  unique_owner
                      ? local_flg[scale_idx][qp_idx]
                      : ctx->flg_pic_error[scale_idx][qp_idx][b->blk_idx];
            }
            for (int i = i_min; i < i_max; i++) {
              for (int j = j_min; j < j_max; j++) {
                int rec_loc = i * ctx->rec_stride + j;
                int org_loc = i * ctx->org_stride + j;

                if (qp_idx == 0) {
                  int64_t tmp_err =
                      ctx->rec_pnt[rec_loc] - ctx->org_pnt[org_loc];
                  if (unique_owner) {
                    local_rec += tmp_err * tmp_err;
                  } else {
                    ctx->rec_pic_error[b->blk_idx] += tmp_err * tmp_err;
                  }
                }

                for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM;
                     scale_idx++) {
                  if (unique_owner) {
                    local_flg[scale_idx][qp_idx] += local_rec;
                  } else {
                    ctx->flg_pic_error[scale_idx][qp_idx][b->blk_idx] +=
                        ctx->rec_pic_error[b->blk_idx];
                  }
                }
              }
            }
            if (blk_mult != 0) {
              for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM;
                   scale_idx++) {
                const int64_t cur_flg =
                    unique_owner
                        ? local_flg[scale_idx][qp_idx]
                        : ctx->flg_pic_error[scale_idx][qp_idx][b->blk_idx];
                ctx->total_flg[scale_idx * GDF_RDO_QP_NUM + qp_idx] +=
                    (int64_t)blk_mult * (cur_flg - old_flg[scale_idx]);
              }
            }
        
        }
      }
    }
    blk_stripe++;
    }
  }
  if (unique_owner) {
    ctx->rec_pic_error[b->blk_idx] = local_rec;
    for (int s = 0; s < GDF_RDO_SCALE_NUM; s++) {
      for (int q = 0; q < GDF_RDO_QP_NUM; q++) {
        ctx->flg_pic_error[s][q][b->blk_idx] = local_flg[s][q];
      }
    }
  }
}

// Returns 1 when every unit processed by this block takes the full-unit paired
// scoring path and lies strictly inside tile/frame boundaries, so the block can
// be split into independent visit/unit-row tasks with additive error partials.
static int gdf_block_splittable(const GdfEvalCtx *ctx, const GdfBlockUnit *b) {
  AV2_COMMON *cm = ctx->cm;
  const int block_size = ctx->block_size;
  const int unit_size = ctx->unit_size;
  const int num_tile_rows = ctx->num_tile_rows;
  const int blk_x0 = b->tile_left + b->x_pos;
  const int blk_x1 =
      b->tile_left + AVMMIN(b->x_pos + block_size, b->tile_width);
  (void)blk_x0;
  (void)blk_x1;
  for (int visit = 0; visit < b->num_visits; ++visit) {
    const int visit_y_pos = b->y_pos[visit];
    for (int v_pos = visit_y_pos;
         v_pos < visit_y_pos + block_size && v_pos < b->tile_height;
         v_pos += unit_size) {
      const int stripe_i_min =
          AVMMAX(v_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + b->tile_top;
      const int stripe_i_max =
          AVMMIN(v_pos + unit_size,
                 b->tile_height - GDF_TEST_FRAME_BOUNDARY_SIZE) +
          b->tile_top;
      const int stripe_full =
          stripe_i_min == v_pos + b->tile_top &&
          stripe_i_max == v_pos + unit_size + b->tile_top &&
          stripe_i_max > stripe_i_min && ((stripe_i_min & 1) == 0) &&
          ((stripe_i_max & 1) == 0);
      if (!stripe_full) return 0;
      (void)num_tile_rows;
      for (int u_pos = b->x_pos;
           u_pos < b->x_pos + block_size && u_pos < b->tile_width;
           u_pos += unit_size) {
        int j_min = AVMMAX(u_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + b->tile_left;
        int j_max = AVMMIN(u_pos + unit_size,
                           b->tile_width - GDF_TEST_FRAME_BOUNDARY_SIZE) +
                    b->tile_left;
        const int unit_full =
            stripe_full && j_min == u_pos + b->tile_left &&
            j_max == u_pos + unit_size + b->tile_left && j_max > j_min &&
            ((j_min & 1) == 0) && ((j_max & 1) == 0);
        if (!unit_full) return 0;
        const int tile_boundary_left =
            cm->seq_params.disable_loopfilters_across_tiles
                ? (j_min == b->tile_left)
                : (j_min == 0);
        const int tile_boundary_right =
            cm->seq_params.disable_loopfilters_across_tiles
                ? (j_max == b->tile_right)
                : (j_max == cm->cur_frame->buf.y_width);
        if (tile_boundary_left || tile_boundary_right) return 0;
      }
    }
  }
  return 1;
}

static void gdf_eval_split_task(const GdfEvalCtx *ctx,
                                const GdfEvalTask *task) {
  AV2_COMMON *cm = ctx->cm;
  GdfInfo *gi = ctx->gi;
  const GdfBlockUnit *b = task->b;
  const int unit_size = ctx->unit_size;
  const int visit = task->visit;
  const int v_pos = task->v_pos;
  GdfTaskResult *partial = &ctx->task_results[task->task_index];
  memset(partial, 0, sizeof(*partial));
  const int blk_mult =
      (b->blk_idx >= 0 && b->blk_idx < cm->gdf_info.gdf_block_num)
          ? ctx->blk_id_mult[b->blk_idx]
          : 0;
  const int blk_x0 = b->tile_left + b->x_pos;
  const int blk_x1 =
      b->tile_left + AVMMIN(b->x_pos + ctx->block_size, b->tile_width);
  const int win_x0 = blk_x0 - GDF_TEST_EXTRA_HOR_BORDER;
  const int visit_y_pos = b->y_pos[visit];
  const int visit_stripe_base = b->stripe_base[visit];
  const int blk_stripe = (v_pos - visit_y_pos) / unit_size;
  const int stripe_i_min =
      AVMMAX(v_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + b->tile_top;
  const int stripe_i_max =
      AVMMIN(v_pos + unit_size, b->tile_height - GDF_TEST_FRAME_BOUNDARY_SIZE) +
      b->tile_top;
  int copy_above = 1, copy_below = 1;
  if (cm->seq_params.disable_loopfilters_across_tiles == 0) {
    if (v_pos == -GDF_TEST_STRIPE_OFF && b->tile_row != 0) copy_above = 0;
    if (v_pos + unit_size >= b->tile_height &&
        b->tile_row != ctx->num_tile_rows - 1)
      copy_below = 0;
  }
  gdf_stage_guided_window(cm, gi, stripe_i_min, stripe_i_max, blk_x0, blk_x1,
                          visit_stripe_base + blk_stripe, copy_above,
                          copy_below);
  const int win_y0 = stripe_i_min - GDF_TEST_EXTRA_VER_BORDER;
  const int i_min = stripe_i_min;
  const int i_max = stripe_i_max;
  int64_t total_partial[GDF_RDO_SCALE_NUM][GDF_RDO_QP_NUM] = { { 0 } };
  for (int u_pos = b->x_pos;
       u_pos < b->x_pos + ctx->block_size && u_pos < b->tile_width;
       u_pos += unit_size) {
    int j_min = AVMMAX(u_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + b->tile_left;
    int j_max = AVMMIN(u_pos + unit_size,
                       b->tile_width - GDF_TEST_FRAME_BOUNDARY_SIZE) +
                b->tile_left;
    if (!bru_is_sb_active(cm, j_min >> MI_SIZE_LOG2, i_min >> MI_SIZE_LOG2)) {
      continue;
    }
    const uint16_t *win = gi->win_ptr;
    const int ws = gi->win_stride;
    gdf_set_lap_and_cls_unit(
        i_min, i_max, j_min, j_max,
        win + (i_min - 1 - win_y0) * ws + (j_min - 1 - win_x0), ws,
        ctx->bit_depth, gi->lap_ptr, gi->lap_stride, gi->cls_ptr,
        gi->cls_stride);
    const uint16_t *win_inf = win + (i_min - win_y0) * ws + (j_min - win_x0);
    for (int qp_pair = 0; qp_pair < GDF_RDO_QP_NUM; qp_pair += 2) {
      const int qp0 = qp_pair;
      const int qp1 = qp_pair + 1;
      gdf_inference_pair_unit(
          i_min, i_max, j_min, j_max, qp0 + ctx->qp_idx_base,
          qp1 + ctx->qp_idx_base, win_inf, ws, gi->lap_ptr, gi->lap_stride,
          gi->cls_ptr, gi->cls_stride, gi->err_ptr, ctx->err_pic_alt,
          gi->err_stride, ctx->pxl_shift, ctx->ref_dst_idx);
      int64_t *flg_ptrs0[GDF_RDO_SCALE_NUM];
      int64_t *flg_ptrs1[GDF_RDO_SCALE_NUM];
      for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM; scale_idx++) {
        flg_ptrs0[scale_idx] = &partial->flg[scale_idx][qp0];
        flg_ptrs1[scale_idx] = &partial->flg[scale_idx][qp1];
      }
      gdf_score_unit_pair_local(
          ctx->rec_pnt, ctx->org_pnt, ctx->rec_stride, ctx->org_stride,
          gi->err_ptr, ctx->err_pic_alt, gi->err_stride, i_min, i_max, j_min,
          j_max, ctx->pxl_max, ctx->err_shift, ctx->err_shift_half_pow2,
          &partial->rec, flg_ptrs0, flg_ptrs1, qp0, qp1, &total_partial[0][0],
          blk_mult);
    }
  }
  for (int s = 0; s < GDF_RDO_SCALE_NUM; ++s) {
    for (int q = 0; q < GDF_RDO_QP_NUM; ++q) {
      ctx->total_flg[s * GDF_RDO_QP_NUM + q] += total_partial[s][q];
    }
  }
}

static int gdf_eval_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  gdf_lfmt_qos();
  GdfEvalCtx *ctx = (GdfEvalCtx *)arg1;
  memset(ctx->err_pic_alt, 0, ctx->err_alt_elems * sizeof(int16_t));
  const int num_tasks = ctx->num_tasks;
  const int active = ctx->nthreads;
  const GdfEvalTask *const tasks = ctx->tasks;
  for (;;) {
    int begin = __atomic_load_n(ctx->next_block, __ATOMIC_RELAXED);
    if (begin >= num_tasks) return 1;
    int end;
    const int remaining = num_tasks - begin;
    if (remaining <= 2 * active) {
      end = begin + 1;
    } else {
      const int chunk = (remaining + 3 * active - 1) / (3 * active);
      end = begin + (chunk > 1 ? chunk : 1);
      if (end > num_tasks) end = num_tasks;
    }
    if (!__atomic_compare_exchange_n(ctx->next_block, &begin, end, 0,
                                     __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
      continue;
    }
    for (int i = begin; i < end; ++i) {
      const GdfEvalTask *task = &tasks[i];
      if (task->split) {
        gdf_eval_split_task(ctx, task);
      } else {
        gdf_eval_block(ctx, task->b);
      }
    }
  }
  return 1;
}

static void gdf_worker_info_init(GdfInfo *gi, const AV2_COMMON *cm) {
  gi->gdf_unit_size = cm->gdf_info.gdf_unit_size;
  gi->err_height = cm->gdf_info.err_height;
  gi->lap_stride = cm->gdf_info.lap_stride;
  gi->cls_stride = cm->gdf_info.cls_stride;
  gi->err_stride = cm->gdf_info.err_stride;
  gi->gdf_block_num = cm->gdf_info.gdf_block_num;
  gi->inp_stride = cm->gdf_info.inp_stride;
  alloc_gdf_buffers(gi, cm->cur_frame->buf.y_width);
}

typedef struct {
  int block_idx;
  int64_t work;
} GdfBlockRank;

static int64_t gdf_block_work(const AV2_COMMON *cm, const GdfBlockUnit *b) {
  const int block_size = cm->gdf_info.gdf_block_size;
  const int unit_size = cm->gdf_info.gdf_unit_size;
  const int x_end = AVMMIN(b->x_pos + block_size, b->tile_width);
  const int clipped_w = x_end - b->x_pos;
  if (clipped_w <= 0) return 0;
  int64_t work = 0;
  for (int visit = 0; visit < b->num_visits; ++visit) {
    const int y_pos = b->y_pos[visit];
    const int y_end = AVMMIN(y_pos + block_size, b->tile_height);
    for (int v_pos = y_pos; v_pos < y_end; v_pos += unit_size) {
      const int stripe_i_min =
          AVMMAX(v_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + b->tile_top;
      const int stripe_i_max =
          AVMMIN(v_pos + unit_size,
                 b->tile_height - GDF_TEST_FRAME_BOUNDARY_SIZE) +
          b->tile_top;
      const int stripe_h = stripe_i_max - stripe_i_min;
      if (stripe_h <= 0) continue;
      work += (int64_t)(stripe_h + 2 * GDF_TEST_EXTRA_VER_BORDER) *
              (clipped_w + 2 * GDF_TEST_EXTRA_HOR_BORDER);
    }
  }
  return work > 0 ? work : 1;
}

static int gdf_eval_task_cmp(const void *pa, const void *pb) {
  const GdfEvalTask *a = (const GdfEvalTask *)pa;
  const GdfEvalTask *b = (const GdfEvalTask *)pb;
  if (a->work != b->work) return a->work < b->work ? 1 : -1;
  if (a->order != b->order) return a->order < b->order ? -1 : 1;
  return 0;
}

static int gdf_block_rank_cmp(const void *pa, const void *pb) {
  const GdfBlockRank *a = (const GdfBlockRank *)pa;
  const GdfBlockRank *b = (const GdfBlockRank *)pb;
  if (a->work < b->work) return 1;
  if (a->work > b->work) return -1;
  if (a->block_idx < b->block_idx) return -1;
  if (a->block_idx > b->block_idx) return 1;
  return 0;
}

typedef struct GdfRosterJob {
  const AV2_COMMON *cm;
  int sb_size;
  int rec_height;
  int rec_width;
  int cap;
  int num_sb_rows;
  int bands;
  int *band_ids;
  int *counts;
  int *overflows;
  int next_band;
} GdfRosterJob;

static int gdf_roster_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  gdf_lfmt_qos();
  GdfRosterJob *const job = (GdfRosterJob *)arg1;
  const AV2_COMMON *const cm = job->cm;
  const int sb_size = job->sb_size;
  const int rec_height = job->rec_height;
  const int rec_width = job->rec_width;
  const int cap = job->cap;
  for (;;) {
    const int b = __atomic_fetch_add(&job->next_band, 1, __ATOMIC_RELAXED);
    if (b >= job->bands) break;
    const int row_start = (b * job->num_sb_rows) / job->bands;
    const int row_end = ((b + 1) * job->num_sb_rows) / job->bands;
    int *const ids = job->band_ids + (size_t)b * cap;
    int count = 0;
    int overflow = 0;
    for (int sb_row = row_start; sb_row < row_end; ++sb_row) {
      const int y_pos = sb_row * sb_size;
      const int y_end = AVMMIN(y_pos + sb_size, rec_height);
      for (int x_pos = 0; x_pos < rec_width; x_pos += sb_size) {
        const int x_end = AVMMIN(x_pos + sb_size, rec_width);
        for (int v_pos = y_pos; v_pos < y_end; v_pos += 4) {
          for (int u_pos = x_pos; u_pos < x_end; u_pos += 4) {
            const int this_blk_idx = gdf_get_block_idx(cm, v_pos, u_pos);
            if (this_blk_idx >= 0) {
              if (count < cap) {
                ids[count] = this_blk_idx;
              } else {
                overflow = 1;
              }
              count++;
            }
          }
        }
      }
    }
    job->counts[b] = count;
    job->overflows[b] = overflow;
  }
  return 1;
}

static int gdf_build_roster_lfmt(AV2_COMP *cpi, AV2_COMMON *cm,
                                 int *block_ids, int lfmt_threads,
                                 int *out_count) {
  const int sb_size = cm->mib_size << MI_SIZE_LOG2;
  const int rec_height = cm->cur_frame->buf.y_height;
  const int rec_width = cm->cur_frame->buf.y_width;
  const int num_sb_rows = (rec_height + sb_size - 1) / sb_size;
  const int bands = AVMMIN(lfmt_threads, num_sb_rows);
  const int cap = cm->gdf_info.gdf_block_num;
  if (bands < 2 || cap <= 0) return 0;
  AVxWorker *const workers = av2_lfmt_pool_get(cpi, bands);
  if (workers == NULL) return 0;
  int *band_ids =
      (int *)avm_malloc((size_t)bands * (size_t)cap * sizeof(*band_ids));
  int *counts = (int *)avm_calloc((size_t)bands, sizeof(*counts));
  int *overflows = (int *)avm_calloc((size_t)bands, sizeof(*overflows));
  if (band_ids == NULL || counts == NULL || overflows == NULL) {
    avm_free(band_ids);
    avm_free(counts);
    avm_free(overflows);
    av2_lfmt_team_end();
    return 0;
  }
  const int active = AVMMIN(bands, av2_lfmt_team_width());
  GdfRosterJob job;
  memset(&job, 0, sizeof(job));
  job.cm = cm;
  job.sb_size = sb_size;
  job.rec_height = rec_height;
  job.rec_width = rec_width;
  job.cap = cap;
  job.num_sb_rows = num_sb_rows;
  job.bands = bands;
  job.band_ids = band_ids;
  job.counts = counts;
  job.overflows = overflows;
  job.next_band = 0;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 1; i < active; ++i) {
    AVxWorker *const worker = &workers[i - 1];
    worker->hook = gdf_roster_worker_hook;
    worker->data1 = &job;
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  gdf_roster_worker_hook(&job, NULL);
  for (int i = 1; i < active; ++i) {
    if (!winterface->sync(&workers[i - 1])) {
      assert(0 && "AV2_LFMT GDF roster worker failed");
    }
  }
  int total = 0;
  int ok = 1;
  for (int b = 0; b < bands; ++b) {
    if (overflows[b]) ok = 0;
    total += counts[b];
  }
  if (total > cap) ok = 0;
  if (ok) {
    int off = 0;
    for (int b = 0; b < bands; ++b) {
      const int n = counts[b];
      if (n > 0) {
        memcpy(block_ids + off, band_ids + (size_t)b * cap,
               (size_t)n * sizeof(*block_ids));
      }
      off += n;
    }
    *out_count = total;
  }
  avm_free(overflows);
  avm_free(counts);
  avm_free(band_ids);
  return ok;
}

static AVM_INLINE double gdf_slice_cost(const int64_t rdmult_frame,
                                        const int64_t rdmult_block,
                                        const int header_rate,
                                        const int blocks_rate,
                                        const int64_t slice_error,
                                        const int bit_depth) {
  if (rdmult_frame == rdmult_block) {
    return RDCOST_DBL_WITH_NATIVE_BD_DIST(
        rdmult_frame, (double)(header_rate + blocks_rate) / 16, slice_error,
        bit_depth);
  }
  return RDCOST_DBL_WITH_NATIVE_BD_DIST(rdmult_frame,
                                        (double)header_rate / 16, slice_error,
                                        bit_depth) +
         RDCOST_DBL_WITH_NATIVE_BD_DIST(rdmult_block,
                                        (double)blocks_rate / 16, 0, bit_depth);
}

typedef struct {
  const AV2_COMMON *cm;
  const int *block_ids;
  const int64_t *rec_pic_error;
  int64_t *(*flg_pic_error)[GDF_RDO_QP_NUM];
  const int *bru_skip_blk;
  int64_t rdmult_frame;
  int64_t rdmult_block;
  int qp_idx_start;
  int bit_depth;
  double bound;
  int block_flags_stride;
  int *trial_flags;
  double *trial_cost;
  int *trial_abandoned;
  int *next_trial;
  int num_trials;
} GdfMode2Ctx;

static void gdf_run_mode2_trial(const GdfMode2Ctx *ctx, const int trial,
                                int *block_flags) {
  const AV2_COMMON *cm = ctx->cm;
  const int qp_count = GDF_RDO_QP_NUM - ctx->qp_idx_start;
  const int scale_idx = trial / qp_count;
  const int qp_idx = ctx->qp_idx_start + (trial % qp_count);
  const int header_rate = (1 + 1 + GDF_RDO_QP_NUM_LOG2 +
                           GDF_RDO_SCALE_NUM_LOG2)
                          << AV2_PROB_COST_SHIFT;
  int blocks_rate = 0;
  int64_t slice_error = 0;
  avm_cdf_prob gdf_cdf[CDF_SIZE(2)];
  av2_copy(gdf_cdf, cm->fc->gdf_cdf);
  int abandoned = 0;
  for (int ci = 0; ci < cm->gdf_info.gdf_block_num; ci++) {
    const int blk_idx = ctx->block_ids[ci];
    double best_block_cost = DBL_MAX;
    int best_block_rate = 0;
    int64_t best_block_error = 0;
    int cost_from_cdf[2];
    av2_cost_tokens_from_cdf(cost_from_cdf, gdf_cdf, 2, NULL);
    for (int block_flag = 0; block_flag < 2 - ctx->bru_skip_blk[blk_idx];
         block_flag++) {
      const int block_rate = cost_from_cdf[block_flag];
      const int64_t block_error =
          (block_flag == 0)
              ? ctx->rec_pic_error[blk_idx]
              : ctx->flg_pic_error[scale_idx][qp_idx][blk_idx];
      const double block_cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
          ctx->rdmult_block, (double)block_rate / 16, block_error,
          ctx->bit_depth);
      if (block_cost < best_block_cost) {
        block_flags[blk_idx] = block_flag;
        best_block_rate = block_rate;
        best_block_error = block_error;
        best_block_cost = block_cost;
      }
    }
    blocks_rate += best_block_rate;
    slice_error += best_block_error;
    update_cdf(gdf_cdf, block_flags[blk_idx], 2);
    if (((ci + 1) & 7) == 0 && ci + 1 < cm->gdf_info.gdf_block_num) {
      const double partial_cost =
          gdf_slice_cost(ctx->rdmult_frame, ctx->rdmult_block, header_rate,
                         blocks_rate, slice_error, ctx->bit_depth);
      if (partial_cost >= ctx->bound) {
        abandoned = 1;
        break;
      }
    }
  }
  if (abandoned) {
    ctx->trial_abandoned[trial] = 1;
    ctx->trial_cost[trial] = 0.0;
  } else {
    ctx->trial_abandoned[trial] = 0;
    ctx->trial_cost[trial] =
        gdf_slice_cost(ctx->rdmult_frame, ctx->rdmult_block, header_rate,
                       blocks_rate, slice_error, ctx->bit_depth);
  }
}

static int gdf_mode2_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  gdf_lfmt_qos();
  GdfMode2Ctx *ctx = (GdfMode2Ctx *)arg1;
  for (;;) {
    int trial = __atomic_load_n(ctx->next_trial, __ATOMIC_RELAXED);
    for (;;) {
      if (trial >= ctx->num_trials) return 1;
      const int next = trial + 1;
      if (__atomic_compare_exchange_n(ctx->next_trial, &trial, next, 0,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        gdf_run_mode2_trial(
            ctx, trial,
            ctx->trial_flags + (size_t)trial * ctx->block_flags_stride);
        break;
      }
    }
  }
  return 1;
}

/*!\brief Per-block errors gathered by the GDF search.
 */
typedef struct {
  /*!\brief Error of the unfiltered reconstruction */
  int64_t *rec_pic_error;
  /*!\brief Error after filtering with each scale and QP */
  int64_t *flg_pic_error[GDF_RDO_SCALE_NUM][GDF_RDO_QP_NUM];
} GdfSearchErrors;

// QP-model candidates below the returned index are not searched.
static int gdf_search_qp_idx_start(const AV2_COMP *cpi) {
  static const int kGdfQpIdxStart[3] = { 0, GDF_RDO_QP_NUM - 2,
                                         GDF_RDO_QP_NUM - 1 };
  return kGdfQpIdxStart[cpi->sf.lpf_sf.gdf_prune_qp_cands];
}

// Runs the GDF search on the blocks of one job and adds up their errors.
static void gdf_search_job(const AV2_COMP *cpi, GdfStripeBuf *sb,
                           const GdfBlockRow *rows, const GdfJob *job,
                           GdfSearchErrors *errors) {
  const AV2_COMMON *const cm = &cpi->common;
  const GdfInfo *gi = &cm->gdf_info;
  const uint16_t *org_pnt = cpi->source->y_buffer;
  const int org_stride = cpi->source->y_stride;

  const uint16_t *rec_pnt = cm->cur_frame->buf.buffers[AVM_PLANE_Y];
  const int rec_stride = cm->cur_frame->buf.y_stride;

  const int bit_depth = cm->seq_params.bit_depth;
  const int pxl_max = (1 << cm->cur_frame->buf.bit_depth) - 1;
  const int pxl_shift = GDF_TEST_INP_PREC -
                        AVMMIN(cm->cur_frame->buf.bit_depth, GDF_TEST_INP_PREC);
  const int err_shift =
      GDF_RDO_SCALE_NUM_LOG2 + GDF_TEST_INP_PREC - cm->cur_frame->buf.bit_depth;

  const int ref_dst_idx = gdf_get_ref_dst_idx(cm);
  const int qp_idx_base = gdf_get_qp_idx_base(cm);
  const int qp_idx_start = gdf_search_qp_idx_start(cpi);
  int64_t *const rec_pic_error = errors->rec_pic_error;

  const int num_tile_rows = cm->tiles.rows;
  int job_j_min, job_j_max;
  gdf_get_job_cols(cm, job, &job_j_min, &job_j_max);
  for (int r = job->row0; r < job->row0 + job->num_rows; ++r) {
    const GdfBlockRow *row = &rows[r];
    const int tile_row = row->tile_row;
    TileInfo tile_info;
    av2_tile_init(&tile_info, cm, tile_row, 0);
    const AV2PixelRect row_rect = av2_get_tile_rect(&tile_info, cm, 0);
    const int tile_height = row_rect.bottom - row_rect.top;
    int blk_stripe = 0;
    for (int v_pos = row->y_pos;
         v_pos < row->y_pos + gi->gdf_block_size && v_pos < tile_height;
         v_pos += gi->gdf_unit_size, blk_stripe++) {
      const int stripe_i_min =
          AVMMAX(v_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + row_rect.top;
      const int stripe_i_max =
          AVMMIN(v_pos + gi->gdf_unit_size,
                 tile_height - GDF_TEST_FRAME_BOUNDARY_SIZE) +
          row_rect.top;

      int copy_above = 1, copy_below = 1;
      if (cm->seq_params.disable_loopfilters_across_tiles == 0) {
        // tile top but not picture top
        if (v_pos == -GDF_TEST_STRIPE_OFF && tile_row != 0) copy_above = 0;
        // tile bottom but not picture bottom
        if (v_pos + gi->gdf_unit_size >= tile_height &&
            tile_row != num_tile_rows - 1)
          copy_below = 0;
      }
      gdf_load_stripe(cm, sb, stripe_i_min, stripe_i_max, job_j_min, job_j_max,
                      row->frame_stripe0 + blk_stripe, copy_above, copy_below);
      for (int blk = job->blk0; blk < job->blk1; ++blk) {
        const int blk_idx = row->blk_idx0 + blk;
        int tile_col, x_pos;
        gdf_get_block_col(cm, blk, &tile_col, &x_pos);
        av2_tile_init(&tile_info, cm, tile_row, tile_col);
        const AV2PixelRect tile_rect = av2_get_tile_rect(&tile_info, cm, 0);
        const int tile_width = tile_rect.right - tile_rect.left;
        // skip inactive FU
        if (gdf_search_fu_skipped(cm, &tile_rect, x_pos, row->y_pos)) continue;
        for (int u_pos = x_pos;
             u_pos < x_pos + gi->gdf_block_size && u_pos < tile_width;
             u_pos += gi->gdf_unit_size) {
          int i_min = stripe_i_min;
          int i_max = stripe_i_max;
          int j_min =
              AVMMAX(u_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + tile_rect.left;
          int j_max = AVMMIN(u_pos + gi->gdf_unit_size,
                             tile_width - GDF_TEST_FRAME_BOUNDARY_SIZE) +
                      tile_rect.left;
          // skip optimize on not active SB
          // only matter if SB < 128
          if (!bru_is_sb_active(cm, j_min >> MI_SIZE_LOG2,
                                i_min >> MI_SIZE_LOG2)) {
            continue;
          }
          int tile_boundary_left =
              cm->seq_params.disable_loopfilters_across_tiles
                  ? (j_min == tile_rect.left)
                  : (j_min == 0);
          int tile_boundary_right =
              cm->seq_params.disable_loopfilters_across_tiles
                  ? (j_max == tile_rect.right)
                  : (j_max == cm->cur_frame->buf.y_width);

          gdf_setup_processing_stripe_leftright_boundary(
              gi, sb, i_min, i_max, j_min, j_max, tile_boundary_left,
              tile_boundary_right);
          int use_gdf_local =
              gdf_block_adjust_and_validate(&i_min, &i_max, &j_min, &j_max);
          if (use_gdf_local) {
            gdf_set_lap_and_cls_unit(
                i_min, i_max, j_min, j_max,
                gdf_stripe_ptr(gi, sb, i_min - 1, j_min - 1), gi->inp_stride,
                bit_depth, sb->lap_ptr, gi->lap_stride, sb->cls_ptr,
                gi->cls_stride);

            const int blk_h = i_max - i_min;
            const int blk_w = j_max - j_min;
            const uint16_t *rec_unit = rec_pnt + i_min * rec_stride + j_min;
            const uint16_t *org_unit = org_pnt + i_min * org_stride + j_min;

            for (int qp_idx = qp_idx_start; qp_idx < GDF_RDO_QP_NUM; qp_idx++) {
              gdf_inference_unit(
                  i_min, i_max, j_min, j_max, qp_idx + qp_idx_base,
                  gdf_stripe_ptr(gi, sb, i_min, j_min), gi->inp_stride,
                  sb->lap_ptr, gi->lap_stride, sb->cls_ptr, gi->cls_stride,
                  sb->err_ptr, gi->err_stride, pxl_shift, ref_dst_idx);
              int64_t scale_sse[GDF_RDO_SCALE_NUM];
              gdf_compensation_sse_unit(
                  rec_unit, rec_stride, org_unit, org_stride, sb->err_ptr,
                  gi->err_stride, err_shift, pxl_max, blk_h, blk_w, scale_sse,
                  qp_idx == qp_idx_start ? &rec_pic_error[blk_idx] : NULL);
              for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM;
                   scale_idx++) {
                errors->flg_pic_error[scale_idx][qp_idx][blk_idx] +=
                    scale_sse[scale_idx];
              }
            }
          }
          gdf_restore_processing_stripe_leftright_boundary(
              gi, sb, i_min, i_max, j_min, j_max, tile_boundary_left,
              tile_boundary_right);
        }
      }
    }
  }
}

/*!\brief GDF jobs shared by the worker threads. Each job only touches its own
 * blocks.
 */
typedef struct {
  /*!\brief Encoder state */
  AV2_COMP *cpi;
  /*!\brief GDF block rows of the frame */
  const GdfBlockRow *rows;
  /*!\brief Jobs to run, each a group of blocks */
  GdfJob *jobs;
  /*!\brief Number of entries in jobs */
  int num_jobs;
  /*!\brief Index of the next job to take (atomic claim cursor) */
  int next_job;
  /*!\brief Gathers the search errors when set, otherwise the jobs filter the
   * frame */
  GdfSearchErrors *errors;
  /*!\brief Set when a validated filter job fails unexpectedly. */
  int failed;
  int cancel;
  int fail_job;
  int fail_blk;
  int fail_i;
  int fail_j;
} GdfJobQueue;

// Runs the GDF jobs of the queue until none are left. It must not raise errors.
static int gdf_job_worker(void *arg1, void *arg2) {
  GdfJobQueue *queue = (GdfJobQueue *)arg1;
  GdfStripeBuf *sb = (GdfStripeBuf *)arg2;
  while (1) {
    if (__atomic_load_n(&queue->cancel, __ATOMIC_ACQUIRE)) break;
    const int i =
        __atomic_fetch_add(&queue->next_job, 1, __ATOMIC_RELAXED);
    if (i >= queue->num_jobs) break;
    if (queue->errors) {
      gdf_search_job(queue->cpi, sb, queue->rows, &queue->jobs[i],
                     queue->errors);
    } else if (!gdf_filter_job_checked(&queue->cpi->common, sb, queue->rows,
                                       &queue->jobs[i])) {
      int expected = 0;
      if (__atomic_compare_exchange_n(&queue->failed, &expected, 1, 0,
                                      __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        queue->fail_job = i;
      }
      __atomic_store_n(&queue->cancel, 1, __ATOMIC_RELEASE);
      break;
    }
  }
  return 1;
}

typedef struct {
  AV2_COMMON *cm;
  const GdfBlockRow *rows;
  const GdfJob *jobs;
  int num_jobs;
  int next_job;
  int failed;
  int fail_job;
  int fail_blk;
  int fail_i;
  int fail_j;
} GdfJobValidateQueue;

typedef struct {
  int fail_job;
  int fail_blk;
  int fail_i;
  int fail_j;
} GdfJobFailureInfo;

// Checks one filter job range for structural BRU errors without touching the
// frame. Returns 1 and fills the failure coordinates when invalid.
static int gdf_validate_job_range(const AV2_COMMON *cm,
                                  const GdfBlockRow *rows, const GdfJob *job,
                                  int job_index, GdfJobFailureInfo *out) {
  const GdfInfo *gi = &cm->gdf_info;
  const int num_tile_rows = cm->tiles.rows;
  const int tile_height_default = 0;
  (void)tile_height_default;
  int job_j_min_unused;
  (void)job_j_min_unused;
  for (int r = job->row0; r < job->row0 + job->num_rows; ++r) {
    const GdfBlockRow *row = &rows[r];
    const int tile_row = row->tile_row;
    TileInfo tile_info;
    av2_tile_init(&tile_info, cm, tile_row, 0);
    const AV2PixelRect row_rect = av2_get_tile_rect(&tile_info, cm, 0);
    const int tile_height = row_rect.bottom - row_rect.top;
    for (int v_pos = row->y_pos;
         v_pos < row->y_pos + gi->gdf_block_size && v_pos < tile_height;
         v_pos += gi->gdf_unit_size) {
      const int stripe_i_min =
          AVMMAX(v_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + row_rect.top;
      const int stripe_i_max =
          AVMMIN(v_pos + gi->gdf_unit_size,
                 tile_height - GDF_TEST_FRAME_BOUNDARY_SIZE) +
          row_rect.top;
      (void)num_tile_rows;
      for (int blk = job->blk0; blk < job->blk1; ++blk) {
        const int blk_idx = row->blk_idx0 + blk;
        int tile_col, x_pos;
        gdf_get_block_col(cm, blk, &tile_col, &x_pos);
        av2_tile_init(&tile_info, cm, tile_row, tile_col);
        const AV2PixelRect tile_rect = av2_get_tile_rect(&tile_info, cm, 0);
        const int tile_width = tile_rect.right - tile_rect.left;
        for (int u_pos = x_pos;
             u_pos < x_pos + gi->gdf_block_size && u_pos < tile_width;
             u_pos += gi->gdf_unit_size) {
          int i_min = stripe_i_min;
          int i_max = stripe_i_max;
          int j_min =
              AVMMAX(u_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + tile_rect.left;
          int j_max = AVMMIN(u_pos + gi->gdf_unit_size,
                             tile_width - GDF_TEST_FRAME_BOUNDARY_SIZE) +
                      tile_rect.left;
          int use_gdf_local = 1;
          if (cm->bru.enabled) {
            const int mbmi_idx = get_mi_grid_idx(
                &cm->mi_params,
                AVMMIN(i_max - 1, (i_min + GDF_TEST_STRIPE_OFF)) >>
                    MI_SIZE_LOG2,
                j_min >> MI_SIZE_LOG2);
            use_gdf_local =
                cm->mi_params.mi_grid_base[mbmi_idx]->local_gdf_mode;
          }
          use_gdf_local &=
              gdf_block_adjust_and_validate(&i_min, &i_max, &j_min, &j_max);
          if ((gi->gdf_mode == 1 || gi->gdf_block_flags[blk_idx]) &&
              use_gdf_local) {
            const int bru_blk_skip = !bru_is_sb_active(
                cm, j_min >> MI_SIZE_LOG2,
                AVMMIN(i_max - 1, (i_min + GDF_TEST_STRIPE_OFF)) >>
                    MI_SIZE_LOG2);
            if (cm->bru.enabled && bru_blk_skip) {
              out->fail_job = job_index;
              out->fail_blk = blk_idx;
              out->fail_i = i_min;
              out->fail_j = j_min;
              return 1;
            }
          }
        }
      }
    }
  }
  return 0;
}

static int gdf_validate_job_worker(void *arg1, void *arg2) {
  (void)arg2;
  GdfJobValidateQueue *vq = (GdfJobValidateQueue *)arg1;
  while (!__atomic_load_n(&vq->failed, __ATOMIC_ACQUIRE)) {
    const int i = __atomic_fetch_add(&vq->next_job, 1, __ATOMIC_RELAXED);
    if (i >= vq->num_jobs) break;
    GdfJobFailureInfo local = { -1, -1, -1, -1 };
    if (gdf_validate_job_range(vq->cm, vq->rows, &vq->jobs[i], i, &local)) {
      int expected = 0;
      if (__atomic_compare_exchange_n(&vq->failed, &expected, 1, 0,
                                      __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        vq->fail_job = local.fail_job;
        vq->fail_blk = local.fail_blk;
        vq->fail_i = local.fail_i;
        vq->fail_j = local.fail_j;
      }
      break;
    }
  }
  return 1;
}

// Runs the GDF search (errors set) or filter (errors NULL) over block rows
// rows[0..num_rows) on up to num_bufs threads, one stripe buffer each.
static void gdf_run_jobs(AV2_COMP *cpi, GdfStripeBuf *bufs, int num_bufs,
                         const GdfBlockRow *rows, int num_rows,
                         GdfSearchErrors *errors) {
  AV2_COMMON *const cm = &cpi->common;
  const int num_w = cm->gdf_info.gdf_block_num_w;
  // One job per block row with one thread, otherwise about 4 jobs per thread.
  int blks_per_job = num_w;
  if (num_bufs > 1 && num_rows > 0) {
    int num_groups = 0;
    for (int r = 0; r < num_rows; ++r) {
      num_groups += r == 0 || rows[r].blk_idx0 != rows[r - 1].blk_idx0;
    }
    const int segs =
        AVMMIN((4 * num_bufs + num_groups - 1) / num_groups, num_w);
    blks_per_job = (num_w + segs - 1) / segs;
  }
  GdfJobQueue queue;
  queue.cpi = cpi;
  queue.rows = rows;
  CHECK_MEM_ERROR(
      cm, queue.jobs,
      (GdfJob *)avm_malloc((size_t)num_rows *
                           ((num_w + blks_per_job - 1) / blks_per_job) *
                           sizeof(*queue.jobs)));
  queue.num_jobs = gdf_get_jobs(cm, rows, num_rows, blks_per_job, queue.jobs);
  queue.next_job = 0;
  queue.errors = errors;
  queue.failed = 0;
  queue.cancel = 0;
  queue.fail_job = -1;
  queue.fail_blk = -1;
  queue.fail_i = -1;
  queue.fail_j = -1;

  const int num_workers = AVMMIN(num_bufs, queue.num_jobs);
  // Validate BRU filtering ranges concurrently before any worker mutates the
  // reconstructed picture; structured errors are reported on this thread.
  if (errors == NULL && cm->bru.enabled && queue.num_jobs > 0) {
    GdfJobValidateQueue vq;
    memset(&vq, 0, sizeof(vq));
    vq.cm = cm;
    vq.rows = rows;
    vq.jobs = queue.jobs;
    vq.num_jobs = queue.num_jobs;
    vq.next_job = 0;
    vq.failed = 0;
    if (!av2_run_workers(cpi->mt_info.workers, num_workers,
                         gdf_validate_job_worker, &vq, NULL, 0)) {
      avm_free(queue.jobs);
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "GDF validation worker failed");
    }
    if (vq.failed) {
      const int fjob = vq.fail_job;
      const int fblk = vq.fail_blk;
      const int fi = vq.fail_i;
      const int fj = vq.fail_j;
      avm_free(queue.jobs);
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "GDF on not active SB (job %d block %d at %d,%d)",
                         fjob, fblk, fi, fj);
    }
  }
  const int ok = av2_run_workers(cpi->mt_info.workers, num_workers,
                                 gdf_job_worker, &queue, bufs, sizeof(*bufs));
  const int failed = queue.failed;
  const int fjob = queue.fail_job;
  const int fblk = queue.fail_blk;
  avm_free(queue.jobs);
  if (!ok) avm_internal_error(&cm->error, AVM_CODEC_ERROR, "GDF job failed");
  if (failed) {
    avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                       "GDF filter failed on validated job %d block %d", fjob,
                       fblk);
  }
}

static void gdf_alloc_rdo_buffers(AV2_COMMON *cm, GdfRdoBuffers *bufs,
                                  int block_num) {
  const size_t flg_pic_error_count =
      (size_t)GDF_RDO_SCALE_NUM * GDF_RDO_QP_NUM * block_num;
  if (block_num > bufs->alloc_block_num) {
    av2_gdf_rdo_buffers_free(bufs);
    CHECK_MEM_ERROR(cm, bufs->rec_pic_error,
                    avm_malloc(block_num * sizeof(*bufs->rec_pic_error)));
    CHECK_MEM_ERROR(
        cm, bufs->flg_pic_error_buf,
        avm_malloc(flg_pic_error_count * sizeof(*bufs->flg_pic_error_buf)));
    CHECK_MEM_ERROR(cm, bufs->bru_skip_blk,
                    avm_malloc(block_num * sizeof(*bufs->bru_skip_blk)));
    CHECK_MEM_ERROR(cm, bufs->block_ids,
                    avm_malloc(block_num * sizeof(*bufs->block_ids)));
    CHECK_MEM_ERROR(cm, bufs->block_flags,
                    avm_malloc(block_num * sizeof(*bufs->block_flags)));
    bufs->alloc_block_num = block_num;
  }
  av2_zero_array(bufs->rec_pic_error, block_num);
  av2_zero_array(bufs->flg_pic_error_buf, flg_pic_error_count);
  int64_t *flg_pic_error = bufs->flg_pic_error_buf;
  for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM; scale_idx++) {
    for (int qp_idx = 0; qp_idx < GDF_RDO_QP_NUM;
         qp_idx++, flg_pic_error += block_num) {
      bufs->flg_pic_error[scale_idx][qp_idx] = flg_pic_error;
    }
  }
  av2_zero_array(bufs->bru_skip_blk, block_num);
  av2_zero_array(bufs->block_ids, block_num);
  av2_zero_array(bufs->block_flags, block_num);
}

void av2_gdf_rdo_buffers_free(GdfRdoBuffers *bufs) {
  avm_free(bufs->rec_pic_error);
  avm_free(bufs->flg_pic_error_buf);
  avm_free(bufs->bru_skip_blk);
  avm_free(bufs->block_ids);
  avm_free(bufs->block_flags);
  memset(bufs, 0, sizeof(*bufs));
}

/*!\brief Function to perform rate-distortion optimization for GDF
 */

static void gdf_optimizer(AV2_COMP *cpi, AV2_COMMON *cm, GdfStripeBuf *bufs,
                          int num_bufs) {
  uint16_t *org_pnt = cpi->source->y_buffer;
  const int org_stride = cpi->source->y_stride;

  uint16_t *rec_pnt = cm->cur_frame->buf.buffers[AVM_PLANE_Y];
  const int rec_height = cm->cur_frame->buf.y_height;
  const int rec_width = cm->cur_frame->buf.y_width;
  const int rec_stride = cm->cur_frame->buf.y_stride;

  const int bit_depth = cm->seq_params.bit_depth;
  const int pxl_max = (1 << cm->cur_frame->buf.bit_depth) - 1;
  const int pxl_shift = GDF_TEST_INP_PREC -
                        AVMMIN(cm->cur_frame->buf.bit_depth, GDF_TEST_INP_PREC);
  const int err_shift =
      GDF_RDO_SCALE_NUM_LOG2 + GDF_TEST_INP_PREC - cm->cur_frame->buf.bit_depth;
  const int err_shift_half_pow2 = err_shift > 0 ? 1 << (err_shift - 1) : 0;

  const int ref_dst_idx = gdf_get_ref_dst_idx(cm);
  const int qp_idx_base = gdf_get_qp_idx_base(cm);

  const int qp_idx_start = gdf_search_qp_idx_start(cpi);
  GdfRdoBuffers *const rdo_bufs = &cpi->gdf_rdo_bufs;
  gdf_alloc_rdo_buffers(cm, rdo_bufs, cm->gdf_info.gdf_block_num);
  int *const bru_skip_blk = rdo_bufs->bru_skip_blk;
  int64_t *const rec_pic_error = rdo_bufs->rec_pic_error;
  int64_t *flg_pic_error[GDF_RDO_SCALE_NUM][GDF_RDO_QP_NUM];
  memcpy(flg_pic_error, rdo_bufs->flg_pic_error, sizeof(flg_pic_error));
  const int64_t rdmult =
      av2_compute_rd_mult(cpi, cm->quant_params.base_qindex);
  int64_t rdmult_frame = rdmult;
  int64_t rdmult_block = rdmult;
  // On spatially downscaled RESIZE_DYNAMIC frames, account for upscaled
  // pixel-area weighting in GDF RDO without inflating per-block mode-2 flag
  // bitrate on small coded frames:
  // - At >= 720p coded area, apply two factors of s_q12 (~(8/d)^1.0) uniformly.
  // - Below 720p coded area, scale only the ~6-bit frame header by full
  //   Parseval s_q12^3 (~(8/d)^1.5) while keeping per-block flags at baseline.
  if (is_dynamic_resize_mode(cpi->oxcf.resize_cfg.resize_mode) &&
      (cpi->resize_scale_denom > SCALE_NUMERATOR ||
       cpi->resize_scale_denom_v > SCALE_NUMERATOR) &&
      (cm->width < cpi->oxcf.frm_dim_cfg.width ||
       cm->height < cpi->oxcf.frm_dim_cfg.height)) {
    const int s_q12 =
        av2_get_resize_rdmult_q12_hv(cpi->resize_scale_denom,
                                     cpi->resize_scale_denom_v);
    const int64_t rm1 = AVMMAX(ROUND_POWER_OF_TWO_64(rdmult * s_q12, 12), 1);
    const int64_t rm2 = AVMMAX(ROUND_POWER_OF_TWO_64(rm1 * s_q12, 12), 1);
    if ((int64_t)rec_width * rec_height >= 1280 * 720) {
      rdmult_frame = rm2;
      rdmult_block = rm2;
    } else {
      rdmult_frame = AVMMAX(ROUND_POWER_OF_TWO_64(rm2 * s_q12, 12), 1);
      rdmult_block = rdmult;
    }
  }

  int *const block_ids = rdo_bufs->block_ids;
  int lfmt_threads = av2_lfmt_num_workers(cpi);
  int ctx_idx = 0, sb_size = cm->mib_size << MI_SIZE_LOG2;
  if (lfmt_threads > 1 &&
      gdf_build_roster_lfmt(cpi, cm, block_ids, lfmt_threads, &ctx_idx)) {
    // Ordered prefix filled from per-SB-row lists; the calloc suffix stays 0.
  } else {
    ctx_idx = 0;
    for (int y_pos = 0; y_pos < rec_height; y_pos += sb_size) {
      for (int x_pos = 0; x_pos < rec_width; x_pos += sb_size) {
        for (int v_pos = y_pos; v_pos < y_pos + sb_size && v_pos < rec_height;
             v_pos += 4) {
          for (int u_pos = x_pos; u_pos < x_pos + sb_size && u_pos < rec_width;
               u_pos += 4) {
            int this_blk_idx = gdf_get_block_idx(cm, v_pos, u_pos);
            if (this_blk_idx >= 0) {
              block_ids[ctx_idx++] = this_blk_idx;
            }
          }
        }
      }
    }
  }
  if (gdf_trace_level() > 0) {
    fprintf(stderr, "GDF roster ids=%d blocks=%d sb_size=%d\n", ctx_idx,
            cm->gdf_info.gdf_block_num, sb_size);
  }
  int *blk_id_mult =
      (int *)avm_calloc(cm->gdf_info.gdf_block_num, sizeof(int));
  for (int ci = 0; ci < cm->gdf_info.gdf_block_num; ci++) {
    const int id = block_ids[ci];
    if (id >= 0 && id < cm->gdf_info.gdf_block_num) blk_id_mult[id]++;
  }
  int64_t total_flg_error[GDF_RDO_SCALE_NUM][GDF_RDO_QP_NUM] = { { 0 } };
  const int num_tile_rows = cm->tiles.rows;
  const int num_tile_cols = cm->tiles.cols;
  int blk_idx = 0;
  int tile_blk_stripe0 = 0;
  if (lfmt_threads > 1) {
    const int alloc_before = cpi->gdf_worker_info_num;
    if (lfmt_threads > alloc_before) {
      GdfInfo *grown =
          (GdfInfo *)avm_calloc((size_t)lfmt_threads, sizeof(GdfInfo));
      if (grown != NULL) {
        if (alloc_before > 0 && cpi->gdf_worker_info != NULL) {
          memcpy(grown, cpi->gdf_worker_info,
                 (size_t)alloc_before * sizeof(GdfInfo));
        }
        avm_free(cpi->gdf_worker_info);
        cpi->gdf_worker_info = grown;
        cpi->gdf_worker_info_num = lfmt_threads;
      } else {
        lfmt_threads = alloc_before;
      }
    }
  }
  if (gdf_trace_level() > 0) {
    fprintf(stderr, "GDF scratch alloc=%d live=%d\n",
            cpi->gdf_worker_info_num, lfmt_threads);
  }
  if (lfmt_threads > 1) {
    GdfBlockUnit *blocks = NULL;
    const int num_blocks =
        gdf_collect_blocks(cm, bru_skip_blk, 1, &blocks);
    int *blk_desc_count = (int *)avm_calloc(
        (size_t)AVMMAX(cm->gdf_info.gdf_block_num, 1), sizeof(int));
    for (int i = 0; i < num_blocks; ++i) {
      const int id = blocks[i].blk_idx;
      if (id >= 0 && id < cm->gdf_info.gdf_block_num) blk_desc_count[id]++;
    }
    const int rank_cap = AVMMAX(num_blocks, 1);
    GdfBlockRank *block_rank =
        (GdfBlockRank *)avm_malloc((size_t)rank_cap * sizeof(*block_rank));
    int *block_order =
        (int *)avm_malloc((size_t)rank_cap * sizeof(*block_order));
    int64_t *block_prefix = (int64_t *)avm_malloc(
        (size_t)(rank_cap + 1) * sizeof(*block_prefix));
    for (int i = 0; i < num_blocks; ++i) {
      block_rank[i].block_idx = i;
      block_rank[i].work = gdf_block_work(cm, &blocks[i]);
    }
    if (num_blocks > 1) {
      qsort(block_rank, num_blocks, sizeof(*block_rank), gdf_block_rank_cmp);
    }
    block_prefix[0] = 0;
    for (int i = 0; i < num_blocks; ++i) {
      block_order[i] = block_rank[i].block_idx;
      block_prefix[i + 1] = block_prefix[i] + block_rank[i].work;
    }
    const int64_t total_block_work = block_prefix[num_blocks];
    (void)total_block_work;
    avm_free(block_rank);
    // Expand heavy blocks into visit/unit-row tasks with private error
    // partials, bounded by a small scratch budget.
    const int task_cap = num_blocks * 4 + lfmt_threads * 4 + 4;
    GdfEvalTask *tasks =
        (GdfEvalTask *)avm_malloc((size_t)task_cap * sizeof(*tasks));
    int num_tasks = 0;
    int split_budget = AVMMIN(num_blocks * 3, lfmt_threads * 4);
    const int unit_size = cm->gdf_info.gdf_unit_size;
    const int block_size = cm->gdf_info.gdf_block_size;
    for (int bi = 0; bi < num_blocks; ++bi) {
      const GdfBlockUnit *b = &blocks[block_order[bi]];
      int subtasks = 0;
      for (int visit = 0; visit < b->num_visits; ++visit) {
        const int visit_y_pos = b->y_pos[visit];
        for (int v_pos = visit_y_pos;
             v_pos < visit_y_pos + block_size && v_pos < b->tile_height;
             v_pos += unit_size) {
          ++subtasks;
        }
      }
      GdfEvalCtx probe;
      memset(&probe, 0, sizeof(probe));
      probe.cm = cm;
      probe.block_size = block_size;
      probe.unit_size = unit_size;
      probe.num_tile_rows = num_tile_rows;
      const int can_split =
          subtasks > 1 && num_tasks + subtasks <= task_cap &&
          split_budget >= subtasks - 1 && gdf_block_splittable(&probe, b);
      if (can_split) {
        split_budget -= subtasks - 1;
        for (int visit = 0; visit < b->num_visits; ++visit) {
          const int visit_y_pos = b->y_pos[visit];
          for (int v_pos = visit_y_pos;
               v_pos < visit_y_pos + block_size && v_pos < b->tile_height;
               v_pos += unit_size) {
            const int stripe_i_min =
                AVMMAX(v_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + b->tile_top;
            const int stripe_i_max =
                AVMMIN(v_pos + unit_size,
                       b->tile_height - GDF_TEST_FRAME_BOUNDARY_SIZE) +
                b->tile_top;
            const int blk_w =
                AVMMIN(b->x_pos + block_size, b->tile_width) - b->x_pos;
            GdfEvalTask *task = &tasks[num_tasks];
            memset(task, 0, sizeof(*task));
            task->b = b;
            task->visit = visit;
            task->v_pos = v_pos;
            task->split = 1;
            task->work =
                (int64_t)(stripe_i_max - stripe_i_min + 1) * blk_w;
            task->order = num_tasks;
            task->task_index = num_tasks;
            ++num_tasks;
          }
        }
      } else {
        GdfEvalTask *task = &tasks[num_tasks];
        memset(task, 0, sizeof(*task));
        task->b = b;
        task->visit = -1;
        task->v_pos = 0;
        task->split = 0;
        task->work = gdf_block_work(cm, b);
        task->order = num_tasks;
        task->task_index = num_tasks;
        ++num_tasks;
      }
    }
    if (num_tasks > 1) {
      qsort(tasks, num_tasks, sizeof(*tasks), gdf_eval_task_cmp);
    }
    GdfTaskResult *task_results = (GdfTaskResult *)avm_malloc(
        (size_t)AVMMAX(num_tasks, 1) * sizeof(*task_results));
    if (num_tasks > 0) memset(task_results, 0, (size_t)num_tasks * sizeof(*task_results));
    GdfInfo *thread_gdf = cpi->gdf_worker_info;
    GdfEvalCtx *ctxs =
        (GdfEvalCtx *)avm_malloc(lfmt_threads * sizeof(*ctxs));
    const size_t gdf_total_bytes =
        (size_t)GDF_RDO_SCALE_NUM * GDF_RDO_QP_NUM * sizeof(int64_t);
    const size_t worker_total_stride_bytes =
        (gdf_total_bytes + 127) & ~(size_t)127;
    const size_t worker_total_stride_elems =
        worker_total_stride_bytes / sizeof(int64_t);
    int64_t *worker_totals = (int64_t *)avm_memalign(
        128, (size_t)lfmt_threads * worker_total_stride_bytes);
    memset(worker_totals, 0,
           (size_t)lfmt_threads * worker_total_stride_bytes);
    if (gdf_trace_level() > 0) {
      fprintf(stderr,
              "GDF totals base=%p addr_off128=%zu stride_bytes=%zu live=%d\n",
              (void *)worker_totals,
              (size_t)((uintptr_t)worker_totals & 127),
              worker_total_stride_bytes, lfmt_threads);
    }
    const int gdf_err_height = cm->gdf_info.err_height;
    const int gdf_err_stride = cm->gdf_info.err_stride;
    const size_t gdf_err_elems =
        (size_t)gdf_err_height * (size_t)gdf_err_stride;
    int16_t *worker_err_alt = (int16_t *)avm_memalign(
        32, (size_t)lfmt_threads * gdf_err_elems * sizeof(int16_t));
    int next_block = 0;
    for (int t = 0; t < lfmt_threads; ++t) {
      gdf_worker_info_init(&thread_gdf[t], cm);
      GdfEvalCtx *c = &ctxs[t];
      memset(c, 0, sizeof(*c));
      c->cm = cm;
      c->gi = &thread_gdf[t];
      c->blocks = blocks;
      c->num_blocks = num_blocks;
      c->tasks = tasks;
      c->num_tasks = num_tasks;
      c->task_results = task_results;
      c->nthreads = lfmt_threads;
      c->num_tile_rows = num_tile_rows;
      c->block_size = cm->gdf_info.gdf_block_size;
      c->unit_size = cm->gdf_info.gdf_unit_size;
      c->qp_idx_base = qp_idx_base;
      c->qp_idx_start = qp_idx_start;
      c->ref_dst_idx = ref_dst_idx;
      c->bit_depth = bit_depth;
      c->pxl_max = pxl_max;
      c->pxl_shift = pxl_shift;
      c->err_shift = err_shift;
      c->err_shift_half_pow2 = err_shift_half_pow2;
      c->rec_pnt = rec_pnt;
      c->org_pnt = org_pnt;
      c->rec_stride = rec_stride;
      c->org_stride = org_stride;
      c->rec_pic_error = rec_pic_error;
      c->flg_pic_error = flg_pic_error;
      c->blk_id_mult = blk_id_mult;
      c->blk_desc_count = blk_desc_count;
      c->block_order = block_order;
      c->block_prefix = block_prefix;
      c->total_work = total_block_work;
      c->total_flg =
          worker_totals + (size_t)t * worker_total_stride_elems;
      c->err_pic_alt = worker_err_alt + (size_t)t * gdf_err_elems;
      c->err_alt_elems = gdf_err_elems;
      c->next_block = &next_block;
      c->worker = t;
    }
    AVxWorker *const workers = av2_lfmt_pool_get(cpi, lfmt_threads);
    const AVxWorkerInterface *const winterface = avm_get_worker_interface();
    if (workers != NULL) {
      const int active = AVMMIN(lfmt_threads, av2_lfmt_team_width());
      for (int t = 0; t < lfmt_threads; ++t) ctxs[t].nthreads = active;
      for (int i = 1; i < active; ++i) {
        AVxWorker *const worker = &workers[i - 1];
        worker->hook = gdf_eval_worker_hook;
        worker->data1 = &ctxs[i];
        worker->data2 = NULL;
        av2_lfmt_launch(worker);
      }
      av2_lfmt_team_end();
      gdf_eval_worker_hook(&ctxs[0], NULL);
      for (int i = 1; i < active; ++i) {
        if (!winterface->sync(&workers[i - 1])) {
          assert(0 && "AV2_LFMT GDF worker failed");
        }
      }
    } else {
      // Worker pool unavailable: run the same per-block evaluation serially.
      for (int t = 0; t < lfmt_threads; ++t) {
        gdf_eval_worker_hook(&ctxs[t], NULL);
      }
    }
    for (int t = 0; t < lfmt_threads; ++t) {
      const int64_t *totals =
          worker_totals + (size_t)t * worker_total_stride_elems;
      for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM; scale_idx++) {
        for (int qp_idx = 0; qp_idx < GDF_RDO_QP_NUM; qp_idx++) {
          total_flg_error[scale_idx][qp_idx] +=
              totals[scale_idx * GDF_RDO_QP_NUM + qp_idx];
        }
      }
    }
    for (int ti = 0; ti < num_tasks; ++ti) {
      const GdfEvalTask *task = &tasks[ti];
      if (!task->split) continue;
      const GdfBlockUnit *b = task->b;
      const int task_blk_idx = b->blk_idx;
      if (task_blk_idx < 0 || task_blk_idx >= cm->gdf_info.gdf_block_num)
        continue;
      const GdfTaskResult *pr = &task_results[task->task_index];
      rec_pic_error[task_blk_idx] += pr->rec;
      for (int s_idx = 0; s_idx < GDF_RDO_SCALE_NUM; s_idx++) {
        for (int q = 0; q < GDF_RDO_QP_NUM; q++) {
          flg_pic_error[s_idx][q][task_blk_idx] += pr->flg[s_idx][q];
        }
      }
    }
    avm_free(task_results);
    avm_free(tasks);
    avm_free(worker_err_alt);
    avm_free(worker_totals);
    avm_free(ctxs);
    avm_free(block_prefix);
    avm_free(block_order);
    avm_free(blk_desc_count);
    avm_free(blocks);
  } else if (num_bufs > 1) {
    GdfSearchErrors errors;
    errors.rec_pic_error = rec_pic_error;
    memcpy(errors.flg_pic_error, flg_pic_error, sizeof(errors.flg_pic_error));
    GdfBlockRow *rows;
    CHECK_MEM_ERROR(
        cm, rows,
        (GdfBlockRow *)avm_malloc(gdf_max_block_rows(cm) * sizeof(*rows)));
    const int num_rows = gdf_get_block_rows(cm, 1, rows);
    for (int r = 0; r < num_rows; ++r) {
      for (int blk = 0; blk < cm->gdf_info.gdf_block_num_w; ++blk) {
        int tile_col, x_pos;
        TileInfo tile_info;
        gdf_get_block_col(cm, blk, &tile_col, &x_pos);
        av2_tile_init(&tile_info, cm, rows[r].tile_row, tile_col);
        const AV2PixelRect tile_rect = av2_get_tile_rect(&tile_info, cm, 0);
        if (gdf_search_fu_skipped(cm, &tile_rect, x_pos, rows[r].y_pos)) {
          bru_skip_blk[rows[r].blk_idx0 + blk] = 1;
        }
      }
    }
    gdf_run_jobs(cpi, bufs, num_bufs, rows, num_rows, &errors);
    avm_free(rows);
    for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM; scale_idx++) {
      for (int qp_idx = qp_idx_start; qp_idx < GDF_RDO_QP_NUM; qp_idx++) {
        int64_t sum = 0;
        for (int ci = 0; ci < cm->gdf_info.gdf_block_num; ci++) {
          const int id = block_ids[ci];
          if (id >= 0 && id < cm->gdf_info.gdf_block_num)
            sum += flg_pic_error[scale_idx][qp_idx][id];
        }
        total_flg_error[scale_idx][qp_idx] = sum;
      }
    }
  } else {
    const int gdf_err_height = cm->gdf_info.err_height;
    const int gdf_err_stride = cm->gdf_info.err_stride;
    int16_t *serial_err_alt = (int16_t *)avm_memalign(
        32, (size_t)gdf_err_height * (size_t)gdf_err_stride * sizeof(int16_t));
    memset(serial_err_alt, 0,
           (size_t)gdf_err_height * (size_t)gdf_err_stride * sizeof(int16_t));
  for (int tile_row = 0; tile_row < num_tile_rows; ++tile_row) {
    TileInfo tile_info;
    av2_tile_init(&tile_info, cm, tile_row, 0);
    AV2PixelRect tile_rect = av2_get_tile_rect(&tile_info, cm, 0);
    const int tile_height = tile_rect.bottom - tile_rect.top;
    for (int y_pos = -GDF_TEST_STRIPE_OFF, blk_idx_h = 0; y_pos < tile_height;
         y_pos += cm->gdf_info.gdf_block_size, blk_idx_h++) {
      if (blk_idx_h == cm->gdf_info.gdf_vert_blks_per_tile[tile_row]) {
        blk_idx -= cm->gdf_info.gdf_block_num_w;
      }

      int blk_stripe = 0;
      for (int tile_col = 0; tile_col < num_tile_cols; ++tile_col) {
        av2_tile_init(&tile_info, cm, tile_row, tile_col);
        tile_rect = av2_get_tile_rect(&tile_info, cm, 0);
        const int tile_width = tile_rect.right - tile_rect.left;
        for (int x_pos = 0; x_pos < tile_width;
             x_pos += cm->gdf_info.gdf_block_size) {
          // mark skip flag for inactive FU
          if (bru_is_fu_skipped_mbmi(
                  cm, (x_pos + tile_rect.left) >> MI_SIZE_LOG2,
                  (AVMMIN(y_pos + GDF_TEST_STRIPE_OFF,
                          rec_height - GDF_TEST_FRAME_BOUNDARY_SIZE) +
                   tile_rect.left) >>
                      MI_SIZE_LOG2,
                  cm->gdf_info.gdf_block_size >> MI_SIZE_LOG2,
                  cm->gdf_info.gdf_block_size >> MI_SIZE_LOG2)) {
            bru_skip_blk[blk_idx] = 1;
            blk_idx++;
            continue;
          }
          const int blk_mult = blk_id_mult[blk_idx];
          blk_stripe = 0;
          const int blk_x0 = tile_rect.left + x_pos;
          const int blk_x1 =
              tile_rect.left +
              AVMMIN(x_pos + cm->gdf_info.gdf_block_size, tile_width);
          const int win_x0 = blk_x0 - GDF_TEST_EXTRA_HOR_BORDER;
          for (int v_pos = y_pos; v_pos < y_pos + cm->gdf_info.gdf_block_size &&
                                  v_pos < tile_height;
               v_pos += cm->gdf_info.gdf_unit_size) {
            const int stripe_i_min =
                AVMMAX(v_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + tile_rect.top;
            const int stripe_i_max =
                AVMMIN(v_pos + cm->gdf_info.gdf_unit_size,
                       tile_height - GDF_TEST_FRAME_BOUNDARY_SIZE) +
                tile_rect.top;
            int i_min = stripe_i_min;
            int i_max = stripe_i_max;

            int copy_above = 1, copy_below = 1;
            if (cm->seq_params.disable_loopfilters_across_tiles == 0) {
              // tile top but not picture top
              if (v_pos == -GDF_TEST_STRIPE_OFF && tile_row != 0)
                copy_above = 0;
              // tile bottom but not picture bottom
              if (v_pos + cm->gdf_info.gdf_unit_size >= tile_height &&
                  tile_row != num_tile_rows - 1)
                copy_below = 0;
            }
            gdf_stage_guided_window(cm, &cm->gdf_info, stripe_i_min,
                                    stripe_i_max, blk_x0, blk_x1,
                                    tile_blk_stripe0 + blk_stripe, copy_above,
                                    copy_below);
            const int win_y0 = stripe_i_min - GDF_TEST_EXTRA_VER_BORDER;
            const int stripe_full =
                stripe_i_min == v_pos + tile_rect.top &&
                stripe_i_max == v_pos + cm->gdf_info.gdf_unit_size +
                                     tile_rect.top &&
                stripe_i_max > stripe_i_min &&
                ((stripe_i_min & 1) == 0) && ((stripe_i_max & 1) == 0);
            for (int u_pos = x_pos;
                 u_pos < x_pos + cm->gdf_info.gdf_block_size &&
                 u_pos < tile_width;
                 u_pos += cm->gdf_info.gdf_unit_size) {
              int j_min =
                  AVMMAX(u_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + tile_rect.left;
              int j_max = AVMMIN(u_pos + cm->gdf_info.gdf_unit_size,
                                 tile_width - GDF_TEST_FRAME_BOUNDARY_SIZE) +
                          tile_rect.left;
              const int unit_full =
                  stripe_full && j_min == u_pos + tile_rect.left &&
                  j_max == u_pos + cm->gdf_info.gdf_unit_size +
                               tile_rect.left &&
                  j_max > j_min && ((j_min & 1) == 0) && ((j_max & 1) == 0);
              // skip optimize on not active SB
              // only matter if SB < 128
              if (!bru_is_sb_active(cm, j_min >> MI_SIZE_LOG2,
                                    i_min >> MI_SIZE_LOG2)) {
                continue;
              }
              int tile_boundary_left =
                  cm->seq_params.disable_loopfilters_across_tiles
                      ? (j_min == tile_rect.left)
                      : (j_min == 0);
              int tile_boundary_right =
                  cm->seq_params.disable_loopfilters_across_tiles
                      ? (j_max == tile_rect.right)
                      : (j_max == cm->cur_frame->buf.y_width);

              if (!unit_full || tile_boundary_left || tile_boundary_right) {
                gdf_patch_guided_window(&cm->gdf_info, win_x0, win_y0, i_min,
                                        i_max, j_min, j_max,
                                        tile_boundary_left,
                                        tile_boundary_right);
              }
              int use_gdf_local =
                  unit_full ? 1
                            : gdf_block_adjust_and_validate(&i_min, &i_max,
                                                            &j_min, &j_max);
              const uint16_t *win = cm->gdf_info.win_ptr;
              const int ws = cm->gdf_info.win_stride;
              if (use_gdf_local) {
                gdf_set_lap_and_cls_unit(
                    i_min, i_max, j_min, j_max,
                    win + (i_min - 1 - win_y0) * ws + (j_min - 1 - win_x0), ws,
                    bit_depth, cm->gdf_info.lap_ptr, cm->gdf_info.lap_stride,
                    cm->gdf_info.cls_ptr, cm->gdf_info.cls_stride);
              }
              if (use_gdf_local) {
                const uint16_t *win_inf =
                    win + (i_min - win_y0) * ws + (j_min - win_x0);
                for (int qp_pair = 0; qp_pair < GDF_RDO_QP_NUM; qp_pair += 2) {
                  const int qp0 = qp_pair;
                  const int qp1 = qp_pair + 1;
                  gdf_inference_pair_unit(
                      i_min, i_max, j_min, j_max, qp0 + qp_idx_base,
                      qp1 + qp_idx_base, win_inf, ws, cm->gdf_info.lap_ptr,
                      cm->gdf_info.lap_stride, cm->gdf_info.cls_ptr,
                      cm->gdf_info.cls_stride, cm->gdf_info.err_ptr,
                      serial_err_alt, cm->gdf_info.err_stride, pxl_shift,
                      ref_dst_idx);
                  int64_t *flg_ptrs0[GDF_RDO_SCALE_NUM];
                  int64_t *flg_ptrs1[GDF_RDO_SCALE_NUM];
                  for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM;
                       scale_idx++) {
                    flg_ptrs0[scale_idx] =
                        &flg_pic_error[scale_idx][qp0][blk_idx];
                    flg_ptrs1[scale_idx] =
                        &flg_pic_error[scale_idx][qp1][blk_idx];
                  }
                  gdf_score_unit_pair_local(
                      rec_pnt, org_pnt, rec_stride, org_stride,
                      cm->gdf_info.err_ptr, serial_err_alt,
                      cm->gdf_info.err_stride, i_min, i_max, j_min, j_max,
                      pxl_max, err_shift, err_shift_half_pow2,
                      &rec_pic_error[blk_idx], flg_ptrs0, flg_ptrs1, qp0, qp1,
                      &total_flg_error[0][0], blk_mult);
                }
              } else {
                for (int qp_idx = 0; qp_idx < GDF_RDO_QP_NUM; qp_idx++) {
                    int64_t old_flg[GDF_RDO_SCALE_NUM];
                    for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM;
                         scale_idx++) {
                      old_flg[scale_idx] =
                          flg_pic_error[scale_idx][qp_idx][blk_idx];
                    }
                    for (int i = i_min; i < i_max; i++) {
                      for (int j = j_min; j < j_max; j++) {
                        int rec_loc = i * rec_stride + j;
                        int org_loc = i * org_stride + j;

                        if (qp_idx == 0) {
                          int64_t tmp_err = rec_pnt[rec_loc] - org_pnt[org_loc];
                          rec_pic_error[blk_idx] += tmp_err * tmp_err;
                        }

                        for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM;
                             scale_idx++) {
                          flg_pic_error[scale_idx][qp_idx][blk_idx] +=
                              rec_pic_error[blk_idx];
                        }
                      }
                    }
                    if (blk_mult != 0) {
                      for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM;
                           scale_idx++) {
                        total_flg_error[scale_idx][qp_idx] +=
                            (int64_t)blk_mult *
                            (flg_pic_error[scale_idx][qp_idx][blk_idx] -
                             old_flg[scale_idx]);
                      }
                    }
                
                }
              }
            }
            blk_stripe++;
          }
          blk_idx++;
        }
      }
      tile_blk_stripe0 += blk_stripe;
    }
  }
  avm_free(serial_err_alt);
  } 

  int slice_rate = 1 << AV2_PROB_COST_SHIFT;
  int64_t slice_error = 0;
  for (blk_idx = 0; blk_idx < cm->gdf_info.gdf_block_num; blk_idx++) {
    slice_error += rec_pic_error[blk_idx];
  }
  double best_cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rdmult_frame, (double)slice_rate / 16, slice_error, bit_depth);
  cm->gdf_info.gdf_mode = 0;

  int *const block_flags = rdo_bufs->block_flags;
  int gdf_enable_max_plus_1 = (cm->gdf_info.gdf_block_num <= 1) ? 2 : 3;
  int gdf_block_enable_bit = 1;
  avm_cdf_prob gdf_cdf[CDF_SIZE(2)];
  // BRU frame does not allow mode 1
  for (int gdf_mode = cm->bru.enabled ? 2 : 1; gdf_mode < gdf_enable_max_plus_1;
       gdf_mode++) {
    if (gdf_mode == 2 && lfmt_threads > 1 &&
        cm->gdf_info.gdf_block_num >= GDF_MODE2_BATCH_MIN_BLOCKS) {
      const int block_num = cm->gdf_info.gdf_block_num;
      const int qp_count = GDF_RDO_QP_NUM - qp_idx_start;
      const int num_trials = GDF_RDO_SCALE_NUM * qp_count;
      const int batch_threads = AVMMIN(lfmt_threads, num_trials);
      AVxWorker *const workers = av2_lfmt_pool_get(cpi, batch_threads);
      int *trial_flags = (int *)avm_calloc(
          (size_t)num_trials * (size_t)block_num, sizeof(int));
      double *trial_cost =
          (double *)avm_malloc((size_t)num_trials * sizeof(*trial_cost));
      int *trial_abandoned =
          (int *)avm_malloc((size_t)num_trials * sizeof(*trial_abandoned));
      GdfMode2Ctx *ctxs = NULL;
      if (workers != NULL && trial_flags != NULL && trial_cost != NULL &&
          trial_abandoned != NULL) {
        ctxs = (GdfMode2Ctx *)avm_malloc(
            (size_t)batch_threads * sizeof(*ctxs));
      }
      if (workers != NULL && ctxs == NULL) av2_lfmt_team_end();
      if (ctxs != NULL) {
        int next_trial = 0;
        for (int t = 0; t < batch_threads; ++t) {
          GdfMode2Ctx *c = &ctxs[t];
          memset(c, 0, sizeof(*c));
          c->cm = cm;
          c->block_ids = block_ids;
          c->rec_pic_error = rec_pic_error;
          c->flg_pic_error = flg_pic_error;
          c->bru_skip_blk = bru_skip_blk;
          c->rdmult_frame = rdmult_frame;
          c->rdmult_block = rdmult_block;
          c->qp_idx_start = qp_idx_start;
          c->bit_depth = bit_depth;
          c->bound = best_cost;
          c->block_flags_stride = block_num;
          c->trial_flags = trial_flags;
          c->trial_cost = trial_cost;
          c->trial_abandoned = trial_abandoned;
          c->next_trial = &next_trial;
          c->num_trials = num_trials;
        }
        const AVxWorkerInterface *const winterface =
            avm_get_worker_interface();
        const int active = AVMMIN(batch_threads, av2_lfmt_team_width());
        for (int i = 1; i < active; ++i) {
          AVxWorker *const worker = &workers[i - 1];
          worker->hook = gdf_mode2_worker_hook;
          worker->data1 = &ctxs[i];
          worker->data2 = NULL;
          av2_lfmt_launch(worker);
        }
        av2_lfmt_team_end();
        gdf_mode2_worker_hook(&ctxs[0], NULL);
        for (int i = 1; i < active; ++i) {
          if (!winterface->sync(&workers[i - 1])) {
            assert(0 && "AV2_LFMT GDF mode2 worker failed");
          }
        }
        if (gdf_trace_level() > 0) {
          fprintf(stderr, "GDF mode2 batch blocks=%d trials=%d threads=%d\n",
                  block_num, num_trials, batch_threads);
        }
        for (int trial = 0; trial < num_trials; ++trial) {
          if (trial_abandoned[trial]) continue;
          const double slice_cost = trial_cost[trial];
          if (slice_cost < best_cost) {
            const int scale_idx = trial / qp_count;
            const int qp_idx = qp_idx_start + trial % qp_count;
            cm->gdf_info.gdf_mode = 2;
            cm->gdf_info.gdf_pic_qp_idx = qp_idx;
            cm->gdf_info.gdf_pic_scale_idx = scale_idx;
            for (int bi = 0; bi < block_num; bi++) {
              cm->gdf_info.gdf_block_flags[bi] =
                  trial_flags[(size_t)trial * block_num + bi];
            }
            best_cost = slice_cost;
          }
        }
        avm_free(ctxs);
        avm_free(trial_flags);
        avm_free(trial_cost);
        avm_free(trial_abandoned);
        continue;
      }
      avm_free(ctxs);
      avm_free(trial_flags);
      avm_free(trial_cost);
      avm_free(trial_abandoned);
    }
    for (int scale_idx = 0; scale_idx < GDF_RDO_SCALE_NUM; scale_idx++) {
      for (int qp_idx = qp_idx_start; qp_idx < GDF_RDO_QP_NUM; qp_idx++) {
        const int header_rate =
            (1 + gdf_block_enable_bit + GDF_RDO_QP_NUM_LOG2 +
             GDF_RDO_SCALE_NUM_LOG2)
            << AV2_PROB_COST_SHIFT;
        int blocks_rate = 0;
        slice_error = 0;
        av2_copy(gdf_cdf, cm->fc->gdf_cdf);
        int abandoned = 0;
        if (gdf_mode == 1) {
          slice_error = total_flg_error[scale_idx][qp_idx];
        } else {
          for (int ci = 0; ci < cm->gdf_info.gdf_block_num; ci++) {
            blk_idx = block_ids[ci];
            double best_block_cost = DBL_MAX;
            int best_block_rate = 0;
            int64_t best_block_error = 0;
            int cost_from_cdf[2];
            av2_cost_tokens_from_cdf(cost_from_cdf, gdf_cdf, 2, NULL);
            // if bru_skip_blk[blk_idx] is set to 1, no need to check filter on
            // case.
            for (int block_flag = 0; block_flag < 2 - bru_skip_blk[blk_idx];
                 block_flag++) {
              int block_rate = cost_from_cdf[block_flag];
              int64_t block_error = 0;
              block_error += (block_flag == 0)
                                 ? rec_pic_error[blk_idx]
                                 : flg_pic_error[scale_idx][qp_idx][blk_idx];
              double block_cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
                  rdmult_block, (double)block_rate / 16, block_error,
                  bit_depth);
              if (block_cost < best_block_cost) {
                block_flags[blk_idx] = block_flag;
                best_block_rate = block_rate;
                best_block_error = block_error;
                best_block_cost = block_cost;
              }
            }
            blocks_rate += best_block_rate;
            slice_error += best_block_error;
            update_cdf(gdf_cdf, block_flags[blk_idx], 2);
            // Rate and distortion both only grow from here, so a partial cost
            // at or above the best finished trial can never win later.
            if (((ci + 1) & 7) == 0 &&
                ci + 1 < cm->gdf_info.gdf_block_num) {
              const double partial_cost = gdf_slice_cost(
                  rdmult_frame, rdmult_block, header_rate, blocks_rate,
                  slice_error, bit_depth);
              if (partial_cost >= best_cost) {
                abandoned = 1;
                break;
              }
            }
          }
        }
        if (abandoned) continue;
        double slice_cost = gdf_slice_cost(
            rdmult_frame, rdmult_block, header_rate, blocks_rate, slice_error,
            bit_depth);

        if (slice_cost < best_cost) {
          cm->gdf_info.gdf_mode = gdf_mode;
          cm->gdf_info.gdf_pic_qp_idx = qp_idx;
          cm->gdf_info.gdf_pic_scale_idx = scale_idx;
          if (gdf_mode == 2) {
            for (blk_idx = 0; blk_idx < cm->gdf_info.gdf_block_num; blk_idx++) {
              cm->gdf_info.gdf_block_flags[blk_idx] = block_flags[blk_idx];
            }
          }
          best_cost = slice_cost;
        }
      }
    }
  }
  avm_free(blk_id_mult);
}

typedef struct {
  AV2_COMMON *cm;
  GdfInfo *gi;
  const GdfBlockUnit *blocks;
  int num_blocks;
  int nthreads;
  int bit_depth;
  int pxl_max;
  int pxl_shift;
  int err_shift;
  int ref_dst_idx;
  int qp_idx_min;
  int qp_idx_max_plus_1;
  int scale_val;
  uint16_t *rec_pnt;
  int rec_stride;
  int *next_block;
} GdfApplyCtx;

static void gdf_apply_block(const GdfApplyCtx *ctx, const GdfBlockUnit *b) {
  AV2_COMMON *cm = ctx->cm;
  GdfInfo *gi = ctx->gi;
  const int block_size = cm->gdf_info.gdf_block_size;
  const int unit_size = cm->gdf_info.gdf_unit_size;
  const int num_tile_rows = cm->tiles.rows;
  const int blk_x0 = b->tile_left + b->x_pos;
  const int blk_x1 =
      b->tile_left + AVMMIN(b->x_pos + block_size, b->tile_width);
  const int win_x0 = blk_x0 - GDF_TEST_EXTRA_HOR_BORDER;
  for (int visit = 0; visit < b->num_visits; ++visit) {
    const int visit_y_pos = b->y_pos[visit];
    const int visit_stripe_base = b->stripe_base[visit];
    int blk_stripe = 0;
    for (int v_pos = visit_y_pos;
         v_pos < visit_y_pos + block_size && v_pos < b->tile_height;
         v_pos += unit_size) {
      const int stripe_i_min =
          AVMMAX(v_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + b->tile_top;
      const int stripe_i_max =
          AVMMIN(v_pos + unit_size,
                 b->tile_height - GDF_TEST_FRAME_BOUNDARY_SIZE) +
          b->tile_top;
      int i_min = stripe_i_min;
      int i_max = stripe_i_max;
      int copy_above = 1, copy_below = 1;
      if (cm->seq_params.disable_loopfilters_across_tiles == 0) {
        if (v_pos == -GDF_TEST_STRIPE_OFF && b->tile_row != 0) copy_above = 0;
        if (v_pos + unit_size >= b->tile_height &&
            b->tile_row != num_tile_rows - 1)
          copy_below = 0;
      }
      gdf_stage_guided_window(cm, gi, stripe_i_min, stripe_i_max, blk_x0,
                              blk_x1, visit_stripe_base + blk_stripe,
                              copy_above, copy_below);
      const int win_y0 = stripe_i_min - GDF_TEST_EXTRA_VER_BORDER;
      for (int u_pos = b->x_pos;
           u_pos < b->x_pos + block_size && u_pos < b->tile_width;
           u_pos += unit_size) {
        int j_min = AVMMAX(u_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + b->tile_left;
        int j_max = AVMMIN(u_pos + unit_size,
                           b->tile_width - GDF_TEST_FRAME_BOUNDARY_SIZE) +
                    b->tile_left;
        int tile_boundary_left = cm->seq_params.disable_loopfilters_across_tiles
                                     ? (j_min == b->tile_left)
                                     : (j_min == 0);
        int tile_boundary_right =
            cm->seq_params.disable_loopfilters_across_tiles
                ? (j_max == b->tile_right)
                : (j_max == cm->cur_frame->buf.y_width);
        gdf_patch_guided_window(gi, win_x0, win_y0, i_min, i_max, j_min, j_max,
                                tile_boundary_left, tile_boundary_right);
        int use_gdf_local = 1;
        if (cm->bru.enabled) {
          const int mbmi_idx =
              get_mi_grid_idx(&cm->mi_params,
                              AVMMIN(i_max - 1, (i_min + GDF_TEST_STRIPE_OFF)) >>
                                  MI_SIZE_LOG2,
                              j_min >> MI_SIZE_LOG2);
          use_gdf_local = cm->mi_params.mi_grid_base[mbmi_idx]->local_gdf_mode;
        }
        use_gdf_local &=
            gdf_block_adjust_and_validate(&i_min, &i_max, &j_min, &j_max);
        if ((cm->gdf_info.gdf_mode == 1 ||
             cm->gdf_info.gdf_block_flags[b->blk_idx]) &&
            use_gdf_local) {
          const int bru_blk_skip = !bru_is_sb_active(
              cm, j_min >> MI_SIZE_LOG2,
              AVMMIN(i_max - 1, (i_min + GDF_TEST_STRIPE_OFF)) >>
                  MI_SIZE_LOG2);
          if (cm->bru.enabled && bru_blk_skip) continue;
          for (int qp_idx = ctx->qp_idx_min; qp_idx < ctx->qp_idx_max_plus_1;
               qp_idx++) {
            const uint16_t *win = gi->win_ptr;
            const int ws = gi->win_stride;
            gdf_set_lap_and_cls_unit(
                i_min, i_max, j_min, j_max,
                win + (i_min - 1 - win_y0) * ws + (j_min - 1 - win_x0), ws,
                ctx->bit_depth, gi->lap_ptr, gi->lap_stride, gi->cls_ptr,
                gi->cls_stride);
            gdf_inference_unit(
                i_min, i_max, j_min, j_max, qp_idx,
                win + (i_min - win_y0) * ws + (j_min - win_x0), ws,
                gi->lap_ptr, gi->lap_stride, gi->cls_ptr, gi->cls_stride,
                gi->err_ptr, gi->err_stride, ctx->pxl_shift, ctx->ref_dst_idx);
            gdf_compensation_unit(
                ctx->rec_pnt + i_min * ctx->rec_stride + j_min, ctx->rec_stride,
                gi->err_ptr, gi->err_stride, ctx->err_shift, ctx->scale_val,
                ctx->pxl_max, i_max - i_min, j_max - j_min);
          }
        }
      }
      blk_stripe++;
    }
  }
}

static int gdf_apply_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  gdf_lfmt_qos();
  GdfApplyCtx *ctx = (GdfApplyCtx *)arg1;
  for (;;) {
    int cur = __atomic_load_n(ctx->next_block, __ATOMIC_RELAXED);
    for (;;) {
      if (cur >= ctx->num_blocks) return 1;
      const int chunk = (ctx->num_blocks - cur > 2 * ctx->nthreads) ? 2 : 1;
      const int next = cur + chunk;
      if (__atomic_compare_exchange_n(ctx->next_block, &cur, next, 0,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        const int end = AVMMIN(next, ctx->num_blocks);
        for (int i = cur; i < end; ++i) {
          gdf_apply_block(ctx, &ctx->blocks[i]);
        }
        break;
      }
    }
  }
  return 1;
}

// Shared validation pass over GDF block ranges. Each range is checked without
// touching pixels; structured errors are returned to the controller.
typedef struct {
  AV2_COMMON *cm;
  const GdfBlockUnit *blocks;
  int num_blocks;
  int next_block;
  int failed;
  int fail_blk;
  int fail_i;
  int fail_j;
} GdfBlockValidateQueue;

typedef struct {
  int fail_blk;
  int fail_i;
  int fail_j;
} GdfBlockFailureInfo;

static int gdf_validate_block_range(const AV2_COMMON *cm,
                                    const GdfBlockUnit *blocks, int begin,
                                    int end, GdfBlockFailureInfo *out) {
  const int block_size = cm->gdf_info.gdf_block_size;
  const int unit_size = cm->gdf_info.gdf_unit_size;
  for (int bi = begin; bi < end; ++bi) {
    const GdfBlockUnit *b = &blocks[bi];
    for (int visit = 0; visit < b->num_visits; ++visit) {
      const int visit_y_pos = b->y_pos[visit];
      for (int v_pos = visit_y_pos;
           v_pos < visit_y_pos + block_size && v_pos < b->tile_height;
           v_pos += unit_size) {
        const int stripe_i_min =
            AVMMAX(v_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + b->tile_top;
        const int stripe_i_max =
            AVMMIN(v_pos + unit_size,
                   b->tile_height - GDF_TEST_FRAME_BOUNDARY_SIZE) +
            b->tile_top;
        int i_min = stripe_i_min;
        int i_max = stripe_i_max;
        for (int u_pos = b->x_pos;
             u_pos < b->x_pos + block_size && u_pos < b->tile_width;
             u_pos += unit_size) {
          int j_min =
              AVMMAX(u_pos, GDF_TEST_FRAME_BOUNDARY_SIZE) + b->tile_left;
          int j_max = AVMMIN(u_pos + unit_size,
                             b->tile_width - GDF_TEST_FRAME_BOUNDARY_SIZE) +
                      b->tile_left;
          const int mbmi_idx = get_mi_grid_idx(
              &cm->mi_params,
              AVMMIN(i_max - 1, (i_min + GDF_TEST_STRIPE_OFF)) >>
                  MI_SIZE_LOG2,
              j_min >> MI_SIZE_LOG2);
          int use_gdf_local =
              cm->mi_params.mi_grid_base[mbmi_idx]->local_gdf_mode;
          use_gdf_local &=
              gdf_block_adjust_and_validate(&i_min, &i_max, &j_min, &j_max);
          if ((cm->gdf_info.gdf_mode == 1 ||
               cm->gdf_info.gdf_block_flags[b->blk_idx]) &&
              use_gdf_local) {
            const int bru_blk_skip = !bru_is_sb_active(
                cm, j_min >> MI_SIZE_LOG2,
                AVMMIN(i_max - 1, (i_min + GDF_TEST_STRIPE_OFF)) >>
                    MI_SIZE_LOG2);
            if (bru_blk_skip) {
              out->fail_blk = b->blk_idx;
              out->fail_i = i_min;
              out->fail_j = j_min;
              return 1;
            }
          }
        }
      }
    }
  }
  return 0;
}

static int gdf_validate_block_worker(void *arg1, void *arg2) {
  (void)arg2;
  GdfBlockValidateQueue *vq = (GdfBlockValidateQueue *)arg1;
  while (!__atomic_load_n(&vq->failed, __ATOMIC_ACQUIRE)) {
    const int begin =
        __atomic_fetch_add(&vq->next_block, 1, __ATOMIC_RELAXED);
    if (begin >= vq->num_blocks) break;
    const int end = AVMMIN(begin + 1, vq->num_blocks);
    GdfBlockFailureInfo local = { -1, -1, -1 };
    if (gdf_validate_block_range(vq->cm, vq->blocks, begin, end, &local)) {
      int expected = 0;
      if (__atomic_compare_exchange_n(&vq->failed, &expected, 1, 0,
                                      __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        vq->fail_blk = local.fail_blk;
        vq->fail_i = local.fail_i;
        vq->fail_j = local.fail_j;
      }
      break;
    }
  }
  return 1;
}

static int gdf_apply_precheck_errors(AV2_COMMON *cm,
                                     const GdfBlockUnit *blocks,
                                     int num_blocks, AVxWorker *workers,
                                     int nworkers, int *fail_blk,
                                     int *fail_i, int *fail_j) {
  if (!cm->bru.enabled || num_blocks <= 0) return 0;
  GdfBlockValidateQueue vq;
  memset(&vq, 0, sizeof(vq));
  vq.cm = cm;
  vq.blocks = blocks;
  vq.num_blocks = num_blocks;
  vq.next_block = 0;
  vq.failed = 0;
  vq.fail_blk = -1;
  vq.fail_i = -1;
  vq.fail_j = -1;
  int active =
      (workers != NULL && nworkers > 1) ? AVMMIN(nworkers, num_blocks) : 1;
  if (active > 1) {
    active = AVMMIN(active, av2_lfmt_team_width());
  }
  if (active > 1) {
    const AVxWorkerInterface *const winterface = avm_get_worker_interface();
    for (int i = 1; i < active; ++i) {
      AVxWorker *const worker = &workers[i - 1];
      worker->hook = gdf_validate_block_worker;
      worker->data1 = &vq;
      worker->data2 = NULL;
      av2_lfmt_launch(worker);
    }
    av2_lfmt_team_end();
    gdf_validate_block_worker(&vq, NULL);
    for (int i = 1; i < active; ++i) {
      if (!winterface->sync(&workers[i - 1])) {
        assert(0 && "GDF validate worker failed");
      }
    }
  } else {
    gdf_validate_block_worker(&vq, NULL);
  }
  if (vq.failed) {
    if (fail_blk) *fail_blk = vq.fail_blk;
    if (fail_i) *fail_i = vq.fail_i;
    if (fail_j) *fail_j = vq.fail_j;
    return 1;
  }
  return 0;
}

static void gdf_filter_frame_jobs(AV2_COMP *cpi, AV2_COMMON *cm,
                                  GdfStripeBuf *bufs, int num_bufs) {
  if (gdf_frame_not_filtered(cm)) return;
  GdfBlockRow *rows;
  CHECK_MEM_ERROR(
      cm, rows,
      (GdfBlockRow *)avm_malloc(gdf_max_block_rows(cm) * sizeof(*rows)));
  const int num_rows = gdf_get_block_rows(cm, 0, rows);
  gdf_run_jobs(cpi, bufs, num_bufs, rows, num_rows, NULL);
  avm_free(rows);
}

static void gdf_filter_frame_lfmt(AV2_COMP *cpi, AV2_COMMON *cm,
                                  GdfStripeBuf *bufs, int num_bufs) {
  if (gdf_frame_not_filtered(cm)) return;
  const int lfmt_threads = av2_lfmt_num_workers(cpi);
  if (lfmt_threads <= 1 || cm->features.has_lossless_segment ||
      cpi->gdf_worker_info == NULL ||
      cpi->gdf_worker_info_num < lfmt_threads) {
    gdf_filter_frame_jobs(cpi, cm, bufs, num_bufs);
    return;
  }
  GdfBlockUnit *blocks = NULL;
  const int num_blocks = gdf_collect_blocks(cm, NULL, 0, &blocks);
  if (blocks == NULL || num_blocks <= 0) {
    avm_free(blocks);
    gdf_filter_frame_jobs(cpi, cm, bufs, num_bufs);
    return;
  }
  AVxWorker *workers = av2_lfmt_pool_get(cpi, lfmt_threads);
  if (workers == NULL) {
    avm_free(blocks);
    gdf_filter_frame_jobs(cpi, cm, bufs, num_bufs);
    return;
  }
  int fail_blk = -1, fail_i = -1, fail_j = -1;
  if (gdf_apply_precheck_errors(cm, blocks, num_blocks, workers, lfmt_threads,
                                &fail_blk, &fail_i, &fail_j)) {
    av2_lfmt_team_end();
    avm_free(blocks);
    gdf_filter_frame_jobs(cpi, cm, bufs, num_bufs);
    return;
  }
  av2_lfmt_team_end();
  workers = av2_lfmt_pool_get(cpi, lfmt_threads);
  if (workers == NULL) {
    avm_free(blocks);
    gdf_filter_frame_jobs(cpi, cm, bufs, num_bufs);
    return;
  }
  GdfApplyCtx *ctxs =
      (GdfApplyCtx *)avm_malloc((size_t)lfmt_threads * sizeof(*ctxs));
  if (ctxs == NULL) {
    av2_lfmt_team_end();
    avm_free(blocks);
    gdf_filter_frame_jobs(cpi, cm, bufs, num_bufs);
    return;
  }
  const int bit_depth = cm->cur_frame->buf.bit_depth;
  const int pxl_max = (1 << bit_depth) - 1;
  const int pxl_shift =
      GDF_TEST_INP_PREC - AVMMIN(bit_depth, GDF_TEST_INP_PREC);
  const int err_shift =
      GDF_RDO_SCALE_NUM_LOG2 + GDF_TEST_INP_PREC - bit_depth;
  const int ref_dst_idx = gdf_get_ref_dst_idx(cm);
  const int qp_idx_min = gdf_get_qp_idx_base(cm) + cm->gdf_info.gdf_pic_qp_idx;
  const int qp_idx_max_plus_1 = qp_idx_min + 1;
  const int scale_val = cm->gdf_info.gdf_pic_scale_idx + 1;
  uint16_t *const rec_pnt = cm->cur_frame->buf.buffers[AVM_PLANE_Y];
  const int rec_stride = cm->cur_frame->buf.y_stride;
  int next_block = 0;
  for (int t = 0; t < lfmt_threads; ++t) {
    GdfApplyCtx *c = &ctxs[t];
    memset(c, 0, sizeof(*c));
    c->cm = cm;
    c->gi = &cpi->gdf_worker_info[t];
    c->blocks = blocks;
    c->num_blocks = num_blocks;
    c->nthreads = lfmt_threads;
    c->bit_depth = bit_depth;
    c->pxl_max = pxl_max;
    c->pxl_shift = pxl_shift;
    c->err_shift = err_shift;
    c->ref_dst_idx = ref_dst_idx;
    c->qp_idx_min = qp_idx_min;
    c->qp_idx_max_plus_1 = qp_idx_max_plus_1;
    c->scale_val = scale_val;
    c->rec_pnt = rec_pnt;
    c->rec_stride = rec_stride;
    c->next_block = &next_block;
  }
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  const int active = AVMMIN(lfmt_threads, av2_lfmt_team_width());
  for (int i = 0; i < lfmt_threads; ++i) ctxs[i].nthreads = active;
  for (int i = 1; i < active; ++i) {
    AVxWorker *const worker = &workers[i - 1];
    worker->hook = gdf_apply_worker_hook;
    worker->data1 = &ctxs[i];
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  gdf_apply_worker_hook(&ctxs[0], NULL);
  for (int i = 1; i < active; ++i) {
    if (!winterface->sync(&workers[i - 1])) {
      assert(0 && "AV2_LFMT GDF apply worker failed");
    }
  }
  avm_free(ctxs);
  avm_free(blocks);
}

typedef struct {
  const uint16_t *rec_ptr;
  int rec_stride;
  uint16_t *pad_ptr;
  int input_stride;
  int top_buf;
  int rec_width;
  int diff_bit_depth;
  int row_start;
  int row_end;
} GdfGuideCopyCtx;

static int gdf_guide_copy_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  gdf_lfmt_qos();
  const GdfGuideCopyCtx *ctx = (const GdfGuideCopyCtx *)arg1;
  const int input_stride = ctx->input_stride;
  const int top_buf = ctx->top_buf;
  const int rec_width = ctx->rec_width;
  const int diff_bit_depth = ctx->diff_bit_depth;
  for (int i = ctx->row_start; i < ctx->row_end; ++i) {
    const uint16_t *const src_row = ctx->rec_ptr + i * ctx->rec_stride;
    uint16_t *const dst_row = ctx->pad_ptr +
                              (i + top_buf) * input_stride +
                              GDF_TEST_EXTRA_HOR_BORDER;
    if (diff_bit_depth > 0) {
      for (int j = 0; j < rec_width; ++j) {
        dst_row[j] = (uint16_t)(src_row[j] >> diff_bit_depth);
      }
    } else {
      memcpy(dst_row, src_row, sizeof(uint16_t) * rec_width);
    }
  }
  return 1;
}

static void gdf_copy_guided_frame_lfmt(AV2_COMP *cpi, AV2_COMMON *cm) {
  const int lfmt_threads = av2_lfmt_num_workers(cpi);
  const int rec_height = cm->cur_frame->buf.y_height;
  if (lfmt_threads <= 1 || rec_height < 2) {
    gdf_copy_guided_frame(cm);
    return;
  }
  const int bands = AVMMIN(lfmt_threads, rec_height);
  AVxWorker *const workers = av2_lfmt_pool_get(cpi, bands);
  if (workers == NULL) {
    gdf_copy_guided_frame(cm);
    return;
  }
  const int rec_width = cm->cur_frame->buf.y_width;
  const int rec_stride = cm->cur_frame->buf.y_stride;
  const int top_buf = GDF_TEST_EXTRA_VER_BORDER;
  const int bot_buf = GDF_TEST_EXTRA_VER_BORDER;
  const int input_stride =
      (((rec_width + GDF_TEST_STRIPE_SIZE) >> 4) << 4) + 16;
  cm->gdf_info.inp_stride = input_stride;
  const size_t inp_size =
      (size_t)(top_buf + rec_height + bot_buf + 4) * input_stride;
  if (cm->gdf_info.inp_pad_ptr == NULL ||
      inp_size > cm->gdf_info.alloc_inp_size) {
    avm_free(cm->gdf_info.inp_pad_ptr);
    cm->gdf_info.inp_pad_ptr = NULL;
    cm->gdf_info.alloc_inp_size = 0;
    CHECK_MEM_ERROR(cm, cm->gdf_info.inp_pad_ptr,
                    (uint16_t *)avm_memalign(32, inp_size * sizeof(uint16_t)));
    cm->gdf_info.alloc_inp_size = inp_size;
  }
  uint16_t *const pad_ptr = cm->gdf_info.inp_pad_ptr;
  cm->gdf_info.inp_ptr =
      pad_ptr + top_buf * input_stride + GDF_TEST_EXTRA_HOR_BORDER;
  const int bit_depth = cm->cur_frame->buf.bit_depth;
  const int diff_bit_depth =
      bit_depth > GDF_TEST_INP_PREC ? bit_depth - GDF_TEST_INP_PREC : 0;
  const uint16_t *const rec_ptr = cm->cur_frame->buf.buffers[AVM_PLANE_Y];
  GdfGuideCopyCtx ctxs[MAX_NUM_THREADS];
  for (int b = 0; b < bands; ++b) {
    GdfGuideCopyCtx *c = &ctxs[b];
    c->rec_ptr = rec_ptr;
    c->rec_stride = rec_stride;
    c->pad_ptr = pad_ptr;
    c->input_stride = input_stride;
    c->top_buf = top_buf;
    c->rec_width = rec_width;
    c->diff_bit_depth = diff_bit_depth;
    c->row_start = (b * rec_height) / bands;
    c->row_end = ((b + 1) * rec_height) / bands;
  }
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 1; i < bands; ++i) {
    AVxWorker *const worker = &workers[i - 1];
    worker->hook = gdf_guide_copy_worker_hook;
    worker->data1 = &ctxs[i];
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  gdf_guide_copy_worker_hook(&ctxs[0], NULL);
  for (int i = 1; i < bands; ++i) {
    if (!winterface->sync(&workers[i - 1])) {
      assert(0 && "AV2_LFMT GDF guide worker failed");
    }
  }
  avm_extend_plane_high(cm->gdf_info.inp_ptr, input_stride, rec_width,
                        rec_height, GDF_TEST_EXTRA_VER_BORDER,
                        GDF_TEST_EXTRA_HOR_BORDER, GDF_TEST_EXTRA_VER_BORDER,
                        GDF_TEST_EXTRA_HOR_BORDER);
}


// Returns at least num_bufs GDF scratch buffers kept in cpi, made again only
// when more are needed or the stride changes.
static GdfStripeBuf *get_gdf_stripe_bufs(AV2_COMP *cpi, int num_bufs) {
  AV2_COMMON *const cm = &cpi->common;
  if (cpi->num_gdf_stripe_bufs < num_bufs ||
      cpi->gdf_stripe_buf_stride != cm->gdf_info.inp_stride) {
    free_gdf_stripe_bufs(cpi);
    CHECK_MEM_ERROR(
        cm, cpi->gdf_stripe_bufs,
        (GdfStripeBuf *)avm_calloc(num_bufs, sizeof(*cpi->gdf_stripe_bufs)));
    cpi->num_gdf_stripe_bufs = num_bufs;
    for (int i = 0; i < num_bufs; ++i)
      gdf_alloc_stripe_buf(cm, &cpi->gdf_stripe_bufs[i]);
    // Set last, so the buffers are made again if an allocation failed.
    cpi->gdf_stripe_buf_stride = cm->gdf_info.inp_stride;
  } else {
    for (int i = 0; i < num_bufs; ++i)
      gdf_clear_stripe_buf(cm, &cpi->gdf_stripe_bufs[i]);
  }
  return cpi->gdf_stripe_bufs;
}

/*!\brief Function to perform rate-distortion optimization for GDF
 *        and then apply the selected GDF parameteres to filter the current
 * frame
 */
void gdf_optimize_frame(AV2_COMP *cpi, AV2_COMMON *cm) {
  init_gdf(cm);
  alloc_gdf_buffers(&cm->gdf_info, cm->cur_frame->buf.y_width);
  const int num_bufs =
      cpi->sf.lpf_sf.enable_gdf_mt ? AVMMAX(cpi->mt_info.num_workers, 1) : 1;
  GdfStripeBuf *bufs = get_gdf_stripe_bufs(cpi, num_bufs);
  gdf_optimizer(cpi, cm, bufs, num_bufs);
#if GDF_VERBOSE
  gdf_print_info(cm, "ENC", cm->current_frame.absolute_poc);
#endif  //
  if (is_gdf_enabled(cm) && !gdf_frame_not_filtered(cm)) {
    gdf_filter_frame_lfmt(cpi, cm, bufs, num_bufs);
  }
}


/*!\brief Banding detection process
 *
 * \ingroup high_level_algo
 */
static void avm_band_search(AV2_COMP *cpi, AV2_COMMON *cm, MACROBLOCKD *xd) {
  Av2BandDetectInfo *const dbi = &cm->band_info;
  int bit_depth = xd->bd;
  int frame_width = xd->plane[0].dst.width;
  int frame_height = xd->plane[0].dst.height;
  if (avm_band_detection_init(dbi, frame_width, frame_height, bit_depth)) {
    avm_band_detection(&cm->cur_frame->buf, cpi->source, dbi, xd,
                       &cpi->band_metadata);

    cpi->band_metadata_present =
        (cpi->band_metadata.coding_banding_present_flag ||
         cpi->band_metadata.source_banding_present_flag);

    avm_band_detection_close(dbi);
  }
}

typedef struct CcsoGuideCtx {
  const YV12_BUFFER_CONFIG *frame;
  uint16_t *ext_rec_y;
  int ext_stride;
  int width;
  int height;
  int nbands;
  int next_band;
} CcsoGuideCtx;

static int ccso_guide_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  CcsoGuideCtx *const ctx = (CcsoGuideCtx *)arg1;
  const int pad = CCSO_PADDING_SIZE;
  for (;;) {
    const int band =
        __atomic_fetch_add(&ctx->next_band, 1, __ATOMIC_RELAXED);
    if (band >= ctx->nbands) break;
    const int y0 = (band * ctx->height) / ctx->nbands;
    const int y1 = ((band + 1) * ctx->height) / ctx->nbands;
    for (int y = y0; y < y1; ++y) {
      const uint16_t *const src_row =
          ctx->frame->y_buffer + (size_t)y * ctx->frame->y_stride;
      uint16_t *const dst_row =
          ctx->ext_rec_y + (size_t)(pad + y) * ctx->ext_stride + pad;
      av2_copy_array(dst_row, src_row, ctx->width);
      avm_memset16(dst_row - pad, dst_row[0], pad);
      avm_memset16(dst_row + ctx->width, dst_row[ctx->width - 1], pad);
    }
    if (y0 == 0 && ctx->height > 0) {
      const uint16_t *const first =
          ctx->ext_rec_y + (size_t)pad * ctx->ext_stride;
      for (int r = 0; r < pad; ++r) {
        memcpy(ctx->ext_rec_y + (size_t)r * ctx->ext_stride, first,
               (size_t)ctx->ext_stride * sizeof(uint16_t));
      }
    }
    if (y1 == ctx->height && ctx->height > 0) {
      const uint16_t *const last =
          ctx->ext_rec_y + (size_t)(pad + ctx->height - 1) * ctx->ext_stride;
      uint16_t *const dst = ctx->ext_rec_y +
                            (size_t)(pad + ctx->height) * ctx->ext_stride;
      for (int r = 0; r < pad; ++r) {
        memcpy(dst + (size_t)r * ctx->ext_stride, last,
               (size_t)ctx->ext_stride * sizeof(uint16_t));
      }
    }
  }
  return 1;
}

typedef struct CcsoGuideRun {
  CcsoGuideCtx ctx;
  int num_workers;
  int launched;
} CcsoGuideRun;

static void ccso_guide_start(CcsoGuideRun *run, AV2_COMP *cpi,
                             const YV12_BUFFER_CONFIG *frame,
                             uint16_t *ext_rec_y) {
  memset(run, 0, sizeof(*run));
  const int pad = CCSO_PADDING_SIZE;
  const int width = frame->y_width;
  const int height = frame->y_height;
  if (width <= 0 || height <= 0) return;
  run->ctx.frame = frame;
  run->ctx.ext_rec_y = ext_rec_y;
  run->ctx.ext_stride = width + (pad << 1);
  run->ctx.width = width;
  run->ctx.height = height;
  run->ctx.next_band = 0;
  const MultiThreadInfo *const mt_info = &cpi->mt_info;
  int workers_to_use =
      (mt_info->workers != NULL && mt_info->num_workers > 0)
          ? AVMMIN(mt_info->num_workers, MAX_NUM_THREADS)
          : 0;
  if (workers_to_use > height) workers_to_use = height;
  run->ctx.nbands = AVMMAX(1, AVMMIN(height, workers_to_use * 2));
  if (workers_to_use > run->ctx.nbands) workers_to_use = run->ctx.nbands;
  run->num_workers = workers_to_use;
  if (workers_to_use > 0) {
    const AVxWorkerInterface *const winterface = avm_get_worker_interface();
    for (int i = 0; i < workers_to_use; ++i) {
      AVxWorker *const worker = &mt_info->workers[i];
      worker->hook = ccso_guide_worker_hook;
      worker->data1 = &run->ctx;
      worker->data2 = NULL;
      winterface->launch(worker);
    }
    run->launched = 1;
  } else {
    ccso_guide_worker_hook(&run->ctx, NULL);
  }
}

static void ccso_guide_finish(CcsoGuideRun *run, AV2_COMP *cpi) {
  if (!run->launched) return;
  AVxWorker *const workers = cpi->mt_info.workers;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  int had_error = 0;
  for (int i = 0; i < run->num_workers; ++i) {
    had_error |= !winterface->sync(&workers[i]);
  }
  if (had_error) {
    avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                       "CCSO guide extraction worker failed");
  }
  run->launched = 0;
}

/*!\brief Select and apply cdef filters and switchable restoration filters
 *
 * \ingroup high_level_algo
 */
static void cdef_restoration_frame(AV2_COMP *cpi, AV2_COMMON *cm,
                                   MACROBLOCKD *xd, int use_restoration,
                                   int use_cdef, int use_gdf) {
  uint16_t *ext_rec_y = NULL;
  const int use_ccso =
      !cm->features.coded_lossless && !cm->bru.frame_inactive_flag &&
      !cm->bridge_frame_info.is_bridge_frame && cm->seq_params.enable_ccso;
  const int num_planes = av2_num_planes(cm);
  MultiThreadInfo *const mt_info = &cpi->mt_info;

  av2_setup_dst_planes(xd->plane, &cm->cur_frame->buf, 0, 0, 0, num_planes,
                       NULL);
  CcsoGuideRun guide_run;
  int guide_pending = 0;
  memset(&guide_run, 0, sizeof(guide_run));
  if (use_ccso) {
    const int ccso_stride = xd->plane[AVM_PLANE_Y].dst.width;
    const int ccso_height = xd->plane[AVM_PLANE_Y].dst.height;
    const int ccso_stride_ext = ccso_stride + (CCSO_PADDING_SIZE << 1);
    const int ccso_height_ext = ccso_height + (CCSO_PADDING_SIZE << 1);
    const size_t ext_rec_y_size = (size_t)ccso_stride_ext * ccso_height_ext;
    if (ext_rec_y_size > cpi->ccso_ext_rec_y_size) {
      cpi->ccso_ext_rec_y_size = 0;
      avm_free(cpi->ccso_ext_rec_y);
      CHECK_MEM_ERROR(
          cm, cpi->ccso_ext_rec_y,
          avm_malloc(sizeof(*cpi->ccso_ext_rec_y) * ext_rec_y_size));
      cpi->ccso_ext_rec_y_size = ext_rec_y_size;
    }
    ext_rec_y = cpi->ccso_ext_rec_y;
    const int lfmt_threads = av2_lfmt_num_workers(cpi);
    const int can_overlap = use_cdef && lfmt_threads > 1;
    ccso_guide_start(&guide_run, cpi, &cm->cur_frame->buf, ext_rec_y);
    if (can_overlap && guide_run.launched) {
      guide_pending = 1;
    } else {
      ccso_guide_finish(&guide_run, cpi);
    }
  }

  use_gdf = (use_gdf & is_allow_gdf(cm));
  if (!use_gdf) {
    cm->gdf_info.gdf_mode = 0;
  }
  const int num_workers = mt_info->num_workers;
  // Threads for the CDEF search and filtering, and for the CCSO filtering.
  const int cdef_num_workers = cpi->sf.lpf_sf.enable_cdef_mt ? num_workers : 1;
  const int ccso_num_workers = cpi->sf.lpf_sf.enable_ccso_mt ? num_workers : 1;
  if (use_restoration)
    av2_loop_restoration_save_boundary_lines(&cm->cur_frame->buf, cm, 0);
  else {
    if (use_gdf) save_tile_row_boundary_lines(&cm->cur_frame->buf, 0, cm, 0);
  }
  if (use_cdef) {
#if CONFIG_COLLECT_COMPONENT_TIMING
    start_timing(cpi, cdef_time);
#endif
    // Find CDEF parameters
    av2_cdef_search(cpi, &cm->cur_frame->buf, cpi->source, cm, xd,
#if CONFIG_ENTROPY_STATS
                    &cpi->td,
#endif  // CONFIG_ENTROPY_STATS
                    cpi->sf.lpf_sf.cdef_pick_method, cpi->td.mb.rdmult,
                    cpi->sf.lc_sf.bias_against_cdef, mt_info->workers,
                    cdef_num_workers);
    if (guide_pending) {
      // CDEF analysis only reads the reconstruction; fence the guide reader
      // before CDEF application can overwrite pixels.
      ccso_guide_finish(&guide_run, cpi);
      guide_pending = 0;
    }

    // Apply the filter
    if (cm->cdef_info.cdef_frame_enable) {
      if (cdef_num_workers > 1 && mt_info->cdef_worker != NULL &&
          !cm->seq_params.disable_loopfilters_across_tiles) {
        av2_cdef_frame_mt(cm, xd, mt_info->cdef_worker, mt_info->workers,
                          &mt_info->cdef_sync, cdef_num_workers,
                          av2_cdef_init_fb_row_mt);
      } else {
        const int lfmt_threads = av2_lfmt_num_workers(cpi);
        AVxWorker *const lfmt_workers =
            lfmt_threads > 1 ? av2_lfmt_pool_get(cpi, lfmt_threads) : NULL;
        if (lfmt_threads > 1 && lfmt_workers != NULL) {
          extern void av2_cdef_frame_apply_mt_enc(AV2_COMMON * cm,
                                                  MACROBLOCKD * xd,
                                                  AVxWorker * workers,
                                                  int num_threads,
                                                  AV2CdefSync * cdef_sync);
          av2_cdef_frame_apply_mt_enc(cm, xd, lfmt_workers, lfmt_threads,
                                      &mt_info->cdef_sync);
        } else {
          av2_cdef_frame(&cm->cur_frame->buf, cm, xd, av2_cdef_init_fb_row);
        }
      }
    }

#if CONFIG_MISMATCH_DEBUG
    mismatch_record_frame(&cm->cur_frame->buf, num_planes, 1);
#endif

#if CONFIG_COLLECT_COMPONENT_TIMING
    end_timing(cpi, cdef_time);
#endif
  } else {
    cm->cdef_info.cdef_frame_enable = 0;
    // if not use ccso, need to init
    cm->ccso_info.ccso_frame_flag = false;
    for (int plane = AVM_PLANE_Y; plane < num_planes; ++plane) {
      cm->cur_frame->ccso_info.ccso_enable[plane] = false;
      cm->ccso_info.ccso_enable[plane] = false;
      cm->ccso_info.sb_reuse_ccso[plane] = false;
      cm->ccso_info.reuse_ccso[plane] = false;
    }
  }

  if (use_ccso) {
    if (guide_pending) {
      ccso_guide_finish(&guide_run, cpi);
      guide_pending = 0;
    }
    av2_setup_dst_planes(xd->plane, &cm->cur_frame->buf, 0, 0, 0, num_planes,
                         NULL);

    const int ccso_stride = xd->plane[AVM_PLANE_Y].dst.width;
    for (int plane = AVM_PLANE_Y; plane < num_planes; ++plane) {
      const size_t plane_size =
          (size_t)xd->plane[plane].dst.height * ccso_stride;
      if (plane_size > cpi->ccso_uv_size[plane]) {
        cpi->ccso_uv_size[plane] = 0;
        avm_free(cpi->ccso_rec_uv[plane]);
        CHECK_MEM_ERROR(
            cm, cpi->ccso_rec_uv[plane],
            avm_malloc(sizeof(*cpi->ccso_rec_uv[plane]) * plane_size));
        avm_free(cpi->ccso_org_uv[plane]);
        CHECK_MEM_ERROR(
            cm, cpi->ccso_org_uv[plane],
            avm_malloc(sizeof(*cpi->ccso_org_uv[plane]) * plane_size));
        cpi->ccso_uv_size[plane] = plane_size;
      }
    }
    extern void av2_ccso_stage_planes_lfmt(AV2_COMP *cpi, AV2_COMMON *cm,
                                           MACROBLOCKD *xd);
    av2_ccso_stage_planes_lfmt(cpi, cm, xd);
    av2_ccso_search(cpi, ext_rec_y, cpi->ccso_rec_uv, cpi->ccso_org_uv,
                    cpi->error_resilient_frame_seen);
    if (ccso_num_workers > 1 &&
        !cm->seq_params.disable_loopfilters_across_tiles) {
      av2_ccso_frame_mt(&cm->cur_frame->buf, cm, xd, mt_info->workers,
                        ccso_num_workers, ext_rec_y, &mt_info->ccso_sync);
    } else {
      extern void av2_ccso_apply_frame_lfmt(AV2_COMP *cpi,
                                            YV12_BUFFER_CONFIG *frame,
                                            MACROBLOCKD *xd,
                                            const uint16_t *ext_rec_y);
      av2_ccso_apply_frame_lfmt(cpi, &cm->cur_frame->buf, xd, ext_rec_y);
    }
#if CONFIG_MISMATCH_DEBUG
    mismatch_record_frame(&cm->cur_frame->buf, num_planes, 2);
#endif
  }

  if (use_gdf) {
    gdf_copy_guided_frame_lfmt(cpi, cm);
  }

#if CONFIG_COLLECT_COMPONENT_TIMING
  start_timing(cpi, loop_restoration_time);
#endif

  if (use_restoration)
    av2_loop_restoration_save_boundary_lines(&cm->cur_frame->buf, cm, 1);
  else {
    if (use_gdf) save_tile_row_boundary_lines(&cm->cur_frame->buf, 0, cm, 1);
  }
  if (use_restoration) {
    av2_pick_filter_restoration(cpi->source, cpi);
    if (cm->rst_info[0].frame_restoration_type != RESTORE_NONE ||
        cm->rst_info[1].frame_restoration_type != RESTORE_NONE ||
        cm->rst_info[2].frame_restoration_type != RESTORE_NONE) {
      if (num_workers > 1 && !cm->seq_params.disable_loopfilters_across_tiles)
        av2_loop_restoration_filter_frame_mt_enc(
            &cm->cur_frame->buf, cm, 0, mt_info->workers, num_workers,
            &mt_info->lr_row_sync, &cpi->lr_ctxt);
      else
        av2_loop_restoration_filter_frame(&cm->cur_frame->buf, cm, 0,
                                          &cpi->lr_ctxt);
    }
#if CONFIG_MISMATCH_DEBUG
    mismatch_record_frame(&cm->cur_frame->buf, num_planes, 3);
#endif
  } else {
    cm->rst_info[0].frame_restoration_type = RESTORE_NONE;
    cm->rst_info[1].frame_restoration_type = RESTORE_NONE;
    cm->rst_info[2].frame_restoration_type = RESTORE_NONE;
  }

  if (use_gdf) {
    gdf_optimize_frame(cpi, cm);
#if CONFIG_MISMATCH_DEBUG
    mismatch_record_frame(&cm->cur_frame->buf, num_planes, 4);
#endif
  }

#if CONFIG_COLLECT_COMPONENT_TIMING
  end_timing(cpi, loop_restoration_time);
#endif
}

// Reconstruct the QP state that the decoder will derive from the bitstream.
// The tile-local superblock recurrence is short and ordered, while writing the
// effective quantizers into every leaf MBMI touches the whole grid. Record the
// per-SB recurrence result in a first pass, then fan the leaf propagation out
// over the shared loop-filter worker pool. Partition trees never cross SB
// boundaries, so each SB owns disjoint MB_MODE_INFO leaves.
typedef struct SyncDeltaQSb {
  int mi_row;
  int mi_col;
  int row_end;
  int col_end;
  int base_qindex;
} SyncDeltaQSb;

typedef struct SyncDeltaQJob {
  const SyncDeltaQSb *sbs;
  int num_sbs;
  int next_sb;
  AV2_COMMON *cm;
} SyncDeltaQJob;

static void sync_delta_q_leaf_sb(const AV2_COMMON *const cm,
                                 const SyncDeltaQSb *const sb) {
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  for (int leaf_row = sb->mi_row; leaf_row < sb->row_end; ++leaf_row) {
    for (int leaf_col = sb->mi_col; leaf_col < sb->col_end; ++leaf_col) {
      MB_MODE_INFO *const leaf_mbmi =
          mi_params->mi_grid_base[leaf_row * mi_params->mi_stride + leaf_col];
      if (leaf_mbmi == NULL) continue;
      const int seg_qindex =
          av2_get_qindex(&cm->seg, leaf_mbmi->segment_id, sb->base_qindex,
                         cm->seq_params.bit_depth);
      get_qindex_with_offsets(cm, seg_qindex, leaf_mbmi->final_qindex_dc,
                              leaf_mbmi->final_qindex_ac);
    }
  }
}

static int sync_delta_q_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  SyncDeltaQJob *const job = (SyncDeltaQJob *)arg1;
  const int chunk = 2;
  for (;;) {
    const int begin = __atomic_fetch_add(&job->next_sb, chunk, __ATOMIC_RELAXED);
    if (begin >= job->num_sbs) break;
    const int end = AVMMIN(begin + chunk, job->num_sbs);
    for (int i = begin; i < end; ++i) {
      sync_delta_q_leaf_sb(job->cm, &job->sbs[i]);
    }
  }
  return 1;
}

static void sync_delta_q_for_loop_filter(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const DeltaQInfo *const delta_q_info = &cm->delta_q_info;
  if (!delta_q_info->delta_q_present_flag) return;

  const int max_qindex = cm->seq_params.bit_depth == AVM_BITS_8 ? MAXQ_8_BITS
                         : cm->seq_params.bit_depth == AVM_BITS_10
                             ? MAXQ_10_BITS
                             : MAXQ;
  CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int mib_size = cm->mib_size;
  const int sb_rows = (mi_params->mi_rows + mib_size - 1) / mib_size;
  const int sb_cols = (mi_params->mi_cols + mib_size - 1) / mib_size;
  const int max_sbs = (sb_rows + 1) * (sb_cols + 1);
  SyncDeltaQSb *sbs = NULL;
  if (max_sbs > 0) {
    CHECK_MEM_ERROR(cm, sbs, avm_malloc((size_t)max_sbs * sizeof(*sbs)));
  }
  int num_sbs = 0;

  for (int tile_row = 0; tile_row < cm->tiles.rows; ++tile_row) {
    TileInfo tile_info;
    av2_tile_set_row(&tile_info, cm, tile_row);
    for (int tile_col = 0; tile_col < cm->tiles.cols; ++tile_col) {
      av2_tile_set_col(&tile_info, cm, tile_col);
      int current_base_qindex = cm->quant_params.base_qindex;

      for (int mi_row = tile_info.mi_row_start; mi_row < tile_info.mi_row_end;
           mi_row += mib_size) {
        for (int mi_col = tile_info.mi_col_start; mi_col < tile_info.mi_col_end;
             mi_col += mib_size) {
          const int mi_index = mi_row * mi_params->mi_stride + mi_col;
          MB_MODE_INFO *const mbmi = mi_params->mi_grid_base[mi_index];
          if (mbmi == NULL) continue;

          const BLOCK_SIZE bsize = mbmi->sb_type[PLANE_TYPE_Y];
          const int skip = mbmi->skip_txfm[0];
          const int super_block_upper_left =
              ((mi_row & (mib_size - 1)) == 0) &&
              ((mi_col & (mib_size - 1)) == 0);
          // Delta-q syntax is written only by the upper-left leaf of an SB. A
          // full-SB skip does not signal delta-q, so the decoder keeps the
          // previous current_base_qindex for that SB.
          const int syntax_present =
              (bsize != cm->sb_size || skip == 0) && super_block_upper_left;

          if (syntax_present) {
            const int reduced_delta_qindex =
                (mbmi->current_qindex - current_base_qindex) /
                delta_q_info->delta_q_res;
            current_base_qindex =
                clamp(current_base_qindex +
                          reduced_delta_qindex * delta_q_info->delta_q_res,
                      1, max_qindex);
          }

          SyncDeltaQSb *const rec = &sbs[num_sbs++];
          rec->mi_row = mi_row;
          rec->mi_col = mi_col;
          rec->row_end = AVMMIN(mi_row + mib_size, tile_info.mi_row_end);
          rec->col_end = AVMMIN(mi_col + mib_size, tile_info.mi_col_end);
          rec->base_qindex = current_base_qindex;
        }
      }
    }
  }

  if (num_sbs > 0) {
    SyncDeltaQJob job;
    job.sbs = sbs;
    job.num_sbs = num_sbs;
    job.next_sb = 0;
    job.cm = cm;
    const int lfmt_threads = av2_lfmt_num_workers(cpi);
    int lanes = AVMMIN(lfmt_threads, (num_sbs + 1) / 2);
    AVxWorker *workers = lanes > 1 ? av2_lfmt_pool_get(cpi, lanes) : NULL;
    if (workers != NULL && lanes > 1) {
      const AVxWorkerInterface *const winterface = avm_get_worker_interface();
      for (int i = 1; i < lanes; ++i) {
        AVxWorker *const worker = &workers[i - 1];
        worker->hook = sync_delta_q_worker_hook;
        worker->data1 = &job;
        worker->data2 = NULL;
        winterface->launch(worker);
      }
      sync_delta_q_worker_hook(&job, NULL);
      for (int i = 1; i < lanes; ++i) {
        if (!winterface->sync(&workers[i - 1])) {
          assert(0 && "AV2_LFMT delta-q worker failed");
        }
      }
    } else {
      sync_delta_q_worker_hook(&job, NULL);
    }
  }
  avm_free(sbs);
}

/*!\brief Select and apply in-loop deblocking filters, cdef filters, and
 * restoration filters
 *
 * \ingroup high_level_algo
 */
static void loopfilter_frame(AV2_COMP *cpi, AV2_COMMON *cm) {
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  const int num_workers = mt_info->num_workers;
  const int num_planes = av2_num_planes(cm);
  MACROBLOCKD *xd = &cpi->td.mb.e_mbd;

  assert(IMPLIES(is_lossless_requested(&cpi->oxcf.rc_cfg),
                 cm->features.coded_lossless && cm->features.all_lossless));

  const int use_loopfilter = !cm->features.coded_lossless &&
                             !cm->bru.frame_inactive_flag &&
                             cpi->oxcf.tool_cfg.enable_deblocking;
  const int use_cdef =
      cm->seq_params.enable_cdef && !cm->bru.frame_inactive_flag &&
      !cm->bridge_frame_info.is_bridge_frame && !cm->features.coded_lossless;
  const int use_gdf =
      cm->seq_params.enable_gdf && !cm->bru.frame_inactive_flag &&
      !cm->bridge_frame_info.is_bridge_frame && !cm->features.all_lossless;
  const int use_restoration =
      cm->seq_params.enable_restoration && !cm->bru.frame_inactive_flag &&
      !cm->bridge_frame_info.is_bridge_frame && !cm->features.all_lossless;

  struct loopfilter *lf = &cm->lf;

#if CONFIG_COLLECT_COMPONENT_TIMING
  start_timing(cpi, loop_filter_time);
#endif
  if (use_loopfilter) {
    avm_clear_system_state();
    av2_pick_filter_level(cpi->source, cpi, cpi->sf.lpf_sf.lpf_pick);
  } else {
    lf->apply_deblocking_filter[0] = 0;
    lf->apply_deblocking_filter[1] = 0;
  }
  cpi->cur_mfh_params.mfh_apply_deblocking_filter[0] =
      lf->apply_deblocking_filter[0];
  cpi->cur_mfh_params.mfh_apply_deblocking_filter[1] =
      lf->apply_deblocking_filter[1];
  cpi->cur_mfh_params.mfh_apply_deblocking_filter[2] =
      lf->apply_deblocking_filter_u;
  cpi->cur_mfh_params.mfh_apply_deblocking_filter[3] =
      lf->apply_deblocking_filter_v;
  if (lf->apply_deblocking_filter[0] || lf->apply_deblocking_filter[1]) {
    if (num_workers > 1)
      av2_loop_filter_frame_mt_enc(&cm->cur_frame->buf, cm, xd, 0, num_planes, 0,
                               mt_info->workers, num_workers,
                               &mt_info->lf_row_sync);
    else
      av2_loop_filter_frame(&cm->cur_frame->buf, cm, xd, 0, num_planes, 0);
#if CONFIG_MISMATCH_DEBUG
    mismatch_record_frame(&cm->cur_frame->buf, num_planes, 0);
#endif
  }
#if CONFIG_COLLECT_COMPONENT_TIMING
  end_timing(cpi, loop_filter_time);
#endif

  cdef_restoration_frame(cpi, cm, xd, use_restoration, use_cdef, use_gdf);
}

/*!\brief If the error resilience mode is turned on in the encoding, for frames
 * following the error resilient frame, use the last encoded frame as the
 * primary reference frame.
 *
 * \ingroup high_level_algo
 */
static void set_primary_ref_frame_for_error_resilient(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const int intra_only = cm->current_frame.frame_type == KEY_FRAME ||
                         cm->current_frame.frame_type == INTRA_ONLY_FRAME;
  if (intra_only) {
    cpi->error_resilient_frame_seen = 0;
  } else if (cm->current_frame.frame_type == S_FRAME) {
    cpi->error_resilient_frame_seen = 1;
  }

  // The error resilient frame always use PRIMARY_REF_NONE. This is already
  // handled.
  if (cm->current_frame.frame_type == S_FRAME) return;
  if (cm->features.primary_ref_frame == PRIMARY_REF_NONE) return;

  if (cpi->error_resilient_frame_seen) {
    cm->features.primary_ref_frame = PRIMARY_REF_NONE;

    // Find the last encoded frame, and use it as the primary ref frame.
    const int n_refs = cm->ref_frames_info.num_total_refs;
    const RefFrameMapPair *ref_frame_map_pairs = cm->ref_frame_map_pairs;
    int i;

    for (i = 0; i < n_refs; i++) {
      // Get reference frame buffer
      RefFrameMapPair cur_ref =
          ref_frame_map_pairs[get_ref_frame_map_idx(cm, i)];
      if (cur_ref.ref_frame_restricted) continue;
      if (cur_ref.ref_frame_for_inference == -1) continue;
      if (cur_ref.frame_type != INTER_FRAME) continue;

      if (cur_ref.disp_order == cpi->last_encoded_frame_order_hint) {
        cm->features.primary_ref_frame = i;
        break;
      }
    }
    cpi->signal_primary_ref_frame = cm->features.primary_ref_frame !=
                                    cm->features.derived_primary_ref_frame;
    if (cpi->signal_primary_ref_frame) {
      int tmp_ref_frame[2];
      choose_primary_secondary_ref_frame(cm, tmp_ref_frame, 1);
      cm->features.derived_primary_ref_frame = tmp_ref_frame[0];
      cm->features.derived_secondary_ref_frame = tmp_ref_frame[1];
    }
    if (cm->features.primary_ref_frame == PRIMARY_REF_NONE)
      av2_setup_past_independence(cm);
  }
}

// Select the last encoded inter reference frame as primary_ref_frame,
// falling back to the first valid inter reference frame.
static int get_last_encoded_inter_ref(const AV2_COMP *cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  int first_valid_inter_ref = PRIMARY_REF_NONE;
  for (int i = 0; i < cm->ref_frames_info.num_total_refs; ++i) {
    const RefFrameMapPair ref_i =
        cm->ref_frame_map_pairs[get_ref_frame_map_idx(cm, i)];
    if (ref_i.ref_frame_restricted || ref_i.ref_frame_for_inference == -1 ||
        ref_i.frame_type != INTER_FRAME ||
        (cm->bru.enabled && cm->bru.update_ref_idx == i)) {
      continue;
    }
    if (first_valid_inter_ref == PRIMARY_REF_NONE) {
      first_valid_inter_ref = i;
    }
    if (ref_i.disp_order == cpi->last_encoded_frame_order_hint) {
      return i;
    }
  }
  return first_valid_inter_ref;
}

/*!\brief Set the primary reference frame before encoding a frame.
 *
 * \ingroup high_level_algo
 */
static void set_primary_ref_frame(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  cpi->signal_primary_ref_frame = 0;
  // Got the derived_primary_ref_frame.
  int tmp_ref_frame[2] = { 0 };
  choose_primary_secondary_ref_frame(cm, tmp_ref_frame, 0);
  cm->features.derived_primary_ref_frame = tmp_ref_frame[0];
  cm->features.derived_secondary_ref_frame = tmp_ref_frame[1];
  // The primary_ref_frame can be set to other refs other than the derived
  // one. If that is needed, disable primary_ref_frame search.
  cm->features.primary_ref_frame = cm->features.derived_primary_ref_frame;
  if (cpi->sf.rt_sf.disable_primary_ref_frame_search &&
      cm->features.derived_primary_ref_frame != PRIMARY_REF_NONE) {
    const int ref = get_last_encoded_inter_ref(cpi);
    if (ref != PRIMARY_REF_NONE) {
      cm->features.primary_ref_frame = ref;
    }
  }
  if (cpi->ext_flags.use_primary_ref_none) {
    cm->features.primary_ref_frame = PRIMARY_REF_NONE;
  }

  // Set primary reference frame while the error resilience mode is turned on.
  set_primary_ref_frame_for_error_resilient(cpi);

  if (cm->features.primary_ref_frame !=
      cm->features.derived_primary_ref_frame) {
    cpi->signal_primary_ref_frame = 1;
    choose_primary_secondary_ref_frame(cm, tmp_ref_frame, 1);
    cm->features.derived_primary_ref_frame = tmp_ref_frame[0];
    cm->features.derived_secondary_ref_frame = tmp_ref_frame[1];
  }
}

static void bru_cyclic_refresh_postencode(AV2_COMP *const cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  CYCLIC_REFRESH *const cr = cpi->cyclic_refresh;
  if (cr == NULL) return;
  cr->actual_num_seg1_blocks = 0;
  cr->actual_num_seg2_blocks = 0;
  const bool is_bru_dpb_sync =
      cpi->sf.rt_sf.rtc_enable_bru && cm->bru.enabled &&
      !cm->bru.frame_inactive_flag && cpi->rc.rtc_bru.dpb_sync_min_q > 0;
  if (cm->bru.total_units > 0 || is_bru_dpb_sync) {
    cr->cnt_zeromv =
        is_bru_dpb_sync
            ? 100
            : (int)(100 * cm->bru.blocks_skipped / cm->bru.total_units);
    const int bd_shift = cm->seq_params.bit_depth - 8;
    const bool is_dup_screen_motion_frame =
        cpi->oxcf.tune_cfg.content == AVM_CONTENT_SCREEN &&
        cpi->rc.frames_since_key > 30 && cpi->rc.frame_source_sad == 0 &&
        cpi->rc.avg_source_sad > ((uint64_t)(64 * 64) << bd_shift);
    if (!is_dup_screen_motion_frame) {
      cr->avg_frame_low_motion =
          (cpi->rc.frames_since_key < 4)
              ? (double)cr->cnt_zeromv
              : (3.0 * cr->avg_frame_low_motion + (double)cr->cnt_zeromv) / 4.0;
    }
  }
}

static void get_non_recode_scaler_params(const AV2_COMMON *cm,
                                         const YV12_BUFFER_CONFIG *unscaled,
                                         InterpFilter *filter_scaler,
                                         int *phase_scaler) {
  *filter_scaler = EIGHTTAP_SMOOTH;
  *phase_scaler = 8;
  // 2:1 scaling.
  if ((cm->width << 1) == unscaled->y_crop_width &&
      (cm->height << 1) == unscaled->y_crop_height) {
    *filter_scaler = BILINEAR;
    // For lower resolutions use eighttap_smooth.
    if (cm->width * cm->height <= 320 * 180) *filter_scaler = EIGHTTAP_SMOOTH;
  } else if ((cm->width << 2) == unscaled->y_crop_width &&
             (cm->height << 2) == unscaled->y_crop_height) {
    // 4:1 scaling.
    *filter_scaler = EIGHTTAP_SMOOTH;
  } else if ((cm->width << 2) == 3 * unscaled->y_crop_width &&
             (cm->height << 2) == 3 * unscaled->y_crop_height) {
    // 4:3 scaling.
    // TODO(jianj): Neon optimization for 4:3 scaling for EIGHTTAP has issues.
    // See aomedia:2766.
    *filter_scaler = BILINEAR;
  }
}

#if CONFIG_TUNE_VMAF
static YV12_BUFFER_CONFIG *scale_vmaf_source_if_required(
    AV2_COMP *cpi, YV12_BUFFER_CONFIG *unscaled, bool is_non_recode) {
  AV2_COMMON *const cm = &cpi->common;
  InterpFilter filter_scaler = EIGHTTAP_REGULAR;
  int phase_scaler = 0;
  if (is_non_recode) {
    get_non_recode_scaler_params(cm, unscaled, &filter_scaler, &phase_scaler);
  }
  return av2_scale_if_required(cm, unscaled, &cpi->scaled_source, filter_scaler,
                               phase_scaler, is_non_recode);
}
#endif

/*!\brief Encode a frame without the recode loop, usually used in one-pass
 * encoding.
 *
 * \ingroup high_level_algo
 *
 * \param[in]    cpi             Top-level encoder structure
 *
 * \return Returns a value to indicate if the encoding is done successfully.
 * \retval #AVM_CODEC_OK
 * \retval #AVM_CODEC_ERROR
 */
static int encode_without_recode(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const QuantizationCfg *const q_cfg = &cpi->oxcf.q_cfg;
  ResizePendingParams *const resize_pending_params =
      &cpi->resize_pending_params;
  const int resize_pending =
      (resize_pending_params->width && resize_pending_params->height &&
       (cpi->common.width != resize_pending_params->width ||
        cpi->common.height != resize_pending_params->height));

  int top_index = 0, bottom_index = 0, q = 0;
  YV12_BUFFER_CONFIG *unscaled = cpi->unscaled_source;
  InterpFilter filter_scaler = EIGHTTAP_SMOOTH;
  int phase_scaler = 0;

  set_size_independent_vars(cpi);
  av2_setup_frame_size(cpi);
  // av2_setup_frame_size() calls av2_get_ref_frames() directly, which skips
  // bru_swap_ref() when enable_explicit_ref_frame_map is 1 and overwrites
  // remapped_ref_idx[]. Re-apply enc_bru_swap_ref() to keep the BRU reference
  // mapping synchronized.
  if (cpi->sf.rt_sf.rtc_enable_bru && cm->bru.enabled &&
      cm->seq_params.enable_explicit_ref_frame_map) {
    enc_bru_swap_ref(cm);
  }
  av2_set_size_dependent_vars(cpi, &q, &bottom_index, &top_index);

  get_non_recode_scaler_params(cm, unscaled, &filter_scaler, &phase_scaler);

  if (cm->current_frame.frame_type == KEY_FRAME) copy_frame_prob_info(cpi);

#if CONFIG_COLLECT_COMPONENT_TIMING
  printf("\n Encoding a frame:");
#endif

  avm_clear_system_state();

  cpi->source = av2_scale_if_required(cm, unscaled, &cpi->scaled_source,
                                      filter_scaler, phase_scaler, true);
  if (frame_is_intra_only(cm) || resize_pending != 0) {
    memset(cpi->consec_zero_mv, 0,
           ((cm->mi_params.mi_rows * cm->mi_params.mi_cols) >> 2) *
               sizeof(*cpi->consec_zero_mv));
  }

  if (cpi->unscaled_last_source != NULL) {
    cpi->last_source = av2_scale_if_required(cm, cpi->unscaled_last_source,
                                             &cpi->scaled_last_source,
                                             filter_scaler, phase_scaler, true);
  }

  // The code below turns across scale references off, which seems unnecessary.
  // So only enable this based on a speed-feature, and if superes_in_recode is
  // not allowed. Also consider dropping this segment completely.
  if (cpi->sf.hl_sf.disable_unequal_scale_refs) {
    const MV_REFERENCE_FRAME golden_frame = get_best_past_ref_index(cm);
    const MV_REFERENCE_FRAME altref_frame = get_furthest_future_ref_index(cm);
    if (golden_frame != NONE_FRAME &&
        cm->ref_frame_flags & (1 << golden_frame)) {
      const YV12_BUFFER_CONFIG *const ref =
          get_ref_frame_yv12_buf(cm, golden_frame);
      if (ref->y_crop_width != cm->width || ref->y_crop_height != cm->height)
        cm->ref_frame_flags ^= (1 << golden_frame);
    }
    if (altref_frame != NONE_FRAME &&
        cm->ref_frame_flags & (1 << altref_frame)) {
      const YV12_BUFFER_CONFIG *const ref =
          get_ref_frame_yv12_buf(cm, altref_frame);
      if (ref->y_crop_width != cm->width || ref->y_crop_height != cm->height)
        cm->ref_frame_flags ^= (1 << altref_frame);
    }
  }

  // For SVC the inter-layer/spatial prediction is not done for newmv
  // (zero_mode is forced), and since the scaled references are only
  // use for newmv search, we can avoid scaling here.
  if (!frame_is_intra_only(cm))
    av2_scale_references(cpi, filter_scaler, phase_scaler, 1);

#if CONFIG_TUNE_VMAF
  if (is_vmaf_tuning_mode(cpi->oxcf.tune_cfg.tuning)) {
    cpi->vmaf_info.original_qindex = q;
    q = av2_get_vmaf_base_qindex(cpi, q);
  }
#endif

  // Check if this high_source_sad (scene/slide change) frame should be
  // encoded at high/max QP, and if so, set the q and adjust some rate
  // control parameters.
  if (cpi->sf.rt_sf.overshoot_detection_cbr == FAST_DETECTION_MAXQ &&
      cpi->rc.high_source_sad) {
    // av2_find_rtc_cbr_bru_slot() disables BRU on high_source_sad frames so
    // av2_encodedframe_overshoot_cbr() does not raise q after BRU region
    // detection has already evaluated target_q.
    assert(!(cpi->sf.rt_sf.rtc_enable_bru && cm->bru.enabled));
    av2_encodedframe_overshoot_cbr(cpi, &q);
  }

  av2_set_quantizer(cpi, q_cfg->qm_minlevel, q_cfg->qm_maxlevel, q,
                    q_cfg->enable_chroma_deltaq);

  set_primary_ref_frame(cpi);

  av2_set_speed_features_qindex_dependent(cpi, cpi->oxcf.speed);

  av2_setup_frame(cpi);

#if CONFIG_TUNE_VMAF
  if (is_vmaf_tuning_mode(cpi->oxcf.tune_cfg.tuning)) {
    av2_set_mb_vmaf_rdmult_scaling(cpi);
  }
#endif

  if (q_cfg->aq_mode == CYCLIC_REFRESH_AQ) {
    if (cpi->sf.rt_sf.rtc_enable_bru && cm->bru.enabled &&
        (cm->bru.frame_inactive_flag || cpi->rc.rtc_bru.dpb_sync_min_q > 0)) {
      // On whole-frame BRU skips or static DPB-slot sync frames, disable
      // segmentation for this frame.
      av2_disable_segmentation(&cm->seg);
      if (cpi->cyclic_refresh != NULL) {
        cpi->cyclic_refresh->counter_encode_maxq_scene_change++;
        const int bd_offset =
            MAXQ_FOR_GIVEN_BIT_DEPTH(cm->seq_params.bit_depth) - MAXQ_8_BITS;
        const int qp_thresh =
            (cpi->oxcf.tune_cfg.content == AVM_CONTENT_SCREEN)
                ? AVMMAX(84 + bd_offset, cpi->rc.best_quality + 4)
                : AVMMAX(63 + bd_offset, cpi->rc.best_quality + 4);
        if (cpi->rc.avg_frame_qindex[INTER_FRAME] < qp_thresh) {
          cpi->cyclic_refresh->apply_cyclic_refresh = 0;
        }
      }
    } else {
      suppress_active_map(cpi);
      av2_cyclic_refresh_setup(cpi);
      av2_apply_active_map(cpi);
    }
  }
  if (cm->seg.enabled) {
    if (!cm->seg.update_data && cm->prev_frame) {
      segfeatures_copy(&cm->seg, &cm->prev_frame->seg);
      cm->seg.enabled = cm->prev_frame->seg.enabled;
    } else {
      av2_calculate_segdata(&cm->seg);
    }
  } else {
    memset(&cm->seg, 0, sizeof(cm->seg));
  }
  cm->seg.enable_ext_seg = cm->seq_params.enable_ext_seg;
  segfeatures_copy(&cm->cur_frame->seg, &cm->seg);
  cm->cur_frame->seg.enabled = cm->seg.enabled;
  // Track per-SB quantizers on every frame when rtc_enable_bru is active (even
  // when cm->bru.enabled == 0 on the current frame), because any frame stored
  // in the DPB can be used as the BRU reference frame 2 frames later (t+2).
  if (cpi->sf.rt_sf.rtc_enable_bru) {
    av2_init_cbr_bru_frame_sb_q(cpi);
  }

#if CONFIG_COLLECT_COMPONENT_TIMING
  start_timing(cpi, av2_encode_frame_time);
#endif

  // Set the motion vector precision based on mv stats from the last coded
  // frame.
  if (!frame_is_intra_only(cm)) {
    av2_pick_and_set_high_precision_mv(cpi, q);
  } else {
    // TODO(chiyotsai@google.com): The frame level mv precision should be set to
    // MV_SUBPEL_NONE for more accurate intrabc search. But doing this right now
    // will cause an unwanted STATS_CHANGED. Fix this upstream instead.
    // av2_set_high_precision_mv(cpi, MV_PRECISION_ONE_PEL);
  }

  av2_set_lossless(cpi);
  av2_set_frame_tcq_mode(cpi);
  av2_enc_setup_ph_frame(cpi);
  av2_init_quantizer(&cm->seq_params, &cpi->enc_quant_dequant_params, cm);

  // transform / motion compensation build reconstruction frame
  av2_encode_frame(cpi);
  if (cpi->sf.rt_sf.rtc_enable_bru) {
    av2_compute_cbr_bru_frame_sb_q(cpi);
  }

  // Update some stats from cyclic refresh.
  if (q_cfg->aq_mode == CYCLIC_REFRESH_AQ) {
    if (cpi->sf.rt_sf.rtc_enable_bru && cm->bru.enabled &&
        (cm->bru.frame_inactive_flag || cpi->rc.rtc_bru.dpb_sync_min_q > 0)) {
      bru_cyclic_refresh_postencode(cpi);
    } else {
      av2_cyclic_refresh_postencode(cpi);
    }
  }

#if CONFIG_COLLECT_COMPONENT_TIMING
  end_timing(cpi, av2_encode_frame_time);
#endif
#if CONFIG_INTERNAL_STATS
  ++cpi->tot_recode_hits;
#endif

  avm_clear_system_state();

  return AVM_CODEC_OK;
}

/*!\brief Recode loop for encoding one frame. the purpose of encoding one frame
 * for multiple times can be approaching a target bitrate or adjusting the usage
 * of global motions.
 *
 * \ingroup high_level_algo
 *
 * \param[in]    cpi             Top-level encoder structure
 * \param[in]    size            Bitstream size
 * \param[in]    dest            Bitstream output
 *
 * \return Returns a value to indicate if the encoding is done successfully.
 * \retval #AVM_CODEC_OK
 * \retval -1
 * \retval #AVM_CODEC_ERROR
 */
static int encode_with_recode_loop(AV2_COMP *cpi, size_t *size, uint8_t *dest) {
  AV2_COMMON *const cm = &cpi->common;
  RATE_CONTROL *const rc = &cpi->rc;
  GlobalMotionInfo *const gm_info = &cpi->gm_info;
  const AV2EncoderConfig *const oxcf = &cpi->oxcf;
  const QuantizationCfg *const q_cfg = &oxcf->q_cfg;
  const int allow_recode = (cpi->sf.hl_sf.recode_loop != DISALLOW_RECODE);
  // Must allow recode if minimum compression ratio is set.
  assert(IMPLIES(oxcf->rc_cfg.min_cr > 0, allow_recode));

  set_size_independent_vars(cpi);

  av2_setup_frame_size(cpi);

  int top_index = 0, bottom_index = 0;
  int q = 0, q_low = 0, q_high = 0;
  av2_set_size_dependent_vars(cpi, &q, &bottom_index, &top_index);
  q_low = bottom_index;
  q_high = top_index;
  // R25: reserve the frame's predicted bit budget before spending it.
  if (cpi->rc_ledger != NULL && cpi->rc_ledger_slot < 0) {
    int64_t predicted = rc->this_frame_target;
    if (predicted <= 0 && cpi->framerate > 0.0)
      predicted = (int64_t)(cpi->oxcf.rc_cfg.target_bandwidth / cpi->framerate);
    if (predicted <= 0) predicted = 1;
    cpi->rc_ledger_slot =
        av2_rc_ledger_reserve(cpi->rc_ledger,
                              cm->current_frame.frame_number, q, predicted, 0);
  }

  if (cm->current_frame.frame_type == KEY_FRAME) copy_frame_prob_info(cpi);

#if CONFIG_COLLECT_COMPONENT_TIMING
  printf("\n Encoding a frame:");
#endif

  // Determine whether to use screen content tools using two fast encoding.
  av2_determine_sc_tools_with_encoding(cpi, q);

  set_intrabc_tools(cpi);

  // Loop variables
  int loop = 0;
  int loop_count = 0;
  int overshoot_seen = 0;
  int undershoot_seen = 0;
  int low_cr_seen = 0;
  MvSubpelPrecision last_loop_mv_prec = cm->features.fr_mv_precision;
  const SPEED_FEATURES base_sf = cpi->sf;
  const WinnerModeParams base_winner_mode_params = cpi->winner_mode_params;
  fractional_mv_step_fp *const base_find_fractional_mv_step =
      cpi->mv_search_params.find_fractional_mv_step;
  do {
    loop = 0;
    avm_clear_system_state();

    // if frame was scaled calculate global_motion_search again if already
    // done
    if (loop_count > 0 && cpi->source && gm_info->search_done) {
      if (cpi->source->y_crop_width != cm->width ||
          cpi->source->y_crop_height != cm->height) {
        gm_info->search_done = 0;
      }
    }
    cpi->source =
        av2_scale_if_required(cm, cpi->unscaled_source, &cpi->scaled_source,
                              EIGHTTAP_REGULAR, 0, false);

    if (cpi->unscaled_last_source != NULL) {
      cpi->last_source = av2_scale_if_required(cm, cpi->unscaled_last_source,
                                               &cpi->scaled_last_source,
                                               EIGHTTAP_REGULAR, 0, false);
    }

    if (!frame_is_intra_only(cm)) {
      if (loop_count > 0) {
        av2_release_scaled_references_cached(cpi);
      }
      av2_scale_references(cpi, EIGHTTAP_REGULAR, 0, 0);
    }
#if CONFIG_TUNE_VMAF
    if (is_vmaf_tuning_mode(oxcf->tune_cfg.tuning)) {
      cpi->vmaf_info.original_qindex = q;
      q = av2_get_vmaf_base_qindex(cpi, q);
    }
#endif

    if (cpi->oxcf.unit_test_cfg.frame_multi_qmatrix_unit_test > 0) {
      /* Prepare testing of qm_index by enabling segmentation */
      av2_enable_segmentation(&cm->seg);
      av2_apply_active_map(cpi);
    }

    av2_set_quantizer(cpi, q_cfg->qm_minlevel, q_cfg->qm_maxlevel, q,
                      q_cfg->enable_chroma_deltaq);

    if (loop_count > 0) {
      cpi->sf = base_sf;
      cpi->winner_mode_params = base_winner_mode_params;
      cpi->mv_search_params.find_fractional_mv_step =
          base_find_fractional_mv_step;
    }

    set_primary_ref_frame(cpi);

    av2_set_speed_features_qindex_dependent(cpi, oxcf->speed);

    if (loop_count == 0) {
      av2_setup_frame(cpi);
#if CONFIG_TUNE_VMAF
      if (is_vmaf_tuning_mode(oxcf->tune_cfg.tuning)) {
        av2_set_mb_vmaf_rdmult_scaling(cpi);
      }
#endif
    } else if (get_primary_ref_frame_buf(cm, cm->features.primary_ref_frame) ==
               NULL) {
      // Base q-index may have changed, so we need to assign proper default coef
      // probs before every iteration.
      av2_default_coef_probs(cm);
      av2_setup_frame_contexts(cm);
    }

    if (q_cfg->aq_mode == VARIANCE_AQ) {
      av2_vaq_frame_setup(cpi);
    } else if (q_cfg->aq_mode == COMPLEXITY_AQ) {
      av2_setup_in_frame_q_adj(cpi);
    } else if (q_cfg->aq_mode == CYCLIC_REFRESH_AQ) {
      suppress_active_map(cpi);
      if (loop_count > 0 && cpi->cyclic_refresh->apply_cyclic_refresh) {
        cpi->cyclic_refresh->sb_index = cpi->cyclic_refresh->last_sb_index;
      }
      av2_cyclic_refresh_setup(cpi);
      av2_apply_active_map(cpi);
    }

    if (cm->seg.enabled) {
      if (!cm->seg.update_data && cm->prev_frame) {
        segfeatures_copy(&cm->seg, &cm->prev_frame->seg);
        cm->seg.enabled = cm->prev_frame->seg.enabled;
      } else {
        av2_calculate_segdata(&cm->seg);
      }
    } else {
      memset(&cm->seg, 0, sizeof(cm->seg));
    }
    cm->seg.enable_ext_seg = cm->seq_params.enable_ext_seg;
    segfeatures_copy(&cm->cur_frame->seg, &cm->seg);
    cm->cur_frame->seg.enabled = cm->seg.enabled;

#if CONFIG_COLLECT_COMPONENT_TIMING
    start_timing(cpi, av2_encode_frame_time);
#endif
    // Set the motion vector precision based on mv stats from the last coded
    // frame.
    if (!frame_is_intra_only(cm)) {
      av2_pick_and_set_high_precision_mv(cpi, q);

      // If the precision has changed during different iteration of the loop,
      // then we need to reset the global motion vectors
      if (loop_count > 0 && cm->features.fr_mv_precision != last_loop_mv_prec) {
        gm_info->search_done = 0;
      }
      last_loop_mv_prec = cm->features.fr_mv_precision;
    } else {
      // TODO(chiyotsai@google.com): The frame level mv precision should be set
      // to MV_SUBPEL_NONE for more accurate intrabc search. But doing this
      // right now will cause an unwanted STATS_CHANGED. Fix this upstream
      // instead.
      // av2_set_high_precision_mv(cpi, MV_PRECISION_ONE_PEL);
    }

    av2_set_lossless(cpi);
    av2_set_frame_tcq_mode(cpi);
    av2_enc_setup_ph_frame(cpi);
    av2_init_quantizer(&cm->seq_params, &cpi->enc_quant_dequant_params, cm);

    // transform / motion compensation build reconstruction frame
    av2_encode_frame(cpi);

    // Reset the mv_stats in case we are interrupted by an intraframe or an
    // overlay frame.
    if (cpi->mv_stats.valid && !cpi->tip_first->skip_normal_encode) {
      av2_zero(cpi->mv_stats);
    }

    // Gather the mv_stats for the next frame
    if (cpi->sf.hl_sf.high_precision_mv_usage == LAST_MV_DATA &&
        av2_frame_allows_smart_mv(cpi) && !cpi->tip_first->skip_normal_encode) {
      av2_collect_mv_stats(cpi, q);
    }

#if CONFIG_COLLECT_COMPONENT_TIMING
    end_timing(cpi, av2_encode_frame_time);
#endif

    avm_clear_system_state();

    // Dummy pack of the bitstream using up to date stats to get an
    // accurate estimate of output frame size to determine if we need
    // to recode.
    // A frame that skipped its normal encode (TIP-first) has nothing to pack
    // here and is not recoded.
    const int do_dummy_pack =
        !cpi->tip_first->skip_normal_encode &&
        ((cpi->sf.hl_sf.recode_loop >= ALLOW_RECODE_KFARFGF &&
          oxcf->rc_cfg.mode != AVM_Q) ||
         oxcf->rc_cfg.min_cr > 0);
    if (do_dummy_pack) {
      av2_finalize_encoded_frame(cpi);
      int largest_tile_id = 0;  // Output from bitstream: unused here
      if (av2_pack_bitstream(cpi, dest, size, &largest_tile_id) !=
          AVM_CODEC_OK) {
        return AVM_CODEC_ERROR;
      }

      rc->projected_frame_size = (int)(*size) << 3;
    }

    // R27: on expensive keyframes, schedule a bounded speculative estimate at
    // the neighboring quantizer the recode loop is likely to select.
    if (cpi->recode_speculator != NULL && allow_recode &&
        !cpi->tip_first->skip_normal_encode &&
        cm->current_frame.frame_type == KEY_FRAME) {
      int q_pred = q;
      const int64_t target = AVMMAX(1, rc->this_frame_target);
      if (rc->projected_frame_size > target)
        q_pred = AVMMIN(q_high, q + 8);
      else if (rc->projected_frame_size > 0 &&
               rc->projected_frame_size < target)
        q_pred = AVMMAX(q_low, q - 8);
      if (q_pred != q) {
        const int64_t budget = AVMMAX(target * 3, target + 1);
        (void)av2_recode_speculator_schedule(
            cpi->recode_speculator, cpi->rc_ledger,
            cm->current_frame.frame_number, q, q_pred, 1,
            rc->projected_frame_size > 0 ? rc->projected_frame_size : target,
            budget);
      }
    }

#if CONFIG_TUNE_VMAF
    if (is_vmaf_tuning_mode(oxcf->tune_cfg.tuning)) {
      q = cpi->vmaf_info.original_qindex;
    }
#endif
    if (allow_recode && !cpi->tip_first->skip_normal_encode) {
      // Update q and decide whether to do a recode loop
      recode_loop_update_q(cpi, &loop, &q, &q_low, &q_high, top_index,
                           bottom_index, &undershoot_seen, &overshoot_seen,
                           &low_cr_seen, loop_count);
      // R27: consume a completed speculative trial estimate when it points at
      // a closer quantizer than the analytic update.
      if (loop && cpi->recode_speculator != NULL) {
        AV2RecodeTrial trial;
        if (av2_recode_speculator_take(cpi->recode_speculator,
                                       cm->current_frame.frame_number, q_high,
                                       &trial)) {
          const int64_t target = AVMMAX(1, rc->this_frame_target);
          const int64_t base_err =
              llabs((int64_t)rc->projected_frame_size - target);
          const int64_t trial_err =
              llabs((int64_t)trial.estimated_bits - target);
          if (trial_err < base_err && trial.q_index >= q_low &&
              trial.q_index <= q_high) {
            q = trial.q_index;
          }
        }
      }
      if (cpi->recode_speculator != NULL) {
        av2_recode_speculator_record_recode(cpi->recode_speculator, loop, q);
      }
    }

    // Special case for overlay frame.
    if (loop && rc->is_src_frame_alt_ref &&
        rc->projected_frame_size < rc->max_frame_bandwidth) {
      loop = 0;
    }

    if (loop) {
      ++loop_count;

#if CONFIG_INTERNAL_STATS
      ++cpi->tot_recode_hits;
#endif
    }
#if CONFIG_COLLECT_COMPONENT_TIMING
    if (loop) printf("\n Recoding:");
#endif
  } while (loop);

  if (cpi->recode_speculator != NULL) {
    av2_recode_speculator_cancel(cpi->recode_speculator,
                                 cm->current_frame.frame_number);
  }
  if (q_cfg->aq_mode == CYCLIC_REFRESH_AQ) av2_cyclic_refresh_postencode(cpi);

  return AVM_CODEC_OK;
}

void *av2_tip_enc_search_ctx_create(const AV2_COMMON *cm, int mvs_stride);
void av2_tip_enc_search_ctx_destroy(void *search_ctx);
void av2_tip_enc_search_ctx_prepare_width(void *search_ctx, int blk_col_end,
                                          int unit_blk_size,
                                          int max_allow_blk_size);
void av2_tip_setup_tip_frame_row_ctx(
    void *search_ctx, AV2_COMMON *cm, MACROBLOCKD *xd, int blk_row,
    int blk_col_start, int blk_row_end, int blk_col_end, int mvs_stride,
    int unit_blk_size, int max_allow_blk_size, uint16_t **mc_buf,
    CONV_BUF_TYPE *tmp_conv_dst, CalcSubpelParamsFunc calc_subpel_params_func,
    int copy_refined_mvs, int plane_start, int plane_end);
void av2_setup_tip_frame_plane_range_ctx(
    void *search_ctx, AV2_COMMON *cm, MACROBLOCKD *xd, uint16_t **mc_buf,
    CONV_BUF_TYPE *tmp_conv_dst,
    CalcSubpelParamsFunc calc_subpel_params_func, int copy_refined_mvs,
    int plane_start, int plane_end, int extend_borders);
void av2_setup_tip_frame_ctx(void *search_ctx, AV2_COMMON *cm,
                             MACROBLOCKD *xd, uint16_t **mc_buf,
                             CONV_BUF_TYPE *tmp_conv_dst,
                             CalcSubpelParamsFunc calc_subpel_params_func,
                             int copy_refined_mvs);
int av2_tip_enc_plan_row_bands(const AV2_COMMON *cm, int unit_blk_size,
                               int max_allow_blk_size, int num_rows, int step,
                               int mvs_cols, int num_workers, int *band_start,
                               int *band_end, int max_bands);

#define TIP_MAX_ROW_BANDS 1024

typedef struct TipEncWorker {
  DECLARE_ALIGNED(32, TIPWorkerData, wd);
  int *opfl_vxy_bufs;
  int16_t *opfl_gxy_bufs;
  uint16_t *opfl_dst_bufs;
} TipEncWorker;

typedef struct TipEncTeam {
  int num_aux;
  int xd_initialized;
  AVxWorker *aux_workers;
  TipEncWorker *workers;
} TipEncTeam;

typedef struct TipRowWorkerArg {
  struct TipRowJob *job;
  int index;
} TipRowWorkerArg;

typedef struct TipRowJob {
  AV2_COMMON *cm;
  void *search_ctx;
  CalcSubpelParamsFunc calc_subpel_params_func;
  int copy_refined_mvs;
  int plane_start;
  int plane_end;
  int mvs_rows;
  int mvs_cols;
  int unit_blk_size;
  int step;
  int num_rows;
  TipEncWorker *workers;
  const int *band_start;
  const int *band_end;
  int num_bands;
  int next_band;
} TipRowJob;

static void tip_enc_lfmt_qos(void) {
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

static int tip_enc_unit_blk_size(const AV2_COMMON *cm) {
  return (get_unit_bsize_for_tip_frame(
              cm->features.tip_frame_mode, cm->tip_interp_filter,
              cm->seq_params.enable_tip_refinemv) == BLOCK_16X16)
             ? 16
             : 8;
}

static void tip_enc_team_destroy(TipEncTeam *team) {
  if (team == NULL) return;
  if (team->workers != NULL) {
    for (int i = 0; i < team->num_aux; ++i) {
      TipEncWorker *const tw = &team->workers[i];
      avm_free(tw->wd.tmp_conv_dst);
      avm_free(tw->opfl_vxy_bufs);
      avm_free(tw->opfl_gxy_bufs);
      avm_free(tw->opfl_dst_bufs);
    }
    avm_free(team->workers);
  }
  avm_free(team);
}

static TipEncTeam *tip_enc_team_create(AV2_COMP *cpi) {
  if (cpi == NULL) return NULL;
  const int nthreads = av2_lfmt_num_workers(cpi);
  if (nthreads <= 1) return NULL;
  AVxWorker *const aux_workers = av2_lfmt_pool_get(cpi, nthreads);
  if (aux_workers == NULL) return NULL;
  const int num_aux = AVMMIN(nthreads - 1, MAX_NUM_THREADS - 1);
  if (num_aux <= 0) return NULL;
  TipEncTeam *const team = (TipEncTeam *)avm_calloc(1, sizeof(*team));
  if (team == NULL) return NULL;
  team->num_aux = num_aux;
  team->aux_workers = aux_workers;
  team->workers = (TipEncWorker *)avm_memalign(
      32, (size_t)num_aux * sizeof(*team->workers));
  if (team->workers == NULL) {
    avm_free(team);
    return NULL;
  }
  memset(team->workers, 0, (size_t)num_aux * sizeof(*team->workers));
  const MACROBLOCKD *const template_xd = &cpi->td.mb.e_mbd;
  for (int i = 0; i < num_aux; ++i) {
    TipEncWorker *const tw = &team->workers[i];
    tw->wd.tmp_conv_dst = (CONV_BUF_TYPE *)avm_memalign(
        32, MAX_SB_SIZE * MAX_SB_SIZE * sizeof(*tw->wd.tmp_conv_dst));
    tw->opfl_vxy_bufs = (int *)avm_memalign(
        32, N_OF_OFFSETS * 4 * sizeof(*tw->opfl_vxy_bufs));
    tw->opfl_gxy_bufs = (int16_t *)avm_memalign(
        32, MAX_SB_SQUARE * 4 * sizeof(*tw->opfl_gxy_bufs));
    tw->opfl_dst_bufs = (uint16_t *)avm_memalign(
        32, MAX_SB_SQUARE * 2 * sizeof(*tw->opfl_dst_bufs));
    if (tw->wd.tmp_conv_dst == NULL || tw->opfl_vxy_bufs == NULL ||
        tw->opfl_gxy_bufs == NULL || tw->opfl_dst_bufs == NULL) {
      tip_enc_team_destroy(team);
      return NULL;
    }
    // Prepare every lane's scratch MACROBLOCKD once on the controller thread
    // so offset groups can use disjoint lanes concurrently.
    tw->wd.xd = *template_xd;
    tw->wd.xd.tmp_conv_dst = tw->wd.tmp_conv_dst;
    tw->wd.xd.opfl_vxy_bufs = tw->opfl_vxy_bufs;
    tw->wd.xd.opfl_gxy_bufs = tw->opfl_gxy_bufs;
    tw->wd.xd.opfl_dst_bufs = tw->opfl_dst_bufs;
  }
  team->xd_initialized = 1;
  return team;
}

static int tip_row_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  tip_enc_lfmt_qos();
  TipRowWorkerArg *const wa = (TipRowWorkerArg *)arg1;
  TipRowJob *const job = wa->job;
  TipEncWorker *const tw = &job->workers[wa->index];
  TIPWorkerData *const wd = &tw->wd;
  const int band_limit = job->num_bands - 1;
  for (;;) {
    const int band =
        __atomic_fetch_add(&job->next_band, 1, __ATOMIC_RELAXED);
    if (band >= band_limit) break;
    for (int r = job->band_start[band]; r < job->band_end[band]; ++r) {
      const int blk_row = r * job->step;
      av2_tip_setup_tip_frame_row_ctx(
          job->search_ctx, job->cm, &wd->xd, blk_row, 0, job->mvs_rows,
          job->mvs_cols, job->mvs_cols, job->unit_blk_size,
          MAX_BLOCK_SIZE_WITH_SAME_MV, NULL, wd->tmp_conv_dst,
          job->calc_subpel_params_func, job->copy_refined_mvs,
          job->plane_start, job->plane_end);
    }
  }
  return 1;
}

static void tip_enc_setup_frame_mt(
    TipEncTeam *team, AV2_COMP *cpi, MACROBLOCKD *xd, uint16_t **mc_buf,
    CONV_BUF_TYPE *tmp_conv_dst,
    CalcSubpelParamsFunc calc_subpel_params_func, int copy_refined_mvs,
    int plane_start, int plane_end, int extend_borders, void *search_ctx) {
  AV2_COMMON *const cm = &cpi->common;
  const int mvs_rows =
      ROUND_POWER_OF_TWO(cm->mi_params.mi_rows, TMVP_SHIFT_BITS);
  const int mvs_cols =
      ROUND_POWER_OF_TWO(cm->mi_params.mi_cols, TMVP_SHIFT_BITS);
  const int unit_blk_size = tip_enc_unit_blk_size(cm);
  const int step = unit_blk_size >> TMVP_MI_SZ_LOG2;
  const int num_rows = (mvs_rows + step - 1) / step;
  if (team == NULL || team->num_aux <= 0 || num_rows <= 1) {
    av2_setup_tip_frame_plane_range_ctx(
        search_ctx, cm, xd, mc_buf, tmp_conv_dst, calc_subpel_params_func,
        copy_refined_mvs, plane_start, plane_end, extend_borders);
    return;
  }
  if (search_ctx != NULL) {
    av2_tip_enc_search_ctx_prepare_width(search_ctx, mvs_cols, unit_blk_size,
                                         MAX_BLOCK_SIZE_WITH_SAME_MV);
  }
  if (!team->xd_initialized) {
    for (int i = 0; i < team->num_aux; ++i) {
      TipEncWorker *const tw = &team->workers[i];
      tw->wd.xd = *xd;
      tw->wd.xd.tmp_conv_dst = tw->wd.tmp_conv_dst;
      tw->wd.xd.opfl_vxy_bufs = tw->opfl_vxy_bufs;
      tw->wd.xd.opfl_gxy_bufs = tw->opfl_gxy_bufs;
      tw->wd.xd.opfl_dst_bufs = tw->opfl_dst_bufs;
    }
    team->xd_initialized = 1;
  }
  int band_start[TIP_MAX_ROW_BANDS];
  int band_end[TIP_MAX_ROW_BANDS];
  const int num_bands = av2_tip_enc_plan_row_bands(
      cm, unit_blk_size, MAX_BLOCK_SIZE_WITH_SAME_MV, num_rows, step,
      mvs_cols, team->num_aux + 1, band_start, band_end,
      TIP_MAX_ROW_BANDS);
  if (num_bands <= 0) {
    av2_setup_tip_frame_plane_range_ctx(
        search_ctx, cm, xd, mc_buf, tmp_conv_dst, calc_subpel_params_func,
        copy_refined_mvs, plane_start, plane_end, extend_borders);
    return;
  }
  TipRowJob job;
  memset(&job, 0, sizeof(job));
  job.cm = cm;
  job.search_ctx = search_ctx;
  job.calc_subpel_params_func = calc_subpel_params_func;
  job.copy_refined_mvs = copy_refined_mvs;
  job.plane_start = plane_start;
  job.plane_end = plane_end;
  job.mvs_rows = mvs_rows;
  job.mvs_cols = mvs_cols;
  job.unit_blk_size = unit_blk_size;
  job.step = step;
  job.num_rows = num_rows;
  job.workers = team->workers;
  job.band_start = band_start;
  job.band_end = band_end;
  job.num_bands = num_bands;
  job.next_band = 0;

  const int n_launch = AVMMIN(team->num_aux, num_bands - 1);
  TipRowWorkerArg args[MAX_NUM_THREADS];
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 0; i < n_launch; ++i) {
    args[i].job = &job;
    args[i].index = i;
    AVxWorker *const worker = &team->aux_workers[i];
    worker->hook = tip_row_worker_hook;
    worker->data1 = &args[i];
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  const int last_band = num_bands - 1;
  for (int r = band_start[last_band]; r < band_end[last_band]; ++r) {
    const int blk_row = r * step;
    av2_tip_setup_tip_frame_row_ctx(
        search_ctx, cm, xd, blk_row, 0, mvs_rows, mvs_cols, mvs_cols,
        unit_blk_size, MAX_BLOCK_SIZE_WITH_SAME_MV, mc_buf, tmp_conv_dst,
        calc_subpel_params_func, copy_refined_mvs, plane_start, plane_end);
  }
  for (int i = 0; i < n_launch; ++i) {
    if (!winterface->sync(&team->aux_workers[i])) {
      assert(0 && "TIP synthesis worker failed");
    }
  }
  if (extend_borders) {
    avm_extend_frame_borders(&cm->tip_ref.tip_frame->buf, av2_num_planes(cm),
                             cm->decoding);
  }
}
// Early termination of the TIP direct output search
// (hl_sf.early_term_tip_direct_output_search). Once the TIP frame is built with
// the zero global offset, the rest of the search is skipped if the direct
// output would not have a lower RD cost than the normally coded frame even with
// TIP_OUTPUT_MIN_BITS as its rate, about the size of a TIP direct output frame,
// and its distortion divided by 1 + tip_direct_output_early_term_margin_pct /
// 100 to allow for the gain of the offset and interpolation filter searches.
#define TIP_OUTPUT_MIN_BITS 40

// Distortion of the normally coded frame measured while checking the TIP
// direct-output early-termination bound. It can be reused for the final TIP
// decision when the rate still comes from the final packet size.
typedef struct TipNormalSseCache {
  int valid;
  int64_t sse;
  const YV12_BUFFER_CONFIG *source;
  const RefCntBuffer *cur_frame;
  const uint16_t *y_buf;
  const uint16_t *u_buf;
  const uint16_t *v_buf;
  int y_stride;
  int uv_stride;
  int source_y_crop_width;
  int source_y_crop_height;
  int source_uv_width;
  int source_uv_height;
  int recon_y_crop_width;
  int recon_y_crop_height;
  unsigned int frame_number;
  unsigned int display_order_hint;
  unsigned int bit_depth;
} TipNormalSseCache;

static INLINE void tip_cache_normal_sse(const AV2_COMP *cpi,
                                        TipNormalSseCache *cache,
                                        int64_t sse) {
  const AV2_COMMON *const cm = &cpi->common;
  cache->valid = 1;
  cache->sse = sse;
  cache->source = cpi->source;
  cache->cur_frame = cm->cur_frame;
  cache->y_buf = cm->cur_frame->buf.y_buffer;
  cache->u_buf = cm->cur_frame->buf.u_buffer;
  cache->v_buf = cm->cur_frame->buf.v_buffer;
  cache->y_stride = cm->cur_frame->buf.y_stride;
  cache->uv_stride = cm->cur_frame->buf.uv_stride;
  cache->source_y_crop_width = cpi->source->y_crop_width;
  cache->source_y_crop_height = cpi->source->y_crop_height;
  cache->source_uv_width = cpi->source->uv_width;
  cache->source_uv_height = cpi->source->uv_height;
  cache->recon_y_crop_width = cm->cur_frame->buf.y_crop_width;
  cache->recon_y_crop_height = cm->cur_frame->buf.y_crop_height;
  cache->frame_number = cm->current_frame.frame_number;
  cache->display_order_hint = cm->current_frame.display_order_hint;
  cache->bit_depth = (unsigned int)cm->seq_params.bit_depth;
}

static INLINE int tip_normal_sse_cache_valid(const AV2_COMP *cpi,
                                             const TipNormalSseCache *cache) {
  const AV2_COMMON *const cm = &cpi->common;
  if (cache == NULL || !cache->valid) return 0;
  return cache->source == cpi->source && cache->cur_frame == cm->cur_frame &&
         cache->y_buf == cm->cur_frame->buf.y_buffer &&
         cache->u_buf == cm->cur_frame->buf.u_buffer &&
         cache->v_buf == cm->cur_frame->buf.v_buffer &&
         cache->y_stride == cm->cur_frame->buf.y_stride &&
         cache->uv_stride == cm->cur_frame->buf.uv_stride &&
         cache->source_y_crop_width == cpi->source->y_crop_width &&
         cache->source_y_crop_height == cpi->source->y_crop_height &&
         cache->source_uv_width == cpi->source->uv_width &&
         cache->source_uv_height == cpi->source->uv_height &&
         cache->recon_y_crop_width == cm->cur_frame->buf.y_crop_width &&
         cache->recon_y_crop_height == cm->cur_frame->buf.y_crop_height &&
         cache->frame_number == cm->current_frame.frame_number &&
         cache->display_order_hint ==
             cm->current_frame.display_order_hint &&
         cache->bit_depth == cm->seq_params.bit_depth;
}

// Accumulate luma SSE in 16-row stripes with a lower-bound early stop.
// The stripe size is a multiple of 16 so the partial sums match the whole-frame
// SSE (for widths that are a multiple of 16); odd widths use the full scan.
#define TIP_SSE_MAX_STRIPES 1024

typedef struct TipSseJob {
  const YV12_BUFFER_CONFIG *src;
  const YV12_BUFFER_CONFIG *dst;
  int width;
  int height;
  int nstripes;
  int lookahead;
  int next_issue;
  int retire_index;
  int stop;
  int64_t stripe_sse[TIP_SSE_MAX_STRIPES];
  int stripe_ready[TIP_SSE_MAX_STRIPES];
} TipSseJob;

static INLINE int64_t tip_luma_sse_bounded_serial(
    const YV12_BUFFER_CONFIG *src, const YV12_BUFFER_CONFIG *dst,
    int64_t rdmult, int64_t rate_cost, int bit_depth, int64_t incumbent_cost,
    int64_t neighbor_cost, int *stopped) {
  *stopped = 0;
  const int width = src->y_crop_width;
  const int height = src->y_crop_height;
  if ((width & 15) != 0) return avm_highbd_get_y_sse(src, dst);
  int64_t sse = 0;
  for (int row = 0; row < height; row += 16) {
    const int stripe_h = AVMMIN(16, height - row);
    sse += avm_highbd_get_y_sse_part(src, dst, 0, width, row, stripe_h);
    if (neighbor_cost != INT64_MAX) {
      const int64_t cost = (int64_t)RDCOST_DBL_WITH_NATIVE_BD_DIST(
          rdmult, rate_cost, sse, bit_depth);
      if (cost >= incumbent_cost && cost >= neighbor_cost) {
        *stopped = 1;
        return sse;
      }
    }
  }
  return sse;
}

static INLINE void tip_sse_pause(void) {
#if defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#endif
}

static INLINE int tip_sse_try_claim(TipSseJob *job) {
  if (__atomic_load_n(&job->stop, __ATOMIC_ACQUIRE)) return -1;
  const int retire = __atomic_load_n(&job->retire_index, __ATOMIC_RELAXED);
  const int limit = AVMMIN(job->nstripes, retire + job->lookahead);
  int idx = __atomic_load_n(&job->next_issue, __ATOMIC_RELAXED);
  while (idx < limit) {
    if (__atomic_compare_exchange_n(&job->next_issue, &idx, idx + 1, 0,
                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
      return idx;
    }
    if (__atomic_load_n(&job->stop, __ATOMIC_ACQUIRE)) return -1;
  }
  return -1;
}

static INLINE void tip_sse_compute_stripe(TipSseJob *job, int idx) {
  const int row = idx * 16;
  const int stripe_h = AVMMIN(16, job->height - row);
  job->stripe_sse[idx] =
      avm_highbd_get_y_sse_part(job->src, job->dst, 0, job->width, row,
                                stripe_h);
  __atomic_store_n(&job->stripe_ready[idx], 1, __ATOMIC_RELEASE);
}

static int tip_sse_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  tip_enc_lfmt_qos();
  TipSseJob *const job = (TipSseJob *)arg1;
  for (;;) {
    const int idx = tip_sse_try_claim(job);
    if (idx >= 0) {
      tip_sse_compute_stripe(job, idx);
      continue;
    }
    if (__atomic_load_n(&job->stop, __ATOMIC_ACQUIRE)) break;
    if (__atomic_load_n(&job->next_issue, __ATOMIC_RELAXED) >=
        job->nstripes) {
      break;
    }
    tip_sse_pause();
  }
  return 1;
}

static int64_t tip_luma_sse_bounded_mt(
    AV2_COMP *cpi, const YV12_BUFFER_CONFIG *src,
    const YV12_BUFFER_CONFIG *dst, int64_t rdmult, int64_t rate_cost,
    int bit_depth, int64_t incumbent_cost, int64_t neighbor_cost,
    int *stopped) {
  const int width = src->y_crop_width;
  const int height = src->y_crop_height;
  if ((width & 15) != 0) {
    *stopped = 0;
    return avm_highbd_get_y_sse(src, dst);
  }
  const int nstripes = (height + 15) / 16;
  int nthreads = 0;
  AVxWorker *workers = NULL;
  if (nstripes > 1 && nstripes <= TIP_SSE_MAX_STRIPES && cpi != NULL) {
    nthreads = av2_lfmt_num_workers(cpi);
    if (nthreads > 1) workers = av2_lfmt_pool_get(cpi, nthreads);
  }
  if (workers == NULL || nthreads <= 1 || nstripes <= 1 ||
      nstripes > TIP_SSE_MAX_STRIPES) {
    return tip_luma_sse_bounded_serial(src, dst, rdmult, rate_cost, bit_depth,
                                       incumbent_cost, neighbor_cost, stopped);
  }
  *stopped = 0;
  TipSseJob job;
  job.src = src;
  job.dst = dst;
  job.width = width;
  job.height = height;
  job.nstripes = nstripes;
  job.lookahead = AVMMIN(nthreads, nstripes);
  job.next_issue = 0;
  job.retire_index = 0;
  job.stop = 0;
  for (int i = 0; i < nstripes; ++i) job.stripe_ready[i] = 0;
  const int n_aux = AVMMIN(nthreads - 1, nstripes - 1);
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 0; i < n_aux; ++i) {
    AVxWorker *const worker = &workers[i];
    worker->hook = tip_sse_worker_hook;
    worker->data1 = &job;
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  int64_t sse = 0;
  int retire = 0;
  while (retire < nstripes) {
    while (__atomic_load_n(&job.stripe_ready[retire], __ATOMIC_ACQUIRE) ==
           0) {
      const int idx = tip_sse_try_claim(&job);
      if (idx >= 0) {
        tip_sse_compute_stripe(&job, idx);
      } else if (__atomic_load_n(&job.stripe_ready[retire],
                                 __ATOMIC_ACQUIRE) == 0) {
        tip_sse_pause();
      }
    }
    sse += job.stripe_sse[retire];
    if (neighbor_cost != INT64_MAX) {
      const int64_t cost = (int64_t)RDCOST_DBL_WITH_NATIVE_BD_DIST(
          rdmult, rate_cost, sse, bit_depth);
      if (cost >= incumbent_cost && cost >= neighbor_cost) {
        *stopped = 1;
        break;
      }
    }
    ++retire;
    __atomic_store_n(&job.retire_index, retire, __ATOMIC_RELEASE);
  }
  __atomic_store_n(&job.stop, 1, __ATOMIC_RELEASE);
  for (int i = 0; i < n_aux; ++i) {
    if (!winterface->sync(&workers[i])) {
      assert(0 && "TIP luma SSE worker failed");
    }
  }
  return sse;
}

// R50: streaming TIP synthesis/filter/score pipeline. Helper lanes synthesize
// row bands and publish per-band readiness; the leader lane filters a band as
// soon as the neighboring rows it needs are ready and scores finalized luma
// rows in order, cancelling remaining bands once the RD bound cannot be beaten.
#define TIP_STREAM_FILTER_HALO 16

typedef struct TipStreamJob {
  AV2_COMMON *cm;
  void *search_ctx;
  CalcSubpelParamsFunc calc_subpel_params_func;
  int copy_refined_mvs;
  int plane_start;
  int plane_end;
  int mvs_rows;
  int mvs_cols;
  int unit_blk_size;
  int step;
  int num_rows;
  int num_bands;
  int band_start[TIP_MAX_ROW_BANDS];
  int band_end[TIP_MAX_ROW_BANDS];
  int next_band;
  uint8_t band_done[TIP_MAX_ROW_BANDS];
  int bands_finished;
  int stop;
  int apply_lf;
  int extend_borders;
  int do_luma_sse;
  const YV12_BUFFER_CONFIG *src;
  const YV12_BUFFER_CONFIG *dst;
  int64_t rdmult;
  int64_t rate_cost;
  int bit_depth;
  int64_t incumbent_cost;
  int64_t *shared_incumbent;
  int64_t *shared_neighbor;
  int64_t luma_sse;
  int luma_stopped;
} TipStreamJob;

typedef struct {
  TipStreamJob *job;
  TipEncWorker *tw;
} TipStreamWorkerArg;

typedef struct {
  TipEncTeam *team;
  AV2_COMMON *cm;
  MACROBLOCKD *leader_xd;
  CONV_BUF_TYPE *leader_tmp;
  int aux_idx[MAX_NUM_THREADS];
  int n_aux;
  int plane_start;
  int plane_end;
  int extend_borders;
  int apply_lf;
  int copy_refined_mvs;
  void *search_ctx;
  int do_luma_sse;
  const YV12_BUFFER_CONFIG *src;
  int64_t rdmult;
  int64_t rate_cost;
  int bit_depth;
  int64_t incumbent_cost;
  int64_t *shared_incumbent;
  int64_t *shared_neighbor;
  int64_t luma_sse;
  int luma_stopped;
} TipStreamReq;

typedef struct {
  AV2_COMMON cm;
  RefCntBuffer frame;
  void *search_ctx;
  int ready;
  int_mv mv;
  int luma_stopped;
  int full_valid;
  int64_t luma_sse;
  int64_t luma_rdcost;
  int64_t raw_sse;
  int64_t full_rdcost;
} TipCand;

typedef struct {
  AV2_COMP *cpi;
  TipEncTeam *team;
  TipCand *cands;
  int num_cands;
  int lf_enabled;
  int defer_chroma;
  int num_planes;
  const YV12_BUFFER_CONFIG *src;
  int64_t rdmult;
  int64_t luma_rate_cost;
  int bit_depth;
} TipCandPool;

typedef struct {
  TipCandPool *pool;
  TipCand *cand;
  MACROBLOCKD *leader_xd;
  CONV_BUF_TYPE *leader_tmp;
  int aux_idx[MAX_NUM_THREADS];
  int n_aux;
  int_mv ref_mv;
  int64_t incumbent_cost;
  int64_t *shared_incumbent;
  int64_t *shared_neighbor;
} TipCandTask;

static INLINE void tip_atomic_min_i64(int64_t *ptr, const int64_t value) {
  int64_t cur = __atomic_load_n(ptr, __ATOMIC_RELAXED);
  while (value < cur &&
         !__atomic_compare_exchange_n(ptr, &cur, value, 0, __ATOMIC_RELAXED,
                                      __ATOMIC_RELAXED)) {
  }
}

static void tip_stream_synth_band(TipStreamJob *const job,
                                  MACROBLOCKD *const xd,
                                  CONV_BUF_TYPE *const tmp_conv_dst,
                                  const int band) {
  for (int r = job->band_start[band]; r < job->band_end[band]; ++r) {
    const int blk_row = r * job->step;
    av2_tip_setup_tip_frame_row_ctx(
        job->search_ctx, job->cm, xd, blk_row, 0, job->mvs_rows,
        job->mvs_cols, job->mvs_cols, job->unit_blk_size,
        MAX_BLOCK_SIZE_WITH_SAME_MV, NULL, tmp_conv_dst,
        job->calc_subpel_params_func, job->copy_refined_mvs,
        job->plane_start, job->plane_end);
  }
  __atomic_store_n(&job->band_done[band], 1, __ATOMIC_RELEASE);
  __atomic_fetch_add(&job->bands_finished, 1, __ATOMIC_RELEASE);
}

static int tip_stream_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  tip_enc_lfmt_qos();
  TipStreamWorkerArg *const wa = (TipStreamWorkerArg *)arg1;
  TipStreamJob *const job = wa->job;
  TIPWorkerData *const wd = &wa->tw->wd;
  for (;;) {
    if (__atomic_load_n(&job->stop, __ATOMIC_ACQUIRE)) break;
    const int band =
        __atomic_fetch_add(&job->next_band, 1, __ATOMIC_RELAXED);
    if (band >= job->num_bands) break;
    tip_stream_synth_band(job, &wd->xd, wd->tmp_conv_dst, band);
  }
  return 1;
}

// Wait for a band while letting an otherwise idle leader claim and synthesize
// unclaimed bands itself, so small teams still use all lanes for synthesis.
static void tip_stream_wait_band(TipStreamJob *const job,
                                 MACROBLOCKD *const leader_xd,
                                 CONV_BUF_TYPE *const leader_tmp,
                                 const int band) {
  while (!__atomic_load_n(&job->band_done[band], __ATOMIC_ACQUIRE)) {
    if (__atomic_load_n(&job->stop, __ATOMIC_ACQUIRE)) return;
    const int nb =
        __atomic_fetch_add(&job->next_band, 1, __ATOMIC_RELAXED);
    if (nb < job->num_bands) {
      tip_stream_synth_band(job, leader_xd, leader_tmp, nb);
      continue;
    }
    if (__atomic_load_n(&job->stop, __ATOMIC_ACQUIRE)) return;
    tip_sse_pause();
  }
}

static void tip_stream_filter_band(TipStreamJob *const job, MACROBLOCKD *xd,
                                   const int y0, const int y1,
                                   const int vertical) {
  AV2_COMMON *const cm = job->cm;
  for (int plane = job->plane_start; plane < job->plane_end; ++plane) {
    setup_tip_dst_planes(cm, xd, plane, 0, 0);
    const struct buf_2d *const dst_buf = &xd->tip_plane[plane].dst;
    const int ssy = plane > 0 ? cm->seq_params.subsampling_y : 0;
    const int cy0 = y0 >> ssy;
    const int cy1 =
        AVMMIN(dst_buf->height, (y1 + ((1 << ssy) - 1)) >> ssy);
    if (cy1 <= cy0) continue;
    if (vertical) {
      loop_filter_tip_plane_vert_rows(cm, plane, dst_buf->buf,
                                      dst_buf->stride, dst_buf->width, cy0,
                                      cy1);
    } else {
      loop_filter_tip_plane_horz_cols_rows(cm, plane, dst_buf->buf,
                                           dst_buf->stride, dst_buf->height,
                                           0, dst_buf->width, cy0, cy1);
    }
  }
}

static int tip_stream_score_rows(TipStreamJob *const job, int *const scored_y,
                                 int target_y) {
  if (!job->do_luma_sse) {
    *scored_y = target_y;
    return 1;
  }
  const int height = job->src->y_crop_height;
  if (target_y > height) target_y = height;
  const int width = job->src->y_crop_width;
  while (*scored_y < target_y) {
    const int y = *scored_y;
    const int h = AVMMIN(16, target_y - y);
    job->luma_sse += avm_highbd_get_y_sse_part(job->src, job->dst, 0, width,
                                               y, h);
    *scored_y += h;
    const int64_t neighbor =
        job->shared_neighbor != NULL
            ? __atomic_load_n(job->shared_neighbor, __ATOMIC_RELAXED)
            : INT64_MAX;
    const int64_t incumbent =
        job->shared_incumbent != NULL
            ? __atomic_load_n(job->shared_incumbent, __ATOMIC_RELAXED)
            : job->incumbent_cost;
    if (neighbor != INT64_MAX) {
      const int64_t cost = (int64_t)RDCOST_DBL_WITH_NATIVE_BD_DIST(
          job->rdmult, job->rate_cost, job->luma_sse, job->bit_depth);
      if (cost >= incumbent && cost >= neighbor) {
        job->luma_stopped = 1;
        __atomic_store_n(&job->stop, 1, __ATOMIC_RELEASE);
        return 0;
      }
    }
  }
  return 1;
}

static int tip_stream_run(TipStreamReq *const req) {
  AV2_COMMON *const cm = req->cm;
  TipEncTeam *const team = req->team;
  const int mvs_rows =
      ROUND_POWER_OF_TWO(cm->mi_params.mi_rows, TMVP_SHIFT_BITS);
  const int mvs_cols =
      ROUND_POWER_OF_TWO(cm->mi_params.mi_cols, TMVP_SHIFT_BITS);
  const int unit_blk_size = tip_enc_unit_blk_size(cm);
  const int step = unit_blk_size >> TMVP_MI_SZ_LOG2;
  const int num_rows = (mvs_rows + step - 1) / step;
  req->luma_sse = 0;
  req->luma_stopped = 0;

  if (team == NULL || req->n_aux <= 0 || num_rows <= 1) {
    // Serial fallback on the leader's scratch.
    if (req->search_ctx != NULL) {
      av2_tip_enc_search_ctx_prepare_width(req->search_ctx, mvs_cols,
                                           unit_blk_size,
                                           MAX_BLOCK_SIZE_WITH_SAME_MV);
    }
    av2_setup_tip_frame_plane_range_ctx(
        req->search_ctx, cm, req->leader_xd, NULL, req->leader_tmp,
        av2_enc_calc_subpel_params, req->copy_refined_mvs, req->plane_start,
        req->plane_end, 0);
    if (req->apply_lf) {
      loop_filter_tip_frame(cm, req->leader_xd, req->plane_start,
                            req->plane_end);
    }
    if (req->extend_borders) {
      avm_extend_frame_borders(&cm->tip_ref.tip_frame->buf,
                               av2_num_planes(cm), cm->decoding);
    }
    if (req->do_luma_sse) {
      const YV12_BUFFER_CONFIG *const dst = &cm->tip_ref.tip_frame->buf;
      const int width = req->src->y_crop_width;
      const int height = req->src->y_crop_height;
      int64_t sse = 0;
      if ((width & 15) != 0) {
        sse = avm_highbd_get_y_sse(req->src, dst);
      } else {
        for (int row = 0; row < height; row += 16) {
          const int stripe_h = AVMMIN(16, height - row);
          sse += avm_highbd_get_y_sse_part(req->src, dst, 0, width, row,
                                           stripe_h);
          const int64_t neighbor =
              req->shared_neighbor != NULL
                  ? __atomic_load_n(req->shared_neighbor, __ATOMIC_RELAXED)
                  : INT64_MAX;
          const int64_t incumbent =
              req->shared_incumbent != NULL
                  ? __atomic_load_n(req->shared_incumbent, __ATOMIC_RELAXED)
                  : req->incumbent_cost;
          if (neighbor != INT64_MAX) {
            const int64_t cost = (int64_t)RDCOST_DBL_WITH_NATIVE_BD_DIST(
                req->rdmult, req->rate_cost, sse, req->bit_depth);
            if (cost >= incumbent && cost >= neighbor) {
              req->luma_sse = sse;
              req->luma_stopped = 1;
              return 1;
            }
          }
        }
      }
      req->luma_sse = sse;
    }
    return 1;
  }

  if (req->search_ctx != NULL) {
    av2_tip_enc_search_ctx_prepare_width(req->search_ctx, mvs_cols,
                                         unit_blk_size,
                                         MAX_BLOCK_SIZE_WITH_SAME_MV);
  }
  TipStreamJob job;
  memset(&job, 0, sizeof(job));
  job.cm = cm;
  job.search_ctx = req->search_ctx;
  job.calc_subpel_params_func = av2_enc_calc_subpel_params;
  job.copy_refined_mvs = req->copy_refined_mvs;
  job.plane_start = req->plane_start;
  job.plane_end = req->plane_end;
  job.mvs_rows = mvs_rows;
  job.mvs_cols = mvs_cols;
  job.unit_blk_size = unit_blk_size;
  job.step = step;
  job.num_rows = num_rows;
  job.apply_lf = req->apply_lf;
  job.extend_borders = req->extend_borders;
  job.do_luma_sse = req->do_luma_sse;
  job.src = req->src;
  job.dst = &cm->tip_ref.tip_frame->buf;
  job.rdmult = req->rdmult;
  job.rate_cost = req->rate_cost;
  job.bit_depth = req->bit_depth;
  job.incumbent_cost = req->incumbent_cost;
  job.shared_incumbent = req->shared_incumbent;
  job.shared_neighbor = req->shared_neighbor;
  // Leave one band for the leader's own last-band path only in the old setup;
  // here helpers may take all bands while the leader streams filters/scores.
  const int n_plane_workers = req->n_aux + 1;
  job.num_bands = av2_tip_enc_plan_row_bands(
      cm, unit_blk_size, MAX_BLOCK_SIZE_WITH_SAME_MV, num_rows, step,
      mvs_cols, n_plane_workers, job.band_start, job.band_end,
      TIP_MAX_ROW_BANDS);
  if (job.num_bands <= 0) {
    TipStreamReq serial = *req;
    serial.n_aux = 0;
    return tip_stream_run(&serial);
  }
  job.next_band = 0;
  const int n_launch = AVMMIN(req->n_aux, job.num_bands);
  TipStreamWorkerArg args[MAX_NUM_THREADS];
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 0; i < n_launch; ++i) {
    const int lane = req->aux_idx[i];
    args[i].job = &job;
    args[i].tw = &team->workers[lane];
    AVxWorker *const worker = &team->aux_workers[lane];
    worker->hook = tip_stream_worker_hook;
    worker->data1 = &args[i];
    worker->data2 = NULL;
    winterface->launch(worker);
  }

  uint8_t vert_done[TIP_MAX_ROW_BANDS];
  memset(vert_done, 0, sizeof(vert_done));
  int scored_y = 0;
  int borders_extended = 0;
  const int frame_h = job.dst->y_crop_height;
  for (int h = 0; h < job.num_bands; ++h) {
    if (__atomic_load_n(&job.stop, __ATOMIC_ACQUIRE)) break;
    const int y0 = job.band_start[h] * unit_blk_size;
    const int y1 = AVMMIN(job.band_end[h] * unit_blk_size, frame_h);
    tip_stream_wait_band(&job, req->leader_xd, req->leader_tmp, h);
    if (__atomic_load_n(&job.stop, __ATOMIC_ACQUIRE)) break;
    if (job.apply_lf) {
      if (!vert_done[h]) {
        tip_stream_filter_band(&job, req->leader_xd, y0,
                               job.band_end[h] * unit_blk_size, 1);
        vert_done[h] = 1;
      }
      if (h + 1 < job.num_bands) {
        tip_stream_wait_band(&job, req->leader_xd, req->leader_tmp, h + 1);
        if (__atomic_load_n(&job.stop, __ATOMIC_ACQUIRE)) break;
        if (!vert_done[h + 1]) {
          const int ny0 = job.band_start[h + 1] * unit_blk_size;
          const int ny1 = job.band_end[h + 1] * unit_blk_size;
          tip_stream_filter_band(&job, req->leader_xd, ny0, ny1, 1);
          vert_done[h + 1] = 1;
        }
      }
    }
    if (job.extend_borders && !borders_extended &&
        __atomic_load_n(&job.bands_finished, __ATOMIC_ACQUIRE) >=
            job.num_bands) {
      avm_extend_frame_borders(&cm->tip_ref.tip_frame->buf,
                               av2_num_planes(cm), cm->decoding);
      borders_extended = 1;
    }
    if (job.apply_lf) {
      tip_stream_filter_band(&job, req->leader_xd, y0,
                             AVMMIN(y1, frame_h), 0);
    }
    int target_y = y1;
    if (job.apply_lf && h + 1 < job.num_bands) {
      target_y = y1 - TIP_STREAM_FILTER_HALO;
      if (target_y < y0) target_y = y0;
    }
    if (target_y > scored_y) {
      if (!tip_stream_score_rows(&job, &scored_y, target_y)) break;
    }
  }
  if (job.luma_stopped) __atomic_store_n(&job.stop, 1, __ATOMIC_RELEASE);
  for (int i = 0; i < n_launch; ++i) {
    if (!winterface->sync(&team->aux_workers[req->aux_idx[i]])) {
      assert(0 && "TIP stream worker failed");
    }
  }
  if (!job.luma_stopped) {
    if (job.extend_borders && !borders_extended) {
      avm_extend_frame_borders(&cm->tip_ref.tip_frame->buf,
                               av2_num_planes(cm), cm->decoding);
      borders_extended = 1;
    }
    if (job.do_luma_sse && scored_y < frame_h) {
      (void)tip_stream_score_rows(&job, &scored_y, frame_h);
    }
  }
  req->luma_sse = job.luma_sse;
  req->luma_stopped = job.luma_stopped;
  return 1;
}

static void tip_cand_eval(TipCandTask *const task) {
  TipCandPool *const pool = task->pool;
  TipCand *const cand = task->cand;
  cand->mv = task->ref_mv;
  cand->luma_stopped = 0;
  cand->full_valid = 0;
  cand->luma_sse = 0;
  cand->luma_rdcost = INT64_MAX;
  cand->raw_sse = 0;
  cand->full_rdcost = INT64_MAX;
  cand->cm.tip_global_motion = task->ref_mv;
  cand->cm.tip_interp_filter = MULTITAP_SHARP;

  TipStreamReq luma;
  memset(&luma, 0, sizeof(luma));
  luma.team = pool->team;
  luma.cm = &cand->cm;
  luma.leader_xd = task->leader_xd;
  luma.leader_tmp = task->leader_tmp;
  for (int i = 0; i < task->n_aux; ++i) luma.aux_idx[i] = task->aux_idx[i];
  luma.n_aux = task->n_aux;
  luma.plane_start = 0;
  luma.plane_end = pool->defer_chroma ? 1 : pool->num_planes;
  luma.extend_borders = pool->defer_chroma ? 0 : 1;
  luma.apply_lf = pool->lf_enabled;
  luma.copy_refined_mvs = 0;
  luma.search_ctx = cand->search_ctx;
  luma.do_luma_sse = 1;
  luma.src = pool->src;
  luma.rdmult = pool->rdmult;
  luma.rate_cost = pool->luma_rate_cost;
  luma.bit_depth = pool->bit_depth;
  luma.incumbent_cost = task->incumbent_cost;
  luma.shared_incumbent = task->shared_incumbent;
  luma.shared_neighbor = task->shared_neighbor;
  if (!tip_stream_run(&luma)) return;
  cand->luma_sse = luma.luma_sse;
  cand->luma_stopped = luma.luma_stopped;
  if (cand->luma_stopped) return;
  cand->luma_rdcost = (int64_t)RDCOST_DBL_WITH_NATIVE_BD_DIST(
      pool->rdmult, pool->luma_rate_cost, cand->luma_sse, pool->bit_depth);
  if (task->shared_neighbor != NULL) {
    tip_atomic_min_i64(task->shared_neighbor, cand->luma_rdcost);
  }
  // Chroma is only needed when luma can improve the batch-start incumbent.
  if (cand->luma_rdcost >= task->incumbent_cost) return;
  if (pool->defer_chroma) {
    TipStreamReq chroma;
    memset(&chroma, 0, sizeof(chroma));
    chroma.team = pool->team;
    chroma.cm = &cand->cm;
    chroma.leader_xd = task->leader_xd;
    chroma.leader_tmp = task->leader_tmp;
    for (int i = 0; i < task->n_aux; ++i)
      chroma.aux_idx[i] = task->aux_idx[i];
    chroma.n_aux = task->n_aux;
    chroma.plane_start = 1;
    chroma.plane_end = pool->num_planes;
    chroma.extend_borders = 1;
    chroma.apply_lf = pool->lf_enabled;
    chroma.copy_refined_mvs = 0;
    chroma.search_ctx = cand->search_ctx;
    chroma.do_luma_sse = 0;
    chroma.src = pool->src;
    chroma.rdmult = pool->rdmult;
    chroma.rate_cost = pool->luma_rate_cost;
    chroma.bit_depth = pool->bit_depth;
    chroma.incumbent_cost = task->incumbent_cost;
    if (!tip_stream_run(&chroma)) return;
    if (chroma.luma_stopped) return;
  }
  const YV12_BUFFER_CONFIG *const src = pool->src;
  const YV12_BUFFER_CONFIG *const dst = &cand->frame.buf;
  int64_t raw = cand->luma_sse;
  raw += avm_highbd_sse(src->u_buffer, src->uv_stride, dst->u_buffer,
                        dst->uv_stride, src->uv_width, src->uv_height);
  raw += avm_highbd_sse(src->v_buffer, src->uv_stride, dst->v_buffer,
                        dst->uv_stride, src->uv_width, src->uv_height);
  cand->raw_sse = raw;
  cand->full_rdcost = (int64_t)RDCOST_DBL_WITH_NATIVE_BD_DIST(
      pool->rdmult, pool->luma_rate_cost, raw, pool->bit_depth);
  cand->full_valid = 1;
  if (task->shared_neighbor != NULL) {
    tip_atomic_min_i64(task->shared_neighbor, cand->full_rdcost);
  }
  if (task->shared_incumbent != NULL) {
    tip_atomic_min_i64(task->shared_incumbent, cand->full_rdcost);
  }
}

static int tip_cand_driver_hook(void *arg1, void *arg2) {
  (void)arg2;
  tip_enc_lfmt_qos();
  tip_cand_eval((TipCandTask *)arg1);
  return 1;
}

static int tip_cand_pool_init(TipCandPool *const pool, AV2_COMP *cpi,
                              TipEncTeam *const team, const int lf_enabled,
                              const int defer_chroma, const int num_planes,
                              const YV12_BUFFER_CONFIG *const src,
                              const int64_t rdmult) {
  memset(pool, 0, sizeof(*pool));
  AV2_COMMON *const cm = &cpi->common;
  if (team == NULL || team->num_aux < 1) return 0;
  // Give every concurrent offset candidate its own leader lane plus at least
  // one synthesis helper while dividing the team between offsets and spatial
  // work. Leaders also help synthesize while waiting for band readiness.
  int max_spec = AVMMIN(4, AVMMAX(1, (team->num_aux + 1) / 2));
  const size_t bytes_per_cand =
      (size_t)cm->width * (size_t)cm->height * 6u + (2u << 20);
  const size_t cap = (128u << 20);
  int mem_spec = bytes_per_cand > 0 ? (int)(cap / bytes_per_cand) : 1;
  if (mem_spec < 1) return 0;
  if (max_spec > mem_spec) max_spec = mem_spec;
  if (max_spec < 1) return 0;
  pool->cands =
      (TipCand *)avm_calloc((size_t)max_spec, sizeof(*pool->cands));
  if (pool->cands == NULL) return 0;
  pool->cpi = cpi;
  pool->team = team;
  pool->num_cands = 0;
  pool->lf_enabled = lf_enabled;
  pool->defer_chroma = defer_chroma;
  pool->num_planes = num_planes;
  pool->src = src;
  pool->rdmult = rdmult;
  pool->luma_rate_cost = (int64_t)(13 << 5);
  pool->bit_depth = cm->seq_params.bit_depth;
  for (int i = 0; i < max_spec; ++i) {
    TipCand *const cand = &pool->cands[i];
    cand->cm = *cm;
    memset(&cand->frame, 0, sizeof(cand->frame));
    cand->frame.frame_type = INTER_FRAME;
    if (avm_realloc_frame_buffer(
            &cand->frame.buf, cm->width, cm->height,
            cm->seq_params.subsampling_x, cm->seq_params.subsampling_y,
            cpi->oxcf.border_in_pixels, cm->features.byte_alignment, NULL,
            NULL, NULL, false) != 0) {
      break;
    }
    cand->cm.tip_ref.tip_frame = &cand->frame;
    cand->cm.tip_ref.tmp_tip_frame = &cand->frame;
    cand->search_ctx = av2_tip_enc_search_ctx_create(
        &cand->cm,
        ROUND_POWER_OF_TWO(cand->cm.mi_params.mi_cols, TMVP_SHIFT_BITS));
    if (cand->search_ctx == NULL) {
      avm_free_frame_buffer(&cand->frame.buf);
      break;
    }
    cand->ready = 1;
    pool->num_cands++;
  }
  if (pool->num_cands < 1) {
    for (int i = 0; i < max_spec; ++i) {
      if (pool->cands[i].search_ctx != NULL)
        av2_tip_enc_search_ctx_destroy(pool->cands[i].search_ctx);
      avm_free_frame_buffer(&pool->cands[i].frame.buf);
    }
    avm_free(pool->cands);
    pool->cands = NULL;
    pool->num_cands = 0;
    return 0;
  }
  return 1;
}

static void tip_cand_pool_destroy(TipCandPool *const pool) {
  if (pool == NULL || pool->cands == NULL) return;
  for (int i = 0; i < pool->num_cands; ++i) {
    TipCand *const cand = &pool->cands[i];
    if (cand->search_ctx != NULL)
      av2_tip_enc_search_ctx_destroy(cand->search_ctx);
    avm_free_frame_buffer(&cand->frame.buf);
  }
  // Free any partially initialized trailing candidate frames.
  avm_free(pool->cands);
  pool->cands = NULL;
  pool->num_cands = 0;
}

static INLINE int compute_tip_direct_output_mode_RD(
    AV2_COMP *cpi, uint8_t *dest, size_t *size, int64_t *sse, int64_t *rate,
    int *largest_tile_id, TipNormalSseCache *normal_sse_cache) {
  AV2_COMMON *const cm = &cpi->common;

  if (av2_tip_direct_output_allowed(cm)) {
    const bool early_term = cpi->sf.hl_sf.early_term_tip_direct_output_search;
    // Size and distortion of the normally coded frame, for the early
    // termination.
    size_t coded_size = 0;
    int64_t coded_sse = 0;
    if (early_term) {
      int coded_largest_tile_id = 0;
      av2_finalize_encoded_frame(cpi);
      if (av2_pack_bitstream(cpi, dest, &coded_size, &coded_largest_tile_id) !=
          AVM_CODEC_OK)
        return AVM_CODEC_ERROR;
      coded_sse = av2_enc_tip_sse(cpi, cpi->source, &cm->cur_frame->buf,
                                  1 /* include_chroma */);
      if (normal_sse_cache != NULL)
        tip_cache_normal_sse(cpi, normal_sse_cache, coded_sse);
    }

    void *const tip_search_ctx = av2_tip_enc_search_ctx_create(
        cm, ROUND_POWER_OF_TWO(cm->mi_params.mi_cols, TMVP_SHIFT_BITS));
    TipEncTeam *const tip_team = tip_enc_team_create(cpi);
    cm->features.tip_frame_mode = TIP_FRAME_AS_OUTPUT;

    // These two variables must be false when using TIP_FRAME_AS_OUTPUT.
    // So, we first backup the original values, then set them to false and
    // restore original values after the search.
    const int backup_coded_lossless = cm->features.coded_lossless;
    const int backup_all_lossless = cm->features.all_lossless;
    cm->features.coded_lossless = 0;
    cm->features.all_lossless = 0;

    ThreadData *const td = &cpi->td;
    tip_enc_setup_frame_mt(tip_team, cpi, &td->mb.e_mbd, NULL,
                           td->mb.tmp_conv_dst, av2_enc_calc_subpel_params,
                           0 /* copy_refined_mvs */, 0, av2_num_planes(cm), 1,
                           tip_search_ctx);

    const int64_t rdmult =
        av2_compute_rd_mult(cpi, cm->quant_params.base_qindex);

    // The ranked bands are measured before the TIP frame loop filter, like the
    // candidates ranked on them.
    const int rank_period = cpi->sf.hl_sf.tip_direct_output_rank_band_period;
    TipRankBands rank_bands;
    av2_zero(rank_bands);
    if (rank_period > 0)
      av2_tip_rank_begin(cpi, rdmult, rank_period, &rank_bands);

    if (cm->seq_params.enable_lf_sub_pu && cm->features.allow_lf_sub_pu) {
      const int u_ac_delta_q_backup = cm->quant_params.u_ac_delta_q;
      const int v_ac_delta_q_backup = cm->quant_params.v_ac_delta_q;
      const int base_qindex_backup = cm->quant_params.base_qindex;
      if (cm->seq_params.enable_tip_explicit_qp == 0) {
        const int avg_u_ac_delta_q =
            (cm->tip_ref.ref_frame_buffer[0]->u_ac_delta_q +
             cm->tip_ref.ref_frame_buffer[1]->u_ac_delta_q + 1) >>
            1;
        const int avg_v_ac_delta_q =
            (cm->tip_ref.ref_frame_buffer[0]->v_ac_delta_q +
             cm->tip_ref.ref_frame_buffer[1]->v_ac_delta_q + 1) >>
            1;
        const int avg_base_qindex =
            (cm->tip_ref.ref_frame_buffer[0]->base_qindex +
             cm->tip_ref.ref_frame_buffer[1]->base_qindex + 1) >>
            1;
        cm->cur_frame->u_ac_delta_q = cm->quant_params.u_ac_delta_q =
            avg_u_ac_delta_q;
        cm->cur_frame->v_ac_delta_q = cm->quant_params.v_ac_delta_q =
            avg_v_ac_delta_q;
        cm->cur_frame->base_qindex = cm->quant_params.base_qindex =
            avg_base_qindex;
      }
      search_tip_filter_level(cpi, cm);
      init_tip_lf_parameter(cm, 0, av2_num_planes(cm));
      av2_enc_loop_filter_tip_frame(cpi, 0, av2_num_planes(cm));
      if (cm->seq_params.enable_tip_explicit_qp == 0) {
        cm->cur_frame->u_ac_delta_q = cm->quant_params.u_ac_delta_q =
            u_ac_delta_q_backup;
        cm->cur_frame->v_ac_delta_q = cm->quant_params.v_ac_delta_q =
            v_ac_delta_q_backup;
        cm->cur_frame->base_qindex = cm->quant_params.base_qindex =
            base_qindex_backup;
      }
      avm_extend_frame_borders(&cm->tip_ref.tip_frame->buf, av2_num_planes(cm),
                               0);
    }

    // Compute sse and rate.
    YV12_BUFFER_CONFIG *tip_frame_buf = &cm->tip_ref.tip_frame->buf;
    cm->tip_interp_filter = MULTITAP_SHARP;
    const int search_dir[8][2] = {
      { -1, -1 }, { -1, 0 }, { -1, 1 }, { 0, -1 },
      { 0, 1 },   { 1, -1 }, { 1, 0 },  { 1, 1 },
    };
    int64_t best_sse = av2_enc_tip_sse(cpi, cpi->source, tip_frame_buf,
                                       1 /* include_chroma */);
    // SSE of the zero-offset MULTITAP_SHARP build.
    const int64_t frame_sse0 = best_sse;

    if (early_term) {
      const int64_t coded_bits = (coded_size << 3);
      const double coded_rdcost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
          rdmult, coded_bits << 5, coded_sse, cm->seq_params.bit_depth);
      const double tip_rdcost_bound = RDCOST_DBL_WITH_NATIVE_BD_DIST(
          rdmult, TIP_OUTPUT_MIN_BITS << 5,
          best_sse * 100 /
              (100 + cpi->sf.hl_sf.tip_direct_output_early_term_margin_pct),
          cm->seq_params.bit_depth);
      if (tip_rdcost_bound >= coded_rdcost) {
        *sse = INT64_MAX;
        *rate = INT64_MAX;
        cm->features.coded_lossless = backup_coded_lossless;
        cm->features.all_lossless = backup_all_lossless;
        cm->features.tip_frame_mode = TIP_FRAME_AS_REF;
        tip_enc_team_destroy(tip_team);
        av2_tip_enc_search_ctx_destroy(tip_search_ctx);
        return AVM_CODEC_OK;
      }
    }

    if (rank_period > 0) {
      best_sse = av2_tip_rank_search(cpi, &rank_bands, frame_sse0);
    } else {
      int_mv ref_mv;
      ref_mv.as_int = 0;

    int sym_rate_cost = 1;
    int_mv best_mv = ref_mv;
    // Unpriced SSE of the best motion offset under MULTITAP_SHARP, which is
    // the interpolation used throughout the offset search.
    int64_t best_motion_sse = best_sse;
    best_sse = (int64_t)RDCOST_DBL_WITH_NATIVE_BD_DIST(
        rdmult, (sym_rate_cost << 5), best_sse, cm->seq_params.bit_depth);
    int best_center[2] = { 0, 0 };

    int search_step = 8;
    int coarse_stable = 0;
    const int allow_coarse_stop = !frame_is_kf_gf_arf(cpi);
    // Without sub-PU MV refinement, chroma prediction does not depend on the
    // luma plane. Synthesize luma first and defer both chroma planes until the
    // luma RD bound accepts the offset.
    const int defer_chroma = !is_any_mv_refinement_allowed_in_tip(cm);
    const int num_planes = av2_num_planes(cm);
    TipCandPool cand_pool;
    memset(&cand_pool, 0, sizeof(cand_pool));
    const int tip_lf_enabled = cm->seq_params.enable_lf_sub_pu &&
                               cm->features.allow_lf_sub_pu &&
                               cm->lf.apply_deblocking_filter_tip;
    const int have_cand_pool = tip_cand_pool_init(
        &cand_pool, cpi, tip_team, tip_lf_enabled, defer_chroma, num_planes,
        cpi->source, rdmult);
    sym_rate_cost = 13;
    while (search_step > 0) {
      const uint64_t prev_best_mv_as_int = best_mv.as_int;
      int64_t best_neighbor_sse = INT64_MAX;
      int_mv legal_mv[8];
      int legal_n = 0;
      for (int idx = 0; idx < 8; ++idx) {
        ref_mv.as_mv.row = best_center[0] + search_dir[idx][0] * search_step;
        ref_mv.as_mv.col = best_center[1] + search_dir[idx][1] * search_step;
        if (abs(ref_mv.as_mv.row) > 15 || abs(ref_mv.as_mv.col) > 15) continue;
        legal_mv[legal_n++] = ref_mv;
      }
      if (!have_cand_pool) {
        for (int li = 0; li < legal_n; ++li) {
          ref_mv = legal_mv[li];
          cm->tip_global_motion.as_int = ref_mv.as_int;
          if (defer_chroma) {
            tip_enc_setup_frame_mt(
                tip_team, cpi, &td->mb.e_mbd, NULL, td->mb.tmp_conv_dst,
                av2_enc_calc_subpel_params, 0 /* copy_refined_mvs */, 0, 1,
                0 /* extend_borders */, tip_search_ctx);
          } else {
            tip_enc_setup_frame_mt(tip_team, cpi, &td->mb.e_mbd, NULL,
                                   td->mb.tmp_conv_dst,
                                   av2_enc_calc_subpel_params,
                                   0 /* copy_refined_mvs */, 0, num_planes,
                                   1 /* extend_borders */, tip_search_ctx);
          }
          if (cm->seq_params.enable_lf_sub_pu &&
              cm->features.allow_lf_sub_pu) {
            if (defer_chroma) {
              av2_enc_loop_filter_tip_frame(cpi, 0, 1);
            } else {
              av2_enc_loop_filter_tip_frame(cpi, 0, num_planes);
            }
          }
          const int64_t luma_rate_cost = (int64_t)(sym_rate_cost << 5);
          int luma_stopped = 0;
          int64_t this_sse = tip_luma_sse_bounded_mt(
              cpi, cpi->source, tip_frame_buf, rdmult, luma_rate_cost,
              cm->seq_params.bit_depth, best_sse, best_neighbor_sse,
              &luma_stopped);
          if (luma_stopped) continue;
          const int64_t luma_rdcost =
              (int64_t)RDCOST_DBL_WITH_NATIVE_BD_DIST(
                  rdmult, luma_rate_cost, this_sse, cm->seq_params.bit_depth);
          if (luma_rdcost < best_neighbor_sse)
            best_neighbor_sse = luma_rdcost;
          if (luma_rdcost >= best_sse) continue;
          if (defer_chroma) {
            tip_enc_setup_frame_mt(
                tip_team, cpi, &td->mb.e_mbd, NULL, td->mb.tmp_conv_dst,
                av2_enc_calc_subpel_params, 0 /* copy_refined_mvs */, 1,
                num_planes, 1 /* extend_borders */, tip_search_ctx);
            if (cm->seq_params.enable_lf_sub_pu &&
                cm->features.allow_lf_sub_pu) {
              av2_enc_loop_filter_tip_frame(cpi, 1, num_planes);
            }
          }
          this_sse += avm_highbd_sse(
              cpi->source->u_buffer, cpi->source->uv_stride,
              tip_frame_buf->u_buffer, tip_frame_buf->uv_stride,
              cpi->source->uv_width, cpi->source->uv_height);
          this_sse += avm_highbd_sse(
              cpi->source->v_buffer, cpi->source->uv_stride,
              tip_frame_buf->v_buffer, tip_frame_buf->uv_stride,
              cpi->source->uv_width, cpi->source->uv_height);
          const int64_t raw_this_sse = this_sse;
          this_sse = (int64_t)RDCOST_DBL_WITH_NATIVE_BD_DIST(
              rdmult, (sym_rate_cost << 5), this_sse, cm->seq_params.bit_depth);
          if (this_sse < best_neighbor_sse) best_neighbor_sse = this_sse;
          if (this_sse < best_sse) {
            best_mv = ref_mv;
            best_sse = this_sse;
            best_motion_sse = raw_this_sse;
          }
        }
      } else {
        // R49: evaluate up to cand_pool.num_cands offsets simultaneously.
        // Each candidate gets a private TIP frame/motion field; the team is
        // divided into per-candidate leader lanes plus synthesis helpers.
        const int max_batch = cand_pool.num_cands;
        for (int base = 0; base < legal_n; base += max_batch) {
          const int m = AVMMIN(max_batch, legal_n - base);
          TipCandTask tasks[4];
          const int helper_total = tip_team->num_aux - (m - 1);
          int64_t shared_incumbent = best_sse;
          int64_t shared_neighbor = best_neighbor_sse;
          for (int c = 0; c < m; ++c) {
            TipCandTask *const task = &tasks[c];
            memset(task, 0, sizeof(*task));
            task->pool = &cand_pool;
            task->cand = &cand_pool.cands[c];
            task->ref_mv = legal_mv[base + c];
            task->incumbent_cost = best_sse;
            task->shared_incumbent = &shared_incumbent;
            task->shared_neighbor = &shared_neighbor;
            if (c == 0) {
              task->leader_xd = &td->mb.e_mbd;
              task->leader_tmp = td->mb.tmp_conv_dst;
            } else {
              const int drv = c - 1;
              task->leader_xd = &tip_team->workers[drv].wd.xd;
              task->leader_tmp = tip_team->workers[drv].wd.tmp_conv_dst;
            }
            const int hstart = (m - 1) + (helper_total * c) / m;
            const int hend = (m - 1) + (helper_total * (c + 1)) / m;
            for (int h = hstart; h < hend; ++h) {
              task->aux_idx[task->n_aux++] = h;
            }
          }
          const AVxWorkerInterface *const winterface =
              avm_get_worker_interface();
          for (int c = 1; c < m; ++c) {
            const int drv = c - 1;
            AVxWorker *const worker = &tip_team->aux_workers[drv];
            worker->hook = tip_cand_driver_hook;
            worker->data1 = &tasks[c];
            worker->data2 = NULL;
            winterface->launch(worker);
          }
          tip_cand_eval(&tasks[0]);
          for (int c = 1; c < m; ++c) {
            const int drv = c - 1;
            if (!winterface->sync(&tip_team->aux_workers[drv])) {
              assert(0 && "TIP offset worker failed");
            }
          }
          // Reduce completed candidate results in neighbor order.
          for (int c = 0; c < m; ++c) {
            TipCand *const cand = tasks[c].cand;
            if (cand->luma_stopped || cand->luma_rdcost == INT64_MAX) continue;
            if (cand->luma_rdcost < best_neighbor_sse)
              best_neighbor_sse = cand->luma_rdcost;
            if (cand->luma_rdcost >= best_sse) continue;
            if (!cand->full_valid) continue;
            if (cand->full_rdcost < best_neighbor_sse)
              best_neighbor_sse = cand->full_rdcost;
            if (cand->full_rdcost < best_sse) {
              best_mv = tasks[c].ref_mv;
              best_sse = cand->full_rdcost;
              best_motion_sse = cand->raw_sse;
            }
          }
        }
      }
      const int center_moved = best_mv.as_int != prev_best_mv_as_int;
      const int neighbor_trails_5pct =
          best_neighbor_sse != INT64_MAX &&
          (double)best_neighbor_sse >= 1.05 * (double)best_sse;
      const int step_stable = !center_moved && neighbor_trails_5pct;
      if (search_step == 8) {
        coarse_stable = allow_coarse_stop && step_stable;
      } else if (search_step == 4 && coarse_stable && step_stable) {
        // Both coarse probes left the center in place and all neighbors trail
        // it by at least 5%; the finer probes cannot recover on this basin.
        break;
      }
      best_center[0] = best_mv.as_mv.row;
      best_center[1] = best_mv.as_mv.col;
      search_step >>= 1;
    }
    tip_cand_pool_destroy(&cand_pool);

    cm->tip_global_motion = best_mv;

    // The sharp-filter motion result is one candidate of the final filter
    // search. Seed the incumbent with it so non-sharp filters can stop scoring
    // as soon as their partial SSE strictly exceeds a bound they cannot beat.
    // Ties keep the lower filter index, matching the original evaluation order.
    best_sse = best_motion_sse;
    InterpFilter best_interp_filter = MULTITAP_SHARP;

    for (InterpFilter interp_filter = EIGHTTAP_REGULAR;
         interp_filter <= MULTITAP_SHARP; ++interp_filter) {
      cm->tip_interp_filter = interp_filter;
      int64_t this_sse;
      if (interp_filter == MULTITAP_SHARP) {
        // The winning motion was already measured with MULTITAP_SHARP under
        // the same loop-filter state, so the final sharp slot can reuse its
        // unpriced SSE instead of synthesizing and scoring the frame again.
        this_sse = best_motion_sse;
      } else {
        av2_setup_tip_frame_ctx(tip_search_ctx, cm, &td->mb.e_mbd, NULL,
                                td->mb.tmp_conv_dst,
                                av2_enc_calc_subpel_params,
                                0 /* copy_refined_mvs */);
        if (cm->seq_params.enable_lf_sub_pu && cm->features.allow_lf_sub_pu) {
          av2_enc_loop_filter_tip_frame(cpi, 0, av2_num_planes(cm));
        }

        this_sse = avm_highbd_get_y_sse(cpi->source, tip_frame_buf);
        if (this_sse <= best_sse) {
          this_sse += avm_highbd_sse(
              cpi->source->u_buffer, cpi->source->uv_stride,
              tip_frame_buf->u_buffer, tip_frame_buf->uv_stride,
              cpi->source->uv_width, cpi->source->uv_height);
          if (this_sse <= best_sse) {
            this_sse += avm_highbd_sse(
                cpi->source->v_buffer, cpi->source->uv_stride,
                tip_frame_buf->v_buffer, tip_frame_buf->uv_stride,
                cpi->source->uv_width, cpi->source->uv_height);
          }
        }
      }

      if (this_sse < best_sse ||
          (this_sse == best_sse && interp_filter < best_interp_filter)) {
        best_interp_filter = interp_filter;
        best_sse = this_sse;
      }
    }
      cm->tip_interp_filter = best_interp_filter;
    }
    av2_finalize_encoded_frame(cpi);
    if (av2_pack_bitstream(cpi, dest, size, largest_tile_id) != AVM_CODEC_OK) {
      tip_enc_team_destroy(tip_team);
      av2_tip_enc_search_ctx_destroy(tip_search_ctx);
      return AVM_CODEC_ERROR;
    }

    *sse = best_sse;

    const int64_t bits = (*size << 3);
    *rate = (bits << 5);  // To match scale.

    // Restore.
    cm->features.coded_lossless = backup_coded_lossless;
    cm->features.all_lossless = backup_all_lossless;
    cm->features.tip_frame_mode = TIP_FRAME_AS_REF;
    tip_enc_team_destroy(tip_team);
    av2_tip_enc_search_ctx_destroy(tip_search_ctx);
  }

  return AVM_CODEC_OK;
}

int av2_tip_first_try(AV2_COMP *cpi) {
  if (!av2_tip_first_search_begin(cpi)) return 0;
  int64_t sse = INT64_MAX;
  int64_t rate = INT64_MAX;
  int largest_tile_id = 0;
  compute_tip_direct_output_mode_RD(cpi, cpi->tip_first->dest,
                                    cpi->tip_first->size, &sse, &rate,
                                    &largest_tile_id, NULL);
  return av2_tip_first_search_end(cpi, sse, rate);
}

static INLINE int finalize_tip_mode(AV2_COMP *cpi, uint8_t *dest, size_t *size,
                                    int64_t *sse, int64_t *rate,
                                    int64_t tip_as_output_sse,
                                    int64_t tip_as_output_rate,
                                    int *largest_tile_id,
                                    const TipNormalSseCache *normal_sse_cache) {
  AV2_COMMON *const cm = &cpi->common;

  int64_t tip_as_ref_sse = INT64_MAX;
  int64_t tip_as_ref_rate = INT64_MAX;
  if (sse != NULL && rate != NULL) {
    tip_as_ref_sse = *sse;
    tip_as_ref_rate = *rate;
  } else {
    if (tip_normal_sse_cache_valid(cpi, normal_sse_cache)) {
      tip_as_ref_sse = normal_sse_cache->sse;
    } else {
      tip_as_ref_sse = av2_enc_tip_sse(cpi, cpi->source, &cm->cur_frame->buf,
                                       1 /* include_chroma */);
    }

    const int64_t bits = (*size << 3);
    tip_as_ref_rate = (bits << 5);  // To match scale.
  }

  const int64_t rdmult = av2_compute_rd_mult(cpi, cm->quant_params.base_qindex);

  const double normal_coding_rdcost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rdmult, tip_as_ref_rate, tip_as_ref_sse, cm->seq_params.bit_depth);
  const double tip_direct_output_rdcost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rdmult, tip_as_output_rate, tip_as_output_sse, cm->seq_params.bit_depth);
  if (av2_tip_first_finalize(
          cpi, tip_as_ref_rate, tip_as_ref_sse,
          tip_direct_output_rdcost < normal_coding_rdcost &&
              (!cm->features.coded_lossless || tip_as_output_sse == 0))) {
    cm->features.tip_frame_mode = TIP_FRAME_AS_OUTPUT;
    for (int plane = 0; plane < av2_num_planes(cm); plane++) {
      cm->cur_frame->ccso_info.ccso_enable[plane] = 0;
    }
    const int cur_order_hint = cm->current_frame.display_order_hint;
    if (!cm->has_both_sides_refs && cur_order_hint < INTER_REFS_PER_FRAME) {
      const int mvs_rows = cm->mi_params.mi_rows;
      const int mvs_cols = cm->mi_params.mi_cols;
      cpi->tip_mode_count[cur_order_hint] = mvs_rows * mvs_cols;
    }

    if (cm->seq_params.enable_tip_explicit_qp == 0) {
      const int avg_u_ac_delta_q =
          (cm->tip_ref.ref_frame_buffer[0]->u_ac_delta_q +
           cm->tip_ref.ref_frame_buffer[1]->u_ac_delta_q + 1) >>
          1;
      const int avg_v_ac_delta_q =
          (cm->tip_ref.ref_frame_buffer[0]->v_ac_delta_q +
           cm->tip_ref.ref_frame_buffer[1]->v_ac_delta_q + 1) >>
          1;
      const int avg_base_qindex =
          (cm->tip_ref.ref_frame_buffer[0]->base_qindex +
           cm->tip_ref.ref_frame_buffer[1]->base_qindex + 1) >>
          1;
      cm->cur_frame->u_ac_delta_q = cm->quant_params.u_ac_delta_q =
          avg_u_ac_delta_q;
      cm->cur_frame->v_ac_delta_q = cm->quant_params.v_ac_delta_q =
          avg_v_ac_delta_q;
      cm->cur_frame->base_qindex = cm->quant_params.base_qindex =
          avg_base_qindex;
    }

    set_primary_ref_frame(cpi);
    if (cm->features.primary_ref_frame == PRIMARY_REF_NONE ||
        cm->features.cross_frame_context == CROSS_FRAME_CONTEXT_DISABLED) {
      // use the default frame context values
      *cm->fc = *cm->default_frame_context;
    } else {
      *cm->fc = get_primary_ref_frame_buf(cm, cm->features.primary_ref_frame)
                    ->frame_context;
    }
    if (!cm->fc->initialized)
      avm_internal_error(&cm->error, AVM_CODEC_CORRUPT_FRAME,
                         "Uninitialized entropy context.");

    cm->cur_frame->frame_context = *cm->fc;
    const int num_planes = av2_num_planes(cm);
    ThreadData *const td = &cpi->td;
    void *const tip_search_ctx = av2_tip_enc_search_ctx_create(
        cm, ROUND_POWER_OF_TWO(cm->mi_params.mi_cols, TMVP_SHIFT_BITS));
    TipEncTeam *const tip_team = tip_enc_team_create(cpi);
    tip_enc_setup_frame_mt(tip_team, cpi, &td->mb.e_mbd, NULL,
                           td->mb.tmp_conv_dst, av2_enc_calc_subpel_params,
                           1 /* copy_refined_mvs */, 0, av2_num_planes(cm), 1,
                           tip_search_ctx);
    tip_enc_team_destroy(tip_team);
    av2_tip_enc_search_ctx_destroy(tip_search_ctx);
    if (cm->seq_params.enable_lf_sub_pu && cm->features.allow_lf_sub_pu) {
      init_tip_lf_parameter(cm, 0, av2_num_planes(cm));
      av2_enc_loop_filter_tip_frame(cpi, 0, av2_num_planes(cm));
      avm_extend_frame_borders(&cm->tip_ref.tip_frame->buf, av2_num_planes(cm),
                               0);
    }
    avm_yv12_copy_frame(&cm->tip_ref.tip_frame->buf, &cm->cur_frame->buf,
                        num_planes);

    cm->lf.apply_deblocking_filter[0] = 0;
    cm->lf.apply_deblocking_filter[1] = 0;
    cm->cdef_info.cdef_frame_enable = 0;
    cm->rst_info[0].frame_restoration_type = RESTORE_NONE;
    cm->rst_info[1].frame_restoration_type = RESTORE_NONE;
    cm->rst_info[2].frame_restoration_type = RESTORE_NONE;

    for (int p = 0; p < num_planes; ++p) {
      cm->rst_info[p].frame_filters_on = 0;
      cm->rst_info[p].temporal_pred_flag = 0;
      cm->cur_frame->rst_info[p].frame_filters_on = 0;
      cm->cur_frame->rst_info[p].temporal_pred_flag = 0;
    }

    for (int i = 0; i < INTER_REFS_PER_FRAME; ++i) {
      cm->global_motion[i] = default_warp_params;
      cm->cur_frame->global_motion[i] = default_warp_params;
    }
    cpi->gm_info.search_done = 0;

    // These two variables must be false when using TIP_FRAME_AS_OUTPUT.
    // So, we first backup the original values, then set them to false and
    // restore original values after the search.
    const int backup_coded_lossless = cm->features.coded_lossless;
    const int backup_all_lossless = cm->features.all_lossless;
    cm->features.coded_lossless = 0;
    cm->features.all_lossless = 0;

    av2_finalize_encoded_frame(cpi);
    if (av2_pack_bitstream(cpi, dest, size, largest_tile_id) != AVM_CODEC_OK)
      return AVM_CODEC_ERROR;

    // Restore.
    cm->features.coded_lossless = backup_coded_lossless;
    cm->features.all_lossless = backup_all_lossless;

    if (sse != NULL) {
      *sse = tip_as_output_sse;
    }
    if (rate != NULL) {
      *rate = tip_as_output_rate;
    }
  } else {
    cm->tip_global_motion.as_int = 0;
    cm->tip_interp_filter = MULTITAP_SHARP;
  }

  return AVM_CODEC_OK;
}

/*!\brief Parameters for representing LR flexible syntax.
 */
typedef struct {
  /*!\brief Mask of lr tool(s) to disable */
  uint8_t lr_tools_disable_mask[MAX_MB_PLANE];
  /*!\brief Number of lr tools enabled */
  int lr_tools_count[MAX_MB_PLANE];
  /*!\brief Number of lr options in switchable mode */
  int lr_switchable_tools_count[MAX_MB_PLANE];
  /*!\brief Number of lr modes available at frame level */
  int lr_frame_tools_count[MAX_MB_PLANE];
} LrParams;

static void store_lr_parameters(AV2_COMMON *const cm, LrParams *lr_params) {
  const int num_planes = av2_num_planes(cm);
  FeatureFlags *const fea_params = &cm->features;

  for (int i = 0; i < num_planes; ++i) {
    lr_params->lr_tools_disable_mask[i] = fea_params->lr_tools_disable_mask[i];
    lr_params->lr_tools_count[i] = fea_params->lr_tools_count[i];
    lr_params->lr_switchable_tools_count[i] =
        fea_params->lr_switchable_tools_count[i];
    lr_params->lr_frame_tools_count[i] = fea_params->lr_frame_tools_count[i];
  }
}

static void restore_lr_parameters(AV2_COMMON *const cm,
                                  const LrParams *lr_params) {
  const int num_planes = av2_num_planes(cm);
  FeatureFlags *const fea_params = &cm->features;

  for (int i = 0; i < num_planes; ++i) {
    fea_params->lr_tools_disable_mask[i] = lr_params->lr_tools_disable_mask[i];
    fea_params->lr_tools_count[i] = lr_params->lr_tools_count[i];
    fea_params->lr_switchable_tools_count[i] =
        lr_params->lr_switchable_tools_count[i];
    fea_params->lr_frame_tools_count[i] = lr_params->lr_frame_tools_count[i];
  }
}

/*!\brief Recode loop or a single loop for encoding one frame, followed by
 * in-loop deblocking filters, CDEF filters, and restoration filters.
 *
 * \ingroup high_level_algo
 * \callgraph
 * \callergraph
 *
 * \param[in]    cpi             Top-level encoder structure
 * \param[in]    size            Bitstream size
 * \param[in]    dest            Bitstream output
 * \param[in]    sse             Total distortion of the frame
 * \param[in]    rate            Total rate of the frame
 * \param[in]    largest_tile_id Tile id of the last tile
 *
 * \return Returns a value to indicate if the encoding is done successfully.
 * \retval #AVM_CODEC_OK
 * \retval #AVM_CODEC_ERROR
 */
static int encode_with_recode_loop_and_filter(AV2_COMP *cpi, size_t *size,
                                              uint8_t *dest, int64_t *sse,
                                              int64_t *rate,
                                              int *largest_tile_id) {
#if CONFIG_COLLECT_COMPONENT_TIMING
  start_timing(cpi, encode_with_recode_loop_time);
#endif
  int err;

  AV2_COMMON *const cm = &cpi->common;
  av2_tip_first_frame_start(cpi, dest, size);

  if (cpi->sf.hl_sf.recode_loop == DISALLOW_RECODE)
    err = encode_without_recode(cpi);
  else
    err = encode_with_recode_loop(cpi, size, dest);
#if CONFIG_COLLECT_COMPONENT_TIMING
  end_timing(cpi, encode_with_recode_loop_time);
#endif
  if (err != AVM_CODEC_OK) {
    if (err == -1) {
      // special case as described in encode_with_recode_loop().
      // Encoding was skipped.
      err = AVM_CODEC_OK;
      if (sse != NULL) *sse = INT64_MAX;
      if (rate != NULL) *rate = INT64_MAX;
      *largest_tile_id = 0;
    }
    return err;
  }

  SequenceHeader *const seq_params = &cm->seq_params;
  ColorInfo *const color_info = &cm->ci_params_encoder.color_info;
  if (cm->bru.enabled && cm->current_frame.frame_type != KEY_FRAME) {
    enc_bru_swap_stage(cpi);
  }

  const int num_planes = av2_num_planes(cm);
  for (int p = 0; p < num_planes; ++p) {
    cm->cur_frame->rst_info[p].frame_filters_on = 0;
  }

  // Special case code to reduce pulsing when key frames are forced at a
  // fixed interval. Note the reconstruction error if it is the frame before
  // the force key frame
  if (cpi->rc.next_key_frame_forced && cpi->rc.frames_to_key == 1) {
    cpi->ambient_err = avm_highbd_get_y_sse(cpi->source, &cm->cur_frame->buf);
  }

  cm->cur_frame->buf.color_primaries = color_info->color_primaries;
  cm->cur_frame->buf.transfer_characteristics =
      color_info->transfer_characteristics;
  cm->cur_frame->buf.matrix_coefficients = color_info->matrix_coefficients;
  cm->cur_frame->buf.monochrome = seq_params->monochrome;
  cm->cur_frame->buf.chroma_sample_position =
      cm->ci_params_encoder.ci_chroma_sample_position[0];
  cm->cur_frame->buf.color_range = color_info->full_range_flag;
  cm->cur_frame->buf.render_width = cm->render_width;
  cm->cur_frame->buf.render_height = cm->render_height;
  cm->cur_frame->buf.bit_depth = (unsigned int)seq_params->bit_depth;

  uint8_t master_lr_tools_disable_mask[2] = {
    cm->seq_params.lr_tools_disable_mask[0],
    cm->seq_params.lr_tools_disable_mask[1]
  };
  av2_set_lr_tools(master_lr_tools_disable_mask[0], 0, &cm->features);
  av2_set_lr_tools(master_lr_tools_disable_mask[1], 1, &cm->features);
  av2_set_lr_tools(master_lr_tools_disable_mask[1], 2, &cm->features);

  // Pick the loop filter level for the frame.
  av2_region_reset(&cm->cur_frame->buf);
  if (!cm->bru.frame_inactive_flag && !cm->bridge_frame_info.is_bridge_frame &&
      !cpi->tip_first->skip_normal_encode) {
    sync_delta_q_for_loop_filter(cpi);
    loopfilter_frame(cpi, cm);
  }
  int64_t tip_as_output_sse = INT64_MAX;
  int64_t tip_as_output_rate = INT64_MAX;
  TipNormalSseCache normal_sse_cache = { 0 };

  if (!av2_tip_first_load_search(cpi, &tip_as_output_sse, &tip_as_output_rate))
    compute_tip_direct_output_mode_RD(cpi, dest, size, &tip_as_output_sse,
                                      &tip_as_output_rate, largest_tile_id,
                                      &normal_sse_cache);

  // TODO(debargha): Fix mv search range on encoder side
  // avm_extend_frame_inner_borders(&cm->cur_frame->buf, av2_num_planes(cm));
  avm_extend_frame_borders(&cm->cur_frame->buf, av2_num_planes(cm), 0);
  // The reconstruction and its borders are now final (filters, TIP
  // substitution and border extension have completed); release it to
  // dependent region readers (R24).
  av2_region_publish_all(&cm->cur_frame->buf);

#ifdef OUTPUT_YUV_REC
  avm_write_one_yuv_frame(cm, &cm->cur_frame->buf);
#endif

  MACROBLOCKD *xd = &cpi->td.mb.e_mbd;
  if (cm->seq_params.enable_band_metadata) avm_band_search(cpi, cm, xd);

  // For primary_ref_frame and derived_primary_ref_frame, if one of them is
  // PRIMARY_REF_NONE, the other one is also PRIMARY_REF_NONE.
  assert(IMPLIES(cm->features.derived_primary_ref_frame == PRIMARY_REF_NONE,
                 cm->features.primary_ref_frame == PRIMARY_REF_NONE));
  assert(IMPLIES(cm->features.primary_ref_frame == PRIMARY_REF_NONE,
                 cm->features.derived_primary_ref_frame == PRIMARY_REF_NONE));

  if (cm->features.primary_ref_frame != PRIMARY_REF_NONE &&
      !cpi->error_resilient_frame_seen &&
      !cpi->sf.rt_sf.disable_primary_ref_frame_search &&
      !cpi->tip_first->skip_normal_encode) {
    const int n_refs = cm->ref_frames_info.num_total_refs;
    //    int frame_size[REF_FRAMES];
    int best_ref_idx = -1;
    int best_frame_size = INT32_MAX;
    int cur_frame_size = INT32_MAX;
    // Save LR parameters
    LrParams lr_params = { { 0 }, { 0 }, { 0 }, { 0 } };
    store_lr_parameters(cm, &lr_params);
    int obu_written_status = cpi->obu_is_written;
    cpi->obu_is_written = true;

    // Save segmentation state before the search loop so we can restore it
    // for candidates that match the original primary ref, and recompute it
    // for candidates that differ.
    uint8_t *const saved_last_frame_seg_map = cm->last_frame_seg_map;
    const uint8_t saved_temporal_update = cm->seg.temporal_update;
    const uint8_t saved_update_map = cm->seg.update_map;
    int best_temporal_update = saved_temporal_update;

    for (int i = 0; i < n_refs; ++i) {
      const int temp_map_idx = get_ref_frame_map_idx(cm, i);
      const RefCntBuffer *const temp_ref_buf = cm->ref_frame_map[temp_map_idx];
      assert(temp_ref_buf != NULL);
      if (temp_ref_buf != NULL && temp_ref_buf->is_restricted) continue;
      if (temp_ref_buf->frame_type != INTER_FRAME) continue;
      if (cm->bru.enabled && i == cm->bru.update_ref_idx) continue;

      *cm->fc = temp_ref_buf->frame_context;

      if (!cm->fc->initialized)
        avm_internal_error(&cm->error, AVM_CODEC_CORRUPT_FRAME,
                           "Uninitialized entropy context.");

      // For each candidate primary ref, recompute the segmap coding method
      // (temporal_update / seg_id_predicted) using that candidate's seg_map, so
      // the bitstream size comparison is accurate.
      int temporal_update_allowed = 0;
      if (cm->seg.enabled) {
        if (i == cm->features.primary_ref_frame) {
          // Restore original state for the default primary ref.
          cm->last_frame_seg_map = saved_last_frame_seg_map;
          cm->seg.update_map = saved_update_map;
          if (cm->seg.update_map && cm->current_frame.frame_type != S_FRAME &&
              !cm->bru.enabled && cm->last_frame_seg_map)
            temporal_update_allowed = 1;
        } else {
          // Conservatively force update_map=1, in theory update_map could
          // remain 0, but that would necessitate comparing the two seg maps.
          cm->seg.update_map = 1;
          if (temp_ref_buf->seg.enabled &&
              cm->mi_params.mi_rows == temp_ref_buf->mi_rows &&
              cm->mi_params.mi_cols == temp_ref_buf->mi_cols) {
            cm->last_frame_seg_map = temp_ref_buf->seg_map;
          } else {
            cm->last_frame_seg_map = NULL;
          }
          if (cm->current_frame.frame_type != S_FRAME && !cm->bru.enabled &&
              cm->last_frame_seg_map)
            temporal_update_allowed = 1;
        }
      }

      for (int temporal_update = 0;
           temporal_update < (temporal_update_allowed + 1); ++temporal_update) {
        cm->seg.temporal_update = temporal_update;

        av2_finalize_encoded_frame(cpi);
        // Storing/restoring cm->features.primary_ref_frame isn't needed here
        // since it always takes 3 bits for primary_ref_frame signaling.
        // For cases allowing primary_ref_frame search, cpi->signal_primary_ref_
        // frame should be 0 before primary_ref_frame search. Here no need to
        // store previous cpi->signal_primary_ref_frame value.
        // cpi->signal_primary_ref_frame =
        //     cm->features.derived_primary_ref_frame != i;
        size_t temp_size;
        int temp_largest_tile_id = 0;  // Output from bitstream: unused here
        if (av2_pack_bitstream(cpi, dest, &temp_size, &temp_largest_tile_id) !=
            AVM_CODEC_OK) {
          return AVM_CODEC_ERROR;
        }
        restore_lr_parameters(cm, &lr_params);

        const int frame_size = (int)(temp_size);
        if (cm->features.primary_ref_frame == i &&
            temporal_update == saved_temporal_update)
          cur_frame_size = frame_size;
        if (frame_size < best_frame_size) {
          best_frame_size = frame_size;
          best_ref_idx = i;
          best_temporal_update = temporal_update;
        }
      }  // for temporal_update
    }
    // recover the obu_is_written status
    cpi->obu_is_written = obu_written_status;
    if (cm->features.primary_ref_frame != best_ref_idx &&
        best_frame_size < cur_frame_size) {
      cm->features.primary_ref_frame = best_ref_idx;
    }
    cpi->signal_primary_ref_frame = cm->features.derived_primary_ref_frame !=
                                    cm->features.primary_ref_frame;
    if (cpi->signal_primary_ref_frame) {
      int tmp_ref_frame[2];
      choose_primary_secondary_ref_frame(cm, tmp_ref_frame, 1);
      cm->features.derived_primary_ref_frame = tmp_ref_frame[0];
      cm->features.derived_secondary_ref_frame = tmp_ref_frame[1];
    }

    // Set last_frame_seg_map and temporal_update to match the chosen primary
    // ref frame for the final bitstream packing.
    if (cm->seg.enabled) {
      if (!cpi->signal_primary_ref_frame) {
        // No change from original — restore saved state.
        cm->last_frame_seg_map = saved_last_frame_seg_map;
        cm->seg.temporal_update = best_temporal_update;
        cm->seg.update_map = saved_update_map;
      } else {
        // Conservatively force update_map=1, in theory update_map could remain
        // 0, but that would necessitate comparing the two seg maps.
        cm->seg.update_map = 1;
        const RefCntBuffer *const chosen_ref = get_primary_ref_frame_buf(
            cm, cm->features.derived_primary_ref_frame);
        if (chosen_ref && chosen_ref->seg.enabled &&
            cm->mi_params.mi_rows == chosen_ref->mi_rows &&
            cm->mi_params.mi_cols == chosen_ref->mi_cols) {
          cm->last_frame_seg_map = chosen_ref->seg_map;
        } else {
          cm->last_frame_seg_map = NULL;
        }
        cm->seg.temporal_update = best_temporal_update;
      }
    }

    const int map_idx =
        get_ref_frame_map_idx(cm, cm->features.primary_ref_frame);
    const RefCntBuffer *const ref_buf = cm->ref_frame_map[map_idx];
    if (cm->bru.enabled &&
        cm->features.primary_ref_frame == cm->bru.update_ref_idx)
      *cm->fc = cm->bru.update_ref_fc;
    else
      *cm->fc = ref_buf->frame_context;
    if (!cm->fc->initialized)
      avm_internal_error(&cm->error, AVM_CODEC_CORRUPT_FRAME,
                         "Uninitialized entropy context.");
    if (cm->features.cross_frame_context == CROSS_FRAME_CONTEXT_DISABLED) {
      av2_set_default_frame_contexts(cm);
    } else {
      int ref_frame_used = PRIMARY_REF_NONE;
      int secondary_map_idx = INVALID_IDX;
      get_secondary_reference_frame_idx(cm, &ref_frame_used,
                                        &secondary_map_idx);
      if (!cm->bru.enabled || ref_frame_used != cm->bru.update_ref_idx) {
        avg_primary_secondary_references(cm, ref_frame_used, secondary_map_idx);
      } else {
        if ((map_idx != INVALID_IDX) &&
            (ref_frame_used != cm->features.primary_ref_frame) &&
            (!cm->bru.frame_inactive_flag) &&
            (!cm->bridge_frame_info.is_bridge_frame) &&
            (cm->seq_params.enable_avg_cdf && !cm->seq_params.avg_cdf_type) &&
            !frame_is_sframe(cm) && (ref_frame_used != PRIMARY_REF_NONE)) {
          av2_avg_cdf_symbols(cm->fc, &cm->bru.update_ref_fc,
                              AVG_CDF_WEIGHT_PRIMARY,
                              AVG_CDF_WEIGHT_NON_PRIMARY);
        }
      }
    }
  }

  // A frame that skipped its normal encode is packed as TIP direct output only.
  if (!cpi->tip_first->skip_normal_encode) {
    av2_finalize_encoded_frame(cpi);
  }
  // Build the bitstream
#if CONFIG_COLLECT_COMPONENT_TIMING
  start_timing(cpi, av2_pack_bitstream_final_time);
#endif
  if (cpi->tip_first->skip_normal_encode)
    *size = 0;
  else if (av2_pack_bitstream(cpi, dest, size, largest_tile_id) != AVM_CODEC_OK)
    return AVM_CODEC_ERROR;
#if CONFIG_COLLECT_COMPONENT_TIMING
  end_timing(cpi, av2_pack_bitstream_final_time);
#endif
  // if bru enabled, remove the source associated with the bru_ref
  if (cm->bru.enabled && !av2_preserve_zero_lag_cbr_bru_lookahead(cpi)) {
    av2_lookahead_leave(cpi->lookahead, cm->bru.ref_disp_order, ENCODE_STAGE);
    // get current frame
    for (int i = 0; i < cpi->lookahead->max_sz - 1; i++) {
      if (cpi->lookahead->buf[i].disp_order_hint ==
          (int)cm->cur_frame->display_order_hint) {
        cpi->unfiltered_source = &cpi->lookahead->buf[i].img;
        cpi->source = &cpi->lookahead->buf[i].img;
        break;
      }
    }
  }

  // Compute sse and rate.
  if (sse != NULL) {
    const int64_t tip_as_ref_sse = av2_enc_tip_sse(
        cpi, cpi->source, &cm->cur_frame->buf, 1 /* include_chroma */);
    *sse = tip_as_ref_sse;
  }
  if (rate != NULL) {
    const int64_t bits = (*size << 3);
    *rate = (bits << 5);  // To match scale.
  }

  if (av2_tip_direct_output_allowed(cm)) {
    finalize_tip_mode(cpi, dest, size, sse, rate, tip_as_output_sse,
                      tip_as_output_rate, largest_tile_id,
                      &normal_sse_cache);
  }

  cpi->last_encoded_frame_order_hint = cm->current_frame.display_order_hint;
  return AVM_CODEC_OK;
}

static AVM_INLINE void enc_avg_cdf_symbol(avm_cdf_prob *cdf_ptr_left,
                                          const avm_cdf_prob *cdf_ptr_tr,
                                          int num_cdfs, int cdf_stride, int nsymbs,
                                          unsigned int total_tiles_log2) {
  for (int i = 0; i < num_cdfs; i++) {
    for (int j = 0; j <= nsymbs; j++) {
      const int index = i * cdf_stride + j;
      cdf_ptr_left[index] =
          cdf_ptr_left[index] + (cdf_ptr_tr[index] >> total_tiles_log2);
      assert(cdf_ptr_left[index] >= 0 && cdf_ptr_left[index] < CDF_PROB_TOP);
    }
  }
}
// R69: split FRAME_CONTEXT CDF fields into 32 disjoint, cache-line-aware
// ranges (4 semantic families x 8 contiguous byte-offset ranges) so every
// worker can claim a compact range instead of four oversized families.
#define NUM_AVG_CDF_RANGES_PER_FAMILY 8
#define NUM_AVG_CDF_FAMILIES (4 * NUM_AVG_CDF_RANGES_PER_FAMILY)

static AVM_INLINE unsigned int enc_cdf_range_family(unsigned int base_family,
                                                    const void *ctx_base,
                                                    const void *field) {
  const size_t total = sizeof(FRAME_CONTEXT);
  const size_t off =
      (size_t)((const uint8_t *)field - (const uint8_t *)ctx_base);
  size_t range = total ? (off * NUM_AVG_CDF_RANGES_PER_FAMILY) / total : 0;
  if (range >= NUM_AVG_CDF_RANGES_PER_FAMILY)
    range = NUM_AVG_CDF_RANGES_PER_FAMILY - 1;
  return (base_family & 3u) * NUM_AVG_CDF_RANGES_PER_FAMILY + (unsigned)range;
}

#define ENC_CUMULATIVE_AVERAGE_CDF(fam, cname_left, cname_tr, nsymbs) \
  ENC_CUMULATIVE_AVG_CDF_STRIDE(fam, cname_left, cname_tr, nsymbs, \
                                CDF_SIZE(nsymbs))
#define ENC_CUMULATIVE_AVG_CDF_STRIDE(fam, cname_left, cname_tr, nsymbs, \
                                      cdf_stride)                       \
  do {                                                                  \
    const unsigned int cdf_fam = enc_cdf_range_family(                  \
        (fam), (const void *)ctx_left, (const void *)(cname_left));     \
    if ((family_mask & (1u << cdf_fam)) != 0) {                         \
      avm_cdf_prob *cdf_ptr_left = (avm_cdf_prob *)cname_left;          \
      const avm_cdf_prob *cdf_ptr_tr = (const avm_cdf_prob *)cname_tr;  \
      int array_size = (int)sizeof(cname_left) / sizeof(avm_cdf_prob);  \
      int num_cdfs = array_size / cdf_stride;                           \
      enc_avg_cdf_symbol(cdf_ptr_left, cdf_ptr_tr, num_cdfs, cdf_stride, \
                         nsymbs, total_tiles_log2);                     \
    }                                                                   \
  } while (0)
#define ENC_CUMULATIVE_AVG_NMV(fam, left, right, log2) \
  do {                                                 \
    const unsigned int cdf_fam = enc_cdf_range_family( \
        (fam), (const void *)ctx_left, (const void *)(left)); \
    if ((family_mask & (1u << cdf_fam)) != 0)          \
      enc_avg_nmv(left, right, log2);                  \
  } while (0)
#define CUMULATIVE_AVERAGE_CDF(cname_left, cname_tr, nsymbs) \
  do { \
    avm_cdf_prob *cdf_ptr_left = (avm_cdf_prob *)cname_left; \
    const avm_cdf_prob *cdf_ptr_tr = (const avm_cdf_prob *)cname_tr; \
    int array_size = (int)sizeof(cname_left) / sizeof(avm_cdf_prob); \
    int num_cdfs = array_size / CDF_SIZE(nsymbs); \
    enc_avg_cdf_symbol(cdf_ptr_left, cdf_ptr_tr, num_cdfs, CDF_SIZE(nsymbs), \
                       nsymbs, total_tiles_log2); \
  } while (0)
static void enc_avg_nmv(nmv_context *nmv_left, nmv_context *nmv_tr,
                               int total_tiles_log2) {
  CUMULATIVE_AVERAGE_CDF(nmv_left->joint_shell_set_cdf,
                         nmv_tr->joint_shell_set_cdf, 2);
  for (int prec = 0; prec < NUM_MV_PRECISIONS; prec++) {
    const int num_mv_class = get_default_num_shell_class(prec);
    int num_mv_class_0, num_mv_class_1;
    split_num_shell_class(num_mv_class, &num_mv_class_0, &num_mv_class_1);
    CUMULATIVE_AVERAGE_CDF(nmv_left->joint_shell_class_cdf_0[prec],
                           nmv_tr->joint_shell_class_cdf_0[prec],
                           num_mv_class_0);
    if (prec == MV_PRECISION_ONE_EIGHTH_PEL) {
      CUMULATIVE_AVERAGE_CDF(nmv_left->joint_shell_class_cdf_1[prec],
                             nmv_tr->joint_shell_class_cdf_1[prec],
                             num_mv_class_1 - 1);
      CUMULATIVE_AVERAGE_CDF(nmv_left->joint_shell_last_two_classes_cdf,
                             nmv_tr->joint_shell_last_two_classes_cdf, 2);
    } else {
      CUMULATIVE_AVERAGE_CDF(nmv_left->joint_shell_class_cdf_1[prec],
                             nmv_tr->joint_shell_class_cdf_1[prec],
                             num_mv_class_1);
    }
  }
  CUMULATIVE_AVERAGE_CDF(nmv_left->shell_offset_low_class_cdf,
                         nmv_tr->shell_offset_low_class_cdf, 2);
  CUMULATIVE_AVERAGE_CDF(nmv_left->shell_offset_class2_cdf,
                         nmv_tr->shell_offset_class2_cdf, 2);
  CUMULATIVE_AVERAGE_CDF(nmv_left->shell_offset_other_class_cdf,
                         nmv_tr->shell_offset_other_class_cdf, 2);
  CUMULATIVE_AVERAGE_CDF(nmv_left->col_mv_greater_flags_cdf,
                         nmv_tr->col_mv_greater_flags_cdf, 2);
  CUMULATIVE_AVERAGE_CDF(nmv_left->col_mv_index_cdf, nmv_tr->col_mv_index_cdf,
                         2);

  CUMULATIVE_AVERAGE_CDF(nmv_left->amvd_joints_cdf, nmv_tr->amvd_joints_cdf,
                         MV_JOINTS);
  for (int i = 0; i < 2; i++) {
    CUMULATIVE_AVERAGE_CDF(nmv_left->comps[i].amvd_indices_cdf,
                           nmv_tr->comps[i].amvd_indices_cdf, MAX_AMVD_INDEX);
  }
}
static void enc_cumulative_avg_cdf_symbols_family(
    FRAME_CONTEXT *ctx_left, FRAME_CONTEXT *ctx_tr,
    unsigned int total_tiles_log2, unsigned int family_mask) {
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->txb_skip_cdf, ctx_tr->txb_skip_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->v_txb_skip_cdf, ctx_tr->v_txb_skip_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->eob_extra_cdf, ctx_tr->eob_extra_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->dc_sign_cdf, ctx_tr->dc_sign_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->eob_flag_cdf16, ctx_tr->eob_flag_cdf16, EOB_MAX_SYMS - 6);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->eob_flag_cdf32, ctx_tr->eob_flag_cdf32, EOB_MAX_SYMS - 5);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->eob_flag_cdf64, ctx_tr->eob_flag_cdf64, EOB_MAX_SYMS - 4);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->eob_flag_cdf128, ctx_tr->eob_flag_cdf128, EOB_MAX_SYMS - 3);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->eob_flag_cdf256, ctx_tr->eob_flag_cdf256, EOB_MAX_SYMS - 3);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->eob_flag_cdf512, ctx_tr->eob_flag_cdf512, EOB_MAX_SYMS - 3);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->eob_flag_cdf1024, ctx_tr->eob_flag_cdf1024, EOB_MAX_SYMS - 3);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->coeff_base_eob_cdf, ctx_tr->coeff_base_eob_cdf, 3);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->coeff_base_bob_cdf, ctx_tr->coeff_base_bob_cdf, 3);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->intra_dip_cdf, ctx_tr->intra_dip_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->intra_dip_mode_n6_cdf, ctx_tr->intra_dip_mode_n6_cdf, 6);
  ENC_CUMULATIVE_AVERAGE_CDF(0, ctx_left->coeff_base_lf_cdf, ctx_tr->coeff_base_lf_cdf, LF_BASE_SYMBOLS);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->coeff_base_lf_eob_cdf, ctx_tr->coeff_base_lf_eob_cdf, LF_BASE_SYMBOLS - 1);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->coeff_br_lf_cdf, ctx_tr->coeff_br_lf_cdf, BR_CDF_SIZE);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->coeff_base_cdf, ctx_tr->coeff_base_cdf, 4);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->idtx_sign_cdf, ctx_tr->idtx_sign_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->coeff_base_cdf_idtx, ctx_tr->coeff_base_cdf_idtx, 4);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->coeff_br_cdf_idtx, ctx_tr->coeff_br_cdf_idtx, BR_CDF_SIZE);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->coeff_br_cdf, ctx_tr->coeff_br_cdf, BR_CDF_SIZE);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->inter_single_mode_cdf, ctx_tr->inter_single_mode_cdf, INTER_SINGLE_MODES);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->coeff_base_uv_cdf, ctx_tr->coeff_base_uv_cdf, 4);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->coeff_br_uv_cdf, ctx_tr->coeff_br_uv_cdf, BR_CDF_SIZE);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->coeff_base_eob_uv_cdf, ctx_tr->coeff_base_eob_uv_cdf, 3);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->coeff_base_lf_uv_cdf, ctx_tr->coeff_base_lf_uv_cdf, LF_BASE_SYMBOLS);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->coeff_base_lf_eob_uv_cdf, ctx_tr->coeff_base_lf_eob_uv_cdf, LF_BASE_SYMBOLS - 1);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->inter_warp_mode_cdf, ctx_tr->inter_warp_mode_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->is_warpmv_or_warp_newmv_cdf, ctx_tr->is_warpmv_or_warp_newmv_cdf, 2);

  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->refinemv_flag_cdf, ctx_tr->refinemv_flag_cdf, REFINEMV_NUM_MODES);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->drl_cdf, ctx_tr->drl_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->skip_drl_cdf, ctx_tr->skip_drl_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->tip_drl_cdf, ctx_tr->tip_drl_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->use_optflow_cdf, ctx_tr->use_optflow_cdf, 2);

  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->inter_compound_mode_is_joint_cdf, ctx_tr->inter_compound_mode_is_joint_cdf, NUM_OPTIONS_IS_JOINT);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->inter_compound_mode_non_joint_type_cdf, ctx_tr->inter_compound_mode_non_joint_type_cdf, NUM_OPTIONS_NON_JOINT_TYPE);

  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->inter_compound_mode_same_refs_cdf, ctx_tr->inter_compound_mode_same_refs_cdf, INTER_COMPOUND_SAME_REFS_TYPES);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->cwp_idx_cdf, ctx_tr->cwp_idx_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->amvd_mode_cdf, ctx_tr->amvd_mode_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->jmvd_scale_mode_cdf, ctx_tr->jmvd_scale_mode_cdf, JOINT_NEWMV_SCALE_FACTOR_CNT);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->jmvd_amvd_scale_mode_cdf, ctx_tr->jmvd_amvd_scale_mode_cdf, JOINT_AMVD_SCALE_FACTOR_CNT);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->compound_type_cdf, ctx_tr->compound_type_cdf, MASKED_COMPOUND_TYPES);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->wedge_quad_cdf, ctx_tr->wedge_quad_cdf, WEDGE_QUADS);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->wedge_angle_cdf, ctx_tr->wedge_angle_cdf, QUAD_WEDGE_ANGLES);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->wedge_dist_cdf, ctx_tr->wedge_dist_cdf, NUM_WEDGE_DIST);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->wedge_dist_cdf2, ctx_tr->wedge_dist_cdf2, NUM_WEDGE_DIST - 1);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->warp_interintra_cdf, ctx_tr->warp_interintra_cdf, 2);

  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->interintra_cdf, ctx_tr->interintra_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->wedge_interintra_cdf, ctx_tr->wedge_interintra_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->interintra_mode_cdf, ctx_tr->interintra_mode_cdf, INTERINTRA_MODES);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->warp_causal_cdf, ctx_tr->warp_causal_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->warp_delta_param_cdf, ctx_tr->warp_delta_param_cdf, WARP_DELTA_NUMSYMBOLS_LOW);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->warp_precision_idx_cdf, ctx_tr->warp_precision_idx_cdf, NUM_WARP_PRECISION_MODES);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->warp_delta_param_high_cdf, ctx_tr->warp_delta_param_high_cdf, WARP_DELTA_NUMSYMBOLS_HIGH);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->warp_param_sign_cdf, ctx_tr->warp_param_sign_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->warp_ref_idx_cdf, ctx_tr->warp_ref_idx_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->warpmv_with_mvd_flag_cdf, ctx_tr->warpmv_with_mvd_flag_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->warp_extend_cdf, ctx_tr->warp_extend_cdf, 2);

  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->bawp_cdf, ctx_tr->bawp_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(1, ctx_left->explicit_bawp_cdf, ctx_tr->explicit_bawp_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->explicit_bawp_scale_cdf, ctx_tr->explicit_bawp_scale_cdf, EXPLICIT_BAWP_SCALE_CNT);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->tip_cdf, ctx_tr->tip_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->tip_pred_mode_cdf, ctx_tr->tip_pred_mode_cdf, TIP_PRED_MODES);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->identity_row_cdf_y, ctx_tr->identity_row_cdf_y, 3);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->identity_row_cdf_uv, ctx_tr->identity_row_cdf_uv, 3);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->cfl_cdf, ctx_tr->cfl_cdf, 2);

  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->palette_y_size_cdf, ctx_tr->palette_y_size_cdf, PALETTE_SIZES);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->palette_uv_size_cdf, ctx_tr->palette_uv_size_cdf, PALETTE_SIZES);

  for (int j = 0; j < PALETTE_SIZES; j++) {
    int nsymbs = j + PALETTE_MIN_SIZE;
    ENC_CUMULATIVE_AVG_CDF_STRIDE(2, ctx_left->palette_y_color_index_cdf[j], ctx_tr->palette_y_color_index_cdf[j], nsymbs, CDF_SIZE(PALETTE_COLORS));
  }
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->palette_y_mode_cdf, ctx_tr->palette_y_mode_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->palette_uv_mode_cdf, ctx_tr->palette_uv_mode_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->comp_inter_cdf, ctx_tr->comp_inter_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->single_ref_cdf, ctx_tr->single_ref_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->comp_ref0_cdf, ctx_tr->comp_ref0_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->comp_ref1_cdf, ctx_tr->comp_ref1_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->txfm_do_partition_cdf, ctx_tr->txfm_do_partition_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->txfm_4way_partition_type_cdf, ctx_tr->txfm_4way_partition_type_cdf, TX_PARTITION_TYPE_NUM);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->txfm_2or3_way_partition_type_cdf, ctx_tr->txfm_2or3_way_partition_type_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->lossless_tx_size_cdf, ctx_tr->lossless_tx_size_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->lossless_inter_tx_type_cdf, ctx_tr->lossless_inter_tx_type_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->comp_group_idx_cdf, ctx_tr->comp_group_idx_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->bru_mode_cdf, ctx_tr->bru_mode_cdf, 3);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->skip_mode_cdfs, ctx_tr->skip_mode_cdfs, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->skip_txfm_cdfs, ctx_tr->skip_txfm_cdfs, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->intra_inter_cdf, ctx_tr->intra_inter_cdf, 2);
  ENC_CUMULATIVE_AVG_NMV(2, &ctx_left->nmvc, &ctx_tr->nmvc, total_tiles_log2);
  ENC_CUMULATIVE_AVG_NMV(2, &ctx_left->ndvc, &ctx_tr->ndvc, total_tiles_log2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->intrabc_cdf, ctx_tr->intrabc_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->intrabc_mode_cdf, ctx_tr->intrabc_mode_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->intrabc_bv_precision_cdf, ctx_tr->intrabc_bv_precision_cdf, NUM_ALLOWED_BV_PRECISIONS);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->morph_pred_cdf, ctx_tr->morph_pred_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->seg.pred_cdf, ctx_tr->seg.pred_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->seg.tree_cdf, ctx_tr->seg.tree_cdf, MAX_SEGMENTS_8);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->seg.tree_cdf1, ctx_tr->seg.tree_cdf1, MAX_SEGMENTS_8);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->seg.spatial_pred_seg_cdf, ctx_tr->seg.spatial_pred_seg_cdf, MAX_SEGMENTS_8);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->seg.spatial_pred_seg_cdf1, ctx_tr->seg.spatial_pred_seg_cdf1, MAX_SEGMENTS_8);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->seg.seg_id_ext_flag_cdf, ctx_tr->seg.seg_id_ext_flag_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->switchable_flex_restore_cdf, ctx_tr->switchable_flex_restore_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->ccso_cdf, ctx_tr->ccso_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->cdef_strength_index0_cdf, ctx_tr->cdef_strength_index0_cdf, 2);
  for (int j = 0; j < CDEF_STRENGTHS_NUM - 1; j++) {
    ENC_CUMULATIVE_AVG_CDF_STRIDE(2, ctx_left->cdef_cdf[j], ctx_tr->cdef_cdf[j], j + 2, CDF_SIZE(CDEF_STRENGTHS_NUM));
  }
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->gdf_cdf, ctx_tr->gdf_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->wienerns_restore_cdf, ctx_tr->wienerns_restore_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->wienerns_length_cdf, ctx_tr->wienerns_length_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->wienerns_uv_sym_cdf, ctx_tr->wienerns_uv_sym_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->wienerns_4part_cdf, ctx_tr->wienerns_4part_cdf, 4);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->pc_wiener_restore_cdf, ctx_tr->pc_wiener_restore_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->fsc_mode_cdf, ctx_tr->fsc_mode_cdf, FSC_MODES);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->mrl_index_cdf, ctx_tr->mrl_index_cdf, MRL_LINE_NUMBER);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->multi_line_mrl_cdf, ctx_tr->multi_line_mrl_cdf, 2);

  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->dpcm_cdf, ctx_tr->dpcm_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->dpcm_vert_horz_cdf, ctx_tr->dpcm_vert_horz_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->dpcm_uv_cdf, ctx_tr->dpcm_uv_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->dpcm_uv_vert_horz_cdf, ctx_tr->dpcm_uv_vert_horz_cdf, 2);

  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->filter_dir_cdf, ctx_tr->filter_dir_cdf, MHCCP_MODE_NUM);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->cfl_mhccp_cdf, ctx_tr->cfl_mhccp_cdf, CFL_MHCCP_SWITCH_NUM);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->cfl_index_cdf, ctx_tr->cfl_index_cdf, CFL_TYPE_COUNT - 1);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->y_mode_set_cdf, ctx_tr->y_mode_set_cdf, INTRA_MODE_SETS);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->y_mode_idx_cdf, ctx_tr->y_mode_idx_cdf, LUMA_INTRA_MODE_INDEX_COUNT);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->y_mode_idx_offset_cdf, ctx_tr->y_mode_idx_offset_cdf, LUMA_INTRA_MODE_OFFSET_COUNT);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->uv_mode_cdf, ctx_tr->uv_mode_cdf, CHROMA_INTRA_MODE_INDEX_COUNT);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->region_type_cdf, ctx_tr->region_type_cdf, REGION_TYPES);

  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->do_split_cdf, ctx_tr->do_split_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(2, ctx_left->do_square_split_cdf, ctx_tr->do_square_split_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->rect_type_cdf, ctx_tr->rect_type_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->do_ext_partition_cdf, ctx_tr->do_ext_partition_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->do_uneven_4way_partition_cdf, ctx_tr->do_uneven_4way_partition_cdf, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->switchable_interp_cdf, ctx_tr->switchable_interp_cdf, SWITCHABLE_FILTERS);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->delta_q_cdf, ctx_tr->delta_q_cdf, DELTA_Q_PROBS + 1);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->inter_ext_tx_short_side_cdf, ctx_tr->inter_ext_tx_short_side_cdf, 4);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->intra_ext_tx_short_side_cdf, ctx_tr->intra_ext_tx_short_side_cdf, 4);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->tx_ext_32_cdf, ctx_tr->tx_ext_32_cdf, 2);
  ENC_CUMULATIVE_AVG_CDF_STRIDE(3, ctx_left->intra_ext_tx_cdf[1], ctx_tr->intra_ext_tx_cdf[1], INTRA_TX_SET1, CDF_SIZE(PRIMARY_TX_TYPES));
  ENC_CUMULATIVE_AVG_CDF_STRIDE(3, ctx_left->intra_ext_tx_cdf[2], ctx_tr->intra_ext_tx_cdf[2], INTRA_TX_SET2, CDF_SIZE(PRIMARY_TX_TYPES));
  ENC_CUMULATIVE_AVG_CDF_STRIDE(3, ctx_left->inter_ext_tx_cdf[1], ctx_tr->inter_ext_tx_cdf[1], INTER_TX_SET1, CDF_SIZE(PRIMARY_TX_TYPES));
  ENC_CUMULATIVE_AVG_CDF_STRIDE(3, ctx_left->inter_ext_tx_cdf[2], ctx_tr->inter_ext_tx_cdf[2], INTER_TX_SET2, CDF_SIZE(PRIMARY_TX_TYPES));
  ENC_CUMULATIVE_AVG_CDF_STRIDE(3, ctx_left->inter_ext_tx_cdf[3], ctx_tr->inter_ext_tx_cdf[3], INTER_TX_SET3, CDF_SIZE(PRIMARY_TX_TYPES));
  ENC_CUMULATIVE_AVG_CDF_STRIDE(3, ctx_left->inter_ext_tx_cdf[4], ctx_tr->inter_ext_tx_cdf[4], INTER_TX_SET4, CDF_SIZE(PRIMARY_TX_TYPES));
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->inter_tx_type_set, ctx_tr->inter_tx_type_set, 2);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->inter_tx_type_idx, ctx_tr->inter_tx_type_idx, INTER_TX_TYPE_INDEX_COUNT);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->inter_tx_type_offset_1, ctx_tr->inter_tx_type_offset_1, INTER_TX_TYPE_OFFSET1_COUNT);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->inter_tx_type_offset_2, ctx_tr->inter_tx_type_offset_2, INTER_TX_TYPE_OFFSET2_COUNT);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->cfl_sign_cdf, ctx_tr->cfl_sign_cdf, CFL_JOINT_SIGNS);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->cfl_alpha_cdf, ctx_tr->cfl_alpha_cdf, CFL_ALPHABET_SIZE);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->stx_cdf, ctx_tr->stx_cdf, STX_TYPES);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->most_probable_stx_set_cdf, ctx_tr->most_probable_stx_set_cdf, IST_SET_SIZE);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->most_probable_stx_set_cdf_ADST_ADST, ctx_tr->most_probable_stx_set_cdf_ADST_ADST, IST_REDUCED_SET_SIZE);

  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->pb_mv_mpp_flag_cdf, ctx_tr->pb_mv_mpp_flag_cdf, 2);
  for (int p = MV_PRECISION_HALF_PEL; p < NUM_MV_PRECISIONS; ++p) {
    int mb_precision_set = (p == MV_PRECISION_QTR_PEL);
    const PRECISION_SET *precision_def =
        &av2_mv_precision_sets[mb_precision_set];
    int num_precisions = precision_def->num_precisions;
    for (int j = 0; j < MV_PREC_DOWN_CONTEXTS; ++j) {
      ENC_CUMULATIVE_AVG_CDF_STRIDE(3, ctx_left->pb_mv_precision_cdf[j][p - MV_PRECISION_HALF_PEL], ctx_tr->pb_mv_precision_cdf[j][p - MV_PRECISION_HALF_PEL], num_precisions - 1, CDF_SIZE(FLEX_MV_COSTS_SIZE));
    }
  }

  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->coeff_base_ph_cdf, ctx_tr->coeff_base_ph_cdf, 4);
  ENC_CUMULATIVE_AVERAGE_CDF(3, ctx_left->cctx_type_cdf, ctx_tr->cctx_type_cdf, CCTX_TYPES);
}

static AVM_INLINE void enc_shift_cdf_symbol(avm_cdf_prob *cdf_ptr, int num_cdfs,
                                        int cdf_stride, int nsymbs,
                                        unsigned int total_tiles_log2) {
  for (int i = 0; i < num_cdfs; i++) {
    for (int j = 0; j <= nsymbs; j++) {
      const int index = i * cdf_stride + j;
      cdf_ptr[index] = (cdf_ptr[index] >> total_tiles_log2);
      assert(cdf_ptr[index] >= 0 && cdf_ptr[index] < CDF_PROB_TOP);
    }
  }
}
#define ENC_SHIFT_CDF(fam, cname_cdf, nsymbs) \
  ENC_SHIFT_CDF_STRIDE(fam, cname_cdf, nsymbs, CDF_SIZE(nsymbs))
#define ENC_SHIFT_CDF_STRIDE(fam, cname_cdf, nsymbs, cdf_stride)        \
  do {                                                                  \
    const unsigned int cdf_fam = enc_cdf_range_family(                  \
        (fam), (const void *)ctx_ptr, (const void *)(cname_cdf));       \
    if ((family_mask & (1u << cdf_fam)) != 0) {                         \
      avm_cdf_prob *cdf_ptr = (avm_cdf_prob *)cname_cdf;                \
      int array_size = (int)sizeof(cname_cdf) / sizeof(avm_cdf_prob);   \
      int num_cdfs = array_size / cdf_stride;                           \
      enc_shift_cdf_symbol(cdf_ptr, num_cdfs, cdf_stride, nsymbs,       \
                           total_tiles_log2);                           \
    }                                                                   \
  } while (0)
#define ENC_SHIFT_NMV(fam, nmv_ptr, log2)          \
  do {                                             \
    const unsigned int cdf_fam = enc_cdf_range_family( \
        (fam), (const void *)ctx_ptr, (const void *)(nmv_ptr)); \
    if ((family_mask & (1u << cdf_fam)) != 0)      \
      enc_shift_nmv(nmv_ptr, log2);                \
  } while (0)
#define SHIFT_CDF(cname_cdf, nsymbs) \
  do { \
    avm_cdf_prob *cdf_ptr = (avm_cdf_prob *)cname_cdf; \
    int array_size = (int)sizeof(cname_cdf) / sizeof(avm_cdf_prob); \
    int num_cdfs = array_size / CDF_SIZE(nsymbs); \
    enc_shift_cdf_symbol(cdf_ptr, num_cdfs, CDF_SIZE(nsymbs), nsymbs, \
                         total_tiles_log2); \
  } while (0)
static void enc_shift_nmv(nmv_context *nmv_ptr, int total_tiles_log2) {
  SHIFT_CDF(nmv_ptr->joint_shell_set_cdf, 2);
  for (int prec = 0; prec < NUM_MV_PRECISIONS; prec++) {
    const int num_mv_class = get_default_num_shell_class(prec);
    int num_mv_class_0, num_mv_class_1;
    split_num_shell_class(num_mv_class, &num_mv_class_0, &num_mv_class_1);
    SHIFT_CDF(nmv_ptr->joint_shell_class_cdf_0[prec], num_mv_class_0);
    if (prec == MV_PRECISION_ONE_EIGHTH_PEL) {
      SHIFT_CDF(nmv_ptr->joint_shell_class_cdf_1[prec], num_mv_class_1 - 1);
      SHIFT_CDF(nmv_ptr->joint_shell_last_two_classes_cdf, 2);
    } else {
      SHIFT_CDF(nmv_ptr->joint_shell_class_cdf_1[prec], num_mv_class_1);
    }
  }
  SHIFT_CDF(nmv_ptr->shell_offset_low_class_cdf, 2);
  SHIFT_CDF(nmv_ptr->shell_offset_class2_cdf, 2);
  SHIFT_CDF(nmv_ptr->shell_offset_other_class_cdf, 2);
  SHIFT_CDF(nmv_ptr->col_mv_greater_flags_cdf, 2);
  SHIFT_CDF(nmv_ptr->col_mv_index_cdf, 2);
  SHIFT_CDF(nmv_ptr->amvd_joints_cdf, MV_JOINTS);
  for (int i = 0; i < 2; i++) {
    SHIFT_CDF(nmv_ptr->comps[i].amvd_indices_cdf, MAX_AMVD_INDEX);
  }
}
static void enc_shift_cdf_symbols_family(FRAME_CONTEXT *ctx_ptr,
                                         unsigned int total_tiles_log2,
                                         unsigned int family_mask) {
  ENC_SHIFT_CDF(0, ctx_ptr->txb_skip_cdf, 2);
  ENC_SHIFT_CDF(0, ctx_ptr->v_txb_skip_cdf, 2);
  ENC_SHIFT_CDF(0, ctx_ptr->eob_extra_cdf, 2);
  ENC_SHIFT_CDF(0, ctx_ptr->dc_sign_cdf, 2);
  ENC_SHIFT_CDF(0, ctx_ptr->eob_flag_cdf16, EOB_MAX_SYMS - 6);
  ENC_SHIFT_CDF(0, ctx_ptr->eob_flag_cdf32, EOB_MAX_SYMS - 5);
  ENC_SHIFT_CDF(0, ctx_ptr->eob_flag_cdf64, EOB_MAX_SYMS - 4);
  ENC_SHIFT_CDF(0, ctx_ptr->eob_flag_cdf128, EOB_MAX_SYMS - 3);
  ENC_SHIFT_CDF(0, ctx_ptr->eob_flag_cdf256, EOB_MAX_SYMS - 3);
  ENC_SHIFT_CDF(0, ctx_ptr->eob_flag_cdf512, EOB_MAX_SYMS - 3);
  ENC_SHIFT_CDF(0, ctx_ptr->eob_flag_cdf1024, EOB_MAX_SYMS - 3);
  ENC_SHIFT_CDF(0, ctx_ptr->coeff_base_eob_cdf, 3);
  ENC_SHIFT_CDF(0, ctx_ptr->coeff_base_bob_cdf, 3);
  ENC_SHIFT_CDF(0, ctx_ptr->intra_dip_cdf, 2);
  ENC_SHIFT_CDF(0, ctx_ptr->intra_dip_mode_n6_cdf, 6);
  ENC_SHIFT_CDF(0, ctx_ptr->coeff_base_lf_cdf, LF_BASE_SYMBOLS);
  ENC_SHIFT_CDF(1, ctx_ptr->coeff_base_lf_eob_cdf, LF_BASE_SYMBOLS - 1);
  ENC_SHIFT_CDF(1, ctx_ptr->coeff_br_lf_cdf, BR_CDF_SIZE);
  ENC_SHIFT_CDF(1, ctx_ptr->coeff_base_cdf, 4);
  ENC_SHIFT_CDF(1, ctx_ptr->idtx_sign_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->coeff_base_cdf_idtx, 4);
  ENC_SHIFT_CDF(1, ctx_ptr->coeff_br_cdf_idtx, BR_CDF_SIZE);
  ENC_SHIFT_CDF(1, ctx_ptr->coeff_br_cdf, BR_CDF_SIZE);
  ENC_SHIFT_CDF(1, ctx_ptr->inter_single_mode_cdf, INTER_SINGLE_MODES);
  ENC_SHIFT_CDF(1, ctx_ptr->coeff_base_uv_cdf, 4);
  ENC_SHIFT_CDF(1, ctx_ptr->coeff_br_uv_cdf, BR_CDF_SIZE);
  ENC_SHIFT_CDF(1, ctx_ptr->coeff_base_eob_uv_cdf, 3);
  ENC_SHIFT_CDF(1, ctx_ptr->coeff_base_lf_uv_cdf, LF_BASE_SYMBOLS);
  ENC_SHIFT_CDF(1, ctx_ptr->coeff_base_lf_eob_uv_cdf, LF_BASE_SYMBOLS - 1);

  ENC_SHIFT_CDF(1, ctx_ptr->inter_warp_mode_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->is_warpmv_or_warp_newmv_cdf, 2);

  ENC_SHIFT_CDF(1, ctx_ptr->refinemv_flag_cdf, REFINEMV_NUM_MODES);
  ENC_SHIFT_CDF(1, ctx_ptr->drl_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->skip_drl_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->tip_drl_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->use_optflow_cdf, 2);

  ENC_SHIFT_CDF(1, ctx_ptr->inter_compound_mode_is_joint_cdf, NUM_OPTIONS_IS_JOINT);
  ENC_SHIFT_CDF(1, ctx_ptr->inter_compound_mode_non_joint_type_cdf, NUM_OPTIONS_NON_JOINT_TYPE);

  ENC_SHIFT_CDF(1, ctx_ptr->inter_compound_mode_same_refs_cdf, INTER_COMPOUND_SAME_REFS_TYPES);
  ENC_SHIFT_CDF(1, ctx_ptr->cwp_idx_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->amvd_mode_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->jmvd_scale_mode_cdf, JOINT_NEWMV_SCALE_FACTOR_CNT);
  ENC_SHIFT_CDF(1, ctx_ptr->jmvd_amvd_scale_mode_cdf, JOINT_AMVD_SCALE_FACTOR_CNT);
  ENC_SHIFT_CDF(1, ctx_ptr->compound_type_cdf, MASKED_COMPOUND_TYPES);
  ENC_SHIFT_CDF(1, ctx_ptr->wedge_quad_cdf, WEDGE_QUADS);
  ENC_SHIFT_CDF(1, ctx_ptr->wedge_angle_cdf, QUAD_WEDGE_ANGLES);
  ENC_SHIFT_CDF(1, ctx_ptr->wedge_dist_cdf, NUM_WEDGE_DIST);
  ENC_SHIFT_CDF(1, ctx_ptr->wedge_dist_cdf2, NUM_WEDGE_DIST - 1);
  ENC_SHIFT_CDF(1, ctx_ptr->warp_interintra_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->interintra_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->wedge_interintra_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->interintra_mode_cdf, INTERINTRA_MODES);
  ENC_SHIFT_CDF(1, ctx_ptr->warp_causal_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->warp_delta_param_cdf, WARP_DELTA_NUMSYMBOLS_LOW);

  ENC_SHIFT_CDF(1, ctx_ptr->warp_precision_idx_cdf, NUM_WARP_PRECISION_MODES);
  ENC_SHIFT_CDF(1, ctx_ptr->warp_delta_param_high_cdf, WARP_DELTA_NUMSYMBOLS_HIGH);
  ENC_SHIFT_CDF(1, ctx_ptr->warp_param_sign_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->warp_ref_idx_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->warpmv_with_mvd_flag_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->warp_extend_cdf, 2);

  ENC_SHIFT_CDF(1, ctx_ptr->bawp_cdf, 2);
  ENC_SHIFT_CDF(1, ctx_ptr->explicit_bawp_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->explicit_bawp_scale_cdf, EXPLICIT_BAWP_SCALE_CNT);

  ENC_SHIFT_CDF(2, ctx_ptr->tip_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->tip_pred_mode_cdf, TIP_PRED_MODES);
  ENC_SHIFT_CDF(2, ctx_ptr->identity_row_cdf_y, 3);
  ENC_SHIFT_CDF(2, ctx_ptr->identity_row_cdf_uv, 3);
  ENC_SHIFT_CDF(2, ctx_ptr->cfl_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->palette_y_size_cdf, PALETTE_SIZES);
  ENC_SHIFT_CDF(2, ctx_ptr->palette_uv_size_cdf, PALETTE_SIZES);

  for (int j = 0; j < PALETTE_SIZES; j++) {
    int nsymbs = j + PALETTE_MIN_SIZE;
    ENC_SHIFT_CDF_STRIDE(2, ctx_ptr->palette_y_color_index_cdf[j], nsymbs, CDF_SIZE(PALETTE_COLORS));
  }
  ENC_SHIFT_CDF(2, ctx_ptr->palette_y_mode_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->palette_uv_mode_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->comp_inter_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->single_ref_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->comp_ref0_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->comp_ref1_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->txfm_do_partition_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->txfm_4way_partition_type_cdf, TX_PARTITION_TYPE_NUM);
  ENC_SHIFT_CDF(2, ctx_ptr->txfm_2or3_way_partition_type_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->lossless_tx_size_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->lossless_inter_tx_type_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->comp_group_idx_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->bru_mode_cdf, 3);
  ENC_SHIFT_CDF(2, ctx_ptr->skip_mode_cdfs, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->skip_txfm_cdfs, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->intra_inter_cdf, 2);
  ENC_SHIFT_NMV(2, &ctx_ptr->nmvc, total_tiles_log2);
  ENC_SHIFT_NMV(2, &ctx_ptr->ndvc, total_tiles_log2);
  ENC_SHIFT_CDF(2, ctx_ptr->intrabc_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->intrabc_mode_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->intrabc_bv_precision_cdf, NUM_ALLOWED_BV_PRECISIONS);
  ENC_SHIFT_CDF(2, ctx_ptr->morph_pred_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->seg.pred_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->seg.tree_cdf, MAX_SEGMENTS_8);
  ENC_SHIFT_CDF(2, ctx_ptr->seg.tree_cdf1, MAX_SEGMENTS_8);
  ENC_SHIFT_CDF(2, ctx_ptr->seg.spatial_pred_seg_cdf, MAX_SEGMENTS_8);
  ENC_SHIFT_CDF(2, ctx_ptr->seg.spatial_pred_seg_cdf1, MAX_SEGMENTS_8);
  ENC_SHIFT_CDF(2, ctx_ptr->seg.seg_id_ext_flag_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->switchable_flex_restore_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->ccso_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->cdef_strength_index0_cdf, 2);
  for (int j = 0; j < CDEF_STRENGTHS_NUM - 1; j++) {
    ENC_SHIFT_CDF_STRIDE(2, ctx_ptr->cdef_cdf[j], j + 2, CDF_SIZE(CDEF_STRENGTHS_NUM));
  }
  ENC_SHIFT_CDF(2, ctx_ptr->gdf_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->wienerns_restore_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->wienerns_length_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->wienerns_uv_sym_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->wienerns_4part_cdf, 4);
  ENC_SHIFT_CDF(2, ctx_ptr->pc_wiener_restore_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->fsc_mode_cdf, FSC_MODES);
  ENC_SHIFT_CDF(2, ctx_ptr->mrl_index_cdf, MRL_LINE_NUMBER);
  ENC_SHIFT_CDF(2, ctx_ptr->multi_line_mrl_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->dpcm_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->dpcm_vert_horz_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->dpcm_uv_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->dpcm_uv_vert_horz_cdf, 2);

  ENC_SHIFT_CDF(2, ctx_ptr->filter_dir_cdf, MHCCP_MODE_NUM);
  ENC_SHIFT_CDF(2, ctx_ptr->cfl_mhccp_cdf, CFL_MHCCP_SWITCH_NUM);
  ENC_SHIFT_CDF(2, ctx_ptr->cfl_index_cdf, CFL_TYPE_COUNT - 1);
  ENC_SHIFT_CDF(2, ctx_ptr->y_mode_set_cdf, INTRA_MODE_SETS);
  ENC_SHIFT_CDF(2, ctx_ptr->y_mode_idx_cdf, LUMA_INTRA_MODE_INDEX_COUNT);
  ENC_SHIFT_CDF(2, ctx_ptr->y_mode_idx_offset_cdf, LUMA_INTRA_MODE_OFFSET_COUNT);
  ENC_SHIFT_CDF(2, ctx_ptr->uv_mode_cdf, CHROMA_INTRA_MODE_INDEX_COUNT);
  ENC_SHIFT_CDF(2, ctx_ptr->region_type_cdf, REGION_TYPES);

  ENC_SHIFT_CDF(2, ctx_ptr->do_split_cdf, 2);
  ENC_SHIFT_CDF(2, ctx_ptr->do_square_split_cdf, 2);
  ENC_SHIFT_CDF(3, ctx_ptr->rect_type_cdf, 2);
  ENC_SHIFT_CDF(3, ctx_ptr->do_ext_partition_cdf, 2);
  ENC_SHIFT_CDF(3, ctx_ptr->do_uneven_4way_partition_cdf, 2);
  ENC_SHIFT_CDF(3, ctx_ptr->switchable_interp_cdf, SWITCHABLE_FILTERS);
  ENC_SHIFT_CDF(3, ctx_ptr->delta_q_cdf, DELTA_Q_PROBS + 1);
  ENC_SHIFT_CDF(3, ctx_ptr->inter_ext_tx_short_side_cdf, 4);
  ENC_SHIFT_CDF(3, ctx_ptr->intra_ext_tx_short_side_cdf, 4);
  ENC_SHIFT_CDF(3, ctx_ptr->tx_ext_32_cdf, 2);
  ENC_SHIFT_CDF_STRIDE(3, ctx_ptr->intra_ext_tx_cdf[1], INTRA_TX_SET1, CDF_SIZE(PRIMARY_TX_TYPES));
  ENC_SHIFT_CDF_STRIDE(3, ctx_ptr->intra_ext_tx_cdf[2], INTRA_TX_SET2, CDF_SIZE(PRIMARY_TX_TYPES));
  ENC_SHIFT_CDF_STRIDE(3, ctx_ptr->inter_ext_tx_cdf[1], INTER_TX_SET1, CDF_SIZE(PRIMARY_TX_TYPES));
  ENC_SHIFT_CDF_STRIDE(3, ctx_ptr->inter_ext_tx_cdf[2], INTER_TX_SET2, CDF_SIZE(PRIMARY_TX_TYPES));
  ENC_SHIFT_CDF_STRIDE(3, ctx_ptr->inter_ext_tx_cdf[3], INTER_TX_SET3, CDF_SIZE(PRIMARY_TX_TYPES));
  ENC_SHIFT_CDF_STRIDE(3, ctx_ptr->inter_ext_tx_cdf[4], INTER_TX_SET4, CDF_SIZE(PRIMARY_TX_TYPES));
  ENC_SHIFT_CDF(3, ctx_ptr->inter_tx_type_set, 2);
  ENC_SHIFT_CDF(3, ctx_ptr->inter_tx_type_idx, INTER_TX_TYPE_INDEX_COUNT);
  ENC_SHIFT_CDF(3, ctx_ptr->inter_tx_type_offset_1, INTER_TX_TYPE_OFFSET1_COUNT);
  ENC_SHIFT_CDF(3, ctx_ptr->inter_tx_type_offset_2, INTER_TX_TYPE_OFFSET2_COUNT);
  ENC_SHIFT_CDF(3, ctx_ptr->cfl_sign_cdf, CFL_JOINT_SIGNS);
  ENC_SHIFT_CDF(3, ctx_ptr->cfl_alpha_cdf, CFL_ALPHABET_SIZE);
  ENC_SHIFT_CDF(3, ctx_ptr->stx_cdf, STX_TYPES);
  ENC_SHIFT_CDF(3, ctx_ptr->most_probable_stx_set_cdf, IST_SET_SIZE);
  ENC_SHIFT_CDF(3, ctx_ptr->most_probable_stx_set_cdf_ADST_ADST, IST_REDUCED_SET_SIZE);

  ENC_SHIFT_CDF(3, ctx_ptr->pb_mv_mpp_flag_cdf, 2);
  for (int p = MV_PRECISION_HALF_PEL; p < NUM_MV_PRECISIONS; ++p) {
    int mb_precision_set = (p == MV_PRECISION_QTR_PEL);
    const PRECISION_SET *precision_def =
        &av2_mv_precision_sets[mb_precision_set];
    int num_precisions = precision_def->num_precisions;
    for (int j = 0; j < MV_PREC_DOWN_CONTEXTS; ++j) {
      ENC_SHIFT_CDF_STRIDE(3, ctx_ptr->pb_mv_precision_cdf[j][p - MV_PRECISION_HALF_PEL], num_precisions - 1, CDF_SIZE(FLEX_MV_COSTS_SIZE));
    }
  }

  ENC_SHIFT_CDF(3, ctx_ptr->coeff_base_ph_cdf, 4);
  ENC_SHIFT_CDF(3, ctx_ptr->cctx_type_cdf, CCTX_TYPES);
}

typedef struct AvgTilesCdfsTask {
  FRAME_CONTEXT *dst;
  const AV2_COMP *cpi;
  unsigned int total_tiles_log2;
  unsigned int used_tiles;
  int next_family;
} AvgTilesCdfsTask;

static int avg_tiles_cdfs_worker_hook(void *arg1, void *arg2) {
  AvgTilesCdfsTask *const task = (AvgTilesCdfsTask *)arg1;
  (void)arg2;
  for (;;) {
    const int fam =
        __atomic_fetch_add(&task->next_family, 1, __ATOMIC_RELAXED);
    if (fam >= NUM_AVG_CDF_FAMILIES) break;
    const unsigned int family_mask = 1u << fam;
    enc_shift_cdf_symbols_family(task->dst, task->total_tiles_log2,
                                 family_mask);
    for (unsigned int tile_idx = 1; tile_idx < task->used_tiles; ++tile_idx) {
      enc_cumulative_avg_cdf_symbols_family(
          task->dst, &task->cpi->tile_data[tile_idx].tctx,
          task->total_tiles_log2, family_mask);
    }
  }
  return 1;
}

// 1) For multiple tiles-based coding, calculate the average CDFs from the
// allowed tiles, and use the average CDFs of the tiles as the frame's CDFs
// 2) For one tile coding, directly use that tile's CDFs as the frame's CDFs
void encoder_avg_tiles_cdfs(AV2_COMP *const cpi) {
  AV2_COMMON *const cm = &cpi->common;
  FRAME_CONTEXT *const dst = &cm->cur_frame->frame_context;
  const CommonTileParams *const tiles = &cm->tiles;
  const int total_tiles = tiles->rows * tiles->cols;
  if (total_tiles == 1) {
    *dst = cpi->tile_data[0].tctx;
  } else {
    const unsigned int total_tiles_log2 = av2_compute_allowed_tiles_log2(cm);
    const unsigned int used_tiles = (1u << total_tiles_log2);
    *dst = cpi->tile_data[0].tctx;
    int nworkers = 0;
    if (used_tiles >= 2 && cpi->mt_info.workers != NULL &&
        cpi->mt_info.num_workers > 1) {
      nworkers = cpi->mt_info.num_workers;
      while (nworkers > 1 &&
             cpi->mt_info.workers[nworkers - 1].status_ != OK) {
        --nworkers;
      }
      if (nworkers > NUM_AVG_CDF_FAMILIES)
        nworkers = NUM_AVG_CDF_FAMILIES;
    }
    if (nworkers > 1) {
      AvgTilesCdfsTask task;
      task.dst = dst;
      task.cpi = cpi;
      task.total_tiles_log2 = total_tiles_log2;
      task.used_tiles = used_tiles;
      task.next_family = 0;
      const AVxWorkerInterface *const winterface = avm_get_worker_interface();
      AVxWorker *const workers = cpi->mt_info.workers;
      for (int i = 1; i < nworkers; ++i) {
        AVxWorker *const worker = &workers[i];
        worker->hook = avg_tiles_cdfs_worker_hook;
        worker->data1 = &task;
        worker->data2 = NULL;
        worker->had_error = 0;
        winterface->launch(worker);
      }
      {
        AVxWorker *const worker = &workers[0];
        worker->hook = avg_tiles_cdfs_worker_hook;
        worker->data1 = &task;
        worker->data2 = NULL;
        worker->had_error = 0;
        winterface->execute(worker);
      }
      int had_error = workers[0].had_error;
      for (int i = 1; i < nworkers; ++i) {
        if (!winterface->sync(&workers[i])) had_error = 1;
      }
      if (had_error) {
        avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                           "Tile CDF averaging failed");
      }
    } else {
      av2_shift_cdf_symbols(dst, total_tiles_log2);
      for (unsigned int tile_idx = 1; tile_idx < used_tiles; ++tile_idx) {
        av2_cumulative_avg_cdf_symbols(dst, &cpi->tile_data[tile_idx].tctx,
                                       total_tiles_log2);
      }
    }
  }
}

// Returns 1 if a SEF OBU that refers to a hidden frame needs to be added with
// add_sef_for_hidden_frames = 1. Returns 0 otherwise
static bool need_sef_obu_for_hidden_frame(AV2_COMP *cpi) {
  return cpi->oxcf.ref_frm_cfg.add_sef_for_hidden_frames &&
         cpi->update_type_was_overlay &&
         cpi->fb_idx_for_overlay != INVALID_IDX &&
         cpi->common.ref_frame_map[cpi->fb_idx_for_overlay] != NULL;
}

static void update_level_info_for_frame_unit(AV2_COMP *cpi, const uint8_t *data,
                                             size_t size, int64_t time_stamp,
                                             int64_t time_end) {
  uint64_t dfg_prefix_bits = 0;
  if (size > 0 && cpi->dm_starts_temporal_unit) {
    uint8_t obu_header[2];
    const uint32_t obu_header_size = av2_write_obu_header(
        OBU_TEMPORAL_DELIMITER, 0, GLOBAL_XLAYER_ID, obu_header);
    const size_t delimiter_size = obu_header_size + avm_uleb_size_in_bytes(0);
    dfg_prefix_bits = (uint64_t)delimiter_size * 8;
  }
  av2_update_level_info(cpi, data, size, time_stamp, time_end, size > 0,
                        dfg_prefix_bits);
}

/*!\brief Run the final pass encoding for 1-pass/2-pass encoding mode, and pack
 * the bitstream
 *
 * \ingroup high_level_algo
 * \callgraph
 * \callergraph
 *
 * \param[in]    cpi                          Top-level encoder structure
 * \param[in]    size                        Bitstream size
 * \param[in]    dest                        Bitstream output
 * \param[in]    time_stamp           Start of the frame time
 * \param[in]    time_end               End of the frame time
 *
 * \return Returns a value to indicate if the encoding is done successfully.
 * \retval #AVM_CODEC_OK
 * \retval #AVM_CODEC_ERROR
 */
static int encode_frame_to_data_rate(AV2_COMP *cpi, size_t *size, uint8_t *dest,
                                     int64_t *const time_stamp,
                                     int64_t *const time_end) {
  AV2_COMMON *const cm = &cpi->common;
  SequenceHeader *const seq_params = &cm->seq_params;
  CurrentFrame *const current_frame = &cm->current_frame;
  const AV2EncoderConfig *const oxcf = &cpi->oxcf;
  struct segmentation *const seg = &cm->seg;
  FeatureFlags *const features = &cm->features;
  const TileConfig *const tile_cfg = &oxcf->tile_cfg;

#if CONFIG_COLLECT_COMPONENT_TIMING
  start_timing(cpi, encode_frame_to_data_rate_time);
#endif
  const GopSccLevel detect_level =
      av2_set_screen_content_options(cpi, features);
  if (cm->current_frame.frame_type == KEY_FRAME) {
    cpi->kf_scc_level = detect_level;
    cpi->kf_resize_dyn_is_sc = cpi->resize_dyn_is_screen_content;
  } else {
    if (frame_is_kf_gf_arf(cpi)) {
      cpi->resize_dyn_is_screen_content |= cpi->kf_resize_dyn_is_sc;
    }
    const bool kf_has_sc = cpi->kf_scc_level >= GOP_SCC_WEAK_NO_PAL;
    const bool kf_strict_sc =
        cpi->oxcf.speed >= 1 && cpi->kf_scc_level == GOP_SCC_STRONG;
    if (kf_strict_sc) {
      features->allow_screen_content_tools = 1;
      cpi->is_screen_content_type = SCC_FRAME_STRONG;
    } else if (kf_has_sc) {
      // For non-strong (or speed-0) screen-content keyframes, keep
      // speed-feature exemptions (is_screen_content_type) restricted to boosted
      // frames while propagating allow_screen_content_tools to non-boosted
      // inter frames at speed >= 3 (enabling adaptive integer-MV forcing, plus
      // palette for trial-confirmed keyframes at speeds 3-5).
      if (frame_is_kf_gf_arf(cpi)) {
        features->allow_screen_content_tools = 1;
        if (cpi->is_screen_content_type == SCC_FRAME_NONE) {
          cpi->is_screen_content_type = SCC_FRAME_WEAK;
        }
      } else if (cpi->oxcf.speed >= 3) {
        features->allow_screen_content_tools = 1;
      }
    }
  }
  set_intrabc_tools(cpi);
  const bool compute_ds_filter =
      cpi->common.current_frame.cm_obu_type == OBU_CLOSED_LOOP_KEY;
  if (compute_ds_filter) {
    av2_set_downsample_filter_options(cpi);
  }

  // frame type has been decided outside of this function call
  cm->cur_frame->frame_type = current_frame->frame_type;

  features->allow_ref_frame_mvs &= frame_might_allow_ref_frame_mvs(cm);

  features->allow_warpmv_mode = features->enabled_motion_modes;
  // temporal set of frame level enable_bawp flag.
  features->enable_bawp = seq_params->enable_bawp;
  // Bitstream conformance around OBU_SWITCH frames: force BAWP (and, when
  // the reference-MV bank is on, IntraBC for inter frames) off for the
  // switch frame and for every following frame, up to the next random
  // access point, whose embedded/temporal layer depends on the switch
  // frame's own layer. Skipped when OPFL refinement and RefineMV are
  // already off sequence-wide, since that alone satisfies conformance
  // In a single-layer encode the layer scoping always evaluates true within the
  // risk window, since mlayer_id/tlayer_id are both 0 and trivially match the
  // switch frame's own layer.
  const bool switch_frame_layer_dependent =
      cpi->oxcf.kf_cfg.enable_sframe && cpi->oxcf.kf_cfg.sframe_mode == 0 &&
      in_switch_risk_window(cm) &&
      !(seq_params->enable_opfl_refine == AVM_OPFL_REFINE_NONE &&
        seq_params->enable_refinemv == 0);
  if (switch_frame_layer_dependent) {
    // The switch frame itself (frame_type == S_FRAME) is excluded from the
    // BAWP and IntraBC constraints, matching the spec text ("every frame
    // ... that follows that frame"); only later dependent inter frames are
    // covered.
    if (current_frame->frame_type == INTER_FRAME) {
      features->enable_bawp = 0;
      if (seq_params->enable_refmvbank) {
        features->allow_intrabc = 0;
      }
    }
  }
  features->enable_intra_bawp = seq_params->enable_bawp;
  features->enable_cwp = seq_params->enable_cwp;

  features->enable_imp_msk_bld = seq_params->enable_imp_msk_bld;

  features->enable_ext_seg = seq_params->enable_ext_seg;
  cm->seg.enable_ext_seg = seq_params->enable_ext_seg;
  // TODO: Does it need to keep GF_UPDATE?
  //  if (frame_is_sframe(cm)) {
  //    GF_GROUP *gf_group = &cpi->gf_group;
  //    // S frame will wipe out any previously encoded altref so we cannot
  //    place
  //    // an overlay frame
  //    gf_group->update_type[gf_group->size] = GF_UPDATE;
  //  }
  // Implicit output picture set here
  int ref_idx_for_dm = -1;
  int forced_implicit =
      cpi->update_type_was_overlay && cpi->fb_idx_for_overlay != INVALID_IDX &&
      cm->ref_frame_map[cpi->fb_idx_for_overlay] &&
      cm->ref_frame_map[cpi->fb_idx_for_overlay]->implicit_output_picture;

  if ((!cpi->oxcf.ref_frm_cfg.add_sef_for_hidden_frames || forced_implicit) &&
      cpi->update_type_was_overlay && cpi->fb_idx_for_overlay != INVALID_IDX &&
      cm->ref_frame_map[cpi->fb_idx_for_overlay]) {
    assign_frame_buffer_p(&cm->cur_frame,
                          cm->ref_frame_map[cpi->fb_idx_for_overlay]);
    // frame assigned here
    ref_idx_for_dm = cpi->fb_idx_for_overlay;

    int ref_flags_to_keep = 0;
    for (int layer = 0; layer <= seq_params->max_mlayer_id; layer++) {
      if (cm->olk_refresh_frame_flags[layer] != -1) {
        ref_flags_to_keep |= cm->olk_refresh_frame_flags[layer];
      }
    }

    if (cpi->olk_encountered && ref_flags_to_keep != 0 &&
        cpi->fb_idx_for_overlay >= 0 &&
        ((ref_flags_to_keep >> cpi->fb_idx_for_overlay) & 1u)) {
      for (int ref_index = 0; ref_index < cm->seq_params.ref_frames;
           ref_index++) {
        if (!((ref_flags_to_keep >> ref_index) & 1u) &&
            (cm->ref_frame_map[ref_index] == NULL ||
             cm->ref_frame_map[ref_index]->long_term_id == -1)) {
          if (cm->ref_frame_map[ref_index] != NULL) {
            --cm->ref_frame_map[ref_index]->ref_count;
            cm->ref_frame_map[ref_index] = NULL;
          }
        }
      }
      av2_decoder_model_invalidate_olk_ref_buffers_for_operating_points(cpi);
      cpi->is_olk_overlay = 1;
      cpi->gf_state.olk_overlay_last = 1;
      cpi->olk_encountered = 0;
    } else {
      cpi->is_olk_overlay = 0;
    }
    cpi->seq_params_locked = 1;
    if (cm->immediate_output_picture) cpi->last_show_frame_buf = cm->cur_frame;

    if (cpi->level_params.keep_level_stats && !is_stat_generation_stage(cpi)) {
      update_level_info_for_frame_unit(cpi, dest, *size, *time_stamp,
                                       *time_end);
      av2_decoder_model_observe_displaced_output_for_operating_points(
          cpi, ref_idx_for_dm);
    }

    // Since we allocate a spot for the OVERLAY frame in the gf group, we need
    // to do post-encoding update accordingly so projected_frame_size,
    // total_target_bits, and buffer level are updated accurately.
    if (cpi->rc.is_src_frame_alt_ref) {
      av2_set_target_rate(cpi, cm->width, cm->height);
      av2_rc_postencode_update(cpi, *size);
    }

    // current_frame->frame_number is incremented already for
    // keyframe overlays.
    if (!av2_check_keyframe_overlay(cpi->gf_group.index, &cpi->gf_group,
                                    cpi->rc.frames_since_key))
      ++current_frame->frame_number;
    return AVM_CODEC_OK;
  }

  if (need_sef_obu_for_hidden_frame(cpi)) {
    // If this is an olk SEF, reset the buffers except for the olk.
    int ref_flags_to_keep = 0;
    for (int layer = 0; layer <= seq_params->max_mlayer_id; layer++) {
      ref_flags_to_keep |= cm->olk_refresh_frame_flags[layer];
    }
    if (cpi->olk_encountered && ref_flags_to_keep != 0 &&
        cpi->fb_idx_for_overlay >= 0 &&
        ((ref_flags_to_keep >> cpi->fb_idx_for_overlay) & 1u)) {
      for (int ref_index = 0; ref_index < cm->seq_params.ref_frames;
           ref_index++) {
        if (!((ref_flags_to_keep >> ref_index) & 1u) &&
            (cm->ref_frame_map[ref_index] == NULL ||
             cm->ref_frame_map[ref_index]->long_term_id == -1)) {
          if (cm->ref_frame_map[ref_index] != NULL) {
            --cm->ref_frame_map[ref_index]->ref_count;
            cm->ref_frame_map[ref_index] = NULL;
          }
        }
      }
      av2_decoder_model_invalidate_olk_ref_buffers_for_operating_points(cpi);
      cpi->is_olk_overlay = 1;
      cpi->gf_state.olk_overlay_last = 1;
      cpi->olk_encountered = 0;
    } else {
      cpi->is_olk_overlay = 0;
    }

    // Add SEF_OBU with the display order hint derivation
    cm->show_existing_frame = 1;
    cm->derive_sef_order_hint = 1;
    cm->immediate_output_picture = 1;
    cm->implicit_output_picture = 0;
    cm->allow_direct_use = 0;
    cm->ref_frame_flags = 0;
    cpi->seq_params_locked = 1;
    cm->sef_ref_fb_idx = cpi->fb_idx_for_overlay;

    if (cm->last_olk_disp_order_hint > cm->current_frame.display_order_hint) {
      cm->is_leading_picture = 1;
    } else {
      cm->is_leading_picture = 0;
    }

    // Build the bitstream
    int largest_tile_id = 0;  // Output from bitstream: unused here
    av2_finalize_encoded_frame(cpi);
    if (av2_pack_bitstream(cpi, dest, size, &largest_tile_id) != AVM_CODEC_OK)
      return AVM_CODEC_ERROR;
    cpi->last_show_frame_buf = cm->cur_frame;

    if (cpi->level_params.keep_level_stats && !is_stat_generation_stage(cpi)) {
      update_level_info_for_frame_unit(cpi, dest, *size, *time_stamp,
                                       *time_end);
      av2_decoder_model_observe_output_frame_buffers_for_operating_points(cpi,
                                                                          -1);
    }

    if (cpi->rc.is_src_frame_alt_ref) {
      av2_set_target_rate(cpi, cm->width, cm->height);
      av2_rc_postencode_update(cpi, *size);
    }

    if (!av2_check_keyframe_overlay(cpi->gf_group.index, &cpi->gf_group,
                                    cpi->rc.frames_since_key))
      ++current_frame->frame_number;

    return AVM_CODEC_OK;
  }
  // not use in the CTC
  if (cm->show_existing_frame && !cm->derive_sef_order_hint) {
    av2_finalize_encoded_frame(cpi);
    // Build the bitstream
    int largest_tile_id = 0;  // Output from bitstream: unused here
    if (av2_pack_bitstream(cpi, dest, size, &largest_tile_id) != AVM_CODEC_OK)
      return AVM_CODEC_ERROR;
    if (cpi->increase_fgm_counter) {
      assert(cm->fgm_id >= 0 && cm->fgm_id < MAX_FGM_NUM &&
             cpi->fgm.fgm_chroma_idc >= 0 && cpi->fgm.fgm_chroma_idc < 4);
      int fgm_pos = cpi->written_fgm_num % MAX_FGM_NUM;
      int valid_fgm_num = AVMMIN(cpi->written_fgm_num, MAX_FGM_NUM);
      for (int i = 0; i < valid_fgm_num; i++) {
        if (cpi->fgm_list[i].fgm_id == cm->fgm_id) {
          fgm_pos = i;
          break;
        }
      }
      cpi->fgm_list[fgm_pos] = cpi->fgm;
      cpi->written_fgm_num += 1;
    }

    cpi->seq_params_locked = 1;

    // NOTE: Save the new show frame buffer index for --test-code=warn, i.e.,
    //       for the purpose to verify no mismatch between encoder and decoder.
    if (cm->derive_sef_order_hint)
      cpi->last_show_frame_buf = cm->cur_frame;
    else
      cpi->last_show_frame_buf = cm->ref_frame_map[cm->sef_ref_fb_idx];
    refresh_reference_frames(cpi);

    if (cpi->level_params.keep_level_stats && !is_stat_generation_stage(cpi)) {
      update_level_info_for_frame_unit(cpi, dest, *size, *time_stamp,
                                       *time_end);
      av2_decoder_model_observe_output_frame_buffers_for_operating_points(cpi,
                                                                          -1);
    }

    // Since we allocate a spot for the OVERLAY frame in the gf group, we need
    // to do post-encoding update accordingly.
    if (cpi->rc.is_src_frame_alt_ref) {
      av2_set_target_rate(cpi, cm->width, cm->height);
      av2_rc_postencode_update(cpi, *size);
    }

    if (is_psnr_calc_enabled(cpi)) {
      int y_crop_width =
          !cm->derive_sef_order_hint
              ? cm->ref_frame_map[cm->sef_ref_fb_idx]->buf.y_crop_width
              : cm->cur_frame->buf.y_crop_width;
      int y_crop_height =
          !cm->derive_sef_order_hint
              ? cm->ref_frame_map[cm->sef_ref_fb_idx]->buf.y_crop_height
              : cm->cur_frame->buf.y_crop_height;
      cpi->source = realloc_and_scale_source(cpi, y_crop_width, y_crop_height);
    }

    ++current_frame->frame_number;

    return AVM_CODEC_OK;
  }

  if (current_frame->frame_type == KEY_FRAME) {
    cm->is_leading_picture = -1;
    if (cpi->no_show_fwd_kf) {
      cpi->olk_encountered = 1;
      cm->last_olk_order_hint = cm->current_frame.order_hint;
      cm->last_olk_disp_order_hint = cm->current_frame.display_order_hint;
    } else {
      cpi->olk_encountered = 0;
    }
  } else {
    if (cm->last_olk_disp_order_hint > cm->current_frame.display_order_hint) {
      cm->is_leading_picture = 1;
    } else {
      cm->is_leading_picture = 0;
    }
  }

  // Work out whether to force_integer_mv this frame
  if (!is_stat_generation_stage(cpi) &&
      cpi->common.features.allow_screen_content_tools &&
      !frame_is_intra_only(cm)) {
    if (cpi->common.seq_params.force_integer_mv == 2) {
      // Adaptive mode: see what previous frame encoded did. Skipped when
      // non-RD pickmode is active.
      if (cpi->unscaled_last_source != NULL &&
          !cpi->sf.rt_sf.use_nonrd_pickmode) {
        features->cur_frame_force_integer_mv = av2_is_integer_mv(
            cpi->source, cpi->unscaled_last_source, &cpi->force_intpel_info);
      } else {
        cpi->common.features.cur_frame_force_integer_mv = 0;
      }
    } else {
      cpi->common.features.cur_frame_force_integer_mv =
          cpi->common.seq_params.force_integer_mv;
    }
  } else {
    cpi->common.features.cur_frame_force_integer_mv = 0;
  }
  set_max_drl_bits(cpi);

  // Set various flags etc to special state if it is a key frame.
  if (frame_is_intra_only(cm) || frame_is_sframe(cm)) {
    // Reset the loop filter deltas and segmentation map.
    av2_reset_segment_features(cm);

    // If segmentation is enabled force a map update for key frames.
    if (seg->enabled) {
      seg->update_map = 1;
      seg->update_data = 1;
    }
  }
  if (tile_cfg->mtu == 0) {
    cpi->num_tg = tile_cfg->num_tile_groups;
  } else {
    // Use a default value for the purposes of weighting costs in probability
    // updates
    cpi->num_tg = DEFAULT_MAX_NUM_TG;
  }

  // For 1 pass CBR, check if we are dropping this frame.
  // Never drop on key frame or when BRU is active on the frame.
  if (has_no_stats_stage(cpi) && oxcf->rc_cfg.mode == AVM_CBR &&
      current_frame->frame_type != KEY_FRAME &&
      cpi->oxcf.gf_cfg.lag_in_frames == 0 &&
      !(cpi->sf.rt_sf.rtc_enable_bru && cm->bru.enabled)) {
    if (av2_rc_drop_frame(cpi)) {
      av2_rewind_zero_lag_cbr_bru_lookahead_on_drop(cpi);
      av2_setup_frame_size(cpi);
      av2_rc_postencode_update_drop_frame(cpi);
      if (cpi->rc_ledger != NULL && cpi->rc_ledger_slot >= 0) {
        av2_rc_ledger_invalidate(cpi->rc_ledger, cpi->rc_ledger_slot);
        cpi->rc_ledger_slot = -1;
      }
      av2_release_scaled_references_cached(cpi);
      return AVM_CODEC_OK;
    }
  }

  if (oxcf->tune_cfg.tuning == AVM_TUNE_SSIM)
    av2_set_mb_ssim_rdmult_scaling(cpi);

  avm_clear_system_state();

  switch (oxcf->algo_cfg.cdf_update_mode) {
    case 0:  // No CDF update for any frames(4~6% compression loss).
      features->disable_cdf_update = 1;
      break;
    case 1:  // Enable CDF update for all frames.
      features->disable_cdf_update = 0;
      break;
    case 2:
      // Strategically determine at which frames to do CDF update.
      // Currently only enable CDF update for all-intra and no-show frames(1.5%
      // compression loss).
      // TODO(huisu@google.com): design schemes for various trade-offs between
      // compression quality and decoding speed.
      features->disable_cdf_update =
          (frame_is_intra_only(cm) || !cm->immediate_output_picture) ? 0 : 1;
      break;
  }
  cm->ci_params_encoder.ci_timing_info_present_flag &=
      !seq_params->single_picture_header_flag;
  switch (oxcf->algo_cfg.cross_frame_cdf_init_mode) {
    case 0:  // Disable cross frame CDF initialization
      features->cross_frame_context = CROSS_FRAME_CONTEXT_DISABLED;
      break;
    case 1:  // Enable cross frame CDF initialization
    default: features->cross_frame_context = CROSS_FRAME_CONTEXT_FORWARD; break;
  }

#if CONFIG_TUNE_VMAF
  YV12_BUFFER_CONFIG *const orig_unscaled_source = cpi->unscaled_source;
  const bool is_non_recode = (cpi->sf.hl_sf.recode_loop == DISALLOW_RECODE);
  if (oxcf->tune_cfg.tuning == AVM_TUNE_VMAF_NEG_MAX_GAIN) {
    cpi->unscaled_source =
        av2_vmaf_neg_preprocessing(cpi, orig_unscaled_source);
    if (cpi->unscaled_source != orig_unscaled_source) {
      cpi->source = scale_vmaf_source_if_required(cpi, cpi->unscaled_source,
                                                  is_non_recode);
    }
  }
#endif

  if (cpi->oxcf.tool_cfg.enable_global_motion && !frame_is_intra_only(cm)) {
    // Flush any stale global motion information, which may be left over
    // from a previous frame
    avm_invalidate_pyramid(cpi->source->y_pyramid);
    av2_invalidate_corner_list(cpi->source->corners);
  }
  int largest_tile_id = 0;
  const int encode_err = encode_with_recode_loop_and_filter(
      cpi, size, dest, NULL, NULL, &largest_tile_id);

#if CONFIG_TUNE_VMAF
  if (cpi->unscaled_source != orig_unscaled_source) {
    cpi->unscaled_source = orig_unscaled_source;
    cpi->source =
        scale_vmaf_source_if_required(cpi, orig_unscaled_source, is_non_recode);
  }
#endif

  if (encode_err != AVM_CODEC_OK) {
    return AVM_CODEC_ERROR;
  }

  cpi->seq_params_locked = 1;
  if (cpi->increase_fgm_counter) {
    assert(cm->fgm_id >= 0 && cm->fgm_id < MAX_FGM_NUM &&
           cpi->fgm.fgm_chroma_idc >= 0 && cpi->fgm.fgm_chroma_idc < 4);
    int fgm_pos = cpi->written_fgm_num % MAX_FGM_NUM;
    int valid_fgm_num = AVMMIN(cpi->written_fgm_num, MAX_FGM_NUM);
    for (int i = 0; i < valid_fgm_num; i++) {
      if (cpi->fgm_list[i].fgm_id == cm->fgm_id) {
        fgm_pos = i;
        break;
      }
    }
    cpi->fgm_list[fgm_pos] = cpi->fgm;
    cpi->written_fgm_num += 1;
  }

  if (cm->seg.enabled) {
    if (cm->seg.update_map) {
      update_reference_segmentation_map(cpi);
    } else if (cm->last_frame_seg_map) {
      memcpy(cm->cur_frame->seg_map, cm->last_frame_seg_map,
             cm->cur_frame->mi_cols * cm->cur_frame->mi_rows *
                 sizeof(*cm->cur_frame->seg_map));
    }
  }
  if (frame_is_intra_only(cm) == 0) {
    av2_release_scaled_references_cached(cpi);
  }
  // key frame here and other immediate output pictures
  //  NOTE: Save the new show frame buffer index for --test-code=warn, i.e.,
  //        for the purpose to verify no mismatch between encoder and decoder.
  if (cm->immediate_output_picture) cpi->last_show_frame_buf = cm->cur_frame;
  if (cm->seq_params.enable_bru && !cm->bru.enabled &&
      cm->current_frame.frame_type == INTER_FRAME &&
      !av2_preserve_zero_lag_cbr_bru_lookahead(cpi)) {
    bru_lookahead_buf_refresh(cpi->lookahead,
                              cm->current_frame.refresh_frame_flags,
                              cm->ref_frame_map, ENCODE_STAGE);
  }

  if (cpi->level_params.keep_level_stats && !is_stat_generation_stage(cpi)) {
    // Reset per-CVS level statistics at the beginning of each sequence.
    if (cm->current_frame.cm_obu_type == OBU_CLOSED_LOOP_KEY &&
        cpi->dm_starts_temporal_unit) {
      av2_decoder_model_flush_implicit_output_for_operating_points(cpi, false);
      av2_encoder_check_target_level(cpi, true);
      av2_prepare_level_info_for_new_cvs(cpi);
    }
    update_level_info_for_frame_unit(cpi, dest, *size, *time_stamp, *time_end);
  }

  refresh_reference_frames(cpi);
  if (cpi->sf.rt_sf.rtc_enable_bru || cpi->rc.rtc_bru.sb_units > 0) {
    av2_commit_cbr_bru_dpb_sb_q(cpi);
  }

  if (cpi->level_params.keep_level_stats && !is_stat_generation_stage(cpi) &&
      cm->immediate_output_picture) {
    av2_decoder_model_observe_output_frame_buffers_for_operating_points(cpi,
                                                                        -1);
  }

#if CONFIG_ENTROPY_STATS
  av2_accumulate_frame_counts(&aggregate_fc, &cpi->counts);
#endif  // CONFIG_ENTROPY_STATS
  if (!(features->tip_frame_mode == TIP_FRAME_AS_OUTPUT) &&
      !cm->bru.frame_inactive_flag && !cm->bridge_frame_info.is_bridge_frame) {
    if (cm->seq_params.enable_avg_cdf && cm->seq_params.avg_cdf_type &&
        cm->tiles.rows * cm->tiles.cols > 1) {
      encoder_avg_tiles_cdfs(cpi);
    } else {
      cm->cur_frame->frame_context =
          cpi->tile_data[largest_tile_id].tctx;
    }
    av2_reset_cdf_symbol_counters(&cm->cur_frame->frame_context);
  } else {
    cm->cur_frame->frame_context = *cm->fc;
  }

#if CONFIG_COLLECT_COMPONENT_TIMING
  end_timing(cpi, encode_frame_to_data_rate_time);

  // Print out timing information.
  int i;
  fprintf(stderr, "\n Frame number: %d, Frame type: %s, Show Frame: %d\n",
          cm->current_frame.frame_number,
          get_frame_type_enum(cm->current_frame.frame_type),
          cm->immediate_output_picture);
  for (i = 0; i < kTimingComponents; i++) {
    cpi->component_time[i] += cpi->frame_component_time[i];
    fprintf(stderr, " %s:  %" PRId64 " us (total: %" PRId64 " us)\n",
            get_component_name(i), cpi->frame_component_time[i],
            cpi->component_time[i]);
    cpi->frame_component_time[i] = 0;
  }
#endif

  av2_rc_postencode_update(cpi, *size);
  if (cpi->rc_ledger != NULL && cpi->rc_ledger_slot >= 0) {
    av2_rc_ledger_reconcile(cpi->rc_ledger, cpi->rc_ledger_slot,
                            (int64_t)(*size) << 3);
    cpi->rc_ledger_slot = -1;
  }

  // Clear the one shot update flags for segmentation map and mode/ref loop
  // filter deltas.
  cm->seg.update_map = 0;
  cm->seg.update_data = 0;

  // A droppable frame might not be shown but it always
  // takes a space in the gf group. Therefore, even when
  // it is not shown, we still need update the count down.
  if (cm->immediate_output_picture) {
    ++current_frame->frame_number;
  }

  // after change the tile info in the bru frame_inactive, reset the flag to
  // default and reset the tile info
  if (cm->bru.enabled && cm->bru.frame_inactive_flag) {
    cm->bru.frame_inactive_flag = 0;
    av2_set_tile_info(cm, &cpi->oxcf.tile_cfg,
                      cpi->oxcf.resize_cfg.resize_mode);
    av2_tile_planner_maybe_apply(cpi);
  }

  return AVM_CODEC_OK;
}

// ---- Temporary frame-parallel feasibility instrumentation (AV2_FP_TRACE) ----
static int fp_trace_on(void) {
  static int on = -1;
  if (on < 0) on = getenv("AV2_FP_TRACE") != NULL;
  return on;
}

static void fp_trace_frame(const AV2_COMMON *cm, int frame_number, int disp,
                           int type, int pyr, int nrefs, const int *ref_disp,
                           int64_t usec) {
  if (!fp_trace_on()) return;
  fprintf(stderr, "FPTRACE fn=%d disp=%d type=%d pyr=%d nrefs=%d us=%" PRId64,
          frame_number, disp, type, pyr, nrefs, usec);
  for (int i = 0; i < nrefs; i++) fprintf(stderr, " r%d=%d", i, ref_disp[i]);
  int hist[INTER_REFS_PER_FRAME] = { 0 };
  const CommonModeInfoParams *mi_params = &cm->mi_params;
  for (int row = 0; row < mi_params->mi_rows; row++) {
    for (int col = 0; col < mi_params->mi_cols; col++) {
      const MB_MODE_INFO *mbmi =
          mi_params->mi_grid_base[row * mi_params->mi_stride + col];
      if (mbmi == NULL) continue;
      const MV_REFERENCE_FRAME rf = mbmi->ref_frame[0];
      if (rf >= 0 && rf < INTER_REFS_PER_FRAME) hist[rf]++;
    }
  }
  fprintf(stderr, " use=");
  for (int i = 0; i < INTER_REFS_PER_FRAME; i++)
    fprintf(stderr, "%d%s", hist[i], i == INTER_REFS_PER_FRAME - 1 ? "" : ",");
  fprintf(stderr, " dbg=%dx%d", mi_params->mi_rows, mi_params->mi_cols);
  fprintf(stderr, " refresh=0x%x show=%d\n",
          cm->current_frame.refresh_frame_flags, cm->immediate_output_picture);
}

int av2_encode(AV2_COMP *const cpi, uint8_t *const dest,
               const EncodeFrameInput *const frame_input,
               const EncodeFrameParams *const frame_params,
               EncodeFrameResults *const frame_results,
               int64_t *const time_stamp, int64_t *const time_end) {
  AV2_COMMON *const cm = &cpi->common;
  CurrentFrame *const current_frame = &cm->current_frame;

  cpi->unscaled_source = frame_input->source;
  cpi->source = frame_input->source;
  cpi->unscaled_last_source = frame_input->last_source;

  current_frame->refresh_frame_flags = frame_params->refresh_frame_flags;
  cm->current_frame.frame_type = frame_params->frame_type;
  cm->immediate_output_picture = frame_params->immediate_output_picture;
  cm->ref_frame_flags = frame_params->ref_frame_flags;
  cpi->speed = frame_params->speed;
  cpi->update_type_was_overlay =
      frame_params->frame_params_update_type_was_overlay;
  cpi->fb_idx_for_overlay = frame_params->fb_idx_for_overlay;
  cm->show_existing_frame = frame_params->duplicate_existing_frame;
  cm->sef_ref_fb_idx = frame_params->fb_idx_for_overlay;
  memcpy(cm->remapped_ref_idx, frame_params->remapped_ref_idx,
         INTER_REFS_PER_FRAME * sizeof(*cm->remapped_ref_idx));

  // NOTE: frame_number is reset only for the CLK
  if (av2_is_shown_keyframe(cpi, current_frame->frame_type) &&
      !cpi->update_type_was_overlay) {
    current_frame->key_frame_number += current_frame->frame_number;
    if (!cpi->oxcf.unit_test_cfg.single_seq_header_for_all_test)
      current_frame->frame_number = 0;
    if (cpi->oxcf.unit_test_cfg.multi_seq_header_test) {
      cm->seq_params.seq_header_id =
          (cm->seq_params.seq_header_id + 1) % MAX_SEQ_NUM;
    }
  }

  cm->current_frame.cm_obu_type = frame_params->frame_params_obu_type;
  current_frame->order_hint =
      (current_frame->frame_number + frame_params->order_offset) /
      (cpi->oxcf.unit_test_cfg.multi_layers_lag_test
           ? cpi->common.number_mlayers
           : 1);
  current_frame->display_order_hint = current_frame->order_hint;

  // scan the reference list. if all the display_order_hint of the reference
  // frame is smaller than the current display_order_hint,
  // duplicate_existing_frame is not applicable.
  cm->derive_sef_order_hint = false;
  if (cm->show_existing_frame) {
    bool valid_duplicate_existing_frame = false;
    for (int ref_idx = 0; ref_idx < cm->seq_params.ref_frames; ref_idx++) {
      if (cm->ref_frame_map[ref_idx] != NULL) {
        if (!is_tlayer_scalable_and_dependent(
                &cm->seq_params, current_frame->tlayer_id,
                cm->ref_frame_map[ref_idx]->tlayer_id,
                current_frame->mlayer_id))
          continue;
        if (!is_mlayer_scalable_and_dependent(
                &cm->seq_params, current_frame->mlayer_id,
                cm->ref_frame_map[ref_idx]->mlayer_id))
          continue;
        if (cm->ref_frame_map[ref_idx]->display_order_hint >=
            current_frame->display_order_hint) {
          valid_duplicate_existing_frame = true;
          break;
        }
      }
    }
    if (!valid_duplicate_existing_frame) cm->show_existing_frame = 0;
  }

  current_frame->display_order_hint_restricted = current_frame->order_hint;

  current_frame->pyramid_level = get_true_pyr_level(
      cpi->gf_group.layer_depth[cpi->gf_group.index],
      current_frame->frame_type == KEY_FRAME, cpi->gf_group.max_layer_depth,
      cpi->gf_group.update_type[cpi->gf_group.index] == KFFLT_OVERLAY_UPDATE);

  current_frame->tlayer_id = cm->tlayer_id;
  current_frame->mlayer_id = cm->mlayer_id;
  cm->restricted_prediction_switch =
      (cpi->oxcf.kf_cfg.enable_sframe && cpi->oxcf.kf_cfg.sframe_mode == 0) ||
      cpi->oxcf.tool_cfg.g_error_resilient_mode;

  // A CLK, or an OBU_RAS_FRAME (frame_type == S_FRAME with is_ras_frame ==
  // 1), is a random access point that closes any risk window opened by a
  // prior OBU_SWITCH frame immediately. An OLK is weaker: being open-loop,
  // it does not by itself guarantee the same drift-free reconstruction a
  // CLK does, and its leading pictures (and any immediately following
  // forward-KF overlay/successor frame) can still reference content from
  // before the OLK's own refresh. So the window only closes once we are
  // clearly past that span, mirroring the codebase's own olk_encountered
  // lifecycle (see bitstream.c). A restricted OBU_SWITCH (frame_type ==
  // S_FRAME, !OBU_RAS, restricted_prediction_switch == 1) (re)opens the risk
  // window for its own layer.
  const bool past_olk_leading_span =
      current_frame->display_order_hint >= cm->last_olk_disp_order_hint &&
      cpi->gf_group.update_type[cpi->gf_group.index] != FWD_KF_OVERLAY_UPDATE &&
      cpi->gf_group.update_type[cpi->gf_group.index] != FWD_KF_SUCCESSOR_UPDATE;
  if (current_frame->cm_obu_type == OBU_CLOSED_LOOP_KEY ||
      (cpi->olk_encountered && current_frame->frame_type != KEY_FRAME &&
       past_olk_leading_span) ||
      (current_frame->frame_type == S_FRAME && cpi->is_ras_frame == 1)) {
    close_switch_risk_windows(cm);
  } else if (current_frame->frame_type == S_FRAME &&
             cm->restricted_prediction_switch) {
    open_switch_risk_window(cm);
  }

  if (current_frame->frame_type == KEY_FRAME) {
    for (int i = 0; i < cm->seq_params.ref_frames; i++) {
      if (cm->ref_frame_map[i] != NULL)
        cm->ref_frame_map[i]->is_restricted = false;
    }
  }

  if (cm->restricted_prediction_switch) {
    if (current_frame->frame_type == S_FRAME) {
      av2_decoder_model_observe_restricted_output_for_operating_points(cpi);
      for (int i = 0; i < cm->seq_params.ref_frames; i++) {
        if (cm->ref_frame_map[i] != NULL) {
          if (is_mlayer_transitively_dependent(&cm->seq_params,
                                               cm->ref_frame_map[i]->mlayer_id,
                                               cm->mlayer_id)) {
            cm->ref_frame_map[i]->is_restricted = true;
          }
        }
      }
      // NOTE: the quantization matrices should be reset at {the first
      // restricted switch frame.}
      for (int qm_id = 0; qm_id < NUM_CUSTOM_QMS; qm_id++) {
        cpi->use_user_defined_qm[qm_id] = false;
      }
      // Re-initialize gqmatrix/giqmatrix pointers to predefined tables
      av2_qm_init(&cm->quant_params, av2_num_planes(cm));
    }
  }
  const int order_offset = cpi->gf_group.arf_src_offset[cpi->gf_group.index];
  const int cur_frame_disp =
      (cpi->common.current_frame.frame_number + order_offset) /
      (cpi->oxcf.unit_test_cfg.multi_layers_lag_test
           ? cpi->common.number_mlayers
           : 1);

  int use_olk_ref_only =
      cpi->gf_group.update_type[cpi->gf_group.index] == FWD_KF_OVERLAY_UPDATE ||
      cpi->gf_group.update_type[cpi->gf_group.index] == FWD_KF_SUCCESSOR_UPDATE;
  init_ref_map_pair(&cpi->common, cm->ref_frame_map_pairs,
                    current_frame->frame_type == KEY_FRAME,
                    cpi->is_ras_frame == 1, use_olk_ref_only);

  if (cm->seq_params.enable_explicit_ref_frame_map || frame_is_sframe(cm)) {
    av2_get_ref_frames_enc(cpi, cur_frame_disp, cm->ref_frame_map_pairs);
  } else {
    // Derive reference mapping in a resolution independent manner to generate
    // parameters needed in write_frame_size_with_refs
    av2_get_ref_frames(cm, cur_frame_disp, 0, 0, cm->ref_frame_map_pairs);
    av2_get_ref_frames(cm, cur_frame_disp, 1, 0, cm->ref_frame_map_pairs);
  }
  current_frame->absolute_poc =
      current_frame->key_frame_number + current_frame->display_order_hint;
  if (current_frame->frame_type == KEY_FRAME &&
      cpi->oxcf.kf_cfg.sframe_type == RAS_FRAME) {
    current_frame->long_term_id =
        cpi->common.current_frame.frame_number % MAX_NUM_LONG_TERM_FRAMES;
  } else {
    current_frame->long_term_id = -1;
  }
  current_frame->order_hint %=
      (1 << (cm->seq_params.order_hint_info.order_hint_bits_minus_1 + 1));

  // Note this is placed here to keep the same pyramid_level
  if (current_frame->frame_type == S_FRAME) {
    current_frame->display_order_hint = current_frame->order_hint;
    current_frame->display_order_hint_restricted = current_frame->order_hint;
  }
  if (is_stat_generation_stage(cpi)) {
    av2_first_pass(cpi, frame_input->ts_duration);
  } else if (cpi->oxcf.pass == 0 || cpi->oxcf.pass == 2) {
#if CONFIG_BITSTREAM_DEBUG
    assert(cpi->oxcf.max_threads <= 1 &&
           "bitstream debug tool does not support multithreading");
    bitstream_queue_record_write();
    avm_bitstream_queue_set_frame_write(
        (int)(derive_output_order_idx(cm, cm->cur_frame) * 2 +
              cm->immediate_output_picture));
#endif  // CONFIG_BITSTREAM_DEBUG
    const ResizeCfg *resize_cfg = &cpi->oxcf.resize_cfg;
    FeatureFlags *const features = &cm->features;
    const int current_frame_frame_number = cm->current_frame.frame_number;
    const bool current_disable_cdf_update = features->disable_cdf_update;
    const bool current_allow_lf_sub_pu = features->allow_lf_sub_pu;
    const bool current_allow_ref_frame_mvs = features->allow_ref_frame_mvs;
    const bool current_all_lossless = features->all_lossless;
    const OPTFLOW_REFINE_TYPE current_opfl_refine_type =
        features->opfl_refine_type;
    cm->bridge_frame_info.is_bridge_frame = 0;
    cm->bridge_frame_info.print_bridge_frame_in_log = 0;
    if ((resize_cfg->resize_mode == RESIZE_BRIDGE_FRAME_PATTERN) &&
        (cpi->gf_group.update_type[cpi->gf_group.index] != OVERLAY_UPDATE)) {
      int chunk_size = cm->bridge_frame_info.frame_count;
      if (chunk_size == 1) {
        cm->bridge_frame_info.is_bridge_frame = 1;
        cm->current_frame.display_order_hint = 0;
        cm->current_frame.absolute_poc = 0;
        cm->immediate_output_picture = 0;
        cm->implicit_output_picture = 0;
        cm->allow_direct_use = 0;
        cm->show_existing_frame = 0;
        cm->sef_ref_fb_idx = 0;
        cm->current_frame.order_hint = 0;
        cm->current_frame.frame_number = 0;
        cm->bridge_frame_info.bridge_frame_ref_idx = INVALID_IDX;
        cm->bridge_frame_info.bridge_frame_ref_idx_remapped = INVALID_IDX;
        cm->bridge_frame_info.print_bridge_frame_in_log = 1;
        features->allow_lf_sub_pu = false;
        features->disable_cdf_update = true;
        features->allow_ref_frame_mvs = false;
        features->all_lossless = false;
        features->opfl_refine_type = REFINE_NONE;
        for (int map_idx = 0; map_idx < cm->seq_params.ref_frames; map_idx++) {
          // Get reference frame buffer
          const RefCntBuffer *const buf = cm->ref_frame_map[map_idx];
          if (buf != NULL && cm->ref_frame_map[map_idx]->is_restricted)
            continue;
          if (buf != NULL && buf->display_order_hint == 0) {
            cm->bridge_frame_info.bridge_frame_ref_idx = map_idx;

            // Copy order hints from reference frame to bridge frame
            cm->current_frame.display_order_hint = buf->display_order_hint;
            cm->current_frame.absolute_poc = buf->absolute_poc;
            cm->current_frame.order_hint = buf->order_hint;
            cm->current_frame.frame_number = buf->order_hint;

            cm->quant_params.base_qindex = buf->base_qindex;
            if (av2_num_planes(cm) > 1) {
              cm->quant_params.u_ac_delta_q = buf->u_ac_delta_q;
              cm->quant_params.v_ac_delta_q = buf->v_ac_delta_q;
            } else {
              cm->quant_params.v_ac_delta_q = cm->quant_params.u_ac_delta_q = 0;
            }
            cm->cur_frame->base_qindex = cm->quant_params.base_qindex;
            cm->cur_frame->u_ac_delta_q = cm->quant_params.u_ac_delta_q;
            cm->cur_frame->v_ac_delta_q = cm->quant_params.v_ac_delta_q;

            // Bridge frames should inherit the restricted status from their
            // reference
            cm->cur_frame->is_restricted = buf->is_restricted;
            break;
          }
        }
        if (cm->bridge_frame_info.bridge_frame_ref_idx == INVALID_IDX) {
          avm_internal_error(&cm->error, AVM_CODEC_CORRUPT_FRAME,
                             "Cannot find bridge frame reference frame");
          return AVM_CODEC_ERROR;
        }
        cm->bridge_frame_info.bridge_frame_overwrite_flag = 1;
        cm->current_frame.refresh_frame_flags =
            (1 << cm->bridge_frame_info.bridge_frame_ref_idx);
        init_ref_map_pair(&cpi->common, cm->ref_frame_map_pairs,
                          current_frame->frame_type == KEY_FRAME,
                          cpi->is_ras_frame == 1,
                          /*use_olk_tu_ref_only=*/0);

        // Derive reference mapping in a resolution independent manner to
        // generate parameters needed in write_frame_size_with_refs
        av2_get_ref_frames(cm, cur_frame_disp, 0, 0, cm->ref_frame_map_pairs);
        av2_get_ref_frames(cm, cur_frame_disp, 1, 0, cm->ref_frame_map_pairs);
      }
    }

    int fp_ref_disp[INTER_REFS_PER_FRAME];
    const int fp_nrefs = cm->ref_frames_info.num_total_refs;
    for (int i = 0; i < INTER_REFS_PER_FRAME; i++) {
      fp_ref_disp[i] = -1;
      const int slot = cm->remapped_ref_idx[i];
      if (slot >= 0 && slot < REF_FRAMES && cm->ref_frame_map[slot] != NULL)
        fp_ref_disp[i] = (int)cm->ref_frame_map[slot]->display_order_hint;
    }
    const int fp_fn = cm->current_frame.frame_number;
    const int fp_disp = cm->current_frame.display_order_hint;
    const int fp_type = cm->current_frame.frame_type;
    const int fp_pyr = cm->current_frame.pyramid_level;
    struct avm_usec_timer fp_timer;
    avm_usec_timer_start(&fp_timer);
    if (encode_frame_to_data_rate(cpi, &frame_results->size, dest, time_stamp,
                                  time_end) != AVM_CODEC_OK) {
      return AVM_CODEC_ERROR;
    }
    avm_usec_timer_mark(&fp_timer);
    fp_trace_frame(cm, fp_fn, fp_disp, fp_type, fp_pyr, fp_nrefs, fp_ref_disp,
                   avm_usec_timer_elapsed(&fp_timer));
    cm->bridge_frame_info.frame_count++;
    if (cm->bridge_frame_info.is_bridge_frame) {
      features->disable_cdf_update = current_disable_cdf_update;
      features->allow_lf_sub_pu = current_allow_lf_sub_pu;
      features->allow_ref_frame_mvs = current_allow_ref_frame_mvs;
      features->all_lossless = current_all_lossless;
      features->opfl_refine_type = current_opfl_refine_type;
      cm->current_frame.frame_number = current_frame_frame_number;
      cm->bridge_frame_info.is_bridge_frame = 0;
    }
  }
  return AVM_CODEC_OK;
}

#if CONFIG_DENOISE
static int apply_denoise_2d(AV2_COMP *cpi, YV12_BUFFER_CONFIG *sd,
                            int block_size, float noise_level,
                            int64_t time_stamp, int64_t end_time) {
  AV2_COMMON *const cm = &cpi->common;
  if (!cpi->denoise_and_model) {
    cpi->denoise_and_model = avm_denoise_and_model_alloc(
        cm->seq_params.bit_depth, block_size, noise_level);
    if (!cpi->denoise_and_model) {
      avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                         "Error allocating denoise and model");
      return -1;
    }
  }
  if (!cpi->film_grain_table) {
    cpi->film_grain_table = avm_malloc(sizeof(*cpi->film_grain_table));
    if (!cpi->film_grain_table) {
      avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                         "Error allocating grain table");
      return -1;
    }
    memset(cpi->film_grain_table, 0, sizeof(*cpi->film_grain_table));
  }
  if (avm_denoise_and_model_run(cpi->denoise_and_model, sd,
                                &cm->film_grain_params)) {
    if (cm->film_grain_params.apply_grain) {
      cm->film_grain_params.block_size =
          cpi->oxcf.tune_cfg.film_grain_block_size;
      // For monochrome sequence, drop the chroma estimates
      // here so the model that gets written matches what the decoder parses;
      // otherwise the chroma AR coefficients are written but never read and
      // the bitstream desynchronises.
      if (cm->seq_params.monochrome)
        reset_film_grain_chroma_params(&cm->film_grain_params);
      avm_film_grain_table_append(cpi->film_grain_table, time_stamp, end_time,
                                  &cm->film_grain_params);
    }
  }
  return 0;
}
#endif

int av2_receive_raw_frame(AV2_COMP *cpi, avm_enc_frame_flags_t frame_flags,
                          YV12_BUFFER_CONFIG *sd, int64_t time_stamp,
                          int64_t end_time) {
  AV2_COMMON *const cm = &cpi->common;
  // A new input submission may recycle source/reconstruction slots used by
  // pending asynchronous metrics (R29).
  if (cpi->async_metrics) av2_encoder_flush_metrics(cpi);

  SequenceHeader *const seq_params = &cm->seq_params;
  int res = 0;

#if CONFIG_TUNE_VMAF
  YV12_BUFFER_CONFIG vmaf_sd;
  memset(&vmaf_sd, 0, sizeof(vmaf_sd));
  bool used_vmaf_copy = false;
  if (!is_stat_generation_stage(cpi) &&
      cpi->oxcf.tune_cfg.tuning == AVM_TUNE_VMAF_MAX_GAIN) {
    if (av2_vmaf_copy_source_frame(cpi, sd, &vmaf_sd, false) != 0 ||
        av2_vmaf_blk_preprocessing(cpi, &vmaf_sd) != 0) {
      avm_free_frame_buffer(&vmaf_sd);
      avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                         "Failed to allocate VMAF preprocessing buffer");
    }
    sd = &vmaf_sd;
    used_vmaf_copy = true;
  }
#endif

#if CONFIG_INTERNAL_STATS
  struct avm_usec_timer timer;
  avm_usec_timer_start(&timer);
#endif
#if CONFIG_DENOISE
  if (cpi->oxcf.noise_level > 0)
    if (apply_denoise_2d(cpi, sd, cpi->oxcf.noise_block_size,
                         cpi->oxcf.noise_level, time_stamp, end_time) < 0)
      res = -1;
#endif  //  CONFIG_DENOISE

  if (cpi->lookahead != NULL && cpi->source_prep == NULL)
    av2_encoder_attach_source_pipeline(cpi);
  const int order_offset = cpi->gf_group.arf_src_offset[cpi->gf_group.index];
  const int disp_order_hint = (cm->current_frame.frame_number + order_offset) /
                              (cpi->oxcf.unit_test_cfg.multi_layers_lag_test
                                   ? cpi->common.number_mlayers
                                   : 1);
#if CONFIG_TUNE_VMAF
  // The temporary VMAF buffer is released immediately below, so its copy must
  // complete synchronously; the normal path overlaps ingestion with coding.
  const int push_err = used_vmaf_copy
                           ? av2_lookahead_push(cpi->lookahead, sd, time_stamp,
                                                end_time, disp_order_hint,
                                                frame_flags,
                                                cpi->alloc_pyramid)
                           : av2_lookahead_push_async(
                                 cpi->lookahead, sd, time_stamp, end_time,
                                 disp_order_hint, frame_flags,
                                 cpi->alloc_pyramid);
#else
  const int push_err = av2_lookahead_push_async(
      cpi->lookahead, sd, time_stamp, end_time, disp_order_hint, frame_flags,
      cpi->alloc_pyramid);
#endif
  if (push_err) res = -1;
#if CONFIG_TUNE_VMAF
  avm_free_frame_buffer(&vmaf_sd);
#endif
#if CONFIG_INTERNAL_STATS
  avm_usec_timer_mark(&timer);
  cpi->time_receive_data += avm_usec_timer_elapsed(&timer);
#endif
  // Note: Regarding profile setting, the following checks are added to help
  // choose a proper profile for the input video. The criterion is that all
  // bitstreams must be designated as the lowest profile that match its content.
  // E.G. A bitstream that contains 4:4:4 video must be designated as High
  // Profile in the seq header, and likewise a bitstream that contains 4:2:2
  // bitstream must be designated as Professional Profile in the sequence
  // header.
  if (!av2_check_profile_interop_conformance(seq_params, &cm->error, 0)) {
    avm_internal_error(&cm->error, AVM_CODEC_INVALID_PARAM,
                       "Non-4:2:0 color format requires profile 4 or 5");
    res = -1;
  }
  return res;
}

#if CONFIG_INTERNAL_STATS
extern double av2_get_blockiness(const unsigned char *img1, int img1_pitch,
                                 const unsigned char *img2, int img2_pitch,
                                 int width, int height);

static void adjust_image_stat(double y, double u, double v, double all,
                              ImageStat *s) {
  s->stat[STAT_Y] += y;
  s->stat[STAT_U] += u;
  s->stat[STAT_V] += v;
  s->stat[STAT_ALL] += all;
  s->worst = AVMMIN(s->worst, all);
}

static void compute_internal_stats(AV2_COMP *cpi, int frame_bytes) {
  AV2_COMMON *const cm = &cpi->common;
  const uint32_t in_bit_depth = cpi->oxcf.input_cfg.input_bit_depth;
  const uint32_t bit_depth = cpi->td.mb.e_mbd.bd;

#if CONFIG_INTER_STATS_ONLY
  if (cm->current_frame.frame_type == KEY_FRAME) return;  // skip key frame
#endif
  cpi->bytes += frame_bytes;
  if (cm->immediate_output_picture) {
    const YV12_BUFFER_CONFIG *orig = cpi->source;
    const YV12_BUFFER_CONFIG *recon =
        cpi->common.show_existing_frame
            ? &cpi->common.ref_frame_map[cpi->common.sef_ref_fb_idx]->buf
            : &cpi->common.cur_frame->buf;
    double y, u, v, frame_all;

    cpi->count[0]++;
    cpi->count[1]++;
    if (cpi->b_calculate_psnr) {
      PSNR_STATS psnr;
      double frame_ssim2 = 0.0, weight = 0.0;
      avm_clear_system_state();
      avm_calc_highbd_psnr(orig, recon, &psnr, bit_depth, in_bit_depth,
                           is_lossless_requested(&cpi->oxcf.rc_cfg));
      adjust_image_stat(psnr.psnr[1], psnr.psnr[2], psnr.psnr[3], psnr.psnr[0],
                        &(cpi->psnr[0]));
      cpi->total_sq_error[0] += psnr.sse[0];
      cpi->total_samples[0] += psnr.samples[0];
      frame_ssim2 =
          avm_highbd_calc_ssim(orig, recon, &weight, bit_depth, in_bit_depth);

      cpi->worst_ssim = AVMMIN(cpi->worst_ssim, frame_ssim2);
      cpi->summed_quality += frame_ssim2 * weight;
      cpi->summed_weights += weight;

      // Compute PSNR based on stream bit depth
      if (in_bit_depth < bit_depth) {
        adjust_image_stat(psnr.psnr_hbd[1], psnr.psnr_hbd[2], psnr.psnr_hbd[3],
                          psnr.psnr_hbd[0], &cpi->psnr[1]);
        cpi->total_sq_error[1] += psnr.sse_hbd[0];
        cpi->total_samples[1] += psnr.samples_hbd[0];
      }
    }

    frame_all =
        avm_calc_fastssim(orig, recon, &y, &u, &v, bit_depth, in_bit_depth);
    adjust_image_stat(y, u, v, frame_all, &cpi->fastssim);
    frame_all = avm_psnrhvs(orig, recon, &y, &u, &v, bit_depth, in_bit_depth);
    adjust_image_stat(y, u, v, frame_all, &cpi->psnrhvs);
  }
}

#endif  // CONFIG_INTERNAL_STATS

/* R29: optional asynchronous quality/metrics computation. The source and
 * reconstruction frame views are retained only until the bounded queue is
 * drained at the end of the submission call; legacy callers (async_metrics ==
 * 0) retain the synchronous path and packet semantics. */
typedef struct PendingMetrics {
  AV2BgTask task;
  struct PendingMetrics *next;
  YV12_BUFFER_CONFIG orig;
  YV12_BUFFER_CONFIG recon;
  uint32_t in_bit_depth;
  uint32_t bit_depth;
  int lossless;
  int frame_bytes;
  int want_psnr_packet;
  int want_internal;
  int internal_skip;
  int immediate_output;
  int calc_psnr;
  int has_psnr;
  PSNR_STATS psnr;
  double ssim2;
  double ssim_weight;
  double fast_y, fast_u, fast_v, fast_all;
  double hvs_y, hvs_u, hvs_v, hvs_all;
} PendingMetrics;

static void metrics_job_fn(void *arg) {
  PendingMetrics *m = (PendingMetrics *)arg;
  const YV12_BUFFER_CONFIG *orig = &m->orig;
  const YV12_BUFFER_CONFIG *recon = &m->recon;
  if (m->want_psnr_packet || (m->want_internal && !m->internal_skip &&
                              m->immediate_output && m->calc_psnr)) {
    avm_clear_system_state();
    avm_calc_highbd_psnr(orig, recon, &m->psnr, m->bit_depth, m->in_bit_depth,
                         m->lossless);
    m->has_psnr = 1;
  }
#if CONFIG_INTERNAL_STATS
  if (m->want_internal && !m->internal_skip && m->immediate_output) {
    if (m->calc_psnr) {
      m->ssim2 = avm_highbd_calc_ssim(orig, recon, &m->ssim_weight,
                                      m->bit_depth, m->in_bit_depth);
    }
    m->fast_all = avm_calc_fastssim(orig, recon, &m->fast_y, &m->fast_u,
                                    &m->fast_v, m->bit_depth, m->in_bit_depth);
    m->hvs_all = avm_psnrhvs(orig, recon, &m->hvs_y, &m->hvs_u, &m->hvs_v,
                             m->bit_depth, m->in_bit_depth);
  }
#else
  (void)orig;
  (void)recon;
#endif
}

static void metrics_apply_one(AV2_COMP *cpi, PendingMetrics *m) {
  if (m->want_psnr_packet && m->has_psnr) {
    struct avm_codec_cx_pkt pkt;
    memset(&pkt, 0, sizeof(pkt));
    for (int i = 0; i < 4; ++i) {
      pkt.data.psnr.samples[i] = m->psnr.samples[i];
      pkt.data.psnr.sse[i] = m->psnr.sse[i];
      pkt.data.psnr.psnr[i] = m->psnr.psnr[i];
    }
    if (m->in_bit_depth < m->bit_depth) {
      for (int i = 0; i < 4; ++i) {
        pkt.data.psnr.samples_hbd[i] = m->psnr.samples_hbd[i];
        pkt.data.psnr.sse_hbd[i] = m->psnr.sse_hbd[i];
        pkt.data.psnr.psnr_hbd[i] = m->psnr.psnr_hbd[i];
      }
    }
    pkt.kind = AVM_CODEC_PSNR_PKT;
    if (cpi->output_pkt_list != NULL)
      avm_codec_pkt_list_add(cpi->output_pkt_list, &pkt);
  }
#if CONFIG_INTERNAL_STATS
  if (m->want_internal && !m->internal_skip) {
    cpi->bytes += m->frame_bytes;
    if (m->immediate_output) {
      cpi->count[0]++;
      cpi->count[1]++;
      if (m->calc_psnr && m->has_psnr) {
        adjust_image_stat(m->psnr.psnr[1], m->psnr.psnr[2], m->psnr.psnr[3],
                          m->psnr.psnr[0], &(cpi->psnr[0]));
        cpi->total_sq_error[0] += m->psnr.sse[0];
        cpi->total_samples[0] += m->psnr.samples[0];
        cpi->worst_ssim = AVMMIN(cpi->worst_ssim, m->ssim2);
        cpi->summed_quality += m->ssim2 * m->ssim_weight;
        cpi->summed_weights += m->ssim_weight;
        if (m->in_bit_depth < m->bit_depth) {
          adjust_image_stat(m->psnr.psnr_hbd[1], m->psnr.psnr_hbd[2],
                            m->psnr.psnr_hbd[3], m->psnr.psnr_hbd[0],
                            &(cpi->psnr[1]));
          cpi->total_sq_error[1] += m->psnr.sse_hbd[0];
          cpi->total_samples[1] += m->psnr.samples_hbd[0];
        }
      }
      adjust_image_stat(m->fast_y, m->fast_u, m->fast_v, m->fast_all,
                        &cpi->fastssim);
      adjust_image_stat(m->hvs_y, m->hvs_u, m->hvs_v, m->hvs_all,
                        &cpi->psnrhvs);
    }
  }
#else
  (void)cpi;
#endif
}

void av2_encoder_flush_metrics(AV2_COMP *cpi) {
  if (cpi == NULL || cpi->metrics_queue == NULL) return;
  PendingMetrics *m = (PendingMetrics *)cpi->pending_metrics;
  while (m != NULL) {
    PendingMetrics *next = m->next;
    av2_bg_queue_wait(cpi->metrics_queue, &m->task);
    metrics_apply_one(cpi, m);
    if (cpi->pending_metrics_count > 0) cpi->pending_metrics_count--;
    avm_free(m);
    m = next;
  }
  cpi->pending_metrics = NULL;
  cpi->pending_metrics_tail = NULL;
}

static void submit_metrics_job(AV2_COMP *cpi, int frame_bytes,
                               int want_psnr_packet, int want_internal) {
  if (cpi->metrics_queue == NULL || cpi->source == NULL) return;
  AV2_COMMON *const cm = &cpi->common;
  if (cpi->pending_metrics_count >= 8) av2_encoder_flush_metrics(cpi);
  PendingMetrics *m = (PendingMetrics *)avm_calloc(1, sizeof(*m));
  if (m == NULL) return;
  m->orig = *cpi->source;
  const YV12_BUFFER_CONFIG *recon_cfg =
      cm->show_existing_frame
          ? &cm->ref_frame_map[cm->sef_ref_fb_idx]->buf
          : &cm->cur_frame->buf;
  m->recon = *recon_cfg;
  m->in_bit_depth = cpi->oxcf.input_cfg.input_bit_depth;
  m->bit_depth = cpi->td.mb.e_mbd.bd;
  m->lossless = is_lossless_requested(&cpi->oxcf.rc_cfg);
  m->frame_bytes = frame_bytes;
  m->want_psnr_packet = want_psnr_packet;
  m->want_internal = want_internal;
  m->immediate_output = cm->immediate_output_picture;
  m->calc_psnr = cpi->b_calculate_psnr;
#if CONFIG_INTER_STATS_ONLY
  m->internal_skip = cm->current_frame.frame_type == KEY_FRAME;
#else
  m->internal_skip = 0;
#endif
  m->task.fn = metrics_job_fn;
  m->task.arg = m;
  // Append to the in-flight list (submission order).
  if (cpi->pending_metrics_tail != NULL) {
    ((PendingMetrics *)cpi->pending_metrics_tail)->next = m;
  } else {
    cpi->pending_metrics = m;
  }
  cpi->pending_metrics_tail = m;
  cpi->pending_metrics_count++;
  if (av2_bg_queue_submit(cpi->metrics_queue, &m->task, 1) < 0) {
    // Fallback: compute synchronously on this thread.
    metrics_job_fn(m);
  }
}

int av2_get_compressed_data(AV2_COMP *cpi, unsigned int *frame_flags,
                            size_t *size, uint8_t *dest, int64_t *time_stamp,
                            int64_t *time_end, int flush,
                            const avm_rational64_t *timestamp_ratio,
                            bool dm_starts_temporal_unit) {
  const AV2EncoderConfig *const oxcf = &cpi->oxcf;
  AV2_COMMON *const cm = &cpi->common;
  // Complete any quality jobs from the previous picture before its source or
  // reconstruction buffers can be recycled by this picture (R29).
  if (cpi->async_metrics && cpi->pending_metrics_count > 0) {
    av2_encoder_flush_metrics(cpi);
  }
  cm->cur_mfh_id = oxcf->tool_cfg.enable_mfh_obu_signaling ? 1 : 0;
  cm->implicit_output_picture = 0;
  cm->allow_direct_use = 0;
  cpi->dm_starts_temporal_unit = dm_starts_temporal_unit;
  *size = 0;
#if CONFIG_INTERNAL_STATS
  struct avm_usec_timer cmptimer;
  avm_usec_timer_start(&cmptimer);
#endif

  av2_set_high_precision_mv(cpi, MV_PRECISION_ONE_EIGHTH_PEL);

  // Normal defaults
  cm->features.cross_frame_context = CROSS_FRAME_CONTEXT_FORWARD;

  // Initialize fields related to forward keyframes
  cpi->no_show_fwd_kf = 0;

  check_ref_count_status_enc(cpi);
  if (assign_cur_frame_new_fb(cm) == NULL) return AVM_CODEC_ERROR;

  const int result =
      av2_encode_strategy(cpi, size, dest, frame_flags, time_stamp, time_end,
                          timestamp_ratio, flush);
  if (result == -1) {
    // Returning -1 indicates no frame encoded; more input is required
    if (flush) {
      av2_encoder_decoder_model_finish_for_operating_points(cpi);
      av2_encoder_check_target_level(cpi, true);
    }
    return -1;
  }
  if (result != AVM_CODEC_OK) {
    return AVM_CODEC_ERROR;
  }
  av2_encoder_check_target_level(cpi, false);
#if CONFIG_INTERNAL_STATS
  avm_usec_timer_mark(&cmptimer);
  cpi->time_compress_data += avm_usec_timer_elapsed(&cmptimer);
#endif  // CONFIG_INTERNAL_STATS
  const int want_psnr_pkt =
      cpi->b_calculate_psnr &&
      (cpi->update_type_was_overlay ||
       (*size > 0 && !is_stat_generation_stage(cpi) &&
        cm->immediate_output_picture));
#if CONFIG_INTERNAL_STATS
  const int want_internal = !is_stat_generation_stage(cpi);
#else
  const int want_internal = 0;
#endif
  if (cpi->async_metrics && cpi->metrics_queue != NULL &&
      (want_psnr_pkt || want_internal)) {
    submit_metrics_job(cpi, (int)(*size), want_psnr_pkt, want_internal);
  } else {
    if (want_psnr_pkt) generate_psnr_packet(cpi);
#if CONFIG_INTERNAL_STATS
    if (want_internal) compute_internal_stats(cpi, (int)(*size));
#endif  // CONFIG_INTERNAL_STATS
  }
#if CONFIG_SPEED_STATS
  if (!is_stat_generation_stage(cpi) && !cm->show_existing_frame) {
    cpi->tx_search_count += cpi->td.mb.txfm_search_info.tx_search_count;
    cpi->td.mb.txfm_search_info.tx_search_count = 0;
  }
#endif  // CONFIG_SPEED_STATS

  avm_clear_system_state();

  // All asynchronous lookahead ingestion for this submission must complete
  // before returning to a caller that may reuse its input image.
  if (cpi->lookahead != NULL && av2_lookahead_flush_ingest(cpi->lookahead)) {
    return AVM_CODEC_ERROR;
  }

  return AVM_CODEC_OK;
}

int av2_get_preview_raw_frame(AV2_COMP *cpi, YV12_BUFFER_CONFIG *dest) {
  AV2_COMMON *cm = &cpi->common;
  if (!cm->immediate_output_picture) {
    return -1;
  } else {
    int ret;
    if (cm->cur_frame != NULL) {
      *dest = cm->cur_frame->buf;
      dest->y_width = cm->width;
      dest->y_height = cm->height;
      dest->uv_width = cm->width >> cm->seq_params.subsampling_x;
      dest->uv_height = cm->height >> cm->seq_params.subsampling_y;
      ret = 0;
    } else {
      ret = -1;
    }
    avm_clear_system_state();
    return ret;
  }
}

int av2_get_last_show_frame(AV2_COMP *cpi, YV12_BUFFER_CONFIG *frame) {
  if (cpi->last_show_frame_buf == NULL) return -1;

  *frame = cpi->last_show_frame_buf->buf;
  return 0;
}

avm_codec_err_t av2_copy_new_frame_enc(AV2_COMMON *cm,
                                       YV12_BUFFER_CONFIG *new_frame,
                                       YV12_BUFFER_CONFIG *sd) {
  const int num_planes = av2_num_planes(cm);
  if (!avm_equal_dimensions_and_border(new_frame, sd))
    avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                       "Incorrect buffer dimensions");
  else
    avm_yv12_copy_frame(new_frame, sd, num_planes);

  return cm->error.error_code;
}

int av2_set_internal_size(AV2EncoderConfig *const oxcf,
                          ResizePendingParams *resize_pending_params,
                          AVM_SCALING horiz_mode, AVM_SCALING vert_mode) {
  int hr = 0, hs = 0, vr = 0, vs = 0;

  if (horiz_mode > ONETWO || vert_mode > ONETWO) return -1;

  Scale2Ratio(horiz_mode, &hr, &hs);
  Scale2Ratio(vert_mode, &vr, &vs);

  // always go to the next whole number
  resize_pending_params->width = (hs - 1 + oxcf->frm_dim_cfg.width * hr) / hs;
  resize_pending_params->height = (vs - 1 + oxcf->frm_dim_cfg.height * vr) / vs;

  if (horiz_mode != NORMAL || vert_mode != NORMAL) {
    oxcf->resize_cfg.resize_mode = RESIZE_FIXED;
    oxcf->algo_cfg.enable_tpl_model = 0;
  }
  return 0;
}

int av2_get_quantizer(AV2_COMP *cpi) {
  return cpi->common.quant_params.base_qindex;
}

typedef struct {
  size_t src_offset;
  size_t payload_size;
  size_t dst_offset;
  uint16_t header_size;
  uint8_t old_length_size;
  uint8_t new_length_size;
  uint8_t header[2];
} AnnexBObuInfo;

int av2_convert_sect5obus_to_annexb_capacity(uint8_t *buffer,
                                             size_t *frame_size,
                                             size_t capacity) {
  const size_t input_size = *frame_size;
  AnnexBObuInfo stack_obus[32];
  AnnexBObuInfo *obus = stack_obus;
  size_t num_obus = 0;
  size_t obu_capacity = sizeof(stack_obus) / sizeof(stack_obus[0]);
  size_t in_offset = 0;
  size_t out_offset = 0;

  // Parse and validate all OBU spans before modifying the buffer.
  while (in_offset < input_size) {
    const size_t remaining = input_size - in_offset;
    if (remaining < 1) goto error;
    const uint32_t obu_header_size = (buffer[in_offset] >> 7) & 1 ? 2 : 1;
    if (remaining < obu_header_size) goto error;
    uint64_t obu_payload_size = 0;
    size_t length_of_payload_size = 0;
    if (avm_uleb_decode(buffer + in_offset + obu_header_size,
                        remaining - obu_header_size, &obu_payload_size,
                        &length_of_payload_size) != 0) {
      goto error;
    }
    const size_t payload_offset =
        in_offset + obu_header_size + length_of_payload_size;
    if (obu_payload_size > input_size - payload_offset) goto error;
    const uint64_t obu_size = (uint64_t)obu_header_size + obu_payload_size;
    if (obu_size > UINT32_MAX) goto error;
    const size_t new_length_size = avm_uleb_size_in_bytes(obu_size);
    if (obu_size > SIZE_MAX - out_offset ||
        new_length_size > SIZE_MAX - out_offset - (size_t)obu_size) {
      goto error;
    }
    if (num_obus == obu_capacity) {
      if (obu_capacity > SIZE_MAX / 2) goto error;
      const size_t new_capacity = obu_capacity * 2;
      AnnexBObuInfo *new_obus =
          obus == stack_obus
              ? (AnnexBObuInfo *)malloc(sizeof(*new_obus) * new_capacity)
              : (AnnexBObuInfo *)realloc(obus,
                                         sizeof(*new_obus) * new_capacity);
      if (new_obus == NULL) goto error;
      if (obus == stack_obus) {
        memcpy(new_obus, stack_obus, sizeof(stack_obus));
      }
      obus = new_obus;
      obu_capacity = new_capacity;
    }
    AnnexBObuInfo *const obu = &obus[num_obus++];
    obu->src_offset = in_offset;
    obu->payload_size = (size_t)obu_payload_size;
    obu->dst_offset = out_offset;
    obu->header_size = (uint16_t)obu_header_size;
    obu->old_length_size = (uint8_t)length_of_payload_size;
    obu->new_length_size = (uint8_t)new_length_size;
    memcpy(obu->header, buffer + in_offset, obu_header_size);
    in_offset = payload_offset + (size_t)obu_payload_size;
    out_offset += new_length_size + (size_t)obu_size;
  }
  if (out_offset > capacity) goto error;

  if (out_offset == input_size) {
    // All length fields keep their original width; patch headers in place.
    for (size_t i = 0; i < num_obus; ++i) {
      const AnnexBObuInfo *const obu = &obus[i];
      uint8_t *const dst = buffer + obu->dst_offset;
      const uint64_t obu_size = (uint64_t)obu->header_size + obu->payload_size;
      size_t coded_obu_size = 0;
      if (avm_uleb_encode(obu_size, obu->new_length_size, dst,
                          &coded_obu_size) != 0 ||
          coded_obu_size != obu->new_length_size) {
        goto error;
      }
      memcpy(dst + obu->new_length_size, obu->header, obu->header_size);
    }
  } else {
    // Relocate payloads once, from the end, so growing prefixes never
    // overwrite unread OBU data.
    for (size_t i = num_obus; i-- > 0;) {
      const AnnexBObuInfo *const obu = &obus[i];
      uint8_t *const dst = buffer + obu->dst_offset;
      const uint8_t *const src_payload =
          buffer + obu->src_offset + obu->old_length_size + obu->header_size;
      uint8_t *const dst_payload =
          dst + obu->new_length_size + obu->header_size;
      if (dst_payload != src_payload) {
        memmove(dst_payload, src_payload, obu->payload_size);
      }
      const uint64_t obu_size = (uint64_t)obu->header_size + obu->payload_size;
      size_t coded_obu_size = 0;
      if (avm_uleb_encode(obu_size, obu->new_length_size, dst,
                          &coded_obu_size) != 0 ||
          coded_obu_size != obu->new_length_size) {
        goto error;
      }
      memcpy(dst + obu->new_length_size, obu->header, obu->header_size);
    }
  }

  if (obus != stack_obus) free(obus);
  *frame_size = out_offset;
  return AVM_CODEC_OK;

error:
  if (obus != stack_obus) free(obus);
  return AVM_CODEC_ERROR;
}

int av2_convert_sect5obus_to_annexb(uint8_t *buffer, size_t *frame_size) {
  return av2_convert_sect5obus_to_annexb_capacity(buffer, frame_size,
                                                  SIZE_MAX);
}

void av2_apply_encoding_flags(AV2_COMP *cpi, avm_enc_frame_flags_t flags) {
  // TODO(yunqingwang): For what references to use, external encoding flags
  // should be consistent with internal reference frame selection. Need to
  // ensure that there is not conflict between the two. In AV2 encoder, the
  // priority rank for 7 reference frames are: LAST, ALTREF, LAST2, LAST3,
  // GOLDEN, BWDREF, ALTREF2.

  ExternalFlags *const ext_flags = &cpi->ext_flags;
  ExtRefreshFrameFlagsInfo *const ext_refresh_frame_flags =
      &ext_flags->refresh_frame;
  ext_flags->ref_frame_flags = AVM_REFFRAME_ALL;

  if (flags & AVM_EFLAG_NO_UPD_ALL) {
    ext_refresh_frame_flags->all_ref_frames = 0;
    ext_refresh_frame_flags->update_pending = 1;
  } else {
    ext_refresh_frame_flags->all_ref_frames = 1;
    ext_refresh_frame_flags->update_pending = 0;
  }

  ext_flags->use_ref_frame_mvs = cpi->oxcf.tool_cfg.enable_ref_frame_mvs &
                                 ((flags & AVM_EFLAG_NO_REF_FRAME_MVS) == 0);
  ext_flags->use_s_frame = cpi->oxcf.kf_cfg.enable_sframe &&
                           (((flags & AVM_EFLAG_SET_S_FRAME) != 0) ||
                            cpi->oxcf.unit_test_cfg.insert_sframe);
  ext_flags->use_primary_ref_none =
      (flags & AVM_EFLAG_SET_PRIMARY_REF_NONE) != 0;
}

avm_fixed_buf_t *av2_get_global_headers(AV2_COMP *cpi) {
  if (!cpi) return NULL;

  AV2_COMMON *const cm = &cpi->common;
  uint8_t header_buf[512] = { 0 };

  if (setjmp(cm->error.jmp)) {
    cm->error.setjmp = 0;
    return NULL;
  }
  cm->error.setjmp = 1;
  const uint32_t sequence_header_size = av2_write_sequence_header_obu(
      &cm->seq_params, &header_buf[0], &cm->error);
  cm->error.setjmp = 0;
  assert(sequence_header_size <= sizeof(header_buf));
  if (sequence_header_size == 0) return NULL;

  uint8_t obu_header[2];
  const uint32_t obu_header_size =
      av2_write_obu_header(OBU_SEQUENCE_HEADER, 0, 0, &obu_header[0]);
  const uint32_t obu_size = obu_header_size + sequence_header_size;
  const size_t size_field_size = avm_uleb_size_in_bytes(obu_size);
  const size_t payload_offset = size_field_size + obu_header_size;

  if (payload_offset + sequence_header_size > sizeof(header_buf)) return NULL;
  memmove(&header_buf[payload_offset], &header_buf[0], sequence_header_size);
  memcpy(&header_buf[size_field_size], &obu_header[0], obu_header_size);

  size_t coded_size_field_size = 0;
  if (avm_uleb_encode(obu_size, size_field_size, &header_buf[0],
                      &coded_size_field_size) != 0) {
    return NULL;
  }
  assert(coded_size_field_size == size_field_size);

  avm_fixed_buf_t *global_headers =
      (avm_fixed_buf_t *)malloc(sizeof(*global_headers));
  if (!global_headers) return NULL;

  const size_t global_header_buf_size =
      obu_header_size + size_field_size + sequence_header_size;

  global_headers->buf = malloc(global_header_buf_size);
  if (!global_headers->buf) {
    free(global_headers);
    return NULL;
  }

  memcpy(global_headers->buf, &header_buf[0], global_header_buf_size);
  global_headers->sz = global_header_buf_size;
  return global_headers;
}

void enc_bru_swap_ref(AV2_COMMON *const cm) {
  RefScoreData *scores = (RefScoreData *)cm->bru.ref_scores;
  // restrict ref by bru ref_idx
  int replaced_bru_ref_idx = -1;
  const int num_past_refs = cm->ref_frames_info.num_past_refs;
  if (cm->seq_params.enable_bru) {
    if (cm->bru.enabled) {
      if (cm->bru.ref_disp_order >= 0) {
        cm->bru.update_ref_idx = -1;
        cm->bru.explicit_ref_idx = -1;
        for (int i = 0; i < num_past_refs; i++) {
          const int ref_list_disp_order =
              cm->ref_frame_map[cm->remapped_ref_idx[i]]->display_order_hint;
          if (ref_list_disp_order == cm->bru.ref_disp_order) {
            cm->bru.update_ref_idx = i;
            cm->bru.explicit_ref_idx = cm->remapped_ref_idx[i];
            break;
          }
        }
        // happend in encoder only, decoder do not know bru.ref_order yet
        if (cm->bru.update_ref_idx == -1 && scores != NULL) {
          const int max_ranked = AVMMIN(cm->bru.ref_n_ranked, REF_FRAMES);
          for (int i = num_past_refs; i < max_ranked; i++) {
            const int slot = scores[i].index;
            if (slot < 0 || slot >= REF_FRAMES ||
                cm->ref_frame_map[slot] == NULL) {
              continue;
            }
            const int ref_list_disp_order =
                cm->ref_frame_map[slot]->display_order_hint;
            if (ref_list_disp_order == cm->bru.ref_disp_order) {
              replaced_bru_ref_idx = i;
              break;
            }
          }
        }
      }

      // start to swap
      if (replaced_bru_ref_idx >= 0) {
        cm->remapped_ref_idx[cm->ref_frames_info.num_total_refs - 1] =
            scores[replaced_bru_ref_idx].index;
        cm->ref_frames_info
            .ref_frame_distance[cm->ref_frames_info.num_total_refs - 1] =
            scores[replaced_bru_ref_idx].distance;
        RefScoreData tmp_score = scores[cm->ref_frames_info.num_total_refs - 1];
        scores[cm->ref_frames_info.num_total_refs - 1] =
            scores[replaced_bru_ref_idx];
        scores[replaced_bru_ref_idx] = tmp_score;
        cm->bru.update_ref_idx = cm->ref_frames_info.num_total_refs - 1;
        cm->bru.explicit_ref_idx =
            cm->remapped_ref_idx[cm->ref_frames_info.num_total_refs - 1];
        av2_get_past_future_cur_ref_lists(cm, cm->bru.ref_scores);
        assert(cm->bru.explicit_ref_idx >= 0 && cm->bru.update_ref_idx >= 0);
      }
    }

    // Fill any slots that are empty (should only happen for the first 7 frames)
    for (int i = 0; i < INTER_REFS_PER_FRAME; i++) {
      if (cm->remapped_ref_idx[i] == INVALID_IDX) cm->remapped_ref_idx[i] = 0;
    }
  }
}

void enc_bru_swap_stage(AV2_COMP *cpi) {
  AV2_COMMON *cm = &cpi->common;
  if (cm->bru.enabled) {
    if (bru_swap_common(cm) == NULL) {
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "Encoder BRU swap stage error");
    } else {
      // here need to update refresh flag for all the pointer to bru ref
      int refresh_mask = 0;
      for (int idx = 0; idx < cpi->common.seq_params.ref_frames; ++idx) {
        if (cm->ref_frame_map_pairs[idx].disp_order == cm->bru.ref_disp_order) {
          refresh_mask |= (1 << idx);
        }
      }
      cm->current_frame.refresh_frame_flags |= refresh_mask;
      // add additional assignment for the encoder to avoid issues
      for (int plane = 0; plane < CCSO_NUM_COMPONENTS; plane++) {
        if (cm->bru.frame_inactive_flag) {
          cm->ccso_info.reuse_ccso[plane] = 0;
          cm->ccso_info.sb_reuse_ccso[plane] = 0;
          cm->ccso_info.ccso_ref_idx[plane] = UINT8_MAX;
          cm->ccso_info.ccso_enable[plane] = 0;
          cm->cur_frame->ccso_info.reuse_ccso[plane] = 0;
          cm->cur_frame->ccso_info.sb_reuse_ccso[plane] = 0;
          cm->cur_frame->ccso_info.ccso_ref_idx[plane] = UINT8_MAX;
          cm->cur_frame->ccso_info.ccso_enable[plane] = 0;
          continue;
        }
      }
    }
  }
}
