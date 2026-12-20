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
#include <stdbool.h>
#include <time.h>
#include <stdint.h>
#include <stdio.h>

#include "config/avm_config.h"
#include "config/avm_dsp_rtcd.h"
#include "config/avm_scale_rtcd.h"
#include "config/av2_rtcd.h"

#include "avm_dsp/avm_dsp_common.h"
#include "avm_dsp/binary_codes_writer.h"
#include "avm_dsp/psnr.h"
#include "avm_ports/mem.h"
#include "avm_ports/avm_timer.h"
#include "avm_ports/system_state.h"

#if CONFIG_MISMATCH_DEBUG
#include "avm_util/debug_util.h"
#endif  // CONFIG_MISMATCH_DEBUG
#include "av2/common/bru.h"

#include "av2/common/cfl.h"
#include "av2/common/common.h"
#include "av2/common/entropy.h"
#include "av2/common/entropymode.h"
#include "av2/common/idct.h"
#include "av2/common/mv.h"
#include "av2/common/mvref_common.h"
#include "av2/common/pred_common.h"
#include "av2/common/quant_common.h"
#include "av2/common/reconintra.h"
#include "av2/common/seg_common.h"
#include "av2/common/tile_common.h"
#include "av2/common/tip.h"
#include "av2/common/warped_motion.h"

#include "av2/encoder/aq_complexity.h"
#include "av2/encoder/aq_cyclicrefresh.h"
#include "av2/encoder/aq_variance.h"
#include "av2/encoder/global_motion_facade.h"
#include "av2/encoder/lfmt.h"
#include "av2/encoder/encodeframe.h"
#include "av2/encoder/encodeframe_utils.h"
#include "av2/encoder/encodemb.h"
#include "av2/encoder/encodemv.h"
#include "av2/encoder/encodetxb.h"
#include "av2/encoder/tip_memo.h"
#include "av2/encoder/tip_search.h"
#include "av2/encoder/ethread.h"
#include "av2/encoder/extend.h"
#include "av2/encoder/ml.h"
#include "av2/encoder/motion_search_facade.h"
#include "av2/encoder/partition_strategy.h"
#include "av2/encoder/partition_search.h"
#include "av2/encoder/rd.h"
#include "av2/encoder/rdopt.h"
#include "av2/encoder/reconinter_enc.h"
#include "av2/encoder/segmentation.h"
#include "av2/encoder/tokenize.h"
#include "av2/encoder/tpl_model.h"
#include "av2/encoder/var_based_part.h"

void av2_setup_motion_field_with_workers(AV2_COMMON *cm, AVxWorker *workers,
                                         int nthreads);
void av2_generate_hash_pyramid_mt(IntraBCHashInfo *intrabc_hash_info,
                                  const YV12_BUFFER_CONFIG *picture,
                                  int min_alloc_size, int max_sb_size,
                                  AVxWorker *workers, int nthreads);

static void r5_get_lfmt_workers(AV2_COMP *cpi, AVxWorker **workers,
                                int *nthreads) {
  *workers = NULL;
  *nthreads = 0;
  const int lfmt_threads = av2_lfmt_num_workers(cpi);
  if (lfmt_threads > 1) {
    AVxWorker *const pool = av2_lfmt_pool_get(cpi, lfmt_threads);
    if (pool != NULL) {
      *workers = pool;
      *nthreads = lfmt_threads;
    }
  }
}

static int r5_run_lfmt_tasks(AVxWorker *workers, int nthreads,
                             AVxWorkerHook hook, void *ctx) {
  if (workers == NULL || nthreads <= 1) {
    return hook(ctx, (void *)(intptr_t)0);
  }
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 1; i < nthreads; ++i) {
    AVxWorker *const worker = &workers[i - 1];
    worker->hook = hook;
    worker->data1 = ctx;
    worker->data2 = (void *)(intptr_t)i;
    worker->had_error = 0;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  int ok = hook(ctx, (void *)(intptr_t)0);
  for (int i = 1; i < nthreads; ++i) {
    if (!winterface->sync(&workers[i - 1])) ok = 0;
  }
  return ok;
}

typedef struct R5TileSeedCtx {
  TileDataEnc *tile_data;
  const FRAME_CONTEXT *fc;
  int num_tiles;
  int num_workers;
} R5TileSeedCtx;

static int r5_tile_seed_worker(void *data1, void *data2) {
  R5TileSeedCtx *const ctx = (R5TileSeedCtx *)data1;
  const int idx = (int)(intptr_t)data2;
  if (idx >= ctx->num_workers) return 1;
  const int begin = (ctx->num_tiles * idx) / ctx->num_workers;
  const int end = (ctx->num_tiles * (idx + 1)) / ctx->num_workers;
  for (int t = begin; t < end; ++t) {
    ctx->tile_data[t].tctx = *ctx->fc;
  }
  return 1;
}

// Starts the first nthreads auxiliary workers of the shared pool on `hook`
// without waiting for the caller. Returns the number of workers launched.
static int r5_start_aux_workers(AVxWorker *workers, int nthreads,
                                AVxWorkerHook hook, void *ctx) {
  if (workers == NULL || nthreads <= 1) return 0;
  if (nthreads > MAX_NUM_THREADS) nthreads = MAX_NUM_THREADS;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  const int naux = nthreads - 1;
  for (int i = 0; i < naux; ++i) {
    AVxWorker *const worker = &workers[i];
    worker->hook = hook;
    worker->data1 = ctx;
    worker->data2 = (void *)(intptr_t)i;
    worker->had_error = 0;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  return naux;
}

static void r5_join_aux_workers(AVxWorker *workers, int naux) {
  if (workers == NULL || naux <= 0) return;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 0; i < naux; ++i) {
    (void)winterface->sync(&workers[i]);
  }
}

#if CONFIG_TUNE_VMAF
#include "av2/encoder/tune_vmaf.h"
#endif

/*!\cond */
// This is used as a reference when computing the source variance for the
//  purposes of activity masking.
// Eventually this should be replaced by custom no-reference routines,
//  which will be faster.

static const uint16_t AV2_HIGH_VAR_OFFS_8[MAX_SB_SIZE] = {
  128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
  128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
  128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
  128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
  128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
  128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
  128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
  128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
  128, 128, 128, 128, 128, 128, 128, 128
};

static const uint16_t AV2_HIGH_VAR_OFFS_10[MAX_SB_SIZE] = {
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4,
  128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4, 128 * 4
};

static const uint16_t AV2_HIGH_VAR_OFFS_12[MAX_SB_SIZE] = {
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16, 128 * 16,
  128 * 16, 128 * 16
};
/*!\endcond */

unsigned int av2_high_get_sby_perpixel_variance(const AV2_COMP *cpi,
                                                const struct buf_2d *ref,
                                                BLOCK_SIZE bs, int bd) {
  unsigned int var, sse;
  assert(bd == 8 || bd == 10 || bd == 12);
  const int off_index = (bd - 8) >> 1;
  const uint16_t *high_var_offs[3] = { AV2_HIGH_VAR_OFFS_8,
                                       AV2_HIGH_VAR_OFFS_10,
                                       AV2_HIGH_VAR_OFFS_12 };
  var = cpi->fn_ptr[bs].vf(ref->buf, ref->stride, high_var_offs[off_index], 0,
                           &sse);
  return ROUND_POWER_OF_TWO(var, num_pels_log2_lookup[bs]);
}

static unsigned int get_sby_perpixel_diff_variance(const AV2_COMP *const cpi,
                                                   const struct buf_2d *ref,
                                                   int mi_row, int mi_col,
                                                   BLOCK_SIZE bs) {
  unsigned int sse, var;
  uint16_t *last_y;
  const YV12_BUFFER_CONFIG *last = get_ref_frame_yv12_buf(
      &cpi->common, get_closest_pastcur_ref_or_ref0(&cpi->common));

  assert(last != NULL);
  last_y =
      &last->y_buffer[mi_row * MI_SIZE * last->y_stride + mi_col * MI_SIZE];
  var = cpi->fn_ptr[bs].vf(ref->buf, ref->stride, last_y, last->y_stride, &sse);
  return ROUND_POWER_OF_TWO(var, num_pels_log2_lookup[bs]);
}

static BLOCK_SIZE get_rd_var_based_fixed_partition(AV2_COMP *cpi, MACROBLOCK *x,
                                                   int mi_row, int mi_col) {
  unsigned int var = get_sby_perpixel_diff_variance(
      cpi, &x->plane[0].src, mi_row, mi_col, BLOCK_64X64);
  if (var < 8)
    return BLOCK_64X64;
  else if (var < 128)
    return BLOCK_32X32;
  else if (var < 2048)
    return BLOCK_16X16;
  else
    return BLOCK_8X8;
}

static unsigned int get_sb_source_sad(const AV2_COMP *cpi, const MACROBLOCK *x,
                                      int mi_row, int mi_col) {
  if (cpi->last_source == NULL || cpi->source == NULL) return UINT_MAX;
  if (frame_is_intra_only(&cpi->common)) return UINT_MAX;
  if (cpi->last_source->y_width != cpi->source->y_width ||
      cpi->last_source->y_height != cpi->source->y_height)
    return UINT_MAX;

  const BLOCK_SIZE sb_size = cpi->common.seq_params.sb_size;
  const int block_width = mi_size_wide[sb_size];
  const int block_height = mi_size_high[sb_size];
  const uint16_t *src_y = x->plane[AVM_PLANE_Y].src.buf;
  const int src_stride = x->plane[AVM_PLANE_Y].src.stride;
  const int last_src_offset =
      (mi_row * MI_SIZE) * cpi->last_source->y_stride + (mi_col * MI_SIZE);
  const uint16_t *last_src_y = cpi->last_source->y_buffer + last_src_offset;
  const int last_src_stride = cpi->last_source->y_stride;

  if (mi_row + block_height <= cpi->common.mi_params.mi_rows &&
      mi_col + block_width <= cpi->common.mi_params.mi_cols) {
    // Reuse 64x64 source SADs already computed in
    // av2_rc_scene_detection_onepass_rt() when operating on unscaled frames.
    if (cpi->src_sad_blk_64x64 != NULL && cpi->source == cpi->unscaled_source &&
        cpi->last_source == cpi->unscaled_last_source &&
        cpi->oxcf.tune_cfg.tuning != AVM_TUNE_VMAF_NEG_MAX_GAIN &&
        (sb_size == BLOCK_64X64 || sb_size == BLOCK_128X128 ||
         sb_size == BLOCK_256X256)) {
      const int cols64 = cpi->common.width >> 6;
      const int rows64 = cpi->common.height >> 6;
      const int step64 = block_width >> 4;
      const int r0 = mi_row >> 4;
      const int c0 = mi_col >> 4;
      if (cols64 * rows64 == cpi->src_sad_blk_alloc_size && r0 >= 0 &&
          c0 >= 0 && r0 + step64 <= rows64 && c0 + step64 <= cols64) {
        assert((mi_row & 15) == 0 && (mi_col & 15) == 0);
        uint64_t sum = 0;
        for (int r = 0; r < step64; ++r) {
          for (int c = 0; c < step64; ++c) {
            sum += cpi->src_sad_blk_64x64[(r0 + r) * cols64 + (c0 + c)];
          }
        }
        return (unsigned int)sum;
      }
    }
    return cpi->fn_ptr[sb_size].sdf(src_y, src_stride, last_src_y,
                                    last_src_stride);
  }

  // Border superblock: compute SAD over the valid pixels within the frame
  // and normalize to the full superblock area.
  const int sb_pix_w = block_width * MI_SIZE;
  const int sb_pix_h = block_height * MI_SIZE;
  const int valid_w =
      AVMMIN(sb_pix_w, (int)cpi->common.width - mi_col * MI_SIZE);
  const int valid_h =
      AVMMIN(sb_pix_h, (int)cpi->common.height - mi_row * MI_SIZE);
  if (valid_w <= 0 || valid_h <= 0) return UINT_MAX;

  uint64_t sum_sad = 0;
  for (int r = 0; r < valid_h; ++r) {
    const uint16_t *s = src_y + r * src_stride;
    const uint16_t *ls = last_src_y + r * last_src_stride;
    for (int c = 0; c < valid_w; ++c) {
      sum_sad += abs((int)s[c] - (int)ls[c]);
    }
  }

  const uint64_t total_sb_pix = (uint64_t)sb_pix_w * sb_pix_h;
  const uint64_t valid_pix = (uint64_t)valid_w * valid_h;
  uint64_t norm_sad = (sum_sad * total_sb_pix + (valid_pix >> 1)) / valid_pix;
  if (cpi->common.seq_params.bit_depth > 8) {
    norm_sad >>= (cpi->common.seq_params.bit_depth - 8);
  }
  return (unsigned int)norm_sad;
}

static SOURCE_SAD get_source_sad_level(unsigned int sb_source_sad,
                                       BLOCK_SIZE sb_size) {
  if (sb_source_sad == UINT_MAX) return kMedSad;
  if (sb_source_sad == 0) return kZeroSad;

  const int num_64x64 = (sb_size == BLOCK_256X256)   ? 16
                        : (sb_size == BLOCK_128X128) ? 4
                                                     : 1;
  const unsigned int avg_64x64_sad =
      (sb_source_sad + (num_64x64 >> 1)) / num_64x64;

  if (avg_64x64_sad < 5000) return kVeryLowSad;
  if (avg_64x64_sad < 20000) return kLowSad;
  if (avg_64x64_sad > 50000) return kHighSad;
  return kMedSad;
}

void av2_setup_src_planes(MACROBLOCK *x, const YV12_BUFFER_CONFIG *src,
                          int mi_row, int mi_col, const int num_planes,
                          const CHROMA_REF_INFO *chroma_ref_info) {
  // Set current frame pointer.
  x->e_mbd.cur_buf = src;

  // We use AVMMIN(num_planes, MAX_MB_PLANE) instead of num_planes to quiet
  // the static analysis warnings.
  for (int i = 0; i < AVMMIN(num_planes, MAX_MB_PLANE); i++) {
    const int is_uv = i > 0;
    setup_pred_plane(&x->plane[i].src, src->buffers[i], src->crop_widths[is_uv],
                     src->crop_heights[is_uv], src->crop_widths[is_uv],
                     src->crop_heights[is_uv], src->strides[is_uv], mi_row,
                     mi_col, NULL, x->e_mbd.plane[i].subsampling_x,
                     x->e_mbd.plane[i].subsampling_y, chroma_ref_info);
  }
}

#define R5_DQ_CACHE_SLOTS 4
typedef struct R5DeltaQCache {
  const AV2_COMP *cpi;
  int sb_cols;
  int sb_rows;
  int mib_size_log2;
  int active;
  int8_t *levels;
} R5DeltaQCache;

static R5DeltaQCache r5_delta_q_caches[R5_DQ_CACHE_SLOTS];

typedef struct R5DeltaQEnergyCtx {
  const AV2_COMP *cpi;
  const YV12_BUFFER_CONFIG *source;
  BLOCK_SIZE sb_size;
  int sb_cols;
  int sb_rows;
  int mib_size_log2;
  int num_workers;
  int8_t *levels;
} R5DeltaQEnergyCtx;

static int r5_delta_q_energy_worker(void *data1, void *data2) {
  R5DeltaQEnergyCtx *const ctx = (R5DeltaQEnergyCtx *)data1;
  const int idx = (int)(intptr_t)data2;
  if (idx >= ctx->num_workers) return 1;
  struct macroblock_plane *const plane =
      (struct macroblock_plane *)avm_calloc(1, sizeof(*plane));
  if (plane == NULL) return 0;
  MACROBLOCK *const tmp = (MACROBLOCK *)plane;
  const uint16_t *const src0 = ctx->source->buffers[0];
  const int stride = ctx->source->strides[0];
  const int row_begin = (ctx->sb_rows * idx) / ctx->num_workers;
  const int row_end = (ctx->sb_rows * (idx + 1)) / ctx->num_workers;
  for (int r = row_begin; r < row_end; ++r) {
    const int mi_row = r << ctx->mib_size_log2;
    const uint16_t *const row_base =
        src0 + (size_t)(mi_row * MI_SIZE) * (size_t)stride;
    int8_t *const level_row =
        ctx->levels + (size_t)r * (size_t)ctx->sb_cols;
    for (int c = 0; c < ctx->sb_cols; ++c) {
      const int mi_col = c << ctx->mib_size_log2;
      tmp->plane[0].src.buf = (uint16_t *)(row_base + mi_col * MI_SIZE);
      tmp->plane[0].src.stride = stride;
      const int level =
          av2_block_wavelet_energy_level(ctx->cpi, tmp, ctx->sb_size);
      level_row[c] = (int8_t)level;
    }
  }
  avm_free(plane);
  return 1;
}

static void r5_release_delta_q_cache(const AV2_COMP *cpi) {
  for (int i = 0; i < R5_DQ_CACHE_SLOTS; ++i) {
    if (r5_delta_q_caches[i].active && r5_delta_q_caches[i].cpi == cpi) {
      avm_free(r5_delta_q_caches[i].levels);
      memset(&r5_delta_q_caches[i], 0, sizeof(r5_delta_q_caches[i]));
    }
  }
}

static int r5_lookup_delta_q_energy(const AV2_COMP *cpi, int mi_row,
                                    int mi_col, int *level) {
  for (int i = 0; i < R5_DQ_CACHE_SLOTS; ++i) {
    const R5DeltaQCache *const cache = &r5_delta_q_caches[i];
    if (!cache->active || cache->cpi != cpi) continue;
    const int sb_row = mi_row >> cache->mib_size_log2;
    const int sb_col = mi_col >> cache->mib_size_log2;
    if (sb_row < 0 || sb_row >= cache->sb_rows || sb_col < 0 ||
        sb_col >= cache->sb_cols) {
      return 0;
    }
    *level = (int)cache->levels[(size_t)sb_row * (size_t)cache->sb_cols +
                                (size_t)sb_col];
    return 1;
  }
  return 0;
}

static void r5_prepare_delta_q_cache(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  if (cpi->oxcf.q_cfg.deltaq_mode != DELTA_Q_PERCEPTUAL) return;
  if (DELTA_Q_PERCEPTUAL_MODULATION != 1) return;
  if (!cm->delta_q_info.delta_q_present_flag) return;
  if (cm->mi_params.mi_rows <= 0 || cm->mi_params.mi_cols <= 0) return;
  if (cm->mib_size <= 0) return;
  r5_release_delta_q_cache(cpi);
  const int sb_cols =
      (cm->mi_params.mi_cols + cm->mib_size - 1) / cm->mib_size;
  const int sb_rows =
      (cm->mi_params.mi_rows + cm->mib_size - 1) / cm->mib_size;
  if (sb_cols <= 0 || sb_rows <= 0) return;
  int8_t *const levels =
      (int8_t *)avm_malloc((size_t)sb_cols * (size_t)sb_rows * sizeof(int8_t));
  if (levels == NULL) return;
  R5DeltaQEnergyCtx ctx;
  ctx.cpi = cpi;
  ctx.source = cpi->source;
  ctx.sb_size = cm->sb_size;
  ctx.sb_cols = sb_cols;
  ctx.sb_rows = sb_rows;
  ctx.mib_size_log2 = cm->mib_size_log2;
  ctx.levels = levels;
  AVxWorker *workers = NULL;
  int nthreads = 0;
  r5_get_lfmt_workers(cpi, &workers, &nthreads);
  int ok = 0;
  if (workers != NULL && nthreads > 1) {
    int num_workers = nthreads < sb_rows ? nthreads : sb_rows;
    if (num_workers > MAX_NUM_THREADS) num_workers = MAX_NUM_THREADS;
    ctx.num_workers = num_workers;
    ok = r5_run_lfmt_tasks(workers, num_workers, r5_delta_q_energy_worker,
                           &ctx);
  } else {
    ctx.num_workers = 1;
    ok = r5_delta_q_energy_worker(&ctx, (void *)(intptr_t)0);
  }
  if (!ok) {
    avm_free(levels);
    return;
  }
  int slot = -1;
  for (int i = 0; i < R5_DQ_CACHE_SLOTS; ++i) {
    if (!r5_delta_q_caches[i].active) {
      slot = i;
      break;
    }
  }
  if (slot < 0) {
    avm_free(r5_delta_q_caches[0].levels);
    memset(&r5_delta_q_caches[0], 0, sizeof(r5_delta_q_caches[0]));
    slot = 0;
  }
  R5DeltaQCache *const cache = &r5_delta_q_caches[slot];
  cache->cpi = cpi;
  cache->sb_cols = sb_cols;
  cache->sb_rows = sb_rows;
  cache->mib_size_log2 = cm->mib_size_log2;
  cache->levels = levels;
  cache->active = 1;
}

/*!\brief Assigns different quantization parameters to each super
 * block based on its TPL weight.
 *
 * \ingroup tpl_modelling
 *
 * \param[in]     cpi         Top level encoder instance structure
 * \param[in,out] td          Thread data structure
 * \param[in,out] x           Macro block level data for this block.
 * \param[in]     tile_info   Tile infromation / identification
 * \param[in]     mi_row      Block row (in "MI_SIZE" units) index
 * \param[in]     mi_col      Block column (in "MI_SIZE" units) index
 * \param[out]    num_planes  Number of image planes (e.g. Y,U,V)
 *
 * No return value but updates macroblock and thread data relating
 * to the q / q delta to be used.
 */
static AVM_INLINE void setup_delta_q(AV2_COMP *const cpi, ThreadData *td,
                                     MACROBLOCK *const x,
                                     const TileInfo *const tile_info,
                                     int mi_row, int mi_col, int num_planes) {
  AV2_COMMON *const cm = &cpi->common;
  const DeltaQInfo *const delta_q_info = &cm->delta_q_info;
  assert(delta_q_info->delta_q_present_flag);

  const BLOCK_SIZE sb_size = cm->sb_size;
  // Delta-q modulation based on variance
  av2_setup_src_planes(x, cpi->source, mi_row, mi_col, num_planes, NULL);

  int current_qindex = cm->quant_params.base_qindex;
  if (cpi->oxcf.q_cfg.deltaq_mode == DELTA_Q_PERCEPTUAL) {
    if (DELTA_Q_PERCEPTUAL_MODULATION == 1) {
      int block_wavelet_energy_level;
      if (!r5_lookup_delta_q_energy(cpi, mi_row, mi_col,
                                   &block_wavelet_energy_level)) {
        block_wavelet_energy_level =
            av2_block_wavelet_energy_level(cpi, x, sb_size);
      }
      x->sb_energy_level = block_wavelet_energy_level;
      current_qindex = av2_compute_q_from_energy_level_deltaq_mode(
          cpi, block_wavelet_energy_level);
    } else {
      const int block_var_level = av2_log_block_var(cpi, x, sb_size
#if CONFIG_MIXED_LOSSLESS_ENCODE
                                                    ,
                                                    mi_row, mi_col
#endif  // CONFIG_MIXED_LOSSLESS_ENCODE
      );
      x->sb_energy_level = block_var_level;
      current_qindex =
          av2_compute_q_from_energy_level_deltaq_mode(cpi, block_var_level);
    }
  } else if (cpi->oxcf.q_cfg.deltaq_mode == DELTA_Q_OBJECTIVE &&
             cpi->oxcf.algo_cfg.enable_tpl_model) {
    // Setup deltaq based on tpl stats
    current_qindex =
        av2_get_q_for_deltaq_objective(cpi, x, sb_size, mi_row, mi_col);
  }

  const int delta_q_res = delta_q_info->delta_q_res;
  // Right now aq only works with tpl model. So if tpl is disabled, we set the
  // current_qindex to base_qindex.
  if (cpi->oxcf.algo_cfg.enable_tpl_model &&
      cpi->oxcf.q_cfg.deltaq_mode != NO_DELTA_Q) {
    current_qindex = clamp(
        current_qindex, delta_q_res,
        MAXQ_FOR_GIVEN_BIT_DEPTH(cm->seq_params.bit_depth) + 1 - delta_q_res);
  } else {
    current_qindex = cm->quant_params.base_qindex;
  }

  MACROBLOCKD *const xd = &x->e_mbd;
  const int sign_deltaq_index =
      current_qindex - xd->current_base_qindex >= 0 ? 1 : -1;
  const int deltaq_deadzone = delta_q_res / 4;
  const int qmask = ~(delta_q_res - 1);
  int abs_deltaq_index = abs(current_qindex - xd->current_base_qindex);
  abs_deltaq_index = (abs_deltaq_index + deltaq_deadzone) & qmask;
  current_qindex =
      xd->current_base_qindex + sign_deltaq_index * abs_deltaq_index;
  current_qindex = AVMMAX(current_qindex, MINQ + 1);
  assert(current_qindex > 0);

  x->delta_qindex = current_qindex - cm->quant_params.base_qindex;
  av2_set_offsets(cpi, tile_info, x, mi_row, mi_col, sb_size, NULL);
  xd->mi[0]->current_qindex = current_qindex;
  av2_init_plane_quantizers(cpi, x, xd->mi[0]->segment_id);

  // keep track of any non-zero delta-q used
  td->deltaq_used |= (x->delta_qindex != 0);
}

typedef struct R5TplMaskSlot {
  const AV2_COMP *cpi;
  int mi_row;
  int mi_col;
  int valid;
  uint8_t mask[REF_FRAMES];
} R5TplMaskSlot;

static _Thread_local R5TplMaskSlot r5_tpl_mask_slots[2];

static void r5_compute_tpl_keep_ref_mask(const AV2_COMP *cpi, int mi_row,
                                         int mi_col, uint8_t *out) {
  const AV2_COMMON *const cm = &cpi->common;
  const GF_GROUP *const gf_group = &cpi->gf_group;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int frame_idx = cpi->gf_group.index;
  TplParams *const tpl_data = &cpi->tpl_data;
  TplDepFrame *tpl_frame = &tpl_data->tpl_frame[frame_idx];
  const uint8_t block_mis_log2 = tpl_data->tpl_stats_block_mis_log2;

  memset(out, 0, REF_FRAMES);

  if (tpl_frame->is_valid == 0) return;
  if (!is_frame_tpl_eligible(gf_group, gf_group->index)) return;
  if (frame_idx >= MAX_TPL_FRAME_IDX) return;
  if (cpi->oxcf.q_cfg.aq_mode != NO_AQ) return;

  const int is_overlay =
      cpi->gf_group.update_type[frame_idx] == OVERLAY_UPDATE ||
      cpi->gf_group.update_type[frame_idx] == KFFLT_OVERLAY_UPDATE;
  if (is_overlay) {
    memset(out, 1, REF_FRAMES);
    return;
  }

  const TplDepStats *const tpl_stats = tpl_frame->tpl_stats_ptr;
  const int tpl_stride = tpl_frame->stride;
  int64_t inter_cost[INTER_REFS_PER_FRAME] = { 0 };
  const int step = 1 << block_mis_log2;
  const BLOCK_SIZE sb_size = cm->sb_size;

  const int mi_row_end =
      AVMMIN(mi_size_high[sb_size] + mi_row, mi_params->mi_rows);
  const int mi_cols_sr = av2_pixels_to_mi(cm->width);
  const int mi_col_sr = mi_col;
  const int mi_col_end_sr = AVMMIN(mi_col + mi_size_wide[sb_size], mi_cols_sr);
  const int row_step = step;
  const int col_step_sr = step;
  for (int row = mi_row; row < mi_row_end; row += row_step) {
    for (int col = mi_col_sr; col < mi_col_end_sr; col += col_step_sr) {
      const TplDepStats *this_stats =
          &tpl_stats[av2_tpl_ptr_pos(row, col, tpl_stride, block_mis_log2)];
      int64_t tpl_pred_error[INTER_REFS_PER_FRAME] = { 0 };
      // Find the winner ref frame idx for the current block
      int64_t best_inter_cost = this_stats->pred_error[0];
      int best_rf_idx = 0;
      for (int idx = 1; idx < INTER_REFS_PER_FRAME; ++idx) {
        if ((this_stats->pred_error[idx] < best_inter_cost) &&
            (this_stats->pred_error[idx] != 0)) {
          best_inter_cost = this_stats->pred_error[idx];
          best_rf_idx = idx;
        }
      }
      // tpl_pred_error is the pred_error reduction of best_ref w.r.t.
      // rank 0 frame.
      tpl_pred_error[best_rf_idx] =
          this_stats->pred_error[best_rf_idx] - this_stats->pred_error[0];

      for (int rf_idx = 1; rf_idx < INTER_REFS_PER_FRAME; ++rf_idx)
        inter_cost[rf_idx] += tpl_pred_error[rf_idx];
    }
  }

  int rank_index[INTER_REFS_PER_FRAME - 1];
  for (int idx = 0; idx < INTER_REFS_PER_FRAME - 1; ++idx) {
    rank_index[idx] = idx + 1;
    for (int i = idx; i > 0; --i) {
      if (inter_cost[rank_index[i - 1]] > inter_cost[rank_index[i]]) {
        const int tmp = rank_index[i - 1];
        rank_index[i - 1] = rank_index[i];
        rank_index[i] = tmp;
      }
    }
  }

  out[INTRA_FRAME_INDEX] = 1;
  out[0] = 1;

  int cutoff_ref = 0;
  for (int idx = 0; idx < INTER_REFS_PER_FRAME - 1; ++idx) {
    out[rank_index[idx]] = 1;
    if (idx > 2) {
      if (!cutoff_ref) {
        // If the predictive coding gains are smaller than the previous more
        // relevant frame over certain amount, discard this frame and all the
        // frames afterwards.
        if (llabs(inter_cost[rank_index[idx]]) <
                llabs(inter_cost[rank_index[idx - 1]]) / 8 ||
            inter_cost[rank_index[idx]] == 0)
          cutoff_ref = 1;
      }

      if (cutoff_ref) out[rank_index[idx]] = 0;
    }
  }
}

static void r5_prepare_tpl_keep_ref_mask(const AV2_COMP *cpi, int mi_row,
                                         int mi_col, int slot_idx) {
  R5TplMaskSlot *const slot = &r5_tpl_mask_slots[slot_idx & 1];
  slot->cpi = cpi;
  slot->mi_row = mi_row;
  slot->mi_col = mi_col;
  r5_compute_tpl_keep_ref_mask(cpi, mi_row, mi_col, slot->mask);
  slot->valid = 1;
}

static void r5_clear_tpl_mask_slots(void) {
  for (int i = 0; i < 2; ++i) r5_tpl_mask_slots[i].valid = 0;
}

static void init_ref_frame_space(AV2_COMP *cpi, ThreadData *td, int mi_row,
                                 int mi_col) {
  MACROBLOCK *const x = &td->mb;
  for (int i = 0; i < 2; ++i) {
    const R5TplMaskSlot *const slot = &r5_tpl_mask_slots[i];
    if (slot->valid && slot->cpi == cpi && slot->mi_row == mi_row &&
        slot->mi_col == mi_col) {
      memcpy(x->tpl_keep_ref_frame, slot->mask, REF_FRAMES);
      return;
    }
  }
  r5_compute_tpl_keep_ref_mask(cpi, mi_row, mi_col, x->tpl_keep_ref_frame);
}

static AVM_INLINE void adjust_rdmult_tpl_model(AV2_COMP *cpi, MACROBLOCK *x,
                                               int mi_row, int mi_col) {
  const BLOCK_SIZE sb_size = cpi->common.sb_size;
  const int orig_rdmult = cpi->rd.RDMULT;

  assert(IMPLIES(cpi->gf_group.size > 0,
                 cpi->gf_group.index < cpi->gf_group.size));
  const int gf_group_index = cpi->gf_group.index;
  if (cpi->oxcf.algo_cfg.enable_tpl_model && cpi->oxcf.q_cfg.aq_mode == NO_AQ &&
      cpi->oxcf.q_cfg.deltaq_mode == NO_DELTA_Q && gf_group_index > 0 &&
      (cpi->gf_group.update_type[gf_group_index] == ARF_UPDATE ||
       cpi->gf_group.update_type[gf_group_index] == KFFLT_UPDATE)) {
    const int dr =
        av2_get_rdmult_delta(cpi, sb_size, mi_row, mi_col, orig_rdmult);
    x->rdmult = dr;
    av2_set_error_per_bit(&x->mv_costs, dr);
  }
}

#define AVG_CDF_WEIGHT_LEFT 3
#define AVG_CDF_WEIGHT_TOP_RIGHT 1

static void fill_sms_buf(SimpleMotionDataBufs *data_buf,
                         SIMPLE_MOTION_DATA_TREE *sms_node, int mi_row,
                         int mi_col, BLOCK_SIZE bsize, BLOCK_SIZE sb_size,
                         int8_t sdp_flag) {
  SimpleMotionData *sms_data = av2_get_sms_data_entry(data_buf, mi_row, mi_col,
                                                      bsize, sb_size, sdp_flag);
  sms_data->old_sms = sms_node;

  // SMS Data is only checked on blocks of size 8x8 or larger by current speed
  // features, therefore only blocks of size 16x16 or up need to be split here.
  if (bsize >= BLOCK_16X16 && bsize != BLOCK_INVALID) {
    const BLOCK_SIZE subsize = get_partition_subsize(bsize, PARTITION_SPLIT);
    for (int r_idx = 0; r_idx < SUB_PARTITIONS_SPLIT; r_idx++) {
      assert(bsize < BLOCK_SIZES_ALL);
      const int w_mi = mi_size_wide[bsize];
      const int h_mi = mi_size_high[bsize];
      const int sub_mi_col = mi_col + (r_idx & 1) * w_mi / 2;
      const int sub_mi_row = mi_row + (r_idx >> 1) * h_mi / 2;
      SIMPLE_MOTION_DATA_TREE *sub_tree = sms_node->split[r_idx];

      fill_sms_buf(data_buf, sub_tree, sub_mi_row, sub_mi_col, subsize, sb_size,
                   sdp_flag);
    }
  }
}

// This function initializes the stats for encode_rd_sb.
//
// preserve_sms_cache is set for the wet pass of a fast two-pass superblock, to
// keep the dry pass's simple-motion-search results. See
// av2_reset_sms_cross_pass_state().
static INLINE void init_encode_rd_sb(AV2_COMP *cpi, ThreadData *td,
                                     const TileDataEnc *tile_data,
                                     SIMPLE_MOTION_DATA_TREE *sms_root,
                                     RD_STATS *rd_cost, int mi_row, int mi_col,
                                     int gather_tpl_data,
                                     int preserve_sms_cache) {
  const AV2_COMMON *cm = &cpi->common;
  const TileInfo *tile_info = &tile_data->tile_info;
  MACROBLOCK *x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  SB_INFO *sbi = xd->sbi;

  const SPEED_FEATURES *sf = &cpi->sf;
  // Tree-level valid flags gate the motion search, so they must reset with the
  // buffers whenever any SMS pruning feature is active on this frame.
  if (av2_use_simple_motion_search(cpi) && !preserve_sms_cache) {
    init_simple_motion_search_mvs(sms_root);
  }
  (void)sbi;
  init_ref_frame_space(cpi, td, mi_row, mi_col);
  x->sb_energy_level = 0;
  if (gather_tpl_data) {
    if (cm->delta_q_info.delta_q_present_flag && xd->tree_type != CHROMA_PART) {
      const int num_planes = av2_num_planes(cm);
      const BLOCK_SIZE sb_size = cm->sb_size;
      setup_delta_q(cpi, td, x, tile_info, mi_row, mi_col, num_planes);
      av2_tpl_rdmult_setup_sb(cpi, x, sb_size, mi_row, mi_col);
    }
    if (cpi->oxcf.algo_cfg.enable_tpl_model) {
      adjust_rdmult_tpl_model(cpi, x, mi_row, mi_col);
    }
  }

  // Reset hash state for transform/mode rd hash information
  reset_hash_records(&x->txfm_search_info);
  if (!sf->rt_sf.use_nonrd_pickmode) {
    av2_zero(x->picked_ref_frames_mask);
  }
  av2_invalid_rd_stats(rd_cost);
  if (sf->part_sf.partition_search_type != VAR_BASED_PARTITION &&
      sf->part_sf.partition_search_type != FIXED_PARTITION) {
    SimpleMotionDataBufs *data_bufs = x->sms_bufs;
    // Full reset also separates one superblock from the next, so narrow rather
    // than drop when carrying state across passes.
    if (preserve_sms_cache) {
      av2_reset_sms_cross_pass_state(data_bufs);
    } else {
      av2_init_sms_data_bufs(data_bufs);
    }

    // The wet pass of the fast two-pass search keeps every old_sms pointer from
    // the dry pass, so there is nothing to refill.
    // Inter frames only read the INTRA_REGION ones when inter SDP is searched,
    // so fill each region only when it can actually be read.
    if (!preserve_sms_cache) {
      if (frame_is_intra_only(cm) || cm->seq_params.enable_extended_sdp) {
        fill_sms_buf(data_bufs, sms_root, mi_row, mi_col, cm->sb_size,
                     cm->sb_size, INTRA_REGION);
      }
      if (!frame_is_intra_only(cm)) {
        fill_sms_buf(data_bufs, sms_root, mi_row, mi_col, cm->sb_size,
                     cm->sb_size, MIXED_INTER_INTRA_REGION);
      }
    }
  }
  if (x->e_mbd.tree_type == CHROMA_PART) {
    assert(is_bsize_square(x->sb_enc.min_partition_size));
    x->sb_enc.min_partition_size =
        AVMMAX(x->sb_enc.min_partition_size, BLOCK_8X8);
  }
}

/*!\brief Parameters for \ref perform_one_partition_pass to support multiple sb
 * passes.
 * \ingroup partition_search
 * */
typedef struct SbMultiPassParams {
  /*!\brief The reference partition tree template. */
  const PARTITION_TREE *template_tree;
} SbMultiPassParams;

/*!\brief Perform one pass of partition search.
 *
 * \ingroup partition_search
 * This is a helper function used to handle some SDP related logics.
 */
static AVM_INLINE void perform_one_partition_pass(
    AV2_COMP *cpi, ThreadData *td, TileDataEnc *tile_data, TokenExtra **tp,
    TokenExtra **tp_chroma, const int mi_row, const int mi_col,
    const SB_MULTI_PASS_MODE multi_pass_mode,
    const SbMultiPassParams *multi_pass_params, const int preserve_sms_cache) {
  const AV2_COMMON *const cm = &cpi->common;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  SuperBlockEnc *sb_enc = &x->sb_enc;
  SIMPLE_MOTION_DATA_TREE *const sms_root = td->sms_root;
  const BLOCK_SIZE sb_size = cm->sb_size;
  const int ss_x = cm->seq_params.subsampling_x;
  const int ss_y = cm->seq_params.subsampling_y;
  RD_STATS dummy_rdc;
  av2_invalid_rd_stats(&dummy_rdc);
  const int intra_sdp_enabled = is_sdp_enabled_in_keyframe(cm);
  const int total_loop_num = intra_sdp_enabled ? 2 : 1;
  // During the dry pass, skip the key-frame chroma SDP pass (CHROMA_PART);
  // chroma partitioning depends on the final wet-pass luma partition tree.
  const int pass_loop_num =
      (multi_pass_mode == SB_DRY_PASS) ? 1 : total_loop_num;
  x->is_whole_sb = mi_row + mi_size_high[sb_size] <= cm->mi_params.mi_rows &&
                   mi_col + mi_size_wide[sb_size] <= cm->mi_params.mi_cols;
  if (td->pmc_arena == NULL) td->pmc_arena = av2_pmc_arena_create();
  PmcArena *const saved_arena = av2_pmc_arena_deactivate();
  if (td->pmc_arena != NULL) {
    av2_pmc_arena_reset(td->pmc_arena);
    av2_pmc_arena_activate(td->pmc_arena);
  }
  for (int loop_idx = 0; loop_idx < pass_loop_num; loop_idx++) {
    const BLOCK_SIZE min_partition_size = sb_enc->min_partition_size;
    xd->tree_type =
        (total_loop_num == 1 ? SHARED_PART
                             : (loop_idx == 0 ? LUMA_PART : CHROMA_PART));
    init_encode_rd_sb(cpi, td, tile_data, sms_root, &dummy_rdc, mi_row, mi_col,
                      1, preserve_sms_cache);
    PC_TREE *const pc_root =
        av2_alloc_pc_tree_node(xd->tree_type, mi_row, mi_col, cm->sb_size,
                               sb_size, NULL, PARTITION_NONE, 0, 1, ss_x, ss_y);
    if (!frame_is_intra_only(cm)) {
      pc_root->region_type = MIXED_INTER_INTRA_REGION;
    } else {
      pc_root->region_type = INTRA_REGION;
    }

    av2_set_two_pass_flags(cpi, x, multi_pass_mode, NULL);
    // Only the luma/shared pass (loop_idx == 0) uses the dry-pass template
    // tree; the chroma SDP pass (loop_idx == 1) uses ptree_luma instead.
    const PARTITION_TREE *template_tree = (loop_idx == 0 && multi_pass_params)
                                              ? multi_pass_params->template_tree
                                              : NULL;
#if CONFIG_ML_PART_SPLIT
    int force_prune_flags[3] = { 0, 0, 0 };
#endif  // CONFIG_ML_PART_SPLIT
    av2_rd_pick_partition(
        cpi, td, tile_data,
        (intra_sdp_enabled && xd->tree_type == CHROMA_PART) ? tp_chroma : tp,
        mi_row, mi_col, sb_size, PARTITION_NONE, &dummy_rdc, dummy_rdc, pc_root,
        xd->tree_type == CHROMA_PART ? xd->sbi->ptree_root[0] : NULL,
        template_tree, INT_MAX, sms_root, NULL, multi_pass_mode
#if CONFIG_ML_PART_SPLIT
        ,
        force_prune_flags
#endif  // CONFIG_ML_PART_SPLIT
    );
    sb_enc->min_partition_size = min_partition_size;
  }
  av2_pmc_arena_deactivate();
  av2_pmc_arena_activate(saved_arena);

  xd->tree_type = SHARED_PART;
  x->is_whole_sb = 0;
}

static AVM_INLINE void perform_two_pass_partition_search(
    AV2_COMP *cpi, ThreadData *td, TileDataEnc *tile_data, TokenExtra **tp,
    TokenExtra **tp_chroma, const int mi_row, const int mi_col,
    bool fast_two_pass);

/*!
 * \brief A helper struct that stores the FRAME_CONTEXT and TxCache.
 */
typedef struct {
  /*!\brief Tile entropy context backup. */
  FRAME_CONTEXT tctx;
  /*!\brief Transform search result cache backup. */
  TxCache tx_cache;
} BackupCtx;

/*!\brief Perform partition search twice (for unit testing only).
 *
 * \ingroup partition_search
 * This function is mostly used to unit tests to make sure that
 * SB_FIRST_PASS_STATS caches the correct statistics to recode the superblock.
 *
 * The superblock is searched once, its state is restored, and then it is
 * searched again; only the second search is kept. Both searches must be the
 * same search that encode_rd_sb() would do without the unit test, so that the
 * result can be compared bit-exactly against a normal encode: that is the
 * two-pass partition search when use_two_pass_search is set, or a single
 * partition pass otherwise.
 */
static AVM_INLINE void perform_two_partition_passes(
    AV2_COMP *cpi, ThreadData *td, TileDataEnc *tile_data, TokenExtra **tp,
    TokenExtra **tp_chroma, const int mi_row, const int mi_col,
    bool use_two_pass_search, bool fast_two_pass) {
  SIMPLE_MOTION_DATA_TREE *const sms_root = td->sms_root;
  AV2_COMMON *const cm = &cpi->common;
  const BLOCK_SIZE sb_size = cm->sb_size;

  // First pass
  SB_FIRST_PASS_STATS sb_fp_stats;
  av2_backup_sb_state(&sb_fp_stats, cpi, td, tile_data, mi_row, mi_col);
  REF_MV_BANK stored_mv_bank = td->mb.e_mbd.ref_mv_bank;
  WARP_PARAM_BANK stored_warp_bank = td->mb.e_mbd.warp_param_bank;

  BackupCtx *backup_ctx = NULL;
  CHECK_MEM_ERROR(cm, backup_ctx, avm_malloc(sizeof(*backup_ctx)));
  backup_ctx->tctx = tile_data->tctx;
  TokenExtra *const stored_tp = *tp;
  TokenExtra *const stored_tp_chroma = *tp_chroma;
  const int stored_palette_pixels = td->mb.palette_pixels;
  const int stored_intrabc_used = td->intrabc_used;
  const int stored_deltaq_used = td->deltaq_used;
  const int stored_base_qindex = td->mb.e_mbd.current_base_qindex;
  // The transform search result cache is updated by the first pass too, which
  // would then narrow the search of the second pass. It is too large for
  // SB_FIRST_PASS_STATS, so back it up separately here (unit test only).
  TxCache *const tx_cache = td->mb.txfm_search_info.tx_result_cache;
  if (cpi->sf.tx_sf.use_tx_result_cache) {
    assert(tx_cache != NULL);
    memcpy(&backup_ctx->tx_cache, tx_cache, sizeof(backup_ctx->tx_cache));
  }
  if (use_two_pass_search) {
    perform_two_pass_partition_search(cpi, td, tile_data, tp, tp_chroma, mi_row,
                                      mi_col, fast_two_pass);
  } else {
    perform_one_partition_pass(cpi, td, tile_data, tp, tp_chroma, mi_row,
                               mi_col, SB_DRY_PASS, NULL, 0);
  }

  // Second pass -- clean re-run (this helper proves SB_FIRST_PASS_STATS can
  // reproduce a superblock).
  RD_STATS dummy_rdc;
  init_encode_rd_sb(cpi, td, tile_data, sms_root, &dummy_rdc, mi_row, mi_col, 0,
                    0);
  av2_reset_mbmi(&cm->mi_params, sb_size, mi_row, mi_col);
  av2_reset_simple_motion_tree_partition(sms_root, sb_size);

  av2_restore_sb_state(&sb_fp_stats, cpi, td, tile_data, mi_row, mi_col);
  td->mb.e_mbd.ref_mv_bank = stored_mv_bank;
  td->mb.e_mbd.warp_param_bank = stored_warp_bank;
  tile_data->tctx = backup_ctx->tctx;
  *tp = stored_tp;
  *tp_chroma = stored_tp_chroma;
  td->mb.palette_pixels = stored_palette_pixels;
  td->intrabc_used = stored_intrabc_used;
  td->deltaq_used = stored_deltaq_used;
  td->mb.e_mbd.current_base_qindex = stored_base_qindex;
  if (cpi->sf.tx_sf.use_tx_result_cache) {
    memcpy(tx_cache, &backup_ctx->tx_cache, sizeof(*tx_cache));
  }
  avm_free(backup_ctx);
  if (use_two_pass_search) {
    perform_two_pass_partition_search(cpi, td, tile_data, tp, tp_chroma, mi_row,
                                      mi_col, fast_two_pass);
  } else {
    perform_one_partition_pass(cpi, td, tile_data, tp, tp_chroma, mi_row,
                               mi_col, SB_WET_PASS, NULL, 0);
  }
}

// Whether the dry pass coded this unsplit node as one inter block of the same
// size with no residual (or skip mode).
static AVM_INLINE int is_dry_pass_skip_none(const AV2_COMMON *cm,
                                            const PARTITION_TREE *part_tree,
                                            int min_side_px) {
  const BLOCK_SIZE bsize = part_tree->bsize;
  if (AVMMAX(block_size_wide[bsize], block_size_high[bsize]) < min_side_px) {
    return 0;
  }
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  if (part_tree->mi_row >= mi_params->mi_rows ||
      part_tree->mi_col >= mi_params->mi_cols) {
    return 0;
  }
  const MB_MODE_INFO *const mbmi = mi_params->mi_grid_base[get_mi_grid_idx(
      mi_params, part_tree->mi_row, part_tree->mi_col)];
  if (!mbmi || mbmi->sb_type[PLANE_TYPE_Y] != bsize) return 0;
  if (!is_inter_ref_frame(mbmi->ref_frame[0])) return 0;
  return mbmi->skip_txfm[PLANE_TYPE_Y] || mbmi->skip_mode;
}

/*!\brief Mark the small nodes of the dry-pass tree as "search again".
 *
 * \ingroup partition_search
 *
 * Clears the shape of every node smaller than min_bsize so the wet pass is
 * free to choose its own. If resplit_max_side_px > 0, also clears unsplit
 * blocks up to that pixel size; 0 disables the re-split step.
 *
 * If keep_skip_cm is non-NULL, unsplit blocks of at least
 * keep_skip_min_side_px pixels that the dry pass coded as inter blocks with
 * no residual (or skip mode) of the same size are left as is, so the wet pass
 * does not re-search them. The dry-pass mi grid must still be populated.
 */
static AVM_INLINE void set_min_none_to_invalid(PARTITION_TREE *part_tree,
                                               BLOCK_SIZE min_bsize,
                                               int resplit_max_side_px,
                                               const AV2_COMMON *keep_skip_cm,
                                               int keep_skip_min_side_px) {
  if (!part_tree) return;
  const BLOCK_SIZE bsize = part_tree->bsize;
  const PARTITION_TYPE part_type = part_tree->partition;
  if (!is_bsize_geq(bsize, min_bsize)) {
    part_tree->partition = PARTITION_INVALID;
    for (int idx = 0; idx < 4; idx++) {
      av2_free_ptree_recursive(part_tree->sub_tree[idx]);
      part_tree->sub_tree[idx] = NULL;
    }
    return;
  }

  // Re-split unsplit blocks up to the cutoff. Bigger unsplit blocks are
  // usually flat, so re-searching them rarely pays.
  if (resplit_max_side_px > 0 && part_type == PARTITION_NONE) {
    if (keep_skip_cm &&
        is_dry_pass_skip_none(keep_skip_cm, part_tree, keep_skip_min_side_px))
      return;
    if (AVMMAX(block_size_wide[bsize], block_size_high[bsize]) <=
        resplit_max_side_px) {
      part_tree->partition = PARTITION_INVALID;
    }
    return;
  }

  int num_subtrees = 0;
  switch (part_type) {
    case PARTITION_NONE: num_subtrees = 0; break;
    case PARTITION_HORZ:
    case PARTITION_VERT: num_subtrees = 2; break;
    case PARTITION_HORZ_4A:
    case PARTITION_HORZ_4B:
    case PARTITION_VERT_4A:
    case PARTITION_VERT_4B:
    case PARTITION_HORZ_3:
    case PARTITION_VERT_3:
    case PARTITION_SPLIT: num_subtrees = 4; break;
    default:
      assert(0 && "Invalid partition type in set_min_none_to_invalid!");
      return;
  }

  for (int idx = 0; idx < num_subtrees; idx++) {
    set_min_none_to_invalid(part_tree->sub_tree[idx], min_bsize,
                            resplit_max_side_px, keep_skip_cm,
                            keep_skip_min_side_px);
  }
}

// Above this qindex the schedule uses a larger dry-pass floor and a
// smaller wet-pass re-split cutoff.
#define TWO_PASS_QP_SCHEDULE_HIGH_QP_THRESH 200
#define TWO_PASS_KF_HIGH_QP_THRESH_RA 150
#define TWO_PASS_KF_HIGH_QP_THRESH_AI 210

// Lowest pyramid level at which the wet-pass keep of skipped NONE blocks
// applies.
#define WET_PASS_KEEP_SKIP_MIN_PYRAMID_LEVEL 2

// Dry-pass floor. 32x32 at high QP, 16x16 otherwise.
static AVM_INLINE BLOCK_SIZE two_pass_dry_pass_floor(int qindex_8b) {
  return qindex_8b >= TWO_PASS_QP_SCHEDULE_HIGH_QP_THRESH ? BLOCK_32X32
                                                          : BLOCK_16X16;
}

// Wet-pass re-split cutoff in pixels. 64 at high QP, 128 otherwise.
static AVM_INLINE int two_pass_resplit_max_side_px(int qindex_8b) {
  return qindex_8b >= TWO_PASS_QP_SCHEDULE_HIGH_QP_THRESH ? 64 : 128;
}

static AVM_INLINE int intra_resplit_max_side(AV2_COMP *cpi, int qindex_8b) {
  const bool is_all_intra_mode =
      cpi->oxcf.kf_cfg.key_freq_max == 0 && cpi->oxcf.kf_cfg.key_freq_min == 0;
  const int kf_high_qp_thresh = is_all_intra_mode
                                    ? TWO_PASS_KF_HIGH_QP_THRESH_AI
                                    : TWO_PASS_KF_HIGH_QP_THRESH_RA;
  return (qindex_8b < kf_high_qp_thresh) ? 32 : 0;
}

/*!\brief Performs partition search in two passes.
 *
 * \ingroup partition_search
 * First pass picks a rough shape with a reduced-tool RD; second pass
 * refines it. Minimum bsize is BLOCK_16X16 (BLOCK_32X32 at high QP on the
 * fast level); the second pass recurses from BLOCK_32X32 (BLOCK_64X64 at
 * high QP on the fast level). Conservative level uses the low-QP values.
 * Intra frames always use the 16x16 floor and re-split up to 32x32.
 */
static AVM_INLINE void perform_two_pass_partition_search(
    AV2_COMP *cpi, ThreadData *td, TileDataEnc *tile_data, TokenExtra **tp,
    TokenExtra **tp_chroma, const int mi_row, const int mi_col,
    bool fast_two_pass) {
  SIMPLE_MOTION_DATA_TREE *const sms_root = td->sms_root;
  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;

  const BLOCK_SIZE sb_size = cm->sb_size;
  const bool is_intra_only = frame_is_intra_only(cm);

  // QP schedule is fast-only. Conservative uses 16x16 floor and 0 (skip
  // re-split), leaving its behavior unchanged.
  const int qindex_8b = get_qindex_8bit_equiv(cm->quant_params.base_qindex,
                                              cm->seq_params.bit_depth);
  BLOCK_SIZE dry_floor = BLOCK_16X16;
  int resplit_max_side = 0;
  if (is_intra_only && fast_two_pass) {
    resplit_max_side = intra_resplit_max_side(cpi, qindex_8b);
  } else {
    if (fast_two_pass) dry_floor = two_pass_dry_pass_floor(qindex_8b);
    if (fast_two_pass)
      resplit_max_side = two_pass_resplit_max_side_px(qindex_8b);
  }

  // First pass to estimate partition structures
  SB_FIRST_PASS_STATS sb_fp_stats;
  av2_backup_sb_state(&sb_fp_stats, cpi, td, tile_data, mi_row, mi_col);
  // Dry pass: rough shape only, floor at dry_floor clamped to [min, max].
  const BLOCK_SIZE eff_dry_floor =
      AVMMIN(AVMMAX(x->sb_enc.min_partition_size, dry_floor),
             x->sb_enc.max_partition_size);
  x->sb_enc.min_partition_size = eff_dry_floor;
  // Drop the previous superblock's dry-pass rd records. The recorded rdcosts
  // are in the dry pass's rdmult units, which the wet pass must not recompute.
  if (fast_two_pass) av2_zero(x->unit_dry_rd);
  x->dry_static_256 = false;
  perform_one_partition_pass(cpi, td, tile_data, tp, tp_chroma, mi_row, mi_col,
                             SB_DRY_PASS, NULL, 0);
  PARTITION_TREE *part_ref = xd->sbi->ptree_root[0];
  // Set this to NULL otherwise part_ref will get freed in the second pass.
  xd->sbi->ptree_root[0] = NULL;
  // Optionally keep dry-pass skipped NONE blocks of deeper-pyramid frames.
  const AV2_COMMON *const keep_skip_cm =
      (fast_two_pass && cpi->sf.part_sf.wet_pass_keep_skip_none_min_side > 0 &&
       cm->current_frame.pyramid_level >= WET_PASS_KEEP_SKIP_MIN_PYRAMID_LEVEL)
          ? cm
          : NULL;
  // Trust the dry-pass shape for >= (eff_dry_floor << 1) blocks; re-search
  // smaller ones. The trust boundary moves with the dry-pass floor.
  const BLOCK_SIZE trust_min_bsize = (eff_dry_floor == BLOCK_256X256)
                                         ? BLOCK_256X256
                                         : get_larger_sqr_bsize(eff_dry_floor);
  set_min_none_to_invalid(part_ref, trust_min_bsize, resplit_max_side,
                          keep_skip_cm,
                          cpi->sf.part_sf.wet_pass_keep_skip_none_min_side);

  // Second pass. Fast reuses the dry pass's simple motion searches;
  // conservative starts clean. The wet pass runs init_encode_rd_sb() at its
  // start, so the superblock state is not reset here.
  av2_reset_mbmi(&cm->mi_params, sb_size, mi_row, mi_col);
  av2_reset_simple_motion_tree_partition(sms_root, sb_size);

  SbMultiPassParams multi_pass_params = { part_ref };
  av2_restore_sb_state(&sb_fp_stats, cpi, td, tile_data, mi_row, mi_col);
  perform_one_partition_pass(cpi, td, tile_data, tp, tp_chroma, mi_row, mi_col,
                             SB_WET_PASS, &multi_pass_params, fast_two_pass);

  av2_free_ptree_recursive(part_ref);
}

/*!\brief Encode a superblock (RD-search-based)
 *
 * \ingroup partition_search
 * Conducts partition search for a superblock, based on rate-distortion costs,
 * from scratch or adjusting from a pre-calculated partition pattern.
 */
static AVM_INLINE void encode_rd_sb(AV2_COMP *cpi, ThreadData *td,
                                    TileDataEnc *tile_data, TokenExtra **tp,
                                    TokenExtra **tp_chroma, const int mi_row,
                                    const int mi_col, const int seg_skip) {
  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCK *const x = &td->mb;
  const SPEED_FEATURES *const sf = &cpi->sf;
  const TileInfo *const tile_info = &tile_data->tile_info;
  MB_MODE_INFO **mi = cm->mi_params.mi_grid_base +
                      get_mi_grid_idx(&cm->mi_params, mi_row, mi_col);
  const BLOCK_SIZE sb_size = cm->sb_size;
  const int num_planes = av2_num_planes(cm);
  int dummy_rate;
  int64_t dummy_dist;
  RD_STATS dummy_rdc;
  SIMPLE_MOTION_DATA_TREE *const sms_root = td->sms_root;
  const int ss_x = cm->seq_params.subsampling_x;
  const int ss_y = cm->seq_params.subsampling_y;
  (void)tile_info;
  (void)num_planes;
  (void)mi;

  const int total_loop_num = is_sdp_enabled_in_keyframe(cm) ? 2 : 1;
  MACROBLOCKD *const xd = &x->e_mbd;
  x->e_mbd.sbi->sb_mv_precision = cm->features.fr_mv_precision;

  x->sms_bufs = td->sms_bufs;
  // The motion search memo only serves the superblock it was filled in.
  x->ms_memo = &td->ms_memo;
  if (++x->ms_memo->sb_id == 0) {
    memset(x->ms_memo, 0, sizeof(*x->ms_memo));
    x->ms_memo->sb_id = 1;
  }
  x->reuse_inter_mode_cache_type =
      av2_get_erp_reuse_mode_flag(cpi->sf.inter_sf.reuse_erp_mode_flag);
  // The recursive partition search below runs init_encode_rd_sb() at the start
  // of each pass. Before that, only the max partition prediction reads what it
  // sets: the delta q quantizer, used by its motion search and features.
  const int rd_partition_search =
      sf->part_sf.partition_search_type != FIXED_PARTITION && !seg_skip &&
      !cpi->partition_search_skippable_frame &&
      sf->part_sf.partition_search_type != VAR_BASED_PARTITION;
  if (!rd_partition_search ||
      (cm->delta_q_info.delta_q_present_flag &&
       use_auto_max_partition(cpi, sb_size, mi_row, mi_col))) {
    init_encode_rd_sb(cpi, td, tile_data, sms_root, &dummy_rdc, mi_row, mi_col,
                      1, 0);
  }
  const int intra_sdp_enabled = is_sdp_enabled_in_keyframe(cm);

  // Encode the superblock
  if (sf->part_sf.partition_search_type == FIXED_PARTITION || seg_skip) {
    // partition search by adjusting a fixed-size partition
    av2_set_offsets(cpi, tile_info, x, mi_row, mi_col, sb_size, NULL);
    const BLOCK_SIZE bsize =
        seg_skip ? sb_size : sf->part_sf.fixed_partition_size;
    av2_set_fixed_partitioning(cpi, tile_info, mi, mi_row, mi_col, bsize);
    for (int loop_idx = 0; loop_idx < total_loop_num; loop_idx++) {
      const BLOCK_SIZE min_partition_size = x->sb_enc.min_partition_size;
      xd->tree_type =
          (total_loop_num == 1 ? SHARED_PART
                               : (loop_idx == 0 ? LUMA_PART : CHROMA_PART));
      init_encode_rd_sb(cpi, td, tile_data, sms_root, &dummy_rdc, mi_row,
                        mi_col, 1, 0);
      av2_reset_ptree_in_sbi(xd->sbi, xd->tree_type);
      av2_build_partition_tree_fixed_partitioning(
          cm, xd->tree_type, mi_row, mi_col,
          xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)],
          xd->tree_type == CHROMA_PART ? xd->sbi->ptree_root[0] : NULL);
      PC_TREE *const pc_root = av2_alloc_pc_tree_node(
          xd->tree_type, mi_row, mi_col, cm->sb_size, sb_size, NULL,
          PARTITION_NONE, 0, 1, ss_x, ss_y);
      av2_rd_use_partition(
          cpi, td, tile_data, mi,
          (intra_sdp_enabled && xd->tree_type == CHROMA_PART) ? tp_chroma : tp,
          mi_row, mi_col, sb_size, &dummy_rate, &dummy_dist, 1,
          xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)], pc_root,
          (xd->tree_type == CHROMA_PART) ? xd->sbi->ptree_root[0] : NULL);
      av2_free_pc_tree_recursive(pc_root, num_planes, 0, 0);
      x->sb_enc.min_partition_size = min_partition_size;
    }
    xd->tree_type = SHARED_PART;
  } else if (cpi->partition_search_skippable_frame) {
    // partition search by adjusting a fixed-size partition for which the size
    // is determined by the source variance
    av2_set_offsets(cpi, tile_info, x, mi_row, mi_col, sb_size, NULL);
    const BLOCK_SIZE bsize =
        get_rd_var_based_fixed_partition(cpi, x, mi_row, mi_col);
    av2_set_fixed_partitioning(cpi, tile_info, mi, mi_row, mi_col, bsize);
    for (int loop_idx = 0; loop_idx < total_loop_num; loop_idx++) {
      const BLOCK_SIZE min_partition_size = x->sb_enc.min_partition_size;
      xd->tree_type =
          (total_loop_num == 1 ? SHARED_PART
                               : (loop_idx == 0 ? LUMA_PART : CHROMA_PART));
      init_encode_rd_sb(cpi, td, tile_data, sms_root, &dummy_rdc, mi_row,
                        mi_col, 1, 0);
      PC_TREE *const pc_root = av2_alloc_pc_tree_node(
          xd->tree_type, mi_row, mi_col, cm->sb_size, sb_size, NULL,
          PARTITION_NONE, 0, 1, ss_x, ss_y);
      av2_reset_ptree_in_sbi(xd->sbi, xd->tree_type);
      av2_build_partition_tree_fixed_partitioning(
          cm, xd->tree_type, mi_row, mi_col,
          xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)],
          xd->tree_type == CHROMA_PART ? xd->sbi->ptree_root[0] : NULL);
      av2_rd_use_partition(
          cpi, td, tile_data, mi,
          (intra_sdp_enabled && xd->tree_type == CHROMA_PART) ? tp_chroma : tp,
          mi_row, mi_col, sb_size, &dummy_rate, &dummy_dist, 1,
          xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)], pc_root,
          (xd->tree_type == CHROMA_PART) ? xd->sbi->ptree_root[0] : NULL);
      av2_free_pc_tree_recursive(pc_root, num_planes, 0, 0);
      x->sb_enc.min_partition_size = min_partition_size;
    }
    xd->tree_type = SHARED_PART;
  } else if (sf->part_sf.partition_search_type == VAR_BASED_PARTITION) {
    av2_set_offsets(cpi, tile_info, x, mi_row, mi_col, sb_size, NULL);
    unsigned int source_sad = UINT_MAX;
    if (cpi->sf.rt_sf.source_metrics_sb) {
      source_sad = get_sb_source_sad(cpi, x, mi_row, mi_col);
    }
    x->source_sad = source_sad;
    x->source_sad_level = get_source_sad_level(source_sad, sb_size);
    av2_choose_var_based_partitioning(cpi, tile_info, td, x, mi_row, mi_col,
                                      source_sad);
    for (int loop_idx = 0; loop_idx < total_loop_num; loop_idx++) {
      xd->tree_type =
          (total_loop_num == 1 ? SHARED_PART
                               : (loop_idx == 0 ? LUMA_PART : CHROMA_PART));
      const int plane_start = get_partition_plane_start(xd->tree_type);
      const int plane_end = get_partition_plane_end(xd->tree_type, num_planes);
      const BLOCK_SIZE min_partition_size = x->sb_enc.min_partition_size;
      init_encode_rd_sb(cpi, td, tile_data, sms_root, &dummy_rdc, mi_row,
                        mi_col, 1, 0);
      const bool use_nonrd_part =
          cpi->sf.rt_sf.use_nonrd_partition &&
          !(cpi->sf.rt_sf.use_nonrd_pickmode && total_loop_num > 1);
      PC_TREE *pc_root;
      if (use_nonrd_part) {
        if (!td->pc_root) {
          td->pc_root = av2_alloc_pc_tree_node(
              xd->tree_type, mi_row, mi_col, cm->sb_size, sb_size, NULL,
              PARTITION_NONE, 0, 1, ss_x, ss_y);
        }
        pc_root = td->pc_root;
      } else {
        pc_root = av2_alloc_pc_tree_node(xd->tree_type, mi_row, mi_col,
                                         cm->sb_size, sb_size, NULL,
                                         PARTITION_NONE, 0, 1, ss_x, ss_y);
      }
      av2_reset_ptree_in_sbi(xd->sbi, xd->tree_type);
      av2_build_partition_tree_fixed_partitioning(
          cm, xd->tree_type, mi_row, mi_col,
          xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)],
          xd->tree_type == CHROMA_PART ? xd->sbi->ptree_root[0] : NULL);
      for (int plane = plane_start; plane < plane_end; plane++) {
        x->cb_offset[plane] = 0;
      }
      TokenExtra **const tp_start =
          (intra_sdp_enabled && xd->tree_type == CHROMA_PART) ? tp_chroma : tp;
      PARTITION_TREE *const ptree_luma =
          (xd->tree_type == CHROMA_PART) ? xd->sbi->ptree_root[0] : NULL;
      if (use_nonrd_part) {
        av2_nonrd_use_partition(
            cpi, td, tile_data, mi, tp_start, mi_row, mi_col, sb_size,
            xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)], pc_root,
            ptree_luma);
      } else {
        av2_rd_use_partition(
            cpi, td, tile_data, mi, tp_start, mi_row, mi_col, sb_size,
            &dummy_rate, &dummy_dist, 1,
            xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)], pc_root,
            ptree_luma);
        av2_free_pc_tree_recursive(pc_root, num_planes, 0, 0);
      }
      x->sb_enc.min_partition_size = min_partition_size;
    }
    xd->tree_type = SHARED_PART;
  } else {
    // The most exhaustive recursive partition search
    SuperBlockEnc *sb_enc = &x->sb_enc;
    // No stats for overlay frames. Exclude key frame.
    av2_get_tpl_stats_sb(cpi, sb_size, mi_row, mi_col, sb_enc);

    // Reset the tree for simple motion search data
    av2_reset_simple_motion_tree_partition(sms_root, sb_size);

#if CONFIG_COLLECT_COMPONENT_TIMING
    start_timing(cpi, rd_pick_partition_time);
#endif

    // Estimate the maximum square partition block size, which will be used
    // as the starting block size for partitioning the sb
    set_max_min_partition_size(sb_enc, cpi, x, sf, sb_size, mi_row, mi_col);

    // Sets the sb_mv_precision
    x->e_mbd.sbi->sb_mv_precision = cm->features.fr_mv_precision;

    const bool use_two_pass_search = bru_is_sb_active(cm, mi_col, mi_row) &&
                                     av2_two_pass_part_enabled(&sf->part_sf);
    // Only the fast level opts into the extra re-split of unsplit blocks.
    const bool fast_two_pass = av2_two_pass_part_is_fast(&sf->part_sf);
    if (cpi->oxcf.unit_test_cfg.sb_multipass_unit_test) {
      perform_two_partition_passes(cpi, td, tile_data, tp, tp_chroma, mi_row,
                                   mi_col, use_two_pass_search, fast_two_pass);
    } else if (use_two_pass_search) {
      // TODO(Yeqing): Add an SB-level heuristic to skip the second pass on
      // SBs where a single pass is good enough, to reduce encoding time.
      perform_two_pass_partition_search(cpi, td, tile_data, tp, tp_chroma,
                                        mi_row, mi_col, fast_two_pass);
    } else {
      perform_one_partition_pass(cpi, td, tile_data, tp, tp_chroma, mi_row,
                                 mi_col, SB_SINGLE_PASS, NULL, 0);
    }

    // Reset to 0 so that it wouldn't be used elsewhere mistakenly.
    sb_enc->tpl_data_count = 0;
#if CONFIG_COLLECT_COMPONENT_TIMING
    end_timing(cpi, rd_pick_partition_time);
#endif
  }

  if (cm->bru.enabled && cm->current_frame.frame_type != KEY_FRAME) {
    if (bru_is_sb_available(cm, mi_col, mi_row)) {
      assert(get_ref_frame_buf(cm, cm->bru.update_ref_idx) != NULL);
      bru_update_sb(cm, mi_col, mi_row);
    }
  }
  // Update the inter rd model
  // TODO(angiebird): Let inter_mode_rd_model_estimation support multi-tile.
  if (cpi->sf.inter_sf.inter_mode_rd_model_estimation == 1 &&
      cm->tiles.cols == 1 && cm->tiles.rows == 1) {
    av2_inter_mode_data_fit(tile_data);
  }
  // The memo belongs to this thread's superblock; copies of x made outside
  // this function must not reach it.
  x->ms_memo = NULL;
}

static AVM_INLINE void bridge_frame_set_offsets(
    AV2_COMMON *const cm, MACROBLOCKD *const xd, BLOCK_SIZE bsize, int mi_row,
    int mi_col, PARTITION_TREE *parent, int index, PARTITION_TYPE partition) {
  const int bw = mi_size_wide[bsize];
  const int bh = mi_size_high[bsize];

  const int num_planes = av2_num_planes(cm);
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const TileInfo *const tile = &xd->tile;

  const int mi_grid_idx = get_mi_grid_idx(mi_params, mi_row, mi_col);
  xd->mi = mi_params->mi_grid_base + mi_grid_idx;
  xd->mi[0]->sb_type[xd->tree_type == CHROMA_PART] = bsize;
  if (xd->tree_type != CHROMA_PART) {
    xd->mi[0]->mi_row_start = mi_row;
    xd->mi[0]->mi_col_start = mi_col;
  }
  xd->mi_row = mi_row;
  xd->mi_col = mi_col;

  CHROMA_REF_INFO *chroma_ref_info = &xd->mi[0]->chroma_ref_info;
  set_chroma_ref_info(xd->tree_type, mi_row, mi_col, index, bsize,
                      chroma_ref_info, parent ? &parent->chroma_ref_info : NULL,
                      parent ? parent->bsize : BLOCK_INVALID,
                      parent ? parent->partition : PARTITION_NONE,
                      xd->plane[1].subsampling_x, xd->plane[1].subsampling_y);
  set_plane_n4(xd, bw, bh, num_planes, chroma_ref_info);

  // Distance of Mb to the various image edges. These are specified to 8th pel
  // as they are always compared to values that are in 1/8th pel units
  set_mi_row_col(cm, xd, tile, mi_row, bh, mi_col, bw, mi_params->mi_rows,
                 mi_params->mi_cols, chroma_ref_info);

  av2_setup_dst_planes(xd->plane, &cm->cur_frame->buf, mi_row, mi_col, 0,
                       num_planes, chroma_ref_info);

  xd->mi[0]->partition = partition;
  // set region_type for each mbmi
  xd->mi[0]->region_type =
      (parent == NULL) ? MIXED_INTER_INTRA_REGION : parent->region_type;
  // set tree_type for each mbmi
  xd->mi[0]->tree_type = xd->tree_type;
  xd->mi[0]->sb_root_partition_info =
      (parent == NULL) ? -1 : parent->sb_root_partition_info;
  xd->mi[0]->local_rest_type =
      1;  // set non zero default type, it is only matter 1 or 0 in SW
  xd->mi[0]->local_ccso_blk_flag =
      1;  // set non zero default type, it is only matter 1 or 0 in SW
  xd->mi[0]->local_gdf_mode =
      1;  // set non zero default type, it is only matter 1 or 0 in SW

  if (xd->tree_type != LUMA_PART) {
    const struct macroblockd_plane *const pd_u = &xd->plane[1];
    const BLOCK_SIZE chroma_bsize_base =
        get_bsize_base(xd, xd->mi[0], AVM_PLANE_U);
    assert(chroma_bsize_base < BLOCK_SIZES_ALL);
    if (get_plane_block_size(chroma_bsize_base, pd_u->subsampling_x,
                             pd_u->subsampling_y) == BLOCK_INVALID) {
      avm_internal_error(xd->error_info, AVM_CODEC_CORRUPT_FRAME,
                         "Block size %dx%d invalid with this subsampling mode",
                         block_size_wide[chroma_bsize_base],
                         block_size_high[chroma_bsize_base]);
    }
  }
}

static AVM_INLINE void bridge_frame_predict_inter_block(AV2_COMMON *const cm,
                                                        MACROBLOCKD *const xd) {
  MB_MODE_INFO *mbmi = xd->mi[0];
  const int num_planes = av2_num_planes(cm);
  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;

  for (int ref = 0; ref < 1; ++ref) {
    const MV_REFERENCE_FRAME frame = mbmi->ref_frame[ref];
    const RefCntBuffer *ref_buf = is_tip_ref_frame(mbmi->ref_frame[0])
                                      ? cm->tip_ref.ref_frame_buffer[ref]
                                      : get_ref_frame_buf(cm, frame);
    const struct scale_factors *ref_scale_factors =
        get_ref_scale_factors_const(cm, frame);

    xd->block_ref_scale_factors[ref] = ref_scale_factors;
    av2_setup_pre_planes(xd, ref, &ref_buf->buf, mi_row, mi_col,
                         ref_scale_factors, num_planes, &mbmi->chroma_ref_info);
  }

  struct macroblockd_plane *p = xd->plane;
  const BUFFER_SET orig_dst = {
    { p[0].dst.buf, p[1].dst.buf, p[2].dst.buf },
    { p[0].dst.stride, p[1].dst.stride, p[2].dst.stride },
  };

  for (int plane = 0; plane < num_planes; ++plane) {
    if (plane && !xd->is_chroma_ref) break;
    const int mi_x = mi_col * MI_SIZE;
    const int mi_y = mi_row * MI_SIZE;

    enc_build_inter_predictors(cm, xd, plane, xd->mi[0], &orig_dst, 0,
                               xd->plane[plane].width, xd->plane[plane].height,
                               mi_x, mi_y, NULL);
  }
}

static PARTITION_TYPE bridge_frame_read_partition(
    const AV2_COMMON *const cm, MACROBLOCKD *xd, int mi_row, int mi_col,
    int has_rows, int has_cols, const PARTITION_TREE *ptree,
    const PARTITION_TREE *ptree_luma, BLOCK_SIZE bsize) {
  (void)has_rows;
  (void)has_cols;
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
    return derived_partition;
  }

  derived_partition = only_allowed_partition(partition_allowed);
  if (derived_partition != PARTITION_INVALID) {
    return derived_partition;
  }

  return PARTITION_NONE;
}

static AVM_INLINE void bridge_frame_decode_partition(
    AV2_COMP *cpi, ThreadData *const td, const TileInfo *const tile, int mi_row,
    int mi_col, BLOCK_SIZE bsize, SB_INFO *sbi, PARTITION_TREE *ptree,
    PARTITION_TREE *ptree_luma) {
  assert(bsize < BLOCK_SIZES_ALL);
  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  const int ss_x = xd->plane[1].subsampling_x;
  const int ss_y = xd->plane[1].subsampling_y;
  // Half block width/height.
  const int hbs_w = mi_size_wide[bsize] / 2;
  const int hbs_h = mi_size_high[bsize] / 2;
  PARTITION_TYPE partition;
  const int has_rows = (mi_row + hbs_h) < cm->mi_params.mi_rows;
  const int has_cols = (mi_col + hbs_w) < cm->mi_params.mi_cols;

  if (mi_row >= cm->mi_params.mi_rows || mi_col >= cm->mi_params.mi_cols)
    return;

  const int is_intra_sdp_enabled = 0;

  const int is_sb_root = bsize == cm->sb_size;
  if (is_sb_root) {
    xd->is_cfl_allowed_in_sdp =
        is_cfl_allowed_for_sdp(cm, xd, ptree_luma, PARTITION_NONE, bsize);
    ptree->is_cfl_allowed_for_this_chroma_partition = CFL_DISALLOWED_FOR_CHROMA;
    ptree->region_type = MIXED_INTER_INTRA_REGION;
    ptree->extended_sdp_allowed_flag = cm->seq_params.enable_extended_sdp;
  }

  if (is_sb_root) {
    const int mi_grid_idx = get_mi_grid_idx(&cm->mi_params, mi_row, mi_col);
    const int mi_alloc_idx = get_alloc_mi_idx(&cm->mi_params, mi_row, mi_col);
    cm->mi_params.mi_grid_base[mi_grid_idx] =
        &cm->mi_params.mi_alloc[mi_alloc_idx];
    // 'xd->mi' should point to an offset in 'mi_grid_base';
    xd->mi = cm->mi_params.mi_grid_base + mi_grid_idx;
    xd->mi[0]->sb_type[xd->tree_type == CHROMA_PART] = bsize;
    xd->mi_row = mi_row;
    xd->mi_col = mi_col;
    // set_sb_mv_precision(sbi, cpi);
  }

  ptree->bsize = bsize;
  ptree->mi_row = mi_row;
  ptree->mi_col = mi_col;
  ptree->is_settled = 1;

  if (is_intra_sdp_enabled && xd->tree_type == SHARED_PART) {
    ptree_luma->bsize = bsize;
    ptree_luma->mi_row = mi_row;
    ptree_luma->mi_col = mi_col;
    ptree_luma->is_settled = 1;
    ptree_luma->is_cfl_allowed_for_this_chroma_partition =
        CFL_DISALLOWED_FOR_CHROMA;
  }

  PARTITION_TREE *parent = ptree->parent;
  set_chroma_ref_info(xd->tree_type, mi_row, mi_col, ptree->index, bsize,
                      &ptree->chroma_ref_info,
                      parent ? &parent->chroma_ref_info : NULL,
                      parent ? parent->bsize : BLOCK_INVALID,
                      parent ? parent->partition : PARTITION_NONE, ss_x, ss_y);

  partition =
      !is_partition_point(bsize)
          ? PARTITION_NONE
          : bridge_frame_read_partition(cm, xd, mi_row, mi_col, has_rows,
                                        has_cols, ptree, ptree_luma, bsize);
  ptree->is_cfl_allowed_for_this_chroma_partition |=
      is_cfl_allowed_for_sdp(cm, xd, ptree_luma, partition, bsize);
  CFL_ALLOWED_FOR_SDP_TYPE is_cfl_allowed_in_sdp =
      ptree->is_cfl_allowed_for_this_chroma_partition;
  ptree->partition = partition;

  if (!is_sb_root && parent) {
    if (parent->extended_sdp_allowed_flag)
      ptree->extended_sdp_allowed_flag = is_extended_sdp_allowed(
          cm->seq_params.enable_extended_sdp, parent->bsize, parent->partition);
    else
      ptree->extended_sdp_allowed_flag = 0;

    ptree->region_type = parent->region_type;
  }

  if (partition == PARTITION_NONE) {
    xd->is_cfl_allowed_in_sdp = is_cfl_allowed_in_sdp;
  } else {
    const int num_subblocks = get_subblock_count(partition);
    const bool alloc_luma =
        is_intra_sdp_enabled && xd->tree_type == SHARED_PART;
    for (int sub_idx = 0; sub_idx < num_subblocks; ++sub_idx) {
      ptree->sub_tree[sub_idx] = av2_alloc_ptree_node(ptree, sub_idx);
      ptree->sub_tree[sub_idx]->is_cfl_allowed_for_this_chroma_partition =
          is_cfl_allowed_in_sdp;
      if (alloc_luma)
        ptree_luma->sub_tree[sub_idx] =
            av2_alloc_ptree_node(ptree_luma, sub_idx);
    }
  }

  const BLOCK_SIZE subsize = get_partition_subsize(bsize, partition);
  if (subsize == BLOCK_INVALID) {
    avm_internal_error(xd->error_info, AVM_CODEC_CORRUPT_FRAME,
                       "Partition %d is invalid for block size %dx%d",
                       partition, block_size_wide[bsize],
                       block_size_high[bsize]);
    assert(0);
  }
  // Check the bitstream is conformant: if there is subsampling on the
  // chroma planes, subsize must subsample to a valid block size.
  const struct macroblockd_plane *const pd_u = &xd->plane[1];
  BLOCK_SIZE test_subsize = subsize;
  if (xd->tree_type == SHARED_PART) {
    parent = ptree;
    CHROMA_REF_INFO chroma_ref_info;
    const int index =
        (partition == PARTITION_HORZ || partition == PARTITION_VERT) ? 1 : 0;
    set_chroma_ref_info(xd->tree_type, mi_row, mi_col, index, subsize,
                        &chroma_ref_info,
                        parent ? &parent->chroma_ref_info : NULL,
                        parent ? parent->bsize : BLOCK_INVALID,
                        parent ? parent->partition : PARTITION_NONE,
                        xd->plane[1].subsampling_x, xd->plane[1].subsampling_y);
    test_subsize = chroma_ref_info.bsize_base;
    assert(test_subsize != BLOCK_INVALID);
  }
  if (xd->tree_type != LUMA_PART &&
      get_plane_block_size(test_subsize, pd_u->subsampling_x,
                           pd_u->subsampling_y) == BLOCK_INVALID) {
    avm_internal_error(xd->error_info, AVM_CODEC_CORRUPT_FRAME,
                       "Block size %dx%d invalid with this subsampling mode",
                       block_size_wide[test_subsize],
                       block_size_high[test_subsize]);
  }
  // Check that chroma ref block isn't completely outside the boundary.
  if (!is_chroma_ref_within_boundary(
          cm, xd->tree_type, ptree->chroma_ref_info.is_chroma_ref, mi_row,
          mi_col, bsize, partition, pd_u->subsampling_x, pd_u->subsampling_y)) {
    avm_internal_error(xd->error_info, AVM_CODEC_CORRUPT_FRAME,
                       "Invalid partitioning %d at location [%d, %d]: chroma "
                       "info not coded.",
                       partition, mi_row << MI_SIZE_LOG2,
                       mi_col << MI_SIZE_LOG2);
  }

  if (partition == PARTITION_NONE) {
    bridge_frame_set_offsets(cm, xd, subsize, mi_row, mi_col, parent, 0,
                             partition);
    // from av2_read_mode_info
    MB_MODE_INFO *const mi = xd->mi[0];
    if (xd->tree_type == SHARED_PART)
      mi->sb_type[PLANE_TYPE_UV] = mi->sb_type[PLANE_TYPE_Y];
    bridge_frame_predict_inter_block(cm, xd);
  } else {
    BLOCK_SIZE sub_sizes[4];
    int mi_rows[4], mi_cols[4];
    get_partition_subblock_layout(partition, bsize, mi_row, mi_col, sub_sizes,
                                  mi_rows, mi_cols);
    const int num_subblocks = get_subblock_count(partition);
    for (int sub_idx = 0; sub_idx < num_subblocks; ++sub_idx) {
      if (mi_rows[sub_idx] < cm->mi_params.mi_rows &&
          mi_cols[sub_idx] < cm->mi_params.mi_cols) {
        bridge_frame_decode_partition(
            cpi, td, tile, mi_rows[sub_idx], mi_cols[sub_idx],
            sub_sizes[sub_idx], sbi, ptree->sub_tree[sub_idx],
            get_partition_subtree_const(ptree_luma, sub_idx));
      }
    }
  }

  parent = ptree->parent;
  if (!is_sb_root && parent) {
    if (!frame_is_intra_only(cm) && !cm->seq_params.monochrome &&
        ptree->partition && parent->region_type != INTRA_REGION &&
        ptree->region_type == INTRA_REGION) {
      // decode chroma part in one intra region
      xd->tree_type = CHROMA_PART;
      bridge_frame_set_offsets(cm, xd, bsize, mi_row, mi_col, parent, 0,
                               partition);
      bridge_frame_predict_inter_block(cm, xd);
      // reset back to shared part
      xd->tree_type = SHARED_PART;
    }
  }
}

static AVM_INLINE void bridge_frame_decode_partition_sb(
    AV2_COMP *cpi, ThreadData *const td, const TileInfo *const tile, int mi_row,
    int mi_col, BLOCK_SIZE bsize) {
  assert(bsize < BLOCK_SIZES_ALL);
  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  xd->tree_type = SHARED_PART;
  const int is_intra_sdp_enabled = is_sdp_enabled_in_keyframe(cm);

  bridge_frame_decode_partition(
      cpi, td, tile, mi_row, mi_col, bsize, xd->sbi,
      xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)],
      (is_intra_sdp_enabled ? xd->sbi->ptree_root[1] : NULL));
}

/*!\brief Encode a superblock row by breaking it into superblocks
 *
 * \ingroup partition_search
 * \callgraph
 * \callergraph
 * Do partition and mode search for an sb row: one row of superblocks filling up
 * the width of the current tile.
 */
static AVM_INLINE void encode_sb_row(AV2_COMP *cpi, ThreadData *td,
                                     TileDataEnc *tile_data, int mi_row,
                                     TokenExtra **tp, TokenExtra **tp_chroma) {
  AV2_COMMON *const cm = &cpi->common;
  const TileInfo *const tile_info = &tile_data->tile_info;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &mt_info->enc_row_mt;
  AV2EncRowMultiThreadSync *const row_mt_sync = &tile_data->row_mt_sync;
  bool row_mt_enabled = mt_info->row_mt_enabled;
  // Fork row-mt also runs its pipeline with a single worker; only multiple
  // workers have a wavefront whose reconstructed area must be respected.
  td->mb.rowmt_ibc_restrict = row_mt_enabled && mt_info->num_workers > 1;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  const int sb_cols_in_tile = av2_get_sb_cols_in_tile(cm, tile_data->tile_info);
  const BLOCK_SIZE sb_size = cm->sb_size;
  const int mib_size = cm->mib_size;
  const int mib_size_log2 = cm->mib_size_log2;
  const int sb_row = (mi_row - tile_info->mi_row_start) >> mib_size_log2;
  bool row_mt_exit = false;
  // A row consumer only waits on the row above it (r - 1); completion of the
  // last row is observed through worker join, so bind a no-consumer writer
  // there to skip its locking and signaling.
  void (*const sync_write_ptr)(AV2EncRowMultiThreadSync *const, int, int, int) =
      (tile_info->mi_row_end > mi_row + mib_size)
          ? enc_row_mt->sync_write_ptr
          : av2_row_mt_sync_write_dummy;

#if CONFIG_COLLECT_COMPONENT_TIMING
  start_timing(cpi, encode_sb_time);
#endif

  // Initialize the left context for the new SB row
  av2_zero_left_context(xd);

  // Reset delta for quantizer and loof filters at the beginning of every tile
  if (mi_row == tile_info->mi_row_start || row_mt_enabled) {
    if (cm->delta_q_info.delta_q_present_flag)
      xd->current_base_qindex = cm->quant_params.base_qindex;
  }

  reset_thresh_freq_fact(x);

  r5_clear_tpl_mask_slots();
  if (sb_cols_in_tile > 0) {
    r5_prepare_tpl_keep_ref_mask(cpi, mi_row, tile_info->mi_col_start, 0);
  }

  // Code each SB in the row
  for (int mi_col = tile_info->mi_col_start, sb_col_in_tile = 0;
       mi_col < tile_info->mi_col_end; mi_col += mib_size, sb_col_in_tile++) {
    if (sb_col_in_tile + 1 < sb_cols_in_tile) {
      r5_prepare_tpl_keep_ref_mask(cpi, mi_row, mi_col + mib_size,
                                   (sb_col_in_tile + 1) & 1);
    }
    (*(enc_row_mt->sync_read_ptr))(row_mt_sync, sb_row, sb_col_in_tile);

#if CONFIG_MULTITHREAD
    if (row_mt_enabled) {
      row_mt_exit =
          __atomic_load_n(&enc_row_mt->row_mt_exit, __ATOMIC_ACQUIRE);
    }
#endif
    // Exit in case any worker has encountered an error.
    if (row_mt_exit) return;

    av2_reset_is_mi_coded_map(xd, cm->mib_size);
    BruActiveMode sb_active_mode =
        enc_get_cur_sb_active_mode(cm, mi_col, mi_row);
    // use for lpf only, use causal restriction only
    av2_set_sb_info(cm, xd, mi_row, mi_col, sb_active_mode);

    if (tile_data->allow_update_cdf && row_mt_enabled &&
        (tile_info->mi_row_start != mi_row)) {
      if ((tile_info->mi_col_start == mi_col)) {
        // restore frame context at the 1st column sb
        memcpy(xd->tile_ctx, x->row_ctx, sizeof(*xd->tile_ctx));
      } else {
        // update context
        int wt_left = AVG_CDF_WEIGHT_LEFT;
        int wt_tr = AVG_CDF_WEIGHT_TOP_RIGHT;
        if (tile_info->mi_col_end > (mi_col + mib_size))
          av2_avg_cdf_symbols(xd->tile_ctx, x->row_ctx + sb_col_in_tile,
                              wt_left, wt_tr);
        else
          av2_avg_cdf_symbols(xd->tile_ctx, x->row_ctx + sb_col_in_tile - 1,
                              wt_left, wt_tr);
      }
    }

    // Update the rate cost tables for some symbols
    av2_set_cost_upd_freq(cpi, td, tile_info, mi_row, mi_col);

    xd->cur_frame_force_integer_mv = cm->features.cur_frame_force_integer_mv;
    x->source_variance = UINT_MAX;
    x->source_sad = UINT_MAX;
    x->source_sad_level = kMedSad;
    x->force_zeromv_skip_for_sb_nonrd = 0;
    td->mb.cb_coef_buff = av2_get_cb_coeff_buffer(cpi, mi_row, mi_col);

    av2_reset_refmv_bank(cm, xd, tile_info, mi_row, mi_col);

    // Get segment id and skip flag
    const struct segmentation *const seg = &cm->seg;
    int seg_skip = 0;
    if (seg->enabled) {
      const uint8_t *const map =
          seg->update_map ? cpi->enc_seg.map : cm->last_frame_seg_map;
      const int segment_id =
          map ? get_segment_id(&cm->mi_params, map, sb_size, mi_row, mi_col)
              : 0;
      seg_skip = segfeature_active(seg, segment_id, SEG_LVL_SKIP);
    }

    BruActiveMode cur_sb_active_mode =
        enc_get_cur_sb_active_mode(cm, mi_col, mi_row);
    // support SB let it go to RD but restrict
    assert(xd->sbi->sb_active_mode == cur_sb_active_mode);
    if (cm->bridge_frame_info.is_bridge_frame) {
      CHROMA_REF_INFO chroma_ref_info;
      av2_reset_ptree_in_sbi(xd->sbi, xd->tree_type);
      xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)]->partition =
          PARTITION_NONE;
      set_chroma_ref_info(
          xd->tree_type, mi_row, mi_col, 0, cm->seq_params.sb_size,
          &chroma_ref_info,
          &xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)]->chroma_ref_info,
          BLOCK_INVALID, PARTITION_NONE, xd->plane[1].subsampling_x,
          xd->plane[1].subsampling_y);
      av2_set_offsets_without_segment_id(cpi, &tile_data->tile_info, &td->mb,
                                         mi_row, mi_col, cm->seq_params.sb_size,
                                         NULL);
      set_sb_mbmi_bru_mode(cm, xd, mi_col, mi_row, cm->seq_params.sb_size,
                           BRU_INACTIVE_SB);
      initialize_chroma_ref_info(mi_row, mi_col, cm->seq_params.sb_size,
                                 &xd->mi[0]->chroma_ref_info);
      bru_set_default_inter_mb_mode_info(cm, xd, xd->mi[0],
                                         cm->seq_params.sb_size);
      const int w = mi_size_wide[sb_size];
      const int h = mi_size_high[sb_size];
      const int x_inside_boundary = AVMMIN(w, cm->mi_params.mi_cols - mi_col);
      const int y_inside_boundary = AVMMIN(h, cm->mi_params.mi_rows - mi_row);
      bru_zero_sb_mvs(cm, -1, mi_row, mi_col, x_inside_boundary,
                      y_inside_boundary);
      av2_reset_entropy_context(xd, cm->seq_params.sb_size, av2_num_planes(cm));
      bridge_frame_decode_partition_sb(cpi, td, &tile_data->tile_info, mi_row,
                                       mi_col, cm->seq_params.sb_size);
    } else
      // use for lpf only, use causal restriction only
      if (cm->bru.enabled && (cur_sb_active_mode != BRU_ACTIVE_SB)) {
        CHROMA_REF_INFO chroma_ref_info;
        // xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)]
        av2_reset_ptree_in_sbi(xd->sbi, xd->tree_type);
        xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)]->partition =
            PARTITION_NONE;
        set_chroma_ref_info(xd->tree_type, mi_row, mi_col, 0,
                            cm->seq_params.sb_size, &chroma_ref_info,
                            &xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)]
                                 ->chroma_ref_info,
                            BLOCK_INVALID, PARTITION_NONE,
                            xd->plane[1].subsampling_x,
                            xd->plane[1].subsampling_y);
        av2_set_offsets_without_segment_id(cpi, &tile_data->tile_info, &td->mb,
                                           mi_row, mi_col,
                                           cm->seq_params.sb_size, NULL);
        set_sb_mbmi_bru_mode(cm, xd, mi_col, mi_row, cm->seq_params.sb_size,
                             cur_sb_active_mode);
        initialize_chroma_ref_info(mi_row, mi_col, cm->seq_params.sb_size,
                                   &xd->mi[0]->chroma_ref_info);
        bru_set_default_inter_mb_mode_info(cm, xd, xd->mi[0],
                                           cm->seq_params.sb_size);
        const int w = mi_size_wide[sb_size];
        const int h = mi_size_high[sb_size];
        const int x_inside_boundary = AVMMIN(w, cm->mi_params.mi_cols - mi_col);
        const int y_inside_boundary = AVMMIN(h, cm->mi_params.mi_rows - mi_row);
        // set to bru ref mvs to 0
        bru_zero_sb_mvs(cm, cm->bru.update_ref_idx, mi_row, mi_col,
                        x_inside_boundary, y_inside_boundary);
        // only support need to be copied
        // no even support do not eed to copy
        if (cur_sb_active_mode == BRU_SUPPORT_SB) {
          bru_copy_sb(cm, mi_col, mi_row);
        }
        av2_reset_entropy_context(xd, cm->seq_params.sb_size,
                                  av2_num_planes(cm));
      } else {
        // Encode the superblock. The TIP unit memo lives for this superblock
        // only; bridge frames and inactive BRU superblocks build no TIP units.
        x->tip_unit_hooks =
            av2_tip_memo_sb_begin(cm, xd->error_info, &td->tip_memo);
        encode_rd_sb(cpi, td, tile_data, tp, tp_chroma, mi_row, mi_col,
                     seg_skip);
        x->tip_unit_hooks = NULL;
      }

    // Update the top-right context in row_mt coding
    if (tile_data->allow_update_cdf && row_mt_enabled &&
        (tile_info->mi_row_end > (mi_row + mib_size))) {
      if (sb_cols_in_tile == 1)
        memcpy(x->row_ctx, xd->tile_ctx, sizeof(*xd->tile_ctx));
      else if (sb_col_in_tile >= 1)
        memcpy(x->row_ctx + sb_col_in_tile - 1, xd->tile_ctx,
               sizeof(*xd->tile_ctx));
    }
    sync_write_ptr(row_mt_sync, sb_row, sb_col_in_tile, sb_cols_in_tile);
  }
#if CONFIG_COLLECT_COMPONENT_TIMING
  end_timing(cpi, encode_sb_time);
#endif
}

static AVM_INLINE void init_encode_frame_mb_context(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const int num_planes = av2_num_planes(cm);
  MACROBLOCK *const x = &cpi->td.mb;
  MACROBLOCKD *const xd = &x->e_mbd;

  // Copy data over into macro block data structures.
  av2_setup_src_planes(x, cpi->source, 0, 0, num_planes, NULL);

  av2_setup_block_planes(xd, cm->seq_params.subsampling_x,
                         cm->seq_params.subsampling_y, num_planes);
}

void av2_alloc_tile_data(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;

  if (cpi->tile_data != NULL) avm_free(cpi->tile_data);
  CHECK_MEM_ERROR(
      cm, cpi->tile_data,
      avm_memalign(32, tile_cols * tile_rows * sizeof(*cpi->tile_data)));
  memset(cpi->tile_data, 0,
         (size_t)tile_cols * (size_t)tile_rows * sizeof(*cpi->tile_data));

  cpi->allocated_tiles = tile_cols * tile_rows;
}

void av2_init_tile_data(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const int num_planes = av2_num_planes(cm);
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  int tile_col, tile_row;
  TokenInfo *const token_info = &cpi->token_info;
  TokenExtra *pre_tok = token_info->tile_tok[0][0];
  TokenList *tplist = token_info->tplist[0][0];
  unsigned int tile_tok = 0;
  int tplist_count = 0;

  const int num_tiles = tile_rows * tile_cols;
  int tile_seed_naux = 0;
  R5TileSeedCtx tile_seed_ctx;
  AVxWorker *tile_seed_workers = NULL;
  if (num_tiles >= 2) {
    AVxWorker *workers = NULL;
    int nthreads = 0;
    r5_get_lfmt_workers(cpi, &workers, &nthreads);
    if (workers != NULL && nthreads > 1) {
      int naux = nthreads - 1;
      if (naux > num_tiles) naux = num_tiles;
      if (naux > 0) {
        tile_seed_ctx.tile_data = cpi->tile_data;
        tile_seed_ctx.fc = cm->fc;
        tile_seed_ctx.num_tiles = num_tiles;
        tile_seed_ctx.num_workers = naux;
        tile_seed_naux =
            r5_start_aux_workers(workers, naux + 1, r5_tile_seed_worker,
                                 &tile_seed_ctx);
        tile_seed_workers = workers;
      }
    }
  }
  if (cm->bru.enabled) {
    memset(cm->tiles.tile_active_bitmap, 0, (num_tiles + 7) / 8);
    if (num_tiles == 1) {
      cm->tiles.tile_active_bitmap[0] = 1;
    }
  }
  for (tile_row = 0; tile_row < tile_rows; ++tile_row) {
    for (tile_col = 0; tile_col < tile_cols; ++tile_col) {
      TileDataEnc *const tile_data =
          &cpi->tile_data[tile_row * tile_cols + tile_col];
      TileInfo *const tile_info = &tile_data->tile_info;
      av2_tile_init(tile_info, cm, tile_row, tile_col);
      tile_data->firstpass_top_mv = kZeroMv;

      if (pre_tok != NULL && tplist != NULL) {
        token_info->tile_tok[tile_row][tile_col] = pre_tok + tile_tok;
        pre_tok = token_info->tile_tok[tile_row][tile_col];
        tile_tok = allocated_tokens(
            *tile_info, cm->mib_size_log2 + MI_SIZE_LOG2, num_planes);
        token_info->tplist[tile_row][tile_col] = tplist + tplist_count;
        tplist = token_info->tplist[tile_row][tile_col];
        tplist_count = av2_get_sb_rows_in_tile(cm, tile_data->tile_info);
      }
      tile_data->allow_update_cdf = 1;
      tile_data->allow_update_cdf =
          tile_data->allow_update_cdf && !cm->features.disable_cdf_update;
      if (tile_seed_naux == 0) tile_data->tctx = *cm->fc;
      tile_info->tile_active_mode = 1;
      // check tile skip
      if (cm->bru.enabled) {
        tile_info->tile_active_mode = 0;
        if (!cm->bru.frame_inactive_flag &&
            !cm->bridge_frame_info.is_bridge_frame) {
          for (int mi_y = tile_info->mi_row_start; mi_y < tile_info->mi_row_end;
               mi_y += cm->mib_size) {
            for (int mi_x = tile_info->mi_col_start;
                 mi_x < tile_info->mi_col_end; mi_x += cm->mib_size) {
              BruActiveMode sb_active_mode =
                  enc_get_cur_sb_active_mode(cm, mi_x, mi_y);
              if (sb_active_mode != BRU_INACTIVE_SB) {
                tile_info->tile_active_mode = 1;
                break;
              }
            }
            if (tile_info->tile_active_mode) {
              break;
            }
          }
        }
        const int tile_idx = tile_col + tile_cols * tile_row;
        const int active_bitmap_byte = tile_idx >> 3;
        const int active_bitmap_bit = tile_idx & 7;
        cm->tiles.tile_active_bitmap[active_bitmap_byte] +=
            (tile_info->tile_active_mode << active_bitmap_bit);
      }
    }
  }
  r5_join_aux_workers(tile_seed_workers, tile_seed_naux);
  (void)tile_seed_ctx;
}

/*!\brief Encode a superblock row
 *
 * \ingroup partition_search
 */
void av2_encode_sb_row(AV2_COMP *cpi, ThreadData *td, int tile_row,
                       int tile_col, int mi_row) {
  AV2_COMMON *const cm = &cpi->common;
  const int num_planes = av2_num_planes(cm);
  const int tile_cols = cm->tiles.cols;
  TileDataEnc *this_tile = &cpi->tile_data[tile_row * tile_cols + tile_col];
  const TileInfo *const tile_info = &this_tile->tile_info;
  TokenExtra *tok = NULL;
  TokenList *const tplist = cpi->token_info.tplist[tile_row][tile_col];
  const int sb_row_in_tile =
      (mi_row - tile_info->mi_row_start) >> cm->mib_size_log2;
  const int tile_mb_cols =
      (tile_info->mi_col_end - tile_info->mi_col_start + 2) >> 2;
  const int num_mb_rows_in_sb =
      ((1 << (cm->mib_size_log2 + MI_SIZE_LOG2)) + 8) >> 4;

  get_start_tok(cpi, tile_row, tile_col, mi_row, &tok,
                cm->mib_size_log2 + MI_SIZE_LOG2, num_planes);
  TokenExtra *const start_tok = tok;

  /* tok chroma takes a pointer after one channel length assoicated with
    storage of palette information. tok parameter will be associated with luma
    channel. tok chroma is associated with chroma channel.
    Only in key frames tok chroma will be used to store palette infomation of
    chroma.
   */
  const int intra_sdp_enabled = is_sdp_enabled_in_keyframe(cm);
  int temp_num_mb_rows_in_sb = num_mb_rows_in_sb;
  const unsigned int chroma_offset =
      get_token_alloc(temp_num_mb_rows_in_sb, tile_mb_cols,
                      cm->mib_size_log2 + MI_SIZE_LOG2, 1);
  TokenExtra *tok_chroma = tok + chroma_offset;
  TokenExtra *const start_chroma = tok_chroma;
  // In SDP keyframes luma and chroma tokens live in separate intervals; the
  // chroma interval starts exactly after the single-plane luma allocation.
  if (intra_sdp_enabled) {
    const unsigned int luma_span = get_token_alloc(
        temp_num_mb_rows_in_sb, tile_mb_cols, cm->mib_size_log2 + MI_SIZE_LOG2,
        1);
    assert(chroma_offset >= luma_span);
    assert(start_chroma == start_tok + luma_span);
  }

  // The transform search result cache is per-thread, so it must not carry
  // results across superblock rows: which rows a given thread encodes depends
  // on the number of threads, which would make the output depend on it too.
  if (td->mb.txfm_search_info.tx_result_cache != NULL) {
    av2_tx_cache_new_scope(td->mb.txfm_search_info.tx_result_cache);
  }

  encode_sb_row(cpi, td, this_tile, mi_row, &tok, &tok_chroma);

  TokenList row_record;
  row_record.start = start_tok;
  row_record.count = (unsigned int)(tok - start_tok);
  row_record.start_chroma = start_chroma;
  row_record.count_chroma = (unsigned int)(tok_chroma - start_chroma);
  if (intra_sdp_enabled) {
    assert((unsigned int)(tok_chroma - start_tok) <=
           get_token_alloc(temp_num_mb_rows_in_sb, tile_mb_cols,
                           cm->mib_size_log2 + MI_SIZE_LOG2, num_planes));
  } else
    assert((unsigned int)(tok - start_tok) <=
           get_token_alloc(num_mb_rows_in_sb, tile_mb_cols,
                           cm->mib_size_log2 + MI_SIZE_LOG2, num_planes));
  // Publish both pointers and counts together once the row is complete so
  // adjacent workers do not repeatedly write the same row descriptor line.
  tplist[sb_row_in_tile] = row_record;
  (void)tile_mb_cols;
  (void)num_mb_rows_in_sb;
}

static AVM_INLINE int64_t row_mt_clock_ns_local(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

// Load the persistent row context saved in row into the worker's ThreadData.
static AVM_INLINE void row_mt_load_row_context(AV2_COMP *cpi, ThreadData *td,
                                               RowMtCodingRowState *row) {
  AV2_COMMON *const cm = &cpi->common;
  TileDataEnc *const tile = &cpi->tile_data[row->tile_index];
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  xd->tile_ctx = row->tctx;
  if (tile->allow_update_cdf && cpi->mt_info.row_mt_enabled)
    x->row_ctx = tile->row_ctx;
  else
    x->row_ctx = tile->row_ctx;
  memcpy(xd->left_entropy_context, row->left_entropy_context,
         sizeof(xd->left_entropy_context));
  memcpy(xd->left_partition_context, row->left_partition_context,
         sizeof(xd->left_partition_context));
  xd->current_base_qindex = row->current_base_qindex;
  memcpy(x->thresh_freq_fact, row->thresh_freq_fact,
         sizeof(x->thresh_freq_fact));
  xd->ref_mv_bank = row->ref_mv_bank;
  xd->warp_param_bank = row->warp_param_bank;
  xd->tree_type = SHARED_PART;
  x->tip_unit_hooks = NULL;
  av2_cfl_init(&xd->cfl, &cm->seq_params);
  av2_init_above_context(&cm->above_contexts, av2_num_planes(cm),
                         row->tile_row, xd);
  x->rowmt_ibc_restrict =
      cpi->mt_info.row_mt_enabled && cpi->mt_info.num_workers > 1;
}

static AVM_INLINE void row_mt_save_row_context(AV2_COMP *cpi, ThreadData *td,
                                               RowMtCodingRowState *row) {
  const MACROBLOCK *const x = &td->mb;
  const MACROBLOCKD *const xd = &x->e_mbd;
  (void)cpi;
  memcpy(row->left_entropy_context, xd->left_entropy_context,
         sizeof(row->left_entropy_context));
  memcpy(row->left_partition_context, xd->left_partition_context,
         sizeof(row->left_partition_context));
  row->current_base_qindex = xd->current_base_qindex;
  memcpy(row->thresh_freq_fact, x->thresh_freq_fact,
         sizeof(row->thresh_freq_fact));
  row->ref_mv_bank = xd->ref_mv_bank;
  row->warp_param_bank = xd->warp_param_bank;
}

// Publish the row's current CDF as a coarse checkpoint for later rows.
static void row_mt_publish_coarse_checkpoint(AV2_COMP *cpi,
                                             const TileDataEnc *tile,
                                             RowMtCodingRowState *row) {
  AV2EncRowMultiThreadInfo *const enc_row_mt = &cpi->mt_info.enc_row_mt;
  if (enc_row_mt->row_search_cdf_mode < 2 ||
      enc_row_mt->row_coarse_ckpts == NULL || row->tctx == NULL)
    return;
  const int tile_idx = row->tile_index;
  int *const seq = &enc_row_mt->row_coarse_seq[tile_idx];
  int expected = __atomic_load_n(seq, __ATOMIC_RELAXED);
  if (expected & 1) return;
  if (!__atomic_compare_exchange_n(seq, &expected, expected + 1, 0,
                                   __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
    return;
  memcpy(&enc_row_mt->row_coarse_ckpts[tile_idx], row->tctx,
         sizeof(FRAME_CONTEXT));
  __atomic_store_n(seq, (expected + 2), __ATOMIC_RELEASE);
  (void)tile;
}

static void row_mt_seed_row_cdf(AV2_COMP *cpi, TileDataEnc *tile,
                                RowMtCodingRowState *row) {
  AV2EncRowMultiThreadInfo *const enc_row_mt = &cpi->mt_info.enc_row_mt;
  const int mode = enc_row_mt->row_search_cdf_mode;
  const int tile_idx = row->tile_index;
  if (mode >= 2 && enc_row_mt->row_coarse_ckpts != NULL &&
      row->sb_row > 0 && tile->allow_update_cdf) {
    int *const seq = &enc_row_mt->row_coarse_seq[tile_idx];
    for (int attempt = 0; attempt < 4; ++attempt) {
      const int s0 = __atomic_load_n(seq, __ATOMIC_ACQUIRE);
      if ((s0 & 1) || s0 < 2) continue;
      memcpy(row->tctx, &enc_row_mt->row_coarse_ckpts[tile_idx],
             sizeof(FRAME_CONTEXT));
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      const int s1 = __atomic_load_n(seq, __ATOMIC_ACQUIRE);
      if (s0 == s1) return;
    }
  }
  if (mode >= 1 || !tile->allow_update_cdf || row->sb_row == 0) {
    memcpy(row->tctx, &tile->tctx, sizeof(FRAME_CONTEXT));
  }
}

void av2_row_mt_init_row_state(AV2_COMP *cpi, RowMtCodingRowState *row) {
  AV2_COMMON *const cm = &cpi->common;
  TileDataEnc *const tile = &cpi->tile_data[row->tile_index];
  const TileInfo *const tile_info = &tile->tile_info;
  const int num_planes = av2_num_planes(cm);
  const int tile_mb_cols =
      (tile_info->mi_col_end - tile_info->mi_col_start + 2) >> 2;
  const int num_mb_rows_in_sb =
      ((1 << (cm->mib_size_log2 + MI_SIZE_LOG2)) + 8) >> 4;

  row->tile_row = tile_info->tile_row;
  row->tile_col = tile_info->tile_col;
  row->sb_cols = av2_get_sb_cols_in_tile(cm, *tile_info);
  row->tplist = cpi->token_info.tplist[row->tile_row][row->tile_col];
  row->tplist_row = row->sb_row;

  TokenExtra *tok = NULL;
  get_start_tok(cpi, row->tile_row, row->tile_col, row->mi_row, &tok,
                cm->mib_size_log2 + MI_SIZE_LOG2, num_planes);
  row->start_tok = tok;
  row->tok = tok;
  const unsigned int chroma_offset =
      get_token_alloc(num_mb_rows_in_sb, tile_mb_cols,
                      cm->mib_size_log2 + MI_SIZE_LOG2, 1);
  row->start_chroma = tok + chroma_offset;
  row->tok_chroma = row->start_chroma;

  memset(row->left_entropy_context, 0, sizeof(row->left_entropy_context));
  memset(row->left_partition_context, 0,
         sizeof(row->left_partition_context));
  for (int i = 0; i < BLOCK_SIZES_ALL; ++i)
    for (int j = 0; j < MB_MODE_COUNT; ++j)
      row->thresh_freq_fact[i][j] = RD_THRESH_FAC_FRAC_VAL;
  row->current_base_qindex = cm->quant_params.base_qindex;
  av2_zero(row->ref_mv_bank);
  av2_zero(row->warp_param_bank);
  row_mt_seed_row_cdf(cpi, tile, row);
  row->wait_ticks = 0;
  row->started = 1;
}

int av2_row_mt_encode_span(AV2_COMP *cpi, ThreadData *td,
                           RowMtCodingRowState *row, int sb_budget) {
  AV2_COMMON *const cm = &cpi->common;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &mt_info->enc_row_mt;
  TileDataEnc *const tile_data = &cpi->tile_data[row->tile_index];
  const TileInfo *const tile_info = &tile_data->tile_info;
  AV2EncRowMultiThreadSync *const row_mt_sync = &tile_data->row_mt_sync;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  const bool row_mt_enabled = mt_info->row_mt_enabled;
  const int decoupled = enc_row_mt->row_search_cdf_mode;
  const int sb_cols_in_tile = row->sb_cols;
  const BLOCK_SIZE sb_size = cm->sb_size;
  const int mib_size = cm->mib_size;
  const int mib_size_log2 = cm->mib_size_log2;
  const int mi_row = row->mi_row;
  const int sb_row = row->sb_row;
  void (*const sync_write_ptr)(AV2EncRowMultiThreadSync *const, int, int, int) =
      (tile_info->mi_row_end > mi_row + mib_size)
          ? enc_row_mt->sync_write_ptr
          : av2_row_mt_sync_write_dummy;
  int processed = 0;

  row_mt_load_row_context(cpi, td, row);
  av2_row_mt_qos_begin_row();
  if (td->mb.txfm_search_info.tx_result_cache != NULL)
    av2_tx_cache_new_scope(td->mb.txfm_search_info.tx_result_cache);

  r5_clear_tpl_mask_slots();
  if (sb_cols_in_tile > 0) {
    const int start_col = row->next_sb_col;
    if (start_col < sb_cols_in_tile) {
      r5_prepare_tpl_keep_ref_mask(
          cpi, mi_row, tile_info->mi_col_start + start_col * mib_size,
          start_col & 1);
    }
    if (start_col + 1 < sb_cols_in_tile) {
      r5_prepare_tpl_keep_ref_mask(
          cpi, mi_row, tile_info->mi_col_start + (start_col + 1) * mib_size,
          (start_col + 1) & 1);
    }
  }

  TokenExtra *tok = row->tok;
  TokenExtra *tok_chroma = row->tok_chroma;

  while (row->next_sb_col < sb_cols_in_tile && processed < sb_budget) {
    if (__atomic_load_n(&enc_row_mt->row_mt_exit, __ATOMIC_ACQUIRE)) {
      row_mt_save_row_context(cpi, td, row);
      row->tok = tok;
      row->tok_chroma = tok_chroma;
      av2_row_mt_qos_finish_row();
      return ROW_MT_SPAN_ABORT;
    }
    const int sb_col_in_tile = row->next_sb_col;
    const int mi_col = tile_info->mi_col_start + sb_col_in_tile * mib_size;
    if (sb_col_in_tile + 1 < sb_cols_in_tile) {
      r5_prepare_tpl_keep_ref_mask(cpi, mi_row, mi_col + mib_size,
                                   (sb_col_in_tile + 1) & 1);
    }
    if (!av2_row_mt_sync_try_read(row_mt_sync, sb_row, sb_col_in_tile)) {
      if (processed > 0) break;
      const int64_t wait_t0 = row_mt_clock_ns_local();
      (*(enc_row_mt->sync_read_ptr))(row_mt_sync, sb_row, sb_col_in_tile);
      row->wait_ticks += row_mt_clock_ns_local() - wait_t0;
    }
#if CONFIG_MULTITHREAD
    if (row_mt_enabled &&
        __atomic_load_n(&enc_row_mt->row_mt_exit, __ATOMIC_ACQUIRE)) {
      row_mt_save_row_context(cpi, td, row);
      row->tok = tok;
      row->tok_chroma = tok_chroma;
      av2_row_mt_qos_finish_row();
      return ROW_MT_SPAN_ABORT;
    }
#endif

    av2_reset_is_mi_coded_map(xd, cm->mib_size);
    BruActiveMode sb_active_mode = enc_get_cur_sb_active_mode(cm, mi_col, mi_row);
    av2_set_sb_info(cm, xd, mi_row, mi_col, sb_active_mode);

    if (tile_data->allow_update_cdf && row_mt_enabled &&
        (tile_info->mi_row_start != mi_row) && decoupled == 0) {
      if (tile_info->mi_col_start == mi_col) {
        memcpy(xd->tile_ctx, x->row_ctx, sizeof(*xd->tile_ctx));
      } else {
        int wt_left = AVG_CDF_WEIGHT_LEFT;
        int wt_tr = AVG_CDF_WEIGHT_TOP_RIGHT;
        if (tile_info->mi_col_end > (mi_col + mib_size))
          av2_avg_cdf_symbols(xd->tile_ctx, x->row_ctx + sb_col_in_tile,
                              wt_left, wt_tr);
        else
          av2_avg_cdf_symbols(xd->tile_ctx, x->row_ctx + sb_col_in_tile - 1,
                              wt_left, wt_tr);
      }
    }

    av2_set_cost_upd_freq(cpi, td, tile_info, mi_row, mi_col);
    xd->cur_frame_force_integer_mv = cm->features.cur_frame_force_integer_mv;
    x->source_variance = UINT_MAX;
    x->source_sad = UINT_MAX;
    x->source_sad_level = kMedSad;
    x->force_zeromv_skip_for_sb_nonrd = 0;
    td->mb.cb_coef_buff = av2_get_cb_coeff_buffer(cpi, mi_row, mi_col);
    av2_reset_refmv_bank(cm, xd, tile_info, mi_row, mi_col);

    const struct segmentation *const seg = &cm->seg;
    int seg_skip = 0;
    if (seg->enabled) {
      const uint8_t *const map =
          seg->update_map ? cpi->enc_seg.map : cm->last_frame_seg_map;
      const int segment_id =
          map ? get_segment_id(&cm->mi_params, map, sb_size, mi_row, mi_col)
              : 0;
      seg_skip = segfeature_active(seg, segment_id, SEG_LVL_SKIP);
    }

    BruActiveMode cur_sb_active_mode =
        enc_get_cur_sb_active_mode(cm, mi_col, mi_row);
    assert(xd->sbi->sb_active_mode == cur_sb_active_mode);
    if (cm->bridge_frame_info.is_bridge_frame) {
      CHROMA_REF_INFO chroma_ref_info;
      av2_reset_ptree_in_sbi(xd->sbi, xd->tree_type);
      xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)]->partition =
          PARTITION_NONE;
      set_chroma_ref_info(
          xd->tree_type, mi_row, mi_col, 0, cm->seq_params.sb_size,
          &chroma_ref_info,
          &xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)]->chroma_ref_info,
          BLOCK_INVALID, PARTITION_NONE, xd->plane[1].subsampling_x,
          xd->plane[1].subsampling_y);
      av2_set_offsets_without_segment_id(cpi, &tile_data->tile_info, &td->mb,
                                         mi_row, mi_col, cm->seq_params.sb_size,
                                         NULL);
      set_sb_mbmi_bru_mode(cm, xd, mi_col, mi_row, cm->seq_params.sb_size,
                           BRU_INACTIVE_SB);
      initialize_chroma_ref_info(mi_row, mi_col, cm->seq_params.sb_size,
                                 &xd->mi[0]->chroma_ref_info);
      bru_set_default_inter_mb_mode_info(cm, xd, xd->mi[0],
                                         cm->seq_params.sb_size);
      const int w = mi_size_wide[sb_size];
      const int h = mi_size_high[sb_size];
      const int x_inside_boundary = AVMMIN(w, cm->mi_params.mi_cols - mi_col);
      const int y_inside_boundary = AVMMIN(h, cm->mi_params.mi_rows - mi_row);
      bru_zero_sb_mvs(cm, -1, mi_row, mi_col, x_inside_boundary,
                      y_inside_boundary);
      av2_reset_entropy_context(xd, cm->seq_params.sb_size, av2_num_planes(cm));
      bridge_frame_decode_partition_sb(cpi, td, &tile_data->tile_info, mi_row,
                                       mi_col, cm->seq_params.sb_size);
    } else if (cm->bru.enabled && (cur_sb_active_mode != BRU_ACTIVE_SB)) {
      CHROMA_REF_INFO chroma_ref_info;
      av2_reset_ptree_in_sbi(xd->sbi, xd->tree_type);
      xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)]->partition =
          PARTITION_NONE;
      set_chroma_ref_info(xd->tree_type, mi_row, mi_col, 0,
                          cm->seq_params.sb_size, &chroma_ref_info,
                          &xd->sbi->ptree_root[av2_get_sdp_idx(xd->tree_type)]
                               ->chroma_ref_info,
                          BLOCK_INVALID, PARTITION_NONE,
                          xd->plane[1].subsampling_x,
                          xd->plane[1].subsampling_y);
      av2_set_offsets_without_segment_id(cpi, &tile_data->tile_info, &td->mb,
                                         mi_row, mi_col, cm->seq_params.sb_size,
                                         NULL);
      set_sb_mbmi_bru_mode(cm, xd, mi_col, mi_row, cm->seq_params.sb_size,
                           cur_sb_active_mode);
      initialize_chroma_ref_info(mi_row, mi_col, cm->seq_params.sb_size,
                                 &xd->mi[0]->chroma_ref_info);
      bru_set_default_inter_mb_mode_info(cm, xd, xd->mi[0],
                                         cm->seq_params.sb_size);
      const int w = mi_size_wide[sb_size];
      const int h = mi_size_high[sb_size];
      const int x_inside_boundary = AVMMIN(w, cm->mi_params.mi_cols - mi_col);
      const int y_inside_boundary = AVMMIN(h, cm->mi_params.mi_rows - mi_row);
      bru_zero_sb_mvs(cm, cm->bru.update_ref_idx, mi_row, mi_col,
                      x_inside_boundary, y_inside_boundary);
      if (cur_sb_active_mode == BRU_SUPPORT_SB) bru_copy_sb(cm, mi_col, mi_row);
      av2_reset_entropy_context(xd, cm->seq_params.sb_size,
                                av2_num_planes(cm));
    } else {
      x->tip_unit_hooks =
          av2_tip_memo_sb_begin(cm, xd->error_info, &td->tip_memo);
      encode_rd_sb(cpi, td, tile_data, &tok, &tok_chroma, mi_row, mi_col,
                   seg_skip);
      x->tip_unit_hooks = NULL;
    }

    if (tile_data->allow_update_cdf && row_mt_enabled &&
        (tile_info->mi_row_end > (mi_row + mib_size)) && decoupled == 0) {
      if (sb_cols_in_tile == 1)
        memcpy(x->row_ctx, xd->tile_ctx, sizeof(*xd->tile_ctx));
      else if (sb_col_in_tile >= 1)
        memcpy(x->row_ctx + sb_col_in_tile - 1, xd->tile_ctx,
               sizeof(*xd->tile_ctx));
    }

    row->tok = tok;
    row->tok_chroma = tok_chroma;
    row->next_sb_col = sb_col_in_tile + 1;
    sync_write_ptr(row_mt_sync, sb_row, sb_col_in_tile, sb_cols_in_tile);
    if (row_mt_enabled) {
      av2_row_mt_sched_notify_progress(cpi, row->tile_index, sb_row);
    }
    processed++;
  }

  row_mt_save_row_context(cpi, td, row);
  row->tok = tok;
  row->tok_chroma = tok_chroma;
  av2_row_mt_qos_finish_row();

  if (row->next_sb_col >= sb_cols_in_tile) {
    const int tile_mb_cols =
        (tile_info->mi_col_end - tile_info->mi_col_start + 2) >> 2;
    const int num_mb_rows_in_sb =
        ((1 << (cm->mib_size_log2 + MI_SIZE_LOG2)) + 8) >> 4;
    const int intra_sdp_enabled = is_sdp_enabled_in_keyframe(cm);
    TokenList row_record;
    row_record.start = row->start_tok;
    row_record.count = (unsigned int)(tok - row->start_tok);
    row_record.start_chroma = row->start_chroma;
    row_record.count_chroma = (unsigned int)(tok_chroma - row->start_chroma);
    if (intra_sdp_enabled) {
      assert((unsigned int)(tok_chroma - row->start_tok) <=
             get_token_alloc(num_mb_rows_in_sb, tile_mb_cols,
                             cm->mib_size_log2 + MI_SIZE_LOG2,
                             av2_num_planes(cm)));
    } else {
      assert((unsigned int)(tok - row->start_tok) <=
             get_token_alloc(num_mb_rows_in_sb, tile_mb_cols,
                             cm->mib_size_log2 + MI_SIZE_LOG2,
                             av2_num_planes(cm)));
    }
    row->tplist[row->tplist_row] = row_record;
    row_mt_publish_coarse_checkpoint(cpi, tile_data, row);
    return ROW_MT_SPAN_DONE;
  }
  return ROW_MT_SPAN_MORE;
}

/*!\brief Encode a tile
 *
 * \ingroup partition_search
 */
void av2_encode_tile(AV2_COMP *cpi, ThreadData *td, int tile_row,
                     int tile_col) {
  AV2_COMMON *const cm = &cpi->common;
  TileDataEnc *const this_tile =
      &cpi->tile_data[tile_row * cm->tiles.cols + tile_col];
  const TileInfo *const tile_info = &this_tile->tile_info;

  av2_inter_mode_data_init(this_tile);

  av2_zero_above_context(cm, &td->mb.e_mbd, tile_info->mi_col_start,
                         tile_info->mi_col_end, tile_row);
  av2_init_above_context(&cm->above_contexts, av2_num_planes(cm), tile_row,
                         &td->mb.e_mbd);

  if (cm->seq_params.enable_cfl_intra)
    av2_cfl_init(&td->mb.e_mbd.cfl, &cm->seq_params);

  av2_crc32c_calculator_init(
      &td->mb.txfm_search_info.mb_rd_record->crc_calculator);

  for (int mi_row = tile_info->mi_row_start; mi_row < tile_info->mi_row_end;
       mi_row += cm->mib_size) {
    av2_zero(td->mb.e_mbd.ref_mv_bank);

    av2_zero(td->mb.e_mbd.warp_param_bank);

    av2_encode_sb_row(cpi, td, tile_row, tile_col, mi_row);
  }
}

/*!\brief Break one frame into tiles and encode the tiles
 *
 * \ingroup partition_search
 *
 * \param[in]    cpi    Top-level encoder structure
 */
static AVM_INLINE void encode_tiles(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  int tile_col, tile_row;

  assert(IMPLIES(cpi->tile_data == NULL,
                 cpi->allocated_tiles < tile_cols * tile_rows));
  if (cpi->allocated_tiles < tile_cols * tile_rows) {
    av2_row_mt_mem_dealloc(cpi);
    av2_alloc_tile_data(cpi);
  }

  av2_init_tile_data(cpi);
  alloc_inter_modes_info_data(cm, &cpi->td.mb);
  av2_init_cyclic_refresh_counters(&cpi->td.mb);

  for (tile_row = 0; tile_row < tile_rows; ++tile_row) {
    for (tile_col = 0; tile_col < tile_cols; ++tile_col) {
      TileDataEnc *const this_tile =
          &cpi->tile_data[tile_row * cm->tiles.cols + tile_col];
      cpi->td.intrabc_used = 0;
      cpi->td.deltaq_used = 0;
      cpi->td.mb.e_mbd.tile_ctx = &this_tile->tctx;
      cpi->td.mb.palette_pixels = 0;
      av2_encode_tile(cpi, &cpi->td, tile_row, tile_col);
      cpi->palette_pixel_num += cpi->td.mb.palette_pixels;
      cpi->intrabc_used |= cpi->td.intrabc_used;
      cpi->deltaq_used |= cpi->td.deltaq_used;
    }
  }
  dealloc_inter_modes_info_data(&cpi->td.mb);
}

// Set the relative distance of a reference frame w.r.t. current frame
static AVM_INLINE void set_rel_frame_dist(
    const AV2_COMMON *const cm, RefFrameDistanceInfo *const ref_frame_dist_info,
    const int ref_frame_flags) {
  MV_REFERENCE_FRAME ref_frame;
  for (ref_frame = 0; ref_frame < INTER_REFS_PER_FRAME; ++ref_frame) {
    ref_frame_dist_info->ref_relative_dist[ref_frame] = 0;
    if (ref_frame_flags & (1 << ref_frame)) {
      if (cm->cur_frame->refs_restricted_status[ref_frame]) continue;
      int dist = av2_encoder_get_relative_dist(
          cm->cur_frame->ref_display_order_hint[ref_frame],
          cm->current_frame.display_order_hint);
      ref_frame_dist_info->ref_relative_dist[ref_frame] = dist;
    }
  }
}

static INLINE int refs_are_one_sided(const AV2_COMMON *cm) {
  assert(!frame_is_intra_only(cm));

  return (cm->ref_frames_info.num_past_refs == 0 &&
          cm->ref_frames_info.num_cur_refs == 0) ||
         cm->ref_frames_info.num_future_refs == 0;
}

static int check_skip_mode_enabled(AV2_COMP *const cpi) {
  AV2_COMMON *const cm = &cpi->common;

  av2_setup_skip_mode_allowed(cm);
  if (!cm->current_frame.skip_mode_info.skip_mode_allowed) return 0;

  // Turn off skip mode if the temporal distances of the reference pair to the
  // current frame are different by more than 1 frame.
  const int cur_offset = (int)cm->current_frame.display_order_hint;
  int ref_offset[2];
  get_skip_mode_ref_offsets(cm, ref_offset);
  const int cur_to_ref0 = abs(get_relative_dist(&cm->seq_params.order_hint_info,
                                                cur_offset, ref_offset[0]));
  const int cur_to_ref1 = abs(get_relative_dist(&cm->seq_params.order_hint_info,
                                                cur_offset, ref_offset[1]));
  if (abs(cur_to_ref0 - cur_to_ref1) > 1) return 0;

  // High Latency: Turn off skip mode if all refs are fwd.
  if (cpi->all_one_sided_refs && cpi->oxcf.gf_cfg.lag_in_frames > 0) return 0;

  const int ref_frame[2] = { cm->current_frame.skip_mode_info.ref_frame_idx_0,
                             cm->current_frame.skip_mode_info.ref_frame_idx_1 };
  assert(ref_frame[0] <= INTER_REFS_PER_FRAME &&
         ref_frame[1] <= INTER_REFS_PER_FRAME);
  if (!(cpi->common.ref_frame_flags & (1 << ref_frame[0])) ||
      !(cpi->common.ref_frame_flags & (1 << ref_frame[1])))
    return 0;

  return 1;
}

static AVM_INLINE void set_default_interp_skip_flags(
    const AV2_COMMON *cm, InterpSearchFlags *interp_search_flags) {
  const int num_planes = av2_num_planes(cm);
  interp_search_flags->default_interp_skip_flags =
      (num_planes == 1) ? INTERP_SKIP_LUMA_EVAL_CHROMA
                        : INTERP_SKIP_LUMA_SKIP_CHROMA;
}

#define TIP_COUNT_THRESHOLD 6
// This is an encoder-only function:
// Based on the statistics of the number of blocks coded in TIP mode in
// previous frames, a decision is made whether TIP mode should be enabled.
static AVM_INLINE int could_tip_mode_be_selected(AV2_COMP *const cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  const int cur_order_hint = cm->current_frame.display_order_hint;
  if (cm->bru.enabled) {
    if ((cm->tip_ref.ref_frame[0] == cm->bru.update_ref_idx) ||
        (cm->tip_ref.ref_frame[1] == cm->bru.update_ref_idx)) {
      return 0;
    }
  }

  if (cm->tip_ref.ref_frame[0] == NONE_FRAME ||
      cm->tip_ref.ref_frame[1] == NONE_FRAME)
    return 0;

  if (cm->cur_frame->refs_restricted_status[cm->tip_ref.ref_frame[0]] ||
      cm->cur_frame->refs_restricted_status[cm->tip_ref.ref_frame[1]])
    return 0;

  if (cm->has_both_sides_refs) return 1;
  if (cur_order_hint < INTER_REFS_PER_FRAME) return 1;

  if (cur_order_hint >= INTER_REFS_PER_FRAME) {
    const int mvs_rows = cm->mi_params.mi_rows;
    const int mvs_cols = cm->mi_params.mi_cols;
    const int mvs_total = mvs_rows * mvs_cols;

    for (int index = 0; index < INTER_REFS_PER_FRAME; ++index) {
      const int percent = (cpi->tip_mode_count[index] * 100) / mvs_total;
      if (percent >= TIP_COUNT_THRESHOLD) {
        return 1;
      }
    }
  }

  return 0;
}

#include "av2/encoder/lfmt.h"
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

void *av2_tip_enc_search_ctx_create(const AV2_COMMON *cm, int mvs_stride);
void av2_tip_enc_search_ctx_destroy(void *search_ctx);
void av2_setup_tip_frame_ctx(void *search_ctx, AV2_COMMON *cm, MACROBLOCKD *xd,
                             uint16_t **mc_buf, CONV_BUF_TYPE *tmp_conv_dst,
                             CalcSubpelParamsFunc calc_subpel_params_func,
                             int copy_refined_mvs);
void av2_tip_scale_motion_field_rows(AV2_COMMON *cm, int blk_row_start,
                                     int blk_row_end, int ref_frames_offset);
int av2_enc_tip_prepare_motion_field(AV2_COMMON *cm);
void av2_enc_tip_fill_smooth_motion_field(AV2_COMMON *cm);
void av2_enc_tip_finish_motion_field(AV2_COMMON *cm);
int av2_tip_motion_field_sb_geom(const AV2_COMMON *cm, int *mvs_rows,
                                 int *mvs_cols, int *sb_tmvp_size);
void av2_tip_process_motion_field_sb(AV2_COMMON *cm, int start_row,
                                     int end_row, int start_col, int end_col);

typedef struct TipWeightSlot {
  AV2_COMMON *cm;
  RefCntBuffer tip_ref_buf;
  DECLARE_ALIGNED(32, MACROBLOCKD, xd);
  CONV_BUF_TYPE *tmp_conv_dst;
  int *opfl_vxy_bufs;
  int16_t *opfl_gxy_bufs;
  uint16_t *opfl_dst_bufs;
  void *search_ctx;
} TipWeightSlot;

typedef struct TipWeightJob {
  AV2_COMP *cpi;
  const MACROBLOCKD *base_xd;
  TipWeightSlot *slots;
  int64_t sse[MAX_TIP_WTD_NUM];
  int next_wtd;
} TipWeightJob;

typedef struct TipWeightArg {
  TipWeightJob *job;
  int slot;
} TipWeightArg;

static void tip_weight_lfmt_qos(void) {
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

static int tip_weight_slot_init(TipWeightSlot *slot, AV2_COMP *cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  slot->cm = (AV2_COMMON *)avm_malloc(sizeof(*slot->cm));
  if (slot->cm == NULL) return 0;
  memcpy(slot->cm, cm, sizeof(*slot->cm));
  memset(&slot->tip_ref_buf, 0, sizeof(slot->tip_ref_buf));
  if (avm_alloc_frame_buffer_uncleared(
          &slot->tip_ref_buf.buf, cm->width, cm->height,
          cm->seq_params.subsampling_x, cm->seq_params.subsampling_y,
          cpi->oxcf.border_in_pixels, cm->features.byte_alignment, false)) {
    return 0;
  }
  slot->tip_ref_buf.frame_type = INTER_FRAME;
  slot->cm->tip_ref.tip_frame = &slot->tip_ref_buf;
  slot->tmp_conv_dst = (CONV_BUF_TYPE *)avm_memalign(
      32, MAX_SB_SIZE * MAX_SB_SIZE * sizeof(*slot->tmp_conv_dst));
  slot->opfl_vxy_bufs = (int *)avm_memalign(
      32, N_OF_OFFSETS * 4 * sizeof(*slot->opfl_vxy_bufs));
  slot->opfl_gxy_bufs = (int16_t *)avm_memalign(
      32, MAX_SB_SQUARE * 4 * sizeof(*slot->opfl_gxy_bufs));
  slot->opfl_dst_bufs = (uint16_t *)avm_memalign(
      32, MAX_SB_SQUARE * 2 * sizeof(*slot->opfl_dst_bufs));
  if (slot->tmp_conv_dst == NULL || slot->opfl_vxy_bufs == NULL ||
      slot->opfl_gxy_bufs == NULL || slot->opfl_dst_bufs == NULL) {
    return 0;
  }
  slot->search_ctx = av2_tip_enc_search_ctx_create(
      slot->cm, ROUND_POWER_OF_TWO(slot->cm->mi_params.mi_cols,
                                   TMVP_SHIFT_BITS));
  return slot->search_ctx != NULL;
}

static void tip_weight_slot_destroy(TipWeightSlot *slot) {
  if (slot == NULL) return;
  av2_tip_enc_search_ctx_destroy(slot->search_ctx);
  slot->search_ctx = NULL;
  avm_free(slot->tmp_conv_dst);
  avm_free(slot->opfl_vxy_bufs);
  avm_free(slot->opfl_gxy_bufs);
  avm_free(slot->opfl_dst_bufs);
  slot->tmp_conv_dst = NULL;
  slot->opfl_vxy_bufs = NULL;
  slot->opfl_gxy_bufs = NULL;
  slot->opfl_dst_bufs = NULL;
  avm_free(slot->cm);
  slot->cm = NULL;
  avm_free_frame_buffer(&slot->tip_ref_buf.buf);
  memset(&slot->tip_ref_buf, 0, sizeof(slot->tip_ref_buf));
}

static int tip_weight_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  tip_weight_lfmt_qos();
  TipWeightArg *const arg = (TipWeightArg *)arg1;
  TipWeightJob *const job = arg->job;
  TipWeightSlot *const slot = &job->slots[arg->slot];
  AV2_COMMON *const cm = slot->cm;
  const YV12_BUFFER_CONFIG *const source = job->cpi->source;
  for (;;) {
    const int idx =
        __atomic_fetch_add(&job->next_wtd, 1, __ATOMIC_RELAXED);
    if (idx >= MAX_TIP_WTD_NUM) break;
    cm->tip_global_wtd_index = (int8_t)idx;
    slot->xd = *job->base_xd;
    slot->xd.tmp_conv_dst = slot->tmp_conv_dst;
    slot->xd.opfl_vxy_bufs = slot->opfl_vxy_bufs;
    slot->xd.opfl_gxy_bufs = slot->opfl_gxy_bufs;
    slot->xd.opfl_dst_bufs = slot->opfl_dst_bufs;
    av2_setup_tip_frame_ctx(slot->search_ctx, cm, &slot->xd, NULL,
                            slot->tmp_conv_dst, av2_enc_calc_subpel_params,
                            0 /* copy_refined_mvs */);
    const YV12_BUFFER_CONFIG *const tip_buf = &slot->tip_ref_buf.buf;
    int64_t this_sse = avm_highbd_get_y_sse(source, tip_buf);
    this_sse += avm_highbd_sse(source->u_buffer, source->uv_stride,
                               tip_buf->u_buffer, tip_buf->uv_stride,
                               source->uv_width, source->uv_height);
    this_sse += avm_highbd_sse(source->v_buffer, source->uv_stride,
                               tip_buf->v_buffer, tip_buf->uv_stride,
                               source->uv_width, source->uv_height);
    job->sse[idx] = this_sse;
  }
  return 1;
}

static int tip_weighted_trial_parallel(AV2_COMP *cpi, int8_t *best_wtd_index) {
  AV2_COMMON *const cm = &cpi->common;
  const int nthreads = av2_lfmt_num_workers(cpi);
  if (nthreads <= 1) return 0;
  AVxWorker *const workers = av2_lfmt_pool_get(cpi, nthreads);
  if (workers == NULL) return 0;
  const size_t pixels = (size_t)cm->width * (size_t)cm->height;
  const size_t frame_bytes = pixels * 3 * 2;
  const size_t slot_bytes =
      frame_bytes + sizeof(AV2_COMMON) + sizeof(TipWeightSlot);
  const size_t budget = (size_t)64 << 20;
  int max_slots = (int)(budget / (slot_bytes ? slot_bytes : 1));
  if (max_slots < 2) return 0;
  if (max_slots > MAX_TIP_WTD_NUM) max_slots = MAX_TIP_WTD_NUM;
  int num_slots = AVMMIN(nthreads, max_slots);
  if (num_slots < 2) return 0;
  if (num_slots > MAX_NUM_THREADS) num_slots = MAX_NUM_THREADS;
  TipWeightSlot *const slots = (TipWeightSlot *)avm_memalign(
      32, (size_t)num_slots * sizeof(*slots));
  if (slots == NULL) return 0;
  memset(slots, 0, (size_t)num_slots * sizeof(*slots));
  int ok = 1;
  for (int i = 0; i < num_slots; ++i) {
    if (!tip_weight_slot_init(&slots[i], cpi)) {
      ok = 0;
      break;
    }
  }
  if (!ok) {
    for (int i = 0; i < num_slots; ++i) tip_weight_slot_destroy(&slots[i]);
    avm_free(slots);
    return 0;
  }
  TipWeightJob job;
  memset(&job, 0, sizeof(job));
  job.cpi = cpi;
  job.base_xd = &cpi->td.mb.e_mbd;
  job.slots = slots;
  for (int i = 0; i < MAX_TIP_WTD_NUM; ++i) job.sse[i] = INT64_MAX;
  const int n_aux = num_slots - 1;
  TipWeightArg args[MAX_NUM_THREADS];
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 0; i < n_aux; ++i) {
    args[i].job = &job;
    args[i].slot = i + 1;
    AVxWorker *const worker = &workers[i];
    worker->hook = tip_weight_worker_hook;
    worker->data1 = &args[i];
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  TipWeightArg main_arg;
  main_arg.job = &job;
  main_arg.slot = 0;
  tip_weight_worker_hook(&main_arg, NULL);
  for (int i = 0; i < n_aux; ++i) {
    if (!winterface->sync(&workers[i])) {
      assert(0 && "TIP weight trial worker failed");
    }
  }
  int64_t best_sse = INT64_MAX;
  int8_t best_idx = 0;
  for (int i = 0; i < MAX_TIP_WTD_NUM; ++i) {
    if (job.sse[i] < best_sse) {
      best_sse = job.sse[i];
      best_idx = (int8_t)i;
    }
  }
  *best_wtd_index = best_idx;
  for (int i = 0; i < num_slots; ++i) tip_weight_slot_destroy(&slots[i]);
  avm_free(slots);
  return 1;
}

static AVM_INLINE void decide_tip_setting_and_setup_tip_frame(AV2_COMP *cpi) {
  ThreadData *const td = &cpi->td;
  AV2_COMMON *const cm = &cpi->common;
  if (cm->features.tip_frame_mode) {
    void *const tip_search_ctx = av2_tip_enc_search_ctx_create(
        cm, ROUND_POWER_OF_TWO(cm->mi_params.mi_cols, TMVP_SHIFT_BITS));
    if (is_unequal_weighted_tip_allowed(cm)) {
      int8_t best_wtd_index = 0;
      if (!tip_weighted_trial_parallel(cpi, &best_wtd_index)) {
        int64_t best_sse = INT64_MAX;
        YV12_BUFFER_CONFIG *tip_frame_buf = &cm->tip_ref.tip_frame->buf;
        for (int8_t wtd_index = 0; wtd_index < MAX_TIP_WTD_NUM; wtd_index++) {
          cm->tip_global_wtd_index = wtd_index;
          av2_setup_tip_frame_ctx(tip_search_ctx, cm, &td->mb.e_mbd, NULL,
                                  td->mb.tmp_conv_dst,
                                  av2_enc_calc_subpel_params,
                                  0 /* copy_refined_mvs */);
          const int64_t this_sse =
              av2_enc_tip_sse(cpi, cpi->source, tip_frame_buf,
                              1 /* include_chroma */);
          if (this_sse < best_sse) {
            best_wtd_index = wtd_index;
            best_sse = this_sse;
          }
        }
      }
      cm->tip_global_wtd_index = best_wtd_index;
    } else {
      cm->tip_global_wtd_index = 0;
    }

    // TIP-first builds the reference frame after its search, if at all.
    if (!av2_tip_first_defer_ref(cpi))
      av2_enc_build_tip_frame(cpi, 0 /* copy_refined_mvs */);
    av2_tip_enc_search_ctx_destroy(tip_search_ctx);
  }
}

typedef struct TipScaleJob {
  AV2_COMMON *cm;
  int ref_frames_offset;
  int mvs_rows;
  int band_rows;
  int num_bands;
  int next_band;
} TipScaleJob;

static int tip_scale_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  tip_weight_lfmt_qos();
  TipScaleJob *const job = (TipScaleJob *)arg1;
  for (;;) {
    const int band =
        __atomic_fetch_add(&job->next_band, 1, __ATOMIC_RELAXED);
    if (band >= job->num_bands) break;
    const int start = band * job->band_rows;
    const int end = AVMMIN(start + job->band_rows, job->mvs_rows);
    if (start < end) {
      av2_tip_scale_motion_field_rows(job->cm, start, end,
                                      job->ref_frames_offset);
    }
  }
  return 1;
}

static void tip_scale_motion_field_parallel(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const int mvs_rows =
      ROUND_POWER_OF_TWO(cm->mi_params.mi_rows, TMVP_SHIFT_BITS);
  const int ref_frames_offset = cm->tip_ref.ref_frames_offset;
  if (mvs_rows <= 0) return;
  const int nthreads = av2_lfmt_num_workers(cpi);
  AVxWorker *workers = NULL;
  if (nthreads > 1) workers = av2_lfmt_pool_get(cpi, nthreads);
  if (nthreads <= 1 || workers == NULL || mvs_rows == 1) {
    av2_tip_scale_motion_field_rows(cm, 0, mvs_rows, ref_frames_offset);
    return;
  }
  int band_rows = (mvs_rows + nthreads * 3 - 1) / (nthreads * 3);
  if (band_rows < 1) band_rows = 1;
  const int num_bands = (mvs_rows + band_rows - 1) / band_rows;
  TipScaleJob job;
  memset(&job, 0, sizeof(job));
  job.cm = cm;
  job.ref_frames_offset = ref_frames_offset;
  job.mvs_rows = mvs_rows;
  job.band_rows = band_rows;
  job.num_bands = num_bands;
  job.next_band = 0;
  const int n_aux = AVMMIN(nthreads - 1, num_bands - 1);
  if (n_aux < 0) return;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 0; i < n_aux; ++i) {
    AVxWorker *const worker = &workers[i];
    worker->hook = tip_scale_worker_hook;
    worker->data1 = &job;
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  tip_scale_worker_hook(&job, NULL);
  for (int i = 0; i < n_aux; ++i) {
    if (!winterface->sync(&workers[i])) {
      assert(0 && "TIP motion-field scale worker failed");
    }
  }
}

typedef struct TipFillJob {
  AV2_COMMON *cm;
  int sb_rows;
  int sb_cols;
  int sb_tmvp_size;
  int mvs_rows;
  int mvs_cols;
  int num_sbs;
  int next_sb;
} TipFillJob;

static int tip_fill_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  tip_weight_lfmt_qos();
  TipFillJob *const job = (TipFillJob *)arg1;
  for (;;) {
    const int idx =
        __atomic_fetch_add(&job->next_sb, 1, __ATOMIC_RELAXED);
    if (idx >= job->num_sbs) break;
    const int sb_row_idx = idx / job->sb_cols;
    const int sb_col_idx = idx - sb_row_idx * job->sb_cols;
    const int start_row = sb_row_idx * job->sb_tmvp_size;
    const int end_row = AVMMIN(start_row + job->sb_tmvp_size, job->mvs_rows);
    const int start_col = sb_col_idx * job->sb_tmvp_size;
    const int end_col = AVMMIN(start_col + job->sb_tmvp_size, job->mvs_cols);
    av2_tip_process_motion_field_sb(job->cm, start_row, end_row, start_col,
                                    end_col);
  }
  return 1;
}

static void tip_fill_smooth_motion_field_parallel(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  if (!cm->features.allow_tip_hole_fill) return;
  int mvs_rows = 0;
  int mvs_cols = 0;
  int sb_tmvp_size = 0;
  if (!av2_tip_motion_field_sb_geom(cm, &mvs_rows, &mvs_cols,
                                    &sb_tmvp_size)) {
    av2_enc_tip_fill_smooth_motion_field(cm);
    return;
  }
  const int sb_rows = (mvs_rows + sb_tmvp_size - 1) / sb_tmvp_size;
  const int sb_cols = (mvs_cols + sb_tmvp_size - 1) / sb_tmvp_size;
  const int num_sbs = sb_rows * sb_cols;
  const int nthreads = av2_lfmt_num_workers(cpi);
  AVxWorker *workers = NULL;
  if (num_sbs > 1 && nthreads > 1) workers = av2_lfmt_pool_get(cpi, nthreads);
  if (num_sbs <= 1 || nthreads <= 1 || workers == NULL) {
    av2_enc_tip_fill_smooth_motion_field(cm);
    return;
  }
  TipFillJob job;
  memset(&job, 0, sizeof(job));
  job.cm = cm;
  job.sb_rows = sb_rows;
  job.sb_cols = sb_cols;
  job.sb_tmvp_size = sb_tmvp_size;
  job.mvs_rows = mvs_rows;
  job.mvs_cols = mvs_cols;
  job.num_sbs = num_sbs;
  job.next_sb = 0;
  const int n_aux = AVMMIN(nthreads - 1, num_sbs - 1);
  if (n_aux < 0) return;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 0; i < n_aux; ++i) {
    AVxWorker *const worker = &workers[i];
    worker->hook = tip_fill_worker_hook;
    worker->data1 = &job;
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  tip_fill_worker_hook(&job, NULL);
  for (int i = 0; i < n_aux; ++i) {
    if (!winterface->sync(&workers[i])) {
      assert(0 && "TIP motion-field fill worker failed");
    }
  }
}

static AVM_INLINE void av2_enc_setup_tip_frame(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  cm->tip_global_motion.as_int = 0;
  cm->tip_interp_filter = MULTITAP_SHARP;
  cm->tip_global_wtd_index = 0;

  if (cm->seq_params.enable_tip && could_tip_mode_be_selected(cpi)) {
    if (cm->features.allow_ref_frame_mvs &&
        (cm->has_both_sides_refs || cm->ref_frames_info.num_past_refs >= 2)) {
#if CONFIG_COLLECT_COMPONENT_TIMING
      start_timing(cpi, av2_enc_setup_tip_frame_time);
#endif
      if (av2_enc_tip_prepare_motion_field(cm)) {
        tip_scale_motion_field_parallel(cpi);
        tip_fill_smooth_motion_field_parallel(cpi);
        av2_enc_tip_finish_motion_field(cm);
        decide_tip_setting_and_setup_tip_frame(cpi);
      }
#if CONFIG_COLLECT_COMPONENT_TIMING
      end_timing(cpi, av2_enc_setup_tip_frame_time);
#endif
    } else {
      cm->features.tip_frame_mode = TIP_FRAME_DISABLED;
    }
  } else {
    cm->features.tip_frame_mode = TIP_FRAME_DISABLED;
  }

  if (cm->features.allow_ref_frame_mvs &&
      cm->features.tip_frame_mode == TIP_FRAME_DISABLED) {
    // TPL mvs at non-sampled locations will be filled after it is hole-filled
    // and smoothed.
    av2_fill_tpl_mvs_sample_gap(cm);
  }

  const int cur_order_hint = cm->current_frame.display_order_hint;
  if (!cm->has_both_sides_refs && cur_order_hint < INTER_REFS_PER_FRAME) {
    cpi->tip_mode_count[cur_order_hint] = 0;
  }
}

static void get_histogram(int32_t *hist, const YV12_BUFFER_CONFIG *buf,
                          int width, int height) {
  uint16_t *y_buf = buf->y_buffer;
  int stride = buf->y_stride;
  const int step = 2;
  for (int i = 0; i < height; i += step) {
    for (int j = 0; j < width; j += step) {
      hist[y_buf[j]]++;
    }
    y_buf += stride;
  }
}

typedef struct R5BawpHistCtx {
  const YV12_BUFFER_CONFIG *bufs[MAX_NUM_THREADS];
  int32_t *hists;
  int slot_offset;
  int num_values;
  int width;
  int height;
  int num_tasks;
} R5BawpHistCtx;

static int r5_bawp_hist_worker(void *data1, void *data2) {
  R5BawpHistCtx *const ctx = (R5BawpHistCtx *)data1;
  const int idx = (int)(intptr_t)data2;
  if (idx >= ctx->num_tasks) return 1;
  int32_t *const hist =
      ctx->hists + (size_t)(ctx->slot_offset + idx) * (size_t)ctx->num_values;
  memset(hist, 0, (size_t)ctx->num_values * sizeof(hist[0]));
  get_histogram(hist, ctx->bufs[idx], ctx->width, ctx->height);
  return 1;
}

// GOP-level BAWP pruning (sf->inter_sf.prune_bawp_by_gop_usage). Returns 1 if
// BAWP is to be turned off for the current frame: a frame at pyramid level
// >= 3 whose GOP's level-1 and level-2 frames used BAWP on average on at most
// half of their BAWP-eligible area. Intra and level-1 frames start a new GOP.
static int should_prune_bawp_by_gop_usage(AV2_COMP *const cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  const unsigned int level = cm->current_frame.pyramid_level;
  if (frame_is_intra_only(cm) || level == 1) {
    cpi->bawp_gop_usage[0] = cpi->bawp_gop_usage[1] = -1;
    return 0;
  }
  if (level < 3) return 0;
  if (cpi->bawp_gop_usage[0] < 0 || cpi->bawp_gop_usage[1] < 0) return 0;
  return cpi->bawp_gop_usage[0] + cpi->bawp_gop_usage[1] <= 1.0;
}

static int av2_set_on_bawp_picture_level(AV2_COMP *const cpi) {
  int enable_curr_pic_bawp = 0;
  assert(cpi->sf.inter_sf.enable_fast_bawp == 1);
  AV2_COMMON *const cm = &cpi->common;
  const YV12_BUFFER_CONFIG *source = cpi->source;

  const int num_values = 1 << cm->seq_params.bit_depth;
  const int width = source->y_width;
  const int height = source->y_height;
  const int step = 2;
  const int num_samples = width * height / (step * step);

  //----- get histogram diff threshold -----
  const double sample_thres =
      cm->features.allow_screen_content_tools ? 0.075 : 0.1;
  const int32_t hist_diff_thres = (int32_t)(sample_thres * num_samples);

  const YV12_BUFFER_CONFIG *ref_bufs[INTER_REFS_PER_FRAME];
  int num_refs = 0;
  for (MV_REFERENCE_FRAME rf = 0; rf < cm->ref_frames_info.num_total_refs;
       ++rf) {
    const RefCntBuffer *ref_buf = get_ref_frame_buf(cm, rf);
    if (ref_buf != NULL) {
      const int ref_width = ref_buf->mi_cols * MI_SIZE;
      const int ref_height = ref_buf->mi_rows * MI_SIZE;
      if (width == ref_width && height == ref_height) {
        ref_bufs[num_refs++] = &ref_buf->buf;
      }
    }
  }

  AVxWorker *workers = NULL;
  int nthreads = 0;
  r5_get_lfmt_workers(cpi, &workers, &nthreads);
  if (workers != NULL && nthreads > 1 && num_refs > 0) {
    int32_t *const hists = (int32_t *)avm_calloc(
        (size_t)nthreads * (size_t)num_values, sizeof(int32_t));
    if (hists != NULL) {
      R5BawpHistCtx ctx;
      memset(&ctx, 0, sizeof(ctx));
      ctx.hists = hists;
      ctx.num_values = num_values;
      ctx.width = width;
      ctx.height = height;
      int first_refs = num_refs < nthreads - 1 ? num_refs : nthreads - 1;
      ctx.bufs[0] = source;
      for (int j = 0; j < first_refs; ++j) {
        ctx.bufs[1 + j] = ref_bufs[j];
      }
      ctx.num_tasks = 1 + first_refs;
      ctx.slot_offset = 0;
      r5_run_lfmt_tasks(workers, ctx.num_tasks, r5_bawp_hist_worker, &ctx);
      const int32_t *const curr_hist = hists;
      int ref_idx = 0;
      int hit = 0;
      for (int j = 0; j < first_refs && !hit; ++j) {
        const int32_t *const ref_hist =
            hists + (size_t)(1 + j) * (size_t)num_values;
        int32_t diff_hist = 0;
        for (int i = 0; i < num_values; i++) {
          diff_hist += abs(curr_hist[i] - ref_hist[i]);
        }
        if (diff_hist > hist_diff_thres) {
          enable_curr_pic_bawp = 1;
          hit = 1;
        }
      }
      ref_idx = first_refs;
      while (!hit && ref_idx < num_refs) {
        const int batch_refs = (num_refs - ref_idx) < (nthreads - 1)
                                   ? (num_refs - ref_idx)
                                   : (nthreads - 1);
        for (int j = 0; j < batch_refs; ++j) {
          ctx.bufs[j] = ref_bufs[ref_idx + j];
        }
        ctx.num_tasks = batch_refs;
        ctx.slot_offset = 1;
        r5_run_lfmt_tasks(workers, ctx.num_tasks, r5_bawp_hist_worker, &ctx);
        for (int j = 0; j < batch_refs && !hit; ++j) {
          const int32_t *const ref_hist =
              hists + (size_t)(1 + j) * (size_t)num_values;
          int32_t diff_hist = 0;
          for (int i = 0; i < num_values; i++) {
            diff_hist += abs(curr_hist[i] - ref_hist[i]);
          }
          if (diff_hist > hist_diff_thres) {
            enable_curr_pic_bawp = 1;
            hit = 1;
          }
        }
        ref_idx += batch_refs;
      }
      avm_free(hists);
      return enable_curr_pic_bawp;
    }
  }

  int32_t *curr_hist;
  int32_t *ref_hist;
  CHECK_MEM_ERROR(cm, curr_hist, avm_calloc(num_values, sizeof(int32_t)));
  CHECK_MEM_ERROR(cm, ref_hist, avm_calloc(num_values, sizeof(int32_t)));

  // get histogram of the current picture
  get_histogram(curr_hist, source, width, height);

  for (int r = 0; r < num_refs; ++r) {
    memset(ref_hist, 0, sizeof(int32_t) * num_values);
    // get histogram of the reference picture
    get_histogram(ref_hist, ref_bufs[r], width, height);

    // get SAD of delta histogram
    int32_t diff_hist = 0;
    for (int i = 0; i < num_values; i++) {
      diff_hist += abs(curr_hist[i] - ref_hist[i]);
    }

    if (diff_hist > hist_diff_thres) {
      enable_curr_pic_bawp = 1;
      break;
    }
  }
  avm_free(curr_hist);
  avm_free(ref_hist);
  return enable_curr_pic_bawp;
}

/*!\brief Set the lossless flags for a frame before encoding it
 *
 * \ingroup high_level_algo
 */
void av2_set_lossless(AV2_COMP *cpi) {
  // NOTE lossless flags needs to be set before tcq_mode and parity_hiding are
  // set for a frame
  MACROBLOCKD *const xd = &cpi->td.mb.e_mbd;
  AV2_COMMON *const cm = &cpi->common;
  const CommonQuantParams *quant_params = &cm->quant_params;
  cm->features.has_lossless_segment = 0;
  cpi->enc_seg.has_lossless_segment = 0;
  const int max_seg_num =
      cm->seg.enable_ext_seg ? MAX_SEGMENTS : MAX_SEGMENTS_8;
  for (int i = 0; i < max_seg_num; ++i) {
    const int qindex =
        cm->seg.enabled ? av2_get_qindex(&cm->seg, i, quant_params->base_qindex,
                                         cm->seq_params.bit_depth)
                        : quant_params->base_qindex;
    xd->lossless[i] =
        qindex == 0 && cm->delta_q_info.delta_q_present_flag == 0 &&
        (quant_params->y_dc_delta_q + cm->seq_params.base_y_dc_delta_q <= 0) &&
        (quant_params->u_dc_delta_q + cm->seq_params.base_uv_dc_delta_q <= 0) &&
        (quant_params->v_dc_delta_q + cm->seq_params.base_uv_dc_delta_q <= 0) &&
        (quant_params->u_ac_delta_q + cm->seq_params.base_uv_ac_delta_q <= 0) &&
        (quant_params->v_ac_delta_q + cm->seq_params.base_uv_ac_delta_q <= 0);

    cm->features.lossless_segment[i] = xd->lossless[i];
    if (xd->lossless[i]) cm->features.has_lossless_segment = 1;

    if (xd->lossless[i]) cpi->enc_seg.has_lossless_segment = 1;
    xd->qindex[i] = qindex;
    if (xd->lossless[i]) {
      cpi->optimize_seg_arr[i] = NO_TRELLIS_OPT;
    } else {
      cpi->optimize_seg_arr[i] = cpi->sf.rd_sf.optimize_coefficients;
    }
  }

#if CONFIG_MIXED_LOSSLESS_ENCODE
  const int max_seg_num =
      cm->seg.enabled ? (cm->seg.enable_ext_seg ? MAX_SEGMENTS : MAX_SEGMENTS_8)
                      : 1;
  printf(" Encoder Segmentation QPS = ");
  for (int i = 0; i < max_seg_num; ++i) {
    printf(" %d ", xd->qindex[i]);
  }
  printf(" \n");
  printf(" Encoder lossless map = ");
  for (int i = 0; i < max_seg_num; ++i) {
    printf(" %d ", cm->features.lossless_segment[i]);
  }
  printf(" \n");
#endif  // CONFIG_MIXED_LOSSLESS_ENCODE

  cm->features.coded_lossless = is_coded_lossless(cm, xd);
  cm->features.all_lossless = cm->features.coded_lossless;
}

/*!\brief Set the tcq_mode for a frame before encoding it
 *
 * \ingroup high_level_algo
 */
void av2_set_frame_tcq_mode(AV2_COMP *cpi) {
  // NOTE tcq_mode needs to be set after lossless flags are set and before
  // parity_hiding is set for a frame
  AV2_COMMON *const cm = &cpi->common;
  if (cm->features.coded_lossless) {
    // Disable TCQ for lossless since TCQ may not be reversible
    cm->features.tcq_mode = 0;
  } else {
    if (cm->seq_params.enable_tcq >= TCQ_8ST_FR) {
      cm->features.tcq_mode =
          frame_is_intra_only(cm) || cm->current_frame.pyramid_level <= 1;
    } else {
      cm->features.tcq_mode = cm->seq_params.enable_tcq;
    }
  }
}

void av2_enc_setup_ph_frame(AV2_COMP *cpi) {
  // Note parity_hiding is to be set for a frame after lossless and tcq_mode
  // are set
  AV2_COMMON *const cm = &cpi->common;
  if (cm->features.coded_lossless || !cm->seq_params.enable_parity_hiding ||
      cm->features.tcq_mode)
    cm->features.allow_parity_hiding = false;
  else
    cm->features.allow_parity_hiding = true;
}

// Returns the distance in uint32_t values between rows of the frame hash
// buffers. The table fill reads the buffers column by column, 2 or more rows at
// a time. An odd multiple of 8 values ensures a 2-row step is an odd number of
// 64-byte cache lines, avoiding cache-set thrashing on power-of-2 widths.
static int get_intrabc_hash_stride(int width) {
  return ALIGN_POWER_OF_TWO(width, 3) | 8;
}

static void get_intrabc_hash_region(const YV12_BUFFER_CONFIG *source,
                                    const AV2_COMMON *cm,
                                    const IntraBCHashInfo *intrabc_hash_info,
                                    int table_idx, IntraBCHashRegion *region) {
  const int tile_cols = intrabc_hash_info->tile_cols_per_table;
  const int tile_rows = intrabc_hash_info->tile_rows_per_table;
  const int first_row = (table_idx / intrabc_hash_info->table_cols) * tile_rows;
  const int first_col = (table_idx % intrabc_hash_info->table_cols) * tile_cols;
  const int last_row = AVMMIN(first_row + tile_rows, cm->tiles.rows) - 1;
  const int last_col = AVMMIN(first_col + tile_cols, cm->tiles.cols) - 1;
  TileInfo first_tile;
  TileInfo last_tile;
  av2_tile_init(&first_tile, cm, first_row, first_col);
  av2_tile_init(&last_tile, cm, last_row, last_col);
  region->x_start = first_tile.mi_col_start * MI_SIZE;
  region->y_start = first_tile.mi_row_start * MI_SIZE;
  region->x_end = AVMMIN(last_tile.mi_col_end * MI_SIZE, source->y_crop_width);
  region->y_end = AVMMIN(last_tile.mi_row_end * MI_SIZE, source->y_crop_height);
}

static void compute_intrabc_hash_table_grid(const CommonTileParams *tiles,
                                            int *out_table_cols,
                                            int *out_table_rows,
                                            int *out_tile_cols_per_table,
                                            int *out_tile_rows_per_table) {
  int table_cols = tiles->cols;
  int table_rows = tiles->rows;
  while (table_cols * table_rows > MAX_INTRABC_HASH_TABLES) {
    if (table_cols >= table_rows) {
      table_cols = (table_cols + 1) / 2;
    } else {
      table_rows = (table_rows + 1) / 2;
    }
  }
  const int tile_cols_per_table = (tiles->cols + table_cols - 1) / table_cols;
  const int tile_rows_per_table = (tiles->rows + table_rows - 1) / table_rows;
  *out_tile_cols_per_table = tile_cols_per_table;
  *out_tile_rows_per_table = tile_rows_per_table;
  *out_table_cols =
      (tiles->cols + tile_cols_per_table - 1) / tile_cols_per_table;
  *out_table_rows =
      (tiles->rows + tile_rows_per_table - 1) / tile_rows_per_table;
}

static int get_max_intrabc_hash_size(const AV2_COMP *cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  const int sb_size = 1 << (cm->mib_size_log2 + MI_SIZE_LOG2);
  if ((frame_is_intra_only(cm) && cpi->sf.rt_sf.prune_intrabc_on_keyframe) ||
      (!frame_is_intra_only(cm) &&
       cpi->sf.inter_sf.skip_eval_intrabc_in_inter_frame == 2)) {
    return AVMMIN(block_size_wide[BLOCK_16X16], sb_size);
  }
  return AVMMIN(sb_size, MAX_INTRABC_HASH_BLOCK_SIZE);
}

static bool has_intrabc_hash_table_4x4(const AV2_COMMON *cm) {
  return block_size_wide[cm->mi_params.mi_alloc_bsize] <= 4;
}

bool av2_build_intrabc_hash_table(AV2_COMP *cpi, int table_idx) {
  const AV2_COMMON *const cm = &cpi->common;
  IntraBCHashInfo *const intrabc_hash_info = &cpi->td.mb.intrabc_hash_info;
  assert(intrabc_hash_info->tile_tables != NULL);
  assert(table_idx >= 0 && table_idx < intrabc_hash_info->num_tile_tables);
  uint32_t **const block_hash_values = intrabc_hash_info->frame_hash_buffer;
  const int pic_width = cpi->source->y_crop_width;
  const int pic_height = cpi->source->y_crop_height;
  if (pic_width != intrabc_hash_info->frame_hash_width ||
      pic_height != intrabc_hash_info->frame_hash_height) {
    return false;
  }
  const int hash_stride = get_intrabc_hash_stride(pic_width);
  IntraBCHashRegion region;
  get_intrabc_hash_region(cpi->source, cm, intrabc_hash_info, table_idx,
                          &region);
  hash_table *const table = &intrabc_hash_info->tile_tables[table_idx];

  uint32_t *const hash_4x4 =
      has_intrabc_hash_table_4x4(cm) ? block_hash_values[1] : NULL;
  if (!av2_generate_block_8x8_hash_value(intrabc_hash_info, cpi->source,
                                         &region, hash_4x4,
                                         block_hash_values[0], hash_stride)) {
    return false;
  }
  if (hash_4x4 != NULL && !av2_add_to_hash_map_by_row_with_precal_data(
                              table, hash_4x4, hash_stride, &region, 4)) {
    return false;
  }

  const int min_alloc_size = block_size_wide[cm->mi_params.mi_alloc_bsize];
  const int max_size = get_max_intrabc_hash_size(cpi);
  int src_idx = 0;
  for (int size = 8; size <= max_size; size *= 2) {
    if (size > 8) {
      av2_generate_block_hash_value(intrabc_hash_info, &region, size,
                                    block_hash_values[src_idx],
                                    block_hash_values[!src_idx], hash_stride);
      src_idx = !src_idx;
    }
    if (size >= min_alloc_size &&
        !av2_add_to_hash_map_by_row_with_precal_data(
            table, block_hash_values[src_idx], hash_stride, &region, size)) {
      return false;
    }
  }
  return true;
}

static void build_intrabc_hash_tables(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  IntraBCHashInfo *const intrabc_hash_info = &cpi->td.mb.intrabc_hash_info;
  const int pic_width = cpi->source->y_crop_width;
  const int pic_height = cpi->source->y_crop_height;
  const int hash_stride =
      pic_width > 0 ? get_intrabc_hash_stride(pic_width) : 0;
  const size_t elem_size = sizeof(*intrabc_hash_info->frame_hash_buffer[0]);
  bool error = pic_width <= 0 || pic_height <= 0 ||
               (size_t)hash_stride > SIZE_MAX / elem_size / (size_t)pic_height;
  const size_t needed_elems =
      error ? 0 : (size_t)hash_stride * (size_t)pic_height;
  int table_cols, table_rows, tile_cols_per_table, tile_rows_per_table;
  compute_intrabc_hash_table_grid(&cm->tiles, &table_cols, &table_rows,
                                  &tile_cols_per_table, &tile_rows_per_table);
  const int num_tables = table_cols * table_rows;

  // The second buffer is only needed for 4x4 hashes or sizes above 8x8.
  const bool needs_second_buffer =
      has_intrabc_hash_table_4x4(cm) || get_max_intrabc_hash_size(cpi) > 8;
  const int num_buffers = needs_second_buffer ? 2 : 1;
  if (!needs_second_buffer && intrabc_hash_info->frame_hash_buffer[1] != NULL) {
    avm_free(intrabc_hash_info->frame_hash_buffer[1]);
    intrabc_hash_info->frame_hash_buffer[1] = NULL;
    intrabc_hash_info->frame_hash_buffer_size[1] = 0;
  }

  for (int j = 0; j < num_buffers && !error; ++j) {
    if (intrabc_hash_info->frame_hash_buffer_size[j] < needed_elems) {
      avm_free(intrabc_hash_info->frame_hash_buffer[j]);
      intrabc_hash_info->frame_hash_buffer[j] =
          (uint32_t *)avm_malloc(elem_size * needed_elems);
      if (intrabc_hash_info->frame_hash_buffer[j] == NULL) {
        intrabc_hash_info->frame_hash_buffer_size[j] = 0;
        error = true;
        break;
      }
      intrabc_hash_info->frame_hash_buffer_size[j] = needed_elems;
    }
  }
  if (!error) {
    intrabc_hash_info->frame_hash_width = pic_width;
    intrabc_hash_info->frame_hash_height = pic_height;
  }

  av2_hash_table_init(intrabc_hash_info);
  if (error || !av2_hash_tables_create(intrabc_hash_info, num_tables)) {
    av2_hash_tables_destroy(intrabc_hash_info);
    avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                       "Error allocating intrabc_hash_table and buffers");
  }
  intrabc_hash_info->tile_cols_per_table = tile_cols_per_table;
  intrabc_hash_info->tile_rows_per_table = tile_rows_per_table;
  intrabc_hash_info->table_cols = table_cols;
  intrabc_hash_info->table_rows = table_rows;

  const int num_workers = AVMMIN(mt_info->num_workers, num_tables);
  if (!av2_build_intrabc_hash_tables_mt(cpi, num_workers)) {
    av2_hash_tables_destroy(intrabc_hash_info);
    avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                       "Error adding data to intrabc_hash_table");
  }
  if (!cpi->oxcf.kf_cfg.enable_intrabc_ext) {
    av2_hash_free_frame_buffers(intrabc_hash_info);
  }
}

/*!\brief Encoder setup(only for the current frame), encoding, and recontruction
 * for a single frame
 *
 * \ingroup high_level_algo
 */
static AVM_INLINE void encode_frame_internal(AV2_COMP *cpi) {
  ThreadData *const td = &cpi->td;
  MACROBLOCK *const x = &td->mb;
  AV2_COMMON *const cm = &cpi->common;
  CommonModeInfoParams *const mi_params = &cm->mi_params;
  FeatureFlags *const features = &cm->features;
  MACROBLOCKD *const xd = &x->e_mbd;
  RD_COUNTS *const rdc = &cpi->td.rd_counts;
  FrameProbInfo *const frame_probs = &cpi->frame_probs;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &mt_info->enc_row_mt;
  const AV2EncoderConfig *const oxcf = &cpi->oxcf;
  const DELTAQ_MODE deltaq_mode = oxcf->q_cfg.deltaq_mode;
  int i;

  // Whole-frame BRU skip frames emit no tile payload and run no in-loop
  // filters; skip the full-frame mode-info and tx_skip memset in non-RD mode.
  if (!(cpi->sf.rt_sf.use_nonrd_pickmode && cm->bru.enabled &&
        cm->bru.frame_inactive_flag)) {
    mi_params->setup_mi(mi_params);
  }

  set_mi_offsets(mi_params, xd, 0, 0, 0, 0);

  av2_zero(*td->counts);
  av2_zero(rdc->comp_pred_diff);
  av2_zero(rdc->tx_type_used);
  av2_zero(rdc->warped_used);
  av2_zero(rdc->seg_tmp_pred_cost);
  rdc->bawp_eligible_area = 0;
  rdc->bawp_used_area = 0;

  for (i = 0; i < CCSO_NUM_COMPONENTS; ++i) {
    cm->ccso_info.ccso_frame_flag = 0;
    cm->ccso_info.reuse_ccso[i] = 0;
    cm->ccso_info.sb_reuse_ccso[i] = 0;
    cm->ccso_info.ccso_ref_idx[i] = UINT8_MAX;
  }

  // Reset the flag.
  cpi->intrabc_used = 0;

  // The previous frame's 256x256 NONE map serves this frame; start a fresh
  // one for the next.
  uint8_t *const sb256_none_map = cpi->sb256_none_prev;
  cpi->sb256_none_prev = cpi->sb256_none_cur;
  cpi->sb256_none_cur = sb256_none_map;
  memset(cpi->sb256_none_cur, 0,
         (size_t)cpi->sb256_map_rows * cpi->sb256_map_stride);

  features->allow_intrabc &= (oxcf->kf_cfg.enable_intrabc);
  if (frame_is_intra_only(cm)) {
    // In real-time mode when global IntraBC is enabled on keyframes, skip the
    // second (local) IntraBC search pass on keyframes.
    if (cpi->sf.inter_sf.skip_eval_intrabc_in_inter_frame >= 1 &&
        features->allow_global_intrabc) {
      features->allow_local_intrabc = 0;
    }
  } else if (!oxcf->kf_cfg.enable_intrabc_ext ||
             cpi->sf.inter_sf.skip_eval_intrabc_in_inter_frame == 1) {
    features->allow_intrabc = 0;
    features->allow_local_intrabc = 0;
  }

  // Decide which motion modes to scan this frame
  // TODO(rachelbarker): Rework pruning into something more unified in phase 2

  if (cm->seq_params.seq_frame_motion_modes_present_flag) {
    int enabled_motion_modes = cm->seq_params.seq_enabled_motion_modes;

    if ((enabled_motion_modes & (1 << WARP_CAUSAL)) != 0 &&
        cpi->sf.inter_sf.prune_warped_prob_thresh > 0) {
      const FRAME_UPDATE_TYPE update_type =
          get_frame_update_type(&cpi->gf_group);
      if (frame_probs->warped_probs[update_type] <
          cpi->sf.inter_sf.prune_warped_prob_thresh)
        enabled_motion_modes &= ~(1 << WARP_CAUSAL);
    }

    features->enabled_motion_modes = enabled_motion_modes;

  } else {
    features->enabled_motion_modes = cm->seq_params.seq_enabled_motion_modes;
  }

  features->allow_warpmv_mode =
      (features->enabled_motion_modes & (1 << WARP_DELTA)) != 0;
  if (features->allow_warpmv_mode &&
      cpi->sf.inter_sf.prune_warpmv_prob_thresh > 0) {
    const FRAME_UPDATE_TYPE update_type = get_frame_update_type(&cpi->gf_group);
    if (frame_probs->warped_probs[update_type] <
        cpi->sf.inter_sf.prune_warpmv_prob_thresh) {
      features->allow_warpmv_mode = 0;
    }
  }

  const CommonQuantParams *quant_params = &cm->quant_params;

  // Fix delta q resolution for the moment
  cm->delta_q_info.delta_q_res = 0;
  if (cpi->oxcf.q_cfg.aq_mode != CYCLIC_REFRESH_AQ) {
    if (deltaq_mode == DELTA_Q_OBJECTIVE)
      cm->delta_q_info.delta_q_res = DEFAULT_DELTA_Q_RES_OBJECTIVE;
    else if (deltaq_mode == DELTA_Q_PERCEPTUAL)
      cm->delta_q_info.delta_q_res = DEFAULT_DELTA_Q_RES_PERCEPTUAL;
    // Set delta_q_present_flag before it is used for the first time
    cm->delta_q_info.delta_q_present_flag = deltaq_mode != NO_DELTA_Q;

    // Turn off cm->delta_q_info.delta_q_present_flag if objective delta_q
    // is used for ineligible frames. That effectively will turn off row_mt
    // usage. Note objective delta_q and tpl eligible frames are only altref
    // frames currently.
    const GF_GROUP *gf_group = &cpi->gf_group;
    if (cm->delta_q_info.delta_q_present_flag &&
        deltaq_mode == DELTA_Q_OBJECTIVE) {
      const int tpl_idx = gf_group->index;
      const int tpl_valid = cpi->oxcf.algo_cfg.enable_tpl_model &&
                            tpl_idx < MAX_TPL_FRAME_IDX &&
                            cpi->tpl_data.tpl_frame[tpl_idx].is_valid &&
                            is_frame_tpl_eligible(gf_group, tpl_idx);
      if (!tpl_valid) cm->delta_q_info.delta_q_present_flag = 0;
    }

    // Reset delta_q_used flag
    cpi->deltaq_used = 0;

    // update delta_q_present_flag and delta_lf_present_flag based on
    // base_qindex
    cm->delta_q_info.delta_q_present_flag &= quant_params->base_qindex > 0;
  }

  av2_frame_init_quantizer(cpi);
  av2_initialize_rd_consts(cpi);
  av2_set_sad_per_bit(cpi, &x->mv_costs, quant_params->base_qindex);

  if (!cpi->sf.rt_sf.use_nonrd_pickmode) {
    av2_reset_txk_skip_array(cm);
  }

  init_encode_frame_mb_context(cpi);
  set_default_interp_skip_flags(cm, &cpi->interp_search_flags);
  if (cm->prev_frame && cm->prev_frame->seg.enabled &&
      cm->mi_params.mi_rows == cm->prev_frame->mi_rows &&
      cm->mi_params.mi_cols == cm->prev_frame->mi_cols)
    cm->last_frame_seg_map = cm->prev_frame->seg_map;
  else
    cm->last_frame_seg_map = NULL;

  cpi->all_one_sided_refs =
      frame_is_intra_only(cm) ? 0 : refs_are_one_sided(cm);

  x->txfm_search_info.txb_split_count = 0;
#if CONFIG_SPEED_STATS
  x->txfm_search_info.tx_search_count = 0;
#endif  // CONFIG_SPEED_STATS

#if CONFIG_COLLECT_COMPONENT_TIMING
  start_timing(cpi, av2_compute_global_motion_time);
#endif
  av2_compute_global_motion_facade(cpi);

  // Called for every frame, so that the GOP state follows the coded frames.
  if (cpi->sf.inter_sf.prune_bawp_by_gop_usage &&
      should_prune_bawp_by_gop_usage(cpi))
    features->enable_bawp = 0;
  if (features->enable_bawp && cpi->sf.inter_sf.disable_bawp_non_boosted &&
      !frame_is_kf_gf_arf(cpi))
    features->enable_bawp = 0;
  if (features->enable_bawp && cpi->sf.inter_sf.enable_fast_bawp)
    features->enable_bawp = av2_set_on_bawp_picture_level(cpi);

#if CONFIG_COLLECT_COMPONENT_TIMING
  end_timing(cpi, av2_compute_global_motion_time);
#endif

#if CONFIG_COLLECT_COMPONENT_TIMING
  start_timing(cpi, av2_setup_motion_field_time);
#endif

  cm->tmvp_sample_step = 1;
  cm->tmvp_sample_stepl2 = 0;
  av2_setup_ref_frame_sides(cm);
  if (features->allow_ref_frame_mvs) {
    cm->tmvp_sample_step = -1;
    AVxWorker *mf_workers = NULL;
    int mf_nthreads = 0;
    r5_get_lfmt_workers(cpi, &mf_workers, &mf_nthreads);
    if (mf_workers != NULL) {
      av2_setup_motion_field_with_workers(cm, mf_workers, mf_nthreads);
    } else {
      av2_setup_motion_field(cm);
    }
    if (cm->tmvp_sample_step < 0) {
      cm->tmvp_sample_step = 1;
      cm->tmvp_sample_stepl2 = 0;
    }
  }
#if CONFIG_COLLECT_COMPONENT_TIMING
  end_timing(cpi, av2_setup_motion_field_time);
#endif

  const int sub_pu_qp_thr =
      SUB_PU_QTHR + (cm->seq_params.bit_depth - AVM_BITS_8) * SUB_PU_BD_FACTOR;
  if (cm->seq_params.enable_lf_sub_pu &&
      (cm->quant_params.base_qindex >= sub_pu_qp_thr) &&
      (cm->current_frame.frame_type == INTER_FRAME || frame_is_sframe(cm)) &&
      !cpi->sf.lpf_sf.disable_lf_sub_pu)
    cm->features.allow_lf_sub_pu = 1;
  else
    cm->features.allow_lf_sub_pu = 0;

  av2_enc_setup_tip_frame(cpi);

  // TIP-first: decide whether the normal encode runs at all.
  cpi->tip_first->skip_normal_encode = av2_tip_first_try(cpi);

  cm->lf.apply_deblocking_filter[0] = cpi->oxcf.tool_cfg.enable_deblocking;
  if (cm->lf.apply_deblocking_filter[0]) av2_loop_filter_frame_init(cm, 0, 1);

  cm->current_frame.skip_mode_info.skip_mode_flag =
      check_skip_mode_enabled(cpi) && cpi->oxcf.tool_cfg.enable_skip_mode;

  // Coded as TIP direct output: no tile encode and no statistics update.
  if (cpi->tip_first->skip_normal_encode) return;

  // The hash table is built only for a frame that runs its normal encode.
  if (!is_stat_generation_stage(cpi) &&
      !(cm->bru.enabled && cm->bru.frame_inactive_flag) &&
      !cm->bridge_frame_info.is_bridge_frame && av2_use_hash_me(cpi)) {
    build_intrabc_hash_tables(cpi);
  }

  if (cpi->sf.tx_sf.use_tx_result_cache) {
    if (td->tx_result_cache == NULL) {
      CHECK_MEM_ERROR(cm, td->tx_result_cache,
                      avm_calloc(1, sizeof(*td->tx_result_cache)));
    }
    x->txfm_search_info.tx_result_cache = td->tx_result_cache;
  } else {
    x->txfm_search_info.tx_result_cache = NULL;
  }

  r5_prepare_delta_q_cache(cpi);

  if (cpi->sf.tx_sf.use_tx_result_cache) {
    if (td->tx_result_cache == NULL) {
      CHECK_MEM_ERROR(cm, td->tx_result_cache,
                      avm_calloc(1, sizeof(*td->tx_result_cache)));
    }
    x->txfm_search_info.tx_result_cache = td->tx_result_cache;
  } else {
    x->txfm_search_info.tx_result_cache = NULL;
  }

  enc_row_mt->sync_read_ptr = av2_row_mt_sync_read_dummy;
  enc_row_mt->sync_write_ptr = av2_row_mt_sync_write_dummy;
  mt_info->row_mt_enabled = 0;

  if (oxcf->row_mt && (mt_info->num_workers >= 1)) {
    mt_info->row_mt_enabled = 1;
    enc_row_mt->sync_read_ptr = av2_row_mt_sync_read;
    enc_row_mt->sync_write_ptr = av2_row_mt_sync_write;
    av2_encode_tiles_row_mt(cpi);
  } else {
    if (AVMMIN(mt_info->num_workers, cm->tiles.cols * cm->tiles.rows) > 1) {
      av2_encode_tiles_mt(cpi);
    } else {
      if (cpi->sf.rt_sf.use_nonrd_partition) {
        cpi->td.pc_root = av2_alloc_pc_tree_node(
            SHARED_PART, 0, 0, cm->sb_size, cm->sb_size, NULL, PARTITION_NONE,
            0, 1, cm->seq_params.subsampling_x, cm->seq_params.subsampling_y);
      }
      encode_tiles(cpi);
      av2_free_pc_tree_recursive(cpi->td.pc_root, av2_num_planes(cm), 0, 0);
      cpi->td.pc_root = NULL;
    }
  }

  r5_release_delta_q_cache(cpi);

  // BAWP usage of the GOP's level-1 and level-2 frames, for its later frames.
  // A frame coded with BAWP off has no eligible area and counts as 0.
  if (cpi->sf.inter_sf.prune_bawp_by_gop_usage && !frame_is_intra_only(cm)) {
    const unsigned int level = cm->current_frame.pyramid_level;
    if (level == 1 || level == 2) {
      cpi->bawp_gop_usage[level - 1] =
          rdc->bawp_eligible_area > 0
              ? (double)rdc->bawp_used_area / (double)rdc->bawp_eligible_area
              : 0.0;
    }
  }

  // If intrabc is allowed but never selected, reset the allow_intrabc flag.
  if (features->allow_intrabc && !cpi->intrabc_used) {
    features->allow_intrabc = 0;
  }
  if (cm->delta_q_info.delta_q_present_flag && cpi->deltaq_used == 0) {
    cm->delta_q_info.delta_q_present_flag = 0;
  }

  if (cpi->oxcf.q_cfg.aq_mode == CYCLIC_REFRESH_AQ && cm->seg.enabled &&
      cm->seg.update_map) {
    cm->seg.temporal_update =
        (!frame_is_intra_only(cm) && cm->current_frame.frame_type != S_FRAME &&
         !cm->bru.enabled &&
         cm->features.primary_ref_frame != PRIMARY_REF_NONE &&
         cm->last_frame_seg_map != NULL &&
         rdc->seg_tmp_pred_cost[1] < rdc->seg_tmp_pred_cost[0])
            ? 1
            : 0;
  }

  // Set the transform size appropriately before bitstream creation
  features->tx_mode = select_tx_mode(cm, cpi->sf.tx_sf.tx_size_search_method);

  if (cpi->sf.tx_sf.tx_type_search.prune_tx_type_using_stats) {
    const FRAME_UPDATE_TYPE update_type = get_frame_update_type(&cpi->gf_group);

    for (i = 0; i < TX_SIZES_ALL; i++) {
      int sum = 0;
      int j;
      int left = 1024;

      for (j = 0; j < PRIMARY_TX_TYPES; j++)
        sum += cpi->td.rd_counts.tx_type_used[i][j];

      for (j = PRIMARY_TX_TYPES - 1; j >= 0; j--) {
        const int new_prob =
            sum ? 1024 * cpi->td.rd_counts.tx_type_used[i][j] / sum
                : (j ? 0 : 1024);
        int prob =
            (frame_probs->tx_type_probs[update_type][i][j] + new_prob) >> 1;
        left -= prob;
        if (j == 0) prob += left;
        frame_probs->tx_type_probs[update_type][i][j] = prob;
      }
    }
  }

  if (cpi->sf.inter_sf.prune_warped_prob_thresh > 0) {
    const FRAME_UPDATE_TYPE update_type = get_frame_update_type(&cpi->gf_group);
    int sum = 0;
    for (i = 0; i < 2; i++) sum += cpi->td.rd_counts.warped_used[i];
    const int new_prob = sum ? 128 * cpi->td.rd_counts.warped_used[1] / sum : 0;
    frame_probs->warped_probs[update_type] =
        (frame_probs->warped_probs[update_type] + new_prob) >> 1;
  }

  if (cpi->sf.inter_sf.prune_warpmv_prob_thresh > 0) {
    const FRAME_UPDATE_TYPE update_type = get_frame_update_type(&cpi->gf_group);
    int sum = 0;
    for (i = 0; i < 2; i++) sum += cpi->td.rd_counts.warped_used[i];
    const int new_prob = sum ? 128 * cpi->td.rd_counts.warped_used[1] / sum : 0;
    frame_probs->warped_probs[update_type] =
        (frame_probs->warped_probs[update_type] + new_prob) >> 1;
  }
}

/*!\brief Setup reference frame buffers and encode a frame
 *
 * \ingroup high_level_algo
 * \callgraph
 * \callergraph
 *
 * \param[in]    cpi    Top-level encoder structure
 */
void av2_encode_frame(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  CurrentFrame *const current_frame = &cm->current_frame;
  FeatureFlags *const features = &cm->features;
  const int num_planes = av2_num_planes(cm);
  // Indicates whether or not to use a default reduced set for ext-tx
  // rather than the potential full set of 16 transforms
  features->reduced_tx_set_used = cpi->oxcf.txfm_cfg.reduced_tx_type_set;
  if (features->reduced_tx_set_used == 0 &&
      cpi->sf.rt_sf.nonrd_reduced_inter_tx_set > 0 &&
      !frame_is_intra_only(cm) && cpi->oxcf.txfm_cfg.enable_flip_idtx) {
    features->reduced_tx_set_used = cpi->sf.rt_sf.nonrd_reduced_inter_tx_set;
  }

  if (cm->bru.enabled && features->all_lossless) {
    init_bru_params(cm);
    memset(cm->bru.active_mode_map, 2, sizeof(uint8_t) * cm->bru.total_units);
  }
  // Make sure segment_id is no larger than last_active_segid.
  if (cm->seg.enabled && cm->seg.update_map) {
    const int mi_rows = cm->mi_params.mi_rows;
    const int mi_cols = cm->mi_params.mi_cols;
    const int last_active_segid = cm->seg.last_active_segid;
    uint8_t *map = cpi->enc_seg.map;
    for (int mi_row = 0; mi_row < mi_rows; ++mi_row) {
      for (int mi_col = 0; mi_col < mi_cols; ++mi_col) {
        map[mi_col] = AVMMIN(map[mi_col], last_active_segid);
      }
      map += mi_cols;
    }
  }
  // av2_set_lossless(cpi, xd);
  // av2_init_quantizer(&cm->seq_params, &cpi->enc_quant_dequant_params, cm);

  av2_setup_frame_buf_refs(cm);
  enforce_max_ref_frames(cpi, &cm->ref_frame_flags);
  set_rel_frame_dist(cm, &cpi->ref_frame_dist_info, cm->ref_frame_flags);
  cpi->palette_pixel_num = 0;
#if CONFIG_MISMATCH_DEBUG
  mismatch_reset_frame(num_planes);
#else
  (void)num_planes;
#endif  // CONFIG_MISMATCH_DEBUG

  if (cpi->sf.hl_sf.frame_parameter_update) {
    RD_COUNTS *const rdc = &cpi->td.rd_counts;

    if (frame_is_intra_only(cm))
      current_frame->reference_mode = SINGLE_REFERENCE;
    else
      current_frame->reference_mode = REFERENCE_MODE_SELECT;

    features->interp_filter = SWITCHABLE;

    rdc->compound_ref_used_flag = 0;
    rdc->skip_mode_used_flag = 0;

    if (cm->seq_params.enable_opfl_refine == AVM_OPFL_REFINE_AUTO) {
      // Auto mode: encoder decides which refine type to use for each frame.
      // For now, set all frame to REFINE_SWITCHABLE. The search or heuristic
      // that encoder can use is left for future work.
      features->opfl_refine_type = REFINE_SWITCHABLE;
      if (cm->seq_params.enable_tip &&
          features->tip_frame_mode == TIP_FRAME_AS_OUTPUT) {
        features->opfl_refine_type = REFINE_ALL;
      }
    } else {
      // 0: REFINE_NONE, 1: REFINE_SWTICHABLE, 2: REFINE_ALL
      features->opfl_refine_type = cm->seq_params.enable_opfl_refine;
    }

    encode_frame_internal(cpi);

    if (current_frame->reference_mode == REFERENCE_MODE_SELECT) {
      // Use a flag that includes 4x4 blocks
      if (rdc->compound_ref_used_flag == 0) {
        current_frame->reference_mode = SINGLE_REFERENCE;
#if CONFIG_ENTROPY_STATS
        av2_zero(cpi->td.counts->comp_inter);
#endif  // CONFIG_ENTROPY_STATS
      }
    }
    // Re-check on the skip mode status as reference mode may have been
    // changed.
    SkipModeInfo *const skip_mode_info = &current_frame->skip_mode_info;
    if (frame_is_intra_only(cm)
        // This line should be added, however it will have stats change, can be
        // enabled as bug fix if confirmed.
        //        || current_frame->reference_mode == SINGLE_REFERENCE
    ) {
      skip_mode_info->skip_mode_allowed = 0;
      skip_mode_info->skip_mode_flag = 0;
    }
    if (skip_mode_info->skip_mode_flag && rdc->skip_mode_used_flag == 0)
      skip_mode_info->skip_mode_flag = 0;

    if (features->tx_mode == TX_MODE_SELECT &&
        cpi->td.mb.txfm_search_info.txb_split_count == 0)
      features->tx_mode = TX_MODE_LARGEST;
  } else {
    encode_frame_internal(cpi);
  }
}
