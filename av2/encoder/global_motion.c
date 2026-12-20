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

#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include <memory.h>
#include <math.h>
#include <assert.h>

#include "config/avm_dsp_rtcd.h"

#include "av2/encoder/global_motion.h"

#include "av2/common/convolve.h"
#include "av2/common/warped_motion.h"

#include "av2/encoder/segmentation.h"

// Border over which to compute the global motion
#define ERRORADV_BORDER 0

int av2_is_enough_erroradvantage(double best_erroradvantage, int params_cost) {
  return best_erroradvantage < erroradv_tr &&
         best_erroradvantage * params_cost < erroradv_prod_tr;
}

// Adds some offset to a global motion parameter and handles
// all of the necessary precision shifts, clamping, and
// zero-centering.
static int32_t add_param_offset(int param_index, int32_t param_value,
                                int32_t offset) {
  const int scale_vals[2] = { GM_TRANS_PREC_DIFF, GM_ALPHA_PREC_DIFF };
  const int clamp_vals[2] = { GM_TRANS_MAX, GM_ALPHA_MAX };
  // type of param: 0 - translation, 1 - affine
  const int param_type = (param_index < 2 ? 0 : 1);
  const int is_one_centered = (param_index == 2 || param_index == 5);

  // Make parameter zero-centered and offset the shift that was done to make
  // it compatible with the warped model
  param_value = (param_value - (is_one_centered << WARPEDMODEL_PREC_BITS)) >>
                scale_vals[param_type];
  // Add desired offset to the rescaled/zero-centered parameter
  param_value += offset;
  // Clamp the parameter so it does not overflow the number of bits allotted
  // to it in the bitstream
  param_value = (int32_t)clamp(param_value, -clamp_vals[param_type],
                               clamp_vals[param_type]);
  // Rescale the parameter to WARPEDMODEL_PRECISION_BITS so it is compatible
  // with the warped motion library
  param_value *= (1 << scale_vals[param_type]);

  // Undo the zero-centering step if necessary
  return param_value + (is_one_centered << WARPEDMODEL_PREC_BITS);
}

static void force_wmtype(WarpedMotionParams *wm, TransformationType wmtype) {
  switch (wmtype) {
    case IDENTITY:
      wm->wmmat[0] = 0;
      wm->wmmat[1] = 0;
      AVM_FALLTHROUGH_INTENDED;
    case TRANSLATION:
      wm->wmmat[2] = 1 << WARPEDMODEL_PREC_BITS;
      wm->wmmat[3] = 0;
      AVM_FALLTHROUGH_INTENDED;
    case ROTZOOM:
      wm->wmmat[4] = -wm->wmmat[3];
      wm->wmmat[5] = wm->wmmat[2];
      AVM_FALLTHROUGH_INTENDED;
    case AFFINE: wm->wmmat[6] = wm->wmmat[7] = 0; break;
    default: assert(0);
  }
  wm->wmtype = wmtype;
}

static INLINE int generic_sad_highbd(const uint16_t *const ref, int ref_stride,
                                     const uint16_t *const dst, int dst_stride,
                                     int p_width, int p_height) {
  // This function should only be called for patches smaller than
  // WARP_ERROR_BLOCK x WARP_ERROR_BLOCK. This keeps the number of pixels
  // small enough that we don't need a 64-bit accumulator
  assert(p_width <= WARP_ERROR_BLOCK && p_height <= WARP_ERROR_BLOCK);

  int sad = 0;
  for (int i = 0; i < p_height; ++i) {
    for (int j = 0; j < p_width; ++j) {
      sad += abs(dst[j + i * dst_stride] - ref[j + i * ref_stride]);
    }
  }
  return sad;
}

static INLINE int64_t highbd_warp_block_error(
    WarpedMotionParams *wm, const uint16_t *const ref, int ref_width,
    int ref_height, int ref_stride, const uint16_t *const dst, int dst_stride,
    int j, int i, int warp_w, int warp_h, int subsampling_x,
    int subsampling_y, int bd, uint16_t *tmp, ConvolveParams *conv_params) {
  av2_highbd_warp_plane(wm, ref, ref_width, ref_height, ref_stride, tmp, j, i,
                        warp_w, warp_h, WARP_ERROR_BLOCK, subsampling_x,
                        subsampling_y, bd, conv_params, NULL, 0, NULL);
  if (warp_w == WARP_ERROR_BLOCK && warp_h == WARP_ERROR_BLOCK) {
    return avm_highbd_sad32x32(tmp, WARP_ERROR_BLOCK,
                               dst + j + i * dst_stride, dst_stride);
  }
  return generic_sad_highbd(tmp, WARP_ERROR_BLOCK, dst + j + i * dst_stride,
                            dst_stride, warp_w, warp_h);
}

#if WARP_ERROR_BLOCK != 32
#error "Need to change SAD call size in highbd_segmented_frame_error"
#endif  // WARP_ERROR_BLOCK != 32
static int64_t highbd_segmented_frame_error(
    const uint16_t *const ref, int ref_stride, const uint16_t *const dst,
    int dst_stride, int p_width, int p_height, int bd, uint8_t *segment_map,
    int segment_map_stride, const GmActiveBlock *active_blocks,
    int num_active_blocks) {
  (void)bd;
  int patch_w, patch_h;
  const int error_bsize_w = AVMMIN(p_width, WARP_ERROR_BLOCK);
  const int error_bsize_h = AVMMIN(p_height, WARP_ERROR_BLOCK);
  int64_t sum_error = 0;
  if (active_blocks != NULL) {
    for (int b = 0; b < num_active_blocks; ++b) {
      const int j = active_blocks[b].x;
      const int i = active_blocks[b].y;
      patch_w = active_blocks[b].w;
      patch_h = active_blocks[b].h;
      if (patch_w == WARP_ERROR_BLOCK && patch_h == WARP_ERROR_BLOCK) {
        sum_error += avm_highbd_sad32x32(ref + j + i * ref_stride, ref_stride,
                                         dst + j + i * dst_stride, dst_stride);
      } else {
        sum_error += generic_sad_highbd(ref + j + i * ref_stride, ref_stride,
                                        dst + j + i * dst_stride, dst_stride,
                                        patch_w, patch_h);
      }
    }
    return sum_error;
  }
  for (int i = 0; i < p_height; i += WARP_ERROR_BLOCK) {
    for (int j = 0; j < p_width; j += WARP_ERROR_BLOCK) {
      int seg_x = j >> WARP_ERROR_BLOCK_LOG;
      int seg_y = i >> WARP_ERROR_BLOCK_LOG;
      // Only compute the error if this block contains inliers from the motion
      // model
      if (!segment_map[seg_y * segment_map_stride + seg_x]) continue;

      // avoid computing error into the frame padding
      patch_w = AVMMIN(error_bsize_w, p_width - j);
      patch_h = AVMMIN(error_bsize_h, p_height - i);

      if (patch_w == WARP_ERROR_BLOCK && patch_h == WARP_ERROR_BLOCK) {
        sum_error += avm_highbd_sad32x32(ref + j + i * ref_stride, ref_stride,
                                         dst + j + i * dst_stride, dst_stride);
      } else {
        sum_error += generic_sad_highbd(ref + j + i * ref_stride, ref_stride,
                                        dst + j + i * dst_stride, dst_stride,
                                        patch_w, patch_h);
      }
    }
  }
  return sum_error;
}

#if CONFIG_MULTITHREAD
// R48: intra-reference warp scoring. Large active-block lists are partitioned
// by pixel-area weight into worker ranges; each range uses private warp model
// copies and convolution scratch and reports an exact 64-bit partial total.
// A shared monotone total provides early cancellation for rejected models.
#define GM_WARP_PARALLEL_MIN_BLOCKS 128
static _Thread_local GmWarpPool *g_gm_warp_pool;

void av2_gm_set_warp_pool(GmWarpPool *pool) { g_gm_warp_pool = pool; }

typedef struct {
  const GmActiveBlock *blocks;
  int num_blocks;
  int phase;  // 0 = sampled every 4th block, 1 = remaining blocks
  int range_start[MAX_NUM_THREADS];
  int range_end[MAX_NUM_THREADS];
  int num_workers;
  WarpedMotionParams wm;
  const uint16_t *ref;
  int ref_width;
  int ref_height;
  int ref_stride;
  const uint16_t *dst;
  int dst_stride;
  int subsampling_x;
  int subsampling_y;
  int bd;
  int64_t limit;
  int64_t atomic_total;
  int stop;
  int64_t part_error[MAX_NUM_THREADS];
} GmWarpJob;

typedef struct {
  GmWarpJob *job;
  int tid;
} GmWarpWorkerArg;

static int gm_warp_worker_hook(void *data1, void *data2) {
  (void)data2;
  GmWarpWorkerArg *const arg = (GmWarpWorkerArg *)data1;
  GmWarpJob *const job = arg->job;
  const int tid = arg->tid;
  WarpedMotionParams local_wm = job->wm;
  DECLARE_ALIGNED(32, uint16_t, tmp[WARP_ERROR_BLOCK * WARP_ERROR_BLOCK]);
  ConvolveParams conv_params = get_conv_params(0, 0, job->bd);
  int64_t sum = 0;
  for (int b = job->range_start[tid]; b < job->range_end[tid]; ++b) {
    if (job->phase == 0 ? (b & 3) != 0 : (b & 3) == 0) continue;
    if (__atomic_load_n(&job->stop, __ATOMIC_ACQUIRE)) break;
    const int j = job->blocks[b].x;
    const int i = job->blocks[b].y;
    const int warp_w = AVMMIN(job->blocks[b].w, job->ref_width - j);
    const int warp_h = AVMMIN(job->blocks[b].h, job->ref_height - i);
    const int64_t block_error = highbd_warp_block_error(
        &local_wm, job->ref, job->ref_width, job->ref_height,
        job->ref_stride, job->dst, job->dst_stride, j, i, warp_w, warp_h,
        job->subsampling_x, job->subsampling_y, job->bd, tmp, &conv_params);
    sum += block_error;
    if (job->limit != INT64_MAX) {
      const int64_t prev =
          __atomic_fetch_add(&job->atomic_total, block_error,
                             __ATOMIC_RELAXED);
      if (block_error > job->limit ||
          prev > job->limit - block_error) {
        __atomic_store_n(&job->stop, 1, __ATOMIC_RELEASE);
        break;
      }
    }
  }
  job->part_error[tid] = sum;
  return 1;
}

static void gm_warp_partition(GmWarpJob *const job, const int phase,
                              const int nthreads) {
  int64_t total_weight = 0;
  for (int b = 0; b < job->num_blocks; ++b) {
    if (phase == 0 ? (b & 3) != 0 : (b & 3) == 0) continue;
    total_weight +=
        (int64_t)job->blocks[b].w * (int64_t)job->blocks[b].h;
  }
  int bounds[MAX_NUM_THREADS + 1];
  bounds[0] = 0;
  int t = 1;
  int64_t acc = 0;
  if (total_weight <= 0) total_weight = 1;
  for (int b = 0; b < job->num_blocks && t < nthreads; ++b) {
    if (phase == 0 ? (b & 3) != 0 : (b & 3) == 0) continue;
    acc += (int64_t)job->blocks[b].w * (int64_t)job->blocks[b].h;
    while (t < nthreads &&
           acc * (int64_t)nthreads >= total_weight * (int64_t)t) {
      bounds[t] = b + 1;
      ++t;
    }
  }
  while (t <= nthreads) {
    bounds[t] = job->num_blocks;
    ++t;
  }
  for (int i = 0; i <= nthreads; ++i) {
    if (bounds[i] > job->num_blocks) bounds[i] = job->num_blocks;
    if (i > 0 && bounds[i] < bounds[i - 1]) bounds[i] = bounds[i - 1];
  }
  for (int i = 0; i < nthreads; ++i) {
    job->range_start[i] = bounds[i];
    job->range_end[i] = bounds[i + 1];
  }
}

static int64_t gm_warp_run_phase(GmWarpPool *const pool, GmWarpJob *const job,
                                 const int phase, const int64_t base_total,
                                 const int64_t limit) {
  job->phase = phase;
  job->limit = limit;
  job->atomic_total = base_total;
  job->stop = 0;
  for (int i = 0; i < job->num_workers; ++i) job->part_error[i] = 0;
  gm_warp_partition(job, phase, job->num_workers);
  GmWarpWorkerArg args[MAX_NUM_THREADS];
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 1; i < job->num_workers; ++i) {
    args[i].job = job;
    args[i].tid = i;
    AVxWorker *const worker = &pool->workers[i - 1];
    worker->hook = gm_warp_worker_hook;
    worker->data1 = &args[i];
    worker->data2 = NULL;
    winterface->launch(worker);
  }
  args[0].job = job;
  args[0].tid = 0;
  gm_warp_worker_hook(&args[0], NULL);
  for (int i = 1; i < job->num_workers; ++i) {
    if (!winterface->sync(&pool->workers[i - 1])) {
      assert(0 && "GM warp worker failed");
    }
  }
  int64_t total = base_total;
  for (int i = 0; i < job->num_workers; ++i) total += job->part_error[i];
  if (limit != INT64_MAX &&
      (__atomic_load_n(&job->stop, __ATOMIC_ACQUIRE) || total > limit)) {
    return INT64_MAX;
  }
  return total;
}

static int64_t highbd_warp_error_parallel(
    GmWarpPool *const pool, WarpedMotionParams *const wm,
    const uint16_t *const ref, const int ref_width, const int ref_height,
    const int ref_stride, const uint16_t *const dst, const int dst_stride,
    const int subsampling_x, const int subsampling_y, const int bd,
    const int64_t best_error, const GmActiveBlock *const active_blocks,
    const int num_active_blocks) {
  GmWarpJob job;
  memset(&job, 0, sizeof(job));
  job.blocks = active_blocks;
  job.num_blocks = num_active_blocks;
  job.num_workers = AVMMIN(pool->num_workers, MAX_NUM_THREADS);
  job.wm = *wm;
  job.ref = ref;
  job.ref_width = ref_width;
  job.ref_height = ref_height;
  job.ref_stride = ref_stride;
  job.dst = dst;
  job.dst_stride = dst_stride;
  job.subsampling_x = subsampling_x;
  job.subsampling_y = subsampling_y;
  job.bd = bd;
  const int sampled =
      (num_active_blocks + 3) / 4;  // indices 0,4,8,...
  const int64_t sampled_limit = best_error;
  const int64_t partial_sum = gm_warp_run_phase(
      pool, &job, 0, 0, sampled_limit);
  if (partial_sum > best_error) return INT64_MAX;
  if (best_error < INT64_MAX / 6 &&
      partial_sum <= INT64_MAX / num_active_blocks && sampled > 0) {
    const int64_t estimated =
        partial_sum * num_active_blocks / sampled;
    if (estimated > best_error + best_error / 5) return INT64_MAX;
  }
  const int64_t total = gm_warp_run_phase(
      pool, &job, 1, partial_sum, best_error);
  if (total > best_error) return INT64_MAX;
  return total;
}
#endif  // CONFIG_MULTITHREAD

#if WARP_ERROR_BLOCK != 32
#error "Need to change SAD call size in highbd_warp_error"
#endif  // WARP_ERROR_BLOCK != 32
static int64_t highbd_warp_error(WarpedMotionParams *wm,
                                 const uint16_t *const ref, int ref_width,
                                 int ref_height, int ref_stride,
                                 const uint16_t *const dst, int dst_stride,
                                 int p_col, int p_row, int p_width,
                                 int p_height, int subsampling_x,
                                 int subsampling_y, int bd, int64_t best_error,
                                 uint8_t *segment_map, int segment_map_stride,
                                 GmActiveBlock *active_blocks,
                                 int num_active_blocks) {
  int64_t gm_sumerr = 0;
  const int error_bsize_w = AVMMIN(p_width, WARP_ERROR_BLOCK);
  const int error_bsize_h = AVMMIN(p_height, WARP_ERROR_BLOCK);
  DECLARE_ALIGNED(32, uint16_t, tmp[WARP_ERROR_BLOCK * WARP_ERROR_BLOCK]);

  ConvolveParams conv_params = get_conv_params(0, 0, bd);
  if (active_blocks != NULL && p_col == 0 && p_row == 0) {
#if CONFIG_MULTITHREAD
    GmWarpPool *const pool = g_gm_warp_pool;
    if (pool != NULL && pool->workers != NULL && pool->num_workers > 1 &&
        num_active_blocks >= GM_WARP_PARALLEL_MIN_BLOCKS) {
      int locked = 0;
      if (pool->lock == NULL) {
        locked = 1;
      } else if (pthread_mutex_trylock(pool->lock) == 0) {
        locked = 1;
      }
      if (locked) {
        const int64_t result = highbd_warp_error_parallel(
            pool, wm, ref, ref_width, ref_height, ref_stride, dst,
            dst_stride, subsampling_x, subsampling_y, bd, best_error,
            active_blocks, num_active_blocks);
        if (pool->lock != NULL) pthread_mutex_unlock(pool->lock);
        return result;
      }
    }
#endif
    const int two_pass = num_active_blocks >= 32;
    if (two_pass) {
      int64_t partial_sum = 0;
      int sampled = 0;
      for (int b = 0; b < num_active_blocks; b += 4) {
        const int j = active_blocks[b].x;
        const int i = active_blocks[b].y;
        const int warp_w = AVMMIN(active_blocks[b].w, ref_width - j);
        const int warp_h = AVMMIN(active_blocks[b].h, ref_height - i);
        const int64_t block_error = highbd_warp_block_error(
            wm, ref, ref_width, ref_height, ref_stride, dst, dst_stride, j, i,
            warp_w, warp_h, subsampling_x, subsampling_y, bd, tmp, &conv_params);
        partial_sum += block_error;
        sampled++;
        if (partial_sum > best_error) return INT64_MAX;
      }
      if (best_error < INT64_MAX / 6 &&
          partial_sum <= INT64_MAX / num_active_blocks) {
        const int64_t estimated = partial_sum * num_active_blocks / sampled;
        if (estimated > best_error + best_error / 5) return INT64_MAX;
      }
      gm_sumerr = partial_sum;
      for (int b = 0; b < num_active_blocks; b += 4) {
        for (int off = 1; off < 4 && b + off < num_active_blocks; ++off) {
          const int k = b + off;
          const int j = active_blocks[k].x;
          const int i = active_blocks[k].y;
          const int warp_w = AVMMIN(active_blocks[k].w, ref_width - j);
          const int warp_h = AVMMIN(active_blocks[k].h, ref_height - i);
          const int64_t block_error = highbd_warp_block_error(
              wm, ref, ref_width, ref_height, ref_stride, dst, dst_stride, j,
              i, warp_w, warp_h, subsampling_x, subsampling_y, bd, tmp,
              &conv_params);
          gm_sumerr += block_error;
          if (gm_sumerr > best_error) return INT64_MAX;
        }
      }
      return gm_sumerr;
    }
    for (int b = 0; b < num_active_blocks; ++b) {
      const int j = active_blocks[b].x;
      const int i = active_blocks[b].y;
      const int warp_w = AVMMIN(active_blocks[b].w, ref_width - j);
      const int warp_h = AVMMIN(active_blocks[b].h, ref_height - i);
      const int64_t block_error = highbd_warp_block_error(
          wm, ref, ref_width, ref_height, ref_stride, dst, dst_stride, j, i,
          warp_w, warp_h, subsampling_x, subsampling_y, bd, tmp, &conv_params);
      gm_sumerr += block_error;
      if (gm_sumerr > best_error) return INT64_MAX;
    }
    return gm_sumerr;
  }
  for (int i = p_row; i < p_row + p_height; i += WARP_ERROR_BLOCK) {
    for (int j = p_col; j < p_col + p_width; j += WARP_ERROR_BLOCK) {
      int seg_x = j >> WARP_ERROR_BLOCK_LOG;
      int seg_y = i >> WARP_ERROR_BLOCK_LOG;
      // Only compute the error if this block contains inliers from the motion
      // model
      if (!segment_map[seg_y * segment_map_stride + seg_x]) continue;
      // avoid warping extra 8x8 blocks in the padded region of the frame
      // when p_width and p_height are not multiples of WARP_ERROR_BLOCK
      const int warp_w = AVMMIN(error_bsize_w, p_col + ref_width - j);
      const int warp_h = AVMMIN(error_bsize_h, p_row + ref_height - i);
      av2_highbd_warp_plane(wm, ref, ref_width, ref_height, ref_stride, tmp, j,
                            i, warp_w, warp_h, WARP_ERROR_BLOCK, subsampling_x,
                            subsampling_y, bd, &conv_params, NULL, 0, NULL);

      if (warp_w == WARP_ERROR_BLOCK && warp_h == WARP_ERROR_BLOCK) {
        gm_sumerr += avm_highbd_sad32x32(tmp, WARP_ERROR_BLOCK,
                                         dst + j + i * dst_stride, dst_stride);
      } else {
        gm_sumerr +=
            generic_sad_highbd(tmp, WARP_ERROR_BLOCK, dst + j + i * dst_stride,
                               dst_stride, warp_w, warp_h);
      }

      if (gm_sumerr > best_error) return INT64_MAX;
    }
  }
  return gm_sumerr;
}

int64_t av2_segmented_frame_error(int bd, const uint16_t *ref, int stride,
                                  uint16_t *dst, int p_width, int p_height,
                                  int p_stride, uint8_t *segment_map,
                                  int segment_map_stride,
                                  const GmActiveBlock *active_blocks,
                                  int num_active_blocks) {
  return highbd_segmented_frame_error(ref, stride, dst, p_width, p_height,
                                      p_stride, bd, segment_map,
                                      segment_map_stride, active_blocks,
                                      num_active_blocks);
}

int64_t av2_warp_error(WarpedMotionParams *wm, int bd, const uint16_t *ref,
                       int width, int height, int stride, uint16_t *dst,
                       int p_col, int p_row, int p_width, int p_height,
                       int p_stride, int subsampling_x, int subsampling_y,
                       int64_t best_error, uint8_t *segment_map,
                       int segment_map_stride,
                       GmActiveBlock *active_blocks,
                       int num_active_blocks) {
  if (wm->wmtype <= AFFINE) {
    av2_reduce_warp_model(wm);
    av2_get_shear_params(wm, NULL);
  }

  return highbd_warp_error(wm, ref, width, height, stride, dst, p_col, p_row,
                           p_width, p_height, p_stride, subsampling_x,
                           subsampling_y, bd, best_error, segment_map,
                           segment_map_stride, active_blocks, num_active_blocks);
}

int64_t av2_refine_integerized_param(
    WarpedMotionParams *wm, TransformationType wmtype, int bd, uint16_t *ref,
    int r_width, int r_height, int r_stride, uint16_t *dst, int d_width,
    int d_height, int d_stride, int n_refinements, int64_t ref_frame_error,
    uint8_t *segment_map, int segment_map_stride,
    GmActiveBlock *active_blocks, int num_active_blocks,
    const struct scale_factors *sf) {
  static const int max_trans_model_params[TRANS_TYPES] = { 0, 2, 4, 6 };
  const int border = ERRORADV_BORDER;
  int i = 0, p;
  int n_params = max_trans_model_params[wmtype];
  int32_t *param_mat = wm->wmmat;
  int64_t step_error, best_error;
  int32_t step;
  int32_t *param;
  int32_t curr_param;
  int32_t best_param;

  force_wmtype(wm, wmtype);
  wm->wmtype = get_wmtype(wm);

  if (n_refinements == 0) {
    // Compute the maximum error value that will be accepted, so that
    // av2_warp_error can terminate early if it proves the model will not
    // be accepted.
    int64_t selection_threshold = (int64_t)lrint(ref_frame_error * erroradv_tr);
    return av2_warp_error(wm, bd, ref, r_width, r_height, r_stride,
                          dst + border * d_stride + border, d_stride, border,
                          border, d_width - 2 * border, d_height - 2 * border,
                          0, 0, selection_threshold, segment_map,
                          segment_map_stride, active_blocks, num_active_blocks);
  }

  // When refining, use a slightly higher threshold for the initial error
  // calculation - see comment above erroradv_early_tr for why.
  int64_t selection_threshold =
      (int64_t)lrint(ref_frame_error * erroradv_early_tr);
  best_error =
      av2_warp_error(wm, bd, ref, r_width, r_height, r_stride,
                     dst + border * d_stride + border, d_stride, border, border,
                     d_width - 2 * border, d_height - 2 * border, 0, 0,
                     selection_threshold, segment_map, segment_map_stride,
                     active_blocks, num_active_blocks);

  if (best_error > selection_threshold) {
    return INT64_MAX;
  }

  step = 1 << (n_refinements - 1);
  for (i = 0; i < n_refinements; i++, step >>= 1) {
    for (p = 0; p < n_params; ++p) {
      int step_dir = 0;
      param = param_mat + p;
      curr_param = *param;
      best_param = curr_param;
      // look to the left
      // Note: We have to use force_wmtype() to keep the proper symmetry for
      // ROTZOOM type models
      *param = add_param_offset(p, curr_param, -step);
      force_wmtype(wm, wmtype);
      step_error =
          av2_warp_error(wm, bd, ref, r_width, r_height, r_stride,
                         dst + border * d_stride + border, d_stride, border,
                         border, d_width - 2 * border, d_height - 2 * border, 0,
                         0, best_error, segment_map, segment_map_stride,
                         active_blocks, num_active_blocks);
      if (step_error < best_error) {
        best_error = step_error;
        best_param = *param;
        step_dir = -1;
      }

      // look to the right
      *param = add_param_offset(p, curr_param, step);
      force_wmtype(wm, wmtype);
      step_error =
          av2_warp_error(wm, bd, ref, r_width, r_height, r_stride,
                         dst + border * d_stride + border, d_stride, border,
                         border, d_width - 2 * border, d_height - 2 * border, 0,
                         0, best_error, segment_map, segment_map_stride,
                         active_blocks, num_active_blocks);
      if (step_error < best_error) {
        best_error = step_error;
        best_param = *param;
        step_dir = 1;
      }

      // look to the direction chosen above repeatedly until error increases
      // for the biggest step size
      while (step_dir) {
        *param = add_param_offset(p, best_param, step * step_dir);
        force_wmtype(wm, wmtype);
        step_error =
            av2_warp_error(wm, bd, ref, r_width, r_height, r_stride,
                           dst + border * d_stride + border, d_stride, border,
                           border, d_width - 2 * border, d_height - 2 * border,
                           0, 0, best_error, segment_map, segment_map_stride,
                           active_blocks, num_active_blocks);
        if (step_error < best_error) {
          best_error = step_error;
          best_param = *param;
        } else {
          step_dir = 0;
        }
      }

      // Restore best parameter value so far
      *param = best_param;
      force_wmtype(wm, wmtype);
    }
  }

  wm->wmtype = get_wmtype(wm);
  // Recompute shear params for the refined model
  av2_get_shear_params(wm, sf);
  return best_error;
}

#define FEAT_COUNT_TR 3
#define SEG_COUNT_TR 48
void av2_compute_feature_segmentation_map(uint8_t *segment_map, int width,
                                          int height, int frame_width,
                                          int frame_height, int *inliers,
                                          int num_inliers,
                                          GmActiveBlock *active_blocks,
                                          int *num_active_blocks) {
  int seg_count = 0;
  memset(segment_map, 0, sizeof(*segment_map) * width * height);

  for (int i = 0; i < num_inliers; i++) {
    int x = inliers[i * 2];
    int y = inliers[i * 2 + 1];
    int seg_x = x >> WARP_ERROR_BLOCK_LOG;
    int seg_y = y >> WARP_ERROR_BLOCK_LOG;
    segment_map[seg_y * width + seg_x] += 1;
  }

  const int emit_blocks = active_blocks != NULL && num_active_blocks != NULL;
  int count = 0;
  for (int i = 0; i < height; i++) {
    for (int j = 0; j < width; j++) {
      uint8_t feat_count = segment_map[i * width + j];
      uint8_t active = (feat_count >= FEAT_COUNT_TR);
      segment_map[i * width + j] = active;
      if (!active) continue;
      seg_count++;
      if (emit_blocks) {
        const int x = j << WARP_ERROR_BLOCK_LOG;
        const int y = i << WARP_ERROR_BLOCK_LOG;
        active_blocks[count].x = (uint16_t)x;
        active_blocks[count].y = (uint16_t)y;
        active_blocks[count].w =
            (uint8_t)AVMMIN(WARP_ERROR_BLOCK, frame_width - x);
        active_blocks[count].h =
            (uint8_t)AVMMIN(WARP_ERROR_BLOCK, frame_height - y);
        count++;
      }
    }
  }

  // If this motion does not make up a large enough portion of the frame,
  // use the unsegmented version of the error metric
  if (seg_count < SEG_COUNT_TR) {
    memset(segment_map, 1, width * height * sizeof(*segment_map));
    if (emit_blocks) {
      count = 0;
      for (int i = 0; i < height; i++) {
        const int y = i << WARP_ERROR_BLOCK_LOG;
        const uint8_t h =
            (uint8_t)AVMMIN(WARP_ERROR_BLOCK, frame_height - y);
        for (int j = 0; j < width; j++) {
          const int x = j << WARP_ERROR_BLOCK_LOG;
          active_blocks[count].x = (uint16_t)x;
          active_blocks[count].y = (uint16_t)y;
          active_blocks[count].w =
              (uint8_t)AVMMIN(WARP_ERROR_BLOCK, frame_width - x);
          active_blocks[count].h = h;
          count++;
        }
      }
    }
  }

  if (emit_blocks) *num_active_blocks = count;
}
