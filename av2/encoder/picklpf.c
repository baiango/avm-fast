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
#include <float.h>
#include <limits.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "config/avm_scale_rtcd.h"

#include "avm_dsp/avm_dsp_common.h"
#include "avm_dsp/psnr.h"
#include "avm_mem/avm_mem.h"
#include "avm_ports/mem.h"

#include "av2/common/av2_common_int.h"
#include "av2/common/av2_loopfilter.h"
#include "av2/common/quant_common.h"

#include "av2/encoder/av2_quantize.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/ethread.h"
#include "av2/encoder/picklpf.h"
#include "av2/common/thread_common.h"

static void yv12_copy_plane(const YV12_BUFFER_CONFIG *src_bc,
                            YV12_BUFFER_CONFIG *dst_bc, int plane) {
  switch (plane) {
    case AVM_PLANE_Y: avm_yv12_copy_y(src_bc, dst_bc); break;
    case AVM_PLANE_U: avm_yv12_copy_u(src_bc, dst_bc); break;
    case AVM_PLANE_V: avm_yv12_copy_v(src_bc, dst_bc); break;
    default: assert(plane >= AVM_PLANE_Y && plane <= AVM_PLANE_V); break;
  }
}

// Get sse between frames of a plane over active regions.
static AVM_INLINE int64_t
get_sse_plane_active_region(AV2_COMMON *const cm, const YV12_BUFFER_CONFIG *a,
                            const YV12_BUFFER_CONFIG *b, int plane) {
  int64_t err;

  if (cm->bru.enabled) {
    err = avm_get_sse_plane_available(
        a, b, plane, cm->bru.active_mode_map, cm->bru.unit_cols,
        cm->bru.unit_cols, cm->bru.unit_rows,
        1 << (cm->bru.unit_mi_size_log2 + MI_SIZE_LOG2 -
              (plane != AVM_PLANE_Y ? a->subsampling_x : 0)),
        1 << (cm->bru.unit_mi_size_log2 + MI_SIZE_LOG2 -
              (plane != AVM_PLANE_Y ? a->subsampling_y : 0)));
  } else {
    err = avm_get_sse_plane(a, b, plane);
  }
  return err;
}

static uint64_t sse_row(const uint16_t *s, const uint16_t *d, int width) {
  uint64_t row_sse = 0;
  int x = 0;
#if defined(__aarch64__)
  // Score 32 samples per iteration into two 32-bit widening square
  // accumulators. Each input is at most 12 bits, so the signed 16-bit
  // difference is exact and 4 squares per lane stay below 2^31 when a
  // block is reduced at most every 256 samples.
  while (x + 16 <= width) {
    const int x_end = AVMMIN(width, x + 256);
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    while (x + 32 <= x_end) {
      int16x8_t ds0 = vsubq_s16(
          vreinterpretq_s16_u16(vld1q_u16(s + x)),
          vreinterpretq_s16_u16(vld1q_u16(d + x)));
      int16x8_t ds1 = vsubq_s16(
          vreinterpretq_s16_u16(vld1q_u16(s + x + 8)),
          vreinterpretq_s16_u16(vld1q_u16(d + x + 8)));
      int16x8_t ds2 = vsubq_s16(
          vreinterpretq_s16_u16(vld1q_u16(s + x + 16)),
          vreinterpretq_s16_u16(vld1q_u16(d + x + 16)));
      int16x8_t ds3 = vsubq_s16(
          vreinterpretq_s16_u16(vld1q_u16(s + x + 24)),
          vreinterpretq_s16_u16(vld1q_u16(d + x + 24)));
      acc0 = vmlal_s16(acc0, vget_low_s16(ds0), vget_low_s16(ds0));
      acc1 = vmlal_s16(acc1, vget_high_s16(ds0), vget_high_s16(ds0));
      acc0 = vmlal_s16(acc0, vget_low_s16(ds1), vget_low_s16(ds1));
      acc1 = vmlal_s16(acc1, vget_high_s16(ds1), vget_high_s16(ds1));
      acc0 = vmlal_s16(acc0, vget_low_s16(ds2), vget_low_s16(ds2));
      acc1 = vmlal_s16(acc1, vget_high_s16(ds2), vget_high_s16(ds2));
      acc0 = vmlal_s16(acc0, vget_low_s16(ds3), vget_low_s16(ds3));
      acc1 = vmlal_s16(acc1, vget_high_s16(ds3), vget_high_s16(ds3));
      x += 32;
    }
    if (x + 16 <= x_end) {
      int16x8_t ds0 = vsubq_s16(
          vreinterpretq_s16_u16(vld1q_u16(s + x)),
          vreinterpretq_s16_u16(vld1q_u16(d + x)));
      int16x8_t ds1 = vsubq_s16(
          vreinterpretq_s16_u16(vld1q_u16(s + x + 8)),
          vreinterpretq_s16_u16(vld1q_u16(d + x + 8)));
      acc0 = vmlal_s16(acc0, vget_low_s16(ds0), vget_low_s16(ds0));
      acc1 = vmlal_s16(acc1, vget_high_s16(ds0), vget_high_s16(ds0));
      acc0 = vmlal_s16(acc0, vget_low_s16(ds1), vget_low_s16(ds1));
      acc1 = vmlal_s16(acc1, vget_high_s16(ds1), vget_high_s16(ds1));
      x += 16;
    }
    row_sse += (uint64_t)(vaddvq_s32(acc0) + vaddvq_s32(acc1));
  }
#endif
  for (; x < width; x++) {
    const int diff = (int)s[x] - (int)d[x];
    row_sse += (uint64_t)(diff * diff);
  }
  return row_sse;
}

static int64_t sse_plane_rows(const uint16_t *src, int src_stride,
                              const uint16_t *dst, int dst_stride, int width,
                              int y0, int y1) {
  int64_t total = 0;
  for (int y = y0; y < y1; y++) {
    total += (int64_t)sse_row(src + y * src_stride, dst + y * dst_stride,
                              width);
  }
  return total;
}

// Copy one row of the unfiltered plane into the backup while scoring the
// source error over the same samples. The accumulation schedule matches
// sse_row so the resulting SSE is identical.
static uint64_t sse_and_copy_row(const uint16_t *src, const uint16_t *cur,
                                 uint16_t *backup, int width) {
  uint64_t row_sse = 0;
  int x = 0;
#if defined(__aarch64__)
  while (x + 16 <= width) {
    const int x_end = AVMMIN(width, x + 1024);
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    while (x + 32 <= x_end) {
      const uint16x8_t c0 = vld1q_u16(cur + x);
      const uint16x8_t c1 = vld1q_u16(cur + x + 8);
      const uint16x8_t c2 = vld1q_u16(cur + x + 16);
      const uint16x8_t c3 = vld1q_u16(cur + x + 24);
      vst1q_u16(backup + x, c0);
      vst1q_u16(backup + x + 8, c1);
      vst1q_u16(backup + x + 16, c2);
      vst1q_u16(backup + x + 24, c3);
      const int16x8_t ds0 = vsubq_s16(
          vreinterpretq_s16_u16(vld1q_u16(src + x)),
          vreinterpretq_s16_u16(c0));
      const int16x8_t ds1 = vsubq_s16(
          vreinterpretq_s16_u16(vld1q_u16(src + x + 8)),
          vreinterpretq_s16_u16(c1));
      const int16x8_t ds2 = vsubq_s16(
          vreinterpretq_s16_u16(vld1q_u16(src + x + 16)),
          vreinterpretq_s16_u16(c2));
      const int16x8_t ds3 = vsubq_s16(
          vreinterpretq_s16_u16(vld1q_u16(src + x + 24)),
          vreinterpretq_s16_u16(c3));
      acc0 = vmlal_s16(acc0, vget_low_s16(ds0), vget_low_s16(ds0));
      acc1 = vmlal_s16(acc1, vget_high_s16(ds0), vget_high_s16(ds0));
      acc0 = vmlal_s16(acc0, vget_low_s16(ds1), vget_low_s16(ds1));
      acc1 = vmlal_s16(acc1, vget_high_s16(ds1), vget_high_s16(ds1));
      acc0 = vmlal_s16(acc0, vget_low_s16(ds2), vget_low_s16(ds2));
      acc1 = vmlal_s16(acc1, vget_high_s16(ds2), vget_high_s16(ds2));
      acc0 = vmlal_s16(acc0, vget_low_s16(ds3), vget_low_s16(ds3));
      acc1 = vmlal_s16(acc1, vget_high_s16(ds3), vget_high_s16(ds3));
      x += 32;
    }
    if (x + 16 <= x_end) {
      const uint16x8_t c0 = vld1q_u16(cur + x);
      const uint16x8_t c1 = vld1q_u16(cur + x + 8);
      vst1q_u16(backup + x, c0);
      vst1q_u16(backup + x + 8, c1);
      const int16x8_t ds0 = vsubq_s16(
          vreinterpretq_s16_u16(vld1q_u16(src + x)),
          vreinterpretq_s16_u16(c0));
      const int16x8_t ds1 = vsubq_s16(
          vreinterpretq_s16_u16(vld1q_u16(src + x + 8)),
          vreinterpretq_s16_u16(c1));
      acc0 = vmlal_s16(acc0, vget_low_s16(ds0), vget_low_s16(ds0));
      acc1 = vmlal_s16(acc1, vget_high_s16(ds0), vget_high_s16(ds0));
      acc0 = vmlal_s16(acc0, vget_low_s16(ds1), vget_low_s16(ds1));
      acc1 = vmlal_s16(acc1, vget_high_s16(ds1), vget_high_s16(ds1));
      x += 16;
    }
    row_sse += (uint64_t)vaddlvq_s32(acc0) + (uint64_t)vaddlvq_s32(acc1);
  }
#endif
  for (; x < width; x++) {
    const uint16_t c = cur[x];
    backup[x] = c;
    const int diff = (int)src[x] - (int)c;
    row_sse += (uint64_t)(diff * diff);
  }
  return row_sse;
}

#define LPF_SNAPSHOT_PARALLEL_MIN_PIXELS (256 * 256)

typedef struct {
  const uint16_t *src;
  const uint16_t *cur;
  uint16_t *bkp;
  int src_stride;
  int cur_stride;
  int bkp_stride;
  int shared;
  int crop_w;
  int copy_w;
  int copy_h;
  int y0;
  int y1;
  int64_t sse;
} SnapshotSseTask;

static int64_t snapshot_and_sse_plane_rows(const uint16_t *src, int src_stride,
                                           const uint16_t *cur, int cur_stride,
                                           uint16_t *bkp, int bkp_stride,
                                           int shared, int crop_w, int copy_w,
                                           int crop_h, int y0, int y1) {
  int64_t total = 0;
  for (int y = y0; y < y1; y++) {
    const uint16_t *srow = src + y * src_stride;
    const uint16_t *crow = cur + y * cur_stride;
    uint16_t *brow = bkp + y * bkp_stride;
    if (y < crop_h) {
      total += (int64_t)sse_and_copy_row(srow, crow, brow, shared);
      if (crop_w > shared) {
        total +=
            (int64_t)sse_row(srow + shared, crow + shared, crop_w - shared);
      }
      if (copy_w > shared) {
        memcpy(brow + shared, crow + shared,
               (size_t)(copy_w - shared) * sizeof(*brow));
      }
    } else {
      memcpy(brow, crow, (size_t)copy_w * sizeof(*brow));
    }
  }
  return total;
}

static int snapshot_sse_worker_hook(void *arg1, void *arg2) {
  (void)arg1;
  SnapshotSseTask *const t = (SnapshotSseTask *)arg2;
  t->sse = snapshot_and_sse_plane_rows(
      t->src, t->src_stride, t->cur, t->cur_stride, t->bkp, t->bkp_stride,
      t->shared, t->crop_w, t->copy_w, t->copy_h, t->y0, t->y1);
  return 1;
}

// Snapshot an unfiltered plane into backup while accumulating its active-region
// SSE against sd in the same pass.
static int64_t snapshot_and_sse_plane(const YV12_BUFFER_CONFIG *sd,
                                      const YV12_BUFFER_CONFIG *buf,
                                      YV12_BUFFER_CONFIG *backup, int plane,
                                      const AV2_COMP *cpi) {
  const uint16_t *src;
  int src_stride, crop_w, crop_h;
  const uint16_t *cur;
  int cur_stride;
  uint16_t *bkp;
  int bkp_stride;
  int copy_w, copy_h;
  switch (plane) {
    case AVM_PLANE_Y:
      src = sd->y_buffer;
      src_stride = sd->y_stride;
      crop_w = sd->y_crop_width;
      crop_h = sd->y_crop_height;
      cur = buf->y_buffer;
      cur_stride = buf->y_stride;
      bkp = backup->y_buffer;
      bkp_stride = backup->y_stride;
      copy_w = buf->y_width;
      copy_h = buf->y_height;
      break;
    case AVM_PLANE_U:
      src = sd->u_buffer;
      src_stride = sd->uv_stride;
      crop_w = sd->uv_crop_width;
      crop_h = sd->uv_crop_height;
      cur = buf->u_buffer;
      cur_stride = buf->uv_stride;
      bkp = backup->u_buffer;
      bkp_stride = backup->uv_stride;
      copy_w = buf->uv_width;
      copy_h = buf->uv_height;
      break;
    case AVM_PLANE_V:
      src = sd->v_buffer;
      src_stride = sd->uv_stride;
      crop_w = sd->uv_crop_width;
      crop_h = sd->uv_crop_height;
      cur = buf->v_buffer;
      cur_stride = buf->uv_stride;
      bkp = backup->v_buffer;
      bkp_stride = backup->uv_stride;
      copy_w = buf->uv_width;
      copy_h = buf->uv_height;
      break;
    default:
      assert(plane >= AVM_PLANE_Y && plane <= AVM_PLANE_V);
      return 0;
  }
  const int shared = AVMMIN(crop_w, copy_w);
  const int num_workers = cpi != NULL ? cpi->mt_info.num_workers : 0;
  if (cpi != NULL && num_workers > 1 && cpi->mt_info.workers != NULL &&
      !cpi->common.bru.enabled &&
      (int64_t)copy_w * copy_h >= LPF_SNAPSHOT_PARALLEL_MIN_PIXELS) {
    int active = AVMMIN(num_workers, copy_h);
    if (active > MAX_NUM_THREADS) active = MAX_NUM_THREADS;
    if (active > 1) {
      SnapshotSseTask tasks[MAX_NUM_THREADS];
      AVxWorker *const workers = cpi->mt_info.workers;
      const AVxWorkerInterface *const winterface = avm_get_worker_interface();
      for (int i = 0; i < active; ++i) {
        SnapshotSseTask *const t = &tasks[i];
        t->src = src;
        t->cur = cur;
        t->bkp = bkp;
        t->src_stride = src_stride;
        t->cur_stride = cur_stride;
        t->bkp_stride = bkp_stride;
        t->shared = shared;
        t->crop_w = crop_w;
        t->copy_w = copy_w;
        t->copy_h = copy_h;
        t->y0 = (i * copy_h) / active;
        t->y1 = ((i + 1) * copy_h) / active;
        t->sse = 0;
        workers[i].hook = snapshot_sse_worker_hook;
        workers[i].data1 = NULL;
        workers[i].data2 = t;
      }
      for (int i = 1; i < active; ++i) {
        winterface->launch(&workers[i]);
      }
      winterface->execute(&workers[0]);
      for (int i = 0; i < active; ++i) {
        winterface->sync(&workers[i]);
      }
      int64_t total = 0;
      for (int i = 0; i < active; ++i) total += tasks[i].sse;
      return total;
    }
  }
  return snapshot_and_sse_plane_rows(src, src_stride, cur, cur_stride, bkp,
                                     bkp_stride, shared, crop_w, copy_w,
                                     copy_h, 0, copy_h);
}

static int64_t sse_and_restore_plane(const uint16_t *src, int src_stride,
                                     int crop_w, int crop_h, uint16_t *dst,
                                     int dst_stride, const uint16_t *backup,
                                     int backup_stride, int copy_w,
                                     int copy_h, int64_t abort_bound,
                                     int64_t *lower_bound, int *aborted) {
  int64_t total_sse = 0;
  int stopped = 0;
  for (int y = 0; y < copy_h; y++) {
    if (y < crop_h && !stopped) {
      total_sse +=
          (int64_t)sse_row(src + y * src_stride, dst + y * dst_stride, crop_w);
      if (abort_bound >= 0 && total_sse >= abort_bound) stopped = 1;
    }
    memcpy(dst + y * dst_stride, backup + y * backup_stride,
           copy_w * sizeof(*dst));
  }
  if (lower_bound != NULL) *lower_bound = total_sse;
  if (aborted != NULL) *aborted = stopped;
  return stopped ? abort_bound : total_sse;
}

typedef struct {
  const uint16_t *src;
  int src_stride;
  uint16_t *dst;
  int dst_stride;
  const uint16_t *backup;
  int backup_stride;
  int crop_w;
  int crop_h;
  int copy_w;
  int copy_h;
  int scale_vert;
} DeblockPlaneView;

static void get_deblock_plane_view(const YV12_BUFFER_CONFIG *sd,
                                   YV12_BUFFER_CONFIG *buf,
                                   const YV12_BUFFER_CONFIG *backup, int plane,
                                   DeblockPlaneView *v) {
  memset(v, 0, sizeof(*v));
  switch (plane) {
    case AVM_PLANE_Y:
      v->src = sd->y_buffer;
      v->src_stride = sd->y_stride;
      v->dst = buf->y_buffer;
      v->dst_stride = buf->y_stride;
      v->backup = backup->y_buffer;
      v->backup_stride = backup->y_stride;
      v->crop_w = sd->y_crop_width;
      v->crop_h = sd->y_crop_height;
      v->copy_w = backup->y_width;
      v->copy_h = backup->y_height;
      v->scale_vert = 0;
      break;
    case AVM_PLANE_U:
      v->src = sd->u_buffer;
      v->src_stride = sd->uv_stride;
      v->dst = buf->u_buffer;
      v->dst_stride = buf->uv_stride;
      v->backup = backup->u_buffer;
      v->backup_stride = backup->uv_stride;
      v->crop_w = sd->uv_crop_width;
      v->crop_h = sd->uv_crop_height;
      v->copy_w = backup->uv_width;
      v->copy_h = backup->uv_height;
      v->scale_vert = 1;
      break;
    case AVM_PLANE_V:
      v->src = sd->v_buffer;
      v->src_stride = sd->uv_stride;
      v->dst = buf->v_buffer;
      v->dst_stride = buf->uv_stride;
      v->backup = backup->v_buffer;
      v->backup_stride = backup->uv_stride;
      v->crop_w = sd->uv_crop_width;
      v->crop_h = sd->uv_crop_height;
      v->copy_w = backup->uv_width;
      v->copy_h = backup->uv_height;
      v->scale_vert = 1;
      break;
    default: assert(plane >= AVM_PLANE_Y && plane <= AVM_PLANE_V); break;
  }
}

static void restore_plane_rows(uint16_t *dst, int dst_stride,
                               const uint16_t *backup, int backup_stride,
                               int copy_w, int copy_h) {
  for (int y = 0; y < copy_h; y++) {
    memcpy(dst + y * dst_stride, backup + y * backup_stride,
           copy_w * sizeof(*dst));
  }
}

// Score a finalized row band and release its backup rows in the same pass.
// The destination row is consumed by sse_row before the backup overwrites it.
static int64_t sse_and_restore_plane_rows(
    const uint16_t *src, int src_stride, uint16_t *dst, int dst_stride,
    const uint16_t *backup, int backup_stride, int crop_w, int copy_w, int y0,
    int y1) {
  int64_t total = 0;
  for (int y = y0; y < y1; ++y) {
    total += (int64_t)sse_row(src + y * src_stride, dst + y * dst_stride,
                              crop_w);
    memcpy(dst + y * dst_stride, backup + y * backup_stride,
           copy_w * sizeof(*dst));
  }
  return total;
}

// Compute SSE over the active plane and restore the unfiltered pixels from
// backup in one row-wise pass.
static int64_t get_sse_and_restore_plane_active(
    const YV12_BUFFER_CONFIG *sd, YV12_BUFFER_CONFIG *buf,
    const YV12_BUFFER_CONFIG *backup, int plane, int64_t abort_bound,
    int64_t *lower_bound, int *aborted) {
  switch (plane) {
    case AVM_PLANE_Y:
      return sse_and_restore_plane(
          sd->y_buffer, sd->y_stride, sd->y_crop_width, sd->y_crop_height,
          buf->y_buffer, buf->y_stride, backup->y_buffer, backup->y_stride,
          backup->y_width, backup->y_height, abort_bound, lower_bound,
          aborted);
    case AVM_PLANE_U:
      return sse_and_restore_plane(
          sd->u_buffer, sd->uv_stride, sd->uv_crop_width, sd->uv_crop_height,
          buf->u_buffer, buf->uv_stride, backup->u_buffer, backup->uv_stride,
          backup->uv_width, backup->uv_height, abort_bound, lower_bound,
          aborted);
    case AVM_PLANE_V:
      return sse_and_restore_plane(
          sd->v_buffer, sd->uv_stride, sd->uv_crop_width, sd->uv_crop_height,
          buf->v_buffer, buf->uv_stride, backup->v_buffer, backup->uv_stride,
          backup->uv_width, backup->uv_height, abort_bound, lower_bound,
          aborted);
    default:
      assert(plane >= AVM_PLANE_Y && plane <= AVM_PLANE_V);
      return 0;
  }
}

// Score and restore rows in order until the abort bound is reached. When a
// bounded trial rejects, the rejected prefix (including the stopping row) is
// restored here and the untouched suffix begins at *restore_from.
static int64_t sse_and_restore_prefix_plane(
    const uint16_t *src, int src_stride, int crop_w, int crop_h, uint16_t *dst,
    int dst_stride, const uint16_t *backup, int backup_stride, int copy_w,
    int copy_h, int64_t abort_bound, int64_t *lower_bound, int *aborted,
    int *restore_from) {
  int64_t total_sse = 0;
  int stopped = 0;
  int y = 0;
  for (; y < copy_h; ++y) {
    if (y < crop_h) {
      total_sse +=
          (int64_t)sse_row(src + y * src_stride, dst + y * dst_stride, crop_w);
      if (abort_bound >= 0 && total_sse >= abort_bound) {
        memcpy(dst + y * dst_stride, backup + y * backup_stride,
               copy_w * sizeof(*dst));
        stopped = 1;
        ++y;
        break;
      }
    }
    memcpy(dst + y * dst_stride, backup + y * backup_stride,
           copy_w * sizeof(*dst));
  }
  if (lower_bound != NULL) *lower_bound = total_sse;
  if (aborted != NULL) *aborted = stopped;
  if (restore_from != NULL) *restore_from = stopped ? y : copy_h;
  return stopped ? abort_bound : total_sse;
}

static int64_t get_sse_and_restore_plane_active_mt(
    const YV12_BUFFER_CONFIG *sd, YV12_BUFFER_CONFIG *buf,
    const YV12_BUFFER_CONFIG *backup, int plane, int64_t abort_bound,
    int64_t *lower_bound, int *aborted, int *restore_from) {
  switch (plane) {
    case AVM_PLANE_Y:
      return sse_and_restore_prefix_plane(
          sd->y_buffer, sd->y_stride, sd->y_crop_width, sd->y_crop_height,
          buf->y_buffer, buf->y_stride, backup->y_buffer, backup->y_stride,
          backup->y_width, backup->y_height, abort_bound, lower_bound, aborted,
          restore_from);
    case AVM_PLANE_U:
      return sse_and_restore_prefix_plane(
          sd->u_buffer, sd->uv_stride, sd->uv_crop_width, sd->uv_crop_height,
          buf->u_buffer, buf->uv_stride, backup->u_buffer, backup->uv_stride,
          backup->uv_width, backup->uv_height, abort_bound, lower_bound,
          aborted, restore_from);
    case AVM_PLANE_V:
      return sse_and_restore_prefix_plane(
          sd->v_buffer, sd->uv_stride, sd->uv_crop_width, sd->uv_crop_height,
          buf->v_buffer, buf->uv_stride, backup->v_buffer, backup->uv_stride,
          backup->uv_width, backup->uv_height, abort_bound, lower_bound,
          aborted, restore_from);
    default:
      assert(plane >= AVM_PLANE_Y && plane <= AVM_PLANE_V);
      return 0;
  }
}

#define LPF_RESTORE_PARALLEL_BYTE_CUTOFF (64 * 1024)

typedef struct {
  uint16_t *dst;
  int dst_stride;
  const uint16_t *backup;
  int backup_stride;
  int copy_w;
  int y0;
  int y1;
} RestoreBandTask;

static int restore_band_worker_hook(void *arg1, void *arg2) {
  (void)arg1;
  const RestoreBandTask *const t = (RestoreBandTask *)arg2;
  for (int y = t->y0; y < t->y1; ++y) {
    memcpy(t->dst + (size_t)y * t->dst_stride,
           t->backup + (size_t)y * t->backup_stride,
           (size_t)t->copy_w * sizeof(*t->dst));
  }
  return 1;
}

static void restore_plane_suffix(const YV12_BUFFER_CONFIG *buf,
                                 const YV12_BUFFER_CONFIG *backup, int plane,
                                 int y0, AVxWorker *workers, int num_workers) {
  uint16_t *dst;
  int dst_stride;
  const uint16_t *bkp;
  int bkp_stride;
  int copy_w, copy_h;
  switch (plane) {
    case AVM_PLANE_Y:
      dst = buf->y_buffer;
      dst_stride = buf->y_stride;
      bkp = backup->y_buffer;
      bkp_stride = backup->y_stride;
      copy_w = backup->y_width;
      copy_h = backup->y_height;
      break;
    case AVM_PLANE_U:
      dst = buf->u_buffer;
      dst_stride = buf->uv_stride;
      bkp = backup->u_buffer;
      bkp_stride = backup->uv_stride;
      copy_w = backup->uv_width;
      copy_h = backup->uv_height;
      break;
    case AVM_PLANE_V:
      dst = buf->v_buffer;
      dst_stride = buf->uv_stride;
      bkp = backup->v_buffer;
      bkp_stride = backup->uv_stride;
      copy_w = backup->uv_width;
      copy_h = backup->uv_height;
      break;
    default:
      assert(plane >= AVM_PLANE_Y && plane <= AVM_PLANE_V);
      return;
  }
  if (y0 < 0) y0 = 0;
  if (y0 >= copy_h) return;
  const int rows = copy_h - y0;
  const size_t bytes = (size_t)rows * copy_w * sizeof(*dst);
  if (num_workers > 1 && workers != NULL &&
      bytes >= LPF_RESTORE_PARALLEL_BYTE_CUTOFF) {
    int active = AVMMIN(num_workers, rows);
    if (active > MAX_NUM_THREADS) active = MAX_NUM_THREADS;
    if (active > 1) {
      RestoreBandTask tasks[MAX_NUM_THREADS];
      const AVxWorkerInterface *const winterface = avm_get_worker_interface();
      for (int i = 0; i < active; ++i) {
        tasks[i].dst = dst;
        tasks[i].dst_stride = dst_stride;
        tasks[i].backup = bkp;
        tasks[i].backup_stride = bkp_stride;
        tasks[i].copy_w = copy_w;
        tasks[i].y0 = y0 + (i * rows) / active;
        tasks[i].y1 = y0 + ((i + 1) * rows) / active;
        workers[i].hook = restore_band_worker_hook;
        workers[i].data1 = NULL;
        workers[i].data2 = &tasks[i];
      }
      for (int i = 1; i < active; ++i) {
        winterface->launch(&workers[i]);
      }
      winterface->execute(&workers[0]);
      for (int i = 0; i < active; ++i) {
        winterface->sync(&workers[i]);
      }
      return;
    }
  }
  for (int y = y0; y < copy_h; ++y) {
    memcpy(dst + (size_t)y * dst_stride, bkp + (size_t)y * bkp_stride,
           (size_t)copy_w * sizeof(*dst));
  }
}

static void set_filter_level_params_lf(struct loopfilter *const lf, int plane,
                                       int dir, int q_offset, int side_offset) {
  // set base filters for use of av2_get_filter_level when searching for delta_q
  // and delta_side
  switch (plane) {
    case AVM_PLANE_Y:
      switch (dir) {
        case 2:  // BOTH_EDGES
          lf->delta_q_luma[VERT_EDGE] = q_offset;
          lf->delta_q_luma[HORZ_EDGE] = q_offset;
          lf->delta_side_luma[VERT_EDGE] = side_offset;
          lf->delta_side_luma[HORZ_EDGE] = side_offset;
          break;
        case HORZ_EDGE:
        case VERT_EDGE:
          lf->delta_q_luma[dir] = q_offset;
          lf->delta_side_luma[dir] = side_offset;
          break;
      }
      break;
    case AVM_PLANE_U:
      lf->delta_q_u = q_offset;
      lf->delta_side_u = side_offset;
      break;
    case AVM_PLANE_V:
      lf->delta_q_v = q_offset;
      lf->delta_side_v = side_offset;
      break;
    default: assert(plane >= AVM_PLANE_Y && plane <= AVM_PLANE_V); break;
  }
}

static void set_filter_level_params(AV2_COMMON *const cm, int plane, int dir,
                                    int q_offset, int side_offset) {
  set_filter_level_params_lf(&cm->lf, plane, dir, q_offset, side_offset);
}

typedef struct {
  int plane;
  int partial_frame;
  int delta_q_luma[NUM_EDGE_DIRS];
  int delta_side_luma[NUM_EDGE_DIRS];
  int delta_q_u;
  int delta_side_u;
  int delta_q_v;
  int delta_side_v;
  int apply_deblocking_filter[NUM_EDGE_DIRS];
  int apply_deblocking_filter_u;
  int apply_deblocking_filter_v;
  uint64_t packed;
} DeblockTrialKey;

typedef struct {
  DeblockTrialKey key;
  int64_t sse;
} DeblockTrialEntry;

#define DEBLOCK_TRIAL_CACHE_SIZE 256
#define DEBLOCK_REJECT_CACHE_SIZE 256
#define DEBLOCK_HASH_SLOTS 256
typedef struct {
  DeblockTrialKey key;
  int64_t lower_bound;
} DeblockRejectEntry;
typedef struct {
  int count;
  uint16_t trial_slots[DEBLOCK_HASH_SLOTS];
  DeblockTrialEntry entries[DEBLOCK_TRIAL_CACHE_SIZE];
  int reject_count;
  uint16_t reject_slots[DEBLOCK_HASH_SLOTS];
  uint16_t reject_next[DEBLOCK_REJECT_CACHE_SIZE];
  DeblockRejectEntry rejects[DEBLOCK_REJECT_CACHE_SIZE];
  int64_t *imm_suffix;
  int imm_height;
#if CONFIG_MULTITHREAD
  pthread_mutex_t lock;
#endif
} DeblockTrialCache;

static void mark_reach_rect(uint8_t *reach, int w, int h, int x0, int x1,
                            int y0, int y1) {
  if (x0 < 0) x0 = 0;
  if (y0 < 0) y0 = 0;
  if (x1 > w) x1 = w;
  if (y1 > h) y1 = h;
  if (x0 >= x1 || y0 >= y1) return;
  for (int y = y0; y < y1; ++y) {
    memset(reach + (size_t)y * w + x0, 1, (size_t)(x1 - x0));
  }
}

// Pixels outside every possible transform-edge reach are never modified by a
// deblocking trial for this frame. Precompute their unfiltered error suffix
// per row so bounded trials can certify rejection before scoring all rows.
static int64_t *compute_immutable_luma_suffix(const AV2_COMP *cpi,
                                              const YV12_BUFFER_CONFIG *sd,
                                              int *height_ret) {
  *height_ret = 0;
  const AV2_COMMON *const cm = &cpi->common;
  const int w = sd->y_crop_width;
  const int h = sd->y_crop_height;
  if (w <= 0 || h <= 0) return NULL;
  uint8_t *reach = (uint8_t *)avm_calloc((size_t)w * h, sizeof(uint8_t));
  if (reach == NULL) return NULL;
  if (cm->seq_params.enable_sdp || cm->bru.enabled) {
    mark_reach_rect(reach, w, h, 0, w, 0, h);
  } else {
    const int mi_rows = cm->mi_params.mi_rows;
    const int mi_cols = cm->mi_params.mi_cols;
    const int mi_stride = cm->mi_params.mi_stride;
    MB_MODE_INFO **const mi_grid = cm->mi_params.mi_grid_base;
    const MACROBLOCKD *const xd = &cpi->td.mb.e_mbd;
    for (int mi_row = 0; mi_row < mi_rows; ++mi_row) {
      for (int mi_col = 0; mi_col < mi_cols; ++mi_col) {
        const MB_MODE_INFO *const mbmi =
            mi_grid[mi_row * mi_stride + mi_col];
        if (mbmi == NULL || mi_row != mbmi->mi_row_start ||
            mi_col != mbmi->mi_col_start) {
          continue;
        }
        const BLOCK_SIZE bsize = mbmi->sb_type[AVM_PLANE_Y];
        if (bsize >= BLOCK_SIZES_ALL) continue;
        const int bw = block_size_wide[bsize];
        const int bh = block_size_high[bsize];
        const int left = mi_col * MI_SIZE;
        const int top = mi_row * MI_SIZE;
        const int right = AVMMIN(left + bw, w);
        const int bottom = AVMMIN(top + bh, h);
        if (left >= w || top >= h) continue;
        const int opfl_edge =
            cm->features.allow_lf_sub_pu &&
            (cm->features.opfl_refine_type == REFINE_SWITCHABLE ||
             cm->features.opfl_refine_type == REFINE_ALL) &&
            opfl_allowed_cur_pred_mode(cm, xd, mbmi);
        const int simple_skip =
            mbmi->skip_txfm[SHARED_PART] &&
            !xd->lossless[mbmi->segment_id] &&
            !is_tip_ref_frame(mbmi->ref_frame[0]) && !mbmi->refinemv_flag &&
            !(cm->features.allow_lf_sub_pu && opfl_edge);
        if (!simple_skip) {
          mark_reach_rect(reach, w, h, left, right, top, bottom);
          continue;
        }
        const int reach_px = 16;
        int spacing = AVMMIN(64, AVMMIN(bw, bh));
        if (spacing < 4) spacing = 4;
        for (int x = left; x <= left + bw; x += spacing) {
          mark_reach_rect(reach, w, h, x - reach_px, x + reach_px, top,
                          bottom);
        }
        for (int y = top; y <= top + bh; y += spacing) {
          mark_reach_rect(reach, w, h, left, right, y - reach_px,
                          y + reach_px);
        }
      }
    }
  }
  const int sstride = sd->y_stride;
  const int bstride = cpi->last_frame_uf.y_stride;
  const uint16_t *const src = sd->y_buffer;
  const uint16_t *const bkp = cpi->last_frame_uf.y_buffer;
  int64_t *const suffix =
      (int64_t *)avm_calloc((size_t)h + 1, sizeof(int64_t));
  if (suffix == NULL) {
    avm_free(reach);
    return NULL;
  }
  for (int y = h - 1; y >= 0; --y) {
    const uint8_t *const r = reach + (size_t)y * w;
    const uint16_t *const s = src + y * sstride;
    const uint16_t *const b = bkp + y * bstride;
    int64_t row_sse = 0;
    for (int x = 0; x < w; ++x) {
      if (!r[x]) {
        const int d = (int)s[x] - (int)b[x];
        row_sse += (int64_t)d * d;
      }
    }
    suffix[y] = suffix[y + 1] + row_sse;
  }
  avm_free(reach);
  if (suffix[0] == 0) {
    avm_free(suffix);
    return NULL;
  }
  *height_ret = h;
  return suffix;
}

// Pack the effective, plane-local filter parameters into a single word. The
// search keeps delta offsets within the signed df_par bit range (at most
// [-16, 15]), so six biased bits per offset are lossless; callers still
// validate the full key before using a cached result.
static uint64_t pack_deblock_trial_key(const DeblockTrialKey *key) {
  uint64_t h = (uint64_t)(key->plane & 3) |
               ((uint64_t)(key->partial_frame & 1) << 2);
  const int offsets[8] = {
    key->delta_q_luma[0], key->delta_q_luma[1],
    key->delta_side_luma[0], key->delta_side_luma[1],
    key->delta_q_u, key->delta_side_u,
    key->delta_q_v, key->delta_side_v,
  };
  int shift = 3;
  for (int i = 0; i < 8; ++i) {
    h |= ((uint64_t)((uint32_t)offsets[i] + 32) & 63) << shift;
    shift += 6;
  }
  h |= (uint64_t)(key->apply_deblocking_filter[0] & 1) << shift++;
  h |= (uint64_t)(key->apply_deblocking_filter[1] & 1) << shift++;
  h |= (uint64_t)(key->apply_deblocking_filter_u & 1) << shift++;
  h |= (uint64_t)(key->apply_deblocking_filter_v & 1) << shift;
  return h;
}

static AVM_INLINE unsigned int deblock_key_slot(const DeblockTrialKey *key) {
  uint64_t h = key->packed * 0x9e3779b97f4a7c15ULL;
  return (unsigned int)((h >> 56) ^ (h >> 32)) & (DEBLOCK_HASH_SLOTS - 1);
}

static void fill_deblock_trial_key_lf(const struct loopfilter *const lf,
                                      int plane, int partial_frame,
                                      DeblockTrialKey *key) {
  memset(key, 0, sizeof(*key));
  key->plane = plane;
  key->partial_frame = partial_frame;
  if (plane == AVM_PLANE_Y) {
    for (int dir = 0; dir < NUM_EDGE_DIRS; ++dir) {
      key->delta_q_luma[dir] = lf->delta_q_luma[dir];
      key->delta_side_luma[dir] = lf->delta_side_luma[dir];
      key->apply_deblocking_filter[dir] = lf->apply_deblocking_filter[dir];
    }
  } else if (plane == AVM_PLANE_U) {
    key->delta_q_u = lf->delta_q_u;
    key->delta_side_u = lf->delta_side_u;
    key->apply_deblocking_filter_u = lf->apply_deblocking_filter_u;
  } else if (plane == AVM_PLANE_V) {
    key->delta_q_v = lf->delta_q_v;
    key->delta_side_v = lf->delta_side_v;
    key->apply_deblocking_filter_v = lf->apply_deblocking_filter_v;
  }
  key->packed = pack_deblock_trial_key(key);
}

static void fill_deblock_trial_key(const AV2_COMMON *const cm, int plane,
                                   int partial_frame, DeblockTrialKey *key) {
  fill_deblock_trial_key_lf(&cm->lf, plane, partial_frame, key);
}

static void record_deblock_reject(DeblockTrialCache *cache,
                                  const DeblockTrialKey *key,
                                  int64_t lower_bound) {
  if (cache == NULL) return;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&cache->lock);
#endif
  const unsigned int slot = deblock_key_slot(key);
  int found = 0;
  for (uint16_t ref = cache->reject_slots[slot]; ref != 0;
       ref = cache->reject_next[ref - 1]) {
    DeblockRejectEntry *const e = &cache->rejects[ref - 1];
    if (e->key.packed == key->packed &&
        memcmp(&e->key, key, sizeof(*key)) == 0) {
      if (lower_bound > e->lower_bound) e->lower_bound = lower_bound;
      found = 1;
      break;
    }
  }
  if (!found && cache->reject_count < DEBLOCK_REJECT_CACHE_SIZE) {
    const int idx = cache->reject_count++;
    cache->rejects[idx].key = *key;
    cache->rejects[idx].lower_bound = lower_bound;
    cache->reject_next[idx] = cache->reject_slots[slot];
    cache->reject_slots[slot] = (uint16_t)(idx + 1);
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&cache->lock);
#endif
}

static int lookup_deblock_reject(DeblockTrialCache *cache,
                                 const DeblockTrialKey *key,
                                 int64_t abort_bound) {
  if (cache == NULL || abort_bound < 0) return 0;
  int result = 0;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&cache->lock);
#endif
  const unsigned int slot = deblock_key_slot(key);
  for (uint16_t ref = cache->reject_slots[slot]; ref != 0;
       ref = cache->reject_next[ref - 1]) {
    const DeblockRejectEntry *const e = &cache->rejects[ref - 1];
    if (e->key.packed == key->packed &&
        memcmp(&e->key, key, sizeof(*key)) == 0) {
      result = abort_bound <= e->lower_bound;
      break;
    }
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&cache->lock);
#endif
  return result;
}

static int lookup_deblock_trial(DeblockTrialCache *cache,
                                const DeblockTrialKey *key, int64_t *sse) {
  if (cache == NULL) return 0;
  int found = 0;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&cache->lock);
#endif
  const unsigned int slot = deblock_key_slot(key);
  const uint16_t ref = cache->trial_slots[slot];
  if (ref != 0) {
    const DeblockTrialEntry *const e = &cache->entries[ref - 1];
    if (e->key.packed == key->packed &&
        memcmp(&e->key, key, sizeof(*key)) == 0) {
      *sse = e->sse;
      found = 1;
    } else {
      for (int i = 0; i < cache->count; ++i) {
        const DeblockTrialEntry *const ent = &cache->entries[i];
        if (ent->key.packed == key->packed &&
            memcmp(&ent->key, key, sizeof(*key)) == 0) {
          *sse = ent->sse;
          found = 1;
          break;
        }
      }
    }
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&cache->lock);
#endif
  return found;
}

static void insert_deblock_trial(DeblockTrialCache *cache,
                                 const DeblockTrialKey *key, int64_t sse) {
  if (cache == NULL) return;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&cache->lock);
#endif
  if (cache->count < DEBLOCK_TRIAL_CACHE_SIZE) {
    const int idx = cache->count++;
    cache->entries[idx].key = *key;
    cache->entries[idx].sse = sse;
    const unsigned int slot = deblock_key_slot(key);
    if (cache->trial_slots[slot] == 0) {
      cache->trial_slots[slot] = (uint16_t)(idx + 1);
    }
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&cache->lock);
#endif
}

static int64_t try_filter_frame(const YV12_BUFFER_CONFIG *sd,
                                AV2_COMP *const cpi, int q_offset,
                                int side_offset, int partial_frame, int plane,
                                int dir, DeblockTrialCache *cache,
                                int64_t abort_bound, int *aborted) {
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  int num_workers = mt_info->num_workers;
  AV2_COMMON *const cm = &cpi->common;
  int64_t filt_err;

  if (aborted != NULL) *aborted = 0;
  set_filter_level_params(cm, plane, dir, q_offset, side_offset);

  DeblockTrialKey key;
  fill_deblock_trial_key(cm, plane, partial_frame, &key);
  int64_t cached_sse = 0;
  if (lookup_deblock_trial(cache, &key, &cached_sse)) {
    av2_loop_filter_frame_init(cm, plane, plane + 1);
    return cached_sse;
  }
  if (lookup_deblock_reject(cache, &key, abort_bound)) {
    av2_loop_filter_frame_init(cm, plane, plane + 1);
    if (aborted != NULL) *aborted = 1;
    return abort_bound;
  }
  int trial_aborted = 0;
  int64_t trial_lower_bound = 0;

  if (num_workers <= 1 && !cm->bru.enabled && abort_bound >= 0) {
    DeblockPlaneView v;
    get_deblock_plane_view(sd, &cm->cur_frame->buf, &cpi->last_frame_uf, plane,
                           &v);
    const int mi_rows = cm->mi_params.mi_rows;
    int start_mi_row = 0;
    int mi_rows_to_filter = mi_rows;
    if (partial_frame && mi_rows > 8) {
      start_mi_row = (mi_rows >> 1) & ~7;
      mi_rows_to_filter = AVMMAX(mi_rows / 8, 8);
    }
    const int end_mi_row = start_mi_row + mi_rows_to_filter;
    const int mib_size = cm->mib_size;
    av2_loop_filter_frame_init(cm, plane, plane + 1);
    const int start_y = (start_mi_row * MI_SIZE) >> v.scale_vert;
    const int score_head = start_y > 0;
    int scored_y = (start_mi_row * MI_SIZE) >> v.scale_vert;
    if (scored_y > v.crop_h) scored_y = v.crop_h;
    int restored_y = score_head ? v.crop_h : 0;
    int64_t partial_sse = 0;
    const int use_immutable =
        !score_head && plane == AVM_PLANE_Y && cache != NULL &&
        cache->imm_suffix != NULL && cache->imm_height > 0;
    if (use_immutable && abort_bound >= 0 &&
        scored_y < cache->imm_height &&
        cache->imm_suffix[scored_y] >= abort_bound) {
      const int64_t lower = cache->imm_suffix[scored_y];
      record_deblock_reject(cache, &key, lower);
      if (aborted != NULL) *aborted = 1;
      return abort_bound;
    }
    for (int mi_row = start_mi_row; mi_row < end_mi_row;
         mi_row += mib_size) {
      const int stop_mi_row = AVMMIN(mi_row + mib_size, end_mi_row);
      av2_loop_filter_frame_rows(&cm->cur_frame->buf, cm, &cpi->td.mb.e_mbd,
                                 mi_row, stop_mi_row, plane, plane + 1);
      int end_y = (stop_mi_row * MI_SIZE) >> v.scale_vert;
      // Horizontal filters in the next SB row can reach upwards by at most
      // 9 luma samples; keep a conservative 16-row unfinalised margin.
      int final_y = end_y - 16;
      if (final_y > v.crop_h) final_y = v.crop_h;
      if (final_y > scored_y) {
        if (score_head) {
          partial_sse += sse_plane_rows(v.src, v.src_stride, v.dst,
                                        v.dst_stride, v.crop_w, scored_y,
                                        final_y);
        } else {
          partial_sse += sse_and_restore_plane_rows(
              v.src, v.src_stride, v.dst, v.dst_stride, v.backup,
              v.backup_stride, v.crop_w, v.copy_w, scored_y, final_y);
          restored_y = final_y;
        }
        scored_y = final_y;
      }
      // Immutable pixels below the frontier contribute their precomputed
      // unfiltered error; all other remaining pixels contribute >= 0.
      int64_t immutable_credit = 0;
      if (use_immutable && scored_y < cache->imm_height) {
        immutable_credit = cache->imm_suffix[scored_y];
      }
      if (partial_sse + immutable_credit >= abort_bound) {
        const int restore_h = AVMMIN(v.copy_h, end_y + 16);
        if (score_head) {
          restore_plane_rows(v.dst, v.dst_stride, v.backup, v.backup_stride,
                             v.copy_w, restore_h);
        } else if (restore_h > restored_y) {
          restore_plane_rows(v.dst + restored_y * v.dst_stride, v.dst_stride,
                             v.backup + restored_y * v.backup_stride,
                             v.backup_stride, v.copy_w, restore_h - restored_y);
        }
        record_deblock_reject(cache, &key, partial_sse + immutable_credit);
        if (aborted != NULL) *aborted = 1;
        return abort_bound;
      }
    }
    if (score_head) {
      const int head = AVMMIN(start_y, v.crop_h);
      partial_sse += sse_plane_rows(v.src, v.src_stride, v.dst, v.dst_stride,
                                    v.crop_w, 0, head);
    }
    if (scored_y < v.crop_h) {
      if (score_head) {
        partial_sse += sse_plane_rows(v.src, v.src_stride, v.dst, v.dst_stride,
                                      v.crop_w, scored_y, v.crop_h);
      } else {
        partial_sse += sse_and_restore_plane_rows(
            v.src, v.src_stride, v.dst, v.dst_stride, v.backup,
            v.backup_stride, v.crop_w, v.copy_w, scored_y, v.crop_h);
        restored_y = v.crop_h;
      }
    }
    if (score_head) {
      restore_plane_rows(v.dst, v.dst_stride, v.backup, v.backup_stride,
                         v.copy_w, v.copy_h);
    } else if (restored_y < v.copy_h) {
      restore_plane_rows(v.dst + restored_y * v.dst_stride, v.dst_stride,
                         v.backup + restored_y * v.backup_stride,
                         v.backup_stride, v.copy_w, v.copy_h - restored_y);
    }
    filt_err = partial_sse;
  } else if (num_workers > 1) {
    av2_loop_filter_frame_mt_enc(&cm->cur_frame->buf, cm, &cpi->td.mb.e_mbd, plane,
                             plane + 1, partial_frame, mt_info->workers,
                             num_workers, &mt_info->lf_row_sync);
    if (!cm->bru.enabled) {
      int restore_from = 0;
      filt_err = get_sse_and_restore_plane_active_mt(
          sd, &cm->cur_frame->buf, &cpi->last_frame_uf, plane, abort_bound,
          &trial_lower_bound, &trial_aborted, &restore_from);
      if (trial_aborted) {
        restore_plane_suffix(&cm->cur_frame->buf, &cpi->last_frame_uf, plane,
                             restore_from, mt_info->workers, num_workers);
      }
    } else {
      filt_err = get_sse_plane_active_region(cm, sd, &cm->cur_frame->buf, plane);
      yv12_copy_plane(&cpi->last_frame_uf, &cm->cur_frame->buf, plane);
    }
  } else {
    av2_loop_filter_frame(&cm->cur_frame->buf, cm, &cpi->td.mb.e_mbd, plane,
                          plane + 1, partial_frame);
    if (!cm->bru.enabled) {
      filt_err = get_sse_and_restore_plane_active(
          sd, &cm->cur_frame->buf, &cpi->last_frame_uf, plane, -1, NULL, NULL);
    } else {
      filt_err = get_sse_plane_active_region(cm, sd, &cm->cur_frame->buf, plane);
      // Re-instate the unfiltered frame
      yv12_copy_plane(&cpi->last_frame_uf, &cm->cur_frame->buf, plane);
    }
  }

  if (trial_aborted) {
    record_deblock_reject(cache, &key, trial_lower_bound);
    if (aborted != NULL) *aborted = 1;
  } else {
    insert_deblock_trial(cache, &key, filt_err);
  }

  return filt_err;
}

// ---------------------------------------------------------------------------
// Isolated deblocking trials for concurrent low/high offset evaluation.
// Each side owns a cloned AV2_COMMON (parameters/lf_info), a private padded
// plane copy and its own row-sync state; the main unfiltered frame and the
// shared trial cache remain authoritative.
// ---------------------------------------------------------------------------
typedef struct DeblockTrialSide {
  AV2_COMMON *cm;
  YV12_BUFFER_CONFIG frame_buf;
  uint16_t *scratch;
  size_t scratch_cap;  // elements
  int scratch_plane;
  AV2LfSync lf_sync;
  int lf_sync_valid;
} DeblockTrialSide;

typedef struct DeblockTrialPool {
  DeblockTrialSide sides[2];
  int enabled;
} DeblockTrialPool;

typedef struct DeblockTrialTask {
  AV2_COMP *cpi;
  AV2_COMMON *parent_cm;
  const YV12_BUFFER_CONFIG *sd;
  DeblockTrialSide *side;
  struct loopfilter lf;
  int plane;
  int partial_frame;
  int64_t abort_bound;
  AVxWorker *aux_workers;
  int team_size;
  int64_t sse;
  int64_t lower_bound;
  int aborted;
  int error;
} DeblockTrialTask;

static size_t deblock_plane_padded_elems(const YV12_BUFFER_CONFIG *frame,
                                         int plane, int *border_w_out,
                                         int *border_h_out, int *stride_out,
                                         int *height_out) {
  int ss_x = 0, ss_y = 0;
  if (plane != AVM_PLANE_Y) {
    ss_x = frame->subsampling_x;
    ss_y = frame->subsampling_y;
  }
  const int border_w = frame->border >> ss_x;
  const int border_h = frame->border >> ss_y;
  const int stride =
      plane == AVM_PLANE_Y ? frame->y_stride : frame->uv_stride;
  const int height =
      plane == AVM_PLANE_Y ? frame->y_height : frame->uv_height;
  *border_w_out = border_w;
  *border_h_out = border_h;
  *stride_out = stride;
  *height_out = height;
  return (size_t)(height + 2 * border_h) * (size_t)stride;
}

static void deblock_trial_pool_init(DeblockTrialPool *pool, AV2_COMP *cpi) {
  memset(pool, 0, sizeof(*pool));
  const MultiThreadInfo *const mt_info = &cpi->mt_info;
  if (mt_info->num_workers < 2 || mt_info->workers == NULL ||
      cpi->common.cur_frame == NULL) {
    return;
  }
  const YV12_BUFFER_CONFIG *const frame = &cpi->common.cur_frame->buf;
  const int num_planes = av2_num_planes(&cpi->common);
  size_t max_elems = 0;
  for (int plane = 0; plane < num_planes; ++plane) {
    int bw, bh, stride, height;
    const size_t elems = deblock_plane_padded_elems(frame, plane, &bw, &bh,
                                                    &stride, &height);
    if (elems > max_elems) max_elems = elems;
  }
  if (max_elems == 0) return;
  for (int s = 0; s < 2; ++s) {
    DeblockTrialSide *const side = &pool->sides[s];
    memset(side, 0, sizeof(*side));
    side->cm = (AV2_COMMON *)avm_malloc(sizeof(*side->cm));
    side->scratch =
        (uint16_t *)avm_malloc(max_elems * sizeof(*side->scratch));
    if (side->cm == NULL || side->scratch == NULL) {
      avm_free(side->cm);
      avm_free(side->scratch);
      for (int t = 0; t < s; ++t) {
        avm_free(pool->sides[t].cm);
        avm_free(pool->sides[t].scratch);
      }
      memset(pool, 0, sizeof(*pool));
      return;
    }
    *side->cm = cpi->common;
    side->frame_buf = *frame;
    side->scratch_cap = max_elems;
    side->scratch_plane = -1;
  }
  pool->enabled = 1;
}

static void deblock_trial_pool_free(DeblockTrialPool *pool) {
  for (int s = 0; s < 2; ++s) {
    DeblockTrialSide *const side = &pool->sides[s];
    if (side->lf_sync_valid) {
      av2_loop_filter_dealloc(&side->lf_sync);
      side->lf_sync_valid = 0;
    }
    avm_free(side->cm);
    avm_free(side->scratch);
    side->cm = NULL;
    side->scratch = NULL;
  }
  pool->enabled = 0;
}

static int deblock_prepare_side_plane(DeblockTrialSide *side,
                                      const AV2_COMMON *parent_cm, int plane) {
  const YV12_BUFFER_CONFIG *const frame = &parent_cm->cur_frame->buf;
  int bw, bh, stride, height;
  const size_t elems =
      deblock_plane_padded_elems(frame, plane, &bw, &bh, &stride, &height);
  if (elems > side->scratch_cap) return 0;
  const uint16_t *src_ptr =
      plane == AVM_PLANE_Y
          ? frame->y_buffer
          : (plane == AVM_PLANE_U ? frame->u_buffer : frame->v_buffer);
  if (src_ptr == NULL) return 0;
  const size_t offset = (size_t)bh * stride + bw;
  const uint16_t *src_base = src_ptr - offset;
  memcpy(side->scratch, src_base, elems * sizeof(*side->scratch));
  side->frame_buf = *frame;
  side->frame_buf.buffers[plane] = side->scratch + offset;
  side->scratch_plane = plane;
  return 1;
}

static int64_t deblock_score_side(DeblockTrialTask *task) {
  const YV12_BUFFER_CONFIG *const scratch = &task->side->frame_buf;
  const int plane = task->plane;
  const int64_t abort_bound = task->abort_bound;
  if (task->parent_cm->bru.enabled) {
    (void)abort_bound;
    return get_sse_plane_active_region(task->parent_cm, task->sd, scratch,
                                       plane);
  }
  const uint16_t *src;
  const uint16_t *dst;
  int src_stride, dst_stride, crop_w, crop_h;
  switch (plane) {
    case AVM_PLANE_Y:
      src = task->sd->y_buffer;
      src_stride = task->sd->y_stride;
      crop_w = task->sd->y_crop_width;
      crop_h = task->sd->y_crop_height;
      dst = scratch->y_buffer;
      dst_stride = scratch->y_stride;
      break;
    case AVM_PLANE_U:
      src = task->sd->u_buffer;
      src_stride = task->sd->uv_stride;
      crop_w = task->sd->uv_crop_width;
      crop_h = task->sd->uv_crop_height;
      dst = scratch->u_buffer;
      dst_stride = scratch->uv_stride;
      break;
    case AVM_PLANE_V:
      src = task->sd->v_buffer;
      src_stride = task->sd->uv_stride;
      crop_w = task->sd->uv_crop_width;
      crop_h = task->sd->uv_crop_height;
      dst = scratch->v_buffer;
      dst_stride = scratch->uv_stride;
      break;
    default: return 0;
  }
  int64_t total = 0;
  int aborted = 0;
  for (int y = 0; y < crop_h; ++y) {
    total += (int64_t)sse_row(src + (size_t)y * src_stride,
                              dst + (size_t)y * dst_stride, crop_w);
    if (abort_bound >= 0 && total >= abort_bound) {
      aborted = 1;
      break;
    }
  }
  task->lower_bound = total;
  task->aborted = aborted;
  return aborted ? abort_bound : total;
}

static void deblock_trial_run(DeblockTrialTask *task) {
  AV2_COMP *const cpi = task->cpi;
  DeblockTrialSide *const side = task->side;
  if (!deblock_prepare_side_plane(side, task->parent_cm, task->plane)) {
    task->error = 1;
    task->sse = task->abort_bound >= 0 ? task->abort_bound : 0;
    return;
  }
  side->cm->lf = task->lf;
  side->cm->lf_info = task->parent_cm->lf_info;
  MACROBLOCKD *const xd = &cpi->td.mb.e_mbd;
  if (task->team_size > 1 && task->aux_workers != NULL) {
    side->lf_sync_valid = 1;
    av2_loop_filter_frame_mt_enc_leader(
        &side->frame_buf, side->cm, xd, task->plane, task->plane + 1,
        task->partial_frame, task->aux_workers, task->team_size,
        &side->lf_sync);
  } else {
    av2_loop_filter_frame(&side->frame_buf, side->cm, xd, task->plane,
                          task->plane + 1, task->partial_frame);
  }
  task->sse = deblock_score_side(task);
}

static int deblock_trial_leader_hook(void *arg1, void *arg2) {
  (void)arg2;
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  deblock_trial_run((DeblockTrialTask *)arg1);
  return 1;
}

static void deblock_build_lf_and_key(const AV2_COMMON *const cm, int plane,
                                     int dir, int q_offset, int side_offset,
                                     int partial_frame, struct loopfilter *lf,
                                     DeblockTrialKey *key) {
  *lf = cm->lf;
  set_filter_level_params_lf(lf, plane, dir, q_offset, side_offset);
  fill_deblock_trial_key_lf(lf, plane, partial_frame, key);
}

static AVM_INLINE int offset_err_is_set(const uint64_t seen[2], int idx) {
  return (int)((seen[idx >> 6] >> (idx & 63)) & 1);
}

static AVM_INLINE void mark_offset_err(uint64_t seen[2], int idx) {
  seen[idx >> 6] |= (uint64_t)1 << (idx & 63);
}

// Bits for one deblocking offset, as written by encode_loopfilter(): a flag,
// and the offset itself when it differs from the reference value.
static INLINE int get_df_offset_bits(const int offset, const int ref,
                                     const int df_par_bits) {
  return 1 + (offset != ref ? df_par_bits : 0);
}

// Bits for the luma offsets. The vertical offset is coded against 0 and the
// horizontal offset against the vertical one. Assumes both directions are on.
static INLINE int get_df_luma_offset_bits(const int vert_offset,
                                          const int horz_offset,
                                          const int df_par_bits) {
  return get_df_offset_bits(vert_offset, 0, df_par_bits) +
         get_df_offset_bits(horz_offset, vert_offset, df_par_bits);
}

static int search_filter_offsets(
    const YV12_BUFFER_CONFIG *sd, AV2_COMP *cpi, int partial_frame,
    const int last_frame_q_offsets[MAX_MB_PLANE][NUM_EDGE_DIRS],
    const int last_frame_side_offsets[MAX_MB_PLANE][NUM_EDGE_DIRS],
    double *best_cost_ret, int plane, int search_side_offset, int dir,
    int64_t *best_filter_sse, DeblockTrialCache *cache,
    int64_t known_start_err, DeblockTrialPool *trial_pool) {
  const AV2_COMMON *const cm = &cpi->common;
  MACROBLOCK *x = &cpi->td.mb;
  const uint8_t df_par_bits = cm->seq_params.df_par_bits_minus2 + 2;
  const int df_par_min_val = (-(1 << (df_par_bits - 1)));
  const int df_par_max_val = ((1 << (df_par_bits - 1)) - 1);
  const int min_filter_offset = df_par_min_val;
  const int max_filter_offset = df_par_max_val;
  int filt_direction = 0;
  int64_t best_err, start_err;
  int offset_best;
  int offsets[2];

  // Start the search at the previous frame filter level unless it is now out of
  // range.
  if (plane == AVM_PLANE_U || plane == AVM_PLANE_V) {
    offsets[0] = last_frame_q_offsets[plane][0];
    offsets[1] = last_frame_side_offsets[plane][0];
  } else {
    assert(plane == AVM_PLANE_Y);
    if (dir == 2) {  // BOTH_EDGES
      offsets[0] = (last_frame_q_offsets[plane][VERT_EDGE] +
                    last_frame_q_offsets[plane][HORZ_EDGE] + 1) >>
                   1;
      offsets[1] = (last_frame_side_offsets[plane][VERT_EDGE] +
                    last_frame_side_offsets[plane][HORZ_EDGE] + 1) >>
                   1;
    } else {
      assert(dir == VERT_EDGE || dir == HORZ_EDGE);
      offsets[0] = last_frame_q_offsets[plane][dir];
      offsets[1] = last_frame_side_offsets[plane][dir];
    }
  }

  int offset_mid =
      clamp(offsets[search_side_offset], min_filter_offset, max_filter_offset);
  int filter_step = DF_SEARCH_STEP_SIZE;

  // Sum squared error at each filter level
  int64_t ss_err[MAX_DF_OFFSETS + 1];
  uint64_t ss_err_seen[2] = { 0, 0 };
  const int mid_idx = offset_mid + ZERO_DF_OFFSET;

  if (known_start_err >= 0) {
    // The caller already evaluated this exact filter configuration, and
    // cpi->last_frame_uf already holds the unfiltered plane (every
    // try_filter_frame() call restores the plane from it).
    start_err = best_err = known_start_err;
  } else {
    start_err = best_err = try_filter_frame(sd, cpi, offset_mid, offset_mid,
                                            partial_frame, plane, dir, cache, -1,
                                            NULL);
  }
  ss_err[mid_idx] = best_err;
  mark_offset_err(ss_err_seen, mid_idx);
  offset_best = offset_mid;

  while (filter_step > 0) {
    const int offset_high = AVMMIN(offset_mid + filter_step, max_filter_offset);
    const int offset_low = AVMMAX(offset_mid - filter_step, min_filter_offset);

    int64_t bias = 0;

    // yx, bias less for large block size
    if (cm->features.tx_mode != ONLY_4X4) bias >>= 1;

    const int low_idx_candidate = offset_low + ZERO_DF_OFFSET;
    const int high_idx_candidate = offset_high + ZERO_DF_OFFSET;
    const int do_low = filt_direction <= 0 && offset_low != offset_mid;
    const int do_high = filt_direction >= 0 && offset_high != offset_mid;
    const int want_low =
        do_low && !offset_err_is_set(ss_err_seen, low_idx_candidate);
    const int want_high =
        do_high && !offset_err_is_set(ss_err_seen, high_idx_candidate);
    int pair_ran = 0;
    if (want_low && want_high && trial_pool != NULL && trial_pool->enabled) {
      int64_t low_bound = best_err + bias;
      if (low_bound < 0) low_bound = -1;
      int64_t high_bound = best_err - bias;
      if (high_bound < 0) high_bound = -1;
      struct loopfilter low_lf, high_lf;
      DeblockTrialKey low_key, high_key;
      deblock_build_lf_and_key(cm, plane, dir, offset_low, offset_low,
                               partial_frame, &low_lf, &low_key);
      deblock_build_lf_and_key(cm, plane, dir, offset_high, offset_high,
                               partial_frame, &high_lf, &high_key);
      int64_t cached = 0;
      const int low_cached =
          cache != NULL && lookup_deblock_trial(cache, &low_key, &cached);
      const int high_cached =
          cache != NULL && lookup_deblock_trial(cache, &high_key, &cached);
      const int low_rej =
          !low_cached && cache != NULL &&
          lookup_deblock_reject(cache, &low_key, low_bound);
      const int high_rej =
          !high_cached && cache != NULL &&
          lookup_deblock_reject(cache, &high_key, high_bound);
      if (!low_cached && !low_rej && !high_cached && !high_rej) {
        MultiThreadInfo *const mt_info = &cpi->mt_info;
        const int nw = mt_info->num_workers;
        AVxWorker *const workers = mt_info->workers;
        int team0 = (nw + 1) / 2;
        int team1 = nw - team0;
        if (team0 < 1) team0 = 1;
        if (team1 < 1) team1 = 1;
        if (team0 + team1 > nw) {
          team0 = nw > 1 ? nw / 2 : 1;
          team1 = AVMMAX(1, nw - team0);
        }
        DeblockTrialTask task0, task1;
        memset(&task0, 0, sizeof(task0));
        memset(&task1, 0, sizeof(task1));
        task0.cpi = cpi;
        task0.parent_cm = cm;
        task0.sd = sd;
        task0.side = &trial_pool->sides[0];
        task0.lf = low_lf;
        task0.plane = plane;
        task0.partial_frame = partial_frame;
        task0.abort_bound = low_bound;
        task0.aux_workers = team0 > 1 ? &workers[1] : NULL;
        task0.team_size = team0;
        task1.cpi = cpi;
        task1.parent_cm = cm;
        task1.sd = sd;
        task1.side = &trial_pool->sides[1];
        task1.lf = high_lf;
        task1.plane = plane;
        task1.partial_frame = partial_frame;
        task1.abort_bound = high_bound;
        task1.aux_workers = team1 > 1 ? &workers[team0 + 1] : NULL;
        task1.team_size = team1;
        const AVxWorkerInterface *const winterface =
            avm_get_worker_interface();
        AVxWorker *const leader1 = &workers[team0];
        leader1->hook = deblock_trial_leader_hook;
        leader1->data1 = &task1;
        leader1->data2 = NULL;
        winterface->launch(leader1);
        deblock_trial_run(&task0);
        const int high_ok = winterface->sync(leader1);
        if (task0.error || !high_ok || task1.error) {
          // Fall back to the serial trial path on an unexpected worker error.
          set_filter_level_params(cm, plane, dir, offset_high, offset_high);
          av2_loop_filter_frame_init(cm, plane, plane + 1);
          ss_err[low_idx_candidate] =
              try_filter_frame(sd, cpi, offset_low, offset_low, partial_frame,
                               plane, dir, cache, low_bound, NULL);
          mark_offset_err(ss_err_seen, low_idx_candidate);
          ss_err[high_idx_candidate] =
              try_filter_frame(sd, cpi, offset_high, offset_high,
                               partial_frame, plane, dir, cache, high_bound,
                               NULL);
          mark_offset_err(ss_err_seen, high_idx_candidate);
        } else {
          if (task0.aborted) {
            record_deblock_reject(cache, &low_key, task0.lower_bound);
          } else {
            insert_deblock_trial(cache, &low_key, task0.sse);
          }
          if (task1.aborted) {
            record_deblock_reject(cache, &high_key, task1.lower_bound);
          } else {
            insert_deblock_trial(cache, &high_key, task1.sse);
          }
          ss_err[low_idx_candidate] = task0.sse;
          ss_err[high_idx_candidate] = task1.sse;
          mark_offset_err(ss_err_seen, low_idx_candidate);
          mark_offset_err(ss_err_seen, high_idx_candidate);
          set_filter_level_params(cm, plane, dir, offset_high, offset_high);
          av2_loop_filter_frame_init(cm, plane, plane + 1);
        }
        pair_ran = 1;
      }
    }
    if (!pair_ran && want_low) {
      const int low_idx = low_idx_candidate;
      int64_t bound = best_err + bias;
      if (bound < 0) bound = -1;
      ss_err[low_idx] = try_filter_frame(
          sd, cpi, offset_low, offset_low, partial_frame, plane, dir, cache,
          bound, NULL);
      mark_offset_err(ss_err_seen, low_idx);
    }
    if (!pair_ran && do_low) {
      const int low_idx = low_idx_candidate;
      // If value is close to the best so far then bias towards a lower loop
      // filter value.
      if (ss_err[low_idx] < (best_err + bias)) {
        // Was it actually better than the previous best?
        if (ss_err[low_idx] < best_err) {
          best_err = ss_err[low_idx];
        }
        offset_best = offset_low;
      }
    }
    if (!pair_ran && want_high) {
      const int high_idx = high_idx_candidate;
      int64_t bound = best_err - bias;
      if (bound < 0) bound = -1;
      ss_err[high_idx] = try_filter_frame(
          sd, cpi, offset_high, offset_high, partial_frame, plane, dir, cache,
          bound, NULL);
      mark_offset_err(ss_err_seen, high_idx);
    }
    if (!pair_ran && do_high) {
      const int high_idx = high_idx_candidate;
      // If value is significantly better than previous best, bias added against
      // raising filter value
      if (ss_err[high_idx] < (best_err - bias)) {
        best_err = ss_err[high_idx];
        offset_best = offset_high;
      }
    }
    if (pair_ran) {
      if (ss_err[low_idx_candidate] < (best_err + bias)) {
        if (ss_err[low_idx_candidate] < best_err) {
          best_err = ss_err[low_idx_candidate];
        }
        offset_best = offset_low;
      }
      if (ss_err[high_idx_candidate] < (best_err - bias)) {
        best_err = ss_err[high_idx_candidate];
        offset_best = offset_high;
      }
    }

    // Half the step distance if the best filter value was the same as last time
    if (offset_best == offset_mid) {
      filter_step /= 2;
      filt_direction = 0;
    } else {
      filt_direction = (offset_best < offset_mid) ? -1 : 1;
      offset_mid = offset_best;
    }
  }

  // Update best error
  best_err = ss_err[offset_best + ZERO_DF_OFFSET];

  int best_bits = 0;
  int start_bits = 0;
  if (plane != AVM_PLANE_Y) {
    start_bits =
        get_df_offset_bits(offsets[search_side_offset], 0, df_par_bits);
    best_bits = get_df_offset_bits(offset_best, 0, df_par_bits);
  } else if (dir == 2) {
    // Both directions use the same offset.
    start_bits = get_df_luma_offset_bits(
        offsets[search_side_offset], offsets[search_side_offset], df_par_bits);
    best_bits = get_df_luma_offset_bits(offset_best, offset_best, df_par_bits);
  } else {
    // The other direction keeps its offset from the previous search.
    const int other = search_side_offset
                          ? last_frame_side_offsets[plane][1 - dir]
                          : last_frame_q_offsets[plane][1 - dir];
    if (dir == VERT_EDGE) {
      start_bits = get_df_luma_offset_bits(offsets[search_side_offset], other,
                                           df_par_bits);
      best_bits = get_df_luma_offset_bits(offset_best, other, df_par_bits);
    } else {
      start_bits = get_df_luma_offset_bits(other, offsets[search_side_offset],
                                           df_par_bits);
      best_bits = get_df_luma_offset_bits(other, offset_best, df_par_bits);
    }
  }

  // The distortion here is the plain SSE, not SSE << 4 as RDCOST expects, so
  // the rate is scaled down by 16 to keep the same balance.
  const int best_rate = av2_cost_literal(best_bits) >> 4;
  const int start_rate = av2_cost_literal(start_bits) >> 4;
  double best_cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      x->rdmult, best_rate, best_err, cm->seq_params.bit_depth);
  double start_cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      x->rdmult, start_rate, start_err, cm->seq_params.bit_depth);

  if (best_cost_ret) *best_cost_ret = AVMMIN(best_cost, start_cost);
  if (best_filter_sse) {
    *best_filter_sse = best_cost < start_cost ? best_err : start_err;
  }

  return best_cost < start_cost ? offset_best : offsets[search_side_offset];
}

static AVM_INLINE int is_filter_valid(int qindex, int delta_q, int delta_side,
                                      int bit_depth) {
  return df_quant_from_qindex(qindex + delta_q * DF_DELTA_SCALE, bit_depth) &&
         df_side_from_qindex(qindex + delta_side * DF_DELTA_SCALE, bit_depth);
}

void av2_pick_filter_level(const YV12_BUFFER_CONFIG *sd, AV2_COMP *cpi,
                           LPF_PICK_METHOD method) {
  AV2_COMMON *const cm = &cpi->common;
  const int num_planes = av2_num_planes(cm);
  struct loopfilter *const lf = &cm->lf;

  cpi->td.mb.rdmult = cpi->rd.RDMULT;

  if (method == LPF_PICK_MINIMAL_LPF) {
    lf->apply_deblocking_filter[VERT_EDGE] = 0;
    lf->apply_deblocking_filter[HORZ_EDGE] = 0;
    lf->apply_deblocking_filter_u = lf->apply_deblocking_filter_v = 0;
  } else if (method >= LPF_PICK_FROM_Q) {
    // TODO(chengchen): retrain the model for Y, U, V filter levels
    lf->apply_deblocking_filter[VERT_EDGE] = 1;
    lf->apply_deblocking_filter[HORZ_EDGE] = 1;
    if (num_planes > 1) {
      lf->apply_deblocking_filter_u = lf->apply_deblocking_filter_v = 1;
    } else {
      lf->apply_deblocking_filter_u = lf->apply_deblocking_filter_v = 0;
    }
    lf->delta_q_luma[VERT_EDGE] = 0;
    lf->delta_q_luma[HORZ_EDGE] = 0;
    lf->delta_q_u = 0;
    lf->delta_q_v = 0;
    lf->delta_side_luma[VERT_EDGE] = 0;
    lf->delta_side_luma[HORZ_EDGE] = 0;
    lf->delta_side_u = 0;
    lf->delta_side_v = 0;
  } else {
    const int bit_depth = cm->seq_params.bit_depth;
    const int base_qindex = cm->quant_params.base_qindex;
    double no_deblocking_cost[MAX_MB_PLANE] = { DBL_MAX, DBL_MAX, DBL_MAX };
    int64_t zero_filter_sse[MAX_MB_PLANE] = { 0 };
    int64_t best_filter_sse[MAX_MB_PLANE] = { 0 };

    int64_t no_deblocking_sse;
    if (!cm->bru.enabled) {
      no_deblocking_sse = snapshot_and_sse_plane(
          sd, &cm->cur_frame->buf, &cpi->last_frame_uf, AVM_PLANE_Y, cpi);
    } else {
      yv12_copy_plane(&cm->cur_frame->buf, &cpi->last_frame_uf, AVM_PLANE_Y);
      no_deblocking_sse = get_sse_plane_active_region(
          cm, sd, &cm->cur_frame->buf, AVM_PLANE_Y);
    }
    zero_filter_sse[AVM_PLANE_Y] = no_deblocking_sse;
    no_deblocking_cost[AVM_PLANE_Y] = RDCOST_DBL_WITH_NATIVE_BD_DIST(
        cpi->td.mb.rdmult, 0, no_deblocking_sse, bit_depth);

    // To make sure the df filters are run
    lf->apply_deblocking_filter[VERT_EDGE] = 1;
    lf->apply_deblocking_filter[HORZ_EDGE] = 1;
    if (num_planes > 1) {
      lf->apply_deblocking_filter_u = lf->apply_deblocking_filter_v = 1;
    } else {
      lf->apply_deblocking_filter_u = lf->apply_deblocking_filter_v = 0;
    }
    // TODO(anyone): What are good initial levels for keyframes?
    lf->delta_q_luma[VERT_EDGE] = 0;
    lf->delta_q_luma[HORZ_EDGE] = 0;
    lf->delta_q_u = 0;
    lf->delta_q_v = 0;
    lf->delta_side_luma[VERT_EDGE] = 0;
    lf->delta_side_luma[HORZ_EDGE] = 0;
    lf->delta_side_u = 0;
    lf->delta_side_v = 0;

    const int search_side_offset = 1;
    int best_single_delta_q[NUM_EDGE_DIRS] = { 0 };
    int best_single_delta_side[NUM_EDGE_DIRS] = { 0 };
    int last_frame_delta_q[MAX_MB_PLANE][NUM_EDGE_DIRS] = { { 0 } };
    int last_frame_delta_side[MAX_MB_PLANE][NUM_EDGE_DIRS] = { { 0 } };
    double best_single_cost = DBL_MAX;
    double best_dual_cost = DBL_MAX;
    int64_t best_single_sse = 0;
    int64_t best_dual_sse = 0;
    // Valid for this unfiltered frame generation: every trial restores the
    // plane before returning, so a raw SSE keyed by the full effective
    // filter parameters can be replayed across directional passes.
    DeblockTrialCache trial_cache;
    trial_cache.count = 0;
    trial_cache.reject_count = 0;
    trial_cache.imm_suffix = NULL;
    trial_cache.imm_height = 0;
    memset(trial_cache.trial_slots, 0, sizeof(trial_cache.trial_slots));
    memset(trial_cache.reject_slots, 0, sizeof(trial_cache.reject_slots));
#if CONFIG_MULTITHREAD
    pthread_mutex_init(&trial_cache.lock, NULL);
#endif
    trial_cache.imm_suffix =
        compute_immutable_luma_suffix(cpi, sd, &trial_cache.imm_height);
    DeblockTrialPool trial_pool;
    deblock_trial_pool_init(&trial_pool, cpi);

    // luma
    // The unfiltered luma plane was snapshotted with its no-deblocking SSE.
    // both directions same offset
    int offset = search_filter_offsets(
        sd, cpi, method == LPF_PICK_FROM_SUBIMAGE, last_frame_delta_q,
        last_frame_delta_side, &best_single_cost, AVM_PLANE_Y,
        search_side_offset, /*dir=*/2, &best_single_sse, &trial_cache,
        /*known_start_err=*/-1, &trial_pool);
    for (EDGE_DIR dir = VERT_EDGE; dir < NUM_EDGE_DIRS; ++dir) {
      last_frame_delta_side[AVM_PLANE_Y][dir] = offset;
      lf->delta_side_luma[dir] = offset;

      last_frame_delta_q[AVM_PLANE_Y][dir] = offset;
      lf->delta_q_luma[dir] = offset;

      best_single_delta_side[dir] = offset;
      best_single_delta_q[dir] = offset;
    }
    // both directions different offset
    for (EDGE_DIR dir = VERT_EDGE; dir < NUM_EDGE_DIRS; ++dir) {
      // The starting state of this search (this direction at the offset
      // chosen so far for it, and the other direction at its current
      // offset) is the final state of the previous search, whose SSE is
      // known: best_single_sse for VERT_EDGE, best_dual_sse for HORZ_EDGE.
      const int64_t known_start_err =
          (dir == VERT_EDGE) ? best_single_sse : best_dual_sse;
      offset = search_filter_offsets(
          sd, cpi, method == LPF_PICK_FROM_SUBIMAGE, last_frame_delta_q,
          last_frame_delta_side, &best_dual_cost, AVM_PLANE_Y,
          search_side_offset, dir, &best_dual_sse, &trial_cache,
          known_start_err, &trial_pool);
      last_frame_delta_side[AVM_PLANE_Y][dir] = offset;
      lf->delta_side_luma[dir] = offset;

      last_frame_delta_q[AVM_PLANE_Y][dir] = offset;
      lf->delta_q_luma[dir] = offset;
    }
    if (no_deblocking_cost[AVM_PLANE_Y] <
        AVMMIN(best_single_cost, best_dual_cost)) {
      for (EDGE_DIR dir = VERT_EDGE; dir < NUM_EDGE_DIRS; ++dir) {
        lf->apply_deblocking_filter[dir] = 0;
        lf->delta_q_luma[dir] = 0;
        lf->delta_side_luma[dir] = 0;
      }
      best_filter_sse[AVM_PLANE_Y] = zero_filter_sse[AVM_PLANE_Y];
    } else if (best_single_cost < best_dual_cost) {
      for (EDGE_DIR dir = VERT_EDGE; dir < NUM_EDGE_DIRS; ++dir) {
        last_frame_delta_q[AVM_PLANE_Y][dir] = best_single_delta_q[dir];
        lf->delta_q_luma[dir] = best_single_delta_q[dir];
        last_frame_delta_side[AVM_PLANE_Y][dir] = best_single_delta_side[dir];
        lf->delta_side_luma[dir] = best_single_delta_side[dir];
      }
      best_filter_sse[AVM_PLANE_Y] = best_single_sse;
    } else {
      best_filter_sse[AVM_PLANE_Y] = best_dual_sse;
    }
    // Switch off filters if offsets are zero.
    for (EDGE_DIR dir = VERT_EDGE; dir < NUM_EDGE_DIRS; ++dir) {
      if (!is_filter_valid(base_qindex, cm->lf.delta_q_luma[dir],
                           cm->lf.delta_side_luma[dir], bit_depth)) {
        lf->apply_deblocking_filter[dir] = 0;
        cm->lf.delta_q_luma[dir] = 0;
        cm->lf.delta_side_luma[dir] = 0;
      }
    }
    if (lf->apply_deblocking_filter[VERT_EDGE] == 0 &&
        lf->apply_deblocking_filter[HORZ_EDGE] == 0) {
      best_filter_sse[AVM_PLANE_Y] = zero_filter_sse[AVM_PLANE_Y];
    }

    // chroma
    if (num_planes > 1 && (lf->apply_deblocking_filter[VERT_EDGE] != 0 ||
                           lf->apply_deblocking_filter[HORZ_EDGE] != 0)) {
      const int dir = 2;
      double best_cost[MAX_MB_PLANE] = { DBL_MAX, DBL_MAX, DBL_MAX };
      int *apply_filter[MAX_MB_PLANE] = { NULL, &lf->apply_deblocking_filter_u,
                                          &lf->apply_deblocking_filter_v };
      int *delta_q[MAX_MB_PLANE] = { NULL, &lf->delta_q_u, &lf->delta_q_v };
      int *delta_side[MAX_MB_PLANE] = { NULL, &lf->delta_side_u,
                                        &lf->delta_side_v };

      // Scale chroma deblocking RD multiplier by resized pixel-area ratio and
      // restore shared td.mb.rdmult afterward so subsequent stages stay intact.
      const int saved_rdmult = cpi->td.mb.rdmult;
      cpi->td.mb.rdmult =
          av2_scale_resized_lpf_rdmult(cpi, saved_rdmult, /*is_uv=*/1);
      for (int plane = AVM_PLANE_U; plane < num_planes; ++plane) {
        // Snapshot the unfiltered chroma plane once for both passes.
        if (!cm->bru.enabled) {
          no_deblocking_sse = snapshot_and_sse_plane(
              sd, &cm->cur_frame->buf, &cpi->last_frame_uf, plane, cpi);
        } else {
          yv12_copy_plane(&cm->cur_frame->buf, &cpi->last_frame_uf, plane);
          no_deblocking_sse =
              get_sse_plane_active_region(cm, sd, &cm->cur_frame->buf, plane);
        }
        zero_filter_sse[plane] = no_deblocking_sse;
        no_deblocking_cost[plane] = RDCOST_DBL_WITH_NATIVE_BD_DIST(
            cpi->td.mb.rdmult, 0, no_deblocking_sse, bit_depth);
        const int seed_q = last_frame_delta_q[plane][0];
        const int seed_side = last_frame_delta_side[plane][0];
        for (int pass = 0; pass < 2; ++pass) {
          // Pass 1 starts from the offset returned by pass 0, whose SSE is
          // already in best_filter_sse[plane].
          const int64_t known_start_err =
              (pass == 0) ? -1 : best_filter_sse[plane];
          offset = search_filter_offsets(
              sd, cpi, method == LPF_PICK_FROM_SUBIMAGE, last_frame_delta_q,
              last_frame_delta_side, &best_cost[plane], plane,
              search_side_offset, dir, &best_filter_sse[plane], &trial_cache,
              known_start_err, &trial_pool);
          last_frame_delta_side[plane][0] = offset;
          *delta_side[plane] = offset;
          last_frame_delta_q[plane][0] = offset;
          *delta_q[plane] = offset;
          if (pass == 0 && offset == seed_q && offset == seed_side &&
              !frame_is_kf_gf_arf(cpi)) {
            const double pct_improvement_sse =
                zero_filter_sse[plane] > 0
                    ? ((zero_filter_sse[plane] - best_filter_sse[plane]) *
                       100.0) /
                          zero_filter_sse[plane]
                    : 0.0;
            if (pct_improvement_sse < 0.1) {
              // A second pass from the same seed and parameter state would
              // repeat the first search exactly; finish this plane here.
              break;
            }
          }
        }
        int chroma_offset =
            (plane == AVM_PLANE_U ? cm->quant_params.u_ac_delta_q
                                  : cm->quant_params.v_ac_delta_q) +
            cm->seq_params.base_uv_ac_delta_q;
        if ((no_deblocking_cost[plane] < best_cost[plane]) ||
            !is_filter_valid(base_qindex + chroma_offset, *delta_q[plane],
                             *delta_side[plane], bit_depth)) {
          *apply_filter[plane] = 0;
          *delta_q[plane] = 0;
          *delta_side[plane] = 0;
          best_filter_sse[plane] = zero_filter_sse[plane];
        }
      }
      cpi->td.mb.rdmult = saved_rdmult;
    } else {
      lf->apply_deblocking_filter_u = 0;
      lf->apply_deblocking_filter_v = 0;
      cm->lf.delta_q_u = 0;
      cm->lf.delta_side_u = 0;
      cm->lf.delta_q_v = 0;
      cm->lf.delta_side_v = 0;
    }

    if ((lf->apply_deblocking_filter[VERT_EDGE] != 0 ||
         lf->apply_deblocking_filter[HORZ_EDGE] != 0) &&
        cpi->sf.lc_sf.skip_loop_filter_based_on_error > 0) {
      const double pct_improvement_thresh = 2.0;
      bool reset_filter_level = true;

      // Calculate the percentage improvement in SSE for each plane. This
      // measures the relative reduction in error when applying the filter
      // compared to no filtering.
      for (int plane = 0; plane < num_planes; plane++) {
        if (zero_filter_sse[plane] > 0) {
          const double pct_improvement_sse =
              ((zero_filter_sse[plane] - best_filter_sse[plane]) * 100.0) /
              zero_filter_sse[plane];
          reset_filter_level &= pct_improvement_sse < pct_improvement_thresh;
        }
      }

      if (reset_filter_level) {
        for (EDGE_DIR dir = VERT_EDGE; dir < NUM_EDGE_DIRS; ++dir) {
          lf->apply_deblocking_filter[dir] = 0;
          cm->lf.delta_q_luma[dir] = 0;
          cm->lf.delta_side_luma[dir] = 0;
        }
        lf->apply_deblocking_filter_u = 0;
        lf->apply_deblocking_filter_v = 0;
        cm->lf.delta_q_u = 0;
        cm->lf.delta_side_u = 0;
        cm->lf.delta_q_v = 0;
        cm->lf.delta_side_v = 0;
      }
    }
    if (trial_cache.imm_suffix != NULL) {
      avm_free(trial_cache.imm_suffix);
    }
    deblock_trial_pool_free(&trial_pool);
#if CONFIG_MULTITHREAD
    pthread_mutex_destroy(&trial_cache.lock);
#endif
  }
}

#include "av2/encoder/lfmt.h"
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#define TIP_FILTER_MAX_STRIPES 1024

typedef struct TipFilterJob {
  AV2_COMP *cpi;
  YV12_BUFFER_CONFIG *tip_frame_buf;
  int y_height;
  int y_width;
  int y_crop_width;
  int y_crop_height;
  int nstripes;
  int next_stripe;
  int64_t stripe_sse[TIP_FILTER_MAX_STRIPES];
} TipFilterJob;

static void tip_filter_lfmt_qos(void) {
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

static void tip_filter_process_stripe(TipFilterJob *job, int idx) {
  const int r0 = idx * 16;
  const int r1 = AVMMIN(r0 + 16, job->y_height);
  int64_t sse = 0;
  if (r0 < job->y_crop_height) {
    const int ch = AVMMIN(r1, job->y_crop_height) - r0;
    if (ch > 0) {
      sse = avm_highbd_get_y_sse_part(job->cpi->source, job->tip_frame_buf, 0,
                                      job->y_crop_width, r0, ch);
    }
  }
  job->stripe_sse[idx] = sse;
  const YV12_BUFFER_CONFIG *const src = &job->cpi->last_frame_uf;
  YV12_BUFFER_CONFIG *const dst = job->tip_frame_buf;
  const uint16_t *srow = src->y_buffer + (size_t)r0 * src->y_stride;
  uint16_t *drow = dst->y_buffer + (size_t)r0 * dst->y_stride;
  const size_t row_bytes = (size_t)src->y_width * sizeof(uint16_t);
  for (int r = r0; r < r1; ++r) {
    memcpy(drow, srow, row_bytes);
    srow += src->y_stride;
    drow += dst->y_stride;
  }
}

static int tip_filter_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  tip_filter_lfmt_qos();
  TipFilterJob *const job = (TipFilterJob *)arg1;
  for (;;) {
    const int idx =
        __atomic_fetch_add(&job->next_stripe, 1, __ATOMIC_RELAXED);
    if (idx >= job->nstripes) break;
    tip_filter_process_stripe(job, idx);
  }
  return 1;
}

static AVM_INLINE double get_tip_frame_filter_cost(
    AV2_COMP *const cpi, const YV12_BUFFER_CONFIG *sd,
    const YV12_BUFFER_CONFIG *tip, int bits, int rdmult, int bit_depth,
    int num_planes) {
  // The SSE of the luma plane, as avm_get_sse_plane().
  int64_t filter_sse = av2_enc_tip_sse(cpi, sd, tip, 0 /* include_chroma */);

  for (int plane = AVM_PLANE_U; plane < num_planes; ++plane) {
    filter_sse += avm_get_sse_plane(sd, tip, plane);
  }
  const int rate = av2_cost_literal(bits) >> 4;
  double filter_cost =
      RDCOST_DBL_WITH_NATIVE_BD_DIST(rdmult, rate, filter_sse, bit_depth);
  return filter_cost;
}

// Try deblocking filter on TIP frame with a given filter strength.
static double try_filter_tip_frame(AV2_COMP *const cpi, int tip_delta,
                                   int num_planes) {
  AV2_COMMON *const cm = &cpi->common;
  ThreadData *const td = &cpi->td;
  YV12_BUFFER_CONFIG *tip_frame_buf = &cm->tip_ref.tip_frame->buf;

  cm->lf.apply_deblocking_filter_tip = 1;
  cm->lf.tip_delta = tip_delta;
  init_tip_lf_parameter(cm, AVM_PLANE_Y, num_planes);
  av2_enc_loop_filter_tip_frame(cpi, AVM_PLANE_Y, num_planes);

  const int y_height = cpi->last_frame_uf.y_height;
  const int nstripes = (y_height + 15) / 16;
  if (num_planes == 1 && nstripes > 1 &&
      nstripes <= TIP_FILTER_MAX_STRIPES) {
    const int nthreads = av2_lfmt_num_workers(cpi);
    if (nthreads > 1) {
      AVxWorker *const workers = av2_lfmt_pool_get(cpi, nthreads);
      if (workers != NULL) {
        TipFilterJob job;
        memset(&job, 0, sizeof(job));
        job.cpi = cpi;
        job.tip_frame_buf = tip_frame_buf;
        job.y_height = y_height;
        job.y_width = cpi->last_frame_uf.y_width;
        job.y_crop_width = cpi->source->y_crop_width;
        job.y_crop_height = cpi->source->y_crop_height;
        job.nstripes = nstripes;
        job.next_stripe = 0;
        const int n_aux = AVMMIN(nthreads - 1, nstripes - 1);
        const AVxWorkerInterface *const winterface =
            avm_get_worker_interface();
        for (int i = 0; i < n_aux; ++i) {
          AVxWorker *const worker = &workers[i];
          worker->hook = tip_filter_worker_hook;
          worker->data1 = &job;
          worker->data2 = NULL;
          av2_lfmt_launch(worker);
        }
        av2_lfmt_team_end();
        tip_filter_worker_hook(&job, NULL);
        for (int i = 0; i < n_aux; ++i) {
          if (!winterface->sync(&workers[i])) {
            assert(0 && "TIP filter worker failed");
          }
        }
        int64_t filter_sse = 0;
        for (int i = 0; i < nstripes; ++i) filter_sse += job.stripe_sse[i];
        const int rate = av2_cost_literal(3) >> 4;
        return RDCOST_DBL_WITH_NATIVE_BD_DIST(
            td->mb.rdmult, rate, filter_sse, cm->seq_params.bit_depth);
      }
    }
  }

  double filter_cost = get_tip_frame_filter_cost(
      cpi, cpi->source, tip_frame_buf, /*bits=*/3, td->mb.rdmult,
      cm->seq_params.bit_depth, num_planes);

  // Re-instate the unfiltered frame
  for (int plane = AVM_PLANE_Y; plane < num_planes; ++plane) {
    yv12_copy_plane(&cpi->last_frame_uf, tip_frame_buf, plane);
  }
  return filter_cost;
}

// Search deblocking filter strength for TIP frame
void search_tip_filter_level(AV2_COMP *cpi, struct AV2Common *cm) {
  YV12_BUFFER_CONFIG *tip_frame_buf = &cm->tip_ref.tip_frame->buf;
  const int num_planes = av2_num_planes(cm);

  cpi->td.mb.rdmult = cpi->rd.RDMULT;

  for (int plane = AVM_PLANE_Y; plane < num_planes; ++plane) {
    yv12_copy_plane(tip_frame_buf, &cpi->last_frame_uf, plane);
  }

  // unfiltered cost
  double unfilter_cost = get_tip_frame_filter_cost(
      cpi, cpi->source, tip_frame_buf, /*bits=*/1, cpi->td.mb.rdmult,
      cm->seq_params.bit_depth, num_planes);

  // filtered cost
  double best_filter_cost =
      try_filter_tip_frame(cpi, /*tip_delta=*/0, num_planes);

  cm->lf.apply_deblocking_filter_tip = best_filter_cost < unfilter_cost;
}
