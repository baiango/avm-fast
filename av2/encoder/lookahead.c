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
#include <stdlib.h>
#include <string.h>

#include "config/avm_config.h"

#include "avm_mem/avm_mem.h"
#include "avm_ports/mem.h"
#include "avm_scale/yv12config.h"
#include "av2/common/common.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/extend.h"
#include "av2/encoder/lookahead.h"

/* Return the buffer at the given absolute index and increment the index */
static struct lookahead_entry *pop(struct lookahead_ctx *ctx, int *idx) {
  int index = *idx;
  struct lookahead_entry *buf = ctx->buf + index;

  assert(index < ctx->max_sz);
  if (++index >= ctx->max_sz) index -= ctx->max_sz;
  *idx = index;
  return buf;
}

// Initialize the geometry fields that are observable before a slot's backing
// storage is allocated. Matches avm_realloc_frame_buffer() for these inputs.
static void init_lookahead_image_geometry(YV12_BUFFER_CONFIG *img, int width,
                                          int height, int subsampling_x,
                                          int subsampling_y, int border) {
  const int aligned_width = (width + 7) & ~7;
  const int aligned_height = (height + 7) & ~7;
  const int y_stride = ((aligned_width + 2 * border) + 31) & ~31;
  img->y_crop_width = width;
  img->y_crop_height = height;
  img->y_width = aligned_width;
  img->y_height = aligned_height;
  img->y_stride = y_stride;
  img->uv_crop_width = (width + subsampling_x) >> subsampling_x;
  img->uv_crop_height = (height + subsampling_y) >> subsampling_y;
  img->uv_width = aligned_width >> subsampling_x;
  img->uv_height = aligned_height >> subsampling_y;
  img->uv_stride = y_stride >> subsampling_x;
  img->border = border;
  img->subsampling_x = subsampling_x;
  img->subsampling_y = subsampling_y;
}

// Returns true when av2_copy_and_extend_frame(src, dst) writes every sample of
// a buffer allocated with the given geometry: the guaranteed copy-and-extend
// footprint covers each plane's full stride and row count, and there is no
// alignment shift or unwritten chroma plane. In that case the allocation does
// not need to be zeroed first.
static bool lookahead_plane_fully_covered(int plane_stride, int plane_rows,
                                          int crop_width, int crop_height,
                                          int extend_left, int extend_top,
                                          int extend_right, int extend_bottom) {
  if (crop_width <= 0 || crop_height <= 0) return false;
  if (extend_left < 0 || extend_top < 0 || extend_right < 0 ||
      extend_bottom < 0)
    return false;
  const int linesize = extend_left + crop_width + extend_right;
  const int rows = extend_top + crop_height + extend_bottom;
  return linesize == plane_stride && rows == plane_rows;
}

static bool lookahead_push_fills_whole_buffer(const YV12_BUFFER_CONFIG *src,
                                              int width, int height, int ss_x,
                                              int ss_y, int border,
                                              int byte_alignment) {
  if (byte_alignment != 0 || src->monochrome) return false;
  if (src->subsampling_x != ss_x || src->subsampling_y != ss_y) return false;
  const int aligned_width = (width + 7) & ~7;
  const int aligned_height = (height + 7) & ~7;
  const int y_stride = ((aligned_width + 2 * border) + 31) & ~31;
  const int uv_stride = y_stride >> ss_x;
  const int uv_height = aligned_height >> ss_y;
  const int uv_border_h = border >> ss_y;
  const int et_y = border;
  const int el_y = border;
  const int er_y =
      AVMMAX(src->y_width + border, ALIGN_POWER_OF_TWO(src->y_width, 6)) -
      src->y_crop_width;
  const int eb_y =
      AVMMAX(src->y_height + border, ALIGN_POWER_OF_TWO(src->y_height, 6)) -
      src->y_crop_height;
  if (!lookahead_plane_fully_covered(y_stride, aligned_height + 2 * border,
                                     src->y_crop_width, src->y_crop_height,
                                     el_y, et_y, er_y, eb_y))
    return false;
  const int et_uv = et_y >> ss_y;
  const int el_uv = el_y >> ss_x;
  const int eb_uv = eb_y >> ss_y;
  const int er_uv = er_y >> ss_x;
  // Both chroma planes share the same geometry and extent.
  if (!lookahead_plane_fully_covered(uv_stride, uv_height + 2 * uv_border_h,
                                     src->uv_crop_width, src->uv_crop_height,
                                     el_uv, et_uv, er_uv, eb_uv))
    return false;
  return true;
}

static void lookahead_lock(struct lookahead_ctx *ctx) {
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&ctx->mu);
#else
  (void)ctx;
#endif
}

static void lookahead_unlock(struct lookahead_ctx *ctx) {
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&ctx->mu);
#else
  (void)ctx;
#endif
}

static void lookahead_broadcast_locked(struct lookahead_ctx *ctx) {
#if CONFIG_MULTITHREAD
  pthread_cond_broadcast(&ctx->cv);
#else
  (void)ctx;
#endif
}

static void lookahead_wait_locked(struct lookahead_ctx *ctx) {
#if CONFIG_MULTITHREAD
  pthread_cond_wait(&ctx->cv, &ctx->mu);
#else
  (void)ctx;
#endif
}

static struct lookahead_entry *lookahead_find_seq_locked(
    struct lookahead_ctx *ctx, int64_t seq) {
  for (int i = 0; i < ctx->max_sz; ++i) {
    struct lookahead_entry *e = &ctx->buf[i];
    if (e->seq == seq && e->ingest_state != 0) return e;
  }
  return NULL;
}

// Publish the contiguous prefix of completed ingestion jobs. Entries whose
// planes finished out of order stay hidden (state 2) until every predecessor
// has been published, so consumers observe one ordered release boundary.
static int lookahead_advance_published_locked(
    struct lookahead_ctx *ctx, struct lookahead_entry **published, int cap) {
  int n = 0;
  for (;;) {
    struct lookahead_entry *e =
        lookahead_find_seq_locked(ctx, ctx->published_prefix);
    if (e == NULL || e->ingest_state != 2) break;
    e->ingest_state = 3;
    ctx->published_prefix++;
    if (published != NULL && n < cap) published[n++] = e;
  }
  return n;
}

static void lookahead_notify_published(struct lookahead_ctx *ctx,
                                       struct lookahead_entry **published,
                                       int n) {
  if (n <= 0) return;
  av2_lookahead_publish_cb fns[LOOKAHEAD_MAX_PUBLISH_CALLBACKS];
  void *users[LOOKAHEAD_MAX_PUBLISH_CALLBACKS];
  int num = 0;
  lookahead_lock(ctx);
  num = ctx->num_publish_cbs;
  for (int i = 0; i < num; ++i) {
    fns[i] = ctx->publish_cbs[i].fn;
    users[i] = ctx->publish_cbs[i].user;
  }
  lookahead_unlock(ctx);
  for (int i = 0; i < n; ++i) {
    for (int c = 0; c < num; ++c) {
      if (fns[c] != NULL) fns[c](users[c], published[i]);
    }
  }
}

static void *lookahead_ingest_worker_main(void *arg);

static void lookahead_ensure_workers_locked(struct lookahead_ctx *ctx) {
#if CONFIG_MULTITHREAD
  if (ctx->ingest_threads_started) return;
  int started = 0;
  for (int i = 0; i < LOOKAHEAD_INGEST_THREADS; ++i) {
    if (pthread_create(&ctx->ingest_threads[i], NULL,
                       lookahead_ingest_worker_main, ctx) == 0) {
      ++started;
    } else {
      break;
    }
  }
  ctx->ingest_threads_started = started;
#endif
}

static void lookahead_complete_task(struct lookahead_ingest_task *task,
                                    int failed);

static void lookahead_run_task_inline(struct lookahead_ingest_task *task) {
  struct lookahead_ingest_job *job = task->job;
  int fail = job->ingest(job->arg, &job->entry->img, task->plane);
  lookahead_complete_task(task, fail);
}

static void *lookahead_ingest_worker_main(void *arg) {
#if CONFIG_MULTITHREAD
  struct lookahead_ctx *ctx = (struct lookahead_ctx *)arg;
  lookahead_lock(ctx);
  for (;;) {
    while (ctx->task_count == 0 && !ctx->ingest_shutdown) {
      lookahead_wait_locked(ctx);
    }
    if (ctx->task_count == 0 && ctx->ingest_shutdown) break;
    struct lookahead_ingest_task task = ctx->tasks[ctx->task_head];
    if (++ctx->task_head >= ctx->task_capacity) ctx->task_head = 0;
    ctx->task_count--;
    lookahead_unlock(ctx);
    struct lookahead_ingest_job *job = task.job;
    int fail = job->ingest(job->arg, &job->entry->img, task.plane);
    lookahead_complete_task(&task, fail);
    lookahead_lock(ctx);
  }
  lookahead_unlock(ctx);
#else
  (void)arg;
#endif
  return NULL;
}

static void lookahead_complete_task(struct lookahead_ingest_task *task,
                                    int failed) {
  struct lookahead_ingest_job *job = task->job;
  struct lookahead_ctx *ctx = job->ctx;
  av2_lookahead_release_fn release_fn = NULL;
  void *release_arg = NULL;
  struct lookahead_entry *published[8];
  int num_published = 0;
  int completed_frame = 0;
  lookahead_lock(ctx);
  if (failed) job->failed = 1;
  const int remaining = --job->pending;
  if (remaining == 0) {
    completed_frame = 1;
    release_fn = job->release;
    release_arg = job->arg;
    struct lookahead_entry *entry = job->entry;
    if (entry->generation == job->generation && entry->seq == job->seq &&
        entry->ingest_state == 1) {
      entry->ingest_failed = job->failed;
      if (job->failed) ctx->ingest_error = 1;
      entry->ingest_state = 2;
    } else {
      // The slot was recycled or invalidated while ingestion was in flight.
      ctx->ingest_error = 1;
    }
    num_published =
        lookahead_advance_published_locked(ctx, published, 8);
    avm_free(job);
    lookahead_broadcast_locked(ctx);
  }
  lookahead_unlock(ctx);
  if (release_fn) release_fn(release_arg);
  lookahead_notify_published(ctx, published, num_published);
  if (completed_frame) {
    // Publish callbacks may pin/queue the entry; keep the frame counted as in
    // flight until they return so flush/destroy waits for them.
    lookahead_lock(ctx);
    ctx->frames_in_flight--;
    lookahead_broadcast_locked(ctx);
    lookahead_unlock(ctx);
  }
}

static void lookahead_enqueue_job(struct lookahead_ctx *ctx,
                                  struct lookahead_ingest_job *job) {
  lookahead_lock(ctx);
  lookahead_ensure_workers_locked(ctx);
  job->pending = job->n_planes;
  ctx->frames_in_flight++;
  int inline_run = 0;
  int inline_count = 0;
  struct lookahead_ingest_task inline_tasks[MAX_MB_PLANE];
  for (int i = 0; i < job->n_planes; ++i) {
    struct lookahead_ingest_task task;
    task.job = job;
    task.plane = i;
    if (ctx->ingest_threads_started > 0 &&
        ctx->task_count < ctx->task_capacity) {
      ctx->tasks[ctx->task_tail] = task;
      if (++ctx->task_tail >= ctx->task_capacity) ctx->task_tail = 0;
      ctx->task_count++;
      ctx->ingest_pending_jobs++;
    } else {
      // No threads (CONFIG_MULTITHREAD=0, spawn failure, or queue pressure):
      // run this plane job inline after releasing the mutex.
      inline_run = 1;
      inline_tasks[inline_count++] = task;
    }
  }
  lookahead_broadcast_locked(ctx);
  lookahead_unlock(ctx);
  if (inline_run) {
    for (int i = 0; i < inline_count; ++i) {
      lookahead_run_task_inline(&inline_tasks[i]);
    }
  }
}

static int lookahead_reserve_locked(
    struct lookahead_ctx *ctx, int width, int height, int uv_width,
    int uv_height, int subsampling_x, int subsampling_y, bool monochrome,
    bool full_buffer_fill, const avm_metadata_array_t *metadata,
    int64_t ts_start, int64_t ts_end, int disp_order_hint,
    avm_enc_frame_flags_t flags, bool alloc_pyramid,
    struct lookahead_entry **out_entry, uint32_t *out_generation,
    int64_t *out_seq) {
  assert(ctx->read_ctxs[ENCODE_STAGE].valid == 1);
  if (ctx->read_ctxs[ENCODE_STAGE].sz + 1 + MAX_PRE_FRAMES > ctx->max_sz)
    return 1;
  if (ctx->read_ctxs[LAP_STAGE].valid &&
      ctx->read_ctxs[LAP_STAGE].sz + 1 + MAX_PRE_FRAMES > ctx->max_sz)
    return 1;

  // Backpressure: wait until the destination slot has finished any earlier
  // ingestion and been handed back by all readers. This also bounds memory
  // retention for slow consumers.
  struct lookahead_entry *buf = ctx->buf + ctx->write_idx;
  while (buf->ingest_state == 1 || buf->ingest_state == 2 ||
         buf->pin_count > 0) {
    // If a frame is still reserved/queued or pinned in this slot, wait for it
    // to retire before overwriting pixels.
    lookahead_broadcast_locked(ctx);
    lookahead_wait_locked(ctx);
    buf = ctx->buf + ctx->write_idx;
  }

  const int old_write_idx = ctx->write_idx;
  const int old_updated_idx = ctx->updated_idx;
  const int old_encode_sz = ctx->read_ctxs[ENCODE_STAGE].sz;
  const int old_lap_sz = ctx->read_ctxs[LAP_STAGE].sz;
  ctx->read_ctxs[ENCODE_STAGE].sz++;
  if (ctx->read_ctxs[LAP_STAGE].valid) ctx->read_ctxs[LAP_STAGE].sz++;
  if (++ctx->write_idx >= ctx->max_sz) ctx->write_idx -= ctx->max_sz;
  if (++ctx->updated_idx >= ctx->max_sz) ctx->updated_idx -= ctx->max_sz;
  assert(ctx->updated_idx < ctx->max_sz);

  const int new_dimensions = width != buf->img.y_crop_width ||
                             height != buf->img.y_crop_height ||
                             uv_width != buf->img.uv_crop_width ||
                             uv_height != buf->img.uv_crop_height;
  const int larger_dimensions =
      width > buf->img.y_width || height > buf->img.y_height ||
      uv_width > buf->img.uv_width || uv_height > buf->img.uv_height;
  assert(!larger_dimensions || new_dimensions);

  if (buf->img.buffer_alloc == NULL) {
    YV12_BUFFER_CONFIG new_img;
    memset(&new_img, 0, sizeof(new_img));
    // The caller computed full_buffer_fill against the incoming frame
    // geometry (including custom upshift submissions).
    const int alloc_error =
        full_buffer_fill
            ? avm_alloc_frame_buffer_uncleared(
                  &new_img, ctx->init_width, ctx->init_height,
                  ctx->init_subsampling_x, ctx->init_subsampling_y,
                  ctx->border_in_pixels, ctx->byte_alignment,
                  ctx->alloc_pyramid)
            : avm_alloc_frame_buffer(
                  &new_img, ctx->init_width, ctx->init_height,
                  ctx->init_subsampling_x, ctx->init_subsampling_y,
                  ctx->border_in_pixels, ctx->byte_alignment,
                  ctx->alloc_pyramid);
    if (alloc_error) {
      ctx->write_idx = old_write_idx;
      ctx->updated_idx = old_updated_idx;
      ctx->read_ctxs[ENCODE_STAGE].sz = old_encode_sz;
      ctx->read_ctxs[LAP_STAGE].sz = old_lap_sz;
      return 1;
    }
    buf->img = new_img;
    buf->has_storage = true;
  }

  if (larger_dimensions) {
    YV12_BUFFER_CONFIG new_img;
    memset(&new_img, 0, sizeof(new_img));
    if (avm_alloc_frame_buffer(&new_img, width, height, subsampling_x,
                               subsampling_y, AVM_BORDER_IN_PIXELS, 0,
                               alloc_pyramid)) {
      ctx->write_idx = old_write_idx;
      ctx->updated_idx = old_updated_idx;
      ctx->read_ctxs[ENCODE_STAGE].sz = old_encode_sz;
      ctx->read_ctxs[LAP_STAGE].sz = old_lap_sz;
      return 1;
    }
    avm_free_frame_buffer(&buf->img);
    buf->img = new_img;
    buf->has_storage = true;
  } else if (new_dimensions) {
    buf->img.y_crop_width = width;
    buf->img.y_crop_height = height;
    buf->img.uv_crop_width = uv_width;
    buf->img.uv_crop_height = uv_height;
    buf->img.subsampling_x = subsampling_x;
    buf->img.subsampling_y = subsampling_y;
  }
  buf->img.monochrome = monochrome;

  buf->ts_start = ts_start;
  buf->ts_end = ts_end;
  buf->flags = flags;
  buf->disp_order_hint = disp_order_hint;
  if (buf->img.metadata != NULL || metadata != NULL) {
    avm_remove_metadata_from_frame_buffer(&buf->img);
    avm_copy_metadata_to_frame_buffer(&buf->img, metadata);
  }

  // Generation tags let stale worker completions be detected after reuse.
  uint32_t gen = buf->generation + 1;
  if (gen == 0) gen = 1;
  buf->generation = gen;
  buf->seq = ctx->next_seq++;
  buf->ingest_state = 1;
  buf->ingest_failed = 0;
  buf->pin_count = 0;
  *out_entry = buf;
  *out_generation = gen;
  *out_seq = buf->seq;
  return 0;
}

struct lookahead_yv12_ingest_arg {
  YV12_BUFFER_CONFIG src;
};

static int lookahead_yv12_ingest(void *arg, YV12_BUFFER_CONFIG *dst,
                                 int plane) {
  struct lookahead_yv12_ingest_arg *a =
      (struct lookahead_yv12_ingest_arg *)arg;
  av2_copy_and_extend_frame_plane(&a->src, dst, plane);
  return 0;
}

static void lookahead_yv12_release(void *arg) { avm_free(arg); }

void av2_lookahead_destroy(struct lookahead_ctx *ctx) {
  if (ctx) {
    if (ctx->buf) {
      // Wait for any in-flight ingestion so workers never touch freed input.
      av2_lookahead_flush_ingest(ctx);
#if CONFIG_MULTITHREAD
      lookahead_lock(ctx);
      ctx->ingest_shutdown = 1;
      lookahead_broadcast_locked(ctx);
      const int started = ctx->ingest_threads_started;
      lookahead_unlock(ctx);
      for (int i = 0; i < started; ++i) {
        pthread_join(ctx->ingest_threads[i], NULL);
      }
      pthread_cond_destroy(&ctx->cv);
      pthread_mutex_destroy(&ctx->mu);
#endif
      avm_free(ctx->tasks);
      ctx->tasks = NULL;
      for (int i = 0; i < ctx->max_sz; i++) {
        struct lookahead_entry *entry = &ctx->buf[i];
        if (entry->has_storage) {
          avm_free_frame_buffer(&entry->img);
          entry->has_storage = false;
        } else if (entry->img.metadata != NULL) {
          // Metadata may be attached independently of backing storage.
          avm_remove_metadata_from_frame_buffer(&entry->img);
        }
        assert(entry->img.buffer_alloc == NULL &&
               entry->img.buffer_alloc_sz == 0 &&
               entry->img.y_pyramid == NULL && entry->img.corners == NULL &&
               entry->img.metadata == NULL);
      }
      free(ctx->buf);
    } else {
#if CONFIG_MULTITHREAD
      pthread_cond_destroy(&ctx->cv);
      pthread_mutex_destroy(&ctx->mu);
#endif
    }
    free(ctx);
  }
}

struct lookahead_ctx *av2_lookahead_init(
    int width, int height, int subsampling_x, int subsampling_y, int depth,
    const int border_in_pixels, int byte_alignment, int num_lap_buffers,
    int num_extra_buffers, bool alloc_pyramid) {
  struct lookahead_ctx *ctx = NULL;
  int lag_in_frames = AVMMAX(1, depth);

  // Add the lags to depth and clamp
  depth += num_lap_buffers;
  depth = clamp(depth, 1, MAX_TOTAL_BUFFERS);

  // Allocate memory to keep previous source frames available.
  depth += MAX_PRE_FRAMES;
  depth += num_extra_buffers;
  // Allocate the lookahead structures
  ctx = calloc(1, sizeof(*ctx));
  if (ctx) {
#if CONFIG_MULTITHREAD
    if (pthread_mutex_init(&ctx->mu, NULL) != 0) goto fail;
    if (pthread_cond_init(&ctx->cv, NULL) != 0) {
      pthread_mutex_destroy(&ctx->mu);
      goto fail;
    }
#endif
    ctx->max_sz = depth;
    ctx->read_ctxs[ENCODE_STAGE].pop_sz =
        ctx->max_sz - MAX_PRE_FRAMES - num_extra_buffers;
    ctx->extra_sz = num_extra_buffers;
    ctx->updated_idx = 0;
    ctx->read_ctxs[ENCODE_STAGE].valid = 1;
    if (num_lap_buffers) {
      ctx->read_ctxs[LAP_STAGE].pop_sz = lag_in_frames;
      ctx->read_ctxs[LAP_STAGE].valid = 1;
    }
    ctx->init_width = width;
    ctx->init_height = height;
    ctx->init_subsampling_x = subsampling_x;
    ctx->init_subsampling_y = subsampling_y;
    ctx->border_in_pixels = border_in_pixels;
    ctx->byte_alignment = byte_alignment;
    ctx->alloc_pyramid = alloc_pyramid;
    ctx->next_seq = 0;
    ctx->published_prefix = 0;
    ctx->frames_in_flight = 0;
    ctx->ingest_error = 0;
    ctx->ingest_shutdown = 0;
    ctx->task_capacity = depth * MAX_MB_PLANE + 16;
    ctx->tasks = calloc((size_t)ctx->task_capacity, sizeof(*ctx->tasks));
    if (!ctx->tasks) goto fail;
    ctx->buf = calloc(depth, sizeof(*ctx->buf));
    if (!ctx->buf) goto fail;
    for (int i = 0; i < depth; i++) {
      init_lookahead_image_geometry(&ctx->buf[i].img, width, height,
                                    subsampling_x, subsampling_y,
                                    border_in_pixels);
      ctx->buf[i].seq = -1;
      ctx->buf[i].ingest_state = 0;
    }
  }
  return ctx;
fail:
  av2_lookahead_destroy(ctx);
  return NULL;
}

static int lookahead_submit_internal(
    struct lookahead_ctx *ctx, int width, int height, int uv_width,
    int uv_height, int subsampling_x, int subsampling_y, bool monochrome,
    bool full_buffer_fill, const avm_metadata_array_t *metadata,
    int64_t ts_start, int64_t ts_end, int disp_order_hint,
    avm_enc_frame_flags_t flags, bool alloc_pyramid,
    av2_lookahead_ingest_fn ingest, av2_lookahead_release_fn release, void *arg,
    int n_planes, int wait_publish) {
  struct lookahead_entry *entry = NULL;
  uint32_t generation = 0;
  int64_t seq = 0;
  lookahead_lock(ctx);
  const int res = lookahead_reserve_locked(
      ctx, width, height, uv_width, uv_height, subsampling_x, subsampling_y,
      monochrome, full_buffer_fill, metadata, ts_start, ts_end,
      disp_order_hint, flags, alloc_pyramid, &entry, &generation, &seq);
  lookahead_unlock(ctx);
  if (res) {
    if (release) release(arg);
    return 1;
  }
  struct lookahead_ingest_job *job =
      (struct lookahead_ingest_job *)avm_malloc(sizeof(*job));
  if (job == NULL) {
    lookahead_lock(ctx);
    entry->ingest_failed = 1;
    entry->ingest_state = 2;
    ctx->ingest_error = 1;
    struct lookahead_entry *published[8];
    int num_published =
        lookahead_advance_published_locked(ctx, published, 8);
    lookahead_broadcast_locked(ctx);
    lookahead_unlock(ctx);
    lookahead_notify_published(ctx, published, num_published);
    if (release) release(arg);
    return 1;
  }
  memset(job, 0, sizeof(*job));
  job->ctx = ctx;
  job->entry = entry;
  job->generation = generation;
  job->seq = seq;
  job->n_planes = n_planes < 1 ? 1 : n_planes;
  job->ingest = ingest;
  job->release = release;
  job->arg = arg;
  lookahead_enqueue_job(ctx, job);

  if (wait_publish) {
    lookahead_lock(ctx);
    while (entry->ingest_state < 3 && ctx->published_prefix <= seq) {
      if (entry->ingest_state == 0) break;
      lookahead_wait_locked(ctx);
    }
    const int failed = entry->ingest_failed || ctx->ingest_error;
    lookahead_unlock(ctx);
    return failed ? 1 : 0;
  }
  return 0;
}

int av2_lookahead_push_async(struct lookahead_ctx *ctx,
                             const YV12_BUFFER_CONFIG *src, int64_t ts_start,
                             int64_t ts_end, int disp_order_hint,
                             avm_enc_frame_flags_t flags, bool alloc_pyramid) {
  if (ctx == NULL || src == NULL) return 1;
  struct lookahead_yv12_ingest_arg *arg =
      (struct lookahead_yv12_ingest_arg *)avm_malloc(sizeof(*arg));
  if (!arg) return 1;
  memset(arg, 0, sizeof(*arg));
  arg->src = *src;
  const int width = src->y_crop_width;
  const int height = src->y_crop_height;
  const int uv_width = src->uv_crop_width;
  const int uv_height = src->uv_crop_height;
  const bool full_buffer_fill = lookahead_push_fills_whole_buffer(
      src, ctx->init_width, ctx->init_height, ctx->init_subsampling_x,
      ctx->init_subsampling_y, ctx->border_in_pixels, ctx->byte_alignment);
  const int n_planes = src->monochrome ? 1 : 3;
  return lookahead_submit_internal(
      ctx, width, height, uv_width, uv_height, src->subsampling_x,
      src->subsampling_y, src->monochrome, full_buffer_fill, src->metadata,
      ts_start, ts_end, disp_order_hint, flags, alloc_pyramid,
      lookahead_yv12_ingest, lookahead_yv12_release, arg, n_planes, 0);
}

int av2_lookahead_push(struct lookahead_ctx *ctx, const YV12_BUFFER_CONFIG *src,
                       int64_t ts_start, int64_t ts_end, int disp_order_hint,
                       avm_enc_frame_flags_t flags, bool alloc_pyramid) {
  if (ctx == NULL || src == NULL) return 1;
  struct lookahead_yv12_ingest_arg *arg =
      (struct lookahead_yv12_ingest_arg *)avm_malloc(sizeof(*arg));
  if (!arg) return 1;
  memset(arg, 0, sizeof(*arg));
  arg->src = *src;
  const int width = src->y_crop_width;
  const int height = src->y_crop_height;
  const int uv_width = src->uv_crop_width;
  const int uv_height = src->uv_crop_height;
  const bool full_buffer_fill = lookahead_push_fills_whole_buffer(
      src, ctx->init_width, ctx->init_height, ctx->init_subsampling_x,
      ctx->init_subsampling_y, ctx->border_in_pixels, ctx->byte_alignment);
  const int n_planes = src->monochrome ? 1 : 3;
  return lookahead_submit_internal(
      ctx, width, height, uv_width, uv_height, src->subsampling_x,
      src->subsampling_y, src->monochrome, full_buffer_fill, src->metadata,
      ts_start, ts_end, disp_order_hint, flags, alloc_pyramid,
      lookahead_yv12_ingest, lookahead_yv12_release, arg, n_planes, 1);
}

int av2_lookahead_submit_custom(
    struct lookahead_ctx *ctx, int width, int height, int uv_width,
    int uv_height, int subsampling_x, int subsampling_y, bool monochrome,
    bool full_buffer_fill, const avm_metadata_array_t *metadata,
    int64_t ts_start, int64_t ts_end, int disp_order_hint,
    avm_enc_frame_flags_t flags, bool alloc_pyramid,
    av2_lookahead_ingest_fn ingest, av2_lookahead_release_fn release, void *arg,
    int n_planes, int wait_publish) {
  if (ctx == NULL || ingest == NULL) {
    if (release) release(arg);
    return 1;
  }
  return lookahead_submit_internal(
      ctx, width, height, uv_width, uv_height, subsampling_x, subsampling_y,
      monochrome, full_buffer_fill, metadata, ts_start, ts_end,
      disp_order_hint, flags, alloc_pyramid, ingest, release, arg, n_planes,
      wait_publish);
}

int av2_lookahead_flush_ingest(struct lookahead_ctx *ctx) {
  if (ctx == NULL) return 0;
  lookahead_lock(ctx);
  while (ctx->frames_in_flight > 0 || ctx->task_count > 0) {
    if (ctx->ingest_threads_started == 0 && ctx->task_count > 0) {
      // No workers: execute queued tasks inline on this thread.
      struct lookahead_ingest_task task = ctx->tasks[ctx->task_head];
      if (++ctx->task_head >= ctx->task_capacity) ctx->task_head = 0;
      ctx->task_count--;
      lookahead_unlock(ctx);
      lookahead_run_task_inline(&task);
      lookahead_lock(ctx);
      continue;
    }
    lookahead_wait_locked(ctx);
  }
  const int err = ctx->ingest_error;
  lookahead_unlock(ctx);
  return err;
}

static void lookahead_wait_entry_locked(struct lookahead_ctx *ctx,
                                        struct lookahead_entry *entry) {
  if (entry == NULL) return;
  while (entry->ingest_state == 1 || entry->ingest_state == 2) {
    lookahead_wait_locked(ctx);
  }
}

struct lookahead_entry *av2_lookahead_leave(struct lookahead_ctx *ctx,
                                            int left_disp_order_hint,
                                            COMPRESSOR_STAGE stage) {
  (void)left_disp_order_hint;
  // order hint must be set so that the lookahead buffer can track which entry
  (void)stage;
  struct lookahead_entry *buf = NULL;
  if (ctx) {
    av2_lookahead_flush_ingest(ctx);
    lookahead_lock(ctx);
    assert(ctx->read_ctxs[stage].valid == 1);
    ctx->read_ctxs[ENCODE_STAGE].read_idx = ctx->updated_idx;
    ctx->write_idx = ctx->updated_idx;
    lookahead_unlock(ctx);
  }
  return buf;
}

void bru_lookahead_buf_refresh(struct lookahead_ctx *ctx,
                               int refresh_frame_flags,
                               RefCntBuffer *const ref_frame_map[REF_FRAMES],
                               COMPRESSOR_STAGE stage) {
  if (ctx) {
    // Entry swapping reorders the ring, which cannot overlap in-flight plane
    // copies into an entry slot. Drain ingestion first.
    av2_lookahead_flush_ingest(ctx);
    lookahead_lock(ctx);
    assert(ctx->read_ctxs[stage].valid == 1);
    int last_idx = ctx->updated_idx - 1;
    if (last_idx < 0) last_idx += ctx->max_sz;
    for (int ref_frame = 0; ref_frame < REF_FRAMES; ref_frame++) {
      if (((refresh_frame_flags >> ref_frame) & 1) == 1 &&
          ref_frame_map[ref_frame]) {
        int target_disp_order = ref_frame_map[ref_frame]->display_order_hint;
        bool use_free_fb = false;
        for (int j = 0; j < ref_frame; j++) {
          if (ref_frame_map[j] &&
              target_disp_order == (int)ref_frame_map[j]->display_order_hint) {
            use_free_fb = true;
          }
        }
        if (use_free_fb) {
          lookahead_unlock(ctx);
          return;
        }
        int found_idx = -1;
        for (int k = 0; k < last_idx; k++) {
          if ((int)ctx->buf[k].disp_order_hint == target_disp_order) {
            found_idx = k;
            break;
          }
        }
        if (found_idx >= 0) {
          // swap last with found
          struct lookahead_entry temp = ctx->buf[found_idx];
          ctx->buf[found_idx] = ctx->buf[last_idx];
          ctx->buf[last_idx] = temp;
          ctx->updated_idx--;
          last_idx--;
        }
      }
    }
    ctx->updated_idx = last_idx + 1;
    if (ctx->updated_idx >= ctx->max_sz) ctx->updated_idx -= ctx->max_sz;
    ctx->read_ctxs[stage].read_idx = ctx->updated_idx;
    ctx->write_idx = ctx->updated_idx;
    lookahead_unlock(ctx);
  }
}

struct lookahead_entry *av2_lookahead_pop(struct lookahead_ctx *ctx, int drain,
                                          COMPRESSOR_STAGE stage) {
  struct lookahead_entry *buf = NULL;
  if (ctx) {
    lookahead_lock(ctx);
    struct read_ctx *read_ctx = &ctx->read_ctxs[stage];
    assert(read_ctx->valid == 1);
    if (read_ctx->sz && (drain || read_ctx->sz == read_ctx->pop_sz)) {
      buf = pop(ctx, &read_ctx->read_idx);
      read_ctx->sz--;
      lookahead_wait_entry_locked(ctx, buf);
    }
    lookahead_unlock(ctx);
  }
  return buf;
}

struct lookahead_entry *av2_lookahead_peek(struct lookahead_ctx *ctx, int index,
                                           COMPRESSOR_STAGE stage) {
  struct lookahead_entry *buf = NULL;
  struct read_ctx *read_ctx = NULL;
  if (ctx == NULL) {
    return buf;
  }
  lookahead_lock(ctx);
  read_ctx = &ctx->read_ctxs[stage];
  assert(read_ctx->valid == 1);
  if (index >= 0) {
    // Forward peek
    if (index < read_ctx->sz + ctx->extra_sz) {
      index += read_ctx->read_idx;
      if (index >= ctx->max_sz) index -= ctx->max_sz;
      buf = ctx->buf + index;
    }
  } else if (index < 0) {
    // Backward peek
    if (-index <= MAX_PRE_FRAMES + ctx->extra_sz) {
      index += (int)(read_ctx->read_idx);
      if (index < 0) index += (int)(ctx->max_sz);
      buf = ctx->buf + index;
    }
  }
  lookahead_wait_entry_locked(ctx, buf);
  lookahead_unlock(ctx);

  return buf;
}

int av2_lookahead_peek_range(struct lookahead_ctx *ctx, int index, int max_count,
                             COMPRESSOR_STAGE stage,
                             struct lookahead_entry *spans[2], int counts[2]) {
  if (spans) spans[0] = spans[1] = NULL;
  if (counts) counts[0] = counts[1] = 0;
  if (ctx == NULL || max_count <= 0) return 0;

  lookahead_lock(ctx);
  const struct read_ctx *read_ctx = &ctx->read_ctxs[stage];
  assert(read_ctx->valid == 1);
  const int forward_limit = read_ctx->sz + ctx->extra_sz;
  int available;
  if (index >= 0) {
    available = index < forward_limit ? forward_limit - index : 0;
  } else {
    const int history_limit = MAX_PRE_FRAMES + ctx->extra_sz;
    if (index < -history_limit) {
      lookahead_unlock(ctx);
      return 0;
    }
    available = -index + forward_limit;
  }
  if (available > max_count) available = max_count;
  if (available > ctx->max_sz) available = ctx->max_sz;
  if (available <= 0) {
    lookahead_unlock(ctx);
    return 0;
  }

  int start = (read_ctx->read_idx + index) % ctx->max_sz;
  if (start < 0) start += ctx->max_sz;
  // Ensure every entry covered by the returned range has been published so
  // callers never inspect partially copied flags/pixels.
  for (int k = 0; k < available; ++k) {
    int idx = start + k;
    if (idx >= ctx->max_sz) idx -= ctx->max_sz;
    lookahead_wait_entry_locked(ctx, &ctx->buf[idx]);
  }
  int first = ctx->max_sz - start;
  if (first > available) first = available;
  if (spans) spans[0] = ctx->buf + start;
  if (counts) counts[0] = first;
  const int second = available - first;
  if (second > 0) {
    if (spans) spans[1] = ctx->buf;
    if (counts) counts[1] = second;
  }
  lookahead_unlock(ctx);
  return available;
}

int av2_lookahead_depth(struct lookahead_ctx *ctx, COMPRESSOR_STAGE stage) {
  struct read_ctx *read_ctx = NULL;
  assert(ctx != NULL);
  lookahead_lock(ctx);
  read_ctx = &ctx->read_ctxs[stage];
  assert(read_ctx->valid == 1);
  const int depth = read_ctx->sz;
  lookahead_unlock(ctx);
  return depth;
}

int av2_lookahead_pop_sz(struct lookahead_ctx *ctx, COMPRESSOR_STAGE stage) {
  struct read_ctx *read_ctx = NULL;
  assert(ctx != NULL);

  read_ctx = &ctx->read_ctxs[stage];
  assert(read_ctx->valid == 1);
  return read_ctx->pop_sz;
}

void av2_lookahead_add_publish_callback(struct lookahead_ctx *ctx,
                                        av2_lookahead_publish_cb fn,
                                        void *user) {
  if (ctx == NULL || fn == NULL) return;
  lookahead_lock(ctx);
  if (ctx->num_publish_cbs < LOOKAHEAD_MAX_PUBLISH_CALLBACKS) {
    int i = ctx->num_publish_cbs++;
    ctx->publish_cbs[i].fn = fn;
    ctx->publish_cbs[i].user = user;
  }
  lookahead_unlock(ctx);
}

void av2_lookahead_pin_entry(struct lookahead_ctx *ctx,
                             struct lookahead_entry *entry) {
  if (ctx == NULL || entry == NULL) return;
  lookahead_lock(ctx);
  entry->pin_count++;
  lookahead_unlock(ctx);
}

void av2_lookahead_unpin_entry(struct lookahead_ctx *ctx,
                               struct lookahead_entry *entry) {
  if (ctx == NULL || entry == NULL) return;
  lookahead_lock(ctx);
  if (entry->pin_count > 0) entry->pin_count--;
  lookahead_broadcast_locked(ctx);
  lookahead_unlock(ctx);
}

int av2_lookahead_query_entry(struct lookahead_ctx *ctx,
                              const YV12_BUFFER_CONFIG *img, int64_t *seq,
                              uint32_t *generation, int *disp_order_hint,
                              avm_enc_frame_flags_t *flags) {
  if (ctx == NULL || img == NULL) return 0;
  int found = 0;
  lookahead_lock(ctx);
  for (int i = 0; i < ctx->max_sz; ++i) {
    if (&ctx->buf[i].img == img) {
      if (seq) *seq = ctx->buf[i].seq;
      if (generation) *generation = ctx->buf[i].generation;
      if (disp_order_hint) *disp_order_hint = ctx->buf[i].disp_order_hint;
      if (flags) *flags = ctx->buf[i].flags;
      found = ctx->buf[i].ingest_state == 3;
      break;
    }
  }
  lookahead_unlock(ctx);
  return found;
}
