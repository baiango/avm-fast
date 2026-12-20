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

#include "config/avm_config.h"
#include "config/avm_scale_rtcd.h"

#include "avm_dsp/avm_dsp_common.h"
#include "avm_mem/avm_mem.h"
#include "av2/common/av2_loopfilter.h"
#include "av2/common/entropymode.h"
#include "av2/common/av2_common_int.h"
#include "av2/common/thread_common.h"
#include "av2/common/reconinter.h"
#include "av2/common/resize.h"
#include "av2/common/restoration.h"
#include "av2/common/ccso.h"
#include "av2/common/tip.h"

static int g_lfmt_runnable_workers = 0;

void av2_lfmt_track_runnable_workers(int delta) {
#if CONFIG_MULTITHREAD
  (void)__atomic_add_fetch(&g_lfmt_runnable_workers, delta, __ATOMIC_RELAXED);
#else
  (void)delta;
#endif
}

int av2_lfmt_runnable_workers(void) {
#if CONFIG_MULTITHREAD
  return __atomic_load_n(&g_lfmt_runnable_workers, __ATOMIC_RELAXED);
#else
  return 0;
#endif
}

// Set up nsync by width.
static INLINE int get_sync_range(int width) {
  // nsync numbers are picked by testing. For example, for 4k
  // video, using 4 gives best performance.
  if (width < 640)
    return 1;
  else if (width <= 1280)
    return 2;
  else if (width <= 4096)
    return 4;
  else
    return 8;
}

#define AV2_LF_NEED_NONE 0x7fffffff

typedef struct AV2LfEncRowNeeds {
  int need[2];
  char pad[128 - 2 * sizeof(int)];
} AV2LfEncRowNeeds;

// Encoder-private per-producer wake-threshold side storage trails the lfdata
// array in the same allocation and is 128-byte aligned per producer row.
static INLINE AV2LfEncRowNeeds *lf_enc_needs_base(const AV2LfSync *lf_sync) {
  const size_t lfdata_bytes =
      (size_t)lf_sync->num_workers * sizeof(*lf_sync->lfdata);
  char *const p0 = (char *)lf_sync->lfdata + lfdata_bytes;
  const size_t misalign = (size_t)p0 & 127u;
  char *const aligned = misalign ? p0 + (128u - misalign) : p0;
  return (AV2LfEncRowNeeds *)aligned;
}

static INLINE AV2LfEncRowNeeds *lf_enc_row_needs(AV2LfSync *const lf_sync,
                                                 int plane, int row) {
  return &lf_enc_needs_base(lf_sync)[(size_t)plane * lf_sync->rows + row];
}

// Allocate memory for lf row synchronization
static void loop_filter_alloc(AV2LfSync *lf_sync, AV2_COMMON *cm, int rows,
                              int width, int num_workers) {
  lf_sync->rows = rows;
#if CONFIG_MULTITHREAD
  {
    int i, j;

    for (j = 0; j < MAX_MB_PLANE; j++) {
      CHECK_MEM_ERROR(cm, lf_sync->mutex_[j],
                      avm_malloc(sizeof(*(lf_sync->mutex_[j])) * rows));
      if (lf_sync->mutex_[j]) {
        for (i = 0; i < rows; ++i) {
          pthread_mutex_init(&lf_sync->mutex_[j][i], NULL);
        }
      }

      CHECK_MEM_ERROR(cm, lf_sync->cond_[j],
                      avm_malloc(sizeof(*(lf_sync->cond_[j])) * rows));
      if (lf_sync->cond_[j]) {
        for (i = 0; i < rows; ++i) {
          pthread_cond_init(&lf_sync->cond_[j][i], NULL);
        }
      }
    }

    CHECK_MEM_ERROR(cm, lf_sync->job_mutex,
                    avm_malloc(sizeof(*(lf_sync->job_mutex))));
    if (lf_sync->job_mutex) {
      pthread_mutex_init(lf_sync->job_mutex, NULL);
    }
  }
#endif  // CONFIG_MULTITHREAD
  const size_t lfdata_bytes =
      (size_t)num_workers * sizeof(*(lf_sync->lfdata));
  const size_t needs_bytes =
      (size_t)MAX_MB_PLANE * rows * sizeof(AV2LfEncRowNeeds);
  CHECK_MEM_ERROR(cm, lf_sync->lfdata,
                  avm_malloc(lfdata_bytes + 127 + needs_bytes));
  lf_sync->num_workers = num_workers;
  {
    AV2LfEncRowNeeds *const needs = lf_enc_needs_base(lf_sync);
    for (int j = 0; j < MAX_MB_PLANE; ++j) {
      for (int i = 0; i < rows; ++i) {
        needs[(size_t)j * rows + i].need[0] = AV2_LF_NEED_NONE;
        needs[(size_t)j * rows + i].need[1] = AV2_LF_NEED_NONE;
      }
    }
  }

  for (int j = 0; j < MAX_MB_PLANE; j++) {
    CHECK_MEM_ERROR(cm, lf_sync->cur_sb_col[j],
                    avm_malloc(sizeof(*(lf_sync->cur_sb_col[j])) * rows));
    CHECK_MEM_ERROR(cm, lf_sync->enc_sync[j],
                    avm_memalign(128, sizeof(*(lf_sync->enc_sync[j])) * rows));
    for (int i = 0; i < rows; ++i) {
      lf_sync->enc_sync[j][i].progress = -1;
      lf_sync->enc_sync[j][i].waiter_count = 0;
    }
  }
  CHECK_MEM_ERROR(
      cm, lf_sync->job_queue,
      avm_malloc(sizeof(*(lf_sync->job_queue)) * rows * MAX_MB_PLANE * 2));
  // Set up nsync.
  lf_sync->sync_range = get_sync_range(width);
  // Encoder horizontal span descriptors: enough capacity for every active
  // plane row split into sync_range-SB spans. 64 pixels is the smallest
  // possible SB extent, so this is a safe upper bound on sb_cols.
  const int max_sb_cols = (width + 63) / 64 + 1;
  const int spans_per_row =
      (max_sb_cols + lf_sync->sync_range - 1) / lf_sync->sync_range;
  const int max_horiz_jobs = rows * MAX_MB_PLANE * spans_per_row;
  lf_sync->max_horiz_jobs = max_horiz_jobs > 0 ? max_horiz_jobs : 1;
  CHECK_MEM_ERROR(cm, lf_sync->horiz_jobs,
                  avm_malloc(sizeof(*lf_sync->horiz_jobs) *
                             lf_sync->max_horiz_jobs));
  CHECK_MEM_ERROR(cm, lf_sync->horiz_queue,
                  avm_malloc(sizeof(*lf_sync->horiz_queue) *
                             lf_sync->max_horiz_jobs));
  const int row_slots = rows * MAX_MB_PLANE;
  CHECK_MEM_ERROR(cm, lf_sync->horiz_row_base,
                  avm_malloc(sizeof(*lf_sync->horiz_row_base) *
                             (row_slots > 0 ? row_slots : 1)));
  CHECK_MEM_ERROR(cm, lf_sync->horiz_row_count,
                  avm_malloc(sizeof(*lf_sync->horiz_row_count) *
                             (row_slots > 0 ? row_slots : 1)));
  CHECK_MEM_ERROR(cm, lf_sync->horiz_row_next,
                  avm_malloc(sizeof(*lf_sync->horiz_row_next) *
                             (row_slots > 0 ? row_slots : 1)));
  CHECK_MEM_ERROR(cm, lf_sync->horiz_vert_active,
                  avm_malloc(sizeof(*lf_sync->horiz_vert_active) *
                             (row_slots > 0 ? row_slots : 1)));
  for (int i = 0; i < row_slots; ++i) {
    lf_sync->horiz_row_base[i] = -1;
    lf_sync->horiz_row_count[i] = 0;
    lf_sync->horiz_row_next[i] = 0;
    lf_sync->horiz_vert_active[i] = 0;
  }
#if CONFIG_MULTITHREAD
  CHECK_MEM_ERROR(cm, lf_sync->horiz_mutex,
                  avm_malloc(sizeof(*lf_sync->horiz_mutex)));
  pthread_mutex_init(lf_sync->horiz_mutex, NULL);
  CHECK_MEM_ERROR(cm, lf_sync->horiz_cond,
                  avm_malloc(sizeof(*lf_sync->horiz_cond)));
  pthread_cond_init(lf_sync->horiz_cond, NULL);
#endif
}

// Deallocate lf synchronization related mutex and data
void av2_loop_filter_dealloc(AV2LfSync *lf_sync) {
  if (lf_sync != NULL) {
    int j;
#if CONFIG_MULTITHREAD
    int i;
    for (j = 0; j < MAX_MB_PLANE; j++) {
      if (lf_sync->mutex_[j] != NULL) {
        for (i = 0; i < lf_sync->rows; ++i) {
          pthread_mutex_destroy(&lf_sync->mutex_[j][i]);
        }
        avm_free(lf_sync->mutex_[j]);
      }
      if (lf_sync->cond_[j] != NULL) {
        for (i = 0; i < lf_sync->rows; ++i) {
          pthread_cond_destroy(&lf_sync->cond_[j][i]);
        }
        avm_free(lf_sync->cond_[j]);
      }
    }
    if (lf_sync->job_mutex != NULL) {
      pthread_mutex_destroy(lf_sync->job_mutex);
      avm_free(lf_sync->job_mutex);
    }
#endif  // CONFIG_MULTITHREAD
    avm_free(lf_sync->lfdata);
    for (j = 0; j < MAX_MB_PLANE; j++) {
      avm_free(lf_sync->cur_sb_col[j]);
      avm_free(lf_sync->enc_sync[j]);
    }

    avm_free(lf_sync->job_queue);
    avm_free(lf_sync->horiz_jobs);
#if CONFIG_MULTITHREAD
    if (lf_sync->horiz_mutex != NULL) {
      pthread_mutex_destroy(lf_sync->horiz_mutex);
      avm_free(lf_sync->horiz_mutex);
    }
    if (lf_sync->horiz_cond != NULL) {
      pthread_cond_destroy(lf_sync->horiz_cond);
      avm_free(lf_sync->horiz_cond);
    }
#endif
    avm_free(lf_sync->horiz_queue);
    avm_free(lf_sync->horiz_row_base);
    avm_free(lf_sync->horiz_row_count);
    avm_free(lf_sync->horiz_row_next);
    avm_free(lf_sync->horiz_vert_active);
    // clear the structure as the source of this call may be a resize in which
    // case this call will be followed by an _alloc() which may fail.
    av2_zero(*lf_sync);
  }
}

static void loop_filter_data_reset(LFWorkerData *lf_data,
                                   YV12_BUFFER_CONFIG *frame_buffer,
                                   struct AV2Common *cm, MACROBLOCKD *xd) {
  struct macroblockd_plane *pd = xd->plane;
  lf_data->frame_buffer = frame_buffer;
  lf_data->cm = cm;
  lf_data->xd = xd;
  for (int i = 0; i < MAX_MB_PLANE; i++) {
    memcpy(&lf_data->planes[i].dst, &pd[i].dst, sizeof(lf_data->planes[i].dst));
    lf_data->planes[i].subsampling_x = pd[i].subsampling_x;
    lf_data->planes[i].subsampling_y = pd[i].subsampling_y;
  }
}

void av2_alloc_cdef_sync(AV2_COMMON *const cm, AV2CdefSync *cdef_sync,
                         int num_workers) {
  if (num_workers < 1) return;
#if CONFIG_MULTITHREAD
  if (cdef_sync->mutex_ == NULL) {
    CHECK_MEM_ERROR(cm, cdef_sync->mutex_,
                    avm_malloc(sizeof(*(cdef_sync->mutex_))));
    if (cdef_sync->mutex_) pthread_mutex_init(cdef_sync->mutex_, NULL);
  }
#else
  (void)cm;
  (void)cdef_sync;
#endif  // CONFIG_MULTITHREAD
}

static void cdef_apply_workspace_free(void *ptr);

void av2_free_cdef_sync(AV2CdefSync *cdef_sync) {
  if (cdef_sync == NULL) return;
#if CONFIG_MULTITHREAD
  if (cdef_sync->mutex_ != NULL) {
    pthread_mutex_destroy(cdef_sync->mutex_);
    avm_free(cdef_sync->mutex_);
  }
#endif  // CONFIG_MULTITHREAD
  if (cdef_sync->apply_workspace != NULL) {
    cdef_apply_workspace_free(cdef_sync->apply_workspace);
    cdef_sync->apply_workspace = NULL;
  }
}

// Wait for the previous row to complete in cdef row multi-thread.
static INLINE void cdef_row_mt_sync_read(AV2CdefSync *cdef_sync, int row) {
  if (!row) return;
#if CONFIG_MULTITHREAD
  AV2CdefRowSync *cdef_row_mt = cdef_sync->cdef_row_mt;
  pthread_mutex_lock(cdef_row_mt[row - 1].row_mutex_);
  while (cdef_row_mt[row - 1].is_row_done != 1)
    pthread_cond_wait(cdef_row_mt[row - 1].row_cond_,
                      cdef_row_mt[row - 1].row_mutex_);
  cdef_row_mt[row - 1].is_row_done = 0;
  pthread_mutex_unlock(cdef_row_mt[row - 1].row_mutex_);
#else
  (void)cdef_sync;
#endif  // CONFIG_MULTITHREAD
}

// Signals current CDEF row has completed its processing to other threads.
static INLINE void cdef_row_mt_sync_write(AV2CdefSync *cdef_sync, int row) {
#if CONFIG_MULTITHREAD
  AV2CdefRowSync *cdef_row_mt = cdef_sync->cdef_row_mt;
  pthread_mutex_lock(cdef_row_mt[row].row_mutex_);
  pthread_cond_signal(cdef_row_mt[row].row_cond_);
  cdef_row_mt[row].is_row_done = 1;
  pthread_mutex_unlock(cdef_row_mt[row].row_mutex_);
#else
  (void)cdef_sync;
  (void)row;
#endif  // CONFIG_MULTITHREAD
}

static INLINE void sync_read(AV2LfSync *const lf_sync, int r, int c,
                             int plane) {
#if CONFIG_MULTITHREAD
  const int nsync = lf_sync->sync_range;

  if (r && !(c & (nsync - 1))) {
    pthread_mutex_t *const mutex = &lf_sync->mutex_[plane][r - 1];
    pthread_mutex_lock(mutex);

    while (c > lf_sync->cur_sb_col[plane][r - 1] - nsync) {
      pthread_cond_wait(&lf_sync->cond_[plane][r - 1], mutex);
    }
    pthread_mutex_unlock(mutex);
  }
#else
  (void)lf_sync;
  (void)r;
  (void)c;
  (void)plane;
#endif  // CONFIG_MULTITHREAD
}

static INLINE void sync_write(AV2LfSync *const lf_sync, int r, int c,
                              const int sb_cols, int plane) {
#if CONFIG_MULTITHREAD
  const int nsync = lf_sync->sync_range;
  int cur;
  // Only signal when there are enough filtered SB for next row to run.
  int sig = 1;

  if (c < sb_cols - 1) {
    cur = c;
    if (c % nsync) sig = 0;
  } else {
    cur = sb_cols + nsync;
  }

  if (sig) {
    pthread_mutex_lock(&lf_sync->mutex_[plane][r]);

    lf_sync->cur_sb_col[plane][r] = cur;

    pthread_cond_broadcast(&lf_sync->cond_[plane][r]);
    pthread_mutex_unlock(&lf_sync->mutex_[plane][r]);
  }
#else
  (void)lf_sync;
  (void)r;
  (void)c;
  (void)sb_cols;
  (void)plane;
#endif  // CONFIG_MULTITHREAD
}

static void lf_enc_publish_horiz_row(AV2LfSync *const lf_sync, int plane,
                                     int consumer_row, int sb_cols);

// Encoder-private progress publication. Publish the progress word before
// checking waiter registration, then lock and broadcast only if at least one
// consumer is actually registered. The decoder path keeps sync_write above.
static INLINE void sync_write_enc(AV2LfSync *const lf_sync, int r, int c,
                                  const int sb_cols, int plane) {
#if CONFIG_MULTITHREAD
  const int nsync = lf_sync->sync_range;
  int cur;
  int sig = 1;

  if (c < sb_cols - 1) {
    cur = c;
    if (c % nsync) sig = 0;
  } else {
    cur = sb_cols + nsync;
  }

  if (sig) {
    AV2LfEncRowSync *const producer = &lf_sync->enc_sync[plane][r];
    __atomic_store_n(&producer->progress, cur, __ATOMIC_SEQ_CST);
    if (lf_sync->horiz_jobs != NULL) {
      lf_enc_publish_horiz_row(lf_sync, plane, r, sb_cols);
      if (r + 1 < lf_sync->rows)
        lf_enc_publish_horiz_row(lf_sync, plane, r + 1, sb_cols);
    }
    if (__atomic_load_n(&producer->waiter_count, __ATOMIC_SEQ_CST) > 0) {
      pthread_mutex_t *const mutex = &lf_sync->mutex_[plane][r];
      pthread_mutex_lock(mutex);
      if (__atomic_load_n(&producer->waiter_count, __ATOMIC_SEQ_CST) > 0) {
        int wake = (cur >= sb_cols + nsync);
        if (!wake) {
          const AV2LfEncRowNeeds *const needs =
              lf_enc_row_needs(lf_sync, plane, r);
          int min_need = AV2_LF_NEED_NONE;
          for (int i = 0; i < 2; ++i) {
            if (needs->need[i] < min_need) min_need = needs->need[i];
          }
          wake = min_need != AV2_LF_NEED_NONE && cur >= min_need + nsync;
        }
        if (wake) pthread_cond_broadcast(&lf_sync->cond_[plane][r]);
      }
      pthread_mutex_unlock(mutex);
    }
  }
#else
  (void)lf_sync;
  (void)r;
  (void)c;
  (void)sb_cols;
  (void)plane;
#endif  // CONFIG_MULTITHREAD
}

// Enqueue horizontal spans for one row whose readiness threshold is covered
// by min_progress. Each span is dispensed exactly once via the row's atomic
// span cursor and placed on the lock-protected ready queue.
static void lf_enc_publish_horiz_row_progress(AV2LfSync *const lf_sync,
                                              int plane, int consumer_row,
                                              int min_progress) {
  if (consumer_row < 0 || consumer_row >= lf_sync->rows) return;
  const int row_idx = plane * lf_sync->rows + consumer_row;
  const int count = lf_sync->horiz_row_count[row_idx];
  if (count <= 0) return;
  const int base = lf_sync->horiz_row_base[row_idx];
  for (;;) {
    int next = __atomic_load_n(&lf_sync->horiz_row_next[row_idx],
                               __ATOMIC_RELAXED);
    if (next >= count) break;
    const AV2LfHorizJob *const job = &lf_sync->horiz_jobs[base + next];
    if (min_progress < job->ready_threshold) break;
    if (!__atomic_compare_exchange_n(&lf_sync->horiz_row_next[row_idx], &next,
                                     next + 1, 0, __ATOMIC_ACQ_REL,
                                     __ATOMIC_RELAXED)) {
      continue;
    }
#if CONFIG_MULTITHREAD
    pthread_mutex_lock(lf_sync->horiz_mutex);
#endif
    const int slot = lf_sync->horiz_tail;
    lf_sync->horiz_queue[slot] = base + next;
    __atomic_store_n(&lf_sync->horiz_tail, slot + 1, __ATOMIC_RELEASE);
#if CONFIG_MULTITHREAD
    pthread_cond_broadcast(lf_sync->horiz_cond);
    pthread_mutex_unlock(lf_sync->horiz_mutex);
#endif
  }
}

// Publish any horizontal column spans whose two vertical prerequisites have
// reached their checkpoint.
static void lf_enc_publish_horiz_row(AV2LfSync *const lf_sync, int plane,
                                     int consumer_row, int sb_cols) {
  if (consumer_row < 0 || consumer_row >= lf_sync->rows) return;
  const int row_idx = plane * lf_sync->rows + consumer_row;
  if (lf_sync->horiz_row_count[row_idx] <= 0) return;
  const int terminal = sb_cols + lf_sync->sync_range;
  const int lower = __atomic_load_n(
      &lf_sync->enc_sync[plane][consumer_row].progress, __ATOMIC_ACQUIRE);
  int upper = terminal;
  if (consumer_row > 0 &&
      lf_sync->horiz_vert_active[plane * lf_sync->rows + consumer_row - 1]) {
    upper = __atomic_load_n(
        &lf_sync->enc_sync[plane][consumer_row - 1].progress,
        __ATOMIC_ACQUIRE);
  }
  const int min_progress = AVMMIN(lower, upper);
  lf_enc_publish_horiz_row_progress(lf_sync, plane, consumer_row,
                                    min_progress);
}

// Once every vertical job has retired, all remaining horizontal spans are
// ready. Explicitly release them so a missed edge publication between two
// nearly-simultaneous row completions cannot strand waiting lanes.
static void lf_enc_publish_remaining_horiz(AV2LfSync *const lf_sync,
                                           int sb_cols) {
  if (lf_sync->horiz_jobs == NULL) return;
  const int terminal = sb_cols + lf_sync->sync_range;
  for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
    for (int r = 0; r < lf_sync->rows; ++r) {
      const int row_idx = plane * lf_sync->rows + r;
      if (!lf_sync->horiz_vert_active[row_idx]) continue;
      lf_enc_publish_horiz_row_progress(lf_sync, plane, r, terminal);
    }
  }
}

static void enqueue_lf_jobs(AV2LfSync *lf_sync, AV2_COMMON *cm, int start,
                            int stop, int plane_start, int plane_end,
                            int mib_size, int enc_mode) {
  int mi_row, plane, dir;
  AV2LfMTInfo *lf_job_queue = lf_sync->job_queue;
  lf_sync->jobs_enqueued = 0;
  lf_sync->jobs_vertical = 0;
  lf_sync->jobs_dequeued = 0;

  if (enc_mode) {
    const int mib_size_log2 = cm->mib_size_log2;
    const int sb_cols =
        ALIGN_POWER_OF_TWO(cm->mi_params.mi_cols, mib_size_log2) >>
        mib_size_log2;
    const int nsync = lf_sync->sync_range;
    const int span_count =
        AVMMAX(1, (sb_cols + nsync - 1) / nsync);
    const int row_slots = lf_sync->rows * MAX_MB_PLANE;
    for (int i = 0; i < row_slots; ++i) {
      lf_sync->horiz_row_base[i] = -1;
      lf_sync->horiz_row_count[i] = 0;
      lf_sync->horiz_row_next[i] = 0;
      lf_sync->horiz_vert_active[i] = 0;
    }
    int num_horiz = 0;
    // Build the active vertical roster and one horizontal span descriptor set
    // per active plane row. Horizontal work is indexed by plane, row and
    // column range; readiness is published when vertical checkpoints advance.
    for (plane = plane_start; plane < plane_end; plane++) {
      if (plane == 0 && !(cm->lf.apply_deblocking_filter[0]) &&
          !(cm->lf.apply_deblocking_filter[1]))
        break;
      else if (plane == 1 && !(cm->lf.apply_deblocking_filter_u))
        continue;
      else if (plane == 2 && !(cm->lf.apply_deblocking_filter_v))
        continue;
      for (mi_row = start; mi_row < stop; mi_row += mib_size) {
        lf_job_queue->mi_row = mi_row;
        lf_job_queue->plane = plane;
        lf_job_queue++;
        lf_sync->jobs_enqueued++;
        const int r = mi_row >> mib_size_log2;
        const int row_idx = plane * lf_sync->rows + r;
        if (r < lf_sync->rows && row_idx >= 0 && row_idx < row_slots) {
          lf_sync->horiz_vert_active[row_idx] = 1;
          lf_sync->horiz_row_base[row_idx] = num_horiz;
          lf_sync->horiz_row_count[row_idx] = span_count;
          for (int k = 0; k < span_count; ++k) {
            AV2LfHorizJob *const hj =
                &lf_sync->horiz_jobs[num_horiz + k];
            hj->mi_row = mi_row;
            hj->plane = plane;
            hj->mi_col_start = k * nsync * mib_size;
            hj->mi_col_end =
                AVMMIN((k + 1) * nsync, sb_cols) * mib_size;
            hj->ready_threshold = (k + 1) * nsync;
          }
          num_horiz += span_count;
        }
      }
    }
    lf_sync->jobs_vertical = lf_sync->jobs_enqueued;
    lf_sync->num_horiz_jobs = num_horiz;
    lf_sync->jobs_remaining =
        lf_sync->jobs_vertical + lf_sync->num_horiz_jobs;
    lf_sync->horiz_head = 0;
    lf_sync->horiz_tail = 0;
    return;
  }

  for (dir = 0; dir < 2; dir++) {
    for (plane = plane_start; plane < plane_end; plane++) {
      if (plane == 0 && !(cm->lf.apply_deblocking_filter[0]) &&
          !(cm->lf.apply_deblocking_filter[1]))
        break;
      else if (plane == 1 && !(cm->lf.apply_deblocking_filter_u))
        continue;
      else if (plane == 2 && !(cm->lf.apply_deblocking_filter_v))
        continue;
      for (mi_row = start; mi_row < stop; mi_row += mib_size) {
        lf_job_queue->mi_row = mi_row;
        lf_job_queue->plane = plane;
        lf_job_queue->dir = dir;
        lf_job_queue++;
        lf_sync->jobs_enqueued++;
      }
    }
  }
}

static AV2LfMTInfo *get_lf_job_info(AV2LfSync *lf_sync) {
  AV2LfMTInfo *cur_job_info = NULL;

#if CONFIG_MULTITHREAD
  pthread_mutex_lock(lf_sync->job_mutex);

  if (lf_sync->jobs_dequeued < lf_sync->jobs_enqueued) {
    cur_job_info = lf_sync->job_queue + lf_sync->jobs_dequeued;
    lf_sync->jobs_dequeued++;
  }

  pthread_mutex_unlock(lf_sync->job_mutex);
#else
  (void)lf_sync;
#endif

  return cur_job_info;
}

// Encoder-private dispatch context. The immutable roster bounds live on the
// first cache line; the shared vertical claim cursor and in-flight counter are
// isolated on aligned lines and passed with the roster bounds to the encoder
// hooks.
typedef struct EncLfDispatch {
  AV2LfSync *lf_sync;
  AV2LfMTInfo *job_queue;
  int jobs_enqueued;
  int jobs_vertical;
  int num_workers;
  int mib_size_log2;
  int sb_cols;
  int terminal_progress;
  _Alignas(128) int cursor;
  _Alignas(128) int vert_inflight;
  _Alignas(128) int vertical_remaining;
} EncLfDispatch;

static INLINE AV2LfHorizJob *lf_enc_claim_horiz(AV2LfSync *const lf_sync) {
#if CONFIG_MULTITHREAD
  for (;;) {
    int head = __atomic_load_n(&lf_sync->horiz_head, __ATOMIC_RELAXED);
    const int tail = __atomic_load_n(&lf_sync->horiz_tail, __ATOMIC_ACQUIRE);
    if (head >= tail) return NULL;
    if (__atomic_compare_exchange_n(&lf_sync->horiz_head, &head, head + 1, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
      return &lf_sync->horiz_jobs[lf_sync->horiz_queue[head]];
    }
  }
#else
  if (lf_sync->horiz_head < lf_sync->horiz_tail) {
    return &lf_sync->horiz_jobs[lf_sync->horiz_queue[lf_sync->horiz_head++]];
  }
  return NULL;
#endif
}

static AV2LfMTInfo *lf_enc_claim_vertical(EncLfDispatch *const dispatch,
                                          AV2LfMTInfo **second_job) {
  AV2LfMTInfo *cur_job_info = NULL;
  *second_job = NULL;
#if CONFIG_MULTITHREAD
  const int pass_len = dispatch->jobs_vertical;
  const int num_workers = AVMMAX(dispatch->num_workers, 1);
  if (pass_len <= 0) return NULL;
  for (;;) {
    int idx = __atomic_load_n(&dispatch->cursor, __ATOMIC_RELAXED);
    if (idx >= pass_len) break;
    int batch = 1;
    if (idx + 1 < pass_len && pass_len - idx >= 2 * num_workers) batch = 2;
    if (__atomic_compare_exchange_n(&dispatch->cursor, &idx, idx + batch, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
      cur_job_info = dispatch->job_queue + idx;
      if (batch == 2) *second_job = dispatch->job_queue + idx + 1;
      return cur_job_info;
    }
  }
#else
  (void)dispatch;
#endif
  return cur_job_info;
}

static INLINE void lf_enc_finish_jobs(EncLfDispatch *const dispatch,
                                      int count) {
  AV2LfSync *const lf_sync = dispatch->lf_sync;
#if CONFIG_MULTITHREAD
  const int left = __atomic_sub_fetch(&lf_sync->jobs_remaining, count,
                                      __ATOMIC_ACQ_REL);
  if (left == 0) {
    pthread_mutex_lock(lf_sync->horiz_mutex);
    pthread_cond_broadcast(lf_sync->horiz_cond);
    pthread_mutex_unlock(lf_sync->horiz_mutex);
  }
#else
  lf_sync->jobs_remaining -= count;
#endif
}

static INLINE void lf_enc_finish_vertical_jobs(EncLfDispatch *const dispatch,
                                               int count) {
  AV2LfSync *const lf_sync = dispatch->lf_sync;
#if CONFIG_MULTITHREAD
  const int left = __atomic_sub_fetch(&dispatch->vertical_remaining, count,
                                      __ATOMIC_ACQ_REL);
  if (left == 0) {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    lf_enc_publish_remaining_horiz(lf_sync, dispatch->sb_cols);
  }
#else
  dispatch->vertical_remaining -= count;
  if (dispatch->vertical_remaining == 0)
    lf_enc_publish_remaining_horiz(lf_sync, dispatch->sb_cols);
#endif
}

static INLINE void lf_enc_filter_vert_job(
    const YV12_BUFFER_CONFIG *const frame_buffer, AV2_COMMON *const cm,
    struct macroblockd_plane *planes, MACROBLOCKD *xd,
    const AV2LfMTInfo *const job, AV2LfSync *const lf_sync) {
  const int mib_size = cm->mib_size;
  const int mib_size_log2 = cm->mib_size_log2;
  const int sb_cols =
      ALIGN_POWER_OF_TWO(cm->mi_params.mi_cols, mib_size_log2) >> mib_size_log2;
  const int mi_row = job->mi_row;
  const int plane = job->plane;
  const int r = mi_row >> mib_size_log2;
  struct macroblockd_plane *const pd = &planes[plane];
  const int x_step = (MI_SIZE * mib_size) >> pd->subsampling_x;
  av2_setup_dst_planes(planes, frame_buffer, mi_row, 0, plane, plane + 1,
                       NULL);
  uint16_t *dst_row = pd->dst.buf;
  for (int mi_col = 0; mi_col < cm->mi_params.mi_cols; mi_col += mib_size) {
    const int c = mi_col >> mib_size_log2;
    pd->dst.buf = dst_row;
    av2_filter_block_plane_vert(cm, xd, plane, pd, mi_row, mi_col, 0,
                                BLOCK_INVALID);
    sync_write_enc(lf_sync, r, c, sb_cols, plane);
    dst_row += x_step;
  }
}

static INLINE void lf_enc_filter_horiz_span(
    const YV12_BUFFER_CONFIG *const frame_buffer, AV2_COMMON *const cm,
    struct macroblockd_plane *planes, MACROBLOCKD *xd,
    const AV2LfHorizJob *const job, AV2LfSync *const lf_sync) {
  const int mib_size = cm->mib_size;
  const int mib_size_log2 = cm->mib_size_log2;
  if (job->mi_row <= 0 && job->plane < 0) return;
  // Per-column safety is guaranteed by the vertical progress threshold that
  // published this span.
  const int plane = job->plane;
  const int mi_row = job->mi_row;
  struct macroblockd_plane *const pd = &planes[plane];
  const int x_step = (MI_SIZE * mib_size) >> pd->subsampling_x;
  av2_setup_dst_planes(planes, frame_buffer, mi_row, 0, plane, plane + 1,
                       NULL);
  uint16_t *dst_row = pd->dst.buf;
  const int c0 = job->mi_col_start >> mib_size_log2;
  const int c1 = job->mi_col_end >> mib_size_log2;
  dst_row += (size_t)c0 * x_step;
  for (int c = c0; c < c1; ++c) {
    const int mi_col = c * mib_size;
    if (mi_col >= cm->mi_params.mi_cols) break;
    pd->dst.buf = dst_row;
    av2_filter_block_plane_horz(cm, xd, plane, pd, mi_row, mi_col, 0,
                                BLOCK_INVALID);
    dst_row += x_step;
  }
  (void)lf_sync;
}

// Implement row loopfiltering for each thread.
static INLINE void thread_loop_filter_rows(
    const YV12_BUFFER_CONFIG *const frame_buffer, AV2_COMMON *const cm,
    struct macroblockd_plane *planes, MACROBLOCKD *xd,
    AV2LfSync *const lf_sync) {
  const int mib_size = cm->mib_size;
  const int mib_size_log2 = cm->mib_size_log2;
  const int sb_cols =
      ALIGN_POWER_OF_TWO(cm->mi_params.mi_cols, mib_size_log2) >> mib_size_log2;
  int mi_row, mi_col, plane, dir;
  int r, c;

  while (1) {
    AV2LfMTInfo *cur_job_info = get_lf_job_info(lf_sync);

    if (cur_job_info != NULL) {
      mi_row = cur_job_info->mi_row;
      plane = cur_job_info->plane;
      dir = cur_job_info->dir;
      r = mi_row >> mib_size_log2;

      if (dir == 0) {
        for (mi_col = 0; mi_col < cm->mi_params.mi_cols; mi_col += mib_size) {
          c = mi_col >> mib_size_log2;

          av2_setup_dst_planes(planes, frame_buffer, mi_row, mi_col, plane,
                               plane + 1, NULL);

          av2_filter_block_plane_vert(cm, xd, plane, &planes[plane], mi_row,
                                      mi_col, 0, BLOCK_INVALID);
          sync_write(lf_sync, r, c, sb_cols, plane);
        }
      } else if (dir == 1) {
        for (mi_col = 0; mi_col < cm->mi_params.mi_cols; mi_col += mib_size) {
          c = mi_col >> mib_size_log2;

          // Wait for vertical edge filtering of the top-right block to be
          // completed
          sync_read(lf_sync, r, c, plane);

          // Wait for vertical edge filtering of the right block to be
          // completed
          sync_read(lf_sync, r + 1, c, plane);

          av2_setup_dst_planes(planes, frame_buffer, mi_row, mi_col, plane,
                               plane + 1, NULL);
          av2_filter_block_plane_horz(cm, xd, plane, &planes[plane], mi_row,
                                      mi_col, 0, BLOCK_INVALID);
        }
      }
    } else {
      break;
    }
  }
}

// Encoder-private row loop filter implementation. Vertical rows publish
// checkpoint progress and enqueue independent horizontal column spans; any
// lane may claim any ready span out of roster order while vertical producers
// continue. Horizontal spans write disjoint column ranges and read only
// vertical-filtered pixels covered by their readiness threshold.
static INLINE void thread_loop_filter_rows_enc(
    const YV12_BUFFER_CONFIG *const frame_buffer, AV2_COMMON *const cm,
    struct macroblockd_plane *planes, MACROBLOCKD *xd,
    EncLfDispatch *const dispatch) {
  AV2LfSync *const lf_sync = dispatch->lf_sync;
  const int num_workers = AVMMAX(dispatch->num_workers, 1);
  for (;;) {
#if CONFIG_MULTITHREAD
    if (__atomic_load_n(&lf_sync->jobs_remaining, __ATOMIC_ACQUIRE) <= 0) break;
#else
    if (lf_sync->jobs_remaining <= 0) break;
#endif
    const int cursor =
        __atomic_load_n(&dispatch->cursor, __ATOMIC_RELAXED);
    const int head = __atomic_load_n(&lf_sync->horiz_head, __ATOMIC_RELAXED);
    const int tail = __atomic_load_n(&lf_sync->horiz_tail, __ATOMIC_ACQUIRE);
    const int inflight =
        __atomic_load_n(&dispatch->vert_inflight, __ATOMIC_RELAXED);
    const int horiz_ready = head < tail;
    // Let ready horizontal spans overlap vertical production while keeping
    // enough lanes on the vertical frontier to continue publishing spans.
    const int allow_horiz =
        horiz_ready &&
        (cursor >= dispatch->jobs_vertical || num_workers <= 1 ||
         inflight >= (num_workers + 1) / 2);
    if (allow_horiz) {
      AV2LfHorizJob *const hjob = lf_enc_claim_horiz(lf_sync);
      if (hjob != NULL) {
        lf_enc_filter_horiz_span(frame_buffer, cm, planes, xd, hjob, lf_sync);
        lf_enc_finish_jobs(dispatch, 1);
        continue;
      }
    }
    AV2LfMTInfo *second_job = NULL;
    AV2LfMTInfo *cur_job_info =
        lf_enc_claim_vertical(dispatch, &second_job);
    if (cur_job_info != NULL) {
      const int count = second_job != NULL ? 2 : 1;
#if CONFIG_MULTITHREAD
      __atomic_fetch_add(&dispatch->vert_inflight, count, __ATOMIC_RELAXED);
#endif
      lf_enc_filter_vert_job(frame_buffer, cm, planes, xd, cur_job_info,
                             lf_sync);
#if CONFIG_MULTITHREAD
      __atomic_fetch_sub(&dispatch->vert_inflight, 1, __ATOMIC_RELAXED);
#endif
      lf_enc_finish_jobs(dispatch, 1);
      lf_enc_finish_vertical_jobs(dispatch, 1);
      if (second_job != NULL) {
        lf_enc_filter_vert_job(frame_buffer, cm, planes, xd, second_job,
                               lf_sync);
#if CONFIG_MULTITHREAD
        __atomic_fetch_sub(&dispatch->vert_inflight, 1, __ATOMIC_RELAXED);
#endif
        lf_enc_finish_jobs(dispatch, 1);
        lf_enc_finish_vertical_jobs(dispatch, 1);
      }
      if (!horiz_ready) continue;
      // Re-evaluate horizontal work after advancing the vertical frontier.
    }
    AV2LfHorizJob *const hjob = lf_enc_claim_horiz(lf_sync);
    if (hjob != NULL) {
      lf_enc_filter_horiz_span(frame_buffer, cm, planes, xd, hjob, lf_sync);
      lf_enc_finish_jobs(dispatch, 1);
      continue;
    }
#if CONFIG_MULTITHREAD
    if (__atomic_load_n(&lf_sync->jobs_remaining, __ATOMIC_ACQUIRE) <= 0)
      break;
    // No ready span and no unclaimed vertical work: wait for a vertical
    // producer to publish a span or for in-flight work to finish.
    pthread_mutex_lock(lf_sync->horiz_mutex);
    while (__atomic_load_n(&lf_sync->jobs_remaining, __ATOMIC_ACQUIRE) > 0 &&
           __atomic_load_n(&lf_sync->horiz_head, __ATOMIC_RELAXED) >=
               __atomic_load_n(&lf_sync->horiz_tail, __ATOMIC_ACQUIRE)) {
      pthread_cond_wait(lf_sync->horiz_cond, lf_sync->horiz_mutex);
    }
    pthread_mutex_unlock(lf_sync->horiz_mutex);
#else
    if (lf_sync->jobs_remaining <= 0) break;
#endif
  }
}

// Row-based multi-threaded loopfilter hook (encoder path).
static int loop_filter_row_worker_enc(void *arg1, void *arg2) {
  EncLfDispatch *const dispatch = (EncLfDispatch *)arg1;
  LFWorkerData *const lf_data = (LFWorkerData *)arg2;
  thread_loop_filter_rows_enc(lf_data->frame_buffer, lf_data->cm,
                              lf_data->planes, lf_data->xd, dispatch);
  return 1;
}
// Row-based multi-threaded loopfilter hook
static int loop_filter_row_worker(void *arg1, void *arg2) {
  AV2LfSync *const lf_sync = (AV2LfSync *)arg1;
  LFWorkerData *const lf_data = (LFWorkerData *)arg2;
  thread_loop_filter_rows(lf_data->frame_buffer, lf_data->cm, lf_data->planes,
                          lf_data->xd, lf_sync);
  return 1;
}

static void loop_filter_rows_mt(YV12_BUFFER_CONFIG *frame, AV2_COMMON *cm,
                                MACROBLOCKD *xd, int start, int stop,
                                int plane_start, int plane_end,
                                AVxWorker *workers, int nworkers,
                                AV2LfSync *lf_sync, int enc_mode) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  const int mib_size = cm->mib_size;
  const int mib_size_log2 = cm->mib_size_log2;
  // Number of superblock rows and cols
  const int sb_rows =
      ALIGN_POWER_OF_TWO(cm->mi_params.mi_rows, mib_size_log2) >> mib_size_log2;
  const int num_workers = nworkers;
  int i;

  if (!lf_sync->sync_range || sb_rows != lf_sync->rows ||
      num_workers > lf_sync->num_workers) {
    av2_loop_filter_dealloc(lf_sync);
    loop_filter_alloc(lf_sync, cm, sb_rows, cm->width, num_workers);
  }

  // Initialize cur_sb_col to -1. The encoder path only resets the rows and
  // planes touched by the enqueued jobs (plus the predecessor row read by the
  // first horizontal job); the shared decoder path keeps the full reset.
  if (enc_mode) {
    int active_planes[MAX_MB_PLANE] = { 0 };
    for (int plane = plane_start; plane < plane_end; plane++) {
      if (plane == 0 && !(cm->lf.apply_deblocking_filter[0]) &&
          !(cm->lf.apply_deblocking_filter[1]))
        break;
      else if (plane == 1 && !(cm->lf.apply_deblocking_filter_u))
        continue;
      else if (plane == 2 && !(cm->lf.apply_deblocking_filter_v))
        continue;
      active_planes[plane] = 1;
    }
    if (start < stop) {
      const int first_row = start >> mib_size_log2;
      const int last_mi_row =
          start + ((stop - 1 - start) / mib_size) * mib_size;
      const int last_row = last_mi_row >> mib_size_log2;
      const int row_lo = first_row > 0 ? first_row - 1 : 0;
      const int row_hi = AVMMIN(last_row, sb_rows - 1);
      const int rows_to_reset = row_hi >= row_lo ? row_hi - row_lo + 1 : 0;
      for (i = 0; i < MAX_MB_PLANE; i++) {
        if (!active_planes[i] || rows_to_reset <= 0) continue;
        memset(lf_sync->cur_sb_col[i] + row_lo, -1,
               sizeof(*(lf_sync->cur_sb_col[i])) * rows_to_reset);
        AV2LfEncRowNeeds *const plane_needs = lf_enc_row_needs(lf_sync, i, 0);
        for (int row = row_lo; row < row_lo + rows_to_reset; ++row) {
          lf_sync->enc_sync[i][row].progress = -1;
          lf_sync->enc_sync[i][row].waiter_count = 0;
          plane_needs[row].need[0] = AV2_LF_NEED_NONE;
          plane_needs[row].need[1] = AV2_LF_NEED_NONE;
        }
      }
    }
  } else {
    for (i = 0; i < MAX_MB_PLANE; i++) {
      memset(lf_sync->cur_sb_col[i], -1,
             sizeof(*(lf_sync->cur_sb_col[i])) * sb_rows);
    }
  }

  enqueue_lf_jobs(lf_sync, cm, start, stop, plane_start, plane_end, mib_size,
                  enc_mode);
  EncLfDispatch dispatch;
  if (enc_mode) {
    const int enc_sb_cols =
        ALIGN_POWER_OF_TWO(cm->mi_params.mi_cols, mib_size_log2) >>
        mib_size_log2;
    dispatch.lf_sync = lf_sync;
    dispatch.job_queue = lf_sync->job_queue;
    dispatch.jobs_enqueued = lf_sync->jobs_enqueued;
    dispatch.jobs_vertical = lf_sync->jobs_vertical;
    dispatch.num_workers = num_workers;
    dispatch.mib_size_log2 = mib_size_log2;
    dispatch.sb_cols = enc_sb_cols;
    dispatch.terminal_progress = enc_sb_cols + lf_sync->sync_range;
    dispatch.cursor = 0;
    dispatch.vert_inflight = 0;
    dispatch.vertical_remaining = lf_sync->jobs_vertical;
  }

  // Set up loopfilter thread data.
  for (i = 0; i < num_workers; ++i) {
    AVxWorker *const worker = &workers[i];
    LFWorkerData *const lf_data = &lf_sync->lfdata[i];

    worker->hook = enc_mode ? loop_filter_row_worker_enc : loop_filter_row_worker;
    worker->data1 = enc_mode ? (void *)&dispatch : (void *)lf_sync;
    worker->data2 = lf_data;

    // Loopfilter data
    loop_filter_data_reset(lf_data, frame, cm, xd);
  }

  if (enc_mode) {
    // Encoder workers[0] is the calling thread slot (no private worker
    // object), while slots 1..n-1 are initialized auxiliary threads. Launch
    // every auxiliary and run slot 0 inline so all n lanes participate.
    for (i = 1; i < num_workers; ++i) {
      winterface->launch(&workers[i]);
    }
    winterface->execute(&workers[0]);
  } else {
    // Decoder convention: launch slots 0..n-2 and execute the last inline.
    for (i = 0; i < num_workers; ++i) {
      if (i == num_workers - 1) {
        winterface->execute(&workers[i]);
      } else {
        winterface->launch(&workers[i]);
      }
    }
  }

  // Wait till all rows are finished
  for (i = 0; i < num_workers; ++i) {
    winterface->sync(&workers[i]);
  }
}

void av2_loop_filter_frame_mt(YV12_BUFFER_CONFIG *frame, AV2_COMMON *cm,
                              MACROBLOCKD *xd, int plane_start, int plane_end,
                              int partial_frame, AVxWorker *workers,
                              int num_workers, AV2LfSync *lf_sync) {
  if (cm->bridge_frame_info.is_bridge_frame) {
    return;
  }

  int start_mi_row, end_mi_row, mi_rows_to_filter;

  start_mi_row = 0;
  mi_rows_to_filter = cm->mi_params.mi_rows;
  if (partial_frame && cm->mi_params.mi_rows > 8) {
    start_mi_row = cm->mi_params.mi_rows >> 1;
    start_mi_row &= 0xfffffff8;
    mi_rows_to_filter = AVMMAX(cm->mi_params.mi_rows / 8, 8);
  }
  end_mi_row = start_mi_row + mi_rows_to_filter;
  av2_loop_filter_frame_init(cm, plane_start, plane_end);

  loop_filter_rows_mt(frame, cm, xd, start_mi_row, end_mi_row, plane_start,
                      plane_end, workers, num_workers, lf_sync, 0);
}

// Encoder-private entry point: same row-filter work with encoder scheduling and
// setup optimisations; the shared decoder entry above is left unchanged.
void av2_loop_filter_frame_mt_enc(YV12_BUFFER_CONFIG *frame, AV2_COMMON *cm,
                                  MACROBLOCKD *xd, int plane_start,
                                  int plane_end, int partial_frame,
                                  AVxWorker *workers, int num_workers,
                                  AV2LfSync *lf_sync) {
  if (cm->bridge_frame_info.is_bridge_frame) {
    return;
  }

  int start_mi_row, end_mi_row, mi_rows_to_filter;

  start_mi_row = 0;
  mi_rows_to_filter = cm->mi_params.mi_rows;
  if (partial_frame && cm->mi_params.mi_rows > 8) {
    start_mi_row = cm->mi_params.mi_rows >> 1;
    start_mi_row &= 0xfffffff8;
    mi_rows_to_filter = AVMMAX(cm->mi_params.mi_rows / 8, 8);
  }
  end_mi_row = start_mi_row + mi_rows_to_filter;
  av2_loop_filter_frame_init(cm, plane_start, plane_end);

  loop_filter_rows_mt(frame, cm, xd, start_mi_row, end_mi_row, plane_start,
                      plane_end, workers, num_workers, lf_sync, 1);
}

// Encoder row-filter team where the caller participates as lane zero and
// aux_workers supplies the remaining lanes. This lets two isolated deblocking
// trials share the encoder worker pool with disjoint worker slices.
void av2_loop_filter_frame_mt_enc_leader(YV12_BUFFER_CONFIG *frame,
                                         AV2_COMMON *cm, MACROBLOCKD *xd,
                                         int plane_start, int plane_end,
                                         int partial_frame,
                                         AVxWorker *aux_workers,
                                         int num_workers, AV2LfSync *lf_sync) {
  if (cm->bridge_frame_info.is_bridge_frame) return;
  int start_mi_row = 0;
  int mi_rows_to_filter = cm->mi_params.mi_rows;
  if (partial_frame && cm->mi_params.mi_rows > 8) {
    start_mi_row = cm->mi_params.mi_rows >> 1;
    start_mi_row &= 0xfffffff8;
    mi_rows_to_filter = AVMMAX(cm->mi_params.mi_rows / 8, 8);
  }
  const int stop_mi_row = start_mi_row + mi_rows_to_filter;
  const int mib_size = cm->mib_size;
  const int mib_size_log2 = cm->mib_size_log2;
  const int sb_rows =
      ALIGN_POWER_OF_TWO(cm->mi_params.mi_rows, mib_size_log2) >>
      mib_size_log2;
  if (num_workers < 1) num_workers = 1;
  if (!lf_sync->sync_range || sb_rows != lf_sync->rows ||
      num_workers > lf_sync->num_workers) {
    av2_loop_filter_dealloc(lf_sync);
    loop_filter_alloc(lf_sync, cm, sb_rows, cm->width, num_workers);
  }
  av2_loop_filter_frame_init(cm, plane_start, plane_end);
  // Reset rows/planes touched by this pass.
  int active_planes[MAX_MB_PLANE] = { 0 };
  for (int plane = plane_start; plane < plane_end; plane++) {
    if (plane == 0 && !(cm->lf.apply_deblocking_filter[0]) &&
        !(cm->lf.apply_deblocking_filter[1]))
      break;
    else if (plane == 1 && !(cm->lf.apply_deblocking_filter_u))
      continue;
    else if (plane == 2 && !(cm->lf.apply_deblocking_filter_v))
      continue;
    active_planes[plane] = 1;
  }
  if (start_mi_row < stop_mi_row) {
    const int first_row = start_mi_row >> mib_size_log2;
    const int last_mi_row =
        start_mi_row + ((stop_mi_row - 1 - start_mi_row) / mib_size) * mib_size;
    const int last_row = last_mi_row >> mib_size_log2;
    const int row_lo = first_row > 0 ? first_row - 1 : 0;
    const int row_hi = AVMMIN(last_row, sb_rows - 1);
    const int rows_to_reset = row_hi >= row_lo ? row_hi - row_lo + 1 : 0;
    for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
      if (!active_planes[plane] || rows_to_reset <= 0) continue;
      memset(lf_sync->cur_sb_col[plane] + row_lo, -1,
             sizeof(*(lf_sync->cur_sb_col[plane])) * rows_to_reset);
      AV2LfEncRowNeeds *const plane_needs = lf_enc_row_needs(lf_sync, plane, 0);
      for (int row = row_lo; row < row_lo + rows_to_reset; ++row) {
        lf_sync->enc_sync[plane][row].progress = -1;
        lf_sync->enc_sync[plane][row].waiter_count = 0;
        plane_needs[row].need[0] = AV2_LF_NEED_NONE;
        plane_needs[row].need[1] = AV2_LF_NEED_NONE;
      }
    }
  }
  enqueue_lf_jobs(lf_sync, cm, start_mi_row, stop_mi_row, plane_start,
                  plane_end, mib_size, 1);
  const int enc_sb_cols =
      ALIGN_POWER_OF_TWO(cm->mi_params.mi_cols, mib_size_log2) >>
      mib_size_log2;
  EncLfDispatch dispatch;
  dispatch.lf_sync = lf_sync;
  dispatch.job_queue = lf_sync->job_queue;
  dispatch.jobs_enqueued = lf_sync->jobs_enqueued;
  dispatch.jobs_vertical = lf_sync->jobs_vertical;
  dispatch.num_workers = num_workers;
  dispatch.mib_size_log2 = mib_size_log2;
  dispatch.sb_cols = enc_sb_cols;
  dispatch.terminal_progress = enc_sb_cols + lf_sync->sync_range;
  dispatch.cursor = 0;
  dispatch.vert_inflight = 0;
  dispatch.vertical_remaining = lf_sync->jobs_vertical;
  for (int i = 0; i < num_workers; ++i) {
    LFWorkerData *const lf_data = &lf_sync->lfdata[i];
    loop_filter_data_reset(lf_data, frame, cm, xd);
  }
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 1; i < num_workers; ++i) {
    AVxWorker *const worker = &aux_workers[i - 1];
    worker->hook = loop_filter_row_worker_enc;
    worker->data1 = &dispatch;
    worker->data2 = &lf_sync->lfdata[i];
    winterface->launch(worker);
  }
  loop_filter_row_worker_enc(&dispatch, &lf_sync->lfdata[0]);
  int had_error = 0;
  for (int i = 1; i < num_workers; ++i) {
    had_error |= !winterface->sync(&aux_workers[i - 1]);
  }
  if (had_error) {
    avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                       "Failed to process loop filter frame");
  }
}

// Initialize ccso worker data
static INLINE void ccso_data_reset(CCSOWorkerData *ccsoworkerdata,
                                   AV2_COMMON *cm, MACROBLOCKD *xd,
                                   uint16_t *ext_rec_y) {
  ccsoworkerdata->cm = cm;
  ccsoworkerdata->xd = xd;
  ccsoworkerdata->src_y = ext_rec_y;
}

// Allocate memory for ccso row synchronization
static void ccso_filter_alloc(AV2CcsoSync *ccso_sync, AV2_COMMON *cm, int rows,
                              int num_workers, int job_capacity) {
  ccso_sync->rows = rows;
#if CONFIG_MULTITHREAD
  CHECK_MEM_ERROR(cm, ccso_sync->job_mutex,
                  avm_malloc(sizeof(*(ccso_sync->job_mutex))));
  if (ccso_sync->job_mutex) {
    pthread_mutex_init(ccso_sync->job_mutex, NULL);
  }
#endif  // CONFIG_MULTITHREAD
  CHECK_MEM_ERROR(
      cm, ccso_sync->ccsoworkerdata,
      avm_malloc(num_workers * sizeof(*(ccso_sync->ccsoworkerdata))));
  ccso_sync->num_workers = num_workers;

  const int capacity = job_capacity > 0 ? job_capacity : 1;
  CHECK_MEM_ERROR(cm, ccso_sync->job_queue,
                  avm_malloc(sizeof(*(ccso_sync->job_queue)) * capacity));
  ccso_sync->job_queue_capacity = capacity;
}

// Deallocate ccso synchronization related mutex and data
void av2_ccso_filter_dealloc(AV2CcsoSync *ccso_sync) {
  if (ccso_sync != NULL) {
#if CONFIG_MULTITHREAD
    if (ccso_sync->job_mutex != NULL) {
      pthread_mutex_destroy(ccso_sync->job_mutex);
      avm_free(ccso_sync->job_mutex);
    }
#endif  // CONFIG_MULTITHREAD
    avm_free(ccso_sync->ccsoworkerdata);

    avm_free(ccso_sync->job_queue);
    // clear the structure as the source of this call may be a resize in which
    // case this call will be followed by an _alloc() which may fail.
    av2_zero(*ccso_sync);
  }
}

// Compares the number of CCSO blocks processed between two rows used for job
// sorting
static int compare_ccso_blk_proc(const void *a, const void *b) {
  const AV2CCSOMTInfo *structA = (const AV2CCSOMTInfo *)a;
  const AV2CCSOMTInfo *structB = (const AV2CCSOMTInfo *)b;

  if (structA->blk_proc < structB->blk_proc) {
    return 1;  // structA comes after structB
  } else if (structA->blk_proc > structB->blk_proc) {
    return -1;  // structA comes before structB
  } else {
    return 0;  // Elements are equal
  }
}

// Generates compact runs of enabled CCSO process blocks per plane row.
// Dense rows are split at a target run length, sparse neighboring runs are
// bundled across small gaps, and empty spans are never queued.
static void enqueue_ccso_jobs(AV2CcsoSync *ccso_sync, AV2_COMMON *cm,
                              MACROBLOCKD *xd) {
  AV2CCSOMTInfo *ccso_job_queue = ccso_sync->job_queue;
  ccso_sync->jobs_enqueued = 0;
  __atomic_store_n(&ccso_sync->jobs_dequeued, 0, __ATOMIC_RELAXED);
  const int num_planes = av2_num_planes(cm);
  const int inc_row = 1 << CCSO_PROC_BLK_LOG2;
  const int blk_size = 1 << get_ccso_unit_size_log2_adaptive_tile(cm);
  const int blk_log2 = get_ccso_unit_size_log2_adaptive_tile(cm);
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int merge_gap = 2;
  for (int plane = 0; plane < num_planes; plane++) {
    if (!cm->ccso_info.ccso_enable[plane]) continue;
    const int pic_height = xd->plane[plane].dst.height;
    const int pic_width = xd->plane[plane].dst.width;
    int blk_log2_x = blk_log2;
    int blk_log2_y = blk_log2;
    if (plane != 0) {
      blk_log2_x -= cm->seq_params.subsampling_x;
      blk_log2_y -= cm->seq_params.subsampling_y;
    }
    const int ncols = (pic_width + inc_row - 1) / inc_row;
    int target = ncols / AVMMAX(1, 2 * ccso_sync->num_workers);
    if (target < 4) target = 4;
    if (target > 32) target = 32;
    for (int row = 0; row < pic_height; row += inc_row) {
      const int ccso_blk_idx_y = (blk_size >> MI_SIZE_LOG2) *
                                 (row >> blk_log2_y) * mi_params->mi_stride;
      int run_start = -1;
      int run_last = -1;
      int run_blks = 0;
      for (int ci = 0; ci < ncols; ++ci) {
        const int col = ci * inc_row;
        const int ccso_blk_idx =
            ccso_blk_idx_y + (blk_size >> MI_SIZE_LOG2) * (col >> blk_log2_x);
        const bool use_ccso =
            (plane == 0) ? mi_params->mi_grid_base[ccso_blk_idx]->ccso_blk_y
            : (plane == 1)
                ? mi_params->mi_grid_base[ccso_blk_idx]->ccso_blk_u
                : mi_params->mi_grid_base[ccso_blk_idx]->ccso_blk_v;
        if (!use_ccso) continue;
        const int gap = run_last >= 0 ? ci - run_last - 1 : 0;
        const int span = run_start >= 0 ? ci + 1 - run_start : 0;
        if (run_start < 0 || gap > merge_gap || span > target) {
          if (run_start >= 0) {
            AV2CCSOMTInfo *const j = &ccso_job_queue[ccso_sync->jobs_enqueued++];
            j->row = row;
            j->plane = plane;
            j->blk_proc = run_blks;
            j->col_start = run_start * inc_row;
            j->col_end = AVMMIN((run_last + 1) * inc_row, pic_width);
          }
          run_start = ci;
          run_blks = 0;
        }
        run_last = ci;
        run_blks++;
        if (run_last + 1 - run_start >= target) {
          AV2CCSOMTInfo *const j = &ccso_job_queue[ccso_sync->jobs_enqueued++];
          j->row = row;
          j->plane = plane;
          j->blk_proc = run_blks;
          j->col_start = run_start * inc_row;
          j->col_end = AVMMIN((run_last + 1) * inc_row, pic_width);
          run_start = -1;
          run_last = -1;
          run_blks = 0;
        }
      }
      if (run_start >= 0) {
        AV2CCSOMTInfo *const j = &ccso_job_queue[ccso_sync->jobs_enqueued++];
        j->row = row;
        j->plane = plane;
        j->blk_proc = run_blks;
        j->col_start = run_start * inc_row;
        j->col_end = AVMMIN((run_last + 1) * inc_row, pic_width);
      }
    }
  }
  qsort(ccso_sync->job_queue, ccso_sync->jobs_enqueued,
        sizeof(ccso_sync->job_queue[0]), compare_ccso_blk_proc);
}

// Returns job info for each thread using a lock-free atomic claim cursor.
static AV2CCSOMTInfo *get_ccso_job_info(AV2CcsoSync *ccso_sync) {
  AV2CCSOMTInfo *cur_job_info = NULL;

#if CONFIG_MULTITHREAD
  const int idx = __atomic_fetch_add(&ccso_sync->jobs_dequeued, 1,
                                     __ATOMIC_RELAXED);
  if (idx < ccso_sync->jobs_enqueued) cur_job_info = ccso_sync->job_queue + idx;
#else
  if (ccso_sync->jobs_dequeued < ccso_sync->jobs_enqueued)
    cur_job_info = ccso_sync->job_queue + ccso_sync->jobs_dequeued++;
#endif
  return cur_job_info;
}

// Process compact CCSO runs by atomic range claim.
static INLINE void process_ccso_rows(AV2_COMMON *const cm, MACROBLOCKD *xd,
                                     uint16_t *src_y,
                                     AV2CcsoSync *const ccso_sync) {
  int src_cls[2];
  int src_loc[2];
  const int ccso_ext_stride = xd->plane[0].dst.width + (CCSO_PADDING_SIZE << 1);
  const int blk_log2 = get_ccso_unit_size_log2_adaptive_tile(cm);

  while (1) {
    AV2CCSOMTInfo *cur_job_info = get_ccso_job_info(ccso_sync);
    if (cur_job_info == NULL) break;

    int blk_log2_x = blk_log2;
    int blk_log2_y = blk_log2;
    const int row = cur_job_info->row;
    const int plane = cur_job_info->plane;
    uint16_t *dst_yuv = xd->plane[plane].dst.buf;
    const uint16_t thr = quant_sz[cm->ccso_info.scale_idx[plane]]
                                 [cm->ccso_info.quant_idx[plane]];
    const uint8_t filter_sup = cm->ccso_info.ext_filter_support[plane];
    const int dst_stride = xd->plane[plane].dst.stride;
    const int proc_unit_log2 =
        cm->mib_size_log2 -
        AVMMAX(xd->plane[plane].subsampling_x, xd->plane[plane].subsampling_y) +
        MI_SIZE_LOG2;
    const int y_uv_vscale = xd->plane[plane].subsampling_y;
    derive_ccso_sample_pos(src_loc, ccso_ext_stride, filter_sup);
    if (plane != 0) {
      blk_log2_x -= cm->seq_params.subsampling_x;
      blk_log2_y -= cm->seq_params.subsampling_y;
    }
    const int unit_log2_x = AVMMIN(proc_unit_log2, blk_log2_x);
    const int unit_log2_y = AVMMIN(proc_unit_log2, blk_log2_y);
    const int blk_size = 1 << blk_log2;
    const int blk_log2_proc = CCSO_PROC_BLK_LOG2;
    const int blk_size_proc = 1 << blk_log2_proc;
    const uint16_t *src_y_temp =
        src_y + (CCSO_PADDING_SIZE * ccso_ext_stride + CCSO_PADDING_SIZE) +
        (row >> CCSO_PROC_BLK_LOG2) *
            (ccso_ext_stride << (blk_log2_proc + y_uv_vscale));
    uint16_t *dst_yuv_temp =
        dst_yuv + (row >> CCSO_PROC_BLK_LOG2) * (dst_stride << blk_log2_proc);

    av2_apply_ccso_filter_for_row_range(
        cm, xd, src_y_temp, dst_yuv_temp, src_loc, src_cls, row, thr, blk_size,
        blk_size_proc, blk_log2_x, blk_log2_y, unit_log2_x, unit_log2_y, plane,
        cur_job_info->col_start, cur_job_info->col_end);
  }
}

// Row based processing of ccso worker
static int ccso_row_worker(void *arg1, void *arg2) {
  AV2CcsoSync *ccso_sync = (AV2CcsoSync *)arg1;
  CCSOWorkerData *ccso_data = (CCSOWorkerData *)arg2;
  process_ccso_rows(ccso_data->cm, ccso_data->xd, ccso_data->src_y, ccso_sync);
  return 1;
}

// Apply CCSO filter for frame with multithread support
static void apply_ccso_filter_mt(AVxWorker *workers, int nworkers,
                                 AV2_COMMON *const cm, MACROBLOCKD *const xd,
                                 uint16_t *ext_rec_y, AV2CcsoSync *ccso_sync) {
  const int num_planes = av2_num_planes(cm);
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  int num_proc_blk_rows = 0;
  const int num_workers = nworkers;
  const int round_offset = (1 << CCSO_PROC_BLK_LOG2) - 1;

  for (int plane = 0; plane < num_planes; plane++) {
    const int pic_height = xd->plane[plane].dst.height;
    if (cm->ccso_info.ccso_enable[plane])
      num_proc_blk_rows +=
          (pic_height + round_offset) >> CCSO_PROC_BLK_LOG2;
  }

  int max_jobs = 0;
  const int inc_row = 1 << CCSO_PROC_BLK_LOG2;
  for (int plane = 0; plane < num_planes; plane++) {
    if (!cm->ccso_info.ccso_enable[plane]) continue;
    const int cols = (xd->plane[plane].dst.width + inc_row - 1) / inc_row;
    const int rows = (xd->plane[plane].dst.height + inc_row - 1) / inc_row;
    max_jobs += cols * rows;
  }
  if (num_proc_blk_rows != ccso_sync->rows ||
      num_workers > ccso_sync->num_workers || max_jobs <= 0 ||
      max_jobs > ccso_sync->job_queue_capacity) {
    av2_ccso_filter_dealloc(ccso_sync);
    ccso_filter_alloc(ccso_sync, cm, num_proc_blk_rows, num_workers, max_jobs);
  }

  enqueue_ccso_jobs(ccso_sync, cm, xd);
  // return if no blocks in frame are to be filtered
  if (ccso_sync->jobs_enqueued == 0) return;

  // Setup ccso worker data and execute
  for (int i = 0; i < num_workers; ++i) {
    AVxWorker *const worker = &workers[i];
    CCSOWorkerData *const ccso_data = &ccso_sync->ccsoworkerdata[i];
    worker->hook = ccso_row_worker;
    worker->data1 = ccso_sync;
    worker->data2 = ccso_data;

    // ccso data
    ccso_data_reset(ccso_data, cm, xd, ext_rec_y);

    // Start the workers
    if (i == num_workers - 1) {
      winterface->execute(worker);
    } else {
      winterface->launch(worker);
    }
  }

  // Wait till all workers are finished
  for (int i = 0; i < num_workers; ++i) {
    winterface->sync(&workers[i]);
  }
}

void av2_ccso_frame_mt(YV12_BUFFER_CONFIG *frame, AV2_COMMON *cm,
                       MACROBLOCKD *xd, AVxWorker *workers, int num_workers,
                       uint16_t *ext_rec_y, AV2CcsoSync *ccso_sync) {
  const int num_planes = av2_num_planes(cm);
  av2_setup_dst_planes(xd->plane, frame, 0, 0, 0, num_planes, NULL);

  apply_ccso_filter_mt(workers, num_workers, cm, xd, ext_rec_y, ccso_sync);
}

// Get next TIP row job for the worker
static AV2TIPMTInfo *get_tip_job_info(AV2TipSync *const tip_sync) {
  AV2TIPMTInfo *cur_job_info = NULL;

#if CONFIG_MULTITHREAD
  pthread_mutex_lock(tip_sync->job_mutex);
  if (tip_sync->jobs_dequeued < tip_sync->jobs_enqueued) {
    cur_job_info = tip_sync->job_queue + tip_sync->jobs_dequeued;
    tip_sync->jobs_dequeued++;
  }
  pthread_mutex_unlock(tip_sync->job_mutex);
#else
  (void)tip_sync;
#endif
  return cur_job_info;
}

// Process TIP row jobs of the given worker
static INLINE void process_tip_rows(
    AV2_COMMON *const cm, MACROBLOCKD *xd, uint16_t **mc_buf,
    CONV_BUF_TYPE *tmp_conv_dst, CalcSubpelParamsFunc calc_subpel_params_func,
    int copy_refined_mvs, AV2TipSync *const tip_sync) {
  const int unit_blk_size =
      (get_unit_bsize_for_tip_frame(
           cm->features.tip_frame_mode, cm->tip_interp_filter,
           cm->seq_params.enable_tip_refinemv) == BLOCK_16X16)
          ? 16
          : 8;

  const int mvs_rows =
      ROUND_POWER_OF_TWO(cm->mi_params.mi_rows, TMVP_SHIFT_BITS);
  const int mvs_cols =
      ROUND_POWER_OF_TWO(cm->mi_params.mi_cols, TMVP_SHIFT_BITS);
  while (1) {
    AV2TIPMTInfo *cur_job_info = get_tip_job_info(tip_sync);
    // Break the while loop if no job is available
    if (cur_job_info == NULL) break;
    const int blk_row = cur_job_info->row;
    av2_tip_setup_tip_frame_row(
        cm, xd, blk_row, 0, mvs_rows, mvs_cols, mvs_cols, unit_blk_size,
        MAX_BLOCK_SIZE_WITH_SAME_MV, mc_buf, tmp_conv_dst,
        calc_subpel_params_func, copy_refined_mvs);
  }
}

// Row based processing of TIP worker
static int tip_row_worker(void *arg1, void *arg2) {
  AV2TipSync *const tip_sync = (AV2TipSync *)arg1;
  TIPWorkerData *const tip_worker_data = (TIPWorkerData *)arg2;
  process_tip_rows(tip_worker_data->cm, &tip_worker_data->xd,
                   tip_worker_data->mc_buf, tip_worker_data->tmp_conv_dst,
                   tip_worker_data->calc_subpel_params_func,
                   tip_worker_data->copy_refined_mvs, tip_sync);
  return 1;
}

#define TIP_ENC_MAX_ROW_WEIGHTS 1024

// Encoder-only row band planner. Plans contiguous full-row bands from exact
// same-MV prediction-unit run counts so heavy rows stay singleton bands; falls
// back to equal bands when counts are unavailable (e.g. MV refinement paths).
int av2_tip_enc_plan_row_bands(const AV2_COMMON *cm, int unit_blk_size,
                               int max_allow_blk_size, int num_rows, int step,
                               int mvs_cols, int num_workers, int *band_start,
                               int *band_end, int max_bands) {
  if (cm == NULL || num_rows <= 0 || step <= 0 || mvs_cols <= 0 ||
      band_start == NULL || band_end == NULL || max_bands <= 0) {
    return 0;
  }
  if (max_bands > num_rows) max_bands = num_rows;
  if (max_bands <= 0) return 0;
  int use_counts = is_tip_mv_refinement_disabled_for_unit_size_16x16(
                       unit_blk_size, cm->seq_params.enable_tip_refinemv,
                       cm->features.tip_frame_mode) &&
                   cm->tpl_mvs_rows != NULL &&
                   num_rows <= TIP_ENC_MAX_ROW_WEIGHTS;
  int weights[TIP_ENC_MAX_ROW_WEIGHTS];
  int total_weight = 0;
  if (use_counts) {
    const int mvs_rows =
        ROUND_POWER_OF_TWO(cm->mi_params.mi_rows, TMVP_SHIFT_BITS);
    if (mvs_rows <= 0) {
      use_counts = 0;
    } else {
      for (int i = 0; i < num_rows; ++i) {
        const int blk_row = i * step;
        if (blk_row >= mvs_rows) {
          use_counts = 0;
          break;
        }
        const TPL_MV_REF *const tpl_row = cm->tpl_mvs_rows[blk_row];
        int col = 0;
        int count = 0;
        while (col < mvs_cols) {
          const int w = get_tip_block_width_with_same_mv(
              cm, tpl_row, unit_blk_size, col, mvs_cols,
              max_allow_blk_size);
          int adv = w >> TMVP_MI_SZ_LOG2;
          if (adv <= 0) adv = step;
          col += adv;
          ++count;
        }
        weights[i] = count > 0 ? count : 1;
        total_weight += weights[i];
      }
      if (total_weight <= 0) use_counts = 0;
    }
  }
  if (!use_counts) {
    int nbands = max_bands;
    if (nbands > num_rows) nbands = num_rows;
    const int target = AVMMAX(1, num_workers * 3);
    if (nbands > target) nbands = target;
    for (int b = 0; b < nbands; ++b) {
      band_start[b] = (int)(((int64_t)b * num_rows) / nbands);
      band_end[b] = (int)(((int64_t)(b + 1) * num_rows) / nbands);
    }
    return nbands;
  }
  int target_bands = AVMMAX(1, num_workers * 3);
  if (target_bands > max_bands) target_bands = max_bands;
  if (target_bands > num_rows) target_bands = num_rows;
  const int target_weight =
      AVMMAX(1, (total_weight + target_bands - 1) / target_bands);
  int b = 0;
  int i = 0;
  while (i < num_rows) {
    const int start = i;
    int j = i + 1;
    if (b < max_bands - 1 && weights[i] <= target_weight) {
      int acc = weights[i];
      while (j < num_rows && acc + weights[j] <= target_weight) {
        acc += weights[j];
        ++j;
      }
    }
    if (b == max_bands - 1) j = num_rows;
    band_start[b] = start;
    band_end[b] = j;
    ++b;
    i = j;
  }
  return b;
}

// Generates TIP row job list
static void enqueue_tip_jobs(AV2TipSync *const tip_sync, int mvs_rows,
                             int step) {
  AV2TIPMTInfo *tip_job_queue = tip_sync->job_queue;
  tip_sync->jobs_enqueued = 0;
  tip_sync->jobs_dequeued = 0;
  for (int row = 0; row < mvs_rows; row += step) {
    tip_job_queue->row = row;
    tip_job_queue++;
    tip_sync->jobs_enqueued++;
  }
}

// Deallocate TIP synchronization related mutex and data
void av2_tip_dealloc(AV2TipSync *const tip_sync) {
  if (tip_sync != NULL) {
#if CONFIG_MULTITHREAD
    if (tip_sync->job_mutex != NULL) {
      pthread_mutex_destroy(tip_sync->job_mutex);
      avm_free(tip_sync->job_mutex);
    }
#endif  // CONFIG_MULTITHREAD

    avm_free(tip_sync->job_queue);
    // clear the structure as the source of this call may be a resize in which
    // case this call will be followed by an _alloc() which may fail.
    av2_zero(*tip_sync);
  }
}

// Allocate memory for TIP row synchronization
static void tip_alloc(AV2TipSync *const tip_sync, AV2_COMMON *cm,
                      int num_workers, int mvs_rows, int unit_blk_size,
                      int step) {
  tip_sync->unit_blk_size = unit_blk_size;
#if CONFIG_MULTITHREAD
  CHECK_MEM_ERROR(cm, tip_sync->job_mutex,
                  avm_malloc(sizeof(*(tip_sync->job_mutex))));
  if (tip_sync->job_mutex) {
    pthread_mutex_init(tip_sync->job_mutex, NULL);
  }
#endif  // CONFIG_MULTITHREAD
  tip_sync->num_workers = num_workers;

  // One job per row of units, the last one possibly partial.
  const int num_jobs = (mvs_rows + step - 1) / step;
  CHECK_MEM_ERROR(cm, tip_sync->job_queue,
                  avm_malloc(sizeof(*(tip_sync->job_queue)) * num_jobs));
  tip_sync->job_queue_size = num_jobs;
}

// Setup TIP frame with multithread support
void av2_setup_tip_frame_mt(AV2_COMMON *cm,
                            CalcSubpelParamsFunc calc_subpel_params_func,
                            int copy_refined_mvs, AVxWorker *const workers,
                            int num_workers, AV2TipSync *const tip_sync,
                            TIPWorkerData *const tip_worker_data) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  const int unit_blk_size =
      (get_unit_bsize_for_tip_frame(
           cm->features.tip_frame_mode, cm->tip_interp_filter,
           cm->seq_params.enable_tip_refinemv) == BLOCK_16X16)
          ? 16
          : 8;
  const int mvs_rows =
      ROUND_POWER_OF_TWO(cm->mi_params.mi_rows, TMVP_SHIFT_BITS);
  const int step = (unit_blk_size >> TMVP_MI_SZ_LOG2);
  const int num_jobs = (mvs_rows + step - 1) / step;
  if (tip_sync->unit_blk_size != unit_blk_size ||
      num_workers > tip_sync->num_workers ||
      num_jobs > tip_sync->job_queue_size) {
    av2_tip_dealloc(tip_sync);
    tip_alloc(tip_sync, cm, num_workers, mvs_rows, unit_blk_size, step);
  }
  enqueue_tip_jobs(tip_sync, mvs_rows, step);

  // Setup TIP worker data and execute
  for (int i = 0; i < num_workers; ++i) {
    AVxWorker *const worker = &workers[i];
    tip_worker_data[i].calc_subpel_params_func = calc_subpel_params_func;
    tip_worker_data[i].copy_refined_mvs = copy_refined_mvs;
    tip_worker_data[i].cm = cm;

    TIPWorkerData *const tip_data = &tip_worker_data[i];
    worker->hook = tip_row_worker;
    worker->data1 = tip_sync;
    worker->data2 = tip_data;
    // Start the workers
    if (i == num_workers - 1) {
      winterface->execute(worker);
    } else {
      winterface->launch(worker);
    }
  }

  // Wait till all workers are finished
  for (int i = 0; i < num_workers; ++i) {
    winterface->sync(&workers[i]);
  }
}

// Allocate memory for loop restoration row worker data
static void loop_restoration_alloc(AV2LrSync *lr_sync, AV2_COMMON *cm,
                                   int num_workers, int num_rows_lr) {
  lr_sync->rows = num_rows_lr;
#if CONFIG_MULTITHREAD
  {
    CHECK_MEM_ERROR(cm, lr_sync->job_mutex,
                    avm_malloc(sizeof(*(lr_sync->job_mutex))));
    if (lr_sync->job_mutex) {
      pthread_mutex_init(lr_sync->job_mutex, NULL);
    }
  }
#endif  // CONFIG_MULTITHREAD
  CHECK_MEM_ERROR(cm, lr_sync->lrworkerdata,
                  avm_malloc(num_workers * sizeof(*(lr_sync->lrworkerdata))));

  for (int worker_idx = 0; worker_idx < num_workers; ++worker_idx) {
    if (worker_idx < num_workers - 1) {
      CHECK_MEM_ERROR(
          cm, lr_sync->lrworkerdata[worker_idx].scratch_buf,
          avm_malloc(MAX_LRU_STRIPE_BUF_SIZE *
                     sizeof(*lr_sync->lrworkerdata[0].scratch_buf)));

    } else {
      lr_sync->lrworkerdata[worker_idx].scratch_buf = cm->lru_stripe_buf;
    }
  }

  lr_sync->num_workers = num_workers;
  CHECK_MEM_ERROR(cm, lr_sync->job_queue,
                  avm_malloc(sizeof(*lr_sync->job_queue) * num_rows_lr));
  CHECK_MEM_ERROR(cm, lr_sync->job_sort_keys,
                  avm_malloc(sizeof(*lr_sync->job_sort_keys) * num_rows_lr));
  CHECK_MEM_ERROR(cm, lr_sync->job_dispatch,
                  avm_malloc(sizeof(*lr_sync->job_dispatch) * num_rows_lr));
  CHECK_MEM_ERROR(cm, lr_sync->job_template,
                  avm_malloc(sizeof(*lr_sync->job_template) * num_rows_lr));
}

// Deallocate loop restoration worker data and scratch buffer
void av2_loop_restoration_dealloc(AV2LrSync *lr_sync, int num_workers) {
  if (lr_sync != NULL) {
#if CONFIG_MULTITHREAD
    if (lr_sync->job_mutex != NULL) {
      pthread_mutex_destroy(lr_sync->job_mutex);
      avm_free(lr_sync->job_mutex);
    }
#endif  // CONFIG_MULTITHREAD

    avm_free(lr_sync->job_sort_keys);
    avm_free(lr_sync->job_dispatch);
    avm_free(lr_sync->job_template);
    avm_free(lr_sync->job_queue);

    if (lr_sync->lrworkerdata) {
      for (int worker_idx = 0; worker_idx < num_workers - 1; worker_idx++) {
        LRWorkerData *const workerdata_data =
            lr_sync->lrworkerdata + worker_idx;

        avm_free(workerdata_data->scratch_buf);
      }
      avm_free(lr_sync->lrworkerdata);
    }

    // clear the structure as the source of this call may be a resize in which
    // case this call will be followed by an _alloc() which may fail.
    av2_zero(*lr_sync);
  }
}

// Compares the number of none type RUs processed between two row jobs and sorts
// the jobs
static int compare_lr_none_blk_proc(const void *a, const void *b) {
  const AV2LrMTInfo *structA = (const AV2LrMTInfo *)a;
  const AV2LrMTInfo *structB = (const AV2LrMTInfo *)b;

  if (structA->none_type_count < structB->none_type_count)
    return -1;
  else if (structA->none_type_count > structB->none_type_count)
    return 1;
  else
    return 0;
}

// Estimated relative per-pixel cost of filtering a restoration unit of the
// given type. NONE still copies the stripe; chroma adds cross-plane/setup cost.
static INLINE int lr_unit_cost(RestorationType rtype, int is_uv) {
  int cost;
  switch (rtype) {
    case RESTORE_NONE: cost = 1; break;
    case RESTORE_PC_WIENER: cost = 9; break;
    case RESTORE_WIENER_NONSEP: cost = 6; break;
    default: cost = 4; break;
  }
  if (is_uv && rtype != RESTORE_NONE) cost += 2;
  return cost;
}

// Orders encoder restoration job keys by descending estimated work; equal work
// keeps raster enqueue order so job assignment stays deterministic.
static int compare_lr_work_proc(const void *a, const void *b) {
  const AV2LrSortKey *structA = (const AV2LrSortKey *)a;
  const AV2LrSortKey *structB = (const AV2LrSortKey *)b;

  if (structA->work_estimate != structB->work_estimate)
    return structA->work_estimate < structB->work_estimate ? 1 : -1;
  if (structA->order != structB->order)
    return structA->order < structB->order ? -1 : 1;
  return 0;
}

// Prepares lr stripe row job list and sorts the jobs in descending order based
// on number of none type LRU.
static void enqueue_lr_jobs(AV2LrSync *lr_sync, AV2LrStruct *lr_ctxt,
                            AV2_COMMON *cm) {
  FilterFrameCtxt *ctxt = lr_ctxt->ctxt;

  const int num_planes = av2_num_planes(cm);
  AV2LrMTInfo *lr_job_queue = lr_sync->job_queue;
  int32_t job_counter = 0;
  lr_sync->jobs_enqueued = 0;
  lr_sync->jobs_dequeued = 0;

  const int num_tile_rows = cm->tiles.rows;
  const int num_tile_cols = cm->tiles.cols;

  for (int plane = 0; plane < num_planes; plane++) {
    if (cm->rst_info[plane].frame_restoration_type == RESTORE_NONE) continue;
    const int is_uv = plane > 0;
    const int ss_y = is_uv && cm->seq_params.subsampling_y;
    const int unit_size = ctxt[plane].rsi->restoration_unit_size;

    for (int tile_row = 0; tile_row < num_tile_rows; ++tile_row) {
      for (int tile_col = 0; tile_col < num_tile_cols; ++tile_col) {
        AV2PixelRect tile_rect;
        TileInfo tile_info;
        av2_tile_init(&tile_info, cm, tile_row, tile_col);
        tile_rect = av2_get_tile_rect(&tile_info, cm, is_uv);
        const int unit_idx0 = get_ru_index_for_tile_start(&cm->rst_info[plane],
                                                          tile_row, tile_col);
        const int tile_h = tile_rect.bottom - tile_rect.top;
        int y0 = 0, lr_unit_row = 0;

        // Loop over tile height in steps of LR unit size.
        while (y0 < tile_h) {
          int remaining_h = tile_h - y0;
          int lru_height = (lr_unit_row ==
                            ctxt[plane].rsi->vert_units_per_tile[tile_row] - 1)
                               ? remaining_h
                               : unit_size;
          RestorationTileLimits limits;
          limits.v_start = tile_rect.top + y0;
          limits.v_end = tile_rect.top + y0 + lru_height;
          assert(limits.v_end <= tile_rect.bottom);
          // Offset the tile upwards to align with the restoration processing
          // stripe
          if (limits.v_start == tile_rect.top) {
            const int voffset = RESTORATION_UNIT_OFFSET >> ss_y;
            if (limits.v_end < tile_rect.bottom) limits.v_end -= voffset;
            lru_height = limits.v_end - limits.v_start;
          }

          RestorationTileLimits remaining_stripes = limits;
          int unit_row = 0;
          int unit_h = limits.v_end - limits.v_start;

          // Loop over LRU height in steps of stripe_height. Each stripe height
          // and tile row width is a job for
          // av2_foreach_rest_unit_in_tile_row(). Further, for each stripe
          // height there is a loop over tile width in steps of LRU size to
          // check NONE type based on which the jobs are sorted.
          while (unit_row < unit_h) {
            remaining_stripes.v_start = limits.v_start + unit_row;
            const int full_stripe_height = RESTORATION_PROC_UNIT_SIZE >> ss_y;
            const int runit_offset = RESTORATION_UNIT_OFFSET >> ss_y;
            const int rel_tile_stripe =
                (remaining_stripes.v_start - tile_rect.top + runit_offset) /
                full_stripe_height;
            const int nominal_stripe_height =
                full_stripe_height -
                ((rel_tile_stripe == 0) ? runit_offset : 0);
            const int proc_height =
                AVMMIN(nominal_stripe_height,
                       remaining_stripes.v_end - remaining_stripes.v_start);
            const int tile_w = tile_rect.right - tile_rect.left;
            int x0 = 0, stripe_col = 0, lru_none_count = 0;

            // Loop over tile width in steps of LR unit size.
            while (x0 < tile_w) {
              const int remaining_w = tile_w - x0;
              const int lru_width =
                  (stripe_col ==
                   ctxt[plane].rsi->horz_units_per_tile[tile_col] - 1)
                      ? remaining_w
                      : unit_size;

              limits.h_start = tile_rect.left + x0;
              limits.h_end = tile_rect.left + x0 + lru_width;
              assert(limits.h_end <= tile_rect.right);
              const int unit_idx =
                  unit_idx0 +
                  lr_unit_row * ctxt[plane].rsi->horz_units_per_frame +
                  stripe_col;
              const RestorationUnitInfo *lr_unit_info =
                  &ctxt[plane].rsi->unit_info[unit_idx];
              const RestorationType unit_rtype = lr_unit_info->restoration_type;
              if (unit_rtype == RESTORE_NONE) lru_none_count++;
              x0 += lru_width;
              ++stripe_col;
            }

            lr_job_queue[job_counter].lr_unit_row = lr_unit_row;
            lr_job_queue[job_counter].plane = plane;
            lr_job_queue[job_counter].limits = limits;
            lr_job_queue[job_counter].remaining_stripes = remaining_stripes;
            lr_job_queue[job_counter].tile_rect = tile_rect;
            lr_job_queue[job_counter].tile_row = tile_row;
            lr_job_queue[job_counter].tile_col = tile_col;
            lr_job_queue[job_counter].proc_height = proc_height;
            lr_job_queue[job_counter].start_height = unit_row;
            lr_job_queue[job_counter].none_type_count = lru_none_count;
            job_counter++;
            lr_sync->jobs_enqueued++;
            unit_row += proc_height;
          }
          y0 += lru_height;
          ++lr_unit_row;
        }
      }
    }
  }

  // The job which has maximum number of NONE type units should be evaluated at
  // last.
  qsort(lr_sync->job_queue, lr_sync->jobs_enqueued,
        sizeof(lr_sync->job_queue[0]), compare_lr_none_blk_proc);
}

// Encoder-private restoration job enqueue. Populates the per-tile geometry
// (first unit index, tile stripe origin, unit stride/size and horizontal unit
// count) in each job so workers do not repeat lookup chains.
// Upper bound on the number of restoration stripe jobs for every plane and
// tile of the frame. Computed from tile geometry only, so the job vector can
// be sized before the single fill pass and kept stable across frames.
static int count_lr_jobs_upper(AV2_COMMON *cm, int num_planes) {
  const int num_tile_rows = cm->tiles.rows;
  const int num_tile_cols = cm->tiles.cols;
  int capacity = 0;

  for (int plane = 0; plane < num_planes; plane++) {
    if (cm->rst_info[plane].frame_restoration_type == RESTORE_NONE) continue;
    const int is_uv = plane > 0;
    const int ss_y = is_uv && cm->seq_params.subsampling_y;
    const int full_stripe_height = RESTORATION_PROC_UNIT_SIZE >> ss_y;
    const int runit_offset = RESTORATION_UNIT_OFFSET >> ss_y;
    for (int tile_row = 0; tile_row < num_tile_rows; ++tile_row) {
      for (int tile_col = 0; tile_col < num_tile_cols; ++tile_col) {
        TileInfo tile_info;
        av2_tile_init(&tile_info, cm, tile_row, tile_col);
        const AV2PixelRect tile_rect =
            av2_get_tile_rect(&tile_info, cm, is_uv);
        const int tile_h = tile_rect.bottom - tile_rect.top;
        const int stripes = (tile_h + runit_offset + full_stripe_height - 1) /
                            full_stripe_height;
        int hunits = cm->rst_info[plane].horz_units_per_tile[tile_col];
        if (hunits < 1) hunits = 1;
        capacity += stripes * hunits;
      }
    }
  }
  return capacity;
}

static void fill_lr_geom_key(const AV2_COMMON *cm, int num_planes,
                             AV2LrGeomKey *key) {
  memset(key, 0, sizeof(*key));
  key->width = cm->width;
  key->height = cm->height;
  key->mi_rows = cm->mi_params.mi_rows;
  key->mi_cols = cm->mi_params.mi_cols;
  key->tile_rows = cm->tiles.rows;
  key->tile_cols = cm->tiles.cols;
  key->tile_mi_rows = cm->tiles.mi_rows;
  key->tile_mi_cols = cm->tiles.mi_cols;
  key->mib_size_log2 = cm->mib_size_log2;
  key->tile_mib_size_log2 = cm->tiles.mib_size_log2;
  key->scale_sb = cm->tiles.scale_sb;
  key->subsampling_x = cm->seq_params.subsampling_x;
  key->subsampling_y = cm->seq_params.subsampling_y;
  key->num_planes = num_planes;
  int active_mask = 0;
  for (int plane = 0; plane < num_planes; ++plane) {
    if (cm->rst_info[plane].frame_restoration_type != RESTORE_NONE)
      active_mask |= 1 << plane;
    key->unit_size[plane] = cm->rst_info[plane].restoration_unit_size;
  }
  key->active_mask = active_mask;
  for (int i = 0; i <= key->tile_cols; ++i)
    key->col_start_sb[i] = cm->tiles.col_start_sb[i];
  for (int i = 0; i <= key->tile_rows; ++i)
    key->row_start_sb[i] = cm->tiles.row_start_sb[i];
}

// Caches the immutable per-job tile/stripe geometry and first-unit indices so
// later frames with the same frame geometry and restoration sizes only need to
// refresh work estimates from the current unit types.
static int build_lr_job_template(AV2LrSync *lr_sync, AV2LrStruct *lr_ctxt,
                                 AV2_COMMON *cm) {
  FilterFrameCtxt *ctxt = lr_ctxt->ctxt;

  const int num_planes = av2_num_planes(cm);
  AV2LrMTInfo *const job_template = lr_sync->job_template;
  int32_t job_counter = 0;

  const int num_tile_rows = cm->tiles.rows;
  const int num_tile_cols = cm->tiles.cols;

  for (int plane = 0; plane < num_planes; plane++) {
    if (cm->rst_info[plane].frame_restoration_type == RESTORE_NONE) continue;
    const int is_uv = plane > 0;
    const int ss_y = is_uv && cm->seq_params.subsampling_y;
    const int unit_size = ctxt[plane].rsi->restoration_unit_size;
    const int unit_stride = ctxt[plane].rsi->horz_units_per_frame;

    for (int tile_row = 0; tile_row < num_tile_rows; ++tile_row) {
      for (int tile_col = 0; tile_col < num_tile_cols; ++tile_col) {
        AV2PixelRect tile_rect;
        TileInfo tile_info;
        av2_tile_init(&tile_info, cm, tile_row, tile_col);
        tile_rect = av2_get_tile_rect(&tile_info, cm, is_uv);
        const int unit_idx0 =
            get_ru_index_for_tile_start(&cm->rst_info[plane], tile_row,
                                        tile_col);
        const int tile_stripe0 =
            get_top_stripe_idx_in_tile(tile_row, 0, cm,
                                       RESTORATION_PROC_UNIT_SIZE,
                                       RESTORATION_UNIT_OFFSET);
        const int hunits_per_tile =
            ctxt[plane].rsi->horz_units_per_tile[tile_col];
        const int tile_h = tile_rect.bottom - tile_rect.top;
        int y0 = 0, lr_unit_row = 0;

        while (y0 < tile_h) {
          int remaining_h = tile_h - y0;
          int lru_height = (lr_unit_row ==
                            ctxt[plane].rsi->vert_units_per_tile[tile_row] - 1)
                               ? remaining_h
                               : unit_size;
          RestorationTileLimits limits;
          limits.v_start = tile_rect.top + y0;
          limits.v_end = tile_rect.top + y0 + lru_height;
          limits.h_start = 0;
          limits.h_end = 0;
          assert(limits.v_end <= tile_rect.bottom);
          if (limits.v_start == tile_rect.top) {
            const int voffset = RESTORATION_UNIT_OFFSET >> ss_y;
            if (limits.v_end < tile_rect.bottom) limits.v_end -= voffset;
            lru_height = limits.v_end - limits.v_start;
          }

          RestorationTileLimits remaining_stripes = limits;
          int unit_row = 0;
          int unit_h = limits.v_end - limits.v_start;
          const int tile_w = tile_rect.right - tile_rect.left;

          while (unit_row < unit_h) {
            remaining_stripes.v_start = limits.v_start + unit_row;
            const int full_stripe_height = RESTORATION_PROC_UNIT_SIZE >> ss_y;
            const int runit_offset = RESTORATION_UNIT_OFFSET >> ss_y;
            const int rel_tile_stripe =
                (remaining_stripes.v_start - tile_rect.top + runit_offset) /
                full_stripe_height;
            const int nominal_stripe_height =
                full_stripe_height -
                ((rel_tile_stripe == 0) ? runit_offset : 0);
            const int proc_height =
                AVMMIN(nominal_stripe_height,
                       remaining_stripes.v_end - remaining_stripes.v_start);

            int x0 = 0;
            for (int stripe_col = 0; stripe_col < hunits_per_tile;
                 ++stripe_col) {
              const int remaining_w = tile_w - x0;
              const int lru_width =
                  (stripe_col == hunits_per_tile - 1) ? remaining_w : unit_size;
              assert(lru_width > 0);
              limits.h_start = tile_rect.left + x0;
              limits.h_end = limits.h_start + lru_width;
              assert(limits.h_end <= tile_rect.right);
              remaining_stripes.h_start = limits.h_start;
              remaining_stripes.h_end = limits.h_end;

              if (job_counter >= lr_sync->rows) return 0;
              AV2LrMTInfo *const job = &job_template[job_counter];
              job->lr_unit_row = lr_unit_row;
              job->plane = plane;
              job->limits = limits;
              job->remaining_stripes = remaining_stripes;
              job->tile_rect = tile_rect;
              job->tile_row = tile_row;
              job->tile_col = tile_col;
              job->proc_height = proc_height;
              job->start_height = unit_row;
              job->none_type_count = 0;
              job->work_estimate = 0;
              job->order = 0;
              job->unit_idx0 = unit_idx0;
              job->tile_stripe0 = tile_stripe0;
              job->hunits_per_tile = hunits_per_tile;
              job->unit_stride = unit_stride;
              job->unit_size = unit_size;
              job->hunit_start = stripe_col;
              job->hunit_end = stripe_col + 1;
              job_counter++;
              x0 += lru_width;
            }
            unit_row += proc_height;
          }
          y0 += lru_height;
          ++lr_unit_row;
        }
      }
    }
  }

  lr_sync->job_template_count = job_counter;
  return 1;
}

static INLINE int lr_jobs_same_stripe(const AV2LrMTInfo *a,
                                      const AV2LrMTInfo *b) {
  return a->plane == b->plane && a->tile_row == b->tile_row &&
         a->tile_col == b->tile_col && a->lr_unit_row == b->lr_unit_row &&
         a->proc_height == b->proc_height &&
         a->start_height == b->start_height &&
         a->unit_idx0 == b->unit_idx0 &&
         a->tile_stripe0 == b->tile_stripe0 &&
         a->hunits_per_tile == b->hunits_per_tile &&
         a->unit_stride == b->unit_stride && a->unit_size == b->unit_size &&
         a->limits.v_start == b->limits.v_start &&
         a->limits.v_end == b->limits.v_end &&
         a->remaining_stripes.v_start == b->remaining_stripes.v_start &&
         a->remaining_stripes.v_end == b->remaining_stripes.v_end &&
         a->tile_rect.left == b->tile_rect.left &&
         a->tile_rect.right == b->tile_rect.right &&
         a->tile_rect.top == b->tile_rect.top &&
         a->tile_rect.bottom == b->tile_rect.bottom &&
         b->hunit_start == a->hunit_end;
}

#define LR_ROSTER_BUCKETS 16

typedef struct LrRosterBand {
  const AV2LrMTInfo *job_template;
  const AV2LrStruct *lr_ctxt;
  AV2_COMMON *cm;
  const int *band_start;
  const int *band_end;
  AV2LrMTInfo *out;
  int out_count;
  int bucket_counts[LR_ROSTER_BUCKETS];
} LrRosterBand;

static INLINE int lr_work_bucket(int work) {
  int b = 0;
  unsigned w = work > 0 ? (unsigned)work : 0;
  while ((w >>= 1) != 0 && b < LR_ROSTER_BUCKETS - 1) ++b;
  return b;
}

// Builds bundles for template entries [start, end) from one stripe-aligned
// band. Bundles never cross stripe boundaries, and adjacent RESTORE_NONE spans
// stay packed together. The result is written into a disjoint slice of the
// backing job array.
static void lr_build_roster_band(LrRosterBand *band, int start, int end) {
  const FilterFrameCtxt *ctxt = band->lr_ctxt->ctxt;
  const AV2LrMTInfo *const job_template = band->job_template;
  AV2LrMTInfo *const out = band->out;
  band->bucket_counts[0] = 0;
  for (int b = 1; b < LR_ROSTER_BUCKETS; ++b) band->bucket_counts[b] = 0;
  int num_out = 0;
  for (int ti = start; ti < end;) {
    const AV2LrMTInfo *const first = &job_template[ti];
    const int plane = first->plane;
    const int is_uv = plane > 0;
    const int unit_idx = first->unit_idx0 +
                         first->lr_unit_row * first->unit_stride +
                         first->hunit_start;
    const RestorationType rtype =
        ctxt[plane].rsi->unit_info[unit_idx].restoration_type;
    int end_ti = ti + 1;
    int hunit_end = first->hunit_end;
    int work = (first->limits.h_end - first->limits.h_start) *
               lr_unit_cost(rtype, is_uv) * first->proc_height;
    if (rtype == RESTORE_NONE) {
      while (end_ti < end) {
        const AV2LrMTInfo *const next = &job_template[end_ti];
        if (!lr_jobs_same_stripe(first, next)) break;
        const int next_unit_idx = next->unit_idx0 +
                                  next->lr_unit_row * next->unit_stride +
                                  next->hunit_start;
        const RestorationType next_rtype =
            ctxt[plane].rsi->unit_info[next_unit_idx].restoration_type;
        if (next_rtype != RESTORE_NONE) break;
        hunit_end = next->hunit_end;
        work += (next->limits.h_end - next->limits.h_start) *
                lr_unit_cost(next_rtype, is_uv) * next->proc_height;
        ++end_ti;
      }
    }
    AV2LrMTInfo *const job = &out[num_out];
    *job = *first;
    const AV2LrMTInfo *const last = &job_template[end_ti - 1];
    job->hunit_end = hunit_end;
    job->limits.h_end = last->limits.h_end;
    job->remaining_stripes.h_end = last->limits.h_end;
    job->none_type_count =
        rtype == RESTORE_NONE ? hunit_end - job->hunit_start : 0;
    job->work_estimate = work;
    job->order = ti;
    band->bucket_counts[lr_work_bucket(work)]++;
    ++num_out;
    ti = end_ti;
  }
  band->out_count = num_out;
}

static int lr_roster_band_worker(void *arg1, void *arg2) {
  (void)arg2;
  LrRosterBand *band = (LrRosterBand *)arg1;
  lr_build_roster_band(band, *band->band_start, *band->band_end);
  return 1;
}

// Builds the encoder LR roster in parallel: stripe-aligned bands make private
// bundles and bucket counts, the caller prefix-sums the buckets into a dispatch
// index, and workers consume that index directly without permuting jobs.
static int enqueue_lr_jobs_enc_mt(AV2LrSync *lr_sync, AV2LrStruct *lr_ctxt,
                                  AV2_COMMON *cm, AVxWorker *workers,
                                  int nworkers) {
  const int num_jobs = lr_sync->job_template_count;
  const AV2LrMTInfo *const job_template = lr_sync->job_template;
  if (nworkers <= 1 || num_jobs < 2) return 0;
  int *group_start = (int *)avm_malloc((size_t)(num_jobs + 1) *
                                       sizeof(*group_start));
  if (group_start == NULL) return 0;
  int num_groups = 0;
  group_start[num_groups++] = 0;
  for (int t = 1; t < num_jobs; ++t) {
    if (!lr_jobs_same_stripe(&job_template[t - 1], &job_template[t])) {
      group_start[num_groups++] = t;
    }
  }
  group_start[num_groups] = num_jobs;
  int bands = AVMMIN(nworkers, num_groups);
  if (bands > MAX_NUM_THREADS) bands = MAX_NUM_THREADS;
  if (bands < 2) {
    avm_free(group_start);
    return 0;
  }
  LrRosterBand *band_data =
      (LrRosterBand *)avm_calloc((size_t)bands, sizeof(*band_data));
  int *band_starts =
      (int *)avm_malloc((size_t)bands * sizeof(*band_starts));
  int *band_ends = (int *)avm_malloc((size_t)bands * sizeof(*band_ends));
  if (band_data == NULL || band_starts == NULL || band_ends == NULL) {
    avm_free(group_start);
    avm_free(band_data);
    avm_free(band_starts);
    avm_free(band_ends);
    return 0;
  }
  for (int b = 0; b < bands; ++b) {
    const int g0 = (b * num_groups) / bands;
    const int g1 = ((b + 1) * num_groups) / bands;
    band_starts[b] = group_start[g0];
    band_ends[b] = group_start[g1];
    LrRosterBand *bd = &band_data[b];
    bd->job_template = job_template;
    bd->lr_ctxt = lr_ctxt;
    bd->cm = cm;
    bd->band_start = &band_starts[b];
    bd->band_end = &band_ends[b];
    bd->out = lr_sync->job_queue + band_starts[b];
    bd->out_count = 0;
  }
  avm_free(group_start);

  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 1; i < bands; ++i) {
    AVxWorker *const worker = &workers[i];
    worker->hook = lr_roster_band_worker;
    worker->data1 = &band_data[i];
    worker->data2 = NULL;
    winterface->launch(worker);
  }
  lr_roster_band_worker(&band_data[0], NULL);
  for (int i = 1; i < bands; ++i) {
    if (!winterface->sync(&workers[i])) {
      assert(0 && "LR roster band worker failed");
    }
  }

  int bucket_counts[LR_ROSTER_BUCKETS] = { 0 };
  int total_out = 0;
  for (int b = 0; b < bands; ++b) {
    total_out += band_data[b].out_count;
    for (int k = 0; k < LR_ROSTER_BUCKETS; ++k) {
      bucket_counts[k] += band_data[b].bucket_counts[k];
    }
  }
  int bucket_base[LR_ROSTER_BUCKETS];
  int pos = 0;
  for (int k = LR_ROSTER_BUCKETS - 1; k >= 0; --k) {
    bucket_base[k] = pos;
    pos += bucket_counts[k];
  }
  assert(pos == total_out);
  int band_bucket_base[LR_ROSTER_BUCKETS];
  int *seen = (int *)avm_calloc((size_t)bands * LR_ROSTER_BUCKETS,
                                sizeof(*seen));
  if (seen == NULL) {
    avm_free(band_data);
    avm_free(band_starts);
    avm_free(band_ends);
    return 0;
  }
  for (int k = 0; k < LR_ROSTER_BUCKETS; ++k) band_bucket_base[k] = bucket_base[k];
  for (int b = 0; b < bands; ++b) {
    const LrRosterBand *bd = &band_data[b];
    for (int i = 0; i < bd->out_count; ++i) {
      const int backing = band_starts[b] + i;
      const int bucket =
          lr_work_bucket(lr_sync->job_queue[backing].work_estimate);
      const int dispatch_pos =
          band_bucket_base[bucket] + seen[b * LR_ROSTER_BUCKETS + bucket];
      lr_sync->job_dispatch[dispatch_pos] = backing;
      seen[b * LR_ROSTER_BUCKETS + bucket]++;
    }
    for (int k = 0; k < LR_ROSTER_BUCKETS; ++k) {
      band_bucket_base[k] += bd->bucket_counts[k];
    }
  }
  avm_free(seen);
  avm_free(band_data);
  avm_free(band_starts);
  avm_free(band_ends);
  lr_sync->jobs_enqueued = total_out;
#if CONFIG_MULTITHREAD
  __atomic_store_n(&lr_sync->jobs_dequeued, 0, __ATOMIC_RELEASE);
#endif
  return 1;
}

static int enqueue_lr_jobs_enc(AV2LrSync *lr_sync, AV2LrStruct *lr_ctxt,
                               AV2_COMMON *cm, AVxWorker *workers,
                               int nworkers) {
  FilterFrameCtxt *ctxt = lr_ctxt->ctxt;

  const int num_planes = av2_num_planes(cm);
  lr_sync->jobs_enqueued = 0;

  AV2LrGeomKey key;
  fill_lr_geom_key(cm, num_planes, &key);
  if (!lr_sync->geom_key_valid ||
      memcmp(&key, &lr_sync->geom_key, sizeof(key)) != 0) {
    lr_sync->geom_key_valid = 0;
    if (!build_lr_job_template(lr_sync, lr_ctxt, cm)) return 0;
    lr_sync->geom_key = key;
    lr_sync->geom_key_valid = 1;
  }

  const int num_jobs = lr_sync->job_template_count;
  if (num_jobs > lr_sync->rows) return 0;
  if (workers != NULL && nworkers > 1 &&
      enqueue_lr_jobs_enc_mt(lr_sync, lr_ctxt, cm, workers, nworkers)) {
    return 1;
  }

  const AV2LrMTInfo *const job_template = lr_sync->job_template;
  AV2LrSortKey *const keys = lr_sync->job_sort_keys;
  AV2LrMTInfo *const lr_job_queue = lr_sync->job_queue;
  int num_bundled = 0;
  for (int ti = 0; ti < num_jobs;) {
    const AV2LrMTInfo *const first = &job_template[ti];
    const int plane = first->plane;
    const int is_uv = plane > 0;
    const int unit_idx =
        first->unit_idx0 + first->lr_unit_row * first->unit_stride +
        first->hunit_start;
    const RestorationType rtype =
        ctxt[plane].rsi->unit_info[unit_idx].restoration_type;
    int end = ti + 1;
    int hunit_end = first->hunit_end;
    int work = (first->limits.h_end - first->limits.h_start) *
               lr_unit_cost(rtype, is_uv) * first->proc_height;
    if (rtype == RESTORE_NONE) {
      while (end < num_jobs) {
        const AV2LrMTInfo *const next = &job_template[end];
        if (!lr_jobs_same_stripe(first, next)) break;
        const int next_unit_idx = next->unit_idx0 +
                                  next->lr_unit_row * next->unit_stride +
                                  next->hunit_start;
        const RestorationType next_rtype =
            ctxt[plane].rsi->unit_info[next_unit_idx].restoration_type;
        if (next_rtype != RESTORE_NONE) break;
        hunit_end = next->hunit_end;
        work += (next->limits.h_end - next->limits.h_start) *
                lr_unit_cost(next_rtype, is_uv) * next->proc_height;
        ++end;
      }
    }
    AV2LrMTInfo *const job = &lr_job_queue[num_bundled];
    *job = *first;
    const AV2LrMTInfo *const last = &job_template[end - 1];
    job->hunit_end = hunit_end;
    job->limits.h_end = last->limits.h_end;
    job->remaining_stripes.h_end = last->limits.h_end;
    job->none_type_count =
        rtype == RESTORE_NONE ? hunit_end - job->hunit_start : 0;
    job->work_estimate = work;
    job->order = ti;
    keys[num_bundled].work_estimate = work;
    keys[num_bundled].order = ti;
    keys[num_bundled].index = num_bundled;
    ++num_bundled;
    ti = end;
  }
  if (num_bundled > 1)
    qsort(keys, num_bundled, sizeof(keys[0]), compare_lr_work_proc);
  for (int i = 0; i < num_bundled; ++i) {
    if (keys[i].index < 0) continue;
    int cur = i;
    AV2LrMTInfo tmp = lr_job_queue[i];
    for (;;) {
      const int next = keys[cur].index;
      keys[cur].index = -1;
      if (next == i) {
        lr_job_queue[cur] = tmp;
        break;
      }
      lr_job_queue[cur] = lr_job_queue[next];
      cur = next;
    }
  }
  // The serial path already permuted the queue in place; identity dispatch
  // preserves the same consumption order.
  for (int i = 0; i < num_bundled; ++i) lr_sync->job_dispatch[i] = i;
  lr_sync->jobs_enqueued = num_bundled;
#if CONFIG_MULTITHREAD
  __atomic_store_n(&lr_sync->jobs_dequeued, 0, __ATOMIC_RELEASE);
#endif
  return 1;
}

static AV2LrMTInfo *get_lr_job_info_enc(AV2LrSync *lr_sync) {
  AV2LrMTInfo *cur_job_info = NULL;

#if CONFIG_MULTITHREAD
  const int idx =
      __atomic_fetch_add(&lr_sync->jobs_dequeued, 1, __ATOMIC_RELAXED);
  if (idx < lr_sync->jobs_enqueued) {
    const int backing = lr_sync->job_dispatch != NULL
                            ? lr_sync->job_dispatch[idx]
                            : idx;
    cur_job_info = lr_sync->job_queue + backing;
  }
#else
  (void)lr_sync;
#endif

  return cur_job_info;
}

static AV2LrMTInfo *get_lr_job_info(AV2LrSync *lr_sync) {
  AV2LrMTInfo *cur_job_info = NULL;

#if CONFIG_MULTITHREAD
  pthread_mutex_lock(lr_sync->job_mutex);

  if (lr_sync->jobs_dequeued < lr_sync->jobs_enqueued) {
    cur_job_info = lr_sync->job_queue + lr_sync->jobs_dequeued;
    lr_sync->jobs_dequeued++;
  }

  pthread_mutex_unlock(lr_sync->job_mutex);
#else
  (void)lr_sync;
#endif

  return cur_job_info;
}

// Implement row loop restoration for each thread.
static int loop_restoration_row_worker(void *arg1, void *arg2) {
  AV2LrSync *const lr_sync = (AV2LrSync *)arg1;
  LRWorkerData *lrworkerdata = (LRWorkerData *)arg2;
  AV2LrStruct *lr_ctxt = (AV2LrStruct *)lrworkerdata->lr_ctxt;
  FilterFrameCtxt *ctxt = lr_ctxt->ctxt;
  AV2_COMMON *cm = lrworkerdata->cm;

  while (1) {
    AV2LrMTInfo *cur_job_info = get_lr_job_info(lr_sync);
    if (cur_job_info == NULL) break;

    const int lr_unit_row = cur_job_info->lr_unit_row;
    const int start_height = cur_job_info->start_height;
    const int proc_height = cur_job_info->proc_height;
    const int plane = cur_job_info->plane;
    const int tile_row = cur_job_info->tile_row;
    const int tile_col = cur_job_info->tile_col;
    const int unit_idx0 =
        get_ru_index_for_tile_start(ctxt[plane].rsi, tile_row, tile_col);
    const int tile_stripe0 = get_top_stripe_idx_in_tile(
        tile_row, 0, cm, RESTORATION_PROC_UNIT_SIZE, RESTORATION_UNIT_OFFSET);

    av2_foreach_rest_unit_in_tile_row(
        &cur_job_info->limits, &cur_job_info->remaining_stripes,
        &cur_job_info->tile_rect, lr_unit_row, start_height, proc_height,
        ctxt[plane].rsi->restoration_unit_size, unit_idx0,
        ctxt[plane].rsi->horz_units_per_tile[tile_col],
        ctxt[plane].rsi->horz_units_per_frame, tile_stripe0, &ctxt[plane],
        lrworkerdata->scratch_buf);
  }
  return 1;
}

// Encoder-private restoration row worker: uses the geometry stored in each
// job descriptor instead of rebuilding it from tile lookup helpers.
static int loop_restoration_row_worker_enc(void *arg1, void *arg2) {
  AV2LrSync *const lr_sync = (AV2LrSync *)arg1;
  LRWorkerData *lrworkerdata = (LRWorkerData *)arg2;
  AV2LrStruct *lr_ctxt = (AV2LrStruct *)lrworkerdata->lr_ctxt;
  FilterFrameCtxt *ctxt = lr_ctxt->ctxt;
  AV2_COMMON *cm = lrworkerdata->cm;

  while (1) {
    AV2LrMTInfo *cur_job_info = get_lr_job_info_enc(lr_sync);
    if (cur_job_info == NULL) break;

    const int lr_unit_row = cur_job_info->lr_unit_row;
    const int start_height = cur_job_info->start_height;
    const int proc_height = cur_job_info->proc_height;
    const int plane = cur_job_info->plane;
    RestorationTileLimits limits = cur_job_info->limits;
    RestorationTileLimits remaining_stripes = cur_job_info->remaining_stripes;

    av2_foreach_rest_unit_in_tile_row_range(
        &limits, &remaining_stripes, &cur_job_info->tile_rect, lr_unit_row,
        start_height, proc_height, cur_job_info->unit_size,
        cur_job_info->unit_idx0, cur_job_info->hunits_per_tile,
        cur_job_info->unit_stride, cur_job_info->tile_stripe0, &ctxt[plane],
        lrworkerdata->scratch_buf, cur_job_info->hunit_start,
        cur_job_info->hunit_end);
  }
  (void)cm;
  return 1;
}

// Grow only the immutable job storage arrays when the restoration geometry
// needs more capacity. Worker scratch and the worker count are retained; the
// geometry cache is invalidated so the template is rebuilt into the new arrays.
static int grow_lr_job_storage(AV2LrSync *lr_sync, int new_capacity) {
  AV2LrMTInfo *const new_queue =
      avm_malloc(sizeof(*new_queue) * (size_t)new_capacity);
  AV2LrSortKey *const new_keys =
      avm_malloc(sizeof(*new_keys) * (size_t)new_capacity);
  int *const new_dispatch =
      avm_malloc(sizeof(*new_dispatch) * (size_t)new_capacity);
  AV2LrMTInfo *const new_template =
      avm_malloc(sizeof(*new_template) * (size_t)new_capacity);
  if (new_queue == NULL || new_keys == NULL || new_dispatch == NULL ||
      new_template == NULL) {
    avm_free(new_queue);
    avm_free(new_keys);
    avm_free(new_dispatch);
    avm_free(new_template);
    return 0;
  }
  avm_free(lr_sync->job_sort_keys);
  avm_free(lr_sync->job_template);
  avm_free(lr_sync->job_queue);
  avm_free(lr_sync->job_dispatch);
  lr_sync->job_queue = new_queue;
  lr_sync->job_sort_keys = new_keys;
  lr_sync->job_dispatch = new_dispatch;
  lr_sync->job_template = new_template;
  lr_sync->rows = new_capacity;
  lr_sync->job_template_count = 0;
  lr_sync->geom_key_valid = 0;
  lr_sync->jobs_enqueued = 0;
  return 1;
}

static void foreach_rest_unit_in_planes_mt(AV2LrStruct *lr_ctxt,
                                           AVxWorker *workers, int nworkers,
                                           AV2LrSync *lr_sync, AV2_COMMON *cm,
                                           int enc_mode) {
  FilterFrameCtxt *ctxt = lr_ctxt->ctxt;

  uint16_t *luma = NULL;
  uint16_t *luma_buf = NULL;
  const YV12_BUFFER_CONFIG *dgd = &cm->cur_frame->buf;
  int luma_stride = dgd->widths[1] + 2 * WIENERNS_UV_BRD;
  const int num_planes = av2_num_planes(cm);

  const int num_tile_cols = cm->tiles.cols;
  const int num_tile_rows = cm->tiles.rows;

  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  int num_rows_lr = 0;

  for (int plane = 0; plane < num_planes; plane++) {
    if (cm->rst_info[plane].frame_restoration_type == RESTORE_NONE) continue;

    ctxt[plane].plane = plane;
    ctxt[plane].base_qindex = cm->quant_params.base_qindex;
    const int is_uv = (plane != AVM_PLANE_Y);
    if (is_uv && luma_buf == NULL)
      luma_buf = wienerns_copy_luma_with_virtual_lines(cm, &luma);
    ctxt[plane].luma = is_uv ? luma : NULL;
    ctxt[plane].luma_stride = is_uv ? luma_stride : -1;
    ctxt[plane].tskip = cm->mi_params.tx_skip[plane];
    ctxt[plane].tskip_stride = cm->mi_params.tx_skip_stride[plane];
    if (plane != AVM_PLANE_Y)
      ctxt[plane].qindex_offset = plane == AVM_PLANE_U
                                      ? cm->quant_params.u_ac_delta_q
                                      : cm->quant_params.v_ac_delta_q;
    else
      ctxt[plane].qindex_offset = 0;
    ctxt[plane].wiener_class_id = cm->mi_params.wiener_class_id[plane];
    ctxt[plane].wiener_class_id_stride =
        cm->mi_params.wiener_class_id_stride[plane];
    ctxt[plane].tskip_zero_flag = 0;

    if (!enc_mode) {
      TileInfo tile_info;
      const int ss_y = is_uv && cm->seq_params.subsampling_y;
      for (int tile_row = 0; tile_row < num_tile_rows; ++tile_row) {
        for (int tile_col = 0; tile_col < num_tile_cols; ++tile_col) {
          av2_tile_init(&tile_info, cm, tile_row, tile_col);
          AV2PixelRect tile_rect = av2_get_tile_rect(&tile_info, cm, is_uv);
          const int tile_h = tile_rect.bottom - tile_rect.top;

          int y0 = 0, lr_unit_row = 0;
          // Loop over tile height in steps of LR unit size.
          while (y0 < tile_h) {
            int remaining_h = tile_h - y0;
            int lru_height =
                (lr_unit_row ==
                 cm->rst_info[plane].vert_units_per_tile[tile_row] - 1)
                    ? remaining_h
                    : cm->rst_info[plane].restoration_unit_size;
            RestorationTileLimits limits;
            limits.v_start = tile_rect.top + y0;
            limits.v_end = tile_rect.top + y0 + lru_height;
            if (limits.v_start == tile_rect.top) {
              const int voffset = RESTORATION_UNIT_OFFSET >> ss_y;
              if (limits.v_end < tile_rect.bottom) limits.v_end -= voffset;
              lru_height = limits.v_end - limits.v_start;
            }

            RestorationTileLimits remaining_stripes = limits;
            int unit_row = 0;
            int unit_h = limits.v_end - limits.v_start;

            // Loop over LRU height in steps of stripe_height. Count the
            // total number of rows in steps of stripe height.
            while (unit_row < unit_h) {
              remaining_stripes.v_start = limits.v_start + unit_row;
              const int full_stripe_height =
                  RESTORATION_PROC_UNIT_SIZE >> ss_y;
              const int runit_offset = RESTORATION_UNIT_OFFSET >> ss_y;
              const int rel_tile_stripe =
                  (remaining_stripes.v_start - tile_rect.top + runit_offset) /
                  full_stripe_height;
              const int nominal_stripe_height =
                  full_stripe_height -
                  ((rel_tile_stripe == 0) ? runit_offset : 0);
              const int height =
                  AVMMIN(nominal_stripe_height,
                         remaining_stripes.v_end - remaining_stripes.v_start);
              num_rows_lr++;
              unit_row += height;
            }
            y0 += lru_height;
            ++lr_unit_row;
          }
        }
      }
    }
  }

  const int num_workers = nworkers;
  int i;
  static_assert(MAX_MB_PLANE == 3, "");

  if (enc_mode) {
    int capacity = lr_sync->geom_key_valid
                       ? lr_sync->job_template_count
                       : count_lr_jobs_upper(cm, num_planes);
    if (capacity <= 0) capacity = 1;
    for (int attempt = 0;; ++attempt) {
      if (num_workers > lr_sync->num_workers) {
        const int new_capacity =
            capacity > lr_sync->rows ? capacity : lr_sync->rows;
        const int old_workers = lr_sync->num_workers;
        av2_loop_restoration_dealloc(lr_sync,
                                     old_workers > 0 ? old_workers : num_workers);
        loop_restoration_alloc(lr_sync, cm, num_workers, new_capacity);
      } else if (capacity > lr_sync->rows) {
        if (!grow_lr_job_storage(lr_sync, capacity))
          avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                             "Failed to grow restoration job storage");
      }
      if (enqueue_lr_jobs_enc(lr_sync, lr_ctxt, cm, workers, num_workers))
        break;
      capacity = lr_sync->rows * 2 + 1;
      if (attempt > 2)
        avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                           "Restoration job queue capacity overflow");
    }
  } else {
    if (num_rows_lr != lr_sync->rows || num_workers > lr_sync->num_workers) {
      av2_loop_restoration_dealloc(lr_sync, num_workers);
      loop_restoration_alloc(lr_sync, cm, num_workers, num_rows_lr);
    }
    enqueue_lr_jobs(lr_sync, lr_ctxt, cm);
  }

  // Set up looprestoration thread data.
  LRWorkerData enc_lr_data[MAX_NUM_THREADS];
  const int use_shared_scratch =
      enc_mode && num_workers == lr_sync->num_workers;
  for (i = 0; i < num_workers; ++i) {
    AVxWorker *const worker = &workers[i];
    LRWorkerData *worker_data = &lr_sync->lrworkerdata[i];
    if (enc_mode) {
      // Encoder slots run by actual worker index: slot 0 is the caller and
      // takes the caller-owned stripe buffer when it is part of the active
      // set; auxiliary slots keep the private scratch buffers.
      uint16_t *scratch = use_shared_scratch
                              ? (i == 0
                                     ? lr_sync->lrworkerdata[num_workers - 1]
                                           .scratch_buf
                                     : lr_sync->lrworkerdata[i - 1].scratch_buf)
                              : lr_sync->lrworkerdata[i].scratch_buf;
      worker_data = &enc_lr_data[i];
      worker_data->lr_ctxt = (void *)lr_ctxt;
      worker_data->cm = cm;
      worker_data->scratch_buf = scratch;
    } else {
      worker_data->lr_ctxt = (void *)lr_ctxt;
      worker_data->cm = cm;
    }
    worker->hook = enc_mode ? loop_restoration_row_worker_enc
                            : loop_restoration_row_worker;
    worker->data1 = lr_sync;
    worker->data2 = worker_data;
  }

  if (enc_mode) {
    for (i = 1; i < num_workers; ++i) {
      winterface->launch(&workers[i]);
    }
    winterface->execute(&workers[0]);
  } else {
    // Start loopfiltering (decoder convention: execute last slot inline)
    for (i = 0; i < num_workers; ++i) {
      if (i == num_workers - 1) {
        winterface->execute(&workers[i]);
      } else {
        winterface->launch(&workers[i]);
      }
    }
  }

  // Wait till all rows are finished
  for (i = 0; i < num_workers; ++i) {
    winterface->sync(&workers[i]);
  }
  avm_free(luma_buf);
}

void av2_loop_restoration_filter_frame_mt(YV12_BUFFER_CONFIG *frame,
                                          AV2_COMMON *cm, int optimized_lr,
                                          AVxWorker *workers, int num_workers,
                                          AV2LrSync *lr_sync, void *lr_ctxt) {
  assert(!cm->features.all_lossless);

  const int num_planes = av2_num_planes(cm);

  AV2LrStruct *loop_rest_ctxt = (AV2LrStruct *)lr_ctxt;

  av2_loop_restoration_filter_frame_init(loop_rest_ctxt, frame, cm,
                                         optimized_lr, num_planes);

  foreach_rest_unit_in_planes_mt(loop_rest_ctxt, workers, num_workers, lr_sync,
                                 cm, 0);
  av2_loop_restoration_copy_planes(loop_rest_ctxt, cm, num_planes);
}

// Encoder-private entry point; the shared decoder path above is unchanged.
void av2_loop_restoration_filter_frame_mt_enc(
    YV12_BUFFER_CONFIG *frame, AV2_COMMON *cm, int optimized_lr,
    AVxWorker *workers, int num_workers, AV2LrSync *lr_sync, void *lr_ctxt) {
  assert(!cm->features.all_lossless);

  const int num_planes = av2_num_planes(cm);

  AV2LrStruct *loop_rest_ctxt = (AV2LrStruct *)lr_ctxt;

  av2_loop_restoration_filter_frame_init(loop_rest_ctxt, frame, cm,
                                         optimized_lr, num_planes);

  foreach_rest_unit_in_planes_mt(loop_rest_ctxt, workers, num_workers, lr_sync,
                                 cm, 1);
  av2_loop_restoration_copy_planes(loop_rest_ctxt, cm, num_planes);
}

// Initializes cdef_sync parameters.
static AVM_INLINE void reset_cdef_job_info(AV2CdefSync *cdef_sync) {
  cdef_sync->end_of_frame = 0;
  cdef_sync->fbr = 0;
  cdef_sync->fbc = 0;
}

// Launch all CDEF workers for row multithreading
static AVM_INLINE void launch_cdef_workers(AVxWorker *const workers,
                                           int num_workers) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 0; i < num_workers; ++i) {
    AVxWorker *const worker = &workers[i];
    if (i == num_workers - 1)
      winterface->execute(worker);
    else
      winterface->launch(worker);
  }
}

// Synchronize all CDEF workers for the completion of Cdef frame.
static AVM_INLINE void sync_cdef_workers(AVxWorker *const workers,
                                         AV2_COMMON *const cm,
                                         int num_workers) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  int had_error = 0;

  // Wait for completion of Cdef frame.
  for (int i = 0; i < num_workers; ++i) {
    AVxWorker *const worker = &workers[i];
    had_error |= !winterface->sync(worker);
  }
  if (had_error)
    avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                       "Failed to process cdef frame");
}

// Updates the row index of the next job to be processed.
// Also updates end_of_frame flag when the processing of all rows is complete.
static void update_cdef_row_next_job_info(AV2CdefSync *cdef_sync, int nvfb) {
  cdef_sync->fbr++;
  if (cdef_sync->fbr == nvfb) {
    cdef_sync->end_of_frame = 1;
  }
}

// Checks if a job is available. If job is available,
// populates next job information and returns 1, else returns 0.
static AVM_INLINE int get_cdef_row_next_job(AV2CdefSync *cdef_sync,
                                            int *cur_fbr, const int nvfb) {
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(cdef_sync->mutex_);
#endif  // CONFIG_MULTITHREAD
  int do_next_row = 0;
  // Populates information needed for current job and update the row
  // index of the next row to be processed.
  if (cdef_sync->end_of_frame == 0) {
    do_next_row = 1;
    *cur_fbr = cdef_sync->fbr;
    update_cdef_row_next_job_info(cdef_sync, nvfb);
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(cdef_sync->mutex_);
#endif  // CONFIG_MULTITHREAD
  return do_next_row;
}

// CDEF worker hook for row multi-threading
static int cdef_sb_row_worker_hook(void *arg1, void *arg2) {
  AV2CdefSync *const cdef_sync = (AV2CdefSync *)arg1;
  AV2CdefWorkerData *cdef_worker = (AV2CdefWorkerData *)arg2;
  const int nvfb =
      (cdef_worker->cm->mi_params.mi_rows + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
  int cur_fbr;
  while (get_cdef_row_next_job(cdef_sync, &cur_fbr, nvfb)) {
    av2_cdef_fb_row(cdef_worker->cm, cdef_worker->xd, cdef_worker->linebuf,
                    cdef_worker->colbuf, cdef_worker->srcbuf, cur_fbr,
                    cdef_worker->cdef_init_fb_row_fn, cdef_sync);
  }
  return 1;
}

// Assigns CDEF hook function and thread data to each worker.
static void prepare_cdef_frame_workers(AV2_COMMON *cm, MACROBLOCKD *xd,
                                       AV2CdefWorkerData *cdef_worker,
                                       AVxWorkerHook hook, AVxWorker *workers,
                                       AV2CdefSync *cdef_sync, int num_workers,
                                       cdef_init_fb_row_t cdef_init_fb_row_fn) {
  const int num_planes = av2_num_planes(cm);

  cdef_worker[0].srcbuf = cm->cdef_info.srcbuf;
  for (int plane = 0; plane < num_planes; plane++)
    cdef_worker[0].colbuf[plane] = cm->cdef_info.colbuf[plane];
  for (int i = 0; i < num_workers; ++i) {
    AVxWorker *worker = &workers[i];
    cdef_worker[i].cm = cm;
    cdef_worker[i].xd = xd;
    cdef_worker[i].cdef_init_fb_row_fn = cdef_init_fb_row_fn;
    for (int plane = 0; plane < num_planes; plane++)
      cdef_worker[i].linebuf[plane] = cm->cdef_info.linebuf[plane];

    worker->hook = hook;
    worker->data1 = cdef_sync;
    worker->data2 = &cdef_worker[i];
  }
}

void av2_cdef_init_fb_row_mt(AV2_COMMON *const cm, MACROBLOCKD *const xd,
                             CdefBlockInfo *const fb_info,
                             uint16_t **const linebuf, uint16_t *const src,
                             struct AV2CdefSyncData *const cdef_sync, int fbr) {
  const int num_planes = av2_num_planes(cm);
  const int nvfb = (cm->mi_params.mi_rows + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
  const int luma_stride =
      ALIGN_POWER_OF_TWO(cm->mi_params.mi_cols << MI_SIZE_LOG2, 4);

  // for the current filter block, it's top left corner mi structure (mi_tl)
  // is first accessed to check whether the top and left boundaries are
  // frame boundaries. Then bottom-left and top-right mi structures are
  // accessed to check whether the bottom and right boundaries
  // (respectively) are frame boundaries.
  //
  // Note that we can't just check the bottom-right mi structure - eg. if
  // we're at the right-hand edge of the frame but not the bottom, then
  // the bottom-right mi is NULL but the bottom-left is not.
  fb_info->frame_boundary[TOP] = (MI_SIZE_64X64 * fbr == 0) ? 1 : 0;
  if (fbr != nvfb - 1)
    fb_info->frame_boundary[BOTTOM] =
        (MI_SIZE_64X64 * (fbr + 1) == cm->mi_params.mi_rows) ? 1 : 0;
  else
    fb_info->frame_boundary[BOTTOM] = 1;

  fb_info->src = src;
  fb_info->damping = cm->cdef_info.cdef_damping;
  fb_info->coeff_shift = AVMMAX(cm->seq_params.bit_depth - 8, 0);
  av2_zero(fb_info->dir);
  av2_zero(fb_info->var);

  for (int plane = 0; plane < num_planes; plane++) {
    fb_info->right_halo[plane] = NULL;
    const int stride = luma_stride >> xd->plane[plane].subsampling_x;
    const int mi_high_l2 = MI_SIZE_LOG2 - xd->plane[plane].subsampling_y;
    const int top_offset = MI_SIZE_64X64 * (fbr + 1) << mi_high_l2;
    const int bot_offset = MI_SIZE_64X64 * (fbr + 1) << mi_high_l2;
    uint16_t *top_linebuf = &linebuf[plane][0];
    uint16_t *bot_linebuf = &linebuf[plane][nvfb * CDEF_VBORDER * stride];

    if (fbr != nvfb - 1)  // if (fbr != 0)  // top line buffer copy
      av2_cdef_copy_sb8_16(cm, &top_linebuf[(fbr + 1) * CDEF_VBORDER * stride],
                           stride, xd->plane[plane].dst.buf,
                           top_offset - CDEF_VBORDER, 0,
                           xd->plane[plane].dst.stride, CDEF_VBORDER, stride);
    if (fbr != nvfb - 1)  // bottom line buffer copy
      av2_cdef_copy_sb8_16(cm, &bot_linebuf[fbr * CDEF_VBORDER * stride],
                           stride, xd->plane[plane].dst.buf, bot_offset, 0,
                           xd->plane[plane].dst.stride, CDEF_VBORDER, stride);

    fb_info->top_linebuf[plane] = &linebuf[plane][fbr * CDEF_VBORDER * stride];
    fb_info->bot_linebuf[plane] =
        &linebuf[plane]
                [nvfb * CDEF_VBORDER * stride + (fbr * CDEF_VBORDER * stride)];
  }

  cdef_row_mt_sync_write(cdef_sync, fbr);
  cdef_row_mt_sync_read(cdef_sync, fbr);
}

// ---------------------------------------------------------------------------
// Rectangular CDEF scheduling with explicit halo prerequisites.
// ---------------------------------------------------------------------------
typedef struct CdefRectJob {
  int fbr;
  int fbc0;
  int fbc1;
  const uint16_t *left_halo[MAX_MB_PLANE];
  const uint16_t *right_halo[MAX_MB_PLANE];
  int left_rows[MAX_MB_PLANE];
} CdefRectJob;

typedef struct CdefRectPlan {
  CdefRectJob *jobs;
  int num_jobs;
  uint16_t *halo;
  size_t halo_elems;
  int nvfb;
  int nhfb;
  int next_job;
  unsigned generation;
} CdefRectPlan;

typedef struct CdefRectLane {
  AV2_COMMON *cm;
  MACROBLOCKD *xd;
  CdefRectPlan *plan;
  uint16_t *linebuf[MAX_MB_PLANE];
  uint16_t *colbuf[MAX_MB_PLANE];
  uint16_t *srcbuf;
  unsigned generation;
} CdefRectLane;

static INLINE void cdef_rect_plane_dims(const AV2_COMMON *const cm,
                                        const MACROBLOCKD *const xd,
                                        int fbr, int fbc, int plane, int nvfb,
                                        int nhfb, int *x0, int *y0,
                                        int *hsize, int *vsize, int *rend,
                                        int *lb_stride,
                                        int *plane_stride) {
  (void)nvfb;
  (void)nhfb;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int ss_x = xd->plane[plane].subsampling_x;
  const int ss_y = xd->plane[plane].subsampling_y;
  const int mi_wide_l2 = MI_SIZE_LOG2 - ss_x;
  const int mi_high_l2 = MI_SIZE_LOG2 - ss_y;
  const int mi_cols = mi_params->mi_cols;
  const int mi_rows = mi_params->mi_rows;
  const int nhb = AVMMIN(MI_SIZE_64X64, mi_cols - MI_SIZE_64X64 * fbc);
  const int nvb = AVMMIN(MI_SIZE_64X64, mi_rows - MI_SIZE_64X64 * fbr);
  const int luma_stride =
      ALIGN_POWER_OF_TWO(mi_cols << MI_SIZE_LOG2, 4);
  *x0 = (MI_SIZE_64X64 * fbc) << mi_wide_l2;
  *y0 = (MI_SIZE_64X64 * fbr) << mi_high_l2;
  *hsize = nhb << mi_wide_l2;
  *vsize = nvb << mi_high_l2;
  *rend = (fbr == (mi_rows + MI_SIZE_64X64 - 1) / MI_SIZE_64X64 - 1)
              ? *vsize
              : *vsize + CDEF_VBORDER;
  *lb_stride = luma_stride >> ss_x;
  *plane_stride = xd->plane[plane].dst.stride;
}

static void cdef_rect_plan_geometry(const AV2_COMMON *const cm,
                                    const MACROBLOCKD *const xd, int num_lanes,
                                    int *nvfb_ret, int *nhfb_ret,
                                    int *chunks_x_ret, int *block_cols_ret,
                                    int *num_jobs_ret, size_t *halo_elems_ret) {
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int nvfb =
      (mi_params->mi_rows + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
  const int nhfb =
      (mi_params->mi_cols + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
  const int num_planes = av2_num_planes(cm);
  int chunks_x = 1;
  if (num_lanes > 1 && nvfb > 0) {
    chunks_x = (2 * num_lanes + nvfb - 1) / nvfb;
    if (chunks_x < 1) chunks_x = 1;
    if (chunks_x > nhfb) chunks_x = nhfb;
  }
  const int block_cols =
      chunks_x > 0 ? (nhfb + chunks_x - 1) / chunks_x : 1;
  const int actual_chunks =
      block_cols > 0 ? (nhfb + block_cols - 1) / block_cols : 0;
  size_t halo_elems = 0;
  for (int fbr = 0; fbr < nvfb; ++fbr) {
    for (int cx = 0; cx < actual_chunks; ++cx) {
      const int fbc0 = cx * block_cols;
      const int fbc1 = AVMMIN(nhfb, fbc0 + block_cols);
      if (fbc0 >= nhfb) continue;
      for (int plane = 0; plane < num_planes; ++plane) {
        int x0, y0, hsize, vsize, rend, lb_stride, plane_stride;
        cdef_rect_plane_dims(cm, xd, fbr, fbc0, plane, nvfb, nhfb, &x0, &y0,
                             &hsize, &vsize, &rend, &lb_stride, &plane_stride);
        if (fbc0 > 0)
          halo_elems += (size_t)(rend + CDEF_VBORDER) * CDEF_HBORDER;
        if (fbc1 < nhfb) halo_elems += (size_t)vsize * CDEF_HBORDER;
      }
    }
  }
  if (nvfb_ret) *nvfb_ret = nvfb;
  if (nhfb_ret) *nhfb_ret = nhfb;
  if (chunks_x_ret) *chunks_x_ret = chunks_x;
  if (block_cols_ret) *block_cols_ret = block_cols;
  if (num_jobs_ret) *num_jobs_ret = nvfb * actual_chunks;
  if (halo_elems_ret) *halo_elems_ret = halo_elems;
}

static void cdef_rect_prefill_linebuf(AV2_COMMON *const cm,
                                      const MACROBLOCKD *const xd,
                                      uint16_t *linebuf[MAX_MB_PLANE]) {
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int nvfb =
      (mi_params->mi_rows + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
  const int luma_stride =
      ALIGN_POWER_OF_TWO(mi_params->mi_cols << MI_SIZE_LOG2, 4);
  const int num_planes = av2_num_planes(cm);
  for (int plane = 0; plane < num_planes; ++plane) {
    const int ss_x = xd->plane[plane].subsampling_x;
    const int ss_y = xd->plane[plane].subsampling_y;
    const int mi_high_l2 = MI_SIZE_LOG2 - ss_y;
    const int stride = luma_stride >> ss_x;
    uint16_t *const top_linebuf = &linebuf[plane][0];
    uint16_t *const bot_linebuf = &linebuf[plane][nvfb * CDEF_VBORDER * stride];
    for (int s = 1; s < nvfb; ++s) {
      const int src_row =
          ((MI_SIZE_64X64 * s) << mi_high_l2) - CDEF_VBORDER;
      av2_cdef_copy_sb8_16(cm,
                           &top_linebuf[s * CDEF_VBORDER * stride], stride,
                           xd->plane[plane].dst.buf, src_row, 0,
                           xd->plane[plane].dst.stride, CDEF_VBORDER, stride);
    }
    for (int fbr = 0; fbr < nvfb - 1; ++fbr) {
      const int src_row = (MI_SIZE_64X64 * (fbr + 1)) << mi_high_l2;
      av2_cdef_copy_sb8_16(cm,
                           &bot_linebuf[fbr * CDEF_VBORDER * stride], stride,
                           xd->plane[plane].dst.buf, src_row, 0,
                           xd->plane[plane].dst.stride, CDEF_VBORDER, stride);
    }
  }
}

static void cdef_rect_plan_populate(AV2_COMMON *const cm,
                                    const MACROBLOCKD *const xd,
                                    uint16_t *linebuf[MAX_MB_PLANE],
                                    CdefRectPlan *const plan, int chunks_x,
                                    int block_cols) {
  (void)chunks_x;
  const int nvfb = plan->nvfb;
  const int nhfb = plan->nhfb;
  const int num_planes = av2_num_planes(cm);
  const int actual_chunks =
      block_cols > 0 ? (nhfb + block_cols - 1) / block_cols : 0;
  cdef_rect_prefill_linebuf(cm, xd, linebuf);
  size_t hpos = 0;
  int job_idx = 0;
  for (int fbr = 0; fbr < nvfb; ++fbr) {
    for (int cx = 0; cx < actual_chunks; ++cx) {
      const int fbc0 = cx * block_cols;
      const int fbc1 = AVMMIN(nhfb, fbc0 + block_cols);
      if (fbc0 >= nhfb) continue;
      CdefRectJob *const job = &plan->jobs[job_idx++];
      job->fbr = fbr;
      job->fbc0 = fbc0;
      job->fbc1 = fbc1;
      for (int plane = 0; plane < num_planes; ++plane) {
        job->left_halo[plane] = NULL;
        job->right_halo[plane] = NULL;
        job->left_rows[plane] = 0;
        int x0, y0, hsize, vsize, rend, lb_stride, plane_stride;
        cdef_rect_plane_dims(cm, xd, fbr, fbc0, plane, nvfb, nhfb, &x0, &y0,
                             &hsize, &vsize, &rend, &lb_stride, &plane_stride);
        const int ss_x = xd->plane[plane].subsampling_x;
        const int mi_wide_l2 = MI_SIZE_LOG2 - ss_x;
        const uint16_t *const plane_buf = xd->plane[plane].dst.buf;
        if (fbc0 > 0) {
          const int rows = rend + CDEF_VBORDER;
          const int x_start = x0 - CDEF_HBORDER;
          uint16_t *const dst = plan->halo + hpos;
          job->left_halo[plane] = dst;
          job->left_rows[plane] = rows;
          for (int r = 0; r < rows; ++r) {
            const uint16_t *src_row = NULL;
            if (r < CDEF_VBORDER) {
              if (fbr > 0) {
                const int row = y0 - CDEF_VBORDER + r;
                src_row = plane_buf + (size_t)row * plane_stride + x_start;
              }
            } else if (r < CDEF_VBORDER + vsize) {
              const int row = y0 + (r - CDEF_VBORDER);
              src_row = plane_buf + (size_t)row * plane_stride + x_start;
            } else if (fbr < nvfb - 1) {
              const int row = y0 + vsize + (r - CDEF_VBORDER - vsize);
              src_row = plane_buf + (size_t)row * plane_stride + x_start;
            }
            if (src_row != NULL) {
              memcpy(dst + (size_t)r * CDEF_HBORDER, src_row,
                     CDEF_HBORDER * sizeof(uint16_t));
            } else {
              for (int c = 0; c < CDEF_HBORDER; ++c)
                dst[(size_t)r * CDEF_HBORDER + c] = CDEF_VERY_LARGE;
            }
          }
          hpos += (size_t)rows * CDEF_HBORDER;
        }
        if (fbc1 < nhfb) {
          const int x_right = (MI_SIZE_64X64 * fbc1) << mi_wide_l2;
          uint16_t *const dst = plan->halo + hpos;
          job->right_halo[plane] = dst;
          for (int r = 0; r < vsize; ++r) {
            const int row = y0 + r;
            memcpy(dst + (size_t)r * CDEF_HBORDER,
                   plane_buf + (size_t)row * plane_stride + x_right,
                   CDEF_HBORDER * sizeof(uint16_t));
          }
          hpos += (size_t)vsize * CDEF_HBORDER;
        }
      }
    }
  }
  plan->halo_elems = hpos;
}

static void cdef_rect_process_job(CdefRectLane *const lane,
                                  const CdefRectJob *const job) {
  AV2_COMMON *const cm = lane->cm;
  MACROBLOCKD *const xd = lane->xd;
  const int num_planes = av2_num_planes(cm);
  const int nvfb = lane->plan->nvfb;
  const int nhfb = lane->plan->nhfb;
  const int luma_stride =
      ALIGN_POWER_OF_TWO(cm->mi_params.mi_cols << MI_SIZE_LOG2, 4);
  CdefBlockInfo fb_info;
  memset(&fb_info, 0, sizeof(fb_info));
  fb_info.frame_boundary[TOP] = (MI_SIZE_64X64 * job->fbr == 0) ? 1 : 0;
  if (job->fbr != nvfb - 1)
    fb_info.frame_boundary[BOTTOM] =
        (MI_SIZE_64X64 * (job->fbr + 1) == cm->mi_params.mi_rows) ? 1 : 0;
  else
    fb_info.frame_boundary[BOTTOM] = 1;
  fb_info.src = lane->srcbuf;
  fb_info.damping = cm->cdef_info.cdef_damping;
  fb_info.coeff_shift = AVMMAX(cm->seq_params.bit_depth - 8, 0);
  av2_zero(fb_info.dir);
  av2_zero(fb_info.var);
  for (int plane = 0; plane < num_planes; ++plane) {
    const int stride = luma_stride >> xd->plane[plane].subsampling_x;
    fb_info.top_linebuf[plane] =
        &lane->linebuf[plane][job->fbr * CDEF_VBORDER * stride];
    fb_info.bot_linebuf[plane] =
        &lane->linebuf[plane][(nvfb + job->fbr) * CDEF_VBORDER * stride];
    int x0, y0, hsize, vsize, rend, lb_stride, plane_stride;
    cdef_rect_plane_dims(cm, xd, job->fbr, job->fbc0, plane, nvfb, nhfb, &x0,
                         &y0, &hsize, &vsize, &rend, &lb_stride, &plane_stride);
    (void)x0;
    (void)y0;
    (void)hsize;
    (void)lb_stride;
    (void)plane_stride;
    const size_t rows_need =
        (size_t)(rend + CDEF_VBORDER) * CDEF_HBORDER;
    if (job->fbc0 > 0 && job->left_halo[plane] != NULL) {
      memcpy(lane->colbuf[plane], job->left_halo[plane],
             (size_t)job->left_rows[plane] * CDEF_HBORDER *
                 sizeof(uint16_t));
    } else {
      memset(lane->colbuf[plane], 0, rows_need * sizeof(uint16_t));
    }
  }
  int cdef_left[MAX_MB_PLANE] = { 1, 1, 1 };
  av2_cdef_filter_col_range(cm, xd, &fb_info, lane->colbuf, cdef_left,
                            job->fbr, job->fbc0, job->fbc1, job->right_halo);
}

static int cdef_rect_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  CdefRectLane *const lane = (CdefRectLane *)arg1;
  CdefRectPlan *const plan = lane->plan;
  if (lane->generation != 0 && plan->generation != lane->generation)
    return 0;
  for (;;) {
    const int job_idx =
        __atomic_fetch_add(&plan->next_job, 1, __ATOMIC_RELAXED);
    if (job_idx >= plan->num_jobs) break;
    cdef_rect_process_job(lane, &plan->jobs[job_idx]);
  }
  return 1;
}

void av2_cdef_frame_mt(AV2_COMMON *const cm, MACROBLOCKD *const xd,
                       AV2CdefWorkerData *const cdef_worker,
                       AVxWorker *const workers, AV2CdefSync *const cdef_sync,
                       int num_workers,
                       cdef_init_fb_row_t cdef_init_fb_row_fn) {
  YV12_BUFFER_CONFIG *frame = &cm->cur_frame->buf;
  const int num_planes = av2_num_planes(cm);

  av2_setup_dst_planes(xd->plane, frame, 0, 0, 0, num_planes, NULL);
  if (cdef_init_fb_row_fn == av2_cdef_init_fb_row_mt && num_workers > 1 &&
      cdef_worker != NULL && workers != NULL) {
    int nvfb, nhfb, chunks_x, block_cols, num_jobs;
    size_t halo_elems;
    cdef_rect_plan_geometry(cm, xd, num_workers, &nvfb, &nhfb, &chunks_x,
                            &block_cols, &num_jobs, &halo_elems);
    if (num_jobs <= 0) return;
    CdefRectPlan plan;
    memset(&plan, 0, sizeof(plan));
    plan.nvfb = nvfb;
    plan.nhfb = nhfb;
    plan.num_jobs = num_jobs;
    plan.next_job = 0;
    CHECK_MEM_ERROR(cm, plan.jobs,
                    avm_malloc((size_t)num_jobs * sizeof(*plan.jobs)));
    CHECK_MEM_ERROR(cm, plan.halo,
                    avm_malloc((halo_elems > 0 ? halo_elems : 1) *
                               sizeof(*plan.halo)));
    cdef_rect_plan_populate(cm, xd, cm->cdef_info.linebuf, &plan, chunks_x,
                            block_cols);
    cdef_worker[0].srcbuf = cm->cdef_info.srcbuf;
    for (int plane = 0; plane < num_planes; ++plane)
      cdef_worker[0].colbuf[plane] = cm->cdef_info.colbuf[plane];
    int lanes = AVMMIN(num_workers, num_jobs);
    if (lanes > MAX_NUM_THREADS) lanes = MAX_NUM_THREADS;
    CdefRectLane lane_data[MAX_NUM_THREADS];
    memset(lane_data, 0, sizeof(lane_data));
    for (int t = 0; t < lanes; ++t) {
      CdefRectLane *const lane = &lane_data[t];
      lane->cm = cm;
      lane->xd = xd;
      lane->plan = &plan;
      lane->srcbuf = cdef_worker[t].srcbuf;
      for (int plane = 0; plane < num_planes; ++plane) {
        lane->linebuf[plane] = cm->cdef_info.linebuf[plane];
        lane->colbuf[plane] = cdef_worker[t].colbuf[plane];
      }
    }
    const AVxWorkerInterface *const winterface = avm_get_worker_interface();
    for (int i = 0; i < lanes - 1; ++i) {
      AVxWorker *const worker = &workers[i];
      worker->hook = cdef_rect_worker_hook;
      worker->data1 = &lane_data[i];
      worker->data2 = NULL;
      winterface->launch(worker);
    }
    cdef_rect_worker_hook(&lane_data[lanes - 1], NULL);
    int had_error = 0;
    for (int i = 0; i < lanes - 1; ++i) {
      had_error |= !winterface->sync(&workers[i]);
    }
    avm_free(plan.halo);
    avm_free(plan.jobs);
    if (had_error)
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "Failed to process cdef frame");
    return;
  }

  reset_cdef_job_info(cdef_sync);
  prepare_cdef_frame_workers(cm, xd, cdef_worker, cdef_sb_row_worker_hook,
                             workers, cdef_sync, num_workers,
                             cdef_init_fb_row_fn);
  launch_cdef_workers(workers, num_workers);
  sync_cdef_workers(workers, cm, num_workers);
}

// Persistent encoder CDEF application workspace. Holds the line, column and
// source buffers plus the job/halo plan storage at high-water capacity across
// frames; geometry changes grow only the missing capacity between calls and
// synchronization objects are retained and reset per generation.
typedef struct CdefApplyWorkspace {
  int mi_rows;
  int mi_cols;
  int num_planes;
  int subsampling_x;
  int subsampling_y;
  int bit_depth;
  int nvfb;
  int nhfb;
  int max_lanes;
  uint16_t *linebuf[MAX_MB_PLANE];
  size_t linebuf_cap[MAX_MB_PLANE];
  uint16_t *colbuf[MAX_MB_PLANE];
  size_t colbuf_cap[MAX_MB_PLANE];
  size_t colbuf_lane_elems[MAX_MB_PLANE];
  uint16_t *srcbuf;
  size_t srcbuf_cap;
  size_t srcbuf_lane_elems;
  CdefRectJob *jobs;
  int jobs_cap;
  uint16_t *halo;
  size_t halo_cap;
  int next_job;
  unsigned generation;
#if CONFIG_MULTITHREAD
  pthread_mutex_t wait_mutex;
  pthread_cond_t wait_cond;
  int sync_init;
#endif
} CdefApplyWorkspace;

static void cdef_apply_workspace_free(void *ptr) {
  CdefApplyWorkspace *const ws = (CdefApplyWorkspace *)ptr;
  if (ws == NULL) return;
#if CONFIG_MULTITHREAD
  if (ws->sync_init) {
    pthread_mutex_destroy(&ws->wait_mutex);
    pthread_cond_destroy(&ws->wait_cond);
  }
#endif
  for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
    avm_free(ws->linebuf[plane]);
    avm_free(ws->colbuf[plane]);
  }
  avm_free(ws->srcbuf);
  avm_free(ws->jobs);
  avm_free(ws->halo);
  avm_free(ws);
}

// Encoder-private CDEF application on the shared LFMT worker pool using
// independent rectangular jobs and retained scratch buffers.
void av2_cdef_frame_apply_mt_enc(AV2_COMMON *const cm, MACROBLOCKD *const xd,
                                 AVxWorker *const workers, int num_threads,
                                 AV2CdefSync *const cdef_sync) {
#if CONFIG_MULTITHREAD
  const int num_planes = av2_num_planes(cm);
  const int nvfb =
      (cm->mi_params.mi_rows + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
  av2_setup_dst_planes(xd->plane, &cm->cur_frame->buf, 0, 0, 0, num_planes,
                       NULL);
  if (num_threads <= 1 || workers == NULL || nvfb <= 0) {
    av2_cdef_frame(&cm->cur_frame->buf, cm, xd, av2_cdef_init_fb_row);
    return;
  }
  if (num_threads > MAX_NUM_THREADS) num_threads = MAX_NUM_THREADS;
  CdefApplyWorkspace *ws =
      cdef_sync != NULL ? (CdefApplyWorkspace *)cdef_sync->apply_workspace
                        : NULL;
  if (ws == NULL) {
    ws = (CdefApplyWorkspace *)avm_calloc(1, sizeof(*ws));
    if (ws == NULL) {
      av2_cdef_frame(&cm->cur_frame->buf, cm, xd, av2_cdef_init_fb_row);
      return;
    }
    if (cdef_sync != NULL) cdef_sync->apply_workspace = ws;
  }
  if (!ws->sync_init) {
    pthread_mutex_init(&ws->wait_mutex, NULL);
    pthread_cond_init(&ws->wait_cond, NULL);
    ws->sync_init = 1;
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&ws->wait_mutex);
#endif
  ws->generation++;
  const unsigned generation = ws->generation;
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&ws->wait_mutex);
#endif
  ws->mi_rows = cm->mi_params.mi_rows;
  ws->mi_cols = cm->mi_params.mi_cols;
  ws->num_planes = num_planes;
  ws->subsampling_x = cm->seq_params.subsampling_x;
  ws->subsampling_y = cm->seq_params.subsampling_y;
  ws->bit_depth = cm->seq_params.bit_depth;
  const int luma_stride =
      ALIGN_POWER_OF_TWO(cm->mi_params.mi_cols << MI_SIZE_LOG2, 4);
  for (int plane = 0; plane < num_planes; ++plane) {
    const int shift =
        plane == AVM_PLANE_Y ? 0 : cm->seq_params.subsampling_x;
    const size_t stride = (size_t)(luma_stride >> shift);
    const size_t linebuf_elems =
        (size_t)nvfb * (CDEF_VBORDER << 1) * stride;
    if (linebuf_elems > ws->linebuf_cap[plane]) {
      avm_free(ws->linebuf[plane]);
      ws->linebuf[plane] = (uint16_t *)avm_malloc(linebuf_elems *
                                                 sizeof(*ws->linebuf[plane]));
      if (ws->linebuf[plane] == NULL) {
        ws->linebuf_cap[plane] = 0;
        av2_cdef_frame(&cm->cur_frame->buf, cm, xd, av2_cdef_init_fb_row);
        return;
      }
      ws->linebuf_cap[plane] = linebuf_elems;
    }
    const int ss_y = plane == AVM_PLANE_Y ? 0 : cm->seq_params.subsampling_y;
    ws->colbuf_lane_elems[plane] =
        ((size_t)(CDEF_BLOCKSIZE >> ss_y) + 2 * CDEF_VBORDER) * CDEF_HBORDER;
    const size_t colbuf_elems =
        (size_t)num_threads * ws->colbuf_lane_elems[plane];
    if (colbuf_elems > ws->colbuf_cap[plane]) {
      avm_free(ws->colbuf[plane]);
      ws->colbuf[plane] = (uint16_t *)avm_memalign(
          16, colbuf_elems * sizeof(*ws->colbuf[plane]));
      if (ws->colbuf[plane] == NULL) {
        ws->colbuf_cap[plane] = 0;
        av2_cdef_frame(&cm->cur_frame->buf, cm, xd, av2_cdef_init_fb_row);
        return;
      }
      ws->colbuf_cap[plane] = colbuf_elems;
    }
  }
  ws->srcbuf_lane_elems = ((size_t)CDEF_INBUF_SIZE + 7) & ~(size_t)7;
  const size_t srcbuf_elems = (size_t)num_threads * ws->srcbuf_lane_elems;
  if (srcbuf_elems > ws->srcbuf_cap) {
    avm_free(ws->srcbuf);
    ws->srcbuf = (uint16_t *)avm_memalign(
        16, srcbuf_elems * sizeof(*ws->srcbuf));
    if (ws->srcbuf == NULL) {
      ws->srcbuf_cap = 0;
      av2_cdef_frame(&cm->cur_frame->buf, cm, xd, av2_cdef_init_fb_row);
      return;
    }
    ws->srcbuf_cap = srcbuf_elems;
  }
  ws->max_lanes = num_threads;
  int nhfb, chunks_x, block_cols, num_jobs;
  size_t halo_elems;
  cdef_rect_plan_geometry(cm, xd, num_threads, &ws->nvfb, &nhfb, &chunks_x,
                          &block_cols, &num_jobs, &halo_elems);
  ws->nhfb = nhfb;
  if (num_jobs <= 0) {
    av2_cdef_frame(&cm->cur_frame->buf, cm, xd, av2_cdef_init_fb_row);
    return;
  }
  if (num_jobs > ws->jobs_cap) {
    avm_free(ws->jobs);
    ws->jobs = (CdefRectJob *)avm_malloc((size_t)num_jobs * sizeof(*ws->jobs));
    if (ws->jobs == NULL) {
      ws->jobs_cap = 0;
      av2_cdef_frame(&cm->cur_frame->buf, cm, xd, av2_cdef_init_fb_row);
      return;
    }
    ws->jobs_cap = num_jobs;
  }
  if (halo_elems > ws->halo_cap) {
    avm_free(ws->halo);
    ws->halo = (uint16_t *)avm_malloc(
        (halo_elems > 0 ? halo_elems : 1) * sizeof(*ws->halo));
    if (ws->halo == NULL) {
      ws->halo_cap = 0;
      av2_cdef_frame(&cm->cur_frame->buf, cm, xd, av2_cdef_init_fb_row);
      return;
    }
    ws->halo_cap = halo_elems;
  }
  CdefRectPlan plan;
  memset(&plan, 0, sizeof(plan));
  plan.nvfb = ws->nvfb;
  plan.nhfb = nhfb;
  plan.num_jobs = num_jobs;
  plan.jobs = ws->jobs;
  plan.halo = ws->halo;
  plan.next_job = 0;
  plan.generation = generation;
  cdef_rect_plan_populate(cm, xd, ws->linebuf, &plan, chunks_x, block_cols);
  int lanes = AVMMIN(num_threads, num_jobs);
  if (lanes > MAX_NUM_THREADS) lanes = MAX_NUM_THREADS;
  CdefRectLane lane_data[MAX_NUM_THREADS];
  memset(lane_data, 0, sizeof(lane_data));
  for (int t = 0; t < lanes; ++t) {
    CdefRectLane *const lane = &lane_data[t];
    lane->cm = cm;
    lane->xd = xd;
    lane->plan = &plan;
    lane->generation = generation;
    lane->srcbuf = ws->srcbuf + (size_t)t * ws->srcbuf_lane_elems;
    for (int plane = 0; plane < num_planes; ++plane) {
      lane->linebuf[plane] = ws->linebuf[plane];
      lane->colbuf[plane] =
          ws->colbuf[plane] + (size_t)t * ws->colbuf_lane_elems[plane];
    }
  }
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 0; i < lanes - 1; ++i) {
    AVxWorker *const worker = &workers[i];
    worker->hook = cdef_rect_worker_hook;
    worker->data1 = &lane_data[i + 1];
    worker->data2 = NULL;
    if (avm_worker_runtime_is_default())
      avm_worker_launch_lfmt(worker);
    else
      winterface->launch(worker);
  }
  avm_worker_lfmt_team_end();
  cdef_rect_worker_hook(&lane_data[0], NULL);
  int had_error = 0;
  for (int i = 0; i < lanes - 1; ++i) {
    had_error |= !winterface->sync(&workers[i]);
  }
  if (had_error)
    avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                       "Failed to process cdef frame");
#else
  (void)workers;
  (void)num_threads;
  (void)cdef_sync;
  av2_cdef_frame(&cm->cur_frame->buf, cm, xd, av2_cdef_init_fb_row);
#endif  // CONFIG_MULTITHREAD
}
