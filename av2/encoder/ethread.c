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

#include "config/avm_dsp_rtcd.h"
#include "config/avm_scale_rtcd.h"

#include "avm_dsp/psnr.h"
#include "av2/common/av2_loopfilter.h"
#include "av2/common/thread_common.h"
#include "av2/common/tip.h"
#include "av2/common/warped_motion.h"

#include "av2/encoder/encodeframe.h"
#include "av2/encoder/encodeframe_utils.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/encoder_alloc.h"
#include "av2/encoder/ethread.h"
#include "av2/encoder/firstpass.h"
#include "av2/encoder/global_motion.h"
#include "av2/encoder/global_motion_facade.h"
#include "av2/encoder/lfmt.h"
#include "av2/encoder/rd.h"
#include "av2/encoder/rdopt.h"
#include "avm_dsp/avm_dsp_common.h"
#include "av2/encoder/tpl_model.h"

#include <errno.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#if defined(__APPLE__) && defined(__has_include)
#if __has_include(<os/os_sync_wait_on_address.h>)
#include <os/os_sync_wait_on_address.h>
#define ROW_MT_HAS_OS_SYNC_WAIT 1
#endif
#endif

// Hot mutable coding-hook state lives in private 128-byte-padded side records.
// The public EncWorkerData array stays contiguous at the front of one
// 128-byte-aligned allocation, with side records placed after it.
typedef struct {
  struct avm_internal_error_info error_info;
  int start;
} EncWorkerSideState;

#define ENC_WORKER_SIDE_ALIGN 128u
#define ENC_WORKER_SIDE_STRIDE 640u
_Static_assert(sizeof(EncWorkerSideState) <= (size_t)ENC_WORKER_SIDE_STRIDE,
               "EncWorkerSideState must fit in its padded slot");

static AVM_INLINE EncWorkerSideState *enc_worker_side_state(
    MultiThreadInfo *const mt_info, int index) {
  const size_t public_bytes =
      (size_t)mt_info->num_workers * sizeof(EncWorkerData);
  const size_t side_offset =
      (public_bytes + ENC_WORKER_SIDE_ALIGN - 1) &
      ~(size_t)(ENC_WORKER_SIDE_ALIGN - 1);
  return (EncWorkerSideState *)((char *)mt_info->tile_thr_data + side_offset) +
         index;
}

static AVM_INLINE void accumulate_rd_opt(ThreadData *td, ThreadData *td_t) {
  for (int i = 0; i < REFERENCE_MODES; i++)
    td->rd_counts.comp_pred_diff[i] += td_t->rd_counts.comp_pred_diff[i];

  td->rd_counts.compound_ref_used_flag |=
      td_t->rd_counts.compound_ref_used_flag;
  td->rd_counts.skip_mode_used_flag |= td_t->rd_counts.skip_mode_used_flag;

  for (int i = 0; i < TX_SIZES_ALL; i++) {
    for (int j = 0; j < PRIMARY_TX_TYPES; j++)
      td->rd_counts.tx_type_used[i][j] += td_t->rd_counts.tx_type_used[i][j];
  }

  for (int i = 0; i < 2; i++) {
    td->rd_counts.warped_used[i] += td_t->rd_counts.warped_used[i];
    td->rd_counts.seg_tmp_pred_cost[i] += td_t->rd_counts.seg_tmp_pred_cost[i];
  }
  td->rd_counts.bawp_eligible_area += td_t->rd_counts.bawp_eligible_area;
  td->rd_counts.bawp_used_area += td_t->rd_counts.bawp_used_area;
}

void av2_row_mt_sync_read_dummy(AV2EncRowMultiThreadSync *row_mt_sync, int r,
                                int c) {
  (void)row_mt_sync;
  (void)r;
  (void)c;
  return;
}

void av2_row_mt_sync_write_dummy(AV2EncRowMultiThreadSync *row_mt_sync, int r,
                                 int c, int cols) {
  (void)row_mt_sync;
  (void)r;
  (void)c;
  (void)cols;
  return;
}

// Row progress counters are written by one row's workers while the next row's
// workers poll them; give each row isolated 128-byte slots to avoid false
// sharing. Line 0 holds the published completed-column counter. Line 1 holds
// the row consumer's cached safe-through frontier, which is private to the
// consumer and must not invalidate the producer's progress line. Line 2 holds
// the wait registration (word 0: threshold, word 1: fallback waiters) written
// by waiting consumers, away from the producer's progress stores.
#define ROW_MT_SYNC_STRIDE_BYTES 128
#define ROW_MT_SYNC_STRIDE_INTS \
  (ROW_MT_SYNC_STRIDE_BYTES / (int)sizeof(int))
#define ROW_MT_SYNC_LINES_PER_ROW 3
#define ROW_MT_SYNC_ROW_INTS \
  (ROW_MT_SYNC_LINES_PER_ROW * ROW_MT_SYNC_STRIDE_INTS)

// Mutexes and condition variables used by adjacent rows are contended by
// different workers. Give each row's object its own cache-line slot instead of
// packing opaque pthread objects back-to-back. 128 bytes is the measured line
// size on Apple arm64 (hw.cachelinesize); 64 elsewhere.
#if defined(__APPLE__) && defined(__aarch64__)
#define ROW_MT_SYNC_OBJ_STRIDE_BYTES 128
#else
#define ROW_MT_SYNC_OBJ_STRIDE_BYTES 64
#endif

#if CONFIG_MULTITHREAD
static AVM_INLINE pthread_mutex_t *row_mt_sync_mutex(
    AV2EncRowMultiThreadSync *row_mt_sync, int row) {
  if (row_mt_sync->emergency_mutex_ != NULL)
    return row_mt_sync->emergency_mutex_;
  return (pthread_mutex_t *)((char *)row_mt_sync->mutex_ +
                             (size_t)row * ROW_MT_SYNC_OBJ_STRIDE_BYTES);
}

static AVM_INLINE pthread_cond_t *row_mt_sync_cond(
    AV2EncRowMultiThreadSync *row_mt_sync, int row) {
  if (row_mt_sync->emergency_cond_ != NULL)
    return row_mt_sync->emergency_cond_;
  return (pthread_cond_t *)((char *)row_mt_sync->cond_ +
                            (size_t)row * ROW_MT_SYNC_OBJ_STRIDE_BYTES);
}
#endif

static AVM_INLINE int *row_mt_sync_finished_cols(
    AV2EncRowMultiThreadSync *row_mt_sync, int row) {
  return &row_mt_sync->num_finished_cols[row * ROW_MT_SYNC_ROW_INTS];
}

static AVM_INLINE int *row_mt_sync_cached_safe_cols(
    AV2EncRowMultiThreadSync *row_mt_sync, int row) {
  return row_mt_sync_finished_cols(row_mt_sync, row) +
         ROW_MT_SYNC_STRIDE_INTS;
}

static AVM_INLINE int *row_mt_sync_wait_threshold(
    AV2EncRowMultiThreadSync *row_mt_sync, int row) {
  return row_mt_sync_finished_cols(row_mt_sync, row) +
         2 * ROW_MT_SYNC_STRIDE_INTS;
}

static AVM_INLINE int *row_mt_sync_fallback_waiters(
    AV2EncRowMultiThreadSync *row_mt_sync, int row) {
  return row_mt_sync_wait_threshold(row_mt_sync, row) + 1;
}

// One extra cache line after the row slabs publishes the selected wait
// backend for this allocation: 0 = OS address wait, 1 = permanent fallback
// latched after EINVAL/ENOSYS. Writers read it to skip unused address wakes.
static AVM_INLINE int *row_mt_sync_backend_state(
    AV2EncRowMultiThreadSync *row_mt_sync) {
  return &row_mt_sync->num_finished_cols[(size_t)row_mt_sync->rows *
                                         ROW_MT_SYNC_ROW_INTS];
}

#if CONFIG_MULTITHREAD
static AVM_INLINE void row_mt_sync_wake_cond(
    AV2EncRowMultiThreadSync *row_mt_sync, int row, int broadcast) {
  pthread_mutex_t *const mutex = row_mt_sync_mutex(row_mt_sync, row);
  pthread_cond_t *const cond = row_mt_sync_cond(row_mt_sync, row);
  pthread_mutex_lock(mutex);
  // Dedicated per-row conditions have one live reader and can use a signal.
  // The shared emergency condition and cancellation fanout need a broadcast.
  if (broadcast || row_mt_sync->emergency_cond_ != NULL)
    pthread_cond_broadcast(cond);
  else
    pthread_cond_signal(cond);
  pthread_mutex_unlock(mutex);
}
#endif

#if defined(__APPLE__)
typedef struct RowMtQosState {
  int active;
  int promoted;
  int ineligible;
  qos_class_t saved_class;
  int saved_relqos;
} RowMtQosState;

static _Thread_local RowMtQosState row_mt_qos;

static AVM_INLINE void row_mt_qos_begin_row(void) {
  row_mt_qos.active = 1;
  row_mt_qos.promoted = 0;
  row_mt_qos.ineligible = 0;
}

static AVM_INLINE void row_mt_qos_finish_row(void) {
  if (row_mt_qos.promoted) {
    (void)pthread_set_qos_class_self_np(row_mt_qos.saved_class,
                                        row_mt_qos.saved_relqos);
    row_mt_qos.promoted = 0;
  }
  row_mt_qos.ineligible = 0;
  row_mt_qos.active = 0;
}

// When row r is still behind the threshold registered by row r+1 and at least
// one further successor row is queued behind it, temporarily promote the
// producer thread off an efficiency core. The previous class is restored when
// the row exits or aborts. Already-interactive/unspecified classes are cached
// in row-local TLS so blocked publications avoid repeating the class query;
// transient failures are retried on the next eligible publication.
static AVM_INLINE void row_mt_qos_promote_if_blocked(
    AV2EncRowMultiThreadSync *row_mt_sync, int r) {
  if (!row_mt_qos.active || row_mt_qos.promoted || row_mt_qos.ineligible)
    return;
  const int rows = row_mt_sync->rows;
  int blocked_successors = 0;
  for (int row = r; row < rows; ++row) {
    const int threshold = __atomic_load_n(
        row_mt_sync_wait_threshold(row_mt_sync, row), __ATOMIC_ACQUIRE);
    if (threshold == 0) break;
    const int finished = __atomic_load_n(
        row_mt_sync_finished_cols(row_mt_sync, row), __ATOMIC_RELAXED);
    if (finished >= threshold) break;
    if (++blocked_successors >= 2) break;
  }
  if (blocked_successors < 2) return;
  qos_class_t saved_class;
  int saved_relqos;
  if (pthread_get_qos_class_np(pthread_self(), &saved_class, &saved_relqos) !=
      0)
    return;
  if (saved_class == QOS_CLASS_UNSPECIFIED ||
      (unsigned)saved_class >= (unsigned)QOS_CLASS_USER_INTERACTIVE) {
    row_mt_qos.ineligible = 1;
    return;
  }
  if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0) {
    row_mt_qos.saved_class = saved_class;
    row_mt_qos.saved_relqos = saved_relqos;
    row_mt_qos.promoted = 1;
  }
}
#else
static AVM_INLINE void row_mt_qos_begin_row(void) {}
static AVM_INLINE void row_mt_qos_finish_row(void) {}
#endif

void av2_row_mt_sync_read(AV2EncRowMultiThreadSync *row_mt_sync, int r, int c) {
#if CONFIG_MULTITHREAD
  const int nsync = row_mt_sync->sync_range;

  if (r) {
    int *const cached_safe_cols = row_mt_sync_cached_safe_cols(row_mt_sync, r);
    if (c <= *cached_safe_cols) return;
    int *const num_finished_cols =
        row_mt_sync_finished_cols(row_mt_sync, r - 1);
    // Progress is published with a sequential-consistency store before the
    // writer checks the wait threshold, so an acquire load can usually skip
    // the mutex entirely.
    int finished = __atomic_load_n(num_finished_cols, __ATOMIC_ACQUIRE);
    int safe = finished - nsync;
    if (c <= safe) {
      *cached_safe_cols = safe;
      return;
    }
    // Bounded adaptive pause loop: only spin when recent delivery intervals
    // predict prompt completion and the host has spare capacity (R6).
    {
      const int spins = avm_thread_spin_budget();
      if (spins > 0) {
        for (int s = 0; s < spins; ++s) {
          avm_thread_cpu_pause();
          finished = __atomic_load_n(num_finished_cols, __ATOMIC_ACQUIRE);
          safe = finished - nsync;
          if (c <= safe) {
            *cached_safe_cols = safe;
            avm_thread_spin_note(1, 100, 1);
            return;
          }
        }
        avm_thread_spin_note(1, 100000, 1);
      }
    }
#if defined(ROW_MT_HAS_OS_SYNC_WAIT)
    if (__builtin_available(macOS 14.4, *)) {
      const int *const backend = row_mt_sync_backend_state(row_mt_sync);
      if (__atomic_load_n(backend, __ATOMIC_ACQUIRE) == 0) {
        int *const wait_threshold =
            row_mt_sync_wait_threshold(row_mt_sync, r - 1);
        const int needed = c + nsync;
        // Register the wait threshold before rechecking progress. Together with
        // the sequential-consistency store of progress and load of the
        // threshold in the writer, this handshake guarantees the writer either
        // observes the registered threshold after publication or the reader
        // observes progress.
        __atomic_store_n(wait_threshold, needed, __ATOMIC_SEQ_CST);
        int fell_back = 0;
        uint64_t wait_t0 = 0;
        for (;;) {
          finished = __atomic_load_n(num_finished_cols, __ATOMIC_SEQ_CST);
          if (finished >= needed) break;
          if (wait_t0 == 0) wait_t0 = avm_thread_clock_ns();
          // Park atomically on the observed progress word: if the producer
          // publishes a newer value before this thread sleeps, the kernel
          // compare-and-wait returns immediately instead of blocking.
          if (os_sync_wait_on_address((void *)num_finished_cols,
                                      (uint64_t)(uint32_t)finished,
                                      sizeof(*num_finished_cols),
                                      OS_SYNC_WAIT_ON_ADDRESS_NONE) < 0 &&
              (errno == EINVAL || errno == ENOSYS)) {
            fell_back = 1;
            break;
          }
        }
        if (!fell_back) {
          if (wait_t0 != 0)
            avm_thread_spin_note(1, avm_thread_clock_ns() - wait_t0, 0);
          __atomic_store_n(wait_threshold, 0, __ATOMIC_SEQ_CST);
          *cached_safe_cols = finished - nsync;
          return;
        }
        // Keep the registration while transitioning under the emergency lock.
      }
    }
#endif
    pthread_mutex_t *const mutex = row_mt_sync_mutex(row_mt_sync, r - 1);
    pthread_mutex_lock(mutex);
#if defined(ROW_MT_HAS_OS_SYNC_WAIT)
    if (__builtin_available(macOS 14.4, *)) {
      int *const backend = row_mt_sync_backend_state(row_mt_sync);
      if (__atomic_load_n(backend, __ATOMIC_RELAXED) == 0) {
        // Publish the fallback selection before registering this waiter.
        // Writers that still observe 0 keep the dual address+emergency wake
        // only for the transition.
        __atomic_store_n(backend, 1, __ATOMIC_RELEASE);
      }
    }
#endif
    int *const wait_threshold = row_mt_sync_wait_threshold(row_mt_sync, r - 1);
    int *const fallback_waiters =
        row_mt_sync_fallback_waiters(row_mt_sync, r - 1);
    const int shared_emergency = row_mt_sync->emergency_cond_ != NULL;
    // Explicit fallback registration: count this waiter and register the
    // threshold under the shared emergency lock before rechecking progress.
    // Dedicated per-row conditions have exactly one reader and no writer reads
    // the shared counter, so skip both sequentially-consistent RMWs there.
    if (shared_emergency) {
      __atomic_fetch_add(fallback_waiters, 1, __ATOMIC_SEQ_CST);
    }
    // Register the threshold before rechecking progress. Together with the
    // sequential-consistency store of progress and load of the threshold in
    // the writer, this handshake guarantees the writer either observes the
    // registered threshold or the reader observes sufficient progress.
    __atomic_store_n(wait_threshold, c + nsync, __ATOMIC_SEQ_CST);

    const uint64_t cond_t0 = avm_thread_clock_ns();
    while (c > (finished = __atomic_load_n(num_finished_cols,
                                           __ATOMIC_SEQ_CST)) -
                   nsync) {
      pthread_cond_wait(row_mt_sync_cond(row_mt_sync, r - 1), mutex);
    }
    avm_thread_spin_note(1, avm_thread_clock_ns() - cond_t0, 0);
    __atomic_store_n(wait_threshold, 0, __ATOMIC_SEQ_CST);
    if (shared_emergency) {
      __atomic_fetch_sub(fallback_waiters, 1, __ATOMIC_SEQ_CST);
    }
    *cached_safe_cols = finished - nsync;
    pthread_mutex_unlock(mutex);
  }
#else
  (void)row_mt_sync;
  (void)r;
  (void)c;
#endif  // CONFIG_MULTITHREAD
}

static void row_mt_sync_write_impl(AV2EncRowMultiThreadSync *row_mt_sync,
                                   int r, int c, int cols,
                                   int cancel_fanout) {
#if CONFIG_MULTITHREAD
  const int nsync = row_mt_sync->sync_range;
  // With unit distance and multiple columns, every reader requires progress
  // >= 1, so progress 0 cannot release any waiter. Omit that publication but
  // keep the blocked-producer QoS check. Width 1 c==0 is terminal below.
  if (!cancel_fanout && nsync == 1 && cols > 1 && c == 0) {
#if defined(__APPLE__)
    int *const wait_threshold = row_mt_sync_wait_threshold(row_mt_sync, r);
    const int threshold = __atomic_load_n(wait_threshold, __ATOMIC_SEQ_CST);
    if (threshold != 0) {
      row_mt_qos_promote_if_blocked(row_mt_sync, r);
    }
#endif
    return;
  }
  int cur;
  // Only signal when there are enough encoded blocks for next row to run.
  int sig = 1;

  // The encoder always configures unit synchronization distance; specialize
  // the common publication path to avoid the dynamic modulus while keeping
  // the sequential-consistency handshake unchanged.
  if (nsync == 1) {
    cur = (c < cols - 1) ? c : cols + 1;
  } else if (c < cols - 1) {
    cur = c;
    if (c % nsync) sig = 0;
  } else {
    cur = cols + nsync;
  }

  if (sig) {
    int *const num_finished_cols =
        row_mt_sync_finished_cols(row_mt_sync, r);
    int *const wait_threshold = row_mt_sync_wait_threshold(row_mt_sync, r);
    const int terminal = (c >= cols - 1);
    // Actual last publication before this store; crossing detection below is
    // derived from it so cadence or reset changes cannot mask a needed wake.
    const int previous =
        __atomic_load_n(num_finished_cols, __ATOMIC_RELAXED);
    __atomic_store_n(num_finished_cols, cur, __ATOMIC_SEQ_CST);
    if (cancel_fanout) {
      // Cancellation wakes every pending row unconditionally. Each producer
      // row has at most one successor, but conservatively broadcast through
      // both the address wait and the shared emergency condition so a failing
      // or transitioning waiter can never miss the terminal publication.
#if defined(ROW_MT_HAS_OS_SYNC_WAIT)
      if (__builtin_available(macOS 14.4, *)) {
        (void)os_sync_wake_by_address_all(num_finished_cols,
                                          sizeof(*num_finished_cols),
                                          OS_SYNC_WAKE_BY_ADDRESS_NONE);
      }
#endif
      row_mt_sync_wake_cond(row_mt_sync, r, 1);
      return;
    }
    const int threshold =
        __atomic_load_n(wait_threshold, __ATOMIC_SEQ_CST);
#if defined(__APPLE__)
    if (threshold != 0 && cur < threshold) {
      row_mt_qos_promote_if_blocked(row_mt_sync, r);
    }
#endif
    if (threshold != 0 && cur >= threshold &&
        (terminal || previous < threshold)) {
#if defined(ROW_MT_HAS_OS_SYNC_WAIT)
      if (__builtin_available(macOS 14.4, *)) {
        const int *const backend = row_mt_sync_backend_state(row_mt_sync);
        if (__atomic_load_n(backend, __ATOMIC_ACQUIRE) == 0) {
          // Normal progress has exactly one successor row per producer
          // address, so wake one waiter. A reader that has not entered the
          // kernel wait yet observes either the threshold handshake or the
          // changed word.
          (void)os_sync_wake_by_address_any(num_finished_cols,
                                            sizeof(*num_finished_cols),
                                            OS_SYNC_WAKE_BY_ADDRESS_NONE);
        }
        // Also wake any consumer that fell back to the shared emergency
        // condition after an OS wait failure. While the backend is latched
        // this is the only wake; during transition both paths stay active.
        int *const fallback_waiters =
            row_mt_sync_fallback_waiters(row_mt_sync, r);
        if (__atomic_load_n(fallback_waiters, __ATOMIC_SEQ_CST) != 0) {
          pthread_mutex_t *const mutex = row_mt_sync_mutex(row_mt_sync, r);
          pthread_mutex_lock(mutex);
          if (__atomic_load_n(fallback_waiters, __ATOMIC_SEQ_CST) != 0) {
            pthread_cond_broadcast(row_mt_sync_cond(row_mt_sync, r));
          }
          pthread_mutex_unlock(mutex);
        }
      } else
#endif
      {
        row_mt_sync_wake_cond(row_mt_sync, r, 0);
      }
    }
  }
#else
  (void)row_mt_sync;
  (void)r;
  (void)c;
  (void)cols;
  (void)cancel_fanout;
#endif  // CONFIG_MULTITHREAD
}

void av2_row_mt_sync_write(AV2EncRowMultiThreadSync *row_mt_sync, int r, int c,
                           int cols) {
  row_mt_sync_write_impl(row_mt_sync, r, c, cols, 0);
}

// Allocate memory for row synchronization
static void row_mt_sync_mem_alloc(AV2EncRowMultiThreadSync *row_mt_sync,
                                  AV2_COMMON *cm, int rows) {
#if CONFIG_MULTITHREAD
  int i;
  int use_shared_emergency = 0;
#if defined(ROW_MT_HAS_OS_SYNC_WAIT)
  if (__builtin_available(macOS 14.4, *)) use_shared_emergency = 1;
#endif
  row_mt_sync->mutex_ = NULL;
  row_mt_sync->cond_ = NULL;
  row_mt_sync->emergency_mutex_ = NULL;
  row_mt_sync->emergency_cond_ = NULL;
#else
  (void)cm;
#endif  // CONFIG_MULTITHREAD
  row_mt_sync->num_finished_cols = NULL;

  // One allocation per tile holds the progress/registration slab, the backend
  // state line, and the aligned mutex/condition objects. The base pointer is
  // num_finished_cols so dealloc destroys constructed objects individually and
  // frees the slab once.
  const size_t progress_bytes =
      sizeof(*row_mt_sync->num_finished_cols) *
      ((size_t)ROW_MT_SYNC_ROW_INTS * rows + ROW_MT_SYNC_STRIDE_INTS);
  size_t total_bytes = progress_bytes;
#if CONFIG_MULTITHREAD
  const size_t obj_offset =
      (progress_bytes + ROW_MT_SYNC_STRIDE_BYTES - 1) &
      ~(size_t)(ROW_MT_SYNC_STRIDE_BYTES - 1);
  const size_t obj_stride = ROW_MT_SYNC_OBJ_STRIDE_BYTES;
  total_bytes = obj_offset +
                (use_shared_emergency
                     ? 2 * obj_stride
                     : 2 * (size_t)rows * obj_stride);
#endif
  CHECK_MEM_ERROR(cm, row_mt_sync->num_finished_cols,
                  (int *)avm_memalign(ROW_MT_SYNC_STRIDE_BYTES, total_bytes));

  row_mt_sync->rows = rows;
  if (row_mt_sync->num_finished_cols) {
    __atomic_store_n(row_mt_sync_backend_state(row_mt_sync), 0,
                     __ATOMIC_RELAXED);
#if CONFIG_MULTITHREAD
    char *const base = (char *)row_mt_sync->num_finished_cols;
    if (use_shared_emergency) {
      row_mt_sync->emergency_mutex_ = (pthread_mutex_t *)(base + obj_offset);
      row_mt_sync->emergency_cond_ =
          (pthread_cond_t *)(base + obj_offset + obj_stride);
      pthread_mutex_init(row_mt_sync->emergency_mutex_, NULL);
      pthread_cond_init(row_mt_sync->emergency_cond_, NULL);
    } else {
      row_mt_sync->mutex_ = (pthread_mutex_t *)(base + obj_offset);
      row_mt_sync->cond_ =
          (pthread_cond_t *)(base + obj_offset + (size_t)rows * obj_stride);
      for (i = 0; i < rows; ++i) {
        pthread_mutex_init(row_mt_sync_mutex(row_mt_sync, i), NULL);
        pthread_cond_init(row_mt_sync_cond(row_mt_sync, i), NULL);
      }
    }
#endif  // CONFIG_MULTITHREAD
  }
  // Set up nsync.
  row_mt_sync->sync_range = 1;
}

// Deallocate row based multi-threading synchronization related mutex and data
static void row_mt_sync_mem_dealloc(AV2EncRowMultiThreadSync *row_mt_sync) {
  if (row_mt_sync != NULL) {
#if CONFIG_MULTITHREAD
    int i;

    if (row_mt_sync->mutex_ != NULL) {
      for (i = 0; i < row_mt_sync->rows; ++i) {
        pthread_mutex_destroy(row_mt_sync_mutex(row_mt_sync, i));
      }
    }
    if (row_mt_sync->cond_ != NULL) {
      for (i = 0; i < row_mt_sync->rows; ++i) {
        pthread_cond_destroy(row_mt_sync_cond(row_mt_sync, i));
      }
    }
    if (row_mt_sync->emergency_mutex_ != NULL) {
      pthread_mutex_destroy(row_mt_sync->emergency_mutex_);
    }
    if (row_mt_sync->emergency_cond_ != NULL) {
      pthread_cond_destroy(row_mt_sync->emergency_cond_);
    }
#endif  // CONFIG_MULTITHREAD
    avm_free(row_mt_sync->num_finished_cols);

    // clear the structure as the source of this call may be dynamic change
    // in tiles in which case this call will be followed by an _alloc()
    // which may fail.
    av2_zero(*row_mt_sync);
  }
}

static void row_mt_mem_alloc(AV2_COMP *cpi, int max_rows, int max_cols,
                             int alloc_row_ctx) {
  struct AV2Common *cm = &cpi->common;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &cpi->mt_info.enc_row_mt;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  int tile_col, tile_row;

  // Allocate memory for row based multi-threading
  for (tile_row = 0; tile_row < tile_rows; tile_row++) {
    for (tile_col = 0; tile_col < tile_cols; tile_col++) {
      int tile_index = tile_row * tile_cols + tile_col;
      TileDataEnc *const this_tile = &cpi->tile_data[tile_index];

      row_mt_sync_mem_alloc(&this_tile->row_mt_sync, cm, max_rows);

      this_tile->row_ctx = NULL;
      if (alloc_row_ctx) {
        assert(max_cols > 0);
        const int num_row_ctx = AVMMAX(1, (max_cols - 1));
        CHECK_MEM_ERROR(cm, this_tile->row_ctx,
                        (FRAME_CONTEXT *)avm_memalign(
                            16, num_row_ctx * sizeof(*this_tile->row_ctx)));
      }
    }
  }
  enc_row_mt->allocated_tile_cols = tile_cols;
  enc_row_mt->allocated_tile_rows = tile_rows;
  enc_row_mt->allocated_rows = max_rows;
  enc_row_mt->allocated_cols = alloc_row_ctx ? max_cols - 1 : 0;
  enc_row_mt->allocated_cdf_update_mode = alloc_row_ctx;
  __atomic_store_n(&enc_row_mt->row_mt_exit, false, __ATOMIC_RELEASE);
}

void av2_row_mt_mem_dealloc(AV2_COMP *cpi) {
  AV2EncRowMultiThreadInfo *const enc_row_mt = &cpi->mt_info.enc_row_mt;
  const int tile_cols = enc_row_mt->allocated_tile_cols;
  const int tile_rows = enc_row_mt->allocated_tile_rows;
  int tile_col, tile_row;

  // Free row based multi-threading sync memory
  for (tile_row = 0; tile_row < tile_rows; tile_row++) {
    for (tile_col = 0; tile_col < tile_cols; tile_col++) {
      int tile_index = tile_row * tile_cols + tile_col;
      TileDataEnc *const this_tile = &cpi->tile_data[tile_index];

      row_mt_sync_mem_dealloc(&this_tile->row_mt_sync);

      if (this_tile->row_ctx != NULL) {
        avm_free(this_tile->row_ctx);
        this_tile->row_ctx = NULL;
      }
    }
  }
  enc_row_mt->allocated_rows = 0;
  enc_row_mt->allocated_cols = 0;
  enc_row_mt->allocated_tile_cols = 0;
  enc_row_mt->allocated_tile_rows = 0;
  enc_row_mt->allocated_cdf_update_mode = -1;
}

#define ROW_MT_MODEL_MAX_TILES 128
typedef struct RowMtModelTile {
  int rows;
  int cols;
  int capacity;
} RowMtModelTile;

static int row_mt_model_finish(const RowMtModelTile *spec, int num_tiles,
                               int num_workers) {
  int next_row[ROW_MT_MODEL_MAX_TILES];
  int last_start[ROW_MT_MODEL_MAX_TILES];
  int owners[ROW_MT_MODEL_MAX_TILES];
  int worker_free[MAX_NUM_THREADS];
  int worker_last[MAX_NUM_THREADS];
  int total_rows = 0;
  int claimed = 0;
  int finish_max = 0;
  const int k_inf = 1 << 28;
  for (int t = 0; t < num_tiles; t++) {
    next_row[t] = 0;
    last_start[t] = 0;
    owners[t] = 0;
    total_rows += spec[t].rows;
  }
  for (int w = 0; w < num_workers; w++) {
    worker_free[w] = 0;
    worker_last[w] = -1;
  }
  while (claimed < total_rows) {
    int wi = -1;
    int tfree = k_inf;
    for (int w = 0; w < num_workers; w++) {
      if (worker_free[w] < tfree) {
        tfree = worker_free[w];
        wi = w;
      }
    }
    if (wi < 0 || tfree >= k_inf) return k_inf;
    if (worker_last[wi] >= 0) {
      owners[worker_last[wi]]--;
      worker_last[wi] = -1;
    }
    int best = -1;
    int best_lead = INT_MIN;
    int best_score = -1;
    for (int t = 0; t < num_tiles; t++) {
      if (next_row[t] >= spec[t].rows) continue;
      if (owners[t] >= spec[t].capacity) continue;
      int lead;
      if (next_row[t] == 0) {
        lead = INT_MAX;
      } else {
        const int cols = spec[t].cols;
        int k = tfree - last_start[t];
        if (k < 0) k = 0;
        if (k > cols) k = cols;
        const int prev_finished = (k <= 0) ? -1 : (k >= cols ? cols + 1 : k - 1);
        lead = prev_finished - 1;
      }
      const int remaining_rows = spec[t].rows - next_row[t];
      const int score =
          remaining_rows * spec[t].cols / (owners[t] + 1);
      if (lead > best_lead || (lead == best_lead && score > best_score)) {
        best_lead = lead;
        best_score = score;
        best = t;
      }
    }
    if (best < 0) {
      worker_free[wi] = k_inf;
      continue;
    }
    const int cols = spec[best].cols;
    int start = tfree;
    if (next_row[best] > 0) {
      const int dep = last_start[best] + AVMMIN(2, cols);
      if (dep > start) start = dep;
    }
    const int finish = start + cols;
    last_start[best] = start;
    next_row[best]++;
    owners[best]++;
    claimed++;
    if (finish > finish_max) finish_max = finish;
    worker_free[wi] = finish;
    worker_last[wi] = best;
  }
  return finish_max;
}

static AVM_INLINE int row_mt_active_worker_count(AV2_COMMON *cm,
                                                 TileDataEnc *tile_data,
                                                 int max_workers) {
  const int num_tiles = cm->tiles.cols * cm->tiles.rows;
  if (max_workers <= 1 || num_tiles > ROW_MT_MODEL_MAX_TILES) return max_workers;
  RowMtModelTile spec[ROW_MT_MODEL_MAX_TILES];
  int max_rows = 0;
  int total_rows = 0;
  for (int t = 0; t < num_tiles; t++) {
    const TileInfo *const tile_info = &tile_data[t].tile_info;
    const int rows = av2_get_sb_rows_in_tile(cm, *tile_info);
    const int cols = av2_get_sb_cols_in_tile(cm, *tile_info);
    spec[t].rows = rows;
    spec[t].cols = cols;
    spec[t].capacity = AVMMIN((cols + 1) >> 1, rows);
    if (rows > max_rows) max_rows = rows;
    total_rows += rows;
  }
  if (max_rows > 9 || total_rows > 256) return max_workers;
  const int target = row_mt_model_finish(spec, num_tiles, max_workers);
  if (target >= (1 << 28)) return max_workers;
  for (int n = 1; n < max_workers; n++) {
    if (row_mt_model_finish(spec, num_tiles, n) == target) return n;
  }
  return max_workers;
}

typedef struct RowMtCodingDispatch {
  int first_tile_id[MAX_NUM_THREADS];
  int first_mi_row[MAX_NUM_THREADS];
  uint8_t has_first_job[MAX_NUM_THREADS];
  uint64_t unissued_tiles[(MAX_TILE_ROWS * MAX_TILE_COLS + 63) / 64];
} RowMtCodingDispatch;

static AVM_INLINE int row_mt_tile_is_unissued(
    const RowMtCodingDispatch *dispatch, int tile_id) {
  return (int)((dispatch->unissued_tiles[tile_id >> 6] >> (tile_id & 63)) & 1);
}

static AVM_INLINE void row_mt_retire_tile_if_exhausted(
    RowMtCodingDispatch *dispatch, int tile_id, const TileDataEnc *tile) {
  if (dispatch != NULL &&
      tile->row_mt_sync.next_mi_row >= tile->tile_info.mi_row_end) {
    dispatch->unissued_tiles[tile_id >> 6] &=
        ~((uint64_t)1 << (tile_id & 63));
  }
}

static AVM_INLINE int row_mt_tile_row_capacity(AV2_COMMON *const cm,
                                               const TileInfo *tile_info) {
  const int rows = av2_get_sb_rows_in_tile(cm, *tile_info);
  const int cols = av2_get_sb_cols_in_tile(cm, *tile_info);
  return AVMMIN((cols + 1) >> 1, rows);
}

// Whether the tile's next unissued row has its first superblock unlocked by
// the predecessor row. Under the job lock the cursor and predecessor progress
// are stable enough for this prediction.
static AVM_INLINE int row_mt_tile_first_sb_ready(const AV2_COMMON *const cm,
                                                 TileDataEnc *tile) {
  const AV2EncRowMultiThreadSync *const row_mt_sync = &tile->row_mt_sync;
  if (row_mt_sync->next_mi_row >= tile->tile_info.mi_row_end) return 0;
  const int next_row_in_tile =
      (row_mt_sync->next_mi_row - tile->tile_info.mi_row_start) >>
      cm->mib_size_log2;
  if (next_row_in_tile <= 0) return 1;
  const int prev_finished = __atomic_load_n(
      row_mt_sync_finished_cols(&tile->row_mt_sync, next_row_in_tile - 1),
      __ATOMIC_ACQUIRE);
  return prev_finished >= row_mt_sync->sync_range;
}

typedef struct TileMtCodingDispatch {
  int next_index;
  int num_tiles;
  int order[MAX_TILE_ROWS * MAX_TILE_COLS];
} TileMtCodingDispatch;

// Predicted whole-tile coding work from realized SB coverage, zeroing tiles
// marked inactive by the frame's active bitmap. Stable descending order feeds
// either static greedy assignment or the shared dynamic tile queue.
static AVM_INLINE int64_t tile_mt_predicted_work(AV2_COMMON *const cm,
                                                 const TileDataEnc *tile,
                                                 int tile_index) {
  const TileInfo *const tile_info = &tile->tile_info;
  const int rows = av2_get_sb_rows_in_tile(cm, *tile_info);
  const int cols = av2_get_sb_cols_in_tile(cm, *tile_info);
  int active = 1;
  if (cm->bru.enabled) {
    const uint8_t *const bitmap = cm->tiles.tile_active_bitmap;
    active = (bitmap[tile_index >> 3] >> (tile_index & 7)) & 1;
  }
  return active ? (int64_t)rows * cols : 0;
}

static AVM_INLINE void assign_tile_to_thread(int *thread_id_to_tile_id,
                                             int num_tiles, int num_workers) {
  int tile_id = 0;
  int i;

  for (i = 0; i < num_workers; i++) {
    thread_id_to_tile_id[i] = tile_id++;
    if (tile_id == num_tiles) tile_id = 0;
  }
}

// Coding row-MT seeds workers proportionally to each tile's concurrent row
// capacity instead of casting a plain cyclic round robin. A narrow edge tile
// with one legal concurrent row is skipped once its slot is reserved, while
// wider tiles keep receiving workers up to their own capacity. The first-pass
// entry keeps the original cyclic helper.
static AVM_INLINE void assign_tile_to_thread_coding(
    AV2_COMP *cpi, int *thread_id_to_tile_id, int num_workers) {
  AV2_COMMON *const cm = &cpi->common;
  const int num_tiles = cm->tiles.cols * cm->tiles.rows;
  int tile_id = 0;

  for (int i = 0; i < num_workers; i++) {
    int chosen = -1;
    for (int tries = 0; tries < num_tiles; tries++) {
      const int candidate = tile_id;
      tile_id++;
      if (tile_id == num_tiles) tile_id = 0;
      const TileInfo *const tile_info =
          &cpi->tile_data[candidate].tile_info;
      const int capacity = row_mt_tile_row_capacity(cm, tile_info);
      int assigned = 0;
      for (int j = 0; j < i; j++)
        if (thread_id_to_tile_id[j] == candidate) assigned++;
      if (assigned < capacity) {
        chosen = candidate;
        break;
      }
    }
    assert(chosen >= 0);
    thread_id_to_tile_id[i] = chosen;
  }
}

static AVM_INLINE int get_next_job(TileDataEnc *const tile_data,
                                   int *current_mi_row, int mib_size) {
  AV2EncRowMultiThreadSync *const row_mt_sync = &tile_data->row_mt_sync;
  const int mi_row_end = tile_data->tile_info.mi_row_end;

  if (row_mt_sync->next_mi_row < mi_row_end) {
    *current_mi_row = row_mt_sync->next_mi_row;
    row_mt_sync->num_threads_working++;
    row_mt_sync->next_mi_row += mib_size;
    return 1;
  }
  return 0;
}

static AVM_INLINE void switch_tile_and_get_next_job_dispatch(
    AV2_COMMON *const cm, TileDataEnc *const tile_data, int *cur_tile_id,
    int *current_mi_row, int *end_of_frame, int is_firstpass,
    RowMtCodingDispatch *dispatch) {
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;

  int tile_id = -1;  // Stores the tile ID with the most immediately runnable row
  int best_runnable_lead = INT_MIN;
  int64_t best_tie_score = -1;
  const int row_shift = is_firstpass ? FP_MIB_SIZE_LOG2 : cm->mib_size_log2;

  for (int tile_row = 0; tile_row < tile_rows; tile_row++) {
    for (int tile_col = 0; tile_col < tile_cols; tile_col++) {
      int tile_index = tile_row * tile_cols + tile_col;
      if (dispatch != NULL && !row_mt_tile_is_unissued(dispatch, tile_index))
        continue;
      TileDataEnc *const this_tile = &tile_data[tile_index];
      AV2EncRowMultiThreadSync *const row_mt_sync = &this_tile->row_mt_sync;

      int num_b_rows_in_tile =
          is_firstpass ? av2_get_mb_rows_in_tile(this_tile->tile_info)
                       : av2_get_sb_rows_in_tile(cm, this_tile->tile_info);
      int num_b_cols_in_tile =
          is_firstpass ? av2_get_mb_cols_in_tile(this_tile->tile_info)
                       : av2_get_sb_cols_in_tile(cm, this_tile->tile_info);
      int theoretical_limit_on_threads =
          AVMMIN((num_b_cols_in_tile + 1) >> 1, num_b_rows_in_tile);
      int num_threads_working = row_mt_sync->num_threads_working;

      if (num_threads_working < theoretical_limit_on_threads) {
        int num_mis_to_encode =
            this_tile->tile_info.mi_row_end - row_mt_sync->next_mi_row;

        // Tile to be processed by this thread is selected on the basis of
        // availability of jobs:
        // 1) If jobs are available, prefer the tile whose next row has the
        //    largest prefix already unlocked by its predecessor row. The first
        //    row of a tile has no predecessor and is always immediately
        //    runnable. Ties keep the stable tile scan order.
        // 2) If no jobs are available, then end_of_frame is reached.
        if (num_mis_to_encode > 0) {
          const int next_row_in_tile =
              (row_mt_sync->next_mi_row - this_tile->tile_info.mi_row_start) >>
              row_shift;
          int runnable_lead = INT_MAX;
          if (next_row_in_tile > 0) {
            const int prev_finished = __atomic_load_n(
                row_mt_sync_finished_cols(row_mt_sync, next_row_in_tile - 1),
                __ATOMIC_ACQUIRE);
            runnable_lead = prev_finished - row_mt_sync->sync_range;
          }
          int64_t tie_score = 0;
          if (!is_firstpass) {
            const int remaining_rows =
                (num_mis_to_encode + (1 << row_shift) - 1) >> row_shift;
            tie_score = (int64_t)remaining_rows * num_b_cols_in_tile /
                        (num_threads_working + 1);
          }
          if (runnable_lead > best_runnable_lead ||
              (runnable_lead == best_runnable_lead && !is_firstpass &&
               tie_score > best_tie_score)) {
            best_runnable_lead = runnable_lead;
            best_tie_score = tie_score;
            tile_id = tile_index;
          }
        }
      }
    }
  }
  if (tile_id == -1) {
    *end_of_frame = 1;
  } else {
    // Update the current tile id to the tile id that will be processed next,
    // which will be the least processed tile.
    *cur_tile_id = tile_id;
    get_next_job(&tile_data[tile_id], current_mi_row,
                 is_firstpass ? FP_MIB_SIZE : cm->mib_size);
    if (dispatch != NULL && !is_firstpass)
      row_mt_retire_tile_if_exhausted(dispatch, tile_id, &tile_data[tile_id]);
  }
}

static AVM_INLINE void switch_tile_and_get_next_job(
    AV2_COMMON *const cm, TileDataEnc *const tile_data, int *cur_tile_id,
    int *current_mi_row, int *end_of_frame, int is_firstpass) {
  switch_tile_and_get_next_job_dispatch(cm, tile_data, cur_tile_id,
                                         current_mi_row, end_of_frame,
                                         is_firstpass, NULL);
}

// Non-blocking probe matching av2_row_mt_sync_read's readiness predicate for
// the same (row, column) on the unit-distance progress line.
int av2_fp_row_sync_ready(void *row_mt_sync_ptr, int r, int c) {
#if CONFIG_MULTITHREAD
  if (r <= 0) return 1;
  AV2EncRowMultiThreadSync *const row_mt_sync =
      (AV2EncRowMultiThreadSync *)row_mt_sync_ptr;
  const int nsync = row_mt_sync->sync_range;
  const int finished = __atomic_load_n(
      row_mt_sync_finished_cols(row_mt_sync, r - 1), __ATOMIC_ACQUIRE);
  return c <= finished - nsync;
#else
  (void)row_mt_sync_ptr;
  (void)r;
  (void)c;
  return 1;
#endif
}

// Single-tile LAP dispatch for uniform grids: lane i owns rows i, i+team, ...
// in ascending order. Per-column waits still use the tile's row progress
// lines, so row r blocks on row r-1 exactly as in the shared-queue hook while
// avoiding a job-mutex visit for every row.
static int fp_enc_row_mt_cycle_worker_hook(void *arg1, void *unused) {
  EncWorkerData *const thread_data = (EncWorkerData *)arg1;
  AV2_COMP *const cpi = thread_data->cpi;
  const int thread_id = thread_data->thread_id;
  const int team_size = cpi->firstpass_data.fp_cycle_team_size;
  TileDataEnc *const this_tile = &cpi->tile_data[0];
  const TileInfo *const tile_info = &this_tile->tile_info;
  const int row_step = team_size * FP_MIB_SIZE;
  (void)unused;

  assert(team_size > 0);
  const int enable_qos = thread_id != 0;
  int64_t raw_motion_err_sum = 0;
  for (int mi_row = tile_info->mi_row_start + thread_id * FP_MIB_SIZE;
       mi_row < tile_info->mi_row_end; mi_row += row_step) {
    if (enable_qos) row_mt_qos_begin_row();
    raw_motion_err_sum +=
        av2_first_pass_row_raw_sum(cpi, thread_data->td, this_tile,
                                   mi_row >> FP_MIB_SIZE_LOG2);
    if (enable_qos) row_mt_qos_finish_row();
  }
  cpi->firstpass_data
      .slot_raw_motion_err_sum[thread_id * FP_RAW_SUM_STRIDE] =
      raw_motion_err_sum;
  return 1;
}

static int fp_enc_row_mt_worker_hook(void *arg1, void *unused) {
  EncWorkerData *const thread_data = (EncWorkerData *)arg1;
  AV2_COMP *const cpi = thread_data->cpi;
  AV2_COMMON *const cm = &cpi->common;
  int thread_id = thread_data->thread_id;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &cpi->mt_info.enc_row_mt;
  int cur_tile_id = enc_row_mt->thread_id_to_tile_id[thread_id];
#if CONFIG_MULTITHREAD
  pthread_mutex_t *enc_row_mt_mutex_ = enc_row_mt->mutex_;
#endif
  (void)unused;

  assert(cur_tile_id != -1);

  int end_of_frame = 0;
  int completed_tile_id = -1;
  int64_t raw_motion_err_sum = 0;
  const int enable_qos = thread_id != 0;
  while (1) {
    int current_mi_row = -1;
#if CONFIG_MULTITHREAD
    pthread_mutex_lock(enc_row_mt_mutex_);
#endif
    // Retire the row just encoded and claim the next one in one critical
    // section, including the final no-work visit.
    if (completed_tile_id >= 0) {
      cpi->tile_data[completed_tile_id].row_mt_sync.num_threads_working--;
      completed_tile_id = -1;
    }
    if (!get_next_job(&cpi->tile_data[cur_tile_id], &current_mi_row,
                      FP_MIB_SIZE)) {
      // No jobs are available for the current tile. Query for the status of
      // other tiles and get the next job if available
      switch_tile_and_get_next_job(cm, cpi->tile_data, &cur_tile_id,
                                   &current_mi_row, &end_of_frame, 1);
    }
#if CONFIG_MULTITHREAD
    pthread_mutex_unlock(enc_row_mt_mutex_);
#endif
    if (end_of_frame == 1) break;

    TileDataEnc *const this_tile = &cpi->tile_data[cur_tile_id];
    ThreadData *td = thread_data->td;

    assert(current_mi_row != -1 &&
           current_mi_row <= this_tile->tile_info.mi_row_end);

    if (enable_qos) row_mt_qos_begin_row();
    raw_motion_err_sum +=
        av2_first_pass_row_raw_sum(cpi, td, this_tile,
                                   current_mi_row >> FP_MIB_SIZE_LOG2);
    if (enable_qos) row_mt_qos_finish_row();
    completed_tile_id = cur_tile_id;
  }

  cpi->firstpass_data
      .slot_raw_motion_err_sum[thread_id * FP_RAW_SUM_STRIDE] =
      raw_motion_err_sum;
  return 1;
}

static void set_encoding_done(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &cpi->mt_info.enc_row_mt;
  const int mib_size = cm->seq_params.mib_size;

  // In case of row-multithreading, due to top-right dependency, the worker on
  // an SB row waits for the completion of the encode of the top and top-right
  // SBs. Hence, in case a thread (main/worker) encounters an error, update that
  // encoding of every SB row in the frame is complete in order to avoid the
  // dependent workers of every tile from waiting indefinitely.
  for (int tile_row = 0; tile_row < tile_rows; tile_row++) {
    for (int tile_col = 0; tile_col < tile_cols; tile_col++) {
      TileDataEnc *const this_tile =
          &cpi->tile_data[tile_row * tile_cols + tile_col];
      const TileInfo *const tile_info = &this_tile->tile_info;
      AV2EncRowMultiThreadSync *const row_mt_sync = &this_tile->row_mt_sync;
      const int sb_cols_in_tile = av2_get_sb_cols_in_tile(cm, *tile_info);
      for (int mi_row = tile_info->mi_row_start, sb_row_in_tile = 0;
           mi_row < tile_info->mi_row_end;
           mi_row += mib_size, sb_row_in_tile++) {
        if (enc_row_mt->sync_write_ptr == av2_row_mt_sync_write) {
          row_mt_sync_write_impl(row_mt_sync, sb_row_in_tile,
                                 sb_cols_in_tile - 1, sb_cols_in_tile, 1);
        } else {
          enc_row_mt->sync_write_ptr(row_mt_sync, sb_row_in_tile,
                                     sb_cols_in_tile - 1, sb_cols_in_tile);
        }
      }
    }
  }
}

// Invalidate every row bank slot through its occupancy state. Entries are only
// read through their counts and cursors, and all fields that can be observed
// after insertion are written on insertion; the optional compound MV is also
// cleared because single-reference insertions do not write it.
static AVM_INLINE void reset_row_mv_banks(REF_MV_BANK *ref_mv_bank,
                                          WARP_PARAM_BANK *warp_param_bank) {
  for (int i = 0; i < REF_MV_BANK_LIST_NUM; ++i) {
    ref_mv_bank->rmb_count[i] = 0;
    ref_mv_bank->rmb_start_idx[i] = 0;
    for (int j = 0; j < REF_MV_BANK_SIZE; ++j)
      ref_mv_bank->rmb_buffer[i][j].comp_mv.as_int = 0;
  }
  ref_mv_bank->rmb_sb_hits = 0;
  ref_mv_bank->remain_hits = 0;
  ref_mv_bank->rmb_unit_hits = 0;
  for (int i = 0; i < INTER_REFS_PER_FRAME; ++i) {
    warp_param_bank->wpb_count[i] = 0;
    warp_param_bank->wpb_start_idx[i] = 0;
  }
  warp_param_bank->wpb_sb_hits = 0;
}

static AVM_INLINE void encode_row_mt_row(AV2_COMP *cpi, ThreadData *td,
                                         TileDataEnc *this_tile,
                                         int current_mi_row) {
  AV2_COMMON *const cm = &cpi->common;
  const TileInfo *const tile_info = &this_tile->tile_info;
  const int tile_row = tile_info->tile_row;
  const int tile_col = tile_info->tile_col;

  assert(current_mi_row != -1 && current_mi_row <= tile_info->mi_row_end);

  row_mt_qos_begin_row();
#if defined(__APPLE__)
  if (cm->mib_size > 0) {
    const int row_in_tile =
        (current_mi_row - tile_info->mi_row_start) / cm->mib_size;
    row_mt_qos_promote_if_blocked(&this_tile->row_mt_sync, row_in_tile);
  }
#endif
  td->mb.e_mbd.tile_ctx = td->tctx;

  if (this_tile->allow_update_cdf) {
    td->mb.row_ctx = this_tile->row_ctx;
    if (current_mi_row == tile_info->mi_row_start)
      memcpy(td->mb.e_mbd.tile_ctx, &this_tile->tctx, sizeof(FRAME_CONTEXT));
  } else {
    memcpy(td->mb.e_mbd.tile_ctx, &this_tile->tctx, sizeof(FRAME_CONTEXT));
  }

  av2_init_above_context(&cm->above_contexts, av2_num_planes(cm), tile_row,
                         &td->mb.e_mbd);

  av2_cfl_init(&td->mb.e_mbd.cfl, &cm->seq_params);
  reset_row_mv_banks(&td->mb.e_mbd.ref_mv_bank,
                     &td->mb.e_mbd.warp_param_bank);

  av2_encode_sb_row(cpi, td, tile_row, tile_col, current_mi_row);
  row_mt_qos_finish_row();
}

// Encode a single tile on a single coding worker without the job mutex,
// condition objects or row ticket. Rows are visited in order, so the row-CDF
// handoff and averaging in encode_sb_row stay exactly as in the worker hook.
static int enc_row_mt_single_tile_worker(AV2_COMP *cpi,
                                         EncWorkerData *thread_data) {
  AV2_COMMON *const cm = &cpi->common;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &cpi->mt_info.enc_row_mt;
  EncWorkerSideState *const worker_side =
      enc_worker_side_state(&cpi->mt_info, thread_data->thread_id);
  struct avm_internal_error_info *const error_info = &worker_side->error_info;
  MACROBLOCKD *const xd = &thread_data->td->mb.e_mbd;
  xd->error_info = error_info;

  // The jmp_buf is valid only for the duration of the function that calls
  // setjmp(). Therefore, this function must reset the 'setjmp' field to 0
  // before it returns.
  if (setjmp(error_info->jmp)) {
    error_info->setjmp = 0;
    row_mt_qos_finish_row();
#if CONFIG_MULTITHREAD
    __atomic_store_n(&enc_row_mt->row_mt_exit, true, __ATOMIC_RELEASE);
#endif
    set_encoding_done(cpi);
    av2_free_pc_tree_recursive(thread_data->td->pc_root,
                               av2_num_planes(&cpi->common), 0, 0);
    thread_data->td->pc_root = NULL;
    return 0;
  }
  error_info->setjmp = 1;

  if (cpi->sf.rt_sf.use_nonrd_partition) {
    thread_data->td->pc_root = av2_alloc_pc_tree_node(
        SHARED_PART, 0, 0, cm->sb_size, cm->sb_size, NULL, PARTITION_NONE, 0, 1,
        cm->seq_params.subsampling_x, cm->seq_params.subsampling_y);
  }

  TileDataEnc *const this_tile = &cpi->tile_data[0];
  const TileInfo *const tile_info = &this_tile->tile_info;
  ThreadData *const td = thread_data->td;
  for (int current_mi_row = tile_info->mi_row_start;
       current_mi_row < tile_info->mi_row_end;
       current_mi_row += cm->mib_size) {
    encode_row_mt_row(cpi, td, this_tile, current_mi_row);
  }
  this_tile->row_mt_sync.next_mi_row = tile_info->mi_row_end;
  this_tile->row_mt_sync.num_threads_working = 0;

  av2_free_pc_tree_recursive(thread_data->td->pc_root, av2_num_planes(cm), 0,
                             0);
  thread_data->td->pc_root = NULL;
  error_info->setjmp = 0;
  return 1;
}

static int enc_row_mt_worker_hook(void *arg1, void *unused) {
  EncWorkerData *const thread_data = (EncWorkerData *)arg1;
  AV2_COMP *const cpi = thread_data->cpi;
  int thread_id = thread_data->thread_id;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &cpi->mt_info.enc_row_mt;
#if CONFIG_MULTITHREAD
  pthread_mutex_t *enc_row_mt_mutex_ = enc_row_mt->mutex_;
#endif
  RowMtCodingDispatch *const dispatch = (RowMtCodingDispatch *)unused;

  EncWorkerSideState *const worker_side =
      enc_worker_side_state(&cpi->mt_info, thread_id);
  struct avm_internal_error_info *const error_info = &worker_side->error_info;
  MACROBLOCKD *const xd = &thread_data->td->mb.e_mbd;
  xd->error_info = error_info;

  // The jmp_buf is valid only for the duration of the function that calls
  // setjmp(). Therefore, this function must reset the 'setjmp' field to 0
  // before it returns.
  if (setjmp(error_info->jmp)) {
    error_info->setjmp = 0;
    row_mt_qos_finish_row();
#if CONFIG_MULTITHREAD
    __atomic_store_n(&enc_row_mt->row_mt_exit, true, __ATOMIC_RELEASE);
#endif
    set_encoding_done(cpi);
    av2_free_pc_tree_recursive(thread_data->td->pc_root,
                               av2_num_planes(&cpi->common), 0, 0);
    thread_data->td->pc_root = NULL;
    return 0;
  }
  error_info->setjmp = 1;

  AV2_COMMON *const cm = &cpi->common;
  int cur_tile_id = enc_row_mt->thread_id_to_tile_id[thread_id];

  assert(cur_tile_id != -1);

  if (cpi->sf.rt_sf.use_nonrd_partition) {
    thread_data->td->pc_root = av2_alloc_pc_tree_node(
        SHARED_PART, 0, 0, cm->sb_size, cm->sb_size, NULL, PARTITION_NONE, 0, 1,
        cm->seq_params.subsampling_x, cm->seq_params.subsampling_y);
  }

  if (cm->tiles.cols * cm->tiles.rows == 1) {
    // A single tile needs no cross-tile selection: workers reserve SB rows
    // with one relaxed fetch-add instead of serializing on the job mutex.
    // Each worker stops after at most one claim past the end; the caller
    // normalizes the cursor and active count after join.
    TileDataEnc *const this_tile = &cpi->tile_data[0];
    AV2EncRowMultiThreadSync *const row_mt_sync = &this_tile->row_mt_sync;
    const TileInfo *const tile_info = &this_tile->tile_info;
    const int mi_row_end = tile_info->mi_row_end;
    const int mib_size = cm->mib_size;
    int reserved_mi_row = -1;
    if (dispatch != NULL && dispatch->has_first_job[thread_id])
      reserved_mi_row = dispatch->first_mi_row[thread_id];
    for (;;) {
      if (__atomic_load_n(&enc_row_mt->row_mt_exit, __ATOMIC_ACQUIRE)) break;
      int current_mi_row;
      int claimed_ticket = 0;
      if (reserved_mi_row >= 0) {
        current_mi_row = reserved_mi_row;
        reserved_mi_row = -1;
      } else {
        if (__atomic_load_n(&row_mt_sync->next_mi_row, __ATOMIC_RELAXED) >=
            mi_row_end)
          break;
        current_mi_row = __atomic_fetch_add(
            &row_mt_sync->next_mi_row, mib_size, __ATOMIC_RELAXED);
        if (current_mi_row >= mi_row_end) break;
        assert(current_mi_row >= tile_info->mi_row_start);
        __atomic_fetch_add(&row_mt_sync->num_threads_working, 1,
                           __ATOMIC_RELAXED);
        claimed_ticket = 1;
      }
      if (__atomic_load_n(&enc_row_mt->row_mt_exit, __ATOMIC_ACQUIRE)) {
        if (claimed_ticket)
          __atomic_fetch_sub(&row_mt_sync->num_threads_working, 1,
                             __ATOMIC_RELAXED);
        break;
      }
      encode_row_mt_row(cpi, thread_data->td, this_tile, current_mi_row);
      __atomic_fetch_sub(&row_mt_sync->num_threads_working, 1,
                         __ATOMIC_RELAXED);
    }
    av2_free_pc_tree_recursive(thread_data->td->pc_root, av2_num_planes(cm), 0,
                               0);
    thread_data->td->pc_root = NULL;
    error_info->setjmp = 0;
    return 1;
  }

  int end_of_frame = 0;
  bool row_mt_exit = false;
  int completed_tile_id = -1;
  int preassigned_pending =
      dispatch != NULL && dispatch->has_first_job[thread_id] ? 1 : 0;

  while (1) {
    int current_mi_row = -1;
    if (preassigned_pending) {
      preassigned_pending = 0;
      row_mt_exit =
          __atomic_load_n(&enc_row_mt->row_mt_exit, __ATOMIC_ACQUIRE);
      if (!row_mt_exit) {
        cur_tile_id = dispatch->first_tile_id[thread_id];
        current_mi_row = dispatch->first_mi_row[thread_id];
      }
    } else {
#if CONFIG_MULTITHREAD
      pthread_mutex_lock(enc_row_mt_mutex_);
#endif
      // Retire the row just encoded and claim the next one in one critical
      // section, preserving the same job-selection order and exit predicates.
      if (completed_tile_id >= 0) {
        cpi->tile_data[completed_tile_id].row_mt_sync.num_threads_working--;
        completed_tile_id = -1;
      }
      row_mt_exit =
          __atomic_load_n(&enc_row_mt->row_mt_exit, __ATOMIC_ACQUIRE);
      if (!row_mt_exit) {
        TileDataEnc *const home = &cpi->tile_data[cur_tile_id];
        if (home->row_mt_sync.next_mi_row < home->tile_info.mi_row_end) {
          if (row_mt_tile_first_sb_ready(cm, home)) {
            if (get_next_job(home, &current_mi_row, cm->mib_size))
              row_mt_retire_tile_if_exhausted(dispatch, cur_tile_id, home);
          } else {
            // The home row's first SB is still blocked. Consult the cross-tile
            // runnable chooser before waiting on it, and allow a producer to
            // run if no alternative row is immediately available.
            int frame_done = 0;
            int chosen_tile = cur_tile_id;
            int chosen_mi_row = -1;
            switch_tile_and_get_next_job_dispatch(
                cm, cpi->tile_data, &chosen_tile, &chosen_mi_row, &frame_done,
                0, dispatch);
            if (frame_done) {
              if (get_next_job(home, &current_mi_row, cm->mib_size))
                row_mt_retire_tile_if_exhausted(dispatch, cur_tile_id, home);
            } else {
              cur_tile_id = chosen_tile;
              current_mi_row = chosen_mi_row;
            }
          }
        } else {
          // No jobs are available for the current tile. Query for the status
          // of other tiles and get the next job if available.
          switch_tile_and_get_next_job_dispatch(
              cm, cpi->tile_data, &cur_tile_id, &current_mi_row, &end_of_frame,
              0, dispatch);
        }
      }
#if CONFIG_MULTITHREAD
      pthread_mutex_unlock(enc_row_mt_mutex_);
#endif
    }
    // When row_mt_exit is set to true, other workers need not pursue any
    // further jobs.
    if (row_mt_exit) return 1;

    if (end_of_frame == 1) break;

    TileDataEnc *const this_tile = &cpi->tile_data[cur_tile_id];
    encode_row_mt_row(cpi, thread_data->td, this_tile, current_mi_row);
    completed_tile_id = cur_tile_id;
  }

  av2_free_pc_tree_recursive(thread_data->td->pc_root, av2_num_planes(cm), 0,
                             0);
  thread_data->td->pc_root = NULL;
  error_info->setjmp = 0;
  return 1;
}

static int enc_worker_hook(void *arg1, void *arg2) {
  EncWorkerData *const thread_data = (EncWorkerData *)arg1;
  TileMtCodingDispatch *const dispatch = (TileMtCodingDispatch *)arg2;
  AV2_COMP *const cpi = thread_data->cpi;
  EncWorkerSideState *const worker_side =
      enc_worker_side_state(&cpi->mt_info, thread_data->thread_id);
  MACROBLOCKD *const xd = &thread_data->td->mb.e_mbd;
  struct avm_internal_error_info *const error_info = &worker_side->error_info;
  const AV2_COMMON *const cm = &cpi->common;
  const int tile_cols = cm->tiles.cols;

  xd->error_info = error_info;

  // The jmp_buf is valid only for the duration of the function that calls
  // setjmp(). Therefore, this function must reset the 'setjmp' field to 0
  // before it returns.
  if (setjmp(error_info->jmp)) {
    error_info->setjmp = 0;
    av2_free_pc_tree_recursive(thread_data->td->pc_root, av2_num_planes(cm), 0,
                               0);
    thread_data->td->pc_root = NULL;
    return 0;
  }
  error_info->setjmp = 1;

  if (cpi->sf.rt_sf.use_nonrd_partition) {
    thread_data->td->pc_root = av2_alloc_pc_tree_node(
        SHARED_PART, 0, 0, cm->sb_size, cm->sb_size, NULL, PARTITION_NONE, 0, 1,
        cm->seq_params.subsampling_x, cm->seq_params.subsampling_y);
  }

  int worker_intrabc_used = 0;
  int worker_deltaq_used = 0;
  int worker_palette_pixels = 0;
  for (;;) {
    const int ordinal =
        __atomic_fetch_add(&dispatch->next_index, 1, __ATOMIC_RELAXED);
    if (ordinal >= dispatch->num_tiles) break;
    const int t = dispatch->order[ordinal];
    const int tile_row = t / tile_cols;
    const int tile_col = t % tile_cols;
    TileDataEnc *const this_tile = &cpi->tile_data[t];

    // Reset every live tile-entry seed to the serial per-tile state so a
    // dynamically claimed tile never inherits another tile's counters or
    // worker scratch state.
    thread_data->td->intrabc_used = 0;
    thread_data->td->deltaq_used = 0;
    thread_data->td->mb.palette_pixels = 0;
    reset_row_mv_banks(&thread_data->td->mb.e_mbd.ref_mv_bank,
                       &thread_data->td->mb.e_mbd.warp_param_bank);
    thread_data->td->mb.e_mbd.tile_ctx = &this_tile->tctx;
    av2_encode_tile(cpi, thread_data->td, tile_row, tile_col);
    worker_intrabc_used |= thread_data->td->intrabc_used;
    worker_deltaq_used |= thread_data->td->deltaq_used;
    worker_palette_pixels += thread_data->td->mb.palette_pixels;
  }
  thread_data->td->intrabc_used = worker_intrabc_used;
  thread_data->td->deltaq_used = worker_deltaq_used;
  thread_data->td->mb.palette_pixels = worker_palette_pixels;

  av2_free_pc_tree_recursive(thread_data->td->pc_root, av2_num_planes(cm), 0,
                             0);
  thread_data->td->pc_root = NULL;
  error_info->setjmp = 0;
  return 1;
}

// For a zero caller count seed, clear the auxiliary's own FRAME_COUNTS on
// its owning thread before the original coding hook runs. This avoids the
// caller writing every worker's copy of the table at launch while preserving
// the exact zero seed the original memcpy produced.
static int enc_worker_hook_deferred_counts(void *arg1, void *arg2) {
  EncWorkerData *const thread_data = (EncWorkerData *)arg1;
  memset(thread_data->td->counts, 0, sizeof(*thread_data->td->counts));
  return enc_worker_hook(arg1, arg2);
}

static int enc_row_mt_worker_hook_deferred_counts(void *arg1, void *arg2) {
  EncWorkerData *const thread_data = (EncWorkerData *)arg1;
  memset(thread_data->td->counts, 0, sizeof(*thread_data->td->counts));
  return enc_row_mt_worker_hook(arg1, arg2);
}


static AVM_INLINE void first_touch_range(void *ptr, size_t bytes) {
  if (ptr == NULL || bytes == 0) return;
  volatile unsigned char *const p = (volatile unsigned char *)ptr;
  const size_t page = 4096;
  for (size_t off = 0; off < bytes; off += page) p[off] = p[off];
}

static int enc_zero_worker_thread_data_hook(void *arg1, void *arg2) {
  (void)arg2;
  EncWorkerData *const thread_data = (EncWorkerData *)arg1;
  ThreadData *const td = thread_data->td;
  if (td == NULL) return 0;
  const PC_TREE_SHARED_BUFFERS shared = td->shared_coeff_buf;
  int16_t *const src_diff = td->src_diff_buf;
  int32_t *const temp_coeff = td->temp_coeff_buf;
  av2_zero(*td);
  td->shared_coeff_buf = shared;
  td->src_diff_buf = src_diff;
  td->temp_coeff_buf = temp_coeff;
  for (int p = 0; p < MAX_MB_PLANE; ++p) {
    first_touch_range(shared.coeff_buf[p],
                      (size_t)MAX_SB_SIZE * MAX_SB_SIZE *
                          sizeof(*shared.coeff_buf[p]));
    first_touch_range(shared.qcoeff_buf[p],
                      (size_t)MAX_SB_SIZE * MAX_SB_SIZE *
                          sizeof(*shared.qcoeff_buf[p]));
    first_touch_range(shared.dqcoeff_buf[p],
                      (size_t)MAX_SB_SIZE * MAX_SB_SIZE *
                          sizeof(*shared.dqcoeff_buf[p]));
  }
  first_touch_range(src_diff, (size_t)MAX_MB_PLANE * MAX_SB_SQUARE *
                                  sizeof(*src_diff));
  first_touch_range(temp_coeff, (size_t)MAX_MB_PLANE * MAX_TX_SQUARE *
                                    sizeof(*temp_coeff));
  return 1;
}

// First-touch large per-worker scratch on its owning worker thread so pages
// are allocated local to the lane's NUMA domain (R9).
static int enc_first_touch_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  EncWorkerData *const thread_data = (EncWorkerData *)arg1;
  ThreadData *const td = thread_data->td;
  if (td == NULL) return 0;
  first_touch_range(td->hash_value_buffer[0],
                    (size_t)AVM_BUFFER_SIZE_FOR_BLOCK_HASH *
                        sizeof(*td->hash_value_buffer[0]) * 2u);
  first_touch_range(td->counts, sizeof(*td->counts));
  first_touch_range(td->palette_buffer, sizeof(*td->palette_buffer));
  first_touch_range(td->tmp_conv_dst,
                    (size_t)MAX_SB_SIZE * MAX_SB_SIZE *
                        sizeof(*td->tmp_conv_dst));
  first_touch_range(td->coef_info,
                    (size_t)MAX_TX_SQUARE * sizeof(*td->coef_info));
  first_touch_range(td->dqcoeff_buf,
                    (size_t)MAX_SB_SQUARE * sizeof(*td->dqcoeff_buf));
  first_touch_range(td->upsample_pred,
                    ((size_t)MAX_SB_SIZE + 16 + 16) * MAX_SB_SIZE *
                        sizeof(*td->upsample_pred));
  first_touch_range(td->joint_mvd_pred_buf,
                    (size_t)JOINT_MVD_PRED_BUF_PELS *
                        sizeof(*td->joint_mvd_pred_buf));
  first_touch_range(td->tmp_pred_bufs,
                    (size_t)MAX_MB_PLANE * MAX_SB_SQUARE *
                        sizeof(*td->tmp_pred_bufs));
  first_touch_range(td->cctx_scratch,
                    ((size_t)2 * MAX_SB_SQUARE + 4 * MAX_TX_SQUARE) *
                        sizeof(*td->cctx_scratch));
  first_touch_range(td->cctx_recon,
                    (size_t)2 * MAX_TX_SQUARE * sizeof(*td->cctx_recon));
  first_touch_range(td->omvs_scratch,
                    (size_t)6 * MAX_SB_SQUARE * sizeof(*td->omvs_scratch));
  first_touch_range(td->resi_stat_eobs,
                    (size_t)MAX_MIB_SQUARE * sizeof(*td->resi_stat_eobs));
  first_touch_range(td->resi_stat_bobs,
                    (size_t)MAX_MIB_SQUARE * sizeof(*td->resi_stat_bobs));
  first_touch_range(td->resi_stat_txb_entropy_ctx,
                    (size_t)MAX_MIB_SQUARE *
                        sizeof(*td->resi_stat_txb_entropy_ctx));
  if (td->mbmi_ext != NULL)
    first_touch_range(td->mbmi_ext, sizeof(*td->mbmi_ext));
  first_touch_range(td->mb_rd_record, sizeof(*td->mb_rd_record));
  first_touch_range(td->winner_mode_stats, sizeof(*td->winner_mode_stats));
  first_touch_range(td->src_diff_buf,
                    (size_t)MAX_MB_PLANE * MAX_SB_SQUARE *
                        sizeof(*td->src_diff_buf));
  first_touch_range(td->temp_coeff_buf,
                    (size_t)MAX_MB_PLANE * MAX_TX_SQUARE *
                        sizeof(*td->temp_coeff_buf));
  return 1;
}

static AVM_INLINE void create_enc_workers(AV2_COMP *cpi, int num_workers) {
  AV2_COMMON *const cm = &cpi->common;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  int sb_mi_size = av2_get_sb_mi_size(cm);

  assert(mt_info->workers != NULL);
  assert(mt_info->tile_thr_data != NULL);

#if CONFIG_MULTITHREAD
  if (cpi->oxcf.row_mt == 1) {
    AV2EncRowMultiThreadInfo *enc_row_mt = &mt_info->enc_row_mt;
    if (enc_row_mt->mutex_ == NULL) {
      CHECK_MEM_ERROR(cm, enc_row_mt->mutex_,
                      avm_malloc(sizeof(*(enc_row_mt->mutex_))));
      if (enc_row_mt->mutex_) pthread_mutex_init(enc_row_mt->mutex_, NULL);
    }
  }
  AV2GlobalMotionSync *gm_sync = &mt_info->gm_sync;
  if (gm_sync->mutex_ == NULL) {
    CHECK_MEM_ERROR(cm, gm_sync->mutex_,
                    avm_malloc(sizeof(*(gm_sync->mutex_))));
    if (gm_sync->mutex_) pthread_mutex_init(gm_sync->mutex_, NULL);
  }
#endif

  for (int i = num_workers - 1; i >= 0; i--) {
    AVxWorker *const worker = &mt_info->workers[i];
    EncWorkerData *const thread_data = &mt_info->tile_thr_data[i];

    ++mt_info->num_enc_workers;

    thread_data->cpi = cpi;
    thread_data->thread_id = i;

    if (i > 0) {
      thread_data->td->sb_size = cpi->td.sb_size;
      // Set up sms_tree.
      av2_setup_sms_tree(cpi, thread_data->td);
      av2_setup_sms_bufs(cm, thread_data->td);

      // The two equal-sized hash scratch planes live in one aligned slab
      // with disjoint checked offsets; free_thread_data releases the base once.
      {
        enum { HASH_SLAB_COUNT = 2 };
        const size_t hash_elems = AVM_BUFFER_SIZE_FOR_BLOCK_HASH;
        const size_t hash_bytes =
            hash_elems * sizeof(*thread_data->td->hash_value_buffer[0]);
        uint32_t *hash_slab = NULL;
        if (hash_elems == 0 ||
            hash_bytes / sizeof(*hash_slab) != hash_elems ||
            hash_bytes > (size_t)-1 / HASH_SLAB_COUNT) {
          avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                             "Invalid hash scratch slab size");
        }
        CHECK_MEM_ERROR(
            cm, hash_slab,
            (uint32_t *)avm_memalign(32, hash_bytes * HASH_SLAB_COUNT));
        assert(((uintptr_t)hash_slab & 31u) == 0);
        for (int x = 0; x < 2; x++) {
          uint32_t *const ptr = hash_slab + (size_t)x * hash_elems;
          assert((size_t)(ptr - hash_slab) + hash_elems <=
                 hash_elems * HASH_SLAB_COUNT);
          thread_data->td->hash_value_buffer[x] = ptr;
        }
      }

      // Allocate frame counters in thread data.
      CHECK_MEM_ERROR(cm, thread_data->td->counts,
                      avm_calloc(1, sizeof(*thread_data->td->counts)));

      // Allocate buffers used by palette coding mode.
      CHECK_MEM_ERROR(
          cm, thread_data->td->palette_buffer,
          avm_memalign(16, sizeof(*thread_data->td->palette_buffer)));

      alloc_compound_type_rd_buffers(cm, &thread_data->td->comp_rd_buffer);

      CHECK_MEM_ERROR(
          cm, thread_data->td->tmp_conv_dst,
          avm_memalign(32, MAX_SB_SIZE * MAX_SB_SIZE *
                               sizeof(*thread_data->td->tmp_conv_dst)));

      CHECK_MEM_ERROR(
          cm, thread_data->td->coef_info,
          avm_malloc(MAX_TX_SQUARE * sizeof(*thread_data->td->coef_info)));

      CHECK_MEM_ERROR(
          cm, thread_data->td->dqcoeff_buf,
          avm_memalign(32,
                       MAX_SB_SQUARE * sizeof(*thread_data->td->dqcoeff_buf)));

      // Temporary buffers used during the SMVR and OPFL processing are
      // provisioned lazily before the first frame/dispatch that can read them.

      CHECK_MEM_ERROR(
          cm, thread_data->td->upsample_pred,
          avm_memalign(16, ((MAX_SB_SIZE + 16) + 16) * MAX_SB_SIZE *
                               sizeof(*thread_data->td->upsample_pred)));

      CHECK_MEM_ERROR(
          cm, thread_data->td->joint_mvd_pred_buf,
          avm_memalign(32, JOINT_MVD_PRED_BUF_PELS *
                               sizeof(*thread_data->td->joint_mvd_pred_buf)));

      CHECK_MEM_ERROR(
          cm, thread_data->td->tmp_pred_bufs,
          avm_memalign(32, MAX_MB_PLANE * MAX_SB_SQUARE *
                               sizeof(*thread_data->td->tmp_pred_bufs)));

      // Scratch for the CCTX search and the one-sided OPFL MV refinement.
      CHECK_MEM_ERROR(
          cm, thread_data->td->cctx_scratch,
          avm_memalign(32, (2 * MAX_SB_SQUARE + 4 * MAX_TX_SQUARE) *
                               sizeof(*thread_data->td->cctx_scratch)));
      CHECK_MEM_ERROR(
          cm, thread_data->td->cctx_recon,
          avm_memalign(
              32, 2 * MAX_TX_SQUARE * sizeof(*thread_data->td->cctx_recon)));
      CHECK_MEM_ERROR(
          cm, thread_data->td->omvs_scratch,
          avm_memalign(
              32, 6 * MAX_SB_SQUARE * sizeof(*thread_data->td->omvs_scratch)));

      CHECK_MEM_ERROR(
          cm, thread_data->td->resi_stat_eobs,
          avm_memalign(
              32, MAX_MIB_SQUARE * sizeof(*thread_data->td->resi_stat_eobs)));
      CHECK_MEM_ERROR(
          cm, thread_data->td->resi_stat_bobs,
          avm_memalign(
              32, MAX_MIB_SQUARE * sizeof(*thread_data->td->resi_stat_bobs)));
      CHECK_MEM_ERROR(
          cm, thread_data->td->resi_stat_txb_entropy_ctx,
          avm_memalign(
              32, MAX_MIB_SQUARE *
                      sizeof(*thread_data->td->resi_stat_txb_entropy_ctx)));
      CHECK_MEM_ERROR(
          cm, thread_data->td->mbmi_ext,
          avm_calloc(sb_mi_size, sizeof(*thread_data->td->mbmi_ext)));
      CHECK_MEM_ERROR(cm, thread_data->td->mb_rd_record,
                      avm_calloc(1, sizeof(*thread_data->td->mb_rd_record)));
      CHECK_MEM_ERROR(cm, thread_data->td->winner_mode_stats,
                      avm_calloc(MAX_WINNER_MODE_COUNT,
                                 sizeof(*thread_data->td->winner_mode_stats)));

      // The thread was started in av2_create_workers().
#if CONFIG_MULTITHREAD
      assert(worker->impl_ != NULL);
#endif
    } else {
      // Main thread acts as a worker and uses the thread data in cpi.
      thread_data->td = &cpi->td;
    }
    if (cpi->oxcf.row_mt == 1)
      CHECK_MEM_ERROR(
          cm, thread_data->td->tctx,
          (FRAME_CONTEXT *)avm_memalign(16, sizeof(*thread_data->td->tctx)));
    // The CRC-32C tables are constant; av2_get_crc32c_value_c() keeps its
    // running value in a local, so per-row initialization is unnecessary.
    thread_data->td->mb.txfm_search_info.mb_rd_record =
        thread_data->td->mb_rd_record;
    av2_crc32c_calculator_init(
        &thread_data->td->mb.txfm_search_info.mb_rd_record->crc_calculator);
    // Bank slots that are never written keep these zero values for the life
    // of the worker; per-row resets only need to clear occupancy state.
    av2_zero(thread_data->td->mb.e_mbd.ref_mv_bank);
    av2_zero(thread_data->td->mb.e_mbd.warp_param_bank);
    winterface->sync(worker);
  }
  if (num_workers > 1) {
    // Let each auxiliary lane first-touch its own scratch now that all
    // allocations succeeded, keeping pages local on multi-socket hosts.
    for (int i = 1; i < num_workers; ++i) {
      AVxWorker *const worker = &mt_info->workers[i];
      worker->hook = enc_first_touch_worker_hook;
      worker->data1 = &mt_info->tile_thr_data[i];
      worker->data2 = NULL;
      worker->had_error = 0;
      winterface->launch(worker);
    }
    int init_ok = 1;
    for (int i = 1; i < num_workers; ++i) {
      if (!winterface->sync(&mt_info->workers[i])) init_ok = 0;
    }
    if (!init_ok)
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "Worker scratch initialization failed");
  }
}

int av2_run_workers(AVxWorker *workers, int num_workers, AVxWorkerHook hook,
                    void *data1, void *data2, size_t data2_size) {
  av2_lfmt_team_end();
  if (num_workers <= 1) return hook(data1, data2);
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  const uint64_t mask = num_workers >= 64
                            ? ~0ull
                            : ((1ull << num_workers) - 1ull);
  for (int i = 0; i < num_workers; ++i)
    avm_worker_set_role(&workers[i], AVM_WORKER_ROLE_FOREGROUND);
  // Publish one batch descriptor to the default runtime; custom worker
  // interfaces and hub-less teams fall back through the interface adapter.
  avm_worker_batch_run(workers, num_workers, hook, data1, 0, data2,
                       data2_size, mask, 0);
  // Clear the error flags so the next tile encoding sync does not see them.
  int ok = 1;
  for (int i = 0; i < num_workers; ++i) {
    ok &= winterface->sync(&workers[i]);
    workers[i].had_error = 0;
  }
  return ok;
}

void av2_create_workers(AV2_COMP *cpi, int num_workers) {
  AV2_COMMON *const cm = &cpi->common;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();

  CHECK_MEM_ERROR(cm, mt_info->workers,
                  avm_calloc(MAX_NUM_THREADS, sizeof(*mt_info->workers)));

  {
    const size_t public_bytes =
        (size_t)num_workers * sizeof(*mt_info->tile_thr_data);
    const size_t side_offset =
        (public_bytes + ENC_WORKER_SIDE_ALIGN - 1) &
        ~(size_t)(ENC_WORKER_SIDE_ALIGN - 1);
    const size_t total_bytes =
        side_offset + (size_t)num_workers * ENC_WORKER_SIDE_STRIDE;
    CHECK_MEM_ERROR(cm, mt_info->tile_thr_data,
                    (EncWorkerData *)avm_memalign(ENC_WORKER_SIDE_ALIGN,
                                                  total_bytes));
    memset(mt_info->tile_thr_data, 0, total_bytes);
  }

  for (int i = num_workers - 1; i >= 0; i--) {
    AVxWorker *const worker = &mt_info->workers[i];
    EncWorkerData *const thread_data = &mt_info->tile_thr_data[i];

    winterface->init(worker);
    worker->thread_name = "avm enc worker";

    if (i > 0) {
      // Allocate thread data. Its zeroing and first-touch happen on the
      // owning worker thread below so pages stay local (R9).
      CHECK_MEM_ERROR(cm, thread_data->td,
                      avm_memalign(32, sizeof(*thread_data->td)));

      // Set up shared coeff buffers.
      av2_setup_shared_coeff_buffer(cm, &thread_data->td->shared_coeff_buf);
      CHECK_MEM_ERROR(
          cm, thread_data->td->src_diff_buf,
          avm_memalign(32, MAX_MB_PLANE * MAX_SB_SQUARE *
                               sizeof(*thread_data->td->src_diff_buf)));
      CHECK_MEM_ERROR(
          cm, thread_data->td->temp_coeff_buf,
          avm_memalign(32, MAX_MB_PLANE * MAX_TX_SQUARE *
                               sizeof(*thread_data->td->temp_coeff_buf)));
    }
    ++mt_info->num_workers;
  }

  const int numa_nodes = avm_thread_num_numa_nodes();
  for (int i = 0; i < num_workers; ++i) {
    AVxWorker *const worker = &mt_info->workers[i];
    worker->lane_index = i;
    worker->numa_node = numa_nodes > 1 ? (i * numa_nodes) / num_workers : -1;
    avm_worker_set_role(worker, AVM_WORKER_ROLE_FOREGROUND);
  }
  // One persistent executor view: coding workers and loop-filter lanes share
  // this array and its publication hub (R1/R3).
  if (avm_worker_runtime_is_default()) {
    AVxBatchHub *const hub =
        avm_batch_hub_create(mt_info->workers, MAX_NUM_THREADS);
    mt_info->batch_hub = hub;
    if (hub != NULL) {
      for (int i = 0; i < num_workers; ++i)
        avm_batch_hub_attach(hub, &mt_info->workers[i], i);
    }
  }
  mt_info->task_group = avm_task_group_create(1024);

  // Start all the threads here, so every later multi-threaded step can count
  // on them and a failure is reported once. The first worker also gets a
  // thread, as the frame level stages (loop filter, CDEF, CCSO, loop
  // restoration) launch all their workers; the tile encoding and
  // av2_run_workers() run it on the calling thread. Done after the loop above,
  // so the encoder teardown ends every started thread if one fails.
  for (int i = 0; i < num_workers; ++i) {
    if (!winterface->reset(&mt_info->workers[i]))
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "Tile encoder thread creation failed");
  }

  // Zero each auxiliary ThreadData on its owner after saving the controller
  // allocated pointers. Failures are observed on the controller.
  if (num_workers > 1) {
    for (int i = 1; i < num_workers; ++i) {
      AVxWorker *const worker = &mt_info->workers[i];
      worker->hook = enc_zero_worker_thread_data_hook;
      worker->data1 = &mt_info->tile_thr_data[i];
      worker->data2 = NULL;
      worker->had_error = 0;
      winterface->launch(worker);
    }
    int init_ok = 1;
    for (int i = 1; i < num_workers; ++i) {
      if (!winterface->sync(&mt_info->workers[i])) init_ok = 0;
    }
    if (!init_ok)
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "Worker thread-data initialization failed");
  }
}

static AVM_INLINE void fp_create_enc_workers(AV2_COMP *cpi, int num_workers) {
  AV2_COMMON *const cm = &cpi->common;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  MultiThreadInfo *const mt_info = &cpi->mt_info;

  assert(mt_info->workers != NULL);
  assert(mt_info->tile_thr_data != NULL);

#if CONFIG_MULTITHREAD
  AV2EncRowMultiThreadInfo *enc_row_mt = &mt_info->enc_row_mt;
  if (enc_row_mt->mutex_ == NULL) {
    CHECK_MEM_ERROR(cm, enc_row_mt->mutex_,
                    avm_malloc(sizeof(*(enc_row_mt->mutex_))));
    if (enc_row_mt->mutex_) pthread_mutex_init(enc_row_mt->mutex_, NULL);
  }
#endif

  const int first_worker = mt_info->num_fp_workers;
  if (first_worker >= num_workers) return;
  for (int i = first_worker; i < num_workers; i++) {
    AVxWorker *const worker = &mt_info->workers[i];
    EncWorkerData *const thread_data = &mt_info->tile_thr_data[i];

    thread_data->cpi = cpi;
    thread_data->thread_id = i;

    if (i > 0) {
      // Only missing first-pass contexts are allocated; slots already in the
      // initialized prefix keep their resources across growth. Reset is
      // idempotent for a worker thread created by an earlier coding phase.
      if (thread_data->td->firstpass_ctx == NULL) {
        thread_data->td->firstpass_ctx = av2_alloc_pmc(
            cm, SHARED_PART, 0, 0, BLOCK_16X16, NULL, PARTITION_NONE, 0,
            cm->seq_params.subsampling_x, cm->seq_params.subsampling_y,
            &thread_data->td->shared_coeff_buf);
      }

      // The thread was started in av2_create_workers().
#if CONFIG_MULTITHREAD
      assert(worker->impl_ != NULL);
#endif
    } else {
      // Main thread acts as a worker and uses the thread data in cpi.
      thread_data->td = &cpi->td;
    }
    winterface->sync(worker);
    // Publish only the contiguous prefix whose slots completed setup.
    mt_info->num_fp_workers = i + 1;
  }
}

static AVM_INLINE void launch_enc_workers(MultiThreadInfo *const mt_info,
                                          int num_workers) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  av2_lfmt_track_runnable_workers(num_workers);
  // Any unconsumed loop-filter reservation from an earlier filter stage is no
  // longer relevant once coding starts.
  av2_lfmt_team_end();
  for (int i = 0; i < num_workers; ++i) {
    AVxWorker *const worker = &mt_info->workers[i];
    // Set the starting tile for each thread in its private side record.
    enc_worker_side_state(mt_info, i)->start = i;
    avm_worker_set_role(worker, AVM_WORKER_ROLE_FOREGROUND);
  }
  if (num_workers > 1 && mt_info->batch_hub != NULL &&
      avm_worker_runtime_is_default()) {
    const uint64_t mask =
        num_workers >= 64 ? ~0ull : ((1ull << num_workers) - 1ull);
    avm_batch_hub_run((AVxBatchHub *)mt_info->batch_hub, num_workers, NULL,
                      NULL, 0, NULL, 0, mask, 1);
    return;
  }
  // Encode a frame
  for (int i = num_workers - 1; i >= 0; i--) {
    AVxWorker *const worker = &mt_info->workers[i];
    if (i == 0)
      winterface->execute(worker);
    else
      winterface->launch(worker);
  }
}

static AVM_INLINE void sync_enc_workers(MultiThreadInfo *const mt_info,
                                        AV2_COMMON *const cm, int num_workers) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  int had_error = 0;
  struct avm_internal_error_info error_info;

  // Encoding ends: join only the launched slots. Slot zero was executed
  // synchronously by the caller, so consume its captured error directly.
  for (int i = num_workers - 1; i >= 1; i--) {
    AVxWorker *const worker = &mt_info->workers[i];
    if (!winterface->sync(worker)) {
      had_error = 1;
      error_info = enc_worker_side_state(mt_info, i)->error_info;
    }
  }
  {
    AVxWorker *const worker = &mt_info->workers[0];
    if (worker->had_error) {
      had_error = 1;
      error_info = enc_worker_side_state(mt_info, 0)->error_info;
    }
  }
  av2_lfmt_track_runnable_workers(-num_workers);

  if (had_error)
    avm_internal_error(&cm->error, error_info.error_code, "%s",
                       error_info.detail);
}

#if defined(__GNUC__) || defined(__clang__)
typedef unsigned int row_mt_u32x4 __attribute__(
    (vector_size(16), aligned(4), may_alias));
#endif

// Merged FRAME_COUNTS reduction: keep a cache-sized destination chunk hot
// while adding every worker's copy, in the same order as the old per-worker
// reductions. FRAME_COUNTS consists solely of unsigned int members.
enum {
  ACCUM_STRIP_INTS = 16,
  // Split destination ranges on 128-byte boundaries so adjacent owners do not
  // write into each other's cache lines on Apple arm64.
  ACCUM_RANGE_ALIGN_INTS = 32,
  // Below this table size the launch/join rendezvous costs more than the
  // reduction itself; the default build's FRAME_COUNTS is only 40 ints.
  ACCUM_PARALLEL_MIN_INTS = 4096,
};

static AVM_INLINE void accumulate_frame_counts_range(
    FRAME_COUNTS *const acc_counts,
    const FRAME_COUNTS *const *worker_counts, int num_worker_counts,
    size_t begin, size_t end) {
  unsigned int *const acc = (unsigned int *)acc_counts;
  size_t base = begin;
#if defined(__GNUC__) || defined(__clang__)
  for (; base + ACCUM_STRIP_INTS <= end; base += ACCUM_STRIP_INTS) {
    row_mt_u32x4 dst0 = *(const row_mt_u32x4 *)(acc + base + 0);
    row_mt_u32x4 dst1 = *(const row_mt_u32x4 *)(acc + base + 4);
    row_mt_u32x4 dst2 = *(const row_mt_u32x4 *)(acc + base + 8);
    row_mt_u32x4 dst3 = *(const row_mt_u32x4 *)(acc + base + 12);
    for (int w = 0; w < num_worker_counts; ++w) {
      const unsigned int *const cnt =
          (const unsigned int *)worker_counts[w] + base;
      dst0 += *(const row_mt_u32x4 *)(cnt + 0);
      dst1 += *(const row_mt_u32x4 *)(cnt + 4);
      dst2 += *(const row_mt_u32x4 *)(cnt + 8);
      dst3 += *(const row_mt_u32x4 *)(cnt + 12);
    }
    *(row_mt_u32x4 *)(acc + base + 0) = dst0;
    *(row_mt_u32x4 *)(acc + base + 4) = dst1;
    *(row_mt_u32x4 *)(acc + base + 8) = dst2;
    *(row_mt_u32x4 *)(acc + base + 12) = dst3;
  }
#endif
  for (; base < end; ++base) {
    unsigned int sum = acc[base];
    for (int w = 0; w < num_worker_counts; ++w) {
      const unsigned int *const cnt = (const unsigned int *)worker_counts[w];
      sum += cnt[base];
    }
    acc[base] = sum;
  }
}

typedef struct {
  FRAME_COUNTS *acc_counts;
  const FRAME_COUNTS *const *worker_counts;
  int num_worker_counts;
  size_t begin;
  size_t end;
} FrameCountAccumTask;

static int accumulate_frame_counts_worker_hook(void *arg1, void *arg2) {
  (void)arg1;
  const FrameCountAccumTask *const task = (const FrameCountAccumTask *)arg2;
  accumulate_frame_counts_range(task->acc_counts, task->worker_counts,
                                task->num_worker_counts, task->begin,
                                task->end);
  return 1;
}

static AVM_INLINE void accumulate_frame_counts_workers(
    MultiThreadInfo *mt_info, FRAME_COUNTS *const acc_counts,
    const FRAME_COUNTS *const *worker_counts, int num_worker_counts,
    int num_workers) {
  if (num_worker_counts == 0) return;
  const size_t n_counts = sizeof(FRAME_COUNTS) / sizeof(unsigned int);
  if (n_counts < ACCUM_PARALLEL_MIN_INTS || num_workers <= 1) {
    accumulate_frame_counts_range(acc_counts, worker_counts, num_worker_counts,
                                  0, n_counts);
    return;
  }
  const size_t n_units =
      (n_counts + ACCUM_RANGE_ALIGN_INTS - 1) / ACCUM_RANGE_ALIGN_INTS;
  int participants = num_workers;
  if ((size_t)participants > n_units) participants = (int)n_units;
  if (participants <= 1) {
    accumulate_frame_counts_range(acc_counts, worker_counts, num_worker_counts,
                                  0, n_counts);
    return;
  }
  AVxWorker *const workers = mt_info->workers;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  FrameCountAccumTask tasks[MAX_NUM_THREADS];
  AVxWorkerHook saved_hooks[MAX_NUM_THREADS];
  void *saved_data1[MAX_NUM_THREADS];
  void *saved_data2[MAX_NUM_THREADS];
  const int launched = participants - 1;
  assert(launched < MAX_NUM_THREADS);
  for (int p = 1; p < participants; ++p) {
    const size_t unit_begin =
        (size_t)p * n_units / (size_t)participants;
    const size_t unit_end =
        (size_t)(p + 1) * n_units / (size_t)participants;
    FrameCountAccumTask *const task = &tasks[p];
    task->acc_counts = acc_counts;
    task->worker_counts = worker_counts;
    task->num_worker_counts = num_worker_counts;
    task->begin = unit_begin * ACCUM_RANGE_ALIGN_INTS;
    task->end = unit_end * ACCUM_RANGE_ALIGN_INTS;
    if (task->end > n_counts) task->end = n_counts;
    AVxWorker *const worker = &workers[p];
    saved_hooks[p] = worker->hook;
    saved_data1[p] = worker->data1;
    saved_data2[p] = worker->data2;
    worker->hook = accumulate_frame_counts_worker_hook;
    worker->data1 = &mt_info->tile_thr_data[p];
    worker->data2 = task;
    winterface->launch(worker);
  }
  {
    const size_t unit_end = n_units / (size_t)participants;
    size_t end = unit_end * ACCUM_RANGE_ALIGN_INTS;
    if (end > n_counts) end = n_counts;
    accumulate_frame_counts_range(acc_counts, worker_counts, num_worker_counts,
                                  0, end);
  }
  for (int p = launched; p >= 1; --p) {
    AVxWorker *const worker = &workers[p];
    (void)winterface->sync(worker);
    worker->hook = saved_hooks[p];
    worker->data1 = saved_data1[p];
    worker->data2 = saved_data2[p];
  }
}

static AVM_INLINE void accumulate_counters_enc_workers(AV2_COMP *cpi,
                                                       int num_workers) {
  const FRAME_COUNTS *worker_counts[MAX_NUM_THREADS];
  int num_worker_counts = 0;
  for (int i = num_workers - 1; i >= 0; i--) {
    AVxWorker *const worker = &cpi->mt_info.workers[i];
    EncWorkerData *const thread_data = (EncWorkerData *)worker->data1;
    cpi->intrabc_used |= thread_data->td->intrabc_used;
    cpi->deltaq_used |= thread_data->td->deltaq_used;
    cpi->palette_pixel_num += thread_data->td->mb.palette_pixels;
    if (i == 0) dealloc_inter_modes_info_data(&thread_data->td->mb);

    // Accumulate counters.
    if (i > 0) {
      assert(num_worker_counts < MAX_NUM_THREADS);
      worker_counts[num_worker_counts++] = thread_data->td->counts;
      accumulate_rd_opt(&cpi->td, thread_data->td);
      cpi->td.mb.txfm_search_info.txb_split_count +=
          thread_data->td->mb.txfm_search_info.txb_split_count;
#if CONFIG_SPEED_STATS
      cpi->td.mb.txfm_search_info.tx_search_count +=
          thread_data->td->mb.txfm_search_info.tx_search_count;
#endif  // CONFIG_SPEED_STATS
      if (cpi->oxcf.q_cfg.aq_mode == CYCLIC_REFRESH_AQ) {
        av2_accumulate_cyclic_refresh_counters(&cpi->td.mb,
                                               &thread_data->td->mb);
      }
    }
  }
  accumulate_frame_counts_workers(&cpi->mt_info, &cpi->counts, worker_counts,
                                  num_worker_counts, num_workers);
}

static AVM_INLINE void copy_enc_worker_mv_costs(MvCosts *dst,
                                                const MvCosts *src,
                                                MvSubpelPrecision fr_precision) {
  dst->errorperbit = src->errorperbit;
  dst->sadperbit = src->sadperbit;
  // nmv_joint_shell_cost is a pointer in the merged upstream layout. Share
  // the source table when updates are off; callers that enable per-worker MV
  // cost updates bind a private allocation after this copy (see
  // prepare_enc_workers()).
  dst->nmv_joint_shell_cost = src->nmv_joint_shell_cost;
  memcpy(dst->col_mv_greater_flags_costs, src->col_mv_greater_flags_costs,
         sizeof(dst->col_mv_greater_flags_costs));
  memcpy(dst->col_mv_index_cost, src->col_mv_index_cost,
         sizeof(dst->col_mv_index_cost));
  memcpy(dst->amvd_index_mag_cost, src->amvd_index_mag_cost,
         sizeof(dst->amvd_index_mag_cost));
  memcpy(dst->amvd_index_sign_cost, src->amvd_index_sign_cost,
         sizeof(dst->amvd_index_sign_cost));
  memcpy(dst->nmv_sign_cost, src->nmv_sign_cost, sizeof(dst->nmv_sign_cost));
  memcpy(dst->nmv_sign_cost_grid, src->nmv_sign_cost_grid,
         sizeof(dst->nmv_sign_cost_grid));
  memcpy(dst->shell_cost_ctx, src->shell_cost_ctx,
         sizeof(dst->shell_cost_ctx));
  memcpy(dst->shell_cost_valid, src->shell_cost_valid,
         sizeof(dst->shell_cost_valid));
}

// Copy MACROBLOCKD except the reference-MV and warp-parameter banks. Every
// coding owner resets both banks before the first superblock row it encodes,
// so the caller-to-worker migration of those large arrays is dead.
static AVM_INLINE void copy_enc_worker_mbd(MACROBLOCKD *dst,
                                           const MACROBLOCKD *src) {
  const size_t rmb_off =
      (size_t)((const char *)&src->ref_mv_bank - (const char *)src);
  const size_t wpb_off =
      (size_t)((const char *)&src->warp_param_bank - (const char *)src);
  const size_t wpb_end = wpb_off + sizeof(src->warp_param_bank);
  if (rmb_off + sizeof(src->ref_mv_bank) != wpb_off ||
      wpb_end > sizeof(*src)) {
    *dst = *src;
    return;
  }
  memcpy(dst, src, rmb_off);
  memcpy((char *)dst + wpb_end, (const char *)src + wpb_end,
         sizeof(*src) - wpb_end);
}

// Inherit the frame-level MACROBLOCK state needed by a coding worker without
// copying the whole 10 MB structure: the per-plane source-difference
// scratch buffers and the per-thread transform result cache are private,
// the MB RD hash record is reset per superblock, the DV cost tables are only
// live for intra block copy, and only the precisions selected for this frame
// are filled.
static AVM_INLINE void copy_enc_worker_mb(MACROBLOCK *dst, const MACROBLOCK *src,
                                          const AV2_COMMON *cm) {
  for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
    dst->plane[plane].dqcoeff = src->plane[plane].dqcoeff;
    dst->plane[plane].qcoeff = src->plane[plane].qcoeff;
    dst->plane[plane].coeff = src->plane[plane].coeff;
    dst->plane[plane].eobs = src->plane[plane].eobs;
    dst->plane[plane].bobs = src->plane[plane].bobs;
    dst->plane[plane].txb_entropy_ctx = src->plane[plane].txb_entropy_ctx;
    dst->plane[plane].src = src->plane[plane].src;
    dst->plane[plane].quant_fp_QTX = src->plane[plane].quant_fp_QTX;
    dst->plane[plane].round_fp_QTX = src->plane[plane].round_fp_QTX;
    dst->plane[plane].quant_QTX = src->plane[plane].quant_QTX;
    dst->plane[plane].round_QTX = src->plane[plane].round_QTX;
    dst->plane[plane].quant_shift_QTX = src->plane[plane].quant_shift_QTX;
    dst->plane[plane].zbin_QTX = src->plane[plane].zbin_QTX;
    dst->plane[plane].dequant_QTX = src->plane[plane].dequant_QTX;
  }
  copy_enc_worker_mbd(&dst->e_mbd, &src->e_mbd);
  dst->mbmi_ext = src->mbmi_ext;
  dst->mbmi_ext_frame = src->mbmi_ext_frame;
  dst->row_ctx = src->row_ctx;
  dst->cb_coef_buff = src->cb_coef_buff;
  memcpy(dst->cb_offset, src->cb_offset, sizeof(dst->cb_offset));
  dst->palette_buffer = src->palette_buffer;
  dst->comp_rd_buffer = src->comp_rd_buffer;
  dst->tmp_conv_dst = src->tmp_conv_dst;
  dst->opfl_vxy_bufs = src->opfl_vxy_bufs;
  dst->opfl_gxy_bufs = src->opfl_gxy_bufs;
  dst->opfl_dst_bufs = src->opfl_dst_bufs;
  dst->tmp_pred_bufs = src->tmp_pred_bufs;
  dst->upsample_pred = src->upsample_pred;
  dst->qindex = src->qindex;
  dst->qindex_without_seg_delta = src->qindex_without_seg_delta;
  dst->delta_qindex = src->delta_qindex;
  dst->rdmult = src->rdmult;
  dst->mb_energy = src->mb_energy;
  dst->sb_energy_level = src->sb_energy_level;
  dst->mode_costs = src->mode_costs;
  copy_enc_worker_mv_costs(&dst->mv_costs, &src->mv_costs,
                           cm->features.fr_mv_precision);
  if (cm->features.allow_intrabc) dst->dv_costs = src->dv_costs;
  dst->coeff_costs = src->coeff_costs;
  dst->seg_skip_block = src->seg_skip_block;
  dst->sb_enc = src->sb_enc;
  memcpy(dst->pred_mv_sad, src->pred_mv_sad, sizeof(dst->pred_mv_sad));
  dst->best_pred_mv_sad = src->best_pred_mv_sad;
  memcpy(dst->tpl_keep_ref_frame, src->tpl_keep_ref_frame,
         sizeof(dst->tpl_keep_ref_frame));
  // picked_ref_frames_mask is cleared at the start of every superblock.
  dst->must_find_valid_partition = src->must_find_valid_partition;
  // thresh_freq_fact is reset by reset_thresh_freq_fact() at the start of
  // every superblock row in av2_encode_sb_row() before any read on coding
  // paths, so the caller-to-worker copy is dead for both row-MT and whole-tile
  // dispatch. Alternate entry points do not use this helper.
  dst->winner_mode_stats = NULL;
  dst->winner_mode_count = src->winner_mode_count;
  dst->rd_model = src->rd_model;
  dst->inter_modes_info = src->inter_modes_info;
  memcpy(dst->comp_rd_stats, src->comp_rd_stats, sizeof(dst->comp_rd_stats));
  // COMP_RD_STATS entries are only consulted through the live bucket links or
  // indices below comp_rd_stats_idx. Copy that populated prefix and all bucket
  // links; fall back to the full table if a link or index points outside it.
  {
    const int idx = src->comp_rd_stats_idx;
    int prefix_ok = (idx >= 0 && idx <= MAX_COMP_RD_STATS);
    if (prefix_ok) {
      const uint64_t above =
          (idx >= MAX_COMP_RD_STATS) ? 0 : (~(uint64_t)0 << idx);
      for (int b = 0; b < COMP_RD_STATS_BUCKETS; ++b) {
        if (src->comp_rd_stats_buckets[b] & above) {
          prefix_ok = 0;
          break;
        }
      }
    }
    dst->comp_rd_stats_idx = idx;
    memcpy(dst->comp_rd_stats_buckets, src->comp_rd_stats_buckets,
           sizeof(dst->comp_rd_stats_buckets));
    const int copy_count = prefix_ok ? idx : MAX_COMP_RD_STATS;
    if (copy_count > 0) {
      memcpy(dst->comp_rd_stats, src->comp_rd_stats,
             (size_t)copy_count * sizeof(*dst->comp_rd_stats));
    }
  }
  // The inter-intra luma predictor cache is only consulted when its validity
  // mask is nonzero, and build_interintra_intra_pred_cached() short-circuits on
  // validity before reading the identity fields or pixels. When the seed is
  // invalid, leave the worker's private payload and stale identity untouched.
  dst->interintra_luma_cache_valid = src->interintra_luma_cache_valid;
  if (src->interintra_luma_cache_valid != 0) {
    memcpy(dst->interintra_luma_cache, src->interintra_luma_cache,
           sizeof(dst->interintra_luma_cache));
    dst->interintra_cache_row = src->interintra_cache_row;
    dst->interintra_cache_col = src->interintra_cache_col;
    dst->interintra_cache_bsize = src->interintra_cache_bsize;
    dst->interintra_cache_stride = src->interintra_cache_stride;
    dst->interintra_cache_ctx = src->interintra_cache_ctx;
    dst->interintra_cache_up = src->interintra_cache_up;
    dst->interintra_cache_left = src->interintra_cache_left;
    dst->interintra_cache_dip = src->interintra_cache_dip;
  }
  dst->recalc_luma_mc_data = src->recalc_luma_mc_data;
  dst->intrabc_hash_info = src->intrabc_hash_info;
  memcpy(dst->max_mv_context, src->max_mv_context,
         sizeof(dst->max_mv_context));
  dst->mv_limits = src->mv_limits;
  dst->txfm_search_params = src->txfm_search_params;
  dst->txfm_search_info.skip_txfm = src->txfm_search_info.skip_txfm;
  memcpy(dst->txfm_search_info.blk_skip, src->txfm_search_info.blk_skip,
         sizeof(dst->txfm_search_info.blk_skip));
  memcpy(dst->txfm_search_info.tx_type_map_,
         src->txfm_search_info.tx_type_map_,
         sizeof(dst->txfm_search_info.tx_type_map_));
  memcpy(dst->txfm_search_info.cctx_type_map_,
         src->txfm_search_info.cctx_type_map_,
         sizeof(dst->txfm_search_info.cctx_type_map_));
  dst->txfm_search_info.mb_rd_record = NULL;
  dst->txfm_search_info.tx_result_cache = NULL;
  dst->txfm_search_info.txb_split_count =
      src->txfm_search_info.txb_split_count;
#if CONFIG_SPEED_STATS
  dst->txfm_search_info.tx_search_count =
      src->txfm_search_info.tx_search_count;
#endif
  dst->source_variance = src->source_variance;
  dst->source_sad = src->source_sad;
  dst->source_sad_level = src->source_sad_level;
  memcpy(dst->pred_sse, src->pred_sse, sizeof(dst->pred_sse));
  dst->sms_bufs = src->sms_bufs;
  dst->reuse_inter_mode_cache_type = src->reuse_inter_mode_cache_type;
  memcpy(dst->inter_mode_cache, src->inter_mode_cache,
         sizeof(dst->inter_mode_cache));
  dst->is_whole_sb = src->is_whole_sb;
  dst->apply_dry_pass_shortcuts = src->apply_dry_pass_shortcuts;
  memcpy(dst->unit_dry_rd, src->unit_dry_rd, sizeof(dst->unit_dry_rd));
  dst->may_consume_dry_pass_info = src->may_consume_dry_pass_info;
  dst->intra_mode_prune_top = src->intra_mode_prune_top;
  dst->inter_mode_prune_top = src->inter_mode_prune_top;
  dst->coef_info = src->coef_info;
  dst->palette_pixels = src->palette_pixels;
  dst->prune_tx_partition = src->prune_tx_partition;
  memcpy(dst->top_tx_part_rd, src->top_tx_part_rd,
         sizeof(dst->top_tx_part_rd));
  memcpy(dst->top_comp_est_rd, src->top_comp_est_rd,
         sizeof(dst->top_comp_est_rd));
#if CONFIG_DIP_EXT_PRUNING
  dst->dip_ml_feature = src->dip_ml_feature;
#endif
}

static AVM_INLINE int frame_counts_are_zero(const FRAME_COUNTS *counts) {
  const unsigned int *const p = (const unsigned int *)counts;
  const size_t n = sizeof(*counts) / sizeof(unsigned int);
  for (size_t i = 0; i < n; ++i)
    if (p[i] != 0) return 0;
  return 1;
}

static AVM_INLINE int enc_worker_needs_opfl_scratch(const AV2_COMP *cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  const int opfl_enabled =
      cm->seq_params.enable_opfl_refine != AVM_OPFL_REFINE_NONE &&
      cm->features.opfl_refine_type != REFINE_NONE;
  return opfl_enabled || cm->seq_params.enable_refinemv != 0 ||
         cm->features.tip_frame_mode != TIP_FRAME_DISABLED;
}

static AVM_INLINE void ensure_opfl_scratch(AV2_COMP *cpi, ThreadData *td) {
  AV2_COMMON *const cm = &cpi->common;
  if (td->opfl_vxy_bufs == NULL) {
    CHECK_MEM_ERROR(cm, td->opfl_vxy_bufs,
                    avm_memalign(32, N_OF_OFFSETS * 4 *
                                         sizeof(*td->opfl_vxy_bufs)));
  }
  if (td->opfl_gxy_bufs == NULL) {
    CHECK_MEM_ERROR(cm, td->opfl_gxy_bufs,
                    avm_memalign(32, MAX_SB_SQUARE * 4 *
                                         sizeof(*td->opfl_gxy_bufs)));
  }
  if (td->opfl_dst_bufs == NULL) {
    CHECK_MEM_ERROR(cm, td->opfl_dst_bufs,
                    avm_memalign(32, MAX_SB_SQUARE * 2 *
                                         sizeof(*td->opfl_dst_bufs)));
  }
}

static AVM_INLINE void prepare_enc_workers(AV2_COMP *cpi, AVxWorkerHook hook,
                                           int num_workers) {
  AV2_COMMON *const cm = &cpi->common;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  const int zero_counts = frame_counts_are_zero(&cpi->counts);
  const int need_opfl_scratch = enc_worker_needs_opfl_scratch(cpi);
  AVxWorkerHook deferred_hook = NULL;
  if (zero_counts) {
    if (hook == enc_worker_hook)
      deferred_hook = enc_worker_hook_deferred_counts;
    else if (hook == enc_row_mt_worker_hook)
      deferred_hook = enc_row_mt_worker_hook_deferred_counts;
  }
  for (int i = num_workers - 1; i >= 0; i--) {
    AVxWorker *const worker = &mt_info->workers[i];
    EncWorkerData *const thread_data = &mt_info->tile_thr_data[i];

    worker->hook = hook;
    worker->data1 = thread_data;
    worker->data2 = (void *)(intptr_t)num_workers;

    thread_data->cpi = cpi;
    if (i == 0) {
      thread_data->td = &cpi->td;
    }

    thread_data->td->intrabc_used = 0;
    thread_data->td->deltaq_used = 0;

    // Before encoding a frame, copy the thread data from cpi.
    if (thread_data->td != &cpi->td) {
      // Keep the worker's inter-mode list resident across frames: it is large
      // (~1.4 MB) and each worker owns its own buffer.
      InterModesInfo *const worker_inter_modes_info =
          thread_data->td->mb.inter_modes_info;
      copy_enc_worker_mb(&thread_data->td->mb, &cpi->td.mb, cm);
      av2_bind_dv_costs(&thread_data->td->mb.mv_costs,
                        &thread_data->td->mb.dv_costs);
      thread_data->td->rd_counts = cpi->td.rd_counts;

      for (int x = 0; x < 2; x++) {
        // av2_get_block_hash_value() writes every entry it reads, so the
        // worker scratch buffers are write-only state: bind them directly.
        thread_data->td->mb.intrabc_hash_info.hash_value_buffer[x] =
            thread_data->td->hash_value_buffer[x];
      }
      thread_data->td->mb.mbmi_ext = thread_data->td->mbmi_ext;
      thread_data->td->mb.inter_modes_info = worker_inter_modes_info;

      // When MV cost updates are enabled during tile/row encoding, workers
      // mutate their own shell cost tables in av2_set_cost_upd_freq(). When
      // COST_UPD_OFF (e.g., default realtime mode), workers safely share
      // cpi->td's tables read-only with zero copying.
      if (cpi->oxcf.cost_upd_freq.mv != COST_UPD_OFF) {
        if (thread_data->td->nmv_joint_shell_cost == NULL) {
          CHECK_MEM_ERROR(
              cm, thread_data->td->nmv_joint_shell_cost,
              avm_calloc(NUM_MV_PRECISIONS,
                         sizeof(*thread_data->td->nmv_joint_shell_cost)));
        }
        thread_data->td->mb.mv_costs.nmv_joint_shell_cost =
            thread_data->td->nmv_joint_shell_cost;
        if (cpi->oxcf.cost_upd_freq.mv == COST_UPD_TILE) {
          const int mb_precision_set =
              av2_get_mv_precision_set(cm->features.fr_mv_precision);
          const PRECISION_SET *const precision_def =
              &av2_mv_precision_sets[mb_precision_set];
          for (int p = 0; p < precision_def->num_precisions; ++p) {
            const MvSubpelPrecision prec = precision_def->precision[p];
            memcpy(thread_data->td->nmv_joint_shell_cost[prec],
                   cpi->td.nmv_joint_shell_cost[prec],
                   sizeof(*thread_data->td->nmv_joint_shell_cost));
          }
        }
        av2_zero(thread_data->td->mb.mv_costs.dv_joint_shell_cost);
        if (cm->features.allow_intrabc) {
          av2_alloc_dv_joint_shell_cost(cm, thread_data->td);
          for (int p = 0; p < av2_intraBc_precision_sets.num_precisions; ++p) {
            const MvSubpelPrecision prec =
                av2_intraBc_precision_sets.precision[p];
            thread_data->td->mb.mv_costs.dv_joint_shell_cost[prec] =
                &thread_data->td->dv_joint_shell_cost[prec][0];
            if (cpi->oxcf.cost_upd_freq.mv == COST_UPD_TILE) {
              memcpy(thread_data->td->dv_joint_shell_cost[prec],
                     cpi->td.dv_joint_shell_cost[prec],
                     sizeof(*thread_data->td->dv_joint_shell_cost));
            }
          }
        } else {
          thread_data->td->mb.dv_costs.dv_joint_shell_cost = NULL;
        }
      }
    }
    thread_data->td->mb.palette_pixels = 0;
    if (cpi->oxcf.q_cfg.aq_mode == CYCLIC_REFRESH_AQ) {
      av2_init_cyclic_refresh_counters(&thread_data->td->mb);
    }

    if (thread_data->td == &cpi->td) {
      alloc_inter_modes_info_data(cm, &thread_data->td->mb);
    } else if (thread_data->td->mb.inter_modes_info == NULL &&
               !frame_is_intra_only(cm)) {
      CHECK_MEM_ERROR(cm, thread_data->td->mb.inter_modes_info,
                      (InterModesInfo *)avm_malloc(
                          sizeof(*thread_data->td->mb.inter_modes_info)));
    }
    if (thread_data->td->mb.inter_modes_info != NULL)
      thread_data->td->mb.inter_modes_info->num = 0;
    if (thread_data->td->counts != &cpi->counts) {
      if (deferred_hook != NULL) {
        worker->hook = deferred_hook;
      } else {
        memcpy(thread_data->td->counts, &cpi->counts, sizeof(cpi->counts));
      }
    }

    if (thread_data->td->sb_size != cpi->common.sb_size) {
      av2_free_sms_tree(thread_data->td);
      av2_setup_sms_tree(cpi, thread_data->td);
    }

    if (i > 0) {
      if (need_opfl_scratch) ensure_opfl_scratch(cpi, thread_data->td);
      av2_bind_plane_scratch_bufs(thread_data->td);
      thread_data->td->mb.winner_mode_stats =
          thread_data->td->winner_mode_stats;
      thread_data->td->mb.txfm_search_info.mb_rd_record =
          thread_data->td->mb_rd_record;
      memcpy(thread_data->td->winner_mode_stats, cpi->td.winner_mode_stats,
             MAX_WINNER_MODE_COUNT *
                 sizeof(*thread_data->td->winner_mode_stats));
      thread_data->td->mb.txfm_search_info.mb_rd_record->index_start = 0;
      thread_data->td->mb.txfm_search_info.mb_rd_record->num = 0;
      if (cpi->sf.tx_sf.use_tx_result_cache) {
        if (thread_data->td->tx_result_cache == NULL) {
          CHECK_MEM_ERROR(
              cm, thread_data->td->tx_result_cache,
              avm_calloc(1, sizeof(*thread_data->td->tx_result_cache)));
        }
        thread_data->td->mb.txfm_search_info.tx_result_cache =
            thread_data->td->tx_result_cache;
      } else {
        thread_data->td->mb.txfm_search_info.tx_result_cache = NULL;
      }
      thread_data->td->mb.palette_buffer = thread_data->td->palette_buffer;
      thread_data->td->mb.comp_rd_buffer = thread_data->td->comp_rd_buffer;
      thread_data->td->mb.tmp_conv_dst = thread_data->td->tmp_conv_dst;
      thread_data->td->mb.upsample_pred = thread_data->td->upsample_pred;
      thread_data->td->mb.coef_info = thread_data->td->coef_info;
      thread_data->td->mb.dqcoeff_buf = thread_data->td->dqcoeff_buf;
      // Temporary buffers used during the SMVR and OPFL processing.
      thread_data->td->mb.opfl_vxy_bufs = thread_data->td->opfl_vxy_bufs;
      thread_data->td->mb.opfl_gxy_bufs = thread_data->td->opfl_gxy_bufs;
      thread_data->td->mb.opfl_dst_bufs = thread_data->td->opfl_dst_bufs;
      thread_data->td->mb.tmp_pred_bufs = thread_data->td->tmp_pred_bufs;
      thread_data->td->mb.cctx_scratch = thread_data->td->cctx_scratch;
      thread_data->td->mb.cctx_recon = thread_data->td->cctx_recon;
      thread_data->td->mb.omvs_scratch = thread_data->td->omvs_scratch;
      thread_data->td->mb.resi_stat_eobs = thread_data->td->resi_stat_eobs;
      thread_data->td->mb.resi_stat_bobs = thread_data->td->resi_stat_bobs;
      thread_data->td->mb.resi_stat_txb_entropy_ctx =
          thread_data->td->resi_stat_txb_entropy_ctx;
      thread_data->td->mb.e_mbd.tmp_conv_dst = thread_data->td->mb.tmp_conv_dst;
      thread_data->td->mb.e_mbd.tmp_upsample_pred =
          thread_data->td->mb.upsample_pred;
      thread_data->td->mb.joint_mvd_pred.buf =
          thread_data->td->joint_mvd_pred_buf;
      thread_data->td->mb.joint_mvd_pred.num_filled = 0;
      // Temporary buffers used during the SMVR and OPFL processing.
      thread_data->td->mb.e_mbd.opfl_vxy_bufs =
          thread_data->td->mb.opfl_vxy_bufs;
      thread_data->td->mb.e_mbd.opfl_gxy_bufs =
          thread_data->td->mb.opfl_gxy_bufs;
      thread_data->td->mb.e_mbd.opfl_dst_bufs =
          thread_data->td->mb.opfl_dst_bufs;
    }
    // Each thread installs its own TIP unit cache (see encode_sb_row()), so a
    // worker's copy of cpi->td.mb must not carry the master thread's.
    thread_data->td->mb.tip_unit_hooks = NULL;
    av2_zero(thread_data->td->mb.e_mbd.ref_mv_bank);
    av2_zero(thread_data->td->mb.e_mbd.warp_param_bank);
  }
}

// First-pass workers read only the luma/UV source geometry, quantizer tables,
// MACROBLOCKD view, active MV precision cost table and the per-block skip map.
// The per-plane residual scratch, transform results and the multi-megabyte
// coding cost tables are private or unused in the lookahead stage.
static AVM_INLINE void copy_fp_worker_mv_costs(MvCosts *dst,
                                               const MvCosts *src,
                                               MvSubpelPrecision fr_precision) {
  dst->errorperbit = src->errorperbit;
  dst->sadperbit = src->sadperbit;
  copy_enc_worker_mv_costs(dst, src, fr_precision);
  // Full-pel LAP search evaluates entropy costs, including the small-vector
  // column price table and its memoisation slot for the active precision.
  const int mb_precision_set =
      fr_precision < MV_PRECISION_HALF_PEL
          ? 0
          : MV_PRECISION_ONE_EIGHTH_PEL - fr_precision;
  const PRECISION_SET *const precision_def =
      &av2_mv_precision_sets[mb_precision_set];
  for (int i = 0; i < precision_def->num_precisions; ++i) {
    const MvSubpelPrecision precision = precision_def->precision[i];
    memcpy(dst->short_col_mv_cost[precision], src->short_col_mv_cost[precision],
           sizeof(dst->short_col_mv_cost[precision]));
    memcpy(dst->small_cost_cache[precision], src->small_cost_cache[precision],
           sizeof(dst->small_cost_cache[precision]));
    dst->small_cost_gen[precision] = src->small_cost_gen[precision];
  }
}

static AVM_INLINE void copy_fp_worker_mb(MACROBLOCK *dst, const MACROBLOCK *src,
                                         ThreadData *td,
                                         const AV2_COMMON *cm) {
  for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
    dst->plane[plane].src = src->plane[plane].src;
    dst->plane[plane].quant_fp_QTX = src->plane[plane].quant_fp_QTX;
    dst->plane[plane].round_fp_QTX = src->plane[plane].round_fp_QTX;
    dst->plane[plane].quant_QTX = src->plane[plane].quant_QTX;
    dst->plane[plane].round_QTX = src->plane[plane].round_QTX;
    dst->plane[plane].quant_shift_QTX = src->plane[plane].quant_shift_QTX;
    dst->plane[plane].zbin_QTX = src->plane[plane].zbin_QTX;
    dst->plane[plane].dequant_QTX = src->plane[plane].dequant_QTX;
    if (td->firstpass_ctx != NULL) {
      dst->plane[plane].coeff = td->firstpass_ctx->coeff[plane];
      dst->plane[plane].qcoeff = td->firstpass_ctx->qcoeff[plane];
      dst->plane[plane].dqcoeff = td->firstpass_ctx->dqcoeff[plane];
      dst->plane[plane].eobs = td->firstpass_ctx->eobs[plane];
      dst->plane[plane].bobs = td->firstpass_ctx->bobs[plane];
      dst->plane[plane].txb_entropy_ctx =
          td->firstpass_ctx->txb_entropy_ctx[plane];
    }
  }
  dst->e_mbd = src->e_mbd;
  dst->mbmi_ext = td->mbmi_ext;
  dst->palette_buffer = td->palette_buffer;
  dst->comp_rd_buffer = td->comp_rd_buffer;
  dst->tmp_conv_dst = td->tmp_conv_dst;
  dst->opfl_vxy_bufs = td->opfl_vxy_bufs;
  dst->opfl_gxy_bufs = td->opfl_gxy_bufs;
  dst->opfl_dst_bufs = td->opfl_dst_bufs;
  dst->tmp_pred_bufs = td->tmp_pred_bufs;
  dst->upsample_pred = td->upsample_pred;
  dst->coef_info = td->coef_info;
  dst->e_mbd.tmp_conv_dst = dst->tmp_conv_dst;
  dst->e_mbd.tmp_upsample_pred = dst->upsample_pred;
  dst->e_mbd.opfl_vxy_bufs = dst->opfl_vxy_bufs;
  dst->e_mbd.opfl_gxy_bufs = dst->opfl_gxy_bufs;
  dst->e_mbd.opfl_dst_bufs = dst->opfl_dst_bufs;
  dst->qindex = src->qindex;
  dst->qindex_without_seg_delta = src->qindex_without_seg_delta;
  dst->delta_qindex = src->delta_qindex;
  dst->rdmult = src->rdmult;
  dst->mb_energy = src->mb_energy;
  dst->sb_energy_level = src->sb_energy_level;
  copy_fp_worker_mv_costs(&dst->mv_costs, &src->mv_costs,
                          cm->features.fr_mv_precision);
  av2_bind_dv_costs(&dst->mv_costs, &dst->dv_costs);
  dst->seg_skip_block = src->seg_skip_block;
  dst->mv_limits = src->mv_limits;
  dst->txfm_search_params = src->txfm_search_params;
  dst->txfm_search_info.skip_txfm = src->txfm_search_info.skip_txfm;
  memcpy(dst->txfm_search_info.blk_skip, src->txfm_search_info.blk_skip,
         sizeof(dst->txfm_search_info.blk_skip));
}

static AVM_INLINE int fp_use_full_worker_copy(void) {
  static int enabled = -1;
  if (enabled < 0) enabled = getenv("AV2_FP_FULL_MB_COPY") != NULL;
  return enabled;
}

static AVM_INLINE void fp_prepare_enc_workers(AV2_COMP *cpi, AVxWorkerHook hook,
                                              int num_workers) {
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  const AV2_COMMON *const cm = &cpi->common;
  const int full_copy = fp_use_full_worker_copy();
  for (int i = num_workers - 1; i >= 0; i--) {
    AVxWorker *const worker = &mt_info->workers[i];
    EncWorkerData *const thread_data = &mt_info->tile_thr_data[i];

    worker->hook = hook;
    worker->data1 = thread_data;
    worker->data2 = NULL;

    thread_data->cpi = cpi;
    if (i == 0) {
      thread_data->td = &cpi->td;
    }

    // Before encoding a frame, copy the thread data from cpi.
    if (thread_data->td != &cpi->td) {
      InterModesInfo *const worker_inter_modes_info =
          thread_data->td->mb.inter_modes_info;
      if (full_copy) {
        thread_data->td->mb = cpi->td.mb;
        av2_bind_dv_costs(&thread_data->td->mb.mv_costs,
                          &thread_data->td->mb.dv_costs);
      } else {
        if (thread_data->td->nmv_joint_shell_cost == NULL) {
          CHECK_MEM_ERROR(
              cm, thread_data->td->nmv_joint_shell_cost,
              avm_calloc(NUM_MV_PRECISIONS,
                         sizeof(*thread_data->td->nmv_joint_shell_cost)));
        }
        copy_fp_worker_mb(&thread_data->td->mb, &cpi->td.mb, thread_data->td,
                          cm);
        thread_data->td->mb.mv_costs.nmv_joint_shell_cost =
            thread_data->td->nmv_joint_shell_cost;
        const int mb_precision_set =
            av2_get_mv_precision_set(cm->features.fr_mv_precision);
        const PRECISION_SET *const precision_def =
            &av2_mv_precision_sets[mb_precision_set];
        for (int p = 0; p < precision_def->num_precisions; ++p) {
          const MvSubpelPrecision prec = precision_def->precision[p];
          memcpy(thread_data->td->nmv_joint_shell_cost[prec],
                 cpi->td.nmv_joint_shell_cost[prec],
                 sizeof(*thread_data->td->nmv_joint_shell_cost));
        }
      }
      thread_data->td->mb.inter_modes_info = worker_inter_modes_info;
    }

    if (i > 0) {
      av2_bind_plane_scratch_bufs(thread_data->td);
      thread_data->td->mb.winner_mode_stats = NULL;
      thread_data->td->mb.txfm_search_info.mb_rd_record = NULL;
      thread_data->td->mb.txfm_search_info.tx_result_cache = NULL;
      thread_data->td->mb.upsample_pred = thread_data->td->upsample_pred;
      thread_data->td->mb.cctx_scratch = thread_data->td->cctx_scratch;
      thread_data->td->mb.cctx_recon = thread_data->td->cctx_recon;
      thread_data->td->mb.omvs_scratch = thread_data->td->omvs_scratch;
      thread_data->td->mb.resi_stat_eobs = thread_data->td->resi_stat_eobs;
      thread_data->td->mb.resi_stat_bobs = thread_data->td->resi_stat_bobs;
      thread_data->td->mb.resi_stat_txb_entropy_ctx =
          thread_data->td->resi_stat_txb_entropy_ctx;
      thread_data->td->mb.e_mbd.tmp_upsample_pred =
          thread_data->td->mb.upsample_pred;
      thread_data->td->mb.joint_mvd_pred.buf =
          thread_data->td->joint_mvd_pred_buf;
      thread_data->td->mb.joint_mvd_pred.num_filled = 0;
    }
  }
}

// Computes the number of workers for row multi-threading of encoding stage
static AVM_INLINE int compute_num_enc_row_mt_workers(AV2_COMMON *const cm,
                                                     int max_threads) {
  TileInfo tile_info;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  int total_num_threads_row_mt = 0;
  for (int row = 0; row < tile_rows; row++) {
    for (int col = 0; col < tile_cols; col++) {
      av2_tile_init(&tile_info, cm, row, col);
      const int num_sb_rows_in_tile = av2_get_sb_rows_in_tile(cm, tile_info);
      const int num_sb_cols_in_tile = av2_get_sb_cols_in_tile(cm, tile_info);
      total_num_threads_row_mt +=
          AVMMIN((num_sb_cols_in_tile + 1) >> 1, num_sb_rows_in_tile);
    }
  }
  return AVMMIN(max_threads, total_num_threads_row_mt);
}

// Computes the number of workers for tile multi-threading of encoding stage
static AVM_INLINE int compute_num_enc_tile_mt_workers(AV2_COMMON *const cm,
                                                      int max_threads) {
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  return AVMMIN(max_threads, tile_cols * tile_rows);
}

// Computes the number of workers for encoding stage (row/tile multi-threading)
int av2_compute_num_enc_workers(AV2_COMP *cpi, int max_workers) {
  if (max_workers <= 1) return 1;
  if (cpi->oxcf.row_mt)
    return compute_num_enc_row_mt_workers(&cpi->common, max_workers);
  else
    return compute_num_enc_tile_mt_workers(&cpi->common, max_workers);
}

void av2_encode_tiles_mt(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  avm_thread_trace_set_context(1, (uint64_t)cm->current_frame.frame_number);
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  int num_workers = av2_compute_num_enc_workers(cpi, mt_info->num_workers);

  assert(IMPLIES(cpi->tile_data == NULL,
                 cpi->allocated_tiles < tile_cols * tile_rows));
  if (cpi->allocated_tiles < tile_cols * tile_rows) av2_alloc_tile_data(cpi);

  av2_init_tile_data(cpi);
  // Only run once to create threads and allocate thread data.
  if (mt_info->num_enc_workers == 0) {
    create_enc_workers(cpi, mt_info->num_workers);
  }
  num_workers = AVMMIN(num_workers, mt_info->num_enc_workers);
  prepare_enc_workers(cpi, enc_worker_hook, num_workers);
  TileMtCodingDispatch dispatch;
  dispatch.num_tiles = tile_cols * tile_rows;
  __atomic_store_n(&dispatch.next_index, 0, __ATOMIC_RELAXED);
  int64_t tile_work[MAX_TILE_ROWS * MAX_TILE_COLS];
  for (int t = 0; t < dispatch.num_tiles; t++) {
    dispatch.order[t] = t;
    tile_work[t] =
        tile_mt_predicted_work(&cpi->common, &cpi->tile_data[t], t);
  }
  for (int i = 1; i < dispatch.num_tiles; i++) {
    const int key_tile = dispatch.order[i];
    const int64_t key_work = tile_work[key_tile];
    int j = i;
    while (j > 0 && tile_work[dispatch.order[j - 1]] < key_work) {
      dispatch.order[j] = dispatch.order[j - 1];
      j--;
    }
    dispatch.order[j] = key_tile;
  }
  for (int i = 0; i < num_workers; i++)
    mt_info->workers[i].data2 = &dispatch;
  launch_enc_workers(&cpi->mt_info, num_workers);
  sync_enc_workers(&cpi->mt_info, cm, num_workers);
  accumulate_counters_enc_workers(cpi, num_workers);
}

// Accumulate frame counts. FRAME_COUNTS consist solely of 'unsigned int'
// members, so we treat it as an array, and sum over the whole length.
void av2_accumulate_frame_counts(FRAME_COUNTS *acc_counts,
                                 const FRAME_COUNTS *counts) {
  unsigned int *const acc = (unsigned int *)acc_counts;
  const unsigned int *const cnt = (const unsigned int *)counts;

  const unsigned int n_counts = sizeof(FRAME_COUNTS) / sizeof(unsigned int);

  for (unsigned int i = 0; i < n_counts; i++) acc[i] += cnt[i];
}

// Computes the maximum number of sb_rows for row multi-threading of encoding
// stage
static AVM_INLINE void compute_max_sb_rows_cols(AV2_COMP *cpi, int *max_sb_rows,
                                                int *max_sb_cols) {
  AV2_COMMON *const cm = &cpi->common;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  for (int row = 0; row < tile_rows; row++) {
    for (int col = 0; col < tile_cols; col++) {
      const int tile_index = row * cm->tiles.cols + col;
      TileInfo tile_info = cpi->tile_data[tile_index].tile_info;
      const int num_sb_rows_in_tile = av2_get_sb_rows_in_tile(cm, tile_info);
      const int num_sb_cols_in_tile = av2_get_sb_cols_in_tile(cm, tile_info);
      *max_sb_rows = AVMMAX(*max_sb_rows, num_sb_rows_in_tile);
      *max_sb_cols = AVMMAX(*max_sb_cols, num_sb_cols_in_tile);
    }
  }
}

// Computes the number of workers for firstpass stage (row/tile multi-threading)
int av2_fp_compute_num_enc_workers(AV2_COMP *cpi) {
  AV2_COMMON *cm = &cpi->common;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  int total_num_threads_row_mt = 0;
  TileInfo tile_info;

  if (cpi->oxcf.max_threads <= 1) return 1;

  for (int row = 0; row < tile_rows; row++) {
    for (int col = 0; col < tile_cols; col++) {
      av2_tile_init(&tile_info, cm, row, col);
      const int num_mb_rows_in_tile = av2_get_mb_rows_in_tile(tile_info);
      const int num_mb_cols_in_tile = av2_get_mb_cols_in_tile(tile_info);
      total_num_threads_row_mt +=
          AVMMIN((num_mb_cols_in_tile + 1) >> 1, num_mb_rows_in_tile);
    }
  }
  return AVMMIN(cpi->oxcf.max_threads, total_num_threads_row_mt);
}

// Computes the maximum number of mb_rows for row multi-threading of firstpass
// stage
static AVM_INLINE int fp_compute_max_mb_rows(
    const AV2_COMMON *const cm, const TileDataEnc *const tile_data) {
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  int max_mb_rows = 0;
  for (int row = 0; row < tile_rows; row++) {
    for (int col = 0; col < tile_cols; col++) {
      const int tile_index = row * cm->tiles.cols + col;
      TileInfo tile_info = tile_data[tile_index].tile_info;
      const int num_mb_rows_in_tile = av2_get_mb_rows_in_tile(tile_info);
      max_mb_rows = AVMMAX(max_mb_rows, num_mb_rows_in_tile);
    }
  }
  return max_mb_rows;
}

void av2_encode_tiles_row_mt(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  avm_thread_trace_set_context(2, (uint64_t)cm->current_frame.frame_number);
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &mt_info->enc_row_mt;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  int *thread_id_to_tile_id = enc_row_mt->thread_id_to_tile_id;
  int max_sb_rows = 0, max_sb_cols = 0;
  RowMtCodingDispatch dispatch;
  memset(&dispatch, 0, sizeof(dispatch));

  // TODO(ravi.chaudhary@ittiam.com): Currently the percentage of
  // post-processing stages in encoder is quiet low, so limiting the number of
  // threads to the theoretical limit in row-mt does not have much impact on
  // post-processing multi-threading stage. Need to revisit this when
  // post-processing time starts shooting up.
  int num_workers = av2_compute_num_enc_workers(cpi, mt_info->num_workers);

  assert(IMPLIES(cpi->tile_data == NULL,
                 cpi->allocated_tiles < tile_cols * tile_rows));
  if (cpi->allocated_tiles < tile_cols * tile_rows) {
    av2_row_mt_mem_dealloc(cpi);
    av2_alloc_tile_data(cpi);
  }

  av2_init_tile_data(cpi);

  compute_max_sb_rows_cols(cpi, &max_sb_rows, &max_sb_cols);

  const int cdf_update_mode = cpi->oxcf.algo_cfg.cdf_update_mode;
  const int required_cols = AVMMAX(0, max_sb_cols - 1);
  if (enc_row_mt->allocated_tile_cols != tile_cols ||
      enc_row_mt->allocated_tile_rows != tile_rows ||
      enc_row_mt->allocated_cdf_update_mode != cdf_update_mode ||
      max_sb_rows > enc_row_mt->allocated_rows ||
      (cdf_update_mode != 0 && required_cols > enc_row_mt->allocated_cols)) {
    av2_row_mt_mem_dealloc(cpi);
    row_mt_mem_alloc(cpi, max_sb_rows, max_sb_cols, cdf_update_mode);
  }

  for (int tile_row = 0; tile_row < tile_rows; tile_row++) {
    for (int tile_col = 0; tile_col < tile_cols; tile_col++) {
      int tile_index = tile_row * tile_cols + tile_col;
      TileDataEnc *const this_tile = &cpi->tile_data[tile_index];
      AV2EncRowMultiThreadSync *const row_mt_sync = &this_tile->row_mt_sync;

      // Reset every allocated slot, including rows newly re-exposed when a
      // frame grows back into retained capacity.
      for (int row = 0; row < row_mt_sync->rows; row++) {
        __atomic_store_n(row_mt_sync_finished_cols(row_mt_sync, row), -1,
                         __ATOMIC_RELAXED);
        *row_mt_sync_cached_safe_cols(row_mt_sync, row) = INT_MIN;
        __atomic_store_n(row_mt_sync_wait_threshold(row_mt_sync, row), 0,
                         __ATOMIC_RELAXED);
        __atomic_store_n(row_mt_sync_fallback_waiters(row_mt_sync, row), 0,
                         __ATOMIC_RELAXED);
      }
      row_mt_sync->next_mi_row = this_tile->tile_info.mi_row_start;
      row_mt_sync->num_threads_working = 0;
      if (this_tile->tile_info.mi_row_end > this_tile->tile_info.mi_row_start)
        dispatch.unissued_tiles[tile_index >> 6] |=
            (uint64_t)1 << (tile_index & 63);

      av2_inter_mode_data_init(this_tile);
      av2_zero_above_context(cm, &cpi->td.mb.e_mbd,
                             this_tile->tile_info.mi_col_start,
                             this_tile->tile_info.mi_col_end, tile_row);
    }
  }

  // Only run once to create threads and allocate thread data.
  if (mt_info->num_enc_workers == 0) {
    create_enc_workers(cpi, mt_info->num_workers);
  }
  num_workers = AVMMIN(num_workers, mt_info->num_enc_workers);
  num_workers =
      row_mt_active_worker_count(cm, cpi->tile_data, num_workers);
  prepare_enc_workers(cpi, enc_row_mt_worker_hook, num_workers);
  if (num_workers == 1 && tile_cols * tile_rows == 1) {
    EncWorkerData *const thread_data = &mt_info->tile_thr_data[0];
    const int ok = enc_row_mt_single_tile_worker(cpi, thread_data);
    mt_info->workers[0].had_error |= !ok;
  } else {
    memset(thread_id_to_tile_id, -1,
           sizeof(*thread_id_to_tile_id) * num_workers);
    assign_tile_to_thread_coding(cpi, thread_id_to_tile_id, num_workers);
    if (tile_cols * tile_rows > 1) {
      // Reserve one legal opening row per active worker before launch so the
      // first dispatch needs no job-mutex contention.
      for (int i = 0; i < num_workers; i++) {
        const int home_tile = thread_id_to_tile_id[i];
        TileDataEnc *const home = &cpi->tile_data[home_tile];
        AV2EncRowMultiThreadSync *const home_sync = &home->row_mt_sync;
        const int capacity = row_mt_tile_row_capacity(cm, &home->tile_info);
        int chosen_tile = home_tile;
        int chosen_mi_row = -1;
        const int got_home =
            home_sync->num_threads_working < capacity &&
            home_sync->next_mi_row < home->tile_info.mi_row_end &&
            get_next_job(home, &chosen_mi_row, cm->mib_size);
        if (got_home) {
          row_mt_retire_tile_if_exhausted(&dispatch, home_tile, home);
        } else {
          int frame_done = 0;
          chosen_mi_row = -1;
          switch_tile_and_get_next_job_dispatch(
              cm, cpi->tile_data, &chosen_tile, &chosen_mi_row, &frame_done, 0,
              &dispatch);
          if (frame_done) {
            chosen_tile = home_tile;
            if (home_sync->next_mi_row < home->tile_info.mi_row_end &&
                get_next_job(home, &chosen_mi_row, cm->mib_size))
              row_mt_retire_tile_if_exhausted(&dispatch, home_tile, home);
          }
        }
        assert(chosen_mi_row >= 0);
        dispatch.has_first_job[i] = 1;
        dispatch.first_tile_id[i] = chosen_tile;
        dispatch.first_mi_row[i] = chosen_mi_row;
        thread_id_to_tile_id[i] = chosen_tile;
      }
    }
    if (tile_cols * tile_rows == 1 && num_workers > 1) {
      TileDataEnc *const this_tile = &cpi->tile_data[0];
      const int sb_cols = av2_get_sb_cols_in_tile(cm, this_tile->tile_info);
      if (sb_cols >= 2 &&
          this_tile->tile_info.mi_row_start + cm->mib_size <=
              this_tile->tile_info.mi_row_end) {
        // Keep the synchronous caller on row zero: reserve it before any
        // auxiliary worker can fetch-add the opening ticket.
        __atomic_store_n(&this_tile->row_mt_sync.next_mi_row,
                         this_tile->tile_info.mi_row_start + cm->mib_size,
                         __ATOMIC_RELAXED);
        __atomic_store_n(&this_tile->row_mt_sync.num_threads_working, 1,
                         __ATOMIC_RELAXED);
        dispatch.has_first_job[0] = 1;
        dispatch.first_tile_id[0] = 0;
        dispatch.first_mi_row[0] = this_tile->tile_info.mi_row_start;
      }
    }
    for (int i = 0; i < num_workers; i++)
      mt_info->workers[i].data2 = &dispatch;
    launch_enc_workers(&cpi->mt_info, num_workers);
  }
  sync_enc_workers(&cpi->mt_info, cm, num_workers);
  if (tile_cols * tile_rows == 1 && num_workers > 1) {
    TileDataEnc *const this_tile = &cpi->tile_data[0];
    __atomic_store_n(&this_tile->row_mt_sync.next_mi_row,
                     this_tile->tile_info.mi_row_end, __ATOMIC_RELAXED);
    __atomic_store_n(&this_tile->row_mt_sync.num_threads_working, 0,
                     __ATOMIC_RELAXED);
  }
  accumulate_counters_enc_workers(cpi, num_workers);
}

void av2_fp_encode_tiles_row_mt(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &mt_info->enc_row_mt;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  int *thread_id_to_tile_id = enc_row_mt->thread_id_to_tile_id;
  int num_workers = 0;
  int max_mb_rows = 0;

  assert(IMPLIES(cpi->tile_data == NULL,
                 cpi->allocated_tiles < tile_cols * tile_rows));
  if (cpi->allocated_tiles < tile_cols * tile_rows) {
    av2_row_mt_mem_dealloc(cpi);
    av2_alloc_tile_data(cpi);
  }

  av2_init_tile_data(cpi);

  max_mb_rows = fp_compute_max_mb_rows(cm, cpi->tile_data);

  // TODO(ravi.chaudhary@ittiam.com): Currently the percentage of
  // post-processing stages in encoder is quiet low, so limiting the number of
  // threads to the theoretical limit in row-mt does not have much impact on
  // post-processing multi-threading stage. Need to revisit this when
  // post-processing time starts shooting up.
  num_workers = av2_fp_compute_num_enc_workers(cpi);

  if (enc_row_mt->allocated_tile_cols != tile_cols ||
      enc_row_mt->allocated_tile_rows != tile_rows ||
      enc_row_mt->allocated_cdf_update_mode != 0 ||
      max_mb_rows > enc_row_mt->allocated_rows) {
    av2_row_mt_mem_dealloc(cpi);
    row_mt_mem_alloc(cpi, max_mb_rows, -1, 0);
  }

  memset(thread_id_to_tile_id, -1,
         sizeof(*thread_id_to_tile_id) * MAX_NUM_THREADS);

  for (int tile_row = 0; tile_row < tile_rows; tile_row++) {
    for (int tile_col = 0; tile_col < tile_cols; tile_col++) {
      int tile_index = tile_row * tile_cols + tile_col;
      TileDataEnc *const this_tile = &cpi->tile_data[tile_index];
      AV2EncRowMultiThreadSync *const row_mt_sync = &this_tile->row_mt_sync;

      // Initialize num_finished_cols to -1 and clear cached frontiers and wait
      // thresholds for every allocated slot.
      for (int row = 0; row < row_mt_sync->rows; row++) {
        __atomic_store_n(row_mt_sync_finished_cols(row_mt_sync, row), -1,
                         __ATOMIC_RELAXED);
        *row_mt_sync_cached_safe_cols(row_mt_sync, row) = INT_MIN;
        __atomic_store_n(row_mt_sync_wait_threshold(row_mt_sync, row), 0,
                         __ATOMIC_RELAXED);
        __atomic_store_n(row_mt_sync_fallback_waiters(row_mt_sync, row), 0,
                         __ATOMIC_RELAXED);
      }
      row_mt_sync->next_mi_row = this_tile->tile_info.mi_row_start;
      row_mt_sync->num_threads_working = 0;
    }
  }

  num_workers = AVMMIN(num_workers, mt_info->num_workers);
  cpi->firstpass_data.fp_live_workers = num_workers;
  // Only run once to create threads and allocate thread data.
  if (mt_info->num_fp_workers < num_workers)
    fp_create_enc_workers(cpi, num_workers);
  const int cycle_dispatch =
      tile_cols == 1 && tile_rows == 1 && num_workers > 1 &&
      av2_get_mb_rows_in_tile(cpi->tile_data[0].tile_info) >=
          2 * num_workers;
  cpi->firstpass_data.fp_cycle_team_size =
      cycle_dispatch ? num_workers : 0;
  if (!cycle_dispatch) {
    assign_tile_to_thread(thread_id_to_tile_id, tile_cols * tile_rows,
                          num_workers);
  }
  fp_prepare_enc_workers(cpi,
                         cycle_dispatch ? fp_enc_row_mt_cycle_worker_hook
                                        : fp_enc_row_mt_worker_hook,
                         num_workers);
  launch_enc_workers(&cpi->mt_info, num_workers);
  sync_enc_workers(&cpi->mt_info, cm, num_workers);
  {
    const int64_t *const slot_sums =
        cpi->firstpass_data.slot_raw_motion_err_sum;
    int64_t raw_motion_err_sum = 0;
    for (int i = 0; i < num_workers; ++i) {
      raw_motion_err_sum += slot_sums[i * FP_RAW_SUM_STRIDE];
    }
    cpi->firstpass_data.raw_motion_err_sum = raw_motion_err_sum;
  }
  if (cycle_dispatch) {
    // The fixed-cycle hooks do not touch the shared row queue; leave the same
    // post-join cursor and occupancy as the shared-queue hook.
    TileDataEnc *const this_tile = &cpi->tile_data[0];
    this_tile->row_mt_sync.next_mi_row = this_tile->tile_info.mi_row_end;
    this_tile->row_mt_sync.num_threads_working = 0;
    cpi->firstpass_data.fp_cycle_team_size = 0;
  }
}

// Per-edge publication records: each row owns a 128-byte aligned record
// holding its completion counter and its wait threshold, so independent
// producer/consumer pairs do not invalidate neighbouring rows' cache lines.
// The shared next-row ticket lives in its own trailing 128-byte record.
#define TPL_SYNC_RECORD_STRIDE_BYTES 128
#define TPL_SYNC_RECORD_STRIDE_INTS \
  (TPL_SYNC_RECORD_STRIDE_BYTES / (int)sizeof(int))
static AVM_INLINE int *tpl_row_progress(AV2TplRowMultiThreadSync *tpl_sync,
                                        int row) {
  return &tpl_sync->num_finished_cols[row * TPL_SYNC_RECORD_STRIDE_INTS];
}

static AVM_INLINE int *tpl_row_waiter_need(
    AV2TplRowMultiThreadSync *tpl_sync, int row) {
  return tpl_row_progress(tpl_sync, row) + 1;
}

static AVM_INLINE int *tpl_row_fallback_waiters(
    AV2TplRowMultiThreadSync *tpl_sync, int row) {
  return tpl_row_progress(tpl_sync, row) + 2;
}

// Target amount of TPL block work for each launched worker lane; very short or
// cheap frames keep fewer lanes instead of paying worker preparation cost.
#define TPL_MIN_BLOCKS_PER_WORKER 8
static AVM_INLINE int *tpl_next_row_ticket(
    AV2TplRowMultiThreadSync *tpl_sync) {
  return &tpl_sync->num_finished_cols[tpl_sync->rows *
                                      TPL_SYNC_RECORD_STRIDE_INTS];
}

void av2_tpl_row_mt_sync_read_dummy(AV2TplRowMultiThreadSync *tpl_mt_sync,
                                    int r, int c) {
  (void)tpl_mt_sync;
  (void)r;
  (void)c;
  return;
}

void av2_tpl_row_mt_sync_write_dummy(AV2TplRowMultiThreadSync *tpl_mt_sync,
                                     int r, int c, int cols) {
  (void)tpl_mt_sync;
  (void)r;
  (void)c;
  (void)cols;
  return;
}

// Last progress value published by row r-1, read after a blocking acquire so
// the consumer can cache how far the predecessor is known to be complete.
int av2_tpl_row_mt_sync_progress(AV2TplRowMultiThreadSync *tpl_row_mt_sync,
                                 int r) {
#if CONFIG_MULTITHREAD
  if (r <= 0 || tpl_row_mt_sync->num_finished_cols == NULL) return INT_MAX;
  return __atomic_load_n(tpl_row_progress(tpl_row_mt_sync, r - 1),
                         __ATOMIC_ACQUIRE);
#else
  (void)tpl_row_mt_sync;
  (void)r;
  return INT_MAX;
#endif
}

void av2_tpl_row_mt_sync_read(AV2TplRowMultiThreadSync *tpl_row_mt_sync, int r,
                              int c) {
#if CONFIG_MULTITHREAD
  const int nsync = tpl_row_mt_sync->sync_range;

  if (r) {
    const int need = c + nsync;
    int *const num_finished_cols = tpl_row_progress(tpl_row_mt_sync, r - 1);
    int *const waiter_need = tpl_row_waiter_need(tpl_row_mt_sync, r - 1);
    // Progress is published with a release store before the writer signals,
    // so an acquire load can usually skip both registration and sleeping.
    if (__atomic_load_n(num_finished_cols, __ATOMIC_ACQUIRE) >= need) return;
#if defined(ROW_MT_HAS_OS_SYNC_WAIT)
    if (__builtin_available(macOS 14.4, *)) {
      // Register the need before rechecking progress. Together with the
      // sequential-consistency store of progress and load of waiter_need in
      // the writer, this handshake guarantees the writer either observes the
      // registered threshold after publication or the reader observes progress.
      const int cur_need = __atomic_load_n(waiter_need, __ATOMIC_RELAXED);
      if (need < cur_need)
        __atomic_store_n(waiter_need, need, __ATOMIC_SEQ_CST);
      int finished = __atomic_load_n(num_finished_cols, __ATOMIC_SEQ_CST);
      if (finished >= need) {
        __atomic_store_n(waiter_need, INT_MAX, __ATOMIC_SEQ_CST);
        return;
      }
      int fell_back = 0;
      for (;;) {
        if (finished >= need) break;
        // Park atomically on the observed progress word: if the producer
        // publishes a newer value before this thread sleeps, the kernel
        // compare-and-wait returns immediately instead of blocking.
        if (os_sync_wait_on_address((void *)num_finished_cols,
                                    (uint64_t)(uint32_t)finished,
                                    sizeof(*num_finished_cols),
                                    OS_SYNC_WAIT_ON_ADDRESS_NONE) < 0 &&
            (errno == EINVAL || errno == ENOSYS)) {
          fell_back = 1;
          break;
        }
        finished = __atomic_load_n(num_finished_cols, __ATOMIC_SEQ_CST);
      }
      if (!fell_back) {
        __atomic_store_n(waiter_need, INT_MAX, __ATOMIC_SEQ_CST);
        return;
      }
    }
#endif
    pthread_mutex_t *const mutex = &tpl_row_mt_sync->mutex_[r - 1];
    pthread_mutex_lock(mutex);
    int *const fallback_waiters =
        tpl_row_fallback_waiters(tpl_row_mt_sync, r - 1);
    __atomic_fetch_add(fallback_waiters, 1, __ATOMIC_SEQ_CST);
    for (;;) {
      if (__atomic_load_n(num_finished_cols, __ATOMIC_SEQ_CST) >= need) break;
      int cur_need = __atomic_load_n(waiter_need, __ATOMIC_RELAXED);
      if (need < cur_need)
        __atomic_store_n(waiter_need, need, __ATOMIC_SEQ_CST);
      // Close the race with a writer that published progress before this
      // waiter was registered.
      if (__atomic_load_n(num_finished_cols, __ATOMIC_SEQ_CST) >= need) break;
      pthread_cond_wait(&tpl_row_mt_sync->cond_[r - 1], mutex);
    }
    __atomic_store_n(waiter_need, INT_MAX, __ATOMIC_SEQ_CST);
    __atomic_fetch_sub(fallback_waiters, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(mutex);
  }
#else
  (void)tpl_row_mt_sync;
  (void)r;
  (void)c;
#endif  // CONFIG_MULTITHREAD
}

void av2_tpl_row_mt_sync_write(AV2TplRowMultiThreadSync *tpl_row_mt_sync, int r,
                               int c, int cols) {
#if CONFIG_MULTITHREAD
  // The final actual block row has no successor consumer: every publication
  // from it is unobserved.
  if (r >= tpl_row_mt_sync->rows - 1) return;
  const int nsync = tpl_row_mt_sync->sync_range;
  int cur;
  // Only publish when there are enough encoded blocks for the next row.
  int sig = 1;

  if (c < cols - 1) {
    cur = c;
    if (c % nsync) sig = 0;
  } else {
    cur = cols + nsync;
  }

  if (sig) {
    // A nonterminal progress value below the smallest need any consumer can
    // register (0 + nsync) cannot release a waiter. Terminal coverage still
    // publishes above on every predecessor row, including one-column frames.
    if (c < cols - 1 && cur < nsync) return;
    int *const num_finished_cols = tpl_row_progress(tpl_row_mt_sync, r);
    int *const waiter_need = tpl_row_waiter_need(tpl_row_mt_sync, r);
    __atomic_store_n(num_finished_cols, cur, __ATOMIC_SEQ_CST);
    const int need = __atomic_load_n(waiter_need, __ATOMIC_SEQ_CST);
    // Terminal progress cur = cols + nsync exceeds every legal registered
    // need (at most cols - 1 + nsync), so the registered-need test alone
    // suffices on the last column as well. Only wake when a waiter is
    // actually registered and its need is covered.
    if (need <= cur) {
#if defined(ROW_MT_HAS_OS_SYNC_WAIT)
      if (__builtin_available(macOS 14.4, *)) {
        // Notify a successor parked on the progress word after publication.
        // A reader that has not entered the kernel wait yet will observe either
        // the threshold handshake or the changed word and retry immediately.
        (void)os_sync_wake_by_address_all(num_finished_cols,
                                          sizeof(*num_finished_cols),
                                          OS_SYNC_WAKE_BY_ADDRESS_NONE);
        if (__atomic_load_n(tpl_row_fallback_waiters(tpl_row_mt_sync, r),
                            __ATOMIC_SEQ_CST) != 0) {
          pthread_mutex_lock(&tpl_row_mt_sync->mutex_[r]);
          __atomic_store_n(waiter_need, INT_MAX, __ATOMIC_SEQ_CST);
          pthread_cond_broadcast(&tpl_row_mt_sync->cond_[r]);
          pthread_mutex_unlock(&tpl_row_mt_sync->mutex_[r]);
        }
      } else
#endif
      {
        pthread_mutex_lock(&tpl_row_mt_sync->mutex_[r]);
        __atomic_store_n(waiter_need, INT_MAX, __ATOMIC_SEQ_CST);
        pthread_cond_broadcast(&tpl_row_mt_sync->cond_[r]);
        pthread_mutex_unlock(&tpl_row_mt_sync->mutex_[r]);
      }
    }
  }
#else
  (void)tpl_row_mt_sync;
  (void)r;
  (void)c;
  (void)cols;
#endif  // CONFIG_MULTITHREAD
}

// Runs the ticket loop for one dispenser frame on the calling worker's thread
// data. Used both for per-frame launches and for the persistent group job.
static int tpl_worker_run_rows(EncWorkerData *thread_data) {
  AV2_COMP *cpi = thread_data->cpi;
  AV2_COMMON *cm = &cpi->common;
  MACROBLOCK *x = &thread_data->td->mb;
  MACROBLOCKD *xd = &x->e_mbd;
  CommonModeInfoParams *mi_params = &cm->mi_params;
  BLOCK_SIZE bsize = convert_length_to_bsize(cpi->tpl_data.tpl_bsize_1d);
  TX_SIZE tx_size = max_txsize_lookup[bsize];
  int mi_height = mi_size_high[bsize];
  AV2TplRowMultiThreadSync *const tpl_sync = &cpi->tpl_data.tpl_mt_sync;
  for (;;) {
    const int tpl_row =
        __atomic_fetch_add(tpl_next_row_ticket(tpl_sync), 1, __ATOMIC_RELAXED);
    const int mi_row = tpl_row * mi_height;
    if (mi_row >= mi_params->mi_rows) break;
    // Motion estimation row boundary
    av2_set_mv_row_limits(mi_params, &x->mv_limits, mi_row, mi_height,
                          cpi->oxcf.border_in_pixels);
    xd->mb_to_top_edge = -GET_MV_SUBPEL(mi_row * MI_SIZE);
    xd->mb_to_bottom_edge =
        GET_MV_SUBPEL((mi_params->mi_rows - mi_height - mi_row) * MI_SIZE);
    av2_mc_flow_dispenser_row(cpi, x, mi_row, bsize, tx_size);
  }
  return 1;
}

// Each worker calls tpl_worker_hook() and computes the tpl data.
static int tpl_worker_hook(void *arg1, void *unused) {
  (void)unused;
  return tpl_worker_run_rows((EncWorkerData *)arg1);
}

// Deallocate tpl synchronization related mutex and data.
void av2_tpl_dealloc(AV2TplRowMultiThreadSync *tpl_sync) {
  assert(tpl_sync != NULL);

#if CONFIG_MULTITHREAD
  if (tpl_sync->mutex_ != NULL) {
    for (int i = 0; i < tpl_sync->rows; ++i)
      pthread_mutex_destroy(&tpl_sync->mutex_[i]);
    avm_free(tpl_sync->mutex_);
  }
  if (tpl_sync->cond_ != NULL) {
    for (int i = 0; i < tpl_sync->rows; ++i)
      pthread_cond_destroy(&tpl_sync->cond_[i]);
    avm_free(tpl_sync->cond_);
  }
#endif  // CONFIG_MULTITHREAD

  avm_free(tpl_sync->num_finished_cols);
  // clear the structure as the source of this call may be a resize in which
  // case this call will be followed by an _alloc() which may fail.
  av2_zero(*tpl_sync);
}

// Allocate memory for tpl row synchronization.
void av2_tpl_alloc(AV2TplRowMultiThreadSync *tpl_sync, AV2_COMMON *cm,
                   int mb_rows) {
  tpl_sync->rows = mb_rows;
#if CONFIG_MULTITHREAD
  {
    CHECK_MEM_ERROR(cm, tpl_sync->mutex_,
                    avm_malloc(sizeof(*tpl_sync->mutex_) * mb_rows));
    if (tpl_sync->mutex_) {
      for (int i = 0; i < mb_rows; ++i)
        pthread_mutex_init(&tpl_sync->mutex_[i], NULL);
    }

    CHECK_MEM_ERROR(cm, tpl_sync->cond_,
                    avm_malloc(sizeof(*tpl_sync->cond_) * mb_rows));
    if (tpl_sync->cond_) {
      for (int i = 0; i < mb_rows; ++i)
        pthread_cond_init(&tpl_sync->cond_[i], NULL);
    }
  }
#endif  // CONFIG_MULTITHREAD
  CHECK_MEM_ERROR(
      cm, tpl_sync->num_finished_cols,
      (int *)avm_memalign(TPL_SYNC_RECORD_STRIDE_BYTES,
                          sizeof(*tpl_sync->num_finished_cols) *
                              TPL_SYNC_RECORD_STRIDE_INTS * (mb_rows + 1)));

  // Set up nsync.
  tpl_sync->sync_range = 1;
}

static AVM_INLINE void copy_tpl_worker_mv_costs(
    MvCosts *dst, const MvCosts *src, MvSubpelPrecision fr_precision,
    MvJointShellCost *nmv_buf) {
  dst->errorperbit = src->errorperbit;
  dst->sadperbit = src->sadperbit;
  dst->nmv_joint_shell_cost = nmv_buf;
  memcpy(dst->nmv_joint_shell_cost[fr_precision],
         src->nmv_joint_shell_cost[fr_precision],
         sizeof(dst->nmv_joint_shell_cost[fr_precision]));
  memcpy(dst->col_mv_greater_flags_costs, src->col_mv_greater_flags_costs,
         sizeof(dst->col_mv_greater_flags_costs));
  memcpy(dst->col_mv_index_cost, src->col_mv_index_cost,
         sizeof(dst->col_mv_index_cost));
  memcpy(dst->amvd_index_mag_cost, src->amvd_index_mag_cost,
         sizeof(dst->amvd_index_mag_cost));
  memcpy(dst->amvd_index_sign_cost, src->amvd_index_sign_cost,
         sizeof(dst->amvd_index_sign_cost));
  memcpy(dst->nmv_sign_cost, src->nmv_sign_cost, sizeof(dst->nmv_sign_cost));
  memcpy(dst->nmv_sign_cost_grid, src->nmv_sign_cost_grid,
         sizeof(dst->nmv_sign_cost_grid));
  memcpy(dst->shell_cost_ctx, src->shell_cost_ctx,
         sizeof(dst->shell_cost_ctx));
  memcpy(dst->shell_cost_valid, src->shell_cost_valid,
         sizeof(dst->shell_cost_valid));
}

// TPL workers only read the luma plane geometry, quantizer descriptors and
// the active motion-vector precision, so avoid copying the whole MACROBLOCK
// (including its 10 MB of coding cost tables and scratch buffers) per frame.
static AVM_INLINE void copy_tpl_worker_mb(MACROBLOCK *dst,
                                          const MACROBLOCK *src,
                                          const AV2_COMMON *cm,
                                          ThreadData *td) {
  for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
    dst->plane[plane].src = src->plane[plane].src;
    dst->plane[plane].quant_fp_QTX = src->plane[plane].quant_fp_QTX;
    dst->plane[plane].round_fp_QTX = src->plane[plane].round_fp_QTX;
    dst->plane[plane].quant_QTX = src->plane[plane].quant_QTX;
    dst->plane[plane].round_QTX = src->plane[plane].round_QTX;
    dst->plane[plane].quant_shift_QTX = src->plane[plane].quant_shift_QTX;
    dst->plane[plane].zbin_QTX = src->plane[plane].zbin_QTX;
    dst->plane[plane].dequant_QTX = src->plane[plane].dequant_QTX;
  }
  dst->e_mbd = src->e_mbd;
  dst->mv_limits = src->mv_limits;
  copy_tpl_worker_mv_costs(&dst->mv_costs, &src->mv_costs,
                           cm->features.fr_mv_precision,
                           td->nmv_joint_shell_cost);
  dst->qindex = src->qindex;
  dst->qindex_without_seg_delta = src->qindex_without_seg_delta;
  dst->delta_qindex = src->delta_qindex;
  dst->rdmult = src->rdmult;
}

// Refresh the worker-local copies of the mutable per-frame TPL state.
static AVM_INLINE void refresh_tpl_workers(AV2_COMP *cpi, int num_workers) {
  AV2_COMMON *const cm = &cpi->common;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  for (int i = num_workers - 1; i >= 0; i--) {
    EncWorkerData *thread_data = &mt_info->tile_thr_data[i];
    thread_data->cpi = cpi;
    if (i == 0) {
      thread_data->td = &cpi->td;
    }

    // Before encoding a frame, copy the thread data from cpi.
    if (thread_data->td != &cpi->td) {
      InterModesInfo *const worker_inter_modes_info =
          thread_data->td->mb.inter_modes_info;
      if (thread_data->td->nmv_joint_shell_cost == NULL) {
        CHECK_MEM_ERROR(
            cm, thread_data->td->nmv_joint_shell_cost,
            avm_calloc(NUM_MV_PRECISIONS,
                       sizeof(*thread_data->td->nmv_joint_shell_cost)));
      }
      copy_tpl_worker_mb(&thread_data->td->mb, &cpi->td.mb, &cpi->common,
                         thread_data->td);
      av2_bind_dv_costs(&thread_data->td->mb.mv_costs,
                        &thread_data->td->mb.dv_costs);
      thread_data->td->mb.mbmi_ext = thread_data->td->mbmi_ext;
      thread_data->td->mb.inter_modes_info = worker_inter_modes_info;
    }

    if (i > 0) {
      av2_bind_plane_scratch_bufs(thread_data->td);
      thread_data->td->mb.winner_mode_stats = NULL;
      thread_data->td->mb.txfm_search_info.mb_rd_record = NULL;
      thread_data->td->mb.txfm_search_info.tx_result_cache = NULL;
      thread_data->td->mb.upsample_pred = thread_data->td->upsample_pred;
      thread_data->td->mb.cctx_scratch = thread_data->td->cctx_scratch;
      thread_data->td->mb.cctx_recon = thread_data->td->cctx_recon;
      thread_data->td->mb.omvs_scratch = thread_data->td->omvs_scratch;
      thread_data->td->mb.resi_stat_eobs = thread_data->td->resi_stat_eobs;
      thread_data->td->mb.resi_stat_bobs = thread_data->td->resi_stat_bobs;
      thread_data->td->mb.resi_stat_txb_entropy_ctx =
          thread_data->td->resi_stat_txb_entropy_ctx;
      thread_data->td->mb.e_mbd.tmp_upsample_pred =
          thread_data->td->mb.upsample_pred;
      thread_data->td->mb.joint_mvd_pred.buf =
          thread_data->td->joint_mvd_pred_buf;
      thread_data->td->mb.joint_mvd_pred.num_filled = 0;
    }
  }
}

// Each worker is prepared by assigning the hook function and individual thread
// data.
static AVM_INLINE void prepare_tpl_workers(AV2_COMP *cpi, AVxWorkerHook hook,
                                           int num_workers) {
  MultiThreadInfo *mt_info = &cpi->mt_info;
  for (int i = num_workers - 1; i >= 0; i--) {
    AVxWorker *worker = &mt_info->workers[i];
    EncWorkerData *thread_data = &mt_info->tile_thr_data[i];

    worker->hook = hook;
    worker->data1 = thread_data;
    worker->data2 = NULL;
    thread_data->cpi = cpi;
    if (i == 0) {
      thread_data->td = &cpi->td;
    }

    // Before encoding a frame, copy the thread data from cpi.
    if (thread_data->td != &cpi->td) {
      thread_data->td->mb = cpi->td.mb;
      thread_data->td->mb.mbmi_ext = thread_data->td->mbmi_ext;
    }

    if (i > 0) {
      av2_bind_plane_scratch_bufs(thread_data->td);
      thread_data->td->mb.winner_mode_stats = NULL;
      thread_data->td->mb.txfm_search_info.mb_rd_record = NULL;
      thread_data->td->mb.txfm_search_info.tx_result_cache = NULL;
      thread_data->td->mb.upsample_pred = thread_data->td->upsample_pred;
      thread_data->td->mb.cctx_scratch = thread_data->td->cctx_scratch;
      thread_data->td->mb.cctx_recon = thread_data->td->cctx_recon;
      thread_data->td->mb.omvs_scratch = thread_data->td->omvs_scratch;
      thread_data->td->mb.resi_stat_eobs = thread_data->td->resi_stat_eobs;
      thread_data->td->mb.resi_stat_bobs = thread_data->td->resi_stat_bobs;
      thread_data->td->mb.resi_stat_txb_entropy_ctx =
          thread_data->td->resi_stat_txb_entropy_ctx;
      thread_data->td->mb.e_mbd.tmp_upsample_pred =
          thread_data->td->mb.upsample_pred;
      thread_data->td->mb.joint_mvd_pred.buf =
          thread_data->td->joint_mvd_pred_buf;
      thread_data->td->mb.joint_mvd_pred.num_filled = 0;
    }
  }
  refresh_tpl_workers(cpi, num_workers);
}

// Computes num_workers for tpl multi-threading from the live 16x16 dependency
// grid rather than the tile/SB coding grid. Rows advance behind the
// upper-right lead, so at most ceil(cols / (sync_range + 1)) rows can make
// progress concurrently; short cheap frames also need a minimum amount of work
// per launched lane. The result never exceeds the initialized worker slots or
// the requested thread ceiling.
static AVM_INLINE int compute_num_tpl_workers(AV2_COMP *cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  const MultiThreadInfo *const mt_info = &cpi->mt_info;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const BLOCK_SIZE bsize =
      convert_length_to_bsize(cpi->tpl_data.tpl_bsize_1d);
  const int mi_height = mi_size_high[bsize];
  const int mi_width = mi_size_wide[bsize];
  const int tpl_rows =
      (mi_params->mi_rows + mi_height - 1) / mi_height;
  const int tpl_cols =
      (mi_params->mi_cols + mi_width - 1) / mi_width;
  if (tpl_rows <= 1 || tpl_cols <= 0) return 1;

  const int nsync = cpi->tpl_data.tpl_mt_sync.sync_range > 0
                        ? cpi->tpl_data.tpl_mt_sync.sync_range
                        : 1;
  int useful = (tpl_cols + nsync) / (nsync + 1);
  if (useful < 1) useful = 1;
  if (tpl_rows < useful) useful = tpl_rows;

  // Short/cheap frames do not amortize preparing and launching extra lanes.
  const int total_blocks = tpl_rows * tpl_cols;
  const int by_work = (total_blocks + TPL_MIN_BLOCKS_PER_WORKER - 1) /
                      TPL_MIN_BLOCKS_PER_WORKER;
  if (by_work < useful) useful = by_work;

  int ceiling = cpi->oxcf.max_threads;
  if (mt_info->num_workers > 0 && mt_info->num_workers < ceiling)
    ceiling = mt_info->num_workers;
  if (mt_info->num_enc_workers > 0 && mt_info->num_enc_workers < ceiling)
    ceiling = mt_info->num_enc_workers;
  if (ceiling < 1) ceiling = 1;
  const int workers = AVMMIN(useful, ceiling);
  return workers < 1 ? 1 : workers;
}

// Implements multi-threading for tpl.
void av2_mc_flow_dispenser_mt(AV2_COMP *cpi) {
  AV2_COMMON *cm = &cpi->common;
  avm_thread_trace_set_context(3, (uint64_t)cm->current_frame.frame_number);
  CommonModeInfoParams *mi_params = &cm->mi_params;
  MultiThreadInfo *mt_info = &cpi->mt_info;
  TplParams *tpl_data = &cpi->tpl_data;
  AV2TplRowMultiThreadSync *tpl_sync = &tpl_data->tpl_mt_sync;
  int mb_rows = mi_params->mb_rows;
  int num_workers = compute_num_tpl_workers(cpi);

  if (mt_info->num_enc_workers == 0)
    create_enc_workers(cpi, mt_info->num_workers);
  num_workers = AVMMIN(num_workers, mt_info->num_enc_workers);

  if (mb_rows != tpl_sync->rows) {
    av2_tpl_dealloc(tpl_sync);
    av2_tpl_alloc(tpl_sync, cm, mb_rows);
  }
  tpl_sync->num_threads_working = num_workers;

  // Initialize each row's progress counter to -1 and its wait threshold to
  // INT_MAX; the ticket record follows the row records.
  for (int row = 0; row < mb_rows; ++row) {
    __atomic_store_n(tpl_row_progress(tpl_sync, row), -1, __ATOMIC_RELAXED);
    __atomic_store_n(tpl_row_waiter_need(tpl_sync, row), INT_MAX,
                     __ATOMIC_RELAXED);
    __atomic_store_n(tpl_row_fallback_waiters(tpl_sync, row), 0,
                     __ATOMIC_RELAXED);
  }
  __atomic_store_n(tpl_next_row_ticket(tpl_sync), 0, __ATOMIC_RELAXED);

  prepare_tpl_workers(cpi, tpl_worker_hook, num_workers);
  launch_enc_workers(&cpi->mt_info, num_workers);
  sync_enc_workers(&cpi->mt_info, cm, num_workers);
}

// Run an auxiliary TPL job on the already-created coding worker team. The
// caller's hook receives EncWorkerData as arg1 and job as arg2, and must
// return 1. The caller is responsible for ensuring workers exist.
void av2_tpl_run_aux_job(AV2_COMP *cpi, AVxWorkerHook hook, void *job,
                         int num_workers) {
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  if (num_workers <= 1) {
    AVxWorker *const worker = &mt_info->workers[0];
    worker->hook = hook;
    worker->data1 = &mt_info->tile_thr_data[0];
    worker->data2 = job;
    launch_enc_workers(mt_info, 1);
    sync_enc_workers(mt_info, &cpi->common, 1);
    return;
  }
  for (int i = num_workers - 1; i >= 0; i--) {
    AVxWorker *const worker = &mt_info->workers[i];
    worker->hook = hook;
    worker->data1 = &mt_info->tile_thr_data[i];
    worker->data2 = job;
  }
  launch_enc_workers(mt_info, num_workers);
  sync_enc_workers(mt_info, &cpi->common, num_workers);
}

#if CONFIG_MULTITHREAD
// Persistent, bounded TPL worker group spanning all eligible dispenser frames
// of one av2_tpl_setup_stats call. Workers park on a generation counter
// between caller-only frame setup, extension and reference changes, and the
// main thread participates as lane zero for every phase.
enum { TPL_GROUP_PHASE_DISPENSE = 1, TPL_GROUP_PHASE_AUX = 2 };

typedef struct TplGroupJob {
  AV2_COMP *cpi;
  int num_workers;
  int num_waiters;
  int phase;
  int generation;
  int completed;
  int shutdown;
  int had_error;
  AVxWorkerHook aux_hook;
  void *aux_job;
  pthread_mutex_t mutex;
  pthread_cond_t cond_go;
  pthread_cond_t cond_done;
} TplGroupJob;

static int tpl_group_worker_hook(void *arg1, void *arg2) {
  EncWorkerData *const thread_data = (EncWorkerData *)arg1;
  TplGroupJob *const group = (TplGroupJob *)arg2;
  int local_gen = 0;
  for (;;) {
    int phase;
    AVxWorkerHook aux_hook;
    void *aux_job;
    pthread_mutex_lock(&group->mutex);
    while (!group->shutdown && group->generation == local_gen)
      pthread_cond_wait(&group->cond_go, &group->mutex);
    if (group->shutdown) {
      pthread_mutex_unlock(&group->mutex);
      break;
    }
    local_gen = group->generation;
    phase = group->phase;
    aux_hook = group->aux_hook;
    aux_job = group->aux_job;
    pthread_mutex_unlock(&group->mutex);
    if (phase == TPL_GROUP_PHASE_DISPENSE) {
      tpl_worker_run_rows(thread_data);
    } else if (phase == TPL_GROUP_PHASE_AUX && aux_hook != NULL) {
      if (!aux_hook(thread_data, aux_job))
        __atomic_store_n(&group->had_error, 1, __ATOMIC_RELAXED);
    }
    pthread_mutex_lock(&group->mutex);
    ++group->completed;
    if (group->completed == group->num_waiters)
      pthread_cond_signal(&group->cond_done);
    pthread_mutex_unlock(&group->mutex);
  }
  return 1;
}

static void tpl_group_publish(TplGroupJob *group, int phase,
                              AVxWorkerHook aux_hook, void *aux_job) {
  pthread_mutex_lock(&group->mutex);
  group->phase = phase;
  group->aux_hook = aux_hook;
  group->aux_job = aux_job;
  group->completed = 0;
  ++group->generation;
  pthread_cond_broadcast(&group->cond_go);
  pthread_mutex_unlock(&group->mutex);
}

static int tpl_group_quiesce(TplGroupJob *group) {
  pthread_mutex_lock(&group->mutex);
  while (group->completed < group->num_waiters)
    pthread_cond_wait(&group->cond_done, &group->mutex);
  const int had_error = __atomic_load_n(&group->had_error, __ATOMIC_RELAXED);
  pthread_mutex_unlock(&group->mutex);
  return !had_error;
}
#endif  // CONFIG_MULTITHREAD

// Begin a persistent TPL group on the already-created coding worker team.
// Returns NULL (after no state change that would block the per-frame path)
// when disabled, when only one worker exists, or on allocation failure.
void *av2_tpl_group_begin(AV2_COMP *cpi) {
#if CONFIG_MULTITHREAD
  const char *const env = getenv("AV2_TPL_GROUP");
  if (env != NULL && atoi(env) == 0) return NULL;
  AV2_COMMON *const cm = &cpi->common;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  if (mt_info->num_workers <= 1) return NULL;
  if (mt_info->num_enc_workers == 0)
    create_enc_workers(cpi, mt_info->num_workers);
  int num_workers = compute_num_tpl_workers(cpi);
  num_workers = AVMMIN(num_workers, mt_info->num_enc_workers);
  if (num_workers <= 1) return NULL;
  AV2TplRowMultiThreadSync *const tpl_sync = &cpi->tpl_data.tpl_mt_sync;
  const int mb_rows = cm->mi_params.mb_rows;
  if (mb_rows != tpl_sync->rows) {
    av2_tpl_dealloc(tpl_sync);
    av2_tpl_alloc(tpl_sync, cm, mb_rows);
  }
  TplGroupJob *const group = (TplGroupJob *)avm_malloc(sizeof(*group));
  if (group == NULL) return NULL;
  memset(group, 0, sizeof(*group));
  group->cpi = cpi;
  group->num_workers = num_workers;
  group->num_waiters = num_workers - 1;
  if (pthread_mutex_init(&group->mutex, NULL) != 0) {
    avm_free(group);
    return NULL;
  }
  if (pthread_cond_init(&group->cond_go, NULL) != 0) {
    pthread_mutex_destroy(&group->mutex);
    avm_free(group);
    return NULL;
  }
  if (pthread_cond_init(&group->cond_done, NULL) != 0) {
    pthread_cond_destroy(&group->cond_go);
    pthread_mutex_destroy(&group->mutex);
    avm_free(group);
    return NULL;
  }
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = num_workers - 1; i >= 0; i--) {
    AVxWorker *const worker = &mt_info->workers[i];
    EncWorkerData *const thread_data = &mt_info->tile_thr_data[i];
    worker->hook = tpl_group_worker_hook;
    worker->data1 = thread_data;
    worker->data2 = group;
    worker->had_error = 0;
    avm_worker_set_role(worker, AVM_WORKER_ROLE_FOREGROUND);
    thread_data->cpi = cpi;
    if (i == 0) thread_data->td = &cpi->td;
    if (i > 0) winterface->launch(worker);
  }
  av2_lfmt_track_runnable_workers(num_workers);
  return group;
#else
  (void)cpi;
  return NULL;
#endif
}

int av2_tpl_group_dispatch_dispenser(AV2_COMP *cpi, void *handle) {
#if CONFIG_MULTITHREAD
  TplGroupJob *const group = (TplGroupJob *)handle;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2TplRowMultiThreadSync *const tpl_sync = &cpi->tpl_data.tpl_mt_sync;
  refresh_tpl_workers(cpi, group->num_workers);
  tpl_sync->num_threads_working = group->num_workers;
  for (int row = 0; row < tpl_sync->rows; ++row) {
    __atomic_store_n(tpl_row_progress(tpl_sync, row), -1, __ATOMIC_RELAXED);
    __atomic_store_n(tpl_row_waiter_need(tpl_sync, row), INT_MAX,
                     __ATOMIC_RELAXED);
    __atomic_store_n(tpl_row_fallback_waiters(tpl_sync, row), 0,
                     __ATOMIC_RELAXED);
  }
  __atomic_store_n(tpl_next_row_ticket(tpl_sync), 0, __ATOMIC_RELAXED);
  tpl_group_publish(group, TPL_GROUP_PHASE_DISPENSE, NULL, NULL);
  tpl_worker_run_rows(&mt_info->tile_thr_data[0]);
  return tpl_group_quiesce(group);
#else
  (void)cpi;
  (void)handle;
  return 0;
#endif
}

int av2_tpl_group_dispatch_aux(AV2_COMP *cpi, void *handle,
                               AVxWorkerHook hook, void *job) {
#if CONFIG_MULTITHREAD
  TplGroupJob *const group = (TplGroupJob *)handle;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  tpl_group_publish(group, TPL_GROUP_PHASE_AUX, hook, job);
  const int main_ok = hook(&mt_info->tile_thr_data[0], job);
  if (!main_ok) __atomic_store_n(&group->had_error, 1, __ATOMIC_RELAXED);
  return tpl_group_quiesce(group);
#else
  (void)cpi;
  (void)handle;
  (void)hook;
  (void)job;
  return 0;
#endif
}

// Drain and join the persistent TPL group. Always stops and joins every
// launched lane, including after an auxiliary job error.
void av2_tpl_group_end(AV2_COMP *cpi, void *handle) {
#if CONFIG_MULTITHREAD
  TplGroupJob *const group = (TplGroupJob *)handle;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  pthread_mutex_lock(&group->mutex);
  group->shutdown = 1;
  pthread_cond_broadcast(&group->cond_go);
  pthread_mutex_unlock(&group->mutex);
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  int had_error = 0;
  for (int i = group->num_workers - 1; i >= 1; i--) {
    AVxWorker *const worker = &mt_info->workers[i];
    if (!winterface->sync(worker)) had_error = 1;
  }
  av2_lfmt_track_runnable_workers(-group->num_workers);
  pthread_cond_destroy(&group->cond_done);
  pthread_cond_destroy(&group->cond_go);
  pthread_mutex_destroy(&group->mutex);
  const int group_error = __atomic_load_n(&group->had_error, __ATOMIC_RELAXED);
  avm_free(group);
  if (had_error || group_error)
    avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                       "TPL group worker failed");
#else
  (void)cpi;
  (void)handle;
#endif
}

// Checks if a job is available in the current direction. If a job is available,
// frame_idx will be populated and returns 1, else returns 0.
static AVM_INLINE int get_next_gm_job(AV2_COMP *cpi, int *frame_idx,
                                      int cur_dir) {
  GlobalMotionInfo *gm_info = &cpi->gm_info;
  JobInfo *job_info = &cpi->mt_info.gm_sync.job_info;

  int total_refs = gm_info->num_ref_frames[cur_dir];
  int8_t cur_frame_to_process = job_info->next_frame_to_process[cur_dir];

  if (cur_frame_to_process < total_refs && !job_info->early_exit[cur_dir]) {
    *frame_idx = gm_info->reference_frames[cur_dir][cur_frame_to_process].frame;
    job_info->next_frame_to_process[cur_dir] += 1;
    return 1;
  }
  return 0;
}

// Switches the current direction and calls the function get_next_gm_job() if
// the speed feature 'prune_ref_frame_for_gm_search' is not set.
static AVM_INLINE void switch_direction(AV2_COMP *cpi, int *frame_idx,
                                        int *cur_dir) {
  if (cpi->sf.gm_sf.prune_ref_frame_for_gm_search) return;
  // Switch the direction and get next job
  *cur_dir = !(*cur_dir);
  get_next_gm_job(cpi, frame_idx, *(cur_dir));
}

// Initializes inliers, num_inliers and segment_map.
static AVM_INLINE void init_gm_thread_data(
    const GlobalMotionInfo *gm_info, GlobalMotionThreadData *thread_data) {
  for (int m = 0; m < RANSAC_NUM_MOTIONS; m++) {
    MotionModel motion_params = thread_data->motion_models[m];
    av2_zero(motion_params.params);
    motion_params.num_inliers = 0;
  }

  av2_zero_array(thread_data->segment_map,
                 gm_info->segment_map_w * gm_info->segment_map_h);
}

// Hook function for each thread in global motion multi-threading.
static int gm_mt_worker_hook(void *arg1, void *unused) {
  (void)unused;

  EncWorkerData *thread_data = (EncWorkerData *)arg1;
  AV2_COMP *cpi = thread_data->cpi;
  MACROBLOCKD *const xd = &thread_data->td->mb.e_mbd;
  GlobalMotionInfo *gm_info = &cpi->gm_info;
  MultiThreadInfo *mt_info = &cpi->mt_info;
  JobInfo *job_info = &mt_info->gm_sync.job_info;
  int thread_id = thread_data->thread_id;
  GlobalMotionThreadData *gm_thread_data =
      &mt_info->gm_sync.thread_data[thread_id];
  int cur_dir = job_info->thread_id_to_dir[thread_id];
#if CONFIG_MULTITHREAD
  pthread_mutex_t *gm_mt_mutex_ = mt_info->gm_sync.mutex_;
#endif

  while (1) {
    int ref_buf_idx = -1;
    int ref_frame_idx = -1;

#if CONFIG_MULTITHREAD
    pthread_mutex_lock(gm_mt_mutex_);
#endif

    // Populates ref_buf_idx(the reference frame type) for which global motion
    // estimation will be done.
    if (!get_next_gm_job(cpi, &ref_buf_idx, cur_dir)) {
      // No jobs are available for the current direction. Switch
      // to other direction and get the next job, if available.
      switch_direction(cpi, &ref_buf_idx, &cur_dir);
    }

    // 'ref_frame_idx' holds the index of the current reference frame type in
    // gm_info->reference_frames. job_info->next_frame_to_process will be
    // incremented in get_next_gm_job() and hence subtracting by 1.
    ref_frame_idx = job_info->next_frame_to_process[cur_dir] - 1;

#if CONFIG_MULTITHREAD
    pthread_mutex_unlock(gm_mt_mutex_);
#endif

    if (ref_buf_idx == -1) break;

    init_gm_thread_data(gm_info, gm_thread_data);

    // Compute global motion for the given ref_buf_idx.
    av2_compute_gm_for_valid_ref_frames(
        cpi, xd->error_info, gm_info->ref_buf, ref_buf_idx,
        gm_thread_data->motion_models, gm_thread_data->segment_map,
        gm_info->segment_map_w, gm_info->segment_map_h);

#if CONFIG_MULTITHREAD
    pthread_mutex_lock(gm_mt_mutex_);
#endif
    assert(ref_frame_idx != -1);
    // If global motion w.r.t. current ref frame is
    // INVALID/TRANSLATION/IDENTITY, skip the evaluation of global motion w.r.t
    // the remaining ref frames in that direction. The below exit is disabled
    // when ref frame distance w.r.t. current frame is zero. E.g.:
    // source_alt_ref_frame w.r.t. ARF frames.
    if (cpi->sf.gm_sf.prune_ref_frame_for_gm_search &&
        gm_info->reference_frames[cur_dir][ref_frame_idx].distance != 0 &&
        cpi->common.global_motion[ref_buf_idx].wmtype <= TRANSLATION)
      job_info->early_exit[cur_dir] = 1;

#if CONFIG_MULTITHREAD
    pthread_mutex_unlock(gm_mt_mutex_);
#endif
  }
  return 1;
}

// Assigns global motion hook function and thread data to each worker.
static AVM_INLINE void prepare_gm_workers(AV2_COMP *cpi, AVxWorkerHook hook,
                                          int num_workers) {
  MultiThreadInfo *mt_info = &cpi->mt_info;
  for (int i = num_workers - 1; i >= 0; i--) {
    AVxWorker *worker = &mt_info->workers[i];
    EncWorkerData *thread_data = &mt_info->tile_thr_data[i];

    worker->hook = hook;
    worker->data1 = thread_data;
    worker->data2 = NULL;

    thread_data->cpi = cpi;
  }
}

// Assigns available threads to past/future direction.
static AVM_INLINE void assign_thread_to_dir(int8_t *thread_id_to_dir,
                                            int num_workers) {
  int8_t frame_dir_idx = 0;

  for (int i = 0; i < num_workers; i++) {
    thread_id_to_dir[i] = frame_dir_idx++;
    if (frame_dir_idx == MAX_DIRECTIONS) frame_dir_idx = 0;
  }
}

// Computes number of workers for global motion multi-threading.
static AVM_INLINE int compute_gm_workers(const AV2_COMP *cpi) {
  int total_refs =
      cpi->gm_info.num_ref_frames[0] + cpi->gm_info.num_ref_frames[1];
  int max_num_workers = cpi->mt_info.num_workers;
  int max_allowed_workers = cpi->sf.gm_sf.prune_ref_frame_for_gm_search
                                ? AVMMIN(MAX_DIRECTIONS, max_num_workers)
                                : max_num_workers;

  return (AVMMIN(total_refs, max_allowed_workers));
}

// Frees the memory allocated for each worker in global motion multi-threading.
void av2_gm_dealloc(AV2GlobalMotionSync *gm_sync_data) {
  if (gm_sync_data->thread_data != NULL) {
    for (int j = 0; j < gm_sync_data->allocated_workers; j++) {
      GlobalMotionThreadData *thread_data = &gm_sync_data->thread_data[j];
      avm_free(thread_data->segment_map);

      for (int m = 0; m < RANSAC_NUM_MOTIONS; m++)
        avm_free(thread_data->motion_models[m].inliers);
    }
    avm_free(gm_sync_data->thread_data);
  }
}

// Allocates memory for inliers and segment_map for each worker in global motion
// multi-threading.
static AVM_INLINE void gm_alloc(AV2_COMP *cpi, int num_workers) {
  AV2_COMMON *cm = &cpi->common;
  AV2GlobalMotionSync *gm_sync = &cpi->mt_info.gm_sync;
  GlobalMotionInfo *gm_info = &cpi->gm_info;

  gm_sync->allocated_workers = num_workers;
  gm_sync->allocated_width = cpi->source->y_width;
  gm_sync->allocated_height = cpi->source->y_height;

  CHECK_MEM_ERROR(cm, gm_sync->thread_data,
                  avm_malloc(sizeof(*gm_sync->thread_data) * num_workers));

  for (int i = 0; i < num_workers; i++) {
    GlobalMotionThreadData *thread_data = &gm_sync->thread_data[i];
    CHECK_MEM_ERROR(
        cm, thread_data->segment_map,
        avm_malloc(sizeof(*thread_data->segment_map) * gm_info->segment_map_w *
                   gm_info->segment_map_h));

    for (int m = 0; m < RANSAC_NUM_MOTIONS; m++) {
      CHECK_MEM_ERROR(
          cm, thread_data->motion_models[m].inliers,
          avm_malloc(sizeof(*thread_data->motion_models[m].inliers) * 2 *
                     MAX_CORNERS));
    }
  }
}

// Implements multi-threading for global motion.
void av2_global_motion_estimation_mt(AV2_COMP *cpi) {
  AV2GlobalMotionSync *gm_sync = &cpi->mt_info.gm_sync;
  JobInfo *job_info = &gm_sync->job_info;

  av2_zero(*job_info);

  int num_workers = compute_gm_workers(cpi);

  if (num_workers > gm_sync->allocated_workers ||
      cpi->source->y_width != gm_sync->allocated_width ||
      cpi->source->y_height != gm_sync->allocated_height) {
    av2_gm_dealloc(gm_sync);
    gm_alloc(cpi, num_workers);
  }

  assign_thread_to_dir(job_info->thread_id_to_dir, num_workers);
  prepare_gm_workers(cpi, gm_mt_worker_hook, num_workers);
  launch_enc_workers(&cpi->mt_info, num_workers);
  sync_enc_workers(&cpi->mt_info, &cpi->common, num_workers);
}

// Multi-threading of the TIP frame work of the encoder: the build of the TIP
// frame, its loop filter and the SSE against the source. Each of them is split
// into jobs that write disjoint parts of the output (rows of TIP units of the
// frame, groups of rows or columns of the plane for the loop filter) or into
// integer partial sums, and the job to worker assignment is static, so the
// result does not depend on the number of threads or on their schedule.

typedef enum {
  TIP_MT_LF_VERT,
  TIP_MT_LF_HORZ,
  TIP_MT_SSE,
} TipMtPhase;

// Loop filter jobs: groups of rows (vertical edges) or columns (horizontal
// edges) of a plane. Both are multiples of 4, the unit of the filters.
#define TIP_MT_LF_STRIPE_ROWS 32
#define TIP_MT_LF_STRIPE_COLS 64

typedef struct {
  TipMtPhase phase;
  int num_workers;
  // TIP frame loop filter.
  int plane_start;
  int plane_end;
  uint16_t *lf_dst[MAX_MB_PLANE];
  int lf_stride[MAX_MB_PLANE];
  int lf_width[MAX_MB_PLANE];
  int lf_height[MAX_MB_PLANE];
  // SSE.
  const YV12_BUFFER_CONFIG *src;
  const YV12_BUFFER_CONFIG *rec;
  int include_chroma;
  int64_t sse_part[MAX_NUM_THREADS];
} TipMtJob;

static int tip_mt_worker_hook(void *arg1, void *arg2) {
  TipMtJob *const job = (TipMtJob *)arg1;
  EncWorkerData *const thread_data = (EncWorkerData *)arg2;
  AV2_COMMON *const cm = &thread_data->cpi->common;
  struct avm_internal_error_info *const error_info = &thread_data->error_info;
  const int tid = thread_data->thread_id;
  const int num_workers = job->num_workers;

  // The jmp_buf is valid only for the duration of the function that calls
  // setjmp(). Therefore, this function must reset the 'setjmp' field to 0
  // before it returns.
  if (setjmp(error_info->jmp)) {
    error_info->setjmp = 0;
    return 0;
  }
  error_info->setjmp = 1;

  switch (job->phase) {
    case TIP_MT_LF_VERT: {
      int k = 0;
      for (int plane = job->plane_start; plane < job->plane_end; ++plane) {
        for (int row = 0; row < job->lf_height[plane];
             row += TIP_MT_LF_STRIPE_ROWS, ++k) {
          if (k % num_workers != tid) continue;
          loop_filter_tip_plane_vert_rows(
              cm, plane, job->lf_dst[plane], job->lf_stride[plane],
              job->lf_width[plane], row,
              AVMMIN(row + TIP_MT_LF_STRIPE_ROWS, job->lf_height[plane]));
        }
      }
      break;
    }
    case TIP_MT_LF_HORZ: {
      int k = 0;
      for (int plane = job->plane_start; plane < job->plane_end; ++plane) {
        for (int col = 0; col < job->lf_width[plane];
             col += TIP_MT_LF_STRIPE_COLS, ++k) {
          if (k % num_workers != tid) continue;
          loop_filter_tip_plane_horz_cols(
              cm, plane, job->lf_dst[plane], job->lf_stride[plane],
              job->lf_height[plane], col,
              AVMMIN(col + TIP_MT_LF_STRIPE_COLS, job->lf_width[plane]));
        }
      }
      break;
    }
    case TIP_MT_SSE: {
      const YV12_BUFFER_CONFIG *const src = job->src;
      const YV12_BUFFER_CONFIG *const rec = job->rec;
      int64_t sse = 0;
      // Luma: the 16x16 blocks by rows of blocks, and the strips on the right
      // and at the bottom that they do not cover, as in
      // avm_highbd_get_y_sse().
      const int block_rows = src->y_crop_height / 16;
      sse += avm_highbd_get_sse_block_rows(
          src->y_buffer, src->y_stride, rec->y_buffer, rec->y_stride,
          src->y_crop_width, (int)((int64_t)block_rows * tid / num_workers),
          (int)((int64_t)block_rows * (tid + 1) / num_workers));
      // Each thread also takes the rows of the strip on the right that are
      // next to its block rows, and the columns of the bottom strip.
      const int edge_rows0 =
          (int)((int64_t)src->y_crop_height * tid / num_workers);
      const int edge_rows1 =
          (int)((int64_t)src->y_crop_height * (tid + 1) / num_workers);
      sse += avm_highbd_get_sse_right_edge(
          src->y_buffer, src->y_stride, rec->y_buffer, rec->y_stride,
          src->y_crop_width, edge_rows0, edge_rows1);
      const int bottom_width = src->y_crop_width - src->y_crop_width % 16;
      sse += avm_highbd_get_sse_bottom_edge(
          src->y_buffer, src->y_stride, rec->y_buffer, rec->y_stride,
          src->y_crop_height, (int)((int64_t)bottom_width * tid / num_workers),
          (int)((int64_t)bottom_width * (tid + 1) / num_workers));
      if (job->include_chroma) {
        // Chroma: groups of 16 rows.
        const int row_groups = (src->uv_height + 15) / 16;
        const int row0 = 16 * (int)((int64_t)row_groups * tid / num_workers);
        const int row1 =
            AVMMIN(16 * (int)((int64_t)row_groups * (tid + 1) / num_workers),
                   src->uv_height);
        if (row1 > row0) {
          sse += avm_highbd_sse(src->u_buffer + row0 * src->uv_stride,
                                src->uv_stride,
                                rec->u_buffer + row0 * rec->uv_stride,
                                rec->uv_stride, src->uv_width, row1 - row0);
          sse += avm_highbd_sse(src->v_buffer + row0 * src->uv_stride,
                                src->uv_stride,
                                rec->v_buffer + row0 * rec->uv_stride,
                                rec->uv_stride, src->uv_width, row1 - row0);
        }
      }
      job->sse_part[tid] = sse;
      break;
    }
    default: assert(0); break;
  }

  error_info->setjmp = 0;
  return 1;
}

// Number of threads for the TIP frame work, 1 if it is done on the main thread.
// The worker threads and their buffers are those of the tile encoding, so they
// exist once a frame has been encoded with them.
static int tip_mt_num_workers(AV2_COMP *cpi) {
#if CONFIG_MULTITHREAD
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  if (!cpi->sf.hl_sf.enable_tip_mt) return 1;
  if (mt_info->workers == NULL || mt_info->tile_thr_data == NULL ||
      mt_info->num_workers <= 1 || mt_info->num_enc_workers <= 1)
    return 1;
  int num_workers = av2_compute_num_enc_workers(cpi, mt_info->num_workers);
  num_workers = AVMMIN(num_workers, mt_info->num_enc_workers);
  num_workers = AVMMIN(num_workers, MAX_NUM_THREADS);
  return AVMMAX(num_workers, 1);
#else
  (void)cpi;
  return 1;
#endif  // CONFIG_MULTITHREAD
}

static void tip_mt_run(AV2_COMP *cpi, TipMtJob *job) {
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  const int num_workers = job->num_workers;
  for (int i = 0; i < num_workers; i++) {
    EncWorkerData *const thread_data = &mt_info->tile_thr_data[i];
    thread_data->cpi = cpi;
    thread_data->thread_id = i;
  }
  if (!av2_run_workers(mt_info->workers, num_workers, tip_mt_worker_hook, job,
                       mt_info->tile_thr_data, sizeof(*mt_info->tile_thr_data)))
    avm_internal_error(&cpi->common.error, AVM_CODEC_ERROR,
                       "TIP frame job failed");
}

void av2_enc_build_tip_frame(AV2_COMP *cpi, int copy_refined_mvs) {
  AV2_COMMON *const cm = &cpi->common;
  ThreadData *const td = &cpi->td;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  const int num_workers = tip_mt_num_workers(cpi);
  if (num_workers <= 1) {
    av2_setup_tip_frame(cm, &td->mb.e_mbd, NULL, td->mb.tmp_conv_dst,
                        av2_enc_calc_subpel_params, copy_refined_mvs);
    return;
  }

  // Each thread works on its own copy of the MACROBLOCKD, with the temporary
  // buffers of its tile encoding thread, as the decoder does.
  if (mt_info->num_tip_worker_data < num_workers) {
    avm_free(mt_info->tip_worker_data);
    mt_info->tip_worker_data = NULL;
    mt_info->num_tip_worker_data = 0;
    CHECK_MEM_ERROR(
        cm, mt_info->tip_worker_data,
        avm_memalign(32, num_workers * sizeof(*mt_info->tip_worker_data)));
    mt_info->num_tip_worker_data = num_workers;
  }
  for (int i = 0; i < num_workers; ++i) {
    TIPWorkerData *const tip_data = &mt_info->tip_worker_data[i];
    tip_data->xd = td->mb.e_mbd;
    tip_data->xd.error_info = &mt_info->tile_thr_data[i].error_info;
    tip_data->mc_buf[0] = NULL;
    tip_data->mc_buf[1] = NULL;
    if (i == 0) {
      tip_data->tmp_conv_dst = td->mb.tmp_conv_dst;
    } else {
      ThreadData *const thread_td = mt_info->tile_thr_data[i].td;
      tip_data->tmp_conv_dst = thread_td->tmp_conv_dst;
      tip_data->xd.tmp_conv_dst = thread_td->tmp_conv_dst;
      tip_data->xd.opfl_vxy_bufs = thread_td->opfl_vxy_bufs;
      tip_data->xd.opfl_gxy_bufs = thread_td->opfl_gxy_bufs;
      tip_data->xd.opfl_dst_bufs = thread_td->opfl_dst_bufs;
    }
  }

  av2_setup_tip_frame_mt(cm, av2_enc_calc_subpel_params, copy_refined_mvs,
                         mt_info->workers, num_workers, &mt_info->tip_sync,
                         mt_info->tip_worker_data);
  avm_extend_frame_borders(&cm->tip_ref.tip_frame->buf, av2_num_planes(cm),
                           cm->decoding);
}

void av2_enc_loop_filter_tip_frame(AV2_COMP *cpi, int plane_start,
                                   int plane_end) {
  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCKD *const xd = &cpi->td.mb.e_mbd;
  // The job arrays below have MAX_MB_PLANE entries.
  assert(plane_start >= AVM_PLANE_Y);
  assert(plane_end <= MAX_MB_PLANE);
  if (!cm->lf.apply_deblocking_filter_tip) return;
  const int num_workers = tip_mt_num_workers(cpi);
  if (num_workers <= 1) {
    loop_filter_tip_frame(cm, xd, plane_start, plane_end);
    return;
  }

  TipMtJob job;
  av2_zero(job);
  job.num_workers = num_workers;
  job.plane_start = plane_start;
  job.plane_end = plane_end;
  for (int plane = plane_start; plane < plane_end; ++plane) {
    setup_tip_dst_planes(cm, xd, plane, 0, 0);
    const struct buf_2d *const dst_buf = &xd->tip_plane[plane].dst;
    job.lf_dst[plane] = dst_buf->buf;
    job.lf_stride[plane] = dst_buf->stride;
    job.lf_width[plane] = dst_buf->width;
    job.lf_height[plane] = dst_buf->height;
  }
  // The horizontal edges are filtered on the output of the vertical edges.
  job.phase = TIP_MT_LF_VERT;
  tip_mt_run(cpi, &job);
  job.phase = TIP_MT_LF_HORZ;
  tip_mt_run(cpi, &job);
}

int64_t av2_enc_tip_sse(AV2_COMP *cpi, const YV12_BUFFER_CONFIG *src,
                        const YV12_BUFFER_CONFIG *rec, int include_chroma) {
  const int num_workers = tip_mt_num_workers(cpi);
  if (num_workers <= 1) {
    int64_t sse = avm_highbd_get_y_sse(src, rec);
    if (include_chroma) {
      sse += avm_highbd_sse(src->u_buffer, src->uv_stride, rec->u_buffer,
                            rec->uv_stride, src->uv_width, src->uv_height);
      sse += avm_highbd_sse(src->v_buffer, src->uv_stride, rec->v_buffer,
                            rec->uv_stride, src->uv_width, src->uv_height);
    }
    return sse;
  }

  assert(src->y_crop_width == rec->y_crop_width);
  assert(src->y_crop_height == rec->y_crop_height);
  TipMtJob job;
  av2_zero(job);
  job.phase = TIP_MT_SSE;
  job.num_workers = num_workers;
  job.src = src;
  job.rec = rec;
  job.include_chroma = include_chroma;
  tip_mt_run(cpi, &job);
  // The sums are integers, so their order does not matter.
  int64_t sse = 0;
  for (int i = 0; i < num_workers; ++i) sse += job.sse_part[i];
  return sse;
}

typedef struct {
  int start;
  int num_workers;
} IntraBCHashWorkerData;

// Builds the IntraBC hash tables with index start, start + num_workers, ...
static int intrabc_hash_worker_hook(void *arg1, void *arg2) {
  AV2_COMP *const cpi = (AV2_COMP *)arg1;
  const IntraBCHashWorkerData *const data = (const IntraBCHashWorkerData *)arg2;
  const int num_tables = cpi->td.mb.intrabc_hash_info.num_tile_tables;
  for (int i = data->start; i < num_tables; i += data->num_workers) {
    if (!av2_build_intrabc_hash_table(cpi, i)) return 0;
  }
  return 1;
}

bool av2_build_intrabc_hash_tables_mt(AV2_COMP *cpi, int num_workers) {
  MultiThreadInfo *const mt_info = &cpi->mt_info;
#if CONFIG_MULTITHREAD
  if (mt_info->workers == NULL || mt_info->num_workers <= 1) {
    num_workers = 1;
  } else {
    num_workers = AVMMIN(num_workers, mt_info->num_workers);
    num_workers = AVMMIN(num_workers, MAX_INTRABC_HASH_TABLES);
    num_workers = AVMMAX(num_workers, 1);
  }
#else
  num_workers = 1;
#endif  // CONFIG_MULTITHREAD
  IntraBCHashWorkerData worker_data[MAX_INTRABC_HASH_TABLES];
  for (int i = 0; i < num_workers; ++i) {
    worker_data[i].start = i;
    worker_data[i].num_workers = num_workers;
  }
  return av2_run_workers(mt_info->workers, num_workers,
                         intrabc_hash_worker_hook, cpi, worker_data,
                         sizeof(worker_data[0])) != 0;
}
