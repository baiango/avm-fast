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
#include <time.h>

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

static AVM_INLINE void combine_rd_counts(RD_COUNTS *dst,
                                         const RD_COUNTS *src) {
  for (int i = 0; i < REFERENCE_MODES; i++)
    dst->comp_pred_diff[i] += src->comp_pred_diff[i];

  dst->compound_ref_used_flag |= src->compound_ref_used_flag;
  dst->skip_mode_used_flag |= src->skip_mode_used_flag;

  for (int i = 0; i < TX_SIZES_ALL; i++) {
    for (int j = 0; j < PRIMARY_TX_TYPES; j++)
      dst->tx_type_used[i][j] += src->tx_type_used[i][j];
  }

  for (int i = 0; i < 2; i++) {
    dst->warped_used[i] += src->warped_used[i];
    dst->seg_tmp_pred_cost[i] += src->seg_tmp_pred_cost[i];
  }
  dst->bawp_eligible_area += src->bawp_eligible_area;
  dst->bawp_used_area += src->bawp_used_area;
}

static AVM_INLINE void accumulate_rd_opt(ThreadData *td, ThreadData *td_t) {
  combine_rd_counts(&td->rd_counts, &td_t->rd_counts);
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

// Row progress, parked flag and waiter cancellation are packed into one
// naturally aligned 32-bit atomic state word per producer row (R18):
//   bits 0..1   : flags (0x1 parked, 0x2 cancel)
//   bits 2..16  : progress + 1 (progress in [-1, cols + sync_range])
//   bits 17..31 : registered wait threshold
// The single modification order replaces the previous progress/threshold
// cross-word sequential-consistency handshake on the hot publication path.
// Fallback condition-variable waiters keep the separate registration words.
#define ROW_MT_SYNC_STRIDE_BYTES 128
#define ROW_MT_SYNC_STRIDE_INTS \
  (ROW_MT_SYNC_STRIDE_BYTES / (int)sizeof(int))
#define ROW_MT_SYNC_LINES_PER_ROW 3
#define ROW_MT_SYNC_ROW_INTS \
  (ROW_MT_SYNC_LINES_PER_ROW * ROW_MT_SYNC_STRIDE_INTS)

#define ROW_SYNC_FLAG_PARKED 1u
#define ROW_SYNC_FLAG_CANCEL 2u
#define ROW_SYNC_PROGRESS_BITS 15
#define ROW_SYNC_PROGRESS_MASK ((1u << ROW_SYNC_PROGRESS_BITS) - 1u)
#define ROW_SYNC_PROGRESS_SHIFT 2
#define ROW_SYNC_PROGRESS_FIELD_MASK \
  (ROW_SYNC_PROGRESS_MASK << ROW_SYNC_PROGRESS_SHIFT)
#define ROW_SYNC_THRESH_SHIFT 17
#define ROW_SYNC_THRESH_MASK 0x7fffu
#define ROW_SYNC_THRESH_FIELD_MASK (ROW_SYNC_THRESH_MASK << ROW_SYNC_THRESH_SHIFT)

static AVM_INLINE uint32_t row_sync_state_pack(int flags, int progress,
                                               int threshold) {
  return (uint32_t)flags |
         (((uint32_t)(progress + 1) & ROW_SYNC_PROGRESS_MASK)
          << ROW_SYNC_PROGRESS_SHIFT) |
         (((uint32_t)threshold & ROW_SYNC_THRESH_MASK) << ROW_SYNC_THRESH_SHIFT);
}

static AVM_INLINE int row_sync_state_progress(uint32_t state) {
  return (int)((state >> ROW_SYNC_PROGRESS_SHIFT) & ROW_SYNC_PROGRESS_MASK) - 1;
}

static AVM_INLINE int row_sync_state_threshold(uint32_t state) {
  return (int)((state >> ROW_SYNC_THRESH_SHIFT) & ROW_SYNC_THRESH_MASK);
}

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

static AVM_INLINE uint32_t *row_mt_sync_state(
    AV2EncRowMultiThreadSync *row_mt_sync, int row) {
  return (uint32_t *)row_mt_sync_finished_cols(row_mt_sync, row);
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

static AVM_INLINE int row_mt_sync_progress_load(
    AV2EncRowMultiThreadSync *row_mt_sync, int row, int order) {
  return row_sync_state_progress(
      __atomic_load_n(row_mt_sync_state(row_mt_sync, row), order));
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

// Clear the parked flag and registered threshold while preserving progress
// and cancellation. Returns the final observed state.
static AVM_INLINE uint32_t row_mt_sync_clear_registration(uint32_t *state) {
  uint32_t old = __atomic_load_n(state, __ATOMIC_ACQUIRE);
  for (;;) {
    const uint32_t desired =
        old & ~(ROW_SYNC_FLAG_PARKED | ROW_SYNC_THRESH_FIELD_MASK);
    if (__atomic_compare_exchange_n(state, &old, desired, 0, __ATOMIC_ACQ_REL,
                                    __ATOMIC_ACQUIRE))
      return old;
  }
}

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
    const uint32_t succ_state =
        __atomic_load_n(row_mt_sync_state(row_mt_sync, row), __ATOMIC_ACQUIRE);
    int threshold = row_sync_state_threshold(succ_state);
    if (threshold == 0)
      threshold = __atomic_load_n(
          row_mt_sync_wait_threshold(row_mt_sync, row), __ATOMIC_ACQUIRE);
    if (threshold == 0) break;
    const int finished = row_sync_state_progress(succ_state);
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

void av2_row_mt_qos_begin_row(void) { row_mt_qos_begin_row(); }
void av2_row_mt_qos_finish_row(void) { row_mt_qos_finish_row(); }

int av2_row_mt_sync_try_read(AV2EncRowMultiThreadSync *row_mt_sync, int r,
                             int c) {
#if CONFIG_MULTITHREAD
  if (r == 0) return 1;
  const int nsync = row_mt_sync->sync_range;
  int *const cached_safe_cols = row_mt_sync_cached_safe_cols(row_mt_sync, r);
  if (c <= *cached_safe_cols) return 1;
  const uint32_t state =
      __atomic_load_n(row_mt_sync_state(row_mt_sync, r - 1), __ATOMIC_ACQUIRE);
  if (state & ROW_SYNC_FLAG_CANCEL) return 1;
  const int finished = row_sync_state_progress(state);
  const int safe = finished - nsync;
  if (c <= safe) {
    *cached_safe_cols = safe;
    return 1;
  }
  return 0;
#else
  (void)row_mt_sync;
  (void)r;
  (void)c;
  return 1;
#endif
}

void av2_row_mt_sync_read(AV2EncRowMultiThreadSync *row_mt_sync, int r, int c) {
#if CONFIG_MULTITHREAD
  const int nsync = row_mt_sync->sync_range;

  if (r) {
    int *const cached_safe_cols = row_mt_sync_cached_safe_cols(row_mt_sync, r);
    if (c <= *cached_safe_cols) return;
    uint32_t *const state_word = row_mt_sync_state(row_mt_sync, r - 1);
    uint32_t state = __atomic_load_n(state_word, __ATOMIC_ACQUIRE);
    int finished = row_sync_state_progress(state);
    int safe = finished - nsync;
    if (c <= safe) {
      *cached_safe_cols = safe;
      return;
    }
    if (state & ROW_SYNC_FLAG_CANCEL) return;
    // Bounded adaptive pause loop: only spin when recent delivery intervals
    // predict prompt completion and the host has spare capacity (R6).
    {
      const int spins = avm_thread_spin_budget();
      if (spins > 0) {
        for (int s = 0; s < spins; ++s) {
          avm_thread_cpu_pause();
          state = __atomic_load_n(state_word, __ATOMIC_ACQUIRE);
          finished = row_sync_state_progress(state);
          if (state & ROW_SYNC_FLAG_CANCEL) return;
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
    state = __atomic_load_n(state_word, __ATOMIC_ACQUIRE);
    finished = row_sync_state_progress(state);
    if (state & ROW_SYNC_FLAG_CANCEL) return;
#if defined(ROW_MT_HAS_OS_SYNC_WAIT)
    if (__builtin_available(macOS 14.4, *)) {
      const int *const backend = row_mt_sync_backend_state(row_mt_sync);
      if (__atomic_load_n(backend, __ATOMIC_ACQUIRE) == 0) {
        const int needed = c + nsync;
        if (needed <= (int)ROW_SYNC_THRESH_MASK) {
          int registered = 0;
          for (;;) {
            finished = row_sync_state_progress(state);
            if (c <= finished - nsync) {
              *cached_safe_cols = finished - nsync;
              return;
            }
            if (state & ROW_SYNC_FLAG_CANCEL) return;
            const uint32_t desired =
                (state & ~(ROW_SYNC_FLAG_PARKED | ROW_SYNC_THRESH_FIELD_MASK)) |
                ROW_SYNC_FLAG_PARKED |
                (((uint32_t)needed & ROW_SYNC_THRESH_MASK)
                 << ROW_SYNC_THRESH_SHIFT);
            if (__atomic_compare_exchange_n(state_word, &state, desired, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
              registered = 1;
              break;
            }
          }
          if (registered) {
            int fell_back = 0;
            uint64_t wait_t0 = 0;
            for (;;) {
              finished = row_sync_state_progress(state);
              if (finished >= needed) break;
              if (state & ROW_SYNC_FLAG_CANCEL) break;
              if (wait_t0 == 0) wait_t0 = avm_thread_clock_ns();
              // Park atomically on the observed state word: a concurrent
              // publication or cancellation makes the wait return at once.
              if (os_sync_wait_on_address((void *)state_word,
                                          (uint64_t)state, sizeof(*state_word),
                                          OS_SYNC_WAIT_ON_ADDRESS_NONE) < 0 &&
                  (errno == EINVAL || errno == ENOSYS)) {
                fell_back = 1;
                break;
              }
              state = __atomic_load_n(state_word, __ATOMIC_ACQUIRE);
            }
            if (!fell_back) {
              if (wait_t0 != 0)
                avm_thread_spin_note(1, avm_thread_clock_ns() - wait_t0, 0);
              const uint32_t final_state =
                  row_mt_sync_clear_registration(state_word);
              (void)final_state;
              state = __atomic_load_n(state_word, __ATOMIC_ACQUIRE);
              finished = row_sync_state_progress(state);
              *cached_safe_cols = finished - nsync;
              return;
            }
            (void)row_mt_sync_clear_registration(state_word);
          }
        }
        // Keep the emergency registration path below on failure.
      }
    }
#endif
    pthread_mutex_t *const mutex = row_mt_sync_mutex(row_mt_sync, r - 1);
    pthread_mutex_lock(mutex);
#if defined(ROW_MT_HAS_OS_SYNC_WAIT)
    if (__builtin_available(macOS 14.4, *)) {
      int *const backend = row_mt_sync_backend_state(row_mt_sync);
      if (__atomic_load_n(backend, __ATOMIC_RELAXED) == 0) {
        __atomic_store_n(backend, 1, __ATOMIC_RELEASE);
      }
    }
#endif
    int *const wait_threshold = row_mt_sync_wait_threshold(row_mt_sync, r - 1);
    int *const fallback_waiters =
        row_mt_sync_fallback_waiters(row_mt_sync, r - 1);
    const int shared_emergency = row_mt_sync->emergency_cond_ != NULL;
    if (shared_emergency) {
      __atomic_fetch_add(fallback_waiters, 1, __ATOMIC_SEQ_CST);
    }
    __atomic_store_n(wait_threshold, c + nsync, __ATOMIC_SEQ_CST);

    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    const uint64_t cond_t0 = avm_thread_clock_ns();
    for (;;) {
      state = __atomic_load_n(state_word, __ATOMIC_SEQ_CST);
      finished = row_sync_state_progress(state);
      if (c <= finished - nsync) break;
      if (state & ROW_SYNC_FLAG_CANCEL) break;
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
  uint32_t *const state_word = row_mt_sync_state(row_mt_sync, r);
  // With unit distance and multiple columns, every reader requires progress
  // >= 1, so progress 0 cannot release any waiter. Omit that publication but
  // keep the blocked-producer QoS check. Width 1 c==0 is terminal below.
  if (!cancel_fanout && nsync == 1 && cols > 1 && c == 0) {
#if defined(__APPLE__)
    const uint32_t state = __atomic_load_n(state_word, __ATOMIC_ACQUIRE);
    int threshold = row_sync_state_threshold(state);
    if (threshold == 0)
      threshold = __atomic_load_n(row_mt_sync_wait_threshold(row_mt_sync, r),
                                  __ATOMIC_ACQUIRE);
    if (threshold != 0) row_mt_qos_promote_if_blocked(row_mt_sync, r);
#endif
    return;
  }
  int cur;
  int sig = 1;
  if (nsync == 1) {
    cur = (c < cols - 1) ? c : cols + 1;
  } else if (c < cols - 1) {
    cur = c;
    if (c % nsync) sig = 0;
  } else {
    cur = cols + nsync;
  }
  if (!sig) return;
  const int terminal = (c >= cols - 1);
  uint32_t old = __atomic_load_n(state_word, __ATOMIC_RELAXED);
  uint32_t new_state;
  for (;;) {
    new_state = (old & ~ROW_SYNC_PROGRESS_FIELD_MASK) |
                (((uint32_t)(cur + 1) & ROW_SYNC_PROGRESS_MASK)
                 << ROW_SYNC_PROGRESS_SHIFT);
    if (cancel_fanout) new_state |= ROW_SYNC_FLAG_CANCEL;
    // Primary waiters synchronize solely on this word, so a release CAS is
    // sufficient. Fallback condition-variable waiters still use the
    // sequentially consistent registration handshake below.
    const int memorder =
        (cancel_fanout || new_state & ROW_SYNC_FLAG_PARKED)
            ? __ATOMIC_ACQ_REL
            : __ATOMIC_RELEASE;
    if (__atomic_compare_exchange_n(state_word, &old, new_state, 0, memorder,
                                    __ATOMIC_RELAXED))
      break;
  }
  const int previous = row_sync_state_progress(old);
  if (cancel_fanout) {
#if defined(ROW_MT_HAS_OS_SYNC_WAIT)
    if (__builtin_available(macOS 14.4, *)) {
      (void)os_sync_wake_by_address_all(state_word, sizeof(*state_word),
                                        OS_SYNC_WAKE_BY_ADDRESS_NONE);
    }
#endif
    row_mt_sync_wake_cond(row_mt_sync, r, 1);
    return;
  }
  const int state_parked = (new_state & ROW_SYNC_FLAG_PARKED) != 0;
  const int state_threshold = row_sync_state_threshold(new_state);
  int primary_wake = 0;
  if (state_parked && (terminal || cur >= state_threshold) &&
      (terminal || previous < state_threshold)) {
    primary_wake = 1;
  }
#if defined(__APPLE__)
  if (state_parked && cur < state_threshold) {
    row_mt_qos_promote_if_blocked(row_mt_sync, r);
  }
#endif
  int *const wait_threshold = row_mt_sync_wait_threshold(row_mt_sync, r);
  const int fb_threshold =
      __atomic_load_n(wait_threshold, __ATOMIC_SEQ_CST);
  if (fb_threshold != 0 && cur < fb_threshold) {
#if defined(__APPLE__)
    row_mt_qos_promote_if_blocked(row_mt_sync, r);
#endif
  }
  const int fb_wake = fb_threshold != 0 && cur >= fb_threshold &&
                      (terminal || previous < fb_threshold);
  if (!primary_wake && !fb_wake) return;
#if defined(ROW_MT_HAS_OS_SYNC_WAIT)
  if (__builtin_available(macOS 14.4, *)) {
    const int *const backend = row_mt_sync_backend_state(row_mt_sync);
    if (__atomic_load_n(backend, __ATOMIC_ACQUIRE) == 0) {
      if (primary_wake) {
        (void)os_sync_wake_by_address_any(state_word, sizeof(*state_word),
                                          OS_SYNC_WAKE_BY_ADDRESS_NONE);
      }
      if (fb_wake) {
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
      }
      return;
    }
  }
#endif
  if (fb_wake) row_mt_sync_wake_cond(row_mt_sync, r, 0);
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
    const char *const fallback_env = getenv("AV2_ROW_SYNC_FALLBACK");
    const int force_fallback =
        fallback_env != NULL && atoi(fallback_env) != 0 ? 1 : 0;
    __atomic_store_n(row_mt_sync_backend_state(row_mt_sync), force_fallback,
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
      if (this_tile->row_coding_states != NULL) {
        avm_free(this_tile->row_coding_states);
        this_tile->row_coding_states = NULL;
      }
      this_tile->num_row_coding_states = 0;
    }
  }
  enc_row_mt->allocated_rows = 0;
  enc_row_mt->allocated_cols = 0;
  enc_row_mt->allocated_tile_cols = 0;
  enc_row_mt->allocated_tile_rows = 0;
  enc_row_mt->allocated_cdf_update_mode = -1;
  avm_free(enc_row_mt->row_tctx_pool);
  enc_row_mt->row_tctx_pool = NULL;
  avm_free(enc_row_mt->row_tctx_free_stack);
  enc_row_mt->row_tctx_free_stack = NULL;
  enc_row_mt->row_tctx_pool_size = 0;
  avm_free(enc_row_mt->row_coarse_ckpts);
  enc_row_mt->row_coarse_ckpts = NULL;
  avm_free(enc_row_mt->row_coarse_seq);
  enc_row_mt->row_coarse_seq = NULL;
  enc_row_mt->row_coarse_ckpt_tiles = 0;
  avm_free(enc_row_mt->row_cost_history);
  enc_row_mt->row_cost_history = NULL;
  avm_free(enc_row_mt->row_delay_history);
  enc_row_mt->row_delay_history = NULL;
  enc_row_mt->row_cost_rows = 0;
  enc_row_mt->row_cost_valid = 0;
  enc_row_mt->row_cost_frames = 0;
  avm_free(enc_row_mt->worker_seed_mb);
  enc_row_mt->worker_seed_mb = NULL;
  avm_free(enc_row_mt->worker_seed_winner_stats);
  enc_row_mt->worker_seed_winner_stats = NULL;
  avm_free(enc_row_mt->worker_seed_nmv);
  enc_row_mt->worker_seed_nmv = NULL;
  avm_free(enc_row_mt->worker_seed_dv);
  enc_row_mt->worker_seed_dv = NULL;
  enc_row_mt->worker_setup.valid = 0;
  avm_free(enc_row_mt->retired_nodes);
  enc_row_mt->retired_nodes = NULL;
  enc_row_mt->retired_base = 0;
  enc_row_mt->retired_active = 0;
}

#define ROW_MT_MODEL_MAX_TILES 128
typedef struct RowMtModelTile {
  int rows;
  int cols;
  int capacity;
  const double *row_cost;
  const double *row_delay;
} RowMtModelTile;

static AVM_INLINE int64_t row_mt_clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

// Predict completion time of the row wavefront for num_workers workers. With
// measured per-row costs (R13) the model weights each row's execution and the
// top-right dependency delay by that tile's sampled costs, falling back to one
// unit per superblock column when no history matches the frame geometry.
static double row_mt_model_finish(const RowMtModelTile *spec, int num_tiles,
                                  int num_workers) {
  int next_row[ROW_MT_MODEL_MAX_TILES];
  double last_start[ROW_MT_MODEL_MAX_TILES];
  double last_cost[ROW_MT_MODEL_MAX_TILES];
  int owners[ROW_MT_MODEL_MAX_TILES];
  double worker_free[MAX_NUM_THREADS];
  int worker_last[MAX_NUM_THREADS];
  int total_rows = 0;
  int claimed = 0;
  double finish_max = 0.0;
  const double k_inf = 1e300;
  for (int t = 0; t < num_tiles; t++) {
    next_row[t] = 0;
    last_start[t] = 0.0;
    last_cost[t] = (double)spec[t].cols;
    owners[t] = 0;
    total_rows += spec[t].rows;
  }
  for (int w = 0; w < num_workers; w++) {
    worker_free[w] = 0.0;
    worker_last[w] = -1;
  }
  while (claimed < total_rows) {
    int wi = -1;
    double tfree = k_inf;
    for (int w = 0; w < num_workers; w++) {
      if (worker_free[w] < tfree) {
        tfree = worker_free[w];
        wi = w;
      }
    }
    if (wi < 0 || tfree >= k_inf * 0.5) return k_inf;
    if (worker_last[wi] >= 0) {
      owners[worker_last[wi]]--;
      worker_last[wi] = -1;
    }
    int best = -1;
    int best_ready = 0;
    double best_score = -1.0;
    for (int t = 0; t < num_tiles; t++) {
      if (next_row[t] >= spec[t].rows) continue;
      if (owners[t] >= spec[t].capacity) continue;
      const int cols = spec[t].cols;
      double ready_time = 0.0;
      if (next_row[t] > 0) {
        const double prev_col_cost =
            cols > 0 ? last_cost[t] / (double)cols : 1.0;
        ready_time =
            last_start[t] + AVMMIN(2, cols) * prev_col_cost;
        if (spec[t].row_delay != NULL)
          ready_time += spec[t].row_delay[next_row[t]];
      }
      const int ready = ready_time <= tfree + 1e-9;
      const int remaining_rows = spec[t].rows - next_row[t];
      const double score =
          (double)(remaining_rows * spec[t].cols) / (double)(owners[t] + 1);
      if (ready > best_ready ||
          (ready == best_ready && score > best_score)) {
        best_ready = ready;
        best_score = score;
        best = t;
      }
    }
    if (best < 0) {
      worker_free[wi] = k_inf;
      continue;
    }
    const int cols = spec[best].cols;
    double start = tfree;
    if (next_row[best] > 0) {
      const double prev_col_cost =
          cols > 0 ? last_cost[best] / (double)cols : 1.0;
      double dep = last_start[best] + AVMMIN(2, cols) * prev_col_cost;
      if (spec[best].row_delay != NULL)
        dep += spec[best].row_delay[next_row[best]];
      if (dep > start) start = dep;
    }
    const double row_cost =
        spec[best].row_cost != NULL
            ? AVMMAX(1.0, spec[best].row_cost[next_row[best]])
            : (double)cols;
    const double finish = start + row_cost;
    last_start[best] = start;
    last_cost[best] = row_cost;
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
                                                 int max_workers,
                                                 AV2EncRowMultiThreadInfo *erm,
                                                 int mi_row_start_unused) {
  (void)mi_row_start_unused;
  const int num_tiles = cm->tiles.cols * cm->tiles.rows;
  if (max_workers <= 1 || num_tiles > ROW_MT_MODEL_MAX_TILES) return max_workers;
  RowMtModelTile spec[ROW_MT_MODEL_MAX_TILES];
  int max_rows = 0;
  int total_rows = 0;
  const int use_history =
      erm->row_cost_valid && erm->row_cost_rows > 0 &&
      erm->row_cost_tile_cols == cm->tiles.cols &&
      erm->row_cost_tile_rows == cm->tiles.rows;
  for (int t = 0; t < num_tiles; t++) {
    const TileInfo *const tile_info = &tile_data[t].tile_info;
    const int rows = av2_get_sb_rows_in_tile(cm, *tile_info);
    const int cols = av2_get_sb_cols_in_tile(cm, *tile_info);
    spec[t].rows = rows;
    spec[t].cols = cols;
    spec[t].capacity = AVMMIN((cols + 1) >> 1, rows);
    spec[t].row_cost =
        use_history ? &erm->row_cost_history[t * erm->row_cost_rows] : NULL;
    spec[t].row_delay =
        use_history ? &erm->row_delay_history[t * erm->row_cost_rows] : NULL;
    if (rows > max_rows) max_rows = rows;
    total_rows += rows;
  }
  if (max_rows > 9 || total_rows > 256) return max_workers;
  double best_pred = 1e300;
  int best_n = 1;
  const double wake_unit = use_history ? 25000.0 : 0.35;
  for (int n = 1; n <= max_workers; n++) {
    const double finish = row_mt_model_finish(spec, num_tiles, n);
    const double predicted = finish + wake_unit * (double)n;
    // Prefer the smallest team whose predicted latency is near the minimum.
    if (predicted < best_pred * 0.995) {
      best_pred = predicted;
      best_n = n;
    }
  }
  if (use_history && best_n < max_workers && erm->last_team_width == best_n &&
      erm->row_team_probe_countdown <= 0) {
    // Periodically probe one wider team so history can adapt to phase changes.
    erm->row_team_probe_countdown = 24;
    return best_n + 1;
  }
  if (erm->row_team_probe_countdown > 0) erm->row_team_probe_countdown--;
  erm->last_team_width = best_n;
  return best_n;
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

typedef struct TileMtCodingDispatch {
  int next_index;
  int num_tiles;
  int order[MAX_TILE_ROWS * MAX_TILE_COLS];
} TileMtCodingDispatch;

// Predicted whole-tile coding work from realized SB coverage, zeroing tiles
// marked inactive by the frame's active bitmap and weighting equal-sized tiles
// by recent normalized compute cost (R14). Descending order feeds the shared
// dynamic tile queue.
static AVM_INLINE double tile_mt_predicted_work(AV2_COMP *cpi,
                                                const TileDataEnc *tile,
                                                int tile_index) {
  AV2_COMMON *const cm = &cpi->common;
  const AV2EncRowMultiThreadInfo *const erm = &cpi->mt_info.enc_row_mt;
  const TileInfo *const tile_info = &tile->tile_info;
  const int rows = av2_get_sb_rows_in_tile(cm, *tile_info);
  const int cols = av2_get_sb_cols_in_tile(cm, *tile_info);
  int active = 1;
  if (cm->bru.enabled) {
    const uint8_t *const bitmap = cm->tiles.tile_active_bitmap;
    active = (bitmap[tile_index >> 3] >> (tile_index & 7)) & 1;
  }
  if (!active) return 0.0;
  const double area = (double)rows * (double)cols;
  if (erm->tile_work_valid && tile_index < MAX_TILE_ROWS * MAX_TILE_COLS &&
      erm->tile_work_ewma[tile_index] > 0.0)
    return area * erm->tile_work_ewma[tile_index];
  return area;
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
            const int prev_finished = row_mt_sync_progress_load(
                row_mt_sync, next_row_in_tile - 1, __ATOMIC_ACQUIRE);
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
  const int finished =
      row_mt_sync_progress_load(row_mt_sync, r - 1, __ATOMIC_ACQUIRE);
  return c <= finished - nsync;
#else
  (void)row_mt_sync_ptr;
  (void)r;
  (void)c;
  return 1;
#endif
}

// Furthest predecessor column currently safe for this consumer row. The
// consumer can advance through this whole prefix before issuing another wait.
int av2_fp_row_sync_available(void *row_mt_sync_ptr, int r) {
#if CONFIG_MULTITHREAD
  if (r <= 0) return INT_MAX;
  AV2EncRowMultiThreadSync *const row_mt_sync =
      (AV2EncRowMultiThreadSync *)row_mt_sync_ptr;
  const int nsync = row_mt_sync->sync_range;
  const int finished = __atomic_load_n(
      row_mt_sync_finished_cols(row_mt_sync, r - 1), __ATOMIC_ACQUIRE);
  return finished - nsync;
#else
  (void)row_mt_sync_ptr;
  (void)r;
  return INT_MAX;
#endif
}

// True when a successor has registered a wait threshold on this row's
// publication word. Producers use this to never skip a registered wake.
int av2_fp_row_has_waiter(void *row_mt_sync_ptr, int r) {
#if CONFIG_MULTITHREAD
  AV2EncRowMultiThreadSync *const row_mt_sync =
      (AV2EncRowMultiThreadSync *)row_mt_sync_ptr;
  const int threshold = __atomic_load_n(row_mt_sync_wait_threshold(row_mt_sync, r),
                                        __ATOMIC_ACQUIRE);
  return threshold != 0;
#else
  (void)row_mt_sync_ptr;
  (void)r;
  return 0;
#endif
}

// Generation-tagged reservation of one first-pass row. Returns 1 if this lane
// claimed the unstarted row, 0 if another lane already owns it.
int av2_fp_row_try_reserve(void *cpi_ptr, int row) {
  AV2_COMP *const cpi = (AV2_COMP *)cpi_ptr;
  FirstPassData *const fd = &cpi->firstpass_data;
  if (fd->fp_row_state == NULL || row < 0 || row >= fd->fp_row_rows) return 0;
  const int gen = fd->fp_row_generation;
  int state = __atomic_load_n(&fd->fp_row_state[row], __ATOMIC_RELAXED);
  if (state == gen) return 0;
  while (!__atomic_compare_exchange_n(&fd->fp_row_state[row], &state, gen, 0,
                                      __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
    if (state == gen) return 0;
  }
  return 1;
}

// Single-tile LAP dispatch: lanes keep cyclic row ownership as a locality
// hint, but unstarted rows are generation-tagged reservations that any lane
// may reclaim. A lane always prefers its next home row; when no unclaimed home
// row remains it steals the oldest unstarted row, so a paused or slow lane
// cannot hold future work behind a convoy. Raw motion sums are accumulated by
// the actual worker slot, one contribution per executed row.
static int fp_enc_row_mt_cycle_worker_hook(void *arg1, void *unused) {
  EncWorkerData *const thread_data = (EncWorkerData *)arg1;
  AV2_COMP *const cpi = thread_data->cpi;
  const int thread_id = thread_data->thread_id;
  const int team_size = cpi->firstpass_data.fp_cycle_team_size;
  TileDataEnc *const this_tile = &cpi->tile_data[0];
  const TileInfo *const tile_info = &this_tile->tile_info;
  const int num_rows = av2_get_mb_rows_in_tile(this_tile->tile_info);
  (void)unused;

  assert(team_size > 0);
  const int enable_qos = thread_id != 0;
  int64_t raw_motion_err_sum = 0;
  int next_home = thread_id;
  for (;;) {
    int chosen = -1;
    while (next_home < num_rows) {
      const int row_in_tile = next_home;
      next_home += team_size;
      if (av2_fp_row_try_reserve(cpi, row_in_tile)) {
        chosen = row_in_tile;
        break;
      }
    }
    if (chosen < 0) {
      for (int row_in_tile = 0; row_in_tile < num_rows; ++row_in_tile) {
        if (av2_fp_row_try_reserve(cpi, row_in_tile)) {
          chosen = row_in_tile;
          break;
        }
      }
    }
    if (chosen < 0) break;
    if (enable_qos) row_mt_qos_begin_row();
    const int mi_row = tile_info->mi_row_start + chosen * FP_MIB_SIZE;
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

static void enc_worker_apply_setup(AV2_COMP *cpi, EncWorkerData *worker_data);
static void enc_worker_publish_retirement(AV2_COMP *cpi,
                                          EncWorkerData *worker_data);

typedef struct RowMtTileSched {
  _Alignas(64) uint64_t cursor_active;  // (next_row << 32) | active_rows
  _Alignas(64) int unfinished;          // rows not finished in this tile
  _Alignas(64) uint64_t *ready_bits;
  int rows;
  int capacity;
  int sb_cols;
  int tile_index;
} RowMtTileSched;

typedef struct RowMtCodingSched {
  AV2_COMP *cpi;
  AV2_COMMON *cm;
  MultiThreadInfo *mt_info;
  AV2EncRowMultiThreadInfo *erm;
  int num_tiles;
  int tile_cols;
  int tile_rows;
  int num_workers;
  int ready_words;
  int busy_words;
  RowMtTileSched *tiles;
  uint64_t *ready_storage;
  uint64_t *busy_tiles;
  _Alignas(64) int unfinished_rows;  // atomic total
  _Alignas(64) int abort;            // atomic
  int span_budget;
  int cdf_mode;
#if CONFIG_MULTITHREAD
  pthread_mutex_t wait_mutex;
  pthread_cond_t wait_cond;
#endif
  _Alignas(64) int idle_waiters;      // atomic
  _Alignas(64) uint64_t pending_mask; // atomic aux worker bits to launch
  _Alignas(64) uint64_t launched_mask;  // atomic workers launched
  int initial_workers;
} RowMtCodingSched;

static AVM_INLINE uint64_t row_mt_pack_cursor(int next_row, int active) {
  return ((uint64_t)(uint32_t)next_row << 32) | (uint32_t)active;
}

static AVM_INLINE int row_tctx_pop(AV2EncRowMultiThreadInfo *erm) {
  int slot = -1;
  while (__atomic_test_and_set(&erm->row_tctx_lock, __ATOMIC_ACQUIRE)) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
  }
  if (erm->row_tctx_free_top > 0)
    slot = erm->row_tctx_free_stack[--erm->row_tctx_free_top];
  __atomic_clear(&erm->row_tctx_lock, __ATOMIC_RELEASE);
  return slot;
}

static AVM_INLINE void row_tctx_push(AV2EncRowMultiThreadInfo *erm, int slot) {
  if (slot < 0) return;
  while (__atomic_test_and_set(&erm->row_tctx_lock, __ATOMIC_ACQUIRE)) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
  }
  if (erm->row_tctx_free_top < erm->row_tctx_pool_size)
    erm->row_tctx_free_stack[erm->row_tctx_free_top++] = slot;
  __atomic_clear(&erm->row_tctx_lock, __ATOMIC_RELEASE);
}

static AVM_INLINE int row_mt_col_ready(AV2_COMP *cpi,
                                       const RowMtCodingRowState *row, int col) {
  if (row->sb_row == 0) return 1;
  TileDataEnc *const tile = &cpi->tile_data[row->tile_index];
  const int nsync = tile->row_mt_sync.sync_range;
  const int prev = row_mt_sync_progress_load(&tile->row_mt_sync,
                                             row->sb_row - 1, __ATOMIC_ACQUIRE);
  return col <= prev - nsync;
}

static AVM_INLINE int row_mt_tile_row_start_ready(AV2_COMP *cpi,
                                                  int tile_index, int row_idx) {
  if (row_idx <= 0) return 1;
  TileDataEnc *const tile = &cpi->tile_data[tile_index];
  const int nsync = tile->row_mt_sync.sync_range;
  const int prev = row_mt_sync_progress_load(&tile->row_mt_sync, row_idx - 1,
                                             __ATOMIC_ACQUIRE);
  return prev >= nsync;
}

static AVM_INLINE int row_mt_mark_ready(RowMtTileSched *ts,
                                        RowMtCodingRowState *row) {
  const int row_idx = row->sb_row;
  const int w = row_idx >> 6;
  const uint64_t bit = (uint64_t)1 << (row_idx & 63);
  const uint64_t old =
      __atomic_fetch_or(&ts->ready_bits[w], bit, __ATOMIC_ACQ_REL);
  return (old & bit) == 0;
}

static AVM_INLINE void row_mt_clear_ready(RowMtTileSched *ts, int row_idx) {
  const int w = row_idx >> 6;
  const uint64_t bit = (uint64_t)1 << (row_idx & 63);
  __atomic_fetch_and(&ts->ready_bits[w], ~bit, __ATOMIC_ACQ_REL);
}

#if CONFIG_MULTITHREAD
static void row_mt_sched_signal(RowMtCodingSched *sched) {
  if (__atomic_load_n(&sched->idle_waiters, __ATOMIC_SEQ_CST) == 0) return;
  pthread_mutex_lock(&sched->wait_mutex);
  pthread_cond_broadcast(&sched->wait_cond);
  pthread_mutex_unlock(&sched->wait_mutex);
}
#else
static void row_mt_sched_signal(RowMtCodingSched *sched) { (void)sched; }
#endif

static void row_mt_launch_pending(RowMtCodingSched *sched, int max_launch) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  while (max_launch > 0) {
    uint64_t pending = __atomic_load_n(&sched->pending_mask, __ATOMIC_ACQUIRE);
    if (!pending) break;
    const int id = __builtin_ctzll(pending);
    const uint64_t bit = (uint64_t)1 << id;
    if (!__atomic_compare_exchange_n(&sched->pending_mask, &pending,
                                     pending & ~bit, 0, __ATOMIC_ACQ_REL,
                                     __ATOMIC_ACQUIRE))
      continue;
    AVxWorker *const worker = &sched->mt_info->workers[id];
    worker->data2 = sched;
    worker->had_error = 0;
    __atomic_fetch_or(&sched->launched_mask, bit, __ATOMIC_RELEASE);
    winterface->launch(worker);
    max_launch--;
  }
}

// Non-destructive check used under the wait lock so a readiness update that
// races with the failed claim either is observed here or wakes us afterwards.
static int row_mt_has_work(RowMtCodingSched *sched, int thread_id) {
  if (__atomic_load_n(&sched->unfinished_rows, __ATOMIC_ACQUIRE) <= 0)
    return 0;
  const int home = sched->erm->thread_id_to_tile_id[thread_id] >= 0
                       ? sched->erm->thread_id_to_tile_id[thread_id]
                       : thread_id % sched->num_tiles;
  const int words = sched->busy_words;
  for (int step = 0; step <= words; ++step) {
    int tile_id;
    if (step == 0) {
      tile_id = home;
    } else {
      const int w = ((thread_id % words) + step - 1) % words;
      uint64_t bits =
          __atomic_load_n(&sched->busy_tiles[w], __ATOMIC_ACQUIRE);
      if (!bits) continue;
      const int b = __builtin_ctzll(bits);
      tile_id = w * 64 + b;
      if (tile_id >= sched->num_tiles) continue;
    }
    if (tile_id < 0 || tile_id >= sched->num_tiles) continue;
    RowMtTileSched *const ts = &sched->tiles[tile_id];
    for (int w = 0; w < sched->ready_words; ++w) {
      if (__atomic_load_n(&ts->ready_bits[w], __ATOMIC_ACQUIRE) != 0)
        return 1;
    }
    uint64_t packed = __atomic_load_n(&ts->cursor_active, __ATOMIC_ACQUIRE);
    const int next_row = (int)(packed >> 32);
    const int active = (int)(uint32_t)packed;
    if (next_row < ts->rows && active < ts->capacity &&
        row_mt_tile_row_start_ready(sched->cpi, tile_id, next_row))
      return 1;
  }
  return 0;
}

static void row_mt_sched_wait(RowMtCodingSched *sched, int thread_id) {
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&sched->wait_mutex);
  __atomic_fetch_add(&sched->idle_waiters, 1, __ATOMIC_SEQ_CST);
  while (__atomic_load_n(&sched->unfinished_rows, __ATOMIC_SEQ_CST) > 0 &&
         !__atomic_load_n(&sched->abort, __ATOMIC_ACQUIRE) &&
         !__atomic_load_n(&sched->erm->row_mt_exit, __ATOMIC_ACQUIRE) &&
         !row_mt_has_work(sched, thread_id)) {
    pthread_cond_wait(&sched->wait_cond, &sched->wait_mutex);
  }
  __atomic_fetch_sub(&sched->idle_waiters, 1, __ATOMIC_SEQ_CST);
  pthread_mutex_unlock(&sched->wait_mutex);
#else
  (void)sched;
  (void)thread_id;
#endif
}

static RowMtCodingRowState *row_mt_claim_ready_row(RowMtCodingSched *sched,
                                                   int tile_id,
                                                   int thread_id) {
  RowMtTileSched *const ts = &sched->tiles[tile_id];
  TileDataEnc *const tile = &sched->cpi->tile_data[tile_id];
  for (int w = 0; w < sched->ready_words; ++w) {
    uint64_t bits = __atomic_load_n(&ts->ready_bits[w], __ATOMIC_ACQUIRE);
    while (bits) {
      const int b = __builtin_ctzll(bits);
      bits &= bits - 1;
      const int row_idx = w * 64 + b;
      if (row_idx >= ts->rows) continue;
      RowMtCodingRowState *const row = &tile->row_coding_states[row_idx];
      if (__atomic_load_n(&row->state, __ATOMIC_ACQUIRE) != 1) {
        row_mt_clear_ready(ts, row_idx);
        continue;
      }
      const int col = __atomic_load_n(&row->next_sb_col, __ATOMIC_RELAXED);
      if (col >= row->sb_cols || !row_mt_col_ready(sched->cpi, row, col)) {
        row_mt_clear_ready(ts, row_idx);
        continue;
      }
      int expected = -1;
      if (__atomic_compare_exchange_n(&row->owner, &expected, thread_id, 0,
                                      __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        row_mt_clear_ready(ts, row_idx);
        if (__atomic_load_n(&row->state, __ATOMIC_ACQUIRE) != 1) {
          __atomic_store_n(&row->owner, -1, __ATOMIC_RELEASE);
          continue;
        }
        if (!row_mt_col_ready(sched->cpi, row,
                              __atomic_load_n(&row->next_sb_col,
                                              __ATOMIC_RELAXED))) {
          __atomic_store_n(&row->owner, -1, __ATOMIC_RELEASE);
          continue;
        }
        return row;
      }
    }
  }
  return NULL;
}

static RowMtCodingRowState *row_mt_claim_new_row(RowMtCodingSched *sched,
                                                 int tile_id, int thread_id) {
  AV2_COMP *const cpi = sched->cpi;
  RowMtTileSched *const ts = &sched->tiles[tile_id];
  TileDataEnc *const tile = &cpi->tile_data[tile_id];
  for (;;) {
    uint64_t packed = __atomic_load_n(&ts->cursor_active, __ATOMIC_ACQUIRE);
    const int next_row = (int)(packed >> 32);
    const int active = (int)(uint32_t)packed;
    if (next_row >= ts->rows || active >= ts->capacity) return NULL;
    if (!row_mt_tile_row_start_ready(cpi, tile_id, next_row)) return NULL;
    const int slot = row_tctx_pop(sched->erm);
    if (slot < 0) return NULL;
    const uint64_t desired = row_mt_pack_cursor(next_row + 1, active + 1);
    if (!__atomic_compare_exchange_n(&ts->cursor_active, &packed, desired, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      row_tctx_push(sched->erm, slot);
      continue;
    }
    RowMtCodingRowState *const row = &tile->row_coding_states[next_row];
    const TileInfo *const tile_info = &tile->tile_info;
    row->tile_index = tile_id;
    row->sb_row = next_row;
    row->mi_row = tile_info->mi_row_start + next_row * cpi->common.mib_size;
    row->next_sb_col = 0;
    row->state = 1;
    row->owner = thread_id;
    row->ready = 0;
    row->started = 0;
    row->tctx_slot = slot;
    row->tctx = &sched->erm->row_tctx_pool[slot];
    row->compute_ticks = 0;
    row->wait_ticks = 0;
    __atomic_store_n(&row->state, 1, __ATOMIC_RELEASE);
    av2_row_mt_init_row_state(cpi, row);
    return row;
  }
}

static RowMtCodingRowState *row_mt_try_claim_tile(RowMtCodingSched *sched,
                                                  int tile_id,
                                                  int thread_id) {
  if (tile_id < 0 || tile_id >= sched->num_tiles) return NULL;
  RowMtCodingRowState *row =
      row_mt_claim_ready_row(sched, tile_id, thread_id);
  if (row != NULL) return row;
  return row_mt_claim_new_row(sched, tile_id, thread_id);
}

static RowMtCodingRowState *row_mt_claim_span(RowMtCodingSched *sched,
                                              int thread_id) {
  if (__atomic_load_n(&sched->unfinished_rows, __ATOMIC_ACQUIRE) <= 0)
    return NULL;
  const int home = sched->erm->thread_id_to_tile_id[thread_id] >= 0
                       ? sched->erm->thread_id_to_tile_id[thread_id]
                       : thread_id % sched->num_tiles;
  RowMtCodingRowState *row = row_mt_try_claim_tile(sched, home, thread_id);
  if (row != NULL) return row;
  const int words = sched->busy_words;
  for (int step = 0; step < words; ++step) {
    const int w = ((thread_id % words) + step) % words;
    uint64_t bits = __atomic_load_n(&sched->busy_tiles[w], __ATOMIC_ACQUIRE);
    while (bits) {
      const int b = __builtin_ctzll(bits);
      bits &= bits - 1;
      const int tile_id = w * 64 + b;
      if (tile_id >= sched->num_tiles) continue;
      row = row_mt_try_claim_tile(sched, tile_id, thread_id);
      if (row != NULL) return row;
    }
  }
  return row_mt_try_claim_tile(sched, home, thread_id);
}

static void row_mt_finish_row(RowMtCodingSched *sched,
                              RowMtCodingRowState *row) {
  const int tile_id = row->tile_index;
  RowMtTileSched *const ts = &sched->tiles[tile_id];
  __atomic_store_n(&row->state, 2, __ATOMIC_RELEASE);
  __atomic_store_n(&row->owner, -1, __ATOMIC_RELEASE);
  row_tctx_push(sched->erm, row->tctx_slot);
  row->tctx = NULL;
  row->tctx_slot = -1;
  uint64_t packed = __atomic_load_n(&ts->cursor_active, __ATOMIC_ACQUIRE);
  for (;;) {
    const int next_row = (int)(packed >> 32);
    const int active = (int)(uint32_t)packed;
    const uint64_t desired =
        row_mt_pack_cursor(next_row, AVMMAX(0, active - 1));
    if (__atomic_compare_exchange_n(&ts->cursor_active, &packed, desired, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
      break;
  }
  if (__atomic_sub_fetch(&ts->unfinished, 1, __ATOMIC_ACQ_REL) == 0) {
    const int w = tile_id >> 6;
    const uint64_t bit = (uint64_t)1 << (tile_id & 63);
    __atomic_fetch_and(&sched->busy_tiles[w], ~bit, __ATOMIC_ACQ_REL);
  }
  __atomic_sub_fetch(&sched->unfinished_rows, 1, __ATOMIC_ACQ_REL);
  row_mt_sched_signal(sched);
}

static void row_mt_release_row(RowMtCodingSched *sched,
                               RowMtCodingRowState *row) {
  const int tile_id = row->tile_index;
  RowMtTileSched *const ts = &sched->tiles[tile_id];
  __atomic_store_n(&row->owner, -1, __ATOMIC_RELEASE);
  if (row->next_sb_col < row->sb_cols &&
      row_mt_col_ready(sched->cpi, row, row->next_sb_col)) {
    if (row_mt_mark_ready(ts, row)) row_mt_sched_signal(sched);
  }
}

void av2_row_mt_sched_notify_progress(AV2_COMP *cpi, int tile_index,
                                      int sb_row) {
  AV2EncRowMultiThreadInfo *const erm = &cpi->mt_info.enc_row_mt;
  RowMtCodingSched *const sched = (RowMtCodingSched *)erm->coding_sched;
  if (sched == NULL || tile_index < 0 ||
      tile_index >= sched->num_tiles)
    return;
  RowMtTileSched *const ts = &sched->tiles[tile_index];
  TileDataEnc *const tile = &cpi->tile_data[tile_index];
  int wake = 0;
  int activate = 0;
  const int next_r = sb_row + 1;
  if (next_r < ts->rows) {
    RowMtCodingRowState *const nrow = &tile->row_coding_states[next_r];
    if (__atomic_load_n(&nrow->state, __ATOMIC_ACQUIRE) == 1 &&
        __atomic_load_n(&nrow->owner, __ATOMIC_ACQUIRE) < 0) {
      const int col =
          __atomic_load_n(&nrow->next_sb_col, __ATOMIC_RELAXED);
      if (col < nrow->sb_cols && row_mt_col_ready(cpi, nrow, col)) {
        if (row_mt_mark_ready(ts, nrow)) wake = 1;
        activate = 1;
      }
    }
    const uint64_t packed =
        __atomic_load_n(&ts->cursor_active, __ATOMIC_ACQUIRE);
    if ((int)(packed >> 32) == next_r &&
        row_mt_tile_row_start_ready(cpi, tile_index, next_r)) {
      wake = 1;
      activate = 1;
    }
  }
  if (wake) row_mt_sched_signal(sched);
  if (activate) row_mt_launch_pending(sched, 1);
}

void av2_row_mt_sched_abort(AV2_COMP *cpi) {
  AV2EncRowMultiThreadInfo *const erm = &cpi->mt_info.enc_row_mt;
  RowMtCodingSched *const sched = (RowMtCodingSched *)erm->coding_sched;
  if (sched == NULL) return;
  __atomic_store_n(&sched->abort, 1, __ATOMIC_RELEASE);
  row_mt_sched_signal(sched);
}

static int enc_row_mt_worker_hook(void *arg1, void *unused) {
  EncWorkerData *const thread_data = (EncWorkerData *)arg1;
  AV2_COMP *const cpi = thread_data->cpi;
  const int thread_id = thread_data->thread_id;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &cpi->mt_info.enc_row_mt;
  RowMtCodingSched *const sched = (RowMtCodingSched *)unused;

  EncWorkerSideState *const worker_side =
      enc_worker_side_state(&cpi->mt_info, thread_id);
  struct avm_internal_error_info *const error_info = &worker_side->error_info;
  MACROBLOCKD *const xd = &thread_data->td->mb.e_mbd;
  xd->error_info = error_info;

  if (setjmp(error_info->jmp)) {
    error_info->setjmp = 0;
    row_mt_qos_finish_row();
#if CONFIG_MULTITHREAD
    __atomic_store_n(&enc_row_mt->row_mt_exit, true, __ATOMIC_RELEASE);
#endif
    set_encoding_done(cpi);
    av2_row_mt_sched_abort(cpi);
    av2_free_pc_tree_recursive(thread_data->td->pc_root,
                               av2_num_planes(&cpi->common), 0, 0);
    thread_data->td->pc_root = NULL;
    return 0;
  }
  error_info->setjmp = 1;

  if (sched == NULL) {
    // Defensive serial fallback: run all rows of the single tile directly.
    AV2_COMMON *const cm = &cpi->common;
    TileDataEnc *const this_tile = &cpi->tile_data[0];
    const TileInfo *const tile_info = &this_tile->tile_info;
    if (cpi->sf.rt_sf.use_nonrd_partition) {
      thread_data->td->pc_root = av2_alloc_pc_tree_node(
          SHARED_PART, 0, 0, cm->sb_size, cm->sb_size, NULL, PARTITION_NONE,
          0, 1, cm->seq_params.subsampling_x, cm->seq_params.subsampling_y);
    }
    for (int current_mi_row = tile_info->mi_row_start;
         current_mi_row < tile_info->mi_row_end;
         current_mi_row += cm->mib_size)
      encode_row_mt_row(cpi, thread_data->td, this_tile, current_mi_row);
    av2_free_pc_tree_recursive(thread_data->td->pc_root, av2_num_planes(cm), 0,
                               0);
    thread_data->td->pc_root = NULL;
    error_info->setjmp = 0;
    return 1;
  }

  enc_worker_apply_setup(cpi, thread_data);
  AV2_COMMON *const cm = &cpi->common;
  if (cpi->sf.rt_sf.use_nonrd_partition) {
    thread_data->td->pc_root = av2_alloc_pc_tree_node(
        SHARED_PART, 0, 0, cm->sb_size, cm->sb_size, NULL, PARTITION_NONE, 0, 1,
        cm->seq_params.subsampling_x, cm->seq_params.subsampling_y);
  }

  int aborted = 0;
  for (;;) {
    if (__atomic_load_n(&sched->abort, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&enc_row_mt->row_mt_exit, __ATOMIC_ACQUIRE)) {
      aborted = 1;
      break;
    }
    RowMtCodingRowState *const row = row_mt_claim_span(sched, thread_id);
    if (row == NULL) {
      if (__atomic_load_n(&sched->unfinished_rows, __ATOMIC_ACQUIRE) <= 0) {
        row_mt_launch_pending(sched, sched->num_workers);
        break;
      }
      row_mt_sched_wait(sched, thread_id);
      continue;
    }
    const int64_t t0 = row_mt_clock_ns();
    const int res = av2_row_mt_encode_span(cpi, thread_data->td, row,
                                           sched->span_budget);
    row->compute_ticks += row_mt_clock_ns() - t0;
    if (res == ROW_MT_SPAN_DONE) {
      row_mt_finish_row(sched, row);
    } else if (res == ROW_MT_SPAN_MORE) {
      row_mt_release_row(sched, row);
    } else {
      __atomic_store_n(&row->owner, -1, __ATOMIC_RELEASE);
      aborted = 1;
      break;
    }
  }

  av2_free_pc_tree_recursive(thread_data->td->pc_root, av2_num_planes(cm), 0,
                             0);
  thread_data->td->pc_root = NULL;
  if (!aborted) enc_worker_publish_retirement(cpi, thread_data);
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
  enc_worker_apply_setup(cpi, thread_data);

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
    const int64_t tile_t0 = row_mt_clock_ns();
    av2_encode_tile(cpi, thread_data->td, tile_row, tile_col);
    if (t < MAX_TILE_ROWS * MAX_TILE_COLS)
      cpi->mt_info.enc_row_mt.tile_mt_elapsed[t] = row_mt_clock_ns() - tile_t0;
    worker_intrabc_used |= thread_data->td->intrabc_used;
    worker_deltaq_used |= thread_data->td->deltaq_used;
    worker_palette_pixels += thread_data->td->mb.palette_pixels;
  }
  thread_data->td->intrabc_used = worker_intrabc_used;
  thread_data->td->deltaq_used = worker_deltaq_used;
  thread_data->td->mb.palette_pixels = worker_palette_pixels;
  enc_worker_publish_retirement(cpi, thread_data);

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
  if (gm_sync->cond_ == NULL) {
    CHECK_MEM_ERROR(cm, gm_sync->cond_,
                    avm_malloc(sizeof(*(gm_sync->cond_))));
    if (gm_sync->cond_) pthread_cond_init(gm_sync->cond_, NULL);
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
  if (mt_info->lfmt_tracking) av2_lfmt_track_runnable_workers(num_workers);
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
  if (mt_info->lfmt_tracking) av2_lfmt_track_runnable_workers(-num_workers);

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

// R20: retiring worker counter reduction tree. Leaves are filled by workers
// as they finish coding; a worker pairs ready sibling subtrees upward while
// stragglers still run, so the controller folds one root after join.
static void enc_retirement_setup(AV2_COMP *cpi, int num_workers) {
  AV2_COMMON *const cm = &cpi->common;
  AV2EncRowMultiThreadInfo *const erm = &cpi->mt_info.enc_row_mt;
  if (num_workers < 1) num_workers = 1;
  int base = 1;
  while (base < num_workers) base <<= 1;
  if (erm->retired_nodes == NULL || erm->retired_base < base) {
    avm_free(erm->retired_nodes);
    erm->retired_nodes = NULL;
    const size_t bytes = (size_t)(2 * base) * sizeof(*erm->retired_nodes);
    CHECK_MEM_ERROR(cm, erm->retired_nodes,
                    (EncRetiredContrib *)avm_malloc(bytes));
    memset(erm->retired_nodes, 0, bytes);
    erm->retired_base = base;
  } else {
    memset(erm->retired_nodes, 0,
           (size_t)(2 * erm->retired_base) * sizeof(*erm->retired_nodes));
  }
  EncRetiredContrib *const nodes = erm->retired_nodes;
  base = erm->retired_base;
  for (int i = num_workers; i < base; ++i)
    nodes[base + i].state = 1;  // zero contribution leaf
  for (int n = base - 1; n >= 1; --n) {
    if (nodes[2 * n].state == 1 && nodes[2 * n + 1].state == 1)
      nodes[n].state = 1;  // empty subtree ready with zero contribution
  }
  erm->retired_num_workers = num_workers;
  erm->retired_active = 1;
}

static AVM_INLINE void combine_retired_contrib(EncRetiredContrib *dst,
                                               const EncRetiredContrib *src) {
  av2_accumulate_frame_counts(&dst->counts, &src->counts);
  combine_rd_counts(&dst->rd_counts, &src->rd_counts);
  dst->txb_split_count += src->txb_split_count;
  dst->palette_pixels += src->palette_pixels;
  dst->intrabc_used |= src->intrabc_used;
  dst->deltaq_used |= src->deltaq_used;
  dst->actual_num_seg1_blocks += src->actual_num_seg1_blocks;
  dst->actual_num_seg2_blocks += src->actual_num_seg2_blocks;
  dst->cnt_zeromv += src->cnt_zeromv;
  dst->tx_search_count += src->tx_search_count;
}

static void enc_worker_publish_retirement(AV2_COMP *cpi,
                                          EncWorkerData *worker_data) {
  AV2EncRowMultiThreadInfo *const erm = &cpi->mt_info.enc_row_mt;
  if (!erm->retired_active || erm->retired_nodes == NULL) return;
  const int num_workers = erm->retired_num_workers;
  const int id = worker_data->thread_id;
  if (id < 0 || id >= num_workers) return;
  const int base = erm->retired_base;
  EncRetiredContrib *const nodes = erm->retired_nodes;
  ThreadData *const td = worker_data->td;
  const int aux = (id > 0 && td != &cpi->td);
  EncRetiredContrib *const leaf = &nodes[base + id];
  if (aux) {
    memcpy(&leaf->counts, td->counts, sizeof(FRAME_COUNTS));
    leaf->rd_counts = td->rd_counts;
    leaf->txb_split_count = td->mb.txfm_search_info.txb_split_count;
    leaf->actual_num_seg1_blocks = td->mb.actual_num_seg1_blocks;
    leaf->actual_num_seg2_blocks = td->mb.actual_num_seg2_blocks;
    leaf->cnt_zeromv = td->mb.cnt_zeromv;
#if CONFIG_SPEED_STATS
    leaf->tx_search_count = td->mb.txfm_search_info.tx_search_count;
#else
    leaf->tx_search_count = 0;
#endif
  } else {
    memset(&leaf->counts, 0, sizeof(FRAME_COUNTS));
    memset(&leaf->rd_counts, 0, sizeof(RD_COUNTS));
    leaf->txb_split_count = 0;
    leaf->actual_num_seg1_blocks = 0;
    leaf->actual_num_seg2_blocks = 0;
    leaf->cnt_zeromv = 0;
    leaf->tx_search_count = 0;
  }
  leaf->palette_pixels = td->mb.palette_pixels;
  leaf->intrabc_used = td->intrabc_used;
  leaf->deltaq_used = td->deltaq_used;
  __atomic_store_n(&leaf->state, 1, __ATOMIC_RELEASE);

  int idx = base + id;
  while (idx > 1) {
    const int sib = idx ^ 1;
    if (__atomic_load_n(&nodes[sib].state, __ATOMIC_ACQUIRE) != 1) break;
    const int parent_idx = idx >> 1;
    int zero = 0;
    if (!__atomic_compare_exchange_n(&nodes[parent_idx].state, &zero, 3, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
      break;
    if (__atomic_load_n(&nodes[sib].state, __ATOMIC_ACQUIRE) != 1) {
      __atomic_store_n(&nodes[parent_idx].state, 0, __ATOMIC_RELEASE);
      break;
    }
    EncRetiredContrib *const parent = &nodes[parent_idx];
    parent->counts = nodes[idx].counts;
    parent->rd_counts = nodes[idx].rd_counts;
    parent->txb_split_count = nodes[idx].txb_split_count;
    parent->palette_pixels = nodes[idx].palette_pixels;
    parent->intrabc_used = nodes[idx].intrabc_used;
    parent->deltaq_used = nodes[idx].deltaq_used;
    parent->actual_num_seg1_blocks = nodes[idx].actual_num_seg1_blocks;
    parent->actual_num_seg2_blocks = nodes[idx].actual_num_seg2_blocks;
    parent->cnt_zeromv = nodes[idx].cnt_zeromv;
    parent->tx_search_count = nodes[idx].tx_search_count;
    combine_retired_contrib(parent, &nodes[sib]);
    __atomic_store_n(&nodes[idx].state, 2, __ATOMIC_RELEASE);
    __atomic_store_n(&nodes[sib].state, 2, __ATOMIC_RELEASE);
    __atomic_store_n(&parent->state, 1, __ATOMIC_RELEASE);
    idx = parent_idx;
  }
}

static AVM_INLINE void accumulate_counters_enc_workers(AV2_COMP *cpi,
                                                       int num_workers);

static AVM_INLINE void finalize_retired_enc_workers(AV2_COMP *cpi,
                                                    int num_workers) {
  AV2EncRowMultiThreadInfo *const erm = &cpi->mt_info.enc_row_mt;
  if (!erm->retired_active || erm->retired_nodes == NULL) return;
  EncRetiredContrib *const root = &erm->retired_nodes[1];
  if (__atomic_load_n(&root->state, __ATOMIC_ACQUIRE) != 1) {
    // Defensive fallback: fold directly from the still-live worker state with
    // the legacy post-join reduction path.
    erm->retired_active = 0;
    accumulate_counters_enc_workers(cpi, num_workers);
    return;
  }
  av2_accumulate_frame_counts(&cpi->counts, &root->counts);
  combine_rd_counts(&cpi->td.rd_counts, &root->rd_counts);
  cpi->td.mb.txfm_search_info.txb_split_count += root->txb_split_count;
#if CONFIG_SPEED_STATS
  cpi->td.mb.txfm_search_info.tx_search_count += root->tx_search_count;
#endif
  if (cpi->oxcf.q_cfg.aq_mode == CYCLIC_REFRESH_AQ) {
    cpi->td.mb.actual_num_seg1_blocks += root->actual_num_seg1_blocks;
    cpi->td.mb.actual_num_seg2_blocks += root->actual_num_seg2_blocks;
    cpi->td.mb.cnt_zeromv += root->cnt_zeromv;
  }
  cpi->palette_pixel_num += root->palette_pixels;
  cpi->intrabc_used |= root->intrabc_used;
  cpi->deltaq_used |= root->deltaq_used;
  dealloc_inter_modes_info_data(&cpi->td.mb);
  erm->retired_active = 0;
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
  (void)fr_precision;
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

// R19: apply the frozen per-frame seed to a worker on its owning thread.
static void enc_worker_apply_setup(AV2_COMP *cpi, EncWorkerData *worker_data) {
  if (!worker_data->setup_pending) return;
  worker_data->setup_pending = 0;
  const int i = worker_data->thread_id;
  ThreadData *const td = worker_data->td;
  if (i == 0 || td == &cpi->td) return;
  AV2_COMMON *const cm = &cpi->common;
  AV2EncRowMultiThreadInfo *const erm = &cpi->mt_info.enc_row_mt;
  const EncWorkerSetup *const setup = &erm->worker_setup;
  const MACROBLOCK *const seed_mb = erm->worker_seed_mb;
  assert(setup->valid && seed_mb != NULL);

  InterModesInfo *const worker_inter_modes_info = td->mb.inter_modes_info;
  copy_enc_worker_mb(&td->mb, seed_mb, cm);
  av2_bind_dv_costs(&td->mb.mv_costs, &td->mb.dv_costs);
  td->rd_counts = erm->worker_seed_rd_counts;
  for (int x = 0; x < 2; x++)
    td->mb.intrabc_hash_info.hash_value_buffer[x] = td->hash_value_buffer[x];
  td->mb.mbmi_ext = td->mbmi_ext;
  td->mb.inter_modes_info = worker_inter_modes_info;

  if (setup->cost_upd_mv != COST_UPD_OFF && td->nmv_joint_shell_cost != NULL) {
    td->mb.mv_costs.nmv_joint_shell_cost = td->nmv_joint_shell_cost;
    if (setup->cost_upd_mv == COST_UPD_TILE &&
        erm->worker_seed_nmv != NULL) {
      const int mb_precision_set =
          av2_get_mv_precision_set(setup->fr_mv_precision);
      const PRECISION_SET *const precision_def =
          &av2_mv_precision_sets[mb_precision_set];
      for (int p = 0; p < precision_def->num_precisions; ++p) {
        const MvSubpelPrecision prec = precision_def->precision[p];
        memcpy(td->nmv_joint_shell_cost[prec],
               erm->worker_seed_nmv[prec],
               sizeof(*td->nmv_joint_shell_cost));
      }
    }
    av2_zero(td->mb.mv_costs.dv_joint_shell_cost);
    if (setup->allow_intrabc && td->dv_joint_shell_cost != NULL) {
      for (int p = 0; p < av2_intraBc_precision_sets.num_precisions; ++p) {
        const MvSubpelPrecision prec =
            av2_intraBc_precision_sets.precision[p];
        td->mb.mv_costs.dv_joint_shell_cost[prec] =
            &td->dv_joint_shell_cost[prec][0];
        if (setup->cost_upd_mv == COST_UPD_TILE &&
            erm->worker_seed_dv != NULL) {
          memcpy(td->dv_joint_shell_cost[prec],
                 &erm->worker_seed_dv[prec][0],
                 sizeof(*td->dv_joint_shell_cost));
        }
      }
    } else {
      td->mb.dv_costs.dv_joint_shell_cost = NULL;
    }
  }

  td->mb.palette_pixels = 0;
  td->intrabc_used = 0;
  td->deltaq_used = 0;
  if (setup->cyclic_refresh)
    av2_init_cyclic_refresh_counters(&td->mb);

  if (worker_inter_modes_info != NULL) worker_inter_modes_info->num = 0;

  if (setup->zero_counts)
    memset(td->counts, 0, sizeof(*td->counts));
  else
    memcpy(td->counts, &setup->seed_counts, sizeof(*td->counts));

  if (setup->need_opfl_scratch) td->mb.opfl_vxy_bufs = td->opfl_vxy_bufs;
  av2_bind_plane_scratch_bufs(td);
  td->mb.winner_mode_stats = td->winner_mode_stats;
  if (erm->worker_seed_winner_stats != NULL)
    memcpy(td->winner_mode_stats, erm->worker_seed_winner_stats,
           MAX_WINNER_MODE_COUNT * sizeof(*td->winner_mode_stats));
  td->mb.txfm_search_info.mb_rd_record = td->mb_rd_record;
  td->mb.txfm_search_info.mb_rd_record->index_start = 0;
  td->mb.txfm_search_info.mb_rd_record->num = 0;
  if (setup->use_tx_result_cache) {
    td->mb.txfm_search_info.tx_result_cache = td->tx_result_cache;
  } else {
    td->mb.txfm_search_info.tx_result_cache = NULL;
  }
  td->mb.palette_buffer = td->palette_buffer;
  td->mb.comp_rd_buffer = td->comp_rd_buffer;
  td->mb.tmp_conv_dst = td->tmp_conv_dst;
  td->mb.upsample_pred = td->upsample_pred;
  td->mb.coef_info = td->coef_info;
  td->mb.dqcoeff_buf = td->dqcoeff_buf;
  td->mb.opfl_vxy_bufs = td->opfl_vxy_bufs;
  td->mb.opfl_gxy_bufs = td->opfl_gxy_bufs;
  td->mb.opfl_dst_bufs = td->opfl_dst_bufs;
  td->mb.tmp_pred_bufs = td->tmp_pred_bufs;
  td->mb.cctx_scratch = td->cctx_scratch;
  td->mb.cctx_recon = td->cctx_recon;
  td->mb.omvs_scratch = td->omvs_scratch;
  td->mb.resi_stat_eobs = td->resi_stat_eobs;
  td->mb.resi_stat_bobs = td->resi_stat_bobs;
  td->mb.resi_stat_txb_entropy_ctx = td->resi_stat_txb_entropy_ctx;
  td->mb.e_mbd.tmp_conv_dst = td->mb.tmp_conv_dst;
  td->mb.e_mbd.tmp_upsample_pred = td->mb.upsample_pred;
  td->mb.joint_mvd_pred.buf = td->joint_mvd_pred_buf;
  td->mb.joint_mvd_pred.num_filled = 0;
  td->mb.e_mbd.opfl_vxy_bufs = td->mb.opfl_vxy_bufs;
  td->mb.e_mbd.opfl_gxy_bufs = td->mb.opfl_gxy_bufs;
  td->mb.e_mbd.opfl_dst_bufs = td->mb.opfl_dst_bufs;
  td->mb.tip_unit_hooks = NULL;
  av2_zero(td->mb.e_mbd.ref_mv_bank);
  av2_zero(td->mb.e_mbd.warp_param_bank);
}

static AVM_INLINE void freeze_worker_seed(AV2_COMP *cpi,
                                          const EncWorkerSetup *setup) {
  AV2_COMMON *const cm = &cpi->common;
  AV2EncRowMultiThreadInfo *const erm = &cpi->mt_info.enc_row_mt;
  if (erm->worker_seed_mb == NULL) {
    CHECK_MEM_ERROR(cm, erm->worker_seed_mb,
                    (MACROBLOCK *)avm_memalign(
                        32, sizeof(*erm->worker_seed_mb)));
  }
  if (erm->worker_seed_winner_stats == NULL) {
    CHECK_MEM_ERROR(cm, erm->worker_seed_winner_stats,
                    (WinnerModeStats *)avm_malloc(
                        MAX_WINNER_MODE_COUNT *
                        sizeof(*erm->worker_seed_winner_stats)));
  }
  copy_enc_worker_mb(erm->worker_seed_mb, &cpi->td.mb, cm);
  erm->worker_seed_rd_counts = cpi->td.rd_counts;
  if (cpi->td.winner_mode_stats != NULL) {
    memcpy(erm->worker_seed_winner_stats, cpi->td.winner_mode_stats,
           MAX_WINNER_MODE_COUNT * sizeof(*erm->worker_seed_winner_stats));
  } else {
    memset(erm->worker_seed_winner_stats, 0,
           MAX_WINNER_MODE_COUNT * sizeof(*erm->worker_seed_winner_stats));
  }
  if (setup->cost_upd_mv != COST_UPD_OFF &&
      setup->cost_upd_mv == COST_UPD_TILE) {
    if (erm->worker_seed_nmv == NULL) {
      CHECK_MEM_ERROR(cm, erm->worker_seed_nmv,
                      (MvJointShellCost *)avm_malloc(
                          NUM_MV_PRECISIONS * sizeof(*erm->worker_seed_nmv)));
    }
    if (setup->allow_intrabc && erm->worker_seed_dv == NULL) {
      CHECK_MEM_ERROR(cm, erm->worker_seed_dv,
                      (MvJointShellCost *)avm_malloc(
                          NUM_MV_PRECISIONS * sizeof(*erm->worker_seed_dv)));
    }
    const int mb_precision_set =
        av2_get_mv_precision_set(setup->fr_mv_precision);
    const PRECISION_SET *const precision_def =
        &av2_mv_precision_sets[mb_precision_set];
    for (int p = 0; p < precision_def->num_precisions; ++p) {
      const MvSubpelPrecision prec = precision_def->precision[p];
      memcpy(erm->worker_seed_nmv[prec], cpi->td.nmv_joint_shell_cost[prec],
             sizeof(*erm->worker_seed_nmv));
    }
    if (setup->allow_intrabc) {
      for (int p = 0; p < av2_intraBc_precision_sets.num_precisions; ++p) {
        const MvSubpelPrecision prec =
            av2_intraBc_precision_sets.precision[p];
        memcpy(&erm->worker_seed_dv[prec][0],
               cpi->td.dv_joint_shell_cost[prec],
               sizeof(erm->worker_seed_dv[0]));
      }
    }
  }
  erm->worker_setup = *setup;
  erm->worker_setup.version = ++erm->worker_seed_version;
  erm->worker_setup.valid = 1;
}

static AVM_INLINE void prepare_enc_workers(AV2_COMP *cpi, AVxWorkerHook hook,
                                           int num_workers) {
  AV2_COMMON *const cm = &cpi->common;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  const int zero_counts = frame_counts_are_zero(&cpi->counts);
  const int need_opfl_scratch = enc_worker_needs_opfl_scratch(cpi);

  EncWorkerSetup setup;
  memset(&setup, 0, sizeof(setup));
  setup.zero_counts = zero_counts;
  setup.need_opfl_scratch = need_opfl_scratch;
  setup.use_tx_result_cache = cpi->sf.tx_sf.use_tx_result_cache;
  setup.cost_upd_mv = cpi->oxcf.cost_upd_freq.mv;
  setup.allow_intrabc = cm->features.allow_intrabc;
  setup.cyclic_refresh = cpi->oxcf.q_cfg.aq_mode == CYCLIC_REFRESH_AQ;
  setup.fr_mv_precision = cm->features.fr_mv_precision;
  if (!zero_counts) setup.seed_counts = cpi->counts;
  freeze_worker_seed(cpi, &setup);

  for (int i = num_workers - 1; i >= 0; i--) {
    AVxWorker *const worker = &mt_info->workers[i];
    EncWorkerData *const thread_data = &mt_info->tile_thr_data[i];
    ThreadData *const td = thread_data->td;

    worker->hook = hook;
    worker->data1 = thread_data;
    worker->data2 = (void *)(intptr_t)num_workers;

    thread_data->cpi = cpi;
    if (i == 0) {
      thread_data->td = &cpi->td;
    }

    if (i == 0 || td == &cpi->td) {
      thread_data->setup_pending = 0;
      ThreadData *const primary = &cpi->td;
      primary->intrabc_used = 0;
      primary->deltaq_used = 0;
      primary->mb.palette_pixels = 0;
      if (setup.cyclic_refresh) av2_init_cyclic_refresh_counters(&primary->mb);
      alloc_inter_modes_info_data(cm, &primary->mb);
      if (primary->mb.inter_modes_info != NULL)
        primary->mb.inter_modes_info->num = 0;
      if (primary->sb_size != cpi->common.sb_size) {
        av2_free_sms_tree(primary);
        av2_setup_sms_tree(cpi, primary);
      }
      primary->mb.tip_unit_hooks = NULL;
      av2_zero(primary->mb.e_mbd.ref_mv_bank);
      av2_zero(primary->mb.e_mbd.warp_param_bank);
      continue;
    }

    if (zero_counts) {
      if (hook == enc_worker_hook)
        worker->hook = enc_worker_hook_deferred_counts;
      else if (hook == enc_row_mt_worker_hook)
        worker->hook = enc_row_mt_worker_hook_deferred_counts;
    }

    // Controller-side one-time buffer provisioning only; all per-frame field
    // refresh, cost-table copy and scratch binding run on the owning worker.
    if (setup.cost_upd_mv != COST_UPD_OFF) {
      if (td->nmv_joint_shell_cost == NULL) {
        CHECK_MEM_ERROR(cm, td->nmv_joint_shell_cost,
                        (MvJointShellCost *)avm_calloc(
                            NUM_MV_PRECISIONS,
                            sizeof(*td->nmv_joint_shell_cost)));
      }
      if (setup.allow_intrabc && td->dv_joint_shell_cost == NULL) {
        av2_alloc_dv_joint_shell_cost(cm, td);
      }
    }
    if (need_opfl_scratch) ensure_opfl_scratch(cpi, td);
    if (setup.use_tx_result_cache && td->tx_result_cache == NULL) {
      CHECK_MEM_ERROR(cm, td->tx_result_cache,
                      avm_calloc(1, sizeof(*td->tx_result_cache)));
    }
    if (td->mb.inter_modes_info == NULL && !frame_is_intra_only(cm)) {
      CHECK_MEM_ERROR(cm, td->mb.inter_modes_info,
                      (InterModesInfo *)avm_malloc(
                          sizeof(*td->mb.inter_modes_info)));
    }
    if (td->sb_size != cpi->common.sb_size) {
      av2_free_sms_tree(td);
      av2_setup_sms_tree(cpi, td);
    }
    thread_data->setup_pending = 1;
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
  AV2EncRowMultiThreadInfo *const erm = &mt_info->enc_row_mt;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  int num_workers = av2_compute_num_enc_workers(cpi, mt_info->num_workers);

  assert(IMPLIES(cpi->tile_data == NULL,
                 cpi->allocated_tiles < tile_cols * tile_rows));
  if (cpi->allocated_tiles < tile_cols * tile_rows) {
    av2_row_mt_mem_dealloc(cpi);
    av2_alloc_tile_data(cpi);
  }

  av2_init_tile_data(cpi);
  if (mt_info->num_enc_workers == 0) {
    create_enc_workers(cpi, mt_info->num_workers);
  }
  num_workers = AVMMIN(num_workers, mt_info->num_enc_workers);

  const int num_tiles = tile_cols * tile_rows;
  if (erm->tile_work_tile_cols != tile_cols ||
      erm->tile_work_tile_rows != tile_rows) {
    memset(erm->tile_work_ewma, 0, sizeof(erm->tile_work_ewma));
    erm->tile_work_valid = 0;
    erm->tile_work_frames = 0;
    erm->tile_work_tile_cols = tile_cols;
    erm->tile_work_tile_rows = tile_rows;
  }
  if (cm->current_frame.frame_type == KEY_FRAME || frame_is_intra_only(cm)) {
    // Scene cut / new grid: fall back to area until this frame is measured.
    memset(erm->tile_work_ewma, 0, sizeof(erm->tile_work_ewma));
    erm->tile_work_valid = 0;
    erm->tile_work_frames = 0;
  }
  memset(erm->tile_mt_elapsed, 0, sizeof(erm->tile_mt_elapsed));
  erm->tile_work_frame_type = cm->current_frame.frame_type;

  prepare_enc_workers(cpi, enc_worker_hook, num_workers);
  enc_retirement_setup(cpi, num_workers);
  TileMtCodingDispatch dispatch;
  dispatch.num_tiles = num_tiles;
  __atomic_store_n(&dispatch.next_index, 0, __ATOMIC_RELAXED);
  double tile_work[MAX_TILE_ROWS * MAX_TILE_COLS];
  for (int t = 0; t < num_tiles; t++) {
    dispatch.order[t] = t;
    tile_work[t] = tile_mt_predicted_work(cpi, &cpi->tile_data[t], t);
  }
  // Longest predicted tiles first with a locality tie-breaker. Selection sort
  // keeps the nearest tile when predicted costs tie.
  int last_tile = 0;
  for (int i = 0; i < num_tiles; ++i) {
    int best = i;
    for (int j = i + 1; j < num_tiles; ++j) {
      const int tj = dispatch.order[j];
      const int tb = dispatch.order[best];
      const double wj = tile_work[tj];
      const double wb = tile_work[tb];
      if (wj > wb) {
        best = j;
      } else if (wj == wb) {
        const int rj = tj / tile_cols, cj = tj % tile_cols;
        const int rb = tb / tile_cols, cb = tb % tile_cols;
        const int lr = last_tile / tile_cols, lc = last_tile % tile_cols;
        const int dj = abs(rj - lr) + abs(cj - lc);
        const int db = abs(rb - lr) + abs(cb - lc);
        if (dj < db) best = j;
      }
    }
    if (best != i) {
      const int tmp = dispatch.order[i];
      dispatch.order[i] = dispatch.order[best];
      dispatch.order[best] = tmp;
    }
    last_tile = dispatch.order[i];
  }
  for (int i = 0; i < num_workers; i++)
    mt_info->workers[i].data2 = &dispatch;
  launch_enc_workers(&cpi->mt_info, num_workers);
  sync_enc_workers(&cpi->mt_info, cm, num_workers);
  finalize_retired_enc_workers(cpi, num_workers);

  // Fold measured compute time per tile into normalized EWMA history.
  for (int t = 0; t < num_tiles; ++t) {
    const int64_t elapsed = erm->tile_mt_elapsed[t];
    if (elapsed <= 0 || t >= MAX_TILE_ROWS * MAX_TILE_COLS) continue;
    const TileInfo *const ti = &cpi->tile_data[t].tile_info;
    const int rows = av2_get_sb_rows_in_tile(cm, *ti);
    const int cols = av2_get_sb_cols_in_tile(cm, *ti);
    const double area = (double)rows * (double)cols;
    if (area <= 0.0) continue;
    const double norm = (double)elapsed / area;
    // Clamp extreme outliers so a single preempted tile cannot dominate.
    const double clamped = AVMMIN(norm, 1e9);
    if (erm->tile_work_valid && erm->tile_work_ewma[t] > 0.0)
      erm->tile_work_ewma[t] =
          erm->tile_work_ewma[t] * 0.75 + clamped * 0.25;
    else
      erm->tile_work_ewma[t] = clamped;
  }
  erm->tile_work_valid = 1;
  erm->tile_work_frames++;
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

static int row_mt_env_int(const char *name, int def) {
  const char *const v = getenv(name);
  if (v == NULL || *v == '\0') return def;
  const int n = atoi(v);
  return n;
}

static void ensure_row_coding_states(AV2_COMP *cpi, int tile_index, int rows) {
  AV2_COMMON *const cm = &cpi->common;
  TileDataEnc *const tile = &cpi->tile_data[tile_index];
  if (tile->num_row_coding_states < rows ||
      tile->row_coding_states == NULL) {
    avm_free(tile->row_coding_states);
    tile->row_coding_states = NULL;
    tile->num_row_coding_states = 0;
    if (rows > 0) {
      CHECK_MEM_ERROR(cm, tile->row_coding_states,
                      (RowMtCodingRowState *)avm_calloc(
                          (size_t)rows, sizeof(*tile->row_coding_states)));
      tile->num_row_coding_states = rows;
    }
  }
  if (rows > 0) {
    memset(tile->row_coding_states, 0,
           (size_t)rows * sizeof(*tile->row_coding_states));
    for (int r = 0; r < rows; ++r) {
      tile->row_coding_states[r].owner = -1;
      tile->row_coding_states[r].tctx_slot = -1;
    }
  }
}

static void ensure_row_cost_history(AV2_COMMON *cm,
                                    AV2EncRowMultiThreadInfo *erm,
                                    int num_tiles, int max_rows) {
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  if (erm->row_cost_history == NULL || erm->row_cost_rows != max_rows ||
      erm->row_cost_tile_cols != tile_cols ||
      erm->row_cost_tile_rows != tile_rows) {
    avm_free(erm->row_cost_history);
    avm_free(erm->row_delay_history);
    erm->row_cost_history = NULL;
    erm->row_delay_history = NULL;
    const size_t n = (size_t)num_tiles * (size_t)AVMMAX(max_rows, 1);
    CHECK_MEM_ERROR(cm, erm->row_cost_history,
                    (double *)avm_calloc(n, sizeof(double)));
    CHECK_MEM_ERROR(cm, erm->row_delay_history,
                    (double *)avm_calloc(n, sizeof(double)));
    erm->row_cost_rows = AVMMAX(max_rows, 1);
    erm->row_cost_tile_cols = tile_cols;
    erm->row_cost_tile_rows = tile_rows;
    erm->row_cost_valid = 0;
    erm->row_cost_frames = 0;
  }
  if (cm->current_frame.frame_type == KEY_FRAME ||
      frame_is_intra_only(cm)) {
    // Scene cut / new CVS: refresh estimates from the current frame.
    if (erm->row_cost_frames > 0) {
      memset(erm->row_cost_history, 0,
             (size_t)num_tiles * (size_t)erm->row_cost_rows *
                 sizeof(double));
      memset(erm->row_delay_history, 0,
             (size_t)num_tiles * (size_t)erm->row_cost_rows *
                 sizeof(double));
    }
    erm->row_cost_valid = 0;
    erm->row_cost_frames = 0;
  }
}

static void ensure_row_tctx_pool(AV2_COMP *cpi, int needed) {
  AV2_COMMON *const cm = &cpi->common;
  AV2EncRowMultiThreadInfo *const erm = &cpi->mt_info.enc_row_mt;
  if (needed < 1) needed = 1;
  if (erm->row_tctx_pool == NULL || erm->row_tctx_pool_size < needed) {
    avm_free(erm->row_tctx_pool);
    avm_free(erm->row_tctx_free_stack);
    erm->row_tctx_pool = NULL;
    erm->row_tctx_free_stack = NULL;
    CHECK_MEM_ERROR(cm, erm->row_tctx_pool,
                    (FRAME_CONTEXT *)avm_memalign(
                        16, (size_t)needed * sizeof(FRAME_CONTEXT)));
    CHECK_MEM_ERROR(cm, erm->row_tctx_free_stack,
                    (int *)avm_malloc((size_t)needed * sizeof(int)));
    memset(erm->row_tctx_pool, 0,
           (size_t)needed * sizeof(FRAME_CONTEXT));
    erm->row_tctx_pool_size = needed;
  }
  for (int i = 0; i < erm->row_tctx_pool_size; ++i)
    erm->row_tctx_free_stack[i] = i;
  erm->row_tctx_free_top = erm->row_tctx_pool_size;
  erm->row_tctx_lock = 0;
}

void av2_encode_tiles_row_mt(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  avm_thread_trace_set_context(2, (uint64_t)cm->current_frame.frame_number);
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  AV2EncRowMultiThreadInfo *const enc_row_mt = &mt_info->enc_row_mt;
  const int tile_cols = cm->tiles.cols;
  const int tile_rows = cm->tiles.rows;
  const int num_tiles = tile_cols * tile_rows;
  int *thread_id_to_tile_id = enc_row_mt->thread_id_to_tile_id;
  int max_sb_rows = 0, max_sb_cols = 0;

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

  int total_rows = 0;
  for (int tile_row = 0; tile_row < tile_rows; tile_row++) {
    for (int tile_col = 0; tile_col < tile_cols; tile_col++) {
      const int tile_index = tile_row * tile_cols + tile_col;
      TileDataEnc *const this_tile = &cpi->tile_data[tile_index];
      AV2EncRowMultiThreadSync *const row_mt_sync = &this_tile->row_mt_sync;

      for (int row = 0; row < row_mt_sync->rows; row++) {
        __atomic_store_n(row_mt_sync_state(row_mt_sync, row),
                         row_sync_state_pack(0, -1, 0), __ATOMIC_RELAXED);
        *row_mt_sync_cached_safe_cols(row_mt_sync, row) = INT_MIN;
        __atomic_store_n(row_mt_sync_wait_threshold(row_mt_sync, row), 0,
                         __ATOMIC_RELAXED);
        __atomic_store_n(row_mt_sync_fallback_waiters(row_mt_sync, row), 0,
                         __ATOMIC_RELAXED);
      }
      row_mt_sync->next_mi_row = this_tile->tile_info.mi_row_start;
      row_mt_sync->num_threads_working = 0;

      av2_inter_mode_data_init(this_tile);
      av2_zero_above_context(cm, &cpi->td.mb.e_mbd,
                             this_tile->tile_info.mi_col_start,
                             this_tile->tile_info.mi_col_end, tile_row);
      const int tile_rows_sb =
          av2_get_sb_rows_in_tile(cm, this_tile->tile_info);
      ensure_row_coding_states(cpi, tile_index, tile_rows_sb);
      total_rows += tile_rows_sb;
    }
  }

  const int cdf_mode_env = row_mt_env_int("AV2_ROW_CDF_MODE", 1);
  const int span_budget = AVMMAX(1, row_mt_env_int("AV2_ROW_SPAN_BUDGET", 4));

  if (mt_info->num_enc_workers == 0) {
    create_enc_workers(cpi, mt_info->num_workers);
  }
  num_workers = AVMMIN(num_workers, mt_info->num_enc_workers);
  if (total_rows > 0)
    ensure_row_cost_history(cm, enc_row_mt, num_tiles, max_sb_rows);
  num_workers = row_mt_active_worker_count(cm, cpi->tile_data, num_workers,
                                           enc_row_mt, 0);
  enc_row_mt->row_search_cdf_mode =
      (num_workers > 1 || num_tiles > 1) ? cdf_mode_env : 0;
  enc_row_mt->row_span_budget = span_budget;
  prepare_enc_workers(cpi, enc_row_mt_worker_hook, num_workers);
  enc_retirement_setup(cpi, num_workers);

  const int use_scheduler = !(num_workers == 1 && num_tiles == 1);
  if (!use_scheduler) {
    EncWorkerData *const thread_data = &mt_info->tile_thr_data[0];
    const int ok = enc_row_mt_single_tile_worker(cpi, thread_data);
    mt_info->workers[0].had_error |= !ok;
    if (ok) enc_worker_publish_retirement(cpi, thread_data);
    sync_enc_workers(&cpi->mt_info, cm, num_workers);
    finalize_retired_enc_workers(cpi, num_workers);
  } else {
    memset(thread_id_to_tile_id, -1,
           sizeof(*thread_id_to_tile_id) * MAX_NUM_THREADS);
    assign_tile_to_thread_coding(cpi, thread_id_to_tile_id, num_workers);

    const int ready_words = AVMMAX(1, (max_sb_rows + 63) >> 6);
    const int busy_words = AVMMAX(1, (num_tiles + 63) >> 6);
    RowMtCodingSched sched;
    memset(&sched, 0, sizeof(sched));
    sched.cpi = cpi;
    sched.cm = cm;
    sched.mt_info = mt_info;
    sched.erm = enc_row_mt;
    sched.num_tiles = num_tiles;
    sched.tile_cols = tile_cols;
    sched.tile_rows = tile_rows;
    sched.num_workers = num_workers;
    sched.ready_words = ready_words;
    sched.busy_words = busy_words;
    sched.span_budget = span_budget;
    sched.cdf_mode = enc_row_mt->row_search_cdf_mode;
    sched.unfinished_rows = total_rows;
    sched.abort = 0;
    sched.idle_waiters = 0;
    sched.pending_mask = 0;
    sched.launched_mask = 1;
    CHECK_MEM_ERROR(cm, sched.tiles,
                    (RowMtTileSched *)avm_calloc(
                        (size_t)AVMMAX(num_tiles, 1),
                        sizeof(*sched.tiles)));
    CHECK_MEM_ERROR(cm, sched.ready_storage,
                    (uint64_t *)avm_calloc(
                        (size_t)AVMMAX(num_tiles, 1) * ready_words,
                        sizeof(uint64_t)));
    CHECK_MEM_ERROR(cm, sched.busy_tiles,
                    (uint64_t *)avm_calloc((size_t)busy_words,
                                           sizeof(uint64_t)));
#if CONFIG_MULTITHREAD
    pthread_mutex_init(&sched.wait_mutex, NULL);
    pthread_cond_init(&sched.wait_cond, NULL);
#endif
    for (int t = 0; t < num_tiles; ++t) {
      TileDataEnc *const tile = &cpi->tile_data[t];
      const int rows = av2_get_sb_rows_in_tile(cm, tile->tile_info);
      const int cols = av2_get_sb_cols_in_tile(cm, tile->tile_info);
      RowMtTileSched *const ts = &sched.tiles[t];
      ts->cursor_active = row_mt_pack_cursor(0, 0);
      ts->unfinished = rows;
      ts->ready_bits = &sched.ready_storage[(size_t)t * ready_words];
      ts->rows = rows;
      ts->capacity = AVMMIN((cols + 1) >> 1, rows);
      ts->sb_cols = cols;
      ts->tile_index = t;
      if (rows > 0)
        sched.busy_tiles[t >> 6] |= (uint64_t)1 << (t & 63);
    }

    int pool_need = num_workers * 2;
    if (pool_need < num_workers + 4) pool_need = num_workers + 4;
    if (pool_need > total_rows) pool_need = total_rows;
    ensure_row_tctx_pool(cpi, pool_need);

    if (sched.cdf_mode >= 2) {
      if (enc_row_mt->row_coarse_ckpts == NULL ||
          enc_row_mt->row_coarse_ckpt_tiles != num_tiles) {
        avm_free(enc_row_mt->row_coarse_ckpts);
        avm_free(enc_row_mt->row_coarse_seq);
        enc_row_mt->row_coarse_ckpts = NULL;
        enc_row_mt->row_coarse_seq = NULL;
        CHECK_MEM_ERROR(cm, enc_row_mt->row_coarse_ckpts,
                        (FRAME_CONTEXT *)avm_calloc(
                            (size_t)num_tiles, sizeof(FRAME_CONTEXT)));
        CHECK_MEM_ERROR(cm, enc_row_mt->row_coarse_seq,
                        (int *)avm_calloc((size_t)num_tiles, sizeof(int)));
        enc_row_mt->row_coarse_ckpt_tiles = num_tiles;
      } else {
        memset(enc_row_mt->row_coarse_seq, 0,
               (size_t)num_tiles * sizeof(int));
      }
    }
    enc_row_mt->coding_sched = &sched;

    // R17: launch only the leading row (single tile) or one independent row
    // zero per tile (multi-tile) first; the span scheduler activates remaining
    // lanes as progress unlocks their first columns.
    int initial_workers = 1;
    if (num_tiles > 1) initial_workers = AVMMIN(num_tiles, num_workers);
    if (initial_workers > num_workers) initial_workers = num_workers;
    if (initial_workers < 1) initial_workers = 1;
    sched.initial_workers = initial_workers;
    uint64_t pending = 0;
    for (int i = initial_workers; i < num_workers; ++i)
      pending |= (uint64_t)1 << i;
    sched.pending_mask = pending;
    for (int i = 1; i < initial_workers; ++i)
      sched.launched_mask |= (uint64_t)1 << i;

    const AVxWorkerInterface *const winterface = avm_get_worker_interface();
    av2_lfmt_team_end();
    av2_lfmt_track_runnable_workers(num_workers);
    for (int i = 0; i < num_workers; ++i) {
      mt_info->workers[i].data2 = &sched;
      mt_info->workers[i].had_error = 0;
      avm_worker_set_role(&mt_info->workers[i], AVM_WORKER_ROLE_FOREGROUND);
    }
    for (int i = initial_workers - 1; i >= 1; --i)
      winterface->launch(&mt_info->workers[i]);
    winterface->execute(&mt_info->workers[0]);
    // Ensure every requested lane participated so the retirement tree is
    // fully published even when the frame had fewer tasks than workers.
    row_mt_launch_pending(&sched, num_workers);
    sync_enc_workers(&cpi->mt_info, cm, num_workers);
    enc_row_mt->coding_sched = NULL;
#if CONFIG_MULTITHREAD
    pthread_mutex_destroy(&sched.wait_mutex);
    pthread_cond_destroy(&sched.wait_cond);
#endif
    avm_free(sched.tiles);
    avm_free(sched.ready_storage);
    avm_free(sched.busy_tiles);
    finalize_retired_enc_workers(cpi, num_workers);
  }

  if (enc_row_mt->row_cost_history != NULL &&
      enc_row_mt->row_cost_rows > 0) {
    const double alpha = 0.25;
    for (int t = 0; t < num_tiles; ++t) {
      TileDataEnc *const tile = &cpi->tile_data[t];
      const int rows = av2_get_sb_rows_in_tile(cm, tile->tile_info);
      for (int r = 0; r < rows; ++r) {
        const RowMtCodingRowState *const rs = &tile->row_coding_states[r];
        const size_t idx =
            (size_t)t * (size_t)enc_row_mt->row_cost_rows + (size_t)r;
        const double cost = (double)rs->compute_ticks;
        const double delay = (double)rs->wait_ticks;
        if (cost > 0.0) {
          if (enc_row_mt->row_cost_valid &&
              enc_row_mt->row_cost_history[idx] > 0.0)
            enc_row_mt->row_cost_history[idx] =
                enc_row_mt->row_cost_history[idx] * (1.0 - alpha) +
                cost * alpha;
          else
            enc_row_mt->row_cost_history[idx] = cost;
          if (enc_row_mt->row_cost_valid)
            enc_row_mt->row_delay_history[idx] =
                enc_row_mt->row_delay_history[idx] * (1.0 - alpha) +
                delay * alpha;
          else
            enc_row_mt->row_delay_history[idx] = delay;
        }
      }
    }
    enc_row_mt->row_cost_valid = 1;
    enc_row_mt->row_cost_frames++;
    enc_row_mt->row_cost_tile_cols = tile_cols;
    enc_row_mt->row_cost_tile_rows = tile_rows;
  }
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
        __atomic_store_n(row_mt_sync_state(row_mt_sync, row),
                         row_sync_state_pack(0, -1, 0), __ATOMIC_RELAXED);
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
      av2_get_mb_rows_in_tile(cpi->tile_data[0].tile_info) >= 2;
  cpi->firstpass_data.fp_cycle_team_size =
      cycle_dispatch ? num_workers : 0;
  const int cycle_rows =
      cycle_dispatch
          ? av2_get_mb_rows_in_tile(cpi->tile_data[0].tile_info)
          : cm->mi_params.mb_rows;
  av2_fp_begin_row_mt(cpi, cycle_rows, cm->mi_params.mb_rows * tile_cols,
                      num_workers > 1);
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

// Reset a per-picture TPL row-progress synchronization object before a new
// dispenser batch.
void av2_tpl_sync_reset(AV2TplRowMultiThreadSync *tpl_sync) {
  if (tpl_sync == NULL || tpl_sync->num_finished_cols == NULL) return;
  for (int row = 0; row < tpl_sync->rows; ++row) {
    __atomic_store_n(tpl_row_progress(tpl_sync, row), -1, __ATOMIC_RELAXED);
    __atomic_store_n(tpl_row_waiter_need(tpl_sync, row), INT_MAX,
                     __ATOMIC_RELAXED);
    __atomic_store_n(tpl_row_fallback_waiters(tpl_sync, row), 0,
                     __ATOMIC_RELAXED);
  }
  __atomic_store_n(tpl_next_row_ticket(tpl_sync), 0, __ATOMIC_RELAXED);
  tpl_sync->sync_range = 1;
}

// Claim the next TPL row ticket for a picture. Returns the row index in TPL
// block units, or -1 when all rows of this picture have been claimed.
int av2_tpl_claim_row(AV2TplRowMultiThreadSync *tpl_sync, int mi_rows,
                      int mi_height) {
  const int tpl_row =
      __atomic_fetch_add(tpl_next_row_ticket(tpl_sync), 1, __ATOMIC_RELAXED);
  const int mi_row = tpl_row * mi_height;
  return mi_row < mi_rows ? tpl_row : -1;
}

// Non-blocking probe for TPL row readiness on the unit-distance progress line.
int av2_tpl_row_sync_ready(AV2TplRowMultiThreadSync *tpl_sync, int r, int c) {
#if CONFIG_MULTITHREAD
  if (r <= 0 || tpl_sync == NULL || tpl_sync->num_finished_cols == NULL)
    return 1;
  const int nsync = tpl_sync->sync_range;
  const int finished = __atomic_load_n(tpl_row_progress(tpl_sync, r - 1),
                                       __ATOMIC_ACQUIRE);
  return c <= finished - nsync;
#else
  (void)tpl_sync;
  (void)r;
  (void)c;
  return 1;
#endif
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

// Upper bound on TPL worker lanes independent of a single picture's grid, used
// by the persistent group so multiple independent pictures can fill the team.
static AVM_INLINE int compute_tpl_worker_ceiling(AV2_COMP *cpi) {
  const MultiThreadInfo *const mt_info = &cpi->mt_info;
  int ceiling = cpi->oxcf.max_threads;
  if (mt_info->num_workers > 0 && mt_info->num_workers < ceiling)
    ceiling = mt_info->num_workers;
  if (mt_info->num_enc_workers > 0 && mt_info->num_enc_workers < ceiling)
    ceiling = mt_info->num_enc_workers;
  if (ceiling < 1) ceiling = 1;
  if (ceiling > MAX_NUM_THREADS) ceiling = MAX_NUM_THREADS;
  return ceiling;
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

// Run a batch of ready TPL dispenser pictures on the coding worker team when
// no persistent group is active. The caller prepares worker thread data once
// for the batch and joins all assigned lanes.
void av2_tpl_run_batch_mt(AV2_COMP *cpi, AVxWorkerHook hook, void *job,
                          int num_workers) {
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  if (num_workers <= 1) {
    EncWorkerData local;
    memset(&local, 0, sizeof(local));
    local.cpi = cpi;
    local.td = &cpi->td;
    local.thread_id = 0;
    hook(&local, job);
    return;
  }
  if (mt_info->num_enc_workers == 0)
    create_enc_workers(cpi, mt_info->num_workers);
  num_workers = AVMMIN(num_workers, mt_info->num_enc_workers);
  if (num_workers <= 1 || mt_info->workers == NULL) {
    EncWorkerData local;
    memset(&local, 0, sizeof(local));
    local.cpi = cpi;
    local.td = &cpi->td;
    local.thread_id = 0;
    hook(&local, job);
    return;
  }
  prepare_tpl_workers(cpi, hook, num_workers);
  for (int i = num_workers - 1; i >= 0; --i) {
    mt_info->workers[i].data2 = job;
  }
  launch_enc_workers(mt_info, num_workers);
  sync_enc_workers(mt_info, &cpi->common, num_workers);
}

#if CONFIG_MULTITHREAD
// Persistent, bounded TPL worker group spanning all eligible dispenser frames
// and synthesis phases of one av2_tpl_setup_stats call. Workers park on a
// generation counter between phases; the main thread participates as lane
// zero, and each phase may activate a subset of lanes via generation-specific
// completion accounting.
enum { TPL_GROUP_PHASE_DISPENSE = 1, TPL_GROUP_PHASE_AUX = 2 };

typedef struct TplGroupJob {
  AV2_COMP *cpi;
  int num_workers;
  int active_workers;
  int num_waiters;
  int phase;
  int generation;
  int completed;
  int shutdown;
  int busy;
  int had_error;
  AVxWorkerHook aux_hook;
  void *aux_job;
  pthread_mutex_t mutex;
  pthread_cond_t cond_go;
  pthread_cond_t cond_done;
} TplGroupJob;

// Prepare worker copies of the controller TPL state for a persistent group.
void av2_tpl_group_refresh_workers(AV2_COMP *cpi, void *handle) {
#if CONFIG_MULTITHREAD
  TplGroupJob *const group = (TplGroupJob *)handle;
  refresh_tpl_workers(cpi, group->num_workers);
#else
  (void)cpi;
  (void)handle;
#endif
}

static int tpl_group_worker_hook(void *arg1, void *arg2) {
  EncWorkerData *const thread_data = (EncWorkerData *)arg1;
  TplGroupJob *const group = (TplGroupJob *)arg2;
  const int lane = thread_data->thread_id;
  int local_gen = 0;
  for (;;) {
    int phase;
    AVxWorkerHook aux_hook;
    void *aux_job;
    int active;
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
    active = lane < group->active_workers;
    pthread_mutex_unlock(&group->mutex);
    if (active) {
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
  }
  return 1;
}

static void tpl_group_publish(TplGroupJob *group, int phase,
                              AVxWorkerHook aux_hook, void *aux_job,
                              int active_workers) {
  pthread_mutex_lock(&group->mutex);
  group->phase = phase;
  group->aux_hook = aux_hook;
  group->aux_job = aux_job;
  if (active_workers < 1) active_workers = 1;
  if (active_workers > group->num_workers)
    active_workers = group->num_workers;
  group->active_workers = active_workers;
  group->num_waiters = active_workers - 1;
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
  int num_workers = compute_tpl_worker_ceiling(cpi);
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
  group->active_workers = num_workers;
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
    thread_data->thread_id = i;
    if (i == 0) thread_data->td = &cpi->td;
    if (i > 0) winterface->launch(worker);
  }
  if (cpi->mt_info.lfmt_tracking) av2_lfmt_track_runnable_workers(num_workers);
  return group;
#else
  (void)cpi;
  return NULL;
#endif
}

int av2_tpl_group_dispatch_dispenser(AV2_COMP *cpi, void *handle) {
#if CONFIG_MULTITHREAD
  TplGroupJob *const group = (TplGroupJob *)handle;
  if (__atomic_exchange_n(&group->busy, 1, __ATOMIC_ACQ_REL)) return 0;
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
  tpl_group_publish(group, TPL_GROUP_PHASE_DISPENSE, NULL, NULL,
                    group->num_workers);
  tpl_worker_run_rows(&mt_info->tile_thr_data[0]);
  const int ok = tpl_group_quiesce(group);
  __atomic_store_n(&group->busy, 0, __ATOMIC_RELEASE);
  return ok;
#else
  (void)cpi;
  (void)handle;
  return 0;
#endif
}

int av2_tpl_group_dispatch_aux_width(AV2_COMP *cpi, void *handle,
                                     AVxWorkerHook hook, void *job,
                                     int num_workers) {
#if CONFIG_MULTITHREAD
  TplGroupJob *const group = (TplGroupJob *)handle;
  MultiThreadInfo *const mt_info = &cpi->mt_info;
  if (__atomic_exchange_n(&group->busy, 1, __ATOMIC_ACQ_REL)) return 0;
  if (num_workers <= 1) {
    const int main_ok = hook(&mt_info->tile_thr_data[0], job);
    if (!main_ok) __atomic_store_n(&group->had_error, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&group->busy, 0, __ATOMIC_RELEASE);
    return main_ok;
  }
  tpl_group_publish(group, TPL_GROUP_PHASE_AUX, hook, job, num_workers);
  const int main_ok = hook(&mt_info->tile_thr_data[0], job);
  if (!main_ok) __atomic_store_n(&group->had_error, 1, __ATOMIC_RELAXED);
  const int ok = tpl_group_quiesce(group);
  __atomic_store_n(&group->busy, 0, __ATOMIC_RELEASE);
  return ok;
#else
  (void)cpi;
  (void)handle;
  (void)hook;
  (void)job;
  (void)num_workers;
  return 0;
#endif
}

int av2_tpl_group_dispatch_aux(AV2_COMP *cpi, void *handle,
                               AVxWorkerHook hook, void *job) {
#if CONFIG_MULTITHREAD
  TplGroupJob *const group = (TplGroupJob *)handle;
  return av2_tpl_group_dispatch_aux_width(cpi, handle, hook, job,
                                          group->num_workers);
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
  if (cpi->mt_info.lfmt_tracking)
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

// Initializes inliers, num_inliers and segment_map.
static AVM_INLINE void init_gm_thread_data(
    const GlobalMotionInfo *gm_info, GlobalMotionThreadData *thread_data) {
  for (int m = 0; m < RANSAC_NUM_MOTIONS; m++) {
    MotionModel *const motion_params = &thread_data->motion_models[m];
    av2_zero_array(motion_params->params, MAX_PARAMDIM);
    motion_params->num_inliers = 0;
  }
  av2_zero_array(thread_data->segment_map,
                 gm_info->segment_map_w * gm_info->segment_map_h);
}

static AVM_INLINE int gm_find_claimable(const AV2_COMP *cpi,
                                        const AV2GlobalMotionSync *sync,
                                        const int dir, int *idx) {
  if (dir < 0 || dir >= MAX_DIRECTIONS || sync->stopped[dir]) return 0;
  const int n = cpi->gm_info.num_ref_frames[dir];
  const int start = sync->committed[dir];
  const int limit = AVMMIN(n, start + AVMMAX(1, sync->window[dir]));
  for (int i = start; i < limit; ++i) {
    if (sync->task_state[dir][i] == 0) {
      *idx = i;
      return 1;
    }
  }
  return 0;
}

static AVM_INLINE int gm_has_unclaimed_future(
    const AV2_COMP *cpi, const AV2GlobalMotionSync *sync) {
  for (int d = 0; d < MAX_DIRECTIONS; ++d) {
    if (sync->stopped[d]) continue;
    const int n = cpi->gm_info.num_ref_frames[d];
    for (int i = sync->committed[d]; i < n; ++i) {
      if (sync->task_state[d][i] == 0) return 1;
    }
  }
  return 0;
}

static AVM_INLINE void gm_update_window(const AV2_COMP *cpi,
                                        AV2GlobalMotionSync *const sync) {
  int active_dirs = 0;
  for (int d = 0; d < MAX_DIRECTIONS; ++d) {
    if (cpi->gm_info.num_ref_frames[d] > 0) active_dirs++;
  }
  if (active_dirs <= 0) active_dirs = 1;
  const int max_spec_workers =
      cpi->mt_info.num_workers > 0 ? cpi->mt_info.num_workers : 1;
  for (int d = 0; d < MAX_DIRECTIONS; ++d) {
    const int n = cpi->gm_info.num_ref_frames[d];
    if (sync->stopped[d]) {
      sync->window[d] = 1;
      continue;
    }
    if (n <= 0) {
      sync->window[d] = 1;
      continue;
    }
    if (!cpi->sf.gm_sf.prune_ref_frame_for_gm_search) {
      sync->window[d] = n;
      continue;
    }
    int w = 2;
    const int spare = AVMMAX(1, max_spec_workers / active_dirs);
    if (spare > 2) w += AVMMIN(2, spare - 2);
    if (sync->resolve_attempts[d] >= 2) {
      if (sync->resolve_rejects[d] * 2 >= sync->resolve_attempts[d]) {
        w = 2;
      } else if (sync->resolve_rejects[d] == 0) {
        w = AVMMIN(4, w + 1);
      }
    }
    if (w > n) w = n;
    if (w < 1) w = 1;
    sync->window[d] = w;
  }
}

// Commits completed reference results strictly in distance order. Later
// speculative results stay private until every nearer reference has resolved;
// an early-exit translation/identity model discards the rest of that direction.
static AVM_INLINE void gm_commit_results(AV2_COMP *cpi,
                                         AV2GlobalMotionSync *const sync) {
  GlobalMotionInfo *const gm_info = &cpi->gm_info;
  for (int d = 0; d < MAX_DIRECTIONS; ++d) {
    if (sync->stopped[d]) continue;
    const int n = gm_info->num_ref_frames[d];
    while (sync->committed[d] < n &&
           sync->task_state[d][sync->committed[d]] == 2) {
      const int i = sync->committed[d];
      const int frame = gm_info->reference_frames[d][i].frame;
      const int distance = gm_info->reference_frames[d][i].distance;
      const GmRefResult *const result = &sync->task_result[d][i];
      if (result->computed) {
        cpi->common.global_motion[frame] = result->wm;
      }
      gm_info->erroradvantage[frame] = result->erroradvantage;
      sync->resolve_attempts[d]++;
      if (cpi->sf.gm_sf.prune_ref_frame_for_gm_search && distance != 0 &&
          cpi->common.global_motion[frame].wmtype <= TRANSLATION) {
        sync->stopped[d] = 1;
        sync->resolve_rejects[d]++;
        // Discard unclaimed speculative work in this direction.
        for (int k = i + 1; k < n; ++k) {
          if (sync->task_state[d][k] == 0) sync->task_state[d][k] = 3;
        }
        break;
      }
      sync->committed[d]++;
    }
  }
  gm_update_window(cpi, sync);
}

// Hook function for each thread in global motion multi-threading.
static int gm_mt_worker_hook(void *arg1, void *unused) {
  (void)unused;

  EncWorkerData *thread_data = (EncWorkerData *)arg1;
  AV2_COMP *cpi = thread_data->cpi;
  MACROBLOCKD *const xd = &thread_data->td->mb.e_mbd;
  GlobalMotionInfo *gm_info = &cpi->gm_info;
  MultiThreadInfo *mt_info = &cpi->mt_info;
  AV2GlobalMotionSync *const sync = &mt_info->gm_sync;
  JobInfo *job_info = &sync->job_info;
  int thread_id = thread_data->thread_id;
  GlobalMotionThreadData *gm_thread_data = &sync->thread_data[thread_id];
  const int preferred_dir = job_info->thread_id_to_dir[thread_id];
#if CONFIG_MULTITHREAD
  pthread_mutex_t *const gm_mt_mutex_ = sync->mutex_;
  pthread_cond_t *const gm_mt_cond_ = sync->cond_;
  GmWarpPool warp_pool;
  memset(&warp_pool, 0, sizeof(warp_pool));
  if (sync->warp_workers != NULL && sync->warp_num_workers > 1) {
    warp_pool.workers = sync->warp_workers;
    warp_pool.num_workers = sync->warp_num_workers;
    warp_pool.lock = sync->warp_lock;
    av2_gm_set_warp_pool(&warp_pool);
  }
#endif

  while (1) {
    int dir = -1;
    int ref_idx = -1;

#if CONFIG_MULTITHREAD
    pthread_mutex_lock(gm_mt_mutex_);
#endif
    int idx0 = -1, idx1 = -1;
    const int other_dir = preferred_dir == 0 ? 1 : 0;
    const int has0 = gm_find_claimable(cpi, sync, preferred_dir, &idx0);
    const int has1 = gm_find_claimable(cpi, sync, other_dir, &idx1);
    if (has0 && has1) {
      if (sync->dir_inflight[other_dir] < sync->dir_inflight[preferred_dir]) {
        dir = other_dir;
        ref_idx = idx1;
      } else {
        dir = preferred_dir;
        ref_idx = idx0;
      }
    } else if (has0) {
      dir = preferred_dir;
      ref_idx = idx0;
    } else if (has1) {
      dir = other_dir;
      ref_idx = idx1;
    }
    if (dir < 0) {
      // No task is currently runnable. If a nearer result is in flight and
      // unclaimed speculative work remains behind the window, wait for the
      // commit frontier to advance rather than abandoning the direction.
      int wait = 0;
#if CONFIG_MULTITHREAD
      for (int d = 0; d < MAX_DIRECTIONS; ++d) {
        if (sync->dir_inflight[d] > 0) wait = 1;
      }
      if (wait && gm_has_unclaimed_future(cpi, sync)) {
        pthread_cond_wait(gm_mt_cond_, gm_mt_mutex_);
        pthread_mutex_unlock(gm_mt_mutex_);
        continue;
      }
#endif
      (void)wait;
#if CONFIG_MULTITHREAD
      pthread_mutex_unlock(gm_mt_mutex_);
#endif
      break;
    }
    sync->task_state[dir][ref_idx] = 1;
    sync->dir_inflight[dir]++;
#if CONFIG_MULTITHREAD
    pthread_mutex_unlock(gm_mt_mutex_);
#endif

    init_gm_thread_data(gm_info, gm_thread_data);
    const int ref_buf_idx = gm_info->reference_frames[dir][ref_idx].frame;
    GmRefResult result;
    av2_compute_gm_for_ref_frame_private(
        cpi, xd->error_info, gm_info->ref_buf, ref_buf_idx,
        gm_thread_data->motion_models, gm_thread_data->segment_map,
        gm_info->segment_map_w, gm_info->segment_map_h, &result);

#if CONFIG_MULTITHREAD
    pthread_mutex_lock(gm_mt_mutex_);
#endif
    sync->dir_inflight[dir]--;
    /* If a speculative task finished after its direction stopped, discard it. */
    if (sync->stopped[dir]) {
      sync->task_state[dir][ref_idx] = 3;
    } else {
      sync->task_result[dir][ref_idx] = result;
      sync->task_state[dir][ref_idx] = 2;
      gm_commit_results(cpi, sync);
    }
#if CONFIG_MULTITHREAD
    pthread_cond_broadcast(gm_mt_cond_);
    pthread_mutex_unlock(gm_mt_mutex_);
#endif
  }
#if CONFIG_MULTITHREAD
  av2_gm_set_warp_pool(NULL);
#endif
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

// Computes number of workers for global motion multi-threading. Reference
// searches can speculatively run beyond the nearest reference per direction,
// so the team may exceed MAX_DIRECTIONS as long as references remain.
static AVM_INLINE int compute_gm_workers(const AV2_COMP *cpi) {
  int total_refs =
      cpi->gm_info.num_ref_frames[0] + cpi->gm_info.num_ref_frames[1];
  int max_num_workers = cpi->mt_info.num_workers;
  if (max_num_workers > MAX_NUM_THREADS) max_num_workers = MAX_NUM_THREADS;
  return (AVMMIN(total_refs, max_num_workers));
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
  if (num_workers < 1) return;

  if (num_workers > gm_sync->allocated_workers ||
      cpi->source->y_width != gm_sync->allocated_width ||
      cpi->source->y_height != gm_sync->allocated_height) {
    av2_gm_dealloc(gm_sync);
    gm_alloc(cpi, num_workers);
  }

#if CONFIG_MULTITHREAD
  AV2_COMMON *const cm = &cpi->common;
  if (gm_sync->mutex_ == NULL) {
    CHECK_MEM_ERROR(cm, gm_sync->mutex_,
                    avm_malloc(sizeof(*(gm_sync->mutex_))));
    if (gm_sync->mutex_) pthread_mutex_init(gm_sync->mutex_, NULL);
  }
  if (gm_sync->cond_ == NULL) {
    CHECK_MEM_ERROR(cm, gm_sync->cond_,
                    avm_malloc(sizeof(*(gm_sync->cond_))));
    if (gm_sync->cond_) pthread_cond_init(gm_sync->cond_, NULL);
  }
  memset(gm_sync->task_state, 0, sizeof(gm_sync->task_state));
  memset(gm_sync->task_result, 0, sizeof(gm_sync->task_result));
  memset(gm_sync->committed, 0, sizeof(gm_sync->committed));
  memset(gm_sync->stopped, 0, sizeof(gm_sync->stopped));
  memset(gm_sync->dir_inflight, 0, sizeof(gm_sync->dir_inflight));
  memset(gm_sync->resolve_attempts, 0, sizeof(gm_sync->resolve_attempts));
  memset(gm_sync->resolve_rejects, 0, sizeof(gm_sync->resolve_rejects));
  gm_update_window(cpi, gm_sync);

  // Borrow the shared worker pool for intra-reference warp scoring. The pool
  // lock serializes use between concurrently executing reference tasks.
  AVxWorker *warp_workers = NULL;
  int warp_workers_n = 0;
  pthread_mutex_t warp_lock;
  int warp_lock_inited = 0;
  const int lfmt_n = av2_lfmt_num_workers(cpi);
  if (lfmt_n > 1) {
    warp_workers = av2_lfmt_pool_get(cpi, lfmt_n);
    if (warp_workers != NULL) {
      if (pthread_mutex_init(&warp_lock, NULL) == 0) {
        warp_lock_inited = 1;
        warp_workers_n = lfmt_n;
      }
    }
  }
  gm_sync->warp_workers = warp_workers;
  gm_sync->warp_num_workers = warp_workers_n;
  gm_sync->warp_lock = warp_lock_inited ? &warp_lock : NULL;
#endif

  assign_thread_to_dir(job_info->thread_id_to_dir, num_workers);
  prepare_gm_workers(cpi, gm_mt_worker_hook, num_workers);
  launch_enc_workers(&cpi->mt_info, num_workers);
  sync_enc_workers(&cpi->mt_info, &cpi->common, num_workers);

#if CONFIG_MULTITHREAD
  gm_sync->warp_workers = NULL;
  gm_sync->warp_num_workers = 0;
  gm_sync->warp_lock = NULL;
  if (warp_lock_inited) pthread_mutex_destroy(&warp_lock);
#endif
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
