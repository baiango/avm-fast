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
//
// Multi-threaded worker
//
// Original source:
//  https://chromium.googlesource.com/webm/libwebp

// Enable GNU extensions in glibc so that we can call pthread_setname_np().
// This must be before any #include statements.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <assert.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>  // for memset()

#include "avm_mem/avm_mem.h"
#include "avm_util/avm_thread.h"

#if !defined(_WIN32)
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#if defined(__APPLE__) && defined(__has_include)
#if __has_include(<os/os_sync_wait_on_address.h>)
#include <os/os_sync_wait_on_address.h>
#define AVM_THREAD_HAS_OS_SYNC_WAIT 1
#endif
#endif

// Worker whose hook is currently running on this thread. Control calls issued
// re-entrantly from a worker's own hook are rejected instead of deadlocking on
// that worker's completion.
static _Thread_local const AVxWorker *g_executing_worker = NULL;

#if CONFIG_MULTITHREAD

struct AVxWorkerImpl {
  pthread_mutex_t mutex_;
  pthread_cond_t condition_;
  pthread_t thread_;
  // Controller waiting for WORK to finish. The worker only signals completion
  // when a controller is actually registered on the condition variable.
  int sync_waiters;
  // Private submission/completion generations for the already-completed join
  // fast path. Wrap is safe under the single-controller contract: a new
  // submission is always previous + 1 and cannot equal the prior completion.
  unsigned int submitted_gen;
  unsigned int completed_gen;
  unsigned int active_gen;
#if defined(AVM_THREAD_HAS_OS_SYNC_WAIT)
  // Apple address-wait command channel. cmd_seq is release-published by the
  // controller and compare-parked by the idle worker; completion stays on the
  // condition variable above. use_addr_wait drops to 0 only under mutex_ when
  // the OS entry point reports EINVAL/ENOSYS (or for forced fallback tests).
  unsigned int cmd_seq;
  int use_addr_wait;
  int addr_wait_sim_enosys;
#endif
  // Auto-LFMT process-wide lease: launch leases one auxiliary slot; the
  // worker returns it after the hook completes. Inline fallback for the auto
  // pool only runs independent nonbarrier LFMT hooks.
  int lfmt_auto;
  int lease_active;
};

//------------------------------------------------------------------------------

static void execute(AVxWorker *const worker);  // Forward declaration.

#if defined(AVM_THREAD_HAS_OS_SYNC_WAIT)
static int thread_addr_wait_available(void) {
  if (!__builtin_available(macOS 14.4, *)) return 0;
  const char *env = getenv("AV2_THREAD_NO_ADDR_WAIT");
  return env == NULL || atoi(env) == 0;
}
#endif

// Process-wide auto-LFMT auxiliary reservations. The pool itself stays
// per-context (high-water resident), but auto-sized launches share the core
// budget so two concurrent encoders cannot both claim all free slots.
static int g_lfmt_active_leases = 0;

static int lfmt_auto_aux_capacity(void) {
  const int cores = avm_num_cores();
  int max_threads = cores - 1;
  if (max_threads > 8) max_threads = 8;
  return max_threads > 1 ? max_threads - 1 : 0;
}

static int lfmt_try_acquire_lease(void) {
  const int cap = lfmt_auto_aux_capacity();
  if (cap <= 0) return 0;
  int cur = __atomic_load_n(&g_lfmt_active_leases, __ATOMIC_RELAXED);
  for (;;) {
    if (cur >= cap) return 0;
    if (__atomic_compare_exchange_n(&g_lfmt_active_leases, &cur, cur + 1, 1,
                                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
      return 1;
    }
  }
}

static void lfmt_release_lease(void) {
  __atomic_sub_fetch(&g_lfmt_active_leases, 1, __ATOMIC_RELEASE);
}

static THREADFN thread_loop(void *ptr) {
  AVxWorker *const worker = (AVxWorker *)ptr;
#ifdef __APPLE__
  if (worker->thread_name != NULL) {
    // Apple's version of pthread_setname_np takes one argument and operates on
    // the current thread only. The maximum size of the thread_name buffer was
    // noted in the Chromium source code and was confirmed by experiments. If
    // thread_name is too long, pthread_setname_np returns -1 with errno
    // ENAMETOOLONG (63).
    char thread_name[64];
    strncpy(thread_name, worker->thread_name, sizeof(thread_name) - 1);
    thread_name[sizeof(thread_name) - 1] = '\0';
    pthread_setname_np(thread_name);
  }
#elif defined(__GLIBC__) || defined(__BIONIC__)
  if (worker->thread_name != NULL) {
    // Linux and Android require names (with nul) fit in 16 chars, otherwise
    // pthread_setname_np() returns ERANGE (34).
    char thread_name[16];
    strncpy(thread_name, worker->thread_name, sizeof(thread_name) - 1);
    thread_name[sizeof(thread_name) - 1] = '\0';
    pthread_setname_np(pthread_self(), thread_name);
  }
#endif
  int done = 0;
  AVxWorkerImpl *const impl = worker->impl_;
  pthread_mutex_lock(&impl->mutex_);
  while (!done) {
    while (worker->status_ == OK) {  // wait in idling mode
#if defined(AVM_THREAD_HAS_OS_SYNC_WAIT)
      if (impl->use_addr_wait) {
        const unsigned int seq =
            __atomic_load_n(&impl->cmd_seq, __ATOMIC_ACQUIRE);
        int fallback = 0;
        pthread_mutex_unlock(&impl->mutex_);
        if (impl->addr_wait_sim_enosys) {
          fallback = 1;
        } else if (__builtin_available(macOS 14.4, *)) {
          if (os_sync_wait_on_address((void *)&impl->cmd_seq, (uint64_t)seq,
                                      sizeof(impl->cmd_seq),
                                      OS_SYNC_WAIT_ON_ADDRESS_NONE) < 0 &&
              (errno == EINVAL || errno == ENOSYS)) {
            fallback = 1;
          }
        } else {
          fallback = 1;
        }
        pthread_mutex_lock(&impl->mutex_);
        if (fallback) impl->use_addr_wait = 0;
        continue;
      }
#endif
      pthread_cond_wait(&impl->condition_, &impl->mutex_);
    }
    if (worker->status_ == WORK) {
      const unsigned int active_gen = impl->active_gen;
      const int lfmt_leased = impl->lfmt_auto;
      // Run the hook outside the mutex so a joining controller can acquire the
      // lock while the worker is still executing.
      pthread_mutex_unlock(&impl->mutex_);
      execute(worker);
      if (lfmt_leased &&
          __atomic_exchange_n(&impl->lease_active, 0, __ATOMIC_ACQ_REL)) {
        lfmt_release_lease();
      }
      pthread_mutex_lock(&impl->mutex_);
      worker->status_ = OK;
      __atomic_store_n(&impl->completed_gen, active_gen, __ATOMIC_RELEASE);
      // signal to the main thread only if it is waiting for completion
      if (impl->sync_waiters != 0) {
        pthread_cond_signal(&impl->condition_);
      }
    } else if (worker->status_ == NOT_OK) {  // finish the worker
      done = 1;
    }
  }
  pthread_mutex_unlock(&impl->mutex_);
  return THREAD_RETURN(NULL);  // Thread is finished
}

// main thread state control
static void change_state(AVxWorker *const worker, AVxWorkerStatus new_status) {
  // No-op when attempting to change state on a thread that didn't come up.
  // Checking status_ without acquiring the lock first would result in a data
  // race.
  if (worker->impl_ == NULL || g_executing_worker == worker) return;

  pthread_mutex_lock(&worker->impl_->mutex_);
  if (worker->status_ >= OK) {
    // wait for the worker to finish
    while (worker->status_ != OK) {
      worker->impl_->sync_waiters++;
      pthread_cond_wait(&worker->impl_->condition_, &worker->impl_->mutex_);
      worker->impl_->sync_waiters--;
    }
    // assign new status and release the working thread if needed
    if (new_status != OK) {
      if (new_status == WORK) {
        const unsigned int next =
            __atomic_load_n(&worker->impl_->submitted_gen,
                            __ATOMIC_RELAXED) + 1u;
        worker->impl_->active_gen = next;
        __atomic_store_n(&worker->impl_->submitted_gen, next,
                         __ATOMIC_RELEASE);
      }
      worker->status_ = new_status;
#if defined(AVM_THREAD_HAS_OS_SYNC_WAIT)
      if (worker->impl_->use_addr_wait) {
        const unsigned int seq =
            __atomic_load_n(&worker->impl_->cmd_seq, __ATOMIC_RELAXED) + 1u;
        __atomic_store_n(&worker->impl_->cmd_seq, seq, __ATOMIC_RELEASE);
        if (__builtin_available(macOS 14.4, *)) {
          (void)os_sync_wake_by_address_any(&worker->impl_->cmd_seq,
                                            sizeof(worker->impl_->cmd_seq),
                                            OS_SYNC_WAKE_BY_ADDRESS_NONE);
        } else {
          pthread_cond_signal(&worker->impl_->condition_);
        }
      } else
#endif
      {
        pthread_cond_signal(&worker->impl_->condition_);
      }
    }
  }
  pthread_mutex_unlock(&worker->impl_->mutex_);
}

#endif  // CONFIG_MULTITHREAD

//------------------------------------------------------------------------------

static void init(AVxWorker *const worker) {
  memset(worker, 0, sizeof(*worker));
  worker->status_ = NOT_OK;
}

static int worker_sync(AVxWorker *const worker) {
#if CONFIG_MULTITHREAD
  if (worker->impl_ != NULL) {
    const unsigned int submitted =
        __atomic_load_n(&worker->impl_->submitted_gen, __ATOMIC_ACQUIRE);
    const unsigned int completed =
        __atomic_load_n(&worker->impl_->completed_gen, __ATOMIC_ACQUIRE);
    if (submitted != completed) change_state(worker, OK);
  }
#endif
  assert(worker->status_ <= OK);
  return !worker->had_error;
}

static int reset(AVxWorker *const worker) {
  int ok = 1;
  if (g_executing_worker == worker) return 0;
  worker->had_error = 0;
  if (worker->status_ < OK) {
#if CONFIG_MULTITHREAD
    // Give each worker's private pthread state its own 128-byte-aligned span
    // so unrelated pool workers cannot invalidate neighbouring runtime locks.
    const size_t impl_size = (sizeof(AVxWorkerImpl) + 127u) & ~(size_t)127u;
    worker->impl_ = (AVxWorkerImpl *)avm_memalign(128, impl_size);
    if (worker->impl_ == NULL) {
      return 0;
    }
    memset(worker->impl_, 0, impl_size);
    assert(((size_t)worker->impl_ & 127u) == 0);
    if (pthread_mutex_init(&worker->impl_->mutex_, NULL)) {
      goto Error;
    }
    if (pthread_cond_init(&worker->impl_->condition_, NULL)) {
      pthread_mutex_destroy(&worker->impl_->mutex_);
      goto Error;
    }
    pthread_attr_t attr;
    if (pthread_attr_init(&attr)) goto Error2;
#if defined(__APPLE__)
    size_t stacksize;
    if (!pthread_attr_getstacksize(&attr, &stacksize)) {
      const size_t kMinStackSize = MIN_THREAD_STACK_SIZE;
      if (stacksize < kMinStackSize &&
          pthread_attr_setstacksize(&attr, kMinStackSize)) {
        pthread_attr_destroy(&attr);
        goto Error2;
      }
    }
#endif  // __APPLE__
#if defined(AVM_THREAD_HAS_OS_SYNC_WAIT)
    worker->impl_->cmd_seq = 0;
    worker->impl_->use_addr_wait = thread_addr_wait_available();
    const char *enosys_env = getenv("AV2_THREAD_ADDR_WAIT_ENOSYS");
    worker->impl_->addr_wait_sim_enosys =
        enosys_env != NULL && atoi(enosys_env) != 0;
#endif
    // Publish ready state before creation; pthread_create provides the
    // happens-before edge to the new worker thread. Roll the status and impl
    // back before returning if creation fails.
    worker->status_ = OK;
    if (pthread_create(&worker->impl_->thread_, &attr, thread_loop, worker)) {
      worker->status_ = NOT_OK;
      pthread_attr_destroy(&attr);
      goto Error2;
    }
    pthread_attr_destroy(&attr);
    goto Success;
  Error2:
    pthread_mutex_destroy(&worker->impl_->mutex_);
    pthread_cond_destroy(&worker->impl_->condition_);
  Error:
    avm_free(worker->impl_);
    worker->impl_ = NULL;
    return 0;
  Success:;
#else
    worker->status_ = OK;
#endif
  } else if (worker->status_ > OK) {
    ok = worker_sync(worker);
  }
  assert(!ok || (worker->status_ == OK));
  return ok;
}

static void execute(AVxWorker *const worker) {
  const AVxWorker *const prev_executing = g_executing_worker;
  g_executing_worker = worker;
  if (worker->hook != NULL) {
    worker->had_error |= !worker->hook(worker->data1, worker->data2);
  }
  g_executing_worker = prev_executing;
}

static void launch(AVxWorker *const worker) {
  if (g_executing_worker == worker) return;
#if CONFIG_MULTITHREAD
  AVxWorkerImpl *const impl = worker->impl_;
  if (impl != NULL && impl->lfmt_auto) {
    if (!lfmt_try_acquire_lease()) {
#if defined(__APPLE__)
      qos_class_t saved_class = QOS_CLASS_UNSPECIFIED;
      int saved_relqos = 0;
      const int have_qos = pthread_get_qos_class_np(
                               pthread_self(), &saved_class, &saved_relqos) ==
                           0;
#endif
      // No auto slot available: execute this independent nonbarrier LFMT hook
      // inline, restoring the caller's QoS class afterwards.
      execute(worker);
#if defined(__APPLE__)
      if (have_qos) {
        qos_class_t cur_class;
        int cur_relqos;
        if (pthread_get_qos_class_np(pthread_self(), &cur_class, &cur_relqos) !=
                0 ||
            cur_class != saved_class || cur_relqos != saved_relqos) {
          (void)pthread_set_qos_class_self_np(saved_class, saved_relqos);
        }
      }
#endif
      return;
    }
    __atomic_store_n(&impl->lease_active, 1, __ATOMIC_RELEASE);
  }
  change_state(worker, WORK);
#else
  execute(worker);
#endif
}

static void request_end(AVxWorker *const worker) {
#if CONFIG_MULTITHREAD
  if (worker->impl_ != NULL) {
    change_state(worker, NOT_OK);
  }
#else
  worker->status_ = NOT_OK;
#endif
}

static void join(AVxWorker *const worker) {
  if (g_executing_worker == worker) return;
#if CONFIG_MULTITHREAD
  if (worker->impl_ != NULL) {
    pthread_join(worker->impl_->thread_, NULL);
    pthread_mutex_destroy(&worker->impl_->mutex_);
    pthread_cond_destroy(&worker->impl_->condition_);
    avm_free(worker->impl_);
    worker->impl_ = NULL;
  }
#else
  assert(worker->impl_ == NULL);
#endif
  assert(worker->status_ == NOT_OK);
}

static void end(AVxWorker *const worker) {
#if CONFIG_MULTITHREAD
  if (worker->impl_ != NULL) {
    change_state(worker, NOT_OK);
    join(worker);
  }
#else
  request_end(worker);
#endif
  assert(worker->status_ == NOT_OK);
}

//------------------------------------------------------------------------------

static AVxWorkerInterface g_worker_interface = {
  init, reset, worker_sync, launch, execute, end, request_end, join
};

int avm_worker_runtime_is_default(void) {
  return g_worker_interface.launch == launch &&
         g_worker_interface.sync == worker_sync &&
         g_worker_interface.execute == execute &&
         g_worker_interface.reset == reset &&
         g_worker_interface.end == end;
}

int avm_worker_lfmt_active_leases(void) {
#if CONFIG_MULTITHREAD
  return __atomic_load_n(&g_lfmt_active_leases, __ATOMIC_RELAXED);
#else
  return 0;
#endif
}

void avm_worker_set_lfmt_auto(AVxWorker *const worker, int enable) {
#if CONFIG_MULTITHREAD
  if (worker != NULL && worker->impl_ != NULL) {
    worker->impl_->lfmt_auto = enable != 0;
  }
#else
  (void)worker;
  (void)enable;
#endif
}

int avm_set_worker_interface(const AVxWorkerInterface *const winterface) {
  if (winterface == NULL || winterface->init == NULL ||
      winterface->reset == NULL || winterface->sync == NULL ||
      winterface->launch == NULL || winterface->execute == NULL ||
      winterface->end == NULL) {
    return 0;
  }
  g_worker_interface = *winterface;
  return 1;
}

const AVxWorkerInterface *avm_get_worker_interface(void) {
  return &g_worker_interface;
}

#if defined(__APPLE__) && CONFIG_MULTITHREAD
static pthread_once_t g_apple_cores_once = PTHREAD_ONCE_INIT;
static int g_apple_cores_cached = 1;

static void init_apple_cores(void) {
#if defined(_SC_NPROCESSORS_CONF)
  const long hw = sysconf(_SC_NPROCESSORS_CONF);
#else
  const long hw = sysconf(_SC_NPROCESSORS_ONLN);
#endif
  g_apple_cores_cached = hw > 0 ? (int)hw : 1;
}
#endif

int avm_num_cores(void) {
#if defined(_WIN32)
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  return info.dwNumberOfProcessors > 0 ? (int)info.dwNumberOfProcessors : 1;
#elif defined(__APPLE__)
  // Apple hardware topology is fixed for the process; cache the configured
  // hardware count once so repeated auto LFMT sizing does not re-probe sysconf.
#if CONFIG_MULTITHREAD
  (void)pthread_once(&g_apple_cores_once, init_apple_cores);
  return g_apple_cores_cached;
#else
#if defined(_SC_NPROCESSORS_CONF)
  const long hw = sysconf(_SC_NPROCESSORS_CONF);
#else
  const long hw = sysconf(_SC_NPROCESSORS_ONLN);
#endif
  return hw > 0 ? (int)hw : 1;
#endif
#elif defined(_SC_NPROCESSORS_ONLN)
  const long n = sysconf(_SC_NPROCESSORS_ONLN);
  return n > 0 ? (int)n : 1;
#else
  return 1;
#endif
}

//------------------------------------------------------------------------------
