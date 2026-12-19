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
#include <string.h>  // for memset()

#include "avm_mem/avm_mem.h"
#include "avm_util/avm_thread.h"

#if !defined(_WIN32)
#include <unistd.h>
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
};

//------------------------------------------------------------------------------

static void execute(AVxWorker *const worker);  // Forward declaration.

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
  pthread_mutex_lock(&worker->impl_->mutex_);
  while (!done) {
    while (worker->status_ == OK) {  // wait in idling mode
      pthread_cond_wait(&worker->impl_->condition_, &worker->impl_->mutex_);
    }
    if (worker->status_ == WORK) {
      const unsigned int active_gen = worker->impl_->active_gen;
      // Run the hook outside the mutex so a joining controller can acquire the
      // lock while the worker is still executing.
      pthread_mutex_unlock(&worker->impl_->mutex_);
      execute(worker);
      pthread_mutex_lock(&worker->impl_->mutex_);
      worker->status_ = OK;
      __atomic_store_n(&worker->impl_->completed_gen, active_gen,
                       __ATOMIC_RELEASE);
      // signal to the main thread only if it is waiting for completion
      if (worker->impl_->sync_waiters != 0) {
        pthread_cond_signal(&worker->impl_->condition_);
      }
    } else if (worker->status_ == NOT_OK) {  // finish the worker
      done = 1;
    }
  }
  pthread_mutex_unlock(&worker->impl_->mutex_);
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
        const unsigned int next = worker->impl_->submitted_gen + 1u;
        worker->impl_->active_gen = next;
        __atomic_store_n(&worker->impl_->submitted_gen, next,
                         __ATOMIC_RELEASE);
      }
      worker->status_ = new_status;
      pthread_cond_signal(&worker->impl_->condition_);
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
#if CONFIG_MULTITHREAD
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

int avm_num_cores(void) {
#if defined(_WIN32)
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  return info.dwNumberOfProcessors > 0 ? (int)info.dwNumberOfProcessors : 1;
#elif defined(_SC_NPROCESSORS_ONLN)
  const long n = sysconf(_SC_NPROCESSORS_ONLN);
  return n > 0 ? (int)n : 1;
#else
  return 1;
#endif
}

//------------------------------------------------------------------------------
