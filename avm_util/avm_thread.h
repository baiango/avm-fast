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

#ifndef AVM_AVM_UTIL_AVM_THREAD_H_
#define AVM_AVM_UTIL_AVM_THREAD_H_

#include <stddef.h>
#include <stdint.h>

#include "config/avm_config.h"

#ifdef __cplusplus
extern "C" {
#endif

#if CONFIG_MULTITHREAD
#define MAX_NUM_THREADS 64
#else
#define MAX_NUM_THREADS 1
#endif  // CONFIG_MULTITHREAD

#if defined(__APPLE__)
#define MIN_THREAD_STACK_SIZE (1 << 22)
#endif  // __APPLE__

#if CONFIG_MULTITHREAD

#if defined(_WIN32) && !HAVE_PTHREAD_H
#include <errno.h>    // NOLINT
#include <process.h>  // NOLINT
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>  // NOLINT
typedef HANDLE pthread_t;
typedef int pthread_attr_t;
typedef CRITICAL_SECTION pthread_mutex_t;

#if _WIN32_WINNT < 0x0600
#error _WIN32_WINNT must target Windows Vista / Server 2008 or newer.
#endif
typedef CONDITION_VARIABLE pthread_cond_t;

#ifndef WINAPI_FAMILY_PARTITION
#define WINAPI_PARTITION_DESKTOP 1
#define WINAPI_FAMILY_PARTITION(x) x
#endif

#if !WINAPI_FAMILY_PARTITION(WINAPI_PARTITION_DESKTOP)
#define USE_CREATE_THREAD
#endif

//------------------------------------------------------------------------------
// simplistic pthread emulation layer

// _beginthreadex requires __stdcall
#define THREADFN unsigned int __stdcall
#define THREAD_RETURN(val) (unsigned int)((DWORD_PTR)val)

static INLINE int pthread_attr_init(pthread_attr_t *attr) {
  (void)attr;
  return 0;
}

static INLINE int pthread_attr_destroy(pthread_attr_t *attr) {
  (void)attr;
  return 0;
}

static INLINE int pthread_create(pthread_t *const thread,
                                 const pthread_attr_t *attr,
                                 unsigned int(__stdcall *start)(void *),
                                 void *arg) {
  (void)attr;
#ifdef USE_CREATE_THREAD
  *thread = CreateThread(NULL,          /* lpThreadAttributes */
                         0,             /* dwStackSize */
                         start, arg, 0, /* dwStackSize */
                         NULL);         /* lpThreadId */
#else
  *thread = (pthread_t)_beginthreadex(NULL,          /* void *security */
                                      0,             /* unsigned stack_size */
                                      start, arg, 0, /* unsigned initflag */
                                      NULL);         /* unsigned *thrdaddr */
#endif
  if (*thread == NULL) return 1;
  SetThreadPriority(*thread, THREAD_PRIORITY_ABOVE_NORMAL);
  return 0;
}

static INLINE int pthread_join(pthread_t thread, void **value_ptr) {
  (void)value_ptr;
  return (WaitForSingleObjectEx(thread, INFINITE, FALSE /*bAlertable*/) !=
              WAIT_OBJECT_0 ||
          CloseHandle(thread) == 0);
}

// Mutex
static INLINE int pthread_mutex_init(pthread_mutex_t *const mutex,
                                     void *mutexattr) {
  (void)mutexattr;
  InitializeCriticalSectionEx(mutex, 0 /*dwSpinCount*/, 0 /*Flags*/);
  return 0;
}

static INLINE int pthread_mutex_trylock(pthread_mutex_t *const mutex) {
  return TryEnterCriticalSection(mutex) ? 0 : EBUSY;
}

static INLINE int pthread_mutex_lock(pthread_mutex_t *const mutex) {
  EnterCriticalSection(mutex);
  return 0;
}

static INLINE int pthread_mutex_unlock(pthread_mutex_t *const mutex) {
  LeaveCriticalSection(mutex);
  return 0;
}

static INLINE int pthread_mutex_destroy(pthread_mutex_t *const mutex) {
  DeleteCriticalSection(mutex);
  return 0;
}

// Condition
static INLINE int pthread_cond_destroy(pthread_cond_t *const condition) {
  (void)condition;
  return 0;
}

static INLINE int pthread_cond_init(pthread_cond_t *const condition,
                                    void *cond_attr) {
  (void)cond_attr;
  InitializeConditionVariable(condition);
  return 0;
}

static INLINE int pthread_cond_signal(pthread_cond_t *const condition) {
  WakeConditionVariable(condition);
  return 0;
}

static INLINE int pthread_cond_broadcast(pthread_cond_t *const condition) {
  WakeAllConditionVariable(condition);
  return 0;
}

static INLINE int pthread_cond_wait(pthread_cond_t *const condition,
                                    pthread_mutex_t *const mutex) {
  int ok;
  ok = SleepConditionVariableCS(condition, mutex, INFINITE);
  return !ok;
}
#elif defined(__OS2__)
#define INCL_DOS
#include <os2.h>  // NOLINT

#include <errno.h>        // NOLINT
#include <stdlib.h>       // NOLINT
#include <sys/builtin.h>  // NOLINT

#define pthread_t TID
#define pthread_mutex_t HMTX

typedef struct {
  HEV event_sem_;
  HEV ack_sem_;
  volatile unsigned wait_count_;
} pthread_cond_t;

//------------------------------------------------------------------------------
// simplistic pthread emulation layer

#define THREADFN void *
#define THREAD_RETURN(val) (val)

typedef struct {
  void *(*start_)(void *);
  void *arg_;
} thread_arg;

static void thread_start(void *arg) {
  thread_arg targ = *(thread_arg *)arg;
  free(arg);

  targ.start_(targ.arg_);
}

static INLINE int pthread_create(pthread_t *const thread, const void *attr,
                                 void *(*start)(void *), void *arg) {
  int tid;
  thread_arg *targ = (thread_arg *)malloc(sizeof(*targ));
  if (targ == NULL) return 1;

  (void)attr;

  targ->start_ = start;
  targ->arg_ = arg;
  tid = (pthread_t)_beginthread(thread_start, NULL, 1024 * 1024, targ);
  if (tid == -1) {
    free(targ);
    return 1;
  }

  *thread = tid;
  return 0;
}

static INLINE int pthread_join(pthread_t thread, void **value_ptr) {
  (void)value_ptr;
  return DosWaitThread(&thread, DCWW_WAIT) != 0;
}

// Mutex
static INLINE int pthread_mutex_init(pthread_mutex_t *const mutex,
                                     void *mutexattr) {
  (void)mutexattr;
  return DosCreateMutexSem(NULL, mutex, 0, FALSE) != 0;
}

static INLINE int pthread_mutex_trylock(pthread_mutex_t *const mutex) {
  return DosRequestMutexSem(*mutex, SEM_IMMEDIATE_RETURN) == 0 ? 0 : EBUSY;
}

static INLINE int pthread_mutex_lock(pthread_mutex_t *const mutex) {
  return DosRequestMutexSem(*mutex, SEM_INDEFINITE_WAIT) != 0;
}

static INLINE int pthread_mutex_unlock(pthread_mutex_t *const mutex) {
  return DosReleaseMutexSem(*mutex) != 0;
}

static INLINE int pthread_mutex_destroy(pthread_mutex_t *const mutex) {
  return DosCloseMutexSem(*mutex) != 0;
}

// Condition
static INLINE int pthread_cond_destroy(pthread_cond_t *const condition) {
  int ok = 1;
  ok &= DosCloseEventSem(condition->event_sem_) == 0;
  ok &= DosCloseEventSem(condition->ack_sem_) == 0;
  return !ok;
}

static INLINE int pthread_cond_init(pthread_cond_t *const condition,
                                    void *cond_attr) {
  int ok = 1;
  (void)cond_attr;

  ok &=
      DosCreateEventSem(NULL, &condition->event_sem_, DCE_POSTONE, FALSE) == 0;
  ok &= DosCreateEventSem(NULL, &condition->ack_sem_, DCE_POSTONE, FALSE) == 0;
  if (!ok) {
    pthread_cond_destroy(condition);
    return 1;
  }
  condition->wait_count_ = 0;
  return 0;
}

static INLINE int pthread_cond_signal(pthread_cond_t *const condition) {
  int ok = 1;

  if (!__atomic_cmpxchg32(&condition->wait_count_, 0, 0)) {
    ok &= DosPostEventSem(condition->event_sem_) == 0;
    ok &= DosWaitEventSem(condition->ack_sem_, SEM_INDEFINITE_WAIT) == 0;
  }

  return !ok;
}

static INLINE int pthread_cond_broadcast(pthread_cond_t *const condition) {
  int ok = 1;

  while (!__atomic_cmpxchg32(&condition->wait_count_, 0, 0))
    ok &= pthread_cond_signal(condition) == 0;

  return !ok;
}

static INLINE int pthread_cond_wait(pthread_cond_t *const condition,
                                    pthread_mutex_t *const mutex) {
  int ok = 1;

  __atomic_increment(&condition->wait_count_);

  ok &= pthread_mutex_unlock(mutex) == 0;

  ok &= DosWaitEventSem(condition->event_sem_, SEM_INDEFINITE_WAIT) == 0;

  __atomic_decrement(&condition->wait_count_);

  ok &= DosPostEventSem(condition->ack_sem_) == 0;

  pthread_mutex_lock(mutex);

  return !ok;
}
#else                 // _WIN32
#include <pthread.h>  // NOLINT
#define THREADFN void *
#define THREAD_RETURN(val) val
#endif

#endif  // CONFIG_MULTITHREAD

// State of the worker thread object
typedef enum {
  NOT_OK = 0,  // object is unusable
  OK,          // ready to work
  WORK         // busy finishing the current task
} AVxWorkerStatus;

// Function to be called by the worker thread. Takes two opaque pointers as
// arguments (data1 and data2). Should return true on success and return false
// in case of error.
typedef int (*AVxWorkerHook)(void *, void *);

// Platform-dependent implementation details for the worker.
typedef struct AVxWorkerImpl AVxWorkerImpl;

// Synchronization object used to launch job in the worker thread
typedef struct AVxWorker {
  AVxWorkerImpl *impl_;
  AVxWorkerStatus status_;
  // Thread name for the debugger. If not NULL, must point to a string that
  // outlives the worker thread. For portability, use a name <= 15 characters
  // long (not including the terminating NUL character).
  const char *thread_name;
  AVxWorkerHook hook;  // hook to call
  void *data1;         // first argument passed to 'hook'
  void *data2;         // second argument passed to 'hook'
  int had_error;       // true if a call to 'hook' returned false
  // Stable lane identity used for locality-aware scratch ownership, NUMA
  // placement and batch dispatch. The caller supplies these through the
  // setters below; zero/-1 defaults are safe.
  int lane_index;
  int numa_node;
  int role;  // AVxWorkerRole
  uint64_t cpu_affinity_mask;
  // Internal batch-hub attachment set by avm_batch_hub_attach().
  struct AVxBatchHub *batch_hub;
  int batch_lane;
} AVxWorker;

// Placement roles. FOREGROUND lanes are preferred for critical dependency
// producers and final reducers; BACKGROUND lanes host independent analysis.
typedef enum {
  AVM_WORKER_ROLE_DEFAULT = 0,
  AVM_WORKER_ROLE_FOREGROUND = 1,
  AVM_WORKER_ROLE_BACKGROUND = 2,
} AVxWorkerRole;

// Opaque shared publication hub for default-runtime worker batches.
typedef struct AVxBatchHub AVxBatchHub;

// The interface for all thread-worker related functions. All these functions
// must be implemented.
typedef struct {
  // Must be called first, before any other method.
  void (*init)(AVxWorker *const worker);
  // Must be called to initialize the object and spawn the thread. Re-entrant.
  // Will potentially launch the thread. Returns false in case of error.
  int (*reset)(AVxWorker *const worker);
  // Makes sure the previous work is finished. Returns true if worker->had_error
  // was not set and no error condition was triggered by the working thread.
  int (*sync)(AVxWorker *const worker);
  // Triggers the thread to call hook() with data1 and data2 arguments. These
  // hook/data1/data2 values can be changed at any time before calling this
  // function, but not be changed afterward until the next call to Sync().
  void (*launch)(AVxWorker *const worker);
  // This function is similar to launch() except that it calls the
  // hook directly instead of using a thread. Convenient to bypass the thread
  // mechanism while still using the AVxWorker structs. sync() must
  // still be called afterward (for error reporting).
  void (*execute)(AVxWorker *const worker);
  // Kill the thread and terminate the object. To use the object again, one
  // must call reset() again.
  void (*end)(AVxWorker *const worker);
  // Optional two-phase shutdown. request_end() wakes an idle worker and marks
  // it to exit without waiting; join() waits for the thread and releases its
  // private state. Callers fall back to end() when either entry is NULL.
  void (*request_end)(AVxWorker *const worker);
  void (*join)(AVxWorker *const worker);
} AVxWorkerInterface;

// Install a new set of threading functions, overriding the defaults. This
// should be done before any workers are started, i.e., before any encoding or
// decoding takes place. The contents of the interface struct are copied, it
// is safe to free the corresponding memory after this call. This function is
// not thread-safe. Return false in case of invalid pointer or methods.
int avm_set_worker_interface(const AVxWorkerInterface *const winterface);

// Retrieve the currently set thread worker interface.
const AVxWorkerInterface *avm_get_worker_interface(void);

// Returns the number of logical processors available to the process, or 1 if
// it cannot be determined.
int avm_num_cores(void);

//------------------------------------------------------------------------------
// CPU topology and shared worker budget (R7).

typedef struct AVxTopologyInfo {
  int logical_cpus;       // logical CPUs permitted to this process
  int physical_cores;     // distinct physical cores among permitted CPUs
  int performance_cores;  // high-throughput core class (equals physical if flat)
  int efficiency_cores;
  int numa_nodes;
  int quota_cpus;         // sustained CPU budget from cgroup/quota, 0 if none
  int effective_cpus;     // min(logical_cpus, quota_cpus) when quota present
  int smt_enabled;
  int affinity_generation;
} AVxTopologyInfo;

// Cached topology snapshot. Refresh explicitly after changing affinity or
// quotas; conservative fallbacks are used when platform APIs are unavailable.
const AVxTopologyInfo *avm_thread_topology(void);
void avm_refresh_cpu_topology(void);
int avm_num_physical_cores(void);
int avm_num_performance_cores(void);

// Optional application-supplied executor budget. Zero (default) means auto.
// Explicit codec thread limits still cap the effective count.
void avm_set_thread_budget(int max_workers);
int avm_get_thread_budget(void);
// Chooses a default worker count from topology, budget and SMT policy. For
// compute-heavy coding physical cores are selected before SMT siblings.
int avm_auto_worker_count(int compute_heavy);

//------------------------------------------------------------------------------
// Local worker placement and locality hooks (R8/R9).

void avm_worker_set_role(AVxWorker *const worker, int role);
void avm_worker_set_lane_index(AVxWorker *const worker, int lane_index);
void avm_worker_set_numa_node(AVxWorker *const worker, int node);
void avm_worker_set_cpu_affinity_mask(AVxWorker *const worker, uint64_t mask);
int avm_thread_current_node(void);
int avm_thread_num_numa_nodes(void);

//------------------------------------------------------------------------------
// Default-runtime batch publication (R3). A hub is attached to a worker group
// and lets the controller publish one descriptor for many lanes, wake lanes
// hierarchically, and wait on a single completion event. Workers without a hub
// (or with a custom worker interface) transparently use the per-worker
// interface adapter.

AVxBatchHub *avm_batch_hub_create(AVxWorker *workers, int capacity);
void avm_batch_hub_destroy(AVxBatchHub *hub);
void avm_batch_hub_attach(AVxBatchHub *hub, AVxWorker *worker, int lane);
int avm_batch_hub_run(AVxBatchHub *hub, int num_workers, AVxWorkerHook hook,
                      const void *data1_base, size_t data1_stride,
                      const void *data2_base, size_t data2_stride,
                      uint64_t eligible_mask, int use_worker_fields);
// Convenience wrapper used by av2_run_workers(). Returns 1 on success.
int avm_worker_batch_run(AVxWorker *workers, int num_workers,
                         AVxWorkerHook hook, const void *data1_base,
                         size_t data1_stride, const void *data2_base,
                         size_t data2_stride, uint64_t eligible_mask,
                         int use_worker_fields);

//------------------------------------------------------------------------------
// Process-wide LFMT lease reservation (R2). Team reservations are published
// through the calling thread's active window; launches made through
// avm_worker_launch_lfmt() consume the reservation without re-probing the
// global pool, and staggers run inline when no grant is left.

int avm_worker_lfmt_reserve_team(int requested_aux);
void avm_worker_lfmt_release_team(int count);
void avm_worker_lfmt_team_begin(int requested_aux);
int avm_worker_lfmt_team_granted(void);
int avm_worker_lfmt_team_width(void);
int avm_worker_lfmt_team_active(void);
void avm_worker_lfmt_team_end(void);
int avm_worker_runtime_is_default(void);
int avm_worker_lfmt_active_leases(void);
void avm_worker_set_lfmt_auto(AVxWorker *const worker, int enable);
// Thread-local private LFMT mode for dedicated stages (e.g. async LAP): team
// widths are reserved locally and never consume process-wide leases or perturb
// other encoders' negotiated widths.
void avm_worker_lfmt_set_private(int enable);
int avm_worker_lfmt_private_active(void);
void avm_worker_launch_lfmt(AVxWorker *const worker);

//------------------------------------------------------------------------------
// Adaptive short waits (R6) and address-wait backend introspection (R5).

int avm_event_wait32_supported(void);
void avm_thread_cpu_pause(void);
int avm_thread_spin_allowed(void);
int avm_thread_spin_budget(void);
void avm_thread_spin_note(int stage, uint64_t wait_ns, int spun);
uint64_t avm_thread_clock_ns(void);
uint32_t avm_thread_measured_speed_ns(void);

//------------------------------------------------------------------------------
// Cooperative local-queue task groups (R4). Tasks may be submitted from the
// controller or nested from an executing task; owners use LIFO local deques,
// thieves take from the opposite end, and external work enters a bounded
// injection queue. Queue/depth overflow falls back to inline execution.

typedef int (*AVxTaskFn)(void *arg);
typedef struct AVxTaskGroup AVxTaskGroup;

AVxTaskGroup *avm_task_group_create(int max_queue);
void avm_task_group_destroy(AVxTaskGroup *group);
// Runs num_tasks calls of fn(args[i]) on the supplied worker team (lane 0 is
// the calling thread). Returns 1 if all tasks succeeded and the group drained.
int avm_task_group_run(AVxTaskGroup *group, AVxTaskFn fn, void *const *args,
                       int num_tasks, AVxWorker *workers, int num_workers);
int avm_task_group_scratch_slot(void);
int avm_task_group_depth(void);
int avm_thread_current_worker_lane(void);

//------------------------------------------------------------------------------
// Measurement and sampled event trace (R10).

typedef struct AVxThreadStats {
  uint64_t launches;
  uint64_t executions;
  uint64_t sync_calls;
  uint64_t sync_blocked;
  uint64_t sync_wake_ns_sum;
  uint64_t sync_wake_ns_max;
  uint64_t batch_dispatches;
  uint64_t batch_lanes;
  uint64_t lease_acquires;
  uint64_t lease_fallbacks;
  uint64_t spin_attempts;
  uint64_t spin_successes;
  uint64_t row_waits;
  uint64_t row_wait_ns_sum;
  uint64_t row_wait_ns_max;
  uint64_t task_runs;
  uint64_t task_steals;
  uint64_t stage_hist[8][16];
} AVxThreadStats;

void avm_thread_stats_reset(void);
void avm_thread_stats_get(AVxThreadStats *stats);
void avm_thread_trace_enable(int enable);
int avm_thread_trace_enabled(void);
void avm_thread_trace_set_context(int stage, uint64_t frame);
void avm_thread_trace_event(int type, uint64_t arg);
void avm_thread_trace_report(const char *path);
void avm_thread_trace_flush_env(void);

//------------------------------------------------------------------------------

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AVM_AVM_UTIL_AVM_THREAD_H_
