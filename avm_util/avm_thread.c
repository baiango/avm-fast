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
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>  // for memset()
#include <time.h>

#include "avm_mem/avm_mem.h"
#include "avm_util/avm_thread.h"

#if !defined(_WIN32)
#include <unistd.h>
#endif
#if defined(__linux__)
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#endif
#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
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
static _Thread_local int g_current_lane = 0;
// Cooperative task-group context for the currently executing task.
static _Thread_local void *g_task_group = NULL;
static _Thread_local unsigned int t_lane_speed_ema = 0;
static _Thread_local unsigned int t_exec_sample_counter = 0;
static _Thread_local int g_task_lane = 0;
static _Thread_local int g_task_depth = 0;
static _Thread_local int g_task_scratch = 0;

static int env_int(const char *name, int default_value) {
  const char *v = getenv(name);
  if (v == NULL || *v == '\0') return default_value;
  return atoi(v);
}

static int env_flag(const char *name) { return env_int(name, 0); }

static uint64_t now_ns(void) {
#if defined(CLOCK_MONOTONIC)
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
  }
#endif
  return 0;
}

uint64_t avm_thread_clock_ns(void) { return now_ns(); }

// Recent sampled per-thread hook duration; used as a lane-speed hint when the
// platform does not expose heterogeneous core classes (R8).
uint32_t avm_thread_measured_speed_ns(void) {
  return __atomic_load_n(&t_lane_speed_ema, __ATOMIC_RELAXED);
}

//------------------------------------------------------------------------------
// Address-based wait/wake primitives (R5). 32-bit naturally aligned words only.

static int g_wait_backend_env_checked = 0;
static int g_wait_backend_forced_fallback = 0;

static void init_wait_backend_env(void) {
  if (g_wait_backend_env_checked) return;
  g_wait_backend_env_checked = 1;
  g_wait_backend_forced_fallback =
      env_flag("AV2_THREAD_NO_ADDR_WAIT") ||
      env_flag("AV2_THREAD_WAIT_FALLBACK") ||
      env_flag("AV2_THREAD_ADDR_WAIT_FALLBACK");
}

#if defined(_WIN32)
typedef BOOL(WINAPI *WaitOnAddressFn)(volatile VOID *, PVOID, SIZE_T, DWORD);
typedef VOID(WINAPI *WakeByAddressSingleFn)(PVOID);
typedef VOID(WINAPI *WakeByAddressAllFn)(PVOID);
static WaitOnAddressFn g_wait_on_address_fn = NULL;
static WakeByAddressSingleFn g_wake_single_fn = NULL;
static WakeByAddressAllFn g_wake_all_fn = NULL;
static int g_win_wait_once = 0;
static void init_win_wait_fns(void) {
  if (g_win_wait_once) return;
  g_win_wait_once = 1;
  HMODULE k32 = GetModuleHandleA("kernel32.dll");
  if (k32 != NULL) {
    g_wait_on_address_fn =
        (WaitOnAddressFn)GetProcAddress(k32, "WaitOnAddress");
    g_wake_single_fn =
        (WakeByAddressSingleFn)GetProcAddress(k32, "WakeByAddressSingle");
    g_wake_all_fn =
        (WakeByAddressAllFn)GetProcAddress(k32, "WakeByAddressAll");
  }
}
#endif

static int platform_wait32_available(void) {
  init_wait_backend_env();
  if (g_wait_backend_forced_fallback) return 0;
#if defined(AVM_THREAD_HAS_OS_SYNC_WAIT)
  if (__builtin_available(macOS 14.4, *)) return 1;
  return 0;
#elif defined(__linux__)
  return 1;
#elif defined(_WIN32)
  init_win_wait_fns();
  return g_wait_on_address_fn != NULL && g_wake_single_fn != NULL &&
         g_wake_all_fn != NULL;
#else
  return 0;
#endif
}

int avm_event_wait32_supported(void) {
#if CONFIG_MULTITHREAD
  return platform_wait32_available();
#else
  return 0;
#endif
}

// Compare-and-park on a 32-bit word. Returns 1 if the wait completed or the
// word changed, 0 if the platform backend failed and the caller must latch a
// fallback. Interruptions are retried internally.
static int event_wait32(uint32_t *addr, uint32_t expected) {
#if CONFIG_MULTITHREAD
#if defined(AVM_THREAD_HAS_OS_SYNC_WAIT)
  if (__builtin_available(macOS 14.4, *)) {
    for (;;) {
      if (__atomic_load_n(addr, __ATOMIC_ACQUIRE) != expected) return 1;
      if (os_sync_wait_on_address((void *)addr, (uint64_t)expected,
                                  sizeof(*addr),
                                  OS_SYNC_WAIT_ON_ADDRESS_NONE) == 0) {
        continue;
      }
      if (errno == EINTR || errno == EAGAIN) continue;
      if (errno == EINVAL || errno == ENOSYS) return 0;
      // Treat other kernel errors conservatively as a wake and let the caller
      // recheck its predicate.
      return 1;
    }
  }
  return 0;
#elif defined(__linux__)
  for (;;) {
    if (__atomic_load_n(addr, __ATOMIC_ACQUIRE) != expected) return 1;
    long r = syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAIT_PRIVATE, expected,
                     NULL, NULL, 0);
    if (r == 0) continue;
    if (errno == EINTR || errno == EAGAIN) continue;
    if (errno == EINVAL || errno == ENOSYS) return 0;
    return 1;
  }
#elif defined(_WIN32)
  init_win_wait_fns();
  if (g_wait_on_address_fn == NULL) return 0;
  for (;;) {
    if (__atomic_load_n(addr, __ATOMIC_ACQUIRE) != expected) return 1;
    uint32_t cmp = expected;
    g_wait_on_address_fn((volatile VOID *)addr, &cmp, sizeof(*addr), INFINITE);
    return 1;
  }
#else
  (void)addr;
  (void)expected;
  return 0;
#endif
#else
  (void)addr;
  (void)expected;
  return 0;
#endif
}

static void event_wake32(uint32_t *addr, int all) {
#if CONFIG_MULTITHREAD
#if defined(AVM_THREAD_HAS_OS_SYNC_WAIT)
  if (__builtin_available(macOS 14.4, *)) {
    if (all) {
      (void)os_sync_wake_by_address_all(addr, sizeof(*addr),
                                        OS_SYNC_WAKE_BY_ADDRESS_NONE);
    } else {
      (void)os_sync_wake_by_address_any(addr, sizeof(*addr),
                                        OS_SYNC_WAKE_BY_ADDRESS_NONE);
    }
  }
#elif defined(__linux__)
  (void)syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAKE_PRIVATE,
                all ? INT_MAX : 1, NULL, NULL, 0);
#elif defined(_WIN32)
  init_win_wait_fns();
  if (g_wake_single_fn != NULL) {
    if (all && g_wake_all_fn != NULL)
      g_wake_all_fn((PVOID)addr);
    else
      g_wake_single_fn((PVOID)addr);
  }
#else
  (void)addr;
  (void)all;
#endif
#else
  (void)addr;
  (void)all;
#endif
}

//------------------------------------------------------------------------------
// Measurement, histograms and sampled event rings (R10).

#define AVM_STATS_ALIGN 64
typedef struct {
  _Alignas(AVM_STATS_ALIGN) uint64_t launches;
  _Alignas(AVM_STATS_ALIGN) uint64_t executions;
  _Alignas(AVM_STATS_ALIGN) uint64_t sync_calls;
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
} ThreadStatsInternal;

static ThreadStatsInternal g_stats;

static void stats_add(uint64_t *field, uint64_t v) {
  __atomic_fetch_add(field, v, __ATOMIC_RELAXED);
}

static void stats_max(uint64_t *field, uint64_t v) {
  uint64_t old = __atomic_load_n(field, __ATOMIC_RELAXED);
  while (old < v) {
    if (__atomic_compare_exchange_n(field, &old, v, 1, __ATOMIC_RELAXED,
                                    __ATOMIC_RELAXED)) {
      break;
    }
  }
}

static int latency_bucket(uint64_t ns) {
  int b = 0;
  while (b < 15 && ns > (1ull << (b + 4))) ++b;
  return b;
}

static void stats_hist_add(int stage, uint64_t ns) {
  if (stage < 0) stage = 0;
  if (stage > 7) stage = 7;
  stats_add(&g_stats.stage_hist[stage][latency_bucket(ns)], 1);
}

void avm_thread_stats_reset(void) {
  memset(&g_stats, 0, sizeof(g_stats));
}

void avm_thread_stats_get(AVxThreadStats *stats) {
  if (stats == NULL) return;
  stats->launches = __atomic_load_n(&g_stats.launches, __ATOMIC_RELAXED);
  stats->executions = __atomic_load_n(&g_stats.executions, __ATOMIC_RELAXED);
  stats->sync_calls = __atomic_load_n(&g_stats.sync_calls, __ATOMIC_RELAXED);
  stats->sync_blocked =
      __atomic_load_n(&g_stats.sync_blocked, __ATOMIC_RELAXED);
  stats->sync_wake_ns_sum =
      __atomic_load_n(&g_stats.sync_wake_ns_sum, __ATOMIC_RELAXED);
  stats->sync_wake_ns_max =
      __atomic_load_n(&g_stats.sync_wake_ns_max, __ATOMIC_RELAXED);
  stats->batch_dispatches =
      __atomic_load_n(&g_stats.batch_dispatches, __ATOMIC_RELAXED);
  stats->batch_lanes = __atomic_load_n(&g_stats.batch_lanes, __ATOMIC_RELAXED);
  stats->lease_acquires =
      __atomic_load_n(&g_stats.lease_acquires, __ATOMIC_RELAXED);
  stats->lease_fallbacks =
      __atomic_load_n(&g_stats.lease_fallbacks, __ATOMIC_RELAXED);
  stats->spin_attempts =
      __atomic_load_n(&g_stats.spin_attempts, __ATOMIC_RELAXED);
  stats->spin_successes =
      __atomic_load_n(&g_stats.spin_successes, __ATOMIC_RELAXED);
  stats->row_waits = __atomic_load_n(&g_stats.row_waits, __ATOMIC_RELAXED);
  stats->row_wait_ns_sum =
      __atomic_load_n(&g_stats.row_wait_ns_sum, __ATOMIC_RELAXED);
  stats->row_wait_ns_max =
      __atomic_load_n(&g_stats.row_wait_ns_max, __ATOMIC_RELAXED);
  stats->task_runs = __atomic_load_n(&g_stats.task_runs, __ATOMIC_RELAXED);
  stats->task_steals = __atomic_load_n(&g_stats.task_steals, __ATOMIC_RELAXED);
  for (int s = 0; s < 8; ++s) {
    for (int b = 0; b < 16; ++b) {
      stats->stage_hist[s][b] =
          __atomic_load_n(&g_stats.stage_hist[s][b], __ATOMIC_RELAXED);
    }
  }
}

#define AVM_TRACE_RING_SIZE 256
#define AVM_TRACE_MAX_THREADS 128
#define AVM_TRACE_EVENT_ENQUEUE 1
#define AVM_TRACE_EVENT_START 2
#define AVM_TRACE_EVENT_COMPLETE 3
#define AVM_TRACE_EVENT_WAIT_BEGIN 4
#define AVM_TRACE_EVENT_WAIT_END 5
#define AVM_TRACE_EVENT_BATCH 6
#define AVM_TRACE_EVENT_SPIN 7
#define AVM_TRACE_EVENT_STEAL 8

typedef struct AVxTraceEvent {
  uint64_t ts;
  uint64_t arg;
  uint32_t tid;
  uint16_t type;
  uint8_t stage;
  uint8_t pad;
  uint32_t frame;
  uint32_t seq;
} AVxTraceEvent;

typedef struct AVxTraceRing {
  _Alignas(64) uint32_t in_use;
  uint32_t index;
  uint32_t write;
  uint32_t tid;
  AVxTraceEvent events[AVM_TRACE_RING_SIZE];
} AVxTraceRing;

static AVxTraceRing g_trace_rings[AVM_TRACE_MAX_THREADS];
static _Thread_local AVxTraceRing *t_trace_ring = NULL;
static _Thread_local uint32_t t_trace_sample_counter = 0;
static _Thread_local int t_trace_stage = 0;
static _Thread_local uint64_t t_trace_frame = 0;
static int g_trace_enabled = 0;
static uint32_t g_trace_sample_stride = 1;
static int g_trace_env_once = 0;

static void trace_init_env(void) {
  if (g_trace_env_once) return;
  g_trace_env_once = 1;
  const char *s = getenv("AV2_THREAD_TRACE_SAMPLE");
  if (s != NULL && atoi(s) > 0) g_trace_sample_stride = (uint32_t)atoi(s);
  if (env_flag("AV2_THREAD_TRACE") || getenv("AV2_THREAD_TRACE_FILE") != NULL)
    g_trace_enabled = 1;
}

void avm_thread_trace_enable(int enable) {
  trace_init_env();
  __atomic_store_n(&g_trace_enabled, enable != 0, __ATOMIC_RELEASE);
}

int avm_thread_trace_enabled(void) {
  trace_init_env();
  return __atomic_load_n(&g_trace_enabled, __ATOMIC_ACQUIRE) != 0;
}

void avm_thread_trace_set_context(int stage, uint64_t frame) {
  t_trace_stage = stage;
  t_trace_frame = frame;
}

void avm_thread_trace_event(int type, uint64_t arg) {
  if (!avm_thread_trace_enabled()) return;
  if (g_trace_sample_stride > 1) {
    if (++t_trace_sample_counter >= g_trace_sample_stride) {
      t_trace_sample_counter = 0;
    } else if (type != AVM_TRACE_EVENT_COMPLETE) {
      return;
    }
  }
  AVxTraceRing *ring = t_trace_ring;
  if (ring == NULL) {
    for (int i = 0; i < AVM_TRACE_MAX_THREADS; ++i) {
      if (__atomic_compare_exchange_n(&g_trace_rings[i].in_use, &(uint32_t){ 0 },
                                      (uint32_t)1, 1, __ATOMIC_ACQ_REL,
                                      __ATOMIC_RELAXED)) {
        ring = &g_trace_rings[i];
        ring->index = (uint32_t)i;
#if defined(_WIN32)
        ring->tid = (uint32_t)GetCurrentThreadId();
#else
        ring->tid = (uint32_t)((uintptr_t)pthread_self() >> 4);
#endif
        t_trace_ring = ring;
        break;
      }
    }
    if (ring == NULL) return;
  }
  const uint32_t w = __atomic_load_n(&ring->write, __ATOMIC_RELAXED);
  AVxTraceEvent *ev = &ring->events[w & (AVM_TRACE_RING_SIZE - 1)];
  ev->ts = now_ns();
  ev->arg = arg;
  ev->tid = ring->tid;
  ev->type = (uint16_t)type;
  ev->stage = (uint8_t)t_trace_stage;
  ev->pad = 0;
  ev->frame = (uint32_t)t_trace_frame;
  ev->seq = w;
  __atomic_store_n(&ring->write, w + 1, __ATOMIC_RELEASE);
}

void avm_thread_trace_report(const char *path) {
  FILE *f = stderr;
  int close_f = 0;
  if (path != NULL && *path != '\0') {
    f = fopen(path, "w");
    if (f == NULL) return;
    close_f = 1;
  }
  if (f == NULL) return;
  AVxThreadStats st;
  avm_thread_stats_get(&st);
  fprintf(f,
          "# avm thread stats launches=%llu executions=%llu sync=%llu "
          "blocked=%llu wake_ns_sum=%llu wake_ns_max=%llu batches=%llu "
          "batch_lanes=%llu leases=%llu lease_fallbacks=%llu spins=%llu "
          "spin_success=%llu row_waits=%llu row_wait_ns_sum=%llu "
          "row_wait_ns_max=%llu tasks=%llu steals=%llu\n",
          (unsigned long long)st.launches, (unsigned long long)st.executions,
          (unsigned long long)st.sync_calls,
          (unsigned long long)st.sync_blocked,
          (unsigned long long)st.sync_wake_ns_sum,
          (unsigned long long)st.sync_wake_ns_max,
          (unsigned long long)st.batch_dispatches,
          (unsigned long long)st.batch_lanes,
          (unsigned long long)st.lease_acquires,
          (unsigned long long)st.lease_fallbacks,
          (unsigned long long)st.spin_attempts,
          (unsigned long long)st.spin_successes,
          (unsigned long long)st.row_waits,
          (unsigned long long)st.row_wait_ns_sum,
          (unsigned long long)st.row_wait_ns_max,
          (unsigned long long)st.task_runs,
          (unsigned long long)st.task_steals);
  fprintf(f, "tid,seq,type,stage,frame,ts,arg\n");
  for (int i = 0; i < AVM_TRACE_MAX_THREADS; ++i) {
    AVxTraceRing *ring = &g_trace_rings[i];
    if (!__atomic_load_n(&ring->in_use, __ATOMIC_ACQUIRE)) continue;
    uint32_t w = __atomic_load_n(&ring->write, __ATOMIC_ACQUIRE);
    uint32_t start = w > AVM_TRACE_RING_SIZE ? w - AVM_TRACE_RING_SIZE : 0;
    for (uint32_t k = start; k < w; ++k) {
      AVxTraceEvent *ev = &ring->events[k & (AVM_TRACE_RING_SIZE - 1)];
      fprintf(f, "%u,%u,%u,%u,%u,%llu,%llu\n", (unsigned)ev->tid,
              (unsigned)ev->seq, (unsigned)ev->type, (unsigned)ev->stage,
              (unsigned)ev->frame, (unsigned long long)ev->ts,
              (unsigned long long)ev->arg);
    }
  }
  if (close_f) fclose(f);
}

void avm_thread_trace_flush_env(void) {
  const char *path = getenv("AV2_THREAD_TRACE_FILE");
  if (path != NULL && *path != '\0') avm_thread_trace_report(path);
}

//------------------------------------------------------------------------------
// Topology discovery and shared worker budget (R7).


#define AVM_MAX_NUMA_NODES 16
static AVxTopologyInfo g_topology;
static uint64_t g_topology_allowed_mask = 0;
static uint64_t g_topology_perf_mask = 0;
static uint64_t g_topology_eff_mask = 0;
static uint64_t g_topology_numa_masks[AVM_MAX_NUMA_NODES];
static int g_topology_initialized = 0;
static int g_topology_refresh_count = 0;
static int g_thread_budget = 0;
static int g_live_workers = 0;

static void topology_init_locked(void);

#if defined(__linux__)
static int read_int_file(const char *path) {
  FILE *f = fopen(path, "r");
  if (f == NULL) return -1;
  long v = -1;
  if (fscanf(f, "%ld", &v) != 1) v = -1;
  fclose(f);
  return (int)v;
}

static int parse_cpu_list(const char *s, uint64_t *mask) {
  int added = 0;
  if (s == NULL) return 0;
  while (*s) {
    while (*s == ' ' || *s == '\n' || *s == ',') ++s;
    if (*s == '\0') break;
    char *end = NULL;
    long a = strtol(s, &end, 10);
    if (end == s) break;
    s = end;
    long b = a;
    if (*s == '-') {
      ++s;
      b = strtol(s, &end, 10);
      if (end == s) break;
      s = end;
    }
    for (long c = a; c <= b && c < 64; ++c) {
      if (c >= 0) {
        *mask |= (1ull << c);
        ++added;
      }
    }
    if (*s == ',') ++s;
  }
  return added;
}

static int detect_linux_numa(uint64_t allowed_mask) {
  int nodes = 0;
  memset(g_topology_numa_masks, 0, sizeof(g_topology_numa_masks));
  for (int n = 0; n < AVM_MAX_NUMA_NODES; ++n) {
    char path[256];
    snprintf(path, sizeof(path),
             "/sys/devices/system/node/node%d/cpulist", n);
    FILE *f = fopen(path, "r");
    if (f == NULL) continue;
    char line[1024];
    uint64_t m = 0;
    if (fgets(line, sizeof(line), f) != NULL) {
      parse_cpu_list(line, &m);
    }
    fclose(f);
    m &= allowed_mask;
    if (m != 0) {
      g_topology_numa_masks[nodes] = m;
      ++nodes;
    }
  }
  return nodes > 0 ? nodes : 1;
}
#endif

static void topology_compute(AVxTopologyInfo *t) {
  memset(t, 0, sizeof(*t));
  uint64_t allowed_mask = 0;
  uint64_t perf_mask = 0;
  uint64_t eff_mask = 0;
  int perf_cores = 0, eff_cores = 0, physical = 0;
  int numa_nodes = 1;
#if defined(__APPLE__)
  int logical = 0, hw_physical = 0, perf = 0, eff = 0;
  size_t sz = sizeof(int);
  if (sysctlbyname("hw.logicalcpu", &logical, &sz, NULL, 0) != 0) logical = 0;
  sz = sizeof(int);
  if (sysctlbyname("hw.physicalcpu", &hw_physical, &sz, NULL, 0) != 0)
    hw_physical = 0;
  sz = sizeof(int);
  if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &sz, NULL, 0) != 0)
    perf = 0;
  sz = sizeof(int);
  if (sysctlbyname("hw.perflevel1.physicalcpu", &eff, &sz, NULL, 0) != 0)
    eff = 0;
  if (logical <= 0) {
    const long n = sysconf(_SC_NPROCESSORS_ONLN);
    logical = n > 0 ? (int)n : 1;
  }
  if (hw_physical <= 0) hw_physical = perf + eff > 0 ? perf + eff : logical;
  if (perf <= 0) {
    perf = hw_physical;
    eff = 0;
  }
  t->logical_cpus = logical;
  physical = hw_physical;
  perf_cores = perf < physical ? perf : physical;
  eff_cores = physical - perf_cores;
  // Apple processors in this process's visible set.
  if (logical > 0 && logical < 64) allowed_mask = (logical == 64)
                                                      ? ~0ull
                                                      : ((1ull << logical) - 1);
  numa_nodes = 1;
#elif defined(__linux__)
  {
    cpu_set_t set;
    CPU_ZERO(&set);
    int have_affinity = sched_getaffinity(0, sizeof(set), &set) == 0;
    int allowed_count = 0;
    if (have_affinity) {
      for (int c = 0; c < 64 && c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &set)) {
          allowed_mask |= (1ull << c);
          ++allowed_count;
        }
      }
    }
    if (allowed_count <= 0) {
      const long n = sysconf(_SC_NPROCESSORS_ONLN);
      allowed_count = n > 0 ? (int)n : 1;
      if (allowed_count > 64) allowed_count = 64;
      allowed_mask = allowed_count == 64 ? ~0ull
                                         : ((1ull << allowed_count) - 1);
    }
    int max_capacity = 0;
    int cap_per_cpu[64];
    for (int c = 0; c < 64; ++c) cap_per_cpu[c] = 0;
    for (int c = 0; c < 64; ++c) {
      if (!((allowed_mask >> c) & 1)) continue;
      char path[256];
      snprintf(path, sizeof(path),
               "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
      int cap = read_int_file(path);
      if (cap > 0) {
        cap_per_cpu[c] = cap;
        if (cap > max_capacity) max_capacity = cap;
      }
    }
    int core_seen[256];
    memset(core_seen, 0, sizeof(core_seen));
    int pc = 0, ec = 0;
    for (int c = 0; c < 64; ++c) {
      if (!((allowed_mask >> c) & 1)) continue;
      char path[256];
      int core_id = 0, pkg_id = 0;
      snprintf(path, sizeof(path),
               "/sys/devices/system/cpu/cpu%d/topology/core_id", c);
      core_id = read_int_file(path);
      if (core_id < 0) core_id = c;
      snprintf(path, sizeof(path),
               "/sys/devices/system/cpu/cpu%d/topology/physical_package_id",
               c);
      pkg_id = read_int_file(path);
      if (pkg_id < 0) pkg_id = 0;
      int key = ((pkg_id & 0xff) << 8) ^ (core_id & 0xff);
      if (!core_seen[key & 255]) {
        core_seen[key & 255] = 1;
        int is_perf = (max_capacity <= 0 || cap_per_cpu[c] >= max_capacity);
        if (is_perf) {
          ++pc;
          if (c < 64) perf_mask |= (1ull << c);
        } else {
          ++ec;
          if (c < 64) eff_mask |= (1ull << c);
        }
      }
    }
    physical = pc + ec;
    if (physical <= 0) physical = allowed_count;
    perf_cores = pc > 0 ? pc : physical;
    eff_cores = ec;
    int quota = 0;
    {
      FILE *f = fopen("/sys/fs/cgroup/cpu.max", "r");
      if (f != NULL) {
        char quota_str[64];
        long period = 0;
        if (fscanf(f, "%63s %ld", quota_str, &period) == 2 && period > 0 &&
            strcmp(quota_str, "max") != 0) {
          long quota = atol(quota_str);
          if (quota > 0) quota = quota / period;
          if (quota == 0) quota = 1;
          quota = quota * 1;
          t->quota_cpus = (int)quota;
        }
        fclose(f);
      } else {
        int quota_us =
            read_int_file("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
        int period_us =
            read_int_file("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
        if (quota_us > 0 && period_us > 0) {
          int q = quota_us / period_us;
          if (q < 1) q = 1;
          t->quota_cpus = q;
        }
      }
      if (t->quota_cpus > allowed_count) t->quota_cpus = allowed_count;
    }
    t->logical_cpus = allowed_count;
    numa_nodes = detect_linux_numa(allowed_mask);
  }
#elif defined(_WIN32)
  {
    int logical = (int)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (logical <= 0) {
      SYSTEM_INFO info;
      GetSystemInfo(&info);
      logical = (int)info.dwNumberOfProcessors;
    }
    if (logical <= 0) logical = 1;
    t->logical_cpus = logical;
    physical = logical;
    perf_cores = physical;
    eff_cores = 0;
    DWORD nodes = 1;
    if (GetNumaHighestNodeNumber(&nodes) && nodes >= 1) numa_nodes = (int)nodes;
    if (numa_nodes < 1) numa_nodes = 1;
    if (numa_nodes > AVM_MAX_NUMA_NODES) numa_nodes = AVM_MAX_NUMA_NODES;
  }
#else
  {
    const long n = sysconf(_SC_NPROCESSORS_ONLN);
    int logical = n > 0 ? (int)n : 1;
    t->logical_cpus = logical;
    physical = logical;
    perf_cores = physical;
    eff_cores = 0;
    numa_nodes = 1;
  }
#endif
#if defined(__APPLE__) || defined(__linux__) || defined(_WIN32)
  if (t->logical_cpus <= 0) t->logical_cpus = 1;
  t->physical_cores = physical > 0 ? physical : t->logical_cpus;
  if (t->physical_cores > t->logical_cpus)
    t->physical_cores = t->logical_cpus;
  t->performance_cores = perf_cores > 0 ? perf_cores : t->physical_cores;
  if (t->performance_cores > t->physical_cores)
    t->performance_cores = t->physical_cores;
  t->efficiency_cores = eff_cores >= 0 ? eff_cores : 0;
  if (t->performance_cores + t->efficiency_cores > t->physical_cores)
    t->efficiency_cores = t->physical_cores - t->performance_cores;
  int eff_cpus = t->quota_cpus > 0 ? (t->quota_cpus < t->logical_cpus
                                            ? t->quota_cpus
                                            : t->logical_cpus)
                                   : t->logical_cpus;
  t->effective_cpus = eff_cpus > 0 ? eff_cpus : 1;
  t->numa_nodes = numa_nodes > 0 ? numa_nodes : 1;
  if (t->numa_nodes > AVM_MAX_NUMA_NODES) t->numa_nodes = AVM_MAX_NUMA_NODES;
  t->smt_enabled = t->logical_cpus > t->physical_cores ? 1 : 0;
  t->affinity_generation = g_topology_refresh_count;
  g_topology_allowed_mask = allowed_mask;
  g_topology_perf_mask = perf_mask;
  g_topology_eff_mask = eff_mask;
  if (t->numa_nodes == 1 && allowed_mask != 0) {
    g_topology_numa_masks[0] = allowed_mask;
  }
#else
  t->physical_cores = t->logical_cpus;
  t->performance_cores = t->physical_cores;
  t->efficiency_cores = 0;
  t->effective_cpus = t->logical_cpus;
  t->numa_nodes = 1;
  t->smt_enabled = 0;
#endif
}

static void topology_init_locked(void) {
  if (g_topology_initialized) return;
  g_topology_refresh_count++;
  topology_compute(&g_topology);
  __atomic_store_n(&g_topology_initialized, 1, __ATOMIC_RELEASE);
}

static unsigned int g_topology_lock = 0;
static void topology_lock(void) {
  while (__atomic_exchange_n(&g_topology_lock, 1u, __ATOMIC_ACQUIRE) != 0) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
  }
}

static void topology_unlock(void) {
  __atomic_store_n(&g_topology_lock, 0u, __ATOMIC_RELEASE);
}

const AVxTopologyInfo *avm_thread_topology(void) {
  if (__atomic_load_n(&g_topology_initialized, __ATOMIC_ACQUIRE))
    return &g_topology;
  topology_lock();
  topology_init_locked();
  __atomic_store_n(&g_topology_initialized, 1, __ATOMIC_RELEASE);
  topology_unlock();
  return &g_topology;
}

void avm_refresh_cpu_topology(void) {
  topology_lock();
  g_topology_refresh_count++;
  topology_compute(&g_topology);
  __atomic_store_n(&g_topology_initialized, 1, __ATOMIC_RELEASE);
  topology_unlock();
}

int avm_num_physical_cores(void) {
  return avm_thread_topology()->physical_cores;
}

int avm_num_performance_cores(void) {
  return avm_thread_topology()->performance_cores;
}

static int g_thread_budget_env_loaded = 0;
void avm_set_thread_budget(int max_workers) {
  if (max_workers < 0) max_workers = 0;
  if (max_workers > MAX_NUM_THREADS) max_workers = MAX_NUM_THREADS;
  g_thread_budget_env_loaded = 1;
  __atomic_store_n(&g_thread_budget, max_workers, __ATOMIC_RELEASE);
}

int avm_get_thread_budget(void) {
  if (!__atomic_load_n(&g_thread_budget_env_loaded, __ATOMIC_ACQUIRE)) {
    int loaded = 0;
    if (__atomic_compare_exchange_n(&g_thread_budget_env_loaded, &loaded, 1, 1,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      const char *b = getenv("AV2_THREAD_BUDGET");
      if (b != NULL && atoi(b) > 0) {
        int v = atoi(b);
        if (v > MAX_NUM_THREADS) v = MAX_NUM_THREADS;
        __atomic_store_n(&g_thread_budget, v, __ATOMIC_RELEASE);
      }
    }
  }
  return __atomic_load_n(&g_thread_budget, __ATOMIC_ACQUIRE);
}

int avm_auto_worker_count(int compute_heavy) {
  avm_refresh_cpu_topology();
  const AVxTopologyInfo *t = &g_topology;
  const int budget = avm_get_thread_budget();
  const int eff = t->effective_cpus > 0 ? t->effective_cpus : 1;
  int n;
  if (compute_heavy) {
    int phys = t->physical_cores > 0 ? t->physical_cores : eff;
    if (phys > eff) phys = eff;
    const char *smt = getenv("AV2_THREAD_SMT");
    if (smt != NULL && atoi(smt) > 0 && eff > phys) {
      n = eff;
    } else {
      n = phys;
    }
    if (n > 2) --n;  // leave one core for the operating system / controller
  } else {
    n = eff > 2 ? eff - 1 : eff;
  }
  if (budget > 0 && n > budget) n = budget;
  if (n < 1) n = 1;
  if (n > MAX_NUM_THREADS) n = MAX_NUM_THREADS;
  return n;
}

int avm_thread_num_numa_nodes(void) { return avm_thread_topology()->numa_nodes; }

int avm_thread_current_node(void) {
#if defined(__linux__)
  int cpu = sched_getcpu();
  if (cpu >= 0) {
    for (int n = 0; n < g_topology.numa_nodes; ++n) {
      if ((g_topology_numa_masks[n] >> cpu) & 1) return n;
    }
  }
#endif
  return 0;
}

//------------------------------------------------------------------------------
// Adaptive spin helpers (R6).

typedef struct {
  uint64_t interval_ema_ns;
  int budget;
  int stage;
} SpinState;
static _Thread_local SpinState t_spin_state = { 0, 24, 0 };

void avm_thread_cpu_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
#endif
}

int avm_thread_spin_allowed(void) {
  if (env_int("AV2_THREAD_SPIN", 1) == 0) return 0;
  const AVxTopologyInfo *t = avm_thread_topology();
  const int eff = t->effective_cpus > 0 ? t->effective_cpus : 1;
  const int active = __atomic_load_n(&g_live_workers, __ATOMIC_RELAXED);
  const int budget = avm_get_thread_budget();
  int limit = eff;
  if (budget > 0 && limit > budget) limit = budget;
  // Have a slack logical context so spinning does not steal the producer's
  // only place on a saturated or over-subscribed host.
  if (active + 1 >= limit) return 0;
#if !defined(_WIN32)
  {
    static _Thread_local unsigned int load_sample = 0;
    static int g_load_high = 0;
    if ((++load_sample & 255u) == 0) {
      double loadavg[1];
      int high = 0;
      if (getloadavg(loadavg, 1) == 1 && loadavg[0] > (double)limit * 1.5)
        high = 1;
      __atomic_store_n(&g_load_high, high, __ATOMIC_RELAXED);
    }
    if (__atomic_load_n(&g_load_high, __ATOMIC_RELAXED)) return 0;
  }
#endif
#if defined(__APPLE__)
  qos_class_t cls;
  int relqos = 0;
  if (pthread_get_qos_class_np(pthread_self(), &cls, &relqos) == 0) {
    if (cls == QOS_CLASS_BACKGROUND || cls == QOS_CLASS_UTILITY) return 0;
  }
  int thermal = env_int("AV2_THREAD_THERMAL_LEVEL", 0);
  if (thermal >= 2) return 0;
#endif
  return 1;
}

int avm_thread_spin_budget(void) {
  if (!avm_thread_spin_allowed()) return 0;
  SpinState *s = &t_spin_state;
  // Only spin when recent delivery intervals predict a near completion.
  if (s->interval_ema_ns != 0 && s->interval_ema_ns > 30000) return 0;
  return s->budget;
}

void avm_thread_spin_note(int stage, uint64_t wait_ns, int spun) {
  SpinState *s = &t_spin_state;
  if (spun) stats_add(&g_stats.spin_attempts, 1);
  if (spun && wait_ns <= 20000) {
    stats_add(&g_stats.spin_successes, 1);
  }
  if (stage == 1 && !spun) {
    stats_add(&g_stats.row_waits, 1);
    stats_add(&g_stats.row_wait_ns_sum, wait_ns);
    stats_max(&g_stats.row_wait_ns_max, wait_ns);
  }
  if (s->stage != stage) {
    s->stage = stage;
    s->interval_ema_ns = 0;
    s->budget = 24;
  }
  if (wait_ns > 0) {
    if (s->interval_ema_ns == 0)
      s->interval_ema_ns = wait_ns;
    else
      s->interval_ema_ns = (s->interval_ema_ns * 7 + wait_ns) / 8;
  }
  if (spun && wait_ns <= 5000) {
    if (s->budget < 256) s->budget += 8;
  } else if (!spun || wait_ns > 30000) {
    if (s->budget > 0) s->budget /= 2;
  }
  if (s->interval_ema_ns > 30000) s->budget = 0;
  stats_hist_add(stage, wait_ns);
}


//------------------------------------------------------------------------------
// Process-wide LFMT lease accounting (R2).

static int g_lfmt_active_leases = 0;
static _Thread_local int t_lfmt_team_active = 0;
static _Thread_local int t_lfmt_team_granted = 0;
static _Thread_local int t_lfmt_team_unclaimed = 0;
static _Thread_local int t_lfmt_private = 0;

static int lfmt_auto_aux_capacity(void) {
  const AVxTopologyInfo *t = avm_thread_topology();
  int cores = t->effective_cpus > 0 ? t->effective_cpus : avm_num_cores();
  const int budget = avm_get_thread_budget();
  int max_threads = cores - 1;
  if (budget > 0 && max_threads > budget - 1) max_threads = budget - 1;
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
      stats_add(&g_stats.lease_acquires, 1);
      return 1;
    }
  }
}

static void lfmt_release_lease(void) {
  __atomic_sub_fetch(&g_lfmt_active_leases, 1, __ATOMIC_RELEASE);
}

int avm_worker_lfmt_reserve_team(int requested_aux) {
#if CONFIG_MULTITHREAD
  if (requested_aux <= 0) return 0;
  const int cap = lfmt_auto_aux_capacity();
  if (cap <= 0) return 0;
  int cur = __atomic_load_n(&g_lfmt_active_leases, __ATOMIC_RELAXED);
  for (;;) {
    int avail = cap - cur;
    int grant = requested_aux < avail ? requested_aux : avail;
    if (grant <= 0) return 0;
    if (__atomic_compare_exchange_n(&g_lfmt_active_leases, &cur, cur + grant,
                                    1, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
      stats_add(&g_stats.lease_acquires, (uint64_t)grant);
      return grant;
    }
  }
#else
  (void)requested_aux;
  return 0;
#endif
}

void avm_worker_lfmt_release_team(int count) {
#if CONFIG_MULTITHREAD
  if (count > 0) {
    assert(count <= __atomic_load_n(&g_lfmt_active_leases, __ATOMIC_RELAXED));
    __atomic_sub_fetch(&g_lfmt_active_leases, count, __ATOMIC_RELEASE);
  }
#else
  (void)count;
#endif
}

void avm_worker_lfmt_set_private(int enable) {
  t_lfmt_private = enable != 0;
}

int avm_worker_lfmt_private_active(void) { return t_lfmt_private; }

void avm_worker_lfmt_team_begin(int requested_aux) {
  if (t_lfmt_team_active) avm_worker_lfmt_team_end();
  if (requested_aux <= 0) {
    t_lfmt_team_active = 1;
    t_lfmt_team_granted = 0;
    t_lfmt_team_unclaimed = 0;
    return;
  }
  if (t_lfmt_private) {
    t_lfmt_team_active = 1;
    t_lfmt_team_granted = requested_aux;
    t_lfmt_team_unclaimed = 0;
    return;
  }
  int g = avm_worker_lfmt_reserve_team(requested_aux);
  t_lfmt_team_active = 1;
  t_lfmt_team_granted = g;
  t_lfmt_team_unclaimed = g;
}

int avm_worker_lfmt_team_granted(void) {
  return t_lfmt_team_active ? t_lfmt_team_granted : 0;
}

int avm_worker_lfmt_team_width(void) {
  if (!t_lfmt_team_active) return 1;
  return 1 + t_lfmt_team_granted;
}

int avm_worker_lfmt_team_active(void) { return t_lfmt_team_active; }

void avm_worker_lfmt_team_end(void) {
  if (!t_lfmt_team_active) return;
  if (t_lfmt_private) {
    t_lfmt_team_unclaimed = 0;
    t_lfmt_team_granted = 0;
    t_lfmt_team_active = 0;
    return;
  }
  if (t_lfmt_team_unclaimed > 0)
    avm_worker_lfmt_release_team(t_lfmt_team_unclaimed);
  t_lfmt_team_unclaimed = 0;
  t_lfmt_team_granted = 0;
  t_lfmt_team_active = 0;
}

//------------------------------------------------------------------------------
// Worker runtime.

#if CONFIG_MULTITHREAD

struct AVxWorkerImpl {
  pthread_mutex_t mutex_;
  pthread_cond_t condition_;
  pthread_t thread_;
  int sync_waiters;
  unsigned int submitted_gen;
  unsigned int active_gen;
  // Completion event cache line.
  _Alignas(64) unsigned int completed_gen;
  unsigned int done_waiters;
  _Alignas(64) unsigned int cmd_seq;
  int use_addr_wait;
  int completion_addr_wait;
  int addr_wait_sim_enosys;
  int sim_cmd_fail_done;
  int sim_done_fail_done;
  int lfmt_auto;
  int lease_active;
  int lfmt_preleased;
  AVxBatchHub *hub;
  int hub_lane;
  unsigned int seen_batch_gen;
  int applied_role;
#if defined(__APPLE__)
  int qos_saved;
  qos_class_t saved_qos;
  int saved_relqos;
#endif
};

struct AVxBatchHub {
  AVxWorker *workers;
  int capacity;
  pthread_mutex_t dispatch_mutex_;
  pthread_mutex_t cond_mutex_;
  pthread_cond_t cond_;
  // Published descriptor cache line.
  _Alignas(64) uint32_t generation;
  // Completion cache line.
  _Alignas(64) uint32_t finished_gen;
  uint32_t pending;
  uint32_t completion_waiters;
  uint32_t cond_waiters;
  int use_addr_wait;
  int shutdown;
  AVxWorkerHook hook;
  const void *data1_base;
  size_t data1_stride;
  const void *data2_base;
  size_t data2_stride;
  uint64_t eligible_mask;
  int num_workers;
  int use_worker_fields;
  int fanout_group;
  uint64_t error_bitmap;
};



//------------------------------------------------------------------------------

static void execute(AVxWorker *const worker);  // Forward declaration.
static void arm_worker_event(AVxWorker *worker);

static int worker_status_load(const AVxWorker *worker) {
  return __atomic_load_n((const int *)&worker->status_, __ATOMIC_ACQUIRE);
}

static void worker_status_store(AVxWorker *worker, int status) {
  __atomic_store_n((int *)&worker->status_, status, __ATOMIC_RELEASE);
}

#if defined(__APPLE__)
static void placement_save_and_apply(AVxWorkerImpl *impl, AVxWorker *worker) {
  const char *env = getenv("AV2_THREAD_PLACEMENT");
  if (env != NULL && atoi(env) == 0) return;
  int want = __atomic_load_n(&worker->role, __ATOMIC_RELAXED);
  if (want == impl->applied_role) return;
  qos_class_t cur;
  int rel = 0;
  if (pthread_get_qos_class_np(pthread_self(), &cur, &rel) != 0) return;
  if (!impl->qos_saved) {
    impl->saved_qos = cur;
    impl->saved_relqos = rel;
    impl->qos_saved = 1;
  }
  qos_class_t target = QOS_CLASS_UNSPECIFIED;
  if (want == AVM_WORKER_ROLE_FOREGROUND)
    target = QOS_CLASS_USER_INITIATED;
  else if (want == AVM_WORKER_ROLE_BACKGROUND)
    target = QOS_CLASS_UTILITY;
  else
    target = impl->saved_qos;
  if (target != QOS_CLASS_UNSPECIFIED)
    (void)pthread_set_qos_class_self_np(target, want == AVM_WORKER_ROLE_DEFAULT
                                                   ? impl->saved_relqos
                                                   : 0);
  impl->applied_role = want;
}
#else
static void placement_save_and_apply(AVxWorkerImpl *impl, AVxWorker *worker) {
  (void)impl;
  (void)worker;
#if defined(__linux__)
  if (env_int("AV2_THREAD_PLACEMENT", 1) == 0) return;
  if (env_flag("AV2_THREAD_AFFINITY") == 0) return;
  if (impl->applied_role == __atomic_load_n(&worker->role, __ATOMIC_RELAXED)) return;
  uint64_t mask = 0;
  if (__atomic_load_n(&worker->role, __ATOMIC_RELAXED) == AVM_WORKER_ROLE_FOREGROUND)
    mask = g_topology_perf_mask;
  else if (__atomic_load_n(&worker->role, __ATOMIC_RELAXED) == AVM_WORKER_ROLE_BACKGROUND)
    mask = g_topology_eff_mask;
  if (mask == 0) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  int count = 0;
  for (int c = 0; c < 64 && c < CPU_SETSIZE; ++c) {
    if ((mask >> c) & 1) {
      CPU_SET(c, &set);
      ++count;
    }
  }
  if (count > 0) (void)sched_setaffinity(0, sizeof(set), &set);
  impl->applied_role = __atomic_load_n(&worker->role, __ATOMIC_RELAXED);
#endif
}
#endif

static void placement_bind_numa(AVxWorkerImpl *impl, AVxWorker *worker) {
  (void)impl;
  (void)worker;
#if defined(__linux__)
  if (env_int("AV2_THREAD_NUMA_BIND", 1) == 0) return;
  const int nodes = g_topology.numa_nodes;
  if (nodes <= 1) return;
  int node = worker->numa_node;
  if (node < 0) node = worker->lane_index % nodes;
  if (node < 0 || node >= nodes) node = 0;
  uint64_t mask = g_topology_numa_masks[node];
  if (mask == 0) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  int count = 0;
  for (int c = 0; c < 64 && c < CPU_SETSIZE; ++c) {
    if ((mask >> c) & 1) {
      CPU_SET(c, &set);
      ++count;
    }
  }
  if (count > 0) (void)sched_setaffinity(0, sizeof(set), &set);
#endif
}

static int worker_sync(AVxWorker *const worker);

static void execute(AVxWorker *const worker) {
  const AVxWorker *const prev_executing = g_executing_worker;
  const int prev_lane = g_current_lane;
  g_executing_worker = worker;
  if (worker->lane_index >= 0) g_current_lane = worker->lane_index;
  const int trace_on = avm_thread_trace_enabled();
  const int sample_speed = trace_on || ((++t_exec_sample_counter & 63u) == 0);
  const uint64_t t0 = sample_speed ? now_ns() : 0;
  avm_thread_trace_event(AVM_TRACE_EVENT_START,
                         (uint64_t)(uintptr_t)worker->hook);
  stats_add(&g_stats.executions, 1);
  if (worker->hook != NULL) {
    worker->had_error |= !worker->hook(worker->data1, worker->data2);
  }
  const uint64_t t1 = sample_speed ? now_ns() : 0;
  if (t1 >= t0 && t0 != 0) {
    const uint64_t dt = t1 - t0;
    if (dt < 1000000) {
      unsigned int ema = __atomic_load_n(&t_lane_speed_ema, __ATOMIC_RELAXED);
      ema = ema == 0 ? (unsigned int)dt
                     : (unsigned int)((ema * 7 + dt) / 8);
      __atomic_store_n(&t_lane_speed_ema, ema, __ATOMIC_RELAXED);
    }
  }
  avm_thread_trace_event(AVM_TRACE_EVENT_COMPLETE,
                         (uint64_t)(uintptr_t)worker->hook);
  g_current_lane = prev_lane;
  g_executing_worker = prev_executing;
}

static int hub_pending_generation(AVxWorkerImpl *impl) {
  AVxBatchHub *hub = impl->hub;
  if (hub == NULL) return 0;
  const uint32_t gen = __atomic_load_n(&hub->generation, __ATOMIC_ACQUIRE);
  if (gen == 0 || gen == impl->seen_batch_gen) return 0;
  return (int)gen;
}

static void hub_finish(AVxBatchHub *hub, uint32_t gen) {
  pthread_mutex_lock(&hub->cond_mutex_);
  __atomic_store_n(&hub->finished_gen, gen, __ATOMIC_SEQ_CST);
  const int cond_wait = hub->cond_waiters;
  const int addr_wait =
      hub->use_addr_wait &&
      __atomic_load_n(&hub->completion_waiters, __ATOMIC_SEQ_CST) != 0;
  if (cond_wait) pthread_cond_broadcast(&hub->cond_);
  pthread_mutex_unlock(&hub->cond_mutex_);
  if (addr_wait) event_wake32(&hub->finished_gen, 1);
}

static void hub_run_lane(AVxWorker *worker, AVxBatchHub *hub, uint32_t gen,
                         int lane) {
  AVxWorkerImpl *impl = worker->impl_;
  AVxWorkerHook hook = hub->use_worker_fields ? worker->hook : hub->hook;
  void *arg1;
  void *arg2;
  if (hub->use_worker_fields) {
    arg1 = worker->data1;
    arg2 = worker->data2;
  } else {
    arg1 = hub->data1_base != NULL
               ? (void *)((uint8_t *)hub->data1_base +
                          (size_t)lane * hub->data1_stride)
               : NULL;
    arg2 = hub->data2_base != NULL
               ? (void *)((uint8_t *)hub->data2_base +
                          (size_t)lane * hub->data2_stride)
               : NULL;
  }
  // Hierarchical fan-out: group leaders wake their followers before starting
  // their own share.
  if (hub->fanout_group > 1 && ((lane - 1) % hub->fanout_group) == 0) {
    for (int j = 1; j < hub->fanout_group && lane + j < hub->num_workers;
         ++j) {
      const int other = lane + j;
      if (other < 64 && ((hub->eligible_mask >> other) & 1)) {
        AVxWorker *w = &hub->workers[other];
        if (w->impl_ != NULL && w->impl_->hub == hub) arm_worker_event(w);
      }
    }
  }
  const AVxWorker *prev_exec = g_executing_worker;
  const int prev_lane = g_current_lane;
  g_executing_worker = worker;
  g_current_lane = lane;
  impl->seen_batch_gen = gen;
  avm_thread_trace_event(AVM_TRACE_EVENT_START, (uint64_t)(uintptr_t)hook);
  stats_add(&g_stats.executions, 1);
  int ok = 1;
  if (hook != NULL) ok = hook(arg1, arg2);
  avm_thread_trace_event(AVM_TRACE_EVENT_COMPLETE,
                         (uint64_t)(uintptr_t)hook);
  if (!ok) {
    worker->had_error = 1;
    if (lane < 64)
      __atomic_fetch_or(&hub->error_bitmap, 1ull << lane, __ATOMIC_RELAXED);
  }
  g_current_lane = prev_lane;
  g_executing_worker = prev_exec;
  if (__atomic_fetch_sub(&hub->pending, 1, __ATOMIC_ACQ_REL) == 1)
    hub_finish(hub, gen);
}

static AVM_INLINE void lfmt_release_if_active(AVxWorkerImpl *impl) {
  if (__atomic_exchange_n(&impl->lease_active, 0, __ATOMIC_ACQ_REL))
    lfmt_release_lease();
}

static THREADFN thread_loop(void *ptr) {
  AVxWorker *const worker = (AVxWorker *)ptr;
#ifdef __APPLE__
  if (worker->thread_name != NULL) {
    char thread_name[64];
    strncpy(thread_name, worker->thread_name, sizeof(thread_name) - 1);
    thread_name[sizeof(thread_name) - 1] = '\0';
    pthread_setname_np(thread_name);
  }
#elif defined(__GLIBC__) || defined(__BIONIC__)
  if (worker->thread_name != NULL) {
    char thread_name[16];
    strncpy(thread_name, worker->thread_name, sizeof(thread_name) - 1);
    thread_name[sizeof(thread_name) - 1] = '\0';
    pthread_setname_np(pthread_self(), thread_name);
  }
#endif
#if defined(__APPLE__)
  // Remember the inherited QoS class so it can be restored when the worker
  // exits; per-role assignment stays reversible.
  if (worker->impl_ != NULL) {
    qos_class_t cls;
    int rel = 0;
    if (pthread_get_qos_class_np(pthread_self(), &cls, &rel) == 0) {
      worker->impl_->saved_qos = cls;
      worker->impl_->saved_relqos = rel;
      worker->impl_->qos_saved = 1;
    }
  }
#endif
  AVxWorkerImpl *const impl = worker->impl_;
  placement_bind_numa(impl, worker);
  placement_save_and_apply(impl, worker);
  avm_thread_trace_event(AVM_TRACE_EVENT_ENQUEUE, 0);
  int done = 0;
  while (!done) {
    int status = worker_status_load(worker);
    if (status == NOT_OK) break;
    if (status == OK) {
      // Check for a published batch before parking.
      AVxBatchHub *hub = impl->hub;
      if (hub != NULL && hub->shutdown) {
        done = 1;
        break;
      }
      const int gen = hub_pending_generation(impl);
      if (gen != 0) {
        if (hub != NULL && !hub->shutdown) {
          const int lane = impl->hub_lane;
          const int nw = hub->num_workers;
          const uint64_t mask = hub->eligible_mask;
          impl->seen_batch_gen = (unsigned int)gen;
          if (lane > 0 && lane < nw && lane < 64 &&
              ((mask >> lane) & 1)) {
            hub_run_lane(worker, hub, (uint32_t)gen, lane);
          }
        }
        continue;
      }
      // Idle wait.
      if (impl->use_addr_wait) {
        const unsigned int seq =
            __atomic_load_n(&impl->cmd_seq, __ATOMIC_ACQUIRE);
        if (worker_status_load(worker) != OK ||
            hub_pending_generation(impl) != 0)
          continue;
        avm_thread_trace_event(AVM_TRACE_EVENT_WAIT_BEGIN, 0);
        int ok = 1;
        if (impl->addr_wait_sim_enosys && !impl->sim_cmd_fail_done) {
          impl->sim_cmd_fail_done = 1;
          ok = 0;
        } else {
          ok = event_wait32(&impl->cmd_seq, seq);
        }
        avm_thread_trace_event(AVM_TRACE_EVENT_WAIT_END, 0);
        if (!ok) {
          pthread_mutex_lock(&impl->mutex_);
          impl->use_addr_wait = 0;
          pthread_cond_broadcast(&impl->condition_);
          pthread_mutex_unlock(&impl->mutex_);
        }
      } else {
        pthread_mutex_lock(&impl->mutex_);
        while (worker_status_load(worker) == OK &&
               hub_pending_generation(impl) == 0) {
          pthread_cond_wait(&impl->condition_, &impl->mutex_);
        }
        pthread_mutex_unlock(&impl->mutex_);
      }
      continue;
    }
    // status == WORK: run the individual hook.
    const unsigned int active_gen = impl->active_gen;
    const int lfmt_leased = impl->lfmt_auto || impl->lfmt_preleased ||
                            __atomic_load_n(&impl->lease_active,
                                            __ATOMIC_ACQUIRE);
    placement_save_and_apply(impl, worker);
    execute(worker);
    if (lfmt_leased) lfmt_release_if_active(impl);
    pthread_mutex_lock(&impl->mutex_);
    worker_status_store(worker, OK);
    __atomic_store_n(&impl->completed_gen, active_gen, __ATOMIC_SEQ_CST);
    const unsigned int waiters =
        __atomic_load_n(&impl->done_waiters, __ATOMIC_SEQ_CST);
    const int cond_waiters = impl->sync_waiters;
    const int comp_addr = impl->completion_addr_wait;
    if (cond_waiters != 0) pthread_cond_signal(&impl->condition_);
    pthread_mutex_unlock(&impl->mutex_);
    if (waiters != 0 && comp_addr)
      event_wake32(&impl->completed_gen, 0);
    if (worker_status_load(worker) == NOT_OK) done = 1;
  }
#if defined(__APPLE__)
  if (impl->qos_saved) {
    (void)pthread_set_qos_class_self_np(impl->saved_qos, impl->saved_relqos);
  }
#endif
  (void)placement_save_and_apply;
  return THREAD_RETURN(NULL);
}

static void change_state(AVxWorker *const worker, AVxWorkerStatus new_status) {
  if (worker->impl_ == NULL || g_executing_worker == worker) return;
  AVxWorkerImpl *impl = worker->impl_;
  pthread_mutex_lock(&impl->mutex_);
  int status = worker_status_load(worker);
  if (status >= OK) {
    while ((status = worker_status_load(worker)) != OK && status >= OK) {
      impl->sync_waiters++;
      pthread_cond_wait(&impl->condition_, &impl->mutex_);
      impl->sync_waiters--;
    }
    if (status >= OK && new_status != OK) {
      if (new_status == WORK) {
        const unsigned int next = impl->submitted_gen + 1u;
        impl->active_gen = next;
        __atomic_store_n(&impl->submitted_gen, next, __ATOMIC_RELEASE);
      }
      worker_status_store(worker, new_status);
      if (impl->use_addr_wait) {
        const unsigned int seq =
            __atomic_load_n(&impl->cmd_seq, __ATOMIC_RELAXED) + 1u;
        __atomic_store_n(&impl->cmd_seq, seq, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&impl->mutex_);
        event_wake32(&impl->cmd_seq, 0);
        return;
      }
      pthread_cond_signal(&impl->condition_);
    }
  }
  pthread_mutex_unlock(&impl->mutex_);
}

static void arm_worker_event(AVxWorker *worker) {
  if (worker == NULL || worker->impl_ == NULL) return;
  AVxWorkerImpl *impl = worker->impl_;
  pthread_mutex_lock(&impl->mutex_);
  const int addr = impl->use_addr_wait;
  const unsigned int seq =
      __atomic_add_fetch(&impl->cmd_seq, 1u, __ATOMIC_RELEASE);
  if (!addr) pthread_cond_signal(&impl->condition_);
  pthread_mutex_unlock(&impl->mutex_);
  if (addr) event_wake32(&impl->cmd_seq, 0);
  (void)seq;
}
#endif  // CONFIG_MULTITHREAD

//------------------------------------------------------------------------------

static void init(AVxWorker *const worker) {
  memset(worker, 0, sizeof(*worker));
  worker->status_ = NOT_OK;
  worker->numa_node = -1;
}

static int worker_sync(AVxWorker *const worker) {
#if CONFIG_MULTITHREAD
  if (worker->impl_ != NULL) {
    AVxWorkerImpl *impl = worker->impl_;
    const unsigned int submitted =
        __atomic_load_n(&impl->submitted_gen, __ATOMIC_ACQUIRE);
    unsigned int completed =
        __atomic_load_n(&impl->completed_gen, __ATOMIC_ACQUIRE);
    stats_add(&g_stats.sync_calls, 1);
    if (submitted != completed) {
      stats_add(&g_stats.sync_blocked, 1);
      const uint64_t t0 = now_ns();
      const int use_addr = impl->use_addr_wait && impl->completion_addr_wait;
      int waited = 0;
      if (use_addr) {
        for (;;) {
          completed = __atomic_load_n(&impl->completed_gen, __ATOMIC_ACQUIRE);
          if (completed == submitted) break;
          if (worker_status_load(worker) == NOT_OK) break;
          // Short bounded spin when recent delivery intervals predict prompt
          // completion and the host has spare capacity (R6).
          int spins = avm_thread_spin_budget();
          if (spins > 0) {
            int done = 0;
            for (int s = 0; s < spins; ++s) {
              avm_thread_cpu_pause();
              completed =
                  __atomic_load_n(&impl->completed_gen, __ATOMIC_ACQUIRE);
              if (completed == submitted ||
                  worker_status_load(worker) == NOT_OK) {
                done = 1;
                break;
              }
            }
            if (done) {
              avm_thread_spin_note(2, now_ns() - t0, 1);
              waited = 1;
              break;
            }
          }
          __atomic_fetch_add(&impl->done_waiters, 1, __ATOMIC_SEQ_CST);
          completed = __atomic_load_n(&impl->completed_gen, __ATOMIC_SEQ_CST);
          int ok = 1;
          if (completed != submitted &&
              worker_status_load(worker) != NOT_OK) {
            if (impl->addr_wait_sim_enosys && !impl->sim_done_fail_done) {
              impl->sim_done_fail_done = 1;
              ok = 0;
            } else if (impl->use_addr_wait && impl->completion_addr_wait) {
              avm_thread_trace_event(AVM_TRACE_EVENT_WAIT_BEGIN, 0);
              ok = event_wait32(&impl->completed_gen, completed);
              // Re-observe the generation again at park exit.
              completed =
                  __atomic_load_n(&impl->completed_gen, __ATOMIC_ACQUIRE);
              avm_thread_trace_event(AVM_TRACE_EVENT_WAIT_END, 0);
              waited = 1;
            } else {
              ok = 0;
            }
          }
          __atomic_fetch_sub(&impl->done_waiters, 1, __ATOMIC_RELAXED);
          if (!ok) {
            // Latch fallback under the mutex and recheck completion there.
            pthread_mutex_lock(&impl->mutex_);
            impl->use_addr_wait = 0;
            impl->completion_addr_wait = 0;
            while ((completed = __atomic_load_n(&impl->completed_gen,
                                                __ATOMIC_ACQUIRE)) != submitted &&
                   worker_status_load(worker) != NOT_OK) {
              impl->sync_waiters++;
              pthread_cond_wait(&impl->condition_, &impl->mutex_);
              impl->sync_waiters--;
            }
            pthread_mutex_unlock(&impl->mutex_);
            waited = 1;
            break;
          }
          if (completed == submitted ||
              worker_status_load(worker) == NOT_OK)
            break;
        }
      } else {
        pthread_mutex_lock(&impl->mutex_);
        while ((completed = __atomic_load_n(&impl->completed_gen,
                                            __ATOMIC_ACQUIRE)) != submitted &&
               worker_status_load(worker) != NOT_OK) {
          impl->sync_waiters++;
          pthread_cond_wait(&impl->condition_, &impl->mutex_);
          impl->sync_waiters--;
          waited = 1;
        }
        pthread_mutex_unlock(&impl->mutex_);
      }
      const uint64_t dt = now_ns() - t0;
      if (waited) {
        stats_add(&g_stats.sync_wake_ns_sum, dt);
        stats_max(&g_stats.sync_wake_ns_max, dt);
        stats_hist_add(2, dt);
      }
    }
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
    const size_t impl_size = (sizeof(AVxWorkerImpl) + 127u) & ~(size_t)127u;
    worker->impl_ = (AVxWorkerImpl *)avm_memalign(128, impl_size);
    if (worker->impl_ == NULL) return 0;
    memset(worker->impl_, 0, impl_size);
    assert(((size_t)worker->impl_ & 127u) == 0);
    if (pthread_mutex_init(&worker->impl_->mutex_, NULL)) goto Error;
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
#endif
    worker->impl_->cmd_seq = 0;
    worker->impl_->seen_batch_gen = 0;
    worker->impl_->hub = worker->batch_hub;
    worker->impl_->hub_lane = worker->batch_lane;
    worker->impl_->use_addr_wait = platform_wait32_available();
    worker->impl_->completion_addr_wait =
        worker->impl_->use_addr_wait &&
        !env_flag("AV2_THREAD_COMPLETION_FALLBACK") &&
        !env_flag("AV2_THREAD_DONE_FALLBACK");
    worker->impl_->addr_wait_sim_enosys =
        env_flag("AV2_THREAD_ADDR_WAIT_ENOSYS");
    if (env_flag("AV2_THREAD_CMD_FALLBACK") ||
        env_flag("AV2_THREAD_FORCE_CMD_FALLBACK")) {
      worker->impl_->use_addr_wait = 0;
    }
    worker->impl_->applied_role = -1;
    worker_status_store(worker, OK);
    if (pthread_create(&worker->impl_->thread_, &attr, thread_loop, worker)) {
      worker_status_store(worker, NOT_OK);
      pthread_attr_destroy(&attr);
      goto Error2;
    }
    pthread_attr_destroy(&attr);
    __atomic_fetch_add(&g_live_workers, 1, __ATOMIC_RELAXED);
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

static void lfmt_inline_execute(AVxWorker *const worker) {
#if defined(__APPLE__)
  qos_class_t saved_class = QOS_CLASS_UNSPECIFIED;
  int saved_relqos = 0;
  const int have_qos = pthread_get_qos_class_np(
                           pthread_self(), &saved_class, &saved_relqos) == 0;
#endif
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
}

static void launch(AVxWorker *const worker) {
  if (g_executing_worker == worker) return;
  stats_add(&g_stats.launches, 1);
  avm_thread_trace_event(AVM_TRACE_EVENT_ENQUEUE, 0);
#if CONFIG_MULTITHREAD
  AVxWorkerImpl *const impl = worker->impl_;
  if (impl != NULL && impl->lfmt_auto) {
    int acquired = 0;
    if (impl->lfmt_preleased) {
      impl->lfmt_preleased = 0;
      acquired = 1;
      __atomic_store_n(&impl->lease_active, 1, __ATOMIC_RELEASE);
    } else if (lfmt_try_acquire_lease()) {
      acquired = 1;
      __atomic_store_n(&impl->lease_active, 1, __ATOMIC_RELEASE);
    }
    if (!acquired) {
      stats_add(&g_stats.lease_fallbacks, 1);
      lfmt_inline_execute(worker);
      return;
    }
    impl->lfmt_auto = 0;
  } else if (impl != NULL && impl->lfmt_preleased) {
    impl->lfmt_preleased = 0;
    __atomic_store_n(&impl->lease_active, 1, __ATOMIC_RELEASE);
  }
  if (impl != NULL) {
    change_state(worker, WORK);
    return;
  }
#endif
  execute(worker);
}

void avm_worker_launch_lfmt(AVxWorker *const worker) {
  if (worker == NULL) return;
  if (g_executing_worker == worker) return;
#if CONFIG_MULTITHREAD
  if (t_lfmt_private) {
    launch(worker);
    return;
  }
#endif
  stats_add(&g_stats.launches, 1);
  avm_thread_trace_event(AVM_TRACE_EVENT_ENQUEUE, 0);
#if CONFIG_MULTITHREAD
  AVxWorkerImpl *impl = worker->impl_;
  if (impl == NULL || g_executing_worker == worker) {
    execute(worker);
    return;
  }
  if (worker_status_load(worker) != OK) {
    execute(worker);
    return;
  }
  int acquired = 0;
  if (t_lfmt_team_active && t_lfmt_team_unclaimed > 0) {
    --t_lfmt_team_unclaimed;
    acquired = 1;
  } else if (impl->lfmt_preleased) {
    impl->lfmt_preleased = 0;
    acquired = 1;
  } else if (lfmt_try_acquire_lease()) {
    acquired = 1;
  }
  if (!acquired) {
    stats_add(&g_stats.lease_fallbacks, 1);
    lfmt_inline_execute(worker);
    return;
  }
  __atomic_store_n(&impl->lease_active, 1, __ATOMIC_RELEASE);
  change_state(worker, WORK);
#else
  execute(worker);
#endif
}

static void request_end(AVxWorker *const worker) {
#if CONFIG_MULTITHREAD
  if (worker->impl_ != NULL) change_state(worker, NOT_OK);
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
    AVxBatchHub *const hub = worker->impl_->hub;
    if (hub != NULL) {
      pthread_mutex_lock(&hub->dispatch_mutex_);
      worker->impl_->hub = NULL;
      worker->impl_->hub_lane = 0;
      pthread_mutex_unlock(&hub->dispatch_mutex_);
    }
    avm_free(worker->impl_);
    worker->impl_ = NULL;
    __atomic_sub_fetch(&g_live_workers, 1, __ATOMIC_RELAXED);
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

//------------------------------------------------------------------------------
// Placement setters.

void avm_worker_set_role(AVxWorker *const worker, int role) {
  if (worker != NULL)
    __atomic_store_n(&worker->role, role, __ATOMIC_RELAXED);
}

void avm_worker_set_lane_index(AVxWorker *const worker, int lane_index) {
  if (worker != NULL) worker->lane_index = lane_index;
}

void avm_worker_set_numa_node(AVxWorker *const worker, int node) {
  if (worker != NULL) worker->numa_node = node;
}

void avm_worker_set_cpu_affinity_mask(AVxWorker *const worker, uint64_t mask) {
  if (worker != NULL) worker->cpu_affinity_mask = mask;
}

//------------------------------------------------------------------------------
// Batch hub.

AVxBatchHub *avm_batch_hub_create(AVxWorker *workers, int capacity) {
#if CONFIG_MULTITHREAD
  if (capacity <= 0) return NULL;
  if (capacity > MAX_NUM_THREADS) capacity = MAX_NUM_THREADS;
  const size_t hub_size = (sizeof(AVxBatchHub) + 127u) & ~(size_t)127u;
  AVxBatchHub *hub = (AVxBatchHub *)avm_memalign(128, hub_size);
  if (hub == NULL) return NULL;
  memset(hub, 0, hub_size);
  if (pthread_mutex_init(&hub->dispatch_mutex_, NULL) != 0) {
    avm_free(hub);
    return NULL;
  }
  if (pthread_mutex_init(&hub->cond_mutex_, NULL) != 0) {
    pthread_mutex_destroy(&hub->dispatch_mutex_);
    avm_free(hub);
    return NULL;
  }
  if (pthread_cond_init(&hub->cond_, NULL) != 0) {
    pthread_mutex_destroy(&hub->cond_mutex_);
    pthread_mutex_destroy(&hub->dispatch_mutex_);
    avm_free(hub);
    return NULL;
  }
  hub->workers = workers;
  hub->capacity = capacity;
  hub->use_addr_wait = platform_wait32_available();
  return hub;
#else
  (void)workers;
  (void)capacity;
  return NULL;
#endif
}

void avm_batch_hub_destroy(AVxBatchHub *hub) {
#if CONFIG_MULTITHREAD
  if (hub == NULL) return;
  pthread_mutex_lock(&hub->dispatch_mutex_);
  hub->shutdown = 1;
  pthread_mutex_unlock(&hub->dispatch_mutex_);
  {
    pthread_mutex_lock(&hub->cond_mutex_);
    pthread_cond_broadcast(&hub->cond_);
    pthread_mutex_unlock(&hub->cond_mutex_);
  }
  pthread_cond_destroy(&hub->cond_);
  pthread_mutex_destroy(&hub->cond_mutex_);
  pthread_mutex_destroy(&hub->dispatch_mutex_);
  avm_free(hub);
#else
  (void)hub;
#endif
}

void avm_batch_hub_attach(AVxBatchHub *hub, AVxWorker *worker, int lane) {
  if (worker == NULL) return;
  worker->batch_hub = hub;
  worker->batch_lane = lane;
#if CONFIG_MULTITHREAD
  if (worker->impl_ != NULL && hub != NULL) {
    pthread_mutex_lock(&hub->dispatch_mutex_);
    worker->impl_->hub = hub;
    worker->impl_->hub_lane = lane;
    pthread_mutex_unlock(&hub->dispatch_mutex_);
  }
#endif
  if (lane >= 0) worker->lane_index = lane;
}

static int batch_lane_count(uint64_t mask) {
  uint64_t m = mask;
  int n = 0;
  while (m) {
    m &= m - 1;
    ++n;
  }
  return n;
}

static void batch_init_worker_fields(AVxWorker *w, AVxWorkerHook hook,
                                     const void *d1, size_t d1s,
                                     const void *d2, size_t d2s, int lane,
                                     int use_worker_fields) {
  if (use_worker_fields) return;
  w->hook = hook;
  w->data1 = d1 != NULL ? (void *)((uint8_t *)d1 + (size_t)lane * d1s) : NULL;
  w->data2 = d2 != NULL ? (void *)((uint8_t *)d2 + (size_t)lane * d2s) : NULL;
  w->had_error = 0;
}

int avm_batch_hub_run(AVxBatchHub *hub, int num_workers, AVxWorkerHook hook,
                      const void *data1_base, size_t data1_stride,
                      const void *data2_base, size_t data2_stride,
                      uint64_t eligible_mask, int use_worker_fields) {
#if CONFIG_MULTITHREAD
  if (hub == NULL || hub->workers == NULL) return 0;
  if (num_workers <= 0) return 1;
  if (num_workers > hub->capacity) num_workers = hub->capacity;
  uint64_t req = eligible_mask;
  if (num_workers < 64)
    req &= ((1ull << num_workers) - 1ull);
  if (num_workers == 1) {
    AVxWorker *w0 = &hub->workers[0];
    if (req & 1ull) {
      batch_init_worker_fields(w0, hook, data1_base, data1_stride,
                               data2_base, data2_stride, 0,
                               use_worker_fields);
      execute(w0);
      return !w0->had_error;
    }
    return 1;
  }
  pthread_mutex_lock(&hub->dispatch_mutex_);
  hub->hook = hook;
  hub->data1_base = data1_base;
  hub->data1_stride = data1_stride;
  hub->data2_base = data2_base;
  hub->data2_stride = data2_stride;
  hub->use_worker_fields = use_worker_fields;
  hub->num_workers = num_workers;
  hub->error_bitmap = 0;
  hub->completion_waiters = 0;
  // Determine dispatchable auxiliaries before publishing any hook.
  uint64_t eff_mask = 0;
  uint64_t defer_mask = 0;
  for (int lane = 1; lane < num_workers && lane < 64; ++lane) {
    if (!((req >> lane) & 1ull)) continue;
    AVxWorker *w = &hub->workers[lane];
    if (w->impl_ != NULL && w->impl_->hub == hub &&
        worker_status_load(w) == OK && !w->impl_->lease_active) {
      eff_mask |= (1ull << lane);
    } else {
      defer_mask |= (1ull << lane);
    }
  }
  for (int lane = 0; lane < num_workers; ++lane) {
    if (!((req >> lane) & 1ull)) continue;
    AVxWorker *w = &hub->workers[lane];
    batch_init_worker_fields(w, hook, data1_base, data1_stride, data2_base,
                             data2_stride, lane, use_worker_fields);
  }
  const int aux_count = batch_lane_count(eff_mask);
  hub->eligible_mask = eff_mask | (req & 1ull);
  hub->fanout_group = aux_count > 8 ? 4 : 1;
  hub->pending = (uint32_t)aux_count;
  uint32_t gen = hub->generation + 1u;
  if (gen == 0) gen = 1u;
  // Make the descriptor visible with a single release store; workers acquire
  // the generation and claim their lane.
  __atomic_store_n(&hub->generation, gen, __ATOMIC_RELEASE);
  stats_add(&g_stats.batch_dispatches, 1);
  stats_add(&g_stats.batch_lanes, (uint64_t)(aux_count + (req & 1ull)));
  avm_thread_trace_event(AVM_TRACE_EVENT_BATCH, gen);
  if (aux_count > 0) {
    for (int lane = 1; lane < num_workers && lane < 64; ++lane) {
      if (!((eff_mask >> lane) & 1ull)) continue;
      if (hub->fanout_group == 1 ||
          ((lane - 1) % hub->fanout_group) == 0) {
        arm_worker_event(&hub->workers[lane]);
      }
    }
  }
  // Run the caller lane (lane 0) and any non-dispatchable lanes inline.
  int ok = 1;
  if (req & 1ull) {
    AVxWorker *w0 = &hub->workers[0];
    execute(w0);
    if (w0->had_error) {
      ok = 0;
      __atomic_fetch_or(&hub->error_bitmap, 1ull, __ATOMIC_RELAXED);
    }
  }
  for (int lane = 1; lane < num_workers && lane < 64; ++lane) {
    if (!((defer_mask >> lane) & 1ull)) continue;
    AVxWorker *w = &hub->workers[lane];
    const uint64_t before = w->had_error;
    w->had_error = 0;
    execute(w);
    if (w->had_error) {
      ok = 0;
      __atomic_fetch_or(&hub->error_bitmap, 1ull << lane, __ATOMIC_RELAXED);
    }
    w->had_error |= (int)before;
  }
  if (aux_count > 0) {
    if (hub->use_addr_wait &&
        !env_flag("AV2_THREAD_COMPLETION_FALLBACK") &&
        !env_flag("AV2_THREAD_DONE_FALLBACK")) {
      for (;;) {
        uint32_t fin = __atomic_load_n(&hub->finished_gen, __ATOMIC_ACQUIRE);
        if (fin == gen) break;
        const int spins = avm_thread_spin_budget();
        if (spins > 0) {
          int hit = 0;
          for (int s = 0; s < spins; ++s) {
            avm_thread_cpu_pause();
            fin = __atomic_load_n(&hub->finished_gen, __ATOMIC_ACQUIRE);
            if (fin == gen) {
              hit = 1;
              break;
            }
          }
          if (hit) break;
        }
        __atomic_fetch_add(&hub->completion_waiters, 1, __ATOMIC_SEQ_CST);
        fin = __atomic_load_n(&hub->finished_gen, __ATOMIC_SEQ_CST);
        int wait_ok = 1;
        if (fin != gen) {
          avm_thread_trace_event(AVM_TRACE_EVENT_WAIT_BEGIN, gen);
          wait_ok = event_wait32(&hub->finished_gen, fin);
          avm_thread_trace_event(AVM_TRACE_EVENT_WAIT_END, gen);
        }
        __atomic_fetch_sub(&hub->completion_waiters, 1, __ATOMIC_RELAXED);
        if (!wait_ok) {
          pthread_mutex_lock(&hub->cond_mutex_);
          hub->use_addr_wait = 0;
          hub->cond_waiters = 1;
          while (__atomic_load_n(&hub->finished_gen, __ATOMIC_ACQUIRE) != gen)
            pthread_cond_wait(&hub->cond_, &hub->cond_mutex_);
          hub->cond_waiters = 0;
          pthread_mutex_unlock(&hub->cond_mutex_);
          break;
        }
      }
    } else {
      pthread_mutex_lock(&hub->cond_mutex_);
      hub->cond_waiters = 1;
      while (__atomic_load_n(&hub->finished_gen, __ATOMIC_ACQUIRE) != gen)
        pthread_cond_wait(&hub->cond_, &hub->cond_mutex_);
      hub->cond_waiters = 0;
      pthread_mutex_unlock(&hub->cond_mutex_);
    }
    if (__atomic_load_n(&hub->error_bitmap, __ATOMIC_ACQUIRE) != 0) ok = 0;
  } else {
    pthread_mutex_lock(&hub->cond_mutex_);
    __atomic_store_n(&hub->finished_gen, gen, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&hub->cond_mutex_);
  }
  pthread_mutex_unlock(&hub->dispatch_mutex_);
  return ok;
#else
  (void)hub;
  (void)num_workers;
  (void)hook;
  (void)data1_base;
  (void)data1_stride;
  (void)data2_base;
  (void)data2_stride;
  (void)eligible_mask;
  (void)use_worker_fields;
  return 0;
#endif
}

int avm_worker_batch_run(AVxWorker *workers, int num_workers,
                         AVxWorkerHook hook, const void *data1_base,
                         size_t data1_stride, const void *data2_base,
                         size_t data2_stride, uint64_t eligible_mask,
                         int use_worker_fields) {
  if (num_workers <= 1) {
    AVxWorker *w = workers;
    if (!(eligible_mask & 1ull)) return 1;
    batch_init_worker_fields(w, hook, data1_base, data1_stride, data2_base,
                             data2_stride, 0, use_worker_fields);
    execute(w);
    return !w->had_error;
  }
  uint64_t req = eligible_mask;
  if (num_workers < 64) req &= ((1ull << num_workers) - 1ull);
  if (avm_worker_runtime_is_default() && workers[0].impl_ != NULL &&
      workers[0].impl_->hub != NULL) {
    AVxBatchHub *hub = workers[0].impl_->hub;
    return avm_batch_hub_run(hub, num_workers, hook, data1_base, data1_stride,
                             data2_base, data2_stride, req,
                             use_worker_fields);
  }
  // Adapter for custom worker interfaces and workers without a hub: preserve
  // the per-worker launch/sync contract.
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 0; i < num_workers; ++i) {
    workers[i].lane_index = i;
    batch_init_worker_fields(&workers[i], hook, data1_base, data1_stride,
                             data2_base, data2_stride, i, use_worker_fields);
  }
  for (int i = 1; i < num_workers; ++i) {
    if ((req >> i) & 1ull) winterface->launch(&workers[i]);
  }
  if (req & 1ull) winterface->execute(&workers[0]);
  int ok = 1;
  for (int i = 1; i < num_workers; ++i) {
    if (!((req >> i) & 1ull)) continue;
    if (!winterface->sync(&workers[i])) ok = 0;
  }
  if (!winterface->sync(&workers[0])) ok = 0;
  return ok && !workers[0].had_error;
}

//------------------------------------------------------------------------------
// Cooperative local-queue task groups (R4).

#if CONFIG_MULTITHREAD
#define AVX_TASK_MAX_LANES 64
#define AVX_TASK_DEQUE_CAP 256
#define AVX_TASK_INJECT_CAP_DEFAULT 1024
#define AVX_TASK_MAX_DEPTH 4

typedef struct AVxTaskEntry {
  AVxTaskFn fn;
  void *arg;
  int *pending;
} AVxTaskEntry;

typedef struct AVxTaskDeque {
  _Alignas(64) unsigned int lock;
  int head;
  int tail;
  int count;
  AVxTaskEntry entries[AVX_TASK_DEQUE_CAP];
} AVxTaskDeque;

typedef struct AVxTaskInject {
  _Alignas(64) unsigned int lock;
  unsigned int head;
  unsigned int tail;
  unsigned int mask;
  AVxTaskEntry *entries;
} AVxTaskInject;

struct AVxTaskGroup {
  pthread_mutex_t dispatch_mutex_;
  AVxTaskInject inject;
  AVxTaskDeque deques[AVX_TASK_MAX_LANES];
  _Alignas(64) volatile int outstanding;
  volatile int failed;
  volatile int active_controller;
  int max_queue;
};

static AVM_INLINE void task_spin_lock(unsigned int *lock) {
  while (__atomic_exchange_n(lock, 1u, __ATOMIC_ACQUIRE) != 0) {
    avm_thread_cpu_pause();
  }
}

static AVM_INLINE void task_spin_unlock(unsigned int *lock) {
  __atomic_store_n(lock, 0u, __ATOMIC_RELEASE);
}

static int task_deque_push(AVxTaskDeque *dq, AVxTaskEntry e) {
  task_spin_lock(&dq->lock);
  if (dq->count >= AVX_TASK_DEQUE_CAP) {
    task_spin_unlock(&dq->lock);
    return 0;
  }
  dq->entries[dq->tail] = e;
  dq->tail = (dq->tail + 1) % AVX_TASK_DEQUE_CAP;
  ++dq->count;
  task_spin_unlock(&dq->lock);
  return 1;
}

static int task_deque_pop_owner(AVxTaskDeque *dq, AVxTaskEntry *out) {
  task_spin_lock(&dq->lock);
  if (dq->count <= 0) {
    task_spin_unlock(&dq->lock);
    return 0;
  }
  dq->tail = (dq->tail + AVX_TASK_DEQUE_CAP - 1) % AVX_TASK_DEQUE_CAP;
  *out = dq->entries[dq->tail];
  --dq->count;
  task_spin_unlock(&dq->lock);
  return 1;
}

static int task_deque_steal(AVxTaskDeque *dq, AVxTaskEntry *out) {
  task_spin_lock(&dq->lock);
  if (dq->count <= 0) {
    task_spin_unlock(&dq->lock);
    return 0;
  }
  *out = dq->entries[dq->head];
  dq->head = (dq->head + 1) % AVX_TASK_DEQUE_CAP;
  --dq->count;
  task_spin_unlock(&dq->lock);
  return 1;
}

static int task_inject_push(AVxTaskInject *q, AVxTaskEntry e) {
  task_spin_lock(&q->lock);
  if (q->tail - q->head >= (unsigned int)q->mask + 1) {
    task_spin_unlock(&q->lock);
    return 0;
  }
  q->entries[q->tail & q->mask] = e;
  q->tail++;
  task_spin_unlock(&q->lock);
  return 1;
}

static int task_inject_pop(AVxTaskInject *q, AVxTaskEntry *out) {
  task_spin_lock(&q->lock);
  if (q->tail == q->head) {
    task_spin_unlock(&q->lock);
    return 0;
  }
  *out = q->entries[q->head & q->mask];
  q->head++;
  task_spin_unlock(&q->lock);
  return 1;
}

static int task_group_invoke(AVxTaskGroup *group, AVxTaskFn fn, void *arg,
                             int lane) {
  void *prev_group = g_task_group;
  int prev_lane = g_task_lane;
  int prev_depth = g_task_depth;
  int prev_scratch = g_task_scratch;
  g_task_group = group;
  g_task_lane = lane;
  g_task_depth = prev_depth + 1;
  g_task_scratch = lane & (AVX_TASK_MAX_LANES - 1);
  stats_add(&g_stats.task_runs, 1);
  int ok = 1;
  if (fn != NULL) ok = fn(arg);
  g_task_scratch = prev_scratch;
  g_task_depth = prev_depth;
  g_task_lane = prev_lane;
  g_task_group = prev_group;
  if (!ok) __atomic_store_n(&group->failed, 1, __ATOMIC_RELAXED);
  return ok;
}

static void task_group_execute(AVxTaskGroup *group, AVxTaskEntry e, int lane) {
  task_group_invoke(group, e.fn, e.arg, lane);
  if (e.pending != NULL) __atomic_fetch_sub(e.pending, 1, __ATOMIC_RELEASE);
  __atomic_fetch_sub(&group->outstanding, 1, __ATOMIC_RELEASE);
}

static int task_group_take(AVxTaskGroup *group, int lane, AVxTaskEntry *out) {
  if (lane < 0 || lane >= AVX_TASK_MAX_LANES) lane = 0;
  if (task_deque_pop_owner(&group->deques[lane], out)) return 1;
  if (task_inject_pop(&group->inject, out)) return 1;
  const int nlanes = AVX_TASK_MAX_LANES;
  int start = (lane * 7 + 1) % nlanes;
  for (int i = 0; i < nlanes; ++i) {
    int other = (start + i * 5) % nlanes;
    if (other == lane) continue;
    if (task_deque_steal(&group->deques[other], out)) {
      stats_add(&g_stats.task_steals, 1);
      avm_thread_trace_event(AVM_TRACE_EVENT_STEAL, (uint64_t)other);
      return 1;
    }
  }
  return 0;
}

static void task_group_drain(AVxTaskGroup *group, int lane) {
  unsigned int idle = 0;
  for (;;) {
    if (__atomic_load_n(&group->outstanding, __ATOMIC_ACQUIRE) <= 0) break;
    AVxTaskEntry e;
    if (task_group_take(group, lane, &e)) {
      idle = 0;
      task_group_execute(group, e, lane);
    } else {
      ++idle;
      avm_thread_cpu_pause();
#if defined(_WIN32)
      if ((idle & 255u) == 0) SwitchToThread();
#else
      if ((idle & 1023u) == 0) sched_yield();
#endif
    }
  }
}

static int task_group_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  AVxTaskGroup *group = (AVxTaskGroup *)arg1;
  int lane = avm_thread_current_worker_lane();
  task_group_drain(group, lane);
  return 1;
}
#endif  // CONFIG_MULTITHREAD

AVxTaskGroup *avm_task_group_create(int max_queue) {
#if CONFIG_MULTITHREAD
  if (max_queue < 16) max_queue = AVX_TASK_INJECT_CAP_DEFAULT;
  int cap = 1;
  while (cap < max_queue && cap < (1 << 20)) cap <<= 1;
  const size_t size = (sizeof(AVxTaskGroup) + 127u) & ~(size_t)127u;
  AVxTaskGroup *g = (AVxTaskGroup *)avm_memalign(128, size);
  if (g == NULL) return NULL;
  memset(g, 0, size);
  g->inject.entries = (AVxTaskEntry *)avm_malloc((size_t)cap * sizeof(*g->inject.entries));
  if (g->inject.entries == NULL) {
    avm_free(g);
    return NULL;
  }
  g->inject.mask = (unsigned int)(cap - 1);
  g->max_queue = cap;
  if (pthread_mutex_init(&g->dispatch_mutex_, NULL) != 0) {
    avm_free(g->inject.entries);
    avm_free(g);
    return NULL;
  }
  return g;
#else
  (void)max_queue;
  return NULL;
#endif
}

void avm_task_group_destroy(AVxTaskGroup *group) {
#if CONFIG_MULTITHREAD
  if (group == NULL) return;
  pthread_mutex_destroy(&group->dispatch_mutex_);
  avm_free(group->inject.entries);
  avm_free(group);
#else
  (void)group;
#endif
}

int avm_task_group_run(AVxTaskGroup *group, AVxTaskFn fn, void *const *args,
                       int num_tasks, AVxWorker *workers, int num_workers) {
#if CONFIG_MULTITHREAD
  if (group == NULL) {
    int ok = 1;
    for (int i = 0; i < num_tasks; ++i)
      if (fn != NULL && !fn(args[i])) ok = 0;
    return ok;
  }
  if (num_tasks <= 0) return 1;
  const int nested = (g_task_group == group);
  if (nested) {
    const int lane = g_task_lane;
    int remaining = num_tasks;
    const int depth = g_task_depth;
    for (int i = 0; i < num_tasks; ++i) {
      AVxTaskEntry e = { fn, args[i], &remaining };
      __atomic_fetch_add(&group->outstanding, 1, __ATOMIC_RELEASE);
      int pushed = 0;
      if (depth < AVX_TASK_MAX_DEPTH)
        pushed = task_deque_push(
            &group->deques[lane & (AVX_TASK_MAX_LANES - 1)], e);
      if (!pushed) task_group_execute(group, e, lane);
    }
    // Wait for our submissions while executing ready work from the graph.
    unsigned int idle = 0;
    while (__atomic_load_n(&remaining, __ATOMIC_ACQUIRE) > 0) {
      AVxTaskEntry e;
      if (task_group_take(group, lane, &e)) {
        idle = 0;
        task_group_execute(group, e, lane);
      } else {
        ++idle;
        avm_thread_cpu_pause();
        if ((idle & 1023u) == 0) {
#if defined(_WIN32)
          SwitchToThread();
#else
          sched_yield();
#endif
        }
      }
    }
    return !__atomic_load_n(&group->failed, __ATOMIC_RELAXED);
  }

  if (g_task_group != NULL && g_task_group != group) {
    int ok = 1;
    for (int i = 0; i < num_tasks; ++i)
      if (!task_group_invoke(group, fn, args[i], g_task_lane)) ok = 0;
    return ok;
  }

  // Top-level submission serializes controllers on the group.
  while (__atomic_exchange_n(&group->active_controller, 1, __ATOMIC_ACQ_REL) !=
         0) {
    avm_thread_cpu_pause();
  }
  __atomic_store_n(&group->failed, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&group->outstanding, 0, __ATOMIC_RELAXED);
  for (int i = 0; i < AVX_TASK_MAX_LANES; ++i) {
    group->deques[i].head = group->deques[i].tail = group->deques[i].count = 0;
  }
  group->inject.head = group->inject.tail = 0;
  for (int i = 0; i < num_tasks; ++i) {
    AVxTaskEntry e = { fn, args[i], NULL };
    if (task_inject_push(&group->inject, e)) {
      __atomic_fetch_add(&group->outstanding, 1, __ATOMIC_RELEASE);
    } else {
      // External injection queue is bounded: overflow runs inline on the
      // controller before workers begin claiming.
      task_group_invoke(group, fn, args[i], 0);
    }
  }
  if (__atomic_load_n(&group->outstanding, __ATOMIC_ACQUIRE) > 0) {
    if (workers != NULL && num_workers > 1) {
      uint64_t mask = num_workers >= 64
                          ? ~0ull
                          : ((1ull << num_workers) - 1ull);
      avm_worker_batch_run(workers, num_workers, task_group_worker_hook,
                           group, 0, NULL, 0, mask, 0);
    }
    if (__atomic_load_n(&group->outstanding, __ATOMIC_ACQUIRE) > 0)
      task_group_drain(group, 0);
  }
  int ok = !__atomic_load_n(&group->failed, __ATOMIC_RELAXED);
  __atomic_store_n(&group->active_controller, 0, __ATOMIC_RELEASE);
  return ok;
#else
  (void)group;
  int ok = 1;
  for (int i = 0; i < num_tasks; ++i)
    if (fn != NULL && !fn(args[i])) ok = 0;
  (void)workers;
  (void)num_workers;
  return ok;
#endif
}

int avm_task_group_scratch_slot(void) { return g_task_scratch; }
int avm_task_group_depth(void) { return g_task_depth; }
int avm_thread_current_worker_lane(void) { return g_current_lane; }

//------------------------------------------------------------------------------
// Worker count fallback and legacy Apple cache below (kept for compatibility).

int avm_num_cores(void) { return avm_thread_topology()->logical_cpus; }
