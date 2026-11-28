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

#include "avm_gpu/hook_sad.h"

#include <limits.h>
#include <pthread.h>
#include <sys/time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "avm_gpu/cuda/cuda_ctx.h"
#include "avm_gpu/cuda/cuda_sad.h"

#define HOOK_MAX_BLOCK 256
#define HOOK_MAX_BATCH AVM_GPU_HOOK_MAX_BATCH

#define SAD_MEMO_SIZE (1u << 18)

typedef struct sad_memo_entry {
  uint64_t key;
  uint32_t check;
  int w, h;
  uint32_t sad;
} sad_memo_entry;

static sad_memo_entry g_memo[SAD_MEMO_SIZE];

static uint64_t sad_hash(uint64_t h, const uint16_t *p, size_t n,
                         uint32_t *check) {
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    uint64_t v;
    memcpy(&v, p + i, sizeof(v));
    h = (h ^ v) * 0x100000001b3ull;
    *check = (*check ^ (uint32_t)v) * 0x9e3779b1u;
  }
  for (; i < n; i++) {
    h = (h ^ p[i]) * 0x100000001b3ull;
    *check = (*check ^ (uint32_t)p[i]) * 0x9e3779b1u;
  }
  return h;
}

/* Same hash, read through a row stride (the caller's plane). */
static uint64_t sad_hash_strided(const uint16_t *p, int stride, int w, int h,
                                 uint32_t *check) {
  uint64_t hash = 0xcbf29ce484222325ull;
  for (int y = 0; y < h; y++)
    hash = sad_hash(hash, p + (size_t)y * stride, (size_t)w, check);
  return hash;
}

/* Break-even, measured at init: a GPU SAD of one block costs a round trip
 * (upload + launch + download), the CPU costs ns_per_sample * area. The seam
 * only takes blocks whose area makes the GPU the cheaper of the two, which is
 * what keeps an encode from being slower than the CPU. AV2_GPU_SAD_MIN_AREA
 * overrides it (0 = take everything, for benchmarking). */
static double now_us(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return (double)tv.tv_sec * 1e6 + (double)tv.tv_usec;
}

#define HOOK_MODE_OFF 0
#define HOOK_MODE_BATCH 1
#define HOOK_MODE_SINGLE 2
#define HOOK_MODE_ALL 3

typedef struct hook_state {
  int state; /* 0 = uninitialised, 1 = off, 2 = ready */
  int mode;
  avm_gpu_cuda_ctx *ctx;
  avm_gpu_cuda_sad *sad;
  uint16_t *src_copy;
  uint16_t *ref_copy;
  avm_gpu_cuda_sad_pos *pos;
  size_t cap;   /* samples in one block */
  size_t ref_cap;
  size_t pos_cap;
  unsigned long blocks;
  unsigned long dispatches;
  int scope;
  const uint16_t *resident_src;
  int resident_src_stride, resident_w, resident_h;
  unsigned long resident_hits;
  unsigned long memo_hits, memo_misses;
  int memo_on;
  int min_area;       /* samples: below this the CPU is cheaper */
  double rt_us;       /* measured cost of one full call, for the stats line */
  double ns_per_sample;
  uint16_t *miss_ref; /* packed refs of the candidates that missed the memo */
  size_t miss_cap;
  int *miss_idx;
  uint64_t *miss_key;
  uint32_t *miss_check;
  uint32_t *miss_cost;
  size_t idx_cap;
} hook_state;

static hook_state g_hook;
/* Written once at init, read without the lock: a declined call must cost a
 * couple of loads, not a mutex round trip (1.1 M declines cost 2.5 s of an
 * otherwise 22.7 s encode). */
static int g_active;
static int g_probed; /* the one-shot init has run (see hook_probe) */
static int g_search; /* AV2_GPU_SEARCH=1: device-resident search */
static int g_min_area;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

/* Split of a dispatch under AV2_GPU_CUDA_TIMING: the seam's own packing against
 * the device call, so the per-dispatch budget is measured, not inferred. */
static double t_pack_us, t_call_us;
static unsigned long n_split;

static void print_split(void) {
  if (!getenv("AV2_GPU_CUDA_TIMING") || !n_split) return;
  fprintf(stderr,
          "avm_gpu: cuda timing: seam pack %.0f ms, device call %.0f ms in %lu"
          " (%.1f + %.1f us/call)\n",
          t_pack_us / 1000.0, t_call_us / 1000.0, n_split,
          t_pack_us / (double)n_split, t_call_us / (double)n_split);
}

static void print_stats(void) {
  if (g_hook.blocks && getenv("AV2_GPU_SAD_STATS")) {
    fprintf(stderr,
            "avm_gpu: %lu SAD blocks in %lu dispatches (%.1f blocks/dispatch)\n",
            g_hook.blocks, g_hook.dispatches,
            (double)g_hook.blocks / (double)(g_hook.dispatches ? g_hook.dispatches
                                                               : 1));
  }
  if (g_hook.memo_on && getenv("AV2_GPU_SAD_STATS") &&
      (g_hook.memo_hits || g_hook.memo_misses)) {
    fprintf(stderr, "avm_gpu: SAD memo %lu hits / %lu misses\n",
            g_hook.memo_hits, g_hook.memo_misses);
  }
}

static int hook_init_locked(void) {
  if (g_hook.state) return g_hook.state == 2;
  const char *env = getenv("AV2_GPU_SAD");
  if (!env || !*env || !strcmp(env, "0")) {
    g_hook.state = 1;
    return 0;
  }
  if (!strcmp(env, "single")) {
    g_hook.mode = HOOK_MODE_SINGLE;
  } else if (!strcmp(env, "all")) {
    g_hook.mode = HOOK_MODE_ALL;
  } else {
    g_hook.mode = HOOK_MODE_BATCH;
  }
  char err[AVM_GPU_CUDA_ERR_LEN];
  if (avm_gpu_cuda_ctx_create(&g_hook.ctx, err) != 0 ||
      avm_gpu_cuda_sad_create(g_hook.ctx, &g_hook.sad, err) != 0) {
    fprintf(stderr, "avm_gpu: SAD hook disabled (%s)\n", err);
    avm_gpu_cuda_ctx_destroy(g_hook.ctx);
    g_hook.ctx = NULL;
    g_hook.state = 1;
    return 0;
  }
  {
    /* Off by default: with the search lookahead batching ~170 candidates per
     * dispatch a candidate costs ~0.24 us amortised, and hashing a 256-sample
     * block to skip it costs about the same - measured 107.8 s with the memo
     * against 103.1 s without on 640x360. AV2_GPU_SAD_MEMO=1 turns it on. */
    const char *memo_env = getenv("AV2_GPU_SAD_MEMO");
    g_hook.memo_on = memo_env && !strcmp(memo_env, "1");
  }
  /* Measure both sides once: a real round trip with a 16x16 block, and the CPU
   * cost of the same SAD per sample. */
  {
    const char *glob = getenv("AV2_GPU_MIN_AREA");
    const char *area_env = glob && *glob ? glob : getenv("AV2_GPU_SAD_MIN_AREA");
    if (area_env && *area_env) {
      g_hook.min_area = atoi(area_env);
      g_hook.rt_us = 0;
    } else {
      uint16_t a[256], b[256];
      for (int i = 0; i < 256; i++) {
        a[i] = (uint16_t)(i * 7);
        b[i] = (uint16_t)(i * 5);
      }
      /* Warm the module (first load + JIT), then take the shared round-trip
       * estimate: timing the very first call measured 427 us of module load,
       * not of work. */
      {
        avm_gpu_cuda_sad_pos pos = { 0, 0 };
        uint32_t cost = 0;
        (void)avm_gpu_cuda_sad_set_planes(g_hook.ctx, g_hook.sad, a, 16, 16, b,
                                          16, 16, err);
        (void)avm_gpu_cuda_sad_run(g_hook.ctx, g_hook.sad, &pos, 1, 16, 16,
                                   &cost, err);
      }
      /* Price the call the seam actually makes - plane setup, upload, launch,
       * spin for the result - not a bare round trip. The round trip is ~9 us
       * but the call is several times that, and pricing only the round trip let
       * every 256x256 SAD through the gate at 1080p: the SAD seam alone cost
       * 63.5 s against 51.1 s for the same build with it disabled. */
      {
        enum { CALL_W = 64, CALL_H = 64, CALL_REPS = 200 };
        static uint16_t sa[CALL_W * CALL_H], sb[CALL_W * CALL_H];
        for (int i = 0; i < CALL_W * CALL_H; i++) {
          sa[i] = (uint16_t)(i * 7);
          sb[i] = (uint16_t)(i * 5);
        }
        avm_gpu_cuda_sad_pos cpos = { 0, 0 };
        uint32_t ccost = 0;
        const double t2 = now_us();
        for (int i = 0; i < CALL_REPS; i++) {
          (void)avm_gpu_cuda_sad_set_planes(g_hook.ctx, g_hook.sad, sa, CALL_W,
                                            CALL_H, sb, CALL_W, CALL_H, err);
          (void)avm_gpu_cuda_sad_run(g_hook.ctx, g_hook.sad, &cpos, 1, CALL_W,
                                     CALL_H, &ccost, err);
        }
        g_hook.rt_us = (now_us() - t2) / (double)CALL_REPS;
      }
      const int reps = 2000;
      volatile unsigned int sink = 0;
      const double t1 = now_us();
      for (int i = 0; i < reps; i++) {
        unsigned int acc = 0;
        for (int k = 0; k < 256; k++) {
          const int d = (int)a[k] - (int)b[k];
          acc += (unsigned)(d < 0 ? -d : d);
        }
        sink += acc;
      }
      const double cpu_us = (now_us() - t1) / (double)reps;
      (void)sink;
      /* AVM runs these in SSE2/AVX2 in the encoder: half the scalar loop below. */
      g_hook.ns_per_sample = cpu_us * 1000.0 / 256.0 * 0.5;
      /* Same safety factor as every other seam: the GPU must be this much
       * cheaper per call before a call is taken (AV2_GPU_BREAK_EVEN_SAFETY). */
      const char *safety_env = getenv("AV2_GPU_BREAK_EVEN_SAFETY");
      double safety = safety_env && *safety_env ? atof(safety_env) : 2.0;
      if (safety < 0.05) safety = 0.05;
      const double area = g_hook.ns_per_sample > 0
                              ? (safety * g_hook.rt_us * 1000.0) /
                                    g_hook.ns_per_sample
                              : 1e9;
      g_hook.min_area = area > (double)INT_MAX ? INT_MAX : (int)area;
    }
  }
  {
    const char *se = getenv("AV2_GPU_SEARCH");
    g_search = se && !strcmp(se, "1");
  }
  g_min_area = g_hook.min_area;
  g_active = 1;
  atexit(print_stats);
  fprintf(stderr,
          "avm_gpu: SAD hook enabled on %s (CUDA, call %.1f us, CPU %.2f "
          "ns/sample, min area %d)\n",
          avm_gpu_cuda_device_name(g_hook.ctx), g_hook.rt_us,
          g_hook.ns_per_sample, g_hook.min_area);
  g_hook.state = 2;
  return 1;
}

/* Copies a strided block into a dense one. */
static void pack_block(uint16_t *dst, const uint16_t *src, int stride, int w,
                       int h) {
  for (int y = 0; y < h; y++) {
    memcpy(dst + (size_t)y * w, src + (size_t)y * stride,
           (size_t)w * sizeof(uint16_t));
  }
}

static int ensure_caps_locked(size_t block, size_t refs, size_t positions) {
  if (block > g_hook.cap) {
    free(g_hook.src_copy);
    g_hook.src_copy = malloc(block * sizeof(uint16_t));
    g_hook.cap = g_hook.src_copy ? block : 0;
    if (!g_hook.cap) return 0;
  }
  if (refs > g_hook.ref_cap) {
    free(g_hook.ref_copy);
    g_hook.ref_copy = malloc(refs * sizeof(uint16_t));
    g_hook.ref_cap = g_hook.ref_copy ? refs : 0;
    if (!g_hook.ref_cap) return 0;
  }
  if (positions > g_hook.pos_cap) {
    free(g_hook.pos);
    g_hook.pos = malloc(positions * sizeof(*g_hook.pos));
    g_hook.pos_cap = g_hook.pos ? positions : 0;
    if (!g_hook.pos_cap) return 0;
  }
  return 1;
}

static int hook_run_locked(const uint16_t *src, int src_stride,
                           const uint16_t *ref, int ref_stride, int width,
                           int height, unsigned int *sad) {
  const size_t n = (size_t)width * height;
  if (!ensure_caps_locked(n, n, 1)) return 0;
  pack_block(g_hook.src_copy, src, src_stride, width, height);
  pack_block(g_hook.ref_copy, ref, ref_stride, width, height);

  char err[AVM_GPU_CUDA_ERR_LEN];
  if (avm_gpu_cuda_sad_set_planes_ref(g_hook.ctx, g_hook.sad, g_hook.src_copy,
                                      width, height, g_hook.ref_copy, width,
                                      height, err) != 0) {
    return 0;
  }
  const avm_gpu_cuda_sad_pos pos = { 0, 0 };
  const uint32_t *cost = NULL;
  if (avm_gpu_cuda_sad_run_mapped(g_hook.ctx, g_hook.sad, &pos, 1, width,
                                  height, &cost, err) != 0) {
    return 0;
  }
  *sad = cost[0];
  g_hook.blocks++;
  g_hook.dispatches++;
  return 1;
}

static int hook_multi_locked(const uint16_t *src, int src_stride,
                             const uint16_t *const *ref_ptrs, int ref_stride,
                             int width, int height, int n,
                             unsigned int *sad) {
  static int timing_on = -1;
  if (timing_on < 0) timing_on = getenv("AV2_GPU_CUDA_TIMING") != NULL;
  const double tp0 = timing_on ? now_us() : 0.0;
  const size_t block = (size_t)width * height;
  const size_t ref_need = block * (size_t)n;
  if (!ensure_caps_locked(block, ref_need, (size_t)n)) return 0;
  if ((size_t)n > g_hook.idx_cap) {
    int *mi = realloc(g_hook.miss_idx, (size_t)n * sizeof(*mi));
    uint64_t *mk = realloc(g_hook.miss_key, (size_t)n * sizeof(*mk));
    uint32_t *mc = realloc(g_hook.miss_check, (size_t)n * sizeof(*mc));
    uint32_t *mo = realloc(g_hook.miss_cost, (size_t)n * sizeof(*mo));
    if (!mi || !mk || !mc || !mo) return 0;
    g_hook.miss_idx = mi;
    g_hook.miss_key = mk;
    g_hook.miss_check = mc;
    g_hook.miss_cost = mo;
    g_hook.idx_cap = (size_t)n;
  }
  if (getenv("AV2_GPU_SAD_TRACE"))
    fprintf(stderr, "multi: n %d block %zu refneed %zu memo %d\n", n, block,
            ref_need, g_hook.memo_on);
  /* The packed request buffer, memo or not. */
  if (ref_need > g_hook.miss_cap) {
    uint16_t *p2 = realloc(g_hook.miss_ref, ref_need * sizeof(uint16_t));
    if (!p2) return 0;
    g_hook.miss_ref = p2;
    g_hook.miss_cap = ref_need;
  }
  pack_block(g_hook.src_copy, src, src_stride, width, height);

  /* The memo is filled from the copies the seam makes anyway: a repeated
   * (source block, reference block, shape) is answered here instead of with a
   * host-to-device round trip, which costs ~60 us. */
  int *miss = g_hook.miss_idx;
  int n_miss = 0;
  uint64_t *keys = g_hook.miss_key;
  uint32_t *checks = g_hook.miss_check;
  uint64_t src_hash = 0;
  uint32_t src_check = 0;
  if (g_hook.memo_on) {
    src_hash =
        sad_hash(0xcbf29ce484222325ull, g_hook.src_copy, block, &src_check);
  }
  for (int i = 0; i < n; i++) {
    if (!ref_ptrs[i]) {
      sad[i] = 0;
      continue;
    }
    int hit = 0;
    if (g_hook.memo_on) {
      /* Hashed straight from the caller's plane: packing every candidate
       * before hashing cost 34 GB of memcpy on a ten-frame 640x360 encode. */
      uint32_t check = src_check;
      uint64_t key = sad_hash_strided(ref_ptrs[i], ref_stride, width, height,
                                      &check);
      key = (key ^ src_hash ^ (uint64_t)(uint32_t)width ^
             ((uint64_t)(uint32_t)height << 32)) *
            0x100000001b3ull;
      sad_memo_entry *slot = &g_memo[key & (SAD_MEMO_SIZE - 1)];
      if (slot->key == key && slot->check == check && slot->w == width &&
          slot->h == height) {
        sad[i] = slot->sad;
        g_hook.memo_hits++;
        hit = 1;
      } else {
        g_hook.memo_misses++;
        keys[i] = key;
        checks[i] = check;
      }
    }
    if (!hit) {
      miss[n_miss] = i;
      pack_block(g_hook.miss_ref + block * (size_t)n_miss, ref_ptrs[i],
                 ref_stride, width, height);
      n_miss++;
    }
  }
  g_hook.blocks += (unsigned long)n;
  if (getenv("AV2_GPU_SAD_TRACE"))
    fprintf(stderr, "multi: hits %d misses %d\n", n - n_miss, n_miss);
  if (n_miss == 0) return 1;

  char err[AVM_GPU_CUDA_ERR_LEN];
  /* The dense buffers the seam already packed are handed over as they are:
   * copying them into the module's own planes cost two memcpys per dispatch. */
  if (avm_gpu_cuda_sad_set_planes_ref(g_hook.ctx, g_hook.sad, g_hook.src_copy,
                                      width, height, g_hook.miss_ref, width,
                                      height * n_miss, err) != 0) {
    return 0;
  }
  for (int j = 0; j < n_miss; j++) {
    g_hook.pos[j].src_off = 0;
    g_hook.pos[j].ref_off = (uint32_t)(block * (size_t)j);
  }
  if (timing_on) t_pack_us += now_us() - tp0;
  const uint32_t *costs = NULL;
  const double tc0 = timing_on ? now_us() : 0.0;
  const int rc = avm_gpu_cuda_sad_run_mapped(g_hook.ctx, g_hook.sad, g_hook.pos,
                                             n_miss, width, height, &costs,
                                             err);
  if (timing_on) {
    t_call_us += now_us() - tc0;
    if (n_split++ == 0) atexit(print_split);
  }
  if (rc != 0) {
    if (getenv("AV2_GPU_SAD_TRACE"))
      fprintf(stderr, "multi: batch failed: %s\n", err);
    return 0;
  }
  g_hook.dispatches++;
  for (int j = 0; j < n_miss; j++) {
    const int i = miss[j];
    sad[i] = costs[j];
    if (g_hook.memo_on) {
      sad_memo_entry *slot = &g_memo[keys[i] & (SAD_MEMO_SIZE - 1)];
      slot->key = keys[i];
      slot->check = checks[i];
      slot->w = width;
      slot->h = height;
      slot->sad = costs[j];
    }
  }
  return 1;
}

int avm_gpu_hook_sad(const uint16_t *src, int src_stride, const uint16_t *ref,
                     int ref_stride, int width, int height,
                     unsigned int *sad) {
  if (!src || !ref || !sad) return 0;
  if (width <= 0 || height <= 0 || width > HOOK_MAX_BLOCK ||
      height > HOOK_MAX_BLOCK) {
    return 0;
  }
  /* Lock-free decline; hook_init_locked() runs only on a call that passes. */
  if (g_active && width * height < g_min_area) return 0;
  pthread_mutex_lock(&g_lock);
  int handled = 0;
  if (hook_init_locked() && width * height >= g_hook.min_area &&
      (g_hook.mode == HOOK_MODE_SINGLE || g_hook.mode == HOOK_MODE_ALL)) {
    handled = hook_run_locked(src, src_stride, ref, ref_stride, width, height,
                              sad);
  }
  pthread_mutex_unlock(&g_lock);
  return handled;
}

int avm_gpu_hook_sad_multi(const uint16_t *src, int src_stride,
                           const uint16_t *const *ref_ptrs, int ref_stride,
                           int width, int height, int n, unsigned int *sad) {
  if (!src || !ref_ptrs || !sad) return 0;
  if (width <= 0 || height <= 0 || width > HOOK_MAX_BLOCK ||
      height > HOOK_MAX_BLOCK || n <= 0 || n > HOOK_MAX_BATCH) {
    return 0;
  }
  if (g_active && width * height < g_min_area) return 0;
  pthread_mutex_lock(&g_lock);
  int handled = 0;
  if (hook_init_locked() && width * height >= g_hook.min_area &&
      (g_hook.mode == HOOK_MODE_BATCH || g_hook.mode == HOOK_MODE_ALL)) {
    handled = hook_multi_locked(src, src_stride, ref_ptrs, ref_stride, width,
                                height, n, sad);
  }
  pthread_mutex_unlock(&g_lock);
  return handled;
}

/* Two plain loads after the first call: the search asks this once per search
 * (454k times on a 10-frame 640x360 encode) and skips its whole GPU bookkeeping
 * when the answer is no. The probe matters: the seam is only ever initialised
 * from a call that gets this far, so the search's first question is also the
 * hook's init point (it used to be the unconditional batch call from the step
 * loop, which the search now makes only when this says yes). */
static void hook_probe(void) {
  if (__atomic_load_n(&g_probed, __ATOMIC_ACQUIRE)) return;
  pthread_mutex_lock(&g_lock);
  hook_init_locked();
  pthread_mutex_unlock(&g_lock);
  __atomic_store_n(&g_probed, 1, __ATOMIC_RELEASE);
}

static int hook_wants(int width, int height) {
  hook_probe();
  return g_active && width * height >= g_min_area;
}

int avm_gpu_hook_sad_wants(int width, int height) {
  return hook_wants(width, height);
}

int avm_gpu_hook_search_enabled(void) {
  hook_probe();
  return g_search;
}

/* The CUDA kernel holds its planes on the device per call, so the residency
 * scope only has to report that a resident source is in effect. */
void avm_gpu_hook_sad_scope_begin(void) {
  pthread_mutex_lock(&g_lock);
  if (hook_init_locked()) g_hook.scope = 1;
  pthread_mutex_unlock(&g_lock);
}

void avm_gpu_hook_sad_scope_end(void) {
  pthread_mutex_lock(&g_lock);
  g_hook.scope = 0;
  g_hook.resident_src = NULL;
  pthread_mutex_unlock(&g_lock);
}

int avm_gpu_hook_search(const uint16_t *src, int src_stride, const uint16_t *ref,
                        int ref_stride, int bw, int bh, int col_min,
                        int col_max, int row_min, int row_max, int *best_col,
                        int *best_row, unsigned int *best_sad) {
  if (!src || !ref || !best_col || !best_row || !best_sad) return 0;
  /* Opt-in: the answer comes from a different trajectory than the CPU diamond,
   * so this never runs under the bit-exact default. */
  if (!g_search) return 0;
  if (bw <= 0 || bh <= 0 || bw > HOOK_MAX_BLOCK || bh > HOOK_MAX_BLOCK) return 0;
  if (getenv("AV2_GPU_SEARCH_DEBUG"))
    fprintf(stderr, "search: %dx%d box [%d..%d]x[%d..%d]\n", bw, bh, col_min,
            col_max, row_min, row_max);

  pthread_mutex_lock(&g_lock);
  int handled = 0;
  char err[AVM_GPU_CUDA_ERR_LEN];
  if (hook_init_locked()) {
    int bx = 0, by = 0;
    uint32_t sad = 0;
    if (avm_gpu_cuda_sad_search(g_hook.ctx, g_hook.sad, src, src_stride, ref,
                                ref_stride, bw, bh, col_min, col_max, row_min,
                                row_max, &bx, &by, &sad, err) == 0) {
      *best_col = bx;
      *best_row = by;
      *best_sad = sad;
      g_hook.blocks++;
      handled = 1;
      if (getenv("AV2_GPU_SEARCH_DEBUG"))
        fprintf(stderr, "search ok %dx%d mv %d,%d sad %u\n", bw, bh, bx, by,
                sad);
    } else if (getenv("AV2_GPU_SEARCH_DEBUG")) {
      fprintf(stderr, "search fallback %dx%d: %s\n", bw, bh, err);
    }
  }
  pthread_mutex_unlock(&g_lock);
  return handled;
}

/* ---- M2 search queue ----------------------------------------------------
 * One dispatch for N independent full-pel diamond searches (the kernel is
 * avm_gpu_cuda_diamond_multi). The caller hands over dense source blocks, one
 * resident reference span and the site table; the device walks each search's
 * ladder exactly as the CPU does. Returns 0 when the queue priced every search,
 * -1 otherwise (the caller then falls back to its own path per search).
 */
static struct {
  int state;
  avm_gpu_cuda_ctx *ctx;
  avm_gpu_cuda_kernel k;
  avm_gpu_cuda_buf src, ref, pos, sites, row, col, sad;
} g_q;

static int queue_ready(char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (g_q.state) return g_q.state == 2;
  if (avm_gpu_cuda_ctx_create(&g_q.ctx, err) != 0 ||
      avm_gpu_cuda_kernel_load(g_q.ctx, AVM_GPU_CUDA_SAD_PTX_PATH,
                               "avm_gpu_cuda_diamond_multi", &g_q.k,
                               err) != 0) {
    avm_gpu_cuda_ctx_destroy(g_q.ctx);
    g_q.ctx = NULL;
    g_q.state = 1;
    return 0;
  }
  g_q.state = 2;
  return 1;
}

int avm_gpu_hook_search_queue(const uint16_t *src_blocks, int bw, int bh,
                              const uint16_t *ref_span, int ref_stride,
                              int limit_rows, int limit_cols, const int *pos,
                              int n, const int *sites, int steps,
                              int *best_row, int *best_col,
                              unsigned int *best_sad) {
  char err[AVM_GPU_CUDA_ERR_LEN];
  /* AV2_GPU_QUEUE_CPU=1 makes the queue decline, so an encode runs the CPU
   * replica of the same ladder: the md5 of the two builds must be equal. */
  static int cpu_only = -1;
  if (cpu_only < 0) cpu_only = getenv("AV2_GPU_QUEUE_CPU") != NULL;
  if (cpu_only) return -1;
  if (!src_blocks || !ref_span || !pos || !sites || !best_row || !best_col ||
      !best_sad || n <= 0 || n > (1 << 20))
    return -1;
  if (!queue_ready(err)) return -1;
  /* The span must hold every row a priced site can touch: a centre below
   * limit_rows still reads bh rows from it. */
  const int rows_needed = limit_rows + bh;
  const size_t src_bytes = (size_t)bw * (size_t)bh * (size_t)n * 2;
  const size_t ref_bytes = (size_t)ref_stride * (size_t)rows_needed * 2;
  /* The reference is resident: within a search frame the same plane and limits
   * come back thousands of times, and re-uploading it (about half a frame per
   * call) cost 332 s per encode. A new pointer, stride or extent re-uploads. */
  static const uint16_t *span_seen;
  static int stride_seen, rows_seen;
  if (span_seen != ref_span || stride_seen != ref_stride ||
      rows_seen != rows_needed ||
      avm_gpu_cuda_upload(g_q.ctx, src_blocks, src_bytes, &g_q.src, err) != 0 ||
      avm_gpu_cuda_upload(g_q.ctx, ref_span, ref_bytes, &g_q.ref, err) != 0 ||
      avm_gpu_cuda_upload(g_q.ctx, pos, sizeof(int) * 2 * (size_t)n, &g_q.pos,
                          err) != 0 ||
      avm_gpu_cuda_upload(g_q.ctx, sites, sizeof(int) * 8 * (size_t)steps,
                          &g_q.sites, err) != 0)
    return -1;
  span_seen = ref_span;
  stride_seen = ref_stride;
  rows_seen = rows_needed;
  if (avm_gpu_cuda_buf_reserve(g_q.ctx, &g_q.row, sizeof(int) * (size_t)n,
                               err) != 0 ||
      avm_gpu_cuda_buf_reserve(g_q.ctx, &g_q.col, sizeof(int) * (size_t)n,
                               err) != 0 ||
      avm_gpu_cuda_buf_reserve(g_q.ctx, &g_q.sad,
                               sizeof(unsigned int) * (size_t)n, err) != 0)
    return -1;

  typedef struct {
    int bw, bh, ref_stride, steps, count, limit_rows, limit_cols;
  } qp_t;
  const qp_t p = { bw, bh, ref_stride, steps, n, limit_rows, limit_cols };
  CUdeviceptr s = g_q.src.ptr, r = g_q.ref.ptr, po = g_q.pos.ptr,
              si = g_q.sites.ptr, ro = g_q.row.ptr, co = g_q.col.ptr,
              sa = g_q.sad.ptr;
  void *args[] = { &s, &r, &po, &si, &ro, &co, &sa, (void *)&p };
  const unsigned threads = 128; /* 4 warps: one warp per search */
  const unsigned grid = ((unsigned)n + 3u) / 4u;
  if (avm_gpu_cuda_launch_2d(g_q.ctx, &g_q.k, grid, 1, threads, 1, args, 0,
                             err) != 0)
    return -1;
  if (avm_gpu_cuda_download(g_q.ctx, &g_q.row, best_row, sizeof(int) * (size_t)n,
                            err) != 0 ||
      avm_gpu_cuda_download(g_q.ctx, &g_q.col, best_col, sizeof(int) * (size_t)n,
                            err) != 0 ||
      avm_gpu_cuda_download(g_q.ctx, &g_q.sad, best_sad,
                            sizeof(unsigned int) * (size_t)n, err) != 0)
    return -1;
  return 0;
}
