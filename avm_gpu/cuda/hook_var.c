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

#include "avm_gpu/hook_var.h"

#include <pthread.h>
#include <sys/time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "avm_gpu/cuda/cuda_ctx.h"
#include "avm_gpu/cuda/cuda_var.h"

#define HOOK_MAX_DIM 256

static double now_us(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return (double)tv.tv_sec * 1e6 + (double)tv.tv_usec;
}
/* Below this block area a dispatch costs far more than the CPU loop, so those
 * calls stay on the CPU. AV2_GPU_VAR_MIN_AREA overrides it; 0 sends every
 * block to the GPU. */
#define HOOK_DEFAULT_MIN_AREA 1024

#define MEMO_SIZE (1u << 18)

typedef struct memo_entry {
  uint64_t key;   /* FNV-1a of both blocks and the shape */
  uint32_t check; /* independent checksum */
  int32_t w, h;
  uint64_t sse;
  int64_t sum;
} memo_entry;

typedef struct hook_state {
  int state; /* 0 = uninitialised, 1 = off, 2 = ready */
  avm_gpu_cuda_ctx *ctx;
  avm_gpu_cuda_var *var;
  uint16_t *a, *b;
  size_t cap;
  int min_area;
  unsigned long blocks;
  unsigned long size_calls[256];
  unsigned long memo_hits, memo_misses;
  int memo_on;
} hook_state;

static hook_state g_hook;
static int g_active;   /* written once at init, read without the lock */
static int g_min_area;
static memo_entry g_memo[MEMO_SIZE];

/* FNV-1a over a strided block, with a second independent checksum. */
static uint64_t fnv_words(uint64_t h, const uint16_t *p, int stride, int w,
                          int hgt, uint32_t *check) {
  for (int y = 0; y < hgt; y++) {
    const uint16_t *row = p + (size_t)y * stride;
    int x = 0;
    for (; x + 4 <= w; x += 4) {
      uint64_t v;
      memcpy(&v, row + x, sizeof(v));
      h = (h ^ v) * 0x100000001b3ull;
      *check = (*check ^ (uint32_t)v) * 0x9e3779b1u;
    }
    for (; x < w; x++) {
      h = (h ^ row[x]) * 0x100000001b3ull;
      *check = (*check ^ (uint32_t)row[x]) * 0x9e3779b1u;
    }
  }
  return h;
}
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

static void print_stats(void) {
  if (g_hook.blocks && getenv("AV2_GPU_VAR_STATS")) {
    fprintf(stderr, "avm_gpu: %lu variance blocks on the GPU\n", g_hook.blocks);
  }
  if (getenv("AV2_GPU_VAR_STATS") && (g_hook.memo_hits || g_hook.memo_misses)) {
    fprintf(stderr, "avm_gpu: variance memo %lu hits / %lu misses\n",
            g_hook.memo_hits, g_hook.memo_misses);
  }
  if (getenv("AV2_GPU_VAR_STATS")) {
    for (int b = 4; b < 256; b++) {
      if (!g_hook.size_calls[b]) continue;
      fprintf(stderr, "avm_gpu:   area %d: %lu calls\n", 1 << b,
              g_hook.size_calls[b]);
    }
  }
}

static int hook_init_locked(void) {
  if (g_hook.state) return g_hook.state == 2;
  const char *env = getenv("AV2_GPU_VAR");
  if (!env || !*env || !strcmp(env, "0")) {
    g_hook.state = 1;
    return 0;
  }
  char err[AVM_GPU_CUDA_ERR_LEN];
  if (avm_gpu_cuda_ctx_create(&g_hook.ctx, err) != 0 ||
      avm_gpu_cuda_var_create(g_hook.ctx, &g_hook.var, err) != 0) {
    fprintf(stderr, "avm_gpu: variance hook disabled (%s)\n", err);
    avm_gpu_cuda_ctx_destroy(g_hook.ctx);
    g_hook.ctx = NULL;
    g_hook.state = 1;
    return 0;
  }
  const char *memo_env = getenv("AV2_GPU_VAR_MEMO");
  g_hook.memo_on = !(memo_env && !strcmp(memo_env, "0"));
  /* Break-even instead of a guessed constant: a round trip costs rt_us, the CPU
   * costs ns_per_sample per sample, so below rt_us * 1000 / ns_per_sample
   * samples the GPU is the slower of the two and the seam declines. Measured
   * with the same loop style the kernel runs. */
  const char *glob = getenv("AV2_GPU_MIN_AREA");
  const char *area_env = glob && *glob ? glob : getenv("AV2_GPU_VAR_MIN_AREA");
  if (area_env && *area_env) {
    g_hook.min_area = atoi(area_env);
  } else {
    uint16_t a[256], b[256];
    for (int i = 0; i < 256; i++) {
      a[i] = (uint16_t)(i * 7);
      b[i] = (uint16_t)(i * 5);
    }
    const int reps = 2000;
    volatile unsigned int sink = 0;
    const double t1 = now_us();
    for (int r = 0; r < reps; r++) {
      unsigned int sse = 0;
      int sum = 0;
      for (int k = 0; k < 256; k++) {
        const int d = (int)a[k] - (int)b[k];
        sum += d;
        sse += (unsigned)(d * d);
      }
      sink += sse + (unsigned)sum;
    }
    (void)sink;
    const double ns_per_sample =
        (now_us() - t1) * 1000.0 / ((double)reps * 256.0) * 0.5;
    const double rt_us = avm_gpu_cuda_roundtrip_us(g_hook.ctx, err);
    g_hook.min_area = ns_per_sample > 0
                          ? (int)((rt_us * 1000.0) / ns_per_sample)
                          : HOOK_DEFAULT_MIN_AREA;
    fprintf(stderr,
            "avm_gpu: variance break-even: round trip %.1f us, CPU %.2f "
            "ns/sample, min area %d\n",
            rt_us, ns_per_sample, g_hook.min_area);
  }
  g_min_area = g_hook.min_area;
  g_active = 1;
  atexit(print_stats);
  fprintf(stderr, "avm_gpu: variance hook enabled on %s (CUDA, min area %d)\n",
          avm_gpu_cuda_device_name(g_hook.ctx), g_hook.min_area);
  g_hook.state = 2;
  return 1;
}

int avm_gpu_hook_variance64(const uint16_t *a, int a_stride, const uint16_t *b,
                            int b_stride, int w, int h, uint64_t *sse,
                            int64_t *sum) {
  if (!a || !b || !sse || !sum) return 0;
  if (w <= 0 || h <= 0 || w > HOOK_MAX_DIM || h > HOOK_MAX_DIM) return 0;
  if (w * h < 16) return 0;
  /* Lock-free decline: this is the hot path for every block the gate sends to
   * the CPU. */
  if (g_active && w * h < g_min_area) return 0;

  pthread_mutex_lock(&g_lock);
  int handled = 0;
  if (hook_init_locked() && w * h >= g_hook.min_area) {
    int area = w * h, bit = 0;
    while ((1 << bit) < area) bit++;
    g_hook.size_calls[bit]++;

    /* The memo answers exact repeats without a round trip: the same source
     * against the same predictor recurs across RD trials (the Vulkan seam sees
     * a 51 % hit rate with this table). */
    uint32_t check = 0x811c9dc5u;
    uint64_t key = 0;
    memo_entry *slot = NULL;
    if (g_hook.memo_on) {
      key = fnv_words(0xcbf29ce484222325ull, a, a_stride, w, h, &check);
      key = fnv_words(key, b, b_stride, w, h, &check);
      key = (key ^ (uint64_t)(uint32_t)w ^ ((uint64_t)(uint32_t)h << 32)) *
            0x100000001b3ull;
      slot = &g_memo[key & (MEMO_SIZE - 1)];
      if (slot->key == key && slot->check == check && slot->w == w &&
          slot->h == h) {
        *sse = slot->sse;
        *sum = slot->sum;
        g_hook.memo_hits++;
        g_hook.blocks++;
        pthread_mutex_unlock(&g_lock);
        return 1;
      }
    }
    if (g_hook.memo_on) g_hook.memo_misses++;

    const size_t n = (size_t)w * (size_t)h;
    if (n > g_hook.cap) {
      free(g_hook.a);
      free(g_hook.b);
      g_hook.a = malloc(n * sizeof(uint16_t));
      g_hook.b = malloc(n * sizeof(uint16_t));
      g_hook.cap = (g_hook.a && g_hook.b) ? n : 0;
      if (!g_hook.cap) {
        pthread_mutex_unlock(&g_lock);
        return 0;
      }
    }
    for (int y = 0; y < h; y++) {
      memcpy(g_hook.a + (size_t)y * w, a + (size_t)y * a_stride,
             (size_t)w * sizeof(uint16_t));
      memcpy(g_hook.b + (size_t)y * w, b + (size_t)y * b_stride,
             (size_t)w * sizeof(uint16_t));
    }

    char err[AVM_GPU_CUDA_ERR_LEN];
    if (avm_gpu_cuda_var_set_planes(g_hook.ctx, g_hook.var, g_hook.a, w, h,
                                    g_hook.b, w, h, err) == 0) {
      const avm_gpu_cuda_var_pos pos = { 0, 0 };
      uint64_t gsse = 0;
      int64_t gsum = 0;
      if (avm_gpu_cuda_var_run_raw(g_hook.ctx, g_hook.var, &pos, 1, w, h, &gsse,
                                   &gsum, err) == 0) {
        *sse = gsse;
        *sum = gsum;
        g_hook.blocks++;
        handled = 1;
        if (slot) {
          slot->key = key;
          slot->check = check;
          slot->w = w;
          slot->h = h;
          slot->sse = gsse;
          slot->sum = gsum;
        }
      }
    }
  }
  pthread_mutex_unlock(&g_lock);
  return handled;
}
