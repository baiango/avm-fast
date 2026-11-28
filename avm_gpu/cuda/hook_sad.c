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

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "avm_gpu/cuda/cuda_ctx.h"
#include "avm_gpu/cuda/cuda_sad.h"

#define HOOK_MAX_BLOCK 256
#define HOOK_MAX_BATCH AVM_GPU_HOOK_MAX_BATCH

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
} hook_state;

static hook_state g_hook;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

static void print_stats(void) {
  if (g_hook.blocks && getenv("AV2_GPU_SAD_STATS")) {
    fprintf(stderr,
            "avm_gpu: %lu SAD blocks in %lu dispatches (%.1f blocks/dispatch)\n",
            g_hook.blocks, g_hook.dispatches,
            (double)g_hook.blocks / (double)(g_hook.dispatches ? g_hook.dispatches
                                                               : 1));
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
  atexit(print_stats);
  fprintf(stderr, "avm_gpu: SAD hook enabled on %s (CUDA)\n",
          avm_gpu_cuda_device_name(g_hook.ctx));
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
  if (avm_gpu_cuda_sad_set_planes(g_hook.ctx, g_hook.sad, g_hook.src_copy,
                                  width, height, g_hook.ref_copy, width, height,
                                  err) != 0) {
    return 0;
  }
  const avm_gpu_cuda_sad_pos pos = { 0, 0 };
  uint32_t cost = 0;
  if (avm_gpu_cuda_sad_run(g_hook.ctx, g_hook.sad, &pos, 1, width, height,
                           &cost, err) != 0) {
    return 0;
  }
  *sad = cost;
  g_hook.blocks++;
  g_hook.dispatches++;
  return 1;
}

static int hook_multi_locked(const uint16_t *src, int src_stride,
                             const uint16_t *const *ref_ptrs, int ref_stride,
                             int width, int height, int n,
                             unsigned int *sad) {
  const size_t block = (size_t)width * height;
  if (!ensure_caps_locked(block, block * (size_t)n, (size_t)n)) return 0;
  pack_block(g_hook.src_copy, src, src_stride, width, height);
  for (int i = 0; i < n; i++) {
    pack_block(g_hook.ref_copy + block * (size_t)i, ref_ptrs[i], ref_stride,
               width, height);
    g_hook.pos[i].src_off = 0;
    g_hook.pos[i].ref_off = (uint32_t)(block * (size_t)i);
  }

  char err[AVM_GPU_CUDA_ERR_LEN];
  if (avm_gpu_cuda_sad_set_planes(g_hook.ctx, g_hook.sad, g_hook.src_copy,
                                  width, height, g_hook.ref_copy, width,
                                  height * n, err) != 0) {
    return 0;
  }
  if (avm_gpu_cuda_sad_run(g_hook.ctx, g_hook.sad, g_hook.pos, n, width,
                           height, sad, err) != 0) {
    return 0;
  }
  g_hook.blocks += (unsigned long)n;
  g_hook.dispatches++;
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
  pthread_mutex_lock(&g_lock);
  int handled = 0;
  if (hook_init_locked() &&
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
  pthread_mutex_lock(&g_lock);
  int handled = 0;
  if (hook_init_locked() &&
      (g_hook.mode == HOOK_MODE_BATCH || g_hook.mode == HOOK_MODE_ALL)) {
    handled = hook_multi_locked(src, src_stride, ref_ptrs, ref_stride, width,
                                height, n, sad);
  }
  pthread_mutex_unlock(&g_lock);
  return handled;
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
