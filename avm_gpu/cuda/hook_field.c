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

#include "avm_gpu/hook_field.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>

#include "avm_gpu/cuda/cuda_ctx.h"

static double field_now_us(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return (double)tv.tv_sec * 1e6 + (double)tv.tv_usec;
}
static double g_t_up, g_t_launch, g_t_down;
static unsigned long g_n_call;
static void field_timing_report(void) {
  if (!getenv("AV2_GPU_FIELD_TIMING") || !g_n_call) return;
  fprintf(stderr,
          "avm_gpu: field timing: upload %.1f ms, launch %.1f ms, download "
          "%.1f ms in %lu calls\n",
          g_t_up / 1e3, g_t_launch / 1e3, g_t_down / 1e3, g_n_call);
}

#ifndef AVM_GPU_CUDA_FIELD_PTX_PATH
#error "AVM_GPU_CUDA_FIELD_PTX_PATH must point at field.ptx"
#endif

typedef struct {
  int state; /* 0 = untried, 1 = off, 2 = ready */
  avm_gpu_cuda_ctx *ctx;
  avm_gpu_cuda_kernel kernel;
  avm_gpu_cuda_buf src, ref, blocks;
  int src_cap, ref_cap, blocks_cap;
  avm_gpu_cuda_mapped out_map;
  size_t out_map_cap;
} field_state;

static field_state g_field;
static pthread_mutex_t g_field_lock = PTHREAD_MUTEX_INITIALIZER;

static int field_init_locked(char err[AVM_GPU_FIELD_ERR_LEN]) {
  if (g_field.state) return g_field.state == 2;
  if (avm_gpu_cuda_ctx_create(&g_field.ctx, err) != 0) {
    fprintf(stderr, "avm_gpu: field GPU disabled (%s)\n", err);
    g_field.state = 1;
    return 0;
  }
  if (avm_gpu_cuda_kernel_load(g_field.ctx, AVM_GPU_CUDA_FIELD_PTX_PATH,
                               "avm_gpu_cuda_field", &g_field.kernel, err) !=
      0) {
    fprintf(stderr, "avm_gpu: field kernel disabled (%s)\n", err);
    avm_gpu_cuda_ctx_destroy(g_field.ctx);
    g_field.ctx = NULL;
    g_field.state = 1;
    return 0;
  }
  g_field.state = 2;
  atexit(field_timing_report);
  return 1;
}

int avm_gpu_field_fill(const uint16_t *src, int src_stride, const uint16_t *ref,
                       int ref_stride, int frame_w,
                       int frame_h, const avm_gpu_field_block *blocks,
                       int nblocks, int bw, int bh, int sad_skip, int k,
                       avm_gpu_field_result *out,
                       char err[AVM_GPU_FIELD_ERR_LEN]) {
  if (!src || !ref || !blocks || !out || nblocks <= 0 || frame_w <= 0 ||
      frame_h <= 0 || bw <= 0 || bh <= 0)
    return -1;
  if (k < 1) k = 1;
  if (k > AVM_GPU_FIELD_MAX_K) k = AVM_GPU_FIELD_MAX_K;
  pthread_mutex_lock(&g_field_lock);
  if (!field_init_locked(err)) {
    pthread_mutex_unlock(&g_field_lock);
    return -1;
  }

  const size_t src_bytes = (size_t)src_stride * frame_h * sizeof(uint16_t);
  const size_t ref_bytes = (size_t)ref_stride * frame_h * sizeof(uint16_t);
  const size_t blk_bytes = (size_t)nblocks * sizeof(*blocks);
  const size_t out_bytes = (size_t)nblocks * sizeof(*out);
  if ((int)(src_bytes / sizeof(uint16_t)) > g_field.src_cap &&
      avm_gpu_cuda_buf_reserve(g_field.ctx, &g_field.src, src_bytes, err) != 0) {
    pthread_mutex_unlock(&g_field_lock);
    return -1;
  }
  g_field.src_cap = (int)(src_bytes / sizeof(uint16_t));
  if ((int)(ref_bytes / sizeof(uint16_t)) > g_field.ref_cap &&
      avm_gpu_cuda_buf_reserve(g_field.ctx, &g_field.ref, ref_bytes, err) != 0) {
    pthread_mutex_unlock(&g_field_lock);
    return -1;
  }
  g_field.ref_cap = (int)(ref_bytes / sizeof(uint16_t));
  if (out_bytes > g_field.out_map_cap) {
    if (g_field.out_map.host) avm_gpu_cuda_mapped_free(&g_field.out_map);
    if (avm_gpu_cuda_mapped_create(g_field.ctx, out_bytes, &g_field.out_map,
                                   err) != 0) {
      pthread_mutex_unlock(&g_field_lock);
      return -1;
    }
    g_field.out_map_cap = out_bytes;
  }
  if ((int)blk_bytes > g_field.blocks_cap &&
      avm_gpu_cuda_buf_reserve(g_field.ctx, &g_field.blocks, blk_bytes, err) !=
          0) {
    pthread_mutex_unlock(&g_field_lock);
    return -1;
  }
  g_field.blocks_cap = (int)blk_bytes;

  const double tu0 = field_now_us();
  if (avm_gpu_cuda_upload(g_field.ctx, src, src_bytes, &g_field.src, err) != 0 ||
      avm_gpu_cuda_upload(g_field.ctx, ref, ref_bytes, &g_field.ref, err) != 0 ||
      avm_gpu_cuda_upload(g_field.ctx, blocks, blk_bytes, &g_field.blocks, err) !=
          0) {
    pthread_mutex_unlock(&g_field_lock);
    return -1;
  }
  g_t_up += field_now_us() - tu0;

  CUdeviceptr src_p = g_field.src.ptr, ref_p = g_field.ref.ptr,
              blk_p = g_field.blocks.ptr,
              out_p = g_field.out_map.dev;
  void *args[] = { &src_p,       &ref_p, &blk_p,       &nblocks, &frame_w,
                   &frame_h,     &bw,    &bh,          &src_stride,
                   &ref_stride,  &sad_skip, &k,        &out_p };
  /* Four warps per CTA, one warp per block (WARPS_PER_CTA in field.cu). */
  const unsigned threads = 128;
  const unsigned grid = ((unsigned)nblocks + 3u) / 4u;
  const double tl0 = field_now_us();
  if (avm_gpu_cuda_launch(g_field.ctx, &g_field.kernel, grid, threads, args, 0,
                          err) != 0) {
    pthread_mutex_unlock(&g_field_lock);
    return -1;
  }
  g_t_launch += field_now_us() - tl0;
  const double td0 = field_now_us();
  if (avm_gpu_cuda_sync(g_field.ctx, err) != 0) {
    pthread_mutex_unlock(&g_field_lock);
    return -1;
  }
  memcpy(out, g_field.out_map.host, out_bytes);
  g_t_down += field_now_us() - td0;
  g_n_call++;
  pthread_mutex_unlock(&g_field_lock);
  return 0;
}
