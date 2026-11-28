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

#include "avm_gpu/cuda/cuda_sad.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef AVM_GPU_CUDA_SAD_PTX_PATH
#error "AVM_GPU_CUDA_SAD_PTX_PATH must be set by the build"
#endif

typedef struct avm_gpu_cuda_sad_params {
  int bw;
  int bh;
  int src_stride;
  int ref_stride;
  int count;
} avm_gpu_cuda_sad_params;

int avm_gpu_cuda_sad_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad **sad,
                            char err[AVM_GPU_CUDA_ERR_LEN]) {
  *sad = NULL;
  avm_gpu_cuda_sad *sd = calloc(1, sizeof(*sd));
  if (!sd) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_SAD_PTX_PATH, "avm_gpu_cuda_sad",
                               &sd->kernel, err) != 0) {
    free(sd);
    return -1;
  }
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_SAD_PTX_PATH, "avm_gpu_cuda_sad_box",
                               &sd->kernel_box, err) != 0) {
    avm_gpu_cuda_kernel_free(&sd->kernel);
    free(sd);
    return -1;
  }
  *sad = sd;
  return 0;
}

void avm_gpu_cuda_sad_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad) {
  (void)ctx;
  if (!sad) return;
  avm_gpu_cuda_kernel_free(&sad->kernel);
  avm_gpu_cuda_kernel_free(&sad->kernel_box);
  avm_gpu_cuda_buf_free(&sad->syncb);
  avm_gpu_cuda_buf_free(&sad->arena);
  free(sad->src_host);
  free(sad->ref_host);
  free(sad);
}

static void pack_block(uint16_t *dst, const uint16_t *src, int stride, int w,
                       int h) {
  for (int y = 0; y < h; y++) {
    memcpy(dst + (size_t)y * w, src + (size_t)y * stride,
           (size_t)w * sizeof(uint16_t));
  }
}

int avm_gpu_cuda_sad_set_planes(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad,
                                const uint16_t *src, int src_stride,
                                int src_rows, const uint16_t *ref,
                                int ref_stride, int ref_rows,
                                char err[AVM_GPU_CUDA_ERR_LEN]) {
  (void)ctx;
  if (!src || !ref || src_stride <= 0 || ref_stride <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "bad planes");
    return -1;
  }
  /* Cached, not uploaded: the batch copy carries them. */
  const size_t src_n = (size_t)src_stride * (size_t)src_rows;
  const size_t ref_n = (size_t)ref_stride * (size_t)ref_rows;
  if (src_n > sad->src_cap) {
    uint16_t *p = realloc(sad->src_host, src_n * sizeof(uint16_t));
    if (!p) {
      snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
      return -1;
    }
    sad->src_host = p;
    sad->src_cap = src_n;
  }
  if (ref_n > sad->ref_cap) {
    uint16_t *p = realloc(sad->ref_host, ref_n * sizeof(uint16_t));
    if (!p) {
      snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
      return -1;
    }
    sad->ref_host = p;
    sad->ref_cap = ref_n;
  }
  memcpy(sad->src_host, src, src_n * sizeof(uint16_t));
  memcpy(sad->ref_host, ref, ref_n * sizeof(uint16_t));
  sad->src_stride = src_stride;
  sad->ref_stride = ref_stride;
  sad->src_w = src_stride;
  sad->src_h = src_rows;
  sad->ref_w = ref_stride;
  sad->ref_h = ref_rows;
  return 0;
}

int avm_gpu_cuda_sad_run(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad,
                         const avm_gpu_cuda_sad_pos *blocks, int n, int bw,
                         int bh, uint32_t *cost,
                         char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!blocks || !cost || n <= 0 || bw <= 0 || bh <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "bad batch");
    return -1;
  }
  if (!sad->src_host || !sad->ref_host) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "planes not set");
    return -1;
  }

  /* Request layout: src | refs | pos | cost. */
  /* Only what this batch's planes actually span: the capacity is the largest
   * plane ever seen, and uploading that on every call turned 3 x 7.5 us copies
   * into one 61 us one. */
  const size_t src_bytes =
      (size_t)sad->src_stride * (size_t)sad->src_h * sizeof(uint16_t);
  const size_t ref_bytes =
      (size_t)sad->ref_stride * (size_t)sad->ref_h * sizeof(uint16_t);
  const size_t pos_bytes = (size_t)n * 2 * sizeof(int);
  const size_t cost_bytes = (size_t)n * sizeof(uint32_t);
  const size_t req_bytes = src_bytes + ref_bytes + pos_bytes;
  const size_t arena_bytes = req_bytes + cost_bytes;

  avm_gpu_cuda_buf *arena = &sad->arena;
  if (arena_bytes > sad->arena_cap) {
    if (avm_gpu_cuda_buf_reserve(ctx, arena, arena_bytes, err) != 0) return -1;
    sad->arena_cap = arena_bytes;
  }
  unsigned char *stage = avm_gpu_cuda_stage(ctx, req_bytes, err);
  if (!stage) return -1;
  memcpy(stage, sad->src_host, src_bytes);
  memcpy(stage + src_bytes, sad->ref_host, ref_bytes);
  int *pos = (int *)(stage + src_bytes + ref_bytes);
  for (int i = 0; i < n; i++) {
    pos[2 * i] = (int)blocks[i].src_off;
    pos[2 * i + 1] = (int)blocks[i].ref_off;
  }
  /* One copy for the whole request (it was three pageable copies per batch,
   * 7.5 us each and 3.3 M of them on a 10-frame 640x360 encode). */
  if (avm_gpu_cuda_upload(ctx, stage, req_bytes, arena, err) != 0) return -1;

  const avm_gpu_cuda_sad_params p = { bw, bh, sad->src_stride, sad->ref_stride,
                                      n };
  CUdeviceptr src = arena->ptr;
  CUdeviceptr ref = arena->ptr + src_bytes;
  CUdeviceptr posd = arena->ptr + src_bytes + ref_bytes;
  CUdeviceptr costd = arena->ptr + req_bytes;
  void *args[] = { &src, &ref, &posd, &costd, (void *)&p };
  const unsigned block = 128;
  const unsigned grid = (unsigned)((n + (int)block - 1) / (int)block);
  if (avm_gpu_cuda_launch(ctx, &sad->kernel, grid, block, args, 0, err) != 0)
    return -1;
  avm_gpu_cuda_buf costs = { costd, cost_bytes };
  if (avm_gpu_cuda_download(ctx, &costs, cost, cost_bytes, err) != 0)
    return -1;
  return 0;
}

typedef struct avm_gpu_cuda_sad_box_params {
  int bw;
  int bh;
  int src_stride;
  int ref_stride;
  int nx;
  int ny;
} avm_gpu_cuda_sad_box_params;

/* Host-mapped winner word and the device scratch it is published from. */
static unsigned int *g_flag;
static CUdeviceptr g_flag_dev;
static avm_gpu_cuda_ctx *g_flag_ctx;
static avm_gpu_cuda_mapped g_flag_mem;

static int search_scratch(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad,
                          char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!g_flag || g_flag_ctx != ctx) {
    avm_gpu_cuda_mapped_free(&g_flag_mem);
    if (avm_gpu_cuda_mapped_create(ctx, 64, &g_flag_mem, err) != 0) return -1;
    g_flag = (unsigned int *)g_flag_mem.host;
    g_flag_dev = g_flag_mem.dev;
    g_flag_ctx = ctx;
  }
  if (!sad->syncb.ptr) {
    const unsigned int init[2] = { 0xffffffffu, 0u };
    if (avm_gpu_cuda_buf_reserve(ctx, &sad->syncb, sizeof(init), err) != 0)
      return -1;
    if (avm_gpu_cuda_upload(ctx, init, sizeof(init), &sad->syncb, err) != 0)
      return -1;
  }
  return 0;
}

int avm_gpu_cuda_sad_search(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad,
                            const uint16_t *src, int src_stride,
                            const uint16_t *ref, int ref_stride, int bw,
                            int bh, int left, int right, int top, int bottom,
                            int *best_x, int *best_y, uint32_t *best_sad,
                            char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!src || !ref || !best_x || !best_y || !best_sad) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "bad search request");
    return -1;
  }
  if (bw <= 0 || bh <= 0 || left > right || top > bottom) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "bad search box");
    return -1;
  }
  const int nx = right - left + 1;
  const int ny = bottom - top + 1;
  if ((int64_t)nx * ny > (int64_t)1 << 22) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "search box too large");
    return -1;
  }

  /* One packed request: [window | dense src block | best word]. The window is
   * the reference region the box covers, so the kernel indexes it directly. */
  if (search_scratch(ctx, sad, err) != 0) return -1;

  const size_t box_w = (size_t)nx + (size_t)bw - 1;
  const size_t box_h = (size_t)ny + (size_t)bh - 1;
  const size_t box_n = box_w * box_h;
  const size_t src_n = (size_t)bw * (size_t)bh;
  const size_t req = (box_n + src_n) * sizeof(uint16_t);
  const size_t req_bytes = req;
  unsigned char *stage =
      avm_gpu_cuda_stage(ctx, req_bytes, err);
  if (!stage) return -1;
  uint16_t *win = (uint16_t *)stage;
  for (size_t r = 0; r < box_h; r++) {
    memcpy(win + r * box_w,
           ref + (size_t)top * ref_stride + left + r * (size_t)ref_stride,
           box_w * sizeof(uint16_t));
  }
  uint16_t *src_dense = win + box_n;
  for (int r = 0; r < bh; r++) {
    memcpy(src_dense + (size_t)r * bw, src + (size_t)r * src_stride,
           (size_t)bw * sizeof(uint16_t));
  }
  avm_gpu_cuda_buf *arena = &sad->arena;
  if (req_bytes > sad->arena_cap) {
    if (avm_gpu_cuda_buf_reserve(ctx, arena, req_bytes, err) != 0) return -1;
    sad->arena_cap = req_bytes;
  }
  if (avm_gpu_cuda_upload(ctx, stage, req_bytes, arena, err) != 0) return -1;

  const avm_gpu_cuda_sad_box_params bp = { bw, bh, bw, (int)box_w, nx, ny };
  CUdeviceptr src_d = arena->ptr + box_n * sizeof(uint16_t);
  CUdeviceptr win_d = arena->ptr;
  CUdeviceptr best_w = sad->syncb.ptr;
  CUdeviceptr done_w = sad->syncb.ptr + sizeof(unsigned int);
  CUdeviceptr flag_d = g_flag_dev;
  const int total = nx * ny;
  void *args[] = { &src_d, &win_d, &best_w, &done_w,
                   &flag_d, (void *)&total, (void *)&bp };
  const unsigned bx = 8, by = 8;
  const unsigned gx = (unsigned)((nx + (int)bx - 1) / (int)bx);
  const unsigned gy = (unsigned)((ny + (int)by - 1) / (int)by);
  if (avm_gpu_cuda_launch_2d(ctx, &sad->kernel_box, gx, gy, bx, by, args, 0,
                             err) != 0)
    return -1;
  /* No copy back: the kernel writes the winner into host-mapped memory and the
   * host spins on it (a blocking download costs 9.3 us of the 18.5 us call). */
  volatile unsigned int *flag = g_flag;
  *flag = 0xffffffffu;
  __sync_synchronize();
  unsigned int res = 0xffffffffu;
  for (unsigned spins = 0;; spins++) {
    res = *flag;
    if (res != 0xffffffffu) break;
    if (spins == (1u << 22)) {
      /* Fallback: the launch or the flag is wedged - order against the device
       * and read once more, so a hang is reported, not spun on. */
      if (avm_gpu_cuda_sync(ctx, err) != 0) return -1;
      res = *flag;
      break;
    }
  }
  if (res == 0xffffffffu) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "empty search box");
    return -1;
  }
  const int idx = (int)(res & 0xffffu);
  *best_sad = res >> 16;
  *best_x = left + (idx % nx);
  *best_y = top + (idx / nx);
  return 0;
}
