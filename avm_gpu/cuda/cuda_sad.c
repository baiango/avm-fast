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

#include <sys/time.h>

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
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_SAD_PTX_PATH,
                               "avm_gpu_cuda_sad_mapped", &sd->kernel_mapped,
                               err) != 0) {
    avm_gpu_cuda_kernel_free(&sd->kernel);
    avm_gpu_cuda_kernel_free(&sd->kernel_box);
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
  avm_gpu_cuda_kernel_free(&sad->kernel_mapped);
  avm_gpu_cuda_mapped_free(&sad->res);
  avm_gpu_cuda_buf_free(&sad->ctrb);
  avm_gpu_cuda_buf_free(&sad->syncb);
  avm_gpu_cuda_buf_free(&sad->arena);
  if (!sad->planes_borrowed) {
    free(sad->src_host);
    free(sad->ref_host);
  }
  free(sad);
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
  /* Back to owning the buffers: a borrowed pointer must not be realloc'd. */
  if (sad->planes_borrowed) {
    sad->src_host = NULL;
    sad->ref_host = NULL;
    sad->src_cap = sad->ref_cap = 0;
    sad->planes_borrowed = 0;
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

int avm_gpu_cuda_sad_set_planes_ref(avm_gpu_cuda_ctx *ctx,
                                    avm_gpu_cuda_sad *sad, const uint16_t *src,
                                    int src_stride, int src_h,
                                    const uint16_t *ref, int ref_stride,
                                    int ref_h,
                                    char err[AVM_GPU_CUDA_ERR_LEN]) {
  (void)ctx;
  if (!src || !ref || src_stride <= 0 || ref_stride <= 0 || src_h <= 0 ||
      ref_h <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "bad planes");
    return -1;
  }
  if (sad->planes_borrowed) {
    sad->src_host = NULL;
    sad->ref_host = NULL;
    sad->src_cap = sad->ref_cap = 0;
  }
  sad->src_host = (uint16_t *)src;
  sad->ref_host = (uint16_t *)ref;
  sad->src_stride = src_stride;
  sad->ref_stride = ref_stride;
  sad->src_w = src_stride;
  sad->src_h = src_h;
  sad->ref_w = ref_stride;
  sad->ref_h = ref_h;
  sad->planes_borrowed = 1;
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

typedef struct avm_gpu_cuda_sad_mp_params {
  int bw;
  int bh;
  int src_stride;
  int ref_stride;
  int count;
  unsigned int seq;
} avm_gpu_cuda_sad_mp_params;

/* Same request packing as avm_gpu_cuda_sad_run(), differing only in how the
 * results come back: the costs are written into host-mapped memory by the
 * kernel and published with a sequence word, so there is no download. The
 * blocking copy was 22 us of the 38 us fixed cost of every dispatch (measured
 * over 178k dispatches of a forced SAD encode). */
static double now_us(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return (double)tv.tv_sec * 1e6 + (double)tv.tv_usec;
}

/* The poll is the cost the download used to hide: report it under
 * AV2_GPU_CUDA_TIMING so the per-dispatch latency is visible, not inferred. */
static double t_wait_us;
static unsigned long n_wait;
static void print_wait(void) {
  if (!getenv("AV2_GPU_CUDA_TIMING") || !n_wait) return;
  fprintf(stderr,
          "avm_gpu: cuda timing: mapped wait %.0f ms in %lu (%.1f us/call)\n",
          t_wait_us / 1000.0, n_wait, t_wait_us / (double)n_wait);
}

int avm_gpu_cuda_sad_run_mapped(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad,
                                const avm_gpu_cuda_sad_pos *blocks, int n,
                                int bw, int bh, const uint32_t **cost,
                                char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!blocks || !cost || n <= 0 || bw <= 0 || bh <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "bad batch");
    return -1;
  }
  if (!sad->src_host || !sad->ref_host) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "planes not set");
    return -1;
  }
  const size_t src_bytes =
      (size_t)sad->src_stride * (size_t)sad->src_h * sizeof(uint16_t);
  const size_t ref_bytes =
      (size_t)sad->ref_stride * (size_t)sad->ref_h * sizeof(uint16_t);
  const size_t pos_bytes = (size_t)n * 2 * sizeof(int);
  const size_t req_bytes = src_bytes + ref_bytes + pos_bytes;

  /* Results area: the costs, then the sequence word the device publishes.
   * Grow only - the host never writes it between dispatches. The completion
   * counter itself is device memory: the kernel's atomicAdd is an atomic on
   * device memory (the search box does the same), not on host-mapped memory,
   * where atomics are not reliable. Only the final sequence store is mapped. */
  const size_t cost_bytes = (size_t)n * sizeof(uint32_t);
  const size_t done_off = (cost_bytes + 63u) & ~(size_t)63u;
  const size_t want = done_off + 64;
  if (want > sad->res_bytes) {
    avm_gpu_cuda_mapped_free(&sad->res);
    if (avm_gpu_cuda_mapped_create(ctx, want, &sad->res, err) != 0) return -1;
    sad->res_bytes = want;
    sad->res_seq = 0;
  }
  if (!sad->ctrb.ptr) {
    const unsigned int zero = 0u;
    if (avm_gpu_cuda_buf_reserve(ctx, &sad->ctrb, sizeof(zero), err) != 0)
      return -1;
    if (avm_gpu_cuda_upload(ctx, &zero, sizeof(zero), &sad->ctrb, err) != 0)
      return -1;
  }

  avm_gpu_cuda_buf *arena = &sad->arena;
  if (req_bytes > sad->arena_cap) {
    if (avm_gpu_cuda_buf_reserve(ctx, arena, req_bytes, err) != 0) return -1;
    sad->arena_cap = req_bytes;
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
  if (avm_gpu_cuda_upload(ctx, stage, req_bytes, arena, err) != 0) return -1;

  CUdeviceptr src_d = arena->ptr;
  CUdeviceptr ref_d = arena->ptr + src_bytes;
  CUdeviceptr pos_d = arena->ptr + src_bytes + ref_bytes;
  CUdeviceptr cost_d = sad->res.dev;
  CUdeviceptr ctr_d = sad->ctrb.ptr;
  CUdeviceptr done_d = sad->res.dev + done_off;
  avm_gpu_cuda_sad_mp_params mp = { bw,          bh,
                                    sad->src_stride, sad->ref_stride,
                                    n,           ++sad->res_seq };
  void *args[] = { &src_d, &ref_d,  &pos_d,  &cost_d,
                   &ctr_d, &done_d, (void *)&mp };
  const unsigned threads = 128;
  const unsigned grid = ((unsigned)n + threads - 1u) / threads;
  if (avm_gpu_cuda_launch_2d(ctx, &sad->kernel_mapped, grid, 1, threads, 1,
                             args, 0, err) != 0)
    return -1;

  volatile unsigned int *done =
      (volatile unsigned int *)((char *)sad->res.host + done_off);
  const unsigned int seq = mp.seq;
  static int timing_on = -1;
  if (timing_on < 0) timing_on = getenv("AV2_GPU_CUDA_TIMING") != NULL;
  const double wait_t0 = timing_on ? now_us() : 0.0;
  for (unsigned spins = 0;; spins++) {
    if (*done == seq) break;
    if (spins == (1u << 22)) {
      /* Wedged or lost launch: order against the device and read once more,
       * so a failure is reported instead of spun on. */
      if (avm_gpu_cuda_sync(ctx, err) != 0) return -1;
      if (*done != seq) {
        /* Leave the counter clean for the next dispatch: a stale count would
         * make every later batch wait for a completion that cannot arrive. */
        const unsigned int zero = 0u;
        char rerr[AVM_GPU_CUDA_ERR_LEN];
        (void)avm_gpu_cuda_upload(ctx, &zero, sizeof(zero), &sad->ctrb, rerr);
        snprintf(err, AVM_GPU_CUDA_ERR_LEN, "batch did not complete");
        return -1;
      }
      break;
    }
  }
  if (timing_on) {
    t_wait_us += now_us() - wait_t0;
    if (n_wait++ == 0) atexit(print_wait);
  }
  *cost = (const uint32_t *)sad->res.host;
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
