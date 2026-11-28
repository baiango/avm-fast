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
  *sad = sd;
  return 0;
}

void avm_gpu_cuda_sad_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad) {
  (void)ctx;
  if (!sad) return;
  avm_gpu_cuda_kernel_free(&sad->kernel);
  avm_gpu_cuda_buf_free(&sad->src);
  avm_gpu_cuda_buf_free(&sad->ref);
  avm_gpu_cuda_buf_free(&sad->pos);
  avm_gpu_cuda_buf_free(&sad->cost);
  free(sad);
}

int avm_gpu_cuda_sad_set_planes(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad,
                                const uint16_t *src, int src_stride,
                                int src_rows, const uint16_t *ref,
                                int ref_stride, int ref_rows,
                                char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!src || !ref || src_stride <= 0 || ref_stride <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "bad planes");
    return -1;
  }
  /* The kernel indexes src[off + y * stride + x], so the plane must be
   * uploaded as a dense image of stride * rows samples. */
  if (avm_gpu_cuda_upload(ctx, src,
                          (size_t)src_stride * src_rows * sizeof(uint16_t),
                          &sad->src, err) != 0)
    return -1;
  if (avm_gpu_cuda_upload(ctx, ref,
                          (size_t)ref_stride * ref_rows * sizeof(uint16_t),
                          &sad->ref, err) != 0)
    return -1;
  sad->src_stride = src_stride;
  sad->ref_stride = ref_stride;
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
  if (!sad->src.ptr || !sad->ref.ptr) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "planes not set");
    return -1;
  }
  /* The kernel takes (src_off, ref_off) as adjacent ints. */
  int *pos = malloc((size_t)n * 2 * sizeof(int));
  if (!pos) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  for (int i = 0; i < n; i++) {
    pos[2 * i] = (int)blocks[i].src_off;
    pos[2 * i + 1] = (int)blocks[i].ref_off;
  }
  size_t bytes = (size_t)n * sizeof(int) * 2;
  if (bytes > sad->pos_cap) {
    if (avm_gpu_cuda_buf_reserve(ctx, &sad->pos, bytes, err) != 0) {
      free(pos);
      return -1;
    }
    sad->pos_cap = bytes;
  }
  if (avm_gpu_cuda_upload(ctx, pos, bytes, &sad->pos, err) != 0) {
    free(pos);
    return -1;
  }
  free(pos);

  const size_t cost_bytes = (size_t)n * sizeof(uint32_t);
  if (cost_bytes > sad->cost_cap) {
    if (avm_gpu_cuda_buf_reserve(ctx, &sad->cost, cost_bytes, err) != 0)
      return -1;
    sad->cost_cap = cost_bytes;
  }

  const avm_gpu_cuda_sad_params p = { bw, bh, sad->src_stride,
                                      sad->ref_stride, n };
  CUdeviceptr src = sad->src.ptr, ref = sad->ref.ptr, posd = sad->pos.ptr,
              costd = sad->cost.ptr;
  void *args[] = { &src, &ref, &posd, &costd, &p };
  const unsigned block = 128;
  const unsigned grid = (unsigned)((n + (int)block - 1) / (int)block);
  if (avm_gpu_cuda_launch(ctx, &sad->kernel, grid, block, args, 0, err) != 0)
    return -1;
  if (avm_gpu_cuda_download(ctx, &sad->cost, cost, cost_bytes, err) != 0)
    return -1;
  return 0;
}
