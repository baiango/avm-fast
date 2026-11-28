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

#ifndef AVM_AVM_GPU_CUDA_CUDA_INTRA_H_
#define AVM_AVM_GPU_CUDA_CUDA_INTRA_H_

#include <stdint.h>

#include "avm_gpu/cuda/cuda_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum avm_gpu_cuda_intra_mode {
  AVM_GPU_CUDA_INTRA_DC = 0,
  AVM_GPU_CUDA_INTRA_V = 1,
  AVM_GPU_CUDA_INTRA_H = 2,
  AVM_GPU_CUDA_INTRA_DC_LEFT = 3,
  AVM_GPU_CUDA_INTRA_DC_TOP = 4,
  AVM_GPU_CUDA_INTRA_DC_128 = 5,
  AVM_GPU_CUDA_INTRA_SMOOTH = 6,
  AVM_GPU_CUDA_INTRA_SMOOTH_V = 7,
  AVM_GPU_CUDA_INTRA_SMOOTH_H = 8,
  AVM_GPU_CUDA_INTRA_PAETH = 9
} avm_gpu_cuda_intra_mode;

typedef struct avm_gpu_cuda_intra {
  avm_gpu_cuda_kernel kernel;
  avm_gpu_cuda_kernel dir_kernel;
  avm_gpu_cuda_buf above;
  avm_gpu_cuda_buf left;
  avm_gpu_cuda_buf dst;
  uint16_t *scratch; /* download target, copied into the caller's plane */
  size_t scratch_cap;
} avm_gpu_cuda_intra;

int avm_gpu_cuda_intra_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_intra **out,
                              char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_intra_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_intra *in);

/* Non-directional prediction; above has bw+1 samples (corner at [bw]) and left
 * bh+1. top_left is only read by PAETH. */
int avm_gpu_cuda_intra_predict_tl(avm_gpu_cuda_ctx *ctx,
                                 avm_gpu_cuda_intra *in,
                                 const uint16_t *above, const uint16_t *left,
                                 int top_left, int bw, int bh, int mode, int bd,
                                 uint16_t *dst, int stride,
                                 char err[AVM_GPU_CUDA_ERR_LEN]);
int avm_gpu_cuda_intra_predict(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_intra *in,
                               const uint16_t *above, const uint16_t *left,
                               int bw, int bh, int mode, int bd,
                               uint16_t *dst, int stride,
                               char err[AVM_GPU_CUDA_ERR_LEN]);

/* Directional zones 1-3; the edges are the guard-padded rows the reference
 * reads (above[-1] is the top-left, further left is the guard window). */
int avm_gpu_cuda_intra_dr_predict(avm_gpu_cuda_ctx *ctx,
                                  avm_gpu_cuda_intra *in,
                                  const uint16_t *above, const uint16_t *left,
                                  int bw, int bh, int zone, int dx, int dy,
                                  int mrl_index, uint16_t *dst, int stride,
                                  char err[AVM_GPU_CUDA_ERR_LEN]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_CUDA_CUDA_INTRA_H_
