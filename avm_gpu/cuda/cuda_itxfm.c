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

#include "avm_gpu/cuda/cuda_itxfm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "avm_gpu/txfm_common.h"

#ifndef AVM_GPU_CUDA_ITXFM_PTX_PATH
#error "AVM_GPU_CUDA_ITXFM_PTX_PATH must be set by the build"
#endif

typedef struct avm_gpu_cuda_itxfm_params {
  int w, h, bd, stride, count, shift1, shift2, sqrt2, out_w, out_h;
} avm_gpu_cuda_itxfm_params;

int avm_gpu_cuda_itxfm_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_itxfm **out,
                              char err[AVM_GPU_CUDA_ERR_LEN]) {
  *out = NULL;
  avm_gpu_cuda_itxfm *it = calloc(1, sizeof(*it));
  if (!it) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_ITXFM_PTX_PATH,
                               "avm_gpu_cuda_itxfm", &it->kernel, err) != 0) {
    free(it);
    return -1;
  }
  *out = it;
  return 0;
}

void avm_gpu_cuda_itxfm_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_itxfm *it) {
  (void)ctx;
  if (!it) return;
  avm_gpu_cuda_kernel_free(&it->kernel);
  avm_gpu_cuda_buf_free(&it->coef);
  avm_gpu_cuda_buf_free(&it->pos);
  avm_gpu_cuda_buf_free(&it->dst);
  avm_gpu_cuda_buf_free(&it->mat);
  free(it);
}

int avm_gpu_cuda_itxfm_add_tx(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_itxfm *it,
                              const int32_t *coeffs, const uint32_t *dst_off,
                              int n, int tx_w, int tx_h, int bd,
                              const int *mat_w, const int *mat_h,
                              uint16_t *dest, int stride, int rows,
                              char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (n <= 0) return 0;
  if (tx_w < 4 || tx_h < 4 || tx_w > 64 || tx_h > 64 || (tx_w & 3) ||
      (tx_h & 3)) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "unsupported transform size %dx%d",
             tx_w, tx_h);
    return -1;
  }
  if (!coeffs || !dst_off || !dest || stride < tx_w || rows < tx_h) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "invalid arguments");
    return -1;
  }
  const int w = tx_w > 32 ? 32 : tx_w;
  const int h = tx_h > 32 ? 32 : tx_h;
  const size_t coef_per_block = (size_t)tx_w * (size_t)tx_h;

  const size_t coef_bytes = coef_per_block * (size_t)n * sizeof(int32_t);
  if (avm_gpu_cuda_upload(ctx, coeffs, coef_bytes, &it->coef, err) != 0)
    return -1;

  /* The kernel takes (src_off, dst_off) as adjacent uints. */
  uint32_t *pos = malloc((size_t)n * 2 * sizeof(uint32_t));
  if (!pos) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  for (int i = 0; i < n; i++) {
    pos[2 * i] = (uint32_t)((size_t)i * coef_per_block);
    pos[2 * i + 1] = dst_off[i];
  }
  const int rc_pos =
      avm_gpu_cuda_upload(ctx, pos, (size_t)n * 2 * sizeof(uint32_t), &it->pos,
                          err);
  free(pos);
  if (rc_pos != 0) return -1;

  const size_t dst_bytes = (size_t)stride * (size_t)rows * sizeof(uint16_t);
  if (avm_gpu_cuda_upload(ctx, dest, dst_bytes, &it->dst, err) != 0) return -1;

  const size_t mat_entries = (size_t)w * w + (size_t)h * h;
  int32_t *mat = malloc(mat_entries * sizeof(int32_t));
  if (!mat) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  memcpy(mat, mat_w, (size_t)w * w * sizeof(int32_t));
  memcpy(mat + w * w, mat_h, (size_t)h * h * sizeof(int32_t));
  const int rc_mat = avm_gpu_cuda_upload(ctx, mat,
                                         mat_entries * sizeof(int32_t),
                                         &it->mat, err);
  free(mat);
  if (rc_mat != 0) return -1;

  uint32_t s1 = 7, s2 = 10;
  avm_gpu_inv_tx_shift(tx_w, tx_h, &s1, &s2);
  const avm_gpu_cuda_itxfm_params p = {
    w,     h,     bd,        stride,   n,
    (int)s1, (int)s2, avm_gpu_itxfm_sqrt2(tx_w, tx_h), tx_w, tx_h
  };
  CUdeviceptr coef = it->coef.ptr, posd = it->pos.ptr, dst = it->dst.ptr,
              matd = it->mat.ptr;
  void *args[] = { &coef, &posd, &dst, &matd, (void *)&p };
  const unsigned block = 32;
  const unsigned grid = (unsigned)((n + (int)block - 1) / (int)block);
  if (avm_gpu_cuda_launch(ctx, &it->kernel, grid, block, args, 0, err) != 0)
    return -1;
  if (avm_gpu_cuda_download(ctx, &it->dst, dest, dst_bytes, err) != 0) return -1;
  return 0;
}
