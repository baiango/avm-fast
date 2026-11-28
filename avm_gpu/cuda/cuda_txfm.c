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

#include "avm_gpu/cuda/cuda_txfm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "avm_gpu/txfm_common.h"

#ifndef AVM_GPU_CUDA_TXFM_PTX_PATH
#error "AVM_GPU_CUDA_TXFM_PTX_PATH must be set by the build"
#endif

typedef struct avm_gpu_cuda_txfm_params {
  int w, h, diff_stride, ds_x, ds_y, shift1, shift2, sqrt2, count, mat_h_off;
  int kind_w, kind_h, scale_w, scale_h, flip_w, flip_h;
} avm_gpu_cuda_txfm_params;

int avm_gpu_cuda_txfm_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_txfm **out,
                             char err[AVM_GPU_CUDA_ERR_LEN]) {
  *out = NULL;
  avm_gpu_cuda_txfm *t = calloc(1, sizeof(*t));
  if (!t) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_TXFM_PTX_PATH,
                               "avm_gpu_cuda_txfm", &t->kernel, err) != 0) {
    free(t);
    return -1;
  }
  *out = t;
  return 0;
}

void avm_gpu_cuda_txfm_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_txfm *t) {
  (void)ctx;
  if (!t) return;
  avm_gpu_cuda_kernel_free(&t->kernel);
  avm_gpu_cuda_buf_free(&t->resi);
  avm_gpu_cuda_buf_free(&t->coef);
  avm_gpu_cuda_buf_free(&t->pos);
  avm_gpu_cuda_buf_free(&t->mat);
  free(t);
}

int avm_gpu_cuda_txfm_fwd(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_txfm *t,
                          const int16_t *resi, int diff_stride,
                          const avm_gpu_cuda_txfm_pos *pos, int n, int tx_w,
                          int tx_h, int shift1, int shift2, int kind_w,
                          int kind_h, int scale_w, int scale_h, int flip_w,
                          int flip_h, const int *mat_w, const int *mat_h,
                          int32_t *coeff, char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (n <= 0) return 0;
  if (!resi || !pos || !coeff || diff_stride <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "invalid arguments");
    return -1;
  }
  if (kind_w < 0 || kind_w > 2 || kind_h < 0 || kind_h > 2) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "unsupported 1D kind");
    return -1;
  }
  if ((kind_w == 2 && !mat_w) || (kind_h == 2 && !mat_h)) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "matrix kind needs a kernel");
    return -1;
  }
  const int w = tx_w > 32 ? 32 : tx_w;
  const int h = tx_h > 32 ? 32 : tx_h;
  const int ds_x = tx_w > 32 ? 1 : 0;
  const int ds_y = tx_h > 32 ? 1 : 0;

  /* The residual is uploaded whole: offsets are in samples, and a 64-length
   * axis reads one sample further out. */
  size_t max_off = 0;
  for (int i = 0; i < n; i++) {
    if (pos[i].resi_off > max_off) max_off = pos[i].resi_off;
  }
  const size_t resi_samples =
      max_off + (size_t)diff_stride * (size_t)((h << ds_y) + 1);
  if (avm_gpu_cuda_upload(ctx, resi, resi_samples * sizeof(int16_t), &t->resi,
                          err) != 0)
    return -1;

  /* Positions travel as (resi_off, coef_off) pairs of uints. */
  uint32_t *p32 = malloc((size_t)n * 2 * sizeof(uint32_t));
  if (!p32) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  for (int i = 0; i < n; i++) {
    p32[2 * i] = pos[i].resi_off;
    p32[2 * i + 1] = pos[i].coef_off;
  }
  const int rc_pos = avm_gpu_cuda_upload(ctx, p32,
                                         (size_t)n * 2 * sizeof(uint32_t),
                                         &t->pos, err);
  free(p32);
  if (rc_pos != 0) return -1;

  const size_t coef_entries = (size_t)n * (size_t)w * (size_t)h;
  if (avm_gpu_cuda_buf_reserve(ctx, &t->coef, coef_entries * sizeof(int32_t),
                               err) != 0)
    return -1;

  const size_t mat_entries = (size_t)w * w + (size_t)h * h;
  int32_t *mat = malloc(mat_entries * sizeof(int32_t));
  if (!mat) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  /* The DCT2 butterflies read the same kernel matrices as the plain product
   * kind, so both are uploaded whenever the caller provides them. */
  memset(mat, 0, mat_entries * sizeof(int32_t));
  if (mat_w) memcpy(mat, mat_w, (size_t)w * w * sizeof(int32_t));
  if (mat_h) memcpy(mat + w * w, mat_h, (size_t)h * h * sizeof(int32_t));
  const int rc_mat = avm_gpu_cuda_upload(ctx, mat,
                                         mat_entries * sizeof(int32_t),
                                         &t->mat, err);
  free(mat);
  if (rc_mat != 0) return -1;

  const avm_gpu_cuda_txfm_params p = {
    w,
    h,
    diff_stride,
    ds_x,
    ds_y,
    shift1,
    shift2,
    (avm_gpu_log2_of(tx_w) + avm_gpu_log2_of(tx_h)) & 1,
    n,
    w * w,
    kind_w,
    kind_h,
    scale_w,
    scale_h,
    flip_w,
    flip_h
  };
  CUdeviceptr res = t->resi.ptr, cd = t->coef.ptr, pd = t->pos.ptr,
              md = t->mat.ptr;
  void *args[] = { &res, &cd, &pd, &md, (void *)&p };
  const unsigned block = 32;
  const unsigned grid = (unsigned)((n + (int)block - 1) / (int)block);
  if (avm_gpu_cuda_launch(ctx, &t->kernel, grid, block, args, 0, err) != 0)
    return -1;

  int32_t *out = malloc(coef_entries * sizeof(int32_t));
  if (!out) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  const int rc_dl = avm_gpu_cuda_download(ctx, &t->coef, out,
                                          coef_entries * sizeof(int32_t), err);
  if (rc_dl == 0) memcpy(coeff, out, coef_entries * sizeof(int32_t));
  free(out);
  return rc_dl;
}
