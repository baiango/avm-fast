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

#include "avm_gpu/cuda/cuda_intra.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef AVM_GPU_CUDA_INTRA_PTX_PATH
#error "AVM_GPU_CUDA_INTRA_PTX_PATH must be set by the build"
#endif

#define INTRA_EDGE_PAD 4
#define INTRA_MAX_DIM 64

typedef struct avm_gpu_cuda_intra_params {
  int bw;
  int bh;
  int mode;
  int bd;
  int stride;
  int tl;
} avm_gpu_cuda_intra_params;

typedef struct avm_gpu_cuda_intra_dir_params {
  int bw;
  int bh;
  int dx;
  int dy;
  int mrl;
  int stride;
  int mode;
} avm_gpu_cuda_intra_dir_params;

int avm_gpu_cuda_intra_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_intra **out,
                              char err[AVM_GPU_CUDA_ERR_LEN]) {
  *out = NULL;
  avm_gpu_cuda_intra *in = calloc(1, sizeof(*in));
  if (!in) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_INTRA_PTX_PATH,
                               "avm_gpu_cuda_intra", &in->kernel, err) != 0 ||
      avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_INTRA_PTX_PATH,
                               "avm_gpu_cuda_intra_dir", &in->dir_kernel,
                               err) != 0) {
    avm_gpu_cuda_kernel_free(&in->kernel);
    free(in);
    return -1;
  }
  *out = in;
  return 0;
}

void avm_gpu_cuda_intra_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_intra *in) {
  (void)ctx;
  if (!in) return;
  avm_gpu_cuda_kernel_free(&in->kernel);
  avm_gpu_cuda_kernel_free(&in->dir_kernel);
  avm_gpu_cuda_buf_free(&in->above);
  avm_gpu_cuda_buf_free(&in->left);
  avm_gpu_cuda_buf_free(&in->dst);
  free(in->scratch);
  free(in);
}

int avm_gpu_cuda_intra_predict_tl(avm_gpu_cuda_ctx *ctx,
                                  avm_gpu_cuda_intra *in,
                                  const uint16_t *above, const uint16_t *left,
                                  int top_left, int bw, int bh, int mode, int bd,
                                  uint16_t *dst, int stride,
                                  char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (bw <= 0 || bh <= 0 || bw > INTRA_MAX_DIM || bh > INTRA_MAX_DIM) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "unsupported block size %dx%d", bw, bh);
    return -1;
  }
  if (mode < AVM_GPU_CUDA_INTRA_DC || mode > AVM_GPU_CUDA_INTRA_PAETH) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "unsupported intra mode %d", mode);
    return -1;
  }
  /* V needs the above row, H the left column; the DC variants only need the
   * edge the host prepared. Missing edges are filled with the neutral value. */
  if (getenv("AVM_GPU_CUDA_INTRA_TRACE"))
    fprintf(stderr, "  host predict_tl w %d h %d stride %d mode %d bd %d\n", bw,
            bh, stride, mode, bd);
  const uint16_t dummy = (uint16_t)(1 << (bd - 1));
  const int need_above = mode != AVM_GPU_CUDA_INTRA_H &&
                         mode != AVM_GPU_CUDA_INTRA_DC_LEFT &&
                         mode != AVM_GPU_CUDA_INTRA_DC_128;
  const int need_left = mode != AVM_GPU_CUDA_INTRA_V &&
                        mode != AVM_GPU_CUDA_INTRA_DC_TOP &&
                        mode != AVM_GPU_CUDA_INTRA_DC_128;

  /* SMOOTH* also reads above[bw] and left[bh]. */
  uint16_t ab[INTRA_MAX_DIM + 1];
  uint16_t lf[INTRA_MAX_DIM + 1];
  for (int i = 0; i <= bw; i++) ab[i] = need_above ? above[i] : dummy;
  for (int i = 0; i <= bh; i++) lf[i] = need_left ? left[i] : dummy;

  if (avm_gpu_cuda_upload(ctx, ab, (size_t)(bw + 1) * sizeof(*ab), &in->above,
                          err) != 0 ||
      avm_gpu_cuda_upload(ctx, lf, (size_t)(bh + 1) * sizeof(*lf), &in->left,
                          err) != 0)
    return -1;
  const size_t dst_bytes = (size_t)stride * (size_t)bh * sizeof(*dst);
  if (avm_gpu_cuda_buf_reserve(ctx, &in->dst, dst_bytes, err) != 0) return -1;
  if (dst_bytes > in->scratch_cap) {
    uint16_t *p2 = realloc(in->scratch, dst_bytes);
    if (!p2) {
      snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
      return -1;
    }
    in->scratch = p2;
    in->scratch_cap = dst_bytes;
  }

  const avm_gpu_cuda_intra_params p = { bw, bh, mode, bd, stride, top_left };
  CUdeviceptr a = in->above.ptr, l = in->left.ptr, d = in->dst.ptr;
  void *args[] = { &a, &l, &d, (void *)&p };
  const unsigned block = 64;
  const unsigned grid = (unsigned)((bh + (int)block - 1) / (int)block);
  if (avm_gpu_cuda_launch(ctx, &in->kernel, grid, block, args, 0, err) != 0)
    return -1;
  /* Row by row: the caller's buffer only has to hold w samples in each of the
   * bh rows (the tightest layout its stride allows), not stride * bh. */
  const int rc = avm_gpu_cuda_download(ctx, &in->dst, in->scratch, dst_bytes,
                                       err);
  if (rc != 0) return -1;
  for (int y = 0; y < bh; y++) {
    memcpy(dst + (size_t)y * stride, in->scratch + (size_t)y * stride,
           (size_t)bw * sizeof(uint16_t));
  }
  return 0;
}

/* The download lands here first; see the row-wise copy above. */
int avm_gpu_cuda_intra_predict(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_intra *in,
                               const uint16_t *above, const uint16_t *left,
                               int bw, int bh, int mode, int bd,
                               uint16_t *dst, int stride,
                               char err[AVM_GPU_CUDA_ERR_LEN]) {
  return avm_gpu_cuda_intra_predict_tl(ctx, in, above, left, 0, bw, bh, mode,
                                       bd, dst, stride, err);
}

int avm_gpu_cuda_intra_dr_predict(avm_gpu_cuda_ctx *ctx,
                                  avm_gpu_cuda_intra *in,
                                  const uint16_t *above, const uint16_t *left,
                                  int bw, int bh, int zone, int dx, int dy,
                                  int mrl_index, uint16_t *dst, int stride,
                                  char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (bw <= 0 || bh <= 0 || bw > INTRA_MAX_DIM || bh > INTRA_MAX_DIM) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "unsupported block size %dx%d", bw, bh);
    return -1;
  }
  if (zone < 1 || zone > 3) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "unsupported directional zone %d", zone);
    return -1;
  }
  if (mrl_index < 0 || mrl_index > 3) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "unsupported mrl index %d", mrl_index);
    return -1;
  }
  /* The kernel keeps a guard window of INTRA_EDGE_PAD samples before the
   * top-left, like AVM's above_row. */
  const int edge_len = bw + bh + 8 + INTRA_EDGE_PAD;
  uint16_t ab[2 * INTRA_MAX_DIM + 8 + INTRA_EDGE_PAD];
  uint16_t lf[2 * INTRA_MAX_DIM + 8 + INTRA_EDGE_PAD];
  for (int i = 0; i < edge_len; i++) {
    ab[i] = above[i - INTRA_EDGE_PAD];
    lf[i] = left[i - INTRA_EDGE_PAD];
  }
  if (avm_gpu_cuda_upload(ctx, ab, (size_t)edge_len * sizeof(*ab), &in->above,
                          err) != 0 ||
      avm_gpu_cuda_upload(ctx, lf, (size_t)edge_len * sizeof(*lf), &in->left,
                          err) != 0)
    return -1;
  const size_t dst_bytes = (size_t)stride * (size_t)bh * sizeof(*dst);
  if (avm_gpu_cuda_buf_reserve(ctx, &in->dst, dst_bytes, err) != 0) return -1;
  if (dst_bytes > in->scratch_cap) {
    uint16_t *p2 = realloc(in->scratch, dst_bytes);
    if (!p2) {
      snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
      return -1;
    }
    in->scratch = p2;
    in->scratch_cap = dst_bytes;
  }

  const avm_gpu_cuda_intra_dir_params p = { bw,   bh,   dx,     dy,
                                            mrl_index, stride, zone };
  CUdeviceptr a = in->above.ptr, l = in->left.ptr, d = in->dst.ptr;
  void *args[] = { &a, &l, &d, (void *)&p };
  const unsigned bx = 8, by = 8;
  const unsigned gx = (unsigned)((bw + (int)bx - 1) / (int)bx);
  const unsigned gy = (unsigned)((bh + (int)by - 1) / (int)by);
  if (avm_gpu_cuda_launch_2d(ctx, &in->dir_kernel, gx, gy, bx, by, args, 0,
                             err) != 0)
    return -1;
  if (avm_gpu_cuda_download(ctx, &in->dst, dst, dst_bytes, err) != 0) return -1;
  return 0;
}
