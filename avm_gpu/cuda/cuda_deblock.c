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

#include "avm_gpu/cuda/cuda_deblock.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef AVM_GPU_CUDA_DEBLOCK_PTX_PATH
#error "AVM_GPU_CUDA_DEBLOCK_PTX_PATH must be set by the build"
#endif

typedef struct avm_gpu_cuda_deblock_params {
  int base;
  int pitch;
  int filt_neg;
  int filt_pos;
  int q_thresh;
  int side_thresh;
  int bd;
  int ll_neg;
  int ll_pos;
  int count;
  int step;
} avm_gpu_cuda_deblock_params;

int avm_gpu_cuda_deblock_create(avm_gpu_cuda_ctx *ctx,
                                avm_gpu_cuda_deblock **out,
                                char err[AVM_GPU_CUDA_ERR_LEN]) {
  *out = NULL;
  avm_gpu_cuda_deblock *db = calloc(1, sizeof(*db));
  if (!db) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_DEBLOCK_PTX_PATH,
                               "avm_gpu_cuda_deblock", &db->kernel, err) != 0) {
    free(db);
    return -1;
  }
  *out = db;
  return 0;
}

void avm_gpu_cuda_deblock_destroy(avm_gpu_cuda_ctx *ctx,
                                  avm_gpu_cuda_deblock *db) {
  (void)ctx;
  if (!db) return;
  avm_gpu_cuda_kernel_free(&db->kernel);
  avm_gpu_cuda_buf_free(&db->img);
  free(db);
}

int avm_gpu_cuda_deblock_generic(avm_gpu_cuda_ctx *ctx,
                                 avm_gpu_cuda_deblock *db,
                                 const uint16_t *plane, int stride, int rows,
                                 int x, int y, int filt_neg, int filt_pos,
                                 int q_thresh, int side_thresh, int bd,
                                 int ll_neg, int ll_pos, int vertical,
                                 uint16_t *out,
                                 char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!plane || !out || stride <= 0 || rows <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "bad plane");
    return -1;
  }
  const size_t bytes = (size_t)stride * (size_t)rows * sizeof(uint16_t);
  if (avm_gpu_cuda_upload(ctx, plane, bytes, &db->img, err) != 0) return -1;

  /* filt_neg == 0 means "no negative side": the kernel uses pitch 1 and the
   * sample pair (s, t) that the C wrapper builds from the same convention. */
  const avm_gpu_cuda_deblock_params p = {
    y * stride + x,
    vertical ? 1 : stride,
    filt_neg,
    filt_pos,
    q_thresh,
    side_thresh,
    bd,
    ll_neg ? 1 : 0,
    ll_pos ? 1 : 0,
    4,
    vertical ? stride : 1
  };
  CUdeviceptr img = db->img.ptr;
  void *args[] = { &img, (void *)&p };
  if (avm_gpu_cuda_launch(ctx, &db->kernel, 1, 1, args, 0, err) != 0) return -1;
  if (avm_gpu_cuda_download(ctx, &db->img, out, bytes, err) != 0) return -1;
  return 0;
}

int avm_gpu_cuda_deblock_window(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_deblock *db,
                                const uint16_t *p, int across_pitch, int step,
                                int filt_neg, int filt_pos, int q_thresh,
                                int side_thresh, int bd, int ll_neg, int ll_pos,
                                uint16_t *out, char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!p || !out || across_pitch <= 0 || step <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "invalid arguments");
    return -1;
  }
  /* The filter reads filt/2+2 samples across the edge and can write the full
   * 8-long positive side; the delta itself reads two further out. Same window
   * and layout as the Vulkan seam: [j][i] with j along the edge. */
  const int wider = filt_neg > 8 ? filt_neg : 8;
  const int reach = wider + 2;
  const int count = 4;
  const int wspan = 2 * reach + 1;
  const size_t samples = (size_t)wspan * count;

  uint16_t *win = malloc(samples * sizeof(*win));
  if (!win) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  for (int j = 0; j < count; j++) {
    for (int i = 0; i < wspan; i++) {
      win[(size_t)j * wspan + i] = p[j * step + (i - reach) * across_pitch];
    }
  }
  if (avm_gpu_cuda_upload(ctx, win, samples * sizeof(*win), &db->img, err) != 0) {
    free(win);
    return -1;
  }

  const avm_gpu_cuda_deblock_params pc = { reach,
                                           1,
                                           filt_neg,
                                           filt_pos,
                                           q_thresh,
                                           side_thresh,
                                           bd,
                                           ll_neg ? 1 : 0,
                                           ll_pos ? 1 : 0,
                                           count,
                                           wspan };
  CUdeviceptr img = db->img.ptr;
  void *args[] = { &img, (void *)&pc };
  int rc = avm_gpu_cuda_launch(ctx, &db->kernel, 1, 1, args, 0, err);
  if (rc == 0 && avm_gpu_cuda_download(ctx, &db->img, win,
                                       samples * sizeof(*win), err) != 0)
    rc = -1;
  if (rc == 0) {
    for (int j = 0; j < count; j++) {
      for (int i = 0; i < wspan; i++) {
        out[j * step + (i - reach) * across_pitch] =
            win[(size_t)j * wspan + i];
      }
    }
  }
  free(win);
  return rc;
}
