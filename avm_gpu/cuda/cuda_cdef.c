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

#include "avm_gpu/cuda/cuda_cdef.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef AVM_GPU_CUDA_CDEF_PTX_PATH
#error "AVM_GPU_CUDA_CDEF_PTX_PATH must be set by the build"
#endif

#define CDEF_VERY_LARGE_VALUE 0x4000

typedef struct avm_gpu_cuda_cdef_params {
  int stride;
  int i0;
  int j0;
  int w;
  int h;
  int dir;
  int pri_strength;
  int sec_strength;
  int pri_damping;
  int sec_damping;
  int coeff_shift;
  int enable_pri;
  int enable_sec;
  int very_large;
  int dstride;
} avm_gpu_cuda_cdef_params;

int avm_gpu_cuda_cdef_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_cdef **out,
                             char err[AVM_GPU_CUDA_ERR_LEN]) {
  *out = NULL;
  avm_gpu_cuda_cdef *cd = calloc(1, sizeof(*cd));
  if (!cd) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_CDEF_PTX_PATH,
                               "avm_gpu_cuda_cdef", &cd->kernel, err) != 0) {
    free(cd);
    return -1;
  }
  *out = cd;
  return 0;
}

void avm_gpu_cuda_cdef_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_cdef *cdef) {
  (void)ctx;
  if (!cdef) return;
  avm_gpu_cuda_kernel_free(&cdef->kernel);
  avm_gpu_cuda_buf_free(&cdef->in);
  avm_gpu_cuda_buf_free(&cdef->out);
  free(cdef);
}

int avm_gpu_cuda_cdef_filter16(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_cdef *cdef, const uint16_t *in,
    int in_rows, int stride, int i0, int j0, int w, int h, int dir,
    int pri_strength, int sec_strength, int pri_damping, int sec_damping,
    int coeff_shift, int enable_pri, int enable_sec, uint16_t *dst,
    int dstride, char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!in || !dst || stride <= 0 || dstride <= 0 || w <= 0 || h <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "bad block");
    return -1;
  }
  if (i0 < 0 || j0 < 0 || i0 + h > in_rows) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "block outside the buffer");
    return -1;
  }
  const size_t in_bytes = (size_t)stride * (size_t)in_rows * sizeof(uint16_t);
  if (avm_gpu_cuda_upload(ctx, in, in_bytes, &cdef->in, err) != 0) return -1;
  const size_t out_bytes = (size_t)dstride * (size_t)h * sizeof(uint16_t);
  if (avm_gpu_cuda_buf_reserve(ctx, &cdef->out, out_bytes, err) != 0) return -1;

  const avm_gpu_cuda_cdef_params p = {
    stride, i0,          j0,       w,
    h,      dir,         pri_strength, sec_strength,
    pri_damping, sec_damping, coeff_shift, enable_pri,
    enable_sec, CDEF_VERY_LARGE_VALUE, dstride
  };
  CUdeviceptr ind = cdef->in.ptr, outd = cdef->out.ptr;
  void *args[] = { &ind, &outd, (void *)&p };
  const unsigned bx = 8, by = 8;
  const unsigned gx = (unsigned)((w + (int)bx - 1) / (int)bx);
  const unsigned gy = (unsigned)((h + (int)by - 1) / (int)by);
  /* A 2D grid needs cuLaunchKernel's gridY; the context helper launches a 1D
   * grid, so fold the second dimension into it. */
  if (avm_gpu_cuda_launch_2d(ctx, &cdef->kernel, gx, gy, bx, by, args, 0, err) !=
      0)
    return -1;
  if (avm_gpu_cuda_download(ctx, &cdef->out, dst,
                            (size_t)dstride * h * sizeof(uint16_t), err) != 0)
    return -1;
  return 0;
}
