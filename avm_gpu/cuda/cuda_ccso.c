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

#include "avm_gpu/cuda/cuda_ccso.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef AVM_GPU_CUDA_CCSO_PTX_PATH
#error "AVM_GPU_CUDA_CCSO_PTX_PATH must be set by the build"
#endif

typedef struct avm_gpu_cuda_ccso_params {
  int src_stride;
  int dst_stride;
  int x0;
  int y0;
  int blk_w;
  int blk_h;
  int pic_w;
  int pic_h;
  int hscale;
  int vscale;
  int thr;
  int neg_thr;
  int off0;
  int off1;
  int max_val;
  int single_band;
  int shift_bits;
  int edge_clf;
  int bo_only;
} avm_gpu_cuda_ccso_params;

int avm_gpu_cuda_ccso_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_ccso **out,
                             char err[AVM_GPU_CUDA_ERR_LEN]) {
  *out = NULL;
  avm_gpu_cuda_ccso *cc = calloc(1, sizeof(*cc));
  if (!cc) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_CCSO_PTX_PATH,
                               "avm_gpu_cuda_ccso", &cc->kernel, err) != 0) {
    free(cc);
    return -1;
  }
  *out = cc;
  return 0;
}

void avm_gpu_cuda_ccso_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_ccso *ccso) {
  (void)ctx;
  if (!ccso) return;
  avm_gpu_cuda_kernel_free(&ccso->kernel);
  avm_gpu_cuda_buf_free(&ccso->src);
  avm_gpu_cuda_buf_free(&ccso->dst);
  avm_gpu_cuda_buf_free(&ccso->lut);
  free(ccso);
}

int avm_gpu_cuda_ccso_block(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_ccso *ccso,
                            const uint16_t *src_y, int src_stride,
                            const uint16_t *dst, int dst_stride, int pic_w,
                            int pic_h, int x, int y, const int8_t *offset_buf,
                            int src_loc_0, int src_loc_1, int y_uv_hscale,
                            int y_uv_vscale, int thr, int neg_thr, int max_val,
                            int blk_w, int blk_h, int single_band,
                            int shift_bits, int edge_clf, int bo_only,
                            uint16_t *out, char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!src_y || !dst || !offset_buf || !out) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "invalid arguments");
    return -1;
  }
  const size_t src_bytes = (size_t)src_stride * (size_t)pic_h * sizeof(uint16_t);
  const size_t dst_bytes = (size_t)dst_stride * (size_t)pic_h * sizeof(uint16_t);
  if (avm_gpu_cuda_upload(ctx, src_y, src_bytes, &ccso->src, err) != 0)
    return -1;
  if (avm_gpu_cuda_upload(ctx, dst, dst_bytes, &ccso->dst, err) != 0) return -1;

  /* The LUT arrives as signed bytes; the kernel takes ints. */
  int lut[AVM_GPU_CUDA_CCSO_LUT_ENTRIES];
  for (int i = 0; i < AVM_GPU_CUDA_CCSO_LUT_ENTRIES; i++) lut[i] = offset_buf[i];
  if (avm_gpu_cuda_upload(ctx, lut, sizeof(lut), &ccso->lut, err) != 0) return -1;

  const avm_gpu_cuda_ccso_params p = {
    src_stride,     dst_stride,   x,
    y,              blk_w,        blk_h,
    pic_w,          pic_h,        y_uv_hscale,
    y_uv_vscale,    thr,          neg_thr,
    src_loc_0,      src_loc_1,    max_val,
    single_band,    shift_bits,   edge_clf,
    bo_only
  };
  CUdeviceptr srcd = ccso->src.ptr, dstd = ccso->dst.ptr, luts = ccso->lut.ptr;
  void *args[] = { &srcd, &dstd, &luts, (void *)&p };
  const unsigned bx = 8, by = 8;
  const unsigned gx = (unsigned)((blk_w + (int)bx - 1) / (int)bx);
  const unsigned gy = (unsigned)((blk_h + (int)by - 1) / (int)by);
  if (avm_gpu_cuda_launch_2d(ctx, &ccso->kernel, gx, gy, bx, by, args, 0, err) !=
      0)
    return -1;
  if (avm_gpu_cuda_download(ctx, &ccso->dst, out, dst_bytes, err) != 0)
    return -1;
  return 0;
}
