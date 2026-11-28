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

/* The windowed entry the encoder seam uses; the staging is the Vulkan seam's,
 * which existed before the CUDA module and is unchanged. */
int avm_gpu_cuda_ccso_block_window(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_ccso *cc,
                              const uint16_t *src_y, int src_stride,
                              uint16_t *dst, int dst_stride, int pic_w,
                              int pic_h, int x, int y,
                              const int8_t *offset_buf, int src_loc_0,
                              int src_loc_1, int y_uv_hscale, int y_uv_vscale,
                              int thr, int neg_thr, int max_val, int blk_w,
                              int blk_h, int single_band, int shift_bits,
                              int edge_clf, int bo_only,
                              char err[AVM_GPU_CUDA_ERR_LEN]) {
  const int dh = 2, dv = 1;
  if (!src_y || !dst || x < dh || y < dv || src_stride <= 0 ||
      dst_stride <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "no pad on the left or top edge");
    return -1;
  }
  const int x_room = pic_w - x, y_room = pic_h - y;
  const int x_end = x_room < blk_w ? x_room : blk_w;
  const int y_end = y_room < blk_h ? y_room : blk_h;
  if (x_end <= 0 || y_end <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "empty block");
    return -1;
  }
  const int win_w = x_end + 2 * dh;
  const int win_h = y_end + 2 * dv;
  /* avm_gpu_cuda_ccso_block() copies pic_h rows of dst_stride words in and back out,
   * so the staged destination must be that tall and that wide: win_h is larger
   * than the block (the filter reads one row below it) and win_w can exceed the
   * plane's stride at the right edge. */
  const int stage_stride = win_w > dst_stride ? win_w : dst_stride;

  /* Luma: the reference rows/columns line up with the plane, so the window is
   * just a pointer into it. Chroma reads a subsampled luma reference, whose
   * rows/columns are vscale/hscale apart, so the window is staged. */
  const uint16_t *src_win = NULL;
  uint16_t *src_stage = NULL;
  int src_pic_w = win_w, src_pic_h = win_h;
  if (y_uv_hscale != 0 || y_uv_vscale != 0) {
    const int src_cols = (((dh + x_end - 1) << y_uv_hscale)) + 3;
    const int src_rows = (((dv + y_end - 1) << y_uv_vscale)) + 2;
    src_stage = calloc((size_t)src_rows * (size_t)src_stride,
                       sizeof(*src_stage));
    if (!src_stage) {
      snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
      return -1;
    }
    /* The block's first reference sample sits at (x << hscale) of the block
     * row, so the window origin is scaled the same way. */
    const uint16_t *start = src_y - (size_t)(dv << y_uv_vscale) * src_stride +
                            ((x - dh) << y_uv_hscale);
    for (int j = 0; j < src_rows; j++) {
      memcpy(src_stage + (size_t)j * src_stride,
             start + (size_t)j * src_stride,
             (size_t)src_cols * sizeof(*src_stage));
    }
    src_win = src_stage;
    src_pic_w = src_cols;
    src_pic_h = src_rows > win_h ? src_rows : win_h;
  } else {
    src_win = src_y - (size_t)dv * src_stride + (x - dh);
  }

  const int dst_rows = src_pic_h;
  uint16_t *dst_stage =
      calloc((size_t)dst_rows * (size_t)stage_stride, sizeof(*dst_stage));
  if (!dst_stage) {
    free(src_stage);
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  for (int j = 0; j < dst_rows; j++) {
    const int srow = j - dv;
    const uint16_t *src_row = dst + (size_t)srow * dst_stride;
    uint16_t *drow = dst_stage + (size_t)j * stage_stride;
    for (int i = 0; i < win_w; i++) {
      const int scol = x - dh + i;
      /* Past the plane's stride the row is padded with its last sample rather
       * than read out of the buffer. */
      const int c = (srow < 0 || srow >= pic_h)
                        ? 0
                        : (scol < 0 ? 0
                                    : (scol >= dst_stride ? dst_stride - 1 : scol));
      drow[i] = (srow < 0 || srow >= pic_h) ? 0 : src_row[c];
    }
  }

  const int rc = avm_gpu_cuda_ccso_block(
      ctx, cc, src_win, src_stride, dst_stage, stage_stride, src_pic_w,
      src_pic_h, dh, dv, offset_buf, src_loc_0, src_loc_1, y_uv_hscale,
      y_uv_vscale, thr, neg_thr, max_val, x_end, y_end, single_band,
      shift_bits, edge_clf, bo_only, dst_stage, err);
  if (rc == 0) {
    for (int j = 0; j < y_end; j++) {
      memcpy(dst + (size_t)j * dst_stride + x,
             dst_stage + (size_t)(j + dv) * stage_stride + dh,
             (size_t)x_end * sizeof(*dst));
    }
  }
  free(src_stage);
  free(dst_stage);
  return rc;
}
