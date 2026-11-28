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

#include "avm_gpu/cuda/cuda_warp.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef AVM_GPU_CUDA_WARP_PTX_PATH
#error "AVM_GPU_CUDA_WARP_PTX_PATH must be set by the build"
#endif

typedef struct avm_gpu_cuda_warp_params {
  int width, height, stride;
  int p_col, p_row, p_width, p_height, p_stride;
  int bd, round_0;
  int m0, m1, m2, m3, m4, m5;
  int alpha, beta, gamma, delta;
  int ss_x, ss_y, round_1;
  int compound, do_average, conv_stride, uneven, fwd, bck;
  int use_box;
  int x_scale_fp, y_scale_fp, x_step_qn, y_step_qn;
} avm_gpu_cuda_warp_params;

#define MAX_WARP_BD_SIZE 32

int avm_gpu_cuda_warp_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp **out,
                             char err[AVM_GPU_CUDA_ERR_LEN]) {
  *out = NULL;
  avm_gpu_cuda_warp *w = calloc(1, sizeof(*w));
  if (!w) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_WARP_PTX_PATH,
                               "avm_gpu_cuda_warp", &w->kernel, err) != 0 ||
      avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_WARP_PTX_PATH,
                               "avm_gpu_cuda_warp_ext", &w->ext_kernel, err) !=
          0 ||
      avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_WARP_PTX_PATH,
                               "avm_gpu_cuda_warp_scaled", &w->scaled_kernel,
                               err) != 0) {
    avm_gpu_cuda_kernel_free(&w->kernel);
    avm_gpu_cuda_kernel_free(&w->ext_kernel);
    free(w);
    return -1;
  }
  *out = w;
  return 0;
}

void avm_gpu_cuda_warp_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp *w) {
  (void)ctx;
  if (!w) return;
  avm_gpu_cuda_kernel_free(&w->kernel);
  avm_gpu_cuda_kernel_free(&w->ext_kernel);
  avm_gpu_cuda_kernel_free(&w->scaled_kernel);
  avm_gpu_cuda_buf_free(&w->ref);
  avm_gpu_cuda_buf_free(&w->pred);
  avm_gpu_cuda_buf_free(&w->filt);
  avm_gpu_cuda_buf_free(&w->conv);
  avm_gpu_cuda_buf_free(&w->box);
  free(w);
}

static int warp_setup(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp *w,
                      const uint16_t *ref, int width, int height, int stride,
                      uint16_t *pred, int p_stride, int p_height,
                      const int16_t *filter,
                      const avm_gpu_cuda_warp_compound *cmp,
                      char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!ref || !pred || !filter || width <= 0 || height <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "invalid arguments");
    return -1;
  }
  const size_t ref_bytes = (size_t)stride * (size_t)height * sizeof(uint16_t);
  if (avm_gpu_cuda_upload(ctx, ref, ref_bytes, &w->ref, err) != 0) return -1;

  int32_t *fp = malloc(AVM_GPU_CUDA_WARP_FILTER_ROWS * 8 * sizeof(int32_t));
  if (!fp) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  for (int i = 0; i < AVM_GPU_CUDA_WARP_FILTER_ROWS * 8; i++) fp[i] = filter[i];
  const int rc_f = avm_gpu_cuda_upload(
      ctx, fp, AVM_GPU_CUDA_WARP_FILTER_ROWS * 8 * sizeof(int32_t), &w->filt,
      err);
  free(fp);
  if (rc_f != 0) return -1;

  const size_t pred_bytes = (size_t)p_stride * (size_t)p_height * sizeof(uint16_t);
  if (avm_gpu_cuda_upload(ctx, pred, pred_bytes, &w->pred, err) != 0) return -1;


  if (cmp) {
    const size_t conv_bytes =
        (size_t)cmp->conv_stride * (size_t)p_height * sizeof(uint16_t);
    if (avm_gpu_cuda_upload(ctx, cmp->conv, conv_bytes, &w->conv, err) != 0)
      return -1;
  } else if (avm_gpu_cuda_buf_reserve(ctx, &w->conv, 4, err) != 0) {
    return -1;
  }
  return 0;
}

static int warp_finish(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp *w,
                       uint16_t *pred, int p_stride, int p_height,
                       const avm_gpu_cuda_warp_compound *cmp,
                       char err[AVM_GPU_CUDA_ERR_LEN]) {
  const size_t pred_bytes = (size_t)p_stride * (size_t)p_height * sizeof(uint16_t);
  /* A first compound pass writes only the high-precision buffer: copying the
   * prediction back would hand the caller uninitialised memory. */
  const int write_pred = !(cmp && cmp->do_average == 0);
  if (write_pred &&
      avm_gpu_cuda_download(ctx, &w->pred, pred, pred_bytes, err) != 0)
    return -1;
  if (cmp) {
    const size_t conv_bytes =
        (size_t)cmp->conv_stride * (size_t)p_height * sizeof(uint16_t);
    if (avm_gpu_cuda_download(ctx, &w->conv, cmp->conv, conv_bytes, err) != 0)
      return -1;
  }
  return 0;
}

static void warp_params_init(avm_gpu_cuda_warp_params *p, const int32_t mat[6],
                             int width, int height, int stride, int p_col,
                             int p_row, int p_width, int p_height, int p_stride,
                             int bd, int round_0, int round_1, int ss_x,
                             int ss_y, const avm_gpu_cuda_warp_compound *cmp) {
  memset(p, 0, sizeof(*p));
  p->width = width;
  p->height = height;
  p->stride = stride;
  p->p_col = p_col;
  p->p_row = p_row;
  p->p_width = p_width;
  p->p_height = p_height;
  p->p_stride = p_stride;
  p->bd = bd;
  p->round_0 = round_0;
  p->round_1 = round_1;
  p->m0 = mat[0];
  p->m1 = mat[1];
  p->m2 = mat[2];
  p->m3 = mat[3];
  p->m4 = mat[4];
  p->m5 = mat[5];
  p->ss_x = ss_x;
  p->ss_y = ss_y;
  if (cmp) {
    p->compound = 1;
    p->do_average = cmp->do_average;
    p->conv_stride = cmp->conv_stride;
    p->uneven = cmp->uneven;
    p->fwd = cmp->fwd;
    p->bck = cmp->bck;
  }
}

int avm_gpu_cuda_warp_affine(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp *w,
                             const int32_t mat[6], const uint16_t *ref,
                             int width, int height, int stride, uint16_t *pred,
                             int p_col, int p_row, int p_width, int p_height,
                             int p_stride, int bd, int round_0, int round_1,
                             int alpha, int beta, int gamma, int delta,
                             int ss_x, int ss_y, const int16_t *filter,
                             const avm_gpu_cuda_warp_compound *cmp,
                             char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (warp_setup(ctx, w, ref, width, height, stride, pred, p_stride, p_height,
                 filter, cmp, err) != 0)
    return -1;
  avm_gpu_cuda_warp_params p;
  warp_params_init(&p, mat, width, height, stride, p_col, p_row, p_width,
                   p_height, p_stride, bd, round_0, round_1, ss_x, ss_y, cmp);
  p.alpha = alpha;
  p.beta = beta;
  p.gamma = gamma;
  p.delta = delta;
  CUdeviceptr r = w->ref.ptr, pr = w->pred.ptr, fp = w->filt.ptr,
              cv = w->conv.ptr;
  void *args[] = { &r, &pr, &fp, &cv, (void *)&p };
  const unsigned gx = (unsigned)((p_width + 7) / 8);
  const unsigned gy = (unsigned)((p_height + 7) / 8);
  if (avm_gpu_cuda_launch_2d(ctx, &w->kernel, gx, gy, 1, 1, args, 0, err) != 0)
    return -1;
  return warp_finish(ctx, w, pred, p_stride, p_height, cmp, err);
}

static int warp_box_upload(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp *w,
                           const int32_t *box, char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!box) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "affine needs a boundary box");
    return -1;
  }
  return avm_gpu_cuda_upload(ctx, box,
                             MAX_WARP_BD_SIZE * MAX_WARP_BD_SIZE * 4 *
                                 sizeof(int32_t),
                             &w->box, err);
}

int avm_gpu_cuda_warp_affine_ext(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp *w,
                                 const int32_t mat[6], const uint16_t *ref,
                                 int width, int height, int stride,
                                 uint16_t *pred, int p_col, int p_row,
                                 int p_width, int p_height, int p_stride,
                                 int bd, int round_0, int round_1, int ss_x,
                                 int ss_y, const int16_t *filter,
                                 const int32_t *box, int use_box,
                                 const avm_gpu_cuda_warp_compound *cmp,
                                 char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (warp_setup(ctx, w, ref, width, height, stride, pred, p_stride, p_height,
                 filter, cmp, err) != 0)
    return -1;
  if (use_box && warp_box_upload(ctx, w, box, err) != 0) return -1;
  avm_gpu_cuda_warp_params p;
  warp_params_init(&p, mat, width, height, stride, p_col, p_row, p_width,
                   p_height, p_stride, bd, round_0, round_1, ss_x, ss_y, cmp);
  p.use_box = use_box ? 1 : 0;
  CUdeviceptr r = w->ref.ptr, pr = w->pred.ptr, fp = w->filt.ptr,
              cv = w->conv.ptr, bx = w->box.ptr;
  void *args[] = { &r, &pr, &fp, &cv, &bx, (void *)&p };
  const unsigned gx = (unsigned)((p_width + 3) / 4);
  const unsigned gy = (unsigned)((p_height + 3) / 4);
  if (avm_gpu_cuda_launch_2d(ctx, &w->ext_kernel, gx, gy, 1, 1, args, 0, err) !=
      0)
    return -1;
  return warp_finish(ctx, w, pred, p_stride, p_height, cmp, err);
}

int avm_gpu_cuda_warp_affine_scaled(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp *w, const int32_t mat[6],
    const uint16_t *ref, int width, int height, int stride, uint16_t *pred,
    int p_col, int p_row, int p_width, int p_height, int p_stride, int bd,
    int round_0, int round_1, int ss_x, int ss_y, int x_scale_fp,
    int y_scale_fp, int x_step_q4, int y_step_q4, const int32_t *box,
    const int16_t *filter, const avm_gpu_cuda_warp_compound *cmp,
    char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (x_step_q4 < 64 || y_step_q4 < 64 || x_step_q4 > 4096 ||
      y_step_q4 > 4096) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "unsupported scale steps %d/%d",
             x_step_q4, y_step_q4);
    return -1;
  }
  if (warp_setup(ctx, w, ref, width, height, stride, pred, p_stride, p_height,
                 filter, cmp, err) != 0)
    return -1;
  if (warp_box_upload(ctx, w, box, err) != 0) return -1;
  avm_gpu_cuda_warp_params p;
  warp_params_init(&p, mat, width, height, stride, p_col, p_row, p_width,
                   p_height, p_stride, bd, round_0, round_1, ss_x, ss_y, cmp);
  p.use_box = 1;
  p.x_scale_fp = x_scale_fp;
  p.y_scale_fp = y_scale_fp;
  p.x_step_qn = x_step_q4 << (16 - AVM_GPU_CUDA_SCALE_SUBPEL_BITS);
  p.y_step_qn = y_step_q4 << (16 - AVM_GPU_CUDA_SCALE_SUBPEL_BITS);
  CUdeviceptr r = w->ref.ptr, pr = w->pred.ptr, fp = w->filt.ptr,
              cv = w->conv.ptr, bx = w->box.ptr;
  void *args[] = { &r, &pr, &fp, &cv, &bx, (void *)&p };
  const unsigned gx = (unsigned)((p_width + 3) / 4);
  const unsigned gy = (unsigned)((p_height + 3) / 4);
  if (avm_gpu_cuda_launch_2d(ctx, &w->scaled_kernel, gx, gy, 1, 1, args, 0,
                             err) != 0)
    return -1;
  return warp_finish(ctx, w, pred, p_stride, p_height, cmp, err);
}
