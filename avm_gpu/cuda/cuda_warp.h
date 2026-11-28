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

#ifndef AVM_AVM_GPU_CUDA_CUDA_WARP_H_
#define AVM_AVM_GPU_CUDA_CUDA_WARP_H_

#include <stdint.h>

#include "avm_gpu/cuda/cuda_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AVM_GPU_CUDA_WARP_FILTER_ROWS (64 * 7 + 1)
#define AVM_GPU_CUDA_SCALE_SUBPEL_BITS 10

typedef struct avm_gpu_cuda_warp_compound {
  uint16_t *conv;
  int conv_stride;
  int do_average;
  int uneven;
  int fwd;
  int bck;
} avm_gpu_cuda_warp_compound;

typedef struct avm_gpu_cuda_warp {
  avm_gpu_cuda_kernel kernel;
  avm_gpu_cuda_kernel ext_kernel;
  avm_gpu_cuda_kernel scaled_kernel;
  avm_gpu_cuda_buf ref;
  avm_gpu_cuda_buf pred;
  avm_gpu_cuda_buf filt;
  avm_gpu_cuda_buf conv;
  avm_gpu_cuda_buf box;
} avm_gpu_cuda_warp;

int avm_gpu_cuda_warp_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp **out,
                             char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_warp_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp *warp);

/* Affine prediction for the single-reference case, matching
 * av2_highbd_warp_affine_c() with ss_x / ss_y and is_compound == 0. filter is the
 * av2_warped_filter table. Only the p_col/p_row window of pred is written. */
int avm_gpu_cuda_warp_affine(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp *warp,
                             const int32_t mat[6], const uint16_t *ref,
                             int width, int height, int stride, uint16_t *pred,
                             int p_col, int p_row, int p_width, int p_height,
                             int p_stride, int bd, int round_0, int round_1,
                             int alpha, int beta, int gamma, int delta,
                             int ss_x, int ss_y, const int16_t *filter,
                             const avm_gpu_cuda_warp_compound *cmp,
                             char err[AVM_GPU_CUDA_ERR_LEN]);

/* Extended-range affine prediction (av2_ext_highbd_warp_affine_c()): 4x4
 * chunks, the 6-tap table, reads clamped to the warp boundary box. */
int avm_gpu_cuda_warp_affine_ext(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp *warp,
                                 const int32_t mat[6], const uint16_t *ref,
                                 int width, int height, int stride,
                                 uint16_t *pred, int p_col, int p_row,
                                 int p_width, int p_height, int p_stride,
                                 int bd, int round_0, int round_1, int ss_x,
                                 int ss_y, const int16_t *filter,
                                 const int32_t *box, int use_box,
                                 const avm_gpu_cuda_warp_compound *cmp,
                                 char err[AVM_GPU_CUDA_ERR_LEN]);

/* Scaled (resized-reference) affine prediction
 * (av2_ext_highbd_warp_affine_scaled_c()). */
int avm_gpu_cuda_warp_affine_scaled(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_warp *warp, const int32_t mat[6],
    const uint16_t *ref, int width, int height, int stride, uint16_t *pred,
    int p_col, int p_row, int p_width, int p_height, int p_stride, int bd,
    int round_0, int round_1, int ss_x, int ss_y, int x_scale_fp,
    int y_scale_fp, int x_step_q4, int y_step_q4, const int32_t *box,
    const int16_t *filter, const avm_gpu_cuda_warp_compound *cmp,
    char err[AVM_GPU_CUDA_ERR_LEN]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_CUDA_CUDA_WARP_H_
