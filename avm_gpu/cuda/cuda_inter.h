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

#ifndef AVM_AVM_GPU_CUDA_CUDA_INTER_H_
#define AVM_AVM_GPU_CUDA_CUDA_INTER_H_

#include <stdint.h>

#include "avm_gpu/cuda/cuda_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct avm_gpu_cuda_inter {
  avm_gpu_cuda_kernel kernel;
  avm_gpu_cuda_kernel blend_kernel;
  avm_gpu_cuda_kernel cwp_kernel;
  avm_gpu_cuda_buf src;
  avm_gpu_cuda_buf filt;
  avm_gpu_cuda_buf dst;
  avm_gpu_cuda_buf conv;
  avm_gpu_cuda_buf s0;
  avm_gpu_cuda_buf s1;
  avm_gpu_cuda_buf mask;
} avm_gpu_cuda_inter;

int avm_gpu_cuda_inter_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter **out,
                              char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_inter_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in);

int avm_gpu_cuda_inter_convolve(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in,
                                const uint16_t *src, int src_stride,
                                int src_rows, int sx, int sy,
                                const int16_t *filter, int x0_q4, int y0_q4,
                                int w, int h, int bd, uint16_t *dst,
                                int dst_stride, char err[AVM_GPU_CUDA_ERR_LEN]);

int avm_gpu_cuda_inter_convolve_scaled(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in, const uint16_t *src,
    int src_stride, int src_rows, int sx, int sy, const int16_t *filter,
    int x0_q4, int y0_q4, int x_step_q4, int y_step_q4, int w, int h, int bd,
    uint16_t *dst, int dst_stride, char err[AVM_GPU_CUDA_ERR_LEN]);

int avm_gpu_cuda_inter_convolve_sr(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in, const uint16_t *src,
    int src_stride, int src_rows, int sx, int sy, const int16_t *filter_x,
    const int16_t *filter_y, int subpel_x_qn, int subpel_y_qn, int w, int h,
    int bd, int round0, int round1, uint16_t *dst, int dst_stride,
    char err[AVM_GPU_CUDA_ERR_LEN]);

int avm_gpu_cuda_inter_convolve_scaled_sr(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in, const uint16_t *src,
    int src_stride, int src_rows, int sx, int sy, const int16_t *filter_x,
    const int16_t *filter_y, int subpel_x_qn, int x_step_qn, int subpel_y_qn,
    int y_step_qn, int w, int h, int bd, int round0, int round1, uint16_t *dst,
    int dst_stride, char err[AVM_GPU_CUDA_ERR_LEN]);

int avm_gpu_cuda_inter_cwp_convolve(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in, const uint16_t *src,
    int src_stride, int src_rows, int sx, int sy, const int16_t *filter_x,
    const int16_t *filter_y, int subpel_x_qn, int subpel_y_qn, int w, int h,
    int bd, int round0, int round1, uint16_t *conv, int conv_stride,
    int conv_index, int do_average, int uneven, int fwd, int bck, int scaled,
    int x_step_qn, int y_step_qn, uint16_t *dst, int dst_stride,
    char err[AVM_GPU_CUDA_ERR_LEN]);

int avm_gpu_cuda_inter_convolve_scaled_compound(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in, const uint16_t *src,
    int src_stride, int src_rows, int sx, int sy, const int16_t *filter_x,
    const int16_t *filter_y, int subpel_x_qn, int x_step_qn, int subpel_y_qn,
    int y_step_qn, int w, int h, int bd, int round0, int round1,
    uint16_t *conv, int conv_stride, int do_average, int uneven, int fwd,
    int bck, uint16_t *dst, int dst_stride, char err[AVM_GPU_CUDA_ERR_LEN]);

int avm_gpu_cuda_inter_blend_a64(avm_gpu_cuda_ctx *ctx,
                                 avm_gpu_cuda_inter *in, const uint16_t *src0,
                                 int s0_stride, const uint16_t *src1,
                                 int s1_stride, const uint8_t *mask,
                                 int mask_stride, int w, int h, int subw,
                                 int subh, int bd, uint16_t *dst,
                                 int dst_stride,
                                 char err[AVM_GPU_CUDA_ERR_LEN]);

int avm_gpu_cuda_inter_blend_a64_d16(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in, const uint16_t *src0,
    int s0_stride, const uint16_t *src1, int s1_stride, const uint8_t *mask,
    int mask_stride, int w, int h, int subw, int subh, int bd, int round_offset,
    int round_bits, uint16_t *dst, int dst_stride,
    char err[AVM_GPU_CUDA_ERR_LEN]);

int avm_gpu_cuda_inter_cwp(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in,
                           const uint16_t *pred, int pred_stride,
                           const uint16_t *ref, int ref_stride, int w, int h,
                           int fwd_offset, int bck_offset, uint16_t *dst,
                           int dst_stride, char err[AVM_GPU_CUDA_ERR_LEN]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_CUDA_CUDA_INTER_H_
