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

#ifndef AVM_AVM_GPU_CUDA_CUDA_TXFM_H_
#define AVM_AVM_GPU_CUDA_CUDA_TXFM_H_

#include <stdint.h>

#include "avm_gpu/cuda/cuda_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct avm_gpu_cuda_txfm_pos {
  uint32_t resi_off; /* residual offset in samples */
  uint32_t coef_off; /* coefficient offset in int32 entries */
} avm_gpu_cuda_txfm_pos;

typedef struct avm_gpu_cuda_txfm {
  avm_gpu_cuda_kernel kernel;
  avm_gpu_cuda_buf resi;
  avm_gpu_cuda_buf coef;
  avm_gpu_cuda_buf pos;
  avm_gpu_cuda_buf mat;
} avm_gpu_cuda_txfm;

int avm_gpu_cuda_txfm_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_txfm **out,
                             char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_txfm_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_txfm *t);

/*
 * Forward 2D transform mirroring fwd_txfm_c(): tx_w/tx_h are the transform size
 * (4..64; a 64-length axis is box-downsampled first), shift1/shift2 are
 * fwd_tx_shift[tx]. Each axis carries a kind - 0 = DCT2 folded butterflies,
 * 1 = identity with scale, 2 = a matrix over mat_w / mat_h - and flip reverses
 * the matrix rows (FDDT).
 */
int avm_gpu_cuda_txfm_fwd(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_txfm *t,
                          const int16_t *resi, int diff_stride,
                          const avm_gpu_cuda_txfm_pos *pos, int n, int tx_w,
                          int tx_h, int shift1, int shift2, int kind_w,
                          int kind_h, int scale_w, int scale_h, int flip_w,
                          int flip_h, const int *mat_w, const int *mat_h,
                          int32_t *coeff, char err[AVM_GPU_CUDA_ERR_LEN]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_CUDA_CUDA_TXFM_H_
