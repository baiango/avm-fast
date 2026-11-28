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

#ifndef AVM_AVM_GPU_CUDA_CUDA_ITXFM_H_
#define AVM_AVM_GPU_CUDA_CUDA_ITXFM_H_

#include <stdint.h>

#include "avm_gpu/cuda/cuda_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct avm_gpu_cuda_itxfm {
  avm_gpu_cuda_kernel kernel;
  avm_gpu_cuda_buf coef;
  avm_gpu_cuda_buf pos;
  avm_gpu_cuda_buf dst;
  avm_gpu_cuda_buf mat;
} avm_gpu_cuda_itxfm;

int avm_gpu_cuda_itxfm_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_itxfm **out,
                              char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_itxfm_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_itxfm *it);

/*
 * n inverse transforms of size tx_w x tx_h at coeffs[i * tx_w * tx_h] and the
 * plane offsets dst_off[i], added to dest (stride x rows). mat_w is the
 * tx_w x tx_w matrix, mat_h the tx_h x tx_h one.
 */
int avm_gpu_cuda_itxfm_add_tx(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_itxfm *it,
                              const int32_t *coeffs, const uint32_t *dst_off,
                              int n, int tx_w, int tx_h, int bd,
                              const int *mat_w, const int *mat_h,
                              uint16_t *dest, int stride, int rows,
                              char err[AVM_GPU_CUDA_ERR_LEN]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_CUDA_CUDA_ITXFM_H_
