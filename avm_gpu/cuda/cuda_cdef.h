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

#ifndef AVM_AVM_GPU_CUDA_CUDA_CDEF_H_
#define AVM_AVM_GPU_CUDA_CUDA_CDEF_H_

#include <stdint.h>

#include "avm_gpu/cuda/cuda_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct avm_gpu_cuda_cdef {
  avm_gpu_cuda_kernel kernel;
  avm_gpu_cuda_buf in;
  avm_gpu_cuda_buf out;
} avm_gpu_cuda_cdef;

int avm_gpu_cuda_cdef_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_cdef **out,
                             char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_cdef_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_cdef *cdef);

/*
 * One CDEF filter block: the input is the whole buffer in the CDEF_BSTRIDE
 * layout, the block sits at (i0, j0) and is w x h samples. Matches
 * av2_cdef_filter_16_{0..3}_c() for the enable_pri / enable_sec variant.
 */
int avm_gpu_cuda_cdef_filter16(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_cdef *cdef, const uint16_t *in,
    int in_rows, int stride, int i0, int j0, int w, int h, int dir,
    int pri_strength, int sec_strength, int pri_damping, int sec_damping,
    int coeff_shift, int enable_pri, int enable_sec, uint16_t *dst,
    int dstride, char err[AVM_GPU_CUDA_ERR_LEN]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_CUDA_CUDA_CDEF_H_
