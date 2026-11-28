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

#ifndef AVM_AVM_GPU_CUDA_CUDA_DEBLOCK_H_
#define AVM_AVM_GPU_CUDA_CUDA_DEBLOCK_H_

#include <stdint.h>

#include "avm_gpu/cuda/cuda_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct avm_gpu_cuda_deblock {
  avm_gpu_cuda_kernel kernel;
  avm_gpu_cuda_buf img;
} avm_gpu_cuda_deblock;

int avm_gpu_cuda_deblock_create(avm_gpu_cuda_ctx *ctx,
                                avm_gpu_cuda_deblock **out,
                                char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_deblock_destroy(avm_gpu_cuda_ctx *ctx,
                                  avm_gpu_cuda_deblock *db);

/*
 * One generic deblock call: the four samples along the edge starting at (x, y),
 * mirroring avm_highbd_lpf_{horizontal,vertical}_generic_c(). The plane is
 * uploaded, filtered in place and written back to out.
 */
int avm_gpu_cuda_deblock_generic(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_deblock *db,
                                 const uint16_t *plane, int stride, int rows,
                                 int x, int y, int filt_neg, int filt_pos,
                                 int q_thresh, int side_thresh, int bd,
                                 int ll_neg, int ll_pos, int vertical,
                                 uint16_t *out,
                                 char err[AVM_GPU_CUDA_ERR_LEN]);

/*
 * The windowed form the encoder seam uses: a p[-reach .. +reach][4] window is
 * gathered on the host (across_pitch between samples across the edge, step
 * between the four samples along it), filtered and scattered back.
 */
int avm_gpu_cuda_deblock_window(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_deblock *db,
                                const uint16_t *p, int across_pitch, int step,
                                int filt_neg, int filt_pos, int q_thresh,
                                int side_thresh, int bd, int ll_neg, int ll_pos,
                                uint16_t *out, char err[AVM_GPU_CUDA_ERR_LEN]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_CUDA_CUDA_DEBLOCK_H_
