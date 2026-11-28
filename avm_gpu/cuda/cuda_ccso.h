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

#ifndef AVM_AVM_GPU_CUDA_CUDA_CCSO_H_
#define AVM_AVM_GPU_CUDA_CUDA_CCSO_H_

#include <stdint.h>

#include "avm_gpu/cuda/cuda_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AVM_GPU_CUDA_CCSO_LUT_ENTRIES (64 * 16)

typedef struct avm_gpu_cuda_ccso {
  avm_gpu_cuda_kernel kernel;
  avm_gpu_cuda_buf src;
  avm_gpu_cuda_buf dst;
  avm_gpu_cuda_buf lut;
} avm_gpu_cuda_ccso;

int avm_gpu_cuda_ccso_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_ccso **out,
                             char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_ccso_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_ccso *ccso);

/*
 * One CCSO processing unit: src_y is the (subsampled) reference plane, dst the
 * plane being filtered, both whole planes with their own strides; the block is
 * blk_w x blk_h samples at (x, y). Matches ccso_filter_block_hbd_wo_buf_c().
 */
int avm_gpu_cuda_ccso_block(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_ccso *ccso,
                            const uint16_t *src_y, int src_stride,
                            const uint16_t *dst, int dst_stride, int pic_w,
                            int pic_h, int x, int y, const int8_t *offset_buf,
                            int src_loc_0, int src_loc_1, int y_uv_hscale,
                            int y_uv_vscale, int thr, int neg_thr, int max_val,
                            int blk_w, int blk_h, int single_band,
                            int shift_bits, int edge_clf, int bo_only,
                            uint16_t *out, char err[AVM_GPU_CUDA_ERR_LEN]);

int avm_gpu_cuda_ccso_block_window(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_ccso *ccso, const uint16_t *src_y,
    int src_stride, uint16_t *dst, int dst_stride, int pic_w, int pic_h, int x,
    int y, const int8_t *offset_buf, int src_loc_0, int src_loc_1,
    int y_uv_hscale, int y_uv_vscale, int thr, int neg_thr, int max_val,
    int blk_w, int blk_h, int single_band, int shift_bits, int edge_clf,
    int bo_only, char err[AVM_GPU_CUDA_ERR_LEN]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_CUDA_CUDA_CCSO_H_
