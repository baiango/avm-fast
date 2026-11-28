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

#ifndef AVM_AVM_GPU_CUDA_CUDA_PCWIENER_H_
#define AVM_AVM_GPU_CUDA_CUDA_PCWIENER_H_

#include <stdint.h>

#include "avm_gpu/cuda/cuda_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct avm_gpu_cuda_pcwiener_params {
  int width, height;      /* visible area */
  int stride;             /* dgd row stride, in samples */
  int dst_stride;         /* dst row stride, in samples */
  int rows;               /* upload rows: height + 2 * lead_rows */
  int lead_rows;          /* border rows above/below the visible origin */
  int lead_cols;          /* border columns left of the visible origin */
  int bd;                 /* bit depth */
  int class_id_stride;    /* class-id plane stride, in 4x4 blocks */
  int num_sym;            /* symmetric tap pairs, num_pixels / 2 */
  int singleton_index;    /* filter position of the unconstrained centre tap */
  int prec_bits;          /* filter_config->prec_bits */
  int num_taps;           /* taps per filter (NUM_PC_WIENER_TAPS_LUMA) */
  const int (*config)[3]; /* NonsepFilterConfig::config, num_pixels entries */
  const uint8_t *skip_block; /* optional per-block copy mask */
} avm_gpu_cuda_pcwiener_params;

typedef struct avm_gpu_cuda_pcwiener {
  avm_gpu_cuda_kernel kernel;
  avm_gpu_cuda_buf img;
  avm_gpu_cuda_buf cid;
  avm_gpu_cuda_buf sel;
  avm_gpu_cuda_buf flt;
  avm_gpu_cuda_buf geo;
  avm_gpu_cuda_buf dst;
  avm_gpu_cuda_buf skip;
  avm_gpu_cuda_kernel cls_kernel;
} avm_gpu_cuda_pcwiener;

int avm_gpu_cuda_pcwiener_create(avm_gpu_cuda_ctx *ctx,
                                 avm_gpu_cuda_pcwiener **out,
                                 char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_pcwiener_destroy(avm_gpu_cuda_ctx *ctx,
                                   avm_gpu_cuda_pcwiener *pc);

/*
 * dgd points at the visible origin with lead_rows / lead_cols of valid border
 * around it. filters holds num_filters * num_taps taps; filter_selector maps a
 * class id to a filter. Matches av2_convolve_symmetric_highbd_c().
 */
int avm_gpu_cuda_pcwiener_filter(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_pcwiener *pc,
                                 const avm_gpu_cuda_pcwiener_params *params,
                                 const uint16_t *dgd, const uint8_t *class_id,
                                 const uint8_t *filter_selector,
                                 const int16_t *filters, uint16_t *dst,
                                 char err[AVM_GPU_CUDA_ERR_LEN]);

typedef struct avm_gpu_cuda_pcwiener_classify_params {
  int width, height;    /* visible area */
  int stride;           /* dgd row stride, in samples */
  int rows;             /* upload rows (>= height + 2 + lead_rows) */
  int lead_rows;
  int lead_cols;
  int bd;
  int cell_stride;      /* class-id plane stride, in 4x4 blocks */
  int cell_rows;        /* class-id plane rows */
  int tskip_stride;     /* tx-skip plane stride in blocks, 0 when unused */
  const int32_t *qval_lut;     /* [256][NUM_PC_WIENER_FEATURES] */
  const int32_t *normalizers;  /* [NUM_PC_WIENER_FEATURES + 1] */
  const int32_t *thresholds;   /* [NUM_PC_WIENER_FEATURES] */
  const uint8_t *lut_to_class; /* [PC_WIENER_LUT_SIZE] */
  int prec_feature;
  int thr_shift;
} avm_gpu_cuda_pcwiener_classify_params;

int avm_gpu_cuda_pcwiener_classify(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_pcwiener *pc,
    const avm_gpu_cuda_pcwiener_classify_params *params, const uint16_t *dgd,
    const uint8_t *tskip, uint8_t *class_id, char err[AVM_GPU_CUDA_ERR_LEN]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_CUDA_CUDA_PCWIENER_H_
