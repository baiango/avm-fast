/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#ifndef AVM_AV2_COMMON_PRED_SSE_CACHE_H_
#define AVM_AV2_COMMON_PRED_SSE_CACHE_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Validated SSE of the last luma prediction buffer.
 *
 * The cache is only used when the source and predictor pointers, strides,
 * visible rectangle and bit depth still match the values used to compute it.
 */
typedef struct {
  const uint16_t *src_buf;
  const uint16_t *dst_buf;
  uint64_t sse;
  uint32_t sse_norm;
  int src_stride;
  int dst_stride;
  int width;
  int height;
  int bd;
  int valid;
} PredictionSseCache;

extern _Thread_local PredictionSseCache av2_pred_sse_cache;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AVM_AV2_COMMON_PRED_SSE_CACHE_H_
