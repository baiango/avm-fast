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

#ifndef AVM_AVM_GPU_TXFM_COMMON_H_
#define AVM_AVM_GPU_TXFM_COMMON_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Transform rules that belong to AVM, not to any GPU API, so every backend
 * shares them:
 *
 *   avm_gpu_log2_of()        log2 of a power of two, used for the 1/sqrt(2)
 *                            pre-scale decision
 *   avm_gpu_inv_tx_shift()   the inv_tx_shift[] pair for a transform size
 *                            (av2/common/common_data.h)
 *   avm_gpu_itxfm_sqrt2()    1 when log2(w) + log2(h) is odd (NewInvSqrt2)
 */
int avm_gpu_log2_of(int v);
void avm_gpu_inv_tx_shift(int w, int h, uint32_t *s1, uint32_t *s2);
int avm_gpu_itxfm_sqrt2(int w, int h);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_TXFM_COMMON_H_
