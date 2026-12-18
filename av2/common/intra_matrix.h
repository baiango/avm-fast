/*
 * Copyright (c) 2024, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#ifndef AVM_AV2_COMMON_INTRA_MATRIX_H_
#define AVM_AV2_COMMON_INTRA_MATRIX_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DIP_ROWS 64
#define DIP_COLS 16
#define DIP_BITS 12
#define DIP_OFFSET (1 << (12 - 1))
#define DIP_SCALE 4
#define DIP_FEATURES 11

extern const uint16_t av2_intra_matrix_weights[][DIP_ROWS][DIP_COLS];

void av2_intra_matrix_pred(const uint16_t *input, int mode, uint16_t *output,
                           int bd);

// Encoder-only screening approximations (items 77 and 73): enabled on the
// calling thread around DIP coarse-mode ranking only.
void av2_intra_dip_screen_set(int enable);
void av2_intra_dip_anchor_begin(const uint16_t *src, int stride, int bw,
                                int bh, int single_tx);
void av2_intra_dip_anchor_end(void);
int av2_intra_dip_anchor_active(void);
const uint16_t *av2_intra_dip_anchor_src(void);
int av2_intra_dip_anchor_stride(void);
int av2_intra_dip_anchor_check(int64_t error);
int av2_intra_dip_anchor_take_weak(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AVM_AV2_COMMON_INTRA_MATRIX_H
