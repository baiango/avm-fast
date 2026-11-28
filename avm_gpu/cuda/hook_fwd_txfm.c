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

#include "avm_gpu/hook_inter.h"

/*
 * Forward-transform seam. The kernel is ported (kernels/txfm.cu, gated against
 * fwd_txfm_c()), but the seam that computes the per-axis kinds, shifts and the
 * matrix pointers from AVM's transform descriptors is not wired yet, so this
 * declines every call and the encoder runs its own transform. It exists so
 * av2_encoder can be built with AVM_GPU_HOOKS (the SAD seam lives in mcomp.c).
 */
int avm_gpu_hook_fwd_txfm(const int16_t *resi, int32_t *coeff, int diff_stride,
                          int tx_w, int tx_h, int shift1, int shift2, int kind_w,
                          int kind_h, int scale_w, int scale_h, int flip_w,
                          int flip_h, const int *mat_w, const int *mat_h) {
  (void)resi;
  (void)coeff;
  (void)diff_stride;
  (void)tx_w;
  (void)tx_h;
  (void)shift1;
  (void)shift2;
  (void)kind_w;
  (void)kind_h;
  (void)scale_w;
  (void)scale_h;
  (void)flip_w;
  (void)flip_h;
  (void)mat_w;
  (void)mat_h;
  return 0;
}
