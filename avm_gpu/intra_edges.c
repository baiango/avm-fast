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

#include "avm_gpu/intra_edges.h"

int avm_gpu_intra_auto_mode(int has_above, int has_left) {
  if (!has_above && !has_left) return AVM_GPU_INTRA_MODE_DC_128;
  if (!has_above) return AVM_GPU_INTRA_MODE_DC_LEFT;
  if (!has_left) return AVM_GPU_INTRA_MODE_DC_TOP;
  return AVM_GPU_INTRA_MODE_DC;
}

void avm_gpu_intra_edges(const uint16_t *plane, int stride, int x, int y,
                         int bw, int bh, int frame_w, int frame_h, int bd,
                         int has_above, int has_left, uint16_t *above,
                         uint16_t *left) {
  const uint16_t base = (uint16_t)(1 << (bd - 1));
  for (int i = 0; i < bw; i++) {
    if (!has_above) {
      above[i] = base;
    } else {
      int px = x + i;
      if (px > frame_w - 1) px = frame_w - 1;
      above[i] = plane[(y - 1) * stride + px];
    }
  }
  for (int j = 0; j < bh; j++) {
    if (!has_left) {
      left[j] = base;
    } else {
      int py = y + j;
      if (py > frame_h - 1) py = frame_h - 1;
      left[j] = plane[py * stride + (x - 1)];
    }
  }
}
