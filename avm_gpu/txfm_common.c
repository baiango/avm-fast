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

#include "avm_gpu/txfm_common.h"

#include <stddef.h>

int avm_gpu_log2_of(int v) {
  int r = 0;
  while (v > 1) {
    v >>= 1;
    ++r;
  }
  return r;
}

/* inv_tx_shift[] from av2/common/common_data.h for the supported sizes. */
void avm_gpu_inv_tx_shift(int w, int h, uint32_t *s1, uint32_t *s2) {
  static const struct {
    int w, h, s1, s2;
  } kTab[] = {
    { 4, 4, 7, 10 },   { 8, 8, 7, 11 },   { 16, 16, 6, 13 },
    { 32, 32, 6, 13 }, { 4, 8, 7, 10 },   { 8, 4, 7, 10 },
    { 8, 16, 7, 11 },  { 16, 8, 7, 11 },  { 16, 32, 6, 12 },
    { 32, 16, 6, 12 }, { 4, 16, 6, 12 },  { 16, 4, 6, 12 },
    { 8, 32, 6, 13 },  { 32, 8, 6, 13 },  { 4, 32, 7, 11 },
    { 32, 4, 7, 11 },
    /* 64-wide/tall sizes: inv_tx_shift[TX_*] for the 64 row. */
    { 64, 64, 6, 13 }, { 64, 32, 6, 12 }, { 32, 64, 6, 12 },
    { 16, 64, 6, 13 }, { 64, 16, 6, 13 }, { 8, 64, 6, 12 },
    { 64, 8, 6, 12 },  { 4, 64, 6, 13 },  { 64, 4, 6, 13 },
  };
  *s1 = 7;
  *s2 = 10;
  for (size_t i = 0; i < sizeof(kTab) / sizeof(kTab[0]); i++) {
    if (kTab[i].w == w && kTab[i].h == h) {
      *s1 = (uint32_t)kTab[i].s1;
      *s2 = (uint32_t)kTab[i].s2;
      return;
    }
  }
}

int avm_gpu_itxfm_sqrt2(int w, int h) {
  return ((avm_gpu_log2_of(w) + avm_gpu_log2_of(h)) & 1) ? 1 : 0;
}
