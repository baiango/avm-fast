/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the LICENSE file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include "avm_gpu/hook_live.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

int avm_gpu_hooks_live;

/* One variable per seam. Each seam still decides for itself whether it can run
 * (device present, break-even gate, part switched on); this only answers
 * "might any seam be enabled", which is what keeps the inert call sites free. */
static const char *const k_seam_env[] = {
  "AV2_GPU_SAD",    "AV2_GPU_VAR",     "AV2_GPU_INTER",
  "AV2_GPU_FWD_TXFM", "AV2_GPU_ITXFM", "AV2_GPU_CDEF",
  "AV2_GPU_CCSO",   "AV2_GPU_DEBLOCK", "AV2_GPU_INTRA",
  "AV2_GPU_LR",     "AV2_GPU_SEARCH",
};

static void avm_gpu_hooks_live_init(void) {
  for (size_t i = 0; i < sizeof(k_seam_env) / sizeof(k_seam_env[0]); i++) {
    const char *v = getenv(k_seam_env[i]);
    if (v && *v && strcmp(v, "0")) {
      avm_gpu_hooks_live = 1;
      return;
    }
  }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor)) static void avm_gpu_hooks_live_ctor(void) {
  avm_gpu_hooks_live_init();
}
#endif
