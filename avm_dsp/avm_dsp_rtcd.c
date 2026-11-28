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
#include "config/avm_config.h"

#define RTCD_C
#include "config/avm_dsp_rtcd.h"

#include "avm_ports/avm_once.h"

#if defined(AVM_GPU_HOOKS) && HAVE_SSE2
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The variance/SSE seam sits in highbd_variance64() (avm_dsp/variance.c), i.e.
 * in the C implementation. On x86 the RTCD tables point these functions at
 * SSE2/AVX2 code that computes the same values inline and never reaches it, so
 * AV2_GPU_VAR would silently price nothing there (arm64 has no SIMD variance
 * and resolves them to the C functions anyway, which is why the seam worked on
 * macOS and not on the NVIDIA box). When the hook is asked for, route the sizes
 * it is allowed to price - area at least AV2_GPU_VAR_MIN_AREA, the seam's own
 * threshold - through their C implementations, and leave the smaller ones on
 * SIMD: those stay on the CPU by design and must not slow down.
 * Variance is exact integer arithmetic, so the bitstream cannot depend on which
 * implementation runs. */
static void gpu_variance_rtcd_internal(void) {
  /* avm_dsp_rtcd() runs on every DSP call, so this must not scan the
   * environment per call: it cost ~0.5 us per call (0.6-0.8 s per encode).
   * The environment does not change while an encode runs, and the lowering is
   * idempotent, so doing it once is equivalent. */
  static int done = 0;
  if (done) return;
  done = 1;
  const char *env = getenv("AV2_GPU_VAR");
  if (!env || !*env || !strcmp(env, "0")) return;
  /* Which sizes to lower. On the CUDA backend the seam is gated by a measured
   * break-even (AV2_GPU_MIN_AREA), and lowering a size the seam then declines
   * would cost the encoder its SIMD path for nothing: only lower when the
   * caller has said which sizes the seam may take. The Vulkan backend keeps
   * its historical default of 1024. */
  const char *glob = getenv("AV2_GPU_MIN_AREA");
  const char *area_env = getenv("AV2_GPU_VAR_MIN_AREA");
#if defined(AVM_GPU_CUDA_BACKEND)
  if (!(glob && *glob)) return;
  const long min_area = area_env && *area_env ? strtol(area_env, NULL, 10)
                                              : strtol(glob, NULL, 10);
#else
  const long min_area = area_env && *area_env ? strtol(area_env, NULL, 10)
                                              : 1024; /* HOOK_DEFAULT_MIN_AREA */
#endif
#define GPU_VARIANCE_C(bd, w, h)                                     \
  do {                                                               \
    if ((long)(w) * (h) >= min_area)                                 \
      avm_highbd_##bd##_variance##w##x##h =                          \
          avm_highbd_##bd##_variance##w##x##h##_c;                   \
  } while (0)
/* Every size that is an RTCD pointer in all three bit depths: the header
 * #defines some sizes straight to their C function (no SIMD version exists),
 * and those are not assignable. This list is the intersection of the 8, 10 and
 * 12 bit tables in config/avm_dsp_rtcd.h. */
#define GPU_VARIANCE_SIZES(bd)                \
  GPU_VARIANCE_C(bd, 4, 4);                   \
  GPU_VARIANCE_C(bd, 8, 8);                   \
  GPU_VARIANCE_C(bd, 16, 8);                  \
  GPU_VARIANCE_C(bd, 32, 8);                  \
  GPU_VARIANCE_C(bd, 64, 8);                  \
  GPU_VARIANCE_C(bd, 8, 16);                  \
  GPU_VARIANCE_C(bd, 16, 16);                 \
  GPU_VARIANCE_C(bd, 32, 16);                 \
  GPU_VARIANCE_C(bd, 64, 16);                 \
  GPU_VARIANCE_C(bd, 8, 32);                  \
  GPU_VARIANCE_C(bd, 16, 32);                 \
  GPU_VARIANCE_C(bd, 32, 32);                 \
  GPU_VARIANCE_C(bd, 64, 32);                 \
  GPU_VARIANCE_C(bd, 8, 64);                  \
  GPU_VARIANCE_C(bd, 16, 64);                 \
  GPU_VARIANCE_C(bd, 32, 64);                 \
  GPU_VARIANCE_C(bd, 64, 64);                 \
  GPU_VARIANCE_C(bd, 128, 64);                \
  GPU_VARIANCE_C(bd, 64, 128);                \
  GPU_VARIANCE_C(bd, 128, 128);               \
  GPU_VARIANCE_C(bd, 256, 128);               \
  GPU_VARIANCE_C(bd, 128, 256);               \
  GPU_VARIANCE_C(bd, 256, 256)
  GPU_VARIANCE_SIZES(8);
  GPU_VARIANCE_SIZES(10);
  GPU_VARIANCE_SIZES(12);
#undef GPU_VARIANCE_SIZES
#undef GPU_VARIANCE_C
  if (getenv("AV2_GPU_VAR_RTCD_DEBUG"))
    fprintf(stderr,
            "avm_gpu: rtcd variance override, min area %ld: 8x8 %s, 32x32 %s\n",
            min_area,
            avm_highbd_8_variance8x8 == avm_highbd_8_variance8x8_c ? "C"
                                                                   : "SIMD",
            avm_highbd_8_variance32x32 == avm_highbd_8_variance32x32_c
                ? "C"
                : "SIMD");
}
#endif

void avm_dsp_rtcd() {
  avm_once(setup_rtcd_internal);
#if defined(AVM_GPU_HOOKS) && HAVE_SSE2
  /* Not avm_once(): that holds a single once-flag per translation unit, so a
   * second avm_once() call in this file would never run. The override only
   * lowers pointers that setup_rtcd_internal has just filled, so running it on
   * every call is idempotent. */
  gpu_variance_rtcd_internal();
#endif
}
