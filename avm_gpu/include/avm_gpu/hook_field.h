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

#ifndef AVM_AVM_GPU_HOOK_FIELD_H_
#define AVM_AVM_GPU_HOOK_FIELD_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AVM_GPU_FIELD_MAX_K 32
#define AVM_GPU_FIELD_ERR_LEN 256

typedef struct avm_gpu_field_block {
  int row, col;
} avm_gpu_field_block;

/* One block's field entry: the K best positions by SAD, ascending by SAD with
 * ties in the CPU's visit order. */
typedef struct avm_gpu_field_result {
  int n;
  int mv_row[AVM_GPU_FIELD_MAX_K];
  int mv_col[AVM_GPU_FIELD_MAX_K];
  uint32_t sad[AVM_GPU_FIELD_MAX_K];
} avm_gpu_field_result;

/*
 * Fills the encoder's full-pel field for one (frame, reference, bsize) in one
 * dispatch. The kernel replicates the CPU reference (avm_field_compute() in
 * av2/encoder/mcomp.c): the 17x17 4-pel level 1, then 3x3 at 2-pel and 3x3 at
 * 1-pel around each winner, row-major strict-'<', frame-bound skips, and the
 * top-K SAD list. sad_skip selects the encoder's downsampled SAD (sdsf): even
 * source rows only, sum doubled. Returns 0 on success, -1 when the caller must
 * fill on the CPU.
 */
int avm_gpu_field_fill(const uint16_t *src, int src_stride,
                       const uint16_t *ref, int ref_stride, int frame_w,
                       int frame_h, const avm_gpu_field_block *blocks,
                       int nblocks, int bw, int bh, int sad_skip, int k,
                       avm_gpu_field_result *out,
                       char err[AVM_GPU_FIELD_ERR_LEN]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_HOOK_FIELD_H_
