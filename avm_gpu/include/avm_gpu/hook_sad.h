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

#ifndef AVM_AVM_GPU_VULKAN_HOOK_H_
#define AVM_AVM_GPU_VULKAN_HOOK_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Largest candidate batch the batched entry point accepts. The motion search
 * uses one batch per search step, including the speculative pricing of the
 * next step (see av2/encoder/mcomp.c), which needs 1 + 13 * 12 slots. */
#define AVM_GPU_HOOK_MAX_BATCH 256

/*
 * Encoder integration seam for the C SAD path.
 *
 * Called from avm_dsp/sad.c::highbd_sad() when the library is built with
 * AVM_GPU_HOOKS. Returns 1 and writes *sad when the Vulkan path priced the
 * block, 0 when the caller must use the CPU path.
 *
 * Disabled unless the environment variable AV2_GPU_SAD is set to 1, so a
 * default build keeps the CPU path untouched. Set AV2_GPU_SAD_STATS=1 to print
 * the number of blocks that went through the GPU at exit.
 */
/* AV2_GPU_SAD=1 (or "batch"): batched entry only; "single": per-call entry
 * only; "all": both; unset/0: the hook is inert. */
int avm_gpu_hook_sad(const uint16_t *src, int src_stride, const uint16_t *ref,
                     int ref_stride, int width, int height,
                     unsigned int *sad);

/*
 * Batched form used by motion search: prices n candidates against the same
 * source block in one dispatch. Entries with a NULL reference pointer are
 * skipped and their sad[] slot is left untouched. Returns 1 when handled.
 */
/*
 * Residency scope. Between begin() and end() the caller promises that the
 * source block and the reference pixels at the candidate addresses it hands to
 * avm_gpu_hook_sad_multi() do not change, so the hook keeps the source block
 * on the device instead of re-uploading it on every call. end() drops the
 * cached state: nothing stays resident across scopes, so a scope is the only
 * thing that makes a pointer comparison meaningful. Calls outside a scope, or
 * with a different block shape, upload as before. Both are no-ops unless the
 * GPU path is enabled.
 */
void avm_gpu_hook_sad_scope_begin(void);
void avm_gpu_hook_sad_scope_end(void);

int avm_gpu_hook_sad_multi(const uint16_t *src, int src_stride,
                           const uint16_t *const *ref_ptrs, int ref_stride,
                           int width, int height, int n, unsigned int *sad);

/*
 * Lock-free test: would the SAD seam price a width x height block? False for a
 * block the break-even gate declines (and whenever the seam is inert). The
 * search uses it to skip the batch queue and the lookahead cache for a block it
 * would only fall back on, instead of building them and then pricing on the CPU.
 */
int avm_gpu_hook_sad_wants(int width, int height);

/* 1 when the opt-in device search is enabled (AV2_GPU_SEARCH=1). */
int avm_gpu_hook_search_enabled(void);

/*
 * M2 queue: prices n independent full-pel diamond searches in one dispatch,
 * each walking the same site ladder the CPU walks. src_blocks holds n dense
 * bw x bh blocks, src_step samples apart (0 = every search prices the same
 * block, which is how the facade's candidate batch is handed over); ref_span is
 * the reference region they address (ref_stride samples per row); searches
 * holds (row, col, limit_rows, limit_cols) per search, rows relative to
 * ref_span and columns absolute, so one queue can span blocks whose mv windows
 * differ; sites is the ladder (steps x 4 offsets, row, col pairs in full-pel
 * samples). Returns 0 when every search was priced, -1 when the caller must
 * price them itself.
 */
int avm_gpu_hook_search_queue(const uint16_t *src_blocks, int src_step, int bw,
                              int bh, const uint16_t *ref_span, int ref_stride,
                              const int *searches, int n, const int *sites,
                              int steps, int *best_row, int *best_col,
                              unsigned int *best_sad);

int avm_gpu_hook_search(const uint16_t *src, int src_stride, const uint16_t *ref,
                        int ref_stride, int bw, int bh, int col_min,
                        int col_max, int row_min, int row_max, int *best_col,
                        int *best_row, unsigned int *best_sad);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_VULKAN_HOOK_H_
