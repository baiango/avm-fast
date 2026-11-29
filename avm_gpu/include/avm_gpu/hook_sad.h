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

/* MV cost for the queue, the same numbers mvsad_err_cost() uses in
 * av2/encoder/mcomp.c. type: 0 = none, 1 = entropy, 2/3/4 = L1 low/mid/high.
 * ref_row8/ref_col8 are the block's reference mv in 1/8-pel units, already
 * lowered to the search precision. joint points at the shell-cost table for the
 * precision (2 * MV_MAX + 1 ints); it is uploaded once per frame. */
typedef struct avm_gpu_mv_cost {
  int type;
  int sadperbit;
  int lsb;
  int ref_row8;
  int ref_col8;
  int colg[9];
  int coli[8];
  int sign[4];
} avm_gpu_mv_cost;

/* Candidates a search step can offer (cfg->searches_per_step[]): 12 for the
 * n-step search the encoder uses, 4 for the plain diamond. */
#define AVM_GPU_Q_STEP_MAX 12

/* Length of the shell-cost table: one entry per reachable shell index,
 * (2 * MV_MAX + 1). */
#define AVM_GPU_MV_JOINT_LEN 65535

typedef struct avm_gpu_queue_result {
  int best_row, best_col;     /* reference-plane coordinates */
  int second_row, second_col;
  int num00;
  int improved; /* 1 when the search moved off its start */
  unsigned int total; /* sad + mv cost, as diamond_search_sad() returns */
} avm_gpu_queue_result;

/*
 * M2 queue: prices n full-pel diamond searches in one dispatch, each replicating
 * diamond_search_sad() exactly - same site table, per-step candidate count, mv
 * window, acceptance, stop rule and second-best / num00 bookkeeping - including
 * the mvsad_err_cost() RD term, so the trajectory matches the CPU's. src_blocks
 * holds n dense bw x bh blocks src_step samples apart (0 = every search prices
 * the same block); ref_span is the reference plane region they address, with
 * positions relative to it; searches holds (row, col, limit_rows, limit_cols)
 * per search; nstep / radius are cfg->searches_per_step[] and cfg->radius[];
 * joint is the shell-cost table (AVM_GPU_MV_JOINT_LEN ints) for the entropy
 * cost type, NULL otherwise; sad_skip selects the encoder's downsampled SAD
 * (ms_params->sdf == sdsf): even source rows only, sum doubled.
 * ref_mv8 holds one plane-absolute reference mv per search (2 ints in 1/8-pel,
 * as cost->ref_row8/ref_col8), or NULL when every search shares the one in
 * `cost`: a block's batch prices independent searches, each against its own
 * reference, and the entropy term has to follow. nsteps holds one ladder depth
 * per search (diamond_search_sad() is entered at a step_param, so each search
 * walks its own number of steps), or NULL when every search uses `steps`.
 * Returns 0 when every search was priced, -1 when the caller must price them
 * itself (the CPU mirror is exact, so both are acceptable).
 */
int avm_gpu_hook_search_queue(const uint16_t *src_blocks, int src_step, int bw,
                              int bh, const uint16_t *ref_span, int ref_stride,
                              const int *searches, int n, const int *sites,
                              int steps, const int *nstep, const int *radius,
                              int sad_skip, const int *joint,
                              const avm_gpu_mv_cost *cost,
                              avm_gpu_queue_result *results,
                              const int *ref_offs, const int *ref_strides,
                              const uint16_t *const *ref_spans,
                              const int *ref_mv8, const int *nsteps);

int avm_gpu_hook_search(const uint16_t *src, int src_stride, const uint16_t *ref,
                        int ref_stride, int bw, int bh, int col_min,
                        int col_max, int row_min, int row_max, int *best_col,
                        int *best_row, unsigned int *best_sad);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_VULKAN_HOOK_H_
