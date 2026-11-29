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

/* AV2_GPU_QUEUE=1: encoder side of the full-pel search queue.
 *
 * The queue prices diamond_search_sad()'s trajectory on the device (or with its
 * exact CPU mirror when the device declines) and returns the search's answer.
 * The search itself, its site table and its stop rule stay in mcomp.c; this is
 * the ported part, kept out of the upstream file. avm_gpu/cuda/queue_enc.c
 * implements it, and - like the hook seams - the file compiles to inert stubs
 * when no GPU hook is built. */

#ifndef AVM_GPU_CUDA_QUEUE_ENC_H_
#define AVM_GPU_CUDA_QUEUE_ENC_H_

#include "av2/encoder/mcomp.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(AVM_GPU_HOOKS)
#include "avm_gpu/hook_sad.h"

/* Price the search diamond_search_sad() is about to run, using the same site
 * table, window, RD term and stop rule. `search_step` is the entry step the CPU
 * search was handed and `prec_multiplier` the encoder's search-site scale.
 * Returns 1 when the queue answered: *best_mv, *second_best_mv and *num00 hold
 * that answer and the caller returns `out->total`, exactly as if it had run the
 * search. Returns 0 when the caller must run its own search; with
 * AV2_GPU_QUEUE_CHECK=1 the queue's answer is kept for
 * avm_gpu_queue_check_compare(). */
int avm_gpu_queue_enc_search(
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
    const search_site_config *cfg, int search_step, int prec_multiplier,
    const struct buf_2d *src, int ref_stride, FULLPEL_MV *best_mv,
    FULLPEL_MV *second_best_mv, int *num00, avm_gpu_queue_result *out);

/* AV2_GPU_QUEUE_CHECK=1: compare the CPU search's result with the answer
 * avm_gpu_queue_enc_search() kept for this search and report any disagreement.
 * Does nothing unless that search queued an answer in check mode. */
void avm_gpu_queue_check_compare(
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params, unsigned int bestsad,
    const FULLPEL_MV *best_mv, int num00, int is_off_center);

/* AV2_GPU_QUEUE_PROF=1: time the CPU search the queue has to beat. begin()
 * returns 0 when the timer is off; end() is a no-op then. */
double avm_gpu_queue_prof_cpu_begin(void);
void avm_gpu_queue_prof_cpu_end(double t0);

#endif  // AVM_GPU_HOOKS

/* AV2_GPU_QUEUE_DEFER_SB=1: price one block's full-pel search for both
 * materialised reference planes in one queue call and leave both answers in the
 * exact memo, keyed by plane. Returns the number of answers stored (0 when the
 * switch, the queue or the memo is off, or the geometry declines). Called from
 * av2/encoder/motion_search_facade.c. */
int avm_gpu_queue_prefetch_refs(const void *ms_params, FULLPEL_MV start_mv,
                                const struct buf_2d *const pre[2]);

/* mcomp.c's mvsad_err_cost(), for the queue's CPU mirror. */
int avm_gpu_queue_mvsad_err_cost(const FULLPEL_MV mv,
                                 const MV_COST_PARAMS *mv_cost_params);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AVM_GPU_CUDA_QUEUE_ENC_H_
