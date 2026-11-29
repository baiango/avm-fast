/*
 * Copyright (c) 2025, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2-Clause License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 2-Clause
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#ifndef AVM_AV2_COMMON_IPRED_PROF_H_
#define AVM_AV2_COMMON_IPRED_PROF_H_

/* AV2_IPRED_PROF=1: per-pick breakdown of the inter prediction work inside the
 * mode evaluation of a 128x128 partition block. It answers how many
 * av2_enc_build_inter_predictor calls one 128x128 pick makes (split by the
 * block size argument, the plane range, the reference layout and the motion
 * mode) and how many av2_make_inter_predictor convolve calls those in turn
 * make (split by plane, single / compound pass 1 / compound pass 2, warp, and
 * whether the convolution runs on the whole plane block or on an OPFL
 * sub-block). Every class is timed, so calls/pick, us/call and ms/pick add up
 * to the RD profiler's av2_enc_build_inter_predictor time for 128x128.
 *
 * Off by default. When the variable is unset every entry point returns on a
 * cached flag; the encoder makes no decisions from it. Like the RD profiler
 * the tallies are plain globals, so a run with row-mt/tile threads would race;
 * use it for single-threaded measurement encodes. */

#ifdef __cplusplus
extern "C" {
#endif

struct InterPredParams;

/* One 128x128 partition block's mode evaluation (pick_sb_modes). */
void avm_ipred_prof_pick_begin(int bsize);
void avm_ipred_prof_pick_end(int bsize);

/* Called at entry of av2_enc_build_inter_predictor. Returns nonzero when this
 * call is inside a 128x128 pick and its time is being accumulated. */
int avm_ipred_prof_build_begin(int bsize, int plane_from, int plane_to,
                               int is_compound, int is_warp);

/* Called at exit of av2_enc_build_inter_predictor. */
void avm_ipred_prof_build_end(int on);

/* Called at entry of av2_make_inter_predictor. Returns nonzero when the
 * convolution is inside a 128x128 pick and is being timed. */
int avm_ipred_prof_pred_begin(const struct InterPredParams *p);

/* Called at exit of av2_make_inter_predictor. */
void avm_ipred_prof_pred_end(int on);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AV2_COMMON_IPRED_PROF_H_
