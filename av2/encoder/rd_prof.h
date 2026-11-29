/*
 * Copyright (c) 2025, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2-Clause License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 2-Clause
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#ifndef AVM_AV2_ENCODER_RD_PROF_H_
#define AVM_AV2_ENCODER_RD_PROF_H_

#include "avm/avm_integer.h"

#ifdef __cplusplus
extern "C" {
#endif

/* AV2_RD_PROF=1: sub-step profile of the mode evaluation inside the partition
 * search. The component timers put 75% of the encode in rd_pick_sb_modes and
 * split that into inter (47%) and intra (23%) mode RD; this splits each of
 * those into the phases one mode trial goes through, attributes the time to
 * the mode class and block size of the trial, counts the trials, and counts how
 * often the same predictor is evaluated more than once across the partition
 * tree. Timers are inclusive (a step's time contains the steps nested inside
 * it), so a step's own cost is its total minus the totals of its direct
 * children, which the report prints. Off by default: when the variable is unset
 * the only cost is a branch on a cached flag and the bitstream is unchanged. */
typedef enum {
  RD_PROF_SB,        // pick_sb_modes (one partition block)
  RD_PROF_PICK_INTER,  // av2_rd_pick_inter_mode_sb (first, warmstart bound)
  // av2_rd_pick_inter_mode_sb re-run after the warmstart bound rejected every
  // mode (the second entry for the same partition block).
  RD_PROF_PICK_RERUN,
  RD_PROF_PICK_INTRA,  // av2_rd_pick_intra_mode_sb
  RD_PROF_ISETUP,    // set_params_rd_pick_inter_mode (ref/pred buffer setup)
  RD_PROF_IREFMV,    // setup_buffer_ref_mvs_inter
  RD_PROF_IHANDLE,   // handle_inter_mode (one mode x refs pair)
  RD_PROF_IEVAL,     // evaluate_inter_predictor (one MV/precision/BAWP trial)
  RD_PROF_ICWP,      // set_cwp_search_mask
  RD_PROF_ICOMP,     // process_compound_inter_mode (compound type RD)
  RD_PROF_IINTERP,   // av2_interpolation_filter_search
  RD_PROF_IMODEL,    // model_rd_sb_fn (RD cost/bit estimate)
  RD_PROF_IPRED,     // av2_enc_build_inter_predictor
  RD_PROF_IMM,       // motion_mode_rd
  RD_PROF_ITX,       // av2_txfm_search
  RD_PROF_ITXPLANE,  // av2_txfm_rd_in_plane (predict+fwd tx+quant+dist)
  RD_PROF_ISKIP,     // rd_pick_skip_mode
  RD_PROF_IIBC,      // try_intrabc_after_inter_search
  RD_PROF_AISRCH,    // av2_evaluate_intra_modes_in_inter_frame
  RD_PROF_AHANDLE,   // av2_handle_intra_mode (one intra mode)
  RD_PROF_AMODEL,    // intra_model_yrd (intra predictor + RD estimate)
  RD_PROF_ATXYRD,    // av2_pick_uniform_tx_size_type_yrd
  RD_PROF_AUV,       // av2_rd_pick_intra_sbuv_mode
  RD_PROF_ASBY,      // av2_rd_pick_intra_sby_mode
  RD_PROF_STEPS
} RD_PROF_STEP;

typedef enum {
  RD_PROF_CLASS_SINGLE,    // single-ref inter
  RD_PROF_CLASS_COMPOUND,  // compound inter
  RD_PROF_CLASS_INTRA,     // intra
  RD_PROF_CLASS_SKIP_NEARM,  // skip mode and the NEARMV-family modes
  RD_PROF_CLASS_WARPMV,    // WARPMV, WARP_NEWMV and WARP_DELTA motion modes
  RD_PROF_CLASSES
} RD_PROF_CLASS;

// -1 until the environment has been read, then 0 (off) or 1 (on).
extern int avm_rd_prof_on;

void avm_rd_prof_start(void);

static AVM_INLINE int rd_prof_active(void) {
  if (avm_rd_prof_on < 0) avm_rd_prof_start();
  return avm_rd_prof_on;
}

// Step timing. cls < 0 and bsize < 0 inherit the value of the parent frame.
void avm_rd_prof_enter(int step, int cls, int bsize);
void avm_rd_prof_exit(int step);

// Counts one evaluated partition block (position + bsize).
void avm_rd_prof_block(int mi_row, int mi_col, int bsize);

// Classifies one trial. is_comp_pred is 1 for a block with a second reference,
// motion_mode is the MB_MODE_INFO motion mode of the trial.
int avm_rd_prof_class(int mode, int is_comp_pred, int skip_mode,
                      int motion_mode);

// Repetition counter: hashes (position, bsize, refs, mvs, precision, flags,
// signalling rate, rdmult) and counts how often the same trial is evaluated.
// mode < 0 counts an intra trial (mode is then the y mode index).
void avm_rd_prof_trial(int mi_row, int mi_col, int bsize, int mode, int rf0,
                       int rf1, int mv0, int mv1, int precision, int flags,
                       int rate, int rdmult);

#define RD_PROF_ENTER(step) \
  do { \
    if (rd_prof_active()) avm_rd_prof_enter((step), -1, -1); \
  } while (0)
#define RD_PROF_ENTER_CLS(step, cls) \
  do { \
    if (rd_prof_active()) avm_rd_prof_enter((step), (cls), -1); \
  } while (0)
#define RD_PROF_ENTER_B(step, bsize) \
  do { \
    if (rd_prof_active()) avm_rd_prof_enter((step), -1, (bsize)); \
  } while (0)
#define RD_PROF_EXIT(step) \
  do { \
    if (avm_rd_prof_on > 0) avm_rd_prof_exit(step); \
  } while (0)

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AVM_AV2_ENCODER_RD_PROF_H_
