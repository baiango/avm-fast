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

/*
 * Measurement-only: inter-trial SSE shortlist study.
 *
 * AV2_RD_SHLIST=1 (default off) records, per av2_rd_pick_inter_mode_sb()
 * invocation at 128x128 and 64x64, every inter trial that handle_inter_mode()
 * accepted, its final RD rate/distortion/cost, the inputs that determine its
 * predictor, and the SSE of that predictor against the source block.  The
 * predictor is rebuilt through av2_enc_build_inter_predictor() immediately
 * after the trial, i.e. the exact encoder prediction path, and the trial's
 * MB_MODE_INFO is restored afterwards so the search is unchanged.  A separate
 * replay tool (tools/rd_shlist.py) turns the dump into the containment table.
 *
 * Env:
 *   AV2_RD_SHLIST=1            enable (unset/0 disables)
 *   AV2_RD_SHLIST_FILE=<path>  output file (default rd_shlist.txt)
 *   AV2_RD_SHLIST_MAX_128=<n>  cap on recorded 128x128 blocks (default 400)
 *   AV2_RD_SHLIST_MAX_64=<n>   cap on recorded 64x64 blocks (default 2000)
 */

#ifndef AVM_AV2_ENCODER_RD_SHLIST_H_
#define AVM_AV2_ENCODER_RD_SHLIST_H_

#include <stdint.h>

#include "av2/common/blockd.h"

#ifdef __cplusplus
extern "C" {
#endif

struct AV2_COMP;
struct RD_STATS;
struct macroblock;

typedef struct avm_rd_shlist_ctx avm_rd_shlist_ctx;

/* Returns NULL when the switch is off, the block size is not recorded, or the
 * per-size cap has been reached. */
avm_rd_shlist_ctx *avm_rd_shlist_block_begin(const struct AV2_COMP *cpi,
                                             struct macroblock *x,
                                             BLOCK_SIZE bsize, int tree_type);

/* Records one fully costed inter prediction candidate (one MV/precision/
 * filter/compound candidate inside evaluate_inter_predictor()).  Uses the
 * block context installed by avm_rd_shlist_block_begin() on this thread. */
void avm_rd_shlist_candidate(const struct AV2_COMP *cpi, struct macroblock *x,
                             const struct RD_STATS *rd, int64_t rd_cost);

/* Writes the end-of-block record and frees the context. */
void avm_rd_shlist_block_end(avm_rd_shlist_ctx *ctx,
                             const struct RD_STATS *final_rd,
                             const MB_MODE_INFO *final_mbmi);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AV2_ENCODER_RD_SHLIST_H_
