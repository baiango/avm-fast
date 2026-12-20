/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0.
 */

#ifndef AVM_AV2_ENCODER_SEARCH_THREADS_H_
#define AVM_AV2_ENCODER_SEARCH_THREADS_H_

#include "config/avm_config.h"

#include "av2/encoder/context_tree.h"
#include "av2/encoder/encoder.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SearchPool SearchPool;
typedef struct SearchLane SearchLane;

typedef struct SearchTaskCtx {
  AV2_COMP *cpi;
  SearchLane *lane;
  int lane_id;
} SearchTaskCtx;

typedef void (*SearchTaskFn)(SearchTaskCtx *ctx, void *arg);

/*
 * Runs up to ntasks independent search tasks on the encoder's nested search
 * lane pool. Task arguments are stored in `args` with `stride` bytes per task.
 * Returns the number of lanes that participated (0 means the pool is disabled
 * or busy and the caller should execute serially). When a non-zero lane count
 * is returned, every task has been executed exactly once.
 */
int av2_search_run(AV2_COMP *cpi, int ntasks, SearchTaskFn fn, void *args,
                   size_t stride);
int av2_search_pool_num_workers(const AV2_COMP *cpi);
void av2_search_pool_release(AV2_COMP *cpi);
/* Bitmask override for nested-search feature selection (AV2_SEARCH_ITEMS). */
int av2_search_item_enabled(int item);

/* Asynchronous one-task launch on a single auxiliary lane. `init_fn`, when
 * non-NULL, runs synchronously on the caller thread before the task is
 * launched so it can snapshot caller-owned state without racing the main
 * thread. Returns 1 on success; pair with av2_search_wait(). */
int av2_search_start(AV2_COMP *cpi, SearchTaskFn init_fn, SearchTaskFn fn,
                     void *arg);
int av2_search_wait(AV2_COMP *cpi);

typedef struct SearchBranch {
  SearchLane *lane;
  AV2_COMP *cpi;
  ThreadData *td;
  MACROBLOCK *x;
  MACROBLOCKD *xd;
  MB_MODE_INFO *mbmi;
  MB_MODE_INFO *parent_mbmi;
  PICK_MODE_CONTEXT *ctx;
  int mi_row;
  int mi_col;
  int bw_mi;
  int bh_mi;
  int num_planes;
  int plane_w[MAX_MB_PLANE];
  int plane_h[MAX_MB_PLANE];
  int parent_stride[MAX_MB_PLANE];
  uint16_t *parent_dst[MAX_MB_PLANE];
  uint16_t *overlay_origin[MAX_MB_PLANE];
  int overlay_stride[MAX_MB_PLANE];
  int initialized;
} SearchBranch;

int av2_search_branch_init(SearchBranch *b, SearchLane *lane,
                           const AV2_COMP *cpi, ThreadData *parent_td,
                           MACROBLOCK *parent_x, BLOCK_SIZE bsize);
void av2_search_branch_commit_overlay(const SearchBranch *b, MACROBLOCK *dst_x);
void av2_search_branch_commit_mbmi(const SearchBranch *b, MACROBLOCK *dst_x);
void av2_search_branch_commit_ctx(const SearchBranch *b, PICK_MODE_CONTEXT *dst,
                                  int num_planes);
int av2_search_branch_clone_ctx(SearchBranch *b, const PICK_MODE_CONTEXT *src,
                                int num_planes);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AVM_AV2_ENCODER_SEARCH_THREADS_H_
