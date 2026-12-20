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

#ifndef AVM_AV2_ENCODER_PICKCCSO_H_
#define AVM_AV2_ENCODER_PICKCCSO_H_

#include "av2/common/ccso.h"
#include "av2/encoder/speed_features.h"
#include "avm_util/avm_thread.h"

#ifdef __cplusplus
extern "C" {
#endif

static INLINE uint64_t adjust_unfiltered_plane_rdcost(uint64_t rd,
                                                      int skip_plane_ccso) {
  if (!skip_plane_ccso || rd == INT64_MAX) return rd;
  return (uint64_t)((double)rd * 0.9);
}

#define CCSO_MAX_ITERATIONS 15
#define CCSO_MAX_SPEC_LANES 2

// Number of (d0, d1, band) combinations spanned by total_class_err/cnt.
#define CCSO_CLASS_STATS_ENTRIES \
  (CCSO_INPUT_INTERVAL * CCSO_INPUT_INTERVAL * CCSO_BAND_NUM)

typedef struct {
  const uint16_t *org_uv;
  const uint16_t *ext_rec_y;
  const uint16_t *rec_uv;
  uint64_t *unfiltered_dist_block;
  int plane;
  int rdmult;
  int ccso_blk_size;
  int log2_filter_unit_size_x;
  int log2_filter_unit_size_y;
  int log2_proc_unit_size;
  int ccso_nvfb;
  int ccso_nhfb;
  int sb_count;
  uint8_t frame_bits;
  uint8_t frame_bits_bo_only;
  int check_ccso;
  int num_ref_frames;
  int reuse_bo_class_stats;
  int eo_band_mask;
  int dist_from_stats;
} CcsoCtxCommon;

typedef struct {
  int8_t filter_offset[CCSO_BAND_NUM * 16];
  uint64_t filtered_cost;
  int ref_idx;
  uint8_t band_log2;
  uint8_t ext_filter_support;
  uint8_t reuse_ccso;
  uint8_t sb_reuse_ccso;
  uint8_t scale_idx;
  uint8_t quant_idx;
  uint8_t ccso_bo_only;
  uint8_t edge_classifier;
} CcsoCandidate;

typedef struct {
  // Per-frame state — zeroed at the start of each av2_ccso_search call.
  CcsoCtxCommon ccso_cm;

  // Best candidate found across the whole search.
  CcsoCandidate final;

  // Best candidate found so far for the current max_band_log2 iteration.
  CcsoCandidate best;

  // Coordinates of the candidate currently under evaluation
  uint8_t scale_idx;
  uint8_t ccso_bo_only;
  uint8_t ext_filter_support;
  uint8_t quant_idx;
  uint8_t edge_clf;
  uint8_t max_band_log2;
  uint8_t reuse_ccso_idx;
  uint8_t sb_reuse_idx;
  int ref_idx;

  uint8_t max_edge_interval;
  uint8_t num_band_iter;
  bool check_sb_reuse;
  CcsoInfo *ref_frame_ccso_info;
  bool skip_filter_calculation;
  int shift_bits;
  int init_shift_bits;
  // Min/max reconstructed sample of this plane, used to prove that a candidate
  // LUT cannot clamp and may therefore be scored from the class statistics.
  int rec_min;
  int rec_max;
  // Paired-threshold class derivation state shared between the primary and
  // secondary quantizer-threshold candidates of one filter support.
  int precomputed_quant_idx;
  int alt_quant_idx;
  bool precomputed_class_valid;
  bool precomputed_class_from_alt;
  bool alt_pending;
  uint64_t last_best_cost;
  // Set by derive_ccso_filter for deferred controller-side finalization.
  int disable_ccso;
  volatile int cancel_search;
  // Key of the edge_clf 0 class statistics currently held in reuse_total_class_*.
  int last_class_stats_scale_idx;
  int last_class_stats_ext_filter_support;
  int last_class_stats_quant_idx;
  bool last_class_stats_valid;
  bool last_class_stats_folded;
  unsigned int checked_reuse_ref[2][7];
  int checked_reuse_ref_idx[2];
  int8_t filter_offset[CCSO_BAND_NUM * 16];

  int chroma_error[CCSO_BAND_NUM * 16];
  int chroma_count[CCSO_BAND_NUM * 16];
  int *total_class_err[CCSO_INPUT_INTERVAL][CCSO_INPUT_INTERVAL][CCSO_BAND_NUM];
  int *total_class_cnt[CCSO_INPUT_INTERVAL][CCSO_INPUT_INTERVAL][CCSO_BAND_NUM];
  int *total_class_err_bo[CCSO_BAND_NUM];
  int *total_class_cnt_bo[CCSO_BAND_NUM];
  // Whether the finest-band BO histogram (bo_fine_*) is valid for this plane.
  int bo_fine_valid;
  int ccso_stride;
  int ccso_stride_ext;
  // Padded per-filter-unit stride of the class statistics and distortion rows.
  int stats_stride;
  int *reuse_total_class_err[CCSO_INPUT_INTERVAL][CCSO_INPUT_INTERVAL]
                            [CCSO_BAND_NUM];
  int *reuse_total_class_cnt[CCSO_INPUT_INTERVAL][CCSO_INPUT_INTERVAL]
                            [CCSO_BAND_NUM];
  // True once bo_fine_class_err/cnt hold this plane's band-offset statistics
  // at the finest band count.
  bool bo_fine_stats_ready;

  // Tile worker threads of the encoder, which run the row based passes of
  // the search (ccso_run_rows). Set for every frame by derive_ccso_filter.
  AVxWorker *workers;
  int num_workers;

  // Persistent fields — survive across frames; ccso_ctx_reset zeros everything
  // above this boundary via offsetof(CcsoCtx, class_err_slab).
  // Adding a new allocated pointer: place it here and free it in
  // av2_ccso_ctx_free. Adding a new per-frame field: place it above.
  int *class_err_slab;        // backs total_class_err
  int *class_cnt_slab;        // backs total_class_cnt
  int *class_err_bo_slab;     // backs total_class_err_bo
  int *class_cnt_bo_slab;     // backs total_class_cnt_bo
  int *bo_fine_err_slab;      // finest-band BO histogram (all filter units)
  int *bo_fine_cnt_slab;      // finest-band BO histogram (all filter units)
  int *reuse_class_err_slab;  // backs reuse_total_class_err
  int *reuse_class_cnt_slab;  // backs reuse_total_class_cnt
  int *bo_fine_class_err;     // BO error at CCSO_BAND_NUM bands, per block
  int *bo_fine_class_cnt;     // BO count at CCSO_BAND_NUM bands, per block
  uint64_t *training_dist_block;
  uint16_t *rec_fu_min;
  uint16_t *rec_fu_max;
  bool *filter_control;
  bool *best_filter_control;
  bool *final_filter_control;
  // Incoming per-FU enable state saved to detect a training fixed point.
  bool *training_filter_control;
  int *enabled_fu_idx;
  uint16_t *temp_rec_uv_buf;
  uint8_t *src_cls0;
  uint8_t *src_cls1;
  int alloc_sb_count;
  int alloc_reuse_sb_count;
  size_t alloc_luma_size;
  // Requested AV2_LFMT worker count for the current frame (0/1 = serial).
  int lfmt_threads_req;
  // AV2_LFMT worker pool (persistent across frames/planes).
  int lfmt_nthreads;
  AVxWorker *lfmt_workers;
  // Optional speculative candidate worker slice for ccso_param_search.
  AVxWorker *spec_workers;
  int spec_num_workers;
  int spec_enabled;
  uint64_t *unfiltered_dist_block;
  int unfiltered_dist_block_alloc_sb_count;
} CcsoCtx;

void av2_ccso_ctx_free(struct AV2_COMP *cpi);

void av2_ccso_search(struct AV2_COMP *cpi, const uint16_t *ext_rec_y,
                     uint16_t *rec_uv[MAX_MB_PLANE],
                     uint16_t *org_uv[MAX_MB_PLANE],
                     bool error_resilient_frame_seen);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // AVM_AV2_ENCODER_PICKCCSO_H_
