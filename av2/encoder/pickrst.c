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

#include <assert.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

#include "config/avm_scale_rtcd.h"
#include "config/av2_rtcd.h"

#include "avm_dsp/avm_dsp_common.h"
#include "avm_dsp/binary_codes_writer.h"
#include "avm_dsp/mathutils.h"
#include "avm_dsp/psnr.h"
#include "avm_mem/avm_mem.h"
#include "avm_ports/mem.h"
#include "avm_ports/system_state.h"
#include "av2/common/av2_common_int.h"
#include "av2/common/bru.h"
#include "av2/common/quant_common.h"
#include "av2/common/restoration.h"

#include "av2/encoder/av2_quantize.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/ethread.h"
#include "av2/encoder/picklpf.h"
#include "av2/encoder/pickrst.h"
#include "av2/encoder/lfmt.h"
#include "avm_util/avm_thread.h"

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#include "third_party/vector/vector.h"

// Clear a Vector's element count without releasing its reserved storage, so
// per-pass resets do not drop capacity back to the minimum.
static AVM_INLINE void rst_vector_clear(Vector *vector) {
  assert(vector != NULL);
  vector->size = 0;
}

// Search level 0 - search all drl candidates
// Search level 1 - search drl candidates 0 and the best one for the current RU
// Search level 2 - search only the best drl candidate for the current RU
#define MERGE_DRL_SEARCH_LEVEL 1

// Number of elements needed in the temporary buffer for
// compute_wienerns_filter* functions.
#define WIENERNS_A_SIZE (WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX)
#define WIENERNS_b_SIZE (WIENERNS_TAPS_MAX)
#define WIENERNS_R_SIZE \
  (WIENERNS_MAX_CLASSES * WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX)
#define WIENERNS_B_SIZE (WIENERNS_MAX_CLASSES * WIENERNS_TAPS_MAX)
#define WIENERNS_TMPBUF_SIZE (WIENERNS_R_SIZE + WIENERNS_B_SIZE + 1)

// Distance between the stripe buffers of two workers. Rounded up to 32 bytes so
// that, with the 32-byte aligned allocation, every buffer is 32-byte aligned.
#define LR_STRIPE_BUF_STRIDE ALIGN_POWER_OF_TWO(MAX_LRU_STRIPE_BUF_SIZE, 4)

// Per-worker private-plane halo interval metadata, placed on its own
// 128-byte-strided record so first-touch interval updates from adjacent
// workers do not share a cache line.
#define LFMT_DGD_MAX_INTERVALS 64
typedef struct LfmtDgdMeta {
  int niv;
  int iv[LFMT_DGD_MAX_INTERVALS][2];
} LfmtDgdMeta;
#define LFMT_DGD_META_STRIDE \
  ((size_t)ALIGN_POWER_OF_TWO((int)sizeof(LfmtDgdMeta), 7))

typedef int64_t (*sse_part_extractor_type)(const YV12_BUFFER_CONFIG *a,
                                           const YV12_BUFFER_CONFIG *b,
                                           int hstart, int width, int vstart,
                                           int height);
#define NUM_EXTRACTORS 3

static const sse_part_extractor_type sse_part_extractors[NUM_EXTRACTORS] = {
  avm_highbd_get_y_sse_part,
  avm_highbd_get_u_sse_part,
  avm_highbd_get_v_sse_part,
};

static int64_t sse_restoration_unit(const RestorationTileLimits *limits,
                                    const YV12_BUFFER_CONFIG *src,
                                    const YV12_BUFFER_CONFIG *dst, int plane) {
  return sse_part_extractors[plane](
      src, dst, limits->h_start, limits->h_end - limits->h_start,
      limits->v_start, limits->v_end - limits->v_start);
}

typedef struct {
  // The best coefficients for Non-sep Wiener restoration.
  WienerNonsepInfo wienerns_info;

  // The sum of squared errors for this rtype.
  int64_t sse[RESTORE_SWITCHABLE_TYPES];

  // The rtype to use for this unit given a frame rtype as
  // index. Indices: PC_WIENER, WIENER_NONSEP, SWITCHABLE.
  RestorationType best_rtype[RESTORE_TYPES - 1];

  // indicate the unit is skipped due to BRU (so no signaling)
  int bru_unit_skipped;
} RestUnitSearchInfo;

typedef struct LfmtUnitCost LfmtUnitCost;

typedef struct {
  const YV12_BUFFER_CONFIG *src;
  YV12_BUFFER_CONFIG *dst;

  const AV2_COMMON *cm;
  const MACROBLOCK *x;
  int plane;
  int plane_width;
  int plane_height;
  int rdmult;
  // Optional private restoration info for concurrent geometry/plane searches.
  RestorationInfo *rsi_override;
  RestorationInfo private_rsi;
  int owns_luma_buffers;
  RestUnitSearchInfo *rusi;

  // Speed features
  const LOOP_FILTER_SPEED_FEATURES *lpf_sf;
  const LC_DEC_SPEED_FEATURES *lc_sf;

  uint16_t *dgd_buffer;
  int dgd_stride;
  const uint16_t *src_buffer;
  int src_stride;
  // Indicates whether classification has been computed and buffered.
  int classification_is_buffered;
  // Helps prevent search_switchable from punishing frame level filters
  int adjust_switchable_for_frame_filters;

  // sse and bits are initialised by reset_rsc in search_rest_type
  int64_t sse;
  int64_t bits;
  int tile_stripe0;
  // Helps convert tile-localized RU indices to frame RU indices.
  int ru_idx_base;

  // Vector storing statistics for all RUs.
  Vector *wienerns_stats;

  // Number of classes in the initial wienerns stat calculation.
  int num_stats_classes;
  // Number of classes in the wienerns filtering calculation.
  int num_filter_classes;
  // Best number of classes for frame filters.
  int best_num_filter_classes;
  // Whether frame-level filters are on or off.
  int frame_filters_on;

  double frame_filter_cost;
  double frame_filters_total_cost;
  int num_wiener_nonsep;  // debug: number of RESTORE_WIENER_NONSEP RUs.

  const uint16_t *luma;
  uint16_t *luma_buf;
  const uint16_t *luma_stat;
  uint16_t *luma_stat_buf;
  int luma_stride;

  RestorationLineBuffers *rlbs;
  // Temporary storage used by *wienerns_filter* functions.
  double *wienerns_tmpbuf;

  bool tskip_zero_flag;
  // Bitmask of planes whose restoration rate rows have been built.
  uint8_t lr_rates_plane_mask;

  // This vector holds the most recent list of units with merged coefficients.
  Vector *unit_stack;
  // This vector holds a list of rest_unit indices to be considered for merging
  // for a given drl candidate to be examined. Note that the unit_stack above
  // includes all previous RUs covering all entries in the drl list, but only
  // a subset needs to be considered for merging for a given drl candidate.
  Vector *unit_indices;
  // Stack offsets of the entries recorded in unit_indices, in the same order.
  // Used by accumulate_merge_stats() to avoid rescanning the whole stack.
  Vector *unit_offsets;
  // High-water RU cost work buffers reused across frame-filter class trials.
  double *cost_buf[3];
  int cost_buf_dim;
  // whether frame filter is predicted from a reference picture
  uint8_t temporal_pred_flag;
  // reference picture index for frame level filter prediction
  int8_t rst_ref_pic_idx;
  AV2PixelRect tile_rect;

  // Loop-filter mode threading (AV2_LFMT). Worker pool and per-worker scratch
  // used to parallelise the per-RU passes that have no cross-RU dependency
  // (WienerNS statistics gathering and the frame-filter cost evaluation).
  int lfmt_nthreads;
  AVxWorker *lfmt_workers;
  void *lfmt_scratch;  // RestSearchCtxt slots, 128-byte aligned and padded
  size_t lfmt_scratch_stride;
  RestorationLineBuffers **lfmt_rlbs;
  // Per-lane stripe buffers for concurrent filtering passes.
  uint16_t *lfmt_stripe_block;
  uint16_t **lfmt_stripe_bufs;
  // Private stripe buffer when this context can run concurrently with others.
  uint16_t *own_stripe_buf;
  int owns_stats_scratch;
  // Per-context frame-filter dictionary and reference count for concurrent
  // restoration searches (initialized from the frame dictionary buffers).
  int16_t *frame_filter_dictionary;
  int frame_filter_dictionary_stride;
  int num_ref_filters;
  int frame_filter_dictionary_ready;
  // Reusable per-unit pass results (bits/sse etc) for parallel RD passes.
  LfmtUnitCost *lfmt_pass_results;
  int lfmt_pass_results_cap;
  // Cached restoration-tile roster geometry and per-tile active work area.
  int *tile_roster_start;
  int64_t *tile_roster_work;
  int tile_roster_cap;
  int tile_roster_valid;
  int tile_roster_plane;
  int tile_roster_unit_size;
  int tile_roster_tiles;
  int *tile_order;
  int tile_order_cap;
  struct LfmtUnit *lfmt_units;
  int lfmt_units_cap;
  int lfmt_num_units;
  int (*lfmt_gather_spans)[2];
  int lfmt_gather_spans_cap;
  // Reused work-prefix and per-slot results for the frame-filter cost pass.
  int64_t *lfmt_cost_prefix;
  int lfmt_cost_prefix_cap;
  int lfmt_cost_prefix_valid;
  int lfmt_cost_prefix_plane;
  int lfmt_cost_prefix_width;
  int lfmt_cost_prefix_height;
  int lfmt_cost_prefix_units;
  int lfmt_cost_prefix_num_feat;
  LfmtUnitCost *lfmt_cost_unit_results;
  int lfmt_cost_results_cap;
  // Per-worker private copies of the reconstructed plane. The loop
  // restoration filter temporarily overwrites rows above/below each stripe of
  // its input in place, so concurrent filtering of different RUs must not
  // share that buffer.
  uint16_t **lfmt_dgd;
  uint16_t **lfmt_dgd_alloc;
  // Per-worker disjoint initialized row intervals of the private plane, in
  // image rows. Intervals are non-overlapping, sorted and stored as [lo, hi)
  // pairs; rows outside them have not been populated. Each worker's mutable
  // metadata lives in its own 128-byte-strided record.
  LfmtDgdMeta *lfmt_dgd_meta;
  size_t lfmt_dgd_alloc_size;
  int lfmt_dgd_alloc_slots;
  int *lfmt_dgd_slot_plane;
  // Per-worker linear-solver temporary storage for fused frame-filter fits.
  double *lfmt_solve_tmpbuf;
  size_t lfmt_solve_tmpbuf_stride;
  // Filter input override used by per-worker scratch contexts (NULL => the
  // shared reconstructed frame).
  uint16_t *filter_src;
  int filter_src_stride;

  // Scratch buffer for av2_loop_restoration_filter_unit(), shared with the LR
  // apply, which never runs at the same time.
  uint16_t *stripe_buf;
  // One scratch buffer per worker, LR_STRIPE_BUF_STRIDE apart. NULL with one
  // worker.
  uint16_t *worker_stripe_bufs;
  // Error of each RU in wienerns_stats with the frame filters being tried.
  int64_t *unit_errors;
  // Scratch memory for the RU stats, one per worker.
  struct WienernsStatsScratch *stats_scratch;

  // Encoder workers used to compute RU stats in parallel.
  AVxWorker *workers;
  int num_workers;
  // Worker contexts and per-tile results of the multi-thread RD search. NULL
  // with one thread.
  struct RdTileWorker *tile_workers;
  int num_tile_workers;
  struct RdTileResult *tile_results;

  // Large state that is read-only for the worker passes and therefore sits
  // after every worker-visible field: lfmt worker scratch slots copy only the
  // prefix up to wienerns_bank instead of the whole search context.
  WienerNonsepInfoBank wienerns_bank;
  WienerNonsepInfoBank frame_filter_bank;
  WienerNonsepInfo frame_filters;
} RestSearchCtxt;

static AVM_INLINE RestorationInfo *rsc_rsi(RestSearchCtxt *rsc) {
  return rsc->rsi_override
             ? rsc->rsi_override
             : (RestorationInfo *)&rsc->cm->rst_info[rsc->plane];
}

static AVM_INLINE const RestorationInfo *rsc_const_rsi(
    const RestSearchCtxt *rsc) {
  return rsc->rsi_override ? rsc->rsi_override : &rsc->cm->rst_info[rsc->plane];
}

static int rest_tiles_in_rsi(const RestorationInfo *rsi) {
  return rsi->horz_units_per_frame * rsi->vert_units_per_frame;
}

// Copies only the worker-visible prefix of the shared search context into a
// worker scratch slot. The trailing WienerNonsepInfoBank/frame_filters state is
// not read by the statistics-gather or frame-filter-cost passes.
static AVM_INLINE void lfmt_copy_scratch_shared(RestSearchCtxt *dst,
                                                const RestSearchCtxt *src) {
  memcpy(dst, src, offsetof(RestSearchCtxt, wienerns_bank));
}

typedef struct RdResults {
  int utilization;
  int64_t total_distortion;
  int64_t total_bits;
  int64_t total_stat_distortion;
  int64_t total_sse;
  double total_cost;
} RdResults;

// Per-RU outcome of the frame-filter cost pass. Parallel workers write one
// entry per statistics slot; the main thread reduces the entries in original
// slot order so the total-cost double additions stay in the serial order.
struct LfmtUnitCost {
  int64_t distortion;
  int64_t bits;
  int64_t stat_distortion;
  int64_t sse;
  double cost;
  int utilization;
};

// One restoration unit to be processed by a parallel per-RU pass. The tile
// dependent fields are captured during enumeration so that workers do not need
// to walk the tile structure themselves.
typedef struct LfmtUnit {
  RestorationTileLimits limits;
  AV2PixelRect tile_rect;
  int rest_unit_idx;
  int seq;
  int tile_stripe0;
  int ru_idx_base;
  // Estimate of the statistics-gather work: clipped RU area times the active
  // feature count. Used to schedule heavy units first.
  int64_t work_weight;
} LfmtUnit;

#define LFMT_MAX_PREP_SUBSETS 4

// Bank-independent WienerNS candidate filters solved ahead for one RU.
typedef struct LfmtWienernsPrepUnit {
  int nsubsets;
  int bru_skipped;
  uint8_t valid[LFMT_MAX_PREP_SUBSETS];
  int64_t est_dist[LFMT_MAX_PREP_SUBSETS];
  WienerNonsepInfo cand[LFMT_MAX_PREP_SUBSETS];
} LfmtWienernsPrepUnit;

typedef enum {
  LFMT_KIND_GATHER_STATS = 0,
  LFMT_KIND_FRAME_FILTER_COST = 1,
  LFMT_KIND_NONE_BASELINE = 2,
  LFMT_KIND_CLASS_COLLAPSE = 3,
  LFMT_KIND_WEIGHTED_SUM = 4,
  LFMT_KIND_PCWIENER = 5,
  LFMT_KIND_PREPARE_WIENERNS = 6,
} LfmtKind;

typedef struct RstUnitStats RstUnitStats;

typedef struct {
  int num_feat;
  int tap_shift;
  int tap_qstep;
} LfmtDistortionParams;

typedef struct LfmtJob {
  const LfmtUnit *units;
  int num_units;
  int nthreads;
  LfmtKind kind;
  RestSearchCtxt *base;
  void *scratch;
  RestorationLineBuffers **rlbs;
  // Frame-filter cost pass.
  const RestorationUnitInfo *cost_rui;
  double *cost_array;
  int cost_fill_stat_distortion;
  LfmtDistortionParams cost_dist_params;
  int64_t cost_bits_none;
  int64_t cost_bits_wienerns;
  // Frame-filter cost pass: prefix sum of predicted per-unit work and the
  // per-slot outcomes reduced by the main thread in original order.
  const int64_t *cost_prefix;
  int64_t cost_total_weight;
  LfmtUnitCost *cost_unit_results;
  // Class-collapse pass.
  RstUnitStats *collapse_stats;
  int collapse_num_units;
  int collapse_num_stats_classes;
  int collapse_target_classes;
  int collapse_num_feat;
  const uint8_t *collapse_converter;
  // Weighted statistics accumulation pass.
  const RstUnitStats *sum_units;
  int sum_num_units;
  RstUnitStats *sum_out;
  int sum_num_classes;
  int sum_num_feat;
  // Fused class solve on the accumulation team (NULL => accumulation only).
  WienerNonsepInfo *solve_filter;
  const WienerNonsepInfo *solve_seed;
  double *solve_tmpbufs;
  size_t solve_tmpbuf_stride;
  // Statistics-gather ranges: each ticket claims one bounded-weight range.
  const int (*gather_spans)[2];
  int num_gather_spans;
  // Statistics-gather work stealing: units are immutable and each writes its
  // own stats slot, so workers pull batches from this cursor in any order.
  DECLARE_ALIGNED(128, int, next_unit);
  // Per-unit WienerNS prepared candidate array (LFMT_KIND_PREPARE_WIENERNS).
  LfmtWienernsPrepUnit *prep_out;
} LfmtJob;

typedef struct LfmtWorkerCtx {
  LfmtJob *job;
  int worker_idx;
} LfmtWorkerCtx;

// Per-worker scratch contexts start on distinct 128-byte cache lines; each
// worker initialises its own context at the start of every pass.
static AVM_INLINE RestSearchCtxt *lfmt_scratch_slot(const LfmtJob *job,
                                                    int idx) {
  return (RestSearchCtxt *)((uint8_t *)job->scratch +
                            (size_t)idx * job->base->lfmt_scratch_stride);
}


// Runs hook on the LR search workers. The hooks never fail and must not raise
// errors.
static void lr_run_workers(const RestSearchCtxt *rsc, int num_workers,
                           AVxWorkerHook hook, void *data1, void *data2,
                           size_t data2_size) {
  const int ok = av2_run_workers(rsc->workers, num_workers, hook, data1, data2,
                                 data2_size);
  assert(ok);
  (void)ok;
}


// RU statistics for solving Wiener filters.
struct RstUnitStats {
  double A[WIENERNS_R_SIZE];
  double b[WIENERNS_B_SIZE];
  double weight;  // Importance of this stat in the frame.
  int64_t real_sse;
  int num_stats_classes;
  RestorationTileLimits limits;
  int num_pixels_in_class[WIENERNS_MAX_CLASSES];  // debug.
  int ru_idx;                                     // debug.
  int ru_idx_in_tile;                             // debug.
  int plane;                                      // debug.
};

// Evaluates d = sse - 2 b^T f + f^T A f from the normal equations with the
// candidate taps, normalized to pixel-squared units.
static double estimate_wienerns_distortion(const double *A, const double *b,
                                           int64_t real_sse,
                                           const WienerNonsepInfo *filter,
                                           int num_classes, int num_feat,
                                           int tap_qstep) {
  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int stride_b = WIENERNS_TAPS_MAX;
  double scaled = (double)real_sse * (double)tap_qstep * (double)tap_qstep;
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    const int16_t *filter_taps = const_nsfilter_taps(filter, c_id);
    const double *A_c = A + c_id * stride_A;
    const double *b_c = b + c_id * stride_b;
    double del_d = 0;
    for (int i = 0; i < num_feat; ++i) {
      // A zero outer tap contributes an exact zero (for the finite bounded
      // normal-equation stats produced from integer pixels), so its row dot is
      // unnecessary. Nonzero taps keep the original row order and contraction.
      if (filter_taps[i] == 0) continue;
      double tmp_sum = 0;
      for (int j = 0; j < num_feat; ++j) {
        tmp_sum += A_c[i * num_feat + j] * (double)filter_taps[j];
      }
      del_d += (tmp_sum - 2.0 * b_c[i] * (double)tap_qstep) *
               (double)filter_taps[i];
    }
    scaled += del_d;
  }
  return scaled / ((double)tap_qstep * (double)tap_qstep);
}

// Returns 1 when the quadratic-model RD cost already exceeds the incumbent.
// Exact filtering is skipped only for such clearly weak candidates.
static int wienerns_candidate_pruned_by_quadratic(
    const RestSearchCtxt *rsc, const double *A, const double *b,
    int64_t real_sse, const WienerNonsepInfo *filter,
    const WienernsFilterParameters *nsfilter_params, int64_t bits,
    double best_cost) {
  if (best_cost == DBL_MAX) return 0;
  const int tap_shift = nsfilter_params->nsfilter_config.prec_bits;
  const int tap_qstep = 1 << tap_shift;
  double est = estimate_wienerns_distortion(
      A, b, real_sse, filter, filter->num_classes, nsfilter_params->ncoeffs,
      tap_qstep);
  if (!(est >= 0.0)) est = 0.0;
  const int64_t est_dist = (int64_t)(est + 0.5);
  const double est_cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, bits >> 4, est_dist, rsc->cm->seq_params.bit_depth);
  return est_cost > best_cost;
}

typedef struct RstUnitSnapshot {
  RestorationTileLimits limits;
  int rest_unit_idx;  // update filter value and sse as needed
  int64_t current_sse;
  int64_t current_bits;
  int64_t merge_sse;
  int64_t merge_bits;
  int64_t merge_sse_cand;
  int64_t merge_bits_cand;
  // Difference between the SSE obtained by filtering this RU with its own
  // filter and the SSE predicted for that filter from the RU statistics. Used
  // to calibrate statistics-domain merge evaluations.
  double stat_sse_offset;
  // Pointers to respective stats in RstUnitStats.
  const double *A;
  const double *b;
  // Nonseparable Wiener filter info.
  WienerNonsepInfoBank ref_wienerns_bank;
} RstUnitSnapshot;

static AVM_INLINE void reset_all_banks(RestSearchCtxt *rsc) {
  av2_reset_wienerns_bank(&rsc->wienerns_bank,
                          rsc->cm->quant_params.base_qindex,
                          rsc->num_filter_classes, rsc->plane != AVM_PLANE_Y);
}

static void get_ru_limits_in_tile(const AV2_COMMON *cm, int plane,
                                  const RestorationInfo *rsi, int tile_row,
                                  int tile_col, int *ru_row_start,
                                  int *ru_row_end, int *ru_col_start,
                                  int *ru_col_end) {
  TileInfo tile_info;
  av2_tile_set_row(&tile_info, cm, tile_row);
  av2_tile_set_col(&tile_info, cm, tile_col);
  assert(tile_info.mi_row_start < tile_info.mi_row_end);
  assert(tile_info.mi_col_start < tile_info.mi_col_end);

  *ru_row_start = 0;
  *ru_col_start = 0;
  *ru_row_end = 0;
  *ru_col_end = 0;
  int rrow0, rrow1, rcol0, rcol1;
  // Scan SBs row by row, left to right to find first SB that has RU info in it.
  int found = 0;
  for (int mi_row = tile_info.mi_row_start;
       mi_row < tile_info.mi_row_end && !found; mi_row += cm->mib_size) {
    for (int mi_col = tile_info.mi_col_start; mi_col < tile_info.mi_col_end;
         mi_col += cm->mib_size) {
      if (av2_loop_restoration_corners_in_sb_ex(cm, plane, rsi, mi_row,
                                                mi_col, cm->sb_size, &rcol0,
                                                &rcol1, &rrow0, &rrow1)) {
        *ru_row_start = rrow0;  // this is the RU row start limit in RU terms.
        *ru_col_start = rcol0;  // this is the RU col start limit in RU terms.
        found = 1;
        break;
      }
    }
  }
  // Scan SBs in reverse row by row, right to left to find first SB that has RU
  // info in it.
  found = 0;
  const int sb_mi_row_end =
      tile_info.mi_row_end - 1 - (tile_info.mi_row_end - 1) % cm->mib_size;
  const int sb_mi_col_end =
      tile_info.mi_col_end - 1 - (tile_info.mi_col_end - 1) % cm->mib_size;
  for (int mi_row = sb_mi_row_end; mi_row >= tile_info.mi_row_start && !found;
       mi_row -= cm->mib_size) {
    for (int mi_col = sb_mi_col_end; mi_col >= tile_info.mi_col_start;
         mi_col -= cm->mib_size) {
      if (av2_loop_restoration_corners_in_sb_ex(cm, plane, rsi, mi_row,
                                                mi_col, cm->sb_size, &rcol0,
                                                &rcol1, &rrow0, &rrow1)) {
        *ru_row_end = rrow1;  // this is the RU row end limit in RU terms.
        *ru_col_end = rcol1;  // this is the RU col end limit in RU terms.
        found = 1;
        break;
      }
    }
  }
}

static AVM_INLINE void rsc_on_tile(void *priv, int idx_base, int tile_row,
                                   int tile_col) {
  RestSearchCtxt *rsc = (RestSearchCtxt *)priv;
  reset_all_banks(rsc);
  const int is_uv = rsc->plane != AVM_PLANE_Y;
  TileInfo tile_info;
  av2_tile_init(&tile_info, rsc->cm, tile_row, tile_col);
  rsc->tile_rect = av2_get_tile_rect(&tile_info, rsc->cm, is_uv);
  rsc->tile_stripe0 = get_top_stripe_idx_in_tile(tile_row, tile_col, rsc->cm,
                                                 RESTORATION_PROC_UNIT_SIZE,
                                                 RESTORATION_UNIT_OFFSET);
  rsc->ru_idx_base = idx_base;
  int ru_row_start, ru_row_end;
  int ru_col_start, ru_col_end;
  get_ru_limits_in_tile(rsc->cm, rsc->plane, rsc_const_rsi(rsc), tile_row,
                        tile_col, &ru_row_start, &ru_row_end, &ru_col_start,
                        &ru_col_end);
}

static AVM_INLINE void reset_rsc(RestSearchCtxt *rsc) {
  rsc->sse = 0;
  rsc->bits = 0;
  rst_vector_clear(rsc->unit_stack);
  rst_vector_clear(rsc->unit_indices);
  rst_vector_clear(rsc->unit_offsets);
}

static AVM_INLINE void init_rsc(RestSearchCtxt *rsc, int plane) {
  const AV2_COMMON *cm = rsc->cm;
  const YV12_BUFFER_CONFIG *src = rsc->src;
  const YV12_BUFFER_CONFIG *dgd = &cm->cur_frame->buf;
  const int is_uv = plane != AVM_PLANE_Y;

  rsc->plane = plane;
  rsc->plane_width = src->widths[is_uv];
  rsc->plane_height = src->heights[is_uv];
  rsc->dgd_buffer = dgd->buffers[plane];
  rsc->dgd_stride = dgd->strides[is_uv];
  rsc->src_buffer = src->buffers[plane];
  rsc->src_stride = src->strides[is_uv];
  assert(src->widths[is_uv] == dgd->widths[is_uv]);
  assert(src->heights[is_uv] == dgd->heights[is_uv]);
  rsc->classification_is_buffered = 0;
  rsc->adjust_switchable_for_frame_filters = 0;
  rsc->num_stats_classes = default_num_classes(plane);
  rsc->num_filter_classes = rsc->num_stats_classes;
  rsc->best_num_filter_classes = rsc->num_filter_classes;
  rsc->frame_filters_on = 0;
  rsc->num_wiener_nonsep = 0;
  rsc->tskip_zero_flag = 0;
  rsc->temporal_pred_flag = 0;
  rsc->rst_ref_pic_idx = -1;
  rsc->tile_rect = av2_whole_frame_rect(cm, is_uv);
  reset_all_banks(rsc);
}

static int64_t try_restoration_unit_with_buf(
    const RestSearchCtxt *rsc, const RestorationTileLimits *limits,
    const AV2PixelRect *tile_rect, const RestorationUnitInfo *rui,
    uint16_t *stripe_buf) {
  const AV2_COMMON *const cm = rsc->cm;
  const int plane = rsc->plane;
  const int is_uv = plane > 0;
  const RestorationInfo *rsi = rsc_const_rsi(rsc);
  RestorationLineBuffers *rlbs = rsc->rlbs;
  const int bit_depth = cm->seq_params.bit_depth;

  const YV12_BUFFER_CONFIG *fts = &cm->cur_frame->buf;
  uint16_t *filter_src =
      rsc->filter_src != NULL ? rsc->filter_src : fts->buffers[plane];  const int filter_src_stride =
      rsc->filter_src != NULL ? rsc->filter_src_stride : fts->strides[is_uv];
  // TODO(yunqing): For now, only use optimized LR filter in decoder. Can be
  // also used in encoder.
  const int optimized_lr = 0;
  av2_loop_restoration_filter_unit(
      limits, rui, &rsi->boundaries, rlbs, tile_rect, rsc->tile_stripe0,
      is_uv && cm->seq_params.subsampling_x,
      is_uv && cm->seq_params.subsampling_y, bit_depth, filter_src,
      filter_src_stride, rsc->dst->buffers[plane], rsc->dst->strides[is_uv],
      rsc->plane_width, cm->seq_params.disable_loopfilters_across_tiles,
      optimized_lr, stripe_buf);

  return sse_restoration_unit(limits, rsc->src, rsc->dst, plane);
}

static int64_t try_restoration_unit(const RestSearchCtxt *rsc,
                                    const RestorationTileLimits *limits,
                                    const AV2PixelRect *tile_rect,
                                    const RestorationUnitInfo *rui) {
  return try_restoration_unit_with_buf(rsc, limits, tile_rect, rui,
                                       rsc->stripe_buf);
}

static void initialize_rui_for_nonsep_search(const RestSearchCtxt *rsc,
                                             RestorationUnitInfo *rui) {
  memset(rui, 0, sizeof(*rui));
  rui->wiener_class_id_restrict = -1;
  rui->wiener_class_id = rsc->cm->mi_params.wiener_class_id[rsc->plane];
  rui->wiener_class_id_stride =
      rsc->cm->mi_params.wiener_class_id_stride[rsc->plane];
  rui->tskip = rsc->cm->mi_params.tx_skip[rsc->plane];
  rui->tskip_stride = rsc->cm->mi_params.tx_skip_stride[rsc->plane];
  rui->base_qindex = rsc->cm->quant_params.base_qindex;
  if (rsc->plane != AVM_PLANE_Y)
    rui->qindex_offset = rsc->plane == AVM_PLANE_U
                             ? rsc->cm->quant_params.u_ac_delta_q
                             : rsc->cm->quant_params.v_ac_delta_q;
  else
    rui->qindex_offset = 0;
  rui->luma = rsc->luma;
  rui->luma_stride = rsc->luma_stride;
  rui->plane = rsc->plane;
  rui->wienerns_info.num_classes = rsc->num_filter_classes;
  rui->tskip_zero_flag = rsc->tskip_zero_flag;
  rui->skip_pcwiener_filtering = 0;
}

// Populates the mode-info of rui
static AVM_INLINE void set_rui_mbmi_index(const RestSearchCtxt *rsc,
                                          const RestorationTileLimits *limits,
                                          RestorationUnitInfo *rui) {
  const int ss_x = (rsc->plane > 0) && rsc->cm->seq_params.subsampling_x;
  const int ss_y = (rsc->plane > 0) && rsc->cm->seq_params.subsampling_y;
  const int start_mi_x = limits->h_start >> (MI_SIZE_LOG2 - ss_x);
  const int start_mi_y = limits->v_start >> (MI_SIZE_LOG2 - ss_y);
  const int mbmi_idx =
      get_mi_grid_idx(&rsc->cm->mi_params, start_mi_y, start_mi_x);
  rui->mbmi_ptr = rsc->cm->mi_params.mi_grid_base + mbmi_idx;
  rui->ss_x = ss_x;
  rui->ss_y = ss_y;
  rui->mi_stride = rsc->cm->mi_params.mi_stride;
  rui->lossless_segment = rsc->cm->features.lossless_segment;
  rui->cm = rsc->cm;
}

static int count_pc_wiener_bits() {
  // No side-information for now.
  return 0;
}

static void search_pc_wiener_unit(RestSearchCtxt *rsc,
                                  const RestorationTileLimits *limits,
                                  int rest_unit_idx, int64_t *bits_out,
                                  int64_t *sse_out) {
  RestUnitSearchInfo *rusi = &rsc->rusi[rest_unit_idx];

  const int bit_depth = rsc->cm->seq_params.bit_depth;
  const MACROBLOCK *const x = rsc->x;
  const int64_t bits_none = x->mode_costs.pc_wiener_restore_cost[0];

  const int pcwiener_disabled =
      rsc->plane > 0 ||
      (rsc->cm->seq_params.lr_tools_disable_mask[AVM_PLANE_Y] &
       (1 << RESTORE_PC_WIENER));

  // This routine is called (i) when the rtype = RESTORE_PC_WIENER or (ii) when
  // handling frame filters with rtype = RESTORE_WIENER_NONSEP.
  // (i) Run the full pc-wiener, i.e., don't skip, if pc-wiener is not disabled.
  // (Disabling can be accomplished by config or the plane being chroma.)
  // (ii) If disabled, skip only if the number of filter classes for frame
  // filters is one.
  bool skip_search = pcwiener_disabled && rsc->num_filter_classes == 1;
  if (rusi->bru_unit_skipped) {
    skip_search = true;
  }
  if (skip_search) {
    *bits_out = bits_none;
    *sse_out = rusi->sse[RESTORE_NONE];
    rusi->best_rtype[RESTORE_PC_WIENER - 1] = RESTORE_NONE;
    rusi->sse[RESTORE_PC_WIENER] = INT64_MAX;
    return;
  }

  RestorationUnitInfo rui;
  initialize_rui_for_nonsep_search(rsc, &rui);
  set_rui_mbmi_index(rsc, limits, &rui);
  // Only need the classification if running for frame filters.
  rui.skip_pcwiener_filtering = pcwiener_disabled ? 1 : 0;

  rui.restoration_type = RESTORE_PC_WIENER;
  rusi->sse[RESTORE_PC_WIENER] =
      try_restoration_unit(rsc, limits, &rsc->tile_rect, &rui);

  double cost_none = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, bits_none >> 4, rusi->sse[RESTORE_NONE], bit_depth);

  if (pcwiener_disabled) {
    rusi->best_rtype[RESTORE_PC_WIENER - 1] = RESTORE_NONE;
    *sse_out = rusi->sse[RESTORE_NONE];
    *bits_out = bits_none;
    return;
  }
  const int64_t bits_pc_wiener =
      x->mode_costs.pc_wiener_restore_cost[1] +
      (count_pc_wiener_bits() << AV2_PROB_COST_SHIFT);
  double cost_pc_wiener = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, bits_pc_wiener >> 4, rusi->sse[RESTORE_PC_WIENER], bit_depth);

  RestorationType rtype =
      (cost_pc_wiener < cost_none) ? RESTORE_PC_WIENER : RESTORE_NONE;
  rusi->best_rtype[RESTORE_PC_WIENER - 1] = rtype;

  *sse_out = rusi->sse[rtype];
  *bits_out = (cost_pc_wiener < cost_none) ? bits_pc_wiener : bits_none;
  // No side-information for now to copy to info.
}

static AVM_INLINE void search_pc_wiener_visitor(
    const RestorationTileLimits *limits, const AV2PixelRect *tile_rect,
    int rest_unit_idx, int rest_unit_idx_seq, void *priv,
    RestorationLineBuffers *rlbs) {
  (void)tile_rect;
  (void)rlbs;
  (void)rest_unit_idx_seq;

  RestSearchCtxt *rsc = (RestSearchCtxt *)priv;
  int64_t bits = 0;
  int64_t sse = 0;
  search_pc_wiener_unit(rsc, limits, rest_unit_idx, &bits, &sse);
  rsc->bits += bits;
  rsc->sse += sse;
}

// If limits != NULL, calculates error for current restoration unit.
// Otherwise, calculates error for all units in the stack using stored limits.
static int64_t calc_finer_tile_search_error(const RestSearchCtxt *rsc,
                                            const RestorationTileLimits *limits,
                                            const AV2PixelRect *tile,
                                            RestorationUnitInfo *rui) {
  int64_t err = 0;
  if (limits != NULL) {
    set_rui_mbmi_index(rsc, limits, rui);
    err = try_restoration_unit(rsc, limits, tile, rui);
  } else {
    Vector *current_unit_stack = rsc->unit_stack;
    Vector *current_unit_indices = rsc->unit_indices;
    int n = 0;
    int idx = *(int *)avm_vector_const_get(current_unit_indices, n);
    VECTOR_FOR_EACH(current_unit_stack, listed_unit) {
      RstUnitSnapshot *old_unit = (RstUnitSnapshot *)(listed_unit.pointer);
      if (old_unit->rest_unit_idx == idx && !rsc->rusi[idx].bru_unit_skipped) {
        set_rui_mbmi_index(rsc, &old_unit->limits, rui);
        err += try_restoration_unit(rsc, &old_unit->limits, tile, rui);
        n++;
        if (n >= (int)current_unit_indices->size) break;
        idx = *(int *)avm_vector_const_get(current_unit_indices, n);
      }
    }
  }
  return err;
}

// This function resets the dst buffers using the correct filters.
static int64_t reset_unit_stack_dst_buffers(const RestSearchCtxt *rsc,
                                            const RestorationTileLimits *limits,
                                            const AV2PixelRect *tile,
                                            RestorationUnitInfo *rui) {
  int64_t err = 0;
  if (limits != NULL) {
    err = try_restoration_unit(rsc, limits, tile, rui);
  } else {
    Vector *current_unit_stack = rsc->unit_stack;
    Vector *current_unit_indices = rsc->unit_indices;
    const int last_idx =
        ((RstUnitSnapshot *)avm_vector_back(current_unit_stack))->rest_unit_idx;

    // Will update filters in rui as we go along. Buffer the rui filters here.
    WienerNonsepInfo last_unit_filters = rui->wienerns_info;
    int n = 0;
    int idx = *(int *)avm_vector_const_get(current_unit_indices, n);
    VECTOR_FOR_EACH(current_unit_stack, listed_unit) {
      RstUnitSnapshot *old_unit = (RstUnitSnapshot *)(listed_unit.pointer);
      RestUnitSearchInfo *old_rusi = &rsc->rusi[old_unit->rest_unit_idx];

      if (old_unit->rest_unit_idx == idx) {
        if (idx == last_idx) {
          // Use the input filters on the last unit.
          copy_nsfilter_taps(&rui->wienerns_info, &last_unit_filters);
        } else {
          // Revert to old unit's filters.
          copy_nsfilter_taps(&rui->wienerns_info, &old_rusi->wienerns_info);
        }
        set_rui_mbmi_index(rsc, &old_unit->limits, rui);
        err += try_restoration_unit(rsc, &old_unit->limits, tile, rui);
        n++;
        if (n >= (int)current_unit_indices->size) break;
        idx = *(int *)avm_vector_const_get(current_unit_indices, n);
      }
    }
#ifndef NDEBUG
    {
      const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
          rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);
      assert(check_wienerns_eq(&rui->wienerns_info, &last_unit_filters,
                               nsfilter_params->ncoeffs, ALL_WIENERNS_CLASSES));
    }
#endif  // NDEBUG
  }
  return err;
}

static AVM_INLINE void search_norestore_visitor(
    const RestorationTileLimits *limits, const AV2PixelRect *tile_rect,
    int rest_unit_idx, int rest_unit_idx_seq, void *priv,
    RestorationLineBuffers *rlbs) {
  (void)tile_rect;
  (void)rlbs;
  (void)rest_unit_idx_seq;

  RestSearchCtxt *rsc = (RestSearchCtxt *)priv;
  RestUnitSearchInfo *rusi = &rsc->rusi[rest_unit_idx];
  if (rusi->bru_unit_skipped) {
    rusi->sse[RESTORE_NONE] = 0;
    return;
  }
  rusi->sse[RESTORE_NONE] = sse_restoration_unit(
      limits, rsc->src, &rsc->cm->cur_frame->buf, rsc->plane);

  rsc->sse += rusi->sse[RESTORE_NONE];
}

static int64_t count_wienerns_bits(
    int plane, const ModeCosts *mode_costs,
    const WienerNonsepInfo *wienerns_info, const WienerNonsepInfoBank *bank,
    const WienernsFilterParameters *nsfilter_params, int wiener_class_id,
    int64_t bit_limit) {
  (void)mode_costs;
  int is_uv = (plane != AVM_PLANE_Y);
  int64_t bits = 0;
  int skip_filter_write_for_class[WIENERNS_MAX_CLASSES] = { 0 };
  int ref_for_class[WIENERNS_MAX_CLASSES] = { 0 };

  int c_id_begin = 0;
  int c_id_end = wienerns_info->num_classes;
  if (wiener_class_id != ALL_WIENERNS_CLASSES) {
    c_id_begin = wiener_class_id;
    c_id_end = wiener_class_id + 1;
  }
  for (int c_id = c_id_begin; bank && c_id < c_id_end; ++c_id) {
    const int ref = wienerns_info->bank_ref_for_class[c_id];
    const WienerNonsepInfo *ref_wienerns_info =
        av2_constref_from_wienerns_bank(bank, ref, c_id);
    const int equal_ref = check_wienerns_eq(wienerns_info, ref_wienerns_info,
                                            nsfilter_params->ncoeffs, c_id);
    for (int k = 0; k < bank->bank_size_for_class[c_id] - 1; ++k) {
      const int match = (k == ref);
      bits += (1 << AV2_PROB_COST_SHIFT);
      if (match) break;
    }
    bits += mode_costs->merged_param_cost[equal_ref];
    if (bits > bit_limit) return bits;
    skip_filter_write_for_class[c_id] = equal_ref;
    ref_for_class[c_id] = ref;
  }
  const int(*length_cost)[2] = mode_costs->wienerns_length_cost;
  const int *uv_sym_cost = mode_costs->wienerns_uv_sym_cost;
  const int(*cost_4part)[4] = mode_costs->wienerns_4part_cost;
  const int(*wienerns_coeffs)[WIENERNS_COEFCFG_LEN] = nsfilter_params->coeffs;

  assert(c_id_begin >= 0);
  assert(c_id_end <= WIENERNS_MAX_CLASSES);
  WienerNonsepInfo def_wienerns_info;
  if (!bank)
    set_default_wienerns_fromparams(&def_wienerns_info, c_id_end,
                                    nsfilter_params);
  for (int c_id = c_id_begin; c_id < c_id_end; ++c_id) {
    if (skip_filter_write_for_class[c_id]) continue;
    const WienerNonsepInfo *ref_wienerns_info;
    if (bank) {
      ref_wienerns_info =
          av2_constref_from_wienerns_bank(bank, ref_for_class[c_id], c_id);
    } else {
      ref_wienerns_info = &def_wienerns_info;
    }

    const int16_t *wienerns_info_nsfilter =
        const_nsfilter_taps(wienerns_info, c_id);
    const int16_t *ref_wienerns_info_nsfilter =
        const_nsfilter_taps(ref_wienerns_info, c_id);

    const int beg_feat = 0;
    int end_feat = nsfilter_params->ncoeffs;
    int ncoeffs1, ncoeffs2;
    int ncoeffs =
        config2ncoeffs(&nsfilter_params->nsfilter_config, &ncoeffs1, &ncoeffs2);
    assert(nsfilter_params->ncoeffs == ncoeffs);
    (void)ncoeffs;
    int s;
    for (s = 0; s < nsfilter_params->nsubsets; ++s) {
      int i;
      for (i = 0; i < end_feat; ++i) {
        if (nsfilter_params->subset_config[s][i] == 0 &&
            wienerns_info_nsfilter[i] != 0)
          break;
      }
      if (i == end_feat) break;
    }
    assert(s < nsfilter_params->nsubsets);
    int s_ = s;
    for (int i = 0; i < nsfilter_params->nsubsets - 1; ++i) {
      const int filter_length_bit = (s_ > 0);
      bits += length_cost[is_uv][filter_length_bit];
      if (bits > bit_limit) return bits;
      if (!filter_length_bit) break;
      s_--;
    }
    assert((end_feat & 1) == 0);

    int sym = 1;
    if (!skip_sym_bit(nsfilter_params, s)) {
      for (int i = beg_feat; i < end_feat; i++) {
        if (!nsfilter_params->subset_config[s][i]) continue;
        const int is_asym_coeff =
            (i < nsfilter_params->nsfilter_config.asymmetric ||
             (i >= ncoeffs1 &&
              i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
        if (!is_asym_coeff) continue;
        if (wienerns_info_nsfilter[i + 1] != wienerns_info_nsfilter[i]) {
          sym = 0;
          break;
        }
        i++;
      }
      assert(is_uv);
      bits += uv_sym_cost[sym];
      if (bits > bit_limit) return bits;
    }

    for (int i = beg_feat; i < end_feat; ++i) {
      if (!nsfilter_params->subset_config[s][i]) continue;
      const int is_asym_coeff =
          (i < nsfilter_params->nsfilter_config.asymmetric ||
           (i >= ncoeffs1 &&
            i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
      bits += avm_count_4part_wref(
          ref_wienerns_info_nsfilter[i] -
              wienerns_coeffs[i - beg_feat][WIENERNS_MIN_ID],
          wienerns_info_nsfilter[i] -
              wienerns_coeffs[i - beg_feat][WIENERNS_MIN_ID],
          cost_4part[wienerns_coeffs[i - beg_feat][WIENERNS_PAR_ID]],
          wienerns_coeffs[i - beg_feat][WIENERNS_BIT_ID], AV2_PROB_COST_SHIFT);
      if (bits > bit_limit) return bits;
      if (sym && is_asym_coeff) {
        // Don't code symmetrical taps
        assert(wienerns_info_nsfilter[i + 1] == wienerns_info_nsfilter[i]);
        i += 1;
      }
    }
  }
  return bits;
}

static int64_t count_wienerns_bits_set_limit(
    int plane, const ModeCosts *mode_costs, WienerNonsepInfo *info,
    const WienerNonsepInfoBank *bank,
    const WienernsFilterParameters *nsfilter_params, int wiener_class_id,
    int64_t bit_limit) {
  // TODO: Add match_indices bits when needed.
  int64_t total_bits = 0;
  int c_id_begin = 0;
  int c_id_end = info->num_classes;
  if (wiener_class_id != ALL_WIENERNS_CLASSES) {
    c_id_begin = wiener_class_id;
    c_id_end = wiener_class_id + 1;
  }
  for (int c_id = c_id_begin; c_id < c_id_end; ++c_id) {
    int64_t best_bits = INT64_MAX;
    int best_ref = -1;
    for (int ref = 0;
         ref < AVMMAX(1, bank ? bank->bank_size_for_class[c_id] : 0); ++ref) {
      info->bank_ref_for_class[c_id] = ref;
      int64_t ceiling = best_bits;
      if (bit_limit != INT64_MAX) {
        const int64_t remaining = bit_limit - total_bits;
        if (remaining < ceiling) ceiling = remaining;
      }
      const int64_t bits = count_wienerns_bits(
          plane, mode_costs, info, bank, nsfilter_params, c_id, ceiling);
      if (bits < best_bits) {
        best_bits = bits;
        best_ref = ref;
      }
    }
    if (best_bits > bit_limit - total_bits) {
      info->bank_ref_for_class[c_id] = AVMMAX(0, best_ref);
      return best_bits;
    }
    total_bits += best_bits;
    info->bank_ref_for_class[c_id] = AVMMAX(0, best_ref);
  }
  return total_bits;
}

static int64_t count_wienerns_bits_set(
    int plane, const ModeCosts *mode_costs, WienerNonsepInfo *info,
    const WienerNonsepInfoBank *bank,
    const WienernsFilterParameters *nsfilter_params, int wiener_class_id) {
  return count_wienerns_bits_set_limit(plane, mode_costs, info, bank,
                                       nsfilter_params, wiener_class_id,
                                       INT64_MAX);
}

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) > (b) ? (b) : (a))

#define FINER_UPDATE_BANK 1
static void initialize_bank_with_best_frame_filter_match(
    const RestSearchCtxt *rsc, WienerNonsepInfo *filter,
    WienerNonsepInfoBank *bank, int reset_dict);

static int get_subset_from_nsfilter(
    const WienernsFilterParameters *nsfilter_params, int16_t *nsfilter) {
  const int beg_feat = 0;
  const int end_feat = nsfilter_params->ncoeffs;
  for (int s = 0; s < nsfilter_params->nsubsets; ++s) {
    int i;
    for (i = beg_feat; i < end_feat; ++i) {
      if (!nsfilter_params->subset_config[s][i] && nsfilter[i]) break;
    }
    if (i == end_feat) return s;
  }
  return -1;
}

#define WNS_EVAL_CACHE_CAP 64
typedef struct {
  int num_classes;
  int class_restrict;
  int64_t err;
  int16_t taps[WIENERNS_MAX_CLASSES * WIENERNS_TAPS_MAX];
} WnsEvalCacheEntry;

typedef struct {
  int count;
  // Compact hash column checked before touching the tap payload records.
  uint32_t hashes[WNS_EVAL_CACHE_CAP];
  WnsEvalCacheEntry entries[WNS_EVAL_CACHE_CAP];
} WnsEvalCache;

static AVM_INLINE uint32_t wns_hash_filter(const WienerNonsepInfo *info,
                                           int class_restrict) {
  const uint16_t *taps = (const uint16_t *)info->allfiltertaps;
  const int ntaps = info->num_classes * WIENERNS_TAPS_MAX;
  // Four independent polynomial limbs break the serial multiply dependency.
  uint32_t h0 = 2166136261u;
  uint32_t h1 = 0x9e3779b9u;
  uint32_t h2 = 0x85ebca6bu;
  uint32_t h3 = 0xc2b2ae35u;
  int i = 0;
  for (; i + 3 < ntaps; i += 4) {
    h0 = (h0 ^ taps[i + 0]) * 16777619u;
    h1 = (h1 ^ taps[i + 1]) * 16777619u;
    h2 = (h2 ^ taps[i + 2]) * 16777619u;
    h3 = (h3 ^ taps[i + 3]) * 16777619u;
  }
  for (; i < ntaps; ++i) {
    switch (i & 3) {
      case 0: h0 = (h0 ^ taps[i]) * 16777619u; break;
      case 1: h1 = (h1 ^ taps[i]) * 16777619u; break;
      case 2: h2 = (h2 ^ taps[i]) * 16777619u; break;
      default: h3 = (h3 ^ taps[i]) * 16777619u; break;
    }
  }
  uint32_t h = (h0 ^ ((h1 << 7) | (h1 >> 25))) ^
               ((h2 << 13) | (h2 >> 19)) ^
               ((h3 << 21) | (h3 >> 11));
  h = (h ^ (uint32_t)info->num_classes) * 16777619u;
  h = (h ^ (uint32_t)class_restrict) * 16777619u;
  return h;
}

static int wns_eval_cache_lookup(const WnsEvalCache *cache,
                                 const WienerNonsepInfo *info, int class_restrict,
                                 uint32_t hash, int64_t *err) {
  const size_t tap_bytes = (size_t)info->num_classes * WIENERNS_TAPS_MAX *
                           sizeof(int16_t);
  const int count = cache->count;
  int i = 0;
  for (; i + 4 <= count; i += 4) {
    const uint32_t *h = cache->hashes + i;
    if (!((h[0] == hash) | (h[1] == hash) | (h[2] == hash) | (h[3] == hash)))
      continue;
    for (int k = 0; k < 4; ++k) {
      if (h[k] != hash) continue;
      const WnsEvalCacheEntry *entry = &cache->entries[i + k];
      if (entry->num_classes != info->num_classes ||
          entry->class_restrict != class_restrict)
        continue;
      if (memcmp(entry->taps, info->allfiltertaps, tap_bytes) == 0) {
        *err = entry->err;
        return 1;
      }
    }
  }
  for (; i < count; ++i) {
    if (cache->hashes[i] != hash) continue;
    const WnsEvalCacheEntry *entry = &cache->entries[i];
    if (entry->num_classes != info->num_classes ||
        entry->class_restrict != class_restrict)
      continue;
    if (memcmp(entry->taps, info->allfiltertaps, tap_bytes) == 0) {
      *err = entry->err;
      return 1;
    }
  }
  return 0;
}

static void wns_eval_cache_insert(WnsEvalCache *cache,
                                  const WienerNonsepInfo *info, int class_restrict,
                                  uint32_t hash, int64_t err) {
  if (cache->count >= WNS_EVAL_CACHE_CAP) return;
  const int idx = cache->count++;
  cache->hashes[idx] = hash;
  WnsEvalCacheEntry *entry = &cache->entries[idx];
  entry->num_classes = info->num_classes;
  entry->class_restrict = class_restrict;
  entry->err = err;
  memcpy(entry->taps, info->allfiltertaps,
         (size_t)info->num_classes * WIENERNS_TAPS_MAX * sizeof(int16_t));
}

typedef struct {
  int64_t *best_err;
  double *best_cost;
  WienerNonsepInfo *best;
  WienerNonsepInfoBank **ref_bank_ptr;
  WienerNonsepInfoBank **cur_bank_ptr;
  int *reset_dict;
  const RstUnitStats *unit_stats;
  WnsEvalCache *eval_cache;
  int class_bits_valid;
  int last_c_id;
  int64_t cached_bits;
  int64_t class_bits[WIENERNS_MAX_CLASSES];
} FinerSearchState;

static int eval_wienerns_candidate(
    const RestSearchCtxt *rsc, const RestorationTileLimits *limits,
    const AV2PixelRect *tile_rect, RestorationUnitInfo *rui,
    const WienernsFilterParameters *nsfilter_params, int wiener_class_id,
    int c_id, FinerSearchState *st) {
  const MACROBLOCK *const x = rsc->x;
  if (rsc->frame_filters_on) {
    initialize_bank_with_best_frame_filter_match(
        rsc, &rui->wienerns_info, *st->cur_bank_ptr, *st->reset_dict);
    *st->reset_dict = 0;
  }
  int64_t bits;
  if (!rsc->frame_filters_on &&
      wiener_class_id == ALL_WIENERNS_CLASSES && st->class_bits_valid) {
    if (st->last_c_id != c_id) {
      if (st->last_c_id >= 0) {
        const int64_t prev_bits = count_wienerns_bits_set(
            rsc->plane, &x->mode_costs, &rui->wienerns_info,
            *st->cur_bank_ptr, nsfilter_params, st->last_c_id);
        st->cached_bits += prev_bits - st->class_bits[st->last_c_id];
        st->class_bits[st->last_c_id] = prev_bits;
      }
      st->last_c_id = c_id;
    }
    const int64_t c_bits = count_wienerns_bits_set(
        rsc->plane, &x->mode_costs, &rui->wienerns_info, *st->cur_bank_ptr,
        nsfilter_params, c_id);
    bits = st->cached_bits - st->class_bits[c_id] + c_bits;
    st->class_bits[c_id] = c_bits;
    st->cached_bits = bits;
  } else {
    const int c_id_for_bits =
        wiener_class_id == ALL_WIENERNS_CLASSES ? ALL_WIENERNS_CLASSES : c_id;
    bits = count_wienerns_bits_set(
        rsc->plane, &x->mode_costs, &rui->wienerns_info, *st->cur_bank_ptr,
        nsfilter_params, c_id_for_bits);
  }
  const int bit_depth = rsc->cm->seq_params.bit_depth;
  // Distortion is nonnegative, so a candidate whose rate alone already
  // reaches the best cost can never win; skip filtering it.
  const double rate_only_cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, bits >> 4, 0, bit_depth);
  if (rate_only_cost >= *st->best_cost) return 0;
  if (st->unit_stats != NULL &&
      wienerns_candidate_pruned_by_quadratic(
          rsc, st->unit_stats->A, st->unit_stats->b,
          st->unit_stats->real_sse, &rui->wienerns_info, nsfilter_params, bits,
          *st->best_cost)) {
    return 0;
  }
  const uint32_t cache_hash = wns_hash_filter(
      &rui->wienerns_info, rui->wiener_class_id_restrict);
  int64_t err;
  if (wns_eval_cache_lookup(st->eval_cache, &rui->wienerns_info,
                            rui->wiener_class_id_restrict, cache_hash,
                            &err)) {
    const double cached_cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
        rsc->rdmult, bits >> 4, err, bit_depth);
    if (cached_cost >= *st->best_cost) return 0;
    // The cached proposal wins: regenerate dst before committing it.
    err = calc_finer_tile_search_error(rsc, limits, tile_rect, rui);
  } else {
    err = calc_finer_tile_search_error(rsc, limits, tile_rect, rui);
    wns_eval_cache_insert(st->eval_cache, &rui->wienerns_info,
                          rui->wiener_class_id_restrict, cache_hash, err);
  }
  const double cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, bits >> 4, err, bit_depth);
  if (cost >= *st->best_cost) return 0;
  *st->best_err = err;
  *st->best_cost = cost;
  copy_nsfilter_taps_for_class(st->best, &rui->wienerns_info, c_id);
  if (rsc->frame_filters_on) {
    WienerNonsepInfoBank *tmp_ptr = *st->ref_bank_ptr;
    *st->ref_bank_ptr = *st->cur_bank_ptr;
    *st->cur_bank_ptr = tmp_ptr;
  }
  return 1;
}

// After a per-class refinement pass, restore class c_id's taps to the best
// found and recompute dst so it reflects the winning filter. No-op unless more
// than one class is in play and a class restriction is active.
static void finer_reestablish_dst(const RestSearchCtxt *rsc,
                                  const RestorationTileLimits *limits,
                                  const AV2PixelRect *tile_rect,
                                  RestorationUnitInfo *rui,
                                  const WienerNonsepInfo *best, int c_id,
                                  int c_id_begin, int c_id_end) {
  if (c_id_end - c_id_begin > 1 && rui->wiener_class_id_restrict != -1) {
    copy_nsfilter_taps_for_class(&rui->wienerns_info, best, c_id);
    calc_finer_tile_search_error(rsc, limits, tile_rect, rui);
  }
}

static int64_t finer_tile_search_wienerns(
    const RestSearchCtxt *rsc, const RestorationTileLimits *limits,
    const AV2PixelRect *tile_rect, RestorationUnitInfo *rui,
    const WienernsFilterParameters *nsfilter_params, int ext_search,
    const WienerNonsepInfoBank *reference_wienerns_bank, int wiener_class_id,
    const RstUnitStats *unit_stats) {
  assert(rsc->plane == rui->plane);
  const MACROBLOCK *const x = rsc->x;
  // WienerNonsepInfo curr = rui->wienerns_info;
  WienerNonsepInfo best = rui->wienerns_info;
  WienerNonsepInfoBank tmp_bank;
  WienerNonsepInfoBank work_bank;
  WienerNonsepInfoBank *ref_bank_ptr;
  WienerNonsepInfoBank *cur_bank_ptr;
  if (rsc->frame_filters_on) {
    // If frame filters are on ref_bank_ptr points to the bank matched to the
    // best filters. work_bank is used in trials and gets swapped with
    // ref_bank_ptr as needed.
    tmp_bank = *reference_wienerns_bank;
    ref_bank_ptr = &tmp_bank;
    work_bank = *reference_wienerns_bank;
    cur_bank_ptr = &work_bank;
  } else {
    // The bank is immutable during ordinary per-RU refinement; reference it
    // directly instead of snapshotting it for every candidate.
    ref_bank_ptr = (WienerNonsepInfoBank *)reference_wienerns_bank;
    cur_bank_ptr = ref_bank_ptr;
  }

  const int num_feat = nsfilter_params->ncoeffs;
  const int beg_feat = 0;
  const int end_feat = nsfilter_params->ncoeffs;
  int c_id_begin = wiener_class_id;
  int c_id_end = wiener_class_id + 1;
  rui->wiener_class_id_restrict = wiener_class_id;
  if (wiener_class_id == ALL_WIENERNS_CLASSES) {
    c_id_begin = 0;
    c_id_end = rui->wienerns_info.num_classes;
    rui->wiener_class_id_restrict = -1;
  }
  int64_t best_err = calc_finer_tile_search_error(rsc, limits, tile_rect, rui);
  WnsEvalCache eval_cache;
  eval_cache.count = 0;
  wns_eval_cache_insert(
      &eval_cache, &rui->wienerns_info, rui->wiener_class_id_restrict,
      wns_hash_filter(&rui->wienerns_info, rui->wiener_class_id_restrict),
      best_err);
  // When wiener_class_id != ALL_WIENERNS_CLASSES we are calculating bits for
  // wiener_class_id only since that is the filter we are changing. Should be OK
  // since bits for classes outside wiener_class_id are not needed for decisions
  // in this fn.
  int64_t best_bits =
      count_wienerns_bits_set(rsc->plane, &x->mode_costs, &rui->wienerns_info,
                              cur_bank_ptr, nsfilter_params, wiener_class_id);
  double best_cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, best_bits >> 4, best_err, rsc->cm->seq_params.bit_depth);

  const int(*wienerns_coeffs)[WIENERNS_COEFCFG_LEN] = nsfilter_params->coeffs;
  int ncoeffs1, ncoeffs2;
  int ncoeffs =
      config2ncoeffs(&nsfilter_params->nsfilter_config, &ncoeffs1, &ncoeffs2);
  assert(nsfilter_params->ncoeffs == ncoeffs);
  (void)ncoeffs;

  int reset_dict = 1;
  FinerSearchState st = { &best_err,      &best_cost, &best,
                          &ref_bank_ptr,  &cur_bank_ptr, &reset_dict,
                          unit_stats,     &eval_cache };
  if (!rsc->frame_filters_on &&
      wiener_class_id == ALL_WIENERNS_CLASSES) {
    int64_t sum = 0;
    for (int cid = 0; cid < rui->wienerns_info.num_classes; ++cid) {
      const int64_t cbits = count_wienerns_bits_set(
          rsc->plane, &x->mode_costs, &rui->wienerns_info, cur_bank_ptr,
          nsfilter_params, cid);
      st.class_bits[cid] = cbits;
      sum += cbits;
    }
    assert(sum == best_bits);
    st.cached_bits = best_bits;
    st.class_bits_valid = 1;
    st.last_c_id = -1;
  }
  if (rsc->frame_filters_on) {
    assert(wiener_class_id == ALL_WIENERNS_CLASSES);
    copy_nsfilter_taps(&rui->wienerns_info, &best);
    cur_bank_ptr = &work_bank;
    for (int c_id = c_id_begin; c_id < c_id_end; ++c_id) {
      const int bank_ref = 0;
      copy_nsfilter_taps_for_class(
          &rui->wienerns_info,
          av2_constref_from_wienerns_bank(ref_bank_ptr, bank_ref, c_id), c_id);
      rui->wiener_class_id_restrict = c_id;

      if (!eval_wienerns_candidate(rsc, limits, tile_rect, rui, nsfilter_params,
                                   wiener_class_id, c_id, &st)) {
        copy_nsfilter_taps_for_class(&rui->wienerns_info, &best, c_id);
        // Re-establish dst.
        if (c_id_end - c_id_begin > 1 && rui->wiener_class_id_restrict != -1) {
          calc_finer_tile_search_error(rsc, limits, tile_rect, rui);
        }
      }
    }
    copy_nsfilter_taps(&rui->wienerns_info, &best);
    *cur_bank_ptr = *ref_bank_ptr;
  }

  const int refine_iters = rsc->lpf_sf->wienerns_refine_iters;
  for (int c_id = c_id_begin; c_id < c_id_end; ++c_id) {
    int16_t *best_nsfilter = nsfilter_taps(&best, c_id);
    // int16_t *curr_nsfilter = nsfilter_taps(&curr, c_id);
    int16_t *rui_wienerns_info_nsfilter =
        nsfilter_taps(&rui->wienerns_info, c_id);

    const int subset =
        get_subset_from_nsfilter(nsfilter_params, rui_wienerns_info_nsfilter);
    assert(subset != -1);

    // calc_finer_tile_search_error() above sets dst. Update only parts of dst
    // relevant to c_id.
    rui->wiener_class_id_restrict = c_id;
    int src_range = 2;

    int sym = 1;
    int skip_sym = skip_sym_bit(nsfilter_params, subset);
    if (!skip_sym) {
      for (int i = beg_feat; i < end_feat; i++) {
        if (!nsfilter_params->subset_config[subset][i]) continue;
        const int is_asym_coeff =
            (i < nsfilter_params->nsfilter_config.asymmetric ||
             (i >= ncoeffs1 &&
              i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
        if (!is_asym_coeff) continue;
        if (is_asym_coeff && rui_wienerns_info_nsfilter[i + 1] !=
                                 rui_wienerns_info_nsfilter[i]) {
          sym = 0;
          break;
        }
        i++;
      }
    }
    if (skip_sym != 1 && sym) {  // Forced symmetry taps search
      int no_improv = 1;
      for (int s = 0; s < refine_iters; ++s) {
        for (int i = beg_feat; i < end_feat; i++) {
          if (!nsfilter_params->subset_config[subset][i]) continue;
          const int is_asym_coeff =
              (i < nsfilter_params->nsfilter_config.asymmetric ||
               (i >= ncoeffs1 &&
                i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
          if (!is_asym_coeff) continue;
          int cval = (rui_wienerns_info_nsfilter[i] +
                      rui_wienerns_info_nsfilter[i + 1]) /
                     2;
          int cmin = MAX(cval - src_range,
                         wienerns_coeffs[i - beg_feat][WIENERNS_MIN_ID]);
          int cmax =
              MIN(cval + src_range,
                  wienerns_coeffs[i - beg_feat][WIENERNS_MIN_ID] +
                      (1 << wienerns_coeffs[i - beg_feat][WIENERNS_BIT_ID]));
          for (int ci = cmin; ci < cmax; ++ci) {
            rui_wienerns_info_nsfilter[i] = ci;
            rui_wienerns_info_nsfilter[i + 1] = ci;
            if (eval_wienerns_candidate(rsc, limits, tile_rect, rui,
                                        nsfilter_params, wiener_class_id, c_id,
                                        &st))
              no_improv = 0;
          }
          rui_wienerns_info_nsfilter[i] = best_nsfilter[i];
          rui_wienerns_info_nsfilter[i + 1] = best_nsfilter[i + 1];
          i++;
        }
        if (no_improv) {
          break;
        }
        copy_nsfilter_taps_for_class(&rui->wienerns_info, &best, c_id);
      }
    }

    for (int s = 0; s < refine_iters; ++s) {
      int no_improv = 1;
      for (int i = beg_feat; i < end_feat; ++i) {
        if (!nsfilter_params->subset_config[subset][i]) continue;
        const int is_asym_coeff =
            (i < nsfilter_params->nsfilter_config.asymmetric ||
             (i >= ncoeffs1 &&
              i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
        if (is_asym_coeff && skip_sym == 2) continue;
        int cval = rui_wienerns_info_nsfilter[i];
        int cmin = MAX(rui_wienerns_info_nsfilter[i] - src_range,
                       wienerns_coeffs[i - beg_feat][WIENERNS_MIN_ID]);
        int cmax =
            MIN(rui_wienerns_info_nsfilter[i] + src_range,
                wienerns_coeffs[i - beg_feat][WIENERNS_MIN_ID] +
                    (1 << wienerns_coeffs[i - beg_feat][WIENERNS_BIT_ID]));

        for (int ci = cmin; ci < cmax; ++ci) {
          if (ci == cval) {
            continue;
          }
          rui_wienerns_info_nsfilter[i] = ci;
          if (eval_wienerns_candidate(rsc, limits, tile_rect, rui,
                                      nsfilter_params, wiener_class_id, c_id,
                                      &st))
            no_improv = 0;
        }
        rui_wienerns_info_nsfilter[i] = best_nsfilter[i];
      }
      if (no_improv) {
        break;
      }
      copy_nsfilter_taps_for_class(&rui->wienerns_info, &best, c_id);
      // copy_nsfilter_taps_for_class(&curr, &rui->wienerns_info, c_id);
    }
    if (refine_iters)
      finer_reestablish_dst(rsc, limits, tile_rect, rui, &best, c_id,
                            c_id_begin, c_id_end);
  }
  copy_nsfilter_taps(&rui->wienerns_info, &best);
  if (rsc->frame_filters_on) {
    *cur_bank_ptr = *ref_bank_ptr;
  }

  if (!ext_search) return best_err;

  // Try reducing filter complexity by forcing asymmetrical parts
  // to be symmetrical
  if (nsfilter_params->nsfilter_config.asymmetric +
          nsfilter_params->nsfilter_config.asymmetric2 >
      0) {
    for (int c_id = c_id_begin; c_id < c_id_end; ++c_id) {
      int16_t *rui_wienerns_info_nsfilter =
          nsfilter_taps(&rui->wienerns_info, c_id);
      const int subset =
          get_subset_from_nsfilter(nsfilter_params, rui_wienerns_info_nsfilter);
      assert(subset != -1);
      rui->wiener_class_id_restrict = c_id;
      for (int i = beg_feat; i < end_feat; i++) {
        if (!nsfilter_params->subset_config[subset][i]) continue;
        const int is_asym_coeff =
            (i < nsfilter_params->nsfilter_config.asymmetric ||
             (i >= ncoeffs1 &&
              i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
        if (!is_asym_coeff) continue;
        int avg = ROUND_POWER_OF_TWO(
            rui_wienerns_info_nsfilter[i] + rui_wienerns_info_nsfilter[i + 1],
            1);
        rui_wienerns_info_nsfilter[i] = avg;
        rui_wienerns_info_nsfilter[i + 1] = avg;
        i++;
      }
      if (!eval_wienerns_candidate(rsc, limits, tile_rect, rui, nsfilter_params,
                                   wiener_class_id, c_id, &st)) {
        copy_nsfilter_taps_for_class(&rui->wienerns_info, &best, c_id);
      }
      finer_reestablish_dst(rsc, limits, tile_rect, rui, &best, c_id,
                            c_id_begin, c_id_end);
    }
    copy_nsfilter_taps(&rui->wienerns_info, &best);
    if (rsc->frame_filters_on) {
#if FINER_UPDATE_BANK
      *cur_bank_ptr = *ref_bank_ptr;
#endif  // FINER_UPDATE_BANK
    }
  }

  // Try reduced filters by forcing trailing coeffs to 0
  assert((end_feat & 1) == 0);
  for (int c_id = c_id_begin; c_id < c_id_end; ++c_id) {
    int16_t *rui_wienerns_info_nsfilter =
        nsfilter_taps(&rui->wienerns_info, c_id);
    const int subset =
        get_subset_from_nsfilter(nsfilter_params, rui_wienerns_info_nsfilter);
    assert(subset != -1);
    rui->wiener_class_id_restrict = c_id;

    for (int s = 0; s < subset; ++s) {
      for (int i = beg_feat; i < end_feat; ++i) {
        if (!nsfilter_params->subset_config[s][i])
          rui_wienerns_info_nsfilter[i] = 0;
      }
      if (!eval_wienerns_candidate(rsc, limits, tile_rect, rui, nsfilter_params,
                                   wiener_class_id, c_id, &st)) {
        copy_nsfilter_taps_for_class(&rui->wienerns_info, &best, c_id);
      }
    }
    finer_reestablish_dst(rsc, limits, tile_rect, rui, &best, c_id, c_id_begin,
                          c_id_end);
  }
  copy_nsfilter_taps(&rui->wienerns_info, &best);
  if (rsc->frame_filters_on) {
    *cur_bank_ptr = *ref_bank_ptr;
  }

  if (ext_search == 1) return best_err;

  const int src_steps[][2] = {
    { 1, -1 }, { -1, 1 }, { 1, 1 },  { -1, -1 }, { 2, 1 },   { 1, 2 },
    { -2, 1 }, { 1, -2 }, { 2, -1 }, { -1, 2 },  { -2, -1 }, { -1, -2 },
  };
  const int nsrc_steps = sizeof(src_steps) / (2 * sizeof(src_steps[0][0]));
  for (int c_id = c_id_begin; c_id < c_id_end; ++c_id) {
    int16_t *rui_wienerns_info_nsfilter =
        nsfilter_taps(&rui->wienerns_info, c_id);
    // int16_t *curr_nsfilter = nsfilter_taps(&curr, c_id);
    int16_t *best_nsfilter = nsfilter_taps(&best, c_id);
    rui->wiener_class_id_restrict = c_id;
    for (int s = 0; s < refine_iters; ++s) {
      int no_improv = 1;
      for (int i = beg_feat + (num_feat & 1); i < end_feat; i += 2) {
        int cmin[2] = { wienerns_coeffs[i - beg_feat][WIENERNS_MIN_ID],
                        wienerns_coeffs[i + 1 - beg_feat][WIENERNS_MIN_ID] };
        int cmax[2] = {
          wienerns_coeffs[i - beg_feat][WIENERNS_MIN_ID] +
              (1 << wienerns_coeffs[i - beg_feat][WIENERNS_BIT_ID]),
          wienerns_coeffs[i + 1 - beg_feat][WIENERNS_MIN_ID] +
              (1 << wienerns_coeffs[i + 1 - beg_feat][WIENERNS_BIT_ID])
        };

        for (int ci = 0; ci < nsrc_steps; ++ci) {
          rui_wienerns_info_nsfilter[i] = best_nsfilter[i] + src_steps[ci][0];
          rui_wienerns_info_nsfilter[i + 1] =
              best_nsfilter[i + 1] + src_steps[ci][1];
          if (rui_wienerns_info_nsfilter[i] < cmin[0] ||
              rui_wienerns_info_nsfilter[i] >= cmax[0] ||
              rui_wienerns_info_nsfilter[i + 1] < cmin[1] ||
              rui_wienerns_info_nsfilter[i + 1] >= cmax[1]) {
            copy_nsfilter_taps_for_class(&rui->wienerns_info, &best, c_id);
            continue;
          }
          if (eval_wienerns_candidate(rsc, limits, tile_rect, rui,
                                      nsfilter_params, wiener_class_id, c_id,
                                      &st))
            no_improv = 0;
        }
        rui_wienerns_info_nsfilter[i] = best_nsfilter[i];
        rui_wienerns_info_nsfilter[i + 1] = best_nsfilter[i + 1];
      }
      if (no_improv) {
        break;
      }
      copy_nsfilter_taps_for_class(&rui->wienerns_info, &best, c_id);
    }
    finer_reestablish_dst(rsc, limits, tile_rect, rui, &best, c_id, c_id_begin,
                          c_id_end);
  }

  copy_nsfilter_taps(&rui->wienerns_info, &best);
  (void)count_wienerns_bits_set(rsc->plane, &x->mode_costs, &rui->wienerns_info,
                                ref_bank_ptr, nsfilter_params, wiener_class_id);
  return best_err;
}

typedef struct BestMatchResults {
  int use_one_match_index;  // Index of the best matching dictionary-filter.
#ifndef NDEBUG
  int64_t use_one_taps_score;  // debug: Bits to encode the filter with match.
#endif                         // NDEBUG
} BestMatchResults;

// Returns the index of the dictionary-filter in frame_filter_bank that
// best matches WienerNonsepInfo *filter. This is useful when encoding filter
// where the match index is first encoded and then the filter is encoded
// conditioned on the relevant dictionary-filter.
#define WNS_DICT_MAX_SLOTS 64

static BestMatchResults find_best_match_for_class(
    const RestSearchCtxt *rsc, WienerNonsepInfo *filter, int class_id,
    const int16_t (*cached_taps)[WIENERNS_TAPS_MAX],
    const WienernsFilterParameters *nsfilter_params,
    WienerNonsepInfoBank *bank) {
  BestMatchResults best_match_results = { 0 };
  const int bank_ref = 0;
  assert(bank->bank_size_for_class[class_id] == 0);
  const int num_feat = nsfilter_params->ncoeffs;

  int64_t best_scr = INT_MAX;
  int best_filter_index = ILLEGAL_MATCH;
  const int nopcw =
      disable_pcwiener_filters_in_framefilters(&rsc->cm->seq_params);
  const int max_filter_index = num_dictionary_slots(filter->num_classes, nopcw);
  assert(max_filter_index <= WNS_DICT_MAX_SLOTS);
  int allowed[WNS_DICT_MAX_SLOTS];
  int num_allowed = 0;
  for (int filter_index = 0; filter_index < max_filter_index; ++filter_index) {
    if (is_match_allowed(filter_index, class_id, filter->num_classes))
      allowed[num_allowed++] = filter_index;
  }
  assert(num_allowed > 0);
  // The bank was empty on entry, so every trial rewrites its one class slot.
  int16_t *bank_taps =
      nsfilter_taps(av2_ref_from_wienerns_bank(bank, bank_ref, class_id),
                    class_id);
  for (int k = 0; k < num_allowed; ++k) {
    const int filter_index = allowed[k];
    filter->match_indices[class_id] = filter_index;
    memcpy(bank_taps, cached_taps[filter_index],
           (size_t)num_feat * sizeof(*bank_taps));
    bank->bank_size_for_class[class_id] = 1;
    const int64_t score = count_wienerns_bits_set_limit(
        rsc->plane, &rsc->x->mode_costs, filter, bank, nsfilter_params,
        class_id, best_scr);
    if (score < best_scr) {
      best_scr = score;
      best_filter_index = filter_index;
    }
  }
  assert(best_filter_index != ILLEGAL_MATCH);
  best_match_results.use_one_match_index = best_filter_index;
#ifndef NDEBUG
  best_match_results.use_one_taps_score = best_scr;
#endif  // NDEBUG
  return best_match_results;
}

// Filter will be encoded differentially wrto a matching filter. Finds the
// matching-filter that minimizes the side-information bits for filter. Fills
// filter->match_indices with the found match.
static void find_best_match_for_filter(const RestSearchCtxt *rsc,
                                       WienerNonsepInfo *filter,
                                       int base_qindex,
                                       int16_t *frame_filter_dictionary,
                                       int dict_stride) {
  const int is_uv = rsc->plane > 0;
  const int nopcw =
      disable_pcwiener_filters_in_framefilters(&rsc->cm->seq_params);
  const WienernsFilterParameters *nsfilter_params =
      get_wienerns_parameters(base_qindex, is_uv);
  WienerNonsepInfoBank tmp_bank;
  av2_reset_wienerns_bank(&tmp_bank, base_qindex, filter->num_classes, 0);
  BestMatchResults best_match_results[WIENERNS_MAX_CLASSES] = { 0 };
  const int num_feat = nsfilter_params->ncoeffs;
  const int num_classes = filter->num_classes;
  const int max_filter_index = num_dictionary_slots(num_classes, nopcw);
  assert(max_filter_index <= WNS_DICT_MAX_SLOTS);
  int16_t cached_taps[WNS_DICT_MAX_SLOTS][WIENERNS_TAPS_MAX];
  for (int idx = 0; idx < max_filter_index; ++idx) {
    if (idx >= prev_filters_begin(num_classes) &&
        idx < prev_filters_end(num_classes))
      continue;
    memcpy(cached_taps[idx],
           frame_filter_dictionary + (size_t)idx * dict_stride,
           (size_t)num_feat * sizeof(int16_t));
  }
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    best_match_results[c_id] =
        find_best_match_for_class(rsc, filter, c_id, cached_taps,
                                  nsfilter_params, &tmp_bank);
    add_filter_to_dictionary(filter, c_id, nsfilter_params,
                             frame_filter_dictionary, dict_stride, nopcw);
    const int slot = prev_filters_begin(num_classes) + c_id;
    if (slot < prev_filters_end(num_classes)) {
      memcpy(cached_taps[slot],
             frame_filter_dictionary + (size_t)slot * dict_stride,
             (size_t)num_feat * sizeof(int16_t));
    }
  }

  int use_one_match_indices[WIENERNS_MAX_CLASSES] = { 0 };
  for (int c_id = 0; c_id < filter->num_classes; ++c_id) {
    use_one_match_indices[c_id] = best_match_results[c_id].use_one_match_index;
    assert(best_match_results[c_id].use_one_match_index ==
           get_first_match_index(use_one_match_indices[c_id],
                                 filter->num_classes, nopcw));
  }
  int *best_match_indices = use_one_match_indices;

  WienerNonsepInfo tmp_filter = *filter;
  for (int c_id = 0; c_id < filter->num_classes; ++c_id) {
    filter->match_indices[c_id] = best_match_indices[c_id];
    // Debug.
    fill_filter_with_match(&tmp_filter, frame_filter_dictionary, dict_stride,
                           filter->match_indices, nsfilter_params, c_id, nopcw);
    av2_upd_to_wienerns_bank(&tmp_bank, /*bank_ref=*/0, &tmp_filter, c_id);
    tmp_bank.bank_size_for_class[c_id] = 1;
#ifndef NDEBUG
    const int64_t taps_score =
        count_wienerns_bits_set(rsc->plane, &rsc->x->mode_costs, filter,
                                &tmp_bank, nsfilter_params, c_id);
    assert(taps_score == best_match_results[c_id].use_one_taps_score);
#endif  // NDEBUG
  }
}

static void initialize_bank_with_best_frame_filter_match(
    const RestSearchCtxt *rsc, WienerNonsepInfo *filter,
    WienerNonsepInfoBank *bank, int reset_dict) {
  const int nopcw =
      disable_pcwiener_filters_in_framefilters(&rsc->cm->seq_params);
  const int base_qindex = rsc->cm->quant_params.base_qindex;
  int dict_stride = rsc->frame_filter_dictionary_stride;
  assert(rsc->frame_filter_dictionary != NULL);
  assert(rsc->cm->translated_pcwiener_filters != NULL);
  assert(rsc->cm->translation_done);
  RestSearchCtxt *rsc_mut = (RestSearchCtxt *)rsc;
  int16_t *frame_filter_dictionary = rsc->frame_filter_dictionary;
  if (reset_dict) {
    rsc_mut->num_ref_filters = set_frame_filter_dictionary_ex(
        rsc->plane, rsc->cm, filter->num_classes, frame_filter_dictionary,
        dict_stride, rsc->cm->translated_pcwiener_filters);
  }
  filter->num_ref_filters = rsc->num_ref_filters;
  find_best_match_for_filter(rsc, filter, base_qindex, frame_filter_dictionary,
                             dict_stride);
  av2_reset_wienerns_bank(bank, base_qindex, filter->num_classes,
                          rsc->plane != AVM_PLANE_Y);
  fill_first_slot_of_bank_with_filter_match(
      rsc->plane, bank, filter, filter->match_indices, base_qindex,
      ALL_WIENERNS_CLASSES, frame_filter_dictionary, dict_stride, nopcw);
}

static int compute_wienerns_filter_select_sym(
    int n, const int *select, const double *A, int stride, const double *b,
    double *tmpbuf, int16_t *nsfilter,
    const WienernsFilterParameters *nsfilter_params) {
  int ncoeffs1, ncoeffs2;
  int ncoeffs =
      config2ncoeffs(&nsfilter_params->nsfilter_config, &ncoeffs1, &ncoeffs2);
  (void)ncoeffs;
  if (nsfilter_params->nsfilter_config.asymmetric +
          nsfilter_params->nsfilter_config.asymmetric2 ==
      0)
    return 0;
  double sym_A[WIENERNS_A_SIZE] = { 0 };
  double sym_b[WIENERNS_b_SIZE] = { 0 };
  int stridep = n;
  int ip = 0;
  for (int i = 0; i < n; ++i) {
    if (!select[i]) continue;
    const int is_asym_coeff_i =
        (i < nsfilter_params->nsfilter_config.asymmetric ||
         (i >= ncoeffs1 &&
          i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
    if (is_asym_coeff_i && (i & 1) == 1) continue;
    const int is_merge_i = (is_asym_coeff_i && (i & 1) == 0);
    for (int j = i, jp = ip; j < n; ++j) {
      if (!select[j]) continue;
      const int is_asym_coeff_j =
          (j < nsfilter_params->nsfilter_config.asymmetric ||
           (j >= ncoeffs1 &&
            j - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
      if (is_asym_coeff_j && (j & 1) == 1) continue;
      const int is_merge_j = is_asym_coeff_j && (j & 1) == 0;
      if (is_merge_i && is_merge_j)
        sym_A[ip * stridep + jp] = A[i * stride + j] + A[i * stride + j + 1] +
                                   A[(i + 1) * stride + j] +
                                   A[(i + 1) * stride + j + 1];
      else if (is_merge_i)
        sym_A[ip * stridep + jp] = A[i * stride + j] + A[(i + 1) * stride + j];
      else if (is_merge_j)
        sym_A[ip * stridep + jp] = A[i * stride + j] + A[i * stride + j + 1];
      else
        sym_A[ip * stridep + jp] = A[i * stride + j];
      if (ip != jp) sym_A[jp * stridep + ip] = sym_A[ip * stridep + jp];
      jp++;
    }
    if (is_merge_i)
      sym_b[ip] = b[i] + b[i + 1];
    else
      sym_b[ip] = b[i];
    ip++;
  }
  int np = ip;
  assert(np > 0);
  assert(stridep > 0);

  // Use temporary storage to avoid modifying A and b
  double *R = tmpbuf;
  double *tmp = tmpbuf + WIENERNS_R_SIZE;

  // Set up quantization data
  double prec[WIENERNS_TAPS_MAX] = { 0 };
  int32_t min[WIENERNS_TAPS_MAX] = { 0 };
  int32_t max[WIENERNS_TAPS_MAX] = { 0 };
  int32_t scale[WIENERNS_TAPS_MAX] = { 0 };

  assert(np <= nsfilter_params->ncoeffs);

  ip = 0;
  for (int i = 0; i < n; i++) {
    if (!select[i]) continue;
    const int is_asym_coeff_i =
        (i < nsfilter_params->nsfilter_config.asymmetric ||
         (i >= ncoeffs1 &&
          i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
    if (is_asym_coeff_i && (i & 1) == 1) continue;
    int min_val = nsfilter_params->coeffs[i][WIENERNS_MIN_ID];
    int range = 1 << nsfilter_params->coeffs[i][WIENERNS_BIT_ID];

    prec[ip] = (double)(1 << nsfilter_params->nsfilter_config.prec_bits);
    min[ip] = min_val;
    max[ip] = min_val + range - 1;
    scale[ip] = 1;
    ip++;
  }
  // Solve problem
  int32_t sym_x[WIENERNS_TAPS_MAX] = { 0 };
  int ret = linsolve_spd_quantize(np, sym_A, R, stridep, sym_b, tmp, sym_x,
                                  prec, min, max, scale);
  if (!ret) goto finished;

  // Convert results from 32-bit to 16-bit storage
  ip = 0;
  for (int i = 0; i < n; i++) {
    if (!select[i]) {
      nsfilter[i] = 0;
      continue;
    }
    const int is_asym_coeff_i =
        (i < nsfilter_params->nsfilter_config.asymmetric ||
         (i >= ncoeffs1 &&
          i - ncoeffs1 < nsfilter_params->nsfilter_config.asymmetric2));
    if (is_asym_coeff_i && (i & 1) == 1)
      nsfilter[i] = nsfilter[i - 1];
    else
      nsfilter[i] = sym_x[ip++];
  }

finished:
  return ret;
}

static int compute_wienerns_filter_select(
    int n, const int *select, const double *A, int stride, const double *b,
    double *tmpbuf, int16_t *nsfilter,
    const WienernsFilterParameters *nsfilter_params) {
  int np = 0;
  for (int i = 0; i < n; ++i) np += select[i] != 0;
  const double *solve_A = A;
  const double *solve_b = b;
  int solve_stride = stride;
  double sel_A[WIENERNS_A_SIZE];
  double sel_b[WIENERNS_b_SIZE];
  int ip;
  if (np != n || stride != n) {
    struct {
      int start;
      int len;
      int out;
    } runs[WIENERNS_TAPS_MAX];
    int nruns = 0;
    int out_pos = 0;
    for (int i = 0; i < n;) {
      if (!select[i]) {
        ++i;
        continue;
      }
      int j = i + 1;
      while (j < n && select[j]) ++j;
      runs[nruns].start = i;
      runs[nruns].len = j - i;
      runs[nruns].out = out_pos;
      ++nruns;
      out_pos += j - i;
      i = j;
    }
    np = out_pos;
    ip = 0;
    for (int r = 0; r < nruns; ++r) {
      const int row_start = runs[r].start;
      for (int ri = 0; ri < runs[r].len; ++ri) {
        const int row = row_start + ri;
        const double *src_row = A + row * stride;
        double *dst_row = sel_A + ip * n;
        for (int cr = 0; cr < nruns; ++cr) {
          memcpy(dst_row + runs[cr].out, src_row + runs[cr].start,
                 (size_t)runs[cr].len * sizeof(*dst_row));
        }
        sel_b[ip] = b[row];
        ip++;
      }
    }
    solve_A = sel_A;
    solve_b = sel_b;
    solve_stride = n;
  }

  // Use temporary storage to avoid modifying A and b
  double *R = tmpbuf;
  double *tmp = tmpbuf + WIENERNS_R_SIZE;

  // Set up quantization data
  double prec[WIENERNS_TAPS_MAX] = { 0 };
  int32_t min[WIENERNS_TAPS_MAX] = { 0 };
  int32_t max[WIENERNS_TAPS_MAX] = { 0 };
  int32_t scale[WIENERNS_TAPS_MAX] = { 0 };

  assert(np <= nsfilter_params->ncoeffs);

  ip = 0;
  for (int i = 0; i < n; ++i) {
    if (!select[i]) continue;
    int min_val = nsfilter_params->coeffs[i][WIENERNS_MIN_ID];
    int range = 1 << nsfilter_params->coeffs[i][WIENERNS_BIT_ID];
    prec[ip] = (double)(1 << nsfilter_params->nsfilter_config.prec_bits);
    min[ip] = min_val;
    max[ip] = min_val + range - 1;
    scale[ip] = 1;
    ip++;
  }
  // Solve problem
  int32_t sel_x[WIENERNS_TAPS_MAX] = { 0 };
  int ret = linsolve_spd_quantize(np, solve_A, R, solve_stride, solve_b, tmp,
                                  sel_x, prec, min, max, scale);
  if (!ret) return ret;
  ip = 0;
  for (int i = 0; i < n; i++) {
    nsfilter[i] = select[i] ? sel_x[ip++] : 0;
  }
  return ret;
}

static int compute_wienerns_filter_select_master_basic(
    const RestSearchCtxt *rsc, WienerNonsepInfo *filter, int c_id, int n, int s,
    const double *A, int stride, const double *b, double *tmpbuf,
    const WienernsFilterParameters *nsfilter_params, int do_sym_search) {
  double cost = DBL_MAX, cost_sym = DBL_MAX;
  int16_t *nsfilter = nsfilter_taps(filter, c_id);
  int16_t nsfilter_bak[WIENERNS_TAPS_MAX];
  const int num_feat = nsfilter_params->ncoeffs;

  memset(nsfilter, 0, num_feat * sizeof(*nsfilter));
  int linsolve_successful = 0;
  if (skip_sym_bit(nsfilter_params, s) != 2) {  // If #taps > max allowed 18,
                                                // skip and go to sym search
    linsolve_successful = compute_wienerns_filter_select(
        n, nsfilter_params->subset_config[s], A, stride, b, tmpbuf, nsfilter,
        nsfilter_params);
    if (!do_sym_search) return linsolve_successful;
    if (nsfilter_params->nsfilter_config.asymmetric +
            nsfilter_params->nsfilter_config.asymmetric2 ==
        0)
      return linsolve_successful;
    if (linsolve_successful) {
      double err = 0;
      for (int i = 0; i < num_feat; ++i) err -= nsfilter[i] * b[i];
      const int64_t bits = count_wienerns_bits_set(
          rsc->plane, &rsc->x->mode_costs, filter, NULL, nsfilter_params, c_id);
      cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(rsc->rdmult, bits >> 4,
                                            (int64_t)err,
                                            rsc->cm->seq_params.bit_depth);
      memcpy(nsfilter_bak, nsfilter, num_feat * sizeof(*nsfilter));
    }
    memset(nsfilter, 0, num_feat * sizeof(*nsfilter));
  }
  int linsolve_successful_sym = compute_wienerns_filter_select_sym(
      n, nsfilter_params->subset_config[s], A, stride, b, tmpbuf, nsfilter,
      nsfilter_params);
  if (linsolve_successful_sym) {
    double err = 0;
    for (int i = 0; i < num_feat; ++i) err -= nsfilter[i] * b[i];
    const int64_t bits = count_wienerns_bits_set(
        rsc->plane, &rsc->x->mode_costs, filter, NULL, nsfilter_params, c_id);
    cost_sym = RDCOST_DBL_WITH_NATIVE_BD_DIST(
        rsc->rdmult, bits >> 4, (int64_t)err, rsc->cm->seq_params.bit_depth);
  }
  if (!linsolve_successful && !linsolve_successful_sym) return 0;
  if (cost < cost_sym || (linsolve_successful && !linsolve_successful_sym)) {
    memcpy(nsfilter, nsfilter_bak, num_feat * sizeof(*nsfilter));
  }
  return 1;
}

static int compute_wienerns_filter_select_master(
    const RestSearchCtxt *rsc, const RestorationTileLimits *limits,
    const AV2PixelRect *tile_rect, RestorationUnitInfo *rui, int c_id, int n,
    int s, const double *A, int stride, const double *b, double *tmpbuf,
    const WienernsFilterParameters *nsfilter_params, int do_sym_search) {
  double cost = DBL_MAX, cost_sym = DBL_MAX;
  int16_t *nsfilter = nsfilter_taps(&rui->wienerns_info, c_id);
  int16_t nsfilter_bak[WIENERNS_TAPS_MAX];
  const int num_feat = nsfilter_params->ncoeffs;
  // const int ru_size = rsc->cm->rst_info[rsc->plane].restoration_unit_size;

  memset(nsfilter, 0, num_feat * sizeof(*nsfilter));
  int linsolve_successful = 0;
  if (skip_sym_bit(nsfilter_params, s) != 2) {
    linsolve_successful = compute_wienerns_filter_select(
        n, nsfilter_params->subset_config[s], A, stride, b, tmpbuf, nsfilter,
        nsfilter_params);
    if (!do_sym_search) return linsolve_successful;
    if (nsfilter_params->nsfilter_config.asymmetric +
            nsfilter_params->nsfilter_config.asymmetric2 ==
        0)
      return linsolve_successful;
    if (linsolve_successful) {
      const int64_t err =
          calc_finer_tile_search_error(rsc, limits, tile_rect, rui);
      const int64_t bits = count_wienerns_bits_set(
          rsc->plane, &rsc->x->mode_costs, &rui->wienerns_info,
          &rsc->wienerns_bank, nsfilter_params, c_id);
      cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(rsc->rdmult, bits >> 4, err,
                                            rsc->cm->seq_params.bit_depth);
      // printf("[%d] Asym: e %" PRId64 " b %" PRId64 " cost %f\n", ru_size,
      // err,
      //        bits, cost);
      memcpy(nsfilter_bak, nsfilter, num_feat * sizeof(*nsfilter));
    }
    memset(nsfilter, 0, num_feat * sizeof(*nsfilter));
  }
  int linsolve_successful_sym = compute_wienerns_filter_select_sym(
      n, nsfilter_params->subset_config[s], A, stride, b, tmpbuf, nsfilter,
      nsfilter_params);
  if (linsolve_successful_sym) {
    const int64_t err =
        calc_finer_tile_search_error(rsc, limits, tile_rect, rui);
    const int64_t bits = count_wienerns_bits_set(
        rsc->plane, &rsc->x->mode_costs, &rui->wienerns_info,
        &rsc->wienerns_bank, nsfilter_params, c_id);
    cost_sym = RDCOST_DBL_WITH_NATIVE_BD_DIST(rsc->rdmult, bits >> 4, err,
                                              rsc->cm->seq_params.bit_depth);
    // printf("[%d] Sym:  e %" PRId64 " b %" PRId64 " cost %f\n", ru_size, err,
    //        bits, cost_sym);
  }
  if (!linsolve_successful && !linsolve_successful_sym) return 0;
  if (cost < cost_sym || (linsolve_successful && !linsolve_successful_sym)) {
    memcpy(nsfilter, nsfilter_bak, num_feat * sizeof(*nsfilter));
  }
  return 1;
}

void av2_wienerns_stats_batch_c(int64_t *A, const int16_t *feat,
                                int feat_stride, int n, int dim) {
  for (int k = 0; k < dim; ++k) {
    const int16_t *feat_k = feat + k * feat_stride;
    for (int l = 0; l <= k; ++l) {
      const int16_t *feat_l = feat + l * feat_stride;
      int64_t sum = 0;
      for (int x = 0; x < n; ++x) sum += (int32_t)feat_k[x] * feat_l[x];
      A[k * dim + l] += sum;
    }
  }
}

static void av2_accumulate_wienerns_correlation_c(double *A_base, double *b_base,
                                           const int16_t *buf, int16_t y,
                                           int num_feat) {
  for (int k = 0; k < num_feat; ++k) {
    for (int l = 0; l <= k; ++l) {
      A_base[k * num_feat + l] += (double)buf[k] * (double)buf[l];
    }
    b_base[k] += (double)buf[k] * (double)y;
  }
}

int64_t av2_compute_stats_for_wienerns_filter_c(
    const uint16_t *dgd_hbd, const uint16_t *src_hbd,
    const RestorationTileLimits *limits, int dgd_stride, int src_stride,
    const RestorationUnitInfo *rui, int bit_depth, double *A, double *b,
    int *num_pixels_in_class, const WienernsFilterParameters *nsfilter_params,
    int num_classes) {
  (void)rui;
  const uint16_t *luma_hbd = rui->luma;

  const int total_dim_A = num_classes * WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int total_dim_b = num_classes * WIENERNS_TAPS_MAX;
  const int stride_b = WIENERNS_TAPS_MAX;

  const int set_index =
      get_filter_set_index(rui->base_qindex, rui->qindex_offset);
  const uint8_t *pc_wiener_sub_classify =
      get_pc_wiener_sub_classifier(num_classes, set_index);

  int16_t buf[WIENERNS_TAPS_MAX];
  memset(A, 0, sizeof(*A) * total_dim_A);
  memset(b, 0, sizeof(*b) * total_dim_b);
  memset(num_pixels_in_class, 0, sizeof(*num_pixels_in_class) * num_classes);

  const int(*wienerns_config)[3] = nsfilter_params->nsfilter_config.config;
  int is_uv = (rui->plane != AVM_PLANE_Y);
  const int(*wienerns_config2)[3] =
      is_uv ? nsfilter_params->nsfilter_config.config2 : NULL;
  const int end_pixel = is_uv ? nsfilter_params->nsfilter_config.num_pixels +
                                    nsfilter_params->nsfilter_config.num_pixels2
                              : nsfilter_params->nsfilter_config.num_pixels;
  const int num_feat = nsfilter_params->ncoeffs;

  int64_t real_sse = 0;  // for debuggung purposes
  // Single raster pass: each pixel only contributes to the statistics of its
  // own class. The per-class accumulation order is the same raster order as
  // a separate pass per class, so the results are identical.
  for (int i = limits->v_start; i < limits->v_end; ++i) {
    for (int j = limits->h_start; j < limits->h_end; ++j) {
      int dgd_id = i * dgd_stride + j;
      int src_id = i * src_stride + j;

      int c_id = 0;
      if (num_classes > 1) {
        const int full_class_id =
            rui->wiener_class_id[(i >> MI_SIZE_LOG2) *
                                     rui->wiener_class_id_stride +
                                 (j >> MI_SIZE_LOG2)];
        c_id = pc_wiener_sub_classify[full_class_id];
        // Skip pixels not belonging to any of the classes.
        if (c_id >= num_classes) continue;
      }

      int luma_id = i * rui->luma_stride + j;
      memset(buf, 0, sizeof(buf));
      for (int k = 0; k < end_pixel; ++k) {
        const int cross =
            (is_uv && k >= nsfilter_params->nsfilter_config.num_pixels);

        if (!cross) {
          const int pos = wienerns_config[k][WIENERNS_BUF_POS];
          const int r = wienerns_config[k][WIENERNS_ROW_ID];
          const int c = wienerns_config[k][WIENERNS_COL_ID];
          if (r == 0 && c == 0) {
            buf[pos] += 1;
            continue;
          }
          buf[pos] +=
              clip_base((int16_t)dgd_hbd[(i + r) * dgd_stride + (j + c)] -
                            (int16_t)dgd_hbd[dgd_id],
                        bit_depth);
        } else {
          const int k2 = k - nsfilter_params->nsfilter_config.num_pixels;
          const int pos = wienerns_config2[k2][WIENERNS_BUF_POS];
          const int r = wienerns_config2[k2][WIENERNS_ROW_ID];
          const int c = wienerns_config2[k2][WIENERNS_COL_ID];

          buf[pos] += clip_base(
              (int16_t)luma_hbd[(i + r) * rui->luma_stride + (j + c)] -
                  (int16_t)luma_hbd[luma_id],
              bit_depth);
        }
      }
      int16_t y;
      y = ((int64_t)src_hbd[src_id] - dgd_hbd[dgd_id]);
      av2_accumulate_wienerns_correlation_c(
          A + c_id * stride_A, b + c_id * stride_b, buf, y, num_feat);
      real_sse += (int64_t)y * (int64_t)y;
      ++num_pixels_in_class[c_id];
    }
  }
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    for (int k = 0; k < num_feat; ++k) {
      for (int l = k + 1; l < num_feat; ++l) {
        A[k * num_feat + l + c_id * stride_A] =
            A[l * num_feat + k + c_id * stride_A];
      }
    }
  }
  return real_sse;
}

// Size of the per-class matrices in WienernsStatsScratch.
#define WIENERNS_STATS_DIM (WIENERNS_TAPS_MAX + 1)

// Per-worker scratch memory for compute_stats_for_wienerns_filter().
typedef struct WienernsStatsScratch {
  // feat[c][k][x] is feature k of the x-th pending pixel of class c. The row
  // after the last feature holds the source minus degraded value of the pixel.
  // Aligned so that each scratch in an array is 32-byte aligned.
  DECLARE_ALIGNED(
      32, int16_t,
      feat[WIENERNS_MAX_CLASSES][WIENERNS_STATS_DIM][WIENERNS_STATS_BATCH]);
  // Lower triangle of the correlation matrix of the feat rows of each class.
  int64_t corr[WIENERNS_MAX_CLASSES][WIENERNS_STATS_DIM * WIENERNS_STATS_DIM];
  // Number of pending pixels of each class.
  int count[WIENERNS_MAX_CLASSES];
  // Bitwise OR of the absolute source minus degraded values of each class, an
  // upper bound of the largest one.
  int y_max_abs[WIENERNS_MAX_CLASSES];
  // Wiener prediction variable for all features over a block of MI_SIZE x
  // WIENERNS_STATS_ROW pixels, block[k][row * WIENERNS_STATS_ROW + x], laid out
  // as a batch. The row after the last feature holds the error signal.
  DECLARE_ALIGNED(32, int16_t, block[WIENERNS_STATS_DIM][WIENERNS_STATS_BATCH]);
} WienernsStatsScratch;

// Adds the pending pixels of class c_id to its correlation matrix.
static void flush_wienerns_stats(WienernsStatsScratch *s, int c_id, int dim,
                                 int feat_fits) {
  const int n = s->count[c_id];
  if (n == 0) return;
  // The SIMD versions work on 8 pixels at a time, so pad with zeros.
  const int n8 = (n + 7) & ~7;
  for (int k = 0; n8 != n && k < dim; ++k) {
    memset(&s->feat[c_id][k][n], 0, (n8 - n) * sizeof(s->feat[0][0][0]));
  }
  if (feat_fits && s->y_max_abs[c_id] < WIENERNS_STATS_MAX_ABS) {
    av2_wienerns_stats_batch(s->corr[c_id], s->feat[c_id][0],
                             WIENERNS_STATS_BATCH, n8, dim);
  } else {
    av2_wienerns_stats_batch_c(s->corr[c_id], s->feat[c_id][0],
                               WIENERNS_STATS_BATCH, n8, dim);
  }
  s->count[c_id] = 0;
  s->y_max_abs[c_id] = 0;
}

// Fill wiener predictor variable at all positions for a batch of contiguous
// pixels.
static void wienerns_gather_features_1xn(int16_t *feat, int feat_stride,
                                         const uint16_t *dgd,
                                         const uint16_t *luma,
                                         const WienernsGatherTaps *g, int len) {
  const int *offset = g->offsets;
  for (int k = 0; k < g->num_feat; ++k) {
    int16_t *feat_k = feat + k * feat_stride;
    for (int x = 0; x < len; ++x) feat_k[x] = g->num_center[k];
    for (int t = 0; t < g->num_dgd[k]; ++t, ++offset) {
      for (int x = 0; x < len; ++x) {
        feat_k[x] += (int16_t)dgd[*offset + x] - (int16_t)dgd[x];
      }
    }
    assert(g->num_luma[k] == 0 || luma != NULL);
    for (int t = 0; t < g->num_luma[k]; ++t, ++offset) {
      for (int x = 0; x < len; ++x) {
        feat_k[x] += (int16_t)luma[*offset + x] - (int16_t)luma[x];
      }
    }
  }
}

void av2_wienerns_gather_features_1x16_c(int16_t *feat, int feat_stride,
                                         const uint16_t *dgd,
                                         const uint16_t *luma,
                                         const WienernsGatherTaps *g) {
  wienerns_gather_features_1xn(feat, feat_stride, dgd, luma, g,
                               WIENERNS_STATS_ROW);
}

// All pixels of a 4x4 block of luma are of one class. Copies the 4x4 block at
// feat, in raster scan order, to dst as 16 contiguous pixels per feature, to
// append to the pending pixels of its class for the correlation.
static void wienerns_pack_block_4x4(int16_t *dst, int dst_stride,
                                    const int16_t *feat, int feat_stride,
                                    int dim) {
  for (int k = 0; k < dim; ++k) {
    for (int r = 0; r < MI_SIZE; ++r) {
      memcpy(dst + k * dst_stride + r * MI_SIZE,
             feat + k * feat_stride + r * WIENERNS_STATS_ROW,
             MI_SIZE * sizeof(*dst));
    }
  }
}

// Group the taps contributing to a feature.
static void init_wienerns_gather_taps(WienernsGatherTaps *g,
                                      const NonsepFilterConfig *config,
                                      int is_uv, int num_feat, int dgd_stride,
                                      int luma_stride) {
  assert(num_feat <= WIENERNS_TAPS_MAX);
  memset(g, 0, sizeof(*g));
  g->num_feat = num_feat;
  const int(*taps[2])[3] = { config->config, config->config2 };
  const int num_taps[2] = { config->num_pixels,
                            is_uv ? config->num_pixels2 : 0 };
  const int stride[2] = { dgd_stride, luma_stride };
  uint8_t *count[2] = { g->num_dgd, g->num_luma };
  for (int s = 0; s < 2; ++s) {
    for (int t = 0; t < num_taps[s]; ++t) {
      const int pos = taps[s][t][WIENERNS_BUF_POS];
      if (pos >= num_feat) continue;
      if (taps[s][t][WIENERNS_ROW_ID] == 0 &&
          taps[s][t][WIENERNS_COL_ID] == 0) {
        g->num_center[pos] += (s == 0);
      } else {
        ++count[s][pos];
      }
    }
  }
  int next[2][WIENERNS_TAPS_MAX];
  int total = 0;
  for (int k = 0; k < num_feat; ++k) {
    next[0][k] = total;
    next[1][k] = total + g->num_dgd[k];
    total += g->num_dgd[k] + g->num_luma[k];
  }
  assert(total <= WIENERNS_GATHER_MAX_TAPS);
  for (int s = 0; s < 2; ++s) {
    for (int t = 0; t < num_taps[s]; ++t) {
      const int pos = taps[s][t][WIENERNS_BUF_POS];
      const int r = taps[s][t][WIENERNS_ROW_ID];
      const int c = taps[s][t][WIENERNS_COL_ID];
      if (pos >= num_feat || (r == 0 && c == 0)) continue;
      g->offsets[next[s][pos]++] = r * stride[s] + c;
    }
  }
}

// Adds len pixels of row r of the block, from column col, to the pending pixels
// of class c_id.
static void append_wienerns_block_pixels(WienernsStatsScratch *s, int c_id,
                                         int dim, int feat_fits, int r, int col,
                                         int len, int *num_pixels_in_class) {
  num_pixels_in_class[c_id] += len;
  int done = 0;
  while (done < len) {
    const int x0 = s->count[c_id];
    const int n = AVMMIN(len - done, WIENERNS_STATS_BATCH - x0);
    for (int k = 0; k < dim; ++k) {
      memcpy(&s->feat[c_id][k][x0],
             &s->block[k][r * WIENERNS_STATS_ROW + col + done],
             n * sizeof(s->block[0][0]));
    }
    s->count[c_id] += n;
    done += n;
    if (s->count[c_id] == WIENERNS_STATS_BATCH) {
      flush_wienerns_stats(s, c_id, dim, feat_fits);
    }
  }
}

// A and b are sums of products of int16_t features, which are exact in int64_t
// and give the same values as summing in double, so pixels are done in batches.
static int64_t compute_stats_for_wienerns_filter(
    const uint16_t *dgd_hbd, const uint16_t *src_hbd,
    const RestorationTileLimits *limits, int dgd_stride, int src_stride,
    const RestorationUnitInfo *rui, int bit_depth, double *A, double *b,
    int *num_pixels_in_class, const WienernsFilterParameters *nsfilter_params,
    int num_classes, WienernsStatsScratch *s) {
  const uint16_t *luma_hbd = rui->luma;

  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int stride_b = WIENERNS_TAPS_MAX;

  const int set_index =
      get_filter_set_index(rui->base_qindex, rui->qindex_offset);
  const uint8_t *pc_wiener_sub_classify =
      get_pc_wiener_sub_classifier(num_classes, set_index);

  memset(num_pixels_in_class, 0, sizeof(*num_pixels_in_class) * num_classes);

  const int is_uv = (rui->plane != AVM_PLANE_Y);
  const int num_feat = nsfilter_params->ncoeffs;
  const int dim = num_feat + 1;
  assert(dim <= WIENERNS_STATS_DIM);
  assert(MI_SIZE * WIENERNS_STATS_ROW == WIENERNS_STATS_BATCH);
  assert(!is_uv || num_classes == 1);
  assert(((limits->v_start | limits->h_start) & (MI_SIZE - 1)) == 0);

  WienernsGatherTaps taps;
  init_wienerns_gather_taps(&taps, &nsfilter_params->nsfilter_config, is_uv,
                            num_feat, dgd_stride, rui->luma_stride);

  // Check from the taps whether every feature fits the SIMD limit. The source
  // minus degraded values are checked as they are gathered.
  const int max_px = (1 << bit_depth) - 1;
  int feat_fits = 1;
  for (int k = 0; k < num_feat; ++k) {
    feat_fits &=
        taps.num_center[k] + (taps.num_dgd[k] + taps.num_luma[k]) * max_px <
        WIENERNS_STATS_MAX_ABS;
  }

  for (int c_id = 0; c_id < num_classes; ++c_id) {
    memset(s->corr[c_id], 0, dim * dim * sizeof(s->corr[0][0]));
    s->count[c_id] = 0;
    s->y_max_abs[c_id] = 0;
  }

  for (int i = limits->v_start; i < limits->v_end; i += MI_SIZE) {
    const int num_rows = AVMMIN(MI_SIZE, limits->v_end - i);
    const uint8_t *class_row =
        num_classes > 1 ? rui->wiener_class_id +
                              (i >> MI_SIZE_LOG2) * rui->wiener_class_id_stride
                        : NULL;
    for (int j = limits->h_start; j < limits->h_end; j += WIENERNS_STATS_ROW) {
      const int len = AVMMIN(WIENERNS_STATS_ROW, limits->h_end - j);
      int y_max_abs = 0;
      for (int r = 0; r < num_rows; ++r) {
        const uint16_t *dgd = &dgd_hbd[(i + r) * dgd_stride + j];
        const uint16_t *src = &src_hbd[(i + r) * src_stride + j];
        const uint16_t *luma =
            is_uv ? &luma_hbd[(i + r) * rui->luma_stride + j] : NULL;
        int16_t *feat = &s->block[0][r * WIENERNS_STATS_ROW];
        if (len == WIENERNS_STATS_ROW) {
          av2_wienerns_gather_features_1x16(feat, WIENERNS_STATS_BATCH, dgd,
                                            luma, &taps);
        } else {
          wienerns_gather_features_1xn(feat, WIENERNS_STATS_BATCH, dgd, luma,
                                       &taps, len);
        }
        int16_t *y = &s->block[num_feat][r * WIENERNS_STATS_ROW];
        for (int x = 0; x < len; ++x) {
          y[x] = (int16_t)((int)src[x] - (int)dgd[x]);
          y_max_abs |= abs(y[x]);
        }
      }

      int block_class[WIENERNS_STATS_ROW / MI_SIZE] = { 0 };
      if (num_classes > 1) {
        for (int m = 0; m * MI_SIZE < len; ++m) {
          block_class[m] =
              pc_wiener_sub_classify[class_row[(j >> MI_SIZE_LOG2) + m]];
        }
      }
      const int is_full_block =
          num_rows == MI_SIZE && len == WIENERNS_STATS_ROW;
      const int c0 = block_class[0];
      if (is_full_block && c0 < num_classes && s->count[c0] == 0 &&
          block_class[1] == c0 && block_class[2] == c0 &&
          block_class[3] == c0) {
        if (feat_fits && y_max_abs < WIENERNS_STATS_MAX_ABS) {
          av2_wienerns_stats_batch(s->corr[c0], s->block[0],
                                   WIENERNS_STATS_BATCH, WIENERNS_STATS_BATCH,
                                   dim);
        } else {
          av2_wienerns_stats_batch_c(s->corr[c0], s->block[0],
                                     WIENERNS_STATS_BATCH, WIENERNS_STATS_BATCH,
                                     dim);
        }
        num_pixels_in_class[c0] += WIENERNS_STATS_BATCH;
        continue;
      }
      for (int m = 0; m * MI_SIZE < len; ++m) {
        const int c_id = block_class[m];
        // Skip pixels not belonging to any of the classes.
        if (c_id >= num_classes) continue;
        const int col = m * MI_SIZE;
        s->y_max_abs[c_id] |= y_max_abs;
        const int x0 = s->count[c_id];
        if (is_full_block && x0 + MI_SIZE * MI_SIZE <= WIENERNS_STATS_BATCH) {
          wienerns_pack_block_4x4(&s->feat[c_id][0][x0], WIENERNS_STATS_BATCH,
                                  &s->block[0][col], WIENERNS_STATS_BATCH, dim);
          s->count[c_id] += MI_SIZE * MI_SIZE;
          num_pixels_in_class[c_id] += MI_SIZE * MI_SIZE;
          if (s->count[c_id] == WIENERNS_STATS_BATCH) {
            flush_wienerns_stats(s, c_id, dim, feat_fits);
          }
        } else {
          const int n = AVMMIN(MI_SIZE, len - col);
          for (int r = 0; r < num_rows; ++r) {
            append_wienerns_block_pixels(s, c_id, dim, feat_fits, r, col, n,
                                         num_pixels_in_class);
          }
        }
      }
    }
  }

  int64_t real_sse = 0;  // for debugging purposes
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    flush_wienerns_stats(s, c_id, dim, feat_fits);
    const int64_t *corr = s->corr[c_id];
    double *A_c = A + c_id * stride_A;
    double *b_c = b + c_id * stride_b;
    for (int k = 0; k < num_feat; ++k) {
      for (int l = 0; l <= k; ++l) {
        A_c[k * num_feat + l] = (double)corr[k * dim + l];
      }
      b_c[k] = (double)corr[num_feat * dim + k];
    }
    real_sse += corr[num_feat * dim + num_feat];
  }
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    for (int k = 0; k < num_feat; ++k) {
      for (int l = k + 1; l < num_feat; ++l) {
        A[k * num_feat + l + c_id * stride_A] =
            A[l * num_feat + k + c_id * stride_A];
      }
    }
  }
  return real_sse;
}

static int compute_quantized_wienerns_filter(
    RestSearchCtxt *rsc, const RestorationTileLimits *limits,
    const AV2PixelRect *tile_rect, RestorationUnitInfo *rui, const double *A,
    const double *b, int64_t real_sse,
    const WienernsFilterParameters *nsfilter_params) {
  const int num_classes = rsc->num_filter_classes;
  assert(num_classes == rsc->wienerns_bank.filter[0].num_classes);
  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int total_dim_b = num_classes * WIENERNS_TAPS_MAX;
  const int stride_b = WIENERNS_TAPS_MAX;

  double solver_x[WIENERNS_MAX_CLASSES * WIENERNS_TAPS_MAX];
  const int num_feat = nsfilter_params->ncoeffs;

  int ret = 0;
  WienerNonsepInfo best = { 0 };
  best.num_classes = num_classes;
  double best_cost = DBL_MAX;

  assert((num_feat & 1) == 0);
  for (int s = nsfilter_params->nsubsets - 1; s >= 0; --s) {
    memset(solver_x, 0, sizeof(*solver_x) * total_dim_b);
    config2ncoeffs_select(&nsfilter_params->nsfilter_config,
                          nsfilter_params->subset_config[s], NULL, NULL);
    int linsolve_successful = 0;
    for (int c_id = 0; c_id < num_classes; ++c_id) {
      int16_t *nsfilter = nsfilter_taps(&rui->wienerns_info, c_id);
      memset(nsfilter, 0, num_feat * sizeof(*nsfilter));
      linsolve_successful = compute_wienerns_filter_select_master(
          rsc, limits, tile_rect, rui, c_id, num_feat, s, A + c_id * stride_A,
          num_feat, b + c_id * stride_b, rsc->wienerns_tmpbuf, nsfilter_params,
          0);
    }
    if (linsolve_successful) {
      do {
        assert(rui->wiener_class_id_restrict == -1);
        int64_t bits = count_wienerns_bits_set(
            rui->plane, &rsc->x->mode_costs, &rui->wienerns_info,
            &rsc->wienerns_bank, nsfilter_params, ALL_WIENERNS_CLASSES);
        if (wienerns_candidate_pruned_by_quadratic(
                rsc, A, b, real_sse, &rui->wienerns_info, nsfilter_params, bits,
                best_cost)) {
          copy_nsfilter_taps(&rui->wienerns_info, &best);
          break;
        }
        int64_t real_errq =
            calc_finer_tile_search_error(rsc, limits, tile_rect, rui);
        double cost =
            RDCOST_DBL_WITH_NATIVE_BD_DIST(rsc->rdmult, bits >> 4, real_errq,
                                           rsc->cm->seq_params.bit_depth);
        // Check if found filter is worse than no filtering.
        if (real_errq <= real_sse && cost < best_cost) {
          best_cost = cost;
          copy_nsfilter_taps(&best, &rui->wienerns_info);
          ret = 1;
        } else {
          copy_nsfilter_taps(&rui->wienerns_info, &best);
        }
      } while (0);
    }
  }
  if (ret) {
    copy_nsfilter_taps(&rui->wienerns_info, &best);
  }
  return ret;
}

int get_merge_begin_index(const RestSearchCtxt *rsc,
                          const WienernsFilterParameters *nsfilter_params,
                          const WienerNonsepInfo *token_wienerns_info,
                          Vector *current_unit_stack,
                          WienerNonsepInfoBank **begin_bank,
                          int wiener_class_id) {
  int begin_idx = -1;
  const int last_idx =
      ((RstUnitSnapshot *)avm_vector_back(current_unit_stack))->rest_unit_idx;
  int equal_ref_for_class[WIENERNS_MAX_CLASSES] = { 0 };
  VECTOR_FOR_EACH(current_unit_stack, listed_unit) {
    RstUnitSnapshot *old_unit = (RstUnitSnapshot *)(listed_unit.pointer);
    RestUnitSearchInfo *old_rusi = &rsc->rusi[old_unit->rest_unit_idx];
    if (old_unit->rest_unit_idx == last_idx) continue;
    if (old_rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] ==
            RESTORE_WIENER_NONSEP &&
        check_wienerns_eq(&old_rusi->wienerns_info, token_wienerns_info,
                          nsfilter_params->ncoeffs, wiener_class_id)) {
      // Same filter as before.
      if (check_wienerns_bank_eq(&old_unit->ref_wienerns_bank,
                                 token_wienerns_info, nsfilter_params->ncoeffs,
                                 wiener_class_id, equal_ref_for_class) == -1) {
        // Head merge point for this filter.
        begin_idx = old_unit->rest_unit_idx;
        // Set merge-leader's bank.
        *begin_bank = &old_unit->ref_wienerns_bank;
      }
    }
  }
  return begin_idx;
}

void populate_current_unit_indices(
    const RestSearchCtxt *rsc, const WienernsFilterParameters *nsfilter_params,
    const WienerNonsepInfo *token_wienerns_info, int begin_idx_cand,
    Vector *current_unit_stack, Vector *current_unit_indices,
    Vector *current_unit_offsets, int wiener_class_id) {
  const int last_idx =
      ((RstUnitSnapshot *)avm_vector_back(current_unit_stack))->rest_unit_idx;
  bool has_begun = false;
  int stack_pos = -1;
  VECTOR_FOR_EACH(current_unit_stack, listed_unit) {
    ++stack_pos;
    RstUnitSnapshot *old_unit = (RstUnitSnapshot *)(listed_unit.pointer);
    RestUnitSearchInfo *old_rusi = &rsc->rusi[old_unit->rest_unit_idx];
    if (old_unit->rest_unit_idx == begin_idx_cand) has_begun = true;
    if (!has_begun) continue;
    if (old_rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] ==
            RESTORE_WIENER_NONSEP &&
        old_unit->rest_unit_idx != last_idx &&
        !check_wienerns_eq(&old_rusi->wienerns_info, token_wienerns_info,
                           nsfilter_params->ncoeffs, wiener_class_id))
      continue;
    int index = old_unit->rest_unit_idx;
    avm_vector_push_back(current_unit_indices, &index);
    avm_vector_push_back(current_unit_offsets, &stack_pos);
  }
}

static double calculate_distortion_improvement(const double *A, int stride,
                                               const double *b, int num_feat,
                                               const int16_t *filter_taps,
                                               int tap_qstep);

// Predicts the SSE of filtering an RU with the taps of one class from the RU
// statistics (single-class statistics only). d = sse - 2 * b^T f + f^T A f.
static double predict_sse_from_stats(
    const double *A, const double *b, int64_t sse_none, const int16_t *taps,
    const WienernsFilterParameters *nsfilter_params) {
  const int tap_shift = nsfilter_params->nsfilter_config.prec_bits;
  const int tap_qstep = 1 << tap_shift;
  const int num_feat = nsfilter_params->ncoeffs;
  const double del_d = calculate_distortion_improvement(
      A, num_feat, b, num_feat, taps, tap_qstep);
  return (double)sse_none + del_d / ((double)tap_qstep * (double)tap_qstep);
}

double set_cand_merge_sse_and_bits(
    RestSearchCtxt *rsc, const WienernsFilterParameters *nsfilter_params,
    const AV2PixelRect *tile_rect, int begin_idx_cand,
    Vector *current_unit_stack, WienerNonsepInfo *token_wienerns_info_cand,
    RestorationUnitInfo *rui_merge_cand, int wiener_class_id,
    int use_stat_sse) {
  const int last_idx =
      ((RstUnitSnapshot *)avm_vector_back(current_unit_stack))->rest_unit_idx;
  const int is_uv = (rsc->plane != AVM_PLANE_Y);
  const MACROBLOCK *const x = rsc->x;
  const int bit_depth = rsc->cm->seq_params.bit_depth;

  double cost_merge_cand = 0;
  int equal_ref_for_class[WIENERNS_MAX_CLASSES] = { 0 };
  rui_merge_cand->wiener_class_id_restrict = wiener_class_id;
  bool has_begun = false;
  VECTOR_FOR_EACH(current_unit_stack, listed_unit) {
    RstUnitSnapshot *old_unit = (RstUnitSnapshot *)(listed_unit.pointer);
    RestUnitSearchInfo *old_rusi = &rsc->rusi[old_unit->rest_unit_idx];
    if (old_unit->rest_unit_idx == begin_idx_cand) has_begun = true;
    if (!has_begun) continue;
    if (old_rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] ==
            RESTORE_WIENER_NONSEP &&
        old_unit->rest_unit_idx != last_idx &&
        !check_wienerns_eq(&old_rusi->wienerns_info, token_wienerns_info_cand,
                           nsfilter_params->ncoeffs, wiener_class_id))
      continue;

    if (old_rusi->bru_unit_skipped) {
      old_unit->merge_sse_cand = 0;
    } else if (use_stat_sse) {
      // Single-class statistics: class wiener_class_id is class 0.
      assert(wiener_class_id == 0);
      const double sse =
          predict_sse_from_stats(
              old_unit->A, old_unit->b, old_rusi->sse[RESTORE_NONE],
              const_nsfilter_taps(&rui_merge_cand->wienerns_info,
                                  wiener_class_id),
              nsfilter_params) +
          old_unit->stat_sse_offset;
      old_unit->merge_sse_cand = (int64_t)AVMMAX(0.0, sse + 0.5);
    } else {
      const int ss_x = (rsc->plane > 0) && rsc->cm->seq_params.subsampling_x;
      const int ss_y = (rsc->plane > 0) && rsc->cm->seq_params.subsampling_y;
      const int old_start_mi_x =
          old_unit->limits.h_start >> (MI_SIZE_LOG2 - ss_x);
      const int old_start_mi_y =
          old_unit->limits.v_start >> (MI_SIZE_LOG2 - ss_y);
      const int old_mbmi_idx =
          get_mi_grid_idx(&rsc->cm->mi_params, old_start_mi_y, old_start_mi_x);
      rui_merge_cand->mbmi_ptr = rsc->cm->mi_params.mi_grid_base + old_mbmi_idx;
      old_unit->merge_sse_cand = try_restoration_unit(
          rsc, &old_unit->limits, tile_rect, rui_merge_cand);
    }
    // First unit in stack has larger unit_bits because the
    // merged coeffs are linked to it.
    if (old_unit->rest_unit_idx == begin_idx_cand) {
      // The first unit will have a different filter
      // (rui_merge_cand->wienerns_info) to signal at wiener_class_id, same
      // filters elsewhere.
      WienerNonsepInfo tmp_filters = old_rusi->wienerns_info;
      copy_nsfilter_taps_for_class(&tmp_filters, &rui_merge_cand->wienerns_info,
                                   wiener_class_id);
      const int new_bits = (int)count_wienerns_bits_set(
          is_uv, &x->mode_costs, &tmp_filters, &old_unit->ref_wienerns_bank,
          nsfilter_params, ALL_WIENERNS_CLASSES);
      old_unit->merge_bits_cand =
          x->mode_costs.wienerns_restore_cost[1] + new_bits;
    } else if (old_unit->rest_unit_idx != last_idx) {
      const int is_equal = check_wienerns_bank_eq(
          &old_unit->ref_wienerns_bank, token_wienerns_info_cand,
          nsfilter_params->ncoeffs, wiener_class_id, equal_ref_for_class);
      (void)is_equal;
      assert(is_equal >= 0);  // Must exist in bank
      const int merge_bits = (int)count_wienerns_bits(
          is_uv, &x->mode_costs, &old_rusi->wienerns_info,
          &old_unit->ref_wienerns_bank, nsfilter_params, ALL_WIENERNS_CLASSES,
          INT64_MAX);
      assert(merge_bits == count_wienerns_bits_set(
                               is_uv, &x->mode_costs, &old_rusi->wienerns_info,
                               &old_unit->ref_wienerns_bank, nsfilter_params,
                               ALL_WIENERNS_CLASSES));
      old_unit->merge_bits_cand =
          x->mode_costs.wienerns_restore_cost[1] + merge_bits;
    } else {
      // This should be the last RU in the chain we are optimizing.
      // Old bank is not updated. Use the old value in token_wienerns_info_cand
      // to calculate the merge-ref.
      const int is_equal = check_wienerns_bank_eq(
          &old_unit->ref_wienerns_bank, token_wienerns_info_cand,
          nsfilter_params->ncoeffs, wiener_class_id, equal_ref_for_class);
      (void)is_equal;
      assert(is_equal >= 0);  // Must exist in bank

      // token_wienerns_info_cand has the best filters for classes <
      // wiener_class_id and the token filter at wiener_class_id. Remaining
      // filters are the computed RU filters that have not entered the merge
      // trial.
      token_wienerns_info_cand->bank_ref_for_class[wiener_class_id] =
          equal_ref_for_class[wiener_class_id];

      // Using count_wienerns_bits_set just in case.
      const int merge_bits = (int)count_wienerns_bits_set(
          is_uv, &x->mode_costs, token_wienerns_info_cand,
          &old_unit->ref_wienerns_bank, nsfilter_params, ALL_WIENERNS_CLASSES);
      old_unit->merge_bits_cand =
          x->mode_costs.wienerns_restore_cost[1] + merge_bits;
    }
    cost_merge_cand += RDCOST_DBL_WITH_NATIVE_BD_DIST(
        rsc->rdmult, old_unit->merge_bits_cand >> 4, old_unit->merge_sse_cand,
        bit_depth);
  }
  return cost_merge_cand;
}

double accumulate_merge_stats(const RestSearchCtxt *rsc,
                              const WienernsFilterParameters *nsfilter_params,
                              const WienerNonsepInfo *ref_wienerns_info_cand,
                              int begin_idx_cand, Vector *current_unit_stack,
                              Vector *current_unit_indices,
                              Vector *current_unit_offsets,
                              double *solver_A_AVG, double *solver_b_AVG,
                              int dim_A, int dim_b, int offset_A, int offset_b,
                              int wiener_class_id) {
  const int last_idx =
      ((RstUnitSnapshot *)avm_vector_back(current_unit_stack))->rest_unit_idx;
  const MACROBLOCK *const x = rsc->x;
  const int bit_depth = rsc->cm->seq_params.bit_depth;
  double cost_nomerge_cand = 0;
  int num_units = 0;
  const int num_entries = (int)current_unit_indices->size;
  // The list ends with the last unit on the stack, which is excluded from the
  // merge statistics accumulation.
  assert((int)current_unit_offsets->size == num_entries);
  assert(num_entries > 0);
  int n = 0;
  for (; n + 2 < num_entries; n += 2) {
    const int stack_pos0 =
        *(const int *)avm_vector_const_get(current_unit_offsets, n);
    RstUnitSnapshot *old_unit0 = (RstUnitSnapshot *)avm_vector_const_get(
        current_unit_stack, stack_pos0);
    assert(old_unit0->rest_unit_idx ==
           *(const int *)avm_vector_const_get(current_unit_indices, n));
    assert(old_unit0->rest_unit_idx != last_idx);
    cost_nomerge_cand +=
        RDCOST_DBL_WITH_NATIVE_BD_DIST(rsc->rdmult, old_unit0->current_bits >> 4,
                                       old_unit0->current_sse, bit_depth);

    const int stack_pos1 =
        *(const int *)avm_vector_const_get(current_unit_offsets, n + 1);
    RstUnitSnapshot *old_unit1 = (RstUnitSnapshot *)avm_vector_const_get(
        current_unit_stack, stack_pos1);
    assert(old_unit1->rest_unit_idx ==
           *(const int *)avm_vector_const_get(current_unit_indices, n + 1));
    assert(old_unit1->rest_unit_idx != last_idx);
    cost_nomerge_cand +=
        RDCOST_DBL_WITH_NATIVE_BD_DIST(rsc->rdmult, old_unit1->current_bits >> 4,
                                       old_unit1->current_sse, bit_depth);

    // Add both snapshots in original order before storing the tile once.
    for (int index = 0; index < dim_A; ++index) {
      double sum = solver_A_AVG[index];
      sum += old_unit0->A[index + offset_A];
      sum += old_unit1->A[index + offset_A];
      solver_A_AVG[index] = sum;
    }
    for (int index = 0; index < dim_b; ++index) {
      double sum = solver_b_AVG[index];
      sum += old_unit0->b[index + offset_b];
      sum += old_unit1->b[index + offset_b];
      solver_b_AVG[index] = sum;
    }
    num_units += 2;
  }
  for (; n + 1 < num_entries; ++n) {
    const int stack_pos =
        *(const int *)avm_vector_const_get(current_unit_offsets, n);
    RstUnitSnapshot *old_unit = (RstUnitSnapshot *)avm_vector_const_get(
        current_unit_stack, stack_pos);
    assert(old_unit->rest_unit_idx ==
           *(const int *)avm_vector_const_get(current_unit_indices, n));
    assert(old_unit->rest_unit_idx != last_idx);
    cost_nomerge_cand +=
        RDCOST_DBL_WITH_NATIVE_BD_DIST(rsc->rdmult, old_unit->current_bits >> 4,
                                       old_unit->current_sse, bit_depth);

    for (int index = 0; index < dim_A; ++index) {
      solver_A_AVG[index] += old_unit->A[index + offset_A];
    }
    for (int index = 0; index < dim_b; ++index) {
      solver_b_AVG[index] += old_unit->b[index + offset_b];
    }
    num_units++;
  }
#ifndef NDEBUG
  // Verify that the stored index list is exactly what a full stack scan with
  // the selection predicates would produce.
  {
    int expected = 0;
    bool has_begun = false;
    VECTOR_FOR_EACH(current_unit_stack, listed_unit) {
      RstUnitSnapshot *old_unit = (RstUnitSnapshot *)(listed_unit.pointer);
      RestUnitSearchInfo *old_rusi = &rsc->rusi[old_unit->rest_unit_idx];
      if (old_unit->rest_unit_idx == begin_idx_cand) has_begun = true;
      if (!has_begun) continue;
      if (old_unit->rest_unit_idx == last_idx) continue;
      if (old_rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] ==
              RESTORE_WIENER_NONSEP &&
          !check_wienerns_eq(&old_rusi->wienerns_info,
                             ref_wienerns_info_cand, nsfilter_params->ncoeffs,
                             wiener_class_id))
        continue;
      assert(expected < num_entries);
      assert(*(const int *)avm_vector_const_get(current_unit_indices,
                                                expected) ==
             old_unit->rest_unit_idx);
      expected++;
    }
    assert(expected == num_units);
    assert(*(const int *)avm_vector_const_get(current_unit_indices,
                                              num_entries - 1) == last_idx);
  }
#endif
  assert(num_units + 1 == num_entries);
  // Divide A and b by vector size + 1 to get average.
  for (int index = 0; index < dim_A; ++index) {
    solver_A_AVG[index] = DIVIDE_AND_ROUND(solver_A_AVG[index], num_units + 1);
  }
  for (int index = 0; index < dim_b; ++index) {
    solver_b_AVG[index] = DIVIDE_AND_ROUND(solver_b_AVG[index], num_units + 1);
  }

  return cost_nomerge_cand;
}

#define RU_ON_WEIGHT 1
#define RU_OFF_WEIGHT 1e-10

static void gather_stats_wienerns_unit(RestSearchCtxt *rsc,
                                       const RestorationTileLimits *limits,
                                       int rest_unit_idx,
                                       int rest_unit_idx_in_rutile,
                                       RstUnitStats *unit_stats_out) {
  RestorationUnitInfo rui;
  initialize_rui_for_nonsep_search(rsc, &rui);
  rui.luma = rsc->luma_stat;
  rui.restoration_type = RESTORE_WIENER_NONSEP;
  const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
      rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);
  assert(rsc->num_filter_classes == rsc->wienerns_bank.filter[0].num_classes);

  set_rui_mbmi_index(rsc, limits, &rui);
  // Calculate and save this RU's stats.
  RstUnitStats unit_stats;
  memset(&unit_stats, 0, sizeof(unit_stats));
  RestUnitSearchInfo *rusi = &rsc->rusi[rest_unit_idx];
  unit_stats.real_sse = 0;
  if (!rusi->bru_unit_skipped) {
    unit_stats.real_sse = av2_compute_stats_for_wienerns_filter(
        rsc->dgd_buffer, rsc->src_buffer, limits, rsc->dgd_stride,
        rsc->src_stride, &rui, rsc->cm->seq_params.bit_depth, unit_stats.A,
        unit_stats.b, unit_stats.num_pixels_in_class, nsfilter_params,
        rsc->num_stats_classes);
  }
  unit_stats.ru_idx = rest_unit_idx;
  unit_stats.ru_idx_in_tile = rest_unit_idx_in_rutile - rsc->ru_idx_base;
  unit_stats.limits = *limits;
  unit_stats.plane = rsc->plane;
  unit_stats.num_stats_classes = rsc->num_stats_classes;
  unit_stats.weight = RU_ON_WEIGHT;
  *unit_stats_out = unit_stats;
}

// Records the RU in rsc->wienerns_stats. The stats themselves are computed
// later by compute_wienerns_stats_mt().
static void gather_stats_wienerns(const RestorationTileLimits *limits,
                                  const AV2PixelRect *tile_rect,
                                  int rest_unit_idx,
                                  int rest_unit_idx_in_rutile, void *priv,
                                  RestorationLineBuffers *rlbs) {
  (void)rlbs;
  (void)tile_rect;

  RestSearchCtxt *rsc = (RestSearchCtxt *)priv;
  assert(rsc->num_filter_classes == rsc->wienerns_bank.filter[0].num_classes);

  if (avm_vector_resize(rsc->wienerns_stats, rsc->wienerns_stats->size + 1) ==
      VECTOR_ERROR)
    return;
  RstUnitStats *unit_stats =
      (RstUnitStats *)avm_vector_back(rsc->wienerns_stats);
  if (rsc->rusi[rest_unit_idx].bru_unit_skipped) {
    memset(unit_stats, 0, sizeof(*unit_stats));
  }
  unit_stats->weight = RU_ON_WEIGHT;
  unit_stats->ru_idx = rest_unit_idx;
  unit_stats->ru_idx_in_tile = rest_unit_idx_in_rutile - rsc->ru_idx_base;
  unit_stats->limits = *limits;
  unit_stats->plane = rsc->plane;
  unit_stats->num_stats_classes = rsc->num_stats_classes;
}

// Computes the stats of one RU recorded by gather_stats_wienerns(). Only reads
// rsc, so several RUs can be done at the same time.
static void compute_unit_stats_wienerns(const RestSearchCtxt *rsc,
                                        RstUnitStats *unit_stats,
                                        WienernsStatsScratch *scratch) {
  if (rsc->rusi[unit_stats->ru_idx].bru_unit_skipped) return;

  RestorationUnitInfo rui;
  initialize_rui_for_nonsep_search(rsc, &rui);
  rui.luma = rsc->luma_stat;
  rui.restoration_type = RESTORE_WIENER_NONSEP;
  set_rui_mbmi_index(rsc, &unit_stats->limits, &rui);
  const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
      rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);
  unit_stats->real_sse = compute_stats_for_wienerns_filter(
      rsc->dgd_buffer, rsc->src_buffer, &unit_stats->limits, rsc->dgd_stride,
      rsc->src_stride, &rui, rsc->cm->seq_params.bit_depth, unit_stats->A,
      unit_stats->b, unit_stats->num_pixels_in_class, nsfilter_params,
      unit_stats->num_stats_classes, scratch);
}

typedef struct {
  const RestSearchCtxt *rsc;
  RstUnitStats *stats;
  int num_units;
  int next_unit;
#if CONFIG_MULTITHREAD
  pthread_mutex_t mutex;
#endif
} WienernsStatsJobs;

// Computes the Wiener stats of RUs until none are left.
static int wienerns_stats_worker(void *arg1, void *arg2) {
  WienernsStatsJobs *jobs = (WienernsStatsJobs *)arg1;
  WienernsStatsScratch *scratch = (WienernsStatsScratch *)arg2;
  while (1) {
#if CONFIG_MULTITHREAD
    pthread_mutex_lock(&jobs->mutex);
#endif
    const int unit = jobs->next_unit++;
#if CONFIG_MULTITHREAD
    pthread_mutex_unlock(&jobs->mutex);
#endif
    if (unit >= jobs->num_units) break;
    compute_unit_stats_wienerns(jobs->rsc, &jobs->stats[unit], scratch);
  }
  return 1;
}

// Fills in the stats of all RUs in rsc->wienerns_stats. Each RU writes only its
// own slot, so the result does not depend on the number of workers.
static void compute_wienerns_stats_mt(RestSearchCtxt *rsc) {
  WienernsStatsJobs jobs;
  jobs.rsc = rsc;
  jobs.stats = (RstUnitStats *)rsc->wienerns_stats->data;
  jobs.num_units = (int)rsc->wienerns_stats->size;
  jobs.next_unit = 0;

  // The worker always locks the mutex, so it is set up even for one worker.
#if CONFIG_MULTITHREAD
  pthread_mutex_init(&jobs.mutex, NULL);
#endif
  const int num_workers = AVMMIN(rsc->num_workers, jobs.num_units);
  lr_run_workers(rsc, num_workers, wienerns_stats_worker, &jobs,
                 rsc->stats_scratch, sizeof(*rsc->stats_scratch));
#if CONFIG_MULTITHREAD
  pthread_mutex_destroy(&jobs.mutex);
#endif
}


// Returns the sse of using the frame filters on the RU specified with limits.
static int64_t evaluate_frame_filter(RestSearchCtxt *rsc,
                                     const RestorationTileLimits *limits,
                                     RestorationUnitInfo *rui) {
  int num_classes = rsc->num_filter_classes;
  assert(rui->wienerns_info.num_classes == num_classes);

  // Assume one set of filters for now.
  const int num_frame_filters = rsc->frame_filter_bank.bank_size_for_class[0];
  (void)num_frame_filters;
  assert(num_frame_filters == 1);
  for (int c_id = 1; c_id < num_classes; ++c_id) {
    assert(rsc->frame_filter_bank.bank_size_for_class[c_id] ==
           num_frame_filters);
  }

  // Copy from bank to rui, all classes are at the same ref in the dictionary.
  const int frame_filter_ref = 0;
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    const WienerNonsepInfo *bank_info = av2_constref_from_wienerns_bank(
        &rsc->frame_filter_bank, frame_filter_ref, c_id);
    copy_nsfilter_taps_for_class(&rui->wienerns_info, bank_info, c_id);
    rui->wienerns_info.match_indices[c_id] = bank_info->match_indices[c_id];
    rui->wienerns_info.bank_ref_for_class[c_id] = 0;
  }

  // Evaluate on RU using all classes.
  rui->wiener_class_id_restrict = -1;
  const int64_t sse =
      calc_finer_tile_search_error(rsc, limits, &rsc->tile_rect, rui);
  return sse;
}

// Determines the cost of using the frame filters on an RU
// (RESTORE_WIENER_NONSEP mode), compares the cost to none (RESTORE_NONE), and
// updates the RU mode, sse, bits accordingly.
static int64_t decide_wienerns_on_off(RestSearchCtxt *rsc, int rest_unit_idx,
                                      double cost_none, int64_t bits_none) {
  RestUnitSearchInfo *rusi = &rsc->rusi[rest_unit_idx];
  const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
      rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);
  const MACROBLOCK *const x = rsc->x;
  const int bit_depth = rsc->cm->seq_params.bit_depth;

  const WienerNonsepInfoBank *bank_to_use = &rsc->frame_filter_bank;

  int equal_ref_for_class[WIENERNS_MAX_CLASSES] = { 0 };
  const int is_equal = check_wienerns_bank_eq(
      bank_to_use, &rusi->wienerns_info, nsfilter_params->ncoeffs,
      ALL_WIENERNS_CLASSES, equal_ref_for_class);
  (void)is_equal;
  assert(is_equal == 0);

  const int num_frame_filters = rsc->frame_filter_bank.bank_size_for_class[0];
  (void)num_frame_filters;
  for (int c_id = 1; c_id < rsc->num_filter_classes; ++c_id) {
    assert(rsc->frame_filter_bank.bank_size_for_class[c_id] ==
           num_frame_filters);
  }
  // Assume one set of filters for now.
  assert(num_frame_filters == 1);
  const int64_t filter_tap_bits = 0;
  const int64_t bits_wienerns =
      x->mode_costs.wienerns_restore_cost[1] + filter_tap_bits;
  double cost_wienerns = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, bits_wienerns >> 4, rusi->sse[RESTORE_WIENER_NONSEP],
      bit_depth);

  const RestorationType rtype =
      (cost_wienerns < cost_none) ? RESTORE_WIENER_NONSEP : RESTORE_NONE;
  rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] = rtype;
  rsc->sse += rusi->sse[rtype];
  const int64_t bits = (cost_wienerns < cost_none) ? bits_wienerns : bits_none;
  rsc->bits += bits;

  if (cost_wienerns < cost_none)
    av2_add_to_wienerns_bank(&rsc->wienerns_bank, &rusi->wienerns_info,
                             ALL_WIENERNS_CLASSES);
  return bits;
}

static void search_wienerns_unit(RestSearchCtxt *rsc,
                                 const RestorationTileLimits *limits,
                                 const AV2PixelRect *tile_rect,
                                 int rest_unit_idx,
                                 int rest_unit_idx_in_rutile,
                                 const LfmtWienernsPrepUnit *prepared) {
  (void)tile_rect;
  RestUnitSearchInfo *rusi = &rsc->rusi[rest_unit_idx];

  if (rusi->bru_unit_skipped) {
    for (RestorationType r = 0; r < RESTORE_SWITCHABLE_TYPES; ++r) {
      rusi->best_rtype[r] = RESTORE_NONE;
    }
  }

  const MACROBLOCK *const x = rsc->x;
  const int64_t bits_none = x->mode_costs.wienerns_restore_cost[0];
  const int bit_depth = rsc->cm->seq_params.bit_depth;
  double cost_none = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, bits_none >> 4, rusi->sse[RESTORE_NONE], bit_depth);

  RestorationUnitInfo rui;
  initialize_rui_for_nonsep_search(rsc, &rui);
  set_rui_mbmi_index(rsc, limits, &rui);

  // Classification has already been calculated by search_pc_wiener_visitor().
  rui.compute_classification = 0;
  // Ensure search_pc_wiener_visitor was done and classification was computed.
  assert(rsc->classification_is_buffered);

  rui.restoration_type = RESTORE_WIENER_NONSEP;
  const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
      rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);

  const RstUnitStats *unit_stats = (const RstUnitStats *)avm_vector_const_get(
      rsc->wienerns_stats, rest_unit_idx_in_rutile);
  assert(unit_stats->ru_idx == rest_unit_idx);
  assert(unit_stats->ru_idx_in_tile + rsc->ru_idx_base ==
         rest_unit_idx_in_rutile);
  assert(unit_stats->plane == rsc->plane);
  assert(rusi->sse[RESTORE_NONE] == unit_stats->real_sse);

  if (rsc->frame_filters_on && !rusi->bru_unit_skipped) {
    // Pick the best filter for this RU.
    rusi->sse[RESTORE_WIENER_NONSEP] = evaluate_frame_filter(rsc, limits, &rui);

    assert(rusi->sse[RESTORE_WIENER_NONSEP] != INT64_MAX);
    rusi->wienerns_info = rui.wienerns_info;
    // Pick among filtering or RESTORE_NONE.
    decide_wienerns_on_off(rsc, rest_unit_idx, cost_none, bits_none);
    if (rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] == RESTORE_WIENER_NONSEP)
      rsc->num_wiener_nonsep++;
    return;
  }

  int candidate_ok = 0;
  if (prepared != NULL) {
    if (!prepared->bru_skipped) {
      double best_cand_cost = DBL_MAX;
      for (int s = 0; s < prepared->nsubsets; ++s) {
        if (!prepared->valid[s]) continue;
        WienerNonsepInfo cand = prepared->cand[s];
        const int64_t cand_bits = count_wienerns_bits_set(
            rsc->plane, &x->mode_costs, &cand, &rsc->wienerns_bank,
            nsfilter_params, ALL_WIENERNS_CLASSES);
        int64_t est = prepared->est_dist[s];
        if (est < 0) est = 0;
        const double cand_cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
            rsc->rdmult, cand_bits >> 4, est, bit_depth);
        if (!candidate_ok || cand_cost < best_cand_cost) {
          best_cand_cost = cand_cost;
          rui.wienerns_info = cand;
          candidate_ok = 1;
        }
      }
    }
  } else if (!rusi->bru_unit_skipped) {
    candidate_ok = compute_quantized_wienerns_filter(
        rsc, limits, &rsc->tile_rect, &rui, unit_stats->A, unit_stats->b,
        unit_stats->real_sse, nsfilter_params);
  }
  if (!candidate_ok) {
    rsc->bits += bits_none;
    rsc->sse += rusi->sse[RESTORE_NONE];
    rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] = RESTORE_NONE;
    rusi->sse[RESTORE_WIENER_NONSEP] = INT64_MAX;
    return;
  }
  avm_clear_system_state();
  rusi->sse[RESTORE_WIENER_NONSEP] = finer_tile_search_wienerns(
      rsc, limits, &rsc->tile_rect, &rui, nsfilter_params, 1,
      &rsc->wienerns_bank, ALL_WIENERNS_CLASSES, unit_stats);

  rusi->wienerns_info = rui.wienerns_info;
  assert(rusi->sse[RESTORE_WIENER_NONSEP] != INT64_MAX);

  const int num_classes = rsc->num_filter_classes;
  assert(num_classes == rsc->wienerns_bank.filter[0].num_classes);
  // Merge candidates are evaluated in the statistics domain only with
  // single-class statistics.
  const int use_stat_merge = rsc->lpf_sf->wienerns_stat_merge_eval &&
                             num_classes == 1 &&
                             unit_stats->num_stats_classes == 1;
  if (num_classes > 1) {
    rui.wiener_class_id_restrict = -1;
    calc_finer_tile_search_error(rsc, limits, &rsc->tile_rect, &rui);
  }
  double solver_A_AVG[WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX];
  const int class_dim_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  double solver_b_AVG[WIENERNS_TAPS_MAX];
  const int class_dim_b = WIENERNS_TAPS_MAX;
  const int coeffs_dim_A = nsfilter_params->ncoeffs * nsfilter_params->ncoeffs;
  const int coeffs_dim_b = nsfilter_params->ncoeffs;

  int is_uv = (rsc->plane != AVM_PLANE_Y);
  Vector *current_unit_stack = rsc->unit_stack;
  int64_t bits_nomerge_base =
      x->mode_costs.wienerns_restore_cost[1] +
      count_wienerns_bits_set(rsc->plane, &x->mode_costs, &rusi->wienerns_info,
                              &rsc->wienerns_bank, nsfilter_params,
                              ALL_WIENERNS_CLASSES);

  // Only test the reference in rusi->wienerns_info.bank_ref, generated from
  // the count call above.
  int ns_bank_ref_base[WIENERNS_MAX_CLASSES];
  memcpy(ns_bank_ref_base, rusi->wienerns_info.bank_ref_for_class,
         num_classes * sizeof(*ns_bank_ref_base));

  // Copy the bank_refs to rui.
  memcpy(rui.wienerns_info.bank_ref_for_class,
         rusi->wienerns_info.bank_ref_for_class,
         num_classes * sizeof(*ns_bank_ref_base));
  double cost_nomerge_base = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, bits_nomerge_base >> 4, rusi->sse[RESTORE_WIENER_NONSEP],
      bit_depth);
  const int bits_min = x->mode_costs.wienerns_restore_cost[1] +
                       x->mode_costs.merged_param_cost[1] +
                       (1 << AV2_PROB_COST_SHIFT);
  const double cost_min = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, bits_min >> 4, rusi->sse[RESTORE_WIENER_NONSEP], bit_depth);
  const double cost_nomerge_thr = (cost_nomerge_base + 3 * cost_min) / 4;
  const RestorationType rtype =
      (cost_none <= cost_nomerge_thr) ? RESTORE_NONE : RESTORE_WIENER_NONSEP;
  if (cost_none <= cost_nomerge_thr) {
    bits_nomerge_base = bits_none;
    cost_nomerge_base = cost_none;
  }

  RstUnitSnapshot unit_snapshot;
  memset(&unit_snapshot, 0, sizeof(unit_snapshot));
  unit_snapshot.limits = *limits;
  unit_snapshot.rest_unit_idx = rest_unit_idx;
  unit_snapshot.A = unit_stats->A;
  unit_snapshot.b = unit_stats->b;
  unit_snapshot.stat_sse_offset = 0;
  if (use_stat_merge) {
    unit_snapshot.stat_sse_offset =
        (double)rusi->sse[RESTORE_WIENER_NONSEP] -
        predict_sse_from_stats(
            unit_stats->A, unit_stats->b, rusi->sse[RESTORE_NONE],
            const_nsfilter_taps(&rusi->wienerns_info, 0), nsfilter_params);
  }
  rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] = rtype;
  rsc->sse += rusi->sse[rtype];
  rsc->bits += bits_nomerge_base;
  unit_snapshot.current_sse = rusi->sse[rtype];
  unit_snapshot.current_bits = bits_nomerge_base;
  // Only matters for first unit in stack.
  unit_snapshot.ref_wienerns_bank = rsc->wienerns_bank;
  // If current_unit_stack is empty, we can leave early.
  if (avm_vector_is_empty(current_unit_stack)) {
    if (rtype == RESTORE_WIENER_NONSEP)
      av2_add_to_wienerns_bank(&rsc->wienerns_bank, &rusi->wienerns_info,
                               ALL_WIENERNS_CLASSES);
    avm_vector_push_back(current_unit_stack, &unit_snapshot);
    if (rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] == RESTORE_WIENER_NONSEP)
      rsc->num_wiener_nonsep++;
    return;
  }
  // Handles special case where no-merge filter is equal to merged
  // filter for the stack - we don't want to perform another merge and
  // get a less optimal filter, but we want to continue building the stack.
  int equal_ref_for_class[WIENERNS_MAX_CLASSES] = { 0 };
  if (rtype == RESTORE_WIENER_NONSEP &&
      check_wienerns_bank_eq(&rsc->wienerns_bank, &rusi->wienerns_info,
                             nsfilter_params->ncoeffs, ALL_WIENERNS_CLASSES,
                             equal_ref_for_class) >= 0) {
    rsc->bits -= bits_nomerge_base;
    memcpy(rusi->wienerns_info.bank_ref_for_class, equal_ref_for_class,
           rusi->wienerns_info.num_classes * (*equal_ref_for_class));
    unit_snapshot.current_bits =
        x->mode_costs.wienerns_restore_cost[1] +
        count_wienerns_bits_set(is_uv, &x->mode_costs, &rusi->wienerns_info,
                                &rsc->wienerns_bank, nsfilter_params,
                                ALL_WIENERNS_CLASSES);
    rsc->bits += unit_snapshot.current_bits;
    avm_vector_push_back(current_unit_stack, &unit_snapshot);
    if (rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] == RESTORE_WIENER_NONSEP)
      rsc->num_wiener_nonsep++;
    return;
  }
  // Push current unit onto stack.
  avm_vector_push_back(current_unit_stack, &unit_snapshot);
  const int last_idx =
      ((RstUnitSnapshot *)avm_vector_back(current_unit_stack))->rest_unit_idx;

  double cost_merge = DBL_MAX;
  double cost_nomerge = 0;
  int begin_idx[WIENERNS_MAX_CLASSES];
  int bank_ref[WIENERNS_MAX_CLASSES];

  // Set rui_merge_best as the current best filters with the best refs.
  RestorationUnitInfo rui_merge_best = rui;

  // Trial start
  int merged_class_count = 0;
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    bank_ref[c_id] = -1;
    begin_idx[c_id] = -1;
    for (int bank_ref_cand = 0;
         bank_ref_cand <
         AVMMAX(1, rsc->wienerns_bank.bank_size_for_class[c_id]);
         bank_ref_cand++) {
#if MERGE_DRL_SEARCH_LEVEL == 1
      // Only check the best and zero references for the solved filter.
      if (bank_ref_cand != 0 && bank_ref_cand != ns_bank_ref_base[c_id])
        continue;
#elif MERGE_DRL_SEARCH_LEVEL == 2
      // Only check the best reference for the solved filter.
      if (bank_ref_cand != ns_bank_ref_base[c_id]) continue;
#else
      (void)ns_bank_ref_base;
#endif

      // Needed to track the set of merge candidate RUs.
      // set_merge_sse_and_bits() uses ALL_WIENERNS_CLASSES to calculate bits.
      // Hence initialize with the best filters we have from rui_merge_best but
      // use the c_id filter from the bank. The latter is needed to calculate
      // merge bits for c_id, the former all other bits.
      WienerNonsepInfo token_wienerns_info_cand = rui_merge_best.wienerns_info;
      copy_nsfilter_taps_for_class(
          &token_wienerns_info_cand,
          av2_constref_from_wienerns_bank(&rsc->wienerns_bank, bank_ref_cand,
                                          c_id),
          c_id);
      token_wienerns_info_cand.bank_ref_for_class[c_id] = bank_ref_cand;

      // Keep track of would be merge leader's bank.
      WienerNonsepInfoBank *begin_wienerns_bank = NULL;
      // Get the begin unit of the run using the candidate taps.
      int begin_idx_cand =
          get_merge_begin_index(rsc, nsfilter_params, &token_wienerns_info_cand,
                                current_unit_stack, &begin_wienerns_bank, c_id);
      if (begin_idx_cand == -1) continue;
      assert(begin_wienerns_bank != NULL);
      begin_wienerns_bank = begin_wienerns_bank != NULL ? &rsc->wienerns_bank
                                                        : begin_wienerns_bank;

      // Populate current_unit_indices with the indices of RUs using this
      // filter.
      Vector *current_unit_indices = rsc->unit_indices;
      Vector *current_unit_offsets = rsc->unit_offsets;
      rst_vector_clear(current_unit_indices);
      rst_vector_clear(current_unit_offsets);
      populate_current_unit_indices(
          rsc, nsfilter_params, &token_wienerns_info_cand, begin_idx_cand,
          current_unit_stack, current_unit_indices, current_unit_offsets,
          c_id);

      // Initialize stats.
      double cost_nomerge_cand = cost_nomerge_base;
      const int offset_A = c_id * class_dim_A;
      memcpy(solver_A_AVG, unit_stats->A + offset_A,
             coeffs_dim_A * sizeof(*unit_stats->A));

      const int offset_b = c_id * class_dim_b;
      memcpy(solver_b_AVG, unit_stats->b + offset_b,
             coeffs_dim_b * sizeof(*unit_stats->b));

      // Get current cost and the average of A and b.
      cost_nomerge_cand += accumulate_merge_stats(
          rsc, nsfilter_params, &token_wienerns_info_cand, begin_idx_cand,
          current_unit_stack, current_unit_indices, current_unit_offsets,
          solver_A_AVG, solver_b_AVG, coeffs_dim_A, coeffs_dim_b, offset_A,
          offset_b, c_id);

      // Generate new filter.
      RestorationUnitInfo rui_merge_cand = rui_merge_best;
      rui_merge_cand.restoration_type = RESTORE_WIENER_NONSEP;

      const int num_feat = nsfilter_params->ncoeffs;
      int linsolve_successful = compute_wienerns_filter_select_master(
          rsc, limits, &rsc->tile_rect, &rui_merge_cand, c_id, num_feat,
          nsfilter_params->nsubsets - 1, solver_A_AVG, num_feat, solver_b_AVG,
          rsc->wienerns_tmpbuf, nsfilter_params, 0);
      if (!linsolve_successful) continue;

      avm_clear_system_state();

      // After this call rsc will have updated buffers. We will reset below if
      // not merging.
      if (!use_stat_merge) {
        finer_tile_search_wienerns(rsc, NULL, &rsc->tile_rect, &rui_merge_cand,
                                   nsfilter_params, 1, begin_wienerns_bank, c_id,
                                   unit_stats);
      }

      // Iterate through vector to set candidate merge sse and bits on
      // current_unit_stack.
      const double cost_merge_cand = set_cand_merge_sse_and_bits(
          rsc, nsfilter_params, &rsc->tile_rect, begin_idx_cand,
          current_unit_stack, &token_wienerns_info_cand, &rui_merge_cand, c_id,
          use_stat_merge);

      // Find the candidate that brings the largest improvement over touched
      // RUs. The best such candidate can still be worse than nomerge.
      if (cost_merge_cand - cost_nomerge_cand < cost_merge - cost_nomerge) {
        begin_idx[c_id] = begin_idx_cand;
        bank_ref[c_id] = bank_ref_cand;
        cost_merge = cost_merge_cand;
        cost_nomerge = cost_nomerge_cand;
        bool has_begun = false;
        VECTOR_FOR_EACH(current_unit_stack, listed_unit) {
          RstUnitSnapshot *old_unit = (RstUnitSnapshot *)(listed_unit.pointer);
          RestUnitSearchInfo *old_rusi = &rsc->rusi[old_unit->rest_unit_idx];
          if (old_unit->rest_unit_idx == begin_idx_cand) has_begun = true;
          if (!has_begun) continue;
          if (old_rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] ==
                  RESTORE_WIENER_NONSEP &&
              old_unit->rest_unit_idx != last_idx &&
              !check_wienerns_eq(&old_rusi->wienerns_info,
                                 &token_wienerns_info_cand,
                                 nsfilter_params->ncoeffs, c_id))
            continue;
          old_unit->merge_sse = old_unit->merge_sse_cand;
          old_unit->merge_bits = old_unit->merge_bits_cand;
        }

        if (cost_merge < cost_nomerge) {
          // We found a better merge candidate that will be merged. Update best
          // filters.
          // Keep track of bank_ref_for_class as we will assign rui_merge_best
          // to token_wienerns_info_cand which in turn will be used to calculate
          // bits in set_cand_merge_sse_and_bits().
          rui_merge_cand.wienerns_info.bank_ref_for_class[c_id] = bank_ref_cand;
          copy_nsfilter_taps_for_class(&rui_merge_best.wienerns_info,
                                       &rui_merge_cand.wienerns_info, c_id);
        }
      }
      if (num_classes > 1 &&
          (begin_idx[c_id] != begin_idx_cand || cost_merge >= cost_nomerge)) {
        // We will not be merging this trial even if it is the best cand. Reset
        // rsc buffers to the best solution so far. Re-establish dst.
        rui_merge_best.wiener_class_id_restrict = c_id;
        reset_unit_stack_dst_buffers(rsc, NULL, &rsc->tile_rect,
                                     &rui_merge_best);
      }
      rst_vector_clear(current_unit_indices);
      rst_vector_clear(current_unit_offsets);
    }
    // Trial end

    RstUnitSnapshot *last_unit = avm_vector_back(current_unit_stack);
    RestUnitSearchInfo *last_rusi = &rsc->rusi[last_unit->rest_unit_idx];
    (void)last_rusi;
    if (cost_merge < cost_nomerge && begin_idx[c_id] != -1) {
      ++merged_class_count;
      const WienerNonsepInfo *token_wienerns_info =
          av2_constref_from_wienerns_bank(&rsc->wienerns_bank, bank_ref[c_id],
                                          c_id);
      // Update data within the stack.
      bool has_begun = false;
      VECTOR_FOR_EACH(current_unit_stack, listed_unit) {
        RstUnitSnapshot *old_unit = (RstUnitSnapshot *)(listed_unit.pointer);
        RestUnitSearchInfo *old_rusi = &rsc->rusi[old_unit->rest_unit_idx];
        if (old_unit->rest_unit_idx == begin_idx[c_id]) has_begun = true;
        if (!has_begun) continue;
        if (old_rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] ==
                RESTORE_WIENER_NONSEP &&
            old_unit->rest_unit_idx != last_idx &&
            !check_wienerns_eq(&old_rusi->wienerns_info, token_wienerns_info,
                               nsfilter_params->ncoeffs, c_id))
          continue;

        if (old_unit->rest_unit_idx != begin_idx[c_id]) {
          const int is_equal = check_wienerns_bank_eq(
              &old_unit->ref_wienerns_bank, token_wienerns_info,
              nsfilter_params->ncoeffs, c_id, equal_ref_for_class);
          (void)is_equal;
          assert(is_equal >= 0);  // Must exist in bank
          // Update bank.
          av2_upd_to_wienerns_bank(&old_unit->ref_wienerns_bank,
                                   equal_ref_for_class[c_id],
                                   &rui_merge_best.wienerns_info, c_id);
          // Copy filter taps.
          copy_nsfilter_taps_for_class(&old_rusi->wienerns_info,
                                       &rui_merge_best.wienerns_info, c_id);
          // Keep track of bank_ref as copy_nsfilter_taps_for_class updates it.
          old_rusi->wienerns_info.bank_ref_for_class[c_id] =
              equal_ref_for_class[c_id];
        } else {
          // Merge leader. Copy filter taps.
          copy_nsfilter_taps_for_class(&old_rusi->wienerns_info,
                                       &rui_merge_best.wienerns_info, c_id);
          // Keep track of bank_ref as copy_nsfilter_taps_for_class updates it.
          count_wienerns_bits_set(
              is_uv, &x->mode_costs, &old_rusi->wienerns_info,
              &old_unit->ref_wienerns_bank, nsfilter_params, c_id);
        }
        old_rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] = RESTORE_WIENER_NONSEP;
        old_rusi->sse[RESTORE_WIENER_NONSEP] = old_unit->merge_sse;
        rsc->sse -= old_unit->current_sse;
        rsc->sse += old_unit->merge_sse;
        rsc->bits -= old_unit->current_bits;
        rsc->bits += old_unit->merge_bits;
        old_unit->current_sse = old_unit->merge_sse;
        old_unit->current_bits = old_unit->merge_bits;
      }
      // Above we updated the entire stack. Here we update rsc->wienerns_bank.
      const int is_equal = check_wienerns_bank_eq(
          &last_unit->ref_wienerns_bank, &rui_merge_best.wienerns_info,
          nsfilter_params->ncoeffs, c_id, equal_ref_for_class);
      (void)is_equal;
      assert(is_equal >= 0);  // Must exist in bank
      assert(check_wienerns_eq(
          &rui_merge_best.wienerns_info,
          av2_constref_from_wienerns_bank(
              &last_unit->ref_wienerns_bank,
              rui_merge_best.wienerns_info.bank_ref_for_class[c_id], c_id),
          nsfilter_params->ncoeffs, c_id));
      av2_upd_to_wienerns_bank(&rsc->wienerns_bank, equal_ref_for_class[c_id],
                               &rui_merge_best.wienerns_info, c_id);
    } else {
      assert(check_wienerns_eq(&last_rusi->wienerns_info,
                               &rui_merge_best.wienerns_info,
                               nsfilter_params->ncoeffs, c_id));
      // Copy current unit from the top of the stack.
      // memset(&unit_snapshot, 0, sizeof(unit_snapshot));
      // unit_snapshot = *(RstUnitSnapshot
      // *)avm_vector_back(current_unit_stack); RESTORE_WIENER_NONSEP units
      // become start of new stack, and RESTORE_NONE units are discarded.
      if (rtype == RESTORE_WIENER_NONSEP) {
        // We may be merging some c_ids but not this one.
        av2_add_to_wienerns_bank(&rsc->wienerns_bank, &rusi->wienerns_info,
                                 c_id);
        // rst_vector_clear(current_unit_stack);
        // avm_vector_push_back(current_unit_stack, &unit_snapshot);
      }
    }
  }
  if (merged_class_count == 0 && rtype != RESTORE_WIENER_NONSEP) {
    avm_vector_pop_back(current_unit_stack);
  }
  if (rusi->best_rtype[RESTORE_WIENER_NONSEP - 1] == RESTORE_WIENER_NONSEP)
    rsc->num_wiener_nonsep++;
}


static void search_wienerns_visitor(const RestorationTileLimits *limits,
                                    const AV2PixelRect *tile_rect,
                                    int rest_unit_idx,
                                    int rest_unit_idx_in_rutile, void *priv,
                                    RestorationLineBuffers *rlbs) {
  (void)rlbs;
  RestSearchCtxt *rsc = (RestSearchCtxt *)priv;
  search_wienerns_unit(rsc, limits, tile_rect, rest_unit_idx,
                       rest_unit_idx_in_rutile, NULL);
}

static int get_switchable_restore_cost(const AV2_COMMON *const cm,
                                       const MACROBLOCK *const x, int plane,
                                       int rest_type) {
  (void)cm;
  int cost = 0;
  if (plane) return 0;
  for (int re = 0; re <= RESTORE_SWITCHABLE - 2; re++) {
    if (cm->features.lr_tools_disable_mask[plane] & (1 << re)) continue;
    const int found = (re == rest_type);
    cost += x->mode_costs.switchable_flex_restore_cost[re][plane][found];
    if (found) break;
  }
  return cost;
}

static int64_t count_switchable_bits(int rest_type, RestSearchCtxt *rsc,
                                     RestUnitSearchInfo *rusi) {
  const MACROBLOCK *const x = rsc->x;
  const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
      rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);

  // Ensure search_switchable does not punish frame level filters.
  const WienerNonsepInfoBank *bank_to_use =
      rsc->adjust_switchable_for_frame_filters ? &rsc->frame_filter_bank
                                               : &rsc->wienerns_bank;

  if (rest_type > RESTORE_NONE) {
    if (rusi->best_rtype[rest_type - 1] == RESTORE_NONE)
      rest_type = RESTORE_NONE;
  }
  int64_t coeff_bits = 0;
  switch (rest_type) {
    case RESTORE_NONE: coeff_bits = 0; break;
    case RESTORE_PC_WIENER:
      // No side-information for now.
      coeff_bits = 0;
      break;
    case RESTORE_WIENER_NONSEP:
      coeff_bits = count_wienerns_bits_set(
          rsc->plane, &x->mode_costs, &rusi->wienerns_info, bank_to_use,
          nsfilter_params, ALL_WIENERNS_CLASSES);
      break;
    default: assert(0); break;
  }

  if (rsc->adjust_switchable_for_frame_filters &&
      rest_type == RESTORE_WIENER_NONSEP &&
      rsc->frame_filter_bank.bank_size_for_class[0] == 1) {
    coeff_bits = 0;
  }

  const int64_t bits =
      get_switchable_restore_cost(rsc->cm, x, rsc->plane, rest_type) +
      coeff_bits;
  return bits;
}

static void search_switchable_visitor(const RestorationTileLimits *limits,
                                      const AV2PixelRect *tile_rect,
                                      int rest_unit_idx, int rest_unit_idx_seq,
                                      void *priv,
                                      RestorationLineBuffers *rlbs) {
  (void)limits;
  (void)tile_rect;
  (void)rlbs;
  (void)rest_unit_idx_seq;
  RestSearchCtxt *rsc = (RestSearchCtxt *)priv;
  RestUnitSearchInfo *rusi = &rsc->rusi[rest_unit_idx];

  const MACROBLOCK *const x = rsc->x;

  bool skip_search = rsc->plane > 0;
  if (rusi->bru_unit_skipped) {
    skip_search = true;
  }
  if (skip_search) {
    rsc->sse += rusi->sse[RESTORE_NONE];
    rusi->best_rtype[RESTORE_SWITCHABLE - 1] = RESTORE_NONE;
    return;
  }

  if (!rsc->adjust_switchable_for_frame_filters && rsc->frame_filters_on &&
      rsc->wienerns_bank.bank_size_for_class[0] == 1) {
    assert(rsc->frame_filter_dictionary != NULL);
    assert(rsc->cm->translated_pcwiener_filters != NULL);
    assert(rsc->cm->translation_done);
    int dict_stride = rsc->frame_filter_dictionary_stride;
    int16_t *frame_filter_dictionary = rsc->frame_filter_dictionary;
    if (!rsc->frame_filter_dictionary_ready) {
      rsc->num_ref_filters = set_frame_filter_dictionary_ex(
          rsc->plane, rsc->cm, rsc->frame_filter_bank.filter->num_classes,
          frame_filter_dictionary, dict_stride,
          rsc->cm->translated_pcwiener_filters);
      rsc->frame_filter_dictionary_ready = 1;
    }
    rsc->frame_filter_bank.filter->num_ref_filters = rsc->num_ref_filters;

    // Initialize bank for first call.
    const int nopcw =
        disable_pcwiener_filters_in_framefilters(&rsc->cm->seq_params);
    const int base_qindex = rsc->cm->quant_params.base_qindex;
    fill_first_slot_of_bank_with_filter_match(
        rsc->plane, &rsc->wienerns_bank, rsc->frame_filter_bank.filter,
        rsc->frame_filter_bank.filter->match_indices, base_qindex,
        ALL_WIENERNS_CLASSES, frame_filter_dictionary, dict_stride, nopcw);
  }

  double best_cost = 0;
  int64_t best_bits = 0;
  RestorationType best_rtype = RESTORE_NONE;

  for (RestorationType r = 0; r < RESTORE_SWITCHABLE_TYPES; ++r) {
    if (rusi->bru_unit_skipped) {
      assert(r == 0);
      // only none case exists in RU skip
      break;
    }
    // Check for the condition that non-sep wiener search could not
    // find a solution or the solution was worse than RESTORE_NONE.
    // In either case the best_rtype will be set as RESTORE_NONE. These
    // should be skipped from the test below.
    if (r > RESTORE_NONE) {
      if (rusi->best_rtype[r - 1] == RESTORE_NONE) continue;
    }
    if (rsc->cm->features.lr_tools_disable_mask[rsc->plane] & (1 << r))
      continue;
    if (rsc->plane != AVM_PLANE_Y && r == RESTORE_PC_WIENER) continue;

    const int64_t sse = rusi->sse[r];
    int64_t bits = count_switchable_bits(r, rsc, rusi);
    double cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(rsc->rdmult, bits >> 4, sse,
                                                 rsc->cm->seq_params.bit_depth);
    if (r == 0 || cost < best_cost) {
      best_cost = cost;
      best_bits = bits;
      best_rtype = r;
    }
  }

  rusi->best_rtype[RESTORE_SWITCHABLE - 1] = best_rtype;
  rsc->sse += rusi->sse[best_rtype];
  rsc->bits += best_bits;

  if (best_rtype == RESTORE_PC_WIENER) {
    // No side-information for now.
  } else if (best_rtype == RESTORE_WIENER_NONSEP) {
    rsc->num_wiener_nonsep++;
    const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
        rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);
    int equal_ref_for_class[WIENERNS_MAX_CLASSES] = { 0 };
    for (int c_id = 0; c_id < rusi->wienerns_info.num_classes; ++c_id) {
      const int is_equal = check_wienerns_bank_eq(
          &rsc->wienerns_bank, &rusi->wienerns_info, nsfilter_params->ncoeffs,
          c_id, equal_ref_for_class);
      if (is_equal == -1) {
        av2_add_to_wienerns_bank(&rsc->wienerns_bank, &rusi->wienerns_info,
                                 c_id);
      }
    }
  }
  if (rsc->frame_filters_on) {
    for (int c_id = 0; c_id < rsc->num_filter_classes; ++c_id)
      assert(rsc->wienerns_bank.bank_size_for_class[c_id] <= 2);
  }
}

static void adjust_frame_rtype(RestorationInfo *rsi, int plane_ntiles,
                               RestSearchCtxt *rsc, const ToolCfg *tool_cfg) {
  (void)rsc;
  (void)tool_cfg;
  if (rsi->frame_restoration_type == RESTORE_NONE) return;
  int tool_count[RESTORE_SWITCHABLE_TYPES] = { 0 };
  for (int u = 0; u < plane_ntiles; ++u) {
    RestorationType rt = rsi->unit_info[u].restoration_type;
    tool_count[rt]++;
  }
  int ntools = 0;
  RestorationType rused = RESTORE_NONE;
  for (int j = 1; j < RESTORE_SWITCHABLE_TYPES; ++j) {
    if (tool_count[j] > 0) {
      ntools++;
      rused = j;
      assert((rsc->cm->features.lr_tools_disable_mask[rsc->plane] & (1 << j)) ==
             0);
    }
  }
  rsi->frame_restoration_type = ntools < 2 ? rused : RESTORE_SWITCHABLE;

  return;
}

static AVM_INLINE void copy_unit_info(RestorationType frame_rtype,
                                      const RestUnitSearchInfo *rusi,
                                      RestorationUnitInfo *rui,
                                      RestSearchCtxt *rsc) {
  const ModeCosts *mode_costs = &rsc->x->mode_costs;
  assert(frame_rtype > 0);
  rui->restoration_type = frame_rtype == RESTORE_NONE
                              ? RESTORE_NONE
                              : rusi->best_rtype[frame_rtype - 1];
  if (rusi->bru_unit_skipped) {
    rui->restoration_type = RESTORE_NONE;
    return;
  }
  if (rui->restoration_type == RESTORE_PC_WIENER) {
    // No side-information for now.
  } else if (rui->restoration_type == RESTORE_WIENER_NONSEP) {
    rui->wienerns_info = rusi->wienerns_info;
    const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
        rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);
    int equal_ref_for_class[WIENERNS_MAX_CLASSES] = { 0 };
    count_wienerns_bits_set(rsc->plane, mode_costs, &rui->wienerns_info,
                            &rsc->wienerns_bank, nsfilter_params,
                            ALL_WIENERNS_CLASSES);
    for (int c_id = 0; c_id < rui->wienerns_info.num_classes; ++c_id) {
      const int is_equal = check_wienerns_bank_eq(
          &rsc->wienerns_bank, &rui->wienerns_info, nsfilter_params->ncoeffs,
          c_id, equal_ref_for_class);
      if (is_equal == -1) {
        av2_add_to_wienerns_bank(&rsc->wienerns_bank, &rui->wienerns_info,
                                 c_id);
      }
    }
  }
}

static AVM_INLINE void bru_set_sru_skip(RestSearchCtxt *rsc, int rrow0,
                                        int rrow1, int rcol0, int rcol1) {
  const RestorationInfo *rsi = rsc_const_rsi(rsc);
  const int ru_size = rsi->restoration_unit_size;
  const int is_uv = rsc->plane > 0;
  const int ss_x = is_uv && rsc->cm->seq_params.subsampling_x;
  const int ss_y = is_uv && rsc->cm->seq_params.subsampling_y;
  const int rstride = rsi->horz_units_per_frame;
  for (int rrow = rrow0; rrow < rrow1; ++rrow) {
    for (int rcol = rcol0; rcol < rcol1; ++rcol) {
      const int runit_idx = rcol + rrow * rstride;
      RestUnitSearchInfo *rusi = &rsc->rusi[runit_idx];
      if (rsc->cm->bru.enabled) {
        AV2PixelRect ru_sb_rect = av2_get_rutile_rect_ex(
            rsc->cm, rsc->plane, rsi, rrow, rrow + 1, rcol, rcol + 1, ru_size,
            ru_size);
        ru_sb_rect.top <<= (is_uv && ss_y);
        ru_sb_rect.bottom <<= (is_uv && ss_y);
        ru_sb_rect.left <<= (is_uv && ss_x);
        ru_sb_rect.right <<= (is_uv && ss_x);
        // very similar to bru_is_fu_skipped_mbmi(), but this one uses rect
        if (is_ru_bru_skip(rsc->cm, &ru_sb_rect)) {
          rusi->bru_unit_skipped = 1;
        } else {
          rusi->bru_unit_skipped = 0;
        }
      } else {
        rusi->bru_unit_skipped = 0;
      }
    }
  }
}

// Calls visitor function fun() for every RU in one RU-tile, in the order in
// which they are signaled in the bit-stream. Sets the BRU skip flag of each RU
// first when set_skip is 1.
static void visit_rutile_ex(RestSearchCtxt *rsc, int tile_row, int tile_col,
                            int *processed, rest_unit_visitor_t fun,
                            int set_skip, void *visitor_priv) {
  const int is_uv = rsc->plane > 0;
  const int ss_y = is_uv && rsc->cm->seq_params.subsampling_y;
  const RestorationInfo *rsi = rsc_const_rsi(rsc);
  const int ru_size = rsi->restoration_unit_size;
  TileInfo tile_info;
  av2_tile_set_row(&tile_info, rsc->cm, tile_row);
  av2_tile_set_col(&tile_info, rsc->cm, tile_col);
  assert(tile_info.mi_row_start < tile_info.mi_row_end);
  assert(tile_info.mi_col_start < tile_info.mi_col_end);
  AV2PixelRect indep_tile_rect;
  indep_tile_rect = av2_get_tile_rect(&tile_info, rsc->cm, is_uv);

  for (int mi_row = tile_info.mi_row_start; mi_row < tile_info.mi_row_end;
       mi_row += rsc->cm->mib_size) {
    for (int mi_col = tile_info.mi_col_start; mi_col < tile_info.mi_col_end;
         mi_col += rsc->cm->mib_size) {
      int rrow0, rrow1, rcol0, rcol1;
      if (av2_loop_restoration_corners_in_sb_ex(rsc->cm, rsc->plane, rsi,
                                                mi_row, mi_col,
                                                rsc->cm->sb_size, &rcol0,
                                                &rcol1, &rrow0, &rrow1)) {
        if (set_skip && rsc->cm->bru.enabled) {
          bru_set_sru_skip(rsc, rrow0, rrow1, rcol0, rcol1);
        }
        // RU domain rectangle for the coded SB
        AV2PixelRect ru_sb_rect = av2_get_rutile_rect_ex(
            rsc->cm, rsc->plane, rsi, rrow0, rrow1, rcol0, rcol1, ru_size,
            ru_size);
        const int unit_idx0 = rrow0 * rsi->horz_units_per_frame + rcol0;
        av2_foreach_rest_unit_in_sb(
            &indep_tile_rect, &ru_sb_rect, unit_idx0, rcol1 - rcol0,
            rrow1 - rrow0, rsi->horz_units_per_frame, ru_size, ss_y,
            rsc->plane, fun, visitor_priv ? visitor_priv : rsc, NULL,
            processed);
      }
    }
  }
}

static void visit_rutile(RestSearchCtxt *rsc, int tile_row, int tile_col,
                         int *processed, rest_unit_visitor_t fun,
                         int set_skip) {
  visit_rutile_ex(rsc, tile_row, tile_col, processed, fun, set_skip, NULL);
}

// Calls visitor function fun() for one specific RU in frame
// Note that RU-tiles are different from coded tiles since the RU sizes can be
// different from Sb sizes and also because there could be super-resolution.
// A RU-tile is a rectangle in the upsampled domain that includes all RUs
// that are signaled for the SBs in a given tile in the coded domain.
// This function processes the vistor function fun() for all RUs within
// the Ru-tile in the order in which they are signaled in the bit-stream.
static void process_one_rutile(RestSearchCtxt *rsc, int tile_row, int tile_col,
                               int *processed, rest_unit_visitor_t fun) {
  reset_rsc(rsc);
  rsc_on_tile(rsc, *processed, tile_row, tile_col);
  visit_rutile(rsc, tile_row, tile_col, processed, fun, 1);
}

// Calls visitor function fun() for all RUs in frame in RUtile-by-RUtile order
static void process_by_rutile(RestSearchCtxt *rsc, rest_unit_visitor_t fun) {
  int processed = 0;
  for (int tile_row = 0; tile_row < rsc->cm->tiles.rows; tile_row++) {
    for (int tile_col = 0; tile_col < rsc->cm->tiles.cols; tile_col++) {
      process_one_rutile(rsc, tile_row, tile_col, &processed, fun);
    }
  }
}

// Private state of one worker in the per-tile RD search. Holds the buffers
// that the RD visitors write while they search one RU-tile.
typedef struct RdTileWorker {
  RestSearchCtxt rsc;
  Vector unit_stack;
  Vector unit_indices;
  double *wienerns_tmpbuf;
  uint16_t *stripe_buf;  // Owned by LrSearchBufs.worker_stripe_bufs.
} RdTileWorker;

// Result of the RD search on one RU-tile.
typedef struct RdTileResult {
  int ru_start;  // Sequential index of the first RU of the RU-tile.
  int64_t bits;
  int64_t sse;
  int num_wiener_nonsep;
} RdTileResult;

// Scratch buffers of the LR search threads, kept in cpi from frame to frame.
typedef struct LrSearchBufs {
  WienernsStatsScratch *stats_scratch;
  int num_stats_scratch;
  uint16_t *worker_stripe_bufs;  // LR_STRIPE_BUF_STRIDE apart.
  int num_worker_stripe_bufs;
  RdTileWorker *tile_workers;
  int num_tile_workers;
  RdTileResult *tile_results;
  int num_tile_results;
  // Set when the last get_lr_search_bufs() call made all its buffers.
  int complete;
} LrSearchBufs;

typedef struct {
  const RestSearchCtxt *rsc;
  rest_unit_visitor_t fun;
  int num_tiles;
  int next_tile;
  const int *tile_order;
  // Dedicated snapshot of the logical last RU-tile's state, saved by whichever
  // worker processes it so that worker can keep claiming other tiles.
  RdTileWorker final_state;
} RdTileJobs;

typedef struct {
  RestSearchCtxt *rsc;
  int64_t work;
} TileRosterCtx;

static void tile_roster_visitor(const RestorationTileLimits *limits,
                                const AV2PixelRect *tile_rect,
                                int rest_unit_idx, int rest_unit_idx_seq,
                                void *priv, RestorationLineBuffers *rlbs) {
  (void)tile_rect;
  (void)rest_unit_idx_seq;
  (void)rlbs;
  TileRosterCtx *ctx = (TileRosterCtx *)priv;
  RestSearchCtxt *rsc = ctx->rsc;
  if (rsc->rusi[rest_unit_idx].bru_unit_skipped) return;
  const int h_start = AVMMAX(limits->h_start, 0);
  const int h_end = AVMMIN(limits->h_end, rsc->plane_width);
  const int v_start = AVMMAX(limits->v_start, 0);
  const int v_end = AVMMIN(limits->v_end, rsc->plane_height);
  if (h_end > h_start && v_end > v_start) {
    ctx->work += (int64_t)(h_end - h_start) * (v_end - v_start);
  }
}

// Builds (or reuses) the per-RU-tile sequential offsets and active work areas
// for the current plane geometry.
static void ensure_tile_roster(RestSearchCtxt *rsc) {
  AV2_COMMON *const cm = (AV2_COMMON *)rsc->cm;
  const RestorationInfo *rsi = rsc_const_rsi(rsc);
  const int num_tiles = cm->tiles.rows * cm->tiles.cols;
  const int unit_size = rsi->restoration_unit_size;
  if (rsc->tile_roster_cap < num_tiles) {
    int *starts;
    int64_t *work;
    int *order;
    CHECK_MEM_ERROR(cm, starts,
                    avm_malloc((size_t)num_tiles * sizeof(*starts)));
    CHECK_MEM_ERROR(cm, work,
                    avm_malloc((size_t)num_tiles * sizeof(*work)));
    CHECK_MEM_ERROR(cm, order,
                    avm_malloc((size_t)num_tiles * sizeof(*order)));
    avm_free(rsc->tile_roster_start);
    avm_free(rsc->tile_roster_work);
    avm_free(rsc->tile_order);
    rsc->tile_roster_start = starts;
    rsc->tile_roster_work = work;
    rsc->tile_order = order;
    rsc->tile_roster_cap = num_tiles;
    rsc->tile_roster_valid = 0;
  }
  if (rsc->tile_roster_valid && rsc->tile_roster_plane == rsc->plane &&
      rsc->tile_roster_unit_size == unit_size &&
      rsc->tile_roster_tiles == num_tiles) {
    return;
  }
  int processed = 0;
  const int tile_cols = cm->tiles.cols;
  for (int tile = 0; tile < num_tiles; ++tile) {
    const int tile_row = tile / tile_cols;
    const int tile_col = tile % tile_cols;
    rsc->tile_roster_start[tile] = processed;
    TileRosterCtx ctx = { rsc, 0 };
    visit_rutile_ex(rsc, tile_row, tile_col, &processed, tile_roster_visitor,
                    1, &ctx);
    rsc->tile_roster_work[tile] = ctx.work;
  }
  rsc->tile_roster_plane = rsc->plane;
  rsc->tile_roster_unit_size = unit_size;
  rsc->tile_roster_tiles = num_tiles;
  rsc->tile_roster_valid = 1;
}

static int64_t tile_work_for_visitor(const RestSearchCtxt *rsc,
                                     rest_unit_visitor_t fun, int64_t area) {
  if (area <= 0) return 0;
  int64_t mult = 1;
  if (fun == search_norestore_visitor) {
    mult = 1;
  } else if (fun == search_pc_wiener_visitor) {
    mult = 9;
  } else if (fun == search_wienerns_visitor) {
    mult = 6;
  } else if (fun == search_switchable_visitor) {
    mult = 8;
  }
  if (rsc->frame_filters_on) mult += 2;
  return area * mult;
}

typedef struct {
  int tile;
  int64_t work;
} TileOrderEntry;

static int tile_order_cmp(const void *pa, const void *pb) {
  const TileOrderEntry *a = (const TileOrderEntry *)pa;
  const TileOrderEntry *b = (const TileOrderEntry *)pb;
  if (a->work != b->work) return a->work < b->work ? 1 : -1;
  if (a->tile != b->tile) return a->tile < b->tile ? -1 : 1;
  return 0;
}

// Searches whole RU-tiles until none are left, each from a copy of the main
// context. Heavy tiles are claimed first via a lock-free ticket counter.
static int rd_tile_worker(void *arg1, void *arg2) {
  RdTileJobs *jobs = (RdTileJobs *)arg1;
  RdTileWorker *tw = (RdTileWorker *)arg2;
  const RestSearchCtxt *rsc = jobs->rsc;
  RestSearchCtxt *trsc = &tw->rsc;
  const int tile_cols = rsc->cm->tiles.cols;
  while (1) {
    const int ticket =
        __atomic_fetch_add(&jobs->next_tile, 1, __ATOMIC_RELAXED);
    if (ticket >= jobs->num_tiles) break;
    const int tile = jobs->tile_order[ticket];

    *trsc = *rsc;
    trsc->unit_stack = &tw->unit_stack;
    trsc->unit_indices = &tw->unit_indices;
    trsc->wienerns_tmpbuf = tw->wienerns_tmpbuf;
    trsc->stripe_buf = tw->stripe_buf;
    trsc->num_wiener_nonsep = 0;
    trsc->tile_roster_valid = 0;
    trsc->tile_roster_start = NULL;
    trsc->tile_roster_work = NULL;
    trsc->tile_roster_cap = 0;
    trsc->tile_order = NULL;
    trsc->tile_order_cap = 0;

    RdTileResult *res = &rsc->tile_results[tile];
    int processed = res->ru_start;
    process_one_rutile(trsc, tile / tile_cols, tile % tile_cols, &processed,
                       jobs->fun);
    res->bits = trsc->bits;
    res->sse = trsc->sse;
    res->num_wiener_nonsep = trsc->num_wiener_nonsep;
    if (tile == jobs->num_tiles - 1) {
      RdTileWorker *fs = &jobs->final_state;
      fs->rsc = *trsc;
      const size_t stack_bytes =
          tw->unit_stack.size * tw->unit_stack.element_size;
      const size_t idx_bytes =
          tw->unit_indices.size * tw->unit_indices.element_size;
      if (avm_vector_resize(&fs->unit_stack, tw->unit_stack.size) !=
          VECTOR_SUCCESS) {
        assert(0 && "Failed to snapshot restoration unit stack");
      }
      if (stack_bytes > 0) {
        memcpy(fs->unit_stack.data, tw->unit_stack.data, stack_bytes);
      }
      if (avm_vector_resize(&fs->unit_indices, tw->unit_indices.size) !=
          VECTOR_SUCCESS) {
        assert(0 && "Failed to snapshot restoration unit indices");
      }
      if (idx_bytes > 0) {
        memcpy(fs->unit_indices.data, tw->unit_indices.data, idx_bytes);
      }
      fs->rsc.unit_stack = &fs->unit_stack;
      fs->rsc.unit_indices = &fs->unit_indices;
    }
  }
  return 1;
}

// Runs the RD search of all RU-tiles on several threads, with the same result
// as the serial loop in process_rd_by_rutile().
static void process_rd_by_rutile_mt(RestSearchCtxt *rsc,
                                    rest_unit_visitor_t fun,
                                    int64_t *total_bits, int64_t *total_sse) {
  AV2_COMMON *const cm = (AV2_COMMON *)rsc->cm;
  const int tile_cols = cm->tiles.cols;
  ensure_tile_roster(rsc);
  const int num_tiles = cm->tiles.rows * tile_cols;
  TileOrderEntry *entries =
      (TileOrderEntry *)avm_malloc((size_t)num_tiles * sizeof(*entries));
  if (entries == NULL) {
    cm->error.error_code = AVM_CODEC_MEM_ERROR;
    return;
  }
  for (int tile = 0; tile < num_tiles; ++tile) {
    entries[tile].tile = tile;
    entries[tile].work = tile_work_for_visitor(
        rsc, fun, rsc->tile_roster_work[tile]);
    rsc->tile_results[tile].ru_start = rsc->tile_roster_start[tile];
  }
  if (num_tiles > 1) {
    qsort(entries, num_tiles, sizeof(*entries), tile_order_cmp);
  }
  for (int i = 0; i < num_tiles; ++i) rsc->tile_order[i] = entries[i].tile;
  avm_free(entries);

  RdTileJobs jobs;
  jobs.rsc = rsc;
  jobs.fun = fun;
  jobs.num_tiles = num_tiles;
  jobs.next_tile = 0;
  jobs.tile_order = rsc->tile_order;
  memset(&jobs.final_state, 0, sizeof(jobs.final_state));
  if (avm_vector_setup(&jobs.final_state.unit_stack, 1,
                       sizeof(struct RstUnitSnapshot)) != VECTOR_SUCCESS ||
      avm_vector_setup(&jobs.final_state.unit_indices, 1, sizeof(int)) !=
          VECTOR_SUCCESS) {
    jobs.final_state.unit_stack.data = NULL;
    jobs.final_state.unit_indices.data = NULL;
    cm->error.error_code = AVM_CODEC_MEM_ERROR;
    return;
  }

  const int num_workers = AVMMIN(rsc->num_tile_workers, num_tiles);
  lr_run_workers(rsc, num_workers, rd_tile_worker, &jobs, rsc->tile_workers,
                 sizeof(*rsc->tile_workers));

  int num_wiener_nonsep = rsc->num_wiener_nonsep;
  for (int tile = 0; tile < num_tiles; tile++) {
    const RdTileResult *res = &rsc->tile_results[tile];
    *total_bits += res->bits;
    *total_sse += res->sse;
    num_wiener_nonsep += res->num_wiener_nonsep;
  }

  // Take over the state of the last RU-tile, but keep this context's buffers.
  RdTileWorker *tw = &jobs.final_state;
  avm_vector_swap(rsc->unit_stack, &tw->unit_stack);
  avm_vector_swap(rsc->unit_indices, &tw->unit_indices);
  Vector *unit_stack = rsc->unit_stack;
  Vector *unit_indices = rsc->unit_indices;
  double *wienerns_tmpbuf = rsc->wienerns_tmpbuf;
  uint16_t *stripe_buf = rsc->stripe_buf;
  *rsc = tw->rsc;
  rsc->unit_stack = unit_stack;
  rsc->unit_indices = unit_indices;
  rsc->wienerns_tmpbuf = wienerns_tmpbuf;
  rsc->stripe_buf = stripe_buf;
  rsc->num_wiener_nonsep = num_wiener_nonsep;
  avm_vector_destroy(&tw->unit_stack);
  avm_vector_destroy(&tw->unit_indices);
}

// Calls visitor function fun() for all RUs in frame in RUtile-by-RUtile order,
// aggregates the bits and sse returned in rsc for each RUtile, and returns
// the overall RD cost for the frame over all RUs in all RUtiles.
static double process_rd_by_rutile(RestSearchCtxt *rsc,
                                   rest_unit_visitor_t fun) {
  int64_t total_bits = 0;
  int64_t total_sse = 0;
  // Freeze the frame filter dictionary once before any tile worker starts so
  // the parallel switchable pass only reads it.
  if (fun == search_switchable_visitor && rsc->frame_filters_on &&
      !rsc->adjust_switchable_for_frame_filters &&
      !rsc->frame_filter_dictionary_ready) {
    rsc->num_ref_filters = set_frame_filter_dictionary_ex(
        rsc->plane, rsc->cm, rsc->frame_filter_bank.filter->num_classes,
        rsc->frame_filter_dictionary, rsc->frame_filter_dictionary_stride,
        rsc->cm->translated_pcwiener_filters);
    rsc->frame_filter_bank.filter->num_ref_filters = rsc->num_ref_filters;
    rsc->frame_filter_dictionary_ready = 1;
  }
  if (rsc->num_tile_workers > 1) {
    process_rd_by_rutile_mt(rsc, fun, &total_bits, &total_sse);
  } else {
    int processed = 0;
    for (int tile_row = 0; tile_row < rsc->cm->tiles.rows; tile_row++) {
      for (int tile_col = 0; tile_col < rsc->cm->tiles.cols; tile_col++) {
        process_one_rutile(rsc, tile_row, tile_col, &processed, fun);
        total_bits += rsc->bits;
        total_sse += rsc->sse;
      }
    }
  }
  return RDCOST_DBL_WITH_NATIVE_BD_DIST(rsc->rdmult, total_bits >> 4,
                                        total_sse,
                                        rsc->cm->seq_params.bit_depth);
}

// ---------------------------------------------------------------------------
// Loop-filter mode threading (AV2_LFMT).
//
// Two per-RU passes are parallelised:
//  * WienerNS statistics gathering (gather_stats_wienerns): a pure per-RU sum
//    written to the RU's own stats slot.
//  * Frame-filter cost evaluation over all RUs (update_cost_and_weights):
//    each RU is filtered independently and writes its own cost/weight slot.
// Both are large enough per unit (a full RU filter application) to amortise a
// single worker rendezvous per pass. The WienerNS filter-search pass is *not*
// handled here: it merges filters with previously searched RUs through
// rsc->wienerns_bank / unit_stack and stays serial, as does the PC-Wiener
// search pass (its classification buffer has 4x4-block boundary overlap
// between neighbouring RUs, so it must preserve RU order).
// The loop restoration filter temporarily overwrites rows above/below the
// stripe it filters in its input buffer, so parallel filter passes run on
// per-worker private copies of the reconstructed plane.
// ---------------------------------------------------------------------------

// On macOS, threads created by pthread_create() inherit a lower scheduling QoS
// than the main thread and are steered onto the efficiency cores. Raise the
// worker QoS so the auxiliary workers use the performance cores too.
static AVM_INLINE void lfmt_boost_worker_qos(void) {
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

static void lfmt_collect_visitor(const RestorationTileLimits *limits,
                                 const AV2PixelRect *tile_rect,
                                 int rest_unit_idx, int rest_unit_idx_seq,
                                 void *priv, RestorationLineBuffers *rlbs) {
  (void)rlbs;
  RestSearchCtxt *rsc = (RestSearchCtxt *)priv;
  assert(rsc->lfmt_num_units < rsc->lfmt_units_cap);
  LfmtUnit *unit = &rsc->lfmt_units[rsc->lfmt_num_units++];
  unit->limits = *limits;
  unit->tile_rect = *tile_rect;
  unit->rest_unit_idx = rest_unit_idx;
  unit->seq = rest_unit_idx_seq;
  unit->tile_stripe0 = rsc->tile_stripe0;
  unit->ru_idx_base = rsc->ru_idx_base;
  if (rsc->rusi[rest_unit_idx].bru_unit_skipped) {
    unit->work_weight = 0;
  } else {
    const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
        rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);
    const int h_start = AVMMAX(limits->h_start, 0);
    const int h_end = AVMMIN(limits->h_end, rsc->plane_width);
    const int v_start = AVMMAX(limits->v_start, 0);
    const int v_end = AVMMIN(limits->v_end, rsc->plane_height);
    int64_t weight = 0;
    if (h_end > h_start && v_end > v_start) {
      weight = (int64_t)(h_end - h_start) * (v_end - v_start) *
               nsfilter_params->ncoeffs;
    }
    unit->work_weight = weight;
  }
}

// Orders gather units by descending estimated work, keeping the original
// raster order for ties so each worker still walks the plane sequentially.
static int lfmt_unit_work_cmp(const void *a, const void *b) {
  const LfmtUnit *ua = (const LfmtUnit *)a;
  const LfmtUnit *ub = (const LfmtUnit *)b;
  if (ua->work_weight != ub->work_weight)
    return ua->work_weight < ub->work_weight ? 1 : -1;
  if (ua->seq != ub->seq) return ua->seq < ub->seq ? -1 : 1;
  return 0;
}

static int lfmt_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  lfmt_boost_worker_qos();
  LfmtWorkerCtx *wctx = (LfmtWorkerCtx *)arg1;
  LfmtJob *job = wctx->job;
  const int idx = wctx->worker_idx;
  RestSearchCtxt *scratch = lfmt_scratch_slot(job, idx);
  assert(job->kind == LFMT_KIND_GATHER_STATS);

  // Shallow copy of the shared read-only fields once; only the mutable state
  // (tile dependent fields) changes per unit. The large bank/filter state is
  // not used by the gather pass and stays in the shared context.
  lfmt_copy_scratch_shared(scratch, job->base);
  scratch->rlbs = job->rlbs[idx];
  if (job->base->lfmt_stripe_bufs != NULL)
    scratch->stripe_buf = job->base->lfmt_stripe_bufs[idx];
  scratch->wienerns_bank.filter[0].num_classes =
      job->base->wienerns_bank.filter[0].num_classes;

  const int num_spans = job->num_gather_spans;
  for (;;) {
    const int ticket =
        __atomic_fetch_add(&job->next_unit, 1, __ATOMIC_RELAXED);
    if (ticket >= num_spans) break;
    const int begin = job->gather_spans[ticket][0];
    const int end = job->gather_spans[ticket][1];
    for (int i = begin; i < end; ++i) {
      const LfmtUnit *unit = &job->units[i];
      scratch->tile_rect = unit->tile_rect;
      scratch->tile_stripe0 = unit->tile_stripe0;
      scratch->ru_idx_base = unit->ru_idx_base;
      RstUnitStats *stats =
          (RstUnitStats *)job->base->wienerns_stats->data + unit->seq;
      gather_stats_wienerns_unit(scratch, &unit->limits, unit->rest_unit_idx,
                                 unit->seq, stats);
    }
  }
  return 1;
}

// Enumerates every RU of the current plane in bitstream order and records the
// information needed to process it independently. Returns the unit count.
static int lfmt_collect_units_ex(RestSearchCtxt *rsc, int sort_by_work) {
  AV2_COMMON *const cm = (AV2_COMMON *)rsc->cm;
  const int needed = rest_tiles_in_rsi(rsc_const_rsi(rsc));
  if (needed > rsc->lfmt_units_cap) {
    LfmtUnit *units;
    CHECK_MEM_ERROR(cm, units, avm_malloc(needed * sizeof(*units)));
    avm_free(rsc->lfmt_units);
    rsc->lfmt_units = units;
    rsc->lfmt_units_cap = needed;
  }
  rsc->lfmt_num_units = 0;
  process_by_rutile(rsc, lfmt_collect_visitor);
  assert(rsc->lfmt_num_units == needed);
  if (sort_by_work && rsc->lfmt_num_units > 1) {
    qsort(rsc->lfmt_units, rsc->lfmt_num_units, sizeof(*rsc->lfmt_units),
          lfmt_unit_work_cmp);
  }
  return rsc->lfmt_num_units;
}

static int lfmt_collect_units(RestSearchCtxt *rsc) {
  return lfmt_collect_units_ex(rsc, 1);
}

// RESTORE_NONE baseline pass: every unit's SSE is a pure read of the source
// and reconstructed frame, written to the unit's own rusi slot. Workers claim
// whole-plane batches; the caller then replays tile totals and end state in
// the same order as process_rd_by_rutile().
static int lfmt_none_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  lfmt_boost_worker_qos();
  LfmtWorkerCtx *wctx = (LfmtWorkerCtx *)arg1;
  LfmtJob *job = wctx->job;
  RestSearchCtxt *rsc = job->base;
  assert(job->kind == LFMT_KIND_NONE_BASELINE);
  const int num_units = job->num_units;
  const int active = job->nthreads;
  for (;;) {
    const int pos = __atomic_load_n(&job->next_unit, __ATOMIC_RELAXED);
    if (pos >= num_units) break;
    const int remaining = num_units - pos;
    const int batch =
        remaining > 2 * active ? (remaining + 2 * active - 1) / (2 * active) : 1;
    const int begin =
        __atomic_fetch_add(&job->next_unit, batch, __ATOMIC_RELAXED);
    if (begin >= num_units) break;
    const int end = AVMMIN(begin + batch, num_units);
    for (int i = begin; i < end; ++i) {
      const LfmtUnit *unit = &job->units[i];
      RestUnitSearchInfo *rusi = &rsc->rusi[unit->rest_unit_idx];
      if (rusi->bru_unit_skipped) {
        rusi->sse[RESTORE_NONE] = 0;
        continue;
      }
      rusi->sse[RESTORE_NONE] = sse_restoration_unit(
          &unit->limits, rsc->src, &rsc->cm->cur_frame->buf, rsc->plane);
    }
  }
  return 1;
}

static double process_rd_norestore_mt(RestSearchCtxt *rsc) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  lfmt_collect_units_ex(rsc, 0);
  const int num_units = rsc->lfmt_num_units;
  if (num_units < 2 || rsc->lfmt_nthreads < 2)
    return process_rd_by_rutile(rsc, search_norestore_visitor);
  const int active = AVMMIN(rsc->lfmt_nthreads, num_units);
  assert(active >= 1 && active <= MAX_NUM_THREADS);

  LfmtJob job;
  memset(&job, 0, sizeof(job));
  job.units = rsc->lfmt_units;
  job.num_units = num_units;
  job.nthreads = active;
  job.kind = LFMT_KIND_NONE_BASELINE;
  job.base = rsc;
  job.next_unit = 0;

  LfmtWorkerCtx wctx[MAX_NUM_THREADS];
  for (int i = 0; i < active; ++i) {
    wctx[i].job = &job;
    wctx[i].worker_idx = i;
  }
  for (int i = 1; i < active; ++i) {
    AVxWorker *const worker = &rsc->lfmt_workers[i - 1];
    worker->hook = lfmt_none_worker_hook;
    worker->data1 = &wctx[i];
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  lfmt_none_worker_hook(&wctx[0], NULL);
  for (int i = 1; i < active; ++i) {
    AVxWorker *const worker = &rsc->lfmt_workers[i - 1];
    if (!winterface->sync(worker)) {
      assert(0 && "AV2_LFMT worker failed");
    }
  }

  // Replay the serial tile walk: reset/bank state per tile, add each unit's
  // precomputed SSE in order, and accumulate the tile totals.
  int64_t total_bits = 0;
  int64_t total_sse = 0;
  int unit_pos = 0;
  int processed = 0;
  for (int tile_row = 0; tile_row < rsc->cm->tiles.rows; ++tile_row) {
    for (int tile_col = 0; tile_col < rsc->cm->tiles.cols; ++tile_col) {
      reset_rsc(rsc);
      rsc_on_tile(rsc, processed, tile_row, tile_col);
      const AV2PixelRect tile_rect = rsc->tile_rect;
      int tile_units = 0;
      while (unit_pos < num_units) {
        const LfmtUnit *unit = &job.units[unit_pos];
        if (unit->tile_rect.top != tile_rect.top ||
            unit->tile_rect.left != tile_rect.left ||
            unit->tile_rect.bottom != tile_rect.bottom ||
            unit->tile_rect.right != tile_rect.right)
          break;
        rsc->sse += rsc->rusi[unit->rest_unit_idx].sse[RESTORE_NONE];
        ++unit_pos;
        ++tile_units;
      }
      processed += tile_units;
      total_bits += rsc->bits;
      total_sse += rsc->sse;
    }
  }
  assert(unit_pos == num_units);
  return RDCOST_DBL_WITH_NATIVE_BD_DIST(rsc->rdmult, total_bits >> 4,
                                        total_sse,
                                        rsc->cm->seq_params.bit_depth);
}

// Parallel PC-Wiener pass: every unit owns its own classification cells and
// writes its own rusi slots and disjoint destination pixels. Bits and SSE are
// reduced separately in traversal order by the caller.
static int lfmt_pcwiener_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  lfmt_boost_worker_qos();
  LfmtWorkerCtx *wctx = (LfmtWorkerCtx *)arg1;
  LfmtJob *job = wctx->job;
  const int idx = wctx->worker_idx;
  RestSearchCtxt *scratch = lfmt_scratch_slot(job, idx);
  assert(job->kind == LFMT_KIND_PCWIENER);

  lfmt_copy_scratch_shared(scratch, job->base);
  scratch->rlbs = job->rlbs[idx];
  if (job->base->lfmt_stripe_bufs != NULL)
    scratch->stripe_buf = job->base->lfmt_stripe_bufs[idx];
  LfmtUnitCost *results = job->base->lfmt_pass_results;

  const int num_units = job->num_units;
  for (;;) {
    const int i = __atomic_fetch_add(&job->next_unit, 1, __ATOMIC_RELAXED);
    if (i >= num_units) break;
    const LfmtUnit *unit = &job->units[i];
    scratch->tile_rect = unit->tile_rect;
    scratch->tile_stripe0 = unit->tile_stripe0;
    scratch->ru_idx_base = unit->ru_idx_base;
    int64_t bits = 0;
    int64_t sse = 0;
    search_pc_wiener_unit(scratch, &unit->limits, unit->rest_unit_idx, &bits,
                          &sse);
    LfmtUnitCost *res = &results[unit->seq];
    res->bits = bits;
    res->sse = sse;
  }
  return 1;
}

static double process_rd_pcwiener_mt(RestSearchCtxt *rsc) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  lfmt_collect_units_ex(rsc, 0);
  const int num_units = rsc->lfmt_num_units;
  if (num_units < 2 || rsc->lfmt_nthreads < 2)
    return process_rd_by_rutile(rsc, search_pc_wiener_visitor);

  AV2_COMMON *const cm = (AV2_COMMON *)rsc->cm;
  if (num_units > rsc->lfmt_pass_results_cap) {
    LfmtUnitCost *res;
    CHECK_MEM_ERROR(cm, res,
                    avm_malloc((size_t)num_units * sizeof(*res)));
    avm_free(rsc->lfmt_pass_results);
    rsc->lfmt_pass_results = res;
    rsc->lfmt_pass_results_cap = num_units;
  }
  memset(rsc->lfmt_pass_results, 0,
         (size_t)num_units * sizeof(*rsc->lfmt_pass_results));

  const int active = AVMMIN(rsc->lfmt_nthreads, num_units);
  LfmtJob job;
  memset(&job, 0, sizeof(job));
  job.units = rsc->lfmt_units;
  job.num_units = num_units;
  job.nthreads = active;
  job.kind = LFMT_KIND_PCWIENER;
  job.base = rsc;
  job.scratch = rsc->lfmt_scratch;
  job.rlbs = rsc->lfmt_rlbs;
  job.next_unit = 0;

  LfmtWorkerCtx wctx[MAX_NUM_THREADS];
  for (int i = 0; i < active; ++i) {
    wctx[i].job = &job;
    wctx[i].worker_idx = i;
  }
  for (int i = 1; i < active; ++i) {
    AVxWorker *const worker = &rsc->lfmt_workers[i - 1];
    worker->hook = lfmt_pcwiener_worker_hook;
    worker->data1 = &wctx[i];
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  lfmt_pcwiener_worker_hook(&wctx[0], NULL);
  for (int i = 1; i < active; ++i) {
    AVxWorker *const worker = &rsc->lfmt_workers[i - 1];
    if (!winterface->sync(worker)) {
      assert(0 && "AV2_LFMT worker failed");
    }
  }

  int64_t total_bits = 0;
  int64_t total_sse = 0;
  int unit_pos = 0;
  int processed = 0;
  for (int tile_row = 0; tile_row < rsc->cm->tiles.rows; ++tile_row) {
    for (int tile_col = 0; tile_col < rsc->cm->tiles.cols; ++tile_col) {
      reset_rsc(rsc);
      rsc_on_tile(rsc, processed, tile_row, tile_col);
      const AV2PixelRect tile_rect = rsc->tile_rect;
      int tile_units = 0;
      while (unit_pos < num_units) {
        const LfmtUnit *unit = &job.units[unit_pos];
        if (unit->tile_rect.top != tile_rect.top ||
            unit->tile_rect.left != tile_rect.left ||
            unit->tile_rect.bottom != tile_rect.bottom ||
            unit->tile_rect.right != tile_rect.right)
          break;
        const LfmtUnitCost *res = &rsc->lfmt_pass_results[unit->seq];
        rsc->bits += res->bits;
        rsc->sse += res->sse;
        ++unit_pos;
        ++tile_units;
      }
      processed += tile_units;
      total_bits += rsc->bits;
      total_sse += rsc->sse;
    }
  }
  assert(unit_pos == num_units);
  return RDCOST_DBL_WITH_NATIVE_BD_DIST(rsc->rdmult, total_bits >> 4, total_sse,
                                        rsc->cm->seq_params.bit_depth);
}

// Solves the bank-independent WienerNS candidate filters for one RU. All
// subsets are solved into private storage; the ordered commit later prices
// them against the live bank and refines only the selected candidate.
static void prepare_wienerns_unit(RestSearchCtxt *rsc, const LfmtUnit *unit,
                                  LfmtWienernsPrepUnit *prep,
                                  const WienernsFilterParameters *params) {
  memset(prep, 0, sizeof(*prep));
  prep->nsubsets = params->nsubsets;
  assert(params->nsubsets <= LFMT_MAX_PREP_SUBSETS);
  if (rsc->rusi[unit->rest_unit_idx].bru_unit_skipped) {
    prep->bru_skipped = 1;
    return;
  }
  const RstUnitStats *stats =
      (const RstUnitStats *)rsc->wienerns_stats->data + unit->seq;
  const int num_classes = rsc->num_filter_classes;
  const int num_feat = params->ncoeffs;
  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int stride_b = WIENERNS_TAPS_MAX;
  const int tap_qstep = 1 << params->nsfilter_config.prec_bits;
  RestorationUnitInfo rui;
  initialize_rui_for_nonsep_search(rsc, &rui);
  set_rui_mbmi_index(rsc, &unit->limits, &rui);
  rui.restoration_type = RESTORE_WIENER_NONSEP;
  rui.wiener_class_id_restrict = -1;
  const int nsubsets = params->nsubsets;
  for (int s = nsubsets - 1; s >= 0; --s) {
    WienerNonsepInfo cand;
    memset(&cand, 0, sizeof(cand));
    cand.num_classes = num_classes;
    cand.num_ref_filters = rsc->num_ref_filters;
    int linsolve_successful = 0;
    for (int c_id = 0; c_id < num_classes; ++c_id) {
      int16_t *taps = nsfilter_taps(&cand, c_id);
      memset(taps, 0, (size_t)num_feat * sizeof(*taps));
      linsolve_successful = compute_wienerns_filter_select_master_basic(
          rsc, &cand, c_id, num_feat, s, stats->A + c_id * stride_A, num_feat,
          stats->b + c_id * stride_b, rsc->wienerns_tmpbuf, params, 0);
    }
    if (!linsolve_successful) continue;
    prep->cand[s] = cand;
    const double est = estimate_wienerns_distortion(
        stats->A, stats->b, stats->real_sse, &cand, num_classes, num_feat,
        tap_qstep);
    int64_t est_dist = (int64_t)(est + 0.5);
    if (est_dist < 0) est_dist = 0;
    prep->est_dist[s] = est_dist;
    prep->valid[s] = 1;
  }
}

static int lfmt_prepare_wienerns_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  lfmt_boost_worker_qos();
  LfmtWorkerCtx *wctx = (LfmtWorkerCtx *)arg1;
  LfmtJob *job = wctx->job;
  const int idx = wctx->worker_idx;
  RestSearchCtxt *scratch = lfmt_scratch_slot(job, idx);
  assert(job->kind == LFMT_KIND_PREPARE_WIENERNS);
  lfmt_copy_scratch_shared(scratch, job->base);
  scratch->rlbs = job->rlbs[idx];
  if (job->base->lfmt_stripe_bufs != NULL)
    scratch->stripe_buf = job->base->lfmt_stripe_bufs[idx];
  scratch->wienerns_tmpbuf =
      job->base->lfmt_solve_tmpbuf +
      (size_t)idx * job->base->lfmt_solve_tmpbuf_stride;
  const WienernsFilterParameters *params = get_wienerns_parameters(
      scratch->cm->quant_params.base_qindex, scratch->plane != AVM_PLANE_Y);
  const int num_units = job->num_units;
  for (;;) {
    const int i = __atomic_fetch_add(&job->next_unit, 1, __ATOMIC_RELAXED);
    if (i >= num_units) break;
    const LfmtUnit *unit = &job->units[i];
    scratch->tile_rect = unit->tile_rect;
    scratch->tile_stripe0 = unit->tile_stripe0;
    scratch->ru_idx_base = unit->ru_idx_base;
    prepare_wienerns_unit(scratch, unit, &job->prep_out[unit->seq], params);
  }
  return 1;
}

static double process_single_tile_wienerns_prepared(RestSearchCtxt *rsc) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  AV2_COMMON *const cm = (AV2_COMMON *)rsc->cm;
  lfmt_collect_units_ex(rsc, 0);
  const int num_units = rsc->lfmt_num_units;
  if (num_units < 1 || rsc->lfmt_nthreads < 2)
    return process_rd_by_rutile(rsc, search_wienerns_visitor);

  LfmtWienernsPrepUnit *prep =
      (LfmtWienernsPrepUnit *)avm_calloc((size_t)num_units, sizeof(*prep));
  if (prep == NULL) {
    return process_rd_by_rutile(rsc, search_wienerns_visitor);
  }
  const int active = AVMMIN(rsc->lfmt_nthreads, num_units);
  LfmtJob job;
  memset(&job, 0, sizeof(job));
  job.units = rsc->lfmt_units;
  job.num_units = num_units;
  job.nthreads = active;
  job.kind = LFMT_KIND_PREPARE_WIENERNS;
  job.base = rsc;
  job.scratch = rsc->lfmt_scratch;
  job.rlbs = rsc->lfmt_rlbs;
  job.prep_out = prep;
  job.next_unit = 0;

  LfmtWorkerCtx wctx[MAX_NUM_THREADS];
  for (int i = 0; i < active; ++i) {
    wctx[i].job = &job;
    wctx[i].worker_idx = i;
  }
  for (int i = 1; i < active; ++i) {
    AVxWorker *const worker = &rsc->lfmt_workers[i - 1];
    worker->hook = lfmt_prepare_wienerns_worker_hook;
    worker->data1 = &wctx[i];
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  lfmt_prepare_wienerns_worker_hook(&wctx[0], NULL);
  for (int i = 1; i < active; ++i) {
    AVxWorker *const worker = &rsc->lfmt_workers[i - 1];
    if (!winterface->sync(worker)) {
      assert(0 && "AV2_LFMT worker failed");
    }
  }

  for (int i = 0; i < num_units; ++i) {
    const LfmtUnit *unit = &rsc->lfmt_units[i];
    search_wienerns_unit(rsc, &unit->limits, &unit->tile_rect,
                         unit->rest_unit_idx, unit->seq,
                         &prep[unit->seq]);
  }
  const double cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, rsc->bits >> 4, rsc->sse, cm->seq_params.bit_depth);
  avm_free(prep);
  return cost;
}

// Copies rows [y_lo, y_hi) of the reconstructed plane into worker `idx`'s
// private plane. The row range is in image coordinates and may include the
// vertical frame border.
static void lfmt_copy_dgd_rows(RestSearchCtxt *rsc, int idx, int y_lo,
                               int y_hi) {
  const int margin = RESTORATION_BORDER_HORZ;
  const int stride = rsc->dgd_stride;
  const int width = rsc->plane_width;
  const size_t row_bytes = (size_t)(width + 2 * margin) * sizeof(uint16_t);
  uint16_t *dst = rsc->lfmt_dgd[idx];
  assert(dst != NULL);
  for (int y = y_lo; y < y_hi; ++y) {
    memcpy(dst + y * stride - margin, rsc->dgd_buffer + y * stride - margin,
           row_bytes);
  }
}

// Populates only the rows of worker `idx`'s private plane needed to filter
// the restoration units assigned to it: the unit row band plus the vertical
// stripe halo on both sides. Called by the owning worker before its first
// filter pass of this plane; extending or changing the band copies just the
// missing row spans, keeping disjoint resident intervals so out-of-order
// reassignment never copies the gap between bands. The restoration filters
// restore every halo row they overwrite in place, so populated rows stay valid
// across passes.
static AVM_INLINE LfmtDgdMeta *lfmt_dgd_meta_slot(const RestSearchCtxt *rsc,
                                                  int idx) {
  return (LfmtDgdMeta *)((uint8_t *)rsc->lfmt_dgd_meta +
                         (size_t)idx * LFMT_DGD_META_STRIDE);
}

static void lfmt_ensure_dgd_rows(RestSearchCtxt *rsc, int idx, int y_lo,
                                 int y_hi) {
  const int margin = RESTORATION_BORDER_HORZ;
  assert(rsc->lfmt_dgd[idx] != NULL);
  if (y_lo < -margin) y_lo = -margin;
  if (y_hi > rsc->plane_height + margin) y_hi = rsc->plane_height + margin;
  if (y_lo >= y_hi) return;
  LfmtDgdMeta *meta = lfmt_dgd_meta_slot(rsc, idx);
  int(*iv)[2] = meta->iv;
  int n = meta->niv;
  assert(n >= 0 && n <= LFMT_DGD_MAX_INTERVALS);
  int cur = y_lo;
  int k = 0;
  while (cur < y_hi) {
    while (k < n && iv[k][1] <= cur) ++k;
    if (k < n && iv[k][0] <= cur) {
      cur = iv[k][1];
      continue;
    }
    int seg_end = y_hi;
    if (k < n && iv[k][0] < seg_end) seg_end = iv[k][0];
    lfmt_copy_dgd_rows(rsc, idx, cur, seg_end);
    cur = seg_end;
  }
  // Merge [y_lo, y_hi) into the sorted non-overlapping interval list.
  int tmp[LFMT_DGD_MAX_INTERVALS + 1][2];
  int out_n = 0;
  int i = 0;
  while (i < n && iv[i][1] < y_lo) {
    tmp[out_n][0] = iv[i][0];
    tmp[out_n][1] = iv[i][1];
    ++out_n;
    ++i;
  }
  int new_lo = y_lo;
  int new_hi = y_hi;
  while (i < n && iv[i][0] <= new_hi) {
    if (iv[i][0] < new_lo) new_lo = iv[i][0];
    if (iv[i][1] > new_hi) new_hi = iv[i][1];
    ++i;
  }
  tmp[out_n][0] = new_lo;
  tmp[out_n][1] = new_hi;
  ++out_n;
  while (i < n) {
    tmp[out_n][0] = iv[i][0];
    tmp[out_n][1] = iv[i][1];
    ++out_n;
    ++i;
  }
  if (out_n > LFMT_DGD_MAX_INTERVALS) {
    // Overflow fallback: replace the interval list with the whole plane.
    const int full_lo = -margin;
    const int full_hi = rsc->plane_height + margin;
    lfmt_copy_dgd_rows(rsc, idx, full_lo, full_hi);
    meta->niv = 1;
    meta->iv[0][0] = full_lo;
    meta->iv[0][1] = full_hi;
    return;
  }
  memcpy(iv, tmp, (size_t)out_n * sizeof(*iv));
  meta->niv = out_n;
}

// Allocates per-worker copies of the current plane of the reconstructed frame
// for the active cost participants only. The pixel copy itself is deferred to
// each worker's first use. Capacity is kept across planes and reused whenever
// it is large enough; growth while the plane is unchanged reallocates and
// resets the stale intervals.
static void lfmt_prepare_dgd_copies(RestSearchCtxt *rsc, int active) {
  AV2_COMMON *const cm = (AV2_COMMON *)rsc->cm;
  assert(active >= 1 && active <= rsc->lfmt_nthreads);
  const int margin = RESTORATION_BORDER_HORZ;
  const int stride = rsc->dgd_stride;
  const int height = rsc->plane_height;
  const size_t alloc_size =
      (size_t)(height + 2 * margin) * stride * sizeof(uint16_t);

  if (alloc_size > rsc->lfmt_dgd_alloc_size) {
    for (int i = 0; i < rsc->lfmt_dgd_alloc_slots; ++i) {
      avm_free(rsc->lfmt_dgd_alloc[i]);
      rsc->lfmt_dgd_alloc[i] = NULL;
      rsc->lfmt_dgd[i] = NULL;
      lfmt_dgd_meta_slot(rsc, i)->niv = 0;
      rsc->lfmt_dgd_slot_plane[i] = -1;
    }
    rsc->lfmt_dgd_alloc_slots = 0;
    rsc->lfmt_dgd_alloc_size = alloc_size;
  }
  for (int i = rsc->lfmt_dgd_alloc_slots; i < active; ++i) {
    uint16_t *alloc = NULL;
    CHECK_MEM_ERROR(cm, alloc, avm_malloc(rsc->lfmt_dgd_alloc_size));
    rsc->lfmt_dgd_alloc[i] = alloc;
    rsc->lfmt_dgd[i] = NULL;
    lfmt_dgd_meta_slot(rsc, i)->niv = 0;
    rsc->lfmt_dgd_slot_plane[i] = -1;
    rsc->lfmt_dgd_alloc_slots = i + 1;
  }
  for (int i = 0; i < active; ++i) {
    if (rsc->lfmt_dgd_slot_plane[i] != rsc->plane) {
      assert(rsc->lfmt_dgd_alloc[i] != NULL);
      rsc->lfmt_dgd[i] = rsc->lfmt_dgd_alloc[i] + margin * stride + margin;
      lfmt_dgd_meta_slot(rsc, i)->niv = 0;
      rsc->lfmt_dgd_slot_plane[i] = rsc->plane;
    }
  }
}

// Budget gather launches by non-skipped work: a sparse BRU picture should not
// wake a full team for a handful of units. Skipped slots are still populated
// by the single caller lane when the total useful weight is zero.
#define LFMT_GATHER_MIN_PIXELS_PER_WORKER (8 * 1024)
static void lfmt_gather_stats_by_rutile(RestSearchCtxt *rsc) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  const int nthreads = rsc->lfmt_nthreads;
  assert(nthreads >= 2 && nthreads <= MAX_NUM_THREADS);
  // New statistics may have different unit geometry; rebuild the cost prefix.
  rsc->lfmt_cost_prefix_valid = 0;

  LfmtJob job;
  job.units = rsc->lfmt_units;
  job.num_units = rsc->lfmt_num_units;
  job.nthreads = nthreads;
  job.kind = LFMT_KIND_GATHER_STATS;
  job.base = rsc;
  job.scratch = rsc->lfmt_scratch;
  job.rlbs = rsc->lfmt_rlbs;

  // Each unit writes its own stats slot. Budget active lanes from the summed
  // non-skipped work weight and a minimum useful grain; the caller still runs
  // the hook when no worker is launched so every skipped slot is initialized.
  const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
      rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);
  const int64_t grain =
      (int64_t)LFMT_GATHER_MIN_PIXELS_PER_WORKER * nsfilter_params->ncoeffs;
  int64_t total_work = 0;
  for (int i = 0; i < job.num_units; ++i) {
    if (job.units[i].work_weight > 0) total_work += job.units[i].work_weight;
  }
  int active = total_work > 0 ? (int)((total_work + grain - 1) / grain) : 1;
  if (active < 1) active = 1;
  if (active > nthreads) active = nthreads;
  if (active > job.num_units) active = job.num_units;
  assert(active >= 1);
  job.nthreads = active;
  job.next_unit = 0;

  // Precompute contiguous ranges of bounded accumulated work. Single units
  // heavier than the bound become indivisible outlier ranges of their own.
  AV2_COMMON *const cm = (AV2_COMMON *)rsc->cm;
  if (job.num_units > rsc->lfmt_gather_spans_cap) {
    int(*spans)[2];
    CHECK_MEM_ERROR(cm, spans,
                    avm_malloc((size_t)job.num_units * sizeof(*spans)));
    avm_free(rsc->lfmt_gather_spans);
    rsc->lfmt_gather_spans = spans;
    rsc->lfmt_gather_spans_cap = job.num_units;
  }
  const int64_t target =
      total_work > 0 ? AVMMAX((int64_t)1, total_work / (3 * active)) : 1;
  int num_spans = 0;
  int span_start = 0;
  int64_t span_weight = 0;
  for (int i = 0; i < job.num_units; ++i) {
    const int64_t w = job.units[i].work_weight;
    if (i == span_start) {
      if (w > target) {
        rsc->lfmt_gather_spans[num_spans][0] = i;
        rsc->lfmt_gather_spans[num_spans][1] = i + 1;
        ++num_spans;
        span_start = i + 1;
        span_weight = 0;
      } else {
        span_weight = w;
      }
    } else if (w > target) {
      rsc->lfmt_gather_spans[num_spans][0] = span_start;
      rsc->lfmt_gather_spans[num_spans][1] = i;
      ++num_spans;
      rsc->lfmt_gather_spans[num_spans][0] = i;
      rsc->lfmt_gather_spans[num_spans][1] = i + 1;
      ++num_spans;
      span_start = i + 1;
      span_weight = 0;
    } else if (span_weight + w > target) {
      rsc->lfmt_gather_spans[num_spans][0] = span_start;
      rsc->lfmt_gather_spans[num_spans][1] = i;
      ++num_spans;
      span_start = i;
      span_weight = w;
    } else {
      span_weight += w;
    }
  }
  if (span_start < job.num_units) {
    rsc->lfmt_gather_spans[num_spans][0] = span_start;
    rsc->lfmt_gather_spans[num_spans][1] = job.num_units;
    ++num_spans;
  }
  assert(num_spans >= 1 && num_spans <= job.num_units);
  job.gather_spans = rsc->lfmt_gather_spans;
  job.num_gather_spans = num_spans;

  // Pre-size the stats vector: each worker writes the slot belonging to its
  // RU (by bitstream order), so no concurrent push_back is needed.
  avm_vector_resize(rsc->wienerns_stats, job.num_units);
  assert(rsc->wienerns_stats->size == (size_t)job.num_units);

  LfmtWorkerCtx wctx[MAX_NUM_THREADS];
  for (int i = 0; i < active; ++i) {
    wctx[i].job = &job;
    wctx[i].worker_idx = i;
  }

  for (int i = 1; i < active; ++i) {
    AVxWorker *const worker = &rsc->lfmt_workers[i - 1];
    worker->hook = lfmt_worker_hook;
    worker->data1 = &wctx[i];
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  // Main thread participates as worker 0.
  lfmt_worker_hook(&wctx[0], NULL);
  for (int i = 1; i < active; ++i) {
    AVxWorker *const worker = &rsc->lfmt_workers[i - 1];
    if (!winterface->sync(worker)) {
      assert(0 && "AV2_LFMT worker failed");
    }
  }
}

static void gather_stats_rest_type(RestSearchCtxt *rsc, RestorationType rtype) {
  static const rest_unit_visitor_t funs[RESTORE_TYPES] = {
    NULL, NULL, gather_stats_wienerns, NULL
  };
  if (rtype == RESTORE_WIENER_NONSEP) {
    const RestorationInfo *rsi = rsc_const_rsi(rsc);
    avm_vector_clear(rsc->wienerns_stats);
    avm_vector_reserve(rsc->wienerns_stats,
                       rsi->horz_units_per_frame * rsi->vert_units_per_frame);
  }

  if (!funs[rtype]) return;
  if (rtype == RESTORE_WIENER_NONSEP && rsc->lfmt_nthreads > 1) {
    lfmt_collect_units(rsc);
    lfmt_gather_stats_by_rutile(rsc);
    return;
  }
  process_by_rutile(rsc, funs[rtype]);
  if (rtype == RESTORE_WIENER_NONSEP) compute_wienerns_stats_mt(rsc);
}

static double search_rest_type(RestSearchCtxt *rsc, RestorationType rtype) {
  static const rest_unit_visitor_t funs[RESTORE_TYPES] = {
    search_norestore_visitor, search_pc_wiener_visitor, search_wienerns_visitor,
    search_switchable_visitor
  };

  if (rtype == RESTORE_NONE && rsc->lfmt_nthreads > 1)
    return process_rd_norestore_mt(rsc);
  if (rtype == RESTORE_PC_WIENER && rsc->lfmt_nthreads > 1 &&
      rsc->plane == AVM_PLANE_Y &&
      !(rsc->cm->seq_params.lr_tools_disable_mask[AVM_PLANE_Y] &
        (1 << RESTORE_PC_WIENER))) {
    return process_rd_pcwiener_mt(rsc);
  }
  if (rtype == RESTORE_WIENER_NONSEP && rsc->lfmt_nthreads > 1 &&
      !rsc->frame_filters_on && !rsc->cm->bru.enabled &&
      rsc->cm->tiles.rows * rsc->cm->tiles.cols == 1 &&
      rsc->wienerns_stats->size > 0) {
    return process_single_tile_wienerns_prepared(rsc);
  }
  if (funs[rtype])
    return process_rd_by_rutile(rsc, funs[rtype]);
  else
    return DBL_MAX;
}

static void copy_unit_info_visitor(const RestorationTileLimits *limits,
                                   const AV2PixelRect *tile_rect,
                                   int rest_unit_idx, int rest_unit_idx_seq,
                                   void *priv, RestorationLineBuffers *rlbs) {
  (void)limits;
  (void)tile_rect;
  (void)rest_unit_idx_seq;
  (void)rlbs;

  RestSearchCtxt *rsc = (RestSearchCtxt *)priv;
  const RestUnitSearchInfo *rusi = &rsc->rusi[rest_unit_idx];
  const RestorationInfo *rsi = rsc_const_rsi(rsc);
  assert(rest_unit_idx < rsi->vert_units_per_frame * rsi->horz_units_per_frame);
  copy_unit_info(rsi->frame_restoration_type, rusi,
                 &rsi->unit_info[rest_unit_idx], rsc);
  assert(rsi->temporal_pred_flag == rsc->temporal_pred_flag);
}

static void finalize_frame_and_unit_info(RestorationType frame_rtype,
                                         RestorationInfo *rsi,
                                         RestSearchCtxt *rsc) {
  rsi->frame_restoration_type = frame_rtype;
  rsi->frame_filters_on = rsc->frame_filters_on;
  rsi->frame_filters_initialized = 0;
  rsi->num_filter_classes = rsc->num_filter_classes;
  rsi->frame_filters = rsc->frame_filters;
  rsi->temporal_pred_flag = rsc->temporal_pred_flag;
  rsi->rst_ref_pic_idx = rsc->rst_ref_pic_idx;
  if (frame_rtype != RESTORE_NONE) {
    process_by_rutile(rsc, copy_unit_info_visitor);
  }
}

const uint8_t *get_class_converter(const RestSearchCtxt *rsc,
                                   int num_stats_classes,
                                   int num_target_classes) {
  int qindex_offset = 0;
  if (rsc->plane != AVM_PLANE_Y)
    qindex_offset =
        (rsc->plane == AVM_PLANE_U ? rsc->cm->quant_params.u_ac_delta_q
                                   : rsc->cm->quant_params.v_ac_delta_q) +
        rsc->cm->seq_params.base_uv_ac_delta_q;
  else
    qindex_offset = 0;
  const int set_index =
      get_filter_set_index(rsc->cm->quant_params.base_qindex, qindex_offset);
  return get_converter(set_index, num_stats_classes, num_target_classes);
}

// Reduces the class granularity of the stats to target_classes. Stats are
// initially calculated for WIENERNS_MAX_CLASSES. Frame-level filters are then
// derived for num_classes <= WIENERNS_MAX_CLASSES. Once stats are used at a
// particular num_classes they are used to calculate the stats for the next
// target_classes < num_classes (without recalculating stats from data). This is
// possible since the classification design resuls in class labels over a tree
// having WIENERNS_MAX_CLASSES leaves reduced to the single-class root.
static void collapse_stats_to_target_classes(int target_classes,
                                             const uint8_t *class_converter,
                                             int num_feat,
                                             RstUnitStats *unit_stats) {
  assert(unit_stats->num_stats_classes >= target_classes);
  if (unit_stats->num_stats_classes == target_classes) return;
  assert(num_feat <= WIENERNS_SIGNALED_TAPS_MAX);

  const int num_classes = unit_stats->num_stats_classes;
  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int stride_b = WIENERNS_TAPS_MAX;
  const int feat_A = num_feat * num_feat;
  const int feat_b = num_feat;

  // Only the active num_feat x num_feat statistics of each class are used
  // (the rest of the fixed-size class slot is zero padding). Collapse in
  // place: first copy the source classes that overlap the destination range
  // so writing a target class cannot clobber an unread source class.
  double saved_A[WIENERNS_MAX_CLASSES * WIENERNS_SIGNALED_TAPS_MAX *
                 WIENERNS_SIGNALED_TAPS_MAX];
  double saved_b[WIENERNS_MAX_CLASSES * WIENERNS_SIGNALED_TAPS_MAX];
  int saved_count[WIENERNS_MAX_CLASSES];
  for (int c_id = 0; c_id < target_classes; ++c_id) {
    memcpy(saved_A + c_id * feat_A, unit_stats->A + c_id * stride_A,
           feat_A * sizeof(*saved_A));
    memcpy(saved_b + c_id * feat_b, unit_stats->b + c_id * stride_b,
           feat_b * sizeof(*saved_b));
    saved_count[c_id] = unit_stats->num_pixels_in_class[c_id];
  }
  for (int tc_id = 0; tc_id < target_classes; ++tc_id) {
    memset(unit_stats->A + tc_id * stride_A, 0, feat_A * sizeof(double));
    memset(unit_stats->b + tc_id * stride_b, 0, feat_b * sizeof(double));
    unit_stats->num_pixels_in_class[tc_id] = 0;
  }
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    const int tc_id = class_converter[c_id];
    assert(tc_id < target_classes);
    const double *src_A;
    const double *src_b;
    int src_count;
    if (c_id < target_classes) {
      src_A = saved_A + c_id * feat_A;
      src_b = saved_b + c_id * feat_b;
      src_count = saved_count[c_id];
    } else {
      src_A = unit_stats->A + c_id * stride_A;
      src_b = unit_stats->b + c_id * stride_b;
      src_count = unit_stats->num_pixels_in_class[c_id];
    }
    double *dst_A = unit_stats->A + tc_id * stride_A;
    double *dst_b = unit_stats->b + tc_id * stride_b;
    for (int i = 0; i < feat_A; ++i) dst_A[i] += src_A[i];
    for (int i = 0; i < feat_b; ++i) dst_b[i] += src_b[i];
    unit_stats->num_pixels_in_class[tc_id] += src_count;
  }
  // Classes above the new target are unused; keep them cleared as before.
  for (int c_id = target_classes; c_id < num_classes; ++c_id) {
    memset(unit_stats->A + c_id * stride_A, 0, feat_A * sizeof(double));
    memset(unit_stats->b + c_id * stride_b, 0, feat_b * sizeof(double));
    unit_stats->num_pixels_in_class[c_id] = 0;
  }
  unit_stats->num_stats_classes = target_classes;
}

// Initial set of stats are determined using num_stats_classes classes. This
// routine collapses the initial set of stats to num_target_classes for
// downstream use.
// Returns the number of classes that are not active on a given picture. While
// all class labels tend to be active at high rates at lower rates some class
// labels are no longer active as the picture loses detail. Useful in debugging.
#define LFMT_WEIGHTED_SUM_MIN_BYTES (256 * 1024)

static int lfmt_weighted_sum_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  lfmt_boost_worker_qos();
  LfmtWorkerCtx *wctx = (LfmtWorkerCtx *)arg1;
  LfmtJob *job = wctx->job;
  const int idx = wctx->worker_idx;
  const int active = job->nthreads;
  const int num_classes = job->sum_num_classes;
  const int num_feat = job->sum_num_feat;
  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int stride_b = WIENERNS_TAPS_MAX;
  const int c_begin = (num_classes * idx) / active;
  const int c_end = (num_classes * (idx + 1)) / active;
  RstUnitStats *sum_stats = job->sum_out;
  const int do_globals = idx == 0;
  for (int ui = 0; ui < job->sum_num_units; ++ui) {
    const RstUnitStats *unit_stat = &job->sum_units[ui];
    const double weight = unit_stat->weight;
    // Unit weight 1 (RU_ON_WEIGHT) needs no multiplication. Keep the exact
    // per-entry addition order of the serial loop for every class range.
    if (weight == 1.0 && unit_stat->real_sse <= ((int64_t)1 << 53)) {
      if (do_globals) {
        sum_stats->real_sse += unit_stat->real_sse;
        sum_stats->weight += 1.0;
      }
      for (int c_id = c_begin; c_id < c_end; ++c_id) {
        const int count = unit_stat->num_pixels_in_class[c_id];
        if (count == 0) continue;
        const double *unit_A = unit_stat->A + c_id * stride_A;
        double *sum_A = sum_stats->A + c_id * stride_A;
        const double *unit_b = unit_stat->b + c_id * stride_b;
        double *sum_b = sum_stats->b + c_id * stride_b;
        for (int k = 0; k < num_feat; ++k) {
          const int row = k * num_feat;
          for (int l = 0; l <= k; ++l) {
            sum_A[row + l] += unit_A[row + l];
          }
        }
        for (int i = 0; i < num_feat; ++i) {
          sum_b[i] += unit_b[i];
        }
        sum_stats->num_pixels_in_class[c_id] += count;
      }
    } else {
      if (do_globals) {
        sum_stats->real_sse += (int64_t)(weight * unit_stat->real_sse);
        sum_stats->weight += weight;
      }
      for (int c_id = c_begin; c_id < c_end; ++c_id) {
        const int count = unit_stat->num_pixels_in_class[c_id];
        if (count == 0) continue;
        const double *unit_A = unit_stat->A + c_id * stride_A;
        double *sum_A = sum_stats->A + c_id * stride_A;
        const double *unit_b = unit_stat->b + c_id * stride_b;
        double *sum_b = sum_stats->b + c_id * stride_b;
        for (int k = 0; k < num_feat; ++k) {
          const int row = k * num_feat;
          for (int l = 0; l <= k; ++l) {
            sum_A[row + l] += weight * unit_A[row + l];
          }
        }
        for (int i = 0; i < num_feat; ++i) {
          sum_b[i] += weight * unit_b[i];
        }
        sum_stats->num_pixels_in_class[c_id] += (int)(weight * count);
      }
    }
  }
  for (int c_id = c_begin; c_id < c_end; ++c_id) {
    double *sum_A = sum_stats->A + c_id * stride_A;
    for (int k = 0; k < num_feat; ++k) {
      for (int l = k + 1; l < num_feat; ++l) {
        sum_A[k * num_feat + l] = sum_A[l * num_feat + k];
      }
    }
  }
  if (job->solve_filter != NULL) {
    const RestSearchCtxt *base = job->base;
    const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
        base->cm->quant_params.base_qindex, base->plane != AVM_PLANE_Y);
    WienerNonsepInfo private_filter = *job->solve_seed;
    double *tmpbuf =
        job->solve_tmpbufs + (size_t)idx * job->solve_tmpbuf_stride;
    // Each class uses only its own A/b slices and taps; classes in this
    // worker's range solve in the same order as the serial loop.
    for (int c_id = c_begin; c_id < c_end; ++c_id) {
      const int linsolve_successful =
          compute_wienerns_filter_select_master_basic(
              base, &private_filter, c_id, num_feat,
              nsfilter_params->nsubsets - 1, sum_stats->A + c_id * stride_A,
              num_feat, sum_stats->b + c_id * stride_b, tmpbuf,
              nsfilter_params, 0);
      int16_t *dst = nsfilter_taps(job->solve_filter, c_id);
      if (!linsolve_successful) {
        memset(dst, 0, num_feat * sizeof(*job->solve_filter->allfiltertaps));
      } else {
        memcpy(dst, nsfilter_taps(&private_filter, c_id),
               num_feat * sizeof(*job->solve_filter->allfiltertaps));
      }
    }
  }
  return 1;
}

static int lfmt_weighted_sum_active(const RestSearchCtxt *rsc, int num_units,
                                    int num_classes, int num_feat) {
  if (rsc->lfmt_nthreads <= 1 || num_units <= 1 || num_classes <= 1) return 0;
  const int64_t matrix_bytes = (int64_t)num_units * num_classes * num_feat *
                               num_feat * (int64_t)sizeof(double);
  if (matrix_bytes < LFMT_WEIGHTED_SUM_MIN_BYTES) return 0;
  int active = rsc->lfmt_nthreads;
  if (active > num_classes) active = num_classes;
  if (active > num_units) active = num_units;
  return active > 1 ? active : 0;
}

static void lfmt_weighted_sum_dispatch(RestSearchCtxt *rsc,
                                       RstUnitStats *sum_stats, int num_feat,
                                       const RstUnitStats *units,
                                       int num_units, int active,
                                       WienerNonsepInfo *solve_filter,
                                       const WienerNonsepInfo *solve_seed,
                                       double *solve_tmpbufs,
                                       size_t solve_tmpbuf_stride) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  LfmtJob job;
  memset(&job, 0, sizeof(job));
  job.kind = LFMT_KIND_WEIGHTED_SUM;
  job.base = rsc;
  job.nthreads = active;
  job.sum_units = units;
  job.sum_num_units = num_units;
  job.sum_out = sum_stats;
  job.sum_num_classes = sum_stats->num_stats_classes;
  job.sum_num_feat = num_feat;
  job.solve_filter = solve_filter;
  job.solve_seed = solve_seed;
  job.solve_tmpbufs = solve_tmpbufs;
  job.solve_tmpbuf_stride = solve_tmpbuf_stride;
  LfmtWorkerCtx wctx[MAX_NUM_THREADS];
  for (int i = 0; i < active; ++i) {
    wctx[i].job = &job;
    wctx[i].worker_idx = i;
  }
  for (int i = 1; i < active; ++i) {
    AVxWorker *const worker = &rsc->lfmt_workers[i - 1];
    worker->hook = lfmt_weighted_sum_worker_hook;
    worker->data1 = &wctx[i];
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  lfmt_weighted_sum_worker_hook(&wctx[0], NULL);
  for (int i = 1; i < active; ++i) {
    AVxWorker *const worker = &rsc->lfmt_workers[i - 1];
    if (!winterface->sync(worker)) {
      assert(0 && "AV2_LFMT worker failed");
    }
  }
}

// Calculates the weighted sum of all frame-level statistics. Useful in deriving
// frame-level Wiener filters.
static void weighted_sum_all_stats(RestSearchCtxt *rsc,
                                   RstUnitStats *sum_stats, int num_feat) {
  memset(sum_stats, 0, sizeof(*sum_stats));
  // Get a sample to fill the basic fields of sum_stats;
  const RstUnitStats *sample_stat =
      avm_vector_begin(rsc->wienerns_stats).pointer;
  sum_stats->ru_idx = sample_stat->ru_idx;
  sum_stats->plane = sample_stat->plane;
  sum_stats->num_stats_classes = sample_stat->num_stats_classes;
  sum_stats->ru_idx_in_tile = 0;
  sum_stats->limits = sample_stat->limits;
  sum_stats->real_sse = 0;
  sum_stats->weight = 0;

  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int stride_b = WIENERNS_TAPS_MAX;
  const int num_classes = sum_stats->num_stats_classes;
  RstUnitStats *units = (RstUnitStats *)rsc->wienerns_stats->data;
  const int num_units = (int)rsc->wienerns_stats->size;
  const int active = lfmt_weighted_sum_active(rsc, num_units, num_classes,
                                              num_feat);
  if (active > 1) {
    lfmt_weighted_sum_dispatch(rsc, sum_stats, num_feat, units, num_units,
                               active, NULL, NULL, NULL, 0);
    return;
  }
  VECTOR_FOR_EACH(rsc->wienerns_stats, unit_stats) {
    const RstUnitStats *unit_stat = (const RstUnitStats *)unit_stats.pointer;
    const double weight = unit_stat->weight;
    // Unit weight 1 (RU_ON_WEIGHT) needs no multiplication. The per-unit
    // sums are exact integers below 2^53 for supported pixel depths/sizes;
    // any other weight, including RU_OFF_WEIGHT, keeps the original path.
    if (weight == 1.0 && unit_stat->real_sse <= ((int64_t)1 << 53)) {
      // Begin: not really needed.
      sum_stats->real_sse += unit_stat->real_sse;
      sum_stats->weight += 1.0;
      // End: not really needed.

      for (int c_id = 0; c_id < num_classes; ++c_id) {
        const int count = unit_stat->num_pixels_in_class[c_id];
        if (count == 0) continue;
        const double *unit_A = unit_stat->A + c_id * stride_A;
        double *sum_A = sum_stats->A + c_id * stride_A;
        const double *unit_b = unit_stat->b + c_id * stride_b;
        double *sum_b = sum_stats->b + c_id * stride_b;
        // The per-unit statistics are symmetric, so accumulate only the lower
        // triangle and mirror it once after all units have been added.
        for (int k = 0; k < num_feat; ++k) {
          const int row = k * num_feat;
          for (int l = 0; l <= k; ++l) {
            sum_A[row + l] += unit_A[row + l];
          }
        }
        for (int i = 0; i < num_feat; ++i) {
          sum_b[i] += unit_b[i];
        }
        sum_stats->num_pixels_in_class[c_id] += count;
      }
    } else {
      // Begin: not really needed.
      sum_stats->real_sse += (int64_t)(weight * unit_stat->real_sse);
      sum_stats->weight += weight;
      // End: not really needed.

      for (int c_id = 0; c_id < num_classes; ++c_id) {
        const int count = unit_stat->num_pixels_in_class[c_id];
        if (count == 0) continue;
        const double *unit_A = unit_stat->A + c_id * stride_A;
        double *sum_A = sum_stats->A + c_id * stride_A;
        const double *unit_b = unit_stat->b + c_id * stride_b;
        double *sum_b = sum_stats->b + c_id * stride_b;
        // The per-unit statistics are symmetric, so accumulate only the lower
        // triangle and mirror it once after all units have been added.
        for (int k = 0; k < num_feat; ++k) {
          const int row = k * num_feat;
          for (int l = 0; l <= k; ++l) {
            sum_A[row + l] += weight * unit_A[row + l];
          }
        }
        for (int i = 0; i < num_feat; ++i) {
          sum_b[i] += weight * unit_b[i];
        }
        sum_stats->num_pixels_in_class[c_id] += (int)(weight * count);
      }
    }
  }
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    double *sum_A = sum_stats->A + c_id * stride_A;
    for (int k = 0; k < num_feat; ++k) {
      for (int l = k + 1; l < num_feat; ++l) {
        sum_A[k * num_feat + l] = sum_A[l * num_feat + k];
      }
    }
  }
}

// Accumulates weighted statistics and solves the frame filters for each
// owner's class range on the same dispatch. Returns 1 when handled.
static int lfmt_weighted_sum_and_solve(RestSearchCtxt *rsc,
                                       RstUnitStats *sum_stats,
                                       WienerNonsepInfo *filter, int num_feat) {
  const RstUnitStats *sample_stat =
      avm_vector_begin(rsc->wienerns_stats).pointer;
  const int num_units = (int)rsc->wienerns_stats->size;
  const int num_classes = sample_stat->num_stats_classes;
  const int active =
      lfmt_weighted_sum_active(rsc, num_units, num_classes, num_feat);
  if (active <= 1) return 0;
  assert(rsc->lfmt_solve_tmpbuf != NULL);
  memset(sum_stats, 0, sizeof(*sum_stats));
  sum_stats->ru_idx = sample_stat->ru_idx;
  sum_stats->plane = sample_stat->plane;
  sum_stats->num_stats_classes = num_classes;
  WienerNonsepInfo seed = *filter;
  RstUnitStats *units = (RstUnitStats *)rsc->wienerns_stats->data;
  lfmt_weighted_sum_dispatch(rsc, sum_stats, num_feat, units, num_units, active,
                             filter, &seed, rsc->lfmt_solve_tmpbuf,
                             rsc->lfmt_solve_tmpbuf_stride);
  return 1;
}

int count_match_indices_bits(int plane, int num_classes, int num_ref_frames,
                             const int *match_indices, int nopcw) {
  assert(NUM_MATCH_GROUPS == 3);
  int group_counts[NUM_MATCH_GROUPS];
  set_group_counts(plane, num_classes, num_ref_frames, group_counts, nopcw);
  int total_bits = 0;
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    int only;
    const int pred_group =
        predict_group(c_id, match_indices, group_counts, &only);
    const int group = index_to_group(match_indices[c_id], group_counts);
    if (!only) ++total_bits;
    if (group != pred_group) {
      const int other_group = 3 - (group + pred_group);
      if (group_counts[other_group]) ++total_bits;
    }
    const int ref =
        predict_within_group(group, c_id, match_indices, group_counts);
    const int base = get_group_base(group, group_counts);
    const int n = group == 0 ? c_id + 1 : group_counts[group];
    if (n > 1) {
      total_bits += avm_wb_count_primitive_refsubexpfin(
          n, 4, ref - base, match_indices[c_id] - base);
    }
  }
  return total_bits;
}

static double calculate_frame_filters_cost(const RestSearchCtxt *rsc,
                                           const WienerNonsepInfoBank *bank,
                                           WienerNonsepInfo *filter,
                                           int64_t *filter_bits) {
  const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
      rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);
  int64_t bits =
      count_wienerns_bits_set(rsc->plane, &rsc->x->mode_costs, filter, bank,
                              nsfilter_params, ALL_WIENERNS_CLASSES);
  assert(filter->num_ref_filters == rsc->num_ref_filters);
  const int nopcw =
      disable_pcwiener_filters_in_framefilters(&rsc->cm->seq_params);

  bits += count_match_indices_bits(rsc->plane, filter->num_classes,
                                   filter->num_ref_filters,
                                   filter->match_indices, nopcw) *
          (1 << AV2_PROB_COST_SHIFT);

  *filter_bits = bits;
  double cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(rsc->rdmult, bits >> 4, 0,
                                               rsc->cm->seq_params.bit_depth);
  return cost;
}

static int cost_compar(const void *left, const void *right) {
  return *((double *)left) <= *((double *)right) ? -1 : 1;
}

// Distortion is given by, d = sse - 2 * b^T f + f^T A f. For an optimized
// filter the distortion improvement del_d = - 2 * b^T f + f^T A f, should be
// negative. This routine calculates del_d giving the caller the opportunity to
// (i) calculate d, (ii) detect a suboptimal filter and set it to zero.
// (Suboptimal filters can result during discretization of filter-taps.)
// Returned result is scaled up by tap_qstep * tap_qstep.
static double calculate_distortion_improvement(const double *A, int stride,
                                               const double *b, int num_feat,
                                               const int16_t *filter_taps,
                                               int tap_qstep) {
  double del_d = 0;
  int i = 0;
  // Four independent row dot products share each tap broadcast. Every dot
  // still accumulates its j terms in order, and row contributions are reduced
  // into del_d in original i order.
  for (; i + 4 <= num_feat; i += 4) {
    const double *row0 = A + (size_t)i * stride;
    const double *row1 = row0 + stride;
    const double *row2 = row1 + stride;
    const double *row3 = row2 + stride;
    double sum0 = 0;
    double sum1 = 0;
    double sum2 = 0;
    double sum3 = 0;
    for (int j = 0; j < num_feat; ++j) {
      const double fj = (double)filter_taps[j];
      sum0 += row0[j] * fj;
      sum1 += row1[j] * fj;
      sum2 += row2[j] * fj;
      sum3 += row3[j] * fj;
    }
    del_d += (sum0 - 2 * b[i] * tap_qstep) * filter_taps[i];
    del_d += (sum1 - 2 * b[i + 1] * tap_qstep) * filter_taps[i + 1];
    del_d += (sum2 - 2 * b[i + 2] * tap_qstep) * filter_taps[i + 2];
    del_d += (sum3 - 2 * b[i + 3] * tap_qstep) * filter_taps[i + 3];
  }
  for (; i < num_feat; ++i) {
    // f^T A f.
    double tmp_sum = 0;
    for (int j = 0; j < num_feat; ++j) {
      tmp_sum += A[i * stride + j] * filter_taps[j];
    }
    // f^T A f - 2 * b^T f.
    del_d += (tmp_sum - 2 * b[i] * tap_qstep) * filter_taps[i];
  }
  return del_d;
}

// Distortion is given by, d = sse - 2 * b^T f + f^T A f. Returned result is
// scaled up by tap_qstep * tap_qstep.
static double get_scaled_filter_distortion(const RstUnitStats *stats,
                                           WienerNonsepInfo *filter,
                                           int num_feat, int tap_qstep) {
  assert(filter->num_classes == stats->num_stats_classes);
  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int stride_b = WIENERNS_TAPS_MAX;

  double distortion = (double)(stats->real_sse * tap_qstep * tap_qstep);
  for (int c_id = 0; c_id < stats->num_stats_classes; ++c_id) {
    const int16_t *filter_taps = const_nsfilter_taps(filter, c_id);

    // - 2 * b^T f + f^T A f
    double del_d_for_class = calculate_distortion_improvement(
        stats->A + c_id * stride_A, num_feat, stats->b + c_id * stride_b,
        num_feat, filter_taps, tap_qstep);

    distortion += del_d_for_class;
  }
  return distortion;
}

// Per-RU body of update_cost_and_weights_wienerns(): evaluates one RU with the
// supplied frame-level filter and accumulates its contribution. Kept in one
// place so the serial and parallel paths execute identical arithmetic.
static AVM_INLINE void update_cost_one_unit(
    RestSearchCtxt *rsc, RestorationUnitInfo *rui, RstUnitStats *unit_stats_ptr,
    int stat_slot, int64_t bits_none, int64_t bits_wienerns,
    int fill_stat_distortion, const LfmtDistortionParams *dist_params,
    double *work_cost_array, LfmtUnitCost *out) {
  int64_t distortion = INT64_MAX;
  int64_t distortion_none = 0;
  if (!rsc->rusi[unit_stats_ptr->ru_idx].bru_unit_skipped) {
    distortion = calc_finer_tile_search_error(rsc, &unit_stats_ptr->limits,
                                              &rsc->tile_rect, rui);
    distortion_none = unit_stats_ptr->real_sse;
  }

  const double cost_wienerns = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, bits_wienerns >> 4, distortion,
      rsc->cm->seq_params.bit_depth);
  const double cost_none = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, bits_none >> 4, distortion_none,
      rsc->cm->seq_params.bit_depth);

  const double cost_diff = cost_wienerns - cost_none;
  work_cost_array[stat_slot] = cost_diff;
  const int condn = cost_wienerns < cost_none;

  out->sse = distortion_none;
  if (condn) {
    out->distortion = distortion;
    out->bits = bits_wienerns;
    out->utilization = 1;
    out->cost = cost_wienerns;
    out->stat_distortion = 0;
    unit_stats_ptr->weight = RU_ON_WEIGHT;

    if (fill_stat_distortion) {
      const int num_feat = dist_params->num_feat;
      const int tap_shift = dist_params->tap_shift;
      const int tap_qstep = dist_params->tap_qstep;
      const double scaled_distortion = get_scaled_filter_distortion(
          unit_stats_ptr, &rui->wienerns_info, num_feat, tap_qstep);
      out->stat_distortion =
          ROUND_POWER_OF_TWO((int64_t)scaled_distortion, 2 * tap_shift);
    }
  } else {
    out->distortion = distortion_none;
    out->bits = bits_none;
    out->utilization = 0;
    out->cost = cost_none;
    out->stat_distortion = fill_stat_distortion ? distortion_none : 0;
    unit_stats_ptr->weight = RU_OFF_WEIGHT;
  }
}

static AVM_INLINE void rd_results_add(RdResults *results,
                                      const LfmtUnitCost *unit_cost) {
  results->total_distortion += unit_cost->distortion;
  results->total_bits += unit_cost->bits;
  results->utilization += unit_cost->utilization;
  results->total_cost += unit_cost->cost;
  results->total_stat_distortion += unit_cost->stat_distortion;
  results->total_sse += unit_cost->sse;
}

// Right-sizes the worker count for one frame-filter cost pass. Each unit
// filters a full restoration unit, so the pass work is proportional to the
// plane area. Keep enough work per worker to amortise the rendezvous (~20 us);
// below one worker's minimum, run the pass serially on the shared plane.
#define LFMT_COST_MIN_PIXELS_PER_WORKER (16 * 1024)
static int lfmt_cost_num_workers(const RestSearchCtxt *rsc, int num_slots) {
  const int max_threads = AVMMIN(rsc->lfmt_nthreads, num_slots);
  const int64_t plane_pixels =
      (int64_t)rsc->plane_width * (int64_t)rsc->plane_height;
  int active = (int)((plane_pixels + LFMT_COST_MIN_PIXELS_PER_WORKER - 1) /
                     LFMT_COST_MIN_PIXELS_PER_WORKER);
  if (active < 1) active = 1;
  if (active > max_threads) active = max_threads;
  return active;
}

// Returns the first unit index in [0, num_units] whose weighted work prefix
// reaches this worker's share of the total. Boundaries are computed from the
// same prefix sum for every worker, so spans are contiguous, disjoint and
// cover all slots; zero-weight units attach to the preceding span.
static int lfmt_cost_span_boundary(const int64_t *prefix, int num_units,
                                   int64_t total, int part, int nparts) {
  if (part <= 0) return 0;
  if (part >= nparts) return num_units;
  if (total <= 0) return (int)(((int64_t)num_units * part) / nparts);
  const int64_t target = total * part;
  int lo = 0;
  int hi = num_units;
  while (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (prefix[mid] * nparts < target)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

static void lfmt_cost_process_span(LfmtJob *job, int idx, RestSearchCtxt *scratch,
                                   int begin, int end) {
  if (begin >= end) return;
  // Populate only the rows this span's units can touch: the RU row band plus
  // the vertical stripe halo. Extends the interval on later spans.
  {
    const RstUnitStats *stats =
        (const RstUnitStats *)job->base->wienerns_stats->data;
    int v_lo = job->base->plane_height;
    int v_hi = 0;
    for (int slot = begin; slot < end; ++slot) {
      v_lo = AVMMIN(v_lo, stats[slot].limits.v_start);
      v_hi = AVMMAX(v_hi, stats[slot].limits.v_end);
    }
    lfmt_ensure_dgd_rows(job->base, idx, v_lo - RESTORATION_BORDER_VERT,
                         v_hi + RESTORATION_BORDER_VERT);
  }
  // calc_finer_tile_search_error() mutates the rui mode info, so each span
  // starts from a fresh copy of the template.
  RestorationUnitInfo rui = *job->cost_rui;
  for (int slot = begin; slot < end; ++slot) {
    RstUnitStats *unit_stats_ptr =
        (RstUnitStats *)job->base->wienerns_stats->data + slot;
    update_cost_one_unit(scratch, &rui, unit_stats_ptr, slot,
                         job->cost_bits_none, job->cost_bits_wienerns,
                         job->cost_fill_stat_distortion, &job->cost_dist_params,
                         job->cost_array, &job->cost_unit_results[slot]);
  }
}

static int lfmt_cost_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  lfmt_boost_worker_qos();
  LfmtWorkerCtx *wctx = (LfmtWorkerCtx *)arg1;
  LfmtJob *job = wctx->job;
  const int idx = wctx->worker_idx;
  const int num_units = job->num_units;
  const int active = job->nthreads;
  int num_spans = active * 3;
  if (num_spans > num_units) num_spans = num_units;
  if (num_spans < active) num_spans = active;
  RestSearchCtxt *scratch = lfmt_scratch_slot(job, idx);
  lfmt_copy_scratch_shared(scratch, job->base);
  scratch->rlbs = job->rlbs[idx];
  if (job->base->lfmt_stripe_bufs != NULL)
    scratch->stripe_buf = job->base->lfmt_stripe_bufs[idx];
  scratch->filter_src = job->base->lfmt_dgd[idx];
  scratch->filter_src_stride = job->base->dgd_stride;

  // Every worker owns one local span first; then workers steal the untouched
  // tail spans so faster cores absorb late work.
  int span = idx;
  for (;;) {
    if (span < num_spans) {
      const int begin = lfmt_cost_span_boundary(
          job->cost_prefix, num_units, job->cost_total_weight, span,
          num_spans);
      const int end = lfmt_cost_span_boundary(
          job->cost_prefix, num_units, job->cost_total_weight, span + 1,
          num_spans);
      lfmt_cost_process_span(job, idx, scratch, begin, end);
    }
    if (num_spans <= active) break;
    const int next = __atomic_fetch_add(&job->next_unit, 1, __ATOMIC_RELAXED);
    if (next >= num_spans) break;
    span = next;
  }
  return 1;
}

static RdResults lfmt_update_cost_and_weights(
    RestSearchCtxt *rsc, RestorationUnitInfo *rui, double *work_cost_array,
    int fill_stat_distortion, int64_t bits_none, int64_t bits_wienerns,
    int active_threads, const LfmtDistortionParams *dist_params) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  const int nthreads = active_threads;
  assert(nthreads >= 2 && nthreads <= MAX_NUM_THREADS);

  lfmt_prepare_dgd_copies(rsc, active_threads);

  const int num_units = (int)rsc->wienerns_stats->size;
  AV2_COMMON *const cm = (AV2_COMMON *)rsc->cm;
  if (num_units + 1 > rsc->lfmt_cost_prefix_cap) {
    int64_t *prefix;
    CHECK_MEM_ERROR(
        cm, prefix,
        avm_malloc((size_t)(num_units + 1) * sizeof(*prefix)));
    avm_free(rsc->lfmt_cost_prefix);
    rsc->lfmt_cost_prefix = prefix;
    rsc->lfmt_cost_prefix_cap = num_units + 1;
    rsc->lfmt_cost_prefix_valid = 0;
  }
  if (num_units > rsc->lfmt_cost_results_cap) {
    LfmtUnitCost *unit_results;
    CHECK_MEM_ERROR(
        cm, unit_results,
        avm_malloc((size_t)num_units * sizeof(*unit_results)));
    avm_free(rsc->lfmt_cost_unit_results);
    rsc->lfmt_cost_unit_results = unit_results;
    rsc->lfmt_cost_results_cap = num_units;
  }
  int64_t *prefix = rsc->lfmt_cost_prefix;
  LfmtUnitCost *unit_results = rsc->lfmt_cost_unit_results;
  const RstUnitStats *stats =
      (const RstUnitStats *)rsc->wienerns_stats->data;
  const int num_feat = dist_params->num_feat;
  if (!rsc->lfmt_cost_prefix_valid ||
      rsc->lfmt_cost_prefix_plane != rsc->plane ||
      rsc->lfmt_cost_prefix_width != rsc->plane_width ||
      rsc->lfmt_cost_prefix_height != rsc->plane_height ||
      rsc->lfmt_cost_prefix_units != num_units ||
      rsc->lfmt_cost_prefix_num_feat != num_feat) {
    prefix[0] = 0;
    for (int i = 0; i < num_units; ++i) {
      const RestorationTileLimits *limits = &stats[i].limits;
      const int h_start = AVMMAX(limits->h_start, 0);
      const int h_end = AVMMIN(limits->h_end, rsc->plane_width);
      const int v_start = AVMMAX(limits->v_start, 0);
      const int v_end = AVMMIN(limits->v_end, rsc->plane_height);
      int64_t weight = 0;
      if (h_end > h_start && v_end > v_start) {
        weight = (int64_t)(h_end - h_start) * (v_end - v_start) * num_feat;
      }
      prefix[i + 1] = prefix[i] + weight;
    }
    rsc->lfmt_cost_prefix_plane = rsc->plane;
    rsc->lfmt_cost_prefix_width = rsc->plane_width;
    rsc->lfmt_cost_prefix_height = rsc->plane_height;
    rsc->lfmt_cost_prefix_units = num_units;
    rsc->lfmt_cost_prefix_num_feat = num_feat;
    rsc->lfmt_cost_prefix_valid = 1;
  }

  LfmtJob job;
  memset(&job, 0, sizeof(job));
  job.num_units = num_units;
  job.nthreads = nthreads;
  job.kind = LFMT_KIND_FRAME_FILTER_COST;
  job.base = rsc;
  job.scratch = rsc->lfmt_scratch;
  job.rlbs = rsc->lfmt_rlbs;
  job.cost_rui = rui;
  job.cost_array = work_cost_array;
  job.cost_fill_stat_distortion = fill_stat_distortion;
  job.cost_dist_params = *dist_params;
  job.cost_bits_none = bits_none;
  job.cost_bits_wienerns = bits_wienerns;
  job.cost_prefix = prefix;
  job.cost_total_weight = prefix[num_units];
  job.cost_unit_results = unit_results;
  job.next_unit = nthreads;

  LfmtWorkerCtx wctx[MAX_NUM_THREADS];
  for (int i = 0; i < nthreads; ++i) {
    wctx[i].job = &job;
    wctx[i].worker_idx = i;
  }
  for (int i = 1; i < nthreads; ++i) {
    AVxWorker *const worker = &rsc->lfmt_workers[i - 1];
    worker->hook = lfmt_cost_worker_hook;
    worker->data1 = &wctx[i];
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  lfmt_cost_worker_hook(&wctx[0], NULL);
  for (int i = 1; i < nthreads; ++i) {
    AVxWorker *const worker = &rsc->lfmt_workers[i - 1];
    if (!winterface->sync(worker)) {
      assert(0 && "AV2_LFMT worker failed");
    }
  }

  RdResults total = { 0 };
  for (int slot = 0; slot < num_units; ++slot)
    rd_results_add(&total, &unit_results[slot]);
  return total;
}

// Solves frame-filters with the help of sum_stats using least-squares and basic
// integerization. Solution is returned in WienerNonsepInfo *filter. If no
// solution is found for a particular class, correspondinf filter is set to
// zeros.
static void solve_filters_from_stats_wienerns(const RestSearchCtxt *rsc,
                                              const RstUnitStats *sum_stats,
                                              WienerNonsepInfo *filter) {
  const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
      rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);
  const int num_feat = nsfilter_params->ncoeffs;
  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int stride_b = WIENERNS_TAPS_MAX;
  const int num_target_classes = filter->num_classes;
  int linsolve_successful = 0;
  for (int c_id = 0; c_id < num_target_classes; ++c_id) {
    linsolve_successful = compute_wienerns_filter_select_master_basic(
        rsc, filter, c_id, num_feat, nsfilter_params->nsubsets - 1,
        sum_stats->A + c_id * stride_A, num_feat,
        sum_stats->b + c_id * stride_b, rsc->wienerns_tmpbuf, nsfilter_params,
        0);
    if (!linsolve_successful) {
      memset(nsfilter_taps(filter, c_id), 0,
             num_feat * sizeof(*filter->allfiltertaps));
    }
  }
}

typedef struct {
  const RestSearchCtxt *rsc;
  const RestorationUnitInfo *rui;
  const RstUnitStats *stats;
  int num_units;
  int next_unit;
#if CONFIG_MULTITHREAD
  pthread_mutex_t mutex;
#endif
} UnitErrorJobs;

// Filters RUs with jobs->rui until none are left, and writes each error to its
// own slot of rsc->unit_errors.
static int unit_error_worker(void *arg1, void *arg2) {
  UnitErrorJobs *jobs = (UnitErrorJobs *)arg1;
  uint16_t *stripe_buf = (uint16_t *)arg2;
  const RestSearchCtxt *rsc = jobs->rsc;
  RestorationUnitInfo rui = *jobs->rui;
  while (1) {
#if CONFIG_MULTITHREAD
    pthread_mutex_lock(&jobs->mutex);
#endif
    const int unit = jobs->next_unit++;
#if CONFIG_MULTITHREAD
    pthread_mutex_unlock(&jobs->mutex);
#endif
    if (unit >= jobs->num_units) break;
    const RstUnitStats *unit_stats = &jobs->stats[unit];
    if (rsc->rusi[unit_stats->ru_idx].bru_unit_skipped) continue;
    set_rui_mbmi_index(rsc, &unit_stats->limits, &rui);
    // Uses the last tile's rect for every RU, as the serial search did.
    rsc->unit_errors[unit] = try_restoration_unit_with_buf(
        rsc, &unit_stats->limits, &rsc->tile_rect, &rui, stripe_buf);
  }
  return 1;
}

// Fills rsc->unit_errors with the error of each RU filtered with rui, on
// several threads.
static void compute_unit_errors_mt(const RestSearchCtxt *rsc,
                                   const RestorationUnitInfo *rui) {
  UnitErrorJobs jobs;
  jobs.rsc = rsc;
  jobs.rui = rui;
  jobs.stats = (const RstUnitStats *)rsc->wienerns_stats->data;
  jobs.num_units = (int)rsc->wienerns_stats->size;
  jobs.next_unit = 0;

  // The worker always locks the mutex, so it is set up even for one worker.
#if CONFIG_MULTITHREAD
  pthread_mutex_init(&jobs.mutex, NULL);
#endif
  const int num_workers =
      rsc->worker_stripe_bufs ? AVMMIN(rsc->num_workers, jobs.num_units) : 1;
  uint16_t *const stripe_bufs =
      num_workers > 1 ? rsc->worker_stripe_bufs : rsc->stripe_buf;
  lr_run_workers(rsc, num_workers, unit_error_worker, &jobs, stripe_bufs,
                 LR_STRIPE_BUF_STRIDE * sizeof(*stripe_bufs));
#if CONFIG_MULTITHREAD
  pthread_mutex_destroy(&jobs.mutex);
#endif
}

// Calculates the cost of using frame-level filters on a picture by
//   (i) determining per RU on-off mode based on R-D,
//  (ii) calculating resulting per RU cost.
// Results are returned in the RdResults struct. RUs with on-mode are assigned
// the weight RU_ON_WEIGHT, off-mode RU_OFF_WEIGHT. Useful in optimizing
// frame-level filters in conjunction with on-off mode-decisions.
static RdResults update_cost_and_weights_wienerns(RestSearchCtxt *rsc,
                                                  RestorationUnitInfo *rui,
                                                  double *work_cost_array,
                                                  int fill_stat_distortion,
                                                  int use_stat_distortion) {
  const int use_rate = 1;

  const int64_t bits_none =
      use_rate ? rsc->x->mode_costs.wienerns_restore_cost[0] : 0;
  const int64_t bits_wienerns =
      use_rate ? rsc->x->mode_costs.wienerns_restore_cost[1] : 0;

  const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
      rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);
  LfmtDistortionParams dist_params;
  dist_params.num_feat = nsfilter_params->ncoeffs;
  dist_params.tap_shift = nsfilter_params->nsfilter_config.prec_bits;
  dist_params.tap_qstep = 1 << dist_params.tap_shift;
  const int num_feat = dist_params.num_feat;
  const int tap_shift = dist_params.tap_shift;
  const int tap_qstep = dist_params.tap_qstep;

  RdResults results = { 0 };
  if (!use_stat_distortion) {
    const int num_slots = (int)rsc->wienerns_stats->size;
    if (rsc->lfmt_nthreads > 1 && num_slots > 1) {
      const int active = lfmt_cost_num_workers(rsc, num_slots);
      if (active > 1) {
        return lfmt_update_cost_and_weights(rsc, rui, work_cost_array,
                                            fill_stat_distortion, bits_none,
                                            bits_wienerns, active, &dist_params);
      }
    }
    // The statistics-based distortion does not filter the units.
    compute_unit_errors_mt(rsc, rui);
  }
  int stat_slot = -1;
  VECTOR_FOR_EACH(rsc->wienerns_stats, unit_stats) {
    stat_slot++;
    RstUnitStats *unit_stats_ptr = (RstUnitStats *)(unit_stats.pointer);
    int64_t distortion = INT64_MAX;
    int64_t distortion_none = 0;
    if (!rsc->rusi[unit_stats_ptr->ru_idx].bru_unit_skipped) {
      if (use_stat_distortion) {
        // Predict the filtered SSE from the statistics instead of filtering.
        const double scaled_distortion = get_scaled_filter_distortion(
            unit_stats_ptr, &rui->wienerns_info, num_feat, tap_qstep);
        distortion = AVMMAX(
            0, ROUND_POWER_OF_TWO((int64_t)scaled_distortion, 2 * tap_shift));
      } else {
        distortion = rsc->unit_errors[stat_slot];
      }
      distortion_none = unit_stats_ptr->real_sse;
    }

    const double cost_wienerns = RDCOST_DBL_WITH_NATIVE_BD_DIST(
        rsc->rdmult, bits_wienerns >> 4, distortion,
        rsc->cm->seq_params.bit_depth);
    const double cost_none = RDCOST_DBL_WITH_NATIVE_BD_DIST(
        rsc->rdmult, bits_none >> 4, distortion_none,
        rsc->cm->seq_params.bit_depth);

    const double cost_diff = cost_wienerns - cost_none;
    work_cost_array[stat_slot] = cost_diff;
    const int condn = cost_wienerns < cost_none;

    if (condn) {
      results.total_distortion += distortion;
      results.total_bits += bits_wienerns;
      results.utilization++;
      results.total_cost += cost_wienerns;
      unit_stats_ptr->weight = RU_ON_WEIGHT;

      if (fill_stat_distortion) {
        const double scaled_distortion = get_scaled_filter_distortion(
            unit_stats_ptr, &rui->wienerns_info, num_feat, tap_qstep);
        results.total_stat_distortion +=
            ROUND_POWER_OF_TWO((int64_t)scaled_distortion, 2 * tap_shift);
      }
    } else {
      results.total_distortion += distortion_none;
      results.total_bits += bits_none;
      results.total_cost += cost_none;
      unit_stats_ptr->weight = RU_OFF_WEIGHT;

      if (fill_stat_distortion) {
        results.total_stat_distortion += distortion_none;
      }
    }
    results.total_sse += distortion_none;
  }
  return results;
}

// Returns a reusable per-RU cost buffer for one of three concurrent users.
// Storage grows to a high-water mark for the restoration context and is freed
// when the context is destroyed.
static double *get_cost_buf(RestSearchCtxt *rsc, int slot, int dim) {
  assert(slot >= 0 && slot < 3);
  assert(dim > 0);
  if (rsc->cost_buf_dim < dim) {
    avm_free(rsc->cost_buf[0]);
    double *buf = (double *)avm_malloc((size_t)dim * 3 * sizeof(*buf));
    for (int i = 0; i < 3; ++i) {
      rsc->cost_buf[i] = buf + (size_t)i * dim;
    }
    rsc->cost_buf_dim = dim;
  }
  return rsc->cost_buf[slot];
}

// Returns the cost of using frame-level filters directly obtained from
// reference frames.
static double obtain_temp_pred_frame_filters_cost(RestSearchCtxt *rsc,
                                                  WienerNonsepInfo *filter) {
  assert(rsc->temporal_pred_flag);

  const int work_array_dim = (int)rsc->wienerns_stats->size;
  double *work_cost_array = get_cost_buf(rsc, 2, work_array_dim);
  RestorationUnitInfo rui;
  initialize_rui_for_nonsep_search(rsc, &rui);
  rui.restoration_type = RESTORE_WIENER_NONSEP;

  rui.wienerns_info = *filter;
  RdResults rd_results =
      update_cost_and_weights_wienerns(rsc, &rui, work_cost_array, 0, 0);

  double cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, rd_results.total_bits >> 4, rd_results.total_distortion,
      rsc->cm->seq_params.bit_depth);
  // cost += frame level infor cos, to be added;
  return cost;
}

// Optimizes frame-level filters for a given num_target_classes. Optimization
// progresses by weighting the stats of all RUs with RU_ON_WEIGHT and including
// all RUs when solving for the filters. Then fewer and fewer RUs are included
// to solve for filters more specialized on the included RUs. Once the reduction
// process is completed the overall best is determined and the relevant cost
// returned.
static double optimize_frame_filters_for_target_classes(
    RestSearchCtxt *rsc, WienerNonsepInfo *filter, int *best_utilization,
    double *best_cost_array, int use_stat_distortion) {
  const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
      rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);
  const int num_feat = nsfilter_params->ncoeffs;
  const int num_target_classes = filter->num_classes;
  WienerNonsepInfoBank bank = { 0 };
  WienerNonsepInfo tmp_filter = { 0 };
  tmp_filter.num_classes = num_target_classes;

  double fraction_rus_to_include[][2] = { { .9, .0 }, { .8, .0 }, { .7, .0 },
                                          { .6, .0 }, { .5, .0 }, { .4, .0 },
                                          { .3, .0 }, { .2, .0 }, { .1, 0 } };
  int num_ru_perc_to_try =
      (int)(sizeof(fraction_rus_to_include) / sizeof(*fraction_rus_to_include));
  int max_iterations = num_ru_perc_to_try + 2;
  if (rsc->lpf_sf->wienerns_fast_frame_filter_opt) {
    num_ru_perc_to_try = 0;
    max_iterations = 1;
  }
  const int solve_iterations = 1;
  double best_cost = DBL_MAX;

  RstUnitStats sum_stats;
  RestorationUnitInfo rui;
  initialize_rui_for_nonsep_search(rsc, &rui);
  rui.restoration_type = RESTORE_WIENER_NONSEP;

  const int work_array_dim = (int)rsc->wienerns_stats->size;
  double *work_cost_array = get_cost_buf(rsc, 2, work_array_dim);

  // First run is with the initial stats. Then we try to refine
  // num_ru_perc_to_try times. Then a final round to better optimize the best
  // filter.
  int cnt = 0;
  while (cnt < max_iterations) {
    ++cnt;
    RdResults rd_results = { 0 };
    for (int n = 0; n < solve_iterations; ++n) {
      if (!lfmt_weighted_sum_and_solve(rsc, &sum_stats, &tmp_filter,
                                       num_feat)) {
        weighted_sum_all_stats(rsc, &sum_stats, num_feat);
        assert(sum_stats.num_stats_classes == num_target_classes);
        solve_filters_from_stats_wienerns(rsc, &sum_stats, &tmp_filter);
      } else {
        assert(sum_stats.num_stats_classes == num_target_classes);
      }
      rui.wienerns_info = tmp_filter;
      RdResults iter_rd_results = update_cost_and_weights_wienerns(
          rsc, &rui, work_cost_array, 1, use_stat_distortion);
      if (iter_rd_results.total_distortion == rd_results.total_distortion &&
          iter_rd_results.total_bits == rd_results.total_bits)
        break;
      rd_results = iter_rd_results;
    }

    double cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
        rsc->rdmult, rd_results.total_bits >> 4, rd_results.total_distortion,
        rsc->cm->seq_params.bit_depth);
    initialize_bank_with_best_frame_filter_match(rsc, &tmp_filter, &bank, 1);
    int64_t filter_bits = 0;
    cost += calculate_frame_filters_cost(rsc, &bank, &tmp_filter, &filter_bits);

    if (cost < best_cost) {
      best_cost = cost;
      *best_utilization = rd_results.utilization;
      *filter = tmp_filter;
      for (int i = 0; i < work_array_dim; ++i)
        best_cost_array[i] = work_cost_array[i];
    } else {
      tmp_filter = *filter;
    }
    if (cnt <= num_ru_perc_to_try) {
      // Sorting will change the order in the arrays. Preserve data and ordering
      // in best_cost_array.
      for (int i = 0; i < work_array_dim; ++i)
        work_cost_array[i] = best_cost_array[i];
      qsort(work_cost_array, work_array_dim, sizeof(*work_cost_array),
            cost_compar);

      const int pnt = (int)round(fraction_rus_to_include[cnt - 1][0] *
                                 (work_array_dim - 1));
      const double max_cost_allowed = work_cost_array[pnt];

      int stat_slot = -1;
      VECTOR_FOR_EACH(rsc->wienerns_stats, unit_stats) {
        stat_slot++;
        RstUnitStats *unit_stats_ptr = (RstUnitStats *)(unit_stats.pointer);
        if (best_cost_array[stat_slot] < max_cost_allowed) {
          unit_stats_ptr->weight = RU_ON_WEIGHT;
        } else {
          unit_stats_ptr->weight = RU_OFF_WEIGHT;
        }
      }
    } else {
      // Recover the weights for the best filter.
      int stat_slot = -1;
      VECTOR_FOR_EACH(rsc->wienerns_stats, unit_stats) {
        stat_slot++;
        RstUnitStats *unit_stats_ptr = (RstUnitStats *)(unit_stats.pointer);
        unit_stats_ptr->weight =
            best_cost_array[stat_slot] < 0 ? RU_ON_WEIGHT : RU_OFF_WEIGHT;
      }
    }
  }

  if (*best_utilization == 0) {
    for (int c_id = 0; c_id < num_target_classes; ++c_id) {
      memset(nsfilter_taps(filter, c_id), 0,
             WIENERNS_TAPS_MAX * sizeof(*filter->allfiltertaps));
    }
  }
  return best_cost;
}

static AVM_INLINE void initialize_stat_weights(RestSearchCtxt *rsc) {
  VECTOR_FOR_EACH(rsc->wienerns_stats, unit_stats) {
    RstUnitStats *unit_stats_ptr = (RstUnitStats *)(unit_stats.pointer);
    unit_stats_ptr->weight = RU_ON_WEIGHT;
  }
}

#define USE_FINER_TILE 1

#if USE_FINER_TILE

// Uses finer_tile_search_wienerns() to fine-tune the frame-level filters over
// the RUs using them. Without this routine the frame-level filters are
// optimized with aggregate stats which do not incorporate rounding. This
// routine establishes fine-grain optimization that also accounts for rounding
// that follows the filtering process, i.e., the actual final distortion after
// rounding is used to guide the optimization.
static double optimize_frame_filters_with_rounding(
    RestSearchCtxt *rsc, WienerNonsepInfo *best_filter, double *cost_array) {
  const WienernsFilterParameters *nsfilter_params = get_wienerns_parameters(
      rsc->cm->quant_params.base_qindex, rsc->plane != AVM_PLANE_Y);

  Vector *current_unit_stack = rsc->unit_stack;
  Vector *current_unit_indices = rsc->unit_indices;
  rst_vector_clear(current_unit_indices);
  rst_vector_clear(current_unit_stack);

  WienerNonsepInfoBank tmp_bank = { 0 };
  initialize_bank_with_best_frame_filter_match(rsc, best_filter, &tmp_bank, 1);

  int cnt = 0;
  int stat_slot = -1;
  VECTOR_FOR_EACH(rsc->wienerns_stats, unit_stats) {
    stat_slot++;
    if (cost_array[stat_slot] >= 0) continue;

    cnt++;
    const RstUnitStats *unit_stat = (const RstUnitStats *)unit_stats.pointer;

    RstUnitSnapshot unit_snapshot;
    memset(&unit_snapshot, 0, sizeof(unit_snapshot));
    unit_snapshot.limits = unit_stat->limits;

    unit_snapshot.rest_unit_idx = stat_slot;
    unit_snapshot.ref_wienerns_bank = tmp_bank;
    avm_vector_push_back(current_unit_stack, &unit_snapshot);
    avm_vector_push_back(current_unit_indices, &stat_slot);
  }
  if (cnt == 0) return -1;

  RestorationUnitInfo rui;
  initialize_rui_for_nonsep_search(rsc, &rui);
  rui.restoration_type = RESTORE_WIENER_NONSEP;
  rui.wienerns_info = *best_filter;
  rui.wiener_class_id_restrict = -1;
  finer_tile_search_wienerns(rsc, NULL, &rsc->tile_rect, &rui, nsfilter_params,
                             1, &tmp_bank, ALL_WIENERNS_CLASSES, NULL);
  *best_filter = rui.wienerns_info;
  RdResults rd_results =
      update_cost_and_weights_wienerns(rsc, &rui, cost_array, 0, 0);
  initialize_bank_with_best_frame_filter_match(rsc, best_filter, &tmp_bank, 1);
  double cost = RDCOST_DBL_WITH_NATIVE_BD_DIST(
      rsc->rdmult, rd_results.total_bits >> 4, rd_results.total_distortion,
      rsc->cm->seq_params.bit_depth);
  int64_t filter_bits = 0;
  const double filter_cost =
      calculate_frame_filters_cost(rsc, &tmp_bank, best_filter, &filter_bits);
  cost += filter_cost;

  return cost;
}
#endif  // USE_FINER_TILE

// At the end of this routine all stats will be collapsed to one.
#define LFMT_CLASS_EVAL_MEM_BUDGET (384LL * 1024 * 1024)

typedef struct ClassCandidate {
  int target_classes;
  uint8_t map[WIENERNS_MAX_CLASSES];
} ClassCandidate;

typedef struct ClassEvalResult {
  double cost;
  int utilization;
  int valid;
  int num_ref_filters;
  WienerNonsepInfo filter;
  double *cost_array;
} ClassEvalResult;

typedef struct ClassEvalTask {
  RestSearchCtxt rsc;
  RestSearchCtxt *base;
  Vector stats;
  double *cost_buf;
  int64_t *unit_errors;
  uint16_t *stripe_buf;
  double *tmpbuf;
  int16_t *dict;
  uint16_t *dst_plane;
  YV12_BUFFER_CONFIG dst_cfg;
  int dim;
  int use_stat_distortion;
  int target_classes;
  ClassEvalResult *result;
} ClassEvalTask;

static void build_mapped_unit_stats(RstUnitStats *dst, const RstUnitStats *src,
                                    const uint8_t *map, int orig_classes,
                                    int target_classes, int num_feat) {
  memset(dst, 0, sizeof(*dst));
  dst->weight = src->weight;
  dst->real_sse = src->real_sse;
  dst->num_stats_classes = target_classes;
  dst->limits = src->limits;
  dst->ru_idx = src->ru_idx;
  dst->ru_idx_in_tile = src->ru_idx_in_tile;
  dst->plane = src->plane;
  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int stride_b = WIENERNS_TAPS_MAX;
  const int feat_A = num_feat * num_feat;
  for (int c = 0; c < orig_classes; ++c) {
    const int tc = map[c];
    assert(tc >= 0 && tc < target_classes);
    const int count = src->num_pixels_in_class[c];
    if (count == 0) continue;
    const double *src_A = src->A + c * stride_A;
    const double *src_b = src->b + c * stride_b;
    double *dst_A = dst->A + tc * stride_A;
    double *dst_b = dst->b + tc * stride_b;
    for (int i = 0; i < feat_A; ++i) dst_A[i] += src_A[i];
    for (int i = 0; i < num_feat; ++i) dst_b[i] += src_b[i];
    dst->num_pixels_in_class[tc] += count;
  }
}

static void class_eval_task_cleanup(ClassEvalTask *task) {
  if (task->stats.data != NULL) avm_vector_destroy(&task->stats);
  avm_free(task->cost_buf);
  avm_free(task->unit_errors);
  avm_free(task->stripe_buf);
  avm_free(task->tmpbuf);
  avm_free(task->dict);
  avm_free(task->dst_plane);
}

static int class_eval_task_init(RestSearchCtxt *base, ClassEvalTask *task,
                                const RstUnitStats *immutable,
                                const uint8_t *map, int orig_classes,
                                int target_classes, int num_units,
                                int num_feat, int use_stat_distortion,
                                ClassEvalResult *result) {
  memset(task, 0, sizeof(*task));
  task->base = base;
  task->dim = num_units;
  task->use_stat_distortion = use_stat_distortion;
  task->target_classes = target_classes;
  task->result = result;
  const int is_uv = base->plane != AVM_PLANE_Y;
  const int dst_stride = base->dst->strides[is_uv];
  const size_t dst_rows = (size_t)base->plane_height;
  if (avm_vector_setup(&task->stats, num_units, sizeof(RstUnitStats)) !=
          VECTOR_SUCCESS ||
      avm_vector_resize(&task->stats, num_units) != VECTOR_SUCCESS) {
    class_eval_task_cleanup(task);
    return 0;
  }
  task->cost_buf = avm_malloc((size_t)num_units * 3 * sizeof(double));
  task->unit_errors = avm_malloc((size_t)num_units * sizeof(int64_t));
  task->stripe_buf =
      avm_memalign(32, MAX_LRU_STRIPE_BUF_SIZE * sizeof(uint16_t));
  task->tmpbuf = avm_malloc(WIENERNS_TMPBUF_SIZE * sizeof(double));
  task->dict =
      avm_calloc((size_t)max_dictionary_size(0), sizeof(int16_t));
  task->dst_plane = avm_malloc(dst_rows * (size_t)dst_stride *
                               sizeof(uint16_t));
  result->cost_array = avm_malloc((size_t)num_units * sizeof(double));
  if (task->cost_buf == NULL || task->unit_errors == NULL ||
      task->stripe_buf == NULL || task->tmpbuf == NULL || task->dict == NULL ||
      task->dst_plane == NULL || result->cost_array == NULL) {
    avm_free(result->cost_array);
    result->cost_array = NULL;
    class_eval_task_cleanup(task);
    return 0;
  }
  RstUnitStats *dst_stats = (RstUnitStats *)task->stats.data;
  for (int u = 0; u < num_units; ++u) {
    build_mapped_unit_stats(&dst_stats[u], &immutable[u], map, orig_classes,
                            target_classes, num_feat);
  }

  RestSearchCtxt *c = &task->rsc;
  *c = *base;
  c->wienerns_stats = &task->stats;
  c->cost_buf[0] = task->cost_buf;
  c->cost_buf[1] = task->cost_buf + num_units;
  c->cost_buf[2] = task->cost_buf + 2 * num_units;
  c->cost_buf_dim = num_units;
  c->unit_errors = task->unit_errors;
  c->stripe_buf = task->stripe_buf;
  c->own_stripe_buf = NULL;
  c->wienerns_tmpbuf = task->tmpbuf;
  c->frame_filter_dictionary = task->dict;
  c->frame_filter_dictionary_stride = base->frame_filter_dictionary_stride;
  c->frame_filter_dictionary_ready = 0;
  c->num_ref_filters = base->num_ref_filters;
  c->lfmt_nthreads = 0;
  c->lfmt_workers = NULL;
  c->lfmt_scratch = NULL;
  c->lfmt_rlbs = NULL;
  c->lfmt_dgd = NULL;
  c->lfmt_dgd_alloc = NULL;
  c->lfmt_dgd_meta = NULL;
  c->lfmt_dgd_slot_plane = NULL;
  c->lfmt_stripe_bufs = NULL;
  c->lfmt_solve_tmpbuf = NULL;
  c->lfmt_pass_results = NULL;
  c->lfmt_pass_results_cap = 0;
  c->num_workers = 1;
  c->worker_stripe_bufs = NULL;
  c->tile_workers = NULL;
  c->num_tile_workers = 0;
  c->tile_results = NULL;
  c->tile_roster_start = NULL;
  c->tile_roster_work = NULL;
  c->tile_roster_cap = 0;
  c->tile_roster_valid = 0;
  c->tile_order = NULL;
  c->tile_order_cap = 0;
  c->dst = &task->dst_cfg;
  task->dst_cfg = *base->dst;
  task->dst_cfg.buffers[base->plane] = task->dst_plane;
  c->filter_src = NULL;
  c->filter_src_stride = 0;
  return 1;
}

static void class_eval_task_run(ClassEvalTask *task) {
  RestSearchCtxt *c = &task->rsc;
  ClassEvalResult *res = task->result;
  memset(&res->filter, 0, sizeof(res->filter));
  res->filter.num_classes = task->target_classes;
  res->filter.num_ref_filters = c->num_ref_filters;
  res->utilization = 0;
  res->cost = optimize_frame_filters_for_target_classes(
      c, &res->filter, &res->utilization, c->cost_buf[1],
      task->use_stat_distortion);
  memcpy(res->cost_array, c->cost_buf[1],
         (size_t)task->dim * sizeof(*res->cost_array));
  res->num_ref_filters = c->num_ref_filters;
  res->valid = 1;
}

static int class_eval_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  lfmt_boost_worker_qos();
  ClassEvalTask *task = (ClassEvalTask *)arg1;
  class_eval_task_run(task);
  return 1;
}

// Evaluates a set of class-count candidates from immutable statistics. Each
// candidate gets its own reduced statistics, weights, cost buffers and trial
// destination plane; up to a memory-bounded subset runs concurrently on the
// context's worker lanes while optimize_frame_filters_for_target_classes keeps
// its internal iteration order.
static int evaluate_class_candidates_mt(
    RestSearchCtxt *rsc, const RstUnitStats *immutable,
    const ClassCandidate *cands, const int *eval_idx, int num_eval,
    int orig_classes, int num_units, int num_feat, int use_stat_distortion,
    ClassEvalResult *results) {
  if (num_eval <= 0) return 1;
  const int is_uv = rsc->plane != AVM_PLANE_Y;
  const size_t dst_stride = (size_t)rsc->dst->strides[is_uv];
  const size_t per_task_bytes =
      (size_t)num_units * sizeof(RstUnitStats) +
      (size_t)rsc->plane_height * dst_stride * sizeof(uint16_t) +
      (size_t)num_units * 5 * sizeof(double) + 4096;
  int lanes = 1;
  if (rsc->lfmt_nthreads > 1 && rsc->lfmt_workers != NULL) {
    lanes = rsc->lfmt_nthreads;
  }
  int mem_active = 1;
  if (per_task_bytes > 0) {
    const int64_t cap = LFMT_CLASS_EVAL_MEM_BUDGET / (int64_t)per_task_bytes;
    mem_active = cap > 0 ? (int)cap : 1;
  }
  int max_active = AVMMIN(lanes, num_eval);
  if (mem_active < max_active) max_active = mem_active;
  if (max_active < 1) max_active = 1;
  if (max_active > MAX_NUM_THREADS) max_active = MAX_NUM_THREADS;

  ClassEvalTask *tasks =
      (ClassEvalTask *)avm_malloc((size_t)max_active * sizeof(*tasks));
  if (tasks == NULL) return 0;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  int base = 0;
  while (base < num_eval) {
    int batch = AVMMIN(max_active, num_eval - base);
    int ok = 1;
    for (int j = 0; j < batch; ++j) {
      const int ci = eval_idx[base + j];
      if (!class_eval_task_init(rsc, &tasks[j], immutable, cands[ci].map,
                                orig_classes, cands[ci].target_classes,
                                num_units, num_feat, use_stat_distortion,
                                &results[ci])) {
        for (int k = 0; k < j; ++k) class_eval_task_cleanup(&tasks[k]);
        ok = 0;
        break;
      }
    }
    if (!ok) {
      avm_free(tasks);
      return 0;
    }
    for (int j = 1; j < batch; ++j) {
      AVxWorker *const worker = &rsc->lfmt_workers[j - 1];
      worker->hook = class_eval_worker_hook;
      worker->data1 = &tasks[j];
      worker->data2 = NULL;
      av2_lfmt_launch(worker);
    }
    av2_lfmt_team_end();
    class_eval_task_run(&tasks[0]);
    for (int j = 1; j < batch; ++j) {
      AVxWorker *const worker = &rsc->lfmt_workers[j - 1];
      if (!winterface->sync(worker)) {
        assert(0 && "AV2_LFMT class eval worker failed");
      }
    }
    for (int j = 0; j < batch; ++j) class_eval_task_cleanup(&tasks[j]);
    base += batch;
  }
  avm_free(tasks);
  return 1;
}

static int build_class_candidates(RestSearchCtxt *rsc,
                                  int max_num_classes_allowed,
                                  ClassCandidate *cands) {
  static const int num_classes_to_try[] = { 16, 12, 8, 6, 4, 3, 2, 1 };
  const int num_try = sizeof(num_classes_to_try) / sizeof(*num_classes_to_try);
  const int orig_classes = rsc->num_stats_classes;
  uint8_t cur[WIENERNS_MAX_CLASSES] = { 0 };
  for (int c = 0; c < orig_classes; ++c) cur[c] = (uint8_t)c;
  int cur_n = orig_classes;
  int n = 0;
  for (int i = 0; i < num_try; ++i) {
    const int target = num_classes_to_try[i];
    if (target > max_num_classes_allowed) continue;
    ClassCandidate *cand = &cands[n];
    cand->target_classes = target;
    if (cur_n > target) {
      const uint8_t *conv = get_class_converter(rsc, cur_n, target);
      for (int c = 0; c < orig_classes; ++c) {
        cand->map[c] = conv[cur[c]];
      }
    } else {
      memcpy(cand->map, cur, (size_t)orig_classes);
    }
    memcpy(cur, cand->map, (size_t)orig_classes);
    cur_n = target;
    ++n;
  }
  return n;
}

static void find_optimal_num_classes_and_frame_filters(RestSearchCtxt *rsc) {
  AV2_COMMON *const cm = (AV2_COMMON *)rsc->cm;
  const int max_num_classes_allowed = max_num_classes(rsc->plane);

  WienerNonsepInfoBank tmp_bank = { 0 };  // Needed for filter rate calculation.
  WienerNonsepInfo tmp_filter = { 0 };    // Set all including bank ref to 0.
  WienerNonsepInfo best_filter;

  const int work_array_dim = (int)rsc->wienerns_stats->size;
  double *best_cost_array = get_cost_buf(rsc, 0, work_array_dim);
  double best_cost = DBL_MAX;
  int best_utilization = 0;
  int best_num_classes = -1;
  const int orig_num_stats_classes = rsc->num_stats_classes;
  initialize_stat_weights(rsc);
  rsc->temporal_pred_flag = 0;

  const int num_feat = get_wienerns_parameters(rsc->cm->quant_params.base_qindex,
                                               rsc->plane != AVM_PLANE_Y)
                           ->ncoeffs;
  const int num_units = (int)rsc->wienerns_stats->size;
  ClassCandidate cands[8];
  const int num_cands =
      build_class_candidates(rsc, max_num_classes_allowed, cands);
  ClassEvalResult results[8];
  memset(results, 0, sizeof(results));

  // Snapshot the initial statistics; all class counts are aggregated from
  // this immutable copy rather than successively collapsing in place.
  RstUnitStats *immutable = (RstUnitStats *)avm_malloc(
      (size_t)AVMMAX(num_units, 1) * sizeof(*immutable));
  if (immutable == NULL) {
    avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                       "Failed to snapshot restoration statistics");
  }
  if (num_units > 0) {
    memcpy(immutable, rsc->wienerns_stats->data,
           (size_t)num_units * sizeof(*immutable));
  }

  int stat_best_num_classes = -1;
  if (rsc->lpf_sf->wienerns_stat_class_search &&
      max_num_classes_allowed > 1 && num_units > 0) {
    int eval_idx[8];
    int num_eval = 0;
    for (int i = 0; i < num_cands; ++i) eval_idx[num_eval++] = i;
    if (!evaluate_class_candidates_mt(rsc, immutable, cands, eval_idx,
                                      num_eval, orig_num_stats_classes,
                                      num_units, num_feat, 1, results)) {
      avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                         "Failed to allocate class evaluation scratch");
    }
    double stat_best_cost = DBL_MAX;
    for (int i = 0; i < num_eval; ++i) {
      const ClassEvalResult *res = &results[eval_idx[i]];
      if (res->valid && res->cost < stat_best_cost) {
        stat_best_cost = res->cost;
        stat_best_num_classes = cands[eval_idx[i]].target_classes;
      }
    }
    for (int i = 0; i < num_cands; ++i) {
      avm_free(results[i].cost_array);
      results[i].cost_array = NULL;
      results[i].valid = 0;
    }
  }

  // Main filtering-based evaluation, restricted to the stat winner when a
  // statistics-domain class search was performed.
  int eval_idx[8];
  int num_eval = 0;
  for (int i = 0; i < num_cands; ++i) {
    if (stat_best_num_classes != -1 &&
        cands[i].target_classes != stat_best_num_classes)
      continue;
    eval_idx[num_eval++] = i;
  }
  if (num_units > 0) {
    if (!evaluate_class_candidates_mt(rsc, immutable, cands, eval_idx,
                                      num_eval, orig_num_stats_classes,
                                      num_units, num_feat, 0, results)) {
      avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                         "Failed to allocate class evaluation scratch");
    }
  } else {
    // Degenerate empty-statistics case: evaluate on the caller without data.
    for (int e = 0; e < num_eval; ++e) {
      const int i = eval_idx[e];
      results[i].filter.num_classes = cands[i].target_classes;
      results[i].cost = DBL_MAX;
      results[i].utilization = 0;
      results[i].valid = 1;
      results[i].num_ref_filters = rsc->num_ref_filters;
    }
  }
  for (int e = 0; e < num_eval; ++e) {
    const int i = eval_idx[e];
    const ClassEvalResult *res = &results[i];
    if (!res->valid) continue;
    if (best_num_classes == -1 || res->cost < best_cost) {
      best_cost = res->cost;
      best_utilization = res->utilization;
      best_num_classes = cands[i].target_classes;
      best_filter = res->filter;
      rsc->num_ref_filters = res->num_ref_filters;
      if (res->cost_array != NULL && work_array_dim > 0) {
        memcpy(best_cost_array, res->cost_array,
               (size_t)work_array_dim * sizeof(*best_cost_array));
      }
    }
  }
  assert(best_num_classes != -1);
  for (int i = 0; i < num_cands; ++i) {
    avm_free(results[i].cost_array);
    results[i].cost_array = NULL;
  }

  // Collapse the shared statistics to one class for subsequent passes.
  const ClassCandidate *one_class = NULL;
  for (int i = 0; i < num_cands; ++i) {
    if (cands[i].target_classes == 1) {
      one_class = &cands[i];
      break;
    }
  }
  assert(one_class != NULL);
  RstUnitStats *base_stats = (RstUnitStats *)rsc->wienerns_stats->data;
  for (int u = 0; u < num_units; ++u) {
    collapse_stats_to_target_classes(1, one_class->map, num_feat,
                                     &base_stats[u]);
  }
  avm_free(immutable);
  (void)best_utilization;

  rsc->num_filter_classes = best_num_classes;
  rsc->best_num_filter_classes = best_num_classes;

#if USE_FINER_TILE
  if (!rsc->lpf_sf->skip_wienerns_frame_filter_rounding) {
    tmp_filter = best_filter;
    const double tmp_cost = optimize_frame_filters_with_rounding(
        rsc, &best_filter, best_cost_array);
    if (tmp_cost >= 0 && tmp_cost < best_cost) {
      best_cost = tmp_cost;
    } else {
      best_filter = tmp_filter;
    }
  }
#endif  // USE_FINER_TILE
  assert(best_filter.num_classes == best_num_classes);
  initialize_bank_with_best_frame_filter_match(rsc, &best_filter, &tmp_bank, 1);

  int64_t filter_bits = 0;
  rsc->frame_filter_cost =
      calculate_frame_filters_cost(rsc, &tmp_bank, &best_filter, &filter_bits);

  int8_t best_ref_idx = -1;
  const int num_ref_frames =
      (frame_is_intra_only(rsc->cm) || frame_is_sframe(rsc->cm))
          ? 0
          : rsc->cm->ref_frames_info.num_total_refs;
  for (int ref_idx = 0; ref_idx < num_ref_frames; ref_idx++) {
    RestorationInfo rsi =
        get_ref_frame_buf(rsc->cm, ref_idx)->rst_info[rsc->plane];
    if (get_ref_frame_buf(rsc->cm, ref_idx)->is_restricted) continue;
    if (!rsi.frame_filters_on) {
      const int alternate_plane = alternate_ref_plane(rsc->plane);
      if (alternate_plane != -1) {
        rsi = get_ref_frame_buf(rsc->cm, ref_idx)->rst_info[alternate_plane];
      }
      if (!rsi.frame_filters_on) continue;
    }
    // cannot use BRU frame as bank, theoratically OK, but disable for now
    if (ref_idx == rsc->cm->bru.update_ref_idx) {
      continue;
    }
    rsc->temporal_pred_flag = 1;
    tmp_filter = rsi.frame_filters;
    rsc->num_filter_classes = tmp_filter.num_classes;

    double cost = obtain_temp_pred_frame_filters_cost(rsc, &tmp_filter);

    // Reset this bank to account for bits that signal the frame level filters.
    initialize_bank_with_best_frame_filter_match(rsc, &tmp_filter, &tmp_bank,
                                                 1);

    if (cost < best_cost) {
      best_cost = cost;
      best_ref_idx = ref_idx;
      best_filter = tmp_filter;
    }
  }

  best_num_classes = best_filter.num_classes;
  rsc->num_filter_classes = best_filter.num_classes;
  rsc->best_num_filter_classes = best_filter.num_classes;

  if (best_ref_idx >= 0) {
    rsc->temporal_pred_flag = 1;
    rsc->rst_ref_pic_idx = best_ref_idx;
    rsc->frame_filter_cost = 0;
    if (get_ref_frame_buf(rsc->cm, best_ref_idx) != NULL)
      assert(!get_ref_frame_buf(rsc->cm, best_ref_idx)->is_restricted);
  } else {
    rsc->temporal_pred_flag = 0;
  }

  rsc->frame_filters_total_cost = best_cost;
  av2_reset_wienerns_bank(&rsc->frame_filter_bank,
                          rsc->cm->quant_params.base_qindex, best_num_classes,
                          rsc->plane != AVM_PLANE_Y);

  for (int c_id = 0; c_id < best_num_classes; ++c_id) {
    // Park best filter in the bank, first slot.
    av2_add_to_wienerns_bank(&rsc->frame_filter_bank, &best_filter, c_id);
    rsc->frame_filter_bank.filter->match_indices[c_id] =
        best_filter.match_indices[c_id];
    assert(rsc->frame_filter_bank.bank_size_for_class[c_id] == 1);
  }

  rsc->frame_filters = best_filter;
}

static int rest_tiles_in_plane(const AV2_COMMON *cm, int plane) {
  return rest_tiles_in_rsi(&cm->rst_info[plane]);
}

// Set the value of number of units, for a given unit size.
void av2_reset_restoration_struct(AV2_COMMON *cm, RestorationInfo *rsi,
                                  int is_uv) {
  const int unit_size = rsi->restoration_unit_size;
  const int ss_y = is_uv && cm->seq_params.subsampling_y;
  AV2PixelRect tile_rect;
  TileInfo tile_info;
  rsi->vert_units_per_frame = 0;
  rsi->vert_stripes_per_frame = 0;
  for (int tr = 0; tr < cm->tiles.rows; ++tr) {
    av2_tile_init(&tile_info, cm, tr, 0);
    tile_rect = av2_get_tile_rect(&tile_info, cm, is_uv);
    const int tile_h = tile_rect.bottom - tile_rect.top;
    rsi->vert_units_per_tile[tr] =
        av2_lr_count_units_in_tile(unit_size, tile_h);
    rsi->vert_units_per_frame += rsi->vert_units_per_tile[tr];
    rsi->vert_stripes_per_frame += av2_lr_count_stripes_in_tile(tile_h, ss_y);
  }
  rsi->horz_units_per_frame = 0;
  for (int tc = 0; tc < cm->tiles.cols; ++tc) {
    av2_tile_init(&tile_info, cm, 0, tc);
    tile_rect = av2_get_tile_rect(&tile_info, cm, is_uv);
    const int tile_w = tile_rect.right - tile_rect.left;
    rsi->horz_units_per_tile[tc] =
        av2_lr_count_units_in_tile(unit_size, tile_w);
    rsi->horz_units_per_frame += rsi->horz_units_per_tile[tc];
  }
  const int nunits = rsi->horz_units_per_frame * rsi->vert_units_per_frame;
  if (nunits > rsi->nunits_alloc) {
    avm_free(rsi->unit_info);
    CHECK_MEM_ERROR(cm, rsi->unit_info,
                    (RestorationUnitInfo *)avm_memalign(
                        16, sizeof(*rsi->unit_info) * nunits));
    rsi->nunits_alloc = nunits;
  }
}

// Incorporates frame-level filters into the decision flow that compares
// RESTORE_WIENER_NONSEP and RESTORE_SWITCHABLE by replacing
// per-RU-specified filters (regular-RESTORE_WIENER_NONSEP) with
// frame-level-specified filters (frame-level-RESTORE_WIENER_NONSEP.)
//
// av2_pick_filter_restoration() proceeds by evaluating the cost of frame-level
// filters followed by regular-RESTORE_WIENER_NONSEP and RESTORE_SWITCHABLE with
// regular-RESTORE_WIENER_NONSEP. This routine decides whether the final mode
// should be frame-level-RESTORE_WIENER_NONSEP or RESTORE_SWITCHABLE with
// frame-level-RESTORE_WIENER_NONSEP.
static int replace_with_frame_filters(RestSearchCtxt *rsc, double *best_cost) {
  rsc->frame_filters_on = 1;
  rsc->num_filter_classes = rsc->best_num_filter_classes;

  // Update RESTORE_WIENER_NONSEP to use frame-level filters.
  rsc->num_wiener_nonsep = 0;
  double cost_again = search_rest_type(rsc, RESTORE_WIENER_NONSEP);
  if (rsc->num_wiener_nonsep) cost_again += rsc->frame_filter_cost;
  (void)cost_again;
  cost_again = rsc->frame_filters_total_cost;
  const int num_wiener_nonsep = rsc->num_wiener_nonsep;

  // Update RESTORE_SWITCHABLE to use frame-level filters.
  rsc->adjust_switchable_for_frame_filters = 1;
  rsc->num_wiener_nonsep = 0;
  double cost = search_rest_type(rsc, RESTORE_SWITCHABLE);
  if (rsc->num_wiener_nonsep) cost += rsc->frame_filter_cost;
  rsc->adjust_switchable_for_frame_filters = 0;

  int final_r = RESTORE_SWITCHABLE;
  if (cost > cost_again) {
    final_r = RESTORE_WIENER_NONSEP;
    rsc->num_wiener_nonsep = num_wiener_nonsep;
    cost = cost_again;
  }
  *best_cost = cost;
  return final_r;
}

typedef struct {
  RestorationType r_type;
  double cost;
  int ru_size;
  int8_t frame_filters_on;
  int8_t temp_pred_flag;
  int8_t temp_ref_idx;
} PlaneSearchBest;

static void search_restoration_type(AV2_COMMON *const cm, RestSearchCtxt *rsc,
                                    PlaneSearchBest *best,
                                    RestorationType r_type,
                                    WienerNonsepInfoBank *frame_filter_dict,
                                    double *frame_filter_cost) {
  const uint8_t lr_disable_mask =
      rsc->cm->features.lr_tools_disable_mask[rsc->plane != AVM_PLANE_Y];
  const bool frame_filters_configured =
      (lr_disable_mask & (1 << RESTORE_WIENER_NONSEP)) ? 0 : 1;

  gather_stats_rest_type(rsc, r_type);

  if (r_type == RESTORE_WIENER_NONSEP) {
    rsc->num_filter_classes = default_num_classes(rsc->plane);
  }

  if (r_type == RESTORE_WIENER_NONSEP && !rsc->cm->bru.enabled &&
      frame_filters_configured) {
    // Find RDO-num_classes and frame-level filters. After this call
    // multiclass stats collapse to a single class. If that is not
    // desired make a copy of stats.
    rsc->frame_filters_on = 1;

    find_optimal_num_classes_and_frame_filters(rsc);

    // Store for later copy into SWITCHABLE.
    *frame_filter_dict = rsc->frame_filter_bank;
    *frame_filter_cost = rsc->frame_filter_cost;
  }

  if (r_type == RESTORE_SWITCHABLE && !rsc->cm->bru.enabled &&
      frame_filters_configured) {
    assert(RESTORE_WIENER_NONSEP < RESTORE_SWITCHABLE);
    rsc->frame_filter_bank = *frame_filter_dict;
    rsc->frame_filter_cost = *frame_filter_cost;
  }

  rsc->frame_filters_on = 0;
  rsc->num_filter_classes = 1;
  if (r_type == RESTORE_WIENER_NONSEP || r_type == RESTORE_SWITCHABLE) {
    rsc->num_wiener_nonsep = 0;
  }

  double cost = search_rest_type(rsc, r_type);
  if (rsc->lc_sf->use_less_lr && r_type == RESTORE_NONE && cost < DBL_MAX) {
    cost *= 0.97;
  }
  int real_r_type = r_type;
  if (r_type == RESTORE_SWITCHABLE && !rsc->cm->bru.enabled &&
      frame_filters_configured && cost > rsc->frame_filters_total_cost &&
      best->cost > rsc->frame_filters_total_cost) {
    real_r_type = replace_with_frame_filters(rsc, &cost);
  }
  assert(RESTORE_PC_WIENER < RESTORE_WIENER_NONSEP);
  if (r_type == RESTORE_PC_WIENER && frame_filters_configured) {
    rsc->classification_is_buffered = 1;  // Buffer is set.
  }
  int invalid_result = 0;
  if (r_type == RESTORE_PC_WIENER && rsc->plane != AVM_PLANE_Y) {
    invalid_result = 1;
    assert(cost >= best->cost);
  }
  const int found_best = cost < best->cost && !invalid_result;
  if (found_best) {
    const RestorationInfo *rsi = rsc_const_rsi(rsc);

    best->cost = cost;
    best->r_type = real_r_type;
    best->ru_size = rsi->restoration_unit_size;
    if (frame_filters_configured) {
      best->frame_filters_on = rsc->frame_filters_on;
      if (rsc->frame_filters_on) {
        best->temp_pred_flag = rsc->temporal_pred_flag;
        best->temp_ref_idx = rsc->rst_ref_pic_idx;
      } else {
        best->temp_pred_flag = 0;
        best->temp_ref_idx = -1;
      }
    }
  }
  if (!frame_filters_configured) {
    assert(best->temp_ref_idx == -1);
    assert(best->temp_pred_flag == 0);
    assert(best->frame_filters_on == 0);
  }
}

static void search_unit_size(AV2_COMMON *const cm, RestSearchCtxt *rsc,
                             PlaneSearchBest *best, int ru_size) {
  RestorationInfo *rsi = rsc_rsi(rsc);

  assert(rsc->adjust_switchable_for_frame_filters == 0);
  rst_vector_clear(rsc->wienerns_stats);
  rsi->restoration_unit_size = ru_size;
  av2_reset_restoration_struct(cm, rsi, rsc->plane != AVM_PLANE_Y);

  const int ru_count = rest_tiles_in_rsi(rsi);
  const RestorationType r_types =
      (ru_count > 1) ? RESTORE_TYPES : RESTORE_SWITCHABLE_TYPES;
  const uint8_t lr_disable_mask =
      rsc->cm->features.lr_tools_disable_mask[rsc->plane != AVM_PLANE_Y];
  WienerNonsepInfoBank frame_filter_dict;
  double frame_filter_cost = DBL_MAX;
  for (RestorationType r_type = 0; r_type < r_types; ++r_type) {
    // Need classification and related stats. Run search_pc_wiener_visitor
    // without any filtering. (Follow pcwiener_disabled.)
    if ((r_type != RESTORE_PC_WIENER) && (lr_disable_mask & (1 << r_type))) {
      continue;
    }
    search_restoration_type(cm, rsc, best, r_type, &frame_filter_dict,
                            &frame_filter_cost);
  }
  rsc->classification_is_buffered = 0;  // Buffer is consumed.
  rsc->frame_filters_on = best->frame_filters_on;
  rsc->temporal_pred_flag = best->temp_pred_flag;
  rsc->rst_ref_pic_idx = best->temp_ref_idx;
}

// Banded construction of the ordinary (nonvirtual) chroma luma guide. Each
// band computes phase-aligned output rows [row0, row1) directly from the true
// source luma rows, using the same downsampling math as the serial helper.
// Source luma remains read-only here, so bands can run concurrently; the caller
// replicates the outer borders once after joining and before constructing the
// virtual-line guide (which mutates and restores the source frame).
#define LFMT_GUIDE_MIN_PIXELS_PER_WORKER (16 * 1024)

static void lfmt_ds_luma_band(const uint16_t *src, int src_stride,
                              uint16_t *dst, int dst_stride, int ds_type,
                              int row0, int row1, int width_uv, int ss_x,
                              int ss_y) {
  if (ss_x && ss_y) {
    if (ds_type == 1) {
      for (int r = row0; r < row1; ++r) {
        for (int c = 0; c < width_uv; ++c) {
          dst[r * dst_stride + c] =
              (src[2 * r * src_stride + 2 * c] +
               src[(2 * r + 1) * src_stride + 2 * c]) >> 1;
        }
      }
    } else if (ds_type == 2) {
      for (int r = row0; r < row1; ++r) {
        for (int c = 0; c < width_uv; ++c) {
          dst[r * dst_stride + c] =
              src[(1 + ss_y) * r * src_stride + (1 + ss_x) * c];
        }
      }
    } else {
      for (int r = row0; r < row1; ++r) {
        for (int c = 0; c < width_uv; ++c) {
          dst[r * dst_stride + c] =
              (src[2 * r * src_stride + 2 * c] +
               src[2 * r * src_stride + 2 * c + 1] +
               src[(2 * r + 1) * src_stride + 2 * c] +
               src[(2 * r + 1) * src_stride + 2 * c + 1]) >> 2;
        }
      }
    }
  } else {
    for (int r = row0; r < row1; ++r) {
      for (int c = 0; c < width_uv; ++c) {
        dst[r * dst_stride + c] =
            src[(1 + ss_y) * r * src_stride + (1 + ss_x) * c];
      }
    }
  }
}

typedef struct LfmtGuideJob {
  const uint16_t *src;
  int src_stride;
  uint16_t *dst;
  int dst_stride;
  int width_uv;
  int height_uv;
  int ds_type;
  int ss_x;
  int ss_y;
  int active;
} LfmtGuideJob;

typedef struct LfmtGuideCtx {
  LfmtGuideJob *job;
  int worker_idx;
} LfmtGuideCtx;

static int lfmt_guide_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  lfmt_boost_worker_qos();
  LfmtGuideCtx *ctx = (LfmtGuideCtx *)arg1;
  LfmtGuideJob *job = ctx->job;
  const int idx = ctx->worker_idx;
  const int row0 = (int)(((int64_t)job->height_uv * idx) / job->active);
  const int row1 = (int)(((int64_t)job->height_uv * (idx + 1)) /
                         job->active);
  if (row0 < row1) {
    lfmt_ds_luma_band(job->src, job->src_stride, job->dst, job->dst_stride,
                      job->ds_type, row0, row1, job->width_uv, job->ss_x,
                      job->ss_y);
  }
  return 1;
}

// Materializes the downsampled luma guides used by chroma restoration. Only
// chroma search reads these (luma statistics and filtering are independent of
// the cross-component luma guide), so non-monochrome pictures defer the two
// full-plane copies until a chroma plane actually reaches restoration search.
typedef struct ChromaGuides {
  uint16_t *luma_stat_buf;
  uint16_t *luma_buf;
  const uint16_t *luma_stat;
  const uint16_t *luma;
  int luma_stride;
  int valid;
} ChromaGuides;

// Materializes the downsampled luma guides once for all concurrent chroma
// restoration searches.
static void prepare_chroma_guides_shared(AV2_COMMON *cm, int lfmt_nthreads,
                                         AVxWorker *lfmt_workers,
                                         ChromaGuides *g) {
  if (g->valid || cm->seq_params.monochrome) return;
  const YV12_BUFFER_CONFIG *dgd = &cm->cur_frame->buf;
  const int width_uv = dgd->widths[AVM_PLANE_U];
  const int height_uv = dgd->heights[AVM_PLANE_U];
  const int ns_luma_stride = width_uv + 2 * WIENERNS_UV_BRD;
  uint16_t *luma = NULL;
  uint16_t *luma_virtual = NULL;
  int active = 0;
  if (lfmt_nthreads > 1 && lfmt_workers != NULL) {
    const int64_t pixels = (int64_t)width_uv * height_uv;
    int want =
        (int)((pixels + LFMT_GUIDE_MIN_PIXELS_PER_WORKER - 1) /
              LFMT_GUIDE_MIN_PIXELS_PER_WORKER);
    if (want < 1) want = 1;
    if (want > lfmt_nthreads) want = lfmt_nthreads;
    if (want > height_uv) want = height_uv;
    if (want > 1) active = want;
  }
  if (active > 1) {
    const AVxWorkerInterface *const winterface = avm_get_worker_interface();
    uint16_t *ext_luma = NULL;
    CHECK_MEM_ERROR(cm, ext_luma,
                    avm_memalign(16, sizeof(uint16_t) *
                                          (width_uv + 2 * WIENERNS_UV_BRD) *
                                          (height_uv + 2 * WIENERNS_UV_BRD)));
    luma = ext_luma + WIENERNS_UV_BRD * ns_luma_stride + WIENERNS_UV_BRD;
    LfmtGuideJob job;
    job.src = dgd->buffers[AVM_PLANE_Y];
    job.src_stride = dgd->strides[AVM_PLANE_Y];
    job.dst = luma;
    job.dst_stride = ns_luma_stride;
    job.width_uv = width_uv;
    job.height_uv = height_uv;
    job.ds_type = cm->seq_params.cfl_ds_filter_index;
    job.ss_x = cm->seq_params.subsampling_x;
    job.ss_y = cm->seq_params.subsampling_y;
    job.active = active;
    LfmtGuideCtx ctx[MAX_NUM_THREADS];
    for (int i = 0; i < active; ++i) {
      ctx[i].job = &job;
      ctx[i].worker_idx = i;
    }
    for (int i = 1; i < active; ++i) {
      AVxWorker *const worker = &lfmt_workers[i - 1];
      worker->hook = lfmt_guide_worker_hook;
      worker->data1 = &ctx[i];
      worker->data2 = NULL;
      av2_lfmt_launch(worker);
    }
    av2_lfmt_team_end();
    lfmt_guide_worker_hook(&ctx[0], NULL);
    for (int i = 1; i < active; ++i) {
      AVxWorker *const worker = &lfmt_workers[i - 1];
      if (!winterface->sync(worker)) {
        assert(0 && "AV2_LFMT worker failed");
      }
    }
    avm_extend_plane_high(luma, ns_luma_stride, width_uv, height_uv,
                          WIENERNS_UV_BRD, WIENERNS_UV_BRD, WIENERNS_UV_BRD,
                          WIENERNS_UV_BRD);
    g->luma_stat_buf = ext_luma;
    g->luma_stat = luma;
  } else {
    g->luma_stat_buf = wienerns_copy_luma_highbd(
        cm, dgd->buffers[AVM_PLANE_Y], dgd->strides[AVM_PLANE_Y], &luma,
        height_uv, width_uv, WIENERNS_UV_BRD, ns_luma_stride);
    g->luma_stat = luma;
  }
  // Join before virtual-line construction, which mutates and restores dgd.
  g->luma_buf = wienerns_copy_luma_with_virtual_lines(cm, &luma_virtual);
  g->luma = luma_virtual;
  g->luma_stride = ns_luma_stride;
  g->valid = 1;
}

static void free_chroma_guides(ChromaGuides *g) {
  if (g->luma_stat_buf != NULL) avm_free(g->luma_stat_buf);
  if (g->luma_buf != NULL) avm_free(g->luma_buf);
  memset(g, 0, sizeof(*g));
}

static void materialize_chroma_guides(AV2_COMMON *cm, RestSearchCtxt *rsc) {
  if (cm->seq_params.monochrome || rsc->luma_stat_buf != NULL) return;
  ChromaGuides g;
  memset(&g, 0, sizeof(g));
  prepare_chroma_guides_shared(cm, rsc->lfmt_nthreads, rsc->lfmt_workers, &g);
  if (!g.valid) return;
  rsc->luma_stat_buf = g.luma_stat_buf;
  rsc->luma_stat = g.luma_stat;
  rsc->luma_buf = g.luma_buf;
  rsc->luma = g.luma;
  rsc->luma_stride = g.luma_stride;
}

static void search_plane_restoration(AV2_COMP *const cpi, RestSearchCtxt *rsc,
                                     int plane) {
  AV2_COMMON *const cm = &cpi->common;
  RestorationInfo *rsi = &cm->rst_info[plane];
  const LOOP_FILTER_SPEED_FEATURES *const sf = rsc->lpf_sf;

  init_rsc(rsc, plane);

  // disable search
  const bool frame_inactive =
      cm->current_frame.frame_type != KEY_FRAME && cm->bru.frame_inactive_flag;
  if (frame_inactive || (sf->disable_loop_restoration_chroma &&
                         (plane == AVM_PLANE_U || plane == AVM_PLANE_V))) {
    finalize_frame_and_unit_info(RESTORE_NONE, rsi, rsc);
    return;
  }

  const int lr_plane = plane == AVM_PLANE_Y ? AVM_PLANE_Y : AVM_PLANE_U;
  const uint8_t lr_bit = (uint8_t)(1u << lr_plane);
  if (!(rsc->lr_rates_plane_mask & lr_bit)) {
    av2_fill_lr_rates(&cpi->td.mb.mode_costs, cpi->td.mb.e_mbd.tile_ctx,
                      lr_plane);
    rsc->lr_rates_plane_mask |= lr_bit;
  }

  if (plane != AVM_PLANE_Y) materialize_chroma_guides(&cpi->common, rsc);

  avm_extend_plane_high(rsc->dgd_buffer, rsc->dgd_stride, rsc->plane_width,
                        rsc->plane_height, RESTORATION_BORDER_VERT,
                        RESTORATION_BORDER_HORZ, RESTORATION_BORDER_VERT,
                        RESTORATION_BORDER_HORZ);

  int min_ru_size = rsi->min_restoration_unit_size;
  int max_ru_size = rsi->max_restoration_unit_size;
  // Trim the RU-size search window by pyramid level: drop the largest at
  // level >= reduce_lr_unit_size_drop_high_level, and also drop the smallest
  // at level >= 5 when drop_low is set.
  if (sf->reduce_lr_unit_size_by_pyr) {
    int level = rsc->cm->current_frame.pyramid_level;
    int drop_high = level >= sf->reduce_lr_unit_size_drop_high_level;
    int drop_low = (sf->reduce_lr_unit_size_by_pyr_drop_low && level >= 5);
    int hi_unit_size = max_ru_size >> drop_high;
    int lo_unit_size = min_ru_size << drop_low;
    hi_unit_size = AVMMAX(hi_unit_size, min_ru_size);
    if (lo_unit_size > hi_unit_size) lo_unit_size = min_ru_size;
    min_ru_size = lo_unit_size;
    max_ru_size = hi_unit_size;
  }

  PlaneSearchBest best = { .r_type = RESTORE_NONE,
                           .cost = DBL_MAX,
                           .ru_size = min_ru_size,
                           .frame_filters_on = 0,
                           .temp_pred_flag = 0,
                           .temp_ref_idx = -1 };
  for (int ru_size = min_ru_size; ru_size <= max_ru_size; ru_size <<= 1) {
    // ru_size can be not smaller than stripe size, this process could only be
    // triggered for 422 coding.
    if (plane != AVM_PLANE_Y &&
        ru_size < (64 >> rsc->cm->seq_params.subsampling_y)) {
      continue;
    }
    // chroma planes share ru size
    if (plane == AVM_PLANE_V &&
        ru_size != rsc->cm->rst_info[AVM_PLANE_U].restoration_unit_size) {
      continue;
    }

    search_unit_size(cm, rsc, &best, ru_size);

    if (rsi->restoration_unit_size == min_ru_size ||
        rsi->restoration_unit_size == best.ru_size) {
      finalize_frame_and_unit_info(best.r_type, rsi, rsc);
    }
  }
  assert(IMPLIES(cm->features.lr_tools_count[plane] < 2,
                 rsi->frame_restoration_type != RESTORE_SWITCHABLE));
  rsi->restoration_unit_size = best.ru_size;
  av2_reset_restoration_struct(cm, rsi, plane != AVM_PLANE_Y);
  int ru_num = rest_tiles_in_plane(cm, plane != AVM_PLANE_Y);
  adjust_frame_rtype(rsi, ru_num, rsc, &cpi->oxcf.tool_cfg);
}

static void free_stats_scratch(LrSearchBufs *bufs) {
  avm_free(bufs->stats_scratch);
  bufs->stats_scratch = NULL;
  bufs->num_stats_scratch = 0;
}

static void free_worker_stripe_bufs(LrSearchBufs *bufs) {
  avm_free(bufs->worker_stripe_bufs);
  bufs->worker_stripe_bufs = NULL;
  bufs->num_worker_stripe_bufs = 0;
}

static void free_tile_workers(LrSearchBufs *bufs) {
  for (int i = 0; i < bufs->num_tile_workers; ++i) {
    RdTileWorker *tw = &bufs->tile_workers[i];
    avm_vector_destroy(&tw->unit_stack);
    avm_vector_destroy(&tw->unit_indices);
    avm_free(tw->wienerns_tmpbuf);
  }
  avm_free(bufs->tile_workers);
  bufs->tile_workers = NULL;
  bufs->num_tile_workers = 0;
}

static void free_tile_results(LrSearchBufs *bufs) {
  avm_free(bufs->tile_results);
  bufs->tile_results = NULL;
  bufs->num_tile_results = 0;
}

static void free_lr_search_buf_contents(LrSearchBufs *bufs) {
  free_stats_scratch(bufs);
  free_worker_stripe_bufs(bufs);
  free_tile_workers(bufs);
  free_tile_results(bufs);
}

void av2_free_lr_search_bufs(AV2_COMP *cpi) {
  if (cpi->lr_search_bufs == NULL) return;
  free_lr_search_buf_contents(cpi->lr_search_bufs);
  avm_free(cpi->lr_search_bufs);
  cpi->lr_search_bufs = NULL;
}

// Returns the scratch buffers kept in cpi, made larger if needed for
// num_workers threads and num_tiles RU-tiles.
static const LrSearchBufs *get_lr_search_bufs(AV2_COMP *cpi, int num_workers,
                                              int num_tile_workers,
                                              int num_tiles) {
  AV2_COMMON *const cm = &cpi->common;
  if (cpi->lr_search_bufs == NULL) {
    CHECK_MEM_ERROR(cm, cpi->lr_search_bufs,
                    avm_calloc(1, sizeof(*cpi->lr_search_bufs)));
  }
  LrSearchBufs *bufs = cpi->lr_search_bufs;
  if (!bufs->complete) free_lr_search_buf_contents(bufs);
  bufs->complete = 0;

  const int num_stats_scratch = AVMMAX(num_workers, 1);
  if (bufs->num_stats_scratch < num_stats_scratch) {
    free_stats_scratch(bufs);
    CHECK_MEM_ERROR(
        cm, bufs->stats_scratch,
        avm_memalign(32, num_stats_scratch * sizeof(*bufs->stats_scratch)));
    bufs->num_stats_scratch = num_stats_scratch;
  }

  if (num_workers > 1 && bufs->num_worker_stripe_bufs < num_workers) {
    free_worker_stripe_bufs(bufs);
    CHECK_MEM_ERROR(
        cm, bufs->worker_stripe_bufs,
        avm_memalign(32, (size_t)num_workers * LR_STRIPE_BUF_STRIDE *
                             sizeof(*bufs->worker_stripe_bufs)));
    bufs->num_worker_stripe_bufs = num_workers;
  }

  if (num_tile_workers <= 1) {
    bufs->complete = 1;
    return bufs;
  }

  if (bufs->num_tile_results < num_tiles) {
    free_tile_results(bufs);
    CHECK_MEM_ERROR(cm, bufs->tile_results,
                    avm_calloc(num_tiles, sizeof(*bufs->tile_results)));
    bufs->num_tile_results = num_tiles;
  }

  if (bufs->num_tile_workers < num_tile_workers) {
    free_tile_workers(bufs);
    CHECK_MEM_ERROR(cm, bufs->tile_workers,
                    avm_calloc(num_tile_workers, sizeof(*bufs->tile_workers)));
    bufs->num_tile_workers = num_tile_workers;
    for (int i = 0; i < num_tile_workers; ++i) {
      RdTileWorker *tw = &bufs->tile_workers[i];
      if (avm_vector_setup(&tw->unit_stack, /*capacity=*/1,
                           /*element_size=*/sizeof(struct RstUnitSnapshot)) !=
              VECTOR_SUCCESS ||
          avm_vector_setup(&tw->unit_indices, /*capacity=*/1,
                           /*element_size=*/sizeof(int)) != VECTOR_SUCCESS) {
        avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                           "Failed to set up the LR tile worker vectors");
      }
      CHECK_MEM_ERROR(
          cm, tw->wienerns_tmpbuf,
          avm_malloc(WIENERNS_TMPBUF_SIZE * sizeof(*tw->wienerns_tmpbuf)));
    }
  }
  // The stripe buffers may have been made again, so point at them each time.
  for (int i = 0; i < num_tile_workers; ++i)
    bufs->tile_workers[i].stripe_buf =
        bufs->worker_stripe_bufs + (size_t)i * LR_STRIPE_BUF_STRIDE;
  bufs->complete = 1;
  return bufs;
}

static RestSearchCtxt *alloc_rst_search_context_ex(
    AV2_COMP *const cpi, const YV12_BUFFER_CONFIG *src, int max_ru_count,
    int lfmt_nthreads, AVxWorker *lfmt_workers, int use_coding_workers) {
  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCK *const x = &cpi->td.mb;
  RestUnitSearchInfo *rusi;
  // If the restoration unit dimensions are not multiples of
  // rsi->restoration_unit_size then some elements of the rusi array may be
  // left uninitialised when we reach copy_unit_info(...). This is not a
  // problem, as these elements are ignored later, but in order to quiet
  // Valgrind's warnings we initialise the array below.
  CHECK_MEM_ERROR(cm, rusi, avm_calloc(max_ru_count, sizeof(*rusi)));

  // Bound every per-RU vector by the largest possible unit count for this
  // frame so searches do not repeatedly reallocate and copy their storage.
  // Snapshot entries are large (each embeds a filter bank), so reserve only
  // a bounded prefix for them; ordinary growth checks remain in place.
  const size_t ru_capacity = max_ru_count > 0 ? (size_t)max_ru_count : 1;
  const size_t snapshot_capacity = AVMMIN(ru_capacity, (size_t)64);
  Vector *unit_stack;
  CHECK_MEM_ERROR(cm, unit_stack, avm_memalign(16, sizeof(*unit_stack)));
  avm_vector_setup(unit_stack, snapshot_capacity,
                   /*element_size=*/sizeof(struct RstUnitSnapshot));

  Vector *unit_indices;
  CHECK_MEM_ERROR(cm, unit_indices, avm_memalign(16, sizeof(*unit_indices)));
  avm_vector_setup(unit_indices, ru_capacity, /*element_size=*/sizeof(int));

  Vector *unit_offsets;
  CHECK_MEM_ERROR(cm, unit_offsets, avm_memalign(16, sizeof(*unit_offsets)));
  avm_vector_setup(unit_offsets, ru_capacity, /*element_size=*/sizeof(int));

  Vector *wienerns_stats;
  CHECK_MEM_ERROR(cm, wienerns_stats,
                  avm_memalign(16, sizeof(*wienerns_stats)));
  avm_vector_setup(wienerns_stats, ru_capacity,
                   /*element_size=*/sizeof(struct RstUnitStats));

  RestorationLineBuffers *rlbs = NULL;
  av2_alloc_restoration_line_buffers(cm, &rlbs);

  double *wienerns_tmpbuf;
  CHECK_MEM_ERROR(cm, wienerns_tmpbuf,
                  avm_malloc(WIENERNS_TMPBUF_SIZE * sizeof(*wienerns_tmpbuf)));

  RestSearchCtxt *rsc;
  CHECK_MEM_ERROR(cm, rsc, avm_malloc(sizeof(*rsc)));
  rsc->src = src;
  rsc->dst = &cpi->trial_frame_rst;
  rsc->cm = cm;
  rsc->x = x;
  rsc->plane = AVM_PLANE_Y;
  rsc->plane_width = 0;
  rsc->plane_height = 0;
  rsc->rdmult = cpi->rd.RDMULT;
  rsc->rsi_override = NULL;
  rsc->owns_luma_buffers = 1;
  rsc->rusi = rusi;
  rsc->lr_rates_plane_mask = 0;
  rsc->lpf_sf = &cpi->sf.lpf_sf;
  rsc->lc_sf = &cpi->sf.lc_sf;
  rsc->wienerns_stats = wienerns_stats;
  rsc->luma = NULL;
  rsc->luma_buf = NULL;
  rsc->luma_stat = NULL;
  rsc->luma_stat_buf = NULL;
  rsc->luma_stride = 0;
  rsc->rlbs = rlbs;
  rsc->wienerns_tmpbuf = wienerns_tmpbuf;
  rsc->unit_stack = unit_stack;
  rsc->unit_indices = unit_indices;
  rsc->unit_offsets = unit_offsets;

  rsc->lfmt_nthreads = 0;
  rsc->lfmt_workers = NULL;
  rsc->lfmt_scratch = NULL;
  rsc->lfmt_scratch_stride = 0;
  rsc->lfmt_rlbs = NULL;
  rsc->lfmt_units = NULL;
  rsc->lfmt_units_cap = 0;
  rsc->lfmt_num_units = 0;
  rsc->lfmt_gather_spans = NULL;
  rsc->lfmt_gather_spans_cap = 0;
  rsc->lfmt_cost_prefix = NULL;
  rsc->lfmt_cost_prefix_cap = 0;
  rsc->lfmt_cost_prefix_valid = 0;
  rsc->lfmt_cost_prefix_plane = -1;
  rsc->lfmt_cost_prefix_width = 0;
  rsc->lfmt_cost_prefix_height = 0;
  rsc->lfmt_cost_prefix_units = 0;
  rsc->lfmt_cost_prefix_num_feat = 0;
  rsc->lfmt_cost_unit_results = NULL;
  rsc->lfmt_cost_results_cap = 0;
  rsc->lfmt_dgd = NULL;
  rsc->lfmt_dgd_alloc = NULL;
  rsc->lfmt_dgd_meta = NULL;
  rsc->lfmt_dgd_alloc_size = 0;
  rsc->lfmt_dgd_alloc_slots = 0;
  rsc->lfmt_dgd_slot_plane = NULL;
  rsc->lfmt_solve_tmpbuf = NULL;
  rsc->lfmt_solve_tmpbuf_stride = 0;
  rsc->filter_src = NULL;
  rsc->filter_src_stride = 0;
  for (int i = 0; i < 3; ++i) rsc->cost_buf[i] = NULL;
  rsc->cost_buf_dim = 0;
  rsc->lfmt_stripe_block = NULL;
  rsc->lfmt_stripe_bufs = NULL;
  rsc->own_stripe_buf = NULL;
  rsc->owns_stats_scratch = 1;
  rsc->lfmt_pass_results = NULL;
  rsc->lfmt_pass_results_cap = 0;
  rsc->tile_roster_start = NULL;
  rsc->tile_roster_work = NULL;
  rsc->tile_roster_cap = 0;
  rsc->tile_roster_valid = 0;
  rsc->tile_roster_plane = -1;
  rsc->tile_roster_unit_size = 0;
  rsc->tile_roster_tiles = 0;
  rsc->tile_order = NULL;
  rsc->tile_order_cap = 0;
  rsc->frame_filter_dictionary = NULL;
  rsc->frame_filter_dictionary_stride = 0;
  rsc->num_ref_filters = 0;
  rsc->frame_filter_dictionary_ready = 0;

  if (!cm->translation_done) translate_pcwiener_filters_to_wienerns(cm);
  int16_t *ff_dict = NULL;
  CHECK_MEM_ERROR(cm, ff_dict,
                  avm_calloc(max_dictionary_size(0), sizeof(*ff_dict)));
  rsc->frame_filter_dictionary = ff_dict;
  rsc->frame_filter_dictionary_stride =
      cm->frame_filter_dictionary_stride > 0
          ? cm->frame_filter_dictionary_stride
          : MAX_NUM_DICTIONARY_TAPS;

  const int stats_scratch_workers =
      (use_coding_workers && cpi->sf.lpf_sf.enable_lr_mt)
          ? AVMMAX(cpi->mt_info.num_workers, 1)
          : 1;
  CHECK_MEM_ERROR(cm, rsc->stats_scratch,
                  avm_memalign(32, (size_t)stats_scratch_workers *
                                       sizeof(*rsc->stats_scratch)));
  CHECK_MEM_ERROR(cm, rsc->own_stripe_buf,
                  avm_memalign(32, MAX_LRU_STRIPE_BUF_SIZE *
                                       sizeof(*rsc->own_stripe_buf)));

  if (lfmt_nthreads > 1 && lfmt_workers != NULL) {
    const size_t scratch_stride =
        ALIGN_POWER_OF_TWO(sizeof(RestSearchCtxt), 7);
    CHECK_MEM_ERROR(cm, rsc->lfmt_scratch,
                    avm_memalign(128, (size_t)lfmt_nthreads * scratch_stride));
    rsc->lfmt_scratch_stride = scratch_stride;
    CHECK_MEM_ERROR(cm, rsc->lfmt_rlbs,
                    avm_calloc(lfmt_nthreads, sizeof(*rsc->lfmt_rlbs)));
    CHECK_MEM_ERROR(cm, rsc->lfmt_dgd,
                    avm_calloc(lfmt_nthreads, sizeof(*rsc->lfmt_dgd)));
    CHECK_MEM_ERROR(cm, rsc->lfmt_dgd_alloc,
                    avm_calloc(lfmt_nthreads, sizeof(*rsc->lfmt_dgd_alloc)));
    CHECK_MEM_ERROR(
        cm, rsc->lfmt_dgd_slot_plane,
        avm_calloc(lfmt_nthreads, sizeof(*rsc->lfmt_dgd_slot_plane)));
    for (int i = 0; i < lfmt_nthreads; ++i) {
      rsc->lfmt_dgd_slot_plane[i] = -1;
    }
    CHECK_MEM_ERROR(cm, rsc->lfmt_dgd_meta,
                    avm_memalign(128, (size_t)lfmt_nthreads *
                                          LFMT_DGD_META_STRIDE));
    memset(rsc->lfmt_dgd_meta, 0,
           (size_t)lfmt_nthreads * LFMT_DGD_META_STRIDE);
    for (int i = 0; i < lfmt_nthreads; ++i) {
      av2_alloc_restoration_line_buffers(cm, &rsc->lfmt_rlbs[i]);
    }
    const size_t solve_stride =
        (size_t)ALIGN_POWER_OF_TWO(WIENERNS_TMPBUF_SIZE, 4);
    CHECK_MEM_ERROR(cm, rsc->lfmt_solve_tmpbuf,
                    avm_memalign(128, (size_t)lfmt_nthreads * solve_stride *
                                          sizeof(*rsc->lfmt_solve_tmpbuf)));
    rsc->lfmt_solve_tmpbuf_stride = solve_stride;
    CHECK_MEM_ERROR(
        cm, rsc->lfmt_stripe_block,
        avm_memalign(32, (size_t)lfmt_nthreads * LR_STRIPE_BUF_STRIDE *
                             sizeof(*rsc->lfmt_stripe_bufs[0])));
    CHECK_MEM_ERROR(cm, rsc->lfmt_stripe_bufs,
                    avm_calloc(lfmt_nthreads, sizeof(*rsc->lfmt_stripe_bufs)));
    for (int i = 0; i < lfmt_nthreads; ++i) {
      rsc->lfmt_stripe_bufs[i] =
          rsc->lfmt_stripe_block + (size_t)i * LR_STRIPE_BUF_STRIDE;
    }
    rsc->lfmt_workers = lfmt_workers;
    rsc->lfmt_nthreads = lfmt_nthreads;
  } else {
    rsc->lfmt_workers = NULL;
    rsc->lfmt_nthreads = 0;
  }

  rsc->stripe_buf = rsc->own_stripe_buf;
  rsc->workers = cpi->mt_info.workers;
  rsc->num_workers =
      (use_coding_workers && cpi->sf.lpf_sf.enable_lr_mt)
          ? AVMMAX(cpi->mt_info.num_workers, 1)
          : 1;
  // With BRU the search can raise errors, so it must run on one thread.
  assert(rsc->num_workers <= 1 || !cpi->oxcf.tool_cfg.enable_bru);
  CHECK_MEM_ERROR(cm, rsc->unit_errors,
                  avm_malloc(max_ru_count * sizeof(*rsc->unit_errors)));

  const int num_tiles = cm->tiles.rows * cm->tiles.cols;
  const int num_tile_workers = AVMMIN(rsc->num_workers, num_tiles);
  if (num_tile_workers > 1) {
    const LrSearchBufs *bufs =
        get_lr_search_bufs(cpi, rsc->num_workers, num_tile_workers, num_tiles);
    rsc->worker_stripe_bufs = bufs->worker_stripe_bufs;
    rsc->tile_workers = bufs->tile_workers;
    rsc->num_tile_workers = num_tile_workers;
    rsc->tile_results = bufs->tile_results;
  } else {
    rsc->worker_stripe_bufs = NULL;
    rsc->tile_workers = NULL;
    rsc->num_tile_workers = 0;
    rsc->tile_results = NULL;
  }

  return rsc;
}

static void free_rst_search_context(RestSearchCtxt *rsc) {
  if (rsc->lfmt_nthreads > 1) {
    for (int i = 0; i < rsc->lfmt_nthreads; ++i) {
      av2_free_restoration_line_buffers(rsc->lfmt_rlbs[i]);
      avm_free(rsc->lfmt_dgd_alloc[i]);
    }
    avm_free(rsc->lfmt_rlbs);
    avm_free(rsc->lfmt_dgd);
    avm_free(rsc->lfmt_dgd_alloc);
    avm_free(rsc->lfmt_dgd_slot_plane);
    avm_free(rsc->lfmt_dgd_meta);
    avm_free(rsc->lfmt_scratch);
    // rsc->lfmt_workers is the shared encoder pool; do not end it here.
  }
  avm_free(rsc->lfmt_solve_tmpbuf);
  avm_free(rsc->lfmt_units);
  avm_free(rsc->lfmt_gather_spans);
  avm_free(rsc->lfmt_cost_prefix);
  avm_free(rsc->lfmt_cost_unit_results);
  avm_free(rsc->lfmt_pass_results);
  avm_free(rsc->tile_roster_start);
  avm_free(rsc->tile_roster_work);
  avm_free(rsc->tile_order);
  avm_free(rsc->lfmt_stripe_bufs);
  avm_free(rsc->lfmt_stripe_block);
  avm_free(rsc->own_stripe_buf);
  avm_free(rsc->frame_filter_dictionary);
  if (rsc->owns_stats_scratch) avm_free(rsc->stats_scratch);
  avm_free(rsc->cost_buf[0]);
  avm_free(rsc->unit_errors);
  avm_free(rsc->rusi);
  if (rsc->owns_luma_buffers) {
    avm_free(rsc->luma_stat_buf);
    avm_free(rsc->luma_buf);
  }
  av2_free_restoration_line_buffers(rsc->rlbs);
  avm_free(rsc->wienerns_tmpbuf);
  avm_vector_destroy(rsc->wienerns_stats);
  avm_free(rsc->wienerns_stats);
  avm_vector_destroy(rsc->unit_stack);
  avm_free(rsc->unit_stack);
  avm_vector_destroy(rsc->unit_indices);
  avm_free(rsc->unit_indices);
  avm_vector_destroy(rsc->unit_offsets);
  avm_free(rsc->unit_offsets);
  avm_free(rsc);
}

static int plane_search_is_skipped(const AV2_COMP *cpi, int plane) {
  const AV2_COMMON *cm = &cpi->common;
  const bool frame_inactive =
      cm->current_frame.frame_type != KEY_FRAME && cm->bru.frame_inactive_flag;
  return frame_inactive ||
         (cpi->sf.lpf_sf.disable_loop_restoration_chroma && plane > 0);
}

static void collect_plane_ru_sizes(const AV2_COMP *cpi, int plane, int *sizes,
                                   int max_sizes, int *count) {
  const AV2_COMMON *cm = &cpi->common;
  const RestorationInfo *rsi = &cm->rst_info[plane];
  const LOOP_FILTER_SPEED_FEATURES *const sf = &cpi->sf.lpf_sf;
  int min_ru_size = rsi->min_restoration_unit_size;
  int max_ru_size = rsi->max_restoration_unit_size;
  if (sf->reduce_lr_unit_size_by_pyr) {
    const int level = cm->current_frame.pyramid_level;
    const int drop_high = level >= sf->reduce_lr_unit_size_drop_high_level;
    const int drop_low =
        (sf->reduce_lr_unit_size_by_pyr_drop_low && level >= 5);
    int hi = max_ru_size >> drop_high;
    int lo = min_ru_size << drop_low;
    hi = AVMMAX(hi, min_ru_size);
    if (lo > hi) lo = min_ru_size;
    min_ru_size = lo;
    max_ru_size = hi;
  }
  int n = 0;
  for (int ru = min_ru_size; ru <= max_ru_size; ru <<= 1) {
    if (plane != AVM_PLANE_Y &&
        ru < (64 >> cm->seq_params.subsampling_y)) {
      continue;
    }
    if (plane == AVM_PLANE_V &&
        ru != cm->rst_info[AVM_PLANE_U].restoration_unit_size) {
      continue;
    }
    if (n < max_sizes) sizes[n++] = ru;
  }
  *count = n;
}

typedef struct {
  int plane;
  int ru_size;
  int skip_plane;
} PlaneTaskDesc;

typedef struct {
  PlaneTaskDesc desc;
  PlaneSearchBest best;
  RestorationInfo rsi;
  int valid;
} PlaneTaskResult;

typedef struct {
  PlaneTaskDesc desc;
  RestSearchCtxt *rsc;
  AV2_COMP *cpi;
  PlaneSearchBest best;
  YV12_BUFFER_CONFIG dst_cfg;
  uint16_t *dst_plane;
} PlaneRunTask;

static void plane_run_task_execute(PlaneRunTask *task) {
  RestSearchCtxt *rsc = task->rsc;
  AV2_COMMON *cm = (AV2_COMMON *)rsc->cm;
  init_rsc(rsc, task->desc.plane);
  if (task->desc.skip_plane) {
    finalize_frame_and_unit_info(RESTORE_NONE, rsc_rsi(rsc), rsc);
    PlaneSearchBest best = { .r_type = RESTORE_NONE,
                             .cost = DBL_MAX,
                             .ru_size = task->desc.ru_size,
                             .frame_filters_on = 0,
                             .temp_pred_flag = 0,
                             .temp_ref_idx = -1 };
    task->best = best;
    return;
  }
  PlaneSearchBest best = { .r_type = RESTORE_NONE,
                           .cost = DBL_MAX,
                           .ru_size = task->desc.ru_size,
                           .frame_filters_on = 0,
                           .temp_pred_flag = 0,
                           .temp_ref_idx = -1 };
  search_unit_size(cm, rsc, &best, task->desc.ru_size);
  RestorationInfo *rsi = rsc_rsi(rsc);
  finalize_frame_and_unit_info(best.r_type, rsi, rsc);
  const int ru_num = rest_tiles_in_rsi(rsi);
  adjust_frame_rtype(rsi, ru_num, rsc, &task->cpi->oxcf.tool_cfg);
  task->best = best;
}

static int plane_run_task_hook(void *arg1, void *arg2) {
  (void)arg2;
  lfmt_boost_worker_qos();
  plane_run_task_execute((PlaneRunTask *)arg1);
  return 1;
}

static void init_private_restoration_info(RestSearchCtxt *rsc, int plane) {
  const RestorationInfo *base = &rsc->cm->rst_info[plane];
  rsc->private_rsi = *base;
  rsc->private_rsi.unit_info = NULL;
  rsc->private_rsi.nunits_alloc = 0;
  rsc->rsi_override = &rsc->private_rsi;
}

static void plane_run_task_init(PlaneRunTask *task, AV2_COMP *cpi,
                                const YV12_BUFFER_CONFIG *src, int max_ntile,
                                PlaneTaskDesc desc, int lfmt_nthreads,
                                AVxWorker *lfmt_workers,
                                ChromaGuides *guides) {
  AV2_COMMON *const cm = &cpi->common;
  RestSearchCtxt *rsc = alloc_rst_search_context_ex(
      cpi, src, max_ntile, lfmt_nthreads, lfmt_workers, 0);
  task->rsc = rsc;
  task->desc = desc;
  task->cpi = cpi;
  rsc->rdmult =
      av2_scale_resized_lpf_rdmult(cpi, cpi->rd.RDMULT, desc.plane != 0);
  rsc->lr_rates_plane_mask =
      (uint8_t)((1u << AVM_PLANE_Y) | (1u << AVM_PLANE_U));
  init_private_restoration_info(rsc, desc.plane);
  if (desc.plane != AVM_PLANE_Y && guides->valid) {
    rsc->luma_stat_buf = guides->luma_stat_buf;
    rsc->luma_stat = guides->luma_stat;
    rsc->luma_buf = guides->luma_buf;
    rsc->luma = guides->luma;
    rsc->luma_stride = guides->luma_stride;
    rsc->owns_luma_buffers = 0;
  }
  const int is_uv = desc.plane != AVM_PLANE_Y;
  const int dst_stride = cpi->trial_frame_rst.strides[is_uv];
  const int dst_height = cm->cur_frame->buf.heights[is_uv];
  task->dst_plane = avm_malloc((size_t)AVMMAX(dst_height, 1) *
                               (size_t)AVMMAX(dst_stride, 1) *
                               sizeof(*task->dst_plane));
  if (task->dst_plane == NULL) {
    avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                       "Failed to allocate restoration trial plane");
  }
  task->dst_cfg = cpi->trial_frame_rst;
  task->dst_cfg.buffers[desc.plane] = task->dst_plane;
  rsc->dst = &task->dst_cfg;
}

static void run_plane_task_batches(AV2_COMP *cpi,
                                   const YV12_BUFFER_CONFIG *src,
                                   int max_ntile, const PlaneTaskDesc *descs,
                                   PlaneTaskResult *results, int num_tasks,
                                   int total_lanes, AVxWorker *pool,
                                   ChromaGuides *guides) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  int next = 0;
  while (next < num_tasks) {
    int batch = AVMMIN(total_lanes, num_tasks - next);
    if (batch < 1) batch = 1;
    PlaneRunTask *bt =
        (PlaneRunTask *)avm_calloc((size_t)batch, sizeof(*bt));
    if (bt == NULL) {
      avm_internal_error(&cpi->common.error, AVM_CODEC_MEM_ERROR,
                         "Failed to allocate restoration task batch");
    }
    const int aux_total = total_lanes - batch;
    const int base_aux = batch > 0 ? aux_total / batch : 0;
    const int extra_aux = batch > 0 ? aux_total % batch : 0;
    int aux_off = 0;
    for (int j = 0; j < batch; ++j) {
      const int lanes = 1 + base_aux + (j < extra_aux ? 1 : 0);
      const int aux = lanes - 1;
      AVxWorker *slice =
          aux > 0 ? &pool[(batch - 1) + aux_off] : NULL;
      aux_off += aux;
      plane_run_task_init(&bt[j], cpi, src, max_ntile, descs[next + j],
                          lanes > 1 ? lanes : 0, slice, guides);
    }
    for (int j = 1; j < batch; ++j) {
      AVxWorker *const worker = &pool[j - 1];
      worker->hook = plane_run_task_hook;
      worker->data1 = &bt[j];
      worker->data2 = NULL;
      av2_lfmt_launch(worker);
    }
    av2_lfmt_team_end();
    plane_run_task_execute(&bt[0]);
    for (int j = 1; j < batch; ++j) {
      AVxWorker *const worker = &pool[j - 1];
      if (!winterface->sync(worker)) {
        assert(0 && "AV2_LFMT plane task worker failed");
      }
    }
    for (int j = 0; j < batch; ++j) {
      PlaneTaskResult *res = &results[next + j];
      res->desc = bt[j].desc;
      res->best = bt[j].best;
      res->rsi = bt[j].rsc->private_rsi;
      res->valid = 1;
      RestSearchCtxt *rsc = bt[j].rsc;
      rsc->private_rsi.unit_info = NULL;
      rsc->private_rsi.nunits_alloc = 0;
      rsc->rsi_override = NULL;
      avm_free(bt[j].dst_plane);
      free_rst_search_context(rsc);
    }
    avm_free(bt);
    next += batch;
  }
}

static void materialize_plane_result(AV2_COMMON *cm, int plane,
                                     const PlaneTaskResult *res) {
  RestorationInfo *cm_rsi = &cm->rst_info[plane];
  const int is_uv = plane != AVM_PLANE_Y;
  cm_rsi->restoration_unit_size = res->desc.ru_size;
  av2_reset_restoration_struct(cm, cm_rsi, is_uv);
  if (res->desc.skip_plane || res->rsi.frame_restoration_type == RESTORE_NONE) {
    cm_rsi->frame_restoration_type =
        res->desc.skip_plane ? RESTORE_NONE : res->rsi.frame_restoration_type;
    cm_rsi->frame_filters_on = res->rsi.frame_filters_on;
    cm_rsi->frame_filters_initialized = 0;
    cm_rsi->num_filter_classes = res->rsi.num_filter_classes;
    cm_rsi->frame_filters = res->rsi.frame_filters;
    cm_rsi->temporal_pred_flag = 0;
    cm_rsi->rst_ref_pic_idx = -1;
    if (!res->desc.skip_plane && res->rsi.unit_info != NULL) {
      const int nunits = rest_tiles_in_rsi(cm_rsi);
      if (res->rsi.nunits_alloc >= nunits) {
        memcpy(cm_rsi->unit_info, res->rsi.unit_info,
               (size_t)nunits * sizeof(*cm_rsi->unit_info));
      }
    }
    return;
  }
  const int nunits = rest_tiles_in_rsi(cm_rsi);
  assert(res->rsi.nunits_alloc >= nunits);
  if (res->rsi.unit_info != NULL && nunits > 0) {
    memcpy(cm_rsi->unit_info, res->rsi.unit_info,
           (size_t)nunits * sizeof(*cm_rsi->unit_info));
  }
  cm_rsi->frame_restoration_type = res->rsi.frame_restoration_type;
  cm_rsi->frame_filters_on = res->rsi.frame_filters_on;
  cm_rsi->frame_filters_initialized = 0;
  cm_rsi->num_filter_classes = res->rsi.num_filter_classes;
  cm_rsi->frame_filters = res->rsi.frame_filters;
  cm_rsi->temporal_pred_flag = res->rsi.temporal_pred_flag;
  cm_rsi->rst_ref_pic_idx = res->rsi.rst_ref_pic_idx;
  assert(IMPLIES(cm->features.lr_tools_count[plane] < 2,
                 cm_rsi->frame_restoration_type != RESTORE_SWITCHABLE));
}

static int pick_plane_winner(const PlaneTaskDesc *descs,
                             const PlaneTaskResult *results, int num_tasks,
                             int plane) {
  int win = -1;
  for (int i = 0; i < num_tasks; ++i) {
    if (descs[i].plane != plane || !results[i].valid) continue;
    if (win == -1 || results[i].best.cost < results[win].best.cost) win = i;
  }
  return win;
}

static void free_plane_task_results(PlaneTaskResult *results, int num_tasks) {
  for (int i = 0; i < num_tasks; ++i) {
    avm_free(results[i].rsi.unit_info);
    results[i].rsi.unit_info = NULL;
  }
}

// Concurrent plane and unit-size restoration search. Legal geometries and
// planes are scheduled as independent tasks sharing the loop-filter worker
// lanes: each task owns its restoration info, statistics, trial destination,
// and a private slice of the worker budget.
static void pick_filter_restoration_concurrent(const YV12_BUFFER_CONFIG *src,
                                               AV2_COMP *cpi, int max_ntile,
                                               int requested_lanes,
                                               AVxWorker *pool) {
  AV2_COMMON *const cm = &cpi->common;
  const int is_mono = cm->seq_params.monochrome;
  int total_lanes = AVMMIN(requested_lanes, av2_lfmt_team_width());
  if (total_lanes < 1) total_lanes = 1;
  assert(total_lanes <= 1 || pool != NULL);

  const bool frame_inactive =
      cm->current_frame.frame_type != KEY_FRAME && cm->bru.frame_inactive_flag;
  const int base_rdmult = cpi->rd.RDMULT;
  (void)base_rdmult;
  if (!frame_inactive) {
    av2_fill_lr_rates(&cpi->td.mb.mode_costs, cpi->td.mb.e_mbd.tile_ctx,
                      AVM_PLANE_Y);
    if (!is_mono && !cpi->sf.lpf_sf.disable_loop_restoration_chroma) {
      av2_fill_lr_rates(&cpi->td.mb.mode_costs, cpi->td.mb.e_mbd.tile_ctx,
                        AVM_PLANE_U);
    }
  }
  YV12_BUFFER_CONFIG *dgd = &cm->cur_frame->buf;
  for (int plane = AVM_PLANE_Y; plane <= (is_mono ? AVM_PLANE_Y : AVM_PLANE_V);
       ++plane) {
    if (plane_search_is_skipped(cpi, plane)) continue;
    const int is_uv = plane != AVM_PLANE_Y;
    avm_extend_plane_high(dgd->buffers[plane], dgd->strides[is_uv],
                          src->widths[is_uv], src->heights[is_uv],
                          RESTORATION_BORDER_VERT, RESTORATION_BORDER_HORZ,
                          RESTORATION_BORDER_VERT, RESTORATION_BORDER_HORZ);
  }
  ChromaGuides guides;
  memset(&guides, 0, sizeof(guides));
  if (!is_mono &&
      !cpi->sf.lpf_sf.disable_loop_restoration_chroma && !frame_inactive) {
    prepare_chroma_guides_shared(cm, total_lanes, pool, &guides);
  }

  PlaneTaskDesc yu_descs[2 * 8];
  PlaneTaskDesc y_descs[8];
  PlaneTaskDesc u_descs[8];
  int ny = 0, nu = 0;
  for (int plane = AVM_PLANE_Y; plane <= (is_mono ? AVM_PLANE_Y : AVM_PLANE_U);
       ++plane) {
    PlaneTaskDesc *list = plane == AVM_PLANE_Y ? y_descs : u_descs;
    int *nlist = plane == AVM_PLANE_Y ? &ny : &nu;
    if (plane_search_is_skipped(cpi, plane)) {
      list[(*nlist)++] = (PlaneTaskDesc){
        plane, cm->rst_info[plane].restoration_unit_size, 1
      };
    } else {
      int sizes[8];
      int n = 0;
      collect_plane_ru_sizes(cpi, plane, sizes, 8, &n);
      for (int i = 0; i < n; ++i) {
        if (*nlist < 8) list[(*nlist)++] = (PlaneTaskDesc){ plane, sizes[i], 0 };
      }
    }
  }
  int num_yu = 0;
  for (int i = 0; i < AVMMAX(ny, nu); ++i) {
    if (i < ny) yu_descs[num_yu++] = y_descs[i];
    if (i < nu) yu_descs[num_yu++] = u_descs[i];
  }
  PlaneTaskResult *yu_results =
      (PlaneTaskResult *)avm_calloc((size_t)AVMMAX(num_yu, 1),
                                    sizeof(*yu_results));
  if (yu_results == NULL) {
    avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                       "Failed to allocate restoration task results");
  }
  run_plane_task_batches(cpi, src, max_ntile, yu_descs, yu_results, num_yu,
                         total_lanes, pool, &guides);
  for (int plane = AVM_PLANE_Y; plane <= (is_mono ? AVM_PLANE_Y : AVM_PLANE_U);
       ++plane) {
    const int win = pick_plane_winner(yu_descs, yu_results, num_yu, plane);
    if (win >= 0) materialize_plane_result(cm, plane, &yu_results[win]);
  }
  free_plane_task_results(yu_results, num_yu);
  avm_free(yu_results);

  if (!is_mono) {
    PlaneTaskDesc v_desc[8];
    int nv = 0;
    if (plane_search_is_skipped(cpi, AVM_PLANE_V)) {
      v_desc[nv++] = (PlaneTaskDesc){
        AVM_PLANE_V, cm->rst_info[AVM_PLANE_V].restoration_unit_size, 1
      };
    } else {
      int sizes[8];
      int n = 0;
      collect_plane_ru_sizes(cpi, AVM_PLANE_V, sizes, 8, &n);
      if (n == 0) {
        sizes[n++] = cm->rst_info[AVM_PLANE_U].restoration_unit_size;
      }
      for (int i = 0; i < n; ++i) {
        v_desc[nv++] = (PlaneTaskDesc){ AVM_PLANE_V, sizes[i], 0 };
      }
    }
    PlaneTaskResult *v_results =
        (PlaneTaskResult *)avm_calloc((size_t)AVMMAX(nv, 1),
                                      sizeof(*v_results));
    if (v_results == NULL) {
      avm_internal_error(&cm->error, AVM_CODEC_MEM_ERROR,
                         "Failed to allocate restoration task results");
    }
    run_plane_task_batches(cpi, src, max_ntile, v_desc, v_results, nv,
                           total_lanes, pool, &guides);
    const int win = pick_plane_winner(v_desc, v_results, nv, AVM_PLANE_V);
    if (win >= 0) materialize_plane_result(cm, AVM_PLANE_V, &v_results[win]);
    free_plane_task_results(v_results, nv);
    avm_free(v_results);
  }
  free_chroma_guides(&guides);
  av2_lfmt_team_end();
}

void av2_pick_filter_restoration(const YV12_BUFFER_CONFIG *src, AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  MACROBLOCK *const x = &cpi->td.mb;
  const int is_mono = cm->seq_params.monochrome;

  assert(!cm->features.all_lossless);

  x->rdmult = cpi->rd.RDMULT;

  int ntiles[2];
  int max_ntile = 0;
  for (int is_uv = 0; is_uv <= (is_mono ? 0 : 1); ++is_uv) {
    cm->rst_info[is_uv].restoration_unit_size =
        cm->rst_info[is_uv].min_restoration_unit_size;
    av2_reset_restoration_struct(cm, &cm->rst_info[is_uv], is_uv);
    ntiles[is_uv] = rest_tiles_in_plane(cm, is_uv);
    max_ntile = AVMMAX(max_ntile, ntiles[is_uv]);
  }

  const int lfmt_nthreads = av2_lfmt_num_workers(cpi);
  AVxWorker *const lfmt_workers = av2_lfmt_pool_get(cpi, lfmt_nthreads);
  if (lfmt_nthreads > 1 && lfmt_workers != NULL && !cm->bru.enabled) {
    pick_filter_restoration_concurrent(src, cpi, max_ntile, lfmt_nthreads,
                                       lfmt_workers);
    return;
  }

  RestSearchCtxt *rsc = alloc_rst_search_context_ex(
      cpi, src, max_ntile, lfmt_nthreads, lfmt_workers, 1);
  const int base_rdmult = cpi->rd.RDMULT;
  for (int plane = AVM_PLANE_Y; plane <= (is_mono ? AVM_PLANE_Y : AVM_PLANE_V);
       ++plane) {
    rsc->rdmult =
        av2_scale_resized_lpf_rdmult(cpi, base_rdmult, plane != AVM_PLANE_Y);
    search_plane_restoration(cpi, rsc, plane);
  }
  rsc->rdmult = base_rdmult;
  free_rst_search_context(rsc);
}
