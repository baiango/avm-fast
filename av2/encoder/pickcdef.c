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

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config/av2_rtcd.h"
#include "config/avm_dsp_rtcd.h"
#include "config/avm_scale_rtcd.h"

#include "avm/avm_integer.h"
#include "avm_ports/system_state.h"
#include "av2/common/av2_common_int.h"
#include "av2/common/reconinter.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/ethread.h"
#include "av2/encoder/pickcdef.h"
#include "av2/encoder/lfmt.h"
#include "avm_util/avm_thread.h"

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define REDUCED_PRI_STRENGTHS_LVL1 8
#define REDUCED_PRI_STRENGTHS_LVL2 5
#define REDUCED_SEC_STRENGTHS_LVL3 2

#define REDUCED_TOTAL_STRENGTHS_LVL1 \
  (REDUCED_PRI_STRENGTHS_LVL1 * CDEF_SEC_STRENGTHS)
#define REDUCED_TOTAL_STRENGTHS_LVL2 \
  (REDUCED_PRI_STRENGTHS_LVL2 * CDEF_SEC_STRENGTHS)
#define REDUCED_TOTAL_STRENGTHS_LVL3 \
  (REDUCED_PRI_STRENGTHS_LVL2 * REDUCED_SEC_STRENGTHS_LVL3)
#define TOTAL_STRENGTHS (CDEF_PRI_STRENGTHS * CDEF_SEC_STRENGTHS)

typedef struct {
  const uint64_t *y;
  const uint64_t *uv;
  const uint64_t *min_y;
  const uint64_t *min_uv;
  uint64_t *best;
  uint64_t *suffix;
  int *active;
  int idx0[TOTAL_STRENGTHS];
  int idx1[TOTAL_STRENGTHS];
  int pos0[TOTAL_STRENGTHS];
  int pos1[TOTAL_STRENGTHS];
  int n0;
  int n1;
  int sb_count;
  int stride;
  int seed_y;
  int seed_uv;
} CdefDualCols;

static const int priconv_lvl1[REDUCED_PRI_STRENGTHS_LVL1] = { 0, 1, 2,  3,
                                                              5, 7, 10, 13 };
static const int priconv_lvl2[REDUCED_PRI_STRENGTHS_LVL2] = { 0, 2, 4, 8, 14 };
static const int secconv_lvl3[REDUCED_SEC_STRENGTHS_LVL3] = { 0, 2 };
static const int nb_cdef_strengths[CDEF_PICK_METHODS] = {
  TOTAL_STRENGTHS, REDUCED_TOTAL_STRENGTHS_LVL1, REDUCED_TOTAL_STRENGTHS_LVL2,
  REDUCED_TOTAL_STRENGTHS_LVL3, TOTAL_STRENGTHS
};

// Get primary and secondary filter strength for the given strength index and
// search method
static INLINE void get_cdef_filter_strengths(CDEF_PICK_METHOD pick_method,
                                             int *pri_strength,
                                             int *sec_strength,
                                             int strength_idx) {
  const int tot_sec_filter = (pick_method == CDEF_FAST_SEARCH_LVL3)
                                 ? REDUCED_SEC_STRENGTHS_LVL3
                                 : CDEF_SEC_STRENGTHS;
  const int pri_idx = strength_idx / tot_sec_filter;
  const int sec_idx = strength_idx % tot_sec_filter;
  *pri_strength = pri_idx;
  *sec_strength = sec_idx;
  if (pick_method == CDEF_FULL_SEARCH) return;

  switch (pick_method) {
    case CDEF_FAST_SEARCH_LVL1: *pri_strength = priconv_lvl1[pri_idx]; break;
    case CDEF_FAST_SEARCH_LVL2: *pri_strength = priconv_lvl2[pri_idx]; break;
    case CDEF_FAST_SEARCH_LVL3:
      *pri_strength = priconv_lvl2[pri_idx];
      *sec_strength = secconv_lvl3[sec_idx];
      break;
    default: assert(0 && "Invalid CDEF search method");
  }
}

// Store CDEF filter strength calculated from strength index for given search
// method
#define STORE_CDEF_FILTER_STRENGTH(cdef_strength, pick_method, strength_idx) \
  get_cdef_filter_strengths((pick_method), &pri_strength, &sec_strength,     \
                            (strength_idx));                                 \
  cdef_strength = pri_strength * CDEF_SEC_STRENGTHS + sec_strength;

/* Search for the best strength to add as an option, knowing we
   already selected nb_strengths options. */
static uint64_t search_one(int *lev, int nb_strengths,
                           uint64_t mse[][TOTAL_STRENGTHS], int sb_count,
                           CDEF_PICK_METHOD pick_method,
                           const uint64_t *best_sb) {
  uint64_t tot_mse[TOTAL_STRENGTHS];
  const int total_strengths = nb_cdef_strengths[pick_method];
  int i, j;
  uint64_t best_tot_mse = (uint64_t)1 << 63;
  int best_id = 0;
  memset(tot_mse, 0, sizeof(tot_mse));
  for (i = 0; i < sb_count; i++) {
    int gi;
    uint64_t best_mse;
    /* Find best mse among already selected options.  The greedy caller
       carries the appended-pair minimum per SB; any other caller recomputes
       it so replaced or reordered prefixes stay exact. */
    if (best_sb != NULL) {
      best_mse = best_sb[i];
    } else {
      best_mse = (uint64_t)1 << 63;
      for (gi = 0; gi < nb_strengths; gi++) {
        if (mse[i][lev[gi]] < best_mse) {
          best_mse = mse[i][lev[gi]];
        }
      }
    }
    /* Find best mse when adding each possible new option. */
    for (j = 0; j < total_strengths; j++) {
      uint64_t best = best_mse;
      if (mse[i][j] < best) best = mse[i][j];
      tot_mse[j] += best;
    }
  }
  for (j = 0; j < total_strengths; j++) {
    if (tot_mse[j] < best_tot_mse) {
      best_tot_mse = tot_mse[j];
      best_id = j;
    }
  }
  lev[nb_strengths] = best_id;
  return best_tot_mse;
}

/* Remove strength columns that can never be selected: a column is discarded
   only when an earlier column in the same signalling-cost class has no larger
   distortion on every filter block.  The greedy search keeps the earliest
   equal column on ties and may select the same retained column more than once,
   so dropping the later column preserves the search result exactly. */
static void prune_dominated_strengths(const uint64_t (*mse)[TOTAL_STRENGTHS],
                                      int sb_count, int total_strengths,
                                      uint8_t *keep) {
  for (int j = 0; j < total_strengths; ++j) keep[j] = 1;
  int witness[4] = { -1, -1, -1, -1 };
  uint64_t witness_score[4] = { 0, 0, 0, 0 };
  for (int s = 0; s < sb_count; ++s) {
    uint64_t lo = mse[s][0];
    uint64_t hi = lo;
    for (int j = 1; j < total_strengths; ++j) {
      const uint64_t v = mse[s][j];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const uint64_t score = hi - lo;
    for (int w = 0; w < 4; ++w) {
      if (score > witness_score[w]) {
        for (int u = 3; u > w; --u) {
          witness[u] = witness[u - 1];
          witness_score[u] = witness_score[u - 1];
        }
        witness[w] = s;
        witness_score[w] = score;
        break;
      }
    }
  }
  int *order =
      sb_count > 0 ? avm_malloc((size_t)sb_count * sizeof(*order)) : NULL;
  if (order != NULL) {
    int n = 0;
    for (int w = 0; w < 4; ++w) {
      if (witness[w] >= 0) order[n++] = witness[w];
    }
    for (int s = 0; s < sb_count; ++s) {
      int is_witness = 0;
      for (int w = 0; w < 4; ++w) {
        if (witness[w] == s) {
          is_witness = 1;
          break;
        }
      }
      if (!is_witness) order[n++] = s;
    }
  }
  for (int j2 = 1; j2 < total_strengths; ++j2) {
    const int class2 = j2 < 4;
    for (int j1 = 0; j1 < j2; ++j1) {
      if (!keep[j1] || ((j1 < 4) != class2)) continue;
      int dominated = 1;
      if (order != NULL) {
        for (int k = 0; k < sb_count; ++k) {
          const int s = order[k];
          if (mse[s][j1] > mse[s][j2]) {
            dominated = 0;
            break;
          }
        }
      } else {
        for (int s = 0; s < sb_count; ++s) {
          if (mse[s][j1] > mse[s][j2]) {
            dominated = 0;
            break;
          }
        }
      }
      if (dominated) {
        keep[j2] = 0;
        break;
      }
    }
  }
  if (order != NULL) avm_free(order);
}

#define CDEF_DUAL_PARALLEL_WORK (16 * 1024)
#define CDEF_DUAL_LANE_GRAIN (4 * 1024)
#define CDEF_EVAL_MIN_WORK (8 * 1024)
#define CDEF_PRUNE_MIN_ROWS 64
#define CDEF_PRUNE_MIN_STRENGTHS 16
#define CDEF_TRANSPOSE_MIN_WORK (4 * 1024)
#define CDEF_TRANSPOSE_LANE_GRAIN (2 * 1024)

typedef struct {
  uint64_t best_tot_mse;
  int best_id0;
  int best_id1;
  int best_pos;
} CdefDualBest;

typedef struct {
  const CdefDualCols *cols;
  const uint64_t *best_mse;
  const int *active;
  int active_n;
  const uint64_t *suffix;
  const uint64_t *min_uv;
  uint64_t fixed_sum;
  int seed_pos;
  int jp_begin;
  int jp_end;
  CdefDualBest best;
} CdefDualLaneTask;

static int cdef_dual_lane_hook(void *arg1, void *arg2);

static void cdef_dual_scan_rows(const CdefDualCols *cols,
                                const uint64_t *best_mse, const int *active,
                                int active_n, const uint64_t *suffix,
                                const uint64_t *min_uv, uint64_t fixed_sum,
                                int seed_pos, int jp_begin, int jp_end,
                                CdefDualBest *best) {
  const int stride = cols->stride;
  const int ncols = cols->n1;
  const uint64_t *const ycols = cols->y;
  const uint64_t *const uvcols = cols->uv;
  for (int jp = jp_begin; jp < jp_end; jp++) {
    const uint64_t *const yrow = ycols + (size_t)jp * stride;
    /* Every pair in this luma row contributes at least
       min(best_mse, luma + minimum UV) on each active block.  Skip the whole
       UV loop when that row floor cannot beat the incumbent, including its
       earliest-position tie rule. */
    uint64_t row_bound = fixed_sum;
    for (int ai = 0; ai < active_n; ai++) {
      const int s = active[ai];
      const uint64_t bm = best_mse[s];
      const uint64_t y = yrow[s];
      const uint64_t mu = min_uv[s];
      uint64_t contrib;
      if (y >= bm) {
        contrib = bm;
      } else {
        const uint64_t limit = bm - y;
        contrib = mu < limit ? y + mu : bm;
      }
      if (contrib > UINT64_MAX - row_bound) {
        row_bound = UINT64_MAX;
        break;
      }
      row_bound += contrib;
      if (row_bound > best->best_tot_mse) break;
    }
    if (row_bound > best->best_tot_mse ||
        (row_bound == best->best_tot_mse && best->best_pos >= 0 &&
         jp * ncols >= best->best_pos)) {
      continue;
    }
    for (int kp = 0; kp < ncols; kp++) {
      const int pos = jp * ncols + kp;
      if (pos == seed_pos) continue;
      const uint64_t *const uvrow = uvcols + (size_t)kp * stride;
      uint64_t total = fixed_sum;
      int ai;
      for (ai = 0; ai < active_n; ai++) {
        const int s = active[ai];
        const uint64_t bm = best_mse[s];
        const uint64_t y = yrow[s];
        uint64_t saving = 0;
        if (y < bm) {
          const uint64_t limit = bm - y;
          const uint64_t uv = uvrow[s];
          if (uv < limit) saving = limit - uv;
        }
        total += bm - saving;
        const uint64_t lb = total + suffix[ai + 1];
        if (lb > best->best_tot_mse ||
            (lb == best->best_tot_mse &&
             (best->best_pos < 0 || pos > best->best_pos))) {
          break;
        }
      }
      if (ai == active_n &&
          (total < best->best_tot_mse ||
           (total == best->best_tot_mse && best->best_pos >= 0 &&
            pos < best->best_pos))) {
        best->best_tot_mse = total;
        best->best_id0 = cols->idx0[jp];
        best->best_id1 = cols->idx1[kp];
        best->best_pos = pos;
      }
    }
  }
}

/* Search for the best luma+chroma strength to add as an option, knowing we
   already selected nb_strengths options.  When cpi/lfmt_threads are supplied
   and the active-block x surviving-pair work clears the dispatch threshold,
   contiguous jp ranges are scanned on the shared pool and merged by cost then
   original pair position. */
static uint64_t search_one_dual(int *lev0, int *lev1, int nb_strengths,
                                const CdefDualCols *cols,
                                const uint64_t *best_sb, AV2_COMP *cpi,
                                int lfmt_threads) {
  const int sb_count = cols->sb_count;
  const int stride = cols->stride;
  const int n0 = cols->n0;
  const int n1 = cols->n1;
  const int *const idx0 = cols->idx0;
  const int *const idx1 = cols->idx1;
  const uint64_t *const ycols = cols->y;
  const uint64_t *const uvcols = cols->uv;
  int i, j;
  uint64_t best_tot_mse = (uint64_t)1 << 63;
  int best_id0 = 0;
  int best_id1 = 0;
  if (nb_strengths == 0) {
    uint64_t tot_y[TOTAL_STRENGTHS];
    uint64_t tot_uv[TOTAL_STRENGTHS];
    memset(tot_y, 0, sizeof(tot_y));
    memset(tot_uv, 0, sizeof(tot_uv));
    for (j = 0; j < n0; j++) {
      const uint64_t *const row = ycols + (size_t)j * stride;
      uint64_t sum = 0;
      for (i = 0; i < sb_count; i++) sum += row[i];
      tot_y[j] = sum;
    }
    for (j = 0; j < n1; j++) {
      const uint64_t *const row = uvcols + (size_t)j * stride;
      uint64_t sum = 0;
      for (i = 0; i < sb_count; i++) sum += row[i];
      tot_uv[j] = sum;
    }
    int best_y = 0;
    int best_uv = 0;
    for (j = 1; j < n0; j++) {
      if (tot_y[j] < tot_y[best_y]) best_y = j;
    }
    for (j = 1; j < n1; j++) {
      if (tot_uv[j] < tot_uv[best_uv]) best_uv = j;
    }
    lev0[0] = idx0[best_y];
    lev1[0] = idx1[best_uv];
    return tot_y[best_y] + tot_uv[best_uv];
  }
  /* Per-block minimum error of the already selected options.  The greedy
     caller updates it as pairs are appended; any other caller (such as the
     refinement loop after shifting the prefix) passes NULL so the selected
     set is rescanned exactly. */
  uint64_t *const best_mse = cols->best;
  int *const active = cols->active;
  const uint64_t *const min_y = cols->min_y;
  const uint64_t *const min_uv = cols->min_uv;
  int active_n = 0;
  uint64_t fixed_sum = 0;
  for (i = 0; i < sb_count; i++) {
    uint64_t bm;
    if (best_sb != NULL) {
      bm = best_sb[i];
    } else {
      bm = (uint64_t)1 << 63;
      for (int gi = 0; gi < nb_strengths; gi++) {
        const uint64_t curr =
            ycols[(size_t)cols->pos0[lev0[gi]] * stride + i] +
            uvcols[(size_t)cols->pos1[lev1[gi]] * stride + i];
        if (curr < bm) bm = curr;
      }
    }
    best_mse[i] = bm;
    const uint64_t my = min_y[i];
    const uint64_t mu = min_uv[i];
    if (my < bm && mu < bm - my) {
      active[active_n++] = i;
    } else {
      fixed_sum += bm;
    }
  }
  if (active_n == 0 && fixed_sum < ((uint64_t)1 << 63)) {
    lev0[nb_strengths] = idx0[0];
    lev1[nb_strengths] = idx1[0];
    return fixed_sum;
  }
  /* Suffix lower bounds over active blocks: for these blocks the filter can
     beat the selected options; fixed blocks always contribute their current
     minimum.  A candidate pair whose accumulated total plus this suffix floor
     already reaches the incumbent cannot win, including ties (the earlier
     pair wins). */
  uint64_t *const suffix = cols->suffix;
  suffix[active_n] = 0;
  uint64_t acc = 0;
  for (i = active_n - 1; i >= 0; i--) {
    const int s = active[i];
    acc += min_y[s] + min_uv[s];
    suffix[i] = acc;
  }
  /* Seed the incumbent with the pair of independently best-summed columns so
     the suffix bound prunes from the start while preserving row-major tie
     preference. */
  const int ncols = n1;
  const int seed_j = cols->seed_y;
  const int seed_k = cols->seed_uv;
  const int seed_pos = seed_j * ncols + seed_k;
  uint64_t seed_total = fixed_sum;
  {
    const uint64_t *const sy = ycols + (size_t)seed_j * stride;
    const uint64_t *const su = uvcols + (size_t)seed_k * stride;
    for (i = 0; i < active_n; i++) {
      const int s = active[i];
      const uint64_t bm = best_mse[s];
      const uint64_t y = sy[s];
      uint64_t saving = 0;
      if (y < bm) {
        const uint64_t limit = bm - y;
        const uint64_t uv = su[s];
        if (uv < limit) saving = limit - uv;
      }
      seed_total += bm - saving;
    }
  }
  CdefDualBest best;
  best.best_tot_mse = best_tot_mse;
  best.best_id0 = best_id0;
  best.best_id1 = best_id1;
  best.best_pos = -1;
  if (seed_total < best.best_tot_mse) {
    best.best_tot_mse = seed_total;
    best.best_id0 = idx0[seed_j];
    best.best_id1 = idx1[seed_k];
    best.best_pos = seed_pos;
  }
  const int64_t pair_count = (int64_t)n0 * n1;
  const int64_t work = pair_count * active_n;
  int lanes = 0;
  if (cpi != NULL && lfmt_threads > 1 && n0 > 1 && best.best_pos >= 0 &&
      work >= CDEF_DUAL_PARALLEL_WORK) {
    lanes = lfmt_threads < n0 ? lfmt_threads : n0;
    const int cap = (int)(work / CDEF_DUAL_LANE_GRAIN);
    if (cap < lanes) lanes = cap;
    if (lanes < 2) lanes = 0;
  }
  if (lanes > 1) {
    AVxWorker *const workers = av2_lfmt_pool_get(cpi, lanes);
    if (workers != NULL) {
      CdefDualLaneTask tasks[MAX_NUM_THREADS];
      memset(tasks, 0, sizeof(tasks));
      for (int lane = 0; lane < lanes; ++lane) {
        CdefDualLaneTask *const t = &tasks[lane];
        t->cols = cols;
        t->best_mse = best_mse;
        t->active = active;
        t->active_n = active_n;
        t->suffix = suffix;
        t->min_uv = min_uv;
        t->fixed_sum = fixed_sum;
        t->seed_pos = seed_pos;
        t->jp_begin = (lane * n0) / lanes;
        t->jp_end = ((lane + 1) * n0) / lanes;
        t->best = best;
      }
      const AVxWorkerInterface *const winterface = avm_get_worker_interface();
      for (int i2 = 1; i2 < lanes; ++i2) {
        AVxWorker *const worker = &workers[i2 - 1];
        worker->hook = cdef_dual_lane_hook;
        worker->data1 = &tasks[i2];
        worker->data2 = NULL;
        av2_lfmt_launch(worker);
      }
      av2_lfmt_team_end();
      cdef_dual_lane_hook(&tasks[0], NULL);
      int had_error = 0;
      for (int i2 = 1; i2 < lanes; ++i2) {
        had_error |= !winterface->sync(&workers[i2 - 1]);
      }
      if (had_error) {
        assert(0 && "AV2_LFMT CDEF dual strength worker failed");
      }
      CdefDualBest merged = best;
      for (int lane = 0; lane < lanes; ++lane) {
        const CdefDualBest *const lane_best = &tasks[lane].best;
        if (lane_best->best_tot_mse < merged.best_tot_mse ||
            (lane_best->best_tot_mse == merged.best_tot_mse &&
             lane_best->best_pos >= 0 &&
             (merged.best_pos < 0 ||
              lane_best->best_pos < merged.best_pos))) {
          merged = *lane_best;
        }
      }
      best = merged;
      lev0[nb_strengths] = best.best_id0;
      lev1[nb_strengths] = best.best_id1;
      return best.best_tot_mse;
    }
  }
  cdef_dual_scan_rows(cols, best_mse, active, active_n, suffix, min_uv,
                      fixed_sum, seed_pos, 0, n0, &best);
  lev0[nb_strengths] = best.best_id0;
  lev1[nb_strengths] = best.best_id1;
  return best.best_tot_mse;
}

/* Search for the set of strengths that minimizes mse. */
static uint64_t joint_strength_search(int *best_lev, int nb_strengths,
                                      uint64_t mse[][TOTAL_STRENGTHS],
                                      int sb_count,
                                      CDEF_PICK_METHOD pick_method,
                                      const int *greedy_lev,
                                      const uint64_t *greedy_cost) {
  uint64_t best_tot_mse;
  int fast = (pick_method >= CDEF_FAST_SEARCH_LVL1 &&
              pick_method <= CDEF_FAST_SEARCH_LVL3);
  int i;
  memcpy(best_lev, greedy_lev, nb_strengths * sizeof(best_lev[0]));
  best_tot_mse = greedy_cost[nb_strengths - 1];
  /* Trying to refine the greedy search by reconsidering each
     already-selected option. */
  if (!fast) {
    for (i = 0; i < 4 * nb_strengths; i++) {
      int j;
      for (j = 0; j < nb_strengths - 1; j++) best_lev[j] = best_lev[j + 1];
      best_tot_mse =
          search_one(best_lev, nb_strengths - 1, mse, sb_count, pick_method,
                     NULL);
    }
  }
  return best_tot_mse;
}

/* Search for the set of luma+chroma strengths that minimizes mse. */
static uint64_t joint_strength_search_dual(int *best_lev0, int *best_lev1,
                                           int nb_strengths,
                                           const CdefDualCols *cols,
                                           const int *greedy_lev0,
                                           const int *greedy_lev1,
                                           const uint64_t *greedy_cost) {
  uint64_t best_tot_mse = greedy_cost[nb_strengths - 1];
  int i;
  memcpy(best_lev0, greedy_lev0, nb_strengths * sizeof(best_lev0[0]));
  memcpy(best_lev1, greedy_lev1, nb_strengths * sizeof(best_lev1[0]));
  const int sb_count = cols->sb_count;
  const int stride = cols->stride;
  const uint64_t *const ycols = cols->y;
  const uint64_t *const uvcols = cols->uv;
  uint64_t *const best_sb = cols->best;
  uint8_t *state =
      sb_count > 0 ? (uint8_t *)avm_malloc((size_t)sb_count * 2) : NULL;
  uint8_t *min_count = state;
  int8_t *win_slot = state ? (int8_t *)(state + sb_count) : NULL;
  const int use_maint = state != NULL && sb_count > 0;
  if (use_maint) {
    for (int s = 0; s < sb_count; s++) {
      uint64_t bc = (uint64_t)1 << 63;
      int cnt = 0;
      int slot = -1;
      for (int gi = 0; gi < nb_strengths; gi++) {
        const uint64_t c =
            ycols[(size_t)cols->pos0[best_lev0[gi]] * stride + s] +
            uvcols[(size_t)cols->pos1[best_lev1[gi]] * stride + s];
        if (c < bc) {
          bc = c;
          cnt = 1;
          slot = gi;
        } else if (c == bc) {
          cnt++;
          if (slot < 0) slot = gi;
        }
      }
      best_sb[s] = bc;
      min_count[s] = (uint8_t)cnt;
      win_slot[s] = (int8_t)slot;
    }
  }
  /* Trying to refine the greedy search by reconsidering each
     already-selected option. */
  int total_iters = 4 * nb_strengths;
  int lev0_hist[4 * CDEF_MAX_STRENGTHS + 1][CDEF_MAX_STRENGTHS];
  int lev1_hist[4 * CDEF_MAX_STRENGTHS + 1][CDEF_MAX_STRENGTHS];
  uint64_t cost_hist[4 * CDEF_MAX_STRENGTHS + 1];
  memcpy(lev0_hist[0], best_lev0, nb_strengths * sizeof(best_lev0[0]));
  memcpy(lev1_hist[0], best_lev1, nb_strengths * sizeof(best_lev1[0]));
  cost_hist[0] = best_tot_mse;
  for (i = 0; i < total_iters; i++) {
    int j;
    /* A repeated deterministic state means all remaining full cycles repeat
       exactly; skip them and keep only the partial tail so the final ordered
       strengths match the full run. */
    for (int h = 0; h < i; h++) {
      if (cost_hist[h] != cost_hist[i]) continue;
      if (memcmp(lev0_hist[h], lev0_hist[i],
                 nb_strengths * sizeof(best_lev0[0])) ||
          memcmp(lev1_hist[h], lev1_hist[i],
                 nb_strengths * sizeof(best_lev1[0])))
        continue;
      const int period = i - h;
      const int remaining = total_iters - i;
      if (period <= remaining) {
        const int rem = remaining % period;
        if (rem == 0) {
          best_tot_mse = cost_hist[i];
          if (state) avm_free(state);
          return best_tot_mse;
        }
        total_iters = i + rem;
      }
      break;
    }
    const int dropped_l0 = best_lev0[0];
    const int dropped_l1 = best_lev1[0];
    for (j = 0; j < nb_strengths - 1; j++) {
      best_lev0[j] = best_lev0[j + 1];
      best_lev1[j] = best_lev1[j + 1];
    }
    if (use_maint) {
      const uint64_t *const dropped_y =
          ycols + (size_t)cols->pos0[dropped_l0] * stride;
      const uint64_t *const dropped_uv =
          uvcols + (size_t)cols->pos1[dropped_l1] * stride;
      for (int s = 0; s < sb_count; s++) {
        const uint64_t dc = dropped_y[s] + dropped_uv[s];
        const int was_min = (dc == best_sb[s]);
        if (was_min) {
          min_count[s]--;
          if (win_slot[s] == 0) {
            win_slot[s] = -1;
          } else if (win_slot[s] > 0) {
            win_slot[s]--;
          }
        } else if (win_slot[s] > 0) {
          win_slot[s]--;
        }
        if (was_min && min_count[s] == 0) {
          uint64_t bc = (uint64_t)1 << 63;
          int cnt = 0;
          int slot = -1;
          for (int gi = 0; gi < nb_strengths - 1; gi++) {
            const uint64_t c =
                ycols[(size_t)cols->pos0[best_lev0[gi]] * stride + s] +
                uvcols[(size_t)cols->pos1[best_lev1[gi]] * stride + s];
            if (c < bc) {
              bc = c;
              cnt = 1;
              slot = gi;
            } else if (c == bc) {
              cnt++;
              if (slot < 0) slot = gi;
            }
          }
          best_sb[s] = bc;
          min_count[s] = (uint8_t)cnt;
          win_slot[s] = (int8_t)slot;
        } else if (win_slot[s] < 0) {
          for (int gi = 0; gi < nb_strengths - 1; gi++) {
            const uint64_t c =
                ycols[(size_t)cols->pos0[best_lev0[gi]] * stride + s] +
                uvcols[(size_t)cols->pos1[best_lev1[gi]] * stride + s];
            if (c == best_sb[s]) {
              win_slot[s] = (int8_t)gi;
              break;
            }
          }
        }
      }
    }
    best_tot_mse = search_one_dual(best_lev0, best_lev1, nb_strengths - 1,
                                   cols, use_maint ? best_sb : NULL, NULL, 0);
    if (use_maint) {
      const int new_l0 = best_lev0[nb_strengths - 1];
      const int new_l1 = best_lev1[nb_strengths - 1];
      const uint64_t *const new_y =
          ycols + (size_t)cols->pos0[new_l0] * stride;
      const uint64_t *const new_uv =
          uvcols + (size_t)cols->pos1[new_l1] * stride;
      for (int s = 0; s < sb_count; s++) {
        const uint64_t nc = new_y[s] + new_uv[s];
        if (nc < best_sb[s]) {
          best_sb[s] = nc;
          min_count[s] = 1;
          win_slot[s] = (int8_t)(nb_strengths - 1);
        } else if (nc == best_sb[s]) {
          min_count[s]++;
          if (win_slot[s] < 0) win_slot[s] = (int8_t)(nb_strengths - 1);
        }
      }
    }
    memcpy(lev0_hist[i + 1], best_lev0, nb_strengths * sizeof(best_lev0[0]));
    memcpy(lev1_hist[i + 1], best_lev1, nb_strengths * sizeof(best_lev1[0]));
    cost_hist[i + 1] = best_tot_mse;
  }
  if (state) avm_free(state);
  return best_tot_mse;
}

typedef void (*copy_fn_t)(uint16_t *dst, int dstride, const void *src,
                          int src_voffset, int src_hoffset, int sstride,
                          int vsize, int hsize);
typedef uint64_t (*compute_cdef_dist_t)(void *dst, int dstride, uint16_t *src,
                                        cdef_list *dlist, int cdef_count,
                                        BLOCK_SIZE bsize, int coeff_shift,
                                        int row, int col);

static void copy_sb16_16_highbd(uint16_t *dst, int dstride, const void *src,
                                int src_voffset, int src_hoffset, int sstride,
                                int vsize, int hsize) {
  int r;
  const uint16_t *src16 = (uint16_t *)src;
  const uint16_t *base = &src16[src_voffset * sstride + src_hoffset];
  for (r = 0; r < vsize; r++)
    memcpy(dst + r * dstride, base + r * sstride, hsize * sizeof(*base));
}

static INLINE void init_src_params(int *src_stride, int *width, int *height,
                                   int *width_log2, int *height_log2,
                                   BLOCK_SIZE bsize) {
  *src_stride = block_size_wide[bsize];
  *width = block_size_wide[bsize];
  *height = block_size_high[bsize];
  *width_log2 = MI_SIZE_LOG2 + mi_size_wide_log2[bsize];
  *height_log2 = MI_SIZE_LOG2 + mi_size_high_log2[bsize];
}

// The filter only reads taps up to two rows/columns outside the copied
// rectangle. Partial 8x8 edge blocks can extend four pixels past the copied
// content when the frame dimension is not a multiple of eight, so keep a halo
// of eight samples around the rectangle instead of clearing the whole
// MAX_SB_SIZE scratch buffer.
#define CDEF_HALO_MARGIN 8
static void fill_cdef_halo(uint16_t *inbuf, int r0, int c0, int h, int w) {
  const int rows = (1 << MAX_SB_SIZE_LOG2) + 2 * CDEF_VBORDER;
  const int rs = AVMMAX(0, r0 - CDEF_HALO_MARGIN);
  const int cs = AVMMAX(0, c0 - CDEF_HALO_MARGIN);
  const int re = AVMMIN(rows, r0 + h + CDEF_HALO_MARGIN);
  const int ce = AVMMIN(CDEF_BSTRIDE, c0 + w + CDEF_HALO_MARGIN);
  uint16_t *row;
  for (int r = rs; r < r0; r++) {
    row = inbuf + r * CDEF_BSTRIDE;
    for (int c = cs; c < ce; c++) row[c] = CDEF_VERY_LARGE;
  }
  for (int r = r0 + h; r < re; r++) {
    row = inbuf + r * CDEF_BSTRIDE;
    for (int c = cs; c < ce; c++) row[c] = CDEF_VERY_LARGE;
  }
  const int r_end = AVMMIN(r0 + h, rows);
  for (int r = r0; r < r_end; r++) {
    row = inbuf + r * CDEF_BSTRIDE;
    for (int c = cs; c < c0; c++) row[c] = CDEF_VERY_LARGE;
    for (int c = c0 + w; c < ce; c++) row[c] = CDEF_VERY_LARGE;
  }
}

/* Compute MSE only on the blocks we filtered. */
static uint64_t compute_cdef_dist_highbd(void *dst, int dstride, uint16_t *src,
                                         cdef_list *dlist, int cdef_count,
                                         BLOCK_SIZE bsize, int coeff_shift,
                                         int row, int col) {
  assert(bsize == BLOCK_4X4 || bsize == BLOCK_4X8 || bsize == BLOCK_8X4 ||
         bsize == BLOCK_8X8);
  uint64_t sum = 0;
  int bi, bx, by;
  uint16_t *dst16 = (uint16_t *)dst;
  uint16_t *dst_buff = &dst16[row * dstride + col];
  int src_stride, width, height, width_log2, height_log2;
  init_src_params(&src_stride, &width, &height, &width_log2, &height_log2,
                  bsize);
  for (bi = 0; bi < cdef_count; bi++) {
    by = dlist[bi].by;
    bx = dlist[bi].bx;
    sum += avm_mse_wxh_16bit_highbd(
        &dst_buff[(by << height_log2) * dstride + (bx << width_log2)], dstride,
        &src[bi << (height_log2 + width_log2)], src_stride, width, height);
  }
  return sum >> 2 * coeff_shift;
}

static INLINE void fill_cdef_rect(uint16_t *dst, int dstride, int v, int h,
                                  uint16_t val) {
  for (int i = 0; i < v; ++i) {
    uint16_t *const row = dst + i * dstride;
    for (int j = 0; j < h; ++j) row[j] = val;
  }
}

/* Distortion of listed blocks taken directly from the staged input (the
   primary and secondary strengths are both zero, so filtering is the
   identity).  The zero-strength call otherwise copies every listed block
   into the temporary buffer before computing the same error. */
static uint64_t compute_cdef_dist_staged_highbd(
    uint16_t *ref, int ref_stride, const uint16_t *in, int in_stride,
    cdef_list *dlist, int cdef_count, BLOCK_SIZE bsize, int coeff_shift,
    int row, int col) {
  int src_stride, width, height, width_log2, height_log2;
  init_src_params(&src_stride, &width, &height, &width_log2, &height_log2,
                  bsize);
  (void)src_stride;
  uint64_t sum = 0;
  for (int bi = 0; bi < cdef_count; bi++) {
    const int by = dlist[bi].by;
    const int bx = dlist[bi].bx;
    const uint16_t *src =
        &in[((by << height_log2) * in_stride) + (bx << width_log2)];
    const uint16_t *dst =
        &ref[(row + (by << height_log2)) * ref_stride + col +
             (bx << width_log2)];
    for (int iy = 0; iy < height; iy++) {
      for (int ix = 0; ix < width; ix++) {
        const int e =
            (int)dst[iy * ref_stride + ix] - (int)src[iy * in_stride + ix];
        sum += e * e;
      }
    }
  }
  return sum >> (2 * coeff_shift);
}

static int sb_all_skip(const CommonModeInfoParams *const mi_params, int mi_row,
                       int mi_col) {
  const int maxr = AVMMIN(mi_params->mi_rows - mi_row, MI_SIZE_64X64);
  const int maxc = AVMMIN(mi_params->mi_cols - mi_col, MI_SIZE_64X64);
  const int stride = mi_params->mi_stride;
  MB_MODE_INFO **grid = mi_params->mi_grid_base + mi_row * stride + mi_col;
  /* Every MI cell covered by a coded block owns the same mode-info record, so
     only the first cell of each horizontal ownership run, and the first row
     where a run differs from the row above, needs its skip flag read. */
  const MB_MODE_INFO *owner[MI_SIZE_64X64];
  for (int c = 0; c < maxc; ++c) owner[c] = NULL;
  for (int r = 0; r < maxr; ++r, grid += stride) {
    const MB_MODE_INFO *left = NULL;
    for (int c = 0; c < maxc; ++c) {
      const MB_MODE_INFO *const mbmi = grid[c];
      if (mbmi == left || mbmi == owner[c]) {
        left = mbmi;
        continue;
      }
      if (!mbmi->skip_txfm[PLANE_TYPE_Y]) return 0;
      left = mbmi;
      owner[c] = mbmi;
    }
  }
  return 1;
}

static void pick_cdef_from_qp(AV2_COMMON *const cm) {
  const int bd = cm->seq_params.bit_depth;
  const int q = av2_ac_quant_QTX(cm->quant_params.base_qindex, 0, 0, bd) >>
                (bd - 8 + QUANT_TABLE_BITS);
  CdefInfo *const cdef_info = &cm->cdef_info;
  cdef_info->nb_cdef_strengths = 1;

  int damping_offset =
      clamp(cm->quant_params.base_qindex -
                (cm->seq_params.bit_depth == AVM_BITS_8    ? 0
                 : cm->seq_params.bit_depth == AVM_BITS_10 ? 2 * MAXQ_OFFSET
                                                           : 4 * MAXQ_OFFSET),
            MINQ, MAXQ_8_BITS) >>
      6;
  cdef_info->cdef_damping = AVMMIN(3 + damping_offset, 6);

  int predicted_y_f1 = 0;
  int predicted_y_f2 = 0;
  int predicted_uv_f1 = 0;
  int predicted_uv_f2 = 0;
  avm_clear_system_state();
  if (!frame_is_intra_only(cm)) {
    predicted_y_f1 = clamp((int)roundf(q * q * -0.0000023593946f +
                                       q * 0.0068615186f + 0.02709886f),
                           0, 15);
    predicted_y_f2 = clamp((int)roundf(q * q * -0.00000057629734f +
                                       q * 0.0013993345f + 0.03831067f),
                           0, 3);
    predicted_uv_f1 = clamp((int)roundf(q * q * -0.0000007095069f +
                                        q * 0.0034628846f + 0.00887099f),
                            0, 15);
    predicted_uv_f2 = clamp((int)roundf(q * q * 0.00000023874085f +
                                        q * 0.00028223585f + 0.05576307f),
                            0, 3);
  } else {
    predicted_y_f1 = clamp(
        (int)roundf(q * q * 0.0000033731974f + q * 0.008070594f + 0.0187634f),
        0, 15);
    predicted_y_f2 = clamp(
        (int)roundf(q * q * 0.0000029167343f + q * 0.0027798624f + 0.0079405f),
        0, 3);
    predicted_uv_f1 = clamp(
        (int)roundf(q * q * -0.0000130790995f + q * 0.012892405f - 0.00748388f),
        0, 15);
    predicted_uv_f2 = clamp((int)roundf(q * q * 0.0000032651783f +
                                        q * 0.00035520183f + 0.00228092f),
                            0, 3);
  }
  cdef_info->cdef_strengths[0] =
      predicted_y_f1 * CDEF_SEC_STRENGTHS + predicted_y_f2;
  cdef_info->cdef_uv_strengths[0] =
      predicted_uv_f1 * CDEF_SEC_STRENGTHS + predicted_uv_f2;

  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int nvfb = (mi_params->mi_rows + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
  const int nhfb = (mi_params->mi_cols + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
  MB_MODE_INFO **mbmi = mi_params->mi_grid_base;
  for (int r = 0; r < nvfb; ++r) {
    for (int c = 0; c < nhfb; ++c) {
      if (cm->bru.enabled &&
          mbmi[MI_SIZE_64X64 * c]->sb_active_mode != BRU_ACTIVE_SB) {
        mbmi[MI_SIZE_64X64 * c]->cdef_strength = -1;
      } else
        mbmi[MI_SIZE_64X64 * c]->cdef_strength = 0;
    }
    mbmi += MI_SIZE_64X64 * mi_params->mi_stride;
  }

  cdef_info->cdef_frame_enable =
      (cdef_info->nb_cdef_strengths > 1 || cdef_info->cdef_strengths[0] ||
       cdef_info->cdef_uv_strengths[0]);
}

static AVM_INLINE void reset_frame_mi_cdef_strength(AV2_COMMON *cm) {
  CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int mi_rows = mi_params->mi_rows;
  const int mi_cols = mi_params->mi_cols;
  const int mi_stride = mi_params->mi_stride;
  for (int mi_row = 0; mi_row < mi_rows; mi_row++) {
    MB_MODE_INFO *prev = NULL;
    for (int mi_col = 0; mi_col < mi_cols; mi_col++) {
      const int grid_idx = mi_row * mi_stride + mi_col;
      MB_MODE_INFO *const mbmi = mi_params->mi_grid_base[grid_idx];
      if (mbmi != prev) {
        mbmi->cdef_strength = -1;
        prev = mbmi;
      }
    }
  }
}

typedef struct {
  int fbr;
  int fbc;
  int idx;
  int dlist_offset;
  int dlist_count;
  int step_r;
  int xsize;
  // Estimated evaluation cost: block area, active strengths and planes.
  int64_t weight;
} CdefSbUnit;

typedef struct {
  int valid;
  int row;
  int col;
  int width;
} CdefHaloKey;

typedef struct {
  int unit_begin;
  int unit_count;
  int64_t weight;
} CdefEvalJob;

typedef struct {
  int job_begin;
  int job_end;
} CdefRange;

typedef struct {
  AV2_COMMON *cm;
  const YV12_BUFFER_CONFIG *frame;
  const YV12_BUFFER_CONFIG *ref;
  MACROBLOCKD *xd;
  const CdefSbUnit *units;
  const CdefEvalJob *jobs;
  int num_jobs;
  int nthreads;
  int worker;
  // Work-stealing range ticket and precomputed range list over the job list.
  int *next_range;
  const CdefRange *ranges;
  int num_ranges;
  int64_t total_weight;
  int pick_method;
  int total_strengths;
  const uint8_t *pri_strengths;
  const uint8_t *sec_strengths;
  const uint8_t *zero_strengths;
  int damping;
  int coeff_shift;
  int num_planes;
  const CommonModeInfoParams *mi_params;
  int nvfb;
  int nhfb;
  uint64_t (*mse0)[TOTAL_STRENGTHS];
  uint64_t (*mse1)[TOTAL_STRENGTHS];
  int *sb_index;
  const cdef_list *unit_dlists;
  uint16_t *ref_buffer[3];
  int ref_stride[3];
  int bsize[3];
  int xdec[3];
  int ydec[3];
  int mi_wide_l2[3];
  int mi_high_l2[3];
  CdefHaloKey *halo_keys;
  uint16_t *halo_rows;
  int halo_entries;
  uint64_t unfiltered_sum;
} CdefCtx;

static void cdef_lfmt_qos(void) {
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

static int cdef_dual_lane_hook(void *arg1, void *arg2) {
  (void)arg2;
  cdef_lfmt_qos();
  CdefDualLaneTask *const t = (CdefDualLaneTask *)arg1;
  cdef_dual_scan_rows(t->cols, t->best_mse, t->active, t->active_n, t->suffix,
                      t->min_uv, t->fixed_sum, t->seed_pos, t->jp_begin,
                      t->jp_end, &t->best);
  return 1;
}

typedef struct {
  int fbr_begin;
  int fbr_end;
  CdefSbUnit *units;
  int units_capacity;
  int num_units;
  cdef_list *dlists;
  int dlists_capacity;
  int num_dlists;
  MB_MODE_INFO **bru_inactive;
  int bru_capacity;
  int num_bru;
} CdefCollectBand;

typedef struct {
  AV2_COMMON *cm;
  const CommonModeInfoParams *mi_params;
  int nvfb;
  int nhfb;
  int total_strengths;
  int num_planes;
  CdefCollectBand *band;
} CdefCollectTask;

static void cdef_collect_band_scan(const CdefCollectTask *const task) {
  AV2_COMMON *const cm = task->cm;
  const CommonModeInfoParams *const mi_params = task->mi_params;
  const int nhfb = task->nhfb;
  const int total_strengths = task->total_strengths;
  const int num_planes = task->num_planes;
  CdefCollectBand *const band = task->band;
  int count = 0;
  int dlist_count = 0;
  int bru_count = 0;
  for (int fbr = band->fbr_begin; fbr < band->fbr_end; ++fbr) {
    for (int fbc = 0; fbc < nhfb; ++fbc) {
      if (cm->cdef_info.cdef_on_skip_txfm_frame_enable == 0 &&
          sb_all_skip(mi_params, fbr * MI_SIZE_64X64, fbc * MI_SIZE_64X64)) {
        continue;
      }
      MB_MODE_INFO *const mbmi =
          mi_params->mi_grid_base[MI_SIZE_64X64 * fbr * mi_params->mi_stride +
                                  MI_SIZE_64X64 * fbc];
      if (cm->bru.enabled && mbmi->sb_active_mode != BRU_ACTIVE_SB) {
        band->bru_inactive[bru_count++] = mbmi;
        continue;
      }
      BLOCK_SIZE bs = mbmi->sb_type[PLANE_TYPE_Y];
      if (bs > BLOCK_64X64 && bs <= BLOCK_256X256) {
        const int bw = block_size_wide[bs];
        const int bh = block_size_high[bs];
        if ((bw == 256 && (fbc & 3)) || (bh == 256 && (fbr & 3))) continue;
        if ((bw == 128 && (fbc & 1)) || (bh == 128 && (fbr & 1))) continue;
      } else {
        bs = BLOCK_64X64;
      }
      const int unit_w = block_size_wide[bs];
      const int unit_h = block_size_high[bs];
      const int clip_w =
          AVMMIN(unit_w, (mi_params->mi_cols - MI_SIZE_64X64 * fbc) * MI_SIZE);
      const int clip_h =
          AVMMIN(unit_h, (mi_params->mi_rows - MI_SIZE_64X64 * fbr) * MI_SIZE);
      const int64_t blocks_8x8 =
          (int64_t)(AVMMAX(clip_w, 0) >> 3) * AVMMAX(clip_h >> 3, 0);
      int step_r = 1;
      int nhb = AVMMIN(MI_SIZE_64X64, mi_params->mi_cols - MI_SIZE_64X64 * fbc);
      int hb_step = 1;
      if (bs > BLOCK_64X64 && bs <= BLOCK_256X256) {
        if (unit_h == 256) {
          step_r = 4;
        } else if (unit_h == 128) {
          step_r = 2;
        }
        if (unit_w == 256) {
          nhb = AVMMIN(MI_SIZE_256X256,
                       mi_params->mi_cols - MI_SIZE_64X64 * fbc);
          hb_step = 4;
        } else if (unit_w == 128) {
          nhb = AVMMIN(MI_SIZE_128X128,
                       mi_params->mi_cols - MI_SIZE_64X64 * fbc);
          hb_step = 2;
        }
      }
      const int xoff = CDEF_HBORDER * (fbc != 0);
      const int xsize =
          (nhb << MI_SIZE_LOG2) + CDEF_HBORDER * (fbc + hb_step < nhfb) + xoff;
      const int unit_offset = dlist_count;
      const int list_count = av2_cdef_compute_sb_list(
          cm, mi_params, fbr * MI_SIZE_64X64, fbc * MI_SIZE_64X64,
          band->dlists + unit_offset, bs, num_planes);
      dlist_count += list_count;
      const int64_t filter_cost =
          (int64_t)list_count * total_strengths * num_planes;
      CdefSbUnit *const u = &band->units[count];
      u->fbr = fbr;
      u->fbc = fbc;
      u->idx = count;
      u->dlist_offset = unit_offset;
      u->dlist_count = list_count;
      u->step_r = step_r;
      u->xsize = xsize;
      u->weight = AVMMAX(blocks_8x8 + filter_cost, (int64_t)1);
      count++;
    }
  }
  band->num_units = count;
  band->num_dlists = dlist_count;
  band->num_bru = bru_count;
}

static int cdef_collect_band_hook(void *arg1, void *arg2) {
  (void)arg2;
  cdef_lfmt_qos();
  cdef_collect_band_scan((const CdefCollectTask *)arg1);
  return 1;
}

// Enumerates the filter blocks that the serial search would visit, in the same
// raster order, and records the index of each block in the MSE arrays. Bands
// scan into private descriptors without mode-info writes; the caller prefixes
// their lengths, compacts in raster order and commits BRU-inactive stores.
// The exact filter-block lists are retained for evaluation and the dispatch
// weight uses their lengths plus the halo area.
static int cdef_collect_sbs(AV2_COMP *cpi, AV2_COMMON *cm,
                            const CommonModeInfoParams *mi_params, int nvfb,
                            int nhfb, int total_strengths, int num_planes,
                            int lfmt_threads, CdefSbUnit **out,
                            cdef_list **out_dlists) {
  const int max_sbs = nvfb * nhfb;
  int bands = lfmt_threads > 1 ? lfmt_threads : 1;
  if (bands > nvfb) bands = nvfb;
  if (bands < 1) bands = 1;
  if (bands == 1) {
    CdefSbUnit *units =
        (CdefSbUnit *)avm_malloc((size_t)(max_sbs > 0 ? max_sbs : 1) *
                                 sizeof(*units));
    cdef_list *dlists =
        (cdef_list *)avm_malloc(((size_t)max_sbs * 64 + 64) * sizeof(*dlists));
    MB_MODE_INFO **bru = (MB_MODE_INFO **)avm_malloc(
        (size_t)(max_sbs > 0 ? max_sbs : 1) * sizeof(*bru));
    CdefCollectBand band;
    memset(&band, 0, sizeof(band));
    band.fbr_begin = 0;
    band.fbr_end = nvfb;
    band.units = units;
    band.units_capacity = max_sbs;
    band.dlists = dlists;
    band.dlists_capacity = max_sbs * 64 + 64;
    band.bru_inactive = bru;
    band.bru_capacity = max_sbs;
    CdefCollectTask task;
    task.cm = cm;
    task.mi_params = mi_params;
    task.nvfb = nvfb;
    task.nhfb = nhfb;
    task.total_strengths = total_strengths;
    task.num_planes = num_planes;
    task.band = &band;
    cdef_collect_band_scan(&task);
    for (int k = 0; k < band.num_bru; ++k) {
      band.bru_inactive[k]->cdef_strength = -1;
    }
    avm_free(bru);
    *out = units;
    *out_dlists = dlists;
    return band.num_units;
  }

  CdefCollectBand *band_infos = (CdefCollectBand *)avm_calloc(
      (size_t)bands, sizeof(*band_infos));
  CdefCollectTask *tasks =
      (CdefCollectTask *)avm_malloc((size_t)bands * sizeof(*tasks));
  int total_units = 0;
  int total_dlists = 0;
  for (int b = 0; b < bands; ++b) {
    CdefCollectBand *const bi = &band_infos[b];
    bi->fbr_begin = (b * nvfb) / bands;
    bi->fbr_end = ((b + 1) * nvfb) / bands;
    const int rows = bi->fbr_end - bi->fbr_begin;
    const int cells = rows * nhfb;
    bi->units_capacity = cells > 0 ? cells : 1;
    // A unit starting in this band can extend up to a 256x256 block, four
    // filter-block rows, so reserve the extra rows in the list pool.
    bi->dlists_capacity = (rows + 4) * nhfb * 64 + 64;
    bi->bru_capacity = cells > 0 ? cells : 1;
    bi->units = (CdefSbUnit *)avm_malloc(
        (size_t)bi->units_capacity * sizeof(*bi->units));
    bi->dlists = (cdef_list *)avm_malloc(
        (size_t)bi->dlists_capacity * sizeof(*bi->dlists));
    bi->bru_inactive = (MB_MODE_INFO **)avm_malloc(
        (size_t)bi->bru_capacity * sizeof(*bi->bru_inactive));
    tasks[b].cm = cm;
    tasks[b].mi_params = mi_params;
    tasks[b].nvfb = nvfb;
    tasks[b].nhfb = nhfb;
    tasks[b].total_strengths = total_strengths;
    tasks[b].num_planes = num_planes;
    tasks[b].band = bi;
  }
  AVxWorker *const workers = av2_lfmt_pool_get(cpi, bands);
  int had_error = 0;
  if (workers != NULL) {
    const AVxWorkerInterface *const winterface = avm_get_worker_interface();
    for (int i = 1; i < bands; ++i) {
      AVxWorker *const worker = &workers[i - 1];
      worker->hook = cdef_collect_band_hook;
      worker->data1 = &tasks[i];
      worker->data2 = NULL;
      av2_lfmt_launch(worker);
    }
    av2_lfmt_team_end();
    cdef_collect_band_hook(&tasks[0], NULL);
    for (int i = 1; i < bands; ++i) {
      had_error |= !winterface->sync(&workers[i - 1]);
    }
  } else {
    for (int b = 0; b < bands; ++b) {
      cdef_collect_band_hook(&tasks[b], NULL);
    }
  }
  for (int b = 0; b < bands; ++b) {
    total_units += band_infos[b].num_units;
    total_dlists += band_infos[b].num_dlists;
  }
  CdefSbUnit *units = (CdefSbUnit *)avm_malloc(
      (size_t)(total_units > 0 ? total_units : 1) * sizeof(*units));
  cdef_list *dlists = (cdef_list *)avm_malloc(
      (size_t)(total_dlists > 0 ? total_dlists : 1) * sizeof(*dlists));
  int out_unit_count = 0;
  int out_dlist_count = 0;
  for (int b = 0; b < bands; ++b) {
    CdefCollectBand *const bi = &band_infos[b];
    for (int k = 0; k < bi->num_units; ++k) {
      CdefSbUnit u = bi->units[k];
      const int old_offset = u.dlist_offset;
      const int count = u.dlist_count;
      u.idx = out_unit_count;
      u.dlist_offset = out_dlist_count;
      if (count > 0) {
        memcpy(dlists + out_dlist_count, bi->dlists + old_offset,
               (size_t)count * sizeof(*dlists));
      }
      out_dlist_count += count;
      units[out_unit_count++] = u;
    }
  }
  for (int b = 0; b < bands; ++b) {
    CdefCollectBand *const bi = &band_infos[b];
    for (int k = 0; k < bi->num_bru; ++k) {
      bi->bru_inactive[k]->cdef_strength = -1;
    }
    avm_free(bi->bru_inactive);
    avm_free(bi->dlists);
    avm_free(bi->units);
  }
  avm_free(tasks);
  avm_free(band_infos);
  if (had_error) {
    avm_free(dlists);
    avm_free(units);
    avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                       "AV2_LFMT CDEF collect worker failed");
  }
  *out = units;
  *out_dlists = dlists;
  return out_unit_count;
}

// Orders units by descending estimated work, keeping original raster order
// for ties; results are stored by each unit's original index.
static int cdef_unit_weight_cmp(const void *a, const void *b) {
  const CdefSbUnit *ua = (const CdefSbUnit *)a;
  const CdefSbUnit *ub = (const CdefSbUnit *)b;
  if (ua->weight != ub->weight) return ua->weight < ub->weight ? 1 : -1;
  if (ua->idx != ub->idx) return ua->idx < ub->idx ? -1 : 1;
  return 0;
}


static void cdef_eval_sb(const CdefCtx *ctx, const CdefSbUnit *sb,
                         uint64_t *unfiltered_out) {
  const int fbr = sb->fbr;
  const int fbc = sb->fbc;
  const int sb_count = sb->idx;
  const CommonModeInfoParams *const mi_params = ctx->mi_params;
  MACROBLOCKD *xd = ctx->xd;
  copy_fn_t copy_fn = copy_sb16_16_highbd;
  compute_cdef_dist_t compute_cdef_dist_fn = compute_cdef_dist_highbd;
  DECLARE_ALIGNED(32, uint16_t, tmp_dst[1 << (MAX_SB_SIZE_LOG2 * 2)]);
  DECLARE_ALIGNED(32, uint16_t, inbuf[CDEF_INBUF_SIZE]);
  uint16_t *const in = inbuf + CDEF_VBORDER * CDEF_BSTRIDE + CDEF_HBORDER;
  int dir[CDEF_NBLOCKS][CDEF_NBLOCKS] = { { 0 } };
  int var[CDEF_NBLOCKS][CDEF_NBLOCKS] = { { 0 } };

  MB_MODE_INFO *const mbmi =
      mi_params->mi_grid_base[MI_SIZE_64X64 * fbr * mi_params->mi_stride +
                              MI_SIZE_64X64 * fbc];
  BLOCK_SIZE bs = mbmi->sb_type[PLANE_TYPE_Y];
  int nhb = AVMMIN(MI_SIZE_64X64, mi_params->mi_cols - MI_SIZE_64X64 * fbc);
  int nvb = AVMMIN(MI_SIZE_64X64, mi_params->mi_rows - MI_SIZE_64X64 * fbr);
  int hb_step = 1;
  int vb_step = 1;
  if (bs > BLOCK_64X64 && bs <= BLOCK_256X256) {
    if (block_size_wide[bs] == 256) {
      nhb = AVMMIN(MI_SIZE_256X256, mi_params->mi_cols - MI_SIZE_64X64 * fbc);
      hb_step = 4;
    }
    if (block_size_high[bs] == 256) {
      nvb = AVMMIN(MI_SIZE_256X256, mi_params->mi_rows - MI_SIZE_64X64 * fbr);
      vb_step = 4;
    }
    if (block_size_wide[bs] == 128) {
      nhb = AVMMIN(MI_SIZE_128X128, mi_params->mi_cols - MI_SIZE_64X64 * fbc);
      hb_step = 2;
    }
    if (block_size_high[bs] == 128) {
      nvb = AVMMIN(MI_SIZE_128X128, mi_params->mi_rows - MI_SIZE_64X64 * fbr);
      vb_step = 2;
    }
  } else {
    bs = BLOCK_64X64;
  }

  cdef_list local_dlist[MI_SIZE_256X256 * MI_SIZE_256X256];
  cdef_list *dlist = local_dlist;
  int cdef_count;
  if (ctx->unit_dlists != NULL) {
    dlist = (cdef_list *)(ctx->unit_dlists + sb->dlist_offset);
    cdef_count = sb->dlist_count;
  } else {
    cdef_count = av2_cdef_compute_sb_list(
        ctx->cm, mi_params, fbr * MI_SIZE_64X64, fbc * MI_SIZE_64X64, dlist,
        bs, ctx->num_planes);
  }
  const int yoff = CDEF_VBORDER * (fbr != 0);
  const int xoff = CDEF_HBORDER * (fbc != 0);
  int dirinit = 0;
  for (int pli = 0; pli < ctx->num_planes; pli++) {
    const int block_h = nvb << ctx->mi_high_l2[pli];
    const int ysize = block_h + CDEF_VBORDER * (fbr + vb_step < ctx->nvfb) +
                      yoff;
    const int xsize = (nhb << ctx->mi_wide_l2[pli]) +
                      CDEF_HBORDER * (fbc + hb_step < ctx->nhfb) + xoff;
    const int row = fbr * MI_SIZE_64X64 << ctx->mi_high_l2[pli];
    const int col = fbc * MI_SIZE_64X64 << ctx->mi_wide_l2[pli];
    fill_cdef_halo(inbuf, CDEF_VBORDER - yoff, CDEF_HBORDER - xoff, ysize,
                   xsize);
    const int c0 = CDEF_HBORDER - xoff;
    int halo_idx = -1;
    uint16_t *hrows = NULL;
    if (ctx->halo_keys != NULL && ctx->halo_rows != NULL) {
      halo_idx = fbc * ctx->num_planes + pli;
      const CdefHaloKey *const k = &ctx->halo_keys[halo_idx];
      if (yoff == CDEF_VBORDER && block_h >= CDEF_VBORDER && k->valid &&
          k->row == row - yoff && k->col == col - xoff &&
          k->width == xsize) {
        hrows = ctx->halo_rows + (size_t)halo_idx * CDEF_VBORDER * CDEF_BSTRIDE;
      }
    }
    if (hrows != NULL) {
      const int r0 = CDEF_VBORDER - yoff;
      for (int rr = 0; rr < yoff; ++rr) {
        memcpy(inbuf + (r0 + rr) * CDEF_BSTRIDE + c0,
               hrows + rr * CDEF_BSTRIDE + c0,
               (size_t)xsize * sizeof(uint16_t));
      }
      copy_fn(&in[-xoff], CDEF_BSTRIDE, xd->plane[pli].dst.buf, row,
              col - xoff, xd->plane[pli].dst.stride, ysize - yoff, xsize);
    } else {
      copy_fn(&in[(-yoff * CDEF_BSTRIDE - xoff)], CDEF_BSTRIDE,
              xd->plane[pli].dst.buf, row - yoff, col - xoff,
              xd->plane[pli].dst.stride, ysize, xsize);
    }
    if (halo_idx >= 0 && block_h >= CDEF_VBORDER) {
      CdefHaloKey *const k = &ctx->halo_keys[halo_idx];
      uint16_t *const dst =
          ctx->halo_rows + (size_t)halo_idx * CDEF_VBORDER * CDEF_BSTRIDE;
      for (int rr = 0; rr < CDEF_VBORDER; ++rr) {
        memcpy(dst + rr * CDEF_BSTRIDE + c0,
               inbuf + (block_h + rr) * CDEF_BSTRIDE + c0,
               (size_t)xsize * sizeof(uint16_t));
      }
      k->valid = 1;
      k->row = row + block_h - CDEF_VBORDER;
      k->col = col - xoff;
      k->width = xsize;
    }
    for (int gi = 0; gi < ctx->total_strengths; gi++) {
      const int pri_strength = ctx->pri_strengths[gi];
      const int sec_strength = ctx->sec_strengths[gi];
      uint64_t curr_mse;
      if (ctx->zero_strengths[gi]) {
        /* Leaving dirinit/var untouched here keeps the direction
           initialization for later strengths identical to the copy-through
           path of av2_cdef_filter_fb. */
        curr_mse = compute_cdef_dist_staged_highbd(
            ctx->ref_buffer[pli], ctx->ref_stride[pli], in, CDEF_BSTRIDE,
            dlist, cdef_count, ctx->bsize[pli], ctx->coeff_shift, row, col);
      } else {
        av2_cdef_filter_fb(
            NULL, tmp_dst, CDEF_BSTRIDE, in, ctx->xdec[pli], ctx->ydec[pli],
            dir, &dirinit, var, pli, dlist, cdef_count, pri_strength,
            sec_strength, ctx->damping, ctx->coeff_shift);
        curr_mse = compute_cdef_dist_fn(
            ctx->ref_buffer[pli], ctx->ref_stride[pli], tmp_dst, dlist,
            cdef_count, ctx->bsize[pli], ctx->coeff_shift, row, col);
      }
      if (gi == 0) *unfiltered_out += curr_mse;
      if (pli == 0)
        ctx->mse0[sb_count][gi] = curr_mse;
      else if (pli == 1)
        ctx->mse1[sb_count][gi] = curr_mse;
      else
        ctx->mse1[sb_count][gi] += curr_mse;
    }
  }
  ctx->sb_index[sb_count] =
      MI_SIZE_64X64 * fbr * mi_params->mi_stride + MI_SIZE_64X64 * fbc;
}

static int cdef_eval_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  cdef_lfmt_qos();
  CdefCtx *ctx = (CdefCtx *)arg1;
  uint64_t unfiltered = 0;
  const int num_ranges = ctx->num_ranges;
  int *const next_range = ctx->next_range;
  for (;;) {
    const int r = __atomic_fetch_add(next_range, 1, __ATOMIC_RELAXED);
    if (r >= num_ranges) break;
    const CdefRange range = ctx->ranges[r];
    for (int j = range.job_begin; j < range.job_end; ++j) {
      const CdefEvalJob *const job = &ctx->jobs[j];
      const int job_end = job->unit_begin + job->unit_count;
      for (int k = job->unit_begin; k < job_end; ++k) {
        cdef_eval_sb(ctx, &ctx->units[k], &unfiltered);
      }
    }
  }
  ctx->unfiltered_sum = unfiltered;
  return 1;
}

typedef struct {
  uint64_t rate_cost;
  uint64_t tot_mse;
  uint64_t rd;
  int is_cdef_on;
  int valid;
} CdefSimResult;

typedef struct {
  const CdefDualCols *dual_cols;
  uint64_t(*mse0)[TOTAL_STRENGTHS];
  uint64_t(*mse1)[TOTAL_STRENGTHS];
  AV2_COMMON *cm;
  const CommonModeInfoParams *mi_params;
  const int *sb_index;
  int *sim_gi;
  int8_t *strength_map;
  int nvfb;
  int nhfb;
  int num_planes;
  int rdmult;
  int nb_strengths;
  int slot;
  int dual;
  const int *greedy_lev0;
  const int *greedy_lev1;
  const uint64_t *greedy_cost;
  CDEF_PICK_METHOD pick_method;
  int sb_count;
} CdefRefineJob;

typedef struct {
  int best_lev0[CDEF_MAX_STRENGTHS];
  int best_lev1[CDEF_MAX_STRENGTHS];
  uint64_t tot_mse;
  CdefSimResult sim;
} CdefRefineResult;

static AVM_INLINE int cdef_map_context(int fbr, int fbc, int nhfb,
                                       const int8_t *const map) {
  if (fbr > 0 && fbc > 0) {
    const int neighbor0 = map[fbr * nhfb + fbc - 1] == 0;
    const int neighbor1 = map[(fbr - 1) * nhfb + fbc] == 0;
    return neighbor0 && neighbor1 ? 3 : (neighbor0 || neighbor1);
  } else if (fbr > 0 || fbc > 0) {
    const int idx = fbr > 0 ? (fbr - 1) * nhfb + fbc : fbr * nhfb + fbc - 1;
    return map[idx] == 0 ? 2 : 0;
  }
  return 0;
}

static void cdef_map_write_block(const CommonModeInfoParams *const mi_params,
                                 int fbr, int fbc, int nhfb, int8_t *const map,
                                 int gi, BLOCK_SIZE bsize_y) {
  map[fbr * nhfb + fbc] = (int8_t)gi;
  if (bsize_y == BLOCK_256X256 || bsize_y == BLOCK_256X128 ||
      bsize_y == BLOCK_128X256 || bsize_y == BLOCK_128X128 ||
      bsize_y == BLOCK_128X64 || bsize_y == BLOCK_64X128) {
    const int bw = mi_size_wide[bsize_y];
    const int bh = mi_size_high[bsize_y];
    const int mi_row = fbr * MI_SIZE_64X64;
    const int mi_col = fbc * MI_SIZE_64X64;
    const int inside_w = AVMMIN(bw, mi_params->mi_cols - mi_col);
    const int inside_h = AVMMIN(bh, mi_params->mi_rows - mi_row);
    const int cells_x = (inside_w + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
    const int cells_y = (inside_h + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
    for (int y = 0; y < cells_y; ++y) {
      const int ry = fbr + y;
      if (ry >= (mi_params->mi_rows + MI_SIZE_64X64 - 1) / MI_SIZE_64X64)
        break;
      for (int x = 0; x < cells_x; ++x) {
        const int rx = fbc + x;
        if (rx >= nhfb) break;
        map[ry * nhfb + rx] = (int8_t)gi;
      }
    }
  }
}

static void cdef_simulate_strength_count(const CdefRefineJob *const job,
                                         const CdefRefineResult *const res,
                                         CdefSimResult *const out);

typedef struct {
  const CdefRefineJob *jobs;
  CdefRefineResult *results;
  uint64_t *best_buf;
  uint64_t *suffix_buf;
  int *active_buf;
  int stride;
  int num_jobs;
  int next_job;
} CdefRefineBatch;

static void cdef_simulate_strength_count(const CdefRefineJob *const job,
                                         const CdefRefineResult *const res,
                                         CdefSimResult *const out) {
  const int nb_strengths = job->nb_strengths;
  const int num_planes = job->num_planes;
  int best_lev0[CDEF_MAX_STRENGTHS];
  int best_lev1[CDEF_MAX_STRENGTHS] = { 0 };
  memcpy(best_lev0, res->best_lev0, nb_strengths * sizeof(best_lev0[0]));
  if (num_planes > 1) {
    memcpy(best_lev1, res->best_lev1, nb_strengths * sizeof(best_lev1[0]));
  }
  int luma_less4 = 0;
  int chroma_less4 = 0;
  for (int level = 0; level < nb_strengths; ++level) {
    if (best_lev0[level] < 4) luma_less4++;
    if (num_planes > 1 && best_lev1[level] < 4) chroma_less4++;
  }
  int luma_bits = luma_less4 * 2;
  luma_bits += (nb_strengths - luma_less4) * CDEF_STRENGTH_BITS;
  luma_bits += nb_strengths;
  int chroma_bits = 0;
  if (num_planes > 1) {
    chroma_bits += chroma_less4 * 2;
    chroma_bits += (nb_strengths - chroma_less4) * CDEF_STRENGTH_BITS;
    chroma_bits += nb_strengths;
  }
  const int is_cdef_on =
      (nb_strengths != 1 || best_lev0[0] || best_lev1[0]);
  const int cdef_on_bits = luma_bits + chroma_bits + 1 + 2 + 3;
  const int total_bits = is_cdef_on ? cdef_on_bits : 1;
  int rate_cost = av2_cost_literal(total_bits);
  uint64_t tot_mse = res->tot_mse;
  const int sb_count = job->sb_count;
  const CommonModeInfoParams *const mi_params = job->mi_params;
  if (is_cdef_on) {
    tot_mse = 0;
    avm_cdf_prob strength0_cdf[CDEF_STRENGTH_INDEX0_CTX][CDF_SIZE(2)];
    avm_cdf_prob cdef_cdf_local[CDEF_STRENGTHS_NUM - 1]
                              [CDF_SIZE(CDEF_STRENGTHS_NUM)];
    av2_copy(strength0_cdf, job->cm->fc->cdef_strength_index0_cdf);
    av2_copy(cdef_cdf_local, job->cm->fc->cdef_cdf);
    int8_t *const map = job->strength_map;
    memset(map, -1, (size_t)job->nvfb * job->nhfb);
    int cost_from_cdf[CDEF_STRENGTHS_NUM];
    if (nb_strengths > 2) {
      av2_cost_tokens_from_cdf(cost_from_cdf,
                               cdef_cdf_local[nb_strengths - 3],
                               CDEF_STRENGTHS_NUM, NULL);
    }
    for (int count_idx = 0; count_idx < sb_count; ++count_idx) {
      uint64_t best_mse = UINT64_MAX;
      uint64_t best_rdo = UINT64_MAX;
      int best_sb_rate_cost = 0;
      int best_gi = 0;
      const int pos = job->sb_index[count_idx];
      const int mi_row = pos / mi_params->mi_stride;
      const int mi_col = pos % mi_params->mi_stride;
      const int fbr = mi_row / MI_SIZE_64X64;
      const int fbc = mi_col / MI_SIZE_64X64;
      const int strength_index0_ctx =
          cdef_map_context(fbr, fbc, job->nhfb, map);
      int strength_index0_cost[2];
      if (nb_strengths >= 2) {
        av2_cost_tokens_from_cdf(strength_index0_cost,
                                 strength0_cdf[strength_index0_ctx], 2, NULL);
      }
      for (int gi = 0; gi < nb_strengths; ++gi) {
        uint64_t curr = job->mse0[count_idx][best_lev0[gi]];
        if (num_planes > 1) curr += job->mse1[count_idx][best_lev1[gi]];
        int sb_rate_cost = 0;
        if (nb_strengths >= 2) {
          if (gi == 0) {
            sb_rate_cost = strength_index0_cost[1];
          } else if (gi == 1 && nb_strengths == 2) {
            sb_rate_cost = strength_index0_cost[0];
          } else {
            sb_rate_cost = strength_index0_cost[0] + cost_from_cdf[gi - 1];
          }
        }
        const uint64_t curr_rdo = RDCOST(job->rdmult, sb_rate_cost, curr * 16);
        if (curr_rdo < best_rdo) {
          best_gi = gi;
          best_sb_rate_cost = sb_rate_cost;
          best_mse = curr;
          best_rdo = curr_rdo;
        }
      }
      rate_cost += best_sb_rate_cost;
      tot_mse += best_mse;
      if (nb_strengths == 2) job->sim_gi[count_idx] = best_gi;
      if (nb_strengths >= 2) {
        update_cdf(strength0_cdf[strength_index0_ctx], best_gi == 0, 2);
        if (nb_strengths > 2 && best_gi >= 1) {
          update_cdf(cdef_cdf_local[nb_strengths - 3], best_gi - 1,
                     nb_strengths - 1);
          av2_cost_tokens_from_cdf(cost_from_cdf,
                                   cdef_cdf_local[nb_strengths - 3],
                                   CDEF_STRENGTHS_NUM, NULL);
        }
      }
      BLOCK_SIZE bsize_y =
          mi_params->mi_grid_base[pos]->sb_type[PLANE_TYPE_Y];
      cdef_map_write_block(mi_params, fbr, fbc, job->nhfb, map, best_gi,
                           bsize_y);
    }
  }
  out->rate_cost = (uint64_t)rate_cost;
  out->tot_mse = tot_mse;
  out->rd = RDCOST(job->rdmult, rate_cost, tot_mse * 16);
  out->is_cdef_on = is_cdef_on;
  out->valid = 1;
}

static void cdef_refine_run_job(const CdefRefineBatch *const batch,
                                const CdefRefineJob *const job) {
  CdefRefineResult *const res = &batch->results[job->slot];
  memset(res, 0, sizeof(*res));
  if (job->dual) {
    CdefDualCols cols = *job->dual_cols;
    cols.best = batch->best_buf + (size_t)job->slot * batch->stride;
    cols.suffix =
        batch->suffix_buf + (size_t)job->slot * 2 * batch->stride;
    cols.active = (int *)(cols.suffix + batch->stride);
    res->tot_mse = joint_strength_search_dual(
        res->best_lev0, res->best_lev1, job->nb_strengths, &cols,
        job->greedy_lev0, job->greedy_lev1, job->greedy_cost);
  } else {
    res->tot_mse = joint_strength_search(
        res->best_lev0, job->nb_strengths, job->mse0, job->sb_count,
        job->pick_method, job->greedy_lev0, job->greedy_cost);
  }
  cdef_simulate_strength_count(job, res, &res->sim);
}

static int cdef_refine_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  cdef_lfmt_qos();
  CdefRefineBatch *const batch = (CdefRefineBatch *)arg1;
  for (;;) {
    const int idx = __atomic_fetch_add(&batch->next_job, 1, __ATOMIC_RELAXED);
    if (idx >= batch->num_jobs) break;
    cdef_refine_run_job(batch, &batch->jobs[idx]);
  }
  return 1;
}

typedef struct {
  const uint64_t (*mse)[TOTAL_STRENGTHS];
  int row_begin;
  int row_end;
  int total_strengths;
  int slot;
} CdefPruneTask;

typedef struct {
  const CdefPruneTask *tasks;
  uint64_t *masks;
  int num_tasks;
  int next_task;
} CdefPruneBatch;

static int cdef_prune_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
  cdef_lfmt_qos();
  CdefPruneBatch *const batch = (CdefPruneBatch *)arg1;
  for (;;) {
    const int tid = __atomic_fetch_add(&batch->next_task, 1, __ATOMIC_RELAXED);
    if (tid >= batch->num_tasks) break;
    const CdefPruneTask *const task = &batch->tasks[tid];
    uint64_t local[TOTAL_STRENGTHS];
    memset(local, 0, sizeof(local));
    const int total = task->total_strengths;
    for (int j2 = 1; j2 < total; ++j2) {
      const int class2 = j2 < 4;
      uint64_t mask = 0;
      for (int j1 = 0; j1 < j2; ++j1) {
        if ((j1 < 4) == class2) mask |= (uint64_t)1 << j1;
      }
      local[j2] = mask;
    }
    const uint64_t (*const mse)[TOTAL_STRENGTHS] = task->mse;
    for (int s = task->row_begin; s < task->row_end; ++s) {
      const uint64_t *const row = mse[s];
      int any_alive = 0;
      for (int j2 = 1; j2 < total; ++j2) {
        uint64_t m = local[j2];
        if (!m) continue;
        any_alive = 1;
        const uint64_t v2 = row[j2];
        uint64_t keep = 0;
        while (m) {
          const int j1 = __builtin_ctzll(m);
          const uint64_t bit = (uint64_t)1 << j1;
          if (row[j1] <= v2) keep |= bit;
          m &= ~bit;
        }
        local[j2] = keep;
      }
      if (!any_alive) break;
    }
    memcpy(batch->masks + (size_t)tid * TOTAL_STRENGTHS, local,
           (size_t)total * sizeof(uint64_t));
  }
  return 1;
}

// One filter block of the CDEF search, in raster order.
typedef struct {
  int fbr;
  int fbc;
  BLOCK_SIZE bs;
  int nhb;
  int nvb;
  int hb_step;
  int vb_step;
} CdefSearchJob;

// Read-only inputs of the CDEF search shared by all threads, plus the job
// counter and the per-filter-block output (mse).
typedef struct {
  const AV2_COMMON *cm;
  const MACROBLOCKD *xd;
  const CdefSearchJob *jobs;
  int num_jobs;
  int next_job;  // Protected by job_mutex.
#if CONFIG_MULTITHREAD
  pthread_mutex_t job_mutex;
#endif                                  // CONFIG_MULTITHREAD
  uint64_t (*mse[2])[TOTAL_STRENGTHS];  // Written at distinct job indices.
  int num_planes;
  int nvfb;
  int nhfb;
  int damping;
  int coeff_shift;
  int total_strengths;
  CDEF_PICK_METHOD pick_method;
  int mi_wide_l2[3];
  int mi_high_l2[3];
  int xdec[3];
  int ydec[3];
  uint16_t *ref_buffer[3];
  int ref_stride[3];
} CdefSearchCtx;

// Per-thread scratch buffers and partial results of the CDEF search.
typedef struct {
  DECLARE_ALIGNED(32, uint16_t, inbuf[CDEF_INBUF_SIZE]);
  cdef_list dlist[MI_SIZE_256X256 * MI_SIZE_256X256];
  int dir[CDEF_NBLOCKS][CDEF_NBLOCKS];
  int var[CDEF_NBLOCKS][CDEF_NBLOCKS];
  uint64_t unfiltered_mse;  // Integer sum, independent of the job order.
} CdefSearchScratch;

// Returns the next unprocessed job index, or -1 if all jobs are taken.
static int get_cdef_search_job(CdefSearchCtx *ctx) {
  int job_idx = -1;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&ctx->job_mutex);
#endif  // CONFIG_MULTITHREAD
  if (ctx->next_job < ctx->num_jobs) job_idx = ctx->next_job++;
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&ctx->job_mutex);
#endif  // CONFIG_MULTITHREAD
  return job_idx;
}

// Batch size for luma 8x8 CDEF search: 16 * 64 uint16_t = 2 KB (L1-hot).
#define CDEF_SEARCH_BATCH_PIXELS 1024
#define CDEF_LUMA_BATCH (CDEF_SEARCH_BATCH_PIXELS / 64)

static INLINE void flush_luma_mse_batch(uint16_t *const *pend_ref,
                                        const uint8_t *pend_p0,
                                        const uint8_t *pend_p1,
                                        const uint8_t *pend_s, int n_pend,
                                        uint16_t *batch_dst, int ref_stride,
                                        int tot_sec, uint64_t *raw_mse) {
  for (int k = 0; k < n_pend; ++k) {
    const uint64_t m = avm_mse_wxh_16bit_highbd(pend_ref[k], ref_stride,
                                                &batch_dst[k * 64], 8, 8, 8);
    const int s = pend_s[k];
    for (int p = pend_p0[k]; p < pend_p1[k]; ++p) {
      raw_mse[p * tot_sec + s] += m;
    }
  }
}

static INLINE void enqueue_luma_mse_batch(uint16_t *ref_blk, int p0, int p1,
                                          int s, uint16_t **pend_ref,
                                          uint8_t *pend_p0, uint8_t *pend_p1,
                                          uint8_t *pend_s, int *n_pend,
                                          uint16_t *batch_dst, int ref_stride,
                                          int tot_sec, uint64_t *raw_mse) {
  const int idx = (*n_pend)++;
  pend_ref[idx] = ref_blk;
  pend_p0[idx] = (uint8_t)p0;
  pend_p1[idx] = (uint8_t)p1;
  pend_s[idx] = (uint8_t)s;
  if (*n_pend == CDEF_LUMA_BATCH) {
    flush_luma_mse_batch(pend_ref, pend_p0, pend_p1, pend_s, *n_pend, batch_dst,
                         ref_stride, tot_sec, raw_mse);
    *n_pend = 0;
  }
}

// Computes the mse of every strength for one filter block and all planes.
static void cdef_search_filter_block(const CdefSearchCtx *ctx,
                                     CdefSearchScratch *scratch, int job_idx) {
  const AV2_COMMON *const cm = ctx->cm;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const CdefSearchJob *const job = &ctx->jobs[job_idx];
  const int fbr = job->fbr;
  const int fbc = job->fbc;
  const int nhb = job->nhb;
  const int nvb = job->nvb;
  const int nvfb = ctx->nvfb;
  const int nhfb = ctx->nhfb;
  uint16_t *const inbuf = scratch->inbuf;
  uint16_t *const in = inbuf + CDEF_VBORDER * CDEF_BSTRIDE + CDEF_HBORDER;

  const int cdef_count = av2_cdef_compute_sb_list(
      cm, mi_params, fbr * MI_SIZE_64X64, fbc * MI_SIZE_64X64, scratch->dlist,
      job->bs, ctx->num_planes);
  if (cdef_count == 0) {
    memset(ctx->mse[0][job_idx], 0,
           ctx->total_strengths * sizeof(ctx->mse[0][job_idx][0]));
    if (ctx->num_planes > 1) {
      memset(ctx->mse[1][job_idx], 0,
             ctx->total_strengths * sizeof(ctx->mse[1][job_idx][0]));
    }
    return;
  }

  const int tot_sec = (ctx->pick_method == CDEF_FAST_SEARCH_LVL3)
                          ? REDUCED_SEC_STRENGTHS_LVL3
                          : CDEF_SEC_STRENGTHS;
  const int tot_pri = ctx->total_strengths / tot_sec;
  assert(tot_pri > 0 && tot_pri <= CDEF_PRI_STRENGTHS);
  const int coeff_shift = ctx->coeff_shift;
  const int mse_shift = 2 * coeff_shift;
  int pri_str[CDEF_PRI_STRENGTHS] = { 0 };
  int sec_str[CDEF_SEC_STRENGTHS] = { 0 };
  for (int p = 0; p < tot_pri; ++p) {
    int pri, sec;
    get_cdef_filter_strengths(ctx->pick_method, &pri, &sec, p * tot_sec);
    pri_str[p] = pri << coeff_shift;
  }
  for (int s = 0; s < tot_sec; ++s) {
    int pri, sec;
    get_cdef_filter_strengths(ctx->pick_method, &pri, &sec, s);
    sec_str[s] = (sec + (sec == 3)) << coeff_shift;
  }
  assert(pri_str[0] == 0 && sec_str[0] == 0);

  const cdef_filter_block_func filter_both = av2_cdef_filter_16_0;
  const cdef_filter_block_func filter_pri = av2_cdef_filter_16_1;
  const cdef_filter_block_func filter_sec = av2_cdef_filter_16_2;
  DECLARE_ALIGNED(32, uint16_t, batch_dst[CDEF_SEARCH_BATCH_PIXELS]);

  const int yoff = CDEF_VBORDER * (fbr != 0);
  const int xoff = CDEF_HBORDER * (fbc != 0);
  for (int pli = 0; pli < ctx->num_planes; pli++) {
    /* We avoid filtering the pixels for which some of the pixels to
       average are outside the frame. We could change the filter instead,
       but it would add special cases for any future vectorization. */
    const int ysize = (nvb << ctx->mi_high_l2[pli]) +
                      CDEF_VBORDER * (fbr + job->vb_step < nvfb) + yoff;
    const int xsize = (nhb << ctx->mi_wide_l2[pli]) +
                      CDEF_HBORDER * (fbc + job->hb_step < nhfb) + xoff;
    const int row = fbr * MI_SIZE_64X64 << ctx->mi_high_l2[pli];
    const int col = fbc * MI_SIZE_64X64 << ctx->mi_wide_l2[pli];
    // Fill only the outer border pixels of the active filter window that will
    // not be overwritten by copy_sb16_16_highbd(). dlist covers 8x8 luma
    // blocks (2x2 MI), so odd nvb/nhb rounds up by 1 MI.
    const int total_h =
        (((nvb + 1) & ~1) << ctx->mi_high_l2[pli]) + 2 * CDEF_VBORDER;
    const int total_w =
        (((nhb + 1) & ~1) << ctx->mi_wide_l2[pli]) + 2 * CDEF_HBORDER;
    const int copy_r0 = CDEF_VBORDER - yoff;
    const int copy_r1 = copy_r0 + ysize;
    const int copy_c0 = CDEF_HBORDER - xoff;
    const int copy_c1 = copy_c0 + xsize;
    if (copy_r0 > 0) {
      fill_cdef_rect(inbuf, CDEF_BSTRIDE, copy_r0, total_w, CDEF_VERY_LARGE);
    }
    if (copy_r1 < total_h) {
      fill_cdef_rect(inbuf + copy_r1 * CDEF_BSTRIDE, CDEF_BSTRIDE,
                     total_h - copy_r1, total_w, CDEF_VERY_LARGE);
    }
    if (copy_c0 > 0) {
      fill_cdef_rect(inbuf + copy_r0 * CDEF_BSTRIDE, CDEF_BSTRIDE, ysize,
                     copy_c0, CDEF_VERY_LARGE);
    }
    if (copy_c1 < total_w) {
      fill_cdef_rect(inbuf + copy_r0 * CDEF_BSTRIDE + copy_c1, CDEF_BSTRIDE,
                     ysize, total_w - copy_c1, CDEF_VERY_LARGE);
    }
    // The input window does not depend on the strength, and
    // filtering does not modify 'in', so copy it only once.
    copy_sb16_16_highbd(&in[(-yoff * CDEF_BSTRIDE - xoff)], CDEF_BSTRIDE,
                        ctx->xd->plane[pli].dst.buf, row - yoff, col - xoff,
                        ctx->xd->plane[pli].dst.stride, ysize, xsize);

    if (pli == 0 && ctx->total_strengths > 1) {
      int bi;
      for (bi = 0; bi < cdef_count - 1; bi += 2) {
        const int by1 = scratch->dlist[bi].by;
        const int bx1 = scratch->dlist[bi].bx;
        const int by2 = scratch->dlist[bi + 1].by;
        const int bx2 = scratch->dlist[bi + 1].bx;
        av2_cdef_find_dir_dual(
            &in[8 * by1 * CDEF_BSTRIDE + 8 * bx1],
            &in[8 * by2 * CDEF_BSTRIDE + 8 * bx2], CDEF_BSTRIDE,
            &scratch->var[by1][bx1], &scratch->var[by2][bx2], coeff_shift,
            &scratch->dir[by1][bx1], &scratch->dir[by2][bx2]);
      }
      if (cdef_count & 1) {
        const int by = scratch->dlist[bi].by;
        const int bx = scratch->dlist[bi].bx;
        scratch->dir[by][bx] =
            av2_cdef_find_dir(&in[8 * by * CDEF_BSTRIDE + 8 * bx], CDEF_BSTRIDE,
                              &scratch->var[by][bx], coeff_shift);
      }
    }

    const int xdec = ctx->xdec[pli];
    const int ydec = ctx->ydec[pli];
    const int bw_log2 = 3 - xdec;
    const int bh_log2 = 3 - ydec;
    const int block_width = 1 << bw_log2;
    const int block_height = 1 << bh_log2;
    const int eff_damping = ctx->damping + coeff_shift - (pli != AVM_PLANE_Y);
    const int ref_stride = ctx->ref_stride[pli];
    uint16_t *const ref_base = ctx->ref_buffer[pli] + row * ref_stride + col;

    uint64_t raw_mse[TOTAL_STRENGTHS];
    memset(raw_mse, 0, ctx->total_strengths * sizeof(raw_mse[0]));

    if (pli == AVM_PLANE_Y) {
      assert(xdec == 0 && ydec == 0);
      // Deduplicate primary strengths whose variance-adjusted strength t
      // coincides, and batch filtered 8x8 blocks in an L1-hot buffer before
      // running MSE so filter writes and MSE reads never stall each other.
      uint16_t *pend_ref[CDEF_LUMA_BATCH];
      uint8_t pend_p0[CDEF_LUMA_BATCH];
      uint8_t pend_p1[CDEF_LUMA_BATCH];
      uint8_t pend_s[CDEF_LUMA_BATCH];
      int n_pend = 0;

      for (int bi = 0; bi < cdef_count; ++bi) {
        const int by = scratch->dlist[bi].by;
        const int bx = scratch->dlist[bi].bx;
        uint16_t *const ref_blk = &ref_base[(by << 3) * ref_stride + (bx << 3)];
        uint16_t *const in_blk = &in[(by << 3) * CDEF_BSTRIDE + (bx << 3)];
        const uint64_t unfilt = avm_mse_wxh_16bit_highbd(
            ref_blk, ref_stride, in_blk, CDEF_BSTRIDE, 8, 8);
        const int dir_val = scratch->dir[by][bx];
        const int block_var = scratch->var[by][bx];

        int var_factor = 0;
        int p_zero_end = tot_pri;
        if (block_var != 0) {
          var_factor =
              4 + (block_var >> 6 ? AVMMIN(get_msb(block_var >> 6), 12) : 0);
          p_zero_end = 1;
          while (p_zero_end < tot_pri &&
                 ((pri_str[p_zero_end] * var_factor + 8) >> 4) == 0) {
            ++p_zero_end;
          }
        }

        // s == 0 with t == 0 is unfiltered regardless of dir.
        for (int p = 0; p < p_zero_end; ++p) {
          raw_mse[p * tot_sec] += unfilt;
        }

        // s > 0 with t == 0: av2_cdef_filter_fb passes dir == 0 for p == 0 and
        // dir_val for p >= 1. Merge them whenever dir_val == 0 or
        // p_zero_end == 1.
        if (dir_val == 0 || p_zero_end == 1) {
          for (int s = 1; s < tot_sec; ++s) {
            filter_sec(&batch_dst[n_pend * 64], 8, in_blk, 0, sec_str[s], 0,
                       eff_damping, eff_damping, coeff_shift, 8, 8);
            enqueue_luma_mse_batch(ref_blk, 0, p_zero_end, s, pend_ref, pend_p0,
                                   pend_p1, pend_s, &n_pend, batch_dst,
                                   ref_stride, tot_sec, raw_mse);
          }
        } else {
          for (int s = 1; s < tot_sec; ++s) {
            filter_sec(&batch_dst[n_pend * 64], 8, in_blk, 0, sec_str[s], 0,
                       eff_damping, eff_damping, coeff_shift, 8, 8);
            enqueue_luma_mse_batch(ref_blk, 0, 1, s, pend_ref, pend_p0, pend_p1,
                                   pend_s, &n_pend, batch_dst, ref_stride,
                                   tot_sec, raw_mse);

            filter_sec(&batch_dst[n_pend * 64], 8, in_blk, 0, sec_str[s],
                       dir_val, eff_damping, eff_damping, coeff_shift, 8, 8);
            enqueue_luma_mse_batch(ref_blk, 1, p_zero_end, s, pend_ref, pend_p0,
                                   pend_p1, pend_s, &n_pend, batch_dst,
                                   ref_stride, tot_sec, raw_mse);
          }
        }

        // Remaining primary strengths have monotonically non-decreasing t > 0.
        if (p_zero_end < tot_pri) {
          int p = p_zero_end;
          int t = (pri_str[p] * var_factor + 8) >> 4;
          while (p < tot_pri) {
            int p_end = p + 1;
            int next_t = 0;
            while (p_end < tot_pri) {
              next_t = (pri_str[p_end] * var_factor + 8) >> 4;
              if (next_t != t) break;
              ++p_end;
            }
            filter_pri(&batch_dst[n_pend * 64], 8, in_blk, t, 0, dir_val,
                       eff_damping, eff_damping, coeff_shift, 8, 8);
            enqueue_luma_mse_batch(ref_blk, p, p_end, 0, pend_ref, pend_p0,
                                   pend_p1, pend_s, &n_pend, batch_dst,
                                   ref_stride, tot_sec, raw_mse);
            for (int s = 1; s < tot_sec; ++s) {
              filter_both(&batch_dst[n_pend * 64], 8, in_blk, t, sec_str[s],
                          dir_val, eff_damping, eff_damping, coeff_shift, 8, 8);
              enqueue_luma_mse_batch(ref_blk, p, p_end, s, pend_ref, pend_p0,
                                     pend_p1, pend_s, &n_pend, batch_dst,
                                     ref_stride, tot_sec, raw_mse);
            }
            p = p_end;
            t = next_t;
          }
        }
      }
      if (n_pend > 0) {
        flush_luma_mse_batch(pend_ref, pend_p0, pend_p1, pend_s, n_pend,
                             batch_dst, ref_stride, tot_sec, raw_mse);
      }
    } else {
      // Chroma has no variance-based primary strength adjustment. Iterate
      // (p, s) outer and batch blocks in the 2 KB L1-hot buffer so filter and
      // MSE loops run back-to-back without RAW stalls or tmp_dst overhead.
      const int is_chroma_sub_asym = (pli == 1 && xdec != ydec);
      static const int conv422[8] = { 7, 0, 2, 4, 5, 6, 6, 6 };
      static const int conv440[8] = { 1, 2, 2, 2, 3, 4, 6, 0 };
      const int *const dir_conv = xdec ? conv422 : conv440;

      uint64_t unfilt_sum = 0;
      uint64_t lossless_sum = 0;
      int has_lossless = 0;
      for (int bi = 0; bi < cdef_count; ++bi) {
        const int by = scratch->dlist[bi].by;
        const int bx = scratch->dlist[bi].bx;
        const uint64_t m = avm_mse_wxh_16bit_highbd(
            &ref_base[(by << bh_log2) * ref_stride + (bx << bw_log2)],
            ref_stride, &in[(by << bh_log2) * CDEF_BSTRIDE + (bx << bw_log2)],
            CDEF_BSTRIDE, block_width, block_height);
        unfilt_sum += m;
        if (scratch->dlist[bi].chroma_lossless) {
          lossless_sum += m;
          has_lossless = 1;
        }
      }
      raw_mse[0] = unfilt_sum;

      const int blk_step = block_width * block_height;
      const int batch_max = CDEF_SEARCH_BATCH_PIXELS / blk_step;
      for (int p = 0; p < tot_pri; ++p) {
        const int pri_val = pri_str[p];
        const int s_start = (p == 0) ? 1 : 0;
        for (int s = s_start; s < tot_sec; ++s) {
          // Match av2_cdef_filter_fb()'s per-call in-place dir conversion for
          // 4:2:2/4:4:0 so search remains bit-exact; do not hoist out of loop.
          if (is_chroma_sub_asym) {
            for (int bi = 0; bi < cdef_count; ++bi) {
              const int by = scratch->dlist[bi].by;
              const int bx = scratch->dlist[bi].bx;
              scratch->dir[by][bx] = dir_conv[scratch->dir[by][bx]];
            }
          }
          const int sec_val = sec_str[s];
          const cdef_filter_block_func filter_fn = (p == 0)   ? filter_sec
                                                   : (s == 0) ? filter_pri
                                                              : filter_both;
          uint64_t mse_sum = lossless_sum;
          for (int b0 = 0; b0 < cdef_count; b0 += batch_max) {
            const int b1 = AVMMIN(b0 + batch_max, cdef_count);
            for (int bi = b0; bi < b1; ++bi) {
              if (has_lossless && scratch->dlist[bi].chroma_lossless) continue;
              const int by = scratch->dlist[bi].by;
              const int bx = scratch->dlist[bi].bx;
              filter_fn(&batch_dst[(bi - b0) * blk_step], block_width,
                        &in[(by << bh_log2) * CDEF_BSTRIDE + (bx << bw_log2)],
                        pri_val, sec_val, p ? scratch->dir[by][bx] : 0,
                        eff_damping, eff_damping, coeff_shift, block_width,
                        block_height);
            }
            for (int bi = b0; bi < b1; ++bi) {
              if (has_lossless && scratch->dlist[bi].chroma_lossless) continue;
              const int by = scratch->dlist[bi].by;
              const int bx = scratch->dlist[bi].bx;
              mse_sum += avm_mse_wxh_16bit_highbd(
                  &ref_base[(by << bh_log2) * ref_stride + (bx << bw_log2)],
                  ref_stride, &batch_dst[(bi - b0) * blk_step], block_width,
                  block_width, block_height);
            }
          }
          raw_mse[p * tot_sec + s] = mse_sum;
        }
      }
    }

    scratch->unfiltered_mse += raw_mse[0] >> mse_shift;
    if (pli < 2) {
      for (int gi = 0; gi < ctx->total_strengths; ++gi) {
        ctx->mse[pli][job_idx][gi] = raw_mse[gi] >> mse_shift;
      }
    } else {
      for (int gi = 0; gi < ctx->total_strengths; ++gi) {
        ctx->mse[1][job_idx][gi] += raw_mse[gi] >> mse_shift;
      }
    }
  }
}

// Worker hook of the CDEF search: processes filter blocks until none is left.
static int cdef_search_worker_hook(void *arg1, void *arg2) {
  CdefSearchCtx *const ctx = (CdefSearchCtx *)arg1;
  CdefSearchScratch *const scratch = (CdefSearchScratch *)arg2;
  av2_zero(scratch->dir);
  av2_zero(scratch->var);
  int job_idx;
  while ((job_idx = get_cdef_search_job(ctx)) >= 0) {
    cdef_search_filter_block(ctx, scratch, job_idx);
  }
  return 1;
}

static void prune_dominated_strengths_pair_mt(
    AV2_COMP *cpi, const uint64_t (*mse0)[TOTAL_STRENGTHS],
    const uint64_t (*mse1)[TOTAL_STRENGTHS], int sb_count,
    int total_strengths, int lfmt_threads, uint8_t *keep0, uint8_t *keep1) {
  int bands = lfmt_threads < sb_count ? lfmt_threads : sb_count;
  if (bands < 1) bands = 1;
  const int num_tasks = 2 * bands;
  CdefPruneTask *tasks = (CdefPruneTask *)avm_malloc(
      (size_t)num_tasks * sizeof(*tasks));
  uint64_t *masks = (uint64_t *)avm_malloc(
      (size_t)num_tasks * TOTAL_STRENGTHS * sizeof(*masks));
  for (int plane = 0; plane < 2; ++plane) {
    for (int b = 0; b < bands; ++b) {
      CdefPruneTask *const t = &tasks[plane * bands + b];
      t->mse = plane == 0 ? mse0 : mse1;
      t->row_begin = (b * sb_count) / bands;
      t->row_end = ((b + 1) * sb_count) / bands;
      t->total_strengths = total_strengths;
      t->slot = plane * bands + b;
    }
  }
  CdefPruneBatch batch;
  batch.tasks = tasks;
  batch.masks = masks;
  batch.num_tasks = num_tasks;
  batch.next_task = 0;
  AVxWorker *const workers = av2_lfmt_pool_get(cpi, lfmt_threads);
  if (workers != NULL) {
    const AVxWorkerInterface *const winterface = avm_get_worker_interface();
    for (int i = 1; i < lfmt_threads; ++i) {
      AVxWorker *const worker = &workers[i - 1];
      worker->hook = cdef_prune_worker_hook;
      worker->data1 = &batch;
      worker->data2 = NULL;
      av2_lfmt_launch(worker);
    }
    av2_lfmt_team_end();
    cdef_prune_worker_hook(&batch, NULL);
    for (int i = 1; i < lfmt_threads; ++i) {
      if (!winterface->sync(&workers[i - 1])) {
        assert(0 && "AV2_LFMT CDEF prune worker failed");
      }
    }
  } else {
    cdef_prune_worker_hook(&batch, NULL);
  }
  uint8_t *keeps[2] = { keep0, keep1 };
  for (int plane = 0; plane < 2; ++plane) {
    for (int j2 = 0; j2 < total_strengths; ++j2) {
      uint64_t mask = ~(uint64_t)0;
      for (int b = 0; b < bands; ++b) {
        mask &= masks[((size_t)plane * bands + b) * TOTAL_STRENGTHS + j2];
      }
      keeps[plane][j2] = mask == 0 ? 1 : 0;
    }
  }
  avm_free(masks);
  avm_free(tasks);
}

typedef struct {
  const CdefDualCols *cols;
  const uint64_t (*mse0)[TOTAL_STRENGTHS];
  const uint64_t (*mse1)[TOTAL_STRENGTHS];
  int s_begin;
  int s_end;
  int slot;
  uint64_t sum_y[TOTAL_STRENGTHS];
  uint64_t sum_uv[TOTAL_STRENGTHS];
} CdefTransposeLane;

static int cdef_transpose_lane_hook(void *arg1, void *arg2) {
  (void)arg2;
  cdef_lfmt_qos();
  CdefTransposeLane *const t = (CdefTransposeLane *)arg1;
  const CdefDualCols *const cols = t->cols;
  const int stride = cols->stride;
  const int s0 = t->s_begin;
  const int s1 = t->s_end;
  uint64_t *const min_y = (uint64_t *)cols->min_y;
  uint64_t *const min_uv = (uint64_t *)cols->min_uv;
  for (int s = s0; s < s1; ++s) {
    min_y[s] = UINT64_MAX;
    min_uv[s] = UINT64_MAX;
  }
  for (int jp = 0; jp < cols->n0; ++jp) {
    const int j = cols->idx0[jp];
    uint64_t *const row = (uint64_t *)cols->y + (size_t)jp * stride;
    uint64_t sum = 0;
    for (int s = s0; s < s1; ++s) {
      const uint64_t v = t->mse0[s][j];
      row[s] = v;
      sum += v;
      if (v < min_y[s]) min_y[s] = v;
    }
    t->sum_y[jp] = sum;
  }
  for (int kp = 0; kp < cols->n1; ++kp) {
    const int j = cols->idx1[kp];
    uint64_t *const row = (uint64_t *)cols->uv + (size_t)kp * stride;
    uint64_t sum = 0;
    for (int s = s0; s < s1; ++s) {
      const uint64_t v = t->mse1[s][j];
      row[s] = v;
      sum += v;
      if (v < min_uv[s]) min_uv[s] = v;
    }
    t->sum_uv[kp] = sum;
  }
  return 1;
}

static int cdef_transpose_lanes_parallel(
    AV2_COMP *cpi, int lfmt_threads, CdefDualCols *cols,
    const uint64_t (*mse0)[TOTAL_STRENGTHS],
    const uint64_t (*mse1)[TOTAL_STRENGTHS], int sb_count) {
  if (lfmt_threads <= 1 || sb_count <= 0) return 0;
  const int64_t work = (int64_t)sb_count * (cols->n0 + cols->n1);
  if (work < CDEF_TRANSPOSE_MIN_WORK) return 0;
  int lanes = lfmt_threads;
  const int cap = (int)(work / CDEF_TRANSPOSE_LANE_GRAIN);
  if (cap < lanes) lanes = cap;
  const int chunks = (sb_count + 7) / 8;
  if (lanes > chunks) lanes = chunks;
  if (lanes < 2) return 0;
  AVxWorker *const workers = av2_lfmt_pool_get(cpi, lanes);
  if (workers == NULL) return 0;
  CdefTransposeLane lane_data[MAX_NUM_THREADS];
  memset(lane_data, 0, sizeof(lane_data));
  for (int lane = 0; lane < lanes; ++lane) {
    CdefTransposeLane *const t = &lane_data[lane];
    t->cols = cols;
    t->mse0 = mse0;
    t->mse1 = mse1;
    t->slot = lane;
    const int c0 = (lane * chunks) / lanes;
    const int c1 = ((lane + 1) * chunks) / lanes;
    t->s_begin = c0 * 8;
    t->s_end = c1 * 8;
    if (t->s_end > sb_count) t->s_end = sb_count;
  }
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 1; i < lanes; ++i) {
    AVxWorker *const worker = &workers[i - 1];
    worker->hook = cdef_transpose_lane_hook;
    worker->data1 = &lane_data[i];
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  cdef_transpose_lane_hook(&lane_data[0], NULL);
  for (int i = 1; i < lanes; ++i) {
    if (!winterface->sync(&workers[i - 1])) {
      assert(0 && "AV2_LFMT CDEF transpose worker failed");
    }
  }
  uint64_t best_sum_y = UINT64_MAX;
  uint64_t best_sum_uv = UINT64_MAX;
  for (int jp = 0; jp < cols->n0; ++jp) {
    uint64_t sum = 0;
    for (int lane = 0; lane < lanes; ++lane) sum += lane_data[lane].sum_y[jp];
    if (sum < best_sum_y) {
      best_sum_y = sum;
      cols->seed_y = jp;
    }
  }
  for (int kp = 0; kp < cols->n1; ++kp) {
    uint64_t sum = 0;
    for (int lane = 0; lane < lanes; ++lane) sum += lane_data[lane].sum_uv[kp];
    if (sum < best_sum_uv) {
      best_sum_uv = sum;
      cols->seed_uv = kp;
    }
  }
  return 1;
}

void av2_cdef_search(AV2_COMP *cpi, const YV12_BUFFER_CONFIG *frame,
                     const YV12_BUFFER_CONFIG *ref, AV2_COMMON *cm,
                     MACROBLOCKD *xd,
#if CONFIG_ENTROPY_STATS
                     ThreadData *td,
#endif  // CONFIG_ENTROPY_STATS
                     CDEF_PICK_METHOD pick_method, int rdmult,
                     int bias_against_cdef, AVxWorker *workers,
                     int num_workers) {
  if (cm->seq_params.enable_cdef_on_skip_txfm == CDEF_ON_SKIP_TXFM_DISABLED) {
    cm->cdef_info.cdef_on_skip_txfm_frame_enable = 0;
  } else {
    cm->cdef_info.cdef_on_skip_txfm_frame_enable = 1;
  }

  reset_frame_mi_cdef_strength(cm);

  if (pick_method == CDEF_PICK_FROM_Q) {
    pick_cdef_from_qp(cm);
    return;
  }

  avm_cdf_prob cdef_strength_index0_cdf[CDEF_STRENGTH_INDEX0_CTX][CDF_SIZE(2)];
  avm_cdf_prob cdef_cdf[CDEF_STRENGTHS_NUM - 1][CDF_SIZE(CDEF_STRENGTHS_NUM)];
  av2_copy(cdef_strength_index0_cdf, cm->fc->cdef_strength_index0_cdf);
  av2_copy(cdef_cdf, cm->fc->cdef_cdf);

  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int nvfb = (mi_params->mi_rows + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
  const int nhfb = (mi_params->mi_cols + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
  int *sb_index = avm_malloc(nvfb * nhfb * sizeof(*sb_index));

  int damping_offset =
      clamp(cm->quant_params.base_qindex -
                (cm->seq_params.bit_depth == AVM_BITS_8    ? 0
                 : cm->seq_params.bit_depth == AVM_BITS_10 ? 2 * MAXQ_OFFSET
                                                           : 4 * MAXQ_OFFSET),
            MINQ, MAXQ_8_BITS) >>
      6;
  const int damping = AVMMIN(3 + damping_offset, 6);
  const int fast = (pick_method >= CDEF_FAST_SEARCH_LVL1 &&
                    pick_method <= CDEF_FAST_SEARCH_LVL3);
  const int total_strengths = nb_cdef_strengths[pick_method];
  uint8_t pri_strength_tab[TOTAL_STRENGTHS];
  uint8_t sec_strength_tab[TOTAL_STRENGTHS];
  uint8_t zero_strength_tab[TOTAL_STRENGTHS];
  for (int gi = 0; gi < total_strengths; gi++) {
    int pri_strength, sec_strength;
    get_cdef_filter_strengths(pick_method, &pri_strength, &sec_strength, gi);
    pri_strength_tab[gi] = (uint8_t)pri_strength;
    sec_strength_tab[gi] = (uint8_t)(sec_strength + (sec_strength == 3));
    zero_strength_tab[gi] = (uint8_t)(pri_strength == 0 && sec_strength == 0);
  }
  const int num_planes = av2_num_planes(cm);
  av2_setup_dst_planes(xd->plane, frame, 0, 0, 0, num_planes, NULL);
  uint64_t(*mse[2])[TOTAL_STRENGTHS];
  mse[0] = avm_malloc(sizeof(**mse) * nvfb * nhfb);
  mse[1] = avm_malloc(sizeof(**mse) * nvfb * nhfb);
  uint64_t unfiltered_mse = 0;

  int bsize[3];
  int mi_wide_l2[3];
  int mi_high_l2[3];
  int xdec[3];
  int ydec[3];
  uint16_t *ref_buffer[3] = { ref->y_buffer, ref->u_buffer, ref->v_buffer };
  int ref_stride[3] = { ref->y_stride, ref->uv_stride, ref->uv_stride };

  for (int pli = 0; pli < num_planes; pli++) {
    xdec[pli] = xd->plane[pli].subsampling_x;
    ydec[pli] = xd->plane[pli].subsampling_y;
    bsize[pli] = ydec[pli] ? (xdec[pli] ? BLOCK_4X4 : BLOCK_8X4)
                           : (xdec[pli] ? BLOCK_4X8 : BLOCK_8X8);
    mi_wide_l2[pli] = MI_SIZE_LOG2 - xd->plane[pli].subsampling_x;
    mi_high_l2[pli] = MI_SIZE_LOG2 - xd->plane[pli].subsampling_y;
  }

  const int coeff_shift = AVMMAX(cm->seq_params.bit_depth - 8, 0);
  int sb_count = 0;
  const int lfmt_threads = av2_lfmt_num_workers(cpi);
  if (lfmt_threads > 1) {
    CdefSbUnit *units = NULL;
    cdef_list *unit_dlists = NULL;
    sb_count = cdef_collect_sbs(cpi, cm, mi_params, nvfb, nhfb, total_strengths,
                                num_planes, lfmt_threads, &units, &unit_dlists);
    if (sb_count > 1) {
      qsort(units, sb_count, sizeof(*units), cdef_unit_weight_cmp);
    }
    int64_t total_weight = 0;
    for (int i = 0; i < sb_count; ++i) total_weight += units[i].weight;
    int active_threads = 0;
    if (sb_count > 0) {
      active_threads = lfmt_threads < sb_count ? lfmt_threads : sb_count;
      const int64_t work_lanes =
          (total_weight + CDEF_EVAL_MIN_WORK - 1) / CDEF_EVAL_MIN_WORK;
      if (work_lanes < active_threads) active_threads = (int)work_lanes;
      if (active_threads < 1) active_threads = 1;
    }
    CdefEvalJob *eval_jobs = NULL;
    int num_jobs = 0;
    int64_t *job_prefix = NULL;
    CdefRange *ranges = NULL;
    int num_ranges = 0;
    if (sb_count > 0) {
      const int tail_start =
          sb_count > 2 * active_threads ? sb_count - 2 * active_threads : 0;
      int64_t run_cap = units[0].weight * 2;
      const int lane_div = active_threads > 0 ? 8 * active_threads : 1;
      const int64_t avg_cap = total_weight / lane_div;
      if (avg_cap > run_cap) run_cap = avg_cap;
      int *grid_pos =
          (int *)avm_malloc((size_t)nvfb * nhfb * sizeof(*grid_pos));
      for (int i = 0; i < nvfb * nhfb; ++i) grid_pos[i] = -1;
      for (int i = 0; i < sb_count; ++i) {
        grid_pos[units[i].fbr * nhfb + units[i].fbc] = i;
      }
      uint8_t *used = (uint8_t *)avm_calloc((size_t)sb_count, 1);
      CdefSbUnit *packed =
          (CdefSbUnit *)avm_malloc((size_t)sb_count * sizeof(*packed));
      eval_jobs =
          (CdefEvalJob *)avm_malloc((size_t)sb_count * sizeof(*eval_jobs));
      int packed_n = 0;
      for (int i = 0; i < sb_count; ++i) {
        if (used[i]) continue;
        used[i] = 1;
        const int begin = packed_n;
        int count = 0;
        int64_t wsum = 0;
        if (i < tail_start) {
          int cur = i;
          while (cur >= 0 && count < 4) {
            const CdefSbUnit *const u = &units[cur];
            packed[packed_n++] = *u;
            count++;
            wsum += u->weight;
            if (count >= 4 || cur >= tail_start) break;
            const int next_fbr = u->fbr + u->step_r;
            if (next_fbr >= nvfb) break;
            const int nxt = grid_pos[next_fbr * nhfb + u->fbc];
            if (nxt < 0 || used[nxt] || nxt >= tail_start) break;
            const CdefSbUnit *const v = &units[nxt];
            if (v->xsize != u->xsize) break;
            if (wsum + v->weight > run_cap) break;
            used[nxt] = 1;
            cur = nxt;
          }
        } else {
          packed[packed_n++] = units[i];
          count = 1;
          wsum = units[i].weight;
        }
        eval_jobs[num_jobs].unit_begin = begin;
        eval_jobs[num_jobs].unit_count = count;
        eval_jobs[num_jobs].weight = wsum;
        num_jobs++;
      }
      avm_free(used);
      avm_free(grid_pos);
      avm_free(units);
      units = packed;
      job_prefix =
          (int64_t *)avm_malloc((size_t)(num_jobs + 1) * sizeof(*job_prefix));
      job_prefix[0] = 0;
      for (int j = 0; j < num_jobs; ++j) {
        job_prefix[j + 1] = job_prefix[j] + eval_jobs[j].weight;
      }
      total_weight = job_prefix[num_jobs];
      ranges = (CdefRange *)avm_malloc((size_t)num_jobs * sizeof(*ranges));
      int begin = 0;
      while (begin < num_jobs) {
        const int remaining_jobs = num_jobs - begin;
        int end;
        if (remaining_jobs <= 2 * active_threads) {
          end = begin + 1;
        } else {
          int64_t target =
              (total_weight - job_prefix[begin]) / (2 * active_threads);
          if (target < 1) target = 1;
          int64_t acc = 0;
          end = begin;
          while (end < num_jobs && acc < target) {
            acc += job_prefix[end + 1] - job_prefix[end];
            ++end;
          }
          if (end <= begin) end = begin + 1;
        }
        ranges[num_ranges].job_begin = begin;
        ranges[num_ranges].job_end = end;
        num_ranges++;
        begin = end;
      }
    }
    DECLARE_ALIGNED(128, int, next_range);
    next_range = 0;
    CdefCtx ctxs[MAX_NUM_THREADS];
    for (int t = 0; t < active_threads; ++t) {
      CdefCtx *c = &ctxs[t];
      memset(c, 0, sizeof(*c));
      c->cm = cm;
      c->frame = frame;
      c->ref = ref;
      c->xd = xd;
      c->units = units;
      c->jobs = eval_jobs;
      c->num_jobs = num_jobs;
      c->nthreads = active_threads;
      c->worker = t;
      c->next_range = &next_range;
      c->ranges = ranges;
      c->num_ranges = num_ranges;
      c->total_weight = total_weight;
      c->pick_method = pick_method;
      c->total_strengths = total_strengths;
      c->pri_strengths = pri_strength_tab;
      c->sec_strengths = sec_strength_tab;
      c->zero_strengths = zero_strength_tab;
      c->damping = damping;
      c->coeff_shift = coeff_shift;
      c->num_planes = num_planes;
      c->mi_params = mi_params;
      c->nvfb = nvfb;
      c->nhfb = nhfb;
      c->mse0 = mse[0];
      c->mse1 = mse[1];
      c->sb_index = sb_index;
      c->unit_dlists = unit_dlists;
      for (int p = 0; p < 3; ++p) {
        c->ref_buffer[p] = ref_buffer[p];
        c->ref_stride[p] = ref_stride[p];
        c->bsize[p] = bsize[p];
        c->xdec[p] = xdec[p];
        c->ydec[p] = ydec[p];
        c->mi_wide_l2[p] = mi_wide_l2[p];
        c->mi_high_l2[p] = mi_high_l2[p];
      }
      c->halo_entries = nhfb * num_planes;
      c->halo_keys = (CdefHaloKey *)avm_calloc(
          (size_t)c->halo_entries, sizeof(*c->halo_keys));
      c->halo_rows = (uint16_t *)avm_malloc(
          (size_t)c->halo_entries * CDEF_VBORDER * CDEF_BSTRIDE *
          sizeof(*c->halo_rows));
    }
    AVxWorker *const workers =
        active_threads > 1 ? av2_lfmt_pool_get(cpi, active_threads) : NULL;
    const AVxWorkerInterface *const winterface = avm_get_worker_interface();
    if (workers != NULL) {
      for (int i = 1; i < active_threads; ++i) {
        AVxWorker *const worker = &workers[i - 1];
        worker->hook = cdef_eval_worker_hook;
        worker->data1 = &ctxs[i];
        worker->data2 = NULL;
        av2_lfmt_launch(worker);
      }
      av2_lfmt_team_end();
      cdef_eval_worker_hook(&ctxs[0], NULL);
      for (int i = 1; i < active_threads; ++i) {
        if (!winterface->sync(&workers[i - 1])) {
          assert(0 && "AV2_LFMT CDEF worker failed");
        }
      }
    } else {
      for (int t = 0; t < active_threads; ++t) {
        cdef_eval_worker_hook(&ctxs[t], NULL);
      }
    }
    unfiltered_mse = 0;
    for (int t = 0; t < active_threads; ++t) {
      unfiltered_mse += ctxs[t].unfiltered_sum;
      if (ctxs[t].halo_keys != NULL) avm_free(ctxs[t].halo_keys);
      if (ctxs[t].halo_rows != NULL) avm_free(ctxs[t].halo_rows);
    }
    if (ranges != NULL) avm_free(ranges);
    if (job_prefix != NULL) avm_free(job_prefix);
    if (eval_jobs != NULL) avm_free(eval_jobs);
    avm_free(unit_dlists);
    avm_free(units);
  } else {
    // Upstream job-based search over the collected filter blocks.
    CdefSearchJob *jobs;
    CHECK_MEM_ERROR(cm, jobs, avm_malloc(nvfb * nhfb * sizeof(*jobs)));
    for (int fbr = 0; fbr < nvfb; ++fbr) {
    for (int fbc = 0; fbc < nhfb; ++fbc) {
      // No filtering if the entire filter block is skipped
      if (cm->cdef_info.cdef_on_skip_txfm_frame_enable == 0 &&
          sb_all_skip(mi_params, fbr * MI_SIZE_64X64, fbc * MI_SIZE_64X64)) {
        continue;
      }

      MB_MODE_INFO *const mbmi =
          mi_params->mi_grid_base[MI_SIZE_64X64 * fbr * mi_params->mi_stride +
                                  MI_SIZE_64X64 * fbc];
      if (cm->bru.enabled && mbmi->sb_active_mode != BRU_ACTIVE_SB) {
        mbmi->cdef_strength = -1;
        continue;
      }
      BLOCK_SIZE bs = mbmi->sb_type[PLANE_TYPE_Y];
      if (bs > BLOCK_64X64 && bs <= BLOCK_256X256) {
        const int bw = block_size_wide[bs];
        const int bh = block_size_high[bs];
        if ((bw == 256 && (fbc & 3)) || (bh == 256 && (fbr & 3))) {
          continue;
        };
        if ((bw == 128 && (fbc & 1)) || (bh == 128 && (fbr & 1))) {
          continue;
        };
      }

      int nhb = AVMMIN(MI_SIZE_64X64, mi_params->mi_cols - MI_SIZE_64X64 * fbc);
      int nvb = AVMMIN(MI_SIZE_64X64, mi_params->mi_rows - MI_SIZE_64X64 * fbr);
      int hb_step = 1;
      int vb_step = 1;
      if (bs > BLOCK_64X64 && bs <= BLOCK_256X256) {
        if (block_size_wide[bs] == 256) {
          nhb =
              AVMMIN(MI_SIZE_256X256, mi_params->mi_cols - MI_SIZE_64X64 * fbc);
          hb_step = 4;
        }
        if (block_size_high[bs] == 256) {
          nvb =
              AVMMIN(MI_SIZE_256X256, mi_params->mi_rows - MI_SIZE_64X64 * fbr);
          vb_step = 4;
        }
        if (block_size_wide[bs] == 128) {
          nhb =
              AVMMIN(MI_SIZE_128X128, mi_params->mi_cols - MI_SIZE_64X64 * fbc);
          hb_step = 2;
        }
        if (block_size_high[bs] == 128) {
          nvb =
              AVMMIN(MI_SIZE_128X128, mi_params->mi_rows - MI_SIZE_64X64 * fbr);
          vb_step = 2;
        }
      } else {
        bs = BLOCK_64X64;
      }

      CdefSearchJob *const job = &jobs[sb_count];
      job->fbr = fbr;
      job->fbc = fbc;
      job->bs = bs;
      job->nhb = nhb;
      job->nvb = nvb;
      job->hb_step = hb_step;
      job->vb_step = vb_step;
      sb_index[sb_count++] =
          MI_SIZE_64X64 * fbr * mi_params->mi_stride + MI_SIZE_64X64 * fbc;
    }
  }

    CdefSearchCtx search_ctx;
    search_ctx.cm = cm;
    search_ctx.xd = xd;
    search_ctx.jobs = jobs;
    search_ctx.num_jobs = sb_count;
    search_ctx.next_job = 0;
    search_ctx.mse[0] = mse[0];
    search_ctx.mse[1] = mse[1];
    search_ctx.num_planes = num_planes;
    search_ctx.nvfb = nvfb;
    search_ctx.nhfb = nhfb;
    search_ctx.damping = damping;
    search_ctx.coeff_shift = coeff_shift;
    search_ctx.total_strengths = total_strengths;
    search_ctx.pick_method = pick_method;
    for (int pli = 0; pli < num_planes; pli++) {
      search_ctx.mi_wide_l2[pli] = mi_wide_l2[pli];
      search_ctx.mi_high_l2[pli] = mi_high_l2[pli];
      search_ctx.xdec[pli] = xdec[pli];
      search_ctx.ydec[pli] = ydec[pli];
      search_ctx.ref_buffer[pli] = ref_buffer[pli];
      search_ctx.ref_stride[pli] = ref_stride[pli];
    }
#if CONFIG_MULTITHREAD
    pthread_mutex_init(&search_ctx.job_mutex, NULL);
#endif  // CONFIG_MULTITHREAD
    const int use_mt = num_workers > 1 && sb_count > 1;
    const int num_scratch = use_mt ? num_workers : 1;
    CdefSearchScratch *scratch;
    CHECK_MEM_ERROR(cm, scratch,
                    avm_memalign(32, num_scratch * sizeof(*scratch)));
    for (int i = 0; i < num_scratch; i++) {
      scratch[i].unfiltered_mse = 0;
    }
    // With one thread av2_run_workers() calls the hook directly.
    const int had_error = !av2_run_workers(workers, use_mt ? num_workers : 1,
                                           cdef_search_worker_hook, &search_ctx,
                                           scratch, sizeof(*scratch));
    unfiltered_mse = 0;
    for (int i = 0; i < num_scratch; i++) {
      unfiltered_mse += scratch[i].unfiltered_mse;
    }
#if CONFIG_MULTITHREAD
    pthread_mutex_destroy(&search_ctx.job_mutex);
#endif  // CONFIG_MULTITHREAD
    avm_free(scratch);
    avm_free(jobs);
    if (had_error) {
      avm_free(mse[0]);
      avm_free(mse[1]);
      avm_free(sb_index);
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "Failed to search cdef");
    }
  }

  uint8_t keep0[TOTAL_STRENGTHS];
  uint8_t keep1[TOTAL_STRENGTHS];
  for (int j = 0; j < TOTAL_STRENGTHS; j++) {
    keep0[j] = 1;
    keep1[j] = 1;
  }
  CdefDualCols dual_cols;
  memset(&dual_cols, 0, sizeof(dual_cols));
  uint64_t *dual_buf = NULL;
  if (num_planes > 1) {
    if (lfmt_threads > 1 && sb_count >= CDEF_PRUNE_MIN_ROWS &&
        total_strengths >= CDEF_PRUNE_MIN_STRENGTHS) {
      prune_dominated_strengths_pair_mt(cpi, mse[0], mse[1], sb_count,
                                        total_strengths, lfmt_threads, keep0,
                                        keep1);
    } else {
      prune_dominated_strengths(mse[0], sb_count, total_strengths, keep0);
      prune_dominated_strengths(mse[1], sb_count, total_strengths, keep1);
    }
    for (int j = 0; j < TOTAL_STRENGTHS; j++) {
      dual_cols.pos0[j] = -1;
      dual_cols.pos1[j] = -1;
    }
    for (int j = 0; j < total_strengths; j++) {
      if (keep0[j]) {
        dual_cols.pos0[j] = dual_cols.n0;
        dual_cols.idx0[dual_cols.n0++] = j;
      }
      if (keep1[j]) {
        dual_cols.pos1[j] = dual_cols.n1;
        dual_cols.idx1[dual_cols.n1++] = j;
      }
    }
    const int stride = sb_count > 0 ? sb_count : 1;
    dual_cols.stride = stride;
    dual_cols.sb_count = sb_count;
    const int n0 = dual_cols.n0;
    const int n1 = dual_cols.n1;
    dual_buf = avm_malloc(((size_t)(n0 + n1 + 5) * stride + 1) *
                          sizeof(*dual_buf));
    uint64_t *p = dual_buf;
    dual_cols.y = p;
    p += (size_t)n0 * stride;
    dual_cols.uv = p;
    p += (size_t)n1 * stride;
    dual_cols.min_y = p;
    p += stride;
    dual_cols.min_uv = p;
    p += stride;
    dual_cols.best = p;
    p += stride;
    dual_cols.suffix = p;
    p += stride;
    dual_cols.active = (int *)p;
    if (!cdef_transpose_lanes_parallel(cpi, lfmt_threads, &dual_cols, mse[0],
                                       mse[1], sb_count)) {
      uint64_t *const min_y = (uint64_t *)dual_cols.min_y;
      uint64_t *const min_uv = (uint64_t *)dual_cols.min_uv;
      for (int s = 0; s < sb_count; s++) {
        min_y[s] = UINT64_MAX;
        min_uv[s] = UINT64_MAX;
      }
      uint64_t best_sum_y = UINT64_MAX;
      uint64_t best_sum_uv = UINT64_MAX;
      for (int jp = 0; jp < n0; jp++) {
        const int j = dual_cols.idx0[jp];
        uint64_t *const row = (uint64_t *)dual_cols.y + (size_t)jp * stride;
        uint64_t sum = 0;
        for (int s = 0; s < sb_count; s++) {
          const uint64_t v = mse[0][s][j];
          row[s] = v;
          sum += v;
          if (v < min_y[s]) min_y[s] = v;
        }
        if (sum < best_sum_y) {
          best_sum_y = sum;
          dual_cols.seed_y = jp;
        }
      }
      for (int kp = 0; kp < n1; kp++) {
        const int j = dual_cols.idx1[kp];
        uint64_t *const row = (uint64_t *)dual_cols.uv + (size_t)kp * stride;
        uint64_t sum = 0;
        for (int s = 0; s < sb_count; s++) {
          const uint64_t v = mse[1][s][j];
          row[s] = v;
          sum += v;
          if (v < min_uv[s]) min_uv[s] = v;
        }
        if (sum < best_sum_uv) {
          best_sum_uv = sum;
          dual_cols.seed_uv = kp;
        }
      }
    }
  }

  /* The greedy additions are prefixes of one sequence shared by all strength
     counts, so compute them once and extend the immutable prefix per count. */
  int greedy_lev0[CDEF_MAX_STRENGTHS];
  int greedy_lev1[CDEF_MAX_STRENGTHS];
  uint64_t greedy_cost[CDEF_MAX_STRENGTHS];
  if (num_planes > 1) {
    uint64_t *best_sb =
        avm_malloc((sb_count > 0 ? sb_count : 1) * sizeof(*best_sb));
    for (int i = 0; i < 8; i++) {
      greedy_cost[i] = search_one_dual(greedy_lev0, greedy_lev1, i,
                                       &dual_cols, i == 0 ? NULL : best_sb,
                                       cpi, lfmt_threads);
      if (i == 0) {
        for (int s = 0; s < sb_count; s++) {
          best_sb[s] = mse[0][s][greedy_lev0[0]] + mse[1][s][greedy_lev1[0]];
        }
      } else {
        const int l0 = greedy_lev0[i];
        const int l1 = greedy_lev1[i];
        for (int s = 0; s < sb_count; s++) {
          const uint64_t cand = mse[0][s][l0] + mse[1][s][l1];
          if (cand < best_sb[s]) best_sb[s] = cand;
        }
      }
    }
    avm_free(best_sb);
  } else {
    uint64_t *best_sb =
        avm_malloc((sb_count > 0 ? sb_count : 1) * sizeof(*best_sb));
    for (int i = 0; i < 8; i++) {
      greedy_cost[i] = search_one(greedy_lev0, i, mse[0], sb_count,
                                  pick_method, i == 0 ? NULL : best_sb);
      if (i == 0) {
        for (int s = 0; s < sb_count; s++) {
          best_sb[s] = mse[0][s][greedy_lev0[0]];
        }
      } else {
        const int l0 = greedy_lev0[i];
        for (int s = 0; s < sb_count; s++) {
          const uint64_t cand = mse[0][s][l0];
          if (cand < best_sb[s]) best_sb[s] = cand;
        }
      }
    }
    avm_free(best_sb);
  }

  /* The eight whole-frame refinements are independent given the frozen greedy
     prefixes. Run them as one batch, largest first, each with private scratch;
     the signalling simulation, MI updates and RD selection below replay in
     count order exactly as the serial loop did. */
  CdefRefineResult refine_results[8];
  memset(refine_results, 0, sizeof(refine_results));
  CdefRefineJob refine_jobs[8];
  int *sim_gi = avm_malloc((sb_count > 0 ? sb_count : 1) * sizeof(*sim_gi));
  const int map_elems = nvfb * nhfb > 0 ? nvfb * nhfb : 1;
  int8_t *strength_maps =
      (int8_t *)avm_malloc((size_t)8 * map_elems * sizeof(*strength_maps));
  const int refine_stride = sb_count > 0 ? sb_count : 1;
  uint64_t *refine_best = NULL;
  uint64_t *refine_suffix = NULL;
  int *refine_active = NULL;
  if (num_planes > 1) {
    refine_best =
        (uint64_t *)avm_malloc((size_t)8 * refine_stride * sizeof(*refine_best));
    // Keep suffix followed by active in each slot exactly like dual_buf: the
    // suffix terminator at index stride shares storage with active[0..1] in
    // the original layout, and active needs stride ints after that.
    refine_suffix = (uint64_t *)avm_malloc((size_t)8 * 2 * refine_stride *
                                           sizeof(*refine_suffix));
    refine_active = NULL;
  }
  for (int i = 0; i < 8; ++i) {
    const int slot = 7 - i;
    CdefRefineJob *const job = &refine_jobs[i];
    job->dual_cols = &dual_cols;
    job->mse0 = mse[0];
    job->mse1 = mse[1];
    job->cm = cm;
    job->mi_params = mi_params;
    job->sb_index = sb_index;
    job->sim_gi = sim_gi;
    job->strength_map = strength_maps + (size_t)slot * map_elems;
    job->nvfb = nvfb;
    job->nhfb = nhfb;
    job->num_planes = num_planes;
    job->rdmult = rdmult;
    job->nb_strengths = slot + 1;
    job->slot = slot;
    job->dual = num_planes > 1;
    job->greedy_lev0 = greedy_lev0;
    job->greedy_lev1 = greedy_lev1;
    job->greedy_cost = greedy_cost;
    job->pick_method = pick_method;
    job->sb_count = sb_count;
  }
  CdefRefineBatch refine_batch;
  memset(&refine_batch, 0, sizeof(refine_batch));
  refine_batch.jobs = refine_jobs;
  refine_batch.results = refine_results;
  refine_batch.best_buf = refine_best;
  refine_batch.suffix_buf = refine_suffix;
  refine_batch.active_buf = refine_active;
  refine_batch.stride = refine_stride;
  refine_batch.num_jobs = 8;
  refine_batch.next_job = 0;
  const int refine_threads = lfmt_threads > 8 ? 8 : lfmt_threads;
  int refine_dispatched = 0;
  if (refine_threads > 1) {
    AVxWorker *const refine_workers = av2_lfmt_pool_get(cpi, refine_threads);
    if (refine_workers != NULL) {
      const AVxWorkerInterface *const winterface = avm_get_worker_interface();
      for (int i = 1; i < refine_threads; ++i) {
        AVxWorker *const worker = &refine_workers[i - 1];
        worker->hook = cdef_refine_worker_hook;
        worker->data1 = &refine_batch;
        worker->data2 = NULL;
        av2_lfmt_launch(worker);
      }
      av2_lfmt_team_end();
      cdef_refine_worker_hook(&refine_batch, NULL);
      for (int i = 1; i < refine_threads; ++i) {
        if (!winterface->sync(&refine_workers[i - 1])) {
          assert(0 && "AV2_LFMT CDEF refine worker failed");
        }
      }
      refine_dispatched = 1;
    }
  }
  if (!refine_dispatched) {
    for (int i = 0; i < 8; ++i) {
      cdef_refine_run_job(&refine_batch, &refine_jobs[i]);
    }
  }

  /* The strength-count simulations ran inside each refinement job with a
     private CDF seed and neighbor-strength map. Select the winning count in
     rank order here and commit only its strength list. */
  int *win_gi = avm_malloc((sb_count > 0 ? sb_count : 1) * sizeof(*win_gi));
  int replay_ok = 0;
  int best_nb_strength = 0;
  uint64_t best_rd = UINT64_MAX;
  CdefInfo *const cdef_info = &cm->cdef_info;
  int best_cdef_on = 0;
  for (int nb_strengths = 1; nb_strengths <= 8; nb_strengths++) {
    const CdefRefineResult *const refine_res =
        &refine_results[nb_strengths - 1];
    const CdefSimResult *const sim = &refine_res->sim;
    if (!sim->valid || sim->rd >= best_rd) continue;
    best_cdef_on = sim->is_cdef_on;
    best_rd = sim->rd;
    best_nb_strength = nb_strengths;
    // The count-2 simulation starts from the same CDF seed and raster-order
    // contexts as this final minimisation (count 1 updates no CDF), so its
    // per-block winners can be replayed.
    replay_ok = (nb_strengths == 2);
    if (replay_ok) memcpy(win_gi, sim_gi, sb_count * sizeof(*win_gi));
    memcpy(cdef_info->cdef_strengths, refine_res->best_lev0,
           nb_strengths * sizeof(refine_res->best_lev0[0]));
    if (num_planes > 1) {
      memcpy(cdef_info->cdef_uv_strengths, refine_res->best_lev1,
             nb_strengths * sizeof(refine_res->best_lev1[0]));
    }
  }

  if (best_cdef_on) {
    uint64_t unfiltered_rd =
        RDCOST(rdmult, av2_cost_literal(1), unfiltered_mse * 16);

    if (unfiltered_rd < INT64_MAX && bias_against_cdef) {
      const double bias_against_cdef_thr = 0.9;
      unfiltered_rd = (int64_t)(unfiltered_rd * bias_against_cdef_thr);
    }

    if (unfiltered_rd < best_rd) {
      best_nb_strength = 1;
      cm->cdef_info.cdef_frame_enable = 0;
      cm->cdef_info.cdef_strengths[0] = 0;
      cm->cdef_info.nb_cdef_strengths = 1;
      cm->cdef_info.cdef_uv_strengths[0] = 0;
    }
  }

  av2_copy(cdef_strength_index0_cdf, cm->fc->cdef_strength_index0_cdf);
  av2_copy(cdef_cdf, cm->fc->cdef_cdf);
  cdef_info->nb_cdef_strengths = best_nb_strength;
  int final_cost_from_cdf[CDEF_STRENGTHS_NUM];
  if (best_nb_strength > 2) {
    av2_cost_tokens_from_cdf(final_cost_from_cdf,
                             cdef_cdf[best_nb_strength - 3], CDEF_STRENGTHS_NUM,
                             NULL);
  }
  int8_t *final_map = (int8_t *)avm_malloc((size_t)(nvfb * nhfb > 0 ? nvfb * nhfb : 1) *
                                           sizeof(*final_map));
  memset(final_map, -1, (size_t)nvfb * nhfb);
  for (int i = 0; i < sb_count; i++) {
    uint64_t best_mse = UINT64_MAX;
    int best_gi = 0;
    const int final_pos = sb_index[i];
    const int final_mi_row = final_pos / mi_params->mi_stride;
    const int final_mi_col = final_pos % mi_params->mi_stride;
    const int final_fbr = final_mi_row / MI_SIZE_64X64;
    const int final_fbc = final_mi_col / MI_SIZE_64X64;
    const int strength_index0_ctx =
        cdef_map_context(final_fbr, final_fbc, nhfb, final_map);
    int strength_index0_cost[2];
    if (best_nb_strength >= 2) {
      av2_cost_tokens_from_cdf(strength_index0_cost,
                               cdef_strength_index0_cdf[strength_index0_ctx], 2,
                               NULL);
    }
    if (best_nb_strength >= 2 && replay_ok) {
      best_gi = win_gi[i];
    } else {
      for (int gi = 0; gi < best_nb_strength; gi++) {
        uint64_t curr = mse[0][i][cdef_info->cdef_strengths[gi]];
        if (num_planes > 1)
          curr += mse[1][i][cdef_info->cdef_uv_strengths[gi]];
        int sb_rate_cost = 0;
        if (best_nb_strength >= 2) {
          if (gi == 0) {
            sb_rate_cost = strength_index0_cost[1];
          } else if (gi == 1 && best_nb_strength == 2) {
            sb_rate_cost = strength_index0_cost[0];
          } else {
            sb_rate_cost = strength_index0_cost[0] + final_cost_from_cdf[gi - 1];
          }
        }
        curr = RDCOST(rdmult, sb_rate_cost, curr * 16);
        if (curr < best_mse) {
          best_gi = gi;
          best_mse = curr;
        }
      }
    }
    if (best_nb_strength >= 2) {
#if CONFIG_ENTROPY_STATS
      ++td->counts
            ->cdef_strength_index0_cnts[strength_index0_ctx][best_gi == 0];
      if (best_nb_strength > 2 && best_gi >= 1) {
        ++td->counts->cdef_cnts[best_nb_strength - 3][best_gi];
      }
#endif  // CONFIG_ENTROPY_STATS
      update_cdf(cdef_strength_index0_cdf[strength_index0_ctx], best_gi == 0,
                 2);
      if (best_nb_strength > 2 && best_gi >= 1) {
        update_cdf(cdef_cdf[best_nb_strength - 3], best_gi - 1,
                   best_nb_strength - 1);
        av2_cost_tokens_from_cdf(final_cost_from_cdf,
                                 cdef_cdf[best_nb_strength - 3],
                                 CDEF_STRENGTHS_NUM, NULL);
      }
    }

    mi_params->mi_grid_base[sb_index[i]]->cdef_strength = best_gi;
    BLOCK_SIZE bsize_y =
        mi_params->mi_grid_base[sb_index[i]]->sb_type[PLANE_TYPE_Y];
    cdef_map_write_block(mi_params, final_fbr, final_fbc, nhfb, final_map,
                         best_gi, bsize_y);
    const int bh = mi_size_high[bsize_y];
    const int bw = mi_size_wide[bsize_y];
    int mi_row = sb_index[i] / mi_params->mi_stride;
    int mi_col = sb_index[i] % mi_params->mi_stride;
    int nhb = AVMMIN(AVMMAX(bw, MI_SIZE_64X64), mi_params->mi_cols - mi_col);
    int nvb = AVMMIN(AVMMAX(bh, MI_SIZE_64X64), mi_params->mi_rows - mi_row);
    for (int j = 0; j < nvb; j++) {
      for (int k = 0; k < nhb; k++) {
        const int grid_idx = get_mi_grid_idx(mi_params, mi_row + j, mi_col + k);
        mi_params->mi_grid_base[grid_idx]->cdef_strength = best_gi;
      }
    }
  }

  if (fast) {
    for (int j = 0; j < cdef_info->nb_cdef_strengths; j++) {
      const int luma_strength = cdef_info->cdef_strengths[j];
      const int chroma_strength = cdef_info->cdef_uv_strengths[j];
      int pri_strength, sec_strength;

      STORE_CDEF_FILTER_STRENGTH(cdef_info->cdef_strengths[j], pick_method,
                                 luma_strength);
      STORE_CDEF_FILTER_STRENGTH(cdef_info->cdef_uv_strengths[j], pick_method,
                                 chroma_strength);
    }
  }

  cdef_info->cdef_damping = damping;
  cdef_info->cdef_frame_enable =
      (cdef_info->nb_cdef_strengths > 1 || cdef_info->cdef_strengths[0] ||
       cdef_info->cdef_uv_strengths[0]);

  if (dual_buf) avm_free(dual_buf);
  if (refine_best) avm_free(refine_best);
  if (refine_suffix) avm_free(refine_suffix);
  if (refine_active) avm_free(refine_active);
  avm_free(mse[0]);
  avm_free(mse[1]);
  avm_free(final_map);
  avm_free(strength_maps);
  avm_free(sim_gi);
  avm_free(win_gi);
  avm_free(sb_index);
}
