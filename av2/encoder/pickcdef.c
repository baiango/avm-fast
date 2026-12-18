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

#include "config/avm_dsp_rtcd.h"
#include "config/avm_scale_rtcd.h"

#include "avm/avm_integer.h"
#include "avm_ports/system_state.h"
#include "av2/common/av2_common_int.h"
#include "av2/common/reconinter.h"
#include "av2/encoder/encoder.h"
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
#define CDEF_UNAVAILABLE ((uint64_t)1 << 50)

typedef struct {
  const uint64_t *y;
  const uint64_t *uv;
  const uint64_t *min_y;
  const uint64_t *min_uv;
  uint64_t *best;
  uint64_t *suffix;
  int *active;
  uint64_t sum_y[TOTAL_STRENGTHS];
  uint64_t sum_uv[TOTAL_STRENGTHS];
  uint8_t skip_y[TOTAL_STRENGTHS];
  uint8_t skip_uv[TOTAL_STRENGTHS];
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

/* Search for the best luma+chroma strength to add as an option, knowing we
   already selected nb_strengths options. */
static uint64_t search_one_dual(int *lev0, int *lev1, int nb_strengths,
                                const CdefDualCols *cols,
                                const uint64_t *best_sb) {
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
  int best_pos = -1;
  if (seed_total < best_tot_mse) {
    best_tot_mse = seed_total;
    best_id0 = idx0[seed_j];
    best_id1 = idx1[seed_k];
    best_pos = seed_pos;
  }
  for (int jp = 0; jp < n0; jp++) {
    const uint64_t *const yrow = ycols + (size_t)jp * stride;
    for (int kp = 0; kp < n1; kp++) {
      const int pos = jp * ncols + kp;
      if (pos == seed_pos) continue;
      const uint64_t *const uvrow = uvcols + (size_t)kp * stride;
      if (cols->skip_y[jp] && cols->skip_uv[kp]) continue;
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
        if (lb > best_tot_mse ||
            (lb == best_tot_mse && (best_pos < 0 || pos > best_pos))) {
          break;
        }
      }
      if (ai == active_n &&
          (total < best_tot_mse ||
           (total == best_tot_mse && best_pos >= 0 && pos < best_pos))) {
        best_tot_mse = total;
        best_id0 = idx0[jp];
        best_id1 = idx1[kp];
        best_pos = pos;
      }
    }
  }
  lev0[nb_strengths] = best_id0;
  lev1[nb_strengths] = best_id1;
  return best_tot_mse;
}

static void mark_bottom_half(const uint64_t *sum, int n, uint8_t *bottom) {
  if (n <= 0) return;
  uint64_t sorted[TOTAL_STRENGTHS];
  memcpy(sorted, sum, (size_t)n * sizeof(sorted[0]));
  for (int i = 1; i < n; ++i) {
    const uint64_t v = sorted[i];
    int j = i - 1;
    while (j >= 0 && sorted[j] > v) {
      sorted[j + 1] = sorted[j];
      j--;
    }
    sorted[j + 1] = v;
  }
  const int bottom_count = n / 2;
  if (bottom_count <= 0) return;
  const uint64_t threshold = sorted[n - bottom_count];
  for (int j = 0; j < n; ++j) bottom[j] = sum[j] >= threshold;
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
          return best_tot_mse;
        }
        total_iters = i + rem;
      }
      break;
    }
    for (j = 0; j < nb_strengths - 1; j++) {
      best_lev0[j] = best_lev0[j + 1];
      best_lev1[j] = best_lev1[j + 1];
    }
    best_tot_mse =
        search_one_dual(best_lev0, best_lev1, nb_strengths - 1, cols, NULL);
    memcpy(lev0_hist[i + 1], best_lev0, nb_strengths * sizeof(best_lev0[0]));
    memcpy(lev1_hist[i + 1], best_lev1, nb_strengths * sizeof(best_lev1[0]));
    cost_hist[i + 1] = best_tot_mse;
  }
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

static AVM_INLINE int get_cdef_context(const AV2_COMMON *const cm,
                                       int cur_cdef_pos) {
  const CommonModeInfoParams *const mi_params = &cm->mi_params;

  int mi_row = cur_cdef_pos / mi_params->mi_stride;
  int mi_col = cur_cdef_pos % mi_params->mi_stride;

  const int neighbor0_cdef_x = mi_col - MI_SIZE_64X64;
  const int neighbor0_cdef_y = mi_row;
  const int neighbor1_cdef_x = mi_col;
  const int neighbor1_cdef_y = mi_row - MI_SIZE_64X64;
  if (mi_row > 0 && mi_col > 0) {
    const int neighbor0_cdef_idx =
        neighbor0_cdef_y * mi_params->mi_stride + neighbor0_cdef_x;
    const int neighbor1_cdef_idx =
        neighbor1_cdef_y * mi_params->mi_stride + neighbor1_cdef_x;

    const int neighbor0_strength_0 =
        mi_params->mi_grid_base[neighbor0_cdef_idx]->cdef_strength == 0;
    const int neighbor1_strength_0 =
        mi_params->mi_grid_base[neighbor1_cdef_idx]->cdef_strength == 0;
    return neighbor0_strength_0 && neighbor1_strength_0
               ? 3
               : neighbor0_strength_0 || neighbor1_strength_0;
  } else if (mi_row > 0 || mi_col > 0) {
    int neighbor_cdef_idx = 0;
    if (mi_row > 0) {
      neighbor_cdef_idx =
          neighbor1_cdef_y * mi_params->mi_stride + neighbor1_cdef_x;
    } else {
      neighbor_cdef_idx =
          neighbor0_cdef_y * mi_params->mi_stride + neighbor0_cdef_x;
    }

    const int neighbor_strength_0 =
        mi_params->mi_grid_base[neighbor_cdef_idx]->cdef_strength == 0;
    return neighbor_strength_0 ? 2 : 0;
  } else {
    return 0;
  }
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
  AV2_COMMON *cm;
  const YV12_BUFFER_CONFIG *frame;
  const YV12_BUFFER_CONFIG *ref;
  MACROBLOCKD *xd;
  const CdefSbUnit *units;
  int num_units;
  int nthreads;
  int worker;
  // Work-stealing cursor and cumulative weight of the sorted unit list.
  int *next_unit;
  const int64_t *unit_prefix;
  int64_t total_weight;
  int pick_method;
  int total_strengths;
  int damping;
  int coeff_shift;
  int num_planes;
  const CommonModeInfoParams *mi_params;
  int nvfb;
  int nhfb;
  uint64_t (*mse0)[TOTAL_STRENGTHS];
  uint64_t (*mse1)[TOTAL_STRENGTHS];
  int *sb_index;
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

// Enumerates the filter blocks that the serial search would visit, in the same
// order, and records the index of each block in the MSE arrays. BRU-inactive
// blocks are marked in the mode info exactly as the serial loop does.
static int cdef_collect_sbs(AV2_COMMON *cm, const CommonModeInfoParams *mi_params,
                            int nvfb, int nhfb, int total_strengths,
                            int num_planes, CdefSbUnit **out) {
  const int max_sbs = nvfb * nhfb;
  CdefSbUnit *units = (CdefSbUnit *)avm_malloc(max_sbs * sizeof(*units));
  int count = 0;
  for (int fbr = 0; fbr < nvfb; ++fbr) {
    for (int fbc = 0; fbc < nhfb; ++fbc) {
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
      const int64_t filter_cost =
          blocks_8x8 * total_strengths * num_planes;
      units[count].fbr = fbr;
      units[count].fbc = fbc;
      units[count].idx = count;
      units[count].weight = AVMMAX(blocks_8x8 + filter_cost, (int64_t)1);
      count++;
    }
  }
  *out = units;
  return count;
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

static int cdef_has_clear_direction(const int var[CDEF_NBLOCKS][CDEF_NBLOCKS],
                                    const cdef_list *dlist, int cdef_count) {
  if (cdef_count <= 0) return 0;
  int high = 0;
  for (int bi = 0; bi < cdef_count; ++bi) {
    const int by = dlist[bi].by;
    const int bx = dlist[bi].bx;
    if (var[by][bx] >= 16384) high++;
  }
  return high * 2 >= cdef_count;
}

static int cdef_is_smooth(const int var[CDEF_NBLOCKS][CDEF_NBLOCKS],
                          const cdef_list *dlist, int cdef_count) {
  if (cdef_count <= 0) return 0;
  int64_t sum = 0;
  int max_var = 0;
  for (int bi = 0; bi < cdef_count; ++bi) {
    const int by = dlist[bi].by;
    const int bx = dlist[bi].bx;
    const int v = var[by][bx];
    sum += v;
    if (v > max_var) max_var = v;
  }
  return sum <= (int64_t)cdef_count * 512 && max_var <= 2048;
}

static int cdef_chroma_is_neutral(const MACROBLOCKD *xd,
                                  const cdef_list *dlist, int cdef_count,
                                  int fbr, int fbc, int num_planes,
                                  const int *xdec, const int *ydec,
                                  const int *mi_wide_l2, const int *mi_high_l2,
                                  int coeff_shift) {
  if (num_planes <= 1 || cdef_count <= 0) return 0;
  for (int p = 1; p < num_planes && p < 3; ++p) {
    const int bw = 8 >> xdec[p];
    const int bh = 8 >> ydec[p];
    const int row = fbr * MI_SIZE_64X64 << mi_high_l2[p];
    const int col = fbc * MI_SIZE_64X64 << mi_wide_l2[p];
    const int stride = xd->plane[p].dst.stride;
    const uint16_t *base = xd->plane[p].dst.buf + row * stride + col;
    int lo = 1 << 30;
    int hi = -1;
    for (int bi = 0; bi < cdef_count; ++bi) {
      const int y0 = dlist[bi].by * bh;
      const int x0 = dlist[bi].bx * bw;
      for (int iy = 0; iy < bh; ++iy) {
        const uint16_t *src = base + (y0 + iy) * stride + x0;
        for (int ix = 0; ix < bw; ++ix) {
          const int v = src[ix] >> coeff_shift;
          if (v < lo) lo = v;
          if (v > hi) hi = v;
          if (hi - lo > 1) return 0;
        }
      }
    }
  }
  return 1;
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
  cdef_list dlist[MI_SIZE_256X256 * MI_SIZE_256X256];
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

  const int cdef_count = av2_cdef_compute_sb_list(
      ctx->cm, mi_params, fbr * MI_SIZE_64X64, fbc * MI_SIZE_64X64, dlist, bs,
      ctx->num_planes);
  const int yoff = CDEF_VBORDER * (fbr != 0);
  const int xoff = CDEF_HBORDER * (fbc != 0);
  const int neutral_chroma = cdef_chroma_is_neutral(
      xd, dlist, cdef_count, fbr, fbc, ctx->num_planes, ctx->xdec, ctx->ydec,
      ctx->mi_wide_l2, ctx->mi_high_l2, ctx->coeff_shift);
  int dirinit = 0;
  int prune_secondary = 0;
  int smooth_luma = 0;
  const int tot_sec = ctx->pick_method == CDEF_FAST_SEARCH_LVL3
                          ? REDUCED_SEC_STRENGTHS_LVL3
                          : CDEF_SEC_STRENGTHS;
  const int total_pri = ctx->total_strengths / tot_sec;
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
    uint64_t neutral_weak_mse = 0;
    for (int gi = 0; gi < ctx->total_strengths; gi++) {
      int pri_strength, sec_strength;
      get_cdef_filter_strengths(ctx->pick_method, &pri_strength, &sec_strength,
                                gi);
      const int pri_idx = gi / tot_sec;
      if (pli == 0 && smooth_luma && (pri_idx & 1) &&
          pri_idx + 1 < total_pri) {
        continue;
      }
      uint64_t curr_mse;
      if (pli > 0 && neutral_chroma && gi > 1) {
        curr_mse = neutral_weak_mse;
      } else if (pli == 0 && prune_secondary && sec_strength >= 2) {
        curr_mse = CDEF_UNAVAILABLE;
      } else if (pri_strength == 0 && sec_strength == 0) {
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
            sec_strength + (sec_strength == 3), ctx->damping,
            ctx->coeff_shift);
        curr_mse = compute_cdef_dist_fn(
            ctx->ref_buffer[pli], ctx->ref_stride[pli], tmp_dst, dlist,
            cdef_count, ctx->bsize[pli], ctx->coeff_shift, row, col);
      }
      if (pli == 0 && gi == 1) {
        prune_secondary = cdef_has_clear_direction(var, dlist, cdef_count);
        smooth_luma = cdef_is_smooth(var, dlist, cdef_count);
      }
      if (pli > 0 && neutral_chroma && gi == 1) {
        neutral_weak_mse = curr_mse;
      }
      if (gi == 0) *unfiltered_out += curr_mse;
      if (pli == 0)
        ctx->mse0[sb_count][gi] = curr_mse;
      else if (pli == 1)
        ctx->mse1[sb_count][gi] = curr_mse;
      else
        ctx->mse1[sb_count][gi] += curr_mse;
    }
    if (pli == 0 && smooth_luma) {
      for (int pri_idx = 1; pri_idx + 1 < total_pri; pri_idx += 2) {
        for (int sec_idx = 0; sec_idx < tot_sec; ++sec_idx) {
          const int gi = pri_idx * tot_sec + sec_idx;
          const int gi_lo = (pri_idx - 1) * tot_sec + sec_idx;
          const int gi_hi = (pri_idx + 1) * tot_sec + sec_idx;
          int p_lo, sec_lo, p_mid, sec_mid, p_hi, sec_hi;
          get_cdef_filter_strengths(ctx->pick_method, &p_lo, &sec_lo, gi_lo);
          get_cdef_filter_strengths(ctx->pick_method, &p_mid, &sec_mid, gi);
          get_cdef_filter_strengths(ctx->pick_method, &p_hi, &sec_hi, gi_hi);
          const uint64_t lo = ctx->mse0[sb_count][gi_lo];
          const uint64_t hi = ctx->mse0[sb_count][gi_hi];
          if ((prune_secondary && sec_mid >= 2) || lo >= CDEF_UNAVAILABLE ||
              hi >= CDEF_UNAVAILABLE) {
            ctx->mse0[sb_count][gi] = CDEF_UNAVAILABLE;
          } else {
            const int den = p_hi - p_lo;
            const uint64_t num =
                lo * (uint64_t)(p_hi - p_mid) +
                hi * (uint64_t)(p_mid - p_lo);
            ctx->mse0[sb_count][gi] =
                (num + (uint64_t)(den / 2)) / (uint64_t)den;
          }
        }
      }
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
  const int num_units = ctx->num_units;
  const int active = ctx->nthreads;
  const int64_t *prefix = ctx->unit_prefix;
  int *const next_unit = ctx->next_unit;
  for (;;) {
    int begin = __atomic_load_n(next_unit, __ATOMIC_RELAXED);
    if (begin >= num_units) break;
    const int remaining_units = num_units - begin;
    int end;
    if (remaining_units <= 2 * active) {
      end = begin + 1;
    } else {
      int64_t target = (ctx->total_weight - prefix[begin]) / (2 * active);
      if (target < 1) target = 1;
      int64_t acc = 0;
      end = begin;
      while (end < num_units && acc < target) {
        acc += prefix[end + 1] - prefix[end];
        ++end;
      }
      if (end <= begin) end = begin + 1;
    }
    if (!__atomic_compare_exchange_n(next_unit, &begin, end, 0,
                                     __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
      continue;
    }
    for (int i = begin; i < end; ++i) {
      cdef_eval_sb(ctx, &ctx->units[i], &unfiltered);
    }
  }
  ctx->unfiltered_sum = unfiltered;
  return 1;
}

void av2_cdef_search(AV2_COMP *cpi, const YV12_BUFFER_CONFIG *frame,
                     const YV12_BUFFER_CONFIG *ref, AV2_COMMON *cm,
                     MACROBLOCKD *xd,
#if CONFIG_ENTROPY_STATS
                     ThreadData *td,
#endif  // CONFIG_ENTROPY_STATS
                     CDEF_PICK_METHOD pick_method, int rdmult,
                     int bias_against_cdef) {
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

  cdef_list dlist[MI_SIZE_256X256 * MI_SIZE_256X256];
  int dir[CDEF_NBLOCKS][CDEF_NBLOCKS] = { { 0 } };
  int var[CDEF_NBLOCKS][CDEF_NBLOCKS] = { { 0 } };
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
  DECLARE_ALIGNED(32, uint16_t, tmp_dst[1 << (MAX_SB_SIZE_LOG2 * 2)]);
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

  copy_fn_t copy_fn;
  compute_cdef_dist_t compute_cdef_dist_fn;

  copy_fn = copy_sb16_16_highbd;
  compute_cdef_dist_fn = compute_cdef_dist_highbd;

  DECLARE_ALIGNED(32, uint16_t, inbuf[CDEF_INBUF_SIZE]);
  uint16_t *const in = inbuf + CDEF_VBORDER * CDEF_BSTRIDE + CDEF_HBORDER;
  const int coeff_shift = AVMMAX(cm->seq_params.bit_depth - 8, 0);
  int sb_count = 0;
  const int lfmt_threads = av2_lfmt_num_workers(cpi);
  if (lfmt_threads > 1) {
    CdefSbUnit *units = NULL;
    sb_count = cdef_collect_sbs(cm, mi_params, nvfb, nhfb, total_strengths,
                                num_planes, &units);
    if (sb_count > 1) {
      qsort(units, sb_count, sizeof(*units), cdef_unit_weight_cmp);
    }
    int64_t *unit_prefix =
        (int64_t *)avm_malloc((size_t)(sb_count + 1) * sizeof(*unit_prefix));
    unit_prefix[0] = 0;
    for (int i = 0; i < sb_count; ++i) {
      unit_prefix[i + 1] = unit_prefix[i] + units[i].weight;
    }
    DECLARE_ALIGNED(128, int, next_unit);
    next_unit = 0;
    CdefCtx ctxs[MAX_NUM_THREADS];
    for (int t = 0; t < lfmt_threads; ++t) {
      CdefCtx *c = &ctxs[t];
      memset(c, 0, sizeof(*c));
      c->cm = cm;
      c->frame = frame;
      c->ref = ref;
      c->xd = xd;
      c->units = units;
      c->num_units = sb_count;
      c->nthreads = lfmt_threads;
      c->worker = t;
      c->next_unit = &next_unit;
      c->unit_prefix = unit_prefix;
      c->total_weight = unit_prefix[sb_count];
      c->pick_method = pick_method;
      c->total_strengths = total_strengths;
      c->damping = damping;
      c->coeff_shift = coeff_shift;
      c->num_planes = num_planes;
      c->mi_params = mi_params;
      c->nvfb = nvfb;
      c->nhfb = nhfb;
      c->mse0 = mse[0];
      c->mse1 = mse[1];
      c->sb_index = sb_index;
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
    AVxWorker *const workers = av2_lfmt_pool_get(cpi, lfmt_threads);
    const AVxWorkerInterface *const winterface = avm_get_worker_interface();
    if (workers != NULL) {
      for (int i = 1; i < lfmt_threads; ++i) {
        AVxWorker *const worker = &workers[i - 1];
        worker->hook = cdef_eval_worker_hook;
        worker->data1 = &ctxs[i];
        worker->data2 = NULL;
        winterface->launch(worker);
      }
      cdef_eval_worker_hook(&ctxs[0], NULL);
      for (int i = 1; i < lfmt_threads; ++i) {
        if (!winterface->sync(&workers[i - 1])) {
          assert(0 && "AV2_LFMT CDEF worker failed");
        }
      }
    } else {
      for (int t = 0; t < lfmt_threads; ++t) {
        cdef_eval_worker_hook(&ctxs[t], NULL);
      }
    }
    unfiltered_mse = 0;
    for (int t = 0; t < lfmt_threads; ++t) {
      unfiltered_mse += ctxs[t].unfiltered_sum;
      if (ctxs[t].halo_keys != NULL) avm_free(ctxs[t].halo_keys);
      if (ctxs[t].halo_rows != NULL) avm_free(ctxs[t].halo_rows);
    }
    avm_free(unit_prefix);
    avm_free(units);
  } else {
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

      const int cdef_count =
          av2_cdef_compute_sb_list(cm, mi_params, fbr * MI_SIZE_64X64,
                                   fbc * MI_SIZE_64X64, dlist, bs, num_planes);

      const int yoff = CDEF_VBORDER * (fbr != 0);
      const int xoff = CDEF_HBORDER * (fbc != 0);
      const int neutral_chroma = cdef_chroma_is_neutral(
          xd, dlist, cdef_count, fbr, fbc, num_planes, xdec, ydec, mi_wide_l2,
          mi_high_l2, coeff_shift);
      int dirinit = 0;
      int prune_secondary = 0;
      int smooth_luma = 0;
      const int tot_sec = pick_method == CDEF_FAST_SEARCH_LVL3
                              ? REDUCED_SEC_STRENGTHS_LVL3
                              : CDEF_SEC_STRENGTHS;
      const int total_pri = total_strengths / tot_sec;
      for (int pli = 0; pli < num_planes; pli++) {
        /* We avoid filtering the pixels for which some of the pixels to
           average are outside the frame. We could change the filter instead,
           but it would add special cases for any future vectorization. */
        const int ysize = (nvb << mi_high_l2[pli]) +
                          CDEF_VBORDER * (fbr + vb_step < nvfb) + yoff;
        const int xsize = (nhb << mi_wide_l2[pli]) +
                          CDEF_HBORDER * (fbc + hb_step < nhfb) + xoff;
        const int row = fbr * MI_SIZE_64X64 << mi_high_l2[pli];
        const int col = fbc * MI_SIZE_64X64 << mi_wide_l2[pli];
        fill_cdef_halo(inbuf, CDEF_VBORDER - yoff, CDEF_HBORDER - xoff, ysize,
                       xsize);
        copy_fn(&in[(-yoff * CDEF_BSTRIDE - xoff)], CDEF_BSTRIDE,
                xd->plane[pli].dst.buf, row - yoff, col - xoff,
                xd->plane[pli].dst.stride, ysize, xsize);
        uint64_t neutral_weak_mse = 0;
        for (int gi = 0; gi < total_strengths; gi++) {
          int pri_strength, sec_strength;
          get_cdef_filter_strengths(pick_method, &pri_strength, &sec_strength,
                                    gi);
          const int pri_idx = gi / tot_sec;
          if (pli == 0 && smooth_luma && (pri_idx & 1) &&
              pri_idx + 1 < total_pri) {
            continue;
          }
          uint64_t curr_mse;
          if (pli > 0 && neutral_chroma && gi > 1) {
            curr_mse = neutral_weak_mse;
          } else if (pli == 0 && prune_secondary && sec_strength >= 2) {
            curr_mse = CDEF_UNAVAILABLE;
          } else if (pri_strength == 0 && sec_strength == 0) {
            curr_mse = compute_cdef_dist_staged_highbd(
                ref_buffer[pli], ref_stride[pli], in, CDEF_BSTRIDE, dlist,
                cdef_count, bsize[pli], coeff_shift, row, col);
          } else {
            av2_cdef_filter_fb(
                NULL, tmp_dst, CDEF_BSTRIDE, in, xdec[pli], ydec[pli], dir,
                &dirinit, var, pli, dlist, cdef_count, pri_strength,
                sec_strength + (sec_strength == 3), damping, coeff_shift);
            curr_mse = compute_cdef_dist_fn(
                ref_buffer[pli], ref_stride[pli], tmp_dst, dlist, cdef_count,
                bsize[pli], coeff_shift, row, col);
          }
          if (pli == 0 && gi == 1) {
            prune_secondary = cdef_has_clear_direction(var, dlist, cdef_count);
            smooth_luma = cdef_is_smooth(var, dlist, cdef_count);
          }
          if (pli > 0 && neutral_chroma && gi == 1) {
            neutral_weak_mse = curr_mse;
          }
          if (gi == 0) {
            unfiltered_mse += curr_mse;
          }
          if (pli < 2)
            mse[pli][sb_count][gi] = curr_mse;
          else
            mse[1][sb_count][gi] += curr_mse;
        }
        if (pli == 0 && smooth_luma) {
          for (int pri_idx = 1; pri_idx + 1 < total_pri; pri_idx += 2) {
            for (int sec_idx = 0; sec_idx < tot_sec; ++sec_idx) {
              const int gi = pri_idx * tot_sec + sec_idx;
              const int gi_lo = (pri_idx - 1) * tot_sec + sec_idx;
              const int gi_hi = (pri_idx + 1) * tot_sec + sec_idx;
              int p_lo, sec_lo, p_mid, sec_mid, p_hi, sec_hi;
              get_cdef_filter_strengths(pick_method, &p_lo, &sec_lo, gi_lo);
              get_cdef_filter_strengths(pick_method, &p_mid, &sec_mid, gi);
              get_cdef_filter_strengths(pick_method, &p_hi, &sec_hi, gi_hi);
              const uint64_t lo = mse[0][sb_count][gi_lo];
              const uint64_t hi = mse[0][sb_count][gi_hi];
              if ((prune_secondary && sec_mid >= 2) ||
                  lo >= CDEF_UNAVAILABLE || hi >= CDEF_UNAVAILABLE) {
                mse[0][sb_count][gi] = CDEF_UNAVAILABLE;
              } else {
                const int den = p_hi - p_lo;
                const uint64_t num =
                    lo * (uint64_t)(p_hi - p_mid) +
                    hi * (uint64_t)(p_mid - p_lo);
                mse[0][sb_count][gi] =
                    (num + (uint64_t)(den / 2)) / (uint64_t)den;
              }
            }
          }
        }
      }
      sb_index[sb_count++] =
          MI_SIZE_64X64 * fbr * mi_params->mi_stride + MI_SIZE_64X64 * fbc;
    }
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
    prune_dominated_strengths(mse[0], sb_count, total_strengths, keep0);
    prune_dominated_strengths(mse[1], sb_count, total_strengths, keep1);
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
      dual_cols.sum_y[jp] = sum;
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
      dual_cols.sum_uv[kp] = sum;
      if (sum < best_sum_uv) {
        best_sum_uv = sum;
        dual_cols.seed_uv = kp;
      }
    }
    uint8_t help_y[TOTAL_STRENGTHS] = { 0 };
    uint8_t help_uv[TOTAL_STRENGTHS] = { 0 };
    for (int jp = 0; jp < n0; jp++) {
      const uint64_t *const row = dual_cols.y + (size_t)jp * stride;
      for (int s = 0; s < sb_count; s++) {
        if (row[s] == min_y[s]) {
          help_y[jp] = 1;
          break;
        }
      }
    }
    for (int kp = 0; kp < n1; kp++) {
      const uint64_t *const row = dual_cols.uv + (size_t)kp * stride;
      for (int s = 0; s < sb_count; s++) {
        if (row[s] == min_uv[s]) {
          help_uv[kp] = 1;
          break;
        }
      }
    }
    uint8_t bottom_y[TOTAL_STRENGTHS] = { 0 };
    uint8_t bottom_uv[TOTAL_STRENGTHS] = { 0 };
    mark_bottom_half(dual_cols.sum_y, n0, bottom_y);
    mark_bottom_half(dual_cols.sum_uv, n1, bottom_uv);
    for (int jp = 0; jp < n0; jp++) {
      dual_cols.skip_y[jp] = bottom_y[jp] && !help_y[jp];
    }
    for (int kp = 0; kp < n1; kp++) {
      dual_cols.skip_uv[kp] = bottom_uv[kp] && !help_uv[kp];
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
                                       &dual_cols, i == 0 ? NULL : best_sb);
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

  /* Search for different number of signalling bits. */
  int *sim_gi = avm_malloc((sb_count > 0 ? sb_count : 1) * sizeof(*sim_gi));
  int *win_gi = avm_malloc((sb_count > 0 ? sb_count : 1) * sizeof(*win_gi));
  int replay_ok = 0;
  int best_nb_strength = 0;
  uint64_t best_rd = UINT64_MAX;
  CdefInfo *const cdef_info = &cm->cdef_info;
  int best_cdef_on = 0;
  for (int nb_strengths = 1; nb_strengths <= 8; nb_strengths++) {
    int best_lev0[CDEF_MAX_STRENGTHS];
    int best_lev1[CDEF_MAX_STRENGTHS] = { 0 };
    uint64_t tot_mse;
    if (num_planes > 1) {
      tot_mse = joint_strength_search_dual(
          best_lev0, best_lev1, nb_strengths, &dual_cols, greedy_lev0,
          greedy_lev1, greedy_cost);
    } else {
      tot_mse = joint_strength_search(best_lev0, nb_strengths, mse[0], sb_count,
                                      pick_method, greedy_lev0, greedy_cost);
    }

    int luma_strength_less_4_count = 0;
    int chroma_strength_less_4_count = 0;
    for (int level = 0; level < nb_strengths; ++level) {
      if (best_lev0[level] < 4) {
        luma_strength_less_4_count++;
      }
      if (num_planes > 1 && best_lev1[level] < 4) {
        chroma_strength_less_4_count++;
      }
    }
    int luma_bits = luma_strength_less_4_count * 2;
    luma_bits +=
        (nb_strengths - luma_strength_less_4_count) * CDEF_STRENGTH_BITS;
    // Bits to indicate if each strength is less than 4
    luma_bits += nb_strengths;

    int chroma_bits = 0;
    if (num_planes > 1) {
      chroma_bits += chroma_strength_less_4_count * 2;
      chroma_bits +=
          (nb_strengths - chroma_strength_less_4_count) * CDEF_STRENGTH_BITS;
      // Bits to indicate if each strength is less than 4
      chroma_bits += nb_strengths;
    }

    /* check if cdef is on for the current frame, and assign total bits
     * accordingly. */
    const int cdef_on_bits = luma_bits + chroma_bits + 1 + 2 + 3;

    const int cdef_off_bit = 1;
    const int is_cdef_on = (nb_strengths != 1 || best_lev0[0] || best_lev1[0]);
    const int total_bits = is_cdef_on ? cdef_on_bits : cdef_off_bit;
    int rate_cost = av2_cost_literal(total_bits);
    if (is_cdef_on) {
      tot_mse = 0;
      int strength_index0_cost_from_cdf[CDEF_STRENGTH_INDEX0_CTX][2];
      int cost_from_cdf[CDEF_STRENGTHS_NUM];
      if (nb_strengths >= 2) {
        for (int ctx = 0; ctx < CDEF_STRENGTH_INDEX0_CTX; ++ctx) {
          av2_cost_tokens_from_cdf(strength_index0_cost_from_cdf[ctx],
                                   cdef_strength_index0_cdf[ctx], 2, NULL);
        }
        if (nb_strengths > 2) {
          av2_cost_tokens_from_cdf(cost_from_cdf, cdef_cdf[nb_strengths - 3],
                                   CDEF_STRENGTHS_NUM, NULL);
        }
      }
      for (int count_idx = 0; count_idx < sb_count; count_idx++) {
        uint64_t best_mse = UINT64_MAX;
        uint64_t best_rdo = UINT64_MAX;
        int best_sb_rate_cost = 0;
        int best_gi = 0;
        const int strength_index0_ctx =
            get_cdef_context(cm, sb_index[count_idx]);
        for (int gi = 0; gi < nb_strengths; gi++) {
          uint64_t curr = mse[0][count_idx][best_lev0[gi]];
          if (num_planes > 1) curr += mse[1][count_idx][best_lev1[gi]];
          int sb_rate_cost = 0;
          if (nb_strengths >= 2) {
            if (gi == 0) {
              sb_rate_cost =
                  strength_index0_cost_from_cdf[strength_index0_ctx][1];
            } else if (gi == 1 && nb_strengths == 2) {
              sb_rate_cost =
                  strength_index0_cost_from_cdf[strength_index0_ctx][0];
            } else {
              sb_rate_cost =
                  strength_index0_cost_from_cdf[strength_index0_ctx][0] +
                  cost_from_cdf[gi - 1];
            }
          }

          const uint64_t curr_rdo = RDCOST(rdmult, sb_rate_cost, curr * 16);
          if (curr_rdo < best_rdo) {
            best_gi = gi;
            best_sb_rate_cost = sb_rate_cost;
            best_mse = curr;
            best_rdo = curr_rdo;
          }
        }
        rate_cost += best_sb_rate_cost;
        tot_mse += best_mse;
        if (nb_strengths == 2) sim_gi[count_idx] = best_gi;
        if (nb_strengths >= 2) {
          update_cdf(cdef_strength_index0_cdf[strength_index0_ctx],
                     best_gi == 0, 2);
          if (nb_strengths > 2 && best_gi >= 1) {
            update_cdf(cdef_cdf[nb_strengths - 3], best_gi - 1,
                       nb_strengths - 1);
          }
          if (count_idx + 1 < sb_count) {
            av2_cost_tokens_from_cdf(
                strength_index0_cost_from_cdf[strength_index0_ctx],
                cdef_strength_index0_cdf[strength_index0_ctx], 2, NULL);
            if (nb_strengths > 2 && best_gi >= 1) {
              av2_cost_tokens_from_cdf(cost_from_cdf,
                                       cdef_cdf[nb_strengths - 3],
                                       CDEF_STRENGTHS_NUM, NULL);
            }
          }
        }

        mi_params->mi_grid_base[sb_index[count_idx]]->cdef_strength = best_gi;
        BLOCK_SIZE bsize_y =
            mi_params->mi_grid_base[sb_index[count_idx]]->sb_type[PLANE_TYPE_Y];
        const int bh = mi_size_high[bsize_y];
        const int bw = mi_size_wide[bsize_y];
        int mi_row = sb_index[count_idx] / mi_params->mi_stride;
        int mi_col = sb_index[count_idx] % mi_params->mi_stride;
        if (bsize_y == BLOCK_256X256 || bsize_y == BLOCK_256X128 ||
            bsize_y == BLOCK_128X256 || bsize_y == BLOCK_128X128 ||
            bsize_y == BLOCK_128X64 || bsize_y == BLOCK_64X128) {
          const int x_inside_boundary = AVMMIN(bw, mi_params->mi_cols - mi_col);
          const int y_inside_boundary = AVMMIN(bh, mi_params->mi_rows - mi_row);
          int idx = mi_params->mi_stride;
          for (int y = 0; y < y_inside_boundary; ++y) {
            for (int x = 0; x < x_inside_boundary; ++x) {
              mi_params->mi_grid_base[sb_index[count_idx] + y * idx + x]
                  ->cdef_strength = best_gi;
            }
          }
        }
      }
    }
    const uint64_t dist = tot_mse * 16;
    const uint64_t rd = RDCOST(rdmult, rate_cost, dist);
    if (rd < best_rd) {
      best_cdef_on = is_cdef_on;
      best_rd = rd;
      best_nb_strength = nb_strengths;
      // The count-2 simulation starts from the same CDF seed and raster-order
      // contexts as this final minimisation (count 1 updates no CDF), so its
      // per-block winners can be replayed.
      replay_ok = (nb_strengths == 2);
      if (replay_ok) memcpy(win_gi, sim_gi, sb_count * sizeof(*win_gi));
      memcpy(cdef_info->cdef_strengths, best_lev0,
             nb_strengths * sizeof(best_lev0[0]));
      if (num_planes > 1) {
        memcpy(cdef_info->cdef_uv_strengths, best_lev1,
               nb_strengths * sizeof(best_lev1[0]));
      }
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
  int strength_index0_cost_from_cdf[CDEF_STRENGTH_INDEX0_CTX][2];
  int cost_from_cdf[CDEF_STRENGTHS_NUM];
  if (best_nb_strength >= 2 && !replay_ok) {
    for (int ctx = 0; ctx < CDEF_STRENGTH_INDEX0_CTX; ++ctx) {
      av2_cost_tokens_from_cdf(strength_index0_cost_from_cdf[ctx],
                               cdef_strength_index0_cdf[ctx], 2, NULL);
    }
    if (best_nb_strength > 2) {
      av2_cost_tokens_from_cdf(cost_from_cdf,
                               cdef_cdf[best_nb_strength - 3],
                               CDEF_STRENGTHS_NUM, NULL);
    }
  }
  for (int i = 0; i < sb_count; i++) {
    uint64_t best_mse = UINT64_MAX;
    int best_gi = 0;
    const int strength_index0_ctx = get_cdef_context(cm, sb_index[i]);
    if (best_nb_strength >= 2) {
      if (replay_ok) {
        best_gi = win_gi[i];
      } else {
        for (int gi = 0; gi < best_nb_strength; gi++) {
          uint64_t curr = mse[0][i][cdef_info->cdef_strengths[gi]];
          if (num_planes > 1)
            curr += mse[1][i][cdef_info->cdef_uv_strengths[gi]];
          int sb_rate_cost = 0;
          if (gi == 0) {
            sb_rate_cost =
                strength_index0_cost_from_cdf[strength_index0_ctx][1];
          } else if (gi == 1 && best_nb_strength == 2) {
            sb_rate_cost =
                strength_index0_cost_from_cdf[strength_index0_ctx][0];
          } else {
            sb_rate_cost =
                strength_index0_cost_from_cdf[strength_index0_ctx][0] +
                cost_from_cdf[gi - 1];
          }

          curr = RDCOST(rdmult, sb_rate_cost, curr * 16);
          if (curr < best_mse) {
            best_gi = gi;
            best_mse = curr;
          }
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
      }
      if (!replay_ok && i + 1 < sb_count) {
        av2_cost_tokens_from_cdf(
            strength_index0_cost_from_cdf[strength_index0_ctx],
            cdef_strength_index0_cdf[strength_index0_ctx], 2, NULL);
        if (best_nb_strength > 2 && best_gi >= 1) {
          av2_cost_tokens_from_cdf(cost_from_cdf,
                                   cdef_cdf[best_nb_strength - 3],
                                   CDEF_STRENGTHS_NUM, NULL);
        }
      }
    }

    mi_params->mi_grid_base[sb_index[i]]->cdef_strength = best_gi;
    BLOCK_SIZE bsize_y =
        mi_params->mi_grid_base[sb_index[i]]->sb_type[PLANE_TYPE_Y];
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
  avm_free(mse[0]);
  avm_free(mse[1]);
  avm_free(sim_gi);
  avm_free(win_gi);
  avm_free(sb_index);
}
