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
#include <stdlib.h>

#include "av2/common/pred_common.h"

#include "avm_ports/bitops.h"
#include "av2/encoder/block.h"
#include "av2/common/cost.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/intra_mode_search.h"
#include "av2/encoder/intra_mode_search_utils.h"
#include "av2/encoder/palette.h"
#include "av2/encoder/random.h"
#include "av2/encoder/rdopt_utils.h"
#include "av2/encoder/tx_search.h"

#define AV2_K_MEANS_DIM 1
#include "av2/encoder/k_means_template.h"
#undef AV2_K_MEANS_DIM
#define AV2_K_MEANS_DIM 2
#include "av2/encoder/k_means_template.h"
#undef AV2_K_MEANS_DIM

int av2_remove_duplicates(int *centroids, int num_centroids) {
  if (num_centroids <= 1) return 1;
  // Center refinement normally leaves the palette in ascending order; compact
  // those lists in one pass without touching the insertion sort.
  int sorted = 1;
  for (int i = 1; i < num_centroids; ++i) {
    if (centroids[i] < centroids[i - 1]) {
      sorted = 0;
      break;
    }
  }
  if (!sorted) {
    // Sort the palette-sized list in place in ascending order.
    for (int i = 1; i < num_centroids; ++i) {
      const int value = centroids[i];
      int j = i;
      while (j > 0 && centroids[j - 1] > value) {
        centroids[j] = centroids[j - 1];
        --j;
      }
      centroids[j] = value;
    }
  }
  // Remove duplicates.
  int num_unique = 1;
  for (int i = 1; i < num_centroids; ++i) {
    if (centroids[i] != centroids[num_unique - 1]) {  // found a new unique
      centroids[num_unique++] = centroids[i];
    }
  }
  return num_unique;
}

static int delta_encode_cost(const int *colors, int num, int bit_depth,
                             int min_val) {
  if (num <= 0) return 0;
  int bits_cost = bit_depth;
  if (num == 1) return bits_cost;
  bits_cost += 2;
  int max_delta = 0;
  int deltas[PALETTE_MAX_SIZE];
  const int min_bits = bit_depth - 3;
  for (int i = 1; i < num; ++i) {
    const int delta = colors[i] - colors[i - 1];
    deltas[i - 1] = delta;
    assert(delta >= min_val);
    if (delta > max_delta) max_delta = delta;
  }
  int bits_per_delta = AVMMAX(avm_ceil_log2(max_delta + 1 - min_val), min_bits);
  assert(bits_per_delta <= bit_depth);
  int range = (1 << bit_depth) - colors[0] - min_val;
  for (int i = 0; i < num - 1; ++i) {
    bits_cost += bits_per_delta;
    range -= deltas[i];
    bits_per_delta = AVMMIN(bits_per_delta, avm_ceil_log2(range));
  }
  return bits_cost;
}

int av2_index_color_cache(const uint16_t *color_cache, int n_cache,
                          const uint16_t *colors, int n_colors,
                          uint8_t *cache_color_found, int *out_cache_colors) {
  if (n_cache <= 0) {
    for (int i = 0; i < n_colors; ++i) out_cache_colors[i] = colors[i];
    return n_colors;
  }
  memset(cache_color_found, 0, n_cache * sizeof(*cache_color_found));
#ifndef NDEBUG
  int n_in_cache = 0;
#endif  // NDEBUG
  int in_cache_flags[PALETTE_MAX_SIZE];
  memset(in_cache_flags, 0, sizeof(in_cache_flags));
  for (int i = 0; i < n_cache; ++i) {
    for (int j = 0; j < n_colors; ++j) {
      if (colors[j] == color_cache[i]) {
        if (!in_cache_flags[j]) {
          in_cache_flags[j] = 1;
          cache_color_found[i] = 1;
#ifndef NDEBUG
          ++n_in_cache;
#endif  // NDEBUG
        }
        break;
      }
    }
  }
  int j = 0;
  for (int i = 0; i < n_colors; ++i)
    if (!in_cache_flags[i]) out_cache_colors[j++] = colors[i];
  assert(j == n_colors - n_in_cache);
  return j;
}

int av2_palette_color_cost_y(const PALETTE_MODE_INFO *const pmi,
                             const uint16_t *color_cache, int n_cache,
                             int bit_depth) {
  const int n = pmi->palette_size[0];
  int out_cache_colors[PALETTE_MAX_SIZE];
  uint8_t cache_color_found[2 * PALETTE_MAX_SIZE];
  const int n_out_cache =
      av2_index_color_cache(color_cache, n_cache, pmi->palette_colors, n,
                            cache_color_found, out_cache_colors);
  const int total_bits =
      n_cache + delta_encode_cost(out_cache_colors, n_out_cache, bit_depth, 1);
  return av2_cost_literal(total_bits);
}

static int delta_encode_cost_span_screen(const int *colors, int num,
                                         int bit_depth, int min_val) {
  if (num <= 0) return 0;
  int bits_cost = bit_depth;
  if (num == 1) return bits_cost;
  bits_cost += 2;
  const int n_deltas = num - 1;
  const int span = colors[num - 1] - colors[0];
  const int max_delta = (span + n_deltas - 1) / n_deltas;
  int bits_per_delta =
      AVMMAX(avm_ceil_log2(max_delta + 1 - min_val), bit_depth - 3);
  if (bits_per_delta > bit_depth) bits_per_delta = bit_depth;
  int range = (1 << bit_depth) - colors[0] - min_val;
  int remaining = span;
  const int base_delta = span / n_deltas;
  for (int i = 0; i < n_deltas; ++i) {
    bits_cost += bits_per_delta;
    int delta;
    if (i == n_deltas - 1) {
      delta = remaining;
    } else {
      delta = base_delta;
      remaining -= delta;
    }
    range -= delta;
    if (range > 0) {
      bits_per_delta = AVMMIN(bits_per_delta, avm_ceil_log2(range));
    }
  }
  return bits_cost;
}

static int palette_color_cost_y_screen(const PALETTE_MODE_INFO *const pmi,
                                       const uint16_t *color_cache, int n_cache,
                                       int bit_depth) {
  const int n = pmi->palette_size[0];
  int out_cache_colors[PALETTE_MAX_SIZE];
  uint8_t cache_color_found[2 * PALETTE_MAX_SIZE];
  const int n_out_cache =
      av2_index_color_cache(color_cache, n_cache, pmi->palette_colors, n,
                            cache_color_found, out_cache_colors);
  const int total_bits =
      n_cache +
      delta_encode_cost_span_screen(out_cache_colors, n_out_cache, bit_depth,
                                    1);
  return av2_cost_literal(total_bits);
}

// Bias toward using colors in the cache.
// TODO(huisu): Try other schemes to improve compression.
#define PALETTE_CACHE_BIAS_THRESH 4
static AVM_INLINE void optimize_palette_colors(uint16_t *color_cache,
                                               int n_cache, int n_colors,
                                               int stride, int *centroids,
                                               int bit_depth) {
  if (n_cache <= 0) return;
  const int min_threshold = (PALETTE_CACHE_BIAS_THRESH) << (bit_depth - 8);
  int sorted = 1;
  for (int j = 1; j < n_cache; ++j) {
    if (color_cache[j] <= color_cache[j - 1]) {
      sorted = 0;
      break;
    }
  }
  if (sorted) {
    for (int i = stride; i < n_colors * stride; i += stride) {
      if (centroids[i] < centroids[i - stride]) {
        sorted = 0;
        break;
      }
    }
  }
  if (sorted) {
    int idx = 0;
    for (int i = 0; i < n_colors * stride; i += stride) {
      const int centroid = centroids[i];
      while (idx + 1 < n_cache) {
        const int cur_diff = abs(centroid - (int)color_cache[idx]);
        const int next_diff = abs(centroid - (int)color_cache[idx + 1]);
        if (next_diff >= cur_diff) break;
        ++idx;
      }
      const int min_diff = abs(centroid - (int)color_cache[idx]);
      if (min_diff <= min_threshold) centroids[i] = color_cache[idx];
    }
    return;
  }
  for (int i = 0; i < n_colors * stride; i += stride) {
    int min_diff = abs(centroids[i] - (int)color_cache[0]);
    int idx = 0;
    for (int j = 1; j < n_cache && min_diff > 0; ++j) {
      const int this_diff = abs(centroids[i] - color_cache[j]);
      if (this_diff < min_diff) {
        min_diff = this_diff;
        idx = j;
      }
    }
    if (min_diff <= min_threshold) centroids[i] = color_cache[idx];
  }
}

// Cache of palette trials already evaluated for the current palette search.
// Top-color and k-means searches frequently converge to the same deduplicated
// palette; a repeated trial cannot improve the monotonically decreasing
// best_rd, so its full RD pass can be skipped. Entries are only marked
// complete once the RD cost has been computed.
#define PALETTE_RD_CACHE_SIZE 64
typedef struct PaletteRdCacheEntry {
  int colors[PALETTE_MAX_SIZE];
  int64_t rd;
  int complete;
} PaletteRdCacheEntry;

typedef struct PaletteRdCache {
  PaletteRdCacheEntry entries[PALETTE_RD_CACHE_SIZE];
  // Bit i is set when entries[i] has num_colors == index.
  uint64_t by_num_colors[PALETTE_MAX_SIZE + 1];
  int count;
} PaletteRdCache;

static AVM_INLINE int palette_rd_cache_find(const PaletteRdCache *cache,
                                            int num_colors,
                                            const int *centroids) {
  uint64_t mask = cache->by_num_colors[num_colors];
  while (mask) {
    const int i = __builtin_ctzll(mask);
    mask &= mask - 1;
    const PaletteRdCacheEntry *entry = &cache->entries[i];
    if (memcmp(entry->colors, centroids,
               num_colors * sizeof(entry->colors[0])) == 0) {
      return i;
    }
  }
  return -1;
}

static AVM_INLINE void palette_rd_cache_add(PaletteRdCache *cache,
                                            int num_colors,
                                            const int *centroids) {
  if (cache->count >= PALETTE_RD_CACHE_SIZE) return;
  const int i = cache->count++;
  PaletteRdCacheEntry *entry = &cache->entries[i];
  cache->by_num_colors[num_colors] |= (uint64_t)1 << i;
  memcpy(entry->colors, centroids, num_colors * sizeof(entry->colors[0]));
  entry->rd = INT64_MAX;
  entry->complete = 0;
}

// Occupied luma levels for one palette search block. Pixel level IDs are
// provisional (assigned in first-occurrence order during the histogram scan)
// and sorted_to_provisional maps ascending level order back to those IDs.
typedef struct PaletteColorMapState {
  uint8_t level_to_centroid[256];
  int valid;
} PaletteColorMapState;

typedef struct PaletteRunState {
  int best_runs;
  int64_t best_error;
  int valid;
} PaletteRunState;

typedef struct PaletteLevelData {
  const int *levels;
  const int *weights;
  const int *provisional_levels;
  const int *provisional_weights;
  const uint8_t *pixel_level_ids;
  const uint8_t *sorted_to_provisional;
  const uint16_t *level_positions;
  const uint16_t *level_offsets;
  PaletteColorMapState *map_state;
  PaletteRunState *run_state;
  int num_levels;
} PaletteLevelData;

/*!\brief Calculate the luma palette cost from a given color palette
 *
 * \ingroup palette_mode_search
 * \callergraph
 * Given the base colors as specified in centroids[], calculate the RD cost
 * of palette mode.
 */
static AVM_INLINE void palette_rd_y(
    const AV2_COMP *const cpi, MACROBLOCK *x, MB_MODE_INFO *mbmi,
    BLOCK_SIZE bsize, int dc_mode_cost, const int *data, int *centroids, int n,
    uint16_t *color_cache, int n_cache, MB_MODE_INFO *best_mbmi,
    uint8_t *best_palette_color_map, int64_t *best_rd, int64_t *best_model_rd,
    int *rate, int *rate_tokenonly, int64_t *distortion, int *skippable,
    int *beat_best_rd, PICK_MODE_CONTEXT *ctx, uint8_t *blk_skip,
    TX_TYPE *tx_type_map, int *beat_best_palette_rd,
    const PaletteLevelData *level_data, PaletteRdCache *cache) {
  int bypass_cache_snap = 0;
  if (n == 2 && level_data->levels != NULL && level_data->weights != NULL) {
    const int bit_depth = cpi->common.seq_params.bit_depth;
    const int lo = AVMMIN(centroids[0], centroids[1]);
    const int hi = AVMMAX(centroids[0], centroids[1]);
    if (hi - lo >= (1 << (bit_depth - 1))) {
      int64_t count_lo = 0;
      int64_t count_hi = 0;
      const int mid_sum = lo + hi;
      for (int li = 0; li < level_data->num_levels; ++li) {
        const int64_t weight = level_data->weights[li];
        if (2 * level_data->levels[li] <= mid_sum) {
          count_lo += weight;
        } else {
          count_hi += weight;
        }
      }
      const int64_t least = AVMMIN(count_lo, count_hi);
      const int64_t total = count_lo + count_hi;
      if (total > 0 && least * 20 < total) bypass_cache_snap = 1;
    }
  }
  if (!bypass_cache_snap) {
    optimize_palette_colors(color_cache, n_cache, n, 1, centroids,
                            cpi->common.seq_params.bit_depth);
  }
  const int num_unique_colors = av2_remove_duplicates(centroids, n);
  if (num_unique_colors < PALETTE_MIN_SIZE) {
    // Too few unique colors to create a palette. And DC_PRED will work
    // well for that case anyway. So skip.
    return;
  }
  // Skip repeats only when an earlier complete RD cannot beat the current
  // bound. Otherwise evaluate normally. Duplicates are not added twice.
  int cache_idx = palette_rd_cache_find(cache, num_unique_colors, centroids);
  if (cache_idx >= 0 && cache->entries[cache_idx].complete &&
      cache->entries[cache_idx].rd >= *best_rd &&
      cpi->sf.winner_mode_sf.multi_winner_mode_type == MULTI_WINNER_MODE_OFF) {
    return;
  }
  if (cache_idx < 0) {
    palette_rd_cache_add(cache, num_unique_colors, centroids);
    cache_idx = cache->count - 1;
  }
  PALETTE_MODE_INFO *const pmi = &mbmi->palette_mode_info;
  for (int i = 0; i < num_unique_colors; ++i) {
    pmi->palette_colors[i] =
        clip_pixel_highbd((int)centroids[i], cpi->common.seq_params.bit_depth);
  }
  pmi->palette_size[0] = num_unique_colors;
  // Reject by the header rate lower bound before building the color map or
  // running the model-RD pass. Skipping is only safe when the model history
  // cannot change and winner-mode stats are disabled.
  if (cpi->sf.winner_mode_sf.multi_winner_mode_type == MULTI_WINNER_MODE_OFF) {
    const int mode_header_lb =
        dc_mode_cost + x->mode_costs.palette_y_mode_cost[1] +
        x->mode_costs.palette_y_size_cost[num_unique_colors -
                                          PALETTE_MIN_SIZE];
    const int screen_lb =
        mode_header_lb +
        palette_color_cost_y_screen(pmi, color_cache, n_cache,
                                    cpi->common.seq_params.bit_depth);
    const int64_t screen_rd = RDCOST(x->rdmult, screen_lb, 0);
    if (screen_rd >= *best_rd && screen_rd >= *best_model_rd) {
      const int header_lb =
          mode_header_lb + av2_palette_color_cost_y(pmi, color_cache, n_cache,
                                                    cpi->common.seq_params
                                                        .bit_depth);
      const int64_t header_rd = RDCOST(x->rdmult, header_lb, 0);
      if (header_rd >= *best_rd && header_rd >= *best_model_rd) {
        return;
      }
    }
  }
  MACROBLOCKD *const xd = &x->e_mbd;
  uint8_t *const color_map = xd->plane[0].color_index_map;
  int block_width, block_height, rows, cols;
  av2_get_block_dimensions(bsize, 0, xd, &block_width, &block_height, &rows,
                           &cols);
  int64_t quant_error = 0;
  int candidate_runs = 0;
  if (level_data->pixel_level_ids != NULL) {
    // Assign each distinct level to its nearest sorted centroid once, then
    // expand pixel assignments through a byte lookup. Both the levels (built
    // by an ascending histogram scan) and the deduplicated centroids are in
    // ascending order, so the nearest centroid moves monotonically and can be
    // found with a single midpoint sweep. Advancing only on a strict majority
    // keeps the lower centroid index on equal distance, matching
    // av2_calc_indices()'s strict '<' comparison. The lookup is stored under
    // the provisional level ID carried by the pixels, remapping sorted levels
    // through the permutation built with the histogram.
    uint8_t level_to_centroid[256];
    int centroid_idx = 0;
    for (int li = 0; li < level_data->num_levels; ++li) {
      const int value = level_data->levels[li];
      while (centroid_idx + 1 < num_unique_colors &&
             2 * value >
                 centroids[centroid_idx] + centroids[centroid_idx + 1]) {
        ++centroid_idx;
      }
      const int provisional_id =
          level_data->sorted_to_provisional != NULL
              ? level_data->sorted_to_provisional[li]
              : li;
      level_to_centroid[provisional_id] = (uint8_t)centroid_idx;
      if (level_data->run_state != NULL && level_data->weights != NULL) {
        const int64_t diff = value - centroids[centroid_idx];
        quant_error += (int64_t)level_data->weights[li] * diff * diff;
      }
    }
    PaletteColorMapState *const map_state = level_data->map_state;
    if (map_state != NULL && map_state->valid &&
        level_data->level_positions != NULL) {
      // Patch only levels whose centroid assignment changed relative to the
      // map already in color_map, then regenerate the right padding.
      int changed = 0;
      for (int id = 0; id < level_data->num_levels; ++id) {
        if (level_to_centroid[id] == map_state->level_to_centroid[id]) continue;
        changed = 1;
        const int start = level_data->level_offsets[id];
        const int end = level_data->level_offsets[id + 1];
        for (int k = start; k < end; ++k) {
          color_map[level_data->level_positions[k]] = level_to_centroid[id];
        }
        map_state->level_to_centroid[id] = level_to_centroid[id];
      }
      if (changed && block_width > cols) {
        for (int r = 0; r < rows; ++r) {
          uint8_t *const row = color_map + r * block_width;
          memset(row + cols, row[cols - 1], block_width - cols);
        }
      }
    } else {
      // Scatter labels directly at the final block pitch and fill the right
      // padding as each row is completed, avoiding a backward in-place move.
      for (int r = 0; r < rows; ++r) {
        const uint8_t *const ids = level_data->pixel_level_ids + r * cols;
        uint8_t *const dst = color_map + r * block_width;
        for (int c = 0; c < cols; ++c) dst[c] = level_to_centroid[ids[c]];
        if (block_width > cols) {
          memset(dst + cols, dst[cols - 1], block_width - cols);
        }
      }
      if (map_state != NULL) {
        memcpy(map_state->level_to_centroid, level_to_centroid,
               level_data->num_levels * sizeof(level_to_centroid[0]));
        map_state->valid = 1;
      }
    }
  } else {
    for (int r = 0; r < rows; ++r) {
      const int *const src_row = data + r * cols;
      uint8_t *const dst = color_map + r * block_width;
      for (int c = 0; c < cols; ++c) {
        const int value = src_row[c];
        int min_dist = value - centroids[0];
        min_dist *= min_dist;
        uint8_t idx = 0;
        for (int j = 1; j < num_unique_colors; ++j) {
          const int this_dist = value - centroids[j];
          if (this_dist * this_dist < min_dist) {
            min_dist = this_dist * this_dist;
            idx = (uint8_t)j;
          }
        }
        dst[c] = idx;
      }
      if (block_width > cols) {
        memset(dst + cols, dst[cols - 1], block_width - cols);
      }
    }
  }
  // Copy the last valid row to the extra rows.
  for (int r = rows; r < block_height; ++r) {
    memcpy(color_map + r * block_width,
           color_map + (rows - 1) * block_width, block_width);
  }
  if (level_data->run_state != NULL && level_data->pixel_level_ids != NULL) {
    for (int i = 0; i < 4; ++i) {
      const int r = (i * rows) / 4;
      const uint8_t *const row = color_map + r * block_width;
      for (int c = 1; c < cols; ++c) {
        if (row[c] != row[c - 1]) ++candidate_runs;
      }
    }
    const PaletteRunState *const rs = level_data->run_state;
    if (rs->valid && rs->best_runs > 0 &&
        candidate_runs >= 2 * rs->best_runs && rs->best_error > 0 &&
        quant_error * 50 > rs->best_error * 49) {
      return;
    }
  }

  const int palette_mode_cost =
      intra_mode_info_cost_y(cpi, x, mbmi, bsize, dc_mode_cost);
  mbmi->angle_delta[PLANE_TYPE_Y] = 0;

  mbmi->use_dpcm_y = 0;
  mbmi->dpcm_mode_y = 0;
  if (model_intra_yrd_and_prune(cpi, x, bsize, palette_mode_cost,
                                best_model_rd)) {
    return;
  }

  RD_STATS tokenonly_rd_stats;
  av2_pick_uniform_tx_size_type_yrd(cpi, x, &tokenonly_rd_stats, bsize,
                                    *best_rd);
  if (tokenonly_rd_stats.rate == INT_MAX) return;
  int this_rate = tokenonly_rd_stats.rate + palette_mode_cost;
  int64_t this_rd = RDCOST(x->rdmult, this_rate, tokenonly_rd_stats.dist);
  cache->entries[cache_idx].rd = this_rd;
  cache->entries[cache_idx].complete = 1;
  if (!xd->lossless[mbmi->segment_id] &&
      block_signals_txsize(mbmi->sb_type[PLANE_TYPE_Y])) {
    tokenonly_rd_stats.rate -= tx_size_cost(x, bsize, mbmi->tx_size);
  }
  // Collect mode stats for multiwinner mode processing
  const int txfm_search_done = 1;
  const MV_REFERENCE_FRAME refs[2] = { -1, -1 };
  store_winner_mode_stats(
      &cpi->common, x, mbmi, NULL, NULL, NULL, refs, DC_PRED, color_map, bsize,
      this_rd, cpi->sf.winner_mode_sf.multi_winner_mode_type, txfm_search_done);
  if (this_rd < *best_rd) {
    if (level_data->run_state != NULL) {
      level_data->run_state->best_runs = candidate_runs;
      level_data->run_state->best_error = quant_error;
      level_data->run_state->valid = 1;
    }
    *best_rd = this_rd;
    // Setting beat_best_rd flag because current mode rd is better than best_rd.
    // This flag need to be updated only for palette evaluation in key frames
    if (beat_best_rd) *beat_best_rd = 1;
    memcpy(best_palette_color_map, color_map,
           block_width * block_height * sizeof(color_map[0]));
    *best_mbmi = *mbmi;
    memcpy(
        blk_skip, x->txfm_search_info.blk_skip[AVM_PLANE_Y],
        sizeof(*x->txfm_search_info.blk_skip[AVM_PLANE_Y]) * ctx->num_4x4_blk);
    av2_copy_array(tx_type_map, xd->tx_type_map, ctx->num_4x4_blk);
    if (rate) *rate = this_rate;
    if (rate_tokenonly) *rate_tokenonly = tokenonly_rd_stats.rate;
    if (distortion) *distortion = tokenonly_rd_stats.dist;
    if (skippable) *skippable = tokenonly_rd_stats.skip_txfm;
    if (beat_best_palette_rd) *beat_best_palette_rd = 1;
  }
}

static AVM_INLINE int is_iter_over(int curr_idx, int end_idx, int step_size) {
  assert(step_size != 0);
  return (step_size > 0) ? curr_idx >= end_idx : curr_idx <= end_idx;
}

// Performs count-based palette search with number of colors in interval
// [start_n, end_n) with step size step_size. If step_size < 0, then end_n can
// be less than start_n. Saves the last numbers searched in last_n_searched and
// returns the best number of colors found.
static AVM_INLINE int perform_top_color_palette_search(
    const AV2_COMP *const cpi, MACROBLOCK *x, MB_MODE_INFO *mbmi,
    BLOCK_SIZE bsize, int dc_mode_cost, const int *data, int *top_colors,
    int start_n, int end_n, int step_size, int *last_n_searched,
    uint16_t *color_cache, int n_cache, MB_MODE_INFO *best_mbmi,
    uint8_t *best_palette_color_map, int64_t *best_rd, int64_t *best_model_rd,
    int *rate, int *rate_tokenonly, int64_t *distortion, int *skippable,
    int *beat_best_rd, PICK_MODE_CONTEXT *ctx, uint8_t *best_blk_skip,
    TX_TYPE *tx_type_map, const PaletteLevelData *level_data,
    PaletteRdCache *cache) {
  int centroids[PALETTE_MAX_SIZE];
  int n = start_n;
  int top_color_winner = end_n;
  /* clang-format off */
  assert(IMPLIES(step_size < 0, start_n > end_n));
  /* clang-format on */
  assert(IMPLIES(step_size > 0, start_n < end_n));
  while (!is_iter_over(n, end_n, step_size)) {
    int beat_best_palette_rd = 0;
    memcpy(centroids, top_colors, n * sizeof(top_colors[0]));
    palette_rd_y(cpi, x, mbmi, bsize, dc_mode_cost, data, centroids, n,
                 color_cache, n_cache, best_mbmi, best_palette_color_map,
                 best_rd, best_model_rd, rate, rate_tokenonly, distortion,
                 skippable, beat_best_rd, ctx, best_blk_skip, tx_type_map,
                 &beat_best_palette_rd, level_data, cache);
    *last_n_searched = n;
    if (beat_best_palette_rd) {
      top_color_winner = n;
    } else if (cpi->sf.intra_sf.prune_palette_search_level == 2) {
      // At search level 2, we return immediately if we don't see an improvement
      return top_color_winner;
    }
    n += step_size;
  }
  return top_color_winner;
}

// Performs k-means based palette search with number of colors in interval
// [start_n, end_n) with step size step_size. If step_size < 0, then end_n can
// be less than start_n. Saves the last numbers searched in last_n_searched and
// returns the best number of colors found.
static AVM_INLINE int perform_k_means_palette_search(
    const AV2_COMP *const cpi, MACROBLOCK *x, MB_MODE_INFO *mbmi,
    BLOCK_SIZE bsize, int dc_mode_cost, const int *data, int lb, int ub,
    int start_n, int end_n, int step_size, int *last_n_searched,
    uint16_t *color_cache, int n_cache, MB_MODE_INFO *best_mbmi,
    uint8_t *best_palette_color_map, int64_t *best_rd, int64_t *best_model_rd,
    int *rate, int *rate_tokenonly, int64_t *distortion, int *skippable,
    int *beat_best_rd, PICK_MODE_CONTEXT *ctx, uint8_t *best_blk_skip,
    TX_TYPE *tx_type_map, uint8_t *color_map, int data_points,
    const PaletteLevelData *level_data, PaletteRdCache *cache) {
  int centroids[PALETTE_MAX_SIZE];
  const int max_itr = 50;
  int n = start_n;
  int top_color_winner = end_n;
  /* clang-format off */
  assert(IMPLIES(step_size < 0, start_n > end_n));
  /* clang-format on */
  assert(IMPLIES(step_size > 0, start_n < end_n));
  const int num_levels = level_data->num_levels;
  while (!is_iter_over(n, end_n, step_size)) {
    int beat_best_palette_rd = 0;
    for (int i = 0; i < n; ++i) {
      centroids[i] = lb + (2 * i + 1) * (ub - lb) / n / 2;
    }
    if (num_levels < data_points) {
      const int *const kmeans_levels =
          level_data->pixel_level_ids != NULL &&
                  level_data->provisional_levels != NULL
              ? level_data->provisional_levels
              : level_data->levels;
      const int *const kmeans_weights =
          level_data->pixel_level_ids != NULL &&
                  level_data->provisional_weights != NULL
              ? level_data->provisional_weights
              : level_data->weights;
      av2_k_means_weighted(data, level_data->pixel_level_ids, centroids,
                           color_map, kmeans_levels, kmeans_weights, num_levels,
                           data_points, n, 1, max_itr);
    } else {
      av2_k_means(data, centroids, color_map, data_points, n, 1, max_itr);
    }
    palette_rd_y(cpi, x, mbmi, bsize, dc_mode_cost, data, centroids, n,
                 color_cache, n_cache, best_mbmi, best_palette_color_map,
                 best_rd, best_model_rd, rate, rate_tokenonly, distortion,
                 skippable, beat_best_rd, ctx, best_blk_skip, tx_type_map,
                 &beat_best_palette_rd, level_data, cache);
    *last_n_searched = n;
    if (beat_best_palette_rd) {
      top_color_winner = n;
    } else if (cpi->sf.intra_sf.prune_palette_search_level == 2) {
      // At search level 2, we return immediately if we don't see an improvement
      return top_color_winner;
    }
    n += step_size;
  }
  return top_color_winner;
}

// Sets the parameters to search the current number of colors +- 1
static AVM_INLINE void set_stage2_params(int *min_n, int *max_n, int *step_size,
                                         int winner, int end_n) {
  // Set min to winner - 1 unless we are already at the border, then we set it
  // to winner + 1
  *min_n = (winner == PALETTE_MIN_SIZE) ? (PALETTE_MIN_SIZE + 1)
                                        : AVMMAX(winner - 1, PALETTE_MIN_SIZE);
  // Set max to winner + 1 unless we are already at the border, then we set it
  // to winner - 1
  *max_n =
      (winner == end_n) ? (winner - 1) : AVMMIN(winner + 1, PALETTE_MAX_SIZE);

  // Set the step size to max_n - min_n so we only search those two values.
  // If max_n == min_n, then set step_size to 1 to avoid infinite loop later.
  *step_size = AVMMAX(1, *max_n - *min_n);
}

void av2_rd_pick_palette_intra_sby(
    const AV2_COMP *cpi, MACROBLOCK *x, BLOCK_SIZE bsize, int dc_mode_cost,
    MB_MODE_INFO *best_mbmi, uint8_t *best_palette_color_map, int64_t *best_rd,
    int64_t *best_model_rd, int *rate, int *rate_tokenonly, int64_t *distortion,
    int *skippable, int *beat_best_rd, PICK_MODE_CONTEXT *ctx,
    uint8_t *best_blk_skip, TX_TYPE *tx_type_map) {
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];

  mbmi->mrl_index = 0;
  mbmi->multi_line_mrl = 0;
  for (int i = 0; i < MAX_TX_PARTITIONS; ++i) {
    mbmi->is_wide_angle[0][i] = 0;
    mbmi->mapped_intra_mode[0][i] = DC_PRED;
  }

  mbmi->fsc_mode[xd->tree_type == CHROMA_PART] = 0;
  assert(!is_inter_block(mbmi, xd->tree_type));
  assert(av2_allow_palette(
      PLANE_TYPE_Y, cpi->common.features.allow_screen_content_tools, bsize));
  assert(PALETTE_MAX_SIZE == 8);
  assert(PALETTE_MIN_SIZE == 2);
  mbmi->angle_delta[PLANE_TYPE_Y] = 0;
  mbmi->use_dpcm_y = 0;
  mbmi->dpcm_mode_y = 0;
  const int src_stride = x->plane[0].src.stride;
  uint16_t *src = x->plane[0].src.buf;
  int block_width, block_height, rows, cols;
  av2_get_block_dimensions(bsize, 0, xd, &block_width, &block_height, &rows,
                           &cols);
  const SequenceHeader *const seq_params = &cpi->common.seq_params;
  const int bit_depth = seq_params->bit_depth;
  int unused;

  int count_buf[1 << 12];      // Maximum (1 << 12) color levels.
  int count_buf_8bit[1 << 8];  // Maximum (1 << 8) bins for hbd path.
  int colors = 0, colors_threshold = 0;
  uint8_t pixel_level_ids[64 * 64];
  uint8_t level_value_to_id[1 << 12];
  int provisional_levels[256];
  int provisional_weights[256];
  uint8_t sorted_to_provisional[256];
  int provisional_ids_valid = 1;
  {
    const int max_bin_val = 1 << 8;
    const int max_pix_val = 1 << bit_depth;
    memset(count_buf_8bit, 0, max_bin_val * sizeof(count_buf_8bit[0]));
    memset(count_buf, 0, max_pix_val * sizeof(count_buf[0]));
    int num_bins = 0;
    int num_vals = 0;
    for (int r = 0; r < rows; ++r) {
      const uint16_t *const src_row = src + r * src_stride;
      uint8_t *const ids_row = pixel_level_ids + r * cols;
      for (int c = 0; c < cols; ++c) {
        const int pix_val = src_row[c];
        /*
         * Down-convert the pixels to 8-bit domain before counting.
         * This provides consistency of behavior for palette search
         * between lbd and hbd encodes. These down-converted pixels
         * are only used for calculating the threshold (n).
         */
        const int this_val = pix_val >> (bit_depth - 8);
        assert(this_val < max_bin_val);
        if (this_val >= max_bin_val) continue;
        if (count_buf_8bit[this_val]++ == 0) ++num_bins;
        if (count_buf[pix_val]++ == 0) {
          if (num_vals < 256) {
            level_value_to_id[pix_val] = (uint8_t)num_vals;
            provisional_levels[num_vals] = pix_val;
          } else {
            provisional_ids_valid = 0;
          }
          ++num_vals;
        }
        if (provisional_ids_valid) {
          ids_row[c] = level_value_to_id[pix_val];
        }
      }
    }
    colors_threshold = num_bins;
    colors = num_vals;
  }

  uint8_t *color_map = xd->plane[0].color_index_map;
  if (colors_threshold > 1 && colors_threshold <= 64) {
    av2_pmc_ensure_palette_maps(ctx, xd);
    color_map = xd->plane[0].color_index_map;
    int *const data = x->palette_buffer->kmeans_data_buf;
    int centroids[PALETTE_MAX_SIZE];
    int lb, ub;

    mbmi->mode = DC_PRED;
    mbmi->joint_y_mode_delta_angle = DC_PRED;
    mbmi->y_mode_idx = DC_PRED;
    mbmi->use_intra_dip = 0;

    uint16_t color_cache[2 * PALETTE_MAX_SIZE];
    const int n_cache = av2_get_palette_cache(xd, 0, color_cache);
    PaletteRdCache cache;
    cache.count = 0;
    memset(cache.by_num_colors, 0, sizeof(cache.by_num_colors));

    // Find the dominant colors, stored in top_colors[], in a single pass over
    // the histogram. The old loop rescanned the full histogram once per color;
    // a bounded insertion-sorted list gives the same order (count descending,
    // color ascending on ties).
    int top_colors[PALETTE_MAX_SIZE] = { 0 };
    int top_counts[PALETTE_MAX_SIZE] = { 0 };
    const int num_top_max = AVMMIN(colors, PALETTE_MAX_SIZE);
    const int num_levels = 1 << bit_depth;
    // Sparse histogram of the luma levels, used by the weighted k-means path.
    // At most 64 eight-bit bins are present and each bin holds at most 16
    // levels at 12-bit, so there are at most 1024 distinct levels.
    int palette_levels[64 << 4];
    int palette_weights[64 << 4];
    int num_palette_levels = 0;
    int num_top = 0;
    for (int j = 0; j < num_levels; ++j) {
      const int count = count_buf[j];
      if (count <= 0) continue;
      assert(num_palette_levels < (int)(sizeof(palette_levels) /
                                        sizeof(palette_levels[0])));
      const int li = num_palette_levels;
      palette_levels[li] = j;
      palette_weights[li] = count;
      if (provisional_ids_valid) {
        const int provisional_id = level_value_to_id[j];
        provisional_weights[provisional_id] = count;
        sorted_to_provisional[li] = (uint8_t)provisional_id;
      }
      ++num_palette_levels;
      int pos = num_top;
      while (pos > 0 && top_counts[pos - 1] < count) --pos;
      if (pos >= num_top_max) continue;
      const int new_top = AVMMIN(num_top + 1, num_top_max);
      for (int k = new_top - 1; k > pos; --k) {
        top_colors[k] = top_colors[k - 1];
        top_counts[k] = top_counts[k - 1];
      }
      top_colors[pos] = j;
      top_counts[pos] = count;
      num_top = new_top;
    }
    assert(num_top == num_top_max);

    lb = palette_levels[0];
    ub = palette_levels[num_palette_levels - 1];
    const int n_pix = rows * cols;
    const uint8_t *pixel_ids =
        provisional_ids_valid ? pixel_level_ids : NULL;
    uint16_t level_positions[64 * 64];
    uint16_t level_offsets[257];
    PaletteColorMapState map_state;
    map_state.valid = 0;
    PaletteRunState run_state;
    run_state.valid = 0;
    if (pixel_ids != NULL) {
      int counts[256];
      memset(counts, 0, num_palette_levels * sizeof(counts[0]));
      for (int i = 0; i < n_pix; ++i) ++counts[pixel_ids[i]];
      level_offsets[0] = 0;
      for (int id = 0; id < num_palette_levels; ++id) {
        level_offsets[id + 1] = (uint16_t)(level_offsets[id] + counts[id]);
      }
      int cursor[256];
      for (int id = 0; id < num_palette_levels; ++id) {
        cursor[id] = level_offsets[id];
      }
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          const int id = pixel_level_ids[r * cols + c];
          level_positions[cursor[id]++] = (uint16_t)(r * block_width + c);
        }
      }
    }
    PaletteLevelData level_data;
    level_data.levels = palette_levels;
    level_data.weights = palette_weights;
    level_data.provisional_levels =
        provisional_ids_valid ? provisional_levels : NULL;
    level_data.provisional_weights =
        provisional_ids_valid ? provisional_weights : NULL;
    level_data.pixel_level_ids = pixel_ids;
    level_data.sorted_to_provisional =
        provisional_ids_valid ? sorted_to_provisional : NULL;
    level_data.level_positions = pixel_ids != NULL ? level_positions : NULL;
    level_data.level_offsets = pixel_ids != NULL ? level_offsets : NULL;
    level_data.map_state = pixel_ids != NULL ? &map_state : NULL;
    level_data.run_state = pixel_ids != NULL ? &run_state : NULL;
    level_data.num_levels = num_palette_levels;
    // Only the unweighted k-means path (every point distinct) and blocks with
    // more than 256 distinct levels consume the flattened int raster.
    if (num_palette_levels > 256 || num_palette_levels >= n_pix) {
      int *data_pt = data;
      const uint16_t *src_row = src;
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) data_pt[c] = src_row[c];
        src_row += src_stride;
        data_pt += cols;
      }
    }

    // TODO(huisu@google.com): Try to avoid duplicate computation in cases
    // where the dominant colors and the k-means results are similar.
    if ((cpi->sf.intra_sf.prune_palette_search_level == 1) &&
        (colors > PALETTE_MIN_SIZE)) {
      // Start index and step size below are chosen to evaluate unique
      // candidates in neighbor search, in case a winner candidate is found in
      // coarse search. Example,
      // 1) 8 colors (end_n = 8): 2,3,4,5,6,7,8. start_n is chosen as 2 and step
      // size is chosen as 3. Therefore, coarse search will evaluate 2, 5 and 8.
      // If winner is found at 5, then 4 and 6 are evaluated. Similarly, for 2
      // (3) and 8 (7).
      // 2) 7 colors (end_n = 7): 2,3,4,5,6,7. If start_n is chosen as 2 (same
      // as for 8 colors) then step size should also be 2, to cover all
      // candidates. Coarse search will evaluate 2, 4 and 6. If winner is either
      // 2 or 4, 3 will be evaluated. Instead, if start_n=3 and step_size=3,
      // coarse search will evaluate 3 and 6. For the winner, unique neighbors
      // (3: 2,4 or 6: 5,7) would be evaluated.

      // Start index for coarse palette search for dominant colors and k-means
      const uint8_t start_n_lookup_table[PALETTE_MAX_SIZE + 1] = { 0, 0, 0,
                                                                   3, 3, 2,
                                                                   3, 3, 2 };
      // Step size for coarse palette search for dominant colors and k-means
      const uint8_t step_size_lookup_table[PALETTE_MAX_SIZE + 1] = { 0, 0, 0,
                                                                     3, 3, 3,
                                                                     3, 3, 3 };

      // Choose the start index and step size for coarse search based on number
      // of colors
      const int max_n = AVMMIN(colors, PALETTE_MAX_SIZE);
      const int min_n = start_n_lookup_table[max_n];
      const int step_size = step_size_lookup_table[max_n];
      assert(min_n >= PALETTE_MIN_SIZE);

      // Perform top color coarse palette search to find the winner candidate
      const int top_color_winner = perform_top_color_palette_search(
          cpi, x, mbmi, bsize, dc_mode_cost, data, top_colors, min_n, max_n + 1,
          step_size, &unused, color_cache, n_cache, best_mbmi,
          best_palette_color_map, best_rd, best_model_rd, rate, rate_tokenonly,
          distortion, skippable, beat_best_rd, ctx, best_blk_skip,
          tx_type_map, &level_data, &cache);
      // Evaluate neighbors for the winner color (if winner is found) in the
      // above coarse search for dominant colors
      if (top_color_winner <= max_n) {
        int stage2_min_n, stage2_max_n, stage2_step_size;
        set_stage2_params(&stage2_min_n, &stage2_max_n, &stage2_step_size,
                          top_color_winner, max_n);
        // perform finer search for the winner candidate
        perform_top_color_palette_search(
            cpi, x, mbmi, bsize, dc_mode_cost, data, top_colors, stage2_min_n,
            stage2_max_n + 1, stage2_step_size, &unused, color_cache, n_cache,
            best_mbmi, best_palette_color_map, best_rd, best_model_rd, rate,
            rate_tokenonly, distortion, skippable, beat_best_rd, ctx,
            best_blk_skip, tx_type_map, &level_data, &cache);
      }
      // K-means clustering.
      // Perform k-means coarse palette search to find the winner candidate
      const int k_means_winner = perform_k_means_palette_search(
          cpi, x, mbmi, bsize, dc_mode_cost, data, lb, ub, min_n, max_n + 1,
          step_size, &unused, color_cache, n_cache, best_mbmi,
          best_palette_color_map, best_rd, best_model_rd, rate, rate_tokenonly,
          distortion, skippable, beat_best_rd, ctx, best_blk_skip, tx_type_map,
          color_map, rows * cols, &level_data, &cache);
      // Evaluate neighbors for the winner color (if winner is found) in the
      // above coarse search for k-means
      if (k_means_winner <= max_n) {
        int start_n_stage2, end_n_stage2, step_size_stage2;
        set_stage2_params(&start_n_stage2, &end_n_stage2, &step_size_stage2,
                          k_means_winner, max_n);
        // perform finer search for the winner candidate
        perform_k_means_palette_search(
            cpi, x, mbmi, bsize, dc_mode_cost, data, lb, ub, start_n_stage2,
            end_n_stage2 + 1, step_size_stage2, &unused, color_cache, n_cache,
            best_mbmi, best_palette_color_map, best_rd, best_model_rd, rate,
            rate_tokenonly, distortion, skippable, beat_best_rd, ctx,
            best_blk_skip, tx_type_map, color_map, rows * cols,
            &level_data, &cache);
      }
    } else {
      const int max_n = AVMMIN(colors, PALETTE_MAX_SIZE),
                min_n = PALETTE_MIN_SIZE;
      // Perform top color palette search in descending order
      int last_n_searched = max_n;
      perform_top_color_palette_search(
          cpi, x, mbmi, bsize, dc_mode_cost, data, top_colors, max_n, min_n - 1,
          -1, &last_n_searched, color_cache, n_cache, best_mbmi,
          best_palette_color_map, best_rd, best_model_rd, rate, rate_tokenonly,
          distortion, skippable, beat_best_rd, ctx, best_blk_skip,
          tx_type_map, &level_data, &cache);

      if (last_n_searched > min_n) {
        // Search in ascending order until we get to the previous best
        perform_top_color_palette_search(
            cpi, x, mbmi, bsize, dc_mode_cost, data, top_colors, min_n,
            last_n_searched, 1, &unused, color_cache, n_cache, best_mbmi,
            best_palette_color_map, best_rd, best_model_rd, rate,
            rate_tokenonly, distortion, skippable, beat_best_rd, ctx,
            best_blk_skip, tx_type_map, &level_data, &cache);
      }
      // K-means clustering.
      if (colors == PALETTE_MIN_SIZE) {
        // Special case: These colors automatically become the centroids.
        assert(colors == 2);
        centroids[0] = lb;
        centroids[1] = ub;
        palette_rd_y(cpi, x, mbmi, bsize, dc_mode_cost, data, centroids, colors,
                     color_cache, n_cache, best_mbmi, best_palette_color_map,
                     best_rd, best_model_rd, rate, rate_tokenonly, distortion,
                     skippable, beat_best_rd, ctx, best_blk_skip, tx_type_map,
                     NULL, &level_data, &cache);
      } else {
        // Perform k-means palette search in descending order
        last_n_searched = max_n;
        perform_k_means_palette_search(
            cpi, x, mbmi, bsize, dc_mode_cost, data, lb, ub, max_n, min_n - 1,
            -1, &last_n_searched, color_cache, n_cache, best_mbmi,
            best_palette_color_map, best_rd, best_model_rd, rate,
            rate_tokenonly, distortion, skippable, beat_best_rd, ctx,
            best_blk_skip, tx_type_map, color_map, rows * cols,
            &level_data, &cache);
        if (last_n_searched > min_n) {
          // Search in ascending order until we get to the previous best
          perform_k_means_palette_search(
              cpi, x, mbmi, bsize, dc_mode_cost, data, lb, ub, min_n,
              last_n_searched, 1, &unused, color_cache, n_cache, best_mbmi,
              best_palette_color_map, best_rd, best_model_rd, rate,
              rate_tokenonly, distortion, skippable, beat_best_rd, ctx,
              best_blk_skip, tx_type_map, color_map, rows * cols,
              &level_data, &cache);
        }
      }
    }
  }

  if (best_mbmi->palette_mode_info.palette_size[0] > 0) {
    av2_pmc_ensure_palette_maps(ctx, xd);
    color_map = xd->plane[0].color_index_map;
    memcpy(color_map, best_palette_color_map,
           block_width * block_height * sizeof(best_palette_color_map[0]));
    // Gather the stats to determine whether to use screen content tools in
    // function av2_determine_sc_tools_with_encoding().
    x->palette_pixels += (block_width * block_height);
  }
  *mbmi = *best_mbmi;
}