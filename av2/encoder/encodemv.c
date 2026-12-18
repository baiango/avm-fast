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
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "av2/common/common.h"
#include "av2/common/entropymode.h"

#include "av2/common/cost.h"
#include "av2/encoder/encodemv.h"

#include "avm_dsp/avm_dsp_common.h"
#include "avm_ports/bitops.h"
#include "av2/common/reconinter.h"
#include "avm_dsp/binary_codes_writer.h"

static void update_truncated_unary(nmv_context *mvctx,
                                   const int max_coded_value, int coded_value,
                                   int num_of_ctx, int is_low_class) {
  (void)is_low_class;

  (void)max_coded_value;
  (void)num_of_ctx;
  int bit_idx = 0;
  avm_cdf_prob *cdf = mvctx->shell_offset_class2_cdf;

  update_cdf(cdf, coded_value != bit_idx, 2);
}
static void update_tu_quasi_uniform(nmv_context *mvctx,
                                    const int max_coded_value, int col,
                                    int max_trunc_unary_value) {
  const int max_idx_bits = AVMMIN(max_coded_value, max_trunc_unary_value);
  const int coded_col =
      col > max_trunc_unary_value ? max_trunc_unary_value : col;
  const int num_updates = AVMMIN(max_idx_bits, coded_col + 1);
  int bit_idx = 0;
  for (; bit_idx + 1 < num_updates; ++bit_idx) {
    const int context_index =
        bit_idx < NUM_CTX_COL_MV_GTX ? bit_idx : NUM_CTX_COL_MV_GTX - 1;
    assert(context_index < NUM_CTX_COL_MV_GTX);
    update_cdf(mvctx->col_mv_greater_flags_cdf[context_index], 1, 2);
  }
  if (num_updates > 0) {
    const int context_index = bit_idx < NUM_CTX_COL_MV_GTX
                                  ? bit_idx
                                  : NUM_CTX_COL_MV_GTX - 1;
    assert(context_index < NUM_CTX_COL_MV_GTX);
    update_cdf(mvctx->col_mv_greater_flags_cdf[context_index],
               coded_col >= max_idx_bits, 2);
  }
}
static void write_truncated_unary(avm_writer *w, nmv_context *mvctx,
                                  const int max_coded_value, int coded_value,
                                  int num_of_ctx, int is_low_class) {
  (void)is_low_class;
  (void)num_of_ctx;

  if (max_coded_value == 3) {
    static const uint8_t literal_value[4] = { 0, 0, 2, 3 };
    static const uint8_t literal_bits[4] = { 0, 1, 2, 2 };
    avm_write_symbol(w, coded_value != 0, mvctx->shell_offset_class2_cdf, 2);
    const int bits = literal_bits[coded_value];
    if (bits) avm_write_literal(w, literal_value[coded_value], bits);
    return;
  }
  int max_idx_bits = max_coded_value;
  for (int bit_idx = 0; bit_idx < max_idx_bits; ++bit_idx) {
    avm_cdf_prob *cdf = mvctx->shell_offset_class2_cdf;
    if (bit_idx)
      avm_write_literal(w, coded_value != bit_idx, 1);
    else
      avm_write_symbol(w, coded_value != bit_idx, cdf, 2);
    if (coded_value == bit_idx) break;
  }
}
static void write_tu_quasi_uniform(avm_writer *w, nmv_context *mvctx,
                                   const int max_coded_value, int col,
                                   int max_trunc_unary_value) {
  int max_idx_bits = AVMMIN(max_coded_value, max_trunc_unary_value);
  const int coded_col =
      col > max_trunc_unary_value ? max_trunc_unary_value : col;
  int max_num_of_ctx = NUM_CTX_COL_MV_GTX;

  for (int bit_idx = 0; bit_idx < max_idx_bits; ++bit_idx) {
    int context_index =
        (bit_idx < max_num_of_ctx ? bit_idx : max_num_of_ctx - 1);
    assert(context_index < max_num_of_ctx);
    avm_write_symbol(w, coded_col != bit_idx,
                     mvctx->col_mv_greater_flags_cdf[context_index], 2);
    if (coded_col == bit_idx) break;
  }
  if (max_coded_value > max_trunc_unary_value && col >= max_trunc_unary_value) {
    int remainder = col - max_trunc_unary_value;
    int remainder_max_value = max_coded_value - max_trunc_unary_value;
    avm_write_primitive_quniform(w, remainder_max_value + 1, remainder);
  }
}

static void av2_encode_vq_amvd(AV2_COMP *cpi, MV mv, avm_writer *w,
                               nmv_context *mvctx, const MV mv_diff) {
  const MV_JOINT_TYPE j = av2_get_mv_joint(&mv_diff);
  assert(j < MV_JOINTS - 1);
  avm_write_symbol(w, j, mvctx->amvd_joints_cdf, MV_JOINTS);

  const MV mv_diff_index = { get_index_from_amvd_mvd(mv_diff.row),
                             get_index_from_amvd_mvd(mv_diff.col) };

  int code_row = mv_joint_vertical(j);
  int code_col = mv_joint_horizontal(j);

  if (code_row) {
    const int sign = mv_diff_index.row < 0;
    const int mag = sign ? -mv_diff_index.row : mv_diff_index.row;
    assert(mag <= MAX_AMVD_INDEX);
    assert(mag > 0);
    assert(mv_diff.row == get_mvd_from_amvd_index(mv_diff_index.row));
    avm_write_symbol(w, mag - 1, mvctx->comps[0].amvd_indices_cdf,
                     MAX_AMVD_INDEX);
  }

  if (code_col) {
    const int sign = mv_diff_index.col < 0;
    const int mag = sign ? -mv_diff_index.col : mv_diff_index.col;
    assert(mag <= MAX_AMVD_INDEX);
    assert(mag > 0);
    assert(mv_diff.col == get_mvd_from_amvd_index(mv_diff_index.col));
    avm_write_symbol(w, mag - 1, mvctx->comps[1].amvd_indices_cdf,
                     MAX_AMVD_INDEX);
  }

  // If auto_mv_step_size is enabled then keep track of the largest
  // motion vector component used.
  if (cpi && cpi->sf.mv_sf.auto_mv_step_size) {
    int maxv = AVMMAX(abs(mv.row), abs(mv.col)) >> 3;
    cpi->mv_search_params.max_mv_magnitude =
        AVMMAX(maxv, cpi->mv_search_params.max_mv_magnitude);
  }
}
static void av2_update_vq_amvd(nmv_context *mvctx, const MV mv_diff) {
  const MV_JOINT_TYPE j = av2_get_mv_joint(&mv_diff);
  assert(j < MV_JOINTS - 1);
  update_cdf(mvctx->amvd_joints_cdf, j, MV_JOINTS);

  const MV mv_diff_index = { get_index_from_amvd_mvd(mv_diff.row),
                             get_index_from_amvd_mvd(mv_diff.col) };

  int code_row = mv_joint_vertical(j);
  int code_col = mv_joint_horizontal(j);

  if (code_row) {
    const int sign = mv_diff_index.row < 0;
    const int mag = sign ? -mv_diff_index.row : mv_diff_index.row;
    assert(mag <= MAX_AMVD_INDEX);
    assert(mag > 0);
    assert(mv_diff.row == get_mvd_from_amvd_index(mv_diff_index.row));
    update_cdf(mvctx->comps[0].amvd_indices_cdf, mag - 1, MAX_AMVD_INDEX);
  }

  if (code_col) {
    const int sign = mv_diff_index.col < 0;
    const int mag = sign ? -mv_diff_index.col : mv_diff_index.col;
    assert(mag <= MAX_AMVD_INDEX);
    assert(mag > 0);
    assert(mv_diff.col == get_mvd_from_amvd_index(mv_diff_index.col));
    update_cdf(mvctx->comps[1].amvd_indices_cdf, mag - 1, MAX_AMVD_INDEX);
  }
}

void av2_encode_mv(AV2_COMP *cpi, MV mv, avm_writer *w, nmv_context *mvctx,
                   const MV mv_diff, MvSubpelPrecision pb_mv_precision,
                   int is_adaptive_mvd) {
  if (is_adaptive_mvd) {
    av2_encode_vq_amvd(cpi, mv, w, mvctx, mv_diff);
    return;
  }

  int start_lsb = (MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision);
  const MV scaled_mv_diff = { abs(mv_diff.row) >> start_lsb,
                              abs(mv_diff.col) >> start_lsb };

  int num_mv_class = get_default_num_shell_class(pb_mv_precision);
  int shell_cls_offset;
  const int shell_index = (scaled_mv_diff.row) + (scaled_mv_diff.col);
  const int shell_class =
      get_shell_class_with_precision(shell_index, &shell_cls_offset);

  // Encode int shell class
  int num_mv_class_0, num_mv_class_1;
  split_num_shell_class(num_mv_class, &num_mv_class_0, &num_mv_class_1);
  if (shell_class < num_mv_class_0) {
    avm_write_symbol(w, 0, mvctx->joint_shell_set_cdf, 2);
    avm_write_symbol(w, shell_class,
                     mvctx->joint_shell_class_cdf_0[pb_mv_precision],
                     num_mv_class_0);
  } else {
    avm_write_symbol(w, 1, mvctx->joint_shell_set_cdf, 2);
    if (pb_mv_precision == MV_PRECISION_ONE_EIGHTH_PEL) {
      const int map_shell_class = get_map_shell_class(shell_class);
      avm_write_symbol(w, map_shell_class - num_mv_class_0,
                       mvctx->joint_shell_class_cdf_1[pb_mv_precision],
                       num_mv_class_1 - 1);
      if (shell_class >= MAX_NUM_SHELL_CLASS - 2) {
        avm_write_symbol(w, shell_class == MAX_NUM_SHELL_CLASS - 1,
                         mvctx->joint_shell_last_two_classes_cdf, 2);
      }
    } else {
      avm_write_symbol(w, shell_class - num_mv_class_0,
                       mvctx->joint_shell_class_cdf_1[pb_mv_precision],
                       num_mv_class_1);
    }
  }
  assert(shell_class >= 0 && shell_class < num_mv_class);

  if (shell_class < 2) {
    assert(shell_cls_offset == 0 || shell_cls_offset == 1);
    avm_write_symbol(w, shell_cls_offset,
                     mvctx->shell_offset_low_class_cdf[shell_class], 2);
  } else if (shell_class == 2) {
    int max_coded_value = 3;
    int coded_value = shell_cls_offset;
    write_truncated_unary(w, mvctx, max_coded_value, coded_value, 3, 0);

  } else {
    const int num_of_bits_for_this_offset =
        (shell_class == 0) ? 1 : shell_class;
    for (int i = 0; i < num_of_bits_for_this_offset; ++i) {
      avm_write_symbol(w, (shell_cls_offset >> i) & 1,
                       mvctx->shell_offset_other_class_cdf[0][i], 2);
    }
  }

  assert(scaled_mv_diff.col <= shell_index);
  assert(IMPLIES(shell_index == 0, scaled_mv_diff.col == 0));
  if (shell_index > 0) {
    int max_trunc_unary_value = MAX_COL_TRUNCATED_UNARY_VAL;
    // Coding the col here
    int maximum_pair_index = shell_index >> 1;
    int this_pair_index = scaled_mv_diff.col <= maximum_pair_index
                              ? scaled_mv_diff.col
                              : shell_index - scaled_mv_diff.col;
    assert(this_pair_index <= maximum_pair_index);
    // Encode the pair index
    if (maximum_pair_index > 0) {
      write_tu_quasi_uniform(w, mvctx, maximum_pair_index, this_pair_index,
                             max_trunc_unary_value);
    }
    int skip_coding_col_bit =
        (this_pair_index == maximum_pair_index) && ((shell_index % 2 == 0));
    assert(
        IMPLIES(skip_coding_col_bit, scaled_mv_diff.col == maximum_pair_index));
    if (!skip_coding_col_bit) {
      // avm_write_literal(w, scaled_mv_diff.col > maximum_pair_index, 1);
      int context_index = shell_class < NUM_CTX_COL_MV_INDEX
                              ? shell_class
                              : NUM_CTX_COL_MV_INDEX - 1;
      assert(context_index < NUM_CTX_COL_MV_INDEX);
      avm_write_symbol(w, scaled_mv_diff.col > maximum_pair_index,
                       mvctx->col_mv_index_cdf[context_index], 2);
    }
  }

  // If auto_mv_step_size is enabled then keep track of the largest
  // motion vector component used.
  if (cpi && cpi->sf.mv_sf.auto_mv_step_size) {
    int maxv = AVMMAX(abs(mv.row), abs(mv.col)) >> 3;
    cpi->mv_search_params.max_mv_magnitude =
        AVMMAX(maxv, cpi->mv_search_params.max_mv_magnitude);
  }
}
void av2_update_mv_stats(nmv_context *mvctx, const MV mv_diff,
                         MvSubpelPrecision pb_mv_precision,
                         int is_adaptive_mvd) {
  if (is_adaptive_mvd) {
    av2_update_vq_amvd(mvctx, mv_diff);
    return;
  }

  int start_lsb = (MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision);
  const MV scaled_mv_diff = { abs(mv_diff.row) >> start_lsb,
                              abs(mv_diff.col) >> start_lsb };

  int num_mv_class = get_default_num_shell_class(pb_mv_precision);
  int shell_cls_offset;
  const int shell_index = (scaled_mv_diff.row) + (scaled_mv_diff.col);
  const int shell_class =
      get_shell_class_with_precision(shell_index, &shell_cls_offset);

  int num_mv_class_0, num_mv_class_1;
  split_num_shell_class(num_mv_class, &num_mv_class_0, &num_mv_class_1);
  if (shell_class < num_mv_class_0) {
    update_cdf(mvctx->joint_shell_set_cdf, 0, 2);
    update_cdf(mvctx->joint_shell_class_cdf_0[pb_mv_precision], shell_class,
               num_mv_class_0);
  } else {
    update_cdf(mvctx->joint_shell_set_cdf, 1, 2);
    if (pb_mv_precision == MV_PRECISION_ONE_EIGHTH_PEL) {
      const int map_shell_class = get_map_shell_class(shell_class);
      update_cdf(mvctx->joint_shell_class_cdf_1[pb_mv_precision],
                 map_shell_class - num_mv_class_0, num_mv_class_1 - 1);
      if (shell_class >= MAX_NUM_SHELL_CLASS - 2) {
        update_cdf(mvctx->joint_shell_last_two_classes_cdf,
                   shell_class == MAX_NUM_SHELL_CLASS - 1, 2);
      }
    } else {
      update_cdf(mvctx->joint_shell_class_cdf_1[pb_mv_precision],
                 shell_class - num_mv_class_0, num_mv_class_1);
    }
  }
  assert(shell_class >= 0 && shell_class < num_mv_class);

  if (shell_class < 2) {
    assert(shell_cls_offset == 0 || shell_cls_offset == 1);
    update_cdf(mvctx->shell_offset_low_class_cdf[shell_class], shell_cls_offset,
               2);
  } else if (shell_class == 2) {
    int max_coded_value = 3;
    int coded_value = shell_cls_offset;
    update_truncated_unary(mvctx, max_coded_value, coded_value, 3, 0);

  } else {
    const int num_of_bits_for_this_offset =
        (shell_class == 0) ? 1 : shell_class;
    for (int i = 0; i < num_of_bits_for_this_offset; ++i) {
      update_cdf(mvctx->shell_offset_other_class_cdf[0][i],
                 (shell_cls_offset >> i) & 1, 2);
    }
  }

  assert(scaled_mv_diff.col <= shell_index);
  assert(IMPLIES(shell_index == 0, scaled_mv_diff.col == 0));
  if (shell_index > 0) {
    int max_trunc_unary_value = MAX_COL_TRUNCATED_UNARY_VAL;
    // Coding the col here
    int maximum_pair_index = shell_index >> 1;
    int this_pair_index = scaled_mv_diff.col <= maximum_pair_index
                              ? scaled_mv_diff.col
                              : shell_index - scaled_mv_diff.col;
    assert(this_pair_index <= maximum_pair_index);
    // Encode the pair index
    if (maximum_pair_index > 0) {
      update_tu_quasi_uniform(mvctx, maximum_pair_index, this_pair_index,
                              max_trunc_unary_value);
    }
    int skip_coding_col_bit =
        (this_pair_index == maximum_pair_index) && ((shell_index % 2 == 0));
    assert(
        IMPLIES(skip_coding_col_bit, scaled_mv_diff.col == maximum_pair_index));
    if (!skip_coding_col_bit) {
      // avm_write_literal(w, scaled_mv_diff.col > maximum_pair_index, 1);
      int context_index = shell_class < NUM_CTX_COL_MV_INDEX
                              ? shell_class
                              : NUM_CTX_COL_MV_INDEX - 1;
      assert(context_index < NUM_CTX_COL_MV_INDEX);
      update_cdf(mvctx->col_mv_index_cdf[context_index],
                 scaled_mv_diff.col > maximum_pair_index, 2);
    }
  }
}

void av2_encode_dv(avm_writer *w, const MV *mv, const MV *ref,
                   nmv_context *mvctx, MvSubpelPrecision pb_mv_precision) {
  MV low_prec_ref_mv = *ref;
  if (pb_mv_precision < MV_PRECISION_HALF_PEL)
    lower_mv_precision(&low_prec_ref_mv, pb_mv_precision);
  const MV diff = { mv->row - low_prec_ref_mv.row,
                    mv->col - low_prec_ref_mv.col };
  assert(is_this_mv_precision_compliant(diff, pb_mv_precision));

  const MV dummy = { 0, 0 };
  av2_encode_mv(NULL, dummy, w, mvctx, diff, pb_mv_precision, 0);
}

void av2_build_vq_amvd_nmv_cost_table(MvCosts *mv_costs,
                                      const nmv_context *ctx) {
  int amvd_joints_costs[MV_JOINTS];
  int amvd_indices_costs[2][MAX_AMVD_INDEX];

  av2_cost_tokens_from_cdf(amvd_joints_costs, ctx->amvd_joints_cdf, MV_JOINTS,
                           NULL);
  for (int i = 0; i < 2; i++) {
    av2_cost_tokens_from_cdf(amvd_indices_costs[i],
                             ctx->comps[i].amvd_indices_cdf, MAX_AMVD_INDEX,
                             NULL);
    mv_costs->amvd_index_sign_cost[i][0] = av2_cost_literal(1);
    mv_costs->amvd_index_sign_cost[i][1] = av2_cost_literal(1);
  }

  // The interior entries (row_index && col_index) are impossible for AMVD and
  // are zero-initialized with MvCosts.  Refresh only the axes on each build.
  for (int index = 0; index <= MAX_AMVD_INDEX; index++) {
    const MV mv_diff_index = { index, 0 };
    const MV_JOINT_TYPE j = av2_get_mv_joint(&mv_diff_index);
    assert(j < MV_JOINTS);
    int cost = amvd_joints_costs[j];
    if (index > 0) cost += amvd_indices_costs[0][index - 1];
    mv_costs->amvd_index_mag_cost[index][0] = cost;
  }
  for (int index = 1; index <= MAX_AMVD_INDEX; index++) {
    const MV mv_diff_index = { 0, index };
    const MV_JOINT_TYPE j = av2_get_mv_joint(&mv_diff_index);
    assert(j < MV_JOINTS);
    mv_costs->amvd_index_mag_cost[0][index] =
        amvd_joints_costs[j] + amvd_indices_costs[1][index - 1];
  }
  // Collapse expensive last-index prices onto the maximum adjacent category
  // when the spread is tiny; this gives coarse ranking a single scalar lookup
  // for the uncommon long-motion axis pair.
  const int adjacent_max =
      AVMMAX(mv_costs->amvd_index_mag_cost[MAX_AMVD_INDEX - 1][0],
             mv_costs->amvd_index_mag_cost[0][MAX_AMVD_INDEX - 1]);
  for (int axis = 0; axis < 2; ++axis) {
    const int last = axis == 0
                         ? mv_costs->amvd_index_mag_cost[MAX_AMVD_INDEX][0]
                         : mv_costs->amvd_index_mag_cost[0][MAX_AMVD_INDEX];
    mv_costs->amvd_last_upper[axis] =
        (last > adjacent_max && last - adjacent_max <= av2_cost_literal(1))
            ? adjacent_max
            : last;
  }
}

static INLINE int pack_shell_cost(int price, int context_index) {
  assert(price >= 0 && price <= MV_SHELL_COST_MASK);
  assert(context_index >= 0 && context_index < NUM_CTX_COL_MV_INDEX);
  return price | (context_index << MV_SHELL_CTX_SHIFT);
}

// Highest class uses at most 2^(MAX_NUM_SHELL_CLASS/2) entries per half.
#define MV_SHELL_HALF_MAX (1 << (MAX_NUM_SHELL_CLASS / 2))

// Fill one shell class from two half tables: compute the subset sums of the
// low and high offset bits independently into tiny stack tables, then write
// each destination entry once by broadcasting each high sum over the low
// vector.  This replaces the in-place doubling recurrence, which rewrote the
// whole prefix on every bit level.
static void fill_shell_class_range(int *dst, int valid_count, int shell_class,
                                   int cls_cost, const int (*bit_cost)[2],
                                   int context_index) {
  assert(shell_class >= 2);
  assert(valid_count >= 2);
  int low_cost[MV_SHELL_HALF_MAX];
  int high_cost[MV_SHELL_HALF_MAX];
  const int low_bits = shell_class / 2;
  const int high_bits = shell_class - low_bits;
  const int low_count = 1 << low_bits;
  const int high_count = 1 << high_bits;
  int base_cost = cls_cost;
  int delta[SHELL_INT_OFFSET_BIT];
  for (int bit = 0; bit < shell_class; ++bit) {
    const int cost0 = bit_cost[bit][0];
    base_cost += cost0;
    delta[bit] = bit_cost[bit][1] - cost0;
  }
  low_cost[0] = 0;
  int size = 1;
  for (int bit = 0; bit < low_bits; ++bit) {
    const int d = delta[bit];
    for (int off = 0; off < size; ++off) low_cost[off + size] = low_cost[off] + d;
    size <<= 1;
  }
  high_cost[0] = 0;
  size = 1;
  for (int bit = low_bits; bit < shell_class; ++bit) {
    const int d = delta[bit];
    for (int off = 0; off < size; ++off)
      high_cost[off + size] = high_cost[off] + d;
    size <<= 1;
  }
  const int base_packed =
      base_cost + (context_index << MV_SHELL_CTX_SHIFT);
  int written = 0;
  for (int hj = 0; hj < high_count && written < valid_count; ++hj) {
    const int high_base = base_packed + high_cost[hj];
    int n = valid_count - written;
    if (n > low_count) n = low_count;
    for (int li = 0; li < n; ++li) dst[written + li] = high_base + low_cost[li];
    written += n;
  }
}

static INLINE int ws17_item168_enabled(void) {
  static int enabled = -1;
  if (enabled < 0) {
    const char *const e = getenv("AV2_APPROX_168");
    enabled = e ? (atoi(e) != 0) : 1;
  }
  return enabled;
}

// True when the cached context differs from the current one only by small
// (< 16 count) drift in the high-class offset boundary CDFs.
static int ws17_small_offset_drift(const nmv_context *cached,
                                   const nmv_context *cur) {
  const size_t off = offsetof(nmv_context, shell_offset_other_class_cdf);
  const size_t len = sizeof(cached->shell_offset_other_class_cdf);
  if (memcmp(cached, cur, off) != 0) return 0;
  if (memcmp((const char *)cached + off + len,
             (const char *)cur + off + len, sizeof(*cached) - off - len) !=
      0)
    return 0;
  for (int j = 0; j < NUM_CTX_CLASS_OFFSETS; ++j) {
    for (int i = 0; i < SHELL_INT_OFFSET_BIT; ++i) {
      for (int k = 0; k < CDF_SIZE(2); ++k) {
        const int diff = (int)cached->shell_offset_other_class_cdf[j][i][k] -
                         (int)cur->shell_offset_other_class_cdf[j][i][k];
        if (diff <= -16 || diff >= 16) return 0;
      }
    }
  }
  return 1;
}

void av2_build_vq_nmv_cost_table(MvCosts *mv_costs, const nmv_context *ctx,
                                 MvSubpelPrecision precision,
                                 IntraBCMvCosts *dv_costs, int is_ibc,
                                 VqNmvCommonCosts *common) {
  assert(IMPLIES(is_ibc, dv_costs != NULL));
  assert(common != NULL);

  int *shell_cost = is_ibc ? dv_costs->dv_joint_shell_cost[precision]
                           : mv_costs->nmv_joint_shell_cost[precision];

  int start_lsb = (MV_PRECISION_ONE_EIGHTH_PEL - precision);

  // The shell-cost table is a pure function of the nmv_context and the
  // precision.  The per-SB/frame refresh calls it again even though the
  // context often has not changed since the last build, so reuse the table
  // instead of walking max_shell_idx entries again.
  nmv_context *shell_cost_ctx = is_ibc ? &dv_costs->shell_cost_ctx[precision]
                                       : &mv_costs->shell_cost_ctx[precision];
  uint8_t *shell_cost_valid =
      is_ibc ? &dv_costs->shell_cost_valid[precision]
             : &mv_costs->shell_cost_valid[precision];
  if (*shell_cost_valid) {
    if (!memcmp(shell_cost_ctx, ctx, sizeof(*ctx))) return;
    if (ws17_item168_enabled() &&
        ws17_small_offset_drift(shell_cost_ctx, ctx))
      return;
  }

  // Literal sign prices are constant; populate them only when this cache slot
  // is (re)built. Cloned workers copy the sign arrays with the context cache.
  if (is_ibc) {
    for (int i = 0; i < 2; i++) {
      dv_costs->dv_sign_cost[precision][i][0] = av2_cost_literal(1);
      dv_costs->dv_sign_cost[precision][i][1] = av2_cost_literal(1);
    }
  }
  if (!is_ibc) {
    for (int i = 0; i < 2; i++) {
      mv_costs->nmv_sign_cost[i][0] = av2_cost_literal(1);
      mv_costs->nmv_sign_cost[i][1] = av2_cost_literal(1);
    }
  }

  // The common binary prices depend only on the exact context, so the
  // precision loop derives them once and shares them across rebuilds.
  if (!common->valid) {
    av2_cost_tokens_from_cdf(common->joint_shell_set_cost,
                             ctx->joint_shell_set_cdf, 2, NULL);
    for (int i = 0; i < 2; i++) {
      av2_cost_tokens_from_cdf(common->shell_offset_low_class_cost[i],
                               ctx->shell_offset_low_class_cdf[i], 2, NULL);
    }
    av2_cost_tokens_from_cdf(common->shell_offset_class2_cost,
                             ctx->shell_offset_class2_cdf, 2, NULL);
    for (int j = 0; j < NUM_CTX_CLASS_OFFSETS; j++) {
      for (int i = 0; i < SHELL_INT_OFFSET_BIT; i++) {
        av2_cost_tokens_from_cdf(common->shell_offset_other_class_cost[j][i],
                                 ctx->shell_offset_other_class_cdf[j][i], 2,
                                 NULL);
      }
    }
    for (int i = 0; i < NUM_CTX_COL_MV_GTX; i++) {
      av2_cost_tokens_from_cdf(common->col_mv_greater_flags_cost[i],
                               ctx->col_mv_greater_flags_cdf[i], 2, NULL);
    }
    for (int i = 0; i < NUM_CTX_COL_MV_INDEX; i++) {
      av2_cost_tokens_from_cdf(common->col_mv_index_cost[i],
                               ctx->col_mv_index_cdf[i], 2, NULL);
    }
    common->valid = 1;
  }

  // The cached table already owns the column-index prices for this precision;
  // only copy them when a miss actually rebuilds the table.
  memcpy(is_ibc ? dv_costs->dv_col_mv_index_cost[precision]
                : mv_costs->col_mv_index_cost[precision],
         common->col_mv_index_cost, sizeof(common->col_mv_index_cost));

  const int *const joint_shell_set_cost = common->joint_shell_set_cost;
  const int (*const shell_offset_low_class_cost)[2] =
      common->shell_offset_low_class_cost;
  const int *const shell_offset_class2_cost = common->shell_offset_class2_cost;
  const int (*const shell_offset_other_class_cost)[SHELL_INT_OFFSET_BIT][2] =
      common->shell_offset_other_class_cost;
  const int (*const col_mv_greater_flags_cost)[2] =
      common->col_mv_greater_flags_cost;

  // Local per-precision CDF conversions are only needed on a table rebuild.
  int joint_shell_class_cost_0[FIRST_SHELL_CLASS];
  int joint_shell_class_cost_1[SECOND_SHELL_CLASS];
  int joint_shell_last_two_classes_cost[2];

  av2_cost_tokens_from_cdf(joint_shell_class_cost_0,
                           ctx->joint_shell_class_cdf_0[precision],
                           FIRST_SHELL_CLASS, NULL);
  av2_cost_tokens_from_cdf(joint_shell_class_cost_1,
                           ctx->joint_shell_class_cdf_1[precision],
                           SECOND_SHELL_CLASS, NULL);

  if (precision == MV_PRECISION_ONE_EIGHTH_PEL) {
    av2_cost_tokens_from_cdf(joint_shell_last_two_classes_cost,
                             ctx->joint_shell_last_two_classes_cdf, 2, NULL);
  }

  uint32_t *small_cost_gen =
      is_ibc ? &dv_costs->small_cost_gen[precision]
             : &mv_costs->small_cost_gen[precision];
  if (++*small_cost_gen == 0) *small_cost_gen = 1;

  // Build the two-component sign price grid for this cost view.
  int *sign_cost_grid = is_ibc ? dv_costs->dv_sign_cost_grid[precision]
                               : mv_costs->nmv_sign_cost_grid;
  const int(*sign_cost)[2] = is_ibc ? dv_costs->dv_sign_cost[precision]
                                    : mv_costs->nmv_sign_cost;
  for (int row_cat = 0; row_cat < 3; ++row_cat) {
    const int row_cost = row_cat != 1 ? sign_cost[0][row_cat == 0] : 0;
    for (int col_cat = 0; col_cat < 3; ++col_cat) {
      const int col_cost = col_cat != 1 ? sign_cost[1][col_cat == 0] : 0;
      sign_cost_grid[row_cat * 3 + col_cat] = row_cost + col_cost;
    }
  }

  const int max_shell_idx = (2 * MV_MAX) >> start_lsb;
  const int max_trunc_unary_value = MAX_COL_TRUNCATED_UNARY_VAL;
  // Continue-bit costs form a prefix sum over bit positions; each finite
  // code length adds its stop bit cost unless truncated by max_idx_bits.
  int continue_cost[MAX_COL_TRUNCATED_UNARY_VAL + 1];
  continue_cost[0] = 0;
  for (int bit_idx = 0; bit_idx < max_trunc_unary_value; ++bit_idx) {
    const int context_index =
        bit_idx < NUM_CTX_COL_MV_GTX ? bit_idx : NUM_CTX_COL_MV_GTX - 1;
    assert(context_index < NUM_CTX_COL_MV_GTX);
    continue_cost[bit_idx + 1] =
        continue_cost[bit_idx] + col_mv_greater_flags_cost[context_index][1];
  }
  for (int max_idx_bits = 1; max_idx_bits <= max_trunc_unary_value;
       max_idx_bits++) {
    for (int coded_col = 0; coded_col <= max_trunc_unary_value; coded_col++) {
      assert(max_idx_bits > 0);
      int cost;
      if (coded_col < max_idx_bits) {
        const int context_index = coded_col < NUM_CTX_COL_MV_GTX
                                      ? coded_col
                                      : NUM_CTX_COL_MV_GTX - 1;
        assert(context_index < NUM_CTX_COL_MV_GTX);
        cost = continue_cost[coded_col] +
               col_mv_greater_flags_cost[context_index][0];
      } else {
        cost = continue_cost[max_idx_bits];
      }
      if (is_ibc) {
        dv_costs->dv_col_mv_greater_flags_costs[precision][max_idx_bits]
                                               [coded_col] = cost;
      } else {
        mv_costs
            ->col_mv_greater_flags_costs[precision][max_idx_bits][coded_col] =
            cost;
      }
    }
  }

  int *short_col_cost = is_ibc ? dv_costs->short_col_mv_cost[precision]
                               : mv_costs->short_col_mv_cost[precision];
  // Row 0 is the only non-triangle row; the legal triangle below overwrites
  // every entry it can return.  Rows are packed consecutively so only legal
  // coded_col <= max_pair entries occupy storage.
  short_col_cost[0] = 0;
  for (int max_pair = 1; max_pair <= MV_SHORT_COL_COST_MAX; ++max_pair) {
    const int max_idx_bits = AVMMIN(max_pair, max_trunc_unary_value);
    for (int coded_col = 0; coded_col <= max_pair; ++coded_col) {
      const int coded = coded_col > max_trunc_unary_value
                            ? max_trunc_unary_value
                            : coded_col;
      int cost = is_ibc
                     ? dv_costs->dv_col_mv_greater_flags_costs[precision]
                                                            [max_idx_bits]
                                                            [coded]
                     : mv_costs->col_mv_greater_flags_costs[precision]
                                                           [max_idx_bits]
                                                           [coded];
      if (max_pair > max_trunc_unary_value &&
          coded_col >= max_trunc_unary_value) {
        const int remainder = coded_col - max_trunc_unary_value;
        const int remainder_max_value = max_pair - max_trunc_unary_value;
        const int length =
            avm_count_primitive_quniform(remainder_max_value + 1, remainder);
        cost += av2_cost_literal(length);
      }
      short_col_cost[mv_short_col_cost_index(max_pair, coded_col)] = cost;
    }
  }

  const int check_num_mv_class = get_default_num_shell_class(precision);
  int num_mv_class_0, num_mv_class_1;
  split_num_shell_class(check_num_mv_class, &num_mv_class_0, &num_mv_class_1);

  // Joint-set and shell-class cost of each class, including the split
  // last-two-class flag for the finest precision.
  int shell_class_cost[MAX_NUM_SHELL_CLASS];
  for (int shell_class = 0; shell_class < check_num_mv_class; ++shell_class) {
    int cost = 0;
    if (shell_class < num_mv_class_0) {
      cost += joint_shell_set_cost[0];
      cost += joint_shell_class_cost_0[shell_class];
    } else {
      cost += joint_shell_set_cost[1];
      if (precision == MV_PRECISION_ONE_EIGHTH_PEL) {
        const int map_shell_class = get_map_shell_class(shell_class);
        cost += joint_shell_class_cost_1[map_shell_class - num_mv_class_0];
        if (shell_class >= MAX_NUM_SHELL_CLASS - 2) {
          const int is_last_class = (shell_class == MAX_NUM_SHELL_CLASS - 1);
          cost += joint_shell_last_two_classes_cost[is_last_class];
        }
      } else {
        cost += joint_shell_class_cost_1[shell_class - num_mv_class_0];
      }
    }
    shell_class_cost[shell_class] = cost;
  }

  // Precompute all possible shell cost by class.  Classes 0 and 1 use the
  // low-class offset CDF and class 2 a short truncated unary.  The saturated
  // column-index context is packed into the high bits alongside the price.
  shell_cost[0] =
      pack_shell_cost(shell_class_cost[0] + shell_offset_low_class_cost[0][0],
                      0);
  shell_cost[1] =
      pack_shell_cost(shell_class_cost[0] + shell_offset_low_class_cost[0][1],
                      0);
  assert(check_num_mv_class > 1);
  shell_cost[2] =
      pack_shell_cost(shell_class_cost[1] + shell_offset_low_class_cost[1][0],
                      1);
  shell_cost[3] =
      pack_shell_cost(shell_class_cost[1] + shell_offset_low_class_cost[1][1],
                      1);
  assert(check_num_mv_class > 2);
  for (int shell_cls_offset = 0; shell_cls_offset < 4; ++shell_cls_offset) {
    int cost = shell_class_cost[2];
    for (int bit_idx = 0; bit_idx < 3; ++bit_idx) {
      cost += bit_idx ? av2_cost_literal(1)
                      : shell_offset_class2_cost[shell_cls_offset != bit_idx];
      if (shell_cls_offset == bit_idx) break;
    }
    shell_cost[4 + shell_cls_offset] = pack_shell_cost(cost, 2);
  }

  // Higher classes code the offset as one binary bit per level, with a
  // context per bit position.  Build each class range from independent low
  // and high half tables, then write each shell entry once.
  for (int shell_class = 3; shell_class < check_num_mv_class; ++shell_class) {
    const int base = 1 << shell_class;
    const int count = 1 << shell_class;
    if (base > max_shell_idx) break;
    const int context_index = shell_class < NUM_CTX_COL_MV_INDEX
                                  ? shell_class
                                  : NUM_CTX_COL_MV_INDEX - 1;
    const int valid_count = AVMMIN(count, max_shell_idx - base + 1);
    int *const dst = shell_cost + base;
    const int cls_cost = shell_class_cost[shell_class];
    if (valid_count >= 2) {
      fill_shell_class_range(dst, valid_count, shell_class, cls_cost,
                             shell_offset_other_class_cost[0], context_index);
    } else {
      // Only the first offset of a class can remain when the table ends
      // inside the class (finest precision's last class is truncated by one
      // entry; retain the direct path for any smaller valid prefix).
      for (int shell_index = base; shell_index <= max_shell_idx;
           ++shell_index) {
        int cost = cls_cost;
        int shell_cls_offset = shell_index - base;
        for (int i = 0; i < shell_class; ++i) {
          cost += shell_offset_other_class_cost[0][i]
                                              [(shell_cls_offset >> i) & 1];
        }
        shell_cost[shell_index] = pack_shell_cost(cost, context_index);
      }
    }
  }

  *shell_cost_ctx = *ctx;
  *shell_cost_valid = 1;

  if (!is_ibc) {
    // Fit a Manhattan rate proxy from the current shell-cost quartiles.  The
    // canonical balanced pair supplies the average column-index and sign
    // contribution that the proxy folds into its line.
    const int q1 = max_shell_idx / 4;
    const int q3 = (3 * max_shell_idx) / 4;
    int prices[2];
    const int samples[2] = { q1, q3 };
    int sign_sum = 0;
    for (int i = 0; i < 9; ++i) sign_sum += sign_cost_grid[i];
    const int sign_avg = sign_sum / 9;
    for (int k = 0; k < 2; ++k) {
      const int shell_index = samples[k];
      const int max_pair = shell_index >> 1;
      const int context_index = shell_cost[shell_index] >> MV_SHELL_CTX_SHIFT;
      int price = shell_cost[shell_index] & MV_SHELL_COST_MASK;
      if (max_pair > MV_SHORT_COL_COST_MAX) {
        const int qn = max_pair - 1;
        const int length = get_msb(qn - 1) + 1;
        price += col_mv_greater_flags_cost[MAX_COL_TRUNCATED_UNARY_VAL]
                                         [MAX_COL_TRUNCATED_UNARY_VAL];
        price += av2_cost_literal(length);
      } else if (max_pair > 0) {
        price += short_col_cost[mv_short_col_cost_index(max_pair, max_pair)];
      }
      price += (mv_costs->col_mv_index_cost[precision][context_index][0] +
                mv_costs->col_mv_index_cost[precision][context_index][1]) /
               2;
      price += sign_avg;
      prices[k] = price;
    }
    const int dq = q3 - q1;
    int slope = 0;
    if (dq > 0 && prices[1] > prices[0])
      slope = ((prices[1] - prices[0]) << 16) / dq;
    mv_costs->sad_proxy_q1[precision] = q1;
    mv_costs->sad_proxy_p1[precision] = prices[0];
    mv_costs->sad_proxy_slope_q16[precision] = slope;
  }
}

int_mv av2_get_ref_mv_from_stack(int ref_idx,
                                 const MV_REFERENCE_FRAME *ref_frame,
                                 int ref_mv_idx,
                                 const MB_MODE_INFO_EXT *mbmi_ext,
                                 const MB_MODE_INFO *mbmi) {
  const int8_t ref_frame_type = av2_ref_frame_type(ref_frame);
  const CANDIDATE_MV *curr_ref_mv_stack =
      has_second_drl(mbmi) ? mbmi_ext->ref_mv_stack[ref_frame[ref_idx]]
                           : mbmi_ext->ref_mv_stack[ref_frame_type];

  if (is_inter_ref_frame(ref_frame[1])) {
    assert(ref_idx == 0 || ref_idx == 1);
    return ref_idx && !has_second_drl(mbmi)
               ? curr_ref_mv_stack[ref_mv_idx].comp_mv
               : curr_ref_mv_stack[ref_mv_idx].this_mv;
  }

  assert(ref_idx == 0);
  if (ref_mv_idx < mbmi_ext->ref_mv_count[ref_frame_type]) {
    return curr_ref_mv_stack[ref_mv_idx].this_mv;
  } else if (is_tip_ref_frame(ref_frame_type)) {
    int_mv zero_mv;
    zero_mv.as_int = 0;
    return zero_mv;
  } else {
    return mbmi_ext->global_mvs[ref_frame_type];
  }
}

int_mv av2_get_ref_mv(const MACROBLOCK *x, int ref_idx) {
  const MACROBLOCKD *xd = &x->e_mbd;
  const MB_MODE_INFO *mbmi = xd->mi[0];
  if (have_nearmv_newmv_in_inter_mode(mbmi->mode)) {
    assert(has_second_ref(mbmi));
  }
  const int ref_mv_idx = get_ref_mv_idx(mbmi, ref_idx);
  return av2_get_ref_mv_from_stack(ref_idx, mbmi->ref_frame, ref_mv_idx,
                                   x->mbmi_ext, mbmi);
}

/**
 * Get the best reference MV (for use with intrabc) from the refmv stack.
 * This function will search all available references and return the first one
 * that is not zero or invalid.
 *
 * @param allow_hp Can high-precision be used?
 * @param mbmi_ext The MB ext struct.  Used in get_ref_mv_from_stack.
 * @param ref_frame The reference frame to find motion vectors from.
 * @param is_integer is the MV an integer?
 * @return The best MV, or INVALID_MV if none exists.
 */

int_mv av2_find_best_ref_mv_from_stack(const MB_MODE_INFO_EXT *mbmi_ext,
                                       const MB_MODE_INFO *mbmi,
                                       MV_REFERENCE_FRAME ref_frame,
                                       MvSubpelPrecision precision) {
  int_mv mv;
  bool found_ref_mv = false;
  MV_REFERENCE_FRAME ref_frames[2] = { ref_frame, NONE_FRAME };
  int range = AVMMIN(mbmi_ext->ref_mv_count[ref_frame], MAX_REF_MV_STACK_SIZE);
  for (int i = 0; i < range; i++) {
    mv = av2_get_ref_mv_from_stack(0, ref_frames, i, mbmi_ext, mbmi);
    if (mv.as_int != 0 && mv.as_int != INVALID_MV) {
      found_ref_mv = true;
      break;
    }
  }
  lower_mv_precision(&mv.as_mv, precision);
  if (!found_ref_mv) mv.as_int = INVALID_MV;
  return mv;
}
