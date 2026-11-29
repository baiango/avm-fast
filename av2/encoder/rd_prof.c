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

/* AV2_RD_PROF=1: sub-step profile of the mode evaluation inside the partition
 * search. See av2/encoder/rd_prof.h for what is measured and how the steps
 * nest. Everything here is off unless the environment variable is set. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "av2/common/blockd.h"
#include "av2/encoder/rd_prof.h"
#include "avm_ports/avm_timer.h"

int avm_rd_prof_on = -1;

static const char *const rd_prof_name[RD_PROF_STEPS] = {
  "pick_sb_modes",
  "av2_rd_pick_inter_mode_sb",
  "av2_rd_pick_inter_mode_sb (rerun)",
  "av2_rd_pick_intra_mode_sb",
  "  set_params_rd_pick_inter_mode",
  "    setup_buffer_ref_mvs_inter",
  "  handle_inter_mode",
  "    evaluate_inter_predictor",
  "      set_cwp_search_mask",
  "      process_compound_inter_mode",
  "      av2_interpolation_filter_search",
  "      model_rd_sb_fn",
  "      av2_enc_build_inter_predictor",
  "      motion_mode_rd",
  "      av2_txfm_search",
  "        av2_txfm_rd_in_plane",
  "  rd_pick_skip_mode",
  "  try_intrabc_after_inter_search",
  "av2_evaluate_intra_modes_in_inter_frame",
  "  av2_handle_intra_mode",
  "    intra_model_yrd",
  "    av2_pick_uniform_tx_size_type_yrd",
  "  av2_rd_pick_intra_sbuv_mode",
  "av2_rd_pick_intra_sby_mode",
};

static const char *const rd_prof_class_name[RD_PROF_CLASSES] = {
  "single-inter",
  "compound-inter",
  "intra",
  "skip/nearmv",
  "warpmv",
};

static double g_us[RD_PROF_STEPS];
static int64_t g_calls[RD_PROF_STEPS];
// Direct parent -> child time and calls, to separate a step's own cost from
// the cost it incurs on behalf of one particular caller.
static double g_child_us[RD_PROF_STEPS][RD_PROF_STEPS];
static int64_t g_child_calls[RD_PROF_STEPS][RD_PROF_STEPS];
// Time of the trials that were repeats of an earlier, identical trial (the
// enclosing trial step's time for the occurrences avm_rd_prof_trial() flagged).
static double g_dup_us[RD_PROF_STEPS];
static int64_t g_dup_calls[RD_PROF_STEPS];
static double g_class_us[RD_PROF_STEPS][RD_PROF_CLASSES];
static int64_t g_class_calls[RD_PROF_STEPS][RD_PROF_CLASSES];
static double g_bsize_us[RD_PROF_STEPS][BLOCK_SIZES_ALL];
static int64_t g_bsize_calls[RD_PROF_STEPS][BLOCK_SIZES_ALL];
// Direct parent -> child time at one block size, so a step's own cost can be
// computed per size without charging time from a different caller of the same
// child step.
static double g_child_b_us[RD_PROF_STEPS][RD_PROF_STEPS][BLOCK_SIZES_ALL];
// The same timers split by mode-search pass inside the partition block:
// pass 0 is the first av2_rd_pick_inter_mode_sb call, pass 1 is the warmstart
// re-run. Indexed [pass][step][bsize].
static double g_pass_us[2][RD_PROF_STEPS][BLOCK_SIZES_ALL];
static int64_t g_pass_calls[2][RD_PROF_STEPS][BLOCK_SIZES_ALL];
// Trials logged by block size and mode class, split by which search loop
// logged them: 0 unknown, 1 first inter pick, 2 warmstart re-run, 3 intra pick.
static int64_t g_trial_pass[4][BLOCK_SIZES_ALL][RD_PROF_CLASSES];
static int64_t g_trial_pass_total[4][BLOCK_SIZES_ALL];

// Number of partition blocks whose modes were evaluated and the bsize tally.
static int64_t g_blocks;
static int64_t g_blocks_by_bsize[BLOCK_SIZES_ALL];

#define RD_PROF_MAX_DEPTH 64
static int g_step_stack[RD_PROF_MAX_DEPTH];
static struct avm_usec_timer g_timer_stack[RD_PROF_MAX_DEPTH];
static int g_cls_stack[RD_PROF_MAX_DEPTH];
static int g_bsize_stack[RD_PROF_MAX_DEPTH];
static int g_pick_stack[RD_PROF_MAX_DEPTH];
static uint8_t g_dup_stack[RD_PROF_MAX_DEPTH];
static int g_depth;
static int g_cls = -1;
static int g_bsize = -1;
// Which mode-search loop the code is in: 0 none, 1 first inter pick, 2
// warmstart re-run, 3 intra pick. A trial inherits it, so trials can be split
// by loop and re-run time can be told from first-pass time.
static int g_pick;
static int64_t g_unbalanced;  // enter/exit bookkeeping errors.

// Repetition counter: open-addressed table of hashed trials (position, bsize,
// refs, mvs, precision, flags, signalling rate, rdmult).
#define RD_PROF_REP_BITS 24
#define RD_PROF_REP_SIZE (1 << RD_PROF_REP_BITS)
#define RD_PROF_REP_MASK (RD_PROF_REP_SIZE - 1)
#define RD_PROF_REP_PROBE 8
static uint64_t *g_rep_key;
static uint32_t *g_rep_cnt;
static uint8_t *g_rep_used;
static int64_t g_rep_trials;
static int64_t g_rep_distinct;
static int64_t g_rep_repeated;   // keys evaluated more than once
static int64_t g_rep_redundant;  // extra evaluations of those keys
static int64_t g_rep_overflow;
static int64_t g_rep_trials_by_cls[RD_PROF_CLASSES];
static int64_t g_rep_redundant_by_cls[RD_PROF_CLASSES];

// Own time of a step at one block size: its inclusive time at that size minus
// the time its direct children spent under it at that size.
static double rd_prof_own_us(int step, int bsize) {
  double own = g_bsize_us[step][bsize];
  for (int j = 0; j < RD_PROF_STEPS; ++j)
    own -= g_child_b_us[step][j][bsize];
  return own;
}

static int rd_prof_bsize_wh(int w, int h) {
  for (int b = 0; b < BLOCK_SIZES_ALL; ++b) {
    if (block_size_wide[b] == w && block_size_high[b] == h) return b;
  }
  return -1;
}

static void rd_prof_report(void) {
  const double part_ms = g_us[RD_PROF_SB] / 1000.0;
  fprintf(stderr,
          "\nrd_prof: mode-evaluation sub-step profile (AV2_RD_PROF=1)\n");
  fprintf(stderr,
          "rd_prof: partition time %.1f ms over %lld partition blocks "
          "(%lld mode trials logged for repetition)\n",
          part_ms, (long long)g_blocks, (long long)g_rep_trials);
  fprintf(stderr,
          "rd_prof: enter/exit bookkeeping errors %lld, intervals still open "
          "at exit %d\n",
          (long long)g_unbalanced, g_depth);
  fprintf(stderr,
          "rd_prof: times inclusive (a step contains the steps nested under "
          "it); own = inclusive - direct children; dup ms = time of trials "
          "that repeated an earlier identical trial\n");
  fprintf(stderr,
          "rd_prof: %-36s %10s %10s %7s %10s %9s %9s\n", "step", "calls",
          "incl ms", "%part", "own ms", "us/call", "dup ms");
  for (int i = 0; i < RD_PROF_STEPS; ++i) {
    if (g_calls[i] == 0) continue;
    double child = 0.0;
    for (int j = 0; j < RD_PROF_STEPS; ++j) child += g_child_us[i][j];
    const double own = g_us[i] - child;
    fprintf(stderr,
            "rd_prof: %-36s %10lld %10.1f %7.1f %10.1f %9.2f %9.1f\n",
            rd_prof_name[i], (long long)g_calls[i], g_us[i] / 1000.0,
            part_ms > 0 ? 100.0 * g_us[i] / 1000.0 / part_ms : 0.0,
            own / 1000.0, g_us[i] / (double)g_calls[i], g_dup_us[i] / 1000.0);
  }

  fprintf(stderr,
          "rd_prof: per mode class, inclusive ms (calls); a step entered "
          "before any trial class is known shows 0\n");
  fprintf(stderr, "rd_prof: %-36s", "step");
  for (int c = 0; c < RD_PROF_CLASSES; ++c)
    fprintf(stderr, " %18s", rd_prof_class_name[c]);
  fprintf(stderr, "\n");
  for (int i = 0; i < RD_PROF_STEPS; ++i) {
    if (g_calls[i] == 0) continue;
    fprintf(stderr, "rd_prof: %-36s", rd_prof_name[i]);
    for (int c = 0; c < RD_PROF_CLASSES; ++c)
      fprintf(stderr, " %8.1f (%8lld)", g_class_us[i][c] / 1000.0,
              (long long)g_class_calls[i][c]);
    fprintf(stderr, "\n");
  }

  int sizes[BLOCK_SIZES_ALL];
  int num_sizes = 0;
  for (int b = 0; b < BLOCK_SIZES_ALL; ++b) {
    if (g_blocks_by_bsize[b] > 0) sizes[num_sizes++] = b;
  }
  fprintf(stderr, "rd_prof: per block size, inclusive ms (calls)\n");
  fprintf(stderr, "rd_prof: %-36s", "blocks evaluated");
  for (int k = 0; k < num_sizes; ++k)
    fprintf(stderr, " %15lld", (long long)g_blocks_by_bsize[sizes[k]]);
  fprintf(stderr, "\n");
  fprintf(stderr, "rd_prof: %-36s", "  (block width x height)");
  for (int k = 0; k < num_sizes; ++k) {
    char buf[16];
    snprintf(buf, sizeof(buf), "%dx%d", block_size_wide[sizes[k]],
             block_size_high[sizes[k]]);
    fprintf(stderr, " %15s", buf);
  }
  fprintf(stderr, "\n");
  for (int i = 0; i < RD_PROF_STEPS; ++i) {
    if (g_calls[i] == 0) continue;
    fprintf(stderr, "rd_prof: %-36s", rd_prof_name[i]);
    for (int k = 0; k < num_sizes; ++k) {
      const int b = sizes[k];
      fprintf(stderr, " %8.1f (%4lld)", g_bsize_us[i][b] / 1000.0,
              (long long)g_bsize_calls[i][b]);
    }
    fprintf(stderr, "\n");
  }

  fprintf(stderr,
          "rd_prof: warmstart re-run split by block size: pick = first "
          "av2_rd_pick_inter_mode_sb entry, rerun = second entry for the same "
          "pick_sb_modes block\n");
  fprintf(stderr,
          "rd_prof: %-10s %8s %8s %8s %7s %10s %10s %10s %10s %9s %9s %8s "
          "%10s %10s\n",
          "size", "blocks", "pick", "rerun", "rerun%", "pick ms", "pick own",
          "rerun ms", "rerun own", "int-tri", "re-tri", "tri/blk", "us/tri",
          "re us/tri");
  for (int k = 0; k < num_sizes; ++k) {
    const int b = sizes[k];
    char buf[16];
    snprintf(buf, sizeof(buf), "%dx%d", block_size_wide[b],
             block_size_high[b]);
    const int64_t blocks = g_blocks_by_bsize[b];
    const int64_t pick = g_bsize_calls[RD_PROF_PICK_INTER][b];
    const int64_t rerun = g_bsize_calls[RD_PROF_PICK_RERUN][b];
    const int64_t tri = g_trial_pass_total[1][b];
    const int64_t re_tri = g_trial_pass_total[2][b];
    fprintf(stderr,
            "rd_prof: %-10s %8lld %8lld %8lld %6.1f%% %10.1f %10.1f %10.1f "
            "%10.1f %9lld %9lld %8.1f %10.2f %10.2f\n",
            buf, (long long)blocks, (long long)pick, (long long)rerun,
            pick > 0 ? 100.0 * rerun / pick : 0.0,
            g_bsize_us[RD_PROF_PICK_INTER][b] / 1000.0,
            rd_prof_own_us(RD_PROF_PICK_INTER, b) / 1000.0,
            g_bsize_us[RD_PROF_PICK_RERUN][b] / 1000.0,
            rd_prof_own_us(RD_PROF_PICK_RERUN, b) / 1000.0, (long long)tri,
            (long long)re_tri, blocks > 0 ? (double)tri / blocks : 0.0,
            tri > 0 ? g_bsize_us[RD_PROF_PICK_INTER][b] / (double)tri : 0.0,
            re_tri > 0 ? g_bsize_us[RD_PROF_PICK_RERUN][b] / (double)re_tri
                       : 0.0);
  }

  fprintf(stderr,
          "rd_prof: trials by mode class per block size, first inter pick / "
          "re-run / intra pick\n");
  fprintf(stderr, "rd_prof: %-10s", "size");
  for (int c = 0; c < RD_PROF_CLASSES; ++c)
    fprintf(stderr, " %-23s", rd_prof_class_name[c]);
  fprintf(stderr, "\n");
  for (int k = 0; k < num_sizes; ++k) {
    const int b = sizes[k];
    char buf[16];
    snprintf(buf, sizeof(buf), "%dx%d", block_size_wide[b],
             block_size_high[b]);
    fprintf(stderr, "rd_prof: %-10s", buf);
    for (int c = 0; c < RD_PROF_CLASSES; ++c)
      fprintf(stderr, " %7lld/%-7lld/%-7lld", (long long)g_trial_pass[1][b][c],
              (long long)g_trial_pass[2][b][c],
              (long long)g_trial_pass[3][b][c]);
    fprintf(stderr, "\n");
  }

  static const int focus_steps[] = {
    RD_PROF_PICK_INTER, RD_PROF_PICK_RERUN, RD_PROF_IHANDLE, RD_PROF_IEVAL,
    RD_PROF_IPRED,      RD_PROF_IMM,        RD_PROF_ITX,     RD_PROF_ISKIP,
    RD_PROF_AISRCH,     RD_PROF_PICK_INTRA, RD_PROF_ASBY,    RD_PROF_AUV,
  };
  static const int focus_sizes[][2] = { { 128, 128 }, { 64, 64 }, { 32, 32 } };
  for (int s = 0; s < 3; ++s) {
    const int b = rd_prof_bsize_wh(focus_sizes[s][0], focus_sizes[s][1]);
    if (b < 0 || g_blocks_by_bsize[b] == 0) continue;
    fprintf(stderr,
            "rd_prof: %dx%d mode-search pass split, inclusive ms (calls), "
            "first / re-run\n",
            focus_sizes[s][0], focus_sizes[s][1]);
    fprintf(stderr, "rd_prof: %-36s %14s %14s %8s\n", "step", "first",
            "rerun", "rerun%");
    for (int f = 0; f < (int)(sizeof(focus_steps) / sizeof(focus_steps[0]));
         ++f) {
      const int i = focus_steps[f];
      const double u0 = g_pass_us[0][i][b];
      const double u1 = g_pass_us[1][i][b];
      if (g_pass_calls[0][i][b] == 0 && g_pass_calls[1][i][b] == 0) continue;
      fprintf(stderr, "rd_prof: %-36s %8.1f (%5lld) %8.1f (%5lld) %7.1f%%\n",
              rd_prof_name[i], u0 / 1000.0,
              (long long)g_pass_calls[0][i][b], u1 / 1000.0,
              (long long)g_pass_calls[1][i][b],
              u0 + u1 > 0 ? 100.0 * u1 / (u0 + u1) : 0.0);
    }
  }

  fprintf(stderr,
          "rd_prof: repetition: trials %lld, distinct %lld, evaluated more "
          "than once %lld, redundant evaluations %lld (%.1f%% of trials)\n",
          (long long)g_rep_trials, (long long)g_rep_distinct,
          (long long)g_rep_repeated, (long long)g_rep_redundant,
          g_rep_trials > 0 ? 100.0 * g_rep_redundant / g_rep_trials : 0.0);
  if (g_rep_overflow)
    fprintf(stderr, "rd_prof: repetition table overflow %lld probes dropped\n",
            (long long)g_rep_overflow);
  for (int c = 0; c < RD_PROF_CLASSES; ++c) {
    fprintf(stderr,
            "rd_prof: repetition %-16s trials %9lld  redundant %9lld "
            "(%5.1f%%)\n",
            rd_prof_class_name[c], (long long)g_rep_trials_by_cls[c],
            (long long)g_rep_redundant_by_cls[c],
            g_rep_trials_by_cls[c] > 0
                ? 100.0 * g_rep_redundant_by_cls[c] / g_rep_trials_by_cls[c]
                : 0.0);
  }
}

void avm_rd_prof_start(void) {
  if (avm_rd_prof_on >= 0) return;
  avm_rd_prof_on = getenv("AV2_RD_PROF") != NULL;
  if (!avm_rd_prof_on) return;
  g_rep_key = (uint64_t *)calloc(RD_PROF_REP_SIZE, sizeof(*g_rep_key));
  g_rep_cnt = (uint32_t *)calloc(RD_PROF_REP_SIZE, sizeof(*g_rep_cnt));
  g_rep_used = (uint8_t *)calloc(RD_PROF_REP_SIZE, sizeof(*g_rep_used));
  if (!g_rep_key || !g_rep_cnt || !g_rep_used) {
    free(g_rep_key);
    free(g_rep_cnt);
    free(g_rep_used);
    g_rep_key = NULL;
    g_rep_cnt = NULL;
    g_rep_used = NULL;
  }
  atexit(rd_prof_report);
}

void avm_rd_prof_enter(int step, int cls, int bsize) {
  if (g_depth >= RD_PROF_MAX_DEPTH) {
    g_unbalanced++;
    return;
  }
  g_step_stack[g_depth] = step;
  g_dup_stack[g_depth] = 0;
  g_cls_stack[g_depth] = g_cls;
  g_bsize_stack[g_depth] = g_bsize;
  g_pick_stack[g_depth] = g_pick;
  if (step == RD_PROF_PICK_INTER) g_pick = 1;
  else if (step == RD_PROF_PICK_RERUN) g_pick = 2;
  else if (step == RD_PROF_PICK_INTRA) g_pick = 3;
  if (cls >= 0) g_cls = cls;
  if (bsize >= 0) g_bsize = bsize;
  avm_usec_timer_start(&g_timer_stack[g_depth]);
  g_depth++;
}

void avm_rd_prof_exit(int step) {
  if (g_depth <= 0 || g_step_stack[g_depth - 1] != step) {
    g_unbalanced++;
    return;
  }
  --g_depth;
  avm_usec_timer_mark(&g_timer_stack[g_depth]);
  const double elapsed =
      (double)avm_usec_timer_elapsed(&g_timer_stack[g_depth]);
  g_us[step] += elapsed;
  g_calls[step]++;
  if (g_cls >= 0 && g_cls < RD_PROF_CLASSES) {
    g_class_us[step][g_cls] += elapsed;
    g_class_calls[step][g_cls]++;
  }
  if (g_bsize >= 0 && g_bsize < BLOCK_SIZES_ALL) {
    g_bsize_us[step][g_bsize] += elapsed;
    g_bsize_calls[step][g_bsize]++;
    const int pass = g_pick == 2 ? 1 : 0;
    g_pass_us[pass][step][g_bsize] += elapsed;
    g_pass_calls[pass][step][g_bsize]++;
  }
  if (g_dup_stack[g_depth]) {
    g_dup_us[step] += elapsed;
    g_dup_calls[step]++;
  }
  if (g_depth > 0) {
    const int parent = g_step_stack[g_depth - 1];
    g_child_us[parent][step] += elapsed;
    g_child_calls[parent][step]++;
    if (g_bsize >= 0 && g_bsize < BLOCK_SIZES_ALL)
      g_child_b_us[parent][step][g_bsize] += elapsed;
  }
  g_cls = g_cls_stack[g_depth];
  g_bsize = g_bsize_stack[g_depth];
  g_pick = g_pick_stack[g_depth];
}

void avm_rd_prof_block(int mi_row, int mi_col, int bsize) {
  (void)mi_row;
  (void)mi_col;
  g_blocks++;
  if (bsize >= 0 && bsize < BLOCK_SIZES_ALL) g_blocks_by_bsize[bsize]++;
}

int avm_rd_prof_class(int mode, int is_comp_pred, int skip_mode,
                      int motion_mode) {
  if (mode < 0) return RD_PROF_CLASS_INTRA;
  if (mode == WARPMV || mode == WARP_NEWMV || motion_mode == WARP_DELTA ||
      motion_mode == WARP_CAUSAL)
    return RD_PROF_CLASS_WARPMV;
  if (skip_mode) return RD_PROF_CLASS_SKIP_NEARM;
  if (is_comp_pred) return RD_PROF_CLASS_COMPOUND;
  if (mode == NEARMV || mode == NEAR_NEARMV || mode == NEAR_NEWMV ||
      mode == NEW_NEARMV || mode == NEAR_NEARMV_OPTFLOW ||
      mode == NEAR_NEWMV_OPTFLOW || mode == NEW_NEARMV_OPTFLOW)
    return RD_PROF_CLASS_SKIP_NEARM;
  return RD_PROF_CLASS_SINGLE;
}

static uint64_t rd_prof_mix(uint64_t h, uint32_t v) {
  h ^= (uint64_t)v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
  return h * 0xff51afd7ed558ccdull;
}

void avm_rd_prof_trial(int mi_row, int mi_col, int bsize, int mode, int rf0,
                       int rf1, int mv0, int mv1, int precision, int flags,
                       int rate, int rdmult) {
  const int cls = g_cls >= 0 && g_cls < RD_PROF_CLASSES ? g_cls
                                                        : RD_PROF_CLASS_SINGLE;
  g_rep_trials++;
  g_rep_trials_by_cls[cls]++;
  if (g_bsize >= 0 && g_bsize < BLOCK_SIZES_ALL) {
    const int pick = g_pick >= 0 && g_pick < 4 ? g_pick : 0;
    g_trial_pass[pick][g_bsize][cls]++;
    g_trial_pass_total[pick][g_bsize]++;
  }
  if (!g_rep_key) return;

  uint64_t h = 0xcbf29ce484222325ull;
  h = rd_prof_mix(h, (uint32_t)mi_row);
  h = rd_prof_mix(h, (uint32_t)mi_col);
  h = rd_prof_mix(h, (uint32_t)bsize);
  h = rd_prof_mix(h, (uint32_t)mode);
  h = rd_prof_mix(h, (uint32_t)rf0);
  h = rd_prof_mix(h, (uint32_t)rf1);
  h = rd_prof_mix(h, (uint32_t)mv0);
  h = rd_prof_mix(h, (uint32_t)mv1);
  h = rd_prof_mix(h, (uint32_t)precision);
  h = rd_prof_mix(h, (uint32_t)flags);
  h = rd_prof_mix(h, (uint32_t)rate);
  h = rd_prof_mix(h, (uint32_t)rdmult);
  if (h == 0) h = 1;  // 0 marks an empty slot.

  uint32_t idx = (uint32_t)(h >> 40) & RD_PROF_REP_MASK;
  for (int probe = 0; probe < RD_PROF_REP_PROBE; ++probe) {
    const uint32_t slot = (idx + probe) & RD_PROF_REP_MASK;
    if (!g_rep_used[slot]) {
      g_rep_used[slot] = 1;
      g_rep_key[slot] = h;
      g_rep_cnt[slot] = 1;
      g_rep_distinct++;
      return;
    }
    if (g_rep_key[slot] == h) {
      if (g_rep_cnt[slot] == 1) g_rep_repeated++;
      g_rep_cnt[slot]++;
      g_rep_redundant++;
      g_rep_redundant_by_cls[cls]++;
      // Flag the enclosing trial step so its time is booked as a repeat. Only
      // the steps that own exactly one trial can be attributed this way; the
      // intra-frame y mode loop is counted but not timed per trial.
      if (g_depth > 0 && (g_step_stack[g_depth - 1] == RD_PROF_IEVAL ||
                          g_step_stack[g_depth - 1] == RD_PROF_AHANDLE))
        g_dup_stack[g_depth - 1] = 1;
      return;
    }
  }
  g_rep_overflow++;
}
