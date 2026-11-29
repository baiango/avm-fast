/*
 * Copyright (c) 2025, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2-Clause License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 2-Clause
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

/* AV2_IPRED_PROF=1: per-128x128-pick breakdown of av2_enc_build_inter_predictor
 * and of the av2_make_inter_predictor convolutions it issues. See
 * ipred_prof.h. Everything is off unless the environment variable is set. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "av2/common/blockd.h"
#include "av2/common/reconinter.h"
#include "av2/common/scale.h"
#include "av2/common/ipred_prof.h"

#define IPRED_PROF_MAX_DEPTH 64
#define IPRED_PROF_MAX_BUILD_CLASSES 256
#define IPRED_PROF_MAX_PRED_CLASSES 512

typedef struct ipred_build_class {
  int bw, bh;      /* block size argument of av2_enc_build_inter_predictor */
  int plane_from, plane_to;
  int is_compound;
  int mode;        /* 0 translation, 1 warp, 2 other */
  long calls;
  long convs;      /* convolutions issued inside these build calls */
  double us;
} ipred_build_class;

typedef struct ipred_pred_class {
  int plane;       /* 0 Y, 1 U, 2 V */
  int mode;        /* 0 translation, 1 warp, 2 other */
  int pass;        /* 0 single, 1 compound pass 1, 2 compound pass 2 */
  int parent;      /* 1 whole plane block, 0 OPFL/compound sub-block */
  int bw, bh;
  int taps8;       /* both axes are 8-tap */
  int scaled;
  long calls;
  double us;
} ipred_pred_class;

typedef struct ipred_build_frame {
  int key;
  double t0;
  long conv0;
} ipred_build_frame;

typedef struct ipred_pred_frame {
  int key;
  double t0;
} ipred_pred_frame;

static int g_state; /* 0 uninitialised, 1 off, 2 on */
static ipred_build_class g_build[IPRED_PROF_MAX_BUILD_CLASSES];
static int g_nbuild;
static ipred_pred_class g_pred[IPRED_PROF_MAX_PRED_CLASSES];
static int g_npred;
static long g_picks;
static long g_build_calls;
static double g_build_us;
static long g_conv_calls;
static double g_conv_us;
static long g_overflow_build;
static long g_overflow_pred;

static __thread int t_pick_depth;
static __thread int t_build_depth;
static __thread long t_conv_seq;
static __thread ipred_build_frame t_build[IPRED_PROF_MAX_DEPTH];
static __thread ipred_pred_frame t_pred[IPRED_PROF_MAX_DEPTH];
/* Repeated predictions of the same class hit this cache before the class
 * table scan, which keeps the probe cost off the small-block classes. */
static __thread int t_last_build_key = -1;
static __thread int t_last_pred_key = -1;

void ipred_prof_report(void);

static double ipred_now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static int ipred_prof_on(void) {
  if (g_state) return g_state == 2;
  g_state = 1;
  const char *on = getenv("AV2_IPRED_PROF");
  if (!on || !*on || !strcmp(on, "0")) return 0;
  g_state = 2;
  atexit(ipred_prof_report);
  return 1;
}

static int ipred_find_build(int bw, int bh, int pf, int pt, int comp,
                            int mode) {
  for (int i = 0; i < g_nbuild; ++i) {
    ipred_build_class *c = &g_build[i];
    if (c->bw == bw && c->bh == bh && c->plane_from == pf &&
        c->plane_to == pt && c->is_compound == comp && c->mode == mode)
      return i;
  }
  if (g_nbuild >= IPRED_PROF_MAX_BUILD_CLASSES) return -1;
  ipred_build_class *c = &g_build[g_nbuild];
  memset(c, 0, sizeof(*c));
  c->bw = bw;
  c->bh = bh;
  c->plane_from = pf;
  c->plane_to = pt;
  c->is_compound = comp;
  c->mode = mode;
  return g_nbuild++;
}

static int ipred_find_pred(int plane, int mode, int pass, int parent, int bw,
                           int bh, int taps8, int scaled) {
  for (int i = 0; i < g_npred; ++i) {
    ipred_pred_class *c = &g_pred[i];
    if (c->plane == plane && c->mode == mode && c->pass == pass &&
        c->parent == parent && c->bw == bw && c->bh == bh &&
        c->taps8 == taps8 && c->scaled == scaled)
      return i;
  }
  if (g_npred >= IPRED_PROF_MAX_PRED_CLASSES) return -1;
  ipred_pred_class *c = &g_pred[g_npred];
  memset(c, 0, sizeof(*c));
  c->plane = plane;
  c->mode = mode;
  c->pass = pass;
  c->parent = parent;
  c->bw = bw;
  c->bh = bh;
  c->taps8 = taps8;
  c->scaled = scaled;
  return g_npred++;
}

void avm_ipred_prof_pick_begin(int bsize) {
  if (!ipred_prof_on()) return;
  if (bsize != BLOCK_128X128) return;
  ++t_pick_depth;
}

void avm_ipred_prof_pick_end(int bsize) {
  if (!ipred_prof_on()) return;
  if (bsize != BLOCK_128X128) return;
  if (t_pick_depth > 0) --t_pick_depth;
  if (t_pick_depth == 0) ++g_picks;
}

int avm_ipred_prof_build_begin(int bsize, int plane_from, int plane_to,
                               int is_compound, int is_warp) {
  if (!ipred_prof_on() || t_pick_depth == 0) return 0;
  if (t_build_depth >= IPRED_PROF_MAX_DEPTH) return 0;
  const int m = is_warp ? 1 : 0;
  const int bw = bsize >= 0 && bsize < BLOCK_SIZES_ALL
                     ? block_size_wide[bsize]
                     : -1;
  const int bh = bsize >= 0 && bsize < BLOCK_SIZES_ALL
                     ? block_size_high[bsize]
                     : -1;
  int key = t_last_build_key;
  if (key < 0 || key >= g_nbuild || g_build[key].bw != bw ||
      g_build[key].bh != bh || g_build[key].plane_from != plane_from ||
      g_build[key].plane_to != plane_to ||
      g_build[key].is_compound != is_compound || g_build[key].mode != m) {
    key = ipred_find_build(bw, bh, plane_from, plane_to, is_compound, m);
    t_last_build_key = key;
  }
  ipred_build_frame *f = &t_build[t_build_depth];
  f->key = key; /* -1 drops the class but timing still shows in the total */
  f->conv0 = t_conv_seq;
  f->t0 = ipred_now_us();
  ++t_build_depth;
  return 1;
}

void avm_ipred_prof_build_end(int on) {
  if (!on || t_build_depth <= 0) return;
  --t_build_depth;
  const ipred_build_frame *f = &t_build[t_build_depth];
  const double us = ipred_now_us() - f->t0;
  const long convs = t_conv_seq - f->conv0;
  g_build_calls++;
  g_build_us += us;
  if (f->key >= 0 && f->key < g_nbuild) {
    g_build[f->key].calls++;
    g_build[f->key].convs += convs;
    g_build[f->key].us += us;
  } else {
    g_overflow_build++;
  }
}

int avm_ipred_prof_pred_begin(const InterPredParams *p) {
  if (!ipred_prof_on()) return 0;
  if (t_pick_depth == 0 || t_build_depth == 0 || !p) return 0;
  if (t_build_depth >= IPRED_PROF_MAX_DEPTH) return 0;
  const int plane = p->conv_params.plane;
  const int m = p->mode == TRANSLATION_PRED
                    ? 0
                    : (p->mode == WARP_PRED ? 1 : 2);
  int pass = 0;
  if (p->conv_params.is_compound)
    pass = p->conv_params.do_average ? 2 : 1;
  const int parent = p->block_width == p->orig_block_width &&
                     p->block_height == p->orig_block_height;
  const int taps8 = p->interp_filter_params[0] &&
                    p->interp_filter_params[0]->taps == 8 &&
                    p->interp_filter_params[1] &&
                    p->interp_filter_params[1]->taps == 8;
  const int scaled =
      p->scale_factors && av2_is_scaled(p->scale_factors);
  int key = t_last_pred_key;
  if (key < 0 || key >= g_npred || g_pred[key].plane != plane ||
      g_pred[key].mode != m || g_pred[key].pass != pass ||
      g_pred[key].parent != parent || g_pred[key].bw != p->block_width ||
      g_pred[key].bh != p->block_height || g_pred[key].taps8 != taps8 ||
      g_pred[key].scaled != scaled) {
    key = ipred_find_pred(plane, m, pass, parent, p->block_width,
                          p->block_height, taps8, scaled);
    t_last_pred_key = key;
  }
  ipred_pred_frame *f = &t_pred[t_build_depth];
  f->key = key;
  f->t0 = ipred_now_us();
  ++t_conv_seq;
  return 1;
}

void avm_ipred_prof_pred_end(int on) {
  if (!on || t_build_depth <= 0) return;
  const ipred_pred_frame *f = &t_pred[t_build_depth];
  const double us = ipred_now_us() - f->t0;
  g_conv_calls++;
  g_conv_us += us;
  if (f->key >= 0 && f->key < g_npred) {
    g_pred[f->key].calls++;
    g_pred[f->key].us += us;
  } else {
    g_overflow_pred++;
  }
}

static const char *ipred_plane_name(int plane) {
  return plane == 0 ? "Y" : (plane == 1 ? "U" : "V");
}

static const char *ipred_mode_name(int mode) {
  return mode == 0 ? "translation" : (mode == 1 ? "warp" : "other");
}

static const char *ipred_pass_name(int pass) {
  return pass == 0 ? "single" : (pass == 1 ? "comp p1" : "comp p2");
}

static int ipred_cmp_build(const void *a, const void *b) {
  const ipred_build_class *ca = (const ipred_build_class *)a;
  const ipred_build_class *cb = (const ipred_build_class *)b;
  if (ca->calls != cb->calls) return ca->calls < cb->calls ? 1 : -1;
  return 0;
}

static int ipred_cmp_pred(const void *a, const void *b) {
  const ipred_pred_class *ca = (const ipred_pred_class *)a;
  const ipred_pred_class *cb = (const ipred_pred_class *)b;
  if (ca->calls != cb->calls) return ca->calls < cb->calls ? 1 : -1;
  return 0;
}

void ipred_prof_report(void) {
  if (!g_state) return;
  const double picks = g_picks > 0 ? (double)g_picks : 0.0;
  fprintf(stderr,
          "\nipred_prof: 128x128 pick inter prediction breakdown "
          "(AV2_IPRED_PROF=1)\n");
  fprintf(stderr,
          "ipred_prof: %ld picks, %ld build calls (%.1f/pick), %ld convolve "
          "calls (%.1f/pick)\n",
          g_picks, g_build_calls, picks ? g_build_calls / picks : 0.0,
          g_conv_calls, picks ? g_conv_calls / picks : 0.0);
  fprintf(stderr,
          "ipred_prof: build %.1f ms (%.2f us/call), convolve %.1f ms "
          "(%.2f us/call)\n",
          g_build_us / 1000.0,
          g_build_calls ? g_build_us / g_build_calls : 0.0, g_conv_us / 1000.0,
          g_conv_calls ? g_conv_us / g_conv_calls : 0.0);
  if (g_overflow_build || g_overflow_pred)
    fprintf(stderr,
            "ipred_prof: class table overflow build %ld pred %ld "
            "(totals unaffected)\n",
            g_overflow_build, g_overflow_pred);

  ipred_build_class sorted[IPRED_PROF_MAX_BUILD_CLASSES];
  memcpy(sorted, g_build, sizeof(sorted));
  qsort(sorted, (size_t)g_nbuild, sizeof(sorted[0]), ipred_cmp_build);
  fprintf(stderr,
          "ipred_prof: av2_enc_build_inter_predictor calls by class\n");
  fprintf(stderr,
          "ipred_prof: %-10s %5s %5s %-11s %-11s %6s %6s %10s %10s %8s %9s\n",
          "bsize", "w", "h", "plane_from", "plane_to", "comp", "mode", "calls",
          "calls/pick", "conv/call", "us/call");
  for (int i = 0; i < g_nbuild; ++i) {
    const ipred_build_class *c = &sorted[i];
    if (!c->calls) continue;
    char bs[16];
    if (c->bw > 0)
      snprintf(bs, sizeof(bs), "%dx%d", c->bw, c->bh);
    else
      snprintf(bs, sizeof(bs), "?");
    fprintf(stderr,
            "ipred_prof: %-10s %5d %5d %-11d %-11d %6d %6s %10ld %10.1f "
            "%8.2f %9.2f\n",
            bs, c->bw, c->bh, c->plane_from, c->plane_to, c->is_compound,
            ipred_mode_name(c->mode), c->calls,
            picks ? c->calls / picks : 0.0,
            c->calls ? (double)c->convs / c->calls : 0.0,
            c->calls ? c->us / c->calls : 0.0);
  }

  ipred_pred_class psorted[IPRED_PROF_MAX_PRED_CLASSES];
  memcpy(psorted, g_pred, sizeof(psorted));
  qsort(psorted, (size_t)g_npred, sizeof(psorted[0]), ipred_cmp_pred);
  fprintf(stderr,
          "ipred_prof: av2_make_inter_predictor convolve calls by class\n");
  fprintf(stderr,
          "ipred_prof: %-3s %-11s %-7s %-8s %-9s %-9s %4s %10s %10s %8s %9s\n",
          "pl", "mode", "pass", "block", "size", "taps", "scl", "calls",
          "calls/pick", "ms/pick", "us/call");
  for (int i = 0; i < g_npred; ++i) {
    const ipred_pred_class *c = &psorted[i];
    if (!c->calls) continue;
    char sz[16];
    snprintf(sz, sizeof(sz), "%dx%d", c->bw, c->bh);
    fprintf(stderr,
            "ipred_prof: %-3s %-11s %-7s %-8s %-9s %-9s %4d %10ld %10.1f "
            "%8.3f %9.2f\n",
            ipred_plane_name(c->plane), ipred_mode_name(c->mode),
            ipred_pass_name(c->pass), c->parent ? "parent" : "sub", sz,
            c->taps8 ? "8x8" : "other", c->scaled, c->calls,
            picks ? c->calls / picks : 0.0,
            picks ? c->us / 1000.0 / picks : 0.0,
            c->calls ? c->us / c->calls : 0.0);
  }
}
