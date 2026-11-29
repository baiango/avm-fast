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

/* AV2_GPU_QUEUE=1: the full-pel search queue, moved out of
 * av2/encoder/mcomp.c so the port's patch on that upstream file is its call
 * site only. Everything here is the ported code unchanged; mcomp.c still owns
 * the search itself (diamond_search_sad()). */

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "avm_gpu/cuda/queue_enc.h"

#if defined(AVM_GPU_HOOKS)

/* AV2_GPU_QUEUE=1: the full-pel trajectory is a batched SAD-only ladder on both
 * sides - the device queue (avm_gpu_hook_search_queue) or the CPU replica
 * below when the queue declines. Selection ignores the RD term, so the stream
 * differs from a default encode; CPU and GPU must agree exactly.
 *
 * Span convention, from get_buf_from_fullmv(): a full-pel mv is an offset in
 * samples from ref->buf, so the queue's span is ref->buf shifted by
 * mv_limits->row_min, rows bounded by the limits and cols by the stride -
 * every address the kernel forms is inside a row it can prove. */
/* ---- exact memo for the queue (opt-in: AV2_GPU_QUEUE_MEMO=1) ----------- */
#define GPU_QMEMO_BITS 14
#define GPU_QMEMO_N (1 << GPU_QMEMO_BITS)
typedef struct {
  const uint16_t *src, *ref;
  int bsize, row, col, ref8r, ref8c, lo_r, hi_r, lo_c, hi_c, steps;
  uint64_t ladder, sig, csig;
  avm_gpu_queue_result res;
  int valid;
  int from_prefetch; /* stored by avm_gpu_queue_prefetch_refs() */
} gpu_qmemo_entry;
static gpu_qmemo_entry g_qmemo[GPU_QMEMO_N];
static pthread_mutex_t g_qmemo_lock = PTHREAD_MUTEX_INITIALIZER;
static unsigned long g_qmemo_hits, g_qmemo_miss;
static void gpu_qmemo_report(void) {
  const unsigned long n = g_qmemo_hits + g_qmemo_miss;
  if (!n) return;
  fprintf(stderr, "avm_gpu: queue memo: %lu lookups, %lu hits (%.1f%%)\n", n,
          g_qmemo_hits, 100.0 * (double)g_qmemo_hits / (double)n);
}
/* One switch for both the lookups in diamond_search_sad() and the prefetch
 * below: an answer stored by the prefetch is only ever read here. */
static int gpu_qmemo_on(void) {
  static int on = -1;
  if (on < 0) {
    const char *e = getenv("AV2_GPU_QUEUE_MEMO");
    on = (e && !strcmp(e, "1"));
    if (on) atexit(gpu_qmemo_report);
  }
  return on;
}
static uint64_t gpu_qmemo_hash(const gpu_qmemo_entry *k) {
  uint64_t h = (uint64_t)((uintptr_t)k->src >> 1) ^
               (uint64_t)((uintptr_t)k->ref >> 1) * 0x9e3779b97f4a7c15ull;
  const int v[10] = { k->bsize, k->row,  k->col,   k->ref8r, k->ref8c,
                      k->lo_r,  k->hi_r, k->lo_c,  k->hi_c,  k->steps };
  for (int i = 0; i < 10; i++)
    h = (h ^ (uint64_t)(unsigned)v[i]) * 0xc2b2ae3d27d4eb4full;
  h = (h ^ k->ladder) * 0x165667b19e3779f9ull;
  h = (h ^ k->sig) * 0x9e3779b97f4a7c15ull;
  h = (h ^ k->csig) * 0xc2b2ae3d27d4eb4full;
  return h ^ (h >> 29);
}
/* Source block samples plus 64 samples of the reference block at the start mv.
 * Only the start block is sampled on purpose: the full window reaches above and
 * left of the block and, in the first pass, outside the (downsampled) reference
 * buffer - ASan flagged exactly that read. The start block is inside the frame
 * by construction. */
static uint64_t gpu_qmemo_sig(const uint16_t *dense, int bw, int bh,
                              const uint16_t *ref, int ref_stride, int row0,
                              int col0) {
  uint64_t h = 0xcbf29ce484222325ull;
  const int n = bw * bh;
  for (int i = 0; i < n; i++) h = (h ^ dense[i]) * 0x100000001b3ull;
  for (int i = 0; i < 64; i++) {
    const int r = row0 + (i * 13) % bh;
    const int c = col0 + (i * 29) % bw;
    h = (h ^ ref[(size_t)r * ref_stride + c]) * 0x100000001b3ull;
  }
  return h;
}

/* AV2_GPU_QUEUE=1: the full-pel search is priced by the queue. Its trajectory
 * is diamond_search_sad()'s own (same sites, window, RD cost and stop rule), so
 * the stream is the CPU's; AV2_GPU_QUEUE_CPU=1 makes the queue decline and runs
 * the CPU mirror instead, which must give the same md5. */
/* What batch could an exact queue actually form? Count the full-pel searches
 * issued per 128x128 superblock (AV2_GPU_QUEUE_BATCH_STATS=1): the RD loop can
 * only be handed searches that belong to units it evaluates together, so this
 * is the ceiling on any dispatch. */
static unsigned long g_batch_searches, g_batch_done, g_batch_max, g_batch_hist[8];
static unsigned long g_batch_cur, g_batch_row = ~0ul, g_batch_col = ~0ul;
static void gpu_batch_report(void) {
  if (!g_batch_done) return;
  fprintf(stderr,
          "avm_gpu: batch ceiling: %lu superblocks, %lu searches, mean %.1f, "
          "max %lu, >=64 %lu, >=100 %lu\n",
          g_batch_done, g_batch_searches,
          (double)g_batch_searches / (double)g_batch_done, g_batch_max, g_batch_hist[4],
          g_batch_hist[5]);
}
static void gpu_batch_sb_add(const MACROBLOCKD *xd) {
  static int on = -1;
  if (on < 0) {
    on = getenv("AV2_GPU_QUEUE_BATCH_STATS") != NULL;
    if (on) atexit(gpu_batch_report);
  }
  if (!on || !xd) return;
  const unsigned long row = (unsigned long)xd->mi_row & ~31ul;
  const unsigned long col = (unsigned long)xd->mi_col & ~31ul;
  if (row != g_batch_row || col != g_batch_col) {
    if (g_batch_cur) {
      g_batch_done++;
      g_batch_searches += g_batch_cur;
      if (g_batch_cur > g_batch_max) g_batch_max = g_batch_cur;
      g_batch_hist[g_batch_cur >= 512 ? 7 : g_batch_cur >= 100 ? 5 : g_batch_cur >= 64 ? 4
                   : g_batch_cur >= 16 ? 3 : g_batch_cur >= 8 ? 2 : 1]++;
    }
    g_batch_cur = 0;
    g_batch_row = row;
    g_batch_col = col;
  }
  g_batch_cur++;
}

/* AV2_GPU_QUEUE_PROF=1: where a priced search's host time goes. The dispatch's
 * own wait is measured in the hook (AV2_GPU_QUEUE_STATS=1); this splits the
 * caller side into geometry, the dense source copy, the memo key (content
 * signature), the memo lookup and the hook call. */
#include <time.h>
static double gpu_prof_now(void) {
  struct timespec ts;
  timespec_get(&ts, TIME_UTC);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}
static struct {
  double geom, dense, key, memo, hook;
  unsigned long n;
  /* The CPU search's own time in a run where the queue is off: the cost the
   * queue has to beat. */
  double cpu;
  unsigned long cpu_n;
} g_prof;
static void gpu_prof_report(void) {
  if (g_prof.cpu_n)
    fprintf(stderr,
            "avm_gpu: cpu search: %lu calls, %.1f ms total, %.2f us/call\n",
            g_prof.cpu_n, g_prof.cpu / 1000.0,
            g_prof.cpu / (double)g_prof.cpu_n);
  if (!g_prof.n) return;
  fprintf(stderr,
          "avm_gpu: queue prof: %lu searches; per search geom %.2f us, dense "
          "%.2f us, key %.2f us, memo %.2f us, hook %.2f us\n",
          g_prof.n, g_prof.geom / g_prof.n, g_prof.dense / g_prof.n,
          g_prof.key / g_prof.n, g_prof.memo / g_prof.n,
          g_prof.hook / g_prof.n);
}
static int gpu_prof_on(void) {
  static int on = -1;
  if (on < 0) {
    on = getenv("AV2_GPU_QUEUE_PROF") != NULL;
    if (on) atexit(gpu_prof_report);
  }
  return on;
}

static int gpu_queue_on(void) {
  static int on = -1;
  if (on < 0) {
    const char *e = getenv("AV2_GPU_QUEUE");
    on = e && !strcmp(e, "1");
  }
  return on;
}


/* ---- M2: search queue ---------------------------------------------------
 * The queue prices full-pel diamond searches on the device. Its kernel is a
 * step-for-step replica of diamond_search_sad() below - same site table and
 * per-step candidate count, same mv window, same strict-< acceptance, same stop
 * rule, same second-best / num00 bookkeeping - and it compares
 * `sad + avm_gpu_queue_mvsad_err_cost()`, not raw SAD, so it selects exactly
 * what the CPU selects. gpu_sad_ladder() below is the CPU mirror of the same
 * loop, used when the queue declines; the two must agree bit-for-bit, and an
 * encode with AV2_GPU_QUEUE=1 must produce the CPU's stream.
 *
 * Coordinates: the reference plane (block position + mv), which keeps the span a
 * dispatch reads constant for a whole frame, so the reference stays resident.
 */
typedef struct gpu_queue_geom {
  int bw, bh;
  int row0, col0; /* the block's position inside the reference span */
  int limit_rows, limit_cols; /* pos-relative window bounds */
  int low_rows, low_cols;     /* pos-relative window origin */
  const uint16_t *span;
  const int *joint; /* shell-cost table, AVM_GPU_MV_JOINT_LEN ints */
  int sad_skip;     /* the encoder's downsampled SAD (ms_params->sdf == sdsf) */
  avm_gpu_mv_cost cost;
} gpu_queue_geom;

static unsigned long g_geom_ok, g_geom_fail;
static unsigned long g_geom_reason[8];
static void gpu_geom_report(void) {
  fprintf(stderr,
          "avm_gpu: queue geometry: %lu usable, %lu declined (plane %lu cost "
          "%lu intra %lu ibc %lu amvd %lu rowmin %lu colmin %lu colmax %lu)\n",
          g_geom_ok, g_geom_fail, g_geom_reason[0], g_geom_reason[1],
          g_geom_reason[2], g_geom_reason[3], g_geom_reason[4],
          g_geom_reason[5], g_geom_reason[6], g_geom_reason[7]);
}

static int gpu_queue_geometry(const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                              gpu_queue_geom *g) {
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const MACROBLOCKD *const xd = ms_params->xd;
  const MV_COST_PARAMS *const mp = &ms_params->mv_cost_params;
  static int dbg = -1;
  if (dbg < 0) {
    dbg = getenv("AV2_GPU_QUEUE_DEBUG") != NULL;
    if (dbg) atexit(gpu_geom_report);
  }
#define GEOM_FAIL(why)                                                         \
  do {                                                                         \
    if (dbg) {                                                                 \
      g_geom_fail++;                                                           \
      g_geom_reason[(why)]++;                                                  \
    }                                                                          \
    return 0;                                                                  \
  } while (0)
  if (!ref || !ref->buf || !xd || ref->stride <= 0) GEOM_FAIL(0);
  /* Adaptive-mvd and intrabc-style costs have their own tables; leave them to
   * the CPU. is_intra_mode matters too even when the cost is an mv cost: with
   * intrabc enabled for the frame the CPU search also rejects each site with
   * av2_is_dv_valid() (a coded-region and chroma test, not a box), and the
   * kernel does not model it. Those searches are the inter ones on a frame that
   * allows intrabc - measured at 257k of 387k on the 640x360 clip - so
   * replicating that predicate is the next increment, not a detail. */
  if (ms_params->is_intra_mode || mp->is_adaptive_mvd || mp->is_ibc_cost ||
      !mp->mv_costs) {
    GEOM_FAIL(1);
  }
  /* Compound candidates price a masked / averaged SAD, not sdf. */
  if (ms_params->ms_buffers.mask || ms_params->ms_buffers.second_pred)
    GEOM_FAIL(1);
  const int bw = block_size_wide[ms_params->bsize];
  const int bh = block_size_high[ms_params->bsize];
  if (bw <= 0 || bh <= 0) return 0;

  memset(&g->cost, 0, sizeof(g->cost));
  switch (mp->mv_cost_type) {
    case MV_COST_ENTROPY: g->cost.type = 1; break;
    case MV_COST_L1_LOWRES: g->cost.type = 2; break;
    case MV_COST_L1_MIDRES: g->cost.type = 3; break;
    case MV_COST_L1_HDRES: g->cost.type = 4; break;
    case MV_COST_NONE: g->cost.type = 0; break;
    default: return 0;
  }
  const MvCosts *const mvc = mp->mv_costs;
  const MvSubpelPrecision pb = mp->pb_mv_precision;
  /* The encoder may price blocks with the downsampled SAD; the queue has to
   * use the same one or its totals differ. */
  g->sad_skip = (ms_params->vfp && ms_params->sdf == ms_params->vfp->sdsf);
  g->cost.sadperbit = mvc->sadperbit;
  g->cost.lsb = MV_PRECISION_ONE_EIGHTH_PEL - pb;
  MV ref8 = { GET_MV_SUBPEL(mp->full_ref_mv.row),
              GET_MV_SUBPEL(mp->full_ref_mv.col) };
  lower_mv_precision(&ref8, pb);
  for (int i = 0; i <= MAX_COL_TRUNCATED_UNARY_VAL; i++)
    for (int j = 0; j <= MAX_COL_TRUNCATED_UNARY_VAL; j++)
      g->cost.colg[i * 3 + j] = mvc->col_mv_greater_flags_costs[pb][i][j];
  for (int i = 0; i < NUM_CTX_COL_MV_INDEX; i++)
    for (int j = 0; j < 2; j++)
      g->cost.coli[i * 2 + j] = mvc->col_mv_index_cost[pb][i][j];
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++)
      g->cost.sign[i * 2 + j] = mvc->nmv_sign_cost[i][j];
  g->joint = g->cost.type == 1 ? &mvc->nmv_joint_shell_cost[pb][0] : NULL;

  /* Frame-stable span and position: ref->buf is the block's place in the
   * reference frame, so removing the block's own offset leaves the same base
   * for every block of the frame. (buf0 is not usable here: the encoder leaves
   * it equal to buf.) */
  /* The mv window reaches above and left of the block, so the span is anchored
   * that far above the plane's visible origin - inside the frame border, and
   * still the same anchor for every block of the frame (the block offset
   * cancels), which is what keeps the reference resident. */
  const int margin_r = 256;
  const int margin_c = 32;
  const int bx = xd->mi_col * MI_SIZE;
  const int by = xd->mi_row * MI_SIZE;
  g->span = ref->buf - (size_t)(by + margin_r) * ref->stride - (bx + margin_c);
  g->bw = bw;
  g->bh = bh;
  g->row0 = by + margin_r;
  g->col0 = bx + margin_c;
  /* The kernel accepts a position when 0 <= row < limit_rows and 0 <= col <
   * limit_cols, which has to be exactly the encoder's mv window. */
  if (g->row0 + ms_params->mv_limits.row_min < 0) {
    if (dbg) {
      static int once;
      if (once++ < 4)
        fprintf(stderr,
                "avm_gpu: geom rowmin: by %d bx %d row %d..%d col %d..%d bh %d "
                "stride %d\n",
                g->row0, g->col0, ms_params->mv_limits.row_min,
                ms_params->mv_limits.row_max, ms_params->mv_limits.col_min,
                ms_params->mv_limits.col_max, g->bh, ref->stride);
    }
    GEOM_FAIL(5);
  }
  if (g->col0 + ms_params->mv_limits.col_min < 0) GEOM_FAIL(6);
  g->limit_rows = g->row0 + ms_params->mv_limits.row_max + 1;
  g->limit_cols = g->col0 + ms_params->mv_limits.col_max + 1;
  g->low_rows = g->row0 + ms_params->mv_limits.row_min;
  g->low_cols = g->col0 + ms_params->mv_limits.col_min;
  /* The kernel's positions are plane-absolute, so the reference mv is too. */
  g->cost.ref_row8 = ref8.row + g->row0 * 8;
  g->cost.ref_col8 = ref8.col + g->col0 * 8;
  if (g->limit_cols > ref->stride) GEOM_FAIL(7);
#undef GEOM_FAIL
  if (dbg) g_geom_ok++;
  return 1;
}

/* diamond_search_sad()'s site table for `steps` steps, in search-site mv units
 * scaled to the encoder's precision: [step][AVM_GPU_Q_STEP_MAX][2] ints.
 * Returns 0 when a step has more candidates than the table holds. */
static int gpu_queue_fill_sites(const search_site_config *cfg, int steps,
                                int prec_multiplier, int *sites) {
  for (int k = 0; k < steps; k++) {
    const search_site *st = cfg->site[k];
    const int nk = cfg->searches_per_step[k];
    if (nk > AVM_GPU_Q_STEP_MAX) return 0;
    for (int i = 0; i < nk; i++) {
      sites[k * 2 * AVM_GPU_Q_STEP_MAX + i * 2] =
          st[1 + i].mv.row * prec_multiplier;
      sites[k * 2 * AVM_GPU_Q_STEP_MAX + i * 2 + 1] =
          st[1 + i].mv.col * prec_multiplier;
    }
  }
  return 1;
}

/* The caller's source block as one dense bw x bh buffer. Thread-local, grown
 * only: the queue's every entry point hands it the same layout. */
static uint16_t *gpu_queue_dense(const struct buf_2d *src, int bw, int bh) {
  static _Thread_local uint16_t *dense;
  static _Thread_local size_t dense_cap;
  const size_t need = (size_t)bw * (size_t)bh;
  if (need > dense_cap) {
    uint16_t *p2 = (uint16_t *)realloc(dense, need * sizeof(uint16_t));
    if (!p2) return NULL;
    dense = p2;
    dense_cap = need;
  }
  for (int y = 0; y < bh; y++)
    memcpy(dense + (size_t)y * bw, src->buf + (size_t)y * src->stride,
           (size_t)bw * sizeof(uint16_t));
  return dense;
}

/* The exact memo's key for one plane's search: everything the kernel prices
 * with, plus a content signature that samples the source block and the
 * reference block at the start mv. Shared by the lookups in
 * diamond_search_sad() and the prefetch, so a prefetched answer is found by
 * exactly the search it priced. */
static void gpu_qmemo_key(gpu_qmemo_entry *key,
                          const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                          const gpu_queue_geom *g, const uint16_t *span,
                          int row0, int col0, const int *sites, int steps,
                          int ref_stride, FULLPEL_MV start,
                          const uint16_t *dense) {
  memset(key, 0, sizeof(*key));
  key->src = ms_params->ms_buffers.src->buf;
  key->ref = span;
  key->bsize = (int)ms_params->bsize;
  key->row = start.row;
  key->col = start.col;
  key->ref8r = g->cost.ref_row8;
  key->ref8c = g->cost.ref_col8;
  key->lo_r = g->low_rows - g->row0;
  key->hi_r = g->limit_rows - 1 - g->row0;
  key->lo_c = g->low_cols - g->col0;
  key->hi_c = g->limit_cols - 1 - g->col0;
  key->steps = steps;
  for (int k = 0; k < steps; k++)
    for (int i = 0; i < ms_params->search_sites->searches_per_step[k] * 2; i++)
      key->ladder =
          (key->ladder ^
           (uint64_t)(unsigned)sites[k * 2 * AVM_GPU_Q_STEP_MAX + i]) *
          0x100000001b3ull;
  key->sig = gpu_qmemo_sig(dense, g->bw, g->bh, span, ref_stride,
                           row0 + start.row, col0 + start.col);
  key->csig = (uint64_t)(unsigned)g->cost.sadperbit ^
              (uint64_t)(unsigned)g->cost.lsb << 8 ^
              (uint64_t)(unsigned)g->cost.type << 16 ^
              (uint64_t)(unsigned)g->sad_skip << 24;
  for (int i = 0; i < 9; i++)
    key->csig = (key->csig ^ (uint64_t)(unsigned)g->cost.colg[i]) *
                0x100000001b3ull;
  for (int i = 0; i < 8; i++)
    key->csig = (key->csig ^ (uint64_t)(unsigned)g->cost.coli[i]) *
                0x100000001b3ull;
  for (int i = 0; i < 4; i++)
    key->csig = (key->csig ^ (uint64_t)(unsigned)g->cost.sign[i]) *
                0x100000001b3ull;
  if (g->joint)
    for (int i = 0; i < AVM_GPU_MV_JOINT_LEN; i += 997)
      key->csig = (key->csig ^ (uint64_t)(unsigned)g->joint[i]) *
                  0x100000001b3ull;
  key->valid = 1;
}

/* AV2_GPU_QUEUE_DEFER_SB=1: price one block's full-pel diamond search for both
 * materialised reference planes in a single queue call, before the caller's
 * per-reference searches run, and leave both answers in the exact memo keyed
 * by plane. Nothing else changes: the caller still issues its searches in its
 * own order, each one looking the memo up first, so an answer nobody asks for
 * is never read. The memo is the only reader, so the prefetch only runs with
 * AV2_GPU_QUEUE_MEMO=1. */
enum {
  QPREF_PLANES,
  QPREF_STEPS,
  QPREF_GEOM0,
  QPREF_GEOM1,
  QPREF_SAME,
  QPREF_SITES,
  QPREF_DENSE,
  QPREF_QUEUE,
  QPREF_N
};
static const char *const k_qpref[QPREF_N] = { "planes", "steps", "geom0",
                                              "geom1",  "same",  "sites",
                                              "dense",  "queue" };
static unsigned long g_qpref_blocks, g_qpref_planes, g_qpref_used,
    g_qpref_declined[QPREF_N];
static void gpu_qpref_report(void) {
  const unsigned long priced = g_qpref_blocks;
  unsigned long declined = 0;
  for (int i = 0; i < QPREF_N; i++) declined += g_qpref_declined[i];
  if (!priced && !declined) return;
  fprintf(stderr,
          "avm_gpu: defer_sb: %lu blocks, %lu planes priced, %lu answers used, "
          "declines:",
          priced, g_qpref_planes, g_qpref_used);
  for (int i = 0; i < QPREF_N; i++)
    if (g_qpref_declined[i])
      fprintf(stderr, " %s %lu", k_qpref[i], g_qpref_declined[i]);
  fprintf(stderr, "\n");
}
int avm_gpu_queue_prefetch_refs(const void *ms_params_v, FULLPEL_MV start_mv,
                                const struct buf_2d *const pre[2]) {
  const FULLPEL_MOTION_SEARCH_PARAMS *ms =
      (const FULLPEL_MOTION_SEARCH_PARAMS *)ms_params_v;
  static int defer_sb_on = -1;
  if (defer_sb_on < 0) {
    defer_sb_on = getenv("AV2_GPU_QUEUE_DEFER_SB") != NULL;
    if (defer_sb_on) atexit(gpu_qpref_report);
  }
  if (!defer_sb_on || !gpu_queue_on() || !gpu_qmemo_on()) return 0;
  if (!ms || !pre || !pre[0] || !pre[1] || !pre[0]->buf || !pre[1]->buf ||
      pre[0]->stride != pre[1]->stride || !ms->search_sites || !ms->xd) {
    g_qpref_declined[QPREF_PLANES]++;
    return 0;
  }
  const search_site_config *cfg = ms->search_sites;
  const int steps = cfg->num_search_steps;
  if (steps <= 0 || steps > 32) {
    g_qpref_declined[QPREF_STEPS]++;
    return 0;
  }
  /* The queue prices one cost table for every search in a dispatch, so both
   * planes are priced with this block's own mv cost and window. Anything the
   * queue would decline (compound SAD, intra, ibc) is declined here: a
   * declined dispatch would hide behind the prefetch. */
  FULLPEL_MOTION_SEARCH_PARAMS p = *ms;
  p.ms_buffers.mask = NULL;
  p.ms_buffers.second_pred = NULL;
  gpu_queue_geom g[2];
  for (int k = 0; k < 2; k++) {
    p.ms_buffers.ref = pre[k];
    if (!gpu_queue_geometry(&p, &g[k])) {
      g_qpref_declined[k ? QPREF_GEOM1 : QPREF_GEOM0]++;
      return 0;
    }
  }
  /* One dispatch addresses both spans with the same positions, so the block's
   * place in both and the window must coincide. */
  if (g[1].row0 != g[0].row0 || g[1].col0 != g[0].col0 ||
      g[1].limit_rows != g[0].limit_rows ||
      g[1].limit_cols != g[0].limit_cols || g[1].span == g[0].span) {
    g_qpref_declined[QPREF_SAME]++;
    return 0;
  }
  const int ref_stride = pre[0]->stride;
  const int bw = g[0].bw, bh = g[0].bh;
  const int prec_shift =
      (p.mv_cost_params.pb_mv_precision >= MV_PRECISION_ONE_PEL)
          ? 0
          : (MV_PRECISION_ONE_PEL - p.mv_cost_params.pb_mv_precision);
  int sites[32 * 2 * AVM_GPU_Q_STEP_MAX];
  if (!gpu_queue_fill_sites(cfg, steps, 1 << prec_shift, sites)) {
    g_qpref_declined[QPREF_SITES]++;
    return 0;
  }
  const uint16_t *dense = gpu_queue_dense(p.ms_buffers.src, bw, bh);
  if (!dense) {
    g_qpref_declined[QPREF_DENSE]++;
    return 0;
  }
  clamp_fullmv(&start_mv, &p.mv_limits);
  const uint16_t *spans[2] = { g[0].span, g[1].span };
  int searches[6 * 2];
  for (int k = 0; k < 2; k++) {
    searches[k * 6 + 0] = g[k].row0 + start_mv.row;
    searches[k * 6 + 1] = g[k].col0 + start_mv.col;
    searches[k * 6 + 2] = g[k].limit_rows;
    searches[k * 6 + 3] = g[k].limit_cols;
    searches[k * 6 + 4] = g[k].low_rows;
    searches[k * 6 + 5] = g[k].low_cols;
  }
  avm_gpu_queue_result res[2];
  memset(res, 0, sizeof(res));
  if (avm_gpu_hook_search_queue(dense, 0, bw, bh, spans[0], ref_stride,
                                searches, 2, sites, steps,
                                cfg->searches_per_step, cfg->radius,
                                g[0].sad_skip, g[0].joint, &g[0].cost, res,
                                NULL, NULL, spans, NULL, NULL) != 0) {
    g_qpref_declined[QPREF_QUEUE]++;
    return 0;
  }
  for (int k = 0; k < 2; k++) {
    gpu_qmemo_entry key;
    gpu_qmemo_key(&key, &p, &g[k], spans[k], g[k].row0, g[k].col0, sites, steps,
                  ref_stride, start_mv, dense);
    key.res = res[k];
    key.from_prefetch = 1;
    gpu_qmemo_entry *slot = &g_qmemo[gpu_qmemo_hash(&key) & (GPU_QMEMO_N - 1)];
    pthread_mutex_lock(&g_qmemo_lock);
    *slot = key;
    pthread_mutex_unlock(&g_qmemo_lock);
  }
  g_qpref_blocks++;
  g_qpref_planes += 2;
  return 2;
}

/* The CPU mirror of avm_gpu_cuda_diamond_multi(): diamond_search_sad()'s loop
 * with the RD term, in mv space. Every rule here is duplicated in the kernel;
 * keep them in step. */
static unsigned int gpu_sad_ladder(const uint16_t *src_dense, const uint16_t *ref,
                                   int ref_stride, int bw, int bh,
                                   const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                                   const int *sites, int steps, int start_r,
                                   int start_c, int mv_r0, int mv_c0,
                                   int limit_rows, int limit_cols, int *out_r,
                                   int *out_c, int *out_sr,
                                   int *out_sc, int *out_num00,
                                   int *out_improved) {
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  (void)bh;
  const avm_sad_fn_t sdf = ms_params->sdf;
  unsigned int best = sdf(src_dense, bw, ref + (size_t)start_r * ref_stride +
                                                start_c, ref_stride);
  int row = start_r, col = start_c;
  int best_r = row, best_c = col, second_r = row, second_c = col;
  FULLPEL_MV mv = { (MV_COMP_DATA_TYPE)(row - mv_r0),
                    (MV_COMP_DATA_TYPE)(col - mv_c0) };
  int best_total =
      (int)best + avm_gpu_queue_mvsad_err_cost(mv, &ms_params->mv_cost_params);
  int off_center = 0, num00 = 0;
  const int *const nstep = ms_params->search_sites->searches_per_step;
  const int *const radius = ms_params->search_sites->radius;
  int next_step_size = steps > 2 ? radius[steps - 2] : 1;
  for (int step = steps - 1; step >= 0; --step) {
    int best_site = 0;
    if (step > 0) next_step_size = radius[step - 1];
    for (int idx = 0; idx < nstep[step]; idx++) {
      const int r = row + sites[step * 2 * AVM_GPU_Q_STEP_MAX + idx * 2];
      const int c = col + sites[step * 2 * AVM_GPU_Q_STEP_MAX + idx * 2 + 1];
      /* the encoder's mv window, in plane coordinates */
      if (r - mv_r0 < ms_params->mv_limits.row_min ||
          r - mv_r0 > ms_params->mv_limits.row_max ||
          c - mv_c0 < ms_params->mv_limits.col_min ||
          c - mv_c0 > ms_params->mv_limits.col_max)
        continue;
      if (r >= limit_rows || c >= limit_cols) continue;
      const unsigned int sad =
          sdf(src_dense, bw, ref + (size_t)r * ref_stride + c, ref_stride);
      if (sad >= (unsigned int)best_total) continue;
      const FULLPEL_MV this_mv = { (MV_COMP_DATA_TYPE)(r - mv_r0),
                                   (MV_COMP_DATA_TYPE)(c - mv_c0) };
      const unsigned int total =
          sad + (unsigned int)avm_gpu_queue_mvsad_err_cost(
                    this_mv, &ms_params->mv_cost_params);
      if ((int)total < best_total) {
        best_total = (int)total;
        best_site = idx + 1;
      }
    }
    if (best_site != 0) {
      second_r = row;
      second_c = col;
      row += sites[step * 2 * AVM_GPU_Q_STEP_MAX + (best_site - 1) * 2];
      col += sites[step * 2 * AVM_GPU_Q_STEP_MAX + (best_site - 1) * 2 + 1];
      best_r = row;
      best_c = col;
      off_center = 1;
    }
    if (off_center == 0) num00++;
    if (best_site == 0) {
      while (step > 2 && next_step_size == radius[step]) {
        num00++;
        step--;
        next_step_size = radius[step - 1];
      }
    }
  }
  (void)src;
  *out_r = best_r;
  *out_c = best_c;
  *out_sr = second_r;
  *out_sc = second_c;
  *out_num00 = num00;
  *out_improved = off_center;
  return (unsigned int)best_total;
}



static unsigned long g_qchk_calls, g_qchk_bad;
static void gpu_queue_check_report(void) {
  fprintf(stderr, "avm_gpu: queue check: %lu searches, %lu mismatches\n",
          g_qchk_calls, g_qchk_bad);
}

/* AV2_GPU_QUEUE_CHECK=1: the answer one search queued, kept until the caller's
 * own search has run so the two can be compared. Per thread: the encoder runs
 * one search at a time per thread, exactly as the old per-call local was. */
typedef struct {
  int valid;
  int total, row, col, num00, improved;
  FULLPEL_MV start;
  int steps;
} gpu_queue_pending;
static _Thread_local gpu_queue_pending g_qchk_pending;

int avm_gpu_queue_enc_search(
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
    const search_site_config *cfg, int search_step, int prec_multiplier,
    const struct buf_2d *src, int ref_stride, FULLPEL_MV *best_mv,
    FULLPEL_MV *second_best_mv, int *num00, avm_gpu_queue_result *out) {
  static int gpu_queue_check = -1;
  if (gpu_queue_check < 0) {
    gpu_queue_check = getenv("AV2_GPU_QUEUE_CHECK") != NULL;
    if (gpu_queue_check) atexit(gpu_queue_check_report);
  }
  gpu_batch_sb_add(ms_params->xd);
  if (!gpu_queue_on()) return 0;

  gpu_queue_geom g;
  const int steps = cfg->num_search_steps - search_step;
  const FULLPEL_MV start = *best_mv;
  int sites[32 * 2 * AVM_GPU_Q_STEP_MAX];
  const int prof = gpu_prof_on();
  double pt = prof ? gpu_prof_now() : 0.0;
  if (steps <= 0 || steps > 32 || !gpu_queue_geometry(ms_params, &g) ||
      !gpu_queue_fill_sites(cfg, steps, prec_multiplier, sites)) {
    return 0;
  }
  if (prof) {
    g_prof.geom += gpu_prof_now() - pt;
    pt = gpu_prof_now();
  }
  const int bw = g.bw, bh = g.bh;
  const uint16_t *dense = gpu_queue_dense(src, bw, bh);
  if (prof) {
    g_prof.dense += gpu_prof_now() - pt;
    pt = gpu_prof_now();
  }
  if (!dense) return 0;

  const int searches[6] = { g.row0 + best_mv->row, g.col0 + best_mv->col,
                            g.limit_rows,          g.limit_cols,
                            g.low_rows,            g.low_cols };
  avm_gpu_queue_result res;
  memset(&res, 0, sizeof(res));
  const int memo_on = gpu_qmemo_on();
  gpu_qmemo_entry key;
  gpu_qmemo_entry *slot = NULL;
  int memo_hit = 0;
  if (memo_on) {
    gpu_qmemo_key(&key, ms_params, &g, g.span, g.row0, g.col0, sites, steps,
                  ref_stride, *best_mv, dense);
    if (prof) {
      g_prof.key += gpu_prof_now() - pt;
      pt = gpu_prof_now();
    }
    slot = &g_qmemo[gpu_qmemo_hash(&key) & (GPU_QMEMO_N - 1)];
    pthread_mutex_lock(&g_qmemo_lock);
    memo_hit = slot->valid &&
               memcmp(&slot->src, &key.src,
                      (size_t)((const char *)&slot->res -
                               (const char *)&slot->src)) == 0;
    if (memo_hit) {
      res = slot->res;
      g_qmemo_hits++;
      if (slot->from_prefetch) g_qpref_used++;
    } else {
      g_qmemo_miss++;
    }
    pthread_mutex_unlock(&g_qmemo_lock);
  }
  if (prof) {
    g_prof.memo += gpu_prof_now() - pt;
    pt = gpu_prof_now();
    g_prof.n++;
  }
  /* AV2_GPU_QUEUE_DEFER: price xd->plane[0].pre[1] - the only second
   * per-block reference plane this tree exposes - in the same dispatch
   * and leave its answer in the memo. Its span is anchored on its own
   * plane base (buf0), so the key's signature samples the right pixels. */
  const uint16_t *spans[2];
  int searches_multi[6 * 2];
  avm_gpu_queue_result res_multi[2];
  int nq = 1;
  {
    static int defer_on = -1;
    if (defer_on < 0) defer_on = getenv("AV2_GPU_QUEUE_DEFER") != NULL;
    const struct buf_2d *const p1 =
        ms_params->xd ? &ms_params->xd->plane[0].pre[1] : NULL;
    if (defer_on && !memo_hit && p1 && p1->buf && p1->buf0 &&
        p1->stride == ref_stride) {
      spans[0] = g.span;
      spans[1] = p1->buf0 - (size_t)256 * p1->stride - 32;
      memcpy(searches_multi, searches, sizeof(int) * 6);
      memcpy(searches_multi + 6, searches, sizeof(int) * 6);
      nq = 2;
    }
  }
  if (!memo_hit) {
    if (avm_gpu_hook_search_queue(dense, 0, bw, bh, g.span, ref_stride,
                                  nq > 1 ? searches_multi : searches, nq, sites,
                                  steps, cfg->searches_per_step, cfg->radius,
                                  g.sad_skip, g.joint, &g.cost,
                                  nq > 1 ? res_multi : &res, NULL, NULL,
                                  nq > 1 ? spans : NULL, NULL, NULL) != 0) {
      res.total = gpu_sad_ladder(
          dense, g.span, ref_stride, bw, bh, ms_params, sites, steps,
          g.row0 + best_mv->row, g.col0 + best_mv->col, g.row0, g.col0,
          g.limit_rows, g.limit_cols, &res.best_row, &res.best_col,
          &res.second_row, &res.second_col, &res.num00, &res.improved);
    }
    if (nq > 1) res = res_multi[0];
    if (slot) {
      key.res = res;
      key.valid = 1;
      pthread_mutex_lock(&g_qmemo_lock);
      *slot = key;
      pthread_mutex_unlock(&g_qmemo_lock);
    }
    if (nq > 1) {
      gpu_qmemo_entry k2 = key;
      k2.ref = spans[1];
      k2.sig = gpu_qmemo_sig(dense, bw, bh, spans[1], ref_stride,
                             g.row0 + best_mv->row, g.col0 + best_mv->col);
      k2.res = res_multi[1];
      k2.valid = 1;
      gpu_qmemo_entry *s2 = &g_qmemo[gpu_qmemo_hash(&k2) & (GPU_QMEMO_N - 1)];
      pthread_mutex_lock(&g_qmemo_lock);
      *s2 = k2;
      pthread_mutex_unlock(&g_qmemo_lock);
    }
  }
  if (prof) g_prof.hook += gpu_prof_now() - pt;
  best_mv->row = (MV_COMP_DATA_TYPE)(res.best_row - g.row0);
  best_mv->col = (MV_COMP_DATA_TYPE)(res.best_col - g.col0);
  if (res.improved && second_best_mv) {
    second_best_mv->row = (MV_COMP_DATA_TYPE)(res.second_row - g.row0);
    second_best_mv->col = (MV_COMP_DATA_TYPE)(res.second_col - g.col0);
  }
  *num00 = res.num00;
  if (!gpu_queue_check) {
    *out = res;
    return 1;
  }
  /* AV2_GPU_QUEUE_CHECK=1: keep the queue's answer and let the caller run the
   * CPU loop as well, so avm_gpu_queue_check_compare() can report every search
   * the two disagree on. Restore the search's entry state exactly: without
   * this the CPU loop would begin at the queue's answer and its result would
   * be the queue's plus one more step - which showed up as the "cpu mv is
   * twice the queue's" pattern. */
  g_qchk_pending.valid = 1;
  g_qchk_pending.total = (int)res.total;
  g_qchk_pending.row = best_mv->row;
  g_qchk_pending.col = best_mv->col;
  g_qchk_pending.num00 = *num00;
  g_qchk_pending.improved = res.improved;
  g_qchk_pending.start = start;
  g_qchk_pending.steps = steps;
  *best_mv = start;
  *num00 = 0;
  if (g_qchk_bad < 1) {
    static int once;
    if (!once++) {
      fprintf(stderr, "avm_gpu: cfg steps %d per-step:", steps);
      for (int k = 0; k < steps; k++)
        fprintf(stderr, " %d/r%d", cfg->searches_per_step[k], cfg->radius[k]);
      fprintf(stderr, "\n");
    }
  }
  return 0;
}

void avm_gpu_queue_check_compare(
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params, unsigned int bestsad,
    const FULLPEL_MV *best_mv, int num00, int is_off_center) {
  gpu_queue_pending *const p = &g_qchk_pending;
  if (!p->valid) return;
  p->valid = 0;
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  g_qchk_calls++;
  if ((int)bestsad != p->total || best_mv->row != p->row ||
      best_mv->col != p->col || num00 != p->num00 ||
      is_off_center != p->improved) {
    if (g_qchk_bad < 3) {
      const uint16_t *rp = ref->buf + (size_t)p->row * ref->stride + p->col;
      const unsigned int sp =
          ms_params->vfp->sdf(src->buf, src->stride, rp, ref->stride);
      const unsigned int ss = ms_params->vfp->sdsf
                                  ? ms_params->vfp->sdsf(src->buf, src->stride,
                                                         rp, ref->stride)
                                  : 0u;
      FULLPEL_MV qmv = { (MV_COMP_DATA_TYPE)p->row, (MV_COMP_DATA_TYPE)p->col };
      fprintf(stderr,
              "avm_gpu: at queue mv %d,%d: sdf %u sdsf %u cost %d q_total %d "
              "(sdf==sdsf %d sdf==sdf %d)\n",
              p->row, p->col, sp, ss,
              avm_gpu_queue_mvsad_err_cost(qmv, &ms_params->mv_cost_params),
              p->total, ms_params->sdf == ms_params->vfp->sdsf,
              ms_params->sdf == ms_params->vfp->sdf);
      fprintf(stderr,
              "avm_gpu: queue check MISMATCH bsize %d start %d,%d ref %d,%d "
              "lim %d..%d %d..%d steps %d | cpu tot %d mv %d,%d n0 %d imp %d"
              " | queue tot %d mv %d,%d n0 %d imp %d\n",
              (int)ms_params->bsize, (int)p->start.row, (int)p->start.col,
              (int)ms_params->mv_cost_params.full_ref_mv.row,
              (int)ms_params->mv_cost_params.full_ref_mv.col,
              ms_params->mv_limits.row_min, ms_params->mv_limits.row_max,
              ms_params->mv_limits.col_min, ms_params->mv_limits.col_max,
              p->steps, (int)bestsad, (int)best_mv->row, (int)best_mv->col,
              num00, is_off_center, p->total, p->row, p->col, p->num00,
              p->improved);
    }
    g_qchk_bad++;
  }
}

double avm_gpu_queue_prof_cpu_begin(void) {
  if (!gpu_prof_on() || gpu_queue_on()) return 0.0;
  return gpu_prof_now();
}

void avm_gpu_queue_prof_cpu_end(double t0) {
  if (t0 == 0.0) return;
  g_prof.cpu += gpu_prof_now() - t0;
  g_prof.cpu_n++;
}

#else
/* No GPU hook is built: the prefetch has no queue to price with. */
int avm_gpu_queue_prefetch_refs(const void *ms_params_v, FULLPEL_MV start_mv,
                                const struct buf_2d *const pre[2]) {
  (void)ms_params_v;
  (void)start_mv;
  (void)pre;
  return 0;
}
#endif  // AVM_GPU_HOOKS
