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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "avm_ports/avm_timer.h"
#include "av2/common/enums.h"
#include "config/avm_dsp_rtcd.h"
#include "config/avm_scale_rtcd.h"

#include "avm/avm_integer.h"
#include "avm_ports/system_state.h"
#include "av2/common/av2_common_int.h"
#include "av2/common/quant_common.h"
#include "av2/common/reconinter.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/ethread.h"
#include "av2/encoder/pickccso.h"
#include "av2/encoder/lfmt.h"

// log2 of CCSO_BAND_NUM, the finest band count of the band-offset-only search.
#define CCSO_BO_FINE_BAND_LOG2 6

const int ccso_offset[8] = { -10, -7, -3, -1, 0, 1, 3, 7 };
const int ccso_scale[4] = { 1, 2, 3, 4 };

/* AV2_CCSO_PROF=1: candidate-loop instrumentation. Timings are process-wide
 * (the search is single-threaded for a plane) and print at exit. */
typedef struct {
  struct avm_usec_timer timer;
  double derive_us, derive_fused_us, derive_plain_us;
  double class_err_us, class_err_bo_us, fold_us;
  double training_us, class_lut_us, copy_us, filter_us, dist_us, blk_us, cost_us;
  double param_search_us;
  unsigned long plane_frames, candidates, candidates_bo, candidates_filter;
  unsigned long edge_clf_iter, edge_clf1_skipped;
  unsigned long training_calls, training_iters, training_skip_filter;
  unsigned long class_lut_calls, copy_calls, filter_calls, dist_calls, blk_calls;
  unsigned long luma_filter_calls, chroma_filter_calls;
  unsigned long clipping_repairs, clipping_repair_calls;
  unsigned long clipping_repair_parallel;
  unsigned long lfmt_calls, lfmt_aux_wakes, class_fus, class_workers;
  unsigned long band_iters, early_exits, early_exit_band[8];
  unsigned long fused_calls, plain_calls, dual_fused_calls;
  unsigned long class_err_calls, class_err_bo_calls, fold_calls;
  unsigned long filter_by_reuse[2][8], filter_by_ref[8];
  unsigned long cand_by_scale[4], cand_by_filter[7], cand_by_quant[4];
  unsigned long cand_bo_by_scale[4], cand_bo_by_band[8];
  unsigned long run_by_reuse[2], run_by_sb_reuse[2];
} CcsoProf;
static CcsoProf g_ccso_prof_master;
static _Thread_local CcsoProf *g_ccso_prof_tls = NULL;
static AVM_INLINE CcsoProf *ccso_prof_active(void) {
  return g_ccso_prof_tls != NULL ? g_ccso_prof_tls : &g_ccso_prof_master;
}
#define g_ccso_prof (*ccso_prof_active())
static int g_ccso_prof_on = -1;

static void ccso_prof_report(void);
static int ccso_prof_enabled(void) {
  if (g_ccso_prof_on < 0) {
    g_ccso_prof_on = getenv("AV2_CCSO_PROF") != NULL;
    if (g_ccso_prof_on) atexit(ccso_prof_report);
  }
  return g_ccso_prof_on;
}

// The class statistics can score a candidate without filtering the picture
// when the coded and crop dimensions agree, no unit is skipped by BRU, and the
// reconstructed samples are far enough from the signal range that no LUT entry
// (at most 10 * 4) can clamp. Otherwise the pixel-domain filter is exact.
static INLINE bool ccso_stats_dist_usable(const AV2_COMMON *cm,
                                          const CcsoCtx *ctx,
                                          const MACROBLOCKD *xd) {
  const int plane = ctx->ccso_cm.plane;
  const int max_off = 10 * ccso_scale[3];
  const int max_val = (1 << cm->seq_params.bit_depth) - 1;
  return !cm->bru.enabled &&
         xd->plane[plane].dst.crop_width == xd->plane[plane].dst.width &&
         xd->plane[plane].dst.crop_height == xd->plane[plane].dst.height &&
         ctx->rec_min >= max_off && ctx->rec_max <= max_val - max_off;
}

// Signed offset range of every entry of the effective LUT that the sample
// classes can address, including the folded edge_clf 1 copies.
static INLINE void ccso_lut_offset_range(const CcsoCtx *ctx,
                                         const int8_t *filter_offset,
                                         int *min_off, int *max_off) {
  const int max_band = 1 << ctx->max_band_log2;
  int lo = 0;
  int hi = 0;
  if (ctx->ccso_bo_only) {
    for (int band = 0; band < max_band; ++band) {
      const int off = filter_offset[band << 4];
      if (off < lo) lo = off;
      if (off > hi) hi = off;
    }
  } else {
    for (int band = 0; band < max_band; ++band) {
      const int8_t *const lut = filter_offset + (band << 4);
      for (int d0 = 0; d0 < 3; ++d0) {
        for (int d1 = 0; d1 < 3; ++d1) {
          const int off = lut[(d0 << 2) + d1];
          if (off < lo) lo = off;
          if (off > hi) hi = off;
        }
      }
    }
  }
  *min_off = lo;
  *max_off = hi;
}

// Tighter test used once the effective LUT exists. The complete signed offset
// range of every entry addressable by the sample classes (including the folded
// edge_clf 1 copies) bounds the reconstructed samples for which the statistics
// can reproduce the clamped pixel-domain distortion exactly.
static INLINE bool ccso_stats_dist_usable_lut(const AV2_COMMON *cm,
                                              const CcsoCtx *ctx,
                                              const MACROBLOCKD *xd,
                                              const int8_t *filter_offset) {
  const int plane = ctx->ccso_cm.plane;
  if (cm->bru.enabled ||
      xd->plane[plane].dst.crop_width != xd->plane[plane].dst.width ||
      xd->plane[plane].dst.crop_height != xd->plane[plane].dst.height) {
    return false;
  }
  const int max_off = 10 * ccso_scale[3];
  const int max_val = (1 << cm->seq_params.bit_depth) - 1;
  if (ctx->rec_min >= max_off && ctx->rec_max <= max_val - max_off) {
    return true;
  }
  int min_off, max_off_lut;
  ccso_lut_offset_range(ctx, filter_offset, &min_off, &max_off_lut);
  return ctx->rec_min + min_off >= 0 && ctx->rec_max + max_off_lut <= max_val;
}
static void ccso_prof_report(void) {
  const CcsoProf *p = &g_ccso_prof;
  if (!p->plane_frames) return;
  fprintf(stderr,
          "CCSO_PROF plane_frames %lu candidates %lu (bo %lu, filter %lu) "
          "edge_clf_iters %lu (edge_clf1_skipped %lu)\n",
          p->plane_frames, p->candidates, p->candidates_bo,
          p->candidates_filter, p->edge_clf_iter, p->edge_clf1_skipped);
  fprintf(stderr,
          "CCSO_PROF candidates by scale %lu/%lu/%lu/%lu filter %lu/%lu/%lu/%lu/"
          "%lu/%lu/%lu quant %lu/%lu/%lu/%lu | bo scale %lu/%lu/%lu/%lu\n",
          p->cand_by_scale[0], p->cand_by_scale[1], p->cand_by_scale[2],
          p->cand_by_scale[3], p->cand_by_filter[0], p->cand_by_filter[1],
          p->cand_by_filter[2], p->cand_by_filter[3], p->cand_by_filter[4],
          p->cand_by_filter[5], p->cand_by_filter[6], p->cand_by_quant[0],
          p->cand_by_quant[1], p->cand_by_quant[2], p->cand_by_quant[3],
          p->cand_bo_by_scale[0], p->cand_bo_by_scale[1],
          p->cand_bo_by_scale[2], p->cand_bo_by_scale[3]);
  fprintf(stderr,
          "CCSO_PROF class work: derive %.1f ms (%lu fused %.1f + plain %.1f, "
          "%lu dual), class_err %.1f (%lu), bo %.1f (%lu), fold %.1f (%lu)\n",
          (p->derive_fused_us + p->derive_plain_us) / 1000.0,
          p->fused_calls + p->plain_calls,
          p->derive_fused_us / 1000.0, p->derive_plain_us / 1000.0,
          p->dual_fused_calls, p->class_err_us / 1000.0, p->class_err_calls,
          p->class_err_bo_us / 1000.0, p->class_err_bo_calls,
          p->fold_us / 1000.0, p->fold_calls);
  fprintf(stderr,
          "CCSO_PROF training %.1f ms (%lu calls, %lu iters, %lu skipped): "
          "class_lut %.1f (%lu), copy %.1f (%lu), filter %.1f (%lu: luma %lu "
          "chroma %lu), dist %.1f (%lu), blk %.1f (%lu), cost %.1f\n",
          p->training_us / 1000.0, p->training_calls, p->training_iters,
          p->training_skip_filter, p->class_lut_us / 1000.0,
          p->class_lut_calls, p->copy_us / 1000.0, p->copy_calls,
          p->filter_us / 1000.0, p->filter_calls, p->luma_filter_calls,
          p->chroma_filter_calls, p->dist_us / 1000.0, p->dist_calls,
          p->blk_us / 1000.0, p->blk_calls, p->cost_us / 1000.0);
  fprintf(stderr,
          "CCSO_PROF run by reuse %lu/%lu sb_reuse %lu/%lu; filter by reuse "
          "%lu/%lu ref0 %lu ref1 %lu ref2 %lu ref3 %lu; bands %lu, early exit "
          "%lu (band %lu/%lu/%lu/%lu)\n",
          p->run_by_reuse[0], p->run_by_reuse[1], p->run_by_sb_reuse[0],
          p->run_by_sb_reuse[1], p->filter_by_reuse[0][0],
          p->filter_by_reuse[1][0], p->filter_by_ref[0], p->filter_by_ref[1],
          p->filter_by_ref[2], p->filter_by_ref[3], p->band_iters,
          p->early_exits, p->early_exit_band[0], p->early_exit_band[1],
          p->early_exit_band[2], p->early_exit_band[3]);
  fprintf(stderr, "CCSO_PROF total param_search %.1f ms\n",
          p->param_search_us / 1000.0);
  fprintf(stderr,
          "CCSO_PROF clipping repair %lu FUs in %lu calls (%lu LFMT)\n",
          p->clipping_repairs, p->clipping_repair_calls,
          p->clipping_repair_parallel);
  fprintf(stderr,
          "CCSO_PROF lfmt calls %lu aux_wakes %lu class_fus %lu class_workers "
          "%lu\n",
          p->lfmt_calls, p->lfmt_aux_wakes, p->class_fus, p->class_workers);
}

static void ccso_prof_merge(CcsoProf *dst, const CcsoProf *src) {
#define CCSO_MERGE(field) (dst->field += src->field)
  CCSO_MERGE(derive_us);
  CCSO_MERGE(derive_fused_us);
  CCSO_MERGE(derive_plain_us);
  CCSO_MERGE(class_err_us);
  CCSO_MERGE(class_err_bo_us);
  CCSO_MERGE(fold_us);
  CCSO_MERGE(training_us);
  CCSO_MERGE(class_lut_us);
  CCSO_MERGE(copy_us);
  CCSO_MERGE(filter_us);
  CCSO_MERGE(dist_us);
  CCSO_MERGE(blk_us);
  CCSO_MERGE(cost_us);
  CCSO_MERGE(param_search_us);
  CCSO_MERGE(plane_frames);
  CCSO_MERGE(candidates);
  CCSO_MERGE(candidates_bo);
  CCSO_MERGE(candidates_filter);
  CCSO_MERGE(edge_clf_iter);
  CCSO_MERGE(edge_clf1_skipped);
  CCSO_MERGE(training_calls);
  CCSO_MERGE(training_iters);
  CCSO_MERGE(training_skip_filter);
  CCSO_MERGE(class_lut_calls);
  CCSO_MERGE(copy_calls);
  CCSO_MERGE(filter_calls);
  CCSO_MERGE(dist_calls);
  CCSO_MERGE(blk_calls);
  CCSO_MERGE(luma_filter_calls);
  CCSO_MERGE(chroma_filter_calls);
  CCSO_MERGE(clipping_repairs);
  CCSO_MERGE(clipping_repair_calls);
  CCSO_MERGE(clipping_repair_parallel);
  CCSO_MERGE(lfmt_calls);
  CCSO_MERGE(lfmt_aux_wakes);
  CCSO_MERGE(class_fus);
  CCSO_MERGE(class_workers);
  CCSO_MERGE(band_iters);
  CCSO_MERGE(early_exits);
  CCSO_MERGE(fused_calls);
  CCSO_MERGE(plain_calls);
  CCSO_MERGE(dual_fused_calls);
  CCSO_MERGE(class_err_calls);
  CCSO_MERGE(class_err_bo_calls);
  CCSO_MERGE(fold_calls);
#define CCSO_MERGE_ARR(arr, n)          \
  for (int ccso_pm_i = 0; ccso_pm_i < (n); ++ccso_pm_i) \
  dst->arr[ccso_pm_i] += src->arr[ccso_pm_i]
  CCSO_MERGE(run_by_reuse[0]);
  CCSO_MERGE(run_by_reuse[1]);
  CCSO_MERGE(run_by_sb_reuse[0]);
  CCSO_MERGE(run_by_sb_reuse[1]);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 8; ++j)
      dst->filter_by_reuse[i][j] += src->filter_by_reuse[i][j];
  for (int j = 0; j < 8; ++j) dst->filter_by_ref[j] += src->filter_by_ref[j];
  for (int j = 0; j < 4; ++j) dst->cand_by_scale[j] += src->cand_by_scale[j];
  for (int j = 0; j < 7; ++j)
    dst->cand_by_filter[j] += src->cand_by_filter[j];
  for (int j = 0; j < 4; ++j) dst->cand_by_quant[j] += src->cand_by_quant[j];
  for (int j = 0; j < 4; ++j)
    dst->cand_bo_by_scale[j] += src->cand_bo_by_scale[j];
  for (int j = 0; j < 8; ++j)
    dst->cand_bo_by_band[j] += src->cand_bo_by_band[j];
  for (int j = 0; j < 8; ++j)
    dst->early_exit_band[j] += src->early_exit_band[j];
#undef CCSO_MERGE
#undef CCSO_MERGE_ARR
}

#define CCSO_PROF_START(var)                        \
  struct avm_usec_timer var;                        \
  const int ccso_prof_##var = ccso_prof_enabled();   \
  if (ccso_prof_##var) avm_usec_timer_start(&var)
#define CCSO_PROF_END(var, field)                              \
  if (ccso_prof_##var) {                                       \
    avm_usec_timer_mark(&var);                                 \
    g_ccso_prof.field += (double)avm_usec_timer_elapsed(&var); \
  }

#define CCSO_RANKED_PARAM_SIZE 221
#define CCSO_RANKED_PARAM_SETS 3
// The ccso search parameters in the descending order of importance (greedy
// ranking of the marginal gain per iteration, never-winning passes last).
// Built based on empirical stats. An entry is stored in 9 bits:
//   bit 8: bo_only, bits 7-6: scale_idx, bits 5-3: ext_filter_support,
//   bits 2-1: quant_idx, bit 0: edge_clf
static const uint16_t
    ccso_ranked_params_lut[CCSO_RANKED_PARAM_SETS][CCSO_RANKED_PARAM_SIZE] = {
      // base_qindex < 135
      {
          24,  32,  12,  4,   2,   144, 50,  256, 52,  20,  28,  10,  42,  68,
          34,  0,   14,  44,  8,   152, 18,  36,  48,  208, 74,  54,  40,  26,
          6,   66,  16,  132, 96,  320, 76,  84,  216, 108, 92,  224, 22,  43,
          192, 106, 146, 112, 90,  64,  448, 49,  82,  140, 138, 1,   160, 154,
          72,  41,  102, 86,  30,  3,   38,  114, 13,  35,  11,  110, 70,  78,
          130, 88,  98,  51,  100, 37,  19,  46,  162, 80,  198, 176, 240, 5,
          27,  33,  128, 9,   118, 25,  45,  94,  136, 156, 104, 204, 202, 21,
          384, 17,  29,  168, 193, 53,  148, 170, 116, 222, 71,  200, 178, 194,
          206, 134, 111, 67,  234, 225, 65,  207, 97,  107, 158, 195, 172, 179,
          131, 210, 142, 73,  69,  163, 232, 89,  79,  99,  95,  147, 150, 227,
          103, 119, 157, 139, 243, 238, 117, 164, 205, 85,  153, 196, 247, 182,
          115, 211, 242, 212, 166, 218, 159, 237, 105, 219, 83,  77,  180, 135,
          239, 165, 75,  129, 183, 181, 93,  109, 171, 245, 81,  87,  113, 177,
          143, 220, 149, 174, 101, 215, 223, 91,  133, 137, 141, 145, 151, 155,
          161, 167, 169, 173, 175, 197, 199, 201, 203, 209, 213, 214, 217, 221,
          226, 228, 229, 230, 231, 233, 235, 236, 241, 244, 246,
      },
      // 135 <= base_qindex < 185
      {
          32,  90,  2,   256, 98,  128, 34,  74,  24,  170, 52,  0,   42,  320,
          82,  10,  12,  36,  192, 18,  178, 14,  44,  131, 28,  130, 160, 138,
          48,  448, 106, 35,  26,  66,  384, 152, 6,   162, 40,  210, 20,  8,
          50,  100, 144, 16,  114, 3,   104, 146, 4,   136, 154, 84,  68,  1,
          51,  54,  92,  161, 43,  168, 22,  228, 224, 176, 129, 96,  99,  216,
          155, 132, 46,  72,  38,  78,  234, 208, 64,  244, 153, 226, 19,  108,
          232, 41,  80,  156, 179, 112, 147, 119, 11,  5,   164, 169, 140, 21,
          49,  88,  30,  9,   225, 97,  45,  27,  33,  29,  137, 177, 17,  194,
          240, 148, 89,  116, 202, 76,  117, 53,  139, 209, 200, 173, 103, 37,
          111, 214, 149, 101, 109, 163, 86,  25,  204, 83,  13,  107, 77,  242,
          70,  172, 81,  110, 245, 233, 65,  118, 165, 236, 171, 75,  212, 145,
          235, 67,  229, 157, 230, 196, 201, 220, 91,  158, 180, 133, 218, 102,
          246, 237, 73,  134, 174, 150, 94,  113, 115, 243, 69,  166, 181, 87,
          195, 93,  241, 231, 105, 71,  217, 203, 85,  141, 79,  95,  135, 142,
          143, 151, 159, 167, 175, 182, 183, 193, 197, 198, 199, 205, 206, 207,
          211, 213, 215, 219, 221, 222, 223, 227, 238, 239, 247,
      },
      // base_qindex >= 185
      {
          162, 256, 130, 448, 154, 34,  320, 178, 2,   160, 42,  384, 170, 147,
          128, 18,  138, 24,  131, 146, 152, 27,  40,  224, 19,  0,   144, 179,
          32,  3,   168, 176, 225, 161, 16,  50,  22,  35,  74,  6,   98,  192,
          10,  155, 43,  108, 163, 66,  99,  51,  26,  106, 200, 114, 30,  48,
          82,  83,  112, 171, 44,  208, 54,  240, 1,   90,  11,  226, 36,  136,
          14,  216, 139, 243, 20,  28,  64,  148, 109, 96,  33,  38,  145, 46,
          76,  137, 52,  193, 104, 91,  9,   129, 4,   196, 77,  88,  41,  195,
          236, 107, 84,  25,  78,  235, 5,   49,  72,  201, 242, 232, 8,   37,
          13,  228, 68,  17,  153, 67,  53,  241, 12,  177, 89,  181, 100, 211,
          73,  85,  209, 75,  45,  80,  164, 116, 92,  21,  233, 132, 69,  169,
          210, 97,  115, 81,  65,  141, 111, 119, 180, 70,  93,  29,  156, 173,
          149, 194, 203, 157, 234, 165, 174, 117, 227, 101, 205, 218, 229, 79,
          71,  86,  87,  94,  95,  102, 103, 105, 110, 113, 118, 133, 134, 135,
          140, 142, 143, 150, 151, 158, 159, 166, 167, 172, 175, 182, 183, 197,
          198, 199, 202, 204, 206, 207, 212, 213, 214, 215, 217, 219, 220, 221,
          222, 223, 230, 231, 237, 238, 239, 244, 245, 246, 247,
      },
    };


static INLINE bool reuse_ccso_class_info(const AV2_COMMON *cm) {
  return !cm->bru.enabled;
}

// ---------------------------------------------------------------------------
// AV2_LFMT: lightweight row-parallel dispatch for the CCSO class-derivation
// passes. The work units are filter-unit block rows; every block owns its own
// src_cls pixels and its own total_class_err/cnt column, so workers never
// write the same location. The candidate-level loop that consumes the derived
// statistics stays serial and therefore sees exactly the serial result.
// ---------------------------------------------------------------------------

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

typedef void (*ccso_lfmt_fn)(void *arg, int worker, int nthreads);

typedef struct {
  CcsoCtx *ctx;
  ccso_lfmt_fn fn;
  void *arg;
  int worker;
  int nthreads;
} CcsoLfmtJob;

static void ccso_lfmt_qos(void) {
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

static int ccso_lfmt_hook(void *arg1, void *arg2) {
  (void)arg2;
  ccso_lfmt_qos();
  CcsoLfmtJob *job = (CcsoLfmtJob *)arg1;
  job->fn(job->arg, job->worker, job->nthreads);
  return 1;
}

static void ccso_lfmt_init(CcsoCtx *ctx) {
  const int n = ctx->lfmt_threads_req;
  ctx->lfmt_nthreads = (n > 1 && ctx->lfmt_workers != NULL) ? n : 1;
}

// Minimum pixels of useful work per participating worker for the
// classification callbacks. Store-classes performs scalar class stores,
// dual-qstep evaluates the SIMD classifier twice, and the non-fused path is
// scalar, so their measured grain differs. The pool capacity is unchanged;
// each dispatch simply wakes the number of workers justified by its work.
#define CCSO_LFMT_GRAIN_STORE_CLASSES 16384
#define CCSO_LFMT_GRAIN_DUAL 65536
#define CCSO_LFMT_GRAIN_NONFUSED 32768
#define CCSO_LFMT_GRAIN_FUSED 32768

static int ccso_lfmt_cap_pixels(int nthreads, int64_t pixels, int64_t grain) {
  int eff = (int)(pixels / grain);
  if (eff < 1) eff = 1;
  if (eff > nthreads) eff = nthreads;
  return eff;
}

static void ccso_lfmt_run(CcsoCtx *ctx, ccso_lfmt_fn fn, void *arg,
                          int max_threads) {
  int nthreads = ctx->lfmt_nthreads;
  if (ctx->lfmt_threads_req <= 1 || nthreads <= 1 ||
      ctx->lfmt_workers == NULL || max_threads <= 1) {
    fn(arg, 0, 1);
    return;
  }
  if (max_threads < nthreads) nthreads = max_threads;
  if (nthreads <= 1) {
    fn(arg, 0, 1);
    return;
  }
  g_ccso_prof.lfmt_calls++;
  g_ccso_prof.lfmt_aux_wakes += (unsigned long)(nthreads - 1);
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  CcsoLfmtJob jobs[MAX_NUM_THREADS];
  for (int i = 0; i < nthreads; ++i) {
    jobs[i].ctx = ctx;
    jobs[i].fn = fn;
    jobs[i].arg = arg;
    jobs[i].worker = i;
    jobs[i].nthreads = nthreads;
  }
  for (int i = 1; i < nthreads; ++i) {
    AVxWorker *const worker = &ctx->lfmt_workers[i - 1];
    worker->hook = ccso_lfmt_hook;
    worker->data1 = &jobs[i];
    worker->data2 = NULL;
    av2_lfmt_launch(worker);
  }
  av2_lfmt_team_end();
  ccso_lfmt_hook(&jobs[0], NULL);
  for (int i = 1; i < nthreads; ++i) {
    if (!winterface->sync(&ctx->lfmt_workers[i - 1])) {
      assert(0 && "AV2_LFMT CCSO worker failed");
    }
  }
}

static void ccso_lfmt_free(CcsoCtx *ctx) {
  // The worker pool is shared with the other loop-filter stages and owned by
  // the encoder context.
  ctx->lfmt_workers = NULL;
  ctx->lfmt_nthreads = 1;
}

// Apply the final CCSO filter across planes using the encoder LFMT pool. The
// queue and worker descriptors are local to this invocation; the extended
// reconstructed plane and destination views are snapshotted before launch and
// remain fixed until all workers have joined.
typedef struct {
  AV2_COMMON *cm;
  MACROBLOCKD *xd;
  const uint16_t *ext_rec_y;
  uint16_t *dst_buf[MAX_MB_PLANE];
  int dst_stride[MAX_MB_PLANE];
  int dst_width[MAX_MB_PLANE];
  int dst_height[MAX_MB_PLANE];
  AV2CCSOMTInfo *jobs;
  int jobs_enqueued;
  int next_job;
#if CONFIG_MULTITHREAD
  pthread_mutex_t job_mutex;
#endif
} CcsoApplyQueue;

static int ccso_apply_cmp_blk_proc(const void *a, const void *b) {
  const AV2CCSOMTInfo *const sa = (const AV2CCSOMTInfo *)a;
  const AV2CCSOMTInfo *const sb = (const AV2CCSOMTInfo *)b;
  if (sa->blk_proc < sb->blk_proc) return 1;
  if (sa->blk_proc > sb->blk_proc) return -1;
  return 0;
}

static int ccso_apply_enqueue(CcsoApplyQueue *q, AV2_COMMON *cm) {
  const int num_planes = av2_num_planes(cm);
  const int inc_row = 1 << CCSO_PROC_BLK_LOG2;
  const int blk_size = 1 << get_ccso_unit_size_log2_adaptive_tile(cm);
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  int count = 0;
  for (int plane = 0; plane < num_planes; ++plane) {
    if (!cm->ccso_info.ccso_enable[plane]) continue;
    const int pic_height = q->dst_height[plane];
    const int pic_width = q->dst_width[plane];
    const int blk_log2 = get_ccso_unit_size_log2_adaptive_tile(cm);
    int blk_log2_x = blk_log2;
    int blk_log2_y = blk_log2;
    if (plane != 0) {
      blk_log2_x -= q->xd->plane[plane].subsampling_x;
      blk_log2_y -= q->xd->plane[plane].subsampling_y;
    }
    for (int row = 0; row < pic_height; row += inc_row) {
      int blk_processed = 0;
      const int ccso_blk_idx_y = (blk_size >> MI_SIZE_LOG2) *
                                 (row >> blk_log2_y) * mi_params->mi_stride;
      for (int col = 0; col < pic_width; col += inc_row) {
        const int ccso_blk_idx =
            ccso_blk_idx_y + (blk_size >> MI_SIZE_LOG2) * (col >> blk_log2_x);
        const bool use_ccso =
            (plane == 0) ? mi_params->mi_grid_base[ccso_blk_idx]->ccso_blk_y
            : (plane == 1)
                ? mi_params->mi_grid_base[ccso_blk_idx]->ccso_blk_u
                : mi_params->mi_grid_base[ccso_blk_idx]->ccso_blk_v;
        if (use_ccso) blk_processed++;
      }
      if (blk_processed == 0) continue;
      AV2CCSOMTInfo *const job = &q->jobs[count++];
      job->row = row;
      job->plane = plane;
      job->blk_proc = blk_processed;
      job->col_start = 0;
      job->col_end = pic_width;
    }
  }
  if (count > 1) {
    qsort(q->jobs, count, sizeof(q->jobs[0]), ccso_apply_cmp_blk_proc);
  }
  q->jobs_enqueued = count;
  q->next_job = 0;
  return count;
}

static void ccso_apply_rows_lfmt(void *argp, int worker, int nthreads) {
  (void)worker;
  (void)nthreads;
  CcsoApplyQueue *q = (CcsoApplyQueue *)argp;
  AV2_COMMON *const cm = q->cm;
  const uint16_t *const ext_rec_y = q->ext_rec_y;
  int src_cls[2];
  int src_loc[2];
  const int ccso_ext_stride =
      q->dst_width[0] + (CCSO_PADDING_SIZE << 1);
  const int blk_log2 = get_ccso_unit_size_log2_adaptive_tile(cm);
  for (;;) {
    int job_idx;
#if CONFIG_MULTITHREAD
    job_idx = __atomic_fetch_add(&q->next_job, 1, __ATOMIC_RELAXED);
    if (job_idx >= q->jobs_enqueued) break;
#else
    job_idx = q->next_job < q->jobs_enqueued ? q->next_job++ : -1;
    if (job_idx < 0) break;
#endif
    const AV2CCSOMTInfo *const job = &q->jobs[job_idx];
    int blk_log2_x = blk_log2;
    int blk_log2_y = blk_log2;
    const int row = job->row;
    const int plane = job->plane;
    uint16_t *dst_yuv = q->dst_buf[plane];
    const uint16_t thr = quant_sz[cm->ccso_info.scale_idx[plane]]
                                 [cm->ccso_info.quant_idx[plane]];
    const uint8_t filter_sup = cm->ccso_info.ext_filter_support[plane];
    const int dst_stride = q->dst_stride[plane];
    const int subsampling_x = q->xd->plane[plane].subsampling_x;
    const int subsampling_y = q->xd->plane[plane].subsampling_y;
    const int proc_unit_log2 =
        cm->mib_size_log2 - AVMMAX(subsampling_x, subsampling_y) +
        MI_SIZE_LOG2;
    const int y_uv_vscale = subsampling_y;
    derive_ccso_sample_pos(src_loc, ccso_ext_stride, filter_sup);
    if (plane != 0) {
      blk_log2_x -= subsampling_x;
      blk_log2_y -= subsampling_y;
    }
    const int unit_log2_x = AVMMIN(proc_unit_log2, blk_log2_x);
    const int unit_log2_y = AVMMIN(proc_unit_log2, blk_log2_y);
    const int blk_size = 1 << blk_log2;
    const int blk_log2_proc = CCSO_PROC_BLK_LOG2;
    const int blk_size_proc = 1 << blk_log2_proc;
    const uint16_t *src_y_temp =
        ext_rec_y + (CCSO_PADDING_SIZE * ccso_ext_stride + CCSO_PADDING_SIZE) +
        (row >> CCSO_PROC_BLK_LOG2) *
            (ccso_ext_stride << (blk_log2_proc + y_uv_vscale));
    uint16_t *dst_yuv_temp =
        dst_yuv + (row >> CCSO_PROC_BLK_LOG2) * (dst_stride << blk_log2_proc);

    av2_apply_ccso_filter_for_row_range(
        (AV2_COMMON *)cm, q->xd, src_y_temp, dst_yuv_temp, src_loc, src_cls,
        row, thr, blk_size, blk_size_proc, blk_log2_x, blk_log2_y,
        unit_log2_x, unit_log2_y, plane, job->col_start, job->col_end);
  }
}


// Resets per-frame state in a persistent CcsoCtx while preserving all
// allocated buffer pointers and size-tracking fields.
static void ccso_ctx_reset(CcsoCtx *ctx) {
  memset(ctx, 0, offsetof(CcsoCtx, class_err_slab));
}

void ccso_derive_src_block_c(const uint16_t *src_y, uint8_t *const src_cls0,
                             uint8_t *const src_cls1, const int src_y_stride,
                             const int src_cls_stride, const int x, const int y,
                             const int pic_width, const int pic_height,
                             const int y_uv_hscale, const int y_uv_vscale,
                             const int qstep, const int neg_qstep,
                             const int *src_loc, const int blk_size_x,
                             const int blk_size_y, const int edge_clf) {
  int src_cls[2];
  const int y_end = AVMMIN(pic_height - y, blk_size_y);
  const int x_end = AVMMIN(pic_width - x, blk_size_x);
  for (int y_start = 0; y_start < y_end; y_start++) {
    const int y_pos = y_start;
    for (int x_start = 0; x_start < x_end; x_start++) {
      const int x_pos = x + x_start;
      cal_filter_support(src_cls,
                         &src_y[(y_pos << y_uv_vscale) * src_y_stride +
                                (x_pos << y_uv_hscale)],
                         qstep, neg_qstep, src_loc, edge_clf);
      src_cls0[(y_pos << y_uv_vscale) * src_cls_stride +
               (x_pos << y_uv_hscale)] = src_cls[0];
      src_cls1[(y_pos << y_uv_vscale) * src_cls_stride +
               (x_pos << y_uv_hscale)] = src_cls[1];
    }
  }
}

typedef struct {
  AV2_COMMON *cm;
  CcsoCtx *ctx;
  MACROBLOCKD *xd;
} CcsoDeriveArg;

// Derives the class labels for a stripe of filter-unit block rows [begin,end).
static void ccso_derive_src_info_rows(void *argp, int worker, int nthreads) {
  CcsoDeriveArg *arg = (CcsoDeriveArg *)argp;
  AV2_COMMON *cm = arg->cm;
  CcsoCtx *ctx = arg->ctx;
  MACROBLOCKD *xd = arg->xd;
  CcsoCtxCommon *s = &ctx->ccso_cm;
  const uint16_t qstep = quant_sz[ctx->scale_idx][ctx->quant_idx];
  const uint8_t filter_sup = ctx->ext_filter_support;
  const int edge_clf = ctx->edge_clf;
  const int ccso_stride = ctx->ccso_stride;
  const int ccso_stride_ext = ctx->ccso_stride_ext;
  const int pic_height = xd->plane[s->plane].dst.height;
  const int pic_width = xd->plane[s->plane].dst.width;
  const int y_uv_hscale = xd->plane[s->plane].subsampling_x;
  const int y_uv_vscale = xd->plane[s->plane].subsampling_y;
  const int blk_log2_y = s->log2_filter_unit_size_y;
  const int blk_log2_x = s->log2_filter_unit_size_x;
  const int blk_size_y = 1 << blk_log2_y;
  const int blk_size_x = 1 << blk_log2_x;
  const int unit_log2_x = AVMMIN(s->log2_proc_unit_size, blk_log2_x);
  const int unit_size_x = 1 << unit_log2_x;
  const int unit_log2_y = AVMMIN(s->log2_proc_unit_size, blk_log2_y);
  const int unit_size_y = 1 << unit_log2_y;
  const int neg_qstep = qstep * -1;
  const int num_rows = (pic_height + blk_size_y - 1) >> blk_log2_y;
  const int row_stride_y = ccso_stride_ext << (blk_log2_y + y_uv_vscale);
  const int row_stride_c = ccso_stride << (blk_log2_y + y_uv_vscale);
  const uint16_t *src_y_base = s->ext_rec_y +
                               CCSO_PADDING_SIZE * ccso_stride_ext +
                               CCSO_PADDING_SIZE;
  int src_loc[2];

  derive_ccso_sample_pos(src_loc, ccso_stride_ext, filter_sup);

  const int r0 = (int)(((int64_t)num_rows * worker) / nthreads);
  const int r1 = (int)(((int64_t)num_rows * (worker + 1)) / nthreads);
  for (int r = r0; r < r1; ++r) {
    const int y = r * blk_size_y;
    const uint16_t *src_y = src_y_base + (int64_t)r * row_stride_y;
    uint8_t *src_cls0 = ctx->src_cls0 + (int64_t)r * row_stride_c;
    uint8_t *src_cls1 = ctx->src_cls1 + (int64_t)r * row_stride_c;
    for (int x = 0; x < pic_width; x += blk_size_x) {
      // check BRU skip in entire CCSO FU, this means no signal needed
      if (bru_is_fu_skipped_mbmi(cm, x >> (MI_SIZE_LOG2 - y_uv_hscale),
                                 y >> (MI_SIZE_LOG2 - y_uv_vscale),
                                 blk_size_x >> (MI_SIZE_LOG2 - y_uv_hscale),
                                 blk_size_y >> (MI_SIZE_LOG2 - y_uv_vscale))) {
        continue;
      }
      // reset begining of FSU
      const uint16_t *src_y_unit = src_y;
      uint8_t *src_unit_0 = src_cls0;
      uint8_t *src_unit_1 = src_cls1;
      const int y_end = AVMMIN(pic_height - y, blk_size_y);
      const int x_end = AVMMIN(pic_width - x, blk_size_x);
      for (int unit_y = 0; unit_y < y_end; unit_y += unit_size_y) {
        for (int unit_x = 0; unit_x < x_end; unit_x += unit_size_x) {
          const int mbmi_idx = get_mi_grid_idx(
              &cm->mi_params, (y + unit_y) >> (MI_SIZE_LOG2 - y_uv_vscale),
              (x + unit_x) >> (MI_SIZE_LOG2 - y_uv_hscale));
          if (cm->bru.enabled &&
              cm->mi_params.mi_grid_base[mbmi_idx]->sb_active_mode !=
                  BRU_ACTIVE_SB) {
            continue;
          }
          ccso_derive_src_block(src_y_unit, src_unit_0, src_unit_1,
                                ccso_stride_ext, ccso_stride, x + unit_x,
                                y + unit_y, pic_width, pic_height, y_uv_hscale,
                                y_uv_vscale, qstep, neg_qstep, src_loc,
                                unit_size_x, unit_size_y, edge_clf);
        }
        // progress FPU
        src_y_unit += (ccso_stride_ext << (unit_log2_y + y_uv_vscale));
        src_unit_0 += (ccso_stride << (unit_log2_y + y_uv_vscale));
        src_unit_1 += (ccso_stride << (unit_log2_y + y_uv_vscale));
      }
    }
  }
}

// The passes of the CCSO search over the samples of the plane. Each pass
// visits the filter units row by row; ccso_run_rows runs a pass on all the
// rows, with the worker threads when there are several. The passes that
// select the filter from the accumulated statistics are not row based and
// stay on the calling thread.
enum {
  CCSO_JOB_SRC_INFO,      // ccso_derive_src_info
  CCSO_JOB_CLASS_ERR,     // ccso_accumulate_class_err
  CCSO_JOB_CLASS_ERR_BO,  // ccso_accumulate_class_err_bo
  CCSO_JOB_FILTER,        // copy, filter and compute the distortion of the rows
  CCSO_JOB_DISTORTION,    // compute the distortion of rec16
};

static uint64_t ccso_run_rows(const AV2_COMMON *cm, CcsoCtx *ctx,
                              MACROBLOCKD *xd, int job_type, uint8_t shift_bits,
                              const int8_t *filter_offset,
                              const uint16_t *rec16, uint64_t *distortion_buf);

/* Derive CCSO filter support information for the filter unit rows
 * [row_start, row_end) */
static void ccso_derive_src_info(const AV2_COMMON *cm, CcsoCtx *ctx,
                                 MACROBLOCKD *xd, int row_start, int row_end) {
  CcsoCtxCommon *s = &ctx->ccso_cm;
  uint8_t *src_cls0 = ctx->src_cls0;
  uint8_t *src_cls1 = ctx->src_cls1;
  const uint16_t qstep = quant_sz[ctx->scale_idx][ctx->quant_idx];
  const uint8_t filter_sup = ctx->ext_filter_support;
  const int edge_clf = ctx->edge_clf;
  const int ccso_stride = ctx->ccso_stride;
  const int ccso_stride_ext = ctx->ccso_stride_ext;
  const int pic_height = xd->plane[s->plane].dst.height;
  const int pic_width = xd->plane[s->plane].dst.width;
  const int y_uv_hscale = xd->plane[s->plane].subsampling_x;
  const int y_uv_vscale = xd->plane[s->plane].subsampling_y;
  const uint16_t *src_y = s->ext_rec_y;
  const int blk_log2_y = s->log2_filter_unit_size_y;
  const int blk_log2_x = s->log2_filter_unit_size_x;
  const int blk_size_y = 1 << blk_log2_y;
  const int blk_size_x = 1 << blk_log2_x;
  const int unit_log2_x = AVMMIN(s->log2_proc_unit_size, blk_log2_x);
  const int unit_size_x = 1 << unit_log2_x;
  const int unit_log2_y = AVMMIN(s->log2_proc_unit_size, blk_log2_y);
  const int unit_size_y = 1 << unit_log2_y;
  const int neg_qstep = qstep * -1;
  const int y_begin = row_start << blk_log2_y;
  const int y_limit = AVMMIN(row_end << blk_log2_y, pic_height);
  int src_loc[2];

  derive_ccso_sample_pos(src_loc, ccso_stride_ext, filter_sup);
  src_y += CCSO_PADDING_SIZE * ccso_stride_ext + CCSO_PADDING_SIZE;
  src_y += (ccso_stride_ext << (blk_log2_y + y_uv_vscale)) * row_start;
  src_cls0 += (ccso_stride << (blk_log2_y + y_uv_vscale)) * row_start;
  src_cls1 += (ccso_stride << (blk_log2_y + y_uv_vscale)) * row_start;
  for (int y = y_begin; y < y_limit; y += blk_size_y) {
    for (int x = 0; x < pic_width; x += blk_size_x) {
      // check BRU skip in entire CCSO FU, this means no signal needed
      if (bru_is_fu_skipped_mbmi(cm, x >> (MI_SIZE_LOG2 - y_uv_hscale),
                                 y >> (MI_SIZE_LOG2 - y_uv_vscale),
                                 blk_size_x >> (MI_SIZE_LOG2 - y_uv_hscale),
                                 blk_size_y >> (MI_SIZE_LOG2 - y_uv_vscale))) {
        continue;
      }
      // reset begining of FSU
      const uint16_t *src_y_unit = src_y;
      uint8_t *src_unit_0 = src_cls0;
      uint8_t *src_unit_1 = src_cls1;
      const int y_end = AVMMIN(pic_height - y, blk_size_y);
      const int x_end = AVMMIN(pic_width - x, blk_size_x);
      for (int unit_y = 0; unit_y < y_end; unit_y += unit_size_y) {
        for (int unit_x = 0; unit_x < x_end; unit_x += unit_size_x) {
          const int mbmi_idx = get_mi_grid_idx(
              &cm->mi_params, (y + unit_y) >> (MI_SIZE_LOG2 - y_uv_vscale),
              (x + unit_x) >> (MI_SIZE_LOG2 - y_uv_hscale));
          if (cm->bru.enabled &&
              cm->mi_params.mi_grid_base[mbmi_idx]->sb_active_mode !=
                  BRU_ACTIVE_SB) {
            continue;
          }
          ccso_derive_src_block(src_y_unit, src_unit_0, src_unit_1,
                                ccso_stride_ext, ccso_stride, x + unit_x,
                                y + unit_y, pic_width, pic_height, y_uv_hscale,
                                y_uv_vscale, qstep, neg_qstep, src_loc,
                                unit_size_x, unit_size_y, edge_clf);
        }
        // progress FPU
        src_y_unit += (ccso_stride_ext << (unit_log2_y + y_uv_vscale));
        src_unit_0 += (ccso_stride << (unit_log2_y + y_uv_vscale));
        src_unit_1 += (ccso_stride << (unit_log2_y + y_uv_vscale));
      }
    }
    src_y += (ccso_stride_ext << (blk_log2_y + y_uv_vscale));
    src_cls0 += (ccso_stride << (blk_log2_y + y_uv_vscale));
    src_cls1 += (ccso_stride << (blk_log2_y + y_uv_vscale));
  }
}

/* Derive CCSO filter support information */
static void ccso_derive_src_info_lfmt(AV2_COMMON *cm, CcsoCtx *ctx,
                                      MACROBLOCKD *xd) {
  CCSO_PROF_START(pt);
  g_ccso_prof.plain_calls++;
  ccso_lfmt_init(ctx);
  CcsoDeriveArg arg = { cm, ctx, xd };
  const CcsoCtxCommon *const s = &ctx->ccso_cm;
  const int64_t pixels = (int64_t)xd->plane[s->plane].dst.width *
                         xd->plane[s->plane].dst.height;
  const int cap =
      ccso_lfmt_cap_pixels(ctx->lfmt_nthreads, pixels,
                           CCSO_LFMT_GRAIN_NONFUSED);
  g_ccso_prof.class_workers += (unsigned long)cap;
  g_ccso_prof.class_fus +=
      (unsigned long)(((xd->plane[s->plane].dst.width +
                         (1 << s->log2_filter_unit_size_x) - 1) >>
                        s->log2_filter_unit_size_x) *
                      ((xd->plane[s->plane].dst.height +
                         (1 << s->log2_filter_unit_size_y) - 1) >>
                       s->log2_filter_unit_size_y));
  ccso_lfmt_run(ctx, ccso_derive_src_info_rows, &arg, cap);
  CCSO_PROF_END(pt, derive_plain_us);
}

// The class statistics of a filter unit are gathered in local accumulators
// and added to the frame arrays when the unit is done. An accumulator holds
// the sample count in its upper half and the error sum in its lower half, so a
// sample costs one update. Consecutive samples mostly fall into the same
// class; they go to CCSO_CLASS_ACC_TABLES tables in turn, which keeps their
// updates independent of each other.
#define CCSO_CLASS_ACC_TABLES 4
#define CCSO_CLASS_ACC_ONE ((int64_t)1 << 32)

typedef int64_t CcsoClassAcc[CCSO_CLASS_ACC_TABLES][CCSO_CLASS_STATS_ENTRIES];

static INLINE void ccso_class_acc_reset(CcsoClassAcc acc, int num_entries) {
  for (int t = 0; t < CCSO_CLASS_ACC_TABLES; t++)
    memset(acc[t], 0, num_entries * sizeof(acc[t][0]));
}

// Error sum and sample count of one accumulator entry over all tables. The
// error sum of a filter unit fits in 32 bits: a unit has at most 2^16 samples
// of at most 12 bits.
static INLINE void ccso_class_acc_get(CcsoClassAcc acc, int entry, int *err,
                                      int *cnt) {
  int64_t sum = 0;
  for (int t = 0; t < CCSO_CLASS_ACC_TABLES; t++) sum += acc[t][entry];
  *err = (int)(uint32_t)sum;
  *cnt = (int)((sum - *err) >> 32);
}

// Adds one sample to an accumulator table. The entry is (class 0, class 1,
// band); cls0 and cls1 are NULL for the band-offset-only statistics.
static INLINE void ccso_class_acc_add(int64_t *table, int diff,
                                      const uint16_t *luma, const uint8_t *cls0,
                                      const uint8_t *cls1, int luma_pos,
                                      int band_log2, int shift_bits) {
  int entry = luma[luma_pos] >> shift_bits;
  if (cls0 != NULL) {
    entry += (cls0[luma_pos] * CCSO_INPUT_INTERVAL + cls1[luma_pos])
             << band_log2;
  }
  table[entry] += CCSO_CLASS_ACC_ONE + diff;
}

// Adds a row of width samples to the accumulators. The luma sample and the
// classes of sample i are at position i << luma_shift.
static INLINE void ccso_class_acc_add_row(
    CcsoClassAcc acc, const uint16_t *org, const uint16_t *rec,
    const uint16_t *luma, const uint8_t *cls0, const uint8_t *cls1, int width,
    int luma_shift, int band_log2, int shift_bits) {
  int i = 0;
  for (; i + CCSO_CLASS_ACC_TABLES <= width; i += CCSO_CLASS_ACC_TABLES) {
    for (int t = 0; t < CCSO_CLASS_ACC_TABLES; t++) {
      ccso_class_acc_add(acc[t], org[i + t] - rec[i + t], luma, cls0, cls1,
                         (i + t) << luma_shift, band_log2, shift_bits);
    }
  }
  for (; i < width; i++) {
    ccso_class_acc_add(acc[0], org[i] - rec[i], luma, cls0, cls1,
                       i << luma_shift, band_log2, shift_bits);
  }
}

/* Accumulate the residual between original and reconstructed sample for
 * each entry of the LUT over the filter unit rows [row_start, row_end) */
static void ccso_accumulate_class_err(const AV2_COMMON *cm, CcsoCtx *ctx,
                                      MACROBLOCKD *xd, int row_start,
                                      int row_end) {
  CcsoCtxCommon *s = &ctx->ccso_cm;
  const uint8_t shift_bits = ctx->shift_bits;
  const uint8_t *src_cls0 = ctx->src_cls0;
  const uint8_t *src_cls1 = ctx->src_cls1;
  const int pic_height = xd->plane[s->plane].dst.height;
  const int pic_width = xd->plane[s->plane].dst.width;
  const int y_uv_hscale = xd->plane[s->plane].subsampling_x;
  const int y_uv_vscale = xd->plane[s->plane].subsampling_y;
  const uint16_t *src_y = s->ext_rec_y;
  const uint16_t *ref = s->org_uv;
  const uint16_t *dst = s->rec_uv;
  const int blk_log2_y = s->log2_filter_unit_size_y;
  const int blk_log2_x = s->log2_filter_unit_size_x;
  const int blk_size_y = 1 << blk_log2_y;
  const int blk_size_x = 1 << blk_log2_x;
  const int scaled_ext_stride = (ctx->ccso_stride_ext << y_uv_vscale);
  const int scaled_stride = (ctx->ccso_stride << y_uv_vscale);
  const int unit_log2_x = AVMMIN(s->log2_proc_unit_size, blk_log2_x);
  const int unit_size_x = 1 << unit_log2_x;
  const int unit_log2_y = AVMMIN(s->log2_proc_unit_size, blk_log2_y);
  const int unit_size_y = 1 << unit_log2_y;
  const int fb_cols = (pic_width + blk_size_x - 1) >> blk_log2_x;
  const int y_begin = row_start << blk_log2_y;
  const int y_limit = AVMMIN(row_end << blk_log2_y, pic_height);
  // Accumulator entry of a sample: (class 0, class 1, band).
  const int band_log2 = cm->seq_params.bit_depth - shift_bits;
  const int num_entries = (CCSO_INPUT_INTERVAL * CCSO_INPUT_INTERVAL)
                          << band_log2;
  CcsoClassAcc acc;
  assert(band_log2 >= 0 && num_entries <= CCSO_CLASS_STATS_ENTRIES);

  src_y += CCSO_PADDING_SIZE * ctx->ccso_stride_ext + CCSO_PADDING_SIZE;
  ref += (ctx->ccso_stride << blk_log2_y) * row_start;
  dst += (ctx->ccso_stride << blk_log2_y) * row_start;
  src_y += (ctx->ccso_stride_ext << (blk_log2_y + y_uv_vscale)) * row_start;
  src_cls0 += (ctx->ccso_stride << (blk_log2_y + y_uv_vscale)) * row_start;
  src_cls1 += (ctx->ccso_stride << (blk_log2_y + y_uv_vscale)) * row_start;
  for (int y = y_begin; y < y_limit; y += blk_size_y) {
    for (int x = 0; x < pic_width; x += blk_size_x) {
      // Row major index of the filter unit, as the frame wide loop counted
      // them.
      const int fb_idx = (y >> blk_log2_y) * fb_cols + (x >> blk_log2_x);
      if (cm->bru.enabled && !ctx->filter_control[fb_idx]) {
        continue;  // FSU skip
      }
      const int y_end = AVMMIN(pic_height - y, blk_size_y);
      const int x_end = AVMMIN(pic_width - x, blk_size_x);
      // reset temp pointers for sbs
      const uint16_t *ref_unit = ref;
      const uint16_t *dst_unit = dst;
      const uint16_t *src_y_unit = src_y;
      const uint8_t *src_unit0 = src_cls0;
      const uint8_t *src_unit1 = src_cls1;
      ccso_class_acc_reset(acc, num_entries);
      for (int unit_y = 0; unit_y < y_end; unit_y += unit_size_y) {
        for (int unit_x = 0; unit_x < x_end; unit_x += unit_size_x) {
          const int y_end_unit = AVMMIN(pic_height - y - unit_y, unit_size_y);
          const int x_end_unit = AVMMIN(pic_width - x - unit_x, unit_size_x);
          // FPU skip
          const int mbmi_idx = get_mi_grid_idx(
              &cm->mi_params, (y + unit_y) >> (MI_SIZE_LOG2 - y_uv_vscale),
              (x + unit_x) >> (MI_SIZE_LOG2 - y_uv_hscale));
          if (cm->bru.enabled &&
              cm->mi_params.mi_grid_base[mbmi_idx]->sb_active_mode !=
                  BRU_ACTIVE_SB) {
            continue;
          }
          const int x_unit = x + unit_x;
          const int x_luma = x_unit << y_uv_hscale;
          for (int y_start = 0; y_start < y_end_unit; y_start++) {
            const uint16_t *const org = ref_unit + x_unit;
            const uint16_t *const rec = dst_unit + x_unit;
            const uint16_t *const luma = src_y_unit + x_luma;
            const uint8_t *const cls0 = src_unit0 + x_luma;
            const uint8_t *const cls1 = src_unit1 + x_luma;
            ccso_class_acc_add_row(acc, org, rec, luma, cls0, cls1, x_end_unit,
                                   y_uv_hscale, band_log2, shift_bits);
            ref_unit += ctx->ccso_stride;
            dst_unit += ctx->ccso_stride;
            src_y_unit +=
                scaled_ext_stride;  // scaled means already done + y_uv_vscale
            src_unit0 += scaled_stride;
            src_unit1 += scaled_stride;
          }
          ref_unit -= ctx->ccso_stride * y_end_unit;
          dst_unit -= ctx->ccso_stride * y_end_unit;
          src_y_unit -= scaled_ext_stride * y_end_unit;
          src_unit0 -= scaled_stride * y_end_unit;
          src_unit1 -= scaled_stride * y_end_unit;
        }
        // move to next unit (sb) row
        ref_unit += unit_size_y * ctx->ccso_stride;
        dst_unit += unit_size_y * ctx->ccso_stride;
        src_y_unit += scaled_ext_stride * unit_size_y;
        src_unit0 += scaled_stride * unit_size_y;
        src_unit1 += scaled_stride * unit_size_y;
      }
      // Add the statistics of the filter unit to the frame arrays.
      for (int entry = 0; entry < num_entries; entry++) {
        int err, cnt;
        ccso_class_acc_get(acc, entry, &err, &cnt);
        if (cnt == 0) continue;
        const int cls = entry >> band_log2;
        const int d0 = cls / CCSO_INPUT_INTERVAL;
        const int d1 = cls % CCSO_INPUT_INTERVAL;
        const int band_num = entry & ((1 << band_log2) - 1);
        ctx->total_class_err[d0][d1][band_num][fb_idx] += err;
        ctx->total_class_cnt[d0][d1][band_num][fb_idx] += cnt;
      }
    }
    ref += (ctx->ccso_stride << blk_log2_y);
    dst += (ctx->ccso_stride << blk_log2_y);
    src_y += (ctx->ccso_stride_ext << (blk_log2_y + y_uv_vscale));
    src_cls0 += (ctx->ccso_stride << (blk_log2_y + y_uv_vscale));
    src_cls1 += (ctx->ccso_stride << (blk_log2_y + y_uv_vscale));
  }
}

/* Compute the aggregated residual between original and reconstructed sample for
 * each entry of the LUT */
static void ccso_pre_compute_class_err(const AV2_COMMON *cm, CcsoCtx *ctx,
                                       MACROBLOCKD *xd) {
  CCSO_PROF_START(pt);
  g_ccso_prof.class_err_calls++;
  CcsoCtxCommon *s = &ctx->ccso_cm;
  const uint8_t shift_bits = ctx->shift_bits;
  const uint8_t init_shift_bits = ctx->init_shift_bits;
  const int sb_count = s->sb_count;
  const int stats_stride = ctx->stats_stride;
  const int max_band = 1 << (cm->seq_params.bit_depth - shift_bits);

  for (int d0 = 0; d0 < ctx->max_edge_interval; d0++) {
    for (int d1 = 0; d1 < ctx->max_edge_interval; d1++) {
      av2_zero_array(ctx->total_class_err[d0][d1][0],
                     max_band * stats_stride);
      av2_zero_array(ctx->total_class_cnt[d0][d1][0],
                     max_band * stats_stride);
    }
  }
  // Error and count of previously computed bands are reused to compute
  // error and count of the new lower bands.
  if ((init_shift_bits != shift_bits) && reuse_ccso_class_info(cm)) {
    const int num_bins_to_be_summed = 1 << (shift_bits - init_shift_bits);
    for (int d0 = 0; d0 < ctx->max_edge_interval; d0++) {
      for (int d1 = 0; d1 < ctx->max_edge_interval; d1++) {
        for (int fb_cnt = 0; fb_cnt < sb_count; fb_cnt++) {
          for (int band_num = 0; band_num < max_band; band_num++) {
            const int bin_index = (band_num * num_bins_to_be_summed);
            for (int cur_bin_index = bin_index;
                 cur_bin_index < bin_index + num_bins_to_be_summed;
                 cur_bin_index++) {
              ctx->total_class_err[d0][d1][band_num][fb_cnt] +=
                  ctx->reuse_total_class_err[d0][d1][cur_bin_index][fb_cnt];

              ctx->total_class_cnt[d0][d1][band_num][fb_cnt] +=
                  ctx->reuse_total_class_cnt[d0][d1][cur_bin_index][fb_cnt];
            }
          }
        }
      }
    }
    CCSO_PROF_END(pt, class_err_us);
    return;
  }

  ccso_run_rows(cm, ctx, xd, CCSO_JOB_CLASS_ERR, 0, NULL, NULL, NULL);

  // Store the computed error and count to reuse the same for a given band
  if (reuse_ccso_class_info(cm)) {
    for (int d0 = 0; d0 < ctx->max_edge_interval; ++d0) {
      for (int d1 = 0; d1 < ctx->max_edge_interval; ++d1) {
        av2_copy_array(ctx->reuse_total_class_err[d0][d1][0],
                       ctx->total_class_err[d0][d1][0],
                       max_band * stats_stride);
        av2_copy_array(ctx->reuse_total_class_cnt[d0][d1][0],
                       ctx->total_class_cnt[d0][d1][0],
                       max_band * stats_stride);
      }
    }
  }
  CCSO_PROF_END(pt, class_err_us);
}

// Fused sample-class derivation and class-statistics accumulation for edge_clf
// 0. Produces the same src_cls0/src_cls1 and total_class_*/reuse_total_class_*
// contents as ccso_derive_src_info() followed by
// ccso_pre_compute_class_err() at the finest band, but in a single pass over
// the picture. Only used when the class statistics are reusable (BRU off).
typedef struct {
  AV2_COMMON *cm;
  CcsoCtx *ctx;
  MACROBLOCKD *xd;
  bool store_classes;
  int dual_qstep;       // second quantizer threshold, or -1 for single
  int alt_band_offset;  // band offset of the secondary statistics rows
} CcsoFusedArg;

// Fused class derivation/statistics for a stripe of filter-unit block rows.
// The total_class_* arrays are indexed by the global filter-unit index, so each
// worker writes only its own columns.
static void ccso_derive_fused_rows(void *argp, int worker, int nthreads) {
  CcsoFusedArg *arg = (CcsoFusedArg *)argp;
  AV2_COMMON *cm = arg->cm;
  CcsoCtx *ctx = arg->ctx;
  MACROBLOCKD *xd = arg->xd;
  const bool store_classes = arg->store_classes;
  const bool dual = arg->dual_qstep >= 0;
  CcsoCtxCommon *s = &ctx->ccso_cm;
  const uint8_t shift_bits = ctx->shift_bits;
  const uint16_t qstep = quant_sz[ctx->scale_idx][ctx->quant_idx];
  const int neg_qstep = -(int)qstep;
  const int qstep_b = arg->dual_qstep;
  const int neg_qstep_b = -qstep_b;
  const int alt_band_offset = arg->alt_band_offset;
  const int num_banks = dual ? 8 : 4;
  const int pic_height = xd->plane[s->plane].dst.height;
  const int pic_width = xd->plane[s->plane].dst.width;
  const int y_uv_hscale = xd->plane[s->plane].subsampling_x;
  const int y_uv_vscale = xd->plane[s->plane].subsampling_y;
  const int blk_log2_y = s->log2_filter_unit_size_y;
  const int blk_log2_x = s->log2_filter_unit_size_x;
  const int blk_size_y = 1 << blk_log2_y;
  const int blk_size_x = 1 << blk_log2_x;
  const int scaled_ext_stride = (ctx->ccso_stride_ext << y_uv_vscale);
  const int scaled_stride = (ctx->ccso_stride << y_uv_vscale);
  const int unit_log2_x = AVMMIN(s->log2_proc_unit_size, blk_log2_x);
  const int unit_size_x = 1 << unit_log2_x;
  const int unit_log2_y = AVMMIN(s->log2_proc_unit_size, blk_log2_y);
  const int unit_size_y = 1 << unit_log2_y;
  const int num_fb_h = (pic_width + blk_size_x - 1) >> blk_log2_x;
  const int num_rows = (pic_height + blk_size_y - 1) >> blk_log2_y;
  const int row_stride = ctx->ccso_stride << blk_log2_y;
  const int row_stride_y = ctx->ccso_stride_ext << (blk_log2_y + y_uv_vscale);
  const int row_stride_c = ctx->ccso_stride << (blk_log2_y + y_uv_vscale);
  const int max_band = 1 << (cm->seq_params.bit_depth - shift_bits);
  const int num_bins = max_band * 9;
  const int num_chunks = (num_bins + 7) >> 3;
  const uint16_t all_chunks = (uint16_t)((1u << num_chunks) - 1);
  uint16_t touched[8] = { all_chunks, all_chunks, all_chunks, all_chunks,
                          all_chunks, all_chunks, all_chunks, all_chunks };
  int local_err[8][CCSO_BAND_NUM * 9];
  int local_cnt[8][CCSO_BAND_NUM * 9];
  int src_loc[2];

  derive_ccso_sample_pos(src_loc, ctx->ccso_stride_ext,
                         ctx->ext_filter_support);

  const int num_fus = num_rows * num_fb_h;
  if (worker == 0) {
    const int stats_stride = ctx->stats_stride;
    for (int d0 = 0; d0 < ctx->max_edge_interval; ++d0) {
      for (int d1 = 0; d1 < ctx->max_edge_interval; ++d1) {
        for (int band = 0; band < max_band; ++band) {
          for (int fb = num_fus; fb < stats_stride; ++fb) {
            ctx->total_class_err[d0][d1][band][fb] = 0;
            ctx->total_class_cnt[d0][d1][band][fb] = 0;
            ctx->reuse_total_class_err[d0][d1][band][fb] = 0;
            ctx->reuse_total_class_cnt[d0][d1][band][fb] = 0;
          }
        }
        if (dual) {
          for (int band = max_band; band < 2 * max_band; ++band) {
            for (int fb = num_fus; fb < stats_stride; ++fb) {
              ctx->total_class_err[d0][d1][band][fb] = 0;
              ctx->total_class_cnt[d0][d1][band][fb] = 0;
            }
          }
        }
      }
    }
  }
  const int f0 = (int)(((int64_t)num_fus * worker) / nthreads);
  const int f1 = (int)(((int64_t)num_fus * (worker + 1)) / nthreads);
  for (int fu = f0; fu < f1; ++fu) {
    const int r = fu / num_fb_h;
    const int c = fu - r * num_fb_h;
    const int y = r * blk_size_y;
    const int x = c * blk_size_x;
    const int fb = fu;
    for (int d0 = 0; d0 < ctx->max_edge_interval; ++d0) {
      for (int d1 = 0; d1 < ctx->max_edge_interval; ++d1) {
        for (int band = 0; band < max_band; ++band) {
          ctx->total_class_err[d0][d1][band][fb] = 0;
          ctx->total_class_cnt[d0][d1][band][fb] = 0;
        }
        if (dual) {
          for (int band = alt_band_offset; band < alt_band_offset + max_band;
               ++band) {
            ctx->total_class_err[d0][d1][band][fb] = 0;
            ctx->total_class_cnt[d0][d1][band][fb] = 0;
          }
        }
      }
    }
    const uint16_t *ref = s->org_uv + (int64_t)r * row_stride;
    const uint16_t *dst = s->rec_uv + (int64_t)r * row_stride;
    const uint16_t *src_y = s->ext_rec_y +
                            CCSO_PADDING_SIZE * ctx->ccso_stride_ext +
                            CCSO_PADDING_SIZE + (int64_t)r * row_stride_y;
    uint8_t *src_cls0 = ctx->src_cls0 + (int64_t)r * row_stride_c;
    uint8_t *src_cls1 = ctx->src_cls1 + (int64_t)r * row_stride_c;
    {
      // Only the chunks of eight histogram cells touched by the previous
      // filter unit can hold stale values in this worker's stack arrays.
      for (int bank = 0; bank < num_banks; ++bank) {
        const uint16_t m = touched[bank];
        touched[bank] = 0;
        if (!m) continue;
        if (__builtin_popcount((unsigned)m) * 2 >= num_chunks) {
          memset(local_err[bank], 0, num_bins * sizeof(*local_err[bank]));
          memset(local_cnt[bank], 0, num_bins * sizeof(*local_cnt[bank]));
        } else {
          uint16_t bits = m;
          while (bits) {
            const int chunk = __builtin_ctz((unsigned)bits);
            bits = (uint16_t)(bits & (bits - 1));
            const int first = chunk << 3;
            const int n = AVMMIN(8, num_bins - first);
            memset(&local_err[bank][first], 0, n * sizeof(int));
            memset(&local_cnt[bank][first], 0, n * sizeof(int));
          }
        }
      }
      const int y_end = AVMMIN(pic_height - y, blk_size_y);
      const int x_end = AVMMIN(pic_width - x, blk_size_x);
      const uint16_t *ref_unit = ref;
      const uint16_t *dst_unit = dst;
      const uint16_t *src_y_unit = src_y;
      uint8_t *src_unit0 = src_cls0;
      uint8_t *src_unit1 = src_cls1;
      for (int unit_y = 0; unit_y < y_end; unit_y += unit_size_y) {
        for (int unit_x = 0; unit_x < x_end; unit_x += unit_size_x) {
          const int y_end_unit = AVMMIN(pic_height - y - unit_y, unit_size_y);
          const int x_end_unit = AVMMIN(pic_width - x - unit_x, unit_size_x);
          for (int y_start = 0; y_start < y_end_unit; y_start++) {
            if (store_classes) {
              assert(!dual);
              for (int x_start = 0; x_start < x_end_unit; x_start++) {
                const int idx = (x + unit_x + x_start) << y_uv_hscale;
                const uint16_t *px = src_y_unit + idx;
                const int diff0 = px[src_loc[0]] - px[0];
                const int diff1 = px[src_loc[1]] - px[0];
                const int cls0 =
                    diff0 > (int)qstep ? 2 : (diff0 < neg_qstep ? 0 : 1);
                const int cls1 =
                    diff1 > (int)qstep ? 2 : (diff1 < neg_qstep ? 0 : 1);
                src_unit0[idx] = (uint8_t)cls0;
                src_unit1[idx] = (uint8_t)cls1;
                const int band_num = px[0] >> shift_bits;
                const int bin = band_num * 9 + cls0 * 3 + cls1;
                const int x_off = x + unit_x + x_start;
                const int bank = x_start & 3;
                local_err[bank][bin] += ref_unit[x_off] - dst_unit[x_off];
                local_cnt[bank][bin]++;
              }
            } else {
              int x_start = 0;
#if defined(__aarch64__)
              const int16x8_t vqstep = vdupq_n_s16((int16_t)qstep);
              const int16x8_t vneg_qstep = vdupq_n_s16((int16_t)neg_qstep);
              const int16x8_t vqstep_b = vdupq_n_s16((int16_t)qstep_b);
              const int16x8_t vneg_qstep_b = vdupq_n_s16((int16_t)neg_qstep_b);
              const int16x8_t vshift = vdupq_n_s16((int16_t)-shift_bits);
              const uint16x8_t vcls0 = vdupq_n_u16(0);
              const uint16x8_t vcls1 = vdupq_n_u16(1);
              const uint16x8_t vcls2 = vdupq_n_u16(2);
              for (; x_start + 8 <= x_end_unit; x_start += 8) {
                const int x_off = x + unit_x + x_start;
                const uint16_t *const pc = src_y_unit + (x_off << y_uv_hscale);
                uint16x8_t vc, v0, v1;
                if (y_uv_hscale) {
                  vc = vld2q_u16(pc).val[0];
                  v0 = vld2q_u16(pc + src_loc[0]).val[0];
                  v1 = vld2q_u16(pc + src_loc[1]).val[0];
                } else {
                  vc = vld1q_u16(pc);
                  v0 = vld1q_u16(pc + src_loc[0]);
                  v1 = vld1q_u16(pc + src_loc[1]);
                }
                const int16x8_t vc_s = vreinterpretq_s16_u16(vc);
                const int16x8_t d0 =
                    vsubq_s16(vreinterpretq_s16_u16(v0), vc_s);
                const int16x8_t d1 =
                    vsubq_s16(vreinterpretq_s16_u16(v1), vc_s);
                const uint16x8_t gt0 = vcgtq_s16(d0, vqstep);
                const uint16x8_t lt0 = vcltq_s16(d0, vneg_qstep);
                const uint16x8_t gt1 = vcgtq_s16(d1, vqstep);
                const uint16x8_t lt1 = vcltq_s16(d1, vneg_qstep);
                uint16x8_t cls0v = vbslq_u16(gt0, vcls2, vcls1);
                cls0v = vbslq_u16(lt0, vcls0, cls0v);
                uint16x8_t cls1v = vbslq_u16(gt1, vcls2, vcls1);
                cls1v = vbslq_u16(lt1, vcls0, cls1v);
                const uint16x8_t band = vshlq_u16(vc, vshift);
                uint16x8_t binv = vmulq_n_u16(band, 9);
                binv = vmlaq_n_u16(binv, cls0v, 3);
                binv = vaddq_u16(binv, cls1v);
                uint16x8_t binv_b = binv;
                if (dual) {
                  const uint16x8_t gt0b = vcgtq_s16(d0, vqstep_b);
                  const uint16x8_t lt0b = vcltq_s16(d0, vneg_qstep_b);
                  const uint16x8_t gt1b = vcgtq_s16(d1, vqstep_b);
                  const uint16x8_t lt1b = vcltq_s16(d1, vneg_qstep_b);
                  uint16x8_t cls0bv = vbslq_u16(gt0b, vcls2, vcls1);
                  cls0bv = vbslq_u16(lt0b, vcls0, cls0bv);
                  uint16x8_t cls1bv = vbslq_u16(gt1b, vcls2, vcls1);
                  cls1bv = vbslq_u16(lt1b, vcls0, cls1bv);
                  binv_b = vmulq_n_u16(band, 9);
                  binv_b = vmlaq_n_u16(binv_b, cls0bv, 3);
                  binv_b = vaddq_u16(binv_b, cls1bv);
                }
                const int16x8_t vdiff = vsubq_s16(
                    vreinterpretq_s16_u16(vld1q_u16(ref_unit + x_off)),
                    vreinterpretq_s16_u16(vld1q_u16(dst_unit + x_off)));
                const bool same_a = vminvq_u16(binv) == vmaxvq_u16(binv);
                const bool same_b =
                    !dual || vminvq_u16(binv_b) == vmaxvq_u16(binv_b);
                uint16_t bins[8];
                uint16_t bins_b[8];
                int16_t diffs[8];
                if (!same_a || (dual && !same_b)) vst1q_s16(diffs, vdiff);
                if (same_a) {
                  const int bin = vgetq_lane_u16(binv, 0);
                  const int bank = (x_start >> 3) & 3;
                  local_err[bank][bin] += vaddlvq_s16(vdiff);
                  local_cnt[bank][bin] += 8;
                } else {
                  vst1q_u16(bins, binv);
                  for (int k = 0; k < 8; ++k) {
                    const int bin = bins[k];
                    const int bank = (x_start + k) & 3;
                    local_err[bank][bin] += diffs[k];
                    local_cnt[bank][bin]++;
                  }
                }
                if (dual) {
                  if (same_b) {
                    const int bin = vgetq_lane_u16(binv_b, 0);
                    const int bank = 4 + ((x_start >> 3) & 3);
                    local_err[bank][bin] += vaddlvq_s16(vdiff);
                    local_cnt[bank][bin] += 8;
                  } else {
                    vst1q_u16(bins_b, binv_b);
                    for (int k = 0; k < 8; ++k) {
                      const int bin = bins_b[k];
                      const int bank = 4 + ((x_start + k) & 3);
                      local_err[bank][bin] += diffs[k];
                      local_cnt[bank][bin]++;
                    }
                  }
                }
              }
#endif
              for (; x_start < x_end_unit; x_start++) {
                const int idx = (x + unit_x + x_start) << y_uv_hscale;
                const uint16_t *px = src_y_unit + idx;
                const int diff0 = px[src_loc[0]] - px[0];
                const int diff1 = px[src_loc[1]] - px[0];
                const int cls0 =
                    diff0 > (int)qstep ? 2 : (diff0 < neg_qstep ? 0 : 1);
                const int cls1 =
                    diff1 > (int)qstep ? 2 : (diff1 < neg_qstep ? 0 : 1);
                const int band_num = px[0] >> shift_bits;
                const int bin = band_num * 9 + cls0 * 3 + cls1;
                const int x_off = x + unit_x + x_start;
                const int bank = x_start & 3;
                const int res = ref_unit[x_off] - dst_unit[x_off];
                local_err[bank][bin] += res;
                local_cnt[bank][bin]++;
                if (dual) {
                  const int cls0_b =
                      diff0 > qstep_b ? 2 : (diff0 < neg_qstep_b ? 0 : 1);
                  const int cls1_b =
                      diff1 > qstep_b ? 2 : (diff1 < neg_qstep_b ? 0 : 1);
                  const int bin_b = band_num * 9 + cls0_b * 3 + cls1_b;
                  local_err[bank + 4][bin_b] += res;
                  local_cnt[bank + 4][bin_b]++;
                }
              }
            }
            ref_unit += ctx->ccso_stride;
            dst_unit += ctx->ccso_stride;
            src_y_unit += scaled_ext_stride;
            src_unit0 += scaled_stride;
            src_unit1 += scaled_stride;
          }
          ref_unit -= ctx->ccso_stride * y_end_unit;
          dst_unit -= ctx->ccso_stride * y_end_unit;
          src_y_unit -= scaled_ext_stride * y_end_unit;
          src_unit0 -= scaled_stride * y_end_unit;
          src_unit1 -= scaled_stride * y_end_unit;
        }
        ref_unit += unit_size_y * ctx->ccso_stride;
        dst_unit += unit_size_y * ctx->ccso_stride;
        src_y_unit += scaled_ext_stride * unit_size_y;
        src_unit0 += scaled_stride * unit_size_y;
        src_unit1 += scaled_stride * unit_size_y;
      }
      // Scatter the filter-unit-local histograms once into the band-major
      // per-FU statistics layout.
      for (int band = 0; band < max_band; ++band) {
        for (int c0 = 0; c0 < 3; ++c0) {
          for (int c1 = 0; c1 < 3; ++c1) {
            const int bin = band * 9 + c0 * 3 + c1;
            const uint16_t chunk_bit = (uint16_t)(1u << (bin >> 3));
            {
              const int n0 = local_cnt[0][bin];
              const int n1 = local_cnt[1][bin];
              const int n2 = local_cnt[2][bin];
              const int n3 = local_cnt[3][bin];
              const int cnt = n0 + n1 + n2 + n3;
              if (cnt) {
                if (n0) touched[0] |= chunk_bit;
                if (n1) touched[1] |= chunk_bit;
                if (n2) touched[2] |= chunk_bit;
                if (n3) touched[3] |= chunk_bit;
                const int err = local_err[0][bin] + local_err[1][bin] +
                                local_err[2][bin] + local_err[3][bin];
                ctx->total_class_err[c0][c1][band][fb] += err;
                ctx->total_class_cnt[c0][c1][band][fb] += cnt;
              }
            }
            if (dual) {
              const int n0 = local_cnt[4][bin];
              const int n1 = local_cnt[5][bin];
              const int n2 = local_cnt[6][bin];
              const int n3 = local_cnt[7][bin];
              const int cnt = n0 + n1 + n2 + n3;
              if (cnt) {
                if (n0) touched[4] |= chunk_bit;
                if (n1) touched[5] |= chunk_bit;
                if (n2) touched[6] |= chunk_bit;
                if (n3) touched[7] |= chunk_bit;
                const int err = local_err[4][bin] + local_err[5][bin] +
                                local_err[6][bin] + local_err[7][bin];
                const int alt_band = band + alt_band_offset;
                ctx->total_class_err[c0][c1][alt_band][fb] += err;
                ctx->total_class_cnt[c0][c1][alt_band][fb] += cnt;
              }
            }
          }
        }
      }
    }
    for (int d0 = 0; d0 < ctx->max_edge_interval; ++d0) {
      for (int d1 = 0; d1 < ctx->max_edge_interval; ++d1) {
        for (int band = 0; band < max_band; ++band) {
          ctx->reuse_total_class_err[d0][d1][band][fb] =
              ctx->total_class_err[d0][d1][band][fb];
          ctx->reuse_total_class_cnt[d0][d1][band][fb] =
              ctx->total_class_cnt[d0][d1][band][fb];
        }
      }
    }
  }
}

static void ccso_derive_src_info_and_class_err(AV2_COMMON *cm, CcsoCtx *ctx,
                                               MACROBLOCKD *xd,
                                               bool store_classes, int dual_qstep) {
  CCSO_PROF_START(pt);
  g_ccso_prof.fused_calls++;
  assert(!cm->bru.enabled);
  assert(ctx->edge_clf == 0);
  assert(!(store_classes && dual_qstep >= 0));
  const int max_band = 1 << (cm->seq_params.bit_depth - ctx->shift_bits);

  ccso_lfmt_init(ctx);
  CcsoFusedArg arg = { cm, ctx,       xd,       store_classes,
                       dual_qstep, max_band };
  const CcsoCtxCommon *const s = &ctx->ccso_cm;
  const int64_t pixels = (int64_t)xd->plane[s->plane].dst.width *
                         xd->plane[s->plane].dst.height;
  const int64_t grain =
      store_classes ? CCSO_LFMT_GRAIN_STORE_CLASSES
                    : (dual_qstep >= 0 ? CCSO_LFMT_GRAIN_DUAL
                                       : CCSO_LFMT_GRAIN_FUSED);
  const int cap = ccso_lfmt_cap_pixels(ctx->lfmt_nthreads, pixels, grain);
  g_ccso_prof.class_workers += (unsigned long)cap;
  g_ccso_prof.class_fus +=
      (unsigned long)(((xd->plane[s->plane].dst.width +
                         (1 << s->log2_filter_unit_size_x) - 1) >>
                        s->log2_filter_unit_size_x) *
                      ((xd->plane[s->plane].dst.height +
                         (1 << s->log2_filter_unit_size_y) - 1) >>
                       s->log2_filter_unit_size_y));
  ccso_lfmt_run(ctx, ccso_derive_fused_rows, &arg, cap);
  CCSO_PROF_END(pt, derive_fused_us);
}

// Computes the BO class histogram for the finest band resolution
// (CCSO_BAND_NUM bands) in a single pass over the picture. The histogram is
// accumulated for every filter unit: the per-candidate filter-unit skip is
// applied when the coarser level is derived, so the fine histogram only
// depends on the picture and is shared by all BO candidates of the plane.
typedef struct {
  const AV2_COMMON *cm;
  CcsoCtx *ctx;
  MACROBLOCKD *xd;
  int shift_bits;
  int num_rows;
  int num_fb_h;
  int pic_width;
  int pic_height;
  int y_uv_hscale;
  int y_uv_vscale;
  int blk_log2_x;
  int blk_log2_y;
  int blk_size_x;
  int blk_size_y;
  int unit_size_x;
  int unit_size_y;
  const uint16_t *src_y_base;
} CcsoBoFineArg;

static void ccso_pre_compute_class_err_bo_fine_rows(void *argp, int worker,
                                                    int nthreads) {
  const CcsoBoFineArg *arg = (const CcsoBoFineArg *)argp;
  const AV2_COMMON *cm = arg->cm;
  CcsoCtx *ctx = arg->ctx;
  const int shift_bits = arg->shift_bits;
  const int ccso_stride = ctx->ccso_stride;
  const int ccso_stride_ext = ctx->ccso_stride_ext;
  const int stats_stride = ctx->stats_stride;
  const int scaled_ext_stride = (ccso_stride_ext << arg->y_uv_vscale);
  const int band_log2 = cm->seq_params.bit_depth - shift_bits;
  const int num_entries = 1 << band_log2;
  CcsoClassAcc acc;
  assert(band_log2 >= 0 && num_entries <= CCSO_BAND_NUM);
  const int r0 = (int)(((int64_t)arg->num_rows * worker) / nthreads);
  const int r1 = (int)(((int64_t)arg->num_rows * (worker + 1)) / nthreads);
  for (int r = r0; r < r1; ++r) {
    const int y = r * arg->blk_size_y;
    const int y_end = AVMMIN(arg->pic_height - y, arg->blk_size_y);
    for (int c = 0; c < arg->num_fb_h; ++c) {
      const int x = c * arg->blk_size_x;
      const int fb = r * arg->num_fb_h + c;
      const int x_end = AVMMIN(arg->pic_width - x, arg->blk_size_x);
      for (int band = 0; band < CCSO_BAND_NUM; ++band) {
        ctx->bo_fine_err_slab[band * stats_stride + fb] = 0;
        ctx->bo_fine_cnt_slab[band * stats_stride + fb] = 0;
      }
      ccso_class_acc_reset(acc, num_entries);
      for (int unit_y = 0; unit_y < y_end; unit_y += arg->unit_size_y) {
        const int y_abs = y + unit_y;
        const uint16_t *ref_row =
            ctx->ccso_cm.org_uv + (int64_t)y_abs * ccso_stride;
        const uint16_t *dst_row =
            ctx->ccso_cm.rec_uv + (int64_t)y_abs * ccso_stride;
        const uint16_t *src_row =
            arg->src_y_base +
            ((int64_t)y_abs << arg->y_uv_vscale) * ccso_stride_ext;
        for (int unit_x = 0; unit_x < x_end; unit_x += arg->unit_size_x) {
          const int y_end_unit =
              AVMMIN(arg->pic_height - y_abs, arg->unit_size_y);
          const int x_end_unit =
              AVMMIN(arg->pic_width - x - unit_x, arg->unit_size_x);
          const int mbmi_idx = get_mi_grid_idx(
              &cm->mi_params,
              y_abs >> (MI_SIZE_LOG2 - arg->y_uv_vscale),
              (x + unit_x) >> (MI_SIZE_LOG2 - arg->y_uv_hscale));
          if (cm->bru.enabled &&
              cm->mi_params.mi_grid_base[mbmi_idx]->sb_active_mode !=
                  BRU_ACTIVE_SB) {
            continue;
          }
          const int x_unit = x + unit_x;
          const int x_luma = x_unit << arg->y_uv_hscale;
          for (int y_start = 0; y_start < y_end_unit; y_start++) {
            const uint16_t *const ref_unit =
                ref_row + (int64_t)y_start * ccso_stride + x_unit;
            const uint16_t *const dst_unit =
                dst_row + (int64_t)y_start * ccso_stride + x_unit;
            const uint16_t *const src_y_unit =
                src_row + (int64_t)y_start * scaled_ext_stride + x_luma;
            ccso_class_acc_add_row(acc, ref_unit, dst_unit, src_y_unit, NULL,
                                   NULL, x_end_unit, arg->y_uv_hscale,
                                   band_log2, shift_bits);
          }
        }
      }
      // Add the statistics of the filter unit to the fine slab.
      for (int band_num = 0; band_num < num_entries; band_num++) {
        int err, cnt;
        ccso_class_acc_get(acc, band_num, &err, &cnt);
        if (cnt == 0) continue;
        ctx->bo_fine_err_slab[band_num * stats_stride + fb] += err;
        ctx->bo_fine_cnt_slab[band_num * stats_stride + fb] += cnt;
      }
    }
  }
}

static void ccso_pre_compute_class_err_bo_fine(const AV2_COMMON *cm,
                                               CcsoCtx *ctx, MACROBLOCKD *xd) {
  CcsoCtxCommon *s = &ctx->ccso_cm;
  const int shift_bits =
      cm->seq_params.bit_depth - avm_ceil_log2(CCSO_BAND_NUM);
  const int pic_height = xd->plane[s->plane].dst.height;
  const int pic_width = xd->plane[s->plane].dst.width;
  const int blk_log2_y = s->log2_filter_unit_size_y;
  const int blk_log2_x = s->log2_filter_unit_size_x;
  const int blk_size_y = 1 << blk_log2_y;
  const int blk_size_x = 1 << blk_log2_x;
  const int unit_log2_x = AVMMIN(s->log2_proc_unit_size, blk_log2_x);
  const int unit_log2_y = AVMMIN(s->log2_proc_unit_size, blk_log2_y);
  const int num_rows = (pic_height + blk_size_y - 1) >> blk_log2_y;
  const int num_fb_h = (pic_width + blk_size_x - 1) >> blk_log2_x;
  const int num_fus = num_rows * num_fb_h;
  const int stats_stride = ctx->stats_stride;
  for (int band = 0; band < CCSO_BAND_NUM; ++band) {
    for (int fb = AVMMIN(num_fus, stats_stride); fb < stats_stride; ++fb) {
      ctx->bo_fine_err_slab[band * stats_stride + fb] = 0;
      ctx->bo_fine_cnt_slab[band * stats_stride + fb] = 0;
    }
  }
  CcsoBoFineArg arg = {
    cm,
    ctx,
    xd,
    shift_bits,
    num_rows,
    num_fb_h,
    pic_width,
    pic_height,
    xd->plane[s->plane].subsampling_x,
    xd->plane[s->plane].subsampling_y,
    blk_log2_x,
    blk_log2_y,
    blk_size_x,
    blk_size_y,
    1 << unit_log2_x,
    1 << unit_log2_y,
    s->ext_rec_y + CCSO_PADDING_SIZE * ctx->ccso_stride_ext +
        CCSO_PADDING_SIZE,
  };
  ccso_lfmt_init(ctx);
  const int cap = AVMMAX(1, AVMMIN(ctx->lfmt_nthreads, num_rows));
  ccso_lfmt_run(ctx, ccso_pre_compute_class_err_bo_fine_rows, &arg, cap);
}

// Accumulates the band-offset-only class statistics, where band_num =
// luma >> shift_bits, over the filter unit rows [row_start, row_end).
static void ccso_accumulate_class_err_bo(const AV2_COMMON *cm, CcsoCtx *ctx,
                                         MACROBLOCKD *xd,
                                         const uint8_t shift_bits,
                                         int row_start, int row_end) {
  CcsoCtxCommon *s = &ctx->ccso_cm;
  const int pic_height = xd->plane[s->plane].dst.height;
  const int pic_width = xd->plane[s->plane].dst.width;
  const int y_uv_hscale = xd->plane[s->plane].subsampling_x;
  const int y_uv_vscale = xd->plane[s->plane].subsampling_y;
  const uint16_t *src_y = s->ext_rec_y;
  const uint16_t *ref = s->org_uv;
  const uint16_t *dst = s->rec_uv;
  const int blk_log2_y = s->log2_filter_unit_size_y;
  const int blk_log2_x = s->log2_filter_unit_size_x;
  const int blk_size_y = 1 << blk_log2_y;
  const int blk_size_x = 1 << blk_log2_x;
  const int scaled_ext_stride = (ctx->ccso_stride_ext << y_uv_vscale);
  const int unit_log2_x = AVMMIN(s->log2_proc_unit_size, blk_log2_x);
  const int unit_size_x = 1 << unit_log2_x;
  const int unit_log2_y = AVMMIN(s->log2_proc_unit_size, blk_log2_y);
  const int unit_size_y = 1 << unit_log2_y;
  const int fb_cols = (pic_width + blk_size_x - 1) >> blk_log2_x;
  const int y_begin = row_start << blk_log2_y;
  const int y_limit = AVMMIN(row_end << blk_log2_y, pic_height);
  // Accumulator entry of a sample: its band.
  const int band_log2 = cm->seq_params.bit_depth - shift_bits;
  const int num_entries = 1 << band_log2;
  CcsoClassAcc acc;
  assert(band_log2 >= 0 && num_entries <= CCSO_BAND_NUM);

  src_y += CCSO_PADDING_SIZE * ctx->ccso_stride_ext + CCSO_PADDING_SIZE;
  ref += (ctx->ccso_stride << blk_log2_y) * row_start;
  dst += (ctx->ccso_stride << blk_log2_y) * row_start;
  src_y += (ctx->ccso_stride_ext << (blk_log2_y + y_uv_vscale)) * row_start;
  for (int y = y_begin; y < y_limit; y += blk_size_y) {
    for (int x = 0; x < pic_width; x += blk_size_x) {
      // Row major index of the filter unit, as the frame wide loop counted
      // them.
      const int fb_idx = (y >> blk_log2_y) * fb_cols + (x >> blk_log2_x);
      assert(ctx->filter_control);
      if (cm->bru.enabled && !ctx->filter_control[fb_idx]) {
        continue;
      }
      const int y_end = AVMMIN(pic_height - y, blk_size_y);
      const int x_end = AVMMIN(pic_width - x, blk_size_x);
      assert(ctx->filter_control);
      // reset temp pointers for sbs
      const uint16_t *ref_unit = ref;
      const uint16_t *dst_unit = dst;
      const uint16_t *src_y_unit = src_y;
      ccso_class_acc_reset(acc, num_entries);
      for (int unit_y = 0; unit_y < y_end; unit_y += unit_size_y) {
        for (int unit_x = 0; unit_x < x_end; unit_x += unit_size_x) {
          const int y_end_unit = AVMMIN(pic_height - y - unit_y, unit_size_y);
          const int x_end_unit = AVMMIN(pic_width - x - unit_x, unit_size_x);
          const int mbmi_idx = get_mi_grid_idx(
              &cm->mi_params, (y + unit_y) >> (MI_SIZE_LOG2 - y_uv_vscale),
              (x + unit_x) >> (MI_SIZE_LOG2 - y_uv_hscale));
          if (cm->bru.enabled &&
              cm->mi_params.mi_grid_base[mbmi_idx]->sb_active_mode !=
                  BRU_ACTIVE_SB) {
            continue;
          }
          const int x_unit = x + unit_x;
          for (int y_start = 0; y_start < y_end_unit; y_start++) {
            ccso_class_acc_add_row(acc, ref_unit + x_unit, dst_unit + x_unit,
                                   src_y_unit + (x_unit << y_uv_hscale), NULL,
                                   NULL, x_end_unit, y_uv_hscale, band_log2,
                                   shift_bits);
            ref_unit += ctx->ccso_stride;
            dst_unit += ctx->ccso_stride;
            src_y_unit += scaled_ext_stride;
          }
          ref_unit -= ctx->ccso_stride * y_end_unit;
          dst_unit -= ctx->ccso_stride * y_end_unit;
          src_y_unit -= scaled_ext_stride * y_end_unit;
        }

        // move to next unit (sb) row
        ref_unit += unit_size_y * ctx->ccso_stride;
        dst_unit += unit_size_y * ctx->ccso_stride;
        src_y_unit += unit_size_y * scaled_ext_stride;
      }
      // Add the statistics of the filter unit to the frame arrays.
      for (int band_num = 0; band_num < num_entries; band_num++) {
        int err, cnt;
        ccso_class_acc_get(acc, band_num, &err, &cnt);
        if (cnt == 0) continue;
        ctx->total_class_err_bo[band_num][fb_idx] += err;
        ctx->total_class_cnt_bo[band_num][fb_idx] += cnt;
      }
    }
    ref += (ctx->ccso_stride << blk_log2_y);
    dst += (ctx->ccso_stride << blk_log2_y);
    src_y += (ctx->ccso_stride_ext << (blk_log2_y + y_uv_vscale));
  }
}

// Gathers the band-offset-only class statistics for max_band bands, where
// band_num = luma >> shift_bits.
static void ccso_bo_class_stats_pass(const AV2_COMMON *cm, CcsoCtx *ctx,
                                     MACROBLOCKD *xd, const uint8_t shift_bits,
                                     const int max_band) {
  CcsoCtxCommon *s = &ctx->ccso_cm;
  av2_zero_array(ctx->total_class_err_bo[0], max_band * s->sb_count);
  av2_zero_array(ctx->total_class_cnt_bo[0], max_band * s->sb_count);
  ccso_run_rows(cm, ctx, xd, CCSO_JOB_CLASS_ERR_BO, shift_bits, NULL, NULL,
                NULL);
}

// pre compute classes for band offset only option
static void ccso_pre_compute_class_err_bo(const AV2_COMMON *cm, CcsoCtx *ctx,
                                          MACROBLOCKD *xd) {
  CCSO_PROF_START(pt);
  g_ccso_prof.class_err_bo_calls++;
  CcsoCtxCommon *s = &ctx->ccso_cm;
  const int max_band_log2 = ctx->max_band_log2;
  const int max_band = 1 << max_band_log2;
  if (!s->reuse_bo_class_stats || !reuse_ccso_class_info(cm)) {
    ccso_bo_class_stats_pass(cm, ctx, xd, ctx->shift_bits, max_band);
    CCSO_PROF_END(pt, class_err_bo_us);
    return;
  }

  const int sb_count = s->sb_count;
  const int num_bins_to_be_summed = CCSO_BAND_NUM >> max_band_log2;

  if (!ctx->bo_fine_valid) {
    ccso_pre_compute_class_err_bo_fine(cm, ctx, xd);
    ctx->bo_fine_valid = 1;
  }

  for (int band_num = 0; band_num < max_band; band_num++) {
    int *dst_err = ctx->total_class_err_bo[band_num];
    int *dst_cnt = ctx->total_class_cnt_bo[band_num];
    const int bin_index = band_num * num_bins_to_be_summed;
    for (int fb = 0; fb < sb_count; fb++) {
      int err = 0;
      int cnt = 0;
      for (int bin = bin_index; bin < bin_index + num_bins_to_be_summed;
           ++bin) {
        err += ctx->bo_fine_err_slab[bin * ctx->stats_stride + fb];
        cnt += ctx->bo_fine_cnt_slab[bin * ctx->stats_stride + fb];
      }
      dst_err[fb] = err;
      dst_cnt[fb] = cnt;
    }
    for (int fb = sb_count; fb < ctx->stats_stride; ++fb) {
      dst_err[fb] = 0;
      dst_cnt[fb] = 0;
    }
  }
  // A filter unit that was disabled when the statistics were computed keeps
  // zero statistics, exactly as if it had been skipped by the pass above.
  if (cm->bru.enabled) {
    for (int fb = 0; fb < sb_count; fb++) {
      if (ctx->filter_control[fb]) continue;
      for (int band_num = 0; band_num < max_band; band_num++) {
        ctx->total_class_err_bo[band_num][fb] = 0;
        ctx->total_class_cnt_bo[band_num][fb] = 0;
      }
    }
  }
  CCSO_PROF_END(pt, class_err_bo_us);
}

// Apply ccso filter when Band Offset Only option is true.
void ccso_filter_block_hbd_with_buf_bo_only_c(
    const uint16_t *src_y, uint16_t *dst_yuv, const uint8_t *src_cls0,
    const uint8_t *src_cls1, const int src_y_stride, const int dst_stride,
    const int src_cls_stride, const int x, const int y, const int pic_width,
    const int pic_height, const int8_t *filter_offset, const int blk_size_x,
    const int blk_size_y, const int y_uv_hscale, const int y_uv_vscale,
    const int max_val, const uint8_t shift_bits, const uint8_t ccso_bo_only) {
  assert(ccso_bo_only == 1);

  (void)src_cls0;
  (void)src_cls1;
  (void)src_cls_stride;
  (void)ccso_bo_only;

  int cur_src_cls0;
  int cur_src_cls1;
  const int y_end = AVMMIN(pic_height - y, blk_size_y);
  const int x_end = AVMMIN(pic_width - x, blk_size_x);
  for (int y_start = 0; y_start < y_end; y_start++) {
    const int y_pos = y_start;
    for (int x_start = 0; x_start < x_end; x_start++) {
      const int x_pos = x + x_start;
      cur_src_cls0 = 0;
      cur_src_cls1 = 0;
      const int band_num = src_y[(y_pos << y_uv_vscale) * src_y_stride +
                                 (x_pos << y_uv_hscale)] >>
                           shift_bits;
      const int lut_idx_ext =
          (band_num << 4) + (cur_src_cls0 << 2) + cur_src_cls1;
      const int offset_val = filter_offset[lut_idx_ext];
      dst_yuv[y_pos * dst_stride + x_pos] =
          clamp(offset_val + dst_yuv[y_pos * dst_stride + x_pos], 0, max_val);
    }
  }
}

void ccso_filter_block_hbd_with_buf_c(
    const uint16_t *src_y, uint16_t *dst_yuv, const uint8_t *src_cls0,
    const uint8_t *src_cls1, const int src_y_stride, const int dst_stride,
    const int src_cls_stride, const int x, const int y, const int pic_width,
    const int pic_height, const int8_t *filter_offset, const int blk_size_x,
    const int blk_size_y, const int y_uv_hscale, const int y_uv_vscale,
    const int max_val, const uint8_t shift_bits, const uint8_t ccso_bo_only) {
  if (ccso_bo_only) {
    (void)src_cls0;
    (void)src_cls1;
  }
  int cur_src_cls0;
  int cur_src_cls1;
  const int y_end = AVMMIN(pic_height - y, blk_size_y);
  const int x_end = AVMMIN(pic_width - x, blk_size_x);
  for (int y_start = 0; y_start < y_end; y_start++) {
    const int y_pos = y_start;
    for (int x_start = 0; x_start < x_end; x_start++) {
      const int x_pos = x + x_start;
      if (!ccso_bo_only) {
        cur_src_cls0 = src_cls0[(y_pos << y_uv_vscale) * src_cls_stride +
                                (x_pos << y_uv_hscale)];
        cur_src_cls1 = src_cls1[(y_pos << y_uv_vscale) * src_cls_stride +
                                (x_pos << y_uv_hscale)];
      } else {
        cur_src_cls0 = 0;
        cur_src_cls1 = 0;
      }
      const int band_num = src_y[(y_pos << y_uv_vscale) * src_y_stride +
                                 (x_pos << y_uv_hscale)] >>
                           shift_bits;
      const int lut_idx_ext =
          (band_num << 4) + (cur_src_cls0 << 2) + cur_src_cls1;
      const int offset_val = filter_offset[lut_idx_ext];
      dst_yuv[y_pos * dst_stride + x_pos] =
          clamp(offset_val + dst_yuv[y_pos * dst_stride + x_pos], 0, max_val);
    }
  }
}
/* Score one filtered (or untouched) block directly against the source without
 * materialising the filtered picture.  This is the fused equivalent of
 * ccso_try_{luma,chroma}_filter() followed by compute_distortion_block(). */
static uint64_t ccso_filter_dist_block(const CcsoCtx *ctx,
                                       const int8_t *filter_offset,
                                       const int x, const int y,
                                       const int log2_y, const int log2_x,
                                       const int height, const int width,
                                       const bool apply_filter,
                                       const uint8_t shift_bits,
                                       const int max_val, const int hscale,
                                       const int vscale) {
  const CcsoCtxCommon *s = &ctx->ccso_cm;
  const int stride = ctx->ccso_stride;
  const int stride_ext = ctx->ccso_stride_ext;
  const uint16_t *const org = s->org_uv;
  const uint16_t *const rec = s->rec_uv;
  const uint16_t *const src_y = s->ext_rec_y +
                                CCSO_PADDING_SIZE * stride_ext +
                                CCSO_PADDING_SIZE;
  const int y_offset =
      (y + (1 << log2_y) >= height) ? height - y : (1 << log2_y);
  const int x_offset =
      (x + (1 << log2_x) >= width) ? width - x : (1 << log2_x);
  uint64_t ssd = 0;

  if (!apply_filter) {
    for (int y_off = 0; y_off < y_offset; ++y_off) {
      const int py = y + y_off;
      const int row = py * stride + x;
      for (int x_off = 0; x_off < x_offset; ++x_off) {
        const int err = org[row + x_off] - rec[row + x_off];
        ssd += err * err;
      }
    }
    return ssd;
  }

  if (ctx->ccso_bo_only) {
    for (int y_off = 0; y_off < y_offset; ++y_off) {
      const int py = y + y_off;
      const int row = py * stride + x;
      const uint16_t *const src_row = src_y + ((py << vscale) * stride_ext);
      for (int x_off = 0; x_off < x_offset; ++x_off) {
        const int px = x + x_off;
        const int band =
            src_row[px << hscale] >> shift_bits;
        const int off = filter_offset[band << 4];
        const int filtered = clamp(rec[row + x_off] + off, 0, max_val);
        const int err = org[row + x_off] - filtered;
        ssd += err * err;
      }
    }
    return ssd;
  }

  const uint8_t *const src_cls0 = ctx->src_cls0;
  const uint8_t *const src_cls1 = ctx->src_cls1;
  for (int y_off = 0; y_off < y_offset; ++y_off) {
    const int py = y + y_off;
    const int row = py * stride + x;
    const int src_row = (py << vscale) * stride_ext;
    const int cls_row = (py << vscale) * stride;
    for (int x_off = 0; x_off < x_offset; ++x_off) {
      const int px = x + x_off;
      const int src_idx = src_row + (px << hscale);
      const int band = src_y[src_idx] >> shift_bits;
      const int cls_idx = cls_row + (px << hscale);
      const int cls0 = src_cls0[cls_idx];
      const int cls1 = src_cls1[cls_idx];
      const int lut_idx_ext = (band << 4) + (cls0 << 2) + cls1;
      const int off = filter_offset[lut_idx_ext];
      const int filtered = clamp(rec[row + x_off] + off, 0, max_val);
      const int err = org[row + x_off] - filtered;
      ssd += err * err;
    }
  }
  return ssd;
}

/* Fused fallback filter + distortion used when the class statistics cannot
 * predict the pixel-domain result exactly.  It avoids cloning rec_uv and
 * scoring the temporary plane in a second pass while keeping disabled or
 * BRU-skipped pixels untouched. */
typedef struct {
  const AV2_COMMON *cm;
  CcsoCtx *ctx;
  const MACROBLOCKD *xd;
  const int8_t *filter_offset;
  uint64_t *distortion_buf;
  uint64_t totals[MAX_NUM_THREADS];
  int starts[MAX_NUM_THREADS + 1];
  int num_cols;
  int num_fus;
  int dest_stride;
  int blk_log2_x;
  int blk_log2_y;
  int blk_size_x;
  int blk_size_y;
  int unit_log2_x;
  int unit_log2_y;
  int unit_size_x;
  int unit_size_y;
  int height;
  int width;
  int subsampling_x;
  int subsampling_y;
  int max_val;
} CcsoFilterDistArg;

static int ccso_filter_dist_fu_weight(const CcsoFilterDistArg *arg, int fu) {
  const int r = fu / arg->num_cols;
  const int c = fu - r * arg->num_cols;
  const int y = r * arg->blk_size_y;
  const int x = c * arg->blk_size_x;
  const int h_scale = MI_SIZE_LOG2 - arg->subsampling_x;
  const int v_scale = MI_SIZE_LOG2 - arg->subsampling_y;
  if (bru_is_fu_skipped_mbmi(arg->cm, x >> h_scale, y >> v_scale,
                             arg->blk_size_x >> h_scale,
                             arg->blk_size_y >> v_scale)) {
    return 1;
  }
  const int y_end = AVMMIN(arg->height - y, arg->blk_size_y);
  const int x_end = AVMMIN(arg->width - x, arg->blk_size_x);
  if (!arg->cm->bru.enabled) {
    const int ny = (y_end + arg->unit_size_y - 1) / arg->unit_size_y;
    const int nx = (x_end + arg->unit_size_x - 1) / arg->unit_size_x;
    return ny * nx > 0 ? ny * nx : 1;
  }
  int units = 0;
  for (int unit_y = 0; unit_y < y_end; unit_y += arg->unit_size_y) {
    for (int unit_x = 0; unit_x < x_end; unit_x += arg->unit_size_x) {
      const int mbmi_idx =
          get_mi_grid_idx(&arg->cm->mi_params, (y + unit_y) >> v_scale,
                          (x + unit_x) >> h_scale);
      if (arg->cm->mi_params.mi_grid_base[mbmi_idx]->sb_active_mode ==
          BRU_ACTIVE_SB) {
        units++;
      }
    }
  }
  return units > 0 ? units : 1;
}

static void ccso_filter_distortion_rows(void *argp, int worker, int nthreads) {
  (void)nthreads;
  CcsoFilterDistArg *arg = (CcsoFilterDistArg *)argp;
  const AV2_COMMON *cm = arg->cm;
  CcsoCtx *ctx = arg->ctx;
  const int f0 = arg->starts[worker];
  const int f1 = arg->starts[worker + 1];
  const int h_scale = MI_SIZE_LOG2 - arg->subsampling_x;
  const int v_scale = MI_SIZE_LOG2 - arg->subsampling_y;
  const uint8_t shift_bits = ctx->shift_bits;
  uint64_t total = 0;
  for (int fu = f0; fu < f1; ++fu) {
    const int r = fu / arg->num_cols;
    const int c = fu - r * arg->num_cols;
    const int y = r * arg->blk_size_y;
    const int x = c * arg->blk_size_x;
    const int dest_fu = r * arg->dest_stride + c;
    if (bru_is_fu_skipped_mbmi(cm, x >> h_scale, y >> v_scale,
                               arg->blk_size_x >> h_scale,
                               arg->blk_size_y >> v_scale)) {
      arg->distortion_buf[dest_fu] = 0;
      continue;
    }
    const bool apply_filter =
        !cm->bru.enabled || ctx->filter_control[dest_fu];
    uint64_t sb_ssd = 0;
    if (cm->bru.enabled) {
      const int y_end = AVMMIN(arg->height - y, arg->blk_size_y);
      const int x_end = AVMMIN(arg->width - x, arg->blk_size_x);
      for (int unit_y = 0; unit_y < y_end; unit_y += arg->unit_size_y) {
        for (int unit_x = 0; unit_x < x_end; unit_x += arg->unit_size_x) {
          const int mbmi_idx =
              get_mi_grid_idx(&cm->mi_params, (y + unit_y) >> v_scale,
                              (x + unit_x) >> h_scale);
          if (cm->mi_params.mi_grid_base[mbmi_idx]->sb_active_mode !=
              BRU_ACTIVE_SB) {
            continue;
          }
          sb_ssd += ccso_filter_dist_block(
              ctx, arg->filter_offset, x + unit_x, y + unit_y,
              arg->unit_log2_y, arg->unit_log2_x, arg->height, arg->width,
              apply_filter, shift_bits, arg->max_val, arg->subsampling_x,
              arg->subsampling_y);
        }
      }
    } else {
      sb_ssd = ccso_filter_dist_block(
          ctx, arg->filter_offset, x, y, arg->blk_log2_y, arg->blk_log2_x,
          arg->height, arg->width, true, shift_bits, arg->max_val,
          arg->subsampling_x, arg->subsampling_y);
    }
    arg->distortion_buf[dest_fu] = sb_ssd;
    total += sb_ssd;
  }
  arg->totals[worker] = total;
}

static void ccso_filter_distortion(const AV2_COMMON *cm, CcsoCtx *ctx,
                                   MACROBLOCKD *xd, const int8_t *filter_offset,
                                   uint64_t *distortion_buf,
                                   uint64_t *total_distortion) {
  const CcsoCtxCommon *s = &ctx->ccso_cm;
  const int blk_log2_y = s->log2_filter_unit_size_y;
  const int blk_log2_x = s->log2_filter_unit_size_x;
  const int plane = s->plane;
  const int subsampling_y = xd->plane[plane].subsampling_y;
  const int subsampling_x = xd->plane[plane].subsampling_x;
  const int height = xd->plane[plane].dst.crop_height;
  const int width = xd->plane[plane].dst.crop_width;
  const int unit_log2_x = AVMMIN(s->log2_proc_unit_size, blk_log2_x);
  const int unit_log2_y = AVMMIN(s->log2_proc_unit_size, blk_log2_y);
  const int blk_size_x = 1 << blk_log2_x;
  const int blk_size_y = 1 << blk_log2_y;
  CcsoFilterDistArg arg;
  memset(&arg, 0, sizeof(arg));
  arg.cm = cm;
  arg.ctx = ctx;
  arg.xd = xd;
  arg.filter_offset = filter_offset;
  arg.distortion_buf = distortion_buf;
  arg.num_cols = (width + blk_size_x - 1) >> blk_log2_x;
  arg.num_fus =
      ((height + blk_size_y - 1) >> blk_log2_y) * arg.num_cols;
  arg.dest_stride = s->ccso_nhfb;
  arg.blk_log2_x = blk_log2_x;
  arg.blk_log2_y = blk_log2_y;
  arg.blk_size_x = blk_size_x;
  arg.blk_size_y = blk_size_y;
  arg.unit_log2_x = unit_log2_x;
  arg.unit_log2_y = unit_log2_y;
  arg.unit_size_x = 1 << unit_log2_x;
  arg.unit_size_y = 1 << unit_log2_y;
  arg.height = height;
  arg.width = width;
  arg.subsampling_x = subsampling_x;
  arg.subsampling_y = subsampling_y;
  arg.max_val = (1 << cm->seq_params.bit_depth) - 1;
  ccso_lfmt_init(ctx);
  int nthreads = ctx->lfmt_nthreads;
  if (arg.num_fus > 0 && nthreads > arg.num_fus) nthreads = arg.num_fus;
  int64_t total_weight = 0;
  for (int fu = 0; fu < arg.num_fus; ++fu) {
    total_weight += ccso_filter_dist_fu_weight(&arg, fu);
  }
  arg.starts[0] = 0;
  int next = 0;
  int64_t cum = 0;
  for (int fu = 0; fu < arg.num_fus && next + 1 < nthreads; ++fu) {
    cum += ccso_filter_dist_fu_weight(&arg, fu);
    while (next + 1 < nthreads && total_weight > 0 &&
           cum * nthreads >= total_weight * (next + 1)) {
      next++;
      arg.starts[next] = fu + 1;
    }
  }
  while (next < nthreads) {
    next++;
    arg.starts[next] = arg.num_fus;
  }
  ccso_lfmt_run(ctx, ccso_filter_distortion_rows, &arg, nthreads);
  uint64_t total = 0;
  for (int i = 0; i < nthreads; ++i) total += arg.totals[i];
  *total_distortion = total;
}

/* Apply CCSO on luma component at encoder (high bit-depth) to the filter unit
 * rows [row_start, row_end), from the pixel column x_start */
static void ccso_try_luma_filter(const AV2_COMMON *cm, CcsoCtx *ctx,
                                 MACROBLOCKD *xd, const int8_t *filter_offset,
                                 int row_start, int row_end, int x_start) {
  CcsoCtxCommon *s = &ctx->ccso_cm;
  const uint16_t *src_y = s->ext_rec_y;
  const int blk_log2 = s->log2_filter_unit_size_y;
  const int plane = s->plane;
  uint16_t *dst_yuv = ctx->temp_rec_uv_buf;
  const int dst_stride = ctx->ccso_stride;
  uint8_t *src_cls0 = ctx->src_cls0;
  uint8_t *src_cls1 = ctx->src_cls1;
  const uint8_t shift_bits = ctx->shift_bits;
  const uint8_t ccso_bo_only = ctx->ccso_bo_only;
  const int ccso_stride = ctx->ccso_stride;
  const int ccso_stride_ext = ctx->ccso_stride_ext;
  const int pic_height = xd->plane[plane].dst.height;
  const int pic_width = xd->plane[plane].dst.width;
  const int max_val = (1 << cm->seq_params.bit_depth) - 1;
  const int blk_size = 1 << blk_log2;
  const int fb_cols = (pic_width + blk_size - 1) >> blk_log2;
  const int y_begin = row_start << blk_log2;
  const int y_limit = AVMMIN(row_end << blk_log2, pic_height);

  src_y += CCSO_PADDING_SIZE * ccso_stride_ext + CCSO_PADDING_SIZE;
  dst_yuv += (dst_stride << blk_log2) * row_start;
  src_y += (ccso_stride_ext << blk_log2) * row_start;
  src_cls0 += (ccso_stride << blk_log2) * row_start;
  src_cls1 += (ccso_stride << blk_log2) * row_start;
  // luma only
  int unit_log2 = cm->mib_size_log2 + MI_SIZE_LOG2;
  if (unit_log2 > blk_log2) {
    unit_log2 = blk_log2;
  }
  const int unit_size = 1 << (unit_log2);
  for (int y = y_begin; y < y_limit; y += blk_size) {
    for (int x = x_start; x < pic_width; x += blk_size) {
      // Row major index of the filter unit, as the frame wide loop counted
      // them.
      const int fb_idx = (y >> blk_log2) * fb_cols + (x >> blk_log2);
      assert(ctx->filter_control);
      if (cm->bru.enabled && !ctx->filter_control[fb_idx]) {
        continue;  // FSU level skip
      }
      const uint16_t *src_y_unit = src_y;
      uint16_t *dst_unit = dst_yuv;
      const uint8_t *src_unit0 = src_cls0;
      const uint8_t *src_unit1 = src_cls1;
      const int y_end = AVMMIN(pic_height - y, blk_size);
      const int x_end = AVMMIN(pic_width - x, blk_size);
      for (int unit_y = 0; unit_y < y_end; unit_y += unit_size) {
        for (int unit_x = 0; unit_x < x_end; unit_x += unit_size) {
          // FPU level skip
          const int mbmi_idx =
              get_mi_grid_idx(&cm->mi_params, (y + unit_y) >> MI_SIZE_LOG2,
                              (x + unit_x) >> MI_SIZE_LOG2);
          if (cm->bru.enabled &&
              cm->mi_params.mi_grid_base[mbmi_idx]->sb_active_mode !=
                  BRU_ACTIVE_SB) {
            continue;
          }
          if (ccso_bo_only) {
            ccso_filter_block_hbd_with_buf_bo_only(
                src_y_unit, dst_unit, src_unit0, src_unit1, ccso_stride_ext,
                dst_stride, ccso_stride, x + unit_x, y + unit_y, pic_width,
                pic_height, filter_offset, unit_size, unit_size,
                // y_uv_scale in h and v shall be zero
                0, 0, max_val, shift_bits, ccso_bo_only);
          } else {
            ccso_filter_block_hbd_with_buf(
                src_y_unit, dst_unit, src_unit0, src_unit1, ccso_stride_ext,
                dst_stride, ccso_stride, x + unit_x, y + unit_y, pic_width,
                pic_height, filter_offset, unit_size, unit_size,
                // y_uv_scale in h and v shall be zero
                0, 0, max_val, shift_bits, 0);
          }
        }
        dst_unit += (dst_stride << unit_log2);
        src_y_unit += (ccso_stride_ext << unit_log2);
        src_unit0 += (ccso_stride << unit_log2);
        src_unit1 += (ccso_stride << unit_log2);
      }
    }
    dst_yuv += (dst_stride << blk_log2);
    src_y += (ccso_stride_ext << blk_log2);
    src_cls0 += (ccso_stride << blk_log2);
    src_cls1 += (ccso_stride << blk_log2);
  }
}

/* Apply CCSO on chroma component at encoder (high bit-depth) to the filter unit
 * rows [row_start, row_end), from the pixel column x_start */
static void ccso_try_chroma_filter(const AV2_COMMON *cm, CcsoCtx *ctx,
                                   MACROBLOCKD *xd, const int8_t *filter_offset,
                                   int row_start, int row_end, int x_start) {
  CcsoCtxCommon *s = &ctx->ccso_cm;
  const uint16_t *src_y = s->ext_rec_y;
  const int blk_log2_y = s->log2_filter_unit_size_y;
  const int blk_log2_x = s->log2_filter_unit_size_x;
  const int plane = s->plane;
  uint16_t *dst_yuv = ctx->temp_rec_uv_buf;
  const int dst_stride = ctx->ccso_stride;
  uint8_t *src_cls0 = ctx->src_cls0;
  uint8_t *src_cls1 = ctx->src_cls1;
  const uint8_t shift_bits = ctx->shift_bits;
  const uint8_t ccso_bo_only = ctx->ccso_bo_only;
  const int ccso_stride = ctx->ccso_stride;
  const int ccso_stride_ext = ctx->ccso_stride_ext;
  const int pic_height = xd->plane[plane].dst.height;
  const int pic_width = xd->plane[plane].dst.width;
  const int y_uv_hscale = xd->plane[plane].subsampling_x;
  const int y_uv_vscale = xd->plane[plane].subsampling_y;
  const int max_val = (1 << cm->seq_params.bit_depth) - 1;
  const int blk_size_y = 1 << blk_log2_y;
  const int blk_size_x = 1 << blk_log2_x;
  const int fb_cols = (pic_width + blk_size_x - 1) >> blk_log2_x;
  const int y_begin = row_start << blk_log2_y;
  const int y_limit = AVMMIN(row_end << blk_log2_y, pic_height);

  src_y += CCSO_PADDING_SIZE * ccso_stride_ext + CCSO_PADDING_SIZE;
  dst_yuv += (dst_stride << blk_log2_y) * row_start;
  src_y += (ccso_stride_ext << (blk_log2_y + y_uv_vscale)) * row_start;
  src_cls0 += (ccso_stride << (blk_log2_y + y_uv_vscale)) * row_start;
  src_cls1 += (ccso_stride << (blk_log2_y + y_uv_vscale)) * row_start;
  int unit_log2_x = cm->mib_size_log2 + MI_SIZE_LOG2 - y_uv_hscale;
  if (unit_log2_x > blk_log2_x) {
    unit_log2_x = blk_log2_x;
  }
  const int unit_size_x = 1 << unit_log2_x;
  int unit_log2_y = cm->mib_size_log2 + MI_SIZE_LOG2 - y_uv_vscale;
  if (unit_log2_y > blk_log2_y) {
    unit_log2_y = blk_log2_y;
  }
  const int unit_size_y = 1 << unit_log2_y;
  for (int y = y_begin; y < y_limit; y += blk_size_y) {
    for (int x = x_start; x < pic_width; x += blk_size_x) {
      // Row major index of the filter unit, as the frame wide loop counted
      // them.
      const int fb_idx = (y >> blk_log2_y) * fb_cols + (x >> blk_log2_x);
      assert(ctx->filter_control);
      if (cm->bru.enabled && !ctx->filter_control[fb_idx]) {
        continue;
      }
      const uint16_t *src_y_unit = src_y;
      uint16_t *dst_unit = dst_yuv;
      const uint8_t *src_unit0 = src_cls0;
      const uint8_t *src_unit1 = src_cls1;
      const int y_end = AVMMIN(pic_height - y, blk_size_y);
      const int x_end = AVMMIN(pic_width - x, blk_size_x);
      for (int unit_y = 0; unit_y < y_end; unit_y += unit_size_y) {
        for (int unit_x = 0; unit_x < x_end; unit_x += unit_size_x) {
          // FPU level skip
          const int mbmi_idx = get_mi_grid_idx(
              &cm->mi_params, (y + unit_y) >> (MI_SIZE_LOG2 - y_uv_vscale),
              (x + unit_x) >> (MI_SIZE_LOG2 - y_uv_hscale));
          if (cm->bru.enabled &&
              cm->mi_params.mi_grid_base[mbmi_idx]->sb_active_mode !=
                  BRU_ACTIVE_SB) {
            continue;
          }
          if (ccso_bo_only) {
            ccso_filter_block_hbd_with_buf_bo_only(
                src_y_unit, dst_unit, src_unit0, src_unit1, ccso_stride_ext,
                dst_stride, ccso_stride, x + unit_x, y + unit_y, pic_width,
                pic_height, filter_offset, unit_size_x, unit_size_y,
                y_uv_hscale, y_uv_vscale, max_val, shift_bits, ccso_bo_only);
          } else {
            ccso_filter_block_hbd_with_buf(
                src_y_unit, dst_unit, src_unit0, src_unit1, ccso_stride_ext,
                dst_stride, ccso_stride, x + unit_x, y + unit_y, pic_width,
                pic_height, filter_offset, unit_size_x, unit_size_y,
                y_uv_hscale, y_uv_vscale, max_val, shift_bits, 0);
          }
        }
        dst_unit += (dst_stride << unit_log2_y);
        src_y_unit += (ccso_stride_ext << (unit_log2_y + y_uv_vscale));
        src_unit0 += (ccso_stride << (unit_log2_y + y_uv_vscale));
        src_unit1 += (ccso_stride << (unit_log2_y + y_uv_vscale));
      }
    }
    dst_yuv += (dst_stride << blk_log2_y);
    src_y += (ccso_stride_ext << (blk_log2_y + y_uv_vscale));
    src_cls0 += (ccso_stride << (blk_log2_y + y_uv_vscale));
    src_cls1 += (ccso_stride << (blk_log2_y + y_uv_vscale));
  }
}

uint64_t compute_distortion_block_c(const uint16_t *org, const int org_stride,
                                    const uint16_t *rec16, const int rec_stride,
                                    const int x, const int y,
                                    const int log2_filter_unit_size_y,
                                    const int log2_filter_unit_size_x,
                                    const int height, const int width,
                                    const int bd) {
  (void)bd;
  int err;
  uint64_t ssd = 0;
  int y_offset;
  int x_offset;
  if (y + (1 << log2_filter_unit_size_y) >= height)
    y_offset = height - y;
  else
    y_offset = (1 << log2_filter_unit_size_y);

  if (x + (1 << log2_filter_unit_size_x) >= width)
    x_offset = width - x;
  else
    x_offset = (1 << log2_filter_unit_size_x);

  for (int y_off = 0; y_off < y_offset; y_off++) {
    for (int x_off = 0; x_off < x_offset; x_off++) {
      err = org[org_stride * y_off + x + x_off] -
            rec16[rec_stride * y_off + x + x_off];
      ssd += err * err;
    }
  }
  return ssd;
}
/* Compute SSE of the filter unit rows [row_start, row_end), from the pixel
 * column x_start */
static void compute_distortion(const AV2_COMMON *cm, const CcsoCtx *ctx,
                               MACROBLOCKD *xd, const uint16_t *rec16,
                               uint64_t *distortion_buf, int row_start,
                               int row_end, int x_start,
                               uint64_t *total_distortion) {
  const CcsoCtxCommon *s = &ctx->ccso_cm;
  const uint16_t *org = s->org_uv;
  const int blk_log2_y = s->log2_filter_unit_size_y;
  const int blk_log2_x = s->log2_filter_unit_size_x;
  const int plane = s->plane;
  const int distortion_buf_stride = s->ccso_nhfb;
  const int org_stride = ctx->ccso_stride;
  const int rec_stride = ctx->ccso_stride;
  const int subsampling_y = xd->plane[plane].subsampling_y;
  const int subsampling_x = xd->plane[plane].subsampling_x;
  const int height = xd->plane[plane].dst.crop_height;
  const int width = xd->plane[plane].dst.crop_width;
  const int unit_log2_x = AVMMIN(s->log2_proc_unit_size, blk_log2_x);
  const int unit_log2_y = AVMMIN(s->log2_proc_unit_size, blk_log2_y);
  const int unit_size_x = 1 << unit_log2_x;
  const int unit_size_y = 1 << unit_log2_y;
  const int blk_size_x = 1 << blk_log2_x;
  const int blk_size_y = 1 << blk_log2_y;
  const int y_begin = row_start << blk_log2_y;
  const int y_limit = AVMMIN(row_end << blk_log2_y, height);

  org += (org_stride << blk_log2_y) * row_start;
  rec16 += (rec_stride << blk_log2_y) * row_start;
  *total_distortion = 0;
  for (int y = y_begin; y < y_limit; y += blk_size_y) {
    for (int x = x_start; x < width; x += blk_size_x) {
      const int h_scale = MI_SIZE_LOG2 - subsampling_x;
      const int v_scale = MI_SIZE_LOG2 - subsampling_y;
      // check BRU skip in entire CCSO FSU
      if (bru_is_fu_skipped_mbmi(cm, x >> h_scale, y >> v_scale,
                                 blk_size_x >> h_scale,
                                 blk_size_y >> v_scale)) {
        distortion_buf[(y >> blk_log2_y) * distortion_buf_stride +
                       (x >> blk_log2_x)] = 0;
        continue;
      }
      // All unified into pixel size
      uint64_t sb_ssd = 0;
      if (cm->bru.enabled) {
        const uint16_t *org_unit = org;
        const uint16_t *rec_unit = rec16;
        const int y_end = AVMMIN(height - y, blk_size_y);
        const int x_end = AVMMIN(width - x, blk_size_x);
        for (int unit_y = 0; unit_y < y_end; unit_y += unit_size_y) {
          for (int unit_x = 0; unit_x < x_end; unit_x += unit_size_x) {
            // skip if unit skip
            const int mbmi_idx =
                get_mi_grid_idx(&cm->mi_params, (y + unit_y) >> v_scale,
                                (x + unit_x) >> h_scale);
            if (cm->mi_params.mi_grid_base[mbmi_idx]->sb_active_mode !=
                BRU_ACTIVE_SB) {
              continue;
            }
            // skip if unit skip
            sb_ssd += compute_distortion_block(
                org_unit, org_stride, rec_unit, rec_stride, x + unit_x,
                y + unit_y, unit_log2_y, unit_log2_x, height, width,
                cm->seq_params.bit_depth);
          }
          // offset org, rec16 here
          org_unit += (org_stride << unit_log2_x);
          rec_unit += (rec_stride << unit_log2_x);
        }
      } else {
        sb_ssd = compute_distortion_block(org, org_stride, rec16, rec_stride, x,
                                          y, blk_log2_y, blk_log2_x, height,
                                          width, cm->seq_params.bit_depth);
      }
      distortion_buf[(y >> blk_log2_y) * distortion_buf_stride +
                     (x >> blk_log2_x)] = sb_ssd;
      *total_distortion += sb_ssd;
    }
    org += (org_stride << blk_log2_y);
    rec16 += (rec_stride << blk_log2_y);
  }
}

typedef struct {
  const AV2_COMMON *cm;
  const CcsoCtx *ctx;
  const MACROBLOCKD *xd;
  const uint16_t *rec16;
  uint64_t *distortion_buf;
  uint64_t totals[MAX_NUM_THREADS];
  int num_cols;
  int num_fus;
  int dest_stride;
  int blk_log2_x;
  int blk_log2_y;
  int blk_size_x;
  int blk_size_y;
  int unit_log2_x;
  int unit_log2_y;
  int unit_size_x;
  int unit_size_y;
  int height;
  int width;
  int subsampling_x;
  int subsampling_y;
} CcsoBaselineDistArg;

static void ccso_compute_unfiltered_dist_rows(void *argp, int worker,
                                              int nthreads) {
  CcsoBaselineDistArg *arg = (CcsoBaselineDistArg *)argp;
  const AV2_COMMON *cm = arg->cm;
  const CcsoCtx *ctx = arg->ctx;
  const CcsoCtxCommon *s = &ctx->ccso_cm;
  const int org_stride = ctx->ccso_stride;
  const int rec_stride = ctx->ccso_stride;
  const int height = arg->height;
  const int width = arg->width;
  const int h_scale = MI_SIZE_LOG2 - arg->subsampling_x;
  const int v_scale = MI_SIZE_LOG2 - arg->subsampling_y;
  const int f0 = (int)(((int64_t)arg->num_fus * worker) / nthreads);
  const int f1 = (int)(((int64_t)arg->num_fus * (worker + 1)) / nthreads);
  uint64_t total = 0;
  for (int fu = f0; fu < f1; ++fu) {
    const int r = fu / arg->num_cols;
    const int c = fu - r * arg->num_cols;
    const int y = r * arg->blk_size_y;
    const int x = c * arg->blk_size_x;
    const int dest_fu = r * arg->dest_stride + c;
    if (bru_is_fu_skipped_mbmi(cm, x >> h_scale, y >> v_scale,
                               arg->blk_size_x >> h_scale,
                               arg->blk_size_y >> v_scale)) {
      arg->distortion_buf[dest_fu] = 0;
      continue;
    }
    uint64_t sb_ssd = 0;
    if (cm->bru.enabled) {
      const uint16_t *org_row = s->org_uv + (int64_t)y * org_stride;
      const uint16_t *rec_row = arg->rec16 + (int64_t)y * rec_stride;
      const int y_end = AVMMIN(height - y, arg->blk_size_y);
      const int x_end = AVMMIN(width - x, arg->blk_size_x);
      int j = 0;
      for (int unit_y = 0; unit_y < y_end;
           unit_y += arg->unit_size_y, ++j) {
        const uint16_t *org_unit =
            org_row + (int64_t)j * ((int64_t)org_stride << arg->unit_log2_x);
        const uint16_t *rec_unit =
            rec_row + (int64_t)j * ((int64_t)rec_stride << arg->unit_log2_x);
        for (int unit_x = 0; unit_x < x_end; unit_x += arg->unit_size_x) {
          const int mbmi_idx =
              get_mi_grid_idx(&cm->mi_params, (y + unit_y) >> v_scale,
                              (x + unit_x) >> h_scale);
          if (cm->mi_params.mi_grid_base[mbmi_idx]->sb_active_mode !=
              BRU_ACTIVE_SB) {
            continue;
          }
          sb_ssd += compute_distortion_block(
              org_unit, org_stride, rec_unit, rec_stride, x + unit_x,
              y + unit_y, arg->unit_log2_y, arg->unit_log2_x, height, width,
              cm->seq_params.bit_depth);
        }
      }
    } else {
      const uint16_t *org_row = s->org_uv + (int64_t)y * org_stride;
      const uint16_t *rec_row = arg->rec16 + (int64_t)y * rec_stride;
      sb_ssd = compute_distortion_block(
          org_row, org_stride, rec_row, rec_stride, x, y, arg->blk_log2_y,
          arg->blk_log2_x, height, width, cm->seq_params.bit_depth);
    }
    arg->distortion_buf[dest_fu] = sb_ssd;
    total += sb_ssd;
  }
  arg->totals[worker] = total;
}

static void ccso_compute_unfiltered_dist_lfmt(
    const AV2_COMMON *cm, CcsoCtx *ctx, const MACROBLOCKD *xd,
    const uint16_t *rec16, uint64_t *distortion_buf,
    uint64_t *total_distortion) {
  const CcsoCtxCommon *s = &ctx->ccso_cm;
  const int blk_log2_y = s->log2_filter_unit_size_y;
  const int blk_log2_x = s->log2_filter_unit_size_x;
  const int plane = s->plane;
  const int height = xd->plane[plane].dst.crop_height;
  const int width = xd->plane[plane].dst.crop_width;
  const int blk_size_x = 1 << blk_log2_x;
  const int blk_size_y = 1 << blk_log2_y;
  const int unit_log2_x = AVMMIN(s->log2_proc_unit_size, blk_log2_x);
  const int unit_log2_y = AVMMIN(s->log2_proc_unit_size, blk_log2_y);
  const int num_rows = (height + blk_size_y - 1) >> blk_log2_y;
  const int num_cols = (width + blk_size_x - 1) >> blk_log2_x;
  CcsoBaselineDistArg arg;
  memset(&arg, 0, sizeof(arg));
  arg.cm = cm;
  arg.ctx = ctx;
  arg.xd = xd;
  arg.rec16 = rec16;
  arg.distortion_buf = distortion_buf;
  arg.num_cols = num_cols;
  arg.num_fus = num_rows * num_cols;
  arg.dest_stride = s->ccso_nhfb;
  arg.blk_log2_x = blk_log2_x;
  arg.blk_log2_y = blk_log2_y;
  arg.blk_size_x = blk_size_x;
  arg.blk_size_y = blk_size_y;
  arg.unit_log2_x = unit_log2_x;
  arg.unit_log2_y = unit_log2_y;
  arg.unit_size_x = 1 << unit_log2_x;
  arg.unit_size_y = 1 << unit_log2_y;
  arg.height = height;
  arg.width = width;
  arg.subsampling_x = xd->plane[plane].subsampling_x;
  arg.subsampling_y = xd->plane[plane].subsampling_y;
  ccso_lfmt_init(ctx);
  const int cap = AVMMAX(1, AVMMIN(ctx->lfmt_nthreads, arg.num_fus));
  ccso_lfmt_run(ctx, ccso_compute_unfiltered_dist_rows, &arg, cap);
  uint64_t total = 0;
  for (int i = 0; i < cap; ++i) total += arg.totals[i];
  *total_distortion = total;
}

// One pass over the filter unit rows [row_start, row_end) of the plane.
typedef struct {
  const AV2_COMMON *cm;
  CcsoCtx *ctx;
  MACROBLOCKD *xd;
  int job;                      // One of the CCSO_JOB_* passes.
  uint8_t shift_bits;           // CCSO_JOB_CLASS_ERR_BO: the band shift.
  const int8_t *filter_offset;  // CCSO_JOB_FILTER: the filter offsets.
  const uint16_t *rec16;        // CCSO_JOB_DISTORTION: the samples.
  uint64_t *distortion_buf;     // CCSO_JOB_DISTORTION: per unit distortion.
  int row_start;
  int row_end;
  uint64_t distortion;  // Output: the distortion of the rows of the pass.
} CcsoRowJob;

// Runs the pass of the job on its rows.
static void ccso_process_rows(CcsoRowJob *job) {
  const AV2_COMMON *const cm = job->cm;
  CcsoCtx *const ctx = job->ctx;
  MACROBLOCKD *const xd = job->xd;
  const int row_start = job->row_start;
  const int row_end = job->row_end;

  job->distortion = 0;
  switch (job->job) {
    case CCSO_JOB_SRC_INFO:
      ccso_derive_src_info(cm, ctx, xd, row_start, row_end);
      break;
    case CCSO_JOB_CLASS_ERR:
      ccso_accumulate_class_err(cm, ctx, xd, row_start, row_end);
      break;
    case CCSO_JOB_CLASS_ERR_BO:
      ccso_accumulate_class_err_bo(cm, ctx, xd, job->shift_bits, row_start,
                                   row_end);
      break;
    case CCSO_JOB_FILTER: {
      // Copy the reconstructed rows, filter them in place and compute their
      // distortion.
      const CcsoCtxCommon *s = &ctx->ccso_cm;
      const int blk_log2_y = s->log2_filter_unit_size_y;
      const int pic_height = xd->plane[s->plane].dst.height;
      const int y_begin = row_start << blk_log2_y;
      const int y_limit = AVMMIN(row_end << blk_log2_y, pic_height);
      const int offset = y_begin * ctx->ccso_stride;
      av2_copy_array(ctx->temp_rec_uv_buf + offset, s->rec_uv + offset,
                     (y_limit - y_begin) * ctx->ccso_stride);
      if (s->plane > 0)
        ccso_try_chroma_filter(cm, ctx, xd, job->filter_offset, row_start,
                               row_end, 0);
      else
        ccso_try_luma_filter(cm, ctx, xd, job->filter_offset, row_start,
                             row_end, 0);
      compute_distortion(cm, ctx, xd, ctx->temp_rec_uv_buf,
                         ctx->training_dist_block, row_start, row_end, 0,
                         &job->distortion);
      break;
    }
    case CCSO_JOB_DISTORTION:
      compute_distortion(cm, ctx, xd, job->rec16, job->distortion_buf,
                         row_start, row_end, 0, &job->distortion);
      break;
  }
}

// Worker thread hook: runs the job of the worker.
static int ccso_row_worker_hook(void *arg1, void *arg2) {
  (void)arg1;
  ccso_process_rows((CcsoRowJob *)arg2);
  return 1;
}

// Runs a job on all the filter unit rows of the plane, with the worker
// threads when there are several: the rows are split into one contiguous
// range of about the same size per worker. Every job reads shared, read only
// inputs and writes the samples or the filter unit entries of its own rows
// only, so the result does not depend on the split. Returns the distortion
// summed over all the rows (0 for the passes that compute none).
static uint64_t ccso_run_rows(const AV2_COMMON *cm, CcsoCtx *ctx,
                              MACROBLOCKD *xd, int job_type, uint8_t shift_bits,
                              const int8_t *filter_offset,
                              const uint16_t *rec16, uint64_t *distortion_buf) {
  const CcsoCtxCommon *s = &ctx->ccso_cm;
  const int blk_log2_y = s->log2_filter_unit_size_y;
  const int num_rows =
      (xd->plane[s->plane].dst.height + (1 << blk_log2_y) - 1) >> blk_log2_y;
  // No more workers than rows; one worker runs on the calling thread.
  const int num_workers = AVMMAX(1, AVMMIN(ctx->num_workers, num_rows));
  CcsoRowJob jobs[MAX_NUM_THREADS];
  uint64_t distortion = 0;

  for (int i = 0; i < num_workers; ++i) {
    CcsoRowJob *const job = &jobs[i];
    job->cm = cm;
    job->ctx = ctx;
    job->xd = xd;
    job->job = job_type;
    job->shift_bits = shift_bits;
    job->filter_offset = filter_offset;
    job->rec16 = rec16;
    job->distortion_buf = distortion_buf;
    job->row_start = (num_rows * i) / num_workers;
    job->row_end = (num_rows * (i + 1)) / num_workers;
  }

  // The hooks never fail and raise no errors (the passes only read the
  // frame and write their own rows), so the result needs no check.
  const int ok =
      av2_run_workers(ctx->workers, num_workers, ccso_row_worker_hook, NULL,
                      jobs, sizeof(jobs[0]));
  assert(ok);
  (void)ok;

  // Sum the distortions of the jobs in row order. The sum of integers does
  // not depend on the split.
  for (int i = 0; i < num_workers; ++i) distortion += jobs[i].distortion;
  return distortion;
}

int get_ccso_context(const int sb_y, const int sb_x, const int ccso_nhfb,
                     bool *m_filter_control) {
  int neighbor0_sb_y = -1;
  int neighbor0_sb_x = -1;
  int neighbor1_sb_y = -1;
  int neighbor1_sb_x = -1;
  int neighbor0_sb_idx = -1;
  int neighbor1_sb_idx = -1;

  int is_neighbor0_ccso = 0;
  int is_neighbor1_ccso = 0;

  if (sb_y > 0 && sb_x > 0) {
    neighbor0_sb_y = sb_y;
    neighbor0_sb_x = sb_x - 1;
    neighbor1_sb_y = sb_y - 1;
    neighbor1_sb_x = sb_x;

    neighbor0_sb_idx = neighbor0_sb_y * ccso_nhfb + neighbor0_sb_x;
    neighbor1_sb_idx = neighbor1_sb_y * ccso_nhfb + neighbor1_sb_x;

    is_neighbor0_ccso = m_filter_control[neighbor0_sb_idx];
    is_neighbor1_ccso = m_filter_control[neighbor1_sb_idx];

    return is_neighbor0_ccso && is_neighbor1_ccso
               ? 3
               : is_neighbor0_ccso || is_neighbor1_ccso;
  } else if (sb_y > 0 || sb_x > 0) {
    if (sb_x > 0) {
      neighbor0_sb_y = sb_y;
      neighbor0_sb_x = sb_x - 1;
    } else {
      neighbor0_sb_y = sb_y - 1;
      neighbor0_sb_x = sb_x;
    }
    neighbor0_sb_idx = neighbor0_sb_y * ccso_nhfb + neighbor0_sb_x;
    is_neighbor0_ccso = m_filter_control[neighbor0_sb_idx];

    return is_neighbor0_ccso ? 2 : 0;
  } else {
    return 0;
  }
}

/* Exact binary token price for symbol 1 as a function of (cdf[0] >>
 * EC_PROB_SHIFT), precomputed from av2_cost_tokens_from_cdf for a binary CDF
 * with cdf[1] == 0. The adjusted probabilities for symbols 0 and 1 sum to
 * CDF_PROB_TOP, so the price of symbol 0 is the mirror entry 255 - q. */
static const uint16_t ccso_binary_symbol1_cost[256] = {
  4608, 3796, 3419, 3171, 2985, 2837, 2713, 2608, 2515, 2433, 2359, 2292,
  2230, 2173, 2121, 2071, 2025, 1982, 1941, 1902, 1865, 1830, 1796, 1764,
  1733, 1704, 1675, 1648, 1622, 1596, 1571, 1548, 1525, 1502, 1480, 1459,
  1439, 1419, 1399, 1380, 1362, 1344, 1326, 1309, 1292, 1276, 1260, 1244,
  1229, 1214, 1199, 1185, 1170, 1156, 1143, 1129, 1116, 1103, 1090, 1078,
  1066, 1053, 1042, 1030, 1018, 1007, 996, 985, 974, 963, 953, 942,
  932, 922, 912, 902, 892, 883, 873, 864, 855, 845, 836, 828,
  819, 810, 801, 793, 785, 776, 768, 760, 752, 744, 736, 728,
  721, 713, 706, 698, 691, 683, 676, 669, 662, 655, 648, 641,
  634, 627, 621, 614, 607, 601, 594, 588, 582, 575, 569, 563,
  557, 550, 544, 538, 532, 527, 521, 515, 506, 501, 495, 489,
  484, 478, 473, 467, 462, 456, 451, 446, 441, 435, 430, 425,
  420, 415, 410, 405, 400, 395, 390, 385, 380, 375, 371, 366,
  361, 356, 352, 347, 343, 338, 333, 329, 324, 320, 316, 311,
  307, 302, 298, 294, 289, 285, 281, 277, 273, 268, 264, 260,
  256, 252, 248, 244, 240, 236, 232, 228, 224, 220, 216, 212,
  209, 205, 201, 197, 194, 190, 186, 182, 179, 175, 171, 168,
  164, 161, 157, 153, 150, 146, 143, 139, 136, 132, 129, 125,
  122, 119, 115, 112, 109, 105, 102, 99, 95, 92, 89, 86,
  82, 79, 76, 73, 70, 66, 63, 60, 57, 54, 51, 48,
  45, 42, 38, 35, 32, 29, 26, 23, 20, 18, 15, 12,
  9, 6, 3, 3,
};

/* Derive block level on/off for CCSO */
static void derive_blk_md(AV2_COMMON *cm, CcsoCtx *ctx, MACROBLOCKD *xd,
                          uint64_t *cur_total_dist, int *cur_total_rate,
                          bool *filter_enable, bool *control_changed) {
  const CcsoCtxCommon *s = &ctx->ccso_cm;
  bool *m_filter_control = ctx->filter_control;
  bool changed = false;
  const int plane = s->plane;
  const int ccso_blk_size = s->ccso_blk_size;
  const int ccso_nhfb = s->ccso_nhfb;
  const int ss_x = xd->plane[plane].subsampling_x;
  const int ss_y = xd->plane[plane].subsampling_y;
  const int sb_unit_size_x =
      (1 << s->log2_filter_unit_size_x >> (MI_SIZE_LOG2 - ss_x));
  const int sb_unit_size_y =
      (1 << s->log2_filter_unit_size_y >> (MI_SIZE_LOG2 - ss_y));
  const CommonTileParams *const tiles = &cm->tiles;
  const int tile_cols = tiles->cols;
  const int tile_rows = tiles->rows;
  const int step_log2 = ccso_blk_size - MI_SIZE_LOG2;
  const int step_y = 1 << step_log2;
  const int step_x = step_y;
  avm_cdf_prob ccso_cdf[CCSO_CONTEXT][CDF_SIZE(2)];
  bool cur_filter_enabled = false;
  int sb_idx = 0;

  *cur_total_dist = 0;

  for (int tile_row = 0; tile_row < tile_rows; tile_row++) {
    TileInfo tile_info;
    av2_tile_set_row(&tile_info, cm, tile_row);
    for (int tile_col = 0; tile_col < tile_cols; tile_col++) {
      av2_tile_set_col(&tile_info, cm, tile_col);

      av2_copy(ccso_cdf, cm->fc->ccso_cdf[plane]);

      const int mi_row_start = tile_info.mi_row_start;
      const int mi_row_end = tile_info.mi_row_end;
      const int mi_col_start = tile_info.mi_col_start;
      const int mi_col_end = tile_info.mi_col_end;

      const int mi_row_first =
          ((mi_row_start + step_y - 1) / step_y) * step_y;
      const int mi_col_first =
          ((mi_col_start + step_x - 1) / step_x) * step_x;
      for (int mi_row = mi_row_first; mi_row < mi_row_end;
           mi_row += step_y) {
        for (int mi_col = mi_col_first; mi_col < mi_col_end;
             mi_col += step_x) {
          sb_idx = (mi_row >> step_log2) * ccso_nhfb +
                   (mi_col >> step_log2);
          const int ccso_ctx = get_ccso_context((mi_row >> step_log2),
                                                (mi_col >> step_log2),
                                                ccso_nhfb, m_filter_control);
          uint64_t ssd;
          uint64_t best_ssd = UINT64_MAX;
          int best_rate = INT_MAX;

          uint64_t best_cost = UINT64_MAX;

          uint8_t cur_best_filter_control = 0;

          const unsigned p0 = ccso_cdf[ccso_ctx][0];
          int cost_from_cdf[2];
          if (LIKELY(ccso_cdf[ccso_ctx][1] == 0 && p0 < CDF_PROB_TOP)) {
            const unsigned q = p0 >> EC_PROB_SHIFT;
            cost_from_cdf[1] = ccso_binary_symbol1_cost[q];
            cost_from_cdf[0] = ccso_binary_symbol1_cost[255 - q];
          } else {
            av2_cost_tokens_from_cdf(cost_from_cdf, ccso_cdf[ccso_ctx],
                                     2, NULL);
          }
          // check BRU skip in entire CCSO FU
          if (bru_is_fu_skipped_mbmi(cm, mi_col, mi_row, sb_unit_size_x,
                                     sb_unit_size_y)) {
            // assert(m_filter_control[sb_idx] == 0);
            if (m_filter_control[sb_idx] != 0) changed = true;
            m_filter_control[sb_idx] = 0;
            continue;
          }
          const bool original_control = m_filter_control[sb_idx];
          for (int cur_filter_control = 0; cur_filter_control < 2;
               cur_filter_control++) {
            if (!(*filter_enable)) {
              continue;
            }
            if (cur_filter_control == 0) {
              ssd = s->unfiltered_dist_block[sb_idx];
            } else {
              ssd = ctx->training_dist_block[sb_idx];
            }
            ssd = ROUND_POWER_OF_TWO(ssd, (xd->bd - 8) * 2);

            const uint64_t rd_cost =
                RDCOST(s->rdmult, cost_from_cdf[cur_filter_control], ssd * 16);
            if (rd_cost < best_cost) {
              best_cost = rd_cost;

              best_rate = cost_from_cdf[cur_filter_control];

              best_ssd = ssd;
              cur_best_filter_control = cur_filter_control;
              m_filter_control[sb_idx] = cur_filter_control;
            }
          }
          if (m_filter_control[sb_idx] != original_control) changed = true;

          update_cdf(ccso_cdf[ccso_ctx], cur_best_filter_control, 2);

          if (cur_best_filter_control != 0) {
            cur_filter_enabled = true;
          }
          *cur_total_rate += best_rate;
          *cur_total_dist += best_ssd;
        }
      }
    }
  }

  *filter_enable = cur_filter_enabled;
  *control_changed = changed;
}

static void get_sb_reuse_dist(AV2_COMMON *cm, CcsoCtx *ctx, MACROBLOCKD *xd,
                              uint64_t *cur_total_dist, int *cur_total_rate,
                              bool *filter_enable) {
  const CcsoCtxCommon *s = &ctx->ccso_cm;
  const bool *m_filter_control = ctx->filter_control;
  const int plane = s->plane;
  const int ccso_blk_size = s->ccso_blk_size;
  const int ccso_nhfb = s->ccso_nhfb;
  const int ss_x = xd->plane[plane].subsampling_x;
  const int ss_y = xd->plane[plane].subsampling_y;
  const int sb_unit_size_x =
      (1 << s->log2_filter_unit_size_x >> (MI_SIZE_LOG2 - ss_x));
  const int sb_unit_size_y =
      (1 << s->log2_filter_unit_size_y >> (MI_SIZE_LOG2 - ss_y));
  const CommonTileParams *const tiles = &cm->tiles;
  const int tile_cols = tiles->cols;
  const int tile_rows = tiles->rows;
  const int blk_size_y = (1 << (ccso_blk_size - MI_SIZE_LOG2)) - 1;
  const int blk_size_x = (1 << (ccso_blk_size - MI_SIZE_LOG2)) - 1;
  bool cur_filter_enabled = false;
  int sb_idx = 0;

  *cur_total_dist = 0;
  *cur_total_rate = 0;

  for (int tile_row = 0; tile_row < tile_rows; tile_row++) {
    TileInfo tile_info;
    av2_tile_set_row(&tile_info, cm, tile_row);
    for (int tile_col = 0; tile_col < tile_cols; tile_col++) {
      av2_tile_set_col(&tile_info, cm, tile_col);

      const int mi_row_start = tile_info.mi_row_start;
      const int mi_row_end = tile_info.mi_row_end;
      const int mi_col_start = tile_info.mi_col_start;
      const int mi_col_end = tile_info.mi_col_end;

      // Visit the filter units of the tile: their top-left mi positions are
      // the multiples of the filter unit size.
      for (int mi_row = (mi_row_start + blk_size_y) & ~blk_size_y;
           mi_row < mi_row_end; mi_row += blk_size_y + 1) {
        for (int mi_col = (mi_col_start + blk_size_x) & ~blk_size_x;
             mi_col < mi_col_end; mi_col += blk_size_x + 1) {
          sb_idx = (mi_row / (blk_size_y + 1)) * ccso_nhfb +
                   (mi_col / (blk_size_x + 1));

          // check BRU skip in entire CCSO FU
          if (bru_is_fu_skipped_mbmi(cm, mi_col, mi_row, sb_unit_size_x,
                                     sb_unit_size_y)) {
            // assert(m_filter_control[sb_idx] == 0);
            continue;
          }
          uint64_t ssd;

          if (!(*filter_enable)) continue;

          if (m_filter_control[sb_idx])
            ssd = ctx->training_dist_block[sb_idx];
          else
            ssd = s->unfiltered_dist_block[sb_idx];

          ssd = ROUND_POWER_OF_TWO(ssd, (xd->bd - 8) * 2);

          if (m_filter_control[sb_idx] != 0) cur_filter_enabled = true;

          *cur_total_dist += ssd;
        }
      }
    }
  }

  *filter_enable = cur_filter_enabled;
}

/* Compute the residual for each entry of the LUT using CCSO enabled filter
 * blocks
 */
static void ccso_sum_enabled_row(const int *err, const int *cnt,
                                 const bool *mask, int fb_count,
                                 bool all_enabled, int64_t *err_sum,
                                 int64_t *cnt_sum) {
  int64_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
  int64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  int fb = 0;
  if (all_enabled) {
    for (; fb + 3 < fb_count; fb += 4) {
      e0 += err[fb];
      e1 += err[fb + 1];
      e2 += err[fb + 2];
      e3 += err[fb + 3];
      c0 += cnt[fb];
      c1 += cnt[fb + 1];
      c2 += cnt[fb + 2];
      c3 += cnt[fb + 3];
    }
  } else {
    for (; fb + 3 < fb_count; fb += 4) {
      if (mask[fb]) {
        e0 += err[fb];
        c0 += cnt[fb];
      }
      if (mask[fb + 1]) {
        e1 += err[fb + 1];
        c1 += cnt[fb + 1];
      }
      if (mask[fb + 2]) {
        e2 += err[fb + 2];
        c2 += cnt[fb + 2];
      }
      if (mask[fb + 3]) {
        e3 += err[fb + 3];
        c3 += cnt[fb + 3];
      }
    }
  }
  for (; fb < fb_count; ++fb) {
    if (all_enabled || mask[fb]) {
      e0 += err[fb];
      c0 += cnt[fb];
    }
  }
  *err_sum = e0 + e1 + e2 + e3;
  *cnt_sum = c0 + c1 + c2 + c3;
}

static void ccso_sum_sparse_row(const int *err, const int *cnt,
                                const int *enabled_idx, int enabled_count,
                                int64_t *err_sum, int64_t *cnt_sum) {
  int64_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
  int64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  int i = 0;
  for (; i + 3 < enabled_count; i += 4) {
    const int i0 = enabled_idx[i];
    const int i1 = enabled_idx[i + 1];
    const int i2 = enabled_idx[i + 2];
    const int i3 = enabled_idx[i + 3];
    e0 += err[i0];
    e1 += err[i1];
    e2 += err[i2];
    e3 += err[i3];
    c0 += cnt[i0];
    c1 += cnt[i1];
    c2 += cnt[i2];
    c3 += cnt[i3];
  }
  for (; i < enabled_count; ++i) {
    const int idx = enabled_idx[i];
    e0 += err[idx];
    c0 += cnt[idx];
  }
  *err_sum = e0 + e1 + e2 + e3;
  *cnt_sum = c0 + c1 + c2 + c3;
}

static void ccso_compute_class_err(CcsoCtx *ctx) {
  const int max_edge_interval = ctx->max_edge_interval;
  const int fb_count = ctx->ccso_cm.sb_count;
  const int max_band = 1 << ctx->max_band_log2;
  const bool *const mask = ctx->filter_control;
  bool all_enabled = true;
  int enabled_count = 0;
  for (int fb_idx = 0; fb_idx < fb_count; ++fb_idx) {
    if (mask[fb_idx]) {
      enabled_count++;
    } else {
      all_enabled = false;
    }
  }
  const bool sparse = !all_enabled && enabled_count * 8 < fb_count;
  const int *enabled_idx = NULL;
  if (sparse) {
    int n = 0;
    for (int fb_idx = 0; fb_idx < fb_count; ++fb_idx) {
      if (mask[fb_idx]) ctx->enabled_fu_idx[n++] = fb_idx;
    }
    enabled_idx = ctx->enabled_fu_idx;
  }
  const int row_count = all_enabled ? ctx->stats_stride : fb_count;
  const int *const sparse_idx = enabled_idx;

  av2_zero_array(ctx->chroma_error, max_band * 16);
  av2_zero_array(ctx->chroma_count, max_band * 16);
  if (ctx->ccso_bo_only) {
    for (int band_num = 0; band_num < max_band; band_num++) {
      const int lut_idx_ext = band_num << 4;
      int64_t err_sum, cnt_sum;
      if (sparse) {
        ccso_sum_sparse_row(ctx->total_class_err_bo[band_num],
                            ctx->total_class_cnt_bo[band_num], sparse_idx,
                            enabled_count, &err_sum, &cnt_sum);
      } else {
        ccso_sum_enabled_row(ctx->total_class_err_bo[band_num],
                             ctx->total_class_cnt_bo[band_num], mask,
                             row_count, all_enabled, &err_sum, &cnt_sum);
      }
      ctx->chroma_error[lut_idx_ext] = (int)err_sum;
      ctx->chroma_count[lut_idx_ext] = (int)cnt_sum;
    }
  } else {
    for (int d0 = 0; d0 < max_edge_interval; d0++) {
      for (int d1 = 0; d1 < max_edge_interval; d1++) {
        for (int band_num = 0; band_num < max_band; band_num++) {
          const int lut_idx_ext = (band_num << 4) + (d0 << 2) + d1;
          int64_t err_sum, cnt_sum;
          if (sparse) {
            ccso_sum_sparse_row(ctx->total_class_err[d0][d1][band_num],
                                ctx->total_class_cnt[d0][d1][band_num],
                                sparse_idx, enabled_count, &err_sum, &cnt_sum);
          } else {
            ccso_sum_enabled_row(ctx->total_class_err[d0][d1][band_num],
                                 ctx->total_class_cnt[d0][d1][band_num], mask,
                                 row_count, all_enabled, &err_sum, &cnt_sum);
          }
          ctx->chroma_error[lut_idx_ext] = (int)err_sum;
          ctx->chroma_count[lut_idx_ext] = (int)cnt_sum;
        }
      }
    }
  }
}

/* Unary code length of each scaled CCSO offset, indexed by offset + 40.
 * Entries outside the eight-value alphabet have the default length seven. */
static const uint8_t ccso_offset_unary_bits[4][69] = {
  {
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 5, 7, 3, 1, 2, 7, 4, 7, 7,
    7, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
  },
  {
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 5, 7, 7, 7, 3, 7, 1, 7, 2, 7, 7, 7,
    4, 7, 7, 7, 7, 7, 7, 7, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
  },
  {
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 5, 7, 7, 7, 7, 7, 3, 7, 7, 1, 7, 7, 2, 7, 7,
    7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 7, 7, 7, 7, 7, 7, 7,
  },
  {
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 5, 7, 7, 7, 7, 7, 7, 7, 3, 7, 7, 7, 1, 7, 7, 7, 2, 7,
    7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6,
  },
};

/* Count the bits for signaling the offset index */
static INLINE int count_lut_bits(const CcsoCtx *ctx,
                                 const int8_t *filter_offset) {
  const uint8_t *const bits = ccso_offset_unary_bits[ctx->scale_idx];
  int temp_bits = 0;
  int num_edge_offset_intervals =
      ctx->ccso_bo_only ? 1 : ctx->max_edge_interval;
  for (int d0 = 0; d0 < num_edge_offset_intervals; d0++) {
    for (int d1 = 0; d1 < num_edge_offset_intervals; d1++) {
      for (int band_num = 0; band_num < (1 << ctx->max_band_log2); band_num++) {
        const int lut_idx_ext = (band_num << 4) + (d0 << 2) + d1;
        const unsigned int off_idx =
            (unsigned int)(filter_offset[lut_idx_ext] + 40);
        temp_bits += off_idx < 69 ? bits[off_idx] : 7;
      }
    }
  }
  return temp_bits;
}

static const int ccso_scaled_offset[4][8] = {
  { -10, -7, -3, -1, 0, 1, 3, 7 },
  { -20, -14, -6, -2, 0, 2, 6, 14 },
  { -30, -21, -9, -3, 0, 3, 9, 21 },
  { -40, -28, -12, -4, 0, 4, 12, 28 },
};

/* Midpoints between adjacent scaled offsets; a quotient equal to a midpoint
 * rounds down to the lower offset, matching the original fabs comparison. */
static const float ccso_offset_midpoint[4][7] = {
  { -8.5f, -5.0f, -2.0f, -0.5f, 0.5f, 2.0f, 5.0f },
  { -17.0f, -10.0f, -4.0f, -1.0f, 1.0f, 4.0f, 10.0f },
  { -25.5f, -15.0f, -6.0f, -1.5f, 1.5f, 6.0f, 15.0f },
  { -34.0f, -20.0f, -8.0f, -2.0f, 2.0f, 8.0f, 20.0f },
};

/* Derive the offset value in the look-up table and return the unary length of
 * every active cell, including zero-count cells that keep the zero offset. */
static int derive_lut_offset(CcsoCtx *ctx, int8_t *filter_offset) {
  const int *chroma_count = ctx->chroma_count;
  const int *const chroma_error = ctx->chroma_error;
  const int *const offsets = ccso_scaled_offset[ctx->scale_idx];
  const float *const midpoints = ccso_offset_midpoint[ctx->scale_idx];
  const uint8_t *const bits = ccso_offset_unary_bits[ctx->scale_idx];
  const int num_edge_offset_intervals =
      ctx->ccso_bo_only ? 1 : ctx->max_edge_interval;
  const int max_band = 1 << ctx->max_band_log2;
  int total_bits = 0;

  av2_zero_array(filter_offset, (1 << ctx->max_band_log2) * 16);
#if defined(__aarch64__)
  // Four adjacent d1 cells share one vector: quotient by a safe denominator
  // (1 for inactive cells), then count strict midpoint comparisons in lanes.
  if (num_edge_offset_intervals > 1) {
    static const int32_t lanes[4] = { 0, 1, 2, 3 };
    const int32x4_t v_lanes = vld1q_s32(lanes);
    const int32x4_t v_one = vdupq_n_s32(1);
    const int32x4_t v_zero_i = vdupq_n_s32(0);
    const int32x4_t v_lane_ok =
        vcltq_s32(v_lanes, vdupq_n_s32(num_edge_offset_intervals));
    const float32x4_t v_fzero = vdupq_n_f32(0.0f);
    float32x4_t v_mid[7];
    for (int m = 0; m < 7; ++m) v_mid[m] = vdupq_n_f32(midpoints[m]);
    for (int band_num = 0; band_num < max_band; band_num++) {
      for (int d0 = 0; d0 < num_edge_offset_intervals; d0++) {
        const int base = (band_num << 4) + (d0 << 2);
        const int32x4_t err =
            vld1q_s32((const int32_t *)(chroma_error + base));
        const int32x4_t cnt =
            vld1q_s32((const int32_t *)(chroma_count + base));
        const uint32x4_t active =
            vandq_u32(vcgtq_s32(cnt, v_zero_i), v_lane_ok);
        const int32x4_t denom = vbslq_s32(active, cnt, v_one);
        float32x4_t q = vdivq_f32(vcvtq_f32_s32(err), vcvtq_f32_s32(denom));
        q = vbslq_f32(active, q, v_fzero);
        int32x4_t idx = v_zero_i;
        for (int m = 0; m < 7; ++m) {
          const uint32x4_t gt = vcgtq_f32(q, v_mid[m]);
          idx = vsubq_s32(idx, vreinterpretq_s32_u32(gt));
        }
        int32_t idx_lane[4];
        int32_t active_lane[4];
        vst1q_s32(idx_lane, idx);
        vst1q_s32(active_lane, vreinterpretq_s32_u32(active));
        int off_lane[4] = { 0, 0, 0, 0 };
        for (int d1 = 0; d1 < 4; ++d1) {
          if (active_lane[d1]) {
            const int off = offsets[idx_lane[d1]];
            filter_offset[base + d1] = (int8_t)off;
            off_lane[d1] = off;
          }
        }
        for (int d1 = 0; d1 < num_edge_offset_intervals; ++d1) {
          const unsigned int off_idx = (unsigned int)(off_lane[d1] + 40);
          total_bits += off_idx < 69 ? bits[off_idx] : 7;
        }
      }
    }
    return total_bits;
  }
#endif
  for (int d0 = 0; d0 < num_edge_offset_intervals; d0++) {
    for (int d1 = 0; d1 < num_edge_offset_intervals; d1++) {
      for (int band_num = 0; band_num < max_band; band_num++) {
        const int lut_idx_ext = (band_num << 4) + (d0 << 2) + d1;
        int off_val = 0;
        if (chroma_count[lut_idx_ext]) {
          const float temp_offset =
              (float)ctx->chroma_error[lut_idx_ext] / chroma_count[lut_idx_ext];
          int offset_idx;
          if (temp_offset < offsets[0]) {
            offset_idx = 0;
          } else if (temp_offset >= offsets[7]) {
            offset_idx = 7;
          } else {
            int lo = 0;
            int hi = 7;
            while (lo < hi) {
              const int mid = (lo + hi) >> 1;
              if (temp_offset > midpoints[mid]) {
                lo = mid + 1;
              } else {
                hi = mid;
              }
            }
            offset_idx = lo;
          }
          off_val = offsets[offset_idx];
          filter_offset[lut_idx_ext] = (int8_t)off_val;
        }
        const unsigned int off_idx = (unsigned int)(off_val + 40);
        total_bits += off_idx < 69 ? bits[off_idx] : 7;
      }
    }
  }
  return total_bits;
}

// Predicts the per-filter-unit distortion after applying the current LUT
// directly from the class statistics, without filtering the picture:
//   sum (org - (rec + off))^2 = sum (org - rec)^2 - 2*off*sum(org - rec)
//                               + off^2*count
// This is exact when the offset never clamps. Samples are only clamped at the
// signal range; the caller falls back to the pixel-domain filter when the
// picture can touch the range for the largest offset.
static void ccso_stats_distortion(CcsoCtx *ctx, uint64_t *dist) {
  const int max_band = 1 << ctx->max_band_log2;
  const uint64_t *unf = ctx->ccso_cm.unfiltered_dist_block;
  const int8_t *filter_offset = ctx->filter_offset;
  const int max_edge_interval = ctx->max_edge_interval;
  const int stats_stride = ctx->stats_stride;

  // Build one descriptor per nonzero LUT entry, then stream each descriptor's
  // contiguous per-FU statistics row across all filter units.
  typedef struct {
    const int *err;
    const int *cnt;
    int off;
  } DistDesc;
  DistDesc descs[CCSO_BAND_NUM * CCSO_INPUT_INTERVAL * CCSO_INPUT_INTERVAL];
  int num_desc = 0;
  if (ctx->ccso_bo_only) {
    for (int band = 0; band < max_band; ++band) {
      const int off = filter_offset[band << 4];
      if (!off) continue;
      descs[num_desc].err = ctx->total_class_err_bo[band];
      descs[num_desc].cnt = ctx->total_class_cnt_bo[band];
      descs[num_desc].off = off;
      num_desc++;
    }
  } else {
    for (int d0 = 0; d0 < max_edge_interval; ++d0) {
      for (int d1 = 0; d1 < max_edge_interval; ++d1) {
        for (int band = 0; band < max_band; ++band) {
          const int off = filter_offset[(band << 4) + (d0 << 2) + d1];
          if (!off) continue;
          descs[num_desc].err = ctx->total_class_err[d0][d1][band];
          descs[num_desc].cnt = ctx->total_class_cnt[d0][d1][band];
          descs[num_desc].off = off;
          num_desc++;
        }
      }
    }
  }
  // Keep a strip of eight filter units in registers while all nonzero LUT
  // entries are applied, then store the finished distortions once. The rows
  // are padded to eight with zero statistics, so there is no scalar tail.
  for (int fb = 0; fb < stats_stride; fb += 8) {
    uint64_t d[8];
    for (int i = 0; i < 8; ++i) d[i] = unf[fb + i];
    for (int k = 0; k < num_desc; ++k) {
      const int *err = descs[k].err + fb;
      const int *cnt = descs[k].cnt + fb;
      const int off = descs[k].off;
      const int64_t c1 = (int64_t)-2 * off;
      const int64_t c2 = (int64_t)off * off;
      for (int i = 0; i < 8; ++i) {
        d[i] += c1 * err[i] + c2 * cnt[i];
      }
    }
    for (int i = 0; i < 8; ++i) dist[fb + i] = d[i];
  }
}

// Allocates buffers required for ccso parameter rdo search
void av2_ccso_alloc_search_buffers(AV2_COMMON *cm, CcsoCtx *ctx,
                                   int ccso_stride, int ccso_height,
                                   int sb_count) {
  const size_t luma_size = (size_t)ccso_height * ccso_stride;
  const int stats_stride = (sb_count + 7) & ~7;
  ctx->stats_stride = stats_stride;

  if (ctx->unfiltered_dist_block == NULL ||
      stats_stride > ctx->unfiltered_dist_block_alloc_sb_count) {
    avm_free(ctx->unfiltered_dist_block);
    ctx->unfiltered_dist_block = NULL;
    CHECK_MEM_ERROR(cm, ctx->unfiltered_dist_block,
                    avm_malloc((size_t)stats_stride *
                               sizeof(*ctx->unfiltered_dist_block)));
    ctx->unfiltered_dist_block_alloc_sb_count = stats_stride;
  }

  if (sb_count > ctx->alloc_sb_count) {
    ctx->alloc_sb_count = 0;
    avm_free(ctx->class_err_slab);
    CHECK_MEM_ERROR(cm, ctx->class_err_slab,
                    avm_malloc(sizeof(*ctx->class_err_slab) *
                               CCSO_CLASS_STATS_ENTRIES * stats_stride));

    avm_free(ctx->class_cnt_slab);
    CHECK_MEM_ERROR(cm, ctx->class_cnt_slab,
                    avm_malloc(sizeof(*ctx->class_cnt_slab) *
                               CCSO_CLASS_STATS_ENTRIES * stats_stride));

    avm_free(ctx->class_err_bo_slab);
    CHECK_MEM_ERROR(
        cm, ctx->class_err_bo_slab,
        avm_malloc(sizeof(*ctx->class_err_bo_slab) * CCSO_BAND_NUM *
                   stats_stride));

    avm_free(ctx->class_cnt_bo_slab);
    CHECK_MEM_ERROR(
        cm, ctx->class_cnt_bo_slab,
        avm_malloc(sizeof(*ctx->class_cnt_bo_slab) * CCSO_BAND_NUM *
                   stats_stride));

    avm_free(ctx->bo_fine_err_slab);
    CHECK_MEM_ERROR(
        cm, ctx->bo_fine_err_slab,
        avm_malloc(sizeof(*ctx->bo_fine_err_slab) * CCSO_BAND_NUM *
                   stats_stride));

    avm_free(ctx->bo_fine_cnt_slab);
    CHECK_MEM_ERROR(
        cm, ctx->bo_fine_cnt_slab,
        avm_malloc(sizeof(*ctx->bo_fine_cnt_slab) * CCSO_BAND_NUM *
                   stats_stride));

    avm_free(ctx->training_dist_block);
    CHECK_MEM_ERROR(
        cm, ctx->training_dist_block,
        avm_malloc(stats_stride * sizeof(*ctx->training_dist_block)));

    avm_free(ctx->rec_fu_min);
    CHECK_MEM_ERROR(cm, ctx->rec_fu_min,
                    avm_malloc(stats_stride * sizeof(*ctx->rec_fu_min)));

    avm_free(ctx->rec_fu_max);
    CHECK_MEM_ERROR(cm, ctx->rec_fu_max,
                    avm_malloc(stats_stride * sizeof(*ctx->rec_fu_max)));

    avm_free(ctx->filter_control);
    CHECK_MEM_ERROR(cm, ctx->filter_control,
                    avm_malloc(sb_count * sizeof(*ctx->filter_control)));

    avm_free(ctx->best_filter_control);
    CHECK_MEM_ERROR(cm, ctx->best_filter_control,
                    avm_malloc(sb_count * sizeof(*ctx->best_filter_control)));

    avm_free(ctx->final_filter_control);
    CHECK_MEM_ERROR(cm, ctx->final_filter_control,
                    avm_malloc(sb_count * sizeof(*ctx->final_filter_control)));

    avm_free(ctx->training_filter_control);
    CHECK_MEM_ERROR(
        cm, ctx->training_filter_control,
        avm_malloc(sb_count * sizeof(*ctx->training_filter_control)));

    avm_free(ctx->enabled_fu_idx);
    CHECK_MEM_ERROR(cm, ctx->enabled_fu_idx,
                    avm_malloc(sb_count * sizeof(*ctx->enabled_fu_idx)));

    ctx->alloc_sb_count = sb_count;
  }

  if (reuse_ccso_class_info(cm) && sb_count > ctx->alloc_reuse_sb_count) {
    ctx->alloc_reuse_sb_count = 0;
    avm_free(ctx->reuse_class_err_slab);
    CHECK_MEM_ERROR(cm, ctx->reuse_class_err_slab,
                    avm_malloc(sizeof(*ctx->reuse_class_err_slab) *
                               CCSO_CLASS_STATS_ENTRIES * stats_stride));

    avm_free(ctx->reuse_class_cnt_slab);
    CHECK_MEM_ERROR(cm, ctx->reuse_class_cnt_slab,
                    avm_malloc(sizeof(*ctx->reuse_class_cnt_slab) *
                               CCSO_CLASS_STATS_ENTRIES * stats_stride));

    avm_free(ctx->bo_fine_class_err);
    CHECK_MEM_ERROR(
        cm, ctx->bo_fine_class_err,
        avm_malloc(sizeof(*ctx->bo_fine_class_err) * CCSO_BAND_NUM * sb_count));

    avm_free(ctx->bo_fine_class_cnt);
    CHECK_MEM_ERROR(
        cm, ctx->bo_fine_class_cnt,
        avm_malloc(sizeof(*ctx->bo_fine_class_cnt) * CCSO_BAND_NUM * sb_count));

    ctx->alloc_reuse_sb_count = sb_count;
  }

  if (luma_size > ctx->alloc_luma_size) {
    ctx->alloc_luma_size = 0;
    avm_free(ctx->temp_rec_uv_buf);
    CHECK_MEM_ERROR(cm, ctx->temp_rec_uv_buf,
                    avm_malloc(luma_size * sizeof(*ctx->temp_rec_uv_buf)));

    avm_free(ctx->src_cls0);
    CHECK_MEM_ERROR(cm, ctx->src_cls0,
                    avm_malloc(luma_size * sizeof(*ctx->src_cls0)));

    avm_free(ctx->src_cls1);
    CHECK_MEM_ERROR(cm, ctx->src_cls1,
                    avm_malloc(luma_size * sizeof(*ctx->src_cls1)));

    ctx->alloc_luma_size = luma_size;
  }

  // Re-establish internal pointer layout (depends on current sb_count).
  int *p = ctx->class_err_slab;
  for (int d0 = 0; d0 < CCSO_INPUT_INTERVAL; ++d0)
    for (int d1 = 0; d1 < CCSO_INPUT_INTERVAL; ++d1)
      for (int band_num = 0; band_num < CCSO_BAND_NUM;
           ++band_num, p += stats_stride)
        ctx->total_class_err[d0][d1][band_num] = p;

  p = ctx->class_cnt_slab;
  for (int d0 = 0; d0 < CCSO_INPUT_INTERVAL; ++d0)
    for (int d1 = 0; d1 < CCSO_INPUT_INTERVAL; ++d1)
      for (int band_num = 0; band_num < CCSO_BAND_NUM;
           ++band_num, p += stats_stride)
        ctx->total_class_cnt[d0][d1][band_num] = p;

  p = ctx->class_err_bo_slab;
  for (int band_num = 0; band_num < CCSO_BAND_NUM;
       ++band_num, p += stats_stride)
    ctx->total_class_err_bo[band_num] = p;

  p = ctx->class_cnt_bo_slab;
  for (int band_num = 0; band_num < CCSO_BAND_NUM;
       ++band_num, p += stats_stride)
    ctx->total_class_cnt_bo[band_num] = p;

  if (reuse_ccso_class_info(cm)) {
    p = ctx->reuse_class_err_slab;
    for (int d0 = 0; d0 < CCSO_INPUT_INTERVAL; ++d0)
      for (int d1 = 0; d1 < CCSO_INPUT_INTERVAL; ++d1)
        for (int band_num = 0; band_num < CCSO_BAND_NUM;
             ++band_num, p += stats_stride)
          ctx->reuse_total_class_err[d0][d1][band_num] = p;

    p = ctx->reuse_class_cnt_slab;
    for (int d0 = 0; d0 < CCSO_INPUT_INTERVAL; ++d0)
      for (int d1 = 0; d1 < CCSO_INPUT_INTERVAL; ++d1)
        for (int band_num = 0; band_num < CCSO_BAND_NUM;
             ++band_num, p += stats_stride)
          ctx->reuse_total_class_cnt[d0][d1][band_num] = p;
  }
}

static void ccso_ctx_free_buffers(CcsoCtx *ctx) {
  if (ctx == NULL) return;
  ccso_lfmt_free(ctx);
  avm_free(ctx->unfiltered_dist_block);
  avm_free(ctx->class_err_slab);
  avm_free(ctx->class_cnt_slab);
  avm_free(ctx->class_err_bo_slab);
  avm_free(ctx->class_cnt_bo_slab);
  avm_free(ctx->bo_fine_err_slab);
  avm_free(ctx->bo_fine_cnt_slab);
  avm_free(ctx->reuse_class_err_slab);
  avm_free(ctx->reuse_class_cnt_slab);
  avm_free(ctx->bo_fine_class_err);
  avm_free(ctx->bo_fine_class_cnt);
  avm_free(ctx->training_dist_block);
  avm_free(ctx->rec_fu_min);
  avm_free(ctx->rec_fu_max);
  avm_free(ctx->filter_control);
  avm_free(ctx->best_filter_control);
  avm_free(ctx->final_filter_control);
  avm_free(ctx->training_filter_control);
  avm_free(ctx->enabled_fu_idx);
  avm_free(ctx->temp_rec_uv_buf);
  avm_free(ctx->src_cls0);
  avm_free(ctx->src_cls1);
}

// Frees all persistent CCSO encoder buffers (pixel buffers + RDO scratch).
// Call once at encoder close via av2_remove_compressor.
void av2_ccso_ctx_free(AV2_COMP *cpi) {
  ccso_ctx_free_buffers(&cpi->ccso_ctx);
  for (int i = 0; i < MAX_MB_PLANE; ++i) {
    if (cpi->ccso_extra_ctx[i] != NULL) {
      ccso_ctx_free_buffers(cpi->ccso_extra_ctx[i]);
      avm_free(cpi->ccso_extra_ctx[i]);
      cpi->ccso_extra_ctx[i] = NULL;
    }
  }
  for (int i = 0; i < CCSO_MAX_SPEC_LANES; ++i) {
    if (cpi->ccso_spec_ctx[i] != NULL) {
      ccso_ctx_free_buffers(cpi->ccso_spec_ctx[i]);
      avm_free(cpi->ccso_spec_ctx[i]);
      cpi->ccso_spec_ctx[i] = NULL;
    }
  }
  avm_free(cpi->unfiltered_dist_block);
  cpi->unfiltered_dist_block = NULL;
  avm_free(cpi->ccso_ext_rec_y);
  cpi->ccso_ext_rec_y = NULL;
  cpi->ccso_ext_rec_y_size = 0;
  for (int plane = 0; plane < CCSO_NUM_COMPONENTS; ++plane) {
    avm_free(cpi->ccso_rec_uv[plane]);
    cpi->ccso_rec_uv[plane] = NULL;
    avm_free(cpi->ccso_org_uv[plane]);
    cpi->ccso_org_uv[plane] = NULL;
    cpi->ccso_uv_size[plane] = 0;
  }
}

// Edge classifier 1 folds class 2 into class 1 (both are "d >= -qstep"). When
// the edge_clf 1 statistics are derived from the edge_clf 0 statistics the
// stored sample classes are still the edge_clf 0 classes (0/1/2), so the LUT
// entries addressed by the folded class must be filled from the canonical
// entry. Entries outside the coded range are never tested or signalled.
static AVM_INLINE void fold_lut_edge_clf1(int8_t *filter_offset, int max_band) {
  for (int band = 0; band < max_band; ++band) {
    int8_t *lut = filter_offset + (band << 4);
    lut[2] = lut[1];   // (0,2) <- (0,1)
    lut[6] = lut[5];   // (1,2) <- (1,1)
    lut[8] = lut[4];   // (2,0) <- (1,0)
    lut[9] = lut[5];   // (2,1) <- (1,1)
    lut[10] = lut[5];  // (2,2) <- (1,1)
  }
}

// Scores training distortion from class statistics for complete non-BRU
// planes, replacing only filter units whose reconstructed range can clamp an
// effective LUT offset with the exact pixel-domain distortion.
typedef struct {
  CcsoCtx *ctx;
  const int8_t *filter_offset;
  const int *repair_idx;
  int repair_count;
  int nhfb;
  int blk_log2_x;
  int blk_log2_y;
  int width;
  int height;
  int hscale;
  int vscale;
  int max_val;
} CcsoRepairArg;

static INLINE void ccso_repair_clipped_fu(const CcsoRepairArg *arg, int idx) {
  CcsoCtx *ctx = arg->ctx;
  const int fu = arg->repair_idx[idx];
  const int y = (fu / arg->nhfb) << arg->blk_log2_y;
  const int x = (fu % arg->nhfb) << arg->blk_log2_x;
  ctx->training_dist_block[fu] = ccso_filter_dist_block(
      ctx, arg->filter_offset, x, y, arg->blk_log2_y, arg->blk_log2_x,
      arg->height, arg->width, true, ctx->shift_bits, arg->max_val,
      arg->hscale, arg->vscale);
}

static void ccso_repair_clipped_rows(void *argp, int worker, int nthreads) {
  const CcsoRepairArg *arg = (const CcsoRepairArg *)argp;
  const int r0 = (int)(((int64_t)arg->repair_count * worker) / nthreads);
  const int r1 = (int)(((int64_t)arg->repair_count * (worker + 1)) / nthreads);
  for (int i = r0; i < r1; ++i) ccso_repair_clipped_fu(arg, i);
}

static bool ccso_stats_distortion_training(const AV2_COMMON *cm, CcsoCtx *ctx,
                                           const MACROBLOCKD *xd,
                                           const int8_t *filter_offset) {
  const int plane = ctx->ccso_cm.plane;
  if (cm->bru.enabled ||
      xd->plane[plane].dst.crop_width != xd->plane[plane].dst.width ||
      xd->plane[plane].dst.crop_height != xd->plane[plane].dst.height) {
    return false;
  }
  ccso_stats_distortion(ctx, ctx->training_dist_block);
  if (ccso_stats_dist_usable_lut(cm, ctx, xd, filter_offset)) return true;
  int min_off, max_off;
  ccso_lut_offset_range(ctx, filter_offset, &min_off, &max_off);
  const int max_val = (1 << cm->seq_params.bit_depth) - 1;
  const CcsoCtxCommon *s = &ctx->ccso_cm;
  const int sb_count = s->sb_count;
  const int nhfb = s->ccso_nhfb;
  const int blk_log2_x = s->log2_filter_unit_size_x;
  const int blk_log2_y = s->log2_filter_unit_size_y;
  const int blk_size_x = 1 << blk_log2_x;
  const int blk_size_y = 1 << blk_log2_y;
  const int hscale = xd->plane[plane].subsampling_x;
  const int vscale = xd->plane[plane].subsampling_y;
  const int width = xd->plane[plane].dst.crop_width;
  const int height = xd->plane[plane].dst.crop_height;
  int repair_count = 0;
  int64_t repair_pixels = 0;
  for (int fu = 0; fu < sb_count; ++fu) {
    const int mn = ctx->rec_fu_min[fu];
    const int mx = ctx->rec_fu_max[fu];
    if (mn + min_off >= 0 && mx + max_off <= max_val) continue;
    ctx->enabled_fu_idx[repair_count++] = fu;
    const int y = (fu / nhfb) << blk_log2_y;
    const int x = (fu % nhfb) << blk_log2_x;
    const int hh = AVMMIN(height - y, blk_size_y);
    const int ww = AVMMIN(width - x, blk_size_x);
    repair_pixels += (int64_t)hh * ww;
  }
  g_ccso_prof.clipping_repairs += (unsigned long)repair_count;
  if (repair_count > 0) {
    g_ccso_prof.clipping_repair_calls++;
    CcsoRepairArg arg = {
      ctx,        filter_offset, ctx->enabled_fu_idx, repair_count,
      nhfb,       blk_log2_x,    blk_log2_y,         width,
      height,     hscale,        vscale,             max_val,
    };
    ccso_lfmt_init(ctx);
    const bool use_parallel = ctx->lfmt_nthreads > 1 && repair_count >= 2 &&
                              repair_pixels >= 4096;
    if (use_parallel) {
      const int cap = AVMMAX(1, AVMMIN(ctx->lfmt_nthreads, repair_count));
      ccso_lfmt_run(ctx, ccso_repair_clipped_rows, &arg, cap);
      g_ccso_prof.clipping_repair_parallel++;
    } else {
      for (int i = 0; i < repair_count; ++i) ccso_repair_clipped_fu(&arg, i);
    }
  }
  return true;
}

// Sets the distortion of every filter unit after filtering with
// filter_offset from the class statistics: the unfiltered distortion plus
// offset * (offset * count - 2 * error) of every class. The last row of filter
// units is filtered when the plane has padded rows, the last column when it
// has padded columns.
static void dist_from_class_stats(const AV2_COMMON *cm, CcsoCtx *ctx,
                                  MACROBLOCKD *xd,
                                  const int8_t *filter_offset) {
  const CcsoCtxCommon *s = &ctx->ccso_cm;
  const int max_band = 1 << ctx->max_band_log2;

  for (int fb_idx = 0; fb_idx < s->sb_count; fb_idx++) {
    int64_t dist = (int64_t)s->unfiltered_dist_block[fb_idx];
    if (ctx->ccso_bo_only) {
      for (int band_num = 0; band_num < max_band; band_num++) {
        const int64_t offset = filter_offset[band_num << 4];
        dist += offset * (offset * ctx->total_class_cnt_bo[band_num][fb_idx] -
                          2 * ctx->total_class_err_bo[band_num][fb_idx]);
      }
    } else {
      for (int d0 = 0; d0 < ctx->max_edge_interval; d0++) {
        for (int d1 = 0; d1 < ctx->max_edge_interval; d1++) {
          for (int band_num = 0; band_num < max_band; band_num++) {
            const int64_t offset =
                filter_offset[(band_num << 4) + (d0 << 2) + d1];
            dist += offset *
                    (offset * ctx->total_class_cnt[d0][d1][band_num][fb_idx] -
                     2 * ctx->total_class_err[d0][d1][band_num][fb_idx]);
          }
        }
      }
    }
    ctx->training_dist_block[fb_idx] = (uint64_t)AVMMAX(dist, 0);
  }

  const struct buf_2d *const dst = &xd->plane[s->plane].dst;
  if (dst->height > dst->crop_height) {
    CcsoRowJob job;
    memset(&job, 0, sizeof(job));
    job.cm = cm;
    job.ctx = ctx;
    job.xd = xd;
    job.job = CCSO_JOB_FILTER;
    job.filter_offset = filter_offset;
    job.row_start = s->ccso_nvfb - 1;
    job.row_end = s->ccso_nvfb;
    ccso_process_rows(&job);
  }
  if (dst->width > dst->crop_width) {
    const int blk_log2_x = s->log2_filter_unit_size_x;
    const int row_end = s->ccso_nvfb - (dst->height > dst->crop_height);
    const int x_start = ((dst->width - 1) >> blk_log2_x) << blk_log2_x;
    const int y_limit =
        AVMMIN(row_end << s->log2_filter_unit_size_y, dst->height);
    const int copy_width = dst->width - x_start;
    for (int y = 0; y < y_limit; ++y) {
      const int offset = y * ctx->ccso_stride + x_start;
      av2_copy_array(ctx->temp_rec_uv_buf + offset, s->rec_uv + offset,
                     copy_width);
    }
    if (s->plane > 0)
      ccso_try_chroma_filter(cm, ctx, xd, filter_offset, 0, row_end, x_start);
    else
      ccso_try_luma_filter(cm, ctx, xd, filter_offset, 0, row_end, x_start);
    uint64_t column_distortion;
    compute_distortion(cm, ctx, xd, ctx->temp_rec_uv_buf,
                       ctx->training_dist_block, 0, row_end, x_start,
                       &column_distortion);
  }
}

// Runs the RD-cost training loop for one (candidate, reuse_ccso_idx,
// ref_idx, sb_reuse_idx) combination and updates s->best if it improves
// on the current best for this max_band_log2 iteration.
static AVM_INLINE void run_training(AV2_COMMON *cm, CcsoCtx *ctx,
                                    MACROBLOCKD *xd) {
  CCSO_PROF_START(tt);
  g_ccso_prof.training_calls++;
  g_ccso_prof.run_by_reuse[ctx->reuse_ccso_idx & 1]++;
  g_ccso_prof.run_by_sb_reuse[ctx->sb_reuse_idx & 1]++;
  CcsoCtxCommon *s = &ctx->ccso_cm;
  int8_t *const filter_offset = ctx->filter_offset;
  const int plane = s->plane;
  int training_iter_count = 0;
  bool ccso_enable = true;
  bool keep_training = true;
  bool improvement = false;
  uint64_t filtered_dist_frame;
  uint64_t prev_total_cost = UINT64_MAX;
  int derived_lut_bits = -1;

  while (keep_training &&
         !__atomic_load_n(&ctx->cancel_search, __ATOMIC_RELAXED)) {
    improvement = false;
    g_ccso_prof.training_iters++;

    if (!ctx->skip_filter_calculation) {
      CCSO_PROF_START(cl);
      g_ccso_prof.class_lut_calls++;
      if (ccso_enable) {
        if (!ctx->reuse_ccso_idx) {
          ccso_compute_class_err(ctx);
          derived_lut_bits = derive_lut_offset(ctx, filter_offset);
          if (!ctx->ccso_bo_only && ctx->edge_clf == 1) {
            // The fold only writes class-2 entries (d0 or d1 == 2), outside
            // the priced edge interval of edge_clf 1.
            fold_lut_edge_clf1(filter_offset, 1 << ctx->max_band_log2);
          }
        } else {
          derived_lut_bits = -1;
          const int max_band = 1 << ctx->max_band_log2;
          av2_copy_array(filter_offset,
                         ctx->ref_frame_ccso_info->filter_offset[plane],
                         max_band * 16);
          if (!ctx->ccso_bo_only && ctx->edge_clf == 1) {
            fold_lut_edge_clf1(filter_offset, max_band);
          }
        }
      }
      CCSO_PROF_END(cl, class_lut_us);
      if (!cm->bru.enabled &&
          xd->plane[plane].dst.crop_width == xd->plane[plane].dst.width &&
          xd->plane[plane].dst.crop_height == xd->plane[plane].dst.height) {
        CCSO_PROF_START(sd);
        g_ccso_prof.dist_calls++;
        ccso_stats_distortion_training(cm, ctx, xd, filter_offset);
        CCSO_PROF_END(sd, dist_us);
      } else if (!cm->bru.enabled &&
                 xd->plane[plane].subsampling_x ==
                     xd->plane[plane].subsampling_y) {
        /* Fused pixel-domain filter and distortion. */
        CCSO_PROF_START(dt);
        g_ccso_prof.dist_calls++;
        ccso_filter_distortion(cm, ctx, xd, filter_offset,
                               ctx->training_dist_block,
                               &filtered_dist_frame);
        CCSO_PROF_END(dt, dist_us);
      } else if (s->dist_from_stats) {
        dist_from_class_stats(cm, ctx, xd, filter_offset);
      } else if (!cm->bru.enabled) {
        CCSO_PROF_START(cp);
        g_ccso_prof.copy_calls++;
        av2_copy_array(ctx->temp_rec_uv_buf, s->rec_uv,
                       xd->plane[plane].dst.height * ctx->ccso_stride);
        CCSO_PROF_END(cp, copy_us);
        CCSO_PROF_START(ft);
        g_ccso_prof.filter_calls++;
        g_ccso_prof.luma_filter_calls += plane == 0;
        g_ccso_prof.chroma_filter_calls += plane != 0;
        g_ccso_prof.filter_by_reuse[ctx->reuse_ccso_idx & 1][0]++;
        g_ccso_prof.filter_by_ref[ctx->ref_idx < 8 ? ctx->ref_idx : 7]++;
        if (plane > 0)
          ccso_try_chroma_filter(cm, ctx, xd, filter_offset, 0, s->ccso_nvfb,
                                 0);
        else
          ccso_try_luma_filter(cm, ctx, xd, filter_offset, 0, s->ccso_nvfb, 0);
        CCSO_PROF_END(ft, filter_us);
        CCSO_PROF_START(dt);
        g_ccso_prof.dist_calls++;
        compute_distortion(cm, ctx, xd, ctx->temp_rec_uv_buf,
                           ctx->training_dist_block, 0, s->ccso_nvfb, 0,
                           &filtered_dist_frame);
        CCSO_PROF_END(dt, dist_us);
      } else {
        // Compute the per filter unit distortions (ctx->training_dist_block);
        // the frame total is not needed here.
        ccso_run_rows(cm, ctx, xd, CCSO_JOB_FILTER, 0, filter_offset, NULL,
                      NULL);
      }
    } else {
      g_ccso_prof.training_skip_filter++;
    }

    uint64_t cur_total_dist = 0;
    int cur_total_rate = 0;
    const bool check_fixed_point = !ctx->reuse_ccso_idx && !ctx->sb_reuse_idx;
    bool incoming_enable = ccso_enable;
    avm_cdf_prob cdf_seed_before[CCSO_CONTEXT][CDF_SIZE(2)];
    if (check_fixed_point) {
      av2_copy(cdf_seed_before, cm->fc->ccso_cdf[plane]);
    }

    bool control_changed = false;
    CCSO_PROF_START(bl);
    g_ccso_prof.blk_calls++;
    if (ctx->sb_reuse_idx) {
      get_sb_reuse_dist(cm, ctx, xd, &cur_total_dist, &cur_total_rate,
                        &ccso_enable);
      cur_total_rate = av2_cost_literal(
          ctx->reuse_ccso_idx ? 0 : avm_ceil_log2(s->num_ref_frames));
    } else {
      derive_blk_md(cm, ctx, xd, &cur_total_dist, &cur_total_rate,
                    &ccso_enable, &control_changed);
    }
    CCSO_PROF_END(bl, blk_us);
    bool fixed_point = false;
    if (check_fixed_point && incoming_enable && ccso_enable) {
      fixed_point =
          !control_changed &&
          memcmp(cdf_seed_before, cm->fc->ccso_cdf[plane],
                 sizeof(cdf_seed_before)) == 0;
    }

    if (ccso_enable) {
      CCSO_PROF_START(ct);
      const int lut_bits = derived_lut_bits >= 0
                               ? derived_lut_bits
                               : count_lut_bits(ctx, filter_offset);
      int cur_total_bits = lut_bits + (ctx->ccso_bo_only ? s->frame_bits_bo_only
                                                         : s->frame_bits);

      if (!ctx->ccso_bo_only && !quant_sz[ctx->scale_idx][ctx->quant_idx]) {
        // remove one frame bit for quant sz is 0 case
        cur_total_bits -= 1;
      }

      cur_total_rate +=
          (ctx->reuse_ccso_idx
               ? av2_cost_literal(2 + avm_ceil_log2(s->num_ref_frames))
               : av2_cost_literal(cur_total_bits));
      const uint64_t cur_total_cost =
          RDCOST(s->rdmult, cur_total_rate, cur_total_dist * 16);
      if (cur_total_cost < prev_total_cost) {
        prev_total_cost = cur_total_cost;
        improvement = true;
      }
      if (cur_total_cost < ctx->best.filtered_cost) {
        ctx->best.filtered_cost = cur_total_cost;
        ctx->best.reuse_ccso = ctx->reuse_ccso_idx;
        ctx->best.sb_reuse_ccso = ctx->sb_reuse_idx;
        ctx->best.quant_idx = ctx->quant_idx;
        ctx->best.scale_idx = ctx->scale_idx;
        ctx->best.ext_filter_support = ctx->ext_filter_support;
        ctx->best.ccso_bo_only = ctx->ccso_bo_only;
        ctx->best.ref_idx = ctx->ref_idx - 1;
        av2_copy_array(ctx->best.filter_offset, filter_offset,
                       (1 << ctx->max_band_log2) * 16);
        ctx->best.edge_classifier = ctx->edge_clf;
        ctx->best.band_log2 = ctx->max_band_log2;
        av2_copy_array(ctx->best_filter_control, ctx->filter_control,
                       s->sb_count);
      }
      CCSO_PROF_END(ct, cost_us);
    }

    training_iter_count++;
    if (!improvement || fixed_point ||
        training_iter_count > CCSO_MAX_ITERATIONS || ctx->sb_reuse_idx ||
        ctx->reuse_ccso_idx) {
      keep_training = false;
    }
  }
  CCSO_PROF_END(tt, training_us);
}

// Tries sb_reuse_idx = 0 (fresh per-superblock enable decision) and, when
// s->check_sb_reuse allows it, sb_reuse_idx = 1 (reuse s->ref_frame_ccso_info's
// per-superblock pattern instead).
static AVM_INLINE void search_sb_reuse_idx(AV2_COMMON *cm, CcsoCtx *ctx,
                                           MACROBLOCKD *xd) {
  CcsoCtxCommon *s = &ctx->ccso_cm;

  for (uint8_t sb_reuse_idx = 0; sb_reuse_idx <= ctx->check_sb_reuse;
       ++sb_reuse_idx) {
    if (sb_reuse_idx == 0 && ctx->reuse_ccso_idx == 0 && ctx->ref_idx > 0)
      continue;

    ctx->sb_reuse_idx = sb_reuse_idx;

    if (sb_reuse_idx) {
      // Overwrite filter control
      av2_copy_array(ctx->filter_control,
                     ctx->ref_frame_ccso_info->sb_filter_control[s->plane],
                     s->sb_count);
    } else {
      int control_idx = 0;
      for (int y = 0; y < s->ccso_nvfb; y++) {
        for (int x = 0; x < s->ccso_nhfb; x++) {
          ctx->filter_control[control_idx++] = 1;
        }
      }
    }

    run_training(cm, ctx, xd);
  }
}

// Tries ref_idx = 0 (no reference reuse) and each valid reference frame
// index for s->reuse_ccso_idx
static AVM_INLINE void search_ref_idx(AV2_COMMON *cm, CcsoCtx *ctx,
                                      MACROBLOCKD *xd) {
  CcsoCtxCommon *s = &ctx->ccso_cm;
  const int plane = s->plane;
  const int ccso_blk_size = s->ccso_blk_size;
  const int ss_x = xd->plane[plane].subsampling_x;
  const int ss_y = xd->plane[plane].subsampling_y;
  const uint8_t reuse_ccso_idx = ctx->reuse_ccso_idx;
  RefCntBuffer *ref_frame = NULL;
  CcsoInfo *ccso_info = NULL;

  for (int ref_idx = 0;
       ref_idx <= s->num_ref_frames &&
       !__atomic_load_n(&ctx->cancel_search, __ATOMIC_RELAXED);
       ref_idx++) {
    ctx->ref_frame_ccso_info = NULL;

    if (reuse_ccso_idx > 0 && ref_idx == 0) continue;
    // do not use BRU frame as ref for now
    if (ref_idx == cm->bru.update_ref_idx) continue;

    if (ref_idx > 0) {
      ref_frame = get_ref_frame_buf(cm, ref_idx - 1);
      if (ref_frame->is_restricted) continue;

      ccso_info = &ref_frame->ccso_info;
      if (!ccso_info->ccso_enable[plane]) continue;

      ctx->ref_frame_ccso_info = ccso_info;

      int repeat_ref = 0;
      for (int idx = 0; idx < ctx->checked_reuse_ref_idx[reuse_ccso_idx];
           idx++) {
        if (ctx->checked_reuse_ref[reuse_ccso_idx][idx] ==
            ccso_info->reuse_root_ref[plane]) {
          repeat_ref = 1;
          break;
        }
      }
      if (repeat_ref) continue;

      const int slot = ctx->checked_reuse_ref_idx[reuse_ccso_idx];
      ctx->checked_reuse_ref[reuse_ccso_idx][slot] =
          ctx->ref_frame_ccso_info->reuse_root_ref[plane];
      ctx->checked_reuse_ref_idx[reuse_ccso_idx]++;
    }

    ctx->ref_idx = ref_idx;

    if (reuse_ccso_idx) {
      if (ccso_info == NULL ||
          !((ctx->scale_idx == ccso_info->scale_idx[plane]) &&
            (ctx->ccso_bo_only == ccso_info->ccso_bo_only[plane]) &&
            (ctx->ext_filter_support == ccso_info->ext_filter_support[plane]) &&
            (ctx->quant_idx == ccso_info->quant_idx[plane]) &&
            (ctx->edge_clf == ccso_info->edge_clf[plane]) &&
            (ctx->max_band_log2 == ccso_info->max_band_log2[plane]))) {
        continue;
      }
    }

    ctx->check_sb_reuse = s->check_ccso && (ccso_info != NULL) &&
                          (cm->mi_params.mi_rows == ref_frame->mi_rows) &&
                          (cm->mi_params.mi_cols == ref_frame->mi_cols) &&
                          (ss_y == ccso_info->subsampling_y[plane]) &&
                          (ss_x == ccso_info->subsampling_x[plane]) &&
                          (ccso_blk_size == ccso_info->ccso_blk_size) &&
                          (ccso_blk_size == CCSO_BLK_SIZE);

    search_sb_reuse_idx(cm, ctx, xd);

    if (reuse_ccso_idx == 0) ctx->skip_filter_calculation = true;
  }
}

// Evaluates new filter / reference frame's already-derived filter for the
// current candidate
static AVM_INLINE void search_reuse_ccso_idx(AV2_COMMON *cm, CcsoCtx *ctx,
                                             MACROBLOCKD *xd) {
  for (int reuse_ccso_idx = 0; reuse_ccso_idx <= 1; reuse_ccso_idx++) {
    ctx->reuse_ccso_idx = reuse_ccso_idx;
    ctx->skip_filter_calculation = false;
    search_ref_idx(cm, ctx, xd);
  }
}

// Evaluates every max_band_log2 value for the current
// (scale_idx, so mode, filter_support, quant_idx, edge_clf) candidate,
// updates ctx->final whenever a new frame-wide best is found.
static AVM_INLINE void search_max_band_log2(AV2_COMMON *cm, CcsoCtx *ctx,
                                            MACROBLOCKD *xd) {
  CcsoCtxCommon *s = &ctx->ccso_cm;

  for (int max_band_log2 = 0;
       max_band_log2 < ctx->num_band_iter &&
       !__atomic_load_n(&ctx->cancel_search, __ATOMIC_RELAXED);
       max_band_log2++) {
    if (!ctx->ccso_bo_only && !((s->eo_band_mask >> max_band_log2) & 1)) {
      continue;
    }
    g_ccso_prof.band_iters++;
    if (ctx->ccso_bo_only) g_ccso_prof.cand_bo_by_band[max_band_log2]++;
    ctx->max_band_log2 = max_band_log2;
    ctx->shift_bits = cm->seq_params.bit_depth - max_band_log2;
    if (ctx->ccso_bo_only) {
      ccso_pre_compute_class_err_bo(cm, ctx, xd);
    } else {
      if (ctx->init_shift_bits != ctx->shift_bits ||
          !reuse_ccso_class_info(cm)) {
        ccso_pre_compute_class_err(cm, ctx, xd);
      } else {
        const int max_band = 1 << max_band_log2;

        for (int d0 = 0; d0 < ctx->max_edge_interval; d0++) {
          for (int d1 = 0; d1 < ctx->max_edge_interval; d1++) {
            av2_copy_array(ctx->total_class_err[d0][d1][0],
                           ctx->reuse_total_class_err[d0][d1][0],
                           max_band * ctx->stats_stride);
            av2_copy_array(ctx->total_class_cnt[d0][d1][0],
                           ctx->reuse_total_class_cnt[d0][d1][0],
                           max_band * ctx->stats_stride);
          }
        }
      }
    }

    memset(ctx->checked_reuse_ref, -1, sizeof(ctx->checked_reuse_ref));
    av2_zero_array(ctx->checked_reuse_ref_idx, 2);
    ctx->best.filtered_cost = UINT64_MAX;

    search_reuse_ccso_idx(cm, ctx, xd);

    if (ctx->best.filtered_cost < ctx->final.filtered_cost) {
      ctx->final = ctx->best;
      av2_copy_array(ctx->final_filter_control, ctx->best_filter_control,
                     s->sb_count);
    }
  }
}

// Derives the edge_clf 1 class statistics from the edge_clf 0 statistics
// stored in reuse_total_class_*: class 0 maps to 0 and classes 1 and 2 map to
// 1, so each folded entry is the sum over the folded classes. Sets
// total_class_* to the folded finest-band statistics and mirrors them into
// reuse_total_class_* for the coarser band iterations.
static AVM_INLINE void ccso_copy_fold_stats(int *dst_err, int *dst_cnt,
                                            const int *src_err,
                                            const int *src_cnt, int n) {
  for (int i = 0; i < n; ++i) {
    dst_err[i] = src_err[i];
    dst_cnt[i] = src_cnt[i];
  }
}

static AVM_INLINE void ccso_sum2_fold_stats(int *dst_err, int *dst_cnt,
                                            const int *e1, const int *c1,
                                            const int *e2, const int *c2,
                                            int n) {
  for (int i = 0; i < n; ++i) {
    dst_err[i] = e1[i] + e2[i];
    dst_cnt[i] = c1[i] + c2[i];
  }
}

static AVM_INLINE void ccso_sum4_fold_stats(int *dst_err, int *dst_cnt,
                                            const int *e1, const int *c1,
                                            const int *e2, const int *c2,
                                            const int *e3, const int *c3,
                                            const int *e4, const int *c4,
                                            int n) {
  for (int i = 0; i < n; ++i) {
    dst_err[i] = e1[i] + e2[i] + e3[i] + e4[i];
    dst_cnt[i] = c1[i] + c2[i] + c3[i] + c4[i];
  }
}

static void ccso_fold_class_stats(CcsoCtx *ctx, int max_band) {
  CCSO_PROF_START(pt);
  g_ccso_prof.fold_calls++;
  const int stats_stride = ctx->stats_stride;
  const int n = max_band * stats_stride;
  ccso_copy_fold_stats(
      ctx->total_class_err[0][0][0], ctx->total_class_cnt[0][0][0],
      ctx->reuse_total_class_err[0][0][0],
      ctx->reuse_total_class_cnt[0][0][0], n);
  ccso_sum2_fold_stats(
      ctx->total_class_err[0][1][0], ctx->total_class_cnt[0][1][0],
      ctx->reuse_total_class_err[0][1][0],
      ctx->reuse_total_class_cnt[0][1][0],
      ctx->reuse_total_class_err[0][2][0],
      ctx->reuse_total_class_cnt[0][2][0], n);
  ccso_sum2_fold_stats(
      ctx->total_class_err[1][0][0], ctx->total_class_cnt[1][0][0],
      ctx->reuse_total_class_err[1][0][0],
      ctx->reuse_total_class_cnt[1][0][0],
      ctx->reuse_total_class_err[2][0][0],
      ctx->reuse_total_class_cnt[2][0][0], n);
  ccso_sum4_fold_stats(
      ctx->total_class_err[1][1][0], ctx->total_class_cnt[1][1][0],
      ctx->reuse_total_class_err[1][1][0],
      ctx->reuse_total_class_cnt[1][1][0],
      ctx->reuse_total_class_err[1][2][0],
      ctx->reuse_total_class_cnt[1][2][0],
      ctx->reuse_total_class_err[2][1][0],
      ctx->reuse_total_class_cnt[2][1][0],
      ctx->reuse_total_class_err[2][2][0],
      ctx->reuse_total_class_cnt[2][2][0], n);
  for (int d0 = 0; d0 < 2; ++d0) {
    for (int d1 = 0; d1 < 2; ++d1) {
      av2_copy_array(ctx->reuse_total_class_err[d0][d1][0],
                     ctx->total_class_err[d0][d1][0], n);
      av2_copy_array(ctx->reuse_total_class_cnt[d0][d1][0],
                     ctx->total_class_cnt[d0][d1][0], n);
    }
  }
  CCSO_PROF_END(pt, fold_us);
}

// For a given [plane, scale_idx, so mode, eo switchable filter type, qstep,
// edge classifier], this function performs rdo search across max bands,
// reference's ccso filter offsets / new filter offsets and selects params with
// best rdo.
static AVM_INLINE void search_edge_clf(AV2_COMMON *cm, CcsoCtx *ctx,
                                       MACROBLOCKD *xd) {
  const int total_band_log2_plus1 = ctx->ccso_bo_only ? 7 : 4;
  const int total_band_log2 = total_band_log2_plus1 - 1;
  const int edge_clf = ctx->edge_clf;

  ctx->num_band_iter = total_band_log2_plus1;
  g_ccso_prof.edge_clf_iter++;
  ctx->max_edge_interval = edge_clf_to_edge_interval[edge_clf];
  ctx->last_best_cost = ctx->final.filtered_cost;

  if (quant_sz[ctx->scale_idx][ctx->quant_idx] == 0 && edge_clf == 1) {
    g_ccso_prof.edge_clf1_skipped++;
    return;
  }

  if (!ctx->ccso_bo_only) {
    const bool fold_edge_clf1 = edge_clf == 1 && reuse_ccso_class_info(cm);
    const int max_band = 1 << total_band_log2;
    ctx->init_shift_bits = cm->seq_params.bit_depth - total_band_log2;
    ctx->shift_bits = ctx->init_shift_bits;

    if (fold_edge_clf1) {
      const bool cache_match =
          ctx->last_class_stats_valid && !ctx->last_class_stats_folded &&
          ctx->last_class_stats_scale_idx == ctx->scale_idx &&
          ctx->last_class_stats_ext_filter_support == ctx->ext_filter_support &&
          ctx->last_class_stats_quant_idx == ctx->quant_idx;
      if (!cache_match) {
        // The edge_clf 1 statistics are the folded edge_clf 0 statistics;
        // derive the edge_clf 0 classes first when they are not already held.
        const int saved_edge_clf = ctx->edge_clf;
        ctx->edge_clf = 0;
        if (!cm->bru.enabled) {
          if (ctx->precomputed_class_valid &&
              ctx->precomputed_quant_idx == ctx->quant_idx) {
            if (ctx->precomputed_class_from_alt) {
              for (int d0 = 0; d0 < ctx->max_edge_interval; ++d0) {
                for (int d1 = 0; d1 < ctx->max_edge_interval; ++d1) {
                  av2_copy_array(ctx->reuse_total_class_err[d0][d1][0],
                                 ctx->total_class_err[d0][d1][max_band],
                                 max_band * ctx->stats_stride);
                  av2_copy_array(ctx->reuse_total_class_cnt[d0][d1][0],
                                 ctx->total_class_cnt[d0][d1][max_band],
                                 max_band * ctx->stats_stride);
                }
              }
            }
            ctx->precomputed_class_valid = false;
            ctx->precomputed_class_from_alt = false;
          } else {
            ccso_derive_src_info_and_class_err(
                cm, ctx, xd, !ccso_stats_dist_usable(cm, ctx, xd), -1);
          }
        } else {
          ccso_derive_src_info_lfmt(cm, ctx, xd);
          ccso_pre_compute_class_err(cm, ctx, xd);
        }
        ctx->edge_clf = saved_edge_clf;
      }
      ccso_fold_class_stats(ctx, max_band);
      ctx->last_class_stats_valid = true;
      ctx->last_class_stats_folded = true;
      ctx->last_class_stats_scale_idx = ctx->scale_idx;
      ctx->last_class_stats_ext_filter_support = ctx->ext_filter_support;
      ctx->last_class_stats_quant_idx = ctx->quant_idx;
    } else if (!cm->bru.enabled) {
      // Fused sample-class derivation and class-statistics accumulation for
      // edge_clf 0.
      if (ctx->precomputed_class_valid &&
          ctx->precomputed_quant_idx == ctx->quant_idx) {
        if (ctx->precomputed_class_from_alt) {
          for (int d0 = 0; d0 < ctx->max_edge_interval; ++d0) {
            for (int d1 = 0; d1 < ctx->max_edge_interval; ++d1) {
              av2_copy_array(ctx->reuse_total_class_err[d0][d1][0],
                             ctx->total_class_err[d0][d1][max_band],
                             max_band * ctx->stats_stride);
              av2_copy_array(ctx->reuse_total_class_cnt[d0][d1][0],
                             ctx->total_class_cnt[d0][d1][max_band],
                             max_band * ctx->stats_stride);
            }
          }
        }
        ctx->precomputed_class_valid = false;
        ctx->precomputed_class_from_alt = false;
      } else {
        ccso_derive_src_info_and_class_err(
            cm, ctx, xd, !ccso_stats_dist_usable(cm, ctx, xd), -1);
      }
      ctx->last_class_stats_valid = true;
      ctx->last_class_stats_folded = false;
      ctx->last_class_stats_scale_idx = ctx->scale_idx;
      ctx->last_class_stats_ext_filter_support = ctx->ext_filter_support;
      ctx->last_class_stats_quant_idx = ctx->quant_idx;
    } else {
      ccso_derive_src_info_lfmt(cm, ctx, xd);
      ccso_pre_compute_class_err(cm, ctx, xd);
      ctx->last_class_stats_valid = false;
      ctx->last_class_stats_folded = false;
    }
  }

  search_max_band_log2(cm, ctx, xd);
}

typedef struct {
  uint8_t bo_only;
  uint8_t scale_idx;
  uint8_t ext_filter_support;
  uint8_t quant_idx;
  uint8_t edge_clf;
} CcsoSearchJobInfo;

static AVM_INLINE CcsoSearchJobInfo ccso_param_unpack(uint16_t job) {
  CcsoSearchJobInfo entry;
  entry.bo_only = (job >> 8) & 1;
  entry.scale_idx = (job >> 6) & 3;
  entry.ext_filter_support = (job >> 3) & 7;
  entry.quant_idx = (job >> 1) & 3;
  entry.edge_clf = job & 1;
  return entry;
}

static int ccso_get_ranked_param_set(const AV2_COMMON *cm) {
  const int qindex_offset = MAXQ_OFFSET * (cm->seq_params.bit_depth - 8);
  const int qindex = cm->quant_params.base_qindex;
  if (qindex < 135 + qindex_offset) return 0;
  if (qindex < 185 + qindex_offset) return 1;
  return 2;
}

static void ccso_account_candidate(const CcsoSearchJobInfo *const entry) {
  g_ccso_prof.candidates++;
  if (entry->bo_only) {
    g_ccso_prof.candidates_bo++;
    g_ccso_prof.cand_bo_by_scale[entry->scale_idx]++;
  } else {
    g_ccso_prof.candidates_filter++;
    g_ccso_prof.cand_by_scale[entry->scale_idx]++;
    g_ccso_prof.cand_by_filter[entry->ext_filter_support]++;
    g_ccso_prof.cand_by_quant[entry->quant_idx]++;
  }
}

static void ccso_apply_candidate_entry(CcsoCtx *const ctx,
                                       const CcsoSearchJobInfo *const entry) {
  ctx->scale_idx = entry->scale_idx;
  ctx->ccso_bo_only = entry->bo_only;
  ctx->ext_filter_support = entry->ext_filter_support;
  ctx->quant_idx = entry->quant_idx;
  ctx->edge_clf = entry->edge_clf;
}

typedef struct CcsoSpecTask {
  AV2_COMMON *cm;
  MACROBLOCKD *xd;
  CcsoCtx *ctx;
  CcsoProf prof;
} CcsoSpecTask;

static void ccso_spec_eval_inline(CcsoSpecTask *const task) {
  memset(&task->prof, 0, sizeof(task->prof));
  CcsoProf *const prev = g_ccso_prof_tls;
  g_ccso_prof_tls = &task->prof;
  if (!__atomic_load_n(&task->ctx->cancel_search, __ATOMIC_RELAXED))
    search_edge_clf(task->cm, task->ctx, task->xd);
  g_ccso_prof_tls = prev;
}

static int ccso_spec_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  ccso_spec_eval_inline((CcsoSpecTask *)arg1);
  return 1;
}

static int ccso_spec_prepare_pair(AV2_COMP *cpi, AV2_COMMON *cm, CcsoCtx *ctx,
                                  MACROBLOCKD *xd, CcsoCtx *spec_out[2]) {
  for (int lane = 0; lane < 2; ++lane) {
    CcsoCtx *s = cpi->ccso_spec_ctx[lane];
    if (s == NULL) {
      s = (CcsoCtx *)avm_calloc(1, sizeof(CcsoCtx));
      if (s == NULL) return 0;
      cpi->ccso_spec_ctx[lane] = s;
    }
    ccso_ctx_reset(s);
    s->ccso_cm = ctx->ccso_cm;
    s->ccso_stride = ctx->ccso_stride;
    s->ccso_stride_ext = ctx->ccso_stride_ext;
    s->cancel_search = 0;
    if (lane == 0 && ctx->lfmt_threads_req > 1 && ctx->lfmt_workers != NULL) {
      s->lfmt_threads_req = ctx->lfmt_threads_req;
      s->lfmt_workers = ctx->lfmt_workers;
    } else {
      s->lfmt_threads_req = 0;
      s->lfmt_workers = NULL;
    }
    s->lfmt_nthreads = 1;
    s->workers = ctx->workers;
    s->num_workers = 1;
    s->final.filtered_cost = UINT64_MAX;
    s->final.ref_idx = -1;
    av2_ccso_alloc_search_buffers(cm, s, ctx->ccso_stride,
                                  xd->plane[AVM_PLANE_Y].dst.height,
                                  ctx->ccso_cm.sb_count);
    s->ccso_cm.unfiltered_dist_block = ctx->ccso_cm.unfiltered_dist_block;
    spec_out[lane] = s;
  }
  return 1;
}

static void ccso_merge_candidate(CcsoCtx *const dst, const CcsoCtx *const src) {
  if (src->final.filtered_cost < dst->final.filtered_cost) {
    dst->final = src->final;
    memcpy(dst->final_filter_control, src->final_filter_control,
           (size_t)dst->ccso_cm.sb_count * sizeof(*dst->final_filter_control));
  }
}

static int ccso_update_bail_rule(const CcsoCtx *const ctx,
                                 uint64_t best_unfiltered_cost,
                                 uint64_t min_gain, int bail_passes,
                                 uint64_t *prev_cost, int *no_improve_count) {
  if (!bail_passes) return 0;
  const uint64_t cost = AVMMIN(ctx->final.filtered_cost, best_unfiltered_cost);
  if (cost + min_gain <= *prev_cost) {
    *prev_cost = cost;
    *no_improve_count = 0;
  } else if (++(*no_improve_count) >= bail_passes) {
    return 1;
  }
  return 0;
}

// Searches the ranked parameter table in order. Adjacent ranked entries are
// evaluated concurrently on private candidate contexts with independent CDF
// seeds and training scratch; results are merged and the bail rule advances in
// rank order, cancelling a speculative next entry once the cutoff is known.
static void ccso_param_search(AV2_COMP *cpi, AV2_COMMON *cm, CcsoCtx *ctx,
                              MACROBLOCKD *xd, uint64_t best_unfiltered_cost,
                              int bail_passes) {
  const uint16_t *lut = ccso_ranked_params_lut[ccso_get_ranked_param_set(cm)];
  const uint64_t min_gain = AVMMAX(best_unfiltered_cost / 10000, 1);  // 0.01%
  uint64_t prev_cost = best_unfiltered_cost;
  int no_improve_count = 0;
  const int speculative =
      ctx->spec_enabled && ctx->spec_num_workers > 0 &&
      ctx->spec_workers != NULL && cpi != NULL;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();

  int i = 0;
  while (i < CCSO_RANKED_PARAM_SIZE) {
    if (speculative && i + 1 < CCSO_RANKED_PARAM_SIZE) {
      CcsoCtx *spec[2];
      if (ccso_spec_prepare_pair(cpi, cm, ctx, xd, spec)) {
        const CcsoSearchJobInfo e0 = ccso_param_unpack(lut[i]);
        const CcsoSearchJobInfo e1 = ccso_param_unpack(lut[i + 1]);
        ccso_account_candidate(&e0);
        ccso_account_candidate(&e1);
        ccso_apply_candidate_entry(spec[0], &e0);
        ccso_apply_candidate_entry(spec[1], &e1);
        CcsoSpecTask t0, t1;
        memset(&t0, 0, sizeof(t0));
        memset(&t1, 0, sizeof(t1));
        t0.cm = cm;
        t0.xd = xd;
        t0.ctx = spec[0];
        t1.cm = cm;
        t1.xd = xd;
        t1.ctx = spec[1];
        AVxWorker *const worker = ctx->spec_workers;
        worker->hook = ccso_spec_worker_hook;
        worker->data1 = &t1;
        worker->data2 = NULL;
        winterface->launch(worker);
        ccso_spec_eval_inline(&t0);
        ccso_merge_candidate(ctx, spec[0]);
        const int stop0 = ccso_update_bail_rule(
            ctx, best_unfiltered_cost, min_gain, bail_passes, &prev_cost,
            &no_improve_count);
        if (stop0)
          __atomic_store_n(&spec[1]->cancel_search, 1, __ATOMIC_RELAXED);
        const int sync_ok = winterface->sync(worker);
        if (!sync_ok) {
          avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                             "CCSO speculative worker failed");
        }
        CcsoProf *const active = ccso_prof_active();
        ccso_prof_merge(active, &t0.prof);
        ccso_prof_merge(active, &t1.prof);
        if (stop0) break;
        if (!__atomic_load_n(&spec[1]->cancel_search, __ATOMIC_RELAXED)) {
          ccso_merge_candidate(ctx, spec[1]);
          if (ccso_update_bail_rule(ctx, best_unfiltered_cost, min_gain,
                                    bail_passes, &prev_cost,
                                    &no_improve_count)) {
            i += 2;
            break;
          }
        }
        i += 2;
        continue;
      }
    }
    const CcsoSearchJobInfo entry = ccso_param_unpack(lut[i]);
    ccso_apply_candidate_entry(ctx, &entry);
    ccso_account_candidate(&entry);
    const bool precomputed_now = ctx->precomputed_class_valid &&
                                 ctx->precomputed_quant_idx == ctx->quant_idx;
    if (!precomputed_now && !ctx->ccso_bo_only && !cm->bru.enabled &&
        ctx->edge_clf == 0 && ctx->quant_idx + 1 < 4 &&
        ccso_stats_dist_usable(cm, ctx, xd) && !ctx->precomputed_class_valid &&
        i + 1 < CCSO_RANKED_PARAM_SIZE) {
      const CcsoSearchJobInfo next = ccso_param_unpack(lut[i + 1]);
      if (!next.bo_only && next.scale_idx == ctx->scale_idx &&
          next.ext_filter_support == ctx->ext_filter_support &&
          next.edge_clf == 0 && next.quant_idx == ctx->quant_idx + 1) {
        const int total_band_log2 = 3;
        const uint16_t qstep_b = quant_sz[ctx->scale_idx][ctx->quant_idx + 1];
        ctx->init_shift_bits = cm->seq_params.bit_depth - total_band_log2;
        ctx->shift_bits = ctx->init_shift_bits;
        g_ccso_prof.dual_fused_calls++;
        ccso_derive_src_info_and_class_err(cm, ctx, xd, false, (int)qstep_b);
        ctx->precomputed_class_valid = true;
        ctx->precomputed_quant_idx = ctx->quant_idx;
        ctx->precomputed_class_from_alt = false;
        ctx->alt_pending = true;
        ctx->alt_quant_idx = ctx->quant_idx + 1;
      }
    }
    search_edge_clf(cm, ctx, xd);
    if (ctx->alt_pending) {
      ctx->precomputed_class_valid = true;
      ctx->precomputed_quant_idx = ctx->alt_quant_idx;
      ctx->precomputed_class_from_alt = true;
      ctx->alt_pending = false;
    }
    if (ccso_update_bail_rule(ctx, best_unfiltered_cost, min_gain, bail_passes,
                              &prev_cost, &no_improve_count)) {
      break;
    }
    ++i;
  }
}

// Writes val into the MB_MODE_INFO field that stores CCSO's per-block
// enable state for `plane`.
static void set_mbmi_ccso_blk(MB_MODE_INFO *mbmi, int plane, uint8_t val) {
  if (plane == AVM_PLANE_Y) {
    mbmi->ccso_blk_y = val;
  } else if (plane == AVM_PLANE_U) {
    mbmi->ccso_blk_u = val;
  } else {
    mbmi->ccso_blk_v = val;
  }
}

static void finalize_ccso_plane(AV2_COMMON *cm, CcsoCtx *ctx, ThreadData *td,
                                int disable_ccso) {
  CcsoInfo *cur_frame_ccso_info = &cm->cur_frame->ccso_info;
  CcsoCtxCommon *s = &ctx->ccso_cm;
  CcsoCandidate *final = &ctx->final;
  MACROBLOCKD *const xd = &td->mb.e_mbd;
  const int plane = s->plane;
  const int ss_x = xd->plane[plane].subsampling_x;
  const int ss_y = xd->plane[plane].subsampling_y;

  cur_frame_ccso_info->subsampling_x[plane] = ss_x;
  cur_frame_ccso_info->subsampling_y[plane] = ss_y;
  if (disable_ccso) {
    av2_zero_array(ctx->final_filter_control, s->sb_count);
    cm->ccso_info.ccso_enable[plane] = false;
    av2_zero_array(cur_frame_ccso_info->sb_filter_control[plane], s->sb_count);
    cm->cur_frame->ccso_info.ccso_enable[plane] = false;
    return;
  }

  cm->ccso_info.ccso_enable[plane] = true;
  cm->ccso_info.sb_reuse_ccso[plane] = final->sb_reuse_ccso;
  cm->ccso_info.reuse_ccso[plane] = final->reuse_ccso;
  CcsoInfo *ref_frame_ccso_info = NULL;
  if (final->reuse_ccso || final->sb_reuse_ccso) {
    RefCntBuffer *const ref_frame = get_ref_frame_buf(cm, final->ref_idx);
    assert(ref_frame != NULL);
    ref_frame_ccso_info = &ref_frame->ccso_info;
    cm->ccso_info.ccso_ref_idx[plane] = final->ref_idx;
  }
  cur_frame_ccso_info->ccso_enable[plane] = true;
  cur_frame_ccso_info->ccso_blk_size = s->ccso_blk_size;
  cur_frame_ccso_info->reuse_root_ref[plane] =
      cm->current_frame.display_order_hint;

  CommonModeInfoParams *const mi_params = &cm->mi_params;
  bool *cur_frame_filter_control =
      cur_frame_ccso_info->sb_filter_control[plane];
  const BLOCK_SIZE bsize = xd->mi[0]->sb_type[PLANE_TYPE_Y];
  const int f_w = 1 << s->ccso_blk_size >> MI_SIZE_LOG2;
  const int f_h = 1 << s->ccso_blk_size >> MI_SIZE_LOG2;
  const int step_h = (mi_size_high[bsize] + f_h - 1) / f_h;
  const int step_w = (mi_size_wide[bsize] + f_w - 1) / f_w;
  const int sb_unit_size_x =
      (1 << s->log2_filter_unit_size_x >> (MI_SIZE_LOG2 - ss_x));
  const int sb_unit_size_y =
      (1 << s->log2_filter_unit_size_y >> (MI_SIZE_LOG2 - ss_y));
  const int ccso_mib_size_y = (1 << (s->ccso_blk_size - MI_SIZE_LOG2));
  const int ccso_mib_size_x = (1 << (s->ccso_blk_size - MI_SIZE_LOG2));

  if (!final->sb_reuse_ccso) {
    for (int y_sb = 0; y_sb < s->ccso_nvfb; y_sb += step_h) {
      for (int x_sb = 0; x_sb < s->ccso_nhfb; x_sb += step_w) {
        const bool sb_filter_control =
            ctx->final_filter_control[y_sb * s->ccso_nhfb + x_sb];
        for (int row = y_sb; row < y_sb + step_h; row++) {
          for (int col = x_sb; col < x_sb + step_w; col++) {
            cur_frame_filter_control[row * s->ccso_nhfb + col] =
                sb_filter_control;

            const int mi_row = f_h * row;
            const int mi_col = f_w * col;
            int grid_idx = mi_row * mi_params->mi_stride + mi_col;
            MB_MODE_INFO *mbmi = mi_params->mi_grid_base[grid_idx];

            // for tile skip, no valid mi exist
            if (cm->bru.enabled &&
                bru_is_fu_skipped_mbmi(cm, sb_unit_size_x * col,
                                       sb_unit_size_y * row, f_w, f_h)) {
              assert(sb_filter_control == 0);
            }
            set_mbmi_ccso_blk(mbmi, plane, sb_filter_control);

            for (int j = 0;
                 j < AVMMIN(ccso_mib_size_y, mi_params->mi_rows - mi_row);
                 j++) {
              for (int k = 0;
                   k < AVMMIN(ccso_mib_size_x, mi_params->mi_cols - mi_col);
                   k++) {
                grid_idx = get_mi_grid_idx(mi_params, mi_row + j, mi_col + k);
                mbmi = mi_params->mi_grid_base[grid_idx];
                set_mbmi_ccso_blk(mbmi, plane, sb_filter_control);
              }
            }
          }
        }

#if CONFIG_ENTROPY_STATS
        const int ccso_ctx = get_ccso_context(y_sb, x_sb, s->ccso_nhfb,
                                              ctx->final_filter_control);

        ++td->counts->default_ccso_cnts
              [plane][ccso_ctx]
              [ctx->final_filter_control[y_sb * s->ccso_nhfb + x_sb]];
#endif
      }
    }
  } else {
    assert(ref_frame_ccso_info != NULL);
    bool *ref_frame_filter_control =
        ref_frame_ccso_info->sb_filter_control[plane];
    av2_copy_array(cur_frame_filter_control, ref_frame_filter_control,
                   s->sb_count);
    for (int y_sb = 0; y_sb < s->ccso_nvfb; y_sb++) {
      for (int x_sb = 0; x_sb < s->ccso_nhfb; x_sb++) {
        int grid_idx = f_h * y_sb * mi_params->mi_stride + f_w * x_sb;
        MB_MODE_INFO *mbmi = mi_params->mi_grid_base[grid_idx];
        bool filter_control =
            ref_frame_filter_control[y_sb * s->ccso_nhfb + x_sb];
        set_mbmi_ccso_blk(mbmi, plane, filter_control);
      }
    }
  }
  if (!cm->ccso_info.reuse_ccso[plane]) {
    av2_copy_array(cm->ccso_info.filter_offset[plane], final->filter_offset,
                   (1 << final->band_log2) * 16);
    cm->ccso_info.quant_idx[plane] = final->quant_idx;
    cm->ccso_info.scale_idx[plane] = final->scale_idx;
    cm->ccso_info.ext_filter_support[plane] = final->ext_filter_support;
    cm->ccso_info.ccso_bo_only[plane] = final->ccso_bo_only;
    cm->ccso_info.max_band_log2[plane] = final->band_log2;
    cm->ccso_info.edge_clf[plane] = final->edge_classifier;

    av2_copy_array(cur_frame_ccso_info->filter_offset[plane],
                   final->filter_offset, (1 << final->band_log2) * 16);
    cur_frame_ccso_info->quant_idx[plane] = final->quant_idx;
    cur_frame_ccso_info->scale_idx[plane] = final->scale_idx;
    cur_frame_ccso_info->ext_filter_support[plane] = final->ext_filter_support;
    cur_frame_ccso_info->ccso_bo_only[plane] = final->ccso_bo_only;
    cur_frame_ccso_info->max_band_log2[plane] = final->band_log2;
    cur_frame_ccso_info->edge_clf[plane] = final->edge_classifier;
  } else {
    av2_copy_ccso_filters(&cm->ccso_info, ref_frame_ccso_info, plane, 1, 0,
                          s->sb_count);
    av2_copy_ccso_filters(cur_frame_ccso_info, ref_frame_ccso_info, plane, 1, 0,
                          s->sb_count);
  }

  if (final->reuse_ccso && final->sb_reuse_ccso) {
    assert(ref_frame_ccso_info != NULL);
    cur_frame_ccso_info->reuse_root_ref[plane] =
        ref_frame_ccso_info->reuse_root_ref[plane];
  }
}

typedef struct {
  CcsoCtx *ctx;
  const uint16_t *rec_uv;
  int ccso_stride;
  int ccso_nhfb;
  int blk_log2_x;
  int blk_log2_y;
  int blk_size_x;
  int blk_size_y;
  int h;
  int w;
  int num_rows;
  int num_cols;
  int max_val;
} CcsoRecExtremaArg;

static void ccso_rec_extrema_rows(void *argp, int worker, int nthreads) {
  const CcsoRecExtremaArg *arg = (const CcsoRecExtremaArg *)argp;
  CcsoCtx *ctx = arg->ctx;
  const int r0 = (int)(((int64_t)arg->num_rows * worker) / nthreads);
  const int r1 = (int)(((int64_t)arg->num_rows * (worker + 1)) / nthreads);
  for (int r = r0; r < r1; ++r) {
    const int y0 = r * arg->blk_size_y;
    const int y1 = AVMMIN(arg->h, y0 + arg->blk_size_y);
    for (int c = 0; c < arg->num_cols; ++c) {
      const int x0 = c * arg->blk_size_x;
      const int x1 = AVMMIN(arg->w, x0 + arg->blk_size_x);
      uint16_t mn = (uint16_t)arg->max_val;
      uint16_t mx = 0;
      for (int yy = y0; yy < y1; ++yy) {
        const uint16_t *row =
            arg->rec_uv + (int64_t)yy * arg->ccso_stride;
        for (int xx = x0; xx < x1; ++xx) {
          const uint16_t v = row[xx];
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
      }
      const int fb = r * arg->ccso_nhfb + c;
      ctx->rec_fu_min[fb] = mn;
      ctx->rec_fu_max[fb] = mx;
    }
  }
}

static void ccso_compute_rec_extrema_lfmt(
    AV2_COMMON *cm, CcsoCtx *ctx, MACROBLOCKD *xd, const uint16_t *rec_uv,
    int ccso_stride, int ccso_nhfb, int blk_log2_x, int blk_log2_y,
    int stats_stride, int sb_count, int plane) {
  const int h = xd->plane[plane].dst.height;
  const int w = xd->plane[plane].dst.width;
  const int blk_size_x = 1 << blk_log2_x;
  const int blk_size_y = 1 << blk_log2_y;
  const int max_val = (1 << cm->seq_params.bit_depth) - 1;
  for (int fb = 0; fb < stats_stride; ++fb) {
    ctx->rec_fu_min[fb] = (uint16_t)max_val;
    ctx->rec_fu_max[fb] = 0;
  }
  int lo = 0;
  int hi = 0;
  if (h > 0 && w > 0) {
    CcsoRecExtremaArg arg;
    memset(&arg, 0, sizeof(arg));
    arg.ctx = ctx;
    arg.rec_uv = rec_uv;
    arg.ccso_stride = ccso_stride;
    arg.ccso_nhfb = ccso_nhfb;
    arg.blk_log2_x = blk_log2_x;
    arg.blk_log2_y = blk_log2_y;
    arg.blk_size_x = blk_size_x;
    arg.blk_size_y = blk_size_y;
    arg.h = h;
    arg.w = w;
    arg.num_rows = (h + blk_size_y - 1) >> blk_log2_y;
    arg.num_cols = (w + blk_size_x - 1) >> blk_log2_x;
    arg.max_val = max_val;
    ccso_lfmt_init(ctx);
    const int cap = AVMMAX(1, AVMMIN(ctx->lfmt_nthreads, arg.num_rows));
    ccso_lfmt_run(ctx, ccso_rec_extrema_rows, &arg, cap);
    lo = max_val;
    hi = 0;
    for (int fb = 0; fb < sb_count; ++fb) {
      if (ctx->rec_fu_min[fb] < lo) lo = ctx->rec_fu_min[fb];
      if (ctx->rec_fu_max[fb] > hi) hi = ctx->rec_fu_max[fb];
    }
  }
  ctx->rec_min = lo;
  ctx->rec_max = hi;
}

/* Derive the look-up table for a color component using a plane-private
   context. Final mode-info commit is deferred to the caller. */
static void derive_ccso_filter(AV2_COMP *cpi, CcsoCtx *ctx, const int plane,
                               const uint16_t *org_uv,
                               const uint16_t *ext_rec_y,
                               const uint16_t *rec_uv, int rdmult,
                               bool error_resilient_frame_seen) {
  AV2_COMMON *const cm = &cpi->common;
  ThreadData *td = &cpi->td;
  MACROBLOCKD *const xd = &td->mb.e_mbd;
  const int ccso_stride = xd->plane[AVM_PLANE_Y].dst.width;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int ss_x = xd->plane[plane].subsampling_x;
  const int ss_y = xd->plane[plane].subsampling_y;
  const int ccso_blk_size = get_ccso_unit_size_log2_adaptive_tile(cm);
  const int log2_filter_unit_size_y = ccso_blk_size - ss_y;
  const int log2_filter_unit_size_x = ccso_blk_size - ss_x;
  const int log2_proc_unit_size =
      cm->mib_size_log2 - AVMMAX(ss_x, ss_y) + MI_SIZE_LOG2;
  const int ccso_nvfb =
      ((mi_params->mi_rows >> ss_y) + (1 << log2_filter_unit_size_y >> 2) - 1) /
      (1 << log2_filter_unit_size_y >> 2);
  const int ccso_nhfb =
      ((mi_params->mi_cols >> ss_x) + (1 << log2_filter_unit_size_x >> 2) - 1) /
      (1 << log2_filter_unit_size_x >> 2);
  const int sb_count = ccso_nvfb * ccso_nhfb;
  const int stats_stride = (sb_count + 7) & ~7;

  uint8_t frame_bits = 1;  // ccso_planes[ plane ]
  frame_bits += 1;         // ccso_bo_only[ plane ]
  frame_bits += 2;         // ccso_scale_idx[ plane ]
  frame_bits += 2;         // ccso_quant_idx[ plane ]
  frame_bits += 3;         // ccso_ext_filter[ plane ]
  frame_bits += 1;         // ccso_edge_clf[ plane ]
  frame_bits += 2;         // ccso_max_band_log2[ plane ]

  uint8_t frame_bits_bo_only = 1;  // ccso_planes[ plane ]
  frame_bits_bo_only += 1;         // ccso_bo_only[ plane ]
  frame_bits_bo_only += 2;         // ccso_scale_idx[ plane ]
  frame_bits_bo_only += 3;         // ccso_max_band_log2[ plane ]

  int check_ccso = 0;
  const bool is_frame_intra_or_switch =
      frame_is_intra_only(cm) || frame_is_sframe(cm);
  const int num_ref_frames =
      (is_frame_intra_or_switch || error_resilient_frame_seen)
          ? 0
          : cm->ref_frames_info.num_total_refs;

  if (!is_frame_intra_or_switch) {
    frame_bits += 1;  // reuse_ccso[ plane ]
    frame_bits += 1;  // sb_reuse_ccso[ plane ]

    frame_bits_bo_only += 1;  // reuse_ccso[ plane ]
    frame_bits_bo_only += 1;  // sb_reuse_ccso[ plane ]

    check_ccso = 1;
  }

  // alloc ccso search context
  ccso_ctx_reset(ctx);
  av2_ccso_alloc_search_buffers(cm, ctx, ccso_stride,
                                xd->plane[AVM_PLANE_Y].dst.height, sb_count);

  // init ccso search context
  // With one thread, or with the multi-threaded search switched off, the
  // passes run on the calling thread.
  // Row-parallel row passes that are not handled by AV2_LFMT always run
  // inline so plane-parallel searches never reuse the tile worker pool.
  ctx->workers = cpi->mt_info.workers;
  ctx->num_workers = 1;
  CcsoCtxCommon *ccso_cm = &ctx->ccso_cm;
  ccso_cm->org_uv = org_uv;
  ccso_cm->ext_rec_y = ext_rec_y;
  ccso_cm->rec_uv = rec_uv;
  ccso_cm->unfiltered_dist_block = ctx->unfiltered_dist_block;
  ccso_cm->plane = plane;
  ccso_cm->rdmult = rdmult;
  ccso_cm->ccso_blk_size = ccso_blk_size;
  ccso_cm->log2_filter_unit_size_x = log2_filter_unit_size_x;
  ccso_cm->log2_filter_unit_size_y = log2_filter_unit_size_y;
  ccso_cm->log2_proc_unit_size = log2_proc_unit_size;
  ccso_cm->ccso_nvfb = ccso_nvfb;
  ccso_cm->ccso_nhfb = ccso_nhfb;
  ccso_cm->sb_count = sb_count;
  ccso_cm->frame_bits = frame_bits;
  ccso_cm->frame_bits_bo_only = frame_bits_bo_only;
  ccso_cm->check_ccso = check_ccso;
  ccso_cm->num_ref_frames = num_ref_frames;
  ccso_cm->reuse_bo_class_stats = cpi->sf.lpf_sf.ccso_reuse_bo_class_stats;
  // At least one of the four edge offset band counts must be searched.
  assert(cpi->sf.lpf_sf.ccso_eo_band_mask & 0xF);
  ccso_cm->eo_band_mask = cpi->sf.lpf_sf.ccso_eo_band_mask;
  ccso_cm->dist_from_stats =
      cpi->sf.lpf_sf.ccso_dist_from_stats && !cm->bru.enabled;

  ctx->final.filtered_cost = UINT64_MAX;
  ctx->final.ref_idx = -1;
  ctx->ccso_stride = ccso_stride;
  ctx->ccso_stride_ext = ccso_stride + (CCSO_PADDING_SIZE << 1);

  // Range of the reconstructed plane and per-filter-unit extrema. If an FU
  // cannot reach the interval where any effective CCSO offset can clamp, its
  // statistics distortion is exact and can replace the pixel filter.
  ccso_compute_rec_extrema_lfmt(cm, ctx, xd, rec_uv, ccso_stride, ccso_nhfb,
                                log2_filter_unit_size_x,
                                log2_filter_unit_size_y, stats_stride,
                                sb_count, plane);
  g_ccso_prof.plane_frames++;

  uint64_t unfiltered_dist_frame;
  ccso_compute_unfiltered_dist_lfmt(cm, ctx, xd, rec_uv,
                                    ctx->unfiltered_dist_block,
                                    &unfiltered_dist_frame);
  for (int fb = sb_count; fb < stats_stride; ++fb) {
    ctx->unfiltered_dist_block[fb] = 0;
  }
  unfiltered_dist_frame =
      ROUND_POWER_OF_TWO(unfiltered_dist_frame, (xd->bd - 8) * 2);
  uint64_t best_unfiltered_cost = adjust_unfiltered_plane_rdcost(
      RDCOST(rdmult, av2_cost_literal(1), unfiltered_dist_frame * 16),
      cpi->sf.lc_sf.skip_plane_ccso);

  ctx->precomputed_class_valid = false;
  ctx->alt_pending = false;
  ctx->last_class_stats_valid = false;
  ctx->last_class_stats_folded = false;
  CCSO_PROF_START(ps);
  ccso_param_search(
      cpi, cm, ctx, xd, best_unfiltered_cost,
      plane == AVM_PLANE_Y
          ? cpi->sf.lpf_sf.ccso_terminate_search_luma_pass_count
          : cpi->sf.lpf_sf.ccso_terminate_search_chroma_pass_count);
  CCSO_PROF_END(ps, param_search_us);

  ctx->disable_ccso = best_unfiltered_cost < ctx->final.filtered_cost;
}

typedef struct {
  const uint16_t *src_buf[MAX_MB_PLANE];
  int src_stride[MAX_MB_PLANE];
  const uint16_t *rec_buf[MAX_MB_PLANE];
  int rec_stride[MAX_MB_PLANE];
  uint16_t *org_dst[MAX_MB_PLANE];
  uint16_t *rec_dst[MAX_MB_PLANE];
  int width[MAX_MB_PLANE];
  int height[MAX_MB_PLANE];
  int plane_row_offset[MAX_MB_PLANE + 1];
  int dst_stride;
  int num_planes;
  int total_rows;
  int starts[MAX_NUM_THREADS + 1];
} CcsoStageArg;

static void ccso_stage_planes_rows(void *argp, int worker, int nthreads) {
  (void)nthreads;
  const CcsoStageArg *arg = (const CcsoStageArg *)argp;
  const int g0 = arg->starts[worker];
  const int g1 = arg->starts[worker + 1];
  int plane = 0;
  for (int g = g0; g < g1; ++g) {
    while (plane + 1 < arg->num_planes &&
           g >= arg->plane_row_offset[plane + 1]) {
      plane++;
    }
    const int row = g - arg->plane_row_offset[plane];
    const int width = arg->width[plane];
    av2_copy_array(arg->org_dst[plane] + (int64_t)row * arg->dst_stride,
                   arg->src_buf[plane] + (int64_t)row * arg->src_stride[plane],
                   width);
    av2_copy_array(arg->rec_dst[plane] + (int64_t)row * arg->dst_stride,
                   arg->rec_buf[plane] + (int64_t)row * arg->rec_stride[plane],
                   width);
  }
}

void av2_ccso_stage_planes_lfmt(AV2_COMP *cpi, AV2_COMMON *cm,
                                MACROBLOCKD *xd) {
  CcsoStageArg arg;
  memset(&arg, 0, sizeof(arg));
  const int num_planes = av2_num_planes(cm);
  arg.num_planes = num_planes;
  arg.dst_stride = xd->plane[AVM_PLANE_Y].dst.width;
  const YV12_BUFFER_CONFIG *const src = cpi->source;
  int total_rows = 0;
  for (int plane = 0; plane < num_planes; ++plane) {
    arg.plane_row_offset[plane] = total_rows;
    arg.src_buf[plane] = src->buffers[plane];
    arg.src_stride[plane] = src->strides[plane == AVM_PLANE_Y ? 0 : 1];
    arg.rec_buf[plane] = xd->plane[plane].dst.buf;
    arg.rec_stride[plane] = xd->plane[plane].dst.stride;
    arg.org_dst[plane] = cpi->ccso_org_uv[plane];
    arg.rec_dst[plane] = cpi->ccso_rec_uv[plane];
    arg.width[plane] = xd->plane[plane].dst.width;
    arg.height[plane] = xd->plane[plane].dst.height;
    total_rows += arg.height[plane];
  }
  arg.plane_row_offset[num_planes] = total_rows;
  arg.total_rows = total_rows;
  if (total_rows == 0) return;
  CcsoCtx *const ctx = &cpi->ccso_ctx;
  ctx->lfmt_threads_req = av2_lfmt_num_workers(cpi);
  ctx->lfmt_workers = av2_lfmt_pool_get(cpi, ctx->lfmt_threads_req);
  ccso_lfmt_init(ctx);
  int nthreads = ctx->lfmt_nthreads;
  if (nthreads > total_rows) nthreads = total_rows;
  if (nthreads < 1) nthreads = 1;
  int64_t total_cost = 0;
  for (int plane = 0; plane < num_planes; ++plane) {
    total_cost += (int64_t)arg.width[plane] * arg.height[plane];
  }
  arg.starts[0] = 0;
  int next = 0;
  int64_t cum = 0;
  int g = 0;
  for (int plane = 0; plane < num_planes; ++plane) {
    for (int row = 0; row < arg.height[plane]; ++row, ++g) {
      cum += arg.width[plane];
      while (next + 1 < nthreads && total_cost > 0 &&
             cum * nthreads >= total_cost * (next + 1)) {
        next++;
        arg.starts[next] = g + 1;
      }
    }
  }
  while (next < nthreads) {
    next++;
    arg.starts[next] = total_rows;
  }
  ccso_lfmt_run(ctx, ccso_stage_planes_rows, &arg, nthreads);
}

void av2_ccso_apply_frame_lfmt(AV2_COMP *cpi, YV12_BUFFER_CONFIG *frame,
                               MACROBLOCKD *xd, const uint16_t *ext_rec_y) {
  AV2_COMMON *const cm = &cpi->common;
  CcsoCtx *const ctx = &cpi->ccso_ctx;
  const int num_planes = av2_num_planes(cm);
  av2_setup_dst_planes(xd->plane, frame, 0, 0, 0, num_planes, NULL);
  int total_rows = 0;
  for (int plane = 0; plane < num_planes; ++plane) {
    if (!cm->ccso_info.ccso_enable[plane]) continue;
    const int pic_height = xd->plane[plane].dst.height;
    total_rows +=
        (pic_height + (1 << CCSO_PROC_BLK_LOG2) - 1) >> CCSO_PROC_BLK_LOG2;
  }
  if (total_rows == 0) return;

  CcsoApplyQueue q;
  memset(&q, 0, sizeof(q));
  q.cm = cm;
  q.xd = xd;
  q.ext_rec_y = ext_rec_y;
  for (int plane = 0; plane < num_planes; ++plane) {
    q.dst_buf[plane] = xd->plane[plane].dst.buf;
    q.dst_stride[plane] = xd->plane[plane].dst.stride;
    q.dst_width[plane] = xd->plane[plane].dst.width;
    q.dst_height[plane] = xd->plane[plane].dst.height;
  }
  CHECK_MEM_ERROR(cm, q.jobs,
                  (AV2CCSOMTInfo *)avm_malloc(sizeof(*q.jobs) * total_rows));
#if CONFIG_MULTITHREAD
  pthread_mutex_init(&q.job_mutex, NULL);
#endif
  const int jobs = ccso_apply_enqueue(&q, cm);
  if (jobs > 0) {
    ccso_lfmt_init(ctx);
    const int cap = AVMMAX(1, AVMMIN(ctx->lfmt_nthreads, jobs));
    ccso_lfmt_run(ctx, ccso_apply_rows_lfmt, &q, cap);
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_destroy(&q.job_mutex);
#endif
  avm_free(q.jobs);
  q.jobs = NULL;
}

static int ccso_plane_sb_count(const AV2_COMMON *const cm,
                               const MACROBLOCKD *const xd, int plane) {
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  const int ccso_blk_size = get_ccso_unit_size_log2_adaptive_tile(cm);
  const int ss_x = xd->plane[plane].subsampling_x;
  const int ss_y = xd->plane[plane].subsampling_y;
  const int log2_fu_y = ccso_blk_size - ss_y;
  const int log2_fu_x = ccso_blk_size - ss_x;
  const int ccso_nvfb =
      ((mi_params->mi_rows >> ss_y) + (1 << log2_fu_y >> 2) - 1) /
      (1 << log2_fu_y >> 2);
  const int ccso_nhfb =
      ((mi_params->mi_cols >> ss_x) + (1 << log2_fu_x >> 2) - 1) /
      (1 << log2_fu_x >> 2);
  return ccso_nvfb * ccso_nhfb;
}

static CcsoCtx *ccso_get_plane_ctx(AV2_COMP *cpi, int plane) {
  if (plane == AVM_PLANE_Y) return &cpi->ccso_ctx;
  if (cpi->ccso_extra_ctx[plane] == NULL) {
    cpi->ccso_extra_ctx[plane] =
        (CcsoCtx *)avm_calloc(1, sizeof(CcsoCtx));
  }
  return cpi->ccso_extra_ctx[plane];
}

typedef struct CcsoPlaneTask {
  AV2_COMP *cpi;
  AV2_COMMON *cm;
  MACROBLOCKD *xd;
  CcsoCtx *ctx;
  int plane;
  const uint16_t *org_uv;
  const uint16_t *ext_rec_y;
  const uint16_t *rec_uv;
  int rdmult;
  bool error_resilient_frame_seen;
  CcsoProf prof;
} CcsoPlaneTask;

static void ccso_plane_task_run(CcsoPlaneTask *const task) {
  memset(&task->prof, 0, sizeof(task->prof));
  CcsoProf *const prev = g_ccso_prof_tls;
  g_ccso_prof_tls = &task->prof;
  derive_ccso_filter(task->cpi, task->ctx, task->plane, task->org_uv,
                     task->ext_rec_y, task->rec_uv, task->rdmult,
                     task->error_resilient_frame_seen);
  g_ccso_prof_tls = prev;
}

static int ccso_plane_worker_hook(void *arg1, void *arg2) {
  (void)arg2;
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  ccso_plane_task_run((CcsoPlaneTask *)arg1);
  return 1;
}

/* Derive the look-up table for a frame */
void av2_ccso_search(struct AV2_COMP *cpi, const uint16_t *ext_rec_y,
                     uint16_t *rec_uv[MAX_MB_PLANE],
                     uint16_t *org_uv[MAX_MB_PLANE],
                     bool error_resilient_frame_seen) {
  AV2_COMMON *const cm = &cpi->common;
  ThreadData *td = &cpi->td;
  MACROBLOCKD *const xd = &td->mb.e_mbd;
  const int num_planes = av2_num_planes(cm);
  const int rdmult_weight = clamp(cm->quant_params.base_qindex >> 3, 1, 37);
  const int rdmult = td->mb.rdmult;
  MultiThreadInfo *const mt_info = &cpi->mt_info;

  cm->ccso_info.ccso_frame_flag = false;
  for (int plane = AVM_PLANE_Y; plane < num_planes; ++plane) {
    cm->cur_frame->ccso_info.ccso_enable[plane] = false;
    cm->ccso_info.ccso_enable[plane] = false;
    cm->ccso_info.sb_reuse_ccso[plane] = false;
    cm->ccso_info.reuse_ccso[plane] = false;
  }
  if ((int64_t)rdmult * rdmult_weight >= INT_MAX) return;
  av2_setup_dst_planes(xd->plane, &cm->cur_frame->buf, 0, 0, 0, num_planes,
                       NULL);
  cm->ccso_info.ccso_blk_size = get_ccso_unit_size_log2_adaptive_tile(cm);

  CcsoCtx *plane_ctx[MAX_MB_PLANE] = { NULL, NULL, NULL };
  int have_extra = 1;
  if (num_planes > 1) {
    for (int plane = 1; plane < num_planes; ++plane) {
      plane_ctx[plane] = ccso_get_plane_ctx(cpi, plane);
      if (plane_ctx[plane] == NULL) have_extra = 0;
    }
  }
  plane_ctx[AVM_PLANE_Y] = &cpi->ccso_ctx;
  const int parallel_planes =
      num_planes > 1 && have_extra && mt_info->workers != NULL &&
      mt_info->num_workers >= num_planes - 1;

  if (parallel_planes) {
    const int y_width = xd->plane[AVM_PLANE_Y].dst.width;
    const int y_height = xd->plane[AVM_PLANE_Y].dst.height;
    for (int plane = 0; plane < num_planes; ++plane) {
      CcsoCtx *const ctx = plane_ctx[plane];
      ccso_ctx_reset(ctx);
      const int sb_count = ccso_plane_sb_count(cm, xd, plane);
      av2_ccso_alloc_search_buffers(cm, ctx, y_width, y_height, sb_count);
    }
    const int outer_tasks = num_planes - 1;
    av2_lfmt_track_runnable_workers(outer_tasks);
    const int lfmt_threads = av2_lfmt_num_workers(cpi);
    AVxWorker *const lfmt_workers =
        lfmt_threads > 1 ? av2_lfmt_pool_get(cpi, lfmt_threads) : NULL;
    plane_ctx[AVM_PLANE_Y]->lfmt_threads_req = lfmt_threads;
    plane_ctx[AVM_PLANE_Y]->lfmt_workers = lfmt_workers;
    for (int plane = 1; plane < num_planes; ++plane) {
      plane_ctx[plane]->lfmt_threads_req = 0;
      plane_ctx[plane]->lfmt_workers = NULL;
    }
    const int spare_workers = mt_info->num_workers - outer_tasks;
    for (int plane = 0; plane < num_planes; ++plane) {
      plane_ctx[plane]->spec_enabled = 0;
      plane_ctx[plane]->spec_num_workers = 0;
      plane_ctx[plane]->spec_workers = NULL;
    }
    if (spare_workers > 0) {
      plane_ctx[AVM_PLANE_Y]->spec_enabled = 1;
      plane_ctx[AVM_PLANE_Y]->spec_num_workers = 1;
      plane_ctx[AVM_PLANE_Y]->spec_workers =
          &mt_info->workers[outer_tasks];
    }
    CcsoPlaneTask tasks[MAX_MB_PLANE];
    memset(tasks, 0, sizeof(tasks));
    for (int plane = 0; plane < num_planes; ++plane) {
      int rdmult_plane = (plane == AVM_PLANE_Y) ? rdmult : ((rdmult * 7) >> 3);
      rdmult_plane =
          av2_scale_resized_lpf_rdmult(cpi, rdmult_plane, plane != AVM_PLANE_Y);
      CcsoPlaneTask *const t = &tasks[plane];
      t->cpi = cpi;
      t->cm = cm;
      t->xd = xd;
      t->ctx = plane_ctx[plane];
      t->plane = plane;
      t->org_uv = org_uv[plane];
      t->ext_rec_y = ext_rec_y;
      t->rec_uv = rec_uv[plane];
      t->rdmult = rdmult_plane;
      t->error_resilient_frame_seen = error_resilient_frame_seen;
    }
    const AVxWorkerInterface *const winterface = avm_get_worker_interface();
    for (int plane = 1; plane < num_planes; ++plane) {
      AVxWorker *const worker = &mt_info->workers[plane - 1];
      worker->hook = ccso_plane_worker_hook;
      worker->data1 = &tasks[plane];
      worker->data2 = NULL;
      winterface->launch(worker);
    }
    ccso_plane_task_run(&tasks[AVM_PLANE_Y]);
    int had_error = 0;
    for (int plane = 1; plane < num_planes; ++plane) {
      had_error |= !winterface->sync(&mt_info->workers[plane - 1]);
    }
    av2_lfmt_track_runnable_workers(-outer_tasks);
    for (int plane = 0; plane < num_planes; ++plane) {
      ccso_prof_merge(&g_ccso_prof_master, &tasks[plane].prof);
    }
    if (had_error) {
      avm_internal_error(&cm->error, AVM_CODEC_ERROR,
                         "CCSO plane search worker failed");
    }
    for (int plane = num_planes - 1; plane >= AVM_PLANE_Y; --plane) {
      CcsoCtx *const ctx = plane_ctx[plane];
      finalize_ccso_plane(cm, ctx, td, ctx->disable_ccso);
      cm->ccso_info.ccso_frame_flag |= cm->ccso_info.ccso_enable[plane];
    }
    return;
  }

  // Sequential fallback when there are not enough workers for independent
  // planes; still uses the deferred-finalize context path.
  CcsoCtx *const ctx = &cpi->ccso_ctx;
  ctx->lfmt_threads_req = av2_lfmt_num_workers(cpi);
  ctx->lfmt_workers =
      av2_lfmt_pool_get(cpi, ctx->lfmt_threads_req);
  ctx->spec_enabled = mt_info->workers != NULL && mt_info->num_workers > 0;
  ctx->spec_num_workers = ctx->spec_enabled ? 1 : 0;
  ctx->spec_workers = ctx->spec_enabled ? &mt_info->workers[0] : NULL;
  for (int plane = num_planes - 1; plane >= AVM_PLANE_Y; --plane) {
    int rdmult_plane = (plane == AVM_PLANE_Y) ? rdmult : ((rdmult * 7) >> 3);
    rdmult_plane =
        av2_scale_resized_lpf_rdmult(cpi, rdmult_plane, plane != AVM_PLANE_Y);
    derive_ccso_filter(cpi, ctx, plane, org_uv[plane], ext_rec_y,
                       rec_uv[plane], rdmult_plane, error_resilient_frame_seen);
    finalize_ccso_plane(cm, ctx, td, ctx->disable_ccso);
    cm->ccso_info.ccso_frame_flag |= cm->ccso_info.ccso_enable[plane];
  }
}
