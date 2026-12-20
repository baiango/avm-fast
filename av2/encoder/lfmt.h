/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the file LICENSE, a copy
 * can be obtained from the Alliance for Open Media at aomedia.org/license/
 * software-license/bsd-3-c-c/.  If the Alliance for Open Media Patent License
 * 1.0 was not distributed with this source code in the file PATENTS, a copy can
 * be obtained from the Alliance for Open Media at
 * aomedia.org/license/patent-license/.
 */

#ifndef AVM_AV2_ENCODER_LFMT_H_
#define AVM_AV2_ENCODER_LFMT_H_

#include <stdlib.h>

#include "av2/encoder/encoder.h"
#include "av2/common/thread_common.h"
#include "avm_mem/avm_mem.h"
#include "avm_util/avm_thread.h"

#ifdef __cplusplus
extern "C" {
#endif

// Worker-runtime hooks for process-wide automatic LFMT lease accounting.
int avm_worker_runtime_is_default(void);
int avm_worker_lfmt_active_leases(void);
void avm_worker_set_lfmt_auto(AVxWorker *const worker, int enable);

// Frees the persistent per-worker GDF evaluation scratch. Safe to call when
// no scratch exists; must be invoked when the encoder context is destroyed.
static AVM_INLINE void av2_lfmt_gdf_scratch_release(AV2_COMP *cpi) {
  if (cpi == NULL || cpi->gdf_worker_info == NULL) return;
  for (int i = 0; i < cpi->gdf_worker_info_num; ++i) {
    GdfInfo *gi = &cpi->gdf_worker_info[i];
    free_gdf_buffers(gi);
    avm_free(gi->inp_pad_ptr);
    gi->inp_pad_ptr = NULL;
    gi->inp_ptr = NULL;
  }
  avm_free(cpi->gdf_worker_info);
  cpi->gdf_worker_info = NULL;
  cpi->gdf_worker_info_num = 0;
}

// Tears down the shared loop-filter worker pool. Safe to call when no pool
// exists. Must be invoked when the encoder context is destroyed.
static AVM_INLINE void av2_lfmt_pool_release(AV2_COMP *cpi) {
  if (cpi == NULL || cpi->lfmt_pool_workers == NULL) return;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  const int naux = cpi->lfmt_pool_nthreads > 1
                       ? cpi->lfmt_pool_nthreads - 1
                       : 0;
  if (winterface->request_end != NULL && winterface->join != NULL) {
    for (int i = 0; i < naux; ++i) {
      winterface->request_end(&cpi->lfmt_pool_workers[i]);
    }
    for (int i = 0; i < naux; ++i) {
      winterface->join(&cpi->lfmt_pool_workers[i]);
    }
  } else {
    for (int i = 0; i < naux; ++i) {
      winterface->end(&cpi->lfmt_pool_workers[i]);
    }
  }
  avm_free(cpi->lfmt_pool_workers);
  cpi->lfmt_pool_workers = NULL;
  cpi->lfmt_pool_nthreads = 0;
}

// Returns (creating lazily) the shared pool for `nthreads` total workers
// (including the calling thread). Returns NULL when serial or on failure.
// Worker storage is kept at the high-water capacity across stages: growing the
// pool starts only the newly requested suffix, while smaller requests reuse the
// existing prefix. Unwind only the newly started workers on allocation/thread
// failure so the previously active prefix stays intact.
static AVM_INLINE AVxWorker *av2_lfmt_tag_pool(AVxWorker *workers,
                                               int nthreads,
                                               int allow_auto) {
  const int auto_eligible =
      allow_auto && getenv("AV2_LFMT") == NULL && avm_worker_runtime_is_default();
  for (int i = 0; i < nthreads - 1; ++i) {
    avm_worker_set_lfmt_auto(&workers[i], auto_eligible);
  }
  return workers;
}

static AVM_INLINE AVxWorker *av2_lfmt_pool_get(AV2_COMP *cpi, int nthreads) {
  if (cpi == NULL || nthreads <= 1 || nthreads > MAX_NUM_THREADS) return NULL;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  if (cpi->lfmt_pool_workers == NULL) {
    cpi->lfmt_pool_workers = (AVxWorker *)avm_calloc(
        MAX_NUM_THREADS - 1, sizeof(*cpi->lfmt_pool_workers));
    if (cpi->lfmt_pool_workers == NULL) return NULL;
    cpi->lfmt_pool_nthreads = 1;
  }
  const int allow_auto = !cpi->private_lfmt_budget;
  if (cpi->lfmt_pool_nthreads >= nthreads) {
    return av2_lfmt_tag_pool(cpi->lfmt_pool_workers, nthreads, allow_auto);
  }
  const int first_new = cpi->lfmt_pool_nthreads - 1;
  for (int i = first_new; i < nthreads - 1; ++i) {
    AVxWorker *const worker = &cpi->lfmt_pool_workers[i];
    winterface->init(worker);
    worker->thread_name = "avm lfmt wrk";
    if (!winterface->reset(worker)) {
      for (int j = first_new; j < i; ++j) {
        winterface->end(&cpi->lfmt_pool_workers[j]);
        winterface->init(&cpi->lfmt_pool_workers[j]);
      }
      winterface->init(worker);
      return NULL;
    }
  }
  cpi->lfmt_pool_nthreads = nthreads;
  return av2_lfmt_tag_pool(cpi->lfmt_pool_workers, nthreads, allow_auto);
}

// Single source of truth for the AV2_LFMT worker count used by the
// loop-filter stages (restoration, CCSO, GDF, CDEF).
//
//  * AV2_LFMT unset  -> auto: min(cores - 1, 8); serial on <= 2 cores.
//  * AV2_LFMT < 1    -> 0 (explicit serial; overrides auto).
//  * AV2_LFMT = 1    -> 0 (explicit single-thread; same as serial).
//  * AV2_LFMT >= 2   -> n, clamped to MAX_NUM_THREADS.
//  * If the encoder already runs multiple threads/tiles (--threads / row-mt),
//    the loop-filter workers stay serial to avoid oversubscription.
//
// Returns 0 for "stay serial" and >= 2 to run that many loop-filter workers
// (the calling thread participates as one of them).
// AV2_LFMT_NESTED=1 allows the loop-filter worker pool to run underneath a
// multi-threaded (tile / row-mt) encode. The loop-filter stage runs after the
// tiles are joined, so the two pools never have work at the same time; the
// workers would otherwise sit idle through the whole filter stage, which is
// ~half of the main thread's time in a tiled encode.
static AVM_INLINE int av2_lfmt_nested_allowed(void) {
  const char *env = getenv("AV2_LFMT_NESTED");
  return env != NULL && atoi(env) != 0;
}

// Conservative area-based break-even table for automatic LFMT team sizes.
// Small frames do not provide enough filter work to amortize waking a large
// team; explicit AV2_LFMT widths bypass this cap unchanged.
static AVM_INLINE int av2_lfmt_auto_area_cap(const AV2_COMP *cpi, int n) {
  if (cpi == NULL) return n;
  const int w = cpi->common.width;
  const int h = cpi->common.height;
  if (w <= 0 || h <= 0) return n;
  const long long area = (long long)w * (long long)h;
  int cap;
  if (area <= 160LL * 120) {
    cap = 1;
  } else if (area <= 320LL * 180) {
    cap = 2;
  } else if (area <= 480LL * 240) {
    cap = 3;
  } else if (area <= 640LL * 360) {
    cap = 4;
  } else if (area <= 960LL * 540) {
    cap = 6;
  } else {
    cap = 8;
  }
  return n < cap ? n : cap;
}

static AVM_INLINE int av2_lfmt_num_workers(const AV2_COMP *cpi) {
#if CONFIG_MULTITHREAD
  // The loop-filter pool composes with tile threading: tiles finish before the
  // filter search starts, so the pool uses cores that would otherwise idle
  // (measured 1.38x on top of tiles at 1080p, bit-identical output). An explicit
  // AV2_LFMT still needs AV2_LFMT_NESTED=1 to nest, which keeps the old
  // conservative behaviour available; the automatic count does not.
  const char *env = getenv("AV2_LFMT");
  const int tiles_active = cpi != NULL && cpi->oxcf.max_threads > 1;
  int n;
  if (env != NULL) {
    n = atoi(env);
    if (tiles_active && n > 1 && !av2_lfmt_nested_allowed()) return 0;
  } else {
    const int cores = avm_num_cores();
    if (cores <= 2) return 0;
    // Lend only the slots not occupied by workers already executing concurrent
    // coding phases, keeping one slot for the OS and the fixed cap of eight.
    if (cpi != NULL && cpi->private_lfmt_budget) {
      n = cores - 1;
    } else {
      const int busy_workers = av2_lfmt_runnable_workers();
      const int leased_aux = avm_worker_lfmt_active_leases();
      n = cores - 1 - busy_workers - leased_aux;
    }
    if (n > 8) n = 8;
    n = av2_lfmt_auto_area_cap(cpi, n);
  }
  if (n <= 1) return 0;
  if (n > MAX_NUM_THREADS) n = MAX_NUM_THREADS;
  return n;
#else
  (void)cpi;
  return 0;
#endif
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AVM_AV2_ENCODER_LFMT_H_
