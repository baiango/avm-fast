/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0.
 */

#include "av2/encoder/search_threads.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "av2/encoder/encoder_alloc.h"
#include "av2/encoder/context_tree.h"
#include "av2/encoder/hash.h"
#include "av2/encoder/rdopt.h"
#include "av2/encoder/tx_cache.h"
#include "avm_mem/avm_mem.h"
#include "avm_util/avm_thread.h"

#if CONFIG_MULTITHREAD
#include <pthread.h>
#endif

#define SEARCH_OVERLAY_PAD 64
#define SEARCH_MAX_LANES 8
#define SEARCH_GRID_MAX_ROWS (MAX_MIB_SIZE + 3)
#define SEARCH_LOCAL_MAP_INIT 64

typedef struct SearchPtrMap {
  const void *orig;
  void *local;
} SearchPtrMap;

struct SearchLane {
  int lane_id;
  AVxWorker worker;
  AVxWorker *worker_ptr;
  ThreadData *td;
  MB_MODE_INFO_EXT_FRAME mbmi_ext_frame;
  SB_INFO sbi_copy;
  struct avm_internal_error_info error_info;

  SearchPtrMap *mi_map;
  int mi_map_count;
  int mi_map_cap;
  MB_MODE_INFO *mi_pool;
  int mi_pool_count;
  int mi_pool_cap;

  SearchPtrMap *submi_map;
  int submi_map_count;
  int submi_map_cap;
  SUBMB_INFO *submi_pool;
  int submi_pool_count;
  int submi_pool_cap;

  MB_MODE_INFO **mi_grid;
  SUBMB_INFO **submi_grid;
  size_t grid_elems;
  int grid_stride;

  TX_TYPE *tx_win;
  CctxType *cctx_win;
  TX_TYPE *tx_local;
  CctxType *cctx_local;
  size_t tx_win_elems;

  char *above_e[MAX_MB_PLANE];
  char *above_p[MAX_MB_PLANE];
  int above_len;

  uint16_t *overlay[MAX_MB_PLANE];
  int overlay_max_stride;
  int overlay_max_rows;

  uint16_t *eobs[MAX_MB_PLANE];
  uint16_t *bobs[MAX_MB_PLANE];
  uint8_t *txb_ctx[MAX_MB_PLANE];
  uint8_t *color_map[2];
  InterModesInfo *inter_modes_info;
  TxCache *tx_cache;

  PmcArena *arena;
};

typedef struct SearchRun {
  SearchPool *pool;
  SearchTaskFn fn;
  void *args;
  size_t stride;
  int ntasks;
  int lanes;
} SearchRun;

struct SearchPool {
  AV2_COMP *cpi;
  int num_lanes;
  SearchLane *lanes;
  SearchRun *run;
  int busy;
  SearchTaskFn async_fn;
  void *async_arg;
  int async_lane;
#if CONFIG_MULTITHREAD
  pthread_mutex_t run_mutex;
#endif
};

static _Thread_local SearchLane *g_current_search_lane = NULL;

static void search_lane_free_td(AV2_COMP *cpi, SearchLane *lane);

static int search_lane_grow_map(SearchPtrMap **map, int *cap, int need) {
  if (need <= *cap) return 1;
  if (need > MAX_MIB_SQUARE) return 0;
  if (*cap == 0) {
    *map = (SearchPtrMap *)avm_malloc((size_t)MAX_MIB_SQUARE * sizeof(**map));
    if (*map == NULL) return 0;
    *cap = MAX_MIB_SQUARE;
  }
  return need <= *cap;
}

static int search_lane_grow_mi_pool(SearchLane *lane, int need) {
  if (need <= lane->mi_pool_cap) return 1;
  if (need > MAX_MIB_SQUARE) return 0;
  if (lane->mi_pool_cap == 0) {
    lane->mi_pool =
        (MB_MODE_INFO *)avm_malloc((size_t)MAX_MIB_SQUARE * sizeof(*lane->mi_pool));
    if (lane->mi_pool == NULL) return 0;
    lane->mi_pool_cap = MAX_MIB_SQUARE;
  }
  return need <= lane->mi_pool_cap;
}

static int search_lane_grow_submi_pool(SearchLane *lane, int need) {
  if (need <= lane->submi_pool_cap) return 1;
  if (need > MAX_MIB_SQUARE) return 0;
  if (lane->submi_pool_cap == 0) {
    lane->submi_pool =
        (SUBMB_INFO *)avm_malloc((size_t)MAX_MIB_SQUARE * sizeof(*lane->submi_pool));
    if (lane->submi_pool == NULL) return 0;
    lane->submi_pool_cap = MAX_MIB_SQUARE;
  }
  return need <= lane->submi_pool_cap;
}

static void *search_lookup_or_clone_mi(SearchLane *lane,
                                       const MB_MODE_INFO *orig) {
  if (orig == NULL) return NULL;
  for (int i = 0; i < lane->mi_map_count; ++i) {
    if (lane->mi_map[i].orig == orig) return lane->mi_map[i].local;
  }
  if (!search_lane_grow_map(&lane->mi_map, &lane->mi_map_cap,
                            lane->mi_map_count + 1) ||
      !search_lane_grow_mi_pool(lane, lane->mi_pool_count + 1)) {
    return NULL;
  }
  MB_MODE_INFO *dst = &lane->mi_pool[lane->mi_pool_count++];
  *dst = *orig;
  lane->mi_map[lane->mi_map_count].orig = orig;
  lane->mi_map[lane->mi_map_count].local = dst;
  lane->mi_map_count++;
  return dst;
}

static void *search_lookup_or_clone_submi(SearchLane *lane,
                                          const SUBMB_INFO *orig) {
  if (orig == NULL) return NULL;
  for (int i = 0; i < lane->submi_map_count; ++i) {
    if (lane->submi_map[i].orig == orig) return lane->submi_map[i].local;
  }
  if (!search_lane_grow_map(&lane->submi_map, &lane->submi_map_cap,
                            lane->submi_map_count + 1) ||
      !search_lane_grow_submi_pool(lane, lane->submi_pool_count + 1)) {
    return NULL;
  }
  SUBMB_INFO *dst = &lane->submi_pool[lane->submi_pool_count++];
  *dst = *orig;
  lane->submi_map[lane->submi_map_count].orig = orig;
  lane->submi_map[lane->submi_map_count].local = dst;
  lane->submi_map_count++;
  return dst;
}

static const void *search_find_local_mi(const SearchLane *lane,
                                        const void *orig) {
  if (orig == NULL) return NULL;
  for (int i = 0; i < lane->mi_map_count; ++i) {
    if (lane->mi_map[i].orig == orig) return lane->mi_map[i].local;
  }
  return orig;
}

static int search_lane_ensure_grid(SearchLane *lane, int stride) {
  const size_t elems = (size_t)SEARCH_GRID_MAX_ROWS * (size_t)stride;
  if (stride <= lane->grid_stride && lane->mi_grid != NULL &&
      lane->submi_grid != NULL && lane->grid_elems >= elems) {
    lane->grid_stride = stride;
    return 1;
  }
  MB_MODE_INFO **mg =
      (MB_MODE_INFO **)avm_calloc(elems + (size_t)stride, sizeof(*mg));
  SUBMB_INFO **sg =
      (SUBMB_INFO **)avm_calloc(elems + (size_t)stride, sizeof(*sg));
  TX_TYPE *txw =
      (TX_TYPE *)avm_calloc(elems + (size_t)stride, sizeof(*txw));
  CctxType *cxw =
      (CctxType *)avm_calloc(elems + (size_t)stride, sizeof(*cxw));
  if (mg == NULL || sg == NULL || txw == NULL || cxw == NULL) {
    avm_free(mg);
    avm_free(sg);
    avm_free(txw);
    avm_free(cxw);
    return 0;
  }
  avm_free(lane->mi_grid);
  avm_free(lane->submi_grid);
  avm_free(lane->tx_win);
  avm_free(lane->cctx_win);
  lane->mi_grid = mg;
  lane->submi_grid = sg;
  lane->tx_win = txw;
  lane->cctx_win = cxw;
  lane->grid_elems = elems;
  lane->grid_stride = stride;
  lane->tx_win_elems = elems;
  if (lane->tx_local == NULL) {
    lane->tx_local =
        (TX_TYPE *)avm_calloc(MAX_MIB_SQUARE, sizeof(*lane->tx_local));
    lane->cctx_local =
        (CctxType *)avm_calloc(MAX_MIB_SQUARE, sizeof(*lane->cctx_local));
    if (lane->tx_local == NULL || lane->cctx_local == NULL) return 0;
  }
  return 1;
}

static int search_lane_ensure_above(SearchLane *lane, int len) {
  if (len <= lane->above_len && lane->above_e[0] != NULL) return 1;
  for (int p = 0; p < MAX_MB_PLANE; ++p) {
    char *ne = (char *)avm_calloc((size_t)len, 1);
    char *np = (char *)avm_calloc((size_t)len, 1);
    if (ne == NULL || np == NULL) {
      avm_free(ne);
      avm_free(np);
      return 0;
    }
    avm_free(lane->above_e[p]);
    avm_free(lane->above_p[p]);
    lane->above_e[p] = ne;
    lane->above_p[p] = np;
  }
  lane->above_len = len;
  return 1;
}

static int search_lane_ensure_overlay(SearchLane *lane, int min_stride,
                                      int min_rows) {
  if (min_stride <= lane->overlay_max_stride &&
      min_rows <= lane->overlay_max_rows && lane->overlay[0] != NULL) {
    return 1;
  }
  int stride = lane->overlay_max_stride > min_stride
                   ? lane->overlay_max_stride
                   : min_stride;
  int rows = lane->overlay_max_rows > min_rows ? lane->overlay_max_rows
                                                : min_rows;
  stride = (stride + 31) & ~31;
  rows = (rows + 15) & ~15;
  for (int p = 0; p < MAX_MB_PLANE; ++p) {
    uint16_t *buf =
        (uint16_t *)avm_memalign(32, (size_t)stride * (size_t)rows *
                                         sizeof(uint16_t));
    if (buf == NULL) return 0;
    avm_free(lane->overlay[p]);
    lane->overlay[p] = buf;
  }
  lane->overlay_max_stride = stride;
  lane->overlay_max_rows = rows;
  return 1;
}

static ThreadData *search_lane_alloc_td(AV2_COMP *cpi) {
  AV2_COMMON *const cm = &cpi->common;
  ThreadData *td = NULL;
  CHECK_MEM_ERROR(cm, td, avm_memalign(32, sizeof(*td)));
  av2_zero(*td);
  td->sb_size = cm->sb_size;
  av2_setup_shared_coeff_buffer(cm, &td->shared_coeff_buf);
  CHECK_MEM_ERROR(cm, td->src_diff_buf,
                  avm_memalign(32, MAX_MB_PLANE * MAX_SB_SQUARE *
                                       sizeof(*td->src_diff_buf)));
  CHECK_MEM_ERROR(cm, td->temp_coeff_buf,
                  avm_memalign(32, MAX_MB_PLANE * MAX_TX_SQUARE *
                                       sizeof(*td->temp_coeff_buf)));
  av2_bind_plane_scratch_bufs(td);
  CHECK_MEM_ERROR(cm, td->counts,
                  avm_calloc(1, sizeof(*td->counts)));
  CHECK_MEM_ERROR(cm, td->palette_buffer,
                  avm_memalign(16, sizeof(*td->palette_buffer)));
  alloc_compound_type_rd_buffers(cm, &td->comp_rd_buffer);
  CHECK_MEM_ERROR(cm, td->tmp_conv_dst,
                  avm_memalign(32, MAX_SB_SIZE * MAX_SB_SIZE *
                                       sizeof(*td->tmp_conv_dst)));
  CHECK_MEM_ERROR(cm, td->coef_info,
                  avm_malloc(MAX_TX_SQUARE * sizeof(*td->coef_info)));
  CHECK_MEM_ERROR(cm, td->dqcoeff_buf,
                  avm_memalign(32, MAX_SB_SQUARE *
                                       sizeof(*td->dqcoeff_buf)));
  CHECK_MEM_ERROR(cm, td->upsample_pred,
                  avm_memalign(16, ((MAX_SB_SIZE + 16) + 16) * MAX_SB_SIZE *
                                       sizeof(*td->upsample_pred)));
  CHECK_MEM_ERROR(cm, td->joint_mvd_pred_buf,
                  avm_memalign(32, JOINT_MVD_PRED_BUF_PELS *
                                       sizeof(*td->joint_mvd_pred_buf)));
  CHECK_MEM_ERROR(cm, td->tmp_pred_bufs,
                  avm_memalign(32, MAX_MB_PLANE * MAX_SB_SQUARE *
                                       sizeof(*td->tmp_pred_bufs)));
  CHECK_MEM_ERROR(cm, td->cctx_scratch,
                  avm_memalign(32, (2 * MAX_SB_SQUARE + 4 * MAX_TX_SQUARE) *
                                       sizeof(*td->cctx_scratch)));
  CHECK_MEM_ERROR(cm, td->cctx_recon,
                  avm_memalign(32, 2 * MAX_TX_SQUARE *
                                       sizeof(*td->cctx_recon)));
  CHECK_MEM_ERROR(cm, td->omvs_scratch,
                  avm_memalign(32, 6 * MAX_SB_SQUARE *
                                       sizeof(*td->omvs_scratch)));
  CHECK_MEM_ERROR(cm, td->resi_stat_eobs,
                  avm_memalign(32, MAX_MIB_SQUARE *
                                       sizeof(*td->resi_stat_eobs)));
  CHECK_MEM_ERROR(cm, td->resi_stat_bobs,
                  avm_memalign(32, MAX_MIB_SQUARE *
                                       sizeof(*td->resi_stat_bobs)));
  CHECK_MEM_ERROR(cm, td->resi_stat_txb_entropy_ctx,
                  avm_memalign(32, MAX_MIB_SQUARE *
                                       sizeof(*td->resi_stat_txb_entropy_ctx)));
  CHECK_MEM_ERROR(cm, td->mbmi_ext,
                  avm_calloc(1, sizeof(*td->mbmi_ext)));
  CHECK_MEM_ERROR(cm, td->mb_rd_record,
                  avm_calloc(1, sizeof(*td->mb_rd_record)));
  av2_crc32c_calculator_init(&td->mb_rd_record->crc_calculator);
  CHECK_MEM_ERROR(cm, td->winner_mode_stats,
                  avm_calloc(MAX_WINNER_MODE_COUNT,
                             sizeof(*td->winner_mode_stats)));
  /* OPFL motion search scratch. */
  CHECK_MEM_ERROR(cm, td->opfl_vxy_bufs,
                  avm_memalign(32, N_OF_OFFSETS * 4 *
                                       sizeof(*td->opfl_vxy_bufs)));
  CHECK_MEM_ERROR(cm, td->opfl_gxy_bufs,
                  avm_memalign(32, MAX_SB_SQUARE * 4 *
                                       sizeof(*td->opfl_gxy_bufs)));
  CHECK_MEM_ERROR(cm, td->opfl_dst_bufs,
                  avm_memalign(32, MAX_SB_SQUARE * 2 *
                                       sizeof(*td->opfl_dst_bufs)));
  for (int i = 0; i < 2; ++i) {
    CHECK_MEM_ERROR(cm, td->hash_value_buffer[i],
                    avm_calloc(AVM_BUFFER_SIZE_FOR_BLOCK_HASH,
                               sizeof(*td->hash_value_buffer[i])));
  }
  return td;
}

static void search_lane_free_td(AV2_COMP *cpi, SearchLane *lane) {
  (void)cpi;
  ThreadData *td = lane->td;
  if (td == NULL) return;
  avm_free(td->palette_buffer);
  avm_free(td->tmp_conv_dst);
  avm_free(td->upsample_pred);
  avm_free(td->joint_mvd_pred_buf);
  avm_free(td->coef_info);
  avm_free(td->dqcoeff_buf);
  avm_free(td->opfl_vxy_bufs);
  avm_free(td->opfl_gxy_bufs);
  avm_free(td->opfl_dst_bufs);
  avm_free(td->tip_memo);
  release_compound_type_rd_buffers(&td->comp_rd_buffer);
  avm_free(td->tmp_pred_bufs);
  avm_free(td->cctx_scratch);
  avm_free(td->cctx_recon);
  avm_free(td->omvs_scratch);
  avm_free(td->resi_stat_eobs);
  avm_free(td->resi_stat_bobs);
  avm_free(td->resi_stat_txb_entropy_ctx);
  avm_free(td->nmv_joint_shell_cost);
  avm_free(td->dv_joint_shell_cost);
  avm_free(td->tx_result_cache);
  avm_free(td->mb_rd_record);
  avm_free(td->winner_mode_stats);
  avm_free(td->src_diff_buf);
  avm_free(td->temp_coeff_buf);
  av2_pmc_arena_destroy(td->pmc_arena);
  td->pmc_arena = NULL;
  avm_free(td->hash_value_buffer[0]);
  avm_free(td->counts);
  avm_free(td->mbmi_ext);
  av2_free_shared_coeff_buffer(&td->shared_coeff_buf);
#if CONFIG_ML_PART_SPLIT
  av2_part_prune_tflite_close(&(td->partition_model));
#endif
#if CONFIG_DIP_EXT_PRUNING
  intra_dip_mode_prune_close(&(td->dip_pruning_model));
#endif
  avm_free(td);
  lane->td = NULL;
}

static void search_free_lane(AV2_COMP *cpi, SearchLane *lane) {
  if (lane == NULL) return;
  avm_free(lane->mi_map);
  avm_free(lane->mi_pool);
  avm_free(lane->submi_map);
  avm_free(lane->submi_pool);
  avm_free(lane->mi_grid);
  avm_free(lane->submi_grid);
  avm_free(lane->tx_win);
  avm_free(lane->cctx_win);
  avm_free(lane->tx_local);
  avm_free(lane->cctx_local);
  for (int p = 0; p < MAX_MB_PLANE; ++p) {
    avm_free(lane->above_e[p]);
    avm_free(lane->above_p[p]);
    avm_free(lane->overlay[p]);
    avm_free(lane->eobs[p]);
    avm_free(lane->bobs[p]);
    avm_free(lane->txb_ctx[p]);
  }
  avm_free(lane->color_map[0]);
  avm_free(lane->color_map[1]);
  avm_free(lane->inter_modes_info);
  avm_free(lane->tx_cache);
  av2_pmc_arena_destroy(lane->arena);
  search_lane_free_td(cpi, lane);
}

int av2_search_item_enabled(int item) {
  static int mask = -2;
  int cur = __atomic_load_n(&mask, __ATOMIC_RELAXED);
  if (cur == -2) {
    const char *env = getenv("AV2_SEARCH_ITEMS");
    cur = env != NULL ? atoi(env) : -1;
    __atomic_store_n(&mask, cur, __ATOMIC_RELAXED);
  }
  return cur < 0 ? 1 : ((cur >> item) & 1);
}

int av2_search_pool_num_workers(const AV2_COMP *cpi) {
#if !CONFIG_MULTITHREAD
  (void)cpi;
  return 0;
#else
  const char *env = getenv("AV2_SEARCH_THREADS");
  int n;
  if (env != NULL) {
    n = atoi(env);
    if (n <= 1) return 0;
  } else {
    const int cores = avm_num_cores();
    if (cores <= 2) return 0;
    const int busy = cpi != NULL && cpi->oxcf.max_threads > 1
                         ? cpi->oxcf.max_threads
                         : 0;
    n = cores - 1 - busy;
    if (n < 2) return 0;
    if (n > SEARCH_MAX_LANES - 1) n = SEARCH_MAX_LANES - 1;
    n += 1;
  }
  if (n > MAX_NUM_THREADS) n = MAX_NUM_THREADS;
  if (n > SEARCH_MAX_LANES) n = SEARCH_MAX_LANES;
  return n;
#endif
}

static SearchPool *search_pool_create(AV2_COMP *cpi, int nlanes) {
  SearchPool *pool = (SearchPool *)avm_calloc(1, sizeof(*pool));
  if (pool == NULL) return NULL;
  pool->cpi = cpi;
  pool->num_lanes = nlanes;
  pool->lanes = (SearchLane *)avm_calloc((size_t)nlanes, sizeof(*pool->lanes));
  pool->run = (SearchRun *)avm_calloc(1, sizeof(*pool->run));
  if (pool->lanes == NULL || pool->run == NULL) {
    avm_free(pool->lanes);
    avm_free(pool->run);
    avm_free(pool);
    return NULL;
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_init(&pool->run_mutex, NULL);
#endif
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 0; i < nlanes; ++i) {
    SearchLane *lane = &pool->lanes[i];
    lane->lane_id = i;
    lane->arena = av2_pmc_arena_create();
    if (lane->arena == NULL) goto fail;
    lane->td = search_lane_alloc_td(cpi);
    if (lane->td == NULL) goto fail;
    for (int p = 0; p < MAX_MB_PLANE; ++p) {
      lane->eobs[p] =
          (uint16_t *)avm_calloc(MAX_MIB_SQUARE, sizeof(*lane->eobs[p]));
      lane->bobs[p] =
          (uint16_t *)avm_calloc(MAX_MIB_SQUARE, sizeof(*lane->bobs[p]));
      lane->txb_ctx[p] =
          (uint8_t *)avm_calloc(MAX_MIB_SQUARE, sizeof(*lane->txb_ctx[p]));
      if (lane->eobs[p] == NULL || lane->bobs[p] == NULL ||
          lane->txb_ctx[p] == NULL) {
        goto fail;
      }
    }
    lane->color_map[0] = (uint8_t *)avm_calloc(MAX_SB_SQUARE, 1);
    lane->color_map[1] = (uint8_t *)avm_calloc(MAX_SB_SQUARE, 1);
    if (lane->color_map[0] == NULL || lane->color_map[1] == NULL) goto fail;
    if (!search_lane_ensure_overlay(
            lane, MAX_SB_SIZE + 2 * SEARCH_OVERLAY_PAD,
            MAX_SB_SIZE + 2 * SEARCH_OVERLAY_PAD)) {
      goto fail;
    }
    if (i > 0) {
      winterface->init(&lane->worker);
      lane->worker_ptr = &lane->worker;
      lane->worker.thread_name = "avm search wrk";
      if (!winterface->reset(&lane->worker)) goto fail;
    }
  }
  return pool;
fail:
  for (int i = 0; i < nlanes; ++i) {
    if (pool->lanes[i].worker_ptr != NULL &&
        winterface->request_end != NULL) {
      winterface->request_end(pool->lanes[i].worker_ptr);
      if (winterface->join != NULL)
        winterface->join(pool->lanes[i].worker_ptr);
    }
    search_free_lane(cpi, &pool->lanes[i]);
  }
  avm_free(pool->lanes);
  avm_free(pool->run);
  avm_free(pool);
  return NULL;
}

void av2_search_pool_release(AV2_COMP *cpi) {
  if (cpi == NULL || cpi->search_pool == NULL) return;
  SearchPool *pool = cpi->search_pool;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  if (winterface->request_end != NULL && winterface->join != NULL) {
    for (int i = 1; i < pool->num_lanes; ++i) {
      if (pool->lanes[i].worker_ptr != NULL)
        winterface->request_end(pool->lanes[i].worker_ptr);
    }
    for (int i = 1; i < pool->num_lanes; ++i) {
      if (pool->lanes[i].worker_ptr != NULL)
        winterface->join(pool->lanes[i].worker_ptr);
    }
  } else {
    for (int i = 1; i < pool->num_lanes; ++i) {
      if (pool->lanes[i].worker_ptr != NULL)
        winterface->end(pool->lanes[i].worker_ptr);
    }
  }
  for (int i = 0; i < pool->num_lanes; ++i)
    search_free_lane(cpi, &pool->lanes[i]);
  avm_free(pool->lanes);
  avm_free(pool->run);
#if CONFIG_MULTITHREAD
  pthread_mutex_destroy(&pool->run_mutex);
#endif
  avm_free(pool);
  __atomic_store_n(&cpi->search_pool, NULL, __ATOMIC_RELEASE);
}

#if CONFIG_MULTITHREAD
static pthread_mutex_t g_search_pool_init_mutex = PTHREAD_MUTEX_INITIALIZER;
#endif

static SearchPool *search_pool_get(AV2_COMP *cpi) {
  if (cpi == NULL) return NULL;
  SearchPool *pool = __atomic_load_n(&cpi->search_pool, __ATOMIC_ACQUIRE);
  if (pool == NULL) {
#if CONFIG_MULTITHREAD
    pthread_mutex_lock(&g_search_pool_init_mutex);
#endif
    pool = __atomic_load_n(&cpi->search_pool, __ATOMIC_ACQUIRE);
    if (pool == NULL) {
      const int n = av2_search_pool_num_workers(cpi);
      if (n > 1) {
        pool = search_pool_create(cpi, n);
        if (pool != NULL)
          __atomic_store_n(&cpi->search_pool, pool, __ATOMIC_RELEASE);
      }
    }
#if CONFIG_MULTITHREAD
    pthread_mutex_unlock(&g_search_pool_init_mutex);
#endif
  }
  if (pool == NULL || pool->num_lanes <= 1) return NULL;
  return pool;
}

static void search_lane_execute(SearchLane *lane, SearchRun *run) {
  SearchTaskCtx ctx;
  ctx.cpi = run->pool->cpi;
  ctx.lane = lane;
  ctx.lane_id = lane->lane_id;
  PmcArena *prev = av2_pmc_arena_deactivate();
  SearchLane *prev_lane = g_current_search_lane;
  g_current_search_lane = lane;
  av2_pmc_arena_activate(lane->arena);
  for (int idx = lane->lane_id; idx < run->ntasks; idx += run->lanes) {
    run->fn(&ctx, (char *)run->args + (size_t)idx * run->stride);
  }
  g_current_search_lane = prev_lane;
  av2_pmc_arena_deactivate();
  av2_pmc_arena_activate(prev);
}

#if CONFIG_MULTITHREAD
static int search_worker_hook(void *arg1, void *arg2) {
  SearchLane *lane = (SearchLane *)arg1;
  SearchPool *pool = (SearchPool *)arg2;
  if (pool == NULL || pool->run == NULL) return 0;
  search_lane_execute(lane, pool->run);
  return 1;
}
#endif

int av2_search_run(AV2_COMP *cpi, int ntasks, SearchTaskFn fn, void *args,
                   size_t stride) {
#if !CONFIG_MULTITHREAD
  (void)cpi;
  (void)ntasks;
  (void)fn;
  (void)args;
  (void)stride;
  return 0;
#else
  if (ntasks <= 1 || cpi == NULL) return 0;
  SearchPool *pool = search_pool_get(cpi);
  if (pool == NULL || pool->num_lanes <= 1) return 0;
  int expected = 0;
  if (!__atomic_compare_exchange_n(&pool->busy, &expected, 1, 0,
                                   __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
    return 0;
  }
  int lanes = pool->num_lanes < ntasks ? pool->num_lanes : ntasks;
  for (int i = 0; i < lanes; ++i) av2_pmc_arena_reset(pool->lanes[i].arena);
  SearchRun run;
  run.pool = pool;
  run.fn = fn;
  run.args = args;
  run.stride = stride;
  run.ntasks = ntasks;
  run.lanes = lanes;
  pool->run = &run;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 1; i < lanes; ++i) {
    AVxWorker *const worker = &pool->lanes[i].worker;
    worker->hook = search_worker_hook;
    worker->data1 = &pool->lanes[i];
    worker->data2 = pool;
    worker->had_error = 0;
    pool->lanes[i].error_info = (struct avm_internal_error_info){ 0 };
    winterface->launch(worker);
  }
  search_lane_execute(&pool->lanes[0], &run);
  for (int i = 1; i < lanes; ++i) {
    (void)winterface->sync(&pool->lanes[i].worker);
    pool->lanes[i].worker.had_error = 0;
  }
  pool->run = NULL;
  __atomic_store_n(&pool->busy, 0, __ATOMIC_RELEASE);
  return lanes;
#endif
}

static void search_copy_overlay_plane(const AV2_COMP *cpi, SearchLane *lane,
                                      const MACROBLOCKD *pxd, int plane,
                                      int w, int h, uint16_t **origin,
                                      int *stride_out) {
  const int pad = SEARCH_OVERLAY_PAD;
  const int stride = (w + 2 * pad + 31) & ~31;
  const int rows = h + 2 * pad;
  uint16_t *const dst = lane->overlay[plane];
  const YV12_BUFFER_CONFIG *fb = &cpi->common.cur_frame->buf;
  const int is_uv = plane > 0;
  const int fstride = fb->strides[is_uv];
  const int fw = fb->widths[is_uv];
  const int fh = fb->heights[is_uv];
  const uint16_t *const fbase = fb->buffers[plane];
  const uint16_t *pbuf = pxd->plane[plane].dst.buf;
  int px = 0, py = 0;
  int have_frame = 0;
  if (fbase != NULL && pbuf != NULL && fstride > 0) {
    const ptrdiff_t off = pbuf - fbase;
    if (off >= 0 && (size_t)off / (size_t)fstride < (size_t)fh) {
      py = (int)(off / fstride);
      px = (int)(off % fstride);
      have_frame = 1;
    }
  }
  if (have_frame) {
    for (int y = -pad; y < h + pad; ++y) {
      uint16_t *const drow = dst + (size_t)(y + pad) * stride;
      int sy = py + y;
      if (sy < 0) sy = 0;
      if (sy >= fh) sy = fh - 1;
      const uint16_t *const srow = fbase + (size_t)sy * fstride;
      for (int x = -pad; x < w + pad; ++x) {
        int sx = px + x;
        if (sx < 0) sx = 0;
        if (sx >= fw) sx = fw - 1;
        drow[x + pad] = srow[sx];
      }
    }
  } else if (pbuf != NULL) {
    const int pstride = pxd->plane[plane].dst.stride;
    for (int y = -pad; y < h + pad; ++y) {
      int sy = y;
      if (sy < 0) sy = 0;
      if (sy >= h) sy = h - 1;
      for (int x = -pad; x < w + pad; ++x) {
        int sx = x;
        if (sx < 0) sx = 0;
        if (sx >= w) sx = w - 1;
        dst[(size_t)(y + pad) * stride + x + pad] =
            pbuf[(size_t)sy * pstride + sx];
      }
    }
  } else {
    memset(dst, 0, (size_t)stride * (size_t)rows * sizeof(*dst));
  }
  *origin = dst + (size_t)pad * stride + pad;
  *stride_out = stride;
}

static void search_map_neighbor(SearchLane *lane, MB_MODE_INFO **p) {
  if (*p != NULL) *p = (MB_MODE_INFO *)search_find_local_mi(lane, *p);
}

#if CONFIG_MULTITHREAD
static int search_async_worker_hook(void *arg1, void *arg2) {
  SearchLane *lane = (SearchLane *)arg1;
  SearchPool *pool = (SearchPool *)arg2;
  SearchTaskCtx ctx;
  ctx.cpi = pool->cpi;
  ctx.lane = lane;
  ctx.lane_id = lane->lane_id;
  PmcArena *prev = av2_pmc_arena_deactivate();
  av2_pmc_arena_activate(lane->arena);
  pool->async_fn(&ctx, pool->async_arg);
  av2_pmc_arena_deactivate();
  av2_pmc_arena_activate(prev);
  return 1;
}
#endif

int av2_search_start(AV2_COMP *cpi, SearchTaskFn init_fn, SearchTaskFn fn,
                     void *arg) {
#if !CONFIG_MULTITHREAD
  (void)cpi;
  (void)init_fn;
  (void)fn;
  (void)arg;
  return 0;
#else
  if (cpi == NULL || fn == NULL) return 0;
  SearchPool *pool = search_pool_get(cpi);
  if (pool == NULL || pool->num_lanes <= 1) return 0;
  int expected = 0;
  if (!__atomic_compare_exchange_n(&pool->busy, &expected, 1, 0,
                                   __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
    return 0;
  }
  const int lane_idx = 1;
  SearchLane *const lane = &pool->lanes[lane_idx];
  av2_pmc_arena_reset(lane->arena);
  lane->error_info = (struct avm_internal_error_info){ 0 };
  if (init_fn != NULL) {
    SearchTaskCtx ictx;
    ictx.cpi = cpi;
    ictx.lane = lane;
    ictx.lane_id = lane_idx;
    PmcArena *prev = av2_pmc_arena_deactivate();
    av2_pmc_arena_activate(lane->arena);
    init_fn(&ictx, arg);
    av2_pmc_arena_deactivate();
    av2_pmc_arena_activate(prev);
  }
  pool->async_fn = fn;
  pool->async_arg = arg;
  pool->async_lane = lane_idx;
  AVxWorker *const worker = &lane->worker;
  worker->hook = search_async_worker_hook;
  worker->data1 = lane;
  worker->data2 = pool;
  worker->had_error = 0;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  winterface->launch(worker);
  return 1;
#endif
}

int av2_search_wait(AV2_COMP *cpi) {
#if !CONFIG_MULTITHREAD
  (void)cpi;
  return 0;
#else
  if (cpi == NULL) return 0;
  SearchPool *pool = __atomic_load_n(&cpi->search_pool, __ATOMIC_ACQUIRE);
  if (pool == NULL) return 0;
  if (__atomic_load_n(&pool->busy, __ATOMIC_ACQUIRE) == 0) return 0;
  const int lane_idx = pool->async_lane;
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  const int ok = winterface->sync(&pool->lanes[lane_idx].worker);
  pool->lanes[lane_idx].worker.had_error = 0;
  pool->async_fn = NULL;
  pool->async_arg = NULL;
  __atomic_store_n(&pool->busy, 0, __ATOMIC_RELEASE);
  return ok;
#endif
}

int av2_search_branch_init(SearchBranch *b, SearchLane *lane,
                           const AV2_COMP *cpi, ThreadData *parent_td,
                           MACROBLOCK *parent_x, BLOCK_SIZE bsize) {
  if (b == NULL || lane == NULL || cpi == NULL || parent_td == NULL ||
      parent_x == NULL) {
    return 0;
  }
  memset(b, 0, sizeof(*b));
  b->lane = lane;
  b->cpi = (AV2_COMP *)cpi;
  b->td = lane->td;
  MACROBLOCK *const x = &b->td->mb;
  MACROBLOCKD *const pxd = &parent_x->e_mbd;
  const AV2_COMMON *const cm = &cpi->common;
  const int num_planes = av2_num_planes(cm);
  b->num_planes = num_planes;
  b->mi_row = pxd->mi_row;
  b->mi_col = pxd->mi_col;
  if (bsize < BLOCK_SIZES_ALL) {
    b->bw_mi = mi_size_wide[bsize];
    b->bh_mi = mi_size_high[bsize];
  } else {
    b->bw_mi = pxd->width;
    b->bh_mi = pxd->height;
  }
  if (b->bw_mi <= 0) b->bw_mi = pxd->width;
  if (b->bh_mi <= 0) b->bh_mi = pxd->height;
  if (b->bw_mi <= 0) b->bw_mi = 1;
  if (b->bh_mi <= 0) b->bh_mi = 1;

  *x = *parent_x;
  b->x = x;
  b->xd = &x->e_mbd;

  /* Copy thread-local mutable counters/state. */
  if (lane->td->counts != NULL && parent_td->counts != NULL)
    *lane->td->counts = *parent_td->counts;
  lane->td->rd_counts = parent_td->rd_counts;
  lane->td->intrabc_used = parent_td->intrabc_used;
  lane->td->deltaq_used = parent_td->deltaq_used;

  /* Rebind private scratch pointers to the lane's own allocations. */
  av2_bind_plane_scratch_bufs(b->td);
  const int diff_elems = AVMMIN(MAX_SB_SQUARE, b->bw_mi * b->bh_mi * 16);
  for (int p = 0; p < MAX_MB_PLANE; ++p) {
    if (parent_x->plane[p].src_diff != NULL && diff_elems > 0)
      memcpy(x->plane[p].src_diff, parent_x->plane[p].src_diff,
             (size_t)diff_elems * sizeof(*x->plane[p].src_diff));
    if (parent_x->plane[p].temp_coeff != NULL)
      memcpy(x->plane[p].temp_coeff, parent_x->plane[p].temp_coeff,
             (size_t)MAX_TX_SQUARE * sizeof(*x->plane[p].temp_coeff));
    x->plane[p].coeff = b->td->shared_coeff_buf.coeff_buf[p];
    x->plane[p].qcoeff = b->td->shared_coeff_buf.qcoeff_buf[p];
    x->plane[p].dqcoeff = b->td->shared_coeff_buf.dqcoeff_buf[p];
    int num_blk = 1;
    if (p < num_planes) {
      int pw = pxd->plane[p].width;
      int ph = pxd->plane[p].height;
      if (pw <= 0 || ph <= 0) {
        pw = block_size_wide[bsize < BLOCK_SIZES_ALL ? bsize : BLOCK_64X64] >>
             pxd->plane[p].subsampling_x;
        ph = block_size_high[bsize < BLOCK_SIZES_ALL ? bsize : BLOCK_64X64] >>
             pxd->plane[p].subsampling_y;
      }
      const int npix = AVMMIN(MAX_SB_SQUARE, pw * ph);
      if (npix > 0) {
        memset(x->plane[p].coeff, 0,
               (size_t)npix * sizeof(*x->plane[p].coeff));
        memset(x->plane[p].qcoeff, 0,
               (size_t)npix * sizeof(*x->plane[p].qcoeff));
        memset(x->plane[p].dqcoeff, 0,
               (size_t)npix * sizeof(*x->plane[p].dqcoeff));
      }
      num_blk = npix / 16;
      if (num_blk < 1) num_blk = 1;
      if (num_blk > MAX_MIB_SQUARE) num_blk = MAX_MIB_SQUARE;
      memset(lane->eobs[p], 0, (size_t)num_blk * sizeof(*lane->eobs[p]));
      memset(lane->bobs[p], 0, (size_t)num_blk * sizeof(*lane->bobs[p]));
      memset(lane->txb_ctx[p], 0,
             (size_t)num_blk * sizeof(*lane->txb_ctx[p]));
      x->plane[p].eobs = lane->eobs[p];
      x->plane[p].bobs = lane->bobs[p];
      x->plane[p].txb_entropy_ctx = lane->txb_ctx[p];
    } else {
      x->plane[p].eobs = lane->eobs[p];
      x->plane[p].bobs = lane->bobs[p];
      x->plane[p].txb_entropy_ctx = lane->txb_ctx[p];
    }
  }

  x->mbmi_ext = b->td->mbmi_ext;
  if (parent_x->mbmi_ext != NULL) *x->mbmi_ext = *parent_x->mbmi_ext;
  if (parent_x->mbmi_ext_frame != NULL) {
    lane->mbmi_ext_frame = *parent_x->mbmi_ext_frame;
    x->mbmi_ext_frame = &lane->mbmi_ext_frame;
  } else {
    memset(&lane->mbmi_ext_frame, 0, sizeof(lane->mbmi_ext_frame));
    x->mbmi_ext_frame = &lane->mbmi_ext_frame;
  }
  x->palette_buffer = b->td->palette_buffer;
  if (parent_x->palette_buffer != NULL)
    *x->palette_buffer = *parent_x->palette_buffer;
  x->comp_rd_buffer = b->td->comp_rd_buffer;
  const int num_pix = AVMMIN(MAX_SB_SQUARE, b->bw_mi * b->bh_mi * 16);
  if (num_pix > 0 && parent_x->comp_rd_buffer.pred0 != NULL) {
    memcpy(x->comp_rd_buffer.pred0, parent_x->comp_rd_buffer.pred0,
           (size_t)num_pix * sizeof(*x->comp_rd_buffer.pred0));
    memcpy(x->comp_rd_buffer.pred1, parent_x->comp_rd_buffer.pred1,
           (size_t)num_pix * sizeof(*x->comp_rd_buffer.pred1));
    memcpy(x->comp_rd_buffer.residual1, parent_x->comp_rd_buffer.residual1,
           (size_t)num_pix * sizeof(*x->comp_rd_buffer.residual1));
    memcpy(x->comp_rd_buffer.diff10, parent_x->comp_rd_buffer.diff10,
           (size_t)num_pix * sizeof(*x->comp_rd_buffer.diff10));
    memcpy(x->comp_rd_buffer.tmp_best_mask_buf,
           parent_x->comp_rd_buffer.tmp_best_mask_buf,
           (size_t)num_pix * sizeof(*x->comp_rd_buffer.tmp_best_mask_buf));
  }
  x->tmp_conv_dst = b->td->tmp_conv_dst;
  x->opfl_vxy_bufs = b->td->opfl_vxy_bufs;
  x->opfl_gxy_bufs = b->td->opfl_gxy_bufs;
  x->opfl_dst_bufs = b->td->opfl_dst_bufs;
  x->tmp_pred_bufs = b->td->tmp_pred_bufs;
  x->upsample_pred = b->td->upsample_pred;
  x->coef_info = b->td->coef_info;
  x->dqcoeff_buf = b->td->dqcoeff_buf;
  x->cctx_scratch = b->td->cctx_scratch;
  x->cctx_recon = b->td->cctx_recon;
  x->omvs_scratch = b->td->omvs_scratch;
  x->resi_stat_eobs = b->td->resi_stat_eobs;
  x->resi_stat_bobs = b->td->resi_stat_bobs;
  x->resi_stat_txb_entropy_ctx = b->td->resi_stat_txb_entropy_ctx;
  x->joint_mvd_pred.buf = b->td->joint_mvd_pred_buf;
  x->joint_mvd_pred.num_filled = 0;
  x->winner_mode_stats = b->td->winner_mode_stats;
  if (parent_x->winner_mode_stats != NULL) {
    memcpy(x->winner_mode_stats, parent_x->winner_mode_stats,
           (size_t)MAX_WINNER_MODE_COUNT * sizeof(*x->winner_mode_stats));
  }
  x->txfm_search_info.mb_rd_record = b->td->mb_rd_record;
  if (parent_x->txfm_search_info.mb_rd_record != NULL) {
    *b->td->mb_rd_record = *parent_x->txfm_search_info.mb_rd_record;
  } else {
    memset(b->td->mb_rd_record, 0, sizeof(*b->td->mb_rd_record));
  }
  if (parent_x->txfm_search_info.tx_result_cache != NULL) {
    if (lane->tx_cache == NULL) {
      lane->tx_cache = (TxCache *)avm_calloc(1, sizeof(*lane->tx_cache));
      if (lane->tx_cache == NULL) return 0;
    }
    av2_tx_cache_new_scope(lane->tx_cache);
    x->txfm_search_info.tx_result_cache = lane->tx_cache;
  } else {
    x->txfm_search_info.tx_result_cache = NULL;
  }
  if (x->intrabc_hash_info.hash_value_buffer[0] != NULL) {
    for (int i = 0; i < 2; ++i) {
      uint32_t *dst = b->td->hash_value_buffer[i];
      const uint32_t *src = parent_x->intrabc_hash_info.hash_value_buffer[i];
      if (src != NULL && dst != NULL)
        memcpy(dst, src, AVM_BUFFER_SIZE_FOR_BLOCK_HASH * sizeof(*dst));
      x->intrabc_hash_info.hash_value_buffer[i] = dst;
    }
  }
  if (parent_x->inter_modes_info != NULL) {
    if (lane->inter_modes_info == NULL) {
      lane->inter_modes_info =
          (InterModesInfo *)avm_malloc(sizeof(*lane->inter_modes_info));
      if (lane->inter_modes_info == NULL) return 0;
    }
    InterModesInfo *const dst = lane->inter_modes_info;
    InterModesInfo *const src = parent_x->inter_modes_info;
    dst->num = src->num;
    const int n = AVMMIN(src->num, MAX_INTER_MODES);
    if (n > 0) {
      memcpy(dst->mbmi_arr, src->mbmi_arr, (size_t)n * sizeof(dst->mbmi_arr[0]));
      memcpy(dst->mode_rate_arr, src->mode_rate_arr,
             (size_t)n * sizeof(dst->mode_rate_arr[0]));
      memcpy(dst->sse_arr, src->sse_arr, (size_t)n * sizeof(dst->sse_arr[0]));
      memcpy(dst->est_rd_arr, src->est_rd_arr,
             (size_t)n * sizeof(dst->est_rd_arr[0]));
      memcpy(dst->rd_idx_pair_arr, src->rd_idx_pair_arr,
             (size_t)n * sizeof(dst->rd_idx_pair_arr[0]));
    }
    x->inter_modes_info = dst;
  } else {
    x->inter_modes_info = NULL;
  }
  x->ms_memo = NULL;
  x->tip_unit_hooks = NULL;

  /* Rebind MACROBLOCKD-owned scratch buffers and pointers. */
  MACROBLOCKD *const xd = b->xd;
  xd->tmp_conv_dst = x->tmp_conv_dst;
  xd->tmp_upsample_pred = x->upsample_pred;
  xd->opfl_vxy_bufs = x->opfl_vxy_bufs;
  xd->opfl_gxy_bufs = x->opfl_gxy_bufs;
  xd->opfl_dst_bufs = x->opfl_dst_bufs;
  xd->error_info = &lane->error_info;
  lane->error_info = (struct avm_internal_error_info){ 0 };
  if (pxd->sbi != NULL) {
    lane->sbi_copy = *pxd->sbi;
    xd->sbi = &lane->sbi_copy;
  }
  xd->tile_ctx = pxd->tile_ctx;

  /* Local MI grid window with mapped local copies of referenced MB_MODE_INFO. */
  const int stride = cm->mi_params.mi_stride;
  if (!search_lane_ensure_grid(lane, stride)) return 0;
  if (!search_lane_ensure_above(
          lane, ((cm->mi_params.mi_cols + MAX_MIB_SIZE - 1) / MAX_MIB_SIZE) *
                    MAX_MIB_SIZE)) {
    return 0;
  }
  lane->mi_map_count = 0;
  lane->submi_map_count = 0;
  lane->mi_pool_count = 0;
  lane->submi_pool_count = 0;
  const int grid_rows = b->bh_mi + 2;
  if (grid_rows > SEARCH_GRID_MAX_ROWS) return 0;
  memset(lane->mi_grid, 0,
         (size_t)SEARCH_GRID_MAX_ROWS * (size_t)stride *
             sizeof(*lane->mi_grid));
  memset(lane->submi_grid, 0,
         (size_t)SEARCH_GRID_MAX_ROWS * (size_t)stride *
             sizeof(*lane->submi_grid));
  const int rel_c_min = AVMMAX(-MAX_MIB_SIZE, -b->mi_col);
  const int rel_c_max = AVMMIN(stride - 1 - b->mi_col, b->bw_mi + MAX_MIB_SIZE);
  const int mi_rows = cm->mi_params.mi_rows;
  const int mi_cols = cm->mi_params.mi_cols;
  for (int r = -1; r <= b->bh_mi; ++r) {
    const int abs_row = b->mi_row + r;
    if (abs_row < 0 || abs_row >= mi_rows) continue;
    for (int rel_c = rel_c_min; rel_c <= rel_c_max; ++rel_c) {
      const int abs_col = b->mi_col + rel_c;
      if (abs_col < 0 || abs_col >= mi_cols || abs_col >= stride) continue;
      const MB_MODE_INFO *src = pxd->mi[r * stride + rel_c];
      MB_MODE_INFO *const dst = (MB_MODE_INFO *)search_lookup_or_clone_mi(lane, src);
      if (src != NULL && dst == NULL) return 0;
      lane->mi_grid[(size_t)(1 + r) * stride + abs_col] = dst;
      const SUBMB_INFO *ssrc = pxd->submi != NULL ? pxd->submi[r * stride + rel_c] : NULL;
      SUBMB_INFO *const sdst = (SUBMB_INFO *)search_lookup_or_clone_submi(lane, ssrc);
      if (ssrc != NULL && sdst == NULL) return 0;
      lane->submi_grid[(size_t)(1 + r) * stride + abs_col] = sdst;
    }
  }
  xd->mi_stride = stride;
  xd->mi = lane->mi_grid + stride + b->mi_col;
  xd->submi = lane->submi_grid + stride + b->mi_col;
  b->parent_mbmi = pxd->mi[0];
  if (xd->mi[0] == NULL && b->parent_mbmi != NULL) {
    xd->mi[0] = (MB_MODE_INFO *)search_lookup_or_clone_mi(lane, b->parent_mbmi);
  }
  b->mbmi = xd->mi[0];
  if (b->mbmi == NULL) return 0;
  search_map_neighbor(lane, &xd->above_mbmi);
  search_map_neighbor(lane, &xd->left_mbmi);
  search_map_neighbor(lane, &xd->above_right_mbmi);
  search_map_neighbor(lane, &xd->bottom_left_mbmi);
  search_map_neighbor(lane, &xd->chroma_above_mbmi);
  search_map_neighbor(lane, &xd->chroma_left_mbmi);
  for (int i = 0; i < MAX_NUM_NEIGHBORS; ++i) {
    search_map_neighbor(lane, &xd->neighbors[i]);
    search_map_neighbor(lane, &xd->neighbors_line_buffer[i]);
  }

  /* Private entropy/partition above-context rows. */
  const int above_len = lane->above_len;
  const int copy_above = AVMMIN(above_len, cm->above_contexts.num_mi_cols > 0
                                             ? cm->above_contexts.num_mi_cols
                                             : above_len);
  for (int p = 0; p < num_planes; ++p) {
    memset(lane->above_e[p], 0, (size_t)above_len);
    memset(lane->above_p[p], 0, (size_t)above_len);
    if (pxd->above_entropy_context[p] != NULL && copy_above > 0)
      memcpy(lane->above_e[p], pxd->above_entropy_context[p],
             (size_t)copy_above);
    if (pxd->above_partition_context[p] != NULL && copy_above > 0)
      memcpy(lane->above_p[p], pxd->above_partition_context[p],
             (size_t)copy_above);
    const int aoff = (pxd->plane[p].above_entropy_context != NULL &&
                      pxd->above_entropy_context[p] != NULL)
                         ? (int)(pxd->plane[p].above_entropy_context -
                                 pxd->above_entropy_context[p])
                         : 0;
    const int loff = (pxd->plane[p].left_entropy_context != NULL)
                         ? (int)(pxd->plane[p].left_entropy_context -
                                 pxd->left_entropy_context[p])
                         : 0;
    int paoff = 0;
    if (pxd->plane[p].above_entropy_context != NULL &&
        pxd->above_entropy_context[p] != NULL) {
      const int idx = aoff;
      paoff = idx;
    }
    (void)loff;
    xd->above_entropy_context[p] = lane->above_e[p];
    xd->above_partition_context[p] = lane->above_p[p];
    xd->plane[p].above_entropy_context =
        lane->above_e[p] + (paoff >= 0 && paoff < above_len ? paoff : 0);
    const int loff_new =
        (pxd->plane[p].left_entropy_context != NULL)
            ? (int)(pxd->plane[p].left_entropy_context -
                    pxd->left_entropy_context[p])
            : 0;
    xd->plane[p].left_entropy_context =
        xd->left_entropy_context[p] +
        (loff_new >= 0 && loff_new < MAX_MIB_SIZE ? loff_new : 0);
    const int ploff = (pxd->plane[p].above_entropy_context != NULL &&
                       pxd->above_entropy_context[p] != NULL)
                          ? 0
                          : 0;
    (void)ploff;
    if (p < 2) {
      xd->plane[p].color_index_map = lane->color_map[p];
      if (pxd->plane[p].color_index_map != NULL) {
        memcpy(lane->color_map[p], pxd->plane[p].color_index_map,
               (size_t)AVMMIN(MAX_SB_SQUARE, num_pix));
      } else {
        memset(lane->color_map[p], 0,
               (size_t)AVMMIN(MAX_SB_SQUARE, num_pix));
      }
    }
  }
  /* Partition contexts need matching rebind; pointers are in xd->plane only
     via above_partition_context used directly by code as xd->above_...;
     left properties live in xd. */

  /* Local tx/cctx maps. */
  const int mi_win_elems = SEARCH_GRID_MAX_ROWS * stride;
  if (pxd->tx_type_map != NULL) {
    const int tstride = pxd->tx_type_map_stride;
    if (tstride == stride) {
      memset(lane->tx_win, 0,
             (size_t)mi_win_elems * sizeof(*lane->tx_win));
      for (int r = -1; r <= b->bh_mi; ++r) {
        const int abs_row = b->mi_row + r;
        if (abs_row < 0 || abs_row >= mi_rows) continue;
        for (int rel_c = rel_c_min; rel_c <= rel_c_max; ++rel_c) {
          const int abs_col = b->mi_col + rel_c;
          if (abs_col < 0 || abs_col >= mi_cols || abs_col >= stride) continue;
          lane->tx_win[(size_t)(1 + r) * stride + abs_col] =
              pxd->tx_type_map[r * tstride + rel_c];
        }
      }
      xd->tx_type_map = lane->tx_win + stride + b->mi_col;
      xd->tx_type_map_stride = stride;
    } else {
      memset(lane->tx_local, 0,
             sizeof(*lane->tx_local) * (size_t)MAX_MIB_SQUARE);
      xd->tx_type_map = lane->tx_local;
      xd->tx_type_map_stride = tstride;
    }
  } else {
    xd->tx_type_map = lane->tx_local;
    xd->tx_type_map_stride = pxd->tx_type_map_stride;
  }
  if (pxd->cctx_type_map != NULL && pxd->tree_type != LUMA_PART) {
    const int tstride = pxd->cctx_type_map_stride;
    if (tstride == stride) {
      memset(lane->cctx_win, 0,
             (size_t)mi_win_elems * sizeof(*lane->cctx_win));
      for (int r = -1; r <= b->bh_mi; ++r) {
        const int abs_row = b->mi_row + r;
        if (abs_row < 0 || abs_row >= mi_rows) continue;
        for (int rel_c = rel_c_min; rel_c <= rel_c_max; ++rel_c) {
          const int abs_col = b->mi_col + rel_c;
          if (abs_col < 0 || abs_col >= mi_cols || abs_col >= stride) continue;
          lane->cctx_win[(size_t)(1 + r) * stride + abs_col] =
              pxd->cctx_type_map[r * tstride + rel_c];
        }
      }
      xd->cctx_type_map = lane->cctx_win + stride + b->mi_col;
      xd->cctx_type_map_stride = stride;
    } else {
      memset(lane->cctx_local, 0,
             sizeof(*lane->cctx_local) * (size_t)MAX_MIB_SQUARE);
      xd->cctx_type_map = lane->cctx_local;
      xd->cctx_type_map_stride = tstride;
    }
  } else {
    memset(lane->cctx_local, 0, (size_t)MAX_MIB_SQUARE * sizeof(*lane->cctx_local));
    if (stride <= lane->grid_stride) {
      memset(lane->cctx_win, 0,
             (size_t)mi_win_elems * sizeof(*lane->cctx_win));
    }
    xd->cctx_type_map = lane->cctx_local;
    xd->cctx_type_map_stride =
        pxd->cctx_type_map_stride > 0 ? pxd->cctx_type_map_stride
                                      : pxd->tx_type_map_stride;
  }

  /* Reconstruction overlay for each plane. */
  for (int p = 0; p < num_planes; ++p) {
    int w = pxd->plane[p].width;
    int h = pxd->plane[p].height;
    if (w <= 0 || h <= 0) {
      const BLOCK_SIZE bb = bsize < BLOCK_SIZES_ALL ? bsize : BLOCK_64X64;
      w = block_size_wide[bb] >> pxd->plane[p].subsampling_x;
      h = block_size_high[bb] >> pxd->plane[p].subsampling_y;
    }
    if (w < 1) w = 1;
    if (h < 1) h = 1;
    if (w > MAX_SB_SIZE) w = MAX_SB_SIZE;
    if (h > MAX_SB_SIZE) h = MAX_SB_SIZE;
    const int pad = SEARCH_OVERLAY_PAD;
    const int stride_p = (w + 2 * pad + 31) & ~31;
    if (!search_lane_ensure_overlay(lane, stride_p, h + 2 * pad)) return 0;
    b->plane_w[p] = w;
    b->plane_h[p] = h;
    b->parent_stride[p] = pxd->plane[p].dst.stride;
    b->parent_dst[p] = pxd->plane[p].dst.buf;
    search_copy_overlay_plane(cpi, lane, pxd, p, w, h,
                              &b->overlay_origin[p], &b->overlay_stride[p]);
    xd->plane[p].dst.buf = b->overlay_origin[p];
    xd->plane[p].dst.buf0 = lane->overlay[p];
    xd->plane[p].dst.stride = b->overlay_stride[p];
  }

  /* Make the whole-clone state private. */
  x->search_branch = 1;
  b->initialized = 1;
  return 1;
}

void av2_search_branch_commit_overlay(const SearchBranch *b,
                                      MACROBLOCK *dst_x) {
  if (b == NULL || !b->initialized) return;
  MACROBLOCKD *const xd = &dst_x->e_mbd;
  for (int p = 0; p < b->num_planes; ++p) {
    const int w = b->plane_w[p];
    const int h = b->plane_h[p];
    const uint16_t *const src = b->overlay_origin[p];
    const int sstride = b->overlay_stride[p];
    /* The caller's dst pointer may have moved if offsets were reset; use the
       saved parent pointer captured at branch entry. */
    uint16_t *const dst = b->parent_dst[p];
    if (dst == NULL || src == NULL) continue;
    const int dstride = b->parent_stride[p];
    (void)xd;
    for (int y = 0; y < h; ++y) {
      memcpy(dst + (size_t)y * dstride, src + (size_t)y * sstride,
             (size_t)w * sizeof(*dst));
    }
  }
}

void av2_search_branch_commit_mbmi(const SearchBranch *b, MACROBLOCK *dst_x) {
  (void)dst_x;
  if (b == NULL || !b->initialized || b->parent_mbmi == NULL || b->mbmi == NULL)
    return;
  *b->parent_mbmi = *b->mbmi;
}

void av2_search_branch_commit_ctx(const SearchBranch *b, PICK_MODE_CONTEXT *dst,
                                  int num_planes) {
  if (b == NULL || !b->initialized || b->ctx == NULL || dst == NULL) return;
  av2_copy_tree_context(dst, b->ctx, num_planes);
}

int av2_search_branch_clone_ctx(SearchBranch *b, const PICK_MODE_CONTEXT *src,
                                int num_planes) {
  if (b == NULL || !b->initialized) return 0;
  b->ctx = av2_clone_pmc(src, num_planes, &b->td->shared_coeff_buf);
  return b->ctx != NULL;
}
