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

#ifndef AVM_AV2_COMMON_THREAD_COMMON_H_
#define AVM_AV2_COMMON_THREAD_COMMON_H_

#include "config/avm_config.h"

#include "av2/common/av2_loopfilter.h"
#include "av2/common/cdef.h"
#include "avm_util/avm_thread.h"
#include "av2/common/tip.h"

#ifdef __cplusplus
extern "C" {
#endif

struct AV2Common;

typedef struct AV2LfMTInfo {
  int mi_row;
  int plane;
  int dir;
} AV2LfMTInfo;

// Encoder horizontal deblock work descriptor. A row is split into independent
// column spans of `sync_range` superblocks; each span becomes runnable once
// both vertical producers reach its start checkpoint.
typedef struct AV2LfHorizJob {
  int mi_row;
  int plane;
  int mi_col_start;
  int mi_col_end;
  int ready_threshold;
} AV2LfHorizJob;

// Encoder-private per-producer progress publication state. Each producer row
// owns one cache-line-isolated progress word and the number of consumers that
// are currently registered waiting on it.
typedef struct AV2LfEncRowSync {
  int progress;
  int waiter_count;
  char padding[128 - 2 * sizeof(int)];
} AV2LfEncRowSync;

// Loopfilter row synchronization
typedef struct AV2LfSyncData {
#if CONFIG_MULTITHREAD
  pthread_mutex_t *mutex_[MAX_MB_PLANE];
  pthread_cond_t *cond_[MAX_MB_PLANE];
#endif
  // Allocate memory to store the loop-filtered superblock index in each row.
  int *cur_sb_col[MAX_MB_PLANE];
  // Encoder-private atomic progress and waiter registration per producer row.
  AV2LfEncRowSync *enc_sync[MAX_MB_PLANE];
  // The optimal sync_range for different resolution and platform should be
  // determined by testing. Currently, it is chosen to be a power-of-2 number.
  int sync_range;
  int rows;

  // Row-based parallel loopfilter data
  LFWorkerData *lfdata;
  int num_workers;

#if CONFIG_MULTITHREAD
  pthread_mutex_t *job_mutex;
#endif
  AV2LfMTInfo *job_queue;
  int jobs_enqueued;
  int jobs_vertical;
  int jobs_dequeued;

  // Encoder horizontal span work: immutable descriptors plus an atomic ready
  // queue and a condvar used only when horizontal spans remain but no lane can
  // claim one yet.
  AV2LfHorizJob *horiz_jobs;
  int num_horiz_jobs;
  int max_horiz_jobs;
  int *horiz_row_base;   // [plane * rows + row] -> first descriptor index or -1
  int *horiz_row_count;  // [plane * rows + row] -> span count
  int *horiz_row_next;   // atomic next span index for each row
  int *horiz_vert_active;  // active vertical rows per plane
  int *horiz_queue;      // queue of descriptor indices
  int horiz_head;
  int horiz_tail;
  int jobs_remaining;
#if CONFIG_MULTITHREAD
  pthread_mutex_t *horiz_mutex;
  pthread_cond_t *horiz_cond;
#endif
} AV2LfSync;

// ccso data for job
typedef struct AV2CCSOMTInfo {
  int row;        // row number within a frame
  int plane;      // plane info
  int blk_proc;   // number of enabled process blocks in this run
  int col_start;  // inclusive plane column start (multiple of proc block)
  int col_end;    // exclusive plane column end
} AV2CCSOMTInfo;

// Row-based parallel ccso data
typedef struct CCSOWorkerData {
  AV2_COMMON *cm;
  MACROBLOCKD *xd;
  uint16_t *src_y;
} CCSOWorkerData;

// ccso row synchronization
typedef struct AV2CcsoSync {
  int rows;
  int num_workers;
#if CONFIG_MULTITHREAD
  pthread_mutex_t *job_mutex;
#endif
  // Row-based parallel ccso data
  CCSOWorkerData *ccsoworkerdata;
  // Job info
  AV2CCSOMTInfo *job_queue;
  int job_queue_capacity;
  int jobs_enqueued;
  int jobs_dequeued;
} AV2CcsoSync;

// TIP data for job
typedef struct AV2TIPMTInfo {
  int row;  // row number within a frame
} AV2TIPMTInfo;

// Row-based parallel TIP data
typedef struct TIPWorkerData {
  DECLARE_ALIGNED(32, MACROBLOCKD, xd);
  AV2_COMMON *cm;
  CONV_BUF_TYPE *tmp_conv_dst;
  uint16_t *mc_buf[2];
  CalcSubpelParamsFunc calc_subpel_params_func;
  int copy_refined_mvs;
} TIPWorkerData;

// TIP row synchronization
typedef struct AV2TipSync {
  int unit_blk_size;
  int num_workers;
#if CONFIG_MULTITHREAD
  pthread_mutex_t *job_mutex;
#endif
  // Job info
  AV2TIPMTInfo *job_queue;
  int job_queue_size;  // Number of jobs job_queue has room for.
  int jobs_enqueued;
  int jobs_dequeued;
} AV2TipSync;

typedef struct AV2LrMTInfo {
  RestorationTileLimits limits;
  RestorationTileLimits remaining_stripes;
  AV2PixelRect tile_rect;
  int tile_row;
  int tile_col;
  int lr_unit_row;
  int plane;
  int proc_height;
  int start_height;
  int none_type_count;
  // Weighted work estimate and enqueue order for encoder job sorting.
  int work_estimate;
  int order;
  // Precomputed restoration geometry for encoder row workers.
  int unit_idx0;
  int tile_stripe0;
  int hunits_per_tile;
  int unit_stride;
  int unit_size;
  // Horizontal restoration-unit slice claimed by this job.
  int hunit_start;
  int hunit_end;
} AV2LrMTInfo;

typedef struct AV2LrSortKey {
  int work_estimate;
  int order;
  int index;
} AV2LrSortKey;

typedef struct AV2LrGeomKey {
  int width;
  int height;
  int mi_rows;
  int mi_cols;
  int tile_rows;
  int tile_cols;
  int tile_mi_rows;
  int tile_mi_cols;
  int mib_size_log2;
  int tile_mib_size_log2;
  int scale_sb;
  int subsampling_x;
  int subsampling_y;
  int num_planes;
  int active_mask;
  int unit_size[MAX_MB_PLANE];
  int col_start_sb[MAX_TILE_COLS + 1];
  int row_start_sb[MAX_TILE_ROWS + 1];
} AV2LrGeomKey;

typedef struct LoopRestorationWorkerData {
  void *lr_ctxt;
  AV2_COMMON *cm;
  uint16_t *scratch_buf;
} LRWorkerData;

// Looprestoration row synchronization
typedef struct AV2LrSyncData {
  int rows;
  int num_workers;
#if CONFIG_MULTITHREAD
  pthread_mutex_t *job_mutex;
#endif
  // Row-based parallel loopfilter data
  LRWorkerData *lrworkerdata;

  AV2LrMTInfo *job_queue;
  AV2LrSortKey *job_sort_keys;
  // Dispatch order -> backing index in job_queue, populated by the encoder
  // roster builder without permuting the jobs themselves.
  int *job_dispatch;
  AV2LrMTInfo *job_template;
  AV2LrGeomKey geom_key;
  int jobs_enqueued;
  int job_template_count;
  int geom_key_valid;
  // Encoder-private atomic claim cursor; padding keeps it on a separate
  // cache line from the immutable queue length and pointer fields.
  char claim_pad[128];
  int jobs_dequeued;
} AV2LrSync;

// Structure to hold CDEF worker data, including buffers and row initialization
// function.
typedef struct AV2CdefWorker {
  AV2_COMMON *cm;   // Pointer to common structure.
  MACROBLOCKD *xd;  // Pointer to common current coding block structure.
  uint16_t *colbuf[MAX_MB_PLANE];   // Column buffers for each plane
  uint16_t *srcbuf;                 // Source buffer for the worker
  uint16_t *linebuf[MAX_MB_PLANE];  // Top/bottom line buffers per plane
  cdef_init_fb_row_t cdef_init_fb_row_fn;
} AV2CdefWorkerData;

// Structure to hold CDEF row synchronization data for multithreading.
typedef struct AV2CdefRowSync {
#if CONFIG_MULTITHREAD
  pthread_mutex_t *row_mutex_;  // Mutex for row synchronization
  pthread_cond_t *row_cond_;    // indicates row completion between threads
#endif                          // CONFIG_MULTITHREAD
  int is_row_done;  // Flag to indicate if row processing is complete.
} AV2CdefRowSync;

// Structure to hold CDEF row multi-thread synchronization data.
typedef struct AV2CdefSyncData {
#if CONFIG_MULTITHREAD
  // Mutex lock used while dispatching jobs.
  pthread_mutex_t *mutex_;
#endif  // CONFIG_MULTITHREAD
  // Data related to CDEF row mt sync information
  AV2CdefRowSync *cdef_row_mt;
  // Flag to indicate all blocks are processed and end of frame is reached
  int end_of_frame;
  // Row index in units of 64x64 block
  int fbr;
  // Column index in units of 64x64 block
  int fbc;
  // Encoder-owned persistent rectangular CDEF application workspace.
  void *apply_workspace;
} AV2CdefSync;

// Implements multi-threading for CDEF.
// Perform CDEF on input frame.
// Inputs:
//   cm: Pointer to common structure.
//   xd: Pointer to common current coding block structure.
//   cdef_worker: Pointer to CDEF worker data
//   workers: Pointer to worker data
//   cdef_sync: Pointer to CDEF sync data
//   num_workers: Number of workers available for CDEF processing
//   cdef_init_fb_row_fn: Function pointer to initialize filter block row.
// Returns:
//   Nothing will be returned.
void av2_cdef_frame_mt(AV2_COMMON *const cm, MACROBLOCKD *const xd,
                       AV2CdefWorkerData *const cdef_worker,
                       AVxWorker *const workers, AV2CdefSync *const cdef_sync,
                       int num_workers, cdef_init_fb_row_t cdef_init_fb_row_fn);
// Initializes CDEF filter block info for a row in multi-threaded mode.
// Sets frame boundaries, prepares line buffers, and syncs with workers.
void av2_cdef_init_fb_row_mt(AV2_COMMON *const cm, MACROBLOCKD *const xd,
                             CdefBlockInfo *const fb_info,
                             uint16_t **const linebuf, uint16_t *const src,
                             struct AV2CdefSyncData *const cdef_sync, int fbr);
// Copies a block from source to destination buffer for CDEF.
void av2_cdef_copy_sb8_16(AV2_COMMON *const cm, uint16_t *const dst,
                          int dstride, const uint16_t *src, int src_voffset,
                          int src_hoffset, int sstride, int vsize, int hsize);
// Allocates and initializes synchronization objects required for CDEF filtering
// in multi-threaded mode. No allocation is performed if single-thread execution
// is used.
void av2_alloc_cdef_sync(AV2_COMMON *const cm, AV2CdefSync *cdef_sync,
                         int num_workers);
// Frees CDEF sync resources, destroys and releases mutex if allocated.
void av2_free_cdef_sync(AV2CdefSync *cdef_sync);

// Deallocate loopfilter synchronization related mutex and data.
void av2_loop_filter_dealloc(AV2LfSync *lf_sync);

void av2_loop_filter_frame_mt(YV12_BUFFER_CONFIG *frame, struct AV2Common *cm,
                              struct macroblockd *xd, int plane_start,
                              int plane_end, int partial_frame,
                              AVxWorker *workers, int num_workers,
                              AV2LfSync *lf_sync);
void av2_loop_filter_frame_mt_enc(YV12_BUFFER_CONFIG *frame,
                                  struct AV2Common *cm, struct macroblockd *xd,
                                  int plane_start, int plane_end,
                                  int partial_frame, AVxWorker *workers,
                                  int num_workers, AV2LfSync *lf_sync);
// Encoder row-filter team where the caller is lane zero and aux_workers holds
// the num_workers - 1 auxiliary worker objects. Used by isolated deblocking
// trials running on a worker thread or the controller concurrently with a
// second trial team.
void av2_loop_filter_frame_mt_enc_leader(
    YV12_BUFFER_CONFIG *frame, struct AV2Common *cm, struct macroblockd *xd,
    int plane_start, int plane_end, int partial_frame, AVxWorker *aux_workers,
    int num_workers, AV2LfSync *lf_sync);
// Encoder-only loop filter job setup for the leader API is shared with the
// ordinary encoder entry point.
void av2_loop_filter_enc_job_enqueue(AV2LfSync *lf_sync, struct AV2Common *cm,
                                     int start, int stop, int plane_start,
                                     int plane_end);
void av2_loop_restoration_filter_frame_mt(YV12_BUFFER_CONFIG *frame,
                                          struct AV2Common *cm,
                                          int optimized_lr, AVxWorker *workers,
                                          int num_workers, AV2LrSync *lr_sync,
                                          void *lr_ctxt);
void av2_loop_restoration_filter_frame_mt_enc(
    YV12_BUFFER_CONFIG *frame, struct AV2Common *cm, int optimized_lr,
    AVxWorker *workers, int num_workers, AV2LrSync *lr_sync, void *lr_ctxt);
void av2_loop_restoration_dealloc(AV2LrSync *lr_sync, int num_workers);

// Tracks encoder coding workers currently executing concurrent phases so the
// nested loop-filter teams only borrow genuinely idle slots.
void av2_lfmt_track_runnable_workers(int delta);
int av2_lfmt_runnable_workers(void);

// Apply LR for each restoration unit in a tile row.
void av2_foreach_rest_unit_in_tile_row(
    RestorationTileLimits *limits, RestorationTileLimits *remaining_stripes,
    const AV2PixelRect *tile_rect, int row_number, int start_height,
    int proc_height, int unit_size, int unit_idx0, int hunits_per_tile,
    int unit_stride, int tile_stripe0, void *priv, uint16_t *stripe_buf);

// Apply LR for the half-open horizontal unit range [hunit_start, hunit_end)
// of a tile row, preserving the stripe geometry and full-width halo context.
void av2_foreach_rest_unit_in_tile_row_range(
    RestorationTileLimits *limits, RestorationTileLimits *remaining_stripes,
    const AV2PixelRect *tile_rect, int row_number, int start_height,
    int proc_height, int unit_size, int unit_idx0, int hunits_per_tile,
    int unit_stride, int tile_stripe0, void *priv, uint16_t *stripe_buf,
    int hunit_start, int hunit_end);

// Deallocate ccsofilter synchronization related mutex and data.
void av2_ccso_filter_dealloc(AV2CcsoSync *ccso_sync);

// Deallocate TIP synchronization related mutex and data.
void av2_tip_dealloc(AV2TipSync *tip_sync);

// MT implementation of ccso_frame
void av2_ccso_frame_mt(YV12_BUFFER_CONFIG *frame, AV2_COMMON *cm,
                       MACROBLOCKD *xd, AVxWorker *workers, int num_workers,
                       uint16_t *ext_rec_y, AV2CcsoSync *ccso_sync);

// MT implementation of av1_setup_tip_frame
void av2_setup_tip_frame_mt(AV2_COMMON *cm,
                            CalcSubpelParamsFunc calc_subpel_params_func,
                            int copy_refined_mvs, AVxWorker *workers,
                            int num_workers, AV2TipSync *tip_sync,
                            TIPWorkerData *tip_worker_data);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AVM_AV2_COMMON_THREAD_COMMON_H_
