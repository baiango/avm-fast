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

/*!\file
 * \brief Describes look ahead buffer operations.
 */
#ifndef AVM_AV2_ENCODER_LOOKAHEAD_H_
#define AVM_AV2_ENCODER_LOOKAHEAD_H_

#include "config/avm_config.h"
#include "avm_scale/yv12config.h"
#include "avm/avm_integer.h"
#include "avm_util/avm_thread.h"

#ifdef __cplusplus
extern "C" {
#endif

/*!\cond */
#define MAX_LAG_BUFFERS 35
#define MAX_LAP_BUFFERS 35
#define MAX_TOTAL_BUFFERS (MAX_LAG_BUFFERS + MAX_LAP_BUFFERS)
#define LAP_LAG_IN_FRAMES 17

#define LOOKAHEAD_INGEST_THREADS 2

struct lookahead_ctx;

// Per-plane ingestion callback. |arg| is the producer-owned job descriptor,
// |plane| is 0 (Y), 1 (U) or 2 (V). Returns 0 on success.
typedef int (*av2_lookahead_ingest_fn)(void *arg, YV12_BUFFER_CONFIG *dst,
                                       int plane);
// Invoked exactly once after all ingress work for a submitted input frame has
// finished (successfully or not). The producer releases its input reference
// here; the caller may be a worker thread.
typedef void (*av2_lookahead_release_fn)(void *arg);

struct lookahead_entry {
  YV12_BUFFER_CONFIG img;
  int64_t ts_start;
  int64_t ts_end;
  avm_enc_frame_flags_t flags;
  int disp_order_hint;  // display order hint of this source frame
  bool has_storage;     // true once img owns backing storage
  // R21 async-ingestion publication state. |generation| changes every time the
  // slot is recycled; |seq| is the absolute producer sequence number.
  uint32_t generation;
  int64_t seq;
  int ingest_state;  // 0: free, 1: reserved, 2: completed, 3: published
  int ingest_failed;
  int pin_count;  // consumers holding the slot against reuse (R21)
};

typedef void (*av2_lookahead_publish_cb)(void *user,
                                         struct lookahead_entry *entry);
#define LOOKAHEAD_MAX_PUBLISH_CALLBACKS 4
struct lookahead_publish_cb_entry {
  av2_lookahead_publish_cb fn;
  void *user;
};

// Producer job descriptor queued into the bounded ingestion executor.
struct lookahead_ingest_job {
  struct lookahead_ctx *ctx;
  struct lookahead_entry *entry;
  uint32_t generation;
  int64_t seq;
  int pending;
  int failed;
  int n_planes;
  av2_lookahead_ingest_fn ingest;
  av2_lookahead_release_fn release;
  void *arg;
};

struct lookahead_ingest_task {
  struct lookahead_ingest_job *job;
  int plane;
};

// The max of past frames we want to keep in the queue.
#define MAX_PRE_FRAMES 1

enum { ENCODE_STAGE, LAP_STAGE, MAX_STAGES } UENUM1BYTE(COMPRESSOR_STAGE);

struct read_ctx {
  int sz;       /* Number of buffers currently in the queue */
  int read_idx; /* Read index */
  int pop_sz;   /* Size to check for pop condition */
  int valid;    /* Is this ctx valid? */
};

struct lookahead_ctx {
  int max_sz;                            /* Absolute size of the queue */
  int write_idx;                         /* Write index */
  struct read_ctx read_ctxs[MAX_STAGES]; /* Read context */
  struct lookahead_entry *buf;           /* Buffer list */
  int extra_sz;                          /* Num of extra buffer used by bru*/
  int updated_idx;                       /* idx of active buffer used by bru*/
  /* Allocation parameters for frame buffers allocated on first write. */
  int init_width;
  int init_height;
  int init_subsampling_x;
  int init_subsampling_y;
  int border_in_pixels;
  int byte_alignment;
  bool alloc_pyramid;
  /* Asynchronous ingestion state (R21). */
  int64_t next_seq;
  int64_t published_prefix;
  int frames_in_flight;
  int ingest_error;
  int ingest_pending_jobs;
  int ingest_shutdown;
  struct lookahead_ingest_task *tasks;
  int task_capacity;
  int task_head;
  int task_tail;
  int task_count;
  struct lookahead_publish_cb_entry publish_cbs[LOOKAHEAD_MAX_PUBLISH_CALLBACKS];
  int num_publish_cbs;
#if CONFIG_MULTITHREAD
  pthread_mutex_t mu;
  pthread_cond_t cv;
  pthread_t ingest_threads[LOOKAHEAD_INGEST_THREADS];
  int ingest_threads_started;
#endif
};
/*!\endcond */

/**\brief Initializes the lookahead stage
 *
 * The lookahead stage is a queue of frame buffers on which some analysis
 * may be done when buffers are enqueued.
 */
struct lookahead_ctx *av2_lookahead_init(
    int width, int height, int subsampling_x, int subsampling_y, int depth,
    const int border_in_pixels, int byte_alignment, int num_lap_buffers,
    int num_extra_buffers, bool alloc_pyramid);

/**\brief Destroys the lookahead stage
 */
void av2_lookahead_destroy(struct lookahead_ctx *ctx);

/**\brief Enqueue a source buffer
 *
 * This function will copy the source image into a new framebuffer with
 * the expected stride/border.
 *
 * If active_map is non-NULL and there is only one frame in the queue, then copy
 * only active macroblocks.
 *
 * \param[in] ctx               Pointer to the lookahead context
 * \param[in] src               Pointer to the image to enqueue
 * \param[in] ts_start          Timestamp for the start of this frame
 * \param[in] ts_end            Timestamp for the end of this frame
 * \param[in] disp_order_hint        Display order hint of this frame
 * \param[in] flags             Flags set on this frame
 * \param[in] alloc_pyramid     Whether to allocate a downsampling pyramid
 *                              for each frame buffer
 */
int av2_lookahead_push(struct lookahead_ctx *ctx, const YV12_BUFFER_CONFIG *src,
                       int64_t ts_start, int64_t ts_end, int disp_order_hint,
                       avm_enc_frame_flags_t flags, bool alloc_pyramid);

/**\brief Reserve a lookahead slot and start asynchronous ingestion.
 *
 * The source planes referenced by |src| must stay valid until
 * av2_lookahead_flush_ingest() returns. The entry becomes visible to readers
 * only after all plane copies and border extension jobs finish (R21).
 */
int av2_lookahead_push_async(struct lookahead_ctx *ctx,
                             const YV12_BUFFER_CONFIG *src, int64_t ts_start,
                             int64_t ts_end, int disp_order_hint,
                             avm_enc_frame_flags_t flags, bool alloc_pyramid);

/**\brief Reserve a lookahead slot for a caller-provided ingestion callback.
 *
 * Used by the 8-bit-to-internal high-bit-depth widening path. If
 * |wait_publish| is non-zero the call blocks until the entry is published.
 */
int av2_lookahead_submit_custom(
    struct lookahead_ctx *ctx, int width, int height, int uv_width,
    int uv_height, int subsampling_x, int subsampling_y, bool monochrome,
    bool full_buffer_fill, const avm_metadata_array_t *metadata,
    int64_t ts_start, int64_t ts_end, int disp_order_hint,
    avm_enc_frame_flags_t flags, bool alloc_pyramid,
    av2_lookahead_ingest_fn ingest, av2_lookahead_release_fn release, void *arg,
    int n_planes, int wait_publish);

/**\brief Wait for all in-flight ingestion jobs and release their inputs.
 * Returns 0 on success or non-zero if an ingestion job failed.
 */
int av2_lookahead_flush_ingest(struct lookahead_ctx *ctx);

/**\brief Register a callback invoked after an entry is published. */
void av2_lookahead_add_publish_callback(struct lookahead_ctx *ctx,
                                        av2_lookahead_publish_cb fn,
                                        void *user);
/**\brief Pin/unpin a published entry slot against ring reuse. */
void av2_lookahead_pin_entry(struct lookahead_ctx *ctx,
                             struct lookahead_entry *entry);
void av2_lookahead_unpin_entry(struct lookahead_ctx *ctx,
                               struct lookahead_entry *entry);
/**\brief Look up the lookahead metadata for an image pointer. Returns 1 when
 * |img| belongs to the ring and the entry is published. */
int av2_lookahead_query_entry(struct lookahead_ctx *ctx,
                              const YV12_BUFFER_CONFIG *img, int64_t *seq,
                              uint32_t *generation, int *disp_order_hint,
                              avm_enc_frame_flags_t *flags);

/**\brief Get the next source buffer to encode
 *
 * \param[in] ctx       Pointer to the lookahead context
 * \param[in] drain     Flag indicating the buffer should be drained
 *                      (return a buffer regardless of the current queue depth)
 * \param[in] stage     Encoder stage
 *
 * \retval Return NULL, if drain set and queue is empty, or if drain not set and
 * queue not of the configured depth.
 */
struct lookahead_entry *av2_lookahead_pop(struct lookahead_ctx *ctx, int drain,
                                          COMPRESSOR_STAGE stage);

/**\brief Get a future source buffer to encode
 *
 * \param[in] ctx       Pointer to the lookahead context
 * \param[in] index     Index of the frame to be returned, 0 == next frame
 * \param[in] stage     Encoder stage
 *
 * \retval Return NULL, if no buffer exists at the specified index
 */
struct lookahead_entry *av2_lookahead_peek(struct lookahead_ctx *ctx, int index,
                                           COMPRESSOR_STAGE stage);

/**\brief Get a run of consecutive lookahead entries
 *
 * Validates |stage| and the available index range once, then returns up to two
 * contiguous spans covering the requested entries. The entries remain valid
 * only until the lookahead queue is mutated.
 *
 * \param[in] ctx       Pointer to the lookahead context
 * \param[in] index     Relative index of the first entry (0 == next frame)
 * \param[in] max_count Maximum number of entries to return
 * \param[in] stage     Encoder stage
 * \param[out] spans    Receives the start of each contiguous span (may be NULL)
 * \param[out] counts   Receives the length of each contiguous span
 * \retval Number of consecutive available entries from |index|
 */
int av2_lookahead_peek_range(struct lookahead_ctx *ctx, int index, int max_count,
                             COMPRESSOR_STAGE stage,
                             struct lookahead_entry *spans[2], int counts[2]);

/**\brief One entry leave the queue
 *
 * \param[in] ctx               Pointer to the lookahead context
 * \param[in] left_order_hint   which frame need to leave
 * \param[in] stage             Encoder stage
 *
 * \retval Return NULL, if no buffer exists at the specified index
 */
struct lookahead_entry *av2_lookahead_leave(struct lookahead_ctx *ctx,
                                            int left_order_hint,
                                            COMPRESSOR_STAGE stage);

/*!\cond */
void bru_lookahead_buf_refresh(struct lookahead_ctx *ctx,
                               int refresh_frame_flags,
                               RefCntBuffer *const ref_frame_map[REF_FRAMES],
                               COMPRESSOR_STAGE stage);
/*!\endcond */

/**\brief Get the number of frames currently in the lookahead queue
 */
int av2_lookahead_depth(struct lookahead_ctx *ctx, COMPRESSOR_STAGE stage);

/**\brief Get pop_sz value
 */
int av2_lookahead_pop_sz(struct lookahead_ctx *ctx, COMPRESSOR_STAGE stage);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AVM_AV2_ENCODER_LOOKAHEAD_H_
