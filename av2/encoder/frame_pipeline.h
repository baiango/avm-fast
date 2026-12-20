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
 * \brief Frame-level asynchronous pipelines for workstream C (R21-R30).
 */
#ifndef AVM_AV2_ENCODER_FRAME_PIPELINE_H_
#define AVM_AV2_ENCODER_FRAME_PIPELINE_H_

#include "config/avm_config.h"

#include <stdint.h>

#include "avm/avm_integer.h"
#include "avm/avm_encoder.h"
#include "avm_scale/yv12config.h"
#include "avm_util/avm_thread.h"

#ifdef __cplusplus
extern "C" {
#endif

struct AV2_COMP;
struct lookahead_ctx;
struct lookahead_entry;
struct AV2_COMMON;

#if CONFIG_MULTITHREAD
#define AV2_PIPE_USE_THREADS 1
#else
#define AV2_PIPE_USE_THREADS 0
#endif

/* Generic bounded FIFO background queue with a single persistent worker. */
typedef struct AV2BgTask {
  void (*fn)(void *arg);
  void *arg;
  struct AV2BgTask *next;
  int done;
  int error;
} AV2BgTask;

typedef struct AV2BgQueue AV2BgQueue;

AV2BgQueue *av2_bg_queue_create(int max_pending, const char *name);
void av2_bg_queue_destroy(AV2BgQueue *q);
// Submits |task|. If |block| is non-zero the call waits for capacity. Returns
// 0 on success, -1 when the queue is full and |block| is zero, or 1 when the
// task was executed inline (no worker thread / capacity pressure).
int av2_bg_queue_submit(AV2BgQueue *q, AV2BgTask *task, int block);
// Waits for a previously submitted task to complete. Safe to call for inline
// tasks (returns immediately).
void av2_bg_queue_wait(AV2BgQueue *q, AV2BgTask *task);
int av2_bg_queue_flush(AV2BgQueue *q);
int av2_bg_queue_pending(AV2BgQueue *q);

/* Bounded picture dependency graph used to dispatch independent picture
 * preparation tasks concurrently. Nodes are identified by sequence index and
 * may depend on earlier nodes; ready nodes run on a small persistent pool. */
#define AV2_PICTURE_GRAPH_MAX_NODES 16
#define AV2_PICTURE_GRAPH_WORKERS 2

typedef struct AV2PictureNode {
  int in_use;
  int state;  // 0 empty, 1 queued, 2 running, 3 done
  int64_t seq;
  int64_t ts_start;
  int64_t ts_end;
  int disp_order_hint;
  avm_enc_frame_flags_t flags;
  int pending_deps;
  int num_deps;
  int64_t deps[4];
  const YV12_BUFFER_CONFIG *src;
  uint32_t generation;
  int completed_before_seq;  // commit-order bookkeeping
  int result_code;
  int want_extra;
} AV2PictureNode;

typedef struct AV2PictureGraph AV2PictureGraph;

typedef void (*AV2PictureGraphFn)(void *user, const AV2PictureNode *node,
                                  int *result);

AV2PictureGraph *av2_picture_graph_create(AV2PictureGraphFn fn, void *user);
void av2_picture_graph_destroy(AV2PictureGraph *g);
// Adds a descriptor. Returns 0 on success, -1 if the bounded graph is full.
int av2_picture_graph_add(AV2PictureGraph *g, const AV2PictureNode *desc,
                          int64_t *deps, int num_deps);
// Waits until |seq| has completed (and all earlier dependency nodes finished).
int av2_picture_graph_wait(AV2PictureGraph *g, int64_t seq, int *result);
// Waits for all in-flight nodes and drops descriptors.
void av2_picture_graph_flush(AV2PictureGraph *g);
int av2_picture_graph_inflight(AV2PictureGraph *g);

/* R23/R28: per-picture source analysis cache keyed by lookahead generation. */
#define AV2_PREP_RESULT_RING 256

typedef struct AV2SourcePrepSummary {
  int valid;
  int has_screen;
  int screen_counts[7];
  int has_cfl_ds;
  int cfl_ds_filter_index;
  int failed;
  int64_t seq;
  uint32_t generation;
  const YV12_BUFFER_CONFIG *src;
  int disp_order_hint;
  avm_enc_frame_flags_t flags;
} AV2SourcePrepSummary;

typedef void (*AV2SourcePrepComputeFn)(void *cpi, const YV12_BUFFER_CONFIG *src,
                                       int want_cfl_ds, int *screen_counts,
                                       int *cfl_ds_filter_index);

typedef struct AV2SourcePrep AV2SourcePrep;

AV2SourcePrep *av2_source_prep_create(struct AV2_COMP *cpi,
                                      AV2SourcePrepComputeFn fn,
                                      struct lookahead_ctx *lookahead);
void av2_source_prep_destroy(AV2SourcePrep *p);
// Registered as lookahead publish callback; pins the entry and schedules work.
void av2_source_prep_on_publish(void *user, struct lookahead_entry *entry);
// Query cached results; returns 1 on hit and fills outputs.
int av2_source_prep_get_screen(AV2SourcePrep *p, const struct lookahead_ctx *ctx,
                               const YV12_BUFFER_CONFIG *src, int *counts_out);
int av2_source_prep_get_cfl_ds(AV2SourcePrep *p,
                               const struct lookahead_ctx *ctx,
                               const YV12_BUFFER_CONFIG *src, int *index_out);
void av2_source_prep_flush(AV2SourcePrep *p);

/* R25: sequenced rate-control ledger for planned/in-flight pictures. */
#define AV2_RC_LEDGER_SLOTS 32

typedef struct AV2RcLedgerEntry {
  int in_use;
  int state;  // 0 free, 1 reserved, 2 reconciled, 3 invalidated
  int64_t frame_number;
  int q_index;
  int64_t reserved_bits;
  int64_t actual_bits;
  int speculative;
} AV2RcLedgerEntry;

typedef struct AV2RcLedger {
#if CONFIG_MULTITHREAD
  pthread_mutex_t mu;
#endif
  AV2RcLedgerEntry entries[AV2_RC_LEDGER_SLOTS];
  int64_t outstanding_bits;
  int64_t speculative_bits;
  double error_bits_ema;
  int64_t next_reservation_id;
  int next_slot;
  int64_t reconciled_frames;
} AV2RcLedger;

AV2RcLedger *av2_rc_ledger_create(void);
void av2_rc_ledger_destroy(AV2RcLedger *l);
int av2_rc_ledger_reserve(AV2RcLedger *l, int64_t frame_number, int q_index,
                          int64_t predicted_bits, int speculative);
void av2_rc_ledger_reconcile(AV2RcLedger *l, int slot, int64_t actual_bits);
void av2_rc_ledger_invalidate(AV2RcLedger *l, int slot);
void av2_rc_ledger_invalidate_from(AV2RcLedger *l, int64_t frame_number);
int64_t av2_rc_ledger_pending_bits(AV2RcLedger *l);
int64_t av2_rc_ledger_headroom(AV2RcLedger *l, int64_t budget_bits);
int av2_rc_ledger_allow_speculation(AV2RcLedger *l, int64_t budget_bits,
                                    int64_t trial_bits);

/* R26: alternate-reference pre-filter planning cache. */
typedef struct AV2TfPreplan {
  int valid;
  int64_t seq;
  uint32_t generation;
  const YV12_BUFFER_CONFIG *center;
  int filter_frame_lookahead_idx;
  int num_frames_for_filtering;
  int filter_frame_idx;
  int frames_used;
  double noise_levels[3];
  int resized_denom_h;
  int resized_denom_v;
  int width;
  int height;
  int bit_depth;
  int arnr_max_frames;
  int arnr_strength;
} AV2TfPreplan;

typedef struct AV2TfPrefetch AV2TfPrefetch;
AV2TfPrefetch *av2_tf_prefetch_create(struct AV2_COMP *cpi,
                                      struct lookahead_ctx *lookahead);
void av2_tf_prefetch_destroy(AV2TfPrefetch *p);
void av2_tf_prefetch_on_publish(void *user, struct lookahead_entry *entry);
int av2_tf_prefetch_lookup(AV2TfPrefetch *p, struct lookahead_ctx *ctx,
                           const YV12_BUFFER_CONFIG *center,
                           int filter_frame_lookahead_idx, int denom_h,
                           int denom_v, AV2TfPreplan *out);
void av2_tf_prefetch_flush(AV2TfPrefetch *p);

/* R24: incremental reference stripe readiness. */
void av2_region_reset(const YV12_BUFFER_CONFIG *frame);
void av2_region_publish_rows(const YV12_BUFFER_CONFIG *frame, int rows_ready);
void av2_region_publish_all(const YV12_BUFFER_CONFIG *frame);
int av2_region_rows_ready(const YV12_BUFFER_CONFIG *frame, int *total_rows);
void av2_region_wait_rows(const YV12_BUFFER_CONFIG *frame, int need_rows,
                          int total_rows);

/* R27: speculative recode trial descriptors. */
typedef struct AV2RecodeTrial {
  int in_use;
  int state;
  int q_index;
  int64_t estimated_bits;
  int64_t frame_number;
} AV2RecodeTrial;

struct AV2RecodeSpeculator;
struct AV2RecodeSpeculator *av2_recode_speculator_create(void);
void av2_recode_speculator_destroy(struct AV2RecodeSpeculator *s);
// Schedules a speculative trial at a neighboring quantizer. Returns 1 when a
// trial was accepted, 0 when gated off (memory, headroom or history).
int av2_recode_speculator_schedule(struct AV2RecodeSpeculator *s,
                                   AV2RcLedger *ledger, int64_t frame_number,
                                   int q_primary, int q_predicted,
                                   int is_keyframe, int64_t predicted_bits,
                                   int64_t budget_bits);
// Returns 1 and the trial descriptor when a completed trial is available for
// frame_number/q <= q_primary, consuming the result.
int av2_recode_speculator_take(struct AV2RecodeSpeculator *s,
                               int64_t frame_number, int q_max,
                               AV2RecodeTrial *out);
void av2_recode_speculator_cancel(struct AV2RecodeSpeculator *s,
                                  int64_t frame_number);
void av2_recode_speculator_record_recode(struct AV2RecodeSpeculator *s,
                                         int recoded, int q_learned);

/* R30: compressed picture records and ordered temporal-unit assembler. */
typedef struct AV2CompressedPictureRecord {
  uint8_t *data;
  size_t size;
  size_t capacity;
  int64_t ts_start;
  int64_t ts_end;
  unsigned int lib_flags;
  int mlayer_id;
  int dm_starts_temporal_unit;
  int is_visible;
  int is_visible_null;
  int has_no_show_keyframe;
  int ready_for_next_tu;
  int was_overlay;
  int framebuf_idx;
  int implicit_output;
  int64_t display_order_hint;
  int64_t seq;
  // Assembler-owned output; NULL means use |data|/|size|.
  uint8_t *assembled_data;
  size_t assembled_size;
  int assembled;
  int assemble_failed;
  size_t vis_frame_size;
  unsigned int tu_lib_flags;
  int tu_has_no_show_keyframe;
  int64_t pts;
  uint32_t duration;
  // Scatter/gather support: optional external release callback.
  void (*release)(struct AV2CompressedPictureRecord *rec);
} AV2CompressedPictureRecord;

typedef struct AV2OutputAssembler AV2OutputAssembler;
typedef void (*AV2OutputAssemblerFn)(void *user,
                                     AV2CompressedPictureRecord *rec,
                                     uint8_t **out_data, size_t *out_size);
AV2OutputAssembler *av2_output_assembler_create(AV2OutputAssemblerFn fn,
                                                void *user, int max_inflight);
void av2_output_assembler_destroy(AV2OutputAssembler *a);
int av2_output_assembler_submit(AV2OutputAssembler *a,
                                AV2CompressedPictureRecord *rec);
int av2_output_assembler_receive(AV2OutputAssembler *a,
                                 AV2CompressedPictureRecord **recs, int max,
                                 int *count, int wait);
int av2_output_assembler_pending(AV2OutputAssembler *a);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AVM_AV2_ENCODER_FRAME_PIPELINE_H_
