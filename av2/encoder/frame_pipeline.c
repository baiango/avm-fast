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

#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "config/avm_config.h"

#include "avm_mem/avm_mem.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/frame_pipeline.h"
#include "av2/encoder/lookahead.h"
#include "av2/encoder/temporal_filter.h"

/* ------------------------------------------------------------------------- */
/* Generic bounded background queue                                          */

struct AV2BgQueue {
#if CONFIG_MULTITHREAD
  pthread_t worker;
  pthread_mutex_t mu;
  pthread_cond_t cv;
  int started;
#endif
  AV2BgTask **ring;
  int cap;
  int head;
  int tail;
  int count;
  int busy;
  int stop;
  int max_pending;
};

#if CONFIG_MULTITHREAD
static void *av2_bg_queue_worker_main(void *arg) {
  AV2BgQueue *q = (AV2BgQueue *)arg;
  for (;;) {
    pthread_mutex_lock(&q->mu);
    while (q->count == 0 && !q->stop) pthread_cond_wait(&q->cv, &q->mu);
    if (q->count == 0 && q->stop) {
      pthread_mutex_unlock(&q->mu);
      break;
    }
    AV2BgTask *task = q->ring[q->head];
    if (++q->head >= q->cap) q->head = 0;
    q->count--;
    q->busy = 1;
    pthread_mutex_unlock(&q->mu);

    task->fn(task->arg);
    task->error = 0;

    pthread_mutex_lock(&q->mu);
    task->done = 1;
    q->busy = 0;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
  }
  return NULL;
}
#endif

AV2BgQueue *av2_bg_queue_create(int max_pending, const char *name) {
  AV2BgQueue *q = (AV2BgQueue *)avm_calloc(1, sizeof(*q));
  if (!q) return NULL;
  if (max_pending < 1) max_pending = 1;
  q->cap = max_pending + 1;
  q->max_pending = max_pending;
  q->ring = (AV2BgTask **)avm_calloc((size_t)q->cap, sizeof(*q->ring));
  if (!q->ring) {
    avm_free(q);
    return NULL;
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_init(&q->mu, NULL);
  pthread_cond_init(&q->cv, NULL);
  if (pthread_create(&q->worker, NULL, av2_bg_queue_worker_main, q) == 0) {
    q->started = 1;
  }
#else
  (void)name;
#endif
  return q;
}

int av2_bg_queue_submit(AV2BgQueue *q, AV2BgTask *task, int block) {
  if (q == NULL || task == NULL) return -1;
  task->next = NULL;
  task->done = 0;
  task->error = 0;
#if CONFIG_MULTITHREAD
  if (!q->started) {
    task->fn(task->arg);
    task->done = 1;
    return 1;
  }
  pthread_mutex_lock(&q->mu);
  if (q->count >= q->max_pending) {
    if (!block) {
      pthread_mutex_unlock(&q->mu);
      return -1;
    }
    while (q->count >= q->max_pending && !q->stop) {
      pthread_cond_wait(&q->cv, &q->mu);
    }
  }
  if (q->count >= q->cap || q->stop) {
    pthread_mutex_unlock(&q->mu);
    return -1;
  }
  q->ring[q->tail] = task;
  if (++q->tail >= q->cap) q->tail = 0;
  q->count++;
  pthread_cond_broadcast(&q->cv);
  pthread_mutex_unlock(&q->mu);
  return 0;
#else
  (void)block;
  task->fn(task->arg);
  task->done = 1;
  return 1;
#endif
}

void av2_bg_queue_wait(AV2BgQueue *q, AV2BgTask *task) {
  if (task == NULL || task->done) return;
#if CONFIG_MULTITHREAD
  if (q != NULL && q->started) {
    pthread_mutex_lock(&q->mu);
    while (!task->done) pthread_cond_wait(&q->cv, &q->mu);
    pthread_mutex_unlock(&q->mu);
  }
#endif
}

int av2_bg_queue_pending(AV2BgQueue *q) {
  if (q == NULL) return 0;
  int pending = 0;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&q->mu);
  pending = q->count + q->busy;
  pthread_mutex_unlock(&q->mu);
#else
  pending = q->count;
#endif
  return pending;
}

int av2_bg_queue_flush(AV2BgQueue *q) {
  if (q == NULL) return 0;
#if CONFIG_MULTITHREAD
  if (q->started) {
    pthread_mutex_lock(&q->mu);
    while (q->count > 0 || q->busy) pthread_cond_wait(&q->cv, &q->mu);
    pthread_mutex_unlock(&q->mu);
  }
#endif
  return 0;
}

void av2_bg_queue_destroy(AV2BgQueue *q) {
  if (q == NULL) return;
  av2_bg_queue_flush(q);
#if CONFIG_MULTITHREAD
  if (q->started) {
    pthread_mutex_lock(&q->mu);
    q->stop = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
    pthread_join(q->worker, NULL);
    q->started = 0;
    pthread_cond_destroy(&q->cv);
    pthread_mutex_destroy(&q->mu);
  }
#endif
  avm_free(q->ring);
  avm_free(q);
}

/* ------------------------------------------------------------------------- */
/* Bounded picture dependency graph                                          */

struct AV2PictureGraph {
  AV2PictureNode nodes[AV2_PICTURE_GRAPH_MAX_NODES];
  int ready[AV2_PICTURE_GRAPH_MAX_NODES];
  int ready_head;
  int ready_tail;
  int ready_count;
  AV2PictureGraphFn fn;
  void *user;
  int stop;
  int inflight;
#if CONFIG_MULTITHREAD
  pthread_t workers[AV2_PICTURE_GRAPH_WORKERS];
  int num_workers;
  pthread_mutex_t mu;
  pthread_cond_t cv;
#endif
};

static void graph_push_ready_locked(AV2PictureGraph *g, int idx) {
  if (g->ready_count >= AV2_PICTURE_GRAPH_MAX_NODES) {
    // Should not happen: at most one ready entry per node.
    return;
  }
  g->ready[g->ready_tail] = idx;
  if (++g->ready_tail >= AV2_PICTURE_GRAPH_MAX_NODES) g->ready_tail = 0;
  g->ready_count++;
  g->inflight++;
}

#if CONFIG_MULTITHREAD
static void *picture_graph_worker_main(void *arg) {
  AV2PictureGraph *g = (AV2PictureGraph *)arg;
  for (;;) {
    pthread_mutex_lock(&g->mu);
    while (g->ready_count == 0 && !g->stop) {
      pthread_cond_wait(&g->cv, &g->mu);
    }
    if (g->ready_count == 0 && g->stop) {
      pthread_mutex_unlock(&g->mu);
      break;
    }
    const int idx = g->ready[g->ready_head];
    if (++g->ready_head >= AV2_PICTURE_GRAPH_MAX_NODES) g->ready_head = 0;
    g->ready_count--;
    AV2PictureNode *node = &g->nodes[idx];
    node->state = 2;
    pthread_mutex_unlock(&g->mu);

    int result = 0;
    g->fn(g->user, node, &result);

    pthread_mutex_lock(&g->mu);
    node->result_code = result;
    node->state = 3;
    // Release dependents whose final prerequisite just completed.
    for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
      AV2PictureNode *other = &g->nodes[i];
      if (!other->in_use || other->state != 1 || other->pending_deps <= 0)
        continue;
      for (int d = 0; d < other->num_deps; ++d) {
        if (other->deps[d] == node->seq) {
          other->pending_deps--;
          break;
        }
      }
      if (other->pending_deps == 0) graph_push_ready_locked(g, i);
    }
    g->inflight--;
    pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
  }
  return NULL;
}
#endif

AV2PictureGraph *av2_picture_graph_create(AV2PictureGraphFn fn, void *user) {
  AV2PictureGraph *g = (AV2PictureGraph *)avm_calloc(1, sizeof(*g));
  if (!g) return NULL;
  g->fn = fn;
  g->user = user;
#if CONFIG_MULTITHREAD
  pthread_mutex_init(&g->mu, NULL);
  pthread_cond_init(&g->cv, NULL);
  int started = 0;
  for (int i = 0; i < AV2_PICTURE_GRAPH_WORKERS; ++i) {
    if (pthread_create(&g->workers[i], NULL, picture_graph_worker_main, g) ==
        0) {
      ++started;
    } else {
      break;
    }
  }
  g->num_workers = started;
#endif
  return g;
}

static int graph_node_referenced_locked(const AV2PictureGraph *g, int64_t seq) {
  for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
    const AV2PictureNode *n = &g->nodes[i];
    if (!n->in_use) continue;
    for (int d = 0; d < n->num_deps; ++d) {
      if (n->deps[d] == seq) return 1;
    }
  }
  return 0;
}

int av2_picture_graph_add(AV2PictureGraph *g, const AV2PictureNode *desc,
                          int64_t *deps, int num_deps) {
  if (g == NULL || desc == NULL) return -1;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&g->mu);
#else
  (void)deps;
  (void)num_deps;
#endif
  int slot = -1;
  for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
    if (!g->nodes[i].in_use) {
      slot = i;
      break;
    }
  }
  if (slot < 0) {
    // Reclaim the oldest completed, unreferenced descriptor.
    for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
      if (g->nodes[i].in_use && g->nodes[i].state == 3 &&
          !graph_node_referenced_locked(g, g->nodes[i].seq)) {
        g->nodes[i].in_use = 0;
        slot = i;
        break;
      }
    }
  }
  if (slot < 0) {
#if CONFIG_MULTITHREAD
    pthread_mutex_unlock(&g->mu);
#endif
    return -1;
  }
  AV2PictureNode *node = &g->nodes[slot];
  memset(node, 0, sizeof(*node));
  *node = *desc;
  node->in_use = 1;
  node->state = 1;
  node->num_deps = 0;
  node->pending_deps = 0;
  for (int d = 0; d < num_deps && node->num_deps < 4; ++d) {
    if (deps[d] == desc->seq) continue;
    node->deps[node->num_deps++] = deps[d];
    // Earlier descriptors that are still active gate readiness. Unknown
    // dependencies are assumed already satisfied.
    for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
      AV2PictureNode *other = &g->nodes[i];
      if (other != node && other->in_use && other->seq == deps[d] &&
          other->state != 3) {
        node->pending_deps++;
        break;
      }
    }
  }
  if (node->pending_deps == 0) graph_push_ready_locked(g, slot);
#if CONFIG_MULTITHREAD
  if (g->num_workers > 0) {
    pthread_cond_broadcast(&g->cv);
  } else {
    // No worker threads: execute the node inline, respecting the descriptor.
    pthread_mutex_unlock(&g->mu);
    int result = 0;
    g->fn(g->user, node, &result);
    pthread_mutex_lock(&g->mu);
    node->result_code = result;
    node->state = 3;
    if (node->pending_deps > 0) node->pending_deps = 0;
    // Drain ready dependents recursively in a simple loop.
    for (;;) {
      int ran = 0;
      for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
        AV2PictureNode *other = &g->nodes[i];
        if (!other->in_use || other->state != 1) continue;
        int pending = 0;
        for (int d = 0; d < other->num_deps; ++d) {
          for (int j = 0; j < AV2_PICTURE_GRAPH_MAX_NODES; ++j) {
            const AV2PictureNode *dep = &g->nodes[j];
            if (dep->in_use && dep->seq == other->deps[d] &&
                dep->state != 3)
              pending++;
          }
        }
        other->pending_deps = pending;
        if (pending == 0) {
          other->state = 2;
          pthread_mutex_unlock(&g->mu);
          int r = 0;
          g->fn(g->user, other, &r);
          other->result_code = r;
          other->state = 3;
          pthread_mutex_lock(&g->mu);
          ran = 1;
        }
      }
      if (!ran) break;
    }
    while (g->ready_count > 0) {
      // Drop stale ready markers; all nodes are now complete.
      if (++g->ready_head >= AV2_PICTURE_GRAPH_MAX_NODES) g->ready_head = 0;
      g->ready_count--;
    }
    pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
    return 0;
  }
  pthread_mutex_unlock(&g->mu);
#else
  int result = 0;
  g->fn(g->user, node, &result);
  node->result_code = result;
  node->state = 3;
#endif
  return 0;
}

int av2_picture_graph_wait(AV2PictureGraph *g, int64_t seq, int *result) {
  if (g == NULL) return -1;
  int found = 0;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&g->mu);
  for (;;) {
    AV2PictureNode *node = NULL;
    for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
      if (g->nodes[i].in_use && g->nodes[i].seq == seq) {
        node = &g->nodes[i];
        break;
      }
    }
    if (node == NULL) {
      // Node may have been reclaimed after completion.
      break;
    }
    found = 1;
    if (node->state == 3) {
      if (result) *result = node->result_code;
      break;
    }
    if (g->num_workers == 0) break;
    pthread_cond_wait(&g->cv, &g->mu);
  }
  pthread_mutex_unlock(&g->mu);
#else
  (void)seq;
  (void)result;
#endif
  return found ? 0 : -1;
}

int av2_picture_graph_inflight(AV2PictureGraph *g) {
  if (g == NULL) return 0;
  int n = 0;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&g->mu);
  for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
    if (g->nodes[i].in_use && g->nodes[i].state != 3) ++n;
  }
  pthread_mutex_unlock(&g->mu);
#else
  for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
    if (g->nodes[i].in_use && g->nodes[i].state != 3) ++n;
  }
#endif
  return n;
}

void av2_picture_graph_flush(AV2PictureGraph *g) {
  if (g == NULL) return;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&g->mu);
  while (g->ready_count > 0 || g->inflight > 0) {
    int pending = 0;
    for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
      if (g->nodes[i].in_use && g->nodes[i].state != 3) ++pending;
    }
    if (pending == 0 && g->inflight <= 0) break;
    // With no workers, drain queued nodes inline.
    if (g->num_workers == 0) {
      int idx = -1;
      for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
        if (g->nodes[i].in_use && g->nodes[i].state == 1 &&
            g->nodes[i].pending_deps == 0) {
          idx = i;
          break;
        }
      }
      if (idx >= 0) {
        AV2PictureNode *node = &g->nodes[idx];
        node->state = 2;
        pthread_mutex_unlock(&g->mu);
        int r = 0;
        g->fn(g->user, node, &r);
        pthread_mutex_lock(&g->mu);
        node->result_code = r;
        node->state = 3;
        for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
          AV2PictureNode *other = &g->nodes[i];
          if (!other->in_use || other->state != 1) continue;
          for (int d = 0; d < other->num_deps; ++d) {
            if (other->deps[d] == node->seq && other->pending_deps > 0)
              other->pending_deps--;
          }
        }
        g->inflight--;
        pthread_cond_broadcast(&g->cv);
        continue;
      }
    }
    pthread_cond_wait(&g->cv, &g->mu);
  }
  for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
    if (g->nodes[i].state == 3) g->nodes[i].in_use = 0;
  }
  g->ready_count = 0;
  g->ready_head = g->ready_tail = 0;
  pthread_cond_broadcast(&g->cv);
  pthread_mutex_unlock(&g->mu);
#else
  for (int i = 0; i < AV2_PICTURE_GRAPH_MAX_NODES; ++i) {
    g->nodes[i].in_use = 0;
  }
#endif
}

void av2_picture_graph_destroy(AV2PictureGraph *g) {
  if (g == NULL) return;
  av2_picture_graph_flush(g);
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&g->mu);
  g->stop = 1;
  pthread_cond_broadcast(&g->cv);
  pthread_mutex_unlock(&g->mu);
  for (int i = 0; i < g->num_workers; ++i) {
    pthread_join(g->workers[i], NULL);
  }
  pthread_cond_destroy(&g->cv);
  pthread_mutex_destroy(&g->mu);
#endif
  avm_free(g);
}

/* ------------------------------------------------------------------------- */
/* R23/R28 per-picture source pre-analysis                                   */

struct AV2SourcePrep {
  struct AV2_COMP *cpi;
  AV2SourcePrepComputeFn compute_fn;
  struct lookahead_ctx *lookahead;
  AV2PictureGraph *graph;
  AV2SourcePrepSummary ring[AV2_PREP_RESULT_RING];
#if CONFIG_MULTITHREAD
  pthread_mutex_t mu;
#endif
};

static void source_prep_graph_fn(void *user, const AV2PictureNode *node,
                                 int *result) {
  AV2SourcePrep *p = (AV2SourcePrep *)user;
  AV2SourcePrepSummary sum;
  memset(&sum, 0, sizeof(sum));
  int counts[7] = { 0 };
  int cfl_idx = -1;
  p->compute_fn(p->cpi, node->src, node->want_extra, counts, &cfl_idx);
  sum.valid = 1;
  sum.has_screen = 1;
  for (int i = 0; i < 7; ++i) sum.screen_counts[i] = counts[i];
  sum.has_cfl_ds = cfl_idx >= 0;
  sum.cfl_ds_filter_index = cfl_idx;
  sum.seq = node->seq;
  sum.generation = node->generation;
  sum.src = node->src;
  sum.disp_order_hint = node->disp_order_hint;
  sum.flags = node->flags;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&p->mu);
#endif
  p->ring[(uint64_t)node->seq % AV2_PREP_RESULT_RING] = sum;
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&p->mu);
#endif
  av2_lookahead_unpin_entry(
      p->lookahead, (struct lookahead_entry *)(void *)node->src);
  if (result) *result = 0;
}

AV2SourcePrep *av2_source_prep_create(struct AV2_COMP *cpi,
                                      AV2SourcePrepComputeFn fn,
                                      struct lookahead_ctx *lookahead) {
  AV2SourcePrep *p = (AV2SourcePrep *)avm_calloc(1, sizeof(*p));
  if (!p) return NULL;
  p->cpi = cpi;
  p->compute_fn = fn;
  p->lookahead = lookahead;
#if CONFIG_MULTITHREAD
  pthread_mutex_init(&p->mu, NULL);
#endif
  p->graph = av2_picture_graph_create(source_prep_graph_fn, p);
  if (!p->graph) {
    avm_free(p);
    return NULL;
  }
  return p;
}

void av2_source_prep_destroy(AV2SourcePrep *p) {
  if (!p) return;
  av2_source_prep_flush(p);
  av2_picture_graph_destroy(p->graph);
#if CONFIG_MULTITHREAD
  pthread_mutex_destroy(&p->mu);
#endif
  avm_free(p);
}

void av2_source_prep_on_publish(void *user, struct lookahead_entry *entry) {
  AV2SourcePrep *p = (AV2SourcePrep *)user;
  if (!p || !entry) return;
  av2_lookahead_pin_entry(p->lookahead, entry);
  AV2PictureNode desc;
  memset(&desc, 0, sizeof(desc));
  desc.seq = entry->seq;
  desc.ts_start = entry->ts_start;
  desc.ts_end = entry->ts_end;
  desc.disp_order_hint = entry->disp_order_hint;
  desc.flags = entry->flags;
  desc.src = &entry->img;
  desc.generation = entry->generation;
  desc.want_extra = (entry->seq == 0) ||
                    ((entry->flags & AVM_EFLAG_FORCE_KF) != 0);
  // Source-only analysis jobs are independent pictures; the bounded graph
  // admits them concurrently and the coding stage consumes summaries in
  // source order through the generation-keyed cache.
  if (av2_picture_graph_add(p->graph, &desc, NULL, 0) != 0) {
    av2_lookahead_unpin_entry(p->lookahead, entry);
  }
}

int av2_source_prep_get_screen(AV2SourcePrep *p,
                               const struct lookahead_ctx *ctx,
                               const YV12_BUFFER_CONFIG *src, int *counts_out) {
  if (!p || !ctx || !src) return 0;
  int64_t seq = 0;
  uint32_t gen = 0;
  if (!av2_lookahead_query_entry((struct lookahead_ctx *)ctx, src, &seq, &gen,
                                 NULL, NULL))
    return 0;
  int hit = 0;
  AV2SourcePrepSummary sum;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&p->mu);
#endif
  sum = p->ring[(uint64_t)seq % AV2_PREP_RESULT_RING];
  if (sum.valid && sum.seq == seq && sum.generation == gen &&
      sum.src == src && sum.has_screen) {
    for (int i = 0; i < 7; ++i) counts_out[i] = sum.screen_counts[i];
    hit = 1;
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&p->mu);
#endif
  return hit;
}

int av2_source_prep_get_cfl_ds(AV2SourcePrep *p,
                               const struct lookahead_ctx *ctx,
                               const YV12_BUFFER_CONFIG *src, int *index_out) {
  if (!p || !ctx || !src) return 0;
  int64_t seq = 0;
  uint32_t gen = 0;
  if (!av2_lookahead_query_entry((struct lookahead_ctx *)ctx, src, &seq, &gen,
                                 NULL, NULL))
    return 0;
  int hit = 0;
  AV2SourcePrepSummary sum;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&p->mu);
#endif
  sum = p->ring[(uint64_t)seq % AV2_PREP_RESULT_RING];
  if (sum.valid && sum.seq == seq && sum.generation == gen &&
      sum.src == src && sum.has_cfl_ds) {
    *index_out = sum.cfl_ds_filter_index;
    hit = 1;
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&p->mu);
#endif
  return hit;
}

void av2_source_prep_flush(AV2SourcePrep *p) {
  if (!p) return;
  av2_picture_graph_flush(p->graph);
}

/* ------------------------------------------------------------------------- */
/* R26 alternate-reference filtering preplan cache                           */

#define AV2_TF_PREFETCH_RING 64

typedef struct AV2TfPrefetchResult {
  int valid;
  int64_t seq;
  uint32_t generation;
  const YV12_BUFFER_CONFIG *src;
  double noise_levels[3];
  int bit_depth;
} AV2TfPrefetchResult;

struct AV2TfPrefetch {
  struct AV2_COMP *cpi;
  struct lookahead_ctx *lookahead;
  AV2BgQueue *queue;
  int bit_depth;
  int arnr_max_frames;
  int arnr_strength;
  AV2TfPrefetchResult ring[AV2_TF_PREFETCH_RING];
#if CONFIG_MULTITHREAD
  pthread_mutex_t mu;
#endif
};

typedef struct TfPrefetchJob {
  AV2TfPrefetch *prefetch;
  struct lookahead_entry *entry;
  AV2BgTask task;
} TfPrefetchJob;

static void tf_prefetch_task(void *arg) {
  TfPrefetchJob *job = (TfPrefetchJob *)arg;
  AV2TfPrefetch *p = job->prefetch;
  struct lookahead_entry *entry = job->entry;
  const AV2_COMP *cpi = p->cpi;
  AV2TfPrefetchResult res;
  memset(&res, 0, sizeof(res));
  res.seq = entry->seq;
  res.generation = entry->generation;
  res.src = &entry->img;
  res.bit_depth = p->bit_depth;
  const int num_planes = cpi->oxcf.tool_cfg.enable_monochrome ? 1 : 3;
  for (int plane = 0; plane < num_planes; ++plane) {
    res.noise_levels[plane] = av2_estimate_noise_from_single_plane(
        &entry->img, plane, res.bit_depth);
  }
  res.valid = 1;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&p->mu);
#endif
  p->ring[(uint64_t)entry->seq % AV2_TF_PREFETCH_RING] = res;
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&p->mu);
#endif
  av2_lookahead_unpin_entry(p->lookahead, entry);
  avm_free(job);
}

AV2TfPrefetch *av2_tf_prefetch_create(struct AV2_COMP *cpi,
                                      struct lookahead_ctx *lookahead) {
  AV2TfPrefetch *p = (AV2TfPrefetch *)avm_calloc(1, sizeof(*p));
  if (!p) return NULL;
  p->cpi = cpi;
  p->lookahead = lookahead;
  p->bit_depth = cpi->oxcf.tool_cfg.bit_depth;
  p->arnr_max_frames = cpi->oxcf.algo_cfg.arnr_max_frames;
  p->arnr_strength = cpi->oxcf.algo_cfg.arnr_strength;
#if CONFIG_MULTITHREAD
  pthread_mutex_init(&p->mu, NULL);
#endif
  p->queue = av2_bg_queue_create(4, "tf preplan");
  if (!p->queue) {
    avm_free(p);
    return NULL;
  }
  return p;
}

void av2_tf_prefetch_destroy(AV2TfPrefetch *p) {
  if (!p) return;
  av2_tf_prefetch_flush(p);
  av2_bg_queue_destroy(p->queue);
#if CONFIG_MULTITHREAD
  pthread_mutex_destroy(&p->mu);
#endif
  avm_free(p);
}

void av2_tf_prefetch_on_publish(void *user, struct lookahead_entry *entry) {
  AV2TfPrefetch *p = (AV2TfPrefetch *)user;
  if (!p || !entry) return;
  if (p->arnr_max_frames <= 0) return;
  TfPrefetchJob *job = (TfPrefetchJob *)avm_calloc(1, sizeof(*job));
  if (!job) return;
  job->prefetch = p;
  job->entry = entry;
  job->task.fn = tf_prefetch_task;
  job->task.arg = job;
  av2_lookahead_pin_entry(p->lookahead, entry);
  const int submit_rc = av2_bg_queue_submit(p->queue, &job->task, 0);
  if (submit_rc < 0) {
    // Queue full: drop prefetch and let the consumer compute synchronously.
    av2_lookahead_unpin_entry(p->lookahead, entry);
    avm_free(job);
  }
  // submit_rc == 1: inline execution already completed and freed the job.
  // submit_rc == 0: the background worker owns and frees the job.
}

int av2_tf_prefetch_lookup(AV2TfPrefetch *p, struct lookahead_ctx *ctx,
                           const YV12_BUFFER_CONFIG *center,
                           int filter_frame_lookahead_idx, int denom_h,
                           int denom_v, AV2TfPreplan *out) {
  if (!p || !ctx || !center || !out) return 0;
  int64_t seq = 0;
  uint32_t gen = 0;
  if (!av2_lookahead_query_entry(ctx, center, &seq, &gen, NULL, NULL))
    return 0;
  int hit = 0;
  AV2TfPrefetchResult res;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&p->mu);
#endif
  res = p->ring[(uint64_t)seq % AV2_TF_PREFETCH_RING];
  if (res.valid && res.seq == seq && res.generation == gen &&
      res.src == center) {
    memset(out, 0, sizeof(*out));
    out->valid = 1;
    out->seq = seq;
    out->generation = gen;
    out->center = center;
    out->filter_frame_lookahead_idx = filter_frame_lookahead_idx;
    for (int i = 0; i < 3; ++i) out->noise_levels[i] = res.noise_levels[i];
    out->bit_depth = res.bit_depth;
    out->resized_denom_h = denom_h;
    out->resized_denom_v = denom_v;
    out->arnr_max_frames = p->arnr_max_frames;
    out->arnr_strength = p->arnr_strength;
    hit = 1;
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&p->mu);
#endif
  return hit;
}

void av2_tf_prefetch_flush(AV2TfPrefetch *p) {
  if (!p) return;
  av2_bg_queue_flush(p->queue);
}

/* ------------------------------------------------------------------------- */
/* R24 incremental filtered-region readiness                                 */

#define AV2_REGION_ENTRIES 128

typedef struct RegionEntry {
  const YV12_BUFFER_CONFIG *frame;
  int total_rows;
  int ready_rows;
  int active;
} RegionEntry;

static RegionEntry region_entries[AV2_REGION_ENTRIES];
#if CONFIG_MULTITHREAD
static pthread_mutex_t region_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t region_cv = PTHREAD_COND_INITIALIZER;
#define REGION_LOCK() pthread_mutex_lock(&region_mu)
#define REGION_UNLOCK() pthread_mutex_unlock(&region_mu)
#define REGION_WAIT() pthread_cond_wait(&region_cv, &region_mu)
#define REGION_BROADCAST() pthread_cond_broadcast(&region_cv)
#else
#define REGION_LOCK() ((void)0)
#define REGION_UNLOCK() ((void)0)
#define REGION_WAIT() ((void)0)
#define REGION_BROADCAST() ((void)0)
#endif

static RegionEntry *region_find_locked(const YV12_BUFFER_CONFIG *frame) {
  for (int i = 0; i < AV2_REGION_ENTRIES; ++i) {
    if (region_entries[i].active && region_entries[i].frame == frame)
      return &region_entries[i];
  }
  return NULL;
}

static RegionEntry *region_alloc_locked(const YV12_BUFFER_CONFIG *frame) {
  RegionEntry *e = region_find_locked(frame);
  if (e) return e;
  int slot = -1;
  for (int i = 0; i < AV2_REGION_ENTRIES; ++i) {
    if (!region_entries[i].active) {
      slot = i;
      break;
    }
  }
  if (slot < 0) slot = 0;
  e = &region_entries[slot];
  e->frame = frame;
  e->total_rows = 0;
  e->ready_rows = 0;
  e->active = 1;
  return e;
}

void av2_region_reset(const YV12_BUFFER_CONFIG *frame) {
  if (!frame) return;
  REGION_LOCK();
  RegionEntry *e = region_alloc_locked(frame);
  e->total_rows = frame->y_crop_height;
  e->ready_rows = 0;
  REGION_BROADCAST();
  REGION_UNLOCK();
}

void av2_region_publish_rows(const YV12_BUFFER_CONFIG *frame, int rows_ready) {
  if (!frame) return;
  REGION_LOCK();
  RegionEntry *e = region_alloc_locked(frame);
  if (rows_ready > e->total_rows) rows_ready = e->total_rows;
  if (rows_ready > e->ready_rows) e->ready_rows = rows_ready;
  REGION_BROADCAST();
  REGION_UNLOCK();
}

void av2_region_publish_all(const YV12_BUFFER_CONFIG *frame) {
  if (!frame) return;
  REGION_LOCK();
  RegionEntry *e = region_alloc_locked(frame);
  if (e->total_rows == 0) e->total_rows = frame->y_crop_height;
  e->ready_rows = e->total_rows;
  REGION_BROADCAST();
  REGION_UNLOCK();
}

int av2_region_rows_ready(const YV12_BUFFER_CONFIG *frame, int *total_rows) {
  if (!frame) return 0;
  REGION_LOCK();
  RegionEntry *e = region_find_locked(frame);
  int ready = 0;
  int total = 0;
  if (e != NULL && e->total_rows > 0) {
    ready = e->ready_rows;
    total = e->total_rows;
  }
  if (total_rows) *total_rows = total;
  REGION_UNLOCK();
  return total == 0 ? -1 : ready;
}

void av2_region_wait_rows(const YV12_BUFFER_CONFIG *frame, int need_rows,
                          int total_rows) {
  if (!frame || total_rows <= 0) return;
  REGION_LOCK();
  RegionEntry *e = region_find_locked(frame);
  if (e != NULL && e->total_rows == total_rows) {
    while (e->active && e->frame == frame && e->total_rows == total_rows &&
           e->ready_rows < need_rows) {
      REGION_WAIT();
    }
  }
  REGION_UNLOCK();
}

/* ------------------------------------------------------------------------- */
/* R25 sequenced rate-control ledger                                         */

AV2RcLedger *av2_rc_ledger_create(void) {
  AV2RcLedger *l = (AV2RcLedger *)avm_calloc(1, sizeof(*l));
  if (!l) return NULL;
#if CONFIG_MULTITHREAD
  pthread_mutex_init(&l->mu, NULL);
#endif
  return l;
}

void av2_rc_ledger_destroy(AV2RcLedger *l) {
  if (!l) return;
#if CONFIG_MULTITHREAD
  pthread_mutex_destroy(&l->mu);
#endif
  avm_free(l);
}

int av2_rc_ledger_reserve(AV2RcLedger *l, int64_t frame_number, int q_index,
                          int64_t predicted_bits, int speculative) {
  if (!l) return -1;
  if (predicted_bits < 0) predicted_bits = 0;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&l->mu);
#endif
  int slot = -1;
  for (int i = 0; i < AV2_RC_LEDGER_SLOTS; ++i) {
    int idx = (l->next_slot + i) % AV2_RC_LEDGER_SLOTS;
    if (!l->entries[idx].in_use) {
      slot = idx;
      break;
    }
  }
  if (slot >= 0) {
    AV2RcLedgerEntry *e = &l->entries[slot];
    e->in_use = 1;
    e->state = 1;
    e->frame_number = frame_number;
    e->q_index = q_index;
    e->reserved_bits = predicted_bits;
    e->actual_bits = 0;
    e->speculative = speculative != 0;
    l->outstanding_bits += predicted_bits;
    if (speculative) l->speculative_bits += predicted_bits;
    l->next_slot = (slot + 1) % AV2_RC_LEDGER_SLOTS;
    l->next_reservation_id++;
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&l->mu);
#endif
  return slot;
}

void av2_rc_ledger_reconcile(AV2RcLedger *l, int slot, int64_t actual_bits) {
  if (!l || slot < 0 || slot >= AV2_RC_LEDGER_SLOTS) return;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&l->mu);
#endif
  AV2RcLedgerEntry *e = &l->entries[slot];
  if (e->in_use && e->state == 1) {
    l->outstanding_bits -= e->reserved_bits;
    if (e->speculative) l->speculative_bits -= e->reserved_bits;
    if (l->outstanding_bits < 0) l->outstanding_bits = 0;
    if (l->speculative_bits < 0) l->speculative_bits = 0;
    e->actual_bits = actual_bits;
    e->state = 2;
    e->in_use = 0;
    const double err = (double)(actual_bits - e->reserved_bits);
    l->error_bits_ema = l->error_bits_ema * 0.875 + err * 0.125;
    l->reconciled_frames++;
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&l->mu);
#endif
}

void av2_rc_ledger_invalidate(AV2RcLedger *l, int slot) {
  if (!l || slot < 0 || slot >= AV2_RC_LEDGER_SLOTS) return;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&l->mu);
#endif
  AV2RcLedgerEntry *e = &l->entries[slot];
  if (e->in_use && e->state == 1) {
    l->outstanding_bits -= e->reserved_bits;
    if (e->speculative) l->speculative_bits -= e->reserved_bits;
    if (l->outstanding_bits < 0) l->outstanding_bits = 0;
    if (l->speculative_bits < 0) l->speculative_bits = 0;
    e->state = 3;
    e->in_use = 0;
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&l->mu);
#endif
}

void av2_rc_ledger_invalidate_from(AV2RcLedger *l, int64_t frame_number) {
  if (!l) return;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&l->mu);
#endif
  for (int i = 0; i < AV2_RC_LEDGER_SLOTS; ++i) {
    AV2RcLedgerEntry *e = &l->entries[i];
    if (e->in_use && e->state == 1 && e->frame_number >= frame_number) {
      l->outstanding_bits -= e->reserved_bits;
      if (e->speculative) l->speculative_bits -= e->reserved_bits;
      e->state = 3;
      e->in_use = 0;
    }
  }
  if (l->outstanding_bits < 0) l->outstanding_bits = 0;
  if (l->speculative_bits < 0) l->speculative_bits = 0;
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&l->mu);
#endif
}

int64_t av2_rc_ledger_pending_bits(AV2RcLedger *l) {
  if (!l) return 0;
  int64_t v = 0;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&l->mu);
#endif
  v = l->outstanding_bits + l->speculative_bits;
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&l->mu);
#endif
  return v;
}

int64_t av2_rc_ledger_headroom(AV2RcLedger *l, int64_t budget_bits) {
  if (!l) return budget_bits;
  int64_t pending = av2_rc_ledger_pending_bits(l);
  return budget_bits > pending ? budget_bits - pending : 0;
}

int av2_rc_ledger_allow_speculation(AV2RcLedger *l, int64_t budget_bits,
                                    int64_t trial_bits) {
  if (!l || trial_bits <= 0 || budget_bits <= 0) return 0;
  return av2_rc_ledger_headroom(l, budget_bits) >= trial_bits;
}

/* ------------------------------------------------------------------------- */
/* R27 speculative recode quantizer planner                                  */

#define AV2_RECODE_TRIALS 4

struct AV2RecodeSpeculator {
  AV2BgQueue *queue;
#if CONFIG_MULTITHREAD
  pthread_mutex_t mu;
#endif
  AV2RecodeTrial trials[AV2_RECODE_TRIALS];
  int recode_count;
  int total_count;
  double bits_per_q_scale;
};

typedef struct RecodeTrialJob {
  struct AV2RecodeSpeculator *spec;
  AV2RcLedger *ledger;
  int ledger_slot;
  int trial_slot;
  int64_t frame_number;
  int q_primary;
  int q_predicted;
  int64_t predicted_bits;
  int64_t estimated_bits;
  AV2BgTask task;
} RecodeTrialJob;

static void recode_trial_task(void *arg) {
  RecodeTrialJob *job = (RecodeTrialJob *)arg;
  struct AV2RecodeSpeculator *s = job->spec;
  const double qr =
      (double)(job->q_predicted + 1) / (double)(job->q_primary + 1);
  double est = (double)job->predicted_bits * pow(qr, -0.8 * s->bits_per_q_scale);
  if (est < 1.0) est = 1.0;
  job->estimated_bits = (int64_t)est;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&s->mu);
#endif
  if (job->trial_slot >= 0 && job->trial_slot < AV2_RECODE_TRIALS) {
    AV2RecodeTrial *t = &s->trials[job->trial_slot];
    if (t->in_use && t->frame_number == job->frame_number) {
      t->estimated_bits = job->estimated_bits;
      t->state = 2;  // complete
    }
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&s->mu);
#endif
  if (job->ledger != NULL) av2_rc_ledger_invalidate(job->ledger, job->ledger_slot);
  avm_free(job);
}

struct AV2RecodeSpeculator *av2_recode_speculator_create(void) {
  struct AV2RecodeSpeculator *s =
      (struct AV2RecodeSpeculator *)avm_calloc(1, sizeof(*s));
  if (!s) return NULL;
#if CONFIG_MULTITHREAD
  pthread_mutex_init(&s->mu, NULL);
#endif
  s->queue = av2_bg_queue_create(2, "recode trial");
  s->bits_per_q_scale = 1.0;
  if (!s->queue) {
#if CONFIG_MULTITHREAD
    pthread_mutex_destroy(&s->mu);
#endif
    avm_free(s);
    return NULL;
  }
  return s;
}

void av2_recode_speculator_destroy(struct AV2RecodeSpeculator *s) {
  if (!s) return;
  av2_bg_queue_flush(s->queue);
  av2_bg_queue_destroy(s->queue);
#if CONFIG_MULTITHREAD
  pthread_mutex_destroy(&s->mu);
#endif
  avm_free(s);
}

int av2_recode_speculator_schedule(struct AV2RecodeSpeculator *s,
                                   AV2RcLedger *ledger, int64_t frame_number,
                                   int q_primary, int q_predicted,
                                   int is_keyframe, int64_t predicted_bits,
                                   int64_t budget_bits) {
  if (!s || predicted_bits <= 0) return 0;
  if (!is_keyframe) return 0;  // begin with expensive keyframe tails
  if (q_predicted == q_primary) return 0;
  const int64_t trial_bits = predicted_bits / 2;
  if (ledger != NULL &&
      !av2_rc_ledger_allow_speculation(ledger, budget_bits, trial_bits))
    return 0;
  int slot = -1;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&s->mu);
#endif
  for (int i = 0; i < AV2_RECODE_TRIALS; ++i) {
    if (!s->trials[i].in_use) {
      slot = i;
      break;
    }
  }
  if (slot < 0) {
#if CONFIG_MULTITHREAD
    pthread_mutex_unlock(&s->mu);
#endif
    return 0;
  }
  AV2RecodeTrial *t = &s->trials[slot];
  t->in_use = 1;
  t->state = 1;
  t->q_index = q_predicted;
  t->frame_number = frame_number;
  t->estimated_bits = 0;
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&s->mu);
#endif
  RecodeTrialJob *job = (RecodeTrialJob *)avm_calloc(1, sizeof(*job));
  if (!job) {
    t->in_use = 0;
    return 0;
  }
  job->spec = s;
  job->ledger = ledger;
  job->ledger_slot =
      ledger ? av2_rc_ledger_reserve(ledger, frame_number, q_predicted,
                                     trial_bits, 1)
             : -1;
  job->trial_slot = slot;
  job->frame_number = frame_number;
  job->q_primary = q_primary;
  job->q_predicted = q_predicted;
  job->predicted_bits = predicted_bits;
  job->task.fn = recode_trial_task;
  job->task.arg = job;
  const int submit_rc = av2_bg_queue_submit(s->queue, &job->task, 0);
  if (submit_rc < 0) {
    if (job->ledger_slot >= 0) av2_rc_ledger_invalidate(ledger, job->ledger_slot);
    t->in_use = 0;
    avm_free(job);
    return 0;
  }
  // submit_rc == 1: the task ran inline and freed |job|; return 1 so the
  // completed estimate is visible via take().
  return 1;
}

int av2_recode_speculator_take(struct AV2RecodeSpeculator *s,
                               int64_t frame_number, int q_max,
                               AV2RecodeTrial *out) {
  if (!s) return 0;
  int hit = 0;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&s->mu);
#endif
  for (int i = 0; i < AV2_RECODE_TRIALS; ++i) {
    AV2RecodeTrial *t = &s->trials[i];
    if (t->in_use && t->state == 2 && t->frame_number == frame_number &&
        t->q_index <= q_max) {
      if (out) *out = *t;
      t->in_use = 0;
      t->state = 0;
      hit = 1;
      break;
    }
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&s->mu);
#endif
  return hit;
}

void av2_recode_speculator_cancel(struct AV2RecodeSpeculator *s,
                                  int64_t frame_number) {
  if (!s) return;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&s->mu);
#endif
  for (int i = 0; i < AV2_RECODE_TRIALS; ++i) {
    AV2RecodeTrial *t = &s->trials[i];
    if (t->in_use && t->frame_number == frame_number) {
      t->in_use = 0;
      t->state = 0;
    }
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&s->mu);
#endif
}

void av2_recode_speculator_record_recode(struct AV2RecodeSpeculator *s,
                                         int recoded, int q_learned) {
  if (!s) return;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&s->mu);
#endif
  s->total_count++;
  if (recoded) s->recode_count++;
  if (q_learned > 0) {
    // Adapt the quantizer elasticity slowly from observed recode patterns.
    const double target = recoded ? 1.0 : 0.85;
    s->bits_per_q_scale = s->bits_per_q_scale * 0.95 + target * 0.05;
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_unlock(&s->mu);
#endif
}

/* ------------------------------------------------------------------------- */
/* R30 ordered compressed-picture output assembler                           */

struct AV2OutputAssembler {
  AV2BgQueue *queue;
  AV2OutputAssemblerFn fn;
  void *user;
  int max_inflight;
#if CONFIG_MULTITHREAD
  pthread_mutex_t mu;
  pthread_cond_t cv;
#endif
  AV2CompressedPictureRecord **completed;
  int completed_head;
  int completed_tail;
  int completed_count;
  int inflight;
  AV2CompressedPictureRecord **pending;
  int pending_head;
  int pending_tail;
  int pending_count;
};

// Wrapper payload carrying the assembler pointer with each record.
typedef struct AssemblerJob {
  AV2OutputAssembler *assembler;
  AV2CompressedPictureRecord *rec;
  AV2BgTask task;
} AssemblerJob;

static void assembler_job_fn(void *arg) {
  AssemblerJob *job = (AssemblerJob *)arg;
  AV2OutputAssembler *a = job->assembler;
  AV2CompressedPictureRecord *rec = job->rec;
  uint8_t *out_data = NULL;
  size_t out_size = 0;
  if (a->fn) a->fn(a->user, rec, &out_data, &out_size);
  if (out_data != NULL) {
    rec->assembled_data = out_data;
    rec->assembled_size = out_size;
  } else {
    rec->assembled_data = NULL;
    rec->assembled_size = rec->size;
  }
  rec->assembled = 1;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&a->mu);
#endif
  // Move from pending FIFO into completed FIFO.
  if (a->pending_count > 0) {
    // Records complete in submission order because the queue is FIFO and has
    // one worker, so pop head and push into completed.
    if (a->pending[a->pending_head] == rec) {
      if (++a->pending_head >= a->max_inflight + 1) a->pending_head = 0;
      a->pending_count--;
    }
  }
  // Completed queue has capacity max_inflight + 1.
  a->completed[a->completed_tail] = rec;
  if (++a->completed_tail >= a->max_inflight + 1) a->completed_tail = 0;
  a->completed_count++;
  a->inflight--;
#if CONFIG_MULTITHREAD
  pthread_cond_broadcast(&a->cv);
  pthread_mutex_unlock(&a->mu);
#endif
  avm_free(job);
}

AV2OutputAssembler *av2_output_assembler_create(AV2OutputAssemblerFn fn,
                                                void *user, int max_inflight) {
  if (max_inflight < 1) max_inflight = 1;
  AV2OutputAssembler *a =
      (AV2OutputAssembler *)avm_calloc(1, sizeof(*a));
  if (!a) return NULL;
  a->fn = fn;
  a->user = user;
  a->max_inflight = max_inflight;
  a->queue = av2_bg_queue_create(max_inflight, "output assembler");
  a->completed = (AV2CompressedPictureRecord **)avm_calloc(
      (size_t)max_inflight + 1, sizeof(*a->completed));
  a->pending = (AV2CompressedPictureRecord **)avm_calloc(
      (size_t)max_inflight + 1, sizeof(*a->pending));
  if (!a->queue || !a->completed || !a->pending) {
    avm_free(a->completed);
    avm_free(a->pending);
    if (a->queue) av2_bg_queue_destroy(a->queue);
    avm_free(a);
    return NULL;
  }
#if CONFIG_MULTITHREAD
  pthread_mutex_init(&a->mu, NULL);
  pthread_cond_init(&a->cv, NULL);
#endif
  return a;
}

void av2_output_assembler_destroy(AV2OutputAssembler *a) {
  if (!a) return;
  av2_bg_queue_flush(a->queue);
  av2_bg_queue_destroy(a->queue);
  // All submitted jobs have completed; release any undelivered records.
  while (a->completed_count > 0) {
    AV2CompressedPictureRecord *rec = a->completed[a->completed_head];
    if (++a->completed_head >= a->max_inflight + 1) a->completed_head = 0;
    a->completed_count--;
    if (rec == NULL) continue;
    if (rec->assembled_data != NULL && rec->assembled_data != rec->data)
      avm_free(rec->assembled_data);
    avm_free(rec->data);
    avm_free(rec);
  }
#if CONFIG_MULTITHREAD
  pthread_cond_destroy(&a->cv);
  pthread_mutex_destroy(&a->mu);
#endif
  avm_free(a->completed);
  avm_free(a->pending);
  avm_free(a);
}

int av2_output_assembler_submit(AV2OutputAssembler *a,
                                AV2CompressedPictureRecord *rec) {
  if (!a || !rec) return -1;
  AssemblerJob *job = (AssemblerJob *)avm_calloc(1, sizeof(*job));
  if (!job) return -1;
  job->assembler = a;
  job->rec = rec;
  job->task.fn = assembler_job_fn;
  job->task.arg = job;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&a->mu);
  while (a->pending_count >= a->max_inflight) {
    // Wait for a receive to drain capacity.
    pthread_cond_wait(&a->cv, &a->mu);
  }
  a->pending[a->pending_tail] = rec;
  if (++a->pending_tail >= a->max_inflight + 1) a->pending_tail = 0;
  a->pending_count++;
  a->inflight++;
  pthread_mutex_unlock(&a->mu);
#endif
  if (av2_bg_queue_submit(a->queue, &job->task, 1) < 0) {
    avm_free(job);
    return -1;
  }
  return 0;
}

int av2_output_assembler_receive(AV2OutputAssembler *a,
                                 AV2CompressedPictureRecord **recs, int max,
                                 int *count, int wait) {
  if (count) *count = 0;
  if (!a || max <= 0) return 0;
  int n = 0;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&a->mu);
  while (wait && a->completed_count == 0 && a->inflight > 0) {
    pthread_cond_wait(&a->cv, &a->mu);
  }
  while (n < max && a->completed_count > 0) {
    recs[n++] = a->completed[a->completed_head];
    if (++a->completed_head >= a->max_inflight + 1) a->completed_head = 0;
    a->completed_count--;
  }
  pthread_cond_broadcast(&a->cv);
  pthread_mutex_unlock(&a->mu);
#else
  while (n < max && a->completed_count > 0) {
    recs[n++] = a->completed[a->completed_head];
    if (++a->completed_head >= a->max_inflight + 1) a->completed_head = 0;
    a->completed_count--;
  }
#endif
  if (count) *count = n;
  return 0;
}

int av2_output_assembler_pending(AV2OutputAssembler *a) {
  if (!a) return 0;
  int n = 0;
#if CONFIG_MULTITHREAD
  pthread_mutex_lock(&a->mu);
  n = a->inflight;
  pthread_mutex_unlock(&a->mu);
#else
  n = a->inflight;
#endif
  return n;
}
