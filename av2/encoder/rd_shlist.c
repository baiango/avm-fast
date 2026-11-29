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

/* AV2_RD_SHLIST=1: inter-trial SSE shortlist study.  Off by default; every
 * entry point below returns immediately when the switch is off. */

#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "av2/common/blockd.h"
#include "av2/encoder/block.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/reconinter_enc.h"
#include "av2/encoder/rd_shlist.h"
#include "avm_dsp/variance.h"
#include "avm_mem/avm_mem.h"

struct avm_rd_shlist_ctx {
  int seq;
  int frame;
  int bsize;
  int mi_row;
  int mi_col;
  int rdmult;
  int bd;
  int ntrials;
  int winner;
  int64_t best_cost;
  uint16_t *scratch;
};

static __thread avm_rd_shlist_ctx *shlist_current;

static pthread_once_t shlist_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t shlist_mu = PTHREAD_MUTEX_INITIALIZER;
static FILE *shlist_fp;
static int shlist_enabled;
static int shlist_max_128 = 400;
static int shlist_max_64 = 2000;
static int shlist_blocks_128;
static int shlist_blocks_64;
static int shlist_next_seq;

static int shlist_env_int(const char *name, int def) {
  const char *const s = getenv(name);
  if (s == NULL || *s == '\0') return def;
  return atoi(s);
}

static void shlist_init_once(void) {
  const char *const env = getenv("AV2_RD_SHLIST");
  if (env == NULL || atoi(env) == 0) {
    shlist_enabled = 0;
    return;
  }
  const char *const path = getenv("AV2_RD_SHLIST_FILE");
  const char *const file = path != NULL && *path != '\0' ? path : "rd_shlist.txt";
  shlist_fp = fopen(file, "w");
  if (shlist_fp == NULL) {
    shlist_enabled = 0;
    return;
  }
  setvbuf(shlist_fp, NULL, _IOLBF, 0);
  shlist_max_128 = shlist_env_int("AV2_RD_SHLIST_MAX_128", shlist_max_128);
  shlist_max_64 = shlist_env_int("AV2_RD_SHLIST_MAX_64", shlist_max_64);
  shlist_enabled = 1;
  fprintf(shlist_fp, "# rd_shlist v1\n");
}

static int shlist_ceil_log2(unsigned int v) {
  int b = 0;
  while (v) {
    ++b;
    v >>= 1;
  }
  return b;
}

static int shlist_mv_bits(int row, int col) {
  const unsigned int ar = (unsigned int)(row < 0 ? -row : row);
  const unsigned int ac = (unsigned int)(col < 0 ? -col : col);
  return 2 * (shlist_ceil_log2(1 + ar) + shlist_ceil_log2(1 + ac));
}

static int shlist_rate_proxy(const MB_MODE_INFO *mbmi, int is_comp) {
  int bits = 6;  // mode / direction
  const int nrefs = is_comp ? 2 : 1;
  for (int i = 0; i < nrefs; ++i) {
    bits += shlist_mv_bits(mbmi->mv[i].as_mv.row, mbmi->mv[i].as_mv.col);
    bits += shlist_ceil_log2(1 + (int)mbmi->ref_frame[i]);
    ++bits;  // ref present / ref index overhead
  }
  if (is_comp) bits += 4;  // compound mode + type
  if (mbmi->motion_mode != SIMPLE_TRANSLATION) bits += 4;
  if (mbmi->pb_mv_precision != mbmi->max_mv_precision) bits += 2;
  bits += mbmi->bawp_flag[0] ? 1 : 0;
  bits += mbmi->bawp_flag[1] ? 1 : 0;
  bits += mbmi->refinemv_flag ? 1 : 0;
  bits += mbmi->cwp_idx ? 2 : 0;
  bits += mbmi->use_amvd ? 1 : 0;
  if (mbmi->skip_txfm[0]) bits += 1;
  return bits;
}

static uint64_t shlist_plane_sse(const MACROBLOCKD *xd, const MACROBLOCK *x,
                                 int plane) {
  const struct macroblockd_plane *const pd = &xd->plane[plane];
  const struct macroblock_plane *const p = &x->plane[plane];
  if (p->src.buf == NULL || pd->dst.buf == NULL) return 0;
  const int subx = pd->subsampling_x;
  const int suby = pd->subsampling_y;
  const int x0 = (xd->mi_col * MI_SIZE) >> subx;
  const int y0 = (xd->mi_row * MI_SIZE) >> suby;
  int w = pd->width;
  int h = pd->height;
  if (w <= 0 || h <= 0) return 0;
  if (x0 + w > pd->dst.width) w = pd->dst.width - x0;
  if (y0 + h > pd->dst.height) h = pd->dst.height - y0;
  if (w <= 0 || h <= 0) return 0;
  return avm_highbd_sse_odd_size(p->src.buf, p->src.stride, pd->dst.buf,
                                 pd->dst.stride, w, h);
}

avm_rd_shlist_ctx *avm_rd_shlist_block_begin(const struct AV2_COMP *cpi,
                                             struct macroblock *x,
                                             BLOCK_SIZE bsize, int tree_type) {
  pthread_once(&shlist_once, shlist_init_once);
  shlist_current = NULL;
  if (!shlist_enabled) return NULL;
  if (tree_type == CHROMA_PART) return NULL;
  if (bsize != BLOCK_128X128 && bsize != BLOCK_64X64) return NULL;

  pthread_mutex_lock(&shlist_mu);
  int *const count =
      bsize == BLOCK_128X128 ? &shlist_blocks_128 : &shlist_blocks_64;
  const int cap = bsize == BLOCK_128X128 ? shlist_max_128 : shlist_max_64;
  if (*count >= cap) {
    pthread_mutex_unlock(&shlist_mu);
    return NULL;
  }
  ++*count;

  avm_rd_shlist_ctx *const ctx = (avm_rd_shlist_ctx *)calloc(1, sizeof(*ctx));
  if (ctx == NULL) {
    pthread_mutex_unlock(&shlist_mu);
    return NULL;
  }
  ctx->scratch =
      (uint16_t *)avm_memalign(32, 3 * MAX_SB_SQUARE * sizeof(uint16_t));
  if (ctx->scratch == NULL) {
    free(ctx);
    pthread_mutex_unlock(&shlist_mu);
    return NULL;
  }
  const MACROBLOCKD *const xd = &x->e_mbd;
  ctx->seq = shlist_next_seq++;
  ctx->frame = (int)cpi->common.current_frame.frame_number;
  ctx->bsize = (int)bsize;
  ctx->mi_row = xd->mi_row;
  ctx->mi_col = xd->mi_col;
  ctx->rdmult = x->rdmult;
  ctx->bd = xd->bd;
  ctx->winner = -1;
  ctx->best_cost = INT64_MAX;
  fprintf(shlist_fp, "B %d %d %d %d %d %d %d\n", ctx->seq, ctx->frame,
          ctx->bsize, ctx->mi_row, ctx->mi_col, ctx->rdmult, ctx->bd);
  pthread_mutex_unlock(&shlist_mu);
  shlist_current = ctx;
  return ctx;
}

void avm_rd_shlist_candidate(const struct AV2_COMP *cpi, struct macroblock *x,
                             const struct RD_STATS *rd, int64_t rd_cost) {
  avm_rd_shlist_ctx *const ctx = shlist_current;
  if (ctx == NULL) return;
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  const int is_comp = has_second_ref(mbmi) ? 1 : 0;

  // Rebuild the candidate's predictor through the encoder path into a private
  // per-block scratch buffer, then restore mbmi. The builder can clear
  // mbmi->bawp_flag at frame edges, so it must be put back.
  MB_MODE_INFO saved_mbmi;
  memcpy(&saved_mbmi, mbmi, sizeof(saved_mbmi));
  struct macroblockd_plane *const pd = xd->plane;
  struct buf_2d saved_dst[MAX_MB_PLANE];
  for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
    saved_dst[plane] = pd[plane].dst;
  }
  const BUFFER_SET orig_dst = {
    { ctx->scratch, ctx->scratch + MAX_SB_SQUARE,
      ctx->scratch + 2 * MAX_SB_SQUARE },
    { MAX_SB_SIZE, MAX_SB_SIZE, MAX_SB_SIZE },
  };
  for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
    pd[plane].dst.buf = orig_dst.plane[plane];
    pd[plane].dst.stride = MAX_SB_SIZE;
  }
  av2_enc_build_inter_predictor(&cpi->common, xd, xd->mi_row, xd->mi_col,
                                &orig_dst, (BLOCK_SIZE)ctx->bsize, 0,
                                av2_num_planes(&cpi->common) - 1);

  const int num_planes = av2_num_planes(&cpi->common);
  uint64_t sse[MAX_MB_PLANE] = { 0, 0, 0 };
  for (int plane = 0; plane < num_planes; ++plane) {
    if (plane > 0 && !xd->is_chroma_ref) break;
    sse[plane] = shlist_plane_sse(xd, x, plane);
  }
  for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
    pd[plane].dst = saved_dst[plane];
  }
  memcpy(mbmi, &saved_mbmi, sizeof(saved_mbmi));

  const int proxy_bits = shlist_rate_proxy(&saved_mbmi, is_comp);
  const int idx = ctx->ntrials++;

  pthread_mutex_lock(&shlist_mu);
  fprintf(shlist_fp,
          "T %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d "
          "%d %d %" PRId64 " %" PRId64 " %" PRId64 " %" PRIu64
          " %" PRIu64 " %" PRIu64 " %d\n",
          ctx->seq, idx, (int)saved_mbmi.mode, (int)saved_mbmi.ref_frame[0],
          (int)saved_mbmi.ref_frame[1], saved_mbmi.mv[0].as_mv.row,
          saved_mbmi.mv[0].as_mv.col, saved_mbmi.mv[1].as_mv.row,
          saved_mbmi.mv[1].as_mv.col, (int)saved_mbmi.pb_mv_precision,
          (int)saved_mbmi.max_mv_precision, (int)saved_mbmi.interp_fltr,
          (int)saved_mbmi.motion_mode, (int)saved_mbmi.comp_group_idx,
          (int)saved_mbmi.interinter_comp.type, is_comp,
          (int)saved_mbmi.skip_txfm[0], (int)saved_mbmi.refinemv_flag,
          (int)saved_mbmi.bawp_flag[0], (int)saved_mbmi.bawp_flag[1],
          (int)saved_mbmi.cwp_idx, saved_mbmi.use_amvd,
          (int64_t)rd->rate, (int64_t)rd->dist, rd_cost, sse[0], sse[1],
          sse[2], proxy_bits);
  pthread_mutex_unlock(&shlist_mu);
  if (rd_cost < ctx->best_cost) {
    ctx->best_cost = rd_cost;
    ctx->winner = idx;
  }
}

void avm_rd_shlist_block_end(avm_rd_shlist_ctx *ctx,
                             const struct RD_STATS *final_rd,
                             const MB_MODE_INFO *final_mbmi) {
  if (shlist_current == ctx) shlist_current = NULL;
  if (ctx == NULL) return;
  pthread_mutex_lock(&shlist_mu);
  fprintf(shlist_fp,
          "E %d %d %d %" PRId64 " %" PRId64 " %" PRId64 " %d %d %d %d %d %d "
          "%d %d\n",
          ctx->seq, ctx->ntrials, ctx->winner, (int64_t)final_rd->rate,
          (int64_t)final_rd->dist, (int64_t)final_rd->rdcost,
          (int)final_mbmi->mode, (int)final_mbmi->ref_frame[0],
          (int)final_mbmi->ref_frame[1], final_mbmi->mv[0].as_mv.row,
          final_mbmi->mv[0].as_mv.col, final_mbmi->mv[1].as_mv.row,
          final_mbmi->mv[1].as_mv.col, (int)final_mbmi->pb_mv_precision);
  pthread_mutex_unlock(&shlist_mu);
  avm_free(ctx->scratch);
  free(ctx);
}
