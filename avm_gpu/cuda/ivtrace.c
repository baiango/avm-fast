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

#include "avm_gpu/cuda/ivtrace.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Payload (the reference window a predictor reads) is the expensive part, so it
 * is stored for the first AVM_IVTRACE_PAYLOAD_CAP predictors of each coarse
 * class (single / compound pass-1 / pass-2 / warp). Metadata for every predictor
 * of every trial is always stored, up to the record cap. */
#define AVM_IVTRACE_PAYLOAD_CAP 256
#define AVM_IVTRACE_BORDER 3
#define AVM_IVTRACE_EXTRA 4

typedef struct ivtrace_trial {
  int active;
  uint64_t seq;
  int mi_row, mi_col, bsize;
  int n_pred;
  int ref, mv_row, mv_col, prec;
  int interp_fltr;
  int ref_frame[2];
} ivtrace_trial;

static __thread ivtrace_trial g_trial;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static FILE *g_fp;
static int g_state; /* 0 = uninitialised, 1 = off, 2 = on */
static long g_count;
static long g_payload_class[4];
static long g_max_records;
static uint64_t g_seq;

static void ivtrace_close(void) {
  if (g_fp) {
    fclose(g_fp);
    g_fp = NULL;
  }
}

/* Cheap, cached "is tracing on" test for the call sites in shared code. It must
 * be the FIRST thing they do: the trace reads state (xd->mi) that only the
 * encoder path guarantees, and an unguarded call there segfaulted the decoder
 * once already. With the switch off nothing is read at all. */
int avm_gpu_ivtrace_active(void) {
  static int on = -1;
  if (on < 0) {
    const char *e = getenv("AV2_IVTRACE");
    on = e && *e && strcmp(e, "0");
  }
  return on;
}

static int ivtrace_ready(void) {
  if (g_state) return g_state == 2;
  g_state = 1;
  const char *on = getenv("AV2_IVTRACE");
  if (!on || !*on || !strcmp(on, "0")) return 0;
  const char *path = getenv("AV2_IVTRACE_FILE");
  if (!path || !*path) path = "ivtrace.bin";
  g_fp = fopen(path, "wb");
  if (!g_fp) {
    fprintf(stderr, "avm_gpu: ivtrace cannot open %s\n", path);
    return 0;
  }
  const char *cap = getenv("AV2_IVTRACE_MAX");
  g_max_records = (cap && *cap) ? atol(cap) : 200000;
  int32_t hdr[AVM_IVTRACE_HEADER_WORDS] = {
    (int32_t)AVM_IVTRACE_MAGIC, (int32_t)AVM_IVTRACE_VERSION,
    (int32_t)sizeof(avm_ivtrace_record), AVM_IVTRACE_TAPS,
    (int32_t)AVM_IVTRACE_BORDER, (int32_t)AVM_IVTRACE_EXTRA, 0, 0
  };
  fwrite(hdr, sizeof(hdr), 1, g_fp);
  fflush(g_fp);
  atexit(ivtrace_close);
  g_state = 2;
  fprintf(stderr, "avm_gpu: ivtrace on, file %s (cap %ld)\n", path,
          g_max_records);
  return 1;
}

int avm_gpu_ivtrace_trial_begin(const MACROBLOCKD *xd, int bsize, int mi_row,
                                int mi_col, int plane_from) {
  ivtrace_trial *t = &g_trial;
  t->active = 0;
  if (!ivtrace_ready()) return 0;
  if (bsize != BLOCK_128X128 || plane_from != 0) return 0;
  t->active = 1;
  t->n_pred = 0;
  t->mi_row = mi_row;
  t->mi_col = mi_col;
  t->bsize = bsize;
  t->ref = 0;
  t->mv_row = t->mv_col = 0;
  t->prec = 0;
  t->interp_fltr = -1;
  t->ref_frame[0] = t->ref_frame[1] = -1;
  if (xd && xd->mi[0]) {
    t->ref_frame[0] = xd->mi[0]->ref_frame[0];
    t->ref_frame[1] = xd->mi[0]->ref_frame[1];
    t->interp_fltr = xd->mi[0]->interp_fltr;
  }
  t->seq = __atomic_add_fetch(&g_seq, 1, __ATOMIC_RELAXED);
  return 1;
}

void avm_gpu_ivtrace_trial_end(double cpu_us) {
  ivtrace_trial *t = &g_trial;
  if (!t->active) return;
  t->active = 0;
  if (!ivtrace_ready()) return;

  avm_ivtrace_record r;
  memset(&r, 0, sizeof(r));
  r.magic = AVM_IVTRACE_MAGIC;
  r.type = AVM_IVTRACE_TRIAL;
  r.seq = t->seq;
  r.mi_row = t->mi_row;
  r.mi_col = t->mi_col;
  r.bsize = t->bsize;
  r.n_pred = t->n_pred;
  r.trial_cpu_us = cpu_us;

  pthread_mutex_lock(&g_lock);
  if (g_fp && g_count < g_max_records) {
    fwrite(&r, sizeof(r), 1, g_fp);
    g_count++;
  }
  pthread_mutex_unlock(&g_lock);
}

void avm_gpu_ivtrace_note_ref(int ref, const MV *mv, int mv_precision) {
  ivtrace_trial *t = &g_trial;
  if (!t->active || !mv) return;
  t->ref = ref;
  t->mv_row = mv->row;
  t->mv_col = mv->col;
  t->prec = mv_precision;
}

/* The destination/source of an unscaled call carry the 1/1024 subpel units the
 * facade uses (SCALE_EXTRA_BITS = 6); the interpolator phase is always those six
 * low bits removed, which matches the 2d_sr and 2d_scale reference code. */
static int filter_phase(int subpel_qn) {
  return (subpel_qn >> SCALE_EXTRA_BITS) & SUBPEL_MASK;
}

void avm_gpu_ivtrace_predictor(const InterPredParams *p,
                               const SubpelParams *sp, const uint16_t *src,
                               int src_stride, const uint16_t *dst,
                               int dst_stride) {
  ivtrace_trial *t = &g_trial;
  (void)dst;
  (void)dst_stride;
  if (!t->active || !p || !sp || !src) return;
  t->n_pred++;

  if (!ivtrace_ready()) return;

  avm_ivtrace_record r;
  memset(&r, 0, sizeof(r));
  r.magic = AVM_IVTRACE_MAGIC;
  r.type = AVM_IVTRACE_PREDICTOR;
  r.seq = t->seq;
  r.mi_row = t->mi_row;
  r.mi_col = t->mi_col;
  r.bsize = t->bsize;
  r.plane = p->conv_params.plane;
  r.ref = t->ref;
  r.mv_row = t->mv_row;
  r.mv_col = t->mv_col;
  r.pb_mv_precision = t->prec;
  r.w = p->block_width;
  r.h = p->block_height;
  r.bd = p->bit_depth;
  r.subpel_x = sp->subpel_x;
  r.subpel_y = sp->subpel_y;
  r.xs = sp->xs;
  r.ys = sp->ys;
  r.scaled = has_scale(sp->xs, sp->ys);
  r.interp_filter = t->interp_fltr;
  r.filt_switchable = (t->interp_fltr == SWITCHABLE);
  r.is_compound = p->conv_params.is_compound;
  r.do_average = p->conv_params.do_average;
  r.comp_type = p->conv_params.is_compound ? (int)p->mask_comp.type : -1;
  r.round0 = p->conv_params.round_0;
  r.round1 = p->conv_params.round_1;
  r.fwd = p->conv_params.fwd_offset;
  r.bck = p->conv_params.bck_offset;
  r.mode = p->mode;
  r.taps_x = p->interp_filter_params[0] ? p->interp_filter_params[0]->taps : 0;
  r.taps_y = p->interp_filter_params[1] ? p->interp_filter_params[1]->taps : 0;
  r.ref_stride = p->ref_frame_buf.stride;
  r.ref_width = p->ref_frame_buf.width;
  r.ref_height = p->ref_frame_buf.height;
  r.frame_w = p->ref_frame_buf.width;
  r.frame_h = p->ref_frame_buf.height;
  if (p->interp_filter_params[0]) {
    const int16_t *fp = p->interp_filter_params[0]->filter_ptr;
    const int ph = filter_phase(sp->subpel_x);
    if (fp) {
      for (int k = 0; k < AVM_IVTRACE_TAPS; k++)
        r.filter_x[k] = fp[ph * AVM_IVTRACE_TAPS + k];
    }
  }
  if (p->interp_filter_params[1]) {
    const int16_t *fp = p->interp_filter_params[1]->filter_ptr;
    const int ph = filter_phase(sp->subpel_y);
    if (fp) {
      for (int k = 0; k < AVM_IVTRACE_TAPS; k++)
        r.filter_y[k] = fp[ph * AVM_IVTRACE_TAPS + k];
    }
  }

  /* 128x128 luma windows only: a dense (w + 7) x (h + 7) copy with the block
   * origin at (3, 3). The convolve reads base - 3 .. base + 4, and an unscaled
   * base stays in [0, w - 1], so this covers every tap. */
  const int pw = r.w + AVM_IVTRACE_TAPS - 1;
  const int ph = r.h + AVM_IVTRACE_TAPS - 1;
  /* Keep a quota per coarse class so compound and warp samples are present even
   * though the early RD trials are single-reference. */
  const int pclass = (r.mode != TRANSLATION_PRED)
                         ? 0
                         : (!r.is_compound ? 1 : (r.do_average ? 3 : 2));
  int store_payload = 0;
  pthread_mutex_lock(&g_lock);
  if (r.plane == 0 && r.w == 128 && r.h == 128 && r.taps_x == 8 &&
      r.taps_y == 8 && g_payload_class[pclass] < AVM_IVTRACE_PAYLOAD_CAP) {
    store_payload = 1;
    g_payload_class[pclass]++;
  }
  const int write_meta = g_fp && g_count < g_max_records;
  if (write_meta) {
    r.has_payload = store_payload;
    r.payload_w = store_payload ? pw : 0;
    r.payload_h = store_payload ? ph : 0;
    fwrite(&r, sizeof(r), 1, g_fp);
    g_count++;
    if (store_payload) {
      uint16_t *buf = malloc((size_t)pw * (size_t)ph * sizeof(uint16_t));
      if (buf) {
        for (int y = 0; y < ph; y++) {
          const uint16_t *row =
              src + (y - AVM_IVTRACE_BORDER) * src_stride - AVM_IVTRACE_BORDER;
          memcpy(buf + (size_t)y * pw, row,
                 (size_t)pw * sizeof(uint16_t));
        }
        fwrite(buf, sizeof(uint16_t), (size_t)pw * ph, g_fp);
        free(buf);
      }
    }
  }
  pthread_mutex_unlock(&g_lock);
}
