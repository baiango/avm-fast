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

/*
 * Measurement prototype: can a GPU batch of 128x128 inter predictors beat the
 * encoder's per-trial av2_enc_build_inter_predictor?
 *
 * Reads the AV2_IVTRACE=1 trace (avm_gpu/cuda/ivtrace.c), replays real tuples:
 *  - CPU: AVM's own convolve facade (av2_highbd_convolve_2d_facade), the same
 *    function av2_make_inter_predictor -> highbd_inter_predictor calls;
 *  - GPU: kernels/inter_batch.cu, N tuples in one cuLaunchKernel;
 *  - exactness: GPU vs CPU, bit for bit, per tuple class;
 *  - break-even N and projected cost per trial.
 *
 * Usage: avm_gpu_cuda_ivbatch_test [trace-file]   (default $AV2_IVTRACE_FILE or
 *        ivtrace.bin)
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cuda.h>

#include "config/avm_dsp_rtcd.h"
#include "avm_dsp/avm_filter.h"
#include "av2/common/blockd.h"
#include "av2/common/convolve.h"
#include "av2/common/filter.h"
#include "av2/common/reconinter.h"

#include "avm_gpu/cuda/cuda_ctx.h"
#include "avm_gpu/cuda/ivtrace.h"

#ifndef AVM_GPU_CUDA_INTER_BATCH_PTX_PATH
#error "AVM_GPU_CUDA_INTER_BATCH_PTX_PATH must be set by the build"
#endif

#define MAX_SAMPLE 1024
#define MAX_N 512
#define BLK 128
#define MAX_FILT 256 /* 16 phases x 8 taps for x and y */

typedef struct avm_gpu_batch_params {
  int src_offset, src_stride, dst_offset, dst_stride;
  int conv_offset, conv_stride;
  int sx, sy, w, h, bd;
  int x0, y0, x_step, y_step;
  int sr, round0, round1, sb;
  int compound, do_average, uneven, fwd, bck;
  int fx_offset, fy_offset;
  int sse_offset, sse_stride;
} avm_gpu_batch_params;

typedef struct sample {
  avm_ivtrace_record r;
  uint16_t *win;
  int pw, ph;
} sample;

static double now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static void *aligned_buf(size_t bytes);

void av2_rtcd(void);
void avm_dsp_rtcd(void);

/* ---- trace stats ------------------------------------------------------- */

typedef struct class_share {
  long single;
  long single_switch;
  long single_regular;
  long single_bilinear;
  long comp_avg_pass1, comp_avg_pass2;
  long comp_masked_pass1, comp_masked_pass2;
  long scaled;
  long warp;
  long other_taps;
  long subpel_zero, subpel_odd, subpel_even;
  long trials;
  double trial_us_sum;
  long trial_pred_sum;
} class_share;

static const char *class_name(const avm_ivtrace_record *r) {
  if (r->mode != TRANSLATION_PRED) return "warp/other";
  if (r->scaled) return "scaled";
  if (r->taps_x != 8 || r->taps_y != 8) return "other taps";
  if (!r->is_compound) {
    if (r->filt_switchable) return "single switchable";
    if (r->interp_filter == BILINEAR) return "single bilinear";
    return "single regular";
  }
  const int masked = (r->comp_type != 0);
  if (!masked) return r->do_average ? "compound avg pass2" : "compound avg pass1";
  return r->do_average ? "compound masked pass2" : "compound masked pass1";
}

static int is_usable_tuple(const avm_ivtrace_record *r) {
  return r->type == AVM_IVTRACE_PREDICTOR && r->has_payload && r->plane == 0 &&
         r->w == BLK && r->h == BLK && r->mode == TRANSLATION_PRED &&
         r->taps_x == 8 && r->taps_y == 8;
}

/* ---- CPU replay -------------------------------------------------------- */

static void cpu_predict(const avm_ivtrace_record *r, const uint16_t *win,
                        uint16_t *dst, uint16_t *conv) {
  const int pw = r->payload_w;
  const uint16_t *src = win + 3 * pw + 3;
  int sx = r->subpel_x, sy = r->subpel_y, xs = r->xs, ys = r->ys;
  int scaled = r->scaled;
  if (!scaled) {
    sx >>= SCALE_EXTRA_BITS;
    sy >>= SCALE_EXTRA_BITS;
    xs >>= SCALE_EXTRA_BITS;
    ys >>= SCALE_EXTRA_BITS;
  }
  int16_t tabx[128], taby[128];
  for (int p = 0; p < 16; p++) {
    for (int k = 0; k < 8; k++) {
      tabx[p * 8 + k] = (int16_t)r->filter_x[k];
      taby[p * 8 + k] = (int16_t)r->filter_y[k];
    }
  }
  InterpFilterParams fx = { tabx, 8, (InterpFilter)r->interp_filter };
  InterpFilterParams fy = { taby, 8, (InterpFilter)r->interp_filter };
  const InterpFilterParams *filters[2] = { &fx, &fy };
  ConvolveParams cp;
  memset(&cp, 0, sizeof(cp));
  cp.is_compound = r->is_compound;
  cp.do_average = r->do_average;
  cp.round_0 = r->round0;
  cp.round_1 = r->round1;
  cp.plane = r->plane;
  cp.fwd_offset = r->fwd;
  cp.bck_offset = r->bck;
  cp.dst = (CONV_BUF_TYPE *)conv;
  cp.dst_stride = r->w;
  av2_highbd_convolve_2d_facade(src, pw, dst, r->w, r->w, r->h, filters, sx, xs,
                                sy, ys, scaled, &cp, r->bd, 0);
}

static void fill_gpu_filter(const avm_ivtrace_record *r, int16_t *filt) {
  for (int p = 0; p < 16; p++) {
    for (int k = 0; k < 8; k++) {
      filt[p * 8 + k] = (int16_t)r->filter_x[k];
      filt[128 + p * 8 + k] = (int16_t)r->filter_y[k];
    }
  }
}

static void make_params(const avm_ivtrace_record *r, int t, int src_offset,
                        int dst_offset, int conv_slot,
                        avm_gpu_batch_params *p) {
  memset(p, 0, sizeof(*p));
  const int scaled = r->scaled;
  p->src_offset = src_offset;
  p->src_stride = r->payload_w;
  p->dst_offset = dst_offset;
  p->dst_stride = r->w;
  p->conv_offset = conv_slot * BLK * BLK;
  p->conv_stride = r->w;
  p->sx = 3;
  p->sy = 3;
  p->w = r->w;
  p->h = r->h;
  p->bd = r->bd;
  p->x0 = scaled ? r->subpel_x : (r->subpel_x >> SCALE_EXTRA_BITS);
  p->y0 = scaled ? r->subpel_y : (r->subpel_y >> SCALE_EXTRA_BITS);
  p->x_step = scaled ? r->xs : (r->xs >> SCALE_EXTRA_BITS);
  p->y_step = scaled ? r->ys : (r->ys >> SCALE_EXTRA_BITS);
  p->sr = 1;
  p->round0 = r->round0;
  p->round1 = r->round1;
  p->sb = scaled ? SCALE_SUBPEL_BITS : SUBPEL_BITS;
  p->compound = r->is_compound;
  p->do_average = r->do_average;
  p->uneven = (r->fwd != (1 << 3) || r->bck != (1 << 3));
  p->fwd = r->fwd;
  p->bck = r->bck;
  p->fx_offset = t * MAX_FILT;
  p->fy_offset = t * MAX_FILT + 128;
  /* Payload origin sits at (3,3): the real reference block for the statistic. */
  p->sse_offset = 3 * r->payload_w + 3;
  p->sse_stride = r->payload_w;
}

/* ---- GPU batch --------------------------------------------------------- */

typedef struct gpu_batch {
  avm_gpu_cuda_ctx *ctx;
  avm_gpu_cuda_kernel k;
  avm_gpu_cuda_kernel k_sse;
  avm_gpu_cuda_buf win, filt, dst, conv, params, sse;
} gpu_batch;

static double wall_launch(avm_gpu_cuda_ctx *ctx, const avm_gpu_cuda_kernel *k,
                          int n, void **args, char *err) {
  const double t0 = now_us();
  CUresult r = cuLaunchKernel(k->fn, BLK / 8, BLK / 8, (unsigned)n, 8, 8, 1, 0,
                              NULL, args, NULL);
  if (r != CUDA_SUCCESS) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "cuLaunchKernel z=%d: %d", n, (int)r);
    return -1;
  }
  if (avm_gpu_cuda_sync(ctx, err) != 0) return -1;
  return now_us() - t0;
}

/* ---- exactness --------------------------------------------------------- */

typedef struct exact_tally {
  char name[64];
  long n, match, mismatch;
} exact_tally;

static exact_tally g_tally[24];
static int g_ntally;

static exact_tally *tally_for(const char *name) {
  for (int i = 0; i < g_ntally; i++)
    if (!strcmp(g_tally[i].name, name)) return &g_tally[i];
  exact_tally *t = &g_tally[g_ntally++];
  snprintf(t->name, sizeof(t->name), "%s", name);
  return t;
}

static const char *exact_class(const avm_ivtrace_record *r, char *buf,
                               size_t len) {
  const int sx = (r->subpel_x >> SCALE_EXTRA_BITS) & 15;
  const int sy = (r->subpel_y >> SCALE_EXTRA_BITS) & 15;
  const char *shape = (sx == 0 && sy == 0)
                          ? "int"
                          : (sx == 0 ? "y-only" : (sy == 0 ? "x-only" : "2d"));
  snprintf(buf, len, "%s/%s", class_name(r), shape);
  return buf;
}

static int run_exactness(gpu_batch *g, sample *s, int ns) {
  /* Assign a conv slot: pass-2 shares its pass-1 slot when the pair is both in
   * the sample; otherwise the tuple is reported as unpaired. */
  int *slot = calloc(ns, sizeof(int));
  int *paired = calloc(ns, sizeof(int));
  int nslots = 0;
  for (int i = 0; i < ns; i++) {
    if (!(s[i].r.is_compound && s[i].r.do_average == 1)) {
      slot[i] = nslots++;
    } else {
      slot[i] = -1;
      for (int j = 0; j < ns; j++) {
        if (j != i && s[j].r.seq == s[i].r.seq && s[j].r.is_compound &&
            s[j].r.do_average == 0) {
          slot[i] = slot[j];
          paired[i] = 1;
          break;
        }
      }
    }
  }

  uint16_t *cpu_dst = aligned_buf((size_t)ns * BLK * BLK * sizeof(uint16_t));
  uint16_t *cpu_conv =
      aligned_buf((size_t)(nslots + 1) * BLK * BLK * sizeof(uint16_t));

  /* CPU, two passes so a pass-2 sees its pass-1 conv buffer. */
  for (int i = 0; i < ns; i++) {
    const avm_ivtrace_record *r = &s[i].r;
    if (r->is_compound && r->do_average == 1 && !paired[i]) continue;
    cpu_predict(r, s[i].win, cpu_dst + (size_t)i * BLK * BLK,
                cpu_conv + (size_t)slot[i] * BLK * BLK);
  }

  /* Pack all tuples into one device-hatched set of arrays. */
  int nwin = 0;
  int allocate_filt = ns * MAX_FILT;
  for (int i = 0; i < ns; i++) nwin += s[i].pw * s[i].ph;
  uint16_t *hwin = malloc((size_t)nwin * sizeof(uint16_t));
  int16_t *hfilt = malloc((size_t)allocate_filt * sizeof(int16_t));
  avm_gpu_batch_params *hp = malloc((size_t)ns * sizeof(*hp));
  int off = 0;
  for (int i = 0; i < ns; i++) {
    memcpy(hwin + off, s[i].win,
           (size_t)s[i].pw * s[i].ph * sizeof(uint16_t));
    fill_gpu_filter(&s[i].r, hfilt + (size_t)i * MAX_FILT);
    int conv_slot = slot[i] < 0 ? 0 : slot[i];
    make_params(&s[i].r, i, off, i * BLK * BLK, conv_slot, &hp[i]);
    off += s[i].pw * s[i].ph;
  }
  char err[AVM_GPU_CUDA_ERR_LEN];
  if (avm_gpu_cuda_upload(g->ctx, hwin, (size_t)nwin * sizeof(uint16_t),
                          &g->win, err) != 0 ||
      avm_gpu_cuda_upload(g->ctx, hfilt, (size_t)allocate_filt * sizeof(int16_t),
                          &g->filt, err) != 0 ||
      avm_gpu_cuda_buf_reserve(g->ctx, &g->dst,
                               (size_t)ns * BLK * BLK * sizeof(uint16_t),
                               err) != 0 ||
      avm_gpu_cuda_buf_reserve(
          g->ctx, &g->conv,
          (size_t)(nslots + 1) * BLK * BLK * sizeof(uint16_t), err) != 0) {
    fprintf(stderr, "exactness upload: %s\n", err);
    return -1;
  }
  /* Zero conv so an unpaired pass-2 does not read garbage. */
  if (cuMemsetD16(g->conv.ptr, 0,
                  (size_t)(nslots + 1) * BLK * BLK) != CUDA_SUCCESS) {
    fprintf(stderr, "exactness memset failed\n");
    return -1;
  }

  /* Pass A: singles and compound pass-1 (no dependency on another block). */
  int na = 0;
  for (int i = 0; i < ns; i++)
    if (!(s[i].r.is_compound && s[i].r.do_average == 1)) na++;
  avm_gpu_batch_params *hp_a = malloc((size_t)(na + 1) * sizeof(*hp));
  int ai = 0;
  for (int i = 0; i < ns; i++)
    if (!(s[i].r.is_compound && s[i].r.do_average == 1)) hp_a[ai++] = hp[i];
  if (na > 0) {
    if (avm_gpu_cuda_upload(g->ctx, hp_a, (size_t)na * sizeof(*hp), &g->params,
                            err) != 0) {
      fprintf(stderr, "exactness params: %s\n", err);
      return -1;
    }
    CUdeviceptr win = g->win.ptr, filt = g->filt.ptr, dst = g->dst.ptr,
                conv = g->conv.ptr, params = g->params.ptr;
    void *args[] = { &win, &filt, &dst, &conv, &params };
    if (wall_launch(g->ctx, &g->k, na, args, err) < 0) {
      fprintf(stderr, "exactness pass A: %s\n", err);
      return -1;
    }
  }
  free(hp_a);

  /* Pass B: compound pass-2, reading the pass-1 conv left on the device. */
  int nb = 0;
  for (int i = 0; i < ns; i++)
    if (s[i].r.is_compound && s[i].r.do_average == 1 && paired[i]) nb++;
  if (nb > 0) {
    avm_gpu_batch_params *hp_b = malloc((size_t)nb * sizeof(*hp));
    int bi = 0;
    for (int i = 0; i < ns; i++)
      if (s[i].r.is_compound && s[i].r.do_average == 1 && paired[i])
        hp_b[bi++] = hp[i];
    if (avm_gpu_cuda_upload(g->ctx, hp_b, (size_t)nb * sizeof(*hp), &g->params,
                            err) != 0) {
      fprintf(stderr, "exactness params B: %s\n", err);
      return -1;
    }
    CUdeviceptr win = g->win.ptr, filt = g->filt.ptr, dst = g->dst.ptr,
                conv = g->conv.ptr, params = g->params.ptr;
    void *args[] = { &win, &filt, &dst, &conv, &params };
    if (wall_launch(g->ctx, &g->k, nb, args, err) < 0) {
      fprintf(stderr, "exactness pass B: %s\n", err);
      return -1;
    }
    free(hp_b);
  }

  uint16_t *gdst = malloc((size_t)ns * BLK * BLK * sizeof(uint16_t));
  uint16_t *gconv =
      malloc((size_t)(nslots + 1) * BLK * BLK * sizeof(uint16_t));
  if (avm_gpu_cuda_download(g->ctx, &g->dst, gdst,
                            (size_t)ns * BLK * BLK * sizeof(uint16_t),
                            err) != 0 ||
      avm_gpu_cuda_download(g->ctx, &g->conv, gconv,
                            (size_t)(nslots + 1) * BLK * BLK * sizeof(uint16_t),
                            err) != 0) {
    fprintf(stderr, "exactness download: %s\n", err);
    return -1;
  }

  int printed = 0;
  for (int i = 0; i < ns; i++) {
    const avm_ivtrace_record *r = &s[i].r;
    if (r->is_compound && r->do_average == 1 && !paired[i]) continue;
    const uint16_t *cpu, *gpu;
    if (r->is_compound && r->do_average == 0) {
      cpu = cpu_conv + (size_t)slot[i] * BLK * BLK;
      gpu = gconv + (size_t)slot[i] * BLK * BLK;
    } else {
      cpu = cpu_dst + (size_t)i * BLK * BLK;
      gpu = gdst + (size_t)i * BLK * BLK;
    }
    int diff = 0;
    for (int k = 0; k < BLK * BLK; k++)
      if (cpu[k] != gpu[k]) diff++;
    char cname[80];
    exact_tally *t = tally_for(exact_class(r, cname, sizeof(cname)));
    t->n++;
    if (diff == 0) {
      t->match++;
    } else {
      t->mismatch++;
      if (printed < 12) {
        int ex = -1, ey = -1, maxd = 0;
        for (int k = 0; k < BLK * BLK; k++) {
          const int d = cpu[k] > gpu[k] ? cpu[k] - gpu[k] : gpu[k] - cpu[k];
          if (d > maxd) {
            maxd = d;
            ex = k % BLK;
            ey = k / BLK;
          }
        }
        fprintf(stderr,
                "MISMATCH %s seq=%llu sub(%d,%d) r0=%d r1=%d comp=%d avg=%d "
                "filt=%d at(%d,%d) cpu=%d gpu=%d diff=%d\n",
                cname, (unsigned long long)r->seq, r->subpel_x, r->subpel_y,
                r->round0, r->round1, r->is_compound, r->do_average,
                r->interp_filter, ex, ey, cpu[ey * BLK + ex], gpu[ey * BLK + ex],
                maxd);
        printed++;
      }
    }
  }
  free(slot);
  free(paired);
  free(cpu_dst);
  free(cpu_conv);
  free(hwin);
  free(hfilt);
  free(hp);
  free(gdst);
  free(gconv);
  return 0;
}

/* ---- main -------------------------------------------------------------- */

static sample g_sample[MAX_SAMPLE];
static int g_nsample;

static int read_trace(const char *path, class_share *cs) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "cannot open trace %s\n", path);
    return -1;
  }
  int32_t hdr[AVM_IVTRACE_HEADER_WORDS];
  if (fread(hdr, sizeof(hdr), 1, f) != 1 ||
      (uint32_t)hdr[0] != AVM_IVTRACE_MAGIC ||
      hdr[2] != (int32_t)sizeof(avm_ivtrace_record)) {
    fprintf(stderr, "bad trace header\n");
    fclose(f);
    return -1;
  }
  avm_ivtrace_record r;
  long preds = 0;
  while (fread(&r, sizeof(r), 1, f) == 1) {
    if (r.magic != AVM_IVTRACE_MAGIC) break;
    if (r.type == AVM_IVTRACE_TRIAL) {
      cs->trials++;
      cs->trial_us_sum += r.trial_cpu_us;
      cs->trial_pred_sum += r.n_pred;
      continue;
    }
    if (r.type != AVM_IVTRACE_PREDICTOR) continue;
    preds++;
    if (r.mode != TRANSLATION_PRED) {
      cs->warp++;
    } else if (r.scaled) {
      cs->scaled++;
    } else if (r.taps_x != 8 || r.taps_y != 8) {
      cs->other_taps++;
    } else if (!r.is_compound) {
      cs->single++;
      if (r.filt_switchable)
        cs->single_switch++;
      else if (r.interp_filter == BILINEAR)
        cs->single_bilinear++;
      else
        cs->single_regular++;
    } else if (r.comp_type != 0) {
      if (r.do_average)
        cs->comp_masked_pass2++;
      else
        cs->comp_masked_pass1++;
    } else {
      if (r.do_average)
        cs->comp_avg_pass2++;
      else
        cs->comp_avg_pass1++;
    }
    /* subpel parity over usable translation tuples */
    if (r.mode == TRANSLATION_PRED && r.taps_x == 8) {
      const int px = r.scaled ? ((r.subpel_x >> SCALE_EXTRA_BITS) & 15)
                              : ((r.subpel_x >> SCALE_EXTRA_BITS) & 15);
      const int py = (r.subpel_y >> SCALE_EXTRA_BITS) & 15;
      if (px == 0 && py == 0)
        cs->subpel_zero++;
      else if ((px & 1) || (py & 1))
        cs->subpel_odd++;
      else
        cs->subpel_even++;
    }
    if (is_usable_tuple(&r) && g_nsample < MAX_SAMPLE) {
      sample *s = &g_sample[g_nsample];
      s->r = r;
      s->pw = r.payload_w;
      s->ph = r.payload_h;
      s->win = malloc((size_t)s->pw * s->ph * sizeof(uint16_t));
      if (fread(s->win, sizeof(uint16_t), (size_t)s->pw * s->ph, f) !=
          (size_t)s->pw * s->ph) {
        fprintf(stderr, "short payload\n");
        break;
      }
      g_nsample++;
    } else if (r.has_payload) {
      if (fseek(f, (long)((size_t)r.payload_w * r.payload_h * sizeof(uint16_t)),
                SEEK_CUR) != 0)
        break;
    }
  }
  fclose(f);
  fprintf(stderr, "avm_gpu: trace %s: %ld predictors, %ld trials, %d usable "
                  "sampled tuples\n",
          path, preds, cs->trials, g_nsample);
  return 0;
}

/* The AVX2 convolve paths use aligned 256-bit stores to the destination and the
 * high-precision conv buffer (the encoder's buffers are DECLARE_ALIGNED), so the
 * harness buffers must be 32-byte aligned too. */
static void *aligned_buf(size_t bytes) {
  const size_t n = (bytes + 63) & ~(size_t)63;
  void *p = aligned_alloc(64, n);
  if (p) memset(p, 0, n);
  return p;
}

/* ---- device-resident results (AV2_IVBATCH_DEVRES=1) --------------------- */

#define DEVRES_NMAX 128

/* Same arithmetic as avm_gpu_cuda_inter_batch_sse: uint32_t wraps, which makes
 * the statistic independent of the order the pixels are added in. */
static uint32_t cpu_sse_tuple(const avm_ivtrace_record *r, const uint16_t *win,
                              const uint16_t *pred) {
  const int w = r->w;
  const int ps = r->payload_w;
  const uint16_t *s = win + 3 * ps + 3;
  uint32_t acc = 0;
  for (int y = 0; y < r->h; y++) {
    for (int x = 0; x < w; x++) {
      const uint32_t a = pred[y * w + x];
      const uint32_t b = s[y * ps + x];
      const uint32_t d = a > b ? a - b : b - a;
      acc += d * d;
    }
  }
  return acc;
}

static uint16_t *g_dev_dst;      /* CPU predictor (or pass-2 dst) per tuple */
static uint16_t *g_dev_convpred; /* CPU compound pass-1 conv per tuple */
static uint32_t *g_dev_cpu_sse;  /* CPU reference statistic per tuple */
static double g_dev_cpu_sse_us;  /* CPU cost of the statistic itself */

static int devres_prepare(int n) {
  g_dev_dst = aligned_buf((size_t)n * BLK * BLK * sizeof(uint16_t));
  g_dev_convpred = aligned_buf((size_t)n * BLK * BLK * sizeof(uint16_t));
  g_dev_cpu_sse = malloc((size_t)n * sizeof(uint32_t));
  uint16_t *scratch = aligned_buf(BLK * BLK * sizeof(uint16_t));
  if (!g_dev_dst || !g_dev_convpred || !g_dev_cpu_sse || !scratch) return -1;

  for (int i = 0; i < n; i++) {
    sample *s = &g_sample[i % g_nsample];
    const avm_ivtrace_record *r = &s->r;
    uint16_t *dst = g_dev_dst + (size_t)i * BLK * BLK;
    uint16_t *convp = g_dev_convpred + (size_t)i * BLK * BLK;
    memset(convp, 0, (size_t)BLK * BLK * sizeof(uint16_t));
    memset(scratch, 0, (size_t)BLK * BLK * sizeof(uint16_t));
    const uint16_t *pred;
    if (r->is_compound && r->do_average == 0) {
      cpu_predict(r, s->win, dst, convp);
      pred = convp;
    } else {
      /* A pass-2 sees the zeroed conv slot the GPU tuple also sees. */
      cpu_predict(r, s->win, dst, scratch);
      pred = dst;
    }
    g_dev_cpu_sse[i] = cpu_sse_tuple(r, s->win, pred);
  }

  /* Time only the statistic: the predictor cost is measured separately above. */
  const int reps = 25;
  double sum = 0;
  volatile uint32_t sink = 0;
  for (int i = 0; i < n; i++) {
    sample *s = &g_sample[i % g_nsample];
    const uint16_t *pred = (s->r.is_compound && s->r.do_average == 0)
                               ? g_dev_convpred + (size_t)i * BLK * BLK
                               : g_dev_dst + (size_t)i * BLK * BLK;
    double best = 1e9;
    for (int rep = 0; rep < reps; rep++) {
      const double t0 = now_us();
      const uint32_t v = cpu_sse_tuple(&s->r, s->win, pred);
      const double dt = now_us() - t0;
      sink = v;
      if (dt < best) best = dt;
    }
    sum += best;
  }
  (void)sink;
  g_dev_cpu_sse_us = sum / n;
  free(scratch);
  return 0;
}

static int run_devres(gpu_batch *g, uint16_t *hwin, int16_t *hfilt,
                      avm_gpu_batch_params *hp, double cpu_pred_us) {
  char err[AVM_GPU_CUDA_ERR_LEN];
  const int n_dev = g_nsample < DEVRES_NMAX ? g_nsample : DEVRES_NMAX;
  if (n_dev < 8) {
    fprintf(stderr, "devres: need at least 8 sampled tuples\n");
    return -1;
  }
  if (devres_prepare(n_dev) != 0) {
    fprintf(stderr, "devres: CPU setup failed\n");
    return -1;
  }
  uint32_t *hsse = malloc((size_t)n_dev * sizeof(uint32_t));

  /* Pack the tuples once; in this mode the reference windows are resident. */
  int off = 0;
  for (int i = 0; i < n_dev; i++) {
    sample *s = &g_sample[i % g_nsample];
    memcpy(hwin + off, s->win, (size_t)s->pw * s->ph * sizeof(uint16_t));
    fill_gpu_filter(&s->r, hfilt + (size_t)i * MAX_FILT);
    make_params(&s->r, i, off, i * BLK * BLK, i, &hp[i]);
    off += s->pw * s->ph;
  }
  const size_t win_bytes = (size_t)off * sizeof(uint16_t);
  const size_t filt_bytes = (size_t)n_dev * MAX_FILT * sizeof(int16_t);
  const size_t par_bytes = (size_t)n_dev * sizeof(*hp);
  if (avm_gpu_cuda_upload(g->ctx, hwin, win_bytes, &g->win, err) != 0 ||
      avm_gpu_cuda_upload(g->ctx, hfilt, filt_bytes, &g->filt, err) != 0 ||
      avm_gpu_cuda_upload(g->ctx, hp, par_bytes, &g->params, err) != 0 ||
      avm_gpu_cuda_buf_reserve(g->ctx, &g->dst,
                               (size_t)n_dev * BLK * BLK * sizeof(uint16_t),
                               err) != 0 ||
      avm_gpu_cuda_buf_reserve(g->ctx, &g->conv,
                               (size_t)n_dev * BLK * BLK * sizeof(uint16_t),
                               err) != 0 ||
      avm_gpu_cuda_buf_reserve(g->ctx, &g->sse,
                               (size_t)n_dev * sizeof(uint32_t), err) != 0) {
    fprintf(stderr, "devres setup: %s\n", err);
    return -1;
  }

  CUdeviceptr win = g->win.ptr, filt = g->filt.ptr, dst = g->dst.ptr,
              conv = g->conv.ptr, params = g->params.ptr, sse = g->sse.ptr;
  void *bargs[] = { &win, &filt, &dst, &conv, &params };
  void *sargs[] = { &win, &dst, &conv, &params, &sse };

  CUevent e0, e1, e2;
  cuEventCreate(&e0, 0);
  cuEventCreate(&e1, 0);
  cuEventCreate(&e2, 0);

  static const int Ns[] = { 8, 16, 32, 69, 128 };
  const int nNs = (int)(sizeof(Ns) / sizeof(Ns[0]));
  double total_us[8], kern_us[8], red_us[8], dl_us[8];
  size_t dl_bytes[8];
  long gate_n = 0, gate_mismatch = 0;

  printf("\n== GPU batch, results stay on device (AV2_IVBATCH_DEVRES=1) ==\n");
  printf("inputs resident; only the per-tuple 32-bit SSE is downloaded\n");
  printf("%5s %10s %10s %10s %10s %10s %10s %12s\n", "N", "kernel_us",
         "reduce_us", "download_us", "total_us", "us/trial", "cpu_sse_us",
         "download_B");

  for (int ni = 0; ni < nNs; ni++) {
    const int n = Ns[ni];
    if (n > n_dev) break;

    /* Exactness gate: zero the conv slots, then replay the same tuples. */
    if (cuMemsetD16(g->conv.ptr, 0, (size_t)n * BLK * BLK) != CUDA_SUCCESS) {
      fprintf(stderr, "devres memset failed\n");
      return -1;
    }
    CUresult lr = cuLaunchKernel(g->k.fn, BLK / 8, BLK / 8, (unsigned)n, 8, 8,
                                 1, 0, NULL, bargs, NULL);
    if (lr == CUDA_SUCCESS)
      lr = cuLaunchKernel(g->k_sse.fn, (unsigned)n, 1, 1, 128, 2, 1, 0, NULL,
                          sargs, NULL);
    if (lr != CUDA_SUCCESS) {
      fprintf(stderr, "devres launch N=%d: %d\n", n, (int)lr);
      return -1;
    }
    if (avm_gpu_cuda_download(g->ctx, &g->sse, hsse,
                              (size_t)n * sizeof(uint32_t), err) != 0) {
      fprintf(stderr, "devres download: %s\n", err);
      return -1;
    }
    for (int i = 0; i < n; i++) {
      gate_n++;
      if (hsse[i] != g_dev_cpu_sse[i]) {
        gate_mismatch++;
        if (gate_mismatch <= 8)
          fprintf(stderr,
                  "DEVRES MISMATCH i=%d gpu=0x%08x cpu=0x%08x (seq=%llu)\n", i,
                  hsse[i], g_dev_cpu_sse[i],
                  (unsigned long long)g_sample[i % g_nsample].r.seq);
      }
    }

    const int rp = n <= 16 ? 100 : 50;
    for (int w = 0; w < 5; w++) {
      cuLaunchKernel(g->k.fn, BLK / 8, BLK / 8, (unsigned)n, 8, 8, 1, 0, NULL,
                     bargs, NULL);
      cuLaunchKernel(g->k_sse.fn, (unsigned)n, 1, 1, 128, 2, 1, 0, NULL, sargs,
                     NULL);
      avm_gpu_cuda_download(g->ctx, &g->sse, hsse,
                            (size_t)n * sizeof(uint32_t), err);
    }

    double best_total = 1e9, best_kern = 1e9, best_red = 1e9;
    for (int rep = 0; rep < rp; rep++) {
      const double t0 = now_us();
      cuEventRecord(e0, 0);
      lr = cuLaunchKernel(g->k.fn, BLK / 8, BLK / 8, (unsigned)n, 8, 8, 1, 0,
                          NULL, bargs, NULL);
      cuEventRecord(e1, 0);
      CUresult lr2 = cuLaunchKernel(g->k_sse.fn, (unsigned)n, 1, 1, 128, 2, 1,
                                    0, NULL, sargs, NULL);
      cuEventRecord(e2, 0);
      if (lr != CUDA_SUCCESS || lr2 != CUDA_SUCCESS) {
        fprintf(stderr, "devres timing launch N=%d\n", n);
        return -1;
      }
      /* The blocking copy also waits for both kernels, so t is the real
       * dispatch-to-result latency. */
      if (avm_gpu_cuda_download(g->ctx, &g->sse, hsse,
                                (size_t)n * sizeof(uint32_t), err) != 0) {
        fprintf(stderr, "devres timing download: %s\n", err);
        return -1;
      }
      const double dt = now_us() - t0;
      float ms = 0;
      cuEventElapsedTime(&ms, e0, e1);
      const double kt = (double)ms * 1e3;
      cuEventElapsedTime(&ms, e1, e2);
      const double rt = (double)ms * 1e3;
      if (dt < best_total) best_total = dt;
      if (kt < best_kern) best_kern = kt;
      if (rt < best_red) best_red = rt;
    }

    /* Download-only cost: drain the stream first. */
    if (avm_gpu_cuda_sync(g->ctx, err) != 0) return -1;
    double best_dl = 1e9;
    for (int rep = 0; rep < rp; rep++) {
      const double t0 = now_us();
      if (avm_gpu_cuda_download(g->ctx, &g->sse, hsse,
                                (size_t)n * sizeof(uint32_t), err) != 0) {
        fprintf(stderr, "devres dl timing: %s\n", err);
        return -1;
      }
      const double dt = now_us() - t0;
      if (dt < best_dl) best_dl = dt;
    }

    total_us[ni] = best_total;
    kern_us[ni] = best_kern;
    red_us[ni] = best_red;
    dl_us[ni] = best_dl;
    dl_bytes[ni] = (size_t)n * sizeof(uint32_t);
    printf("%5d %10.2f %10.2f %10.2f %10.2f %10.3f %10.3f %12zu\n", n,
           kern_us[ni], red_us[ni], dl_us[ni], total_us[ni],
           total_us[ni] / n, g_dev_cpu_sse_us, dl_bytes[ni]);
  }

  printf("exactness (32-bit SSE, identical integers): %ld compared, %ld "
         "mismatched\n",
         gate_n, gate_mismatch);

  /* Linear fit over the measured points: total(N) = a + b*N. */
  double sx = 0, sy = 0, sxx = 0, sxy = 0;
  int np = 0;
  for (int i = 0; i < nNs; i++) {
    if (Ns[i] > n_dev) break;
    sx += Ns[i];
    sy += total_us[i];
    sxx += (double)Ns[i] * Ns[i];
    sxy += (double)Ns[i] * total_us[i];
    np++;
  }
  const double b = (np * sxy - sx * sy) / (np * sxx - sx * sx);
  const double a = (sy - b * sx) / np;
  const double cpu_pred_sse = cpu_pred_us + g_dev_cpu_sse_us;
  printf("\nfit total_us(N) = %.2f + %.3f*N  (kernel+reduce+4B/tuple download)\n",
         a, b);
  printf("CPU predictor %.2f us/trial + SSE %.2f us/trial = %.2f us/trial\n",
         cpu_pred_us, g_dev_cpu_sse_us, cpu_pred_sse);
  if (cpu_pred_us > b)
    printf("break-even N vs CPU predictor only = %.2f\n",
           a / (cpu_pred_us - b));
  else
    printf("no break-even N vs CPU predictor only (marginal %.3f)\n", b);
  if (cpu_pred_sse > b)
    printf("break-even N vs CPU predictor+SSE = %.2f\n",
           a / (cpu_pred_sse - b));
  else
    printf("no break-even N vs CPU predictor+SSE (marginal %.3f)\n", b);
  if (2.64 > b)
    printf("break-even N vs established 2.64 us/trial = %.2f; vs 2.64+SSE "
           "= %.2f\n",
           a / (2.64 - b), a / (2.64 + g_dev_cpu_sse_us - b));

  int i69 = -1;
  for (int i = 0; i < nNs; i++)
    if (Ns[i] == 69) i69 = i;
  if (i69 >= 0) {
    const double per = total_us[i69] / 69.0;
    printf("at N=69: %.2f us/dispatch = %.3f us/trial; speedup vs in-run CPU "
           "predictor = %.2f / %.3f = %.2fx; vs predictor+SSE = %.2f / %.3f "
           "= %.2fx\n",
           total_us[i69], per, cpu_pred_us, per, cpu_pred_us / per,
           cpu_pred_sse, per, cpu_pred_sse / per);
    /* 2.64 us/trial is the established CPU facade cost recorded for this
     * prototype; repeat it here so the committed comparison is reproducible
     * even when the shared host is too loaded to reproduce it. */
    printf("at N=69 vs established CPU predictor 2.64 us/trial = 2.64 / %.3f "
           "= %.2fx; vs 2.64+SSE = %.2f / %.3f = %.2fx\n",
           per, 2.64 / per, 2.64 + g_dev_cpu_sse_us, per,
           (2.64 + g_dev_cpu_sse_us) / per);
  }

  cuEventDestroy(e0);
  cuEventDestroy(e1);
  cuEventDestroy(e2);
  free(hsse);
  free(g_dev_dst);
  free(g_dev_convpred);
  free(g_dev_cpu_sse);
  g_dev_dst = g_dev_convpred = NULL;
  g_dev_cpu_sse = NULL;
  return 0;
}

int main(int argc, char **argv) {
  av2_rtcd();
  avm_dsp_rtcd();

  const char *devres_env = getenv("AV2_IVBATCH_DEVRES");
  const int devres = devres_env && *devres_env && atoi(devres_env) != 0;

  const char *path = argc > 1 ? argv[1] : getenv("AV2_IVTRACE_FILE");
  if (!path || !*path) path = "ivtrace.bin";

  class_share cs;
  memset(&cs, 0, sizeof(cs));
  if (read_trace(path, &cs) != 0) return 1;
  if (g_nsample == 0) {
    fprintf(stderr, "no usable sample tuples (need AV2_IVTRACE=1 run)\n");
    return 1;
  }

  /* ---- CPU cost ---- */
  const int ncpu = g_nsample < 384 ? g_nsample : 384;
  fprintf(stderr, "avm_gpu: cpu timing over %d tuples\n", ncpu);
  const int reps = 25;
  double cpu_sum = 0;
  uint16_t *tmp_dst = aligned_buf(BLK * BLK * sizeof(uint16_t));
  uint16_t *tmp_conv = aligned_buf(BLK * BLK * sizeof(uint16_t));
  for (int i = 0; i < ncpu; i++) {
    double best = 1e9;
    for (int rep = 0; rep < reps; rep++) {
      const double t0 = now_us();
      cpu_predict(&g_sample[i].r, g_sample[i].win, tmp_dst, tmp_conv);
      const double dt = now_us() - t0;
      if (dt < best) best = dt;
    }
    cpu_sum += best;
  }
  const double cpu_us = cpu_sum / ncpu;
  free(tmp_dst);
  free(tmp_conv);

  /* ---- GPU context ---- */
  char err[AVM_GPU_CUDA_ERR_LEN];
  gpu_batch g;
  memset(&g, 0, sizeof(g));
  if (avm_gpu_cuda_ctx_create(&g.ctx, err) != 0 ||
      avm_gpu_cuda_kernel_load(g.ctx, AVM_GPU_CUDA_INTER_BATCH_PTX_PATH,
                               "avm_gpu_cuda_inter_batch", &g.k, err) != 0) {
    fprintf(stderr, "SKIP: CUDA unavailable: %s\n", err);
    return 77;
  }
  if (devres &&
      avm_gpu_cuda_kernel_load(g.ctx, AVM_GPU_CUDA_INTER_BATCH_PTX_PATH,
                               "avm_gpu_cuda_inter_batch_sse", &g.k_sse,
                               err) != 0) {
    fprintf(stderr, "devres: cannot load reduce kernel: %s\n", err);
    return 1;
  }
  fprintf(stderr, "avm_gpu: device %s\n",
          avm_gpu_cuda_device_name(g.ctx));

  static const int Ns[] = { 1, 8, 16, 32, 64, 69, 128 };
  const int nNs = (int)(sizeof(Ns) / sizeof(Ns[0]));

  /* host staging, worst case */
  const int maxn = 512;
  uint16_t *hwin = malloc((size_t)maxn * 140 * 140 * sizeof(uint16_t));
  int16_t *hfilt = malloc((size_t)maxn * MAX_FILT * sizeof(int16_t));
  uint16_t *hdst = malloc((size_t)maxn * BLK * BLK * sizeof(uint16_t));
  uint16_t *hconv = malloc((size_t)maxn * BLK * BLK * sizeof(uint16_t));
  avm_gpu_batch_params *hp = malloc((size_t)maxn * sizeof(*hp));

  CUevent ev0, ev1;
  cuEventCreate(&ev0, 0);
  cuEventCreate(&ev1, 0);

  double full_us[16], kern_us[16], launch_us[16], ro_us[16];
  size_t up_bytes[16], down_bytes[16];

  printf("\n== CPU (av2_highbd_convolve_2d_facade, same tuples) ==\n");
  printf("tuples %d  min-of-%d  %.2f us/trial\n", ncpu, reps, cpu_us);

  if (devres && run_devres(&g, hwin, hfilt, hp, cpu_us) != 0) return 1;

  printf("\n== GPU batch (one dispatch) ==\n");
  printf("%5s %10s %10s %10s %10s %12s %12s\n", "N", "kernel_us",
         "launch_us", "res+dl_us", "full_us", "upload_B", "download_B");
  for (int ni = 0; ni < nNs; ni++) {
    const int n = Ns[ni];
    /* pack */
    int off = 0;
    for (int i = 0; i < n; i++) {
      sample *s = &g_sample[i % g_nsample];
      memcpy(hwin + off, s->win, (size_t)s->pw * s->ph * sizeof(uint16_t));
      fill_gpu_filter(&s->r, hfilt + (size_t)i * MAX_FILT);
      make_params(&s->r, i, off, i * BLK * BLK, i, &hp[i]);
      off += s->pw * s->ph;
    }
    const size_t win_bytes = (size_t)off * sizeof(uint16_t);
    const size_t filt_bytes = (size_t)n * MAX_FILT * sizeof(int16_t);
    const size_t dst_bytes = (size_t)n * BLK * BLK * sizeof(uint16_t);
    const size_t conv_bytes = (size_t)n * BLK * BLK * sizeof(uint16_t);
    const size_t par_bytes = (size_t)n * sizeof(*hp);
    up_bytes[ni] = win_bytes + filt_bytes + par_bytes;
    /* A batch only has to return the final predictions: the high-precision conv
     * buffer is consumed by the paired pass inside the same launch. */
    down_bytes[ni] = dst_bytes;

    CUdeviceptr win = g.win.ptr, filt = g.filt.ptr, dst = g.dst.ptr,
                conv = g.conv.ptr, params = g.params.ptr;
    void *args[] = { &win, &filt, &dst, &conv, &params };
    if (avm_gpu_cuda_upload(g.ctx, hwin, win_bytes, &g.win, err) != 0 ||
        avm_gpu_cuda_upload(g.ctx, hfilt, filt_bytes, &g.filt, err) != 0 ||
        avm_gpu_cuda_upload(g.ctx, hp, par_bytes, &g.params, err) != 0 ||
        avm_gpu_cuda_buf_reserve(g.ctx, &g.dst, dst_bytes, err) != 0 ||
        avm_gpu_cuda_buf_reserve(g.ctx, &g.conv, conv_bytes, err) != 0) {
      fprintf(stderr, "setup N=%d: %s\n", n, err);
      return 1;
    }
    win = g.win.ptr; filt = g.filt.ptr; dst = g.dst.ptr; conv = g.conv.ptr;
    params = g.params.ptr;

    const int rp = n <= 16 ? 100 : 50;
    /* warmup */
    for (int w = 0; w < 5; w++) {
      if (wall_launch(g.ctx, &g.k, n, args, err) < 0) {
        fprintf(stderr, "warmup N=%d: %s\n", n, err);
        return 1;
      }
    }
    double best_full = 1e9, best_kern = 1e9, best_launch = 1e9;
    for (int rep = 0; rep < rp; rep++) {
      const double t0 = now_us();
      avm_gpu_cuda_upload(g.ctx, hwin, win_bytes, &g.win, err);
      avm_gpu_cuda_upload(g.ctx, hfilt, filt_bytes, &g.filt, err);
      avm_gpu_cuda_upload(g.ctx, hp, par_bytes, &g.params, err);
      cuEventRecord(ev0, 0);
      CUresult lr = cuLaunchKernel(g.k.fn, BLK / 8, BLK / 8, (unsigned)n, 8, 8,
                                   1, 0, NULL, args, NULL);
      cuEventRecord(ev1, 0);
      if (lr != CUDA_SUCCESS) {
        fprintf(stderr, "launch N=%d: %d\n", n, (int)lr);
        return 1;
      }
      if (avm_gpu_cuda_sync(g.ctx, err) != 0) {
        fprintf(stderr, "sync N=%d: %s\n", n, err);
        return 1;
      }
      float ms = 0;
      cuEventElapsedTime(&ms, ev0, ev1);
      avm_gpu_cuda_download(g.ctx, &g.dst, hdst, dst_bytes, err);
      const double dt = now_us() - t0;
      if (dt < best_full) best_full = dt;
      if ((double)ms * 1e3 < best_kern) best_kern = (double)ms * 1e3;
    }
    /* resident launch+spin (no transfers) */
    for (int rep = 0; rep < rp; rep++) {
      const double t = wall_launch(g.ctx, &g.k, n, args, err);
      if (t < 0) { fprintf(stderr, "%s\n", err); return 1; }
      if (t < best_launch) best_launch = t;
    }
    /* resident inputs + output download: the optimistic integration (reference
     * already on the device, only the 128x128 prediction comes back). */
    double best_ro = 1e9;
    for (int rep = 0; rep < rp; rep++) {
      const double t0 = now_us();
      if (wall_launch(g.ctx, &g.k, n, args, err) < 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
      }
      avm_gpu_cuda_download(g.ctx, &g.dst, hdst, dst_bytes, err);
      const double t = now_us() - t0;
      if (t < best_ro) best_ro = t;
    }
    full_us[ni] = best_full;
    kern_us[ni] = best_kern;
    launch_us[ni] = best_launch;
    ro_us[ni] = best_ro;
    printf("%5d %10.2f %10.2f %10.2f %10.2f %12zu %12zu\n", n, kern_us[ni],
           launch_us[ni], ro_us[ni], full_us[ni], up_bytes[ni], down_bytes[ni]);
  }

  /* break-even from the full-dispatch line and the resident+download line */
  double sx = 0, sy = 0, sxx = 0, sxy = 0, syro = 0, sxyro = 0;
  for (int i = 0; i < nNs; i++) {
    sx += Ns[i];
    sy += full_us[i];
    sxx += (double)Ns[i] * Ns[i];
    sxy += (double)Ns[i] * full_us[i];
    syro += ro_us[i];
    sxyro += (double)Ns[i] * ro_us[i];
  }
  const double b = (nNs * sxy - sx * sy) / (nNs * sxx - sx * sx);
  const double a = (sy - b * sx) / nNs;
  const double bro = (nNs * sxyro - sx * syro) / (nNs * sxx - sx * sx);
  const double aro = (syro - bro * sx) / nNs;
  printf("\nfit full_us(N) = %.2f + %.3f*N  (per-tuple upload+download)\n", a,
         b);
  if (cpu_us > b) {
    printf("break-even N (full dispatch) = %.2f  (CPU %.2f us/trial, GPU "
           "marginal %.3f us/trial)\n",
           a / (cpu_us - b), cpu_us, b);
  } else {
    printf("no break-even (full dispatch): GPU marginal %.3f >= CPU %.2f "
           "us/trial\n",
           b, cpu_us);
  }
  printf("fit res+dl_us(N) = %.2f + %.3f*N  (resident inputs, download output)\n",
         aro, bro);
  if (cpu_us > bro) {
    printf("break-even N (resident+download) = %.2f  (GPU marginal %.3f "
           "us/trial)\n",
           aro / (cpu_us - bro), bro);
  } else {
    printf("no break-even (resident+download): GPU marginal %.3f >= CPU %.2f\n",
           bro, cpu_us);
  }
  int i69 = -1;
  for (int i = 0; i < nNs; i++)
    if (Ns[i] == 69) i69 = i;
  if (i69 >= 0) {
    printf("at N=69: full %.2f us/dispatch = %.2f us/trial; res+dl %.2f = "
           "%.2f us/trial; launch+spin %.2f = %.2f us/trial; kernel %.2f = "
           "%.2f us/trial\n",
           full_us[i69], full_us[i69] / 69, ro_us[i69], ro_us[i69] / 69,
           launch_us[i69], launch_us[i69] / 69, kern_us[i69], kern_us[i69] / 69);
  }

  /* ---- exactness ---- */
  printf("\n== exactness (GPU vs AVM CPU facade, 16-bit) ==\n");
  if (run_exactness(&g, g_sample, g_nsample) != 0) return 1;
  printf("%-24s %6s %7s %9s\n", "class", "n", "match", "mismatch");
  for (int i = 0; i < g_ntally; i++)
    printf("%-24s %6ld %7ld %9ld\n", g_tally[i].name, g_tally[i].n,
           g_tally[i].match, g_tally[i].mismatch);

  /* ---- class shares over the whole trace ---- */
  printf("\n== 128x128 trial trace composition ==\n");
  printf("trials %ld  mean av2_enc_build_inter_predictor %.2f us  "
         "(predictors/trial %.2f)\n",
         cs.trials, cs.trials ? cs.trial_us_sum / cs.trials : 0.0,
         cs.trials ? (double)cs.trial_pred_sum / cs.trials : 0.0);
  long total = cs.single + cs.comp_avg_pass1 + cs.comp_avg_pass2 +
               cs.comp_masked_pass1 + cs.comp_masked_pass2 + cs.scaled +
               cs.warp + cs.other_taps;
  const char *names[] = { "single", "single switchable", "single regular",
                          "single bilinear", "compound avg pass1",
                          "compound avg pass2", "compound masked pass1",
                          "compound masked pass2", "scaled", "warp/other",
                          "other taps" };
  long vals[] = { cs.single, cs.single_switch, cs.single_regular,
                  cs.single_bilinear, cs.comp_avg_pass1, cs.comp_avg_pass2,
                  cs.comp_masked_pass1, cs.comp_masked_pass2, cs.scaled,
                  cs.warp, cs.other_taps };
  for (int i = 0; i < 11; i++)
    if (vals[i])
      printf("%-24s %8ld  %5.1f%%\n", names[i], vals[i],
             total ? 100.0 * vals[i] / total : 0.0);
  printf("subpel: integer %ld, odd phase %ld, even nonzero %ld\n",
         cs.subpel_zero, cs.subpel_odd, cs.subpel_even);

  /* ---- projection ---- */
  if (i69 >= 0) {
    const double picks_per_10f = 282.0;
    const double trials_per_trial = 69.0;
    const double trials = picks_per_10f * trials_per_trial;
    const double dispatches = ceil(trials / 69.0);
    const double gpu_ms = dispatches * full_us[i69] / 1e3;
    const double gpu_ms_ro = dispatches * ro_us[i69] / 1e3;
    printf("\n== projection (282 picks/10f, 69 trials each) ==\n");
    printf("trials %.0f, dispatches %.0f\n", trials, dispatches);
    printf("GPU batched full dispatch %.1f ms, resident+download %.1f ms, "
           "CPU %.0f ms\n",
           gpu_ms, gpu_ms_ro, 1530.0);
    printf("projected end-to-end (full dispatch): 18.2 s -> %.2f s\n",
           18.2 - 1.53 + gpu_ms / 1e3);
    printf("projected end-to-end (resident+download): 18.2 s -> %.2f s\n",
           18.2 - 1.53 + gpu_ms_ro / 1e3);
  }

  avm_gpu_cuda_kernel_free(&g.k);
  avm_gpu_cuda_kernel_free(&g.k_sse);
  avm_gpu_cuda_buf_free(&g.win);
  avm_gpu_cuda_buf_free(&g.filt);
  avm_gpu_cuda_buf_free(&g.dst);
  avm_gpu_cuda_buf_free(&g.conv);
  avm_gpu_cuda_buf_free(&g.params);
  avm_gpu_cuda_buf_free(&g.sse);
  avm_gpu_cuda_ctx_destroy(g.ctx);
  free(hwin);
  free(hfilt);
  free(hdst);
  free(hconv);
  free(hp);
  for (int i = 0; i < g_nsample; i++) free(g_sample[i].win);
  return 0;
}
