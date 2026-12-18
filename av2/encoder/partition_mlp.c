/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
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
#include <stdint.h>
#include <stdlib.h>

#include "av2/encoder/partition_mlp.h"
#include "av2/encoder/partition_mlp_hog_table.h"
#include "av2/encoder/partition_mlp_packed_weights.h"
#include "av2/encoder/partition_mlp_fp16_weights.h"
#include "av2/encoder/partition_mlp_w0_16_weights.h"
#include "av2/encoder/partition_mlp_stack_fp16_weights.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "avm_ports/avm_once.h"

#define PART_MLP_VAR_LUT_SIZE 4096
static float part_mlp_var_lut[PART_MLP_VAR_LUT_SIZE];
static void part_mlp_init_var_lut(void) {
  for (int v = 0; v < PART_MLP_VAR_LUT_SIZE; v++)
    part_mlp_var_lut[v] = logf(1.0f + (float)v) / 12.0f;
}

#define PART_MLP_PI 3.14159265f

/* ------------------------------------------------------------------ */
/* Feature dimensions                                                  */
/* ------------------------------------------------------------------ */
#define PART_MLP_IN_DIM 22
#define PART_MLP_H1_DIM 64
#define PART_MLP_H2_DIM 32
#define PART_MLP_OUT_DIM 4
#define PART_MLP_HOG_BINS 32

/* ------------------------------------------------------------------ */
/* HOG computation (same as partition feature logging)                 */
/* ------------------------------------------------------------------ */
static int hog_bin_atan2(int dx, int dy) {
  float angle = atan2f((float)dy, (float)dx);
  if (angle < 0) angle += PART_MLP_PI;
  int bin = (int)(angle * 32.0f / PART_MLP_PI);
  if (bin >= 32) bin = 31;
  if (bin < 0) bin = 0;
  return bin;
}

/* Returns the same HOG bin as the atan2f expression above without calling
 * atan2f except for the ambiguous ratios marked 255 in the table. */
static int hog_bin(int dx, int dy) {
  if (dy == 0) return dx < 0 ? 31 : 0;
  const int ax = dx < 0 ? -dx : dx;
  const int ay = dy < 0 ? -dy : dy;
  const int swapped = ay > ax;
  const int mn = swapped ? ax : ay;
  const int mx = swapped ? ay : ax;
  const int high = (dx < 0) != (dy < 0);
  if (mn == mx) return high ? 24 : 8;
  const unsigned ratio = ((unsigned)mn << 12) / (unsigned)mx;
  const unsigned j0 = part_mlp_hog_ratio_bin[ratio];
  if (j0 == 255) return hog_bin_atan2(dx, dy);
  const unsigned j = swapped ? 15 - j0 : j0;
  return high ? 31 - (int)j : (int)j;
}

/* Computes the horizontal difference h[c] = s[c+1] - s[c-1] and the
 * vertical sum v[c] = s[c-1] + 2*s[c] + s[c+1] for one row. */
static inline void hog_row_terms(const uint16_t *row, int bw, int *h, int *v) {
  int left = row[0];
  int mid = row[1];
  for (int c = 1; c < bw - 1; c++) {
    const int right = row[c + 1];
    h[c] = right - left;
    v[c] = left + 2 * mid + right;
    left = mid;
    mid = right;
  }
}

#define PART_MLP_HIST_CACHE_SIZE 1024
typedef struct {
  const uint16_t *src;
  int stride, bw, bh;
  unsigned int frame;
  float hist[PART_MLP_HOG_BINS];
  float total;
} PartMlpHistEntry;

static _Thread_local PartMlpHistEntry
    g_mlp_hist_cache[PART_MLP_HIST_CACHE_SIZE];

static inline unsigned int mlp_hist_hash(const uint16_t *src, int stride,
                                         int bw, int bh, unsigned int frame) {
  uint64_t x = (uint64_t)(uintptr_t)src;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x ^= (uint64_t)(unsigned)stride * 0x9e3779b97f4a7c15ULL;
  x ^= (uint64_t)((unsigned)bw << 16 ^ (unsigned)bh) * 0xc2b2ae3d27d4eb4fULL;
  x ^= (uint64_t)frame * 0x165667b19e3779f9ULL;
  x ^= x >> 29;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 32;
  return (unsigned int)x & (PART_MLP_HIST_CACHE_SIZE - 1);
}

static int mlp_hist_lookup(const uint16_t *src, int stride, int bw, int bh,
                           unsigned int frame, float *hist, float *total) {
  const unsigned int h = mlp_hist_hash(src, stride, bw, bh, frame);
  const PartMlpHistEntry *e = &g_mlp_hist_cache[h];
  if (e->src != src || e->stride != stride || e->bw != bw || e->bh != bh ||
      e->frame != frame)
    return 0;
  for (int i = 0; i < PART_MLP_HOG_BINS; i++) hist[i] = e->hist[i];
  *total = e->total;
  return 1;
}

static void mlp_hist_store(const uint16_t *src, int stride, int bw, int bh,
                           unsigned int frame, const float *hist,
                           float total) {
  const unsigned int h = mlp_hist_hash(src, stride, bw, bh, frame);
  PartMlpHistEntry *e = &g_mlp_hist_cache[h];
  e->src = src;
  e->stride = stride;
  e->bw = bw;
  e->bh = bh;
  e->frame = frame;
  for (int i = 0; i < PART_MLP_HOG_BINS; i++) e->hist[i] = hist[i];
  e->total = total;
}

static inline int block_is_flat(const uint16_t *src, int stride, int bw,
                                int bh) {
  const uint16_t first = src[0];
  for (int r = 0; r < bh; r++) {
    const uint16_t *row = src + r * stride;
    for (int c = 0; c < bw; c++)
      if (row[c] != first) return 0;
  }
  return 1;
}

static inline void hog_add_grad(int dx, int dy, float *hog, float *total) {
  if (dx == 0 && dy == 0) return;
  const int mag = abs(dx) + abs(dy);
  *total += mag;
  if (dx == 0) {
    hog[0] += mag / 2.0f;
    hog[31] += mag / 2.0f;
  } else {
    hog[hog_bin(dx, dy)] += mag;
  }
}

static inline void hog_add_pixel(const uint16_t *src, int stride, int r, int c,
                                 float *hog, float *total) {
  const int idx = r * stride + c;
  const int dx = (int)src[idx + 1 - stride] + 2 * (int)src[idx + 1] +
                 (int)src[idx + 1 + stride] - (int)src[idx - 1 - stride] -
                 2 * (int)src[idx - 1] - (int)src[idx - 1 + stride];
  const int dy = (int)src[idx + stride - 1] + 2 * (int)src[idx + stride] +
                 (int)src[idx + stride + 1] - (int)src[idx - stride - 1] -
                 2 * (int)src[idx - stride] - (int)src[idx - stride + 1];
  hog_add_grad(dx, dy, hog, total);
}

/* Full rolling-row HOG accumulation (used for refinement and strips). */
static float compute_hog_raw_full(const uint16_t *src, int stride, int bw,
                                  int bh, float *hog) {
  float hog_total = 0.1f;
  for (int i = 0; i < PART_MLP_HOG_BINS; i++) hog[i] = 0.0f;
  if (bw <= 2 || bh <= 2) return hog_total;
  if (block_is_flat(src, stride, bw, bh)) return hog_total;

  int h0[256], h1[256], h2[256];
  int v0[256], v1[256], v2[256];
  int *hp = h0, *hc = h1, *hn = h2;
  int *vp = v0, *vc = v1, *vn = v2;
  const uint16_t *row = src;
  hog_row_terms(row, bw, hp, vp);
  hog_row_terms(row + stride, bw, hc, vc);
  for (int r = 1; r < bh - 1; r++) {
    row += stride;
    hog_row_terms(row + stride, bw, hn, vn);
    for (int c = 1; c < bw - 1; c++) {
      const int dx = hp[c] + 2 * hc[c] + hn[c];
      const int dy = vn[c] - vp[c];
      if (dx == 0 && dy == 0) continue;
      const int mag = abs(dx) + abs(dy);
      hog_total += mag;
      if (dx == 0) {
        hog[0] += mag / 2.0f;
        hog[31] += mag / 2.0f;
      } else {
        hog[hog_bin(dx, dy)] += mag;
      }
    }
    int *th = hp;
    hp = hc;
    hc = hn;
    hn = th;
    int *tv = vp;
    vp = vc;
    vc = vn;
    vn = tv;
  }
  return hog_total;
}

/* Subsampled HOG for leaf blocks: one pixel per 2x2 cell, magnitude x4. */
static float compute_hog_raw_subsample(const uint16_t *src, int stride, int bw,
                                       int bh, float *hog) {
  float hog_total = 0.1f;
  for (int i = 0; i < PART_MLP_HOG_BINS; i++) hog[i] = 0.0f;
  if (bw <= 2 || bh <= 2) return hog_total;
  if (block_is_flat(src, stride, bw, bh)) return hog_total;
  int cr = 0;
  for (int r0 = 1; r0 < bh - 1; r0 += 2, cr++) {
    int cc = 0;
    for (int c0 = 1; c0 < bw - 1; c0 += 2, cc++) {
      const int phase = (cr * 2 + cc) & 3;
      int r = r0 + (phase >> 1);
      int c = c0 + (phase & 1);
      if (r >= bh - 1) r = r0;
      if (c >= bw - 1) c = c0;
      const int idx = r * stride + c;
      const int dx = (int)src[idx + 1 - stride] + 2 * (int)src[idx + 1] +
                     (int)src[idx + 1 + stride] -
                     (int)src[idx - 1 - stride] - 2 * (int)src[idx - 1] -
                     (int)src[idx - 1 + stride];
      const int dy = (int)src[idx + stride - 1] + 2 * (int)src[idx + stride] +
                     (int)src[idx + stride + 1] -
                     (int)src[idx - stride - 1] -
                     2 * (int)src[idx - stride] -
                     (int)src[idx - stride + 1];
      if (dx == 0 && dy == 0) continue;
      const int mag = 4 * (abs(dx) + abs(dy));
      hog_total += mag;
      if (dx == 0) {
        hog[0] += mag / 2.0f;
        hog[31] += mag / 2.0f;
      } else {
        hog[hog_bin(dx, dy)] += mag;
      }
    }
  }
  return hog_total;
}

static void hog_merge16(const float *hog32, float *input) {
  for (int i = 0; i < 16; i++) input[i] = hog32[2 * i] + hog32[2 * i + 1];
}

static void compute_hog32_exact(const uint16_t *src, int stride, int bw, int bh,
                                float *hog) {
  const float total = compute_hog_raw_full(src, stride, bw, bh, hog);
  for (int i = 0; i < PART_MLP_HOG_BINS; i++) hog[i] /= total;
}

static void compute_hog32(const uint16_t *src, int stride, int bw, int bh,
                          unsigned int frame, float *hog) {
  float raw[PART_MLP_HOG_BINS];
  float total;
  int combined = 0;
  if (bw >= 64 && bh >= 64 && (bw & 1) == 0 && (bh & 1) == 0) {
    const int cw = bw >> 1;
    const int ch = bh >> 1;
    const uint16_t *s0 = src;
    const uint16_t *s1 = src + cw;
    const uint16_t *s2 = src + ch * stride;
    const uint16_t *s3 = s2 + cw;
    float h0[PART_MLP_HOG_BINS], h1[PART_MLP_HOG_BINS];
    float h2[PART_MLP_HOG_BINS], h3[PART_MLP_HOG_BINS];
    float t0, t1, t2, t3;
    if (mlp_hist_lookup(s0, stride, cw, ch, frame, h0, &t0) &&
        mlp_hist_lookup(s1, stride, cw, ch, frame, h1, &t1) &&
        mlp_hist_lookup(s2, stride, cw, ch, frame, h2, &t2) &&
        mlp_hist_lookup(s3, stride, cw, ch, frame, h3, &t3)) {
      total = 0.1f + (t0 - 0.1f) + (t1 - 0.1f) + (t2 - 0.1f) + (t3 - 0.1f);
      for (int i = 0; i < PART_MLP_HOG_BINS; i++)
        raw[i] = h0[i] + h1[i] + h2[i] + h3[i];
      for (int r = ch - 1; r <= ch; r++) {
        if (r < 1 || r > bh - 2) continue;
        for (int c = 1; c < bw - 1; c++)
          hog_add_pixel(src, stride, r, c, raw, &total);
      }
      for (int c = cw - 1; c <= cw; c++) {
        if (c < 1 || c > bw - 2) continue;
        for (int r = 1; r < bh - 1; r++) {
          if (r == ch - 1 || r == ch) continue;
          hog_add_pixel(src, stride, r, c, raw, &total);
        }
      }
      combined = 1;
    }
  }
  if (!combined) total = compute_hog_raw_subsample(src, stride, bw, bh, raw);
  mlp_hist_store(src, stride, bw, bh, frame, raw, total);
  for (int i = 0; i < PART_MLP_HOG_BINS; i++) hog[i] = raw[i] / total;
}

/* ------------------------------------------------------------------ */
/* FC layer: out = ReLU(W @ in + b)                                    */
/* Weights are packed input-major in groups of four outputs: for each  */
/* group g and input j, w[((g * in_dim) + j) * 4 + k] is the weight    */
/* from input j to output g * 4 + k. Each output lane keeps the scalar */
/* reference's sequential accumulation order (ascending j) and fused   */
/* multiply-add contraction.                                           */
/* ------------------------------------------------------------------ */
static void fc_relu(const float *w, const float *b, const float *in, float *out,
                    int in_dim, int out_dim) {
  int i = 0;
  for (; i + 8 <= out_dim; i += 8) {
    const float *wp0 = w + (size_t)(i >> 2) * (size_t)in_dim * 4;
    const float *wp1 = wp0 + (size_t)in_dim * 4;
    float a0 = b[i], a1 = b[i + 1], a2 = b[i + 2], a3 = b[i + 3];
    float c0 = b[i + 4], c1 = b[i + 5], c2 = b[i + 6], c3 = b[i + 7];
    for (int j = 0; j < in_dim; j++) {
      const float x = in[j];
      a0 = fmaf(x, wp0[0], a0);
      a1 = fmaf(x, wp0[1], a1);
      a2 = fmaf(x, wp0[2], a2);
      a3 = fmaf(x, wp0[3], a3);
      c0 = fmaf(x, wp1[0], c0);
      c1 = fmaf(x, wp1[1], c1);
      c2 = fmaf(x, wp1[2], c2);
      c3 = fmaf(x, wp1[3], c3);
      wp0 += 4;
      wp1 += 4;
    }
    out[i] = a0 > 0.0f ? a0 : 0.0f;
    out[i + 1] = a1 > 0.0f ? a1 : 0.0f;
    out[i + 2] = a2 > 0.0f ? a2 : 0.0f;
    out[i + 3] = a3 > 0.0f ? a3 : 0.0f;
    out[i + 4] = c0 > 0.0f ? c0 : 0.0f;
    out[i + 5] = c1 > 0.0f ? c1 : 0.0f;
    out[i + 6] = c2 > 0.0f ? c2 : 0.0f;
    out[i + 7] = c3 > 0.0f ? c3 : 0.0f;
  }
  for (; i < out_dim; i += 4) {
    const float *wp = w + (size_t)(i >> 2) * (size_t)in_dim * 4;
    float a0 = b[i], a1 = b[i + 1], a2 = b[i + 2], a3 = b[i + 3];
    for (int j = 0; j < in_dim; j++) {
      const float x = in[j];
      a0 = fmaf(x, wp[0], a0);
      a1 = fmaf(x, wp[1], a1);
      a2 = fmaf(x, wp[2], a2);
      a3 = fmaf(x, wp[3], a3);
      wp += 4;
    }
    out[i] = a0 > 0.0f ? a0 : 0.0f;
    out[i + 1] = a1 > 0.0f ? a1 : 0.0f;
    out[i + 2] = a2 > 0.0f ? a2 : 0.0f;
    out[i + 3] = a3 > 0.0f ? a3 : 0.0f;
  }
}

static void fc(const float *w, const float *b, const float *in, float *out,
               int in_dim, int out_dim) {
  for (int i = 0; i < out_dim; i += 4) {
    const float *wp = w + (size_t)(i >> 2) * (size_t)in_dim * 4;
    float a0 = b[i], a1 = b[i + 1], a2 = b[i + 2], a3 = b[i + 3];
    for (int j = 0; j < in_dim; j++) {
      const float x = in[j];
      a0 = fmaf(x, wp[0], a0);
      a1 = fmaf(x, wp[1], a1);
      a2 = fmaf(x, wp[2], a2);
      a3 = fmaf(x, wp[3], a3);
      wp += 4;
    }
    out[i] = a0;
    out[i + 1] = a1;
    out[i + 2] = a2;
    out[i + 3] = a3;
  }
}

/* ------------------------------------------------------------------ */
/* Forward pass                                                         */
/* ------------------------------------------------------------------ */
static int forward(const float *w0, const float *b0, const float *w2,
                   const float *b2, const float *w4, const float *b4,
                   const float *input, float *logits_out) {
  float h1[PART_MLP_H1_DIM];
  float h2[PART_MLP_H2_DIM];

  fc_relu(w0, b0, input, h1, PART_MLP_IN_DIM, PART_MLP_H1_DIM);
  fc_relu(w2, b2, h1, h2, PART_MLP_H1_DIM, PART_MLP_H2_DIM);
  fc(w4, b4, h2, logits_out, PART_MLP_H2_DIM, PART_MLP_OUT_DIM);

  int best = 0;
  for (int i = 1; i < PART_MLP_OUT_DIM; i++)
    if (logits_out[i] > logits_out[best]) best = i;
  return best;
}

/* Shallow confidence tree trained on scalar features only.  A leaf is
 * accepted only when it is pure across the calibration set; pure no-prune
 * leaves skip HOG and inference, and every other leaf runs the full model. */
static int part_mlp_tree_skip(int bsize, int qindex, int above_part,
                              int left_part, int is_intra,
                              unsigned int source_var, int64_t none_rd_val,
                              int bw, int bh) {
  (void)qindex;
  (void)above_part;
  (void)left_part;
  (void)is_intra;
  (void)bw;
  (void)bh;
  if (none_rd_val <= 62341680LL) return 1;
  if (source_var > 122U &&
      (none_rd_val > 1672856324LL || bsize > 10))
    return 1;
  return 0;
}

static void fc_relu_fp16(const _Float16 *w, const float *b, const float *in,
                         float *out, int in_dim, int out_dim) {
  for (int i = 0; i < out_dim; i += 4) {
    const _Float16 *wp = w + (size_t)(i >> 2) * (size_t)in_dim * 4;
#if defined(__aarch64__)
    float32x4_t a = vld1q_f32(&b[i]);
    for (int j = 0; j < in_dim; j++) {
      const float32x4_t wv =
          vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)wp));
      a = vfmaq_n_f32(a, wv, in[j]);
      wp += 4;
    }
    vst1q_f32(&out[i], vmaxq_f32(a, vdupq_n_f32(0.0f)));
#else
    float a0 = b[i], a1 = b[i + 1], a2 = b[i + 2], a3 = b[i + 3];
    for (int j = 0; j < in_dim; j++) {
      const float x = in[j];
      a0 = fmaf(x, (float)wp[0], a0); a1 = fmaf(x, (float)wp[1], a1);
      a2 = fmaf(x, (float)wp[2], a2); a3 = fmaf(x, (float)wp[3], a3);
      wp += 4;
    }
    out[i]=a0>0?a0:0; out[i+1]=a1>0?a1:0; out[i+2]=a2>0?a2:0; out[i+3]=a3>0?a3:0;
#endif
  }
}

static int forward_fp16(const _Float16 *w0, const float *b0, const _Float16 *w1,
                        const float *b1, const float *w2, const float *b2,
                        const float *input, float *logits_out) {
  float h1[PART_MLP_H1_DIM], h2[PART_MLP_H2_DIM];
  fc_relu_fp16(w0, b0, input, h1, PART_MLP_IN_DIM, PART_MLP_H1_DIM);
  fc_relu_fp16(w1, b1, h1, h2, PART_MLP_H1_DIM, PART_MLP_H2_DIM);
  fc(w2, b2, h2, logits_out, PART_MLP_H2_DIM, PART_MLP_OUT_DIM);
  int best = 0;
  for (int i = 1; i < PART_MLP_OUT_DIM; i++)
    if (logits_out[i] > logits_out[best]) best = i;
  return best;
}

/* ------------------------------------------------------------------ */
/* Public API                                                           */
/* ------------------------------------------------------------------ */
int av2_partition_mlp_predict(const uint16_t *src, int stride, int bw, int bh,
                              int bsize, int qindex, unsigned int source_var,
                              int64_t none_rd, int above_part, int left_part,
                              int is_intra, unsigned int frame_id,
                              float *logits_out) {
  float input[PART_MLP_IN_DIM];
  const int64_t none_rd_val =
      (none_rd > 0 && none_rd < INT64_MAX) ? none_rd : 0;
  if (part_mlp_tree_skip(bsize, qindex, above_part, left_part, is_intra,
                         source_var, none_rd_val, bw, bh)) {
    for (int i = 0; i < PART_MLP_OUT_DIM; i++) logits_out[i] = 0.0f;
    return PART_MLP_SPLIT;
  }

  /* HOG (32 bins merged into 16 adjacent pairs). */
  float hog32[PART_MLP_HOG_BINS];
  compute_hog32(src, stride, bw, bh, frame_id, hog32);
  hog_merge16(hog32, input);

  /* Scalar features — normalisation must match training */
  if (source_var < PART_MLP_VAR_LUT_SIZE) {
    avm_once(part_mlp_init_var_lut);
    input[16] = part_mlp_var_lut[source_var];
  } else {
    input[16] = logf(1.0f + (float)source_var) / 12.0f;
  }
  input[17] = (float)bsize / 18.0f;
  input[18] = (float)qindex / 255.0f;
  input[19] =
      logf(1.0f + (float)(none_rd > 0 && none_rd < INT64_MAX ? none_rd : 0)) /
      30.0f;
  input[20] = ((float)above_part + 1.0f) / 10.0f;
  input[21] = ((float)left_part + 1.0f) / 10.0f;

  int pred;
  if (is_intra) {
    pred = forward_fp16(kf_w0_16_f16, kf_b0, kf_w1_f16, kf_b1, kf_w2_p4, kf_b2,
                        input, logits_out);
  } else {
    pred = forward_fp16(inter_w0_16_f16, inter_b0, inter_w1_f16, inter_b1,
                        inter_w2_p4, inter_b2, input, logits_out);
  }
  float top1 = logits_out[0], top2 = -1e9f;
  for (int i = 1; i < PART_MLP_OUT_DIM; i++) {
    const float v = logits_out[i];
    if (v > top1) { top2 = top1; top1 = v; } else if (v > top2) { top2 = v; }
  }
  if (top1 - top2 < 1.0f) {
    if (is_intra) {
      pred = forward(kf_w0_16_p4, kf_b0, kf_w1_p4, kf_b1, kf_w2_p4, kf_b2, input,
                     logits_out);
    } else {
      pred = forward(inter_w0_16_p4, inter_b0, inter_w1_p4, inter_b1, inter_w2_p4,
                     inter_b2, input, logits_out);
    }
  }
  if (pred == PART_MLP_NONE) {
    float best = -1e9f;
    for (int ci = 1; ci < PART_MLP_OUT_DIM; ci++)
      if (logits_out[ci] > best) best = logits_out[ci];
    const float margin = logits_out[0] - best;
    if (margin > 1.5f && margin < 3.5f) {
      compute_hog32_exact(src, stride, bw, bh, hog32);
      hog_merge16(hog32, input);
      if (is_intra) {
        pred = forward(kf_w0_16_p4, kf_b0, kf_w1_p4, kf_b1, kf_w2_p4, kf_b2, input,
                       logits_out);
      } else {
        pred = forward(inter_w0_16_p4, inter_b0, inter_w1_p4, inter_b1,
                       inter_w2_p4, inter_b2, input, logits_out);
      }
    }
  }
  return pred;
}
