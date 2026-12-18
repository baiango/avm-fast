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

#include <arm_neon.h>
#include <string.h>

#include "config/av2_rtcd.h"
#include "av2/common/restoration.h"
#include "av2/encoder/pickrst.h"

// The filter configurations used by the encoder touch at most 18 distinct
// buffer positions (num_feat is 16 for luma, 18 for chroma), and every
// position receives at most two taps (a symmetric pair).
#define K2_MAX_POS 18
#define K2_MAX_FEAT 18
#define K2_MAX_PAIRS (K2_MAX_FEAT * (K2_MAX_FEAT + 1) / 2)
#define K2_MAX_CLASSES 16
#define K2_MAX_CLASS_CELLS (RESTORATION_WIDTH_MAX / MI_SIZE_LOG2 + 2)

typedef struct {
  int npos;
  int need_luma;
  int nt[K2_MAX_POS];     // number of taps for a buffer position
  int nc[K2_MAX_POS];     // number of (0,0) centre taps for a position
  int off[K2_MAX_POS][2]; // r * stride + c for each tap
  int pl[K2_MAX_POS][2];  // 0: dgd plane, 1: luma plane
} K2Taps;

// Builds the per-position tap table from the filter configuration. Returns 0
// when the configuration does not fit the table (or a position needs more than
// two taps, which the 32-bit accumulator bound relies on), in which case the
// caller falls back to C.
static int k2_build_taps(const WienernsFilterParameters *nsfilter_params,
                         int is_uv, int dgd_stride, int luma_stride,
                         int num_feat, K2Taps *t) {
  const int num_pixels = nsfilter_params->nsfilter_config.num_pixels;
  const int num_pixels2 = nsfilter_params->nsfilter_config.num_pixels2;
  const int end_pixel = is_uv ? num_pixels + num_pixels2 : num_pixels;
  const int(*config)[3] = nsfilter_params->nsfilter_config.config;
  const int(*config2)[3] = is_uv ? nsfilter_params->nsfilter_config.config2
                                 : NULL;

  if (num_feat > K2_MAX_FEAT || num_feat <= 0) return 0;

  memset(t, 0, sizeof(*t));
  for (int k = 0; k < end_pixel; ++k) {
    const int cross = (is_uv && k >= num_pixels);
    const int(*cfg)[3] = cross ? config2 : config;
    const int kk = cross ? k - num_pixels : k;
    const int r = cfg[kk][WIENERNS_ROW_ID];
    const int c = cfg[kk][WIENERNS_COL_ID];
    const int pos = cfg[kk][WIENERNS_BUF_POS];
    if (pos < 0 || pos >= K2_MAX_POS) return 0;
    if (r == 0 && c == 0) {
      t->nc[pos]++;
    } else {
      const int n = t->nt[pos];
      if (n >= 2) return 0;
      if (n > 0 && t->pl[pos][0] != cross) return 0;
      t->off[pos][n] = r * (cross ? luma_stride : dgd_stride) + c;
      t->pl[pos][n] = cross;
      t->need_luma |= cross;
      t->nt[pos] = n + 1;
    }
    if (t->nt[pos] + t->nc[pos] > 2) return 0;
    if (pos + 1 > t->npos) t->npos = pos + 1;
  }
  return 1;
}

// Statistics accumulated for one class. Each int32 vector holds four pixels.
// The flush interval is chosen from the actual tap multiplicity and bit depth
// so that the worst-case combined sum across the four lanes stays below 2^31:
// the largest |buf| is 2 * (2^bd - 1), so at 12 bits six groups is the
// fallback, while 8/10-bit runs can go much longer between flushes. The flush
// converts the exact integer sums to double, which is bit-identical to the C
// reference's per-pixel double accumulation because every partial sum is an
// integer below 2^53.
#define K2_GROUPS_PER_FLUSH 6

// The int32 accumulator lanes hold one pixel each per group; the four lanes are
// reduced together. Bound the group count so four lanes of worst-case products
// remain below INT32_MAX.
static int k2_compute_flush_groups(const K2Taps *t, int num_feat,
                                   int bit_depth) {
  if (bit_depth > 10) return K2_GROUPS_PER_FLUSH;
  const int range = (1 << bit_depth) - 1;
  int max_abs = range;
  for (int pos = 0; pos < t->npos && pos < num_feat; ++pos) {
    const int v = t->nc[pos] + t->nt[pos] * range;
    if (v > max_abs) max_abs = v;
  }
  const uint64_t denom = 4ULL * (uint64_t)max_abs * (uint64_t)max_abs;
  const uint64_t groups = denom ? 0x7fffffffULL / denom : 0;
  return groups > (uint64_t)K2_GROUPS_PER_FLUSH ? (int)groups
                                                : K2_GROUPS_PER_FLUSH;
}

typedef struct {
  int32_t A[K2_MAX_CLASSES][K2_MAX_PAIRS][4];
  int32_t b[K2_MAX_CLASSES][K2_MAX_FEAT][4];
  uint32_t seen;
  int flush_groups;
  int cnt[K2_MAX_CLASSES];
} K2Acc;

static inline int64_t k2_reduce(int32x4_t v) {
  const int64x2_t p = vpaddlq_s32(v);
  return vaddvq_s64(p);
}

static void k2_flush_class(K2Acc *s, int c, int num_feat, double *A,
                           double *b) {
  int32_t *ba = s->b[c];
  for (int k = 0; k < num_feat; ++k) {
    const int32x4_t v = vld1q_s32(ba + 4 * k);
    b[k] += (double)k2_reduce(v);
    vst1q_s32(ba + 4 * k, vdupq_n_s32(0));
  }
  int32_t *aa = s->A[c];
  for (int k = 0; k < num_feat; ++k) {
    const int base = k * (k + 1) / 2;
    for (int l = 0; l <= k; ++l) {
      int32x4_t v = vld1q_s32(aa + 4 * (base + l));
      A[k * num_feat + l] += (double)k2_reduce(v);
      vst1q_s32(aa + 4 * (base + l), vdupq_n_s32(0));
    }
  }
  s->cnt[c] = 0;
}

static inline void k2_acc_group(K2Acc *s, int c, const int16x4_t *tv,
                                int16x4_t yv, int num_feat, double *A_cls,
                                double *b_cls) {
  if (!(s->seen & (1u << c))) {
    s->seen |= 1u << c;
    memset(s->A[c], 0, sizeof(s->A[c]));
    memset(s->b[c], 0, sizeof(s->b[c]));
  }
  int32_t *aa = s->A[c];
  int32_t *ba = s->b[c];
  for (int k = 0; k < num_feat; ++k) {
    const int16x4_t vk = tv[k];
    int32x4_t bv = vld1q_s32(ba + 4 * k);
    vst1q_s32(ba + 4 * k, vmlal_s16(bv, vk, yv));
    const int base = k * (k + 1) / 2;
    for (int l = 0; l <= k; ++l) {
      int32x4_t a = vld1q_s32(aa + 4 * (base + l));
      vst1q_s32(aa + 4 * (base + l), vmlal_s16(a, vk, tv[l]));
    }
  }
  if (++s->cnt[c] == s->flush_groups) {
    s->cnt[c] = 0;
    k2_flush_class(s, c, num_feat, A_cls, b_cls);
  }
}

// Accumulates two four-pixel groups of the same class in one pass over the
// accumulator tiles. Used when the two halves of an eight-pixel group share a
// class and there is room for both groups before the flush bound.
static inline void k2_acc_group_pair(K2Acc *s, int c, const int16x4_t *tv_lo,
                                     const int16x4_t *tv_hi, int16x4_t y_lo,
                                     int16x4_t y_hi, int num_feat,
                                     double *A_cls, double *b_cls) {
  if (!(s->seen & (1u << c))) {
    s->seen |= 1u << c;
    memset(s->A[c], 0, sizeof(s->A[c]));
    memset(s->b[c], 0, sizeof(s->b[c]));
  }
  int32_t *aa = s->A[c];
  int32_t *ba = s->b[c];
  for (int k = 0; k < num_feat; ++k) {
    const int16x4_t vk_lo = tv_lo[k];
    const int16x4_t vk_hi = tv_hi[k];
    int32x4_t bv = vld1q_s32(ba + 4 * k);
    bv = vmlal_s16(bv, vk_lo, y_lo);
    bv = vmlal_s16(bv, vk_hi, y_hi);
    vst1q_s32(ba + 4 * k, bv);
    const int base = k * (k + 1) / 2;
    for (int l = 0; l <= k; ++l) {
      int32x4_t a = vld1q_s32(aa + 4 * (base + l));
      a = vmlal_s16(a, vk_lo, tv_lo[l]);
      a = vmlal_s16(a, vk_hi, tv_hi[l]);
      vst1q_s32(aa + 4 * (base + l), a);
    }
  }
  s->cnt[c] += 2;
  if (s->cnt[c] == s->flush_groups) {
    s->cnt[c] = 0;
    k2_flush_class(s, c, num_feat, A_cls, b_cls);
  }
}

// Per-thread cache of the validated tap table. The filter parameters, plane
// type and strides are constant across the RUs of a worker's batch, so the
// offset construction only runs when one of them changes.
typedef struct {
  const WienernsFilterParameters *params;
  int is_uv;
  int dgd_stride;
  int luma_stride;
  int num_feat;
  int bit_depth;
  int flush_groups;
  int valid;
  K2Taps taps;
} K2TapsCache;

static _Thread_local K2TapsCache k2_taps_cache;

// Accumulates buf[] * buf[] into the lower triangle of A and buf[] * y into b.
// Used only for the few pixels that are not part of a four-pixel, class-uniform
// group; every product is an exact integer below 2^30 and every accumulator
// stays below 2^53, so the fused multiply-add is bit-identical to the C
// expression.
static inline void k2_accumulate(double *A, double *b, const int16_t *buf,
                                 int16_t y, int num_feat) {
  double buf_d[K2_MAX_FEAT];
  for (int k = 0; k < num_feat; ++k) buf_d[k] = (double)buf[k];
  const float64x2_t vyd = vdupq_n_f64((double)y);

  int kb = 0;
  for (; kb + 1 < num_feat; kb += 2) {
    float64x2_t vb = vld1q_f64(b + kb);
    float64x2_t vbuf = vld1q_f64(buf_d + kb);
    vst1q_f64(b + kb, vfmaq_f64(vb, vbuf, vyd));
  }
  for (; kb < num_feat; ++kb) b[kb] += buf_d[kb] * (double)y;

  for (int i = 0; i < num_feat; ++i) {
    double *A_row = A + i * num_feat;
    const float64x2_t vbi = vdupq_n_f64(buf_d[i]);
    const double bi = buf_d[i];
    int j = 0;
    for (; j + 1 <= i; j += 2) {
      float64x2_t vA = vld1q_f64(A_row + j);
      float64x2_t vbj = vld1q_f64(buf_d + j);
      vst1q_f64(A_row + j, vfmaq_f64(vA, vbi, vbj));
    }
    for (; j <= i; ++j) A_row[j] += bi * buf_d[j];
  }
}

// One pixel of statistics, used for the pixels that do not fall in a
// four-pixel, class-uniform group.
static inline void k2_stats_pixel(const K2Taps *t, const uint16_t *dgd_row,
                                  const uint16_t *luma_row, const uint16_t *src,
                                  int num_feat, int16_t *buf, int16_t *y_out) {
  for (int pos = 0; pos < t->npos && pos < num_feat; ++pos) {
    const uint16_t *ctr_row = NULL;
    int16_t ctr = 0;
    int acc = t->nc[pos];
    for (int q = 0; q < t->nt[pos]; ++q) {
      const uint16_t *row = t->pl[pos][q] ? luma_row : dgd_row;
      if (!ctr_row) {
        ctr_row = row;
        ctr = (int16_t)row[0];
      }
      acc += (int16_t)row[t->off[pos][q]] - ctr;
    }
    buf[pos] = (int16_t)acc;
  }
  for (int pos = t->npos; pos < num_feat; ++pos) buf[pos] = 0;
  *y_out = (int16_t)((int64_t)src[0] - dgd_row[0]);
}

static inline void k2_gather4(const K2Taps *t, const uint16_t *dgd_row,
                              const uint16_t *luma_row, int num_feat,
                              int16x4_t tv[K2_MAX_POS]) {
  const int16x4_t dgd_ctr = vreinterpret_s16_u16(vld1_u16(dgd_row));
  int16x4_t luma_ctr;
  if (t->need_luma) luma_ctr = vreinterpret_s16_u16(vld1_u16(luma_row));

  for (int pos = 0; pos < t->npos; ++pos) {
    int16x4_t acc = vdup_n_s16((int16_t)t->nc[pos]);
    for (int q = 0; q < t->nt[pos]; ++q) {
      const uint16_t *row = t->pl[pos][q] ? luma_row : dgd_row;
      const int16x4_t v = vreinterpret_s16_u16(vld1_u16(row + t->off[pos][q]));
      const int16x4_t ctr = t->pl[pos][q] ? luma_ctr : dgd_ctr;
      acc = vadd_s16(acc, vsub_s16(v, ctr));
    }
    tv[pos] = acc;
  }
  for (int pos = t->npos; pos < num_feat; ++pos) tv[pos] = vdup_n_s16(0);
}

static inline void k2_gather8(const K2Taps *t, const uint16_t *dgd_row,
                              const uint16_t *luma_row, int num_feat,
                              int16x8_t tv[K2_MAX_POS]) {
  const int16x8_t dgd_ctr = vreinterpretq_s16_u16(vld1q_u16(dgd_row));
  int16x8_t luma_ctr;
  if (t->need_luma) luma_ctr = vreinterpretq_s16_u16(vld1q_u16(luma_row));

  for (int pos = 0; pos < t->npos; ++pos) {
    int16x8_t acc = vdupq_n_s16((int16_t)t->nc[pos]);
    for (int q = 0; q < t->nt[pos]; ++q) {
      const uint16_t *row = t->pl[pos][q] ? luma_row : dgd_row;
      const int16x8_t v =
          vreinterpretq_s16_u16(vld1q_u16(row + t->off[pos][q]));
      const int16x8_t ctr = t->pl[pos][q] ? luma_ctr : dgd_ctr;
      acc = vaddq_s16(acc, vsubq_s16(v, ctr));
    }
    tv[pos] = acc;
  }
  for (int pos = t->npos; pos < num_feat; ++pos) tv[pos] = vdupq_n_s16(0);
}

int64_t av2_compute_stats_for_wienerns_filter_neon(
    const uint16_t *dgd_hbd, const uint16_t *src_hbd,
    const RestorationTileLimits *limits, int dgd_stride, int src_stride,
    const RestorationUnitInfo *rui, int bit_depth, double *A, double *b,
    int *num_pixels_in_class,
    const WienernsFilterParameters *nsfilter_params, int num_classes) {
  const int total_dim_A = num_classes * WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
  const int total_dim_b = num_classes * WIENERNS_TAPS_MAX;
  const int stride_b = WIENERNS_TAPS_MAX;

  const int set_index =
      get_filter_set_index(rui->base_qindex, rui->qindex_offset);
  const uint8_t *pc_wiener_sub_classify =
      get_pc_wiener_sub_classifier(num_classes, set_index);

  const int is_uv = (rui->plane != AVM_PLANE_Y);
  const int num_feat = nsfilter_params->ncoeffs;
  const int mi_size = 1 << MI_SIZE_LOG2;
  (void)mi_size;

  // The four- and eight-pixel groups rely on the class map being one entry per
  // 4x4 luma sample block (MI_SIZE == 4).
  if (mi_size != 4)
    return av2_compute_stats_for_wienerns_filter_c(
        dgd_hbd, src_hbd, limits, dgd_stride, src_stride, rui, bit_depth, A, b,
        num_pixels_in_class, nsfilter_params, num_classes);

  K2TapsCache *const cache = &k2_taps_cache;
  const K2Taps *taps;
  if (cache->valid && cache->params == nsfilter_params &&
      cache->is_uv == is_uv && cache->dgd_stride == dgd_stride &&
      cache->luma_stride == rui->luma_stride &&
      cache->num_feat == num_feat && cache->bit_depth == bit_depth) {
    taps = &cache->taps;
  } else {
    cache->valid = 0;
    if (!k2_build_taps(nsfilter_params, is_uv, dgd_stride, rui->luma_stride,
                       num_feat, &cache->taps))
      return av2_compute_stats_for_wienerns_filter_c(
          dgd_hbd, src_hbd, limits, dgd_stride, src_stride, rui, bit_depth, A,
          b, num_pixels_in_class, nsfilter_params, num_classes);
    cache->params = nsfilter_params;
    cache->is_uv = is_uv;
    cache->dgd_stride = dgd_stride;
    cache->luma_stride = rui->luma_stride;
    cache->num_feat = num_feat;
    cache->bit_depth = bit_depth;
    cache->flush_groups =
        k2_compute_flush_groups(&cache->taps, num_feat, bit_depth);
    cache->valid = 1;
    taps = &cache->taps;
  }

  int16_t buf[K2_MAX_FEAT];
  int16x4_t tv[K2_MAX_POS];
  K2Acc acc;
  acc.seen = 0;
  acc.flush_groups = cache->flush_groups;
  memset(acc.cnt, 0, sizeof(acc.cnt));
  memset(A, 0, sizeof(*A) * total_dim_A);
  memset(b, 0, sizeof(*b) * total_dim_b);
  memset(num_pixels_in_class, 0, sizeof(*num_pixels_in_class) * num_classes);

  const uint16_t *luma_hbd = rui->luma;
  int64_t real_sse = 0;
  int64_t fringe_sse = 0;

  uint8_t cls_row[K2_MAX_CLASS_CELLS];
  const int h_start = limits->h_start;
  const int h_end = limits->h_end;
  const int cell_base = h_start >> MI_SIZE_LOG2;
  const int num_cells =
      h_end > h_start ? ((h_end - 1) >> MI_SIZE_LOG2) - cell_base + 1 : 0;
  int decoded_cell_row = -1;
  if (num_classes == 1 && num_cells > 0) memset(cls_row, 0, num_cells);

  for (int i = limits->v_start; i < limits->v_end; ++i) {
    const uint16_t *dgd_row = dgd_hbd + (int64_t)i * dgd_stride;
    const uint16_t *src_row = src_hbd + (int64_t)i * src_stride;
    const uint16_t *luma_row = luma_hbd + (int64_t)i * rui->luma_stride;
    if (num_classes > 1) {
      const int cell_row_idx = i >> MI_SIZE_LOG2;
      if (cell_row_idx != decoded_cell_row) {
        decoded_cell_row = cell_row_idx;
        const uint8_t *class_row =
            rui->wiener_class_id +
            (int64_t)cell_row_idx * rui->wiener_class_id_stride;
        for (int cell = 0; cell < num_cells; ++cell)
          cls_row[cell] = pc_wiener_sub_classify[class_row[cell_base + cell]];
      }
    }
    int64x2_t sse_v = vdupq_n_s64(0);
    int j = h_start;
    while (j < h_end && (((j & 3) != 0) || j + 4 > h_end)) {
      const int c_id = cls_row[(j >> MI_SIZE_LOG2) - cell_base];
      int16_t y;
      k2_stats_pixel(taps, dgd_row + j, luma_row + j, src_row + j, num_feat,
                     buf, &y);
      k2_accumulate(A + c_id * stride_A, b + c_id * stride_b, buf, y, num_feat);
      fringe_sse += (int64_t)y * (int64_t)y;
      ++num_pixels_in_class[c_id];
      ++j;
    }
    while (j + 8 <= h_end) {
      const int cell = (j >> MI_SIZE_LOG2) - cell_base;
      const int c0 = cls_row[cell];
      const int c1 = cls_row[cell + 1];
      int16x8_t tv8[K2_MAX_POS];
      k2_gather8(taps, dgd_row + j, luma_row + j, num_feat, tv8);

      const int16x8_t dgd_ctr = vreinterpretq_s16_u16(vld1q_u16(dgd_row + j));
      const int16x8_t src_v = vreinterpretq_s16_u16(vld1q_u16(src_row + j));
      const int16x8_t yv8 = vsubq_s16(src_v, dgd_ctr);
      const int32x4_t y2 = vaddq_s32(
          vmull_s16(vget_low_s16(yv8), vget_low_s16(yv8)),
          vmull_high_s16(yv8, yv8));
      sse_v = vpadalq_s32(sse_v, y2);

      int16x4_t lo[K2_MAX_POS], hi[K2_MAX_POS];
      for (int pos = 0; pos < num_feat; ++pos) {
        lo[pos] = vget_low_s16(tv8[pos]);
        hi[pos] = vget_high_s16(tv8[pos]);
      }
      if (c0 == c1 && acc.cnt[c0] <= acc.flush_groups - 2) {
        k2_acc_group_pair(&acc, c0, lo, hi, vget_low_s16(yv8),
                          vget_high_s16(yv8), num_feat, A + c0 * stride_A,
                          b + c0 * stride_b);
      } else {
        k2_acc_group(&acc, c0, lo, vget_low_s16(yv8), num_feat,
                     A + c0 * stride_A, b + c0 * stride_b);
        k2_acc_group(&acc, c1, hi, vget_high_s16(yv8), num_feat,
                     A + c1 * stride_A, b + c1 * stride_b);
      }
      num_pixels_in_class[c0] += 4;
      num_pixels_in_class[c1] += 4;
      j += 8;
    }
    while (j + 4 <= h_end) {
      const int c_id = cls_row[(j >> MI_SIZE_LOG2) - cell_base];
      k2_gather4(taps, dgd_row + j, luma_row + j, num_feat, tv);

      const int16x4_t dgd_ctr = vreinterpret_s16_u16(vld1_u16(dgd_row + j));
      const int16x4_t src_v = vreinterpret_s16_u16(vld1_u16(src_row + j));
      const int16x4_t yv = vsub_s16(src_v, dgd_ctr);
      const int32x4_t y2 = vmull_s16(yv, yv);
      sse_v = vpadalq_s32(sse_v, y2);

      k2_acc_group(&acc, c_id, tv, yv, num_feat, A + c_id * stride_A,
                   b + c_id * stride_b);
      num_pixels_in_class[c_id] += 4;
      j += 4;
    }
    while (j < h_end) {
      const int c_id = cls_row[(j >> MI_SIZE_LOG2) - cell_base];
      int16_t y;
      k2_stats_pixel(taps, dgd_row + j, luma_row + j, src_row + j, num_feat,
                     buf, &y);
      k2_accumulate(A + c_id * stride_A, b + c_id * stride_b, buf, y, num_feat);
      fringe_sse += (int64_t)y * (int64_t)y;
      ++num_pixels_in_class[c_id];
      ++j;
    }
    real_sse += vaddvq_s64(sse_v);
  }
  real_sse += fringe_sse;

  for (int c_id = 0; c_id < num_classes; ++c_id) {
    if (acc.seen & (1u << c_id))
      k2_flush_class(&acc, c_id, num_feat, A + c_id * stride_A,
                     b + c_id * stride_b);
  }

  for (int c_id = 0; c_id < num_classes; ++c_id) {
    for (int k = 0; k < num_feat; ++k) {
      for (int l = k + 1; l < num_feat; ++l) {
        A[k * num_feat + l + c_id * stride_A] =
            A[l * num_feat + k + c_id * stride_A];
      }
    }
  }
  return real_sse;
}
