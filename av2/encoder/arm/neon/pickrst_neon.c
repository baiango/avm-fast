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
#include <pthread.h>
#include <stdlib.h>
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
  int layout;
  int dgd_stride;
  int luma_stride;
  int nt[K2_MAX_POS];     // number of taps for a buffer position
  int nc[K2_MAX_POS];     // number of (0,0) centre taps for a position
  int off[K2_MAX_POS][2]; // r * stride + c for each tap
  int pl[K2_MAX_POS][2];  // 0: dgd plane, 1: luma plane
} K2Taps;

// Opt-in approximation selector for workstream 28 experiments (bit mask):
//   bit 0 sketch same-class pair observations (item 271)
//   bit 1 class-centroid features for smooth groups (item 272)
//   bit 2 reuse chroma guide correlations (item 274)
//   bit 3 signed-byte dot products (item 276)
static int k2_approx_level(void) {
  static int level = -1;
  if (level < 0) {
    const char *const e = getenv("AV2_WNS_APPROX");
    level = e ? atoi(e) : 0;
  }
  return level;
}

#define K2_GUIDE_CACHE_SLOTS 8192
#define K2_GUIDE_NFEAT 12
#define K2_GUIDE_VALUES (K2_GUIDE_NFEAT * (K2_GUIDE_NFEAT + 1) / 2)
typedef struct {
  int valid;
  const uint16_t *luma;
  int luma_stride;
  int h_start, v_start, h_end, v_end;
  int bit_depth;
  int layout;
  int num_feat;
  double values[K2_GUIDE_VALUES];
} K2GuideCacheEntry;
static K2GuideCacheEntry g_k2_guide_cache[K2_GUIDE_CACHE_SLOTS];
static pthread_mutex_t g_k2_guide_mutex = PTHREAD_MUTEX_INITIALIZER;

static inline uint32_t k2_guide_slot(const uint16_t *luma, int luma_stride,
                                     const RestorationTileLimits *limits,
                                     int bit_depth, int layout, int num_feat) {
  uint64_t h = (uint64_t)(uintptr_t)luma;
  h = (h * 0x9e3779b97f4a7c15ULL) ^ (uint64_t)(uint32_t)luma_stride;
  h = (h * 0x9e3779b97f4a7c15ULL) ^ (uint64_t)(uint32_t)limits->h_start;
  h = (h * 0x9e3779b97f4a7c15ULL) ^ (uint64_t)(uint32_t)limits->v_start;
  h = (h * 0x9e3779b97f4a7c15ULL) ^ (uint64_t)(uint32_t)limits->h_end;
  h = (h * 0x9e3779b97f4a7c15ULL) ^ (uint64_t)(uint32_t)limits->v_end;
  h = (h * 0x9e3779b97f4a7c15ULL) ^
      (uint64_t)(uint32_t)((bit_depth << 16) | (layout << 8) | num_feat);
  return (uint32_t)(h ^ (h >> 32));
}

#define K2_LAYOUT_DYNAMIC 0
#define K2_LAYOUT_LUMA 1
#define K2_LAYOUT_CHROMA 2

// Tap coordinates of the two dominant filter configurations: luma uses 16
// symmetric dgd pairs, chroma uses 6 symmetric dgd pairs plus 12 single luma
// offsets. Validated against the built table before the fixed-offset gathers
// are selected; any other configuration keeps the dynamic gather.
static const int8_t k2_luma_rc[16][2][2] = {
  { { 1, 0 }, { -1, 0 } },  { { 0, 1 }, { 0, -1 } },
  { { 2, 0 }, { -2, 0 } },  { { 0, 2 }, { 0, -2 } },
  { { 1, 1 }, { -1, -1 } }, { { -1, 1 }, { 1, -1 } },
  { { 2, 1 }, { -2, -1 } }, { { 2, -1 }, { -2, 1 } },
  { { 1, 2 }, { -1, -2 } }, { { 1, -2 }, { -1, 2 } },
  { { 3, 0 }, { -3, 0 } },  { { 0, 3 }, { 0, -3 } },
  { { 4, 0 }, { -4, 0 } },  { { 0, 4 }, { 0, -4 } },
  { { 3, 3 }, { -3, -3 } }, { { 3, -3 }, { -3, 3 } }
};

static const int8_t k2_chroma_rc[18][2][2] = {
  { { 1, 0 }, { -1, 0 } },  { { 0, 1 }, { 0, -1 } },
  { { 1, 1 }, { -1, -1 } }, { { -1, 1 }, { 1, -1 } },
  { { 2, 0 }, { -2, 0 } },  { { 0, 2 }, { 0, -2 } },
  { { 1, 0 }, { 0, 0 } },   { { -1, 0 }, { 0, 0 } },
  { { 0, 1 }, { 0, 0 } },   { { 0, -1 }, { 0, 0 } },
  { { 1, 1 }, { 0, 0 } },   { { -1, -1 }, { 0, 0 } },
  { { -1, 1 }, { 0, 0 } },  { { 1, -1 }, { 0, 0 } },
  { { 2, 0 }, { 0, 0 } },   { { -2, 0 }, { 0, 0 } },
  { { 0, 2 }, { 0, 0 } },   { { 0, -2 }, { 0, 0 } }
};

static int k2_classify_layout(const K2Taps *t, int num_feat, int dgd_stride,
                              int luma_stride) {
  if (num_feat == 16 && t->npos == 16 && !t->need_luma) {
    for (int pos = 0; pos < 16; ++pos) {
      if (t->nt[pos] != 2 || t->nc[pos] != 0 || t->pl[pos][0] != 0 ||
          t->pl[pos][1] != 0)
        return K2_LAYOUT_DYNAMIC;
      for (int q = 0; q < 2; ++q) {
        if (t->off[pos][q] !=
            k2_luma_rc[pos][q][0] * dgd_stride + k2_luma_rc[pos][q][1])
          return K2_LAYOUT_DYNAMIC;
      }
    }
    return K2_LAYOUT_LUMA;
  }
  if (num_feat == 18 && t->npos == 18 && t->need_luma) {
    for (int pos = 0; pos < 6; ++pos) {
      if (t->nt[pos] != 2 || t->nc[pos] != 0 || t->pl[pos][0] != 0 ||
          t->pl[pos][1] != 0)
        return K2_LAYOUT_DYNAMIC;
      for (int q = 0; q < 2; ++q) {
        if (t->off[pos][q] !=
            k2_chroma_rc[pos][q][0] * dgd_stride + k2_chroma_rc[pos][q][1])
          return K2_LAYOUT_DYNAMIC;
      }
    }
    for (int pos = 6; pos < 18; ++pos) {
      if (t->nt[pos] != 1 || t->nc[pos] != 0 || t->pl[pos][0] != 1 ||
          t->off[pos][0] !=
              k2_chroma_rc[pos][0][0] * luma_stride + k2_chroma_rc[pos][0][1])
        return K2_LAYOUT_DYNAMIC;
    }
    return K2_LAYOUT_CHROMA;
  }
  return K2_LAYOUT_DYNAMIC;
}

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
  t->dgd_stride = dgd_stride;
  t->luma_stride = luma_stride;
  t->layout = k2_classify_layout(t, num_feat, dgd_stride, luma_stride);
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
  uint32_t written;
  int centroid;
  int skip_guide;
  int byte_mode;
  int32_t Ab[K2_MAX_CLASSES][K2_MAX_FEAT][20];
  int32_t bb[K2_MAX_CLASSES][20];
  int64_t cs_sum[K2_MAX_CLASSES][K2_MAX_FEAT];
  int64_t cs_ysum[K2_MAX_CLASSES];
  int64_t cs_cnt[K2_MAX_CLASSES];
  int flush_groups;
  int cnt[K2_MAX_CLASSES];
} K2Acc;

static inline int64_t k2_reduce(int32x4_t v) {
  const int64x2_t p = vpaddlq_s32(v);
  return vaddvq_s64(p);
}

// Reduces two four-lane int32 accumulators together, widening before the
// horizontal add so neither signed pair sum can overflow, and returns the two
// exact sums as a double pair for contiguous output updates.
static inline float64x2_t k2_reduce_pair(int32x4_t v0, int32x4_t v1) {
  const int64x2_t p0 = vpaddlq_s32(v0);
  const int64x2_t p1 = vpaddlq_s32(v1);
  return vcvtq_f64_s64(vpaddq_s64(p0, p1));
}

static void k2_flush_class(K2Acc *s, int c, int num_feat, double *A,
                           double *b) {
  const int32x4_t zero = vdupq_n_s32(0);
  int32_t *ba = s->b[c];
  int k = 0;
  for (; k + 1 < num_feat; k += 2) {
    const int32x4_t v0 = vld1q_s32(ba + 4 * k);
    const int32x4_t v1 = vld1q_s32(ba + 4 * (k + 1));
    vst1q_f64(b + k, vaddq_f64(vld1q_f64(b + k), k2_reduce_pair(v0, v1)));
    vst1q_s32(ba + 4 * k, zero);
    vst1q_s32(ba + 4 * (k + 1), zero);
  }
  for (; k < num_feat; ++k) {
    const int32x4_t v = vld1q_s32(ba + 4 * k);
    b[k] += (double)k2_reduce(v);
    vst1q_s32(ba + 4 * k, zero);
  }
  int32_t *aa = s->A[c];
  for (int row = 0; row < num_feat; ++row) {
    const int base = row * (row + 1) / 2;
    int l = 0;
    for (; l + 1 <= row; l += 2) {
      const int32x4_t v0 = vld1q_s32(aa + 4 * (base + l));
      const int32x4_t v1 = vld1q_s32(aa + 4 * (base + l + 1));
      double *dst = A + row * num_feat + l;
      vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), k2_reduce_pair(v0, v1)));
      vst1q_s32(aa + 4 * (base + l), zero);
      vst1q_s32(aa + 4 * (base + l + 1), zero);
    }
    for (; l <= row; ++l) {
      const int32x4_t v = vld1q_s32(aa + 4 * (base + l));
      A[row * num_feat + l] += (double)k2_reduce(v);
      vst1q_s32(aa + 4 * (base + l), zero);
    }
  }
  s->cnt[c] = 0;
}

// First flush into a class that has no prior scalar-fringe contribution:
// the reduced integer totals overwrite the active lower triangle and RHS
// directly, and the unused padding of the class block is zeroed once so the
// output layout matches the fully-cleared reference buffer.
static void k2_flush_class_set(K2Acc *s, int c, int num_feat, double *A,
                               double *b) {
  const int32x4_t zero = vdupq_n_s32(0);
  int32_t *ba = s->b[c];
  int k = 0;
  for (; k + 1 < num_feat; k += 2) {
    const int32x4_t v0 = vld1q_s32(ba + 4 * k);
    const int32x4_t v1 = vld1q_s32(ba + 4 * (k + 1));
    vst1q_f64(b + k, k2_reduce_pair(v0, v1));
    vst1q_s32(ba + 4 * k, zero);
    vst1q_s32(ba + 4 * (k + 1), zero);
  }
  for (; k < num_feat; ++k) {
    const int32x4_t v = vld1q_s32(ba + 4 * k);
    b[k] = (double)k2_reduce(v);
    vst1q_s32(ba + 4 * k, zero);
  }
  int32_t *aa = s->A[c];
  for (int row = 0; row < num_feat; ++row) {
    const int base = row * (row + 1) / 2;
    int l = 0;
    for (; l + 1 <= row; l += 2) {
      const int32x4_t v0 = vld1q_s32(aa + 4 * (base + l));
      const int32x4_t v1 = vld1q_s32(aa + 4 * (base + l + 1));
      vst1q_f64(A + row * num_feat + l, k2_reduce_pair(v0, v1));
      vst1q_s32(aa + 4 * (base + l), zero);
      vst1q_s32(aa + 4 * (base + l + 1), zero);
    }
    for (; l <= row; ++l) {
      const int32x4_t v = vld1q_s32(aa + 4 * (base + l));
      A[row * num_feat + l] = (double)k2_reduce(v);
      vst1q_s32(aa + 4 * (base + l), zero);
    }
  }
  s->cnt[c] = 0;
}

static inline void k2_flush_class_auto(K2Acc *s, int c, int num_feat,
                                       double *A, double *b) {
  const uint32_t bit = 1u << c;
  if (!(s->written & bit)) {
    k2_flush_class_set(s, c, num_feat, A, b);
    const int used = num_feat * num_feat;
    if (used < WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX) {
      memset(A + used, 0,
             sizeof(*A) *
                 (WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX - used));
    }
    if (num_feat < WIENERNS_TAPS_MAX) {
      memset(b + num_feat, 0, sizeof(*b) * (WIENERNS_TAPS_MAX - num_feat));
    }
    s->written |= bit;
  } else {
    k2_flush_class(s, c, num_feat, A, b);
  }
}

static inline int k2_smooth4(const int16x4_t *tv, int num_feat) {
  int16x4_t md = vdup_n_s16(0);
  for (int k = 0; k < num_feat; ++k) {
    const int16x4_t v = tv[k];
    md = vmax_s16(md, vabd_s16(v, vext_s16(v, v, 1)));
  }
  return vmaxv_s16(md) <= 1;
}

static inline void k2_acc_smooth(K2Acc *s, int c, const int16x4_t *tv,
                                 int16x4_t yv, int num_feat) {
  int64_t *const sx = s->cs_sum[c];
  for (int k = 0; k < num_feat; ++k) sx[k] += (int64_t)vaddlv_s16(tv[k]);
  s->cs_ysum[c] += (int64_t)vaddlv_s16(yv);
  s->cs_cnt[c] += 4;
}

#define K2_BROW 20

static inline void k2_byte_prepare(const int16x4_t *tv, int16x4_t yv,
                                   int num_feat, uint32_t *sb,
                                   uint32_t *yw) {
  const int16x4_t zero = vdup_n_s16(0);
  for (int k = 0; k < num_feat; ++k) {
    const int8x8_t n =
        vshrn_n_s16(vcombine_s16(tv[k], vdup_n_s16(0)), 2);
    sb[k] = vget_lane_u32(vreinterpret_u32_s8(n), 0);
  }
  for (int k = num_feat; k < 20; ++k) sb[k] = 0;
  const int8x8_t yn = vshrn_n_s16(vcombine_s16(yv, zero), 1);
  *yw = vget_lane_u32(vreinterpret_u32_s8(yn), 0);
}

static void k2_flush_class_byte(K2Acc *s, int c, int num_feat, double *A,
                                double *b) {
  const uint32_t bit = 1u << c;
  if (!(s->written & bit)) {
    memset(A, 0, sizeof(*A) * WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX);
    memset(b, 0, sizeof(*b) * WIENERNS_TAPS_MAX);
    s->written |= bit;
  }
  const int32_t *const ab = s->Ab[c];
  const int32_t *const bb = s->bb[c];
  for (int k = 0; k < num_feat; ++k) {
    const int32_t *const row = ab + k * K2_BROW;
    for (int l = 0; l <= k; ++l) {
      if (row[l]) A[k * num_feat + l] += (double)row[l] * 16.0;
    }
    if (bb[k]) b[k] += (double)bb[k] * 8.0;
  }
  memset(s->Ab[c], 0, sizeof(s->Ab[c]));
  memset(s->bb[c], 0, sizeof(s->bb[c]));
  s->cnt[c] = 0;
}

static inline void k2_acc_group_byte(K2Acc *s, int c, const int16x4_t *tv,
                                     int16x4_t yv, int num_feat,
                                     double *A_cls, double *b_cls) {
  if (!(s->seen & (1u << c))) {
    s->seen |= 1u << c;
    memset(s->Ab[c], 0, sizeof(s->Ab[c]));
    memset(s->bb[c], 0, sizeof(s->bb[c]));
  }
  uint32_t sb[20], yw;
  k2_byte_prepare(tv, yv, num_feat, sb, &yw);
  const int8x16_t yrep = vreinterpretq_s8_u32(vdupq_n_u32(yw));
  int32_t *const bb = s->bb[c];
  for (int k = 0; k < num_feat; k += 4) {
    int32x4_t bacc = vld1q_s32(bb + k);
    bacc = vdotq_s32(bacc, vld1q_s8((const int8_t *)(sb + k)), yrep);
    vst1q_s32(bb + k, bacc);
  }
  int32_t *const ab = s->Ab[c];
  for (int k = 0; k < num_feat; ++k) {
    const int8x16_t krep = vreinterpretq_s8_u32(vdupq_n_u32(sb[k]));
    int32_t *const row = ab + k * K2_BROW;
    for (int l = 0; l <= k; l += 4) {
      int32x4_t acc = vld1q_s32(row + l);
      acc = vdotq_s32(acc, krep, vld1q_s8((const int8_t *)(sb + l)));
      vst1q_s32(row + l, acc);
    }
  }
  if (++s->cnt[c] == s->flush_groups) {
    k2_flush_class_byte(s, c, num_feat, A_cls, b_cls);
  }
}

static inline void k2_acc_group_pair_byte(
    K2Acc *s, int c, const int16x4_t *tv_lo, const int16x4_t *tv_hi,
    int16x4_t y_lo, int16x4_t y_hi, int num_feat, double *A_cls,
    double *b_cls) {
  if (!(s->seen & (1u << c))) {
    s->seen |= 1u << c;
    memset(s->Ab[c], 0, sizeof(s->Ab[c]));
    memset(s->bb[c], 0, sizeof(s->bb[c]));
  }
  uint32_t sbl[20], sbh[20], ywl, ywh;
  k2_byte_prepare(tv_lo, y_lo, num_feat, sbl, &ywl);
  k2_byte_prepare(tv_hi, y_hi, num_feat, sbh, &ywh);
  const int8x16_t yrepl = vreinterpretq_s8_u32(vdupq_n_u32(ywl));
  const int8x16_t yreph = vreinterpretq_s8_u32(vdupq_n_u32(ywh));
  int32_t *const bb = s->bb[c];
  for (int k = 0; k < num_feat; k += 4) {
    int32x4_t bacc = vld1q_s32(bb + k);
    bacc = vdotq_s32(bacc, vld1q_s8((const int8_t *)(sbl + k)), yrepl);
    bacc = vdotq_s32(bacc, vld1q_s8((const int8_t *)(sbh + k)), yreph);
    vst1q_s32(bb + k, bacc);
  }
  int32_t *const ab = s->Ab[c];
  for (int k = 0; k < num_feat; ++k) {
    const int8x16_t krepl = vreinterpretq_s8_u32(vdupq_n_u32(sbl[k]));
    const int8x16_t kreph = vreinterpretq_s8_u32(vdupq_n_u32(sbh[k]));
    int32_t *const row = ab + k * K2_BROW;
    for (int l = 0; l <= k; l += 4) {
      int32x4_t acc = vld1q_s32(row + l);
      acc = vdotq_s32(acc, krepl, vld1q_s8((const int8_t *)(sbl + l)));
      acc = vdotq_s32(acc, kreph, vld1q_s8((const int8_t *)(sbh + l)));
      vst1q_s32(row + l, acc);
    }
  }
  s->cnt[c] += 2;
  if (s->cnt[c] == s->flush_groups) {
    k2_flush_class_byte(s, c, num_feat, A_cls, b_cls);
  }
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
    const int lmax = (s->skip_guide && k >= 6) ? 5 : k;
    for (int l = 0; l <= lmax; ++l) {
      int32x4_t a = vld1q_s32(aa + 4 * (base + l));
      vst1q_s32(aa + 4 * (base + l), vmlal_s16(a, vk, tv[l]));
    }
  }
  if (++s->cnt[c] == s->flush_groups) {
    s->cnt[c] = 0;
    k2_flush_class_auto(s, c, num_feat, A_cls, b_cls);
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
    const int lmax = (s->skip_guide && k >= 6) ? 5 : k;
    for (int l = 0; l <= lmax; ++l) {
      int32x4_t a = vld1q_s32(aa + 4 * (base + l));
      a = vmlal_s16(a, vk_lo, tv_lo[l]);
      a = vmlal_s16(a, vk_hi, tv_hi[l]);
      vst1q_s32(aa + 4 * (base + l), a);
    }
  }
  s->cnt[c] += 2;
  if (s->cnt[c] == s->flush_groups) {
    s->cnt[c] = 0;
    k2_flush_class_auto(s, c, num_feat, A_cls, b_cls);
  }
}

// Single-class accumulators skip the per-class seen/bit-mask bookkeeping and
// the class-row metadata entirely; the class-zero accumulator is cleared once
// per unit by the caller.
static inline void k2_acc_group_c0(K2Acc *s, const int16x4_t *tv,
                                   int16x4_t yv, int num_feat, double *A_cls,
                                   double *b_cls) {
  int32_t *aa = s->A[0];
  int32_t *ba = s->b[0];
  for (int k = 0; k < num_feat; ++k) {
    const int16x4_t vk = tv[k];
    int32x4_t bv = vld1q_s32(ba + 4 * k);
    vst1q_s32(ba + 4 * k, vmlal_s16(bv, vk, yv));
    const int base = k * (k + 1) / 2;
    const int lmax = (s->skip_guide && k >= 6) ? 5 : k;
    for (int l = 0; l <= lmax; ++l) {
      int32x4_t a = vld1q_s32(aa + 4 * (base + l));
      vst1q_s32(aa + 4 * (base + l), vmlal_s16(a, vk, tv[l]));
    }
  }
  if (++s->cnt[0] == s->flush_groups) {
    s->cnt[0] = 0;
    k2_flush_class_auto(s, 0, num_feat, A_cls, b_cls);
  }
}

static inline void k2_acc_group_pair_c0(K2Acc *s, const int16x4_t *tv_lo,
                                        const int16x4_t *tv_hi,
                                        int16x4_t y_lo, int16x4_t y_hi,
                                        int num_feat, double *A_cls,
                                        double *b_cls) {
  int32_t *aa = s->A[0];
  int32_t *ba = s->b[0];
  for (int k = 0; k < num_feat; ++k) {
    const int16x4_t vk_lo = tv_lo[k];
    const int16x4_t vk_hi = tv_hi[k];
    int32x4_t bv = vld1q_s32(ba + 4 * k);
    bv = vmlal_s16(bv, vk_lo, y_lo);
    bv = vmlal_s16(bv, vk_hi, y_hi);
    vst1q_s32(ba + 4 * k, bv);
    const int base = k * (k + 1) / 2;
    const int lmax = (s->skip_guide && k >= 6) ? 5 : k;
    for (int l = 0; l <= lmax; ++l) {
      int32x4_t a = vld1q_s32(aa + 4 * (base + l));
      a = vmlal_s16(a, vk_lo, tv_lo[l]);
      a = vmlal_s16(a, vk_hi, tv_hi[l]);
      vst1q_s32(aa + 4 * (base + l), a);
    }
  }
  s->cnt[0] += 2;
  if (s->cnt[0] == s->flush_groups) {
    s->cnt[0] = 0;
    k2_flush_class_auto(s, 0, num_feat, A_cls, b_cls);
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
                                 int16_t y, int num_feat, int skip_guide) {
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
    if (!skip_guide || i < 6) {
      int j = 0;
      for (; j + 1 <= i; j += 2) {
        float64x2_t vA = vld1q_f64(A_row + j);
        float64x2_t vbj = vld1q_f64(buf_d + j);
        vst1q_f64(A_row + j, vfmaq_f64(vA, vbi, vbj));
      }
      for (; j <= i; ++j) A_row[j] += bi * buf_d[j];
    } else {
      for (int j = 0; j <= 5; ++j) A_row[j] += bi * buf_d[j];
    }
  }
}

// Scalar-fringe contribution: lazily initialize a class block once, then use
// the original additive path (subsequent vector flushes must also add).
static inline void k2_accumulate_fringe(K2Acc *s, int c, int num_feat,
                                        double *A, double *b,
                                        const int16_t *buf, int16_t y) {
  const uint32_t bit = 1u << c;
  if (!(s->written & bit)) {
    memset(A, 0, sizeof(*A) * WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX);
    memset(b, 0, sizeof(*b) * WIENERNS_TAPS_MAX);
    s->written |= bit;
  }
  k2_accumulate(A, b, buf, y, num_feat, s->skip_guide);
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

static inline int16x4_t k2_load4(const uint16_t *p) {
  return vreinterpret_s16_u16(vld1_u16(p));
}

static inline int16x8_t k2_load8(const uint16_t *p) {
  return vreinterpretq_s16_u16(vld1q_u16(p));
}

static inline void k2_gather4_luma(const K2Taps *t, const uint16_t *dgd_row,
                                   int16x4_t tv[K2_MAX_POS]) {
  const int stride = t->dgd_stride;
  const int16x4_t ctr = k2_load4(dgd_row);
  const int16x4_t ctr2 = vadd_s16(ctr, ctr);
#define K2_G4_LUMA(pos, r0, c0, r1, c1)                           \
  tv[pos] = vsub_s16(                                             \
      vadd_s16(k2_load4(dgd_row + (r0) * stride + (c0)),          \
               k2_load4(dgd_row + (r1) * stride + (c1))),         \
      ctr2)
  K2_G4_LUMA(0, 1, 0, -1, 0);
  K2_G4_LUMA(1, 0, 1, 0, -1);
  K2_G4_LUMA(2, 2, 0, -2, 0);
  K2_G4_LUMA(3, 0, 2, 0, -2);
  K2_G4_LUMA(4, 1, 1, -1, -1);
  K2_G4_LUMA(5, -1, 1, 1, -1);
  K2_G4_LUMA(6, 2, 1, -2, -1);
  K2_G4_LUMA(7, 2, -1, -2, 1);
  K2_G4_LUMA(8, 1, 2, -1, -2);
  K2_G4_LUMA(9, 1, -2, -1, 2);
  K2_G4_LUMA(10, 3, 0, -3, 0);
  K2_G4_LUMA(11, 0, 3, 0, -3);
  K2_G4_LUMA(12, 4, 0, -4, 0);
  K2_G4_LUMA(13, 0, 4, 0, -4);
  K2_G4_LUMA(14, 3, 3, -3, -3);
  K2_G4_LUMA(15, 3, -3, -3, 3);
#undef K2_G4_LUMA
}

static inline void k2_gather4_chroma(const K2Taps *t, const uint16_t *dgd_row,
                                     const uint16_t *luma_row,
                                     int16x4_t tv[K2_MAX_POS]) {
  const int dstride = t->dgd_stride;
  const int lstride = t->luma_stride;
  const int16x4_t dctr = k2_load4(dgd_row);
  const int16x4_t lctr = k2_load4(luma_row);
  const int16x4_t dctr2 = vadd_s16(dctr, dctr);
#define K2_G4_CHROMA_PAIR(pos, r0, c0, r1, c1)                    \
  tv[pos] = vsub_s16(                                             \
      vadd_s16(k2_load4(dgd_row + (r0) * dstride + (c0)),         \
               k2_load4(dgd_row + (r1) * dstride + (c1))),         \
      dctr2)
#define K2_G4_CHROMA_LUMA(pos, r, c)                              \
  tv[pos] =                                                       \
      vsub_s16(k2_load4(luma_row + (r) * lstride + (c)), lctr)
  K2_G4_CHROMA_PAIR(0, 1, 0, -1, 0);
  K2_G4_CHROMA_PAIR(1, 0, 1, 0, -1);
  K2_G4_CHROMA_PAIR(2, 1, 1, -1, -1);
  K2_G4_CHROMA_PAIR(3, -1, 1, 1, -1);
  K2_G4_CHROMA_PAIR(4, 2, 0, -2, 0);
  K2_G4_CHROMA_PAIR(5, 0, 2, 0, -2);
  K2_G4_CHROMA_LUMA(6, 1, 0);
  K2_G4_CHROMA_LUMA(7, -1, 0);
  K2_G4_CHROMA_LUMA(8, 0, 1);
  K2_G4_CHROMA_LUMA(9, 0, -1);
  K2_G4_CHROMA_LUMA(10, 1, 1);
  K2_G4_CHROMA_LUMA(11, -1, -1);
  K2_G4_CHROMA_LUMA(12, -1, 1);
  K2_G4_CHROMA_LUMA(13, 1, -1);
  K2_G4_CHROMA_LUMA(14, 2, 0);
  K2_G4_CHROMA_LUMA(15, -2, 0);
  K2_G4_CHROMA_LUMA(16, 0, 2);
  K2_G4_CHROMA_LUMA(17, 0, -2);
#undef K2_G4_CHROMA_PAIR
#undef K2_G4_CHROMA_LUMA
}

static inline void k2_gather8_luma(const K2Taps *t, const uint16_t *dgd_row,
                                   int16x8_t tv[K2_MAX_POS]) {
  const int stride = t->dgd_stride;
  const int16x8_t ctr = k2_load8(dgd_row);
  const int16x8_t ctr2 = vaddq_s16(ctr, ctr);
#define K2_G8_LUMA(pos, r0, c0, r1, c1)                           \
  tv[pos] = vsubq_s16(                                            \
      vaddq_s16(k2_load8(dgd_row + (r0) * stride + (c0)),         \
                k2_load8(dgd_row + (r1) * stride + (c1))),        \
      ctr2)
  K2_G8_LUMA(0, 1, 0, -1, 0);
  K2_G8_LUMA(1, 0, 1, 0, -1);
  K2_G8_LUMA(2, 2, 0, -2, 0);
  K2_G8_LUMA(3, 0, 2, 0, -2);
  K2_G8_LUMA(4, 1, 1, -1, -1);
  K2_G8_LUMA(5, -1, 1, 1, -1);
  K2_G8_LUMA(6, 2, 1, -2, -1);
  K2_G8_LUMA(7, 2, -1, -2, 1);
  K2_G8_LUMA(8, 1, 2, -1, -2);
  K2_G8_LUMA(9, 1, -2, -1, 2);
  K2_G8_LUMA(10, 3, 0, -3, 0);
  K2_G8_LUMA(11, 0, 3, 0, -3);
  K2_G8_LUMA(12, 4, 0, -4, 0);
  K2_G8_LUMA(13, 0, 4, 0, -4);
  K2_G8_LUMA(14, 3, 3, -3, -3);
  K2_G8_LUMA(15, 3, -3, -3, 3);
#undef K2_G8_LUMA
}

static inline void k2_gather8_chroma(const K2Taps *t, const uint16_t *dgd_row,
                                     const uint16_t *luma_row, int luma_col,
                                     int16x8_t tv[K2_MAX_POS]) {
  const int dstride = t->dgd_stride;
  const int lstride = t->luma_stride;
  const int16x8_t dctr = k2_load8(dgd_row);
  const int16x8_t lctr = k2_load8(luma_row);
  const int16x8_t dctr2 = vaddq_s16(dctr, dctr);
#define K2_G8_CHROMA_PAIR(pos, r0, c0, r1, c1)                    \
  tv[pos] = vsubq_s16(                                            \
      vaddq_s16(k2_load8(dgd_row + (r0) * dstride + (c0)),        \
                k2_load8(dgd_row + (r1) * dstride + (c1))),       \
      dctr2)
  K2_G8_CHROMA_PAIR(0, 1, 0, -1, 0);
  K2_G8_CHROMA_PAIR(1, 0, 1, 0, -1);
  K2_G8_CHROMA_PAIR(2, 1, 1, -1, -1);
  K2_G8_CHROMA_PAIR(3, -1, 1, 1, -1);
  K2_G8_CHROMA_PAIR(4, 2, 0, -2, 0);
  K2_G8_CHROMA_PAIR(5, 0, 2, 0, -2);
#undef K2_G8_CHROMA_PAIR
  /* The luma guide buffer has a two-column border.  Two contiguous
     eight-pixel loads cover the -2..+2 offsets of a row when the extra
     tail columns stay inside that border; derive the left/right taps of
     the three same-row groups with EXT instead of six separate loads. */
  if (lstride >= 17 && luma_col <= lstride - 17) {
    const uint16_t *const lr_p1 = luma_row + lstride;
    const uint16_t *const lr_m1 = luma_row - lstride;
    const int16x8_t p1a = k2_load8(lr_p1 - 1);
    const int16x8_t p1b = k2_load8(lr_p1 + 7);
    tv[13] = vsubq_s16(p1a, lctr);
    tv[6] = vsubq_s16(vextq_s16(p1a, p1b, 1), lctr);
    tv[10] = vsubq_s16(vextq_s16(p1a, p1b, 2), lctr);
    const int16x8_t m1a = k2_load8(lr_m1 - 1);
    const int16x8_t m1b = k2_load8(lr_m1 + 7);
    tv[11] = vsubq_s16(m1a, lctr);
    tv[7] = vsubq_s16(vextq_s16(m1a, m1b, 1), lctr);
    tv[12] = vsubq_s16(vextq_s16(m1a, m1b, 2), lctr);
    const int16x8_t r0a = k2_load8(luma_row - 2);
    const int16x8_t r0b = k2_load8(luma_row + 6);
    tv[17] = vsubq_s16(r0a, lctr);
    tv[9] = vsubq_s16(vextq_s16(r0a, r0b, 1), lctr);
    tv[8] = vsubq_s16(vextq_s16(r0a, r0b, 3), lctr);
    tv[16] = vsubq_s16(vextq_s16(r0a, r0b, 4), lctr);
    tv[14] = vsubq_s16(k2_load8(luma_row + 2 * lstride), lctr);
    tv[15] = vsubq_s16(k2_load8(luma_row - 2 * lstride), lctr);
    return;
  }
#define K2_G8_CHROMA_LUMA(pos, r, c)                              \
  tv[pos] =                                                       \
      vsubq_s16(k2_load8(luma_row + (r) * lstride + (c)), lctr)
  K2_G8_CHROMA_LUMA(6, 1, 0);
  K2_G8_CHROMA_LUMA(7, -1, 0);
  K2_G8_CHROMA_LUMA(8, 0, 1);
  K2_G8_CHROMA_LUMA(9, 0, -1);
  K2_G8_CHROMA_LUMA(10, 1, 1);
  K2_G8_CHROMA_LUMA(11, -1, -1);
  K2_G8_CHROMA_LUMA(12, -1, 1);
  K2_G8_CHROMA_LUMA(13, 1, -1);
  K2_G8_CHROMA_LUMA(14, 2, 0);
  K2_G8_CHROMA_LUMA(15, -2, 0);
  K2_G8_CHROMA_LUMA(16, 0, 2);
  K2_G8_CHROMA_LUMA(17, 0, -2);
#undef K2_G8_CHROMA_LUMA
}

static inline void k2_gather4(const K2Taps *t, const uint16_t *dgd_row,
                              const uint16_t *luma_row, int num_feat,
                              int16x4_t tv[K2_MAX_POS]) {
  if (t->layout == K2_LAYOUT_LUMA) {
    k2_gather4_luma(t, dgd_row, tv);
    return;
  }
  if (t->layout == K2_LAYOUT_CHROMA) {
    k2_gather4_chroma(t, dgd_row, luma_row, tv);
    return;
  }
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
                              const uint16_t *luma_row, int luma_col,
                              int num_feat, int16x8_t tv[K2_MAX_POS]) {
  if (t->layout == K2_LAYOUT_LUMA) {
    k2_gather8_luma(t, dgd_row, tv);
    return;
  }
  if (t->layout == K2_LAYOUT_CHROMA) {
    k2_gather8_chroma(t, dgd_row, luma_row, luma_col, tv);
    return;
  }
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
  const int stride_A = WIENERNS_TAPS_MAX * WIENERNS_TAPS_MAX;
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

  const int k2_approx = k2_approx_level();
  int guide_reuse = 0;
  double guide_vals[K2_GUIDE_VALUES];
  K2GuideCacheEntry guide_key;
  const int try_guide_reuse =
      ((k2_approx & 4) != 0) && ((k2_approx & (1 | 2 | 8)) == 0) && is_uv &&
      num_classes == 1 && num_feat == 18 &&
      taps->layout == K2_LAYOUT_CHROMA;
  if (try_guide_reuse) {
    guide_key.valid = 1;
    guide_key.luma = rui->luma;
    guide_key.luma_stride = rui->luma_stride;
    guide_key.h_start = limits->h_start;
    guide_key.v_start = limits->v_start;
    guide_key.h_end = limits->h_end;
    guide_key.v_end = limits->v_end;
    guide_key.bit_depth = bit_depth;
    guide_key.layout = taps->layout;
    guide_key.num_feat = num_feat;
    if (rui->plane == AVM_PLANE_V) {
      const uint32_t slot =
          k2_guide_slot(rui->luma, rui->luma_stride, limits, bit_depth,
                        taps->layout, num_feat) &
          (K2_GUIDE_CACHE_SLOTS - 1);
      pthread_mutex_lock(&g_k2_guide_mutex);
      const K2GuideCacheEntry *const e = &g_k2_guide_cache[slot];
      if (e->valid && e->luma == guide_key.luma &&
          e->luma_stride == guide_key.luma_stride &&
          e->h_start == guide_key.h_start &&
          e->v_start == guide_key.v_start && e->h_end == guide_key.h_end &&
          e->v_end == guide_key.v_end &&
          e->bit_depth == guide_key.bit_depth &&
          e->layout == guide_key.layout && e->num_feat == guide_key.num_feat) {
        memcpy(guide_vals, e->values, sizeof(guide_vals));
        guide_reuse = 1;
      }
      pthread_mutex_unlock(&g_k2_guide_mutex);
    }
  }
  int16_t buf[K2_MAX_FEAT];
  int16x4_t tv[K2_MAX_POS];
  K2Acc acc;
  acc.seen = 0;
  acc.written = 0;
  acc.skip_guide = guide_reuse;
  acc.byte_mode = ((k2_approx & 8) != 0) && bit_depth == 8;
  acc.centroid = ((k2_approx & 2) != 0) && !acc.byte_mode;
  if (acc.byte_mode) acc.skip_guide = 0;
  if (acc.centroid) {
    memset(acc.cs_sum, 0, sizeof(acc.cs_sum));
    memset(acc.cs_ysum, 0, sizeof(acc.cs_ysum));
    memset(acc.cs_cnt, 0, sizeof(acc.cs_cnt));
  }
  acc.flush_groups = cache->flush_groups;
  memset(acc.cnt, 0, sizeof(acc.cnt));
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
  if (num_classes == 1 && limits->v_end > limits->v_start &&
      h_end > h_start) {
    memset(acc.A[0], 0, sizeof(acc.A[0]));
    memset(acc.b[0], 0, sizeof(acc.b[0]));
    acc.seen = 1u;
  }

  for (int i = limits->v_start; i < limits->v_end; ++i) {
    const uint16_t *dgd_row = dgd_hbd + (int64_t)i * dgd_stride;
    const uint16_t *src_row = src_hbd + (int64_t)i * src_stride;
    const uint16_t *luma_row = luma_hbd + (int64_t)i * rui->luma_stride;
    int64x2_t sse_v = vdupq_n_s64(0);
    if (num_classes == 1) {
      int j = h_start;
      while (j < h_end && (((j & 3) != 0) || j + 4 > h_end)) {
        int16_t y;
        k2_stats_pixel(taps, dgd_row + j, luma_row + j, src_row + j, num_feat,
                       buf, &y);
        k2_accumulate_fringe(&acc, 0, num_feat, A, b, buf, y);
        fringe_sse += (int64_t)y * (int64_t)y;
        ++num_pixels_in_class[0];
        ++j;
      }
      while (j + 8 <= h_end) {
        int16x8_t tv8[K2_MAX_POS];
        k2_gather8(taps, dgd_row + j, luma_row + j, j, num_feat, tv8);

        const int16x8_t dgd_ctr =
            vreinterpretq_s16_u16(vld1q_u16(dgd_row + j));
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
        const int16x4_t ylo = vget_low_s16(yv8);
        const int16x4_t yhi = vget_high_s16(yv8);
        int done = 0;
        if (acc.byte_mode) {
          if (acc.cnt[0] <= acc.flush_groups - 2) {
            k2_acc_group_pair_byte(&acc, 0, lo, hi, ylo, yhi, num_feat, A, b);
          } else {
            k2_acc_group_byte(&acc, 0, lo, ylo, num_feat, A, b);
            k2_acc_group_byte(&acc, 0, hi, yhi, num_feat, A, b);
          }
          done = 1;
        }
        if (!done && acc.centroid) {
          const int sl = k2_smooth4(lo, num_feat);
          const int sh = k2_smooth4(hi, num_feat);
          if (sl || sh) {
            if (sl) k2_acc_smooth(&acc, 0, lo, ylo, num_feat);
            else k2_acc_group_c0(&acc, lo, ylo, num_feat, A, b);
            if (sh) k2_acc_smooth(&acc, 0, hi, yhi, num_feat);
            else k2_acc_group_c0(&acc, hi, yhi, num_feat, A, b);
            done = 1;
          }
        }
        if (!done) {
          if (acc.cnt[0] <= acc.flush_groups - 2) {
            k2_acc_group_pair_c0(&acc, lo, hi, ylo, yhi, num_feat, A, b);
          } else {
            k2_acc_group_c0(&acc, lo, ylo, num_feat, A, b);
            k2_acc_group_c0(&acc, hi, yhi, num_feat, A, b);
          }
        }
        num_pixels_in_class[0] += 8;
        j += 8;
      }
      while (j + 4 <= h_end) {
        k2_gather4(taps, dgd_row + j, luma_row + j, num_feat, tv);

        const int16x4_t dgd_ctr = vreinterpret_s16_u16(vld1_u16(dgd_row + j));
        const int16x4_t src_v = vreinterpret_s16_u16(vld1_u16(src_row + j));
        const int16x4_t yv = vsub_s16(src_v, dgd_ctr);
        const int32x4_t y2 = vmull_s16(yv, yv);
        sse_v = vpadalq_s32(sse_v, y2);

        if (acc.byte_mode)
          k2_acc_group_byte(&acc, 0, tv, yv, num_feat, A, b);
        else if (acc.centroid && k2_smooth4(tv, num_feat))
          k2_acc_smooth(&acc, 0, tv, yv, num_feat);
        else
          k2_acc_group_c0(&acc, tv, yv, num_feat, A, b);
        num_pixels_in_class[0] += 4;
        j += 4;
      }
      while (j < h_end) {
        int16_t y;
        k2_stats_pixel(taps, dgd_row + j, luma_row + j, src_row + j, num_feat,
                       buf, &y);
        k2_accumulate_fringe(&acc, 0, num_feat, A, b, buf, y);
        fringe_sse += (int64_t)y * (int64_t)y;
        ++num_pixels_in_class[0];
        ++j;
      }
    } else {
      const int cell_row_idx = i >> MI_SIZE_LOG2;
      if (cell_row_idx != decoded_cell_row) {
        decoded_cell_row = cell_row_idx;
        const uint8_t *class_row =
            rui->wiener_class_id +
            (int64_t)cell_row_idx * rui->wiener_class_id_stride;
        for (int cell = 0; cell < num_cells; ++cell)
          cls_row[cell] = pc_wiener_sub_classify[class_row[cell_base + cell]];
      }
      int j = h_start;
      while (j < h_end && (((j & 3) != 0) || j + 4 > h_end)) {
        const int c_id = cls_row[(j >> MI_SIZE_LOG2) - cell_base];
        int16_t y;
        k2_stats_pixel(taps, dgd_row + j, luma_row + j, src_row + j, num_feat,
                       buf, &y);
        k2_accumulate_fringe(&acc, c_id, num_feat, A + c_id * stride_A,
                             b + c_id * stride_b, buf, y);
        fringe_sse += (int64_t)y * (int64_t)y;
        ++num_pixels_in_class[c_id];
        ++j;
      }
      while (j + 8 <= h_end) {
        const int cell = (j >> MI_SIZE_LOG2) - cell_base;
        const int c0 = cls_row[cell];
        const int c1 = cls_row[cell + 1];
        int16x8_t tv8[K2_MAX_POS];
        k2_gather8(taps, dgd_row + j, luma_row + j, j, num_feat, tv8);

        const int16x8_t dgd_ctr =
            vreinterpretq_s16_u16(vld1q_u16(dgd_row + j));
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
        const int16x4_t ylo = vget_low_s16(yv8);
        const int16x4_t yhi = vget_high_s16(yv8);
        int done = 0;
        if (acc.byte_mode) {
          if (c0 == c1 && acc.cnt[c0] <= acc.flush_groups - 2) {
            k2_acc_group_pair_byte(&acc, c0, lo, hi, ylo, yhi, num_feat,
                                   A + c0 * stride_A, b + c0 * stride_b);
          } else {
            k2_acc_group_byte(&acc, c0, lo, ylo, num_feat, A + c0 * stride_A,
                              b + c0 * stride_b);
            k2_acc_group_byte(&acc, c1, hi, yhi, num_feat, A + c1 * stride_A,
                              b + c1 * stride_b);
          }
          done = 1;
        }
        if (!done && acc.centroid) {
          const int sl = k2_smooth4(lo, num_feat);
          const int sh = k2_smooth4(hi, num_feat);
          if (sl || sh) {
            if (sl) k2_acc_smooth(&acc, c0, lo, ylo, num_feat);
            else k2_acc_group(&acc, c0, lo, ylo, num_feat, A + c0 * stride_A,
                              b + c0 * stride_b);
            if (sh) k2_acc_smooth(&acc, c1, hi, yhi, num_feat);
            else k2_acc_group(&acc, c1, hi, yhi, num_feat, A + c1 * stride_A,
                              b + c1 * stride_b);
            done = 1;
          }
        }
        if (!done) {
          if (c0 == c1 && acc.cnt[c0] <= acc.flush_groups - 2) {
            k2_acc_group_pair(&acc, c0, lo, hi, ylo, yhi, num_feat,
                              A + c0 * stride_A, b + c0 * stride_b);
          } else {
            k2_acc_group(&acc, c0, lo, ylo, num_feat, A + c0 * stride_A,
                         b + c0 * stride_b);
            k2_acc_group(&acc, c1, hi, yhi, num_feat, A + c1 * stride_A,
                         b + c1 * stride_b);
          }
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

        if (acc.byte_mode)
          k2_acc_group_byte(&acc, c_id, tv, yv, num_feat, A + c_id * stride_A,
                            b + c_id * stride_b);
        else if (acc.centroid && k2_smooth4(tv, num_feat))
          k2_acc_smooth(&acc, c_id, tv, yv, num_feat);
        else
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
        k2_accumulate_fringe(&acc, c_id, num_feat, A + c_id * stride_A,
                             b + c_id * stride_b, buf, y);
        fringe_sse += (int64_t)y * (int64_t)y;
        ++num_pixels_in_class[c_id];
        ++j;
      }
    }
    real_sse += vaddvq_s64(sse_v);
  }
  real_sse += fringe_sse;

  for (int c_id = 0; c_id < num_classes; ++c_id) {
    if ((acc.seen & (1u << c_id)) && acc.cnt[c_id] != 0) {
      if (acc.byte_mode)
        k2_flush_class_byte(&acc, c_id, num_feat, A + c_id * stride_A,
                            b + c_id * stride_b);
      else
        k2_flush_class_auto(&acc, c_id, num_feat, A + c_id * stride_A,
                            b + c_id * stride_b);
    }
  }
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    if (!(acc.written & (1u << c_id))) {
      memset(A + c_id * stride_A, 0, sizeof(*A) * stride_A);
      memset(b + c_id * stride_b, 0, sizeof(*b) * stride_b);
    }
  }

  if (acc.centroid) {
    for (int c_id = 0; c_id < num_classes; ++c_id) {
      const int64_t cnt = acc.cs_cnt[c_id];
      if (cnt == 0) continue;
      double *const Ac = A + c_id * stride_A;
      double *const bc = b + c_id * stride_b;
      const double inv = 1.0 / (double)cnt;
      double mean[K2_MAX_FEAT];
      for (int k = 0; k < num_feat; ++k)
        mean[k] = (double)acc.cs_sum[c_id][k] * inv;
      const double my = (double)acc.cs_ysum[c_id] * inv;
      const double cw = (double)cnt;
      for (int k = 0; k < num_feat; ++k) bc[k] += cw * mean[k] * my;
      for (int k = 0; k < num_feat; ++k) {
        for (int l = 0; l <= k; ++l)
          Ac[k * num_feat + l] += cw * mean[k] * mean[l];
      }
    }
  }
  if (guide_reuse) {
    int gi = 0;
    for (int k = 6; k < 18; ++k) {
      for (int l = 6; l <= k; ++l) A[k * num_feat + l] = guide_vals[gi++];
    }
  }
  for (int c_id = 0; c_id < num_classes; ++c_id) {
    for (int k = 0; k < num_feat; ++k) {
      for (int l = k + 1; l < num_feat; ++l) {
        A[k * num_feat + l + c_id * stride_A] =
            A[l * num_feat + k + c_id * stride_A];
      }
    }
  }
  if (try_guide_reuse && rui->plane == AVM_PLANE_U) {
    const uint32_t slot =
        k2_guide_slot(rui->luma, rui->luma_stride, limits, bit_depth,
                      taps->layout, num_feat) &
        (K2_GUIDE_CACHE_SLOTS - 1);
    K2GuideCacheEntry entry = guide_key;
    int gi = 0;
    for (int k = 6; k < 18; ++k) {
      for (int l = 6; l <= k; ++l) entry.values[gi++] = A[k * num_feat + l];
    }
    pthread_mutex_lock(&g_k2_guide_mutex);
    g_k2_guide_cache[slot] = entry;
    pthread_mutex_unlock(&g_k2_guide_mutex);
  }
  return real_sse;
}
