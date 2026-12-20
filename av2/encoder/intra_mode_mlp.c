/*
 * Copyright (c) 2024, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this file, you can obtain it at
 * aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "avm_dsp/avm_dsp_common.h"

#include "av2/common/enums.h"
#include "av2/encoder/intra_mode_mlp.h"
#include "av2/encoder/intra_mode_mlp_weights.h"
#include "avm_ports/avm_once.h"

#include "config/avm_config.h"
#include "config/av2_rtcd.h"

// Reference 32-bin HOG angle classification (matches the original atan2f
// formulation, including its floating-point rounding at bin transitions).
static int intra_mlp_hog_bin_ref(int dx, int dy) {
  float angle = atan2f((float)dy, (float)dx);
  if (angle < 0) angle += 3.14159265f;
  int bin = (int)(angle * 32.0f / 3.14159265f);
  if (bin >= 32) bin = 31;
  if (bin < 0) bin = 0;
  return bin;
}

// Certified slope boundaries tan(k*pi/32) (k=1..15) for the 32-bin HOG
// convention, with low/high margin arrays covering atan2f rounding near a
// transition.  Integer slopes within the margin use the reference path.
static const float intra_mlp_hog_slope[16] = {
  0x0p+0, 0x1.936bb8p-4, 0x1.975f5ep-3, 0x1.36a084p-2,
  0x1.a8279ap-2, 0x1.11ab72p-1, 0x1.561b82p-1, 0x1.a43002p-1,
  0x1p+0, 0x1.37efd8p+0, 0x1.7f218ep+0, 0x1.def13cp+0,
  0x1.3504f4p+1, 0x1.a5f59ep+1, 0x1.41bfeep+2, 0x1.44e6c6p+3
};
static const float intra_mlp_hog_low[17] = {
  0x0p+0, 0x1.936dd6p-4, 0x1.976076p-3, 0x1.36a116p-2,
  0x1.a82838p-2, 0x1.11abc8p-1, 0x1.561be4p-1, 0x1.a43072p-1,
  0x1.000044p+0, 0x1.37f02cp+0, 0x1.7f21fap+0, 0x1.def1d2p+0,
  0x1.350566p+1, 0x1.a5f666p+1, 0x1.41c0cap+2, 0x1.44e87ap+3,
  0x0p+0
};
static const float intra_mlp_hog_high[17] = {
  -0x1.0c6f7ap-19, 0x1.93699ap-4, 0x1.975e46p-3, 0x1.369ff2p-2,
  0x1.a826fcp-2, 0x1.11ab1cp-1, 0x1.561b2p-1, 0x1.a42f92p-1,
  0x1.ffff7ap-1, 0x1.37ef84p+0, 0x1.7f2122p+0, 0x1.def0a6p+0,
  0x1.350482p+1, 0x1.a5f4d6p+1, 0x1.41bf12p+2, 0x1.44e512p+3,
  1.0f / 0.0f
};

static inline int intra_mlp_hog_bin(int dx, int dy) {
  if (dy == 0) return dx > 0 ? 0 : 31;
  const int ax = dx < 0 ? -dx : dx;
  const int ay = dy < 0 ? -dy : dy;
  // Legal AV2 bit depths (<=12) bound Sobel outputs to +/-16380.
  if (ax > 16380 || ay > 16380) return intra_mlp_hog_bin_ref(dx, dy);
  const int obtuse = (dx < 0) != (dy < 0);
  // tan(8*pi/32) == 1 exactly, which is a common diagonal-edge ratio.
  if (ax == ay) return obtuse ? 24 : 8;
  const float q = (float)ay / (float)ax;
  int k = 0;
  k = (q >= intra_mlp_hog_slope[8]) ? 8 : k;
  k += (q >= intra_mlp_hog_slope[k + 4]) ? 4 : 0;
  k += (q >= intra_mlp_hog_slope[k + 2]) ? 2 : 0;
  k += (q >= intra_mlp_hog_slope[k + 1]) ? 1 : 0;
  if (q >= intra_mlp_hog_low[k] && q < intra_mlp_hog_high[k + 1])
    return obtuse ? 31 - k : k;
  return intra_mlp_hog_bin_ref(dx, dy);
}

#if defined(__ARM_NEON)
static inline void intra_mlp_sobel8(const uint16_t *top, const uint16_t *mid,
                                    const uint16_t *bot, int c, int16_t *dxs,
                                    int16_t *dys) {
  const int16x8_t tl = vreinterpretq_s16_u16(vld1q_u16(top + c - 1));
  const int16x8_t tm = vreinterpretq_s16_u16(vld1q_u16(top + c));
  const int16x8_t tr = vreinterpretq_s16_u16(vld1q_u16(top + c + 1));
  const int16x8_t ml = vreinterpretq_s16_u16(vld1q_u16(mid + c - 1));
  const int16x8_t mr = vreinterpretq_s16_u16(vld1q_u16(mid + c + 1));
  const int16x8_t bl = vreinterpretq_s16_u16(vld1q_u16(bot + c - 1));
  const int16x8_t bm = vreinterpretq_s16_u16(vld1q_u16(bot + c));
  const int16x8_t br = vreinterpretq_s16_u16(vld1q_u16(bot + c + 1));
  const int16x8_t right = vaddq_s16(vaddq_s16(tr, vshlq_n_s16(mr, 1)), br);
  const int16x8_t left = vaddq_s16(vaddq_s16(tl, vshlq_n_s16(ml, 1)), bl);
  const int16x8_t bottom = vaddq_s16(vaddq_s16(bl, vshlq_n_s16(bm, 1)), br);
  const int16x8_t topw = vaddq_s16(vaddq_s16(tl, vshlq_n_s16(tm, 1)), tr);
  vst1q_s16(dxs, vsubq_s16(right, left));
  vst1q_s16(dys, vsubq_s16(bottom, topw));
}
#endif

#if defined(__ARM_NEON)
// Classify four regular gradients at once with a vector FP32 divide and
// independent comparisons against the ordered slope cuts. Special axes,
// diagonals and margin checks stay scalar and votes are committed in raster
// order so floating-point accumulation is unchanged.
static inline void intra_mlp_hog_add4(float *hog, float *hog_total,
                                      const int *dxs, const int *dys) {
  const int32x4_t vdx = vld1q_s32(dxs);
  const int32x4_t vdy = vld1q_s32(dys);
  const uint32x4_t ax = vabsq_s32(vdx);
  const uint32x4_t ay = vabsq_s32(vdy);
  const float32x4_t fax = vcvtq_f32_s32(vreinterpretq_s32_u32(ax));
  const float32x4_t fay = vcvtq_f32_s32(vreinterpretq_s32_u32(ay));
  const float32x4_t qv = vdivq_f32(fay, fax);
  int32x4_t kv = vdupq_n_s32(0);
  for (int i = 1; i < 16; i++) {
    const uint32x4_t m = vcgeq_f32(qv, vdupq_n_f32(intra_mlp_hog_slope[i]));
    kv = vsubq_s32(kv, vreinterpretq_s32_u32(m));
  }
  float qs[4];
  int ks[4];
  vst1q_f32(qs, qv);
  vst1q_s32(ks, kv);
  for (int i = 0; i < 4; i++) {
    const int dx = dxs[i];
    const int dy = dys[i];
    if (dx == 0 && dy == 0) continue;
    const int mag = abs(dx) + abs(dy);
    *hog_total += mag;
    if (dx == 0) {
      hog[0] += mag / 2;
      hog[31] += mag / 2;
    } else {
      const int axv = dx < 0 ? -dx : dx;
      const int ayv = dy < 0 ? -dy : dy;
      const int obtuse = (dx < 0) != (dy < 0);
      int bin;
      if (dy == 0) {
        bin = dx > 0 ? 0 : 31;
      } else if (axv == ayv) {
        bin = obtuse ? 24 : 8;
      } else if (axv > 16380 || ayv > 16380) {
        bin = intra_mlp_hog_bin_ref(dx, dy);
      } else if (qs[i] >= intra_mlp_hog_low[ks[i]] &&
                 qs[i] < intra_mlp_hog_high[ks[i] + 1]) {
        bin = obtuse ? 31 - ks[i] : ks[i];
      } else {
        bin = intra_mlp_hog_bin_ref(dx, dy);
      }
      hog[bin] += mag;
    }
  }
}
#endif

static inline void intra_mlp_hog_add(float *hog, float *hog_total, int dx,
                                     int dy) {
  if (dx == 0 && dy == 0) return;
  const int mag = abs(dx) + abs(dy);
  *hog_total += mag;
  if (dx == 0) {
    hog[0] += mag / 2;
    hog[31] += mag / 2;
  } else {
    const int bin = intra_mlp_hog_bin(dx, dy);
    hog[bin] += mag;
  }
}

static float intra_mlp_norm_lut[3][4096];
static void intra_mlp_init_norm_lut(void) {
  for (int d = 0; d < 3; d++) {
    const int bd = 8 + 2 * d;
    const int maxv = (1 << bd) - 1;
    const float denom = (float)maxv;
    for (int v = 0; v <= maxv; v++)
      intra_mlp_norm_lut[d][v] = (float)v / denom;
  }
}


#if ARCH_X86
// On 32-bit x86, scalar float operations run on the x87 unit, which rounds to
// 64 bits by default. Round to 24 bits like the SSE float operations of the
// SIMD kernels, so av2_intra_mlp_layer() gives the same results whether the C
// or a SIMD version is used. x86-64 already does scalar float math in SSE.
#include "avm_ports/x86.h"
#define FLOATING_POINT_SET_SINGLE_PRECISION \
  unsigned short x87_orig_mode = x87_set_single_precision();
#define FLOATING_POINT_RESTORE_PRECISION x87_set_control_word(x87_orig_mode);
#else
#define FLOATING_POINT_SET_SINGLE_PRECISION
#define FLOATING_POINT_RESTORE_PRECISION
#endif  // ARCH_X86

// GCC and Clang switch off fusing floating-point a * b + c into FMA instruction
// using option '-ffp-contract=off'. For MSVC 2022 and newer, /fp:precise is the
// default and does not fuse. For MSVC 2019 and older, pragma directive
// addresses this.
#if !defined(__clang__) && defined(_MSC_VER) && _MSC_VER < 1930
#pragma fp_contract(off)
#endif

void intra_mode_mlp_prepare_features(
    const uint16_t *src, int src_stride, int bd, int bw, int bh, int qp,
    int neighbor_above_mode, int neighbor_above_delta, int neighbor_left_mode,
    int neighbor_left_delta, int is_inter_frame, float *features) {
  // Nearest-neighbor downsample to 8x8.  Legal bit depths (8/10/12) use a
  // table built with the original float division for exact results.
  const int lut_idx = (bd == 8) ? 0 : (bd == 10) ? 1 : (bd == 12) ? 2 : -1;
  const float pixel_norm = (float)((1 << bd) - 1);
  if (lut_idx >= 0) {
    avm_once(intra_mlp_init_norm_lut);
    const float *const norm_lut = intra_mlp_norm_lut[lut_idx];
    const int area = bw * bh;
    if (bw == 4 && area > 32) {
      // Four unique columns are each repeated twice by the nearest-neighbor
      // mapping (c * 4) >> 3.
      for (int r = 0; r < 8; r++) {
        const int src_r = (r * bh) >> 3;
        const uint16_t *const row = src + src_r * src_stride;
        const float f0 = norm_lut[row[0]];
        const float f1 = norm_lut[row[1]];
        const float f2 = norm_lut[row[2]];
        const float f3 = norm_lut[row[3]];
        float *const dst = features + r * 8;
        dst[0] = f0;
        dst[1] = f0;
        dst[2] = f1;
        dst[3] = f1;
        dst[4] = f2;
        dst[5] = f2;
        dst[6] = f3;
        dst[7] = f3;
      }
    } else if (bh == 4 && area > 32) {
      // Four unique rows are each repeated twice by (r * 4) >> 3.
      for (int r = 0; r < 4; r++) {
        const uint16_t *const row = src + r * src_stride;
        float *const dst0 = features + (2 * r) * 8;
        float *const dst1 = features + (2 * r + 1) * 8;
        for (int c = 0; c < 8; c++) {
          const int src_c = (c * bw) >> 3;
          const float v = norm_lut[row[src_c]];
          dst0[c] = v;
          dst1[c] = v;
        }
      }
    } else {
      for (int r = 0; r < 8; r++) {
        const int src_r = (r * bh) >> 3;
        for (int c = 0; c < 8; c++) {
          const int src_c = (c * bw) >> 3;
          features[r * 8 + c] = norm_lut[src[src_r * src_stride + src_c]];
        }
      }
    }
  } else {
    for (int r = 0; r < 8; r++) {
      const int src_r = (r * bh) >> 3;
      for (int c = 0; c < 8; c++) {
        const int src_c = (c * bw) >> 3;
        features[r * 8 + c] =
            (float)src[src_r * src_stride + src_c] / pixel_norm;
      }
    }
  }

  // Neighbor mode features (normalized)
  int above_mode = (neighbor_above_mode < 0) ? 13 : neighbor_above_mode;
  int left_mode = (neighbor_left_mode < 0) ? 13 : neighbor_left_mode;
  int above_delta = (neighbor_above_mode < 0) ? 0 : neighbor_above_delta;
  int left_delta = (neighbor_left_mode < 0) ? 0 : neighbor_left_delta;

  features[64] = (float)above_mode / MLP_NORM_NEIGHBOR_MODE;
  features[65] =
      ((float)above_delta + MLP_NORM_DELTA_OFFSET) / MLP_NORM_DELTA_RANGE;
  features[66] = (float)left_mode / MLP_NORM_NEIGHBOR_MODE;
  features[67] =
      ((float)left_delta + MLP_NORM_DELTA_OFFSET) / MLP_NORM_DELTA_RANGE;

  // Block size and QP (normalized)
  features[68] = (float)bw / MLP_NORM_BW;
  features[69] = (float)bh / MLP_NORM_BH;
  features[70] = (float)qp / MLP_NORM_QP;

  // is_inter_frame flag (binary, no normalization)
  features[71] = (float)is_inter_frame;

  // HOG 32-bin histogram, appended after the 72 base features above.
  float *hog = &features[72];
  for (int i = 0; i < 32; i++) hog[i] = 0.0f;
  float hog_total = 0.1f;
#if defined(__ARM_NEON)
  int dxrow[MAX_SB_SIZE], dyrow[MAX_SB_SIZE];
#endif
  for (int r = 1; r < bh - 1; r++) {
    const uint16_t *const top = src + (r - 1) * src_stride;
    const uint16_t *const mid = src + r * src_stride;
    const uint16_t *const bot = src + (r + 1) * src_stride;
    int c = 1;
#if defined(__ARM_NEON)
    if (bd <= 12) {
      int n = 0;
      const int rem_base = bw - 9;
      for (; c + 7 <= bw - 2; c += 8) {
        int16_t dxs[8], dys[8];
        intra_mlp_sobel8(top, mid, bot, c, dxs, dys);
        for (int k = 0; k < 8; k++) {
          dxrow[n] = dxs[k];
          dyrow[n] = dys[k];
          n++;
        }
      }
      const int rem = (bw - 1) - c;
      if (rem > 0 && bw >= 16) {
        int16_t dxs[8], dys[8];
        intra_mlp_sobel8(top, mid, bot, rem_base, dxs, dys);
        for (int k = 8 - rem; k < 8; k++) {
          dxrow[n] = dxs[k];
          dyrow[n] = dys[k];
          n++;
        }
        c = bw - 1;
      }
      for (; c < bw - 1; c++) {
        const int dx = (int)top[c + 1] + 2 * (int)mid[c + 1] + (int)bot[c + 1] -
                       (int)top[c - 1] - 2 * (int)mid[c - 1] - (int)bot[c - 1];
        const int dy = (int)bot[c - 1] + 2 * (int)bot[c] + (int)bot[c + 1] -
                       (int)top[c - 1] - 2 * (int)top[c] - (int)top[c + 1];
        dxrow[n] = dx;
        dyrow[n] = dy;
        n++;
      }
      int k = 0;
      for (; k + 4 <= n; k += 4)
        intra_mlp_hog_add4(hog, &hog_total, dxrow + k, dyrow + k);
      for (; k < n; k++)
        intra_mlp_hog_add(hog, &hog_total, dxrow[k], dyrow[k]);
      continue;
    }
#endif
    for (; c < bw - 1; c++) {
      const int dx = (int)top[c + 1] + 2 * (int)mid[c + 1] + (int)bot[c + 1] -
                     (int)top[c - 1] - 2 * (int)mid[c - 1] - (int)bot[c - 1];
      const int dy = (int)bot[c - 1] + 2 * (int)bot[c] + (int)bot[c + 1] -
                     (int)top[c - 1] - 2 * (int)top[c] - (int)top[c + 1];
      intra_mlp_hog_add(hog, &hog_total, dx, dy);
    }
  }
  for (int i = 0; i < 32; i++) hog[i] /= hog_total;
}

// Scalar reference implementation of one fully-connected layer. Eight outputs
// are accumulated side by side; each keeps the order bias, input 0, input 1,
// ..., so the results do not depend on how many are done at once.
void av2_intra_mlp_layer_c(const float *input, int in_dim, const float *weights,
                           const float *bias, float *output, int out_dim,
                           int apply_relu) {
  int i = 0;
  for (; i + 8 <= out_dim; i += 8) {
    float sum[8];
    for (int k = 0; k < 8; k++) sum[k] = bias[i + k];
    for (int j = 0; j < in_dim; j++) {
      const float in = input[j];
      const float *w = &weights[j * out_dim + i];
      for (int k = 0; k < 8; k++) sum[k] += in * w[k];
    }
    for (int k = 0; k < 8; k++)
      output[i + k] = apply_relu ? AVMMAX(sum[k], 0.0f) : sum[k];
  }
  for (; i < out_dim; i++) {
    float sum = bias[i];
    for (int j = 0; j < in_dim; j++) sum += input[j] * weights[j * out_dim + i];
    output[i] = apply_relu ? AVMMAX(sum, 0.0f) : sum;
  }
}

void intra_mode_mlp_predict(const float *features, float *logits) {
  float h1[MLP_H1_DIM], h2[MLP_H2_DIM], h3[MLP_H3_DIM];
  FLOATING_POINT_SET_SINGLE_PRECISION
  av2_intra_mlp_layer(features, MLP_INPUT_DIM, mlp_w1, mlp_b1, h1, MLP_H1_DIM,
                      1);
  av2_intra_mlp_layer(h1, MLP_H1_DIM, mlp_w2, mlp_b2, h2, MLP_H2_DIM, 1);
  av2_intra_mlp_layer(h2, MLP_H2_DIM, mlp_w3, mlp_b3, h3, MLP_H3_DIM, 1);
  // Layer 4: outputs 0..11 in three vectors; output 12 stays scalar.  Each
  // lane keeps the scalar layer's sequential j order and fused multiply-add
  // contraction.
#if defined(__ARM_NEON)
  float32x4_t sum0 = vld1q_f32(&mlp_b4[0]);
  float32x4_t sum1 = vld1q_f32(&mlp_b4[4]);
  float32x4_t sum2 = vld1q_f32(&mlp_b4[8]);
  for (int j = 0; j < MLP_H3_DIM; j++) {
    const float *const w = &mlp_w4[j * MLP_OUTPUT_DIM];
    const float32x4_t hj = vdupq_n_f32(h3[j]);
    sum0 = vmlaq_f32(sum0, hj, vld1q_f32(w));
    sum1 = vmlaq_f32(sum1, hj, vld1q_f32(w + 4));
    sum2 = vmlaq_f32(sum2, hj, vld1q_f32(w + 8));
  }
  vst1q_f32(&logits[0], sum0);
  vst1q_f32(&logits[4], sum1);
  vst1q_f32(&logits[8], sum2);
  float sum12 = mlp_b4[12];
  for (int j = 0; j < MLP_H3_DIM; j++)
    sum12 += h3[j] * mlp_w4[j * MLP_OUTPUT_DIM + 12];
  logits[12] = sum12;
#else
  for (int i = 0; i < MLP_OUTPUT_DIM; i++) {
    float sum = mlp_b4[i];
    for (int j = 0; j < MLP_H3_DIM; j++)
      sum += h3[j] * mlp_w4[j * MLP_OUTPUT_DIM + i];
    logits[i] = sum;
  }
#endif
  FLOATING_POINT_RESTORE_PRECISION
}

void intra_mode_mlp_get_topk(const float *logits, int k, int *modes) {
  if (k <= 0) return;
  // One pass maintains up to k qualified entries (logit > -1e30f) in
  // descending score order with smaller-index tie breaking; logits that are
  // NaN, infinite-negative or <= -1e30f are collected in index order to
  // reproduce the original repeated-scan fallback exactly.
  float top_val[MLP_OUTPUT_DIM];
  int top_idx[MLP_OUTPUT_DIM];
  int unq_idx[MLP_OUTPUT_DIM];
  int n_top = 0, n_unq = 0;
  for (int i = 0; i < MLP_OUTPUT_DIM; i++) {
    const float v = logits[i];
    if (v > -1e30f) {
      if (n_top == k) {
        if (!(v > top_val[k - 1])) continue;
        n_top--;
      }
      int pos = n_top;
      while (pos > 0 && v > top_val[pos - 1]) {
        top_val[pos] = top_val[pos - 1];
        top_idx[pos] = top_idx[pos - 1];
        pos--;
      }
      top_val[pos] = v;
      top_idx[pos] = i;
      n_top++;
    } else {
      unq_idx[n_unq++] = i;
    }
  }
  int n = 0;
  for (int i = 0; i < n_top && n < k; i++) modes[n++] = top_idx[i];
  for (int i = 0; i < n_unq && n < k; i++) modes[n++] = unq_idx[i];
}
