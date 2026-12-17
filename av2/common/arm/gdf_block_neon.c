/*
 * Copyright (c) 2025, Alliance for Open Media. All rights reserved.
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

#include "config/av2_rtcd.h"
#include "av2/common/gdf_block.h"
#include "avm_dsp/avm_dsp_common.h"
#include "avm_ports/mem.h"

// Apply the final GDF scaling/compensation to a block. The C reference stores
// the scaled error in int16 before taking its magnitude, so keep that narrow
// wrapping product and only widen afterwards.
void gdf_compensation_unit_neon(uint16_t *rec_pnt, const int rec_stride,
                                int16_t *err_pnt, const int err_stride,
                                const int err_shift, const int scale,
                                const int pxl_max, const int blk_height,
                                const int blk_width) {
  const int err_shift_half = err_shift > 0 ? 1 << (err_shift - 1) : 0;
  const int16x8_t v_scale = vdupq_n_s16((int16_t)scale);
  const int32x4_t v_half = vdupq_n_s32(err_shift_half);
  const int32x4_t v_zero = vdupq_n_s32(0);
  const int32x4_t v_pxl_max = vdupq_n_s32(pxl_max);
  const int32x4_t v_shift = vdupq_n_s32(-err_shift);

  for (int i = 0; i < blk_height; i++) {
    int j = 0;
    for (; j + 8 <= blk_width; j += 8) {
      const int16x8_t v_err = vld1q_s16(err_pnt + j);
      const int16x8_t v_prod = vmulq_s16(v_err, v_scale);
      const int32x4_t p_lo = vmovl_s16(vget_low_s16(v_prod));
      const int32x4_t p_hi = vmovl_s16(vget_high_s16(v_prod));
      const int32x4_t mag_lo =
          vshlq_s32(vaddq_s32(vabsq_s32(p_lo), v_half), v_shift);
      const int32x4_t mag_hi =
          vshlq_s32(vaddq_s32(vabsq_s32(p_hi), v_half), v_shift);
      const uint32x4_t neg_lo = vcltzq_s32(p_lo);
      const uint32x4_t neg_hi = vcltzq_s32(p_hi);
      const int32x4_t adj_lo = vbslq_s32(neg_lo, vnegq_s32(mag_lo), mag_lo);
      const int32x4_t adj_hi = vbslq_s32(neg_hi, vnegq_s32(mag_hi), mag_hi);

      const uint16x8_t v_rec = vld1q_u16(rec_pnt + j);
      const int32x4_t rec_lo = vaddq_s32(adj_lo, vreinterpretq_s32_u32(
                                                    vmovl_u16(vget_low_u16(v_rec))));
      const int32x4_t rec_hi = vaddq_s32(adj_hi, vreinterpretq_s32_u32(
                                                    vmovl_u16(vget_high_u16(v_rec))));
      const int32x4_t clip_lo =
          vminq_s32(vmaxq_s32(rec_lo, v_zero), v_pxl_max);
      const int32x4_t clip_hi =
          vminq_s32(vmaxq_s32(rec_hi, v_zero), v_pxl_max);
      const uint16x8_t out =
          vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(clip_lo)),
                       vmovn_u32(vreinterpretq_u32_s32(clip_hi)));
      vst1q_u16(rec_pnt + j, out);
    }
    for (; j < blk_width; j++) {
      int16_t res_pxl = (int16_t)(scale * err_pnt[j]);
      if (res_pxl > 0) {
        res_pxl = (int16_t)((res_pxl + err_shift_half) >> err_shift);
      } else {
        res_pxl = (int16_t)(-(((-res_pxl) + err_shift_half) >> err_shift));
      }
      rec_pnt[j] = (uint16_t)clamp(res_pxl + rec_pnt[j], 0, pxl_max);
    }
    rec_pnt += rec_stride;
    err_pnt += err_stride;
  }
}

// Scalar version of the C normalisation macro, kept in sync with
// gdf_inference_unit_c().
static inline int32_t gdf_norm_idx_scalar(int32_t v, int32_t scale,
                                          int32_t shift, int32_t half,
                                          int32_t idx_min) {
  int32_t t;
  if (v > 0) {
    t = (scale * v + half) >> shift;
  } else {
    t = -((scale * (-v) + half) >> shift);
  }
  return t - idx_min;
}

static inline int32_t gdf_clip_i32(int32_t v, int32_t lo, int32_t hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

// Look up one int16 per pixel from a 4-entry (per class) int16 table using
// the pre-built byte index vector (2 bytes per pixel).
static inline int16x8_t gdf_lookup_s16(const int16_t *tab, uint8x16_t idx) {
  uint8x16x2_t tbl;
  tbl.val[0] =
      vreinterpretq_u8_s16(vcombine_s16(vld1_s16(tab), vdup_n_s16(0)));
  tbl.val[1] = vdupq_n_u8(0);
  return vreinterpretq_s16_u8(vqtbl2q_u8(tbl, idx));
}

/*!\brief NEON implementation of gdf_inference_unit.
 *
 * Processes the block in groups of 8 pixels horizontally.  For widths that are
 * not a multiple of 8 the scalar C implementation is used, since the encoder
 * always calls this with GDF_TEST_STRIPE_SIZE-wide (64) units and the odd
 * remainder only appears at the right frame/tile edge.
 */
void gdf_inference_unit_neon(
    const int i_min, const int i_max, const int j_min, const int j_max,
    const int qp_idx, const uint16_t *rec_pnt, const int rec_stride,
    uint16_t *const *gdf_lap_pnt, const int gdf_lap_stride,
    const uint32_t *gdf_cls_pnt, const int gdf_cls_stride, int16_t *err_pnt,
    const int err_stride, const int pxl_shift, const int ref_dst_idx) {
  const int blk_height = i_max - i_min;
  const int blk_width = j_max - j_min;
  if ((blk_width & 7) != 0) {
    gdf_inference_unit_c(i_min, i_max, j_min, j_max, qp_idx, rec_pnt,
                         rec_stride, gdf_lap_pnt, gdf_lap_stride, gdf_cls_pnt,
                         gdf_cls_stride, err_pnt, err_stride, pxl_shift,
                         ref_dst_idx);
    return;
  }

  const int is_intra = ref_dst_idx == 0 ? 1 : 0;
  const int gdf_frm_max =
      is_intra ? GDF_NET_LUT_IDX_INTRA_MAX : GDF_NET_LUT_IDX_INTER_MAX;
  const int gdf_idx_min = -(gdf_frm_max >> 1);
  const int gdf_idx_max = gdf_frm_max - 1 + gdf_idx_min;
  const int gdf_idx_scale = AVMMAX(-gdf_idx_min, gdf_idx_max);
  const int32_t gdf_shift =
      GDF_TEST_INP_PREC - GDF_TRAIN_INP_PREC + GDF_TRAIN_PAR_SCALE_LOG2;
  const int32_t gdf_shift_half = 1 << (gdf_shift - 1);

  const int16_t *alpha, *weight;
  const int32_t *bias;
  const int8_t *gdftable;
  if (is_intra) {
    alpha = gdf_intra_alpha_table[qp_idx];
    weight = gdf_intra_weight_table[qp_idx];
    bias = gdf_intra_bias_table[qp_idx];
    gdftable = gdf_intra_error_table[qp_idx];
  } else {
    const int inter_ref_dst_idx = ref_dst_idx - 1;
    alpha = gdf_inter_alpha_table[inter_ref_dst_idx][qp_idx];
    weight = gdf_inter_weight_table[inter_ref_dst_idx][qp_idx];
    bias = gdf_inter_bias_table[inter_ref_dst_idx][qp_idx];
    gdftable = gdf_inter_error_table[inter_ref_dst_idx][qp_idx];
  }

  int gdf_idx_offset[GDF_NET_LUT_IDX_NUM];
  for (int idx = 0; idx < GDF_NET_LUT_IDX_NUM; idx++) {
    gdf_idx_offset[idx] = 1;
    for (int r_idx = 0; r_idx < GDF_NET_LUT_IDX_NUM - 1 - idx; r_idx++) {
      gdf_idx_offset[idx] *= gdf_frm_max;
    }
  }

  const int16x8_t min_inp = vdupq_n_s16(-(1 << (GDF_TEST_INP_PREC - 1)));
  const int16x8_t max_inp = vdupq_n_s16((1 << (GDF_TEST_INP_PREC - 1)) - 1);
  const int16x8_t shift16 = vdupq_n_s16((int16_t)pxl_shift);
  const uint32x4_t shift32 = vdupq_n_u32((uint32_t)pxl_shift);

  for (int i = 0; i < blk_height; i++) {
    const uint16_t *rec_row = rec_pnt + i * rec_stride;
    const uint32_t *cls_row = gdf_cls_pnt + (i >> 1) * gdf_cls_stride;
    int16_t *err_row = err_pnt + i * err_stride;
    const uint16_t *lap_row[GDF_NET_INP_GRD_NUM];
    for (int g = 0; g < GDF_NET_INP_GRD_NUM; g++) {
      lap_row[g] = gdf_lap_pnt[g] + (i >> 1) * gdf_lap_stride;
    }

    for (int j = 0; j < blk_width; j += 8) {
      // Per-pixel class (0..3) and the expanded 2-byte-per-pixel index used by
      // the 4-entry int16 table lookups.
      const uint32x4_t cls_words = vld1q_u32(cls_row + (j >> 1));
      const uint16x4_t cls_n = vmovn_u32(cls_words);
      const uint16x8_t cls_pairs =
          vcombine_u16(vzip1_u16(cls_n, cls_n), vzip2_u16(cls_n, cls_n));
      const uint8x8_t cls8 = vmovn_u16(cls_pairs);
      const uint8x8_t idx_lo = vshl_n_u8(cls8, 1);
      const uint8x8_t idx_hi = vadd_u8(idx_lo, vdup_n_u8(1));
      const uint8x16_t idx16 =
          vcombine_u8(vzip1_u8(idx_lo, idx_hi), vzip2_u8(idx_lo, idx_hi));

      const uint16x8_t rec_u16 = vld1q_u16(rec_row + j);
      const int16x8_t rec16 = vreinterpretq_s16_u16(rec_u16);

      int32x4_t acc0_lo = vdupq_n_s32(0), acc0_hi = vdupq_n_s32(0);
      int32x4_t acc1_lo = vdupq_n_s32(0), acc1_hi = vdupq_n_s32(0);
      int32x4_t acc2_lo = vdupq_n_s32(0), acc2_hi = vdupq_n_s32(0);

      for (int k = 0; k < GDF_OPTS_INP_TOT; k++) {
        const int16x8_t clip_max =
            gdf_lookup_s16(alpha + k * GDF_TRAIN_CLS_NUM, idx16);
        const int16x8_t clip_min = vnegq_s16(clip_max);
        int16x8_t inp;

        if (k < GDF_NET_INP_REC_NUM) {
          const uint16_t *s_fwd =
              rec_row + j +
              (gdf_guided_sample_coordinates_fwd[k][0] * rec_stride) +
              gdf_guided_sample_coordinates_fwd[k][1];
          const uint16_t *s_bwd =
              rec_row + j +
              (gdf_guided_sample_coordinates_bwd[k][0] * rec_stride) +
              gdf_guided_sample_coordinates_bwd[k][1];
          int16x8_t df = vsubq_s16(vreinterpretq_s16_u16(vld1q_u16(s_fwd)),
                                   rec16);
          int16x8_t db = vsubq_s16(vreinterpretq_s16_u16(vld1q_u16(s_bwd)),
                                   rec16);
          df = vshlq_s16(df, shift16);
          db = vshlq_s16(db, shift16);
          df = vminq_s16(vmaxq_s16(df, clip_min), clip_max);
          db = vminq_s16(vmaxq_s16(db, clip_min), clip_max);
          inp = vaddq_s16(df, db);
          inp = vminq_s16(vmaxq_s16(inp, min_inp), max_inp);
        } else {
          const uint16x8_t lap =
              vld1q_u16(lap_row[k - GDF_NET_INP_REC_NUM] + j);
          uint32x4_t lo = vshlq_u32(vmovl_u16(vget_low_u16(lap)), shift32);
          uint32x4_t hi = vshlq_u32(vmovl_high_u16(lap), shift32);
          lo = vshrq_n_u32(lo, GDF_TRAIN_GRD_SHIFT);
          hi = vshrq_n_u32(hi, GDF_TRAIN_GRD_SHIFT);
          int16x8_t s16 = vreinterpretq_s16_u16(
              vcombine_u16(vmovn_u32(lo), vmovn_u32(hi)));
          inp = vminq_s16(vmaxq_s16(s16, clip_min), clip_max);
        }

        const int16x4_t in_lo = vget_low_s16(inp);
        const int16_t *w0 = weight + k * GDF_TRAIN_CLS_NUM;
        const int16x8_t w0v = gdf_lookup_s16(w0, idx16);
        const int16x8_t w1v =
            gdf_lookup_s16(w0 + GDF_OPTS_INP_TOT * GDF_TRAIN_CLS_NUM, idx16);
        const int16x8_t w2v =
            gdf_lookup_s16(w0 + 2 * GDF_OPTS_INP_TOT * GDF_TRAIN_CLS_NUM,
                           idx16);
        acc0_lo = vmlal_s16(acc0_lo, in_lo, vget_low_s16(w0v));
        acc0_hi = vmlal_high_s16(acc0_hi, inp, w0v);
        acc1_lo = vmlal_s16(acc1_lo, in_lo, vget_low_s16(w1v));
        acc1_hi = vmlal_high_s16(acc1_hi, inp, w1v);
        acc2_lo = vmlal_s16(acc2_lo, in_lo, vget_low_s16(w2v));
        acc2_hi = vmlal_high_s16(acc2_hi, inp, w2v);
      }

      int32_t acc_buf[GDF_NET_LUT_IDX_NUM][8];
      vst1q_s32(acc_buf[0], acc0_lo);
      vst1q_s32(acc_buf[0] + 4, acc0_hi);
      vst1q_s32(acc_buf[1], acc1_lo);
      vst1q_s32(acc_buf[1] + 4, acc1_hi);
      vst1q_s32(acc_buf[2], acc2_lo);
      vst1q_s32(acc_buf[2] + 4, acc2_hi);

      uint8_t cls_out[8];
      vst1_u8(cls_out, cls8);
      for (int t = 0; t < 8; t++) {
        const int cls_idx = cls_out[t];
        int tb_idx = 0;
        for (int idx = 0; idx < GDF_NET_LUT_IDX_NUM; idx++) {
          int32_t v = acc_buf[idx][t] + bias[cls_idx + GDF_TRAIN_CLS_NUM * idx];
          const int32_t q =
              gdf_norm_idx_scalar(v, gdf_idx_scale, gdf_shift, gdf_shift_half,
                                  gdf_idx_min);
          const int32_t qc = gdf_clip_i32(q, 0, gdf_frm_max - 1);
          tb_idx += qc * gdf_idx_offset[idx];
        }
        err_row[j + t] = (int16_t)gdftable[tb_idx];
      }
    }
  }
}
