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
#include <stdio.h>
#include <limits.h>

#include "config/avm_config.h"
#include "config/avm_dsp_rtcd.h"
#include "config/avm_scale_rtcd.h"

#include "avm/avm_integer.h"
#include "avm_dsp/blend.h"

#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/mvref_common.h"
#include "av2/common/reconinter.h"
#include "av2/common/reconintra.h"
#include "av2/encoder/reconinter_enc.h"
#include "av2/common/pred_sse_cache.h"

typedef struct {
  int valid;
  const struct scale_factors *sf;
  const MACROBLOCKD *xd;
  MV mv;
  int pix_row, pix_col, optflow;
  int pu_w, pu_h, block_w, block_h;
  int ssx, ssy, enable_bacp;
  int pre_w, pre_h, scaled;
  int edge_l, edge_r, edge_t, edge_b;
  int x_scale_fp, y_scale_fp, x_step_q4, y_step_q4;
  int xs, ys, subpel_x, subpel_y;
  int x0, y0, x1, y1;
  int off_row, off_col;
} ChromaSubpelCache;
static _Thread_local ChromaSubpelCache ws_cc[2];
static INLINE int ws_cache_match(const ChromaSubpelCache *c, const MV *mv,
                                 const InterPredParams *ip,
                                 const struct scale_factors *sf, int scaled,
                                 const struct buf_2d *pb,
                                 const MACROBLOCKD *xd, int optflow) {
  return c->valid && c->sf == sf && c->xd == xd && c->mv.row == mv->row &&
         c->mv.col == mv->col && c->pix_row == ip->pix_row &&
         c->pix_col == ip->pix_col && c->optflow == optflow &&
         c->pu_w == ip->original_pu_width &&
         c->pu_h == ip->original_pu_height && c->block_w == ip->block_width &&
         c->block_h == ip->block_height && c->ssx == ip->subsampling_x &&
         c->ssy == ip->subsampling_y &&
         c->enable_bacp == ip->border_data.enable_bacp &&
         c->pre_w == pb->width && c->pre_h == pb->height &&
         c->scaled == scaled && c->x_scale_fp == sf->x_scale_fp &&
         c->y_scale_fp == sf->y_scale_fp && c->x_step_q4 == sf->x_step_q4 &&
         c->y_step_q4 == sf->y_step_q4 &&
         c->edge_l == (xd ? xd->mb_to_left_edge : 0) &&
         c->edge_r == (xd ? xd->mb_to_right_edge : 0) &&
         c->edge_t == (xd ? xd->mb_to_top_edge : 0) &&
         c->edge_b == (xd ? xd->mb_to_bottom_edge : 0);
}
static INLINE void ws_cache_store(ChromaSubpelCache *c, const MV *mv,
                                  const InterPredParams *ip,
                                  const struct scale_factors *sf, int scaled,
                                  const struct buf_2d *pb,
                                  const MACROBLOCKD *xd, int optflow,
                                  const SubpelParams *sp, int off_row,
                                  int off_col) {
  c->valid = 1;
  c->sf = sf;
  c->xd = xd;
  c->mv = *mv;
  c->pix_row = ip->pix_row;
  c->pix_col = ip->pix_col;
  c->optflow = optflow;
  c->pu_w = ip->original_pu_width;
  c->pu_h = ip->original_pu_height;
  c->block_w = ip->block_width;
  c->block_h = ip->block_height;
  c->ssx = ip->subsampling_x;
  c->ssy = ip->subsampling_y;
  c->enable_bacp = ip->border_data.enable_bacp;
  c->pre_w = pb->width;
  c->pre_h = pb->height;
  c->scaled = scaled;
  c->edge_l = xd ? xd->mb_to_left_edge : 0;
  c->edge_r = xd ? xd->mb_to_right_edge : 0;
  c->edge_t = xd ? xd->mb_to_top_edge : 0;
  c->edge_b = xd ? xd->mb_to_bottom_edge : 0;
  c->x_scale_fp = sf->x_scale_fp;
  c->y_scale_fp = sf->y_scale_fp;
  c->x_step_q4 = sf->x_step_q4;
  c->y_step_q4 = sf->y_step_q4;
  c->xs = sp->xs;
  c->ys = sp->ys;
  c->subpel_x = sp->subpel_x;
  c->subpel_y = sp->subpel_y;
  if (ip->border_data.enable_bacp) {
    c->x0 = sp->x0;
    c->y0 = sp->y0;
    c->x1 = sp->x1;
    c->y1 = sp->y1;
  }
  c->off_row = off_row;
  c->off_col = off_col;
}

void av2_enc_calc_subpel_params(const MV *const src_mv,
                                InterPredParams *const inter_pred_params,
                                MACROBLOCKD *xd, int mi_x, int mi_y, int ref,
                                int use_optflow_refinement, uint16_t **mc_buf,
                                uint16_t **pre, SubpelParams *subpel_params,
                                int *src_stride) {
  const int ws_plane = inter_pred_params->conv_params.plane;
  if (inter_pred_params->use_ref_padding) {
    common_calc_subpel_params_and_extend(
        src_mv, inter_pred_params, xd, mi_x, mi_y, ref, use_optflow_refinement,
        mc_buf, pre, subpel_params, src_stride);
    return;
  }

  // These are part of the function signature to use this function through a
  // function pointer. See typedef of 'CalcSubpelParamsFunc'.
  (void)xd;
  (void)mi_x;
  (void)mi_y;
  (void)ref;
  (void)mc_buf;

  const struct scale_factors *sf = inter_pred_params->scale_factors;
  struct buf_2d *pre_buf = &inter_pred_params->ref_frame_buf;
  const int is_scaled = av2_is_scaled(sf);
  if (ws_plane == AVM_PLANE_V && ref >= 0 && ref < 2) {
    const ChromaSubpelCache *c = &ws_cc[ref];
    if (ws_cache_match(c, src_mv, inter_pred_params, sf, is_scaled, pre_buf,
                       xd, use_optflow_refinement)) {
      subpel_params->xs = c->xs;
      subpel_params->ys = c->ys;
      subpel_params->subpel_x = c->subpel_x;
      subpel_params->subpel_y = c->subpel_y;
      if (inter_pred_params->border_data.enable_bacp) {
        subpel_params->x0 = c->x0;
        subpel_params->y0 = c->y0;
        subpel_params->x1 = c->x1;
        subpel_params->y1 = c->y1;
      }
      *pre = pre_buf->buf0 + c->off_row * pre_buf->stride + c->off_col;
      *src_stride = pre_buf->stride;
      return;
    }
  }
  int ws_off_row = 0;
  int ws_off_col = 0;
  if (is_scaled || !xd) {
    int ssx = inter_pred_params->subsampling_x;
    int ssy = inter_pred_params->subsampling_y;
    int orig_pos_y = inter_pred_params->pix_row << SUBPEL_BITS;
    int orig_pos_x = inter_pred_params->pix_col << SUBPEL_BITS;
    if (use_optflow_refinement) {
      orig_pos_y += ROUND_POWER_OF_TWO_SIGNED(src_mv->row * (1 << SUBPEL_BITS),
                                              MV_REFINE_PREC_BITS + ssy);
      orig_pos_x += ROUND_POWER_OF_TWO_SIGNED(src_mv->col * (1 << SUBPEL_BITS),
                                              MV_REFINE_PREC_BITS + ssx);
    } else {
      orig_pos_y += src_mv->row * (1 << (1 - ssy));
      orig_pos_x += src_mv->col * (1 << (1 - ssx));
    }
    int pos_y = sf->scale_value_y(orig_pos_y, sf);
    int pos_x = sf->scale_value_x(orig_pos_x, sf);
    pos_x += SCALE_EXTRA_OFF;
    pos_y += SCALE_EXTRA_OFF;

    const int top = -AVM_LEFT_TOP_MARGIN_SCALED(ssy);
    const int left = -AVM_LEFT_TOP_MARGIN_SCALED(ssx);
    const int bottom = (pre_buf->height + AVM_INTERP_EXTEND)
                       << SCALE_SUBPEL_BITS;
    const int right = (pre_buf->width + AVM_INTERP_EXTEND) << SCALE_SUBPEL_BITS;
    pos_y = clamp(pos_y, top, bottom);
    pos_x = clamp(pos_x, left, right);

    subpel_params->subpel_x = pos_x & SCALE_SUBPEL_MASK;
    subpel_params->subpel_y = pos_y & SCALE_SUBPEL_MASK;
    subpel_params->xs = sf->x_step_q4;
    subpel_params->ys = sf->y_step_q4;

    if (inter_pred_params->border_data.enable_bacp) {
      // Get reference block top left coordinate.
      subpel_params->x0 = pos_x >> SCALE_SUBPEL_BITS;
      subpel_params->y0 = pos_y >> SCALE_SUBPEL_BITS;
      // Get reference block bottom right coordinate.
      subpel_params->x1 =
          ((pos_x + (inter_pred_params->block_width - 1) * subpel_params->xs) >>
           SCALE_SUBPEL_BITS) +
          1;
      subpel_params->y1 = ((pos_y + (inter_pred_params->block_height - 1) *
                                        subpel_params->ys) >>
                           SCALE_SUBPEL_BITS) +
                          1;
    }

    ws_off_row = pos_y >> SCALE_SUBPEL_BITS;
    ws_off_col = pos_x >> SCALE_SUBPEL_BITS;
    *pre = pre_buf->buf0 + ws_off_row * pre_buf->stride + ws_off_col;
  } else {
    const int bw = inter_pred_params->original_pu_width;
    const int bh = inter_pred_params->original_pu_height;
    const int ssx = inter_pred_params->subsampling_x;
    const int ssy = inter_pred_params->subsampling_y;
    int fast_luma = 0;
    int fast_row = 0;
    int fast_col = 0;
    if (ssx == 0 && ssy == 0) {
      if (use_optflow_refinement) {
        if ((src_mv->row & SUBPEL_MASK) == 0 &&
            (src_mv->col & SUBPEL_MASK) == 0) {
          fast_luma = 1;
          fast_row = src_mv->row;
          fast_col = src_mv->col;
        }
      } else if ((src_mv->row & (SUBPEL_MASK >> 1)) == 0 &&
                 (src_mv->col & (SUBPEL_MASK >> 1)) == 0) {
        fast_luma = 1;
        fast_row = src_mv->row * 2;
        fast_col = src_mv->col * 2;
      }
    }
    if (fast_luma) {
      const int spel_left = (AVM_INTERP_EXTEND + bw) << SUBPEL_BITS;
      const int spel_right = spel_left - SUBPEL_SHIFTS;
      const int spel_top = (AVM_INTERP_EXTEND + bh) << SUBPEL_BITS;
      const int spel_bottom = spel_top - SUBPEL_SHIFTS;
      const int col_min = xd->mb_to_left_edge * 2 - spel_left;
      const int col_max = xd->mb_to_right_edge * 2 + spel_right;
      const int row_min = xd->mb_to_top_edge * 2 - spel_top;
      const int row_max = xd->mb_to_bottom_edge * 2 + spel_bottom;
      if (fast_col < col_min || fast_col > col_max || fast_row < row_min ||
          fast_row > row_max) {
        fast_luma = 0;
      }
    }
    if (fast_luma) {
      ws_off_row = inter_pred_params->pix_row + (fast_row >> SUBPEL_BITS);
      ws_off_col = inter_pred_params->pix_col + (fast_col >> SUBPEL_BITS);
      subpel_params->xs = subpel_params->ys = SCALE_SUBPEL_SHIFTS;
      subpel_params->subpel_x = 0;
      subpel_params->subpel_y = 0;
      if (inter_pred_params->border_data.enable_bacp) {
        subpel_params->x0 = ws_off_col;
        subpel_params->y0 = ws_off_row;
        subpel_params->x1 =
            ws_off_col + (inter_pred_params->block_width - 1) + 1;
        subpel_params->y1 =
            ws_off_row + (inter_pred_params->block_height - 1) + 1;
      }
      *pre = pre_buf->buf0 + ws_off_row * pre_buf->stride + ws_off_col;
    } else {
      int pos_x = inter_pred_params->pix_col << SUBPEL_BITS;
      int pos_y = inter_pred_params->pix_row << SUBPEL_BITS;
      const MV mv_q4 = clamp_mv_to_umv_border_sb(
          xd, src_mv, bw, bh, use_optflow_refinement, ssx, ssy);

      subpel_params->xs = subpel_params->ys = SCALE_SUBPEL_SHIFTS;
      subpel_params->subpel_x = (mv_q4.col & SUBPEL_MASK) << SCALE_EXTRA_BITS;
      subpel_params->subpel_y = (mv_q4.row & SUBPEL_MASK) << SCALE_EXTRA_BITS;
      pos_x += mv_q4.col;
      pos_y += mv_q4.row;
      if (inter_pred_params->border_data.enable_bacp) {
        subpel_params->x0 = pos_x >> SUBPEL_BITS;
        subpel_params->y0 = pos_y >> SUBPEL_BITS;

        // Get reference block bottom right coordinate.
        subpel_params->x1 =
            (pos_x >> SUBPEL_BITS) + (inter_pred_params->block_width - 1) + 1;
        subpel_params->y1 =
            (pos_y >> SUBPEL_BITS) + (inter_pred_params->block_height - 1) + 1;
      }
      ws_off_row = pos_y >> SUBPEL_BITS;
      ws_off_col = pos_x >> SUBPEL_BITS;
      *pre = pre_buf->buf0 + ws_off_row * pre_buf->stride + ws_off_col;
    }
  }
  if (ws_plane == AVM_PLANE_U && ref >= 0 && ref < 2) {
    ws_cache_store(&ws_cc[ref], src_mv, inter_pred_params, sf, is_scaled,
                   pre_buf, xd, use_optflow_refinement, subpel_params,
                   ws_off_row, ws_off_col);
  }
  *src_stride = pre_buf->stride;
}


static int screen_compound_luma_large(const AV2_COMMON *cm, MACROBLOCKD *xd,
                                      MB_MODE_INFO *mbmi, int mi_row, int mi_col,
                                      BLOCK_SIZE bsize, const BUFFER_SET *ctx) {
  if (!ctx || !ctx->plane[AVM_PLANE_Y] || !has_second_ref(mbmi)) return 0;
  if (is_tip_ref_frame(mbmi->ref_frame[0]) ||
      is_intrabc_block(mbmi, xd->tree_type))
    return 0;
  if (mbmi->bawp_flag[0] || mbmi->bawp_flag[1] || mbmi->refinemv_flag)
    return 0;
  if (mbmi->interinter_comp.type != COMPOUND_AVERAGE ||
      mbmi->motion_mode != SIMPLE_TRANSLATION)
    return 0;
  if (get_cwp_idx(mbmi) != CWP_EQUAL) return 0;
  if (is_global_mv_block(mbmi, xd->global_motion[mbmi->ref_frame[0]].wmtype) ||
      is_global_mv_block(mbmi, xd->global_motion[mbmi->ref_frame[1]].wmtype))
    return 0;
  if (av2_is_scaled(xd->block_ref_scale_factors[0]) ||
      av2_is_scaled(xd->block_ref_scale_factors[1]))
    return 0;
  if (is_optflow_refinement_enabled(cm, xd, mbmi, AVM_PLANE_Y, 0)) return 0;
  if (use_border_aware_compound(cm, xd, mbmi) &&
      cm->features.enable_imp_msk_bld && mbmi->cwp_idx == CWP_EQUAL)
    return 0;
  const int bw = block_size_wide[bsize];
  const int bh = block_size_high[bsize];
  if (bw < 32 || bh < 32) return 0;
  if (cm->current_frame.pyramid_level < 2) return 0;
  const PredictionSseCache *const cache = &av2_pred_sse_cache;
  if (!cache->valid || !cache->src_buf || cache->width != bw ||
      cache->height != bh || cache->bd != xd->bd)
    return 0;
  const int strip_h = bh >= 64 ? 16 : 8;
  const int band_y[2] = { strip_h, bh - 2 * strip_h };
  if (band_y[1] <= band_y[0]) return 0;
  uint16_t band_pred[16 * MAX_SB_SIZE];
  const struct macroblockd_plane *const pd = &xd->plane[AVM_PLANE_Y];
  const int mi_x = mi_col * MI_SIZE;
  const int mi_y = mi_row * MI_SIZE;
  InterPredParams ip[2];
  for (int ref = 0; ref < 2; ++ref) {
    av2_init_inter_params(&ip[ref], bw, strip_h, mi_y, mi_x, 0, 0, xd->bd, 0,
                          xd->block_ref_scale_factors[ref], &pd->pre[ref],
                          mbmi->interp_fltr);
    ip[ref].original_pu_width = bw;
    ip[ref].original_pu_height = bh;
    av2_init_comp_mode(&ip[ref]);
    ip[ref].conv_params = get_conv_params_no_round(
        ref, AVM_PLANE_Y, xd->tmp_conv_dst, MAX_SB_SIZE, 1, xd->bd);
  }
  uint64_t sse_sum = 0;
  for (int b = 0; b < 2; ++b) {
    const int y = band_y[b];
    for (int ref = 0; ref < 2; ++ref) {
      ip[ref].pix_row = mi_y + y;
      ip[ref].pix_col = mi_x;
      const MV mv = mbmi->mv[ref].as_mv;
      const MV mv_1_16th = convert_mv_to_1_16th_pel(&mv);
      av2_build_one_inter_predictor(band_pred, bw, &mv_1_16th, &ip[ref], xd,
                                    mi_x, mi_y + y, ref, NULL,
                                    av2_enc_calc_subpel_params);
    }
    const uint16_t *srcp = cache->src_buf + y * cache->src_stride;
    for (int yy = 0; yy < strip_h; ++yy) {
      for (int xx = 0; xx < bw; ++xx) {
        const int diff =
            (int)band_pred[yy * bw + xx] - (int)srcp[yy * cache->src_stride + xx];
        sse_sum += (uint64_t)(diff * diff);
      }
    }
  }
  const int shift = 2 * (xd->bd - 8);
  const uint64_t band_norm =
      shift > 0 ? (sse_sum + (1ULL << (shift - 1))) >> shift : sse_sum;
  const uint64_t band_pix = (uint64_t)2 * bw * strip_h;
  const uint64_t block_pix = (uint64_t)bw * bh;
  if (band_norm * block_pix > 3ULL * (uint64_t)cache->sse_norm * band_pix) {
    return 1;
  }
  return 0;
}

void av2_enc_build_one_inter_predictor(uint16_t *dst, int dst_stride,
                                       const MV *src_mv,
                                       InterPredParams *inter_pred_params) {
  const MV mv_1_16th_pel = convert_mv_to_1_16th_pel(src_mv);
  av2_build_one_inter_predictor(dst, dst_stride, &mv_1_16th_pel,
                                inter_pred_params, NULL /* xd */, 0 /* mi_x */,
                                0 /* mi_y */, 0 /* ref */, NULL /* mc_buf */,
                                av2_enc_calc_subpel_params);
}

void enc_build_inter_predictors(const AV2_COMMON *cm, MACROBLOCKD *xd,
                                int plane, MB_MODE_INFO *mi,
                                const BUFFER_SET *ctx,
                                int build_for_refine_mv_only, int bw, int bh,
                                int mi_x, int mi_y) {
  av2_build_inter_predictors(cm, xd, plane, mi, ctx, build_for_refine_mv_only,
                             0 /* build_for_decode */, bw, bh, mi_x, mi_y,
                             NULL /* mc_buf */, av2_enc_calc_subpel_params);
}

void av2_enc_build_inter_predictor(const AV2_COMMON *cm, MACROBLOCKD *xd,
                                   int mi_row, int mi_col,
                                   const BUFFER_SET *ctx, BLOCK_SIZE bsize,
                                   int plane_from, int plane_to) {
  MB_MODE_INFO *mbmi = xd->mi[0];
  if (plane_from == AVM_PLANE_Y && plane_to == AVM_PLANE_Y &&
      screen_compound_luma_large(cm, xd, mbmi, mi_row, mi_col, bsize, ctx)) {
    av2_pred_sse_cache.valid = 0;
    return;
  }
  InterpFilter saved_fltr = mbmi->interp_fltr;
  int approx_bilinear = 0;
  if (plane_from == AVM_PLANE_Y && plane_to == AVM_PLANE_Y &&
      has_second_ref(mbmi) && ctx && ctx->plane[AVM_PLANE_Y] &&
      mbmi->interp_fltr != BILINEAR) {
    const int i0 = (mbmi->mv[0].as_mv.row & 7) == 0 &&
                   (mbmi->mv[0].as_mv.col & 7) == 0;
    const int i1 = (mbmi->mv[1].as_mv.row & 7) == 0 &&
                   (mbmi->mv[1].as_mv.col & 7) == 0;
    if (i0 != i1) {
      const int bw = block_size_wide[bsize];
      const int bh = block_size_high[bsize];
      const uint16_t *p = ctx->plane[AVM_PLANE_Y];
      const int stride = ctx->stride[AVM_PLANE_Y];
      int edge = 0;
      for (int y = 0; y + 1 < bh; ++y) {
        for (int x = 0; x + 1 < bw; ++x) {
          const int a = p[x];
          edge += abs(a - p[x + 1]) + abs(a - p[x + stride]);
        }
        p += stride;
      }
      const int cnt = AVMMAX(1, (bw - 1) * (bh - 1));
      const int thr = (8 << (xd->bd - 8)) * cnt;
      if (edge < thr) {
        approx_bilinear = 1;
        mbmi->interp_fltr = BILINEAR;
      }
    }
  }

  if (mbmi->bawp_flag[0] == 0 && mbmi->bawp_flag[1] == 0 &&
      !mbmi->refinemv_flag && !is_tip_ref_frame(mbmi->ref_frame[0]) &&
      !is_interintra_pred(mbmi) && !mbmi->morph_pred) {
    for (int plane = plane_from; plane <= plane_to; ++plane) {
      if (plane && !xd->is_chroma_ref) break;
      const int mi_x = mi_col * MI_SIZE;
      const int mi_y = mi_row * MI_SIZE;
      enc_build_inter_predictors(cm, xd, plane, mbmi, ctx, 0,
                                 xd->plane[plane].width,
                                 xd->plane[plane].height, mi_x, mi_y);
    }
    if (approx_bilinear) mbmi->interp_fltr = saved_fltr;
    return;
  }

  const int mi_luma_x = mi_col * MI_SIZE;
  const int mi_luma_y = mi_row * MI_SIZE;
  for (int plane = plane_from; plane <= plane_to; ++plane) {
    if (plane && !xd->is_chroma_ref) break;
    if ((plane == 0 && mbmi->bawp_flag[0]) || (plane && mbmi->bawp_flag[1])) {
      struct macroblockd_plane *const pd = &xd->plane[plane];
      const int x_off = GET_MV_RAWPEL(mbmi->mv[0].as_mv.col);
      const int y_off = GET_MV_RAWPEL(mbmi->mv[0].as_mv.row);

      const int x_off_p = x_off >> pd->subsampling_x;
      const int y_off_p = y_off >> pd->subsampling_y;

      const int mi_x_p = mi_luma_x >> pd->subsampling_x;
      const int mi_y_p = mi_luma_y >> pd->subsampling_y;

      const int width_p = pd->dst.width;
      const int height_p = pd->dst.height;

      const int bw = xd->plane[plane].width;
      const int bh = xd->plane[plane].height;
      int ref_w = bw;
      if ((mi_x_p + bw) >= width_p) ref_w = width_p - mi_x_p;

      int ref_h = bh;
      if ((mi_y_p + bh) >= height_p) ref_h = height_p - mi_y_p;
      if ((mi_x_p + x_off_p - BAWP_REF_LINES) < 0 ||
          (mi_y_p + y_off_p - BAWP_REF_LINES) < 0 || ref_w <= 0 || ref_h <= 0 ||
          (mi_x_p + ref_w + x_off_p) > width_p ||
          (mi_y_p + ref_h + y_off_p) > height_p) {
        mbmi->bawp_flag[plane ? 1 : 0] = 0;
      }
    }

    if (mbmi->bawp_flag[0] == 0) {
      mbmi->bawp_flag[1] = 0;
      break;
    }
  }

  int is_refinemv_supported =
      mbmi->refinemv_flag && !is_intrabc_block(mbmi, xd->tree_type);

  int need_chroma_refinemv = xd->is_chroma_ref &&
                             (plane_from != 0 || plane_to != 0) &&
                             is_refinemv_supported;
  assert(IMPLIES(need_chroma_refinemv, !is_interintra_pred(mbmi)));

  if (need_chroma_refinemv && default_refinemv_modes(mbmi))
    need_chroma_refinemv &= (mbmi->comp_group_idx == 0 &&
                             mbmi->interinter_comp.type == COMPOUND_AVERAGE);
  // Set the prediction buffer as reference frames of TIP_FRAME
  if (is_tip_ref_frame(mbmi->ref_frame[0])) {
    setup_pred_planes_for_tip(&cm->tip_ref, xd, plane_from, plane_to + 1,
                              mi_col, mi_row);
  }

  if (need_chroma_refinemv) {
    fill_subblock_refine_mv(xd->refinemv_subinfo, xd->plane[0].width,
                            xd->plane[0].height, mbmi->mv[0].as_mv,
                            mbmi->mv[1].as_mv);

    // if luma build is not available, we need to get refinemv based on luma
    // need to search SMVR here based on luma plane
    if (plane_from != 0) {
      enc_build_inter_predictors(cm, xd, 0, xd->mi[0], ctx, 1,
                                 xd->plane[0].width, xd->plane[0].height,
                                 mi_col * MI_SIZE, mi_row * MI_SIZE);
    }
  }

  for (int plane = plane_from; plane <= plane_to; ++plane) {
    if (plane && !xd->is_chroma_ref) break;
    const int mi_x = mi_col * MI_SIZE;
    const int mi_y = mi_row * MI_SIZE;

    enc_build_inter_predictors(cm, xd, plane, xd->mi[0], ctx, 0,
                               xd->plane[plane].width, xd->plane[plane].height,
                               mi_x, mi_y);

    assert(IMPLIES(!is_interintra_allowed(xd->mi[0]),
                   xd->mi[0]->motion_mode != INTERINTRA));

    assert(
        IMPLIES(!allow_warp_inter_intra(mbmi), !xd->mi[0]->warp_inter_intra));

    int is_intra_inter_allowed = 1;
    if (mbmi->tree_type == SHARED_PART &&
        mbmi->region_type == MIXED_INTER_INTRA_REGION &&
        mbmi->chroma_ref_info.offset_started && plane > 0) {
      is_intra_inter_allowed = 0;
    }
    if (is_interintra_pred(xd->mi[0]) && is_intra_inter_allowed) {
      BUFFER_SET default_ctx = {
        { xd->plane[0].dst.buf, xd->plane[1].dst.buf, xd->plane[2].dst.buf },
        { xd->plane[0].dst.stride, xd->plane[1].dst.stride,
          xd->plane[2].dst.stride }
      };
      if (!ctx) {
        ctx = &default_ctx;
      }
      av2_build_interintra_predictor(cm, xd, xd->plane[plane].dst.buf,
                                     xd->plane[plane].dst.stride, ctx, plane,
                                     bsize);
    }
  }

  // Restore the prediction buffer to TIP_FRAME
  if (is_tip_ref_frame(mbmi->ref_frame[0])) {
    av2_setup_pre_planes(xd, 0, &cm->tip_ref.tip_frame->buf, mi_row, mi_col,
                         &cm->tip_ref.scale_factor, plane_to + 1,
                         &mbmi->chroma_ref_info);
  }

  if (mbmi->morph_pred) {
    assert(av2_allow_intrabc(cm, xd, bsize));
    assert(is_intrabc_block(mbmi, xd->tree_type));
    av2_build_morph_pred(cm, xd, bsize, mi_row, mi_col);
  }
  if (approx_bilinear) mbmi->interp_fltr = saved_fltr;
}

void av2_build_inter_predictor_single_buf_y(MACROBLOCKD *xd, BLOCK_SIZE bsize,
                                            int ref, uint16_t *dst,
                                            int ext_dst_stride) {
  assert(bsize < BLOCK_SIZES_ALL);
  const MB_MODE_INFO *mi = xd->mi[0];
  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;
  const int mi_x = mi_col * MI_SIZE;
  const int mi_y = mi_row * MI_SIZE;
  WarpTypesAllowed warp_types;
  const WarpedMotionParams *const wm = &xd->global_motion[mi->ref_frame[ref]];
  warp_types.global_warp_allowed = is_global_mv_block(mi, wm->wmtype);
  warp_types.local_warp_allowed = is_warp_mode(mi->motion_mode);

  const int plane = AVM_PLANE_Y;
  const struct macroblockd_plane *pd = &xd->plane[plane];
  const BLOCK_SIZE plane_bsize = get_mb_plane_block_size(
      xd, mi, plane, pd->subsampling_x, pd->subsampling_y);
  assert(plane_bsize ==
         get_plane_block_size(bsize, pd->subsampling_x, pd->subsampling_y));
  (void)bsize;
  const int bw = block_size_wide[plane_bsize];
  const int bh = block_size_high[plane_bsize];

  InterPredParams inter_pred_params;

  av2_init_inter_params(
      &inter_pred_params, bw, bh, mi_y >> pd->subsampling_y,
      mi_x >> pd->subsampling_x, pd->subsampling_x, pd->subsampling_y, xd->bd,
      0, xd->block_ref_scale_factors[ref], &pd->pre[ref], mi->interp_fltr);
  inter_pred_params.conv_params = get_conv_params(0, plane, xd->bd);
  av2_init_warp_params(&inter_pred_params, &warp_types, ref, xd, mi);

  const MV mv = mi->mv[ref].as_mv;

  av2_enc_build_one_inter_predictor(dst, ext_dst_stride, &mv,
                                    &inter_pred_params);
}

static void build_masked_compound_highbd(
    uint16_t *dst, int dst_stride, const uint16_t *src0, int src0_stride,
    const uint16_t *src1, int src1_stride,
    const INTERINTER_COMPOUND_DATA *const comp_data, BLOCK_SIZE sb_type, int h,
    int w, int bd) {
  // Derive subsampling from h and w passed in. May be refactored to
  // pass in subsampling factors directly.
  const int subh = (2 << mi_size_high_log2[sb_type]) == h;
  const int subw = (2 << mi_size_wide_log2[sb_type]) == w;
  const uint8_t *mask = av2_get_compound_type_mask(comp_data, sb_type);
  // const uint8_t *mask =
  //     av2_get_contiguous_soft_mask(wedge_index, wedge_sign, sb_type);
  avm_highbd_blend_a64_mask(dst, dst_stride, src0, src0_stride, src1,
                            src1_stride, mask, block_size_wide[sb_type], w, h,
                            subw, subh, bd);
}

static void build_wedge_inter_predictor_from_buf(
    MACROBLOCKD *xd, int plane, int x, int y, int w, int h, uint16_t *ext_dst0,
    int ext_dst_stride0, uint16_t *ext_dst1, int ext_dst_stride1) {
  MB_MODE_INFO *const mbmi = xd->mi[0];
  const int is_compound = has_second_ref(mbmi);
  MACROBLOCKD_PLANE *const pd = &xd->plane[plane];
  struct buf_2d *const dst_buf = &pd->dst;
  uint16_t *const dst = dst_buf->buf + dst_buf->stride * y + x;
  mbmi->interinter_comp.seg_mask = xd->seg_mask;
  const INTERINTER_COMPOUND_DATA *comp_data = &mbmi->interinter_comp;

  if (is_compound && is_masked_compound_type(comp_data->type)) {
    if (!plane && comp_data->type == COMPOUND_DIFFWTD) {
      av2_build_compound_diffwtd_mask_highbd(
          comp_data->seg_mask, comp_data->mask_type, ext_dst0, ext_dst_stride0,
          ext_dst1, ext_dst_stride1, h, w, xd->bd);
    }

    build_masked_compound_highbd(
        dst, dst_buf->stride, ext_dst0, ext_dst_stride0, ext_dst1,
        ext_dst_stride1, comp_data, mbmi->sb_type[PLANE_TYPE_Y], h, w, xd->bd);
  } else {
    avm_highbd_convolve_copy(ext_dst0, ext_dst_stride0, dst, dst_buf->stride, w,
                             h);
  }
}

void av2_build_wedge_inter_predictor_from_buf_y(
    MACROBLOCKD *xd, BLOCK_SIZE bsize, uint16_t *ext_dst0, int ext_dst_stride0,
    uint16_t *ext_dst1, int ext_dst_stride1) {
  assert(bsize < BLOCK_SIZES_ALL);
  av2_pred_sse_cache.valid = 0;
  const int plane = AVM_PLANE_Y;
  const BLOCK_SIZE plane_bsize = get_mb_plane_block_size(
      xd, xd->mi[0], plane, xd->plane[plane].subsampling_x,
      xd->plane[plane].subsampling_y);
  assert(plane_bsize == get_plane_block_size(bsize,
                                             xd->plane[plane].subsampling_x,
                                             xd->plane[plane].subsampling_y));
  (void)bsize;
  const int bw = block_size_wide[plane_bsize];
  const int bh = block_size_high[plane_bsize];
  build_wedge_inter_predictor_from_buf(xd, plane, 0, 0, bw, bh, ext_dst0,
                                       ext_dst_stride0, ext_dst1,
                                       ext_dst_stride1);
}
