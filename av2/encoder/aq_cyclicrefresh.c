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

#include <limits.h>
#include <math.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include "av2/common/seg_common.h"
#include "av2/encoder/aq_cyclicrefresh.h"
#include "av2/encoder/ratectrl.h"
#include "av2/encoder/segmentation.h"
#include "avm_dsp/avm_dsp_common.h"
#include "avm_ports/system_state.h"

CYCLIC_REFRESH *av2_cyclic_refresh_alloc(int mi_rows, int mi_cols,
                                         avm_bit_depth_t bit_depth) {
  size_t last_coded_q_map_size;
  CYCLIC_REFRESH *const cr = avm_calloc(1, sizeof(*cr));
  if (cr == NULL) return NULL;

  cr->map = avm_calloc(mi_rows * mi_cols, sizeof(*cr->map));
  if (cr->map == NULL) {
    av2_cyclic_refresh_free(cr);
    return NULL;
  }
  last_coded_q_map_size = mi_rows * mi_cols * sizeof(*cr->last_coded_q_map);

  cr->last_coded_q_map = (uint16_t *)avm_malloc(last_coded_q_map_size);

  if (cr->last_coded_q_map == NULL) {
    av2_cyclic_refresh_free(cr);
    return NULL;
  }

  assert(bit_depth == AVM_BITS_8 ? (MAXQ_8_BITS <= (QINDEX_RANGE_8_BITS - 1))
         : bit_depth == AVM_BITS_10
             ? (MAXQ_10_BITS <= (QINDEX_RANGE_10_BITS - 1))
             : (MAXQ_12_BITS <= (QINDEX_RANGE_12_BITS - 1)));
  const uint16_t qinit = MAXQ_FOR_GIVEN_BIT_DEPTH(bit_depth);
  for (int i = 0; i < mi_rows * mi_cols; ++i) cr->last_coded_q_map[i] = qinit;

  cr->avg_frame_low_motion = 0.0;
  return cr;
}

void av2_cyclic_refresh_free(CYCLIC_REFRESH *cr) {
  if (cr != NULL) {
    avm_free(cr->map);
    avm_free(cr->last_coded_q_map);
    avm_free(cr->spans);
    avm_free(cr);
  }
}

static void record_map_span(CYCLIC_REFRESH *cr, int offset, int xmis,
                            int ymis) {
  if (xmis <= 0 || ymis <= 0) return;
  if (cr->span_count == cr->span_cap) {
    const int new_cap = cr->span_cap ? cr->span_cap * 2 : 1024;
    if (new_cap > (1 << 22)) {
      cr->span_count = 0;
      cr->force_full_clear = 1;
      return;
    }
    CyclicRefreshSpan *const ns =
        (CyclicRefreshSpan *)avm_malloc((size_t)new_cap * sizeof(*ns));
    if (ns == NULL) {
      cr->span_count = 0;
      cr->force_full_clear = 1;
      return;
    }
    if (cr->spans != NULL) {
      memcpy(ns, cr->spans, (size_t)cr->span_count * sizeof(*cr->spans));
      avm_free(cr->spans);
    }
    cr->spans = ns;
    cr->span_cap = new_cap;
  }
  cr->spans[cr->span_count].offset = offset;
  cr->spans[cr->span_count].xmis = xmis;
  cr->spans[cr->span_count].ymis = ymis;
  ++cr->span_count;
}

// Check if this coding block, of size bsize, should be considered for refresh
// (lower-qp coding). Decision can be based on various factors, such as
// size of the coding block (i.e., below min_block size rejected), coding
// mode, and rate/distortion.
static int candidate_refresh_aq(const CYCLIC_REFRESH *cr,
                                const MB_MODE_INFO *mbmi, int64_t rate,
                                int64_t dist, BLOCK_SIZE bsize) {
  MV mv = mbmi->mv[0].as_mv;
  // Reject the block for lower-qp coding if projected distortion
  // is above the threshold, and any of the following is true:
  // 1) mode uses large mv
  // 2) mode is an intra-mode
  // Otherwise accept for refresh.
  if (dist > cr->thresh_dist_sb &&
      (mv.row > cr->motion_thresh || mv.row < -cr->motion_thresh ||
       mv.col > cr->motion_thresh || mv.col < -cr->motion_thresh ||
       !is_inter_block(mbmi, SHARED_PART)))
    return CR_SEGMENT_ID_BASE;
  else if (bsize >= BLOCK_16X16 && rate < cr->thresh_rate_sb &&
           is_inter_block(mbmi, SHARED_PART) && mbmi->mv[0].as_int == 0 &&
           cr->rate_boost_fac > 10)
    // More aggressive delta-q for bigger blocks with zero motion.
    return CR_SEGMENT_ID_BOOST2;
  else
    return CR_SEGMENT_ID_BOOST1;
}

// Compute delta-q for the segment.
static int compute_deltaq(const AV2_COMP *cpi, int q, double rate_factor) {
  const CYCLIC_REFRESH *const cr = cpi->cyclic_refresh;
  const RATE_CONTROL *const rc = &cpi->rc;
  int deltaq = av2_compute_qdelta_by_rate(
      rc, cpi->common.current_frame.frame_type, q, rate_factor,
      cpi->is_screen_content_type, cpi->common.seq_params.bit_depth);
  if ((-deltaq) > cr->max_qdelta_perc * q / 100) {
    deltaq = -cr->max_qdelta_perc * q / 100;
  }
  return deltaq;
}

int av2_cyclic_refresh_estimate_bits_at_q(const AV2_COMP *cpi,
                                          double correction_factor) {
  const AV2_COMMON *const cm = &cpi->common;
  const FRAME_TYPE frame_type = cm->current_frame.frame_type;
  const int base_qindex = cm->quant_params.base_qindex;
  const int bit_depth = cm->seq_params.bit_depth;
  const CYCLIC_REFRESH *const cr = cpi->cyclic_refresh;
  const int mbs = cm->mi_params.MBs;
  const int num4x4bl = mbs << 4;
  // Weight for non-base segments: use actual number of blocks refreshed in
  // previous/just encoded frame. Note number of blocks here is in 4x4 units.
  const double weight_segment1 = (double)cr->actual_num_seg1_blocks / num4x4bl;
  const double weight_segment2 = (double)cr->actual_num_seg2_blocks / num4x4bl;
  // Take segment weighted average for estimated bits.
  const int estimated_bits =
      (int)((1.0 - weight_segment1 - weight_segment2) *
                av2_estimate_bits_at_q(frame_type, base_qindex, mbs,
                                       correction_factor, bit_depth,
                                       cpi->is_screen_content_type) +
            weight_segment1 * av2_estimate_bits_at_q(
                                  frame_type, base_qindex + cr->qindex_delta[1],
                                  mbs, correction_factor, bit_depth,
                                  cpi->is_screen_content_type) +
            weight_segment2 * av2_estimate_bits_at_q(
                                  frame_type, base_qindex + cr->qindex_delta[2],
                                  mbs, correction_factor, bit_depth,
                                  cpi->is_screen_content_type));
  return estimated_bits;
}

int av2_cyclic_refresh_rc_bits_per_mb(const AV2_COMP *cpi, int i,
                                      double correction_factor) {
  const AV2_COMMON *const cm = &cpi->common;
  CYCLIC_REFRESH *const cr = cpi->cyclic_refresh;
  int bits_per_mb;
  int num4x4bl = cm->mi_params.MBs << 4;
  // Weight for segment prior to encoding: take the average of the target
  // number for the frame to be encoded and the actual from the previous frame.
  double weight_segment =
      (double)((cr->target_num_seg_blocks + cr->actual_num_seg1_blocks +
                cr->actual_num_seg2_blocks) >>
               1) /
      num4x4bl;
  // Compute delta-q corresponding to qindex i.
  int deltaq = compute_deltaq(cpi, i, cr->rate_ratio_qdelta);
  // Take segment weighted average for bits per mb.
  bits_per_mb =
      (int)((1.0 - weight_segment) *
                av2_rc_bits_per_mb(cm->current_frame.frame_type, i,
                                   correction_factor, cm->seq_params.bit_depth,
                                   cpi->is_screen_content_type) +
            weight_segment * av2_rc_bits_per_mb(cm->current_frame.frame_type,
                                                i + deltaq, correction_factor,
                                                cm->seq_params.bit_depth,
                                                cpi->is_screen_content_type));
  return bits_per_mb;
}

void av2_cyclic_refresh_update_segment(const AV2_COMP *cpi,
                                       MB_MODE_INFO *const mbmi, int mi_row,
                                       int mi_col, BLOCK_SIZE bsize,
                                       int64_t rate, int64_t dist, int skip,
                                       const uint8_t *lossless) {
  const AV2_COMMON *const cm = &cpi->common;
  CYCLIC_REFRESH *const cr = cpi->cyclic_refresh;
  const int bw = mi_size_wide[bsize];
  const int bh = mi_size_high[bsize];
  const int xmis = AVMMIN(cm->mi_params.mi_cols - mi_col, bw);
  const int ymis = AVMMIN(cm->mi_params.mi_rows - mi_row, bh);
  const int block_index = mi_row * cm->mi_params.mi_cols + mi_col;
  const int refresh_this_block =
      candidate_refresh_aq(cr, mbmi, rate, dist, bsize);
  // Default is to not update the refresh map.
  int new_map_value = cr->map[block_index];

  // If this block is labeled for refresh, check if we should reset the
  // segment_id.
  if (cyclic_refresh_segment_id_boosted(mbmi->segment_id)) {
    if (lossless[refresh_this_block] == lossless[mbmi->segment_id])
      mbmi->segment_id = refresh_this_block;
    // Reset segment_id if will be skipped.
    if (skip && lossless[CR_SEGMENT_ID_BASE] == lossless[mbmi->segment_id])
      mbmi->segment_id = CR_SEGMENT_ID_BASE;
  }

  // Update the cyclic refresh map, to be used for setting segmentation map
  // for the next frame. If the block  will be refreshed this frame, mark it
  // as clean. The magnitude of the -ve influences how long before we consider
  // it for refresh again.
  if (cyclic_refresh_segment_id_boosted(mbmi->segment_id)) {
    new_map_value = -cr->time_for_refresh;
  } else if (refresh_this_block) {
    // Else if it is accepted as candidate for refresh, and has not already
    // been refreshed (marked as 1) then mark it as a candidate for cleanup
    // for future time (marked as 0), otherwise don't update it.
    if (cr->map[block_index] == 1) new_map_value = 0;
  } else {
    // Leave it marked as block that is not candidate for refresh.
    new_map_value = 1;
  }

  // Update entries in the cyclic refresh map with new_map_value, and
  // copy mbmi->segment_id into global segmentation map.
  if (mbmi->segment_id != CR_SEGMENT_ID_BASE) {
    record_map_span(cr, block_index, xmis, ymis);
  }
  for (int y = 0; y < ymis; y++)
    for (int x = 0; x < xmis; x++) {
      int map_offset = block_index + y * cm->mi_params.mi_cols + x;
      cr->map[map_offset] = new_map_value;
      cpi->enc_seg.map[map_offset] = mbmi->segment_id;
    }
}

static AVM_INLINE int count_refresh_segment(const unsigned char *map, int run,
                                            int *seg2) {
  int seg1_count = 0;
  int seg2_count = 0;
  int k = 0;
#if defined(__ARM_NEON)
  if (run >= 16) {
    const uint8x16_t one = vdupq_n_u8(CR_SEGMENT_ID_BOOST1);
    const uint8x16_t two = vdupq_n_u8(CR_SEGMENT_ID_BOOST2);
    const uint8x16_t mask = vdupq_n_u8(1);
    uint16x8_t acc1 = vdupq_n_u16(0);
    uint16x8_t acc2 = vdupq_n_u16(0);
    for (; k + 16 <= run; k += 16) {
      const uint8x16_t v = vld1q_u8(map + k);
      acc1 = vpadalq_u8(acc1, vandq_u8(vceqq_u8(v, one), mask));
      acc2 = vpadalq_u8(acc2, vandq_u8(vceqq_u8(v, two), mask));
    }
    seg1_count = (int)vaddvq_u16(acc1);
    seg2_count = (int)vaddvq_u16(acc2);
  }
#endif
  for (; k < run; ++k) {
    const unsigned char v = map[k];
    seg1_count += (v == CR_SEGMENT_ID_BOOST1);
    seg2_count += (v == CR_SEGMENT_ID_BOOST2);
  }
  *seg2 = seg2_count;
  return seg1_count;
}

void av2_cyclic_refresh_postencode(AV2_COMP *const cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  CYCLIC_REFRESH *const cr = cpi->cyclic_refresh;
  unsigned char *const seg_map = cpi->enc_seg.map;
  cr->cnt_zeromv = 0;
  cr->actual_num_seg1_blocks = 0;
  cr->actual_num_seg2_blocks = 0;
  const int mi_stride = mi_params->mi_stride;
  const int mi_cols = mi_params->mi_cols;
  for (int mi_row = 0; mi_row < mi_params->mi_rows; mi_row++) {
    const int row_offset = mi_row * mi_stride;
    const int map_row_offset = mi_row * mi_cols;
    int mi_col = 0;
    while (mi_col < mi_cols) {
      MB_MODE_INFO **mi = mi_params->mi_grid_base + row_offset + mi_col;
      MB_MODE_INFO *const mbmi = mi[0];
      int run = 1;
      while (mi_col + run < mi_cols && mi[run] == mbmi) run++;
      const MV mv = mbmi->mv[0].as_mv;
      if (cm->seg.enabled) {
        int seg2_count;
        cr->actual_num_seg1_blocks += count_refresh_segment(
            seg_map + map_row_offset + mi_col, run, &seg2_count);
        cr->actual_num_seg2_blocks += seg2_count;
      }
      // Accumulate low_content_frame.
      if (is_inter_block(mbmi, SHARED_PART) && abs(mv.row) < 16 &&
          abs(mv.col) < 16)
        cr->cnt_zeromv += run;
      mi_col += run;
    }
  }
  cr->cnt_zeromv =
      100 * cr->cnt_zeromv / (mi_params->mi_rows * mi_params->mi_cols);
  cr->avg_frame_low_motion =
      (3 * cr->avg_frame_low_motion + (double)cr->cnt_zeromv) / 4;
}

void av2_cyclic_refresh_set_golden_update(AV2_COMP *const cpi) {
  RATE_CONTROL *const rc = &cpi->rc;
  CYCLIC_REFRESH *const cr = cpi->cyclic_refresh;
  // Set minimum gf_interval for GF update to a multiple of the refresh period,
  // with some max limit. Depending on past encoding stats, GF flag may be
  // reset and update may not occur until next baseline_gf_interval.
  if (cr->percent_refresh > 0)
    rc->baseline_gf_interval = AVMMIN(2 * (100 / cr->percent_refresh), 40);
  else
    rc->baseline_gf_interval = 20;
  if (cr->avg_frame_low_motion < 40) rc->baseline_gf_interval = 8;
}

#if defined(__ARM_NEON)
// Age negative entries and count zero entries whose last coded Q exceeds the
// threshold over one row of the cyclic-refresh maps.
static int cyclic_refresh_update_map_row_neon(int8_t *map,
                                              const uint16_t *last_coded_q_map,
                                              int count,
                                              int qindex_thresh) {
  const int8x16_t zero = vdupq_n_s8(0);
  const int8x16_t one = vdupq_n_s8(1);
  const uint16x8_t thresh = vdupq_n_u16((uint16_t)qindex_thresh);
  const uint16x8_t one16 = vdupq_n_u16(1);
  uint16x8_t matches = vdupq_n_u16(0);
  int x = 0;
  for (; x + 16 <= count; x += 16) {
    const int8x16_t m = vld1q_s8(map + x);
    const uint8x16_t is_zero = vceqq_s8(m, zero);
    const uint8x16_t is_neg = vcltq_s8(m, zero);
    const int8x16_t aged = vaddq_s8(m, one);
    vst1q_s8(map + x, vbslq_s8(is_neg, aged, m));
    const uint16x8_t z0 = vminq_u16(vmovl_u8(vget_low_u8(is_zero)), one16);
    const uint16x8_t z1 = vminq_u16(vmovl_u8(vget_high_u8(is_zero)), one16);
    const uint16x8_t q0 = vld1q_u16(last_coded_q_map + x);
    const uint16x8_t q1 = vld1q_u16(last_coded_q_map + x + 8);
    matches = vaddq_u16(matches, vandq_u16(vcgtq_u16(q0, thresh), z0));
    matches = vaddq_u16(matches, vandq_u16(vcgtq_u16(q1, thresh), z1));
  }
  int sum = (int)vaddvq_u16(matches);
  for (; x < count; ++x) {
    const int8_t m = map[x];
    if (m == 0) {
      if (last_coded_q_map[x] > qindex_thresh) sum++;
    } else if (m < 0) {
      map[x] = (int8_t)(m + 1);
    }
  }
  return sum;
}
// Specialized fast path for qindex_thresh == 0: all last_coded_q_map entries
// are initialized to a positive maximum Q value and are never lowered, so
// every map entry equal to zero is eligible and the Q map need not be read.
static int cyclic_refresh_update_map_row_q0_neon(int8_t *map, int count) {
  const int8x16_t zero = vdupq_n_s8(0);
  const int8x16_t one = vdupq_n_s8(1);
  const uint8x16_t mask = vdupq_n_u8(1);
  uint16x8_t matches = vdupq_n_u16(0);
  int x = 0;
  for (; x + 16 <= count; x += 16) {
    const int8x16_t m = vld1q_s8(map + x);
    const uint8x16_t is_zero = vceqq_s8(m, zero);
    const uint8x16_t is_neg = vcltq_s8(m, zero);
    const int8x16_t aged = vaddq_s8(m, one);
    vst1q_s8(map + x, vbslq_s8(is_neg, aged, m));
    matches = vpadalq_u8(matches, vandq_u8(is_zero, mask));
  }
  int sum = (int)vaddvq_u16(matches);
  for (; x < count; ++x) {
    const int8_t m = map[x];
    if (m == 0) {
      sum++;
    } else if (m < 0) {
      map[x] = (int8_t)(m + 1);
    }
  }
  return sum;
}
#endif

// Update the segmentation map, and related quantities: cyclic refresh map,
// refresh sb_index, and target number of blocks to be refreshed.
// The map is set to either 0/CR_SEGMENT_ID_BASE (no refresh) or to
// 1/CR_SEGMENT_ID_BOOST1 (refresh) for each superblock.
// Blocks labeled as BOOST1 may later get set to BOOST2 (during the
// encoding of the superblock).
static void cyclic_refresh_update_map(AV2_COMP *const cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const CommonModeInfoParams *const mi_params = &cm->mi_params;
  CYCLIC_REFRESH *const cr = cpi->cyclic_refresh;
  unsigned char *const seg_map = cpi->enc_seg.map;
  int i, block_count, bl_index, sb_rows, sb_cols, sbs_in_frame;
  int xmis, ymis, x, y;
  const int map_cells = mi_params->mi_rows * mi_params->mi_cols;
  const int active_now = cpi->active_map.enabled || cpi->active_map.update;
  const int full_clear = active_now || cr->force_full_clear ||
                         !cr->map_initialized ||
                         cr->map_rows != mi_params->mi_rows ||
                         cr->map_cols != mi_params->mi_cols;
  if (full_clear) {
    memset(seg_map, CR_SEGMENT_ID_BASE, map_cells);
  } else {
    for (int k = 0; k < cr->span_count; ++k) {
      const CyclicRefreshSpan *const sp = &cr->spans[k];
      for (int yy = 0; yy < sp->ymis; ++yy) {
        memset(seg_map + sp->offset + yy * mi_params->mi_cols,
               CR_SEGMENT_ID_BASE, sp->xmis);
      }
    }
  }
  cr->span_count = 0;
  cr->map_initialized = 1;
  cr->map_rows = mi_params->mi_rows;
  cr->map_cols = mi_params->mi_cols;
  cr->force_full_clear = active_now;
  sb_cols = (mi_params->mi_cols + cm->mib_size - 1) / cm->mib_size;
  sb_rows = (mi_params->mi_rows + cm->mib_size - 1) / cm->mib_size;
  sbs_in_frame = sb_cols * sb_rows;
  // Number of target blocks to get the q delta (segment 1).
  block_count =
      cr->percent_refresh * mi_params->mi_rows * mi_params->mi_cols / 100;
  // Set the segmentation map: cycle through the superblocks, starting at
  // cr->mb_index, and stopping when either block_count blocks have been found
  // to be refreshed, or we have passed through whole frame.
  if (cr->sb_index >= sbs_in_frame) cr->sb_index = 0;
  assert(cr->sb_index < sbs_in_frame);
  i = cr->sb_index;
  cr->target_num_seg_blocks = 0;
  // TODO(any): Ensure the population of
  // cpi->common.features.allow_screen_content_tools and use the same instead
  // of cpi->oxcf.tune_cfg.content == AVM_CONTENT_SCREEN
  const int qindex_thresh = cpi->oxcf.tune_cfg.content == AVM_CONTENT_SCREEN
                                ? av2_get_qindex(&cm->seg, CR_SEGMENT_ID_BOOST2,
                                                 cm->quant_params.base_qindex,
                                                 cm->seq_params.bit_depth)
                                : 0;
  do {
    int sum_map = 0;
    // Get the mi_row/mi_col corresponding to superblock index i.
    int sb_row_index = (i / sb_cols);
    int sb_col_index = i - sb_row_index * sb_cols;
    int mi_row = sb_row_index * cm->mib_size;
    int mi_col = sb_col_index * cm->mib_size;
    assert(mi_row >= 0 && mi_row < mi_params->mi_rows);
    assert(mi_col >= 0 && mi_col < mi_params->mi_cols);
    bl_index = mi_row * mi_params->mi_cols + mi_col;
    // Loop through all MI blocks in superblock and update map.
    xmis = AVMMIN(mi_params->mi_cols - mi_col, cm->mib_size);
    ymis = AVMMIN(mi_params->mi_rows - mi_row, cm->mib_size);
    for (y = 0; y < ymis; y++) {
      const int row_index = bl_index + y * mi_params->mi_cols;
#if defined(__ARM_NEON)
      const int vector_cells = (xmis / 16) * 16;
      if (vector_cells > 0) {
        if (qindex_thresh == 0) {
          sum_map += cyclic_refresh_update_map_row_q0_neon(
              cr->map + row_index, vector_cells);
        } else {
          sum_map += cyclic_refresh_update_map_row_neon(
              cr->map + row_index, cr->last_coded_q_map + row_index,
              vector_cells, qindex_thresh);
        }
      }
      for (x = vector_cells; x < xmis; x++) {
#else
      for (x = 0; x < xmis; x++) {
#endif
        const int bl_index2 = row_index + x;
        // If the block is as a candidate for clean up then mark it
        // for possible boost/refresh (segment 1). The segment id may get
        // reset to 0 later if block gets coded anything other than GLOBALMV.
        if (cr->map[bl_index2] == 0) {
          if (qindex_thresh == 0 ||
              cr->last_coded_q_map[bl_index2] > qindex_thresh)
            sum_map++;
        } else if (cr->map[bl_index2] < 0) {
          cr->map[bl_index2]++;
        }
      }
    }
    // Enforce constant segment over superblock.
    // If segment is at least half of superblock, set to 1.
    if (sum_map >= xmis * ymis / 2) {
      record_map_span(cr, bl_index, xmis, ymis);
      for (y = 0; y < ymis; y++) {
        memset(seg_map + bl_index + y * mi_params->mi_cols,
               CR_SEGMENT_ID_BOOST1, (size_t)xmis);
      }
      cr->target_num_seg_blocks += xmis * ymis;
    }
    i++;
    if (i == sbs_in_frame) {
      i = 0;
    }
  } while (cr->target_num_seg_blocks < block_count && i != cr->sb_index);
  cr->sb_index = i;
}

// Set cyclic refresh parameters.
void av2_cyclic_refresh_update_parameters(AV2_COMP *const cpi,
                                          const FRAME_TYPE frame_type) {
  // TODO(marpan): Parameters need to be tuned.
  const RATE_CONTROL *const rc = &cpi->rc;
  const AV2_COMMON *const cm = &cpi->common;
  CYCLIC_REFRESH *const cr = cpi->cyclic_refresh;
  int num4x4bl = cm->mi_params.MBs << 4;
  int target_refresh = 0;
  double weight_segment_target = 0;
  double weight_segment = 0;
  int qp_thresh = AVMMIN(20, rc->best_quality << 1);
  int qp_max_thresh = 118 * MAXQ >> 7;
  cr->apply_cyclic_refresh = 1;
  if (frame_type == KEY_FRAME || frame_type == INTRA_ONLY_FRAME ||
      is_lossless_requested(&cpi->oxcf.rc_cfg) ||
      rc->avg_frame_qindex[INTER_FRAME] < qp_thresh ||
      (rc->frames_since_key > 20 &&
       rc->avg_frame_qindex[INTER_FRAME] > qp_max_thresh) ||
      (cr->avg_frame_low_motion < 45 && rc->frames_since_key > 40)) {
    cr->apply_cyclic_refresh = 0;
    return;
  }
  cr->percent_refresh = 10;
  cr->max_qdelta_perc = 60;
  cr->time_for_refresh = 0;
  cr->motion_thresh = 32;
  cr->rate_boost_fac = 15;
  // Use larger delta-qp (increase rate_ratio_qdelta) for first few (~4)
  // periods of the refresh cycle, after a key frame.
  // Account for larger interval on base layer for temporal layers.
  if (cr->percent_refresh > 0 &&
      rc->frames_since_key < 400 / cr->percent_refresh) {
    cr->rate_ratio_qdelta = 3.0;
  } else {
    cr->rate_ratio_qdelta = 2.0;
  }
  // Adjust some parameters for low resolutions.
  if (cm->width * cm->height <= 352 * 288) {
    if (rc->avg_frame_bandwidth < 3000) {
      cr->motion_thresh = 16;
      cr->rate_boost_fac = 13;
    } else {
      cr->max_qdelta_perc = 70;
      cr->rate_ratio_qdelta = AVMMAX(cr->rate_ratio_qdelta, 2.5);
    }
  }
  if (cpi->oxcf.rc_cfg.mode == AVM_VBR) {
    // To be adjusted for VBR mode, e.g., based on gf period and boost.
    // For now use smaller qp-delta (than CBR), no second boosted seg, and
    // turn-off (no refresh) on golden refresh (since it's already boosted).
    cr->percent_refresh = 10;
    cr->rate_ratio_qdelta = 1.5;
    cr->rate_boost_fac = 10;
  }
  // Weight for segment prior to encoding: take the average of the target
  // number for the frame to be encoded and the actual from the previous frame.
  // Use the target if its less. To be used for setting the base qp for the
  // frame in av2_rc_regulate_q.
  target_refresh =
      cr->percent_refresh * cm->mi_params.mi_rows * cm->mi_params.mi_cols / 100;
  weight_segment_target = (double)(target_refresh) / num4x4bl;
  weight_segment = (double)((target_refresh + cr->actual_num_seg1_blocks +
                             cr->actual_num_seg2_blocks) >>
                            1) /
                   num4x4bl;
  if (weight_segment_target < 7 * weight_segment / 8)
    weight_segment = weight_segment_target;
  cr->weight_segment = weight_segment;
}

// Setup cyclic background refresh: set delta q and segmentation map.
void av2_cyclic_refresh_setup(AV2_COMP *const cpi) {
  AV2_COMMON *const cm = &cpi->common;
  const RATE_CONTROL *const rc = &cpi->rc;
  CYCLIC_REFRESH *const cr = cpi->cyclic_refresh;
  struct segmentation *const seg = &cm->seg;
  int resolution_change =
      cm->prev_frame && (cm->width != cm->prev_frame->width ||
                         cm->height != cm->prev_frame->height);
  if (resolution_change) av2_cyclic_refresh_reset_resize(cpi);
  if (cm->current_frame.frame_number == 0) cr->low_content_avg = 0.0;
  if (!cr->apply_cyclic_refresh) {
    // Set segmentation map to 0 and disable.
    unsigned char *const seg_map = cpi->enc_seg.map;
    memset(seg_map, 0, cm->mi_params.mi_rows * cm->mi_params.mi_cols);
    cr->span_count = 0;
    cr->map_initialized = 1;
    cr->map_rows = cm->mi_params.mi_rows;
    cr->map_cols = cm->mi_params.mi_cols;
    cr->force_full_clear = cpi->active_map.enabled || cpi->active_map.update;
    av2_disable_segmentation(&cm->seg);
    if (cm->current_frame.frame_type == KEY_FRAME) {
      for (int i = 0; i <= (cm->mi_params.mi_rows * cm->mi_params.mi_cols); i++)
        cr->last_coded_q_map[i] =
            MAXQ_FOR_GIVEN_BIT_DEPTH(cm->seq_params.bit_depth);

      cr->sb_index = 0;
    }
    return;
  } else {
    const double q = av2_convert_qindex_to_q(cm->quant_params.base_qindex,
                                             cm->seq_params.bit_depth);
    avm_clear_system_state();
    // Set rate threshold to some multiple (set to 2 for now) of the target
    // rate (target is given by sb64_target_rate and scaled by 256).
    cr->thresh_rate_sb = ((int64_t)(rc->sb64_target_rate) << 8) << 2;
    // Distortion threshold, quadratic in Q, scale factor to be adjusted.
    // q will not exceed 457, so (q * q) is within 32bit; see:
    // av2_convert_qindex_to_q(), av2_ac_quant(), ac_qlookup*[].
    cr->thresh_dist_sb = ((int64_t)(q * q)) << 4;

    // Set up segmentation.
    // Clear down the segment map.
    av2_enable_segmentation(&cm->seg);
    av2_clearall_segfeatures(seg);

    // Segment BASE "Q" feature is disabled so it defaults to the baseline Q.
    av2_disable_segfeature(seg, CR_SEGMENT_ID_BASE, SEG_LVL_ALT_Q);
    // Use segment BOOST1 for in-frame Q adjustment.
    av2_enable_segfeature(seg, CR_SEGMENT_ID_BOOST1, SEG_LVL_ALT_Q);
    // Use segment BOOST2 for more aggressive in-frame Q adjustment.
    av2_enable_segfeature(seg, CR_SEGMENT_ID_BOOST2, SEG_LVL_ALT_Q);

    // Set the q delta for segment BOOST1.
    const CommonQuantParams *const quant_params = &cm->quant_params;
    int qindex_delta =
        compute_deltaq(cpi, quant_params->base_qindex, cr->rate_ratio_qdelta);
    cr->qindex_delta[1] = qindex_delta;

    // Compute rd-mult for segment BOOST1.

    const int qindex2 = clamp(
        quant_params->base_qindex + quant_params->y_dc_delta_q + qindex_delta,
        0, MAXQ_FOR_GIVEN_BIT_DEPTH(cm->seq_params.bit_depth));

    cr->rdmult = av2_compute_rd_mult(cpi, qindex2);

    av2_set_segdata(seg, CR_SEGMENT_ID_BOOST1, SEG_LVL_ALT_Q, qindex_delta);

    // Set a more aggressive (higher) q delta for segment BOOST2.
    qindex_delta = compute_deltaq(
        cpi, quant_params->base_qindex,
        AVMMIN(CR_MAX_RATE_TARGET_RATIO,
               0.1 * cr->rate_boost_fac * cr->rate_ratio_qdelta));
    cr->qindex_delta[2] = qindex_delta;
    av2_set_segdata(seg, CR_SEGMENT_ID_BOOST2, SEG_LVL_ALT_Q, qindex_delta);

    // Update the segmentation and refresh map.
    cyclic_refresh_update_map(cpi);
  }
}

int av2_cyclic_refresh_get_rdmult(const CYCLIC_REFRESH *cr) {
  return cr->rdmult;
}

void av2_cyclic_refresh_reset_resize(AV2_COMP *const cpi) {
  const AV2_COMMON *const cm = &cpi->common;
  CYCLIC_REFRESH *const cr = cpi->cyclic_refresh;
  memset(cr->map, 0, cm->mi_params.mi_rows * cm->mi_params.mi_cols);
  cr->span_count = 0;
  cr->map_initialized = 0;
  cr->map_rows = 0;
  cr->map_cols = 0;
  cr->force_full_clear = 0;
  cr->sb_index = 0;
  cr->apply_cyclic_refresh = 0;
}
