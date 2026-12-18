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

#include <math.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "avm_ports/mem.h"
#include "avm_ports/avm_once.h"

#include "av2/encoder/aq_variance.h"
#include "av2/common/seg_common.h"
#include "av2/encoder/encodeframe.h"
#include "av2/encoder/ratectrl.h"
#include "av2/encoder/rd.h"
#include "av2/encoder/segmentation.h"
#include "av2/encoder/dwt.h"
#include "avm_ports/system_state.h"

#define LOG_BLOCK_VAR_LUT_SIZE 4096
static double log_block_var_lut[LOG_BLOCK_VAR_LUT_SIZE];

static void init_log_block_var_lut(void) {
  for (int i = 0; i < LOG_BLOCK_VAR_LUT_SIZE; ++i) {
    log_block_var_lut[i] = log(1.0 + i);
  }
}

static const double rate_ratio[MAX_SEGMENTS] = { 2.2, 1.7, 1.3, 1.0,
                                                 0.9, .8,  .7,  .6 };

static const double deltaq_rate_ratio[MAX_SEGMENTS] = { 2.5,  2.0, 1.5, 1.0,
                                                        0.75, 1.0, 1.0, 1.0 };

#define ENERGY_MIN (-4)
#define ENERGY_MAX (1)
#define ENERGY_SPAN (ENERGY_MAX - ENERGY_MIN + 1)
#define ENERGY_IN_BOUNDS(energy) \
  assert((energy) >= ENERGY_MIN && (energy) <= ENERGY_MAX)

static const int segment_id[ENERGY_SPAN] = { 0, 1, 1, 2, 3, 4 };

#define SEGMENT_ID(i) segment_id[(i) - ENERGY_MIN]

typedef struct VaqDeltaCache {
  int frame_type;
  int base_qindex;
  int bit_depth;
  int is_screen_content_type;
  int best_quality;
  int worst_quality;
  int avg_energy;
  unsigned int valid_mask;
  int qindex_delta[MAX_SEGMENTS_8];
} VaqDeltaCache;

static _Thread_local VaqDeltaCache vaq_delta_cache;

void av2_vaq_frame_setup(AV2_COMP *cpi) {
  AV2_COMMON *cm = &cpi->common;
  const int base_qindex = cm->quant_params.base_qindex;
  struct segmentation *seg = &cm->seg;
  int i;

  int resolution_change =
      cm->prev_frame && (cm->width != cm->prev_frame->width ||
                         cm->height != cm->prev_frame->height);
  int avg_energy = (int)(cpi->twopass.mb_av_energy - 2);
  double avg_ratio;
  if (avg_energy > 7) avg_energy = 7;
  if (avg_energy < 0) avg_energy = 0;
  avg_ratio = rate_ratio[avg_energy];

  if (resolution_change) {
    memset(cpi->enc_seg.map, 0, cm->mi_params.mi_rows * cm->mi_params.mi_cols);
    av2_clearall_segfeatures(seg);
    avm_clear_system_state();
    av2_disable_segmentation(seg);
    return;
  }
  if (frame_is_intra_only(cm) || cm->current_frame.pyramid_level <= 1 ||
      frame_is_sframe(cm)) {
    cpi->vaq_refresh = 1;

    av2_enable_segmentation(seg);
    av2_clearall_segfeatures(seg);

    avm_clear_system_state();

    // TODO: This workaround is needed because existing aq_mode=1 is only
    // defined for 8 energy levles.
    const int max_seg_num = MAX_SEGMENTS_8;
    for (i = 0; i < max_seg_num; ++i) {
      // Set up avg segment id to be 1.0 and adjust the other segments around
      // it.

#if CONFIG_MIXED_LOSSLESS_ENCODE
      (void)avg_ratio;
      int qindex_delta;
      // Assume base QP in command line 100
      if (i > 0) {
        qindex_delta = -base_qindex;
      } else {
        qindex_delta = 0;
      }

#else
      VaqDeltaCache *const cache = &vaq_delta_cache;
      const int frame_type = cm->current_frame.frame_type;
      const int bit_depth = cm->seq_params.bit_depth;
      const int screen = cpi->is_screen_content_type;
      if (cache->frame_type != frame_type ||
          cache->base_qindex != base_qindex || cache->bit_depth != bit_depth ||
          cache->is_screen_content_type != screen ||
          cache->best_quality != cpi->rc.best_quality ||
          cache->worst_quality != cpi->rc.worst_quality ||
          cache->avg_energy != avg_energy) {
        cache->frame_type = frame_type;
        cache->base_qindex = base_qindex;
        cache->bit_depth = bit_depth;
        cache->is_screen_content_type = screen;
        cache->best_quality = cpi->rc.best_quality;
        cache->worst_quality = cpi->rc.worst_quality;
        cache->avg_energy = avg_energy;
        cache->valid_mask = 0;
      }
      int qindex_delta;
      if (cache->valid_mask & (1u << i)) {
        qindex_delta = cache->qindex_delta[i];
      } else {
        qindex_delta = av2_compute_qdelta_by_rate(
            &cpi->rc, frame_type, base_qindex, rate_ratio[i] / avg_ratio,
            screen, bit_depth);
        // We don't allow qindex 0 in a segment if the base value is not 0.
        // Q index 0 (lossless) implies 4x4 encoding only and in AQ mode a
        // segment Q delta is sometimes applied without going back around the
        // rd loop. This could lead to an illegal combination of partition size
        // and q.
        if ((base_qindex != 0) && ((base_qindex + qindex_delta) == 0)) {
          qindex_delta = -base_qindex + 1;
        }
        cache->qindex_delta[i] = qindex_delta;
        cache->valid_mask |= 1u << i;
      }
#endif  // CONFIG_MIXED_LOSSLESS_ENCODE

      av2_set_segdata(seg, i, SEG_LVL_ALT_Q, qindex_delta);
      av2_enable_segfeature(seg, i, SEG_LVL_ALT_Q);
    }

    // TODO: This workaround is needed because existing aq_mode=1 is only
    // defined for 8 energy levles, hence mapped to seg_id = [0..7] only. So,
    // until it is defined. disable ALT_Q/seg_id MAX_SEGMENTS_8 or greater.
    //
    // Please refer to the code, where energy level decides the seg_id,
    // in setup_block_rdmult()
    //   energy = av2_log_block_var(cpi, x, bsize);
    //   mbmi->segment_id = energy;

    SequenceHeader *const seq_params = &cm->seq_params;
    cm->seg.enable_ext_seg = seq_params->enable_ext_seg;

    if (cm->seg.enable_ext_seg) {
      for (i = MAX_SEGMENTS_8; i < MAX_SEGMENTS; ++i) {
        av2_disable_segfeature(seg, i, SEG_LVL_ALT_Q);
      }
    }
  }
}

static AVM_INLINE unsigned int variance_4x4_from_sum_sse(
    uint64_t sum, uint64_t sse, avm_bit_depth_t bit_depth) {
  if (bit_depth == AVM_BITS_10) {
    const uint32_t s = (uint32_t)ROUND_POWER_OF_TWO(sse, 4);
    const uint32_t sm = (uint32_t)ROUND_POWER_OF_TWO(sum, 2);
    const int64_t var = (int64_t)s - (((int64_t)sm * sm) / 16);
    return var > 0 ? (uint32_t)var : 0;
  }
  if (bit_depth == AVM_BITS_12) {
    const uint32_t s = (uint32_t)ROUND_POWER_OF_TWO(sse, 8);
    const uint32_t sm = (uint32_t)ROUND_POWER_OF_TWO(sum, 4);
    const int64_t var = (int64_t)s - (((int64_t)sm * sm) / 16);
    return var > 0 ? (uint32_t)var : 0;
  }
  const uint32_t s = (uint32_t)sse;
  const uint32_t sm = (uint32_t)sum;
  return s - (uint32_t)(((int64_t)sm * sm) / 16);
}

static AVM_INLINE void sum_sse_4x4(const uint16_t *p, int stride,
                                   uint32_t *sum_out, uint32_t *sse_out) {
  uint32_t sum = 0;
  uint32_t sse = 0;
  for (int r = 0; r < 4; ++r) {
    const uint16_t *row = p + r * stride;
    for (int c = 0; c < 4; ++c) {
      const uint32_t v = row[c];
      sum += v;
      sse += v * v;
    }
  }
  *sum_out = sum;
  *sse_out = sse;
}

#if defined(__ARM_NEON)
static AVM_INLINE void sum_sse_16x4_neon(const uint16_t *p, int stride,
                                         uint32_t sum_out[4],
                                         uint32_t sse_out[4]) {
  uint32x4_t s0 = vdupq_n_u32(0);
  uint32x4_t s1 = s0, s2 = s0, s3 = s0;
  uint32x4_t q0 = s0, q1 = s0, q2 = s0, q3 = s0;
  for (int r = 0; r < 4; ++r, p += stride) {
    const uint16x8_t a = vld1q_u16(p);
    const uint16x8_t b = vld1q_u16(p + 8);
    const uint16x4_t c0 = vget_low_u16(a);
    const uint16x4_t c1 = vget_high_u16(a);
    const uint16x4_t c2 = vget_low_u16(b);
    const uint16x4_t c3 = vget_high_u16(b);
    s0 = vaddw_u16(s0, c0);
    s1 = vaddw_u16(s1, c1);
    s2 = vaddw_u16(s2, c2);
    s3 = vaddw_u16(s3, c3);
    q0 = vmlal_u16(q0, c0, c0);
    q1 = vmlal_u16(q1, c1, c1);
    q2 = vmlal_u16(q2, c2, c2);
    q3 = vmlal_u16(q3, c3, c3);
  }
  sum_out[0] = vaddvq_u32(s0);
  sum_out[1] = vaddvq_u32(s1);
  sum_out[2] = vaddvq_u32(s2);
  sum_out[3] = vaddvq_u32(s3);
  sse_out[0] = vaddvq_u32(q0);
  sse_out[1] = vaddvq_u32(q1);
  sse_out[2] = vaddvq_u32(q2);
  sse_out[3] = vaddvq_u32(q3);
}
#endif

int av2_log_block_var(const AV2_COMP *cpi, MACROBLOCK *x, BLOCK_SIZE bs
#if CONFIG_MIXED_LOSSLESS_ENCODE
                      ,
                      int mi_row, int mi_col
#endif  // CONFIG_MIXED_LOSSLESS_ENCODE
) {
  // This functions returns a score for the blocks local variance as calculated
  // by: sum of the log of the (4x4 variances) of each subblock to the current
  // block (x,bs)
  // * 32 / number of pixels in the block_size.
  // This is used for segmentation because to avoid situations in which a large
  // block with a gentle gradient gets marked high variance even though each
  // subblock has a low variance.   This allows us to assign the same segment
  // number for the same sorts of area regardless of how the partitioning goes.

  MACROBLOCKD *xd = &x->e_mbd;
  double var = 0;
  int i, j;

#if CONFIG_MIXED_LOSSLESS_ENCODE
  int curr_sb_row = mi_row / cpi->common.mib_size;
  int curr_sb_col = mi_col / cpi->common.mib_size;
  int middle_sb_rows =
      (cpi->common.mi_params.mi_rows / cpi->common.mib_size) >> 1;
  int middle_sb_cols =
      (cpi->common.mi_params.mi_cols / cpi->common.mib_size) >> 1;
  int min_sb_rows = AVMMAX(0, middle_sb_rows - 1);
  int max_sb_rows = AVMMIN(cpi->common.mi_params.mi_rows / cpi->common.mib_size,
                           middle_sb_rows + 1);
  int min_sb_cols = AVMMAX(0, middle_sb_cols - 1);
  int max_sb_cols = AVMMIN(cpi->common.mi_params.mi_cols / cpi->common.mib_size,
                           middle_sb_cols + 1);
  int lossless = 1;
  lossless &= (curr_sb_row >= min_sb_rows) && (curr_sb_row <= max_sb_rows);
  lossless &= (curr_sb_col >= min_sb_cols) && (curr_sb_col <= max_sb_cols);
  return lossless;
#endif  // CONFIG_MIXED_LOSSLESS_ENCODE

  int right_overflow =
      (xd->mb_to_right_edge < 0) ? ((-xd->mb_to_right_edge) >> 3) : 0;
  int bottom_overflow =
      (xd->mb_to_bottom_edge < 0) ? ((-xd->mb_to_bottom_edge) >> 3) : 0;

  const int bw = MI_SIZE * mi_size_wide[bs] - right_overflow;
  const int bh = MI_SIZE * mi_size_high[bs] - bottom_overflow;

  avm_clear_system_state();
  avm_once(init_log_block_var_lut);

  const uint16_t *src = x->plane[0].src.buf;
  const int stride = x->plane[0].src.stride;
  const avm_bit_depth_t bit_depth = cpi->common.seq_params.bit_depth;
  for (i = 0; i < bh; i += 4) {
    const uint16_t *row = src + i * stride;
    j = 0;
#if defined(__ARM_NEON)
    for (; j + 16 <= bw; j += 16) {
      uint32_t sum[4], sse[4];
      sum_sse_16x4_neon(row + j, stride, sum, sse);
      for (int k = 0; k < 4; ++k) {
        const unsigned int v =
            variance_4x4_from_sum_sse(sum[k], sse[k], bit_depth) / 16;
        var += v < LOG_BLOCK_VAR_LUT_SIZE ? log_block_var_lut[v]
                                          : log(1.0 + v);
      }
    }
#endif
    for (; j < bw; j += 4) {
      uint32_t sum, sse;
      sum_sse_4x4(row + j, stride, &sum, &sse);
      const unsigned int v =
          variance_4x4_from_sum_sse(sum, sse, bit_depth) / 16;
      var += v < LOG_BLOCK_VAR_LUT_SIZE ? log_block_var_lut[v] : log(1.0 + v);
    }
  }
  // Use average of 4x4 log variance. The range for 8 bit 0 - 9.704121561.
  var /= (bw / 4 * bh / 4);
  if (var > 7) var = 7;

  avm_clear_system_state();
  return (int)(var);
}

#define DEFAULT_E_MIDPOINT 10.0

// The Haar AC SAD only counts the 48 coefficients outside the coarsest
// low-pass subband. Those are exactly the first-level row/column high-pass
// outputs, so compute just that stage instead of running all four levels.
static int haar_ac_sad_8x8(const uint16_t *src, int stride) {
  int32_t low[8][4];
  int32_t high[8][4];
  for (int r = 0; r < 8; ++r) {
    const uint16_t *row = src + r * stride;
    int32_t x[8];
    for (int i = 0; i < 8; ++i) x[i] = ((int32_t)row[i]) << 2;
    int32_t l[4];
    int32_t h[4];
    for (int k = 0; k < 3; ++k) {
      const int32_t rv = x[2 * k];
      l[k] = rv * 2;
      h[k] = x[2 * k + 1] - ((rv + x[2 * k + 2] + 1) >> 1);
    }
    l[3] = x[6] * 2;
    h[3] = x[7] - x[6];
    int32_t rv = h[0];
    for (int k = 0; k < 4; ++k) {
      l[k] += (rv + h[k] + 1) >> 1;
      rv = h[k];
    }
    for (int k = 0; k < 4; ++k) {
      low[r][k] = l[k];
      high[r][k] = h[k];
    }
  }
  int acsad = 0;
  for (int j = 0; j < 8; ++j) {
    int32_t x[8];
    if (j < 4) {
      for (int r = 0; r < 8; ++r) x[r] = low[r][j];
    } else {
      for (int r = 0; r < 8; ++r) x[r] = high[r][j - 4];
    }
    int32_t l[4];
    int32_t h[4];
    for (int k = 0; k < 3; ++k) {
      const int32_t rv = x[2 * k];
      l[k] = rv;
      h[k] = (2 * x[2 * k + 1] - (rv + x[2 * k + 2]) + 2) >> 2;
    }
    l[3] = x[6];
    h[3] = (x[7] - x[6] + 1) >> 1;
    int32_t rv = h[0];
    for (int k = 0; k < 4; ++k) {
      l[k] += (rv + h[k] + 1) >> 1;
      rv = h[k];
    }
    if (j < 4) {
      for (int k = 0; k < 4; ++k) acsad += h[k] < 0 ? -h[k] : h[k];
    } else {
      for (int k = 0; k < 4; ++k) {
        acsad += (l[k] < 0 ? -l[k] : l[k]) + (h[k] < 0 ? -h[k] : h[k]);
      }
    }
  }
  return acsad;
}

static unsigned int haar_ac_energy(MACROBLOCK *x, BLOCK_SIZE bs) {
  int stride = x->plane[0].src.stride;
  uint16_t *buf = x->plane[0].src.buf;
  const int bw = MI_SIZE * mi_size_wide[bs];
  const int bh = MI_SIZE * mi_size_high[bs];

  int var = 0;
  for (int r = 0; r < bh; r += 8)
    for (int c = 0; c < bw; c += 8) {
      var += haar_ac_sad_8x8(buf + c + r * stride, stride);
    }

  return (unsigned int)((uint64_t)var * 256) >> num_pels_log2_lookup[bs];
}

double av2_log_block_wavelet_energy(MACROBLOCK *x, BLOCK_SIZE bs) {
  unsigned int haar_sad = haar_ac_energy(x, bs);
  avm_clear_system_state();
  return log(haar_sad + 1.0);
}

int av2_block_wavelet_energy_level(const AV2_COMP *cpi, MACROBLOCK *x,
                                   BLOCK_SIZE bs) {
  (void)cpi;
  avm_clear_system_state();
  const unsigned int haar_sad = haar_ac_energy(x, bs);
  if (haar_sad < 665) return -4;
  if (haar_sad < 1808) return -3;
  if (haar_sad < 4914) return -2;
  if (haar_sad < 13359) return -1;
  if (haar_sad < 36315) return 0;
  return 1;
}

typedef struct PerceptualQLadderCache {
  int frame_type;
  int base_qindex;
  int bit_depth;
  int is_screen_content_type;
  int best_quality;
  int worst_quality;
  unsigned int valid_mask;
  int qindex[ENERGY_SPAN];
} PerceptualQLadderCache;

static _Thread_local PerceptualQLadderCache q_ladder_cache;

int av2_compute_q_from_energy_level_deltaq_mode(const AV2_COMP *const cpi,
                                                int block_var_level) {
  int rate_level;
  const AV2_COMMON *const cm = &cpi->common;

  if (DELTA_Q_PERCEPTUAL_MODULATION == 1) {
    ENERGY_IN_BOUNDS(block_var_level);
    rate_level = SEGMENT_ID(block_var_level);
  } else {
    rate_level = block_var_level;
  }
  const int frame_type = cm->current_frame.frame_type;
  const int base_qindex = cm->quant_params.base_qindex;
  const int bit_depth = cm->seq_params.bit_depth;
  const int is_screen_content_type = cpi->is_screen_content_type;
  const int best_quality = cpi->rc.best_quality;
  const int worst_quality = cpi->rc.worst_quality;
  PerceptualQLadderCache *const cache = &q_ladder_cache;
  if (cache->frame_type != frame_type ||
      cache->base_qindex != base_qindex || cache->bit_depth != bit_depth ||
      cache->is_screen_content_type != is_screen_content_type ||
      cache->best_quality != best_quality ||
      cache->worst_quality != worst_quality) {
    cache->frame_type = frame_type;
    cache->base_qindex = base_qindex;
    cache->bit_depth = bit_depth;
    cache->is_screen_content_type = is_screen_content_type;
    cache->best_quality = best_quality;
    cache->worst_quality = worst_quality;
    cache->valid_mask = 0;
  }
  const int level_index = block_var_level - ENERGY_MIN;
  if (!(DELTA_Q_PERCEPTUAL_MODULATION == 1) || level_index < 0 ||
      level_index >= ENERGY_SPAN ||
      !(cache->valid_mask & (1u << level_index))) {
    int qindex_delta = av2_compute_qdelta_by_rate(
        &cpi->rc, cm->current_frame.frame_type, base_qindex,
        deltaq_rate_ratio[rate_level], cpi->is_screen_content_type,
        cm->seq_params.bit_depth);
    if ((base_qindex != 0) && ((base_qindex + qindex_delta) == 0)) {
      qindex_delta = -base_qindex + 1;
    }
    const int qindex = base_qindex + qindex_delta;
    if (DELTA_Q_PERCEPTUAL_MODULATION == 1 && level_index >= 0 &&
        level_index < ENERGY_SPAN) {
      cache->qindex[level_index] = qindex;
      cache->valid_mask |= 1u << level_index;
    }
    return qindex;
  }
  return cache->qindex[level_index];
}
