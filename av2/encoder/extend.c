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

#include "avm_dsp/avm_dsp_common.h"
#include "avm_mem/avm_mem.h"
#include "avm_ports/mem.h"

#include "av2/common/common.h"
#include "av2/encoder/extend.h"

// Copy one row into a run of border rows. When the rows are fully contiguous
// (linesize == dst_pitch), seed the first row and double the initialized span
// with log2(rows) large copies instead of rows short ones.
static void repeat_border_rows(uint16_t *dst, int dst_pitch, int rows,
                               int linesize, const uint16_t *src) {
  if (rows <= 0) return;
  const size_t line_bytes = (size_t)linesize * sizeof(*src);
  if (linesize != dst_pitch) {
    if (linesize < dst_pitch) {
      int i = 0;
      for (; i + 4 <= rows; i += 4) {
        uint16_t *const d0 = dst;
        uint16_t *const d1 = d0 + dst_pitch;
        uint16_t *const d2 = d1 + dst_pitch;
        uint16_t *const d3 = d2 + dst_pitch;
        int col = 0;
        for (; col + 32 <= linesize; col += 32) {
          uint16_t strip[32];
          memcpy(strip, src + col, sizeof(strip));
          memcpy(d0 + col, strip, sizeof(strip));
          memcpy(d1 + col, strip, sizeof(strip));
          memcpy(d2 + col, strip, sizeof(strip));
          memcpy(d3 + col, strip, sizeof(strip));
        }
        if (col < linesize) {
          const size_t tail = (size_t)(linesize - col) * sizeof(*src);
          memcpy(d0 + col, src + col, tail);
          memcpy(d1 + col, src + col, tail);
          memcpy(d2 + col, src + col, tail);
          memcpy(d3 + col, src + col, tail);
        }
        dst += (size_t)4 * dst_pitch;
      }
      for (; i < rows; i++) {
        memcpy(dst, src, line_bytes);
        dst += dst_pitch;
      }
      return;
    }
    for (int i = 0; i < rows; i++) {
      memcpy(dst, src, line_bytes);
      dst += dst_pitch;
    }
    return;
  }
  memcpy(dst, src, line_bytes);
  int done = 1;
  while (done < rows) {
    const int n = (rows - done < done) ? rows - done : done;
    memcpy(dst + (size_t)done * dst_pitch, dst,
           (size_t)n * dst_pitch * sizeof(*src));
    done += n;
  }
}

// Replicate one sample across a lateral border. Common border lengths are
// multiples of 32 samples; emit unrolled 64-bit duplicate stores for those and
// a bounded scalar tail for odd crops and padded right edges.
static inline void fill_extend_uint16(uint16_t *dst, uint16_t val, int count) {
  const uint64_t v64 = (uint64_t)val * 0x0001000100010001ULL;
  while (count >= 32) {
    for (int k = 0; k < 8; k++) memcpy(dst + 4 * k, &v64, sizeof(v64));
    dst += 32;
    count -= 32;
  }
  while (count >= 4) {
    memcpy(dst, &v64, sizeof(v64));
    dst += 4;
    count -= 4;
  }
  if (count >= 2) {
    memcpy(dst, &v64, 4);
    dst += 2;
    count -= 2;
  }
  if (count) *dst = val;
}

static void highbd_copy_and_extend_plane(const uint16_t *src, int src_pitch,
                                         uint16_t *dst, int dst_pitch, int w,
                                         int h, int extend_top, int extend_left,
                                         int extend_bottom, int extend_right) {
  int i, linesize;

  // copy the left and right most columns out
  const uint16_t *src_ptr1 = src;
  const uint16_t *src_ptr2 = src + w - 1;
  uint16_t *dst_ptr1 = dst - extend_left;
  uint16_t *dst_ptr2 = dst + w;

  for (i = 0; i < h; i++) {
    fill_extend_uint16(dst_ptr1, src_ptr1[0], extend_left);
    memcpy(dst_ptr1 + extend_left, src_ptr1, w * sizeof(src_ptr1[0]));
    fill_extend_uint16(dst_ptr2, src_ptr2[0], extend_right);
    src_ptr1 += src_pitch;
    src_ptr2 += src_pitch;
    dst_ptr1 += dst_pitch;
    dst_ptr2 += dst_pitch;
  }

  // Now copy the top and bottom lines into each line of the respective
  // borders
  const uint16_t *top_src = dst - extend_left;
  const uint16_t *bottom_src = dst + dst_pitch * (h - 1) - extend_left;
  uint16_t *top_dst = dst + dst_pitch * (-extend_top) - extend_left;
  uint16_t *bottom_dst = dst + dst_pitch * (h)-extend_left;
  linesize = extend_left + extend_right + w;
  assert(linesize <= dst_pitch);

  repeat_border_rows(top_dst, dst_pitch, extend_top, linesize, top_src);
  repeat_border_rows(bottom_dst, dst_pitch, extend_bottom, linesize,
                     bottom_src);
}

void av2_copy_and_extend_frame_plane(const YV12_BUFFER_CONFIG *src,
                                     YV12_BUFFER_CONFIG *dst, int plane) {
  if (plane == 0) {
    const int et_y = dst->border;
    const int el_y = dst->border;
    const int er_y = AVMMAX(src->y_crop_width + dst->border,
                            ALIGN_POWER_OF_TWO(src->y_crop_width, 6)) -
                     src->y_crop_width;
    const int eb_y = AVMMAX(src->y_crop_height + dst->border,
                            ALIGN_POWER_OF_TWO(src->y_crop_height, 6)) -
                     src->y_crop_height;
    highbd_copy_and_extend_plane(src->y_buffer, src->y_stride, dst->y_buffer,
                                 dst->y_stride, src->y_crop_width,
                                 src->y_crop_height, et_y, el_y, eb_y, er_y);
    return;
  }
  if (src->monochrome) return;
  const int et_y = dst->border;
  const int el_y = dst->border;
  const int er_y = AVMMAX(src->y_crop_width + dst->border,
                          ALIGN_POWER_OF_TWO(src->y_crop_width, 6)) -
                   src->y_crop_width;
  const int eb_y = AVMMAX(src->y_crop_height + dst->border,
                          ALIGN_POWER_OF_TWO(src->y_crop_height, 6)) -
                   src->y_crop_height;
  const int et_uv = et_y >> src->subsampling_y;
  const int el_uv = el_y >> src->subsampling_x;
  const int eb_uv = eb_y >> src->subsampling_y;
  const int er_uv = er_y >> src->subsampling_x;
  highbd_copy_and_extend_plane(
      plane == 1 ? src->u_buffer : src->v_buffer, src->uv_stride,
      plane == 1 ? dst->u_buffer : dst->v_buffer, dst->uv_stride,
      src->uv_crop_width, src->uv_crop_height, et_uv, el_uv, eb_uv, er_uv);
}

void av2_copy_and_extend_frame(const YV12_BUFFER_CONFIG *src,
                               YV12_BUFFER_CONFIG *dst) {
  av2_copy_and_extend_frame_plane(src, dst, 0);
  if (!src->monochrome) {
    av2_copy_and_extend_frame_plane(src, dst, 1);
    av2_copy_and_extend_frame_plane(src, dst, 2);
  }
}
