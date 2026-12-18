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
#include <stdlib.h>

#include "config/avm_config.h"

#include "avm_ports/mem.h"
#include "avm_scale/yv12config.h"
#include "av2/common/common.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/extend.h"
#include "av2/encoder/lookahead.h"

/* Return the buffer at the given absolute index and increment the index */
static struct lookahead_entry *pop(struct lookahead_ctx *ctx, int *idx) {
  int index = *idx;
  struct lookahead_entry *buf = ctx->buf + index;

  assert(index < ctx->max_sz);
  if (++index >= ctx->max_sz) index -= ctx->max_sz;
  *idx = index;
  return buf;
}

// Initialize the geometry fields that are observable before a slot's backing
// storage is allocated. Matches avm_realloc_frame_buffer() for these inputs.
static void init_lookahead_image_geometry(YV12_BUFFER_CONFIG *img, int width,
                                          int height, int subsampling_x,
                                          int subsampling_y, int border) {
  const int aligned_width = (width + 7) & ~7;
  const int aligned_height = (height + 7) & ~7;
  const int y_stride = ((aligned_width + 2 * border) + 31) & ~31;
  img->y_crop_width = width;
  img->y_crop_height = height;
  img->y_width = aligned_width;
  img->y_height = aligned_height;
  img->y_stride = y_stride;
  img->uv_crop_width = (width + subsampling_x) >> subsampling_x;
  img->uv_crop_height = (height + subsampling_y) >> subsampling_y;
  img->uv_width = aligned_width >> subsampling_x;
  img->uv_height = aligned_height >> subsampling_y;
  img->uv_stride = y_stride >> subsampling_x;
  img->border = border;
  img->subsampling_x = subsampling_x;
  img->subsampling_y = subsampling_y;
}

// Returns true when av2_copy_and_extend_frame(src, dst) writes every sample of
// a buffer allocated with the given geometry: the guaranteed copy-and-extend
// footprint covers each plane's full stride and row count, and there is no
// alignment shift or unwritten chroma plane. In that case the allocation does
// not need to be zeroed first.
static bool lookahead_plane_fully_covered(int plane_stride, int plane_rows,
                                          int crop_width, int crop_height,
                                          int extend_left, int extend_top,
                                          int extend_right, int extend_bottom) {
  if (crop_width <= 0 || crop_height <= 0) return false;
  if (extend_left < 0 || extend_top < 0 || extend_right < 0 ||
      extend_bottom < 0)
    return false;
  const int linesize = extend_left + crop_width + extend_right;
  const int rows = extend_top + crop_height + extend_bottom;
  return linesize == plane_stride && rows == plane_rows;
}

static bool lookahead_push_fills_whole_buffer(const YV12_BUFFER_CONFIG *src,
                                              int width, int height, int ss_x,
                                              int ss_y, int border,
                                              int byte_alignment) {
  if (byte_alignment != 0 || src->monochrome) return false;
  if (src->subsampling_x != ss_x || src->subsampling_y != ss_y) return false;
  const int aligned_width = (width + 7) & ~7;
  const int aligned_height = (height + 7) & ~7;
  const int y_stride = ((aligned_width + 2 * border) + 31) & ~31;
  const int uv_stride = y_stride >> ss_x;
  const int uv_height = aligned_height >> ss_y;
  const int uv_border_h = border >> ss_y;
  const int et_y = border;
  const int el_y = border;
  const int er_y =
      AVMMAX(src->y_width + border, ALIGN_POWER_OF_TWO(src->y_width, 6)) -
      src->y_crop_width;
  const int eb_y =
      AVMMAX(src->y_height + border, ALIGN_POWER_OF_TWO(src->y_height, 6)) -
      src->y_crop_height;
  if (!lookahead_plane_fully_covered(y_stride, aligned_height + 2 * border,
                                     src->y_crop_width, src->y_crop_height,
                                     el_y, et_y, er_y, eb_y))
    return false;
  const int et_uv = et_y >> ss_y;
  const int el_uv = el_y >> ss_x;
  const int eb_uv = eb_y >> ss_y;
  const int er_uv = er_y >> ss_x;
  // Both chroma planes share the same geometry and extent.
  if (!lookahead_plane_fully_covered(uv_stride, uv_height + 2 * uv_border_h,
                                     src->uv_crop_width, src->uv_crop_height,
                                     el_uv, et_uv, er_uv, eb_uv))
    return false;
  return true;
}

void av2_lookahead_destroy(struct lookahead_ctx *ctx) {
  if (ctx) {
    if (ctx->buf) {
      for (int i = 0; i < ctx->max_sz; i++) {
        struct lookahead_entry *entry = &ctx->buf[i];
        if (entry->has_storage) {
          avm_free_frame_buffer(&entry->img);
          entry->has_storage = false;
        } else if (entry->img.metadata != NULL) {
          // Metadata may be attached independently of backing storage.
          avm_remove_metadata_from_frame_buffer(&entry->img);
        }
        assert(entry->img.buffer_alloc == NULL &&
               entry->img.buffer_alloc_sz == 0 &&
               entry->img.y_pyramid == NULL && entry->img.corners == NULL &&
               entry->img.metadata == NULL);
      }
      free(ctx->buf);
    }
    free(ctx);
  }
}

struct lookahead_ctx *av2_lookahead_init(
    int width, int height, int subsampling_x, int subsampling_y, int depth,
    const int border_in_pixels, int byte_alignment, int num_lap_buffers,
    int num_extra_buffers, bool alloc_pyramid) {
  struct lookahead_ctx *ctx = NULL;
  int lag_in_frames = AVMMAX(1, depth);

  // Add the lags to depth and clamp
  depth += num_lap_buffers;
  depth = clamp(depth, 1, MAX_TOTAL_BUFFERS);

  // Allocate memory to keep previous source frames available.
  depth += MAX_PRE_FRAMES;
  depth += num_extra_buffers;
  // Allocate the lookahead structures
  ctx = calloc(1, sizeof(*ctx));
  if (ctx) {
    ctx->max_sz = depth;
    ctx->read_ctxs[ENCODE_STAGE].pop_sz =
        ctx->max_sz - MAX_PRE_FRAMES - num_extra_buffers;
    ctx->extra_sz = num_extra_buffers;
    ctx->updated_idx = 0;
    ctx->read_ctxs[ENCODE_STAGE].valid = 1;
    if (num_lap_buffers) {
      ctx->read_ctxs[LAP_STAGE].pop_sz = lag_in_frames;
      ctx->read_ctxs[LAP_STAGE].valid = 1;
    }
    ctx->init_width = width;
    ctx->init_height = height;
    ctx->init_subsampling_x = subsampling_x;
    ctx->init_subsampling_y = subsampling_y;
    ctx->border_in_pixels = border_in_pixels;
    ctx->byte_alignment = byte_alignment;
    ctx->alloc_pyramid = alloc_pyramid;
    ctx->buf = calloc(depth, sizeof(*ctx->buf));
    if (!ctx->buf) goto fail;
    for (int i = 0; i < depth; i++) {
      init_lookahead_image_geometry(&ctx->buf[i].img, width, height,
                                    subsampling_x, subsampling_y,
                                    border_in_pixels);
    }
  }
  return ctx;
fail:
  av2_lookahead_destroy(ctx);
  return NULL;
}

int av2_lookahead_push(struct lookahead_ctx *ctx, const YV12_BUFFER_CONFIG *src,
                       int64_t ts_start, int64_t ts_end, int disp_order_hint,
                       avm_enc_frame_flags_t flags, bool alloc_pyramid) {
  struct lookahead_entry *buf;
  int width = src->y_crop_width;
  int height = src->y_crop_height;
  int uv_width = src->uv_crop_width;
  int uv_height = src->uv_crop_height;
  int subsampling_x = src->subsampling_x;
  int subsampling_y = src->subsampling_y;
  int larger_dimensions, new_dimensions;

  assert(ctx->read_ctxs[ENCODE_STAGE].valid == 1);
  if (ctx->read_ctxs[ENCODE_STAGE].sz + 1 + MAX_PRE_FRAMES > ctx->max_sz)
    return 1;
  const int old_write_idx = ctx->write_idx;
  const int old_updated_idx = ctx->updated_idx;
  const int old_encode_sz = ctx->read_ctxs[ENCODE_STAGE].sz;
  const int old_lap_sz = ctx->read_ctxs[LAP_STAGE].sz;
  ctx->read_ctxs[ENCODE_STAGE].sz++;
  if (ctx->read_ctxs[LAP_STAGE].valid) {
    ctx->read_ctxs[LAP_STAGE].sz++;
  }
  buf = pop(ctx, &ctx->write_idx);
  if (++ctx->updated_idx >= ctx->max_sz) ctx->updated_idx -= ctx->max_sz;
  assert(ctx->updated_idx < ctx->max_sz);
  new_dimensions = width != buf->img.y_crop_width ||
                   height != buf->img.y_crop_height ||
                   uv_width != buf->img.uv_crop_width ||
                   uv_height != buf->img.uv_crop_height;
  larger_dimensions = width > buf->img.y_width || height > buf->img.y_height ||
                      uv_width > buf->img.uv_width ||
                      uv_height > buf->img.uv_height;
  assert(!larger_dimensions || new_dimensions);

  if (buf->img.buffer_alloc == NULL) {
    YV12_BUFFER_CONFIG new_img;
    memset(&new_img, 0, sizeof(new_img));
    // When the first push is known to overwrite the complete buffer, allocate
    // without the full-plane clearing pass; all other cases keep it.
    const bool defer_clear =
        lookahead_push_fills_whole_buffer(
            src, ctx->init_width, ctx->init_height, ctx->init_subsampling_x,
            ctx->init_subsampling_y, ctx->border_in_pixels,
            ctx->byte_alignment);
    const int alloc_error =
        defer_clear ? avm_alloc_frame_buffer_uncleared(
                          &new_img, ctx->init_width, ctx->init_height,
                          ctx->init_subsampling_x, ctx->init_subsampling_y,
                          ctx->border_in_pixels, ctx->byte_alignment,
                          ctx->alloc_pyramid)
                    : avm_alloc_frame_buffer(
                          &new_img, ctx->init_width, ctx->init_height,
                          ctx->init_subsampling_x, ctx->init_subsampling_y,
                          ctx->border_in_pixels, ctx->byte_alignment,
                          ctx->alloc_pyramid);
    if (alloc_error) {
      ctx->write_idx = old_write_idx;
      ctx->updated_idx = old_updated_idx;
      ctx->read_ctxs[ENCODE_STAGE].sz = old_encode_sz;
      ctx->read_ctxs[LAP_STAGE].sz = old_lap_sz;
      return 1;
    }
    buf->img = new_img;
    buf->has_storage = true;
  }

  if (larger_dimensions) {
    YV12_BUFFER_CONFIG new_img;
    memset(&new_img, 0, sizeof(new_img));
    if (avm_alloc_frame_buffer(&new_img, width, height, subsampling_x,
                               subsampling_y, AVM_BORDER_IN_PIXELS, 0,
                               alloc_pyramid)) {
      ctx->write_idx = old_write_idx;
      ctx->updated_idx = old_updated_idx;
      ctx->read_ctxs[ENCODE_STAGE].sz = old_encode_sz;
      ctx->read_ctxs[LAP_STAGE].sz = old_lap_sz;
      return 1;
    }
    avm_free_frame_buffer(&buf->img);
    buf->img = new_img;
    buf->has_storage = true;
  } else if (new_dimensions) {
    buf->img.y_crop_width = src->y_crop_width;
    buf->img.y_crop_height = src->y_crop_height;
    buf->img.uv_crop_width = src->uv_crop_width;
    buf->img.uv_crop_height = src->uv_crop_height;
    buf->img.subsampling_x = src->subsampling_x;
    buf->img.subsampling_y = src->subsampling_y;
  }
  // Partial copy not implemented yet
  av2_copy_and_extend_frame(src, &buf->img);

  buf->ts_start = ts_start;
  buf->ts_end = ts_end;
  buf->flags = flags;
  if (buf->img.metadata != NULL || src->metadata != NULL) {
    avm_remove_metadata_from_frame_buffer(&buf->img);
    avm_copy_metadata_to_frame_buffer(&buf->img, src->metadata);
  }
  buf->disp_order_hint = disp_order_hint;
  return 0;
}

struct lookahead_entry *av2_lookahead_leave(struct lookahead_ctx *ctx,
                                            int left_disp_order_hint,
                                            COMPRESSOR_STAGE stage) {
  // order hint must be set so that the lookahead buffer can track which entry
  (void)stage;
  struct lookahead_entry *buf = NULL;
  if (ctx) {
    assert(ctx->read_ctxs[stage].valid == 1);
    for (int i = 0; i < ctx->max_sz; i++) {
      if (ctx->buf[i].disp_order_hint == left_disp_order_hint) {
        break;
      }
    }
    ctx->read_ctxs[ENCODE_STAGE].read_idx = ctx->updated_idx;
    ctx->write_idx = ctx->updated_idx;
  }
  return buf;
}

void bru_lookahead_buf_refresh(struct lookahead_ctx *ctx,
                               int refresh_frame_flags,
                               RefCntBuffer *const ref_frame_map[REF_FRAMES],
                               COMPRESSOR_STAGE stage) {
  if (ctx) {
    assert(ctx->read_ctxs[stage].valid == 1);
    int last_idx = ctx->updated_idx - 1;
    if (last_idx < 0) last_idx += ctx->max_sz;
    for (int ref_frame = 0; ref_frame < REF_FRAMES; ref_frame++) {
      if (((refresh_frame_flags >> ref_frame) & 1) == 1 &&
          ref_frame_map[ref_frame]) {
        int target_disp_order = ref_frame_map[ref_frame]->display_order_hint;
        bool use_free_fb = false;
        for (int j = 0; j < ref_frame; j++) {
          if (ref_frame_map[j] &&
              target_disp_order == (int)ref_frame_map[j]->display_order_hint) {
            use_free_fb = true;
          }
        }
        if (use_free_fb) {
          return;
        }
        int found_idx = -1;
        for (int k = 0; k < last_idx; k++) {
          if ((int)ctx->buf[k].disp_order_hint == target_disp_order) {
            found_idx = k;
            break;
          }
        }
        if (found_idx >= 0) {
          // swap last with found
          struct lookahead_entry temp = ctx->buf[found_idx];
          ctx->buf[found_idx] = ctx->buf[last_idx];
          ctx->buf[last_idx] = temp;
          ctx->updated_idx--;
          last_idx--;
        }
      }
    }
    ctx->updated_idx = last_idx + 1;
    if (ctx->updated_idx >= ctx->max_sz) ctx->updated_idx -= ctx->max_sz;
    ctx->read_ctxs[stage].read_idx = ctx->updated_idx;
    ctx->write_idx = ctx->updated_idx;
  }
}

struct lookahead_entry *av2_lookahead_pop(struct lookahead_ctx *ctx, int drain,
                                          COMPRESSOR_STAGE stage) {
  struct lookahead_entry *buf = NULL;
  if (ctx) {
    struct read_ctx *read_ctx = &ctx->read_ctxs[stage];
    assert(read_ctx->valid == 1);
    if (read_ctx->sz && (drain || read_ctx->sz == read_ctx->pop_sz)) {
      buf = pop(ctx, &read_ctx->read_idx);
      read_ctx->sz--;
    }
  }
  return buf;
}

struct lookahead_entry *av2_lookahead_peek(struct lookahead_ctx *ctx, int index,
                                           COMPRESSOR_STAGE stage) {
  struct lookahead_entry *buf = NULL;
  struct read_ctx *read_ctx = NULL;
  if (ctx == NULL) {
    return buf;
  }

  read_ctx = &ctx->read_ctxs[stage];
  assert(read_ctx->valid == 1);
  if (index >= 0) {
    // Forward peek
    if (index < read_ctx->sz + ctx->extra_sz) {
      index += read_ctx->read_idx;
      if (index >= ctx->max_sz) index -= ctx->max_sz;
      buf = ctx->buf + index;
    }
  } else if (index < 0) {
    // Backward peek
    if (-index <= MAX_PRE_FRAMES + ctx->extra_sz) {
      index += (int)(read_ctx->read_idx);
      if (index < 0) index += (int)(ctx->max_sz);
      buf = ctx->buf + index;
    }
  }

  return buf;
}

int av2_lookahead_peek_range(struct lookahead_ctx *ctx, int index, int max_count,
                             COMPRESSOR_STAGE stage,
                             struct lookahead_entry *spans[2], int counts[2]) {
  if (spans) spans[0] = spans[1] = NULL;
  if (counts) counts[0] = counts[1] = 0;
  if (ctx == NULL || max_count <= 0) return 0;

  const struct read_ctx *read_ctx = &ctx->read_ctxs[stage];
  assert(read_ctx->valid == 1);
  const int forward_limit = read_ctx->sz + ctx->extra_sz;
  int available;
  if (index >= 0) {
    available = index < forward_limit ? forward_limit - index : 0;
  } else {
    const int history_limit = MAX_PRE_FRAMES + ctx->extra_sz;
    if (index < -history_limit) return 0;
    available = -index + forward_limit;
  }
  if (available > max_count) available = max_count;
  if (available > ctx->max_sz) available = ctx->max_sz;
  if (available <= 0) return 0;

  int start = (read_ctx->read_idx + index) % ctx->max_sz;
  if (start < 0) start += ctx->max_sz;
  int first = ctx->max_sz - start;
  if (first > available) first = available;
  if (spans) spans[0] = ctx->buf + start;
  if (counts) counts[0] = first;
  const int second = available - first;
  if (second > 0) {
    if (spans) spans[1] = ctx->buf;
    if (counts) counts[1] = second;
  }
  return available;
}

int av2_lookahead_depth(struct lookahead_ctx *ctx, COMPRESSOR_STAGE stage) {
  struct read_ctx *read_ctx = NULL;
  assert(ctx != NULL);

  read_ctx = &ctx->read_ctxs[stage];
  assert(read_ctx->valid == 1);
  return read_ctx->sz;
}

int av2_lookahead_pop_sz(struct lookahead_ctx *ctx, COMPRESSOR_STAGE stage) {
  struct read_ctx *read_ctx = NULL;
  assert(ctx != NULL);

  read_ctx = &ctx->read_ctxs[stage];
  assert(read_ctx->valid == 1);
  return read_ctx->pop_sz;
}
