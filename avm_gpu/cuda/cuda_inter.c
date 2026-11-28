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

#include "avm_gpu/cuda/cuda_inter.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef AVM_GPU_CUDA_INTER_PTX_PATH
#error "AVM_GPU_CUDA_INTER_PTX_PATH must be set by the build"
#endif
#ifndef AVM_GPU_CUDA_BLEND_PTX_PATH
#error "AVM_GPU_CUDA_BLEND_PTX_PATH must be set by the build"
#endif

#define INTER_FILTER_ENTRIES 128 /* 16 phases x 8 taps */

typedef struct avm_gpu_cuda_inter_params {
  int src_stride, dst_stride, sx, sy, w, h, bd;
  int x0, y0, x_step, y_step;
  int sr, round0, round1, fvo, sb;
  int compound, do_average, conv_stride, uneven;
  int fwd, bck;
} avm_gpu_cuda_inter_params;

typedef struct avm_gpu_cuda_blend_params {
  int s0_stride, s1_stride, dst_stride, mask_stride;
  int w, h, subw, subh, bd, mode;
  int round_offset, round_bits;
} avm_gpu_cuda_blend_params;

typedef struct avm_gpu_cuda_cwp_params {
  int pred_stride, ref_stride, out_stride, w, h, fwd_offset, bck_offset;
} avm_gpu_cuda_cwp_params;

int avm_gpu_cuda_inter_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter **out,
                              char err[AVM_GPU_CUDA_ERR_LEN]) {
  *out = NULL;
  avm_gpu_cuda_inter *in = calloc(1, sizeof(*in));
  if (!in) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_INTER_PTX_PATH,
                               "avm_gpu_cuda_inter", &in->kernel, err) != 0 ||
      avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_BLEND_PTX_PATH,
                               "avm_gpu_cuda_blend", &in->blend_kernel,
                               err) != 0 ||
      avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_BLEND_PTX_PATH,
                               "avm_gpu_cuda_cwp", &in->cwp_kernel, err) != 0) {
    avm_gpu_cuda_kernel_free(&in->kernel);
    avm_gpu_cuda_kernel_free(&in->blend_kernel);
    free(in);
    return -1;
  }
  *out = in;
  return 0;
}

void avm_gpu_cuda_inter_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in) {
  (void)ctx;
  if (!in) return;
  avm_gpu_cuda_kernel_free(&in->kernel);
  avm_gpu_cuda_kernel_free(&in->blend_kernel);
  avm_gpu_cuda_kernel_free(&in->cwp_kernel);
  avm_gpu_cuda_buf_free(&in->src);
  avm_gpu_cuda_buf_free(&in->filt);
  avm_gpu_cuda_buf_free(&in->dst);
  avm_gpu_cuda_buf_free(&in->conv);
  avm_gpu_cuda_buf_free(&in->s0);
  avm_gpu_cuda_buf_free(&in->s1);
  avm_gpu_cuda_buf_free(&in->mask);
  free(in);
}

/* fx and fy are the 16-phase 8-tap tables (128 entries each); the kernel reads
 * the vertical filter at fvo, as the Vulkan backend lays them out. */
static int convolve_impl(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in,
                         const uint16_t *src, int src_stride, int src_rows,
                         int sx, int sy, const int16_t *fx, const int16_t *fy,
                         int x0, int x_step, int y0, int y_step, int w, int h,
                         int bd, int dst_stride, int sr, int round0,
                         int round1, int subpel_bits, int full,
                         uint16_t *conv, int conv_stride, int do_average,
                         int uneven, int fwd, int bck, uint16_t *dst,
                         char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!src || !fx || !dst || w <= 0 || h <= 0 || src_stride <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "invalid arguments");
    return -1;
  }
  if (x_step < 1 || y_step < 1) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "bad step x %d y %d (x0 %d y0 %d)", x_step,
             y_step, x0, y0);
    return -1;
  }
  const int last_bx = ((w - 1) * x_step + x0) >> subpel_bits;
  const int last_by = ((h - 1) * y_step + y0) >> subpel_bits;
  if (sx + last_bx + 4 > src_stride || sy + last_by + 4 > src_rows) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN,
             "reference window too small (%d/%d %dx%d stride %d rows %d)", sx,
             sy, w, h, src_stride, src_rows);
    return -1;
  }

  const size_t src_bytes = (size_t)src_stride * (size_t)src_rows * sizeof(uint16_t);
  if (avm_gpu_cuda_upload(ctx, src, src_bytes, &in->src, err) != 0) return -1;

  int16_t filt[2 * INTER_FILTER_ENTRIES];
  memset(filt, 0, sizeof(filt));
  memcpy(filt, fx, INTER_FILTER_ENTRIES * sizeof(int16_t));
  const int fvo = fy != NULL ? INTER_FILTER_ENTRIES : 0;
  if (fy) memcpy(filt + INTER_FILTER_ENTRIES, fy,
                 INTER_FILTER_ENTRIES * sizeof(int16_t));
  if (avm_gpu_cuda_upload(ctx, filt, sizeof(filt), &in->filt, err) != 0)
    return -1;

  const size_t dst_bytes = (size_t)dst_stride * (size_t)h * sizeof(uint16_t);
  if (avm_gpu_cuda_upload(ctx, dst, dst_bytes, &in->dst, err) != 0) return -1;
  const size_t conv_bytes = (size_t)conv_stride * (size_t)h * sizeof(uint16_t);
  if (conv && avm_gpu_cuda_upload(ctx, conv, conv_bytes, &in->conv, err) != 0)
    return -1;

  const avm_gpu_cuda_inter_params p = {
    src_stride,  dst_stride,   sx,
    sy,          w,            h,
    bd,          x0,           y0,
    x_step,      y_step,       sr,
    round0,      round1,       fvo,
    subpel_bits, conv ? 1 : 0, do_average,
    conv_stride, uneven,       fwd,
    bck
  };
  CUdeviceptr src_d = in->src.ptr, filt_d = in->filt.ptr, dst_d = in->dst.ptr,
              conv_d = in->conv.ptr;
  void *args[] = { &src_d, &filt_d, &dst_d, &conv_d, (void *)&p };
  const unsigned bx = 8, by = 8;
  const unsigned gx = (unsigned)((w + (int)bx - 1) / (int)bx);
  const unsigned gy = (unsigned)((h + (int)by - 1) / (int)by);
  if (avm_gpu_cuda_launch_2d(ctx, &in->kernel, gx, gy, bx, by, args, 0, err) !=
      0)
    return -1;
  /* The first compound pass writes only the high-precision buffer and leaves
   * the prediction untouched, so it must not be copied back (the Vulkan host
   * skips the pull for exactly this case; writing it back hands the caller
   * uninitialised memory). */
  const int compound_pass1 = conv != NULL && do_average == 0;
  const int write_dst = !compound_pass1;
  if (write_dst &&
      avm_gpu_cuda_download(ctx, &in->dst, dst, dst_bytes, err) != 0)
    return -1;
  if (conv) {
    if (avm_gpu_cuda_download(ctx, &in->conv, conv, conv_bytes, err) != 0)
      return -1;
  }
  (void)full;
  return 0;
}

int avm_gpu_cuda_inter_convolve(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in,
                                const uint16_t *src, int src_stride,
                                int src_rows, int sx, int sy,
                                const int16_t *filter, int x0_q4, int y0_q4,
                                int w, int h, int bd, uint16_t *dst,
                                int dst_stride, char err[AVM_GPU_CUDA_ERR_LEN]) {
  return convolve_impl(ctx, in, src, src_stride, src_rows, sx, sy, filter,
                       filter, x0_q4, 16, y0_q4, 16, w, h, bd, dst_stride, 0, 0,
                       0, 4, 1, NULL, 0, 0, 0, 0, 0, dst, err);
}

int avm_gpu_cuda_inter_convolve_scaled(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in, const uint16_t *src,
    int src_stride, int src_rows, int sx, int sy, const int16_t *filter,
    int x0_q4, int y0_q4, int x_step_q4, int y_step_q4, int w, int h, int bd,
    uint16_t *dst, int dst_stride, char err[AVM_GPU_CUDA_ERR_LEN]) {
  /* This entry takes steps in 1/16 pel units (q4), so the subpel base stays 4;
   * the 1/1024 (1/64 pel) form is convolve_scaled_sr. */
  return convolve_impl(ctx, in, src, src_stride, src_rows, sx, sy, filter,
                       filter, x0_q4, x_step_q4, y0_q4, y_step_q4, w, h, bd,
                       dst_stride, 0, 0, 0, 4, 1, NULL, 0, 0, 0, 0, 0, dst,
                       err);
}

int avm_gpu_cuda_inter_convolve_sr(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in, const uint16_t *src,
    int src_stride, int src_rows, int sx, int sy, const int16_t *filter_x,
    const int16_t *filter_y, int subpel_x_qn, int subpel_y_qn, int w, int h,
    int bd, int round0, int round1, uint16_t *dst, int dst_stride,
    char err[AVM_GPU_CUDA_ERR_LEN]) {
  return convolve_impl(ctx, in, src, src_stride, src_rows, sx, sy, filter_x,
                       filter_y, subpel_x_qn, 16, subpel_y_qn, 16, w, h, bd,
                       dst_stride, 1, round0, round1, 4, 1, NULL, 0, 0, 0, 0,
                       0, dst, err);
}

int avm_gpu_cuda_inter_convolve_scaled_sr(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in, const uint16_t *src,
    int src_stride, int src_rows, int sx, int sy, const int16_t *filter_x,
    const int16_t *filter_y, int subpel_x_qn, int x_step_qn, int subpel_y_qn,
    int y_step_qn, int w, int h, int bd, int round0, int round1, uint16_t *dst,
    int dst_stride, char err[AVM_GPU_CUDA_ERR_LEN]) {
  return convolve_impl(ctx, in, src, src_stride, src_rows, sx, sy, filter_x,
                       filter_y, subpel_x_qn, x_step_qn, subpel_y_qn,
                       y_step_qn, w, h, bd, dst_stride, 1, round0, round1, 10,
                       1, NULL, 0, 0, 0, 0, 0, dst, err);
}

int avm_gpu_cuda_inter_cwp_convolve(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in, const uint16_t *src,
    int src_stride, int src_rows, int sx, int sy, const int16_t *filter_x,
    const int16_t *filter_y, int subpel_x_qn, int subpel_y_qn, int w, int h,
    int bd, int round0, int round1, uint16_t *conv, int conv_stride,
    int conv_index, int do_average, int uneven, int fwd, int bck, int scaled,
    int x_step_qn, int y_step_qn, uint16_t *dst, int dst_stride,
    char err[AVM_GPU_CUDA_ERR_LEN]) {
  const int sb = scaled ? 10 : 4;
  return convolve_impl(ctx, in, src, src_stride, src_rows, sx, sy, filter_x,
                       filter_y, subpel_x_qn, scaled ? x_step_qn : 16,
                       subpel_y_qn, scaled ? y_step_qn : 16, w, h, bd,
                       dst_stride, 1, round0, round1, sb, 0, conv, conv_stride,
                       do_average, uneven, fwd, bck, dst, err);
}

int avm_gpu_cuda_inter_convolve_scaled_compound(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in, const uint16_t *src,
    int src_stride, int src_rows, int sx, int sy, const int16_t *filter_x,
    const int16_t *filter_y, int subpel_x_qn, int x_step_qn, int subpel_y_qn,
    int y_step_qn, int w, int h, int bd, int round0, int round1,
    uint16_t *conv, int conv_stride, int do_average, int uneven, int fwd,
    int bck, uint16_t *dst, int dst_stride, char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!conv) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "compound needs a conv buffer");
    return -1;
  }
  return convolve_impl(ctx, in, src, src_stride, src_rows, sx, sy, filter_x,
                       filter_y, subpel_x_qn, x_step_qn, subpel_y_qn,
                       y_step_qn, w, h, bd, dst_stride, 1, round0, round1, 10,
                       0, conv, conv_stride, do_average, uneven, fwd, bck, dst,
                       err);
}

static int blend_impl(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in,
                      const uint16_t *src0, int s0_stride, const uint16_t *src1,
                      int s1_stride, const uint8_t *mask, int mask_stride,
                      int w, int h, int subw, int subh, int bd, int mode,
                      int round_offset, int round_bits, uint16_t *dst,
                      int dst_stride, char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!src0 || !src1 || !mask || !dst || w <= 0 || h <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "invalid arguments");
    return -1;
  }
  const size_t s0_bytes = (size_t)s0_stride * (size_t)h * sizeof(uint16_t);
  const size_t s1_bytes = (size_t)s1_stride * (size_t)h * sizeof(uint16_t);
  const int mh = subh ? 2 * h : h;
  const int mw = subw ? 2 * w : w;
  const size_t mask_bytes = (size_t)mask_stride * (size_t)mh;
  uint16_t *mask16 = malloc(mask_bytes * sizeof(uint16_t));
  if (!mask16) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  for (size_t i = 0; i < mask_bytes; i++) mask16[i] = mask[i];
  const int rc0 = avm_gpu_cuda_upload(ctx, src0, s0_bytes, &in->s0, err);
  const int rc1 = avm_gpu_cuda_upload(ctx, src1, s1_bytes, &in->s1, err);
  const int rc2 = avm_gpu_cuda_upload(ctx, mask16, mask_bytes * sizeof(uint16_t),
                                      &in->mask, err);
  free(mask16);
  if (rc0 != 0 || rc1 != 0 || rc2 != 0) return -1;
  const size_t dst_bytes = (size_t)dst_stride * (size_t)h * sizeof(uint16_t);
  if (avm_gpu_cuda_upload(ctx, dst, dst_bytes, &in->dst, err) != 0) return -1;

  const avm_gpu_cuda_blend_params p = {
    s0_stride, s1_stride, dst_stride, mask_stride, w,
    h,         subw,      subh,       bd,          mode,
    round_offset, round_bits
  };
  CUdeviceptr s0 = in->s0.ptr, s1 = in->s1.ptr, mk = in->mask.ptr,
              d = in->dst.ptr;
  void *args[] = { &s0, &s1, &mk, &d, (void *)&p };
  const unsigned bx = 8, by = 8;
  const unsigned gx = (unsigned)((w + (int)bx - 1) / (int)bx);
  const unsigned gy = (unsigned)((h + (int)by - 1) / (int)by);
  if (avm_gpu_cuda_launch_2d(ctx, &in->blend_kernel, gx, gy, bx, by, args, 0,
                             err) != 0)
    return -1;
  if (avm_gpu_cuda_download(ctx, &in->dst, dst, dst_bytes, err) != 0) return -1;
  return 0;
}

int avm_gpu_cuda_inter_blend_a64(avm_gpu_cuda_ctx *ctx,
                                 avm_gpu_cuda_inter *in, const uint16_t *src0,
                                 int s0_stride, const uint16_t *src1,
                                 int s1_stride, const uint8_t *mask,
                                 int mask_stride, int w, int h, int subw,
                                 int subh, int bd, uint16_t *dst,
                                 int dst_stride,
                                 char err[AVM_GPU_CUDA_ERR_LEN]) {
  return blend_impl(ctx, in, src0, s0_stride, src1, s1_stride, mask,
                    mask_stride, w, h, subw, subh, bd, 0, 0, 0, dst, dst_stride,
                    err);
}

int avm_gpu_cuda_inter_blend_a64_d16(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in, const uint16_t *src0,
    int s0_stride, const uint16_t *src1, int s1_stride, const uint8_t *mask,
    int mask_stride, int w, int h, int subw, int subh, int bd,
    int round_offset, int round_bits, uint16_t *dst, int dst_stride,
    char err[AVM_GPU_CUDA_ERR_LEN]) {
  return blend_impl(ctx, in, src0, s0_stride, src1, s1_stride, mask,
                    mask_stride, w, h, subw, subh, bd, 1, round_offset,
                    round_bits, dst, dst_stride, err);
}

int avm_gpu_cuda_inter_cwp(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_inter *in,
                           const uint16_t *pred, int pred_stride,
                           const uint16_t *ref, int ref_stride, int w, int h,
                           int fwd_offset, int bck_offset, uint16_t *dst,
                           int dst_stride, char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!pred || !ref || !dst || w <= 0 || h <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "invalid arguments");
    return -1;
  }
  const size_t pred_bytes = (size_t)pred_stride * (size_t)h * sizeof(uint16_t);
  const size_t ref_bytes = (size_t)ref_stride * (size_t)h * sizeof(uint16_t);
  if (avm_gpu_cuda_upload(ctx, pred, pred_bytes, &in->s0, err) != 0) return -1;
  if (avm_gpu_cuda_upload(ctx, ref, ref_bytes, &in->s1, err) != 0) return -1;
  const size_t dst_bytes = (size_t)dst_stride * (size_t)h * sizeof(uint16_t);
  if (avm_gpu_cuda_upload(ctx, dst, dst_bytes, &in->dst, err) != 0) return -1;

  const avm_gpu_cuda_cwp_params p = { pred_stride, ref_stride, dst_stride,
                                      w,           h,          fwd_offset,
                                      bck_offset };
  CUdeviceptr pr = in->s0.ptr, rf = in->s1.ptr, d = in->dst.ptr;
  void *args[] = { &pr, &rf, &d, (void *)&p };
  const unsigned bx = 8, by = 8;
  const unsigned gx = (unsigned)((w + (int)bx - 1) / (int)bx);
  const unsigned gy = (unsigned)((h + (int)by - 1) / (int)by);
  if (avm_gpu_cuda_launch_2d(ctx, &in->cwp_kernel, gx, gy, bx, by, args, 0,
                             err) != 0)
    return -1;
  if (avm_gpu_cuda_download(ctx, &in->dst, dst, dst_bytes, err) != 0) return -1;
  return 0;
}
