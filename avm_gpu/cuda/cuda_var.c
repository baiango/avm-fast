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

#include "avm_gpu/cuda/cuda_var.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef AVM_GPU_CUDA_VARIANCE_PTX_PATH
#error "AVM_GPU_CUDA_VARIANCE_PTX_PATH must be set by the build"
#endif

typedef struct avm_gpu_cuda_var_params {
  int bw;
  int bh;
  int src_stride;
  int ref_stride;
  int count;
} avm_gpu_cuda_var_params;

typedef struct avm_gpu_cuda_var_out {
  uint64_t sse;
  int64_t sum;
} avm_gpu_cuda_var_out;

/* ROUND_POWER_OF_TWO and its signed form, from avm_ports/mem.h. */
static uint64_t round_pow2_64(uint64_t v, int n) {
  return (v + ((uint64_t)1 << (n - 1))) >> n;
}
static int64_t round_pow2_signed(int64_t v, int n) {
  return (v + ((int64_t)1 << (n - 1))) >> n;
}

int avm_gpu_cuda_var_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_var **var,
                            char err[AVM_GPU_CUDA_ERR_LEN]) {
  *var = NULL;
  avm_gpu_cuda_var *v = calloc(1, sizeof(*v));
  if (!v) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_VARIANCE_PTX_PATH,
                               "avm_gpu_cuda_variance", &v->kernel, err) != 0) {
    free(v);
    return -1;
  }
  *var = v;
  return 0;
}

void avm_gpu_cuda_var_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_var *var) {
  (void)ctx;
  if (!var) return;
  avm_gpu_cuda_kernel_free(&var->kernel);
  avm_gpu_cuda_buf_free(&var->src);
  avm_gpu_cuda_buf_free(&var->ref);
  avm_gpu_cuda_buf_free(&var->pos);
  avm_gpu_cuda_buf_free(&var->out);
  free(var);
}

int avm_gpu_cuda_var_set_planes(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_var *var,
                                const uint16_t *src, int src_stride,
                                int src_rows, const uint16_t *ref,
                                int ref_stride, int ref_rows,
                                char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!src || !ref || src_stride <= 0 || ref_stride <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "bad planes");
    return -1;
  }
  if (avm_gpu_cuda_upload(ctx, src,
                          (size_t)src_stride * src_rows * sizeof(uint16_t),
                          &var->src, err) != 0)
    return -1;
  if (avm_gpu_cuda_upload(ctx, ref,
                          (size_t)ref_stride * ref_rows * sizeof(uint16_t),
                          &var->ref, err) != 0)
    return -1;
  var->src_stride = src_stride;
  var->ref_stride = ref_stride;
  return 0;
}

static int var_dispatch(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_var *var,
                        const avm_gpu_cuda_var_pos *blocks, int n, int bw,
                        int bh, int *src_stride, int *ref_stride,
                        avm_gpu_cuda_buf *out,
                        char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!blocks || n <= 0 || bw <= 0 || bh <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "bad batch");
    return -1;
  }
  if (!var->src.ptr || !var->ref.ptr) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "planes not set");
    return -1;
  }
  int *pos = malloc((size_t)n * 2 * sizeof(int));
  if (!pos) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  for (int i = 0; i < n; i++) {
    pos[2 * i] = (int)blocks[i].src_off;
    pos[2 * i + 1] = (int)blocks[i].ref_off;
  }
  const size_t pos_bytes = (size_t)n * 2 * sizeof(int);
  if (pos_bytes > var->pos_cap) {
    if (avm_gpu_cuda_buf_reserve(ctx, &var->pos, pos_bytes, err) != 0) {
      free(pos);
      return -1;
    }
    var->pos_cap = pos_bytes;
  }
  if (avm_gpu_cuda_upload(ctx, pos, pos_bytes, &var->pos, err) != 0) {
    free(pos);
    return -1;
  }
  free(pos);

  const size_t out_bytes = (size_t)n * sizeof(avm_gpu_cuda_var_out);
  if (out_bytes > var->out_cap) {
    if (avm_gpu_cuda_buf_reserve(ctx, &var->out, out_bytes, err) != 0)
      return -1;
    var->out_cap = out_bytes;
  }

  const avm_gpu_cuda_var_params p = { bw, bh, var->src_stride, var->ref_stride,
                                      n };
  CUdeviceptr src = var->src.ptr, ref = var->ref.ptr, posd = var->pos.ptr,
              outd = var->out.ptr;
  void *args[] = { &src, &ref, &posd, &outd, (void *)&p };
  const unsigned block = 128;
  const unsigned grid = (unsigned)((n + (int)block - 1) / (int)block);
  if (avm_gpu_cuda_launch(ctx, &var->kernel, grid, block, args, 0, err) != 0)
    return -1;
  *src_stride = var->src_stride;
  *ref_stride = var->ref_stride;
  *out = var->out;
  return 0;
}

int avm_gpu_cuda_var_run_raw(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_var *var,
                             const avm_gpu_cuda_var_pos *blocks, int n, int bw,
                             int bh, uint64_t *sse_out, int64_t *sum_out,
                             char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (n <= 0) return 0;
  int ss = 0, rs = 0;
  avm_gpu_cuda_buf out = { 0, 0 };
  if (var_dispatch(ctx, var, blocks, n, bw, bh, &ss, &rs, &out, err) != 0)
    return -1;
  avm_gpu_cuda_var_out *res =
      malloc((size_t)n * sizeof(avm_gpu_cuda_var_out));
  if (!res) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_download(ctx, &out, res,
                            (size_t)n * sizeof(*res), err) != 0) {
    free(res);
    return -1;
  }
  for (int i = 0; i < n; i++) {
    if (sse_out) sse_out[i] = res[i].sse;
    if (sum_out) sum_out[i] = res[i].sum;
  }
  free(res);
  return 0;
}

int avm_gpu_cuda_var_run(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_var *var,
                         const avm_gpu_cuda_var_pos *blocks, int n, int bw,
                         int bh, int bitdepth, uint32_t *variance_out,
                         uint32_t *sse_out, char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (n <= 0) return 0;
  int ss = 0, rs = 0;
  avm_gpu_cuda_buf out = { 0, 0 };
  if (var_dispatch(ctx, var, blocks, n, bw, bh, &ss, &rs, &out, err) != 0)
    return -1;
  avm_gpu_cuda_var_out *res =
      malloc((size_t)n * sizeof(avm_gpu_cuda_var_out));
  if (!res) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_download(ctx, &out, res,
                            (size_t)n * sizeof(*res), err) != 0) {
    free(res);
    return -1;
  }
  /* avm_highbd_{8,10,12}_varianceWxH_c: SSE is scaled by 4 or 8 bits, the sum
   * by half of that, and the variance is sse - sum * sum / (w * h). */
  const int sse_shift = bitdepth == 8 ? 0 : (bitdepth == 10 ? 4 : 8);
  const int sum_shift = sse_shift / 2;
  for (int i = 0; i < n; i++) {
    const uint64_t sse_raw = res[i].sse;
    const int64_t sum_raw = res[i].sum;
    const uint64_t sse =
        sse_shift ? round_pow2_64(sse_raw, sse_shift) : sse_raw;
    const int64_t sum =
        sum_shift ? round_pow2_signed(sum_raw, sum_shift) : sum_raw;
    const uint32_t sse32 = (uint32_t)sse;
    if (sse_out) sse_out[i] = sse32;
    variance_out[i] = sse32 - (uint32_t)(((int64_t)sum * sum) / (bw * bh));
  }
  free(res);
  return 0;
}
