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

#include "avm_gpu/cuda/cuda_ctx.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct avm_gpu_cuda_ctx {
  CUdevice device;
  CUcontext context;
  char name[128];
};

#define CUDA_ERR(ctx, err, what, code)                                        \
  do {                                                                       \
    const char *_s = NULL;                                                   \
    cuGetErrorString((code), &_s);                                           \
    const char *_n = NULL;                                                   \
    cuGetErrorName((code), &_n);                                             \
    snprintf((err), AVM_GPU_CUDA_ERR_LEN, "%s: %s (%s)", (what),             \
             _s ? _s : "unknown", _n ? _n : "?");                            \
  } while (0)

int avm_gpu_cuda_ctx_create(avm_gpu_cuda_ctx **out,
                            char err[AVM_GPU_CUDA_ERR_LEN]) {
  *out = NULL;
  CUresult r = cuInit(0);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(NULL, err, "cuInit", r);
    return -1;
  }
  int count = 0;
  r = cuDeviceGetCount(&count);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(NULL, err, "cuDeviceGetCount", r);
    return -1;
  }
  if (count <= 0) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "no CUDA device");
    return -1;
  }
  avm_gpu_cuda_ctx *ctx = calloc(1, sizeof(*ctx));
  if (!ctx) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  r = cuDeviceGet(&ctx->device, 0);
  if (r == CUDA_SUCCESS) r = cuDeviceGetName(ctx->name, sizeof(ctx->name),
                                             ctx->device);
  /* The primary context keeps our allocations visible to anything else that
   * uses the device in this process. */
  if (r == CUDA_SUCCESS) {
    r = cuDevicePrimaryCtxRetain(&ctx->context, ctx->device);
  }
  if (r == CUDA_SUCCESS) r = cuCtxSetCurrent(ctx->context);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "CUDA device", r);
    free(ctx);
    return -1;
  }
  *out = ctx;
  return 0;
}

void avm_gpu_cuda_ctx_destroy(avm_gpu_cuda_ctx *ctx) {
  if (!ctx) return;
  if (ctx->context) cuDevicePrimaryCtxRelease(ctx->device);
  free(ctx);
}

const char *avm_gpu_cuda_device_name(const avm_gpu_cuda_ctx *ctx) {
  return ctx ? ctx->name : "(no device)";
}

int avm_gpu_cuda_kernel_load(avm_gpu_cuda_ctx *ctx, const char *ptx_path,
                             const char *kernel_name, avm_gpu_cuda_kernel *k,
                             char err[AVM_GPU_CUDA_ERR_LEN]) {
  (void)ctx;
  memset(k, 0, sizeof(*k));
  if (!ptx_path || !kernel_name) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "no PTX path or kernel name");
    return -1;
  }
  CUresult r = cuModuleLoad(&k->module, ptx_path);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuModuleLoad", r);
    snprintf(err + strlen(err), AVM_GPU_CUDA_ERR_LEN - strlen(err), " (%s)",
             ptx_path);
    return -1;
  }
  r = cuModuleGetFunction(&k->fn, k->module, kernel_name);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuModuleGetFunction", r);
    snprintf(err + strlen(err), AVM_GPU_CUDA_ERR_LEN - strlen(err), " (%s)",
             kernel_name);
    cuModuleUnload(k->module);
    memset(k, 0, sizeof(*k));
    return -1;
  }
  return 0;
}

void avm_gpu_cuda_kernel_free(avm_gpu_cuda_kernel *k) {
  if (!k) return;
  if (k->module) cuModuleUnload(k->module);
  memset(k, 0, sizeof(*k));
}

int avm_gpu_cuda_buf_reserve(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_buf *buf,
                             size_t bytes, char err[AVM_GPU_CUDA_ERR_LEN]) {
  (void)ctx;
  if (bytes <= buf->bytes) return 0;
  if (buf->ptr) cuMemFree(buf->ptr);
  buf->ptr = 0;
  buf->bytes = 0;
  CUresult r = cuMemAlloc(&buf->ptr, bytes);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuMemAlloc", r);
    return -1;
  }
  buf->bytes = bytes;
  return 0;
}

void avm_gpu_cuda_buf_free(avm_gpu_cuda_buf *buf) {
  if (!buf) return;
  if (buf->ptr) cuMemFree(buf->ptr);
  buf->ptr = 0;
  buf->bytes = 0;
}

int avm_gpu_cuda_upload(avm_gpu_cuda_ctx *ctx, const void *src, size_t bytes,
                        avm_gpu_cuda_buf *buf,
                        char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (avm_gpu_cuda_buf_reserve(ctx, buf, bytes, err) != 0) return -1;
  CUresult r = cuMemcpyHtoD(buf->ptr, src, bytes);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuMemcpyHtoD", r);
    return -1;
  }
  return 0;
}

int avm_gpu_cuda_download(avm_gpu_cuda_ctx *ctx, const avm_gpu_cuda_buf *buf,
                          void *dst, size_t bytes,
                          char err[AVM_GPU_CUDA_ERR_LEN]) {
  (void)ctx;
  CUresult r = cuMemcpyDtoH(dst, buf->ptr, bytes);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuMemcpyDtoH", r);
    return -1;
  }
  return 0;
}

int avm_gpu_cuda_launch(avm_gpu_cuda_ctx *ctx, const avm_gpu_cuda_kernel *k,
                        unsigned grid_x, unsigned block_x, void **args,
                        size_t shared_bytes, char err[AVM_GPU_CUDA_ERR_LEN]) {
  (void)ctx;
  if (cuCtxSetCurrent(ctx->context) != CUDA_SUCCESS) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "no CUDA context current");
    return -1;
  }
  CUresult r = cuLaunchKernel(k->fn, grid_x, 1, 1, block_x, 1, 1,
                              (unsigned)shared_bytes, NULL, args, NULL);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuLaunchKernel", r);
    return -1;
  }
  r = cuCtxSynchronize();
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuCtxSynchronize", r);
    return -1;
  }
  return 0;
}

int avm_gpu_cuda_launch_2d(avm_gpu_cuda_ctx *ctx, const avm_gpu_cuda_kernel *k,
                           unsigned grid_x, unsigned grid_y, unsigned block_x,
                           unsigned block_y, void **args, size_t shared_bytes,
                           char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (cuCtxSetCurrent(ctx->context) != CUDA_SUCCESS) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "no CUDA context current");
    return -1;
  }
  CUresult r = cuLaunchKernel(k->fn, grid_x, grid_y, 1, block_x, block_y, 1,
                              (unsigned)shared_bytes, NULL, args, NULL);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuLaunchKernel", r);
    return -1;
  }
  r = cuCtxSynchronize();
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuCtxSynchronize", r);
    return -1;
  }
  return 0;
}
