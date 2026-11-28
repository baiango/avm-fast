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
#include <sys/time.h>
#include <stdlib.h>
#include <string.h>

struct avm_gpu_cuda_ctx {
  CUdevice device;
  CUcontext context;
  char name[128];
  /* M1 accounting: where the host time goes, printed by
   * AV2_GPU_CUDA_TIMING=1 (microseconds). */
  double t_h2d, t_launch, t_d2h;
  unsigned long n_h2d, n_launch, n_d2h;
};

static double t_h2d_global, t_launch_global, t_d2h_global;
static unsigned long n_h2d_global, n_launch_global, n_d2h_global;

static double now_us(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return (double)tv.tv_sec * 1e6 + (double)tv.tv_usec;
}

static void print_timing(void) {
  if (!getenv("AV2_GPU_CUDA_TIMING")) return;
  fprintf(stderr,
          "avm_gpu: cuda timing: h2d %.0f ms in %lu, launch+sync %.0f ms in %lu,"
          " d2h %.0f ms in %lu\n",
          (double)t_h2d_global / 1000.0, n_h2d_global,
          (double)t_launch_global / 1000.0, n_launch_global,
          (double)t_d2h_global / 1000.0, n_d2h_global);
}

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
  atexit(print_timing);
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

struct avm_gpu_cuda_stage {
  struct avm_gpu_cuda_stage *next;
  void *ptr;
  size_t bytes;
};
static struct avm_gpu_cuda_stage *g_stage;

/* One pinned buffer, shared by the modules: reallocated only when a call needs
 * more than the last one did. */
void *avm_gpu_cuda_stage(avm_gpu_cuda_ctx *ctx, size_t bytes,
                         char err[AVM_GPU_CUDA_ERR_LEN]) {
  (void)ctx;
  if (g_stage && g_stage->bytes >= bytes) return g_stage->ptr;
  if (g_stage) {
    cuMemFreeHost(g_stage->ptr);
    g_stage->ptr = NULL;
    g_stage->bytes = 0;
  } else {
    g_stage = calloc(1, sizeof(*g_stage));
    if (!g_stage) {
      snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
      return NULL;
    }
  }
  CUresult r = cuMemAllocHost(&g_stage->ptr, bytes);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuMemAllocHost", r);
    return NULL;
  }
  g_stage->bytes = bytes;
  return g_stage->ptr;
}

int avm_gpu_cuda_mapped_create(avm_gpu_cuda_ctx *ctx, size_t bytes,
                               avm_gpu_cuda_mapped *out,
                               char err[AVM_GPU_CUDA_ERR_LEN]) {
  memset(out, 0, sizeof(*out));
  CUresult r = cuMemHostAlloc(&out->host, bytes,
                              CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuMemHostAlloc(devicemap)", r);
    return -1;
  }
  r = cuMemHostGetDevicePointer(&out->dev, out->host, 0);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuMemHostGetDevicePointer", r);
    cuMemFreeHost(out->host);
    memset(out, 0, sizeof(*out));
    return -1;
  }
  out->bytes = bytes;
  return 0;
}

void avm_gpu_cuda_mapped_free(avm_gpu_cuda_mapped *m) {
  if (!m || !m->host) return;
  cuMemFreeHost(m->host);
  memset(m, 0, sizeof(*m));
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
  const double t0 = now_us();
  CUresult r = cuMemcpyHtoD(buf->ptr, src, bytes);
  t_h2d_global += now_us() - t0;
  n_h2d_global++;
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
  const double t0 = now_us();
  CUresult r = cuMemcpyDtoH(dst, buf->ptr, bytes);
  t_d2h_global += now_us() - t0;
  n_d2h_global++;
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
  const double t0 = now_us();
  CUresult r = cuLaunchKernel(k->fn, grid_x, 1, 1, block_x, 1, 1,
                              (unsigned)shared_bytes, NULL, args, NULL);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuLaunchKernel", r);
    return -1;
  }
  t_launch_global += now_us() - t0;
  n_launch_global++;
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuLaunchKernel", r);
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
  const double t0 = now_us();
  CUresult r = cuLaunchKernel(k->fn, grid_x, grid_y, 1, block_x, block_y, 1,
                              (unsigned)shared_bytes, NULL, args, NULL);
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuLaunchKernel", r);
    return -1;
  }
  t_launch_global += now_us() - t0;
  n_launch_global++;
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuLaunchKernel", r);
    return -1;
  }
  return 0;
}

/* Kernels run on the legacy default stream, so every copy, allocation and
 * launch is ordered against the ones before it; the host only has to wait where
 * it reads a result, and a blocking cuMemcpyDtoH does exactly that. This is the
 * explicit wait for callers that produce no download. */
int avm_gpu_cuda_sync(avm_gpu_cuda_ctx *ctx, char err[AVM_GPU_CUDA_ERR_LEN]) {
  (void)ctx;
  CUresult r = cuCtxSynchronize();
  if (r != CUDA_SUCCESS) {
    CUDA_ERR(ctx, err, "cuCtxSynchronize", r);
    return -1;
  }
  return 0;
}

double avm_gpu_cuda_roundtrip_us(avm_gpu_cuda_ctx *ctx,
                                 char err[AVM_GPU_CUDA_ERR_LEN]) {
  (void)err;
  CUdeviceptr buf = 0;
  if (cuMemAlloc(&buf, 16) != CUDA_SUCCESS) return 0;
  double best = 1e9;
  /* Warm: the first passes pay page faults and driver setup. */
  for (int rep = 0; rep < 16; rep++) {
    const int n = 16;
    const double t0 = now_us();
    for (int i = 0; i < n; i++) {
      (void)cuMemcpyHtoD(buf, &i, sizeof(i));
      int out = 0;
      (void)cuMemcpyDtoH(&out, buf, sizeof(out));
    }
    (void)cuCtxSynchronize();
    const double us = (now_us() - t0) / (double)n;
    if (us < best) best = us; /* warm: the first pass pays page faults */
  }
  cuMemFree(buf);
  /* A loaded machine (another encode sharing the box, a GPU clocked down) can
   * inflate this 10-20x; the largest real block is 256x256 = 65,536 samples, so
   * anything above ~30 us says "the measurement is not representative", and
   * clamping high is the safe direction: the seams decline rather than pay. */
  if (best < 1.0) best = 1.0;
  if (best > 30.0) best = 30.0;
  return best;
}

int avm_gpu_cuda_break_even_area(avm_gpu_cuda_ctx *ctx, double ns_per_sample,
                                 char err[AVM_GPU_CUDA_ERR_LEN]) {
  const char *env = getenv("AV2_GPU_MIN_AREA");
  if (env && *env) return atoi(env);
  const double rt = avm_gpu_cuda_roundtrip_us(ctx, err);
  if (ns_per_sample <= 0) return 0;
  /* Break-even is where the two cost the same, which is not where the GPU
   * starts to pay: at the line the encode measured 1.10x the CPU. Require the
   * GPU to be SAFETY times cheaper before a call is taken (AV2_GPU_BREAK_EVEN_
   * SAFETY, default 2; values below 1 take calls the CPU wins). */
  const char *safety_env = getenv("AV2_GPU_BREAK_EVEN_SAFETY");
  double safety = safety_env && *safety_env ? atof(safety_env) : 2.0;
  if (safety < 0.05) safety = 0.05;
  return (int)((safety * rt * 1000.0) / ns_per_sample);
}
