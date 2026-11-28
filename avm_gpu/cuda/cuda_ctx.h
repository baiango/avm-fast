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

#ifndef AVM_AVM_GPU_CUDA_CUDA_CTX_H_
#define AVM_AVM_GPU_CUDA_CUDA_CTX_H_

#include <stddef.h>
#include <stdint.h>

#include <cuda.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AVM_GPU_CUDA_ERR_LEN 256

/*
 * Minimal C11 wrapper over the CUDA Driver API.
 *
 * The kernels are compiled ahead of time to PTX by nvcc (see the CUDA branch of
 * avm_gpu/cuda/CMakeLists.txt) and loaded here by path, the same way the Vulkan
 * backend loads its SPIR-V: the host code never sees a CUDA runtime header, so
 * the module stays C11 and `<<< >>>` syntax is never needed. Loading PTX (not
 * cubin) lets the driver pick the best translation for the card it runs on.
 */

typedef struct avm_gpu_cuda_ctx avm_gpu_cuda_ctx;

typedef struct avm_gpu_cuda_buf {
  CUdeviceptr ptr;
  size_t bytes;
} avm_gpu_cuda_buf;

typedef struct avm_gpu_cuda_kernel {
  CUmodule module;
  CUfunction fn;
} avm_gpu_cuda_kernel;

int avm_gpu_cuda_ctx_create(avm_gpu_cuda_ctx **out,
                            char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_ctx_destroy(avm_gpu_cuda_ctx *ctx);
const char *avm_gpu_cuda_device_name(const avm_gpu_cuda_ctx *ctx);

int avm_gpu_cuda_kernel_load(avm_gpu_cuda_ctx *ctx, const char *ptx_path,
                             const char *kernel_name, avm_gpu_cuda_kernel *k,
                             char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_kernel_free(avm_gpu_cuda_kernel *k);

/*
 * Pinned (page-locked) staging memory, grown on demand. Pageable uploads cost
 * a bounce copy per transfer, which dominates when a batch is a few kilobytes:
 * the SAD seam was spending 7.5 us per host-to-device copy before this.
 */
void *avm_gpu_cuda_stage(avm_gpu_cuda_ctx *ctx, size_t bytes,
                         char err[AVM_GPU_CUDA_ERR_LEN]);

/* Grow-only allocation, so a resident plane is not reallocated per call. */
int avm_gpu_cuda_buf_reserve(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_buf *buf,
                             size_t bytes, char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_buf_free(avm_gpu_cuda_buf *buf);

/*
 * Pinned memory that is also a device pointer: a kernel can write into it and
 * the host can read the result without a copy, which is how a per-call seam
 * avoids paying a blocking cuMemcpyDtoH (9.3 us of the search path's 18.5 us).
 */
typedef struct avm_gpu_cuda_mapped {
  void *host;
  CUdeviceptr dev;
  size_t bytes;
} avm_gpu_cuda_mapped;

int avm_gpu_cuda_mapped_create(avm_gpu_cuda_ctx *ctx, size_t bytes,
                               avm_gpu_cuda_mapped *out,
                               char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_mapped_free(avm_gpu_cuda_mapped *m);

int avm_gpu_cuda_upload(avm_gpu_cuda_ctx *ctx, const void *src, size_t bytes,
                        avm_gpu_cuda_buf *buf, char err[AVM_GPU_CUDA_ERR_LEN]);
int avm_gpu_cuda_download(avm_gpu_cuda_ctx *ctx, const avm_gpu_cuda_buf *buf,
                          void *dst, size_t bytes,
                          char err[AVM_GPU_CUDA_ERR_LEN]);

/*
 * One synchronous launch: args is the argument list cuLaunchKernel expects, i.e.
 * one pointer per parameter, in order, each pointing to the value.
 */
int avm_gpu_cuda_launch(avm_gpu_cuda_ctx *ctx, const avm_gpu_cuda_kernel *k,
                        unsigned grid_x, unsigned block_x, void **args,
                        size_t shared_bytes, char err[AVM_GPU_CUDA_ERR_LEN]);

/*
 * Measured cost of one host<->device round trip (upload a word, launch-free
 * sync, read it back), warm. The seams multiply it by the CPU cost per sample
 * to find the block area at which the GPU is the cheaper of the two.
 */
double avm_gpu_cuda_roundtrip_us(avm_gpu_cuda_ctx *ctx,
                                 char err[AVM_GPU_CUDA_ERR_LEN]);

/*
 * Block area (samples) at which a GPU call stops costing more than the CPU:
 * measured round trip * 1000 / ns_per_sample. The seams call it once at init
 * and decline calls below it, which is what keeps an encode from being slower
 * than the CPU. AV2_GPU_MIN_AREA overrides every seam's threshold.
 */
int avm_gpu_cuda_break_even_area(avm_gpu_cuda_ctx *ctx, double ns_per_sample,
                                 char err[AVM_GPU_CUDA_ERR_LEN]);

/* Wait for everything enqueued so far (launches do not wait by themselves). */
int avm_gpu_cuda_sync(avm_gpu_cuda_ctx *ctx, char err[AVM_GPU_CUDA_ERR_LEN]);

/* 2D grid and 2D block, for kernels written one thread per pixel. */
int avm_gpu_cuda_launch_2d(avm_gpu_cuda_ctx *ctx, const avm_gpu_cuda_kernel *k,
                           unsigned grid_x, unsigned grid_y, unsigned block_x,
                           unsigned block_y, void **args, size_t shared_bytes,
                           char err[AVM_GPU_CUDA_ERR_LEN]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_CUDA_CUDA_CTX_H_
