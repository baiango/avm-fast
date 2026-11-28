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

#ifndef AVM_AVM_GPU_CUDA_CUDA_SAD_H_
#define AVM_AVM_GPU_CUDA_CUDA_SAD_H_

#include <stdint.h>

#include "avm_gpu/cuda/cuda_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One candidate: where the block starts in each plane, in samples. */
typedef struct avm_gpu_cuda_sad_pos {
  uint32_t src_off;
  uint32_t ref_off;
} avm_gpu_cuda_sad_pos;

/*
 * One device buffer holds the whole request - src, the reference blocks, the
 * candidate offsets and the costs - so a batch is a single host-to-device copy
 * and a single launch. The planes are cached on the host in the layout the
 * kernel reads (dense, stride == width).
 */
typedef struct avm_gpu_cuda_sad {
  avm_gpu_cuda_kernel kernel;
  avm_gpu_cuda_kernel kernel_box;    /* the fast search box */
  avm_gpu_cuda_kernel kernel_mapped; /* results land in host-mapped memory */
  avm_gpu_cuda_mapped res;           /* {costs, done} for kernel_mapped */
  avm_gpu_cuda_buf ctrb;             /* device-side completion counter */
  unsigned int res_seq;              /* last sequence handed to kernel_mapped */
  size_t res_bytes;
  avm_gpu_cuda_buf syncb;         /* {best, done} for the search box */
  avm_gpu_cuda_buf arena;
  uint16_t *src_host, *ref_host; /* cached plane contents, or borrowed */
  size_t src_cap, ref_cap;       /* samples */
  int src_w, src_h, ref_w, ref_h, src_stride, ref_stride;
  size_t arena_cap;
  int planes_borrowed; /* the host pointers belong to the caller: no copy, no free */
} avm_gpu_cuda_sad;

int avm_gpu_cuda_sad_create(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad **sad,
                            char err[AVM_GPU_CUDA_ERR_LEN]);
void avm_gpu_cuda_sad_destroy(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad);

/*
 * Uploads both planes; they stay resident until the next call. Planes are
 * 16-bit samples with an explicit stride in samples, like the Vulkan backend.
 */
int avm_gpu_cuda_sad_set_planes(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad,
                                const uint16_t *src, int src_stride,
                                int src_rows, const uint16_t *ref,
                                int ref_stride, int ref_rows,
                                char err[AVM_GPU_CUDA_ERR_LEN]);

/*
 * Batched high-bitdepth SAD: every entry of blocks is priced at the same block
 * size, matching how avm_highbd_sadWxH_c() is called per candidate in motion
 * search. cost[n] receives the per-block SAD, bit-identical to the C reference.
 */
/*
 * Same batch as avm_gpu_cuda_sad_run(), but the costs are published into
 * host-mapped memory: no download. The device sets a sequence word when every
 * candidate has written its cost and the host polls for it, so the call costs a
 * launch plus the poll instead of launch + blocking copy. *cost points at n
 * samples of host memory and stays valid until the next call.
 */
/*
 * Same as avm_gpu_cuda_sad_set_planes() but takes the caller's dense buffers
 * instead of copying them: the seam already packed them for the kernel layout
 * (stride == width). Removes two of the three copies per dispatch, which were
 * ~60 us of the 92 us a forced-SAD dispatch measured. The pointers must stay
 * valid until the next set_planes()/set_planes_ref() call.
 */
int avm_gpu_cuda_sad_set_planes_ref(avm_gpu_cuda_ctx *ctx,
                                    avm_gpu_cuda_sad *sad, const uint16_t *src,
                                    int src_stride, int src_h,
                                    const uint16_t *ref, int ref_stride,
                                    int ref_h,
                                    char err[AVM_GPU_CUDA_ERR_LEN]);

int avm_gpu_cuda_sad_run_mapped(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad,
                                const avm_gpu_cuda_sad_pos *blocks, int n,
                                int bw, int bh, const uint32_t **cost,
                                char err[AVM_GPU_CUDA_ERR_LEN]);

int avm_gpu_cuda_sad_run(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad,
                         const avm_gpu_cuda_sad_pos *blocks, int n, int bw,
                         int bh, uint32_t *cost,
                         char err[AVM_GPU_CUDA_ERR_LEN]);

int avm_gpu_cuda_sad_search(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad,
                            const uint16_t *src, int src_stride,
                            const uint16_t *ref, int ref_stride, int bw,
                            int bh, int left, int right, int top, int bottom,
                            int *best_x, int *best_y, uint32_t *best_sad,
                            char err[AVM_GPU_CUDA_ERR_LEN]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_CUDA_CUDA_SAD_H_
