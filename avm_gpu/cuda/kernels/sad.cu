/* High-bitdepth SAD, one thread per candidate.
 *
 * Mirrors avm_highbd_sadWxH_c(): the sum of absolute differences over a bw x bh
 * block, planes of 16-bit samples with explicit strides in samples. Every
 * candidate of a batch shares the block size and the strides, which is how
 * motion search prices its candidates.
 *
 * The host side never includes this file: nvcc compiles it to PTX ahead of time
 * and avm_gpu/cuda/cuda_ctx.c loads the module by path.
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_sad_params {
  int bw;
  int bh;
  int src_stride;
  int ref_stride;
  int count;
} avm_gpu_cuda_sad_params;

extern "C" __global__ void avm_gpu_cuda_sad(const unsigned short *src,
                                            const unsigned short *ref,
                                            const int *pos,
                                            unsigned int *cost,
                                            avm_gpu_cuda_sad_params p) {
  const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= p.count) return;

  const int so = pos[2 * c];
  const int ro = pos[2 * c + 1];
  unsigned int acc = 0;
  for (int y = 0; y < p.bh; ++y) {
    const unsigned short *a = src + so + y * p.src_stride;
    const unsigned short *b = ref + ro + y * p.ref_stride;
    for (int x = 0; x < p.bw; ++x) {
      const int d = (int)a[x] - (int)b[x];
      acc += (unsigned int)(d < 0 ? -d : d);
    }
  }
  cost[c] = acc;
}

/* Device-resident search (opt-in fast path, AV2_GPU_SEARCH=1): one thread per
 * candidate position of the block's search box. Each thread prices the block at
 * its position and folds (cost, index) into one packed word with atomicMin, so a
 * whole search costs one launch and four bytes back. */
typedef struct avm_gpu_cuda_sad_box_params {
  int bw;
  int bh;
  int src_stride;
  int ref_stride;
  int nx;
  int ny;
} avm_gpu_cuda_sad_box_params;

extern "C" __global__ void avm_gpu_cuda_sad_box(const unsigned short *src,
                                               const unsigned short *ref,
                                               unsigned int *best,
                                               unsigned int *done,
                                               unsigned int *flag,
                                               int total,
                                               avm_gpu_cuda_sad_box_params p) {
  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.nx || y >= p.ny) return;
  unsigned int acc = 0;
  for (int r = 0; r < p.bh; ++r) {
    const unsigned short *a = src + r * p.src_stride;
    const unsigned short *b = ref + y * p.ref_stride + x + r * p.ref_stride;
    for (int c = 0; c < p.bw; ++c) {
      const int d = (int)a[c] - (int)b[c];
      acc += (unsigned)(d < 0 ? -d : d);
    }
  }
  atomicMin(best, (acc << 16) | (unsigned)(y * p.nx + x));
  __threadfence();
  /* The last thread to fold publishes the winner into host-mapped memory and
   * resets the scratch for the next call, so no copy and no sync is needed. */
  if (atomicAdd(done, 1u) == (unsigned)(total - 1)) {
    *flag = *best;
    __threadfence_system();
    *best = 0xffffffffu;
    *done = 0u;
  }
}

/* Batch SAD whose results land in host-mapped memory (M2).
 *
 * Same work as avm_gpu_cuda_sad, but the costs are written straight into memory
 * the host can read and the last candidate publishes a sequence word, so a
 * dispatch costs a launch plus a short poll instead of a blocking download
 * (measured: d2h was 22 us of the 38 us fixed cost of every dispatch).
 *
 * The host passes a fresh sequence number per launch and waits for it to appear;
 * the counter resets itself, so the host writes nothing between dispatches and
 * the launch needs no ordering fence against a host store.
 */
typedef struct avm_gpu_cuda_sad_mp_params {
  int bw;
  int bh;
  int src_stride;
  int ref_stride;
  int count;
  unsigned int seq;
} avm_gpu_cuda_sad_mp_params;

extern "C" __global__ void avm_gpu_cuda_sad_mapped(
    const unsigned short *src, const unsigned short *ref, const int *pos,
    unsigned int *cost, unsigned int *ctr, unsigned int *done,
    avm_gpu_cuda_sad_mp_params p) {
  const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= p.count) return;

  const int so = pos[2 * c];
  const int ro = pos[2 * c + 1];
  unsigned int acc = 0;
  for (int y = 0; y < p.bh; ++y) {
    const unsigned short *a = src + so + y * p.src_stride;
    const unsigned short *b = ref + ro + y * p.ref_stride;
    for (int x = 0; x < p.bw; ++x) {
      const int d = (int)a[x] - (int)b[x];
      acc += (unsigned int)(d < 0 ? -d : d);
    }
  }
  cost[c] = acc;
  __threadfence();
  if (atomicAdd(ctr, 1u) == (unsigned)(p.count - 1)) {
    *ctr = 0u;
    __threadfence_system();
    *done = p.seq;
  }
}
