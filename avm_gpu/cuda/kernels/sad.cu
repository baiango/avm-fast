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
