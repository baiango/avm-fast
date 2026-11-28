/* High-bitdepth variance/SSE, one thread per candidate.
 *
 * Mirrors the C reference loop that avm_highbd_{8,10,12}_varianceWxH_c() runs
 * (avm_dsp/variance.c, highbd_variance64): the per-pixel product stays 32-bit
 * as in the reference, the accumulation is 64-bit. CUDA has native 64-bit
 * integers, so the (hi, lo) pair the Vulkan kernel needs on MoltenVK is not
 * needed here.
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_var_params {
  int bw;
  int bh;
  int src_stride;
  int ref_stride;
  int count;
} avm_gpu_cuda_var_params;

typedef struct avm_gpu_cuda_var_out {
  unsigned long long sse;
  long long sum;
} avm_gpu_cuda_var_out;

extern "C" __global__ void avm_gpu_cuda_variance(
    const unsigned short *src, const unsigned short *ref, const int *pos,
    avm_gpu_cuda_var_out *out, avm_gpu_cuda_var_params p) {
  const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= p.count) return;

  const int so = pos[2 * c];
  const int ro = pos[2 * c + 1];
  unsigned long long sse = 0;
  long long sum = 0;
  for (int y = 0; y < p.bh; ++y) {
    const unsigned short *a = src + so + y * p.src_stride;
    const unsigned short *b = ref + ro + y * p.ref_stride;
    for (int x = 0; x < p.bw; ++x) {
      const int d = (int)a[x] - (int)b[x];
      sum += d;
      sse += (unsigned long long)(unsigned int)(d * d);
    }
  }
  out[c].sse = sse;
  out[c].sum = sum;
}
