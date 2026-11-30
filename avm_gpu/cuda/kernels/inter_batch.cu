/* Batched inter convolve: N independent single-block predictors in one launch.
 *
 * Measurement prototype for the 128x128 trial batch. The per-pixel math is the
 * same as kernels/inter.cu (2d_sr: 16-bit intermediate, round_0 / round_1, and
 * the compound conv-buffer / average stage). The difference is the batch index:
 * thread block z selects one (window, params, filter, dst, conv) tuple, so a
 * whole RD trial set can be launched with one cuLaunchKernel.
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_batch_params {
  int src_offset; /* samples into win */
  int src_stride;
  int dst_offset; /* samples into dst */
  int dst_stride;
  int conv_offset; /* samples into conv, -1 when unused */
  int conv_stride;
  int sx;
  int sy;
  int w;
  int h;
  int bd;
  int x0;
  int y0;
  int x_step;
  int y_step;
  int sr;
  int round0;
  int round1;
  int sb;
  int compound;
  int do_average;
  int uneven;
  int fwd;
  int bck;
  int fx_offset; /* taps into filt (8 taps) */
  int fy_offset;
  int sse_offset; /* samples into win: source block for the on-device stat */
  int sse_stride;
} avm_gpu_batch_params;

__device__ __forceinline__ int batch_clip(int v, int maxv) {
  return v < 0 ? 0 : (v > maxv ? maxv : v);
}

extern "C" __global__ void avm_gpu_cuda_inter_batch(
    const unsigned short *win, const short *filt, unsigned short *dst,
    unsigned short *conv, const avm_gpu_batch_params *params) {
  const avm_gpu_batch_params p = params[blockIdx.z];
  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.w || y >= p.h) return;

  const unsigned short *src = win + p.src_offset;
  const short *fx = filt + p.fx_offset;
  unsigned short *d = dst + p.dst_offset;

  const int maxv = (1 << p.bd) - 1;
  const int ss = p.src_stride;
  const int ds = p.dst_stride;
  const int fb = p.sb - 4;
  const int xq = p.x0 + x * p.x_step;
  const int yq = p.y0 + y * p.y_step;
  const int base_x = xq >> p.sb;
  const int base_y = yq >> p.sb;
  const int fh = ((xq >> fb) & 15) * 8;
  const int fv = 128 + ((yq >> fb) & 15) * 8;

  const int sr = p.sr;
  const int r0 = p.round0;
  const int r1 = p.round1;
  const int hbias = 1 << (p.bd + 6);
  const int vbias = 1 << (p.bd + 14 - r0);

  int temp[8];
  for (int ky = 0; ky < 8; ++ky) {
    const int row = p.sy + base_y + ky - 3;
    int sum = sr != 0 ? hbias : 0;
    for (int kx = 0; kx < 8; ++kx) {
      const int col = p.sx + base_x + kx - 3;
      sum += (int)fx[fh + kx] * (int)src[row * ss + col];
    }
    temp[ky] = sr != 0 ? (sum + (1 << (r0 - 1))) >> r0
                       : batch_clip((sum + 64) >> 7, maxv);
  }

  int vsum = sr != 0 ? vbias : 0;
  for (int ky = 0; ky < 8; ++ky) vsum += (int)fx[8 + fv + ky] * temp[ky];
  if (sr == 0) {
    d[y * ds + x] = (unsigned short)batch_clip((vsum + 64) >> 7, maxv);
    return;
  }

  const int bits = 14 - r0 - r1;
  if (p.compound != 0) {
    const int c = ((vsum + (1 << (r1 - 1))) >> r1) & 0xffff;
    const int offset_bits = p.bd + 14 - r0;
    const unsigned cidx = (unsigned)y * (unsigned)p.conv_stride + (unsigned)x;
    if (p.do_average == 0) {
      conv[p.conv_offset + cidx] = (unsigned short)c;
      return;
    }
    int tmp = (int)conv[p.conv_offset + cidx];
    if (p.uneven != 0) {
      tmp = (tmp * p.fwd + c * p.bck) >> 4; /* DIST_PRECISION_BITS */
    } else {
      tmp = (tmp + c) >> 1;
    }
    tmp -= (1 << (offset_bits - r1)) + (1 << (offset_bits - r1 - 1));
    if (bits > 0) tmp = (tmp + (1 << (bits - 1))) >> bits;
    d[y * ds + x] = (unsigned short)batch_clip(tmp, maxv);
    return;
  }

  int res = ((vsum + (1 << (r1 - 1))) >> r1) -
            ((1 << (p.bd + 14 - r0 - r1)) + (1 << (p.bd + 13 - r0 - r1)));
  if (bits > 0) {
    const int rb = 1 << (bits - 1);
    res = res < 0 ? -((-res + rb) >> bits) : ((res + rb) >> bits);
  }
  d[y * ds + x] = (unsigned short)batch_clip(res, maxv);
}

/* On-device statistic: one 32-bit SSE per tuple, computed from the predictor
 * left in device memory by avm_gpu_cuda_inter_batch. One CTA per tuple (grid x
 * selects it), block (128,2) walking the rows two at a time: the x index is the
 * thread id so no integer division is needed in the inner loop. Only N * 4
 * bytes ever come back to the host.
 *
 * The accumulator is unsigned and intentionally wraps modulo 2^32: the SSE of
 * a 128x128 block of 16-bit samples does not fit in 32 bits, and wrapping makes
 * the value independent of the reduction order. The CPU reference uses the same
 * uint32_t arithmetic, so the two are bit-identical. */
extern "C" __global__ void avm_gpu_cuda_inter_batch_sse(
    const unsigned short *win, const unsigned short *dst,
    const unsigned short *conv, const avm_gpu_batch_params *params,
    unsigned int *sse) {
  const avm_gpu_batch_params p = params[blockIdx.x];
  const unsigned short *d;
  int ds;
  if (p.compound != 0 && p.do_average == 0) {
    /* Compound pass 1 writes the high-precision conv buffer, not dst. */
    d = conv + p.conv_offset;
    ds = p.conv_stride;
  } else {
    d = dst + p.dst_offset;
    ds = p.dst_stride;
  }
  const unsigned short *s = win + p.src_offset + p.sse_offset;
  const int ss = p.sse_stride;

  const int x = (int)threadIdx.x;
  const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
  unsigned int acc = 0;
  if (x < p.w) {
    for (int y = (int)threadIdx.y; y < p.h; y += (int)blockDim.y) {
      const unsigned int a = d[y * ds + x];
      const unsigned int b = s[y * ss + x];
      const unsigned int diff = a > b ? a - b : b - a;
      acc += diff * diff;
    }
  }

  __shared__ unsigned int part[256];
  part[tid] = acc;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) part[tid] += part[tid + stride];
    __syncthreads();
  }
  if (tid == 0) sse[blockIdx.x] = part[0];
}
