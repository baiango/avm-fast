/* PC-Wiener restoration filter, one thread per pixel.
 *
 * Mirrors the inner loop of apply_pc_wiener_highbd() in its USE_CONVOLVE_SYM
 * build, i.e. av2_convolve_symmetric_highbd_c(): each 4x4 block carries a class
 * id, the class picks a filter through the selector, and every pixel is filtered
 * with that block's origin-symmetric tap set (accumulated in 16 bits, as the C
 * does) plus the unconstrained centre tap, rounded by ROUND_POWER_OF_TWO_SIGNED
 * and clipped. Lossless blocks marked in the copy mask are passed through.
 *
 * The tap geometry arrives from the host, which derives it from the
 * NonsepFilterConfig exactly as the C does.
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_pcwiener_params {
  int width;
  int height;
  int stride;
  int dst_stride;
  int lead_rows;
  int lead_cols;
  int bd;
  int cid_stride;
  int num_sym;
  int singleton_index;
  int prec_bits;
  int num_taps;
  int count;
  int use_skip;
} avm_gpu_cuda_pcwiener_params;

typedef struct avm_gpu_cuda_pcwiener_geo {
  int diff;
  int pos;
} avm_gpu_cuda_pcwiener_geo;

extern "C" __global__ void avm_gpu_cuda_pcwiener(
    const unsigned short *img, const unsigned int *cid,
    const unsigned int *sel, const int *flt, const int2 *geo,
    unsigned short *outimg, const unsigned int *skip,
    avm_gpu_cuda_pcwiener_params p) {
  const int px = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (px >= p.count) return;

  const int w = p.width;
  const int r = px / w;
  const int c = px - r * w;
  /* PC_WIENER_BLOCK_SIZE == 4: the filter is chosen per 4x4 block. */
  const int br = (r >> 2) << 2;
  const int bc = (c >> 2) << 2;
  const unsigned cell = (unsigned)(br >> 2) * (unsigned)p.cid_stride +
                        (unsigned)(bc >> 2);
  const unsigned cls = cid[cell];
  const int base = (int)sel[cls] * p.num_taps;
  const int origin = p.lead_rows * p.stride + p.lead_cols;
  const int idx = origin + r * p.stride + c;
  const int prec = p.prec_bits;
  const int singleton = (1 << prec) + flt[base + p.singleton_index];
  int acc = singleton * (int)img[idx];
  for (int k = 0; k < p.num_sym; ++k) {
    const int diff = geo[k].x;
    const int pos = geo[k].y;
    /* av2_convolve_symmetric_highbd_c() accumulates the pair in 16 bits. */
    int sum = (int)img[idx - diff] + (int)img[idx + diff];
    sum = (sum << 16) >> 16;
    acc += flt[base + pos] * sum;
  }
  /* ROUND_POWER_OF_TWO_SIGNED(acc, prec) */
  const int rnd = 1 << (prec - 1);
  const int v = acc < 0 ? -((-acc + rnd) >> prec) : ((acc + rnd) >> prec);
  const int maxv = (1 << p.bd) - 1;
  const int clipped = v < 0 ? 0 : (v > maxv ? maxv : v);
  const bool copy_block = p.use_skip != 0 && skip[cell] != 0;
  outimg[origin + r * p.dst_stride + c] =
      (unsigned short)(copy_block ? (int)img[idx] : clipped);
}
