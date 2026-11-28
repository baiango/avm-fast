/* Inverse DCT/ADST reconstruction add, one thread per block.
 *
 * Mirrors av2/common/idct.c inv_txfm_c(): optional NewInvSqrt2 pre-scale for odd
 * log2(w)+log2(h), clamp_buf to bd + 8 bits, the per-size inv_tx_shift pair, the
 * transposed per-pass layout (row pass uses the width matrix with a height
 * stride, column pass the height matrix with a width stride), the bd + 8 / bd
 * clamp ranges and highbd_clip_pixel_add. The 1D pass is the matrix product the
 * idct.c butterflies evaluate; the matrices are handed in by the host.
 *
 * A block is at most 32x32 here (the 64-wide/tall sizes are 32x32 transforms
 * whose output is replicated twice per axis).
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_itxfm_params {
  int w;
  int h;
  int bd;
  int stride;
  int count;
  int shift1;
  int shift2;
  int sqrt2;
  int out_w; /* block width, 2 * w for the 64-wide sizes */
  int out_h; /* block height, 2 * h for the 64-tall sizes */
} avm_gpu_cuda_itxfm_params;

#define NEW_INV_SQRT2 2896
#define NEW_SQRT2_BITS 12

__device__ __forceinline__ int itxfm_clamp(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

/* dst[k] = sum_j src[j] * M[j * n + k], rounded and clamped. */
__device__ void itxfm_inv1d(const int *src, int *dst, int n, int mat_off,
                            const int *m, int shift, int lo, int hi) {
  const int add = 1 << (shift - 1);
  for (int k = 0; k < n; ++k) {
    int acc = 0;
    for (int j = 0; j < n; ++j) acc += src[j] * m[mat_off + j * n + k];
    dst[k] = itxfm_clamp((acc + add) >> shift, lo, hi);
  }
}

extern "C" __global__ void avm_gpu_cuda_itxfm(const int *c, const unsigned int *pos,
                                              unsigned short *d, const int *m,
                                              avm_gpu_cuda_itxfm_params p) {
  const int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= p.count) return;

  const int w = p.w, h = p.h, bd = p.bd;
  const int mid = 1 << (bd + 7);
  const int colmax = 1 << bd;
  const unsigned src_off = pos[2 * b];
  const unsigned dst_off = pos[2 * b + 1];
  const int wmat = 0;
  const int hmat = w * w;

  int block[1024];
  int tmp[1024];

  /* Optional 1/sqrt(2) pre-scale, then clamp_buf. */
  for (int i = 0; i < w * h; ++i) {
    int v = c[src_off + (unsigned)i];
    if (p.sqrt2 != 0)
      v = (v * NEW_INV_SQRT2 + (1 << (NEW_SQRT2_BITS - 1))) >> NEW_SQRT2_BITS;
    block[i] = itxfm_clamp(v, -mid, mid - 1);
  }

  /* Row pass: length w, written transposed with stride h. */
  for (int j = 0; j < h; ++j) {
    int s[32], o[32];
    for (int k = 0; k < w; ++k) s[k] = block[j * w + k];
    itxfm_inv1d(s, o, w, wmat, m, p.shift1, -mid, mid - 1);
    for (int k = 0; k < w; ++k) tmp[k * h + j] = o[k];
  }
  /* Column pass: length h, written back with stride w. */
  for (int j = 0; j < w; ++j) {
    int s[32], o[32];
    for (int k = 0; k < h; ++k) s[k] = tmp[j * h + k];
    itxfm_inv1d(s, o, h, hmat, m, p.shift2, -colmax, colmax - 1);
    for (int k = 0; k < h; ++k) block[k * w + j] = o[k];
  }

  /* inv_txfm_c() transforms at most 32 samples per axis and replicates each
   * output sample twice when the block is wider or taller. */
  const int ow = p.out_w, oh = p.out_h;
  const int sx = ow > w ? 1 : 0;
  const int sy = oh > h ? 1 : 0;
  const int maxv = (1 << bd) - 1;
  for (int y = 0; y < oh; ++y) {
    for (int x = 0; x < ow; ++x) {
      const unsigned idx = dst_off + (unsigned)y * (unsigned)p.stride + (unsigned)x;
      int v = (int)d[idx] + block[(y >> sy) * w + (x >> sx)];
      d[idx] = (unsigned short)(v < 0 ? 0 : (v > maxv ? maxv : v));
    }
  }
}
