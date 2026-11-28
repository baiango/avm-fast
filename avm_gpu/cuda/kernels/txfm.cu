/* Forward 2D transform, one thread per block.
 *
 * Mirrors fwd_txfm_c() (av2/encoder/hybrid_fwd_txfm.c) exactly:
 *
 *   kind 0 - the DCT2 *folded butterflies*: a[k] = x[k] + x[n-1-k],
 *            b[k] = x[k] - x[n-1-k], each fold's difference vector feeds the
 *            outputs 2^j + t * 2^(j+1) through the kernel matrix, and the last
 *            sum vector feeds outputs 0 and n/2, all with
 *            (acc + (1 << (shift - 1))) >> shift
 *   kind 1 - identity with a scale (fwd_txfm_idtx_sizeN_c)
 *   kind 2 - a plain n x n matrix product (ADST / FDST / DDTX / FDDT), read
 *            reversed when flip is set
 *
 * The 2D driver is the reference's: a 64-length residual axis is box-downsampled
 * by two, pass one transforms columns with the height matrix, pass two rows with
 * the width matrix, and an odd log2(w)+log2(h) scales by NewSqrt2.
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_txfm_params {
  int w;           /* downsampled width */
  int h;           /* downsampled height */
  int diff_stride; /* residual stride, in samples */
  int ds_x;
  int ds_y;
  int shift1;
  int shift2;
  int sqrt2;
  int count;
  int mat_h_off; /* the width matrix is at 0 */
  int kind_w;
  int kind_h;
  int scale_w;
  int scale_h;
  int flip_w;
  int flip_h;
} avm_gpu_cuda_txfm_params;

#define NEW_SQRT2 5793 /* NewSqrt2 with NewSqrt2Bits = 12 */
#define NEW_SQRT2_BITS 12

__device__ __forceinline__ int fwd_rshift(int v, int n) {
  return n > 0 ? (v + (1 << (n - 1))) >> n : v;
}

/* One 1D pass over n samples, reading src[i * in_stride] and writing
 * dst[k * out_stride]. */
__device__ void fwd1d(int kind, int n, const int *src, int src_off,
                      int in_stride, int *dst, int dst_off, int out_stride,
                      int shift, const int *m, int mat_off, int scale,
                      int flip) {
  if (kind == 1) {
    for (int k = 0; k < n; ++k) {
      dst[dst_off + k * out_stride] =
          fwd_rshift(src[src_off + k * in_stride] * scale, shift);
    }
    return;
  }
  if (kind == 2) {
    for (int k = 0; k < n; ++k) {
      int acc = 0;
      for (int i = 0; i < n; ++i) {
        acc += m[mat_off + k * n + (flip != 0 ? n - 1 - i : i)] *
               src[src_off + i * in_stride];
      }
      dst[dst_off + k * out_stride] = fwd_rshift(acc, shift);
    }
    return;
  }

  int a[32];
  int d[32];
  int next_a[32];
  int next_d[32];
  const int nh = n >> 1;
  for (int k = 0; k < nh; ++k) {
    const int lo = src[src_off + k * in_stride];
    const int hi = src[src_off + (n - 1 - k) * in_stride];
    a[k] = lo + hi;
    d[k] = lo - hi;
  }

  int len = nh;
  int j = 0;
  for (;;) {
    /* Emit this difference vector: outputs 2^j + t * 2^(j+1). */
    const int start = 1 << j;
    const int step = 2 << j;
    for (int t = 0; t < len; ++t) {
      const int k = start + t * step;
      int acc = 0;
      for (int i = 0; i < len; ++i) acc += m[mat_off + k * n + i] * d[i];
      dst[dst_off + k * out_stride] = fwd_rshift(acc, shift);
    }
    if (len == 2) {
      /* The last sum vector keeps both coefficients (rows 0 and n/2). */
      int acc0 = 0;
      int accn = 0;
      for (int i = 0; i < 2; ++i) {
        acc0 += m[mat_off + 0 * n + i] * a[i];
        accn += m[mat_off + nh * n + i] * a[i];
      }
      dst[dst_off + 0 * out_stride] = fwd_rshift(acc0, shift);
      dst[dst_off + nh * out_stride] = fwd_rshift(accn, shift);
      break;
    }
    const int next_len = len >> 1;
    for (int t = 0; t < next_len; ++t) {
      next_a[t] = a[t] + a[len - 1 - t];
      next_d[t] = a[t] - a[len - 1 - t];
    }
    for (int t = 0; t < next_len; ++t) {
      a[t] = next_a[t];
      d[t] = next_d[t];
    }
    len = next_len;
    ++j;
  }
}

extern "C" __global__ void avm_gpu_cuda_txfm(const short *r, int *c,
                                             const unsigned int *pos,
                                             const int *m,
                                             avm_gpu_cuda_txfm_params p) {
  const int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= p.count) return;

  const int w = p.w, h = p.h;
  const unsigned src_off = pos[2 * b];
  const unsigned dst_off = pos[2 * b + 1];

  int block[1024];
  int buf[1024];
  int line[32];
  int outv[32];

  /* Residual, box-downsampled along any 64-length axis. */
  for (int y = 0; y < h; ++y) {
    const unsigned row0 = src_off + (unsigned)(y << p.ds_y) * (unsigned)p.diff_stride;
    const unsigned row1 = row0 + (p.ds_y != 0 ? (unsigned)p.diff_stride : 0u);
    for (int x = 0; x < w; ++x) {
      const unsigned x0 = (unsigned)(x << p.ds_x);
      int sum = (int)r[row0 + x0];
      if (p.ds_x != 0) sum += (int)r[row0 + x0 + 1u];
      if (p.ds_y != 0) {
        sum += (int)r[row1 + x0];
        if (p.ds_x != 0) sum += (int)r[row1 + x0 + 1u];
      }
      block[y * w + x] = sum;
    }
  }

  /* Pass one: columns with the height matrix; each column's outputs are
   * contiguous, as fwd_transform_1d_c() advances dst by n per line. */
  for (int col = 0; col < w; ++col) {
    for (int i = 0; i < h; ++i) line[i] = block[i * w + col];
    fwd1d(p.kind_h, h, line, 0, 1, outv, 0, 1, p.shift1, m, p.mat_h_off,
          p.scale_h, p.flip_h);
    for (int k = 0; k < h; ++k) buf[col * h + k] = outv[k];
  }

  /* Pass two: rows with the width matrix, row-major coefficient output. */
  for (int row = 0; row < h; ++row) {
    for (int i = 0; i < w; ++i) line[i] = buf[i * h + row];
    fwd1d(p.kind_w, w, line, 0, 1, outv, 0, 1, p.shift2, m, 0, p.scale_w,
          p.flip_w);
    for (int k = 0; k < w; ++k) {
      int v = outv[k];
      if (p.sqrt2 != 0) v = fwd_rshift(v * NEW_SQRT2, NEW_SQRT2_BITS);
      c[dst_off + (unsigned)(row * w + k)] = v;
    }
  }
}
