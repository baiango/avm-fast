/* Inter prediction convolve, one thread per output pixel.
 *
 * Mirrors avm_highbd_convolve8_c() (plain two-pass, clipped between passes),
 * av2_highbd_convolve_2d_sr_c() (16-bit intermediate, round_0 / round_1 with
 * the injected bias subtracted back out) and
 * av2_highbd_convolve_2d_scale_c() with is_compound (the rounded vertical sum
 * goes to the 16-bit conv buffer, the second reference averages it with its own
 * sum). The subpel phase is per pixel in 1/16 (sb = 4) or 1/1024 (sb = 10)
 * units, which is what the scaled reference needs.
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_inter_params {
  int src_stride;
  int dst_stride;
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
  int fvo;
  int sb;
  int compound;
  int do_average;
  int conv_stride;
  int uneven;
  int fwd;
  int bck;
} avm_gpu_cuda_inter_params;

__device__ __forceinline__ int inter_clip(int v, int maxv) {
  return v < 0 ? 0 : (v > maxv ? maxv : v);
}

extern "C" __global__ void avm_gpu_cuda_inter(
    const unsigned short *src, const short *f, unsigned short *d,
    unsigned short *conv, avm_gpu_cuda_inter_params p) {
  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.w || y >= p.h) return;

  const int maxv = (1 << p.bd) - 1;
  const int ss = p.src_stride;
  const int ds = p.dst_stride;
  const int fb = p.sb - 4;
  const int xq = p.x0 + x * p.x_step;
  const int yq = p.y0 + y * p.y_step;
  const int base_x = xq >> p.sb;
  const int base_y = yq >> p.sb;
  const int fh = ((xq >> fb) & 15) * 8;
  const int fv = p.fvo + ((yq >> fb) & 15) * 8;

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
      sum += (int)f[fh + kx] * (int)src[row * ss + col];
    }
    /* convolve8 clips between the passes; the sr path keeps a 16-bit
     * intermediate rounded by round_0 instead. */
    temp[ky] = sr != 0 ? (sum + (1 << (r0 - 1))) >> r0
                       : inter_clip((sum + 64) >> 7, maxv);
  }

  int vsum = sr != 0 ? vbias : 0;
  for (int ky = 0; ky < 8; ++ky) vsum += (int)f[fv + ky] * temp[ky];
  if (sr == 0) {
    d[y * ds + x] = (unsigned short)inter_clip((vsum + 64) >> 7, maxv);
    return;
  }

  const int bits = 14 - r0 - r1;
  if (p.compound != 0) {
    const int c = ((vsum + (1 << (r1 - 1))) >> r1) & 0xffff;
    const int offset_bits = p.bd + 14 - r0;
    const unsigned cidx = (unsigned)y * (unsigned)p.conv_stride + (unsigned)x;
    if (p.do_average == 0) {
      conv[cidx] = (unsigned short)c;
      return;
    }
    int tmp = (int)conv[cidx];
    if (p.uneven != 0) {
      tmp = (tmp * p.fwd + c * p.bck) >> 4; /* DIST_PRECISION_BITS */
    } else {
      tmp = (tmp + c) >> 1;
    }
    tmp -= (1 << (offset_bits - r1)) + (1 << (offset_bits - r1 - 1));
    if (bits > 0) tmp = (tmp + (1 << (bits - 1))) >> bits;
    d[y * ds + x] = (unsigned short)inter_clip(tmp, maxv);
    return;
  }

  int res = ((vsum + (1 << (r1 - 1))) >> r1) -
            ((1 << (p.bd + 14 - r0 - r1)) + (1 << (p.bd + 13 - r0 - r1)));
  if (bits > 0) {
    const int rb = 1 << (bits - 1);
    res = res < 0 ? -((-res + rb) >> bits) : ((res + rb) >> bits);
  }
  d[y * ds + x] = (unsigned short)inter_clip(res, maxv);
}
