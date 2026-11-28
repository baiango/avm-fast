/* Intra prediction, in two kernels:
 *
 *   avm_gpu_cuda_intra      DC / V / H / DC_LEFT / DC_TOP / DC_128 / SMOOTH /
 *                           SMOOTH_V / SMOOTH_H / PAETH, one thread per row,
 *                           mirroring avm_dsp/intrapred.c
 *   avm_gpu_cuda_intra_dir  directional zones 1-3, one thread per pixel,
 *                           mirroring av2_highbd_dr_prediction_z{1,2,3}_c()
 *
 * Edge samples arrive already clamped and availability-filtered, with a
 * 4-sample guard before the top-left, exactly as the Vulkan kernels take them.
 */

#include <cuda_runtime.h>

#define INTRA_EDGE_PAD 4
#define MODE_DC 0
#define MODE_V 1
#define MODE_H 2
#define MODE_DC_LEFT 3
#define MODE_DC_TOP 4
#define MODE_DC_128 5
#define MODE_SMOOTH 6
#define MODE_SMOOTH_V 7
#define MODE_SMOOTH_H 8
#define MODE_PAETH 9

typedef struct avm_gpu_cuda_intra_params {
  int bw;
  int bh;
  int mode;
  int bd;
  int stride;
  int tl; /* top-left sample, used by PAETH */
} avm_gpu_cuda_intra_params;

typedef struct avm_gpu_cuda_intra_dir_params {
  int bw;
  int bh;
  int dx;
  int dy;
  int mrl;
  int stride;
  int mode; /* 1 = z1, 2 = z2, 3 = z3 */
} avm_gpu_cuda_intra_dir_params;

__device__ __forceinline__ int intra_log2(int v) {
  int r = 0;
  while ((1 << r) < v) ++r;
  return r;
}

__device__ __forceinline__ int intra_div_round(int value, int bits) {
  return (value + (1 << (bits - 1))) >> bits;
}

__device__ __forceinline__ int intra_paeth(int left, int top, int tl) {
  const int base = top + left - tl;
  const int p_left = abs(base - left);
  const int p_top = abs(base - top);
  const int p_tl = abs(base - tl);
  return (p_left <= p_top && p_left <= p_tl) ? left
         : (p_top <= p_tl)                   ? top
                                             : tl;
}

extern "C" __global__ void avm_gpu_cuda_intra(const unsigned short *a,
                                              const unsigned short *l,
                                              unsigned short *d,
                                              avm_gpu_cuda_intra_params p) {
  const int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= p.bh) return;

  unsigned int dc = 0;
  if (p.mode == MODE_DC) {
    unsigned int sum = 0;
    for (int i = 0; i < p.bw; i++) sum += a[i];
    for (int i = 0; i < p.bh; i++) sum += l[i];
    const unsigned int count = (unsigned int)(p.bw + p.bh);
    dc = (sum + (count >> 1u)) / count;
  } else if (p.mode == MODE_DC_LEFT) {
    unsigned int sum = 0;
    for (int i = 0; i < p.bh; i++) sum += l[i];
    dc = (sum + ((unsigned)p.bh >> 1u)) / (unsigned)p.bh;
  } else if (p.mode == MODE_DC_TOP) {
    unsigned int sum = 0;
    for (int i = 0; i < p.bw; i++) sum += a[i];
    dc = (sum + ((unsigned)p.bw >> 1u)) / (unsigned)p.bw;
  } else if (p.mode == MODE_DC_128) {
    dc = 128u << (unsigned)(p.bd - 8);
  }

  if (p.mode == MODE_SMOOTH || p.mode == MODE_SMOOTH_V ||
      p.mode == MODE_SMOOTH_H) {
    const int bl = (int)l[p.bh];
    const int tr = (int)a[p.bw];
    const int scale = (intra_log2(p.bh) - 2 + intra_log2(p.bw) - 2 + 2) >> 2;
    const int r = row;
    const int s_top = 32 >> min(intra_log2(64), (r << 1) >> scale);
    const int lr = (int)l[r];
    const int blend_bits = intra_log2(32) + 1;
    for (int c = 0; c < p.bw; c++) {
      int v;
      if (p.mode == MODE_SMOOTH_V) {
        const int predv = bl + intra_div_round(((int)a[c] - bl) * (p.bh - 1 - r),
                                               intra_log2(p.bh));
        v = predv + intra_div_round(((int)a[c] - predv) * s_top, blend_bits);
      } else if (p.mode == MODE_SMOOTH_H) {
        const int s_left = 32 >> min(intra_log2(64), (c << 1) >> scale);
        const int predh = tr + intra_div_round((lr - tr) * (p.bw - 1 - c),
                                               intra_log2(p.bw));
        v = predh + intra_div_round((lr - predh) * s_left, blend_bits);
      } else {
        const int s_left = 32 >> min(intra_log2(64), (c << 1) >> scale);
        int predv = bl + intra_div_round(((int)a[c] - bl) * (p.bh - 1 - r),
                                         intra_log2(p.bh));
        int predh = tr + intra_div_round((lr - tr) * (p.bw - 1 - c),
                                         intra_log2(p.bw));
        predv = predv + intra_div_round(((int)a[c] - predv) * s_top, blend_bits);
        predh = predh + intra_div_round((lr - predh) * s_left, blend_bits);
        v = intra_div_round(predv + predh, 1);
      }
      d[row * p.stride + c] = (unsigned short)v;
    }
    return;
  }

  if (p.mode == MODE_PAETH) {
    for (int x = 0; x < p.bw; x++) {
      d[row * p.stride + x] =
          (unsigned short)intra_paeth((int)l[row], (int)a[x], p.tl);
    }
    return;
  }

  for (int x = 0; x < p.bw; x++) {
    unsigned int v;
    if (p.mode == MODE_V) {
      v = a[x];
    } else if (p.mode == MODE_H) {
      v = l[row];
    } else {
      v = dc;
    }
    d[row * p.stride + x] = (unsigned short)v;
  }
}

extern "C" __global__ void avm_gpu_cuda_intra_dir(
    const unsigned short *a, const unsigned short *l, unsigned short *d,
    avm_gpu_cuda_intra_dir_params p) {
  const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int r = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (c >= p.bw || r >= p.bh) return;

#define AB(i) ((int)a[(i) + INTRA_EDGE_PAD])
#define LF(i) ((int)l[(i) + INTRA_EDGE_PAD])
  const int max_base = p.bw + p.bh - 1 + (p.mrl << 1);
  unsigned short val;

  if (p.mode == 1) {
    const int x = p.dx * (1 + p.mrl + r);
    const int base = x >> 6;
    const int shift = (x & 0x3F) >> 1;
    const int b = base + c;
    if (b >= max_base) {
      val = (unsigned short)AB(max_base);
    } else {
      val = (unsigned short)((AB(b) * (32 - shift) + AB(b + 1) * shift + 16) >> 5);
    }
  } else if (p.mode == 3) {
    const int y = p.dy * (1 + p.mrl + c);
    const int base = y >> 6;
    const int shift = (y & 0x3F) >> 1;
    const int b = base + r;
    if (b >= max_base) {
      val = (unsigned short)LF(max_base);
    } else {
      val = (unsigned short)((LF(b) * (32 - shift) + LF(b + 1) * shift + 16) >> 5);
    }
  } else {
    const int min_base = -1 - p.mrl;
    const int y = r + 1;
    const int x = (c << 6) - (y + p.mrl) * p.dx;
    const int base_x = x >> 6;
    if (base_x >= min_base) {
      const int shift = (x & 0x3F) >> 1;
      val = (unsigned short)((AB(base_x) * (32 - shift) + AB(base_x + 1) * shift +
                              16) >>
                             5);
    } else {
      const int yy = (r << 6) - (c + 1 + p.mrl) * p.dy;
      const int base_y = yy >> 6;
      const int shift = (yy & 0x3F) >> 1;
      val = (unsigned short)((LF(base_y) * (32 - shift) + LF(base_y + 1) * shift +
                              16) >>
                             5);
    }
  }

  d[r * p.stride + c] = val;
#undef AB
#undef LF
}
