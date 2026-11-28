/* Compound blending, one thread per output pixel.
 *
 * mode 0: avm_dsp/blend_a64_mask.c avm_highbd_blend_a64_mask_c()
 *           m = mask (optionally averaged from 2x2, 1x2 or 2x1 samples)
 *           dst = ROUND_POWER_OF_TWO(m * src0 + (64 - m) * src1, 6)
 * mode 1: avm_highbd_blend_a64_d16_mask_c() (the decoder's masked compound)
 *           res = (m * src0 + (64 - m) * src1) >> 6, minus round_offset,
 *           ROUND_POWER_OF_TWO(res, round_bits), negative to zero, saturate.
 *
 * The CWP weighted average (avm_highbd_cwp_c) is a second kernel below.
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_blend_params {
  int s0_stride;
  int s1_stride;
  int dst_stride;
  int mask_stride;
  int w;
  int h;
  int subw;
  int subh;
  int bd;
  int mode; /* 0 = A64 blend, 1 = d16 masked compound */
  int round_offset;
  int round_bits;
} avm_gpu_cuda_blend_params;

typedef struct avm_gpu_cuda_cwp_params {
  int pred_stride;
  int ref_stride;
  int out_stride;
  int w;
  int h;
  int fwd_offset;
  int bck_offset;
} avm_gpu_cuda_cwp_params;

extern "C" __global__ void avm_gpu_cuda_blend(
    const unsigned short *s0, const unsigned short *s1,
    const unsigned short *mk, unsigned short *d, avm_gpu_cuda_blend_params p) {
  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.w || y >= p.h) return;

  const int ms = p.mask_stride;
#define AT(i) ((int)mk[(i)])
  int m;
  if (p.subw == 0 && p.subh == 0) {
    m = AT(y * ms + x);
  } else if (p.subw == 1 && p.subh == 1) {
    m = (AT((2 * y) * ms + 2 * x) + AT((2 * y + 1) * ms + 2 * x) +
         AT((2 * y) * ms + 2 * x + 1) + AT((2 * y + 1) * ms + 2 * x + 1) + 2) >>
        2;
  } else if (p.subw == 1) {
    m = (AT(y * ms + 2 * x) + AT(y * ms + 2 * x + 1) + 1) >> 1;
  } else {
    m = (AT((2 * y) * ms + x) + AT((2 * y + 1) * ms + x) + 1) >> 1;
  }
#undef AT
  const int a = (int)s0[y * p.s0_stride + x];
  const int b = (int)s1[y * p.s1_stride + x];
  const unsigned idx = (unsigned)(y * p.dst_stride + x);
  /* AVM_BLEND_A64: mask 64 means src0, mask 0 means src1. */
  const int blended = m * a + (64 - m) * b;

  if (p.mode == 0) {
    d[idx] = (unsigned short)((blended + 32) >> 6);
    return;
  }
  const int res = (blended >> 6) - p.round_offset;
  const int rb = p.round_bits;
  int rounded = (res + (1 << (rb - 1))) >> rb;
  if (rounded < 0) rounded = 0;
  const int sat = (1 << p.bd) - 1;
  d[idx] = (unsigned short)(rounded > sat ? sat : rounded);
}

extern "C" __global__ void avm_gpu_cuda_cwp(const unsigned short *pred,
                                            const unsigned short *ref,
                                            unsigned short *out,
                                            avm_gpu_cuda_cwp_params p) {
  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.w || y >= p.h) return;

  const int pr = (int)pred[y * p.pred_stride + x];
  const int rf = (int)ref[y * p.ref_stride + x];
  const int tmp = (pr * p.bck_offset + rf * p.fwd_offset + 8) >> 4;
  out[y * p.out_stride + x] = (unsigned short)((unsigned)tmp & 0xffffu);
}
