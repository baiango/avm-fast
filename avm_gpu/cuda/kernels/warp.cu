/* Warped (affine) prediction, three kernels mirroring av2/common/
 * warped_motion.c for the single-reference case:
 *
 *   avm_gpu_cuda_warp          8x8 blocks, av2_highbd_warp_affine_c(): 15x8
 *                              horizontal pass with av2_warped_filter, 8x8
 *                              vertical pass, clip_pixel_highbd(sum - (1 <<
 *                              (bd-1)) - (1 << bd))
 *   avm_gpu_cuda_warp_ext      4x4 chunks, av2_ext_highbd_warp_affine_c():
 *                              6-tap av2_ext_warped_filter, 7x4 + 4x4 passes,
 *                              reads clamped to the warp boundary box
 *   avm_gpu_cuda_warp_scaled   4x4 chunks over a resized reference,
 *                              av2_ext_highbd_warp_affine_scaled_c(): the
 *                              corner is rescaled into the reference frame and
 *                              the passes walk x/y with the sub-pel steps
 *
 * The Vulkan kernels emulate 64-bit products with imulExtended because MoltenVK
 * has no shaderInt64; CUDA has native 64-bit integers, so the same arithmetic is
 * written directly. Compound output (conv buffer, plain or uneven average) is
 * carried by all three, as in the reference's is_compound path.
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_warp_params {
  int width, height, stride;
  int p_col, p_row, p_width, p_height, p_stride;
  int bd, round_0;
  int m0, m1, m2, m3, m4, m5;
  int alpha, beta, gamma, delta;
  int ss_x, ss_y, round_1;
  int compound, do_average, conv_stride, uneven, fwd, bck;
  int use_box;
  int x_scale_fp, y_scale_fp, x_step_qn, y_step_qn;
} avm_gpu_cuda_warp_params;

#define FILTER_BITS 7
#define WARPEDMODEL_PREC_BITS 16
#define WARPEDDIFF_PREC_BITS (WARPEDMODEL_PREC_BITS - 6)
#define WARPEDPIXEL_PREC_SHIFTS 64
#define EXT_WARP_ROUND_BITS (WARPEDMODEL_PREC_BITS - 6)
#define EXT_WARP_TAPS 6
#define EXT_WARP_STORAGE_TAPS 8
#define MAX_WARP_BD_SIZE 32
#define WARP_PARAM_REDUCE_BITS 6
#define REF_SCALE_SHIFT 14

__device__ __forceinline__ int warp_clamp(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

/* The compound tail shared by the three kernels: write the high-precision
 * buffer (first reference) or average it with this sum (second). */
__device__ __forceinline__ void warp_compound_out(
    unsigned short *pred, unsigned short *conv, unsigned int idx,
    unsigned int cidx, int sum, int maxv, int bd, const avm_gpu_cuda_warp_params *p) {
  if (p->compound != 0) {
    if (p->do_average == 0) {
      conv[cidx] = (unsigned short)(sum & 0xffff);
    } else {
      const int offset_bits = bd + 2 * FILTER_BITS - p->round_0;
      const int round_bits = 2 * FILTER_BITS - p->round_0 - p->round_1;
      int tmp = (int)conv[cidx];
      tmp = p->uneven != 0 ? (tmp * p->fwd + sum * p->bck) >> 4
                           : (tmp + sum) >> 1;
      tmp -= (1 << (offset_bits - p->round_1)) +
             (1 << (offset_bits - p->round_1 - 1));
      tmp = (tmp + (1 << (round_bits - 1))) >> round_bits;
      pred[idx] = (unsigned short)(tmp < 0 ? 0 : (tmp > maxv ? maxv : tmp));
    }
  } else {
    const int v = sum - (1 << (bd - 1)) - (1 << bd);
    pred[idx] = (unsigned short)(v < 0 ? 0 : (v > maxv ? maxv : v));
  }
}

extern "C" __global__ void avm_gpu_cuda_warp(
    const unsigned short *ref, unsigned short *pred, const int *wf,
    unsigned short *conv, avm_gpu_cuda_warp_params p) {
  const int i0 = p.p_row + (int)blockIdx.y * 8;
  const int j0 = p.p_col + (int)blockIdx.x * 8;

  const int bd = p.bd;
  const int reduce_bits_horiz = p.round_0;
  const int reduce_bits_vert =
      p.compound != 0 ? p.round_1 : 2 * FILTER_BITS - reduce_bits_horiz;
  const int offset_bits_horiz = bd + FILTER_BITS - 1;
  const int offset_bits_vert = bd + 2 * FILTER_BITS - reduce_bits_horiz;

  /* Block centre projected through the affine matrix, in luma coordinates for
   * chroma planes, then shifted back down. */
  const int src_x = (j0 + 4) << p.ss_x;
  const int src_y = (i0 + 4) << p.ss_y;
  long long x64 = (long long)p.m2 * src_x + (long long)p.m3 * src_y + p.m0;
  long long y64 = (long long)p.m4 * src_x + (long long)p.m5 * src_y + p.m1;
  x64 >>= p.ss_x;
  y64 >>= p.ss_y;

  int ix4 = (int)(x64 >> 16);
  int sx4 = (int)(x64 & 0xffff);
  int iy4 = (int)(y64 >> 16);
  int sy4 = (int)(y64 & 0xffff);

  sx4 += p.alpha * (-4) + p.beta * (-4);
  sy4 += p.gamma * (-4) + p.delta * (-4);
  sx4 &= ~((1 << WARP_PARAM_REDUCE_BITS) - 1);
  sy4 &= ~((1 << WARP_PARAM_REDUCE_BITS) - 1);

  int tmp[15 * 8];

  /* Horizontal pass. */
  for (int k = -7; k < 8; ++k) {
    const int iy = warp_clamp(iy4 + k, 0, p.height - 1);
    int sx = sx4 + p.beta * (k + 4);
    for (int l = -4; l < 4; ++l) {
      const int ix = ix4 + l - 3;
      const int offs = ((sx + (1 << (WARPEDDIFF_PREC_BITS - 1))) >>
                        WARPEDDIFF_PREC_BITS) +
                       3 * WARPEDPIXEL_PREC_SHIFTS;
      int sum = 1 << offset_bits_horiz;
      for (int m = 0; m < 8; ++m) {
        const int sample_x = warp_clamp(ix + m, 0, p.width - 1);
        sum += (int)ref[iy * p.stride + sample_x] * wf[offs * 8 + m];
      }
      tmp[(k + 7) * 8 + (l + 4)] =
          (sum + (1 << (reduce_bits_horiz - 1))) >> reduce_bits_horiz;
      sx += p.alpha;
    }
  }

  /* Vertical pass. */
  const int k_lim = min(4, p.p_row + p.p_height - i0 - 4);
  const int l_lim = min(4, p.p_col + p.p_width - j0 - 4);
  const int maxv = (1 << bd) - 1;
  for (int k = -4; k < k_lim; ++k) {
    int sy = sy4 + p.delta * (k + 4);
    for (int l = -4; l < l_lim; ++l) {
      const int offs = ((sy + (1 << (WARPEDDIFF_PREC_BITS - 1))) >>
                        WARPEDDIFF_PREC_BITS) +
                       3 * WARPEDPIXEL_PREC_SHIFTS;
      int sum = 1 << offset_bits_vert;
      for (int m = 0; m < 8; ++m) {
        sum += tmp[(k + m + 4) * 8 + (l + 4)] * wf[offs * 8 + m];
      }
      sum = (sum + (1 << (reduce_bits_vert - 1))) >> reduce_bits_vert;
      const int ph = i0 - p.p_row + k + 4;
      const int pw = j0 - p.p_col + l + 4;
      warp_compound_out(pred, conv, (unsigned)(ph * p.p_stride + pw),
                        (unsigned)(ph * p.conv_stride + pw), sum, maxv, bd, &p);
      sy += p.gamma;
    }
  }
}

extern "C" __global__ void avm_gpu_cuda_warp_ext(
    const unsigned short *ref, unsigned short *pred, const int *wf,
    unsigned short *conv, const int *box, avm_gpu_cuda_warp_params p) {
  const int i0 = p.p_row + (int)blockIdx.y * 4;
  const int j0 = p.p_col + (int)blockIdx.x * 4;

  const int bd = p.bd;
  const int reduce_bits_horiz = p.round_0;
  const int reduce_bits_vert =
      p.compound != 0 ? p.round_1 : 2 * FILTER_BITS - reduce_bits_horiz;
  const int offset_bits_horiz = bd + FILTER_BITS - 1;
  const int offset_bits_vert = bd + 2 * FILTER_BITS - reduce_bits_horiz;

  const int src_x = (j0 + 2) << p.ss_x;
  const int src_y = (i0 + 2) << p.ss_y;
  long long x64 = (long long)p.m2 * src_x + (long long)p.m3 * src_y + p.m0;
  long long y64 = (long long)p.m4 * src_x + (long long)p.m5 * src_y + p.m1;
  x64 >>= p.ss_x;
  y64 >>= p.ss_y;

  const int ix4 = (int)(x64 >> 16);
  const int sx4 = (int)(x64 & 0xffff);
  const int iy4 = (int)(y64 >> 16);
  const int sy4 = (int)(y64 & 0xffff);

  /* av2_ext_highbd_warp_affine_c() clamps every read to the chunk's boundary
   * box; without one it clamps to the reference frame. */
  const int x_loc = j0 - p.p_col;
  const int y_loc = i0 - p.p_row;
  int left, right, top, bottom;
  if (p.use_box != 0) {
    const int bi = (x_loc >> 3) + ((y_loc >> 3) * MAX_WARP_BD_SIZE);
    left = box[bi * 4 + 0];
    right = box[bi * 4 + 1] - 1;
    top = box[bi * 4 + 2];
    bottom = box[bi * 4 + 3] - 1;
  } else {
    left = 0;
    right = p.width - 1;
    top = 0;
    bottom = p.height - 1;
  }

  const int offs_x =
      (sx4 + (1 << (EXT_WARP_ROUND_BITS - 1))) >> EXT_WARP_ROUND_BITS;
  const int offs_y =
      (sy4 + (1 << (WARPEDDIFF_PREC_BITS - 1))) >> WARPEDDIFF_PREC_BITS;

  int im_block[9 * 4]; /* (4 + EXT_WARP_TAPS - 1) rows, as in the C buffer */

  for (int k = -4; k < 5; ++k) {
    const int iy = warp_clamp(iy4 + k, top, bottom);
    for (int l = -2; l < 2; ++l) {
      const int ix = ix4 + l - 2;
      int sum = 1 << offset_bits_horiz;
      for (int m = 0; m < EXT_WARP_TAPS; ++m) {
        const int sample_x = warp_clamp(ix + m, left, right);
        sum += (int)ref[iy * p.stride + sample_x] *
               wf[offs_x * EXT_WARP_STORAGE_TAPS + m];
      }
      im_block[(k + 4) * 4 + (l + 2)] =
          (sum + (1 << (reduce_bits_horiz - 1))) >> reduce_bits_horiz;
    }
  }

  const int k_lim = min(2, p.p_row + p.p_height - i0 - 2);
  const int l_lim = min(2, p.p_col + p.p_width - j0 - 2);
  const int maxv = (1 << bd) - 1;
  for (int k = -2; k < k_lim; ++k) {
    for (int l = -2; l < l_lim; ++l) {
      int sum = 1 << offset_bits_vert;
      for (int m = 0; m < EXT_WARP_TAPS; ++m) {
        sum += im_block[(k + m + 2) * 4 + (l + 2)] *
               wf[offs_y * EXT_WARP_STORAGE_TAPS + m];
      }
      sum = (sum + (1 << (reduce_bits_vert - 1))) >> reduce_bits_vert;
      const int ph = i0 - p.p_row + k + 2;
      const int pw = j0 - p.p_col + l + 2;
      warp_compound_out(pred, conv, (unsigned)(ph * p.p_stride + pw),
                        (unsigned)(ph * p.conv_stride + pw), sum, maxv, bd, &p);
    }
  }
}

/* ROUND_POWER_OF_TWO_SIGNED_64(v, REF_SCALE_SHIFT), round half away from zero. */
__device__ __forceinline__ long long warp_round_shift64(long long v) {
  if (v < 0) {
    v = -v;
    v = (v + (1LL << (REF_SCALE_SHIFT - 1))) >> REF_SCALE_SHIFT;
    return -v;
  }
  return (v + (1LL << (REF_SCALE_SHIFT - 1))) >> REF_SCALE_SHIFT;
}

extern "C" __global__ void avm_gpu_cuda_warp_scaled(
    const unsigned short *ref, unsigned short *pred, const int *wf,
    unsigned short *conv, const int *box, avm_gpu_cuda_warp_params p) {
  const int i0 = p.p_row + (int)blockIdx.y * 4;
  const int j0 = p.p_col + (int)blockIdx.x * 4;

  const int bd = p.bd;
  const int reduce_bits_horiz = p.round_0;
  const int reduce_bits_vert =
      p.compound != 0 ? p.round_1 : 2 * FILTER_BITS - reduce_bits_horiz;
  const int offset_bits_horiz = bd + FILTER_BITS - 1;
  const int offset_bits_vert = bd + 2 * FILTER_BITS - reduce_bits_horiz;

  /* The chunk's warp boundary box (x1/y1 exclusive). */
  const int x_loc = j0 - p.p_col;
  const int y_loc = i0 - p.p_row;
  const int bi = (x_loc >> 3) + ((y_loc >> 3) * MAX_WARP_BD_SIZE);
  const int left = box[bi * 4 + 0];
  const int right = box[bi * 4 + 1] - 1;
  const int top = box[bi * 4 + 2];
  const int bottom = box[bi * 4 + 3] - 1;

  const int src_x = (j0 + 2) << p.ss_x;
  const int src_y = (i0 + 2) << p.ss_y;
  long long x64 = (long long)p.m2 * src_x + (long long)p.m3 * src_y + p.m0;
  long long y64 = (long long)p.m4 * src_x + (long long)p.m5 * src_y + p.m1;
  x64 >>= p.ss_x;
  y64 >>= p.ss_y;

  /* Top-left corner of the chunk: the projection is the chunk centre. */
  x64 -= 2LL << WARPEDMODEL_PREC_BITS;
  y64 -= 2LL << WARPEDMODEL_PREC_BITS;

  /* Rescale into the reference frame (16-bit sub-pel precision). */
  x64 = warp_round_shift64(x64 * p.x_scale_fp);
  y64 = warp_round_shift64(y64 * p.y_scale_fp);

  const int ix4 = (int)(x64 >> 16);
  const int sx4 = (int)(x64 & 0xffff);
  const int iy4 = (int)(y64 >> 16);
  const int subpel_y_qn = (int)(y64 & 0xffff);

  const int x_step_qn = p.x_step_qn;
  const int y_step_qn = p.y_step_qn;

  const int im_h =
      (((3 * y_step_qn + subpel_y_qn) >> WARPEDMODEL_PREC_BITS) + EXT_WARP_TAPS);
  const int init_y = iy4 - 2; /* fo_vert = taps_half - 1 */

  int im_block[(2 * 4 + EXT_WARP_TAPS) * 4];
  for (int y = 0; y < im_h; ++y) {
    const int iy = warp_clamp(init_y + y, top, bottom);
    for (int x = 0; x < 4; ++x) {
      const int x_qn = sx4 + x * x_step_qn;
      const int ix = ix4 + (x_qn >> WARPEDMODEL_PREC_BITS);
      const int offs_x = ((x_qn & 0xffff) + (1 << (EXT_WARP_ROUND_BITS - 1))) >>
                         EXT_WARP_ROUND_BITS;
      int sum = 1 << offset_bits_horiz;
      for (int m = 0; m < EXT_WARP_TAPS; ++m) {
        const int sample_x = warp_clamp(ix - 2 + m, left, right);
        sum += (int)ref[iy * p.stride + sample_x] *
               wf[offs_x * EXT_WARP_STORAGE_TAPS + m];
      }
      im_block[y * 4 + x] =
          (sum + (1 << (reduce_bits_horiz - 1))) >> reduce_bits_horiz;
    }
  }

  const int ncols = min(4, p.p_col + p.p_width - j0);
  const int nrows = min(4, p.p_row + p.p_height - i0);
  const int maxv = (1 << bd) - 1;
  for (int x = 0; x < ncols; ++x) {
    for (int y = 0; y < nrows; ++y) {
      const int y_qn = subpel_y_qn + y * y_step_qn;
      const int row0 = y_qn >> WARPEDMODEL_PREC_BITS;
      const int offs_y = ((y_qn & 0xffff) + (1 << (EXT_WARP_ROUND_BITS - 1))) >>
                         EXT_WARP_ROUND_BITS;
      int sum = 1 << offset_bits_vert;
      for (int m = 0; m < EXT_WARP_TAPS; ++m) {
        sum += im_block[(row0 + m) * 4 + x] * wf[offs_y * EXT_WARP_STORAGE_TAPS + m];
      }
      sum = (sum + (1 << (reduce_bits_vert - 1))) >> reduce_bits_vert;
      const int ph = i0 - p.p_row + y;
      const int pw = j0 - p.p_col + x;
      warp_compound_out(pred, conv, (unsigned)(ph * p.p_stride + pw),
                        (unsigned)(ph * p.conv_stride + pw), sum, maxv, bd, &p);
    }
  }
}
