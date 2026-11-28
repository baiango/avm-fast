/* CDEF, one thread per output pixel.
 *
 * Mirrors av2/common/cdef_block.c cdef_filter_block_internal() and the four
 * av2_cdef_filter_16_{0,1,2,3}_c wrappers: constrain() with its damping shift,
 * the primary/secondary tap tables, the CDEF_VERY_LARGE min/max handling and
 * the final clamp when both stages are enabled. The direction offsets are
 * literal cases rather than a table lookup, the shape the Vulkan kernel settled
 * on after NVIDIA's compiler returned (0, 0) for a dynamically indexed const
 * array.
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_cdef_params {
  int stride; /* CDEF_BSTRIDE layout of the input buffer */
  int i0;     /* block origin row in the buffer */
  int j0;     /* block origin column */
  int w;
  int h;
  int dir;
  int pri_strength;
  int sec_strength;
  int pri_damping;
  int sec_damping;
  int coeff_shift;
  int enable_pri;
  int enable_sec;
  int very_large;
  int dstride;
} avm_gpu_cuda_cdef_params;

__device__ __forceinline__ int cdef_msb(int v) {
  int r = 0;
  while (v > 1) {
    v >>= 1;
    ++r;
  }
  return r;
}

__device__ __forceinline__ int cdef_constrain(int diff, int threshold,
                                              int damping) {
  if (threshold == 0) return 0;
  const int shift = max(0, damping - cdef_msb(threshold));
  const int ad = abs(diff);
  const int mag = min(ad, max(0, threshold - (ad >> shift)));
  return diff < 0 ? -mag : mag;
}

/* av2_cdef_directions[dir][k] as (row, column). */
__device__ __forceinline__ void cdef_dir_offset(int d, int k, int *dr, int *dc) {
  int r, c;
  switch (d) {
    case 0: r = k == 0 ? -1 : -2; c = k == 0 ? 1 : 2; break;
    case 1: r = k == 0 ? 0 : -1; c = k == 0 ? 1 : 2; break;
    case 2: r = 0; c = k == 0 ? 1 : 2; break;
    case 3: r = k == 0 ? 0 : 1; c = k == 0 ? 1 : 2; break;
    case 4: r = k == 0 ? 1 : 2; c = k == 0 ? 1 : 2; break;
    case 5: r = k == 0 ? 1 : 2; c = k == 0 ? 0 : 1; break;
    case 6: r = k == 0 ? 1 : 2; c = 0; break;
    default: r = k == 0 ? 1 : 2; c = k == 0 ? 0 : -1; break;
  }
  *dr = r;
  *dc = c;
}

/* av2_cdef_pri_taps[(pri_strength >> coeff_shift) & 1][k]. */
__device__ __forceinline__ int cdef_pri_tap(int sel, int k) {
  return sel == 0 ? (k == 0 ? 4 : 2) : 3;
}

extern "C" __global__ void avm_gpu_cuda_cdef(
    const unsigned short *in, unsigned short *out,
    avm_gpu_cuda_cdef_params p) {
  const int j = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int i = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (i >= p.h || j >= p.w) return;

#define AT(rr, cc) ((int)in[(p.i0 + (rr)) * p.stride + (p.j0 + (cc))])
  const int x = AT(i, j);
  int vsum = 0;
  int mn = x;
  int mx = x;
  const int tapsel = (p.pri_strength >> p.coeff_shift) & 1;
  const int clipping_required = p.enable_pri && p.enable_sec;

  for (int k = 0; k < 2; ++k) {
    if (p.enable_pri) {
      int dr, dc;
      cdef_dir_offset(p.dir, k, &dr, &dc);
      const int p0 = AT(i + dr, j + dc);
      const int p1 = AT(i - dr, j - dc);
      vsum += cdef_pri_tap(tapsel, k) *
              cdef_constrain(p0 - x, p.pri_strength, p.pri_damping);
      vsum += cdef_pri_tap(tapsel, k) *
              cdef_constrain(p1 - x, p.pri_strength, p.pri_damping);
      if (clipping_required) {
        if (p0 != p.very_large) mx = max(p0, mx);
        if (p1 != p.very_large) mx = max(p1, mx);
        mn = min(p0, mn);
        mn = min(p1, mn);
      }
    }
    if (p.enable_sec) {
      int dr0, dc0, dr1, dc1;
      cdef_dir_offset((p.dir + 2) & 7, k, &dr0, &dc0);
      cdef_dir_offset((p.dir + 6) & 7, k, &dr1, &dc1);
      const int s0 = AT(i + dr0, j + dc0);
      const int s1 = AT(i - dr0, j - dc0);
      const int s2 = AT(i + dr1, j + dc1);
      const int s3 = AT(i - dr1, j - dc1);
      if (clipping_required) {
        if (s0 != p.very_large) mx = max(s0, mx);
        if (s1 != p.very_large) mx = max(s1, mx);
        if (s2 != p.very_large) mx = max(s2, mx);
        if (s3 != p.very_large) mx = max(s3, mx);
        mn = min(s0, mn);
        mn = min(s1, mn);
        mn = min(s2, mn);
        mn = min(s3, mn);
      }
      const int sec_tap = k == 0 ? 2 : 1;
      vsum += sec_tap * cdef_constrain(s0 - x, p.sec_strength, p.sec_damping);
      vsum += sec_tap * cdef_constrain(s1 - x, p.sec_strength, p.sec_damping);
      vsum += sec_tap * cdef_constrain(s2 - x, p.sec_strength, p.sec_damping);
      vsum += sec_tap * cdef_constrain(s3 - x, p.sec_strength, p.sec_damping);
    }
  }

  int y = x + ((8 + vsum - (vsum < 0 ? 1 : 0)) >> 4);
  if (clipping_required) y = min(max(y, mn), mx);
  out[i * p.dstride + j] = (unsigned short)y;
#undef AT
}
