/* CCSO (cross-component sample offset) block pass, one thread per sample.
 *
 * Mirrors av2/common/ccso.c ccso_filter_block_hbd_wo_buf_c(): the
 * cal_filter_support() quantisation, the band extraction (src_y >> shift_bits
 * or a single band), the (band << 4) + (cls0 << 2) + cls1 LUT index and the
 * offset add clamped to [0, max_val].
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_ccso_params {
  int src_stride;
  int dst_stride;
  int x0;
  int y0;
  int blk_w;
  int blk_h;
  int pic_w;
  int pic_h;
  int hscale;
  int vscale;
  int thr;
  int neg_thr;
  int off0;
  int off1;
  int max_val;
  int single_band;
  int shift_bits;
  int edge_clf;
  int bo_only;
} avm_gpu_cuda_ccso_params;

extern "C" __global__ void avm_gpu_cuda_ccso(
    const unsigned short *src_y, unsigned short *dst, const int *off,
    avm_gpu_cuda_ccso_params p) {
  const int xs = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int ys = (int)(blockIdx.y * blockDim.y + threadIdx.y);

  const int y_end = min(p.pic_h - p.y0, p.blk_h);
  const int x_end = min(p.pic_w - p.x0, p.blk_w);
  if (xs >= x_end || ys >= y_end) return;

  /* The C helper gets row-window pointers; here the buffers are whole planes,
   * so the block origin is folded into both indices. */
  const int x_pos = p.x0 + xs;
  const int row = p.y0 + ys;
  const unsigned src_idx =
      (unsigned)(row << p.vscale) * (unsigned)p.src_stride +
      (unsigned)(x_pos << p.hscale);
  const unsigned dst_idx = (unsigned)row * (unsigned)p.dst_stride +
                           (unsigned)x_pos;

  const int base = (int)src_y[src_idx];
  int cls0 = 0, cls1 = 0;
  if (p.bo_only == 0) {
    for (int k = 0; k < 2; k++) {
      const int d = (int)src_y[src_idx + (k == 0 ? p.off0 : p.off1)] - base;
      int idx;
      if (p.edge_clf == 0) {
        idx = d > p.thr ? 2 : (d < p.neg_thr ? 0 : 1);
      } else {
        idx = d < p.neg_thr ? 0 : 1;
      }
      if (k == 0) cls0 = idx; else cls1 = idx;
    }
  }

  const int band_num = p.single_band != 0 ? 0 : base >> p.shift_bits;
  const int lut_idx = (band_num << 4) + (cls0 << 2) + cls1;
  int v = off[lut_idx] + (int)dst[dst_idx];
  if (v < 0) v = 0;
  if (v > p.max_val) v = p.max_val;
  dst[dst_idx] = (unsigned short)v;
}
