/* PC-Wiener classification, one thread per 4x4 block.
 *
 * Mirrors the classifier half of apply_pc_wiener_highbd() (av2/common/
 * restoration.c): 5x5 box sums of |gradient| in three orientations plus a box
 * sum of the tx-skip flags, the feature normalisers, the qval/tskip LUT, the
 * per-feature thresholds and pc_wiener_lut_to_class_index. The sliding-window
 * accumulator the C keeps over line buffers is evaluated here as the closed
 * form: acc[idx] = S[4*idx] + ... + S[4*idx + 5] over the 6-row window.
 *
 * Everything the C derives from the quantiser (qval/tskip LUT, normalisers,
 * thresholds, class LUT) arrives from the host.
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_pcwcls_params {
  int width;
  int height;
  int stride;
  int lead_rows;
  int lead_cols;
  int tskip_stride;
  int use_tskip;
  int bd;
  int cell_stride;
  int cell_count;
  int prec_feature;
  int thr_shift;
  int origin;
} avm_gpu_cuda_pcwcls_params;

__device__ __forceinline__ int cls_round_signed(int v, int n) {
  const int rnd = 1 << (n - 1);
  return v < 0 ? -((-v + rnd) >> n) : ((v + rnd) >> n);
}

__device__ __forceinline__ int cls_clamp(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

/* Sum of the three directional gradient magnitudes over the 6-row window. */
__device__ void cls_grad_sum(const unsigned short *img,
                             avm_gpu_cuda_pcwcls_params p, int row, int j,
                             int *s1, int *s2, int *s3) {
  const int col = j - 1;
  const int cc = min(col, p.width + 1);
  int g1 = 0, g2 = 0, g3 = 0;
#define AT(rr, ccol) ((int)img[p.origin + (rr) * p.stride + (ccol)])
  for (int u = -1; u <= 4; ++u) {
    const int rr = min(row + u, p.height + 1);
    const int b = 2 * AT(rr, cc);
    g1 += abs(AT(rr - 1, cc) + AT(rr + 1, cc) - b);
    g2 += abs(AT(rr - 1, cc + 1) + AT(rr + 1, cc - 1) - b);
    g3 += abs(AT(rr - 1, cc - 1) + AT(rr + 1, cc + 1) - b);
  }
#undef AT
  *s1 = g1;
  *s2 = g2;
  *s3 = g3;
}

/* Sum of the tx-skip values over the 6-row window of buffer column j. */
__device__ int cls_tsk_sum(const unsigned int *tsk,
                           avm_gpu_cuda_pcwcls_params p, int row, int j) {
  const int col = j - 1;
  const int blk = cls_clamp(col >> 2, 0, (p.width - 1) >> 2);
  int s = 0;
  for (int u = -1; u <= 4; ++u) {
    const int rr = cls_clamp(row + u, 0, p.height - 1);
    s += (int)tsk[(rr >> 2) * p.tskip_stride + blk];
  }
  return s;
}

extern "C" __global__ void avm_gpu_cuda_pcwcls(
    const unsigned short *img, const unsigned int *tsk, const int *qval_lut,
    const int *norm, const int *thr, const unsigned int *cls_lut,
    unsigned int *out_cls, avm_gpu_cuda_pcwcls_params p) {
  const unsigned cell = (unsigned)(blockIdx.x * blockDim.x + threadIdx.x);
  if (cell >= (unsigned)p.cell_count) return;

  const int bx = (int)cell % p.cell_stride;
  const int by = (int)cell / p.cell_stride;
  const int row = by * 4;
  const int idx = bx;
  int a1 = 0, a2 = 0, a3 = 0, at = 0;
  for (int j = 4 * idx; j <= 4 * idx + 5; ++j) {
    int s1, s2, s3;
    cls_grad_sum(img, p, row, j, &s1, &s2, &s3);
    a1 += s1;
    a2 += s2;
    a3 += s3;
    if (p.use_tskip != 0) at += cls_tsk_sum(tsk, p, row, j);
  }

  const int bd_shift = p.bd - 8;
  int f[4];
  f[0] = 0; /* the horizontal feature is never populated (asserted in the C) */
  f[1] = norm[1] * a1;
  f[2] = norm[2] * a2;
  f[3] = norm[3] * a3;
  if (bd_shift > 0) {
    for (int k = 1; k <= 3; ++k) f[k] = cls_round_signed(f[k], bd_shift);
  }
  int tskip_feature = norm[4] * at;
  tskip_feature = cls_clamp(tskip_feature, 0, 255);

  int lut_input = 0;
  for (int k = 0; k < 4; ++k) {
    const int qval =
        cls_round_signed(f[k] + qval_lut[tskip_feature * 4 + k], p.prec_feature);
    const int fv = cls_clamp(qval, 0, 255) >> p.thr_shift;
    lut_input += thr[k] * fv;
  }
  lut_input = cls_clamp(lut_input, 0, 4095);
  out_cls[cell] = cls_lut[lut_input];
}
