/* Generic asymmetric deblock, one thread per call (four samples along the
 * edge), in place on the plane.
 *
 * Mirrors avm_highbd_lpf_{horizontal,vertical}_generic_c() through
 * filt_choice_highbd() and filt_generic_asym_highbd(): the filter width is
 * decided once from the last of the four columns/rows and applied to each of
 * them with the min(filter, filt_neg) / filter pair. Calls in a frame overlap
 * (the filter reaches eight samples each way), so the host runs one call per
 * launch, as the Vulkan seam does.
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_deblock_params {
  int base;      /* index of s[0] */
  int pitch;     /* stride (horizontal) or 1 (vertical) */
  int filt_neg;  /* filt_width_neg */
  int filt_pos;  /* filt_width_pos */
  int q_thresh;
  int side_thresh;
  int bd;
  int ll_neg;
  int ll_pos;
  int count;
  int step; /* 1 (across the edge) or the stride (along it) */
} avm_gpu_cuda_deblock_params;

__device__ __forceinline__ int db_abs(int v) { return v < 0 ? -v : v; }
__device__ __forceinline__ int db_min(int a, int b) { return a < b ? a : b; }

typedef struct db_ctx {
  unsigned short *p;
  avm_gpu_cuda_deblock_params pc;
} db_ctx;

__device__ __forceinline__ int db_s(const db_ctx *c, int idx) {
  return (int)c->p[idx];
}
__device__ __forceinline__ int db_maxv(const db_ctx *c) {
  return (1 << c->pc.bd) - 1;
}
__device__ __forceinline__ int db_clipv(const db_ctx *c, int v) {
  const int m = db_maxv(c);
  return v < 0 ? 0 : (v > m ? m : v);
}
/* ROUND_POWER_OF_TWO with a signed value. */
__device__ __forceinline__ int db_rp2(int v, int n) {
  return (v + (1 << (n - 1))) >> n;
}

#define DF_6_THRESH 4
#define DF_8_THRESH 3 /* avm_dsp/loopfilter.h */
#define FILT_8_THRESH_SHIFT 3
#define DF_Q_THRESH_SHIFT 4

__device__ int db_filt_choice(const db_ctx *c, int sIdx, int tIdx,
                              int maxNeg, int maxPos, int qThresh,
                              int sideThresh) {
  if (qThresh == 0 || sideThresh == 0) return 0;

  const int maxSamplesNeg = maxNeg == 0 ? 0 : maxNeg / 2 - 1;
  const int maxSamplesPos = maxPos / 2 - 1;
  if (maxSamplesPos < 1 || maxSamplesPos < maxSamplesNeg) return 0;

  const int st = c->pc.pitch;
  int mask = 0;
  int sdNeg2, sdPos1, sdNeg1, sdZero;

  sdNeg2 = db_abs(db_s(c, sIdx - 3 * st) - (db_s(c, sIdx - 2 * st) << 1) +
                  db_s(c, sIdx - st));
  sdPos1 = db_abs(db_s(c, sIdx) - (db_s(c, sIdx + st) << 1) +
                  db_s(c, sIdx + 2 * st));

  sdNeg2 += db_abs(db_s(c, tIdx - 3 * st) - (db_s(c, tIdx - 2 * st) << 1) +
                   db_s(c, tIdx - st));
  sdNeg2 = (sdNeg2 + 1) >> 1;

  sdPos1 += db_abs(db_s(c, tIdx) - (db_s(c, tIdx + st) << 1) +
                   db_s(c, tIdx + 2 * st));
  sdPos1 = (sdPos1 + 1) >> 1;

  if (sdNeg2 > sideThresh || sdPos1 > sideThresh) mask = -1;
  if (mask != 0) return 0;

  if (maxSamplesPos == 1) return 1;

  /* 2-sample test */
  const int sideThresh2 = sideThresh >> 2;
  if (sdNeg2 > sideThresh2 || sdPos1 > sideThresh2) mask = -1;

  sdNeg1 = db_abs(db_s(c, sIdx - 2 * st) - (db_s(c, sIdx - st) << 1) +
                  db_s(c, sIdx));
  sdNeg1 += db_abs(db_s(c, tIdx - 2 * st) - (db_s(c, tIdx - st) << 1) +
                   db_s(c, tIdx));
  sdNeg1 = (sdNeg1 + 1) >> 1;

  sdZero = db_abs(db_s(c, sIdx - st) - (db_s(c, sIdx) << 1) +
                  db_s(c, sIdx + st));
  sdZero += db_abs(db_s(c, tIdx - st) - (db_s(c, tIdx) << 1) +
                   db_s(c, tIdx + st));
  sdZero = (sdZero + 1) >> 1;

  if ((sdNeg1 + sdZero) > qThresh * DF_6_THRESH) mask = -1;
  if (mask != 0) return 1;

  /* 3-sample test */
  const int sideThresh3 = sideThresh >> FILT_8_THRESH_SHIFT;
  if (sdNeg2 > sideThresh3 || sdPos1 > sideThresh3) mask = -1;
  if ((sdNeg1 + sdZero) > qThresh * DF_8_THRESH) mask = -1;

  int endDir = (sideThresh * 3) >> 4;

  if (maxSamplesNeg > 2) {
    const int d = (db_abs((db_s(c, sIdx - st) - db_s(c, sIdx - 4 * st)) -
                          3 * (db_s(c, sIdx - st) - db_s(c, sIdx - 2 * st))) +
                   db_abs((db_s(c, tIdx - st) - db_s(c, tIdx - 4 * st)) -
                          3 * (db_s(c, tIdx - st) - db_s(c, tIdx - 2 * st))) +
                   1) >>
                  1;
    if (d > endDir) mask = -1;
  }
  {
    const int d = (db_abs((db_s(c, sIdx) - db_s(c, sIdx + 3 * st)) -
                          3 * (db_s(c, sIdx) - db_s(c, sIdx + st))) +
                   db_abs((db_s(c, tIdx) - db_s(c, tIdx + 3 * st)) -
                          3 * (db_s(c, tIdx) - db_s(c, tIdx + st))) +
                   1) >>
                  1;
    if (d > endDir) mask = -1;
  }
  if (mask != 0) return 2;
  if (maxSamplesPos == 3) return 3;

  /* 4 samples and above */
  const int transition = (sdNeg1 + sdZero) << DF_Q_THRESH_SHIFT;
  int dist = 4;
  while (dist < 9) {
    const int q4 = qThresh * (dist == 4   ? 45
                              : dist == 5 ? 43
                              : dist == 6 ? 40
                              : dist == 7 ? 35
                                          : 32);
    if (transition > q4) mask = -1;

    endDir = (sideThresh * dist) >> 4;
    if (dist == 8) dist = 7;

    if (maxSamplesNeg >= dist) {
      const int d = (db_abs((db_s(c, sIdx - st) - db_s(c, sIdx - (dist + 1) * st)) -
                            dist * (db_s(c, sIdx - st) - db_s(c, sIdx - 2 * st))) +
                     db_abs((db_s(c, tIdx - st) - db_s(c, tIdx - (dist + 1) * st)) -
                            dist * (db_s(c, tIdx - st) - db_s(c, tIdx - 2 * st))) +
                     1) >>
                    1;
      if (d > endDir) mask = -1;
    }
    {
      const int d = (db_abs((db_s(c, sIdx) - db_s(c, sIdx + dist * st)) -
                            dist * (db_s(c, sIdx) - db_s(c, sIdx + st))) +
                     db_abs((db_s(c, tIdx) - db_s(c, tIdx + dist * st)) -
                            dist * (db_s(c, tIdx) - db_s(c, tIdx + st))) +
                     1) >>
                    1;
      if (d > endDir) mask = -1;
    }
    if (dist == 7) dist = 8;

    if (mask != 0) return dist == 4 ? dist - 1 : dist - 2;
    if (maxSamplesPos <= dist) return (dist >> 1) << 1;

    dist += 2;
  }
  return 8;
}

__device__ void db_filt_asym(db_ctx *c, int sIdx, int widthNeg, int widthPos,
                             int qThresh) {
  if (widthNeg < 1 || widthPos < 1) return;

  const int st = c->pc.pitch;
  const int width = widthNeg > widthPos ? widthNeg : widthPos;
  int delta = (3 * (db_s(c, sIdx) - db_s(c, sIdx - st)) -
               (db_s(c, sIdx + st) - db_s(c, sIdx - 2 * st))) *
              4;
  /* avm_dsp/loopfilter.c: w_mult[] is indexed by each side's own width, not by
   * the wider of the two. */
  const int wm_neg =
      widthNeg == 1   ? 85
      : widthNeg == 2 ? 51
      : widthNeg == 3 ? 37
      : widthNeg == 4 ? 28
      : widthNeg == 5 ? 23
      : widthNeg == 6 ? 20
      : widthNeg == 7 ? 17
                      : 15;
  const int wm_pos =
      widthPos == 1   ? 85
      : widthPos == 2 ? 51
      : widthPos == 3 ? 37
      : widthPos == 4 ? 28
      : widthPos == 5 ? 23
      : widthPos == 6 ? 20
      : widthPos == 7 ? 17
                      : 15;
  const int qm =
      width == 1   ? 32
      : width == 2 ? 25
      : width == 3 ? 19
      : width == 4 ? 19
      : width == 5 ? 18
      : width == 6 ? 18
      : width == 7 ? 17
                   : 17;
  const int clampT = qThresh * qm;
  delta = delta < -clampT ? -clampT : (delta > clampT ? clampT : delta);

  if (c->pc.ll_neg == 0) {
    const int dn = delta * wm_neg;
    for (int i = 0; i < widthNeg; i++) {
      const int idx = sIdx - (i + 1) * st;
      c->p[idx] = (unsigned short)db_clipv(
          c, db_s(c, idx) + db_rp2(dn * (widthNeg - i), 3 + 8));
    }
  }
  if (c->pc.ll_pos == 0) {
    const int dp = delta * wm_pos;
    for (int i = 0; i < widthPos; i++) {
      const int idx = sIdx + i * st;
      c->p[idx] = (unsigned short)db_clipv(
          c, db_s(c, idx) - db_rp2(dp * (widthPos - i), 3 + 8));
    }
  }
}

extern "C" __global__ void avm_gpu_cuda_deblock(unsigned short *p,
                                                avm_gpu_cuda_deblock_params pc) {
  db_ctx c;
  c.p = p;
  c.pc = pc;
  const int count = pc.count;
  const int st = pc.pitch;
  const int step = pc.step;
  const int sIdx = pc.base;
  const int tIdx = sIdx + (count - 1) * step;

  const int filtNeg = (pc.filt_neg >> 1) - 1;
  const int fw =
      db_filt_choice(&c, sIdx, tIdx, pc.filt_neg, pc.filt_pos, pc.q_thresh,
                     pc.side_thresh);

  for (int i = 0; i < count; ++i) {
    db_filt_asym(&c, sIdx + i * step, db_min(fw, filtNeg), fw, pc.q_thresh);
  }
}
