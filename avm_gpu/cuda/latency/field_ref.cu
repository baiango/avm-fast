/* Encoder full-pel field, one dispatch per (frame, reference, bsize).
 *
 * GPU twin of avm_field_compute() / avm_field_topk_add() in
 * av2/encoder/mcomp.c. One warp fills one block. Each lane keeps the sites it
 * priced in registers; the hierarchy winner is a warp min-reduction over
 * (SAD, visit order) and the top-K list is a K-way merge of the lanes'
 * SAD-sorted lists. That reproduces the CPU's row-major strict-'<' winner and
 * first-visit tie-break without a serial scan.
 *
 *   level 1: 17x17 sites at a 4-pel step over [-32,32],
 *   level 2: 3x3 at a 2-pel step around the level-1 winner,
 *   level 3: 3x3 at a 1-pel step around the level-2 winner.
 * A site whose reference block leaves the frame is skipped. No mv cost enters
 * the field: it is pixel-only and start-independent.
 */

#define MAX_K 32
#define WARPS_PER_CTA 4
#define MAX_LANE_CAND 12 /* 289/32 + 3x3 + 3x3 site, rounded up */

typedef struct {
  int row, col;
} field_block;

typedef struct {
  int n;
  int mv_row[MAX_K];
  int mv_col[MAX_K];
  unsigned int sad[MAX_K];
} field_result;

__device__ __forceinline__ unsigned int field_sad(
    const unsigned short *a, int a_stride, const unsigned short *b,
    int b_stride, int w, int h, int skip) {
  unsigned int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  const int ystep = skip ? 2 : 1;
  for (int y = 0; y < h; y += ystep) {
    const unsigned short *p = a + y * a_stride;
    const unsigned short *q = b + y * b_stride;
    int x = 0;
    for (; x + 4 <= w; x += 4) {
      const int d0 = (int)p[x + 0] - (int)q[x + 0];
      const int d1 = (int)p[x + 1] - (int)q[x + 1];
      const int d2 = (int)p[x + 2] - (int)q[x + 2];
      const int d3 = (int)p[x + 3] - (int)q[x + 3];
      s0 += (unsigned int)(d0 < 0 ? -d0 : d0);
      s1 += (unsigned int)(d1 < 0 ? -d1 : d1);
      s2 += (unsigned int)(d2 < 0 ? -d2 : d2);
      s3 += (unsigned int)(d3 < 0 ? -d3 : d3);
    }
    for (; x < w; x++) {
      const int d = (int)p[x] - (int)q[x];
      s0 += (unsigned int)(d < 0 ? -d : d);
    }
  }
  return (skip ? 2u : 1u) * (s0 + s1 + s2 + s3);
}

__device__ __forceinline__ unsigned long long cand_key(unsigned int sad,
                                                       int seq) {
  return ((unsigned long long)sad << 32) | (unsigned int)seq;
}

/* Lane with the minimum key; the minimum itself comes back through *min_key. */
__device__ __forceinline__ int warp_argmin(unsigned long long key,
                                           unsigned long long *min_key) {
  unsigned long long m = key;
  for (int off = 16; off > 0; off >>= 1) {
    const unsigned long long o = __shfl_down_sync(0xffffffffu, m, off);
    if (o < m) m = o;
  }
  m = __shfl_sync(0xffffffffu, m, 0);
  const unsigned int mask = __ballot_sync(0xffffffffu, key == m);
  *min_key = m;
  return __ffs(mask) - 1;
}

/* Winner of the sites [start, nc) in this lane's list. The incumbent centre
 * only moves when the new level's best SAD is strictly lower, exactly like
 * avm_field_level()'s `s < *best`. */
__device__ __forceinline__ void level_winner(int start, int nc,
                                             const int *cr, const int *cc,
                                             const unsigned int *csad,
                                             const int *cseq,
                                             unsigned int *best_sad,
                                             int *out_r, int *out_c) {
  unsigned long long lm = ~0ull;
  int mi = -1;
  for (int j = start; j < nc; j++) {
    const unsigned long long k = cand_key(csad[j], cseq[j]);
    if (k < lm) {
      lm = k;
      mi = j;
    }
  }
  unsigned long long gm;
  const int wl = warp_argmin(lm, &gm);
  if (gm == ~0ull) return; /* no legal site at this level: keep the centre */
  const unsigned int msad = (unsigned int)(gm >> 32);
  if (msad < *best_sad) {
    const int r = mi >= 0 ? cr[mi] : 0;
    const int c = mi >= 0 ? cc[mi] : 0;
    *out_r = __shfl_sync(0xffffffffu, r, wl);
    *out_c = __shfl_sync(0xffffffffu, c, wl);
    *best_sad = msad;
  }
}

extern "C" __global__ void avm_gpu_cuda_field(
    const unsigned short *src, const unsigned short *ref,
    const field_block *blocks, int nblocks, int frame_w, int frame_h, int bw,
    int bh, int src_stride, int ref_stride, int sad_skip, int k,
    field_result *out) {
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  const int b = (int)(blockIdx.x * WARPS_PER_CTA + warp);
  if (b >= nblocks) return;
  if (k > MAX_K) k = MAX_K;
  if (k < 1) k = 1;

  const int row = blocks[b].row;
  const int col = blocks[b].col;
  const unsigned short *const s = src + (long long)row * src_stride + col;

  int cr[MAX_LANE_CAND], cc[MAX_LANE_CAND], cseq[MAX_LANE_CAND];
  unsigned int csad[MAX_LANE_CAND];
  int nc = 0;
  int bd_row = 0, bd_col = 0;
  unsigned int best_sad = 0xffffffffu;

  /* Level 1. */
  for (int i = lane; i < 289; i += 32) {
    const int j = i / 17;
    const int m = i - 17 * j;
    const int dy = (j - 8) * 4;
    const int dx = (m - 8) * 4;
    const int rr = row + dy, cc2 = col + dx;
    if (rr < 0 || cc2 < 0 || rr + bh > frame_h || cc2 + bw > frame_w) continue;
    csad[nc] =
        field_sad(s, src_stride, ref + (long long)rr * ref_stride + cc2,
                  ref_stride, bw, bh, sad_skip);
    cr[nc] = dy;
    cc[nc] = dx;
    cseq[nc] = i;
    nc++;
  }
  level_winner(0, nc, cr, cc, csad, cseq, &best_sad, &bd_row, &bd_col);
  int start = nc;

  /* Level 2. */
  if (lane < 9) {
    const int i = lane;
    const int dy = bd_row + ((i / 3) - 1) * 2;
    const int dx = bd_col + ((i % 3) - 1) * 2;
    const int rr = row + dy, cc2 = col + dx;
    if (rr >= 0 && cc2 >= 0 && rr + bh <= frame_h && cc2 + bw <= frame_w) {
      csad[nc] =
          field_sad(s, src_stride, ref + (long long)rr * ref_stride + cc2,
                    ref_stride, bw, bh, sad_skip);
      cr[nc] = dy;
      cc[nc] = dx;
      cseq[nc] = 289 + i;
      nc++;
    }
  }
  level_winner(start, nc, cr, cc, csad, cseq, &best_sad, &bd_row, &bd_col);
  start = nc;

  /* Level 3. */
  if (lane < 9) {
    const int i = lane;
    const int dy = bd_row + ((i / 3) - 1);
    const int dx = bd_col + ((i % 3) - 1);
    const int rr = row + dy, cc2 = col + dx;
    if (rr >= 0 && cc2 >= 0 && rr + bh <= frame_h && cc2 + bw <= frame_w) {
      csad[nc] =
          field_sad(s, src_stride, ref + (long long)rr * ref_stride + cc2,
                    ref_stride, bw, bh, sad_skip);
      cr[nc] = dy;
      cc[nc] = dx;
      cseq[nc] = 298 + i;
      nc++;
    }
  }

  /* Sort this lane's sites by (SAD, visit order). */
  for (int i = 1; i < nc; i++) {
    const int kr = cr[i], kc = cc[i], kseq = cseq[i];
    const unsigned int ksad = csad[i];
    const unsigned long long kk = cand_key(ksad, kseq);
    int j = i - 1;
    while (j >= 0 && cand_key(csad[j], cseq[j]) > kk) {
      cr[j + 1] = cr[j];
      cc[j + 1] = cc[j];
      cseq[j + 1] = cseq[j];
      csad[j + 1] = csad[j];
      j--;
    }
    cr[j + 1] = kr;
    cc[j + 1] = kc;
    cseq[j + 1] = kseq;
    csad[j + 1] = ksad;
  }

  /* K-way merge of the lanes' sorted lists, first visit wins ties and a
   * repeated position is selected only once. */
  int h = 0, on = 0;
  int orow[MAX_K], ocol[MAX_K];
  unsigned int osad[MAX_K];
  while (on < k) {
    unsigned long long hk = ~0ull;
    int hr = 0, hc = 0;
    unsigned int hs = 0;
    if (h < nc) {
      hk = cand_key(csad[h], cseq[h]);
      hr = cr[h];
      hc = cc[h];
      hs = csad[h];
    }
    unsigned long long gm;
    const int wl = warp_argmin(hk, &gm);
    if (gm == ~0ull) break;
    const int wr = __shfl_sync(0xffffffffu, hr, wl);
    const int wc = __shfl_sync(0xffffffffu, hc, wl);
    const unsigned int ws = __shfl_sync(0xffffffffu, hs, wl);
    int dup = 0;
    for (int j = 0; j < on; j++)
      if (orow[j] == wr && ocol[j] == wc) dup = 1;
    if (!dup) {
      orow[on] = wr;
      ocol[on] = wc;
      osad[on] = ws;
      on++;
    }
    if (h < nc && cr[h] == wr && cc[h] == wc) h++;
  }

  if (lane == 0) {
    field_result *const o = &out[b];
    o->n = on;
    for (int i = 0; i < on; i++) {
      o->mv_row[i] = orow[i];
      o->mv_col[i] = ocol[i];
      o->sad[i] = osad[i];
    }
  }
}
