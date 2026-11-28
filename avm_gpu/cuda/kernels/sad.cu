/* High-bitdepth SAD, one thread per candidate.
 *
 * Mirrors avm_highbd_sadWxH_c(): the sum of absolute differences over a bw x bh
 * block, planes of 16-bit samples with explicit strides in samples. Every
 * candidate of a batch shares the block size and the strides, which is how
 * motion search prices its candidates.
 *
 * The host side never includes this file: nvcc compiles it to PTX ahead of time
 * and avm_gpu/cuda/cuda_ctx.c loads the module by path.
 */

#include <cuda_runtime.h>

typedef struct avm_gpu_cuda_sad_params {
  int bw;
  int bh;
  int src_stride;
  int ref_stride;
  int count;
} avm_gpu_cuda_sad_params;

extern "C" __global__ void avm_gpu_cuda_sad(const unsigned short *src,
                                            const unsigned short *ref,
                                            const int *pos,
                                            unsigned int *cost,
                                            avm_gpu_cuda_sad_params p) {
  const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= p.count) return;

  const int so = pos[2 * c];
  const int ro = pos[2 * c + 1];
  unsigned int acc = 0;
  for (int y = 0; y < p.bh; ++y) {
    const unsigned short *a = src + so + y * p.src_stride;
    const unsigned short *b = ref + ro + y * p.ref_stride;
    for (int x = 0; x < p.bw; ++x) {
      const int d = (int)a[x] - (int)b[x];
      acc += (unsigned int)(d < 0 ? -d : d);
    }
  }
  cost[c] = acc;
}

/* Device-resident search (opt-in fast path, AV2_GPU_SEARCH=1): one thread per
 * candidate position of the block's search box. Each thread prices the block at
 * its position and folds (cost, index) into one packed word with atomicMin, so a
 * whole search costs one launch and four bytes back. */
typedef struct avm_gpu_cuda_sad_box_params {
  int bw;
  int bh;
  int src_stride;
  int ref_stride;
  int nx;
  int ny;
} avm_gpu_cuda_sad_box_params;

extern "C" __global__ void avm_gpu_cuda_sad_box(const unsigned short *src,
                                               const unsigned short *ref,
                                               unsigned int *best,
                                               unsigned int *done,
                                               unsigned int *flag,
                                               int total,
                                               avm_gpu_cuda_sad_box_params p) {
  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.nx || y >= p.ny) return;
  unsigned int acc = 0;
  for (int r = 0; r < p.bh; ++r) {
    const unsigned short *a = src + r * p.src_stride;
    const unsigned short *b = ref + y * p.ref_stride + x + r * p.ref_stride;
    for (int c = 0; c < p.bw; ++c) {
      const int d = (int)a[c] - (int)b[c];
      acc += (unsigned)(d < 0 ? -d : d);
    }
  }
  atomicMin(best, (acc << 16) | (unsigned)(y * p.nx + x));
  __threadfence();
  /* The last thread to fold publishes the winner into host-mapped memory and
   * resets the scratch for the next call, so no copy and no sync is needed. */
  if (atomicAdd(done, 1u) == (unsigned)(total - 1)) {
    *flag = *best;
    __threadfence_system();
    *best = 0xffffffffu;
    *done = 0u;
  }
}

/* Batch SAD whose results land in host-mapped memory (M2).
 *
 * Same work as avm_gpu_cuda_sad, but the costs are written straight into memory
 * the host can read and the last candidate publishes a sequence word, so a
 * dispatch costs a launch plus a short poll instead of a blocking download
 * (measured: d2h was 22 us of the 38 us fixed cost of every dispatch).
 *
 * The host passes a fresh sequence number per launch and waits for it to appear;
 * the counter resets itself, so the host writes nothing between dispatches and
 * the launch needs no ordering fence against a host store.
 */
typedef struct avm_gpu_cuda_sad_mp_params {
  int bw;
  int bh;
  int src_stride;
  int ref_stride;
  int count;
  unsigned int seq;
} avm_gpu_cuda_sad_mp_params;

extern "C" __global__ void avm_gpu_cuda_sad_mapped(
    const unsigned short *src, const unsigned short *ref, const int *pos,
    unsigned int *cost, unsigned int *ctr, unsigned int *done,
    avm_gpu_cuda_sad_mp_params p) {
  const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= p.count) return;

  const int so = pos[2 * c];
  const int ro = pos[2 * c + 1];
  unsigned int acc = 0;
  for (int y = 0; y < p.bh; ++y) {
    const unsigned short *a = src + so + y * p.src_stride;
    const unsigned short *b = ref + ro + y * p.ref_stride;
    for (int x = 0; x < p.bw; ++x) {
      const int d = (int)a[x] - (int)b[x];
      acc += (unsigned int)(d < 0 ? -d : d);
    }
  }
  cost[c] = acc;
  __threadfence();
  if (atomicAdd(ctr, 1u) == (unsigned)(p.count - 1)) {
    *ctr = 0u;
    __threadfence_system();
    *done = p.seq;
  }
}

/* Cross-search queue prototype (M2): N independent full-pel diamond searches in
 * one dispatch.
 *
 * One thread per search walks the same site ladder the CPU diamond walks - the
 * centre moves to the best site of each step, steps shrink, the walk stops when
 * a step finds nothing better - but the reference is a resident plane, so a
 * search costs no upload and the dispatch amortises over N searches. The
 * trajectory is priced exactly (no box), which is what makes the result
 * comparable with the CPU's rather than an approximation of it.
 *
 * The site table is shared by every search: sites[step * 4 + k] is the k-th
 * offset of step `step` in (row, col), full-pel samples.
 */
typedef struct avm_gpu_cuda_diamond_params {
  int bw;
  int bh;
  int ref_stride;
  int steps;
  int count;
  int limit_rows;
  int limit_cols;
} avm_gpu_cuda_diamond_params;

/* One warp per search: the 32 lanes split the bw*bh block (8 samples each for a
 * 16x16 block) and a shuffle reduction folds them. Pricing a site costs
 * samples/32 per lane instead of samples, which is what makes the queue pay:
 * one thread per search measured 1.1 us/search against 0.84 us of CPU. */
extern "C" __global__ void avm_gpu_cuda_diamond_multi(
    const unsigned short *src, const unsigned short *ref, const int *pos,
    const int *sites, int *best_row, int *best_col, unsigned int *best_sad,
    avm_gpu_cuda_diamond_params p) {
  const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  if (warp >= p.count) return;

  const unsigned short *src_block = src + (size_t)warp * p.bw * p.bh;
  const int samples = p.bw * p.bh;
  int row = pos[2 * warp];
  int col = pos[2 * warp + 1];

  /* SAD of one site, reduced across the warp. */
#define SITE_SAD(rr, cc, out)                                                  \
  do {                                                                         \
    unsigned int local = 0;                                                    \
    const unsigned short *b = ref + (size_t)(rr) * p.ref_stride + (cc);        \
    for (int i = lane; i < samples; i += 32) {                                 \
      const int d = (int)src_block[i] - (int)b[(i / p.bw) * p.ref_stride +      \
                                             (i % p.bw)];                      \
      local += (unsigned int)(d < 0 ? -d : d);                                 \
    }                                                                          \
    for (int off = 16; off > 0; off >>= 1)                                     \
      local += __shfl_down_sync(0xffffffffu, local, off);                      \
    out = __shfl_sync(0xffffffffu, local, 0);                                  \
  } while (0)

  unsigned int best;
  SITE_SAD(row, col, best);
  int best_r = row, best_c = col;

  for (int step = 0; step < p.steps; ++step) {
    int step_r = row, step_c = col;
    unsigned int step_best = best;
    for (int k = 0; k < 4; ++k) {
      const int r = row + sites[step * 8 + k * 2];
      const int c = col + sites[step * 8 + k * 2 + 1];
      if (r < 0 || c < 0 || r >= p.limit_rows || c >= p.limit_cols) continue;
      unsigned int acc;
      SITE_SAD(r, c, acc);
      if (acc < step_best) {
        step_best = acc;
        step_r = r;
        step_c = c;
      }
    }
    if (step_best >= best) break;
    best = step_best;
    row = step_r;
    col = step_c;
    best_r = row;
    best_c = col;
  }
#undef SITE_SAD

  if (lane == 0) {
    best_sad[warp] = best;
    best_row[warp] = best_r;
    best_col[warp] = best_c;
  }
}
