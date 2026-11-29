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

/* Cross-search queue (M2): N full-pel diamond searches in one dispatch.
 *
 * Each search replicates av2/encoder/mcomp.c::diamond_search_sad() step for
 * step: the same site table and per-step candidate count, the same mv window,
 * the same strict-< acceptance, the same stop rule and the same second-best /
 * num00 bookkeeping. Crucially it compares `sad + mvsad_err_cost(mv)`, not raw
 * SAD - the RD term is what makes the CPU's trajectory what it is, and without
 * it the queue costs rate (measured: +29% at 10 frames).
 *
 * avm_gpu_mv_cost carries the mv-cost inputs for the dispatch. `type` is
 * COST_NONE (0), COST_ENTROPY (1) or the L1 variants (2-4); the entropy form is
 * get_vq_mvd_cost()*sadperbit rounded, decomposed into the shell-cost table
 * (`joint`, uploaded once per frame), the col greater-flags / index tables and
 * the sign costs. ref_row8/ref_col8 are the plane's reference mv in 1/8-pel
 * units, already lowered to the search precision, so this is exactly what
 * mvsad_err_cost() computes on the host; `ref8` carries one such pair per
 * search (plane-absolute, like `blk`), because a batch of one block's searches
 * runs the same cost model from a different reference mv each - a block's
 * temporal-prediction candidates are independent searches, not one ladder.
 */
#define AVM_GPU_Q_STEP_MAX 12
#define AVM_GPU_COST_NONE 0
#define AVM_GPU_COST_ENTROPY 1
#define AVM_GPU_COST_L1_LOW 2
#define AVM_GPU_COST_L1_MID 3
#define AVM_GPU_COST_L1_HIGH 4

typedef struct avm_gpu_mv_cost {
  int type;
  int sadperbit;
  int lsb; /* MV_PRECISION_ONE_EIGHTH_PEL - pb_mv_precision */
  int ref_row8;
  int ref_col8;
  int colg[9]; /* [MAX_COL_TRUNCATED_UNARY_VAL+1][MAX_COL_TRUNCATED_UNARY_VAL+1] */
  int coli[8]; /* [NUM_CTX_COL_MV_INDEX][2] */
  int sign[4]; /* [component][negative] */
} avm_gpu_mv_cost;

typedef struct avm_gpu_cuda_diamond_params {
  int bw;
  int bh;
  int ref_stride;
  int steps;
  int count;
  int src_step; /* samples between consecutive searches' source blocks; 0 means
                 * every search prices the same block */
  int nstep[32]; /* candidates per step, as cfg->searches_per_step[] */
  int radius[32]; /* cfg->radius[], for the num00 skip rule */
  int sad_skip; /* 1 = the encoder's downsampled SAD (ms_params->sdf == sdsf):
                 * even rows only, sum doubled */
  int pad[3];
  avm_gpu_mv_cost cost;
  unsigned int seq;
} avm_gpu_cuda_diamond_params;

/* Per-search outputs, contiguous in the mapped result area. */
#define AVM_GPU_Q_BEST_ROW 0
#define AVM_GPU_Q_BEST_COL 1
#define AVM_GPU_Q_SECOND_ROW 2
#define AVM_GPU_Q_SECOND_COL 3
#define AVM_GPU_Q_NUM00 4
#define AVM_GPU_Q_IMPROVED 5
#define AVM_GPU_Q_TOTAL 6
#define AVM_GPU_Q_OUT 8

/* One warp per search: the 32 lanes split the bw*bh block and a shuffle
 * reduction folds them. The results land in host-mapped memory and the last
 * block publishes the sequence word, as avm_gpu_cuda_sad_mapped does. Inactive
 * warps fall through to the block barrier instead of returning, so every block
 * counts exactly once. */
extern "C" __global__ void avm_gpu_cuda_diamond_multi(
    const unsigned short *src, const unsigned short *ref, const int *blk,
    const int *sites, const int *joint, int *out,
    const unsigned long long *planes, const int *plane_idx,
    const int *ref_strides, const int *ref8, const int *nsteps,
    unsigned int *ctr, unsigned int *done, avm_gpu_cuda_diamond_params p) {
  const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  if (warp < p.count) {
    /* blk holds (row, col, limit_rows, limit_cols, low_row, low_col): the
     * window is the encoder's mv box, which is not anchored at the plane
     * origin. */
    const int *const b = blk + 6 * warp;
    const unsigned short *src_block = src + (size_t)warp * (size_t)p.src_step;
    const int samples = p.bw * p.bh;
    const int limit_rows = b[2];
    const int limit_cols = b[3];
    const int low_row = b[4];
    const int low_col = b[5];
    int row = b[0];
    int col = b[1];
    const int pidx = plane_idx[warp];
    const unsigned short *const plane =
        (const unsigned short *)(size_t)planes[pidx];
    const int ref_stride = ref_strides[pidx];
    const int ref_r8 = ref8[warp * 2 + 0];
    const int ref_c8 = ref8[warp * 2 + 1];
    /* The ladder depth is per search too: diamond_search_sad() is entered at a
     * step_param, so a search of one block walks site[steps-1] down to
     * site[0] with `steps` its own. */
    const int ssteps = nsteps ? nsteps[warp] : p.steps;

    /* SAD of one site, reduced across the warp. With sad_skip this is the
     * encoder's downsampled SAD: even source rows only, doubling the sum. */
#define SITE_SAD(rr, cc, out)                                                  \
  do {                                                                         \
    unsigned int local = 0;                                                    \
    const unsigned short *bb =                                                 \
        plane + (size_t)(rr) * ref_stride + (cc);                              \
    const int row_step = p.sad_skip ? 2 : 1;                                   \
    for (int i = lane; i < samples; i += 32) {                                 \
      if (p.sad_skip && ((i / p.bw) & 1)) continue;                            \
      const int d = (int)src_block[i] - (int)bb[(i / p.bw) * ref_stride +       \
                                              (i % p.bw)];                     \
      local += (unsigned int)(d < 0 ? -d : d);                                 \
    }                                                                          \
    (void)row_step;                                                            \
    for (int off = 16; off > 0; off >>= 1)                                     \
      local += __shfl_down_sync(0xffffffffu, local, off);                      \
    out = __shfl_sync(0xffffffffu, local, 0);                                  \
    if (p.sad_skip) out *= 2u;                                                 \
  } while (0)

    /* mvsad_err_cost() at a position. The reference mv is per search: the
     * mv cost of a candidate is relative to the search's own reference, which
     * differs between the searches of one block. */
#define MV_COST(rr, cc, out)                                                   \
  do {                                                                         \
    const avm_gpu_mv_cost *const c = &p.cost;                                  \
    out = 0;                                                                   \
    if (c->type == AVM_GPU_COST_ENTROPY) {                                     \
      const int sdr = ((rr) << 3) - ref_r8;                                    \
      const int sdc = ((cc) << 3) - ref_c8;                                    \
      const int adr = sdr < 0 ? -sdr : sdr;                                    \
      const int adc = sdc < 0 ? -sdc : sdc;                                    \
      const int ar = adr >> c->lsb;                                            \
      const int ac = adc >> c->lsb;                                            \
      const int sh = ar + ac;                                                  \
      int bits = joint[sh];                                                    \
      if (sh > 0) {                                                            \
        const int mp = sh >> 1;                                                \
        const int pair = ac <= mp ? ac : sh - ac;                              \
        if (mp > 0)                                                            \
          bits += c->colg[(mp < 2 ? mp : 2) * 3 + (pair < 2 ? pair : 2)];      \
        if (!((pair == mp) && ((sh & 1) == 0))) {                              \
          int cls = sh < 2 ? 0 : (31 - __clz(sh));                             \
          if (cls > 3) cls = 3;                                                \
          bits += c->coli[cls * 2 + (ac > mp)];                                \
        }                                                                      \
        if (mp > 2 && pair >= 2) {                                             \
          const int n = mp - 1; /* remainder_max_value + 1 */                  \
          int l = 0;                                                           \
          for (int nn = n; nn; nn >>= 1) l++;                                  \
          const int m = (1 << l) - n;                                          \
          bits += ((pair - 2) < m ? l - 1 : l) << 9;                           \
        }                                                                      \
      }                                                                        \
      if (sdr) bits += c->sign[sdr < 0];                                       \
      if (sdc) bits += c->sign[2 + (sdc < 0)];                                 \
      out = (bits * c->sadperbit + 256) >> 9;                                  \
    } else if (c->type >= AVM_GPU_COST_L1_LOW) {                               \
      const int lam = c->type == AVM_GPU_COST_L1_LOW                           \
                          ? 32                                                 \
                          : (c->type == AVM_GPU_COST_L1_MID ? 15 : 8);         \
      const int adr = ((rr) << 3) - ref_r8;                                    \
      const int adc = ((cc) << 3) - ref_c8;                                    \
      out = (lam * ((adr < 0 ? -adr : adr) + (adc < 0 ? -adc : adc))) >> 3;    \
    }                                                                          \
  } while (0)

    unsigned int raw;
    SITE_SAD(row, col, raw);
    int cost0;
    MV_COST(row, col, cost0);
    unsigned int best_total = raw + (unsigned int)cost0;
    int best_r = row, best_c = col;
    int second_r = row, second_c = col;
    int off_center = 0;
    int num00 = 0;
    int next_step_size = ssteps > 2 ? p.radius[ssteps - 2] : 1;

    for (int step = ssteps - 1; step >= 0; --step) {
      int best_site = 0;
      if (step > 0) next_step_size = p.radius[step - 1];
      for (int idx = 0; idx < p.nstep[step]; ++idx) {
        const int r = row + sites[step * (2 * AVM_GPU_Q_STEP_MAX) + idx * 2];
        const int cc =
            col + sites[step * (2 * AVM_GPU_Q_STEP_MAX) + idx * 2 + 1];
        if (r < low_row || cc < low_col || r >= limit_rows || cc >= limit_cols)
          continue;
        unsigned int sad_site;
        SITE_SAD(r, cc, sad_site);
        if (sad_site >= best_total) continue;
        int cost_site;
        MV_COST(r, cc, cost_site);
        const unsigned int total = sad_site + (unsigned int)cost_site;
        if (total < best_total) {
          best_total = total;
          best_site = idx + 1;
        }
      }
      if (best_site != 0) {
        second_r = row;
        second_c = col;
        row += sites[step * (2 * AVM_GPU_Q_STEP_MAX) + (best_site - 1) * 2];
        col +=
            sites[step * (2 * AVM_GPU_Q_STEP_MAX) + (best_site - 1) * 2 + 1];
        best_r = row;
        best_c = col;
        off_center = 1;
      }
      if (off_center == 0) num00++;
      if (best_site == 0) {
        while (step > 2 && next_step_size == p.radius[step]) {
          num00++;
          step--;
          next_step_size = p.radius[step - 1];
        }
      }
    }
#undef SITE_SAD
#undef MV_COST

    if (lane == 0) {
      int *const o = out + (size_t)warp * AVM_GPU_Q_OUT;
      o[AVM_GPU_Q_BEST_ROW] = best_r;
      o[AVM_GPU_Q_BEST_COL] = best_c;
      o[AVM_GPU_Q_SECOND_ROW] = second_r;
      o[AVM_GPU_Q_SECOND_COL] = second_c;
      o[AVM_GPU_Q_NUM00] = num00;
      o[AVM_GPU_Q_IMPROVED] = off_center;
      o[AVM_GPU_Q_TOTAL] = (int)best_total;
      __threadfence();
    }
  }

  /* One count per block: the counter is device memory (atomics on host-mapped
   * memory are not reliable) and only the final sequence store is mapped. */
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(ctr, 1u) == (unsigned)(gridDim.x - 1u)) {
      *ctr = 0u;
      __threadfence_system();
      *done = p.seq;
    }
  }
}
