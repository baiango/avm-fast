/* Batched integer-pel motion field for a whole frame (M2 measurement).
 *
 * One warp per block. Every block of the frame is priced against the same
 * reference plane and each warp keeps its own best position, so the answer for
 * B blocks costs what a single dispatch costs plus the per-block work: this is
 * the kernel behind "one dispatch that serves many blocks".
 *
 * Two search shapes, both on the integer-pel grid:
 *   MF_MODE_FULL - the whole +/-R window at a 1-pel step, all (2R+1)^2 sites.
 *   MF_MODE_HIER - three levels: step 4 over +/-32 (17x17), then step 2 over a
 *                  3x3 box, then step 1 over a 3x3 box. 307 sites per block.
 *
 * Candidates that would read outside the reference plane are skipped, in the
 * same order and with the same strict-< acceptance as the host mirror in
 * avm_gpu/cuda/test/cuda_motion_field_test.c, so the two agree exactly.
 *
 * The host side never includes this file: nvcc compiles it to PTX ahead of time
 * and avm_gpu/cuda/cuda_ctx.c loads the module by path.
 */

#include <cuda_runtime.h>

#define AVM_GPU_MF_MODE_FULL 0
#define AVM_GPU_MF_MODE_HIER 1

/* Per-field outputs, one int4 per block: sad, mv_row, mv_col (samples, relative
 * to the block origin), and the luma position of the block for the caller. */
#define AVM_GPU_MF_OUT 4

typedef struct avm_gpu_cuda_mf_params {
  int frame_w;
  int frame_h;
  int src_stride;
  int ref_stride;
  int bw;
  int bh;
  int first;  /* first entry of the block list this launch prices */
  int count;  /* how many entries from there */
  int mode;   /* AVM_GPU_MF_MODE_FULL or _HIER */
  int radius; /* whole window radius for FULL */
  unsigned int seq;
  int pad[3];
} avm_gpu_cuda_mf_params;

/* One block's geometry: the source block sits at (row, col) in its own plane,
 * src_stride; the candidates slide the reference over it. */
typedef struct {
  const unsigned short *src;
  int src_stride;
  const unsigned short *ref;
  int ref_stride;
  int row, col;        /* luma position of the block */
  int w, h;            /* its size, clipped at the frame edge */
  int frame_h, frame_w; /* the reference plane the candidates must stay in */
  int lane;
} mf_block;

/* Sum of absolute differences over a w x h block, four independent accumulators
 * so the compiler keeps four loads and four subtracts in flight. */
__device__ __forceinline__ unsigned int mf_sad(const unsigned short *a,
                                               int a_stride,
                                               const unsigned short *b,
                                               int b_stride, int w, int h) {
  unsigned int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int y = 0; y < h; ++y) {
    const unsigned short *p = a + y * a_stride;
    const unsigned short *q = b + y * b_stride;
    int x = 0;
    for (; x + 4 <= w; x += 4) {
      int d0 = (int)p[x + 0] - (int)q[x + 0];
      int d1 = (int)p[x + 1] - (int)q[x + 1];
      int d2 = (int)p[x + 2] - (int)q[x + 2];
      int d3 = (int)p[x + 3] - (int)q[x + 3];
      s0 += (unsigned int)(d0 < 0 ? -d0 : d0);
      s1 += (unsigned int)(d1 < 0 ? -d1 : d1);
      s2 += (unsigned int)(d2 < 0 ? -d2 : d2);
      s3 += (unsigned int)(d3 < 0 ? -d3 : d3);
    }
    for (; x < w; ++x) {
      const int d = (int)p[x] - (int)q[x];
      s0 += (unsigned int)(d < 0 ? -d : d);
    }
  }
  return s0 + s1 + s2 + s3;
}

/* One search level: an n x n grid of step-`step` candidates centred on the
 * current best (*bd_y, *bd_x). The warp's 32 lanes split the grid and a shuffle
 * folds their (sad, index) words, so the level costs ceil(n*n/32) SADs of wall
 * time instead of n*n. A candidate is only taken on strict <, which makes the
 * winner the first minimum in index order - the host mirror does the same. */
__device__ __forceinline__ void mf_level(const mf_block *b, int step, int n,
                                         unsigned int *best_sad, int *bd_y,
                                         int *bd_x) {
  unsigned int bsad = *best_sad;
  int bidx = 0; /* 1-based; 0 means no candidate beat the incumbent */
  const int n2 = n * n;
  for (int i = b->lane; i < n2; i += 32) {
    const int j = i / n;
    const int k = i - j * n;
    const int dy = *bd_y + (j - n / 2) * step;
    const int dx = *bd_x + (k - n / 2) * step;
    if (b->row + dy < 0 || b->col + dx < 0 || b->row + dy + b->h > b->frame_h ||
        b->col + dx + b->w > b->frame_w)
      continue;
    const unsigned int s =
        mf_sad(b->src, b->src_stride,
               b->ref + (b->row + dy) * b->ref_stride + b->col + dx,
               b->ref_stride, b->w, b->h);
    if (s < bsad) {
      bsad = s;
      bidx = i + 1;
    }
  }
  unsigned long long key = ((unsigned long long)bsad << 32) | (unsigned)bidx;
  for (int off = 16; off > 0; off >>= 1) {
    const unsigned long long o = __shfl_down_sync(0xffffffffu, key, off);
    if (o < key) key = o;
  }
  key = __shfl_sync(0xffffffffu, key, 0);
  const int win = (int)(key & 0xffffffffu);
  if (win) {
    const int i = win - 1;
    const int j = i / n;
    const int k = i - j * n;
    *bd_y += (j - n / 2) * step;
    *bd_x += (k - n / 2) * step;
  }
  *best_sad = (unsigned int)(key >> 32);
}

/* blk carries (row, col) in luma samples for every block of the frame, in the
 * order the caller wants them dispatched; [first, first + count) is the slice
 * this launch prices, which lets a 128x128 superblock be one range. */
extern "C" __global__ void avm_gpu_cuda_motion_field(
    const unsigned short *src, const unsigned short *ref, const int *blk,
    int *out, unsigned int *ctr, unsigned int *done,
    avm_gpu_cuda_mf_params p) {
  const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  if (warp < p.count) {
    const int idx = p.first + warp;
    mf_block b;
    b.src = src;
    b.src_stride = p.src_stride;
    b.ref = ref;
    b.ref_stride = p.ref_stride;
    b.row = blk[2 * idx + 0];
    b.col = blk[2 * idx + 1];
    /* The blocks at the right and bottom edges of the frame are clipped to it,
     * so a 640x360 frame covers every luma row exactly once. */
    b.w = min(p.bw, p.frame_w - b.col);
    b.h = min(p.bh, p.frame_h - b.row);
    b.frame_h = p.frame_h;
    b.frame_w = p.frame_w;
    b.lane = lane;
    int bd_y = 0, bd_x = 0;
    unsigned int best = 0xffffffffu;
    if (p.mode == AVM_GPU_MF_MODE_HIER) {
      mf_level(&b, 4, 17, &best, &bd_y, &bd_x); /* +/-32 at a 4-pel step */
      mf_level(&b, 2, 3, &best, &bd_y, &bd_x);
      mf_level(&b, 1, 3, &best, &bd_y, &bd_x);
    } else {
      mf_level(&b, 1, 2 * p.radius + 1, &best, &bd_y, &bd_x);
    }
    if (lane == 0) {
      int *const o = out + (size_t)idx * AVM_GPU_MF_OUT;
      o[0] = (int)best;
      o[1] = bd_y;
      o[2] = bd_x;
      o[3] = b.row * 65536 + b.col;
      __threadfence();
    }
  }

  /* One count per thread block, as the queue kernels do: the counter is device
   * memory and only the final sequence store goes to host-mapped memory. */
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
