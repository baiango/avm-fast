/* Latency-prototype kernels: one trivial work item = a small SAD over a
 * 128x128 block, plus a resident doorbell variant of the same work.
 *
 * This file is a measurement prototype. It is compiled to PTX and loaded by
 * avm_gpu/cuda/latency/latency_bench.c through the CUDA Driver API, exactly
 * like the real backend's kernels. The encoder never links it.
 */

#include <cuda_runtime.h>

#define BENCH_MAX_ITEMS 64

typedef struct bench_desc {
  int src_off; /* samples into src plane */
  int ref_off; /* samples into ref plane */
} bench_desc;

/* Host-mapped doorbell + descriptor area for the host-descriptor persistent
 * kernel. seq is written last by the host; the kernel copies n and the
 * descriptors into shared memory after it observes a new seq. */
typedef struct bench_door {
  volatile unsigned int seq;
  volatile unsigned int stop;
  int n;
  bench_desc d[BENCH_MAX_ITEMS];
} bench_door;

/* Device copy of the batch for the device-descriptor persistent variant. */
typedef struct bench_desc_block {
  int n;
  bench_desc d[BENCH_MAX_ITEMS];
} bench_desc_block;

__device__ __forceinline__ unsigned int warp_sad(const unsigned short *a,
                                                 const unsigned short *b,
                                                 int samples) {
  const int lane = (int)(threadIdx.x & 31u);
  unsigned int acc = 0;
  for (int i = lane; i < samples; i += 32) {
    const int d = (int)a[i] - (int)b[i];
    acc += (unsigned int)(d < 0 ? -d : d);
  }
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  return __shfl_sync(0xffffffffu, acc, 0);
}

/* One block per work item. Eight warps split the candidates; each candidate is
 * the same 128x128 SAD repeated (the point is a known ~10 us of host work, not
 * different pixels). Completion is published through a host-mapped word after
 * the last block folds its counter. */
extern "C" __global__ void avm_gpu_bench_sad_batch(
    const unsigned short *src, const unsigned short *ref,
    const bench_desc *descs, unsigned int *cost, unsigned int *ctr,
    unsigned int *done, unsigned int seq, int n, int cands, int bw, int bh,
    int src_stride, int ref_stride) {
  const int item = (int)blockIdx.x;
  if (item >= n) return;
  const bench_desc d = descs[item];
  const int warps = (int)(blockDim.x >> 5);
  const int wid = (int)(threadIdx.x >> 5);
  const int samples = bw * bh;
  const unsigned short *const a = src + d.src_off;
  const unsigned short *const b = ref + d.ref_off;
  for (int c = wid; c < cands; c += warps) {
    const unsigned int acc = warp_sad(a, b, samples);
    if ((threadIdx.x & 31u) == 0) cost[item * cands + c] = acc;
  }

  /* Each writing lane publishes its mapped store to the system, then the last
   * block announces the sequence. */
  if ((threadIdx.x & 31u) == 0) __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(ctr, 1u) == (unsigned)(gridDim.x - 1u)) {
      *ctr = 0u;
      __threadfence_system();
      *done = seq;
    }
  }
}

/* Persistent worker, descriptors in host-mapped memory. The block spins on the
 * doorbell, copies the descriptors to shared, then does the same SAD work and
 * publishes the completion + result into host-mapped memory. */
extern "C" __global__ void avm_gpu_bench_sad_persist(
    const unsigned short *src, const unsigned short *ref, bench_door *door,
    unsigned int *cost, unsigned int *done, int cands, int bw, int bh,
    int src_stride, int ref_stride) {
  __shared__ int s_n;
  __shared__ int s_exit;
  __shared__ bench_desc s_d[BENCH_MAX_ITEMS];
  const int warps = (int)(blockDim.x >> 5);
  const int wid = (int)(threadIdx.x >> 5);
  const int samples = bw * bh;
  unsigned int last = 0u;

  for (;;) {
    if (threadIdx.x == 0) {
      unsigned int v;
      for (;;) {
        v = door->seq;
        if (v != last || door->stop) break;
      }
      if (door->stop) {
        s_exit = 1;
      } else {
        s_exit = 0;
        last = v;
        s_n = door->n;
        for (int i = 0; i < s_n; i++) s_d[i] = door->d[i];
      }
    }
    __syncthreads();
    if (s_exit) break;

    const int n = s_n;
    for (int it = 0; it < n; it++) {
      const bench_desc d = s_d[it];
      const unsigned short *const a = src + d.src_off;
      const unsigned short *const b = ref + d.ref_off;
      for (int c = wid; c < cands; c += warps) {
        const unsigned int acc = warp_sad(a, b, samples);
        if ((threadIdx.x & 31u) == 0) cost[it * cands + c] = acc;
      }
    }
    if ((threadIdx.x & 31u) == 0) __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      *done = last;
    }
  }
}

/* Persistent worker, descriptors + doorbell in device memory. The host queues a
 * descriptor block and then a sequence word with two small async copies; the
 * kernel polls the device sequence (no PCIe polling) and still publishes the
 * completion into host-mapped memory. */
extern "C" __global__ void avm_gpu_bench_sad_persist_dev(
    const unsigned short *src, const unsigned short *ref,
    const bench_desc_block *block, unsigned int *door, unsigned int *cost,
    unsigned int *done, volatile unsigned int *stop, int cands, int bw, int bh,
    int src_stride, int ref_stride) {
  __shared__ int s_n;
  __shared__ int s_exit;
  __shared__ bench_desc s_d[BENCH_MAX_ITEMS];
  const int warps = (int)(blockDim.x >> 5);
  const int wid = (int)(threadIdx.x >> 5);
  const int samples = bw * bh;
  unsigned int last = 0u;

  for (;;) {
    if (threadIdx.x == 0) {
      unsigned int v;
      for (;;) {
        v = *door;
        if (v != last || *stop) break;
      }
      if (*stop) {
        s_exit = 1;
      } else {
        s_exit = 0;
        last = v;
        s_n = block->n;
        for (int i = 0; i < s_n; i++) s_d[i] = block->d[i];
      }
    }
    __syncthreads();
    if (s_exit) break;

    const int n = s_n;
    for (int it = 0; it < n; it++) {
      const bench_desc d = s_d[it];
      const unsigned short *const a = src + d.src_off;
      const unsigned short *const b = ref + d.ref_off;
      for (int c = wid; c < cands; c += warps) {
        const unsigned int acc = warp_sad(a, b, samples);
        if ((threadIdx.x & 31u) == 0) cost[it * cands + c] = acc;
      }
    }
    if ((threadIdx.x & 31u) == 0) __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      *done = last;
    }
  }
}
