/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

/*
 * Standalone latency prototype (not linked into the encoder).
 *
 * Measures the same trivial work item - a small SAD over a 128x128 16-bit
 * block, with the number of candidates calibrated so the CPU spends about
 * 10 us - through five submission paths:
 *
 *   1. baseline       cuLaunchKernel on the legacy stream + spin on a
 *                     host-mapped completion word (what hook_sad.c does)
 *   2. cuda graph     the same launch captured into a graph, replayed
 *   3. async stream   non-default stream, completion event, descriptors from
 *                     pinned memory, result in mapped memory
 *   4. persistent     one resident kernel, host-mapped doorbell + descriptors
 *   5. persistent/dev the same resident kernel, descriptors + doorbell in
 *                     device memory written with two small async copies
 *
 * Separately, it runs the reverted full-pel field kernel (field_ref.cu, copied
 * unchanged from 94b174b528:avm_gpu/cuda/kernels/field.cu) against its __ldg
 * and texture-object variants on 640x360 / 202-dispatches-equivalent work.
 *
 * Build: avm_gpu_cuda_latency_bench (AV2_ENABLE_CUDA=1). Nothing here is on the
 * encoder's path; the normal encode is unaffected.
 */

#include <cuda.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef AVM_GPU_CUDA_LATENCY_PTX_PATH
#error "AVM_GPU_CUDA_LATENCY_PTX_PATH must point at latency.ptx"
#endif
#ifndef AVM_GPU_CUDA_LAT_FIELD_PTX_PATH
#error "AVM_GPU_CUDA_LAT_FIELD_PTX_PATH must point at field_ref.ptx"
#endif
#ifndef AVM_GPU_CUDA_LAT_FIELD_LDG_PTX_PATH
#error "AVM_GPU_CUDA_LAT_FIELD_LDG_PTX_PATH must point at field_ldg.ptx"
#endif
#ifndef AVM_GPU_CUDA_LAT_FIELD_TEX_PTX_PATH
#error "AVM_GPU_CUDA_LAT_FIELD_TEX_PTX_PATH must point at field_tex.ptx"
#endif

#define BENCH_MAX_ITEMS 64
#define PLANE 256
#define BW 128
#define BH 128
#define TARGET_CPU_US 10.0

typedef struct bench_desc {
  int src_off;
  int ref_off;
} bench_desc;

typedef struct bench_door {
  volatile unsigned int seq;
  volatile unsigned int stop;
  int n;
  bench_desc d[BENCH_MAX_ITEMS];
} bench_door;

typedef struct bench_desc_block {
  int n;
  bench_desc d[BENCH_MAX_ITEMS];
} bench_desc_block;

#define FIELD_MAX_K 32
#define FIELD_WARPS_PER_CTA 4
typedef struct field_block {
  int row, col;
} field_block;
typedef struct field_result {
  int n;
  int mv_row[FIELD_MAX_K];
  int mv_col[FIELD_MAX_K];
  unsigned int sad[FIELD_MAX_K];
} field_result;

static double now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void die(const char *what, CUresult r) {
  const char *s = NULL;
  cuGetErrorString(r, &s);
  fprintf(stderr, "latency_bench: %s: %s\n", what, s ? s : "?");
  exit(1);
}

#define CK(x)                       \
  do {                              \
    CUresult _r = (x);              \
    if (_r != CUDA_SUCCESS) die(#x, _r); \
  } while (0)

static void spin_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
  __asm__ __volatile__("pause" ::: "memory");
#endif
}

/* Polls a mapped word, with a 2 s watchdog so a broken prototype reports
 * instead of hanging. */
static int spin_word(volatile unsigned int *p, unsigned int want,
                     const char *what) {
  const double t0 = now_us();
  unsigned int spins = 0;
  for (;;) {
    if (*p == want) return 0;
    spin_pause();
    if ((++spins & 0x3ffu) == 0u && now_us() - t0 > 2e6) {
      fprintf(stderr, "latency_bench: %s: timed out (got %u want %u)\n", what,
              *p, want);
      return -1;
    }
  }
}

static int cmp_double(const void *pa, const void *pb) {
  const double a = *(const double *)pa, b = *(const double *)pb;
  return a < b ? -1 : (a > b ? 1 : 0);
}

static double median(double *v, int n) {
  qsort(v, (size_t)n, sizeof(*v), cmp_double);
  return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void mapped_alloc(size_t bytes, void **host, CUdeviceptr *dev) {
  CK(cuMemHostAlloc(host, bytes,
                    CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE));
  CK(cuMemHostGetDevicePointer(dev, *host, 0));
  memset(*host, 0, bytes);
}

static CUfunction load_kernel(CUmodule *mod, const char *path,
                              const char *name) {
  CUfunction fn;
  CK(cuModuleLoad(mod, path));
  CK(cuModuleGetFunction(&fn, *mod, name));
  return fn;
}

/* ---------------------------------------------------------------- CPU SAD */

#if defined(__GNUC__)
__attribute__((noinline))
#endif
static unsigned int cpu_sad_block(const uint16_t *a, const uint16_t *b, int w,
                                  int h) {
  unsigned int acc = 0;
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const int d = (int)a[y * w + x] - (int)b[y * w + x];
      acc += (unsigned int)(d < 0 ? -d : d);
    }
  }
  return acc;
}

static double calibrate_cpu(const uint16_t *hs, const uint16_t *hr,
                            const bench_desc *d, int ncand) {
  volatile unsigned int sink = 0;
  const int reps = 300;
  double acc = 0.0;
  /* A rotating descriptor keeps the compiler from hoisting a pure call. */
  for (int r = 0; r < 24; r++) {
    const bench_desc q = d[r & 7];
    sink += cpu_sad_block(hs + q.src_off, hr + q.ref_off, BW, BH);
  }
  for (int r = 0; r < reps; r++) {
    const bench_desc q = d[r & 7];
    const double t0 = now_us();
    for (int c = 0; c < ncand; c++)
      sink += cpu_sad_block(hs + q.src_off, hr + q.ref_off, BW, BH);
    acc += now_us() - t0;
  }
  (void)sink;
  return acc / (double)reps;
}

/* ------------------------------------------------------- field host setup */

static void fill_plane16(uint16_t *p, size_t n, unsigned int seed) {
  for (size_t i = 0; i < n; i++) {
    unsigned int v = seed + (unsigned int)i * 37u;
    v ^= v >> 5;
    p[i] = (uint16_t)(v & 0x3ffu);
  }
}

typedef struct field_variant {
  const char *name;
  CUfunction fn;
  int textured;
  CUtexObject tex_src, tex_ref;
} field_variant;

static int run_field(const field_variant *v, CUstream s, CUdeviceptr src_d,
                     CUdeviceptr ref_d, CUdeviceptr blocks_d, int nblocks,
                     CUdeviceptr out_d, void **base_args, int reps) {
  void *args[16];
  memcpy(args, base_args, 16 * sizeof(void *));
  if (v->textured) {
    CUtexObject ts = v->tex_src, tr = v->tex_ref;
    args[0] = &ts;
    args[1] = &tr;
  }
  for (int r = 0; r < reps; r++) {
    CK(cuLaunchKernel(v->fn, (unsigned)((nblocks + 3) / 4), 1, 1,
                      FIELD_WARPS_PER_CTA * 32, 1, 1, 0, s, args, NULL));
    CK(cuStreamSynchronize(s));
  }
  return 0;
}

static double time_field(const field_variant *v, CUstream s, CUdeviceptr src_d,
                         CUdeviceptr ref_d, CUdeviceptr blocks_d, int nblocks,
                         CUdeviceptr out_d, void **base_args, int reps) {
  /* Warm the module / kernel. */
  run_field(v, s, src_d, ref_d, blocks_d, nblocks, out_d, base_args, 2);
  const double t0 = now_us();
  run_field(v, s, src_d, ref_d, blocks_d, nblocks, out_d, base_args, reps);
  return (now_us() - t0) / 1000.0;
}

int main(int argc, char **argv) {
  (void)argc;
  (void)argv;

  CUdevice dev;
  CUcontext ctx;
  CK(cuInit(0));
  int ndev = 0;
  CK(cuDeviceGetCount(&ndev));
  if (ndev <= 0) {
    fprintf(stderr, "latency_bench: no CUDA device\n");
    return 1;
  }
  CK(cuDeviceGet(&dev, 0));
  CK(cuDevicePrimaryCtxRetain(&ctx, dev));
  CK(cuCtxSetCurrent(ctx));
  char name[128];
  CK(cuDeviceGetName(name, sizeof(name), dev));

  CUmodule mod_bench, mod_field, mod_ldg, mod_tex;
  CUfunction fn_batch =
      load_kernel(&mod_bench, AVM_GPU_CUDA_LATENCY_PTX_PATH,
                  "avm_gpu_bench_sad_batch");
  CUfunction fn_persist =
      load_kernel(&mod_bench, AVM_GPU_CUDA_LATENCY_PTX_PATH,
                  "avm_gpu_bench_sad_persist");
  CUfunction fn_persist_dev =
      load_kernel(&mod_bench, AVM_GPU_CUDA_LATENCY_PTX_PATH,
                  "avm_gpu_bench_sad_persist_dev");
  CUfunction fn_field =
      load_kernel(&mod_field, AVM_GPU_CUDA_LAT_FIELD_PTX_PATH,
                  "avm_gpu_cuda_field");
  CUfunction fn_ldg =
      load_kernel(&mod_ldg, AVM_GPU_CUDA_LAT_FIELD_LDG_PTX_PATH,
                  "avm_gpu_cuda_field_ldg");
  CUfunction fn_tex =
      load_kernel(&mod_tex, AVM_GPU_CUDA_LAT_FIELD_TEX_PTX_PATH,
                  "avm_gpu_cuda_field_tex");

  /* ---- work data: two 256x256 16-bit planes, 128x128 blocks inside them. */
  uint16_t *hs = (uint16_t *)malloc((size_t)PLANE * PLANE * sizeof(uint16_t));
  uint16_t *hr = (uint16_t *)malloc((size_t)PLANE * PLANE * sizeof(uint16_t));
  if (!hs || !hr) {
    fprintf(stderr, "latency_bench: out of memory\n");
    return 1;
  }
  fill_plane16(hs, (size_t)PLANE * PLANE, 7u);
  fill_plane16(hr, (size_t)PLANE * PLANE, 19u);

  bench_desc descs[BENCH_MAX_ITEMS];
  for (int i = 0; i < BENCH_MAX_ITEMS; i++) {
    const int sr = (i * 37) % (PLANE - BW + 1);
    const int sc = (i * 53) % (PLANE - BW + 1);
    const int rr = (i * 29) % (PLANE - BW + 1);
    const int rc = (i * 31) % (PLANE - BW + 1);
    descs[i].src_off = sr * PLANE + sc;
    descs[i].ref_off = rr * PLANE + rc;
  }

  CUdeviceptr src_d, ref_d, desc_d;
  CK(cuMemAlloc(&src_d, (size_t)PLANE * PLANE * sizeof(uint16_t)));
  CK(cuMemAlloc(&ref_d, (size_t)PLANE * PLANE * sizeof(uint16_t)));
  CK(cuMemAlloc(&desc_d, sizeof(descs)));
  CK(cuMemcpyHtoD(src_d, hs, (size_t)PLANE * PLANE * sizeof(uint16_t)));
  CK(cuMemcpyHtoD(ref_d, hr, (size_t)PLANE * PLANE * sizeof(uint16_t)));
  CK(cuMemcpyHtoD(desc_d, descs, sizeof(descs)));

  CUdeviceptr ctr_d;
  CK(cuMemAlloc(&ctr_d, sizeof(unsigned int)));
  CK(cuMemsetD8(ctr_d, 0, sizeof(unsigned int)));

  void *cost_h, *done_h;
  CUdeviceptr cost_d, done_d;
  const size_t cost_bytes =
      (size_t)BENCH_MAX_ITEMS * 32 * sizeof(unsigned int);
  mapped_alloc(cost_bytes, &cost_h, &cost_d);
  mapped_alloc(sizeof(unsigned int), &done_h, &done_d);
  volatile unsigned int *done = (volatile unsigned int *)done_h;

  /* ---- calibrate the work item to ~10 us of CPU time. */
  const double cpu1 = calibrate_cpu(hs, hr, descs, 1);
  int cands = (int)lround(TARGET_CPU_US / (cpu1 > 0 ? cpu1 : 1.0));
  if (cands < 1) cands = 1;
  if (cands > 32) cands = 32;
  const double cpu_item = calibrate_cpu(hs, hr, descs, cands);

  /* CPU answers for the first item, for verification. */
  unsigned int cpu_cost[32];
  for (int c = 0; c < cands; c++)
    cpu_cost[c] = cpu_sad_block(hs + descs[0].src_off,
                                hr + descs[0].ref_off, BW, BH);

  /* ---- streams, events, graph execs. */
  CUstream s_async, s_graph, s_persist, s_copy;
  CK(cuStreamCreate(&s_async, CU_STREAM_NON_BLOCKING));
  CK(cuStreamCreate(&s_graph, CU_STREAM_NON_BLOCKING));
  CK(cuStreamCreate(&s_persist, CU_STREAM_NON_BLOCKING));
  CK(cuStreamCreate(&s_copy, CU_STREAM_NON_BLOCKING));
  CUevent ev;
  CK(cuEventCreate(&ev, CU_EVENT_DEFAULT));

  /* Graph captures: n = 1, 8, 16 all replay the same kernel with a captured
   * grid and sequence. done is reset by the host before each replay. */
  enum { NGRAPH = 3 };
  const int gbatch[NGRAPH] = { 1, 8, 16 };
  CUgraphExec gexec[NGRAPH];
  unsigned int gseq[NGRAPH];
  CUgraph graph;
  unsigned int seq = 0;
  for (int gi = 0; gi < NGRAPH; gi++) {
    const int n = gbatch[gi];
    gseq[gi] = ++seq;
    unsigned int gs = gseq[gi];
    void *args[] = { &src_d, &ref_d, &desc_d, &cost_d, &ctr_d, &done_d,
                     &gs,    &n,     &cands,  &(int){ BW }, &(int){ BH },
                     &(int){ PLANE }, &(int){ PLANE } };
    CK(cuStreamBeginCapture(s_graph, CU_STREAM_CAPTURE_MODE_GLOBAL));
    CK(cuLaunchKernel(fn_batch, (unsigned)n, 1, 1, 256, 1, 1, 0, s_graph,
                      args, NULL));
    CK(cuStreamEndCapture(s_graph, &graph));
    CK(cuGraphInstantiateWithFlags(&gexec[gi], graph, 0));
    CK(cuGraphDestroy(graph));
  }

  /* ---- async-stream descriptor staging (pinned -> device). */
  void *async_desc_h;
  CUdeviceptr async_desc_d;
  CK(cuMemAllocHost(&async_desc_h, sizeof(descs)));
  CK(cuMemAlloc(&async_desc_d, sizeof(descs)));

  /* ---- persistent doorbell memory. */
  bench_door *door;
  CUdeviceptr door_d;
  mapped_alloc(sizeof(bench_door), (void **)&door, &door_d);

  bench_desc_block *blk_h;
  CUdeviceptr blk_d, dev_door_d, dev_stop_d;
  CK(cuMemAllocHost((void **)&blk_h, sizeof(bench_desc_block)));
  CK(cuMemAlloc(&blk_d, sizeof(bench_desc_block)));
  CK(cuMemAlloc(&dev_door_d, sizeof(unsigned int)));
  CK(cuMemAlloc(&dev_stop_d, sizeof(unsigned int)));
  CK(cuMemMemsetD32(dev_door_d, 0, 1));
  CK(cuMemMemsetD32(dev_stop_d, 0, 1));
  unsigned int zero_u = 0;
  CK(cuMemcpyHtoD(dev_door_d, &zero_u, sizeof(zero_u)));

  /* ---- GPU compute time of one item (events around a one-block launch). */
  double kgpu[31];
  {
    const int n = 1;
    unsigned int gs = ++seq;
    for (int r = 0; r < 31; r++) {
      CUevent e0, e1;
      CK(cuEventCreate(&e0, CU_EVENT_DEFAULT));
      CK(cuEventCreate(&e1, CU_EVENT_DEFAULT));
      void *args[] = { &src_d, &ref_d, &desc_d, &cost_d, &ctr_d, &done_d,
                       &gs,    &n,     &cands,  &(int){ BW }, &(int){ BH },
                       &(int){ PLANE }, &(int){ PLANE } };
      CK(cuEventRecord(e0, s_async));
      CK(cuLaunchKernel(fn_batch, 1, 1, 1, 256, 1, 1, 0, s_async, args, NULL));
      CK(cuEventRecord(e1, s_async));
      CK(cuEventSynchronize(e1));
      float ms = 0.0f;
      CK(cuEventElapsedTime(&ms, e0, e1));
      kgpu[r] = (double)ms * 1000.0;
      CK(cuEventDestroy(e0));
      CK(cuEventDestroy(e1));
    }
  }
  const double gpu_item = median(kgpu, 31);

  /* GPU compute per item when there is a full grid of independent items: the
   * batch paths amortise the kernel's own latency, so measure that too. */
  double gpu_batch_item;
  {
    const int n = BENCH_MAX_ITEMS;
    unsigned int gs = ++seq;
    CUevent e0, e1;
    CK(cuEventCreate(&e0, CU_EVENT_DEFAULT));
    CK(cuEventCreate(&e1, CU_EVENT_DEFAULT));
    void *args[] = { &src_d, &ref_d, &desc_d, &cost_d, &ctr_d, &done_d,
                     &gs,    &n,     &cands,  &(int){ BW }, &(int){ BH },
                     &(int){ PLANE }, &(int){ PLANE } };
    CK(cuEventRecord(e0, s_async));
    CK(cuLaunchKernel(fn_batch, (unsigned)n, 1, 1, 256, 1, 1, 0, s_async, args,
                      NULL));
    CK(cuEventRecord(e1, s_async));
    CK(cuEventSynchronize(e1));
    float ms = 0.0f;
    CK(cuEventElapsedTime(&ms, e0, e1));
    gpu_batch_item = (double)ms * 1000.0 / (double)n;
    CK(cuEventDestroy(e0));
    CK(cuEventDestroy(e1));
  }

  printf("latency_bench on %s\n", name);
  printf("work item: %d x 128x128 SAD candidates, CPU %.2f us, GPU %.2f us "
         "(single block), %.2f us (per item in a 64-way grid)\n",
         cands, cpu_item, gpu_item, gpu_batch_item);

  /* ------------------------------------------------------------ runners */

  const int NR = 400;
  double *issue = (double *)malloc(sizeof(double) * NR);
  double *round = (double *)malloc(sizeof(double) * NR);
  if (!issue || !round) return 1;

  double out_issue[5], out_single[5], out_b8[5], out_b16[5];
  memset(out_issue, 0, sizeof(out_issue));
  memset(out_single, 0, sizeof(out_single));
  memset(out_b8, 0, sizeof(out_b8));
  memset(out_b16, 0, sizeof(out_b16));

  /* 1. baseline: legacy stream + mapped completion word. */
  {
    for (int r = 0; r < 64; r++) { /* warm */
      const int n = 1;
      unsigned int gs = ++seq;
      void *args[] = { &src_d, &ref_d, &desc_d, &cost_d, &ctr_d, &done_d,
                       &gs,    &n,     &cands,  &(int){ BW }, &(int){ BH },
                       &(int){ PLANE }, &(int){ PLANE } };
      CK(cuLaunchKernel(fn_batch, 1, 1, 1, 256, 1, 1, 0, NULL, args, NULL));
      if (spin_word(done, gs, "baseline warm")) return 1;
    }
    int ri = 0;
    for (int r = 0; r < NR; r++) {
      const int n = 1;
      unsigned int gs = ++seq;
      void *args[] = { &src_d, &ref_d, &desc_d, &cost_d, &ctr_d, &done_d,
                       &gs,    &n,     &cands,  &(int){ BW }, &(int){ BH },
                       &(int){ PLANE }, &(int){ PLANE } };
      const double t0 = now_us();
      CK(cuLaunchKernel(fn_batch, 1, 1, 1, 256, 1, 1, 0, NULL, args, NULL));
      const double t1 = now_us();
      if (spin_word(done, gs, "baseline")) return 1;
      issue[ri] = t1 - t0;
      round[ri] = now_us() - t0;
      ri++;
    }
    out_issue[0] = median(issue, NR);
    out_single[0] = median(round, NR);

    const int b8 = 8, b16 = 16;
    for (int k = 0; k < 2; k++) {
      const int n = k ? b16 : b8;
      const int reps = 300;
      for (int r = -40; r < reps; r++) {
        unsigned int gs = ++seq;
        void *args[] = { &src_d, &ref_d, &desc_d, &cost_d, &ctr_d, &done_d,
                         &gs,    &n,     &cands,  &(int){ BW }, &(int){ BH },
                         &(int){ PLANE }, &(int){ PLANE } };
        const double t0 = now_us();
        CK(cuLaunchKernel(fn_batch, (unsigned)n, 1, 1, 256, 1, 1, 0, NULL, args,
                          NULL));
        if (spin_word(done, gs, "baseline batch")) return 1;
        const double dt = now_us() - t0;
        if (r >= 0) {
          if (k) out_b16[0] += dt;
          else out_b8[0] += dt;
        }
      }
      if (k) out_b16[0] /= reps;
      else out_b8[0] /= reps;
    }
  }

  /* 2. CUDA graph. */
  {
    for (int gi = 0; gi < NGRAPH; gi++) {
      const int n = gbatch[gi];
      for (int r = 0; r < 48; r++) {
        *done = 0u;
        __sync_synchronize();
        CK(cuGraphLaunch(gexec[gi], s_graph));
        if (spin_word(done, gseq[gi], "graph warm")) return 1;
      }
      const int reps = n == 1 ? NR : 300;
      double acc_issue = 0.0, acc_round = 0.0;
      for (int r = 0; r < reps; r++) {
        *done = 0u;
        __sync_synchronize();
        const double t0 = now_us();
        CK(cuGraphLaunch(gexec[gi], s_graph));
        const double t1 = now_us();
        if (spin_word(done, gseq[gi], "graph")) return 1;
        const double dt = now_us() - t0;
        if (n == 1) {
          issue[r] = t1 - t0;
          round[r] = dt;
        } else {
          acc_issue += t1 - t0;
          acc_round += dt;
        }
      }
      if (n == 1) {
        out_issue[1] = median(issue, reps);
        out_single[1] = median(round, reps);
      } else if (n == 8) {
        out_b8[1] = acc_round / reps;
      } else {
        out_b16[1] = acc_round / reps;
      }
      (void)acc_issue;
    }
  }

  /* 3. async stream + event, descriptors from pinned memory. */
  {
    const int n = 1;
    for (int k = 0; k < 3; k++) {
      const int count = k == 0 ? 1 : (k == 1 ? 8 : 16);
      const int reps = k == 0 ? NR : 300;
      double acc_issue = 0.0, acc_round = 0.0;
      for (int r = -40; r < reps; r++) {
        memcpy(async_desc_h, descs, (size_t)count * sizeof(bench_desc));
        unsigned int gs = ++seq;
        void *args[] = { &src_d, &ref_d, &async_desc_d, &cost_d, &ctr_d,
                         &done_d, &gs, &count, &cands, &(int){ BW },
                         &(int){ BH }, &(int){ PLANE }, &(int){ PLANE } };
        const double t0 = now_us();
        CK(cuMemcpyHtoDAsync(async_desc_d, async_desc_h,
                             (size_t)count * sizeof(bench_desc), s_async));
        CK(cuLaunchKernel(fn_batch, (unsigned)count, 1, 1, 256, 1, 1, 0,
                          s_async, args, NULL));
        CK(cuEventRecord(ev, s_async));
        const double t1 = now_us();
        CK(cuEventSynchronize(ev));
        const double dt = now_us() - t0;
        if (r >= 0) {
          acc_issue += t1 - t0;
          acc_round += dt;
        }
      }
      const double per = acc_round / reps;
      if (k == 0) {
        out_issue[2] = acc_issue / reps;
        out_single[2] = per;
      } else if (k == 1) {
        out_b8[2] = per;
      } else {
        out_b16[2] = per;
      }
    }
    (void)n;
  }

  /* 4. persistent kernel, host-mapped doorbell + descriptors. */
  {
    const int n = 1;
    void *args[] = { &src_d, &ref_d, &door_d, &cost_d, &done_d, &cands,
                     &(int){ BW }, &(int){ BH }, &(int){ PLANE },
                     &(int){ PLANE } };
    CK(cuLaunchKernel(fn_persist, 1, 1, 1, 256, 1, 1, 0, s_persist, args,
                      NULL));
    door->n = n;
    memcpy(door->d, descs, sizeof(descs));
    __sync_synchronize();

    /* Make sure the resident kernel is actually up before timing. */
    {
      unsigned int gs = ++seq;
      door->seq = gs;
      __sync_synchronize();
      if (spin_word(done, gs, "persistent-start")) return 1;
    }

    for (int k = 0; k < 3; k++) {
      const int count = k == 0 ? 1 : (k == 1 ? 8 : 16);
      const int reps = k == 0 ? NR : 300;
      double acc_issue = 0.0, acc_round = 0.0;
      for (int r = -40; r < reps; r++) {
        door->n = count;
        __sync_synchronize();
        unsigned int gs = ++seq;
        const double t0 = now_us();
        door->seq = gs;
        __sync_synchronize();
        const double t1 = now_us();
        if (spin_word(done, gs, "persistent")) return 1;
        const double dt = now_us() - t0;
        if (r >= 0) {
          acc_issue += t1 - t0;
          acc_round += dt;
        }
      }
      const double per = acc_round / reps;
      if (k == 0) {
        out_issue[3] = acc_issue / reps;
        out_single[3] = per;
      } else if (k == 1) {
        out_b8[3] = per;
      } else {
        out_b16[3] = per;
      }
    }

    door->stop = 1u;
    __sync_synchronize();
    CK(cuStreamSynchronize(s_persist));
  }

  /* 5. persistent kernel, device descriptors + device doorbell. */
  {
    const int n = 1;
    void *args[] = { &src_d,   &ref_d,  &blk_d,   &dev_door_d, &cost_d,
                     &done_d,  &dev_stop_d, &cands, &(int){ BW },
                     &(int){ BH }, &(int){ PLANE }, &(int){ PLANE } };
    CK(cuLaunchKernel(fn_persist_dev, 1, 1, 1, 256, 1, 1, 0, s_persist, args,
                      NULL));

    blk_h->n = n;
    memcpy(blk_h->d, descs, sizeof(descs));
    unsigned int gs = ++seq;
    CK(cuMemcpyHtoDAsync(blk_d, blk_h, sizeof(bench_desc_block), s_copy));
    CK(cuMemcpyHtoDAsync(dev_door_d, &gs, sizeof(gs), s_copy));
    if (spin_word(done, gs, "persistent-dev-start")) return 1;

    for (int k = 0; k < 3; k++) {
      const int count = k == 0 ? 1 : (k == 1 ? 8 : 16);
      const int reps = k == 0 ? NR : 300;
      double acc_issue = 0.0, acc_round = 0.0;
      for (int r = -40; r < reps; r++) {
        blk_h->n = count;
        unsigned int gg = ++seq;
        const double t0 = now_us();
        CK(cuMemcpyHtoDAsync(blk_d, blk_h, sizeof(bench_desc_block), s_copy));
        CK(cuMemcpyHtoDAsync(dev_door_d, &gg, sizeof(gg), s_copy));
        const double t1 = now_us();
        if (spin_word(done, gg, "persistent-dev")) return 1;
        const double dt = now_us() - t0;
        if (r >= 0) {
          acc_issue += t1 - t0;
          acc_round += dt;
        }
      }
      const double per = acc_round / reps;
      if (k == 0) {
        out_issue[4] = acc_issue / reps;
        out_single[4] = per;
      } else if (k == 1) {
        out_b8[4] = per;
      } else {
        out_b16[4] = per;
      }
    }

    const unsigned int one = 1u;
    CK(cuMemcpyHtoD(dev_stop_d, &one, sizeof(one)));
    CK(cuStreamSynchronize(s_persist));
  }

  /* ---------------------------------------------------------- report */

  const char *names[5] = { "baseline (launch+spin)", "cuda graph",
                           "async stream + event", "persistent host doorbell",
                           "persistent dev doorbell" };
  printf("\n%-26s %10s %12s %12s %12s %12s\n", "path", "issue us",
         "single us", "batch8/item", "batch16/item", "break-even us");
  for (int i = 0; i < 5; i++) {
    const double o = out_single[i] - gpu_item;
    const double eff = cpu_item > 0 ? gpu_item / cpu_item : 1.0;
    double be = 0.0;
    if (eff < 1.0 && o > 0.0) be = o / (1.0 - eff);
    printf("%-26s %10.2f %12.2f %12.2f %12.2f %12.2f\n", names[i],
           out_issue[i], out_single[i], out_b8[i], out_b16[i], be);
  }
  printf("(break-even = per-item CPU work at which the single-item path pays; "
         "CPU item %.2f us, GPU item %.2f us)\n", cpu_item, gpu_item);

  /* ------------------------------------------------------ field kernels */

  const int FW = 640, FH = 360, FSTRIDE = 640;
  const int FBW = 8, FBH = 8;
  const int nbx = FW / FBW, nby = FH / FBH;
  const int nblocks = nbx * nby;
  const int FREPS = 202; /* the recorded 10-frame workload is 202 fields */
  uint16_t *fs = (uint16_t *)malloc((size_t)FSTRIDE * FH * sizeof(uint16_t));
  uint16_t *fr = (uint16_t *)malloc((size_t)FSTRIDE * FH * sizeof(uint16_t));
  field_block *fblocks =
      (field_block *)malloc((size_t)nblocks * sizeof(field_block));
  field_result *fout =
      (field_result *)malloc((size_t)nblocks * sizeof(field_result));
  if (!fs || !fr || !fblocks || !fout) return 1;
  fill_plane16(fs, (size_t)FSTRIDE * FH, 3u);
  fill_plane16(fr, (size_t)FSTRIDE * FH, 11u);
  for (int y = 0; y < nby; y++)
    for (int x = 0; x < nbx; x++) {
      fblocks[y * nbx + x].row = y * FBH;
      fblocks[y * nbx + x].col = x * FBW;
    }

  CUdeviceptr fs_d, fr_d, fb_d, fout_d;
  void *fout_h;
  CK(cuMemAlloc(&fs_d, (size_t)FSTRIDE * FH * sizeof(uint16_t)));
  CK(cuMemAlloc(&fr_d, (size_t)FSTRIDE * FH * sizeof(uint16_t)));
  CK(cuMemAlloc(&fb_d, (size_t)nblocks * sizeof(field_block)));
  mapped_alloc((size_t)nblocks * sizeof(field_result), &fout_h, &fout_d);
  CK(cuMemcpyHtoD(fs_d, fs, (size_t)FSTRIDE * FH * sizeof(uint16_t)));
  CK(cuMemcpyHtoD(fr_d, fr, (size_t)FSTRIDE * FH * sizeof(uint16_t)));
  CK(cuMemcpyHtoD(fb_d, fblocks, (size_t)nblocks * sizeof(field_block)));

  const int fk = 8;
  const int fsad_skip = 0;
  int fw = FW, fh = FH, fstride = FSTRIDE, fbw = FBW, fbh = FBH;
  void *fargs[16] = { &fs_d,   &fr_d,   &fb_d,       &nblocks, &fw,
                      &fh,     &fbw,     &fbh,        &fstride, &fstride,
                      &fsad_skip, &fk,   &fout_d,     NULL };
  /* __ldg variant has the same argument list. */
  field_variant variants[3];
  variants[0].name = "field ref";
  variants[0].fn = fn_field;
  variants[0].textured = 0;
  variants[1].name = "field __ldg";
  variants[1].fn = fn_ldg;
  variants[1].textured = 0;
  variants[2].name = "field texture";
  variants[2].fn = fn_tex;
  variants[2].textured = 1;

  CUDA_RESOURCE_DESC rd;
  CUDA_TEXTURE_DESC td;
  memset(&rd, 0, sizeof(rd));
  memset(&td, 0, sizeof(td));
  rd.resType = CU_RESOURCE_TYPE_LINEAR;
  rd.res.linear.devPtr = fr_d;
  rd.res.linear.format = CU_AD_FORMAT_UNSIGNED_INT16;
  rd.res.linear.numChannels = 1;
  rd.res.linear.sizeInBytes = (size_t)FSTRIDE * FH * sizeof(uint16_t);
  td.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
  td.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
  td.addressMode[2] = CU_TR_ADDRESS_MODE_CLAMP;
  td.filterMode = CU_TR_FILTER_MODE_POINT;
  CUtexObject tex_ref, tex_src;
  CUresult tr = cuTexObjectCreate(&tex_ref, &rd, &td, NULL);
  rd.res.linear.devPtr = fs_d;
  CUresult ts = cuTexObjectCreate(&tex_src, &rd, &td, NULL);
  const int tex_ok = (tr == CUDA_SUCCESS && ts == CUDA_SUCCESS);
  variants[2].tex_src = tex_src;
  variants[2].tex_ref = tex_ref;

  printf("\nfield kernel: 640x360, %dx%d blocks, %d blocks/field, %d "
         "dispatches (~10 frames)\n",
         FBW, FBH, nblocks, FREPS);

  double ftime[3] = { 0, 0, 0 };
  int nvar = tex_ok ? 3 : 2;
  for (int v = 0; v < nvar; v++) {
    /* Interleave: three independent runs, report the best (least noise). */
    double best = 1e9;
    for (int r = 0; r < 3; r++) {
      const double ms = time_field(&variants[v], s_async, fs_d, fr_d, fb_d,
                                   nblocks, fout_d, fargs, FREPS);
      if (ms < best) best = ms;
    }
    ftime[v] = best;
    memcpy(fout, fout_h, (size_t)nblocks * sizeof(field_result));
    printf("  %-14s %8.1f ms\n", variants[v].name, best);
  }

  /* Verify the three variants are entry-for-entry equal (first fields). */
  {
    field_result *ref =
        (field_result *)malloc((size_t)nblocks * sizeof(field_result));
    run_field(&variants[0], s_async, fs_d, fr_d, fb_d, nblocks, fout_d,
              fargs, 1);
    memcpy(ref, fout_h, (size_t)nblocks * sizeof(field_result));
    int mismatches = 0;
    for (int v = 1; v < nvar; v++) {
      memset(fout_h, 0, (size_t)nblocks * sizeof(field_result));
      run_field(&variants[v], s_async, fs_d, fr_d, fb_d, nblocks, fout_d,
                fargs, 1);
      const field_result *got = (const field_result *)fout_h;
      for (int b = 0; b < nblocks; b++) {
        if (got[b].n != ref[b].n) {
          mismatches++;
          continue;
        }
        for (int i = 0; i < ref[b].n; i++)
          if (got[b].mv_row[i] != ref[b].mv_row[i] ||
              got[b].mv_col[i] != ref[b].mv_col[i] ||
              got[b].sad[i] != ref[b].sad[i]) {
            mismatches++;
            break;
          }
      }
    }
    printf("  variants vs ref: %d mismatched fields\n", mismatches);
    free(ref);
  }
  if (nvar >= 2 && ftime[0] > 0.0) {
    printf("  __ldg vs ref: %+.1f%%   texture vs ref: %+.1f%%\n",
           100.0 * (ftime[1] - ftime[0]) / ftime[0],
           nvar >= 3 && ftime[0] > 0.0
               ? 100.0 * (ftime[2] - ftime[0]) / ftime[0]
               : 0.0);
  }
  if (tex_ok) {
    CK(cuTexObjectDestroy(tex_src));
    CK(cuTexObjectDestroy(tex_ref));
  }

  /* -------------------------------------------------- free (best effort) */
  free(issue);
  free(round);
  free(hs);
  free(hr);
  free(fs);
  free(fr);
  free(fblocks);
  free(fout);
  cuMemFreeHost(cost_h);
  cuMemFreeHost(done_h);
  cuMemFreeHost(door);
  cuMemFreeHost(blk_h);
  cuMemFreeHost(async_desc_h);
  cuModuleUnload(mod_bench);
  cuModuleUnload(mod_field);
  cuModuleUnload(mod_ldg);
  cuModuleUnload(mod_tex);
  cuDevicePrimaryCtxRelease(dev);
  return 0;
}
