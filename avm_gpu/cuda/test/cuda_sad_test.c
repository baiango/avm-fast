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
 * Parity gate for the CUDA SAD kernel: every block priced on the GPU must be
 * bit-identical to AVM's own avm_highbd_sadWxH_c reference.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "config/avm_dsp_rtcd.h"

#include "avm_gpu/cuda/cuda_ctx.h"
#include "avm_gpu/cuda/cuda_sad.h"

#define PLANE_W 512
#define PLANE_H 512
#define BLOCKS_PER_CASE 128
#define RAND_MAX_VAL 4095

typedef unsigned int (*sad_fn)(const uint16_t *, int, const uint16_t *, int);

typedef struct {
  const char *name;
  int bw, bh;
  sad_fn ref;
} case_t;

#define CASE(w, h) { #w "x" #h, w, h, avm_highbd_sad##w##x##h##_c }

static const case_t kCases[] = {
  CASE(4, 4),   CASE(4, 8),   CASE(8, 8),   CASE(8, 16),
  CASE(16, 16), CASE(16, 32), CASE(32, 32), CASE(32, 64),
  CASE(64, 64),
};

static unsigned int rng_state = 0x12345678u;
static unsigned int rnd(void) {
  rng_state = rng_state * 1664525u + 1013904223u;
  return rng_state >> 8;
}

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* The gates call AVM's own reference functions, several of which are RTCD
 * pointers (NULL on x86 until the tables are set up - arm64 resolves them to C
 * at link time, which is why MoltenVK never showed this). The encoder calls
 * these at init; the gates do the same. */
void av2_rtcd(void);
void avm_dsp_rtcd(void);

/* M2 question: what does a dispatch cost as a function of how many blocks it
 * prices? Splitting the per-dispatch time into a fixed part (launch + poll) and
 * a per-block part says how many independent blocks one launch needs before the
 * GPU is cheaper per block than the CPU. Measured with the mapped-result path,
 * which is the one the seam uses. */
static void batch_sweep(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_sad *sad,
                        const uint16_t *src, const uint16_t *ref,
                        int shared_ref, char err[AVM_GPU_CUDA_ERR_LEN]) {
  enum { BW = 16, BH = 16, MAX_N = 4096 };
  avm_gpu_cuda_sad_pos *pos = malloc(sizeof(*pos) * MAX_N);
  if (!pos) return;
  for (int i = 0; i < MAX_N; i++) {
    const int y = (i * 7) % (PLANE_H - BH);
    const int x = (i * 13) % (PLANE_W - BW);
    pos[i].src_off = 0;
    pos[i].ref_off = (uint32_t)(y * PLANE_W + x);
  }
  printf("\nbatch sweep, %dx%d blocks, %s, mapped results\n", BW, BH,
         shared_ref ? "reference resident (positions only)"
                    : "reference per block");
  printf("%8s %10s %10s %10s %s\n", "blocks", "dispatches", "us/disp",
         "ns/block", "cpu ns/block");
  /* Dense planes, exactly what the seam hands over: one 16x16 source block and
   * n reference blocks back to back. Uploading a full frame here instead would
   * put the frame, not the dispatch, in the fixed term (measured: 350 us). */
  uint16_t *src_dense = malloc(sizeof(uint16_t) * BW * BH);
  uint16_t *ref_dense = malloc(sizeof(uint16_t) * BW * BH * MAX_N);
  if (!src_dense || !ref_dense) {
    free(pos);
    return;
  }
  memcpy(src_dense, src, sizeof(uint16_t) * BW * BH);
  for (int i = 0; i < MAX_N; i++) {
    for (int y = 0; y < BH; y++) {
      memcpy(ref_dense + (size_t)i * BW * BH + (size_t)y * BW,
             ref + (size_t)pos[i].ref_off + (size_t)y * PLANE_W,
             sizeof(uint16_t) * BW);
    }
    pos[i].src_off = 0;
    /* shared_ref: every candidate reads the same reference block, so the upload
     * is positions only - the best case a resident reference plane could give. */
    pos[i].ref_off = shared_ref ? 0u : (uint32_t)(i * BW * BH);
  }
  /* CPU cost per block, from the reference function the encoder calls. */
  const int cpu_reps = 2000;
  double cpu_ns_block = 0;
  {
    const double t0 = now_ms();
    volatile unsigned int sink = 0;
    for (int r = 0; r < cpu_reps; r++) {
      sink += avm_highbd_sad16x16_c(src, PLANE_W,
                                    ref + pos[r % MAX_N].ref_off, PLANE_W);
    }
    (void)sink;
    cpu_ns_block = (now_ms() - t0) * 1e6 / (double)cpu_reps;
  }
  static const int kSizes[] = { 1, 8, 64, 256, 1024, 4096 };
  for (size_t k = 0; k < sizeof(kSizes) / sizeof(kSizes[0]); k++) {
    const int n = kSizes[k];
    if (avm_gpu_cuda_sad_set_planes_ref(ctx, sad, src_dense, BW, BH, ref_dense,
                                        BW, shared_ref ? BH : BH * n,
                                        err) != 0) {
      fprintf(stderr, "sweep planes n=%d: %s\n", n, err);
      break;
    }
    /* Repeat until at least ~20 ms of wall time so the per-dispatch figure is
     * not dominated by the clock. */
    int reps = 0;
    double t0 = now_ms();
    const uint32_t *cost = NULL;
    double elapsed = 0;
    do {
      if (avm_gpu_cuda_sad_run_mapped(ctx, sad, pos, n, BW, BH, &cost, err) !=
          0) {
        fprintf(stderr, "sweep n=%d: %s\n", n, err);
        free(pos);
        return;
      }
      reps++;
      elapsed = now_ms() - t0;
    } while (elapsed < 20.0 && reps < 20000);
    const double us_disp = elapsed * 1e3 / (double)reps;
    printf("%8d %10d %10.3f %10.1f %10.1f\n", n, reps, us_disp,
           us_disp * 1e3 / (double)n, cpu_ns_block);
  }
  free(src_dense);
  free(ref_dense);
  free(pos);
}

int main(void) {
  av2_rtcd();
  avm_dsp_rtcd();
  char err[AVM_GPU_CUDA_ERR_LEN];
  avm_gpu_cuda_ctx *ctx = NULL;
  if (avm_gpu_cuda_ctx_create(&ctx, err) != 0) {
    fprintf(stderr, "avm_gpu: %s\n", err);
    return 77; /* skip: no CUDA device */
  }
  avm_gpu_cuda_sad *sad = NULL;
  if (avm_gpu_cuda_sad_create(ctx, &sad, err) != 0) {
    fprintf(stderr, "avm_gpu cuda sad: %s\n", err);
    avm_gpu_cuda_ctx_destroy(ctx);
    return 1;
  }
  printf("device: %s\n", avm_gpu_cuda_device_name(ctx));
  printf("%-8s %10s %10s %10s %s\n", "block", "blocks", "cpu ms", "gpu ms",
         "parity");

  uint16_t *src = malloc(sizeof(uint16_t) * PLANE_W * PLANE_H);
  uint16_t *ref = malloc(sizeof(uint16_t) * PLANE_W * PLANE_H);
  if (!src || !ref) return 1;
  for (int i = 0; i < PLANE_W * PLANE_H; i++) {
    src[i] = (uint16_t)(rnd() % (RAND_MAX_VAL + 1));
    ref[i] = (uint16_t)(rnd() % (RAND_MAX_VAL + 1));
  }

  if (avm_gpu_cuda_sad_set_planes(ctx, sad, src, PLANE_W, PLANE_H, ref, PLANE_W,
                             PLANE_H, err) != 0) {
    fprintf(stderr, "avm_gpu cuda sad planes: %s\n", err);
    return 1;
  }

  avm_gpu_cuda_sad_pos pos[BLOCKS_PER_CASE];
  uint32_t gpu_out[BLOCKS_PER_CASE];
  unsigned int cpu_out[BLOCKS_PER_CASE];
  int failures = 0;

  /* Warm the pipeline so the first timed case is not a page-fault charge. */
  {
    avm_gpu_cuda_sad_pos w0 = { 0, 0 };
    uint32_t wcost = 0;
    if (avm_gpu_cuda_sad_run(ctx, sad, &w0, 1, 64, 64, &wcost, err) != 0) {
      fprintf(stderr, "avm_gpu cuda sad warm-up: %s\n", err);
      return 1;
    }
  }

  for (size_t c = 0; c < sizeof(kCases) / sizeof(kCases[0]); c++) {
    const case_t *tc = &kCases[c];
    const int max_x = PLANE_W - tc->bw;
    const int max_y = PLANE_H - tc->bh;
    for (int i = 0; i < BLOCKS_PER_CASE; i++) {
      pos[i].src_off = (uint32_t)((rnd() % max_y) * PLANE_W + (rnd() % max_x));
      pos[i].ref_off = (uint32_t)((rnd() % max_y) * PLANE_W + (rnd() % max_x));
    }

    double t0 = now_ms();
    for (int i = 0; i < BLOCKS_PER_CASE; i++) {
      cpu_out[i] = tc->ref(src + pos[i].src_off, PLANE_W, ref + pos[i].ref_off,
                           PLANE_W);
    }
    double cpu_ms = now_ms() - t0;

    t0 = now_ms();
    if (avm_gpu_cuda_sad_run(ctx, sad, pos, BLOCKS_PER_CASE, tc->bw, tc->bh,
                        gpu_out, err) != 0) {
      fprintf(stderr, "avm_gpu cuda sad run: %s\n", err);
      return 1;
    }
    double gpu_ms = now_ms() - t0;

    int diff = 0;
    for (int i = 0; i < BLOCKS_PER_CASE; i++) {
      if (gpu_out[i] != cpu_out[i]) {
        if (diff < 3) {
          printf("  %s block %d: gpu %u != cpu %u\n", tc->name, i, gpu_out[i],
                 cpu_out[i]);
        }
        diff++;
      }
    }
    failures += diff != 0;
    printf("%-8s %10d %10.3f %10.3f %s\n", tc->name, BLOCKS_PER_CASE, cpu_ms,
           gpu_ms, diff ? "MISMATCH" : "ok");
  }


  batch_sweep(ctx, sad, src, ref, 0, err);
  batch_sweep(ctx, sad, src, ref, 1, err);

  free(src);
  free(ref);
  avm_gpu_cuda_sad_destroy(ctx, sad);
  avm_gpu_cuda_ctx_destroy(ctx);

  printf("\n%s\n", failures ? "FAILED" : "ALL PARITY CASES PASSED");
  return failures ? 1 : 0;
}
