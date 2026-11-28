/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the LICENSE file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

/*
 * M2 prototype: a queue of independent full-pel diamond searches in one
 * dispatch.
 *
 * Every search runs the same site ladder the CPU diamond runs (centre moves to
 * the best site, steps shrink, stop when a step finds nothing better), against
 * one resident reference plane, so a search costs no upload at all. The test
 * checks the device trajectory against a CPU implementation of the same
 * trajectory block by block, then times both as the queue grows: that is the
 * "would a queue of N searches pay" measurement, on the real trajectory rather
 * than on a pre-priced box.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "avm_gpu/cuda/cuda_ctx.h"

#define PLANE_W 512
#define PLANE_H 512
#define BW 16
#define BH 16
#define MAX_N 1024
#define STEPS 5
#define RAND_MAX_VAL 4095

static unsigned int rng_state = 0x9e3779b9u;
static unsigned int rnd(void) {
  rng_state = rng_state * 1664525u + 1013904223u;
  return rng_state >> 8;
}

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

typedef struct {
  int bw, bh, ref_stride, steps, count, limit_rows, limit_cols;
} diamond_params;

/* Same ladder on the CPU: full-pel diamond radii 16, 8, 4, 2, 1. */
static void cpu_diamond(const uint16_t *src_block, const uint16_t *ref,
                        int ref_stride, int row, int col, const int *sites,
                        int steps, int limit_rows, int limit_cols,
                        unsigned int *sad_out, int *row_out, int *col_out) {
  unsigned int best = 0;
  for (int y = 0; y < BH; y++)
    for (int x = 0; x < BW; x++) {
      const int d = (int)src_block[y * BW + x] -
                    (int)ref[(size_t)(row + y) * ref_stride + col + x];
      best += (unsigned int)(d < 0 ? -d : d);
    }
  int br = row, bc = col;
  for (int step = 0; step < steps; step++) {
    int sr = row, sc = col;
    unsigned int sb = best;
    for (int k = 0; k < 4; k++) {
      const int r = row + sites[step * 8 + k * 2];
      const int c = col + sites[step * 8 + k * 2 + 1];
      if (r < 0 || c < 0 || r >= limit_rows || c >= limit_cols) continue;
      unsigned int acc = 0;
      for (int y = 0; y < BH; y++)
        for (int x = 0; x < BW; x++) {
          const int d = (int)src_block[y * BW + x] -
                        (int)ref[(size_t)(r + y) * ref_stride + c + x];
          acc += (unsigned int)(d < 0 ? -d : d);
        }
      if (acc < sb) {
        sb = acc;
        sr = r;
        sc = c;
      }
    }
    if (sb >= best) break;
    best = sb;
    row = sr;
    col = sc;
    br = row;
    bc = col;
  }
  *sad_out = best;
  *row_out = br;
  *col_out = bc;
}

int main(void) {
  char err[AVM_GPU_CUDA_ERR_LEN];
  avm_gpu_cuda_ctx *ctx = NULL;
  if (avm_gpu_cuda_ctx_create(&ctx, err) != 0) {
    fprintf(stderr, "avm_gpu: %s\n", err);
    return 77; /* skip: no CUDA device */
  }
  avm_gpu_cuda_kernel kernel;
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_SAD_PTX_PATH,
                               "avm_gpu_cuda_diamond_multi", &kernel,
                               err) != 0) {
    fprintf(stderr, "avm_gpu diamond kernel: %s\n", err);
    avm_gpu_cuda_ctx_destroy(ctx);
    return 1;
  }

  uint16_t *ref = malloc(sizeof(uint16_t) * PLANE_W * PLANE_H);
  uint16_t *src = malloc(sizeof(uint16_t) * BW * BH * MAX_N);
  if (!ref || !src) return 1;
  /* Motion-like content: the reference is the source shifted, so searches
   * actually move away from their start instead of stopping immediately. */
  for (int y = 0; y < PLANE_H; y++)
    for (int x = 0; x < PLANE_W; x++)
      ref[(size_t)y * PLANE_W + x] = (uint16_t)(rnd() % (RAND_MAX_VAL + 1));
  for (int i = 0; i < MAX_N; i++) {
    const int oy = (i * 23) % (PLANE_H - BH - 32);
    const int ox = (i * 17) % (PLANE_W - BW - 32);
    for (int y = 0; y < BH; y++)
      for (int x = 0; x < BW; x++)
        src[(size_t)i * BW * BH + y * BW + x] =
            ref[(size_t)(oy + y) * PLANE_W + ox + x];
  }

  static const int radii[STEPS] = { 16, 8, 4, 2, 1 };
  int sites[STEPS * 8];
  for (int s = 0; s < STEPS; s++) {
    sites[s * 8 + 0] = 0;
    sites[s * 8 + 1] = -radii[s];
    sites[s * 8 + 2] = 0;
    sites[s * 8 + 3] = radii[s];
    sites[s * 8 + 4] = -radii[s];
    sites[s * 8 + 5] = 0;
    sites[s * 8 + 6] = radii[s];
    sites[s * 8 + 7] = 0;
  }
  /* Start 24 full-pel away from the truth, so the ladder has to walk. */
  int *pos = malloc(sizeof(int) * 2 * MAX_N);
  for (int i = 0; i < MAX_N; i++) {
    pos[2 * i] = 24;
    pos[2 * i + 1] = 24;
  }

  avm_gpu_cuda_buf ref_d = { 0 }, src_d = { 0 }, pos_d = { 0 },
                   sites_d = { 0 }, mv_d = { 0 }, mc_d = { 0 },
                   sad_d = { 0 };
  if (avm_gpu_cuda_upload(ctx, ref, sizeof(uint16_t) * PLANE_W * PLANE_H,
                          &ref_d, err) != 0 ||
      avm_gpu_cuda_buf_reserve(ctx, &sites_d, sizeof(sites), err) != 0 ||
      avm_gpu_cuda_upload(ctx, sites, sizeof(sites), &sites_d, err) != 0) {
    fprintf(stderr, "avm_gpu diamond upload: %s\n", err);
    return 1;
  }

  printf("device: %s\n", avm_gpu_cuda_device_name(ctx));
  printf("%6s %10s %10s %12s %10s %10s %s\n", "queue", "dispatches",
         "us/disp", "ns/search", "cpu us", "cpu ns/s", "parity");

  /* 272 warps saturate an RTX 3080 (8704 cores / 32 lanes); a 5090 holds 640,
   * so the sweep goes past saturation to show where it flattens. */
  static const int kSizes[] = { 1, 8, 32, 128, 256, 512, 1024 };
  unsigned int cpu_sad[MAX_N];
  int cpu_r[MAX_N], cpu_c[MAX_N];
  avm_gpu_cuda_buf_reserve(ctx, &src_d, sizeof(uint16_t) * BW * BH * MAX_N,
                           err);
  avm_gpu_cuda_buf_reserve(ctx, &pos_d, sizeof(int) * 2 * MAX_N, err);
  avm_gpu_cuda_buf_reserve(ctx, &mv_d, sizeof(int) * MAX_N, err);
  avm_gpu_cuda_buf_reserve(ctx, &mc_d, sizeof(int) * MAX_N, err);
  avm_gpu_cuda_buf_reserve(ctx, &sad_d, sizeof(unsigned int) * MAX_N, err);
  int *gpu_mv = malloc(sizeof(int) * MAX_N);
  int *gpu_mc = malloc(sizeof(int) * MAX_N);
  unsigned int *gpu_sad = malloc(sizeof(unsigned int) * MAX_N);

  /* CPU reference once, for parity and its cost. */
  double t_cpu = now_ms();
  for (int i = 0; i < MAX_N; i++) {
    cpu_diamond(src + (size_t)i * BW * BH, ref, PLANE_W, pos[2 * i],
                pos[2 * i + 1], sites, STEPS, PLANE_H - BH, PLANE_W - BW,
                &cpu_sad[i], &cpu_r[i], &cpu_c[i]);
  }
  t_cpu = now_ms() - t_cpu;

  for (size_t t = 0; t < sizeof(kSizes) / sizeof(kSizes[0]); t++) {
    const int n = kSizes[t];
    avm_gpu_cuda_upload(ctx, src, sizeof(uint16_t) * BW * BH * n, &src_d, err);
    avm_gpu_cuda_upload(ctx, pos, sizeof(int) * 2 * n, &pos_d, err);
    diamond_params p = { BW,      BH,       PLANE_W, STEPS, n,
                         PLANE_H - BH, PLANE_W - BW };
    CUdeviceptr src_p = src_d.ptr, ref_p = ref_d.ptr, pos_p = pos_d.ptr,
                sites_p = sites_d.ptr, mv_p = mv_d.ptr, mc_p = mc_d.ptr,
                sad_p = sad_d.ptr;
    void *args[] = { &src_p, &ref_p, &pos_p, &sites_p,
                     &mv_p,  &mc_p,  &sad_p, (void *)&p };
    const unsigned threads = 128; /* 4 warps: one warp per search */
    const unsigned grid = ((unsigned)n + 3u) / 4u;
    int reps = 0;
    double t0 = now_ms();
    do {
      if (avm_gpu_cuda_launch_2d(ctx, &kernel, grid, 1, threads, 1, args, 0,
                                 err) != 0) {
        fprintf(stderr, "avm_gpu diamond launch: %s\n", err);
        return 1;
      }
      if (avm_gpu_cuda_download(ctx, &mv_d, gpu_mv, sizeof(int) * n, err) != 0 ||
          avm_gpu_cuda_download(ctx, &mc_d, gpu_mc, sizeof(int) * n, err) != 0 ||
          avm_gpu_cuda_download(ctx, &sad_d, gpu_sad, sizeof(unsigned int) * n,
                                err) != 0) {
        fprintf(stderr, "avm_gpu diamond download: %s\n", err);
        return 1;
      }
      reps++;
    } while (now_ms() - t0 < 20.0 && reps < 20000);
    const double us_disp = (now_ms() - t0) * 1e3 / (double)reps;

    int bad = 0;
    for (int i = 0; i < n; i++) {
      const int r = gpu_mv[i];
      const int c = gpu_mc[i];
      if (gpu_sad[i] != cpu_sad[i] || r != cpu_r[i] || c != cpu_c[i]) {
        if (bad < 4)
          fprintf(stderr,
                  "  i=%d gpu sad %u mv %d,%d | cpu sad %u mv %d,%d\n", i,
                  gpu_sad[i], r, c, cpu_sad[i], cpu_r[i], cpu_c[i]);
        bad++;
      }
    }
    printf("%6d %10d %10.2f %12.1f %10.2f %10.1f %s\n", n, reps, us_disp,
           us_disp * 1e3 / (double)n, t_cpu * n / (double)MAX_N,
           t_cpu * 1e6 / (double)MAX_N, bad ? "MISMATCH" : "ok");
    if (bad) {
      fprintf(stderr, "  %d/%d searches differ\n", bad, n);
      return 1;
    }
  }

  printf("\nqueue prototype: %d searches priced in one dispatch, "
         "reference resident (no per-search upload)\n", MAX_N);
  return 0;
}
