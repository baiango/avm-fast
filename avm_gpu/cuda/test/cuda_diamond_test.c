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
 * M2 gate: the queue kernel against a CPU mirror of the same search.
 *
 * The kernel replicates diamond_search_sad(): sites in cfg order walked from
 * the largest step down, the mv window as a box, strict-< acceptance on
 * `sad + mv cost`, second-best and num00 bookkeeping. This gate reproduces that
 * loop on the CPU - including the entropy mv-cost form, with synthetic cost
 * tables so the arithmetic is exercised - and then times the dispatch as the
 * queue grows. Parity is exact: same mv, same total, same num00.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "avm_gpu/cuda/cuda_ctx.h"
#include "avm_gpu/hook_sad.h"

#define PLANE_W 512
#define PLANE_H 512
#define BW 16
#define BH 16
#define MAX_N 1024
#define STEPS 5
#define RAND_MAX_VAL 4095

/* Synthetic mv-cost tables: the shape is the encoder's, the numbers are not. */
#define COST_SADPERBIT 5
static int g_joint[4096];
static int g_colg[9], g_coli[8], g_sign[4];

static void init_cost(void) {
  for (int i = 0; i < 4096; i++) g_joint[i] = i * 7 + 3;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) g_colg[i * 3 + j] = i * 11 + j * 5;
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 2; j++) g_coli[i * 2 + j] = i * 13 + j * 3;
  g_sign[0] = 4;
  g_sign[1] = 5;
  g_sign[2] = 7;
  g_sign[3] = 9;
}

/* mvsad_err_cost(): same decomposition as the kernel's MV_COST(). */
static int mv_cost(int row8, int col8) {
  const int adr = row8 < 0 ? -row8 : row8;
  const int adc = col8 < 0 ? -col8 : col8;
  const int ar = adr, ac = adc; /* lsb 0 */
  const int sh = ar + ac;
  int bits = sh < 4096 ? g_joint[sh] : 0;
  if (sh > 0) {
    const int mp = sh >> 1;
    const int pair = ac <= mp ? ac : sh - ac;
    if (mp > 0) bits += g_colg[(mp < 2 ? mp : 2) * 3 + (pair < 2 ? pair : 2)];
    if (!((pair == mp) && ((sh & 1) == 0))) {
      int cls = sh < 2 ? 0 : 31 - __builtin_clz((unsigned)sh);
      if (cls > 3) cls = 3;
      bits += g_coli[cls * 2 + (ac > mp)];
    }
    if (mp > 2 && pair >= 2) {
      const int n = mp - 1;
      int l = 0;
      for (int nn = n; nn; nn >>= 1) l++;
      const int m = (1 << l) - n;
      bits += ((pair - 2) < m ? l - 1 : l) << 9;
    }
  }
  if (row8) bits += g_sign[row8 < 0];
  if (col8) bits += g_sign[2 + (col8 < 0)];
  return (bits * COST_SADPERBIT + 256) >> 9;
}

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
  int bw, bh, ref_stride, steps, count;
  int src_step;
  int nstep[32], radius[32];
  int sad_skip, pad[3];
  avm_gpu_mv_cost cost;
  unsigned int seq;
} diamond_params;

typedef struct {
  int best_r, best_c, second_r, second_c, num00, improved;
  unsigned int total;
} ladder_result;

/* The CPU mirror: step for step the kernel's loop, in plane coordinates with a
 * box window. */
/* The encoder's SAD and its downsampled form (avm_highbd_sad_skip_WxH_c:
 * even source rows only, sum doubled). */
static unsigned int block_sad(const uint16_t *src_block, const uint16_t *ref,
                              int ref_stride, int sad_skip) {
  unsigned int s = 0;
  for (int y = 0; y < BH; y += sad_skip ? 2 : 1)
    for (int x = 0; x < BW; x++) {
      const int d =
          (int)src_block[y * BW + x] - (int)ref[(size_t)y * ref_stride + x];
      s += (unsigned int)(d < 0 ? -d : d);
    }
  return sad_skip ? 2 * s : s;
}

static void cpu_ladder(const uint16_t *src_block, const uint16_t *ref,
                       int ref_stride, const int *sites, int steps,
                       const int *nstep, const int *radius, int row, int col,
                       int limit_rows, int limit_cols, int mv_r0, int mv_c0,
                       int sad_skip, ladder_result *out) {
  unsigned int best =
      block_sad(src_block, ref + (size_t)row * ref_stride + col, ref_stride,
                sad_skip);
  int best_total = (int)best + mv_cost((row - mv_r0) << 3, (col - mv_c0) << 3);
  int best_r = row, best_c = col, second_r = row, second_c = col;
  int off_center = 0, num00 = 0;
  int next_step_size = steps > 2 ? radius[steps - 2] : 1;
  for (int step = steps - 1; step >= 0; --step) {
    int best_site = 0;
    if (step > 0) next_step_size = radius[step - 1];
    for (int idx = 0; idx < nstep[step]; idx++) {
      const int r = row + sites[step * 2 * AVM_GPU_Q_STEP_MAX + idx * 2];
      const int c = col + sites[step * 2 * AVM_GPU_Q_STEP_MAX + idx * 2 + 1];
      if (r < 0 || c < 0 || r >= limit_rows || c >= limit_cols) continue;
      const unsigned int sad =
          block_sad(src_block, ref + (size_t)r * ref_stride + c, ref_stride,
                    sad_skip);
      if (sad >= (unsigned int)best_total) continue;
      const unsigned int total =
          sad + (unsigned int)mv_cost((r - mv_r0) << 3, (c - mv_c0) << 3);
      if ((int)total < best_total) {
        best_total = (int)total;
        best_site = idx + 1;
      }
    }
    if (best_site != 0) {
      second_r = row;
      second_c = col;
      row += sites[step * 2 * AVM_GPU_Q_STEP_MAX + (best_site - 1) * 2];
      col += sites[step * 2 * AVM_GPU_Q_STEP_MAX + (best_site - 1) * 2 + 1];
      best_r = row;
      best_c = col;
      off_center = 1;
    }
    if (off_center == 0) num00++;
    if (best_site == 0) {
      while (step > 2 && next_step_size == radius[step]) {
        num00++;
        step--;
        next_step_size = radius[step - 1];
      }
    }
  }
  out->best_r = best_r;
  out->best_c = best_c;
  out->second_r = second_r;
  out->second_c = second_c;
  out->num00 = num00;
  out->improved = off_center;
  out->total = (unsigned int)best_total;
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
  init_cost();

  uint16_t *ref = malloc(sizeof(uint16_t) * PLANE_W * PLANE_H);
  uint16_t *src = malloc(sizeof(uint16_t) * BW * BH * MAX_N);
  uint16_t *ref2 = malloc(sizeof(uint16_t) * PLANE_W * PLANE_H);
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

  /* cfg order: site[step] has radius radius[step], smallest first, and the walk
   * starts at the largest step - as av2_init_dsmotion_compensation() builds it. */
  int sites[STEPS * 2 * AVM_GPU_Q_STEP_MAX];
  int radius[STEPS], nstep[STEPS];
  for (int s = 0; s < STEPS; s++) {
    const int rad = 1 << s;
    radius[s] = rad;
    nstep[s] = 4;
    const int base = s * 2 * AVM_GPU_Q_STEP_MAX;
    sites[base + 0] = 0;
    sites[base + 1] = -rad;
    sites[base + 2] = 0;
    sites[base + 3] = rad;
    sites[base + 4] = -rad;
    sites[base + 5] = 0;
    sites[base + 6] = rad;
    sites[base + 7] = 0;
  }
  /* Start 24 full-pel away from the truth, so the ladder has to walk. */
  const int start_r = 24, start_c = 24;
  const int limit_rows = PLANE_H - BH, limit_cols = PLANE_W - BW;
  int *blk = malloc(sizeof(int) * 6 * MAX_N);
  for (int i = 0; i < MAX_N; i++) {
    blk[6 * i + 0] = start_r;
    blk[6 * i + 1] = start_c;
    blk[6 * i + 2] = limit_rows;
    blk[6 * i + 3] = limit_cols;
    blk[6 * i + 4] = 0;
    blk[6 * i + 5] = 0;
  }

  avm_gpu_cuda_buf ref_d = { 0 }, src_d = { 0 }, blk_d = { 0 },
                   sites_d = { 0 }, joint_d = { 0 }, ctr_d = { 0 },
                   roff_d = { 0 }, rstride_d = { 0 },
                   plane2_d = { 0 }, ptab_d = { 0 }, pidx_d = { 0 },
                   pstr_d = { 0 }, ref8_d = { 0 };
  if (avm_gpu_cuda_upload(ctx, ref, sizeof(uint16_t) * PLANE_W * PLANE_H,
                          &ref_d, err) != 0 ||
      avm_gpu_cuda_buf_reserve(ctx, &sites_d, sizeof(sites), err) != 0 ||
      avm_gpu_cuda_upload(ctx, sites, sizeof(sites), &sites_d, err) != 0 ||
      avm_gpu_cuda_buf_reserve(ctx, &joint_d, sizeof(g_joint), err) != 0 ||
      avm_gpu_cuda_upload(ctx, g_joint, sizeof(g_joint), &joint_d, err) != 0) {
    fprintf(stderr, "avm_gpu diamond upload: %s\n", err);
    return 1;
  }

  /* Results as the encoder path gets them: host-mapped, one published sequence
   * word, so the sweep measures the dispatch without downloads in it. */
  const size_t out_bytes = sizeof(int) * 8 * (size_t)MAX_N;
  const size_t done_off = (out_bytes + 63u) & ~(size_t)63u;
  avm_gpu_cuda_mapped res = { 0 };
  if (avm_gpu_cuda_mapped_create(ctx, done_off + 64, &res, err) != 0) {
    fprintf(stderr, "avm_gpu diamond mapped: %s\n", err);
    return 1;
  }
  {
    static int roff[MAX_N], rstride[MAX_N];
    for (int i = 0; i < MAX_N; i++) {
      roff[i] = 0;
      rstride[i] = PLANE_W;
    }
    if (avm_gpu_cuda_upload(ctx, roff, sizeof(int) * MAX_N, &roff_d, err) != 0 ||
        avm_gpu_cuda_upload(ctx, rstride, sizeof(int) * MAX_N, &rstride_d,
                            err) != 0) {
      fprintf(stderr, "avm_gpu diamond span arrays: %s\n", err);
      return 1;
    }
  }
  /* Second reference plane with distinct content, a device plane table, a
   * per-search plane index and per-plane strides. */
  for (int i = 0; i < PLANE_W * PLANE_H; i++)
    ref2[i] = (uint16_t)(RAND_MAX_VAL - ref[i]);
  {
    static int pidx[MAX_N], pstr[2];
    for (int i = 0; i < MAX_N; i++) pidx[i] = (i & 1) ? 1 : 0;
    pstr[0] = pstr[1] = PLANE_W;
    if (avm_gpu_cuda_upload(ctx, ref2, sizeof(uint16_t) * PLANE_W * PLANE_H,
                            &plane2_d, err) != 0 ||
        avm_gpu_cuda_upload(ctx, pidx, sizeof(int) * MAX_N, &pidx_d, err) != 0 ||
        avm_gpu_cuda_upload(ctx, pstr, sizeof(pstr), &pstr_d, err) != 0) {
      fprintf(stderr, "avm_gpu diamond planes: %s\n", err);
      return 1;
    }
    unsigned long long ptab[2];
    ptab[0] = (unsigned long long)ref_d.ptr;
    ptab[1] = (unsigned long long)plane2_d.ptr;
    if (avm_gpu_cuda_upload(ctx, ptab, sizeof(ptab), &ptab_d, err) != 0) {
      fprintf(stderr, "avm_gpu diamond plane table: %s\n", err);
      return 1;
    }
  }
  /* The per-search reference mv (plane-absolute, 1/8-pel): every search here
   * starts at the same position, so all pairs are the same. */
  static int ref8[MAX_N * 2];
  for (int i = 0; i < MAX_N; i++) {
    ref8[2 * i + 0] = start_r * 8;
    ref8[2 * i + 1] = start_c * 8;
  }
  if (avm_gpu_cuda_upload(ctx, ref8, sizeof(ref8), &ref8_d, err) != 0) {
    fprintf(stderr, "avm_gpu diamond ref mv: %s\n", err);
    return 1;
  }
  const unsigned int zero = 0u;
  if (avm_gpu_cuda_buf_reserve(ctx, &ctr_d, sizeof(zero), err) != 0 ||
      avm_gpu_cuda_upload(ctx, &zero, sizeof(zero), &ctr_d, err) != 0) {
    fprintf(stderr, "avm_gpu diamond counter: %s\n", err);
    return 1;
  }
  const int *out = (const int *)res.host;
  volatile unsigned int *done =
      (volatile unsigned int *)((char *)res.host + done_off);

  printf("device: %s\n", avm_gpu_cuda_device_name(ctx));
  printf("%6s %10s %10s %12s %10s %10s %s\n", "queue", "dispatches",
         "us/disp", "ns/search", "cpu us", "cpu ns/s", "parity");

  /* 272 warps saturate an RTX 3080 (8704 cores / 32 lanes); a 5090 holds 640,
   * so the sweep goes past saturation to show where it flattens. */
  static const int kSizes[] = { 1, 8, 32, 128, 256, 512, 1024 };
  ladder_result *cpu = malloc(sizeof(*cpu) * MAX_N);
  avm_gpu_cuda_buf_reserve(ctx, &src_d, sizeof(uint16_t) * BW * BH * MAX_N,
                           err);
  avm_gpu_cuda_buf_reserve(ctx, &blk_d, sizeof(int) * 6 * MAX_N, err);

  /* CPU reference, recomputed per SAD variant (it is also the timing base). */
  double t_cpu = 0.0;

  unsigned int seq = 0;
  int failed = 0;
  for (int skip = 0; skip < 2 && !failed; skip++) {
  if (skip) printf("\n-- downsampled SAD (ms_params->sdf == sdsf)\n");
  t_cpu = now_ms();
  for (int i = 0; i < MAX_N; i++)
    cpu_ladder(src + (size_t)i * BW * BH, (i & 1) ? ref2 : ref, PLANE_W,
                   sites, STEPS, nstep, radius, start_r, start_c, limit_rows,
                   limit_cols, start_r, start_c, skip, &cpu[i]);
  t_cpu = now_ms() - t_cpu;
  for (size_t t = 0; t < sizeof(kSizes) / sizeof(kSizes[0]); t++) {
    const int n = kSizes[t];
    avm_gpu_cuda_upload(ctx, src, sizeof(uint16_t) * BW * BH * n, &src_d, err);
    avm_gpu_cuda_upload(ctx, blk, sizeof(int) * 6 * n, &blk_d, err);
    diamond_params p;
    memset(&p, 0, sizeof(p));
    p.bw = BW;
    p.bh = BH;
    p.ref_stride = PLANE_W;
    p.steps = STEPS;
    p.count = n;
    p.src_step = BW * BH;
    for (int i = 0; i < STEPS; i++) {
      p.nstep[i] = nstep[i];
      p.radius[i] = radius[i];
    }
    p.sad_skip = skip;
    p.cost.type = 1; /* entropy */
    p.cost.sadperbit = COST_SADPERBIT;
    p.cost.lsb = 0;
    p.cost.ref_row8 = start_r * 8;
    p.cost.ref_col8 = start_c * 8;
    memcpy(p.cost.colg, g_colg, sizeof(g_colg));
    memcpy(p.cost.coli, g_coli, sizeof(g_coli));
    memcpy(p.cost.sign, g_sign, sizeof(g_sign));

    CUdeviceptr src_p = src_d.ptr, ref_p = ref_d.ptr, blk_p = blk_d.ptr,
                sites_p = sites_d.ptr, joint_p = joint_d.ptr,
                out_p = res.dev, ctr_p = ctr_d.ptr,
                done_p = res.dev + (CUdeviceptr)done_off,
                pt_p = ptab_d.ptr, pi_p = pidx_d.ptr, ps_p = pstr_d.ptr,
                r8_p = ref8_d.ptr, ns_p = (CUdeviceptr)0; /* one ladder depth */
    const unsigned threads = 128; /* 4 warps: one warp per search */
    const unsigned grid = ((unsigned)n + 3u) / 4u;
    int reps = 0;
    double t0 = now_ms();
    do {
      p.seq = ++seq;
      void *args[] = { &src_p, &ref_p, &blk_p, &sites_p, &joint_p, &out_p,
                       &pt_p,  &pi_p,  &ps_p,  &r8_p,    &ns_p,    &ctr_p,
                       &done_p, (void *)&p };
      if (avm_gpu_cuda_launch_2d(ctx, &kernel, grid, 1, threads, 1, args, 0,
                                 err) != 0) {
        fprintf(stderr, "avm_gpu diamond launch: %s\n", err);
        return 1;
      }
      for (unsigned spins = 0; *done != p.seq; spins++) {
        if (spins == (1u << 24)) {
          avm_gpu_cuda_sync(ctx, err);
          if (*done != p.seq) {
            fprintf(stderr, "avm_gpu diamond: dispatch did not complete\n");
            return 1;
          }
        }
      }
      reps++;
    } while (now_ms() - t0 < 20.0 && reps < 20000);
    const double us_disp = (now_ms() - t0) * 1e3 / (double)reps;

    int bad = 0;
    for (int i = 0; i < n; i++) {
      const int *o = out + (size_t)i * 8;
      const ladder_result *c = &cpu[i];
      if (o[0] != c->best_r || o[1] != c->best_c || o[2] != c->second_r ||
          o[3] != c->second_c || o[4] != c->num00 || o[5] != c->improved ||
          (unsigned int)o[6] != c->total) {
        if (bad < 4)
          fprintf(stderr,
                  "  i=%d gpu mv %d,%d s %d,%d n0 %d imp %d tot %d | cpu "
                  "mv %d,%d s %d,%d n0 %d imp %d tot %u\n",
                  i, o[0], o[1], o[2], o[3], o[4], o[5], o[6], c->best_r,
                  c->best_c, c->second_r, c->second_c, c->num00, c->improved,
                  c->total);
        bad++;
      }
    }
    printf("%6d %10d %10.2f %12.1f %10.2f %10.1f %s\n", n, reps, us_disp,
           us_disp * 1e3 / (double)n, t_cpu * n / (double)MAX_N,
           t_cpu * 1e6 / (double)MAX_N, bad ? "MISMATCH" : "ok");
    if (bad) {
      fprintf(stderr, "  %d/%d searches differ\n", bad, n);
      failed = 1;
      break;
    }
  }
  }

  printf("\nqueue: %d searches priced in one dispatch, reference resident, "
         "results host-mapped, RD cost included\n", MAX_N);
  avm_gpu_cuda_mapped_free(&res);
  avm_gpu_cuda_buf_free(&ref_d);
  avm_gpu_cuda_buf_free(&src_d);
  avm_gpu_cuda_buf_free(&blk_d);
  avm_gpu_cuda_buf_free(&sites_d);
  avm_gpu_cuda_buf_free(&joint_d);
  avm_gpu_cuda_buf_free(&ctr_d);
  avm_gpu_cuda_buf_free(&ref8_d);
  avm_gpu_cuda_ctx_destroy(ctx);
  free(ref);
  free(src);
  free(blk);
  free(cpu);
  return failed;
}
