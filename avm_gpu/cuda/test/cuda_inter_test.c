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
 * Parity gate for the CUDA inter convolve kernel against
 * avm_highbd_convolve8_c (avm_dsp/avm_convolve.c).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "config/avm_dsp_rtcd.h"
#include "avm_dsp/blend.h"
#include "av2/common/blockd.h"
#include "av2/common/filter.h"

#include "avm_gpu/cuda/cuda_ctx.h"
#include "avm_gpu/cuda/cuda_inter.h"

/* av2/common/convolve.c; the single-reference prediction paths the encoder
 * uses (unscaled and scaled reference). */
void av2_highbd_cwp_convolve_2d_c(const uint16_t *src, int src_stride,
                                  uint16_t *dst, int dst_stride, int w, int h,
                                  const InterpFilterParams *filter_params_x,
                                  const InterpFilterParams *filter_params_y,
                                  const int subpel_x_qn, const int subpel_y_qn,
                                  ConvolveParams *conv_params, int bd);
void av2_highbd_cwp_convolve_x_c(const uint16_t *src, int src_stride,
                                 uint16_t *dst, int dst_stride, int w, int h,
                                 const InterpFilterParams *filter_params_x,
                                 const int subpel_x_qn,
                                 ConvolveParams *conv_params, int bd);
void av2_highbd_cwp_convolve_y_c(const uint16_t *src, int src_stride,
                                 uint16_t *dst, int dst_stride, int w, int h,
                                 const InterpFilterParams *filter_params_y,
                                 const int subpel_y_qn,
                                 ConvolveParams *conv_params, int bd);
void av2_highbd_cwp_convolve_2d_copy_c(const uint16_t *src, int src_stride,
                                       uint16_t *dst, int dst_stride, int w,
                                       int h, ConvolveParams *conv_params,
                                       int bd);

/* The function the facade dispatches to for a given phase. */
static void cwp_ref(const uint16_t *src, int stride, uint16_t *dst,
                    int dst_stride, int n, int sub_x, int sub_y, int bd,
                    ConvolveParams *conv, const InterpFilterParams *fp_x,
                    const InterpFilterParams *fp_y) {
  if (sub_x == 0 && sub_y == 0) {
    av2_highbd_cwp_convolve_2d_copy_c(src, stride, dst, dst_stride, n, n, conv,
                                      bd);
  } else if (sub_y == 0) {
    av2_highbd_cwp_convolve_x_c(src, stride, dst, dst_stride, n, n, fp_x, sub_x,
                                conv, bd);
  } else if (sub_x == 0) {
    av2_highbd_cwp_convolve_y_c(src, stride, dst, dst_stride, n, n, fp_y, sub_y,
                                conv, bd);
  } else {
    av2_highbd_cwp_convolve_2d_c(src, stride, dst, dst_stride, n, n, fp_x, fp_y,
                                 sub_x, sub_y, conv, bd);
  }
}
void av2_highbd_convolve_2d_scale_c(const uint16_t *src, int src_stride,
                                    uint16_t *dst, int dst_stride, int w, int h,
                                    const InterpFilterParams *filter_params_x,
                                    const InterpFilterParams *filter_params_y,
                                    const int subpel_x_qn,
                                    const int x_step_qn, const int subpel_y_qn,
                                    const int y_step_qn,
                                    ConvolveParams *conv_params, int bd);
void av2_highbd_convolve_2d_sr_c(const uint16_t *src, int src_stride,
                                 uint16_t *dst, int dst_stride, int w, int h,
                                 const InterpFilterParams *filter_params_x,
                                 const InterpFilterParams *filter_params_y,
                                 const int subpel_x_qn, const int subpel_y_qn,
                                 ConvolveParams *conv_params, int bd);

#define SRC_W 128
#define SRC_H 128
#define DST_STRIDE 64
#define BD 10

static unsigned int rng_state = 0x7f4a7c15u;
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

int main(void) {
  av2_rtcd();
  avm_dsp_rtcd();
  static const int kPos[6][2] = { { 0, 0 },  { 1, 0 }, { 0, 7 },
                                  { 8, 8 },  { 15, 15 }, { 3, 9 } };
  static const int kSizes[5] = { 4, 8, 16, 32, 64 };

  char err[AVM_GPU_CUDA_ERR_LEN];
  avm_gpu_cuda_ctx *ctx = NULL;
  if (avm_gpu_cuda_ctx_create(&ctx, err) != 0) {
    fprintf(stderr, "avm_gpu: %s\n", err);
    return 77; /* skip: no CUDA device */
  }
  avm_gpu_cuda_inter *inter = NULL;
  if (avm_gpu_cuda_inter_create(ctx, &inter, err) != 0) {
    fprintf(stderr, "avm_gpu cuda inter: %s\n", err);
    avm_gpu_cuda_ctx_destroy(ctx);
    return 1;
  }
  printf("device: %s\n", avm_gpu_cuda_device_name(ctx));
  printf("%-8s %-6s %10s %10s %s\n", "subpel", "block", "cpu ms", "gpu ms",
         "parity");

  uint16_t *plane = malloc(sizeof(uint16_t) * SRC_W * SRC_H);
  if (!plane) return 1;
  for (int i = 0; i < SRC_W * SRC_H; i++) plane[i] = (uint16_t)(rnd() & 0x3ff);
  if (getenv("INTER_PLANE_DUMP")) {
    /* Lets the reference be recomputed outside the gate (e.g. in a script). */
    printf("plane[0..7]:");
    for (int i = 0; i < 8; i++) printf(" %d", plane[i]);
    printf("\nplane row3 col3..10:");
    for (int i = 0; i < 8; i++) printf(" %d", plane[3 * SRC_W + 3 + i]);
    printf("\n");
  }

  int failures = 0;
  uint16_t cpu[64 * DST_STRIDE], gpu[64 * DST_STRIDE];

  for (size_t p = 0; p < sizeof(kPos) / sizeof(kPos[0]); p++) {
    for (size_t s = 0; s < sizeof(kSizes) / sizeof(kSizes[0]); s++) {
      const int n = kSizes[s];
      const int sx = 5 + (int)(rnd() % 7);
      const int sy = 5 + (int)(rnd() % 7);

      memset(cpu, 0, sizeof(cpu));
      memset(gpu, 0, sizeof(gpu));

      const double t0 = now_ms();
      avm_highbd_convolve8_c(plane + sy * SRC_W + sx, SRC_W, cpu, DST_STRIDE,
                             av2_sub_pel_filters_8, kPos[p][0], 16, kPos[p][1],
                             16, n, n, BD);
      const double cpu_ms = now_ms() - t0;

      const double t1 = now_ms();
      if (avm_gpu_cuda_inter_convolve(ctx, inter, plane, SRC_W, SRC_H, sx, sy,
                                 (const int16_t *)av2_sub_pel_filters_8,
                                 kPos[p][0], kPos[p][1], n, n, BD, gpu,
                                 DST_STRIDE, err) != 0) {
        fprintf(stderr, "avm_gpu cuda inter: %s\n", err);
        return 1;
      }
      const double gpu_ms = now_ms() - t1;

      int diff = 0;
      for (int y = 0; y < n; y++) {
        for (int x = 0; x < n; x++) {
          if (cpu[y * DST_STRIDE + x] != gpu[y * DST_STRIDE + x]) {
            if (diff < 3) {
              printf("  subpel(%d,%d) %dx%d (%d,%d): gpu %u != cpu %u\n",
                     kPos[p][0], kPos[p][1], n, n, x, y,
                     gpu[y * DST_STRIDE + x], cpu[y * DST_STRIDE + x]);
            }
            diff++;
          }
        }
      }
      failures += diff != 0;
      printf("(%2d,%2d)  %-6d %10.3f %10.3f %s\n", kPos[p][0], kPos[p][1], n,
             cpu_ms, gpu_ms, diff ? "MISMATCH" : "ok");
    }
  }

  /* Scaled reference prediction: the subpel step is no longer 16, so each
   * output pixel uses its own fractional phase. */
  static const int kSteps[5][2] = { { 16, 16 }, { 20, 16 }, { 16, 20 },
                                    { 24, 24 }, { 32, 32 } };
  static const int kSxTab[5] = { 3, 5, 7, 11, 13 };
  for (size_t st = 0; st < 5; st++) {
    for (size_t p = 0; p < sizeof(kPos) / sizeof(kPos[0]); p++) {
      for (size_t s = 0; s < 3; s++) {
        const int n = kSizes[s];
        const int sx = kSxTab[st];
        const int sy = 4;
        memset(cpu, 0, sizeof(cpu));
        memset(gpu, 0, sizeof(gpu));

        avm_highbd_convolve8_c(plane + sy * SRC_W + sx, SRC_W, cpu, DST_STRIDE,
                               av2_sub_pel_filters_8, kPos[p][0],
                               kSteps[st][0], kPos[p][1], kSteps[st][1], n, n,
                               BD);
        if (avm_gpu_cuda_inter_convolve_scaled(
                ctx, inter, plane, SRC_W, SRC_H, sx, sy,
                (const int16_t *)av2_sub_pel_filters_8, kPos[p][0], kPos[p][1],
                kSteps[st][0], kSteps[st][1], n, n, BD, gpu, DST_STRIDE,
                err) != 0) {
          fprintf(stderr, "avm_gpu cuda inter scaled: %s\n", err);
          return 1;
        }

        int diff = 0;
        for (int y = 0; y < n; y++) {
          for (int x = 0; x < n; x++) {
            if (cpu[y * DST_STRIDE + x] != gpu[y * DST_STRIDE + x]) diff++;
          }
        }
        failures += diff != 0;
        printf("scaled %2d/%2d pos(%2d,%2d) %-3d %9s %s\n", kSteps[st][0],
               kSteps[st][1], kPos[p][0], kPos[p][1], n, "-",
               diff ? "MISMATCH" : "ok");
      }
    }
  }

  /* Compound prediction: A64 mask blend of two predictors. */
  uint16_t *src1p = malloc(sizeof(uint16_t) * SRC_W * SRC_H);
  uint8_t *maskbuf = malloc(2 * 64 * 2 * 64);
  if (!src1p || !maskbuf) return 1;
  for (int i = 0; i < SRC_W * SRC_H; i++) src1p[i] = (uint16_t)(rnd() & 0x3ff);

  for (int subw = 0; subw < 2; subw++) {
    for (int subh = 0; subh < 2; subh++) {
      for (size_t si = 0; si < sizeof(kSizes) / sizeof(kSizes[0]); si++) {
        const int n = kSizes[si];
        const int mw = subw ? 2 * n : n;
        const int mh = subh ? 2 * n : n;
        for (int i = 0; i < mw * mh; i++) maskbuf[i] = (uint8_t)(rnd() % 65);
        memset(cpu, 0, sizeof(cpu));
        memset(gpu, 0, sizeof(gpu));

        avm_highbd_blend_a64_mask_c(cpu, DST_STRIDE, plane, SRC_W, src1p,
                                    SRC_W, maskbuf, mw, n, n, subw, subh, BD);
        if (avm_gpu_cuda_inter_blend_a64(ctx, inter, plane, SRC_W, src1p, SRC_W,
                                    maskbuf, mw, n, n, subw, subh, BD, gpu,
                                    DST_STRIDE, err) != 0) {
          fprintf(stderr, "avm_gpu cuda blend: %s\n", err);
          return 1;
        }
        int diff = 0;
        for (int y = 0; y < n; y++) {
          for (int x = 0; x < n; x++) {
            if (cpu[y * DST_STRIDE + x] != gpu[y * DST_STRIDE + x]) diff++;
          }
        }
        failures += diff != 0;
        printf("blend sub%dx%d %-3d %9s %s\n", subw, subh, n, "-",
               diff ? "MISMATCH" : "ok");
      }
    }
  }
  free(src1p);

  /* Weighted (CWP) compound: avm_highbd_cwp_c(). */
  static const int kCwp[5][2] = { { 38, 26 }, { 46, 18 }, { 64, 0 },
                                  { 0, 64 },  { 20, 44 } };
  uint16_t *pred2 = malloc(sizeof(uint16_t) * SRC_W * SRC_H);
  if (!pred2) return 1;
  for (int i = 0; i < SRC_W * SRC_H; i++) pred2[i] = (uint16_t)(rnd() & 0x3ff);
  for (size_t ci = 0; ci < 5; ci++) {
    for (size_t si = 0; si < sizeof(kSizes) / sizeof(kSizes[0]); si++) {
      const int n = kSizes[si];
      CWP_PARAMS cwp;
      cwp.fwd_offset = kCwp[ci][0];
      cwp.bck_offset = kCwp[ci][1];
      memset(cpu, 0, sizeof(cpu));
      memset(gpu, 0, sizeof(gpu));
      avm_highbd_cwp_c(cpu, pred2, n, n, plane, SRC_W, &cwp);
      /* avm_highbd_cwp_c() advances pred by width, i.e. it expects a packed
       * w x h block, so the GPU call uses stride n for pred as well. */
      if (avm_gpu_cuda_inter_cwp(ctx, inter, pred2, n, plane, SRC_W, n, n,
                            cwp.fwd_offset, cwp.bck_offset, gpu, DST_STRIDE,
                            err) != 0) {
        fprintf(stderr, "avm_gpu cuda cwp: %s\n", err);
        return 1;
      }
      int diff = 0;
      for (int y = 0; y < n; y++) {
        for (int x = 0; x < n; x++) {
          if (cpu[y * n + x] != gpu[y * DST_STRIDE + x]) diff++;
        }
      }
      failures += diff != 0;
      printf("cwp  %2d/%2d %-3d %9s %s\n", kCwp[ci][0], kCwp[ci][1], n, "-",
             diff ? "MISMATCH" : "ok");
    }
  }
  free(pred2);
  /* Single-reference subpel prediction as av2_make_inter_predictor() does it
   * for an unscaled reference: av2_highbd_convolve_2d_sr_c() with the
   * encoder's ConvolveParams (round_0 = ROUND0_BITS, round_1 =
   * 2*FILTER_BITS - round_0 for one reference). */
  {
    InterpFilterParams fp_x;
    InterpFilterParams fp_y;
    memset(&fp_x, 0, sizeof(fp_x));
    memset(&fp_y, 0, sizeof(fp_y));
    fp_x.filter_ptr = (const int16_t *)av2_sub_pel_filters_8;
    fp_x.taps = 8;
    fp_y.filter_ptr = (const int16_t *)av2_sub_pel_filters_8;
    fp_y.taps = 8;
    static const int kSrSizes[3] = { 4, 16, 64 };
    for (int bd = 10; bd <= 12; bd += 2) {
      ConvolveParams conv = get_conv_params_no_round(0, 0, NULL, DST_STRIDE, 0, bd);
      for (size_t p = 0; p < sizeof(kPos) / sizeof(kPos[0]); p++) {
        for (size_t s = 0; s < 3; s++) {
          const int n = kSrSizes[s];
          const int sx = 6, sy = 5;
          memset(cpu, 0, sizeof(cpu));
          memset(gpu, 0, sizeof(gpu));
          av2_highbd_convolve_2d_sr_c(plane + sy * SRC_W + sx, SRC_W, cpu,
                                      DST_STRIDE, n, n, &fp_x, &fp_y, kPos[p][0],
                                      kPos[p][1], &conv, bd);
          if (avm_gpu_cuda_inter_convolve_sr(
                  ctx, inter, plane, SRC_W, SRC_H, sx, sy,
                  (const int16_t *)av2_sub_pel_filters_8,
                  (const int16_t *)av2_sub_pel_filters_8, kPos[p][0],
                  kPos[p][1], n, n, bd, conv.round_0, conv.round_1, gpu,
                  DST_STRIDE, err) != 0) {
            fprintf(stderr, "avm_gpu cuda inter sr: %s\n", err);
            return 1;
          }
          int diff = 0;
          for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
              if (cpu[y * DST_STRIDE + x] != gpu[y * DST_STRIDE + x]) {
                if (diff < 3) {
                  printf("  sr bd %d subpel(%d,%d) %dx%d (%d,%d): gpu %u != "
                         "cpu %u\n",
                         bd, kPos[p][0], kPos[p][1], n, n, x, y,
                         gpu[y * DST_STRIDE + x], cpu[y * DST_STRIDE + x]);
                }
                diff++;
              }
            }
          }
          failures += diff != 0;
          printf("sr bd%-2d (%2d,%2d) %-6d %10.3f %10.3f %s\n", bd, kPos[p][0],
                 kPos[p][1], n, 0.0, 0.0, diff ? "MISMATCH" : "ok");
        }
      }
    }
  }

  /* Scaled reference, 1/1024 subpel units and a per-pixel phase:
   * av2_highbd_convolve_2d_scale_c(). */
  {
    InterpFilterParams fp_x;
    InterpFilterParams fp_y;
    memset(&fp_x, 0, sizeof(fp_x));
    memset(&fp_y, 0, sizeof(fp_y));
    fp_x.filter_ptr = (const int16_t *)av2_sub_pel_filters_8;
    fp_x.taps = 8;
    fp_y.filter_ptr = (const int16_t *)av2_sub_pel_filters_8;
    fp_y.taps = 8;
    ConvolveParams conv = get_conv_params_no_round(0, 0, NULL, DST_STRIDE, 0, BD);
    /* 8/9, 15/16, 3/4 and 1/2 scales, with a subpel offset on top. */
    static const int kStep[4] = { 910, 960, 768, 512 };
    static const int kSub[4][2] = { { 512, 0 }, { 333, 700 }, { 0, 1023 },
                                    { 800, 100 } };
    for (size_t st = 0; st < 4; st++) {
      for (size_t s = 0; s < 3; s++) {
        const int n = kSizes[s];
        const int sx = 16, sy = 12;
        memset(cpu, 0, sizeof(cpu));
        memset(gpu, 0, sizeof(gpu));
        av2_highbd_convolve_2d_scale_c(plane + sy * SRC_W + sx, SRC_W, cpu,
                                       DST_STRIDE, n, n, &fp_x, &fp_y,
                                       kSub[st][0], kStep[st], kSub[st][1],
                                       kStep[st], &conv, BD);
        const int last_bx = ((n - 1) * kStep[st] + kSub[st][0]) >> 10;
        const int last_by = ((n - 1) * kStep[st] + kSub[st][1]) >> 10;
        const int rows = 3 + last_by + 5;
        if (avm_gpu_cuda_inter_convolve_scaled_sr(
                ctx, inter, plane + (sy - 3) * SRC_W + (sx - 3), SRC_W, rows, 3,
                3, (const int16_t *)av2_sub_pel_filters_8,
                (const int16_t *)av2_sub_pel_filters_8, kSub[st][0], kStep[st],
                kSub[st][1], kStep[st], n, n, BD, conv.round_0, conv.round_1,
                gpu, DST_STRIDE, err) != 0) {
          fprintf(stderr, "avm_gpu cuda inter scaled sr: %s\n", err);
          return 1;
        }
        int diff = 0;
        for (int y = 0; y < n; y++) {
          for (int x = 0; x < n; x++) {
            if (cpu[y * DST_STRIDE + x] != gpu[y * DST_STRIDE + x]) {
              if (diff < 3) {
                printf("  scale %d subpel(%d,%d) %dx%d (%d,%d): gpu %u != "
                       "cpu %u\n",
                       kStep[st], kSub[st][0], kSub[st][1], n, n, x, y,
                       gpu[y * DST_STRIDE + x], cpu[y * DST_STRIDE + x]);
              }
              diff++;
            }
          }
        }
        failures += diff != 0;
        printf("scale %-4d (%4d,%4d) %-6d %10.3f %10.3f %s\n", kStep[st],
               kSub[st][0], kSub[st][1], n, 0.0, 0.0,
               diff ? "MISMATCH" : "ok");
      }
    }
  }

  /* Compound prediction, the CWP family: two passes over the high-precision
   * buffer, plain and uneven weighted. The kernel is handed the plane and the
   * block origin inside it, as the C is. */
  {
    InterpFilterParams fp_x;
    InterpFilterParams fp_y;
    memset(&fp_x, 0, sizeof(fp_x));
    memset(&fp_y, 0, sizeof(fp_y));
    fp_x.filter_ptr = (const int16_t *)av2_sub_pel_filters_8;
    fp_x.taps = 8;
    fp_y.filter_ptr = (const int16_t *)av2_sub_pel_filters_8;
    fp_y.taps = 8;
    uint16_t cpu_conv[64 * DST_STRIDE], gpu_conv[64 * DST_STRIDE];
    for (int bd = 10; bd <= 12; bd += 2) {
      for (int uneven = 0; uneven <= 1; uneven++) {
        for (size_t p = 0; p < sizeof(kPos) / sizeof(kPos[0]); p++) {
          const int n = 64;
          const int sx = 6, sy = 5;
          ConvolveParams conv =
              get_conv_params_no_round(0, 0, cpu_conv, DST_STRIDE, 1, bd);
          if (uneven) {
            conv.fwd_offset = 10;
            conv.bck_offset = 6;
          }
          memset(cpu_conv, 0, sizeof(cpu_conv));
          memset(gpu_conv, 0, sizeof(gpu_conv));
          memset(cpu, 0, sizeof(cpu));
          memset(gpu, 0, sizeof(gpu));
          conv.do_average = 0;
          cwp_ref(plane + sy * SRC_W + sx, SRC_W, cpu, DST_STRIDE, n,
                  kPos[p][0], kPos[p][1], bd, &conv, &fp_x, &fp_y);
          int diff = 0;
          if (avm_gpu_cuda_inter_cwp_convolve(
                  ctx, inter, plane, SRC_W, SRC_H, sx, sy,
                  (const int16_t *)av2_sub_pel_filters_8,
                  (const int16_t *)av2_sub_pel_filters_8, kPos[p][0],
                  kPos[p][1], n, n, bd, conv.round_0, conv.round_1, gpu_conv,
                  DST_STRIDE, 0, 0, 0, 0, 0, 0, 16, 16, gpu, DST_STRIDE, err) != 0) {
            fprintf(stderr, "avm_gpu cuda cwp pass1: %s\n", err);
            return 1;
          }
          for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
              if (cpu_conv[y * DST_STRIDE + x] != gpu_conv[y * DST_STRIDE + x]) {
                if (diff < 3) {
                  printf("  cwp1 bd%d uneven%d (%d,%d): gpu %u != cpu %u\n", bd,
                         uneven, x, y, gpu_conv[y * DST_STRIDE + x],
                         cpu_conv[y * DST_STRIDE + x]);
                }
                diff++;
              }
            }
          }
          conv.do_average = 1;
          cwp_ref(plane + sy * SRC_W + sx, SRC_W, cpu, DST_STRIDE, n,
                  kPos[p][0], kPos[p][1], bd, &conv, &fp_x, &fp_y);
          if (avm_gpu_cuda_inter_cwp_convolve(
                  ctx, inter, plane, SRC_W, SRC_H, sx, sy,
                  (const int16_t *)av2_sub_pel_filters_8,
                  (const int16_t *)av2_sub_pel_filters_8, kPos[p][0],
                  kPos[p][1], n, n, bd, conv.round_0, conv.round_1, gpu_conv,
                  DST_STRIDE, 1, 1, uneven, conv.fwd_offset, conv.bck_offset, 0,
                  16, 16, gpu, DST_STRIDE, err) != 0) {
            fprintf(stderr, "avm_gpu cwp pass2: %s\n", err);
            return 1;
          }
          for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
              if (cpu[y * DST_STRIDE + x] != gpu[y * DST_STRIDE + x]) {
                if (diff < 3) {
                  printf("  cwp2 bd%d uneven%d (%d,%d): gpu %u != cpu %u\n", bd,
                         uneven, x, y, gpu[y * DST_STRIDE + x],
                         cpu[y * DST_STRIDE + x]);
                }
                diff++;
              }
            }
          }
          failures += diff != 0;
          printf("cwp bd%-2d %s (%2d,%2d) %-6d %10.3f %10.3f %s\n", bd,
                 uneven ? "uneven" : "even  ", kPos[p][0], kPos[p][1], n, 0.0,
                 0.0, diff ? "MISMATCH" : "ok");
        }
      }
    }
  }

  /* Compound over a scaled reference: the facade runs
   * av2_highbd_convolve_2d_scale_c() with the two-pass compound combine, so the
   * reference here is that function with per-pixel 1/1024 phases. */
  {
    InterpFilterParams fp_x;
    InterpFilterParams fp_y;
    memset(&fp_x, 0, sizeof(fp_x));
    memset(&fp_y, 0, sizeof(fp_y));
    fp_x.filter_ptr = (const int16_t *)av2_sub_pel_filters_8;
    fp_x.taps = 8;
    fp_y.filter_ptr = (const int16_t *)av2_sub_pel_filters_8;
    fp_y.taps = 8;
    uint16_t cpu_conv[64 * DST_STRIDE], gpu_conv[64 * DST_STRIDE];
    static const int kStep[3] = { 910, 768, 1024 };
    static const int kSub[3][2] = { { 512, 333 }, { 0, 1023 }, { 300, 700 } };
    for (int bd = 10; bd <= 12; bd += 2) {
      for (int uneven = 0; uneven <= 1; uneven++) {
        for (size_t st = 0; st < 3; st++) {
          const int n = 16;
          const int sx = 16, sy = 12;
          ConvolveParams conv =
              get_conv_params_no_round(0, 0, cpu_conv, DST_STRIDE, 1, bd);
          if (uneven) {
            conv.fwd_offset = 10;
            conv.bck_offset = 6;
          }
          memset(cpu_conv, 0, sizeof(cpu_conv));
          memset(gpu_conv, 0, sizeof(gpu_conv));
          memset(cpu, 0, sizeof(cpu));
          memset(gpu, 0, sizeof(gpu));
          conv.do_average = 0;
          av2_highbd_convolve_2d_scale_c(
              plane + sy * SRC_W + sx, SRC_W, cpu, DST_STRIDE, n, n, &fp_x,
              &fp_y, kSub[st][0], kStep[st], kSub[st][1], kStep[st], &conv, bd);
          int diff = 0;
          if (avm_gpu_cuda_inter_cwp_convolve(
                  ctx, inter, plane, SRC_W, SRC_H, sx, sy,
                  (const int16_t *)av2_sub_pel_filters_8,
                  (const int16_t *)av2_sub_pel_filters_8, kSub[st][0],
                  kSub[st][1], n, n, bd, conv.round_0, conv.round_1, gpu_conv,
                  DST_STRIDE, 0, 0, 0, 0, 0, 1, kStep[st], kStep[st], gpu,
                  DST_STRIDE, err) != 0) {
            fprintf(stderr, "avm_gpu cwp scaled pass1: %s\n", err);
            return 1;
          }
          for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
              if (cpu_conv[y * DST_STRIDE + x] != gpu_conv[y * DST_STRIDE + x])
                diff++;
            }
          }
          conv.do_average = 1;
          av2_highbd_convolve_2d_scale_c(
              plane + sy * SRC_W + sx, SRC_W, cpu, DST_STRIDE, n, n, &fp_x,
              &fp_y, kSub[st][0], kStep[st], kSub[st][1], kStep[st], &conv, bd);
          if (avm_gpu_cuda_inter_cwp_convolve(
                  ctx, inter, plane, SRC_W, SRC_H, sx, sy,
                  (const int16_t *)av2_sub_pel_filters_8,
                  (const int16_t *)av2_sub_pel_filters_8, kSub[st][0],
                  kSub[st][1], n, n, bd, conv.round_0, conv.round_1, gpu_conv,
                  DST_STRIDE, 1, 1, uneven, conv.fwd_offset, conv.bck_offset, 1,
                  kStep[st], kStep[st], gpu, DST_STRIDE, err) != 0) {
            fprintf(stderr, "avm_gpu cwp scaled pass2: %s\n", err);
            return 1;
          }
          for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
              if (cpu[y * DST_STRIDE + x] != gpu[y * DST_STRIDE + x]) diff++;
            }
          }
          failures += diff != 0;
          printf("cwp scaled bd%-2d %s step%-4d %-6d %10.3f %10.3f %s\n", bd,
                 uneven ? "uneven" : "even  ", kStep[st], n, 0.0, 0.0,
                 diff ? "MISMATCH" : "ok");
        }
      }
    }
  }

  /* Freed here, not before the sr sections: those read the plane, and freeing
   * it earlier let the GPU call's own upload buffers be allocated over it, so
   * the reference and the kernel read different data. GLIBC reuses a freed
   * block straight away (the mismatch showed up on the NVIDIA box, where the
   * freed bytes held 5264/38129/0 rather than the plane's values); the macOS
   * allocator happened to leave them untouched, which is why this passed here. */
  free(plane);
  avm_gpu_cuda_inter_destroy(ctx, inter);
  avm_gpu_cuda_ctx_destroy(ctx);
  printf("\n%s\n", failures ? "FAILED" : "ALL PARITY CASES PASSED");
  return failures ? 1 : 0;
}
