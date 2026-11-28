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
 * Parity gate for the CUDA inverse DCT against inv_txfm_c()
 * (av2/common/idct.c), DCT_DCT, square and rectangular sizes.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "avm_dsp/txfm_common.h"
#include "av2/common/enums.h"
#include "av2/common/idct.h"

#include "avm_gpu/cuda/cuda_ctx.h"
#include "avm_gpu/cuda/cuda_itxfm.h"

extern const int tx_kernel_dct2_size4[4][4][4];
extern const int tx_kernel_dct2_size8[4][8][8];
extern const int tx_kernel_dct2_size16[4][16][16];
extern const int tx_kernel_dct2_size32[4][32][32];
extern const int tx_kernel_adst_size4[4][4][4];
extern const int tx_kernel_adst_size8[4][8][8];
extern const int tx_kernel_adst_size16[4][16][16];
extern const int tx_kernel_fdst_size4[4][4][4];
extern const int tx_kernel_fdst_size8[4][8][8];
extern const int tx_kernel_fdst_size16[4][16][16];
extern const int tx_kernel_ddtx_size8[4][8][8];
extern const int tx_kernel_ddtx_size16[4][16][16];

#define W 128
#define H 128
#define STRIDE 128
#define BLOCKS 64
#define BD 10

static unsigned int rng_state = 0x1d872b41u;
static unsigned int rnd(void) {
  rng_state = rng_state * 1664525u + 1013904223u;
  return rng_state >> 8;
}

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static const int *matrix_for(int n) {
  switch (n) {
    case 4: return &tx_kernel_dct2_size4[INV_TXFM][0][0];
    case 8: return &tx_kernel_dct2_size8[INV_TXFM][0][0];
    case 16: return &tx_kernel_dct2_size16[INV_TXFM][0][0];
    default: return &tx_kernel_dct2_size32[INV_TXFM][0][0];
  }
}

/* inv_txfm_idtx_sizeN_c is a scaled identity: dst = (src * scale + off) >> shift
 * with scale 128, 181, 256, 362 for sizes 4, 8, 16, 32. */
static int g_idtx[2][32 * 32];

/* slot 0 = row matrix, slot 1 = column matrix: both are live at once. */
static const int *idtx_for(int n, int slot) {
  static const int kScale[4] = { 128, 181, 256, 362 };
  int idx = n == 4 ? 0 : (n == 8 ? 1 : (n == 16 ? 2 : 3));
  memset(g_idtx[slot], 0, sizeof(g_idtx[slot]));
  for (int i = 0; i < n; i++) g_idtx[slot][i * n + i] = kScale[idx];
  return g_idtx[slot];
}

/* FLIPADST maps to DCT8 in g_hor/g_ver_tx_type, which inv_transform_1d_c
 * dispatches to inv_txfm_fdst_sizeN_c (tx_kernel_fdst_sizeN). */
static const int *fdst_for(int n) {
  switch (n) {
    case 4: return &tx_kernel_fdst_size4[INV_TXFM][0][0];
    case 8: return &tx_kernel_fdst_size8[INV_TXFM][0][0];
    default: return &tx_kernel_fdst_size16[INV_TXFM][0][0];
  }
}

/* The "ADST" side of the AV2 primary tx types is inv_txfm_adst_sizeN_c,
 * which is only defined up to 16 (g_ver_tx_type[ADST_DCT] == ADST). */
static const int *adst_for(int n) {
  switch (n) {
    case 4: return &tx_kernel_adst_size4[INV_TXFM][0][0];
    case 8: return &tx_kernel_adst_size8[INV_TXFM][0][0];
    default: return &tx_kernel_adst_size16[INV_TXFM][0][0];
  }
}

/* DDTX uses tx_kernel_ddtx_sizeN; FDDT is the same matrix with the columns
 * reversed (see inv_txfm_fddt_sizeN_c). */
static int g_ddtx[2][32 * 32];

static const int *ddtx_for(int n, int slot, int flipped) {
  const int *m = n == 8 ? &tx_kernel_ddtx_size8[INV_TXFM][0][0]
                        : &tx_kernel_ddtx_size16[INV_TXFM][0][0];
  memset(g_ddtx[slot], 0, sizeof(g_ddtx[slot]));
  for (int r = 0; r < n; r++) {
    for (int c = 0; c < n; c++) {
      g_ddtx[slot][r * n + c] = m[r * n + (flipped ? n - 1 - c : c)];
    }
  }
  return g_ddtx[slot];
}

static int check_block(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_itxfm *it, int w, int h,
                       TX_SIZE tx_size, PRIMARY_TX_TYPE ttype, int use_ddt,
                       const int *mat_row, const int *mat_col,
                       int *failures) {
  char err[AVM_GPU_CUDA_ERR_LEN];
  const int n = w * h;
  uint16_t *ref = malloc(sizeof(uint16_t) * STRIDE * H);
  uint16_t *gpu = malloc(sizeof(uint16_t) * STRIDE * H);
  int32_t *coeffs = malloc((size_t)BLOCKS * n * sizeof(*coeffs));
  uint32_t *pos = malloc(BLOCKS * sizeof(*pos));
  int *slots = NULL;
  if (!ref || !gpu || !coeffs || !pos) return -1;

  for (int y = 0; y < H; y++) {
    for (int x = 0; x < STRIDE; x++) {
      ref[y * STRIDE + x] = (uint16_t)(rnd() & 0x3ff);
    }
  }
  memcpy(gpu, ref, sizeof(uint16_t) * STRIDE * H);

  /* Blocks must not overlap: inv_txfm_c adds into the prediction in call
   * order, so a later block covering the same pixels depends on the earlier
   * one, which a single parallel dispatch cannot reproduce. */
  const int gx = W / w, gy = H / h;
  const int blocks = BLOCKS < gx * gy ? BLOCKS : gx * gy;
  slots = malloc((size_t)gx * gy * sizeof(*slots));
  if (!slots) return -1;
  for (int i = 0; i < gx * gy; i++) slots[i] = i;
  for (int i = 0; i < blocks; i++) {
    const int pick = i + (int)(rnd() % (unsigned)(gx * gy - i));
    const int t = slots[i];
    slots[i] = slots[pick];
    slots[pick] = t;
    const int x = (slots[i] % gx) * w;
    const int y = (slots[i] / gx) * h;
    pos[i] = (uint32_t)(y * STRIDE + x);
    for (int k = 0; k < n; k++) {
      coeffs[(size_t)i * n + k] = (int32_t)(rnd() % 8193) - 4096;
    }
  }

  TxfmParam param;
  memset(&param, 0, sizeof(param));
  param.tx_size = tx_size;
  param.primary_tx_type = ttype;
  param.bd = BD;
  param.eob = n;
  param.lossless = 0;
  param.use_ddt = use_ddt;
  param.is_inter = 0;

  const double t0 = now_ms();
  for (int i = 0; i < blocks; i++) {
    inv_txfm_c(coeffs + (size_t)i * n, ref + pos[i], STRIDE, &param);
  }
  const double cpu_ms = now_ms() - t0;

  const double t1 = now_ms();
  if (avm_gpu_cuda_itxfm_add_tx(ctx, it, coeffs, pos, blocks, w, h, BD, mat_row,
                             mat_col, gpu, STRIDE, H, err) != 0) {
    fprintf(stderr, "avm_gpu cuda itxfm: %s\n", err);
    free(ref);
    free(gpu);
    free(coeffs);
    free(pos);
    free(slots);
    return -1;
  }
  const double gpu_ms = now_ms() - t1;

  int diff = 0;
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < STRIDE; x++) {
      if (ref[y * STRIDE + x] != gpu[y * STRIDE + x]) {
        if (diff < 3) {
          printf("  %dx%d (%d,%d): gpu %u != cpu %u\n", w, h, x, y,
                 gpu[y * STRIDE + x], ref[y * STRIDE + x]);
        }
        diff++;
      }
    }
  }
  *failures += diff != 0;
  printf("%2dx%-3d %-10s %6d %7.3f %7.3f %s\n", w, h,
         use_ddt            ? "DDT"
         : ttype == DCT_DCT ? "DCT_DCT"
         : ttype == ADST_DCT ? "ADST_DCT"
         : ttype == DCT_ADST ? "DCT_ADST"
         : ttype == ADST_ADST ? "ADST_ADST"
         : ttype == IDTX      ? "IDTX"
         : ttype == V_DCT     ? "V_DCT"
         : ttype == H_DCT     ? "H_DCT"
         : ttype == V_ADST        ? "V_ADST"
         : ttype == H_ADST        ? "H_ADST"
         : ttype == FLIPADST_DCT  ? "FLIP_DCT"
         : ttype == DCT_FLIPADST  ? "DCT_FLIP"
         : ttype == FLIPADST_FLIPADST ? "FLIP_FLIP"
         : ttype == ADST_FLIPADST ? "ADST_FLIP"
                                  : "FLIP_ADST",
         blocks, cpu_ms, gpu_ms, diff ? "MISMATCH" : "ok");

  free(ref);
  free(gpu);
  free(coeffs);
  free(pos);
  free(slots);
  return 0;
}

/* 64-wide/tall blocks: inv_txfm_c() runs the 1D pass at 32 samples per axis
 * (min(32, tx_w)) and then replicates each output sample twice. */
static int check_block64(avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_itxfm *it, int txw, int txh,
                         TX_SIZE tx_size, int *failures) {
  char err[AVM_GPU_CUDA_ERR_LEN];
  const int tw = txw > 32 ? 32 : txw;
  const int th = txh > 32 ? 32 : txh;
  const int n = txw * txh;
  uint16_t *ref = malloc(sizeof(uint16_t) * STRIDE * H);
  uint16_t *gpu = malloc(sizeof(uint16_t) * STRIDE * H);
  int32_t *coeffs = malloc((size_t)BLOCKS * n * sizeof(*coeffs));
  uint32_t *pos = malloc(BLOCKS * sizeof(*pos));
  if (!ref || !gpu || !coeffs || !pos) return -1;

  for (int y = 0; y < H; y++) {
    for (int x = 0; x < STRIDE; x++) ref[y * STRIDE + x] = (uint16_t)(rnd() & 0x3ff);
  }
  memcpy(gpu, ref, sizeof(uint16_t) * STRIDE * H);

  const int gx = W / txw, gy = H / txh;
  int blocks = gx * gy;
  if (blocks > BLOCKS) blocks = BLOCKS;
  for (int i = 0; i < blocks; i++) {
    const int x = (i % gx) * txw;
    const int y = (i / gx) * txh;
    pos[i] = (uint32_t)(y * STRIDE + x);
    for (int k = 0; k < n; k++) {
      coeffs[(size_t)i * n + k] = (int32_t)(rnd() % 8193) - 4096;
    }
  }

  TxfmParam param;
  memset(&param, 0, sizeof(param));
  param.tx_size = tx_size;
  param.primary_tx_type = DCT_DCT;
  param.bd = BD;
  param.eob = n;
  param.lossless = 0;
  param.use_ddt = 0;
  param.is_inter = 0;

  const double t0 = now_ms();
  for (int i = 0; i < blocks; i++) {
    inv_txfm_c(coeffs + (size_t)i * n, ref + pos[i], STRIDE, &param);
  }
  const double cpu_ms = now_ms() - t0;

  const double t1 = now_ms();
  if (avm_gpu_cuda_itxfm_add_tx(ctx, it, coeffs, pos, blocks, txw, txh, BD,
                           matrix_for(tw), matrix_for(th), gpu, STRIDE, H,
                           err) != 0) {
    fprintf(stderr, "avm_gpu cuda itxfm: %s\n", err);
    return -1;
  }
  const double gpu_ms = now_ms() - t1;

  int diff = 0;
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < STRIDE; x++) {
      if (ref[y * STRIDE + x] != gpu[y * STRIDE + x]) {
        if (diff < 3) {
          printf("  %dx%d (%d,%d): gpu %u != cpu %u\n", txw, txh, x, y,
                 gpu[y * STRIDE + x], ref[y * STRIDE + x]);
        }
        diff++;
      }
    }
  }
  *failures += diff != 0;
  printf("%2dx%-3d %-10s %6d %7.3f %7.3f %s\n", txw, txh, "DCT_DCT(64)",
         blocks, cpu_ms, gpu_ms, diff ? "MISMATCH" : "ok");
  free(ref);
  free(gpu);
  free(coeffs);
  free(pos);
  return 0;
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
  static const struct {
    int w, h;
    TX_SIZE tx;
  } kSizes[] = {
    { 4, 4, TX_4X4 },     { 8, 8, TX_8X8 },     { 16, 16, TX_16X16 },
    { 32, 32, TX_32X32 }, { 4, 8, TX_4X8 },     { 8, 4, TX_8X4 },
    { 8, 16, TX_8X16 },   { 16, 8, TX_16X8 },   { 4, 16, TX_4X16 },
    { 16, 4, TX_16X4 },   { 16, 32, TX_16X32 }, { 32, 16, TX_32X16 },
    { 4, 32, TX_4X32 },   { 32, 4, TX_32X4 },   { 8, 32, TX_8X32 },
    { 32, 8, TX_32X8 },
  };

  char err[AVM_GPU_CUDA_ERR_LEN];
  avm_gpu_cuda_ctx *ctx = NULL;
  if (avm_gpu_cuda_ctx_create(&ctx, err) != 0) {
    fprintf(stderr, "avm_gpu: %s\n", err);
    return 77; /* skip: no CUDA device */
  }
  avm_gpu_cuda_itxfm *it = NULL;
  if (avm_gpu_cuda_itxfm_create(ctx, &it, err) != 0) {
    fprintf(stderr, "avm_gpu cuda itxfm: %s\n", err);
    avm_gpu_cuda_ctx_destroy(ctx);
    return 1;
  }
  printf("device: %s\n", avm_gpu_cuda_device_name(ctx));
  printf("%-5s %-10s %6s %7s %7s %s\n", "block", "tx type", "blocks", "cpu ms",
         "gpu ms", "parity");

  int failures = 0;
  for (size_t i = 0; i < sizeof(kSizes) / sizeof(kSizes[0]); i++) {
    if (check_block(ctx, it, kSizes[i].w, kSizes[i].h, kSizes[i].tx, DCT_DCT,
                    0, matrix_for(kSizes[i].w), matrix_for(kSizes[i].h),
                    &failures) != 0) {
      return 1;
    }
  }

  /* DST7 ("ADST") combinations; the row pass and the column pass can each be
   * DCT2 or DST7, exactly as g_hor_tx_type/g_ver_tx_type select them. */
  static const struct {
    int w, h;
    TX_SIZE tx;
    PRIMARY_TX_TYPE ttype;
    int row_fdst, col_fdst;
  } kAdst[] = {
    { 4, 4, TX_4X4, ADST_DCT, 0, 1 },   { 8, 8, TX_8X8, ADST_DCT, 0, 1 },
    { 16, 16, TX_16X16, ADST_DCT, 0, 1 }, { 4, 8, TX_4X8, ADST_DCT, 0, 1 },
    { 8, 4, TX_8X4, ADST_DCT, 0, 1 },   { 8, 16, TX_8X16, ADST_DCT, 0, 1 },
    { 16, 8, TX_16X8, ADST_DCT, 0, 1 }, { 4, 16, TX_4X16, ADST_DCT, 0, 1 },
    { 16, 4, TX_16X4, ADST_DCT, 0, 1 }, { 4, 4, TX_4X4, DCT_ADST, 1, 0 },
    { 8, 8, TX_8X8, DCT_ADST, 1, 0 },   { 16, 16, TX_16X16, DCT_ADST, 1, 0 },
    { 4, 8, TX_4X8, DCT_ADST, 1, 0 },   { 8, 16, TX_8X16, DCT_ADST, 1, 0 },
    { 4, 16, TX_4X16, DCT_ADST, 1, 0 }, { 4, 4, TX_4X4, ADST_ADST, 1, 1 },
    { 8, 8, TX_8X8, ADST_ADST, 1, 1 },  { 16, 16, TX_16X16, ADST_ADST, 1, 1 },
    { 4, 8, TX_4X8, ADST_ADST, 1, 1 },  { 8, 16, TX_8X16, ADST_ADST, 1, 1 },
    /* identity combinations: 2 = IDTX per pass */
    { 4, 4, TX_4X4, IDTX, 2, 2 },       { 8, 8, TX_8X8, IDTX, 2, 2 },
    { 16, 16, TX_16X16, IDTX, 2, 2 },   { 4, 8, TX_4X8, IDTX, 2, 2 },
    { 8, 16, TX_8X16, IDTX, 2, 2 },     { 4, 16, TX_4X16, IDTX, 2, 2 },
    { 4, 4, TX_4X4, V_DCT, 2, 0 },      { 8, 8, TX_8X8, V_DCT, 2, 0 },
    { 16, 16, TX_16X16, V_DCT, 2, 0 },  { 4, 8, TX_4X8, V_DCT, 2, 0 },
    { 4, 4, TX_4X4, H_DCT, 0, 2 },      { 8, 8, TX_8X8, H_DCT, 0, 2 },
    { 16, 16, TX_16X16, H_DCT, 0, 2 },  { 8, 16, TX_8X16, H_DCT, 0, 2 },
    { 4, 4, TX_4X4, V_ADST, 2, 1 },     { 8, 8, TX_8X8, V_ADST, 2, 1 },
    { 16, 16, TX_16X16, V_ADST, 2, 1 }, { 4, 4, TX_4X4, H_ADST, 1, 2 },
    { 8, 8, TX_8X8, H_ADST, 1, 2 },     { 16, 16, TX_16X16, H_ADST, 1, 2 },
    /* FLIPADST combinations: 3 = fdst per pass */
    { 4, 4, TX_4X4, FLIPADST_DCT, 0, 3 },  { 8, 8, TX_8X8, FLIPADST_DCT, 0, 3 },
    { 16, 16, TX_16X16, FLIPADST_DCT, 0, 3 },
    { 4, 8, TX_4X8, FLIPADST_DCT, 0, 3 },  { 8, 16, TX_8X16, FLIPADST_DCT, 0, 3 },
    { 4, 4, TX_4X4, DCT_FLIPADST, 3, 0 },  { 8, 8, TX_8X8, DCT_FLIPADST, 3, 0 },
    { 16, 16, TX_16X16, DCT_FLIPADST, 3, 0 },
    { 4, 8, TX_4X8, DCT_FLIPADST, 3, 0 },  { 8, 16, TX_8X16, DCT_FLIPADST, 3, 0 },
    { 4, 4, TX_4X4, FLIPADST_FLIPADST, 3, 3 },
    { 8, 8, TX_8X8, FLIPADST_FLIPADST, 3, 3 },
    { 16, 16, TX_16X16, FLIPADST_FLIPADST, 3, 3 },
    { 4, 8, TX_4X8, FLIPADST_FLIPADST, 3, 3 },
    { 4, 4, TX_4X4, ADST_FLIPADST, 3, 1 }, { 8, 8, TX_8X8, ADST_FLIPADST, 3, 1 },
    { 16, 16, TX_16X16, ADST_FLIPADST, 3, 1 },
    { 4, 4, TX_4X4, FLIPADST_ADST, 1, 3 }, { 8, 8, TX_8X8, FLIPADST_ADST, 1, 3 },
    { 16, 16, TX_16X16, FLIPADST_ADST, 1, 3 },
  };
  for (size_t i = 0; i < sizeof(kAdst) / sizeof(kAdst[0]); i++) {
    const int *mrow = kAdst[i].row_fdst == 1 ? adst_for(kAdst[i].w)
                      : kAdst[i].row_fdst == 2 ? NULL /* idtx below */
                      : kAdst[i].row_fdst == 3 ? fdst_for(kAdst[i].w)
                                               : matrix_for(kAdst[i].w);
    const int *mcol = kAdst[i].col_fdst == 1 ? adst_for(kAdst[i].h)
                      : kAdst[i].col_fdst == 2 ? NULL
                      : kAdst[i].col_fdst == 3 ? fdst_for(kAdst[i].h)
                                               : matrix_for(kAdst[i].h);
    const int *mrow_i =
        kAdst[i].row_fdst == 2 ? idtx_for(kAdst[i].w, 0) : mrow;
    const int *mcol_i =
        kAdst[i].col_fdst == 2 ? idtx_for(kAdst[i].h, 1) : mcol;
    mrow = mrow_i;
    mcol = mcol_i;
    if (check_block(ctx, it, kAdst[i].w, kAdst[i].h, kAdst[i].tx,
                    kAdst[i].ttype, 0, mrow, mcol, &failures) != 0) {
      return 1;
    }
  }

  /* DDT: with use_ddt the 8/16-point DST7 (ADST) and DCT8 (FLIPADST) kernels
   * are replaced by DDTX and FDDT respectively (REPLACE_ADST8/16 == 1,
   * REPLACE_ADST4 == 0). */
  static const struct {
    int w, h;
    TX_SIZE tx;
    PRIMARY_TX_TYPE ttype;
    int row, col; /* 0 DCT, 4 DDTX, 5 FDDT, 1 ADST */
  } kDdt[] = {
    { 8, 8, TX_8X8, ADST_DCT, 0, 4 },         { 8, 8, TX_8X8, DCT_ADST, 4, 0 },
    { 8, 8, TX_8X8, ADST_ADST, 4, 4 },        { 16, 16, TX_16X16, ADST_DCT, 0, 4 },
    { 16, 16, TX_16X16, DCT_ADST, 4, 0 },     { 16, 16, TX_16X16, ADST_ADST, 4, 4 },
    { 8, 8, TX_8X8, FLIPADST_DCT, 0, 5 },     { 8, 8, TX_8X8, DCT_FLIPADST, 5, 0 },
    { 8, 8, TX_8X8, FLIPADST_FLIPADST, 5, 5 },
    { 16, 16, TX_16X16, FLIPADST_FLIPADST, 5, 5 },
    { 8, 8, TX_8X8, ADST_FLIPADST, 5, 4 },    { 8, 8, TX_8X8, FLIPADST_ADST, 4, 5 },
    { 8, 16, TX_8X16, ADST_ADST, 4, 4 },      { 16, 8, TX_16X8, FLIPADST_FLIPADST, 5, 5 },
    /* 4x4 keeps ADST: REPLACE_ADST4 is 0 in this build. */
    { 4, 4, TX_4X4, ADST_DCT, 0, 1 },
  };
  for (size_t i = 0; i < sizeof(kDdt) / sizeof(kDdt[0]); i++) {
    const int *mrow = kDdt[i].row == 4   ? ddtx_for(kDdt[i].w, 0, 0)
                      : kDdt[i].row == 5 ? ddtx_for(kDdt[i].w, 0, 1)
                      : kDdt[i].row == 1 ? adst_for(kDdt[i].w)
                                         : matrix_for(kDdt[i].w);
    const int *mcol = kDdt[i].col == 4   ? ddtx_for(kDdt[i].h, 1, 0)
                      : kDdt[i].col == 5 ? ddtx_for(kDdt[i].h, 1, 1)
                      : kDdt[i].col == 1 ? adst_for(kDdt[i].h)
                                         : matrix_for(kDdt[i].h);
    if (check_block(ctx, it, kDdt[i].w, kDdt[i].h, kDdt[i].tx, kDdt[i].ttype,
                    1, mrow, mcol, &failures) != 0) {
      return 1;
    }
  }

  /* 64-wide/tall transforms: 32-sample 1D pass + 2x replicate. */
  static const struct {
    int txw, txh;
    TX_SIZE tx;
  } kSizes64[] = {
    { 64, 64, TX_64X64 }, { 64, 32, TX_64X32 }, { 32, 64, TX_32X64 },
    { 64, 16, TX_64X16 }, { 16, 64, TX_16X64 }, { 64, 8, TX_64X8 },
    { 8, 64, TX_8X64 },   { 64, 4, TX_64X4 },   { 4, 64, TX_4X64 },
  };
  for (size_t i = 0; i < sizeof(kSizes64) / sizeof(kSizes64[0]); i++) {
    if (check_block64(ctx, it, kSizes64[i].txw, kSizes64[i].txh,
                      kSizes64[i].tx, &failures) != 0) {
      return 1;
    }
  }

  avm_gpu_cuda_itxfm_destroy(ctx, it);
  avm_gpu_cuda_ctx_destroy(ctx);
  printf("\n%s\n", failures ? "FAILED" : "ALL PARITY CASES PASSED");
  return failures ? 1 : 0;
}
