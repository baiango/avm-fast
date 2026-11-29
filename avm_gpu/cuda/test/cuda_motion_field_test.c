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
 * M2 measurement tool: how fast is a batched integer-pel motion field for a
 * whole frame? No encoder change; this is a standalone timing harness.
 *
 * Input is a real pair of frames (default /tmp/hd.y4m, frames 0 and 1, 8-bit
 * I420 widened to uint16 the way the encoder keeps an 8-bit plane), and for
 * each block size (16x16 and 8x8) and each search shape it reports:
 *
 *   a) one launch for the whole frame (all blocks at once),
 *   b) one launch per 128x128 superblock, 15 of them for 640x360,
 *   c) the CPU cost of the identical field, a plain SAD loop.
 *
 * The field itself is the best integer-pel position over the window: full
 * search at 1-pel step over +/-16 (33x33 = 1089 sites), and a 3-level search
 * (4-pel step over +/-32, then 2-pel, then 1-pel; 307 sites).
 *
 * GPU time is reported two ways: the dispatch cost the encoder would pay
 * (launch + spin on the mapped completion word, as avm_gpu_cuda_sad_mapped
 * does) and the device-side span from CUDA events over back-to-back launches.
 * The field the GPU produced is checked against the CPU mirror, so the timing
 * is of the same work on both sides.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cuda.h>

#include "avm_gpu/cuda/cuda_ctx.h"

#ifndef AVM_GPU_CUDA_MF_PTX_PATH
#error "AVM_GPU_CUDA_MF_PTX_PATH must point at motion_field.ptx"
#endif

#define MF_MODE_FULL 0
#define MF_MODE_HIER 1
#define MF_OUT 4
#define SB 128 /* the superblock the encoder would interleave with */

typedef struct {
  int frame_w, frame_h, src_stride, ref_stride, bw, bh;
  int first, count, mode, radius;
  unsigned int seq;
  int pad[3];
} mf_params;

typedef struct {
  int first, count;
} mf_range;

/* One sequence word for the whole process: strictly increasing, so a spin can
 * never match the value a previous dispatch published. */
static unsigned int g_seq;

static double now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

/* ---- input ------------------------------------------------------------- */

/* Reads the Y plane of the next frame of an I420 y4m, widened to uint16. An
 * 8-bit plane in the encoder is a uint16 sample holding 0..255 (the highbd
 * paths read it as such), so widening is the conversion. */
static int read_y_plane(FILE *f, int w, int h, uint16_t *dst, uint8_t *row) {
  char line[256];
  if (!fgets(line, sizeof(line), f)) return -1;
  if (strncmp(line, "FRAME", 5) != 0) return -1;
  for (int y = 0; y < h; y++) {
    if (fread(row, 1, (size_t)w, f) != (size_t)w) return -1;
    for (int x = 0; x < w; x++) dst[(size_t)y * w + x] = (uint16_t)row[x];
  }
  /* Chroma of this frame is skipped: only the luma planes are searched. */
  if (fseek(f, (long)(w / 2) * (long)(h / 2) * 2L, SEEK_CUR) != 0) return -1;
  return 0;
}

static int load_pair(const char *path, int *w, int *h, uint16_t **src,
                     uint16_t **ref) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "avm_gpu mf: cannot open %s\n", path);
    return -1;
  }
  char hdr[256];
  if (!fgets(hdr, sizeof(hdr), f)) {
    fclose(f);
    return -1;
  }
  int fw = 0, fh = 0, fr = 0, fd = 0;
  char ip = '?';
  if (sscanf(hdr, "YUV4MPEG2 W%d H%d F%d:%d I%c", &fw, &fh, &fr, &fd, &ip) <
          5 ||
      fw <= 0 || fh <= 0) {
    fprintf(stderr, "avm_gpu mf: not a y4m header: %s\n", hdr);
    fclose(f);
    return -1;
  }
  /* I is the interlacing mode (p progressive); the chroma layout is C420. */
  if (ip != 'p') {
    fprintf(stderr, "avm_gpu mf: only progressive frames are read: %s\n", hdr);
    fclose(f);
    return -1;
  }
  if (strstr(hdr, "C422") || strstr(hdr, "C444") || strstr(hdr, "Cmono")) {
    fprintf(stderr, "avm_gpu mf: only I420 is read: %s\n", hdr);
    fclose(f);
    return -1;
  }
  uint8_t *row = malloc((size_t)fw);
  uint16_t *a = malloc(sizeof(uint16_t) * (size_t)fw * (size_t)fh);
  uint16_t *b = malloc(sizeof(uint16_t) * (size_t)fw * (size_t)fh);
  if (!row || !a || !b) {
    free(row);
    free(a);
    free(b);
    fclose(f);
    return -1;
  }
  int rc = read_y_plane(f, fw, fh, a, row);
  if (rc == 0) rc = read_y_plane(f, fw, fh, b, row);
  fclose(f);
  free(row);
  if (rc != 0) {
    fprintf(stderr, "avm_gpu mf: %s does not hold two full frames\n", path);
    free(a);
    free(b);
    return -1;
  }
  *w = fw;
  *h = fh;
  *src = a;
  *ref = b;
  return 0;
}

/* ---- the field the CPU computes, and its cost -------------------------- */

static unsigned int cpu_sad(const uint16_t *a, int a_stride, const uint16_t *b,
                            int b_stride, int w, int h) {
  unsigned int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int y = 0; y < h; y++) {
    const uint16_t *p = a + (size_t)y * a_stride;
    const uint16_t *q = b + (size_t)y * b_stride;
    int x = 0;
    for (; x + 4 <= w; x += 4) {
      const int d0 = (int)p[x + 0] - (int)q[x + 0];
      const int d1 = (int)p[x + 1] - (int)q[x + 1];
      const int d2 = (int)p[x + 2] - (int)q[x + 2];
      const int d3 = (int)p[x + 3] - (int)q[x + 3];
      s0 += (unsigned int)(d0 < 0 ? -d0 : d0);
      s1 += (unsigned int)(d1 < 0 ? -d1 : d1);
      s2 += (unsigned int)(d2 < 0 ? -d2 : d2);
      s3 += (unsigned int)(d3 < 0 ? -d3 : d3);
    }
    for (; x < w; x++) {
      const int d = (int)p[x] - (int)q[x];
      s0 += (unsigned int)(d < 0 ? -d : d);
    }
  }
  return s0 + s1 + s2 + s3;
}

/* mf_level() on the CPU: same grid, same visit order, same strict-< rule. */
static void cpu_level(const uint16_t *src, int src_stride,
                      const uint16_t *ref, int rstride, int row, int col,
                      int w, int h, int frame_h, int frame_w, int step, int n,
                      unsigned int *best_sad, int *bd_y, int *bd_x) {
  const int base_y = *bd_y, base_x = *bd_x;
  int win_y = 0, win_x = 0, found = 0;
  for (int i = 0; i < n * n; i++) {
    const int j = i / n;
    const int k = i - j * n;
    const int dy = base_y + (j - n / 2) * step;
    const int dx = base_x + (k - n / 2) * step;
    if (row + dy < 0 || col + dx < 0 || row + dy + h > frame_h ||
        col + dx + w > frame_w)
      continue;
    const unsigned int s =
        cpu_sad(src, src_stride, ref + (size_t)(row + dy) * rstride + col + dx,
                rstride, w, h);
    if (s < *best_sad) {
      *best_sad = s;
      win_y = dy;
      win_x = dx;
      found = 1;
    }
  }
  if (found) {
    *bd_y = win_y;
    *bd_x = win_x;
  }
}

static void cpu_field(const uint16_t *src, const uint16_t *ref, int stride,
                      int frame_w, int frame_h, const int *blk, int nblocks,
                      int bw, int bh, int mode, int radius, int *out) {
  for (int i = 0; i < nblocks; i++) {
    const int row = blk[2 * i + 0];
    const int col = blk[2 * i + 1];
    const int w = bw < frame_w - col ? bw : frame_w - col;
    const int h = bh < frame_h - row ? bh : frame_h - row;
    int dy = 0, dx = 0;
    unsigned int best = 0xffffffffu;
    if (mode == MF_MODE_HIER) {
      cpu_level(src, stride, ref, stride, row, col, w, h, frame_h, frame_w, 4,
                17, &best, &dy, &dx);
      cpu_level(src, stride, ref, stride, row, col, w, h, frame_h, frame_w, 2,
                3, &best, &dy, &dx);
      cpu_level(src, stride, ref, stride, row, col, w, h, frame_h, frame_w, 1,
                3, &best, &dy, &dx);
    } else {
      cpu_level(src, stride, ref, stride, row, col, w, h, frame_h, frame_w, 1,
                2 * radius + 1, &best, &dy, &dx);
    }
    out[MF_OUT * i + 0] = (int)best;
    out[MF_OUT * i + 1] = dy;
    out[MF_OUT * i + 2] = dx;
    out[MF_OUT * i + 3] = row * 65536 + col;
  }
}

/* ---- GPU --------------------------------------------------------------- */

static int mf_launch(avm_gpu_cuda_ctx *ctx, const avm_gpu_cuda_kernel *k,
                     avm_gpu_cuda_buf *src_d, avm_gpu_cuda_buf *ref_d,
                     avm_gpu_cuda_buf *blk_d, avm_gpu_cuda_mapped *res,
                     size_t done_off, avm_gpu_cuda_buf *ctr_d, mf_params p,
                     mf_range r, unsigned threads, int spin, char *err) {
  p.first = r.first;
  p.count = r.count;
  p.seq = ++g_seq;
  CUdeviceptr src_p = src_d->ptr, ref_p = ref_d->ptr, blk_p = blk_d->ptr,
              out_p = res->dev, ctr_p = ctr_d->ptr,
              done_p = res->dev + (CUdeviceptr)done_off;
  void *args[] = { &src_p, &ref_p, &blk_p, &out_p,
                   &ctr_p, &done_p, (void *)&p };
  const unsigned wpc = threads / 32u; /* one warp per block */
  const unsigned grid = ((unsigned)r.count + wpc - 1u) / wpc;
  if (avm_gpu_cuda_launch_2d(ctx, k, grid, 1, threads, 1, args, 0, err) != 0)
    return -1;
  if (!spin) return 0;
  volatile unsigned int *done =
      (volatile unsigned int *)((char *)res->host + done_off);
  for (unsigned spins = 0; *done != p.seq; spins++) {
    if (spins == (1u << 22)) {
      if (avm_gpu_cuda_sync(ctx, err) != 0) return -1;
      if (*done != p.seq) {
        snprintf(err, AVM_GPU_CUDA_ERR_LEN,
                 "motion field dispatch did not complete");
        return -1;
      }
      break;
    }
  }
  return 0;
}

/* Device-side time of the field: back-to-back launches, one event span, so the
 * host's queue filling and the completion spin are outside it. Returns the
 * microseconds one frame of `nr` launches keeps the GPU busy. */
static double mf_kernel_us(avm_gpu_cuda_ctx *ctx, const avm_gpu_cuda_kernel *k,
                           avm_gpu_cuda_buf *src_d, avm_gpu_cuda_buf *ref_d,
                           avm_gpu_cuda_buf *blk_d, avm_gpu_cuda_mapped *res,
                           size_t done_off, avm_gpu_cuda_buf *ctr_d,
                           mf_params p, const mf_range *rs, int nr, int frames,
                           unsigned threads, char *err) {
  CUevent e0 = NULL, e1 = NULL;
  if (cuEventCreate(&e0, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
      cuEventCreate(&e1, CU_EVENT_DEFAULT) != CUDA_SUCCESS) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "cuEventCreate failed");
    return -1;
  }
  float ms = 0.0f;
  /* One warm frame, then the timed span. */
  for (int f = -1; f < frames; f++) {
    if (f == 0) cuEventRecord(e0, NULL);
    for (int i = 0; i < nr; i++) {
      if (mf_launch(ctx, k, src_d, ref_d, blk_d, res, done_off, ctr_d, p, rs[i],
                    threads, 0, err) != 0) {
        cuEventDestroy(e0);
        cuEventDestroy(e1);
        return -1;
      }
    }
  }
  cuEventRecord(e1, NULL);
  cuEventSynchronize(e1);
  cuEventElapsedTime(&ms, e0, e1);
  cuEventDestroy(e0);
  cuEventDestroy(e1);
  return (double)ms * 1e3 / (double)frames;
}

/* What the encoder would pay per frame: launch and spin, `nr` times. */
static double mf_disp_us(avm_gpu_cuda_ctx *ctx, const avm_gpu_cuda_kernel *k,
                         avm_gpu_cuda_buf *src_d, avm_gpu_cuda_buf *ref_d,
                         avm_gpu_cuda_buf *blk_d, avm_gpu_cuda_mapped *res,
                         size_t done_off, avm_gpu_cuda_buf *ctr_d, mf_params p,
                         const mf_range *rs, int nr, unsigned threads,
                         char *err) {
  for (int i = 0; i < nr; i++) /* warm */
    if (mf_launch(ctx, k, src_d, ref_d, blk_d, res, done_off, ctr_d, p, rs[i],
                  threads, 1, err) != 0)
      return -1;
  const double t0 = now_us();
  int frames = 0;
  while (now_us() - t0 < 250e3 || frames < 10) {
    for (int i = 0; i < nr; i++)
      if (mf_launch(ctx, k, src_d, ref_d, blk_d, res, done_off, ctr_d, p,
                    rs[i], threads, 1, err) != 0)
        return -1;
    frames++;
  }
  return (now_us() - t0) / (double)frames;
}

/* ---- blocks ------------------------------------------------------------ */

/* Blocks in 128x128 superblock order, so (b) is one contiguous range of the
 * list per superblock. Returns the list and fills `rs` with the per-superblock
 * ranges. */
static int *build_blocks(int frame_w, int frame_h, int bs, mf_range *rs,
                         int *nr, int *nblocks) {
  const int bx = (frame_w + bs - 1) / bs, by = (frame_h + bs - 1) / bs;
  int *blk = malloc(sizeof(int) * 2 * (size_t)bx * (size_t)by);
  if (!blk) return NULL;
  int n = 0, r = 0;
  for (int sby = 0; sby < frame_h; sby += SB) {
    for (int sbx = 0; sbx < frame_w; sbx += SB) {
      const int first = n;
      for (int y = sby; y < sby + SB && y < frame_h; y += bs)
        for (int x = sbx; x < sbx + SB && x < frame_w; x += bs) {
          blk[2 * n + 0] = y;
          blk[2 * n + 1] = x;
          n++;
        }
      rs[r].first = first;
      rs[r].count = n - first;
      r++;
    }
  }
  *nr = r;
  *nblocks = n;
  return blk;
}

/* ---- main -------------------------------------------------------------- */

int main(int argc, char **argv) {
  const char *path = argc > 1 ? argv[1] : "/tmp/hd.y4m";
  int frame_w = 0, frame_h = 0;
  uint16_t *src = NULL, *ref = NULL;
  if (load_pair(path, &frame_w, &frame_h, &src, &ref) != 0) return 77;

  char err[AVM_GPU_CUDA_ERR_LEN];
  avm_gpu_cuda_ctx *ctx = NULL;
  if (avm_gpu_cuda_ctx_create(&ctx, err) != 0) {
    fprintf(stderr, "avm_gpu mf: %s\n", err);
    return 77; /* skip: no CUDA device */
  }
  avm_gpu_cuda_kernel kernel;
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_MF_PTX_PATH,
                               "avm_gpu_cuda_motion_field", &kernel,
                               err) != 0) {
    fprintf(stderr, "avm_gpu mf kernel: %s\n", err);
    avm_gpu_cuda_ctx_destroy(ctx);
    return 1;
  }

  const int max_blocks = ((frame_w + 7) / 8) * ((frame_h + 7) / 8);
  const size_t plane_bytes = sizeof(uint16_t) * (size_t)frame_w * frame_h;
  avm_gpu_cuda_buf src_d = { 0 }, ref_d = { 0 }, blk_d = { 0 }, ctr_d = { 0 };
  avm_gpu_cuda_mapped res = { 0 };
  if (avm_gpu_cuda_upload(ctx, src, plane_bytes, &src_d, err) != 0 ||
      avm_gpu_cuda_upload(ctx, ref, plane_bytes, &ref_d, err) != 0) {
    fprintf(stderr, "avm_gpu mf upload: %s\n", err);
    return 1;
  }
  const size_t out_bytes = sizeof(int) * MF_OUT * (size_t)max_blocks;
  const size_t done_off = (out_bytes + 63u) & ~(size_t)63u;
  if (avm_gpu_cuda_mapped_create(ctx, done_off + 64, &res, err) != 0) {
    fprintf(stderr, "avm_gpu mf mapped: %s\n", err);
    return 1;
  }
  const unsigned int zero = 0u;
  if (avm_gpu_cuda_buf_reserve(ctx, &ctr_d, sizeof(zero), err) != 0 ||
      avm_gpu_cuda_upload(ctx, &zero, sizeof(zero), &ctr_d, err) != 0) {
    fprintf(stderr, "avm_gpu mf counter: %s\n", err);
    return 1;
  }

  /* What it costs to get a frame's Y plane to the device once, for a reader who
   * wants to add the upload back in. */
  double up_us = 0.0;
  {
    const size_t bytes = plane_bytes;
    avm_gpu_cuda_buf tmp = { 0 };
    for (int i = 0; i < 20; i++) {
      const double t0 = now_us();
      if (avm_gpu_cuda_upload(ctx, ref, bytes, &tmp, err) != 0) {
        fprintf(stderr, "avm_gpu mf plane upload: %s\n", err);
        return 1;
      }
      avm_gpu_cuda_sync(ctx, err);
      const double us = now_us() - t0;
      if (i >= 5) up_us += us / 15.0;
    }
    avm_gpu_cuda_buf_free(&tmp);
  }

  printf("device: %s\n", avm_gpu_cuda_device_name(ctx));
  printf("input: %s, %dx%d Y planes of frames 0 (src) and 1 (ref), widened "
         "to uint16\n", path, frame_w, frame_h);
  printf("plane upload (Y, %.0f KB, blocking): %.1f us\n",
         (double)plane_bytes / 1024.0, up_us);
  /* The floor: one block, one launch. Whatever this costs is the dispatch
   * overhead every launch pays before any block is priced. */
  {
    static const int blk1[2] = { 0, 0 };
    if (avm_gpu_cuda_upload(ctx, blk1, sizeof(blk1), &blk_d, err) != 0) {
      fprintf(stderr, "avm_gpu mf floor list: %s\n", err);
      return 1;
    }
    mf_params fp;
    memset(&fp, 0, sizeof(fp));
    fp.frame_w = frame_w;
    fp.frame_h = frame_h;
    fp.src_stride = frame_w;
    fp.ref_stride = frame_w;
    fp.bw = fp.bh = 16;
    fp.mode = MF_MODE_FULL;
    fp.radius = 16;
    const mf_range one = { 0, 1 };
    mf_range ones[15];
    for (int i = 0; i < 15; i++) ones[i] = one;
    const double one_us = mf_disp_us(ctx, &kernel, &src_d, &ref_d, &blk_d,
                                     &res, done_off, &ctr_d, fp, &one, 1, 128,
                                     err);
    if (one_us < 0) {
      fprintf(stderr, "avm_gpu mf floor (1 launch): %s\n", err);
      return 1;
    }
    const double fifteen_us = mf_disp_us(ctx, &kernel, &src_d, &ref_d, &blk_d,
                                         &res, done_off, &ctr_d, fp, ones, 15,
                                         128, err);
    if (fifteen_us < 0) {
      fprintf(stderr, "avm_gpu mf floor (15 launches): %s\n", err);
      return 1;
    }
    printf("dispatch floor (1 block): %.1f us for 1 launch, %.1f us for 15 "
           "launches (%.1f us/launch)\n", one_us, fifteen_us,
           fifteen_us / 15.0);
    {
      const double k = mf_kernel_us(ctx, &kernel, &src_d, &ref_d, &blk_d, &res,
                                    done_off, &ctr_d, fp, &one, 1, 2, 128, err);
      if (k < 0) {
        fprintf(stderr, "avm_gpu mf floor kern: %s\n", err);
        return 1;
      }
      printf("floor kernel (1 block, events): %.1f us -> launch+spin overhead "
             "%.1f us\n", k, one_us - k);
    }
  }
  printf("\n");

  static const int kBs[2] = { 16, 8 };
  static const char *const kModeName[2] = { "full 1-pel +/-16",
                                            "3-level 4/2/1-pel" };
  static const int kMode[2] = { MF_MODE_FULL, MF_MODE_HIER };
  static const int kSites[2] = { 33 * 33, 17 * 17 + 3 * 3 + 3 * 3 };
  /* Rows: the whole frame in one launch, then one launch per superblock at two
   * CTA sizes (a superblock's blocks are few, so the CTA size decides how much
   * of the card a launch can reach). */
  static const int kRowPart[3] = { 0, 1, 1 };
  static const unsigned kRowThreads[3] = { 128, 128, 32 };

  /* Collected for the totals at the end. */
  double frame_us[2][2][3]; /* [bs][mode][row] dispatch */
  double hcpu_us[2][2];
  int nblocks_out[2][2];
  int bad_out = 0;

  printf("%5s %-18s %6s %7s %8s %5s %9s %9s %9s %9s %8s\n", "bs", "search",
         "sites", "blocks", "launches", "thr", "gpu kern", "gpu disp", "cpu",
         "cpu/gpu", "parity");
  for (int bi = 0; bi < 2; bi++) {
    mf_range rs[256];
    int nr = 0, nblocks = 0;
    int *blk = build_blocks(frame_w, frame_h, kBs[bi], rs, &nr, &nblocks);
    if (!blk) return 1;
    if (avm_gpu_cuda_upload(ctx, blk, sizeof(int) * 2 * (size_t)nblocks, &blk_d,
                            err) != 0) {
      fprintf(stderr, "avm_gpu mf block list: %s\n", err);
      return 1;
    }
    const mf_range whole = { 0, nblocks };
    for (int mi = 0; mi < 2; mi++) {
      mf_params p;
      memset(&p, 0, sizeof(p));
      p.frame_w = frame_w;
      p.frame_h = frame_h;
      p.src_stride = frame_w;
      p.ref_stride = frame_w;
      p.bw = kBs[bi];
      p.bh = kBs[bi];
      p.mode = kMode[mi];
      p.radius = 16;

      /* CPU first: it is also the reference the GPU is checked against. */
      int *cpu = malloc(sizeof(int) * MF_OUT * (size_t)nblocks);
      if (!cpu) return 1;
      double cpu_best = 1e30;
      for (int rep = 0; rep < 5; rep++) {
        const double t0 = now_us();
        cpu_field(src, ref, frame_w, frame_w, frame_h, blk, nblocks, kBs[bi],
                  kBs[bi], kMode[mi], 16, cpu);
        const double us = now_us() - t0;
        if (us < cpu_best) cpu_best = us;
      }

      const int *gpu = (const int *)res.host;
      for (int row = 0; row < 3; row++) {
        const int part = kRowPart[row];
        const unsigned threads = kRowThreads[row];
        const mf_range *r = part ? rs : &whole;
        const int n = part ? nr : 1;
        const double kern = mf_kernel_us(ctx, &kernel, &src_d, &ref_d, &blk_d,
                                         &res, done_off, &ctr_d, p, r, n,
                                         part ? 20 : 40, threads, err);
        if (kern < 0) {
          fprintf(stderr, "avm_gpu mf: %s\n", err);
          return 1;
        }
        const double disp =
            mf_disp_us(ctx, &kernel, &src_d, &ref_d, &blk_d, &res, done_off,
                       &ctr_d, p, r, n, threads, err);
        if (disp < 0) {
          fprintf(stderr, "avm_gpu mf: %s\n", err);
          return 1;
        }
        /* Parity against the CPU field, on the answer this launch left behind
         * (a superblock launch covers every block, so check there). */
        int bad = 0;
        if (part) {
          for (int i = 0; i < nblocks; i++) {
            if (gpu[MF_OUT * i + 0] != cpu[MF_OUT * i + 0] ||
                gpu[MF_OUT * i + 1] != cpu[MF_OUT * i + 1] ||
                gpu[MF_OUT * i + 2] != cpu[MF_OUT * i + 2]) {
              if (bad < 3)
                fprintf(stderr,
                        "  bs %d mode %d block %d (r %d c %d): gpu sad %d mv "
                        "%d,%d | cpu sad %d mv %d,%d\n",
                        kBs[bi], mi, i, blk[2 * i], blk[2 * i + 1],
                        gpu[MF_OUT * i + 0], gpu[MF_OUT * i + 1],
                        gpu[MF_OUT * i + 2], cpu[MF_OUT * i + 0],
                        cpu[MF_OUT * i + 1], cpu[MF_OUT * i + 2]);
              bad++;
            }
          }
        }
        bad_out += bad;
        frame_us[bi][mi][row] = disp;
        nblocks_out[bi][mi] = nblocks;
        printf("%5d %-18s %6d %7d %8d %5u %9.1f %9.1f %9.1f %9.2f %8s\n",
               kBs[bi], kModeName[mi], kSites[mi], nblocks, n, threads, kern,
               disp, row == 0 ? cpu_best : 0.0,
               row == 0 ? cpu_best / disp : 0.0,
               row == 0 ? "(cpu above)" : (bad ? "MISMATCH" : "ok"));
      }
      hcpu_us[bi][mi] = cpu_best;
      if (bad_out) {
        free(cpu);
        free(blk);
        return 1;
      }
      free(cpu);
    }
    free(blk);
  }

  /* ---- what it means for a ten-frame 640x360 encode -------------------- */
  printf("\nthe cpu column is the whole frame's field on one thread; gpu kern "
         "is the device-side span,\n");
  printf("gpu disp is launch + spin, which is what an encoder call pays.\n\n");
  printf("ten-frame 640x360 encode\n");
  printf("%-18s %3s %6s %10s %9s %12s %12s %12s\n", "search", "bs", "blocks",
         "us/blk (1L)", "launch", "field ms (1 L)", "field ms (per sb)",
         "field ms (sb,32)");
  for (int bi = 0; bi < 2; bi++) {
    for (int mi = 0; mi < 2; mi++) {
      const int nb = nblocks_out[bi][mi];
      printf("%-18s %3d %6d %9.3f %9d %12.2f %12.2f %12.2f\n", kModeName[mi],
             kBs[bi], nb, frame_us[bi][mi][0] / (double)nb, 10,
             10.0 * frame_us[bi][mi][0] / 1e3, 10.0 * frame_us[bi][mi][1] / 1e3,
             10.0 * frame_us[bi][mi][2] / 1e3);
    }
  }
  printf(
      "\ncontext: the 73,486 one-search dispatches of a ten-frame 640x360 "
      "encode cost 73,486 x 46 us = %.2f s\n", 73486.0 * 46.0 / 1e6);
  printf("         the CPU full-pel search in that encode costs 1.56 s; the "
         "pristine encode is 18.65 s\n");
  printf("         the field of this frame pair on the CPU costs %.1f ms "
         "(16x16) and %.1f ms (8x8), full search, %.1f ms (16x16) 3-level\n",
         hcpu_us[0][0] / 1e3, hcpu_us[1][0] / 1e3, hcpu_us[0][1] / 1e3);

  avm_gpu_cuda_mapped_free(&res);
  avm_gpu_cuda_buf_free(&src_d);
  avm_gpu_cuda_buf_free(&ref_d);
  avm_gpu_cuda_buf_free(&blk_d);
  avm_gpu_cuda_buf_free(&ctr_d);
  avm_gpu_cuda_kernel_free(&kernel);
  avm_gpu_cuda_ctx_destroy(ctx);
  free(src);
  free(ref);
  return 0;
}
