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

#include "avm_gpu/cuda/cuda_pcwiener.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef AVM_GPU_CUDA_PCWIENER_PTX_PATH
#error "AVM_GPU_CUDA_PCWIENER_PTX_PATH must be set by the build"
#endif
#ifndef AVM_GPU_CUDA_PCWCLS_PTX_PATH
#error "AVM_GPU_CUDA_PCWCLS_PTX_PATH must be set by the build"
#endif

typedef struct avm_gpu_cuda_pcwiener_geo {
  int diff;
  int pos;
} avm_gpu_cuda_pcwiener_geo;

typedef struct avm_gpu_cuda_pcwiener_kparams {
  int width, height, stride, dst_stride, lead_rows, lead_cols, bd;
  int cid_stride, num_sym, singleton_index, prec_bits, num_taps, count;
  int use_skip;
} avm_gpu_cuda_pcwiener_kparams;

int avm_gpu_cuda_pcwiener_create(avm_gpu_cuda_ctx *ctx,
                                 avm_gpu_cuda_pcwiener **out,
                                 char err[AVM_GPU_CUDA_ERR_LEN]) {
  *out = NULL;
  avm_gpu_cuda_pcwiener *pc = calloc(1, sizeof(*pc));
  if (!pc) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  if (avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_PCWIENER_PTX_PATH,
                               "avm_gpu_cuda_pcwiener", &pc->kernel, err) != 0 ||
      avm_gpu_cuda_kernel_load(ctx, AVM_GPU_CUDA_PCWCLS_PTX_PATH,
                               "avm_gpu_cuda_pcwcls", &pc->cls_kernel,
                               err) != 0) {
    avm_gpu_cuda_kernel_free(&pc->kernel);
  avm_gpu_cuda_kernel_free(&pc->cls_kernel);
    free(pc);
    return -1;
  }
  *out = pc;
  return 0;
}

void avm_gpu_cuda_pcwiener_destroy(avm_gpu_cuda_ctx *ctx,
                                   avm_gpu_cuda_pcwiener *pc) {
  (void)ctx;
  if (!pc) return;
  avm_gpu_cuda_kernel_free(&pc->kernel);
  avm_gpu_cuda_kernel_free(&pc->cls_kernel);
  avm_gpu_cuda_buf_free(&pc->img);
  avm_gpu_cuda_buf_free(&pc->cid);
  avm_gpu_cuda_buf_free(&pc->sel);
  avm_gpu_cuda_buf_free(&pc->flt);
  avm_gpu_cuda_buf_free(&pc->geo);
  avm_gpu_cuda_buf_free(&pc->dst);
  avm_gpu_cuda_buf_free(&pc->skip);
  free(pc);
}

int avm_gpu_cuda_pcwiener_filter(avm_gpu_cuda_ctx *ctx,
                                 avm_gpu_cuda_pcwiener *pc,
                                 const avm_gpu_cuda_pcwiener_params *params,
                                 const uint16_t *dgd, const uint8_t *class_id,
                                 const uint8_t *filter_selector,
                                 const int16_t *filters, uint16_t *dst,
                                 char err[AVM_GPU_CUDA_ERR_LEN]) {
  const int w = params->width, h = params->height;
  if (w <= 0 || h <= 0 || params->stride < w + 2 * params->lead_cols ||
      params->rows < h + 2 * params->lead_rows || params->num_sym <= 0 ||
      params->num_sym > 24 || !params->config) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "invalid geometry");
    return -1;
  }
  if (!dgd || !class_id || !filter_selector || !filters || !dst) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "invalid arguments");
    return -1;
  }

  /* Tap geometry exactly as av2_convolve_symmetric_highbd_c() builds it: the
   * even config entries are the symmetric pairs. */
  avm_gpu_cuda_pcwiener_geo geo[24];
  for (int k = 0; k < params->num_sym; k++) {
    const int r = params->config[2 * k][0];
    const int c = params->config[2 * k][1];
    geo[k].diff = r * params->stride + c;
    geo[k].pos = params->config[2 * k][2];
  }

  const size_t img_n = (size_t)params->rows * (size_t)params->stride;
  const size_t cid_n = (size_t)((h + 3) / 4) * (size_t)params->class_id_stride;
  const size_t filter_words = (size_t)params->num_taps * 256;

  /* dgd points at the visible origin; the plane is uploaded from the border so
   * the kernel's origin is lead_rows * stride + lead_cols, as in the C. */
  const uint16_t *plane =
      dgd - (size_t)params->lead_rows * params->stride - params->lead_cols;
  if (avm_gpu_cuda_upload(ctx, plane, img_n * sizeof(uint16_t), &pc->img,
                          err) != 0)
    return -1;

  /* Class ids, selector and skip mask arrive as bytes; the kernel takes ints. */
  unsigned int *tmp = malloc((cid_n > 256 ? cid_n : 256) * sizeof(*tmp));
  if (!tmp) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  for (size_t i = 0; i < cid_n; i++) tmp[i] = class_id[i];
  int rc = avm_gpu_cuda_upload(ctx, tmp, cid_n * sizeof(*tmp), &pc->cid, err);
  if (rc == 0) {
    for (int i = 0; i < 256; i++) tmp[i] = filter_selector[i];
    rc = avm_gpu_cuda_upload(ctx, tmp, 256 * sizeof(*tmp), &pc->sel, err);
  }
  if (rc == 0 && params->skip_block) {
    for (size_t i = 0; i < cid_n; i++) tmp[i] = params->skip_block[i];
    rc = avm_gpu_cuda_upload(ctx, tmp, cid_n * sizeof(*tmp), &pc->skip, err);
  } else if (rc == 0) {
    memset(tmp, 0, cid_n * sizeof(*tmp));
    rc = avm_gpu_cuda_upload(ctx, tmp, cid_n * sizeof(*tmp), &pc->skip, err);
  }
  free(tmp);
  if (rc != 0) return -1;

  const size_t flt_bytes = filter_words * sizeof(int32_t);
  int32_t *fl = malloc(flt_bytes);
  if (!fl) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    return -1;
  }
  for (size_t i = 0; i < filter_words; i++) fl[i] = filters[i];
  rc = avm_gpu_cuda_upload(ctx, fl, flt_bytes, &pc->flt, err);
  free(fl);
  if (rc != 0) return -1;
  if (avm_gpu_cuda_upload(ctx, geo, sizeof(geo), &pc->geo, err) != 0)
    return -1;

  /* The destination comes in with its border (the filter only rewrites the
   * visible area, and the gate checks that the border is untouched). */
  const uint16_t *dst_plane_in = dst - (size_t)params->lead_rows *
                                           params->dst_stride -
                                 params->lead_cols;
  const size_t dst_bytes = img_n * sizeof(uint16_t);
  if (avm_gpu_cuda_upload(ctx, dst_plane_in, dst_bytes, &pc->dst, err) != 0)
    return -1;

  const avm_gpu_cuda_pcwiener_kparams p = {
    w,
    h,
    params->stride,
    params->dst_stride,
    params->lead_rows,
    params->lead_cols,
    params->bd,
    params->class_id_stride,
    params->num_sym,
    params->singleton_index,
    params->prec_bits,
    params->num_taps,
    w * h,
    params->skip_block ? 1 : 0
  };
  CUdeviceptr img = pc->img.ptr, cid = pc->cid.ptr, sel = pc->sel.ptr,
              flt = pc->flt.ptr, geod = pc->geo.ptr, outimg = pc->dst.ptr,
              skipd = pc->skip.ptr;
  void *args[] = { &img, &cid,  &sel, &flt, &geod,
                   &outimg, &skipd, (void *)&p };
  const unsigned block = 128;
  const unsigned grid = (unsigned)((w * h + (int)block - 1) / (int)block);
  if (avm_gpu_cuda_launch(ctx, &pc->kernel, grid, block, args, 0, err) != 0)
    return -1;
  /* dst points at the visible origin; the plane comes back with its border. */
  uint16_t *dst_plane = dst - (size_t)params->lead_rows * params->dst_stride -
                        params->lead_cols;
  if (avm_gpu_cuda_download(ctx, &pc->dst, dst_plane, dst_bytes, err) != 0)
    return -1;
  return 0;
}

typedef struct avm_gpu_cuda_pcwcls_kparams {
  int width, height, stride, lead_rows, lead_cols, tskip_stride, use_tskip;
  int bd, cell_stride, cell_count, prec_feature, thr_shift, origin;
} avm_gpu_cuda_pcwcls_kparams;

int avm_gpu_cuda_pcwiener_classify(
    avm_gpu_cuda_ctx *ctx, avm_gpu_cuda_pcwiener *pc,
    const avm_gpu_cuda_pcwiener_classify_params *params, const uint16_t *dgd,
    const uint8_t *tskip, uint8_t *class_id, char err[AVM_GPU_CUDA_ERR_LEN]) {
  if (!params || !dgd || !class_id || !params->qval_lut ||
      !params->normalizers || !params->thresholds || !params->lut_to_class) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "invalid arguments");
    return -1;
  }
  const int w = params->width, h = params->height;
  if (w < 4 || h < 4 || params->stride < w + 2 + params->lead_cols ||
      params->rows < h + 2 + params->lead_rows || params->lead_rows < 1 ||
      params->cell_stride * 4 < w || params->cell_rows * 4 < h) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "invalid geometry");
    return -1;
  }
  const int use_tskip = params->tskip_stride > 0 && tskip != NULL;
  const size_t img_n = (size_t)params->rows * (size_t)params->stride;
  const size_t tsk_n =
      use_tskip ? (size_t)params->cell_rows * params->tskip_stride : 4;
  const size_t cell_n = (size_t)params->cell_stride * params->cell_rows;

  avm_gpu_cuda_buf lut = { 0, 0 }, norm = { 0, 0 }, thr = { 0, 0 },
                  lutcls = { 0, 0 }, out = { 0, 0 };
  int rc = 0;

  /* dgd points at the visible origin; the plane is uploaded from the border so
   * that the kernel's origin is lead_rows * stride + lead_cols. */
  const uint16_t *plane =
      dgd - (size_t)params->lead_rows * params->stride - params->lead_cols;
  if (rc == 0)
    rc = avm_gpu_cuda_upload(ctx, plane, img_n * sizeof(uint16_t), &pc->img,
                             err);

  unsigned int *tmp = malloc((tsk_n > 4096 ? tsk_n : 4096) * sizeof(*tmp));
  if (!tmp) {
    snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
    rc = -1;
  }
  if (rc == 0) {
    for (size_t i = 0; i < tsk_n; i++) tmp[i] = use_tskip ? tskip[i] : 0u;
    rc = avm_gpu_cuda_upload(ctx, tmp, tsk_n * sizeof(*tmp), &pc->skip, err);
  }
  if (rc == 0) {
    rc = avm_gpu_cuda_upload(ctx, params->qval_lut, 256 * 4 * sizeof(int32_t),
                             &lut, err);
  }
  if (rc == 0)
    rc = avm_gpu_cuda_upload(ctx, params->normalizers, 5 * sizeof(int32_t),
                             &norm, err);
  if (rc == 0)
    rc = avm_gpu_cuda_upload(ctx, params->thresholds, 4 * sizeof(int32_t), &thr,
                             err);
  if (rc == 0) {
    for (int i = 0; i < 4096; i++) tmp[i] = params->lut_to_class[i];
    rc = avm_gpu_cuda_upload(ctx, tmp, 4096 * sizeof(*tmp), &lutcls, err);
  }
  free(tmp);
  if (rc == 0)
    rc = avm_gpu_cuda_buf_reserve(ctx, &out, cell_n * sizeof(unsigned int), err);

  if (rc == 0) {
    const avm_gpu_cuda_pcwcls_kparams p = {
      w,
      h,
      params->stride,
      params->lead_rows,
      params->lead_cols,
      use_tskip ? params->tskip_stride : 0,
      use_tskip,
      params->bd,
      params->cell_stride,
      (int)cell_n,
      params->prec_feature,
      params->thr_shift,
      params->lead_rows * params->stride + params->lead_cols
    };
    CUdeviceptr img = pc->img.ptr, tsk = pc->skip.ptr, l = lut.ptr,
                n = norm.ptr, t = thr.ptr, lc = lutcls.ptr, o = out.ptr;
    void *args[] = { &img, &tsk, &l, &n, &t, &lc, &o, (void *)&p };
    const unsigned block = 128;
    const unsigned grid = (unsigned)((cell_n + block - 1) / block);
    rc = avm_gpu_cuda_launch(ctx, &pc->cls_kernel, grid, block, args, 0, err);
  }

  if (rc == 0) {
    unsigned int *res = malloc(cell_n * sizeof(*res));
    if (!res) {
      snprintf(err, AVM_GPU_CUDA_ERR_LEN, "out of memory");
      rc = -1;
    } else {
      rc = avm_gpu_cuda_download(ctx, &out, res, cell_n * sizeof(*res), err);
      if (rc == 0) {
        for (size_t i = 0; i < cell_n; i++) class_id[i] = (uint8_t)res[i];
      }
      free(res);
    }
  }

  avm_gpu_cuda_buf_free(&lut);
  avm_gpu_cuda_buf_free(&norm);
  avm_gpu_cuda_buf_free(&thr);
  avm_gpu_cuda_buf_free(&lutcls);
  avm_gpu_cuda_buf_free(&out);
  return rc;
}
