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
 * Measurement-only inter predictor trace.
 *
 * Off by default. AV2_IVTRACE=1 turns it on (file from AV2_IVTRACE_FILE, cap
 * from AV2_IVTRACE_MAX). It records, for 128x128 inter trials only, one compact
 * record per predictor call (the exact inputs the translation convolve gets) and
 * one summary record per trial with the CPU time of av2_enc_build_inter_predictor.
 * The encoder makes no decisions from it; with the env switch off every entry
 * point below returns immediately.
 */

#ifndef AVM_AVM_GPU_CUDA_IVTRACE_H_
#define AVM_AVM_GPU_CUDA_IVTRACE_H_

#include <stdint.h>

#include "av2/common/blockd.h"
#include "av2/common/reconinter.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AVM_IVTRACE_MAGIC 0x31565449u /* "ITV1" */
#define AVM_IVTRACE_VERSION 1u
#define AVM_IVTRACE_TAPS 8
#define AVM_IVTRACE_HEADER_WORDS 8

enum {
  AVM_IVTRACE_TRIAL = 1,
  AVM_IVTRACE_PREDICTOR = 2,
};

typedef struct avm_ivtrace_record {
  uint32_t magic;
  uint32_t type;
  uint64_t seq;
  int32_t mi_row, mi_col;
  int32_t bsize;
  int32_t plane;
  int32_t ref;
  int32_t mv_row, mv_col; /* 1/16 pel, from the trial's MI */
  int32_t pb_mv_precision;
  int32_t interp_filter; /* mi->interp_fltr */
  int32_t filt_switchable;
  int32_t w, h, bd;
  int32_t subpel_x, subpel_y; /* raw SubpelParams units */
  int32_t xs, ys;             /* raw SubpelParams steps */
  int32_t scaled;
  int32_t is_compound, do_average;
  int32_t comp_type;
  int32_t round0, round1, fwd, bck;
  int32_t taps_x, taps_y;
  int32_t mode; /* InterPredMode */
  int32_t n_pred;
  int32_t ref_stride, ref_width, ref_height;
  int32_t has_payload;
  int32_t payload_w, payload_h; /* block origin sits at (3,3) */
  int32_t frame_w, frame_h;     /* trial position sanity */
  double trial_cpu_us;
  int32_t filter_x[AVM_IVTRACE_TAPS];
  int32_t filter_y[AVM_IVTRACE_TAPS];
} avm_ivtrace_record;

/* Called at entry of av2_enc_build_inter_predictor. Returns nonzero when this
 * call is being traced, so the caller knows to time it. */
int avm_gpu_ivtrace_active(void);

int avm_gpu_ivtrace_trial_begin(const MACROBLOCKD *xd, int bsize, int mi_row,
                                int mi_col, int plane_from);

/* Called at exit with the elapsed wall time of the whole trial. */
void avm_gpu_ivtrace_trial_end(double cpu_us);

/* Called from av2_build_one_inter_predictor, before the predict call. */
void avm_gpu_ivtrace_note_ref(int ref, const MV *mv, int mv_precision);

/* Called from av2_make_inter_predictor with its resolved inputs. */
void avm_gpu_ivtrace_predictor(const InterPredParams *p,
                               const SubpelParams *sp, const uint16_t *src,
                               int src_stride, const uint16_t *dst,
                               int dst_stride);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_CUDA_IVTRACE_H_
