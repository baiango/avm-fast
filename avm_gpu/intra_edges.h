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

#ifndef AVM_AVM_GPU_INTRA_EDGES_H_
#define AVM_AVM_GPU_INTRA_EDGES_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Values match the backends' intra mode enums (DC 0 ... PAETH 9). */
#define AVM_GPU_INTRA_MODE_DC 0
#define AVM_GPU_INTRA_MODE_DC_LEFT 3
#define AVM_GPU_INTRA_MODE_DC_TOP 4
#define AVM_GPU_INTRA_MODE_DC_128 5

/*
 * Host-side helpers shared by every backend: neither depends on the API, only
 * on AVM's intra rules.
 *
 * avm_gpu_intra_auto_mode() applies the availability rule (no neighbours ->
 * DC_128, one side -> DC_LEFT/DC_TOP) and the edge builder fills above/left from
 * the plane, clamping reads at the frame edge, so the kernels only ever see
 * prepared edges.
 */
int avm_gpu_intra_auto_mode(int has_above, int has_left);

void avm_gpu_intra_edges(const uint16_t *plane, int stride, int x, int y,
                         int bw, int bh, int frame_w, int frame_h, int bd,
                         int has_above, int has_left, uint16_t *above,
                         uint16_t *left);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_INTRA_EDGES_H_
