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

#ifndef AVM_AV2_ENCODER_MODEL_RD_H_
#define AVM_AV2_ENCODER_MODEL_RD_H_

#include <string.h>

#include "avm/avm_integer.h"
#include "av2/encoder/block.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/rdopt_utils.h"
#include "avm_ports/bitops.h"
#include "avm_ports/system_state.h"
#include "av2/common/pred_sse_cache.h"
#include "config/avm_dsp_rtcd.h"

#if HAVE_NEON
int64_t avm_highbd_sse_neon_bd(const uint16_t *a, int a_stride,
                               const uint16_t *b, int b_stride, int width,
                               int height, int bd);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
int avm_highbd_sse_neon_have_dotprod(void);
int64_t avm_highbd_sse_neon_bits8_dotprod(const uint16_t *a, int a_stride,
                                          const uint16_t *b, int b_stride,
                                          int width, int height);
#endif
#endif

static AVM_INLINE int64_t highbd_sse_est(const MACROBLOCKD *xd,
                                         const uint16_t *a, int a_stride,
                                         const uint16_t *b, int b_stride,
                                         int width, int height) {
#if HAVE_NEON
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  if (xd->bd == 8) {
    static int dotprod8 = -1;
    int avail = __atomic_load_n(&dotprod8, __ATOMIC_RELAXED);
    if (avail < 0) {
      avail = avm_highbd_sse_neon_have_dotprod();
      __atomic_store_n(&dotprod8, avail, __ATOMIC_RELAXED);
    }
    if (avail && width >= 32 && (width & 15) == 0) {
      return avm_highbd_sse_neon_bits8_dotprod(a, a_stride, b, b_stride, width,
                                               height);
    }
  }
#endif
  if (xd->bd >= 8 && xd->bd <= 12) {
    return avm_highbd_sse_neon_bd(a, a_stride, b, b_stride, width, height,
                                  xd->bd);
  }
#endif
  return avm_highbd_sse(a, a_stride, b, b_stride, width, height);
}

#ifdef __cplusplus
extern "C" {
#endif

// Each one uses one of the model RD types from ModelRdType enum.
#define MODELRD_TYPE_INTERP_FILTER 1
#define MODELRD_TYPE_TX_SEARCH_PRUNE 1
#define MODELRD_TYPE_MASKED_COMPOUND 1
#define MODELRD_TYPE_INTERINTRA 1
#define MODELRD_TYPE_INTRA 1
#define MODELRD_TYPE_MOTION_MODE_RD 1

typedef void (*model_rd_for_sb_type)(const AV2_COMP *const cpi,
                                     BLOCK_SIZE bsize, MACROBLOCK *x,
                                     MACROBLOCKD *xd, int plane_from,
                                     int plane_to, int *out_rate_sum,
                                     int64_t *out_dist_sum, int *skip_txfm_sb,
                                     int64_t *skip_sse_sb, int *plane_rate,
                                     int64_t *plane_sse, int64_t *plane_dist);
typedef void (*model_rd_from_sse_type)(const AV2_COMP *const cpi,
                                       const MACROBLOCK *const x,
                                       BLOCK_SIZE plane_bsize, int plane,
                                       int64_t sse, int num_samples, int *rate,
                                       int64_t *dist);

static int64_t calculate_sse_ex(MACROBLOCKD *const xd,
                                const struct macroblock_plane *p,
                                struct macroblockd_plane *pd, const int bw,
                                const int bh, uint64_t *raw_sse) {
  const int shift = xd->bd - 8;
  uint64_t sse = (uint64_t)highbd_sse_est(
      xd, p->src.buf, p->src.stride, pd->dst.buf, pd->dst.stride, bw, bh);
  if (raw_sse != NULL) *raw_sse = sse;
  sse = ROUND_POWER_OF_TWO(sse, shift * 2);
  return (int64_t)sse;
}

static AVM_INLINE int64_t calculate_sse(MACROBLOCKD *const xd,
                                        const struct macroblock_plane *p,
                                        struct macroblockd_plane *pd,
                                        const int bw, const int bh) {
  return calculate_sse_ex(xd, p, pd, bw, bh, NULL);
}

static AVM_INLINE void set_pred_sse_cache(MACROBLOCKD *xd,
                                          const struct macroblock_plane *p,
                                          const struct macroblockd_plane *pd,
                                          int width, int height,
                                          uint64_t raw_sse,
                                          uint32_t norm_sse) {
  PredictionSseCache *const cache = &av2_pred_sse_cache;
  cache->src_buf = p->src.buf;
  cache->dst_buf = pd->dst.buf;
  cache->sse = raw_sse;
  cache->sse_norm = norm_sse;
  cache->src_stride = p->src.stride;
  cache->dst_stride = pd->dst.stride;
  cache->width = width;
  cache->height = height;
  cache->bd = xd->bd;
  cache->valid = 1;
}

static AVM_INLINE int64_t compute_sse_plane(MACROBLOCK *x, MACROBLOCKD *xd,
                                            int plane, const BLOCK_SIZE bsize) {
  struct macroblockd_plane *const pd = &xd->plane[plane];
  const BLOCK_SIZE plane_bsize =
      get_plane_block_size(bsize, pd->subsampling_x, pd->subsampling_y);
  int bw, bh;
  const struct macroblock_plane *const p = &x->plane[plane];
  get_txb_dimensions(xd, plane, plane_bsize, 0, 0, block_size_wide[plane_bsize],
                     block_size_high[plane_bsize], NULL, NULL, &bw, &bh);
  uint64_t raw_sse = 0;
  int64_t sse = calculate_sse_ex(xd, p, pd, bw, bh, &raw_sse);
  if (plane == AVM_PLANE_Y) {
    set_pred_sse_cache(xd, p, pd, bw, bh, raw_sse,
                       (uint32_t)AVMMIN(sse, UINT_MAX));
  }
  return sse;
}

static AVM_INLINE void model_rd_from_sse(const AV2_COMP *const cpi,
                                         const MACROBLOCK *const x,
                                         BLOCK_SIZE plane_bsize, int plane,
                                         int64_t sse, int num_samples,
                                         int *rate, int64_t *dist) {
  (void)num_samples;
  const MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblock_plane *const p = &x->plane[plane];
  const int dequant_shift = xd->bd - 5;

  // Fast approximate the modelling function.
  if (cpi->sf.rd_sf.simple_model_rd_from_var) {
    const int64_t square_error = sse;
    int quantizer = ROUND_POWER_OF_TWO(p->dequant_QTX[1], QUANT_TABLE_BITS) >>
                    dequant_shift;
    if (quantizer < 120)
      *rate = (int)AVMMIN(
          (square_error * (280 - quantizer)) >> (16 - AV2_PROB_COST_SHIFT),
          INT_MAX);
    else
      *rate = 0;
    assert(*rate >= 0);
    *dist = (square_error * quantizer) >> 8;
  } else {
    const int qstep =
        AVMMAX(ROUND_POWER_OF_TWO(p->dequant_QTX[1], QUANT_TABLE_BITS) >>
                   dequant_shift,
               1);
    av2_model_rd_from_var_lapndz(sse, num_pels_log2_lookup[plane_bsize], qstep,
                                 rate, dist);
  }
  *dist <<= 4;
}

// Cache the rounded quantizer step and its squared double form for the
// current plane.  The dequant table pointer and bit depth identify the
// binding; the original division and zero branch are kept unchanged.
#define MODEL_RD_QSTEP_CACHE_SLOTS 4
typedef struct ModelRdQstepCache {
  const int32_t *dequant;
  int bd;
  int qstep;
  double qstepsqr;
} ModelRdQstepCache;

static AVM_INLINE int model_rd_qstep(const MACROBLOCKD *xd,
                                     const struct macroblock_plane *p,
                                     double *qstepsqr) {
  static _Thread_local ModelRdQstepCache cache[MODEL_RD_QSTEP_CACHE_SLOTS];
  const int32_t *const dequant = p->dequant_QTX;
  const uint32_t hash =
      (uint32_t)((uintptr_t)dequant >> 5) * 2654435761u;
  ModelRdQstepCache *const entry =
      &cache[(hash >> 30) & (MODEL_RD_QSTEP_CACHE_SLOTS - 1)];
  if (entry->dequant == dequant && entry->bd == xd->bd) {
    *qstepsqr = entry->qstepsqr;
    return entry->qstep;
  }
  const int dequant_shift = xd->bd - 5;
  const int qstep = AVMMAX(
      ROUND_POWER_OF_TWO(dequant[1], QUANT_TABLE_BITS) >> dequant_shift, 1);
  entry->dequant = dequant;
  entry->bd = xd->bd;
  entry->qstep = qstep;
  entry->qstepsqr = (double)qstep * qstep;
  *qstepsqr = entry->qstepsqr;
  return qstep;
}

// Fast log2 for positive normal doubles: split the exponent and a 256-entry
// mantissa table, then finish the remainder with a Taylor series in 1/m0.
// Accuracy is ~1e-12, which is far below the model's integer rounding step.
static const double model_rd_log2_mant_tab[256] = {
  0.0, 0x1.709c46d7aac77p-8, 0x1.6fe50b6ef0851p-7, 0x1.1363117a97b0cp-6,
  0x1.6e79685c2d22ap-6, 0x1.c9363ba850f86p-6, 0x1.11cd1d5133413p-5, 0x1.3ed3094685a26p-5,
  0x1.6bad3758efd87p-5, 0x1.985bfc3495194p-5, 0x1.c4dfab90aab5fp-5, 0x1.f1389833253a0p-5,
  0x1.0eb389fa29f9bp-4, 0x1.24b5b7e135a3dp-4, 0x1.3aa2fdd27f1c3p-4, 0x1.507b836033bb7p-4,
  0x1.663f6fac91316p-4, 0x1.7beee96b8a281p-4, 0x1.918a16e46335bp-4, 0x1.a7111df348494p-4,
  0x1.bc84240adabbap-4, 0x1.d1e34e35b82dap-4, 0x1.e72ec117fa5b2p-4, 0x1.fc66a0f0b00a5p-4,
  0x1.08c588cda79e4p-3, 0x1.134e1b489062ep-3, 0x1.1dcd197552b7bp-3, 0x1.284294b07a640p-3,
  0x1.32ae9e278ae1ap-3, 0x1.3d1146d9a8a64p-3, 0x1.476a9f983f74dp-3, 0x1.51bab907a5c8ap-3,
  0x1.5c01a39fbd688p-3, 0x1.663f6fac91316p-3, 0x1.70742d4ef027fp-3, 0x1.7a9fec7d05ddfp-3,
  0x1.84c2bd02f03b3p-3, 0x1.8edcae8352b6cp-3, 0x1.98edd077e70dfp-3, 0x1.a2f632320b86bp-3,
  0x1.acf5e2db4ec94p-3, 0x1.b6ecf175f95e9p-3, 0x1.c0db6cdd94deep-3, 0x1.cac163c770dc9p-3,
  0x1.d49ee4c325970p-3, 0x1.de73fe3b1480fp-3, 0x1.e840be74e6a4dp-3, 0x1.f205339208f27p-3,
  0x1.fbc16b902680ap-3, 0x1.02baba24d0664p-2, 0x1.0790adbb03009p-2, 0x1.0c62975542a8fp-2,
  0x1.11307dad30b76p-2, 0x1.15fa676bb08ffp-2, 0x1.1ac05b291f070p-2, 0x1.1f825f6d88e13p-2,
  0x1.24407ab0e073ap-2, 0x1.28fab35b32683p-2, 0x1.2db10fc4d9aafp-2, 0x1.32639636b2836p-2,
  0x1.37124cea4cdedp-2, 0x1.3bbd3a0a1dcfbp-2, 0x1.406463b1b0449p-2, 0x1.4507cfedd4fc4p-2,
  0x1.49a784bcd1b8bp-2, 0x1.4e43880e8fb6ap-2, 0x1.52dbdfc4c96b3p-2, 0x1.577091b3378cbp-2,
  0x1.5c01a39fbd688p-2, 0x1.608f1b42948aep-2, 0x1.6518fe4677ba7p-2, 0x1.699f5248cd4b8p-2,
  0x1.6e221cd9d0cdep-2, 0x1.72a1637cbc183p-2, 0x1.771d2ba7efb3cp-2, 0x1.7b957ac51aac4p-2,
  0x1.800a563161c54p-2, 0x1.847bc33d8618ep-2, 0x1.88e9c72e0b226p-2, 0x1.8d54673b5c372p-2,
  0x1.91bba891f1709p-2, 0x1.961f90527409cp-2, 0x1.9a802391e232fp-2, 0x1.9edd6759b25e0p-2,
  0x1.a33760a7f6051p-2, 0x1.a78e146f7bef4p-2, 0x1.abe18797f1f49p-2, 0x1.b031befe06434p-2,
  0x1.b47ebf73882a1p-2, 0x1.b8c88dbf8867ap-2, 0x1.bd0f2e9e79031p-2, 0x1.c152a6c24cae6p-2,
  0x1.c592fad295b56p-2, 0x1.c9d02f6ca47b4p-2, 0x1.ce0a4923a587dp-2, 0x1.d2414c80bf27dp-2,
  0x1.d6753e032ea0fp-2, 0x1.daa6222064fb9p-2, 0x1.ded3fd442364cp-2, 0x1.e2fed3d097298p-2,
  0x1.e726aa1e754d2p-2, 0x1.eb4b847d15bcep-2, 0x1.ef6d67328e220p-2, 0x1.f38c567bcc541p-2,
  0x1.f7a8568cb06cfp-2, 0x1.fbc16b902680ap-2, 0x1.ffd799a83ff9bp-2, 0x1.01f57277264e0p-1,
  0x1.03fda8b97997fp-1, 0x1.0604719f24eb2p-1, 0x1.0809cf27f703dp-1, 0x1.0a0dc34f8e1fcp-1,
  0x1.0c10500d63aa6p-1, 0x1.0e117754d7c11p-1, 0x1.10113b153c8eap-1, 0x1.120f9d39e1807p-1,
  0x1.140c9faa1e544p-1, 0x1.160844495e006p-1, 0x1.18028cf72976ap-1, 0x1.19fb7b8f32421p-1,
  0x1.1bf311e95d00ep-1, 0x1.1de951d9cbba6p-1, 0x1.1fde3d30e8126p-1, 0x1.21d1d5bb6d59ap-1,
  0x1.23c41d42727c8p-1, 0x1.25b5158b73d04p-1, 0x1.27a4c0585cbf8p-1, 0x1.29931f6791560p-1,
  0x1.2b803473f7ad1p-1, 0x1.2d6c013501380p-1, 0x1.2f56875eb3f26p-1, 0x1.313fc8a1b36f2p-1,
  0x1.3327c6ab49ca7p-1, 0x1.350e8325707d9p-1, 0x1.36f3ffb6d9162p-1, 0x1.38d83e02f5d09p-1,
  0x1.3abb3faa02167p-1, 0x1.3c9d06490ae12p-1, 0x1.3e7d9379f7016p-1, 0x1.405ce8d38f4bcp-1,
  0x1.423b07e986aa9p-1, 0x1.4417f24c82165p-1, 0x1.45f3a98a20739p-1, 0x1.47ce2f2d02587p-1,
  0x1.49a784bcd1b8bp-1, 0x1.4b7fabbe49795p-1, 0x1.4d56a5b33cec4p-1, 0x1.4f2c741a9f33ep-1,
  0x1.510118708a8f9p-1, 0x1.52d4942e47909p-1, 0x1.54a6e8ca5438ep-1, 0x1.567817b86b02cp-1,
  0x1.5848226989d34p-1, 0x1.5a170a4bf8d5cp-1, 0x1.5be4d0cb51435p-1, 0x1.5db177508413cp-1,
  0x1.5f7cff41e09afp-1, 0x1.61476a031b109p-1, 0x1.6310b8f553048p-1, 0x1.64d8ed7719bf0p-1,
  0x1.66a008e4788ccp-1, 0x1.68660c96f6f87p-1, 0x1.6a2af9e5a0f0ap-1, 0x1.6beed2250cdaep-1,
  0x1.6db196a76194ap-1, 0x1.6f7348bc5c618p-1, 0x1.7133e9b156c7cp-1, 0x1.72f37ad14c5b0p-1,
  0x1.74b1fd64e0754p-1, 0x1.766f72b263deep-1, 0x1.782bdbfdda657p-1, 0x1.79e73a8900620p-1,
  0x1.7ba18f93502e4p-1, 0x1.7d5adc5a078a4p-1, 0x1.7f1322182cf16p-1, 0x1.80ca620694df9p-1,
  0x1.82809d5be7073p-1, 0x1.8435d54ca3774p-1, 0x1.85ea0b0b27b26p-1, 0x1.879d3fc7b3b71p-1,
  0x1.894f74b06ef8bp-1, 0x1.8b00aaf16d4a9p-1, 0x1.8cb0e3b4b3bbep-1, 0x1.8e6020223d661p-1,
  0x1.900e6160002cdp-1, 0x1.91bba891f1709p-1, 0x1.9367f6da0ab2fp-1, 0x1.95134d584e2e3p-1,
  0x1.96bdad2acb5f6p-1, 0x1.9867176da382fp-1, 0x1.9a0f8d3b0e050p-1, 0x1.9bb70fab5ce4dp-1,
  0x1.9d5d9fd5010b3p-1, 0x1.9f033ecc8e956p-1, 0x1.a0a7eda4c112dp-1, 0x1.a24bad6e7fb77p-1,
  0x1.a3ee7f38e181fp-1, 0x1.a590641131564p-1, 0x1.a7315d02f20c8p-1, 0x1.a8d16b17e2745p-1,
  0x1.aa708f58014d3p-1, 0x1.ac0ecac99133bp-1, 0x1.adac1e711c833p-1, 0x1.af488b51792d6p-1,
  0x1.b0e4126bcc86cp-1, 0x1.b27eb4bf8f08ap-1, 0x1.b418734a9008cp-1, 0x1.b5b14f08f9666p-1,
  0x1.b74948f5532dap-1, 0x1.b8e0620887309p-1, 0x1.ba769b39e4964p-1, 0x1.bc0bf57f23606p-1,
  0x1.bda071cc67e6ep-1, 0x1.bf341114464a7p-1, 0x1.c0c6d447c5dd3p-1, 0x1.c258bc5664829p-1,
  0x1.c3e9ca2e1a055p-1, 0x1.c579febb5b658p-1, 0x1.c7095ae91e1c7p-1, 0x1.c897dfa0db58ep-1,
  0x1.ca258dca93316p-1, 0x1.cbb2664ccfcf6p-1, 0x1.cd3e6a0ca8907p-1, 0x1.cec999edc5203p-1,
  0x1.d053f6d260896p-1, 0x1.d1dd819b4c3f1p-1, 0x1.d3663b27f31d5p-1, 0x1.d4ee24565c62bp-1,
  0x1.d6753e032ea0fp-1, 0x1.d7fb8909b2a6cp-1, 0x1.d9810643d6615p-1, 0x1.db05b68a2fb65p-1,
  0x1.dc899ab3ff56cp-1, 0x1.de0cb397338a4p-1, 0x1.df8f02086af2cp-1, 0x1.e11086daf7496p-1,
  0x1.e29142e0e0140p-1, 0x1.e41136eae553dp-1, 0x1.e59063c8822cep-1, 0x1.e70eca47ef86fp-1,
  0x1.e88c6b3626a73p-1, 0x1.ea09475ee3c3ap-1, 0x1.eb855f8ca88fbp-1, 0x1.ed00b488bec23p-1,
  0x1.ee7b471b3a950p-1, 0x1.eff5180afd3e4p-1, 0x1.f16e281db7630p-1, 0x1.f2e67817eb845p-1,
  0x1.f45e08bcf0655p-1, 0x1.f5d4dacef36bep-1, 0x1.f74aef0efafaep-1, 0x1.f8c0463ce8c69p-1,
  0x1.fa34e1177c233p-1, 0x1.fba8c05c544dfp-1, 0x1.fd1be4c7f2af9p-1, 0x1.fe8e4f15bd1a0p-1,
};
static const double model_rd_log2_inv_tab[256] = {
  0x1.0000000000000p+0, 0x1.fe01fe01fe020p-1, 0x1.fc07f01fc07f0p-1, 0x1.fa11caa01fa12p-1,
  0x1.f81f81f81f820p-1, 0x1.f6310aca0dbb5p-1, 0x1.f44659e4a4271p-1, 0x1.f25f644230ab5p-1,
  0x1.f07c1f07c1f08p-1, 0x1.ee9c7f8458e02p-1, 0x1.ecc07b301ecc0p-1, 0x1.eae807aba01ebp-1,
  0x1.e9131abf0b767p-1, 0x1.e741aa59750e4p-1, 0x1.e573ac901e574p-1, 0x1.e3a9179dc1a73p-1,
  0x1.e1e1e1e1e1e1ep-1, 0x1.e01e01e01e01ep-1, 0x1.de5d6e3f8868ap-1, 0x1.dca01dca01dcap-1,
  0x1.dae6076b981dbp-1, 0x1.d92f2231e7f8ap-1, 0x1.d77b654b82c34p-1, 0x1.d5cac807572b2p-1,
  0x1.d41d41d41d41dp-1, 0x1.d272ca3fc5b1ap-1, 0x1.d0cb58f6ec074p-1, 0x1.cf26e5c44bfc6p-1,
  0x1.cd85689039b0bp-1, 0x1.cbe6d9601cbe7p-1, 0x1.ca4b3055ee191p-1, 0x1.c8b265afb8a42p-1,
  0x1.c71c71c71c71cp-1, 0x1.c5894d10d4986p-1, 0x1.c3f8f01c3f8f0p-1, 0x1.c26b5392ea01cp-1,
  0x1.c0e070381c0e0p-1, 0x1.bf583ee868d8bp-1, 0x1.bdd2b899406f7p-1, 0x1.bc4fd65883e7bp-1,
  0x1.bacf914c1bad0p-1, 0x1.b951e2b18ff23p-1, 0x1.b7d6c3dda338bp-1, 0x1.b65e2e3beee05p-1,
  0x1.b4e81b4e81b4fp-1, 0x1.b37484ad806cep-1, 0x1.b2036406c80d9p-1, 0x1.b094b31d922a4p-1,
  0x1.af286bca1af28p-1, 0x1.adbe87f94905ep-1, 0x1.ac5701ac5701bp-1, 0x1.aaf1d2f87ebfdp-1,
  0x1.a98ef606a63bep-1, 0x1.a82e65130e159p-1, 0x1.a6d01a6d01a6dp-1, 0x1.a574107688a4ap-1,
  0x1.a41a41a41a41ap-1, 0x1.a2c2a87c51ca0p-1, 0x1.a16d3f97a4b02p-1, 0x1.a01a01a01a01ap-1,
  0x1.9ec8e951033d9p-1, 0x1.9d79f176b682dp-1, 0x1.9c2d14ee4a102p-1, 0x1.9ae24ea5510dap-1,
  0x1.999999999999ap-1, 0x1.9852f0d8ec0ffp-1, 0x1.970e4f80cb872p-1, 0x1.95cbb0be377aep-1,
  0x1.948b0fcd6e9e0p-1, 0x1.934c67f9b2ce6p-1, 0x1.920fb49d0e229p-1, 0x1.90d4f120190d5p-1,
  0x1.8f9c18f9c18fap-1, 0x1.8e6527af1373fp-1, 0x1.8d3018d3018d3p-1, 0x1.8bfce8062ff3ap-1,
  0x1.8acb90f6bf3aap-1, 0x1.899c0f601899cp-1, 0x1.886e5f0abb04ap-1, 0x1.87427bcc092b9p-1,
  0x1.8618618618618p-1, 0x1.84f00c2780614p-1, 0x1.83c977ab2beddp-1, 0x1.82a4a0182a4a0p-1,
  0x1.8181818181818p-1, 0x1.8060180601806p-1, 0x1.7f405fd017f40p-1, 0x1.7e225515a4f1dp-1,
  0x1.7d05f417d05f4p-1, 0x1.7beb3922e017cp-1, 0x1.7ad2208e0ecc3p-1, 0x1.79baa6bb6398bp-1,
  0x1.78a4c8178a4c8p-1, 0x1.77908119ac60dp-1, 0x1.767dce434a9b1p-1, 0x1.756cac201756dp-1,
  0x1.745d1745d1746p-1, 0x1.734f0c541fe8dp-1, 0x1.724287f46debcp-1, 0x1.713786d9c7c09p-1,
  0x1.702e05c0b8170p-1, 0x1.6f26016f26017p-1, 0x1.6e1f76b4337c7p-1, 0x1.6d1a62681c861p-1,
  0x1.6c16c16c16c17p-1, 0x1.6b1490aa31a3dp-1, 0x1.6a13cd1537290p-1, 0x1.691473a88d0c0p-1,
  0x1.6816816816817p-1, 0x1.6719f3601671ap-1, 0x1.661ec6a5122f9p-1, 0x1.6524f853b4aa3p-1,
  0x1.642c8590b2164p-1, 0x1.63356b88ac0dep-1, 0x1.623fa77016240p-1, 0x1.614b36831ae94p-1,
  0x1.6058160581606p-1, 0x1.5f66434292dfcp-1, 0x1.5e75bb8d015e7p-1, 0x1.5d867c3ece2a5p-1,
  0x1.5c9882b931057p-1, 0x1.5babcc647fa91p-1, 0x1.5ac056b015ac0p-1, 0x1.59d61f123ccaap-1,
  0x1.58ed2308158edp-1, 0x1.5805601580560p-1, 0x1.571ed3c506b3ap-1, 0x1.56397ba7c52e2p-1,
  0x1.5555555555555p-1, 0x1.54725e6bb82fep-1, 0x1.5390948f40febp-1, 0x1.52aff56a8054bp-1,
  0x1.51d07eae2f815p-1, 0x1.50f22e111c4c5p-1, 0x1.5015015015015p-1, 0x1.4f38f62dd4c9bp-1,
  0x1.4e5e0a72f0539p-1, 0x1.4d843bedc2c4cp-1, 0x1.4cab88725af6ep-1, 0x1.4bd3edda68fe1p-1,
  0x1.4afd6a052bf5bp-1, 0x1.4a27fad76014ap-1, 0x1.49539e3b2d067p-1, 0x1.4880522014880p-1,
  0x1.47ae147ae147bp-1, 0x1.46dce34596066p-1, 0x1.460cbc7f5cf9ap-1, 0x1.453d9e2c776cap-1,
  0x1.446f86562d9fbp-1, 0x1.43a2730abee4dp-1, 0x1.42d6625d51f87p-1, 0x1.420b5265e5951p-1,
  0x1.4141414141414p-1, 0x1.40782d10e6566p-1, 0x1.3fb013fb013fbp-1, 0x1.3ee8f42a5af07p-1,
  0x1.3e22cbce4a902p-1, 0x1.3d5d991aa75c6p-1, 0x1.3c995a47babe7p-1, 0x1.3bd60d9232955p-1,
  0x1.3b13b13b13b14p-1, 0x1.3a524387ac822p-1, 0x1.3991c2c187f63p-1, 0x1.38d22d366088ep-1,
  0x1.3813813813814p-1, 0x1.3755bd1c945eep-1, 0x1.3698df3de0748p-1, 0x1.35dce5f9f2af8p-1,
  0x1.3521cfb2b78c1p-1, 0x1.34679ace01346p-1, 0x1.33ae45b57bcb2p-1, 0x1.32f5ced6a1dfap-1,
  0x1.323e34a2b10bfp-1, 0x1.3187758e9ebb6p-1, 0x1.30d190130d190p-1, 0x1.301c82ac40260p-1,
  0x1.2f684bda12f68p-1, 0x1.2eb4ea1fed14bp-1, 0x1.2e025c04b8097p-1, 0x1.2d50a012d50a0p-1,
  0x1.2c9fb4d812ca0p-1, 0x1.2bef98e5a3711p-1, 0x1.2b404ad012b40p-1, 0x1.2a91c92f3c105p-1,
  0x1.29e4129e4129ep-1, 0x1.293725bb804a5p-1, 0x1.288b01288b013p-1, 0x1.27dfa38a1ce4dp-1,
  0x1.27350b8812735p-1, 0x1.268b37cd60127p-1, 0x1.25e22708092f1p-1, 0x1.2539d7e9177b2p-1,
  0x1.2492492492492p-1, 0x1.23eb79717605bp-1, 0x1.23456789abcdfp-1, 0x1.22a0122a0122ap-1,
  0x1.21fb78121fb78p-1, 0x1.21579804855e6p-1, 0x1.20b470c67c0d9p-1, 0x1.2012012012012p-1,
  0x1.1f7047dc11f70p-1, 0x1.1ecf43c7fb84cp-1, 0x1.1e2ef3b3fb874p-1, 0x1.1d8f5672e4abdp-1,
  0x1.1cf06ada2811dp-1, 0x1.1c522fc1ce059p-1, 0x1.1bb4a4046ed29p-1, 0x1.1b17c67f2bae3p-1,
  0x1.1a7b9611a7b96p-1, 0x1.19e0119e0119ep-1, 0x1.19453808ca29cp-1, 0x1.18ab083902bdbp-1,
  0x1.1811811811812p-1, 0x1.1778a191bd684p-1, 0x1.16e0689427379p-1, 0x1.1648d50fc3201p-1,
  0x1.15b1e5f75270dp-1, 0x1.151b9a3fdd5c9p-1, 0x1.1485f0e0acd3bp-1, 0x1.13f0e8d344724p-1,
  0x1.135c81135c811p-1, 0x1.12c8b89edc0acp-1, 0x1.12358e75d3033p-1, 0x1.11a3019a74826p-1,
  0x1.1111111111111p-1, 0x1.107fbbe011080p-1, 0x1.0fef010fef011p-1, 0x1.0f5edfab325a2p-1,
  0x1.0ecf56be69c90p-1, 0x1.0e40655826011p-1, 0x1.0db20a88f4696p-1, 0x1.0d24456359e3ap-1,
  0x1.0c9714fbcda3bp-1, 0x1.0c0a7868b4171p-1, 0x1.0b7e6ec259dc8p-1, 0x1.0af2f722eecb5p-1,
  0x1.0a6810a6810a7p-1, 0x1.09ddba6af8360p-1, 0x1.0953f39010954p-1, 0x1.08cabb37565e2p-1,
  0x1.0842108421084p-1, 0x1.07b9f29b8eae2p-1, 0x1.073260a47f7c6p-1, 0x1.06ab59c7912fbp-1,
  0x1.0624dd2f1a9fcp-1, 0x1.059eea0727586p-1, 0x1.05197f7d73404p-1, 0x1.04949cc1664c5p-1,
  0x1.0410410410410p-1, 0x1.038c6b78247fcp-1, 0x1.03091b51f5e1ap-1, 0x1.02864fc7729e9p-1,
  0x1.0204081020408p-1, 0x1.0182436517a37p-1, 0x1.0101010101010p-1, 0x1.0080402010080p-1,
};

static AVM_INLINE double model_rd_fast_log2(double x) {
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  const int exponent = (int)((bits >> 52) & 0x7ff) - 1023;
  const uint32_t idx = (uint32_t)((bits >> 44) & 0xff);
  const double d = (double)(bits & 0xfffffffffffULL) * 0x1.0p-52;
  const double u = d * model_rd_log2_inv_tab[idx];
  const double poly =
      u * (1.0 + u * (-0.5 + u * (1.0 / 3.0 + u * -0.25)));
  return (double)exponent + model_rd_log2_mant_tab[idx] +
         poly * 1.44269504088896340736;
}

// Small direct-mapped cache of log2(sse_norm / qstep^2) for the frequent
// low-SSE values.  The table is filled with the same expression and libm call
// as the fallback so lookups are bit-exact with the uncached path.
#define MODEL_RD_LOG2_TABLE_SLOTS 16
#define MODEL_RD_LOG2_TABLE_MAX_SSE 128

typedef struct ModelRdLog2Table {
  int qstep;
  int num_samples;
  double log2_val[MODEL_RD_LOG2_TABLE_MAX_SSE + 1];
} ModelRdLog2Table;

static AVM_INLINE double model_rd_log2_norm(int qstep, int num_samples,
                                            int64_t sse, double sse_norm,
                                            double qstepsqr) {
  if (sse <= MODEL_RD_LOG2_TABLE_MAX_SSE && num_samples > 0) {
    static _Thread_local ModelRdLog2Table
        tables[MODEL_RD_LOG2_TABLE_SLOTS];
    const int log2_samples = get_msb((unsigned int)num_samples);
    ModelRdLog2Table *const table =
        &tables[(qstep * 131 + log2_samples * 17) &
                (MODEL_RD_LOG2_TABLE_SLOTS - 1)];
    if (table->qstep != qstep || table->num_samples != num_samples) {
      table->qstep = qstep;
      table->num_samples = num_samples;
      table->log2_val[0] = 0.0;
      for (int i = 1; i <= MODEL_RD_LOG2_TABLE_MAX_SSE; ++i) {
        const double norm = (double)i / num_samples;
        table->log2_val[i] = log2(norm / qstepsqr);
      }
    }
    return table->log2_val[(int)sse];
  }
  return model_rd_fast_log2(sse_norm / qstepsqr);
}

// Fits a curve for rate and distortion using as feature:
// log2(sse_norm/qstep^2)
static AVM_INLINE void model_rd_with_curvfit(const AV2_COMP *const cpi,
                                             const MACROBLOCK *const x,
                                             BLOCK_SIZE plane_bsize, int plane,
                                             int64_t sse, int num_samples,
                                             int *rate, int64_t *dist) {
  (void)cpi;
  (void)plane_bsize;
  const MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblock_plane *const p = &x->plane[plane];
  if (sse == 0) {
    if (rate) *rate = 0;
    if (dist) *dist = 0;
    return;
  }
  double qstepsqr;
  const int qstep = model_rd_qstep(xd, p, &qstepsqr);
  // The rate grid is identically zero for xqr <= -10.5 (grid intervals xi <= 9
  // for every bsize/SSE category); the cubic for xi = 9 is non-positive in the
  // same FP contraction order.  Thus rate_i rounds to 0 and the model returns
  // the exact skip cost.  The margin covers FP rounding of the comparison and
  // log2, so skip the logarithm and the curve evaluation.
  if ((double)sse <= (double)num_samples * qstepsqr *
                          (0.0006905339660024879 * (1.0 - 1e-12))) {
    if (rate) *rate = 0;
    if (dist) *dist = sse << 4;
    return;
  }
  avm_clear_system_state();
  const double sse_norm = (double)sse / num_samples;
  const double xqr =
      model_rd_log2_norm(qstep, num_samples, sse, sse_norm, qstepsqr);
  double rate_dist_f[2];
  av2_model_rd_curvfit(plane_bsize, sse_norm, xqr, rate_dist_f);

  const double dist_f = rate_dist_f[1] * sse_norm;
  int rate_i = (int)(AVMMAX(0.0, rate_dist_f[0] * num_samples) + 0.5);
  int64_t dist_i = (int64_t)(AVMMAX(0.0, dist_f * num_samples) + 0.5);
  avm_clear_system_state();

  // Check if skip is better
  if (rate_i == 0) {
    dist_i = sse << 4;
  } else if (RDCOST(x->rdmult, rate_i, dist_i) >=
             RDCOST(x->rdmult, 0, sse << 4)) {
    rate_i = 0;
    dist_i = sse << 4;
  }

  if (rate) *rate = rate_i;
  if (dist) *dist = dist_i;
}

static AVM_INLINE void model_rd_for_sb(
    const AV2_COMP *const cpi, BLOCK_SIZE bsize, MACROBLOCK *x, MACROBLOCKD *xd,
    int plane_from, int plane_to, int *out_rate_sum, int64_t *out_dist_sum,
    int *skip_txfm_sb, int64_t *skip_sse_sb, int *plane_rate,
    int64_t *plane_sse, int64_t *plane_dist) {
  (void)bsize;

  // Note our transform coeffs are 8 times an orthogonal transform.
  // Hence quantizer step is also 8 times. To get effective quantizer
  // we need to divide by 8 before sending to modeling function.
  int plane;
  const int ref = COMPACT_INDEX0_NRS(xd->mi[0]->ref_frame[0]);

  int64_t rate_sum = 0;
  int64_t dist_sum = 0;
  int64_t total_sse = 0;
  assert(bsize < BLOCK_SIZES_ALL);

  for (plane = plane_from; plane <= plane_to; ++plane) {
    if (plane && !xd->is_chroma_ref) break;
    struct macroblock_plane *const p = &x->plane[plane];
    struct macroblockd_plane *const pd = &xd->plane[plane];
    const BLOCK_SIZE plane_bsize = get_mb_plane_block_size(
        xd, xd->mi[0], plane, pd->subsampling_x, pd->subsampling_y);
    assert(plane_bsize < BLOCK_SIZES_ALL);
    const int bw = block_size_wide[plane_bsize];
    const int bh = block_size_high[plane_bsize];
    int64_t sse;
    int rate;
    int64_t dist;
    uint64_t raw_sse = 0;
    sse = calculate_sse_ex(xd, p, pd, bw, bh, &raw_sse);
    model_rd_from_sse(cpi, x, plane_bsize, plane, sse, bw * bh, &rate, &dist);

    if (plane == 0) {
      const uint32_t norm_sse = (uint32_t)AVMMIN(sse, UINT_MAX);
      x->pred_sse[ref] = norm_sse;
      set_pred_sse_cache(xd, p, pd, bw, bh, raw_sse, norm_sse);
    }

    total_sse += sse;
    rate_sum += rate;
    dist_sum += dist;
    if (plane_rate) plane_rate[plane] = rate;
    if (plane_sse) plane_sse[plane] = sse;
    if (plane_dist) plane_dist[plane] = dist;
    assert(rate_sum >= 0);
  }

  if (skip_txfm_sb) *skip_txfm_sb = total_sse == 0;
  if (skip_sse_sb) *skip_sse_sb = total_sse << 4;
  rate_sum = AVMMIN(rate_sum, INT_MAX);
  *out_rate_sum = (int)rate_sum;
  *out_dist_sum = dist_sum;
}

static AVM_INLINE void model_rd_for_sb_with_curvfit(
    const AV2_COMP *const cpi, BLOCK_SIZE bsize, MACROBLOCK *x, MACROBLOCKD *xd,
    int plane_from, int plane_to, int *out_rate_sum, int64_t *out_dist_sum,
    int *skip_txfm_sb, int64_t *skip_sse_sb, int *plane_rate,
    int64_t *plane_sse, int64_t *plane_dist) {
  (void)bsize;

  // Note our transform coeffs are 8 times an orthogonal transform.
  // Hence quantizer step is also 8 times. To get effective quantizer
  // we need to divide by 8 before sending to modeling function.
  const int ref = COMPACT_INDEX0_NRS(xd->mi[0]->ref_frame[0]);

  int64_t rate_sum = 0;
  int64_t dist_sum = 0;
  int64_t total_sse = 0;

  for (int plane = plane_from; plane <= plane_to; ++plane) {
    if (plane && !xd->is_chroma_ref) break;
    struct macroblockd_plane *const pd = &xd->plane[plane];
    const BLOCK_SIZE plane_bsize = get_mb_plane_block_size(
        xd, xd->mi[0], plane, pd->subsampling_x, pd->subsampling_y);
    assert(plane_bsize < BLOCK_SIZES_ALL);
    int64_t dist, sse;
    int rate;
    int bw, bh;
    const struct macroblock_plane *const p = &x->plane[plane];
    const AV2_COMMON *const cm = &cpi->common;
    const int block_width = block_size_wide[plane_bsize];
    const int block_height = block_size_high[plane_bsize];
    const int is_border_block =
        get_visible_dimensions(xd, plane, 0, 0, block_width, block_height,
                               cm->width, cm->height, &bw, &bh);
    const int shift = xd->bd - 8;
    uint64_t raw_sse;
    if (!is_border_block)
      raw_sse = (uint64_t)highbd_sse_est(xd, p->src.buf, p->src.stride,
                                         pd->dst.buf, pd->dst.stride, bw, bh);
    else
      raw_sse = avm_highbd_sse_c(p->src.buf, p->src.stride, pd->dst.buf,
                                 pd->dst.stride, bw, bh);

    sse = ROUND_POWER_OF_TWO(raw_sse, shift * 2);
    model_rd_with_curvfit(cpi, x, plane_bsize, plane, sse, bw * bh, &rate,
                          &dist);

    if (plane == 0) {
      const uint32_t norm_sse = (uint32_t)AVMMIN(sse, UINT_MAX);
      x->pred_sse[ref] = norm_sse;
      set_pred_sse_cache(xd, p, pd, bw, bh, raw_sse, norm_sse);
    }

    total_sse += sse;
    rate_sum += rate;
    dist_sum += dist;

    if (plane_rate) plane_rate[plane] = rate;
    if (plane_sse) plane_sse[plane] = sse;
    if (plane_dist) plane_dist[plane] = dist;
  }

  if (skip_txfm_sb) *skip_txfm_sb = rate_sum == 0;
  if (skip_sse_sb) *skip_sse_sb = total_sse << 4;
  *out_rate_sum = (int)rate_sum;
  *out_dist_sum = dist_sum;
}

enum { MODELRD_LEGACY, MODELRD_CURVFIT, MODELRD_TYPES } UENUM1BYTE(ModelRdType);

static const model_rd_for_sb_type model_rd_sb_fn[MODELRD_TYPES] = {
  model_rd_for_sb, model_rd_for_sb_with_curvfit
};

static const model_rd_from_sse_type model_rd_sse_fn[MODELRD_TYPES] = {
  model_rd_from_sse, model_rd_with_curvfit
};

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // AVM_AV2_ENCODER_MODEL_RD_H_
