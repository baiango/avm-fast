/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include <assert.h>
#include <string.h>

#include "avm/avm_integer.h"
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#include "av2/encoder/tx_cache.h"
#else
#include "av2/encoder/tx_cache.h"
#endif

#if defined(__clang__) && defined(__has_attribute)
#if __has_attribute(no_sanitize)
#define AVM_NO_UNSIGNED_OVERFLOW_CHECK \
  __attribute__((no_sanitize("unsigned-integer-overflow")))
#endif
#endif

#ifndef AVM_NO_UNSIGNED_OVERFLOW_CHECK
#define AVM_NO_UNSIGNED_OVERFLOW_CHECK
#endif

AVM_NO_UNSIGNED_OVERFLOW_CHECK static AVM_INLINE uint64_t
tx_cache_fold(uint64_t h, uint64_t v) {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

/* CRC-32C of one 64-bit word.
 *
 * The bit loop below is the reference definition, but it costs 64 iterations
 * per 8 bytes: on the 720p profile av2_tx_cache_hash_c was 7.8% of the encode.
 * ARMv8.1-A has the same CRC-32C in hardware (CRC32CX/CRC32CD), and x86 has it
 * in SSE4.2, so where the instruction exists it is used and the value is
 * unchanged - same hash, same cache behaviour, same bitstream. */
static AVM_INLINE uint32_t crc32c_u64_c(uint32_t crc, uint64_t v) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
  return __crc32cd(crc, v);
#else
  for (int i = 0; i < 64; ++i) {
    const uint32_t bit = (crc ^ (uint32_t)v) & 1u;
    crc >>= 1;
    if (bit) crc ^= 0x82F63B78u;
    v >>= 1;
  }
  return crc;
#endif
}

// The CRC-32C state update is linear over GF(2), so processing the masked
// input from the second seed differs from processing the raw input from the
// first seed by a constant that depends only on the number of words. The
// table holds that difference for the power-of-two word counts of transform
// sizes (1 to 1024 words).
static const uint32_t tx_cache_crc_delta[11] = {
  0x4e5afc30u, 0x5ae46e07u, 0x3bba76dau, 0xa90c387au, 0xe15415afu, 0x0ba6500eu,
  0xb1396c5au, 0xd48e3f2bu, 0x87877c80u, 0xe7efab1du, 0x8e6eb903u,
};

static uint32_t tx_cache_residual_crc_delta(int nwords) {
  if (nwords > 0 && (nwords & (nwords - 1)) == 0) {
    const int log2 = __builtin_ctz((unsigned)nwords);
    if (log2 <
        (int)(sizeof(tx_cache_crc_delta) / sizeof(tx_cache_crc_delta[0])))
      return tx_cache_crc_delta[log2];
  }
  uint32_t crc = 0x9E3779B9u ^ 0xFFFFFFFFu;
  for (int i = 0; i < nwords; ++i)
    crc = crc32c_u64_c(crc, 0xA5A5A5A5A5A5A5A5ULL);
  return crc;
}

// Dual-stream CRC-32C over the residual, the quantizer and the entropy
// contexts.
uint64_t av2_tx_cache_hash_c(const int16_t *residual, int stride, int tx_w,
                             int tx_h, int qindex, int txb_skip_ctx,
                             int dc_sign_ctx) {
  assert(stride >= tx_w);  // else rows overlap and distinct residuals alias
  assert((tx_w & 3) == 0);
  const int nwords = (tx_w >> 2) * tx_h;
  uint32_t crc_lo = 0xFFFFFFFFu;
  if (stride == tx_w) {
    const int16_t *words = residual;
    int i = 0;
    for (; i + 1 < nwords; i += 2) {
      uint64_t v0, v1;
      memcpy(&v0, words, sizeof(v0));
      memcpy(&v1, words + 4, sizeof(v1));
      words += 8;
      crc_lo = crc32c_u64_c(crc_lo, v0);
      crc_lo = crc32c_u64_c(crc_lo, v1);
    }
    if (i < nwords) {
      uint64_t v;
      memcpy(&v, words, sizeof(v));
      crc_lo = crc32c_u64_c(crc_lo, v);
    }
  } else {
    for (int r = 0; r < tx_h; ++r) {
      const int16_t *row = residual + (size_t)r * stride;
      for (int c = 0; c < tx_w; c += 4) {
        uint64_t v;
        memcpy(&v, &row[c], sizeof(v));
        crc_lo = crc32c_u64_c(crc_lo, v);
      }
    }
  }
  uint32_t crc_hi = crc_lo ^ tx_cache_residual_crc_delta(nwords);
  const uint64_t meta0 = ((uint64_t)qindex << 32) |
                         ((uint64_t)txb_skip_ctx << 16) | (uint32_t)dc_sign_ctx;
  const uint64_t meta1 = ((uint64_t)tx_w << 32) | (uint32_t)tx_h;
  crc_lo = crc32c_u64_c(crc_lo, meta0);
  crc_hi = crc32c_u64_c(crc_hi, meta1);
  return ((uint64_t)crc_hi << 32) | crc_lo;
}

// Fold in the rest of the state that can flip which candidate wins. Only
// bounded fields are bit-packed; unbounded ones are folded separately so they
// cannot alias. The superblock coordinates are zero: the key is scoped by the
// table's scope instead (see tx_cache.h).
AVM_NO_UNSIGNED_OVERFLOW_CHECK uint64_t av2_tx_cache_mix(
    uint64_t h, uint32_t sb_row, uint32_t sb_col, int is_inter, int is_fsc,
    int intra_mode, int rd_model, int skip_trellis, int tx_set_type,
    int use_qmatrix, int rdmult, int is_dry_pass) {
  const uint32_t flags =
      ((is_inter != 0) << 0) | ((is_fsc != 0) << 1) |
      ((skip_trellis != 0) << 2) | ((use_qmatrix != 0) << 3) |
      ((rd_model & 0xF) << 4) | ((intra_mode & 0x3F) << 8) |
      ((is_dry_pass != 0) << 14) | ((tx_set_type & 0xFF) << 16);
  h = tx_cache_fold(h, flags);
  h = tx_cache_fold(h, (uint32_t)rdmult);
  h = tx_cache_fold(h, ((uint64_t)sb_row << 32) | sb_col);
  h ^= h >> 31;
  return h ? h : 1;
}

#undef AVM_NO_UNSIGNED_OVERFLOW_CHECK

static _Thread_local uint64_t tx_cache_mutation;

static AVM_INLINE void tx_cache_set_pending_miss(const TxCache *cache,
                                                 uint64_t key, int slot,
                                                 TxCacheTicket *ticket) {
  ticket->cache = cache;
  ticket->key = key;
  ticket->scope = cache->scope;
  ticket->mutation = tx_cache_mutation;
  ticket->slot = slot;
}

void av2_tx_cache_new_scope(TxCache *cache) {
  ++cache->scope;
  ++tx_cache_mutation;
  if (cache->scope >= TX_CACHE_TAG_EPOCH_MASK) {
    // The epoch would wrap, which would also start reusing old tags: clear
    // the table and start over. Cleared tags are virgin (0), not stale.
    memset(cache->tags, 0, sizeof(cache->tags));
    cache->scope = 0;
  }
}

#if defined(__ARM_NEON)
// Converts three sets of four all-zero/all-one comparison lanes into one
// packed value using a single horizontal reduction:
// bits 0..3 = current epoch lanes, bits 4..7 = virgin lanes, bits 8..11 =
// full-tag (epoch + fingerprint) lanes.
static AVM_INLINE uint32_t tx_cache_cmp_masks(uint32x4_t epoch_cmp,
                                              uint32x4_t zero_cmp,
                                              uint32x4_t tag_cmp) {
  static const uint32_t epoch_bits[4] = { 1u, 2u, 4u, 8u };
  static const uint32_t zero_bits[4] = { 16u, 32u, 64u, 128u };
  static const uint32_t tag_bits[4] = { 256u, 512u, 1024u, 2048u };
  const uint32x4_t e = vandq_u32(epoch_cmp, vld1q_u32(epoch_bits));
  const uint32x4_t z = vandq_u32(zero_cmp, vld1q_u32(zero_bits));
  const uint32x4_t t = vandq_u32(tag_cmp, vld1q_u32(tag_bits));
  return vaddvq_u32(vorrq_u32(vorrq_u32(e, z), t));
}

// Probes one contiguous group of up to four slots. Returns 1 on a key hit
// (with *winner set), -1 when a virgin slot ends the probe, or 0 to continue.
// first_free and the within-group lane order match the scalar probe exactly.
static AVM_INLINE int tx_cache_probe_group4(const TxCache *cache, uint64_t key,
                                            uint32_t tag, uint32_t epoch,
                                            uint32_t slot_base, int nlanes,
                                            int *first_free, int *winner) {
  const uint32_t active = nlanes >= 4 ? 0xfu : ((1u << nlanes) - 1u);
  const uint32x4_t tags = vld1q_u32(cache->tags + slot_base);
  const uint32x4_t epoch_cmp =
      vceqq_u32(vshrq_n_u32(tags, TX_CACHE_TAG_FP_BITS),
                vdupq_n_u32(epoch));
  const uint32x4_t tag_cmp = vceqq_u32(tags, vdupq_n_u32(tag));
  const uint32x4_t zero_cmp = vceqq_u32(tags, vdupq_n_u32(0));
  const uint32_t masks = tx_cache_cmp_masks(epoch_cmp, zero_cmp, tag_cmp);
  const uint32_t match_epoch = masks & 0xfu & active;
  const uint32_t empty = (masks >> 4) & 0xfu & active;
  const uint32_t match = (masks >> 8) & 0xfu & active;
  if (*first_free < 0) {
    const uint32_t free_lanes = (~match_epoch) & active;
    if (free_lanes) *first_free = (int)slot_base + __builtin_ctz(free_lanes);
  }
  const int first_empty = empty ? __builtin_ctz(empty) : 4;
  uint32_t lanes = match & ((1u << first_empty) - 1u);
  while (lanes) {
    const int p = __builtin_ctz(lanes);
    lanes &= lanes - 1;
    const uint32_t slot = slot_base + p;
    if (cache->keys[slot] == key) {
      *winner = cache->winners[slot];
      return 1;
    }
  }
  if (empty) {
    if (*first_free < 0) *first_free = (int)slot_base + __builtin_ctz(empty);
    return -1;
  }
  return 0;
}
#endif

// Cached winning tx_type for the current scope, or -1 on a miss. A
// never-written slot (tag 0) ends the probe: no store for this scope can have
// walked past it.
int av2_tx_cache_lookup(const TxCache *cache, uint64_t key,
                        TxCacheTicket *ticket) {
  const uint32_t epoch = cache->scope + 1;
  const uint32_t fp = (uint32_t)(key >> (64 - TX_CACHE_TAG_FP_BITS));
  const uint32_t tag = (epoch << TX_CACHE_TAG_FP_BITS) | fp;
  const uint32_t idx = (uint32_t)key & TX_CACHE_MASK;
  ticket->slot = -1;
  // The home slot dominates both hits and virgin misses: handle it directly
  // before probing the rest of the window.
  const uint32_t home_tag = cache->tags[idx];
  if (home_tag == 0) {
    tx_cache_set_pending_miss(cache, key, (int)idx, ticket);
    return -1;
  }
  if (home_tag == tag && cache->keys[idx] == key) return cache->winners[idx];
#if defined(__ARM_NEON)
  if (idx <= TX_CACHE_SIZE - TX_CACHE_PROBE) {
    const uint32x4_t cur = vdupq_n_u32(tag);
    const uint32x4_t cur_epoch = vdupq_n_u32(epoch);
    const uint32x4_t zero = vdupq_n_u32(0);
    int first_free = -1;
    for (int base = 0; base < TX_CACHE_PROBE; base += 4) {
      const uint32x4_t tags = vld1q_u32(cache->tags + idx + base);
      const uint32x4_t epoch_cmp =
          vceqq_u32(vshrq_n_u32(tags, TX_CACHE_TAG_FP_BITS), cur_epoch);
      const uint32x4_t tag_cmp = vceqq_u32(tags, cur);
      const uint32x4_t zero_cmp = vceqq_u32(tags, zero);
      const uint32_t masks =
          tx_cache_cmp_masks(epoch_cmp, zero_cmp, tag_cmp);
      const uint32_t match_epoch = masks & 0xfu;
      const uint32_t empty = (masks >> 4) & 0xfu;
      const uint32_t match = (masks >> 8) & 0xfu;
      if (first_free < 0) {
        const uint32_t free_lanes = (~match_epoch) & 0xfu;
        if (free_lanes)
          first_free = (int)idx + base + __builtin_ctz(free_lanes);
      }
      const int first_empty =
          empty ? __builtin_ctz(empty) : TX_CACHE_PROBE;
      uint32_t lanes = match & ((1u << first_empty) - 1u);
      while (lanes) {
        const int p = __builtin_ctz(lanes);
        lanes &= lanes - 1;
        const uint32_t slot = idx + base + p;
        if (cache->keys[slot] == key) return cache->winners[slot];
      }
      if (empty) {
        if (first_free < 0)
          first_free = (int)idx + base + __builtin_ctz(empty);
        tx_cache_set_pending_miss(cache, key, first_free, ticket);
        return -1;
      }
    }
    tx_cache_set_pending_miss(cache, key,
                              first_free >= 0 ? first_free : (int)idx, ticket);
    return -1;
  } else {
    // Wrapping probe window: split the circular tail at the capacity boundary
    // and probe both spans in circular order. Span 2 starts at slot 0 so its
    // masked final group never reads past the array.
    int first_free = -1;
    int winner = -1;
    const int span1 = TX_CACHE_SIZE - (int)idx;
    int p = 0;
    while (p + 4 <= span1) {
      const int r = tx_cache_probe_group4(cache, key, tag, epoch, idx + p, 4,
                                          &first_free, &winner);
      if (r != 0) {
        if (r > 0) return winner;
        tx_cache_set_pending_miss(cache, key, first_free, ticket);
        return -1;
      }
      p += 4;
    }
    for (; p < span1; ++p) {
      const uint32_t slot = idx + p;
      const uint32_t slot_tag = cache->tags[slot];
      if (slot_tag == 0) {
        if (first_free < 0) first_free = (int)slot;
        tx_cache_set_pending_miss(cache, key, first_free, ticket);
        return -1;
      }
      if (slot_tag == tag && cache->keys[slot] == key)
        return cache->winners[slot];
      if (first_free < 0 &&
          (slot_tag >> TX_CACHE_TAG_FP_BITS) != epoch)
        first_free = (int)slot;
    }
    const int span2 = TX_CACHE_PROBE - span1;
    for (p = 0; p < span2; p += 4) {
      const int n = span2 - p < 4 ? span2 - p : 4;
      const int r = tx_cache_probe_group4(cache, key, tag, epoch, (uint32_t)p,
                                          n, &first_free, &winner);
      if (r != 0) {
        if (r > 0) return winner;
        tx_cache_set_pending_miss(cache, key, first_free, ticket);
        return -1;
      }
    }
    tx_cache_set_pending_miss(cache, key,
                              first_free >= 0 ? first_free : (int)idx, ticket);
    return -1;
  }
#endif
  int first_free = -1;
  for (int p = 0; p < TX_CACHE_PROBE; ++p) {
    const uint32_t slot = (idx + p) & TX_CACHE_MASK;
    const uint32_t slot_tag = cache->tags[slot];
    if (slot_tag == 0) {
      tx_cache_set_pending_miss(cache, key,
                                first_free >= 0 ? first_free : (int)slot,
                                ticket);
      return -1;
    }
    if (slot_tag == tag && cache->keys[slot] == key)
      return cache->winners[slot];
    if (first_free < 0 &&
        (slot_tag >> TX_CACHE_TAG_FP_BITS) != epoch)
      first_free = (int)slot;
  }
  tx_cache_set_pending_miss(cache, key,
                            first_free >= 0 ? first_free : (int)idx, ticket);
  return -1;
}

// Takes the first slot in the window that is free, stale, or already this key.
void av2_tx_cache_store(TxCache *cache, uint64_t key, uint16_t winner,
                        const TxCacheTicket *ticket) {
  const uint32_t epoch = cache->scope + 1;
  const uint32_t fp = (uint32_t)(key >> (64 - TX_CACHE_TAG_FP_BITS));
  const uint32_t tag = (epoch << TX_CACHE_TAG_FP_BITS) | fp;
  const uint32_t idx = (uint32_t)key & TX_CACHE_MASK;
  if (ticket->slot >= 0 && ticket->cache == cache &&
      ticket->key == key && ticket->scope == cache->scope &&
      ticket->mutation == tx_cache_mutation) {
    const int slot = ticket->slot;
    cache->keys[slot] = key;
    cache->winners[slot] = winner;
    cache->tags[slot] = tag;
    ++tx_cache_mutation;
    return;
  }
  for (int p = 0; p < TX_CACHE_PROBE; ++p) {
    const uint32_t slot = (idx + p) & TX_CACHE_MASK;
    const uint32_t slot_tag = cache->tags[slot];
    if ((slot_tag >> TX_CACHE_TAG_FP_BITS) != epoch ||
        (slot_tag == tag && cache->keys[slot] == key)) {
      cache->keys[slot] = key;
      cache->winners[slot] = winner;
      cache->tags[slot] = tag;
      ++tx_cache_mutation;
      return;
    }
  }
  // Window full of this scope's entries: overwrite the first so it never
  // stalls.
  cache->keys[idx] = key;
  cache->winners[idx] = winner;
  cache->tags[idx] = tag;
  ++tx_cache_mutation;
}
