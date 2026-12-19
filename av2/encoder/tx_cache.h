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

// Transform search result cache.  An entry holds the transform type that won
// for a key, plus the scope it was produced in so that entries from earlier
// scopes are ignored and recycled instead of cleared.  The table is
// heap-allocated on demand per ThreadData (referenced from TxfmSearchInfo)
// when TX_SPEED_FEATURES::use_tx_result_cache is enabled.
//
// A scope is one superblock row of a tile (see av2_encode_sb_row()). It must
// not be wider: each thread has its own table, and a superblock row is the
// largest unit that is always encoded by a single thread, in the same order,
// regardless of the number of threads or of tile / row multi-threading. With
// a wider (e.g. frame) scope, hits would depend on which blocks the same
// thread happened to encode earlier, making the output depend on the thread
// count.

#ifndef AVM_AV2_ENCODER_TX_CACHE_H_
#define AVM_AV2_ENCODER_TX_CACHE_H_

#include <stdint.h>

#include "config/av2_rtcd.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TX_CACHE_BITS 16  // 64K entries, 1 MiB
#define TX_CACHE_SIZE (1u << TX_CACHE_BITS)
#define TX_CACHE_MASK (TX_CACHE_SIZE - 1u)
#define TX_CACHE_PROBE 8  // linear probe depth

// A tag packs a key fingerprint beside a shortened scope epoch. The epoch is
// compared to tell virgin/stale slots from entries of the current scope; the
// fingerprint rejects same-scope entries before touching the key array.
#define TX_CACHE_TAG_FP_BITS 16
#define TX_CACHE_TAG_FP_MASK ((1u << TX_CACHE_TAG_FP_BITS) - 1u)
#define TX_CACHE_TAG_EPOCH_BITS (32 - TX_CACHE_TAG_FP_BITS)
#define TX_CACHE_TAG_EPOCH_MASK ((1u << TX_CACHE_TAG_EPOCH_BITS) - 1u)

/*! Transform search result cache. Entries are scoped to the scope they were
 *  produced in, so the table is never cleared (except on scope wrap-around).
 *  Tags, keys and the rarely read winner payload live in separate arrays so a
 *  probe only touches the tag array until a tag matches.
 */
typedef struct {
  uint32_t tags[TX_CACHE_SIZE];  // epoch + key fingerprint; 0 means never written
  uint64_t keys[TX_CACHE_SIZE];  // hash of the residual and all state that picks the winner
  uint16_t winners[TX_CACHE_SIZE];  // full tx_type: primary | secondary | secondary set
  uint32_t scope;  // current scope; bumped by av2_tx_cache_new_scope()
} TxCache;

/*! Checked lookup token for the immediate caller's following store. */
typedef struct {
  const TxCache *cache;
  uint64_t key;
  uint64_t mutation;
  uint32_t scope;
  int slot;
} TxCacheTicket;

/*! Folds the remaining state that can flip which candidate wins into the seed
 *  \c h and returns the final, never-zero cache key. \c is_dry_pass keeps the
 *  fast two-pass dry pass, which searches fewer tx types, apart from the rest.
 */
uint64_t av2_tx_cache_mix(uint64_t h, uint32_t sb_row, uint32_t sb_col,
                          int is_inter, int is_fsc, int intra_mode,
                          int rd_model, int skip_trellis, int tx_set_type,
                          int use_qmatrix, int rdmult, int is_dry_pass);

/*! Starts a new scope: all entries stored so far become invisible. */
void av2_tx_cache_new_scope(TxCache *cache);

/*! Returns the winning tx_type cached for \c key in the current scope, or -1
 *  on a miss.
 */
int av2_tx_cache_lookup(const TxCache *cache, uint64_t key,
                        TxCacheTicket *ticket);

/*! Stores \c winner as the result for \c key in the current scope. */
void av2_tx_cache_store(TxCache *cache, uint64_t key, uint16_t winner,
                        const TxCacheTicket *ticket);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AVM_AV2_ENCODER_TX_CACHE_H_
