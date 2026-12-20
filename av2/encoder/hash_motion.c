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

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#include "config/av2_rtcd.h"

#include "avm_dsp/avm_dsp_common.h"
#include "avm_mem/avm_mem.h"
#include "av2/encoder/block.h"
#include "av2/encoder/hash.h"
#include "av2/encoder/hash_motion.h"
#include "avm_util/avm_thread.h"

#define kSrcBits 16
#define kBlockSizeBits 3
#define kMaxAddr (1 << (kSrcBits + kBlockSizeBits))
#define kBucketsPerBlockSize (1u << kSrcBits)
#define kMaxCandidatesPerHashBucket 256u

// Private backing store for hash_table::p_lookup_table. The public header
// keeps the field as an opaque pointer so unrelated translation units do not
// need to know the table layout.
typedef struct {
  block_hash *size_records[1 << kBlockSizeBits];
  size_t size_capacity[1 << kBlockSizeBits];
  uint32_t *bucket_offset;
  uint32_t *bucket_count;
  uint32_t *occupied;
  uint32_t num_occupied;
  uint32_t *alt_counts;
  int alt_active;
  uint32_t occupied_begin[1 << kBlockSizeBits];
  uint32_t occupied_num[1 << kBlockSizeBits];
  int crc_pos_ready;
  int x_major_buckets;
  uint32_t crc_pos[2][16][256];
  uint64_t crc_pos_pair[16][256];
  uint8_t crc_nib[2][16][6][16];
  uint32_t crc_z4[2][3][256];
} hash_table_impl;

static INLINE hash_table_impl *hash_table_get_impl(const hash_table *table) {
  return (hash_table_impl *)(void *)table->p_lookup_table;
}

static INLINE void hash_table_set_impl(hash_table *table,
                                       hash_table_impl *impl) {
  table->p_lookup_table = (Vector **)(void *)impl;
}

// The 24-bit hash CRC is linear over GF(2), so the remainder of a 16-byte
// message is the XOR of one contribution per byte position and value. Build
// those position-specific tables from the configured calculators; returns 0
// (keep the serial calculators) if the layout is not the expected one.
static int hash_table_ensure_crc_pos_tables(hash_table_impl *impl,
                                            CRC_CALCULATOR *calc_1,
                                            CRC_CALCULATOR *calc_2) {
  if (impl == NULL) return 0;
  if (impl->crc_pos_ready) return 1;
  if (calc_1->bits != 24 || calc_2->bits != 24) return 0;
  CRC_CALCULATOR *calcs[2] = { calc_1, calc_2 };
  for (int k = 0; k < 2; k++) {
    const uint32_t mask = calcs[k]->final_result_mask;
    uint32_t(*tab)[256] = impl->crc_pos[k];
    for (int v = 0; v < 256; v++) tab[15][v] = calcs[k]->table[v] & mask;
    for (int pos = 14; pos >= 0; pos--) {
      for (int v = 0; v < 256; v++) {
        const uint32_t r = tab[pos + 1][v];
        tab[pos][v] = ((r << 8) ^ (calcs[k]->table[r >> 16] & mask)) & mask;
      }
    }
  }
  for (int k = 0; k < 2; k++) {
    for (int pos = 0; pos < 16; pos++) {
      for (int v = 0; v < 16; v++) {
        const uint32_t lo = impl->crc_pos[k][pos][v];
        const uint32_t hi = impl->crc_pos[k][pos][v << 4];
        for (int byte = 0; byte < 3; byte++) {
          impl->crc_nib[k][pos][byte][v] = (uint8_t)(lo >> (8 * byte));
          impl->crc_nib[k][pos][3 + byte][v] = (uint8_t)(hi >> (8 * byte));
        }
      }
    }
  }
  for (int pos = 0; pos < 16; pos++) {
    for (int v = 0; v < 256; v++) {
      impl->crc_pos_pair[pos][v] =
          (uint64_t)impl->crc_pos[0][pos][v] |
          ((uint64_t)impl->crc_pos[1][pos][v] << 32);
    }
  }
  for (int k = 0; k < 2; k++) {
    const uint32_t mask = calcs[k]->final_result_mask;
    for (int byte = 0; byte < 3; byte++) {
      for (int v = 0; v < 256; v++) {
        uint32_t r = ((uint32_t)v << (8 * byte)) & mask;
        for (int j = 0; j < 4; j++) {
          r = ((r << 8) ^ (calcs[k]->table[r >> 16] & mask)) & mask;
        }
        impl->crc_z4[k][byte][v] = r;
      }
    }
  }
  impl->crc_pos_ready = 1;
  return 1;
}

static INLINE uint32_t crc_fold_16(const uint32_t (*tab)[256],
                                   const uint8_t *bytes) {
  return tab[0][bytes[0]] ^ tab[1][bytes[1]] ^ tab[2][bytes[2]] ^
         tab[3][bytes[3]] ^ tab[4][bytes[4]] ^ tab[5][bytes[5]] ^
         tab[6][bytes[6]] ^ tab[7][bytes[7]] ^ tab[8][bytes[8]] ^
         tab[9][bytes[9]] ^ tab[10][bytes[10]] ^ tab[11][bytes[11]] ^
         tab[12][bytes[12]] ^ tab[13][bytes[13]] ^ tab[14][bytes[14]] ^
         tab[15][bytes[15]];
}

static INLINE uint32_t crc_shift4(const uint32_t (*z4)[256], uint32_t r) {
  return z4[0][r & 0xff] ^ z4[1][(r >> 8) & 0xff] ^ z4[2][r >> 16];
}

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#define CRC_FOLD_BYTE_32(TAB, K, VA, VB)                                 \
  do {                                                                   \
    const uint8x16_t loa_ = vandq_u8((VA), mask0f);                      \
    const uint8x16_t hia_ = vshrq_n_u8((VA), 4);                         \
    const uint8x16_t lob_ = vandq_u8((VB), mask0f);                      \
    const uint8x16_t hib_ = vshrq_n_u8((VB), 4);                         \
    const uint8_t(*tk_)[16] = (TAB)[K];                                  \
    uint8x16_t tv_ = vld1q_u8(tk_[0]);                                   \
    r0a = veorq_u8(r0a, vqtbl1q_u8(tv_, loa_));                          \
    r0b = veorq_u8(r0b, vqtbl1q_u8(tv_, lob_));                          \
    tv_ = vld1q_u8(tk_[1]);                                              \
    r1a = veorq_u8(r1a, vqtbl1q_u8(tv_, loa_));                          \
    r1b = veorq_u8(r1b, vqtbl1q_u8(tv_, lob_));                          \
    tv_ = vld1q_u8(tk_[2]);                                              \
    r2a = veorq_u8(r2a, vqtbl1q_u8(tv_, loa_));                          \
    r2b = veorq_u8(r2b, vqtbl1q_u8(tv_, lob_));                          \
    tv_ = vld1q_u8(tk_[3]);                                              \
    r0a = veorq_u8(r0a, vqtbl1q_u8(tv_, hia_));                          \
    r0b = veorq_u8(r0b, vqtbl1q_u8(tv_, hib_));                          \
    tv_ = vld1q_u8(tk_[4]);                                              \
    r1a = veorq_u8(r1a, vqtbl1q_u8(tv_, hia_));                          \
    r1b = veorq_u8(r1b, vqtbl1q_u8(tv_, hib_));                          \
    tv_ = vld1q_u8(tk_[5]);                                              \
    r2a = veorq_u8(r2a, vqtbl1q_u8(tv_, hia_));                          \
    r2b = veorq_u8(r2b, vqtbl1q_u8(tv_, hib_));                          \
  } while (0)

#define CRC_FOLD_CHILD_32(PTR, K0)                                       \
  do {                                                                   \
    const uint8x16x4_t ca_ = vld4q_u8((const uint8_t *)(PTR));           \
    const uint8x16x4_t cb_ = vld4q_u8((const uint8_t *)((PTR) + 16));    \
    CRC_FOLD_BYTE_32(tab, (K0) + 0, ca_.val[0], cb_.val[0]);             \
    CRC_FOLD_BYTE_32(tab, (K0) + 1, ca_.val[1], cb_.val[1]);             \
    CRC_FOLD_BYTE_32(tab, (K0) + 2, ca_.val[2], cb_.val[2]);             \
    CRC_FOLD_BYTE_32(tab, (K0) + 3, ca_.val[3], cb_.val[3]);             \
  } while (0)

static INLINE void crc_fold_16x32_neon(const uint8_t tab[16][6][16],
                                       const uint32_t *p0,
                                       const uint32_t *p1,
                                       const uint32_t *p2,
                                       const uint32_t *p3,
                                       uint32_t *dst) {
  const uint8x16_t mask0f = vdupq_n_u8(0x0f);
  const uint8x16_t zero = vdupq_n_u8(0);
  uint8x16_t r0a = zero, r1a = zero, r2a = zero;
  uint8x16_t r0b = zero, r1b = zero, r2b = zero;
  CRC_FOLD_CHILD_32(p0, 0);
  CRC_FOLD_CHILD_32(p1, 4);
  CRC_FOLD_CHILD_32(p2, 8);
  CRC_FOLD_CHILD_32(p3, 12);
  uint8x16x4_t out0 = { { r0a, r1a, r2a, zero } };
  uint8x16x4_t out1 = { { r0b, r1b, r2b, zero } };
  vst4q_u8((uint8_t *)dst, out0);
  vst4q_u8((uint8_t *)(dst + 16), out1);
}
#undef CRC_FOLD_CHILD_32
#undef CRC_FOLD_BYTE_32
#endif

static void get_pixels_in_1D_short_array_by_block_2x2(const uint16_t *y_src,
                                                      int stride,
                                                      uint16_t *p_pixels_in1D) {
  const uint16_t *p_pel = y_src;
  int index = 0;
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2; j++) {
      p_pixels_in1D[index++] = p_pel[j];
    }
    p_pel += stride;
  }
}

static int is_block16_2x2_row_same_value(const uint16_t *p) {
  if (p[0] != p[1] || p[2] != p[3]) {
    return 0;
  }
  return 1;
}

static int is_block16_2x2_col_same_value(const uint16_t *p) {
  if ((p[0] != p[2]) || (p[1] != p[3])) {
    return 0;
  }
  return 1;
}

// the hash value (hash_value1 consists two parts, the first 3 bits relate to
// the block size and the remaining 16 bits are the crc values. This function
// is used to get the first 3 bits.
static int hash_block_size_to_index(int block_size) {
  switch (block_size) {
    case 4: return 0;
    case 8: return 1;
    case 16: return 2;
    case 32: return 3;
    case 64: return 4;
    case 128: return 5;
    case 256: return 6;
    default: return -1;
  }
}

static INLINE uint32_t get_xor_hash_value_hbd(uint16_t a, uint16_t b,
                                              uint16_t c, uint16_t d) {
  // Pack the lower 8 bits of each pixel into 32 bits, XORed with its upper 8
  // bits so no high bit-depth information is discarded. For 8-bit inputs
  // (upper byte 0), this is identical to packing the four bytes directly.
  return (((uint32_t)(a ^ (a >> 8)) & 0xffu) << 24) |
         (((uint32_t)(b ^ (b >> 8)) & 0xffu) << 16) |
         (((uint32_t)(c ^ (c >> 8)) & 0xffu) << 8) |
         ((uint32_t)(d ^ (d >> 8)) & 0xffu);
}

void av2_hash_table_init(IntraBCHashInfo *intrabc_hash_info) {
  if (!intrabc_hash_info->crc_initialized) {
    av2_crc32c_calculator_init(&intrabc_hash_info->crc_calculator);
    intrabc_hash_info->crc_initialized = 1;
  }
  if (!intrabc_hash_info->g_crc_initialized) {
    av2_crc_calculator_init(&intrabc_hash_info->crc_calculator1, 24, 0x5D6DCB);
    av2_crc_calculator_init(&intrabc_hash_info->crc_calculator2, 24, 0x864CFB);
    intrabc_hash_info->g_crc_initialized = 1;
    intrabc_hash_info->intrabc_hash_table.p_lookup_table = NULL;
  }
}

void av2_hash_table_clear_all(hash_table *p_hash_table) {
  hash_table_impl *impl = hash_table_get_impl(p_hash_table);
  if (impl == NULL) {
    return;
  }
  const uint32_t keys_per_size = 1u << kSrcBits;
  for (int s = 0; s < (1 << kBlockSizeBits); s++) {
    const uint32_t n = impl->occupied_num[s];
    if (n == 0) continue;
    if (n > keys_per_size / 2) {
      memset(impl->bucket_count + ((uint32_t)s << kSrcBits), 0,
             (size_t)keys_per_size * sizeof(impl->bucket_count[0]));
    } else {
      const uint32_t begin = impl->occupied_begin[s];
      for (uint32_t i = 0; i < n; i++) {
        impl->bucket_count[impl->occupied[begin + i]] = 0;
      }
    }
    impl->occupied_num[s] = 0;
    impl->occupied_begin[s] = 0;
  }
  impl->num_occupied = 0;
  impl->x_major_buckets = 0;
}

void av2_hash_table_destroy(hash_table *p_hash_table) {
  hash_table_impl *impl = hash_table_get_impl(p_hash_table);
  if (impl == NULL) {
    return;
  }
  av2_hash_table_clear_all(p_hash_table);
  for (int i = 0; i < (1 << kBlockSizeBits); i++) {
    avm_free(impl->size_records[i]);
    impl->size_records[i] = NULL;
    impl->size_capacity[i] = 0;
  }
  avm_free(impl->alt_counts);
  avm_free(impl->bucket_offset);
  avm_free(impl->bucket_count);
  avm_free(impl->occupied);
  avm_free(impl);
  hash_table_set_impl(p_hash_table, NULL);
}

void av2_hash_table_create(hash_table *p_hash_table) {
  hash_table_impl *impl = hash_table_get_impl(p_hash_table);
  if (impl != NULL) {
    av2_hash_table_clear_all(p_hash_table);
    return;
  }
  impl = (hash_table_impl *)avm_malloc(sizeof(*impl));
  memset(impl, 0, sizeof(*impl));
  impl->bucket_offset = (uint32_t *)avm_malloc(sizeof(uint32_t) * kMaxAddr);
  impl->bucket_count = (uint32_t *)avm_malloc(sizeof(uint32_t) * kMaxAddr);
  memset(impl->bucket_count, 0, sizeof(uint32_t) * kMaxAddr);
  impl->occupied = (uint32_t *)avm_malloc(sizeof(uint32_t) * kMaxAddr);
  hash_table_set_impl(p_hash_table, impl);
}

int av2_hash_table_buckets_x_major(const hash_table *p_hash_table) {
  const hash_table_impl *impl = hash_table_get_impl(p_hash_table);
  return impl != NULL && impl->x_major_buckets;
}

int32_t av2_hash_table_count(const hash_table *p_hash_table,
                             uint32_t hash_value) {
  const hash_table_impl *impl = hash_table_get_impl(p_hash_table);
  if (impl != NULL) {
    return (int32_t)impl->bucket_count[hash_value];
  }
  const uint32_t size_index = hash_value >> kSrcBits;
  if (size_index >= NUM_INTRABC_HASH_BLOCK_SIZES) return 0;
  const uint16_t *const bucket_count = p_hash_table->bucket_count[size_index];
  if (bucket_count == NULL) return 0;
  return bucket_count[hash_value & (kBucketsPerBlockSize - 1u)];
}

const block_hash *av2_hash_get_first_block_hash(const hash_table *p_hash_table,
                                                uint32_t hash_value) {
  const hash_table_impl *impl = hash_table_get_impl(p_hash_table);
  if (impl != NULL) {
    const uint32_t count = impl->bucket_count[hash_value];
    assert(count > 0);
    const uint32_t size_idx = hash_value >> kSrcBits;
    assert(size_idx < (uint32_t)(1 << kBlockSizeBits));
    return impl->size_records[size_idx] +
           (impl->bucket_offset[hash_value] - count);
  }
  assert(av2_hash_table_count(p_hash_table, hash_value) > 0);
  const uint32_t size_index = hash_value >> kSrcBits;
  const uint32_t bucket = hash_value & (kBucketsPerBlockSize - 1u);
  const block_hash *const block_hashes = p_hash_table->block_hashes[size_index];
  return &block_hashes[p_hash_table->bucket_start[size_index][bucket]];
}

Iterator av2_hash_get_first_iterator(hash_table *p_hash_table,
                                     uint32_t hash_value) {
  hash_table_impl *impl = hash_table_get_impl(p_hash_table);
  assert(impl != NULL);
  const uint32_t count = impl->bucket_count[hash_value];
  assert(count > 0);
  const uint32_t size_idx = hash_value >> kSrcBits;
  assert(size_idx < (uint32_t)(1 << kBlockSizeBits));
  Iterator iterator;
  iterator.pointer = impl->size_records[size_idx] +
                     (impl->bucket_offset[hash_value] - count);
  iterator.element_size = sizeof(block_hash);
  return iterator;
}

// Upstream per-tile hash table management.
static void hash_table_destroy(hash_table *p_hash_table) {
  for (int i = 0; i < NUM_INTRABC_HASH_BLOCK_SIZES; i++) {
    avm_free(p_hash_table->bucket_count[i]);
    avm_free(p_hash_table->bucket_start[i]);
    avm_free(p_hash_table->block_hashes[i]);
  }
  memset(p_hash_table, 0, sizeof(*p_hash_table));
}

// Empties the table. The buffers are kept for the next frame.
static void hash_table_clear(hash_table *p_hash_table) {
  for (int i = 0; i < NUM_INTRABC_HASH_BLOCK_SIZES; i++) {
    if (p_hash_table->bucket_count[i] == NULL) continue;
    memset(p_hash_table->bucket_count[i], 0,
           kBucketsPerBlockSize * sizeof(*p_hash_table->bucket_count[i]));
  }
}

static void free_tile_tables(IntraBCHashInfo *intrabc_hash_info) {
  for (int i = 0; i < intrabc_hash_info->num_tile_tables; i++) {
    hash_table_destroy(&intrabc_hash_info->tile_tables[i]);
  }
  avm_free(intrabc_hash_info->tile_tables);
  intrabc_hash_info->tile_tables = NULL;
  intrabc_hash_info->num_tile_tables = 0;
  intrabc_hash_info->table_cols = 0;
  intrabc_hash_info->table_rows = 0;
  intrabc_hash_info->tile_cols_per_table = 0;
  intrabc_hash_info->tile_rows_per_table = 0;
}

bool av2_hash_tables_create(IntraBCHashInfo *intrabc_hash_info,
                            int num_tables) {
  if (num_tables <= 0) return false;
  if (intrabc_hash_info->num_tile_tables != num_tables) {
    free_tile_tables(intrabc_hash_info);
    intrabc_hash_info->tile_tables = (hash_table *)avm_calloc(
        (size_t)num_tables, sizeof(*intrabc_hash_info->tile_tables));
    if (intrabc_hash_info->tile_tables == NULL) return false;
    intrabc_hash_info->num_tile_tables = num_tables;
  }
  for (int i = 0; i < num_tables; i++) {
    hash_table_clear(&intrabc_hash_info->tile_tables[i]);
  }
  return true;
}

void av2_hash_free_frame_buffers(IntraBCHashInfo *intrabc_hash_info) {
  for (int i = 0; i < 2; i++) {
    avm_free(intrabc_hash_info->frame_hash_buffer[i]);
    intrabc_hash_info->frame_hash_buffer[i] = NULL;
    intrabc_hash_info->frame_hash_buffer_size[i] = 0;
  }
  intrabc_hash_info->frame_hash_width = 0;
  intrabc_hash_info->frame_hash_height = 0;
}

void av2_hash_tables_destroy(IntraBCHashInfo *intrabc_hash_info) {
  free_tile_tables(intrabc_hash_info);
  av2_hash_free_frame_buffers(intrabc_hash_info);
  av2_hash_table_destroy(&intrabc_hash_info->intrabc_hash_table);
}

// Makes room for the buckets of one block size, if it has none yet. Only the
// block sizes that get built have buckets.
static bool hash_table_reserve_buckets(hash_table *p_hash_table,
                                       int size_index) {
  if (p_hash_table->bucket_count[size_index] != NULL) return true;
  p_hash_table->bucket_count[size_index] = (uint16_t *)avm_calloc(
      kBucketsPerBlockSize, sizeof(*p_hash_table->bucket_count[size_index]));
  p_hash_table->bucket_start[size_index] = (uint32_t *)avm_malloc(
      kBucketsPerBlockSize * sizeof(*p_hash_table->bucket_start[size_index]));
  if (p_hash_table->bucket_count[size_index] == NULL ||
      p_hash_table->bucket_start[size_index] == NULL) {
    avm_free(p_hash_table->bucket_count[size_index]);
    avm_free(p_hash_table->bucket_start[size_index]);
    p_hash_table->bucket_count[size_index] = NULL;
    p_hash_table->bucket_start[size_index] = NULL;
    return false;
  }
  return true;
}

// Makes sure block_hashes[size_index] has room for at least size entries. Its
// old entries are lost even when the function fails.
static bool hash_table_reserve_block_hashes(hash_table *p_hash_table,
                                            int size_index, uint32_t size) {
  if (size <= p_hash_table->block_hashes_size[size_index]) return true;
  avm_free(p_hash_table->block_hashes[size_index]);
  p_hash_table->block_hashes[size_index] = (block_hash *)avm_malloc(
      (size_t)size * sizeof(*p_hash_table->block_hashes[size_index]));
  if (p_hash_table->block_hashes[size_index] == NULL) {
    p_hash_table->block_hashes_size[size_index] = 0;
    return false;
  }
  p_hash_table->block_hashes_size[size_index] = size;
  return true;
}

static INLINE void add_to_bucket_count(uint16_t *count, uint32_t n) {
  const uint32_t sum = (uint32_t)*count + n;
  *count = (uint16_t)AVMMIN(sum, kMaxCandidatesPerHashBucket);
}

static int r5_hash_run_tasks(AVxWorker *workers, int nthreads,
                             AVxWorkerHook hook, void *ctx);

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
typedef struct R5BaseHashCtx {
  const uint16_t *y_src;
  const uint32_t(*z0)[256];
  const uint32_t(*z1)[256];
  const uint64_t(*tp)[256];
  uint32_t *hash0;
  uint32_t *hash1;
  int8_t *same0;
  int8_t *same1;
  uint64_t *prev_blocks;
  int stride;
  int pic_width;
  int x_end;
  int y_end;
  int num_bands;
  int num_workers;
} R5BaseHashCtx;

static int r5_generate_block_2x2_band(void *data1, void *data2) {
  R5BaseHashCtx *const ctx = (R5BaseHashCtx *)data1;
  const int b = (int)(intptr_t)data2;
  if (b >= ctx->num_bands) return 1;
  const int y_start = 1 + (ctx->y_end * b) / ctx->num_bands;
  const int y_stop = 1 + (ctx->y_end * (b + 1)) / ctx->num_bands;
  if (y_start >= y_stop) return 1;
  const int x_end = ctx->x_end;
  const int stride = ctx->stride;
  const int pic_width = ctx->pic_width;
  const uint16_t *const y_src = ctx->y_src;
  const uint64_t(*tp)[256] = ctx->tp;
  const uint32_t(*z0)[256] = ctx->z0;
  const uint32_t(*z1)[256] = ctx->z1;
  uint64_t *const prev = ctx->prev_blocks + (size_t)b * (size_t)x_end;
  const uint16_t *const seed_row = y_src + (size_t)(y_start - 1) * stride;
  for (int x = 0; x < x_end; x++) {
    const uint16_t p0 = seed_row[x];
    const uint16_t p1 = seed_row[x + 1];
    prev[x] = tp[12][p0 & 0xff] ^ tp[13][p0 >> 8] ^ tp[14][p1 & 0xff] ^
              tp[15][p1 >> 8];
  }
  for (int y_pos = y_start; y_pos < y_stop; y_pos++) {
    const uint16_t *const row = y_src + (size_t)y_pos * stride;
    const uint16_t *const prev_row = y_src + (size_t)(y_pos - 1) * stride;
    const int out_pos = (y_pos - 1) * pic_width;
    for (int x = 0; x < x_end; x++) {
      const uint16_t p0 = row[x];
      const uint16_t p1 = row[x + 1];
      const uint64_t cur =
          tp[12][p0 & 0xff] ^ tp[13][p0 >> 8] ^ tp[14][p1 & 0xff] ^
          tp[15][p1 >> 8];
      const int pos = out_pos + x;
      const uint64_t prev_pair = prev[x];
      ctx->hash0[pos] = crc_shift4(z0, (uint32_t)prev_pair) ^ (uint32_t)cur;
      ctx->hash1[pos] = crc_shift4(z1, (uint32_t)(prev_pair >> 32)) ^
                        (uint32_t)(cur >> 32);
      const uint16_t tl = prev_row[x];
      const uint16_t tr = prev_row[x + 1];
      ctx->same0[pos] = (tl == tr && p0 == p1) ? 1 : 0;
      ctx->same1[pos] = (tl == p0 && tr == p1) ? 1 : 0;
      prev[x] = cur;
    }
  }
  return 1;
}
#endif

static void generate_block_2x2_hash_value_impl(
    IntraBCHashInfo *intrabc_hash_info, const YV12_BUFFER_CONFIG *picture,
    uint32_t *pic_block_hash[2], int8_t *pic_block_same_info[3],
    AVxWorker *workers, int nthreads) {
  const int width = 2;
  const int height = 2;
  const int x_end = picture->y_crop_width - width + 1;
  const int y_end = picture->y_crop_height - height + 1;
  CRC_CALCULATOR *calc_1 = &intrabc_hash_info->crc_calculator1;
  CRC_CALCULATOR *calc_2 = &intrabc_hash_info->crc_calculator2;
  hash_table_impl *impl =
      hash_table_get_impl(&intrabc_hash_info->intrabc_hash_table);

  if (x_end > 0 && y_end > 0 &&
      hash_table_ensure_crc_pos_tables(impl, calc_1, calc_2)) {
    const int stride = picture->y_stride;
    const int pic_width = picture->y_crop_width;
    const uint16_t *const y_src = picture->y_buffer;
    const uint32_t(*z0)[256] = impl->crc_z4[0];
    const uint32_t(*z1)[256] = impl->crc_z4[1];
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    const uint64_t(*tp)[256] = impl->crc_pos_pair;
    if (workers != NULL && nthreads > 1 && y_end >= 8) {
      int num_bands = nthreads;
      if (num_bands > y_end) num_bands = y_end;
      if (num_bands > MAX_NUM_THREADS) num_bands = MAX_NUM_THREADS;
      if (num_bands > 1) {
        uint64_t *prev_blocks = (uint64_t *)avm_malloc(
            (size_t)num_bands * (size_t)x_end * sizeof(uint64_t));
        if (prev_blocks != NULL) {
          R5BaseHashCtx ctx;
          ctx.y_src = y_src;
          ctx.z0 = z0;
          ctx.z1 = z1;
          ctx.tp = tp;
          ctx.hash0 = pic_block_hash[0];
          ctx.hash1 = pic_block_hash[1];
          ctx.same0 = pic_block_same_info[0];
          ctx.same1 = pic_block_same_info[1];
          ctx.prev_blocks = prev_blocks;
          ctx.stride = stride;
          ctx.pic_width = pic_width;
          ctx.x_end = x_end;
          ctx.y_end = y_end;
          ctx.num_bands = num_bands;
          ctx.num_workers = nthreads;
          const int ok = r5_hash_run_tasks(workers, num_bands,
                                           r5_generate_block_2x2_band, &ctx);
          avm_free(prev_blocks);
          if (ok) return;
        }
      }
    }
    uint64_t *row_buf = (uint64_t *)avm_malloc(sizeof(uint64_t) * x_end);
    uint64_t *prev = row_buf;

    // A row pair feeds the bottom half of the window above it and the top
    // half of the window below it. Keep each row's contribution once and
    // shift it by the exact four-byte CRC offset. Each position table entry
    // carries both polynomial contributions in separate 32-bit halves.
    for (int x = 0; x < x_end; x++) {
      const uint16_t p0 = y_src[x];
      const uint16_t p1 = y_src[x + 1];
      prev[x] = tp[12][p0 & 0xff] ^ tp[13][p0 >> 8] ^ tp[14][p1 & 0xff] ^
                tp[15][p1 >> 8];
    }

    int out_pos = 0;
    for (int y_pos = 1; y_pos <= y_end; y_pos++) {
      const uint16_t *const row = y_src + y_pos * stride;
      const uint16_t *const prev_row = y_src + (y_pos - 1) * stride;
      for (int x = 0; x < x_end; x++) {
        const uint16_t p0 = row[x];
        const uint16_t p1 = row[x + 1];
        const uint64_t cur =
            tp[12][p0 & 0xff] ^ tp[13][p0 >> 8] ^ tp[14][p1 & 0xff] ^
            tp[15][p1 >> 8];
        const int pos = out_pos + x;
        const uint64_t prev_pair = prev[x];
        pic_block_hash[0][pos] =
            crc_shift4(z0, (uint32_t)prev_pair) ^ (uint32_t)cur;
        pic_block_hash[1][pos] =
            crc_shift4(z1, (uint32_t)(prev_pair >> 32)) ^
            (uint32_t)(cur >> 32);
        const uint16_t tl = prev_row[x];
        const uint16_t tr = prev_row[x + 1];
        pic_block_same_info[0][pos] = (tl == tr && p0 == p1) ? 1 : 0;
        pic_block_same_info[1][pos] = (tl == p0 && tr == p1) ? 1 : 0;
        prev[x] = cur;
      }
      out_pos += pic_width;
    }
    avm_free(row_buf);
    return;
#else
    const uint32_t(*t0)[256] = impl->crc_pos[0];
    const uint32_t(*t1)[256] = impl->crc_pos[1];
    uint32_t *row_buf = (uint32_t *)avm_malloc(sizeof(uint32_t) * 2 * x_end);
    uint32_t *prev0 = row_buf;
    uint32_t *prev1 = row_buf + x_end;
    for (int x = 0; x < x_end; x++) {
      const uint16_t p0 = y_src[x];
      const uint16_t p1 = y_src[x + 1];
      prev0[x] = t0[12][p0 & 0xff] ^ t0[13][p0 >> 8] ^ t0[14][p1 & 0xff] ^
                 t0[15][p1 >> 8];
      prev1[x] = t1[12][p0 & 0xff] ^ t1[13][p0 >> 8] ^ t1[14][p1 & 0xff] ^
                 t1[15][p1 >> 8];
    }
    int out_pos = 0;
    for (int y_pos = 1; y_pos <= y_end; y_pos++) {
      const uint16_t *const row = y_src + y_pos * stride;
      const uint16_t *const prev_row = y_src + (y_pos - 1) * stride;
      for (int x = 0; x < x_end; x++) {
        const uint16_t p0 = row[x];
        const uint16_t p1 = row[x + 1];
        const uint32_t cur0 = t0[12][p0 & 0xff] ^ t0[13][p0 >> 8] ^
                              t0[14][p1 & 0xff] ^ t0[15][p1 >> 8];
        const uint32_t cur1 = t1[12][p0 & 0xff] ^ t1[13][p0 >> 8] ^
                              t1[14][p1 & 0xff] ^ t1[15][p1 >> 8];
        const int pos = out_pos + x;
        pic_block_hash[0][pos] = crc_shift4(z0, prev0[x]) ^ cur0;
        pic_block_hash[1][pos] = crc_shift4(z1, prev1[x]) ^ cur1;
        const uint16_t tl = prev_row[x];
        const uint16_t tr = prev_row[x + 1];
        pic_block_same_info[0][pos] = (tl == tr && p0 == p1) ? 1 : 0;
        pic_block_same_info[1][pos] = (tl == p0 && tr == p1) ? 1 : 0;
        prev0[x] = cur0;
        prev1[x] = cur1;
      }
      out_pos += pic_width;
    }
    avm_free(row_buf);
    return;
#endif
  }

  const int length = width * 2;
  uint16_t p[4];
  int pos = 0;
  for (int y_pos = 0; y_pos < y_end; y_pos++) {
    for (int x_pos = 0; x_pos < x_end; x_pos++) {
      get_pixels_in_1D_short_array_by_block_2x2(
          picture->y_buffer + y_pos * picture->y_stride + x_pos,
          picture->y_stride, p);
      pic_block_same_info[0][pos] = is_block16_2x2_row_same_value(p);
      pic_block_same_info[1][pos] = is_block16_2x2_col_same_value(p);

      pic_block_hash[0][pos] =
          av2_get_crc_value(calc_1, (uint8_t *)p, length * sizeof(p[0]));
      pic_block_hash[1][pos] =
          av2_get_crc_value(calc_2, (uint8_t *)p, length * sizeof(p[0]));
      pos++;
    }
    pos += width - 1;
  }
}

void av2_generate_block_2x2_hash_value(IntraBCHashInfo *intrabc_hash_info,
                                       const YV12_BUFFER_CONFIG *picture,
                                       uint32_t *pic_block_hash[2],
                                       int8_t *pic_block_same_info[3]) {
  generate_block_2x2_hash_value_impl(intrabc_hash_info, picture,
                                     pic_block_hash, pic_block_same_info, NULL,
                                     0);
}

static int hash_primary_keys_repetitive(const uint32_t *src_hash0,
                                        const int8_t *same0,
                                        const int8_t *same1,
                                        const uint32_t (*crc_tab)[256],
                                        int pic_width, int x_end, int y_end,
                                        int block_size, int src_size,
                                        int quad_size) {
  const int size_minus_1 = block_size - 1;
  const uint32_t crc_mask = (1u << kSrcBits) - 1;
  uint32_t pilot[64];
  int n = 0;
  for (int y_pos = 0; y_pos < y_end && n < 64; y_pos++) {
    const int row = y_pos * pic_width;
    const int y_aligned = ((y_pos & size_minus_1) == 0);
    for (int x_pos = 0; x_pos < x_end && n < 64; x_pos++) {
      const int idx = row + x_pos;
      const int8_t s0 = same0[idx] & same0[idx + quad_size] &
                        same0[idx + src_size] &
                        same0[idx + src_size * pic_width] &
                        same0[idx + src_size * pic_width + quad_size] &
                        same0[idx + src_size * pic_width + src_size];
      const int8_t s1 = same1[idx] & same1[idx + src_size] &
                        same1[idx + quad_size * pic_width] &
                        same1[idx + quad_size * pic_width + src_size] &
                        same1[idx + src_size * pic_width] &
                        same1[idx + src_size * pic_width + src_size];
      if ((((int)s0 | (int)s1) != 0) &&
          !(y_aligned && ((x_pos & size_minus_1) == 0))) {
        continue;
      }
      uint32_t msg[4] = {
        src_hash0[idx], src_hash0[idx + src_size],
        src_hash0[idx + src_size * pic_width],
        src_hash0[idx + src_size * pic_width + src_size]
      };
      pilot[n++] = crc_fold_16(crc_tab, (const uint8_t *)msg) & crc_mask;
    }
  }
  if (n < 8) return 0;
  for (int i = 1; i < n; i++) {
    const uint32_t v = pilot[i];
    int j = i - 1;
    while (j >= 0 && pilot[j] > v) {
      pilot[j + 1] = pilot[j];
      j--;
    }
    pilot[j + 1] = v;
  }
  int max_run = 1, run = 1;
  for (int i = 1; i < n; i++) {
    run = (pilot[i] == pilot[i - 1]) ? run + 1 : 1;
    if (run > max_run) max_run = run;
  }
  return max_run >= 8 && max_run * 4 >= n;
}

void av2_generate_block_hash_value_legacy(
    IntraBCHashInfo *intrabc_hash_info, const YV12_BUFFER_CONFIG *picture,
                                   int block_size,
                                   uint32_t *src_pic_block_hash[2],
                                   uint32_t *dst_pic_block_hash[2],
                                   int8_t *src_pic_block_same_info[3],
                                   int8_t *dst_pic_block_same_info[3],
                                   int count_keys) {
  CRC_CALCULATOR *calc_1 = &intrabc_hash_info->crc_calculator1;
  CRC_CALCULATOR *calc_2 = &intrabc_hash_info->crc_calculator2;
  hash_table_impl *impl =
      hash_table_get_impl(&intrabc_hash_info->intrabc_hash_table);
  const int use_pos_tables =
      hash_table_ensure_crc_pos_tables(impl, calc_1, calc_2);

  const int pic_width = picture->y_crop_width;
  const int x_end = picture->y_crop_width - block_size + 1;
  const int y_end = picture->y_crop_height - block_size + 1;

  const int src_size = block_size >> 1;
  const int quad_size = block_size >> 2;
  const int crc_mask = (1 << kSrcBits) - 1;
  uint32_t *key_counts = NULL;
  int use_alt = 0;
  if (count_keys) {
    const int add_value = hash_block_size_to_index(block_size);
    assert(add_value >= 0);
    assert(impl != NULL);
    key_counts = impl->bucket_count + (add_value << kSrcBits);
    memset(key_counts, 0, (size_t)(1 << kSrcBits) * sizeof(key_counts[0]));
    use_alt = use_pos_tables &&
              hash_primary_keys_repetitive(
                  src_pic_block_hash[0], src_pic_block_same_info[0],
                  src_pic_block_same_info[1], impl->crc_pos[0], pic_width,
                  x_end, y_end, block_size, src_size, quad_size);
    if (use_alt) {
      if (impl->alt_counts == NULL) {
        impl->alt_counts = (uint32_t *)avm_malloc(
            (size_t)(1 << kSrcBits) * sizeof(impl->alt_counts[0]));
      }
      if (impl->alt_counts != NULL) {
        memset(impl->alt_counts, 0,
               (size_t)(1 << kSrcBits) * sizeof(impl->alt_counts[0]));
        impl->alt_active = 1;
      } else {
        use_alt = 0;
        impl->alt_active = 0;
      }
    } else {
      impl->alt_active = 0;
    }
  }

  uint32_t p[4];
  const int length = sizeof(p);

  const int8_t *const same0 = src_pic_block_same_info[0];
  const int8_t *const same1 = src_pic_block_same_info[1];
  int8_t *const out_same0 = dst_pic_block_same_info[0];
  int8_t *const out_same1 = dst_pic_block_same_info[1];
  int8_t *const out_same2 = dst_pic_block_same_info[2];
  const int size_minus_1 = block_size - 1;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
  int8_t align_lanes[16];
  for (int i = 0; i < 16; i++) {
    align_lanes[i] = ((i & size_minus_1) == 0) ? 1 : 0;
  }
  const int8x16_t align_vec = vld1q_s8(align_lanes);
  const int8x16_t one_vec = vdupq_n_s8(1);
#endif

  int pos = 0;
  int alt_parity = 0;
  for (int y_pos = 0; y_pos < y_end; y_pos++) {
    const int y_aligned = ((y_pos & size_minus_1) == 0);
    int x_pos = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    for (; x_pos + 16 <= x_end; x_pos += 16) {
      const int base = pos + x_pos;
      int8x16_t s0 = vld1q_s8(same0 + base);
      s0 = vandq_s8(s0, vld1q_s8(same0 + base + quad_size));
      s0 = vandq_s8(s0, vld1q_s8(same0 + base + src_size));
      s0 = vandq_s8(s0, vld1q_s8(same0 + base + src_size * pic_width));
      s0 = vandq_s8(
          s0, vld1q_s8(same0 + base + src_size * pic_width + quad_size));
      s0 = vandq_s8(
          s0, vld1q_s8(same0 + base + src_size * pic_width + src_size));
      int8x16_t s1 = vld1q_s8(same1 + base);
      s1 = vandq_s8(s1, vld1q_s8(same1 + base + src_size));
      s1 = vandq_s8(s1, vld1q_s8(same1 + base + quad_size * pic_width));
      s1 = vandq_s8(
          s1, vld1q_s8(same1 + base + quad_size * pic_width + src_size));
      s1 = vandq_s8(s1, vld1q_s8(same1 + base + src_size * pic_width));
      s1 = vandq_s8(
          s1, vld1q_s8(same1 + base + src_size * pic_width + src_size));
      vst1q_s8(out_same0 + base, s0);
      vst1q_s8(out_same1 + base, s1);
      if (block_size >= 4) {
        int8x16_t s2 = veorq_s8(vorrq_s8(s0, s1), one_vec);
        if (y_aligned && (block_size <= 16 || (x_pos & size_minus_1) == 0)) {
          s2 = vorrq_s8(s2, align_vec);
        }
        vst1q_s8(out_same2 + base, s2);
      }
    }
#endif
    for (; x_pos < x_end; x_pos++) {
      const int idx = pos + x_pos;
      const int8_t s0 = same0[idx] & same0[idx + quad_size] &
                        same0[idx + src_size] &
                        same0[idx + src_size * pic_width] &
                        same0[idx + src_size * pic_width + quad_size] &
                        same0[idx + src_size * pic_width + src_size];
      const int8_t s1 = same1[idx] & same1[idx + src_size] &
                        same1[idx + quad_size * pic_width] &
                        same1[idx + quad_size * pic_width + src_size] &
                        same1[idx + src_size * pic_width] &
                        same1[idx + src_size * pic_width + src_size];
      out_same0[idx] = s0;
      out_same1[idx] = s1;
      if (block_size >= 4) {
        const int aligned = y_aligned && ((x_pos & size_minus_1) == 0);
        out_same2[idx] = (int8_t)((((int)s0 | (int)s1) == 0) | aligned);
      }
    }
    x_pos = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (use_pos_tables) {
      const uint32_t *const src0 = src_pic_block_hash[0];
      const uint32_t *const src1 = src_pic_block_hash[1];
      uint32_t *const dst0 = dst_pic_block_hash[0];
      uint32_t *const dst1 = dst_pic_block_hash[1];
      for (; x_pos + 32 <= x_end; x_pos += 32) {
        const int idx = pos + x_pos;
        crc_fold_16x32_neon(impl->crc_nib[0], src0 + idx,
                            src0 + idx + src_size,
                            src0 + idx + src_size * pic_width,
                            src0 + idx + src_size * pic_width + src_size,
                            dst0 + idx);
        crc_fold_16x32_neon(impl->crc_nib[1], src1 + idx,
                            src1 + idx + src_size,
                            src1 + idx + src_size * pic_width,
                            src1 + idx + src_size * pic_width + src_size,
                            dst1 + idx);
        if (key_counts != NULL) {
          for (int t = 0; t < 32; t++) {
            const int pidx = idx + t;
            if (out_same2[pidx]) {
              const uint32_t hk = dst0[pidx] & crc_mask;
              if (use_alt && (alt_parity++ & 1)) {
                impl->alt_counts[hk]++;
              } else {
                key_counts[hk]++;
              }
            }
          }
        }
      }
    }
#endif
    for (; x_pos < x_end; x_pos++) {
      const int idx = pos + x_pos;
      p[0] = src_pic_block_hash[0][idx];
      p[1] = src_pic_block_hash[0][idx + src_size];
      p[2] = src_pic_block_hash[0][idx + src_size * pic_width];
      p[3] = src_pic_block_hash[0][idx + src_size * pic_width + src_size];
      const uint32_t hash0 =
          use_pos_tables
              ? crc_fold_16(impl->crc_pos[0], (const uint8_t *)p)
              : av2_get_crc_value(calc_1, (uint8_t *)p, length);
      dst_pic_block_hash[0][idx] = hash0;

      p[0] = src_pic_block_hash[1][idx];
      p[1] = src_pic_block_hash[1][idx + src_size];
      p[2] = src_pic_block_hash[1][idx + src_size * pic_width];
      p[3] = src_pic_block_hash[1][idx + src_size * pic_width + src_size];
      dst_pic_block_hash[1][idx] =
          use_pos_tables
              ? crc_fold_16(impl->crc_pos[1], (const uint8_t *)p)
              : av2_get_crc_value(calc_2, (uint8_t *)p, length);

      if (key_counts != NULL && out_same2[idx]) {
        const uint32_t hk = hash0 & crc_mask;
        if (use_alt && (alt_parity++ & 1)) {
          impl->alt_counts[hk]++;
        } else {
          key_counts[hk]++;
        }
      }
    }
    pos += pic_width;
  }
}

#define R5_HASH_STRIP_COLS 32
#define R5_HASH_REJECT_MASK 0x80000000u

typedef struct R5HashScatterCtx {
  const uint32_t *hash0;
  const uint32_t *hash1;
  const int8_t *is_added;
  int pic_width;
  int y_end;
  int x_end;
  int add_base;
  int num_keys;
  int num_sets;
  size_t strip_elems;
  block_hash *records;
  uint32_t *set_counts;
  uint32_t *set_offsets;
  uint32_t **strip_hashes;
  uint64_t **stageds;
  int *strip_begin;
  int *strip_end;
} R5HashScatterCtx;

static int r5_hash_run_tasks(AVxWorker *workers, int nthreads,
                             AVxWorkerHook hook, void *ctx) {
  if (workers == NULL || nthreads <= 1) {
    return hook(ctx, (void *)(intptr_t)0);
  }
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int i = 1; i < nthreads; ++i) {
    AVxWorker *const worker = &workers[i - 1];
    worker->hook = hook;
    worker->data1 = ctx;
    worker->data2 = (void *)(intptr_t)i;
    worker->had_error = 0;
    winterface->launch(worker);
  }
  int ok = hook(ctx, (void *)(intptr_t)0);
  for (int i = 1; i < nthreads; ++i) {
    if (!winterface->sync(&workers[i - 1])) ok = 0;
  }
  return ok;
}

static int r5_hash_scatter_count(void *data1, void *data2) {
  R5HashScatterCtx *const ctx = (R5HashScatterCtx *)data1;
  const int b = (int)(intptr_t)data2;
  if (b >= ctx->num_sets) return 1;
  uint32_t *const counts =
      ctx->set_counts + (size_t)b * (size_t)ctx->num_keys;
  memset(counts, 0, (size_t)ctx->num_keys * sizeof(counts[0]));
  int x0 = ctx->strip_begin[b] * R5_HASH_STRIP_COLS;
  int x1 = ctx->strip_end[b] * R5_HASH_STRIP_COLS;
  if (x1 > ctx->x_end) x1 = ctx->x_end;
  const int pic_width = ctx->pic_width;
  const int crc_mask = ctx->num_keys - 1;
  for (int y_pos = 0; y_pos < ctx->y_end; y_pos++) {
    const size_t row = (size_t)y_pos * (size_t)pic_width;
    const uint32_t *const hash0_row = ctx->hash0 + row;
    const int8_t *const added_row =
        ctx->is_added != NULL ? ctx->is_added + row : NULL;
    for (int x = x0; x < x1; x++) {
      uint32_t h0 = hash0_row[x];
      if (added_row != NULL) {
        h0 |= added_row[x] ? 0u : R5_HASH_REJECT_MASK;
      }
      if (!(h0 & R5_HASH_REJECT_MASK)) {
        counts[h0 & crc_mask]++;
      }
    }
  }
  return 1;
}

static int r5_hash_scatter_emit(void *data1, void *data2) {
  R5HashScatterCtx *const ctx = (R5HashScatterCtx *)data1;
  const int b = (int)(intptr_t)data2;
  if (b >= ctx->num_sets) return 1;
  uint32_t *const cursor =
      ctx->set_offsets + (size_t)b * (size_t)ctx->num_keys;
  const int pic_width = ctx->pic_width;
  const int y_end = ctx->y_end;
  const int crc_mask = ctx->num_keys - 1;
  const int add_base = ctx->add_base;
  const int strip_cols = R5_HASH_STRIP_COLS;
  const int crc_mask_u = crc_mask;
  const int group_bits = 4;
  const int num_groups = 1 << group_bits;
  const int pack_secondary = (y_end <= 2048);
  const size_t strip_elems = ctx->strip_elems;
  uint32_t *const strip_hash0 = ctx->strip_hashes[b];
  uint32_t *const strip_hash1 = strip_hash0 + strip_elems;
  uint64_t *const staged = ctx->stageds[b];
  block_hash *const records = ctx->records;
  const uint32_t *const src_hash0 = ctx->hash0;
  const uint32_t *const src_hash1 = ctx->hash1;
  const int8_t *const src_is_added = ctx->is_added;
  for (int strip = ctx->strip_begin[b]; strip < ctx->strip_end[b]; strip++) {
    const int x0 = strip * strip_cols;
    const int sw = ctx->x_end - x0 < strip_cols ? ctx->x_end - x0 : strip_cols;
    uint32_t group_count[1 << 4] = { 0 };
    for (int y_pos = 0; y_pos < y_end; y_pos++) {
      const int row = y_pos * pic_width + x0;
      for (int dx = 0; dx < sw; dx++) {
        const int src_pos = row + dx;
        const size_t dst = (size_t)dx * y_end + y_pos;
        uint32_t h0 = src_hash0[src_pos];
        if (src_is_added != NULL) {
          h0 |= src_is_added[src_pos] ? 0u : R5_HASH_REJECT_MASK;
        }
        strip_hash0[dst] = h0;
        strip_hash1[dst] = src_hash1[src_pos];
        if (!(h0 & R5_HASH_REJECT_MASK)) {
          group_count[(h0 & crc_mask_u) >> (16 - group_bits)]++;
        }
      }
    }
    uint32_t group_start[1 << 4];
    uint32_t group_cursor[1 << 4];
    uint32_t group_total = 0;
    int nonzero_groups = 0;
    for (int g = 0; g < num_groups; g++) {
      group_start[g] = group_total;
      group_cursor[g] = group_total;
      if (group_count[g] != 0) nonzero_groups++;
      group_total += group_count[g];
    }
    if (nonzero_groups == 1) {
      for (int dx = 0; dx < sw; dx++) {
        const uint32_t *const hash0 = strip_hash0 + (size_t)dx * y_end;
        const uint32_t *const hash1 = strip_hash1 + (size_t)dx * y_end;
        for (int y_pos = 0; y_pos < y_end; y_pos++) {
          const uint32_t h0 = hash0[y_pos];
          if (!(h0 & R5_HASH_REJECT_MASK)) {
            const uint32_t key = h0 & crc_mask_u;
            block_hash *const curr = &records[cursor[key]++];
            curr->x = (uint16_t)(x0 + dx);
            curr->y = (uint16_t)y_pos;
            curr->hash_value2 = hash1[y_pos];
          }
        }
      }
      continue;
    }
    for (int dx = 0; dx < sw; dx++) {
      const uint32_t *hash0 = strip_hash0 + (size_t)dx * y_end;
      for (int y_pos = 0; y_pos < y_end; y_pos++) {
        const uint32_t h0 = hash0[y_pos];
        if (!(h0 & R5_HASH_REJECT_MASK)) {
          const uint32_t key = h0 & crc_mask_u;
          const int g = (int)(key >> (16 - group_bits));
          uint64_t entry = (uint64_t)key | ((uint64_t)dx << 16) |
                           ((uint64_t)y_pos << 21);
          if (pack_secondary)
            entry |= (uint64_t)strip_hash1[(size_t)dx * y_end + y_pos] << 32;
          staged[group_cursor[g]++] = entry;
        }
      }
    }
    for (int g = 0; g < num_groups; g++) {
      for (uint32_t si = group_start[g]; si < group_cursor[g]; si++) {
        const uint64_t entry = staged[si];
        const uint32_t key = (uint32_t)(entry & 0xffffu);
        const int dx = (int)((entry >> 16) & 31u);
        const int y_pos = pack_secondary ? (int)((entry >> 21) & 0x7ffu)
                                         : (int)(entry >> 21);
        block_hash *const curr = &records[cursor[key]++];
        curr->x = (uint16_t)(x0 + dx);
        curr->y = (uint16_t)y_pos;
        curr->hash_value2 =
            pack_secondary ? (uint32_t)(entry >> 32)
                           : strip_hash1[(size_t)dx * y_end + y_pos];
      }
    }
  }
  (void)add_base;
  return 1;
}

static void add_to_hash_map_impl(hash_table *p_hash_table,
                                 uint32_t *pic_hash[2], int8_t *pic_is_same,
                                 int pic_width, int pic_height, int block_size,
                                 AVxWorker *workers, int nthreads) {
  hash_table_impl *const impl = hash_table_get_impl(p_hash_table);
  const int x_end = pic_width - block_size + 1;
  const int y_end = pic_height - block_size + 1;
  if (x_end <= 0 || y_end <= 0) return;

  const int8_t *src_is_added = pic_is_same;
  const uint32_t *src_hash[2] = { pic_hash[0], pic_hash[1] };

  const int add_value = hash_block_size_to_index(block_size);
  assert(add_value >= 0);
  const int size_index = add_value;
  const int add_base = add_value << kSrcBits;
  const int crc_mask = (1 << kSrcBits) - 1;
  const int num_keys = 1 << kSrcBits;
  const uint32_t reject_mask = 0x80000000u;

  // The per-key histogram was filled while generating this size's parent
  // hashes; prefix-sum it into one contiguous record span per primary hash.
  // The scatter below keeps the original x-major, y-inner insertion order,
  // so bucket hit order is unchanged.
  uint32_t *const counts = impl->bucket_count + add_base;
  if (impl->alt_active) {
    uint32_t *const alt = impl->alt_counts;
    for (int k = 0; k < num_keys; k++) {
      counts[k] += alt[k];
      alt[k] = 0;
    }
    impl->alt_active = 0;
  }

  const uint32_t occupied_begin = impl->num_occupied;
  uint32_t call_total = 0;
  int i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
  {
    const uint32x4_t zero4 = vdupq_n_u32(0);
    const uint32_t lane_offsets[4] = { 0, 1, 2, 3 };
    const uint32x4_t lane_vec = vld1q_u32(lane_offsets);
    for (; i + 4 <= num_keys; i += 4) {
      const uint32x4_t c = vld1q_u32(counts + i);
      if (vminvq_u32(c) != 0) {
        const uint32x4_t s1 = vaddq_u32(c, vextq_u32(zero4, c, 3));
        const uint32x4_t incl = vaddq_u32(s1, vextq_u32(zero4, s1, 2));
        const uint32x4_t excl = vsubq_u32(incl, c);
        const uint32x4_t offsets =
            vaddq_u32(excl, vdupq_n_u32(call_total));
        const uint32_t key = (uint32_t)add_base + (uint32_t)i;
        vst1q_u32(impl->bucket_offset + key, offsets);
        const uint32x4_t keys = vaddq_u32(vdupq_n_u32(key), lane_vec);
        assert(impl->num_occupied + 4 <= kMaxAddr);
        vst1q_u32(impl->occupied + impl->num_occupied, keys);
        impl->num_occupied += 4;
        call_total += vgetq_lane_u32(incl, 3);
      } else {
        for (int j = 0; j < 4; j++) {
          const uint32_t cv = counts[i + j];
          if (cv != 0) {
            const uint32_t key = (uint32_t)add_base + (uint32_t)(i + j);
            impl->bucket_offset[key] = call_total;
            assert(impl->num_occupied < kMaxAddr);
            impl->occupied[impl->num_occupied++] = key;
            call_total += cv;
          }
        }
      }
    }
  }
#endif
  for (; i < num_keys; i++) {
    const uint32_t c = counts[i];
    if (c != 0) {
      const uint32_t key = (uint32_t)add_base + (uint32_t)i;
      impl->bucket_offset[key] = call_total;
      assert(impl->num_occupied < kMaxAddr);
      impl->occupied[impl->num_occupied++] = key;
      call_total += c;
    }
  }
  impl->occupied_begin[size_index] = occupied_begin;
  impl->occupied_num[size_index] = impl->num_occupied - occupied_begin;
  if (call_total == 0) return;
  if ((size_t)call_total > impl->size_capacity[size_index]) {
    size_t new_capacity = impl->size_capacity[size_index]
                              ? impl->size_capacity[size_index]
                              : 1024;
    while (new_capacity < (size_t)call_total) new_capacity *= 2;
    block_hash *const grown =
        (block_hash *)avm_malloc(new_capacity * sizeof(block_hash));
    avm_free(impl->size_records[size_index]);
    impl->size_records[size_index] = grown;
    impl->size_capacity[size_index] = new_capacity;
  }
  block_hash *const records = impl->size_records[size_index];

  // The map is filled column-major (x outer, y inner) while the hash planes
  // are stored row-major. Read 32 adjacent columns at a time into a
  // transposed scratch strip so each row is fetched from one cache line
  // instead of striding across the picture once per x, then emit the columns
  // in the original x-major order so bucket insertion order is unchanged.
  const int strip_cols = 32;
  const size_t strip_elems = (size_t)strip_cols * (size_t)y_end;
  const int num_strips = (x_end + strip_cols - 1) / strip_cols;
  int parallel_sets = 0;
  if (workers != NULL && nthreads > 1 && num_strips > 1) {
    parallel_sets = nthreads < num_strips ? nthreads : num_strips;
    if (parallel_sets > MAX_NUM_THREADS) parallel_sets = MAX_NUM_THREADS;
  }
  if (parallel_sets > 1) {
    R5HashScatterCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.hash0 = src_hash[0];
    ctx.hash1 = src_hash[1];
    ctx.is_added = src_is_added;
    ctx.pic_width = pic_width;
    ctx.y_end = y_end;
    ctx.x_end = x_end;
    ctx.add_base = add_base;
    ctx.num_keys = num_keys;
    ctx.num_sets = parallel_sets;
    ctx.strip_elems = strip_elems;
    ctx.records = records;
    ctx.set_counts = (uint32_t *)avm_calloc(
        (size_t)parallel_sets * (size_t)num_keys, sizeof(uint32_t));
    ctx.set_offsets = (uint32_t *)avm_malloc(
        (size_t)parallel_sets * (size_t)num_keys * sizeof(uint32_t));
    ctx.strip_hashes = (uint32_t **)avm_calloc(
        (size_t)parallel_sets, sizeof(ctx.strip_hashes[0]));
    ctx.stageds = (uint64_t **)avm_calloc((size_t)parallel_sets,
                                          sizeof(ctx.stageds[0]));
    ctx.strip_begin =
        (int *)avm_malloc((size_t)parallel_sets * sizeof(int));
    ctx.strip_end = (int *)avm_malloc((size_t)parallel_sets * sizeof(int));
    int alloc_ok = ctx.set_counts != NULL && ctx.set_offsets != NULL &&
                   ctx.strip_hashes != NULL && ctx.stageds != NULL &&
                   ctx.strip_begin != NULL && ctx.strip_end != NULL;
    if (alloc_ok) {
      for (int b = 0; b < parallel_sets; ++b) {
        ctx.strip_begin[b] = (num_strips * b) / parallel_sets;
        ctx.strip_end[b] = (num_strips * (b + 1)) / parallel_sets;
        ctx.strip_hashes[b] = (uint32_t *)avm_malloc(
            strip_elems * 2 * sizeof(uint32_t));
        ctx.stageds[b] =
            (uint64_t *)avm_malloc(strip_elems * sizeof(uint64_t));
        if (ctx.strip_hashes[b] == NULL || ctx.stageds[b] == NULL) {
          alloc_ok = 0;
          break;
        }
      }
    }
    if (alloc_ok) {
      int ok = r5_hash_run_tasks(workers, parallel_sets,
                                 r5_hash_scatter_count, &ctx);
      if (ok) {
        for (int k = 0; k < num_keys; k++) {
          uint32_t total = 0;
          for (int b = 0; b < parallel_sets; b++) {
            total += ctx.set_counts[(size_t)b * num_keys + k];
          }
          if (total == 0) continue;
          assert(total == counts[k]);
          uint32_t base = impl->bucket_offset[add_base + k];
          for (int b = 0; b < parallel_sets; b++) {
            ctx.set_offsets[(size_t)b * num_keys + k] = base;
            base += ctx.set_counts[(size_t)b * num_keys + k];
          }
          impl->bucket_offset[add_base + k] = base;
        }
        ok = r5_hash_run_tasks(workers, parallel_sets,
                               r5_hash_scatter_emit, &ctx);
        assert(ok);
        for (int b = 0; b < parallel_sets; ++b) {
          avm_free(ctx.strip_hashes[b]);
          avm_free(ctx.stageds[b]);
        }
        avm_free(ctx.strip_hashes);
        avm_free(ctx.stageds);
        avm_free(ctx.strip_begin);
        avm_free(ctx.strip_end);
        avm_free(ctx.set_counts);
        avm_free(ctx.set_offsets);
        impl->x_major_buckets = 1;
        return;
      }
    }
    for (int b = 0; b < parallel_sets; ++b) {
      if (ctx.strip_hashes != NULL) avm_free(ctx.strip_hashes[b]);
      if (ctx.stageds != NULL) avm_free(ctx.stageds[b]);
    }
    avm_free(ctx.strip_hashes);
    avm_free(ctx.stageds);
    avm_free(ctx.strip_begin);
    avm_free(ctx.strip_end);
    avm_free(ctx.set_counts);
    avm_free(ctx.set_offsets);
  }
  uint32_t *strip_hash0 =
      (uint32_t *)avm_malloc(strip_elems * 2 * sizeof(uint32_t));
  uint32_t *strip_hash1 = strip_hash0 + strip_elems;
  const int group_bits = 4;
  const int num_groups = 1 << group_bits;
  const int pack_secondary = (y_end <= 2048);
  uint64_t *staged = (uint64_t *)avm_malloc(strip_elems * sizeof(uint64_t));

  for (int x0 = 0; x0 < x_end; x0 += strip_cols) {
    const int sw = x_end - x0 < strip_cols ? x_end - x0 : strip_cols;
    uint32_t group_count[1 << 4] = { 0 };
    for (int y_pos = 0; y_pos < y_end; y_pos++) {
      const int row = y_pos * pic_width + x0;
      for (int dx = 0; dx < sw; dx++) {
        const int src_pos = row + dx;
        const size_t dst = (size_t)dx * y_end + y_pos;
        uint32_t h0 = src_hash[0][src_pos];
        if (src_is_added != NULL) {
          h0 |= src_is_added[src_pos] ? 0u : reject_mask;
        }
        strip_hash0[dst] = h0;
        strip_hash1[dst] = src_hash[1][src_pos];
        if (!(h0 & reject_mask)) {
          group_count[(h0 & crc_mask) >> (kSrcBits - group_bits)]++;
        }
      }
    }
    uint32_t group_start[1 << 4];
    uint32_t group_cursor[1 << 4];
    uint32_t group_total = 0;
    int nonzero_groups = 0;
    int only_group = 0;
    for (int g = 0; g < num_groups; g++) {
      group_start[g] = group_total;
      group_cursor[g] = group_total;
      if (group_count[g] != 0) {
        nonzero_groups++;
        only_group = g;
      }
      group_total += group_count[g];
    }
    if (nonzero_groups == 1) {
      (void)only_group;
      for (int dx = 0; dx < sw; dx++) {
        const uint32_t *const hash0 = strip_hash0 + (size_t)dx * y_end;
        const uint32_t *const hash1 = strip_hash1 + (size_t)dx * y_end;
        for (int y_pos = 0; y_pos < y_end; y_pos++) {
          const uint32_t h0 = hash0[y_pos];
          if (!(h0 & reject_mask)) {
            const uint32_t key = h0 & crc_mask;
            const uint32_t hash_value1 = key + add_base;
            block_hash *const curr =
                &records[impl->bucket_offset[hash_value1]++];
            curr->x = (uint16_t)(x0 + dx);
            curr->y = (uint16_t)y_pos;
            curr->hash_value2 = hash1[y_pos];
          }
        }
      }
      continue;
    }
    for (int dx = 0; dx < sw; dx++) {
      const uint32_t *hash0 = strip_hash0 + (size_t)dx * y_end;
      for (int y_pos = 0; y_pos < y_end; y_pos++) {
        const uint32_t h0 = hash0[y_pos];
        if (!(h0 & reject_mask)) {
          const uint32_t key = h0 & crc_mask;
          const int g = (int)(key >> (kSrcBits - group_bits));
          uint64_t entry = (uint64_t)key | ((uint64_t)dx << 16) |
                           ((uint64_t)y_pos << 21);
          if (pack_secondary)
            entry |= (uint64_t)strip_hash1[(size_t)dx * y_end + y_pos] << 32;
          staged[group_cursor[g]++] = entry;
        }
      }
    }
    for (int g = 0; g < num_groups; g++) {
      for (uint32_t si = group_start[g]; si < group_cursor[g]; si++) {
        const uint64_t entry = staged[si];
        const uint32_t key = (uint32_t)(entry & 0xffffu);
        const int dx = (int)((entry >> 16) & 31u);
        const int y_pos = pack_secondary ? (int)((entry >> 21) & 0x7ffu)
                                         : (int)(entry >> 21);
        const uint32_t hash_value1 = key + add_base;
        block_hash *const curr =
            &records[impl->bucket_offset[hash_value1]++];
        curr->x = (uint16_t)(x0 + dx);
        curr->y = (uint16_t)y_pos;
        curr->hash_value2 =
            pack_secondary ? (uint32_t)(entry >> 32)
                           : strip_hash1[(size_t)dx * y_end + y_pos];
      }
    }
  }
  avm_free(staged);
  avm_free(strip_hash0);
  // Records were emitted strip by strip in increasing x, and within each
  // strip column by column with increasing y, so every primary bucket is
  // sorted by (x, y).
  impl->x_major_buckets = 1;
}

void av2_add_to_hash_map_by_row_with_precal_data_legacy(
    hash_table *p_hash_table, uint32_t *pic_hash[2],
                                                 int8_t *pic_is_same,
                                                 int pic_width, int pic_height,
                                                 int block_size) {
  add_to_hash_map_impl(p_hash_table, pic_hash, pic_is_same, pic_width,
                       pic_height, block_size, NULL, 0);
}

static void add_to_hash_map_with_workers(hash_table *p_hash_table,
                                         uint32_t *pic_hash[2],
                                         int8_t *pic_is_same, int pic_width,
                                         int pic_height, int block_size,
                                         AVxWorker *workers, int nthreads) {
  add_to_hash_map_impl(p_hash_table, pic_hash, pic_is_same, pic_width,
                       pic_height, block_size, workers, nthreads);
}

typedef struct {
  int size;
  int x_end;
  int y_end;
  int ring_rows;
  int size_index;
  uint32_t *h0;
  uint32_t *h1;
  int8_t *s0;
  int8_t *s1;
  uint32_t *rec0;
  uint32_t *rec1;
  uint32_t *key_counts;
  uint32_t *alt;
  uint32_t pilot[64];
  int pilot_n;
  int decided;
  int use_alt;
  int parity;
} HashStreamLevel;

static void hash_stream_finish_pilot(HashStreamLevel *lv) {
  const int n = lv->pilot_n;
  for (int i = 1; i < n; i++) {
    const uint32_t v = lv->pilot[i];
    int j = i - 1;
    while (j >= 0 && lv->pilot[j] > v) {
      lv->pilot[j + 1] = lv->pilot[j];
      j--;
    }
    lv->pilot[j + 1] = v;
  }
  int max_run = 1, run = 1;
  for (int i = 1; i < n; i++) {
    run = (lv->pilot[i] == lv->pilot[i - 1]) ? run + 1 : 1;
    if (run > max_run) max_run = run;
  }
  if (max_run >= 8 && max_run * 4 >= n) {
    lv->alt = (uint32_t *)avm_malloc((size_t)(1 << kSrcBits) *
                                     sizeof(lv->alt[0]));
    if (lv->alt != NULL) {
      memset(lv->alt, 0,
             (size_t)(1 << kSrcBits) * sizeof(lv->alt[0]));
      lv->use_alt = 1;
    }
  }
  lv->decided = 1;
}

static INLINE void hash_stream_count_key(HashStreamLevel *lv, uint32_t key) {
  if (!lv->decided) {
    lv->pilot[lv->pilot_n++] = key;
    lv->key_counts[key]++;
    if (lv->pilot_n == 64) hash_stream_finish_pilot(lv);
    return;
  }
  if (lv->use_alt && (lv->parity++ & 1)) {
    lv->alt[key]++;
  } else {
    lv->key_counts[key]++;
  }
}

static void generate_hash_pyramid_impl(IntraBCHashInfo *intrabc_hash_info,
                                       const YV12_BUFFER_CONFIG *picture,
                                       int min_alloc_size, int max_sb_size,
                                       AVxWorker *workers, int nthreads) {
  const int pic_width = picture->y_crop_width;
  const int pic_height = picture->y_crop_height;
  if (pic_width < 2 || pic_height < 2 || max_sb_size < 4) return;
  hash_table_impl *impl =
      hash_table_get_impl(&intrabc_hash_info->intrabc_hash_table);
  CRC_CALCULATOR *calc_1 = &intrabc_hash_info->crc_calculator1;
  CRC_CALCULATOR *calc_2 = &intrabc_hash_info->crc_calculator2;
  const int use_pos_tables =
      hash_table_ensure_crc_pos_tables(impl, calc_1, calc_2);
  const uint32_t crc_mask = (1u << kSrcBits) - 1;
  const uint32_t reject_mask = 0x80000000u;
  const size_t pixels = (size_t)pic_width * (size_t)pic_height;

  uint32_t *base_hash[2];
  int8_t *base_same[3];
  for (int i = 0; i < 2; i++)
    base_hash[i] = (uint32_t *)avm_malloc(pixels * sizeof(uint32_t));
  for (int i = 0; i < 3; i++)
    base_same[i] = (int8_t *)avm_malloc(pixels * sizeof(int8_t));
  generate_block_2x2_hash_value_impl(intrabc_hash_info, picture, base_hash,
                                     base_same, workers, nthreads);

  int num_levels = 0;
  for (int size = 4; size <= max_sb_size; size *= 2) num_levels++;
  HashStreamLevel *levels = (HashStreamLevel *)avm_malloc(
      (size_t)num_levels * sizeof(levels[0]));
  memset(levels, 0, (size_t)num_levels * sizeof(levels[0]));
  int size = 4;
  for (int li = 0; li < num_levels; li++, size *= 2) {
    HashStreamLevel *lv = &levels[li];
    lv->size = size;
    lv->x_end = pic_width - size + 1;
    lv->y_end = pic_height - size + 1;
    lv->size_index = hash_block_size_to_index(size);
    lv->ring_rows = (size < max_sb_size) ? size + 1 : 1;
    if (lv->x_end <= 0 || lv->y_end <= 0) {
      lv->x_end = 0;
      lv->y_end = 0;
      lv->ring_rows = 1;
      continue;
    }
    const size_t ring_elems =
        (size_t)lv->ring_rows * (size_t)lv->x_end;
    if (li != num_levels - 1) {
      lv->h0 = (uint32_t *)avm_malloc(ring_elems * sizeof(uint32_t));
      lv->h1 = (uint32_t *)avm_malloc(ring_elems * sizeof(uint32_t));
      lv->s0 = (int8_t *)avm_malloc(ring_elems * sizeof(int8_t));
      lv->s1 = (int8_t *)avm_malloc(ring_elems * sizeof(int8_t));
    } else {
      lv->h0 = NULL;
      lv->h1 = NULL;
      lv->s0 = NULL;
      lv->s1 = NULL;
    }
    if (size >= min_alloc_size) {
      const size_t rec_elems = (size_t)pic_width * (size_t)lv->y_end;
      lv->rec0 = (uint32_t *)avm_malloc(rec_elems * sizeof(uint32_t));
      lv->rec1 = (uint32_t *)avm_malloc(rec_elems * sizeof(uint32_t));
      lv->key_counts =
          impl->bucket_count + (lv->size_index << kSrcBits);
      memset(lv->key_counts, 0,
             (size_t)(1 << kSrcBits) * sizeof(lv->key_counts[0]));
    }
  }

  for (int r = 0; r < pic_height - 1; r++) {
    for (int li = 0; li < num_levels; li++) {
      HashStreamLevel *lv = &levels[li];
      const int S = lv->size;
      if (lv->x_end <= 0 || r < S - 2) break;
      const int y = r - (S - 2);
      if (y >= lv->y_end) continue;
      const int L = S >> 1;
      const int quad = S >> 2;
      const uint32_t *ch_h0_y, *ch_h0_yL, *ch_h1_y, *ch_h1_yL;
      const int8_t *ch_s0_y, *ch_s0_yL, *ch_s1_y, *ch_s1_q, *ch_s1_yL;
      if (li == 0) {
        const size_t stride = (size_t)pic_width;
        ch_h0_y = base_hash[0] + (size_t)y * stride;
        ch_h0_yL = base_hash[0] + (size_t)(y + L) * stride;
        ch_h1_y = base_hash[1] + (size_t)y * stride;
        ch_h1_yL = base_hash[1] + (size_t)(y + L) * stride;
        ch_s0_y = base_same[0] + (size_t)y * stride;
        ch_s0_yL = base_same[0] + (size_t)(y + L) * stride;
        ch_s1_y = base_same[1] + (size_t)y * stride;
        ch_s1_q = base_same[1] + (size_t)(y + quad) * stride;
        ch_s1_yL = base_same[1] + (size_t)(y + L) * stride;
      } else {
        HashStreamLevel *ch = &levels[li - 1];
        const size_t stride = (size_t)ch->x_end;
        const int cr = ch->ring_rows;
        const int sy = y % cr;
        const int syL = (y + L) % cr;
        const int sq = (y + quad) % cr;
        ch_h0_y = ch->h0 + (size_t)sy * stride;
        ch_h0_yL = ch->h0 + (size_t)syL * stride;
        ch_h1_y = ch->h1 + (size_t)sy * stride;
        ch_h1_yL = ch->h1 + (size_t)syL * stride;
        ch_s0_y = ch->s0 + (size_t)sy * stride;
        ch_s0_yL = ch->s0 + (size_t)syL * stride;
        ch_s1_y = ch->s1 + (size_t)sy * stride;
        ch_s1_q = ch->s1 + (size_t)sq * stride;
        ch_s1_yL = ch->s1 + (size_t)syL * stride;
      }
      const int terminal_direct = (li == num_levels - 1) && (lv->rec0 != NULL);
      if (li == num_levels - 1 && lv->rec0 == NULL) continue;
      const size_t out_stride = (size_t)lv->x_end;
      const int slot = y % lv->ring_rows;
      const size_t rec_row = (size_t)y * (size_t)pic_width;
      uint32_t *dst_h0;
      uint32_t *dst_h1;
      int8_t *dst_s0 = NULL;
      int8_t *dst_s1 = NULL;
      if (terminal_direct) {
        dst_h0 = lv->rec0 + rec_row;
        dst_h1 = lv->rec1 + rec_row;
      } else {
        dst_h0 = lv->h0 + (size_t)slot * out_stride;
        dst_h1 = lv->h1 + (size_t)slot * out_stride;
        dst_s0 = lv->s0 + (size_t)slot * out_stride;
        dst_s1 = lv->s1 + (size_t)slot * out_stride;
      }
      const int x_end = lv->x_end;
      int x0 = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
      if (use_pos_tables) {
        for (; x0 + 32 <= x_end; x0 += 32) {
          crc_fold_16x32_neon(impl->crc_nib[0], ch_h0_y + x0,
                              ch_h0_y + x0 + L, ch_h0_yL + x0,
                              ch_h0_yL + x0 + L, dst_h0 + x0);
          crc_fold_16x32_neon(impl->crc_nib[1], ch_h1_y + x0,
                              ch_h1_y + x0 + L, ch_h1_yL + x0,
                              ch_h1_yL + x0 + L, dst_h1 + x0);
        }
      }
#endif
      for (; x0 < x_end; x0++) {
        uint32_t msg[4];
        msg[0] = ch_h0_y[x0];
        msg[1] = ch_h0_y[x0 + L];
        msg[2] = ch_h0_yL[x0];
        msg[3] = ch_h0_yL[x0 + L];
        dst_h0[x0] =
            use_pos_tables
                ? crc_fold_16(impl->crc_pos[0], (const uint8_t *)msg)
                : av2_get_crc_value(calc_1, (uint8_t *)msg, sizeof(msg));
        msg[0] = ch_h1_y[x0];
        msg[1] = ch_h1_y[x0 + L];
        msg[2] = ch_h1_yL[x0];
        msg[3] = ch_h1_yL[x0 + L];
        dst_h1[x0] =
            use_pos_tables
                ? crc_fold_16(impl->crc_pos[1], (const uint8_t *)msg)
                : av2_get_crc_value(calc_2, (uint8_t *)msg, sizeof(msg));
      }
      if (lv->rec0 == NULL) {
        for (int x = 0; x < x_end; x++) {
          const int8_t s0 = ch_s0_y[x] & ch_s0_y[x + quad] &
                            ch_s0_y[x + L] & ch_s0_yL[x] &
                            ch_s0_yL[x + quad] & ch_s0_yL[x + L];
          const int8_t s1 = ch_s1_y[x] & ch_s1_y[x + L] &
                            ch_s1_q[x] & ch_s1_q[x + L] &
                            ch_s1_yL[x] & ch_s1_yL[x + L];
          dst_s0[x] = s0;
          dst_s1[x] = s1;
        }
      } else {
        const int size_minus_1 = S - 1;
        const int y_aligned = ((y & size_minus_1) == 0);
        if (terminal_direct) {
          for (int x = 0; x < x_end; x++) {
            const int8_t s0 = ch_s0_y[x] & ch_s0_y[x + quad] &
                              ch_s0_y[x + L] & ch_s0_yL[x] &
                              ch_s0_yL[x + quad] & ch_s0_yL[x + L];
            const int8_t s1 = ch_s1_y[x] & ch_s1_y[x + L] &
                              ch_s1_q[x] & ch_s1_q[x + L] &
                              ch_s1_yL[x] & ch_s1_yL[x + L];
            const int aligned = y_aligned && ((x & size_minus_1) == 0);
            const int eligible = ((((int)s0 | (int)s1) == 0) | aligned);
            const uint32_t h0 = dst_h0[x];
            if (!eligible)
              lv->rec0[rec_row + (size_t)x] = h0 | reject_mask;
            if (eligible) hash_stream_count_key(lv, h0 & crc_mask);
          }
        } else {
          for (int x = 0; x < x_end; x++) {
            const int8_t s0 = ch_s0_y[x] & ch_s0_y[x + quad] &
                              ch_s0_y[x + L] & ch_s0_yL[x] &
                              ch_s0_yL[x + quad] & ch_s0_yL[x + L];
            const int8_t s1 = ch_s1_y[x] & ch_s1_y[x + L] &
                              ch_s1_q[x] & ch_s1_q[x + L] &
                              ch_s1_yL[x] & ch_s1_yL[x + L];
            dst_s0[x] = s0;
            dst_s1[x] = s1;
            const int aligned = y_aligned && ((x & size_minus_1) == 0);
            const int eligible = ((((int)s0 | (int)s1) == 0) | aligned);
            const uint32_t h0 = dst_h0[x];
            lv->rec0[rec_row + (size_t)x] =
                h0 | (eligible ? 0u : reject_mask);
            lv->rec1[rec_row + (size_t)x] = dst_h1[x];
            if (eligible) hash_stream_count_key(lv, h0 & crc_mask);
          }
        }
      }
    }
  }

  for (int li = 0; li < num_levels; li++) {
    HashStreamLevel *lv = &levels[li];
    if (lv->rec0 != NULL) {
      uint32_t *rec_hash[2] = { lv->rec0, lv->rec1 };
      if (lv->use_alt && lv->alt != NULL) {
        impl->alt_counts = lv->alt;
        impl->alt_active = 1;
      } else {
        impl->alt_counts = NULL;
        impl->alt_active = 0;
      }
      add_to_hash_map_with_workers(
          &intrabc_hash_info->intrabc_hash_table, rec_hash, NULL, pic_width,
          pic_height, lv->size, workers, nthreads);
      impl->alt_active = 0;
      impl->alt_counts = NULL;
      avm_free(lv->alt);
      lv->alt = NULL;
      avm_free(lv->rec0);
      avm_free(lv->rec1);
    }
    avm_free(lv->h0);
    avm_free(lv->h1);
    avm_free(lv->s0);
    avm_free(lv->s1);
  }
  avm_free(levels);
  for (int i = 0; i < 2; i++) avm_free(base_hash[i]);
  for (int i = 0; i < 3; i++) avm_free(base_same[i]);
}

void av2_generate_hash_pyramid(IntraBCHashInfo *intrabc_hash_info,
                               const YV12_BUFFER_CONFIG *picture,
                               int min_alloc_size, int max_sb_size) {
  generate_hash_pyramid_impl(intrabc_hash_info, picture, min_alloc_size,
                             max_sb_size, NULL, 0);
}

void av2_generate_hash_pyramid_mt(IntraBCHashInfo *intrabc_hash_info,
                                  const YV12_BUFFER_CONFIG *picture,
                                  int min_alloc_size, int max_sb_size,
                                  AVxWorker *workers, int nthreads) {
  generate_hash_pyramid_impl(intrabc_hash_info, picture, min_alloc_size,
                             max_sb_size, workers, nthreads);
}

int av2_hash_is_horizontal_perfect(const YV12_BUFFER_CONFIG *picture,
                                   int block_size, int x_start, int y_start) {
  const int stride = picture->y_stride;
  const uint16_t *p = picture->y_buffer + y_start * stride + x_start;

  for (int i = 0; i < block_size; i++) {
    for (int j = 1; j < block_size; j++) {
      if (p[j] != p[0]) {
        return 0;
      }
    }
    p += stride;
  }

  return 1;
}

int av2_hash_is_vertical_perfect(const YV12_BUFFER_CONFIG *picture,
                                 int block_size, int x_start, int y_start) {
  const int stride = picture->y_stride;
  const uint16_t *p = picture->y_buffer + y_start * stride + x_start;

  for (int i = 0; i < block_size; i++) {
    for (int j = 1; j < block_size; j++) {
      if (p[j * stride + i] != p[i]) {
        return 0;
      }
    }
  }
  return 1;
}

void av2_get_block_hash_value_legacy(IntraBCHashInfo *intrabc_hash_info,
                                     const uint16_t *y_src, int stride,
                                     int block_size, uint32_t *hash_value1,
                                     uint32_t *hash_value2) {
  int add_value = hash_block_size_to_index(block_size);
  assert(add_value >= 0);
  add_value <<= kSrcBits;
  const int crc_mask = (1 << kSrcBits) - 1;

  CRC_CALCULATOR *calc_1 = &intrabc_hash_info->crc_calculator1;
  CRC_CALCULATOR *calc_2 = &intrabc_hash_info->crc_calculator2;
  uint32_t legacy_buf[4][AVM_BUFFER_SIZE_FOR_BLOCK_HASH];
  uint32_t *buf_1[2] = { legacy_buf[0], legacy_buf[1] };
  uint32_t *buf_2[2] = { legacy_buf[2], legacy_buf[3] };

  // 2x2 subblock hash values in current CU
  int sub_block_in_width = (block_size >> 1);
  uint16_t pixel_to_hash[4];
  for (int y_pos = 0; y_pos < block_size; y_pos += 2) {
    for (int x_pos = 0; x_pos < block_size; x_pos += 2) {
      int pos = (y_pos >> 1) * sub_block_in_width + (x_pos >> 1);
      get_pixels_in_1D_short_array_by_block_2x2(y_src + y_pos * stride + x_pos,
                                                stride, pixel_to_hash);
      assert(pos < AVM_BUFFER_SIZE_FOR_BLOCK_HASH);
      buf_1[0][pos] = av2_get_crc_value(calc_1, (uint8_t *)pixel_to_hash,
                                        sizeof(pixel_to_hash));
      buf_2[0][pos] = av2_get_crc_value(calc_2, (uint8_t *)pixel_to_hash,
                                        sizeof(pixel_to_hash));
    }
  }

  int src_sub_block_in_width = sub_block_in_width;
  sub_block_in_width >>= 1;

  int src_idx = 1;
  int dst_idx = 0;

  // 4x4 subblock hash values to current block hash values
  uint32_t to_hash[4];
  uint32_t final_hash1 = 0;
  uint32_t final_hash2 = 0;
  int have_final = 0;
  for (int sub_width = 4; sub_width <= block_size; sub_width *= 2) {
    src_idx = 1 - src_idx;
    dst_idx = 1 - dst_idx;

    if (sub_width == block_size) {
      // The last reduction produces a single node; feed its four children
      // straight to the calculators instead of bouncing through the buffer.
      assert(src_sub_block_in_width == 2);
      to_hash[0] = buf_1[src_idx][0];
      to_hash[1] = buf_1[src_idx][1];
      to_hash[2] = buf_1[src_idx][2];
      to_hash[3] = buf_1[src_idx][3];
      final_hash1 =
          av2_get_crc_value(calc_1, (uint8_t *)to_hash, sizeof(to_hash));
      to_hash[0] = buf_2[src_idx][0];
      to_hash[1] = buf_2[src_idx][1];
      to_hash[2] = buf_2[src_idx][2];
      to_hash[3] = buf_2[src_idx][3];
      final_hash2 =
          av2_get_crc_value(calc_2, (uint8_t *)to_hash, sizeof(to_hash));
      have_final = 1;
      break;
    }

    int dst_pos = 0;
    for (int y_pos = 0; y_pos < sub_block_in_width; y_pos++) {
      for (int x_pos = 0; x_pos < sub_block_in_width; x_pos++) {
        int srcPos = (y_pos << 1) * src_sub_block_in_width + (x_pos << 1);

        assert(srcPos + 1 < AVM_BUFFER_SIZE_FOR_BLOCK_HASH);
        assert(srcPos + src_sub_block_in_width + 1 <
               AVM_BUFFER_SIZE_FOR_BLOCK_HASH);
        assert(dst_pos < AVM_BUFFER_SIZE_FOR_BLOCK_HASH);
        to_hash[0] = buf_1[src_idx][srcPos];
        to_hash[1] = buf_1[src_idx][srcPos + 1];
        to_hash[2] = buf_1[src_idx][srcPos + src_sub_block_in_width];
        to_hash[3] = buf_1[src_idx][srcPos + src_sub_block_in_width + 1];

        buf_1[dst_idx][dst_pos] =
            av2_get_crc_value(calc_1, (uint8_t *)to_hash, sizeof(to_hash));

        to_hash[0] = buf_2[src_idx][srcPos];
        to_hash[1] = buf_2[src_idx][srcPos + 1];
        to_hash[2] = buf_2[src_idx][srcPos + src_sub_block_in_width];
        to_hash[3] = buf_2[src_idx][srcPos + src_sub_block_in_width + 1];
        buf_2[dst_idx][dst_pos] =
            av2_get_crc_value(calc_2, (uint8_t *)to_hash, sizeof(to_hash));
        dst_pos++;
      }
    }

    src_sub_block_in_width = sub_block_in_width;
    sub_block_in_width >>= 1;
  }

  if (!have_final) {
    final_hash1 = buf_1[dst_idx][0];
    final_hash2 = buf_2[dst_idx][0];
  }
  *hash_value1 = (final_hash1 & crc_mask) + add_value;
  *hash_value2 = final_hash2;
}

// Hashes width 2x2 blocks in a row, the first one at (x, y).
static void hash_2x2_row(const YV12_BUFFER_CONFIG *picture, int x, int y,
                         int width, uint32_t *dst) {
  const int stride = picture->y_stride;
  const uint16_t *const top = picture->y_buffer + (size_t)y * stride + x;
  const uint16_t *const bottom = top + stride;
  for (int i = 0; i < width; i++) {
    dst[i] =
        get_xor_hash_value_hbd(top[i], top[i + 1], bottom[i], bottom[i + 1]);
  }
}

// A 4x4 hash at row y reads the 2x2 rows y and y + 2, and an 8x8 hash the 4x4
// rows y and y + 4. The pass keeps only the rows it still needs.
#define kRingRows2x2 3
#define kRingRows4x4 5

bool av2_generate_block_8x8_hash_value(IntraBCHashInfo *intrabc_hash_info,
                                       const YV12_BUFFER_CONFIG *picture,
                                       const IntraBCHashRegion *region,
                                       uint32_t *hash_4x4, uint32_t *hash_8x8,
                                       int pic_block_hash_stride) {
  const int x_start = region->x_start;
  const int y_start = region->y_start;
  const int width = region->x_end - x_start;
  const int height = region->y_end - y_start;
  const int width_4x4 = width - 3;
  const int height_4x4 = height - 3;
  const int width_8x8 = width - 7;
  // Without the 4x4 table only 8x8 hashes are written.
  const int min_size = hash_4x4 != NULL ? 4 : 8;
  if (width < min_size || height < min_size) return true;

  // The 4x4 rows only need the ring when hash_4x4 does not hold them.
  const int ring_rows = kRingRows2x2 + (hash_4x4 != NULL ? 0 : kRingRows4x4);
  uint32_t *const ring =
      (uint32_t *)avm_malloc(sizeof(*ring) * (size_t)width * ring_rows);
  if (ring == NULL) return false;
  uint32_t *const rows_2x2 = ring;
  // The 4x4 rows go to hash_4x4 instead when the caller needs all of them.
  uint32_t *rows_4x4 = ring + (size_t)kRingRows2x2 * width;
  int rows_4x4_stride = width;
  int num_rows_4x4 = kRingRows4x4;
  if (hash_4x4 != NULL) {
    rows_4x4 = hash_4x4 + (size_t)y_start * pic_block_hash_stride + x_start;
    rows_4x4_stride = pic_block_hash_stride;
    num_rows_4x4 = height_4x4;
  }
  uint32_t *const out_8x8 =
      hash_8x8 + (size_t)y_start * pic_block_hash_stride + x_start;
  CRC32C *const calc = &intrabc_hash_info->crc_calculator;

  hash_2x2_row(picture, x_start, y_start, width - 1, rows_2x2);
  hash_2x2_row(picture, x_start, y_start + 1, width - 1, rows_2x2 + width);
  int r2_top = 0;
  int r2_bot = 2;
  int r4_cur = 0;
  int r4_top = 0;
  for (int y = 0; y < height_4x4; y++) {
    uint32_t *const next_2x2 = rows_2x2 + (size_t)r2_bot * width;
    hash_2x2_row(picture, x_start, y_start + y + 2, width - 1, next_2x2);
    uint32_t *const row_4x4 = rows_4x4 + (size_t)r4_cur * rows_4x4_stride;
    av2_combine_block_hashes(calc, rows_2x2 + (size_t)r2_top * width, next_2x2,
                             row_4x4, width_4x4, 2);
    if (y >= 4) {
      if (width_8x8 > 0) {
        const uint32_t *const top_4x4 =
            rows_4x4 + (size_t)r4_top * rows_4x4_stride;
        av2_combine_block_hashes(
            calc, top_4x4, row_4x4,
            out_8x8 + (size_t)(y - 4) * pic_block_hash_stride, width_8x8, 4);
      }
      if (++r4_top == num_rows_4x4) r4_top = 0;
    }
    if (++r2_top == kRingRows2x2) r2_top = 0;
    if (++r2_bot == kRingRows2x2) r2_bot = 0;
    if (++r4_cur == num_rows_4x4) r4_cur = 0;
  }
  avm_free(ring);
  return true;
}


void av2_generate_block_hash_value(IntraBCHashInfo *intrabc_hash_info,
                                   const IntraBCHashRegion *region,
                                   int block_size,
                                   const uint32_t *src_pic_block_hash,
                                   uint32_t *dst_pic_block_hash,
                                   int pic_block_hash_stride) {
  const int x_end = region->x_end - block_size + 1;
  const int y_end = region->y_end - block_size + 1;
  if (x_end <= region->x_start || y_end <= region->y_start) return;
  const int sub_size = block_size >> 1;
  const int row_width = x_end - region->x_start;
  const size_t sub_row_offset = (size_t)sub_size * pic_block_hash_stride;

  // Build up a bigger block from 4 smaller, non-overlapping source block
  // hashes, and compute its hash.
  for (int y_pos = region->y_start; y_pos < y_end; y_pos++) {
    const size_t pos = (size_t)y_pos * pic_block_hash_stride + region->x_start;
    av2_combine_block_hashes(&intrabc_hash_info->crc_calculator,
                             src_pic_block_hash + pos,
                             src_pic_block_hash + pos + sub_row_offset,
                             dst_pic_block_hash + pos, row_width, sub_size);
  }
}


// Adds the blocks of one block size that lie inside region to the table. The
// counts of that block size must be zero on entry, as av2_hash_tables_create()
// leaves them. On return they hold the number of entries in each bucket.
bool av2_add_to_hash_map_by_row_with_precal_data(
    hash_table *p_hash_table, const uint32_t *pic_hash, int pic_hash_stride,
    const IntraBCHashRegion *region, int block_size) {
  const int x_start = region->x_start;
  const int y_start = region->y_start;
  const int x_end = region->x_end - block_size + 1;
  const int y_end = region->y_end - block_size + 1;

  const int size_index = hash_block_size_to_index(block_size);
  assert(size_index >= 0);
  const uint32_t crc_mask = kBucketsPerBlockSize - 1u;
  int step = block_size;
  int x_offset = 0;
  int y_offset = 0;

  // No block of this size fits in the region.
  if (x_end <= x_start || y_end <= y_start) return true;
  if (!hash_table_reserve_buckets(p_hash_table, size_index)) return false;
  uint16_t *const bucket_count = p_hash_table->bucket_count[size_index];
  uint32_t *const bucket_start = p_hash_table->bucket_start[size_index];

  // Count the blocks per bucket in raster order, collapsing flat runs into a
  // single update and capping each bucket at kMaxCandidatesPerHashBucket (256).
  for (int y_pos = y_start; y_pos < y_end; y_pos++) {
    const uint32_t *const row_hash = pic_hash + (size_t)y_pos * pic_hash_stride;
    uint32_t bucket = row_hash[x_start] & crc_mask;
    uint32_t run = 0;
    for (int x_pos = x_start; x_pos < x_end; x_pos++) {
      const uint32_t curr_bucket = row_hash[x_pos] & crc_mask;
      if (curr_bucket != bucket) {
        add_to_bucket_count(&bucket_count[bucket], run);
        bucket = curr_bucket;
        run = 0;
      }
      run++;
    }
    add_to_bucket_count(&bucket_count[bucket], run);
  }

  // Prefix sum bucket counts to lay out contiguous flat storage.
  uint32_t num_block_hashes = 0;
  for (uint32_t i = 0; i <= crc_mask; i++) {
    bucket_start[i] = num_block_hashes;
    num_block_hashes += bucket_count[i];
    bucket_count[i] = 0;
  }
  if (!hash_table_reserve_block_hashes(p_hash_table, size_index,
                                       num_block_hashes)) {
    return false;
  }
  block_hash *const block_hashes = p_hash_table->block_hashes[size_index];

  // Explore the region hierarchically from coarse steps (block_size) down to
  // step 2 so capped buckets keep spatially dispersed candidates with minimal
  // overlap. Every candidate coordinate in [x_start, x_end) x [y_start, y_end)
  // is visited exactly once.
  while (step > 1) {
    for (int x_pos = x_start + x_offset; x_pos < x_end; x_pos += step) {
      for (int y_pos = y_start + y_offset; y_pos < y_end; y_pos += step) {
        const uint32_t h = pic_hash[(size_t)y_pos * pic_hash_stride + x_pos];
        const uint32_t bucket = h & crc_mask;
        const uint32_t count = bucket_count[bucket];
        assert(count <= kMaxCandidatesPerHashBucket);
        if (count == kMaxCandidatesPerHashBucket) continue;

        block_hash *const curr_block_hash =
            &block_hashes[bucket_start[bucket] + count];
        assert(x_pos >= 0 && x_pos <= UINT16_MAX && y_pos >= 0 &&
               y_pos <= UINT16_MAX);
        curr_block_hash->x = (uint16_t)x_pos;
        curr_block_hash->y = (uint16_t)y_pos;
        curr_block_hash->hash_value2 = h;
        bucket_count[bucket] = (uint16_t)(count + 1u);
      }
    }

    if (x_offset == 0 && y_offset == 0) {
      x_offset = step / 2;
    } else if (x_offset == step / 2 && y_offset == 0) {
      x_offset = 0;
      y_offset = step / 2;
    } else if (x_offset == 0 && y_offset == step / 2) {
      x_offset = step / 2;
    } else {
      assert(x_offset == step / 2 && y_offset == step / 2);
      step /= 2;
      x_offset = step / 2;
      y_offset = 0;
    }
  }

  return true;
}


void av2_get_block_hash_value(IntraBCHashInfo *intrabc_hash_info,
                              const uint16_t *y_src, int stride, int block_size,
                              uint32_t *hash_value1, uint32_t *hash_value2) {
  const int size_index = hash_block_size_to_index(block_size);
  assert(size_index >= 0);
  const uint32_t add_value = (uint32_t)size_index << kSrcBits;
  const uint32_t crc_mask = kBucketsPerBlockSize - 1u;

  CRC32C *const calc = &intrabc_hash_info->crc_calculator;
  uint32_t **const buf = intrabc_hash_info->hash_value_buffer;

  // 2x2 sub-block hash values in current block.
  int sub_block_in_width = block_size >> 1;
  for (int y_pos = 0; y_pos < block_size; y_pos += 2) {
    const uint16_t *const top = y_src + (size_t)y_pos * stride;
    const uint16_t *const bottom = top + stride;
    const int row_base = (y_pos >> 1) * sub_block_in_width;
    for (int x_pos = 0; x_pos < block_size; x_pos += 2) {
      const int pos = row_base + (x_pos >> 1);
      assert(pos < AVM_BUFFER_SIZE_FOR_BLOCK_HASH);
      buf[0][pos] = get_xor_hash_value_hbd(top[x_pos], top[x_pos + 1],
                                           bottom[x_pos], bottom[x_pos + 1]);
    }
  }

  int src_sub_block_in_width = sub_block_in_width;
  sub_block_in_width >>= 1;

  int src_idx = 0;
  int dst_idx = 0;

  // Combine 2x2 hashes upward through 4x4, 8x8, ..., block_size.
  for (int sub_width = 4; sub_width <= block_size;
       sub_width *= 2, src_idx = !src_idx) {
    dst_idx = !src_idx;
    int dst_pos = 0;
    for (int y_pos = 0; y_pos < sub_block_in_width; y_pos++) {
      for (int x_pos = 0; x_pos < sub_block_in_width; x_pos++) {
        const int src_pos =
            (y_pos << 1) * src_sub_block_in_width + (x_pos << 1);
        assert(src_pos + 1 < AVM_BUFFER_SIZE_FOR_BLOCK_HASH);
        assert(src_pos + src_sub_block_in_width + 1 <
               AVM_BUFFER_SIZE_FOR_BLOCK_HASH);
        assert(dst_pos < AVM_BUFFER_SIZE_FOR_BLOCK_HASH);
        av2_combine_block_hashes(
            calc, &buf[src_idx][src_pos],
            &buf[src_idx][src_pos + src_sub_block_in_width],
            &buf[dst_idx][dst_pos], 1, 1);
        dst_pos++;
      }
    }
    src_sub_block_in_width = sub_block_in_width;
    sub_block_in_width >>= 1;
  }

  *hash_value1 = (buf[dst_idx][0] & crc_mask) + add_value;
  *hash_value2 = buf[dst_idx][0];
}
