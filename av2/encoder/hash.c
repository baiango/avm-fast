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
#include <stddef.h>
#include <string.h>

#include "av2/encoder/hash.h"
#include "av2/encoder/hash_motion.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

#include "config/av2_rtcd.h"

static void crc_calculator_process_data(CRC_CALCULATOR *p_crc_calculator,
                                        uint8_t *pData, uint32_t dataLength) {
  // The remainder is kept in a local: a store to the calculator could alias
  // the data bytes, which would force a reload for every byte.
  const uint32_t *const table = p_crc_calculator->table;
  const uint32_t shift = p_crc_calculator->bits - 8;
  uint32_t remainder = p_crc_calculator->remainder;
  for (uint32_t i = 0; i < dataLength; i++) {
    const uint8_t index = (uint8_t)((remainder >> shift) ^ pData[i]);
    remainder <<= 8;
    remainder ^= table[index];
  }
  p_crc_calculator->remainder = remainder;
}

static void crc_calculator_reset(CRC_CALCULATOR *p_crc_calculator) {
  p_crc_calculator->remainder = 0;
}

static uint32_t crc_calculator_get_crc(CRC_CALCULATOR *p_crc_calculator) {
  return p_crc_calculator->remainder & p_crc_calculator->final_result_mask;
}

static void crc_calculator_init_table(CRC_CALCULATOR *p_crc_calculator) {
  const uint32_t high_bit = 1 << (p_crc_calculator->bits - 1);
  const uint32_t byte_high_bit = 1 << (8 - 1);

  for (uint32_t value = 0; value < 256; value++) {
    uint32_t remainder = 0;
    for (uint8_t mask = byte_high_bit; mask != 0; mask >>= 1) {
      if (value & mask) {
        remainder ^= high_bit;
      }

      if (remainder & high_bit) {
        remainder <<= 1;
        remainder ^= p_crc_calculator->trunc_poly;
      } else {
        remainder <<= 1;
      }
    }
    p_crc_calculator->table[value] = remainder;
  }
}

void av2_crc_calculator_init(CRC_CALCULATOR *p_crc_calculator, uint32_t bits,
                             uint32_t truncPoly) {
  p_crc_calculator->remainder = 0;
  p_crc_calculator->bits = bits;
  p_crc_calculator->trunc_poly = truncPoly;
  p_crc_calculator->final_result_mask = (1 << bits) - 1;
  crc_calculator_init_table(p_crc_calculator);
}

uint32_t av2_get_crc_value(CRC_CALCULATOR *p_crc_calculator, uint8_t *p,
                           int length) {
  crc_calculator_reset(p_crc_calculator);
  crc_calculator_process_data(p_crc_calculator, p, length);
  return crc_calculator_get_crc(p_crc_calculator);
}

/* CRC-32C (iSCSI) polynomial in reversed bit order. */
#define POLY 0x82f63b78u

/* Construct table for software CRC-32C calculation. */
void av2_crc32c_calculator_init(CRC32C *p_crc32c) {
  uint32_t crc;

  for (int n = 0; n < 256; n++) {
    crc = (uint32_t)n;
    crc = crc & 1 ? (crc >> 1) ^ POLY : crc >> 1;
    crc = crc & 1 ? (crc >> 1) ^ POLY : crc >> 1;
    crc = crc & 1 ? (crc >> 1) ^ POLY : crc >> 1;
    crc = crc & 1 ? (crc >> 1) ^ POLY : crc >> 1;
    crc = crc & 1 ? (crc >> 1) ^ POLY : crc >> 1;
    crc = crc & 1 ? (crc >> 1) ^ POLY : crc >> 1;
    crc = crc & 1 ? (crc >> 1) ^ POLY : crc >> 1;
    crc = crc & 1 ? (crc >> 1) ^ POLY : crc >> 1;
    p_crc32c->table[0][n] = crc;
  }
  for (int n = 0; n < 256; n++) {
    crc = p_crc32c->table[0][n];
    for (int k = 1; k < 8; k++) {
      crc = p_crc32c->table[0][crc & 0xff] ^ (crc >> 8);
      p_crc32c->table[k][n] = crc;
    }
  }
}

/* CRC-32C (iSCSI) of a buffer, initial value and final xor 0xffffffff.
 *
 * The table-driven software version below is the fall-back.  This is about 15
 * times slower than using the hardware instructions.  This assumes
 * little-endian integers, as is the case on Intel processors that the
 * assembler code here is for.
 *
 * ARMv8.1-A has the same CRC-32C in hardware (CRC32CX/CRC32CD), as x86 has it
 * in SSE4.2 (the sse4_2 rtcd variant), so where the instruction exists it is
 * used and the value is unchanged. */
uint32_t av2_get_crc32c_value_c(void *c, uint8_t *buf, size_t len) {
  const uint8_t *next = (const uint8_t *)(buf);
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
  (void)c;
  uint32_t crc = 0xffffffffu;
  while (len && ((uintptr_t)next & 7) != 0) {
    crc = __crc32cb(crc, *next++);
    len--;
  }
  while (len >= 8) {
    uint64_t v;
    memcpy(&v, next, sizeof(v));
    crc = __crc32cd(crc, v);
    next += 8;
    len -= 8;
  }
  while (len) {
    crc = __crc32cb(crc, *next++);
    len--;
  }
  return crc ^ 0xffffffffu;
#else
  uint64_t crc;
  CRC32C *p = (CRC32C *)c;
  crc = 0xffffffffu;
  while (len && ((uintptr_t)next & 7) != 0) {
    crc = p->table[0][(crc ^ *next++) & 0xff] ^ (crc >> 8);
    len--;
  }
  while (len >= 8) {
    crc ^= *(const uint64_t *)next;
    crc = p->table[7][crc & 0xff] ^ p->table[6][(crc >> 8) & 0xff] ^
          p->table[5][(crc >> 16) & 0xff] ^ p->table[4][(crc >> 24) & 0xff] ^
          p->table[3][(crc >> 32) & 0xff] ^ p->table[2][(crc >> 40) & 0xff] ^
          p->table[1][(crc >> 48) & 0xff] ^ p->table[0][crc >> 56];
    next += 8;
    len -= 8;
  }
  while (len) {
    crc = p->table[0][(crc ^ *next++) & 0xff] ^ (crc >> 8);
    len--;
  }
  return (uint32_t)crc ^ 0xffffffffu;
#endif
}

// For each of the width positions in a row, hashes the 4 sub-block hashes at
// that position and sub_size to the right of it, in top and then in bottom.
// The two rows are separate pointers so they can come from a ring buffer.
// Each value goes into the CRC low byte first, as the CRC32C instructions take
// it, so the hash does not depend on the byte order of the CPU.
void av2_combine_block_hashes_c(void *crc_calculator, const uint32_t *top,
                                const uint32_t *bottom, uint32_t *dst,
                                int width, int sub_size) {
  assert(width >= 0);
  if (width <= 0) return;
  assert(sub_size > 0);
  assert(crc_calculator != NULL && top != NULL && bottom != NULL &&
         dst != NULL);
  assert(dst != top && dst != bottom);
  assert(dst != top + sub_size && dst != bottom + sub_size);

  const CRC32C *const p = (const CRC32C *)crc_calculator;
  const uint32_t *const top_right = top + sub_size;
  const uint32_t *const bottom_right = bottom + sub_size;
  for (int x = 0; x < width; x++) {
    const uint32_t v[4] = { top[x], top_right[x], bottom[x], bottom_right[x] };
    uint32_t crc = 0xffffffffu;
    for (int i = 0; i < 4; i++) {
      crc ^= v[i];
      crc = p->table[3][crc & 0xff] ^ p->table[2][(crc >> 8) & 0xff] ^
            p->table[1][(crc >> 16) & 0xff] ^ p->table[0][crc >> 24];
    }
    dst[x] = crc ^ 0xffffffffu;
  }
}
