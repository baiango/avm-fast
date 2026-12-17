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

#include "avm_dsp/bitwriter_buffer.h"

#include <assert.h>
#include <limits.h>
#include <stdlib.h>

#include "config/avm_config.h"

#include "avm_dsp/recenter.h"
#include "avm_ports/bitops.h"

int avm_wb_is_byte_aligned(const struct avm_write_bit_buffer *wb) {
  return (wb->bit_offset % CHAR_BIT == 0);
}

uint32_t avm_wb_bytes_written(const struct avm_write_bit_buffer *wb) {
  return wb->bit_offset / CHAR_BIT + (wb->bit_offset % CHAR_BIT > 0);
}

void avm_wb_write_bit(struct avm_write_bit_buffer *wb, int bit) {
  const int off = (int)wb->bit_offset;
  const int p = off / CHAR_BIT;
  const int q = CHAR_BIT - 1 - off % CHAR_BIT;
  if (q == CHAR_BIT - 1) {
    // Zero next char and write bit
    wb->bit_buffer[p] = bit << q;
  } else {
    wb->bit_buffer[p] &= ~(1 << q);
    wb->bit_buffer[p] |= bit << q;
  }
  wb->bit_offset = off + 1;
}

void avm_wb_overwrite_bit(struct avm_write_bit_buffer *wb, int bit) {
  // Do not zero bytes but overwrite exisiting values
  const int off = (int)wb->bit_offset;
  const int p = off / CHAR_BIT;
  const int q = CHAR_BIT - 1 - off % CHAR_BIT;
  wb->bit_buffer[p] &= ~(1 << q);
  wb->bit_buffer[p] |= bit << q;
  wb->bit_offset = off + 1;
}

static AVM_INLINE void wb_write_literal_bits(struct avm_write_bit_buffer *wb,
                                              uint32_t data, int bits) {
  assert(bits >= 0 && bits <= 32);
  if (bits == 0) return;
  uint8_t *const bit_buffer = wb->bit_buffer;
  uint32_t off = wb->bit_offset;
  const int bit_in_byte = (int)(off & 7);
  const uint32_t v =
      bits == 32 ? data : (data & (((uint32_t)1 << bits) - 1));
  int remaining = bits;
  uint32_t value = v;
  if (bit_in_byte != 0) {
    const int room = 8 - bit_in_byte;
    const int take = remaining < room ? remaining : room;
    const int shift = room - take;
    const uint8_t mask = (uint8_t)(((1u << take) - 1) << shift);
    const uint32_t top = value >> (remaining - take);
    bit_buffer[off >> 3] = (uint8_t)((bit_buffer[off >> 3] & ~mask) |
                                     ((uint8_t)(top << shift) & mask));
    off += take;
    remaining -= take;
    value &= ((uint32_t)1 << remaining) - 1;
  }
  int byte_pos = (int)(off >> 3);
  while (remaining >= 8) {
    remaining -= 8;
    bit_buffer[byte_pos++] = (uint8_t)(value >> remaining);
    value &= ((uint32_t)1 << remaining) - 1;
    off += 8;
  }
  if (remaining > 0) {
    bit_buffer[byte_pos] = (uint8_t)(value << (8 - remaining));
    off += remaining;
  }
  wb->bit_offset = off;
}

void avm_wb_write_literal(struct avm_write_bit_buffer *wb, int data, int bits) {
  assert(bits <= 31);
  wb_write_literal_bits(wb, (uint32_t)data, bits);
}

void avm_wb_write_unsigned_literal(struct avm_write_bit_buffer *wb,
                                   uint32_t data, int bits) {
  assert(bits <= 32);
  wb_write_literal_bits(wb, data, bits);
}

void avm_wb_overwrite_literal(struct avm_write_bit_buffer *wb, int data,
                              int bits) {
  int bit;
  for (bit = bits - 1; bit >= 0; bit--)
    avm_wb_overwrite_bit(wb, (data >> bit) & 1);
}

void avm_wb_write_inv_signed_literal(struct avm_write_bit_buffer *wb, int data,
                                     int bits) {
  avm_wb_write_literal(wb, data, bits + 1);
}

void avm_wb_write_uvlc(struct avm_write_bit_buffer *wb, uint32_t v) {
  assert(v != UINT32_MAX);
  ++v;
  const int leading_zeroes = get_msb(v);
  avm_wb_write_literal(wb, 0, leading_zeroes);
  avm_wb_write_unsigned_literal(wb, v, leading_zeroes + 1);
}

void avm_wb_write_svlc(struct avm_write_bit_buffer *wb, int32_t v) {
  assert(v != INT32_MIN);
  if (v <= 0) {
    const uint32_t abs_val = (uint32_t)(-v);
    avm_wb_write_uvlc(wb, 2 * abs_val);
  } else {
    const uint32_t abs_val = (uint32_t)v;
    avm_wb_write_uvlc(wb, 2 * abs_val - 1);
  }
}

void avm_wb_write_primitive_quniform(struct avm_write_bit_buffer *wb,
                                     uint16_t n, uint16_t v) {
  if (n <= 1) return;
  assert(v < n);
  // Split the valid range into two.
  // The encoded value is in the range [0, n), but in order to map a range
  // which may not be a power of 2 onto a binary code, we split into the
  // sub-ranges [0, m) and [m, n), where m is an intermediate point.
  // Values in the range [0, m) then use one fewer bit than values in
  // the range [m, n).
  const int l = get_msb(n) + 1;
  const int m = (1 << l) - n;
  if (v < m) {
    avm_wb_write_literal(wb, v, l - 1);
  } else {
    avm_wb_write_literal(wb, m + ((v - m) >> 1), l - 1);
    avm_wb_write_bit(wb, (v - m) & 1);
  }
}

void avm_wb_write_primitive_ref_quniform(struct avm_write_bit_buffer *wb,
                                         uint16_t n, uint16_t r, uint16_t v) {
  // Signal a single bit to indicate if the value is unequal to the reference r
  // If unequal signal a (n - 1)-ary quasi-uniform code where v values
  // higher than r are reduced by 1.
  const int unequal = (v != r);
  avm_wb_write_bit(wb, unequal);
  if (unequal) {
    v -= (v > r);
    avm_wb_write_primitive_quniform(wb, n - 1, v);
  }
}

static int wb_count_primitive_quniform(uint16_t n, uint16_t v) {
  int bits = 0;
  if (n <= 1) return 0;
  assert(v < n);
  const int l = get_msb(n) + 1;
  const int m = (1 << l) - n;
  if (v < m) {
    bits += l - 1;
  } else {
    bits += l;
  }
  return bits;
}

static void wb_write_primitive_subexpfin(struct avm_write_bit_buffer *wb,
                                         uint16_t n, uint16_t k, uint16_t v) {
  int i = 0;
  int mk = 0;
  while (1) {
    int b = (i ? k + i - 1 : k);
    int a = (1 << b);
    if (n <= mk + 3 * a) {
      avm_wb_write_primitive_quniform(wb, n - mk, v - mk);
      break;
    } else {
      int t = (v >= mk + a);
      avm_wb_write_bit(wb, t);
      if (t) {
        i = i + 1;
        mk += a;
      } else {
        avm_wb_write_literal(wb, v - mk, b);
        break;
      }
    }
  }
}

static int wb_count_primitive_subexpfin(uint16_t n, uint16_t k, uint16_t v) {
  int bits = 0;
  int i = 0;
  int mk = 0;
  while (1) {
    int b = (i ? k + i - 1 : k);
    int a = (1 << b);
    if (n <= mk + 3 * a) {
      bits += wb_count_primitive_quniform(n - mk, v - mk);
      break;
    } else {
      int t = (v >= mk + a);
      bits++;
      if (t) {
        i = i + 1;
        mk += a;
      } else {
        bits += b;
        break;
      }
    }
  }
  return bits;
}

void avm_wb_write_primitive_refsubexpfin(struct avm_write_bit_buffer *wb,
                                         uint16_t n, uint16_t k, uint16_t ref,
                                         uint16_t v) {
  assert(ref < n);
  assert(v < n);
  wb_write_primitive_subexpfin(wb, n, k, recenter_finite_nonneg(n, ref, v));
}

void avm_wb_write_signed_primitive_refsubexpfin(struct avm_write_bit_buffer *wb,
                                                uint16_t n, uint16_t k,
                                                int16_t ref, int16_t v) {
  assert(n > 0);
  const uint16_t offset = n - 1;
  const uint16_t scaled_n = (n << 1) - 1;
  avm_wb_write_primitive_refsubexpfin(wb, scaled_n, k, ref + offset,
                                      v + offset);
}

int avm_wb_count_primitive_refsubexpfin(uint16_t n, uint16_t k, int16_t ref,
                                        int16_t v) {
  assert(ref < n);
  assert(v < n);
  return wb_count_primitive_subexpfin(n, k, recenter_finite_nonneg(n, ref, v));
}

// implementation of leb128() signaling in the specification using
// avm_write_bit_buffer
void avm_wb_write_uleb(struct avm_write_bit_buffer *wb, uint32_t value) {
  assert(avm_wb_is_byte_aligned(wb));
  uint32_t enc_val = value;
  const size_t leb_size = avm_uleb_size_in_bytes(enc_val);
  for (size_t i = 0; i < leb_size; ++i) {
    uint8_t encoded_byte = enc_val & 0x7f;
    enc_val >>= 7;
    if (enc_val != 0) encoded_byte |= 0x80;  // Signal that more bytes follow.
    avm_wb_write_literal(wb, encoded_byte, 8);
  }
}

// Implementation of Rice Golomb coding.
// Step 1: For the integer data to be encoded, compute the quotient and
// remainder from the division of data/k. Represent the quotient using unary
// coding and the remainder using fixed length coding.
void avm_wb_write_rice_golomb(struct avm_write_bit_buffer *wb, uint32_t data,
                              int k) {
  assert(k <= 26);
  uint32_t quotient = data >> k;
  assert(quotient < 32);
  uint32_t mask = (1 << k) - 1;
  uint32_t remainder = data & mask;

  for (uint32_t i = 0; i < quotient; i++) {
    avm_wb_write_bit(wb, 1);
  }
  avm_wb_write_bit(wb, 0);
  avm_wb_write_unsigned_literal(wb, remainder, k);
}
