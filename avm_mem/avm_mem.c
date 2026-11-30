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

#include "avm_mem.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "include/avm_mem_intrnl.h"
#include "avm/avm_integer.h"

#if defined(AVM_MAX_ALLOCABLE_MEMORY)
// Returns 0 in case of overflow of nmemb * size.
static int check_size_argument_overflow(uint64_t nmemb, uint64_t size) {
  const uint64_t total_size = nmemb * size;
  if (nmemb == 0) return 1;
  if (size > AVM_MAX_ALLOCABLE_MEMORY / nmemb) return 0;
  if (total_size != (size_t)total_size) return 0;
  return 1;
}
#endif

static size_t GetAlignedMallocSize(size_t size, size_t align) {
  return size + align - 1 + ADDRESS_STORAGE_SIZE;
}

static size_t *GetMallocAddressLocation(void *const mem) {
  return ((size_t *)mem) - 1;
}

static void SetActualMallocAddress(void *const mem,
                                   const void *const malloc_addr) {
  size_t *const malloc_addr_location = GetMallocAddressLocation(mem);
  *malloc_addr_location = (size_t)malloc_addr;
}

static void *GetActualMallocAddress(void *const mem) {
  const size_t *const malloc_addr_location = GetMallocAddressLocation(mem);
  return (void *)(*malloc_addr_location);
}

/* AV2_ALLOC_PROF=1: how much of an encode is the allocator. A goose-style
 * memory model (bump allocation on scope exit, no free) only pays if allocation
 * is a measurable share of the run, so this counts calls, bytes and time. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static struct {
  unsigned long n_alloc, n_free;
  unsigned long long bytes;
  double us;
} g_aprof;
static double aprof_now(void) {
  struct timespec ts;
  timespec_get(&ts, TIME_UTC);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}
static unsigned long g_hist[8];
static void aprof_report(void) {
  if (!g_aprof.n_alloc && !g_aprof.n_free) return;
  fprintf(stderr, "alloc_prof sizes: <=64B %lu, <=256B %lu, <=1K %lu, <=4K %lu, <=64K %lu, <=1M %lu, >1M %lu\n",
          g_hist[0], g_hist[1], g_hist[2], g_hist[3], g_hist[4], g_hist[5], g_hist[6]);
  fprintf(stderr, "alloc_prof: %lu allocs, %lu frees, %.1f MB, %.1f ms in malloc/free\n",
          g_aprof.n_alloc, g_aprof.n_free,
          (double)g_aprof.bytes / (1024.0 * 1024.0), g_aprof.us / 1000.0);
}
static int aprof_on(void) {
  static int on = -1;
  if (on < 0) {
    on = getenv("AV2_ALLOC_PROF") != NULL;
    if (on) atexit(aprof_report);
  }
  return on;
}

void *avm_memalign(size_t align, size_t size) {
  void *x = NULL;
  const size_t aligned_size = GetAlignedMallocSize(size, align);
#if defined(AVM_MAX_ALLOCABLE_MEMORY)
  if (!check_size_argument_overflow(1, aligned_size)) return NULL;
#endif
  const int aprof = aprof_on();
  const double t0 = aprof ? aprof_now() : 0.0;
  void *const addr = malloc(aligned_size);
  if (aprof) {
    g_aprof.us += aprof_now() - t0;
    if (addr) {
      g_aprof.n_alloc++;
      {
        int b = size <= 64 ? 0 : size <= 256 ? 1 : size <= 1024 ? 2 : size <= 4096 ? 3
                : size <= 65536 ? 4 : size <= 1048576 ? 5 : 6;
        g_hist[b]++;
      }
      g_aprof.bytes += (unsigned long long)size;
    }
  }
  if (addr) {
    x = avm_align_addr((unsigned char *)addr + ADDRESS_STORAGE_SIZE, align);
    SetActualMallocAddress(x, addr);
  }
  return x;
}

void *avm_malloc(size_t size) { return avm_memalign(DEFAULT_ALIGNMENT, size); }

void *avm_calloc(size_t num, size_t size) {
  const size_t total_size = num * size;
  void *const x = avm_malloc(total_size);
  if (x) memset(x, 0, total_size);
  return x;
}

void avm_free(void *memblk) {
  if (memblk) {
    void *addr = GetActualMallocAddress(memblk);
    if (aprof_on()) {
      const double t0 = aprof_now();
      free(addr);
      g_aprof.us += aprof_now() - t0;
      g_aprof.n_free++;
    } else {
      free(addr);
    }
  }
}

void *avm_memset16(void *dest, int val, size_t length) {
  size_t i;
  uint16_t *dest16 = (uint16_t *)dest;
  for (i = 0; i < length; i++) *dest16++ = val;
  return dest;
}

void *avm_memset_int16(void *dest, int16_t val, size_t length) {
  size_t i;
  int16_t *dest16 = (int16_t *)dest;
  for (i = 0; i < length; i++) *dest16++ = val;
  return dest;
}
