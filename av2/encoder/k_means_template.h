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
#include <stdint.h>
#include <string.h>

#include "av2/encoder/palette.h"
#include "av2/encoder/random.h"

#ifndef AV2_K_MEANS_DIM
#error "This template requires AV2_K_MEANS_DIM to be defined"
#endif

#define RENAME_(x, y) AV2_K_MEANS_RENAME(x, y)
#define RENAME(x) RENAME_(x, AV2_K_MEANS_DIM)
#define RENAME_C_(x, y) AV2_K_MEANS_RENAME_C(x, y)
#define RENAME_C(x) RENAME_C_(x, AV2_K_MEANS_DIM)

static int RENAME(calc_dist)(const int *p1, const int *p2) {
  int dist = 0;
  for (int i = 0; i < AV2_K_MEANS_DIM; ++i) {
    const int diff = p1[i] - p2[i];
    dist += diff * diff;
  }
  return dist;
}

// Assign each point to its nearest centroid and return the total squared
// distance of the assignments in one pass.
static int64_t RENAME(calc_indices_dist)(const int *data, const int *centroids,
                                         uint8_t *indices, int n, int k) {
  int64_t total_dist = 0;
  for (int i = 0; i < n; ++i) {
    int min_dist = RENAME(calc_dist)(data + i * AV2_K_MEANS_DIM, centroids);
    indices[i] = 0;
    for (int j = 1; j < k; ++j) {
      const int this_dist = RENAME(calc_dist)(data + i * AV2_K_MEANS_DIM,
                                              centroids + j * AV2_K_MEANS_DIM);
      if (this_dist < min_dist) {
        min_dist = this_dist;
        indices[i] = j;
      }
    }
    total_dist += min_dist;
  }
  return total_dist;
}

void RENAME_C(av2_calc_indices)(const int *data, const int *centroids,
                                uint8_t *indices, int n, int k) {
  (void)RENAME(calc_indices_dist)(data, centroids, indices, n, k);
}

static void RENAME(calc_centroids)(const int *data, int *centroids,
                                   const uint8_t *indices, int n, int k) {
  int i, j;
  int count[PALETTE_MAX_SIZE] = { 0 };
  unsigned int rand_state = (unsigned int)data[0];
  assert(n <= 32768);
  memset(centroids, 0, sizeof(centroids[0]) * k * AV2_K_MEANS_DIM);

  for (i = 0; i < n; ++i) {
    const int index = indices[i];
    assert(index < k);
    ++count[index];
    for (j = 0; j < AV2_K_MEANS_DIM; ++j) {
      centroids[index * AV2_K_MEANS_DIM + j] += data[i * AV2_K_MEANS_DIM + j];
    }
  }

  for (i = 0; i < k; ++i) {
    if (count[i] == 0) {
      memcpy(centroids + i * AV2_K_MEANS_DIM,
             data + (lcg_rand16(&rand_state) % n) * AV2_K_MEANS_DIM,
             sizeof(centroids[0]) * AV2_K_MEANS_DIM);
    } else {
      for (j = 0; j < AV2_K_MEANS_DIM; ++j) {
        centroids[i * AV2_K_MEANS_DIM + j] =
            DIVIDE_AND_ROUND(centroids[i * AV2_K_MEANS_DIM + j], count[i]);
      }
    }
  }
}

static int64_t RENAME(calc_total_dist)(const int *data, const int *centroids,
                                       const uint8_t *indices, int n, int k) {
  int64_t dist = 0;
  (void)k;
  for (int i = 0; i < n; ++i) {
    dist += RENAME(calc_dist)(data + i * AV2_K_MEANS_DIM,
                              centroids + indices[i] * AV2_K_MEANS_DIM);
  }
  return dist;
}

// Run the RTCD-dispatched index assignment where a SIMD specialization exists
// (dim 1); for dim 2 keep the single-pass C assignment and distance.
static INLINE int64_t RENAME(calc_indices_and_dist)(const int *data,
                                                    const int *centroids,
                                                    uint8_t *indices, int n,
                                                    int k) {
#if AV2_K_MEANS_DIM == 2
  return RENAME(calc_indices_dist)(data, centroids, indices, n, k);
#else
  RENAME(av2_calc_indices)(data, centroids, indices, n, k);
  return RENAME(calc_total_dist)(data, centroids, indices, n, k);
#endif
}

void RENAME(av2_k_means)(const int *data, int *centroids, uint8_t *indices,
                         int n, int k, int max_itr) {
  int pre_centroids[2 * PALETTE_MAX_SIZE];
  uint8_t pre_indices[MAX_SB_SQUARE];

  int64_t this_dist =
      RENAME(calc_indices_and_dist)(data, centroids, indices, n, k);

  for (int i = 0; i < max_itr; ++i) {
    const int64_t pre_dist = this_dist;
    memcpy(pre_centroids, centroids,
           sizeof(pre_centroids[0]) * k * AV2_K_MEANS_DIM);
    memcpy(pre_indices, indices, sizeof(pre_indices[0]) * n);

    RENAME(calc_centroids)(data, centroids, indices, n, k);
    if (!memcmp(centroids, pre_centroids,
                sizeof(pre_centroids[0]) * k * AV2_K_MEANS_DIM))
      break;
    this_dist =
        RENAME(calc_indices_and_dist)(data, centroids, indices, n, k);

    if (this_dist > pre_dist) {
      memcpy(centroids, pre_centroids,
             sizeof(pre_centroids[0]) * k * AV2_K_MEANS_DIM);
      memcpy(indices, pre_indices, sizeof(pre_indices[0]) * n);
      break;
    }
  }
}

static int64_t RENAME(calc_indices_weighted)(const int *levels,
                                             const int *weights, int n_levels,
                                             const int *centroids,
                                             uint8_t *indices, int k) {
  int64_t total_dist = 0;
  for (int i = 0; i < n_levels; ++i) {
    int min_dist =
        RENAME(calc_dist)(levels + i * AV2_K_MEANS_DIM, centroids);
    indices[i] = 0;
    for (int j = 1; j < k; ++j) {
      const int this_dist = RENAME(calc_dist)(
          levels + i * AV2_K_MEANS_DIM, centroids + j * AV2_K_MEANS_DIM);
      if (this_dist < min_dist) {
        min_dist = this_dist;
        indices[i] = j;
      }
    }
    total_dist += (int64_t)weights[i] * min_dist;
  }
  return total_dist;
}

static void RENAME(calc_centroids_weighted)(const int *data,
                                            const uint8_t *pixel_level_ids,
                                            const int *levels,
                                            const int *weights, int n_levels,
                                            int n, int *centroids,
                                            const uint8_t *indices, int k) {
  int i, j;
  int count[PALETTE_MAX_SIZE] = { 0 };
  unsigned int rand_state =
      (unsigned int)(pixel_level_ids
                         ? levels[pixel_level_ids[0] * AV2_K_MEANS_DIM]
                         : data[0]);
  assert(n <= 32768);
  memset(centroids, 0, sizeof(centroids[0]) * k * AV2_K_MEANS_DIM);

  for (i = 0; i < n_levels; ++i) {
    const int index = indices[i];
    assert(index < k);
    count[index] += weights[i];
    for (j = 0; j < AV2_K_MEANS_DIM; ++j) {
      centroids[index * AV2_K_MEANS_DIM + j] +=
          levels[i * AV2_K_MEANS_DIM + j] * weights[i];
    }
  }

  for (i = 0; i < k; ++i) {
    if (count[i] == 0) {
      const int rand_idx = lcg_rand16(&rand_state) % n;
      memcpy(centroids + i * AV2_K_MEANS_DIM,
             (pixel_level_ids
                  ? levels + pixel_level_ids[rand_idx] * AV2_K_MEANS_DIM
                  : data + rand_idx * AV2_K_MEANS_DIM),
             sizeof(centroids[0]) * AV2_K_MEANS_DIM);
    } else {
      for (j = 0; j < AV2_K_MEANS_DIM; ++j) {
        centroids[i * AV2_K_MEANS_DIM + j] =
            DIVIDE_AND_ROUND(centroids[i * AV2_K_MEANS_DIM + j], count[i]);
      }
    }
  }
}

static int RENAME(find_level)(const int *levels, int n_levels,
                              const int *point) {
#if AV2_K_MEANS_DIM == 1
  int lo = 0;
  int hi = n_levels - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (levels[mid] < point[0])
      lo = mid + 1;
    else
      hi = mid;
  }
  assert(levels[lo] == point[0]);
  return lo;
#else
  for (int i = 0; i < n_levels; ++i) {
    if (memcmp(levels + i * AV2_K_MEANS_DIM, point,
               sizeof(levels[0]) * AV2_K_MEANS_DIM) == 0)
      return i;
  }
  assert(0);
  return 0;
#endif
}

void RENAME(av2_k_means_weighted)(const int *data,
                                  const uint8_t *pixel_level_ids,
                                  int *centroids, uint8_t *indices,
                                  const int *levels, const int *weights,
                                  int n_levels, int n, int k, int max_itr) {
  int pre_centroids[2 * PALETTE_MAX_SIZE];
  uint8_t level_indices[MAX_SB_SQUARE];
  assert(n_levels > 0);
  assert(n_levels <= MAX_SB_SQUARE);

  int64_t this_dist = RENAME(calc_indices_weighted)(
      levels, weights, n_levels, centroids, level_indices, k);

  for (int i = 0; i < max_itr; ++i) {
    const int64_t pre_dist = this_dist;
    memcpy(pre_centroids, centroids,
           sizeof(pre_centroids[0]) * k * AV2_K_MEANS_DIM);

    RENAME(calc_centroids_weighted)(data, pixel_level_ids, levels, weights,
                                    n_levels, n, centroids, level_indices, k);
    if (!memcmp(centroids, pre_centroids,
                sizeof(pre_centroids[0]) * k * AV2_K_MEANS_DIM))
      break;
    this_dist = RENAME(calc_indices_weighted)(
        levels, weights, n_levels, centroids, level_indices, k);

    if (this_dist > pre_dist) {
      memcpy(centroids, pre_centroids,
             sizeof(pre_centroids[0]) * k * AV2_K_MEANS_DIM);
      RENAME(calc_indices_weighted)(levels, weights, n_levels, pre_centroids,
                                    level_indices, k);
      break;
    }
  }

  if (pixel_level_ids) {
    for (int i = 0; i < n; ++i) {
      indices[i] = level_indices[pixel_level_ids[i]];
    }
  } else {
    for (int i = 0; i < n; ++i) {
      const int level = RENAME(find_level)(levels, n_levels,
                                           data + i * AV2_K_MEANS_DIM);
      indices[i] = level_indices[level];
    }
  }
}
#undef RENAME_
#undef RENAME
#undef RENAME_C_
#undef RENAME_C
