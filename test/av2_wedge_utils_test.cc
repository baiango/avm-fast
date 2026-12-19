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

#include <cstdio>
#include "third_party/googletest/src/googletest/include/gtest/gtest.h"

#include "config/avm_config.h"
#include "config/avm_dsp_rtcd.h"
#include "config/av2_rtcd.h"

#include "avm_dsp/avm_dsp_common.h"
#include "avm_mem/avm_mem.h"
#include "avm_ports/avm_timer.h"

#include "av2/common/enums.h"
#include "av2/common/reconinter.h"

#include "test/acm_random.h"
#include "test/function_equivalence_test.h"
#include "test/register_state_check.h"

#define WEDGE_WEIGHT_BITS 6
#define MAX_MASK_VALUE (1 << (WEDGE_WEIGHT_BITS))

using libavm_test::ACMRandom;
using libavm_test::FunctionEquivalenceTest;

namespace {

static const int16_t kInt13Max = (1 << 12) - 1;

//////////////////////////////////////////////////////////////////////////////
// av2_wedge_sse_from_residuals - functionality
//////////////////////////////////////////////////////////////////////////////

class WedgeUtilsSSEFuncTest : public testing::Test {
 protected:
  WedgeUtilsSSEFuncTest() : rng_(ACMRandom::DeterministicSeed()) {}

  static const int kIterations = 1000;

  ACMRandom rng_;
};

static uint64_t sse_from_residuals(const int16_t *r0, const int16_t *r1,
                                   const uint8_t *m, int N) {
  uint64_t acc = 0;
  for (int i = 0; i < N; i++) {
    const int32_t m0 = m[i];
    const int32_t m1 = MAX_MASK_VALUE - m0;
    const int32_t r = m0 * r0[i] + m1 * r1[i];
    acc += r * r;
  }
  return ROUND_POWER_OF_TWO(acc, 2 * WEDGE_WEIGHT_BITS);
}

TEST_F(WedgeUtilsSSEFuncTest, ResidualBlendingMethod) {
  DECLARE_ALIGNED(32, int16_t, r0[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, int16_t, r1[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, int16_t, d[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, uint8_t, m[MAX_SB_SQUARE]);

  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    for (int i = 0; i < MAX_SB_SQUARE; ++i) {
      r1[i] = rng_(2 * INT8_MAX - 2 * INT8_MIN + 1) + 2 * INT8_MIN;
      d[i] = rng_(2 * INT8_MAX - 2 * INT8_MIN + 1) + 2 * INT8_MIN;
      m[i] = rng_(MAX_MASK_VALUE + 1);
    }

    const int N = 64 * (rng_(MAX_SB_SQUARE / 64) + 1);

    for (int i = 0; i < N; i++) r0[i] = r1[i] + d[i];

    const uint64_t ref_res = sse_from_residuals(r0, r1, m, N);
    const uint64_t tst_res = av2_wedge_sse_from_residuals(r1, d, m, N);

    ASSERT_EQ(ref_res, tst_res);
  }
}

//////////////////////////////////////////////////////////////////////////////
// av2_wedge_sse_from_residuals - optimizations
//////////////////////////////////////////////////////////////////////////////

typedef uint64_t (*FSSE)(const int16_t *r1, const int16_t *d, const uint8_t *m,
                         int N);
typedef libavm_test::FuncParam<FSSE> TestFuncsFSSE;

class WedgeUtilsSSEOptTest : public FunctionEquivalenceTest<FSSE> {
 protected:
  static const int kIterations = 10000;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(WedgeUtilsSSEOptTest);

TEST_P(WedgeUtilsSSEOptTest, RandomValues) {
  DECLARE_ALIGNED(32, int16_t, r1[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, int16_t, d[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, uint8_t, m[MAX_SB_SQUARE]);

  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    for (int i = 0; i < MAX_SB_SQUARE; ++i) {
      r1[i] = rng_(2 * kInt13Max + 1) - kInt13Max;
      d[i] = rng_(2 * kInt13Max + 1) - kInt13Max;
      m[i] = rng_(MAX_MASK_VALUE + 1);
    }

    const int N = 64 * (rng_(MAX_SB_SQUARE / 64) + 1);

    const uint64_t ref_res = params_.ref_func(r1, d, m, N);
    uint64_t tst_res;
    ASM_REGISTER_STATE_CHECK(tst_res = params_.tst_func(r1, d, m, N));

    ASSERT_EQ(ref_res, tst_res);
  }
}

TEST_P(WedgeUtilsSSEOptTest, ExtremeValues) {
  DECLARE_ALIGNED(32, int16_t, r1[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, int16_t, d[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, uint8_t, m[MAX_SB_SQUARE]);

  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    if (rng_(2)) {
      for (int i = 0; i < MAX_SB_SQUARE; ++i) r1[i] = kInt13Max;
    } else {
      for (int i = 0; i < MAX_SB_SQUARE; ++i) r1[i] = -kInt13Max;
    }

    if (rng_(2)) {
      for (int i = 0; i < MAX_SB_SQUARE; ++i) d[i] = kInt13Max;
    } else {
      for (int i = 0; i < MAX_SB_SQUARE; ++i) d[i] = -kInt13Max;
    }

    for (int i = 0; i < MAX_SB_SQUARE; ++i) m[i] = MAX_MASK_VALUE;

    const int N = 64 * (rng_(MAX_SB_SQUARE / 64) + 1);

    const uint64_t ref_res = params_.ref_func(r1, d, m, N);
    uint64_t tst_res;
    ASM_REGISTER_STATE_CHECK(tst_res = params_.tst_func(r1, d, m, N));

    ASSERT_EQ(ref_res, tst_res);
  }
}

TEST_P(WedgeUtilsSSEOptTest, DISABLED_Speed) {
  DECLARE_ALIGNED(32, int16_t, r1[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, int16_t, d[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, uint8_t, m[MAX_SB_SQUARE]);
  constexpr int kNumIters = 100000000;

  for (int i = 0; i < MAX_SB_SQUARE; ++i) {
    r1[i] = rng_(2 * kInt13Max + 1) - kInt13Max;
    d[i] = rng_(2 * kInt13Max + 1) - kInt13Max;
    m[i] = rng_(MAX_MASK_VALUE + 1);
  }

  const int N = 64 * (rng_(MAX_SB_SQUARE / 64) + 1);

  avm_usec_timer ref_timer, test_timer;
  avm_usec_timer_start(&ref_timer);
  for (int iter = 0; iter < kNumIters; ++iter) {
    params_.ref_func(r1, d, m, N);
  }
  avm_usec_timer_mark(&ref_timer);
  const int elapsed_time_c =
      static_cast<int>(avm_usec_timer_elapsed(&ref_timer));

  avm_usec_timer_start(&test_timer);
  for (int iter = 0; iter < kNumIters; ++iter) {
    params_.tst_func(r1, d, m, N);
  }
  avm_usec_timer_mark(&test_timer);
  const int elapsed_time_simd =
      static_cast<int>(avm_usec_timer_elapsed(&test_timer));
  printf(
      "c_time=%d \t simd_time=%d \t "
      "Scaling=%lf \n",
      elapsed_time_c, elapsed_time_simd,
      (static_cast<double>(elapsed_time_c) / elapsed_time_simd));
}

//////////////////////////////////////////////////////////////////////////////
// av2_wedge_sign_from_residuals
//////////////////////////////////////////////////////////////////////////////

typedef int8_t (*FSign)(const int16_t *ds, const uint8_t *m, int N,
                        int64_t limit);
typedef libavm_test::FuncParam<FSign> TestFuncsFSign;

class WedgeUtilsSignOptTest : public FunctionEquivalenceTest<FSign> {
 protected:
  static const int kIterations = 600;
  static const int kMaxSize = 8196;  // Size limited by SIMD implementation.
  // Largest N RandomValues draws.
  static const int kMaxN = 64 * (kMaxSize / 64 - 1);  // 8128

  void SetUp() override {
    FunctionEquivalenceTest<FSign>::SetUp();
    ds_ = static_cast<int16_t *>(avm_memalign(32, kMaxN * sizeof(*ds_)));
    m_ = static_cast<uint8_t *>(avm_memalign(32, kMaxN * sizeof(*m_)));
    r1_ = static_cast<int16_t *>(avm_memalign(32, kMaxN * sizeof(*r1_)));
    d_ = static_cast<int16_t *>(avm_memalign(32, kMaxN * sizeof(*d_)));
    ASSERT_NE(ds_, nullptr);
    ASSERT_NE(m_, nullptr);
    ASSERT_NE(r1_, nullptr);
    ASSERT_NE(d_, nullptr);
  }

  void TearDown() override {
    avm_free(ds_);
    avm_free(m_);
    avm_free(r1_);
    avm_free(d_);
    FunctionEquivalenceTest<FSign>::TearDown();
  }

  int16_t *ds_ = nullptr;
  uint8_t *m_ = nullptr;
  int16_t *r1_ = nullptr;
  int16_t *d_ = nullptr;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(WedgeUtilsSignOptTest);

TEST_P(WedgeUtilsSignOptTest, RandomValues) {
  DECLARE_ALIGNED(32, int16_t, r0[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, int16_t, r1[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, int16_t, ds[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, uint8_t, m[MAX_SB_SQUARE]);

  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    const int maxN = AVMMIN(kMaxSize, MAX_SB_SQUARE);
    const int N = 64 * (rng_(maxN / 64 - 1) + 1);

    for (int i = 0; i < N; ++i) {
      r0[i] = rng_(2 * kInt13Max + 1) - kInt13Max;
      r1[i] = rng_(2 * kInt13Max + 1) - kInt13Max;
      m[i] = rng_(MAX_MASK_VALUE + 1);
    }

    int64_t limit;
    limit = (int64_t)avm_sum_squares_i16(r0, N);
    limit -= (int64_t)avm_sum_squares_i16(r1, N);
    limit *= (1 << WEDGE_WEIGHT_BITS) / 2;

    for (int i = 0; i < N; i++)
      ds[i] = clamp(r0[i] * r0[i] - r1[i] * r1[i], INT16_MIN, INT16_MAX);

    // Odd iterations put limit at acc - 1, acc or acc + 1, where acc is the
    // exact sum(ds[i] * m[i]), so the result depends on every ds and m read.
    if (iter & 1) {
      int64_t acc = 0;
      for (int i = 0; i < N; ++i) acc += ds[i] * m[i];
      const int j = rng_(3);
      limit = acc - 1 + j;
      ASSERT_EQ(j == 0, params_.ref_func(ds, m, N, limit))
          << "ref: N=" << N << " limit=" << limit;
    }

    const int ref_res = params_.ref_func(ds, m, N, limit);
    int tst_res;
    ASM_REGISTER_STATE_CHECK(tst_res = params_.tst_func(ds, m, N, limit));

    ASSERT_EQ(ref_res, tst_res);
  }
}

TEST_P(WedgeUtilsSignOptTest, ExtremeValues) {
  DECLARE_ALIGNED(32, int16_t, r0[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, int16_t, r1[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, int16_t, ds[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, uint8_t, m[MAX_SB_SQUARE]);

  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    switch (rng_(4)) {
      case 0:
        for (int i = 0; i < MAX_SB_SQUARE; ++i) {
          r0[i] = 0;
          r1[i] = kInt13Max;
        }
        break;
      case 1:
        for (int i = 0; i < MAX_SB_SQUARE; ++i) {
          r0[i] = kInt13Max;
          r1[i] = 0;
        }
        break;
      case 2:
        for (int i = 0; i < MAX_SB_SQUARE; ++i) {
          r0[i] = 0;
          r1[i] = -kInt13Max;
        }
        break;
      default:
        for (int i = 0; i < MAX_SB_SQUARE; ++i) {
          r0[i] = -kInt13Max;
          r1[i] = 0;
        }
        break;
    }

    for (int i = 0; i < MAX_SB_SQUARE; ++i) m[i] = MAX_MASK_VALUE;

    const int maxN = AVMMIN(kMaxSize, MAX_SB_SQUARE);
    const int N = 64 * (rng_(maxN / 64 - 1) + 1);

    int64_t limit;
    limit = (int64_t)avm_sum_squares_i16(r0, N);
    limit -= (int64_t)avm_sum_squares_i16(r1, N);
    limit *= (1 << WEDGE_WEIGHT_BITS) / 2;

    for (int i = 0; i < N; i++)
      ds[i] = clamp(r0[i] * r0[i] - r1[i] * r1[i], INT16_MIN, INT16_MAX);

    const int ref_res = params_.ref_func(ds, m, N, limit);
    int tst_res;
    ASM_REGISTER_STATE_CHECK(tst_res = params_.tst_func(ds, m, N, limit));

    ASSERT_EQ(ref_res, tst_res);
  }
}

// Extremes at the exact limit: ds all 0 / INT16_MAX / INT16_MIN against m all
// 0 / 64, each call at limit = acc - 1, acc and acc + 1, where acc is the
// exact sum(ds[i] * m[i]). An accumulation error of any size flips one of the
// three results, and the expected 1, 0, 0 pins the strict '>' (the sign is 0
// at equality). N is every wedge block size, 8x8 (64) to 64x64
// (MAX_WEDGE_SQUARE), plus kMaxN (8128), the largest N RandomValues reaches.
// At kMaxN with ds = INT16_MIN and m = 64, each 32-bit lane accumulator of the
// NEON kernel (16 lanes) reaches 508 * -2^21, within int32, but four of them
// summed in 32 bits overflow: the reduction must widen before merging.
TEST_P(WedgeUtilsSignOptTest, ExtremeValuesExactLimit) {
  static const int kN[] = { 64, 128, 256, 512, 1024, 2048, 4096, kMaxN };
  static const int16_t kDs[] = { 0, INT16_MAX, INT16_MIN };
  static const uint8_t kM[] = { 0, MAX_MASK_VALUE };
  static const int kExpected[3] = { 1, 0, 0 };
  for (int N : kN) {
    for (int16_t dv : kDs) {
      for (uint8_t mv : kM) {
        for (int i = 0; i < N; ++i) {
          ds_[i] = dv;
          m_[i] = mv;
        }
        const int64_t acc = static_cast<int64_t>(dv) * mv * N;
        for (int j = 0; j < 3; ++j) {
          const int64_t limit = acc - 1 + j;
          const int ref_res = params_.ref_func(ds_, m_, N, limit);
          int tst_res;
          ASM_REGISTER_STATE_CHECK(tst_res =
                                       params_.tst_func(ds_, m_, N, limit));
          ASSERT_EQ(kExpected[j], ref_res)
              << "ref: N=" << N << " ds=" << dv << " m=" << int{ mv }
              << " limit=" << limit;
          ASSERT_EQ(ref_res, tst_res)
              << "N=" << N << " ds=" << dv << " m=" << int{ mv }
              << " limit=" << limit;
        }
      }
    }
  }
}

TEST_P(WedgeUtilsSignOptTest, DISABLED_Speed) {
  av2_init_wedge_masks();
  // Elements per function and size: about 2^31.
  static const int64_t kElements = int64_t{ 1 } << 31;
  static const BLOCK_SIZE kSizes[] = { BLOCK_8X8, BLOCK_16X16, BLOCK_32X32,
                                       BLOCK_64X64 };
  for (BLOCK_SIZE bsize : kSizes) {
    const int N = block_size_wide[bsize] * block_size_high[bsize];
    for (int i = 0; i < N; ++i) {
      r1_[i] = static_cast<int16_t>(static_cast<int>(rng_(511)) - 255);
      d_[i] = static_cast<int16_t>(static_cast<int>(rng_(511)) - 255);
    }
    const int64_t limit = av2_wedge_init_delta_squares_c(ds_, r1_, d_, N, 8) *
                          (1 << (WEDGE_WEIGHT_BITS - 1));
    const uint8_t *m = av2_get_all_contiguous_soft_mask(
        0, 0, bsize, get_wedge_boundary_type(bsize));
    const int num_iters = static_cast<int>(kElements / N);
    avm_usec_timer ref_timer, test_timer;
    avm_usec_timer_start(&ref_timer);
    for (int iter = 0; iter < num_iters; ++iter) {
      params_.ref_func(ds_, m, N, limit);
    }
    avm_usec_timer_mark(&ref_timer);
    const int elapsed_time_c =
        static_cast<int>(avm_usec_timer_elapsed(&ref_timer));
    avm_usec_timer_start(&test_timer);
    for (int iter = 0; iter < num_iters; ++iter) {
      params_.tst_func(ds_, m, N, limit);
    }
    avm_usec_timer_mark(&test_timer);
    const int elapsed_time_simd =
        static_cast<int>(avm_usec_timer_elapsed(&test_timer));
    printf("N=%4d c_time=%d \t simd_time=%d \t Scaling=%lf \n", N,
           elapsed_time_c, elapsed_time_simd,
           static_cast<double>(elapsed_time_c) / elapsed_time_simd);
  }
}

//////////////////////////////////////////////////////////////////////////////
// av2_wedge_compute_delta_squares
//////////////////////////////////////////////////////////////////////////////

typedef void (*FDS)(int16_t *d, const int16_t *a, const int16_t *b, int N);
typedef libavm_test::FuncParam<FDS> TestFuncsFDS;

class WedgeUtilsDeltaSquaresOptTest : public FunctionEquivalenceTest<FDS> {
 protected:
  static const int kIterations = 10000;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(WedgeUtilsDeltaSquaresOptTest);

TEST_P(WedgeUtilsDeltaSquaresOptTest, RandomValues) {
  DECLARE_ALIGNED(32, int16_t, a[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, int16_t, b[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, int16_t, d_ref[MAX_SB_SQUARE]);
  DECLARE_ALIGNED(32, int16_t, d_tst[MAX_SB_SQUARE]);

  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    for (int i = 0; i < MAX_SB_SQUARE; ++i) {
      a[i] = rng_.Rand16();
      b[i] = rng_(2 * INT16_MAX + 1) - INT16_MAX;
    }

    const int N = 64 * (rng_(MAX_SB_SQUARE / 64) + 1);

    memset(&d_ref, INT16_MAX, sizeof(d_ref));
    memset(&d_tst, INT16_MAX, sizeof(d_tst));

    params_.ref_func(d_ref, a, b, N);
    ASM_REGISTER_STATE_CHECK(params_.tst_func(d_tst, a, b, N));

    for (int i = 0; i < MAX_SB_SQUARE; ++i) ASSERT_EQ(d_ref[i], d_tst[i]);
  }
}

#if HAVE_SSE2
INSTANTIATE_TEST_SUITE_P(
    SSE2, WedgeUtilsSSEOptTest,
    ::testing::Values(TestFuncsFSSE(av2_wedge_sse_from_residuals_c,
                                    av2_wedge_sse_from_residuals_sse2)));

INSTANTIATE_TEST_SUITE_P(
    SSE2, WedgeUtilsSignOptTest,
    ::testing::Values(TestFuncsFSign(av2_wedge_sign_from_residuals_c,
                                     av2_wedge_sign_from_residuals_sse2)));

INSTANTIATE_TEST_SUITE_P(
    SSE2, WedgeUtilsDeltaSquaresOptTest,
    ::testing::Values(TestFuncsFDS(av2_wedge_compute_delta_squares_c,
                                   av2_wedge_compute_delta_squares_sse2)));
#endif  // HAVE_SSE2

#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(
    AVX2, WedgeUtilsSSEOptTest,
    ::testing::Values(TestFuncsFSSE(av2_wedge_sse_from_residuals_c,
                                    av2_wedge_sse_from_residuals_avx2)));

INSTANTIATE_TEST_SUITE_P(
    AVX2, WedgeUtilsSignOptTest,
    ::testing::Values(TestFuncsFSign(av2_wedge_sign_from_residuals_sse2,
                                     av2_wedge_sign_from_residuals_avx2),
                      TestFuncsFSign(av2_wedge_sign_from_residuals_c,
                                     av2_wedge_sign_from_residuals_avx2)));

INSTANTIATE_TEST_SUITE_P(
    AVX2, WedgeUtilsDeltaSquaresOptTest,
    ::testing::Values(TestFuncsFDS(av2_wedge_compute_delta_squares_sse2,
                                   av2_wedge_compute_delta_squares_avx2)));
#endif  // HAVE_AVX2

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, WedgeUtilsSSEOptTest,
    ::testing::Values(TestFuncsFSSE(av2_wedge_sse_from_residuals_c,
                                    av2_wedge_sse_from_residuals_neon)));

INSTANTIATE_TEST_SUITE_P(
    NEON, WedgeUtilsSignOptTest,
    ::testing::Values(TestFuncsFSign(av2_wedge_sign_from_residuals_c,
                                     av2_wedge_sign_from_residuals_neon)));
#endif  // HAVE_NEON

}  // namespace
