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

#include <cstdlib>
#include <cstring>
#include <new>
#include <tuple>

#include "config/avm_config.h"
#include "config/av2_rtcd.h"

#include "avm_ports/avm_timer.h"
#include "av2/encoder/hash.h"
#include "avm_mem/avm_mem.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"
#include "test/util.h"
#include "third_party/googletest/src/googletest/include/gtest/gtest.h"

namespace {

typedef uint32_t (*get_crc32c_value_func)(void *calculator, uint8_t *p,
                                          size_t length);

typedef std::tuple<get_crc32c_value_func, int> HashParam;

class AV2Crc32cHashTest : public ::testing::TestWithParam<HashParam> {
 public:
  ~AV2Crc32cHashTest();
  void SetUp();

  void TearDown();

 protected:
  void RunCheckOutput(get_crc32c_value_func test_impl);
  void RunSpeedTest(get_crc32c_value_func test_impl);

  void RunZeroTest(get_crc32c_value_func test_impl);
  void RunAllLengthsTest(get_crc32c_value_func test_impl);
  void RunMisalignedTest(get_crc32c_value_func test_impl);
  void RunExtremeTest(get_crc32c_value_func test_impl);
  void RunRandomTest(get_crc32c_value_func test_impl);
  void RunUnalignedAndTailTest(get_crc32c_value_func test_impl);

  libavm_test::ACMRandom rnd_;
  CRC32C calc_;
  uint8_t *buffer_;
  int bsize_;
  size_t length_;
};

AV2Crc32cHashTest::~AV2Crc32cHashTest() { ; }

void AV2Crc32cHashTest::SetUp() {
  rnd_.Reset(libavm_test::ACMRandom::DeterministicSeed());
  av2_crc32c_calculator_init(&calc_);

  bsize_ = GET_PARAM(1);
  length_ = bsize_ * bsize_ * sizeof(uint16_t);
  buffer_ = new uint8_t[length_];
  ASSERT_TRUE(buffer_ != NULL);
  for (size_t i = 0; i < length_; ++i) {
    buffer_[i] = rnd_.Rand8();
  }
}

void AV2Crc32cHashTest::TearDown() { delete[] buffer_; }

void AV2Crc32cHashTest::RunCheckOutput(get_crc32c_value_func test_impl) {
  get_crc32c_value_func ref_impl = av2_get_crc32c_value_c;
  // for the same buffer crc should be the same
  uint32_t crc0 = test_impl(&calc_, buffer_, length_);
  uint32_t crc1 = test_impl(&calc_, buffer_, length_);
  uint32_t crc2 = ref_impl(&calc_, buffer_, length_);
  ASSERT_EQ(crc0, crc1);
  ASSERT_EQ(crc0, crc2);  // should equal to software version
  // modify buffer
  buffer_[0] += 1;
  uint32_t crc3 = test_impl(&calc_, buffer_, length_);
  uint32_t crc4 = ref_impl(&calc_, buffer_, length_);
  ASSERT_NE(crc0, crc3);  // crc shoud not equal to previous one
  ASSERT_EQ(crc3, crc4);
}

void AV2Crc32cHashTest::RunSpeedTest(get_crc32c_value_func test_impl) {
  get_crc32c_value_func impls[] = { av2_get_crc32c_value_c, test_impl };
  const int repeat = 10000000 / (bsize_ + bsize_);

  avm_usec_timer timer;
  double time[2];
  for (int i = 0; i < 2; ++i) {
    avm_usec_timer_start(&timer);
    for (int j = 0; j < repeat; ++j) {
      impls[i](&calc_, buffer_, length_);
    }
    avm_usec_timer_mark(&timer);
    time[i] = static_cast<double>(avm_usec_timer_elapsed(&timer));
  }
  printf("hash %3dx%-3d:%7.2f/%7.2fus", bsize_, bsize_, time[0], time[1]);
  printf("(%3.2f)\n", time[0] / time[1]);
}

void AV2Crc32cHashTest::RunZeroTest(get_crc32c_value_func test_impl) {
  uint8_t buffer0[1024] = { 0 };
  // for buffer with different size the crc should not be the same
  const uint32_t crc0 = test_impl(&calc_, buffer0, 32);
  const uint32_t crc1 = test_impl(&calc_, buffer0, 128);
  const uint32_t crc2 = test_impl(&calc_, buffer0, 1024);
  ASSERT_NE(crc0, crc1);
  ASSERT_NE(crc0, crc2);
  ASSERT_NE(crc1, crc2);
}

void AV2Crc32cHashTest::RunAllLengthsTest(get_crc32c_value_func test_impl) {
  const size_t kMaxLen = 64;
  uint8_t *buf = static_cast<uint8_t *>(avm_memalign(16, kMaxLen));
  ASSERT_TRUE(buf != NULL);
  for (size_t i = 0; i < kMaxLen; ++i) buf[i] = rnd_.Rand8();
  for (size_t len = 0; len <= kMaxLen; ++len) {
    const uint32_t ref = av2_get_crc32c_value_c(&calc_, buf, len);
    uint32_t crc = 0;
    ASM_REGISTER_STATE_CHECK(crc = test_impl(&calc_, buf, len));
    ASSERT_EQ(ref, crc) << "len " << len;
  }
  for (size_t tail = 1; tail < 8; ++tail) {
    const size_t len = length_ - tail;
    const uint32_t ref = av2_get_crc32c_value_c(&calc_, buffer_, len);
    uint32_t crc = 0;
    ASM_REGISTER_STATE_CHECK(crc = test_impl(&calc_, buffer_, len));
    ASSERT_EQ(ref, crc) << "len " << len;
  }
  avm_free(buf);
}

void AV2Crc32cHashTest::RunMisalignedTest(get_crc32c_value_func test_impl) {
  uint8_t *buf = static_cast<uint8_t *>(avm_memalign(16, length_ + 8));
  ASSERT_TRUE(buf != NULL);
  for (size_t i = 0; i < length_ + 8; ++i) buf[i] = rnd_.Rand8();
  for (size_t offset = 1; offset < 8; ++offset) {
    for (size_t tail = 0; tail < 8; ++tail) {
      const size_t len = length_ - tail;
      const uint32_t ref = av2_get_crc32c_value_c(&calc_, buf + offset, len);
      uint32_t crc = 0;
      ASM_REGISTER_STATE_CHECK(crc = test_impl(&calc_, buf + offset, len));
      ASSERT_EQ(ref, crc) << "offset " << offset << " len " << len;
    }
  }
  avm_free(buf);
}

void AV2Crc32cHashTest::RunExtremeTest(get_crc32c_value_func test_impl) {
  const size_t size = length_ > 64 ? length_ : 64;
  uint8_t *buf = static_cast<uint8_t *>(avm_memalign(16, size));
  ASSERT_TRUE(buf != NULL);
  const uint8_t kValues[] = { 0x00, 0xff };
  for (const uint8_t value : kValues) {
    memset(buf, value, size);
    for (size_t len = 0; len <= size; ++len) {
      if (len > 64 && len != size) continue;
      const uint32_t ref = av2_get_crc32c_value_c(&calc_, buf, len);
      uint32_t crc = 0;
      ASM_REGISTER_STATE_CHECK(crc = test_impl(&calc_, buf, len));
      ASSERT_EQ(ref, crc) << "value " << static_cast<int>(value) << " len "
                          << len;
    }
  }
  avm_free(buf);
}

void AV2Crc32cHashTest::RunRandomTest(get_crc32c_value_func test_impl) {
  uint8_t *buf = static_cast<uint8_t *>(avm_memalign(16, length_ + 8));
  ASSERT_TRUE(buf != NULL);
  for (size_t i = 0; i < length_ + 8; ++i) buf[i] = rnd_.Rand8();
  for (int iter = 0; iter < 1000; ++iter) {
    const size_t offset = rnd_.PseudoUniform(8);
    const size_t len = rnd_.PseudoUniform(static_cast<int>(length_) + 1);
    const uint32_t ref = av2_get_crc32c_value_c(&calc_, buf + offset, len);
    uint32_t crc = 0;
    ASM_REGISTER_STATE_CHECK(crc = test_impl(&calc_, buf + offset, len));
    ASSERT_EQ(ref, crc) << "iter " << iter << " offset " << offset << " len "
                        << len;
  }
  avm_free(buf);
}

void AV2Crc32cHashTest::RunUnalignedAndTailTest(
    get_crc32c_value_func test_impl) {
  const size_t kMaxOff = 8;
  const size_t kMaxLen = 72;
  uint8_t *buf = static_cast<uint8_t *>(avm_memalign(16, kMaxOff + kMaxLen));
  ASSERT_TRUE(buf != NULL);
  for (size_t i = 0; i < kMaxOff + kMaxLen; ++i) buf[i] = rnd_.Rand8();
  for (size_t off = 0; off < kMaxOff; ++off) {
    for (size_t len = 0; len <= kMaxLen; ++len) {
      const uint32_t ref = av2_get_crc32c_value_c(&calc_, buf + off, len);
      uint32_t crc = 0;
      ASM_REGISTER_STATE_CHECK(crc = test_impl(&calc_, buf + off, len));
      ASSERT_EQ(ref, crc) << "off " << off << " len " << len;
    }
  }
  avm_free(buf);
}

TEST_P(AV2Crc32cHashTest, CheckOutput) { RunCheckOutput(GET_PARAM(0)); }

TEST_P(AV2Crc32cHashTest, CheckZero) { RunZeroTest(GET_PARAM(0)); }

TEST_P(AV2Crc32cHashTest, CheckAllLengths) { RunAllLengthsTest(GET_PARAM(0)); }

TEST_P(AV2Crc32cHashTest, CheckMisaligned) { RunMisalignedTest(GET_PARAM(0)); }

TEST_P(AV2Crc32cHashTest, CheckExtremes) { RunExtremeTest(GET_PARAM(0)); }

TEST_P(AV2Crc32cHashTest, CheckRandom) { RunRandomTest(GET_PARAM(0)); }

TEST_P(AV2Crc32cHashTest, CheckUnalignedAndTailLengths) {
  RunUnalignedAndTailTest(GET_PARAM(0));
}

TEST_P(AV2Crc32cHashTest, DISABLED_Speed) { RunSpeedTest(GET_PARAM(0)); }

const int kValidBlockSize[] = { 64, 32, 8, 4 };

INSTANTIATE_TEST_SUITE_P(
    C, AV2Crc32cHashTest,
    ::testing::Combine(::testing::Values(&av2_get_crc32c_value_c),
                       ::testing::ValuesIn(kValidBlockSize)));

#if HAVE_SSE4_2
INSTANTIATE_TEST_SUITE_P(
    SSE4_2, AV2Crc32cHashTest,
    ::testing::Combine(::testing::Values(&av2_get_crc32c_value_sse4_2),
                       ::testing::ValuesIn(kValidBlockSize)));

TEST(TxCacheHashTest, CheckOutputSSE42MatchesC) {
  libavm_test::ACMRandom rnd(libavm_test::ACMRandom::DeterministicSeed());
  int16_t residual[64 * 64];
  for (int i = 0; i < 64 * 64; ++i) {
    residual[i] = static_cast<int16_t>(rnd.Rand16());
  }
  const int sizes[] = { 4, 8, 16, 32, 64 };
  for (int tx_w : sizes) {
    for (int tx_h : sizes) {
      const uint64_t h_c =
          av2_tx_cache_hash_c(residual, 64, tx_w, tx_h, 135, 2, 1);
      const uint64_t h_sse42 =
          av2_tx_cache_hash_sse4_2(residual, 64, tx_w, tx_h, 135, 2, 1);
      ASSERT_EQ(h_c, h_sse42) << "Mismatch at size " << tx_w << "x" << tx_h;
    }
  }
}
#endif

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, AV2Crc32cHashTest,
    ::testing::Combine(::testing::Values(&av2_get_crc32c_value_neon),
                       ::testing::ValuesIn(kValidBlockSize)));

TEST(TxCacheHashTest, CheckOutputNeonMatchesC) {
  libavm_test::ACMRandom rnd(libavm_test::ACMRandom::DeterministicSeed());
  int16_t residual[64 * 64];
  for (int i = 0; i < 64 * 64; ++i) {
    residual[i] = static_cast<int16_t>(rnd.Rand16());
  }
  const int sizes[] = { 4, 8, 16, 32, 64 };
  for (int tx_w : sizes) {
    for (int tx_h : sizes) {
      const uint64_t h_c =
          av2_tx_cache_hash_c(residual, 64, tx_w, tx_h, 135, 2, 1);
      const uint64_t h_neon =
          av2_tx_cache_hash_neon(residual, 64, tx_w, tx_h, 135, 2, 1);
      ASSERT_EQ(h_c, h_neon) << "Mismatch at size " << tx_w << "x" << tx_h;
    }
  }
}
#endif

}  // namespace
