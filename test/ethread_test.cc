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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
#include "third_party/googletest/src/googletest/include/gtest/gtest.h"

#include "config/avm_config.h"

#include "test/codec_factory.h"
#include "test/encode_test_driver.h"
#include "test/md5_helper.h"
#include "test/util.h"
#include "test/y4m_video_source.h"
#include "test/yuv_video_source.h"
#include "av2/encoder/encoder.h"
#include "av2/encoder/ethread.h"
#include "av2/encoder/firstpass.h"
#include "avm_util/avm_thread.h"

namespace {
const size_t kFirstPassStatsSz = sizeof(FIRSTPASS_STATS);
class AVxFirstPassEncoderThreadTest
    : public ::libavm_test::CodecTestWith4Params<libavm_test::TestMode, int,
                                                 int, int>,
      public ::libavm_test::EncoderTest {
 protected:
  AVxFirstPassEncoderThreadTest()
      : EncoderTest(GET_PARAM(0)), encoder_initialized_(false),
        encoding_mode_(GET_PARAM(1)), set_cpu_used_(GET_PARAM(2)),
        tile_rows_(GET_PARAM(3)), tile_cols_(GET_PARAM(4)) {
    init_flags_ = AVM_CODEC_USE_PSNR;

    row_mt_ = 1;
    firstpass_stats_.buf = NULL;
    firstpass_stats_.sz = 0;
  }
  virtual ~AVxFirstPassEncoderThreadTest() { free(firstpass_stats_.buf); }

  virtual void SetUp() {
    InitializeConfig();
    SetMode(encoding_mode_);

    cfg_.g_lag_in_frames = 35;
    cfg_.rc_end_usage = AVM_Q;
    cfg_.rc_2pass_vbr_minsection_pct = 5;
    cfg_.rc_2pass_vbr_maxsection_pct = 2000;
  }

  virtual void BeginPassHook(unsigned int /*pass*/) {
    encoder_initialized_ = false;
    abort_ = false;
  }

  virtual void EndPassHook() {
    // For first pass stats test, only run first pass encoder.
    if (cfg_.g_pass == AVM_RC_FIRST_PASS) abort_ = true;
  }

  virtual void PreEncodeFrameHook(::libavm_test::VideoSource * /*video*/,
                                  ::libavm_test::Encoder *encoder) {
    if (!encoder_initialized_) {
      // Encode in 2-pass mode.
      SetTileSize(encoder);
      encoder->Control(AV2E_SET_ROW_MT, row_mt_);
      encoder->Control(AVME_SET_CPUUSED, set_cpu_used_);
      encoder->Control(AVME_SET_ENABLEAUTOALTREF, 1);
      encoder->Control(AVME_SET_ARNR_MAXFRAMES, 7);
      encoder->Control(AVME_SET_ARNR_STRENGTH, 5);
      encoder->Control(AVME_SET_QP, 210);

      encoder_initialized_ = true;
    }
  }

  virtual void SetTileSize(libavm_test::Encoder *encoder) {
    encoder->Control(AV2E_SET_TILE_COLUMNS, tile_cols_);
    encoder->Control(AV2E_SET_TILE_ROWS, tile_rows_);
  }

  virtual void StatsPktHook(const avm_codec_cx_pkt_t *pkt) {
    const uint8_t *const pkt_buf =
        reinterpret_cast<uint8_t *>(pkt->data.twopass_stats.buf);
    const size_t pkt_size = pkt->data.twopass_stats.sz;

    // First pass stats size equals sizeof(FIRSTPASS_STATS)
    EXPECT_EQ(pkt_size, kFirstPassStatsSz)
        << "Error: First pass stats size doesn't equal kFirstPassStatsSz";

    firstpass_stats_.buf =
        realloc(firstpass_stats_.buf, firstpass_stats_.sz + pkt_size);
    memcpy((uint8_t *)firstpass_stats_.buf + firstpass_stats_.sz, pkt_buf,
           pkt_size);
    firstpass_stats_.sz += pkt_size;
  }

  bool encoder_initialized_;
  ::libavm_test::TestMode encoding_mode_;
  int set_cpu_used_;
  int tile_rows_;
  int tile_cols_;
  int row_mt_;
  avm_fixed_buf_t firstpass_stats_;
};

static void compare_fp_stats_md5(avm_fixed_buf_t *fp_stats) {
  // fp_stats consists of 2 set of first pass encoding stats. These 2 set of
  // stats are compared to check if the stats match.
  uint8_t *stats1 = reinterpret_cast<uint8_t *>(fp_stats->buf);
  uint8_t *stats2 = stats1 + fp_stats->sz / 2;
  ::libavm_test::MD5 md5_row_mt_0, md5_row_mt_1;

  md5_row_mt_0.Add(stats1, fp_stats->sz / 2);
  const char *md5_row_mt_0_str = md5_row_mt_0.Get();

  md5_row_mt_1.Add(stats2, fp_stats->sz / 2);
  const char *md5_row_mt_1_str = md5_row_mt_1.Get();

  // Check md5 match.
  ASSERT_STREQ(md5_row_mt_0_str, md5_row_mt_1_str)
      << "MD5 checksums don't match";
}

TEST_P(AVxFirstPassEncoderThreadTest, FirstPassStatsTest) {
  ::libavm_test::Y4mVideoSource video("niklas_1280_720_30.y4m", 0, 60);
  avm_fixed_buf_t firstpass_stats;
  size_t single_run_sz;

  // 5 encodes will be run:
  // 1. row_mt_=0 and threads=1
  // 2. row_mt_=1 and threads=1
  // 3. row_mt_=1 and threads=2
  // 4. row_mt_=1 and threads=4
  // 5. row_mt_=1 and threads=8

  // 4 comparisons will be made:
  // 1. Between run 1 and run 2.
  // 2. Between run 2 and run 3.
  // 3. Between run 3 and run 4.
  // 4. Between run 4 and run 5.

  // Test row_mt_: 0 vs 1 at single thread case(threads = 1)
  cfg_.g_threads = 1;

  row_mt_ = 0;
  init_flags_ = AVM_CODEC_USE_PSNR;
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));

  row_mt_ = 1;
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));

  firstpass_stats.buf = firstpass_stats_.buf;
  firstpass_stats.sz = firstpass_stats_.sz;
  single_run_sz = firstpass_stats_.sz / 2;

  // Compare to check if using or not using row-mt are bit exact.
  // Comparison 1 (between row_mt_=0 and row_mt_=1).
  ASSERT_NO_FATAL_FAILURE(compare_fp_stats_md5(&firstpass_stats));

  // Test single thread vs multiple threads
  row_mt_ = 1;

  cfg_.g_threads = 2;
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));

  // offset to the 2nd and 3rd run.
  firstpass_stats.buf = reinterpret_cast<void *>(
      reinterpret_cast<uint8_t *>(firstpass_stats_.buf) + single_run_sz);

  // Compare to check if single-thread and multi-thread stats are bit exact.
  // Comparison 2 (between threads=1 and threads=2).
  ASSERT_NO_FATAL_FAILURE(compare_fp_stats_md5(&firstpass_stats));

  cfg_.g_threads = 4;
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));

  // offset to the 3rd and 4th run
  firstpass_stats.buf = reinterpret_cast<void *>(
      reinterpret_cast<uint8_t *>(firstpass_stats_.buf) + single_run_sz * 2);

  // Comparison 3 (between threads=2 and threads=4).
  ASSERT_NO_FATAL_FAILURE(compare_fp_stats_md5(&firstpass_stats));

  cfg_.g_threads = 8;
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));

  // offset to the 4th and 5th run.
  firstpass_stats.buf = reinterpret_cast<void *>(
      reinterpret_cast<uint8_t *>(firstpass_stats_.buf) + single_run_sz * 3);

  // Comparison 4 (between threads=4 and threads=8).
  compare_fp_stats_md5(&firstpass_stats);
}

class AVxEncoderThreadTest
    : public ::libavm_test::CodecTestWith5Params<libavm_test::TestMode, int,
                                                 int, int, int>,
      public ::libavm_test::EncoderTest {
 protected:
  AVxEncoderThreadTest()
      : EncoderTest(GET_PARAM(0)), encoder_initialized_(false),
        encoding_mode_(GET_PARAM(1)), set_cpu_used_(GET_PARAM(2)),
        tile_cols_(GET_PARAM(3)), tile_rows_(GET_PARAM(4)),
        row_mt_(GET_PARAM(5)) {
    init_flags_ = AVM_CODEC_USE_PSNR;
    avm_codec_dec_cfg_t cfg = avm_codec_dec_cfg_t();
    cfg.w = 1280;
    cfg.h = 720;
    decoder_ = codec_->CreateDecoder(cfg, 0);

    size_enc_.clear();
    md5_dec_.clear();
    md5_enc_.clear();
  }
  virtual ~AVxEncoderThreadTest() { delete decoder_; }

  virtual void SetUp() {
    InitializeConfig();
    SetMode(encoding_mode_);

    cfg_.g_lag_in_frames = 5;
    cfg_.rc_end_usage = AVM_Q;
    cfg_.rc_2pass_vbr_minsection_pct = 5;
    cfg_.rc_2pass_vbr_maxsection_pct = 2000;
  }

  virtual void BeginPassHook(unsigned int /*pass*/) {
    encoder_initialized_ = false;
  }

  virtual void PreEncodeFrameHook(::libavm_test::VideoSource * /*video*/,
                                  ::libavm_test::Encoder *encoder) {
    if (!encoder_initialized_) {
      SetTileSize(encoder);
      encoder->Control(AVME_SET_CPUUSED, set_cpu_used_);
      encoder->Control(AV2E_SET_ROW_MT, row_mt_);
      encoder->Control(AVME_SET_ENABLEAUTOALTREF, 1);
      encoder->Control(AVME_SET_ARNR_MAXFRAMES, 7);
      encoder->Control(AVME_SET_ARNR_STRENGTH, 5);
      encoder->Control(AVME_SET_QP, 210);
      encoder_initialized_ = true;
    }
  }

  virtual void SetTileSize(libavm_test::Encoder *encoder) {
    encoder->Control(AV2E_SET_TILE_COLUMNS, tile_cols_);
    encoder->Control(AV2E_SET_TILE_ROWS, tile_rows_);
  }

  virtual void FramePktHook(const avm_codec_cx_pkt_t *pkt,
                            ::libavm_test::DxDataIterator *dec_iter) {
    size_enc_.push_back(pkt->data.frame.sz);

    ::libavm_test::MD5 md5_enc;
    md5_enc.Add(reinterpret_cast<uint8_t *>(pkt->data.frame.buf),
                pkt->data.frame.sz);
    md5_enc_.push_back(md5_enc.Get());

    const avm_image_t *img;
    if (pkt->kind == AVM_CODEC_CX_FRAME_PKT) {
      const avm_codec_err_t res = decoder_->DecodeFrame(
          reinterpret_cast<uint8_t *>(pkt->data.frame.buf), pkt->data.frame.sz);
      if (res != AVM_CODEC_OK) {
        abort_ = true;
        ASSERT_EQ(AVM_CODEC_OK, res);
      }
      img = decoder_->GetDxData().Next();
    } else {
      assert(dec_iter != NULL);
      img = dec_iter->Peek();
    }

    if (img) {
      ::libavm_test::MD5 md5_res;
      md5_res.Add(img);
      md5_dec_.push_back(md5_res.Get());
    }
  }

  void DoTest() {
    ::libavm_test::YUVVideoSource video(
        "niklas_640_480_30.yuv", AVM_IMG_FMT_I420, 640, 480, 30, 1, 15, 21);

    if (row_mt_ == 0) {
      // Encode using single thread.
      cfg_.g_threads = 1;
      init_flags_ = AVM_CODEC_USE_PSNR;
      ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
      std::vector<size_t> single_thr_size_enc;
      std::vector<std::string> single_thr_md5_enc;
      std::vector<std::string> single_thr_md5_dec;
      single_thr_size_enc = size_enc_;
      single_thr_md5_enc = md5_enc_;
      single_thr_md5_dec = md5_dec_;
      size_enc_.clear();
      md5_enc_.clear();
      md5_dec_.clear();

      // Encode using multiple threads.
      cfg_.g_threads = 4;
      ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
      std::vector<size_t> multi_thr_size_enc;
      std::vector<std::string> multi_thr_md5_enc;
      std::vector<std::string> multi_thr_md5_dec;
      multi_thr_size_enc = size_enc_;
      multi_thr_md5_enc = md5_enc_;
      multi_thr_md5_dec = md5_dec_;
      size_enc_.clear();
      md5_enc_.clear();
      md5_dec_.clear();

      // Check that the vectors are equal.
      ASSERT_EQ(single_thr_size_enc, multi_thr_size_enc);
      ASSERT_EQ(single_thr_md5_enc, multi_thr_md5_enc);
      ASSERT_EQ(single_thr_md5_dec, multi_thr_md5_dec);

      DoTestMaxThreads(&video, single_thr_size_enc, single_thr_md5_enc,
                       single_thr_md5_dec);
    } else if (row_mt_ == 1) {
      // Encode using multiple threads row-mt enabled.
      cfg_.g_threads = 2;
      ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
      std::vector<size_t> multi_thr2_row_mt_size_enc;
      std::vector<std::string> multi_thr2_row_mt_md5_enc;
      std::vector<std::string> multi_thr2_row_mt_md5_dec;
      multi_thr2_row_mt_size_enc = size_enc_;
      multi_thr2_row_mt_md5_enc = md5_enc_;
      multi_thr2_row_mt_md5_dec = md5_dec_;
      size_enc_.clear();
      md5_enc_.clear();
      md5_dec_.clear();

      // Disable threads=3 test for now to reduce the time so that the nightly
      // test would not time out.
      // cfg_.g_threads = 3;
      // ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
      // std::vector<size_t> multi_thr3_row_mt_size_enc;
      // std::vector<std::string> multi_thr3_row_mt_md5_enc;
      // std::vector<std::string> multi_thr3_row_mt_md5_dec;
      // multi_thr3_row_mt_size_enc = size_enc_;
      // multi_thr3_row_mt_md5_enc = md5_enc_;
      // multi_thr3_row_mt_md5_dec = md5_dec_;
      // size_enc_.clear();
      // md5_enc_.clear();
      // md5_dec_.clear();
      // Check that the vectors are equal.
      // ASSERT_EQ(multi_thr3_row_mt_size_enc, multi_thr2_row_mt_size_enc);
      // ASSERT_EQ(multi_thr3_row_mt_md5_enc, multi_thr2_row_mt_md5_enc);
      // ASSERT_EQ(multi_thr3_row_mt_md5_dec, multi_thr2_row_mt_md5_dec);

      cfg_.g_threads = 4;
      ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
      std::vector<size_t> multi_thr4_row_mt_size_enc;
      std::vector<std::string> multi_thr4_row_mt_md5_enc;
      std::vector<std::string> multi_thr4_row_mt_md5_dec;
      multi_thr4_row_mt_size_enc = size_enc_;
      multi_thr4_row_mt_md5_enc = md5_enc_;
      multi_thr4_row_mt_md5_dec = md5_dec_;
      size_enc_.clear();
      md5_enc_.clear();
      md5_dec_.clear();

      // Check that the vectors are equal.
      ASSERT_EQ(multi_thr4_row_mt_size_enc, multi_thr2_row_mt_size_enc);
      ASSERT_EQ(multi_thr4_row_mt_md5_enc, multi_thr2_row_mt_md5_enc);
      ASSERT_EQ(multi_thr4_row_mt_md5_dec, multi_thr2_row_mt_md5_dec);

      DoTestMaxThreads(&video, multi_thr2_row_mt_size_enc,
                       multi_thr2_row_mt_md5_enc, multi_thr2_row_mt_md5_dec);
    }
  }

  virtual void DoTestMaxThreads(::libavm_test::YUVVideoSource *video,
                                const std::vector<size_t> ref_size_enc,
                                const std::vector<std::string> ref_md5_enc,
                                const std::vector<std::string> ref_md5_dec) {
    // This value should be kept the same as MAX_NUM_THREADS
    // in avm_thread.h
    cfg_.g_threads = 64;
    ASSERT_NO_FATAL_FAILURE(RunLoop(video));
    std::vector<size_t> multi_thr_max_row_mt_size_enc;
    std::vector<std::string> multi_thr_max_row_mt_md5_enc;
    std::vector<std::string> multi_thr_max_row_mt_md5_dec;
    multi_thr_max_row_mt_size_enc = size_enc_;
    multi_thr_max_row_mt_md5_enc = md5_enc_;
    multi_thr_max_row_mt_md5_dec = md5_dec_;
    size_enc_.clear();
    md5_enc_.clear();
    md5_dec_.clear();

    // Check that the vectors are equal.
    ASSERT_EQ(ref_size_enc, multi_thr_max_row_mt_size_enc);
    ASSERT_EQ(ref_md5_enc, multi_thr_max_row_mt_md5_enc);
    ASSERT_EQ(ref_md5_dec, multi_thr_max_row_mt_md5_dec);
  }

  bool encoder_initialized_;
  ::libavm_test::TestMode encoding_mode_;
  int set_cpu_used_;
  int tile_cols_;
  int tile_rows_;
  int row_mt_;
  ::libavm_test::Decoder *decoder_;
  std::vector<size_t> size_enc_;
  std::vector<std::string> md5_enc_;
  std::vector<std::string> md5_dec_;
};

TEST_P(AVxEncoderThreadTest, EncoderResultTest) { DoTest(); }

class AVxEncoderThreadTestLarge : public AVxEncoderThreadTest {};

TEST_P(AVxEncoderThreadTestLarge, EncoderResultTest) { DoTest(); }

AV2_INSTANTIATE_TEST_SUITE(AVxFirstPassEncoderThreadTest, TWO_PASS_TEST_MODES,
                           ::testing::Range(2, 5, 2), ::testing::Range(0, 2),
                           ::testing::Range(0, 2));

AV2_INSTANTIATE_TEST_SUITE(AVxEncoderThreadTest, GOODQUALITY_TEST_MODES,
                           ::testing::Values(3), ::testing::Values(0, 2),
                           ::testing::Values(0, 2), ::testing::Values(0, 1));

// Checks that the LR and GDF searches give the same output on 1 to 4 threads
// (2x2 tiles, row-mt off).
class AVxEncoderLrGdfThreadTest : public AVxEncoderThreadTest {
 protected:
  void EncodeWithThreads(::libavm_test::VideoSource *video, int threads,
                         std::vector<size_t> *size_enc,
                         std::vector<std::string> *md5_enc,
                         std::vector<std::string> *md5_dec) {
    cfg_.g_threads = threads;
    ASSERT_NO_FATAL_FAILURE(RunLoop(video));
    *size_enc = size_enc_;
    *md5_enc = md5_enc_;
    *md5_dec = md5_dec_;
    size_enc_.clear();
    md5_enc_.clear();
    md5_dec_.clear();
  }

  void DoLrGdfTest() {
    ::libavm_test::YUVVideoSource video(
        "hantro_collage_w352h288.yuv", AVM_IMG_FMT_I420, 352, 288, 30, 1, 0, 3);
    std::vector<size_t> size_enc_1, size_enc_n;
    std::vector<std::string> md5_enc_1, md5_enc_n;
    std::vector<std::string> md5_dec_1, md5_dec_n;
    ASSERT_NO_FATAL_FAILURE(
        EncodeWithThreads(&video, 1, &size_enc_1, &md5_enc_1, &md5_dec_1));
    ASSERT_FALSE(md5_enc_1.empty());
    for (int threads = 2; threads <= 4; ++threads) {
      ASSERT_NO_FATAL_FAILURE(EncodeWithThreads(&video, threads, &size_enc_n,
                                                &md5_enc_n, &md5_dec_n));
      ASSERT_EQ(size_enc_1, size_enc_n) << "threads " << threads;
      ASSERT_EQ(md5_enc_1, md5_enc_n) << "threads " << threads;
      ASSERT_EQ(md5_dec_1, md5_dec_n) << "threads " << threads;
    }
  }
};

TEST_P(AVxEncoderLrGdfThreadTest, EncoderResultTest) { DoLrGdfTest(); }

AV2_INSTANTIATE_TEST_SUITE(AVxEncoderLrGdfThreadTest,
                           ::testing::Values(::libavm_test::kOnePassGood),
                           ::testing::Values(5, 6, 7), ::testing::Values(1),
                           ::testing::Values(1), ::testing::Values(0));

// Checks that COST_UPD_TILE MV/IntraBC cost table copying in
// prepare_enc_workers() gives bit-exact output across thread counts for both
// tile-MT (1 vs 2 vs 4 threads) and row-MT (2 vs 4 threads).
class AVxEncoderMvCostUpdTileThreadTest : public AVxEncoderLrGdfThreadTest {
 protected:
  void PreEncodeFrameHook(::libavm_test::VideoSource *video,
                          ::libavm_test::Encoder *encoder) override {
    if (!encoder_initialized_) {
      encoder->Control(AV2E_SET_MV_COST_UPD_FREQ,
                       static_cast<unsigned int>(COST_UPD_TILE));
      encoder->Control(AV2E_SET_SUPERBLOCK_SIZE,
                       static_cast<int>(AVM_SUPERBLOCK_SIZE_64X64));
    }
    AVxEncoderLrGdfThreadTest::PreEncodeFrameHook(video, encoder);
  }

  void DoMvCostUpdTileTest() {
    ::libavm_test::YUVVideoSource video(
        "desktop1.320_180.yuv", AVM_IMG_FMT_I420, 320, 180, 30, 1, 0, 4);
    std::vector<size_t> ref_size_enc, size_enc_n;
    std::vector<std::string> ref_md5_enc, md5_enc_n;
    std::vector<std::string> ref_md5_dec, md5_dec_n;
    const int ref_threads = row_mt_ ? 2 : 1;
    ASSERT_NO_FATAL_FAILURE(EncodeWithThreads(
        &video, ref_threads, &ref_size_enc, &ref_md5_enc, &ref_md5_dec));
    ASSERT_FALSE(ref_md5_enc.empty());
    for (int threads : { 2, 4 }) {
      if (threads == ref_threads) continue;
      ASSERT_NO_FATAL_FAILURE(EncodeWithThreads(&video, threads, &size_enc_n,
                                                &md5_enc_n, &md5_dec_n));
      ASSERT_EQ(ref_size_enc, size_enc_n) << "threads " << threads;
      ASSERT_EQ(ref_md5_enc, md5_enc_n) << "threads " << threads;
      ASSERT_EQ(ref_md5_dec, md5_dec_n) << "threads " << threads;
    }
  }
};

TEST_P(AVxEncoderMvCostUpdTileThreadTest, EncoderResultTest) {
  DoMvCostUpdTileTest();
}

AV2_INSTANTIATE_TEST_SUITE(AVxEncoderMvCostUpdTileThreadTest,
                           ::testing::Values(::libavm_test::kOnePassGood),
                           ::testing::Values(7), ::testing::Values(1),
                           ::testing::Values(0), ::testing::Values(0, 1));

// Exercises the COST_UPD_TILE IntraBC dv_joint_shell_cost copy path in
// prepare_enc_workers() in real-time screen-content mode.
class AVxEncoderMvCostUpdTileRtThreadTest
    : public AVxEncoderMvCostUpdTileThreadTest {
 protected:
  void SetUp() override {
    ASSERT_EQ(AVM_CODEC_OK,
              codec_->DefaultEncoderConfig(&cfg_, AVM_USAGE_REALTIME));
    SetMode(encoding_mode_);
    cfg_.g_usage = AVM_USAGE_REALTIME;
    cfg_.g_lag_in_frames = 0;
    cfg_.rc_end_usage = AVM_Q;
    cfg_.enable_tcq = 0;
  }

  void PreEncodeFrameHook(::libavm_test::VideoSource * /*video*/,
                          ::libavm_test::Encoder *encoder) override {
    if (!encoder_initialized_) {
      SetTileSize(encoder);
      encoder->Control(AVME_SET_CPUUSED, set_cpu_used_);
      encoder->Control(AV2E_SET_ROW_MT, row_mt_);
      encoder->Control(AVME_SET_QP, 210);
      encoder->Control(AV2E_SET_MV_COST_UPD_FREQ,
                       static_cast<unsigned int>(COST_UPD_TILE));
      encoder->Control(AV2E_SET_SUPERBLOCK_SIZE,
                       static_cast<int>(AVM_SUPERBLOCK_SIZE_64X64));
      encoder->Control(AV2E_SET_TUNE_CONTENT, AVM_CONTENT_SCREEN);
      encoder->Control(AV2E_SET_ENABLE_INTRABC, 1);
      encoder_initialized_ = true;
    }
  }
};

TEST_P(AVxEncoderMvCostUpdTileRtThreadTest, EncoderResultTest) {
  DoMvCostUpdTileTest();
}

AV2_INSTANTIATE_TEST_SUITE(AVxEncoderMvCostUpdTileRtThreadTest,
                           ::testing::Values(::libavm_test::kOnePassGood),
                           ::testing::Values(8), ::testing::Values(1),
                           ::testing::Values(0), ::testing::Values(0));

// Synthetic 1088x1088 natural-like moving pattern for testing
// SIMPLE_MOTION_DATA_TREE state isolation across superblocks and into
// subsequent keyframes at speed >= 5 without external test vectors.
class Synthetic1080pSmsVideoSource : public ::libavm_test::DummyVideoSource {
 public:
  static constexpr unsigned int kWidth = 1088;
  static constexpr unsigned int kHeight = 1088;
  static constexpr unsigned int kFrames = 4;

  Synthetic1080pSmsVideoSource() {
    SetSize(kWidth, kHeight);
    set_limit(kFrames);
  }

  ~Synthetic1080pSmsVideoSource() override {}

 protected:
  void FillFrame() override {
    if (img_ == nullptr) return;
    uint8_t *const y_plane = img_->planes[AVM_PLANE_Y];
    const int y_stride = img_->stride[AVM_PLANE_Y];
    // Vary spatial complexity across tiles so different worker threads leave
    // distinct SMS probabilities in their per-thread trees if not reset.
    for (unsigned int r = 0; r < height_; ++r) {
      for (unsigned int c = 0; c < width_; ++c) {
        const unsigned int x = c + frame_ * 11u;
        const unsigned int y = r + frame_ * 7u;
        unsigned int v;
        if (c < width_ / 2) {
          // Smooth slowly-varying gradient on the left tiles.
          v = 96u + ((x + y) >> 4) % 48u;
        } else {
          // High-contrast moving geometric edges on the right tiles so inter
          // frames populate SMS and keyframes split into rectangular blocks.
          const unsigned int band_h = ((y / 24u) & 1u) ? 180u : 52u;
          const unsigned int band_v = ((x / 32u) & 1u) ? 28u : 0u;
          const unsigned int noise = ((x * 37u + y * 53u) >> 3) & 31u;
          v = band_h + band_v + noise;
        }
        y_plane[r * y_stride + c] = static_cast<uint8_t>(v & 0xffu);
      }
    }
    for (int plane = AVM_PLANE_U; plane <= AVM_PLANE_V; ++plane) {
      uint8_t *const p = img_->planes[plane];
      const int stride = img_->stride[plane];
      const unsigned int ch = (height_ + 1) >> 1;
      const unsigned int cw = (width_ + 1) >> 1;
      for (unsigned int r = 0; r < ch; ++r) {
        memset(p + r * stride, 128, cw);
      }
    }
  }
};

// Verifies thread-count invariance (1 vs 4 threads) at speed >= 5 on >= 1080p
// frames spanning an inter-to-keyframe transition, where stale per-thread
// SIMPLE_MOTION_DATA_TREE valid flags would otherwise leak across superblocks
// and into the second keyframe.
class AVxEncoderSmsResetThreadTest : public AVxEncoderLrGdfThreadTest {
 protected:
  void SetUp() override {
    AVxEncoderLrGdfThreadTest::SetUp();
    cfg_.g_lag_in_frames = 0;
    cfg_.kf_mode = AVM_KF_AUTO;
    cfg_.kf_min_dist = 3;
    cfg_.kf_max_dist = 3;
  }

  void PreEncodeFrameHook(::libavm_test::VideoSource *video,
                          ::libavm_test::Encoder *encoder) override {
    const bool first = !encoder_initialized_;
    AVxEncoderLrGdfThreadTest::PreEncodeFrameHook(video, encoder);
    if (first) {
      encoder->Control(AV2E_SET_TUNE_CONTENT, AVM_CONTENT_DEFAULT);
      encoder->Control(AV2E_SET_FORCE_VIDEO_MODE, 1);
      encoder->Control(AVME_SET_QP, 150);
    }
  }

  void DoSmsResetTest() {
    Synthetic1080pSmsVideoSource video;
    std::vector<size_t> size_enc_1, size_enc_4;
    std::vector<std::string> md5_enc_1, md5_enc_4;
    std::vector<std::string> md5_dec_1, md5_dec_4;
    ASSERT_NO_FATAL_FAILURE(
        EncodeWithThreads(&video, 1, &size_enc_1, &md5_enc_1, &md5_dec_1));
    ASSERT_EQ(size_enc_1.size(), Synthetic1080pSmsVideoSource::kFrames);
    ASSERT_NO_FATAL_FAILURE(
        EncodeWithThreads(&video, 4, &size_enc_4, &md5_enc_4, &md5_dec_4));
    ASSERT_EQ(size_enc_1, size_enc_4);
    ASSERT_EQ(md5_enc_1, md5_enc_4);
    ASSERT_EQ(md5_dec_1, md5_dec_4);
  }
};

TEST_P(AVxEncoderSmsResetThreadTest, EncoderResultTest) { DoSmsResetTest(); }

AV2_INSTANTIATE_TEST_SUITE(AVxEncoderSmsResetThreadTest,
                           ::testing::Values(::libavm_test::kOnePassGood),
                           ::testing::Values(6), ::testing::Values(2),
                           ::testing::Values(0), ::testing::Values(0));

// Checks multi-threaded bit-exactness across thread counts for 2-pass VBR and
// CQ modes (both tile-MT and row-MT) with full ARF/TPL lookahead.
class AVxEncoderTwoPassRcThreadTest
    : public ::libavm_test::CodecTestWith2Params<avm_rc_mode, int>,
      public ::libavm_test::EncoderTest {
 protected:
  AVxEncoderTwoPassRcThreadTest()
      : EncoderTest(GET_PARAM(0)), rc_mode_(GET_PARAM(1)),
        row_mt_(GET_PARAM(2)), encoder_initialized_(false) {}

  void SetUp() override {
    InitializeConfig();
    SetMode(::libavm_test::kTwoPassGood);
    cfg_.rc_end_usage = rc_mode_;
    cfg_.rc_target_bitrate = 250;
    cfg_.g_lag_in_frames = 16;
    cfg_.kf_mode = AVM_KF_AUTO;
  }

  void BeginPassHook(unsigned int pass) override {
    encoder_initialized_ = false;
    if (pass == 0) {
      stats_bytes_.clear();
    } else {
      size_enc_.clear();
      md5_enc_.clear();
      md5_dec_.clear();
    }
  }

  void PreEncodeFrameHook(::libavm_test::VideoSource * /*video*/,
                          ::libavm_test::Encoder *encoder) override {
    if (!encoder_initialized_) {
      encoder->Control(AVME_SET_CPUUSED, 7);
      encoder->Control(AV2E_SET_TILE_COLUMNS, 1);
      encoder->Control(AV2E_SET_ROW_MT, row_mt_);
      encoder->Control(AV2E_SET_SUPERBLOCK_SIZE,
                       static_cast<int>(AVM_SUPERBLOCK_SIZE_64X64));
      encoder->Control(AVME_SET_ENABLEAUTOALTREF, 1);
      encoder->Control(AV2E_SET_ENABLE_TPL_MODEL, 1);
      encoder->Control(AV2E_SET_DELTAQ_MODE, 1);
      if (rc_mode_ == AVM_CQ) {
        encoder->Control(AVME_SET_QP, 150);
      }
      encoder_initialized_ = true;
    }
  }

  void StatsPktHook(const avm_codec_cx_pkt_t *pkt) override {
    if (pkt->data.twopass_stats.buf != nullptr &&
        pkt->data.twopass_stats.sz > 0) {
      stats_bytes_.append(
          reinterpret_cast<const char *>(pkt->data.twopass_stats.buf),
          pkt->data.twopass_stats.sz);
    }
  }

  void FramePktHook(const avm_codec_cx_pkt_t *pkt,
                    ::libavm_test::DxDataIterator * /*dec_iter*/) override {
    if (pkt->kind != AVM_CODEC_CX_FRAME_PKT &&
        pkt->kind != AVM_CODEC_CX_FRAME_NULL_PKT) {
      return;
    }
    const bool is_non_null = (pkt->kind == AVM_CODEC_CX_FRAME_PKT);
    const size_t sz = is_non_null ? pkt->data.frame.sz : 0u;
    size_enc_.push_back(sz);
    if (is_non_null && pkt->data.frame.buf != nullptr && sz > 0) {
      ::libavm_test::MD5 md5;
      md5.Add(reinterpret_cast<const uint8_t *>(pkt->data.frame.buf), sz);
      md5_enc_.emplace_back(md5.Get());
    } else {
      md5_enc_.emplace_back("null");
    }
  }

  void DecompressedFrameHook(const avm_image_t &img,
                             avm_codec_pts_t /*pts*/) override {
    ::libavm_test::MD5 md5;
    md5.Add(&img);
    md5_dec_.emplace_back(md5.Get());
  }

  void DoTwoPassRcThreadTest() {
    ::libavm_test::YUVVideoSource video(
        "desktop1.320_180.yuv", AVM_IMG_FMT_I420, 320, 180, 30, 1, 0, 18);
    // row_mt=1 activates when threads > 1, so compare 2 vs 4 threads for
    // row_mt=1 and 1 vs 2 threads for row_mt=0.
    const int ref_threads = row_mt_ ? 2 : 1;
    const int test_threads = row_mt_ ? 4 : 2;

    cfg_.g_threads = ref_threads;
    ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
    ASSERT_FALSE(stats_bytes_.empty());
    ASSERT_EQ(md5_enc_.size(), 18u);
    const std::string ref_stats = stats_bytes_;
    const std::vector<size_t> ref_size_enc = size_enc_;
    const std::vector<std::string> ref_md5_enc = md5_enc_;
    const std::vector<std::string> ref_md5_dec = md5_dec_;

    cfg_.g_threads = test_threads;
    ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
    EXPECT_EQ(ref_stats, stats_bytes_);
    EXPECT_EQ(ref_size_enc, size_enc_);
    EXPECT_EQ(ref_md5_enc, md5_enc_);
    EXPECT_EQ(ref_md5_dec, md5_dec_);
  }

  avm_rc_mode rc_mode_;
  int row_mt_;
  bool encoder_initialized_;
  std::string stats_bytes_;
  std::vector<size_t> size_enc_;
  std::vector<std::string> md5_enc_;
  std::vector<std::string> md5_dec_;
};

TEST_P(AVxEncoderTwoPassRcThreadTest, EncoderResultTest) {
  DoTwoPassRcThreadTest();
}

AV2_INSTANTIATE_TEST_SUITE(AVxEncoderTwoPassRcThreadTest,
                           ::testing::Values(AVM_VBR, AVM_CQ),
                           ::testing::Values(0, 1));

// Test cpu_used 0, 1, 2, 4 and 6.
AV2_INSTANTIATE_TEST_SUITE(AVxEncoderThreadTestLarge,
                           ::testing::Values(::libavm_test::kTwoPassGood,
                                             ::libavm_test::kOnePassGood),
                           ::testing::Values(0, 1, 2, 4, 6),
                           ::testing::Values(1, 6), ::testing::Values(1, 6),
                           ::testing::Values(0, 1));

// Counts the calls in the int that arg2 points to.
int CountCallsHook(void *arg1, void *arg2) {
  (void)arg1;
  ++*static_cast<int *>(arg2);
  return 1;
}

int FailHook(void *arg1, void *arg2) {
  (void)arg1;
  (void)arg2;
  return 0;
}

// av2_run_workers() must run the hook once on every worker. As in
// av2_create_workers(), every worker but the first has a thread.
TEST(AV2RunWorkersTest, RunsEveryWorker) {
  const AVxWorkerInterface *const winterface = avm_get_worker_interface();
  for (int num_workers : { 1, 2, 3, 8 }) {
    std::vector<AVxWorker> workers(num_workers);
    for (AVxWorker &worker : workers) winterface->init(&worker);
    AVxBatchHub *const hub =
        avm_batch_hub_create(workers.data(), num_workers);
    ASSERT_NE(hub, nullptr);
    for (int i = 0; i < num_workers; ++i) {
      avm_batch_hub_attach(hub, &workers[i], i);
    }
    for (int i = 0; i < num_workers; ++i) {
      ASSERT_TRUE(winterface->reset(&workers[i]));
    }
    std::vector<int> calls(num_workers, 0);
    for (int iter = 0; iter < 3; ++iter) {
      EXPECT_EQ(1, av2_run_workers(workers.data(), num_workers, CountCallsHook,
                                   nullptr, calls.data(), sizeof(calls[0])));
    }
    for (int i = 0; i < num_workers; ++i) {
      EXPECT_EQ(3, calls[i])
          << "num_workers " << num_workers << " worker " << i;
    }
    // Rapid variable-width batches exercise publication generation reuse.
    for (int width = 1; width <= num_workers; ++width) {
      std::fill(calls.begin(), calls.end(), 0);
      const uint64_t mask = width >= 64 ? ~0ull : ((1ull << width) - 1ull);
      EXPECT_EQ(1, avm_worker_batch_run(
                       workers.data(), num_workers, CountCallsHook, nullptr, 0,
                       calls.data(), sizeof(calls[0]), mask, 0));
      for (int i = 0; i < num_workers; ++i) {
        EXPECT_EQ(((mask >> i) & 1ull) ? 1 : 0, calls[i]);
      }
    }
    // Failing hooks populate the error bitmap and are cleared on sync.
    EXPECT_EQ(0, av2_run_workers(workers.data(), num_workers, FailHook, nullptr,
                                 nullptr, 0));
    for (int i = 0; i < num_workers; ++i) {
      EXPECT_EQ(0, workers[i].had_error)
          << "num_workers " << num_workers << " worker " << i;
    }
    for (AVxWorker &worker : workers) winterface->end(&worker);
    avm_batch_hub_destroy(hub);
  }
}

//------------------------------------------------------------------------------
// Worker runtime tests (R1-R10).

struct BatchLaneArg {
  int count;
  int fail;
  int lane;
  uint64_t start_ns;
};

int BatchLaneHook(void *arg1, void *arg2) {
  (void)arg2;
  BatchLaneArg *const arg = static_cast<BatchLaneArg *>(arg1);
  arg->start_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count();
  ++arg->count;
  return !arg->fail;
}

struct HubFixture {
  std::vector<AVxWorker> workers;
  AVxBatchHub *hub = nullptr;
  const AVxWorkerInterface *winterface = nullptr;

  explicit HubFixture(int n) : workers(n) {
    winterface = avm_get_worker_interface();
    for (AVxWorker &w : workers) winterface->init(&w);
    hub = avm_batch_hub_create(workers.data(), n);
    EXPECT_NE(hub, nullptr);
    if (hub == nullptr) return;
    for (int i = 0; i < n; ++i) {
      avm_batch_hub_attach(hub, &workers[i], i);
      EXPECT_TRUE(winterface->reset(&workers[i]));
    }
  }
  ~HubFixture() {
    for (AVxWorker &w : workers) winterface->end(&w);
    avm_batch_hub_destroy(hub);
  }
};

TEST(AVxWorkerBatchTest, RapidVariableWidthBatchesAndErrors) {
  const int n = 12;
  HubFixture f(n);
  std::vector<BatchLaneArg> args(n);
  for (int iter = 0; iter < 40; ++iter) {
    const int width = 1 + (iter % n);
    for (int i = 0; i < n; ++i) {
      args[i].count = 0;
      args[i].fail = 0;
      args[i].lane = i;
      args[i].start_ns = 0;
    }
    uint64_t mask = width >= 64 ? ~0ull : ((1ull << width) - 1ull);
    // Exercise both full and sparse eligible lane sets.
    if (iter % 3 == 1 && width > 2) mask &= ~(1ull << (width - 1));
    const int ok = avm_batch_hub_run(
        f.hub, n, BatchLaneHook, args.data(), sizeof(BatchLaneArg), nullptr, 0,
        mask, 0);
    EXPECT_EQ(1, ok);
    for (int i = 0; i < n; ++i) {
      const int expect = ((mask >> i) & 1ull) ? 1 : 0;
      EXPECT_EQ(expect, args[i].count) << "iter " << iter << " lane " << i;
    }
  }
  // Failing hook sets the error bitmap and does not poison later batches.
  for (int i = 0; i < n; ++i) {
    args[i].count = 0;
    args[i].fail = (i == 5) ? 1 : 0;
  }
  EXPECT_EQ(0, avm_batch_hub_run(f.hub, n, BatchLaneHook, args.data(),
                                 sizeof(BatchLaneArg), nullptr, 0, ~0ull, 0));
  EXPECT_EQ(1, args[5].count);
  for (int i = 0; i < n; ++i) args[i].fail = 0;
  EXPECT_EQ(1, avm_batch_hub_run(f.hub, n, BatchLaneHook, args.data(),
                                 sizeof(BatchLaneArg), nullptr, 0, ~0ull, 0));
  for (int i = 0; i < n; ++i) EXPECT_EQ(2, args[i].count);
}

struct TaskGroupTestArg {
  AVxTaskGroup *group;
  std::atomic<int> *total;
  std::atomic<int> *max_depth;
  int depth;
  int children;
  int fail;
};

static int TaskGroupTestFn(void *arg) {
  TaskGroupTestArg *const a = static_cast<TaskGroupTestArg *>(arg);
  ++*a->total;
  const int depth = avm_task_group_depth();
  int prev = a->max_depth->load();
  while (prev < depth && !a->max_depth->compare_exchange_weak(prev, depth)) {
  }
  if (avm_task_group_scratch_slot() < 0) return 0;
  if (a->children > 0 && a->depth < 3) {
    TaskGroupTestArg child_args[4];
    void *child_ptrs[4];
    for (int i = 0; i < a->children && i < 4; ++i) {
      child_args[i] = { a->group, a->total, a->max_depth, a->depth + 1, 0,
                        a->fail && i == 1 ? 1 : 0 };
      child_ptrs[i] = &child_args[i];
    }
    const int n = a->children < 4 ? a->children : 4;
    if (!avm_task_group_run(a->group, TaskGroupTestFn, child_ptrs, n, nullptr,
                            0))
      return 0;
  }
  return !a->fail;
}

TEST(AVxWorkerBatchTest, AdaptiveTaskGroupNestedFanOut) {
  AVxTaskGroup *const group = avm_task_group_create(64);
  ASSERT_NE(group, nullptr);
  std::atomic<int> total(0);
  std::atomic<int> max_depth(0);

  for (int lanes : { 0, 1, 2, 4, 8 }) {
    std::vector<AVxWorker> workers;
    AVxBatchHub *hub = nullptr;
    const AVxWorkerInterface *wi = avm_get_worker_interface();
    if (lanes > 1) {
      workers.resize(lanes);
      for (AVxWorker &w : workers) wi->init(&w);
      hub = avm_batch_hub_create(workers.data(), lanes);
      ASSERT_NE(hub, nullptr);
      for (int i = 0; i < lanes; ++i) {
        avm_batch_hub_attach(hub, &workers[i], i);
        ASSERT_TRUE(wi->reset(&workers[i]));
      }
    }
    TaskGroupTestArg top[6];
    void *ptrs[6];
    total = 0;
    max_depth = 0;
    for (int i = 0; i < 6; ++i) {
      top[i] = { group, &total, &max_depth, 0, (i == 0) ? 3 : 0, 0 };
      ptrs[i] = &top[i];
    }
    EXPECT_EQ(1, avm_task_group_run(group, TaskGroupTestFn, ptrs, 6,
                                    lanes > 1 ? workers.data() : nullptr,
                                    lanes));
    EXPECT_GT(total.load(), 6);
    EXPECT_GE(max_depth.load(), 1);
    for (AVxWorker &w : workers) wi->end(&w);
    if (hub) avm_batch_hub_destroy(hub);
  }

  // Bounded injection overflow and failure propagation.
  std::atomic<int> big_total(0);
  std::vector<TaskGroupTestArg> big(200);
  std::vector<void *> big_ptrs(200);
  for (int i = 0; i < 200; ++i) {
    big[i] = { group, &big_total, &max_depth, 0, 0, i == 17 ? 1 : 0 };
    big_ptrs[i] = &big[i];
  }
  EXPECT_EQ(0, avm_task_group_run(group, TaskGroupTestFn, big_ptrs.data(),
                                  200, nullptr, 0));
  EXPECT_EQ(200, big_total.load());
  avm_task_group_destroy(group);
}

TEST(AVxWorkerLfmtLeaseTest, TransactionalScarceLeases) {
  const int saved_budget = avm_get_thread_budget();
  avm_set_thread_budget(4);
  const int cap = avm_worker_lfmt_reserve_team(64);
  EXPECT_GE(cap, 0);
  // All capacity is reserved: a new team gets zero auxiliaries and executes
  // caller-only.
  avm_worker_lfmt_team_begin(4);
  EXPECT_EQ(0, avm_worker_lfmt_team_granted());
  EXPECT_EQ(1, avm_worker_lfmt_team_width());
  AVxWorker inline_worker;
  avm_get_worker_interface()->init(&inline_worker);
  int calls = 0;
  inline_worker.hook = [](void *a, void *b) -> int {
    (void)b;
    ++*static_cast<int *>(a);
    return 1;
  };
  inline_worker.data1 = &calls;
  inline_worker.data2 = nullptr;
  avm_worker_launch_lfmt(&inline_worker);
  EXPECT_EQ(1, calls);
  avm_worker_lfmt_team_end();
  avm_worker_lfmt_release_team(cap);
  EXPECT_EQ(0, avm_worker_lfmt_active_leases());

  // Concurrent reservers share the budget and leave no residual leases.
  std::atomic<int> granted_sum(0);
  std::atomic<int> barrier(0);
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&]() {
      avm_worker_lfmt_team_begin(2);
      const int g = avm_worker_lfmt_team_granted();
      granted_sum.fetch_add(g);
      barrier.fetch_add(1);
      while (barrier.load() < 4) {
      }
      avm_worker_lfmt_team_end();
    });
  }
  for (std::thread &t : threads) t.join();
  EXPECT_LE(granted_sum.load(), cap);
  EXPECT_EQ(0, avm_worker_lfmt_active_leases());
  avm_set_thread_budget(saved_budget);
}

TEST(AVxWorkerWaitTest, FallbackBackendsAndInjection) {
  const AVxWorkerInterface *const wi = avm_get_worker_interface();
  const char *envs[] = { "AV2_THREAD_COMPLETION_FALLBACK",
                         "AV2_THREAD_CMD_FALLBACK",
                         "AV2_THREAD_ADDR_WAIT_ENOSYS" };
  for (const char *env : envs) {
    setenv(env, "1", 1);
    std::vector<AVxWorker> workers(4);
    for (AVxWorker &w : workers) wi->init(&w);
    for (int i = 1; i < 4; ++i) ASSERT_TRUE(wi->reset(&workers[i]));
    std::atomic<int> counter(0);
    for (int iter = 0; iter < 30; ++iter) {
      for (AVxWorker &w : workers) {
        w.hook = [](void *a, void *b) -> int {
          (void)b;
          static_cast<std::atomic<int> *>(a)->fetch_add(1);
          return 1;
        };
        w.data1 = &counter;
        w.data2 = nullptr;
        w.had_error = 0;
      }
      ASSERT_EQ(1, av2_run_workers(workers.data(), 4, workers[0].hook,
                                   &counter, nullptr, 0));
    }
    EXPECT_GT(counter.load(), 0);
    for (AVxWorker &w : workers) wi->end(&w);
    unsetenv(env);
  }
}

TEST(AVxWorkerTopologyTest, SnapshotBudgetAndTrace) {
  const AVxTopologyInfo *const topo = avm_thread_topology();
  ASSERT_NE(topo, nullptr);
  EXPECT_GE(topo->logical_cpus, 1);
  EXPECT_GE(topo->physical_cores, 1);
  EXPECT_GE(topo->performance_cores, 1);
  EXPECT_GE(topo->effective_cpus, 1);
  EXPECT_GE(topo->numa_nodes, 1);
  const int saved_budget = avm_get_thread_budget();
  avm_set_thread_budget(3);
  EXPECT_EQ(3, avm_get_thread_budget());
  EXPECT_LE(avm_auto_worker_count(1), 3);
  avm_set_thread_budget(saved_budget);
  avm_thread_trace_enable(1);
  EXPECT_EQ(1, avm_thread_trace_enabled());
  avm_thread_trace_set_context(7, 123);
  avm_thread_trace_event(1, 42);
  avm_thread_trace_report("/dev/null");
  avm_thread_stats_reset();
  AVxThreadStats stats;
  avm_thread_stats_get(&stats);
  EXPECT_EQ(0u, stats.launches);
  avm_thread_trace_enable(0);
  EXPECT_EQ(0, avm_thread_trace_enabled());
}

TEST(AVxWorkerRuntimeBenchmark, Sweep) {
  if (getenv("AV2_THREAD_BENCH") == NULL) {
    GTEST_SKIP() << "set AV2_THREAD_BENCH=1 to run worker runtime sweeps";
    return;
  }
  const int iters = getenv("AV2_THREAD_BENCH_ITERS")
                        ? atoi(getenv("AV2_THREAD_BENCH_ITERS"))
                        : 20;
  const int widths[] = { 1, 2, 4, 8 };
  for (int width : widths) {
    if (width > MAX_NUM_THREADS) continue;
    HubFixture f(width);
    std::vector<BatchLaneArg> args(width);
    std::vector<uint64_t> lat_ns;
    auto batch_hook = [](void *a, void *b) -> int {
      (void)b;
      BatchLaneArg *const arg = static_cast<BatchLaneArg *>(a);
      volatile int sink = 0;
      for (int k = 0; k < 4000; ++k) sink += k ^ arg->lane;
      (void)sink;
      ++arg->count;
      return 1;
    };
    for (int r = 0; r < iters; ++r) {
      for (int i = 0; i < width; ++i) {
        args[i].count = 0;
        args[i].fail = 0;
        args[i].lane = i;
      }
      const auto t0 = std::chrono::steady_clock::now();
      EXPECT_EQ(1, avm_batch_hub_run(
                       f.hub, width, batch_hook, args.data(),
                       sizeof(BatchLaneArg), nullptr, 0,
                       width >= 64 ? ~0ull : ((1ull << width) - 1ull), 0));
      const auto t1 = std::chrono::steady_clock::now();
      lat_ns.push_back(
          (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 -
                                                                        t0)
              .count());
    }
    std::sort(lat_ns.begin(), lat_ns.end());
    const uint64_t p95 = lat_ns[(lat_ns.size() * 95) / 100];
    fprintf(stderr, "thread_bench width=%d iters=%d p95_ns=%llu\n", width,
            iters, (unsigned long long)p95);
  }
  avm_thread_trace_flush_env();
}

}  // namespace
