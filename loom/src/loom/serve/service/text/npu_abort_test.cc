// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Tests for async XDNA2 NPU prefill offload driver, non-blocking submit_epoch,
// recoverable per-request abort at all 3 fault points, required-mode HTTP 503
// request-scoped rejection, auto-mode unhealthy GPU fallback, and unretirable
// device loss fatal shutdown preserving parameter residency pins.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"
#include "loom/runtime/npu/xdna_offload.h"
#include "loom/runtime/parameter/residency.h"
#include "loom/serve/service/text/epoch.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/npu_driver.h"
#include "loom/serve/service/text/service.h"
#include "loom/serve/service/text/service_test_fixture.h"

namespace loom_serve::testing::text {
namespace {

namespace fs = std::filesystem;

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    const char* old = std::getenv(name);
    if (old != nullptr) {
      had_old_ = true;
      old_value_ = old;
    }
    if (value != nullptr) {
      setenv(name_.c_str(), value, 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ~ScopedEnv() {
    if (had_old_) {
      setenv(name_.c_str(), old_value_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_old_ = false;
  std::string old_value_;
};

std::string Sha256Hex(const uint8_t* data, size_t len) {
  static constexpr uint32_t kK[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
      0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
      0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
      0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
      0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
      0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
      0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
      0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
      0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
  };
  uint32_t h[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); };
  auto process = [&](const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
             (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = hh + s1 + ch + kK[i] + w[i];
      uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = s0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  };
  size_t off = 0;
  while (off + 64 <= len) {
    process(data + off);
    off += 64;
  }
  uint8_t tail[128] = {};
  size_t rem = len - off;
  if (rem > 0) std::memcpy(tail, data + off, rem);
  tail[rem] = 0x80u;
  size_t pad_blocks = (rem >= 56) ? 2 : 1;
  uint64_t bit_len = uint64_t(len) * 8u;
  for (int i = 0; i < 8; ++i) {
    tail[pad_blocks * 64 - 1 - i] = uint8_t((bit_len >> (i * 8)) & 0xFFu);
  }
  for (size_t b = 0; b < pad_blocks; ++b) process(tail + b * 64);
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (int i = 0; i < 8; ++i) oss << std::setw(8) << h[i];
  return oss.str();
}

std::string WriteMockSidecar(const fs::path& dir, uint32_t num_layers = 4) {
  fs::create_directories(dir);
  const fs::path manifest_path = dir / "npu-prefill-manifest.json";
  const fs::path weights_path = dir / "npu-prefill-bfp16.bin";

  std::vector<uint8_t> weights;
  struct Entry {
    uint32_t layer;
    std::string op;
    std::string subop;
    size_t offset;
    size_t byte_len;
    size_t rows;
    size_t cols;
    std::string dtype;
    bool rotated;
  };
  std::vector<Entry> entries;
  auto add = [&](uint32_t layer, const char* op, const char* subop, size_t rows,
                 size_t cols, const char* dtype, bool rotated) {
    size_t pad = (256 - (weights.size() % 256)) % 256;
    weights.insert(weights.end(), pad, 0u);
    size_t off = weights.size();
    size_t bytes = (std::strcmp(dtype, "bfp16ebs8") == 0)
                       ? rows * (cols / 8) * 9
                       : rows * cols * 2;
    weights.resize(off + bytes, 0u);
    if (std::strcmp(dtype, "bfp16ebs8") == 0) {
      for (size_t b = 0; b < rows * (cols / 8); ++b) {
        weights[off + b * 9] = 127u;
        weights[off + b * 9 + 1] = 1u;
      }
    }
    entries.push_back(
        {layer, op, subop, off, bytes, rows, cols, dtype, rotated});
  };
  for (uint32_t layer = 0; layer < num_layers; ++layer) {
    if ((layer % 4) != 3) {
      add(layer, "gdn_z", "", 256, 2048, "bfp16ebs8", true);
      add(layer, "gdn_out_hi", "", 256, 4096, "bfp16ebs8", true);
    } else {
      add(layer, "qsa_q_hi", "", 512, 2048, "bfp16ebs8", true);
      add(layer, "qsa_out_hi", "", 256, 4096, "bf16", true);
    }
    add(layer, "shared_ffn", "gate", 512, 2048, "bfp16ebs8", false);
    add(layer, "shared_ffn", "up", 512, 2048, "bfp16ebs8", false);
    add(layer, "shared_ffn", "down", 2048, 512, "bfp16ebs8", false);
  }
  const std::string sha = Sha256Hex(weights.data(), weights.size());
  {
    std::ofstream wf(weights_path, std::ios::binary);
    wf.write(reinterpret_cast<const char*>(weights.data()),
             static_cast<std::streamsize>(weights.size()));
  }
  std::ostringstream mf;
  mf << "{\n"
     << "  \"schema_version\": 1,\n"
     << "  \"model_format\": \"qwen4-35b-a3b-masterclass-v6.1\",\n"
     << "  \"weights_file\": \"npu-prefill-bfp16.bin\",\n"
     << "  \"weights_byte_len\": " << weights.size() << ",\n"
     << "  \"source_gguf\": \"mock.gguf\",\n"
     << "  \"source_gguf_sha256\": \"" << std::string(64, '0') << "\",\n"
     << "  \"weights_sha256\": \"" << sha << "\",\n"
     << "  \"bfp_rounding\": \"conv_even\",\n"
     << "  \"weight_layout\": \"row_major_nk\",\n"
     << "  \"num_layers\": " << num_layers << ",\n"
     << "  \"split_config\": {\n"
     << "    \"gdn_z\": 256,\n"
     << "    \"gdn_out_hi\": 256,\n"
     << "    \"qsa_q_hi\": 512,\n"
     << "    \"qsa_out_hi\": 256,\n"
     << "    \"shared_ffn\": 512,\n"
     << "    \"dtypes\": {\n"
     << "      \"gdn_z\": \"bfp16ebs8\",\n"
     << "      \"gdn_out_hi\": \"bfp16ebs8\",\n"
     << "      \"qsa_q_hi\": \"bfp16ebs8\",\n"
     << "      \"qsa_out_hi\": \"bf16\",\n"
     << "      \"shared_ffn\": \"bfp16ebs8\"\n"
     << "    }\n"
     << "  },\n"
     << "  \"entries\": [\n";
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    mf << "    {\"layer\":" << e.layer << ",\"op\":\"" << e.op
       << "\",\"subop\":\"" << e.subop
       << "\",\"source_tensor\":\"mock\",\"row_start\":0,\"row_end\":"
       << e.rows << ",\"offset\":" << e.offset
       << ",\"byte_len\":" << e.byte_len << ",\"rows\":" << e.rows
       << ",\"cols\":" << e.cols << ",\"dtype\":\"" << e.dtype
       << "\",\"rotated_source\":" << (e.rotated ? "true" : "false") << "}"
       << (i + 1 < entries.size() ? "," : "") << "\n";
  }
  mf << "  ]\n}\n";
  {
    std::ofstream out(manifest_path);
    out << mf.str();
  }
  return manifest_path.string();
}

std::string NonStreamingRequest(const std::string& messages, size_t limit = 2) {
  return "{\"model\":\"fixture-text\",\"stream\":false,\"max_tokens\":" +
         std::to_string(limit) + ",\"messages\":[" + messages + "]}";
}

uint64_t ParseMetricCounter(const std::string& metrics,
                            const std::string& field) {
  const std::string needle = "field=\"" + field + "\"";
  const size_t pos = metrics.find(needle);
  if (pos == std::string::npos) return UINT64_MAX;
  const size_t close = metrics.find("} ", pos);
  if (close == std::string::npos) return UINT64_MAX;
  return std::strtoull(metrics.c_str() + close + 2, nullptr, 10);
}

class NpuAbortServiceTest : public SourceTextServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto opts = SourceTextServiceTest::ServiceOptions();
    opts.row_count = 4;
    opts.chunk_size = 8;
    opts.prefix_cache_capacity = 2;
    return opts;
  }

  void SetUp() override {
    SourceTextServiceTest::SetUp();
    sidecar_dir_ = fs::path(iree::testing::MakeTempFilePath("npu_abort", ""))
                       .string() +
                   "_dir";
    manifest_path_ = WriteMockSidecar(sidecar_dir_);
  }

  void TearDown() override {
    SourceTextServiceTest::TearDown();
    std::error_code ec;
    fs::remove_all(sidecar_dir_, ec);
  }

  void AllocateModel() {
    ASSERT_EQ(model_, nullptr);
    const auto opts = ModelOptions();
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, storage_owner_, &opts, host_allocator_, &model_));
  }

  void RunRecoverableFaultScenario(loom_npu_fault_point_t point) {
    ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
    ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
    ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
    ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");
    ScopedEnv fault_env("LOOM_NPU_FAULT_INJECT", nullptr);

    AllocateModel();
    ASSERT_TRUE(loom_serve_text_model_npu_is_healthy(model_));
    loom_serve_text_model_npu_inject_fault_for_test(
        model_, point, LOOM_NPU_FAULT_KIND_RECOVERABLE_XRT, /*delay_ms=*/0);

    Start(/*chunk_size=*/8);

    // Send Request A (eligible lone prefill >= 4 tokens, triggers recoverable
    // fault) and independent Request B (short prompt < 4 tokens, runs on GPU).
    const std::string prompt_a = "abxabbxaxabx";
    const std::string prompt_b = "ab";
    const int client_a =
        Send(NonStreamingRequest(Message("user", prompt_a), 2));
    const std::string resp_a = Read(client_a);
    // Request A fails cleanly with HTTP 503 (never hangs, never crashes,
    // service stays alive).
    EXPECT_EQ(resp_a.find("HTTP/1.1 503"), 0u) << resp_a;

    // NPU was poisoned by drain_and_poison; service is STILL alive!
    EXPECT_FALSE(loom_serve_text_model_npu_is_healthy(model_));

    // Independent Request B finishes cleanly with HTTP 200 and exact output.
    const std::string resp_b =
        Read(Send(Request(Message("user", prompt_b), 2)));
    EXPECT_EQ(Content(resp_b), Oracle::Complete(prompt_b, 2));

    // Request C uses the exact same prompt as failed Request A, reusing the
    // freed row slot. Partial prefix from Request A must NOT be reusable
    // (cached_tokens == 0), and Request C must finish cleanly via auto GPU
    // fallback!
    const std::string resp_c =
        Read(Send(Request(Message("user", prompt_a), 2)));
    EXPECT_EQ(Content(resp_c), Oracle::Complete(prompt_a, 2));
    EXPECT_NE(resp_c.find("\"cached_tokens\":0"), std::string::npos) << resp_c;

    // Verify metrics endpoint still healthy and recorded unhealthy fallback.
    const std::string metrics = Read(Send("", "", "/metrics", "GET"));
    EXPECT_EQ(metrics.find("HTTP/1.1 200"), 0u) << metrics;
    EXPECT_GE(ParseMetricCounter(metrics, "npu_bypass_unhealthy_epochs"), 1u)
        << metrics;

    // Verify residency pin_count returned to 0 once all requests retired.
    loom_serve_http_server_request_stop(server_);
    IREE_EXPECT_OK(http_.Join());
    EXPECT_EQ(
        loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
            .pin_count,
        0u);
  }

  fs::path sidecar_dir_;
  std::string manifest_path_;
};

TEST_F(NpuAbortServiceTest, SubmitEpochNeverBlocksAndCompletesAsyncWithMetrics) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  ASSERT_TRUE(loom_serve_text_model_npu_is_healthy(model_));

  // Inject a 60ms delay into the async NPU driver worker to verify
  // loom_serve_text_model_submit_epoch() returns immediately (zero host waits).
  loom_serve_text_model_npu_inject_fault_for_test(
      model_, LOOM_NPU_FAULT_POINT_NONE, LOOM_NPU_FAULT_KIND_NONE,
      /*delay_ms=*/60);

  const int32_t tokens[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const loom_serve_text_span_t span = {
      .row_index = 0,
      .token_count = IREE_ARRAYSIZE(tokens),
      .token_ids = tokens,
      .flags = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
  };
  loom_runtime_execution_frontier_t frontier = {};
  const auto t0 = std::chrono::steady_clock::now();
  IREE_ASSERT_OK(loom_serve_text_model_submit_epoch(
      model_, 1, &span, nullptr, nullptr, nullptr, &frontier));
  const auto submit_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
  EXPECT_LT(submit_ms, 30) << "submit_epoch blocked for " << submit_ms << " ms";
  EXPECT_TRUE(loom_serve_text_model_npu_epoch_active(model_));

  // Await completion frontier and verify normal completion releases pin.
  iree_hal_semaphore_list_t wait_list = {
      .count = 1,
      .semaphores = &frontier.semaphores[0],
      .payload_values = &frontier.values[0],
  };
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      wait_list, iree_make_timeout_ms(5000), IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_EQ(loom_serve_text_model_npu_epoch_outcome(model_),
            LOOM_NPU_OUTCOME_OK);
  uint64_t op_tokens[LOOM_NPU_OP_COUNT] = {};
  loom_serve_text_model_npu_take_op_tokens(model_, op_tokens);
  EXPECT_GT(op_tokens[LOOM_NPU_OP_GDN_Z], 0u);
  EXPECT_GT(op_tokens[LOOM_NPU_OP_GDN_OUT_HI], 0u);
  EXPECT_GT(op_tokens[LOOM_NPU_OP_QSA_Q_HI], 0u);
  EXPECT_GT(op_tokens[LOOM_NPU_OP_QSA_OUT_HI], 0u);
  EXPECT_GT(op_tokens[LOOM_NPU_OP_SHARED_FFN], 0u);

  loom_serve_text_result_t result = {};
  IREE_ASSERT_OK(loom_serve_text_model_complete_epoch(model_, &result));
  EXPECT_EQ(result.known_count, IREE_ARRAYSIZE(tokens));
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);
  loom_serve_text_row_reset_retired(loom_serve_text_model_row(model_, 0));

  // Clear delay and verify end-to-end HTTP /metrics reports per-op offloaded
  // tokens alongside eligible epochs/tokens.
  loom_serve_text_model_npu_inject_fault_for_test(
      model_, LOOM_NPU_FAULT_POINT_NONE, LOOM_NPU_FAULT_KIND_NONE, 0);
  Start(/*chunk_size=*/4);
  const std::string prompt = "abxabbxaxa";
  const std::string resp = Read(Send(Request(Message("user", prompt), 2)));
  EXPECT_EQ(Content(resp), Oracle::Complete(prompt, 2));
  const std::string metrics = Read(Send("", "", "/metrics", "GET"));
  EXPECT_EQ(ParseMetricCounter(metrics, "npu_eligible_epochs"), 2u) << metrics;
  EXPECT_EQ(ParseMetricCounter(metrics, "npu_eligible_tokens"), 8u) << metrics;
  EXPECT_GT(ParseMetricCounter(metrics, "npu_offloaded_gdn_z_tokens"), 0u)
      << metrics;
  EXPECT_GT(ParseMetricCounter(metrics, "npu_offloaded_gdn_out_hi_tokens"), 0u)
      << metrics;
  EXPECT_GT(ParseMetricCounter(metrics, "npu_offloaded_qsa_q_hi_tokens"), 0u)
      << metrics;
  EXPECT_GT(ParseMetricCounter(metrics, "npu_offloaded_qsa_out_hi_tokens"), 0u)
      << metrics;
  EXPECT_GT(ParseMetricCounter(metrics, "npu_offloaded_shared_ffn_tokens"), 0u)
      << metrics;
}

TEST_F(NpuAbortServiceTest, RecoverableFaultAfterKvAppendAbortsOnlyAffectedRequest) {
  RunRecoverableFaultScenario(LOOM_NPU_FAULT_POINT_AFTER_KV_APPEND);
}

TEST_F(NpuAbortServiceTest,
       RecoverableFaultAfterGdnMutationAbortsOnlyAffectedRequest) {
  RunRecoverableFaultScenario(LOOM_NPU_FAULT_POINT_AFTER_GDN_MUTATION);
}

TEST_F(NpuAbortServiceTest, RecoverableFaultAtFinalJoinAbortsOnlyAffectedRequest) {
  RunRecoverableFaultScenario(LOOM_NPU_FAULT_POINT_AT_FINAL_JOIN);
}

TEST_F(NpuAbortServiceTest,
       ModelAbortEpochReleasesInvocationPinExactlyOnceOnRecoverableFault) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  loom_serve_text_model_npu_inject_fault_for_test(
      model_, LOOM_NPU_FAULT_POINT_AFTER_GDN_MUTATION,
      LOOM_NPU_FAULT_KIND_RECOVERABLE_TIMEOUT, 0);

  loom_serve_text_row_t* row = loom_serve_text_model_row(model_, 0);
  const int32_t tokens[] = {1, 2, 3, 4, 5, 6};
  const loom_serve_text_span_t span = {
      .row_index = 0,
      .token_count = IREE_ARRAYSIZE(tokens),
      .token_ids = tokens,
      .flags = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
  };
  loom_runtime_execution_frontier_t frontier = {};
  IREE_ASSERT_OK(loom_serve_text_model_submit_epoch(
      model_, 1, &span, nullptr, nullptr, nullptr, &frontier));
  // Invocation pin is held while in flight.
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      1u);

  iree_hal_semaphore_list_t wait_list = {
      .count = 1,
      .semaphores = &frontier.semaphores[0],
      .payload_values = &frontier.values[0],
  };
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      wait_list, iree_make_timeout_ms(5000), IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_EQ(loom_serve_text_model_npu_epoch_outcome(model_),
            LOOM_NPU_OUTCOME_RECOVERABLE_FAULT);

  // Abort releases the invocation pin exactly once and resets row cleanly.
  bool retired = false;
  IREE_ASSERT_OK(loom_serve_text_model_abort_epoch(model_, &retired));
  EXPECT_TRUE(retired);
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);
  EXPECT_EQ(loom_serve_text_row_position(row), 0u);
  EXPECT_FALSE(loom_serve_text_model_npu_is_healthy(model_));

  // Subsequent epoch on the exact same row falls back to GPU and completes OK.
  IREE_ASSERT_OK(loom_serve_text_model_submit_epoch(
      model_, 1, &span, nullptr, nullptr, nullptr, &frontier));
  iree_hal_semaphore_list_t gpu_wait = {
      .count = 2,
      .semaphores = frontier.semaphores,
      .payload_values = frontier.values,
  };
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      gpu_wait, iree_make_timeout_ms(5000), IREE_ASYNC_WAIT_FLAG_NONE));
  loom_serve_text_result_t result = {};
  IREE_ASSERT_OK(loom_serve_text_model_complete_epoch(model_, &result));
  EXPECT_EQ(result.known_count, IREE_ARRAYSIZE(tokens));
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);
}

TEST_F(NpuAbortServiceTest, RequiredModeUnhealthyRejectsAtRequestScopeWithHttp503) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "required");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  ASSERT_TRUE(loom_serve_text_model_npu_is_healthy(model_));
  Start(/*chunk_size=*/8);

  // Poison NPU post-startup to simulate post-fault unhealthy state.
  loom_npu_ctx_t* ctx = loom_serve_text_model_npu_ctx_for_test(model_);
  ASSERT_NE(ctx, nullptr);
  ASSERT_TRUE(loom_npu_drain_and_poison(ctx));
  ASSERT_FALSE(loom_serve_text_model_npu_is_healthy(model_));

  // Eligible prefill under LOOM_NPU_OFFLOAD=required MUST be rejected at
  // request scope with HTTP 503 WITHOUT stopping the service or looping in
  // service.c memory-wait retry.
  const std::string resp_503 =
      Read(Send(NonStreamingRequest(Message("user", "abxabbxaxa"), 2)));
  EXPECT_EQ(resp_503.find("HTTP/1.1 503"), 0u) << resp_503;

  // Service is STILL alive: short request (< min_tokens) bypasses NPU cleanly
  // and returns HTTP 200!
  const std::string resp_ok = Read(Send(Request(Message("user", "ab"), 2)));
  EXPECT_EQ(Content(resp_ok), Oracle::Complete("ab", 2));

  const std::string metrics = Read(Send("", "", "/metrics", "GET"));
  EXPECT_GE(ParseMetricCounter(metrics, "npu_bypass_unhealthy_epochs"), 1u)
      << metrics;

  loom_serve_http_server_request_stop(server_);
  IREE_EXPECT_OK(http_.Join());
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);
}

TEST_F(NpuAbortServiceTest, AutoModeUnhealthyFallsBackTransparentlyToGpu) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  loom_npu_ctx_t* ctx = loom_serve_text_model_npu_ctx_for_test(model_);
  ASSERT_NE(ctx, nullptr);
  ASSERT_TRUE(loom_npu_drain_and_poison(ctx));
  ASSERT_FALSE(loom_serve_text_model_npu_is_healthy(model_));

  Start(/*chunk_size=*/4);
  const std::string prompt = "abxabbxaxa";
  const std::string resp = Read(Send(Request(Message("user", prompt), 2)));
  EXPECT_EQ(Content(resp), Oracle::Complete(prompt, 2));

  const std::string metrics = Read(Send("", "", "/metrics", "GET"));
  EXPECT_EQ(ParseMetricCounter(metrics, "npu_eligible_epochs"), 0u) << metrics;
  EXPECT_EQ(ParseMetricCounter(metrics, "npu_bypass_unhealthy_epochs"), 2u)
      << metrics;
  EXPECT_EQ(ParseMetricCounter(metrics, "npu_bypass_unhealthy_tokens"), 8u)
      << metrics;
}

TEST_F(NpuAbortServiceTest,
       UnretirableNpuLossDoesNotReleasePinAndEntersFatalShutdown) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  loom_serve_text_model_npu_inject_fault_for_test(
      model_, LOOM_NPU_FAULT_POINT_AFTER_KV_APPEND,
      LOOM_NPU_FAULT_KIND_UNRETIRABLE_NPU, 0);

  const int32_t tokens[] = {1, 2, 3, 4, 5, 6};
  const loom_serve_text_span_t span = {
      .row_index = 0,
      .token_count = IREE_ARRAYSIZE(tokens),
      .token_ids = tokens,
      .flags = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
  };
  loom_runtime_execution_frontier_t frontier = {};
  IREE_ASSERT_OK(loom_serve_text_model_submit_epoch(
      model_, 1, &span, nullptr, nullptr, nullptr, &frontier));

  // Unretirable device loss MUST fail the frontier semaphore.
  iree_hal_semaphore_list_t wait_list = {
      .count = 1,
      .semaphores = &frontier.semaphores[0],
      .payload_values = &frontier.values[0],
  };
  iree_status_t wait_status = iree_hal_semaphore_list_wait(
      wait_list, iree_make_timeout_ms(5000), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_FALSE(iree_status_is_ok(wait_status));
  iree_status_free(wait_status);

  EXPECT_EQ(loom_serve_text_model_npu_epoch_outcome(model_),
            LOOM_NPU_OUTCOME_FATAL_UNRETIRABLE);

  // Calling abort_epoch MUST report retired=false and MUST NOT release pin.
  bool retired = true;
  iree_status_t abort_status =
      loom_serve_text_model_abort_epoch(model_, &retired);
  EXPECT_FALSE(iree_status_is_ok(abort_status));
  iree_status_free(abort_status);
  EXPECT_FALSE(retired);
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      1u);
}

TEST_F(NpuAbortServiceTest,
       UnretirableGpuFenceFailureDoesNotReleasePinAndStopsService) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  loom_serve_text_model_npu_inject_fault_for_test(
      model_, LOOM_NPU_FAULT_POINT_AFTER_GDN_MUTATION,
      LOOM_NPU_FAULT_KIND_UNRETIRABLE_GPU, 0);

  // Start service and send eligible prefill; unretirable GPU fence loss fails
  // the completion frontier, causing service to stop fatally without releasing
  // the invocation pin prematurely.
  Start(/*chunk_size=*/8);
  const int client = Send(NonStreamingRequest(Message("user", "abxabbxaxa"), 2));
  const std::string resp = Read(client, /*allow_empty=*/true);
  EXPECT_NE(resp.find("HTTP/1.1 200"), 0u) << resp;

  // Service router must exit with a terminal non-OK status (fatal shutdown).
  loom_serve_http_server_request_stop(server_);
  iree_status_t router_status = http_.Join();
  EXPECT_FALSE(iree_status_is_ok(router_status));
  iree_status_free(router_status);
  // Invocation pin preserved for outer model destruction (TearDown frees model).
  EXPECT_GE(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      1u);
}

TEST_F(NpuAbortServiceTest, RequiredModeMissingManifestFailsStartupCleanly) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "required");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", nullptr);
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  const auto opts = ModelOptions();
  loom_serve_text_model_t* failed_model = nullptr;
  iree_status_t status = loom_serve_text_model_allocate(
      device_, storage_owner_, &opts, host_allocator_, &failed_model);
  EXPECT_FALSE(iree_status_is_ok(status));
  EXPECT_EQ(failed_model, nullptr);
  iree_status_free(status);
}

TEST_F(NpuAbortServiceTest,
       ConcurrentPeerRequestSurvivesRecoverableFaultUninterrupted) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  loom_serve_text_model_npu_inject_fault_for_test(
      model_, LOOM_NPU_FAULT_POINT_AFTER_KV_APPEND,
      LOOM_NPU_FAULT_KIND_RECOVERABLE_XRT, /*delay_ms=*/120);
  Start(/*chunk_size=*/8);

  const std::string prompt_a = "abxabbxaxabx";
  const std::string prompt_b = "ab";
  // Dispatch Request A first and wait until it is actively executing on the
  // async NPU driver thread, then dispatch Request B concurrently while A is
  // in flight!
  const int client_a = Send(NonStreamingRequest(Message("user", prompt_a), 2));
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!loom_serve_text_model_npu_epoch_active(model_) &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  EXPECT_TRUE(loom_serve_text_model_npu_epoch_active(model_));
  const int client_b = Send(Request(Message("user", prompt_b), 2));

  const std::string resp_a = Read(client_a);
  const std::string resp_b = Read(client_b);
  EXPECT_EQ(resp_a.find("HTTP/1.1 503"), 0u) << resp_a;
  EXPECT_EQ(Content(resp_b), Oracle::Complete(prompt_b, 2));

  loom_serve_http_server_request_stop(server_);
  IREE_EXPECT_OK(http_.Join());
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);
}

TEST_F(NpuAbortServiceTest,
       RecoverableTimeoutDrainsBeforeUnmapAndRecoversCleanly) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  // Inject a genuine watchdog timeout (25 ms wait vs 200 ms worker stall) so
  // loom_npu_wait() returns DEADLINE_EXCEEDED while the worker is still active.
  loom_serve_text_model_npu_inject_fault_for_test(
      model_, LOOM_NPU_FAULT_POINT_AFTER_KV_APPEND,
      LOOM_NPU_FAULT_KIND_RECOVERABLE_TIMEOUT, 0);

  const int32_t tokens[] = {1, 2, 3, 4, 5, 6};
  const loom_serve_text_span_t span = {
      .row_index = 0,
      .token_count = IREE_ARRAYSIZE(tokens),
      .token_ids = tokens,
      .flags = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
  };
  loom_runtime_execution_frontier_t frontier = {};
  IREE_ASSERT_OK(loom_serve_text_model_submit_epoch(
      model_, 1, &span, nullptr, nullptr, nullptr, &frontier));

  iree_hal_semaphore_list_t wait_list = {
      .count = 1,
      .semaphores = &frontier.semaphores[0],
      .payload_values = &frontier.values[0],
  };
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      wait_list, iree_make_timeout_ms(5000), IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_EQ(loom_serve_text_model_npu_epoch_outcome(model_),
            LOOM_NPU_OUTCOME_RECOVERABLE_FAULT);
  // drain_and_poison() returned true: buffers are NOT quarantined and NPU is
  // cleanly poisoned for subsequent GPU fallback.
  EXPECT_FALSE(loom_serve_text_model_npu_is_quarantined(model_));
  EXPECT_FALSE(loom_serve_text_model_npu_is_healthy(model_));

  bool retired = false;
  IREE_ASSERT_OK(loom_serve_text_model_abort_epoch(model_, &retired));
  EXPECT_TRUE(retired);
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);
  EXPECT_EQ(loom_serve_text_row_position(loom_serve_text_model_row(model_, 0)),
            0u);

  // Subsequent epoch on the exact same row falls back to GPU and succeeds.
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &span));
  EXPECT_EQ(loom_serve_text_row_position(loom_serve_text_model_row(model_, 0)),
            IREE_ARRAYSIZE(tokens));
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);
}

TEST_F(NpuAbortServiceTest,
       UnretirableNpuLossQuarantinesBuffersAndAllowsRetirement) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  loom_serve_text_model_npu_inject_fault_for_test(
      model_, LOOM_NPU_FAULT_POINT_AFTER_KV_APPEND,
      LOOM_NPU_FAULT_KIND_UNRETIRABLE_NPU, 0);

  const int32_t tokens[] = {1, 2, 3, 4, 5, 6};
  const loom_serve_text_span_t span = {
      .row_index = 0,
      .token_count = IREE_ARRAYSIZE(tokens),
      .token_ids = tokens,
      .flags = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
  };
  loom_runtime_execution_frontier_t frontier = {};
  IREE_ASSERT_OK(loom_serve_text_model_submit_epoch(
      model_, 1, &span, nullptr, nullptr, nullptr, &frontier));

  iree_hal_semaphore_list_t wait_list = {
      .count = 1,
      .semaphores = &frontier.semaphores[0],
      .payload_values = &frontier.values[0],
  };
  iree_status_t wait_status = iree_hal_semaphore_list_wait(
      wait_list, iree_make_timeout_ms(5000), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_FALSE(iree_status_is_ok(wait_status));
  iree_status_free(wait_status);

  EXPECT_EQ(loom_serve_text_model_npu_epoch_outcome(model_),
            LOOM_NPU_OUTCOME_FATAL_UNRETIRABLE);
  EXPECT_TRUE(loom_serve_text_model_npu_is_quarantined(model_));
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      1u);

  // Outer retirement must observe retired=true without freeing quarantined
  // host/bridge buffers that a detached worker may still touch.
  loom_serve_text_model_retire(model_, nullptr, nullptr);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!loom_serve_text_model_is_retired(model_) &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_TRUE(loom_serve_text_model_is_retired(model_));
  EXPECT_TRUE(loom_serve_text_model_npu_is_quarantined(model_));
}

TEST_F(NpuAbortServiceTest, DefaultMinTokensMatchesTask6Contract512) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", nullptr);

  static_assert(LOOM_NPU_DEFAULT_MIN_TOKENS == 512u,
                "NPU driver default min tokens must match Task 6 contract");
  static_assert(LOOM_SERVE_TEXT_NPU_DEFAULT_MIN_TOKENS == 512u,
                "Service default min tokens must match Task 6 contract");

  AllocateModel();
  const loom_serve_text_npu_config_t svc_cfg =
      loom_serve_text_npu_config_from_env();
  EXPECT_EQ(svc_cfg.min_tokens, 512u);
  EXPECT_EQ(loom_serve_text_model_npu_min_tokens(model_), 512u);

  // A short prompt (< 512 tokens) must be bypassed by both service.c and
  // model.c (zero NPU eligible epochs and zero NPU offloaded op tokens).
  Start(/*chunk_size=*/8);
  const std::string resp = Read(Send(Request(Message("user", "abxabbxaxa"), 2)));
  EXPECT_EQ(Content(resp), Oracle::Complete("abxabbxaxa", 2));
  const std::string metrics = Read(Send("", "", "/metrics", "GET"));
  EXPECT_EQ(ParseMetricCounter(metrics, "npu_eligible_epochs"), 0u) << metrics;
  EXPECT_EQ(ParseMetricCounter(metrics, "npu_offloaded_gdn_z_tokens"), 0u)
      << metrics;
  EXPECT_GE(ParseMetricCounter(metrics, "npu_bypass_below_min_tokens_epochs"),
            1u)
      << metrics;
}

TEST_F(NpuAbortServiceTest,
       AutoModeWithForceSplitGpuFallsBackToGpuAfterFault) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv force_split("LOOM_NPU_FORCE_SPLIT_GPU", "1");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  ASSERT_TRUE(loom_serve_text_model_npu_is_healthy(model_));
  ASSERT_TRUE(loom_serve_text_model_npu_can_offload(model_));

  // Poison NPU post-startup: even with LOOM_NPU_FORCE_SPLIT_GPU=1, auto mode
  // must disable offload and fall back transparently to monolithic GPU.
  loom_npu_ctx_t* ctx = loom_serve_text_model_npu_ctx_for_test(model_);
  ASSERT_NE(ctx, nullptr);
  ASSERT_TRUE(loom_npu_drain_and_poison(ctx));
  EXPECT_FALSE(loom_serve_text_model_npu_is_healthy(model_));
  EXPECT_FALSE(loom_serve_text_model_npu_can_offload(model_));

  Start(/*chunk_size=*/4);
  const std::string prompt = "abxabbxaxa";
  const std::string resp = Read(Send(Request(Message("user", prompt), 2)));
  EXPECT_EQ(Content(resp), Oracle::Complete(prompt, 2));
  const std::string metrics = Read(Send("", "", "/metrics", "GET"));
  EXPECT_EQ(ParseMetricCounter(metrics, "npu_eligible_epochs"), 0u) << metrics;
  EXPECT_GE(ParseMetricCounter(metrics, "npu_bypass_unhealthy_epochs"), 1u)
      << metrics;
}

TEST_F(NpuAbortServiceTest, RetireAwaitsInFlightEpochBeforeObservingRetired) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  // Add a 120 ms delay on the worker thread so retire() runs while active.
  loom_serve_text_model_npu_inject_fault_for_test(
      model_, LOOM_NPU_FAULT_POINT_NONE, LOOM_NPU_FAULT_KIND_NONE,
      /*delay_ms=*/120);

  const int32_t tokens[] = {1, 2, 3, 4, 5, 6};
  const loom_serve_text_span_t span = {
      .row_index = 0,
      .token_count = IREE_ARRAYSIZE(tokens),
      .token_ids = tokens,
      .flags = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
  };
  loom_runtime_execution_frontier_t frontier = {};
  IREE_ASSERT_OK(loom_serve_text_model_submit_epoch(
      model_, 1, &span, nullptr, nullptr, nullptr, &frontier));

  std::atomic<int> wake_count{0};
  auto wake_cb = [](void* ud) {
    static_cast<std::atomic<int>*>(ud)->fetch_add(1, std::memory_order_release);
  };
  loom_serve_text_model_retire(model_, wake_cb, &wake_count);
  EXPECT_FALSE(loom_serve_text_model_is_retired(model_));

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!loom_serve_text_model_is_retired(model_) &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_TRUE(loom_serve_text_model_is_retired(model_));
  EXPECT_GE(wake_count.load(std::memory_order_acquire), 1);
  // Detach observer cleanly before local wake_count goes out of scope.
  loom_serve_text_model_retire(model_, nullptr, nullptr);
}

TEST_F(NpuAbortServiceTest,
       SyncModelEpochAndRowPrefillReleasePinOnRecoverableFault) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  // Part 1: loom_serve_text_model_epoch() must abort cleanly and release pin.
  AllocateModel();
  loom_serve_text_model_npu_inject_fault_for_test(
      model_, LOOM_NPU_FAULT_POINT_AFTER_KV_APPEND,
      LOOM_NPU_FAULT_KIND_RECOVERABLE_XRT, 0);
  const int32_t tokens[] = {1, 2, 3, 4, 5, 6};
  const loom_serve_text_span_t span = {
      .row_index = 0,
      .token_count = IREE_ARRAYSIZE(tokens),
      .token_ids = tokens,
      .flags = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
  };
  iree_status_t st = loom_serve_text_model_epoch(model_, 1, &span);
  EXPECT_EQ(iree_status_code(st), IREE_STATUS_UNAVAILABLE);
  iree_status_free(st);
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);
  EXPECT_EQ(loom_serve_text_row_position(loom_serve_text_model_row(model_, 0)),
            0u);
  // Retry falls back to GPU and succeeds cleanly.
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &span));
  EXPECT_EQ(loom_serve_text_row_position(loom_serve_text_model_row(model_, 0)),
            IREE_ARRAYSIZE(tokens));
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);

  // Part 2: loom_serve_text_row_prefill() on a fresh model must also abort
  // cleanly and release pin without leaking.
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  AllocateModel();
  loom_serve_text_model_npu_inject_fault_for_test(
      model_, LOOM_NPU_FAULT_POINT_AFTER_GDN_MUTATION,
      LOOM_NPU_FAULT_KIND_RECOVERABLE_XRT, 0);
  loom_serve_text_row_t* row = loom_serve_text_model_row(model_, 0);
  st = loom_serve_text_row_prefill(row, IREE_ARRAYSIZE(tokens), tokens);
  EXPECT_EQ(iree_status_code(st), IREE_STATUS_UNAVAILABLE);
  iree_status_free(st);
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);
  EXPECT_EQ(loom_serve_text_row_position(row), 0u);
  IREE_ASSERT_OK(
      loom_serve_text_row_prefill(row, IREE_ARRAYSIZE(tokens), tokens));
  EXPECT_EQ(loom_serve_text_row_position(row), IREE_ARRAYSIZE(tokens));
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);
}

TEST_F(NpuAbortServiceTest,
       DirectSubmitEpochUnderRequiredModeRefusesUnhealthyNpuWithoutPin) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "required");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  loom_npu_ctx_t* ctx = loom_serve_text_model_npu_ctx_for_test(model_);
  ASSERT_NE(ctx, nullptr);
  ASSERT_TRUE(loom_npu_drain_and_poison(ctx));
  ASSERT_FALSE(loom_serve_text_model_npu_is_healthy(model_));

  // Direct submit_epoch() on an eligible prefill under required mode must
  // return FAILED_PRECONDITION (NOT UNAVAILABLE, NOT OK) without acquiring pin.
  const int32_t eligible_tokens[] = {1, 2, 3, 4, 5, 6};
  const loom_serve_text_span_t eligible_span = {
      .row_index = 0,
      .token_count = IREE_ARRAYSIZE(eligible_tokens),
      .token_ids = eligible_tokens,
      .flags = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
  };
  loom_runtime_execution_frontier_t frontier = {};
  iree_status_t st = loom_serve_text_model_submit_epoch(
      model_, 1, &eligible_span, nullptr, nullptr, nullptr, &frontier);
  EXPECT_EQ(iree_status_code(st), IREE_STATUS_FAILED_PRECONDITION);
  iree_status_free(st);
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);

  // Short non-eligible span (< min_tokens) still succeeds on GPU.
  const int32_t short_tokens[] = {1, 2};
  const loom_serve_text_span_t short_span = {
      .row_index = 0,
      .token_count = IREE_ARRAYSIZE(short_tokens),
      .token_ids = short_tokens,
      .flags = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
  };
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &short_span));
  EXPECT_EQ(loom_serve_text_row_position(loom_serve_text_model_row(model_, 0)),
            IREE_ARRAYSIZE(short_tokens));
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      0u);
}

TEST_F(NpuAbortServiceTest,
       GpuSubmissionErrorIsFatalAndDoesNotPoisonHealthyNpu) {
  ScopedEnv offload("LOOM_NPU_OFFLOAD", "auto");
  ScopedEnv backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv manifest("LOOM_NPU_MANIFEST", manifest_path_.c_str());
  ScopedEnv min_tok("LOOM_NPU_MIN_TOKENS", "4");

  AllocateModel();
  ASSERT_TRUE(loom_serve_text_model_npu_is_healthy(model_));
  loom_serve_text_model_npu_inject_fault_for_test(
      model_, LOOM_NPU_FAULT_POINT_AFTER_KV_APPEND,
      LOOM_NPU_FAULT_KIND_GPU_SUBMIT_ERROR, 0);

  const int32_t tokens[] = {1, 2, 3, 4, 5, 6};
  const loom_serve_text_span_t span = {
      .row_index = 0,
      .token_count = IREE_ARRAYSIZE(tokens),
      .token_ids = tokens,
      .flags = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
  };
  loom_runtime_execution_frontier_t frontier = {};
  IREE_ASSERT_OK(loom_serve_text_model_submit_epoch(
      model_, 1, &span, nullptr, nullptr, nullptr, &frontier));

  // Non-NPU GPU submission error must fail completion frontier (NOT classified
  // as a recoverable NPU fault), preserve pin, and NOT poison the healthy NPU.
  iree_hal_semaphore_list_t wait_list = {
      .count = 1,
      .semaphores = &frontier.semaphores[0],
      .payload_values = &frontier.values[0],
  };
  iree_status_t wait_status = iree_hal_semaphore_list_wait(
      wait_list, iree_make_timeout_ms(5000), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_FALSE(iree_status_is_ok(wait_status));
  iree_status_free(wait_status);

  EXPECT_EQ(loom_serve_text_model_npu_epoch_outcome(model_),
            LOOM_NPU_OUTCOME_FATAL_UNRETIRABLE);
  EXPECT_TRUE(loom_serve_text_model_npu_is_healthy(model_));
  EXPECT_FALSE(loom_serve_text_model_npu_is_quarantined(model_));

  bool retired = true;
  iree_status_t abort_status =
      loom_serve_text_model_abort_epoch(model_, &retired);
  EXPECT_FALSE(iree_status_is_ok(abort_status));
  iree_status_free(abort_status);
  EXPECT_FALSE(retired);
  EXPECT_EQ(
      loom_runtime_residency_snapshot(loom_serve_text_model_residency(model_))
          .pin_count,
      1u);
}

}  // namespace
}  // namespace loom_serve::testing::text
