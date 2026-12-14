// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/npu/xdna_offload.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

extern "C" bool loom_npu_validate_kernel_bundle_json_for_test(
    const char* json_path, const char* dtype, uint32_t k, uint32_t n);

namespace {

namespace fs = std::filesystem;

constexpr uint16_t kSentinelBf16 = 0xDEADu;

// Scoped POSIX environment variable helper for deterministic tests.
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

// Independent minimal FIPS 180-4 SHA-256 for building synthetic test manifests.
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

float Bf16ToF32(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

uint16_t F32ToBf16Rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return uint16_t((u >> 16) | 0x0040u);
  }
  uint32_t lsb = (u >> 16) & 1u;
  return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

// Encodes exact constant-per-row matrix (val = row_scale * (1/64)) in bfp16ebs8
// (exp=127 -> 2^(127-133) = 1/64, mantissa = m_val in [-64..64]) or bf16.
struct SplitSpec {
  int schema_version = 1;
  uint32_t num_layers = 4;
  int gdn_z = 256;
  int gdn_out_hi = 256;
  int qsa_q_hi = 512;
  int qsa_out_hi = 256;
  int shared_ffn = 512;
  std::string qsa_out_dtype = "bf16";
  bool corrupt_sha = false;
  bool flip_weights_byte = false;
  bool inject_stray_disabled_entry = false;
  bool inject_wrong_parity_entry = false;
  bool inject_dtype_mismatch = false;
};

struct SyntheticSidecar {
  fs::path dir;
  fs::path manifest_path;
  fs::path weights_path;
};

// Returns deterministic exact scalar weight value for (row) of a synthetic matrix:
// w(row, col) = m(row) / 64.0f (constant across col so dot(x, w_row) = sum(x) * m(row)/64).
int8_t SyntheticRowMantissa(uint32_t layer, uint32_t tag, size_t row) {
  int v = static_cast<int>((row + layer * 7 + tag * 13) % 9) - 4;
  if (v == 0) v = 1;
  return static_cast<int8_t>(v);
}

SyntheticSidecar BuildSyntheticSidecar(const fs::path& dir, const SplitSpec& spec) {
  fs::create_directories(dir);
  SyntheticSidecar out;
  out.dir = dir;
  out.manifest_path = dir / "npu-prefill-manifest.json";
  out.weights_path = dir / "npu-prefill-bfp16.bin";

  std::vector<uint8_t> weights;
  struct EntryInfo {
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
  std::vector<EntryInfo> entries;

  auto append_matrix = [&](uint32_t layer, const std::string& op,
                           const std::string& subop, size_t rows, size_t cols,
                           const std::string& dtype, bool rotated, uint32_t tag) {
    size_t pad = (256 - (weights.size() % 256)) % 256;
    weights.insert(weights.end(), pad, 0u);
    size_t off = weights.size();
    if (dtype == "bfp16ebs8") {
      size_t blks_per_row = cols / 8;
      size_t bytes = rows * blks_per_row * 9;
      weights.resize(off + bytes);
      uint8_t* dst = weights.data() + off;
      for (size_t r = 0; r < rows; ++r) {
        int8_t m = SyntheticRowMantissa(layer, tag, r);
        for (size_t b = 0; b < blks_per_row; ++b) {
          uint8_t* blk = dst + (r * blks_per_row + b) * 9;
          blk[0] = 127u;  // scale = 2^(127 - 127 - 6) = 1/64
          for (int j = 0; j < 8; ++j) blk[1 + j] = static_cast<uint8_t>(m);
        }
      }
      entries.push_back({layer, op, subop, off, bytes, rows, cols, dtype, rotated});
    } else {
      size_t bytes = rows * cols * 2;
      weights.resize(off + bytes);
      uint16_t* dst = reinterpret_cast<uint16_t*>(weights.data() + off);
      for (size_t r = 0; r < rows; ++r) {
        int8_t m = SyntheticRowMantissa(layer, tag, r);
        uint16_t bf = F32ToBf16Rne(static_cast<float>(m) / 64.0f);
        for (size_t c = 0; c < cols; ++c) dst[r * cols + c] = bf;
      }
      entries.push_back({layer, op, subop, off, bytes, rows, cols, dtype, rotated});
    }
  };

  for (uint32_t layer = 0; layer < spec.num_layers; ++layer) {
    bool is_qsa = (layer % 4) == 3;
    if (!is_qsa) {
      if (spec.gdn_z > 0) {
        append_matrix(layer, "gdn_z", "", static_cast<size_t>(spec.gdn_z), 2048,
                      "bfp16ebs8", true, 1);
      }
      if (spec.gdn_out_hi > 0) {
        append_matrix(layer, "gdn_out_hi", "", static_cast<size_t>(spec.gdn_out_hi),
                      4096, "bfp16ebs8", true, 2);
      } else if (spec.inject_stray_disabled_entry && layer == 0) {
        append_matrix(layer, "gdn_out_hi", "", 256, 4096, "bfp16ebs8", true, 2);
      }
      if (spec.inject_wrong_parity_entry && layer == 0) {
        append_matrix(layer, "qsa_q_hi", "", 512, 2048, "bfp16ebs8", true, 3);
      }
    } else {
      if (spec.qsa_q_hi > 0) {
        append_matrix(layer, "qsa_q_hi", "", static_cast<size_t>(spec.qsa_q_hi),
                      2048, "bfp16ebs8", true, 3);
      }
      if (spec.qsa_out_hi > 0) {
        std::string entry_dt =
            spec.inject_dtype_mismatch ? "bfp16ebs8" : spec.qsa_out_dtype;
        append_matrix(layer, "qsa_out_hi", "", static_cast<size_t>(spec.qsa_out_hi),
                      4096, entry_dt, true, 4);
      }
    }
    if (spec.shared_ffn > 0) {
      size_t sh = static_cast<size_t>(spec.shared_ffn);
      append_matrix(layer, "shared_ffn", "gate", sh, 2048, "bfp16ebs8", false, 5);
      append_matrix(layer, "shared_ffn", "up", sh, 2048, "bfp16ebs8", false, 6);
      append_matrix(layer, "shared_ffn", "down", 2048, sh, "bfp16ebs8", false, 7);
    }
  }

  std::string sha = Sha256Hex(weights.data(), weights.size());
  if (spec.corrupt_sha) {
    sha[0] = (sha[0] == 'a') ? 'b' : 'a';
  }
  if (spec.flip_weights_byte && !weights.empty()) {
    weights[weights.size() / 2] ^= 0xFFu;
  }

  {
    std::ofstream wf(out.weights_path, std::ios::binary);
    wf.write(reinterpret_cast<const char*>(weights.data()),
             static_cast<std::streamsize>(weights.size()));
    EXPECT_TRUE(wf.good());
  }

  std::ostringstream mf;
  mf << "{\n";
  mf << "  \"schema_version\": " << spec.schema_version << ",\n";
  mf << "  \"model_format\": \"qwen4-35b-a3b-masterclass-v6.1\",\n";
  mf << "  \"weights_file\": \"npu-prefill-bfp16.bin\",\n";
  mf << "  \"weights_byte_len\": " << weights.size() << ",\n";
  mf << "  \"source_gguf\": \"synthetic.gguf\",\n";
  mf << "  \"source_gguf_sha256\": \"" << std::string(64, '0') << "\",\n";
  mf << "  \"weights_sha256\": \"" << sha << "\",\n";
  mf << "  \"bfp_rounding\": \"conv_even\",\n";
  mf << "  \"weight_layout\": \"row_major_nk\",\n";
  mf << "  \"num_layers\": " << spec.num_layers << ",\n";
  mf << "  \"split_config\": {\n";
  mf << "    \"gdn_z\": " << spec.gdn_z << ",\n";
  mf << "    \"gdn_out_hi\": " << spec.gdn_out_hi << ",\n";
  mf << "    \"qsa_q_hi\": " << spec.qsa_q_hi << ",\n";
  mf << "    \"qsa_out_hi\": " << spec.qsa_out_hi << ",\n";
  mf << "    \"shared_ffn\": " << spec.shared_ffn << ",\n";
  mf << "    \"dtypes\": {\n";
  mf << "      \"gdn_z\": \"bfp16ebs8\",\n";
  mf << "      \"gdn_out_hi\": \"bfp16ebs8\",\n";
  mf << "      \"qsa_q_hi\": \"bfp16ebs8\",\n";
  mf << "      \"qsa_out_hi\": \"" << spec.qsa_out_dtype << "\",\n";
  mf << "      \"shared_ffn\": \"bfp16ebs8\"\n";
  mf << "    }\n";
  mf << "  },\n";
  mf << "  \"entries\": [\n";
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    mf << "    {\n";
    mf << "      \"layer\": " << e.layer << ",\n";
    mf << "      \"op\": \"" << e.op << "\",\n";
    mf << "      \"subop\": \"" << e.subop << "\",\n";
    mf << "      \"source_tensor\": \"synthetic\",\n";
    mf << "      \"row_start\": 0,\n";
    mf << "      \"row_end\": " << e.rows << ",\n";
    mf << "      \"offset\": " << e.offset << ",\n";
    mf << "      \"byte_len\": " << e.byte_len << ",\n";
    mf << "      \"rows\": " << e.rows << ",\n";
    mf << "      \"cols\": " << e.cols << ",\n";
    mf << "      \"dtype\": \"" << e.dtype << "\",\n";
    mf << "      \"rotated_source\": " << (e.rotated ? "true" : "false") << "\n";
    mf << "    }" << (i + 1 < entries.size() ? "," : "") << "\n";
  }
  mf << "  ]\n";
  mf << "}\n";

  {
    std::ofstream out_f(out.manifest_path);
    out_f << mf.str();
    EXPECT_TRUE(out_f.good());
  }
  return out;
}

class XdnaOffloadTest : public ::testing::Test {
 protected:
  fs::path MakeCaseDir(const std::string& suffix) {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    fs::path p = fs::path(::testing::TempDir()) /
                 (std::string("xdna_offload_") + info->name() + "_" + suffix);
    fs::remove_all(p);
    fs::create_directories(p);
    return p;
  }
};

TEST_F(XdnaOffloadTest, ModeOffReturnsOkAndNullContext) {
  loom_npu_ctx_t* ctx = reinterpret_cast<loom_npu_ctx_t*>(0x1);
  IREE_EXPECT_OK(loom_npu_init(nullptr, 0, 40, 4096, LOOM_NPU_MODE_OFF, &ctx));
  EXPECT_EQ(ctx, nullptr);
  EXPECT_FALSE(loom_npu_is_healthy(nullptr));
  EXPECT_EQ(loom_npu_op_width(nullptr, LOOM_NPU_OP_GDN_Z), 0u);
  EXPECT_EQ(loom_npu_op_width(nullptr, LOOM_NPU_OP_SHARED_FFN), 0u);
  EXPECT_TRUE(loom_npu_drain_and_poison(nullptr));
  loom_npu_shutdown(nullptr);
}

TEST_F(XdnaOffloadTest, RejectsInvalidSplitGridSchemaAndBadChecksum) {
  ScopedEnv env_backend("LOOM_NPU_BACKEND", "mock");

  struct BadCase {
    std::string label;
    SplitSpec spec;
    uint32_t max_tile = 4096;
  };
  std::vector<BadCase> cases;
  {
    SplitSpec s;
    s.gdn_out_hi = 128;  // Not multiple of 256.
    cases.push_back({"non_256_width", s});
  }
  {
    SplitSpec s;
    s.gdn_out_hi = 1920;  // GPU remainder 2048 - 1920 = 128 < 256.
    cases.push_back({"non_256_gpu_remainder", s});
  }
  {
    SplitSpec s;
    s.qsa_q_hi = 256;  // Must be multiple of 512 (whole head pair).
    cases.push_back({"qsa_non_512", s});
  }
  {
    SplitSpec s;
    s.shared_ffn = 256;  // Must be 0 or 512.
    cases.push_back({"shared_ffn_invalid", s});
  }
  {
    SplitSpec s;
    s.schema_version = 2;
    cases.push_back({"bad_schema", s});
  }
  {
    SplitSpec s;
    s.corrupt_sha = true;
    cases.push_back({"corrupt_manifest_sha", s});
  }
  {
    SplitSpec s;
    s.flip_weights_byte = true;
    cases.push_back({"corrupt_weights_byte", s});
  }
  {
    SplitSpec s;
    cases.push_back({"bad_max_tile_5000", s, 5000});
  }
  {
    SplitSpec s;
    cases.push_back({"bad_max_tile_300", s, 300});
  }
  {
    SplitSpec s;
    s.gdn_out_hi = 0;
    s.inject_stray_disabled_entry = true;
    cases.push_back({"stray_disabled_op_entry", s});
  }
  {
    SplitSpec s;
    s.inject_wrong_parity_entry = true;
    cases.push_back({"wrong_layer_parity_entry", s});
  }
  {
    SplitSpec s;
    s.qsa_out_dtype = "bf16";
    s.inject_dtype_mismatch = true;
    cases.push_back({"dtype_mismatch_vs_split_config", s});
  }

  for (const auto& c : cases) {
    SCOPED_TRACE(c.label);
    auto sidecar = BuildSyntheticSidecar(MakeCaseDir(c.label), c.spec);

    // AUTO mode must degrade cleanly: OK status, ctx == nullptr.
    loom_npu_ctx_t* auto_ctx = reinterpret_cast<loom_npu_ctx_t*>(0x1);
    IREE_EXPECT_OK(loom_npu_init(sidecar.manifest_path.c_str(), 0, 4, c.max_tile,
                                 LOOM_NPU_MODE_AUTO, &auto_ctx));
    EXPECT_EQ(auto_ctx, nullptr);

    // REQUIRED mode must fail loudly: non-OK status, ctx == nullptr.
    loom_npu_ctx_t* req_ctx = reinterpret_cast<loom_npu_ctx_t*>(0x1);
    iree_status_t st = loom_npu_init(sidecar.manifest_path.c_str(), 0, 4,
                                     c.max_tile, LOOM_NPU_MODE_REQUIRED, &req_ctx);
    EXPECT_FALSE(iree_status_is_ok(st));
    EXPECT_EQ(req_ctx, nullptr);
    iree_status_ignore(st);
  }
}

TEST_F(XdnaOffloadTest, OpWidthsAndLayerRangeFiltering) {
  ScopedEnv env_backend("LOOM_NPU_BACKEND", "mock");

  SplitSpec spec;
  spec.gdn_z = 256;
  spec.gdn_out_hi = 0;  // Disabled!
  spec.qsa_q_hi = 512;
  spec.qsa_out_hi = 256;
  spec.shared_ffn = 512;
  auto sidecar = BuildSyntheticSidecar(MakeCaseDir("range"), spec);

  // Initialize strictly for layers [1, 4) (layers 1, 2 = GDN; layer 3 = QSA).
  loom_npu_ctx_t* ctx = nullptr;
  IREE_ASSERT_OK(loom_npu_init(sidecar.manifest_path.c_str(), 1, 4, 4096,
                               LOOM_NPU_MODE_REQUIRED, &ctx));
  ASSERT_NE(ctx, nullptr);
  EXPECT_TRUE(loom_npu_is_healthy(ctx));

  EXPECT_EQ(loom_npu_op_width(ctx, LOOM_NPU_OP_GDN_Z), 256u);
  EXPECT_EQ(loom_npu_op_width(ctx, LOOM_NPU_OP_GDN_OUT_HI), 0u);
  EXPECT_EQ(loom_npu_op_width(ctx, LOOM_NPU_OP_QSA_Q_HI), 512u);
  EXPECT_EQ(loom_npu_op_width(ctx, LOOM_NPU_OP_QSA_OUT_HI), 256u);
  EXPECT_EQ(loom_npu_op_width(ctx, LOOM_NPU_OP_SHARED_FFN), 2048u);
  EXPECT_EQ(loom_npu_op_width(ctx, LOOM_NPU_OP_COUNT), 0u);

  std::vector<uint16_t> in(16 * 4096, F32ToBf16Rne(0.5f));
  std::vector<uint16_t> out(16 * 2048, 0);
  loom_npu_ticket_t ticket = 0;

  // Layer 0 (< begin_layer) rejected.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 0, 16, in.data(),
                                        out.data(), &ticket));
  // Layer 4 (>= end_layer) rejected.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 4, 16, in.data(),
                                        out.data(), &ticket));
  // Disabled op (GDN_OUT_HI width == 0) rejected.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_npu_submit(ctx, LOOM_NPU_OP_GDN_OUT_HI, 1, 16,
                                        in.data(), out.data(), &ticket));
  // Wrong op for layer type rejected (QSA op on GDN layer 1; GDN op on QSA layer 3).
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_npu_submit(ctx, LOOM_NPU_OP_QSA_Q_HI, 1, 16,
                                        in.data(), out.data(), &ticket));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 3, 16, in.data(),
                                        out.data(), &ticket));

  // Valid ops inside [1, 4) succeed.
  IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 1, 16, in.data(),
                                 out.data(), &ticket));
  IREE_ASSERT_OK(loom_npu_wait(ctx, ticket, 5000));

  IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_QSA_Q_HI, 3, 16, in.data(),
                                 out.data(), &ticket));
  IREE_ASSERT_OK(loom_npu_wait(ctx, ticket, 5000));

  EXPECT_TRUE(loom_npu_is_healthy(ctx));
  loom_npu_shutdown(ctx);
}

TEST_F(XdnaOffloadTest, TailPaddingAndMultiSliceDoNotOverwriteSentinelRows) {
  ScopedEnv env_backend("LOOM_NPU_BACKEND", "mock");

  SplitSpec spec;
  spec.gdn_z = 256;
  spec.gdn_out_hi = 256;
  spec.qsa_q_hi = 512;
  spec.qsa_out_hi = 256;
  spec.shared_ffn = 512;
  spec.qsa_out_dtype = "bf16";
  auto sidecar = BuildSyntheticSidecar(MakeCaseDir("tails"), spec);

  loom_npu_ctx_t* ctx = nullptr;
  IREE_ASSERT_OK(loom_npu_init(sidecar.manifest_path.c_str(), 0, 4, 4096,
                               LOOM_NPU_MODE_REQUIRED, &ctx));
  ASSERT_NE(ctx, nullptr);

  constexpr size_t kGuardRows = 32;
  const std::vector<uint32_t> token_counts = {511u, 512u, 513u, 4097u, 4609u};

  // 1) GDN_Z (bfp16ebs8, [T, 2048] -> [T, 256]) across all tail & multi-slice shapes.
  for (uint32_t T : token_counts) {
    SCOPED_TRACE("GDN_Z T=" + std::to_string(T));
    const size_t K = 2048;
    const size_t N = 256;
    std::vector<uint16_t> input(size_t(T) * K);
    for (size_t r = 0; r < T; ++r) {
      float xval = (static_cast<float>(r % 7) - 3.0f) * 0.0625f;
      uint16_t xbf = F32ToBf16Rne(xval);
      for (size_t c = 0; c < K; ++c) input[r * K + c] = xbf;
    }
    std::vector<uint16_t> output((size_t(T) + kGuardRows) * N, kSentinelBf16);
    loom_npu_ticket_t ticket = 0;
    IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 0, T, input.data(),
                                   output.data(), &ticket));
    IREE_ASSERT_OK(loom_npu_wait(ctx, ticket, 10000));

    // Verify sentinel guard rows [T .. T + kGuardRows) are completely untouched.
    for (size_t r = T; r < T + kGuardRows; ++r) {
      for (size_t c = 0; c < N; ++c) {
        ASSERT_EQ(output[r * N + c], kSentinelBf16)
            << "Sentinel overwritten at row=" << r << " col=" << c;
      }
    }
    // Verify active rows (spot-check first, middle, last, and slice boundaries).
    for (size_t r : {size_t(0), size_t(T / 2), size_t(T - 1)}) {
      float xval = (static_cast<float>(r % 7) - 3.0f) * 0.0625f;
      for (size_t c : {size_t(0), size_t(17), size_t(255)}) {
        float w = static_cast<float>(SyntheticRowMantissa(0, 1, c)) / 64.0f;
        float expected = static_cast<float>(K) * xval * w;
        float got = Bf16ToF32(output[r * N + c]);
        EXPECT_NEAR(got, expected, std::max(0.05f, std::abs(expected) * 0.01f))
            << "row=" << r << " col=" << c;
      }
    }
  }

  // 2) QSA_OUT_HI (bf16 weights, [513, 4096] -> [513, 256]) with sentinels.
  {
    const uint32_t T = 513;
    const size_t K = 4096;
    const size_t N = 256;
    std::vector<uint16_t> input(size_t(T) * K, F32ToBf16Rne(0.03125f));
    std::vector<uint16_t> output((size_t(T) + kGuardRows) * N, kSentinelBf16);
    loom_npu_ticket_t ticket = 0;
    IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_QSA_OUT_HI, 3, T, input.data(),
                                   output.data(), &ticket));
    IREE_ASSERT_OK(loom_npu_wait(ctx, ticket, 10000));
    for (size_t i = size_t(T) * N; i < output.size(); ++i) {
      ASSERT_EQ(output[i], kSentinelBf16);
    }
    for (size_t c : {size_t(0), size_t(127), size_t(255)}) {
      float w = static_cast<float>(SyntheticRowMantissa(3, 4, c)) / 64.0f;
      float expected = static_cast<float>(K) * 0.03125f * w;
      EXPECT_NEAR(Bf16ToF32(output[512 * N + c]), expected,
                  std::max(0.05f, std::abs(expected) * 0.01f));
    }
  }

  // 3) 2-stage SHARED_FFN ([513, 2048] -> gate/up [513, 512] -> FP32 SiLU(g)*u -> down [513, 2048]).
  {
    const uint32_t T = 513;
    const size_t K = 2048;
    const size_t N = 2048;
    std::vector<uint16_t> input(size_t(T) * K);
    for (size_t r = 0; r < T; ++r) {
      float xval = (r % 2 == 0) ? 0.03125f : -0.03125f;
      uint16_t xbf = F32ToBf16Rne(xval);
      for (size_t c = 0; c < K; ++c) input[r * K + c] = xbf;
    }
    std::vector<uint16_t> output((size_t(T) + kGuardRows) * N, kSentinelBf16);
    loom_npu_ticket_t ticket = 0;
    IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_SHARED_FFN, 1, T, input.data(),
                                   output.data(), &ticket));
    IREE_ASSERT_OK(loom_npu_wait(ctx, ticket, 10000));

    for (size_t i = size_t(T) * N; i < output.size(); ++i) {
      ASSERT_EQ(output[i], kSentinelBf16);
    }
    for (size_t r : {size_t(0), size_t(1), size_t(512)}) {
      float xval = (r % 2 == 0) ? 0.03125f : -0.03125f;
      // Reference 2-stage FP32 SiLU(gate) * up -> down:
      float mid_sum = 0.0f;
      for (size_t h = 0; h < 512; ++h) {
        float wg = static_cast<float>(SyntheticRowMantissa(1, 5, h)) / 64.0f;
        float wu = static_cast<float>(SyntheticRowMantissa(1, 6, h)) / 64.0f;
        float g = Bf16ToF32(F32ToBf16Rne(static_cast<float>(K) * xval * wg));
        float u = Bf16ToF32(F32ToBf16Rne(static_cast<float>(K) * xval * wu));
        double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(g)));
        float m = Bf16ToF32(F32ToBf16Rne(static_cast<float>(g * sig * u)));
        mid_sum += m;
      }
      for (size_t c : {size_t(0), size_t(511), size_t(2047)}) {
        float wd = static_cast<float>(SyntheticRowMantissa(1, 7, c)) / 64.0f;
        float expected = mid_sum * wd;
        float got = Bf16ToF32(output[r * N + c]);
        EXPECT_NEAR(got, expected, std::max(0.25f, std::abs(expected) * 0.02f))
            << "SHARED_FFN row=" << r << " col=" << c;
      }
    }
  }

  loom_npu_shutdown(ctx);
}

TEST_F(XdnaOffloadTest, AsyncSubmitReturnsMonotonicTickets) {
  ScopedEnv env_backend("LOOM_NPU_BACKEND", "mock");
  auto sidecar = BuildSyntheticSidecar(MakeCaseDir("async"), SplitSpec{});
  loom_npu_ctx_t* ctx = nullptr;
  IREE_ASSERT_OK(loom_npu_init(sidecar.manifest_path.c_str(), 0, 4, 4096,
                               LOOM_NPU_MODE_REQUIRED, &ctx));

  std::vector<uint16_t> in(16 * 2048, F32ToBf16Rne(0.125f));
  std::vector<uint16_t> out1(16 * 256, 0), out2(16 * 256, 0), out3(16 * 256, 0);
  loom_npu_ticket_t t1 = 0, t2 = 0, t3 = 0;
  IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 0, 16, in.data(),
                                 out1.data(), &t1));
  IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 1, 16, in.data(),
                                 out2.data(), &t2));
  IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 2, 16, in.data(),
                                 out3.data(), &t3));
  EXPECT_GT(t1, 0u);
  EXPECT_LT(t1, t2);
  EXPECT_LT(t2, t3);

  IREE_ASSERT_OK(loom_npu_wait(ctx, t1, 5000));
  IREE_ASSERT_OK(loom_npu_wait(ctx, t2, 5000));
  IREE_ASSERT_OK(loom_npu_wait(ctx, t3, 5000));
  loom_npu_shutdown(ctx);
}

TEST_F(XdnaOffloadTest, InjectedRuntimeErrorMarksUnhealthyAndDrainsCleanly) {
  ScopedEnv env_backend("LOOM_NPU_BACKEND", "mock");
  auto sidecar = BuildSyntheticSidecar(MakeCaseDir("err"), SplitSpec{});
  loom_npu_ctx_t* ctx = nullptr;
  IREE_ASSERT_OK(loom_npu_init(sidecar.manifest_path.c_str(), 0, 4, 4096,
                               LOOM_NPU_MODE_REQUIRED, &ctx));
  loom_npu_inject_fault_for_test(ctx, 1, LOOM_NPU_OP_GDN_Z,
                                 LOOM_NPU_FAULT_RUNTIME_ERROR);

  std::vector<uint16_t> in(16 * 2048, F32ToBf16Rne(0.125f));
  std::vector<uint16_t> out(16 * 256, kSentinelBf16);
  loom_npu_ticket_t ticket = 0;
  IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 1, 16, in.data(),
                                 out.data(), &ticket));
  iree_status_t st = loom_npu_wait(ctx, ticket, 5000);
  EXPECT_FALSE(iree_status_is_ok(st));
  iree_status_ignore(st);

  EXPECT_FALSE(loom_npu_is_healthy(ctx));
  EXPECT_TRUE(loom_npu_drain_and_poison(ctx));
  // Output was never written on runtime error.
  EXPECT_EQ(out[0], kSentinelBf16);

  // Subsequent submit rejected cleanly.
  loom_npu_ticket_t t2 = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 0, 16, in.data(),
                                        out.data(), &t2));
  loom_npu_shutdown(ctx);
}

TEST_F(XdnaOffloadTest, InjectedRecoverableTimeoutPoisonsAndCancelsQueuedWork) {
  ScopedEnv env_backend("LOOM_NPU_BACKEND", "mock");
  auto sidecar = BuildSyntheticSidecar(MakeCaseDir("timeout"), SplitSpec{});
  loom_npu_ctx_t* ctx = nullptr;
  IREE_ASSERT_OK(loom_npu_init(sidecar.manifest_path.c_str(), 0, 4, 4096,
                               LOOM_NPU_MODE_REQUIRED, &ctx));
  loom_npu_inject_fault_for_test(ctx, 1, LOOM_NPU_OP_GDN_Z,
                                 LOOM_NPU_FAULT_TIMEOUT_RECOVERABLE);

  std::vector<uint16_t> in(16 * 2048, F32ToBf16Rne(0.125f));
  std::vector<uint16_t> out_a(16 * 256, kSentinelBf16);
  std::vector<uint16_t> out_b(16 * 256, kSentinelBf16);
  loom_npu_ticket_t ticket_a = 0, ticket_b = 0;
  IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 1, 16, in.data(),
                                 out_a.data(), &ticket_a));
  IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 2, 16, in.data(),
                                 out_b.data(), &ticket_b));

  IREE_EXPECT_STATUS_IS(IREE_STATUS_DEADLINE_EXCEEDED,
                        loom_npu_wait(ctx, ticket_a, 30));
  EXPECT_FALSE(loom_npu_is_healthy(ctx));

  // Recoverable timeout must retire cleanly when drained and cancel queued job B.
  EXPECT_TRUE(loom_npu_drain_and_poison(ctx));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, loom_npu_wait(ctx, ticket_b, 500));
  EXPECT_EQ(out_b[0], kSentinelBf16);

  loom_npu_ticket_t ticket_c = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 0, 16, in.data(),
                                        out_a.data(), &ticket_c));
  loom_npu_shutdown(ctx);
}

TEST_F(XdnaOffloadTest, InjectedUnretirableFaultQuarantinesAndReturnsFalse) {
  ScopedEnv env_backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv env_grace("LOOM_NPU_DRAIN_GRACE_MS", "60");
  auto sidecar = BuildSyntheticSidecar(MakeCaseDir("quarantine"), SplitSpec{});
  loom_npu_ctx_t* ctx = nullptr;
  IREE_ASSERT_OK(loom_npu_init(sidecar.manifest_path.c_str(), 0, 4, 4096,
                               LOOM_NPU_MODE_REQUIRED, &ctx));
  loom_npu_inject_fault_for_test(ctx, 1, LOOM_NPU_OP_GDN_Z,
                                 LOOM_NPU_FAULT_UNRETIRABLE);

  std::vector<uint16_t> in(16 * 2048, F32ToBf16Rne(0.125f));
  std::vector<uint16_t> out(16 * 256, kSentinelBf16);
  loom_npu_ticket_t ticket = 0;
  IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 1, 16, in.data(),
                                 out.data(), &ticket));

  IREE_EXPECT_STATUS_IS(IREE_STATUS_DEADLINE_EXCEEDED,
                        loom_npu_wait(ctx, ticket, 30));
  EXPECT_FALSE(loom_npu_is_healthy(ctx));

  // Unretirable DMA: drain_and_poison MUST quarantine staging BOs and return false!
  EXPECT_FALSE(loom_npu_drain_and_poison(ctx));
  // Repeated drain continues reporting unretirable (false).
  EXPECT_FALSE(loom_npu_drain_and_poison(ctx));

  // Subsequent submit rejected cleanly.
  loom_npu_ticket_t t2 = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 0, 16, in.data(),
                                        out.data(), &t2));

  // Shutdown must return cleanly without hanging or crashing!
  loom_npu_shutdown(ctx);
}

TEST_F(XdnaOffloadTest, XrtBackendAutoFallbackWhenUnavailable) {
  ScopedEnv env_backend("LOOM_NPU_BACKEND", "xrt");
  ScopedEnv env_xrt("LOOM_NPU_XRT_LIB", "/nonexistent/libxrt_coreutil.so.2");
  auto sidecar = BuildSyntheticSidecar(MakeCaseDir("xrt_missing"), SplitSpec{});

  loom_npu_ctx_t* auto_ctx = reinterpret_cast<loom_npu_ctx_t*>(0x1);
  IREE_EXPECT_OK(loom_npu_init(sidecar.manifest_path.c_str(), 0, 4, 4096,
                               LOOM_NPU_MODE_AUTO, &auto_ctx));
  EXPECT_EQ(auto_ctx, nullptr);

  loom_npu_ctx_t* req_ctx = reinterpret_cast<loom_npu_ctx_t*>(0x1);
  iree_status_t st = loom_npu_init(sidecar.manifest_path.c_str(), 0, 4, 4096,
                                   LOOM_NPU_MODE_REQUIRED, &req_ctx);
  EXPECT_FALSE(iree_status_is_ok(st));
  EXPECT_EQ(req_ctx, nullptr);
  iree_status_ignore(st);
}

TEST_F(XdnaOffloadTest, PipelinedQueuedJobAbortsWithoutExecutingWhenPriorJobFails) {
  ScopedEnv env_backend("LOOM_NPU_BACKEND", "mock");
  ScopedEnv env_grace("LOOM_NPU_DRAIN_GRACE_MS", "60");
  auto sidecar = BuildSyntheticSidecar(MakeCaseDir("pipeline_abort"), SplitSpec{});

  // Case A: Prior job hits RUNTIME_ERROR while ticket_b is already queued.
  // ticket_b MUST abort without executing BEFORE drain_and_poison is called.
  {
    loom_npu_ctx_t* ctx = nullptr;
    IREE_ASSERT_OK(loom_npu_init(sidecar.manifest_path.c_str(), 0, 4, 4096,
                                 LOOM_NPU_MODE_REQUIRED, &ctx));
    loom_npu_inject_fault_for_test(ctx, 0, LOOM_NPU_OP_GDN_Z,
                                   LOOM_NPU_FAULT_RUNTIME_ERROR);
    std::vector<uint16_t> in(16 * 2048, F32ToBf16Rne(0.25f));
    std::vector<uint16_t> out_a(16 * 256, kSentinelBf16);
    std::vector<uint16_t> out_b(16 * 256, kSentinelBf16);
    loom_npu_ticket_t ta = 0, tb = 0;
    IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 0, 16, in.data(),
                                   out_a.data(), &ta));
    // Submit ticket_b immediately behind ticket_a; if worker already ran ta
    // and poisoned, FAILED_PRECONDITION is also valid and safe.
    iree_status_t sb = loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 1, 16, in.data(),
                                       out_b.data(), &tb);

    iree_status_t wa = loom_npu_wait(ctx, ta, 5000);
    EXPECT_FALSE(iree_status_is_ok(wa));
    iree_status_ignore(wa);
    EXPECT_FALSE(loom_npu_is_healthy(ctx));

    if (iree_status_is_ok(sb)) {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, loom_npu_wait(ctx, tb, 5000));
    } else {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION, sb);
    }
    for (uint16_t v : out_b) {
      ASSERT_EQ(v, kSentinelBf16) << "Queued job B wrote output after job A failed";
    }
    EXPECT_TRUE(loom_npu_drain_and_poison(ctx));
    loom_npu_shutdown(ctx);
  }

  // Case B: Prior job hits TIMEOUT_RECOVERABLE (stays busy > 30ms so ticket_b
  // is guaranteed to be queued behind it before failure!). Waiting on ticket_a
  // triggers timeout & poisons/cancels ticket_b BEFORE drain_and_poison.
  {
    loom_npu_ctx_t* ctx = nullptr;
    IREE_ASSERT_OK(loom_npu_init(sidecar.manifest_path.c_str(), 0, 4, 4096,
                                 LOOM_NPU_MODE_REQUIRED, &ctx));
    loom_npu_inject_fault_for_test(ctx, 0, LOOM_NPU_OP_GDN_Z,
                                   LOOM_NPU_FAULT_TIMEOUT_RECOVERABLE);
    std::vector<uint16_t> in(16 * 2048, F32ToBf16Rne(0.25f));
    std::vector<uint16_t> out_a(16 * 256, kSentinelBf16);
    std::vector<uint16_t> out_b(16 * 256, kSentinelBf16);
    loom_npu_ticket_t ta = 0, tb = 0;
    IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 0, 16, in.data(),
                                   out_a.data(), &ta));
    IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 1, 16, in.data(),
                                   out_b.data(), &tb));

    // Wait long enough for the 200ms recoverable timeout to fire inside worker,
    // without calling drain_and_poison yet.
    IREE_EXPECT_STATUS_IS(IREE_STATUS_DEADLINE_EXCEEDED,
                          loom_npu_wait(ctx, ta, 1000));
    EXPECT_FALSE(loom_npu_is_healthy(ctx));
    // Queued job B MUST be aborted cleanly and NEVER touch out_b.
    IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, loom_npu_wait(ctx, tb, 1000));
    for (uint16_t v : out_b) {
      ASSERT_EQ(v, kSentinelBf16);
    }
    EXPECT_TRUE(loom_npu_drain_and_poison(ctx));
    loom_npu_shutdown(ctx);
  }

  // Case C: Prior job hits UNRETIRABLE while ticket_b is queued.
  // loom_npu_wait timeout on ticket_a MUST abort ticket_b BEFORE drain_and_poison.
  {
    loom_npu_ctx_t* ctx = nullptr;
    IREE_ASSERT_OK(loom_npu_init(sidecar.manifest_path.c_str(), 0, 4, 4096,
                                 LOOM_NPU_MODE_REQUIRED, &ctx));
    loom_npu_inject_fault_for_test(ctx, 0, LOOM_NPU_OP_GDN_Z,
                                   LOOM_NPU_FAULT_UNRETIRABLE);
    std::vector<uint16_t> in(16 * 2048, F32ToBf16Rne(0.25f));
    std::vector<uint16_t> out_a(16 * 256, kSentinelBf16);
    std::vector<uint16_t> out_b(16 * 256, kSentinelBf16);
    loom_npu_ticket_t ta = 0, tb = 0;
    IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 0, 16, in.data(),
                                   out_a.data(), &ta));
    IREE_ASSERT_OK(loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 1, 16, in.data(),
                                   out_b.data(), &tb));

    IREE_EXPECT_STATUS_IS(IREE_STATUS_DEADLINE_EXCEEDED,
                          loom_npu_wait(ctx, ta, 30));
    EXPECT_FALSE(loom_npu_is_healthy(ctx));
    IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, loom_npu_wait(ctx, tb, 200));
    for (uint16_t v : out_b) {
      ASSERT_EQ(v, kSentinelBf16);
    }
    EXPECT_FALSE(loom_npu_drain_and_poison(ctx));
    loom_npu_shutdown(ctx);
  }
}

TEST_F(XdnaOffloadTest, KernelBundleMetaRejectsInvalidTileDimsAndInstVariants) {
  fs::path dir = MakeCaseDir("kernel_meta");
  auto write_meta = [&](const std::string& name, const std::string& json) {
    fs::path p = dir / (name + ".json");
    std::ofstream f(p);
    f << json;
    EXPECT_TRUE(f.good());
    return p;
  };

  auto valid = write_meta(
      "valid",
      R"({
        "weight_dtype": "bfp16ebs8", "bfp_io": "mixed",
        "K": 2048, "N": 512, "tile_k": 64, "tile_n": 64,
        "m_step": 256, "columns": 8, "xrt_opcode": 3,
        "xclbin": "k.xclbin", "xrt_kernel_name": "MLIR_AIE",
        "inst_variants": {"256": "k.bin", "512": "k512.bin"}
      })");
  EXPECT_TRUE(loom_npu_validate_kernel_bundle_json_for_test(
      valid.c_str(), "bfp16ebs8", 2048, 512));

  struct BadMeta {
    const char* name;
    const char* json;
  };
  const BadMeta bad_cases[] = {
      {"zero_tile_k",
       R"({"weight_dtype":"bfp16ebs8","bfp_io":"mixed","K":2048,"N":512,"tile_k":0,"tile_n":64,"m_step":256,"columns":8,"xrt_opcode":3,"xclbin":"k.xclbin","xrt_kernel_name":"MLIR_AIE","inst_variants":{"256":"k.bin"}})"},
      {"zero_tile_n",
       R"({"weight_dtype":"bfp16ebs8","bfp_io":"mixed","K":2048,"N":512,"tile_k":64,"tile_n":0,"m_step":256,"columns":8,"xrt_opcode":3,"xclbin":"k.xclbin","xrt_kernel_name":"MLIR_AIE","inst_variants":{"256":"k.bin"}})"},
      {"tile_k_not_mult8",
       R"({"weight_dtype":"bfp16ebs8","bfp_io":"mixed","K":2048,"N":512,"tile_k":12,"tile_n":64,"m_step":256,"columns":8,"xrt_opcode":3,"xclbin":"k.xclbin","xrt_kernel_name":"MLIR_AIE","inst_variants":{"256":"k.bin"}})"},
      {"k_not_div_tile_k",
       R"({"weight_dtype":"bfp16ebs8","bfp_io":"mixed","K":2048,"N":512,"tile_k":96,"tile_n":64,"m_step":256,"columns":8,"xrt_opcode":3,"xclbin":"k.xclbin","xrt_kernel_name":"MLIR_AIE","inst_variants":{"256":"k.bin"}})"},
      {"n_not_div_col_tile_n",
       R"({"weight_dtype":"bfp16ebs8","bfp_io":"mixed","K":2048,"N":512,"tile_k":64,"tile_n":48,"m_step":256,"columns":8,"xrt_opcode":3,"xclbin":"k.xclbin","xrt_kernel_name":"MLIR_AIE","inst_variants":{"256":"k.bin"}})"},
      {"inst_m_overflow_u32",
       R"({"weight_dtype":"bfp16ebs8","bfp_io":"mixed","K":2048,"N":512,"tile_k":64,"tile_n":64,"m_step":256,"columns":8,"xrt_opcode":3,"xclbin":"k.xclbin","xrt_kernel_name":"MLIR_AIE","inst_variants":{"256":"k.bin","4294967552":"big.bin"}})"},
      {"inst_m_negative",
       R"({"weight_dtype":"bfp16ebs8","bfp_io":"mixed","K":2048,"N":512,"tile_k":64,"tile_n":64,"m_step":256,"columns":8,"xrt_opcode":3,"xclbin":"k.xclbin","xrt_kernel_name":"MLIR_AIE","inst_variants":{"256":"k.bin","-256":"neg.bin"}})"},
      {"inst_missing_base_256",
       R"({"weight_dtype":"bfp16ebs8","bfp_io":"mixed","K":2048,"N":512,"tile_k":64,"tile_n":64,"m_step":256,"columns":8,"xrt_opcode":3,"xclbin":"k.xclbin","xrt_kernel_name":"MLIR_AIE","inst_variants":{"512":"k512.bin"}})"},
  };

  for (const auto& c : bad_cases) {
    SCOPED_TRACE(c.name);
    auto p = write_meta(c.name, c.json);
    EXPECT_FALSE(loom_npu_validate_kernel_bundle_json_for_test(
        p.c_str(), "bfp16ebs8", 2048, 512));
  }
}

}  // namespace
