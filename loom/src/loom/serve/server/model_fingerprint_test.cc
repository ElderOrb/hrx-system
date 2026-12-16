// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"
#include "iree/vm/environment.h"
#include "loom/runtime/program/package.h"
#include "loom/runtime/program/preparation.h"
#include "loom/serve/server/configuration.h"
#include "loom/serve/server/model_registration.h"
#include "loom/serve/service/text/prefix_disk_store.h"
#include "loomc/iree.h"
#include "loomc/target/vm.h"

namespace {

using Digest = std::array<uint8_t, LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES>;

class TempDir {
 public:
  explicit TempDir(const char* prefix) {
    iree::testing::TempFilePath marker(prefix, ".dir");
    path_ = marker.path();
    marker.Remove();
    std::filesystem::create_directories(path_);
  }

  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  const std::filesystem::path& path() const { return path_; }

  std::filesystem::path WriteFile(const std::string& relative,
                                  const std::string& contents) const {
    const auto full = path_ / relative;
    std::filesystem::create_directories(full.parent_path());
    std::ofstream out(full, std::ios::binary | std::ios::trunc);
    out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    out.close();
    EXPECT_TRUE(out.good()) << full;
    return full;
  }

 private:
  std::filesystem::path path_;
};

std::string MakeLargeWeights(size_t size, uint8_t fill = 0x5A) {
  std::string data(size, static_cast<char>(fill));
  for (size_t i = 0; i < size; ++i) {
    data[i] = static_cast<char>((fill + (i * 31)) & 0xFF);
  }
  return data;
}

class ModelFingerprintTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = std::make_unique<TempDir>("loom-model-fp");
    PopulateFixture(*dir_);
    for (size_t i = 0; i < storage_fp_.size(); ++i) {
      storage_fp_[i] = static_cast<uint8_t>(0xA0 + i);
    }
  }

  void PopulateFixture(const TempDir& dir,
                       size_t weights_size = 200 * 1024) const {
    dir.WriteFile("prepare.loom", "prepare-program-v1");
    dir.WriteFile("control.loom", "control-program-v1");
    dir.WriteFile("advance.loom", "advance-source-v1");
    dir.WriteFile("storage.loom", "storage-source-v1");
    dir.WriteFile("tokenizer.json", R"({"version":"1.0","model":{}})");
    dir.WriteFile("model.gguf", MakeLargeWeights(weights_size));
  }

  std::string DirectJson(const std::string& extra_fields = "",
                         const std::string& weights_name = "model.gguf") const {
    return R"({"name":"fp-model","definition":{"kind":"text",)"
           R"("prepare":"prepare.loom","control":"control.loom",)"
           R"("sources":["advance.loom","storage.loom"],)"
           R"("weights":")" +
           weights_name + R"(","tokenizer":"tokenizer.json",)" +
           R"("context_capacity":16384,"draft_depth":0)" + extra_fields + "}}";
  }

  Digest ComputeFromJson(
      const std::string& json, const std::filesystem::path& base_dir,
      const Digest& storage_fp, loom_runtime_package_t* package = nullptr,
      const loom_runtime_preparation_t* preparation = nullptr) {
    loom_serve_model_configuration_t config = {};
    const std::string base = base_dir.string();
    IREE_EXPECT_OK(loom_serve_model_configuration_initialize(
        iree_make_string_view(json.data(), json.size()),
        iree_make_string_view(base.data(), base.size()), package,
        iree_allocator_system(), &config));
    Digest out = {};
    IREE_EXPECT_OK(loom_serve_text_compute_model_fingerprint(
        storage_fp.data(), &config, preparation, iree_allocator_system(),
        out.data()));
    loom_serve_model_configuration_deinitialize(&config);
    return out;
  }

  void EvaluatePreparation(const loom_runtime_sources_t* sources,
                           iree_string_view_t source_path,
                           loom_runtime_preparation_t** out_preparation) {
    *out_preparation = nullptr;
    loomc_target_environment_t* target_env = nullptr;
    iree_vm_environment_t* vm_env = nullptr;
    IREE_ASSERT_OK(iree_status_from_loomc(loomc_target_environment_create_vm(
        loomc_allocator_from_iree(iree_allocator_system()), &target_env)));
    IREE_ASSERT_OK(
        iree_vm_environment_allocate(iree_allocator_system(), &vm_env));
    loom_runtime_compilation_report_t report = {};
    IREE_EXPECT_OK(loom_runtime_preparation_allocate(
        target_env, vm_env, sources, source_path, IREE_SV("prepare"),
        LOOM_RUNTIME_PREPARATION_FLAG_PARAMETERS, iree_vm_variant_span_empty(),
        iree_vm_variant_span_empty(), iree_vm_module_span_empty(), &report,
        iree_allocator_system(), out_preparation));
    iree_vm_environment_free(vm_env);
    loomc_target_environment_release(target_env);
  }

  std::unique_ptr<TempDir> dir_;
  Digest storage_fp_ = {};
};

TEST(PrefixDiskMergeTest, MergesServerDefaultsAndDeploymentOverrides) {
  // Zero-initialized server defaults + no deployment overrides -> disabled.
  {
    const loom_serve_text_prefix_disk_options_t zero_defaults = {};
    const loom_serve_text_configuration_t text = {};
    const auto merged =
        loom_serve_text_merge_prefix_disk_options(&zero_defaults, &text);
    EXPECT_EQ(merged.directory.size, 0u);
    EXPECT_EQ(merged.max_bytes, LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_BYTES);
    EXPECT_EQ(merged.min_tokens,
              LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MIN_TOKENS);
    EXPECT_EQ(merged.min_delta_tokens,
              LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MIN_DELTA_TOKENS);
  }

  // Zero-initialized server defaults + deployment prefix_cache_dir -> inherits
  // production defaults (64 GiB / 2048 / 1024) rather than 0.
  {
    const loom_serve_text_prefix_disk_options_t zero_defaults = {};
    loom_serve_text_configuration_t text = {};
    text.has_prefix_cache_dir = true;
    text.prefix_cache_dir = IREE_SV("/nvme/model");
    const auto merged =
        loom_serve_text_merge_prefix_disk_options(&zero_defaults, &text);
    EXPECT_EQ(std::string(merged.directory.data, merged.directory.size),
              "/nvme/model");
    EXPECT_EQ(merged.max_bytes, LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_BYTES);
    EXPECT_EQ(merged.min_tokens,
              LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MIN_TOKENS);
    EXPECT_EQ(merged.min_delta_tokens,
              LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MIN_DELTA_TOKENS);
  }

  // Server defaults with explicit min_tokens=0 are preserved when omitted in
  // deployment, and empty deployment prefix_cache_dir explicitly disables.
  {
    loom_serve_text_prefix_disk_options_t server_defaults =
        loom_serve_text_prefix_disk_options_default();
    server_defaults.directory = IREE_SV("/nvme/global");
    server_defaults.max_bytes = UINT64_C(32) << 30;
    server_defaults.min_tokens = 0;
    server_defaults.min_delta_tokens = 256;

    loom_serve_text_configuration_t inherit = {};
    const auto merged_inherit =
        loom_serve_text_merge_prefix_disk_options(&server_defaults, &inherit);
    EXPECT_EQ(
        std::string(merged_inherit.directory.data, merged_inherit.directory.size),
        "/nvme/global");
    EXPECT_EQ(merged_inherit.max_bytes, UINT64_C(32) << 30);
    EXPECT_EQ(merged_inherit.min_tokens, 0u);
    EXPECT_EQ(merged_inherit.min_delta_tokens, 256u);

    loom_serve_text_configuration_t disabled = {};
    disabled.has_prefix_cache_dir = true;
    disabled.prefix_cache_dir = iree_string_view_empty();
    const auto merged_disabled =
        loom_serve_text_merge_prefix_disk_options(&server_defaults, &disabled);
    EXPECT_EQ(merged_disabled.directory.size, 0u);

    loom_serve_text_configuration_t overridden = {};
    overridden.has_prefix_cache_dir = true;
    overridden.prefix_cache_dir = IREE_SV("/nvme/override");
    overridden.has_prefix_cache_max_bytes = true;
    overridden.prefix_cache_max_bytes = UINT64_C(8) << 30;
    overridden.has_prefix_cache_min_tokens = true;
    overridden.prefix_cache_min_tokens = 128;
    overridden.has_prefix_cache_min_delta_tokens = true;
    overridden.prefix_cache_min_delta_tokens = 64;
    const auto merged_override = loom_serve_text_merge_prefix_disk_options(
        &server_defaults, &overridden);
    EXPECT_EQ(std::string(merged_override.directory.data,
                          merged_override.directory.size),
              "/nvme/override");
    EXPECT_EQ(merged_override.max_bytes, UINT64_C(8) << 30);
    EXPECT_EQ(merged_override.min_tokens, 128u);
    EXPECT_EQ(merged_override.min_delta_tokens, 64u);
  }
}

TEST_F(ModelFingerprintTest, DeterministicAndInvariantToDirectoryLocation) {
  const Digest first = ComputeFromJson(DirectJson(), dir_->path(), storage_fp_);
  const Digest second =
      ComputeFromJson(DirectJson(), dir_->path(), storage_fp_);
  EXPECT_EQ(first, second);

  // Identical model files placed in a different directory produce the exact
  // same fingerprint.
  TempDir other_dir("loom-model-fp-other");
  PopulateFixture(other_dir);
  const Digest relocated =
      ComputeFromJson(DirectJson(), other_dir.path(), storage_fp_);
  EXPECT_EQ(first, relocated);
}

TEST_F(ModelFingerprintTest, SensitiveToStorageConfigAndOptions) {
  const Digest baseline =
      ComputeFromJson(DirectJson(), dir_->path(), storage_fp_);

  // (a) Storage geometry fingerprint change.
  Digest alt_storage = storage_fp_;
  alt_storage[17] ^= 0x01;
  EXPECT_NE(ComputeFromJson(DirectJson(), dir_->path(), alt_storage), baseline);

  // (b) Options JSON (preset / italian_profile / moe.top_k).
  const Digest opt1 = ComputeFromJson(
      DirectJson(R"(,"options":{"preset":"fast","moe":{"top_k":4}})"),
      dir_->path(), storage_fp_);
  const Digest opt2 = ComputeFromJson(
      DirectJson(R"(,"options":{"preset":"fast","moe":{"top_k":8}})"),
      dir_->path(), storage_fp_);
  const Digest opt3 = ComputeFromJson(
      DirectJson(R"(,"options":{"italian_profile":"v2"})"), dir_->path(),
      storage_fp_);
  EXPECT_NE(opt1, baseline);
  EXPECT_NE(opt2, baseline);
  EXPECT_NE(opt1, opt2);
  EXPECT_NE(opt3, baseline);

  // (c) context_capacity.
  const std::string ctx_json =
      R"({"name":"fp-model","definition":{"kind":"text",)"
      R"("prepare":"prepare.loom","control":"control.loom",)"
      R"("sources":["advance.loom","storage.loom"],)"
      R"("weights":"model.gguf","tokenizer":"tokenizer.json",)"
      R"("context_capacity":32768,"draft_depth":0}})";
  EXPECT_NE(ComputeFromJson(ctx_json, dir_->path(), storage_fp_), baseline);

  // (d) draft_depth.
  const std::string draft_json =
      R"({"name":"fp-model","definition":{"kind":"text",)"
      R"("prepare":"prepare.loom","control":"control.loom",)"
      R"("sources":["advance.loom","storage.loom"],)"
      R"("weights":"model.gguf","tokenizer":"tokenizer.json",)"
      R"("context_capacity":16384,"draft_depth":3}})";
  EXPECT_NE(ComputeFromJson(draft_json, dir_->path(), storage_fp_), baseline);
}

TEST_F(ModelFingerprintTest, SensitiveToProgramSourceAndTokenizerBytes) {
  const Digest baseline =
      ComputeFromJson(DirectJson(), dir_->path(), storage_fp_);

  // (e) prepare bytes.
  {
    TempDir alt("loom-fp-prep");
    PopulateFixture(alt);
    alt.WriteFile("prepare.loom", "prepare-program-v2");
    EXPECT_NE(ComputeFromJson(DirectJson(), alt.path(), storage_fp_), baseline);
  }
  // control bytes.
  {
    TempDir alt("loom-fp-ctrl");
    PopulateFixture(alt);
    alt.WriteFile("control.loom", "control-program-v2");
    EXPECT_NE(ComputeFromJson(DirectJson(), alt.path(), storage_fp_), baseline);
  }
  // source provider bytes.
  {
    TempDir alt("loom-fp-src");
    PopulateFixture(alt);
    alt.WriteFile("storage.loom", "storage-source-v2");
    EXPECT_NE(ComputeFromJson(DirectJson(), alt.path(), storage_fp_), baseline);
  }
  // (f) tokenizer bytes.
  {
    TempDir alt("loom-fp-tok");
    PopulateFixture(alt);
    alt.WriteFile("tokenizer.json", R"({"version":"2.0","model":{}})");
    EXPECT_NE(ComputeFromJson(DirectJson(), alt.path(), storage_fp_), baseline);
  }
}

TEST_F(ModelFingerprintTest, SensitiveToWeightsSizeHeadTailAndBasename) {
  const size_t kLargeSize = 200 * 1024;
  const std::string original = MakeLargeWeights(kLargeSize);
  const Digest baseline =
      ComputeFromJson(DirectJson(), dir_->path(), storage_fp_);

  // (g) File size change while keeping first 64 KiB and last 64 KiB identical!
  {
    TempDir alt("loom-fp-wsize");
    PopulateFixture(alt, kLargeSize);
    std::string resized = original.substr(0, 64 * 1024) +
                          std::string(original.size() - 128 * 1024 + 1, '\x22') +
                          original.substr(original.size() - 64 * 1024);
    alt.WriteFile("model.gguf", resized);
    EXPECT_NE(ComputeFromJson(DirectJson(), alt.path(), storage_fp_), baseline);
  }

  // (h) Single-byte change inside first 64 KiB.
  {
    TempDir alt("loom-fp-whead");
    PopulateFixture(alt, kLargeSize);
    std::string mutated = original;
    mutated[4096] ^= 0x01;
    alt.WriteFile("model.gguf", mutated);
    EXPECT_NE(ComputeFromJson(DirectJson(), alt.path(), storage_fp_), baseline);
  }

  // (i) Single-byte change inside last 64 KiB.
  {
    TempDir alt("loom-fp-wtail");
    PopulateFixture(alt, kLargeSize);
    std::string mutated = original;
    mutated[kLargeSize - 1024] ^= 0x01;
    alt.WriteFile("model.gguf", mutated);
    EXPECT_NE(ComputeFromJson(DirectJson(), alt.path(), storage_fp_), baseline);
  }

  // Basename change with identical bytes.
  {
    TempDir alt("loom-fp-wname");
    PopulateFixture(alt, kLargeSize);
    alt.WriteFile("renamed.gguf", original);
    EXPECT_NE(
        ComputeFromJson(DirectJson("", "renamed.gguf"), alt.path(), storage_fp_),
        baseline);
  }

  // Small (<= 64 KiB) and medium (64..128 KiB) weights files hash cleanly.
  {
    TempDir small_dir("loom-fp-wsmall");
    PopulateFixture(small_dir, 128);
    const Digest small_fp =
        ComputeFromJson(DirectJson(), small_dir.path(), storage_fp_);
    EXPECT_NE(small_fp, baseline);

    TempDir med_dir("loom-fp-wmed");
    PopulateFixture(med_dir, 96 * 1024);
    const Digest med_fp =
        ComputeFromJson(DirectJson(), med_dir.path(), storage_fp_);
    EXPECT_NE(med_fp, baseline);
    EXPECT_NE(med_fp, small_fp);
  }

  // Empty weights path (synthetic config) succeeds cleanly and differs.
  {
    loom_serve_model_configuration_t config = {};
    const std::string json = DirectJson();
    const std::string base = dir_->path().string();
    IREE_ASSERT_OK(loom_serve_model_configuration_initialize(
        iree_make_string_view(json.data(), json.size()),
        iree_make_string_view(base.data(), base.size()), nullptr,
        iree_allocator_system(), &config));
    iree_allocator_free(iree_allocator_system(),
                        (void*)config.text.weights.data);
    config.text.weights = iree_string_view_empty();
    Digest empty_weights_fp = {};
    IREE_ASSERT_OK(loom_serve_text_compute_model_fingerprint(
        storage_fp_.data(), &config, nullptr, iree_allocator_system(),
        empty_weights_fp.data()));
    EXPECT_NE(empty_weights_fp, baseline);
    loom_serve_model_configuration_deinitialize(&config);
  }
}

TEST_F(ModelFingerprintTest, HandlesZeroByteDirectoryAndFifoWeightPaths) {
  const Digest baseline =
      ComputeFromJson(DirectJson(), dir_->path(), storage_fp_);

  // 0-byte weight file hashes cleanly and differs from non-empty and empty
  // paths.
  {
    TempDir zero_dir("loom-fp-wzero");
    PopulateFixture(zero_dir);
    zero_dir.WriteFile("model.gguf", "");
    const Digest zero_fp =
        ComputeFromJson(DirectJson(), zero_dir.path(), storage_fp_);
    EXPECT_NE(zero_fp, baseline);

    loom_serve_model_configuration_t config = {};
    const std::string json = DirectJson();
    const std::string base = zero_dir.path().string();
    IREE_ASSERT_OK(loom_serve_model_configuration_initialize(
        iree_make_string_view(json.data(), json.size()),
        iree_make_string_view(base.data(), base.size()), nullptr,
        iree_allocator_system(), &config));
    iree_allocator_free(iree_allocator_system(),
                        (void*)config.text.weights.data);
    config.text.weights = iree_string_view_empty();
    Digest empty_path_fp = {};
    IREE_ASSERT_OK(loom_serve_text_compute_model_fingerprint(
        storage_fp_.data(), &config, nullptr, iree_allocator_system(),
        empty_path_fp.data()));
    EXPECT_NE(zero_fp, empty_path_fp);
    loom_serve_model_configuration_deinitialize(&config);
  }

  // Directory-valued direct text->weights works cleanly and recursively hashes
  // nested shard files.
  {
    TempDir dir_weights("loom-fp-wdir");
    PopulateFixture(dir_weights);
    dir_weights.WriteFile("shards/model-00001.safetensors", "shard-one-v1");
    dir_weights.WriteFile("shards/nested/model-00002.safetensors",
                          "shard-two-v1");
    const std::string dir_json = DirectJson("", "shards");
    const Digest dir_fp1 =
        ComputeFromJson(dir_json, dir_weights.path(), storage_fp_);
    EXPECT_NE(dir_fp1, baseline);

    dir_weights.WriteFile("shards/nested/model-00002.safetensors",
                          "shard-two-v2");
    const Digest dir_fp2 =
        ComputeFromJson(dir_json, dir_weights.path(), storage_fp_);
    EXPECT_NE(dir_fp2, dir_fp1);
  }

  // FIFO (named pipe) parameter path must fail immediately with
  // INVALID_ARGUMENT instead of blocking in open().
  {
    TempDir fifo_dir("loom-fp-wfifo");
    PopulateFixture(fifo_dir);
    const auto fifo_path = fifo_dir.path() / "weights.fifo";
    ASSERT_EQ(mkfifo(fifo_path.c_str(), 0600), 0);
    loom_serve_model_configuration_t config = {};
    const std::string json = DirectJson("", "weights.fifo");
    const std::string base = fifo_dir.path().string();
    IREE_ASSERT_OK(loom_serve_model_configuration_initialize(
        iree_make_string_view(json.data(), json.size()),
        iree_make_string_view(base.data(), base.size()), nullptr,
        iree_allocator_system(), &config));
    Digest out = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_compute_model_fingerprint(storage_fp_.data(), &config,
                                                  nullptr,
                                                  iree_allocator_system(),
                                                  out.data()));
    loom_serve_model_configuration_deinitialize(&config);
  }
}

TEST_F(ModelFingerprintTest,
       SensitiveToPreparationWeightsPolicyAndDraftWeights) {
  constexpr const char* kPrepareProgram = R"(
func.decl import("prepare") @stage(%root: buffer, %tag: i64) -> (i32)
func.decl import("prepare") @source(%directory: buffer, %path: buffer) -> (i32)
func.decl import("prepare") @parameter(%stage: i32, %binding: i32, %input: i32, %source: i32, %policy: buffer)

func.def public @prepare() {
  %root = buffer.constant utf8("prefill") : buffer
  %tag = scalar.constant 0 : i64
  %stage = func.call @stage(%root, %tag) : (buffer, i64) -> (i32)
  %empty = buffer.constant utf8("") : buffer
  %main = buffer.constant utf8("model.gguf") : buffer
  %draft = buffer.constant utf8("draft.gguf") : buffer
  %s0 = func.call @source(%empty, %main) : (buffer, buffer) -> (i32)
  %s1 = func.call @source(%empty, %draft) : (buffer, buffer) -> (i32)
  %policy = buffer.constant utf8("weights.loom") : buffer
  %b0 = scalar.constant 0 : i32
  %i0 = scalar.constant 0 : i32
  %i1 = scalar.constant 1 : i32
  func.call @parameter(%stage, %b0, %i0, %s0, %policy) : (i32, i32, i32, i32, buffer)
  func.call @parameter(%stage, %b0, %i1, %s1, %policy) : (i32, i32, i32, i32, buffer)
  func.return
}
)";

  const auto run_with_files = [&](const std::string& weights_policy,
                                  const std::string& draft_bytes) -> Digest {
    TempDir pdir("loom-fp-prep-live");
    PopulateFixture(pdir);
    pdir.WriteFile("prepare.loom", kPrepareProgram);
    pdir.WriteFile("advance.loom", "// valid empty advance module\n");
    pdir.WriteFile("storage.loom", "// valid empty storage module\n");
    pdir.WriteFile("weights.loom", weights_policy);
    pdir.WriteFile("draft.gguf", draft_bytes);
    loom_serve_model_configuration_t config = {};
    const std::string json = DirectJson();
    const std::string base = pdir.path().string();
    IREE_EXPECT_OK(loom_serve_model_configuration_initialize(
        iree_make_string_view(json.data(), json.size()),
        iree_make_string_view(base.data(), base.size()), nullptr,
        iree_allocator_system(), &config));
    loom_runtime_preparation_t* prep = nullptr;
    EvaluatePreparation(&config.sources, config.sources.prepare, &prep);
    EXPECT_NE(prep, nullptr);
    Digest out = {};
    IREE_EXPECT_OK(loom_serve_text_compute_model_fingerprint(
        storage_fp_.data(), &config, prep, iree_allocator_system(),
        out.data()));
    loom_runtime_preparation_free(prep);
    loom_serve_model_configuration_deinitialize(&config);
    return out;
  };

  const Digest base_fp = run_with_files("weights-policy-v1", "draft-v1");
  EXPECT_EQ(base_fp, run_with_files("weights-policy-v1", "draft-v1"));
  // Mutating weights.loom (which is only named by prepare.loom's parameter
  // policy, not in configuration.sources) must change model_fingerprint.
  EXPECT_NE(base_fp, run_with_files("weights-policy-v2", "draft-v1"));
  // Mutating bound draft_weights must change model_fingerprint.
  EXPECT_NE(base_fp, run_with_files("weights-policy-v1", "draft-v2"));
}

TEST_F(ModelFingerprintTest, SupportsCardBackedAndPackageDeployments) {
  // Card-backed deployment with providers, tokenizer, config, and parameter
  // shards.
  const auto build_card_fp = [&](const std::string& provider_body,
                                 const std::string& shard_body,
                                 const std::string& tok_body,
                                 const std::string& cfg_json) -> Digest {
    TempDir cdir("loom-fp-card");
    cdir.WriteFile("model.loom", provider_body);
    cdir.WriteFile("shard0.irpa", shard_body);
    cdir.WriteFile("tok.json", tok_body);
    const std::string card =
        R"({"schema_version":1,"model":{"id":"test/card","name":"Card"},)"
        R"("programs":{"p":{"inputs":["model.loom"],"libraries":[],"config":)" +
        cfg_json +
        R"(}},"services":{"serve":{"kind":"text","version":2}},)"
        R"("variants":{"v":{"services":{"serve":{"programs":["p"],)"
        R"("parameters":{"weights":{"files":["shard0.irpa"]}},)"
        R"("tokenizers":{"text":{"path":"tok.json","format":"huggingface-json"}}}}}},)"
        R"("presets":{"default":{"service":"serve","variant":"v","programs":"p"}}})";
    const auto card_path = cdir.WriteFile("model.json", card);
    loom_serve_model_configuration_t config = {};
    const std::string p = card_path.string();
    IREE_EXPECT_OK(loom_serve_model_configuration_load(
        iree_make_string_view(p.data(), p.size()), iree_string_view_empty(),
        iree_allocator_system(), &config));
    Digest out = {};
    IREE_EXPECT_OK(loom_serve_text_compute_model_fingerprint(
        storage_fp_.data(), &config, nullptr, iree_allocator_system(),
        out.data()));
    loom_serve_model_configuration_deinitialize(&config);
    return out;
  };
  const Digest card_base =
      build_card_fp("prog-a", "weights-a", "tok-a", R"({"k":1})");
  EXPECT_EQ(card_base,
            build_card_fp("prog-a", "weights-a", "tok-a", R"({"k":1})"));
  EXPECT_NE(card_base,
            build_card_fp("prog-b", "weights-a", "tok-a", R"({"k":1})"));
  EXPECT_NE(card_base,
            build_card_fp("prog-a", "weights-b", "tok-a", R"({"k":1})"));
  EXPECT_NE(card_base,
            build_card_fp("prog-a", "weights-a", "tok-b", R"({"k":1})"));
  EXPECT_NE(card_base,
            build_card_fp("prog-a", "weights-a", "tok-a", R"({"k":2})"));

  // Package-backed uploaded deployment (sources + tokenizer in package,
  // weights on server-local filesystem).
  const std::string weights_abs = (dir_->path() / "model.gguf").string();
  const auto build_pkg_fp = [&](const std::string& src_body) -> Digest {
    const std::string prep = "pkg-prep";
    const std::string ctrl = "pkg-ctrl";
    const std::string tok = "pkg-tok";
    const loom_runtime_package_file_t files[] = {
        {IREE_SV("prepare.loom"),
         iree_make_const_byte_span(prep.data(), prep.size())},
        {IREE_SV("control.loom"),
         iree_make_const_byte_span(ctrl.data(), ctrl.size())},
        {IREE_SV("advance.loom"),
         iree_make_const_byte_span(src_body.data(), src_body.size())},
        {IREE_SV("storage.loom"),
         iree_make_const_byte_span("s", 1)},
        {IREE_SV("tokenizer.json"),
         iree_make_const_byte_span(tok.data(), tok.size())},
    };
    loom_runtime_package_t* pkg = nullptr;
    IREE_EXPECT_OK(loom_runtime_package_create(
        IREE_SV("model.json"), IREE_ARRAYSIZE(files), files,
        iree_allocator_system(), &pkg));
    const Digest fp = ComputeFromJson(DirectJson("", weights_abs), {},
                                      storage_fp_, pkg);
    loom_runtime_package_release(pkg);
    return fp;
  };
  EXPECT_NE(build_pkg_fp("source-1"), build_pkg_fp("source-2"));

  // Package-relative text->image.assets file contents are hashed (not just the
  // locator string).
  const auto build_pkg_image_fp = [&](const std::string& asset_body) -> Digest {
    const std::string prep = "pkg-prep";
    const std::string ctrl = "pkg-ctrl";
    const std::string tok = "pkg-tok";
    const std::string vprep = "vis-prep";
    const std::string vctrl = "vis-ctrl";
    const loom_runtime_package_file_t files[] = {
        {IREE_SV("prepare.loom"),
         iree_make_const_byte_span(prep.data(), prep.size())},
        {IREE_SV("control.loom"),
         iree_make_const_byte_span(ctrl.data(), ctrl.size())},
        {IREE_SV("advance.loom"), iree_make_const_byte_span("a", 1)},
        {IREE_SV("storage.loom"), iree_make_const_byte_span("s", 1)},
        {IREE_SV("tokenizer.json"),
         iree_make_const_byte_span(tok.data(), tok.size())},
        {IREE_SV("vision/prepare.loom"),
         iree_make_const_byte_span(vprep.data(), vprep.size())},
        {IREE_SV("vision/control.loom"),
         iree_make_const_byte_span(vctrl.data(), vctrl.size())},
        {IREE_SV("vision/assets/sub/mmproj.bin"),
         iree_make_const_byte_span(asset_body.data(), asset_body.size())},
    };
    loom_runtime_package_t* pkg = nullptr;
    IREE_EXPECT_OK(loom_runtime_package_create(
        IREE_SV("model.json"), IREE_ARRAYSIZE(files), files,
        iree_allocator_system(), &pkg));
    const std::string json = DirectJson(
        R"(,"image":{"prepare":"vision/prepare.loom","control":"vision/control.loom","assets":"vision/assets"})",
        weights_abs);
    const Digest fp = ComputeFromJson(json, {}, storage_fp_, pkg);
    loom_runtime_package_release(pkg);
    return fp;
  };
  EXPECT_NE(build_pkg_image_fp("pkg-asset-v1"),
            build_pkg_image_fp("pkg-asset-v2"));
}

TEST_F(ModelFingerprintTest, MultimodalCardWithOptionalVisionScope) {
  constexpr const char* kCardPrepareProgram = R"(
func.decl import("prepare") @stage(%root: buffer, %tag: i64) -> (i32)
func.decl import("prepare") @source_scope(%scope: buffer) -> (i32)
func.decl import("prepare") @parameter(%stage: i32, %binding: i32, %input: i32, %source: i32, %policy: buffer)

func.def public @text_prepare_v2() {
  %root = buffer.constant utf8("prefill") : buffer
  %tag = scalar.constant 0 : i64
  %stage = func.call @stage(%root, %tag) : (buffer, i64) -> (i32)
  %scope = buffer.constant utf8("model") : buffer
  %s0 = func.call @source_scope(%scope) : (buffer) -> (i32)
  %policy = buffer.constant utf8("weights.loom") : buffer
  %b0 = scalar.constant 0 : i32
  %i0 = scalar.constant 0 : i32
  func.call @parameter(%stage, %b0, %i0, %s0, %policy) : (i32, i32, i32, i32, buffer)
  func.return
}
)";

  const auto compute_card = [&](bool write_vision,
                                const std::string& vision_bytes,
                                const std::string& image_options,
                                bool use_preparation) -> Digest {
    TempDir cdir("loom-fp-mm-card");
    cdir.WriteFile("prepare.loom", kCardPrepareProgram);
    cdir.WriteFile("weights.loom", "card-weights-policy-v1");
    cdir.WriteFile("model.safetensors", "primary-text-weights");
    cdir.WriteFile("tokenizer.json", R"({"version":"1.0"})");
    if (write_vision) {
      cdir.WriteFile("vision.safetensors", vision_bytes);
    }
    const std::string card =
        R"({"schema_version":1,"model":{"id":"test/mm","name":"MM"},)"
        R"("programs":{"source":{"inputs":[{"path":"prepare.loom","data":["weights.loom"]}],"libraries":[]}},)"
        R"("services":{"chat":{"kind":"text","version":2,"components":{"image":{"version":1,"options":["patch"]}}}},)"
        R"("variants":{"v":{"services":{"chat":{"programs":["source"],)"
        R"("parameters":{"model":{"files":["model.safetensors"]},"vision":{"files":["vision.safetensors"]}},)"
        R"("tokenizers":{"text":{"path":"tokenizer.json","format":"huggingface-json"}}}}}},)"
        R"("presets":{"default":{"service":"chat","variant":"v","programs":"source",)"
        R"("components":{"image":{"options":)" +
        image_options + R"(}}}}})";
    const auto card_path = cdir.WriteFile("image.card.json", card);
    loom_serve_model_configuration_t config = {};
    const std::string p = card_path.string();
    IREE_EXPECT_OK(loom_serve_model_configuration_load(
        iree_make_string_view(p.data(), p.size()), iree_string_view_empty(),
        iree_allocator_system(), &config));
    loom_runtime_preparation_t* prep = nullptr;
    if (use_preparation) {
      EvaluatePreparation(&config.sources, IREE_SV("prepare.loom"), &prep);
      EXPECT_NE(prep, nullptr);
    }
    Digest out = {};
    IREE_EXPECT_OK(loom_serve_text_compute_model_fingerprint(
        storage_fp_.data(), &config, prep, iree_allocator_system(),
        out.data()));
    loom_runtime_preparation_free(prep);
    loom_serve_model_configuration_deinitialize(&config);
    return out;
  };

  // Absent optional "vision" weights must NOT fail primary text registration
  // (both with evaluated preparation and with null preparation).
  const Digest absent_prep = compute_card(false, "", R"({"patch":14})", true);
  const Digest present_prep =
      compute_card(true, "vision-v1", R"({"patch":14})", true);
  const Digest present_v2_prep =
      compute_card(true, "vision-v2", R"({"patch":14})", true);
  const Digest alt_opt_prep =
      compute_card(false, "", R"({"patch":16})", true);
  EXPECT_NE(absent_prep, present_prep);
  EXPECT_NE(present_prep, present_v2_prep);
  EXPECT_NE(absent_prep, alt_opt_prep);

  const Digest absent_null = compute_card(false, "", R"({"patch":14})", false);
  const Digest present_null =
      compute_card(true, "vision-v1", R"({"patch":14})", false);
  EXPECT_NE(absent_null, present_null);
}

TEST_F(ModelFingerprintTest, SensitiveToOptionalVisionImageComponent) {
  const Digest without_image =
      ComputeFromJson(DirectJson(), dir_->path(), storage_fp_);
  const std::string with_image_json = DirectJson(
      R"(,"image":{"prepare":"vision/prepare.loom","control":"vision/control.loom","assets":"vision/assets","options":{"patch":14}})");

  // Missing optional vision files hash explicit "absent" markers rather than
  // failing primary text registration.
  const Digest missing_vision =
      ComputeFromJson(with_image_json, dir_->path(), storage_fp_);
  EXPECT_NE(missing_vision, without_image);

  dir_->WriteFile("vision/prepare.loom", "vis-prep-v1");
  dir_->WriteFile("vision/control.loom", "vis-ctrl-v1");
  dir_->WriteFile("vision/assets/mmproj.gguf", "mmproj-v1");
  const Digest with_image =
      ComputeFromJson(with_image_json, dir_->path(), storage_fp_);
  EXPECT_NE(with_image, without_image);
  EXPECT_NE(with_image, missing_vision);

  // Nested subdirectory files inside vision/assets are traversed recursively.
  dir_->WriteFile("vision/assets/nested/sub.bin", "nested-v1");
  const Digest with_nested =
      ComputeFromJson(with_image_json, dir_->path(), storage_fp_);
  EXPECT_NE(with_nested, with_image);

  dir_->WriteFile("vision/assets/nested/sub.bin", "nested-v2");
  const Digest with_nested_v2 =
      ComputeFromJson(with_image_json, dir_->path(), storage_fp_);
  EXPECT_NE(with_nested_v2, with_nested);

  // Mutating top-level vision asset file changes fingerprint.
  dir_->WriteFile("vision/assets/mmproj.gguf", "mmproj-v2");
  EXPECT_NE(ComputeFromJson(with_image_json, dir_->path(), storage_fp_),
            with_nested_v2);

  // Mutating image options changes fingerprint.
  const std::string alt_opt_json = DirectJson(
      R"(,"image":{"prepare":"vision/prepare.loom","control":"vision/control.loom","assets":"vision/assets","options":{"patch":16}})");
  EXPECT_NE(ComputeFromJson(alt_opt_json, dir_->path(), storage_fp_),
            ComputeFromJson(with_image_json, dir_->path(), storage_fp_));

  // Real I/O errors (e.g., EACCES) in optional image.assets must propagate
  // rather than being swallowed as "absent".
  if (geteuid() != 0) {
    const auto locked = dir_->path() / "vision/assets/locked.bin";
    dir_->WriteFile("vision/assets/locked.bin", "secret");
    ASSERT_EQ(chmod(locked.c_str(), 0000), 0);
    loom_serve_model_configuration_t config = {};
    const std::string base = dir_->path().string();
    IREE_ASSERT_OK(loom_serve_model_configuration_initialize(
        iree_make_string_view(with_image_json.data(), with_image_json.size()),
        iree_make_string_view(base.data(), base.size()), nullptr,
        iree_allocator_system(), &config));
    Digest out = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_PERMISSION_DENIED,
        loom_serve_text_compute_model_fingerprint(storage_fp_.data(), &config,
                                                  nullptr,
                                                  iree_allocator_system(),
                                                  out.data()));
    loom_serve_model_configuration_deinitialize(&config);
    chmod(locked.c_str(), 0600);
    std::filesystem::remove(locked);
  }
}

TEST_F(ModelFingerprintTest, FailsCleanlyOnMissingFiles) {
  loom_serve_model_configuration_t config = {};
  const std::string json = DirectJson("", "does_not_exist.gguf");
  const std::string base = dir_->path().string();
  IREE_ASSERT_OK(loom_serve_model_configuration_initialize(
      iree_make_string_view(json.data(), json.size()),
      iree_make_string_view(base.data(), base.size()), nullptr,
      iree_allocator_system(), &config));
  Digest out = {};
  iree::Status status(loom_serve_text_compute_model_fingerprint(
      storage_fp_.data(), &config, nullptr, iree_allocator_system(),
      out.data()));
  EXPECT_FALSE(status.ok());
  loom_serve_model_configuration_deinitialize(&config);
}

TEST_F(ModelFingerprintTest, InvariantToDynamicPoolCapacityBinding) {
  auto make_prep_program = [](const std::string& key, int64_t value) {
    return std::string(R"(
func.decl import("prepare") @stage(%root: buffer, %tag: i64) -> (i32)
func.decl import("prepare") @config_i64(%stage: i32, %key: buffer, %value: i64)
func.decl import("prepare") @source_scope(%scope: buffer) -> (i32)
func.decl import("prepare") @parameter(%stage: i32, %binding: i32, %input: i32, %source: i32, %policy: buffer)

func.def public @text_prepare_v2() {
  %root = buffer.constant utf8("prefill") : buffer
  %tag = scalar.constant 0 : i64
  %stage = func.call @stage(%root, %tag) : (buffer, i64) -> (i32)
  %k = buffer.constant utf8(")") +
           key + R"(") : buffer
  %v = scalar.constant )" +
           std::to_string(value) + R"( : i64
  func.call @config_i64(%stage, %k, %v) : (i32, buffer, i64)
  %scope = buffer.constant utf8("model") : buffer
  %s0 = func.call @source_scope(%scope) : (buffer) -> (i32)
  %policy = buffer.constant utf8("weights.loom") : buffer
  %b0 = scalar.constant 0 : i32
  %i0 = scalar.constant 0 : i32
  func.call @parameter(%stage, %b0, %i0, %s0, %policy) : (i32, i32, i32, i32, buffer)
  func.return
}
)";
  };

  dir_->WriteFile("weights.loom", "weights-policy-v1");
  // Keep the static prepare.loom source identical on disk across calls, and
  // pass separately evaluated preparations whose stage config bindings differ
  // only in dynamic pool_capacity (which scales with --memory_bytes).
  const auto eval_with_binding = [&](const std::string& key,
                                     int64_t value) -> Digest {
    TempDir pdir("loom-fp-pool-cap");
    pdir.WriteFile("prepare_eval.loom", make_prep_program(key, value));
    pdir.WriteFile("weights.loom", "weights-policy-v1");
    pdir.WriteFile("model.gguf", "weights-bytes-v1");
    pdir.WriteFile("tokenizer.json", R"({"version":"1.0"})");
    const std::string eval_card =
        R"({"schema_version":1,"model":{"id":"test/pool","name":"Pool"},)"
        R"("programs":{"source":{"inputs":[{"path":"prepare_eval.loom","data":["weights.loom"]}],"libraries":[]}},)"
        R"("services":{"chat":{"kind":"text","version":2}},)"
        R"("variants":{"v":{"services":{"chat":{"programs":["source"],)"
        R"("parameters":{"model":{"files":["model.gguf"]}},)"
        R"("tokenizers":{"text":{"path":"tokenizer.json","format":"huggingface-json"}}}}}},)"
        R"("presets":{"default":{"service":"chat","variant":"v","programs":"source"}}})";
    const auto eval_card_path = pdir.WriteFile("eval.card.json", eval_card);
    loom_serve_model_configuration_t eval_cfg = {};
    const std::string ep = eval_card_path.string();
    IREE_EXPECT_OK(loom_serve_model_configuration_load(
        iree_make_string_view(ep.data(), ep.size()), iree_string_view_empty(),
        iree_allocator_system(), &eval_cfg));
    loom_runtime_preparation_t* prep = nullptr;
    EvaluatePreparation(&eval_cfg.sources, IREE_SV("prepare_eval.loom"), &prep);
    EXPECT_NE(prep, nullptr);

    // Fingerprint against the fixed base DirectJson config so only |prep|
    // varies between calls.
    loom_serve_model_configuration_t base_cfg = {};
    const std::string base_json = DirectJson();
    const std::string base_dir = dir_->path().string();
    IREE_EXPECT_OK(loom_serve_model_configuration_initialize(
        iree_make_string_view(base_json.data(), base_json.size()),
        iree_make_string_view(base_dir.data(), base_dir.size()), nullptr,
        iree_allocator_system(), &base_cfg));
    Digest out = {};
    IREE_EXPECT_OK(loom_serve_text_compute_model_fingerprint(
        storage_fp_.data(), &base_cfg, prep, iree_allocator_system(),
        out.data()));
    loom_runtime_preparation_free(prep);
    loom_serve_model_configuration_deinitialize(&base_cfg);
    loom_serve_model_configuration_deinitialize(&eval_cfg);
    return out;
  };

  // Varying dynamic pool_capacity (e.g. changing --memory_bytes 110GB -> 100GB)
  // must preserve model_fingerprint so persisted .loomkv snapshots stay valid.
  const Digest fp_pool_a =
      eval_with_binding("flash_next.pool_capacity", 1048576);
  const Digest fp_pool_b =
      eval_with_binding("flash_next.pool_capacity", 851968);
  EXPECT_EQ(fp_pool_a, fp_pool_b);

  const Digest fp_bare_a = eval_with_binding("pool_capacity", 65536);
  const Digest fp_bare_b = eval_with_binding("pool_capacity", 32768);
  EXPECT_EQ(fp_bare_a, fp_bare_b);

  // Non-pool stage bindings must still invalidate the fingerprint.
  const Digest fp_ctx_a =
      eval_with_binding("flash_next.context_capacity", 262144);
  const Digest fp_ctx_b =
      eval_with_binding("flash_next.context_capacity", 1048576);
  EXPECT_NE(fp_ctx_a, fp_ctx_b);
}

}  // namespace
