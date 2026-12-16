// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/telemetry/stream.h"
#include "loom/serve/server/registry.h"
#include "loom/serve/server/router.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/prefix_disk_store.h"
#include "loom/serve/service/text/service.h"
#include "loom/serve/service/text/service_test_fixture.h"
#include "loom/serve/testing/http_harness.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/serve/transport/http/server.h"
#include "loom/service/text/telemetry.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;
using loom_serve::testing::text::StalledClient;

class PrefixServiceTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 2;
    return options;
  }

  void ExpectResponse(const std::string& response, const std::string& prompt,
                      size_t limit, size_t cached) {
    EXPECT_EQ(Content(response), Oracle::Complete(prompt, limit));
    EXPECT_NE(
        response.find("\"cached_tokens\":" + std::to_string(cached) + "}"),
        std::string::npos)
        << response;
    EXPECT_NE(response.find(
                  "\"prompt_tokens\":" + std::to_string(prompt.size()) + ","),
              std::string::npos)
        << response;
  }

  // An agent client replays its history without the reply's exact generated
  // text (for example, it drops reasoning), so the resident row cannot
  // continue and each turn replays. Returns the cached counts of three turns.
  std::vector<size_t> ReplayedAgentTurns() {
    std::vector<size_t> cached;
    std::string messages = Message("user", "abxabbxaxabb");
    std::string rendered = "abxabbxaxabb";
    for (const char* next : {"b", "a", "x"}) {
      const auto response = Read(Send(Request(messages, 2)));
      EXPECT_EQ(Content(response), Oracle::Complete(rendered, 2));
      const size_t begin = response.find("\"cached_tokens\":");
      EXPECT_NE(begin, std::string::npos) << response;
      cached.push_back(begin == std::string::npos
                           ? SIZE_MAX
                           : std::stoul(response.substr(begin + 16)));
      // Any reply text other than the generated one forces a replay.
      const std::string reply = Content(response) == "xx" ? "aa" : "xx";
      messages += "," + Message("assistant", reply) + "," +
                  Message("user", next);
      rendered += reply + "#" + next;
    }
    return cached;
  }
};

class RegisteredPrefixServiceTest : public PrefixServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  void StartManagedWithPrefixDisk(
      const loom_serve_text_prefix_disk_options_t& prefix_disk) {
    ASSERT_EQ(model_, nullptr);
    prefix_disk_dir_storage_ =
        prefix_disk.directory.size
            ? std::string(prefix_disk.directory.data,
                          prefix_disk.directory.size)
            : std::string();
    auto options_copy = prefix_disk;
    http_.Start([this, options_copy]() -> iree_status_t {
      auto disk = options_copy;
      if (!prefix_disk_dir_storage_.empty()) {
        disk.directory = iree_make_string_view(prefix_disk_dir_storage_.data(),
                                               prefix_disk_dir_storage_.size());
      }
      const loom_serve_model_registration_options_t options = {
          .device_group = group_,
          .heartbeat_interval = 0,
          .prefix_disk = disk,
      };
      loom_serve_registry_t* registry = nullptr;
      IREE_RETURN_IF_ERROR(loom_serve_registry_allocate(
          0, nullptr, 3, loom_serve_model_registration_factory(&options),
          host_allocator_, &registry));
      iree_status_t status = loom_serve_router_run(
          loom_runtime_host_executor(host_), server_, registry,
          {
              .request_quota = 16,
              .holding_capacity = 8,
              .resources = {.device_group = group_},
          },
          host_allocator_);
      return iree_status_join(status, loom_serve_registry_free(registry));
    });
  }

  static bool ParseMetricValue(const std::string& metrics,
                               const std::string& metric_name,
                               const std::string& model_name,
                               uint64_t* out_value) {
    const std::string prefix =
        "\n" + metric_name + "{model=\"" + model_name + "\",kind=\"text\"";
    const size_t pos = metrics.find(prefix);
    if (pos == std::string::npos) {
      return false;
    }
    const size_t close = metrics.find("} ", pos);
    if (close == std::string::npos) {
      return false;
    }
    const size_t end = metrics.find('\n', close + 2);
    if (end == std::string::npos) {
      return false;
    }
    *out_value = std::stoull(metrics.substr(close + 2, end - (close + 2)));
    return true;
  }

  std::string WaitForMetricAtLeast(const std::string& metric_name,
                                   const std::string& model_name,
                                   uint64_t threshold) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    std::string metrics;
    while (std::chrono::steady_clock::now() < deadline) {
      metrics = Read(Send("", "", "/metrics", "GET"));
      uint64_t value = 0;
      if (ParseMetricValue(metrics, metric_name, model_name, &value) &&
          value >= threshold) {
        return metrics;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return metrics;
  }

  std::string prefix_disk_dir_storage_;
};

class SinglePrefixServiceTest : public PrefixServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = PrefixServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 1;
    return options;
  }
};

class PrefixCaptureRetirementTest
    : public PrefixServiceTest,
      public ::testing::WithParamInterface<iree_host_size_t> {};

TEST_F(PrefixServiceTest, SharesActiveSourceWithIndependentDivergentRequests) {
  Start(4);
  StalledClient source;
  ASSERT_NO_FATAL_FAILURE(
      source.Send(server_, Request(Message("user", "abxabbxa"), 25)));
  const std::string held =
      R"("phase":"idle","queued_requests":0,"active_requests":1)";
  WaitModelState("fixture-text", held);

  // A real carrier-held source remains active with an outstanding completion
  // reservation. The cached first page is already usable by unrelated peers.
  for (const auto& [prompt, cached] :
       std::vector<std::pair<std::string, size_t>>{
           {"abxaxbb", 4}, {"abxa", 0}, {"abxax", 4}, {"axb", 0}}) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 3))), prompt, 3,
                   cached);
    WaitModelState("fixture-text", held);
  }

  // Cancelling the original row does not cancel an independently retained
  // immutable endpoint or change the tokens selected from another branch.
  ASSERT_NO_FATAL_FAILURE(source.Close());
  WaitModelState("fixture-text",
                 R"("phase":"idle","queued_requests":0,"active_requests":0)");
  ExpectResponse(Read(Send(Request(Message("user", "abxabx"), 3))), "abxabx", 3,
                 4);
  const auto log =
      Read(Send("", "X-Loom-Model: fixture-text\r\n", "/logz", "GET"));
  EXPECT_NE(log.find(R"("event":"prefix_capture")"), std::string::npos) << log;
}

TEST_F(PrefixServiceTest, PreservesNamedCompletedHistoryAfterAutomaticReuse) {
  Start(4);
  ExpectResponse(Read(Send(Request(Message("user", "abxabb"), 2))), "abxabb", 2,
                 0);
  const std::string prompt = "abxaxa";
  const auto first = Read(
      Send(Request(Message("user", prompt), 3), "X-Loom-Session: branch\r\n"));
  ExpectResponse(first, prompt, 3, 4);
  const std::string output = Content(first);
  const auto next = Read(Send(
      Request(Message("user", prompt) + "," + Message("assistant", output) +
                  "," + Message("user", "b"),
              3),
      "X-Loom-Session: branch\r\n"));
  ExpectResponse(next, prompt + output + "#b", 3, prompt.size() + 2);
}

TEST_F(PrefixServiceTest, LruEvictionKeepsRecentlyUsedAncestor) {
  Start(4);
  auto run = [&](const std::string& prompt, size_t cached) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2,
                   cached);
  };
  run("abxabb", 0);
  run("baxaxx", 0);
  run("abxaxx", 4);
  run("xabaax", 0);
  run("abxaab", 4);
  run("baxaxb", 0);
}

TEST_F(PrefixServiceTest, SpareEndpointRetainsSharedAndLateFrontiers) {
  Start(4);
  const std::string initial = "abxabbxaxabbax";
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 0);
  // The natural four-token frontier serves an earlier divergent request,
  // while the twelve-token frontier skips replay on the longer branch.
  const std::string short_branch = "abxaxbb";
  ExpectResponse(Read(Send(Request(Message("user", short_branch), 2))),
                 short_branch, 2, 4);
  const std::string long_branch = "abxabbxaxabbxx";
  ExpectResponse(Read(Send(Request(Message("user", long_branch), 2))),
                 long_branch, 2, 12);
}

TEST_F(PrefixServiceTest, DescendantsDoNotEvictCoveredBranches) {
  Start(4);
  const std::pair<std::string, size_t> cases[] = {
      {"abxabbxaxabbax", 0},
      {"baxaxabbxabbax", 0},
      {"abxabbxaxabbxx", 12},
      {"baxaxabbxabbxx", 4},
  };
  for (const auto& [prompt, cached] : cases) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2,
                   cached);
  }
}

TEST_F(SinglePrefixServiceTest, KeepsSharedAncestorWithoutSpareCapacity) {
  Start(4);
  const std::pair<std::string, size_t> cases[] = {
      {"abxabbxaxabbax", 0},
      {"abxabbxaxabbxx", 4},
      {"abxaxbb", 4},
  };
  for (const auto& [prompt, cached] : cases) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2,
                   cached);
  }
}

TEST_F(PrefixServiceTest, PressureReplaysWhenSelectedPrefixCannotFit) {
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto options = ModelOptions();
  options.pool_capacity = 16;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  // A partial two-page endpoint consumes six tokens. Restoring a full-pool
  // request would need its shared partial tail plus a private replacement.
  // Dropping the optional prefix makes all sixteen positions available.
  Start(3);
  ExpectResponse(Read(Send(Request(Message("user", "abxabxabb"), 1))),
                 "abxabxabb", 1, 0);
  ExpectResponse(Read(Send(Request(Message("user", "abxabxabab"), 7))),
                 "abxabxabab", 7, 0);
}

TEST_F(RegisteredPrefixServiceTest,
       DynamicDeclarationReservesIndependentEndpointQuotas) {
  StartManaged();
  std::string declaration =
      Declaration("fixture-text", directory_, "open",
                  R"(,"prefix_cache_capacity":2,"session_cache_capacity":2)");
  ASSERT_EQ(
      Read(Send(declaration, "", "/v1/models/register")).find("HTTP/1.1 202"),
      0u);
  const std::string prefix(32, 'a');
  ExpectResponse(Read(Send(Request(Message("user", prefix + "bb"), 2),
                           "X-Loom-Session: first\r\n")),
                 prefix + "bb", 2, 0);
  ExpectResponse(Read(Send(Request(Message("user", prefix + "xx"), 2),
                           "X-Loom-Session: second\r\n")),
                 prefix + "xx", 2, 32);
  for (const auto& name : {"first", "second"}) {
    const auto pinned =
        Read(Send("", "X-Loom-Session: " + std::string(name) + "\r\n",
                  "/v1/checkpoints/" + std::string(name)));
    EXPECT_EQ(pinned.find("HTTP/1.1 201"), 0u) << pinned;
  }
}

TEST_F(RegisteredPrefixServiceTest,
       PersistentPrefixDiskEndToEndAndPrometheusMetrics) {
  iree::testing::TempFilePath marker("loom-reg-prefix-disk", ".dir");
  const std::filesystem::path cache_dir = marker.path();
  marker.Remove();
  std::filesystem::create_directories(cache_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{cache_dir};

  const std::string cache_dir_str = cache_dir.string();
  loom_serve_text_prefix_disk_options_t disk_opts =
      loom_serve_text_prefix_disk_options_default();
  disk_opts.directory =
      iree_make_string_view(cache_dir_str.data(), cache_dir_str.size());
  disk_opts.max_bytes = UINT64_C(64) << 20;
  disk_opts.min_tokens = 16;
  disk_opts.min_delta_tokens = 16;
  StartManagedWithPrefixDisk(disk_opts);

  // 1. Register a model with prefix_cache_dir="" explicitly disabling disk
  // caching despite the server-wide directory. Zero prefix_disk metrics should
  // appear in /metrics.
  const std::string disabled_decl =
      Declaration("disabled-model", directory_, "open",
                  R"(,"prefix_cache_capacity":2,"prefix_cache_dir":"")");
  ASSERT_EQ(
      Read(Send(disabled_decl, "", "/v1/models/register")).find("HTTP/1.1 202"),
      0u);
  WaitModelState("disabled-model", R"("registration":"ready")");
  const std::string disabled_req =
      R"({"model":"disabled-model","stream":true,"stream_options":{"include_usage":true},"max_tokens":2,"messages":[)" +
      Message("user", std::string(36, 'a')) + "]}";
  EXPECT_EQ(Read(Send(disabled_req)).find("HTTP/1.1 200"), 0u);
  const std::string disabled_metrics = Read(Send("", "", "/metrics", "GET"));
  EXPECT_EQ(disabled_metrics.find("loom_serve_model_prefix_disk_"),
            std::string::npos)
      << disabled_metrics;

  // 2. Register "fixture-text" inheriting the server-wide prefix_disk config.
  const std::string active_decl = Declaration("fixture-text", directory_,
                                              "open", R"(,"prefix_cache_capacity":2)");
  ASSERT_EQ(
      Read(Send(active_decl, "", "/v1/models/register")).find("HTTP/1.1 202"),
      0u);
  WaitModelState("fixture-text", R"("registration":"ready")");

  // 68-token prompt (chunk_size=32) creates 32-token and 64-token frontiers.
  const std::string shared_prefix =
      std::string(32, 'a') + std::string(32, 'b');
  const std::string prompt1 = shared_prefix + "abxa";
  ExpectResponse(Read(Send(Request(Message("user", prompt1), 2))), prompt1, 2,
                 0);

  // Wait for async NVMe disk writes to finish and verify all 10 Prometheus
  // families appear for fixture-text (and NOT for disabled-model).
  const std::string metrics_after_write = WaitForMetricAtLeast(
      "loom_serve_model_prefix_disk_writes_total", "fixture-text", 2);
  const std::pair<const char*, const char*> kExpectedFamilies[] = {
      {"loom_serve_model_prefix_disk_hits_total", "counter"},
      {"loom_serve_model_prefix_disk_misses_total", "counter"},
      {"loom_serve_model_prefix_disk_writes_total", "counter"},
      {"loom_serve_model_prefix_disk_writes_dropped_total", "counter"},
      {"loom_serve_model_prefix_disk_evictions_total", "counter"},
      {"loom_serve_model_prefix_disk_errors_total", "counter"},
      {"loom_serve_model_prefix_disk_read_bytes_total", "counter"},
      {"loom_serve_model_prefix_disk_write_bytes_total", "counter"},
      {"loom_serve_model_prefix_disk_entries", "gauge"},
      {"loom_serve_model_prefix_disk_bytes", "gauge"},
  };
  for (const auto& [name, type] : kExpectedFamilies) {
    EXPECT_NE(metrics_after_write.find(std::string("# HELP ") + name + " "),
              std::string::npos)
        << name << "\n"
        << metrics_after_write;
    EXPECT_NE(
        metrics_after_write.find(std::string("# TYPE ") + name + " " + type +
                                 "\n"),
        std::string::npos)
        << name << "\n"
        << metrics_after_write;
    uint64_t val = 0;
    EXPECT_TRUE(
        ParseMetricValue(metrics_after_write, name, "fixture-text", &val))
        << name << "\n"
        << metrics_after_write;
    EXPECT_FALSE(
        ParseMetricValue(metrics_after_write, name, "disabled-model", &val))
        << name << "\n"
        << metrics_after_write;
  }
  uint64_t writes = 0, entries = 0, bytes = 0, write_bytes = 0, errors = 0;
  ASSERT_TRUE(ParseMetricValue(metrics_after_write,
                               "loom_serve_model_prefix_disk_writes_total",
                               "fixture-text", &writes));
  ASSERT_TRUE(ParseMetricValue(metrics_after_write,
                               "loom_serve_model_prefix_disk_entries",
                               "fixture-text", &entries));
  ASSERT_TRUE(ParseMetricValue(metrics_after_write,
                               "loom_serve_model_prefix_disk_bytes",
                               "fixture-text", &bytes));
  ASSERT_TRUE(ParseMetricValue(metrics_after_write,
                               "loom_serve_model_prefix_disk_write_bytes_total",
                               "fixture-text", &write_bytes));
  ASSERT_TRUE(ParseMetricValue(metrics_after_write,
                               "loom_serve_model_prefix_disk_errors_total",
                               "fixture-text", &errors));
  EXPECT_GE(writes, 2u);
  EXPECT_GE(entries, 2u);
  EXPECT_GT(bytes, 0u);
  EXPECT_GT(write_bytes, 0u);
  EXPECT_EQ(errors, 0u);
  // Dedicated loom_serve_model_prefix_disk_* families replace generic
  // loom_serve_model_observation{topic="prefix_disk"} lines in /metrics to
  // avoid double cardinality.
  EXPECT_EQ(metrics_after_write.find("topic=\"prefix_disk\""),
            std::string::npos)
      << metrics_after_write;

  // 3. Unregister and re-register "fixture-text" (simulating restart against
  // the same cache directory & model files). Verify deterministic 32-byte
  // model_fingerprint restores the 64-token prefix from disk and increments
  // hits_total & read_bytes_total in /metrics.
  ASSERT_EQ(Read(Send(R"({"model":"fixture-text"})", "", "/v1/models/unregister"))
                .find("HTTP/1.1 202"),
            0u);
  WaitModelAbsent("fixture-text");

  ASSERT_EQ(
      Read(Send(active_decl, "", "/v1/models/register")).find("HTTP/1.1 202"),
      0u);
  WaitModelState("fixture-text", R"("registration":"ready")");

  const std::string prompt2 = shared_prefix + "xxxx";
  ExpectResponse(Read(Send(Request(Message("user", prompt2), 2))), prompt2, 2,
                 64);
  const std::string metrics_after_hit = Read(Send("", "", "/metrics", "GET"));
  uint64_t hits = 0, read_bytes = 0;
  ASSERT_TRUE(ParseMetricValue(metrics_after_hit,
                               "loom_serve_model_prefix_disk_hits_total",
                               "fixture-text", &hits));
  ASSERT_TRUE(ParseMetricValue(metrics_after_hit,
                               "loom_serve_model_prefix_disk_read_bytes_total",
                               "fixture-text", &read_bytes));
  EXPECT_GE(hits, 1u);
  EXPECT_GT(read_bytes, 0u);

  // 4. Unregister, mutate weights bytes (changes model_fingerprint), and
  // re-register: disk namespace must be isolated (entries == 0, cached == 0).
  ASSERT_EQ(Read(Send(R"({"model":"fixture-text"})", "", "/v1/models/unregister"))
                .find("HTTP/1.1 202"),
            0u);
  WaitModelAbsent("fixture-text");
  ASSERT_NO_FATAL_FAILURE(WriteWeights(3));
  ASSERT_EQ(
      Read(Send(active_decl, "", "/v1/models/register")).find("HTTP/1.1 202"),
      0u);
  WaitModelState("fixture-text", R"("registration":"ready")");
  const std::string metrics_mutated = Read(Send("", "", "/metrics", "GET"));
  uint64_t mutated_entries = 99;
  ASSERT_TRUE(ParseMetricValue(metrics_mutated,
                               "loom_serve_model_prefix_disk_entries",
                               "fixture-text", &mutated_entries));
  EXPECT_EQ(mutated_entries, 0u);
  const std::string mutated_resp =
      Read(Send(Request(Message("user", prompt2), 2)));
  EXPECT_EQ(mutated_resp.find("HTTP/1.1 200"), 0u);
  EXPECT_NE(mutated_resp.find("\"cached_tokens\":0}"), std::string::npos)
      << mutated_resp;
}

TEST_F(RegisteredPrefixServiceTest,
       PerDeploymentPrefixCacheJsonOverridesWorkEndToEnd) {
  iree::testing::TempFilePath marker("loom-reg-prefix-override", ".dir");
  const std::filesystem::path cache_dir = marker.path();
  marker.Remove();
  std::filesystem::create_directories(cache_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{cache_dir};

  // Start managed server with NO global prefix_cache_dir. Use distinct cache
  // directories per deployment so two live stores never contend on the same
  // <dir>/<fingerprint>/ directory.
  StartManaged();
  const auto cache_dir_m1 = cache_dir / "m1";
  const auto cache_dir_m2 = cache_dir / "m2";
  const auto make_overrides = [](const std::filesystem::path& dir) {
    return R"(,"prefix_cache_capacity":2,"prefix_cache_dir":")" + dir.string() +
           R"(","prefix_cache_max_bytes":16777216,"prefix_cache_min_tokens":16,"prefix_cache_min_delta_tokens":16)";
  };
  const std::string decl = Declaration("fixture-text", directory_, "open",
                                       make_overrides(cache_dir_m1));
  ASSERT_EQ(Read(Send(decl, "", "/v1/models/register")).find("HTTP/1.1 202"),
            0u);
  const std::string decl2 = Declaration("fixture-text-2", directory_, "open",
                                        make_overrides(cache_dir_m2));
  ASSERT_EQ(Read(Send(decl2, "", "/v1/models/register")).find("HTTP/1.1 202"),
            0u);
  WaitModelState("fixture-text", R"("registration":"ready")");
  WaitModelState("fixture-text-2", R"("registration":"ready")");

  const std::string prompt = std::string(36, 'a') + "bx";
  ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2, 0);
  const std::string req2 =
      R"({"model":"fixture-text-2","stream":true,"stream_options":{"include_usage":true},"max_tokens":2,"messages":[)" +
      Message("user", prompt) + "]}";
  ExpectResponse(Read(Send(req2)), prompt, 2, 0);

  WaitForMetricAtLeast("loom_serve_model_prefix_disk_writes_total",
                       "fixture-text", 1);
  const std::string metrics = WaitForMetricAtLeast(
      "loom_serve_model_prefix_disk_writes_total", "fixture-text-2", 1);
  uint64_t writes = 0, entries = 0, bytes = 0;
  uint64_t m2_writes = 0, m2_entries = 0, m2_bytes = 0;
  ASSERT_TRUE(ParseMetricValue(metrics,
                               "loom_serve_model_prefix_disk_writes_total",
                               "fixture-text", &writes));
  ASSERT_TRUE(ParseMetricValue(metrics,
                               "loom_serve_model_prefix_disk_entries",
                               "fixture-text", &entries));
  ASSERT_TRUE(ParseMetricValue(metrics, "loom_serve_model_prefix_disk_bytes",
                               "fixture-text", &bytes));
  ASSERT_TRUE(ParseMetricValue(metrics,
                               "loom_serve_model_prefix_disk_writes_total",
                               "fixture-text-2", &m2_writes));
  ASSERT_TRUE(ParseMetricValue(metrics, "loom_serve_model_prefix_disk_entries",
                               "fixture-text-2", &m2_entries));
  ASSERT_TRUE(ParseMetricValue(metrics, "loom_serve_model_prefix_disk_bytes",
                               "fixture-text-2", &m2_bytes));
  EXPECT_GE(writes, 1u);
  EXPECT_GE(entries, 1u);
  EXPECT_GT(bytes, 0u);
  EXPECT_GE(m2_writes, 1u);
  EXPECT_GE(m2_entries, 1u);
  EXPECT_GT(m2_bytes, 0u);

  // Every one of the 10 Prometheus metric family headers (# HELP and # TYPE)
  // must appear exactly once even with 2 active models.
  const std::pair<const char*, const char*> kAllFamilies[] = {
      {"loom_serve_model_prefix_disk_hits_total", "counter"},
      {"loom_serve_model_prefix_disk_misses_total", "counter"},
      {"loom_serve_model_prefix_disk_writes_total", "counter"},
      {"loom_serve_model_prefix_disk_writes_dropped_total", "counter"},
      {"loom_serve_model_prefix_disk_evictions_total", "counter"},
      {"loom_serve_model_prefix_disk_errors_total", "counter"},
      {"loom_serve_model_prefix_disk_read_bytes_total", "counter"},
      {"loom_serve_model_prefix_disk_write_bytes_total", "counter"},
      {"loom_serve_model_prefix_disk_entries", "gauge"},
      {"loom_serve_model_prefix_disk_bytes", "gauge"},
  };
  for (const auto& [name, type] : kAllFamilies) {
    const std::string help_line = std::string("# HELP ") + name + " ";
    const size_t first_help = metrics.find(help_line);
    ASSERT_NE(first_help, std::string::npos) << name << "\n" << metrics;
    EXPECT_EQ(metrics.find(help_line, first_help + 1), std::string::npos)
        << name << "\n"
        << metrics;
    const std::string type_line =
        std::string("# TYPE ") + name + " " + type + "\n";
    const size_t first_type = metrics.find(type_line);
    ASSERT_NE(first_type, std::string::npos) << name << "\n" << metrics;
    EXPECT_EQ(metrics.find(type_line, first_type + 1), std::string::npos)
        << name << "\n"
        << metrics;
  }
}

TEST_F(RegisteredPrefixServiceTest,
       SequenceModelDisablesPersistentPrefixDiskAndMetrics) {
  iree::testing::TempFilePath marker("loom-reg-seq-prefix", ".dir");
  const std::filesystem::path cache_dir = marker.path();
  marker.Remove();
  std::filesystem::create_directories(cache_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{cache_dir};

  loom_serve_text_prefix_disk_options_t disk_opts =
      loom_serve_text_prefix_disk_options_default();
  const std::string dir_str = cache_dir.string();
  disk_opts.directory = iree_make_string_view(dir_str.data(), dir_str.size());
  disk_opts.max_bytes = 16 * 1024 * 1024;
  disk_opts.min_tokens = 16;
  disk_opts.min_delta_tokens = 16;
  StartManagedWithPrefixDisk(disk_opts);

  const std::string seq_decl =
      "{\"name\":\"fixture-seq\",\"pool\":\"pool0\",\"base_directory\":\"" +
      std::filesystem::absolute(directory_).string() +
      R"(","definition":{"kind":"sequence","prepare":"prepare.loom","control":"control.loom","sources":["advance.loom","sequence.loom","storage.loom"],"weights":")" +
      weights_ +
      R"(","rows":4,"context_capacity":96,"prefill_capacity":32,"checkpoint_capacity":4,"session_cache_capacity":1}})";
  ASSERT_EQ(Read(Send(seq_decl, "", "/v1/models/register")).find("HTTP/1.1 202"),
            0u);
  WaitModelState("fixture-seq", R"("registration":"ready")");

  std::string token_list = "[";
  for (int i = 0; i < 40; ++i) {
    if (i > 0) token_list += ",";
    token_list += std::to_string(i % 4);
  }
  token_list += "]";
  const std::string seq_req =
      R"({"model":"fixture-seq","position":0,"token_ids":)" + token_list + "}";
  const std::string seq_resp = Read(Send(seq_req, "", "/v1/sequences"));
  EXPECT_EQ(seq_resp.find("HTTP/1.1 200"), 0u) << seq_resp;

  // SEQUENCE models must never open a persistent prefix disk store or emit
  // prefix_disk Prometheus metrics even when server-wide prefix_cache_dir is
  // enabled.
  EXPECT_TRUE(std::filesystem::is_empty(cache_dir));
  const std::string metrics = Read(Send("", "", "/metrics", "GET"));
  EXPECT_EQ(metrics.find("loom_serve_model_prefix_disk_"), std::string::npos)
      << metrics;
}

TEST_P(PrefixCaptureRetirementTest,
       StopRetiresAcceptedCaptureBeforeReleasingOwners) {
  auto options = ServiceOptions();
  options.chunk_size = 4;
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);
  const int client = Send(Request(Message("user", "abxabbxaxa"), 12));
  loom_serve_http_connection_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, interface, &connection));
  const auto capture_accepted = [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
               "prefix_capture" &&
           interface.telemetry.counters->input_tokens == GetParam();
  };
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, capture_accepted));
  EXPECT_TRUE(interface.runtime.vtable->is_pending(interface.runtime.self));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      interface,
      [&] {
        return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
               !interface.runtime.vtable->is_active(interface.runtime.self);
      },
      LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
  EXPECT_EQ(interface.telemetry.counters->input_tokens, GetParam());
  EXPECT_EQ(interface.telemetry.counters->output_tokens, 0u);
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
  Read(client, /*allow_empty=*/true);
  for (iree_host_size_t i = 0; i < options.row_count; ++i) {
    loom_serve_text_row_reset_retired(loom_serve_text_model_row(model_, i));
  }
  const auto pool = loom_serve_text_model_pool_usage(model_);
  EXPECT_EQ(pool.available, pool.capacity);
}

INSTANTIATE_TEST_SUITE_P(NaturalFrontiers, PrefixCaptureRetirementTest,
                         ::testing::Values(4, 8));

// Sets the prompt-end pause settings read when a service is created.
class ScopedPrefixPause {
 public:
  ScopedPrefixPause(const char* tail, const char* minimum) {
    setenv("LOOM_SERVE_PREFIX_TAIL", tail, 1);
    setenv("LOOM_SERVE_PREFIX_TAIL_MIN", minimum, 1);
  }
  ~ScopedPrefixPause() {
    unsetenv("LOOM_SERVE_PREFIX_TAIL");
    unsetenv("LOOM_SERVE_PREFIX_TAIL_MIN");
  }
};

TEST_F(PrefixServiceTest, ReplayedTurnsResumeAtPromptEndPause) {
  ScopedPrefixPause pause("2", "1");
  Start(4);
  // The first prompt (12 tokens) pauses at 10. Each later turn appends four
  // tokens, resumes at the previous pause, and pauses two before its own end.
  EXPECT_EQ(ReplayedAgentTurns(), (std::vector<size_t>{0, 10, 14}));
  const auto log =
      Read(Send("", "X-Loom-Model: fixture-text\r\n", "/logz", "GET"));
  EXPECT_NE(log.find(R"("event":"prefix_capture")"), std::string::npos) << log;
}

TEST_F(PrefixServiceTest, ReplayedTurnsUseChunkFrontiersWithoutPause) {
  ScopedPrefixPause pause("0", "1");
  Start(4);
  // Without the pause only chunk frontiers are retained, and a full table of
  // ancestors stops following the conversation.
  const auto cached = ReplayedAgentTurns();
  ASSERT_EQ(cached.size(), 3u);
  EXPECT_EQ(cached[0], 0u);
  EXPECT_LT(cached[1], 10u);
  EXPECT_LT(cached[2], 14u);
}

TEST_F(PrefixServiceTest, ShortPromptsDoNotPause) {
  ScopedPrefixPause pause("2", "64");
  Start(4);
  // The minimum gain disables the pause, preserving the chunk frontiers.
  EXPECT_EQ(ReplayedAgentTurns()[1], 8u);
}

class PrefixDiskServiceTest : public PrefixServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  void SetUp() override {
    PrefixServiceTest::SetUp();
    cache_dir_ = iree::testing::MakeTempFilePath("prefix_disk_service", "");
    std::error_code ec;
    std::filesystem::remove_all(cache_dir_, ec);
    ASSERT_TRUE(std::filesystem::create_directories(cache_dir_, ec))
        << ec.message();
  }

  void TearDown() override {
    PrefixServiceTest::TearDown();
    std::error_code ec;
    std::filesystem::remove_all(cache_dir_, ec);
  }

  // Self-contained model + HTTP server + text service instance so restart tests
  // tear down and recreate every host and device state from scratch.
  class ServiceInstance {
   public:
    ServiceInstance(loom_runtime_host_t* host,
                    loom_runtime_device_group_t* group,
                    loom_runtime_device_t* device,
                    loom_runtime_pool_t* storage_owner,
                    const loom_serve_text_options_t& model_options,
                    const loom_serve_http_server_options_t& server_options,
                    const loom_serve_text_service_options_t& service_options,
                    iree_allocator_t host_allocator)
        : host_(host),
          group_(group),
          device_(device),
          storage_owner_(storage_owner),
          host_allocator_(host_allocator) {
      Start(model_options, server_options, service_options);
    }

    ~ServiceInstance() { Stop(); }

    void Stop() {
      if (http_.joinable()) {
        loom_serve_http_server_request_stop(server_);
        IREE_EXPECT_OK(http_.Join());
      }
      if (service_) {
        loom_serve_text_service_free(service_, IREE_STATUS_OK);
        service_ = nullptr;
      }
      if (group_) {
        loom_runtime_device_group_set_observer(group_, {});
      }
      if (listener_) {
        IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
        listener_ = nullptr;
      }
      if (server_) {
        loom_serve_http_server_free(server_);
        server_ = nullptr;
      }
      if (model_) {
        IREE_EXPECT_OK(loom_serve_text_model_free(model_));
        model_ = nullptr;
      }
    }

    loom_serve_text_service_t* service() const { return service_; }

    std::string CompleteMessages(const std::string& messages, size_t limit = 2,
                                 const std::string& headers = "") {
      const std::string body = SourceTextServiceTest::Request(messages, limit);
      const std::string request =
          "POST /v1/chat/completions HTTP/1.1\r\n"
          "Host: local\r\nContent-Type: application/json\r\n" +
          headers + "Content-Length: " + std::to_string(body.size()) +
          "\r\n\r\n" + body;
      int client = -1;
      IREE_EXPECT_OK(http_.Send(request, &client));
      std::string response;
      if (client >= 0) {
        IREE_EXPECT_OK(http_.Read(client, /*allow_empty=*/false, &response));
      }
      return response;
    }

    std::string Complete(const std::string& prompt, size_t limit = 2,
                         const std::string& headers = "") {
      return CompleteMessages(Message("user", prompt), limit, headers);
    }

    void FlushDisk() {
      loom_serve_text_service_flush_prefix_disk_for_test(service_);
    }

    bool Stats(loom_serve_text_prefix_disk_stats_t* out_stats) const {
      return loom_serve_text_service_prefix_disk_stats(service_, out_stats);
    }

   private:
    void Start(const loom_serve_text_options_t& model_options,
               const loom_serve_http_server_options_t& server_options,
               const loom_serve_text_service_options_t& service_options) {
      IREE_ASSERT_OK(loom_serve_text_model_allocate(
          device_, storage_owner_, &model_options, host_allocator_, &model_));
      IREE_ASSERT_OK(loom_serve_http_server_allocate(
          loom_runtime_host_proactor_pool(host_), &server_options,
          host_allocator_, &server_));
      auto listener_options = loom_serve_http_listener_options_default();
      listener_options.address = IREE_SV("127.0.0.1:0");
      IREE_ASSERT_OK(loom_serve_http_listener_allocate(
          server_, &listener_options, host_allocator_, &listener_));
      IREE_ASSERT_OK(http_.Initialize(server_, listener_));
      IREE_ASSERT_OK(loom_serve_text_service_allocate(
          model_, &service_options, nullptr, host_allocator_, &service_));
      const iree_host_size_t row_count = service_options.row_count;
      http_.Start([this, row_count] {
        const auto interface = loom_serve_text_service_interface(service_);
        loom_serve_registry_t* registry = nullptr;
        iree_status_t status = loom_serve_registry_allocate(
            1, &interface, 0, {}, host_allocator_, &registry);
        if (iree_status_is_ok(status)) {
          status = loom_serve_router_run(
              loom_runtime_host_executor(host_), server_, registry,
              {
                  .request_quota = row_count,
                  .holding_capacity =
                      loom_serve_http_server_connection_capacity(server_) / 2,
                  .resources = {.device_group = group_},
              },
              host_allocator_);
        }
        return iree_status_join(status, loom_serve_registry_free(registry));
      });
    }

    loom_runtime_host_t* host_ = nullptr;
    loom_runtime_device_group_t* group_ = nullptr;
    loom_runtime_device_t* device_ = nullptr;
    loom_runtime_pool_t* storage_owner_ = nullptr;
    iree_allocator_t host_allocator_ = {};
    loom_serve_text_model_t* model_ = nullptr;
    loom_serve_http_server_t* server_ = nullptr;
    loom_serve_http_listener_t* listener_ = nullptr;
    loom_serve::testing::HttpHarness http_;
    loom_serve_text_service_t* service_ = nullptr;
  };

  loom_serve_text_service_options_t DiskServiceOptions(
      iree_host_size_t prefix_capacity = 2, iree_host_size_t chunk_size = 4,
      bool enable_disk = true) const {
    auto options = PrefixServiceTest::ServiceOptions();
    options.prefix_cache_capacity = prefix_capacity;
    options.chunk_size = chunk_size;
    if (enable_disk) {
      options.prefix_disk = loom_serve_text_prefix_disk_options_default();
      options.prefix_disk.directory =
          iree_make_string_view(cache_dir_.data(), cache_dir_.size());
      options.prefix_disk.min_tokens = 4;
      options.prefix_disk.min_delta_tokens = 4;
    }
    return options;
  }

  std::unique_ptr<ServiceInstance> CreateInstance(
      const loom_serve_text_service_options_t& options) {
    return CreateInstanceWithModelOptions(ModelOptions(), options);
  }

  std::unique_ptr<ServiceInstance> CreateInstanceWithModelOptions(
      const loom_serve_text_options_t& model_options,
      const loom_serve_text_service_options_t& options) {
    return std::make_unique<ServiceInstance>(
        host_, group_, device_, storage_owner_, model_options, ServerOptions(),
        options, host_allocator_);
  }

  // Ensures observer detaches and service frees before TearDown() destroys
  // model_, even on fatal test assertions.
  struct ScopedService {
    loom_serve_text_service_t* service = nullptr;
    loom_serve_service_t interface = {};
    ~ScopedService() { Reset(); }
    void Reset() {
      if (service) {
        interface.runtime.vtable->set_observer(interface.runtime.self, {});
        loom_serve_text_service_free(service, IREE_STATUS_OK);
        service = nullptr;
      }
    }
  };

  std::vector<std::filesystem::path> FindCacheFiles() const {
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(cache_dir_, ec)) {
      if (entry.is_regular_file() && entry.path().extension() == ".loomkv") {
        files.push_back(entry.path());
      }
    }
    return files;
  }

  std::string cache_dir_;
};

TEST_F(PrefixDiskServiceTest,
       PersistsPrefixAcrossServiceRestartAndMatchesExactOutput) {
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
  {
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());
    const std::string initial = "abxabbxaxabbax";
    ExpectResponse(instance->Complete(initial, 2), initial, 2, 0);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t stats = {};
    ASSERT_TRUE(instance->Stats(&stats));
    EXPECT_GE(stats.writes, 1u);
    EXPECT_GE(stats.entry_count, 1u);
    EXPECT_GT(stats.stored_bytes, 0u);
    instance->Stop();
  }

  // Fresh model, server, and service pointing at the same cache directory.
  {
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());
    loom_serve_text_prefix_disk_stats_t before = {};
    ASSERT_TRUE(instance->Stats(&before));
    EXPECT_GE(before.entry_count, 1u);
    EXPECT_GT(before.stored_bytes, 0u);

    const std::string extended = "abxabbxaxabbxx";
    ExpectResponse(instance->Complete(extended, 2), extended, 2, 12);

    loom_serve_text_prefix_disk_stats_t after = {};
    ASSERT_TRUE(instance->Stats(&after));
    EXPECT_GE(after.hits, 1u);
    EXPECT_GT(after.read_bytes, 0u);
    EXPECT_EQ(after.writes, 0u);

    // The restored entry is now warm in RAM and serves a follow-up branch
    // without another disk read.
    const std::string follow_up = "abxabbxaxabbxa";
    ExpectResponse(instance->Complete(follow_up, 2), follow_up, 2, 12);
    loom_serve_text_prefix_disk_stats_t after_warm = {};
    ASSERT_TRUE(instance->Stats(&after_warm));
    EXPECT_EQ(after_warm.hits, after.hits);
    EXPECT_EQ(after_warm.read_bytes, after.read_bytes);
    EXPECT_EQ(after_warm.misses, 0u);
    instance->Stop();
  }
}

TEST_F(PrefixDiskServiceTest, HotRamHitSkipsDiskRead) {
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
  auto instance = CreateInstance(options);
  ASSERT_FALSE(HasFatalFailure());

  const std::string initial = "abxabbxaxabbax";
  ExpectResponse(instance->Complete(initial, 2), initial, 2, 0);
  instance->FlushDisk();

  loom_serve_text_prefix_disk_stats_t before = {};
  ASSERT_TRUE(instance->Stats(&before));
  ASSERT_GE(before.writes, 1u);
  EXPECT_EQ(before.hits, 0u);

  const std::string extended = "abxabbxaxabbxx";
  ExpectResponse(instance->Complete(extended, 2), extended, 2, 12);

  loom_serve_text_prefix_disk_stats_t after = {};
  ASSERT_TRUE(instance->Stats(&after));
  EXPECT_EQ(after.hits, 0u);
  EXPECT_EQ(after.read_bytes, 0u);
  EXPECT_EQ(after.misses, before.misses);
  instance->Stop();
}

TEST_F(PrefixDiskServiceTest, EvictedRamEntryRestoresFromDisk) {
  auto options = DiskServiceOptions(/*prefix_capacity=*/1, /*chunk_size=*/4);
  auto instance = CreateInstance(options);
  ASSERT_FALSE(HasFatalFailure());

  const std::string prompt_a = "abxabbxaxabbax";
  ExpectResponse(instance->Complete(prompt_a, 2), prompt_a, 2, 0);
  instance->FlushDisk();

  // Unrelated prompt B evicts prompt A from the single-slot RAM prefix cache.
  const std::string prompt_b = "baxaxabbxabbax";
  ExpectResponse(instance->Complete(prompt_b, 2), prompt_b, 2, 0);
  instance->FlushDisk();

  loom_serve_text_prefix_disk_stats_t before = {};
  ASSERT_TRUE(instance->Stats(&before));
  EXPECT_GE(before.writes, 2u);
  EXPECT_EQ(before.hits, 0u);

  // Replaying an extension of prompt A misses RAM and restores from NVMe disk.
  const std::string prompt_a_ext = "abxabbxaxabbxx";
  ExpectResponse(instance->Complete(prompt_a_ext, 2), prompt_a_ext, 2, 4);

  loom_serve_text_prefix_disk_stats_t after = {};
  ASSERT_TRUE(instance->Stats(&after));
  EXPECT_GE(after.hits, 1u);
  EXPECT_GT(after.read_bytes, 0u);
  instance->Stop();
}

TEST_F(PrefixDiskServiceTest, CorruptDiskPayloadFallsBackToCleanPrefill) {
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
  {
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());
    const std::string prompt = "abxabb";
    ExpectResponse(instance->Complete(prompt, 2), prompt, 2, 0);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t stats = {};
    ASSERT_TRUE(instance->Stats(&stats));
    ASSERT_EQ(stats.writes, 1u);
    ASSERT_EQ(stats.entry_count, 1u);
    instance->Stop();
  }

  // Corrupt payload bytes of the persisted .loomkv file while keeping its
  // header and token metadata intact so startup scan accepts it and the async
  // read catches the SHA-256 payload mismatch.
  const auto files = FindCacheFiles();
  ASSERT_EQ(files.size(), 1u);
  const std::filesystem::path corrupt_path = files[0];
  {
    std::fstream file(corrupt_path,
                      std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(file.good());
    file.seekg(0, std::ios::end);
    const std::streamoff size = file.tellg();
    ASSERT_GT(size, 176);
    file.seekg(size - 1);
    char byte = 0;
    file.read(&byte, 1);
    ASSERT_TRUE(file.good());
    byte ^= static_cast<char>(0xFF);
    file.seekp(size - 1);
    file.write(&byte, 1);
    file.flush();
    ASSERT_TRUE(file.good());
  }

  {
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());
    loom_serve_text_prefix_disk_stats_t before = {};
    ASSERT_TRUE(instance->Stats(&before));
    ASSERT_EQ(before.entry_count, 1u);

    const std::string prompt = "abxaxx";
    ExpectResponse(instance->Complete(prompt, 2), prompt, 2, 0);
    instance->FlushDisk();

    loom_serve_text_prefix_disk_stats_t after = {};
    ASSERT_TRUE(instance->Stats(&after));
    EXPECT_GE(after.errors, 1u);
    EXPECT_EQ(after.hits, 0u);
    EXPECT_FALSE(std::filesystem::exists(corrupt_path));
    instance->Stop();
  }
}

TEST_F(PrefixDiskServiceTest, ModelFingerprintMismatchIgnoresDiskCache) {
  auto options_a = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
  options_a.has_model_fingerprint = true;
  std::memset(options_a.model_fingerprint, 0x11,
              sizeof(options_a.model_fingerprint));
  {
    auto instance = CreateInstance(options_a);
    ASSERT_FALSE(HasFatalFailure());
    const std::string initial = "abxabbxaxabbax";
    ExpectResponse(instance->Complete(initial, 2), initial, 2, 0);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t stats = {};
    ASSERT_TRUE(instance->Stats(&stats));
    ASSERT_GE(stats.writes, 1u);
    instance->Stop();
  }

  auto options_b = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
  options_b.has_model_fingerprint = true;
  std::memset(options_b.model_fingerprint, 0x22,
              sizeof(options_b.model_fingerprint));
  {
    auto instance = CreateInstance(options_b);
    ASSERT_FALSE(HasFatalFailure());
    const std::string extended = "abxabbxaxabbxx";
    ExpectResponse(instance->Complete(extended, 2), extended, 2, 0);

    loom_serve_text_prefix_disk_stats_t stats = {};
    ASSERT_TRUE(instance->Stats(&stats));
    EXPECT_EQ(stats.hits, 0u);
    EXPECT_GE(stats.misses, 1u);
    instance->Stop();
  }
}

TEST_F(PrefixDiskServiceTest, DisabledDiskCacheCreatesNoFiles) {
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4,
                                    /*enable_disk=*/false);
  auto instance = CreateInstance(options);
  ASSERT_FALSE(HasFatalFailure());

  loom_serve_text_prefix_disk_stats_t stats = {};
  stats.hits = 99;
  EXPECT_FALSE(instance->Stats(&stats));
  EXPECT_EQ(stats.hits, 0u);
  instance->FlushDisk();

  const std::string initial = "abxabbxaxabbax";
  ExpectResponse(instance->Complete(initial, 2), initial, 2, 0);
  EXPECT_TRUE(FindCacheFiles().empty());
  instance->Stop();

  // Zero RAM prefix_cache_capacity also disables persistent disk caching even
  // when a directory is configured.
  auto zero_cap = DiskServiceOptions(/*prefix_capacity=*/0, /*chunk_size=*/4,
                                     /*enable_disk=*/true);
  auto zero_instance = CreateInstance(zero_cap);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_FALSE(zero_instance->Stats(&stats));
  ExpectResponse(zero_instance->Complete(initial, 2), initial, 2, 0);
  EXPECT_TRUE(FindCacheFiles().empty());
  zero_instance->Stop();
}

TEST_F(PrefixDiskServiceTest,
       StopRetiresAcceptedDiskCaptureBeforeReleasingOwners) {
  auto model_options = ModelOptions();
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &model_options, host_allocator_, &model_));
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
  ScopedService scoped;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(
      model_, &options, nullptr, host_allocator_, &scoped.service));
  scoped.interface = loom_serve_text_service_interface(scoped.service);
  const auto& interface = scoped.interface;
  Observe(interface);
  const int client = Send(Request(Message("user", "abxabbxaxa"), 12));
  loom_serve_http_connection_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, interface, &connection));
  const auto disk_capture_or_done = [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
               "prefix_disk_capture" ||
           interface.telemetry.counters->completed > 0;
  };
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, disk_capture_or_done));
  EXPECT_EQ(std::string(interface.snapshot(interface.runtime.self).phase),
            "prefix_disk_capture");
  if (std::string(interface.snapshot(interface.runtime.self).phase) ==
      "prefix_disk_capture") {
    EXPECT_TRUE(interface.runtime.vtable->is_pending(interface.runtime.self));
  }
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      interface,
      [&] {
        return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
               !interface.runtime.vtable->is_active(interface.runtime.self);
      },
      LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
  EXPECT_EQ(interface.telemetry.counters->output_tokens, 0u);
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);
  scoped.Reset();
  Read(client, /*allow_empty=*/true);
  for (iree_host_size_t i = 0; i < options.row_count; ++i) {
    loom_serve_text_row_reset_retired(loom_serve_text_model_row(model_, i));
  }
  const auto pool = loom_serve_text_model_pool_usage(model_);
  EXPECT_EQ(pool.available, pool.capacity);
}

TEST_F(PrefixDiskServiceTest,
       ShorterRamHitUpgradesOrSkipsDiskBasedOnMinDeltaTokens) {
  // Populate disk with both 4-token ("abxa") and 12-token ("abxabbxaxabb")
  // entries.
  {
    auto seed_options =
        DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
    auto instance = CreateInstance(seed_options);
    ASSERT_FALSE(HasFatalFailure());
    const std::string initial = "abxabbxaxabbax";
    ExpectResponse(instance->Complete(initial, 2), initial, 2, 0);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t stats = {};
    ASSERT_TRUE(instance->Stats(&stats));
    ASSERT_EQ(stats.entry_count, 2u);
    instance->Stop();
  }

  // Case 1: delta >= min_delta_tokens with prefix_cache_capacity = 1 upgrades
  // the single RAM slot from the 4-token RAM prefix to the 12-token disk entry.
  {
    auto options = DiskServiceOptions(/*prefix_capacity=*/1, /*chunk_size=*/4);
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());

    // Populate the single RAM slot with the 4-token prefix ("abxa").
    const std::string short_prompt = "abxaxb";
    ExpectResponse(instance->Complete(short_prompt, 2), short_prompt, 2, 4);
    loom_serve_text_prefix_disk_stats_t before = {};
    ASSERT_TRUE(instance->Stats(&before));
    ASSERT_EQ(before.hits, 1u);

    // Extending prompt matches 4 tokens in RAM and 12 tokens on disk
    // (12 - 4 = 8 >= min_delta 4): replaces the unborrowed 4-token RAM slot.
    const std::string extended = "abxabbxaxabbxx";
    ExpectResponse(instance->Complete(extended, 2), extended, 2, 12);
    loom_serve_text_prefix_disk_stats_t after = {};
    ASSERT_TRUE(instance->Stats(&after));
    EXPECT_EQ(after.hits, before.hits + 1u);
    EXPECT_GT(after.read_bytes, before.read_bytes);
    EXPECT_EQ(after.misses, 0u);
    instance->Stop();
  }

  // Case 2: delta < min_delta_tokens keeps the shorter RAM prefix without
  // issuing a disk read or recording a disk miss.
  {
    auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
    options.prefix_disk.min_delta_tokens = 9;
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());

    // Warm the 4-token prefix ("abxa") into RAM.
    const std::string short_prompt = "abxaxb";
    ExpectResponse(instance->Complete(short_prompt, 2), short_prompt, 2, 4);
    loom_serve_text_prefix_disk_stats_t before = {};
    ASSERT_TRUE(instance->Stats(&before));
    ASSERT_EQ(before.hits, 1u);
    ASSERT_EQ(before.misses, 0u);

    // 14-token prompt matches 4 in RAM and 12 on disk (delta 8 < min_delta 9).
    const std::string extended = "abxabbxaxabbxx";
    ExpectResponse(instance->Complete(extended, 2), extended, 2, 4);
    // 9-token prompt hits fast-path short-circuit (9 - 4 = 5 <= min_delta 9).
    const std::string short_ext = "abxabbxax";
    ExpectResponse(instance->Complete(short_ext, 2), short_ext, 2, 4);

    loom_serve_text_prefix_disk_stats_t after = {};
    ASSERT_TRUE(instance->Stats(&after));
    EXPECT_EQ(after.hits, before.hits);
    EXPECT_EQ(after.read_bytes, before.read_bytes);
    EXPECT_EQ(after.misses, 0u);
    instance->Stop();
  }
}

TEST_F(PrefixDiskServiceTest,
       DisconnectAndStopDuringInFlightDiskRestoreCleanUpWithoutHang) {
  {
    auto seed_options =
        DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
    auto instance = CreateInstance(seed_options);
    ASSERT_FALSE(HasFatalFailure());
    ExpectResponse(instance->Complete("abxabbxaxabbax", 2), "abxabbxaxabbax", 2,
                   0);
    instance->FlushDisk();
    instance->Stop();
  }

  auto model_options = ModelOptions();
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &model_options, host_allocator_, &model_));
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
  auto* notification = loom_serve_http_server_notification(server_);

  for (const bool stop_service : {false, true}) {
    ScopedService scoped;
    IREE_ASSERT_OK(loom_serve_text_service_allocate(
        model_, &options, nullptr, host_allocator_, &scoped.service));
    scoped.interface = loom_serve_text_service_interface(scoped.service);
    const auto& interface = scoped.interface;
    Observe(interface);

    const int client = Send(Request(Message("user", "abxabbxaxabbxx"), 2));
    loom_serve_http_connection_t* connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(client, interface, &connection));

    // Advance until CPU preparation finishes and prepare_media enqueues
    // pending->disk_restore: queued_requests == 1, batches == 0, and
    // is_pending() is true solely due to the in-flight disk restore.
    const auto disk_restore_queued = [&] {
      const auto snap = interface.snapshot(interface.runtime.self);
      return snap.queued_requests == 1u && snap.active_requests == 0u &&
             std::string(snap.phase) == "idle" &&
             interface.runtime.vtable->is_pending(interface.runtime.self);
    };
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, disk_restore_queued));
    EXPECT_EQ(interface.telemetry.counters->batches, 0u);

    if (!stop_service) {
      const linger reset = {1, 0};
      ASSERT_EQ(
          setsockopt(client, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)), 0);
      ASSERT_EQ(close(client), 0);
      iree_notification_await(
          notification,
          [](void* self) {
            return loom_serve_http_connection_failed(
                static_cast<loom_serve_http_connection_t*>(self));
          },
          connection, iree_infinite_timeout());
    }

    const auto idle = [&] {
      return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
             !interface.runtime.vtable->is_active(interface.runtime.self) &&
             interface.snapshot(interface.runtime.self).queued_requests == 0u;
    };
    ASSERT_NO_FATAL_FAILURE(
        AdvanceUntil(interface, idle,
                     stop_service ? LOOM_RUNTIME_SERVICE_FLAG_STOPPING : 0));
    EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
    EXPECT_EQ(interface.telemetry.counters->completed, 0u);
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);

    scoped.Reset();
    if (stop_service) {
      Read(client, /*allow_empty=*/true);
    }
    for (iree_host_size_t i = 0; i < options.row_count; ++i) {
      loom_serve_text_row_reset_retired(loom_serve_text_model_row(model_, i));
    }
    const auto pool = loom_serve_text_model_pool_usage(model_);
    EXPECT_EQ(pool.available, pool.capacity);
  }
}

TEST_F(PrefixDiskServiceTest, PeerRequestOvertakesInFlightDiskRestore) {
  {
    auto seed_options =
        DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
    auto instance = CreateInstance(seed_options);
    ASSERT_FALSE(HasFatalFailure());
    ExpectResponse(instance->Complete("abxabbxaxabbax", 2), "abxabbxaxabbax", 2,
                   0);
    instance->FlushDisk();
    instance->Stop();
  }

  auto model_options = ModelOptions();
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &model_options, host_allocator_, &model_));
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
  options.admission_overtakes = 2;

  ScopedService scoped;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(
      model_, &options, nullptr, host_allocator_, &scoped.service));
  scoped.interface = loom_serve_text_service_interface(scoped.service);
  const auto& interface = scoped.interface;
  Observe(interface);

  const std::string disk_prompt = "abxabbxaxabbxx";
  const std::string peer_prompt = "baxaxb";
  const int disk_client = Send(Request(Message("user", disk_prompt), 2));
  const int peer_client = Send(Request(Message("user", peer_prompt), 2));
  loom_serve_http_connection_t* c1 = nullptr;
  loom_serve_http_connection_t* c2 = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(disk_client, interface, &c1));
  ASSERT_NO_FATAL_FAILURE(Accept(peer_client, interface, &c2));

  const auto both_done = [&] {
    return interface.telemetry.counters->completed == 2u &&
           !interface.runtime.vtable->is_pending(interface.runtime.self) &&
           !interface.runtime.vtable->is_active(interface.runtime.self) &&
           interface.snapshot(interface.runtime.self).queued_requests == 0u;
  };
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, both_done));

  ExpectResponse(Read(disk_client), disk_prompt, 2, 12);
  ExpectResponse(Read(peer_client), peer_prompt, 2, 0);

  // Verify the peer request (id 2) was admitted first via overtaking while
  // request 1 waited on its async NVMe disk restore.
  std::vector<std::pair<uint64_t, uint64_t>> admissions;
  uint64_t cursor = 0;
  const uint64_t head =
      loom_runtime_telemetry_stream_head(interface.telemetry.stream);
  while (cursor < head) {
    loom_runtime_telemetry_record_t record;
    ASSERT_EQ(loom_runtime_telemetry_stream_read(interface.telemetry.stream,
                                                 &cursor, &record),
              LOOM_RUNTIME_TELEMETRY_READ_RECORD);
    if (std::string(record.event->name) == "admit") {
      loom_service_text_admission_record_t value = {};
      std::memcpy(&value, record.data.words, sizeof(value));
      admissions.emplace_back(record.request, value.overtakes);
    }
  }
  ASSERT_EQ(admissions.size(), 2u);
  EXPECT_EQ(admissions[0].first, 2u);
  EXPECT_EQ(admissions[0].second, 1u);
  EXPECT_EQ(admissions[1].first, 1u);

  loom_serve_text_prefix_disk_stats_t stats = {};
  ASSERT_TRUE(
      loom_serve_text_service_prefix_disk_stats(scoped.service, &stats));
  EXPECT_EQ(stats.hits, 1u);
  scoped.Reset();
}

TEST_F(PrefixDiskServiceTest, PressureReplayAfterColdDiskImportDoesNotLoop) {
  auto model_options = ModelOptions();
  model_options.pool_capacity = 16;
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/3);
  options.prefix_disk.min_tokens = 3;
  options.prefix_disk.min_delta_tokens = 3;

  // Seed disk with a partial 2-page frontier (6 tokens).
  {
    auto instance = CreateInstanceWithModelOptions(model_options, options);
    ASSERT_FALSE(HasFatalFailure());
    ExpectResponse(instance->Complete("abxabxabb", 1), "abxabxabb", 1, 0);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t stats = {};
    ASSERT_TRUE(instance->Stats(&stats));
    ASSERT_GE(stats.entry_count, 1u);
    instance->Stop();
  }

  // Fresh service with the same 16-position pool imports the cold 6-token
  // checkpoint from disk, hits STATE_CAPACITY trying to reserve all 16
  // positions alongside the shared partial tail, drops the optional prefix,
  // sets replay_prefix, and finishes bit-exact without re-reading disk.
  {
    auto instance = CreateInstanceWithModelOptions(model_options, options);
    ASSERT_FALSE(HasFatalFailure());
    ExpectResponse(instance->Complete("abxabxabab", 7), "abxabxabab", 7, 0);
    loom_serve_text_prefix_disk_stats_t stats = {};
    ASSERT_TRUE(instance->Stats(&stats));
    EXPECT_EQ(stats.hits, 1u);
    EXPECT_EQ(stats.errors, 0u);
    instance->Stop();
  }
}

TEST_F(PrefixDiskServiceTest, PromptEndTailPauseSupersedesPersistedTailOnDisk) {
  ScopedPrefixPause pause("2", "1");
  // chunk_size=24 exceeds each turn's pause boundary so each turn captures a
  // single tail frontier without intermediate chunk frontiers.
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/24);
  options.prefix_disk.min_tokens = 4;
  options.prefix_disk.min_delta_tokens = 4;

  std::string messages = Message("user", "abxabbxaxabb");
  std::string rendered = "abxabbxaxabb";
  {
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());

    // Turn 1: 12 tokens -> pauses at 10 (tail=true), writes first tail file.
    const std::string r1 = instance->CompleteMessages(messages, 2);
    ExpectResponse(r1, rendered, 2, 0);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t s1 = {};
    ASSERT_TRUE(instance->Stats(&s1));
    EXPECT_EQ(s1.writes, 1u);
    EXPECT_EQ(s1.entry_count, 1u);
    const auto files1 = FindCacheFiles();
    ASSERT_EQ(files1.size(), 1u);
    const std::filesystem::path tail_file_1 = files1[0];

    // Turn 2: replayed history (+4 tokens = 16) resumes at 10, pauses at 14
    // (delta 4 >= min_delta 4), and supersedes tail_file_1 on disk.
    const std::string reply1 = Content(r1) == "xx" ? "aa" : "xx";
    messages += "," + Message("assistant", reply1) + "," + Message("user", "b");
    rendered += reply1 + "#b";
    const std::string r2 = instance->CompleteMessages(messages, 2);
    ExpectResponse(r2, rendered, 2, 10);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t s2 = {};
    ASSERT_TRUE(instance->Stats(&s2));
    EXPECT_EQ(s2.writes, 2u);
    EXPECT_EQ(s2.entry_count, 1u);
    EXPECT_FALSE(std::filesystem::exists(tail_file_1));
    const auto files2 = FindCacheFiles();
    ASSERT_EQ(files2.size(), 1u);
    const std::filesystem::path tail_file_2 = files2[0];

    // Turn 3: (+4 tokens = 20) resumes at 14, pauses at 18, supersedes
    // tail_file_2 so disk entry_count remains bounded at 1.
    const std::string reply2 = Content(r2) == "xx" ? "aa" : "xx";
    messages += "," + Message("assistant", reply2) + "," + Message("user", "a");
    rendered += reply2 + "#a";
    const std::string r3 = instance->CompleteMessages(messages, 2);
    ExpectResponse(r3, rendered, 2, 14);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t s3 = {};
    ASSERT_TRUE(instance->Stats(&s3));
    EXPECT_EQ(s3.writes, 3u);
    EXPECT_EQ(s3.entry_count, 1u);
    EXPECT_FALSE(std::filesystem::exists(tail_file_2));
    EXPECT_EQ(FindCacheFiles().size(), 1u);

    const std::string reply3 = Content(r3) == "xx" ? "aa" : "xx";
    messages += "," + Message("assistant", reply3) + "," + Message("user", "x");
    rendered += reply3 + "#x";
    instance->Stop();
  }

  // Fresh service restores the latest superseded 18-token tail frontier.
  {
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());
    loom_serve_text_prefix_disk_stats_t before = {};
    ASSERT_TRUE(instance->Stats(&before));
    EXPECT_EQ(before.entry_count, 1u);

    const std::string r4 = instance->CompleteMessages(messages, 2);
    ExpectResponse(r4, rendered, 2, 18);
    loom_serve_text_prefix_disk_stats_t after = {};
    ASSERT_TRUE(instance->Stats(&after));
    EXPECT_EQ(after.hits, 1u);
    instance->Stop();
  }
}

TEST_F(PrefixDiskServiceTest, OversizedPrefixRecordsWriteDroppedWithoutFiles) {
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4);
  options.prefix_disk.max_bytes = 64;  // Smaller than header + payload.
  auto instance = CreateInstance(options);
  ASSERT_FALSE(HasFatalFailure());

  const std::string prompt = "abxabb";
  ExpectResponse(instance->Complete(prompt, 2), prompt, 2, 0);
  instance->FlushDisk();

  loom_serve_text_prefix_disk_stats_t stats = {};
  ASSERT_TRUE(instance->Stats(&stats));
  EXPECT_EQ(stats.writes, 0u);
  EXPECT_GE(stats.writes_dropped, 1u);
  EXPECT_EQ(stats.entry_count, 0u);
  EXPECT_TRUE(FindCacheFiles().empty());
  instance->Stop();
}

std::string CachedMessage(const std::string& role, const std::string& content) {
  return "{\"role\":\"" + role + "\",\"content\":\"" + content +
         "\",\"cache_control\":{\"type\":\"ephemeral\"}}";
}

TEST_F(PrefixDiskServiceTest, ComposableContextMultiBreakpointCapturesAndBranches) {
  auto model_options = ModelOptions();
  model_options.checkpoint_capacity = 4;
  auto options = DiskServiceOptions(/*prefix_capacity=*/3, /*chunk_size=*/24,
                                    /*enable_disk=*/false);
  auto instance = CreateInstanceWithModelOptions(model_options, options);
  ASSERT_FALSE(HasFatalFailure());

  const std::string layer0 = CachedMessage("user", "abxa");
  const std::string layer1a = CachedMessage("user", "bbxa");
  const std::string layer1b = CachedMessage("user", "xxba");

  // Request 1: [Layer 0 (4), Layer 1A (8), Turn 1 (12)] with chunk_size=24 so
  // only explicit cache_control breakpoints pause and pin layers 4 and 8.
  ExpectResponse(
      instance->CompleteMessages(
          layer0 + "," + layer1a + "," + Message("user", "xabb"), 2),
      "abxabbxaxabb", 2, 0);

  // Branching request: [Layer 0, Layer 1B, Turn 1] hits pinned Layer 0 (4) and
  // pins Layer 1B (8) in the spare slot without evicting Layer 1A.
  ExpectResponse(
      instance->CompleteMessages(
          layer0 + "," + layer1b + "," + Message("user", "abab"), 2),
      "abxaxxbaabab", 2, 4);

  // Continuing branch A hits pinned Layer 1A (8).
  ExpectResponse(
      instance->CompleteMessages(
          layer0 + "," + layer1a + "," + Message("user", "aaaa"), 2),
      "abxabbxaaaaa", 2, 8);

  // Continuing branch B hits pinned Layer 1B (8).
  ExpectResponse(
      instance->CompleteMessages(
          layer0 + "," + layer1b + "," + Message("user", "bbbb"), 2),
      "abxaxxbabbbb", 2, 8);

  instance->Stop();
}

TEST_F(PrefixDiskServiceTest,
       ComposableContextPinnedProtectedFromTailOverwriteAndLruEviction) {
  // Part A: A prompt-end tail pause must never overwrite or evict pinned
  // composable ancestors when the table holds pinned layers.
  {
    ScopedPrefixPause pause("2", "1");
    auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/24,
                                      /*enable_disk=*/false);
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());

    const std::string layer0 = CachedMessage("user", "abxa");
    const std::string layer1 = CachedMessage("user", "bbxa");
    ExpectResponse(
        instance->CompleteMessages(
            layer0 + "," + layer1 + "," + Message("user", "xabb"), 2),
        "abxabbxaxabb", 2, 0);

    // Both pinned layers (4 and 8) must remain intact despite the tail pause
    // at token 10.
    ExpectResponse(
        instance->CompleteMessages(
            layer0 + "," + Message("user", "xxbax"), 2),
        "abxaxxbax", 2, 4);
    ExpectResponse(
        instance->CompleteMessages(
            layer0 + "," + layer1 + "," + Message("user", "aaaa"), 2),
        "abxabbxaaaaa", 2, 8);
    instance->Stop();
  }

  // Part B: LRU eviction prefers evicting a newer non-pinned entry before an
  // older pinned breakpoint.
  {
    ScopedPrefixPause pause("0", "1");
    auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4,
                                      /*enable_disk=*/false);
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());

    // Slot 0: pinned "abxa" (older serial).
    ExpectResponse(
        instance->CompleteMessages(
            CachedMessage("user", "abxa") + "," + Message("user", "bb"), 2),
        "abxabb", 2, 0);
    // Slot 1: non-pinned natural chunk "baxa" (newer serial).
    ExpectResponse(instance->Complete("baxabb", 2), "baxabb", 2, 0);
    // New unpinned branch "xaba" must evict non-pinned "baxa" rather than
    // older pinned "abxa".
    ExpectResponse(instance->Complete("xababb", 2), "xababb", 2, 0);

    // Pinned "abxa" survives; unpinned "baxa" was evicted.
    ExpectResponse(instance->Complete("abxaxx", 2), "abxaxx", 2, 4);
    ExpectResponse(instance->Complete("baxaxx", 2), "baxaxx", 2, 0);
    instance->Stop();
  }
}

TEST_F(PrefixDiskServiceTest,
       ComposableContextDiskPersistenceAcrossRestartWithZeroUlpParity) {
  ScopedPrefixPause pause("2", "1");
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/24,
                                    /*enable_disk=*/true);
  // Set min_tokens and min_delta_tokens higher than our 4-token and 8-token
  // composable layers: explicit pinned breakpoints bypass both thresholds.
  options.prefix_disk.min_tokens = 16;
  options.prefix_disk.min_delta_tokens = 16;

  const std::string layer0 = CachedMessage("user", "abxa");
  const std::string layer1a = CachedMessage("user", "bbxa");
  const std::string layer1b = CachedMessage("user", "xxba");

  {
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());
    ExpectResponse(
        instance->CompleteMessages(
            layer0 + "," + layer1a + "," + Message("user", "xabb"), 2),
        "abxabbxaxabb", 2, 0);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t stats = {};
    ASSERT_TRUE(instance->Stats(&stats));
    EXPECT_EQ(stats.writes, 2u);
    EXPECT_EQ(stats.entry_count, 2u);
    instance->Stop();
  }

  // Fresh service after restart restores both Layer 0 (4) and Layer 1A (8)
  // from NVMe with exact 0-ULP output parity despite min_tokens=16.
  {
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());
    loom_serve_text_prefix_disk_stats_t before = {};
    ASSERT_TRUE(instance->Stats(&before));
    EXPECT_EQ(before.entry_count, 2u);

    // Branch B hits Layer 0 (4) on NVMe.
    ExpectResponse(
        instance->CompleteMessages(
            layer0 + "," + layer1b + "," + Message("user", "aaaa"), 2),
        "abxaxxbaaaaa", 2, 4);

    // Branch A upgrades from 4-token RAM Layer 0 to 8-token NVMe Layer 1A
    // even though 8 - 4 = 4 < min_delta_tokens = 16.
    ExpectResponse(
        instance->CompleteMessages(
            layer0 + "," + layer1a + "," + Message("user", "aaaa"), 2),
        "abxabbxaaaaa", 2, 8);

    loom_serve_text_prefix_disk_stats_t after = {};
    ASSERT_TRUE(instance->Stats(&after));
    EXPECT_GE(after.hits, 2u);
    EXPECT_EQ(after.errors, 0u);
    instance->Stop();
  }
}

TEST_F(PrefixDiskServiceTest,
       ComposableContextConcurrentTwoRowBreakpointsBothCaptured) {
  auto model_options = ModelOptions();
  model_options.row_count = 2;
  model_options.checkpoint_capacity = 4;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &model_options, host_allocator_, &model_));

  auto options = DiskServiceOptions(/*prefix_capacity=*/3, /*chunk_size=*/24,
                                    /*enable_disk=*/true);
  options.row_count = 2;
  options.prefix_disk.min_tokens = 16;
  options.prefix_disk.min_delta_tokens = 16;

  {
    ScopedService scoped;
    IREE_ASSERT_OK(loom_serve_text_service_allocate(
        model_, &options, nullptr, host_allocator_, &scoped.service));
    scoped.interface = loom_serve_text_service_interface(scoped.service);
    const auto& interface = scoped.interface;
    Observe(interface);

    // Enqueue two distinct requests simultaneously so both pack into the SAME
    // prefill epoch and pause on their explicit 4-token cache_control
    // breakpoints concurrently.
    const std::string req_a =
        CachedMessage("user", "abxa") + "," + Message("user", "bbbb");
    const std::string req_b =
        CachedMessage("user", "baxa") + "," + Message("user", "aaaa");
    const int c1 = Send(Request(req_a, 2));
    const int c2 = Send(Request(req_b, 2));
    loom_serve_http_connection_t* conn1 = nullptr;
    loom_serve_http_connection_t* conn2 = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(c1, interface, &conn1));
    ASSERT_NO_FATAL_FAILURE(Accept(c2, interface, &conn2));

    const auto both_done = [&] {
      return interface.telemetry.counters->completed == 2u &&
             !interface.runtime.vtable->is_pending(interface.runtime.self) &&
             !interface.runtime.vtable->is_active(interface.runtime.self) &&
             interface.snapshot(interface.runtime.self).queued_requests == 0u;
    };
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, both_done));
    ExpectResponse(Read(c1), "abxabbbb", 2, 0);
    ExpectResponse(Read(c2), "baxaaaaa", 2, 0);

    // Confirm both rows packed together into a single 2-row prefill epoch and
    // BOTH explicit breakpoints were captured sequentially from that same epoch
    // (RAM + NVMe) with zero intervening epochs.
    bool saw_packed_two_row_prefill = false;
    uint64_t captures_after_packed_epoch = 0;
    {
      uint64_t cursor = 0;
      const uint64_t head =
          loom_runtime_telemetry_stream_head(interface.telemetry.stream);
      bool counting_captures = false;
      while (cursor < head) {
        loom_runtime_telemetry_record_t record;
        ASSERT_EQ(loom_runtime_telemetry_stream_read(interface.telemetry.stream,
                                                     &cursor, &record),
                  LOOM_RUNTIME_TELEMETRY_READ_RECORD);
        if (record.event == &LOOM_SERVICE_TEXT_EPOCH) {
          loom_service_text_epoch_record_t epoch_rec = {};
          std::memcpy(&epoch_rec, record.data.words, sizeof(epoch_rec));
          if (!saw_packed_two_row_prefill && epoch_rec.spans == 2u &&
              epoch_rec.prefill_tokens == 8u) {
            saw_packed_two_row_prefill = true;
            counting_captures = true;
          } else if (counting_captures) {
            counting_captures = false;
          }
        } else if (counting_captures &&
                   record.event == &LOOM_SERVICE_TEXT_PREFIX_CAPTURE) {
          ++captures_after_packed_epoch;
        }
      }
    }
    EXPECT_TRUE(saw_packed_two_row_prefill);
    EXPECT_EQ(captures_after_packed_epoch, 2u);

    loom_serve_text_service_flush_prefix_disk_for_test(scoped.service);
    loom_serve_text_prefix_disk_stats_t stats = {};
    ASSERT_TRUE(
        loom_serve_text_service_prefix_disk_stats(scoped.service, &stats));
    EXPECT_EQ(stats.writes, 2u);
    EXPECT_EQ(stats.entry_count, 2u);

    // Follow-up requests extending EACH row's prefix must BOTH hit RAM.
    const int c3 = Send(Request(Message("user", "abxaxxxx"), 2));
    const int c4 = Send(Request(Message("user", "baxaxxxx"), 2));
    loom_serve_http_connection_t* conn3 = nullptr;
    loom_serve_http_connection_t* conn4 = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(c3, interface, &conn3));
    ASSERT_NO_FATAL_FAILURE(Accept(c4, interface, &conn4));
    const auto all_four_done = [&] {
      return interface.telemetry.counters->completed == 4u &&
             !interface.runtime.vtable->is_pending(interface.runtime.self) &&
             !interface.runtime.vtable->is_active(interface.runtime.self) &&
             interface.snapshot(interface.runtime.self).queued_requests == 0u;
    };
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, all_four_done));
    ExpectResponse(Read(c3), "abxaxxxx", 2, 4);
    ExpectResponse(Read(c4), "baxaxxxx", 2, 4);

    scoped.Reset();
  }
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;

  // Fresh service after restart must restore BOTH pinned layers from NVMe.
  {
    auto instance = CreateInstanceWithModelOptions(model_options, options);
    ASSERT_FALSE(HasFatalFailure());
    loom_serve_text_prefix_disk_stats_t before = {};
    ASSERT_TRUE(instance->Stats(&before));
    EXPECT_EQ(before.entry_count, 2u);

    ExpectResponse(instance->Complete("abxaabab", 2), "abxaabab", 2, 4);
    ExpectResponse(instance->Complete("baxababa", 2), "baxababa", 2, 4);
    loom_serve_text_prefix_disk_stats_t after = {};
    ASSERT_TRUE(instance->Stats(&after));
    EXPECT_GE(after.hits, 2u);
    instance->Stop();
  }
}

TEST_F(PrefixDiskServiceTest,
       ComposableContextUnpinnedToPinnedPromotionUpgradesRamAndDisk) {
  // Part A: An unpinned RAM prefix below disk min_tokens gets promoted to
  // pinned when a cache_control request hits it, persisting it to NVMe so it
  // survives restart.
  {
    auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/4,
                                      /*enable_disk=*/true);
    options.prefix_disk.min_tokens = 16;
    options.prefix_disk.min_delta_tokens = 16;

    {
      auto instance = CreateInstance(options);
      ASSERT_FALSE(HasFatalFailure());

      // Request 1 (no cache_control): natural 4-token chunk capture into RAM,
      // NOT written to disk (4 < min_tokens=16).
      ExpectResponse(instance->Complete("abxabb", 2), "abxabb", 2, 0);
      instance->FlushDisk();
      loom_serve_text_prefix_disk_stats_t s1 = {};
      ASSERT_TRUE(instance->Stats(&s1));
      EXPECT_EQ(s1.writes, 0u);
      EXPECT_EQ(s1.entry_count, 0u);

      // Request 2 (with cache_control at 4 tokens): hits the unpinned RAM entry
      // at admission, promotes it to pinned, and schedules NVMe persistence.
      ExpectResponse(
          instance->CompleteMessages(
              CachedMessage("user", "abxa") + "," + Message("user", "xxxx"), 2),
          "abxaxxxx", 2, 4);
      instance->FlushDisk();
      loom_serve_text_prefix_disk_stats_t s2 = {};
      ASSERT_TRUE(instance->Stats(&s2));
      EXPECT_EQ(s2.writes, 1u);
      EXPECT_EQ(s2.entry_count, 1u);
      instance->Stop();
    }

    // Restart: the promoted 4-token layer reloads from NVMe despite
    // min_tokens=16.
    {
      auto instance = CreateInstance(options);
      ASSERT_FALSE(HasFatalFailure());
      loom_serve_text_prefix_disk_stats_t before = {};
      ASSERT_TRUE(instance->Stats(&before));
      EXPECT_EQ(before.entry_count, 1u);

      ExpectResponse(instance->Complete("abxaaaaa", 2), "abxaaaaa", 2, 4);
      loom_serve_text_prefix_disk_stats_t after = {};
      ASSERT_TRUE(instance->Stats(&after));
      EXPECT_GE(after.hits, 1u);
      instance->Stop();
    }
  }

  // Clear directory for Part B.
  {
    std::error_code ec;
    std::filesystem::remove_all(cache_dir_, ec);
    ASSERT_TRUE(std::filesystem::create_directories(cache_dir_, ec))
        << ec.message();
  }

  // Part B: An entry ALREADY persisted to disk as unpinned (tail=true) gets
  // upgraded on disk to LOOM_PREFIX_DISK_FLAG_PINNED when promoted, superseding
  // the old unpinned file and surviving restart below min_tokens.
  {
    ScopedPrefixPause pause("2", "1");
    auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/24,
                                      /*enable_disk=*/true);
    options.prefix_disk.min_tokens = 4;
    options.prefix_disk.min_delta_tokens = 4;

    {
      auto instance = CreateInstance(options);
      ASSERT_FALSE(HasFatalFailure());

      // Turn 1 (no cache_control): 6 tokens pauses at 4 (tail=true, unpinned)
      // and writes 1 unpinned file on disk.
      ExpectResponse(instance->Complete("abxabb", 2), "abxabb", 2, 0);
      instance->FlushDisk();
      loom_serve_text_prefix_disk_stats_t s1 = {};
      ASSERT_TRUE(instance->Stats(&s1));
      ASSERT_EQ(s1.writes, 1u);
      ASSERT_EQ(s1.entry_count, 1u);
      const auto files1 = FindCacheFiles();
      ASSERT_EQ(files1.size(), 1u);
      const std::filesystem::path old_unpinned_file = files1[0];

      // Turn 2 (cache_control at 4 and 8): hits the unpinned 4-token RAM entry
      // at admission -> upgrades it on disk (superseding old_unpinned_file) AND
      // pins layer 8!
      ExpectResponse(
          instance->CompleteMessages(CachedMessage("user", "abxa") + "," +
                                         CachedMessage("user", "bbxa") + "," +
                                         Message("user", "aa"),
                                     2),
          "abxabbxaaa", 2, 4);
      instance->FlushDisk();
      loom_serve_text_prefix_disk_stats_t s2 = {};
      ASSERT_TRUE(instance->Stats(&s2));
      EXPECT_EQ(s2.entry_count, 2u);
      EXPECT_FALSE(std::filesystem::exists(old_unpinned_file));
      EXPECT_EQ(FindCacheFiles().size(), 2u);
      instance->Stop();
    }

    // Restart with min_tokens=16: BOTH upgraded 4-token "abxa" (now pinned!)
    // and 8-token "abxabbxa" reload and serve below min_tokens=16!
    options.prefix_disk.min_tokens = 16;
    options.prefix_disk.min_delta_tokens = 16;
    {
      auto instance = CreateInstance(options);
      ASSERT_FALSE(HasFatalFailure());
      loom_serve_text_prefix_disk_stats_t before = {};
      ASSERT_TRUE(instance->Stats(&before));
      EXPECT_EQ(before.entry_count, 2u);

      ExpectResponse(instance->Complete("abxaxxxx", 2), "abxaxxxx", 2, 4);
      // A cache_control request checks disk even when 8 - 4 < min_delta_tokens
      // and restores the 8-token pinned layer.
      ExpectResponse(
          instance->CompleteMessages(CachedMessage("user", "abxa") + "," +
                                         CachedMessage("user", "bbxa") + "," +
                                         Message("user", "xx"),
                                     2),
          "abxabbxaxx", 2, 8);
      loom_serve_text_prefix_disk_stats_t after = {};
      ASSERT_TRUE(instance->Stats(&after));
      EXPECT_GE(after.hits, 2u);
      instance->Stop();
    }
  }
}

TEST_F(PrefixDiskServiceTest,
       LiveRowContinuationPersistsGrowingConversationAcrossRestart) {
  ScopedPrefixPause pause("2", "4");
  // Single large chunk_size so captures happen via tail-pause on live-row
  // continuations, matching real Hermes multi-turn conversations that start
  // below min_tokens and grow turn-by-turn on the same resident row.
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/64);
  options.prefix_disk.min_tokens = 10;
  options.prefix_disk.min_delta_tokens = 4;

  std::string messages = Message("user", "abxabb");  // 6 tokens (< min_tokens=10)
  std::string rendered = "abxabb";
  size_t expected_cached_after_restart = 0;
  {
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());

    // Turn 1: 6 tokens (< min_tokens=10) -> pauses at 4 in RAM, 0 disk writes.
    const std::string r1 = instance->CompleteMessages(messages, 2);
    ExpectResponse(r1, rendered, 2, 0);
    const std::string reply1 = Content(r1);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t s1 = {};
    ASSERT_TRUE(instance->Stats(&s1));
    EXPECT_EQ(s1.writes, 0u);
    EXPECT_EQ(s1.entry_count, 0u);

    // Turn 2: feed back the ACTUAL reply1 (hits live-row continuation!) + 5
    // user tokens -> total prompt = 6 + 2 + 1('#') + 5 = 14 tokens.
    // Live row cached_tokens = 6 + 2 - 1 = 7 (EOS stays pending until next
    // turn). Growing across min_tokens=10 must persist a tail frontier (~12)
    // to NVMe!
    messages += "," + Message("assistant", reply1) + "," +
                Message("user", "xabxa");
    rendered += reply1 + "#xabxa";
    const std::string r2 = instance->CompleteMessages(messages, 2);
    ExpectResponse(r2, rendered, 2, 7);
    const std::string reply2 = Content(r2);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t s2 = {};
    ASSERT_TRUE(instance->Stats(&s2));
    EXPECT_GE(s2.writes, 1u);
    EXPECT_EQ(s2.entry_count, 1u);

    // Turn 3: small incremental turn (+1 user token after 2 reply + 1 '#' ->
    // suffix = 2(pending EOS + '#')? actually 1(EOS) + 1('#') + 1('b') = 3
    // tokens, then Turn 4 with a tiny 1-char user turn so we exercise BOTH
    // multi-turn accumulation across small turns and short-suffix pause!).
    messages += "," + Message("assistant", reply2) + "," + Message("user", "b");
    rendered += reply2 + "#b";
    const std::string r3 = instance->CompleteMessages(messages, 2);
    ExpectResponse(r3, rendered, 2, 15);
    const std::string reply3 = Content(r3);

    // Turn 4: another small turn pushing total past 12 + 4 = 16 -> total=22.
    messages += "," + Message("assistant", reply3) + "," +
                Message("user", "abx");
    rendered += reply3 + "#abx";
    const std::string r4 = instance->CompleteMessages(messages, 2);
    ExpectResponse(r4, rendered, 2, 19);
    const std::string reply4 = Content(r4);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t s4 = {};
    ASSERT_TRUE(instance->Stats(&s4));
    EXPECT_GE(s4.writes, 2u);
    EXPECT_EQ(s4.entry_count, 1u);

    // Prepare Turn 5 (sent after cold restart).
    messages += "," + Message("assistant", reply4) + "," + Message("user", "a");
    rendered += reply4 + "#a";
    // Turn 4 had 24 prompt tokens -> tail pause at 22 (or 20 if short suffix).
    expected_cached_after_restart = 20;
    instance->Stop();
  }

  // Cold restart: Turn 5 must restore the multi-turn prefix from NVMe!
  {
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());
    loom_serve_text_prefix_disk_stats_t before = {};
    ASSERT_TRUE(instance->Stats(&before));
    EXPECT_EQ(before.entry_count, 1u);

    const std::string r5 = instance->CompleteMessages(messages, 2);
    EXPECT_EQ(Content(r5), Oracle::Complete(rendered, 2));
    // Must restore >= 20 tokens (Turn 4's captured tail) from NVMe, NOT 0!
    const size_t pos = r5.find("\"cached_tokens\":");
    ASSERT_NE(pos, std::string::npos) << r5;
    const size_t cached =
        std::stoull(r5.substr(pos + std::strlen("\"cached_tokens\":")));
    EXPECT_GE(cached, expected_cached_after_restart) << r5;

    loom_serve_text_prefix_disk_stats_t after = {};
    ASSERT_TRUE(instance->Stats(&after));
    EXPECT_EQ(after.hits, 1u);
    EXPECT_EQ(after.misses, 0u);
    instance->Stop();
  }
}

TEST_F(PrefixDiskServiceTest,
       LiveRowContinuationCacheControlBreakpointPersistsAcrossRestart) {
  ScopedPrefixPause pause("0", "1");
  auto options = DiskServiceOptions(/*prefix_capacity=*/2, /*chunk_size=*/64);
  options.prefix_disk.min_tokens = 32;  // High threshold; pinned must bypass.
  options.prefix_disk.min_delta_tokens = 32;

  std::string messages = Message("user", "abxa");
  std::string rendered = "abxa";
  {
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());

    // Turn 1: fresh 4-token request (below min_tokens, no cache_control).
    const std::string r1 = instance->CompleteMessages(messages, 2);
    ExpectResponse(r1, rendered, 2, 0);
    const std::string reply1 = Content(r1);
    instance->FlushDisk();
    loom_serve_text_prefix_disk_stats_t s1 = {};
    ASSERT_TRUE(instance->Stats(&s1));
    EXPECT_EQ(s1.entry_count, 0u);

    // Turn 2: live-row continuation with actual reply1 + a rolling
    // cache_control breakpoint placed inside the newly appended Turn 2 suffix!
    // Fixture renders consecutive user messages without separator:
    // "abxa" (4) + reply1 (2) + "#" (1) + "bbxa" (4) + "xx" (2) = 13 tokens,
    // breakpoint at 4 + 2 + 1 + 4 = 11.
    messages += "," + Message("assistant", reply1) + "," +
                CachedMessage("user", "bbxa") + "," + Message("user", "xx");
    rendered += reply1 + "#bbxaxx";
    const std::string r2 = instance->CompleteMessages(messages, 2);
    ExpectResponse(r2, rendered, 2, 5);
    instance->FlushDisk();

    loom_serve_text_prefix_disk_stats_t s2 = {};
    ASSERT_TRUE(instance->Stats(&s2));
    EXPECT_EQ(s2.writes, 1u);
    EXPECT_EQ(s2.entry_count, 1u);
    instance->Stop();
  }

  // Cold restart: a branched follow-up sharing the Turn 2 pinned breakpoint
  // must restore all 11 tokens from NVMe (even below min_tokens=32).
  {
    auto instance = CreateInstance(options);
    ASSERT_FALSE(HasFatalFailure());
    loom_serve_text_prefix_disk_stats_t before = {};
    ASSERT_TRUE(instance->Stats(&before));
    EXPECT_EQ(before.entry_count, 1u);

    // Replace the last user message ("xx" -> "aa") while keeping prefix through
    // the Turn 2 cache_control breakpoint ("bbxa").
    const size_t cut = messages.rfind("\"xx\"");
    ASSERT_NE(cut, std::string::npos);
    std::string branched = messages;
    branched.replace(cut, 4, "\"aa\"");
    std::string branched_rendered = rendered;
    branched_rendered.replace(branched_rendered.size() - 2, 2, "aa");

    const std::string r3 = instance->CompleteMessages(branched, 2);
    ExpectResponse(r3, branched_rendered, 2, 11);
    loom_serve_text_prefix_disk_stats_t after = {};
    ASSERT_TRUE(instance->Stats(&after));
    EXPECT_EQ(after.hits, 1u);
    instance->Stop();
  }
}

}  // namespace
