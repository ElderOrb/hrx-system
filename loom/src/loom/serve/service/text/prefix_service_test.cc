// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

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
#include "loom/serve/server/registry.h"
#include "loom/serve/server/router.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/prefix_disk_store.h"
#include "loom/serve/service/text/service.h"
#include "loom/serve/service/text/service_test_fixture.h"
#include "loom/serve/testing/http_harness.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/serve/transport/http/server.h"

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

    std::string Complete(const std::string& prompt, size_t limit = 2,
                         const std::string& headers = "") {
      const std::string body =
          SourceTextServiceTest::Request(Message("user", prompt), limit);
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
    return std::make_unique<ServiceInstance>(
        host_, group_, device_, storage_owner_, ModelOptions(), ServerOptions(),
        options, host_allocator_);
  }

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
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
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
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
  Read(client, /*allow_empty=*/true);
  for (iree_host_size_t i = 0; i < options.row_count; ++i) {
    loom_serve_text_row_reset_retired(loom_serve_text_model_row(model_, i));
  }
  const auto pool = loom_serve_text_model_pool_usage(model_);
  EXPECT_EQ(pool.available, pool.capacity);
}

}  // namespace
