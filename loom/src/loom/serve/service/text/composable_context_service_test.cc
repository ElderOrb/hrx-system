// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"
#include "loom/serve/server/registry.h"
#include "loom/serve/server/router.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/prefix_disk_store.h"
#include "loom/serve/service/text/service.h"
#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;

class ComposableContextServiceTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.checkpoint_capacity = 6;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 4;
    return options;
  }

  static size_t ParseSizeField(const std::string& response,
                               const std::string& field) {
    const std::string needle = "\"" + field + "\":";
    const size_t pos = response.find(needle);
    if (pos == std::string::npos) {
      return SIZE_MAX;
    }
    return std::stoull(response.substr(pos + needle.size()));
  }

  static std::string ExtractJsonBody(const std::string& http_response) {
    const size_t pos = http_response.find("\r\n\r\n");
    return pos == std::string::npos ? std::string()
                                    : http_response.substr(pos + 4);
  }
};

class SingleSlotComposableContextTest : public ComposableContextServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = ComposableContextServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 1;
    return options;
  }
};

class DisabledPrefixComposableContextTest
    : public ComposableContextServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = ComposableContextServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 0;
    return options;
  }
};

class TightPoolComposableContextTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.row_count = 1;
    options.checkpoint_capacity = 2;
    // block_size=4 -> exactly 3 KV blocks total (12 tokens).
    options.pool_capacity = 12;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.row_count = 1;
    options.prefix_cache_capacity = 1;
    return options;
  }

  static size_t ParseSizeField(const std::string& response,
                               const std::string& field) {
    const std::string needle = "\"" + field + "\":";
    const size_t pos = response.find(needle);
    if (pos == std::string::npos) {
      return SIZE_MAX;
    }
    return std::stoull(response.substr(pos + needle.size()));
  }
};

class ManagedComposableContextTest : public SourceTextServiceTest {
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

  void RestartHttpServer() {
    if (http_.joinable()) {
      loom_serve_http_server_request_stop(server_);
      IREE_ASSERT_OK(http_.Join());
    }
    loom_runtime_device_group_set_observer(group_, {});
    IREE_ASSERT_OK(loom_serve_http_listener_free(listener_));
    listener_ = nullptr;
    loom_serve_http_server_free(server_);
    server_ = nullptr;

    auto server_options = ServerOptions();
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        loom_runtime_host_proactor_pool(host_), &server_options,
        host_allocator_, &server_));
    auto listener_options = loom_serve_http_listener_options_default();
    listener_options.address = IREE_SV("127.0.0.1:0");
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(
        server_, &listener_options, host_allocator_, &listener_));
    IREE_ASSERT_OK(http_.Initialize(server_, listener_));
  }

  std::string prefix_disk_dir_storage_;
};

TEST_F(ComposableContextServiceTest,
       BaseAndChildCompositionHeaderListDeleteAndParity) {
  Start(4);

  // 1. POST /v1/contexts base layer (6 tokens, 0 cached).
  const std::string base_req =
      R"({"model":"fixture-text","id":"base","messages":[)" +
      Message("system", "abxabb") + "]}";
  const std::string base_resp =
      Read(Send(base_req, "", "/v1/contexts", "POST"));
  ASSERT_EQ(base_resp.find("HTTP/1.1 201 Created"), 0u) << base_resp;
  EXPECT_NE(base_resp.find(R"("id":"base")"), std::string::npos) << base_resp;
  EXPECT_NE(base_resp.find(R"("object":"context")"), std::string::npos)
      << base_resp;
  EXPECT_NE(base_resp.find(R"("model":"fixture-text")"), std::string::npos)
      << base_resp;
  EXPECT_NE(base_resp.find(R"("parent":null)"), std::string::npos) << base_resp;
  EXPECT_EQ(ParseSizeField(base_resp, "token_count"), 6u) << base_resp;
  EXPECT_EQ(ParseSizeField(base_resp, "cached_tokens"), 0u) << base_resp;
  EXPECT_NE(base_resp.find(R"("persisted":false)"), std::string::npos)
      << base_resp;

  // 2. POST /v1/contexts child layer referencing parent "base":
  //    MUST hit "base" (cached_tokens == 6 -> ZERO base re-prefill!).
  const std::string child_req =
      R"({"model":"fixture-text","id":"child","parent":"base","messages":[)" +
      Message("user", "xaxabb") + "]}";
  const std::string child_resp =
      Read(Send(child_req, "", "/v1/contexts", "POST"));
  ASSERT_EQ(child_resp.find("HTTP/1.1 201 Created"), 0u) << child_resp;
  EXPECT_NE(child_resp.find(R"("id":"child")"), std::string::npos)
      << child_resp;
  EXPECT_NE(child_resp.find(R"("parent":"base")"), std::string::npos)
      << child_resp;
  EXPECT_EQ(ParseSizeField(child_resp, "token_count"), 12u) << child_resp;
  EXPECT_EQ(ParseSizeField(child_resp, "cached_tokens"), 6u) << child_resp;

  // 3. POST /v1/contexts auto-generated ID and standalone addon layer.
  const std::string addon_req =
      R"({"model":"fixture-text","id":"addon","messages":[)" +
      Message("user", "axbb") + "]}";
  const std::string addon_resp =
      Read(Send(addon_req, "", "/v1/contexts", "POST"));
  ASSERT_EQ(addon_resp.find("HTTP/1.1 201 Created"), 0u) << addon_resp;
  EXPECT_EQ(ParseSizeField(addon_resp, "token_count"), 4u) << addon_resp;

  const std::string auto_req = R"({"model":"fixture-text","messages":[)" +
                               Message("user", "baxa") + "]}";
  const std::string auto_resp =
      Read(Send(auto_req, "", "/v1/contexts", "POST"));
  ASSERT_EQ(auto_resp.find("HTTP/1.1 201 Created"), 0u) << auto_resp;
  EXPECT_NE(auto_resp.find(R"("id":"ctx-)"), std::string::npos) << auto_resp;

  // 4. GET /v1/contexts and GET /v1/contexts/{id}.
  const std::string list_resp = Read(Send("", "", "/v1/contexts", "GET"));
  ASSERT_EQ(list_resp.find("HTTP/1.1 200 OK"), 0u) << list_resp;
  EXPECT_NE(list_resp.find(R"("object":"list")"), std::string::npos)
      << list_resp;
  EXPECT_NE(list_resp.find(R"("id":"base")"), std::string::npos) << list_resp;
  EXPECT_NE(list_resp.find(R"("id":"child")"), std::string::npos) << list_resp;
  EXPECT_NE(list_resp.find(R"("id":"addon")"), std::string::npos) << list_resp;

  const std::string get_child = Read(Send("", "", "/v1/contexts/child", "GET"));
  ASSERT_EQ(get_child.find("HTTP/1.1 200 OK"), 0u) << get_child;
  EXPECT_NE(get_child.find(R"("id":"child")"), std::string::npos) << get_child;
  EXPECT_NE(get_child.find(R"("parent":"base")"), std::string::npos)
      << get_child;
  EXPECT_EQ(ParseSizeField(get_child, "token_count"), 12u) << get_child;
  EXPECT_NE(get_child.find(R"("created":)"), std::string::npos) << get_child;

  // 5. POST /v1/chat/completions with "context": "child" -> cached_tokens == 12
  //    AND byte-for-byte identical output vs full inline prompt!
  const std::string inline_chat = Read(Send(
      Request(Message("system", "abxabb") + "," + Message("user", "xaxabb") +
                  "," + Message("user", "ab"),
              4)));
  const std::string expected_output = Content(inline_chat);
  EXPECT_EQ(expected_output, Oracle::Complete("abxabbxaxabbab", 4));

  const std::string ctx_chat_body =
      R"({"model":"fixture-text","context":"child","stream":true,"stream_options":{"include_usage":true},"max_tokens":4,"messages":[)" +
      Message("user", "ab") + "]}";
  const std::string ctx_chat = Read(Send(ctx_chat_body));
  EXPECT_EQ(Content(ctx_chat), expected_output) << ctx_chat;
  EXPECT_EQ(ParseSizeField(ctx_chat, "cached_tokens"), 12u) << ctx_chat;
  EXPECT_EQ(ParseSizeField(ctx_chat, "prompt_tokens"), 14u) << ctx_chat;

  // 6. POST /v1/chat/completions with X-Loom-Context: child header.
  const std::string header_chat = Read(Send(
      Request(Message("user", "ba"), 4), "X-Loom-Context: child\r\n"));
  EXPECT_EQ(Content(header_chat), Oracle::Complete("abxabbxaxabbba", 4))
      << header_chat;
  EXPECT_EQ(ParseSizeField(header_chat, "cached_tokens"), 12u) << header_chat;

  // 7. POST /v1/chat/completions with "contexts": ["base", "addon"] (10 prefix
  //    tokens): first request hits base (6) and auto-pins base+addon (10);
  //    second request hits 10!
  const std::string multi_chat_1 = Read(Send(
      R"({"model":"fixture-text","contexts":["base","addon"],"stream":true,"stream_options":{"include_usage":true},"max_tokens":3,"messages":[)" +
      Message("user", "ab") + "]}"));
  EXPECT_EQ(Content(multi_chat_1), Oracle::Complete("abxabbaxbbab", 3))
      << multi_chat_1;
  EXPECT_GE(ParseSizeField(multi_chat_1, "cached_tokens"), 6u) << multi_chat_1;

  const std::string multi_chat_2 = Read(Send(
      R"({"model":"fixture-text","contexts":["base","addon"],"stream":true,"stream_options":{"include_usage":true},"max_tokens":3,"messages":[)" +
      Message("user", "xx") + "]}"));
  EXPECT_EQ(Content(multi_chat_2), Oracle::Complete("abxabbaxbbxx", 3))
      << multi_chat_2;
  EXPECT_EQ(ParseSizeField(multi_chat_2, "cached_tokens"), 10u) << multi_chat_2;

  // 8. DELETE /v1/contexts/base: "child" MUST continue working independently!
  const std::string del_base =
      Read(Send("", "", "/v1/contexts/base", "DELETE"));
  ASSERT_EQ(del_base.find("HTTP/1.1 200 OK"), 0u) << del_base;
  EXPECT_NE(del_base.find(R"("id":"base")"), std::string::npos) << del_base;
  EXPECT_NE(del_base.find(R"("deleted":true)"), std::string::npos) << del_base;

  const std::string get_base_after =
      Read(Send("", "", "/v1/contexts/base", "GET"));
  EXPECT_EQ(get_base_after.find("HTTP/1.1 404"), 0u) << get_base_after;

  const std::string child_after_del = Read(Send(ctx_chat_body));
  EXPECT_EQ(Content(child_after_del), expected_output) << child_after_del;
  EXPECT_EQ(ParseSizeField(child_after_del, "cached_tokens"), 12u)
      << child_after_del;

  const std::string deleted_base_chat = Read(Send(
      R"({"model":"fixture-text","context":"base","messages":[)" +
      Message("user", "ab") + "]}"));
  EXPECT_EQ(deleted_base_chat.find("HTTP/1.1 404"), 0u) << deleted_base_chat;
}

TEST_F(ComposableContextServiceTest, ToolsInheritanceAndOverride) {
  Start(4);

  // In control.loom each tool entry in tools[] renders one '#' token.
  const std::string create_req =
      R"({"model":"fixture-text","id":"with-tools","tools":[{"type":"function","function":{"name":"f"}}],"messages":[)" +
      Message("system", "abxab") + "]}";
  const std::string create_resp =
      Read(Send(create_req, "", "/v1/contexts", "POST"));
  ASSERT_EQ(create_resp.find("HTTP/1.1 201 Created"), 0u) << create_resp;
  EXPECT_EQ(ParseSizeField(create_resp, "token_count"), 6u) << create_resp;

  // Chat omitting "tools" inherits the context tool -> renders "#abxabbb" and
  // hits all 6 cached tokens.
  const std::string inherited_chat = Read(Send(
      R"({"model":"fixture-text","context":"with-tools","stream":true,"stream_options":{"include_usage":true},"max_tokens":2,"messages":[)" +
      Message("user", "bb") + "]}"));
  EXPECT_EQ(Content(inherited_chat), Oracle::Complete("#abxabbb", 2))
      << inherited_chat;
  EXPECT_EQ(ParseSizeField(inherited_chat, "cached_tokens"), 6u)
      << inherited_chat;
  EXPECT_EQ(ParseSizeField(inherited_chat, "prompt_tokens"), 8u)
      << inherited_chat;

  // Chat with explicit "tools": [] overrides context tools -> renders "abxabbb".
  const std::string override_chat = Read(Send(
      R"({"model":"fixture-text","context":"with-tools","tools":[],"stream":true,"stream_options":{"include_usage":true},"max_tokens":2,"messages":[)" +
      Message("user", "bb") + "]}"));
  EXPECT_EQ(Content(override_chat), Oracle::Complete("abxabbb", 2))
      << override_chat;
  EXPECT_EQ(ParseSizeField(override_chat, "prompt_tokens"), 7u)
      << override_chat;
}

TEST_F(ComposableContextServiceTest, TinyContextBelowBlockSize) {
  Start(4);

  const std::string tiny_req =
      R"({"model":"fixture-text","id":"tiny","messages":[)" +
      Message("system", "ab") + "]}";
  const std::string tiny_resp =
      Read(Send(tiny_req, "", "/v1/contexts", "POST"));
  ASSERT_EQ(tiny_resp.find("HTTP/1.1 201 Created"), 0u) << tiny_resp;
  EXPECT_EQ(ParseSizeField(tiny_resp, "token_count"), 2u) << tiny_resp;

  const std::string chat_resp = Read(Send(
      R"({"model":"fixture-text","context":"tiny","stream":true,"stream_options":{"include_usage":true},"max_tokens":3,"messages":[)" +
      Message("user", "xabb") + "]}"));
  EXPECT_EQ(Content(chat_resp), Oracle::Complete("abxabb", 3)) << chat_resp;
  EXPECT_EQ(ParseSizeField(chat_resp, "cached_tokens"), 2u) << chat_resp;
}

TEST_F(SingleSlotComposableContextTest,
       EvictedContextAutoRepinsViaInjectedCacheControl) {
  Start(4);

  // Create ctx_a (6 tokens), then ctx_b (6 tokens) which evicts ctx_a from the
  // single RAM prefix slot.
  ASSERT_EQ(
      Read(Send(R"({"model":"fixture-text","id":"ctx_a","messages":[)" +
                    Message("system", "abxabb") + "]}",
                "", "/v1/contexts", "POST"))
          .find("HTTP/1.1 201 Created"),
      0u);
  ASSERT_EQ(
      Read(Send(R"({"model":"fixture-text","id":"ctx_b","messages":[)" +
                    Message("system", "baxaxx") + "]}",
                "", "/v1/contexts", "POST"))
          .find("HTTP/1.1 201 Created"),
      0u);

  // First chat using evicted ctx_a misses (0 cached) and re-pins ctx_a at 6.
  const std::string miss_chat = Read(Send(
      R"({"model":"fixture-text","context":"ctx_a","stream":true,"stream_options":{"include_usage":true},"max_tokens":2,"messages":[)" +
      Message("user", "ab") + "]}"));
  EXPECT_EQ(Content(miss_chat), Oracle::Complete("abxabbab", 2)) << miss_chat;
  EXPECT_EQ(ParseSizeField(miss_chat, "cached_tokens"), 0u) << miss_chat;

  // Second chat using ctx_a hits the re-pinned 6-token frontier!
  const std::string hit_chat = Read(Send(
      R"({"model":"fixture-text","context":"ctx_a","stream":true,"stream_options":{"include_usage":true},"max_tokens":2,"messages":[)" +
      Message("user", "ba") + "]}"));
  EXPECT_EQ(Content(hit_chat), Oracle::Complete("abxabbba", 2)) << hit_chat;
  EXPECT_EQ(ParseSizeField(hit_chat, "cached_tokens"), 6u) << hit_chat;
}

TEST_F(ComposableContextServiceTest, ErrorGatesAndNegativeCases) {
  Start(4);

  // Missing parent -> 404.
  EXPECT_EQ(
      Read(Send(
               R"({"model":"fixture-text","id":"c1","parent":"missing","messages":[)" +
                   Message("user", "abxa") + "]}",
               "", "/v1/contexts", "POST"))
          .find("HTTP/1.1 404"),
      0u);

  // Create valid context "dup".
  ASSERT_EQ(Read(Send(R"({"model":"fixture-text","id":"dup","messages":[)" +
                          Message("user", "abxa") + "]}",
                      "", "/v1/contexts", "POST"))
                .find("HTTP/1.1 201 Created"),
            0u);

  // Duplicate ID -> 409 Conflict.
  EXPECT_EQ(Read(Send(R"({"model":"fixture-text","id":"dup","messages":[)" +
                          Message("user", "baxa") + "]}",
                      "", "/v1/contexts", "POST"))
                .find("HTTP/1.1 409"),
            0u);

  // Unknown context in chat -> 404.
  EXPECT_EQ(
      Read(Send(R"({"model":"fixture-text","context":"ghost","messages":[)" +
                Message("user", "ab") + "]}"))
          .find("HTTP/1.1 404"),
      0u);
  EXPECT_EQ(Read(Send(Request(Message("user", "ab"), 2),
                      "X-Loom-Context: ghost\r\n"))
                .find("HTTP/1.1 404"),
            0u);

  // Conflicting header + body -> 400.
  EXPECT_EQ(
      Read(Send(R"({"model":"fixture-text","context":"dup","messages":[)" +
                    Message("user", "ab") + "]}",
                "X-Loom-Context: dup\r\n"))
          .find("HTTP/1.1 400"),
      0u);

  // Both context and contexts -> 400.
  EXPECT_EQ(
      Read(Send(
               R"({"model":"fixture-text","context":"dup","contexts":["dup"],"messages":[)" +
               Message("user", "ab") + "]}"))
          .find("HTTP/1.1 400"),
      0u);

  // Malformed JSON -> 400.
  EXPECT_EQ(Read(Send("{not json", "", "/v1/contexts", "POST"))
                .find("HTTP/1.1 400"),
            0u);

  // Empty messages -> 400.
  EXPECT_EQ(Read(Send(R"({"model":"fixture-text","id":"e","messages":[]})", "",
                      "/v1/contexts", "POST"))
                .find("HTTP/1.1 400"),
            0u);

  // Empty tokenization -> 400.
  EXPECT_EQ(Read(Send(R"({"model":"fixture-text","id":"empty_tok","messages":[)" +
                          Message("user", "") + "]}",
                      "", "/v1/contexts", "POST"))
                .find("HTTP/1.1 400"),
            0u);

  // DELETE missing -> 404; GET missing -> 404.
  EXPECT_EQ(
      Read(Send("", "", "/v1/contexts/nope", "DELETE")).find("HTTP/1.1 404"),
      0u);
  EXPECT_EQ(Read(Send("", "", "/v1/contexts/nope", "GET")).find("HTTP/1.1 404"),
            0u);

  // Omitted id and explicit "id": null auto-generate "ctx-<serial>".
  const std::string auto_resp =
      Read(Send(R"({"model":"fixture-text","id":null,"messages":[)" +
                    Message("user", "baxa") + "]}",
                "", "/v1/contexts", "POST"));
  ASSERT_EQ(auto_resp.find("HTTP/1.1 201 Created"), 0u) << auto_resp;
  const size_t id_pos = auto_resp.find(R"("id":"ctx-)");
  ASSERT_NE(id_pos, std::string::npos) << auto_resp;
  const size_t id_start = id_pos + 6;
  const size_t id_end = auto_resp.find('"', id_start);
  ASSERT_NE(id_end, std::string::npos) << auto_resp;
  const std::string auto_id = auto_resp.substr(id_start, id_end - id_start);
  EXPECT_EQ(Read(Send("", "", "/v1/contexts/" + auto_id, "GET"))
                .find("HTTP/1.1 200 OK"),
            0u);
  EXPECT_EQ(Read(Send("", "", "/v1/contexts/" + auto_id, "DELETE"))
                .find("HTTP/1.1 200 OK"),
            0u);
}

TEST_F(DisabledPrefixComposableContextTest,
       RejectsCreateWhenPrefixCacheDisabled) {
  Start(4);

  const std::string resp =
      Read(Send(R"({"model":"fixture-text","id":"c1","messages":[)" +
                    Message("user", "abxa") + "]}",
                "", "/v1/contexts", "POST"));
  EXPECT_EQ(resp.find("HTTP/1.1 409"), 0u) << resp;

  // GET /v1/contexts still returns empty list cleanly.
  const std::string list_resp = Read(Send("", "", "/v1/contexts", "GET"));
  EXPECT_EQ(list_resp.find("HTTP/1.1 200 OK"), 0u) << list_resp;
  EXPECT_NE(list_resp.find(R"("data":[])"), std::string::npos) << list_resp;
}

TEST_F(ManagedComposableContextTest,
       PersistentNvmeContextLayersSurviveServerRestart) {
  iree::testing::TempFilePath marker("loom-composable-ctx-nvme", ".dir");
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
  disk_opts.min_tokens = 1024;  // Pinned contexts bypass min_tokens!
  disk_opts.min_delta_tokens = 1024;

  // --- Server 1: warm base + child contexts and persist to NVMe ---
  StartManagedWithPrefixDisk(disk_opts);
  const std::string decl = Declaration(
      "fixture-text", directory_, "open", R"(,"prefix_cache_capacity":4)");
  ASSERT_EQ(Read(Send(decl, "", "/v1/models/register")).find("HTTP/1.1 202"),
            0u);
  WaitModelState("fixture-text", R"("registration":"ready")");

  const std::string base_resp =
      Read(Send(R"({"model":"fixture-text","id":"base","messages":[)" +
                    Message("system", "abxabbxa") + "]}",
                "", "/v1/contexts", "POST"));
  ASSERT_EQ(base_resp.find("HTTP/1.1 201 Created"), 0u) << base_resp;
  EXPECT_NE(base_resp.find(R"("persisted":true)"), std::string::npos)
      << base_resp;

  const std::string child_resp = Read(Send(
      R"({"model":"fixture-text","id":"child","parent":"base","messages":[)" +
          Message("user", "baxabbxa") + "]}",
      "", "/v1/contexts", "POST"));
  ASSERT_EQ(child_resp.find("HTTP/1.1 201 Created"), 0u) << child_resp;
  EXPECT_NE(child_resp.find(R"("cached_tokens":8)"), std::string::npos)
      << child_resp;
  EXPECT_NE(child_resp.find(R"("persisted":true)"), std::string::npos)
      << child_resp;

  // Wait for both NVMe writes to complete on disk.
  const std::string metrics = WaitForMetricAtLeast(
      "loom_serve_model_prefix_disk_writes_total", "fixture-text", 2);
  uint64_t writes = 0;
  ASSERT_TRUE(ParseMetricValue(
      metrics, "loom_serve_model_prefix_disk_writes_total", "fixture-text",
      &writes));
  ASSERT_GE(writes, 2u) << metrics;

  const std::string s1_chat = Read(Send(
      R"({"model":"fixture-text","context":"child","stream":true,"stream_options":{"include_usage":true},"max_tokens":4,"messages":[)" +
      Message("user", "ab") + "]}"));
  const std::string expected_output = Content(s1_chat);
  EXPECT_EQ(expected_output, Oracle::Complete("abxabbxabaxabbxaab", 4));

  // Shut down Server 1 completely (clearing all RAM state) and start fresh
  // Server 2 pointed at the same NVMe prefix cache directory.
  ASSERT_NO_FATAL_FAILURE(RestartHttpServer());
  StartManagedWithPrefixDisk(disk_opts);
  ASSERT_EQ(Read(Send(decl, "", "/v1/models/register")).find("HTTP/1.1 202"),
            0u);
  WaitModelState("fixture-text", R"("registration":"ready")");

  // Cold inline chat on Server 2 hits the NVMe-persisted 16-token child layer
  // directly (0 re-prefill of the 16-token context!).
  const std::string cold_inline = Read(Send(
      Request(Message("system", "abxabbxa") + "," +
                  Message("user", "baxabbxa") + "," + Message("user", "ab"),
              4)));
  EXPECT_EQ(Content(cold_inline), expected_output) << cold_inline;
  EXPECT_NE(cold_inline.find(R"("cached_tokens":16})"), std::string::npos)
      << cold_inline;

  // Re-creating a child context on Server 2 after restart also reuses the
  // NVMe-persisted 8-token base layer (cached_tokens: 8) and reports
  // persisted: true even when the 16-token sequence is already on NVMe.
  const std::string s2_base =
      Read(Send(R"({"model":"fixture-text","id":"base","messages":[)" +
                    Message("system", "abxabbxa") + "]}",
                "", "/v1/contexts", "POST"));
  ASSERT_EQ(s2_base.find("HTTP/1.1 201 Created"), 0u) << s2_base;
  EXPECT_NE(s2_base.find(R"("persisted":true)"), std::string::npos) << s2_base;

  const std::string s2_child = Read(Send(
      R"({"model":"fixture-text","id":"child","parent":"base","messages":[)" +
          Message("user", "baxabbxa") + "]}",
      "", "/v1/contexts", "POST"));
  ASSERT_EQ(s2_child.find("HTTP/1.1 201 Created"), 0u) << s2_child;
  EXPECT_NE(s2_child.find(R"("cached_tokens":8)"), std::string::npos)
      << s2_child;
  EXPECT_NE(s2_child.find(R"("persisted":true)"), std::string::npos)
      << s2_child;
}

TEST_F(ManagedComposableContextTest,
       MultiModelHeaderRoutingAndEncodeModeRejection) {
  StartManaged();
  const std::string decl_a =
      Declaration("model-a", directory_, "open", R"(,"prefix_cache_capacity":2)");
  const std::string decl_b =
      Declaration("model-b", directory_, "open", R"(,"prefix_cache_capacity":2)");
  ASSERT_EQ(Read(Send(decl_a, "", "/v1/models/register")).find("HTTP/1.1 202"),
            0u);
  ASSERT_EQ(Read(Send(decl_b, "", "/v1/models/register")).find("HTTP/1.1 202"),
            0u);
  WaitModelState("model-a", R"("registration":"ready")");
  WaitModelState("model-b", R"("registration":"ready")");

  // With 2 models registered, GET /v1/contexts without X-Loom-Model -> 400.
  EXPECT_EQ(Read(Send("", "", "/v1/contexts", "GET")).find("HTTP/1.1 400"), 0u);

  // POST /v1/contexts routes by body "model".
  ASSERT_EQ(Read(Send(R"({"model":"model-a","id":"only-a","messages":[)" +
                          Message("system", "abxa") + "]}",
                      "", "/v1/contexts", "POST"))
                .find("HTTP/1.1 201 Created"),
            0u);

  // GET /v1/contexts with X-Loom-Model sees only that model's contexts.
  const std::string list_a =
      Read(Send("", "X-Loom-Model: model-a\r\n", "/v1/contexts", "GET"));
  EXPECT_EQ(list_a.find("HTTP/1.1 200 OK"), 0u) << list_a;
  EXPECT_NE(list_a.find(R"("id":"only-a")"), std::string::npos) << list_a;

  const std::string list_b =
      Read(Send("", "X-Loom-Model: model-b\r\n", "/v1/contexts", "GET"));
  EXPECT_EQ(list_b.find("HTTP/1.1 200 OK"), 0u) << list_b;
  EXPECT_EQ(list_b.find(R"("id":"only-a")"), std::string::npos) << list_b;
}

class EncodeModeComposableContextTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.mode = LOOM_SERVE_TEXT_MODE_ENCODE;
    options.tokenizer_path = iree_string_view_empty();
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 0;
    return options;
  }
};

TEST_F(EncodeModeComposableContextTest, RejectsContextsCleanly) {
  Start(4);

  const std::string post_resp =
      Read(Send(R"({"model":"fixture-text","id":"c1","messages":[)" +
                    Message("user", "abxa") + "]}",
                "", "/v1/contexts", "POST"));
  EXPECT_EQ(post_resp.find("HTTP/1.1 409"), 0u) << post_resp;

  const std::string get_resp = Read(Send("", "", "/v1/contexts", "GET"));
  EXPECT_EQ(get_resp.find("HTTP/1.1 409"), 0u) << get_resp;

  const std::string del_resp =
      Read(Send("", "", "/v1/contexts/c1", "DELETE"));
  EXPECT_EQ(del_resp.find("HTTP/1.1 409"), 0u) << del_resp;
}

TEST_F(TightPoolComposableContextTest,
       NonAlignedContextPinsWithoutUnnecessaryCowFork) {
  Start(4);

  // 1. Occupy 1 of the 3 KV blocks with an explicit checkpoint cp0 (4 tokens).
  const std::string seed_chat = Read(
      Send(Request(Message("user", "ab"), 2), "X-Loom-Session: seed\r\n"));
  ASSERT_EQ(seed_chat.find("HTTP/1.1 200 OK"), 0u) << seed_chat;
  const std::string pin_cp = Read(Send(
      "", "X-Loom-Session: seed\r\n", "/v1/checkpoints/cp0", "POST"));
  ASSERT_EQ(pin_cp.find("HTTP/1.1 201 Created"), 0u) << pin_cp;

  // 2. Only 2 KV blocks (8 tokens) remain free. Create a 6-token
  //    non-block-aligned context using both remaining blocks (0 free blocks).
  //    Because reservation must be released before pinning, pinning must NOT
  //    attempt a COW fork and must succeed cleanly.
  const std::string create_resp =
      Read(Send(R"({"model":"fixture-text","id":"tight","messages":[)" +
                    Message("system", "abxabb") + "]}",
                "", "/v1/contexts", "POST"));
  ASSERT_EQ(create_resp.find("HTTP/1.1 201 Created"), 0u) << create_resp;
  EXPECT_EQ(ParseSizeField(create_resp, "token_count"), 6u) << create_resp;

  // 3. Release cp0 so 1 block is free for a follow-up chat to COW-fork block 1.
  const std::string del_cp =
      Read(Send("", "", "/v1/checkpoints/cp0", "DELETE"));
  ASSERT_EQ(del_cp.find("HTTP/1.1 200 OK"), 0u) << del_cp;

  // 4. Follow-up chat using "tight" MUST hit all 6 pinned tokens.
  const std::string chat_resp = Read(Send(
      R"({"model":"fixture-text","context":"tight","stream":true,"stream_options":{"include_usage":true},"max_tokens":1,"messages":[)" +
      Message("user", "ab") + "]}"));
  EXPECT_EQ(Content(chat_resp), Oracle::Complete("abxabbab", 1)) << chat_resp;
  EXPECT_EQ(ParseSizeField(chat_resp, "cached_tokens"), 6u) << chat_resp;
}

TEST_F(ComposableContextServiceTest, AutoGeneratedIdAvoidsExplicitCollision) {
  Start(4);

  // Request serials start at 1 on a fresh service. Pre-register explicit
  // "ctx-2" and "ctx-3" (serials 1 and 2); request 3 (serial 3) omits "id",
  // so default "ctx-3" collides and must deterministically advance to a
  // non-colliding ID (201 Created, never 409 Conflict).
  ASSERT_EQ(Read(Send(R"({"model":"fixture-text","id":"ctx-2","messages":[)" +
                          Message("system", "abxa") + "]}",
                      "", "/v1/contexts", "POST"))
                .find("HTTP/1.1 201 Created"),
            0u);
  ASSERT_EQ(Read(Send(R"({"model":"fixture-text","id":"ctx-3","messages":[)" +
                          Message("system", "baxa") + "]}",
                      "", "/v1/contexts", "POST"))
                .find("HTTP/1.1 201 Created"),
            0u);

  const std::string auto_resp =
      Read(Send(R"({"model":"fixture-text","messages":[)" +
                    Message("system", "xxab") + "]}",
                "", "/v1/contexts", "POST"));
  ASSERT_EQ(auto_resp.find("HTTP/1.1 201 Created"), 0u) << auto_resp;
  EXPECT_NE(auto_resp.find(R"("id":"ctx-3-1")"), std::string::npos)
      << auto_resp;
  EXPECT_EQ(Read(Send("", "", "/v1/contexts/ctx-3-1", "GET"))
                .find("HTTP/1.1 200 OK"),
            0u);
  EXPECT_EQ(Read(Send("", "", "/v1/contexts/ctx-3", "GET"))
                .find("HTTP/1.1 200 OK"),
            0u);
}

TEST_F(ComposableContextServiceTest, PackedEpochCoexecutionWithConcurrentChat) {
  // chunk_size=2 forces multi-chunk prefill so the context create and chat
  // overlap in packed epochs on distinct rows.
  Start(2);

  int ctx_fd = Send(R"({"model":"fixture-text","id":"packed_ctx","messages":[)" +
                        Message("system", "abxabbxa") + "]}",
                    "", "/v1/contexts", "POST");
  int chat_fd = Send(Request(Message("user", "baxabbxa"), 3));
  const std::string ctx_resp = Read(ctx_fd);
  const std::string chat_resp = Read(chat_fd);

  ASSERT_EQ(ctx_resp.find("HTTP/1.1 201 Created"), 0u) << ctx_resp;
  EXPECT_EQ(ParseSizeField(ctx_resp, "token_count"), 8u) << ctx_resp;
  EXPECT_EQ(Content(chat_resp), Oracle::Complete("baxabbxa", 3)) << chat_resp;

  // Follow-up chat using packed_ctx must hit all 8 pinned tokens.
  const std::string follow_up = Read(Send(
      R"({"model":"fixture-text","context":"packed_ctx","stream":true,"stream_options":{"include_usage":true},"max_tokens":2,"messages":[)" +
      Message("user", "ab") + "]}"));
  EXPECT_EQ(Content(follow_up), Oracle::Complete("abxabbxaab", 2)) << follow_up;
  EXPECT_EQ(ParseSizeField(follow_up, "cached_tokens"), 8u) << follow_up;
}

TEST_F(ComposableContextServiceTest,
       ConcurrentDuplicateIdAndCapacitySaturation) {
  // chunk_size=1 makes a 20-token context span 20 epochs so a second request
  // with the same ID arrives while the first is in-flight.
  Start(1);

  const std::string dup_body =
      R"({"model":"fixture-text","id":"race_dup","messages":[)" +
      Message("system", "abxabbxaabxabbxaabxa") + "]}";
  int fd1 = Send(dup_body, "", "/v1/contexts", "POST");
  int fd2 = Send(dup_body, "", "/v1/contexts", "POST");
  const std::string r1 = Read(fd1);
  const std::string r2 = Read(fd2);
  const bool r1_ok = r1.find("HTTP/1.1 201 Created") == 0u;
  const bool r2_ok = r2.find("HTTP/1.1 201 Created") == 0u;
  const bool r1_conflict = r1.find("HTTP/1.1 409") == 0u;
  const bool r2_conflict = r2.find("HTTP/1.1 409") == 0u;
  EXPECT_TRUE((r1_ok && r2_conflict) || (r2_ok && r1_conflict))
      << "r1=" << r1 << "\nr2=" << r2;

  // Fill remaining 63 slots (total 64 = LOOM_SERVE_TEXT_MAX_CONTEXTS).
  for (int i = 1; i < 64; ++i) {
    const std::string resp = Read(Send(
        R"({"model":"fixture-text","id":"slot_)" + std::to_string(i) +
            R"(","messages":[)" + Message("user", "ab") + "]}",
        "", "/v1/contexts", "POST"));
    ASSERT_EQ(resp.find("HTTP/1.1 201 Created"), 0u)
        << "slot " << i << ": " << resp;
  }

  // 65th distinct ID -> 503 Service Unavailable.
  EXPECT_EQ(
      Read(Send(R"({"model":"fixture-text","id":"overflow","messages":[)" +
                    Message("user", "ab") + "]}",
                "", "/v1/contexts", "POST"))
          .find("HTTP/1.1 503"),
      0u);
  // 65th auto-generated ID -> 503 Service Unavailable (not 409).
  EXPECT_EQ(Read(Send(R"({"model":"fixture-text","messages":[)" +
                          Message("user", "ab") + "]}",
                      "", "/v1/contexts", "POST"))
                .find("HTTP/1.1 503"),
            0u);
  // Explicit duplicate when full STILL returns 409 Conflict.
  EXPECT_EQ(
      Read(Send(R"({"model":"fixture-text","id":"slot_1","messages":[)" +
                    Message("user", "ab") + "]}",
                "", "/v1/contexts", "POST"))
          .find("HTTP/1.1 409"),
      0u);

  // Deleting one slot frees capacity for a new context.
  ASSERT_EQ(
      Read(Send("", "", "/v1/contexts/slot_1", "DELETE")).find("HTTP/1.1 200"),
      0u);
  EXPECT_EQ(
      Read(Send(R"({"model":"fixture-text","id":"overflow","messages":[)" +
                    Message("user", "ab") + "]}",
                "", "/v1/contexts", "POST"))
          .find("HTTP/1.1 201 Created"),
      0u);
}

TEST_F(ManagedComposableContextTest,
       TinyContextBelowBlockSizePersistsAndLogsPositionAndSurvivesRestart) {
  iree::testing::TempFilePath marker("loom-composable-ctx-tiny-nvme", ".dir");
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
  disk_opts.min_tokens = 1024;
  disk_opts.min_delta_tokens = 1024;

  // Server 1: create tiny 2-token context (< block_size=4) and persist to NVMe.
  StartManagedWithPrefixDisk(disk_opts);
  const std::string decl = Declaration(
      "fixture-text", directory_, "open", R"(,"prefix_cache_capacity":4)");
  ASSERT_EQ(Read(Send(decl, "", "/v1/models/register")).find("HTTP/1.1 202"),
            0u);
  WaitModelState("fixture-text", R"("registration":"ready")");

  const std::string tiny_resp =
      Read(Send(R"({"model":"fixture-text","id":"tiny_nvme","messages":[)" +
                    Message("system", "ab") + "]}",
                "", "/v1/contexts", "POST"));
  ASSERT_EQ(tiny_resp.find("HTTP/1.1 201 Created"), 0u) << tiny_resp;
  EXPECT_NE(tiny_resp.find(R"("token_count":2)"), std::string::npos)
      << tiny_resp;
  EXPECT_NE(tiny_resp.find(R"("persisted":true)"), std::string::npos)
      << tiny_resp;

  // Verify the request_stats telemetry line itself logged exact position=2
  // (never 0 from premature row_reset_retired).
  const std::string logs =
      Read(Send("", "X-Loom-Model: fixture-text\r\n", "/logz", "GET"));
  const size_t stats_pos = logs.find(R"("event":"request_stats")");
  ASSERT_NE(stats_pos, std::string::npos) << logs;
  const size_t stats_end = logs.find('\n', stats_pos);
  const std::string stats_line = logs.substr(stats_pos, stats_end - stats_pos);
  EXPECT_NE(stats_line.find(R"("position":2)"), std::string::npos)
      << stats_line;

  // Exact-same-token context creation against already-pinned RAM/NVMe entry
  // also succeeds and reports persisted: true.
  const std::string metrics = WaitForMetricAtLeast(
      "loom_serve_model_prefix_disk_writes_total", "fixture-text", 1);
  uint64_t writes = 0;
  ASSERT_TRUE(ParseMetricValue(
      metrics, "loom_serve_model_prefix_disk_writes_total", "fixture-text",
      &writes));
  ASSERT_GE(writes, 1u) << metrics;

  const std::string dup_tokens_resp =
      Read(Send(R"({"model":"fixture-text","id":"tiny_nvme_copy","messages":[)" +
                    Message("system", "ab") + "]}",
                "", "/v1/contexts", "POST"));
  ASSERT_EQ(dup_tokens_resp.find("HTTP/1.1 201 Created"), 0u)
      << dup_tokens_resp;
  EXPECT_NE(dup_tokens_resp.find(R"("token_count":2)"), std::string::npos)
      << dup_tokens_resp;
  EXPECT_NE(dup_tokens_resp.find(R"("persisted":true)"), std::string::npos)
      << dup_tokens_resp;

  // Restart Server 2 with empty RAM and the same NVMe prefix cache directory.
  ASSERT_NO_FATAL_FAILURE(RestartHttpServer());
  StartManagedWithPrefixDisk(disk_opts);
  ASSERT_EQ(Read(Send(decl, "", "/v1/models/register")).find("HTTP/1.1 202"),
            0u);
  WaitModelState("fixture-text", R"("registration":"ready")");

  // Cold request extending the 2-token tiny context hits NVMe directly!
  const std::string cold_child = Read(Send(
      R"({"model":"fixture-text","id":"tiny_child","messages":[)" +
          Message("system", "ab") + "," + Message("user", "xabb") + "]}",
      "", "/v1/contexts", "POST"));
  ASSERT_EQ(cold_child.find("HTTP/1.1 201 Created"), 0u) << cold_child;
  EXPECT_NE(cold_child.find(R"("cached_tokens":2)"), std::string::npos)
      << cold_child;
  EXPECT_NE(cold_child.find(R"("token_count":6)"), std::string::npos)
      << cold_child;

  const std::string cold_chat = Read(Send(
      R"({"model":"fixture-text","context":"tiny_child","stream":true,"stream_options":{"include_usage":true},"max_tokens":3,"messages":[)" +
      Message("user", "ab") + "]}"));
  EXPECT_EQ(Content(cold_chat), Oracle::Complete("abxabbab", 3)) << cold_chat;
  EXPECT_NE(cold_chat.find(R"("cached_tokens":6})"), std::string::npos)
      << cold_chat;
}

}  // namespace
