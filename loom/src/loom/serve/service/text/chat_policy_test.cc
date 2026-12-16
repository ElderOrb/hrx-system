// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/test_allocator.h"
#include "loom/runtime/program/package.h"
#include "loom/serve/media/image_codec.h"
#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/chat_policy_data.h"
#include "loom/serve/service/text/input.h"
#include "loom/serve/testing/text_policy.h"

namespace {

class SourceChatPolicyTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const iree_file_toc_t* entries = loom_chat_policy_data_create();
    std::vector<loom_runtime_package_file_t> files;
    files.reserve(loom_chat_policy_data_size());
    for (size_t i = 0; i < loom_chat_policy_data_size(); ++i) {
      files.push_back({
          .path = iree_make_cstring_view(entries[i].name),
          .contents =
              iree_make_const_byte_span(entries[i].data, entries[i].size),
      });
    }
    IREE_ASSERT_OK(loom_runtime_package_create(
        IREE_SV("model.json"), files.size(), files.data(),
        iree_allocator_system(), &package_));
    const loom_runtime_sources_t sources = {
        .control = IREE_SV("control.loom"),
        .package = package_,
    };
    loom_runtime_compilation_report_t report = {};
    auto status = loom_serve_test_text_policy_allocate(
        &sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &report,
        iree_allocator_system(), &policy_owner_);
    loom_output_stream_t diagnostics;
    loom_output_stream_for_file(stderr, &diagnostics);
    IREE_EXPECT_OK(loom_runtime_compilation_write(&report, &diagnostics));
    IREE_ASSERT_OK(status);
  }

  static void TearDownTestSuite() {
    loom_serve_test_text_policy_free(policy_owner_);
    policy_owner_ = nullptr;
    loom_runtime_package_release(package_);
    package_ = nullptr;
  }

  void SetUp() override {
    iree_arena_block_pool_initialize(64 * 1024, host_allocator_, &pool_);
  }

  void TearDown() override { iree_arena_block_pool_deinitialize(&pool_); }

  static std::string Message(const std::string& role,
                             const std::string& content) {
    return "{\"role\":\"" + role + "\",\"content\":\"" + content + "\"}";
  }

  static std::string Request(const std::string& messages, size_t limit) {
    return "{\"model\":\"fixture-text\",\"stream\":true,\"stream_options\":{"
           "\"include_usage\":true},\"max_tokens\":" +
           std::to_string(limit) + ",\"messages\":[" + messages + "]}";
  }

  static std::string ImageMessage(const std::string& before,
                                  const std::string& mime_type,
                                  const std::string& base64,
                                  const std::string& detail,
                                  const std::string& after) {
    return "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"" +
           before +
           "\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:" +
           mime_type + ";base64," + base64 + "\",\"detail\":\"" + detail +
           "\"}},{\"type\":\"text\",\"text\":\"" + after + "\"}]}";
  }

  static std::string VideoMessage(const std::string& frames) {
    return "{\"role\":\"user\",\"content\":[{\"type\":\"video_url\","
           "\"video_url\":{\"url\":\"data:video/jpeg;base64," +
           frames + "\"}}]}";
  }

  static std::string VideoRequest(const std::string& messages,
                                  const std::string& options) {
    return "{\"model\":\"fixture-text\",\"messages\":[" + messages +
           "],\"media_io_kwargs\":{\"video\":" + options + "}}";
  }

  // A real 2x2 RGB JPEG (solid red); video/jpeg frames use the JPEG decoder.
  static constexpr char kJpeg[] =
      "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYI"
      "DAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkF"
      "BQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU"
      "FBQUFBT/wAARCAACAAIDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAj/xAAU"
      "EAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAABwn/xAAUEQEAAAAA"
      "AAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwCdAAYqm//Z";

  // Real encoded image inputs observed by the source policy's media plan.
  static constexpr char kPam[] =
      "UDcKV0lEVEggMgpIRUlHSFQgMgpERVBUSCAzCk1BWFZBTCAyNTUKVFVQTFRZUEUg"
      "UkdCCkVOREhEUgr/AAAA/wAAAP////8=";
  // Same geometry with distinct pixels and alpha metadata.
  static constexpr char kAlphaPam[] =
      "UDcKV0lEVEggMgpIRUlHSFQgMgpERVBUSCA0Ck1BWFZBTCAyNTUKVFVQTFRZUEUg"
      "UkdCX0FMUEhBCkVOREhEUgoKFB4AKDI8gEZQWv9kbnjI";

  // One source program/tokenizer, shared across serialized policy callers.
  inline static loom_serve_test_text_policy_t* policy_owner_ = nullptr;
  // Embedded source namespace retained through policy construction and use.
  inline static loom_runtime_package_t* package_ = nullptr;
  // Ordinary owner allocator; individual tests inject scratch allocation
  // errors.
  const iree_allocator_t host_allocator_ = iree_allocator_system();
  // Request batches borrow/reset arenas against this shared block owner.
  iree_arena_block_pool_t pool_;
};

TEST_F(SourceChatPolicyTest,
       ColdSourceDeclaresReasoningWithoutRetainedStorage) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  EXPECT_EQ(policy->reasoning.support, LOOM_SERVE_REASONING_UNSUPPORTED);
  EXPECT_EQ(policy->reasoning.efforts, 0);
  EXPECT_EQ(policy->reasoning.default_effort, 0);
}

TEST_F(SourceChatPolicyTest, OutputBudgetsUseSignedTokenCoordinates) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  for (const char* field : {"max_tokens", "max_completion_tokens"}) {
    SCOPED_TRACE(field);
    const std::string prefix =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],")" +
        std::string(field) + "\":";
    for (uint32_t capacity : {16385u, 1048576u, uint32_t{INT32_MAX}}) {
      const std::string body = prefix + std::to_string(capacity) + "}";
      loom_serve_text_chat_t chat = {};
      IREE_ASSERT_OK(loom_serve_text_chat_initialize(
          policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 32,
          host_allocator_, &chat));
      EXPECT_EQ(chat.max_tokens, capacity);
      loom_serve_text_chat_deinitialize(&chat);
    }
    for (const char* value : {"0", "-1", "2147483648", "4294967296", "1.5"}) {
      const std::string body = prefix + value + "}";
      loom_serve_text_chat_t chat = {};
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          loom_serve_text_chat_initialize(policy, policy->name,
                                          iree_make_cstring_view(body.c_str()),
                                          1, 32, host_allocator_, &chat));
    }
  }
}

TEST_F(SourceChatPolicyTest, NullableLimitsUseDefaultsAndCompletionPrecedence) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const struct {
    // Optional output-limit members following the required request fields.
    const char* fields;
    // Limit selected from the request or the deployment default.
    size_t expected;
  } cases[] = {
      {R"("max_tokens":null)", 32},
      {R"("max_completion_tokens":null)", 32},
      {R"("max_tokens":null,"max_completion_tokens":null)", 32},
      {R"("max_tokens":7,"max_completion_tokens":null)", 7},
      {R"("max_tokens":null,"max_completion_tokens":5)", 5},
      {R"("max_tokens":7,"max_completion_tokens":5)", 5},
      {R"("max_completion_tokens":5,"max_tokens":7)", 5},
  };
  for (const auto& entry : cases) {
    SCOPED_TRACE(entry.fields);
    const std::string body =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],)" +
        std::string(entry.fields) + "}";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 32,
        host_allocator_, &chat));
    EXPECT_EQ(chat.max_tokens, entry.expected);
    loom_serve_text_chat_deinitialize(&chat);
  }
}

TEST_F(SourceChatPolicyTest, NullableRequestFieldsStillRejectDuplicates) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  for (
      const char* fields : {
          R"("max_tokens":null,"max_tokens":2)",
          R"("tools":null,"tools":[])",
          R"("stream":null,"stream":true)",
          R"("stream":true,"stream_options":{"include_usage":null,"include_usage":true})",
      }) {
    SCOPED_TRACE(fields);
    const std::string body =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],)" +
        std::string(fields) + "}";
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_chat_initialize(policy, policy->name,
                                        iree_make_cstring_view(body.c_str()), 1,
                                        32, host_allocator_, &chat));
  }
}

TEST_F(SourceChatPolicyTest, StreamingBatchesReuseScratchWithoutHeapChurn) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body = Request(Message("user", "a"), 32);
  iree::vm::testing::CountingAllocator allocator;
  loom_serve_text_chat_t chats[8] = {};
  for (auto& chat : chats) {
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 32,
        allocator.allocator(), &chat));
    IREE_ASSERT_OK(iree_string_builder_reserve(&chat.output.content, 128));
  }
  const auto allocation_count = allocator.allocation_count();
  const auto free_count = allocator.free_count();
  const std::string response(32, 'b');
  for (size_t length = 1; length <= response.size(); ++length) {
    // Like the service, one batch owns an arena shared by all its rows. The
    // next batch may run on a different worker and borrow the returned blocks.
    iree_arena_allocator_t arena;
    iree_arena_initialize(&pool_, &arena);
    for (auto& chat : chats) {
      loom_serve_text_chat_output_t output;
      IREE_ASSERT_OK(loom_serve_text_chat_output_next(
          &chat, iree_make_string_view(response.data(), length),
          LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING, iree_arena_allocator(&arena),
          &output));
      EXPECT_TRUE(output.advanced);
      EXPECT_EQ(output.kind, LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT);
      EXPECT_TRUE(iree_string_view_equal(output.text, IREE_SV("b")));
    }
    iree_arena_deinitialize(&arena);
  }
  EXPECT_EQ(allocator.allocation_count(), allocation_count);
  EXPECT_EQ(allocator.free_count(), free_count);
  for (auto& chat : chats) {
    EXPECT_TRUE(iree_string_view_equal(
        iree_string_builder_view(&chat.output.content),
        iree_make_string_view(response.data(), response.size())));
    loom_serve_text_chat_deinitialize(&chat);
  }
}

TEST_F(SourceChatPolicyTest, CompletionAliasSurvivesBatchAndRequestRetirement) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body = Request(Message("user", "abx"), 4);
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 4,
      host_allocator_, &chat));
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool_, &arena);
  loom_serve_text_tool_calls_t tools;
  loom_serve_text_tool_calls_initialize(host_allocator_, &tools);
  loom_serve_text_chat_scratch_t scratch;
  loom_serve_text_chat_scratch_initialize(host_allocator_, &scratch);
  loom_serve_text_chat_completion_t completion = {};
  // The fixture returns the prompt itself for an empty response. That source
  // alias must keep owned storage, not retain a temporary argument wrapper.
  IREE_ASSERT_OK(loom_serve_text_chat_complete(
      &chat, iree_string_view_empty(), false, 1, &tools, &scratch,
      iree_arena_allocator(&arena), &completion));
  loom_serve_text_chat_deinitialize(&chat);
  iree_arena_reset(&arena);
  void* overwritten = nullptr;
  IREE_ASSERT_OK(iree_arena_allocate(&arena, 4096, &overwritten));
  std::memset(overwritten, 0x5a, 4096);
  EXPECT_TRUE(iree_string_view_equal(completion.transcript, IREE_SV("abx")));
  EXPECT_TRUE(completion.reusable);
  loom_serve_text_chat_completion_deinitialize(&completion);
  loom_serve_text_chat_scratch_deinitialize(&scratch);
  loom_serve_text_tool_calls_deinitialize(&tools);
  iree_arena_deinitialize(&arena);
}

TEST_F(SourceChatPolicyTest, OutputScratchFailureLeavesParserUnadvanced) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body = Request(Message("user", "a"), 4);
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 4,
      host_allocator_, &chat));
  iree::vm::testing::CountingAllocator allocator(1);
  iree_arena_block_pool_t pool;
  iree_arena_block_pool_initialize(64 * 1024, allocator.allocator(), &pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool, &arena);
  loom_serve_text_chat_output_t output;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_serve_text_chat_output_next(&chat, IREE_SV("b"),
                                       LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING,
                                       iree_arena_allocator(&arena), &output));
  EXPECT_EQ(chat.output.cursor, 0u);
  EXPECT_EQ(iree_string_builder_size(&chat.output.content), 0u);
  EXPECT_FALSE(output.advanced);
  iree_arena_reset(&arena);
  IREE_ASSERT_OK(loom_serve_text_chat_output_next(
      &chat, IREE_SV("b"), LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING,
      iree_arena_allocator(&arena), &output));
  EXPECT_TRUE(output.advanced);
  EXPECT_TRUE(iree_string_view_equal(output.text, IREE_SV("b")));
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&pool);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, CompletionFormattingReusesCapacityAcrossRows) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body = Request(Message("user", "a"), 4);
  iree::vm::testing::CountingAllocator allocator;
  loom_serve_text_chat_scratch_t scratch;
  loom_serve_text_chat_scratch_initialize(allocator.allocator(), &scratch);
  loom_serve_text_tool_calls_t tools;
  loom_serve_text_tool_calls_initialize(allocator.allocator(), &tools);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool_, &arena);
  iree_host_size_t warm_allocations = 0;
  for (size_t row = 0; row < 8; ++row) {
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(body.c_str()), row + 1, 4,
        host_allocator_, &chat));
    // Prior-row formatting must not leak into the next row, even when its
    // source parser returns no calls and never touches these builders itself.
    IREE_ASSERT_OK(iree_string_builder_append_cstring(&scratch.arguments,
                                                      "prior arguments"));
    IREE_ASSERT_OK(iree_string_builder_append_cstring(&scratch.rendered,
                                                      "prior tool calls"));
    IREE_ASSERT_OK(loom_serve_text_tool_calls_append(
        &tools, row + 1, IREE_SV("prior"), IREE_SV("{}")));
    loom_serve_text_chat_completion_t completion = {};
    IREE_ASSERT_OK(loom_serve_text_chat_complete(
        &chat, IREE_SV("b"), false, row + 1, &tools, &scratch,
        iree_arena_allocator(&arena), &completion));
    if (row == 0) {
      warm_allocations = allocator.allocation_count();
    }
    EXPECT_EQ(allocator.allocation_count(), warm_allocations);
    EXPECT_EQ(allocator.free_count(), 0u);
    EXPECT_EQ(tools.count, 0u);
    EXPECT_TRUE(iree_string_view_equal(
        iree_string_builder_view(&scratch.parsed), IREE_SV("[]")));
    EXPECT_EQ(iree_string_builder_size(&scratch.rendered), 0u);
    EXPECT_EQ(iree_string_builder_size(&scratch.arguments), 0u);
    loom_serve_text_chat_deinitialize(&chat);
    iree_arena_reset(&arena);
    EXPECT_TRUE(iree_string_view_equal(completion.transcript, IREE_SV("ab")));
    loom_serve_text_chat_completion_deinitialize(&completion);
  }
  loom_serve_text_chat_scratch_deinitialize(&scratch);
  loom_serve_text_tool_calls_deinitialize(&tools);
  iree_arena_deinitialize(&arena);
}

TEST_F(SourceChatPolicyTest,
       PreparedInputOwnsExactTokensAcrossHistoryEviction) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string first_body = Request(Message("user", "a"), 4);
  const std::string next_body =
      Request(Message("user", "a") + "," + Message("assistant", "b") + "," +
                  Message("user", "x"),
              4);
  loom_serve_text_chat_t first = {}, next = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(first_body.c_str()), 1, 4,
      host_allocator_, &first));
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(next_body.c_str()), 2, 4,
      host_allocator_, &next));
  loom_serve_text_tool_calls_t tools;
  loom_serve_text_tool_calls_initialize(host_allocator_, &tools);
  loom_serve_text_chat_scratch_t completion_scratch;
  loom_serve_text_chat_scratch_initialize(host_allocator_, &completion_scratch);
  loom_serve_text_chat_completion_t completion = {};
  IREE_ASSERT_OK(loom_serve_text_chat_complete(&first, IREE_SV("b"), false, 1,
                                               &tools, &completion_scratch,
                                               host_allocator_, &completion));
  const loom_serve_text_input_prefix_t prefix = {
      .completion = &completion,
      .position = 1,
      .token = 1,
      .boundary = LOOM_SERVE_TEXT_CHAT_BOUNDARY_OPEN,
  };
  loom_serve_text_input_t input = {};
  constexpr iree_host_size_t kContextCapacity = 1024 * 1024;
  iree::vm::testing::CountingAllocator allocator;
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &next, prefix, true, kContextCapacity,
      loom_serve_test_text_policy_tokenizer(policy_owner_), &input,
      allocator.allocator()));
  EXPECT_EQ(input.retained_count, 1u);
  EXPECT_EQ(std::vector<int32_t>(input.tokens, input.tokens + input.count),
            (std::vector<int32_t>{1, 3, 2}));
  EXPECT_EQ(iree_vm_buffer_length(input.token_storage), 3 * sizeof(int32_t));
  const int32_t* prepared = input.tokens;
  const auto allocation_count = allocator.allocation_count();
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &next, prefix, true, kContextCapacity,
      loom_serve_test_text_policy_tokenizer(policy_owner_), &input,
      allocator.allocator()));
  EXPECT_EQ(input.tokens, prepared);
  EXPECT_EQ(allocator.allocation_count(), allocation_count);
  // The same full prompt exceeds this smaller context with or without reuse.
  // Diagnostics count retained input too, not merely the newly encoded suffix.
  for (const auto limited_prefix : {prefix, loom_serve_text_input_prefix_t{}}) {
    loom_serve_text_input_t limited = {};
    auto failure = loom_serve_text_input_prepare(
        &next, limited_prefix, false, 6,
        loom_serve_test_text_policy_tokenizer(policy_owner_), &limited,
        host_allocator_);
    EXPECT_EQ(iree_status_code(failure), IREE_STATUS_OUT_OF_RANGE);
    const auto message = iree_status_message(failure);
    EXPECT_EQ(std::string(message.data, message.size),
              "request exceeds the available context size of 6 tokens: "
              "4 input tokens and max_tokens=4 require 7 stored tokens; "
              "compact history or lower max_tokens");
    iree_status_free(failure);
    EXPECT_EQ(limited.tokens, nullptr);
    EXPECT_EQ(limited.history, nullptr);
    loom_serve_text_input_deinitialize(&limited, host_allocator_);
  }
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_input_prepare(
          &next, {}, true, kContextCapacity,
          loom_serve_test_text_policy_tokenizer(policy_owner_), &input,
          allocator.allocator()));
  EXPECT_EQ(input.tokens, prepared);
  completion.reusable = false;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_input_prepare(
          &next, prefix, true, kContextCapacity,
          loom_serve_test_text_policy_tokenizer(policy_owner_), &input,
          allocator.allocator()));
  EXPECT_FALSE(loom_serve_text_input_is_current(&input, &next, prefix));
  completion.reusable = true;
  loom_serve_text_chat_completion_deinitialize(&completion);
  // Eviction releases native history independently. The prepared input's host
  // identity remains valid, but its suffix cannot be replayed as a fresh row.
  EXPECT_NE(input.history, nullptr);
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &next, {}, false, kContextCapacity,
      loom_serve_test_text_policy_tokenizer(policy_owner_), &input,
      allocator.allocator()));
  EXPECT_EQ(input.retained_count, 0u);
  EXPECT_EQ(input.history, nullptr);
  EXPECT_EQ(std::vector<int32_t>(input.tokens, input.tokens + input.count),
            (std::vector<int32_t>{0, 1, 3, 2}));
  EXPECT_EQ(iree_vm_buffer_length(input.token_storage), 4 * sizeof(int32_t));
  loom_serve_text_input_deinitialize(&input, allocator.allocator());
  loom_serve_text_chat_deinitialize(&next);
  loom_serve_text_chat_deinitialize(&first);
  loom_serve_text_tool_calls_deinitialize(&tools);
  loom_serve_text_chat_scratch_deinitialize(&completion_scratch);
}

TEST_F(SourceChatPolicyTest, OrderedImagesReachSourceDefinedInputSpans) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body = Request(
      ImageMessage("a", "image/x-portable-arbitrarymap", kPam, "high", "b") +
          "," +
          ImageMessage("", "image/x-portable-arbitrarymap", kPam, "low", ""),
      4);
  loom_serve_text_chat_t chat = {};
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_UNIMPLEMENTED,
        loom_serve_text_chat_initialize(policy, policy->name,
                                        iree_make_cstring_view(body.c_str()),
                                        10, 4, host_allocator_, &chat));
    EXPECT_EQ(chat.images.count, 0u);
    return;
  }
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(body.c_str()), 10, 4,
      host_allocator_, &chat));
  EXPECT_TRUE(iree_string_view_equal(iree_string_builder_view(&chat.prompt),
                                     IREE_SV("axbx")));
  loom_serve_text_input_t input = {};
  iree::vm::testing::CountingAllocator allocator;
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &chat, {}, false, 96,
      loom_serve_test_text_policy_tokenizer(policy_owner_), &input,
      allocator.allocator()));
  EXPECT_EQ(std::vector<int32_t>(input.tokens, input.tokens + input.count),
            (std::vector<int32_t>{0, 2, 1, 2}));
  ASSERT_EQ(input.media_span_count, 2u);
  EXPECT_EQ(input.media_spans[0].projection_index, 0u);
  EXPECT_EQ(input.media_spans[0].input_offset, 1u);
  EXPECT_EQ(input.media_spans[0].input_count, 1u);
  EXPECT_EQ(input.media_spans[1].projection_index, 1u);
  EXPECT_EQ(input.media_spans[1].input_offset, 3u);
  EXPECT_EQ(input.media_spans[1].input_count, 1u);
  EXPECT_EQ(iree_vm_buffer_length(input.token_storage), 4 * sizeof(int32_t));
  const auto allocation_count = allocator.allocation_count();
  loom_serve_text_input_deinitialize(&input, allocator.allocator());
  // Exercise failures after source output and parsed media have been produced,
  // including failure to allocate the final independently owned token buffer.
  for (iree_host_size_t ordinal = 1; ordinal <= allocation_count; ++ordinal) {
    SCOPED_TRACE(ordinal);
    iree::vm::testing::CountingAllocator failing(ordinal);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        loom_serve_text_input_prepare(
            &chat, {}, false, 96,
            loom_serve_test_text_policy_tokenizer(policy_owner_), &input,
            failing.allocator()));
    EXPECT_EQ(input.token_storage, nullptr);
    EXPECT_EQ(input.tokens, nullptr);
    EXPECT_EQ(input.count, 0u);
    EXPECT_EQ(input.media_spans, nullptr);
    EXPECT_EQ(input.media_span_count, 0u);
    loom_serve_text_input_deinitialize(&input, failing.allocator());
  }
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, MediaRequestExtensionsPreserveImageInput) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    GTEST_SKIP() << "image input is disabled in this build";
  }
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body =
      R"({"model":"fixture-text","messages":[{"role":"user","content":[)"
      R"({"type":"image_url","cache_control":{"type":"ephemeral"},"image_url":{)"
      R"("detail":null,"extension":true,"url":"data:image/x-portable-arbitrarymap;base64,)" +
      std::string(kPam) +
      R"("}}]}],"media_io_kwargs":{"image":{"extension":1},"video":{"fps":null,"frames_indices":null,"total_num_frames":null,"duration":null,"num_frames":null,"do_sample_frames":null,"extension":1}}})";
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 4,
      host_allocator_, &chat));
  ASSERT_EQ(chat.images.count, 1u);
  EXPECT_EQ(chat.images.values[0].detail,
            LOOM_SERVE_TEXT_CHAT_IMAGE_DETAIL_AUTO);
  EXPECT_EQ(chat.images.values[0].info.width, 2u);
  EXPECT_EQ(chat.images.values[0].info.height, 2u);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, TimestampedFramesReachSourceAsOneOrderedPart) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG)) {
    GTEST_SKIP() << "image input is disabled in this build";
  }
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string image =
      ImageMessage("", "image/x-portable-arbitrarymap", kPam, "high", "");
  const std::string video = VideoMessage(std::string(kJpeg) + "," + kJpeg);
  const std::string body = VideoRequest(
      image + "," + video,
      R"({"fps":8,"frames_indices":[1,14],"total_num_frames":16,"duration":2,"num_frames":-1,"do_sample_frames":false})");
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(body.c_str()), 10, 4,
      host_allocator_, &chat));
  ASSERT_EQ(chat.images.count, 3u);
  ASSERT_EQ(chat.projections.count, 2u);
  EXPECT_EQ(chat.projections.values[1].image_begin, 1u);
  EXPECT_EQ(chat.projections.values[1].image_count, 2u);
  EXPECT_EQ(chat.images.values[1].kind, LOOM_SERVE_TEXT_CHAT_CONTENT_VIDEO);
  EXPECT_EQ(chat.images.values[2].timestamp, 1.75);
  const auto& projection = chat.projections.values[1];
  ASSERT_EQ(projection.metadata_length, 32u);
  const char* metadata =
      iree_string_builder_buffer(&chat.projections.metadata) +
      projection.metadata_offset;
  EXPECT_EQ(iree_unaligned_load_le_u32(metadata), 2u);
  EXPECT_EQ(iree_unaligned_load_le_u32(metadata + 4), 2u);
  EXPECT_DOUBLE_EQ(iree_unaligned_load_le_f64(metadata + 8), 0.125);
  EXPECT_DOUBLE_EQ(iree_unaligned_load_le_f64(metadata + 24), 1.75);
  loom_serve_media_image_input_t decoded = {};
  IREE_ASSERT_OK(loom_serve_media_image_input_initialize(
      chat.images.values[1].source, &policy->images.limits, host_allocator_,
      &decoded));
  EXPECT_EQ(decoded.info.format, LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG);
  EXPECT_EQ(decoded.info.width, 2u);
  std::vector<uint8_t> pixels(decoded.info.pixel_length);
  const auto destination = iree_make_byte_span(pixels.data(), pixels.size());
  const loom_serve_media_image_input_t* inputs[] = {&decoded};
  iree_status_t result = iree_ok_status();
  IREE_ASSERT_OK(loom_serve_media_image_decode_batch(1, inputs, &destination,
                                                     host_allocator_, &result));
  IREE_ASSERT_OK(result);
  EXPECT_GE(pixels[0], 250u);
  EXPECT_LE(pixels[1], 5u);
  EXPECT_LE(pixels[2], 5u);
  loom_serve_media_image_input_deinitialize(&decoded);
  loom_serve_text_input_t input = {};
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &chat, {}, false, 16,
      loom_serve_test_text_policy_tokenizer(policy_owner_), &input,
      host_allocator_));
  ASSERT_EQ(input.media_span_count, 2u);
  EXPECT_EQ(input.media_spans[1].projection_index, 1u);
  EXPECT_EQ(input.media_spans[1].input_offset, 1u);
  EXPECT_EQ(input.media_spans[1].input_count, 2u);
  loom_serve_text_input_deinitialize(&input, host_allocator_);

  loom_serve_text_chat_media_identity_t identity = {};
  IREE_ASSERT_OK(loom_serve_text_chat_media_identity_initialize(
      &chat, host_allocator_, &identity));
  loom_serve_text_chat_deinitialize(&chat);
  // Timestamps can change while encoded pixels, text, and model rows stay
  // equal.
  const std::string changed =
      VideoRequest(image + "," + video, R"({"fps":8,"frames_indices":[1,1]})");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(changed.c_str()), 11, 4,
      host_allocator_, &chat));
  EXPECT_FALSE(
      loom_serve_text_chat_media_identity_equal_chat(&identity, &chat));
  loom_serve_text_chat_media_identity_deinitialize(&identity);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, JpegSequencesUseDefaultTimingAndJsonEscapes) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG)) {
    GTEST_SKIP() << "JPEG input is disabled in this build";
  }
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  std::string video = VideoMessage(std::string(kJpeg) + "," + kJpeg);
  // Escaped commas delimit frames just like literal commas. Escaped slashes
  // remain inside each borrowed base64 slice until image transport decoding.
  for (size_t i = video.find("data:"); i < video.size(); ++i) {
    if (video[i] == ',') {
      video.replace(i, 1, "\\u002C");
      i += 5;
    } else if (video[i] == '/') {
      video.insert(i, 1, '\\');
      ++i;
    }
  }
  const std::string body = Request(video, 4);
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(body.c_str()), 10, 4,
      host_allocator_, &chat));
  ASSERT_EQ(chat.images.count, 2u);
  EXPECT_DOUBLE_EQ(chat.images.values[0].timestamp, 0.0);
  EXPECT_DOUBLE_EQ(chat.images.values[1].timestamp, 1.0);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, RejectsInvalidVideoTransportAndTiming) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG)) {
    GTEST_SKIP() << "JPEG input is disabled in this build";
  }
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string video = VideoMessage(std::string(kJpeg) + "," + kJpeg);
  const std::vector<std::string> invalid_options = {
      R"({"fps":0})",
      R"({"fps":-1})",
      R"({"fps":1e400})",
      R"({"fps":1e-320})",
      R"({"frames_indices":[]})",
      R"({"frames_indices":[0]})",
      R"({"frames_indices":[0,1,2]})",
      R"({"frames_indices":[0,-1]})",
      R"({"frames_indices":[1,0]})",
      R"({"frames_indices":[0,1.5]})",
      R"({"frames_indices":[0,"1"]})",
      R"({"total_num_frames":0})",
      R"({"total_num_frames":1})",
      R"({"duration":-1})",
      R"({"duration":1e400})",
      R"({"num_frames":1})",
      R"({"do_sample_frames":true})"};
  std::vector<std::string> invalid;
  for (const auto& options : invalid_options) {
    invalid.push_back(VideoRequest(video, options));
  }
  for (const auto& frames : {std::string(), std::string(kPam),
                             std::string(kJpeg) + ",", "," + std::string(kJpeg),
                             std::string(kJpeg) + "," + kJpeg + "," + kJpeg +
                                 "," + kJpeg + "," + kJpeg}) {
    invalid.push_back(Request(VideoMessage(frames), 4));
  }
  invalid.push_back(Request(
      R"({"role":"user","content":[{"type":"video_url","video_url":{"url":"https://example.com/clip.mp4"}}]})",
      4));
  for (const auto& body : invalid) {
    SCOPED_TRACE(body);
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_chat_initialize(policy, policy->name,
                                        iree_make_cstring_view(body.c_str()),
                                        10, 4, host_allocator_, &chat));
    EXPECT_EQ(chat.images.count, 0u);
    EXPECT_EQ(chat.projections.count, 0u);
    loom_serve_text_chat_deinitialize(&chat);
  }
}

TEST_F(SourceChatPolicyTest, ExplicitAllFramesDoesNotTruncateAtDefaultLimit) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG)) {
    GTEST_SKIP() << "JPEG input is disabled in this build";
  }
  auto policy = *loom_serve_test_text_policy_chat(policy_owner_);
  policy.images.maximum_count = 64;
  std::string frames = kJpeg;
  for (size_t i = 1; i < 32; ++i) {
    frames += "," + std::string(kJpeg);
  }
  std::string body = Request(VideoMessage(frames), 4);
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      &policy, policy.name, iree_make_cstring_view(body.c_str()), 10, 4,
      host_allocator_, &chat));
  EXPECT_EQ(chat.images.count, 32u);
  loom_serve_text_chat_deinitialize(&chat);

  frames += "," + std::string(kJpeg);
  body = Request(VideoMessage(frames), 4);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_chat_initialize(&policy, policy.name,
                                      iree_make_cstring_view(body.c_str()), 10,
                                      4, host_allocator_, &chat));
  EXPECT_EQ(chat.images.count, 0u);
  body = VideoRequest(VideoMessage(frames), R"({"num_frames":-1})");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      &policy, policy.name, iree_make_cstring_view(body.c_str()), 10, 4,
      host_allocator_, &chat));
  EXPECT_EQ(chat.images.count, 33u);
  EXPECT_DOUBLE_EQ(chat.images.values[32].timestamp, 32.0);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, RetainedHistoryRequiresExactOrderedMedia) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string first_body = Request(
      ImageMessage("x", "image/x-portable-arbitrarymap", kPam, "low", ""), 4);
  const auto continuation =
      [&](const std::string& before, const std::string& mime_type,
          const std::string& base64, const std::string& detail,
          const std::string& after) {
        return Request(ImageMessage(before, mime_type, base64, detail, after) +
                           "," + Message("assistant", "b") + "," +
                           Message("user", "x"),
                       4);
      };
  loom_serve_text_chat_t first = {};
  loom_serve_text_chat_t matching = {};
  loom_serve_text_chat_t different_image = {};
  loom_serve_text_chat_t different_detail = {};
  loom_serve_text_chat_t different_placement = {};
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_UNIMPLEMENTED,
        loom_serve_text_chat_initialize(
            policy, policy->name, iree_make_cstring_view(first_body.c_str()),
            10, 4, host_allocator_, &first));
    return;
  }
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(first_body.c_str()), 10, 4,
      host_allocator_, &first));
  const std::string matching_body =
      continuation("x", "image/x-portable-arbitrarymap", kPam, "low", "");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(matching_body.c_str()), 11,
      4, host_allocator_, &matching));
  const std::string different_image_body =
      continuation("x", "image/x-portable-arbitrarymap", kAlphaPam, "low", "");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name,
      iree_make_cstring_view(different_image_body.c_str()), 12, 4,
      host_allocator_, &different_image));
  const std::string different_detail_body =
      continuation("x", "image/x-portable-arbitrarymap", kPam, "high", "");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name,
      iree_make_cstring_view(different_detail_body.c_str()), 13, 4,
      host_allocator_, &different_detail));
  const std::string different_placement_body =
      continuation("", "image/x-portable-arbitrarymap", kPam, "low", "x");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name,
      iree_make_cstring_view(different_placement_body.c_str()), 14, 4,
      host_allocator_, &different_placement));

  loom_serve_text_tool_calls_t tools;
  loom_serve_text_tool_calls_initialize(host_allocator_, &tools);
  loom_serve_text_chat_scratch_t completion_scratch;
  loom_serve_text_chat_scratch_initialize(host_allocator_, &completion_scratch);
  loom_serve_text_chat_completion_t completion = {};
  IREE_ASSERT_OK(loom_serve_text_chat_complete(&first, IREE_SV("b"), false, 10,
                                               &tools, &completion_scratch,
                                               host_allocator_, &completion));
  loom_serve_text_chat_completion_t retained = {};
  loom_serve_text_chat_completion_retain(&completion, &retained);
  loom_serve_text_chat_completion_deinitialize(&completion);
  const loom_serve_text_input_prefix_t prefix = {
      .completion = &retained,
      .position = 1,
      .token = 1,
      .boundary = LOOM_SERVE_TEXT_CHAT_BOUNDARY_OPEN,
  };
  loom_serve_text_input_t input = {};
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &matching, prefix, true, 96,
      loom_serve_test_text_policy_tokenizer(policy_owner_), &input,
      host_allocator_));
  EXPECT_EQ(input.retained_count, 1u);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_input_prepare(
          &different_image, prefix, true, 96,
          loom_serve_test_text_policy_tokenizer(policy_owner_), &input,
          host_allocator_));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_input_prepare(
          &different_detail, prefix, true, 96,
          loom_serve_test_text_policy_tokenizer(policy_owner_), &input,
          host_allocator_));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_input_prepare(
          &different_placement, prefix, true, 96,
          loom_serve_test_text_policy_tokenizer(policy_owner_), &input,
          host_allocator_));

  loom_serve_text_input_deinitialize(&input, host_allocator_);
  loom_serve_text_chat_completion_deinitialize(&retained);
  loom_serve_text_tool_calls_deinitialize(&tools);
  loom_serve_text_chat_scratch_deinitialize(&completion_scratch);
  loom_serve_text_chat_deinitialize(&different_placement);
  loom_serve_text_chat_deinitialize(&different_detail);
  loom_serve_text_chat_deinitialize(&different_image);
  loom_serve_text_chat_deinitialize(&matching);
  loom_serve_text_chat_deinitialize(&first);
}

TEST_F(SourceChatPolicyTest, CacheControlParsingMessagesToolsAndContentParts) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const auto* tokenizer = loom_serve_test_text_policy_tokenizer(policy_owner_);

  // 1. No cache_control -> zero breakpoints.
  {
    const std::string body = Request(Message("user", "abxabb"), 4);
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 4,
        host_allocator_, &chat));
    EXPECT_EQ(chat.cache_breakpoints.count, 0u);
    loom_serve_text_chat_deinitialize(&chat);
  }

  // 2. Empty {}, null, unknown type, and non-object cache_control are accepted
  // gracefully without recording breakpoints; extra fields like ttl work.
  {
    const std::string body =
        R"({"model":"fixture-text","messages":[)"
        R"({"role":"user","content":"ab","cache_control":{}},)"
        R"({"role":"user","content":"xa","cache_control":null},)"
        R"({"role":"user","content":"bb","cache_control":{"type":"other"}},)"
        R"({"role":"user","content":"ax","cache_control":false},)"
        R"({"role":"user","content":"ba","cache_control":{"type":"ephemeral","ttl":"5m"}},)"
        R"({"role":"user","content":"xx"}]})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(body.c_str()), 2, 4,
        host_allocator_, &chat));
    ASSERT_EQ(chat.cache_breakpoints.count, 1u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[0], 10u);
    loom_serve_text_chat_deinitialize(&chat);
  }

  // 3. Tools cache_control: without system message (marks after chat_begin) and
  // with message 0 system (marks after combined tools+system block,
  // deduplicated with message 0 cache_control).
  {
    const std::string no_sys =
        R"({"model":"fixture-text","tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}}],)"
        R"("messages":[{"role":"user","content":"abxa"}]})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(no_sys.c_str()), 3, 4,
        host_allocator_, &chat));
    EXPECT_TRUE(iree_string_view_equal(iree_string_builder_view(&chat.prompt),
                                       IREE_SV("#abxa")));
    ASSERT_EQ(chat.cache_breakpoints.count, 1u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[0], 1u);
    loom_serve_text_chat_deinitialize(&chat);

    const std::string with_sys =
        R"({"model":"fixture-text","tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}}],)"
        R"("messages":[{"role":"system","content":"abx","cache_control":{"type":"ephemeral"}},{"role":"user","content":"abb"}]})";
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(with_sys.c_str()), 4, 4,
        host_allocator_, &chat));
    EXPECT_TRUE(iree_string_view_equal(iree_string_builder_view(&chat.prompt),
                                       IREE_SV("#abxabb")));
    ASSERT_EQ(chat.cache_breakpoints.count, 1u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[0], 4u);
    loom_serve_text_chat_deinitialize(&chat);
  }

  // 4. Content parts: non-last text part, last text part (deduplicated with
  // message cache_control), and role-prefix collision safety on portable_chat.
  {
    const std::string body =
        R"({"model":"fixture-text","messages":[)"
        R"({"role":"user","content":[)"
        R"({"type":"text","text":"abxa","cache_control":{"type":"ephemeral"}},)"
        R"({"type":"text","text":"bbxa","cache_control":{"type":"ephemeral"}})"
        R"(],"cache_control":{"type":"ephemeral"}},)"
        R"({"role":"user","content":"xabb"}]})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(body.c_str()), 5, 4,
        host_allocator_, &chat));
    ASSERT_EQ(chat.cache_breakpoints.count, 2u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[0], 4u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[1], 8u);
    loom_serve_text_input_t input = {};
    IREE_ASSERT_OK(loom_serve_text_input_prepare(
        &chat, {}, false, 96, tokenizer, &input, host_allocator_));
    ASSERT_EQ(input.breakpoint_count, 2u);
    EXPECT_EQ(input.breakpoints[0], 4u);
    EXPECT_EQ(input.breakpoints[1], 8u);
    loom_serve_text_input_deinitialize(&input, host_allocator_);

    // Null tokenizer skips breakpoint mapping cleanly.
    IREE_ASSERT_OK(loom_serve_text_input_prepare(
        &chat, {}, false, 96, nullptr, &input, host_allocator_));
    EXPECT_EQ(input.breakpoint_count, 0u);
    loom_serve_text_input_deinitialize(&input, host_allocator_);
    loom_serve_text_chat_deinitialize(&chat);
  }

  // 5. Role-prefix collision test with portable_chat.loom ("assistant: as\n").
  {
    const loom_runtime_sources_t portable_sources = {
        .control = IREE_SV("portable_chat.loom"),
        .package = package_,
    };
    loom_runtime_compilation_report_t report = {};
    loom_serve_test_text_policy_t* portable_owner = nullptr;
    IREE_ASSERT_OK(loom_serve_test_text_policy_allocate(
        &portable_sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &report,
        host_allocator_, &portable_owner));
    const auto* portable_policy =
        loom_serve_test_text_policy_chat(portable_owner);
    const std::string body =
        R"({"model":"portable-chat","messages":[)"
        R"({"role":"assistant","content":[)"
        R"({"type":"text","text":"a","cache_control":{"type":"ephemeral"}},)"
        R"({"type":"text","text":"s"})"
        R"(]}]})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        portable_policy, portable_policy->name,
        iree_make_cstring_view(body.c_str()), 6, 4, host_allocator_, &chat));
    // Prompt is "assistant: as\nassistant: ". Part 0 ("a") ends at byte 12,
    // NOT byte 1 inside "assistant".
    EXPECT_TRUE(iree_string_view_equal(iree_string_builder_view(&chat.prompt),
                                       IREE_SV("assistant: as\nassistant: ")));
    ASSERT_EQ(chat.cache_breakpoints.count, 1u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[0], 12u);
    loom_serve_text_chat_deinitialize(&chat);
    loom_serve_test_text_policy_free(portable_owner);
  }

  // 6. Cap at LOOM_SERVE_TEXT_MAX_CACHE_BREAKPOINTS (8), silently ignoring
  // additional breakpoints.
  {
    std::string messages;
    for (int i = 0; i < LOOM_SERVE_TEXT_MAX_CACHE_BREAKPOINTS + 3; ++i) {
      if (i > 0) messages += ",";
      messages += R"({"role":"user","content":"ab","cache_control":{"type":"ephemeral"}})";
    }
    const std::string body = Request(messages, 4);
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(body.c_str()), 7, 4,
        host_allocator_, &chat));
    ASSERT_EQ(chat.cache_breakpoints.count,
              static_cast<iree_host_size_t>(
                  LOOM_SERVE_TEXT_MAX_CACHE_BREAKPOINTS));
    for (iree_host_size_t i = 0; i < chat.cache_breakpoints.count; ++i) {
      EXPECT_EQ(chat.cache_breakpoints.byte_offsets[i], (i + 1) * 2);
    }
    loom_serve_text_chat_deinitialize(&chat);
  }
}

TEST_F(SourceChatPolicyTest, CacheControlMapsBpeMergeAndMediaSpanCleanly) {
  // 1. BPE merge crossing a byte breakpoint backs off to the strictly contained
  // token boundary so the cached prefix is 100% token-identical to full
  // prefill.
  {
    const loom_runtime_sources_t merging_sources = {
        .control = IREE_SV("control.loom"),
        .package = package_,
    };
    loom_runtime_compilation_report_t report = {};
    loom_serve_test_text_policy_t* merging_owner = nullptr;
    IREE_ASSERT_OK(loom_serve_test_text_policy_allocate(
        &merging_sources, IREE_SV("tokenizer_merging.json"), IREE_SV("{}"),
        &report, host_allocator_, &merging_owner));
    const auto* merging_policy =
        loom_serve_test_text_policy_chat(merging_owner);
    const auto* merging_tokenizer =
        loom_serve_test_text_policy_tokenizer(merging_owner);

    // tokenizer_merging.json merges "a" + "b" -> token 2 ("ab").
    // Prompt "aaaba" tokenizes as [0("a"), 0("a"), 2("ab"), 0("a")] (4 tokens).
    // Breakpoint at byte 3 splits token 2 ("ab") -> backs off to token index 2
    // ("aa"). Breakpoint at byte 4 aligns with token index 3 ("aaab").
    const std::string body =
        R"({"model":"fixture-text","messages":[)"
        R"({"role":"user","content":"aaa","cache_control":{"type":"ephemeral"}},)"
        R"({"role":"user","content":"b","cache_control":{"type":"ephemeral"}},)"
        R"({"role":"user","content":"a"}]})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        merging_policy, merging_policy->name,
        iree_make_cstring_view(body.c_str()), 1, 4, host_allocator_, &chat));
    ASSERT_EQ(chat.cache_breakpoints.count, 2u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[0], 3u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[1], 4u);

    loom_serve_text_input_t input = {};
    IREE_ASSERT_OK(loom_serve_text_input_prepare(
        &chat, {}, false, 96, merging_tokenizer, &input, host_allocator_));
    EXPECT_EQ(std::vector<int32_t>(input.tokens, input.tokens + input.count),
              (std::vector<int32_t>{0, 0, 2, 0}));
    ASSERT_EQ(input.breakpoint_count, 2u);
    EXPECT_EQ(input.breakpoints[0], 2u);
    EXPECT_EQ(input.breakpoints[1], 3u);
    loom_serve_text_input_deinitialize(&input, host_allocator_);
    loom_serve_text_chat_deinitialize(&chat);
    loom_serve_test_text_policy_free(merging_owner);
  }

  // 2. Image content part with cache_control maps to the exact token frontier
  // immediately after the media span, never inside it.
  if (loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
    const auto* tokenizer =
        loom_serve_test_text_policy_tokenizer(policy_owner_);
    const std::string body =
        R"({"model":"fixture-text","messages":[{"role":"user","content":[)"
        R"({"type":"text","text":"abx"},)"
        R"({"type":"image_url","cache_control":{"type":"ephemeral"},"image_url":{"url":"data:image/x-portable-arbitrarymap;base64,)" +
        std::string(kPam) +
        R"(","detail":"high"}},)"
        R"({"type":"text","text":"abbx"}]}]})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(body.c_str()), 2, 4,
        host_allocator_, &chat));
    EXPECT_TRUE(iree_string_view_equal(iree_string_builder_view(&chat.prompt),
                                       IREE_SV("abxxabbx")));
    ASSERT_EQ(chat.cache_breakpoints.count, 1u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[0], 4u);
    loom_serve_text_input_t input = {};
    IREE_ASSERT_OK(loom_serve_text_input_prepare(
        &chat, {}, false, 96, tokenizer, &input, host_allocator_));
    ASSERT_EQ(input.media_span_count, 1u);
    EXPECT_EQ(input.media_spans[0].input_offset, 3u);
    EXPECT_EQ(input.media_spans[0].input_count, 1u);
    ASSERT_EQ(input.breakpoint_count, 1u);
    EXPECT_EQ(input.breakpoints[0], 4u);
    loom_serve_text_input_deinitialize(&input, host_allocator_);
    loom_serve_text_chat_deinitialize(&chat);
  }
}

TEST_F(SourceChatPolicyTest,
       CacheControlTrimmedContentDuplicatesDeveloperRoleAndToolCalls) {
  static constexpr char kTrimChatLoom[] = R"(
func.decl import("input") @encode(%text: buffer, %flags: i32, %capacity: i64) -> (buffer, i64)

func.def @join(%a: buffer, %b: buffer) -> (buffer) {
  %c0 = index.constant 0 : offset
  %a_length = buffer.length %a
  %b_length = buffer.length %b
  %size = index.add %a_length, %b_length : offset
  %output = buffer.alloca<private> align(1) %size : buffer
  buffer.copy %a[%c0], %output[%c0], %a_length
  buffer.copy %b[%c0], %output[%a_length], %b_length
  func.return %output : buffer
}

func.def @is_space(%c: i32) -> (i1) {
  %sp = scalar.constant 32 : i32
  %tab = scalar.constant 9 : i32
  %nl = scalar.constant 10 : i32
  %cr = scalar.constant 13 : i32
  %is_sp = scalar.cmpi eq, %c, %sp : i32
  %is_tab = scalar.cmpi eq, %c, %tab : i32
  %is_nl = scalar.cmpi eq, %c, %nl : i32
  %is_cr = scalar.cmpi eq, %c, %cr : i32
  %a = scalar.ori %is_sp, %is_tab : i1
  %b = scalar.ori %is_nl, %is_cr : i1
  %r = scalar.ori %a, %b : i1
  func.return %r : i1
}

func.def @trim(%s: buffer) -> (buffer) {
  %c0_off = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %len_off = buffer.length %s
  %len = index.cast %len_off : offset to index
  %false = scalar.constant false : i1
  %begin, %end, %found = scf.for %i = [%c0 to %len step %c1](%b = %len : index, %e = %c0 : index, %f = %false : i1) -> (index, index, i1) {
    %off = index.cast %i : index to offset
    %ch = buffer.load.i8.u %s[%off]
    %ws = func.call @is_space(%ch) : (i32) -> (i1)
    %non_ws = scalar.cmpi eq, %ws, %false : i1
    %not_found = scalar.cmpi eq, %f, %false : i1
    %is_first = scalar.andi %non_ws, %not_found : i1
    %nb = scf.select %is_first, %i, %b : index
    %next_i = index.add %i, %c1 : index
    %ne = scf.select %non_ws, %next_i, %e : index
    %nf = scalar.ori %f, %non_ws : i1
    scf.yield %nb, %ne, %nf : index, index, i1
  }
  %out = scf.if %found -> (buffer) {
    %b_off = index.cast %begin : index to offset
    %e_off = index.cast %end : index to offset
    %out_len = index.sub %e_off, %b_off : offset
    %res = buffer.alloca<private> align(1) %out_len : buffer
    buffer.copy %s[%b_off], %res[%c0_off], %out_len
    scf.yield %res : buffer
  } else {
    %empty = buffer.constant utf8("") : buffer
    scf.yield %empty : buffer
  }
  func.return %out : buffer
}

func.def public @model_name() -> (buffer) {
  %name = buffer.constant utf8("trim-chat") : buffer
  func.return %name : buffer
}

func.def public @chat_reasoning() -> (i32, i32, i32) {
  %c0 = scalar.constant 0 : i32
  func.return %c0, %c0, %c0 : i32, i32, i32
}

func.def public @chat_image_limits() -> (i64, i64, i64, i64, i64) {
  %c0 = scalar.constant 0 : i64
  func.return %c0, %c0, %c0, %c0, %c0 : i64, i64, i64, i64, i64
}

func.def public @request_defaults(%options: buffer) -> (buffer) {
  %empty = buffer.constant utf8("") : buffer
  func.return %empty : buffer
}

func.def public @request_options(%defaults: buffer, %request: buffer, %nonce: i64) -> (buffer) {
  func.return %request : buffer
}

func.def public @chat_begin(%request: buffer, %tools: buffer) -> (buffer, i64) {
  %c2 = index.constant 2 : offset
  %c0_i64 = scalar.constant 0 : i64
  %tlen = buffer.length %tools
  %has_tools = index.cmp ugt, %tlen, %c2 : offset
  %tag = buffer.constant utf8("<tools/>") : buffer
  %empty = buffer.constant utf8("") : buffer
  %prefix = scf.select %has_tools, %tag, %empty : buffer
  func.return %prefix, %c0_i64 : buffer, i64
}

func.def public @chat_message(%raw: buffer, %role: buffer, %content: buffer, %parts: buffer, %frames: buffer, %reasoning: buffer, %calls: buffer, %state: i64, %ordinal: i64, %fields: i64, %part_count: i64) -> (buffer, i64, buffer, i64) {
  %open = buffer.constant utf8("<|im_start|>") : buffer
  %nl = buffer.constant utf8("\n") : buffer
  %close = buffer.constant utf8("<|im_end|>\n") : buffer
  %trimmed = func.call @trim(%content) : (buffer) -> (buffer)
  %h0 = func.call @join(%open, %role) : (buffer, buffer) -> (buffer)
  %h1 = func.call @join(%h0, %nl) : (buffer, buffer) -> (buffer)
  %b0 = func.call @join(%h1, %trimmed) : (buffer, buffer) -> (buffer)
  %b1 = func.call @join(%b0, %calls) : (buffer, buffer) -> (buffer)
  %res = func.call @join(%b1, %close) : (buffer, buffer) -> (buffer)
  %c1 = scalar.constant 1 : i64
  %next = scalar.addi %state, %c1 : i64
  %empty = buffer.constant utf8("") : buffer
  %c0 = scalar.constant 0 : i64
  func.return %res, %next, %empty, %c0 : buffer, i64, buffer, i64
}

func.def public @chat_end(%state: i64) -> (buffer, i64) {
  %prefix = buffer.constant utf8("<|im_start|>assistant\n") : buffer
  func.return %prefix, %state : buffer, i64
}

func.def public @render_tool(%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {
  %label = buffer.constant utf8(": ") : buffer
  %nl = buffer.constant utf8("\n") : buffer
  %p0 = func.call @join(%name, %label) : (buffer, buffer) -> (buffer)
  %p1 = func.call @join(%p0, %arguments) : (buffer, buffer) -> (buffer)
  %res = func.call @join(%p1, %nl) : (buffer, buffer) -> (buffer)
  %length = buffer.length %res
  %count = index.cast %length : offset to i64
  func.return %res, %count : buffer, i64
}

func.def public @prepare_input(%text: buffer, %markers: buffer, %marker_count: i64, %format: i32, %boundary: i32, %capacity: i64) -> (buffer, i64, buffer) {
  %add_special_tokens = scalar.constant 4 : i32
  %c1 = scalar.constant 1 : i64
  %measure = scalar.constant -1 : i64
  %measuring = scalar.cmpi eq, %capacity, %measure : i64
  %bounded_probe = scalar.addi %capacity, %c1 : i64
  %probe = scf.select %measuring, %measure, %bounded_probe : i64
  %tokens, %count = func.call @encode(%text, %add_special_tokens, %probe) : (buffer, i32, i64) -> (buffer, i64)
  %fits = scalar.cmpi ule, %count, %capacity : i64
  %empty = buffer.constant utf8("") : buffer
  %output = scf.select %fits, %tokens, %empty : buffer
  func.return %output, %count, %empty : buffer, i64, buffer
}

func.def public @output_next(%response: buffer, %previous: i64, %state: i64, %phase: i32) -> (i64, i64, i64, i64) {
  %length = buffer.length %response
  %end = index.cast %length : offset to i64
  %content = scalar.constant 1 : i64
  func.return %content, %previous, %end, %state : i64, i64, i64, i64
}

func.def public @parse_tools(%schemas: buffer, %response: buffer, %truncated: i64) -> (buffer) {
  %empty = buffer.constant utf8("[]") : buffer
  func.return %empty : buffer
}

func.def public @complete_text(%prompt: buffer, %response: buffer, %content: buffer, %reasoning: buffer, %tools: buffer, %initial_state: i64, %final_state: i64) -> (buffer, i32) {
  %c0 = scalar.constant 0 : i32
  func.return %prompt, %c0 : buffer, i32
}
)";

  const iree_file_toc_t* entries = loom_chat_policy_data_create();
  std::vector<loom_runtime_package_file_t> files;
  files.reserve(loom_chat_policy_data_size() + 1);
  for (size_t i = 0; i < loom_chat_policy_data_size(); ++i) {
    files.push_back({
        .path = iree_make_cstring_view(entries[i].name),
        .contents =
            iree_make_const_byte_span(entries[i].data, entries[i].size),
    });
  }
  files.push_back({
      .path = IREE_SV("trim_chat.loom"),
      .contents =
          iree_make_const_byte_span(kTrimChatLoom, strlen(kTrimChatLoom)),
  });
  loom_runtime_package_t* local_package = nullptr;
  IREE_ASSERT_OK(loom_runtime_package_create(IREE_SV("model.json"),
                                             files.size(), files.data(),
                                             host_allocator_, &local_package));
  const loom_runtime_sources_t sources = {
      .control = IREE_SV("trim_chat.loom"),
      .package = local_package,
  };
  loom_runtime_compilation_report_t report = {};
  loom_serve_test_text_policy_t* trim_owner = nullptr;
  auto alloc_status = loom_serve_test_text_policy_allocate(
      &sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &report,
      host_allocator_, &trim_owner);
  loom_output_stream_t diagnostics;
  loom_output_stream_for_file(stderr, &diagnostics);
  IREE_EXPECT_OK(loom_runtime_compilation_write(&report, &diagnostics));
  IREE_ASSERT_OK(alloc_status);
  const auto* trim_policy = loom_serve_test_text_policy_chat(trim_owner);

  // 1. Trimmed leading/trailing whitespace + duplicate unmarked text part
  // before a marked duplicate text part: must advance monotonically past the
  // first unmarked "ab" and place the breakpoint after the second "ab".
  {
    const std::string body =
        R"({"model":"trim-chat","messages":[{"role":"user","content":[)"
        R"({"type":"text","text":"  ab"},)"
        R"({"type":"text","text":"ab","cache_control":{"type":"ephemeral"}},)"
        R"({"type":"text","text":"xa  "}]}]})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        trim_policy, trim_policy->name, iree_make_cstring_view(body.c_str()), 1,
        4, host_allocator_, &chat));
    const std::string expected_prefix = "<|im_start|>user\nabab";
    const std::string expected_prompt =
        "<|im_start|>user\nababxa<|im_end|>\n<|im_start|>assistant\n";
    EXPECT_TRUE(iree_string_view_equal(
        iree_string_builder_view(&chat.prompt),
        iree_make_cstring_view(expected_prompt.c_str())));
    ASSERT_EQ(chat.cache_breakpoints.count, 1u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[0], expected_prefix.size());
    loom_serve_text_chat_deinitialize(&chat);
  }

  // 2. Leading all-whitespace "\n" part gets trimmed away by the template:
  // must NOT match the "\n" inside "<|im_start|>user\n".
  {
    const std::string body =
        R"({"model":"trim-chat","messages":[{"role":"user","content":[)"
        R"({"type":"text","text":"\n"},)"
        R"({"type":"text","text":"ab","cache_control":{"type":"ephemeral"}},)"
        R"({"type":"text","text":"xa"}]}]})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        trim_policy, trim_policy->name, iree_make_cstring_view(body.c_str()), 2,
        4, host_allocator_, &chat));
    const std::string expected_prefix = "<|im_start|>user\nab";
    ASSERT_EQ(chat.cache_breakpoints.count, 1u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[0], expected_prefix.size());
    loom_serve_text_chat_deinitialize(&chat);
  }

  // 3. "developer" role at message 0 pairs with tools[] cache_control just
  // like "system" so the breakpoint lands after the combined tools+developer
  // block rather than splitting between them.
  {
    const std::string body =
        R"({"model":"trim-chat","tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}}],)"
        R"("messages":[{"role":"developer","content":"abx"},{"role":"user","content":"abb"}]})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        trim_policy, trim_policy->name, iree_make_cstring_view(body.c_str()), 3,
        4, host_allocator_, &chat));
    const std::string expected_block =
        "<tools/><|im_start|>developer\nabx<|im_end|>\n";
    ASSERT_EQ(chat.cache_breakpoints.count, 1u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[0], expected_block.size());
    loom_serve_text_chat_deinitialize(&chat);
  }

  // 4. Assistant message carrying BOTH content[] (last part marked) AND
  // tool_calls must place the content breakpoint at the end of content text,
  // BEFORE the rendered tool_calls rather than snapping to prompt_after.
  {
    const std::string body =
        R"({"model":"trim-chat","messages":[)"
        R"({"role":"assistant","content":[)"
        R"({"type":"text","text":"ab"},)"
        R"({"type":"text","text":"xa","cache_control":{"type":"ephemeral"}})"
        R"(],"tool_calls":[{"id":"c1","type":"function","function":{"name":"fn","arguments":"{}"}}]},)"
        R"({"role":"user","content":"bb"}]})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        trim_policy, trim_policy->name, iree_make_cstring_view(body.c_str()), 4,
        4, host_allocator_, &chat));
    const std::string expected_prefix = "<|im_start|>assistant\nabxa";
    const std::string expected_msg =
        "<|im_start|>assistant\nabxafn: {}\n<|im_end|>\n";
    EXPECT_TRUE(iree_string_view_starts_with(
        iree_string_builder_view(&chat.prompt),
        iree_make_cstring_view(expected_msg.c_str())));
    ASSERT_EQ(chat.cache_breakpoints.count, 1u);
    EXPECT_EQ(chat.cache_breakpoints.byte_offsets[0], expected_prefix.size());
    loom_serve_text_chat_deinitialize(&chat);
  }

  // 5. Retained row continuation (retained == true) skips pre-continuation
  // breakpoints cleanly while mapping newly appended suffix breakpoints to
  // exact full-prompt absolute token indices.
  {
    const auto* base_policy = loom_serve_test_text_policy_chat(policy_owner_);
    const auto* base_tokenizer =
        loom_serve_test_text_policy_tokenizer(policy_owner_);
    const std::string first_body =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"abxa"}]})";
    const std::string next_body =
        R"({"model":"fixture-text","messages":[)"
        R"({"role":"user","content":"abxa","cache_control":{"type":"ephemeral"}},)"
        R"({"role":"assistant","content":"b"},)"
        R"({"role":"user","content":"xa","cache_control":{"type":"ephemeral"}},)"
        R"({"role":"user","content":"b"}]})";
    loom_serve_text_chat_t first = {};
    loom_serve_text_chat_t next = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        base_policy, base_policy->name,
        iree_make_cstring_view(first_body.c_str()), 5, 4, host_allocator_,
        &first));
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        base_policy, base_policy->name,
        iree_make_cstring_view(next_body.c_str()), 6, 4, host_allocator_,
        &next));
    ASSERT_EQ(next.cache_breakpoints.count, 2u);
    loom_serve_text_tool_calls_t tools;
    loom_serve_text_tool_calls_initialize(host_allocator_, &tools);
    loom_serve_text_chat_scratch_t completion_scratch;
    loom_serve_text_chat_scratch_initialize(host_allocator_,
                                            &completion_scratch);
    loom_serve_text_chat_completion_t completion = {};
    IREE_ASSERT_OK(loom_serve_text_chat_complete(
        &first, IREE_SV("b"), false, 1, &tools, &completion_scratch,
        host_allocator_, &completion));
    const loom_serve_text_input_prefix_t prefix = {
        .completion = &completion,
        .position = 4,
        .token = 1,
        .boundary = LOOM_SERVE_TEXT_CHAT_BOUNDARY_OPEN,
    };
    loom_serve_text_input_t input = {};
    IREE_ASSERT_OK(loom_serve_text_input_prepare(
        &next, prefix, /*require_prefix=*/true, 96, base_tokenizer, &input,
        host_allocator_));
    EXPECT_EQ(input.retained_count, 4u);
    ASSERT_EQ(input.breakpoint_count, 1u);
    EXPECT_EQ(input.breakpoints[0], 8u);
    loom_serve_text_input_deinitialize(&input, host_allocator_);
    loom_serve_text_chat_completion_deinitialize(&completion);
    loom_serve_text_chat_scratch_deinitialize(&completion_scratch);
    loom_serve_text_tool_calls_deinitialize(&tools);
    loom_serve_text_chat_deinitialize(&next);
    loom_serve_text_chat_deinitialize(&first);
  }

  loom_serve_test_text_policy_free(trim_owner);
  loom_runtime_package_release(local_package);
}

TEST_F(SourceChatPolicyTest,
       CacheControlByteLevelPartialUtf8BacksOffWithoutOvershoot) {
  static constexpr char kRawChatLoom[] = R"(
func.decl import("input") @encode(%text: buffer, %flags: i32, %capacity: i64) -> (buffer, i64)

func.def public @model_name() -> (buffer) {
  %name = buffer.constant utf8("byte-level-chat") : buffer
  func.return %name : buffer
}

func.def public @chat_reasoning() -> (i32, i32, i32) {
  %c0 = scalar.constant 0 : i32
  func.return %c0, %c0, %c0 : i32, i32, i32
}

func.def public @chat_image_limits() -> (i64, i64, i64, i64, i64) {
  %c0 = scalar.constant 0 : i64
  func.return %c0, %c0, %c0, %c0, %c0 : i64, i64, i64, i64, i64
}

func.def public @request_defaults(%options: buffer) -> (buffer) {
  %empty = buffer.constant utf8("") : buffer
  func.return %empty : buffer
}

func.def public @request_options(%defaults: buffer, %request: buffer, %nonce: i64) -> (buffer) {
  func.return %request : buffer
}

func.def public @chat_begin(%request: buffer, %tools: buffer) -> (buffer, i64) {
  %empty = buffer.constant utf8("") : buffer
  %c0 = scalar.constant 0 : i64
  func.return %empty, %c0 : buffer, i64
}

func.def public @chat_message(%raw: buffer, %role: buffer, %content: buffer, %parts: buffer, %frames: buffer, %reasoning: buffer, %calls: buffer, %state: i64, %ordinal: i64, %fields: i64, %part_count: i64) -> (buffer, i64, buffer, i64) {
  %c1 = scalar.constant 1 : i64
  %next = scalar.addi %state, %c1 : i64
  %empty = buffer.constant utf8("") : buffer
  %c0 = scalar.constant 0 : i64
  func.return %content, %next, %empty, %c0 : buffer, i64, buffer, i64
}

func.def public @chat_end(%state: i64) -> (buffer, i64) {
  %empty = buffer.constant utf8("") : buffer
  func.return %empty, %state : buffer, i64
}

func.def public @render_tool(%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {
  %empty = buffer.constant utf8("") : buffer
  %c0 = scalar.constant 0 : i64
  func.return %empty, %c0 : buffer, i64
}

func.def public @prepare_input(%text: buffer, %markers: buffer, %marker_count: i64, %format: i32, %boundary: i32, %capacity: i64) -> (buffer, i64, buffer) {
  %add_special_tokens = scalar.constant 4 : i32
  %c1 = scalar.constant 1 : i64
  %measure = scalar.constant -1 : i64
  %measuring = scalar.cmpi eq, %capacity, %measure : i64
  %bounded_probe = scalar.addi %capacity, %c1 : i64
  %probe = scf.select %measuring, %measure, %bounded_probe : i64
  %tokens, %count = func.call @encode(%text, %add_special_tokens, %probe) : (buffer, i32, i64) -> (buffer, i64)
  %fits = scalar.cmpi ule, %count, %capacity : i64
  %empty = buffer.constant utf8("") : buffer
  %output = scf.select %fits, %tokens, %empty : buffer
  func.return %output, %count, %empty : buffer, i64, buffer
}

func.def public @output_next(%response: buffer, %previous: i64, %state: i64, %phase: i32) -> (i64, i64, i64, i64) {
  %length = buffer.length %response
  %end = index.cast %length : offset to i64
  %content = scalar.constant 1 : i64
  func.return %content, %previous, %end, %state : i64, i64, i64, i64
}

func.def public @parse_tools(%schemas: buffer, %response: buffer, %truncated: i64) -> (buffer) {
  %empty = buffer.constant utf8("[]") : buffer
  func.return %empty : buffer
}

func.def public @complete_text(%prompt: buffer, %response: buffer, %content: buffer, %reasoning: buffer, %tools: buffer, %initial_state: i64, %final_state: i64) -> (buffer, i32) {
  %c0 = scalar.constant 0 : i32
  func.return %prompt, %c0 : buffer, i32
}
)";

  // ByteLevel BPE tokenizer where token 5 ("\u0120\u00C3") encodes [0x20, 0xC3]
  // — space followed by the UTF-8 lead byte of Italian 'à' (0xC3 0xA0) — while
  // token 4 ("\u0142") encodes the trailing byte 0xA0.
  static constexpr char kByteLevelTokenizerJson[] = R"({
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
  "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
  "model": {
    "type": "BPE",
    "byte_fallback": false,
    "vocab": {
      "a": 0,
      "b": 1,
      "\u0120": 2,
      "\u00C3": 3,
      "\u0142": 4,
      "\u0120\u00C3": 5,
      "x": 6
    },
    "merges": [["\u0120", "\u00C3"]]
  }
})";

  const loom_runtime_package_file_t files[] = {
      {.path = IREE_SV("raw_chat.loom"),
       .contents =
           iree_make_const_byte_span(kRawChatLoom, strlen(kRawChatLoom))},
      {.path = IREE_SV("tokenizer_byte_level.json"),
       .contents = iree_make_const_byte_span(kByteLevelTokenizerJson,
                                             strlen(kByteLevelTokenizerJson))},
  };
  loom_runtime_package_t* local_package = nullptr;
  IREE_ASSERT_OK(loom_runtime_package_create(
      IREE_SV("model.json"), sizeof(files) / sizeof(files[0]), files,
      host_allocator_, &local_package));
  const loom_runtime_sources_t sources = {
      .control = IREE_SV("raw_chat.loom"),
      .package = local_package,
  };
  loom_runtime_compilation_report_t report = {};
  loom_serve_test_text_policy_t* bl_owner = nullptr;
  auto alloc_status = loom_serve_test_text_policy_allocate(
      &sources, IREE_SV("tokenizer_byte_level.json"), IREE_SV("{}"), &report,
      host_allocator_, &bl_owner);
  loom_output_stream_t diagnostics;
  loom_output_stream_for_file(stderr, &diagnostics);
  IREE_EXPECT_OK(loom_runtime_compilation_write(&report, &diagnostics));
  IREE_ASSERT_OK(alloc_status);
  const auto* bl_policy = loom_serve_test_text_policy_chat(bl_owner);
  const auto* bl_tokenizer = loom_serve_test_text_policy_tokenizer(bl_owner);

  // Prompt bytes: "ab " (3 bytes) + "\xc3\xa0" ('à', 2 bytes) + "x" (1 byte).
  // BPE tokens: [0("a"), 1("b"), 5("ĠÃ"=[0x20,0xC3]), 4("ł"=[0xA0]), 6("x")].
  // After decoding token 2 ("ĠÃ"), emitted decoded_bytes == 3 == bp[0], BUT
  // byte 0xC3 is buffered pending in the ByteLevel decoder! The mapper MUST
  // back off bp[0] to token index 2 (strictly before "ĠÃ"), NOT overshoot to 3.
  // bp[1] at byte 5 aligns cleanly after token 3 ("ł") completes 'à' -> index 4.
  const std::string body =
      std::string(R"({"model":"byte-level-chat","messages":[)") +
      R"({"role":"user","content":"ab ","cache_control":{"type":"ephemeral"}},)" +
      "{\"role\":\"user\",\"content\":\"\xc3\xa0\",\"cache_control\":{\"type\":\"ephemeral\"}}," +
      R"({"role":"user","content":"x"}]})";
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      bl_policy, bl_policy->name, iree_make_cstring_view(body.c_str()), 1, 4,
      host_allocator_, &chat));
  ASSERT_EQ(chat.cache_breakpoints.count, 2u);
  EXPECT_EQ(chat.cache_breakpoints.byte_offsets[0], 3u);
  EXPECT_EQ(chat.cache_breakpoints.byte_offsets[1], 5u);

  loom_serve_text_input_t input = {};
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &chat, {}, false, 96, bl_tokenizer, &input, host_allocator_));
  EXPECT_EQ(std::vector<int32_t>(input.tokens, input.tokens + input.count),
            (std::vector<int32_t>{0, 1, 5, 4, 6}));
  ASSERT_EQ(input.breakpoint_count, 2u);
  EXPECT_EQ(input.breakpoints[0], 2u);
  EXPECT_EQ(input.breakpoints[1], 4u);

  loom_serve_text_input_deinitialize(&input, host_allocator_);
  loom_serve_text_chat_deinitialize(&chat);
  loom_serve_test_text_policy_free(bl_owner);
  loom_runtime_package_release(local_package);
}

TEST_F(SourceChatPolicyTest, ChatInitializePrefixOmitsChatEnd) {
  const loom_runtime_sources_t portable_sources = {
      .control = IREE_SV("portable_chat.loom"),
      .package = package_,
  };
  loom_runtime_compilation_report_t report = {};
  loom_serve_test_text_policy_t* portable_owner = nullptr;
  IREE_ASSERT_OK(loom_serve_test_text_policy_allocate(
      &portable_sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &report,
      host_allocator_, &portable_owner));
  const auto* portable_policy =
      loom_serve_test_text_policy_chat(portable_owner);

  const std::string prefix_body =
      R"({"model":"portable-chat","messages":[{"role":"user","content":"ab"}]})";
  const std::string full_body =
      R"({"model":"portable-chat","messages":[{"role":"user","content":"ab"},{"role":"user","content":"xa"}]})";

  loom_serve_text_chat_t prefix_chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize_prefix(
      portable_policy, portable_policy->name,
      iree_make_cstring_view(prefix_body.c_str()), 1, host_allocator_,
      &prefix_chat));
  loom_serve_text_chat_t full_chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      portable_policy, portable_policy->name,
      iree_make_cstring_view(full_body.c_str()), 2, 4, host_allocator_,
      &full_chat));

  // Prefix rendering must omit portable_chat.loom's chat_end ("assistant: "),
  // so it is a strict byte-for-byte prefix of any chat appending more messages.
  const iree_string_view_t prefix_prompt =
      iree_string_builder_view(&prefix_chat.prompt);
  const iree_string_view_t full_prompt =
      iree_string_builder_view(&full_chat.prompt);
  EXPECT_TRUE(iree_string_view_equal(prefix_prompt, IREE_SV("user: ab\n")));
  EXPECT_TRUE(iree_string_view_equal(
      full_prompt, IREE_SV("user: ab\nuser: xa\nassistant: ")));
  EXPECT_TRUE(iree_string_view_starts_with(full_prompt, prefix_prompt));
  EXPECT_EQ(prefix_chat.max_tokens, 1u);
  EXPECT_NE(prefix_chat.options, nullptr);

  loom_serve_text_chat_deinitialize(&full_chat);
  loom_serve_text_chat_deinitialize(&prefix_chat);
  loom_serve_test_text_policy_free(portable_owner);
}

}  // namespace
