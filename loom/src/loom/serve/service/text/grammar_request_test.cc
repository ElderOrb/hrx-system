// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/grammar_request.h"

#include <climits>
#include <cstdint>
#include <cstring>
#include <string>

#include "iree/base/internal/json.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/service/reasoning.h"
#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/control.h"
#include "loom/serve/service/text/grammar.h"
#include "loom/serve/service/text/model.h"

namespace {

//===----------------------------------------------------------------------===//
// Logit-Mask Layout Validation Tests (6-i64 ABI)
//===----------------------------------------------------------------------===//

TEST(LogitMaskLayoutValidateTest, AcceptsValidCrownLikeLayout) {
  // CROWN / Qwen3.8 geometry: 64 slots, vocab 248077, stride 31232 (256-B
  // aligned), header 1024 B starting at 32 + 112 * 1024, data immediately after.
  const int64_t header_offset = 32 + 112 * 1024;
  const int64_t data_offset = header_offset + 64 * 16;
  const int64_t row_stride = 31232;
  const int64_t vocab_size = 248077;
  const int64_t format_flags =
      LOOM_SERVE_TEXT_LOGIT_MASK_FORMAT_QWEN_XML |
      LOOM_SERVE_TEXT_LOGIT_MASK_FORMAT_THINK;
  const int64_t slot_capacity = 64;
  const int64_t raw[6] = {header_offset, data_offset,  row_stride,
                          vocab_size,    format_flags, slot_capacity};
  const uint64_t metadata_bytes =
      static_cast<uint64_t>(data_offset) +
      static_cast<uint64_t>(slot_capacity) * static_cast<uint64_t>(row_stride);

  loom_serve_text_logit_mask_layout_t layout = {};
  IREE_ASSERT_OK(loom_serve_text_logit_mask_layout_validate(
      raw, metadata_bytes, &layout));
  EXPECT_EQ(layout.header_offset, static_cast<uint64_t>(header_offset));
  EXPECT_EQ(layout.data_offset, static_cast<uint64_t>(data_offset));
  EXPECT_EQ(layout.row_stride_bytes, static_cast<uint64_t>(row_stride));
  EXPECT_EQ(layout.vocab_size, static_cast<uint64_t>(vocab_size));
  EXPECT_EQ(layout.format_flags, static_cast<uint64_t>(format_flags));
  EXPECT_EQ(layout.slot_capacity, static_cast<uint64_t>(slot_capacity));
}

TEST(LogitMaskLayoutValidateTest, RejectsInvalidBoundsAlignmentOverlapOverflow) {
  loom_serve_text_logit_mask_layout_t layout = {};
  // Base valid layout: header [64, 128), data [128, 256), stride 32, vocab 160,
  // slots 4, total metadata 256.
  const int64_t valid[6] = {64, 128, 32, 160, 3, 4};
  IREE_ASSERT_OK(
      loom_serve_text_logit_mask_layout_validate(valid, 256, &layout));

  // Negative header_offset.
  {
    int64_t bad[6] = {-4, 128, 32, 160, 3, 4};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_logit_mask_layout_validate(bad, 256, &layout));
  }
  // Zero slot_capacity / zero vocab_size / negative format_flags.
  {
    int64_t bad[6] = {64, 128, 32, 160, 3, 0};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_logit_mask_layout_validate(bad, 256, &layout));
  }
  {
    int64_t bad[6] = {64, 128, 32, 0, 3, 4};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_logit_mask_layout_validate(bad, 256, &layout));
  }
  {
    int64_t bad[6] = {64, 128, 32, 160, -1, 4};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_logit_mask_layout_validate(bad, 256, &layout));
  }
  // Misaligned header_offset / data_offset / row_stride.
  {
    int64_t bad[6] = {66, 128, 32, 160, 3, 4};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_logit_mask_layout_validate(bad, 512, &layout));
  }
  {
    int64_t bad[6] = {64, 130, 32, 160, 3, 4};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_logit_mask_layout_validate(bad, 512, &layout));
  }
  {
    int64_t bad[6] = {64, 128, 30, 160, 3, 4};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_logit_mask_layout_validate(bad, 512, &layout));
  }
  // Stride too small for vocab_size (160 bits = 20 bytes; stride 16 < 20).
  {
    int64_t bad[6] = {64, 128, 16, 160, 3, 4};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_logit_mask_layout_validate(bad, 512, &layout));
  }
  // Overlapping header [64, 128) and data [112, 240).
  {
    int64_t bad[6] = {64, 112, 32, 160, 3, 4};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_logit_mask_layout_validate(bad, 512, &layout));
  }
  // Exceeds metadata_bytes (data ends at 256 > 252).
  {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_OUT_OF_RANGE,
        loom_serve_text_logit_mask_layout_validate(valid, 252, &layout));
  }
  // uint64 overflow in slot_capacity * row_stride and data_offset + data_bytes.
  {
    int64_t bad_mul[6] = {0, 64, INT64_MAX - 3, 160, 3, 4};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_OUT_OF_RANGE,
        loom_serve_text_logit_mask_layout_validate(bad_mul, UINT64_MAX,
                                                   &layout));
    int64_t bad_add[6] = {0, INT64_MAX - 3, INT64_MAX - 3, 160, 3, 2};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_OUT_OF_RANGE,
        loom_serve_text_logit_mask_layout_validate(bad_add, UINT64_MAX,
                                                   &layout));
  }
}

//===----------------------------------------------------------------------===//
// Grammar Request Compilation & Policy Tests
//===----------------------------------------------------------------------===//

struct ChatFixture {
  loom_serve_text_chat_policy_t policy = {};
  loom_serve_text_chat_t chat = {};
  std::string tools_storage;
  std::string tc_storage;
  std::string ptc_storage;
  std::string rf_storage;

  ChatFixture() {
    policy.reasoning.support = LOOM_SERVE_REASONING_SUPPORTED;
    chat.policy = &policy;
    chat.tool_schemas = IREE_SV("[]");
  }

  void SetTools(std::string json) {
    tools_storage = std::move(json);
    chat.tool_schemas =
        iree_make_string_view(tools_storage.data(), tools_storage.size());
  }

  void SetToolChoice(iree_json_value_type_t type, std::string raw) {
    tc_storage = std::move(raw);
    chat.structured.tool_choice =
        iree_make_string_view(tc_storage.data(), tc_storage.size());
    chat.structured.tool_choice_type = static_cast<uint8_t>(type);
    chat.structured.has_tool_choice = true;
  }

  void SetParallelToolCalls(iree_json_value_type_t type, std::string raw) {
    ptc_storage = std::move(raw);
    chat.structured.parallel_tool_calls =
        iree_make_string_view(ptc_storage.data(), ptc_storage.size());
    chat.structured.parallel_tool_calls_type = static_cast<uint8_t>(type);
    chat.structured.has_parallel_tool_calls = true;
  }

  void SetResponseFormat(iree_json_value_type_t type, std::string raw) {
    rf_storage = std::move(raw);
    chat.structured.response_format =
        iree_make_string_view(rf_storage.data(), rf_storage.size());
    chat.structured.response_format_type = static_cast<uint8_t>(type);
    chat.structured.has_response_format = true;
  }
};

constexpr uint64_t kQwenFormatFlags =
    LOOM_SERVE_TEXT_LOGIT_MASK_FORMAT_QWEN_XML |
    LOOM_SERVE_TEXT_LOGIT_MASK_FORMAT_THINK;

TEST(GrammarRequestTest, UnconstrainedFastPathReturnsNullGrammar) {
  // 1. Plain chat (no tools, no response_format).
  {
    ChatFixture f;
    loom_serve_text_grammar_program_t* prog = nullptr;
    loom_serve_text_grammar_state_t* state = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_request_compile(
        &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
    EXPECT_EQ(prog, nullptr);
    EXPECT_EQ(state, nullptr);
  }
  // 2. Non-strict tools with tool_choice: "auto" and response_format: "text".
  {
    ChatFixture f;
    f.SetTools(
        R"([{"type":"function","function":{"name":"lookup","strict":false,"parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}])");
    f.SetToolChoice(IREE_JSON_VALUE_TYPE_STRING, "auto");
    f.SetResponseFormat(IREE_JSON_VALUE_TYPE_OBJECT, R"({"type":"text"})");
    loom_serve_text_grammar_program_t* prog = nullptr;
    loom_serve_text_grammar_state_t* state = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_request_compile(
        &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
    EXPECT_EQ(prog, nullptr);
    EXPECT_EQ(state, nullptr);
  }
  // 3. Strict tools with tool_choice: "none" (including JSON escape "n\u006fne").
  {
    ChatFixture f;
    f.SetTools(
        R"([{"type":"function","function":{"name":"lookup","strict":true,"parameters":{"type":"object"}}}])");
    f.SetToolChoice(IREE_JSON_VALUE_TYPE_STRING, R"(n\u006fne)");
    loom_serve_text_grammar_program_t* prog = nullptr;
    loom_serve_text_grammar_state_t* state = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_request_compile(
        &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
    EXPECT_EQ(prog, nullptr);
    EXPECT_EQ(state, nullptr);
  }
}

TEST(GrammarRequestTest, CompilesJsonSchemaAndThinkingModes) {
  // Thinking OFF (initial_state == 0): matches JSON directly.
  {
    ChatFixture f;
    f.chat.output.initial_state = 0;
    f.SetResponseFormat(
        IREE_JSON_VALUE_TYPE_OBJECT,
        R"({"type":"json_schema","json_schema":{"name":"reply","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}})");
    loom_serve_text_grammar_program_t* prog = nullptr;
    loom_serve_text_grammar_state_t* state = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_request_compile(
        &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
    ASSERT_NE(prog, nullptr);
    ASSERT_NE(state, nullptr);
    bool matches = false;
    IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
        prog, IREE_SV(R"({"ok":true})"), iree_allocator_system(), &matches));
    EXPECT_TRUE(matches);
    IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
        prog, IREE_SV(R"(thought</think>{"ok":true})"), iree_allocator_system(),
        &matches));
    EXPECT_FALSE(matches);
    loom_serve_text_grammar_state_destroy(state);
    loom_serve_text_grammar_program_destroy(prog);
  }
  // Thinking ON (initial_state == 1): requires </think> before JSON.
  {
    ChatFixture f;
    f.chat.output.initial_state = 1;
    f.SetResponseFormat(IREE_JSON_VALUE_TYPE_OBJECT,
                        R"({"type":"json_object"})");
    loom_serve_text_grammar_program_t* prog = nullptr;
    loom_serve_text_grammar_state_t* state = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_request_compile(
        &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
    ASSERT_NE(prog, nullptr);
    ASSERT_NE(state, nullptr);
    bool matches = false;
    IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
        prog, IREE_SV("thinking...</think>\n{\"a\":1}"),
        iree_allocator_system(), &matches));
    EXPECT_TRUE(matches);
    IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
        prog, IREE_SV("{\"a\":1}"), iree_allocator_system(), &matches));
    EXPECT_FALSE(matches);
    loom_serve_text_grammar_state_destroy(state);
    loom_serve_text_grammar_program_destroy(prog);
  }
}

TEST(GrammarRequestTest, ActivatesStrictToolsForAutoRequiredAndNamed) {
  const std::string tools =
      R"([{"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"},"units":{"enum":["c","f"]}},"required":["city"],"additionalProperties":false}}}])";

  // Auto + strict: true activates grammar (allows either text or strict tool).
  {
    ChatFixture f;
    f.SetTools(tools);
    loom_serve_text_grammar_program_t* prog = nullptr;
    loom_serve_text_grammar_state_t* state = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_request_compile(
        &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
    ASSERT_NE(prog, nullptr);
    ASSERT_NE(state, nullptr);
    bool matches = false;
    IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
        prog,
        IREE_SV("<tool_call>\n<function=get_weather>\n<parameter=city>\nRoma\n"
                "</parameter>\n</function>\n</tool_call>"),
        iree_allocator_system(), &matches));
    EXPECT_TRUE(matches);
    loom_serve_text_grammar_state_destroy(state);
    loom_serve_text_grammar_program_destroy(prog);
  }

  // Named + parallel_tool_calls: false enforces single matching tool call.
  {
    ChatFixture f;
    f.SetTools(tools);
    f.SetToolChoice(IREE_JSON_VALUE_TYPE_OBJECT,
                    R"({"type":"function","function":{"name":"get_weather"}})");
    f.SetParallelToolCalls(IREE_JSON_VALUE_TYPE_FALSE, "false");
    loom_serve_text_grammar_program_t* prog = nullptr;
    loom_serve_text_grammar_state_t* state = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_request_compile(
        &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
    ASSERT_NE(prog, nullptr);
    ASSERT_NE(state, nullptr);
    bool matches = false;
    IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
        prog, IREE_SV("plain text not allowed"), iree_allocator_system(),
        &matches));
    EXPECT_FALSE(matches);
    const std::string one_call =
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nMilano\n"
        "</parameter>\n</function>\n</tool_call>";
    IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
        prog, iree_make_string_view(one_call.data(), one_call.size()),
        iree_allocator_system(), &matches));
    EXPECT_TRUE(matches);
    const std::string two_calls = one_call + "\n" + one_call;
    IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
        prog, iree_make_string_view(two_calls.data(), two_calls.size()),
        iree_allocator_system(), &matches));
    EXPECT_FALSE(matches);
    loom_serve_text_grammar_state_destroy(state);
    loom_serve_text_grammar_program_destroy(prog);
  }
}

TEST(GrammarRequestTest, RejectsInvalidCombinationsWithInvalidArgument) {
  const std::string tools =
      R"([{"type":"function","function":{"name":"lookup","strict":true,"parameters":{"type":"object"}}}])";
  loom_serve_text_grammar_program_t* prog = nullptr;
  loom_serve_text_grammar_state_t* state = nullptr;

  // 1. response_format JSON + tool_choice: "required".
  {
    ChatFixture f;
    f.SetTools(tools);
    f.SetResponseFormat(IREE_JSON_VALUE_TYPE_OBJECT,
                        R"({"type":"json_object"})");
    f.SetToolChoice(IREE_JSON_VALUE_TYPE_STRING, "required");
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_grammar_request_compile(
            &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
  }
  // 2. response_format json_schema + named tool_choice.
  {
    ChatFixture f;
    f.SetTools(tools);
    f.SetResponseFormat(
        IREE_JSON_VALUE_TYPE_OBJECT,
        R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"}}})");
    f.SetToolChoice(IREE_JSON_VALUE_TYPE_OBJECT,
                    R"({"type":"function","function":{"name":"lookup"}})");
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_grammar_request_compile(
            &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
  }
  // 3. tool_choice: "required" with zero tools.
  {
    ChatFixture f;
    f.SetToolChoice(IREE_JSON_VALUE_TYPE_STRING, "required");
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_grammar_request_compile(
            &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
  }
  // 4. Unknown named tool_choice.
  {
    ChatFixture f;
    f.SetTools(tools);
    f.SetToolChoice(IREE_JSON_VALUE_TYPE_OBJECT,
                    R"({"type":"function","function":{"name":"missing"}})");
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_grammar_request_compile(
            &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
  }
  // 5. Malformed tool_choice / parallel_tool_calls / strict / json_schema.
  {
    ChatFixture f;
    f.SetToolChoice(IREE_JSON_VALUE_TYPE_STRING, "bogus");
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_grammar_request_compile(
            &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
  }
  {
    ChatFixture f;
    f.SetParallelToolCalls(IREE_JSON_VALUE_TYPE_STRING, "yes");
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_grammar_request_compile(
            &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
  }
  {
    ChatFixture f;
    f.SetTools(
        R"([{"type":"function","function":{"name":"bad","strict":"yes"}}])");
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_grammar_request_compile(
            &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
  }
  {
    ChatFixture f;
    f.SetResponseFormat(
        IREE_JSON_VALUE_TYPE_OBJECT,
        R"({"type":"json_schema","json_schema":{"name":"bad","schema":{"type":"bogus_type"}}})");
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_grammar_request_compile(
            &f.chat, kQwenFormatFlags, iree_allocator_system(), &prog, &state));
  }
}

}  // namespace
