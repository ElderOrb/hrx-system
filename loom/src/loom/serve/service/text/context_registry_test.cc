// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/context_registry.h"

#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/json.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class ContextRegistryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    allocator_ = iree_allocator_system();
    IREE_ASSERT_OK(loom_serve_text_context_registry_initialize(
        LOOM_SERVE_TEXT_MAX_CONTEXTS, allocator_, &registry_));
  }

  void TearDown() override {
    loom_serve_text_context_registry_deinitialize(&registry_);
  }

  iree_status_t Insert(const char* id, const char* parent,
                       const char* messages_json,
                       const char* tools_json = nullptr,
                       iree_host_size_t token_count = 16,
                       int64_t created = 1700000000, bool persisted = false,
                       bool has_enable_thinking = false,
                       bool enable_thinking = false) {
    loom_serve_text_context_insert_t params = {
        .id = iree_make_cstring_view(id),
        .parent = parent ? iree_make_cstring_view(parent)
                         : iree_string_view_empty(),
        .created_unix_seconds = created,
        .token_count = token_count,
        .persisted = persisted,
        .messages_json = iree_make_cstring_view(messages_json),
        .tools_json = tools_json ? iree_make_cstring_view(tools_json)
                                 : iree_string_view_empty(),
        .has_enable_thinking = has_enable_thinking,
        .enable_thinking = enable_thinking,
    };
    return loom_serve_text_context_registry_insert(&registry_, &params);
  }

  iree_allocator_t allocator_;
  loom_serve_text_context_registry_t registry_{};
};

TEST_F(ContextRegistryTest, ConstantsAndIdValidation) {
  EXPECT_EQ(LOOM_SERVE_TEXT_MAX_CONTEXTS, 64);
  EXPECT_EQ(LOOM_SERVE_TEXT_MAX_COMPOSE_CONTEXTS, 8);

  EXPECT_TRUE(loom_serve_text_context_id_valid(IREE_SV("base")));
  EXPECT_TRUE(loom_serve_text_context_id_valid(IREE_SV("sys-tools_v1.0")));
  EXPECT_TRUE(loom_serve_text_context_id_valid(
      iree_make_cstring_view(std::string(64, 'a').c_str())));

  EXPECT_FALSE(loom_serve_text_context_id_valid(iree_string_view_empty()));
  EXPECT_FALSE(loom_serve_text_context_id_valid(
      iree_make_cstring_view(std::string(65, 'a').c_str())));
  EXPECT_FALSE(loom_serve_text_context_id_valid(IREE_SV("has space")));
  EXPECT_FALSE(loom_serve_text_context_id_valid(IREE_SV("a/b")));
  EXPECT_FALSE(loom_serve_text_context_id_valid(IREE_SV("a:b")));
  EXPECT_FALSE(loom_serve_text_context_id_valid(IREE_SV("a\"b")));
  EXPECT_FALSE(loom_serve_text_context_id_valid(IREE_SV("caf\xc3\xa9")));
}

TEST_F(ContextRegistryTest, CrudLifecycleAndErrorCodes) {
  EXPECT_EQ(registry_.count, 0u);
  EXPECT_EQ(loom_serve_text_context_registry_find(&registry_, IREE_SV("base")),
            nullptr);

  IREE_ASSERT_OK(Insert("base", nullptr,
                        R"([{"role":"system","content":"You are helpful."}])",
                        R"([{"type":"function","function":{"name":"ping"}}])",
                        42, 1700000100, true, true, true));
  EXPECT_EQ(registry_.count, 1u);

  const loom_serve_text_context_entry_t* found =
      loom_serve_text_context_registry_find(&registry_, IREE_SV("base"));
  ASSERT_NE(found, nullptr);
  EXPECT_STREQ(found->id, "base");
  EXPECT_STREQ(found->parent, "");
  EXPECT_EQ(found->created_unix_seconds, 1700000100);
  EXPECT_EQ(found->token_count, 42u);
  EXPECT_TRUE(found->persisted);
  EXPECT_TRUE(found->has_enable_thinking);
  EXPECT_TRUE(found->enable_thinking);
  EXPECT_EQ(std::string(found->messages_json, found->messages_json_size),
            R"([{"role":"system","content":"You are helpful."}])");
  EXPECT_EQ(std::string(found->tools_json, found->tools_json_size),
            R"([{"type":"function","function":{"name":"ping"}}])");

  // Duplicate ID returns ALREADY_EXISTS (409).
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ALREADY_EXISTS,
      Insert("base", nullptr, R"([{"role":"user","content":"dup"}])"));
  EXPECT_EQ(registry_.count, 1u);

  // Removing missing ID returns NOT_FOUND (404).
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      loom_serve_text_context_registry_remove(&registry_, IREE_SV("missing")));

  // Insert second and remove first.
  IREE_ASSERT_OK(Insert("second", nullptr,
                        R"([{"role":"user","content":"hello"}])", nullptr, 8));
  EXPECT_EQ(registry_.count, 2u);
  IREE_ASSERT_OK(
      loom_serve_text_context_registry_remove(&registry_, IREE_SV("base")));
  EXPECT_EQ(registry_.count, 1u);
  EXPECT_EQ(loom_serve_text_context_registry_find(&registry_, IREE_SV("base")),
            nullptr);
  ASSERT_NE(
      loom_serve_text_context_registry_find(&registry_, IREE_SV("second")),
      nullptr);

  // Reset clears everything cleanly.
  loom_serve_text_context_registry_reset(&registry_);
  EXPECT_EQ(registry_.count, 0u);
  EXPECT_EQ(
      loom_serve_text_context_registry_find(&registry_, IREE_SV("second")),
      nullptr);
}

TEST_F(ContextRegistryTest, CapacityLimitReturnsResourceExhausted) {
  loom_serve_text_context_registry_t small{};
  IREE_ASSERT_OK(
      loom_serve_text_context_registry_initialize(2, allocator_, &small));
  loom_serve_text_context_insert_t p1 = {
      .id = IREE_SV("c1"),
      .messages_json = IREE_SV(R"([{"role":"user","content":"one"}])"),
  };
  loom_serve_text_context_insert_t p2 = {
      .id = IREE_SV("c2"),
      .messages_json = IREE_SV(R"([{"role":"user","content":"two"}])"),
  };
  loom_serve_text_context_insert_t p3 = {
      .id = IREE_SV("c3"),
      .messages_json = IREE_SV(R"([{"role":"user","content":"three"}])"),
  };
  IREE_ASSERT_OK(loom_serve_text_context_registry_insert(&small, &p1));
  IREE_ASSERT_OK(loom_serve_text_context_registry_insert(&small, &p2));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        loom_serve_text_context_registry_insert(&small, &p3));

  // Deleting one slot allows inserting another.
  IREE_ASSERT_OK(loom_serve_text_context_registry_remove(&small, IREE_SV("c1")));
  IREE_ASSERT_OK(loom_serve_text_context_registry_insert(&small, &p3));
  EXPECT_EQ(small.count, 2u);
  loom_serve_text_context_registry_deinitialize(&small);
}

TEST_F(ContextRegistryTest, ParentChainingAndDeletingParentPreservesChild) {
  IREE_ASSERT_OK(Insert("base", nullptr,
                        R"([{"role":"system","content":"System prompt"}])",
                        R"([{"type":"function","function":{"name":"search"}}])",
                        10, 1700000001, true, true, true));

  // Compose child from parent "base".
  iree_string_builder_t composed_msgs;
  iree_string_builder_t composed_tools;
  iree_string_builder_initialize(allocator_, &composed_msgs);
  iree_string_builder_initialize(allocator_, &composed_tools);
  bool has_thinking = false;
  bool thinking = false;
  const iree_string_view_t parent_id = IREE_SV("base");
  IREE_ASSERT_OK(loom_serve_text_context_registry_compose_messages_and_tools(
      &registry_, &parent_id, 1,
      IREE_SV(R"([{"role":"user","content":"Repo files here"}])"),
      /*has_extra_tools=*/false, iree_string_view_empty(),
      /*has_extra_enable_thinking=*/false, false,
      /*inject_breakpoints=*/false, &composed_msgs, &composed_tools,
      &has_thinking, &thinking));
  EXPECT_TRUE(has_thinking);
  EXPECT_TRUE(thinking);

  loom_serve_text_context_insert_t child_params = {
      .id = IREE_SV("child"),
      .parent = IREE_SV("base"),
      .created_unix_seconds = 1700000002,
      .token_count = 24,
      .persisted = true,
      .messages_json = iree_string_builder_view(&composed_msgs),
      .tools_json = iree_string_builder_view(&composed_tools),
      .has_enable_thinking = has_thinking,
      .enable_thinking = thinking,
  };
  IREE_ASSERT_OK(
      loom_serve_text_context_registry_insert(&registry_, &child_params));
  iree_string_builder_deinitialize(&composed_msgs);
  iree_string_builder_deinitialize(&composed_tools);

  // Delete parent "base": "child" must stay intact and usable.
  IREE_ASSERT_OK(
      loom_serve_text_context_registry_remove(&registry_, IREE_SV("base")));
  EXPECT_EQ(loom_serve_text_context_registry_find(&registry_, IREE_SV("base")),
            nullptr);

  const loom_serve_text_context_entry_t* child =
      loom_serve_text_context_registry_find(&registry_, IREE_SV("child"));
  ASSERT_NE(child, nullptr);
  EXPECT_STREQ(child->parent, "base");
  EXPECT_EQ(
      std::string(child->messages_json, child->messages_json_size),
      R"([{"role":"system","content":"System prompt"},{"role":"user","content":"Repo files here"}])");
  EXPECT_EQ(std::string(child->tools_json, child->tools_json_size),
            R"([{"type":"function","function":{"name":"search"}}])");

  // Compose a chat request using "child" after "base" has been deleted.
  char* body = nullptr;
  iree_host_size_t body_size = 0;
  const iree_string_view_t child_id = IREE_SV("child");
  IREE_ASSERT_OK(loom_serve_text_context_registry_compose_chat_body(
      &registry_, &child_id, 1,
      IREE_SV(
          R"({"model":"m","context":"child","messages":[{"role":"user","content":"Fix bug"}]})"),
      allocator_, &body, &body_size));
  ASSERT_NE(body, nullptr);
  const std::string result(body, body_size);
  iree_allocator_free(allocator_, body);

  EXPECT_EQ(result.find("\"context\""), std::string::npos) << result;
  EXPECT_NE(result.find("System prompt"), std::string::npos) << result;
  EXPECT_NE(result.find("Repo files here"), std::string::npos) << result;
  EXPECT_NE(result.find("Fix bug"), std::string::npos) << result;
  EXPECT_NE(result.find(R"("cache_control":{"type":"ephemeral"})"),
            std::string::npos)
      << result;
  EXPECT_NE(result.find(R"("tools":[{"type":"function","function":{"name":"search"}}])"),
            std::string::npos)
      << result;
  EXPECT_NE(result.find(R"("enable_thinking":true)"), std::string::npos)
      << result;
}

TEST_F(ContextRegistryTest, ComposeChatBodyPreservesAllFieldsAndUnicodeAndToolsOverride) {
  IREE_ASSERT_OK(Insert(
      "ctx1", nullptr,
      R"([{"role":"system","content":"Ciao \u00e0 caffè","cache_control":{}}])",
      R"([{"type":"function","function":{"name":"tool_a"}}])", 12, 100, false,
      true, false));
  IREE_ASSERT_OK(Insert("ctx2", nullptr,
                        R"([{"role":"user","content":"Layer \"two\"\nline2"}])",
                        nullptr, 8, 101, false, false, false));

  // Case 1: Omitted tools inherits from ctx1 (last non-empty tools); all other
  // fields preserved byte-for-byte; cache_control injected on BOTH ctx1 and
  // ctx2 boundaries without duplicate keys.
  const std::string orig =
      R"({"model":"qwen4","contexts":["ctx1","ctx2"],"temperature":0.6,"presence_penalty":1.5,"stream":true,"stream_options":{"include_usage":true},"max_tokens":128,"tool_choice":"auto","response_format":{"type":"json_object"},"messages":[{"role":"user","content":"Domanda: perch\u00e9?"}]})";
  char* composed = nullptr;
  iree_host_size_t composed_size = 0;
  IREE_ASSERT_OK(loom_serve_text_context_registry_maybe_compose_chat_request(
      &registry_, /*has_header_context=*/false, iree_string_view_empty(),
      iree_make_string_view(orig.data(), orig.size()), allocator_, &composed,
      &composed_size));
  ASSERT_NE(composed, nullptr);
  const std::string out(composed, composed_size);
  iree_allocator_free(allocator_, composed);

  // Must parse cleanly as a JSON object with no duplicate keys.
  iree_string_view_t cursor = iree_make_string_view(out.data(), out.size());
  iree_string_view_t obj;
  IREE_ASSERT_OK(iree_json_consume_object(&cursor, &obj));
  IREE_ASSERT_OK(iree_json_consume_insignificant(&cursor));
  EXPECT_EQ(cursor.size, 0u);

  EXPECT_EQ(out.find("\"contexts\""), std::string::npos) << out;
  EXPECT_NE(out.find(R"("temperature":0.6)"), std::string::npos) << out;
  EXPECT_NE(out.find(R"("presence_penalty":1.5)"), std::string::npos) << out;
  EXPECT_NE(out.find(R"("stream":true)"), std::string::npos) << out;
  EXPECT_NE(out.find(R"("stream_options":{"include_usage":true})"),
            std::string::npos)
      << out;
  EXPECT_NE(out.find(R"("max_tokens":128)"), std::string::npos) << out;
  EXPECT_NE(out.find(R"("tool_choice":"auto")"), std::string::npos) << out;
  EXPECT_NE(out.find(R"("response_format":{"type":"json_object"})"),
            std::string::npos)
      << out;
  EXPECT_NE(out.find(R"(Ciao \u00e0 caffè)"), std::string::npos) << out;
  EXPECT_NE(out.find(R"(Layer \"two\"\nline2)"), std::string::npos) << out;
  EXPECT_NE(out.find(R"(Domanda: perch\u00e9?)"), std::string::npos) << out;
  EXPECT_NE(out.find(R"("tools":[{"type":"function","function":{"name":"tool_a"}}])"),
            std::string::npos)
      << out;
  EXPECT_NE(out.find(R"("enable_thinking":false)"), std::string::npos) << out;

  // Verify messages array has 3 elements, with elements 0 and 1 carrying
  // ephemeral cache_control and NO duplicate cache_control on element 0.
  iree_string_view_t messages_val;
  IREE_ASSERT_OK(
      iree_json_lookup_object_value(obj, IREE_SV("messages"), &messages_val));
  iree_host_size_t msg_len = 0;
  IREE_ASSERT_OK(iree_json_array_length(messages_val, &msg_len));
  ASSERT_EQ(msg_len, 3u);
  iree_string_view_t msg0, msg1, msg2;
  IREE_ASSERT_OK(iree_json_array_get(messages_val, 0, &msg0));
  IREE_ASSERT_OK(iree_json_array_get(messages_val, 1, &msg1));
  IREE_ASSERT_OK(iree_json_array_get(messages_val, 2, &msg2));
  const std::string m0(msg0.data, msg0.size);
  const std::string m1(msg1.data, msg1.size);
  const std::string m2(msg2.data, msg2.size);
  const size_t first_cc = m0.find("\"cache_control\"");
  ASSERT_NE(first_cc, std::string::npos) << m0;
  EXPECT_EQ(m0.find("\"cache_control\"", first_cc + 1), std::string::npos) << m0;
  EXPECT_NE(m0.find(R"("cache_control":{"type":"ephemeral"})"),
            std::string::npos)
      << m0;
  EXPECT_NE(m1.find(R"("cache_control":{"type":"ephemeral"})"),
            std::string::npos)
      << m1;
  EXPECT_EQ(m2.find("\"cache_control\""), std::string::npos) << m2;

  // Case 2: Explicit chat "tools" (even empty []) overrides context tools.
  const std::string override_req =
      R"({"model":"qwen4","context":"ctx1","tools":[],"enable_thinking":true,"messages":[{"role":"user","content":"hi"}]})";
  IREE_ASSERT_OK(loom_serve_text_context_registry_maybe_compose_chat_request(
      &registry_, false, iree_string_view_empty(),
      iree_make_string_view(override_req.data(), override_req.size()),
      allocator_, &composed, &composed_size));
  ASSERT_NE(composed, nullptr);
  const std::string out_override(composed, composed_size);
  iree_allocator_free(allocator_, composed);
  EXPECT_NE(out_override.find(R"("tools":[])"), std::string::npos)
      << out_override;
  EXPECT_EQ(out_override.find("tool_a"), std::string::npos) << out_override;
  EXPECT_NE(out_override.find(R"("enable_thinking":true)"), std::string::npos)
      << out_override;

  // Case 3: Explicit "tools": null inherits context tools.
  const std::string null_tools_req =
      R"({"model":"qwen4","context":"ctx1","tools":null,"messages":[{"role":"user","content":"hi"}]})";
  IREE_ASSERT_OK(loom_serve_text_context_registry_maybe_compose_chat_request(
      &registry_, false, iree_string_view_empty(),
      iree_make_string_view(null_tools_req.data(), null_tools_req.size()),
      allocator_, &composed, &composed_size));
  ASSERT_NE(composed, nullptr);
  const std::string out_null_tools(composed, composed_size);
  iree_allocator_free(allocator_, composed);
  EXPECT_NE(out_null_tools.find("tool_a"), std::string::npos) << out_null_tools;
}

TEST_F(ContextRegistryTest, MaybeComposeZeroOverheadWhenUnused) {
  IREE_ASSERT_OK(Insert("base", nullptr, R"([{"role":"system","content":"s"}])"));

  // Plain body without "context" anywhere.
  char* composed = reinterpret_cast<char*>(0x1);
  iree_host_size_t composed_size = 99;
  IREE_ASSERT_OK(loom_serve_text_context_registry_maybe_compose_chat_request(
      &registry_, false, iree_string_view_empty(),
      IREE_SV(R"({"model":"m","messages":[{"role":"user","content":"hello"}]})"),
      allocator_, &composed, &composed_size));
  EXPECT_EQ(composed, nullptr);
  EXPECT_EQ(composed_size, 0u);

  // Body containing "context" inside message text, NOT as a top-level key.
  IREE_ASSERT_OK(loom_serve_text_context_registry_maybe_compose_chat_request(
      &registry_, false, iree_string_view_empty(),
      IREE_SV(
          R"({"model":"m","messages":[{"role":"user","content":"\"context\":\"base\""}]})"),
      allocator_, &composed, &composed_size));
  EXPECT_EQ(composed, nullptr);
  EXPECT_EQ(composed_size, 0u);

  // Explicit null "context" / "contexts" also produces no composition.
  IREE_ASSERT_OK(loom_serve_text_context_registry_maybe_compose_chat_request(
      &registry_, false, iree_string_view_empty(),
      IREE_SV(
          R"({"model":"m","context":null,"messages":[{"role":"user","content":"hi"}]})"),
      allocator_, &composed, &composed_size));
  EXPECT_EQ(composed, nullptr);
  EXPECT_EQ(composed_size, 0u);
}

TEST_F(ContextRegistryTest, MaybeComposeHeaderAndErrorGates) {
  IREE_ASSERT_OK(Insert("base", nullptr, R"([{"role":"system","content":"s"}])"));

  char* composed = nullptr;
  iree_host_size_t composed_size = 0;

  // Header X-Loom-Context works when body omits context/contexts.
  IREE_ASSERT_OK(loom_serve_text_context_registry_maybe_compose_chat_request(
      &registry_, /*has_header_context=*/true, IREE_SV("base"),
      IREE_SV(R"({"model":"m","messages":[{"role":"user","content":"hi"}]})"),
      allocator_, &composed, &composed_size));
  ASSERT_NE(composed, nullptr);
  iree_allocator_free(allocator_, composed);

  // Missing context returns NOT_FOUND (404).
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      loom_serve_text_context_registry_maybe_compose_chat_request(
          &registry_, false, iree_string_view_empty(),
          IREE_SV(
              R"({"model":"m","context":"nope","messages":[{"role":"user","content":"hi"}]})"),
          allocator_, &composed, &composed_size));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      loom_serve_text_context_registry_maybe_compose_chat_request(
          &registry_, true, IREE_SV("nope"),
          IREE_SV(R"({"model":"m","messages":[{"role":"user","content":"hi"}]})"),
          allocator_, &composed, &composed_size));

  // Conflicting header + body returns INVALID_ARGUMENT (400).
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_context_registry_maybe_compose_chat_request(
          &registry_, true, IREE_SV("base"),
          IREE_SV(
              R"({"model":"m","context":"base","messages":[{"role":"user","content":"hi"}]})"),
          allocator_, &composed, &composed_size));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_context_registry_maybe_compose_chat_request(
          &registry_, true, IREE_SV("base"),
          IREE_SV(
              R"({"model":"m","contexts":["base"],"messages":[{"role":"user","content":"hi"}]})"),
          allocator_, &composed, &composed_size));

  // Both context and contexts returns INVALID_ARGUMENT (400).
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_context_registry_maybe_compose_chat_request(
          &registry_, false, iree_string_view_empty(),
          IREE_SV(
              R"({"model":"m","context":"base","contexts":["base"],"messages":[{"role":"user","content":"hi"}]})"),
          allocator_, &composed, &composed_size));

  // Empty header, empty string, empty array, wrong types, > max compose count.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_context_registry_maybe_compose_chat_request(
          &registry_, true, iree_string_view_empty(),
          IREE_SV(R"({"model":"m","messages":[{"role":"user","content":"hi"}]})"),
          allocator_, &composed, &composed_size));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_context_registry_maybe_compose_chat_request(
          &registry_, false, iree_string_view_empty(),
          IREE_SV(
              R"({"model":"m","context":"","messages":[{"role":"user","content":"hi"}]})"),
          allocator_, &composed, &composed_size));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_context_registry_maybe_compose_chat_request(
          &registry_, false, iree_string_view_empty(),
          IREE_SV(
              R"({"model":"m","contexts":[],"messages":[{"role":"user","content":"hi"}]})"),
          allocator_, &composed, &composed_size));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_context_registry_maybe_compose_chat_request(
          &registry_, false, iree_string_view_empty(),
          IREE_SV(
              R"({"model":"m","context":123,"messages":[{"role":"user","content":"hi"}]})"),
          allocator_, &composed, &composed_size));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_context_registry_maybe_compose_chat_request(
          &registry_, false, iree_string_view_empty(),
          IREE_SV(
              R"({"model":"m","contexts":["base","base","base","base","base","base","base","base","base"],"messages":[{"role":"user","content":"hi"}]})"),
          allocator_, &composed, &composed_size));
}

}  // namespace
