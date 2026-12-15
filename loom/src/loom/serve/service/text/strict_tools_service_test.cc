// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/json.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/service.h"
#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::SourceTextServiceTest;

struct ParsedToolCall {
  std::string id;
  std::string name;
  std::string arguments;
};

struct ParsedCompletion {
  std::string content;
  std::string reasoning;
  std::string finish_reason;
  std::vector<ParsedToolCall> tool_calls;
  uint64_t prompt_tokens = 0;
  uint64_t completion_tokens = 0;
  uint64_t cached_tokens = 0;
  bool has_usage = false;
};

std::string ExtractHttpBody(const std::string& http_response) {
  const size_t pos = http_response.find("\r\n\r\n");
  return pos == std::string::npos ? std::string()
                                  : http_response.substr(pos + 4);
}

std::string JsonUnescape(iree_string_view_t raw) {
  if (raw.size == 0) return {};
  std::string out(raw.size, '\0');
  iree_host_size_t out_len = 0;
  IREE_EXPECT_OK(iree_json_unescape_string(raw, out.size(), out.data(),
                                           &out_len));
  out.resize(out_len);
  return out;
}

bool TryLookupJsonString(iree_string_view_t obj, iree_string_view_t key,
                         std::string* out) {
  iree_string_view_t value = iree_string_view_empty();
  iree_status_t status = iree_json_try_lookup_object_value(obj, key, &value);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return false;
  }
  if (value.size == 0 || iree_string_view_equal(value, IREE_SV("null"))) {
    return false;
  }
  *out = JsonUnescape(value);
  return true;
}

bool TryLookupJsonU64(iree_string_view_t obj, iree_string_view_t key,
                      uint64_t* out) {
  iree_string_view_t value = iree_string_view_empty();
  iree_status_t status = iree_json_try_lookup_object_value(obj, key, &value);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return false;
  }
  if (value.size == 0) return false;
  status = iree_json_parse_uint64(value, out);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return false;
  }
  return true;
}

void ParseUsage(iree_string_view_t root, ParsedCompletion* out) {
  iree_string_view_t usage = iree_string_view_empty();
  iree_status_t status =
      iree_json_try_lookup_object_value(root, IREE_SV("usage"), &usage);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return;
  }
  if (usage.size == 0 || iree_string_view_equal(usage, IREE_SV("null"))) {
    return;
  }
  out->has_usage = true;
  TryLookupJsonU64(usage, IREE_SV("prompt_tokens"), &out->prompt_tokens);
  TryLookupJsonU64(usage, IREE_SV("completion_tokens"),
                   &out->completion_tokens);
  iree_string_view_t details = iree_string_view_empty();
  status = iree_json_try_lookup_object_value(
      usage, IREE_SV("prompt_tokens_details"), &details);
  if (iree_status_is_ok(status) && details.size > 0) {
    TryLookupJsonU64(details, IREE_SV("cached_tokens"), &out->cached_tokens);
  } else {
    iree_status_ignore(status);
  }
}

ParsedCompletion ParseNonStreamingCompletion(const std::string& http_response) {
  ParsedCompletion out;
  EXPECT_EQ(http_response.find("HTTP/1.1 200 "), 0u) << http_response;
  const std::string body_str = ExtractHttpBody(http_response);
  iree_string_view_t body =
      iree_make_string_view(body_str.data(), body_str.size());
  ParseUsage(body, &out);

  iree_string_view_t choices = iree_string_view_empty();
  IREE_EXPECT_OK(
      iree_json_lookup_object_value(body, IREE_SV("choices"), &choices));
  iree_string_view_t first_choice = iree_string_view_empty();
  IREE_EXPECT_OK(iree_json_enumerate_array(
      choices,
      [](void* user_data, iree_host_size_t index, iree_string_view_t value) {
        if (index == 0) {
          *static_cast<iree_string_view_t*>(user_data) = value;
        }
        return iree_ok_status();
      },
      &first_choice));

  TryLookupJsonString(first_choice, IREE_SV("finish_reason"),
                      &out.finish_reason);
  iree_string_view_t message = iree_string_view_empty();
  IREE_EXPECT_OK(iree_json_lookup_object_value(first_choice, IREE_SV("message"),
                                               &message));
  TryLookupJsonString(message, IREE_SV("content"), &out.content);
  TryLookupJsonString(message, IREE_SV("reasoning_content"), &out.reasoning);

  iree_string_view_t tool_calls = iree_string_view_empty();
  iree_status_t status = iree_json_try_lookup_object_value(
      message, IREE_SV("tool_calls"), &tool_calls);
  if (iree_status_is_ok(status) && tool_calls.size > 0 &&
      !iree_string_view_equal(tool_calls, IREE_SV("null"))) {
    IREE_EXPECT_OK(iree_json_enumerate_array(
        tool_calls,
        [](void* user_data, iree_host_size_t, iree_string_view_t item) {
          auto* calls = static_cast<std::vector<ParsedToolCall>*>(user_data);
          ParsedToolCall call;
          TryLookupJsonString(item, IREE_SV("id"), &call.id);
          iree_string_view_t fn = iree_string_view_empty();
          IREE_RETURN_IF_ERROR(
              iree_json_lookup_object_value(item, IREE_SV("function"), &fn));
          TryLookupJsonString(fn, IREE_SV("name"), &call.name);
          TryLookupJsonString(fn, IREE_SV("arguments"), &call.arguments);
          calls->push_back(std::move(call));
          return iree_ok_status();
        },
        &out.tool_calls));
  } else {
    iree_status_ignore(status);
  }
  return out;
}

ParsedCompletion ParseStreamingCompletion(const std::string& http_response) {
  ParsedCompletion out;
  EXPECT_EQ(http_response.find("HTTP/1.1 200 "), 0u) << http_response;
  EXPECT_NE(http_response.find("data: [DONE]"), std::string::npos)
      << http_response;

  std::map<uint64_t, ParsedToolCall> merged_calls;
  size_t cursor = 0;
  while (cursor < http_response.size()) {
    size_t nl = http_response.find('\n', cursor);
    if (nl == std::string::npos) nl = http_response.size();
    std::string line = http_response.substr(cursor, nl - cursor);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    cursor = nl + 1;
    if (line.rfind("data: ", 0) != 0) continue;
    std::string payload = line.substr(6);
    if (payload == "[DONE]" || payload.empty()) continue;

    iree_string_view_t chunk =
        iree_make_string_view(payload.data(), payload.size());
    ParseUsage(chunk, &out);

    iree_string_view_t choices = iree_string_view_empty();
    iree_status_t status =
        iree_json_try_lookup_object_value(chunk, IREE_SV("choices"), &choices);
    if (!iree_status_is_ok(status) || choices.size == 0) {
      iree_status_ignore(status);
      continue;
    }
    iree_string_view_t first_choice = iree_string_view_empty();
    IREE_EXPECT_OK(iree_json_enumerate_array(
        choices,
        [](void* user_data, iree_host_size_t index, iree_string_view_t value) {
          if (index == 0) {
            *static_cast<iree_string_view_t*>(user_data) = value;
          }
          return iree_ok_status();
        },
        &first_choice));
    if (first_choice.size == 0) continue;

    std::string fr;
    if (TryLookupJsonString(first_choice, IREE_SV("finish_reason"), &fr)) {
      out.finish_reason = fr;
    }

    iree_string_view_t delta = iree_string_view_empty();
    status = iree_json_try_lookup_object_value(first_choice, IREE_SV("delta"),
                                               &delta);
    if (!iree_status_is_ok(status) || delta.size == 0) {
      iree_status_ignore(status);
      continue;
    }
    std::string piece;
    if (TryLookupJsonString(delta, IREE_SV("content"), &piece)) {
      out.content += piece;
    }
    piece.clear();
    if (TryLookupJsonString(delta, IREE_SV("reasoning_content"), &piece)) {
      out.reasoning += piece;
    }
    iree_string_view_t tool_calls = iree_string_view_empty();
    status = iree_json_try_lookup_object_value(delta, IREE_SV("tool_calls"),
                                               &tool_calls);
    if (iree_status_is_ok(status) && tool_calls.size > 0 &&
        !iree_string_view_equal(tool_calls, IREE_SV("null"))) {
      IREE_EXPECT_OK(iree_json_enumerate_array(
          tool_calls,
          [](void* user_data, iree_host_size_t, iree_string_view_t item) {
            auto* by_idx =
                static_cast<std::map<uint64_t, ParsedToolCall>*>(user_data);
            uint64_t idx = 0;
            TryLookupJsonU64(item, IREE_SV("index"), &idx);
            auto& entry = (*by_idx)[idx];
            std::string id;
            if (TryLookupJsonString(item, IREE_SV("id"), &id)) {
              entry.id = id;
            }
            iree_string_view_t fn = iree_string_view_empty();
            iree_status_t s =
                iree_json_try_lookup_object_value(item, IREE_SV("function"), &fn);
            if (iree_status_is_ok(s) && fn.size > 0) {
              std::string part;
              if (TryLookupJsonString(fn, IREE_SV("name"), &part)) {
                entry.name += part;
              }
              part.clear();
              if (TryLookupJsonString(fn, IREE_SV("arguments"), &part)) {
                entry.arguments += part;
              }
            } else {
              iree_status_ignore(s);
            }
            return iree_ok_status();
          },
          &merged_calls));
    } else {
      iree_status_ignore(status);
    }
  }
  for (auto& kv : merged_calls) {
    out.tool_calls.push_back(std::move(kv.second));
  }
  return out;
}

bool ParseMetricValue(const std::string& metrics,
                      const std::string& metric_name,
                      const std::string& model_name, uint64_t* out_value) {
  const std::string needle =
      metric_name + "{model=\"" + model_name + "\",kind=\"text\"";
  size_t pos = metrics.find(needle);
  if (pos == std::string::npos) return false;
  size_t close = metrics.find("} ", pos);
  if (close == std::string::npos) return false;
  size_t end = metrics.find('\n', close + 2);
  if (end == std::string::npos) end = metrics.size();
  *out_value = std::stoull(metrics.substr(close + 2, end - (close + 2)));
  return true;
}

bool IsUnconstrainedFixtureOutput(const std::string& s) {
  if (s.empty()) return false;
  for (char c : s) {
    if (c != 'a' && c != 'b' && c != 'c') return false;
  }
  return true;
}

constexpr const char* kModelName = "fixture-text-logit-mask";

constexpr const char* kStrictWeatherAndLookupTools = R"([
  {
    "type": "function",
    "function": {
      "name": "weather",
      "description": "Get city weather",
      "strict": true,
      "parameters": {
        "type": "object",
        "properties": {
          "city": {"type": "string"},
          "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
          "count": {"type": "integer"}
        },
        "required": ["city", "units", "count"],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "lookup",
      "description": "Search notes",
      "strict": true,
      "parameters": {
        "type": "object",
        "properties": {
          "query": {"type": "string"}
        },
        "required": ["query"],
        "additionalProperties": false
      }
    }
  }
])";

constexpr const char* kNonStrictTools = R"([
  {
    "type": "function",
    "function": {
      "name": "weather",
      "description": "Get city weather",
      "strict": false,
      "parameters": {
        "type": "object",
        "properties": {
          "city": {"type": "string"}
        },
        "required": ["city"]
      }
    }
  }
])";

constexpr const char* kRichJsonSchemaResponseFormat = R"({
  "type": "json_schema",
  "json_schema": {
    "name": "city_report",
    "strict": true,
    "schema": {
      "type": "object",
      "properties": {
        "city": {"type": "string"},
        "count": {"type": "integer"},
        "active": {"type": "boolean"},
        "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}
      },
      "required": ["city", "count", "active", "units"],
      "additionalProperties": false
    }
  }
})";

iree_status_t ValidateJson(iree_string_view_t text) {
  iree_string_view_t cursor = text;
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  iree_string_view_t value = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_json_consume_value(&cursor, &value));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  if (cursor.size != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing data after JSON value");
  }
  return iree_ok_status();
}

void VerifyCityReportJson(const std::string& json_text) {
  SCOPED_TRACE(json_text);
  iree_string_view_t view =
      iree_make_string_view(json_text.data(), json_text.size());
  IREE_ASSERT_OK(ValidateJson(view));

  std::string city;
  ASSERT_TRUE(TryLookupJsonString(view, IREE_SV("city"), &city));
  EXPECT_EQ(city, "citt\xC3\xA0");

  uint64_t count = 0;
  ASSERT_TRUE(TryLookupJsonU64(view, IREE_SV("count"), &count));
  EXPECT_EQ(count, 42u);

  iree_string_view_t active = iree_string_view_empty();
  IREE_ASSERT_OK(
      iree_json_lookup_object_value(view, IREE_SV("active"), &active));
  EXPECT_TRUE(iree_string_view_equal(active, IREE_SV("true")))
      << std::string(active.data, active.size);

  std::string units;
  ASSERT_TRUE(TryLookupJsonString(view, IREE_SV("units"), &units));
  EXPECT_TRUE(units == "celsius" || units == "fahrenheit") << units;
}

void VerifyWeatherArgumentsJson(const std::string& args_json) {
  SCOPED_TRACE(args_json);
  iree_string_view_t view =
      iree_make_string_view(args_json.data(), args_json.size());
  IREE_ASSERT_OK(ValidateJson(view));

  std::string city;
  ASSERT_TRUE(TryLookupJsonString(view, IREE_SV("city"), &city));
  EXPECT_EQ(city, "citt\xC3\xA0");

  std::string units;
  ASSERT_TRUE(TryLookupJsonString(view, IREE_SV("units"), &units));
  EXPECT_TRUE(units == "celsius" || units == "fahrenheit") << units;

  // Verify count is typed as a JSON integer (not a quoted string!).
  iree_string_view_t count_raw = iree_string_view_empty();
  IREE_ASSERT_OK(
      iree_json_lookup_object_value(view, IREE_SV("count"), &count_raw));
  ASSERT_GT(count_raw.size, 0u);
  EXPECT_NE(count_raw.data[0], '"');
  uint64_t count = 0;
  IREE_ASSERT_OK(iree_json_parse_uint64(count_raw, &count));
  EXPECT_EQ(count, 42u);
}

class StrictToolsServiceTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.prefill_capacity = 512;
    options.context_capacity = 1024;
    options.pool_capacity = 4096;
    options.span_capacity = 4;
    options.row_count = 4;
    options.checkpoint_capacity = 6;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.name = IREE_SV(kModelName);
    options.row_count = 4;
    options.chunk_size = 64;
    options.default_max_tokens = 96;
    options.pending_capacity = 16;
    options.prefix_cache_capacity = 4;
    options.continuation_epochs = 1;
    return options;
  }

  std::string ScrapeMetrics() {
    const std::string resp = Read(Send("", "", "/metrics", "GET"));
    EXPECT_EQ(resp.find("HTTP/1.1 200 "), 0u) << resp;
    return ExtractHttpBody(resp);
  }
};

TEST_F(StrictToolsServiceTest, ModelLayoutAndStockBackwardCompatibility) {
  // 1. Logit-mask fixture exposes validated 6-i64 layout.
  ASSERT_TRUE(loom_serve_text_model_has_logit_mask(model_));
  const loom_serve_text_logit_mask_layout_t layout =
      loom_serve_text_model_logit_mask_layout(model_);
  EXPECT_EQ(layout.vocab_size, 160u);
  EXPECT_EQ(layout.row_stride_bytes, 32u);
  EXPECT_EQ(layout.slot_capacity, 4u);
  EXPECT_EQ(layout.format_flags,
            static_cast<uint64_t>(LOOM_SERVE_TEXT_LOGIT_MASK_FORMAT_QWEN_XML |
                                  LOOM_SERVE_TEXT_LOGIT_MASK_FORMAT_THINK));
  EXPECT_GT(layout.header_offset, 0u);
  EXPECT_GT(layout.data_offset, layout.header_offset);

  // 1b. Concurrent lazy vocab_index acquisition returns identical instance.
  const loom_serve_text_vocab_index_t* indices[4] = {};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([this, &indices, t]() {
      IREE_EXPECT_OK(
          loom_serve_text_model_acquire_vocab_index(model_, &indices[t]));
    });
  }
  for (auto& th : threads) th.join();
  ASSERT_NE(indices[0], nullptr);
  for (int t = 1; t < 4; ++t) {
    EXPECT_EQ(indices[t], indices[0]);
  }

  // 2. Stock fixture does NOT export logit_mask_layout and keeps pass-through.
  const char* stock_source = std::getenv("LOOM_SERVE_TEST_STOCK_MODEL_SOURCE");
  ASSERT_NE(stock_source, nullptr);
  std::string stock_path = stock_source;
  std::string stock_dir = stock_path.substr(0, stock_path.find_last_of('/'));
  loom_serve::testing::ModelDocument stock_doc;
  IREE_ASSERT_OK(stock_doc.Load(stock_dir + "/model.json"));

  loom_serve_text_options_t stock_opts = {
      .sources = stock_doc.value().sources,
      .prefill_capacity = 32,
      .context_capacity = 96,
      .pool_capacity = 256,
      .span_capacity = 4,
      .kernel_sanitizer = {.type = LOOMC_STRUCTURE_TYPE_SANITIZER_OPTIONS,
                           .structure_size =
                               sizeof(loomc_sanitizer_options_t)},
      .weights_path = iree_make_cstring_view(weights_.c_str()),
      .tokenizer_path = IREE_SV("tokenizer.json"),
      .row_count = 4,
      .checkpoint_capacity = 2,
  };
  loom_serve_text_model_t* stock_model = nullptr;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &stock_opts, host_allocator_, &stock_model));
  EXPECT_FALSE(loom_serve_text_model_has_logit_mask(stock_model));
  const loom_serve_text_logit_mask_layout_t stock_layout =
      loom_serve_text_model_logit_mask_layout(stock_model);
  EXPECT_EQ(stock_layout.vocab_size, 0u);
  EXPECT_EQ(stock_layout.slot_capacity, 0u);

  // Serve stock model and verify legacy pass-through for tool_choice /
  // response_format without 400 rejections.
  http_.Start([this, stock_model] {
    loom_serve_text_service_options_t opts = {
        .name = IREE_SV("fixture-text"),
        .row_count = 4,
        .chunk_size = 3,
        .default_max_tokens = 8,
        .pending_capacity = 8,
        .continuation_epochs = 1,
    };
    loom_serve_text_service_t* service = nullptr;
    iree_status_t status = loom_serve_text_service_allocate(
        stock_model, &opts, nullptr, host_allocator_, &service);
    if (iree_status_is_ok(status)) {
      const auto interface = loom_serve_text_service_interface(service);
      loom_serve_registry_t* registry = nullptr;
      status = loom_serve_registry_allocate(1, &interface, 0, {},
                                            host_allocator_, &registry);
      if (iree_status_is_ok(status)) {
        status = loom_serve_router_run(
            loom_runtime_host_executor(host_), server_, registry,
            {
                .request_quota = opts.row_count,
                .holding_capacity = 8,
                .resources = {.device_group = group_},
            },
            host_allocator_);
      }
      status = iree_status_join(status, loom_serve_registry_free(registry));
    }
    loom_serve_text_service_free(service, iree_status_code(status));
    return status;
  });

  // Legacy stock model accepts tool_choice:"required" with 0 tools and
  // response_format without failing.
  const std::string passthrough_req =
      R"({"model":"fixture-text","stream":false,"max_tokens":4,)"
      R"("tool_choice":"required","response_format":{"type":"json_object"},)"
      R"("messages":[{"role":"user","content":"abxa"}]})";
  const std::string resp = Read(Send(passthrough_req));
  EXPECT_EQ(resp.find("HTTP/1.1 200 "), 0u) << resp;

  loom_serve_http_server_request_stop(server_);
  IREE_ASSERT_OK(http_.Join());
  IREE_ASSERT_OK(loom_serve_text_model_free(stock_model));
}

TEST_F(StrictToolsServiceTest, ResponseFormatJsonSchemaStreamingAndThinking) {
  Start(64);

  // 1. Non-streaming, enable_thinking: false.
  {
    const std::string req =
        std::string(R"({"model":")") + kModelName +
        R"(","stream":false,"max_tokens":96,"enable_thinking":false,)"
        R"("response_format":)" +
        kRichJsonSchemaResponseFormat +
        R"(,"messages":[{"role":"user","content":"report"}]})";
    const auto parsed = ParseNonStreamingCompletion(Read(Send(req)));
    EXPECT_EQ(parsed.finish_reason, "stop");
    EXPECT_TRUE(parsed.reasoning.empty()) << parsed.reasoning;
    VerifyCityReportJson(parsed.content);
  }

  // 2. Streaming, enable_thinking: false.
  {
    const std::string req =
        std::string(R"({"model":")") + kModelName +
        R"(","stream":true,"stream_options":{"include_usage":true},)"
        R"("max_tokens":96,"enable_thinking":false,"response_format":)" +
        kRichJsonSchemaResponseFormat +
        R"(,"messages":[{"role":"user","content":"report"}]})";
    const auto parsed = ParseStreamingCompletion(Read(Send(req)));
    EXPECT_EQ(parsed.finish_reason, "stop");
    EXPECT_TRUE(parsed.reasoning.empty()) << parsed.reasoning;
    VerifyCityReportJson(parsed.content);
  }

  // 3. Non-streaming, enable_thinking: true.
  {
    const std::string req =
        std::string(R"({"model":")") + kModelName +
        R"(","stream":false,"max_tokens":96,"enable_thinking":true,)"
        R"("response_format":)" +
        kRichJsonSchemaResponseFormat +
        R"(,"messages":[{"role":"user","content":"report"}]})";
    const auto parsed = ParseNonStreamingCompletion(Read(Send(req)));
    EXPECT_EQ(parsed.finish_reason, "stop");
    EXPECT_EQ(parsed.reasoning, "thinking ");
    VerifyCityReportJson(parsed.content);
  }

  // 4. Streaming, enable_thinking: true.
  {
    const std::string req =
        std::string(R"({"model":")") + kModelName +
        R"(","stream":true,"max_tokens":96,"enable_thinking":true,)"
        R"("response_format":)" +
        kRichJsonSchemaResponseFormat +
        R"(,"messages":[{"role":"user","content":"report"}]})";
    const auto parsed = ParseStreamingCompletion(Read(Send(req)));
    EXPECT_EQ(parsed.finish_reason, "stop");
    EXPECT_EQ(parsed.reasoning, "thinking ");
    VerifyCityReportJson(parsed.content);
  }
}

TEST_F(StrictToolsServiceTest, ResponseFormatJsonObjectStreamingAndNonStreaming) {
  Start(64);

  for (bool stream : {false, true}) {
    const std::string req =
        std::string(R"({"model":")") + kModelName +
        R"(","stream":)" + (stream ? "true" : "false") +
        R"(,"max_tokens":64,"enable_thinking":false,)"
        R"("response_format":{"type":"json_object"},)"
        R"("messages":[{"role":"user","content":"json"}]})";
    const std::string raw = Read(Send(req));
    const auto parsed = stream ? ParseStreamingCompletion(raw)
                               : ParseNonStreamingCompletion(raw);
    EXPECT_EQ(parsed.finish_reason, "stop");
    ASSERT_FALSE(parsed.content.empty());
    EXPECT_EQ(parsed.content.front(), '{') << parsed.content;
    EXPECT_EQ(parsed.content.back(), '}') << parsed.content;
    IREE_EXPECT_OK(ValidateJson(
        iree_make_string_view(parsed.content.data(), parsed.content.size())));
  }
}

TEST_F(StrictToolsServiceTest, StrictToolsRequiredNamedAndAuto) {
  Start(64);

  // 1. tool_choice: "required", enable_thinking: false (non-streaming &
  // streaming).
  for (bool stream : {false, true}) {
    const std::string req =
        std::string(R"({"model":")") + kModelName +
        R"(","stream":)" + (stream ? "true" : "false") +
        R"(,"max_tokens":96,"enable_thinking":false,)"
        R"("parallel_tool_calls":false,"tool_choice":"required","tools":)" +
        kStrictWeatherAndLookupTools +
        R"(,"messages":[{"role":"user","content":"weather"}]})";
    const std::string raw = Read(Send(req));
    const auto parsed = stream ? ParseStreamingCompletion(raw)
                               : ParseNonStreamingCompletion(raw);
    EXPECT_EQ(parsed.finish_reason, "tool_calls") << raw;
    ASSERT_EQ(parsed.tool_calls.size(), 1u) << raw;
    if (parsed.tool_calls[0].name == "weather") {
      VerifyWeatherArgumentsJson(parsed.tool_calls[0].arguments);
    } else {
      EXPECT_EQ(parsed.tool_calls[0].name, "lookup");
      iree_string_view_t args = iree_make_string_view(
          parsed.tool_calls[0].arguments.data(),
          parsed.tool_calls[0].arguments.size());
      IREE_ASSERT_OK(ValidateJson(args));
      std::string query;
      ASSERT_TRUE(TryLookupJsonString(args, IREE_SV("query"), &query));
      EXPECT_EQ(query, "citt\xC3\xA0");
    }
  }

  // 2. tool_choice: "required", enable_thinking: true (non-streaming &
  // streaming).
  for (bool stream : {false, true}) {
    const std::string req =
        std::string(R"({"model":")") + kModelName +
        R"(","stream":)" + (stream ? "true" : "false") +
        R"(,"max_tokens":96,"enable_thinking":true,)"
        R"("parallel_tool_calls":false,"tool_choice":"required","tools":)" +
        kStrictWeatherAndLookupTools +
        R"(,"messages":[{"role":"user","content":"weather"}]})";
    const std::string raw = Read(Send(req));
    const auto parsed = stream ? ParseStreamingCompletion(raw)
                               : ParseNonStreamingCompletion(raw);
    EXPECT_EQ(parsed.finish_reason, "tool_calls") << raw;
    EXPECT_EQ(parsed.reasoning, "thinking ") << raw;
    ASSERT_EQ(parsed.tool_calls.size(), 1u) << raw;
    IREE_EXPECT_OK(ValidateJson(iree_make_string_view(
        parsed.tool_calls[0].arguments.data(),
        parsed.tool_calls[0].arguments.size())));
  }

  // 3. Named tool_choice forcing "weather" (non-streaming & streaming).
  for (bool stream : {false, true}) {
    const std::string req =
        std::string(R"({"model":")") + kModelName +
        R"(","stream":)" + (stream ? "true" : "false") +
        R"(,"max_tokens":96,"enable_thinking":false,)"
        R"("tool_choice":{"type":"function","function":{"name":"weather"}},)"
        R"("tools":)" +
        kStrictWeatherAndLookupTools +
        R"(,"messages":[{"role":"user","content":"weather"}]})";
    const std::string raw = Read(Send(req));
    const auto parsed = stream ? ParseStreamingCompletion(raw)
                               : ParseNonStreamingCompletion(raw);
    EXPECT_EQ(parsed.finish_reason, "tool_calls") << raw;
    ASSERT_EQ(parsed.tool_calls.size(), 1u) << raw;
    EXPECT_EQ(parsed.tool_calls[0].name, "weather");
    VerifyWeatherArgumentsJson(parsed.tool_calls[0].arguments);
  }

  // 4. Named tool_choice forcing "lookup".
  {
    const std::string req =
        std::string(R"({"model":")") + kModelName +
        R"(","stream":false,"max_tokens":96,"enable_thinking":false,)"
        R"("tool_choice":{"type":"function","function":{"name":"lookup"}},)"
        R"("tools":)" +
        kStrictWeatherAndLookupTools +
        R"(,"messages":[{"role":"user","content":"search"}]})";
    const auto parsed = ParseNonStreamingCompletion(Read(Send(req)));
    EXPECT_EQ(parsed.finish_reason, "tool_calls");
    ASSERT_EQ(parsed.tool_calls.size(), 1u);
    EXPECT_EQ(parsed.tool_calls[0].name, "lookup");
    iree_string_view_t args = iree_make_string_view(
        parsed.tool_calls[0].arguments.data(),
        parsed.tool_calls[0].arguments.size());
    IREE_ASSERT_OK(ValidateJson(args));
    std::string query;
    ASSERT_TRUE(TryLookupJsonString(args, IREE_SV("query"), &query));
    EXPECT_EQ(query, "citt\xC3\xA0");
  }

  // 5. tool_choice: "auto" with strict: true tools (emits text + strict tool
  // call).
  for (bool stream : {false, true}) {
    const std::string req =
        std::string(R"({"model":")") + kModelName +
        R"(","stream":)" + (stream ? "true" : "false") +
        R"(,"max_tokens":96,"enable_thinking":false,"tool_choice":"auto",)"
        R"("tools":)" +
        kStrictWeatherAndLookupTools +
        R"(,"messages":[{"role":"user","content":"auto"}]})";
    const std::string raw = Read(Send(req));
    const auto parsed = stream ? ParseStreamingCompletion(raw)
                               : ParseNonStreamingCompletion(raw);
    EXPECT_EQ(parsed.finish_reason, "tool_calls") << raw;
    EXPECT_EQ(parsed.content, "hello") << raw;
    ASSERT_EQ(parsed.tool_calls.size(), 1u) << raw;
    IREE_EXPECT_OK(ValidateJson(iree_make_string_view(
        parsed.tool_calls[0].arguments.data(),
        parsed.tool_calls[0].arguments.size())));
  }
}

TEST_F(StrictToolsServiceTest, UnconstrainedFastPathZeroGrammarOverhead) {
  Start(64);

  // strict: false + tool_choice: "auto" stays 100% unconstrained.
  const std::string req =
      std::string(R"({"model":")") + kModelName +
      R"(","stream":false,"max_tokens":8,"enable_thinking":false,)"
      R"("tool_choice":"auto","tools":)" +
      kNonStrictTools +
      R"(,"messages":[{"role":"user","content":"plain"}]})";
  const auto parsed = ParseNonStreamingCompletion(Read(Send(req)));
  EXPECT_TRUE(IsUnconstrainedFixtureOutput(parsed.content)) << parsed.content;

  // strict: true + tool_choice: "none" also stays unconstrained (no grammar).
  const std::string none_req =
      std::string(R"({"model":")") + kModelName +
      R"(","stream":false,"max_tokens":8,"enable_thinking":false,)"
      R"("tool_choice":"none","tools":)" +
      kStrictWeatherAndLookupTools +
      R"(,"messages":[{"role":"user","content":"no-tools"}]})";
  const auto parsed_none = ParseNonStreamingCompletion(Read(Send(none_req)));
  EXPECT_TRUE(IsUnconstrainedFixtureOutput(parsed_none.content))
      << parsed_none.content;

  // Verify grammar metrics stayed at 0.
  const std::string metrics = ScrapeMetrics();
  uint64_t grammar_requests = UINT64_MAX;
  uint64_t grammar_steps = UINT64_MAX;
  ASSERT_TRUE(ParseMetricValue(metrics, "loom_serve_model_grammar_requests_total",
                               kModelName, &grammar_requests))
      << metrics;
  ASSERT_TRUE(ParseMetricValue(metrics, "loom_serve_model_grammar_steps_total",
                               kModelName, &grammar_steps))
      << metrics;
  EXPECT_EQ(grammar_requests, 0u);
  EXPECT_EQ(grammar_steps, 0u);

  // tool_choice: "none" + response_format: json_schema is allowed and enforces
  // the JSON schema cleanly.
  const std::string none_with_json_req =
      std::string(R"({"model":")") + kModelName +
      R"(","stream":false,"max_tokens":96,"enable_thinking":false,)"
      R"("tool_choice":"none","tools":)" +
      kStrictWeatherAndLookupTools + R"(,"response_format":)" +
      kRichJsonSchemaResponseFormat +
      R"(,"messages":[{"role":"user","content":"json-with-none"}]})";
  const auto parsed_json =
      ParseNonStreamingCompletion(Read(Send(none_with_json_req)));
  EXPECT_EQ(parsed_json.finish_reason, "stop");
  VerifyCityReportJson(parsed_json.content);
}

TEST_F(StrictToolsServiceTest, MixedPackedEpochConstrainedAndUnconstrained) {
  Start(64);

  const std::string constrained_req =
      std::string(R"({"model":")") + kModelName +
      R"(","stream":false,"max_tokens":96,"enable_thinking":false,)"
      R"("response_format":)" +
      kRichJsonSchemaResponseFormat +
      R"(,"messages":[{"role":"user","content":"packed-constrained"}]})";
  const std::string unconstrained_req =
      std::string(R"({"model":")") + kModelName +
      R"(","stream":false,"max_tokens":12,"enable_thinking":false,)"
      R"("messages":[{"role":"user","content":"packed-unconstrained"}]})";

  // Submit 2 constrained + 2 unconstrained concurrently so they pack into shared
  // epochs on the same device.
  const int c0 = Send(constrained_req);
  const int u0 = Send(unconstrained_req);
  const int c1 = Send(constrained_req);
  const int u1 = Send(unconstrained_req);

  const auto rc0 = ParseNonStreamingCompletion(Read(c0));
  const auto ru0 = ParseNonStreamingCompletion(Read(u0));
  const auto rc1 = ParseNonStreamingCompletion(Read(c1));
  const auto ru1 = ParseNonStreamingCompletion(Read(u1));

  EXPECT_EQ(rc0.finish_reason, "stop");
  EXPECT_EQ(rc1.finish_reason, "stop");
  VerifyCityReportJson(rc0.content);
  VerifyCityReportJson(rc1.content);
  EXPECT_TRUE(IsUnconstrainedFixtureOutput(ru0.content)) << ru0.content;
  EXPECT_TRUE(IsUnconstrainedFixtureOutput(ru1.content)) << ru1.content;

  // Follow-up unconstrained request verifies dirty-slot header cleanup.
  const auto after =
      ParseNonStreamingCompletion(Read(Send(unconstrained_req)));
  EXPECT_TRUE(IsUnconstrainedFixtureOutput(after.content)) << after.content;
}

TEST_F(StrictToolsServiceTest, ComposableContextStrictToolsAndAllMetrics) {
  Start(64);

  // 1. POST /v1/contexts with strict: true tools -> prefill-only MUST NOT
  // compile/run grammar.
  const std::string ctx_req =
      std::string(R"({"model":")") + kModelName +
      R"(","id":"strict_ctx","tools":)" + kStrictWeatherAndLookupTools +
      R"(,"messages":[{"role":"system","content":"You are a helpful assistant."}]})";
  const std::string ctx_resp = Read(Send(ctx_req, "", "/v1/contexts", "POST"));
  ASSERT_EQ(ctx_resp.find("HTTP/1.1 201 Created"), 0u) << ctx_resp;

  {
    const std::string metrics = ScrapeMetrics();
    uint64_t g_req = UINT64_MAX, g_steps = UINT64_MAX, ctx_active = UINT64_MAX,
             bp = UINT64_MAX;
    ASSERT_TRUE(ParseMetricValue(metrics,
                                 "loom_serve_model_grammar_requests_total",
                                 kModelName, &g_req))
        << metrics;
    ASSERT_TRUE(ParseMetricValue(metrics,
                                 "loom_serve_model_grammar_steps_total",
                                 kModelName, &g_steps))
        << metrics;
    ASSERT_TRUE(ParseMetricValue(metrics, "loom_serve_model_contexts_active",
                                 kModelName, &ctx_active))
        << metrics;
    ASSERT_TRUE(ParseMetricValue(metrics,
                                 "loom_serve_model_cache_breakpoints_total",
                                 kModelName, &bp))
        << metrics;
    EXPECT_EQ(g_req, 0u);
    EXPECT_EQ(g_steps, 0u);
    EXPECT_EQ(ctx_active, 1u);
    EXPECT_EQ(bp, 0u);
  }

  // 2. /v1/chat/completions referencing "strict_ctx" (omitting "tools"!) with
  // tool_choice:"required".
  {
    const std::string chat_req =
        std::string(R"({"model":")") + kModelName +
        R"(","context":"strict_ctx","stream":false,"max_tokens":96,)"
        R"("enable_thinking":false,"tool_choice":"required",)"
        R"("messages":[{"role":"user","content":"weather in Rome"}]})";
    const auto parsed = ParseNonStreamingCompletion(Read(Send(chat_req)));
    EXPECT_EQ(parsed.finish_reason, "tool_calls");
    EXPECT_GT(parsed.cached_tokens, 0u);
    ASSERT_EQ(parsed.tool_calls.size(), 1u);
    IREE_EXPECT_OK(ValidateJson(iree_make_string_view(
        parsed.tool_calls[0].arguments.data(),
        parsed.tool_calls[0].arguments.size())));
  }

  // 3. /v1/chat/completions referencing "strict_ctx" omitting BOTH "tools" and
  // "tool_choice" (defaults to "auto" and inherits strict: true tool!).
  {
    const std::string chat_req =
        std::string(R"({"model":")") + kModelName +
        R"(","context":"strict_ctx","stream":false,"max_tokens":96,)"
        R"("enable_thinking":false,)"
        R"("messages":[{"role":"user","content":"auto with context"}]})";
    const auto parsed = ParseNonStreamingCompletion(Read(Send(chat_req)));
    EXPECT_EQ(parsed.finish_reason, "tool_calls");
    EXPECT_EQ(parsed.content, "hello");
    EXPECT_GT(parsed.cached_tokens, 0u);
    ASSERT_EQ(parsed.tool_calls.size(), 1u);
  }

  // 4. Request with explicit cache_control breakpoint increments
  // cache_breakpoints_total.
  {
    const std::string bp_req =
        std::string(R"({"model":")") + kModelName +
        R"(","stream":false,"max_tokens":4,"enable_thinking":false,)"
        R"("messages":[)"
        R"({"role":"system","content":"Long reusable system prefix for cache breakpoint.",)"
        R"("cache_control":{"type":"ephemeral"}},)"
        R"({"role":"user","content":"hi"}]})";
    const std::string bp_resp = Read(Send(bp_req));
    EXPECT_EQ(bp_resp.find("HTTP/1.1 200 "), 0u) << bp_resp;
  }

  // 5. Delete context and verify ALL 4 Prometheus metrics (HELP, TYPE, values).
  const std::string del_resp =
      Read(Send("", "", "/v1/contexts/strict_ctx", "DELETE"));
  ASSERT_EQ(del_resp.find("HTTP/1.1 200 "), 0u) << del_resp;

  const std::string metrics = ScrapeMetrics();
  EXPECT_NE(metrics.find("# TYPE loom_serve_model_grammar_requests_total counter"),
            std::string::npos)
      << metrics;
  EXPECT_NE(metrics.find("# TYPE loom_serve_model_grammar_steps_total counter"),
            std::string::npos)
      << metrics;
  EXPECT_NE(metrics.find("# TYPE loom_serve_model_contexts_active gauge"),
            std::string::npos)
      << metrics;
  EXPECT_NE(
      metrics.find("# TYPE loom_serve_model_cache_breakpoints_total counter"),
      std::string::npos)
      << metrics;

  uint64_t g_req = 0, g_steps = 0, ctx_active = 99, bp = 0;
  ASSERT_TRUE(ParseMetricValue(metrics,
                               "loom_serve_model_grammar_requests_total",
                               kModelName, &g_req))
      << metrics;
  ASSERT_TRUE(ParseMetricValue(metrics,
                               "loom_serve_model_grammar_steps_total",
                               kModelName, &g_steps))
      << metrics;
  ASSERT_TRUE(ParseMetricValue(metrics, "loom_serve_model_contexts_active",
                               kModelName, &ctx_active))
      << metrics;
  ASSERT_TRUE(ParseMetricValue(metrics,
                               "loom_serve_model_cache_breakpoints_total",
                               kModelName, &bp))
      << metrics;
  EXPECT_EQ(g_req, 2u);
  EXPECT_GT(g_steps, 0u);
  EXPECT_EQ(ctx_active, 0u);
  EXPECT_GE(bp, 1u);
}

TEST_F(StrictToolsServiceTest, NegativeHttp400ValidationCases) {
  Start(64);

  const std::vector<std::pair<std::string, std::string>> bad_cases = {
      {"invalid_json_schema",
       std::string(R"({"model":")") + kModelName +
           R"(","stream":false,"response_format":{"type":"json_schema",)"
           R"("json_schema":{"name":"bad","schema":{"type":"bogus"}}},)"
           R"("messages":[{"role":"user","content":"x"}]})"},
      {"conflict_json_object_and_required_tool",
       std::string(R"({"model":")") + kModelName +
           R"(","stream":false,"response_format":{"type":"json_object"},)"
           R"("tool_choice":"required","tools":)" +
           kStrictWeatherAndLookupTools +
           R"(,"messages":[{"role":"user","content":"x"}]})"},
      {"conflict_json_schema_and_named_tool",
       std::string(R"({"model":")") + kModelName +
           R"(","stream":false,"response_format":)" +
           kRichJsonSchemaResponseFormat +
           R"(,"tool_choice":{"type":"function","function":{"name":"lookup"}},)"
           R"("tools":)" +
           kStrictWeatherAndLookupTools +
           R"(,"messages":[{"role":"user","content":"x"}]})"},
      {"unknown_named_tool_choice",
       std::string(R"({"model":")") + kModelName +
           R"(","stream":false,)"
           R"("tool_choice":{"type":"function","function":{"name":"nonexistent"}},)"
           R"("tools":)" +
           kStrictWeatherAndLookupTools +
           R"(,"messages":[{"role":"user","content":"x"}]})"},
      {"required_tool_choice_without_tools",
       std::string(R"({"model":")") + kModelName +
           R"(","stream":false,"tool_choice":"required",)"
           R"("messages":[{"role":"user","content":"x"}]})"},
      {"malformed_strict_flag",
       std::string(R"({"model":")") + kModelName +
           R"(","stream":false,"tools":[{"type":"function","function":)"
           R"({"name":"w","strict":"yes","parameters":{"type":"object"}}}],)"
           R"("messages":[{"role":"user","content":"x"}]})"},
      {"malformed_parallel_tool_calls",
       std::string(R"({"model":")") + kModelName +
           R"(","stream":false,"parallel_tool_calls":"yes",)"
           R"("messages":[{"role":"user","content":"x"}]})"},
  };

  for (const auto& [name, body] : bad_cases) {
    SCOPED_TRACE(name);
    const std::string resp = Read(Send(body));
    EXPECT_EQ(resp.find("HTTP/1.1 400 "), 0u) << resp;
  }

  // Service stays healthy and serves valid requests after all 400s.
  const std::string ok_req =
      std::string(R"({"model":")") + kModelName +
      R"(","stream":false,"max_tokens":64,"enable_thinking":false,)"
      R"("response_format":{"type":"json_object"},)"
      R"("messages":[{"role":"user","content":"ok"}]})";
  const auto parsed = ParseNonStreamingCompletion(Read(Send(ok_req)));
  EXPECT_EQ(parsed.finish_reason, "stop");
  IREE_EXPECT_OK(ValidateJson(
      iree_make_string_view(parsed.content.data(), parsed.content.size())));
}

}  // namespace
