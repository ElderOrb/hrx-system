// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_JSON_SCHEMA_H_
#define LOOM_SERVE_SERVICE_TEXT_JSON_SCHEMA_H_

#include <stdbool.h>

#include "iree/base/api.h"
#include "loom/serve/service/text/grammar.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_serve_text_tool_choice_mode_e {
  LOOM_SERVE_TEXT_TOOL_CHOICE_AUTO = 0,
  LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED = 1,
  LOOM_SERVE_TEXT_TOOL_CHOICE_NAMED = 2,
} loom_serve_text_tool_choice_mode_t;

typedef struct loom_serve_text_tool_spec_t {
  // Decoded function name (must be non-empty).
  iree_string_view_t name;
  // Raw JSON Schema object for function parameters, or empty when absent.
  iree_string_view_t parameters_schema_json;
  // Whether strict JSON Schema enforcement was declared for this tool.
  bool strict;
} loom_serve_text_tool_spec_t;

// Compiles a grammar accepting any RFC 8259 JSON object (`{ ... }`),
// optionally preceded by Qwen thinking (`... </think>\n\n`).
iree_status_t loom_serve_text_grammar_compile_json_object(
    bool allow_thinking, iree_allocator_t host_allocator,
    loom_serve_text_grammar_program_t** out_program);

// Strictly validates |schema_json| and compiles it into an immutable grammar
// program, optionally preceded by Qwen thinking (`... </think>\n\n`).
// Returns IREE_STATUS_INVALID_ARGUMENT with a diagnostic message for invalid
// JSON, unsupported/malformed JSON Schema constructs, or schema complexity
// limits. Numeric range keywords (`minimum`, `maximum`, `exclusiveMinimum`,
// `exclusiveMaximum`) are validated for well-formed, non-contradictory values
// while emitted numbers follow RFC 8259 syntax.
iree_status_t loom_serve_text_grammar_compile_json_schema(
    iree_string_view_t schema_json, bool allow_thinking,
    iree_allocator_t host_allocator,
    loom_serve_text_grammar_program_t** out_program);

// Validates tool specifications and compiles an exact Qwen XML tool-call
// grammar matching tool_xml.c (`<tool_call>\n<function=NAME>\n<parameter=KEY>\n
// VALUE\n</parameter>\n</function>\n</tool_call>`).
// - REQUIRED requires tool_count > 0.
// - NAMED requires named_function to match an entry in tools[].
// - When |strict_all_tools| is true, every tool with a non-empty schema has its
//   parameter schema strictly enforced; otherwise only tools with strict==true
//   (and the named tool when choice_mode==NAMED) have strict schemas enforced
//   while non-strict tools still enforce valid Qwen XML framing.
iree_status_t loom_serve_text_grammar_compile_qwen_tools(
    const loom_serve_text_tool_spec_t* tools, iree_host_size_t tool_count,
    loom_serve_text_tool_choice_mode_t choice_mode,
    iree_string_view_t named_function, bool parallel_tool_calls,
    bool allow_thinking, bool strict_all_tools, iree_allocator_t host_allocator,
    loom_serve_text_grammar_program_t** out_program);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_JSON_SCHEMA_H_
