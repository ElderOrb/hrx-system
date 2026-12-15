// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_GRAMMAR_REQUEST_H_
#define LOOM_SERVE_SERVICE_TEXT_GRAMMAR_REQUEST_H_

#include <stdint.h>

#include "iree/base/api.h"
#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/grammar.h"

#ifdef __cplusplus
extern "C" {
#endif

// Validates structured-output and strict-tool request fields (`tool_choice`,
// `parallel_tool_calls`, `response_format`, and `tools[].function.strict`) for
// a model supporting device logit masks and compiles the request's grammar
// program + initial state when constrained decoding is active.
//
// On unconstrained requests (`response_format` absent or `"text"`, and either
// `tool_choice` `"none"` or `"auto"`/absent with zero `strict: true` tools),
// returns OK with `*out_program == NULL` and `*out_state == NULL` so the
// request runs on the zero-overhead unconstrained fast path.
//
// Returns IREE_STATUS_INVALID_ARGUMENT (HTTP 400) for malformed fields,
// invalid JSON Schemas, unknown named `tool_choice`, `tool_choice: "required"`
// with zero tools, or conflicting JSON `response_format` + forced `tool_choice`.
iree_status_t loom_serve_text_grammar_request_compile(
    const loom_serve_text_chat_t* chat, uint64_t format_flags,
    iree_allocator_t host_allocator,
    loom_serve_text_grammar_program_t** out_program,
    loom_serve_text_grammar_state_t** out_state);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_GRAMMAR_REQUEST_H_
