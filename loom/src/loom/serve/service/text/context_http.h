// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_CONTEXT_HTTP_H_
#define LOOM_SERVE_SERVICE_TEXT_CONTEXT_HTTP_H_

#include "loom/serve/service/text/context_registry.h"
#include "loom/serve/service/text/telemetry.h"
#include "loom/serve/transport/http/server.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_serve_text_context_action_e {
  LOOM_SERVE_TEXT_CONTEXT_ACTION_CREATE = 0,
  LOOM_SERVE_TEXT_CONTEXT_ACTION_LIST = 1,
  LOOM_SERVE_TEXT_CONTEXT_ACTION_GET = 2,
  LOOM_SERVE_TEXT_CONTEXT_ACTION_DELETE = 3,
} loom_serve_text_context_action_t;

// Parsed route, method, and optional path ID borrowing |request|.
typedef struct loom_serve_text_context_route_t {
  loom_serve_text_context_action_t action;
  iree_string_view_t id;
} loom_serve_text_context_route_t;

// Parsed POST /v1/contexts body fields.
typedef struct loom_serve_text_context_create_request_t {
  char id[65];
  bool id_generated;
  char parent[65];
  iree_string_view_t messages_json;
  bool has_tools;
  iree_string_view_t tools_json;
  bool has_enable_thinking;
  bool enable_thinking;
} loom_serve_text_context_create_request_t;

// Parses method, target path, and empty-body constraints for /v1/contexts and
// /v1/contexts/{id}.
iree_status_t loom_serve_text_context_http_parse_route(
    const loom_serve_http_request_t* request,
    loom_serve_text_context_route_t* out_route);

// Parses and validates a POST /v1/contexts JSON body against |model_name|.
// Auto-generates id "ctx-<serial>" when id is omitted or null.
iree_status_t loom_serve_text_context_http_parse_create(
    iree_string_view_t body, iree_string_view_t model_name, uint64_t serial,
    iree_allocator_t host_allocator,
    loom_serve_text_context_create_request_t* out_request);

// Builds owned creation metadata and a synthetic prefill-only chat JSON body
// from a parsed create request and optional parent in |registry|.
// Returns NOT_FOUND if parent is absent, INVALID_ARGUMENT on malformed JSON.
iree_status_t loom_serve_text_context_http_prepare_create(
    const loom_serve_text_context_registry_t* registry,
    const loom_serve_text_context_create_request_t* request,
    iree_string_view_t model_name, iree_allocator_t host_allocator,
    loom_serve_text_context_create_t** out_create, char** out_prefill_body,
    iree_host_size_t* out_prefill_body_size);

// Formats HTTP response payloads (including HTTP/1.1 status line and headers).
iree_status_t loom_serve_text_context_http_format_entry(
    iree_string_view_t model_name, const loom_serve_text_context_entry_t* entry,
    iree_string_builder_t* output);
iree_status_t loom_serve_text_context_http_format_list(
    iree_string_view_t model_name,
    const loom_serve_text_context_registry_t* registry,
    iree_string_builder_t* output);
iree_status_t loom_serve_text_context_http_format_deleted(
    iree_string_view_t id, iree_string_builder_t* output);

// Synchronously handles GET /v1/contexts, GET /v1/contexts/{id}, and
// DELETE /v1/contexts/{id}, consuming the connection claim and receipt.
iree_status_t loom_serve_text_context_http_handle_sync(
    loom_serve_text_context_registry_t* registry, iree_string_view_t model_name,
    const loom_serve_text_context_route_t* route,
    loom_serve_http_connection_t* connection,
    loom_serve_text_telemetry_t* telemetry, loom_serve_text_receipt_t receipt,
    iree_allocator_t host_allocator);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_CONTEXT_HTTP_H_
