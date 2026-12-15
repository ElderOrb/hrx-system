// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_CONTEXT_REGISTRY_H_
#define LOOM_SERVE_SERVICE_TEXT_CONTEXT_REGISTRY_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Maximum number of named composable contexts retained per text service.
#define LOOM_SERVE_TEXT_MAX_CONTEXTS 64

// Maximum number of context IDs composed in a single chat request.
#define LOOM_SERVE_TEXT_MAX_COMPOSE_CONTEXTS 8

// One immutable named composable context entry owned by a text service.
// Every entry stores its own flattened self-contained messages_json and
// tools_json so deleting a parent never invalidates children.
typedef struct loom_serve_text_context_entry_t {
  char id[65];
  char parent[65];
  int64_t created_unix_seconds;
  iree_host_size_t token_count;
  bool persisted;
  char* messages_json;
  iree_host_size_t messages_json_size;
  char* tools_json;
  iree_host_size_t tools_json_size;
  bool has_enable_thinking;
  bool enable_thinking;
} loom_serve_text_context_entry_t;

// Parameters for inserting a validated context into the registry.
typedef struct loom_serve_text_context_insert_t {
  iree_string_view_t id;
  iree_string_view_t parent;
  int64_t created_unix_seconds;
  iree_host_size_t token_count;
  bool persisted;
  iree_string_view_t messages_json;
  iree_string_view_t tools_json;
  bool has_enable_thinking;
  bool enable_thinking;
} loom_serve_text_context_insert_t;

// Owned metadata for an in-flight prefill-only POST /v1/contexts request.
typedef struct loom_serve_text_context_create_t {
  char id[65];
  char parent[65];
  char* messages_json;
  iree_host_size_t messages_json_size;
  char* tools_json;
  iree_host_size_t tools_json_size;
  bool has_enable_thinking;
  bool enable_thinking;
  bool persisted;
} loom_serve_text_context_create_t;

// Bounded host registry of named composable contexts.
typedef struct loom_serve_text_context_registry_t {
  iree_allocator_t host_allocator;
  loom_serve_text_context_entry_t* entries;
  iree_host_size_t capacity;
  iree_host_size_t count;
} loom_serve_text_context_registry_t;

// Returns true iff |id| has length in [1, 64] and only ASCII [A-Za-z0-9_.-].
bool loom_serve_text_context_id_valid(iree_string_view_t id);

// Frees a heap-allocated context creation payload and its owned JSON buffers.
// Accepts NULL.
void loom_serve_text_context_create_free(
    iree_allocator_t host_allocator,
    loom_serve_text_context_create_t* create);

// Allocates entry storage for |capacity| contexts (zero disables).
iree_status_t loom_serve_text_context_registry_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_context_registry_t* out_registry);

// Releases all entries while retaining capacity for reuse.
void loom_serve_text_context_registry_reset(
    loom_serve_text_context_registry_t* registry);

// Releases all entries and entry storage. Accepts zero/partial state.
void loom_serve_text_context_registry_deinitialize(
    loom_serve_text_context_registry_t* registry);

// Finds an entry by exact ID, or returns NULL.
const loom_serve_text_context_entry_t* loom_serve_text_context_registry_find(
    const loom_serve_text_context_registry_t* registry, iree_string_view_t id);

// Inserts a new immutable entry. Rejects invalid fields with INVALID_ARGUMENT,
// duplicate IDs with ALREADY_EXISTS (HTTP 409), and a full registry with
// RESOURCE_EXHAUSTED (HTTP 503).
iree_status_t loom_serve_text_context_registry_insert(
    loom_serve_text_context_registry_t* registry,
    const loom_serve_text_context_insert_t* params);

// Removes an entry by ID, leaving any child contexts intact. Returns NOT_FOUND
// (HTTP 404) if absent.
iree_status_t loom_serve_text_context_registry_remove(
    loom_serve_text_context_registry_t* registry, iree_string_view_t id);

// Composes messages and tools from |context_count| registered context IDs
// followed by optional |extra_messages_json| and optional |extra_tools_json|.
// When |inject_breakpoints| is true, injects "cache_control":{"type":"ephemeral"}
// on the final message object of each referenced context layer so evicted
// boundaries automatically re-pin.
// Tools policy: if |has_extra_tools| is true (even if empty "[]"), uses
// |extra_tools_json|; otherwise inherits the last non-empty tools_json among
// the referenced contexts (empty if none).
// Enable-thinking policy: if |has_extra_enable_thinking| is true, uses
// |extra_enable_thinking|; otherwise inherits from the last context that set it.
iree_status_t loom_serve_text_context_registry_compose_messages_and_tools(
    const loom_serve_text_context_registry_t* registry,
    const iree_string_view_t* context_ids, iree_host_size_t context_count,
    iree_string_view_t extra_messages_json, bool has_extra_tools,
    iree_string_view_t extra_tools_json, bool has_extra_enable_thinking,
    bool extra_enable_thinking, bool inject_breakpoints,
    iree_string_builder_t* out_messages_json,
    iree_string_builder_t* out_tools_json,
    bool* out_has_enable_thinking, bool* out_enable_thinking);

// Composes a /v1/chat/completions JSON body by splicing messages from
// |context_ids[0..context_count)| ahead of |original_chat_body|'s messages,
// injecting ephemeral cache_control at each context layer boundary, inheriting
// tools and enable_thinking when omitted/null in |original_chat_body|,
// stripping top-level "context"/"contexts", and preserving all other top-level
// fields byte-for-byte.
// Allocates a NUL-terminated buffer via |host_allocator|.
iree_status_t loom_serve_text_context_registry_compose_chat_body(
    const loom_serve_text_context_registry_t* registry,
    const iree_string_view_t* context_ids, iree_host_size_t context_count,
    iree_string_view_t original_chat_body, iree_allocator_t host_allocator,
    char** out_composed_body, iree_host_size_t* out_composed_body_size);

// Resolves optional context selectors for a POST /v1/chat/completions request
// from optional |header_context| (X-Loom-Context, with |has_header_context|
// distinguishing an empty header from an absent header) and
// |original_chat_body|.
//
// ZERO OVERHEAD FAST PATH: when no X-Loom-Context header is present and no
// top-level "context"/"contexts" field is present, sets *out_composed_body =
// NULL and *out_composed_body_size = 0 with zero heap allocations and zero
// copying.
//
// Rejects conflicts, malformed/empty selectors, or > MAX_COMPOSE_CONTEXTS with
// INVALID_ARGUMENT (HTTP 400), and missing context IDs with NOT_FOUND
// (HTTP 404).
iree_status_t loom_serve_text_context_registry_maybe_compose_chat_request(
    const loom_serve_text_context_registry_t* registry,
    bool has_header_context, iree_string_view_t header_context,
    iree_string_view_t original_chat_body, iree_allocator_t host_allocator,
    char** out_composed_body, iree_host_size_t* out_composed_body_size);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_CONTEXT_REGISTRY_H_
