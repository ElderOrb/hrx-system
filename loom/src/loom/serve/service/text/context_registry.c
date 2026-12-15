// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/context_registry.h"

#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"

bool loom_serve_text_context_id_valid(iree_string_view_t id) {
  if (!id.size || id.size > 64) {
    return false;
  }
  for (iree_host_size_t i = 0; i < id.size; ++i) {
    const char c = id.data[i];
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
          (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.')) {
      return false;
    }
  }
  return true;
}

void loom_serve_text_context_create_free(
    iree_allocator_t host_allocator,
    loom_serve_text_context_create_t* create) {
  if (!create) {
    return;
  }
  iree_allocator_free(host_allocator, create->messages_json);
  iree_allocator_free(host_allocator, create->tools_json);
  iree_allocator_free(host_allocator, create);
}

static iree_status_t loom_serve_text_context_clone_string(
    iree_allocator_t host_allocator, iree_string_view_t value, char** out_data,
    iree_host_size_t* out_size) {
  *out_data = NULL;
  *out_size = 0;
  if (!value.size) {
    return iree_ok_status();
  }
  if (value.size == IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "context JSON size overflow");
  }
  char* copy = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, value.size + 1, (void**)&copy));
  memcpy(copy, value.data, value.size);
  copy[value.size] = '\0';
  *out_data = copy;
  *out_size = value.size;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_context_count_objects_visit(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  (void)index;
  (void)value;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "context array elements must be JSON objects");
  }
  iree_host_size_t* count = (iree_host_size_t*)user_data;
  ++(*count);
  return iree_ok_status();
}

static iree_status_t loom_serve_text_context_validate_object_array(
    iree_string_view_t array_json, bool require_nonempty,
    iree_host_size_t* out_count) {
  if (out_count) {
    *out_count = 0;
  }
  if (!iree_unicode_utf8_validate(array_json)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "context JSON must be valid UTF-8");
  }
  iree_string_view_t cursor = array_json;
  iree_string_view_t array;
  IREE_RETURN_IF_ERROR(iree_json_consume_array(&cursor, &array));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  if (cursor.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing JSON after context array");
  }
  iree_host_size_t count = 0;
  IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
      array, loom_serve_text_context_count_objects_visit, &count));
  if (require_nonempty && !count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "context messages array must not be empty");
  }
  if (out_count) {
    *out_count = count;
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_context_registry_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_context_registry_t* out_registry) {
  *out_registry = (loom_serve_text_context_registry_t){
      .host_allocator = host_allocator,
      .capacity = capacity,
  };
  if (!capacity) {
    return iree_ok_status();
  }
  return iree_allocator_malloc_array(host_allocator, capacity,
                                     sizeof(*out_registry->entries),
                                     (void**)&out_registry->entries);
}

void loom_serve_text_context_registry_reset(
    loom_serve_text_context_registry_t* registry) {
  if (!registry || !registry->entries) {
    return;
  }
  for (iree_host_size_t i = 0; i < registry->count; ++i) {
    iree_allocator_free(registry->host_allocator,
                        registry->entries[i].messages_json);
    iree_allocator_free(registry->host_allocator,
                        registry->entries[i].tools_json);
    memset(&registry->entries[i], 0, sizeof(registry->entries[i]));
  }
  registry->count = 0;
}

void loom_serve_text_context_registry_deinitialize(
    loom_serve_text_context_registry_t* registry) {
  if (!registry) {
    return;
  }
  loom_serve_text_context_registry_reset(registry);
  iree_allocator_free(registry->host_allocator, registry->entries);
  memset(registry, 0, sizeof(*registry));
}

const loom_serve_text_context_entry_t* loom_serve_text_context_registry_find(
    const loom_serve_text_context_registry_t* registry, iree_string_view_t id) {
  if (!registry || !registry->entries || !id.size) {
    return NULL;
  }
  for (iree_host_size_t i = 0; i < registry->count; ++i) {
    if (iree_string_view_equal(
            id, iree_make_cstring_view(registry->entries[i].id))) {
      return &registry->entries[i];
    }
  }
  return NULL;
}

iree_status_t loom_serve_text_context_registry_insert(
    loom_serve_text_context_registry_t* registry,
    const loom_serve_text_context_insert_t* params) {
  if (!registry || !params) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "context insert requires valid arguments");
  }
  if (!loom_serve_text_context_id_valid(params->id)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "context id must be 1..64 ASCII identifier characters");
  }
  if (params->parent.size &&
      !loom_serve_text_context_id_valid(params->parent)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "context parent must be 1..64 ASCII identifier characters");
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_context_validate_object_array(
      params->messages_json, /*require_nonempty=*/true, NULL));
  if (params->tools_json.size) {
    IREE_RETURN_IF_ERROR(loom_serve_text_context_validate_object_array(
        params->tools_json, /*require_nonempty=*/false, NULL));
  }
  if (loom_serve_text_context_registry_find(registry, params->id)) {
    return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                            "context '%.*s' already exists",
                            (int)params->id.size, params->id.data);
  }
  if (registry->count >= registry->capacity) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "context registry is full (limit %zu)",
                            registry->capacity);
  }
  char* messages_copy = NULL;
  iree_host_size_t messages_size = 0;
  IREE_RETURN_IF_ERROR(loom_serve_text_context_clone_string(
      registry->host_allocator, params->messages_json, &messages_copy,
      &messages_size));
  char* tools_copy = NULL;
  iree_host_size_t tools_size = 0;
  if (params->tools_json.size) {
    iree_status_t status = loom_serve_text_context_clone_string(
        registry->host_allocator, params->tools_json, &tools_copy, &tools_size);
    if (!iree_status_is_ok(status)) {
      iree_allocator_free(registry->host_allocator, messages_copy);
      return status;
    }
  }
  loom_serve_text_context_entry_t* slot = &registry->entries[registry->count++];
  memset(slot, 0, sizeof(*slot));
  memcpy(slot->id, params->id.data, params->id.size);
  slot->id[params->id.size] = '\0';
  if (params->parent.size) {
    memcpy(slot->parent, params->parent.data, params->parent.size);
    slot->parent[params->parent.size] = '\0';
  }
  slot->created_unix_seconds = params->created_unix_seconds;
  slot->token_count = params->token_count;
  slot->persisted = params->persisted;
  slot->messages_json = messages_copy;
  slot->messages_json_size = messages_size;
  slot->tools_json = tools_copy;
  slot->tools_json_size = tools_size;
  slot->has_enable_thinking = params->has_enable_thinking;
  slot->enable_thinking = params->enable_thinking;
  return iree_ok_status();
}

iree_status_t loom_serve_text_context_registry_remove(
    loom_serve_text_context_registry_t* registry, iree_string_view_t id) {
  if (!registry || !registry->entries || !id.size) {
    return iree_make_status(IREE_STATUS_NOT_FOUND, "context not found");
  }
  for (iree_host_size_t i = 0; i < registry->count; ++i) {
    if (iree_string_view_equal(
            id, iree_make_cstring_view(registry->entries[i].id))) {
      iree_allocator_free(registry->host_allocator,
                          registry->entries[i].messages_json);
      iree_allocator_free(registry->host_allocator,
                          registry->entries[i].tools_json);
      const iree_host_size_t tail = registry->count - i - 1;
      if (tail) {
        memmove(&registry->entries[i], &registry->entries[i + 1],
                tail * sizeof(*registry->entries));
      }
      --registry->count;
      memset(&registry->entries[registry->count], 0,
             sizeof(registry->entries[registry->count]));
      return iree_ok_status();
    }
  }
  return iree_make_status(IREE_STATUS_NOT_FOUND, "context '%.*s' not found",
                          (int)id.size, id.data);
}

static iree_status_t loom_serve_text_context_append_raw_value(
    iree_string_builder_t* out, iree_json_value_type_t type,
    iree_string_view_t value) {
  if (type == IREE_JSON_VALUE_TYPE_STRING) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(out, "\""));
    IREE_RETURN_IF_ERROR(iree_string_builder_append_string(out, value));
    return iree_string_builder_append_cstring(out, "\"");
  }
  return iree_string_builder_append_string(out, value);
}

typedef struct loom_serve_text_context_cc_writer_t {
  iree_string_builder_t* out;
  bool wrote_field;
} loom_serve_text_context_cc_writer_t;

static iree_status_t loom_serve_text_context_cc_visit(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_context_cc_writer_t* writer = user_data;
  if (iree_string_view_equal(key, IREE_SV("cache_control"))) {
    return iree_ok_status();
  }
  if (writer->wrote_field) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(writer->out, ","));
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(writer->out, "\""));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_string(writer->out, key));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(writer->out, "\":"));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_context_append_raw_value(writer->out, type, value));
  writer->wrote_field = true;
  return iree_ok_status();
}

// Re-emits a JSON message object verbatim while ensuring it has exactly one
// "cache_control":{"type":"ephemeral"} field (replacing any existing
// cache_control field so duplicate keys are never introduced).
static iree_status_t loom_serve_text_context_append_message_with_cache_control(
    iree_string_view_t message_object, iree_string_builder_t* out) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(out, "{"));
  loom_serve_text_context_cc_writer_t writer = {.out = out,
                                                .wrote_field = false};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      message_object, loom_serve_text_context_cc_visit, &writer));
  if (writer.wrote_field) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(out, ","));
  }
  return iree_string_builder_append_cstring(
      out, "\"cache_control\":{\"type\":\"ephemeral\"}}");
}

typedef struct loom_serve_text_context_array_append_t {
  iree_string_builder_t* out;
  iree_host_size_t total_written;
  iree_host_size_t mark_index;
  bool inject_at_mark;
} loom_serve_text_context_array_append_t;

static iree_status_t loom_serve_text_context_array_append_visit(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "context array elements must be JSON objects");
  }
  loom_serve_text_context_array_append_t* ctx = user_data;
  if (ctx->total_written > 0) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(ctx->out, ","));
  }
  if (ctx->inject_at_mark && index == ctx->mark_index) {
    IREE_RETURN_IF_ERROR(
        loom_serve_text_context_append_message_with_cache_control(value,
                                                                  ctx->out));
  } else {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_string(ctx->out, value));
  }
  ++ctx->total_written;
  return iree_ok_status();
}

iree_status_t loom_serve_text_context_registry_compose_messages_and_tools(
    const loom_serve_text_context_registry_t* registry,
    const iree_string_view_t* context_ids, iree_host_size_t context_count,
    iree_string_view_t extra_messages_json, bool has_extra_tools,
    iree_string_view_t extra_tools_json, bool has_extra_enable_thinking,
    bool extra_enable_thinking, bool inject_breakpoints,
    iree_string_builder_t* out_messages_json,
    iree_string_builder_t* out_tools_json, bool* out_has_enable_thinking,
    bool* out_enable_thinking) {
  if (!registry || !out_messages_json || !out_tools_json) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "context compose requires valid arguments");
  }
  iree_string_builder_reset(out_messages_json);
  iree_string_builder_reset(out_tools_json);
  if (out_has_enable_thinking) {
    *out_has_enable_thinking = false;
  }
  if (out_enable_thinking) {
    *out_enable_thinking = false;
  }
  if (context_count > LOOM_SERVE_TEXT_MAX_COMPOSE_CONTEXTS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "at most %d contexts may be composed",
                            LOOM_SERVE_TEXT_MAX_COMPOSE_CONTEXTS);
  }
  const loom_serve_text_context_entry_t*
      resolved[LOOM_SERVE_TEXT_MAX_COMPOSE_CONTEXTS];
  for (iree_host_size_t i = 0; i < context_count; ++i) {
    if (!loom_serve_text_context_id_valid(context_ids[i])) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "context id must be 1..64 ASCII identifier characters");
    }
    resolved[i] =
        loom_serve_text_context_registry_find(registry, context_ids[i]);
    if (!resolved[i]) {
      return iree_make_status(IREE_STATUS_NOT_FOUND, "context '%.*s' not found",
                              (int)context_ids[i].size, context_ids[i].data);
    }
  }
  if (extra_messages_json.size) {
    IREE_RETURN_IF_ERROR(loom_serve_text_context_validate_object_array(
        extra_messages_json, /*require_nonempty=*/false, NULL));
  }
  iree_host_size_t extra_tools_count = 0;
  if (has_extra_tools) {
    IREE_RETURN_IF_ERROR(loom_serve_text_context_validate_object_array(
        extra_tools_json, /*require_nonempty=*/false, &extra_tools_count));
  }

  // Build composed messages array: [ctx0..., ctx1..., extra...].
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(out_messages_json, "["));
  loom_serve_text_context_array_append_t appender = {
      .out = out_messages_json,
      .total_written = 0,
      .mark_index = 0,
      .inject_at_mark = false,
  };
  for (iree_host_size_t i = 0; i < context_count; ++i) {
    const iree_string_view_t ctx_msgs = iree_make_string_view(
        resolved[i]->messages_json, resolved[i]->messages_json_size);
    iree_host_size_t len = 0;
    IREE_RETURN_IF_ERROR(iree_json_array_length(ctx_msgs, &len));
    appender.inject_at_mark = inject_breakpoints && len > 0;
    appender.mark_index = len > 0 ? len - 1 : 0;
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        ctx_msgs, loom_serve_text_context_array_append_visit, &appender));
  }
  if (extra_messages_json.size) {
    iree_string_view_t cursor = extra_messages_json;
    iree_string_view_t extra_array;
    IREE_RETURN_IF_ERROR(iree_json_consume_array(&cursor, &extra_array));
    appender.inject_at_mark = false;
    appender.mark_index = 0;
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        extra_array, loom_serve_text_context_array_append_visit, &appender));
  }
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(out_messages_json, "]"));
  if (!appender.total_written) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "composed messages array must not be empty");
  }

  // Resolve tools: explicit child/request tools overrides context tools;
  // otherwise inherit the last non-empty context tools_json.
  if (has_extra_tools) {
    if (extra_tools_count > 0) {
      iree_string_view_t cursor = extra_tools_json;
      iree_string_view_t tools_array;
      IREE_RETURN_IF_ERROR(iree_json_consume_array(&cursor, &tools_array));
      IREE_RETURN_IF_ERROR(
          iree_string_builder_append_cstring(out_tools_json, "["));
      loom_serve_text_context_array_append_t tools_appender = {
          .out = out_tools_json,
          .total_written = 0,
      };
      IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
          tools_array, loom_serve_text_context_array_append_visit,
          &tools_appender));
      IREE_RETURN_IF_ERROR(
          iree_string_builder_append_cstring(out_tools_json, "]"));
    }
  } else {
    for (iree_host_size_t i = context_count; i > 0; --i) {
      const loom_serve_text_context_entry_t* entry = resolved[i - 1];
      if (entry->tools_json && entry->tools_json_size) {
        IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
            out_tools_json,
            iree_make_string_view(entry->tools_json, entry->tools_json_size)));
        break;
      }
    }
  }

  // Resolve enable_thinking inheritance.
  bool eff_has_thinking = false;
  bool eff_thinking = false;
  if (has_extra_enable_thinking) {
    eff_has_thinking = true;
    eff_thinking = extra_enable_thinking;
  } else {
    for (iree_host_size_t i = context_count; i > 0; --i) {
      if (resolved[i - 1]->has_enable_thinking) {
        eff_has_thinking = true;
        eff_thinking = resolved[i - 1]->enable_thinking;
        break;
      }
    }
  }
  if (out_has_enable_thinking) {
    *out_has_enable_thinking = eff_has_thinking;
  }
  if (out_enable_thinking) {
    *out_enable_thinking = eff_thinking;
  }
  return iree_ok_status();
}

typedef struct loom_serve_text_context_chat_scan_t {
  bool saw_messages;
  iree_string_view_t messages;
  bool saw_tools;
  iree_json_value_type_t tools_type;
  iree_string_view_t tools;
  bool saw_enable_thinking;
  iree_json_value_type_t enable_thinking_type;
  bool saw_context;
  bool saw_contexts;
} loom_serve_text_context_chat_scan_t;

static iree_status_t loom_serve_text_context_chat_scan_visit(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_context_chat_scan_t* scan = user_data;
  if (iree_string_view_equal(key, IREE_SV("messages"))) {
    if (scan->saw_messages) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate chat field 'messages'");
    }
    if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "chat field 'messages' must be an array");
    }
    scan->saw_messages = true;
    scan->messages = value;
  } else if (iree_string_view_equal(key, IREE_SV("tools"))) {
    if (scan->saw_tools) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate chat field 'tools'");
    }
    if (type != IREE_JSON_VALUE_TYPE_ARRAY &&
        type != IREE_JSON_VALUE_TYPE_NULL) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "chat field 'tools' must be an array or null");
    }
    scan->saw_tools = true;
    scan->tools_type = type;
    scan->tools = value;
  } else if (iree_string_view_equal(key, IREE_SV("enable_thinking"))) {
    if (scan->saw_enable_thinking) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate chat field 'enable_thinking'");
    }
    if (type != IREE_JSON_VALUE_TYPE_TRUE &&
        type != IREE_JSON_VALUE_TYPE_FALSE &&
        type != IREE_JSON_VALUE_TYPE_NULL) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "chat field 'enable_thinking' must be a boolean or null");
    }
    scan->saw_enable_thinking = true;
    scan->enable_thinking_type = type;
  } else if (iree_string_view_equal(key, IREE_SV("context"))) {
    if (scan->saw_context) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate chat field 'context'");
    }
    scan->saw_context = true;
  } else if (iree_string_view_equal(key, IREE_SV("contexts"))) {
    if (scan->saw_contexts) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate chat field 'contexts'");
    }
    scan->saw_contexts = true;
  }
  return iree_ok_status();
}

typedef struct loom_serve_text_context_chat_rewrite_t {
  iree_string_builder_t* out;
  iree_string_view_t composed_messages;
  iree_string_view_t inherited_tools;
  bool inherit_thinking;
  bool inherited_thinking_value;
  bool wrote_field;
} loom_serve_text_context_chat_rewrite_t;

static iree_status_t loom_serve_text_context_chat_rewrite_visit(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_context_chat_rewrite_t* rw = user_data;
  if (iree_string_view_equal(key, IREE_SV("context")) ||
      iree_string_view_equal(key, IREE_SV("contexts"))) {
    return iree_ok_status();
  }
  if (rw->wrote_field) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(rw->out, ","));
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(rw->out, "\""));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_string(rw->out, key));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(rw->out, "\":"));
  if (iree_string_view_equal(key, IREE_SV("messages"))) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_string(rw->out, rw->composed_messages));
  } else if (iree_string_view_equal(key, IREE_SV("tools")) &&
             type == IREE_JSON_VALUE_TYPE_NULL && rw->inherited_tools.size) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_string(rw->out, rw->inherited_tools));
  } else if (iree_string_view_equal(key, IREE_SV("enable_thinking")) &&
             type == IREE_JSON_VALUE_TYPE_NULL && rw->inherit_thinking) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
        rw->out, rw->inherited_thinking_value ? "true" : "false"));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_serve_text_context_append_raw_value(rw->out, type, value));
  }
  rw->wrote_field = true;
  return iree_ok_status();
}

iree_status_t loom_serve_text_context_registry_compose_chat_body(
    const loom_serve_text_context_registry_t* registry,
    const iree_string_view_t* context_ids, iree_host_size_t context_count,
    iree_string_view_t original_chat_body, iree_allocator_t host_allocator,
    char** out_composed_body, iree_host_size_t* out_composed_body_size) {
  *out_composed_body = NULL;
  *out_composed_body_size = 0;
  if (!registry || !context_ids || !context_count ||
      context_count > LOOM_SERVE_TEXT_MAX_COMPOSE_CONTEXTS) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "compose_chat_body requires 1..%d context identifiers",
        LOOM_SERVE_TEXT_MAX_COMPOSE_CONTEXTS);
  }
  if (!iree_unicode_utf8_validate(original_chat_body)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "chat JSON must be UTF-8");
  }
  iree_string_view_t cursor = original_chat_body;
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&cursor, &object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  if (cursor.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "trailing chat JSON");
  }
  loom_serve_text_context_chat_scan_t scan = {0};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      object, loom_serve_text_context_chat_scan_visit, &scan));
  if (!scan.saw_messages) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing chat field 'messages'");
  }
  const bool has_request_tools =
      scan.saw_tools && scan.tools_type == IREE_JSON_VALUE_TYPE_ARRAY;
  const bool has_request_thinking =
      scan.saw_enable_thinking &&
      scan.enable_thinking_type != IREE_JSON_VALUE_TYPE_NULL;
  const bool request_thinking =
      scan.enable_thinking_type == IREE_JSON_VALUE_TYPE_TRUE;

  iree_string_builder_t composed_msgs;
  iree_string_builder_t inherited_tools;
  iree_string_builder_t output;
  iree_string_builder_initialize(host_allocator, &composed_msgs);
  iree_string_builder_initialize(host_allocator, &inherited_tools);
  iree_string_builder_initialize(host_allocator, &output);

  bool eff_has_thinking = false;
  bool eff_thinking = false;
  iree_status_t status =
      loom_serve_text_context_registry_compose_messages_and_tools(
          registry, context_ids, context_count, scan.messages,
          has_request_tools, scan.tools, has_request_thinking, request_thinking,
          /*inject_breakpoints=*/true, &composed_msgs, &inherited_tools,
          &eff_has_thinking, &eff_thinking);

  const iree_string_view_t tools_to_inherit =
      has_request_tools ? iree_string_view_empty()
                        : iree_string_builder_view(&inherited_tools);
  const bool inherit_thinking = !has_request_thinking && eff_has_thinking;

  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&output, "{");
  }
  loom_serve_text_context_chat_rewrite_t rw = {
      .out = &output,
      .composed_messages = iree_string_builder_view(&composed_msgs),
      .inherited_tools = tools_to_inherit,
      .inherit_thinking = inherit_thinking,
      .inherited_thinking_value = eff_thinking,
      .wrote_field = false,
  };
  if (iree_status_is_ok(status)) {
    status = iree_json_enumerate_object_typed(
        object, loom_serve_text_context_chat_rewrite_visit, &rw);
  }
  if (iree_status_is_ok(status) && !scan.saw_tools && tools_to_inherit.size) {
    if (rw.wrote_field) {
      status = iree_string_builder_append_cstring(&output, ",");
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_cstring(&output, "\"tools\":");
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_string(&output, tools_to_inherit);
    }
    rw.wrote_field = true;
  }
  if (iree_status_is_ok(status) && !scan.saw_enable_thinking &&
      inherit_thinking) {
    if (rw.wrote_field) {
      status = iree_string_builder_append_cstring(&output, ",");
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_cstring(
          &output, eff_thinking ? "\"enable_thinking\":true"
                                : "\"enable_thinking\":false");
    }
    rw.wrote_field = true;
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&output, "}");
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_context_clone_string(
        host_allocator, iree_string_builder_view(&output), out_composed_body,
        out_composed_body_size);
  }

  iree_string_builder_deinitialize(&output);
  iree_string_builder_deinitialize(&inherited_tools);
  iree_string_builder_deinitialize(&composed_msgs);
  return status;
}

// Fast substring pre-check avoiding JSON scanning on requests that do not
// mention "context" or "contexts" anywhere in the body.
static bool loom_serve_text_context_body_mentions_key(
    iree_string_view_t body) {
  static const char kNeedle[] = "\"context";
  const iree_host_size_t needle_len = sizeof(kNeedle) - 1;
  if (body.size < needle_len + 1) {
    return false;
  }
  const char* p = body.data;
  const char* end = body.data + body.size - needle_len;
  while (p < end) {
    const char* quote = (const char*)memchr(p, '"', (size_t)(end - p));
    if (!quote) {
      return false;
    }
    if (memcmp(quote, kNeedle, needle_len) == 0) {
      const char after = quote[needle_len];
      if (after == '"' ||
          (after == 's' && quote + needle_len + 1 < body.data + body.size &&
           quote[needle_len + 1] == '"')) {
        return true;
      }
    }
    p = quote + 1;
  }
  return false;
}

typedef struct loom_serve_text_context_selector_scan_t {
  bool saw_context;
  bool has_context;
  iree_string_view_t context_raw;
  bool saw_contexts;
  bool has_contexts;
  iree_string_view_t contexts_raw;
} loom_serve_text_context_selector_scan_t;

static iree_status_t loom_serve_text_context_selector_visit(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_context_selector_scan_t* scan = user_data;
  if (iree_string_view_equal(key, IREE_SV("context"))) {
    if (scan->saw_context) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate chat field 'context'");
    }
    scan->saw_context = true;
    if (type == IREE_JSON_VALUE_TYPE_NULL) {
      return iree_ok_status();
    }
    if (type != IREE_JSON_VALUE_TYPE_STRING) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "chat field 'context' must be a string or null");
    }
    scan->has_context = true;
    scan->context_raw = value;
  } else if (iree_string_view_equal(key, IREE_SV("contexts"))) {
    if (scan->saw_contexts) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate chat field 'contexts'");
    }
    scan->saw_contexts = true;
    if (type == IREE_JSON_VALUE_TYPE_NULL) {
      return iree_ok_status();
    }
    if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "chat field 'contexts' must be an array or null");
    }
    scan->has_contexts = true;
    scan->contexts_raw = value;
  }
  return iree_ok_status();
}

typedef struct loom_serve_text_context_id_list_t {
  char storage[LOOM_SERVE_TEXT_MAX_COMPOSE_CONTEXTS][65];
  iree_string_view_t views[LOOM_SERVE_TEXT_MAX_COMPOSE_CONTEXTS];
  iree_host_size_t count;
} loom_serve_text_context_id_list_t;

static iree_status_t loom_serve_text_context_decode_id(
    iree_string_view_t raw, char out_buf[65], iree_string_view_t* out_view) {
  iree_host_size_t decoded_len = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(raw, 0, NULL, &decoded_len));
  if (!decoded_len || decoded_len > 64) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "context id must be 1..64 ASCII identifier characters");
  }
  IREE_RETURN_IF_ERROR(
      iree_json_unescape_string(raw, 64, out_buf, &decoded_len));
  out_buf[decoded_len] = '\0';
  const iree_string_view_t view = iree_make_string_view(out_buf, decoded_len);
  if (!loom_serve_text_context_id_valid(view)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "context id must be 1..64 ASCII identifier characters");
  }
  *out_view = view;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_context_array_id_visit(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  (void)index;
  loom_serve_text_context_id_list_t* list = user_data;
  if (type != IREE_JSON_VALUE_TYPE_STRING) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "chat field 'contexts' elements must be strings");
  }
  if (list->count >= LOOM_SERVE_TEXT_MAX_COMPOSE_CONTEXTS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "chat field 'contexts' supports at most %d entries",
                            LOOM_SERVE_TEXT_MAX_COMPOSE_CONTEXTS);
  }
  const iree_host_size_t slot = list->count;
  IREE_RETURN_IF_ERROR(loom_serve_text_context_decode_id(
      value, list->storage[slot], &list->views[slot]));
  ++list->count;
  return iree_ok_status();
}

iree_status_t loom_serve_text_context_registry_maybe_compose_chat_request(
    const loom_serve_text_context_registry_t* registry,
    bool has_header_context, iree_string_view_t header_context,
    iree_string_view_t original_chat_body, iree_allocator_t host_allocator,
    char** out_composed_body, iree_host_size_t* out_composed_body_size) {
  *out_composed_body = NULL;
  *out_composed_body_size = 0;

  // Zero-overhead fast path when no header and no "context"/"contexts" text.
  if (!has_header_context &&
      !loom_serve_text_context_body_mentions_key(original_chat_body)) {
    return iree_ok_status();
  }
  if (has_header_context && !loom_serve_text_context_id_valid(header_context)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "X-Loom-Context must be 1..64 ASCII identifier characters");
  }
  if (!iree_unicode_utf8_validate(original_chat_body)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "chat JSON must be UTF-8");
  }
  iree_string_view_t cursor = original_chat_body;
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&cursor, &object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  if (cursor.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "trailing chat JSON");
  }
  loom_serve_text_context_selector_scan_t scan = {0};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      object, loom_serve_text_context_selector_visit, &scan));
  if (scan.has_context && scan.has_contexts) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "cannot specify both 'context' and 'contexts'");
  }
  if (has_header_context && (scan.has_context || scan.has_contexts)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "cannot specify both X-Loom-Context header and body context");
  }
  if (!has_header_context && !scan.has_context && !scan.has_contexts) {
    return iree_ok_status();
  }

  loom_serve_text_context_id_list_t ids = {0};
  if (has_header_context) {
    ids.views[0] = header_context;
    ids.count = 1;
  } else if (scan.has_context) {
    IREE_RETURN_IF_ERROR(loom_serve_text_context_decode_id(
        scan.context_raw, ids.storage[0], &ids.views[0]));
    ids.count = 1;
  } else {
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        scan.contexts_raw, loom_serve_text_context_array_id_visit, &ids));
    if (!ids.count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "chat field 'contexts' must not be empty");
    }
  }
  return loom_serve_text_context_registry_compose_chat_body(
      registry, ids.views, ids.count, original_chat_body, host_allocator,
      out_composed_body, out_composed_body_size);
}
