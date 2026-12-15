// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/context_http.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "loom/serve/service/text/chat_fields.h"
#include "loom/serve/service/text/http.h"
#include "loom/serve/service/text/session.h"
#include "loom/service/telemetry/record.h"
#include "loom/util/json.h"
#include "loom/util/stream.h"

static iree_status_t loom_serve_text_context_http_quote(
    iree_string_builder_t* output, iree_string_view_t value) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  return loom_json_write_escaped_string(&stream, value);
}

static iree_status_t loom_serve_text_context_http_decode_id_field(
    iree_string_view_t raw, const char* field_name, char out_buf[65]) {
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(raw, 0, NULL, &length));
  if (!length || length > 64) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "context field '%s' must be 1..64 ASCII "
                            "identifier characters",
                            field_name);
  }
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(raw, 64, out_buf, &length));
  out_buf[length] = '\0';
  const iree_string_view_t decoded = iree_make_string_view(out_buf, length);
  if (!loom_serve_text_session_name_valid(decoded) ||
      !loom_serve_text_context_id_valid(decoded)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "context field '%s' must be 1..64 ASCII "
                            "identifier characters",
                            field_name);
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_context_http_parse_route(
    const loom_serve_http_request_t* request,
    loom_serve_text_context_route_t* out_route) {
  *out_route = (loom_serve_text_context_route_t){0};
  const bool post = iree_string_view_equal(request->method, IREE_SV("POST"));
  const bool get = iree_string_view_equal(request->method, IREE_SV("GET"));
  const bool del = iree_string_view_equal(request->method, IREE_SV("DELETE"));
  if (iree_string_view_equal(request->target, IREE_SV("/v1/contexts"))) {
    if (post) {
      out_route->action = LOOM_SERVE_TEXT_CONTEXT_ACTION_CREATE;
      return iree_ok_status();
    }
    if (get) {
      if (request->body.size) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "GET /v1/contexts requires an empty body");
      }
      out_route->action = LOOM_SERVE_TEXT_CONTEXT_ACTION_LIST;
      return iree_ok_status();
    }
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "use POST or GET /v1/contexts");
  }
  iree_string_view_t id = request->target;
  if (!iree_string_view_consume_prefix(&id, IREE_SV("/v1/contexts/"))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid /v1/contexts path");
  }
  if (!id.size || !loom_serve_text_session_name_valid(id) ||
      !loom_serve_text_context_id_valid(id)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "context id must be 1..64 ASCII identifier characters");
  }
  if ((!get && !del) || request->body.size) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "use GET or DELETE /v1/contexts/ID with an empty body");
  }
  out_route->action = get ? LOOM_SERVE_TEXT_CONTEXT_ACTION_GET
                          : LOOM_SERVE_TEXT_CONTEXT_ACTION_DELETE;
  out_route->id = id;
  return iree_ok_status();
}

iree_status_t loom_serve_text_context_http_parse_create(
    iree_string_view_t body, iree_string_view_t model_name, uint64_t serial,
    iree_allocator_t host_allocator,
    loom_serve_text_context_create_request_t* out_request) {
  memset(out_request, 0, sizeof(*out_request));
  if (!iree_unicode_utf8_validate(body)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "context JSON must be UTF-8");
  }
  iree_string_view_t cursor = body;
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&cursor, &object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  if (cursor.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing context JSON");
  }
  loom_serve_text_chat_field_t fields[] = {
      {"model", LOOM_SERVE_TEXT_CHAT_STRING},
      {"id", LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_NULL},
      {"parent", LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_NULL},
      {"messages", LOOM_SERVE_TEXT_CHAT_ARRAY},
      {"tools", LOOM_SERVE_TEXT_CHAT_ARRAY | LOOM_SERVE_TEXT_CHAT_NULL},
      {"enable_thinking",
       LOOM_SERVE_TEXT_CHAT_BOOL | LOOM_SERVE_TEXT_CHAT_NULL},
  };
  IREE_RETURN_IF_ERROR(
      loom_serve_text_chat_fields_read(object, IREE_ARRAYSIZE(fields), fields,
                                       /*flags=*/0));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[0]));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[3]));

  // Validate model matches deployment name.
  iree_string_builder_t decoded_model;
  iree_string_builder_initialize(host_allocator, &decoded_model);
  char* model_buf = NULL;
  iree_host_size_t model_cap = 0;
  iree_host_size_t model_len = 0;
  iree_status_t status = iree_string_builder_reserve_for_append(
      &decoded_model, fields[0].value.size, &model_buf, &model_cap);
  if (iree_status_is_ok(status)) {
    status = iree_json_unescape_string(fields[0].value, model_cap, model_buf,
                                       &model_len);
  }
  if (iree_status_is_ok(status)) {
    iree_string_builder_commit_append(&decoded_model, model_len);
    if (!iree_string_view_equal(iree_string_builder_view(&decoded_model),
                                model_name)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "select model %.*s",
                                (int)model_name.size, model_name.data);
    }
  }
  iree_string_builder_deinitialize(&decoded_model);
  IREE_RETURN_IF_ERROR(status);

  // Decode or auto-generate id.
  if (fields[1].value.data && fields[1].type != IREE_JSON_VALUE_TYPE_NULL) {
    IREE_RETURN_IF_ERROR(loom_serve_text_context_http_decode_id_field(
        fields[1].value, "id", out_request->id));
  } else {
    snprintf(out_request->id, sizeof(out_request->id), "ctx-%" PRIu64, serial);
  }

  // Decode optional parent.
  if (fields[2].value.data && fields[2].type != IREE_JSON_VALUE_TYPE_NULL) {
    IREE_RETURN_IF_ERROR(loom_serve_text_context_http_decode_id_field(
        fields[2].value, "parent", out_request->parent));
  }

  // Require non-empty messages array.
  iree_string_view_t messages_inner =
      iree_string_view_remove_prefix(fields[3].value, 1);
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&messages_inner));
  if (iree_string_view_starts_with_char(messages_inner, ']')) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "context field 'messages' must contain at least one message");
  }
  out_request->messages_json = fields[3].value;

  if (fields[4].value.data && fields[4].type == IREE_JSON_VALUE_TYPE_ARRAY) {
    out_request->has_tools = true;
    out_request->tools_json = fields[4].value;
  }
  if (fields[5].value.data && fields[5].type != IREE_JSON_VALUE_TYPE_NULL) {
    out_request->has_enable_thinking = true;
    out_request->enable_thinking = fields[5].type == IREE_JSON_VALUE_TYPE_TRUE;
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_context_http_clone_str(
    iree_allocator_t host_allocator, iree_string_view_t src, char** out_data,
    iree_host_size_t* out_size) {
  *out_data = NULL;
  *out_size = 0;
  if (!src.size) {
    return iree_ok_status();
  }
  char* copy = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, src.size + 1, (void**)&copy));
  memcpy(copy, src.data, src.size);
  copy[src.size] = '\0';
  *out_data = copy;
  *out_size = src.size;
  return iree_ok_status();
}

iree_status_t loom_serve_text_context_http_prepare_create(
    const loom_serve_text_context_registry_t* registry,
    const loom_serve_text_context_create_request_t* request,
    iree_string_view_t model_name, iree_allocator_t host_allocator,
    loom_serve_text_context_create_t** out_create, char** out_prefill_body,
    iree_host_size_t* out_prefill_body_size) {
  *out_create = NULL;
  *out_prefill_body = NULL;
  *out_prefill_body_size = 0;

  const iree_string_view_t parent_view =
      iree_make_cstring_view(request->parent);
  const iree_host_size_t parent_count = parent_view.size ? 1 : 0;

  iree_string_builder_t composed_msgs;
  iree_string_builder_t composed_tools;
  iree_string_builder_t prefill_body;
  iree_string_builder_initialize(host_allocator, &composed_msgs);
  iree_string_builder_initialize(host_allocator, &composed_tools);
  iree_string_builder_initialize(host_allocator, &prefill_body);

  bool eff_has_thinking = false;
  bool eff_thinking = false;
  iree_status_t status =
      loom_serve_text_context_registry_compose_messages_and_tools(
          registry, parent_count ? &parent_view : NULL, parent_count,
          request->messages_json, request->has_tools, request->tools_json,
          request->has_enable_thinking, request->enable_thinking,
          /*inject_breakpoints=*/false, &composed_msgs, &composed_tools,
          &eff_has_thinking, &eff_thinking);

  // Build synthetic prefill-only chat JSON body.
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&prefill_body, "{\"model\":");
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_context_http_quote(&prefill_body, model_name);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&prefill_body, ",\"messages\":");
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        &prefill_body, iree_string_builder_view(&composed_msgs));
  }
  if (iree_status_is_ok(status) && iree_string_builder_size(&composed_tools)) {
    status = iree_string_builder_append_cstring(&prefill_body, ",\"tools\":");
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_string(
          &prefill_body, iree_string_builder_view(&composed_tools));
    }
  }
  if (iree_status_is_ok(status) && eff_has_thinking) {
    status = iree_string_builder_append_cstring(
        &prefill_body, eff_thinking ? ",\"enable_thinking\":true"
                                    : ",\"enable_thinking\":false");
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&prefill_body, "}");
  }

  loom_serve_text_context_create_t* create = NULL;
  char* body_copy = NULL;
  iree_host_size_t body_copy_size = 0;
  if (iree_status_is_ok(status)) {
    status =
        iree_allocator_malloc(host_allocator, sizeof(*create), (void**)&create);
  }
  if (iree_status_is_ok(status)) {
    memset(create, 0, sizeof(*create));
    memcpy(create->id, request->id, sizeof(create->id));
    memcpy(create->parent, request->parent, sizeof(create->parent));
    create->has_enable_thinking = eff_has_thinking;
    create->enable_thinking = eff_thinking;
    status = loom_serve_text_context_http_clone_str(
        host_allocator, iree_string_builder_view(&composed_msgs),
        &create->messages_json, &create->messages_json_size);
  }
  if (iree_status_is_ok(status) && iree_string_builder_size(&composed_tools)) {
    status = loom_serve_text_context_http_clone_str(
        host_allocator, iree_string_builder_view(&composed_tools),
        &create->tools_json, &create->tools_json_size);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_context_http_clone_str(
        host_allocator, iree_string_builder_view(&prefill_body), &body_copy,
        &body_copy_size);
  }

  iree_string_builder_deinitialize(&prefill_body);
  iree_string_builder_deinitialize(&composed_tools);
  iree_string_builder_deinitialize(&composed_msgs);

  if (iree_status_is_ok(status)) {
    *out_create = create;
    *out_prefill_body = body_copy;
    *out_prefill_body_size = body_copy_size;
  } else {
    loom_serve_text_context_create_free(host_allocator, create);
    iree_allocator_free(host_allocator, body_copy);
  }
  return status;
}

static iree_status_t loom_serve_text_context_http_append_entry_json(
    iree_string_view_t model_name, const loom_serve_text_context_entry_t* entry,
    iree_string_builder_t* output) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "{\"id\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_context_http_quote(
      output, iree_make_cstring_view(entry->id)));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output, ",\"object\":\"context\",\"model\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_context_http_quote(output, model_name));
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"parent\":"));
  if (entry->parent[0]) {
    IREE_RETURN_IF_ERROR(loom_serve_text_context_http_quote(
        output, iree_make_cstring_view(entry->parent)));
  } else {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "null"));
  }
  return iree_string_builder_append_format(
      output, ",\"token_count\":%zu,\"created\":%" PRId64 ",\"persisted\":%s}",
      entry->token_count, entry->created_unix_seconds,
      entry->persisted ? "true" : "false");
}

iree_status_t loom_serve_text_context_http_format_entry(
    iree_string_view_t model_name, const loom_serve_text_context_entry_t* entry,
    iree_string_builder_t* output) {
  iree_string_builder_reset(output);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output,
      "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
      "Connection: close\r\n\r\n"));
  return loom_serve_text_context_http_append_entry_json(model_name, entry,
                                                        output);
}

iree_status_t loom_serve_text_context_http_format_list(
    iree_string_view_t model_name,
    const loom_serve_text_context_registry_t* registry,
    iree_string_builder_t* output) {
  iree_string_builder_reset(output);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output,
      "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
      "Connection: close\r\n\r\n{\"object\":\"list\",\"data\":["));
  for (iree_host_size_t i = 0; i < registry->count; ++i) {
    if (i) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, ","));
    }
    IREE_RETURN_IF_ERROR(loom_serve_text_context_http_append_entry_json(
        model_name, &registry->entries[i], output));
  }
  return iree_string_builder_append_cstring(output, "]}");
}

iree_status_t loom_serve_text_context_http_format_deleted(
    iree_string_view_t id, iree_string_builder_t* output) {
  iree_string_builder_reset(output);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output,
      "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
      "Connection: close\r\n\r\n{\"id\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_context_http_quote(output, id));
  return iree_string_builder_append_cstring(
      output, ",\"object\":\"context\",\"deleted\":true}");
}

iree_status_t loom_serve_text_context_http_handle_sync(
    loom_serve_text_context_registry_t* registry, iree_string_view_t model_name,
    const loom_serve_text_context_route_t* route,
    loom_serve_http_connection_t* connection,
    loom_serve_text_telemetry_t* telemetry, loom_serve_text_receipt_t receipt,
    iree_allocator_t host_allocator) {
  // Use an independent local builder so sync GET/DELETE never collides with
  // service->scratch when a CPU output job is running concurrently.
  iree_string_builder_t response;
  iree_string_builder_initialize(host_allocator, &response);
  iree_status_t status = iree_ok_status();
  if (route->action == LOOM_SERVE_TEXT_CONTEXT_ACTION_LIST) {
    status = loom_serve_text_context_http_format_list(model_name, registry,
                                                      &response);
  } else if (route->action == LOOM_SERVE_TEXT_CONTEXT_ACTION_GET) {
    const loom_serve_text_context_entry_t* entry =
        loom_serve_text_context_registry_find(registry, route->id);
    if (!entry) {
      iree_string_builder_deinitialize(&response);
      return loom_serve_text_http_reject(
          telemetry, connection, receipt, 404, "Not Found",
          iree_make_status(IREE_STATUS_NOT_FOUND, "context '%.*s' not found",
                           (int)route->id.size, route->id.data),
          host_allocator);
    }
    status = loom_serve_text_context_http_format_entry(model_name, entry,
                                                       &response);
  } else if (route->action == LOOM_SERVE_TEXT_CONTEXT_ACTION_DELETE) {
    iree_status_t remove_status =
        loom_serve_text_context_registry_remove(registry, route->id);
    if (!iree_status_is_ok(remove_status)) {
      iree_string_builder_deinitialize(&response);
      return loom_serve_text_http_reject(telemetry, connection, receipt, 404,
                                         "Not Found", remove_status,
                                         host_allocator);
    }
    status = loom_serve_text_context_http_format_deleted(route->id, &response);
  } else {
    iree_string_builder_deinitialize(&response);
    return loom_serve_text_http_reject(
        telemetry, connection, receipt, 400, "Bad Request",
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "unsupported context action"),
        host_allocator);
  }

  if (!iree_status_is_ok(status)) {
    loom_serve_text_telemetry_end(telemetry, receipt,
                                  LOOM_SERVICE_TELEMETRY_FAILED, 0, status);
    loom_serve_http_connection_abort(connection);
    iree_string_builder_deinitialize(&response);
    return status;
  }

  iree_status_t sent = loom_serve_http_connection_send(
      connection, iree_string_builder_view(&response));
  iree_string_builder_deinitialize(&response);
  if (iree_status_is_ok(sent)) {
    loom_serve_text_telemetry_end(telemetry, receipt,
                                  LOOM_SERVICE_TELEMETRY_COMPLETED, 0, sent);
    loom_serve_http_connection_finish(connection);
  } else {
    loom_serve_text_telemetry_end(telemetry, receipt,
                                  LOOM_SERVICE_TELEMETRY_CANCELLED, 0, sent);
    loom_serve_http_connection_abort(connection);
    iree_status_free(sent);
  }
  return iree_ok_status();
}
