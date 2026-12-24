// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/session.h"

#include <stdlib.h>
#include <string.h>

#include "loom/runtime/host/clock.h"
#include "loom/service/telemetry/record.h"

bool loom_serve_text_session_name_valid(iree_string_view_t name) {
  if (name.size > 64) {
    return false;
  }
  for (iree_host_size_t i = 0; i < name.size; ++i) {
    const char c = name.data[i];
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
          (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.')) {
      return false;
    }
  }
  return true;
}

loom_serve_text_session_t* loom_serve_text_session_select(
    iree_host_size_t count, loom_serve_text_session_t* const* sessions,
    iree_string_view_t name, const loom_serve_text_chat_t* chat) {
  loom_serve_text_session_t* oldest = NULL;
  loom_serve_text_session_t* continuation = NULL;
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_serve_text_session_t* session = sessions[i];
    if (name.size &&
        iree_string_view_equal(
            name, iree_make_cstring_view(session->lifetime.name))) {
      return session;
    }
    if (session->request.consumer.self || session->preparing) {
      continue;
    }
    if (!oldest || session->lifetime.serial < oldest->lifetime.serial) {
      oldest = session;
    }
    if (!name.size && chat && !session->lifetime.name[0] &&
        session->completion.storage && session->completion.reusable &&
        (!continuation || session->completion.transcript.size >
                              continuation->completion.transcript.size) &&
        loom_serve_text_chat_completion_is_prefix(&session->completion, chat)) {
      continuation = session;
    }
  }
  return continuation ? continuation : oldest;
}

bool loom_serve_text_session_has_history(
    const loom_serve_text_session_t* session) {
  return session->mode == LOOM_SERVE_TEXT_MODE_ENCODE
             ? session->lifetime.id != 0 && session->lifetime.position != 0
             : session->completion.reusable;
}

iree_status_t loom_serve_text_session_initialize(
    loom_serve_text_mode_t mode, const iree_tokenizer_t* tokenizer,
    iree_allocator_t host_allocator, loom_serve_text_session_t* out_session) {
  *out_session = (loom_serve_text_session_t){
      .host_allocator = host_allocator,
      .mode = mode,
  };
  iree_string_builder_initialize(host_allocator, &out_session->response);
  loom_serve_text_tool_stream_initialize(host_allocator,
                                         &out_session->tool_stream);
  if (mode == LOOM_SERVE_TEXT_MODE_GENERATE) {
    iree_host_size_t decoder_size = 0;
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_decode_state_calculate_size(tokenizer, &decoder_size));
    IREE_RETURN_IF_ERROR(
        iree_allocator_malloc(host_allocator, decoder_size,
                              (void**)&out_session->decoder_storage.data));
    out_session->decoder_storage.data_length = decoder_size;
    IREE_RETURN_IF_ERROR(
        iree_string_builder_reserve(&out_session->response, 65536));
  }
  return iree_ok_status();
}

void loom_serve_text_session_release_request(
    loom_serve_text_session_t* session) {
  loom_serve_text_media_request_free(session->request.media);
  loom_serve_text_grammar_state_destroy(session->request.grammar_state);
  loom_serve_text_grammar_program_destroy(session->request.grammar_program);
  loom_serve_text_chat_deinitialize(&session->request.chat);
  loom_serve_text_sequence_deinitialize(&session->request.sequence);
  iree_allocator_free(session->host_allocator, session->request.owned_body);
  loom_serve_text_context_create_free(session->host_allocator,
                                      session->request.context_create);
  iree_tokenizer_decode_state_deinitialize(session->decoder);
  session->decoder = NULL;
  iree_allocator_free(session->host_allocator,
                      session->request.input.media_spans);
  iree_vm_buffer_release(session->request.input.storage);
  memset(&session->request, 0, sizeof(session->request));
}

void loom_serve_text_session_reset_history(loom_serve_text_session_t* session) {
  if (!session) {
    return;
  }
  iree_allocator_free(session->host_allocator, session->history.tokens);
  memset(&session->history, 0, sizeof(session->history));
}

static bool loom_serve_text_session_reserve_history(
    loom_serve_text_session_t* session, iree_host_size_t needed) {
  if (needed <= session->history.capacity) {
    return true;
  }
  iree_host_size_t new_capacity =
      session->history.capacity ? session->history.capacity : 256;
  while (new_capacity < needed) {
    if (new_capacity > IREE_HOST_SIZE_MAX / 2) {
      new_capacity = needed;
      break;
    }
    new_capacity *= 2;
  }
  if (new_capacity > IREE_HOST_SIZE_MAX / sizeof(int32_t)) {
    return false;
  }
  int32_t* grown = NULL;
  iree_status_t status = iree_allocator_malloc_array(
      session->host_allocator, new_capacity, sizeof(*grown), (void**)&grown);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return false;
  }
  if (session->history.count > 0) {
    memcpy(grown, session->history.tokens,
           session->history.count * sizeof(*grown));
  }
  iree_allocator_free(session->host_allocator, session->history.tokens);
  session->history.tokens = grown;
  session->history.capacity = new_capacity;
  return true;
}

void loom_serve_text_session_set_history(
    loom_serve_text_session_t* session, iree_host_size_t count,
    const int32_t* tokens, iree_host_size_t last_prefix_capture) {
  if (!session || (count > 0 && !tokens)) {
    loom_serve_text_session_reset_history(session);
    return;
  }
  session->history.count = 0;
  if (count > 0) {
    if (!loom_serve_text_session_reserve_history(session, count)) {
      loom_serve_text_session_reset_history(session);
      return;
    }
    memcpy(session->history.tokens, tokens, count * sizeof(*tokens));
    session->history.count = count;
  }
  session->history.valid = true;
  session->history.last_prefix_capture = last_prefix_capture;
}

void loom_serve_text_session_append_history(loom_serve_text_session_t* session,
                                            iree_host_size_t count,
                                            const int32_t* tokens) {
  if (!session || !session->history.valid || count == 0) {
    return;
  }
  if (!tokens || count > IREE_HOST_SIZE_MAX - session->history.count ||
      !loom_serve_text_session_reserve_history(
          session, session->history.count + count)) {
    loom_serve_text_session_reset_history(session);
    return;
  }
  memcpy(session->history.tokens + session->history.count, tokens,
         count * sizeof(*tokens));
  session->history.count += count;
}

void loom_serve_text_session_deinitialize(loom_serve_text_session_t* session) {
  loom_serve_text_session_release_request(session);
  loom_serve_text_session_reset_history(session);
  iree_allocator_free(session->host_allocator, session->decoder_storage.data);
  iree_string_builder_deinitialize(&session->response);
  loom_serve_text_tool_stream_deinitialize(&session->tool_stream);
  loom_serve_text_chat_completion_deinitialize(&session->completion);
  memset(session, 0, sizeof(*session));
}

loom_service_request_snapshot_t loom_serve_text_session_request_snapshot(
    const loom_serve_text_session_t* session) {
  return (loom_service_request_snapshot_t){
      .id = session->request.consumer.self ? session->lifetime.serial : 0,
      .session = session->lifetime.id,
      .phase = "active",
      .arrival_time =
          session->request.start_time - session->request.queue_duration,
      .counters = session->request.counters};
}

static loom_serve_text_chat_response_t loom_serve_text_response_metadata(
    const loom_serve_text_session_t* session, iree_string_view_t model_name) {
  return (loom_serve_text_chat_response_t){
      .model_name = model_name,
      .request_id = session->lifetime.serial,
      .created_unix_seconds = session->request.created_unix_seconds,
      .flags = session->request.chat.flags,
      .usage = {.input_tokens = session->request.retained_count +
                                session->request.input.count,
                .cached_tokens = session->request.retained_count,
                .output_tokens = session->request.output_count}};
}

iree_status_t loom_serve_text_session_begin(loom_serve_text_session_t* session,
                                            const iree_tokenizer_t* tokenizer,
                                            iree_string_view_t model_name) {
  session->request.created_unix_seconds = loom_runtime_clock_now_unix_seconds();
  iree_string_builder_reset(&session->response);
  loom_serve_text_tool_stream_reset(&session->tool_stream);
  loom_serve_text_chat_completion_deinitialize(&session->completion);
  if (session->mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
    return session->request.consumer.vtable->begin_sequence(
        session->request.consumer.self,
        iree_make_cstring_view(session->lifetime.name),
        session->request.retained_count);
  }
  if (session->request.context_create) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_tokenizer_decode_state_initialize(
      tokenizer, IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
      session->decoder_storage, &session->decoder));
  const loom_serve_text_chat_response_t response =
      loom_serve_text_response_metadata(session, model_name);
  return session->request.consumer.vtable->begin(session->request.consumer.self,
                                                 &response);
}

static iree_status_t loom_serve_text_emit_output(
    loom_serve_text_session_t* session,
    const loom_serve_text_chat_response_t* response,
    loom_serve_text_chat_output_phase_t phase, iree_string_builder_t* scratch,
    iree_allocator_t scratch_allocator) {
  iree_status_t status = iree_ok_status();
  loom_serve_text_chat_output_t output;
  do {
    status = loom_serve_text_chat_output_next(
        &session->request.chat, iree_string_builder_view(&session->response),
        phase, scratch_allocator, &output);
    if (iree_status_is_ok(status) && output.text.size) {
      status = session->request.consumer.vtable->append(
          session->request.consumer.self, response, &output, scratch);
      if (iree_status_is_ok(status)) {
        session->request.publication.pending = true;
      }
    }
  } while (iree_status_is_ok(status) && output.advanced);
  return status;
}

// Streams generated tool calls as deltas unless LOOM_SERVE_STREAM_TOOL_CALLS=0.
static bool loom_serve_text_tool_streaming_enabled(void) {
  static int enabled = -1;
  if (enabled < 0) {
    const char* value = getenv("LOOM_SERVE_STREAM_TOOL_CALLS");
    enabled = !(value && (value[0] == '0' || value[0] == 'f' ||
                          value[0] == 'F' || value[0] == 'n' ||
                          value[0] == 'N'));
  }
  return enabled != 0;
}

typedef struct loom_serve_text_tool_delta_context_t {
  loom_serve_text_session_t* session;
  const loom_serve_text_chat_response_t* response;
} loom_serve_text_tool_delta_context_t;

static iree_status_t loom_serve_text_tool_delta_emit(void* user_data,
                                                     iree_string_view_t delta) {
  loom_serve_text_tool_delta_context_t* context = user_data;
  loom_serve_text_session_t* session = context->session;
  IREE_RETURN_IF_ERROR(session->request.consumer.vtable->append_tool_delta(
      session->request.consumer.self, context->response, delta));
  session->request.publication.pending = true;
  return iree_ok_status();
}

// Publishes tool-call text withheld from content as incremental deltas.
static iree_status_t loom_serve_text_emit_tool_deltas(
    loom_serve_text_session_t* session,
    const loom_serve_text_chat_response_t* response) {
  if (!session->request.consumer.vtable->append_tool_delta ||
      !loom_serve_text_tool_streaming_enabled()) {
    return iree_ok_status();
  }
  loom_serve_text_tool_delta_context_t context = {.session = session,
                                                  .response = response};
  return loom_serve_text_tool_stream_update(
      &session->tool_stream, session->request.chat.tool_schemas,
      iree_string_builder_view(&session->response),
      session->request.chat.output.cursor, session->lifetime.serial,
      loom_serve_text_tool_delta_emit, &context);
}

// Every streamed call must be a prefix of the authoritative parse; clients
// cannot retract published deltas, so a mismatch fails the request.
static iree_status_t loom_serve_text_verify_tool_stream(
    const loom_serve_text_tool_stream_t* stream,
    const loom_serve_text_tool_calls_t* tool_calls) {
  const iree_host_size_t count =
      iree_min(loom_serve_text_tool_stream_count(stream), tool_calls->count);
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_serve_text_tool_call_t call =
        loom_serve_text_tool_calls_at(tool_calls, i);
    if (!iree_string_view_equal(call.name,
                                loom_serve_text_tool_stream_name(stream, i)) ||
        !iree_string_view_starts_with(
            call.arguments, loom_serve_text_tool_stream_arguments(stream, i))) {
      return iree_make_status(
          IREE_STATUS_INTERNAL,
          "streamed tool call %" PRIhsz " diverged from the final parse", i);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_complete(
    loom_serve_text_session_t* session,
    const loom_serve_text_chat_response_t* response,
    iree_string_builder_t* scratch, loom_serve_text_tool_calls_t* tool_calls,
    loom_serve_text_chat_scratch_t* completion_scratch,
    iree_allocator_t scratch_allocator) {
  iree_status_t status = iree_ok_status();
  iree_host_size_t minimum_capacity =
      IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE;
  bool complete = false;
  while (iree_status_is_ok(status) && !complete) {
    char* text = NULL;
    iree_host_size_t capacity = 0;
    status = iree_string_builder_reserve_for_append(
        &session->response, minimum_capacity, &text, &capacity);
    if (iree_status_is_ok(status)) {
      iree_host_size_t length = 0;
      status = iree_tokenizer_decode_state_finalize(
          session->decoder, iree_make_mutable_string_view(text, capacity),
          &length);
      // Finalize allocates nothing: exhausted output credit retains a tail
      // after this written prefix. Drain it before publishing completion.
      complete = !iree_status_is_resource_exhausted(status);
      if (!complete) {
        iree_status_free(status);
        status = iree_ok_status();
        if (!length) {
          minimum_capacity = capacity + 1;
        }
      }
      if (iree_status_is_ok(status)) {
        iree_string_builder_commit_append(&session->response, length);
      }
    }
  }
  IREE_RETURN_IF_ERROR(status);
  if (iree_any_bit_set(response->flags, LOOM_SERVE_TEXT_CHAT_FLAG_STREAM)) {
    IREE_RETURN_IF_ERROR(loom_serve_text_emit_output(
        session, response, LOOM_SERVE_TEXT_CHAT_OUTPUT_COMPLETE, scratch,
        scratch_allocator));
  }
  const bool truncated = !loom_serve_text_row_is_eos(session->row);
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_complete(
      &session->request.chat, iree_string_builder_view(&session->response),
      truncated, session->lifetime.serial, tool_calls, completion_scratch,
      scratch_allocator, &session->completion));
  const iree_host_size_t tool_count = tool_calls->count;
  session->request.finish_reason = truncated    ? "length"
                                   : tool_count ? "tool_calls"
                                                : "stop";
  const iree_string_view_t finish_reason =
      iree_make_cstring_view(session->request.finish_reason);
  if (iree_any_bit_set(response->flags, LOOM_SERVE_TEXT_CHAT_FLAG_STREAM)) {
    session->request.publication.pending |= tool_count != 0;
  } else {
    session->request.publication.pending =
        iree_string_builder_size(&session->request.chat.output.content) ||
        iree_string_builder_size(&session->request.chat.output.reasoning) ||
        tool_count;
  }
  loom_serve_text_chat_response_t final_response = *response;
  if (loom_serve_text_tool_stream_count(&session->tool_stream)) {
    IREE_RETURN_IF_ERROR(
        loom_serve_text_verify_tool_stream(&session->tool_stream, tool_calls));
    final_response.tool_stream = &session->tool_stream;
  }
  IREE_RETURN_IF_ERROR(session->request.consumer.vtable->complete(
      session->request.consumer.self, &final_response,
      &session->request.chat.output.content,
      &session->request.chat.output.reasoning, tool_calls, finish_reason,
      scratch));
  session->request.phase = LOOM_SERVE_TEXT_REQUEST_FINISHING;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_session_decode_tokens(
    loom_serve_text_session_t* session, iree_string_view_t model_name,
    iree_host_size_t count, const int32_t* tokens,
    iree_string_builder_t* scratch, loom_serve_text_tool_calls_t* tool_calls,
    loom_serve_text_chat_scratch_t* completion_scratch,
    iree_allocator_t scratch_allocator) {
  if (!session->request.output_count) {
    session->request.first_token_time = iree_time_now();
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    ++session->request.output_count;
    iree_host_size_t consumed = 0;
    iree_host_size_t minimum_capacity =
        IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE;
    while (!consumed && iree_status_is_ok(status)) {
      char* text = NULL;
      iree_host_size_t capacity = 0;
      status = iree_string_builder_reserve_for_append(
          &session->response, minimum_capacity, &text, &capacity);
      iree_host_size_t length = 0;
      if (iree_status_is_ok(status)) {
        status = iree_tokenizer_decode_state_feed(
            session->decoder, iree_tokenizer_make_token_id_list(tokens + i, 1),
            iree_make_mutable_string_view(text, capacity), &consumed, &length);
      }
      if (iree_status_is_ok(status)) {
        iree_string_builder_commit_append(&session->response, length);
        // A complete token spelling may require more than the usual chunk.
        // Grow only when fresh output credit could not make any progress.
        if (!consumed && !length) {
          minimum_capacity = capacity + 1;
        }
      }
    }
  }
  if (iree_status_is_ok(status)) {
    const loom_serve_text_chat_response_t response =
        loom_serve_text_response_metadata(session, model_name);
    const bool complete =
        loom_serve_text_row_is_eos(session->row) ||
        session->request.output_count == session->request.chat.max_tokens;
    if (complete) {
      status = loom_serve_text_complete(session, &response, scratch, tool_calls,
                                        completion_scratch, scratch_allocator);
    } else if (iree_any_bit_set(response.flags,
                                LOOM_SERVE_TEXT_CHAT_FLAG_STREAM)) {
      status = loom_serve_text_emit_output(
          session, &response, LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING, scratch,
          scratch_allocator);
      if (iree_status_is_ok(status)) {
        status = loom_serve_text_emit_tool_deltas(session, &response);
      }
    }
  }
  return status;
}

iree_status_t loom_serve_text_session_append_tokens(
    loom_serve_text_session_t* session, iree_string_view_t model_name,
    iree_host_size_t count, const int32_t* tokens,
    iree_string_builder_t* scratch, loom_serve_text_tool_calls_t* tool_calls,
    loom_serve_text_chat_scratch_t* completion_scratch,
    iree_allocator_t scratch_allocator) {
  iree_status_t status = loom_serve_text_session_decode_tokens(
      session, model_name, count, tokens, scratch, tool_calls,
      completion_scratch, scratch_allocator);
  if (!iree_status_is_ok(status)) {
    // Device work completed, but translation cannot establish client history.
    // The consumer discards the partial stage and preserves the terminal error.
    loom_serve_text_chat_completion_deinitialize(&session->completion);
    loom_service_telemetry_diagnostic_capture(status,
                                              &session->request.diagnostic);
    session->request.publication.pending = false;
    status = session->request.consumer.vtable->fail(
        session->request.consumer.self, session->request.chat.flags, status);
    session->request.finish_reason = "error";
    session->request.phase = LOOM_SERVE_TEXT_REQUEST_FINISHING;
  }
  return status;
}
