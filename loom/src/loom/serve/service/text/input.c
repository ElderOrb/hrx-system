// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/input.h"

#include <string.h>

static iree_vm_buffer_t* loom_serve_text_input_history(
    const loom_serve_text_chat_t* chat, loom_serve_text_input_prefix_t prefix) {
  return prefix.completion && prefix.completion->reusable &&
                 loom_serve_text_chat_completion_is_prefix(prefix.completion,
                                                           chat)
             ? prefix.completion->storage
             : NULL;
}

void loom_serve_text_input_deinitialize(loom_serve_text_input_t* input,
                                        iree_allocator_t host_allocator) {
  iree_allocator_free(host_allocator, input->media_spans);
  iree_vm_buffer_release(input->token_storage);
  iree_vm_buffer_release(input->history);
  memset(input, 0, sizeof(*input));
}

bool loom_serve_text_input_is_current(const loom_serve_text_input_t* input,
                                      const loom_serve_text_chat_t* chat,
                                      loom_serve_text_input_prefix_t prefix) {
  return input->token_storage &&
         input->history == loom_serve_text_input_history(chat, prefix);
}

static void loom_serve_text_input_record_breakpoint(
    iree_host_size_t frontier, iree_host_size_t min_exclusive,
    iree_host_size_t max_exclusive, iree_host_size_t* out_count,
    iree_host_size_t* out_breakpoints) {
  if (frontier <= min_exclusive || frontier >= max_exclusive) {
    return;
  }
  if (*out_count > 0 && frontier <= out_breakpoints[*out_count - 1]) {
    return;
  }
  if (*out_count >= LOOM_SERVE_TEXT_MAX_CACHE_BREAKPOINTS) {
    return;
  }
  out_breakpoints[(*out_count)++] = frontier;
}

static iree_status_t loom_serve_text_input_map_breakpoints(
    const loom_serve_text_chat_t* chat, const iree_tokenizer_t* tokenizer,
    iree_host_size_t prompt_offset, iree_host_size_t retained_count,
    iree_host_size_t prefix_count, iree_host_size_t count,
    const int32_t* tokens, iree_host_size_t media_span_count,
    const loom_serve_text_media_span_t* media_spans,
    iree_allocator_t host_allocator, iree_host_size_t* out_count,
    iree_host_size_t* out_breakpoints) {
  *out_count = 0;
  if (!chat->cache_breakpoints.count || !tokenizer || count <= prefix_count) {
    return iree_ok_status();
  }
  iree_host_size_t decoder_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_decode_state_calculate_size(tokenizer, &decoder_size));
  _Alignas(16) uint8_t stack_storage[1024];
  uint8_t* heap_storage = NULL;
  uint8_t* storage = stack_storage;
  if (decoder_size > sizeof(stack_storage)) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, decoder_size,
                                               (void**)&heap_storage));
    storage = heap_storage;
  }
  iree_tokenizer_decode_state_t* decode_state = NULL;
  iree_status_t status = iree_tokenizer_decode_state_initialize(
      tokenizer, IREE_TOKENIZER_DECODE_FLAG_NONE,
      iree_make_byte_span(storage, decoder_size), &decode_state);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, heap_storage);
    return status;
  }

  const iree_string_view_t prompt = iree_string_builder_view(&chat->prompt);
  const iree_host_size_t bp_total = chat->cache_breakpoints.count;
  const iree_host_size_t* bp_bytes = chat->cache_breakpoints.byte_offsets;
  iree_host_size_t bp_idx = 0;
  while (bp_idx < bp_total && bp_bytes[bp_idx] <= prompt_offset) {
    ++bp_idx;
  }
  iree_host_size_t span_idx = 0;
  iree_host_size_t decoded_bytes = prompt_offset;
  const iree_host_size_t min_exclusive = retained_count + prefix_count;
  const iree_host_size_t max_exclusive = retained_count + count;
  char stack_chunk[IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE];
  iree_string_builder_t dynamic_chunk;
  iree_string_builder_initialize(host_allocator, &dynamic_chunk);

  for (iree_host_size_t i = prefix_count;
       i < count && bp_idx < bp_total && iree_status_is_ok(status);) {
    if (span_idx < media_span_count &&
        i == (iree_host_size_t)media_spans[span_idx].input_offset) {
      const loom_serve_text_media_span_t* span = &media_spans[span_idx++];
      if (span->projection_index < chat->projections.count) {
        const loom_serve_text_media_projection_t* proj =
            &chat->projections.values[span->projection_index];
        while (bp_idx < bp_total &&
               bp_bytes[bp_idx] <= (iree_host_size_t)proj->marker_offset) {
          loom_serve_text_input_record_breakpoint(retained_count + i,
                                                  min_exclusive, max_exclusive,
                                                  out_count, out_breakpoints);
          ++bp_idx;
        }
        const iree_host_size_t span_end_token = i + span->input_count;
        decoded_bytes =
            (iree_host_size_t)proj->marker_offset + proj->marker_length;
        while (bp_idx < bp_total && bp_bytes[bp_idx] <= decoded_bytes) {
          const iree_host_size_t frontier =
              bp_bytes[bp_idx] == decoded_bytes ? span_end_token : i;
          loom_serve_text_input_record_breakpoint(retained_count + frontier,
                                                  min_exclusive, max_exclusive,
                                                  out_count, out_breakpoints);
          ++bp_idx;
        }
        i = span_end_token;
      } else {
        i += span->input_count;
      }
      continue;
    }

    iree_host_size_t token_bytes = 0;
    iree_host_size_t consumed = 0;
    bool synthetic_prefix = false;
    iree_host_size_t minimum_capacity = sizeof(stack_chunk);
    while (!consumed && iree_status_is_ok(status)) {
      char* text = stack_chunk;
      iree_host_size_t capacity = sizeof(stack_chunk);
      if (minimum_capacity > sizeof(stack_chunk)) {
        iree_string_builder_reset(&dynamic_chunk);
        status = iree_string_builder_reserve_for_append(
            &dynamic_chunk, minimum_capacity, &text, &capacity);
        if (!iree_status_is_ok(status)) {
          break;
        }
      }
      iree_host_size_t produced = 0;
      status = iree_tokenizer_decode_state_feed(
          decode_state, iree_tokenizer_make_token_id_list(&tokens[i], 1),
          iree_make_mutable_string_view(text, capacity), &consumed, &produced);
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (i == prefix_count && !synthetic_prefix && token_bytes == 0 &&
          produced > 0 &&
          (produced > prompt.size - prompt_offset ||
           memcmp(text, prompt.data + prompt_offset, produced) != 0)) {
        synthetic_prefix = true;
      }
      if (!synthetic_prefix) {
        token_bytes += produced;
      }
      if (!consumed && !produced) {
        minimum_capacity = capacity + 1;
      }
    }
    if (!iree_status_is_ok(status)) {
      break;
    }
    decoded_bytes += token_bytes;
    const bool has_pending =
        iree_tokenizer_decode_state_has_pending(decode_state);
    while (bp_idx < bp_total && decoded_bytes >= bp_bytes[bp_idx]) {
      const bool exact_boundary =
          decoded_bytes == bp_bytes[bp_idx] && !has_pending;
      const iree_host_size_t frontier = exact_boundary ? (i + 1) : i;
      loom_serve_text_input_record_breakpoint(retained_count + frontier,
                                              min_exclusive, max_exclusive,
                                              out_count, out_breakpoints);
      ++bp_idx;
    }
    ++i;
  }

  iree_string_builder_deinitialize(&dynamic_chunk);
  iree_tokenizer_decode_state_deinitialize(decode_state);
  iree_allocator_free(host_allocator, heap_storage);
  return status;
}

iree_status_t loom_serve_text_input_prepare(
    const loom_serve_text_chat_t* chat, loom_serve_text_input_prefix_t prefix,
    bool require_prefix, iree_host_size_t context_capacity,
    const iree_tokenizer_t* tokenizer, loom_serve_text_input_t* input,
    iree_allocator_t host_allocator) {
  iree_vm_buffer_t* history = loom_serve_text_input_history(chat, prefix);
  const bool retained = history != NULL;
  if (require_prefix && !retained) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "request history does not extend the named checkpoint");
  }
  if (input->token_storage && input->history == history) {
    return iree_ok_status();
  }
  const iree_host_size_t retained_count = retained ? prefix.position : 0;
  const iree_host_size_t prefix_count = retained ? 1 : 0;
  iree_host_size_t count = 0;
  iree_vm_buffer_t* tokens = NULL;
  loom_serve_text_media_span_t* media_spans = NULL;
  iree_host_size_t media_span_count = 0;
  const iree_host_size_t prompt_offset =
      retained ? prefix.completion->transcript.size : 0;
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_prepare_input(
      chat, prompt_offset, LOOM_SERVE_TEXT_CHAT_INPUT_RENDERED,
      retained ? prefix.boundary : LOOM_SERVE_TEXT_CHAT_BOUNDARY_FRESH,
      context_capacity - prefix_count, prefix_count, host_allocator, &tokens,
      &count, &media_spans, &media_span_count));
  count += prefix_count;
  if (count + chat->max_tokens - 1 > context_capacity - retained_count) {
    iree_vm_buffer_release(tokens);
    iree_allocator_free(host_allocator, media_spans);
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "request exceeds the available context size of %zu tokens: %zu input "
        "tokens and max_tokens=%zu require %zu stored tokens; compact history "
        "or lower max_tokens",
        context_capacity, retained_count + count, chat->max_tokens,
        retained_count + count + chat->max_tokens - 1);
  }
  if (retained) {
    ((int32_t*)iree_vm_buffer_data(tokens))[0] = prefix.token;
  }
  iree_host_size_t breakpoint_count = 0;
  iree_host_size_t breakpoints[LOOM_SERVE_TEXT_MAX_CACHE_BREAKPOINTS] = {0};
  if (chat->cache_breakpoints.count > 0 && tokenizer) {
    iree_status_t map_status = loom_serve_text_input_map_breakpoints(
        chat, tokenizer, prompt_offset, retained_count, prefix_count, count,
        iree_vm_buffer_const_data(tokens), media_span_count, media_spans,
        host_allocator, &breakpoint_count, breakpoints);
    if (!iree_status_is_ok(map_status)) {
      iree_vm_buffer_release(tokens);
      iree_allocator_free(host_allocator, media_spans);
      return map_status;
    }
  }
  iree_vm_buffer_retain(history);
  loom_serve_text_input_deinitialize(input, host_allocator);
  *input =
      (loom_serve_text_input_t){.token_storage = tokens,
                                .tokens = iree_vm_buffer_const_data(tokens),
                                .count = count,
                                .media_spans = media_spans,
                                .media_span_count = media_span_count,
                                .history = history,
                                .retained_count = retained_count,
                                .breakpoint_count = breakpoint_count};
  if (breakpoint_count) {
    memcpy(input->breakpoints, breakpoints,
           breakpoint_count * sizeof(*input->breakpoints));
  }
  return iree_ok_status();
}
