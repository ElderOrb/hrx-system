// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/epoch.h"

#include <stdlib.h>
#include <string.h>

static uint32_t loom_serve_text_npu_effective_min_tokens(uint32_t min_tokens) {
  return min_tokens ? min_tokens : LOOM_SERVE_TEXT_NPU_DEFAULT_MIN_TOKENS;
}

iree_status_t loom_serve_text_epoch_initialize(
    iree_host_size_t span_capacity, iree_allocator_t host_allocator,
    loom_serve_text_epoch_t* out_epoch) {
  *out_epoch = (loom_serve_text_epoch_t){.host_allocator = host_allocator};
  iree_host_size_t spans = 0, results = 0, tokens = 0, positions = 0;
  iree_host_size_t limits = 0, prefill = 0, rows = 0, ready = 0;
  iree_host_size_t scheduled = 0, next_spans = 0, next_limits = 0;
  iree_host_size_t total = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      0, &total,
      IREE_STRUCT_FIELD(span_capacity, loom_serve_text_span_t, &spans),
      IREE_STRUCT_FIELD(span_capacity, loom_serve_text_result_t, &results),
      IREE_STRUCT_FIELD_ALIGNED(span_capacity, iree_host_size_t,
                                iree_alignof(iree_host_size_t), &positions),
      IREE_STRUCT_FIELD(span_capacity, loom_serve_text_epoch_row_t, &rows),
      IREE_STRUCT_FIELD(span_capacity, loom_serve_ready_span_t, &ready),
      IREE_STRUCT_FIELD(span_capacity, loom_serve_packed_span_t, &scheduled),
      IREE_STRUCT_FIELD(span_capacity, loom_serve_text_span_t, &next_spans),
      IREE_STRUCT_FIELD(span_capacity, int32_t, &tokens),
      IREE_STRUCT_FIELD(span_capacity, uint32_t, &limits),
      IREE_STRUCT_FIELD(span_capacity, uint32_t, &next_limits),
      IREE_STRUCT_FIELD(span_capacity, bool, &prefill)));
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, total, (void**)&storage));
  out_epoch->storage = storage;
  out_epoch->spans = (loom_serve_text_span_t*)(storage + spans);
  out_epoch->results = (loom_serve_text_result_t*)(storage + results);
  out_epoch->decode_tokens = (int32_t*)(storage + tokens);
  out_epoch->positions = (iree_host_size_t*)(storage + positions);
  out_epoch->output_limits = (uint32_t*)(storage + limits);
  out_epoch->prefill = (bool*)(storage + prefill);
  out_epoch->planning.rows = (loom_serve_text_epoch_row_t*)(storage + rows);
  out_epoch->planning.ready = (loom_serve_ready_span_t*)(storage + ready);
  out_epoch->planning.scheduled =
      (loom_serve_packed_span_t*)(storage + scheduled);
  out_epoch->planning.spans = (loom_serve_text_span_t*)(storage + next_spans);
  out_epoch->planning.output_limits = (uint32_t*)(storage + next_limits);
  return iree_ok_status();
}

void loom_serve_text_epoch_deinitialize(loom_serve_text_epoch_t* epoch) {
  iree_allocator_free(epoch->host_allocator, epoch->storage);
  memset(epoch, 0, sizeof(*epoch));
}

// Only the leased first cohort can contribute to its device-fed continuation.
// Known progress is exact; the device resolves speculative acceptance and EOS.
static iree_host_size_t loom_serve_text_epoch_prepare_continuation(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows, iree_host_size_t row_count,
    const loom_serve_packing_plan_t* plan, loom_serve_text_epoch_t* epoch,
    loom_serve_text_continuation_t* out_continuation) {
  *out_continuation = (loom_serve_text_continuation_t){0};
  epoch->continuation_token_count = 0;
  if (options->continuation_epochs != 2) {
    return plan->next_row;
  }
  const iree_host_size_t count = epoch->count;
  const loom_serve_text_span_t* spans = epoch->spans;
  // A solitary request finishing its prompt can publish the first token
  // immediately. Later decodes still queue a device-fed continuation.
  if (count == 1 && !plan->deferred && rows[0].input_count &&
      iree_any_bit_set(spans[0].flags, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT)) {
    return plan->next_row;
  }
  const uint32_t* output_limits = epoch->output_limits;
  const uint32_t min_tokens =
      loom_serve_text_npu_effective_min_tokens(options->npu_min_tokens);
  // Suppress device-fed continuation pairing strictly for an eligible lone text
  // prefill chunk with remaining prompt input so each chunk executes unpaired
  // for async NPU offload. Decode, speculative, multi-span, media, and short
  // (< min_tokens) spans retain continuation pairing.
  if (options->npu_suppress_prefill_pairing && count == 1 && !spans[0].media &&
      output_limits[0] == 0 && spans[0].token_count >= min_tokens &&
      rows[0].input_count > spans[0].token_count) {
    return plan->next_row;
  }
  loom_serve_text_span_t* next_spans = epoch->planning.spans;
  uint32_t* next_limits = epoch->planning.output_limits;
  const iree_host_size_t width = options->draft_depth + 1;
  const iree_host_size_t prefill_credit =
      iree_min(width + 1, LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS);
  loom_serve_ready_span_t* ready = epoch->planning.ready;
  memset(ready, 0, count * sizeof(*ready));
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_serve_text_span_t* span = &spans[i];
    const loom_serve_text_epoch_row_t* row = &rows[i];
    if (row->constrained) {
      continue;
    }
    const iree_host_size_t remaining_output = row->output_count;
    const iree_host_size_t remaining_input =
        row->input_count ? row->input_count - span->token_count : 0;
    if (remaining_input) {
      // A row pausing for a prefix checkpoint retires exactly there before its
      // prompt continues, so the owner can capture that frontier.
      if (!row->input_pause || span->token_count < row->input_pause) {
        ready[i] = (loom_serve_ready_span_t){
            remaining_input, 1,
            row->input_pause ? row->input_pause - span->token_count : 0};
      }
    } else if (!row->prefill_only) {
      const iree_host_size_t minimum_consumed =
          output_limits[i] ? 1 : span->token_count;
      // The first selected result consumes at least one output. Another
      // verifier needs at least two left, as in ordinary request scheduling.
      if (options->draft_depth && remaining_output > 2 &&
          options->context_capacity - row->position >=
              minimum_consumed + width) {
        ready[i] = (loom_serve_ready_span_t){width, width};
      }
    }
  }
  const iree_host_size_t cursor = plan->next_span;
  if (options->packing_mode == LOOM_SERVICE_TEXT_PACKING_SEPARATE) {
    for (iree_host_size_t i = 0; i < count; ++i) {
      const iree_host_size_t first = (cursor + i) % count;
      if (!ready[first].token_count) {
        continue;
      }
      const iree_host_size_t minimum = ready[first].minimum_count;
      for (iree_host_size_t j = 0; j < count; ++j) {
        if (ready[j].minimum_count != minimum) {
          ready[j] = (loom_serve_ready_span_t){0};
        }
      }
      break;
    }
  }
  loom_serve_packed_span_t* scheduled = epoch->planning.scheduled;
  const loom_serve_packing_plan_t next = loom_serve_pack_spans(
      count, ready, options->token_capacity, options->span_capacity,
      options->chunk_size, cursor, scheduled);
  const iree_host_size_t next_count = next.span_count;
  epoch->continuation_token_count = next.token_count;
  for (iree_host_size_t i = 0; i < next_count; ++i) {
    const iree_host_size_t first = scheduled[i].row_index;
    const iree_host_size_t row = spans[first].row_index;
    const bool speculative = ready[first].minimum_count > 1;
    const bool select =
        !rows[first].prefill_only &&
        (speculative || scheduled[i].token_count == ready[first].token_count);
    next_spans[i] = (loom_serve_text_span_t){
        .row_index = row,
        .token_count = scheduled[i].token_count,
        .token_ids = speculative
                         ? NULL
                         : rows[first].input_tokens + spans[first].token_count,
        .flags = (select ? LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT : 0) |
                 (speculative ? LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE : 0),
        .input_offset =
            speculative ? 0
                        : rows[first].input_offset + spans[first].token_count,
        .media = speculative ? NULL : rows[first].media,
    };
    const iree_host_size_t credit =
        output_limits[first] ? output_limits[first] : prefill_credit;
    next_limits[i] =
        speculative ? (uint32_t)iree_min(credit, rows[first].output_count) : 0;
  }
  *out_continuation = (loom_serve_text_continuation_t){
      .span_count = next_count,
      .spans = next_spans,
      .output_limits = next_limits,
  };
  if (!next_count || plan->deferred) {
    return plan->next_row;
  }
  if (next.deferred) {
    return spans[next.next_row].row_index;
  }
  // The continuation's row domain is the first cohort. Advance after its
  // rotation owner in the full resident domain, preserving newly ready gaps.
  const iree_host_size_t previous =
      next.next_row ? next.next_row - 1 : count - 1;
  const iree_host_size_t following = spans[previous].row_index + 1;
  return following == row_count ? 0 : following;
}

iree_host_size_t loom_serve_text_epoch_prepare(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows, iree_host_size_t row_count,
    const loom_serve_packing_plan_t* plan,
    const loom_serve_packed_span_t* scheduled, loom_serve_text_epoch_t* epoch,
    loom_serve_text_continuation_t* continuation) {
  const iree_host_size_t count = plan->span_count;
  epoch->count = count;
  epoch->cursor = 0;
  epoch->start.serial = 0;
  epoch->start.time = 0;
  memset(epoch->results, 0, count * sizeof(*epoch->results));
  memset(epoch->output_limits, 0, count * sizeof(*epoch->output_limits));
  loom_serve_text_span_t* spans = epoch->spans;
  int32_t* decode_tokens = epoch->decode_tokens;
  iree_host_size_t* positions = epoch->positions;
  uint32_t* output_limits = epoch->output_limits;
  iree_host_size_t proposal_count = 0;
  const iree_host_size_t width = options->draft_depth + 1;
  const iree_host_size_t output_capacity =
      iree_min(width * options->continuation_epochs,
               LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS);
  for (iree_host_size_t i = 0; i < count; ++i) {
    const iree_host_size_t row = scheduled[i].row_index;
    const loom_serve_text_epoch_row_t* input = &rows[i];
    const bool prefill = input->input_count != 0;
    epoch->prefill[i] = prefill;
    const bool select =
        options->model_mode == LOOM_SERVE_TEXT_MODE_GENERATE &&
        !input->prefill_only &&
        (!prefill || scheduled[i].token_count == input->input_count);
    positions[i] = input->position;
    if (!prefill) {
      decode_tokens[i] = input->token;
      if (options->draft_depth && scheduled[i].token_count == width) {
        ++proposal_count;
        output_limits[i] =
            (uint32_t)iree_min(output_capacity, input->output_count);
      }
    }
    spans[i] = (loom_serve_text_span_t){
        .row_index = row,
        .token_count = scheduled[i].token_count,
        .token_ids = prefill ? input->input_tokens : &decode_tokens[i],
        .flags = (select ? LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT : 0) |
                 (output_limits[i] ? LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE : 0),
        .input_offset = prefill ? input->input_offset : 0,
        .media = prefill ? input->media : NULL,
    };
  }
  const iree_host_size_t next_row = loom_serve_text_epoch_prepare_continuation(
      options, rows, row_count, plan, epoch, continuation);
  if (!continuation->span_count) {
    for (iree_host_size_t i = 0; i < count; ++i) {
      output_limits[i] = (uint32_t)iree_min(output_limits[i], width);
    }
  }
  iree_host_size_t continued_prefill_count = 0;
  for (iree_host_size_t i = 0; i < continuation->span_count; ++i) {
    continued_prefill_count +=
        continuation->output_limits[i] ? 0 : continuation->spans[i].token_count;
  }
  epoch->input_count = plan->token_count;
  epoch->proposal_count = proposal_count;
  epoch->device_epochs = continuation->span_count ? 2 : 1;
  epoch->continued_prefill_count = continued_prefill_count;
  return next_row;
}

iree_status_t loom_serve_text_epoch_submit(
    loom_serve_text_model_t* model, loom_service_text_schedule_mode_t mode,
    const loom_serve_text_epoch_t* epoch,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_capture_t** out_capture,
    loom_runtime_execution_frontier_t* out_frontier) {
  if (mode == LOOM_SERVICE_TEXT_SCHEDULE_PACKED) {
    const bool verifies = epoch->proposal_count || epoch->device_epochs == 2;
    return loom_serve_text_model_submit_epoch(
        model, epoch->count, epoch->spans,
        verifies ? epoch->output_limits : NULL,
        continuation->span_count ? continuation : NULL, out_capture,
        out_frontier);
  }
  const loom_serve_text_span_t* span = &epoch->spans[epoch->cursor];
  if (span->media || span->logit_mask) {
    return loom_serve_text_model_submit_epoch(model, 1, span, NULL, NULL, NULL,
                                              out_frontier);
  }
  loom_serve_text_row_t* row =
      loom_serve_text_model_row(model, span->row_index);
  if (epoch->prefill[epoch->cursor] ||
      mode == LOOM_SERVICE_TEXT_SCHEDULE_MATCHED) {
    return loom_serve_text_row_submit_prefill(row, span->token_count,
                                              span->token_ids, out_frontier);
  }
  return loom_serve_text_row_submit_decode(row, out_frontier);
}

iree_status_t loom_serve_text_epoch_complete(
    loom_serve_text_model_t* model, loom_service_text_schedule_mode_t mode,
    loom_serve_text_epoch_t* epoch) {
  if (mode == LOOM_SERVICE_TEXT_SCHEDULE_PACKED) {
    return loom_serve_text_model_complete_epoch(model, epoch->results);
  }
  const loom_serve_text_span_t* span = &epoch->spans[epoch->cursor];
  if (span->media || span->logit_mask) {
    IREE_RETURN_IF_ERROR(loom_serve_text_model_complete_epoch(
        model, &epoch->results[epoch->cursor]));
    ++epoch->cursor;
    return iree_ok_status();
  }
  loom_serve_text_row_t* row =
      loom_serve_text_model_row(model, span->row_index);
  IREE_RETURN_IF_ERROR(loom_serve_text_row_complete_step(row));
  loom_serve_text_result_t* result = &epoch->results[epoch->cursor];
  result->consumed_count = (uint32_t)span->token_count;
  result->known_count = (uint32_t)span->token_count;
  if (iree_any_bit_set(span->flags, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT)) {
    result->output_count = 1;
    result->tokens[0] = loom_serve_text_row_token(row);
  }
  ++epoch->cursor;
  return iree_ok_status();
}

loom_serve_text_npu_config_t loom_serve_text_npu_config_from_env(void) {
  loom_npu_mode_t mode = LOOM_NPU_MODE_OFF;
  const char* mode_env = getenv("LOOM_NPU_OFFLOAD");
  if (mode_env && *mode_env) {
    const iree_string_view_t view = iree_make_cstring_view(mode_env);
    if (iree_string_view_equal_case(view, IREE_SV("auto"))) {
      mode = LOOM_NPU_MODE_AUTO;
    } else if (iree_string_view_equal_case(view, IREE_SV("required"))) {
      mode = LOOM_NPU_MODE_REQUIRED;
    } else if (iree_string_view_equal_case(view, IREE_SV("off"))) {
      mode = LOOM_NPU_MODE_OFF;
    }
  }
  uint32_t min_tokens = LOOM_SERVE_TEXT_NPU_DEFAULT_MIN_TOKENS;
  const char* min_env = getenv("LOOM_NPU_MIN_TOKENS");
  if (min_env && *min_env && min_env[0] != '-') {
    char* end = NULL;
    const unsigned long long parsed = strtoull(min_env, &end, 10);
    if (end != min_env && *end == '\0' && parsed > 0 && parsed <= INT32_MAX) {
      min_tokens = (uint32_t)parsed;
    }
  }
  bool suppress = (mode != LOOM_NPU_MODE_OFF);
  const char* suppress_env = getenv("LOOM_NPU_SUPPRESS_PAIRING");
  if (suppress_env && *suppress_env) {
    const iree_string_view_t view = iree_make_cstring_view(suppress_env);
    if (iree_string_view_equal_case(view, IREE_SV("1")) ||
        iree_string_view_equal_case(view, IREE_SV("true"))) {
      suppress = true;
    } else if (iree_string_view_equal_case(view, IREE_SV("0")) ||
               iree_string_view_equal_case(view, IREE_SV("false"))) {
      suppress = false;
    }
  }
  return (loom_serve_text_npu_config_t){
      .mode = mode,
      .suppress_prefill_pairing = suppress,
      .min_tokens = min_tokens,
  };
}

loom_serve_text_npu_eligibility_t loom_serve_text_classify_npu_epoch(
    loom_npu_mode_t mode, bool npu_healthy,
    const loom_serve_text_epoch_t* epoch,
    const loom_serve_text_continuation_t* continuation, uint32_t min_tokens) {
  if (mode == LOOM_NPU_MODE_OFF) {
    return LOOM_NPU_BYPASS_MODE_OFF;
  }
  if (!epoch || epoch->count == 0 || !epoch->spans || !epoch->prefill) {
    return LOOM_NPU_BYPASS_BELOW_MIN_TOKENS;
  }
  if (epoch->count > 1) {
    return LOOM_NPU_BYPASS_MULTI_SPAN;
  }
  const loom_serve_text_span_t* span = &epoch->spans[0];
  if (epoch->proposal_count > 0 ||
      iree_any_bit_set(span->flags, LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE) ||
      (epoch->output_limits && epoch->output_limits[0] != 0)) {
    return LOOM_NPU_BYPASS_SPECULATIVE;
  }
  if (!epoch->prefill[0] || span->media != NULL || span->logit_mask != NULL) {
    return LOOM_NPU_BYPASS_MIXED;
  }
  if ((continuation && continuation->span_count > 0) ||
      epoch->device_epochs > 1 || epoch->continuation_token_count > 0) {
    return LOOM_NPU_BYPASS_CONTINUATION;
  }
  const uint32_t effective_min =
      loom_serve_text_npu_effective_min_tokens(min_tokens);
  if (span->token_count < effective_min) {
    return LOOM_NPU_BYPASS_BELOW_MIN_TOKENS;
  }
  if (!npu_healthy) {
    return LOOM_NPU_BYPASS_UNHEALTHY;
  }
  return LOOM_NPU_ELIGIBLE;
}

const char* loom_serve_text_npu_eligibility_name(
    loom_serve_text_npu_eligibility_t eligibility) {
  switch (eligibility) {
    case LOOM_NPU_ELIGIBLE:
      return "eligible";
    case LOOM_NPU_BYPASS_MODE_OFF:
      return "bypass_mode_off";
    case LOOM_NPU_BYPASS_MIXED:
      return "bypass_mixed";
    case LOOM_NPU_BYPASS_MULTI_SPAN:
      return "bypass_multi_span";
    case LOOM_NPU_BYPASS_SPECULATIVE:
      return "bypass_speculative";
    case LOOM_NPU_BYPASS_CONTINUATION:
      return "bypass_continuation";
    case LOOM_NPU_BYPASS_BELOW_MIN_TOKENS:
      return "bypass_below_min_tokens";
    case LOOM_NPU_BYPASS_UNHEALTHY:
      return "bypass_unhealthy";
    default:
      return "unknown";
  }
}

void loom_serve_text_npu_record_epoch(
    loom_service_text_npu_statistics_t* stats,
    loom_serve_text_npu_eligibility_t eligibility, uint64_t tokens) {
  if (!stats) {
    return;
  }
  switch (eligibility) {
    case LOOM_NPU_ELIGIBLE:
      ++stats->eligible_epochs;
      stats->eligible_tokens += tokens;
      break;
    case LOOM_NPU_BYPASS_MODE_OFF:
      ++stats->bypass_mode_off_epochs;
      stats->bypass_mode_off_tokens += tokens;
      break;
    case LOOM_NPU_BYPASS_MIXED:
      ++stats->bypass_mixed_epochs;
      stats->bypass_mixed_tokens += tokens;
      break;
    case LOOM_NPU_BYPASS_MULTI_SPAN:
      ++stats->bypass_multi_span_epochs;
      stats->bypass_multi_span_tokens += tokens;
      break;
    case LOOM_NPU_BYPASS_SPECULATIVE:
      ++stats->bypass_speculative_epochs;
      stats->bypass_speculative_tokens += tokens;
      break;
    case LOOM_NPU_BYPASS_CONTINUATION:
      ++stats->bypass_continuation_epochs;
      stats->bypass_continuation_tokens += tokens;
      break;
    case LOOM_NPU_BYPASS_BELOW_MIN_TOKENS:
      ++stats->bypass_below_min_tokens_epochs;
      stats->bypass_below_min_tokens_tokens += tokens;
      break;
    case LOOM_NPU_BYPASS_UNHEALTHY:
      ++stats->bypass_unhealthy_epochs;
      stats->bypass_unhealthy_tokens += tokens;
      break;
    default:
      break;
  }
}

void loom_serve_text_npu_record_op_tokens(
    loom_service_text_npu_statistics_t* stats, loom_npu_op_t op,
    uint64_t tokens) {
  if (!stats) {
    return;
  }
  switch (op) {
    case LOOM_NPU_OP_GDN_Z:
      stats->offloaded_gdn_z_tokens += tokens;
      break;
    case LOOM_NPU_OP_GDN_OUT_HI:
      stats->offloaded_gdn_out_hi_tokens += tokens;
      break;
    case LOOM_NPU_OP_QSA_Q_HI:
      stats->offloaded_qsa_q_hi_tokens += tokens;
      break;
    case LOOM_NPU_OP_QSA_OUT_HI:
      stats->offloaded_qsa_out_hi_tokens += tokens;
      break;
    case LOOM_NPU_OP_SHARED_FFN:
      stats->offloaded_shared_ffn_tokens += tokens;
      break;
    default:
      break;
  }
}
