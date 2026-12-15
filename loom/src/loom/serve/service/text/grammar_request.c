// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/grammar_request.h"

#include <string.h>

#include "iree/base/internal/json.h"
#include "loom/serve/service/text/chat_fields.h"
#include "loom/serve/service/text/json_schema.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/tool_schemas.h"

typedef enum loom_grammar_rf_kind_e {
  LOOM_GRAMMAR_RF_TEXT = 0,
  LOOM_GRAMMAR_RF_JSON_OBJECT = 1,
  LOOM_GRAMMAR_RF_JSON_SCHEMA = 2,
} loom_grammar_rf_kind_t;

typedef enum loom_grammar_tc_kind_e {
  LOOM_GRAMMAR_TC_AUTO = 0,
  LOOM_GRAMMAR_TC_NONE = 1,
  LOOM_GRAMMAR_TC_REQUIRED = 2,
  LOOM_GRAMMAR_TC_NAMED = 3,
} loom_grammar_tc_kind_t;

// Decodes a JSON string content slice (outer quotes already stripped) into
// |out_view|. Allocates |*out_storage| only when escape sequences are present.
static iree_status_t loom_grammar_unescape_json_string(
    iree_string_view_t raw, iree_allocator_t host_allocator,
    char** out_storage, iree_string_view_t* out_view) {
  *out_storage = NULL;
  *out_view = raw;
  if (iree_string_view_find_char(raw, '\\', 0) == IREE_STRING_VIEW_NPOS) {
    return iree_ok_status();
  }
  if (raw.size == 0) {
    return iree_ok_status();
  }
  char* storage = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, raw.size, (void**)&storage));
  iree_host_size_t decoded_length = 0;
  iree_status_t status =
      iree_json_unescape_string(raw, raw.size, storage, &decoded_length);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, storage);
    return status;
  }
  *out_storage = storage;
  *out_view = iree_make_string_view(storage, decoded_length);
  return iree_ok_status();
}

static iree_status_t loom_grammar_parse_response_format(
    const loom_serve_text_chat_t* chat, iree_allocator_t host_allocator,
    loom_grammar_rf_kind_t* out_kind, iree_string_view_t* out_schema_json) {
  *out_kind = LOOM_GRAMMAR_RF_TEXT;
  *out_schema_json = iree_string_view_empty();
  if (!chat->structured.has_response_format ||
      (iree_json_value_type_t)chat->structured.response_format_type ==
          IREE_JSON_VALUE_TYPE_NULL) {
    return iree_ok_status();
  }
  if ((iree_json_value_type_t)chat->structured.response_format_type !=
      IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "chat field 'response_format' must be an object");
  }
  loom_serve_text_chat_field_t rf_fields[] = {
      {"type", LOOM_SERVE_TEXT_CHAT_STRING},
      {"json_schema", LOOM_SERVE_TEXT_CHAT_OBJECT | LOOM_SERVE_TEXT_CHAT_NULL},
  };
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_fields_read(
      chat->structured.response_format, IREE_ARRAYSIZE(rf_fields), rf_fields,
      0));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&rf_fields[0]));

  char* type_storage = NULL;
  iree_string_view_t rf_type = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_grammar_unescape_json_string(
      rf_fields[0].value, host_allocator, &type_storage, &rf_type));

  iree_status_t status = iree_ok_status();
  const bool has_json_schema =
      rf_fields[1].value.data != NULL &&
      rf_fields[1].type != IREE_JSON_VALUE_TYPE_NULL;
  if (iree_string_view_equal(rf_type, IREE_SV("text"))) {
    if (has_json_schema) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "response_format type 'text' does not accept 'json_schema'");
    } else {
      *out_kind = LOOM_GRAMMAR_RF_TEXT;
    }
  } else if (iree_string_view_equal(rf_type, IREE_SV("json_object"))) {
    if (has_json_schema) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "response_format type 'json_object' does not accept 'json_schema'");
    } else {
      *out_kind = LOOM_GRAMMAR_RF_JSON_OBJECT;
    }
  } else if (iree_string_view_equal(rf_type, IREE_SV("json_schema"))) {
    if (!has_json_schema || rf_fields[1].type != IREE_JSON_VALUE_TYPE_OBJECT) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "response_format type 'json_schema' requires a 'json_schema' object");
    } else {
      loom_serve_text_chat_field_t js_fields[] = {
          {"name", LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_NULL},
          {"description",
           LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_NULL},
          {"schema", LOOM_SERVE_TEXT_CHAT_OBJECT},
          {"strict", LOOM_SERVE_TEXT_CHAT_BOOL | LOOM_SERVE_TEXT_CHAT_NULL},
      };
      status = loom_serve_text_chat_fields_read(
          rf_fields[1].value, IREE_ARRAYSIZE(js_fields), js_fields, 0);
      if (iree_status_is_ok(status)) {
        status = loom_serve_text_chat_required(&js_fields[2]);
      }
      if (iree_status_is_ok(status) && js_fields[0].value.data != NULL &&
          js_fields[0].type == IREE_JSON_VALUE_TYPE_STRING) {
        char* name_storage = NULL;
        iree_string_view_t decoded_name = iree_string_view_empty();
        status = loom_grammar_unescape_json_string(
            js_fields[0].value, host_allocator, &name_storage, &decoded_name);
        if (iree_status_is_ok(status) && decoded_name.size == 0) {
          status = iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "response_format.json_schema.name must be nonempty when set");
        }
        iree_allocator_free(host_allocator, name_storage);
      }
      if (iree_status_is_ok(status)) {
        *out_kind = LOOM_GRAMMAR_RF_JSON_SCHEMA;
        *out_schema_json = js_fields[2].value;
      }
    }
  } else {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported response_format type '%.*s'",
                              (int)rf_type.size, rf_type.data);
  }
  iree_allocator_free(host_allocator, type_storage);
  return status;
}

static iree_status_t loom_grammar_parse_tool_choice(
    const loom_serve_text_chat_t* chat, iree_allocator_t host_allocator,
    loom_grammar_tc_kind_t* out_kind, char** out_named_storage,
    iree_string_view_t* out_named_function) {
  *out_kind = LOOM_GRAMMAR_TC_AUTO;
  *out_named_storage = NULL;
  *out_named_function = iree_string_view_empty();
  if (!chat->structured.has_tool_choice ||
      (iree_json_value_type_t)chat->structured.tool_choice_type ==
          IREE_JSON_VALUE_TYPE_NULL) {
    return iree_ok_status();
  }
  const iree_json_value_type_t tc_type =
      (iree_json_value_type_t)chat->structured.tool_choice_type;
  if (tc_type == IREE_JSON_VALUE_TYPE_STRING) {
    char* storage = NULL;
    iree_string_view_t val = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(loom_grammar_unescape_json_string(
        chat->structured.tool_choice, host_allocator, &storage, &val));
    iree_status_t status = iree_ok_status();
    if (iree_string_view_equal(val, IREE_SV("none"))) {
      *out_kind = LOOM_GRAMMAR_TC_NONE;
    } else if (iree_string_view_equal(val, IREE_SV("auto"))) {
      *out_kind = LOOM_GRAMMAR_TC_AUTO;
    } else if (iree_string_view_equal(val, IREE_SV("required"))) {
      *out_kind = LOOM_GRAMMAR_TC_REQUIRED;
    } else {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "unsupported tool_choice '%.*s'",
                                (int)val.size, val.data);
    }
    iree_allocator_free(host_allocator, storage);
    return status;
  }
  if (tc_type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "chat field 'tool_choice' must be a string or function selector object");
  }
  loom_serve_text_chat_field_t tc_fields[] = {
      {"type", LOOM_SERVE_TEXT_CHAT_STRING},
      {"function", LOOM_SERVE_TEXT_CHAT_OBJECT},
  };
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_fields_read(
      chat->structured.tool_choice, IREE_ARRAYSIZE(tc_fields), tc_fields, 0));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&tc_fields[0]));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&tc_fields[1]));

  char* type_storage = NULL;
  iree_string_view_t obj_type = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_grammar_unescape_json_string(
      tc_fields[0].value, host_allocator, &type_storage, &obj_type));
  const bool is_function = iree_string_view_equal(obj_type, IREE_SV("function"));
  iree_allocator_free(host_allocator, type_storage);
  if (!is_function) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tool_choice object requires type 'function'");
  }
  loom_serve_text_chat_field_t fn_fields[] = {
      {"name", LOOM_SERVE_TEXT_CHAT_STRING},
  };
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_fields_read(
      tc_fields[1].value, IREE_ARRAYSIZE(fn_fields), fn_fields, 0));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fn_fields[0]));
  IREE_RETURN_IF_ERROR(loom_grammar_unescape_json_string(
      fn_fields[0].value, host_allocator, out_named_storage,
      out_named_function));
  if (out_named_function->size == 0) {
    iree_allocator_free(host_allocator, *out_named_storage);
    *out_named_storage = NULL;
    *out_named_function = iree_string_view_empty();
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tool_choice function name must be nonempty");
  }
  *out_kind = LOOM_GRAMMAR_TC_NAMED;
  return iree_ok_status();
}

iree_status_t loom_serve_text_grammar_request_compile(
    const loom_serve_text_chat_t* chat, uint64_t format_flags,
    iree_allocator_t host_allocator,
    loom_serve_text_grammar_program_t** out_program,
    loom_serve_text_grammar_state_t** out_state) {
  if (out_program) *out_program = NULL;
  if (out_state) *out_state = NULL;
  if (!chat || !out_program || !out_state) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "null grammar request compile argument");
  }

  // 1. Parse parallel_tool_calls (defaults to true).
  bool parallel_tool_calls = true;
  if (chat->structured.has_parallel_tool_calls) {
    const iree_json_value_type_t ptc_type =
        (iree_json_value_type_t)chat->structured.parallel_tool_calls_type;
    if (ptc_type == IREE_JSON_VALUE_TYPE_TRUE) {
      parallel_tool_calls = true;
    } else if (ptc_type == IREE_JSON_VALUE_TYPE_FALSE) {
      parallel_tool_calls = false;
    } else if (ptc_type != IREE_JSON_VALUE_TYPE_NULL) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "chat field 'parallel_tool_calls' must be boolean");
    }
  }

  // 2. Parse response_format & tool_choice.
  loom_grammar_rf_kind_t rf_kind = LOOM_GRAMMAR_RF_TEXT;
  iree_string_view_t rf_schema_json = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_grammar_parse_response_format(
      chat, host_allocator, &rf_kind, &rf_schema_json));

  loom_grammar_tc_kind_t tc_kind = LOOM_GRAMMAR_TC_AUTO;
  char* named_storage = NULL;
  iree_string_view_t named_function = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_grammar_parse_tool_choice(
      chat, host_allocator, &tc_kind, &named_storage, &named_function));

  // 3. Parse declared tools and check strictness flags.
  loom_serve_text_tool_schemas_t schemas = {0};
  iree_status_t status = iree_ok_status();
  if (chat->tool_schemas.size > 0) {
    status = loom_serve_text_tool_schemas_initialize(
        chat->tool_schemas, host_allocator, &schemas);
  }
  bool any_strict_tool = false;
  for (iree_host_size_t i = 0; i < schemas.count && iree_status_is_ok(status);
       ++i) {
    if (schemas.values[i].strict_invalid) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "tool '%.*s' field 'strict' must be boolean",
          (int)schemas.values[i].name.size, schemas.values[i].name.data);
      break;
    }
    if (schemas.values[i].strict) {
      any_strict_tool = true;
      if (schemas.values[i].parameters_invalid) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "strict tool '%.*s' parameters must be a JSON Schema object",
            (int)schemas.values[i].name.size, schemas.values[i].name.data);
        break;
      }
    }
  }

  // 4. Cross-field conflict validation.
  const bool rf_is_json = rf_kind == LOOM_GRAMMAR_RF_JSON_OBJECT ||
                          rf_kind == LOOM_GRAMMAR_RF_JSON_SCHEMA;
  const bool tc_is_forced =
      tc_kind == LOOM_GRAMMAR_TC_REQUIRED || tc_kind == LOOM_GRAMMAR_TC_NAMED;
  if (iree_status_is_ok(status) && rf_is_json && tc_is_forced) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "response_format JSON mode cannot be combined with forced tool_choice");
  }
  if (iree_status_is_ok(status) && tc_kind == LOOM_GRAMMAR_TC_REQUIRED &&
      schemas.count == 0) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "tool_choice 'required' requires at least one declared tool");
  }
  if (iree_status_is_ok(status) && tc_kind == LOOM_GRAMMAR_TC_NAMED) {
    const loom_serve_text_chat_tool_t* target =
        loom_serve_text_tool_schemas_find(&schemas, named_function);
    if (!target) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "tool_choice function '%.*s' is not declared in tools",
          (int)named_function.size, named_function.data);
    } else if (target->parameters_invalid) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "tool '%.*s' parameters must be a JSON Schema object",
          (int)named_function.size, named_function.data);
    }
  }

  // 5. Determine thinking wrapper compatibility.
  const bool allow_thinking =
      (format_flags & LOOM_SERVE_TEXT_LOGIT_MASK_FORMAT_THINK) != 0 &&
      chat->policy != NULL &&
      chat->policy->reasoning.support == LOOM_SERVE_REASONING_SUPPORTED &&
      chat->output.initial_state != 0;

  // 6. Activate grammar ONLY when constrained decoding is requested.
  loom_serve_text_grammar_program_t* program = NULL;
  loom_serve_text_grammar_state_t* state = NULL;
  if (iree_status_is_ok(status)) {
    if (rf_kind == LOOM_GRAMMAR_RF_JSON_SCHEMA) {
      status = loom_serve_text_grammar_compile_json_schema(
          rf_schema_json, allow_thinking, host_allocator, &program);
    } else if (rf_kind == LOOM_GRAMMAR_RF_JSON_OBJECT) {
      status = loom_serve_text_grammar_compile_json_object(
          allow_thinking, host_allocator, &program);
    } else if (tc_is_forced ||
               (tc_kind == LOOM_GRAMMAR_TC_AUTO && any_strict_tool)) {
      if ((format_flags & LOOM_SERVE_TEXT_LOGIT_MASK_FORMAT_QWEN_XML) == 0) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "model logit-mask ABI does not advertise Qwen XML tool support");
      } else {
        loom_serve_text_tool_spec_t* specs = NULL;
        status = iree_allocator_malloc_array(
            host_allocator, schemas.count, sizeof(*specs), (void**)&specs);
        if (iree_status_is_ok(status)) {
          for (iree_host_size_t i = 0; i < schemas.count; ++i) {
            specs[i] = (loom_serve_text_tool_spec_t){
                .name = schemas.values[i].name,
                .parameters_schema_json = schemas.values[i].parameters,
                .strict = schemas.values[i].strict,
            };
          }
          const loom_serve_text_tool_choice_mode_t qwen_mode =
              tc_kind == LOOM_GRAMMAR_TC_REQUIRED
                  ? LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED
              : tc_kind == LOOM_GRAMMAR_TC_NAMED
                  ? LOOM_SERVE_TEXT_TOOL_CHOICE_NAMED
                  : LOOM_SERVE_TEXT_TOOL_CHOICE_AUTO;
          status = loom_serve_text_grammar_compile_qwen_tools(
              specs, schemas.count, qwen_mode, named_function,
              parallel_tool_calls, allow_thinking, /*strict_all_tools=*/false,
              host_allocator, &program);
          iree_allocator_free(host_allocator, specs);
        }
      }
    }
  }

  if (iree_status_is_ok(status) && program != NULL) {
    status = loom_serve_text_grammar_state_create(program, host_allocator,
                                                  &state);
  }

  loom_serve_text_tool_schemas_deinitialize(&schemas);
  iree_allocator_free(host_allocator, named_storage);

  if (!iree_status_is_ok(status)) {
    loom_serve_text_grammar_state_destroy(state);
    loom_serve_text_grammar_program_destroy(program);
    return status;
  }

  *out_program = program;
  *out_state = state;
  return iree_ok_status();
}
