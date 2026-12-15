// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/json_schema.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"

#define LOOM_SCHEMA_MAX_DEPTH 64u
#define LOOM_SCHEMA_MAX_REPEAT 256u
#define LOOM_SCHEMA_MAX_DEFS 256u
#define LOOM_SCHEMA_MAX_PROPS 256u
#define LOOM_SCHEMA_MAX_VISITS 4096u
#define LOOM_SCHEMA_INVALID_RULE UINT32_MAX

//===----------------------------------------------------------------------===//
// Strict JSON Helpers
//===----------------------------------------------------------------------===//

// Translates iree_json depth-limit RESOURCE_EXHAUSTED into INVALID_ARGUMENT so
// client-supplied schema complexity maps to HTTP 400 rather than HTTP 503.
static inline iree_status_t loom_normalize_json_status(iree_status_t status) {
  if (iree_status_is_resource_exhausted(status)) {
    iree_status_ignore(status);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "JSON schema nesting depth exceeds maximum");
  }
  return status;
}

static inline bool loom_is_json_ws(char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static iree_string_view_t loom_trim_json_ws(iree_string_view_t sv) {
  while (sv.size > 0 && loom_is_json_ws(sv.data[0])) {
    sv.data++;
    sv.size--;
  }
  while (sv.size > 0 && loom_is_json_ws(sv.data[sv.size - 1])) {
    sv.size--;
  }
  return sv;
}

// Validates that |raw| is a single complete UTF-8 JSON object with no trailing
// tokens or comments.
static iree_status_t loom_validate_root_json_object(
    iree_string_view_t raw, iree_string_view_t* out_object) {
  if (!iree_unicode_utf8_validate(raw)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema is not valid UTF-8");
  }
  iree_string_view_t trimmed = loom_trim_json_ws(raw);
  if (trimmed.size == 0 || trimmed.data[0] != '{') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "JSON schema must be a JSON object");
  }
  iree_string_view_t cursor = trimmed;
  iree_string_view_t obj = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      loom_normalize_json_status(iree_json_consume_object(&cursor, &obj)));
  cursor = loom_trim_json_ws(cursor);
  if (cursor.size != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing content after JSON schema object");
  }
  *out_object = obj;
  return iree_ok_status();
}

// Appends |raw_utf8| as an RFC 8259 JSON quoted string literal into |builder|.
// When |forbid_xml_close| is true and |raw_utf8| contains "</parameter>",
// escapes '<' as "\u003c" so XML framing in tool_xml.c is never broken.
static iree_status_t loom_append_json_quoted_string(
    iree_string_builder_t* builder, iree_string_view_t raw_utf8,
    bool forbid_xml_close) {
  const bool escape_lt =
      forbid_xml_close &&
      iree_string_view_find(raw_utf8, IREE_SV("</parameter>"), 0) !=
          IREE_STRING_VIEW_NPOS;
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "\""));
  for (iree_host_size_t i = 0; i < raw_utf8.size; ++i) {
    const uint8_t c = (uint8_t)raw_utf8.data[i];
    switch (c) {
      case '"':
        IREE_RETURN_IF_ERROR(
            iree_string_builder_append_cstring(builder, "\\\""));
        break;
      case '\\':
        IREE_RETURN_IF_ERROR(
            iree_string_builder_append_cstring(builder, "\\\\"));
        break;
      case '\b':
        IREE_RETURN_IF_ERROR(
            iree_string_builder_append_cstring(builder, "\\b"));
        break;
      case '\f':
        IREE_RETURN_IF_ERROR(
            iree_string_builder_append_cstring(builder, "\\f"));
        break;
      case '\n':
        IREE_RETURN_IF_ERROR(
            iree_string_builder_append_cstring(builder, "\\n"));
        break;
      case '\r':
        IREE_RETURN_IF_ERROR(
            iree_string_builder_append_cstring(builder, "\\r"));
        break;
      case '\t':
        IREE_RETURN_IF_ERROR(
            iree_string_builder_append_cstring(builder, "\\t"));
        break;
      default:
        if (c < 0x20u || (escape_lt && c == '<')) {
          IREE_RETURN_IF_ERROR(
              iree_string_builder_append_format(builder, "\\u%04x", c));
        } else {
          IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
              builder, iree_make_string_view((const char*)&raw_utf8.data[i], 1)));
        }
        break;
    }
  }
  return iree_string_builder_append_cstring(builder, "\"");
}

// Unescapes a JSON string value (without surrounding quotes) into |out|.
static iree_status_t loom_unescape_into_builder(iree_string_view_t escaped,
                                                iree_string_builder_t* out) {
  iree_string_builder_reset(out);
  if (escaped.size == 0) return iree_ok_status();
  if (iree_string_view_find_char(escaped, '\\', 0) == IREE_STRING_VIEW_NPOS) {
    return iree_string_builder_append_string(out, escaped);
  }
  char* buf = NULL;
  iree_host_size_t cap = 0;
  IREE_RETURN_IF_ERROR(
      iree_string_builder_reserve_for_append(out, escaped.size, &buf, &cap));
  iree_host_size_t len = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(escaped, cap, buf, &len));
  iree_string_builder_commit_append(out, len);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Compiler State & Shared Primitive Rules
//===----------------------------------------------------------------------===//

typedef struct loom_schema_def_t {
  char* name;
  iree_host_size_t name_len;
  bool is_definitions;  // false = #/$defs/, true = #/definitions/
  iree_string_view_t schema_json;
  uint32_t compiled_rule;
  bool compiled;
  bool in_progress;
  uint32_t entered_guard_epoch;

  // Memoized Qwen XML parameter hint & string compilation caches.
  bool xml_hints_known;
  bool xml_hints_in_progress;
  uint32_t xml_hints;
  bool xml_str_compiled;
  bool xml_str_in_progress;
  uint32_t xml_str_rule;
  bool xml_str_unconstrained;
  bool xml_str_skip_branch;
} loom_schema_def_t;

typedef struct loom_schema_compiler_t {
  iree_allocator_t allocator;
  loom_serve_text_grammar_builder_t builder;

  // True when compiling JSON values embedded inside Qwen XML <parameter=...>.
  bool forbid_xml_param_close;
  // Total compilation node/reference visit budget (prevents DAG CPU DoS).
  uint32_t visit_count;

  // Guard epoch for distinguishing guarded recursive $ref from unguarded cycles.
  uint32_t guard_epoch;
  uint32_t next_guard_epoch;

  // Local $defs / definitions table for the current schema document.
  loom_schema_def_t* defs;
  iree_host_size_t def_count;
  iree_host_size_t def_capacity;

  // Lazily-built shared rules (LOOM_SCHEMA_INVALID_RULE if not yet created).
  uint32_t rule_ws;
  uint32_t rule_opt_nl;
  uint32_t rule_opt_crlf;
  uint32_t rule_null;
  uint32_t rule_bool;
  uint32_t rule_digits_star;
  uint32_t rule_int;
  uint32_t rule_number;
  uint32_t rule_string;
  uint32_t rule_utf8_multibyte;
  uint32_t rule_json_char;
  uint32_t rule_json_char_no_nl;
  uint32_t rule_xml_bounded_char;
  uint32_t rule_any_value;
  uint32_t rule_any_object;
  uint32_t rule_any_array;
  uint32_t rule_xml_param_name;
} loom_schema_compiler_t;

static inline iree_status_t loom_compiler_consume_visit(
    loom_schema_compiler_t* c) {
  if (++c->visit_count > LOOM_SCHEMA_MAX_VISITS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema complexity exceeds maximum visit budget (%u)",
                            LOOM_SCHEMA_MAX_VISITS);
  }
  return iree_ok_status();
}

static void loom_compiler_initialize(iree_allocator_t allocator,
                                     loom_schema_compiler_t* c) {
  memset(c, 0, sizeof(*c));
  c->allocator = allocator;
  loom_serve_text_grammar_builder_initialize(allocator, &c->builder);
  c->guard_epoch = 1;
  c->next_guard_epoch = 1;
  c->rule_ws = LOOM_SCHEMA_INVALID_RULE;
  c->rule_opt_nl = LOOM_SCHEMA_INVALID_RULE;
  c->rule_opt_crlf = LOOM_SCHEMA_INVALID_RULE;
  c->rule_null = LOOM_SCHEMA_INVALID_RULE;
  c->rule_bool = LOOM_SCHEMA_INVALID_RULE;
  c->rule_digits_star = LOOM_SCHEMA_INVALID_RULE;
  c->rule_int = LOOM_SCHEMA_INVALID_RULE;
  c->rule_number = LOOM_SCHEMA_INVALID_RULE;
  c->rule_string = LOOM_SCHEMA_INVALID_RULE;
  c->rule_utf8_multibyte = LOOM_SCHEMA_INVALID_RULE;
  c->rule_json_char = LOOM_SCHEMA_INVALID_RULE;
  c->rule_json_char_no_nl = LOOM_SCHEMA_INVALID_RULE;
  c->rule_xml_bounded_char = LOOM_SCHEMA_INVALID_RULE;
  c->rule_any_value = LOOM_SCHEMA_INVALID_RULE;
  c->rule_any_object = LOOM_SCHEMA_INVALID_RULE;
  c->rule_any_array = LOOM_SCHEMA_INVALID_RULE;
  c->rule_xml_param_name = LOOM_SCHEMA_INVALID_RULE;
}

static void loom_compiler_clear_defs(loom_schema_compiler_t* c) {
  for (iree_host_size_t i = 0; i < c->def_count; ++i) {
    iree_allocator_free(c->allocator, c->defs[i].name);
  }
  c->def_count = 0;
  c->guard_epoch = ++c->next_guard_epoch;
}

static void loom_compiler_deinitialize(loom_schema_compiler_t* c) {
  loom_compiler_clear_defs(c);
  iree_allocator_free(c->allocator, c->defs);
  loom_serve_text_grammar_builder_deinitialize(&c->builder);
  memset(c, 0, sizeof(*c));
}

static iree_status_t loom_get_rule_ws(loom_schema_compiler_t* c,
                                      uint32_t* out_rule) {
  if (c->rule_ws != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = c->rule_ws;
    return iree_ok_status();
  }
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  loom_serve_text_grammar_char_class_t cc;
  loom_serve_text_grammar_char_class_clear(&cc);
  loom_serve_text_grammar_char_class_set(&cc, ' ');
  loom_serve_text_grammar_char_class_set(&cc, '\t');
  loom_serve_text_grammar_char_class_set(&cc, '\r');
  loom_serve_text_grammar_char_class_set(&cc, '\n');
  loom_serve_text_grammar_elem_t ws_star;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class_star(
      &c->builder, &cc, &ws_star));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, &ws_star, 1));
  c->rule_ws = r;
  *out_rule = r;
  return iree_ok_status();
}

static iree_status_t loom_get_rule_opt_nl(loom_schema_compiler_t* c,
                                          uint32_t* out_rule) {
  if (c->rule_opt_nl != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = c->rule_opt_nl;
    return iree_ok_status();
  }
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  loom_serve_text_grammar_elem_t nl;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("\n"), &nl));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, &nl, 1));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, NULL, 0));
  c->rule_opt_nl = r;
  *out_rule = r;
  return iree_ok_status();
}

static iree_status_t loom_get_rule_opt_crlf(loom_schema_compiler_t* c,
                                            uint32_t* out_rule) {
  if (c->rule_opt_crlf != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = c->rule_opt_crlf;
    return iree_ok_status();
  }
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  loom_serve_text_grammar_elem_t crlf;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("\r\n"), &crlf));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, &crlf, 1));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, NULL, 0));
  c->rule_opt_crlf = r;
  *out_rule = r;
  return iree_ok_status();
}

static iree_status_t loom_get_rule_null(loom_schema_compiler_t* c,
                                        uint32_t* out_rule) {
  if (c->rule_null != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = c->rule_null;
    return iree_ok_status();
  }
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  loom_serve_text_grammar_elem_t lit;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("null"), &lit));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, &lit, 1));
  c->rule_null = r;
  *out_rule = r;
  return iree_ok_status();
}

static iree_status_t loom_get_rule_bool(loom_schema_compiler_t* c,
                                        uint32_t* out_rule) {
  if (c->rule_bool != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = c->rule_bool;
    return iree_ok_status();
  }
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  loom_serve_text_grammar_elem_t t_lit, f_lit;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("true"), &t_lit));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("false"), &f_lit));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, &t_lit, 1));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, &f_lit, 1));
  c->rule_bool = r;
  *out_rule = r;
  return iree_ok_status();
}

static iree_status_t loom_get_rule_digits_star(loom_schema_compiler_t* c,
                                               uint32_t* out_rule) {
  if (c->rule_digits_star != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = c->rule_digits_star;
    return iree_ok_status();
  }
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  loom_serve_text_grammar_char_class_t cc;
  loom_serve_text_grammar_char_class_clear(&cc);
  loom_serve_text_grammar_char_class_set_range(&cc, '0', '9');
  loom_serve_text_grammar_elem_t dig_star;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class_star(
      &c->builder, &cc, &dig_star));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, &dig_star, 1));
  c->rule_digits_star = r;
  *out_rule = r;
  return iree_ok_status();
}

static iree_status_t loom_get_rule_int(loom_schema_compiler_t* c,
                                       uint32_t* out_rule) {
  if (c->rule_int != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = c->rule_int;
    return iree_ok_status();
  }
  uint32_t digits_star = 0;
  IREE_RETURN_IF_ERROR(loom_get_rule_digits_star(c, &digits_star));
  uint32_t uint_rule = 0, int_rule = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &uint_rule));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &int_rule));

  loom_serve_text_grammar_elem_t zero_lit, minus_lit, dig19;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("0"), &zero_lit));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("-"), &minus_lit));
  loom_serve_text_grammar_char_class_t cc19;
  loom_serve_text_grammar_char_class_clear(&cc19);
  loom_serve_text_grammar_char_class_set_range(&cc19, '1', '9');
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
      &c->builder, &cc19, &dig19));

  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, uint_rule, &zero_lit, 1));
  loom_serve_text_grammar_elem_t pos_seq[] = {
      dig19, loom_serve_text_grammar_elem_rule_ref(digits_star)};
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, uint_rule, pos_seq, 2));

  loom_serve_text_grammar_elem_t neg_seq[] = {
      minus_lit, loom_serve_text_grammar_elem_rule_ref(uint_rule)};
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, int_rule, neg_seq, 2));
  loom_serve_text_grammar_elem_t pos_ref =
      loom_serve_text_grammar_elem_rule_ref(uint_rule);
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, int_rule, &pos_ref, 1));

  c->rule_int = int_rule;
  *out_rule = int_rule;
  return iree_ok_status();
}

static iree_status_t loom_get_rule_number(loom_schema_compiler_t* c,
                                          uint32_t* out_rule) {
  if (c->rule_number != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = c->rule_number;
    return iree_ok_status();
  }
  uint32_t int_rule = 0, digits_star = 0;
  IREE_RETURN_IF_ERROR(loom_get_rule_int(c, &int_rule));
  IREE_RETURN_IF_ERROR(loom_get_rule_digits_star(c, &digits_star));

  uint32_t frac_rule = 0, exp_rule = 0, sign_rule = 0, num_rule = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &frac_rule));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &sign_rule));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &exp_rule));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &num_rule));

  loom_serve_text_grammar_char_class_t cc09, cce, ccs;
  loom_serve_text_grammar_char_class_clear(&cc09);
  loom_serve_text_grammar_char_class_set_range(&cc09, '0', '9');
  loom_serve_text_grammar_char_class_clear(&cce);
  loom_serve_text_grammar_char_class_set(&cce, 'e');
  loom_serve_text_grammar_char_class_set(&cce, 'E');
  loom_serve_text_grammar_char_class_clear(&ccs);
  loom_serve_text_grammar_char_class_set(&ccs, '+');
  loom_serve_text_grammar_char_class_set(&ccs, '-');

  loom_serve_text_grammar_elem_t dot, dig, e_ch, s_ch;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("."), &dot));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
      &c->builder, &cc09, &dig));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
      &c->builder, &cce, &e_ch));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
      &c->builder, &ccs, &s_ch));

  loom_serve_text_grammar_elem_t frac_seq[] = {
      dot, dig, loom_serve_text_grammar_elem_rule_ref(digits_star)};
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, frac_rule, frac_seq, 3));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, frac_rule, NULL, 0));

  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, sign_rule, &s_ch, 1));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, sign_rule, NULL, 0));

  loom_serve_text_grammar_elem_t exp_seq[] = {
      e_ch, loom_serve_text_grammar_elem_rule_ref(sign_rule), dig,
      loom_serve_text_grammar_elem_rule_ref(digits_star)};
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, exp_rule, exp_seq, 4));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, exp_rule, NULL, 0));

  loom_serve_text_grammar_elem_t num_seq[] = {
      loom_serve_text_grammar_elem_rule_ref(int_rule),
      loom_serve_text_grammar_elem_rule_ref(frac_rule),
      loom_serve_text_grammar_elem_rule_ref(exp_rule)};
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, num_rule, num_seq, 3));

  c->rule_number = num_rule;
  *out_rule = num_rule;
  return iree_ok_status();
}

static iree_status_t loom_get_rule_string(loom_schema_compiler_t* c,
                                          uint32_t* out_rule) {
  if (c->rule_string != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = c->rule_string;
    return iree_ok_status();
  }
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  loom_serve_text_grammar_elem_t q;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("\""), &q));
  loom_serve_text_grammar_elem_t seq[] = {
      q, loom_serve_text_grammar_elem_json_string_body(
             c->forbid_xml_param_close)};
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, seq, 2));
  c->rule_string = r;
  *out_rule = r;
  return iree_ok_status();
}

static iree_status_t loom_make_range_elem(
    loom_schema_compiler_t* c, uint8_t lo, uint8_t hi,
    loom_serve_text_grammar_elem_t* out_elem) {
  loom_serve_text_grammar_char_class_t cc;
  loom_serve_text_grammar_char_class_clear(&cc);
  loom_serve_text_grammar_char_class_set_range(&cc, lo, hi);
  return loom_serve_text_grammar_builder_make_char_class(&c->builder, &cc,
                                                         out_elem);
}

// Matches one valid RFC 3629 multi-byte UTF-8 scalar (2, 3, or 4 bytes).
static iree_status_t loom_get_rule_utf8_multibyte(loom_schema_compiler_t* c,
                                                  uint32_t* out_rule) {
  if (c->rule_utf8_multibyte != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = c->rule_utf8_multibyte;
    return iree_ok_status();
  }
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  loom_serve_text_grammar_elem_t cont, lead2, e0, e0c, lead3, ed, edc, f0, f0c,
      lead4, f4, f4c;
  IREE_RETURN_IF_ERROR(loom_make_range_elem(c, 0x80u, 0xBFu, &cont));
  IREE_RETURN_IF_ERROR(loom_make_range_elem(c, 0xC2u, 0xDFu, &lead2));
  IREE_RETURN_IF_ERROR(loom_make_range_elem(c, 0xE0u, 0xE0u, &e0));
  IREE_RETURN_IF_ERROR(loom_make_range_elem(c, 0xA0u, 0xBFu, &e0c));
  {
    loom_serve_text_grammar_char_class_t cc;
    loom_serve_text_grammar_char_class_clear(&cc);
    loom_serve_text_grammar_char_class_set_range(&cc, 0xE1u, 0xECu);
    loom_serve_text_grammar_char_class_set_range(&cc, 0xEEu, 0xEFu);
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
        &c->builder, &cc, &lead3));
  }
  IREE_RETURN_IF_ERROR(loom_make_range_elem(c, 0xEDu, 0xEDu, &ed));
  IREE_RETURN_IF_ERROR(loom_make_range_elem(c, 0x80u, 0x9Fu, &edc));
  IREE_RETURN_IF_ERROR(loom_make_range_elem(c, 0xF0u, 0xF0u, &f0));
  IREE_RETURN_IF_ERROR(loom_make_range_elem(c, 0x90u, 0xBFu, &f0c));
  IREE_RETURN_IF_ERROR(loom_make_range_elem(c, 0xF1u, 0xF3u, &lead4));
  IREE_RETURN_IF_ERROR(loom_make_range_elem(c, 0xF4u, 0xF4u, &f4));
  IREE_RETURN_IF_ERROR(loom_make_range_elem(c, 0x80u, 0x8Fu, &f4c));

  loom_serve_text_grammar_elem_t s2[] = {lead2, cont};
  loom_serve_text_grammar_elem_t s3a[] = {e0, e0c, cont};
  loom_serve_text_grammar_elem_t s3b[] = {lead3, cont, cont};
  loom_serve_text_grammar_elem_t s3c[] = {ed, edc, cont};
  loom_serve_text_grammar_elem_t s4a[] = {f0, f0c, cont, cont};
  loom_serve_text_grammar_elem_t s4b[] = {lead4, cont, cont, cont};
  loom_serve_text_grammar_elem_t s4c[] = {f4, f4c, cont, cont};

  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, s2, 2));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, s3a, 3));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, s3b, 3));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, s3c, 3));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, s4a, 4));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, s4b, 4));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, s4c, 4));

  c->rule_utf8_multibyte = r;
  *out_rule = r;
  return iree_ok_status();
}

// Matches one RFC 8259 JSON string character (unescaped ASCII, escape, or
// valid multi-byte UTF-8).
static iree_status_t loom_get_rule_json_char(loom_schema_compiler_t* c,
                                             bool exclude_newline_escape,
                                             uint32_t* out_rule) {
  uint32_t* slot =
      exclude_newline_escape ? &c->rule_json_char_no_nl : &c->rule_json_char;
  if (*slot != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = *slot;
    return iree_ok_status();
  }
  uint32_t utf8_mb = 0;
  IREE_RETURN_IF_ERROR(loom_get_rule_utf8_multibyte(c, &utf8_mb));
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));

  // Alt 0: printable ASCII (including 0x7F) excluding '"', '\\' (and '<' in XML JSON).
  loom_serve_text_grammar_char_class_t safe_ascii;
  loom_serve_text_grammar_char_class_clear(&safe_ascii);
  loom_serve_text_grammar_char_class_set_range(&safe_ascii, 0x20u, 0x7Fu);
  safe_ascii.words['"' >> 5] &= ~(1u << ('"' & 31u));
  safe_ascii.words['\\' >> 5] &= ~(1u << ('\\' & 31u));
  if (c->forbid_xml_param_close) {
    safe_ascii.words['<' >> 5] &= ~(1u << ('<' & 31u));
  }
  loom_serve_text_grammar_elem_t ascii_e;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
      &c->builder, &safe_ascii, &ascii_e));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, &ascii_e, 1));

  // Alt 1: single-char JSON escape.
  loom_serve_text_grammar_elem_t bslash, esc_ch;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("\\"), &bslash));
  loom_serve_text_grammar_char_class_t esc_cc;
  loom_serve_text_grammar_char_class_clear(&esc_cc);
  loom_serve_text_grammar_char_class_set(&esc_cc, '"');
  loom_serve_text_grammar_char_class_set(&esc_cc, '\\');
  loom_serve_text_grammar_char_class_set(&esc_cc, '/');
  loom_serve_text_grammar_char_class_set(&esc_cc, 'b');
  loom_serve_text_grammar_char_class_set(&esc_cc, 'f');
  loom_serve_text_grammar_char_class_set(&esc_cc, 'r');
  loom_serve_text_grammar_char_class_set(&esc_cc, 't');
  if (!exclude_newline_escape) {
    loom_serve_text_grammar_char_class_set(&esc_cc, 'n');
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
      &c->builder, &esc_cc, &esc_ch));
  loom_serve_text_grammar_elem_t esc_seq[] = {bslash, esc_ch};
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, esc_seq, 2));

  // Alt 2: valid \uXXXX (non-surrogate BMP or UTF-16 surrogate pair), when not
  // excluding newline escape.
  if (!exclude_newline_escape) {
    loom_serve_text_grammar_elem_t u_lit, hex_e, non_d_e, d_e, d07_e, hi_e,
        lo_e;
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
        &c->builder, IREE_SV("\\u"), &u_lit));
    loom_serve_text_grammar_char_class_t hex_cc, non_d_cc, d_cc, d07_cc, hi_cc,
        lo_cc;
    loom_serve_text_grammar_char_class_clear(&hex_cc);
    loom_serve_text_grammar_char_class_set_range(&hex_cc, '0', '9');
    loom_serve_text_grammar_char_class_set_range(&hex_cc, 'a', 'f');
    loom_serve_text_grammar_char_class_set_range(&hex_cc, 'A', 'F');
    non_d_cc = hex_cc;
    non_d_cc.words['d' >> 5] &= ~(1u << ('d' & 31u));
    non_d_cc.words['D' >> 5] &= ~(1u << ('D' & 31u));
    loom_serve_text_grammar_char_class_clear(&d_cc);
    loom_serve_text_grammar_char_class_set(&d_cc, 'd');
    loom_serve_text_grammar_char_class_set(&d_cc, 'D');
    loom_serve_text_grammar_char_class_clear(&d07_cc);
    loom_serve_text_grammar_char_class_set_range(&d07_cc, '0', '7');
    loom_serve_text_grammar_char_class_clear(&hi_cc);
    loom_serve_text_grammar_char_class_set_range(&hi_cc, '8', '9');
    loom_serve_text_grammar_char_class_set_range(&hi_cc, 'a', 'b');
    loom_serve_text_grammar_char_class_set_range(&hi_cc, 'A', 'B');
    loom_serve_text_grammar_char_class_clear(&lo_cc);
    loom_serve_text_grammar_char_class_set_range(&lo_cc, 'c', 'f');
    loom_serve_text_grammar_char_class_set_range(&lo_cc, 'C', 'F');

    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
        &c->builder, &hex_cc, &hex_e));
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
        &c->builder, &non_d_cc, &non_d_e));
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
        &c->builder, &d_cc, &d_e));
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
        &c->builder, &d07_cc, &d07_e));
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
        &c->builder, &hi_cc, &hi_e));
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
        &c->builder, &lo_cc, &lo_e));

    loom_serve_text_grammar_elem_t u_bmp1[] = {u_lit, non_d_e, hex_e, hex_e,
                                               hex_e};
    loom_serve_text_grammar_elem_t u_bmp2[] = {u_lit, d_e, d07_e, hex_e, hex_e};
    loom_serve_text_grammar_elem_t u_pair[] = {u_lit, d_e,   hi_e,  hex_e,
                                               hex_e, u_lit, d_e,   lo_e,
                                               hex_e, hex_e};
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, r, u_bmp1, 5));
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, r, u_bmp2, 5));
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, r, u_pair, 10));
  } else if (c->forbid_xml_param_close) {
    // Allow \u003c for '<' even in '.' rule under XML JSON mode.
    loom_serve_text_grammar_elem_t lt_esc;
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
        &c->builder, IREE_SV("\\u003c"), &lt_esc));
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, r, &lt_esc, 1));
  }

  // Alt 3: valid 2/3/4-byte UTF-8.
  loom_serve_text_grammar_elem_t mb_ref =
      loom_serve_text_grammar_elem_rule_ref(utf8_mb);
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, &mb_ref, 1));

  *slot = r;
  *out_rule = r;
  return iree_ok_status();
}

// Matches one char in a length-bounded or '.' XML string parameter:
// printable ASCII excluding '<' (and excluding \r/\n so tool_xml framing strip
// cannot change length), plus '\t' and multi-byte UTF-8.
static iree_status_t loom_get_rule_xml_bounded_char(loom_schema_compiler_t* c,
                                                    uint32_t* out_rule) {
  if (c->rule_xml_bounded_char != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = c->rule_xml_bounded_char;
    return iree_ok_status();
  }
  uint32_t utf8_mb = 0;
  IREE_RETURN_IF_ERROR(loom_get_rule_utf8_multibyte(c, &utf8_mb));
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  loom_serve_text_grammar_char_class_t cc;
  loom_serve_text_grammar_char_class_clear(&cc);
  loom_serve_text_grammar_char_class_set_range(&cc, 0x20u, 0x7Eu);
  loom_serve_text_grammar_char_class_set(&cc, '\t');
  cc.words['<' >> 5] &= ~(1u << ('<' & 31u));
  loom_serve_text_grammar_elem_t ascii_e;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
      &c->builder, &cc, &ascii_e));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, &ascii_e, 1));
  loom_serve_text_grammar_elem_t mb_ref =
      loom_serve_text_grammar_elem_rule_ref(utf8_mb);
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, &mb_ref, 1));
  c->rule_xml_bounded_char = r;
  *out_rule = r;
  return iree_ok_status();
}

static iree_status_t loom_get_rule_any_json(loom_schema_compiler_t* c) {
  if (c->rule_any_value != LOOM_SCHEMA_INVALID_RULE) return iree_ok_status();
  uint32_t ws = 0, s_r = 0, n_r = 0, b_r = 0, null_r = 0;
  IREE_RETURN_IF_ERROR(loom_get_rule_ws(c, &ws));
  IREE_RETURN_IF_ERROR(loom_get_rule_string(c, &s_r));
  IREE_RETURN_IF_ERROR(loom_get_rule_number(c, &n_r));
  IREE_RETURN_IF_ERROR(loom_get_rule_bool(c, &b_r));
  IREE_RETURN_IF_ERROR(loom_get_rule_null(c, &null_r));

  uint32_t val_r = 0, obj_r = 0, obj_tail = 0, arr_r = 0, arr_tail = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &val_r));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &obj_r));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &obj_tail));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &arr_r));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &arr_tail));

  loom_serve_text_grammar_elem_t lb, rb, lbr, rbr, colon, comma;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("{"), &lb));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("}"), &rb));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("["), &lbr));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("]"), &rbr));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV(":"), &colon));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV(","), &comma));

  const loom_serve_text_grammar_elem_t ws_e =
      loom_serve_text_grammar_elem_rule_ref(ws);
  const loom_serve_text_grammar_elem_t s_e =
      loom_serve_text_grammar_elem_rule_ref(s_r);
  const loom_serve_text_grammar_elem_t v_e =
      loom_serve_text_grammar_elem_rule_ref(val_r);

  // obj_tail ::= ws "," ws string ws ":" ws val obj_tail | eps
  loom_serve_text_grammar_elem_t ot_seq[] = {
      ws_e, comma, ws_e, s_e, ws_e, colon, ws_e, v_e,
      loom_serve_text_grammar_elem_rule_ref(obj_tail)};
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, obj_tail, ot_seq, 9));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, obj_tail, NULL, 0));

  // obj ::= "{" ws "}" | "{" ws string ws ":" ws val obj_tail ws "}"
  loom_serve_text_grammar_elem_t obj_empty[] = {lb, ws_e, rb};
  loom_serve_text_grammar_elem_t obj_nonempty[] = {
      lb, ws_e, s_e, ws_e, colon, ws_e, v_e,
      loom_serve_text_grammar_elem_rule_ref(obj_tail), ws_e, rb};
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, obj_r, obj_empty, 3));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, obj_r, obj_nonempty, 10));

  // arr_tail ::= ws "," ws val arr_tail | eps
  loom_serve_text_grammar_elem_t at_seq[] = {
      ws_e, comma, ws_e, v_e, loom_serve_text_grammar_elem_rule_ref(arr_tail)};
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, arr_tail, at_seq, 5));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, arr_tail, NULL, 0));

  // arr ::= "[" ws "]" | "[" ws val arr_tail ws "]"
  loom_serve_text_grammar_elem_t arr_empty[] = {lbr, ws_e, rbr};
  loom_serve_text_grammar_elem_t arr_nonempty[] = {
      lbr, ws_e, v_e, loom_serve_text_grammar_elem_rule_ref(arr_tail), ws_e,
      rbr};
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, arr_r, arr_empty, 3));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
      &c->builder, arr_r, arr_nonempty, 6));

  // val ::= obj | arr | string | number | bool | null
  const uint32_t refs[] = {obj_r, arr_r, s_r, n_r, b_r, null_r};
  for (size_t i = 0; i < IREE_ARRAYSIZE(refs); ++i) {
    loom_serve_text_grammar_elem_t e =
        loom_serve_text_grammar_elem_rule_ref(refs[i]);
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, val_r, &e, 1));
  }

  c->rule_any_value = val_r;
  c->rule_any_object = obj_r;
  c->rule_any_array = arr_r;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Regex Pattern Compiler (Recursive Descent -> CFG Rules)
//===----------------------------------------------------------------------===//

typedef struct loom_regex_parser_t {
  loom_schema_compiler_t* c;
  const char* data;
  iree_host_size_t size;
  iree_host_size_t pos;
  bool xml_mode;
  bool saw_nl;
  bool saw_cr;
  uint32_t depth;
} loom_regex_parser_t;

static inline bool loom_regex_is_supported_punct_escape(uint8_t esc) {
  if (esc < 0x20u || esc > 0x7Eu) return false;
  if ((esc >= '0' && esc <= '9') || (esc >= 'A' && esc <= 'Z') ||
      (esc >= 'a' && esc <= 'z')) {
    return false;
  }
  return true;
}

static iree_status_t loom_regex_parse_alt(loom_regex_parser_t* p,
                                          uint32_t* out_rule);

static iree_status_t loom_regex_make_literal_char(
    loom_regex_parser_t* p, uint8_t ch, uint32_t* out_rule) {
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&p->c->builder, &r));
  loom_serve_text_grammar_elem_t elem;
  if (!p->xml_mode) {
    switch (ch) {
      case '"':
        IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
            &p->c->builder, IREE_SV("\\\""), &elem));
        break;
      case '\\':
        IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
            &p->c->builder, IREE_SV("\\\\"), &elem));
        break;
      case '\n':
        IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
            &p->c->builder, IREE_SV("\\n"), &elem));
        break;
      case '\r':
        IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
            &p->c->builder, IREE_SV("\\r"), &elem));
        break;
      case '\t':
        IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
            &p->c->builder, IREE_SV("\\t"), &elem));
        break;
      default: {
        if (ch < 0x20u || (p->c->forbid_xml_param_close && ch == '<')) {
          char ubuf[8];
          int n = snprintf(ubuf, sizeof(ubuf), "\\u%04x", ch);
          IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
              &p->c->builder, iree_make_string_view(ubuf, (iree_host_size_t)n),
              &elem));
        } else {
          char c = (char)ch;
          IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
              &p->c->builder, iree_make_string_view(&c, 1), &elem));
        }
        break;
      }
    }
  } else {
    if (ch == 0u) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "NUL byte disallowed in XML regex pattern");
    }
    if (ch == '<') {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "literal '<' is not supported in Qwen XML parameter regex patterns");
    }
    if (ch == '\n') p->saw_nl = true;
    if (ch == '\r') p->saw_cr = true;
    char c = (char)ch;
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
        &p->c->builder, iree_make_string_view(&c, 1), &elem));
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&p->c->builder, r, &elem, 1));
  *out_rule = r;
  return iree_ok_status();
}

static iree_status_t loom_regex_emit_char_class_rule(
    loom_regex_parser_t* p, const loom_serve_text_grammar_char_class_t* raw_cc,
    bool allow_multibyte_utf8, const uint32_t* extra_utf8_cps,
    iree_host_size_t extra_utf8_count, uint32_t* out_rule) {
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&p->c->builder, &r));
  bool has_any = false;

  if (!p->xml_mode) {
    loom_serve_text_grammar_char_class_t safe;
    loom_serve_text_grammar_char_class_clear(&safe);
    bool any_safe = false;
    for (uint32_t b = 0x20u; b <= 0x7Fu; ++b) {
      if (b == '"' || b == '\\') continue;
      if (p->c->forbid_xml_param_close && b == '<') continue;
      if (loom_serve_text_grammar_char_class_test(raw_cc, (uint8_t)b)) {
        loom_serve_text_grammar_char_class_set(&safe, (uint8_t)b);
        any_safe = true;
      }
    }
    if (any_safe) {
      loom_serve_text_grammar_elem_t e;
      IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
          &p->c->builder, &safe, &e));
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_add_alt(&p->c->builder, r, &e, 1));
      has_any = true;
    }
    if (p->c->forbid_xml_param_close &&
        loom_serve_text_grammar_char_class_test(raw_cc, '<')) {
      loom_serve_text_grammar_elem_t e;
      IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
          &p->c->builder, IREE_SV("\\u003c"), &e));
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_add_alt(&p->c->builder, r, &e, 1));
      has_any = true;
    }
    // Emit JSON escape alternatives for special chars included in class.
    const struct {
      uint8_t ch;
      const char* esc;
    } kEscs[] = {{'"', "\\\""}, {'\\', "\\\\"}, {'\t', "\\t"},
                 {'\n', "\\n"}, {'\r', "\\r"},  {'\f', "\\f"}};
    for (size_t i = 0; i < IREE_ARRAYSIZE(kEscs); ++i) {
      if (loom_serve_text_grammar_char_class_test(raw_cc, kEscs[i].ch)) {
        loom_serve_text_grammar_elem_t e;
        IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
            &p->c->builder, iree_make_cstring_view(kEscs[i].esc), &e));
        IREE_RETURN_IF_ERROR(
            loom_serve_text_grammar_builder_add_alt(&p->c->builder, r, &e, 1));
        has_any = true;
      }
    }
  } else {
    loom_serve_text_grammar_char_class_t safe;
    loom_serve_text_grammar_char_class_clear(&safe);
    bool any_safe = false;
    for (uint32_t b = 1u; b <= 0x7Fu; ++b) {
      if (b == '<' || b == '\r' || b == '\n') continue;
      if (loom_serve_text_grammar_char_class_test(raw_cc, (uint8_t)b)) {
        loom_serve_text_grammar_char_class_set(&safe, (uint8_t)b);
        any_safe = true;
      }
    }
    if (any_safe) {
      loom_serve_text_grammar_elem_t e;
      IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class(
          &p->c->builder, &safe, &e));
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_add_alt(&p->c->builder, r, &e, 1));
      has_any = true;
    }
  }

  if (allow_multibyte_utf8) {
    uint32_t mb = 0;
    IREE_RETURN_IF_ERROR(loom_get_rule_utf8_multibyte(p->c, &mb));
    loom_serve_text_grammar_elem_t e =
        loom_serve_text_grammar_elem_rule_ref(mb);
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&p->c->builder, r, &e, 1));
    has_any = true;
  } else if (extra_utf8_count > 0) {
    for (iree_host_size_t i = 0; i < extra_utf8_count; ++i) {
      char ubuf[4];
      const int ulen = iree_unicode_utf8_encode(extra_utf8_cps[i], ubuf);
      if (ulen <= 0) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "invalid Unicode codepoint in regex class");
      }
      loom_serve_text_grammar_elem_t e;
      IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
          &p->c->builder, iree_make_string_view(ubuf, (iree_host_size_t)ulen),
          &e));
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_add_alt(&p->c->builder, r, &e, 1));
      has_any = true;
    }
  }

  if (!has_any) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "empty regex character class");
  }
  *out_rule = r;
  return iree_ok_status();
}

static void loom_regex_add_shorthand(loom_serve_text_grammar_char_class_t* cc,
                                     char kind) {
  switch (kind) {
    case 'd':
      loom_serve_text_grammar_char_class_set_range(cc, '0', '9');
      break;
    case 'D':
      for (uint32_t b = 0x20u; b <= 0x7Eu; ++b) {
        if (b < '0' || b > '9') {
          loom_serve_text_grammar_char_class_set(cc, (uint8_t)b);
        }
      }
      break;
    case 'w':
      loom_serve_text_grammar_char_class_set_range(cc, '0', '9');
      loom_serve_text_grammar_char_class_set_range(cc, 'A', 'Z');
      loom_serve_text_grammar_char_class_set_range(cc, 'a', 'z');
      loom_serve_text_grammar_char_class_set(cc, '_');
      break;
    case 'W':
      for (uint32_t b = 0x20u; b <= 0x7Eu; ++b) {
        const bool is_w = (b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z') ||
                          (b >= 'a' && b <= 'z') || b == '_';
        if (!is_w) loom_serve_text_grammar_char_class_set(cc, (uint8_t)b);
      }
      break;
    case 's':
      loom_serve_text_grammar_char_class_set(cc, ' ');
      loom_serve_text_grammar_char_class_set(cc, '\t');
      loom_serve_text_grammar_char_class_set(cc, '\r');
      loom_serve_text_grammar_char_class_set(cc, '\n');
      break;
    case 'S':
      for (uint32_t b = 0x21u; b <= 0x7Eu; ++b) {
        loom_serve_text_grammar_char_class_set(cc, (uint8_t)b);
      }
      break;
    default:
      break;
  }
}

static iree_status_t loom_regex_push_utf8_cp(iree_allocator_t alloc,
                                             uint32_t** cps,
                                             iree_host_size_t* count,
                                             iree_host_size_t* cap,
                                             uint32_t cp) {
  for (iree_host_size_t i = 0; i < *count; ++i) {
    if ((*cps)[i] == cp) return iree_ok_status();
  }
  if (*count >= LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "regex non-ASCII character class exceeds maximum codepoints");
  }
  if (*count + 1 > *cap) {
    IREE_RETURN_IF_ERROR(
        iree_allocator_grow_array(alloc, *count + 1, sizeof(**cps), cap,
                                  (void**)cps));
  }
  (*cps)[(*count)++] = cp;
  return iree_ok_status();
}

static iree_status_t loom_regex_read_bracket_cp(loom_regex_parser_t* p,
                                                bool allow_shorthand,
                                                bool* out_is_shorthand,
                                                char* out_shorthand,
                                                uint32_t* out_cp) {
  *out_is_shorthand = false;
  *out_shorthand = 0;
  *out_cp = 0;
  if (p->pos >= p->size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unterminated regex character class");
  }
  const uint8_t ch = (uint8_t)p->data[p->pos];
  if (ch == '\\') {
    p->pos++;
    if (p->pos >= p->size) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unterminated escape in regex character class");
    }
    const uint8_t esc = (uint8_t)p->data[p->pos++];
    if (esc == 'd' || esc == 'D' || esc == 'w' || esc == 'W' || esc == 's' ||
        esc == 'S') {
      if (!allow_shorthand) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "shorthand class '\\%c' cannot be a range endpoint", (char)esc);
      }
      *out_is_shorthand = true;
      *out_shorthand = (char)esc;
      return iree_ok_status();
    }
    if (esc == 'n') {
      *out_cp = '\n';
      return iree_ok_status();
    }
    if (esc == 'r') {
      *out_cp = '\r';
      return iree_ok_status();
    }
    if (esc == 't') {
      *out_cp = '\t';
      return iree_ok_status();
    }
    if (esc == 'f') {
      *out_cp = '\f';
      return iree_ok_status();
    }
    if (loom_regex_is_supported_punct_escape(esc)) {
      *out_cp = esc;
      return iree_ok_status();
    }
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported regex escape '\\%c' in character class",
                            (char)esc);
  }
  if (ch >= 0x80u) {
    iree_string_view_t rem =
        iree_make_string_view(p->data + p->pos, p->size - p->pos);
    iree_host_size_t adv = 0;
    const uint32_t cp = iree_unicode_utf8_decode(rem, &adv);
    if (cp == IREE_UNICODE_REPLACEMENT_CHAR && adv == 1) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid UTF-8 in regex character class");
    }
    p->pos += adv;
    *out_cp = cp;
    return iree_ok_status();
  }
  p->pos++;
  *out_cp = ch;
  return iree_ok_status();
}

static iree_status_t loom_regex_parse_bracket(loom_regex_parser_t* p,
                                              uint32_t* out_rule) {
  // Caller verified p->data[p->pos] == '['.
  p->pos++;
  bool negated = false;
  if (p->pos < p->size && p->data[p->pos] == '^') {
    negated = true;
    p->pos++;
  }
  loom_serve_text_grammar_char_class_t cc;
  loom_serve_text_grammar_char_class_clear(&cc);
  bool allow_mb = false;
  bool first = true;
  bool closed = false;
  uint32_t* mb_cps = NULL;
  iree_host_size_t mb_count = 0;
  iree_host_size_t mb_cap = 0;
  iree_status_t status = iree_ok_status();

  while (p->pos < p->size && iree_status_is_ok(status)) {
    if (p->data[p->pos] == ']' && !first) {
      p->pos++;
      closed = true;
      break;
    }
    first = false;
    bool is_short = false;
    char short_ch = 0;
    uint32_t lo_cp = 0;
    status = loom_regex_read_bracket_cp(p, /*allow_shorthand=*/true, &is_short,
                                        &short_ch, &lo_cp);
    if (!iree_status_is_ok(status)) break;
    if (is_short) {
      loom_regex_add_shorthand(&cc, short_ch);
      if (short_ch == 'D' || short_ch == 'W' || short_ch == 'S') {
        allow_mb = true;
      }
      continue;
    }

    // Check for range lo-hi.
    if (p->pos + 1 < p->size && p->data[p->pos] == '-' &&
        p->data[p->pos + 1] != ']') {
      p->pos++;  // consume '-'
      bool hi_short = false;
      char hi_short_ch = 0;
      uint32_t hi_cp = 0;
      status = loom_regex_read_bracket_cp(p, /*allow_shorthand=*/false,
                                          &hi_short, &hi_short_ch, &hi_cp);
      if (!iree_status_is_ok(status)) break;
      if (lo_cp > hi_cp) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "invalid regex character range");
        break;
      }
      if (hi_cp < 0x80u) {
        loom_serve_text_grammar_char_class_set_range(&cc, (uint8_t)lo_cp,
                                                     (uint8_t)hi_cp);
      } else if (negated) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "negated non-ASCII regex character class is not supported");
        break;
      } else if (hi_cp - lo_cp > LOOM_SCHEMA_MAX_REPEAT) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "non-ASCII regex character range exceeds maximum span");
        break;
      } else {
        for (uint32_t cp = lo_cp; cp <= hi_cp && iree_status_is_ok(status);
             ++cp) {
          if (cp < 0x80u) {
            loom_serve_text_grammar_char_class_set(&cc, (uint8_t)cp);
          } else {
            status = loom_regex_push_utf8_cp(p->c->allocator, &mb_cps,
                                             &mb_count, &mb_cap, cp);
          }
        }
      }
    } else {
      if (lo_cp < 0x80u) {
        loom_serve_text_grammar_char_class_set(&cc, (uint8_t)lo_cp);
      } else if (negated) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "negated non-ASCII regex character class is not supported");
        break;
      } else {
        status = loom_regex_push_utf8_cp(p->c->allocator, &mb_cps, &mb_count,
                                         &mb_cap, lo_cp);
      }
    }
  }

  if (iree_status_is_ok(status) && !closed) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unclosed '[' in regex pattern");
  }

  if (iree_status_is_ok(status)) {
    if (negated) {
      loom_serve_text_grammar_char_class_t inv;
      loom_serve_text_grammar_char_class_clear(&inv);
      for (uint32_t b = 0x20u; b <= 0x7Fu; ++b) {
        if (!loom_serve_text_grammar_char_class_test(&cc, (uint8_t)b)) {
          loom_serve_text_grammar_char_class_set(&inv, (uint8_t)b);
        }
      }
      if (!loom_serve_text_grammar_char_class_test(&cc, '\t')) {
        loom_serve_text_grammar_char_class_set(&inv, '\t');
      }
      status = loom_regex_emit_char_class_rule(p, &inv, /*allow_multibyte=*/true,
                                               NULL, 0, out_rule);
    } else {
      status = loom_regex_emit_char_class_rule(p, &cc, allow_mb, mb_cps,
                                               mb_count, out_rule);
    }
  }
  iree_allocator_free(p->c->allocator, mb_cps);
  return status;
}

static iree_status_t loom_regex_parse_atom(loom_regex_parser_t* p,
                                           uint32_t* out_rule) {
  if (p->pos >= p->size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unexpected end of regex");
  }
  const uint8_t ch = (uint8_t)p->data[p->pos];
  if (ch == '*' || ch == '+' || ch == '?' || ch == '{') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "nothing to repeat in regex pattern");
  }
  if (ch == '(') {
    if (++p->depth > LOOM_SCHEMA_MAX_DEPTH) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "regex nesting too deep");
    }
    p->pos++;
    // Optional non-capturing group (?:...).
    if (p->pos + 1 < p->size && p->data[p->pos] == '?' &&
        p->data[p->pos + 1] == ':') {
      p->pos += 2;
    }
    IREE_RETURN_IF_ERROR(loom_regex_parse_alt(p, out_rule));
    if (p->pos >= p->size || p->data[p->pos] != ')') {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unclosed '(' in regex pattern");
    }
    p->pos++;
    p->depth--;
    return iree_ok_status();
  }
  if (ch == '[') {
    return loom_regex_parse_bracket(p, out_rule);
  }
  if (ch == '.') {
    p->pos++;
    if (p->xml_mode) {
      return loom_get_rule_xml_bounded_char(p->c, out_rule);
    }
    return loom_get_rule_json_char(p->c, /*exclude_newline_escape=*/true,
                                   out_rule);
  }
  if (ch == '\\') {
    p->pos++;
    if (p->pos >= p->size) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "trailing backslash in regex pattern");
    }
    const uint8_t esc = (uint8_t)p->data[p->pos++];
    if (esc == 'd' || esc == 'D' || esc == 'w' || esc == 'W' || esc == 's' ||
        esc == 'S') {
      loom_serve_text_grammar_char_class_t cc;
      loom_serve_text_grammar_char_class_clear(&cc);
      loom_regex_add_shorthand(&cc, (char)esc);
      const bool mb = (esc == 'D' || esc == 'W' || esc == 'S');
      return loom_regex_emit_char_class_rule(p, &cc, mb, NULL, 0, out_rule);
    }
    if (esc == 'n') return loom_regex_make_literal_char(p, '\n', out_rule);
    if (esc == 'r') return loom_regex_make_literal_char(p, '\r', out_rule);
    if (esc == 't') return loom_regex_make_literal_char(p, '\t', out_rule);
    if (esc == 'f') return loom_regex_make_literal_char(p, '\f', out_rule);
    if (loom_regex_is_supported_punct_escape(esc)) {
      return loom_regex_make_literal_char(p, esc, out_rule);
    }
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported regex escape '\\%c'", (char)esc);
  }
  // Multi-byte UTF-8 literal inside regex.
  if (ch >= 0x80u) {
    const iree_host_size_t start = p->pos;
    iree_string_view_t rem =
        iree_make_string_view(p->data + start, p->size - start);
    iree_host_size_t adv = 0;
    const uint32_t cp = iree_unicode_utf8_decode(rem, &adv);
    if (cp == IREE_UNICODE_REPLACEMENT_CHAR && adv == 1) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid UTF-8 in regex pattern");
    }
    p->pos += adv;
    uint32_t r = 0;
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_alloc_rule(&p->c->builder, &r));
    loom_serve_text_grammar_elem_t e;
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
        &p->c->builder, iree_make_string_view(p->data + start, adv), &e));
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&p->c->builder, r, &e, 1));
    *out_rule = r;
    return iree_ok_status();
  }
  p->pos++;
  return loom_regex_make_literal_char(p, ch, out_rule);
}

// Builds a rule repeating |item_rule| between |min_rep| and |max_rep| times
// (or unbounded if |!has_max|).
static iree_status_t loom_build_repeat_rule(loom_schema_compiler_t* c,
                                            uint32_t item_rule,
                                            uint32_t min_rep, bool has_max,
                                            uint32_t max_rep,
                                            uint32_t* out_rule) {
  if (has_max && min_rep > max_rep) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "repeat min exceeds max");
  }
  if (min_rep > LOOM_SCHEMA_MAX_REPEAT ||
      (has_max && max_rep > LOOM_SCHEMA_MAX_REPEAT)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "repeat bound exceeds maximum (%u)",
                            LOOM_SCHEMA_MAX_REPEAT);
  }
  const loom_serve_text_grammar_elem_t item_ref =
      loom_serve_text_grammar_elem_rule_ref(item_rule);

  // Build tail rule for optional / unbounded repetitions after min_rep.
  uint32_t tail_rule = LOOM_SCHEMA_INVALID_RULE;
  if (!has_max) {
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_alloc_rule(&c->builder, &tail_rule));
    loom_serve_text_grammar_elem_t seq[] = {
        item_ref, loom_serve_text_grammar_elem_rule_ref(tail_rule)};
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
        &c->builder, tail_rule, seq, 2));
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
        &c->builder, tail_rule, NULL, 0));
  } else if (max_rep > min_rep) {
    const uint32_t opt_count = max_rep - min_rep;
    uint32_t prev = LOOM_SCHEMA_INVALID_RULE;
    for (uint32_t k = 0; k < opt_count; ++k) {
      uint32_t cur = 0;
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_alloc_rule(&c->builder, &cur));
      if (prev == LOOM_SCHEMA_INVALID_RULE) {
        IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
            &c->builder, cur, &item_ref, 1));
      } else {
        loom_serve_text_grammar_elem_t seq[] = {
            item_ref, loom_serve_text_grammar_elem_rule_ref(prev)};
        IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
            &c->builder, cur, seq, 2));
      }
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_add_alt(&c->builder, cur, NULL, 0));
      prev = cur;
    }
    tail_rule = prev;
  }

  if (min_rep == 0 && tail_rule != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = tail_rule;
    return iree_ok_status();
  }

  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  const iree_host_size_t seq_len =
      min_rep + (tail_rule != LOOM_SCHEMA_INVALID_RULE ? 1u : 0u);
  if (seq_len == 0) {
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, r, NULL, 0));
    *out_rule = r;
    return iree_ok_status();
  }
  loom_serve_text_grammar_elem_t seq[LOOM_SCHEMA_MAX_REPEAT + 1];
  for (uint32_t i = 0; i < min_rep; ++i) seq[i] = item_ref;
  if (tail_rule != LOOM_SCHEMA_INVALID_RULE) {
    seq[min_rep] = loom_serve_text_grammar_elem_rule_ref(tail_rule);
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, seq, seq_len));
  *out_rule = r;
  return iree_ok_status();
}

static iree_status_t loom_regex_parse_uint(loom_regex_parser_t* p,
                                           uint32_t* out_val,
                                           bool* out_had_digits) {
  uint32_t val = 0;
  *out_had_digits = false;
  while (p->pos < p->size && p->data[p->pos] >= '0' && p->data[p->pos] <= '9') {
    *out_had_digits = true;
    const uint32_t d = (uint32_t)(p->data[p->pos++] - '0');
    if (val > 100000u) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "regex quantifier overflow");
    }
    val = val * 10u + d;
  }
  *out_val = val;
  return iree_ok_status();
}

static iree_status_t loom_regex_parse_quantified(loom_regex_parser_t* p,
                                                 uint32_t* out_rule) {
  uint32_t atom = 0;
  IREE_RETURN_IF_ERROR(loom_regex_parse_atom(p, &atom));
  if (p->pos >= p->size) {
    *out_rule = atom;
    return iree_ok_status();
  }
  const char q = p->data[p->pos];
  if (q == '*') {
    p->pos++;
    if (p->pos < p->size && p->data[p->pos] == '?') p->pos++;
    return loom_build_repeat_rule(p->c, atom, 0, false, 0, out_rule);
  }
  if (q == '+') {
    p->pos++;
    if (p->pos < p->size && p->data[p->pos] == '?') p->pos++;
    return loom_build_repeat_rule(p->c, atom, 1, false, 0, out_rule);
  }
  if (q == '?') {
    p->pos++;
    if (p->pos < p->size && p->data[p->pos] == '?') p->pos++;
    return loom_build_repeat_rule(p->c, atom, 0, true, 1, out_rule);
  }
  if (q == '{') {
    p->pos++;
    uint32_t lo = 0, hi = 0;
    bool has_lo = false, has_comma = false, has_hi = false;
    IREE_RETURN_IF_ERROR(loom_regex_parse_uint(p, &lo, &has_lo));
    if (!has_lo) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid regex '{...}' quantifier");
    }
    if (p->pos < p->size && p->data[p->pos] == ',') {
      has_comma = true;
      p->pos++;
      IREE_RETURN_IF_ERROR(loom_regex_parse_uint(p, &hi, &has_hi));
    }
    if (p->pos >= p->size || p->data[p->pos] != '}') {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unclosed '{' quantifier in regex");
    }
    p->pos++;
    if (p->pos < p->size && p->data[p->pos] == '?') p->pos++;
    if (!has_comma) {
      return loom_build_repeat_rule(p->c, atom, lo, true, lo, out_rule);
    }
    if (!has_hi) {
      return loom_build_repeat_rule(p->c, atom, lo, false, 0, out_rule);
    }
    if (lo > hi) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "regex quantifier min > max");
    }
    return loom_build_repeat_rule(p->c, atom, lo, true, hi, out_rule);
  }
  *out_rule = atom;
  return iree_ok_status();
}

static iree_status_t loom_regex_parse_concat(loom_regex_parser_t* p,
                                             uint32_t* out_rule) {
  loom_serve_text_grammar_elem_t* elems = NULL;
  iree_host_size_t count = 0;
  iree_host_size_t cap = 0;
  iree_status_t status = iree_ok_status();

  // Allow a single leading '^' anchor only at top-level branch start.
  if (p->pos < p->size && p->data[p->pos] == '^') {
    if (p->depth != 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "mid-expression '^' anchor is not supported");
    }
    p->pos++;
  }

  while (p->pos < p->size && iree_status_is_ok(status)) {
    const char ch = p->data[p->pos];
    if (ch == '|' || ch == ')') break;
    if (ch == '^') {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "mid-branch '^' anchor is not supported");
      break;
    }
    if (ch == '$') {
      // Allow a single trailing '$' anchor only at top-level branch end.
      if (p->depth != 0 ||
          (p->pos + 1 < p->size && p->data[p->pos + 1] != '|')) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "mid-branch '$' anchor is not supported");
        break;
      }
      p->pos++;
      break;
    }
    uint32_t part = 0;
    status = loom_regex_parse_quantified(p, &part);
    if (!iree_status_is_ok(status)) break;
    if (count + 1 > cap) {
      status = iree_allocator_grow_array(p->c->allocator, count + 1,
                                         sizeof(*elems), &cap, (void**)&elems);
      if (!iree_status_is_ok(status)) break;
    }
    elems[count++] = loom_serve_text_grammar_elem_rule_ref(part);
  }

  uint32_t r = 0;
  if (iree_status_is_ok(status)) {
    if (count == 1) {
      r = elems[0].value;
    } else {
      status = loom_serve_text_grammar_builder_alloc_rule(&p->c->builder, &r);
      if (iree_status_is_ok(status)) {
        status = loom_serve_text_grammar_builder_add_alt(&p->c->builder, r,
                                                         elems, count);
      }
    }
  }
  iree_allocator_free(p->c->allocator, elems);
  if (iree_status_is_ok(status)) *out_rule = r;
  return status;
}

static iree_status_t loom_regex_parse_alt(loom_regex_parser_t* p,
                                          uint32_t* out_rule) {
  uint32_t first = 0;
  IREE_RETURN_IF_ERROR(loom_regex_parse_concat(p, &first));
  if (p->pos >= p->size || p->data[p->pos] != '|') {
    *out_rule = first;
    return iree_ok_status();
  }
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&p->c->builder, &r));
  loom_serve_text_grammar_elem_t e0 =
      loom_serve_text_grammar_elem_rule_ref(first);
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&p->c->builder, r, &e0, 1));
  while (p->pos < p->size && p->data[p->pos] == '|') {
    p->pos++;
    uint32_t branch = 0;
    IREE_RETURN_IF_ERROR(loom_regex_parse_concat(p, &branch));
    loom_serve_text_grammar_elem_t eb =
        loom_serve_text_grammar_elem_rule_ref(branch);
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&p->c->builder, r, &eb, 1));
  }
  *out_rule = r;
  return iree_ok_status();
}

static iree_status_t loom_compile_regex(loom_schema_compiler_t* c,
                                        iree_string_view_t pattern,
                                        bool xml_mode, bool* out_saw_nl,
                                        bool* out_saw_cr, uint32_t* out_rule) {
  loom_regex_parser_t p = {
      .c = c,
      .data = pattern.data,
      .size = pattern.size,
      .pos = 0,
      .xml_mode = xml_mode,
      .saw_nl = false,
      .saw_cr = false,
      .depth = 0,
  };
  uint32_t body = 0;
  IREE_RETURN_IF_ERROR(loom_regex_parse_alt(&p, &body));
  if (p.pos != p.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unexpected ')' or trailing syntax in regex");
  }
  if (out_saw_nl) *out_saw_nl = p.saw_nl;
  if (out_saw_cr) *out_saw_cr = p.saw_cr;
  *out_rule = body;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// JSON Schema Parsing & Compilation
//===----------------------------------------------------------------------===//

enum loom_schema_type_bits_e {
  LOOM_SCHEMA_TYPE_NONE = 0u,
  LOOM_SCHEMA_TYPE_OBJECT = 1u << 0,
  LOOM_SCHEMA_TYPE_ARRAY = 1u << 1,
  LOOM_SCHEMA_TYPE_STRING = 1u << 2,
  LOOM_SCHEMA_TYPE_INTEGER = 1u << 3,
  LOOM_SCHEMA_TYPE_NUMBER = 1u << 4,
  LOOM_SCHEMA_TYPE_BOOLEAN = 1u << 5,
  LOOM_SCHEMA_TYPE_NULL = 1u << 6,
};

static uint32_t loom_parse_type_name(iree_string_view_t name) {
  if (iree_string_view_equal(name, IREE_SV("object")))
    return LOOM_SCHEMA_TYPE_OBJECT;
  if (iree_string_view_equal(name, IREE_SV("array")))
    return LOOM_SCHEMA_TYPE_ARRAY;
  if (iree_string_view_equal(name, IREE_SV("string")))
    return LOOM_SCHEMA_TYPE_STRING;
  if (iree_string_view_equal(name, IREE_SV("integer")))
    return LOOM_SCHEMA_TYPE_INTEGER;
  if (iree_string_view_equal(name, IREE_SV("number")))
    return LOOM_SCHEMA_TYPE_NUMBER;
  if (iree_string_view_equal(name, IREE_SV("boolean")))
    return LOOM_SCHEMA_TYPE_BOOLEAN;
  if (iree_string_view_equal(name, IREE_SV("null")))
    return LOOM_SCHEMA_TYPE_NULL;
  return LOOM_SCHEMA_TYPE_NONE;
}

typedef struct loom_parsed_schema_t {
  bool has_type;
  uint32_t type_bits;

  bool has_ref;
  iree_string_view_t ref_raw;

  bool has_const;
  iree_json_value_type_t const_type;
  iree_string_view_t const_value;

  bool has_enum;
  iree_string_view_t enum_array;

  bool has_any_of;
  iree_string_view_t any_of_array;

  bool has_one_of;
  iree_string_view_t one_of_array;

  bool has_all_of;
  iree_string_view_t all_of_array;

  bool has_nullable;
  bool nullable;

  bool has_minimum;
  double minimum;
  bool has_maximum;
  double maximum;
  bool has_exclusive_min_num;
  double exclusive_min_num;
  bool has_exclusive_max_num;
  double exclusive_max_num;
  bool exclusive_min_bool;
  bool exclusive_max_bool;

  bool has_properties;
  iree_string_view_t properties_obj;

  bool has_required;
  iree_string_view_t required_array;

  bool has_additional_properties;
  iree_json_value_type_t additional_properties_type;
  iree_string_view_t additional_properties_value;

  bool has_items;
  iree_json_value_type_t items_type;
  iree_string_view_t items_value;

  bool has_prefix_items;
  iree_string_view_t prefix_items_array;

  bool has_min_items;
  int64_t min_items;
  bool has_max_items;
  int64_t max_items;

  bool has_min_length;
  int64_t min_length;
  bool has_max_length;
  int64_t max_length;

  bool has_pattern;
  iree_string_view_t pattern_raw;

  bool has_defs;
  iree_string_view_t defs_obj;
  bool has_definitions;
  iree_string_view_t definitions_obj;
} loom_parsed_schema_t;

typedef struct loom_type_array_ctx_t {
  uint32_t type_bits;
  iree_host_size_t count;
} loom_type_array_ctx_t;

static iree_status_t loom_visit_type_array(void* user_data,
                                           iree_host_size_t index,
                                           iree_json_value_type_t type,
                                           iree_string_view_t value) {
  (void)index;
  loom_type_array_ctx_t* ctx = (loom_type_array_ctx_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_STRING) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema 'type' array entries must be strings");
  }
  const uint32_t bit = loom_parse_type_name(value);
  if (bit == LOOM_SCHEMA_TYPE_NONE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unknown JSON Schema type '%.*s'", (int)value.size,
                            value.data);
  }
  ctx->type_bits |= bit;
  ctx->count++;
  return iree_ok_status();
}

static iree_status_t loom_parse_nonneg_int(iree_string_view_t raw,
                                           const char* field_name,
                                           int64_t* out_val) {
  int64_t v = 0;
  if (!iree_status_is_ok(iree_json_parse_int64(raw, &v)) || v < 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema '%s' must be a non-negative integer",
                            field_name);
  }
  *out_val = v;
  return iree_ok_status();
}

static iree_status_t loom_parse_json_double(iree_string_view_t raw,
                                            const char* field_name,
                                            double* out_val) {
  if (raw.size == 0 || raw.size >= 128) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema '%s' must be a valid finite number",
                            field_name);
  }
  char buf[128];
  memcpy(buf, raw.data, raw.size);
  buf[raw.size] = '\0';
  char* end = NULL;
  const double v = strtod(buf, &end);
  if (!end || end != buf + raw.size || !isfinite(v)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema '%s' must be a valid finite number",
                            field_name);
  }
  *out_val = v;
  return iree_ok_status();
}

static iree_status_t loom_visit_schema_member(void* user_data,
                                              iree_string_view_t key,
                                              iree_json_value_type_t type,
                                              iree_string_view_t value) {
  loom_parsed_schema_t* ps = (loom_parsed_schema_t*)user_data;

  if (iree_string_view_equal(key, IREE_SV("type"))) {
    ps->has_type = true;
    if (type == IREE_JSON_VALUE_TYPE_STRING) {
      const uint32_t bit = loom_parse_type_name(value);
      if (bit == LOOM_SCHEMA_TYPE_NONE) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "unknown JSON Schema type '%.*s'",
                                (int)value.size, value.data);
      }
      ps->type_bits = bit;
    } else if (type == IREE_JSON_VALUE_TYPE_ARRAY) {
      loom_type_array_ctx_t ctx = {0, 0};
      IREE_RETURN_IF_ERROR(
          iree_json_enumerate_array_typed(value, loom_visit_type_array, &ctx));
      if (ctx.count == 0) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "schema 'type' array must not be empty");
      }
      ps->type_bits = ctx.type_bits;
    } else {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'type' must be a string or string array");
    }
  } else if (iree_string_view_equal(key, IREE_SV("$ref"))) {
    if (type != IREE_JSON_VALUE_TYPE_STRING) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema '$ref' must be a string");
    }
    ps->has_ref = true;
    ps->ref_raw = value;
  } else if (iree_string_view_equal(key, IREE_SV("const"))) {
    ps->has_const = true;
    ps->const_type = type;
    ps->const_value = value;
  } else if (iree_string_view_equal(key, IREE_SV("enum"))) {
    if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'enum' must be an array");
    }
    iree_host_size_t len = 0;
    IREE_RETURN_IF_ERROR(iree_json_array_length(value, &len));
    if (len == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'enum' must not be empty");
    }
    ps->has_enum = true;
    ps->enum_array = value;
  } else if (iree_string_view_equal(key, IREE_SV("anyOf"))) {
    if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'anyOf' must be an array");
    }
    iree_host_size_t len = 0;
    IREE_RETURN_IF_ERROR(iree_json_array_length(value, &len));
    if (len == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'anyOf' must not be empty");
    }
    ps->has_any_of = true;
    ps->any_of_array = value;
  } else if (iree_string_view_equal(key, IREE_SV("oneOf"))) {
    if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'oneOf' must be an array");
    }
    iree_host_size_t len = 0;
    IREE_RETURN_IF_ERROR(iree_json_array_length(value, &len));
    if (len == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'oneOf' must not be empty");
    }
    ps->has_one_of = true;
    ps->one_of_array = value;
  } else if (iree_string_view_equal(key, IREE_SV("allOf"))) {
    if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'allOf' must be an array");
    }
    iree_host_size_t len = 0;
    IREE_RETURN_IF_ERROR(
        loom_normalize_json_status(iree_json_array_length(value, &len)));
    if (len == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'allOf' must not be empty");
    }
    ps->has_all_of = true;
    ps->all_of_array = value;
  } else if (iree_string_view_equal(key, IREE_SV("nullable"))) {
    if (type != IREE_JSON_VALUE_TYPE_TRUE &&
        type != IREE_JSON_VALUE_TYPE_FALSE) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'nullable' must be a boolean");
    }
    ps->has_nullable = true;
    ps->nullable = (type == IREE_JSON_VALUE_TYPE_TRUE);
  } else if (iree_string_view_equal(key, IREE_SV("minimum"))) {
    if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'minimum' must be a number");
    }
    IREE_RETURN_IF_ERROR(
        loom_parse_json_double(value, "minimum", &ps->minimum));
    ps->has_minimum = true;
  } else if (iree_string_view_equal(key, IREE_SV("maximum"))) {
    if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'maximum' must be a number");
    }
    IREE_RETURN_IF_ERROR(
        loom_parse_json_double(value, "maximum", &ps->maximum));
    ps->has_maximum = true;
  } else if (iree_string_view_equal(key, IREE_SV("exclusiveMinimum"))) {
    if (type == IREE_JSON_VALUE_TYPE_NUMBER) {
      IREE_RETURN_IF_ERROR(loom_parse_json_double(value, "exclusiveMinimum",
                                                  &ps->exclusive_min_num));
      ps->has_exclusive_min_num = true;
    } else if (type == IREE_JSON_VALUE_TYPE_TRUE ||
               type == IREE_JSON_VALUE_TYPE_FALSE) {
      ps->exclusive_min_bool = (type == IREE_JSON_VALUE_TYPE_TRUE);
    } else {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "schema 'exclusiveMinimum' must be a number or boolean");
    }
  } else if (iree_string_view_equal(key, IREE_SV("exclusiveMaximum"))) {
    if (type == IREE_JSON_VALUE_TYPE_NUMBER) {
      IREE_RETURN_IF_ERROR(loom_parse_json_double(value, "exclusiveMaximum",
                                                  &ps->exclusive_max_num));
      ps->has_exclusive_max_num = true;
    } else if (type == IREE_JSON_VALUE_TYPE_TRUE ||
               type == IREE_JSON_VALUE_TYPE_FALSE) {
      ps->exclusive_max_bool = (type == IREE_JSON_VALUE_TYPE_TRUE);
    } else {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "schema 'exclusiveMaximum' must be a number or boolean");
    }
  } else if (iree_string_view_equal(key, IREE_SV("properties"))) {
    if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'properties' must be an object");
    }
    ps->has_properties = true;
    ps->properties_obj = value;
  } else if (iree_string_view_equal(key, IREE_SV("required"))) {
    if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'required' must be an array");
    }
    ps->has_required = true;
    ps->required_array = value;
  } else if (iree_string_view_equal(key, IREE_SV("additionalProperties"))) {
    if (type != IREE_JSON_VALUE_TYPE_TRUE &&
        type != IREE_JSON_VALUE_TYPE_FALSE &&
        type != IREE_JSON_VALUE_TYPE_OBJECT) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "schema 'additionalProperties' must be a boolean or object");
    }
    ps->has_additional_properties = true;
    ps->additional_properties_type = type;
    ps->additional_properties_value = value;
  } else if (iree_string_view_equal(key, IREE_SV("items"))) {
    if (type != IREE_JSON_VALUE_TYPE_OBJECT &&
        type != IREE_JSON_VALUE_TYPE_TRUE &&
        type != IREE_JSON_VALUE_TYPE_FALSE) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'items' must be an object or boolean");
    }
    ps->has_items = true;
    ps->items_type = type;
    ps->items_value = value;
  } else if (iree_string_view_equal(key, IREE_SV("prefixItems"))) {
    if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'prefixItems' must be an array");
    }
    ps->has_prefix_items = true;
    ps->prefix_items_array = value;
  } else if (iree_string_view_equal(key, IREE_SV("minItems"))) {
    if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'minItems' must be a number");
    }
    IREE_RETURN_IF_ERROR(
        loom_parse_nonneg_int(value, "minItems", &ps->min_items));
    ps->has_min_items = true;
  } else if (iree_string_view_equal(key, IREE_SV("maxItems"))) {
    if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'maxItems' must be a number");
    }
    IREE_RETURN_IF_ERROR(
        loom_parse_nonneg_int(value, "maxItems", &ps->max_items));
    ps->has_max_items = true;
  } else if (iree_string_view_equal(key, IREE_SV("minLength"))) {
    if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'minLength' must be a number");
    }
    IREE_RETURN_IF_ERROR(
        loom_parse_nonneg_int(value, "minLength", &ps->min_length));
    ps->has_min_length = true;
  } else if (iree_string_view_equal(key, IREE_SV("maxLength"))) {
    if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'maxLength' must be a number");
    }
    IREE_RETURN_IF_ERROR(
        loom_parse_nonneg_int(value, "maxLength", &ps->max_length));
    ps->has_max_length = true;
  } else if (iree_string_view_equal(key, IREE_SV("pattern"))) {
    if (type != IREE_JSON_VALUE_TYPE_STRING) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'pattern' must be a string");
    }
    ps->has_pattern = true;
    ps->pattern_raw = value;
  } else if (iree_string_view_equal(key, IREE_SV("$defs"))) {
    if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema '$defs' must be an object");
    }
    ps->has_defs = true;
    ps->defs_obj = value;
  } else if (iree_string_view_equal(key, IREE_SV("definitions"))) {
    if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema 'definitions' must be an object");
    }
    ps->has_definitions = true;
    ps->definitions_obj = value;
  }
  return iree_ok_status();
}

static iree_status_t loom_parse_schema_object(iree_string_view_t obj_json,
                                              loom_parsed_schema_t* out_ps) {
  memset(out_ps, 0, sizeof(*out_ps));
  IREE_RETURN_IF_ERROR(loom_normalize_json_status(
      iree_json_enumerate_object_typed(obj_json, loom_visit_schema_member,
                                       out_ps)));
  if (out_ps->has_min_length && out_ps->has_max_length &&
      out_ps->min_length > out_ps->max_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema minLength exceeds maxLength");
  }
  if ((out_ps->has_min_length &&
       out_ps->min_length > (int64_t)LOOM_SCHEMA_MAX_REPEAT) ||
      (out_ps->has_max_length &&
       out_ps->max_length > (int64_t)LOOM_SCHEMA_MAX_REPEAT)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema minLength/maxLength exceeds maximum (%u)",
                            LOOM_SCHEMA_MAX_REPEAT);
  }
  if (out_ps->has_min_items && out_ps->has_max_items &&
      out_ps->min_items > out_ps->max_items) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema minItems exceeds maxItems");
  }
  if ((out_ps->has_min_items &&
       out_ps->min_items > (int64_t)LOOM_SCHEMA_MAX_REPEAT) ||
      (out_ps->has_max_items &&
       out_ps->max_items > (int64_t)LOOM_SCHEMA_MAX_REPEAT)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema minItems/maxItems exceeds maximum (%u)",
                            LOOM_SCHEMA_MAX_REPEAT);
  }
  if (out_ps->has_minimum && out_ps->has_maximum) {
    if (out_ps->minimum > out_ps->maximum ||
        (out_ps->minimum == out_ps->maximum &&
         (out_ps->exclusive_min_bool || out_ps->exclusive_max_bool))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "schema minimum exceeds maximum");
    }
  }
  if (out_ps->has_exclusive_min_num && out_ps->has_exclusive_max_num &&
      out_ps->exclusive_min_num >= out_ps->exclusive_max_num) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema exclusiveMinimum >= exclusiveMaximum");
  }
  if (out_ps->has_minimum && out_ps->has_exclusive_max_num &&
      out_ps->minimum >= out_ps->exclusive_max_num) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema minimum >= exclusiveMaximum");
  }
  if (out_ps->has_exclusive_min_num && out_ps->has_maximum &&
      out_ps->exclusive_min_num >= out_ps->maximum) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema exclusiveMinimum >= maximum");
  }
  return iree_ok_status();
}

typedef struct loom_collect_defs_ctx_t {
  loom_schema_compiler_t* c;
  bool is_definitions;
} loom_collect_defs_ctx_t;

static iree_status_t loom_visit_def_entry(void* user_data,
                                          iree_string_view_t key,
                                          iree_json_value_type_t type,
                                          iree_string_view_t value) {
  loom_collect_defs_ctx_t* ctx = (loom_collect_defs_ctx_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "$defs entry '%.*s' must be an object",
                            (int)key.size, key.data);
  }
  if (ctx->c->def_count >= LOOM_SCHEMA_MAX_DEFS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "too many $defs entries (max %u)",
                            LOOM_SCHEMA_MAX_DEFS);
  }
  if (ctx->c->def_count + 1 > ctx->c->def_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        ctx->c->allocator, ctx->c->def_count + 1, sizeof(*ctx->c->defs),
        &ctx->c->def_capacity, (void**)&ctx->c->defs));
  }
  iree_string_builder_t unesc;
  iree_string_builder_initialize(ctx->c->allocator, &unesc);
  iree_status_t status = loom_unescape_into_builder(key, &unesc);
  char* owned = NULL;
  iree_host_size_t len = iree_string_builder_size(&unesc);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(ctx->c->allocator, len + 1, (void**)&owned);
  }
  if (iree_status_is_ok(status)) {
    if (len > 0) memcpy(owned, iree_string_builder_buffer(&unesc), len);
    owned[len] = '\0';
    ctx->c->defs[ctx->c->def_count++] = (loom_schema_def_t){
        .name = owned,
        .name_len = len,
        .is_definitions = ctx->is_definitions,
        .schema_json = value,
        .compiled_rule = LOOM_SCHEMA_INVALID_RULE,
        .compiled = false,
        .in_progress = false,
        .entered_guard_epoch = 0,
    };
  }
  iree_string_builder_deinitialize(&unesc);
  return status;
}

static iree_status_t loom_register_root_defs(loom_schema_compiler_t* c,
                                             const loom_parsed_schema_t* root) {
  if (root->has_defs) {
    loom_collect_defs_ctx_t ctx = {.c = c, .is_definitions = false};
    IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
        root->defs_obj, loom_visit_def_entry, &ctx));
  }
  if (root->has_definitions) {
    loom_collect_defs_ctx_t ctx = {.c = c, .is_definitions = true};
    IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
        root->definitions_obj, loom_visit_def_entry, &ctx));
  }
  return iree_ok_status();
}

// Forward declaration.
static iree_status_t loom_compile_schema_node(loom_schema_compiler_t* c,
                                              iree_string_view_t obj_json,
                                              uint32_t forced_type,
                                              uint32_t target_rule,
                                              uint32_t depth,
                                              uint32_t* out_rule);

// Compiles a literal JSON value (for const / enum) into a grammar rule.
static iree_status_t loom_compile_json_const(loom_schema_compiler_t* c,
                                             iree_json_value_type_t type,
                                             iree_string_view_t value,
                                             uint32_t depth,
                                             uint32_t* out_rule);

typedef struct loom_const_arr_ctx_t {
  loom_schema_compiler_t* c;
  uint32_t depth;
  uint32_t ws_rule;
  loom_serve_text_grammar_elem_t* elems;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_const_arr_ctx_t;

static iree_status_t loom_push_elem(iree_allocator_t alloc,
                                    loom_serve_text_grammar_elem_t** elems,
                                    iree_host_size_t* count,
                                    iree_host_size_t* cap,
                                    loom_serve_text_grammar_elem_t e) {
  if (*count + 1 > *cap) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        alloc, *count + 1, sizeof(**elems), cap, (void**)elems));
  }
  (*elems)[(*count)++] = e;
  return iree_ok_status();
}

static iree_status_t loom_visit_const_array(void* user_data,
                                            iree_host_size_t index,
                                            iree_json_value_type_t type,
                                            iree_string_view_t value) {
  loom_const_arr_ctx_t* ctx = (loom_const_arr_ctx_t*)user_data;
  const loom_serve_text_grammar_elem_t ws_e =
      loom_serve_text_grammar_elem_rule_ref(ctx->ws_rule);
  if (index > 0) {
    loom_serve_text_grammar_elem_t comma;
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
        &ctx->c->builder, IREE_SV(","), &comma));
    IREE_RETURN_IF_ERROR(loom_push_elem(ctx->c->allocator, &ctx->elems,
                                        &ctx->count, &ctx->capacity, ws_e));
    IREE_RETURN_IF_ERROR(loom_push_elem(ctx->c->allocator, &ctx->elems,
                                        &ctx->count, &ctx->capacity, comma));
    IREE_RETURN_IF_ERROR(loom_push_elem(ctx->c->allocator, &ctx->elems,
                                        &ctx->count, &ctx->capacity, ws_e));
  }
  uint32_t elem_rule = 0;
  IREE_RETURN_IF_ERROR(
      loom_compile_json_const(ctx->c, type, value, ctx->depth + 1, &elem_rule));
  return loom_push_elem(ctx->c->allocator, &ctx->elems, &ctx->count,
                        &ctx->capacity,
                        loom_serve_text_grammar_elem_rule_ref(elem_rule));
}

typedef struct loom_const_obj_ctx_t {
  loom_schema_compiler_t* c;
  uint32_t depth;
  uint32_t ws_rule;
  iree_host_size_t member_index;
  loom_serve_text_grammar_elem_t* elems;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_const_obj_ctx_t;

static iree_status_t loom_visit_const_object(void* user_data,
                                             iree_string_view_t key,
                                             iree_json_value_type_t type,
                                             iree_string_view_t value) {
  loom_const_obj_ctx_t* ctx = (loom_const_obj_ctx_t*)user_data;
  const loom_serve_text_grammar_elem_t ws_e =
      loom_serve_text_grammar_elem_rule_ref(ctx->ws_rule);
  if (ctx->member_index > 0) {
    loom_serve_text_grammar_elem_t comma;
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
        &ctx->c->builder, IREE_SV(","), &comma));
    IREE_RETURN_IF_ERROR(loom_push_elem(ctx->c->allocator, &ctx->elems,
                                        &ctx->count, &ctx->capacity, ws_e));
    IREE_RETURN_IF_ERROR(loom_push_elem(ctx->c->allocator, &ctx->elems,
                                        &ctx->count, &ctx->capacity, comma));
    IREE_RETURN_IF_ERROR(loom_push_elem(ctx->c->allocator, &ctx->elems,
                                        &ctx->count, &ctx->capacity, ws_e));
  }
  ctx->member_index++;
  uint32_t key_rule = 0, val_rule = 0;
  IREE_RETURN_IF_ERROR(loom_compile_json_const(
      ctx->c, IREE_JSON_VALUE_TYPE_STRING, key, ctx->depth + 1, &key_rule));
  IREE_RETURN_IF_ERROR(
      loom_compile_json_const(ctx->c, type, value, ctx->depth + 1, &val_rule));
  loom_serve_text_grammar_elem_t colon;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &ctx->c->builder, IREE_SV(":"), &colon));
  IREE_RETURN_IF_ERROR(
      loom_push_elem(ctx->c->allocator, &ctx->elems, &ctx->count,
                     &ctx->capacity,
                     loom_serve_text_grammar_elem_rule_ref(key_rule)));
  IREE_RETURN_IF_ERROR(loom_push_elem(ctx->c->allocator, &ctx->elems,
                                      &ctx->count, &ctx->capacity, ws_e));
  IREE_RETURN_IF_ERROR(loom_push_elem(ctx->c->allocator, &ctx->elems,
                                      &ctx->count, &ctx->capacity, colon));
  IREE_RETURN_IF_ERROR(loom_push_elem(ctx->c->allocator, &ctx->elems,
                                      &ctx->count, &ctx->capacity, ws_e));
  return loom_push_elem(ctx->c->allocator, &ctx->elems, &ctx->count,
                        &ctx->capacity,
                        loom_serve_text_grammar_elem_rule_ref(val_rule));
}

static iree_status_t loom_compile_json_const(loom_schema_compiler_t* c,
                                             iree_json_value_type_t type,
                                             iree_string_view_t value,
                                             uint32_t depth,
                                             uint32_t* out_rule) {
  IREE_RETURN_IF_ERROR(loom_compiler_consume_visit(c));
  if (depth > LOOM_SCHEMA_MAX_DEPTH) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "const/enum nesting exceeds maximum depth");
  }
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  switch (type) {
    case IREE_JSON_VALUE_TYPE_STRING: {
      iree_string_builder_t unesc, quoted;
      iree_string_builder_initialize(c->allocator, &unesc);
      iree_string_builder_initialize(c->allocator, &quoted);
      iree_status_t status = loom_unescape_into_builder(value, &unesc);
      if (iree_status_is_ok(status)) {
        status = loom_append_json_quoted_string(
            &quoted, iree_string_builder_view(&unesc),
            c->forbid_xml_param_close);
      }
      loom_serve_text_grammar_elem_t lit;
      if (iree_status_is_ok(status)) {
        status = loom_serve_text_grammar_builder_make_literal(
            &c->builder, iree_string_builder_view(&quoted), &lit);
      }
      if (iree_status_is_ok(status)) {
        status =
            loom_serve_text_grammar_builder_add_alt(&c->builder, r, &lit, 1);
      }
      iree_string_builder_deinitialize(&quoted);
      iree_string_builder_deinitialize(&unesc);
      if (iree_status_is_ok(status)) *out_rule = r;
      return status;
    }
    case IREE_JSON_VALUE_TYPE_NUMBER:
    case IREE_JSON_VALUE_TYPE_TRUE:
    case IREE_JSON_VALUE_TYPE_FALSE:
    case IREE_JSON_VALUE_TYPE_NULL: {
      loom_serve_text_grammar_elem_t lit;
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_make_literal(&c->builder, value, &lit));
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_add_alt(&c->builder, r, &lit, 1));
      *out_rule = r;
      return iree_ok_status();
    }
    case IREE_JSON_VALUE_TYPE_ARRAY: {
      uint32_t ws = 0;
      IREE_RETURN_IF_ERROR(loom_get_rule_ws(c, &ws));
      loom_serve_text_grammar_elem_t lb, rb;
      IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
          &c->builder, IREE_SV("["), &lb));
      IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
          &c->builder, IREE_SV("]"), &rb));
      loom_const_arr_ctx_t ctx = {
          .c = c, .depth = depth, .ws_rule = ws, .elems = NULL, .count = 0, .capacity = 0};
      iree_status_t status =
          loom_push_elem(c->allocator, &ctx.elems, &ctx.count, &ctx.capacity, lb);
      if (iree_status_is_ok(status)) {
        status = loom_push_elem(c->allocator, &ctx.elems, &ctx.count,
                                &ctx.capacity,
                                loom_serve_text_grammar_elem_rule_ref(ws));
      }
      if (iree_status_is_ok(status)) {
        status = iree_json_enumerate_array_typed(value, loom_visit_const_array,
                                                 &ctx);
      }
      if (iree_status_is_ok(status)) {
        status = loom_push_elem(c->allocator, &ctx.elems, &ctx.count,
                                &ctx.capacity,
                                loom_serve_text_grammar_elem_rule_ref(ws));
      }
      if (iree_status_is_ok(status)) {
        status = loom_push_elem(c->allocator, &ctx.elems, &ctx.count,
                                &ctx.capacity, rb);
      }
      if (iree_status_is_ok(status)) {
        status = loom_serve_text_grammar_builder_add_alt(&c->builder, r,
                                                         ctx.elems, ctx.count);
      }
      iree_allocator_free(c->allocator, ctx.elems);
      if (iree_status_is_ok(status)) *out_rule = r;
      return status;
    }
    case IREE_JSON_VALUE_TYPE_OBJECT: {
      uint32_t ws = 0;
      IREE_RETURN_IF_ERROR(loom_get_rule_ws(c, &ws));
      loom_serve_text_grammar_elem_t lb, rb;
      IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
          &c->builder, IREE_SV("{"), &lb));
      IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
          &c->builder, IREE_SV("}"), &rb));
      loom_const_obj_ctx_t ctx = {.c = c,
                                  .depth = depth,
                                  .ws_rule = ws,
                                  .member_index = 0,
                                  .elems = NULL,
                                  .count = 0,
                                  .capacity = 0};
      iree_status_t status =
          loom_push_elem(c->allocator, &ctx.elems, &ctx.count, &ctx.capacity, lb);
      if (iree_status_is_ok(status)) {
        status = loom_push_elem(c->allocator, &ctx.elems, &ctx.count,
                                &ctx.capacity,
                                loom_serve_text_grammar_elem_rule_ref(ws));
      }
      if (iree_status_is_ok(status)) {
        status = iree_json_enumerate_object_typed(value, loom_visit_const_object,
                                                  &ctx);
      }
      if (iree_status_is_ok(status)) {
        status = loom_push_elem(c->allocator, &ctx.elems, &ctx.count,
                                &ctx.capacity,
                                loom_serve_text_grammar_elem_rule_ref(ws));
      }
      if (iree_status_is_ok(status)) {
        status = loom_push_elem(c->allocator, &ctx.elems, &ctx.count,
                                &ctx.capacity, rb);
      }
      if (iree_status_is_ok(status)) {
        status = loom_serve_text_grammar_builder_add_alt(&c->builder, r,
                                                         ctx.elems, ctx.count);
      }
      iree_allocator_free(c->allocator, ctx.elems);
      if (iree_status_is_ok(status)) *out_rule = r;
      return status;
    }
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported const/enum value type");
  }
}

typedef struct loom_enum_ctx_t {
  loom_schema_compiler_t* c;
  uint32_t target_rule;
  uint32_t depth;
} loom_enum_ctx_t;

static iree_status_t loom_visit_enum_item(void* user_data,
                                          iree_host_size_t index,
                                          iree_json_value_type_t type,
                                          iree_string_view_t value) {
  (void)index;
  loom_enum_ctx_t* ctx = (loom_enum_ctx_t*)user_data;
  uint32_t item_rule = 0;
  IREE_RETURN_IF_ERROR(
      loom_compile_json_const(ctx->c, type, value, ctx->depth + 1, &item_rule));
  loom_serve_text_grammar_elem_t e =
      loom_serve_text_grammar_elem_rule_ref(item_rule);
  return loom_serve_text_grammar_builder_add_alt(&ctx->c->builder,
                                                 ctx->target_rule, &e, 1);
}

//===----------------------------------------------------------------------===//
// Object Schema Compilation
//===----------------------------------------------------------------------===//

typedef struct loom_prop_entry_t {
  char* name;
  iree_host_size_t name_len;
  iree_string_view_t schema_json;
  bool is_required;
  bool has_explicit_schema;
  uint32_t value_rule;
} loom_prop_entry_t;

typedef struct loom_props_list_t {
  iree_allocator_t allocator;
  loom_prop_entry_t* items;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_props_list_t;

static void loom_props_list_deinit(loom_props_list_t* list) {
  for (iree_host_size_t i = 0; i < list->count; ++i) {
    iree_allocator_free(list->allocator, list->items[i].name);
  }
  iree_allocator_free(list->allocator, list->items);
  memset(list, 0, sizeof(*list));
}

static iree_status_t loom_visit_property(void* user_data,
                                         iree_string_view_t key,
                                         iree_json_value_type_t type,
                                         iree_string_view_t value) {
  loom_props_list_t* list = (loom_props_list_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "property '%.*s' schema must be an object",
                            (int)key.size, key.data);
  }
  if (list->count >= LOOM_SCHEMA_MAX_PROPS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "object schema exceeds maximum properties (%u)",
                            LOOM_SCHEMA_MAX_PROPS);
  }
  iree_string_builder_t unesc;
  iree_string_builder_initialize(list->allocator, &unesc);
  iree_status_t status = loom_unescape_into_builder(key, &unesc);
  if (iree_status_is_ok(status)) {
    const iree_string_view_t decoded = iree_string_builder_view(&unesc);
    // Reject duplicate keys or overwrite? Check if already listed.
    for (iree_host_size_t i = 0; i < list->count; ++i) {
      if (list->items[i].name_len == decoded.size &&
          memcmp(list->items[i].name, decoded.data, decoded.size) == 0) {
        list->items[i].schema_json = value;
        list->items[i].has_explicit_schema = true;
        iree_string_builder_deinitialize(&unesc);
        return iree_ok_status();
      }
    }
    if (list->count + 1 > list->capacity) {
      status = iree_allocator_grow_array(list->allocator, list->count + 1,
                                         sizeof(*list->items), &list->capacity,
                                         (void**)&list->items);
    }
    char* owned = NULL;
    if (iree_status_is_ok(status)) {
      status = iree_allocator_malloc(list->allocator, decoded.size + 1,
                                     (void**)&owned);
    }
    if (iree_status_is_ok(status)) {
      if (decoded.size > 0) memcpy(owned, decoded.data, decoded.size);
      owned[decoded.size] = '\0';
      list->items[list->count++] = (loom_prop_entry_t){
          .name = owned,
          .name_len = decoded.size,
          .schema_json = value,
          .is_required = false,
          .has_explicit_schema = true,
          .value_rule = LOOM_SCHEMA_INVALID_RULE,
      };
    }
  }
  iree_string_builder_deinitialize(&unesc);
  return status;
}

typedef struct loom_required_ctx_t {
  loom_props_list_t* props;
  bool allow_additional;
} loom_required_ctx_t;

static iree_status_t loom_visit_required(void* user_data,
                                         iree_host_size_t index,
                                         iree_json_value_type_t type,
                                         iree_string_view_t value) {
  (void)index;
  loom_required_ctx_t* ctx = (loom_required_ctx_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_STRING) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "schema 'required' entries must be strings");
  }
  iree_string_builder_t unesc;
  iree_string_builder_initialize(ctx->props->allocator, &unesc);
  iree_status_t status = loom_unescape_into_builder(value, &unesc);
  if (iree_status_is_ok(status)) {
    const iree_string_view_t name = iree_string_builder_view(&unesc);
    bool found = false;
    for (iree_host_size_t i = 0; i < ctx->props->count; ++i) {
      if (ctx->props->items[i].name_len == name.size &&
          memcmp(ctx->props->items[i].name, name.data, name.size) == 0) {
        ctx->props->items[i].is_required = true;
        found = true;
        break;
      }
    }
    if (!found) {
      if (!ctx->allow_additional) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "required property '%.*s' is absent from properties while "
            "additionalProperties is false",
            (int)name.size, name.data);
      } else {
        if (ctx->props->count >= LOOM_SCHEMA_MAX_PROPS) {
          status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "too many required properties (max %u)",
                                    LOOM_SCHEMA_MAX_PROPS);
        } else {
          if (ctx->props->count + 1 > ctx->props->capacity) {
            status = iree_allocator_grow_array(
                ctx->props->allocator, ctx->props->count + 1,
                sizeof(*ctx->props->items), &ctx->props->capacity,
                (void**)&ctx->props->items);
          }
          char* owned = NULL;
          if (iree_status_is_ok(status)) {
            status = iree_allocator_malloc(ctx->props->allocator, name.size + 1,
                                           (void**)&owned);
          }
          if (iree_status_is_ok(status)) {
            if (name.size > 0) memcpy(owned, name.data, name.size);
            owned[name.size] = '\0';
            ctx->props->items[ctx->props->count++] = (loom_prop_entry_t){
                .name = owned,
                .name_len = name.size,
                .schema_json = iree_string_view_empty(),
                .is_required = true,
                .has_explicit_schema = false,
                .value_rule = LOOM_SCHEMA_INVALID_RULE,
            };
          }
        }
      }
    }
  }
  iree_string_builder_deinitialize(&unesc);
  return status;
}

// Compiles a validated property list into a factored JSON object rule with
// O(1) active states prior to ',' and '}' (preventing active-state truncation
// on objects with >= 128 optional properties).
static iree_status_t loom_compile_object_props(
    loom_schema_compiler_t* c, loom_props_list_t* props, bool allow_additional,
    bool additional_is_schema, iree_string_view_t additional_schema_json,
    uint32_t target_rule, uint32_t depth) {
  // Advance guard epoch because '{' is guaranteed to be emitted before any
  // property or additionalProperty value rule!
  const uint32_t saved_epoch = c->guard_epoch;
  c->guard_epoch = ++c->next_guard_epoch;

  iree_status_t status = iree_ok_status();
  uint32_t addl_val_rule = LOOM_SCHEMA_INVALID_RULE;
  if (allow_additional) {
    if (additional_is_schema) {
      status = loom_compile_schema_node(c, additional_schema_json, 0,
                                        LOOM_SCHEMA_INVALID_RULE, depth + 1,
                                        &addl_val_rule);
    } else {
      status = loom_get_rule_any_json(c);
      addl_val_rule = c->rule_any_value;
    }
  }

  for (iree_host_size_t i = 0; i < props->count && iree_status_is_ok(status);
       ++i) {
    if (props->items[i].has_explicit_schema) {
      status = loom_compile_schema_node(c, props->items[i].schema_json, 0,
                                        LOOM_SCHEMA_INVALID_RULE, depth + 1,
                                        &props->items[i].value_rule);
    } else {
      props->items[i].value_rule = addl_val_rule;
    }
  }
  c->guard_epoch = saved_epoch;

  uint32_t ws = 0;
  if (iree_status_is_ok(status)) status = loom_get_rule_ws(c, &ws);
  loom_serve_text_grammar_elem_t lb, rb, colon, comma;
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_make_literal(
        &c->builder, IREE_SV("{"), &lb);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_make_literal(
        &c->builder, IREE_SV("}"), &rb);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_make_literal(
        &c->builder, IREE_SV(":"), &colon);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_make_literal(
        &c->builder, IREE_SV(","), &comma);
  }
  const loom_serve_text_grammar_elem_t ws_e =
      loom_serve_text_grammar_elem_rule_ref(ws);

  const iree_host_size_t K = props->count;
  uint8_t* has_req_from = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(c->allocator, K + 1, (void**)&has_req_from);
  }
  if (iree_status_is_ok(status)) {
    has_req_from[K] = 0;
    for (iree_host_size_t idx = K; idx > 0; --idx) {
      has_req_from[idx - 1] =
          (props->items[idx - 1].is_required || has_req_from[idx]) ? 1 : 0;
    }
  }

  // Base rules after all declared properties (i == K).
  uint32_t after_next = LOOM_SCHEMA_INVALID_RULE;
  uint32_t pick_next = LOOM_SCHEMA_INVALID_RULE;
  if (iree_status_is_ok(status)) {
    status =
        loom_serve_text_grammar_builder_alloc_rule(&c->builder, &after_next);
  }
  if (iree_status_is_ok(status)) {
    if (!allow_additional) {
      loom_serve_text_grammar_elem_t end_seq[] = {ws_e, rb};
      status = loom_serve_text_grammar_builder_add_alt(&c->builder, after_next,
                                                       end_seq, 2);
    } else {
      uint32_t str_r = 0, after_ws = 0;
      status = loom_get_rule_string(c, &str_r);
      if (iree_status_is_ok(status)) {
        status =
            loom_serve_text_grammar_builder_alloc_rule(&c->builder, &pick_next);
      }
      if (iree_status_is_ok(status)) {
        status =
            loom_serve_text_grammar_builder_alloc_rule(&c->builder, &after_ws);
      }
      if (iree_status_is_ok(status)) {
        const loom_serve_text_grammar_elem_t s_e =
            loom_serve_text_grammar_elem_rule_ref(str_r);
        const loom_serve_text_grammar_elem_t v_e =
            loom_serve_text_grammar_elem_rule_ref(addl_val_rule);
        const loom_serve_text_grammar_elem_t an_e =
            loom_serve_text_grammar_elem_rule_ref(after_next);
        loom_serve_text_grammar_elem_t pseq[] = {s_e, ws_e, colon, ws_e, v_e,
                                                 an_e};
        status = loom_serve_text_grammar_builder_add_alt(&c->builder, pick_next,
                                                         pseq, 6);
        if (iree_status_is_ok(status)) {
          loom_serve_text_grammar_elem_t more_seq[] = {
              comma, ws_e, loom_serve_text_grammar_elem_rule_ref(pick_next)};
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           after_ws, more_seq, 3);
        }
        if (iree_status_is_ok(status)) {
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           after_ws, &rb, 1);
        }
        if (iree_status_is_ok(status)) {
          loom_serve_text_grammar_elem_t aseq[] = {
              ws_e, loom_serve_text_grammar_elem_rule_ref(after_ws)};
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           after_next, aseq, 2);
        }
      }
    }
  }

  // Fold backwards from property K-1 down to 0:
  //   pick_from[i]  ::= key_i ws ":" ws val_i after_prop[i+1]
  //                   | pick_from[i+1]          (if !required && pick_next valid)
  //   after_prop[i] ::= ws "," ws pick_from[i]  (if has_req_from[i])
  //                  or ws ("," ws pick_from[i] | "}")  (if !has_req_from[i])
  iree_string_builder_t key_quoted;
  iree_string_builder_initialize(c->allocator, &key_quoted);
  for (iree_host_size_t idx = K; idx > 0 && iree_status_is_ok(status); --idx) {
    const loom_prop_entry_t* prop = &props->items[idx - 1];
    iree_string_builder_reset(&key_quoted);
    status = loom_append_json_quoted_string(
        &key_quoted, iree_make_string_view(prop->name, prop->name_len),
        c->forbid_xml_param_close);
    loom_serve_text_grammar_elem_t key_lit;
    if (iree_status_is_ok(status)) {
      status = loom_serve_text_grammar_builder_make_literal(
          &c->builder, iree_string_builder_view(&key_quoted), &key_lit);
    }
    uint32_t cur_pick = 0;
    if (iree_status_is_ok(status)) {
      status =
          loom_serve_text_grammar_builder_alloc_rule(&c->builder, &cur_pick);
    }
    if (iree_status_is_ok(status)) {
      loom_serve_text_grammar_elem_t emit_seq[] = {
          key_lit, ws_e, colon, ws_e,
          loom_serve_text_grammar_elem_rule_ref(prop->value_rule),
          loom_serve_text_grammar_elem_rule_ref(after_next)};
      status = loom_serve_text_grammar_builder_add_alt(&c->builder, cur_pick,
                                                       emit_seq, 6);
      if (iree_status_is_ok(status) && !prop->is_required &&
          pick_next != LOOM_SCHEMA_INVALID_RULE) {
        loom_serve_text_grammar_elem_t skip =
            loom_serve_text_grammar_elem_rule_ref(pick_next);
        status = loom_serve_text_grammar_builder_add_alt(&c->builder, cur_pick,
                                                         &skip, 1);
      }
    }

    // Build after_prop[idx - 1] only when needed (idx - 1 > 0).
    uint32_t cur_after = LOOM_SCHEMA_INVALID_RULE;
    if (iree_status_is_ok(status) && idx > 1) {
      status =
          loom_serve_text_grammar_builder_alloc_rule(&c->builder, &cur_after);
      if (iree_status_is_ok(status)) {
        if (has_req_from[idx - 1]) {
          loom_serve_text_grammar_elem_t seq[] = {
              ws_e, comma, ws_e,
              loom_serve_text_grammar_elem_rule_ref(cur_pick)};
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           cur_after, seq, 4);
        } else {
          uint32_t after_ws = 0;
          status = loom_serve_text_grammar_builder_alloc_rule(&c->builder,
                                                              &after_ws);
          if (iree_status_is_ok(status)) {
            loom_serve_text_grammar_elem_t more_seq[] = {
                comma, ws_e, loom_serve_text_grammar_elem_rule_ref(cur_pick)};
            status = loom_serve_text_grammar_builder_add_alt(
                &c->builder, after_ws, more_seq, 3);
          }
          if (iree_status_is_ok(status)) {
            status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                             after_ws, &rb, 1);
          }
          if (iree_status_is_ok(status)) {
            loom_serve_text_grammar_elem_t aseq[] = {
                ws_e, loom_serve_text_grammar_elem_rule_ref(after_ws)};
            status = loom_serve_text_grammar_builder_add_alt(
                &c->builder, cur_after, aseq, 2);
          }
        }
      }
    }

    pick_next = cur_pick;
    after_next = cur_after;
  }
  iree_string_builder_deinitialize(&key_quoted);

  if (iree_status_is_ok(status)) {
    uint32_t obj_start = 0;
    status =
        loom_serve_text_grammar_builder_alloc_rule(&c->builder, &obj_start);
    if (iree_status_is_ok(status)) {
      if (pick_next != LOOM_SCHEMA_INVALID_RULE) {
        loom_serve_text_grammar_elem_t pe =
            loom_serve_text_grammar_elem_rule_ref(pick_next);
        status = loom_serve_text_grammar_builder_add_alt(&c->builder, obj_start,
                                                         &pe, 1);
      }
      if (iree_status_is_ok(status) && !has_req_from[0]) {
        status = loom_serve_text_grammar_builder_add_alt(&c->builder, obj_start,
                                                         &rb, 1);
      }
    }
    if (iree_status_is_ok(status)) {
      loom_serve_text_grammar_elem_t obj_seq[] = {
          lb, ws_e, loom_serve_text_grammar_elem_rule_ref(obj_start)};
      status = loom_serve_text_grammar_builder_add_alt(&c->builder, target_rule,
                                                       obj_seq, 3);
    }
  }

  iree_allocator_free(c->allocator, has_req_from);
  return status;
}

static iree_status_t loom_compile_object_schema(loom_schema_compiler_t* c,
                                                const loom_parsed_schema_t* ps,
                                                uint32_t target_rule,
                                                uint32_t depth) {
  // JSON Schema default for omitted additionalProperties is true.
  bool allow_additional = true;
  bool additional_is_schema = false;
  if (ps->has_additional_properties) {
    if (ps->additional_properties_type == IREE_JSON_VALUE_TYPE_FALSE) {
      allow_additional = false;
    } else if (ps->additional_properties_type == IREE_JSON_VALUE_TYPE_TRUE) {
      allow_additional = true;
    } else {
      allow_additional = true;
      additional_is_schema = true;
    }
  }

  // Generic object shortcut when no properties, no required, no sub-schema.
  if (!ps->has_properties && !ps->has_required && allow_additional &&
      !additional_is_schema) {
    IREE_RETURN_IF_ERROR(loom_get_rule_any_json(c));
    loom_serve_text_grammar_elem_t ref =
        loom_serve_text_grammar_elem_rule_ref(c->rule_any_object);
    return loom_serve_text_grammar_builder_add_alt(&c->builder, target_rule,
                                                   &ref, 1);
  }

  loom_props_list_t props = {.allocator = c->allocator};
  iree_status_t status = iree_ok_status();
  if (ps->has_properties) {
    status = iree_json_enumerate_object_typed(ps->properties_obj,
                                              loom_visit_property, &props);
  }
  if (iree_status_is_ok(status) && ps->has_required) {
    loom_required_ctx_t rctx = {.props = &props,
                                .allow_additional = allow_additional};
    status = iree_json_enumerate_array_typed(ps->required_array,
                                             loom_visit_required, &rctx);
  }
  if (iree_status_is_ok(status)) {
    status = loom_compile_object_props(c, &props, allow_additional,
                                       additional_is_schema,
                                       ps->additional_properties_value,
                                       target_rule, depth);
  }
  loom_props_list_deinit(&props);
  return status;
}

//===----------------------------------------------------------------------===//
// Array Schema Compilation
//===----------------------------------------------------------------------===//

typedef struct loom_prefix_items_ctx_t {
  loom_schema_compiler_t* c;
  uint32_t depth;
  uint32_t* rules;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_prefix_items_ctx_t;

static iree_status_t loom_visit_prefix_item(void* user_data,
                                            iree_host_size_t index,
                                            iree_json_value_type_t type,
                                            iree_string_view_t value) {
  (void)index;
  loom_prefix_items_ctx_t* ctx = (loom_prefix_items_ctx_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "prefixItems elements must be schema objects");
  }
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(loom_compile_schema_node(
      ctx->c, value, 0, LOOM_SCHEMA_INVALID_RULE, ctx->depth + 1, &r));
  if (ctx->count + 1 > ctx->capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        ctx->c->allocator, ctx->count + 1, sizeof(*ctx->rules), &ctx->capacity,
        (void**)&ctx->rules));
  }
  ctx->rules[ctx->count++] = r;
  return iree_ok_status();
}

static iree_status_t loom_compile_array_schema(loom_schema_compiler_t* c,
                                               const loom_parsed_schema_t* ps,
                                               uint32_t target_rule,
                                               uint32_t depth) {
  if ((ps->has_min_items &&
       (ps->min_items < 0 || ps->min_items > (int64_t)LOOM_SCHEMA_MAX_REPEAT)) ||
      (ps->has_max_items &&
       (ps->max_items < 0 || ps->max_items > (int64_t)LOOM_SCHEMA_MAX_REPEAT))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "array minItems/maxItems exceeds maximum (%u)",
                            LOOM_SCHEMA_MAX_REPEAT);
  }
  const uint32_t min_items = ps->has_min_items ? (uint32_t)ps->min_items : 0u;
  bool has_max = ps->has_max_items;
  uint32_t max_items = ps->has_max_items ? (uint32_t)ps->max_items : 0u;

  // Advance guard epoch because '[' is guaranteed before any item rule.
  const uint32_t saved_epoch = c->guard_epoch;
  c->guard_epoch = ++c->next_guard_epoch;

  loom_prefix_items_ctx_t pfx = {.c = c, .depth = depth};
  iree_status_t status = iree_ok_status();
  if (ps->has_prefix_items) {
    status = iree_json_enumerate_array_typed(ps->prefix_items_array,
                                             loom_visit_prefix_item, &pfx);
  }

  bool allow_extra_items = true;
  uint32_t item_rule = LOOM_SCHEMA_INVALID_RULE;
  if (iree_status_is_ok(status)) {
    if (ps->has_items && ps->items_type == IREE_JSON_VALUE_TYPE_FALSE) {
      allow_extra_items = false;
    } else if (ps->has_items && ps->items_type == IREE_JSON_VALUE_TYPE_OBJECT) {
      status = loom_compile_schema_node(
          c, ps->items_value, 0, LOOM_SCHEMA_INVALID_RULE, depth + 1, &item_rule);
    } else {
      status = loom_get_rule_any_json(c);
      item_rule = c->rule_any_value;
    }
  }
  c->guard_epoch = saved_epoch;

  if (iree_status_is_ok(status) && !allow_extra_items) {
    if (min_items > pfx.count) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "array minItems (%u) exceeds prefixItems length with items:false",
          min_items);
    } else if (!has_max || max_items > pfx.count) {
      has_max = true;
      max_items = (uint32_t)pfx.count;
    }
  }

  uint32_t ws = 0;
  if (iree_status_is_ok(status)) status = loom_get_rule_ws(c, &ws);
  loom_serve_text_grammar_elem_t lbr, rbr, comma;
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_make_literal(
        &c->builder, IREE_SV("["), &lbr);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_make_literal(
        &c->builder, IREE_SV("]"), &rbr);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_make_literal(
        &c->builder, IREE_SV(","), &comma);
  }
  const loom_serve_text_grammar_elem_t ws_e =
      loom_serve_text_grammar_elem_rule_ref(ws);

  if (iree_status_is_ok(status)) {
    // Build a helper rule for ", <item_rule>" when extra items are allowed.
    uint32_t comma_item = LOOM_SCHEMA_INVALID_RULE;
    if (allow_extra_items) {
      status =
          loom_serve_text_grammar_builder_alloc_rule(&c->builder, &comma_item);
      if (iree_status_is_ok(status)) {
        loom_serve_text_grammar_elem_t seq[] = {
            ws_e, comma, ws_e, loom_serve_text_grammar_elem_rule_ref(item_rule)};
        status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                         comma_item, seq, 4);
      }
    }

    if (iree_status_is_ok(status)) {
      if (pfx.count == 0) {
        // Homogeneous array.
        if (min_items == 0) {
          loom_serve_text_grammar_elem_t empty_seq[] = {lbr, ws_e, rbr};
          status = loom_serve_text_grammar_builder_add_alt(
              &c->builder, target_rule, empty_seq, 3);
        }
        if (iree_status_is_ok(status) && (!has_max || max_items >= 1)) {
          const uint32_t extra_min = min_items > 1 ? min_items - 1 : 0;
          const uint32_t extra_max = has_max ? max_items - 1 : 0;
          uint32_t tail = 0;
          status = loom_build_repeat_rule(c, comma_item, extra_min, has_max,
                                          extra_max, &tail);
          if (iree_status_is_ok(status)) {
            loom_serve_text_grammar_elem_t ne_seq[] = {
                lbr, ws_e, loom_serve_text_grammar_elem_rule_ref(item_rule),
                loom_serve_text_grammar_elem_rule_ref(tail), ws_e, rbr};
            status = loom_serve_text_grammar_builder_add_alt(
                &c->builder, target_rule, ne_seq, 6);
          }
        }
      } else {
        // Tuple / prefixItems array: build after(i) backwards from P-1 to 0.
        const uint32_t P = (uint32_t)pfx.count;
        uint32_t after = 0;
        if (!allow_extra_items || (has_max && P >= max_items)) {
          status =
              loom_serve_text_grammar_builder_alloc_rule(&c->builder, &after);
          if (iree_status_is_ok(status)) {
            status = loom_serve_text_grammar_builder_add_alt(&c->builder, after,
                                                             NULL, 0);
          }
        } else {
          const uint32_t extra_min = min_items > P ? min_items - P : 0;
          const uint32_t extra_max = has_max ? max_items - P : 0;
          status = loom_build_repeat_rule(c, comma_item, extra_min, has_max,
                                          extra_max, &after);
        }

        for (uint32_t idx = P - 1; idx > 0 && iree_status_is_ok(status);
             --idx) {
          // after(idx - 1) decides whether to emit prefix[idx] then after(idx).
          uint32_t prev_after = 0;
          status = loom_serve_text_grammar_builder_alloc_rule(&c->builder,
                                                              &prev_after);
          if (!iree_status_is_ok(status)) break;
          const bool can_emit = !has_max || idx < max_items;
          const bool must_emit = idx < min_items;
          if (can_emit) {
            loom_serve_text_grammar_elem_t seq[] = {
                ws_e, comma, ws_e,
                loom_serve_text_grammar_elem_rule_ref(pfx.rules[idx]),
                loom_serve_text_grammar_elem_rule_ref(after)};
            status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                             prev_after, seq, 5);
          }
          if (iree_status_is_ok(status) && !must_emit) {
            status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                             prev_after, NULL, 0);
          }
          after = prev_after;
        }

        if (iree_status_is_ok(status) && min_items == 0) {
          loom_serve_text_grammar_elem_t empty_seq[] = {lbr, ws_e, rbr};
          status = loom_serve_text_grammar_builder_add_alt(
              &c->builder, target_rule, empty_seq, 3);
        }
        if (iree_status_is_ok(status) && (!has_max || max_items >= 1)) {
          loom_serve_text_grammar_elem_t seq[] = {
              lbr, ws_e, loom_serve_text_grammar_elem_rule_ref(pfx.rules[0]),
              loom_serve_text_grammar_elem_rule_ref(after), ws_e, rbr};
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           target_rule, seq, 6);
        }
      }
    }
  }

  iree_allocator_free(c->allocator, pfx.rules);
  return status;
}

//===----------------------------------------------------------------------===//
// String Schema Compilation (JSON mode & XML raw mode)
//===----------------------------------------------------------------------===//

static iree_status_t loom_compile_string_schema(loom_schema_compiler_t* c,
                                                const loom_parsed_schema_t* ps,
                                                uint32_t target_rule) {
  if (ps->has_pattern) {
    iree_string_builder_t unesc;
    iree_string_builder_initialize(c->allocator, &unesc);
    iree_status_t status = loom_unescape_into_builder(ps->pattern_raw, &unesc);
    uint32_t pat_rule = 0;
    if (iree_status_is_ok(status)) {
      status = loom_compile_regex(c, iree_string_builder_view(&unesc),
                                  /*xml_mode=*/false, NULL, NULL, &pat_rule);
    }
    iree_string_builder_deinitialize(&unesc);
    IREE_RETURN_IF_ERROR(status);
    loom_serve_text_grammar_elem_t q;
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
        &c->builder, IREE_SV("\""), &q));
    loom_serve_text_grammar_elem_t seq[] = {
        q, loom_serve_text_grammar_elem_rule_ref(pat_rule), q};
    return loom_serve_text_grammar_builder_add_alt(&c->builder, target_rule,
                                                   seq, 3);
  }

  if ((ps->has_min_length &&
       (ps->min_length < 0 ||
        ps->min_length > (int64_t)LOOM_SCHEMA_MAX_REPEAT)) ||
      (ps->has_max_length &&
       (ps->max_length < 0 ||
        ps->max_length > (int64_t)LOOM_SCHEMA_MAX_REPEAT))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "string minLength/maxLength exceeds maximum (%u)",
                            LOOM_SCHEMA_MAX_REPEAT);
  }

  const bool bounded_min = ps->has_min_length && ps->min_length > 0;
  const bool bounded_max = ps->has_max_length;
  if (!bounded_min && !bounded_max) {
    uint32_t sr = 0;
    IREE_RETURN_IF_ERROR(loom_get_rule_string(c, &sr));
    loom_serve_text_grammar_elem_t ref =
        loom_serve_text_grammar_elem_rule_ref(sr);
    return loom_serve_text_grammar_builder_add_alt(&c->builder, target_rule,
                                                   &ref, 1);
  }

  uint32_t ch_rule = 0;
  IREE_RETURN_IF_ERROR(
      loom_get_rule_json_char(c, /*exclude_newline_escape=*/false, &ch_rule));
  loom_serve_text_grammar_elem_t q;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("\""), &q));

  const uint32_t lo = ps->has_min_length ? (uint32_t)ps->min_length : 0u;
  if (!bounded_max) {
    // Enforce lo mandatory chars, then fast-path JSON_STRING_BODY for tail + '"'.
    uint32_t prefix_rule = 0;
    IREE_RETURN_IF_ERROR(
        loom_build_repeat_rule(c, ch_rule, lo, true, lo, &prefix_rule));
    loom_serve_text_grammar_elem_t seq[] = {
        q, loom_serve_text_grammar_elem_rule_ref(prefix_rule),
        loom_serve_text_grammar_elem_json_string_body(
            c->forbid_xml_param_close)};
    return loom_serve_text_grammar_builder_add_alt(&c->builder, target_rule,
                                                   seq, 3);
  }

  uint32_t body_rule = 0;
  IREE_RETURN_IF_ERROR(loom_build_repeat_rule(
      c, ch_rule, lo, true, (uint32_t)ps->max_length, &body_rule));
  loom_serve_text_grammar_elem_t seq[] = {
      q, loom_serve_text_grammar_elem_rule_ref(body_rule), q};
  return loom_serve_text_grammar_builder_add_alt(&c->builder, target_rule, seq,
                                                 3);
}

//===----------------------------------------------------------------------===//
// Union (anyOf / oneOf) & $ref Resolution
//===----------------------------------------------------------------------===//

typedef struct loom_union_ctx_t {
  loom_schema_compiler_t* c;
  uint32_t target_rule;
  uint32_t depth;
} loom_union_ctx_t;

static iree_status_t loom_visit_union_branch(void* user_data,
                                             iree_host_size_t index,
                                             iree_json_value_type_t type,
                                             iree_string_view_t value) {
  (void)index;
  loom_union_ctx_t* ctx = (loom_union_ctx_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "anyOf/oneOf branches must be schema objects");
  }
  uint32_t br = 0;
  IREE_RETURN_IF_ERROR(loom_compile_schema_node(
      ctx->c, value, 0, LOOM_SCHEMA_INVALID_RULE, ctx->depth + 1, &br));
  loom_serve_text_grammar_elem_t e = loom_serve_text_grammar_elem_rule_ref(br);
  return loom_serve_text_grammar_builder_add_alt(&ctx->c->builder,
                                                 ctx->target_rule, &e, 1);
}

// Unescapes JSON pointer segment (~1 -> '/', ~0 -> '~').
static iree_status_t loom_unescape_json_pointer(iree_string_view_t raw,
                                                iree_string_builder_t* out) {
  iree_string_builder_reset(out);
  for (iree_host_size_t i = 0; i < raw.size; ++i) {
    if (raw.data[i] == '~' && i + 1 < raw.size) {
      if (raw.data[i + 1] == '1') {
        IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(out, "/"));
        ++i;
        continue;
      }
      if (raw.data[i + 1] == '0') {
        IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(out, "~"));
        ++i;
        continue;
      }
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
        out, iree_make_string_view(&raw.data[i], 1)));
  }
  return iree_ok_status();
}

static iree_status_t loom_lookup_ref_def(loom_schema_compiler_t* c,
                                         iree_string_view_t ref_raw,
                                         loom_schema_def_t** out_def) {
  *out_def = NULL;
  iree_string_builder_t unesc, ptr_name;
  iree_string_builder_initialize(c->allocator, &unesc);
  iree_string_builder_initialize(c->allocator, &ptr_name);
  iree_status_t status = loom_unescape_into_builder(ref_raw, &unesc);
  bool is_definitions = false;
  iree_string_view_t ref_str = iree_string_builder_view(&unesc);
  if (iree_status_is_ok(status)) {
    if (iree_string_view_consume_prefix(&ref_str, IREE_SV("#/$defs/"))) {
      is_definitions = false;
    } else if (iree_string_view_consume_prefix(&ref_str,
                                               IREE_SV("#/definitions/"))) {
      is_definitions = true;
    } else {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "unsupported $ref '%.*s' (expected '#/$defs/...' or '#/definitions/...')",
          (int)ref_str.size, ref_str.data);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_unescape_json_pointer(ref_str, &ptr_name);
  }

  loom_schema_def_t* found = NULL;
  if (iree_status_is_ok(status)) {
    const iree_string_view_t target = iree_string_builder_view(&ptr_name);
    for (iree_host_size_t i = 0; i < c->def_count; ++i) {
      if (c->defs[i].is_definitions == is_definitions &&
          c->defs[i].name_len == target.size &&
          memcmp(c->defs[i].name, target.data, target.size) == 0) {
        found = &c->defs[i];
        break;
      }
    }
    if (!found) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "unresolved $ref target '%.*s'",
                                (int)target.size, target.data);
    }
  }

  iree_string_builder_deinitialize(&ptr_name);
  iree_string_builder_deinitialize(&unesc);
  IREE_RETURN_IF_ERROR(status);
  *out_def = found;
  return iree_ok_status();
}

static iree_status_t loom_resolve_ref(loom_schema_compiler_t* c,
                                      iree_string_view_t ref_raw,
                                      uint32_t depth, uint32_t* out_rule) {
  IREE_RETURN_IF_ERROR(loom_compiler_consume_visit(c));
  loom_schema_def_t* found = NULL;
  IREE_RETURN_IF_ERROR(loom_lookup_ref_def(c, ref_raw, &found));

  if (found->in_progress && found->entered_guard_epoch == c->guard_epoch) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "cyclic $ref '%s' without intervening token",
                            found->name);
  }
  if (found->compiled) {
    *out_rule = found->compiled_rule;
    return iree_ok_status();
  }

  uint32_t def_rule = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &def_rule));
  found->compiled_rule = def_rule;
  found->compiled = true;
  found->in_progress = true;
  found->entered_guard_epoch = c->guard_epoch;

  uint32_t dummy = 0;
  iree_status_t status = loom_compile_schema_node(
      c, found->schema_json, 0, def_rule, depth + 1, &dummy);
  found->in_progress = false;
  IREE_RETURN_IF_ERROR(status);
  *out_rule = def_rule;
  return iree_ok_status();
}

static iree_status_t loom_compile_single_type(loom_schema_compiler_t* c,
                                              const loom_parsed_schema_t* ps,
                                              uint32_t type_bit,
                                              uint32_t target_rule,
                                              uint32_t depth) {
  switch (type_bit) {
    case LOOM_SCHEMA_TYPE_NULL: {
      uint32_t r = 0;
      IREE_RETURN_IF_ERROR(loom_get_rule_null(c, &r));
      loom_serve_text_grammar_elem_t e = loom_serve_text_grammar_elem_rule_ref(r);
      return loom_serve_text_grammar_builder_add_alt(&c->builder, target_rule,
                                                     &e, 1);
    }
    case LOOM_SCHEMA_TYPE_BOOLEAN: {
      uint32_t r = 0;
      IREE_RETURN_IF_ERROR(loom_get_rule_bool(c, &r));
      loom_serve_text_grammar_elem_t e = loom_serve_text_grammar_elem_rule_ref(r);
      return loom_serve_text_grammar_builder_add_alt(&c->builder, target_rule,
                                                     &e, 1);
    }
    case LOOM_SCHEMA_TYPE_INTEGER: {
      uint32_t r = 0;
      IREE_RETURN_IF_ERROR(loom_get_rule_int(c, &r));
      loom_serve_text_grammar_elem_t e = loom_serve_text_grammar_elem_rule_ref(r);
      return loom_serve_text_grammar_builder_add_alt(&c->builder, target_rule,
                                                     &e, 1);
    }
    case LOOM_SCHEMA_TYPE_NUMBER: {
      uint32_t r = 0;
      IREE_RETURN_IF_ERROR(loom_get_rule_number(c, &r));
      loom_serve_text_grammar_elem_t e = loom_serve_text_grammar_elem_rule_ref(r);
      return loom_serve_text_grammar_builder_add_alt(&c->builder, target_rule,
                                                     &e, 1);
    }
    case LOOM_SCHEMA_TYPE_STRING:
      return loom_compile_string_schema(c, ps, target_rule);
    case LOOM_SCHEMA_TYPE_ARRAY:
      return loom_compile_array_schema(c, ps, target_rule, depth);
    case LOOM_SCHEMA_TYPE_OBJECT:
      return loom_compile_object_schema(c, ps, target_rule, depth);
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported JSON Schema type bit");
  }
}

// Helper: adds a "null" alternative to |rule_id|.
static iree_status_t loom_add_null_alt(loom_schema_compiler_t* c,
                                       uint32_t rule_id) {
  uint32_t null_r = 0;
  IREE_RETURN_IF_ERROR(loom_get_rule_null(c, &null_r));
  loom_serve_text_grammar_elem_t e =
      loom_serve_text_grammar_elem_rule_ref(null_r);
  return loom_serve_text_grammar_builder_add_alt(&c->builder, rule_id, &e, 1);
}

static bool loom_schema_is_metadata_only(const loom_parsed_schema_t* ps) {
  return !ps->has_type && !ps->has_ref && !ps->has_const && !ps->has_enum &&
         !ps->has_any_of && !ps->has_one_of && !ps->has_all_of &&
         !ps->has_properties && !ps->has_required &&
         !ps->has_additional_properties && !ps->has_items &&
         !ps->has_prefix_items && !ps->has_min_items && !ps->has_max_items &&
         !ps->has_min_length && !ps->has_max_length && !ps->has_pattern;
}

typedef struct loom_sv_vec_t {
  iree_allocator_t allocator;
  iree_string_view_t* items;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_sv_vec_t;

static iree_status_t loom_sv_vec_push(loom_sv_vec_t* v, iree_string_view_t sv) {
  if (v->count + 1 > v->capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        v->allocator, v->count + 1, sizeof(*v->items), &v->capacity,
        (void**)&v->items));
  }
  v->items[v->count++] = sv;
  return iree_ok_status();
}

static iree_status_t loom_visit_allof_collect(void* user_data,
                                              iree_host_size_t index,
                                              iree_json_value_type_t type,
                                              iree_string_view_t value) {
  (void)index;
  loom_sv_vec_t* v = (loom_sv_vec_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "allOf branches must be schema objects");
  }
  return loom_sv_vec_push(v, value);
}

typedef struct loom_allof_merge_prop_ctx_t {
  loom_props_list_t* props;
} loom_allof_merge_prop_ctx_t;

static iree_status_t loom_visit_allof_property(void* user_data,
                                               iree_string_view_t key,
                                               iree_json_value_type_t type,
                                               iree_string_view_t value) {
  loom_allof_merge_prop_ctx_t* ctx = (loom_allof_merge_prop_ctx_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "property '%.*s' schema must be an object",
                            (int)key.size, key.data);
  }
  iree_string_builder_t unesc;
  iree_string_builder_initialize(ctx->props->allocator, &unesc);
  iree_status_t status = loom_unescape_into_builder(key, &unesc);
  if (iree_status_is_ok(status)) {
    const iree_string_view_t decoded = iree_string_builder_view(&unesc);
    const iree_string_view_t trimmed_val = loom_trim_json_ws(value);
    for (iree_host_size_t i = 0; i < ctx->props->count; ++i) {
      if (ctx->props->items[i].name_len == decoded.size &&
          memcmp(ctx->props->items[i].name, decoded.data, decoded.size) == 0) {
        const iree_string_view_t existing =
            loom_trim_json_ws(ctx->props->items[i].schema_json);
        if (!iree_string_view_equal(existing, trimmed_val)) {
          status = iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "conflicting schemas for property '%.*s' in allOf",
              (int)decoded.size, decoded.data);
        }
        iree_string_builder_deinitialize(&unesc);
        return status;
      }
    }
    iree_string_builder_deinitialize(&unesc);
    return loom_visit_property(ctx->props, key, type, value);
  }
  iree_string_builder_deinitialize(&unesc);
  return status;
}

// Flattens allOf branches (resolving $ref and nested allOf) into |out_leaves|.
static iree_status_t loom_flatten_allof_branches(loom_schema_compiler_t* c,
                                                 iree_string_view_t all_of_arr,
                                                 uint32_t depth,
                                                 loom_sv_vec_t* out_leaves) {
  IREE_RETURN_IF_ERROR(loom_compiler_consume_visit(c));
  if (depth > LOOM_SCHEMA_MAX_DEPTH) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "allOf nesting depth exceeds maximum (%u)",
                            LOOM_SCHEMA_MAX_DEPTH);
  }
  loom_sv_vec_t raw = {.allocator = c->allocator};
  iree_status_t status = loom_normalize_json_status(
      iree_json_enumerate_array_typed(all_of_arr, loom_visit_allof_collect,
                                      &raw));
  for (iree_host_size_t i = 0; i < raw.count && iree_status_is_ok(status);
       ++i) {
    iree_string_view_t cur = raw.items[i];
    uint32_t hops = 0;
    while (iree_status_is_ok(status)) {
      loom_parsed_schema_t bps;
      status = loom_parse_schema_object(cur, &bps);
      if (!iree_status_is_ok(status)) break;
      if (bps.has_ref) {
        if (++hops > LOOM_SCHEMA_MAX_DEPTH) {
          status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "cyclic $ref in allOf");
          break;
        }
        status = loom_compiler_consume_visit(c);
        if (!iree_status_is_ok(status)) break;
        loom_schema_def_t* def = NULL;
        status = loom_lookup_ref_def(c, bps.ref_raw, &def);
        if (!iree_status_is_ok(status)) break;
        cur = def->schema_json;
        continue;
      }
      if (bps.has_all_of) {
        status = loom_flatten_allof_branches(c, bps.all_of_array, depth + 1,
                                             out_leaves);
        break;
      }
      if (!loom_schema_is_metadata_only(&bps)) {
        status = loom_sv_vec_push(out_leaves, cur);
      }
      break;
    }
  }
  iree_allocator_free(c->allocator, raw.items);
  return status;
}

// Merges compatible object allOf leaves into |props|, |allow_additional|, and
// |additional_schema|. Returns INVALID_ARGUMENT for unmergeable schemas.
static iree_status_t loom_merge_allof_objects(
    loom_schema_compiler_t* c, const loom_sv_vec_t* leaves,
    loom_props_list_t* out_props, bool* out_allow_additional,
    bool* out_additional_is_schema, iree_string_view_t* out_additional_schema) {
  *out_allow_additional = true;
  *out_additional_is_schema = false;
  *out_additional_schema = iree_string_view_empty();
  loom_sv_vec_t required_arrays = {.allocator = c->allocator};
  iree_status_t status = iree_ok_status();

  for (iree_host_size_t i = 0; i < leaves->count && iree_status_is_ok(status);
       ++i) {
    loom_parsed_schema_t ps;
    status = loom_parse_schema_object(leaves->items[i], &ps);
    if (!iree_status_is_ok(status)) break;
    const bool is_compat_obj =
        !ps.has_const && !ps.has_enum && !ps.has_any_of && !ps.has_one_of &&
        !ps.has_items && !ps.has_prefix_items && !ps.has_min_items &&
        !ps.has_max_items && !ps.has_min_length && !ps.has_max_length &&
        !ps.has_pattern &&
        (!ps.has_type || ps.type_bits == LOOM_SCHEMA_TYPE_OBJECT);
    if (!is_compat_obj) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "unsupported multi-constraint allOf schema (only single-branch or "
          "compatible object merges are supported)");
      break;
    }
    if (ps.has_properties) {
      loom_allof_merge_prop_ctx_t pctx = {.props = out_props};
      status = iree_json_enumerate_object_typed(ps.properties_obj,
                                                loom_visit_allof_property,
                                                &pctx);
    }
    if (iree_status_is_ok(status) && ps.has_required) {
      status = loom_sv_vec_push(&required_arrays, ps.required_array);
    }
    if (iree_status_is_ok(status) && ps.has_additional_properties) {
      if (ps.additional_properties_type == IREE_JSON_VALUE_TYPE_FALSE) {
        *out_allow_additional = false;
        *out_additional_is_schema = false;
        *out_additional_schema = iree_string_view_empty();
      } else if (ps.additional_properties_type == IREE_JSON_VALUE_TYPE_OBJECT &&
                 *out_allow_additional) {
        const iree_string_view_t trimmed =
            loom_trim_json_ws(ps.additional_properties_value);
        if (!*out_additional_is_schema) {
          *out_additional_is_schema = true;
          *out_additional_schema = ps.additional_properties_value;
        } else if (!iree_string_view_equal(
                       loom_trim_json_ws(*out_additional_schema), trimmed)) {
          status = iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "conflicting additionalProperties sub-schemas in allOf");
        }
      }
    }
  }

  for (iree_host_size_t i = 0;
       i < required_arrays.count && iree_status_is_ok(status); ++i) {
    loom_required_ctx_t rctx = {.props = out_props,
                                .allow_additional = *out_allow_additional};
    status = iree_json_enumerate_array_typed(required_arrays.items[i],
                                             loom_visit_required, &rctx);
  }
  iree_allocator_free(c->allocator, required_arrays.items);
  return status;
}

static iree_status_t loom_compile_schema_node(loom_schema_compiler_t* c,
                                              iree_string_view_t obj_json,
                                              uint32_t forced_type,
                                              uint32_t target_rule,
                                              uint32_t depth,
                                              uint32_t* out_rule) {
  IREE_RETURN_IF_ERROR(loom_compiler_consume_visit(c));
  if (depth > LOOM_SCHEMA_MAX_DEPTH) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "JSON Schema nesting depth exceeds maximum (%u)",
                            LOOM_SCHEMA_MAX_DEPTH);
  }
  loom_parsed_schema_t ps;
  IREE_RETURN_IF_ERROR(loom_parse_schema_object(obj_json, &ps));

  // $ref takes precedence.
  if (ps.has_ref && forced_type == 0) {
    uint32_t ref_rule = 0;
    IREE_RETURN_IF_ERROR(loom_resolve_ref(c, ps.ref_raw, depth, &ref_rule));
    if (target_rule != LOOM_SCHEMA_INVALID_RULE) {
      loom_serve_text_grammar_elem_t e =
          loom_serve_text_grammar_elem_rule_ref(ref_rule);
      IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
          &c->builder, target_rule, &e, 1));
      if (ps.nullable) {
        IREE_RETURN_IF_ERROR(loom_add_null_alt(c, target_rule));
      }
      *out_rule = target_rule;
    } else if (ps.nullable) {
      uint32_t wr = 0;
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_alloc_rule(&c->builder, &wr));
      loom_serve_text_grammar_elem_t e =
          loom_serve_text_grammar_elem_rule_ref(ref_rule);
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_add_alt(&c->builder, wr, &e, 1));
      IREE_RETURN_IF_ERROR(loom_add_null_alt(c, wr));
      *out_rule = wr;
    } else {
      *out_rule = ref_rule;
    }
    return iree_ok_status();
  }

  uint32_t r = target_rule;
  if (r == LOOM_SCHEMA_INVALID_RULE) {
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  }

  // const / enum (do NOT inject null when nullable unless null is in enum/const).
  if (ps.has_const && forced_type == 0) {
    uint32_t cr = 0;
    IREE_RETURN_IF_ERROR(
        loom_compile_json_const(c, ps.const_type, ps.const_value, depth + 1, &cr));
    loom_serve_text_grammar_elem_t e = loom_serve_text_grammar_elem_rule_ref(cr);
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, r, &e, 1));
    *out_rule = r;
    return iree_ok_status();
  }
  if (ps.has_enum && forced_type == 0) {
    loom_enum_ctx_t ectx = {.c = c, .target_rule = r, .depth = depth};
    IREE_RETURN_IF_ERROR(
        iree_json_enumerate_array_typed(ps.enum_array, loom_visit_enum_item,
                                        &ectx));
    *out_rule = r;
    return iree_ok_status();
  }

  // allOf (single-branch or compatible object schema merge).
  if (ps.has_all_of && forced_type == 0) {
    loom_sv_vec_t leaves = {.allocator = c->allocator};
    iree_status_t status =
        loom_flatten_allof_branches(c, ps.all_of_array, depth + 1, &leaves);
    if (iree_status_is_ok(status)) {
      if (leaves.count == 0) {
        status = loom_get_rule_any_json(c);
        if (iree_status_is_ok(status)) {
          loom_serve_text_grammar_elem_t e =
              loom_serve_text_grammar_elem_rule_ref(c->rule_any_value);
          status = loom_serve_text_grammar_builder_add_alt(&c->builder, r, &e, 1);
        }
      } else if (leaves.count == 1) {
        uint32_t dummy = 0;
        status = loom_compile_schema_node(c, leaves.items[0], 0, r, depth + 1,
                                          &dummy);
      } else {
        loom_props_list_t props = {.allocator = c->allocator};
        bool allow_addl = true;
        bool addl_is_schema = false;
        iree_string_view_t addl_schema = iree_string_view_empty();
        status = loom_merge_allof_objects(c, &leaves, &props, &allow_addl,
                                          &addl_is_schema, &addl_schema);
        if (iree_status_is_ok(status)) {
          status = loom_compile_object_props(c, &props, allow_addl,
                                             addl_is_schema, addl_schema, r,
                                             depth);
        }
        loom_props_list_deinit(&props);
      }
    }
    iree_allocator_free(c->allocator, leaves.items);
    IREE_RETURN_IF_ERROR(status);
    if (ps.nullable) {
      IREE_RETURN_IF_ERROR(loom_add_null_alt(c, r));
    }
    *out_rule = r;
    return iree_ok_status();
  }

  // anyOf / oneOf.
  if ((ps.has_any_of || ps.has_one_of) && forced_type == 0) {
    loom_union_ctx_t uctx = {.c = c, .target_rule = r, .depth = depth};
    iree_string_view_t arr = ps.has_any_of ? ps.any_of_array : ps.one_of_array;
    IREE_RETURN_IF_ERROR(
        iree_json_enumerate_array_typed(arr, loom_visit_union_branch, &uctx));
    if (ps.nullable) {
      IREE_RETURN_IF_ERROR(loom_add_null_alt(c, r));
    }
    *out_rule = r;
    return iree_ok_status();
  }

  // Type resolution.
  uint32_t type_bits = forced_type ? forced_type : ps.type_bits;
  if (type_bits == LOOM_SCHEMA_TYPE_NONE) {
    // Infer type from structural keywords when "type" is omitted.
    if (ps.has_properties || ps.has_required || ps.has_additional_properties) {
      type_bits = LOOM_SCHEMA_TYPE_OBJECT;
    } else if (ps.has_items || ps.has_prefix_items || ps.has_min_items ||
               ps.has_max_items) {
      type_bits = LOOM_SCHEMA_TYPE_ARRAY;
    } else if (ps.has_min_length || ps.has_max_length || ps.has_pattern) {
      type_bits = LOOM_SCHEMA_TYPE_STRING;
    } else {
      // Empty unconstrained schema {} -> any JSON value (already includes null).
      IREE_RETURN_IF_ERROR(loom_get_rule_any_json(c));
      loom_serve_text_grammar_elem_t e =
          loom_serve_text_grammar_elem_rule_ref(c->rule_any_value);
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_add_alt(&c->builder, r, &e, 1));
      *out_rule = r;
      return iree_ok_status();
    }
  }
  if (ps.nullable) {
    type_bits |= LOOM_SCHEMA_TYPE_NULL;
  }

  // Check if single type bit or union of multiple type bits.
  if ((type_bits & (type_bits - 1u)) == 0u) {
    IREE_RETURN_IF_ERROR(loom_compile_single_type(c, &ps, type_bits, r, depth));
  } else {
    const uint32_t all_bits[] = {
        LOOM_SCHEMA_TYPE_OBJECT,  LOOM_SCHEMA_TYPE_ARRAY,
        LOOM_SCHEMA_TYPE_STRING,  LOOM_SCHEMA_TYPE_INTEGER,
        LOOM_SCHEMA_TYPE_NUMBER,  LOOM_SCHEMA_TYPE_BOOLEAN,
        LOOM_SCHEMA_TYPE_NULL,
    };
    for (size_t i = 0; i < IREE_ARRAYSIZE(all_bits); ++i) {
      if (!(type_bits & all_bits[i])) continue;
      uint32_t br = 0;
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_alloc_rule(&c->builder, &br));
      IREE_RETURN_IF_ERROR(
          loom_compile_single_type(c, &ps, all_bits[i], br, depth + 1));
      loom_serve_text_grammar_elem_t e =
          loom_serve_text_grammar_elem_rule_ref(br);
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_add_alt(&c->builder, r, &e, 1));
    }
  }

  *out_rule = r;
  return iree_ok_status();
}

// Wraps |body_rule| with optional thinking prefix and surrounding JSON ws.
static iree_status_t loom_finalize_with_wrapper(
    loom_schema_compiler_t* c, uint32_t body_rule, bool allow_thinking,
    bool trim_ws_around_body, loom_serve_text_grammar_program_t** out_program) {
  uint32_t root = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &root));
  uint32_t ws = 0;
  IREE_RETURN_IF_ERROR(loom_get_rule_ws(c, &ws));

  loom_serve_text_grammar_elem_t seq[4];
  iree_host_size_t n = 0;
  if (allow_thinking) {
    seq[n++] = loom_serve_text_grammar_elem_opaque(
        LOOM_SERVE_TEXT_GRAMMAR_ELEM_THINK_BODY);
  }
  if (trim_ws_around_body) {
    seq[n++] = loom_serve_text_grammar_elem_rule_ref(ws);
  }
  seq[n++] = loom_serve_text_grammar_elem_rule_ref(body_rule);
  if (trim_ws_around_body) {
    seq[n++] = loom_serve_text_grammar_elem_rule_ref(ws);
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, root, seq, n));
  loom_serve_text_grammar_builder_set_root(&c->builder, root);
  return loom_serve_text_grammar_builder_build(&c->builder, out_program);
}

//===----------------------------------------------------------------------===//
// Public JSON Object & JSON Schema Entry Points
//===----------------------------------------------------------------------===//

iree_status_t loom_serve_text_grammar_compile_json_object(
    bool allow_thinking, iree_allocator_t host_allocator,
    loom_serve_text_grammar_program_t** out_program) {
  if (out_program) *out_program = NULL;
  if (!out_program) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "out_program must not be null");
  }
  loom_schema_compiler_t c;
  loom_compiler_initialize(host_allocator, &c);
  iree_status_t status = loom_get_rule_any_json(&c);
  if (iree_status_is_ok(status)) {
    status = loom_finalize_with_wrapper(&c, c.rule_any_object, allow_thinking,
                                        /*trim_ws_around_body=*/true,
                                        out_program);
  }
  loom_compiler_deinitialize(&c);
  return status;
}

iree_status_t loom_serve_text_grammar_compile_json_schema(
    iree_string_view_t schema_json, bool allow_thinking,
    iree_allocator_t host_allocator,
    loom_serve_text_grammar_program_t** out_program) {
  if (out_program) *out_program = NULL;
  if (!out_program) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "out_program must not be null");
  }
  iree_string_view_t root_obj = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_validate_root_json_object(schema_json, &root_obj));

  loom_schema_compiler_t c;
  loom_compiler_initialize(host_allocator, &c);

  loom_parsed_schema_t root_ps;
  iree_status_t status = loom_parse_schema_object(root_obj, &root_ps);
  if (iree_status_is_ok(status)) {
    status = loom_register_root_defs(&c, &root_ps);
  }
  uint32_t body_rule = LOOM_SCHEMA_INVALID_RULE;
  if (iree_status_is_ok(status)) {
    status = loom_compile_schema_node(&c, root_obj, 0, LOOM_SCHEMA_INVALID_RULE,
                                      0, &body_rule);
  }
  if (iree_status_is_ok(status)) {
    status = loom_finalize_with_wrapper(&c, body_rule, allow_thinking,
                                        /*trim_ws_around_body=*/true,
                                        out_program);
  }
  loom_compiler_deinitialize(&c);
  return status;
}

//===----------------------------------------------------------------------===//
// Qwen XML Strict Tool Compiler (100% Aligned With tool_xml.c)
//===----------------------------------------------------------------------===//

enum loom_xml_hint_bits_e {
  LOOM_XML_HINT_STRING = 1u << 0,
  LOOM_XML_HINT_NULL = 1u << 1,
  LOOM_XML_HINT_JSON = 1u << 2,
};

static bool loom_xml_name_is_valid(iree_string_view_t name) {
  if (name.size == 0) return false;
  for (iree_host_size_t i = 0; i < name.size; ++i) {
    const unsigned char c = (unsigned char)name.data[i];
    if (c == '<' || c == '>' || c == '\0' || c == '\r' || c == '\n') {
      return false;
    }
  }
  return true;
}

static void loom_xml_hint_from_json_type(iree_json_value_type_t type,
                                         uint32_t* out_hints) {
  if (type == IREE_JSON_VALUE_TYPE_STRING) {
    *out_hints |= LOOM_XML_HINT_STRING;
  } else if (type == IREE_JSON_VALUE_TYPE_NULL) {
    *out_hints |= LOOM_XML_HINT_NULL;
  } else {
    *out_hints |= LOOM_XML_HINT_JSON;
  }
}

static iree_status_t loom_visit_xml_enum_hint(void* user_data,
                                              iree_host_size_t index,
                                              iree_json_value_type_t type,
                                              iree_string_view_t value) {
  (void)index;
  (void)value;
  loom_xml_hint_from_json_type(type, (uint32_t*)user_data);
  return iree_ok_status();
}

// Mirrors loom_serve_text_tool_xml_hints() in tool_xml.c 100%, with per-$def
// memoization and visit-budget protection against exponential $ref DAGs.
static iree_status_t loom_infer_xml_hints(loom_schema_compiler_t* c,
                                          iree_string_view_t schema_obj,
                                          uint32_t depth, uint32_t* out_hints);

typedef struct loom_xml_union_hint_ctx_t {
  loom_schema_compiler_t* c;
  uint32_t depth;
  uint32_t hints;
} loom_xml_union_hint_ctx_t;

static iree_status_t loom_visit_xml_hint_branch(void* user_data,
                                                iree_host_size_t index,
                                                iree_json_value_type_t type,
                                                iree_string_view_t value) {
  (void)index;
  loom_xml_union_hint_ctx_t* ctx = (loom_xml_union_hint_ctx_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "anyOf/oneOf/allOf branch must be a schema object");
  }
  return loom_infer_xml_hints(ctx->c, value, ctx->depth + 1, &ctx->hints);
}

static iree_status_t loom_infer_xml_hints(loom_schema_compiler_t* c,
                                          iree_string_view_t schema_obj,
                                          uint32_t depth, uint32_t* out_hints) {
  IREE_RETURN_IF_ERROR(loom_compiler_consume_visit(c));
  if (depth > LOOM_SCHEMA_MAX_DEPTH) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "XML parameter schema nesting too deep");
  }
  loom_parsed_schema_t ps;
  IREE_RETURN_IF_ERROR(loom_parse_schema_object(schema_obj, &ps));
  if (ps.nullable) {
    *out_hints |= LOOM_XML_HINT_NULL;
  }
  if (ps.has_ref) {
    loom_schema_def_t* def = NULL;
    IREE_RETURN_IF_ERROR(loom_lookup_ref_def(c, ps.ref_raw, &def));
    if (def->xml_hints_known) {
      *out_hints |= def->xml_hints;
      return iree_ok_status();
    }
    if (def->xml_hints_in_progress) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "cyclic $ref '%s' in XML parameter schema",
                              def->name);
    }
    def->xml_hints_in_progress = true;
    uint32_t def_hints = 0;
    iree_status_t status =
        loom_infer_xml_hints(c, def->schema_json, depth + 1, &def_hints);
    def->xml_hints_in_progress = false;
    IREE_RETURN_IF_ERROR(status);
    def->xml_hints = def_hints;
    def->xml_hints_known = true;
    *out_hints |= def_hints;
    return iree_ok_status();
  }
  if (ps.has_type) {
    if (ps.type_bits & LOOM_SCHEMA_TYPE_STRING) {
      *out_hints |= LOOM_XML_HINT_STRING;
    }
    if (ps.type_bits & LOOM_SCHEMA_TYPE_NULL) {
      *out_hints |= LOOM_XML_HINT_NULL;
    }
    if (ps.type_bits &
        (LOOM_SCHEMA_TYPE_INTEGER | LOOM_SCHEMA_TYPE_NUMBER |
         LOOM_SCHEMA_TYPE_BOOLEAN | LOOM_SCHEMA_TYPE_OBJECT |
         LOOM_SCHEMA_TYPE_ARRAY)) {
      *out_hints |= LOOM_XML_HINT_JSON;
    }
    return iree_ok_status();
  }
  if (ps.has_any_of || ps.has_one_of || ps.has_all_of) {
    loom_xml_union_hint_ctx_t ctx = {.c = c, .depth = depth, .hints = 0};
    iree_string_view_t arr = ps.has_any_of
                                 ? ps.any_of_array
                                 : (ps.has_one_of ? ps.one_of_array
                                                  : ps.all_of_array);
    IREE_RETURN_IF_ERROR(
        iree_json_enumerate_array_typed(arr, loom_visit_xml_hint_branch, &ctx));
    *out_hints |= ctx.hints;
    return iree_ok_status();
  }
  if (ps.has_const) {
    loom_xml_hint_from_json_type(ps.const_type, out_hints);
    return iree_ok_status();
  }
  if (ps.has_enum) {
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        ps.enum_array, loom_visit_xml_enum_hint, out_hints));
    return iree_ok_status();
  }
  if (ps.has_properties || ps.has_required || ps.has_additional_properties ||
      ps.has_items || ps.has_prefix_items || ps.has_min_items ||
      ps.has_max_items) {
    *out_hints |= LOOM_XML_HINT_JSON;
  }
  return iree_ok_status();
}

// Emits a single framed raw XML string literal into |target_rule| so
// tool_xml.c:285-290 framing newline stripping recovers |raw| 100% losslessly:
// - Leading '\n' or "\r\n": mandatory leading "\n", else opt_nl ("" | "\n").
// - Trailing '\n': mandatory trailing "\n".
// - Trailing '\r': opt_crlf ("" | "\r\n") -- NEVER bare '\n', which tool_xml.c
//   would strip together with the content's trailing '\r' as "\r\n"!
// - Otherwise: opt_nl ("" | "\n").
static iree_status_t loom_add_framed_xml_literal(loom_schema_compiler_t* c,
                                                 uint32_t target_rule,
                                                 iree_string_view_t raw) {
  if (iree_string_view_find(raw, IREE_SV("</parameter>"), 0) !=
      IREE_STRING_VIEW_NPOS) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "XML string enum literal cannot contain '</parameter>'");
  }
  for (iree_host_size_t i = 0; i < raw.size; ++i) {
    if (raw.data[i] == '\0') {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "XML string enum literal cannot contain NUL");
    }
  }
  uint32_t opt_nl = 0, opt_crlf = 0;
  IREE_RETURN_IF_ERROR(loom_get_rule_opt_nl(c, &opt_nl));
  IREE_RETURN_IF_ERROR(loom_get_rule_opt_crlf(c, &opt_crlf));
  loom_serve_text_grammar_elem_t nl_req, lit;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("\n"), &nl_req));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_make_literal(&c->builder, raw, &lit));

  const bool needs_lead_nl =
      (raw.size >= 1 && raw.data[0] == '\n') ||
      (raw.size >= 2 && raw.data[0] == '\r' && raw.data[1] == '\n');
  const bool ends_lf = (raw.size >= 1 && raw.data[raw.size - 1] == '\n');
  const bool ends_cr = (raw.size >= 1 && raw.data[raw.size - 1] == '\r');

  const loom_serve_text_grammar_elem_t lead_e =
      needs_lead_nl ? nl_req : loom_serve_text_grammar_elem_rule_ref(opt_nl);
  const loom_serve_text_grammar_elem_t trail_e =
      ends_lf ? nl_req
              : (ends_cr ? loom_serve_text_grammar_elem_rule_ref(opt_crlf)
                         : loom_serve_text_grammar_elem_rule_ref(opt_nl));
  loom_serve_text_grammar_elem_t seq[] = {lead_e, lit, trail_e};
  return loom_serve_text_grammar_builder_add_alt(&c->builder, target_rule, seq,
                                                 3);
}

static iree_status_t loom_add_framed_xml_null(loom_schema_compiler_t* c,
                                              uint32_t target_rule) {
  uint32_t opt_nl = 0;
  IREE_RETURN_IF_ERROR(loom_get_rule_opt_nl(c, &opt_nl));
  const loom_serve_text_grammar_elem_t opt_nl_e =
      loom_serve_text_grammar_elem_rule_ref(opt_nl);
  loom_serve_text_grammar_elem_t null_lit;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("null"), &null_lit));
  loom_serve_text_grammar_elem_t seq[] = {opt_nl_e, null_lit, opt_nl_e};
  return loom_serve_text_grammar_builder_add_alt(&c->builder, target_rule, seq,
                                                 3);
}

typedef struct loom_xml_raw_enum_ctx_t {
  loom_schema_compiler_t* c;
  uint32_t target_rule;
  bool allow_null;
  iree_host_size_t emitted_count;
} loom_xml_raw_enum_ctx_t;

static iree_status_t loom_visit_xml_raw_enum(void* user_data,
                                             iree_host_size_t index,
                                             iree_json_value_type_t type,
                                             iree_string_view_t value) {
  (void)index;
  loom_xml_raw_enum_ctx_t* ctx = (loom_xml_raw_enum_ctx_t*)user_data;
  if (type == IREE_JSON_VALUE_TYPE_NULL) {
    if (!ctx->allow_null) return iree_ok_status();
    ctx->emitted_count++;
    return loom_add_framed_xml_null(ctx->c, ctx->target_rule);
  }
  if (type != IREE_JSON_VALUE_TYPE_STRING) {
    // In a HINT_STRING parameter, tool_xml.c quotes non-null text as a string,
    // so non-string enum items cannot be emitted without violating the schema.
    return iree_ok_status();
  }
  iree_string_builder_t unesc;
  iree_string_builder_initialize(ctx->c->allocator, &unesc);
  iree_status_t status = loom_unescape_into_builder(value, &unesc);
  if (iree_status_is_ok(status)) {
    status = loom_add_framed_xml_literal(ctx->c, ctx->target_rule,
                                         iree_string_builder_view(&unesc));
    if (iree_status_is_ok(status)) ctx->emitted_count++;
  }
  iree_string_builder_deinitialize(&unesc);
  return status;
}

// Compiles a framed raw XML string value body (no <parameter> tags; includes
// lossless framing newlines around constrained values) for a schema node whose
// tool_xml representation is string / nullable string / mixed string+JSON.
// Sets |*out_is_unconstrained| if it reduces to ELEM_XML_STRING_BODY.
// Sets |*out_skip_branch| if this branch is a non-string/non-null JSON branch
// inside a HINT_STRING union (which tool_xml.c would quote as a string).
static iree_status_t loom_compile_xml_string_value(
    loom_schema_compiler_t* c, iree_string_view_t prop_schema, uint32_t depth,
    uint32_t* out_val_rule, bool* out_is_unconstrained, bool* out_skip_branch);

typedef struct loom_xml_union_str_ctx_t {
  loom_schema_compiler_t* c;
  uint32_t target_rule;
  uint32_t depth;
  bool any_unconstrained;
  iree_host_size_t emitted_count;
} loom_xml_union_str_ctx_t;

static iree_status_t loom_visit_xml_union_str_branch(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  (void)index;
  loom_xml_union_str_ctx_t* ctx = (loom_xml_union_str_ctx_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "anyOf/oneOf branch must be a schema object");
  }
  uint32_t br = 0;
  bool unconstr = false;
  bool skip = false;
  IREE_RETURN_IF_ERROR(loom_compile_xml_string_value(
      ctx->c, value, ctx->depth + 1, &br, &unconstr, &skip));
  if (skip) return iree_ok_status();
  if (unconstr) {
    ctx->any_unconstrained = true;
    ctx->emitted_count++;
    return iree_ok_status();
  }
  ctx->emitted_count++;
  loom_serve_text_grammar_elem_t e = loom_serve_text_grammar_elem_rule_ref(br);
  return loom_serve_text_grammar_builder_add_alt(&ctx->c->builder,
                                                 ctx->target_rule, &e, 1);
}

static iree_status_t loom_compile_xml_string_value(
    loom_schema_compiler_t* c, iree_string_view_t prop_schema, uint32_t depth,
    uint32_t* out_val_rule, bool* out_is_unconstrained, bool* out_skip_branch) {
  *out_val_rule = LOOM_SCHEMA_INVALID_RULE;
  *out_is_unconstrained = false;
  *out_skip_branch = false;
  IREE_RETURN_IF_ERROR(loom_compiler_consume_visit(c));
  if (depth > LOOM_SCHEMA_MAX_DEPTH) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "XML parameter schema nesting too deep");
  }
  loom_parsed_schema_t ps;
  IREE_RETURN_IF_ERROR(loom_parse_schema_object(prop_schema, &ps));

  if (ps.has_ref) {
    loom_schema_def_t* def = NULL;
    IREE_RETURN_IF_ERROR(loom_lookup_ref_def(c, ps.ref_raw, &def));
    if (!def->xml_str_compiled) {
      if (def->xml_str_in_progress) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "cyclic $ref '%s' in XML parameter schema",
                                def->name);
      }
      def->xml_str_in_progress = true;
      uint32_t dr = LOOM_SCHEMA_INVALID_RULE;
      bool du = false;
      bool ds = false;
      iree_status_t status = loom_compile_xml_string_value(
          c, def->schema_json, depth + 1, &dr, &du, &ds);
      def->xml_str_in_progress = false;
      IREE_RETURN_IF_ERROR(status);
      def->xml_str_compiled = true;
      def->xml_str_rule = dr;
      def->xml_str_unconstrained = du;
      def->xml_str_skip_branch = ds;
    }
    if (def->xml_str_unconstrained) {
      *out_is_unconstrained = true;
      return iree_ok_status();
    }
    if (def->xml_str_skip_branch) {
      if (ps.nullable) {
        uint32_t r = 0;
        IREE_RETURN_IF_ERROR(
            loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
        IREE_RETURN_IF_ERROR(loom_add_framed_xml_null(c, r));
        *out_val_rule = r;
        return iree_ok_status();
      }
      *out_skip_branch = true;
      return iree_ok_status();
    }
    if (ps.nullable) {
      uint32_t wr = 0;
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_alloc_rule(&c->builder, &wr));
      loom_serve_text_grammar_elem_t e =
          loom_serve_text_grammar_elem_rule_ref(def->xml_str_rule);
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_add_alt(&c->builder, wr, &e, 1));
      IREE_RETURN_IF_ERROR(loom_add_framed_xml_null(c, wr));
      *out_val_rule = wr;
      return iree_ok_status();
    }
    *out_val_rule = def->xml_str_rule;
    return iree_ok_status();
  }

  if (ps.has_all_of) {
    loom_sv_vec_t leaves = {.allocator = c->allocator};
    iree_status_t status =
        loom_flatten_allof_branches(c, ps.all_of_array, depth + 1, &leaves);
    if (iree_status_is_ok(status)) {
      if (leaves.count == 0) {
        *out_is_unconstrained = true;
      } else if (leaves.count == 1) {
        status = loom_compile_xml_string_value(
            c, leaves.items[0], depth + 1, out_val_rule, out_is_unconstrained,
            out_skip_branch);
        if (iree_status_is_ok(status) && ps.nullable &&
            !*out_is_unconstrained) {
          uint32_t wr = 0;
          status =
              loom_serve_text_grammar_builder_alloc_rule(&c->builder, &wr);
          if (iree_status_is_ok(status) && !*out_skip_branch) {
            loom_serve_text_grammar_elem_t e =
                loom_serve_text_grammar_elem_rule_ref(*out_val_rule);
            status = loom_serve_text_grammar_builder_add_alt(&c->builder, wr,
                                                             &e, 1);
          }
          if (iree_status_is_ok(status)) {
            status = loom_add_framed_xml_null(c, wr);
          }
          if (iree_status_is_ok(status)) {
            *out_val_rule = wr;
            *out_skip_branch = false;
          }
        }
      } else {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "unsupported multi-constraint allOf in XML string parameter");
      }
    }
    iree_allocator_free(c->allocator, leaves.items);
    return status;
  }

  if (ps.has_any_of || ps.has_one_of) {
    uint32_t r = 0;
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
    loom_xml_union_str_ctx_t uctx = {.c = c,
                                     .target_rule = r,
                                     .depth = depth,
                                     .any_unconstrained = false,
                                     .emitted_count = 0};
    iree_string_view_t arr = ps.has_any_of ? ps.any_of_array : ps.one_of_array;
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        arr, loom_visit_xml_union_str_branch, &uctx));
    if (uctx.any_unconstrained) {
      *out_is_unconstrained = true;
      return iree_ok_status();
    }
    if (ps.nullable) {
      IREE_RETURN_IF_ERROR(loom_add_framed_xml_null(c, r));
      uctx.emitted_count++;
    }
    if (uctx.emitted_count == 0) {
      *out_skip_branch = true;
      return iree_ok_status();
    }
    *out_val_rule = r;
    return iree_ok_status();
  }

  // Pure null branch (inside e.g. anyOf: [string, null]).
  if (ps.has_type && ps.type_bits == LOOM_SCHEMA_TYPE_NULL && !ps.has_enum &&
      !ps.has_const) {
    uint32_t r = 0;
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
    IREE_RETURN_IF_ERROR(loom_add_framed_xml_null(c, r));
    *out_val_rule = r;
    return iree_ok_status();
  }

  // Non-string, non-null JSON branch inside a HINT_STRING union: tool_xml.c
  // always quotes non-null text as strings, so skip this branch so we never
  // emit e.g. "42" for {"type": "integer"}.
  if (ps.has_type && (ps.type_bits & LOOM_SCHEMA_TYPE_STRING) == 0u &&
      !ps.has_enum && !ps.has_const) {
    if ((ps.type_bits & LOOM_SCHEMA_TYPE_NULL) != 0u || ps.nullable) {
      uint32_t r = 0;
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
      IREE_RETURN_IF_ERROR(loom_add_framed_xml_null(c, r));
      *out_val_rule = r;
      return iree_ok_status();
    }
    *out_skip_branch = true;
    return iree_ok_status();
  }

  // Implicit non-string object/array branch inside a HINT_STRING union.
  if (!ps.has_type && !ps.has_enum && !ps.has_const &&
      (ps.has_properties || ps.has_required || ps.has_additional_properties ||
       ps.has_items || ps.has_prefix_items || ps.has_min_items ||
       ps.has_max_items)) {
    *out_skip_branch = true;
    return iree_ok_status();
  }

  const bool nullable =
      ((ps.type_bits & LOOM_SCHEMA_TYPE_NULL) != 0u) || ps.nullable;
  const bool has_constraint =
      ps.has_enum || ps.has_const || ps.has_pattern ||
      (ps.has_min_length && ps.min_length > 0) || ps.has_max_length;
  if (!has_constraint) {
    *out_is_unconstrained = true;
    return iree_ok_status();
  }

  uint32_t val_r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &val_r));
  if (ps.has_const) {
    loom_xml_raw_enum_ctx_t ectx = {
        .c = c, .target_rule = val_r, .allow_null = true, .emitted_count = 0};
    IREE_RETURN_IF_ERROR(
        loom_visit_xml_raw_enum(&ectx, 0, ps.const_type, ps.const_value));
    if (ectx.emitted_count == 0) {
      *out_skip_branch = true;
      return iree_ok_status();
    }
    *out_val_rule = val_r;
    return iree_ok_status();
  }
  if (ps.has_enum) {
    loom_xml_raw_enum_ctx_t ectx = {
        .c = c, .target_rule = val_r, .allow_null = true, .emitted_count = 0};
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        ps.enum_array, loom_visit_xml_raw_enum, &ectx));
    if (ectx.emitted_count == 0) {
      *out_skip_branch = true;
      return iree_ok_status();
    }
    *out_val_rule = val_r;
    return iree_ok_status();
  }

  uint32_t opt_nl = 0;
  IREE_RETURN_IF_ERROR(loom_get_rule_opt_nl(c, &opt_nl));
  const loom_serve_text_grammar_elem_t opt_nl_e =
      loom_serve_text_grammar_elem_rule_ref(opt_nl);

  if (ps.has_pattern) {
    iree_string_builder_t unesc;
    iree_string_builder_initialize(c->allocator, &unesc);
    iree_status_t status = loom_unescape_into_builder(ps.pattern_raw, &unesc);
    uint32_t pat_r = 0;
    bool saw_nl = false;
    bool saw_cr = false;
    if (iree_status_is_ok(status)) {
      status = loom_compile_regex(c, iree_string_builder_view(&unesc),
                                  /*xml_mode=*/true, &saw_nl, &saw_cr, &pat_r);
    }
    iree_string_builder_deinitialize(&unesc);
    IREE_RETURN_IF_ERROR(status);
    if (saw_nl || saw_cr) {
      // "\n" + BODY + "\r\n" is universally lossless under tool_xml.c:285-290.
      loom_serve_text_grammar_elem_t lead_nl, trail_crlf;
      IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
          &c->builder, IREE_SV("\n"), &lead_nl));
      IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
          &c->builder, IREE_SV("\r\n"), &trail_crlf));
      loom_serve_text_grammar_elem_t seq[] = {
          lead_nl, loom_serve_text_grammar_elem_rule_ref(pat_r), trail_crlf};
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_add_alt(&c->builder, val_r, seq, 3));
    } else {
      loom_serve_text_grammar_elem_t seq[] = {
          opt_nl_e, loom_serve_text_grammar_elem_rule_ref(pat_r), opt_nl_e};
      IREE_RETURN_IF_ERROR(
          loom_serve_text_grammar_builder_add_alt(&c->builder, val_r, seq, 3));
    }
  } else {
    if ((ps.has_min_length &&
         (ps.min_length < 0 ||
          ps.min_length > (int64_t)LOOM_SCHEMA_MAX_REPEAT)) ||
        (ps.has_max_length &&
         (ps.max_length < 0 ||
          ps.max_length > (int64_t)LOOM_SCHEMA_MAX_REPEAT))) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "XML string minLength/maxLength exceeds maximum (%u)",
          LOOM_SCHEMA_MAX_REPEAT);
    }
    uint32_t ch_r = 0;
    IREE_RETURN_IF_ERROR(loom_get_rule_xml_bounded_char(c, &ch_r));
    const uint32_t lo = ps.has_min_length ? (uint32_t)ps.min_length : 0u;
    const bool has_max = ps.has_max_length;
    const uint32_t hi = has_max ? (uint32_t)ps.max_length : 0u;
    uint32_t rep_r = 0;
    IREE_RETURN_IF_ERROR(
        loom_build_repeat_rule(c, ch_r, lo, has_max, hi, &rep_r));
    loom_serve_text_grammar_elem_t seq[] = {
        opt_nl_e, loom_serve_text_grammar_elem_rule_ref(rep_r), opt_nl_e};
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, val_r, seq, 3));
  }

  if (nullable) {
    IREE_RETURN_IF_ERROR(loom_add_framed_xml_null(c, val_r));
  }

  *out_val_rule = val_r;
  return iree_ok_status();
}

// Compiles a single Qwen XML parameter suffix (after factored "<parameter="):
//   KEY ">" + VALUE + "</parameter>"
static iree_status_t loom_compile_xml_parameter_body(
    loom_schema_compiler_t* c, iree_string_view_t key_name,
    iree_string_view_t prop_schema, bool has_schema, uint32_t* out_rule) {
  if (!loom_xml_name_is_valid(key_name)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid XML parameter name '%.*s'",
                            (int)key_name.size,
                            key_name.data ? key_name.data : "");
  }

  iree_string_builder_t tag;
  iree_string_builder_initialize(c->allocator, &tag);
  iree_status_t status = iree_string_builder_append_format(
      &tag, "%.*s>", (int)key_name.size, key_name.data);
  loom_serve_text_grammar_elem_t key_close_gt, close_tag;
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_make_literal(
        &c->builder, iree_string_builder_view(&tag), &key_close_gt);
  }
  iree_string_builder_deinitialize(&tag);
  IREE_RETURN_IF_ERROR(status);
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("</parameter>"), &close_tag));

  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));

  if (!has_schema || prop_schema.size == 0) {
    loom_serve_text_grammar_elem_t seq[] = {
        key_close_gt, loom_serve_text_grammar_elem_opaque(
                          LOOM_SERVE_TEXT_GRAMMAR_ELEM_XML_STRING_BODY)};
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, r, seq, 2));
    *out_rule = r;
    return iree_ok_status();
  }

  uint32_t hints = 0;
  IREE_RETURN_IF_ERROR(loom_infer_xml_hints(c, prop_schema, 0, &hints));

  uint32_t opt_nl = 0;
  IREE_RETURN_IF_ERROR(loom_get_rule_opt_nl(c, &opt_nl));
  const loom_serve_text_grammar_elem_t nl_opt_e =
      loom_serve_text_grammar_elem_rule_ref(opt_nl);

  // Case 1: Pure JSON/null parameter (tool_xml.c parses value as raw JSON!).
  const bool is_json_param =
      ((hints & (LOOM_XML_HINT_JSON | LOOM_XML_HINT_NULL)) != 0u) &&
      ((hints & LOOM_XML_HINT_STRING) == 0u);
  if (is_json_param) {
    uint32_t json_val = 0;
    IREE_RETURN_IF_ERROR(loom_compile_schema_node(
        c, prop_schema, 0, LOOM_SCHEMA_INVALID_RULE, 1, &json_val));
    loom_serve_text_grammar_elem_t seq[] = {
        key_close_gt, nl_opt_e, loom_serve_text_grammar_elem_rule_ref(json_val),
        nl_opt_e, close_tag};
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, r, seq, 5));
    *out_rule = r;
    return iree_ok_status();
  }

  // Case 2: String (or nullable / mixed string+JSON) parameter.
  uint32_t val_r = 0;
  bool unconstrained = false;
  bool skip_branch = false;
  IREE_RETURN_IF_ERROR(loom_compile_xml_string_value(
      c, prop_schema, 0, &val_r, &unconstrained, &skip_branch));
  if (unconstrained) {
    loom_serve_text_grammar_elem_t seq[] = {
        key_close_gt, loom_serve_text_grammar_elem_opaque(
                          LOOM_SERVE_TEXT_GRAMMAR_ELEM_XML_STRING_BODY)};
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, r, seq, 2));
    *out_rule = r;
    return iree_ok_status();
  }
  if (skip_branch) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "XML parameter '%.*s' has no representable string/null values",
        (int)key_name.size, key_name.data);
  }

  loom_serve_text_grammar_elem_t seq[] = {
      key_close_gt, loom_serve_text_grammar_elem_rule_ref(val_r), close_tag};
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, seq, 3));
  *out_rule = r;
  return iree_ok_status();
}

static iree_status_t loom_get_rule_xml_param_name(loom_schema_compiler_t* c,
                                                  uint32_t* out_rule) {
  if (c->rule_xml_param_name != LOOM_SCHEMA_INVALID_RULE) {
    *out_rule = c->rule_xml_param_name;
    return iree_ok_status();
  }
  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));
  loom_serve_text_grammar_char_class_t cc;
  loom_serve_text_grammar_char_class_clear(&cc);
  loom_serve_text_grammar_char_class_set_range(&cc, 'A', 'Z');
  loom_serve_text_grammar_char_class_set_range(&cc, 'a', 'z');
  loom_serve_text_grammar_char_class_set_range(&cc, '0', '9');
  loom_serve_text_grammar_char_class_set(&cc, '_');
  loom_serve_text_grammar_char_class_set(&cc, '-');
  loom_serve_text_grammar_char_class_set(&cc, '.');
  loom_serve_text_grammar_elem_t ch, ch_star;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_make_char_class(&c->builder, &cc, &ch));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_char_class_star(
      &c->builder, &cc, &ch_star));
  loom_serve_text_grammar_elem_t fseq[] = {ch, ch_star};
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_add_alt(&c->builder, r, fseq, 2));
  c->rule_xml_param_name = r;
  *out_rule = r;
  return iree_ok_status();
}

// Compiles one `NAME> ... </function>` body (after factored "<function="),
// factoring "<parameter=" once before optional parameter selection so optional
// tails consume O(1) active states prior to "<parameter=" / "</function>".
static iree_status_t loom_compile_xml_function(
    loom_schema_compiler_t* c, const loom_serve_text_tool_spec_t* tool,
    bool enforce_schema, uint32_t* out_rule) {
  if (!loom_xml_name_is_valid(tool->name)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid tool function name '%.*s'",
                            (int)tool->name.size,
                            tool->name.data ? tool->name.data : "");
  }

  iree_string_builder_t fn_tag;
  iree_string_builder_initialize(c->allocator, &fn_tag);
  iree_status_t status = iree_string_builder_append_format(
      &fn_tag, "%.*s>", (int)tool->name.size, tool->name.data);
  loom_serve_text_grammar_elem_t fn_name_gt, fn_close, param_open, gt,
      param_close;
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_make_literal(
        &c->builder, iree_string_builder_view(&fn_tag), &fn_name_gt);
  }
  iree_string_builder_deinitialize(&fn_tag);
  IREE_RETURN_IF_ERROR(status);
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("</function>"), &fn_close));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("<parameter="), &param_open));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV(">"), &gt));
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_make_literal(
      &c->builder, IREE_SV("</parameter>"), &param_close));

  uint32_t ws = 0;
  IREE_RETURN_IF_ERROR(loom_get_rule_ws(c, &ws));
  const loom_serve_text_grammar_elem_t ws_e =
      loom_serve_text_grammar_elem_rule_ref(ws);

  uint32_t r = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_alloc_rule(&c->builder, &r));

  const iree_string_view_t trimmed_schema =
      loom_trim_json_ws(tool->parameters_schema_json);

  // Non-strict tool (generic XML parameters allowed).
  if (!enforce_schema) {
    uint32_t pname = 0, after_ws = 0, loop_r = 0;
    IREE_RETURN_IF_ERROR(loom_get_rule_xml_param_name(c, &pname));
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_alloc_rule(&c->builder, &after_ws));
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_alloc_rule(&c->builder, &loop_r));
    loom_serve_text_grammar_elem_t more_seq[] = {
        param_open, loom_serve_text_grammar_elem_rule_ref(pname), gt,
        loom_serve_text_grammar_elem_opaque(
            LOOM_SERVE_TEXT_GRAMMAR_ELEM_XML_STRING_BODY),
        loom_serve_text_grammar_elem_rule_ref(loop_r)};
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
        &c->builder, after_ws, more_seq, 5));
    IREE_RETURN_IF_ERROR(loom_serve_text_grammar_builder_add_alt(
        &c->builder, after_ws, &fn_close, 1));
    loom_serve_text_grammar_elem_t lseq[] = {
        ws_e, loom_serve_text_grammar_elem_rule_ref(after_ws)};
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, loop_r, lseq, 2));
    loom_serve_text_grammar_elem_t fseq[] = {
        fn_name_gt, loom_serve_text_grammar_elem_rule_ref(loop_r)};
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, r, fseq, 2));
    *out_rule = r;
    return iree_ok_status();
  }

  // Strict tool with empty parameters schema -> zero-arg tool!
  if (trimmed_schema.size == 0) {
    loom_serve_text_grammar_elem_t seq[] = {fn_name_gt, ws_e, fn_close};
    IREE_RETURN_IF_ERROR(
        loom_serve_text_grammar_builder_add_alt(&c->builder, r, seq, 3));
    *out_rule = r;
    return iree_ok_status();
  }

  // Strict tool with JSON Schema parameters object.
  iree_string_view_t root_obj = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      loom_validate_root_json_object(trimmed_schema, &root_obj));
  loom_parsed_schema_t ps;
  IREE_RETURN_IF_ERROR(loom_parse_schema_object(root_obj, &ps));
  if (ps.has_type && !(ps.type_bits & LOOM_SCHEMA_TYPE_OBJECT)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tool '%.*s' parameters schema must be type object",
                            (int)tool->name.size, tool->name.data);
  }

  // Register tool-local $defs / definitions for parameter sub-schemas.
  loom_compiler_clear_defs(c);
  IREE_RETURN_IF_ERROR(loom_register_root_defs(c, &ps));

  // Default additionalProperties is true when omitted (JSON Schema standard).
  bool allow_additional = true;
  bool additional_is_schema = false;
  iree_string_view_t additional_schema = iree_string_view_empty();
  loom_props_list_t props = {.allocator = c->allocator};

  if (ps.has_all_of) {
    loom_sv_vec_t leaves = {.allocator = c->allocator};
    status = loom_flatten_allof_branches(c, ps.all_of_array, 1, &leaves);
    if (iree_status_is_ok(status) && leaves.count > 0) {
      status = loom_merge_allof_objects(c, &leaves, &props, &allow_additional,
                                        &additional_is_schema,
                                        &additional_schema);
    }
    iree_allocator_free(c->allocator, leaves.items);
  } else {
    if (ps.has_additional_properties) {
      if (ps.additional_properties_type == IREE_JSON_VALUE_TYPE_FALSE) {
        allow_additional = false;
      } else if (ps.additional_properties_type == IREE_JSON_VALUE_TYPE_OBJECT) {
        allow_additional = true;
        additional_is_schema = true;
        additional_schema = ps.additional_properties_value;
      }
    }
    if (ps.has_properties) {
      status = iree_json_enumerate_object_typed(ps.properties_obj,
                                                loom_visit_property, &props);
    }
    if (iree_status_is_ok(status) && ps.has_required) {
      loom_required_ctx_t rctx = {.props = &props,
                                  .allow_additional = allow_additional};
      status = iree_json_enumerate_array_typed(ps.required_array,
                                               loom_visit_required, &rctx);
    }
  }

  // Validate additionalProperties sub-schema for Qwen XML compatibility:
  // tool_xml.c always quotes undeclared parameter keys as JSON strings, so
  // non-string typed additionalProperties cannot be represented faithfully.
  uint32_t addl_val_rule = LOOM_SCHEMA_INVALID_RULE;
  bool addl_unconstrained = true;
  if (iree_status_is_ok(status) && allow_additional && additional_is_schema) {
    uint32_t ahints = 0;
    status = loom_infer_xml_hints(c, additional_schema, 0, &ahints);
    if (iree_status_is_ok(status)) {
      const bool addl_is_nonstring =
          ((ahints & (LOOM_XML_HINT_JSON | LOOM_XML_HINT_NULL)) != 0u) &&
          ((ahints & LOOM_XML_HINT_STRING) == 0u);
      if (addl_is_nonstring) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "Qwen XML tool '%.*s' cannot enforce non-string typed "
            "additionalProperties",
            (int)tool->name.size, tool->name.data);
      } else {
        bool skip_addl = false;
        status = loom_compile_xml_string_value(
            c, additional_schema, 0, &addl_val_rule, &addl_unconstrained,
            &skip_addl);
        if (iree_status_is_ok(status) && skip_addl) {
          status = iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "Qwen XML tool '%.*s' additionalProperties has no string values",
              (int)tool->name.size, tool->name.data);
        }
      }
    }
  }

  // Compile each declared parameter suffix: `KEY> VALUE </parameter>`.
  const uint32_t saved_epoch = c->guard_epoch;
  c->guard_epoch = ++c->next_guard_epoch;
  for (iree_host_size_t i = 0; i < props.count && iree_status_is_ok(status);
       ++i) {
    const bool use_addl =
        !props.items[i].has_explicit_schema && additional_is_schema;
    status = loom_compile_xml_parameter_body(
        c, iree_make_string_view(props.items[i].name, props.items[i].name_len),
        use_addl ? additional_schema : props.items[i].schema_json,
        props.items[i].has_explicit_schema || use_addl,
        &props.items[i].value_rule);
  }
  c->guard_epoch = saved_epoch;

  const iree_host_size_t K = props.count;
  uint8_t* has_req_from = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(c->allocator, K + 1, (void**)&has_req_from);
  }
  if (iree_status_is_ok(status)) {
    has_req_from[K] = 0;
    for (iree_host_size_t idx = K; idx > 0; --idx) {
      has_req_from[idx - 1] =
          (props.items[idx - 1].is_required || has_req_from[idx]) ? 1 : 0;
    }
  }

  // Base rules after all declared parameters (i == K).
  uint32_t after_next = LOOM_SCHEMA_INVALID_RULE;
  uint32_t pick_next = LOOM_SCHEMA_INVALID_RULE;
  if (iree_status_is_ok(status)) {
    status =
        loom_serve_text_grammar_builder_alloc_rule(&c->builder, &after_next);
  }
  if (iree_status_is_ok(status)) {
    if (!allow_additional) {
      loom_serve_text_grammar_elem_t end_seq[] = {ws_e, fn_close};
      status = loom_serve_text_grammar_builder_add_alt(&c->builder, after_next,
                                                       end_seq, 2);
    } else {
      uint32_t pname = 0, after_ws = 0;
      status = loom_get_rule_xml_param_name(c, &pname);
      if (iree_status_is_ok(status)) {
        status =
            loom_serve_text_grammar_builder_alloc_rule(&c->builder, &pick_next);
      }
      if (iree_status_is_ok(status)) {
        status =
            loom_serve_text_grammar_builder_alloc_rule(&c->builder, &after_ws);
      }
      if (iree_status_is_ok(status)) {
        if (addl_unconstrained) {
          loom_serve_text_grammar_elem_t pseq[] = {
              loom_serve_text_grammar_elem_rule_ref(pname), gt,
              loom_serve_text_grammar_elem_opaque(
                  LOOM_SERVE_TEXT_GRAMMAR_ELEM_XML_STRING_BODY),
              loom_serve_text_grammar_elem_rule_ref(after_next)};
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           pick_next, pseq, 4);
        } else {
          loom_serve_text_grammar_elem_t pseq[] = {
              loom_serve_text_grammar_elem_rule_ref(pname), gt,
              loom_serve_text_grammar_elem_rule_ref(addl_val_rule), param_close,
              loom_serve_text_grammar_elem_rule_ref(after_next)};
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           pick_next, pseq, 5);
        }
        if (iree_status_is_ok(status)) {
          loom_serve_text_grammar_elem_t mseq[] = {
              param_open, loom_serve_text_grammar_elem_rule_ref(pick_next)};
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           after_ws, mseq, 2);
        }
        if (iree_status_is_ok(status)) {
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           after_ws, &fn_close,
                                                           1);
        }
        if (iree_status_is_ok(status)) {
          loom_serve_text_grammar_elem_t aseq[] = {
              ws_e, loom_serve_text_grammar_elem_rule_ref(after_ws)};
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           after_next, aseq, 2);
        }
      }
    }
  }

  // Fold backwards from parameter K-1 down to 0:
  //   pick_param[i]  ::= param_body[i] after_param[i+1]
  //                    | pick_param[i+1]   (if !required && pick_next valid)
  //   after_param[i] ::= ws "<parameter=" pick_param[i]        (if has_req)
  //                   or ws ("<parameter=" pick_param[i] | "</function>")
  for (iree_host_size_t idx = K; idx > 0 && iree_status_is_ok(status); --idx) {
    const loom_prop_entry_t* prop = &props.items[idx - 1];
    uint32_t cur_pick = 0, cur_after = 0;
    status = loom_serve_text_grammar_builder_alloc_rule(&c->builder, &cur_pick);
    if (iree_status_is_ok(status)) {
      status =
          loom_serve_text_grammar_builder_alloc_rule(&c->builder, &cur_after);
    }
    if (iree_status_is_ok(status)) {
      loom_serve_text_grammar_elem_t emit_seq[] = {
          loom_serve_text_grammar_elem_rule_ref(prop->value_rule),
          loom_serve_text_grammar_elem_rule_ref(after_next)};
      status = loom_serve_text_grammar_builder_add_alt(&c->builder, cur_pick,
                                                       emit_seq, 2);
      if (iree_status_is_ok(status) && !prop->is_required &&
          pick_next != LOOM_SCHEMA_INVALID_RULE) {
        loom_serve_text_grammar_elem_t skip =
            loom_serve_text_grammar_elem_rule_ref(pick_next);
        status = loom_serve_text_grammar_builder_add_alt(&c->builder, cur_pick,
                                                         &skip, 1);
      }
    }
    if (iree_status_is_ok(status)) {
      if (has_req_from[idx - 1]) {
        loom_serve_text_grammar_elem_t seq[] = {
            ws_e, param_open, loom_serve_text_grammar_elem_rule_ref(cur_pick)};
        status = loom_serve_text_grammar_builder_add_alt(&c->builder, cur_after,
                                                         seq, 3);
      } else {
        uint32_t after_ws = 0;
        status =
            loom_serve_text_grammar_builder_alloc_rule(&c->builder, &after_ws);
        if (iree_status_is_ok(status)) {
          loom_serve_text_grammar_elem_t mseq[] = {
              param_open, loom_serve_text_grammar_elem_rule_ref(cur_pick)};
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           after_ws, mseq, 2);
        }
        if (iree_status_is_ok(status)) {
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           after_ws, &fn_close,
                                                           1);
        }
        if (iree_status_is_ok(status)) {
          loom_serve_text_grammar_elem_t aseq[] = {
              ws_e, loom_serve_text_grammar_elem_rule_ref(after_ws)};
          status = loom_serve_text_grammar_builder_add_alt(&c->builder,
                                                           cur_after, aseq, 2);
        }
      }
    }
    pick_next = cur_pick;
    after_next = cur_after;
  }

  iree_allocator_free(c->allocator, has_req_from);
  loom_props_list_deinit(&props);

  if (iree_status_is_ok(status)) {
    loom_serve_text_grammar_elem_t fn_seq[] = {
        fn_name_gt, loom_serve_text_grammar_elem_rule_ref(after_next)};
    status = loom_serve_text_grammar_builder_add_alt(&c->builder, r, fn_seq, 2);
  }
  if (iree_status_is_ok(status)) *out_rule = r;
  return status;
}

iree_status_t loom_serve_text_grammar_compile_qwen_tools(
    const loom_serve_text_tool_spec_t* tools, iree_host_size_t tool_count,
    loom_serve_text_tool_choice_mode_t choice_mode,
    iree_string_view_t named_function, bool parallel_tool_calls,
    bool allow_thinking, bool strict_all_tools, iree_allocator_t host_allocator,
    loom_serve_text_grammar_program_t** out_program) {
  if (out_program) *out_program = NULL;
  if (!out_program) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "out_program must not be null");
  }
  if (choice_mode != LOOM_SERVE_TEXT_TOOL_CHOICE_AUTO &&
      choice_mode != LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED &&
      choice_mode != LOOM_SERVE_TEXT_TOOL_CHOICE_NAMED) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid tool_choice mode %d", (int)choice_mode);
  }
  if (tool_count == 0 || !tools) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tool_choice requires at least one declared tool");
  }
  if (tool_count > LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tool count %" PRIhsz " exceeds maximum (%u)",
                            tool_count,
                            LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES);
  }

  // Validate tool names and reject duplicates (matching tool_schemas.c).
  for (iree_host_size_t i = 0; i < tool_count; ++i) {
    if (!loom_xml_name_is_valid(tools[i].name)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid tool function name '%.*s'",
                              (int)tools[i].name.size,
                              tools[i].name.data ? tools[i].name.data : "");
    }
    for (iree_host_size_t j = 0; j < i; ++j) {
      if (iree_string_view_equal(tools[i].name, tools[j].name)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "duplicate tool function name '%.*s'",
                                (int)tools[i].name.size, tools[i].name.data);
      }
    }
  }

  // Locate target tool for NAMED mode.
  iree_host_size_t named_index = tool_count;
  if (choice_mode == LOOM_SERVE_TEXT_TOOL_CHOICE_NAMED) {
    if (named_function.size == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "named tool_choice requires a function name");
    }
    for (iree_host_size_t i = 0; i < tool_count; ++i) {
      if (iree_string_view_equal(tools[i].name, named_function)) {
        named_index = i;
        break;
      }
    }
    if (named_index >= tool_count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "tool_choice function '%.*s' not declared in tools",
                              (int)named_function.size, named_function.data);
    }
  }

  loom_schema_compiler_t c;
  loom_compiler_initialize(host_allocator, &c);
  // Every JSON parameter value inside Qwen XML <parameter=...> MUST forbid
  // literal "</parameter>" so tool_xml.c never terminates the parameter early.
  c.forbid_xml_param_close = true;

  uint32_t ws = 0, opt_nl = 0;
  iree_status_t status = loom_get_rule_ws(&c, &ws);
  if (iree_status_is_ok(status)) status = loom_get_rule_opt_nl(&c, &opt_nl);

  // Compile allowed function alternatives into `fn_choice` (after "<function=").
  uint32_t fn_choice = 0;
  if (iree_status_is_ok(status)) {
    status =
        loom_serve_text_grammar_builder_alloc_rule(&c.builder, &fn_choice);
  }
  for (iree_host_size_t i = 0; i < tool_count && iree_status_is_ok(status);
       ++i) {
    if (choice_mode == LOOM_SERVE_TEXT_TOOL_CHOICE_NAMED && i != named_index) {
      continue;
    }
    const bool enforce = strict_all_tools || tools[i].strict ||
                         (choice_mode == LOOM_SERVE_TEXT_TOOL_CHOICE_NAMED &&
                          tools[i].parameters_schema_json.size > 0);
    uint32_t fn_rule = 0;
    status = loom_compile_xml_function(&c, &tools[i], enforce, &fn_rule);
    if (iree_status_is_ok(status)) {
      loom_serve_text_grammar_elem_t e =
          loom_serve_text_grammar_elem_rule_ref(fn_rule);
      status = loom_serve_text_grammar_builder_add_alt(&c.builder, fn_choice,
                                                       &e, 1);
    }
  }

  // Build:
  //   one_tool_body ::= ws "<function=" fn_choice ws SPECIAL(TOOL_CLOSE)
  //   one_tool_call ::= SPECIAL(TOOL_OPEN) one_tool_body
  //   more_calls    ::= ws one_tool_call more_calls | opt_nl   (if parallel)
  //                  or opt_nl                                 (if !parallel)
  uint32_t one_tool_body = 0, one_tool_call = 0, more_calls = 0, root = 0;
  loom_serve_text_grammar_elem_t fn_open_prefix;
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_make_literal(
        &c.builder, IREE_SV("<function="), &fn_open_prefix);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_alloc_rule(&c.builder,
                                                        &one_tool_body);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_alloc_rule(&c.builder,
                                                        &one_tool_call);
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_serve_text_grammar_builder_alloc_rule(&c.builder, &more_calls);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_grammar_builder_alloc_rule(&c.builder, &root);
  }

  if (iree_status_is_ok(status)) {
    const loom_serve_text_grammar_elem_t ws_e =
        loom_serve_text_grammar_elem_rule_ref(ws);
    const loom_serve_text_grammar_elem_t opt_nl_e =
        loom_serve_text_grammar_elem_rule_ref(opt_nl);

    loom_serve_text_grammar_elem_t body_seq[] = {
        ws_e, fn_open_prefix, loom_serve_text_grammar_elem_rule_ref(fn_choice),
        ws_e, loom_serve_text_grammar_elem_special(
                  LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_TOOL_CLOSE)};
    status = loom_serve_text_grammar_builder_add_alt(&c.builder, one_tool_body,
                                                     body_seq, 5);

    if (iree_status_is_ok(status)) {
      loom_serve_text_grammar_elem_t call_seq[] = {
          loom_serve_text_grammar_elem_special(
              LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_TOOL_OPEN),
          loom_serve_text_grammar_elem_rule_ref(one_tool_body)};
      status = loom_serve_text_grammar_builder_add_alt(
          &c.builder, one_tool_call, call_seq, 2);
    }

    if (iree_status_is_ok(status) && parallel_tool_calls) {
      loom_serve_text_grammar_elem_t more_seq[] = {
          ws_e, loom_serve_text_grammar_elem_rule_ref(one_tool_call),
          loom_serve_text_grammar_elem_rule_ref(more_calls)};
      status = loom_serve_text_grammar_builder_add_alt(&c.builder, more_calls,
                                                       more_seq, 3);
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_text_grammar_builder_add_alt(&c.builder, more_calls,
                                                       &opt_nl_e, 1);
    }

    if (iree_status_is_ok(status)) {
      loom_serve_text_grammar_elem_t root_seq[5];
      iree_host_size_t n = 0;
      if (allow_thinking) {
        root_seq[n++] = loom_serve_text_grammar_elem_opaque(
            LOOM_SERVE_TEXT_GRAMMAR_ELEM_THINK_BODY);
      }
      if (choice_mode == LOOM_SERVE_TEXT_TOOL_CHOICE_AUTO) {
        root_seq[n++] = loom_serve_text_grammar_elem_opaque(
            LOOM_SERVE_TEXT_GRAMMAR_ELEM_AUTO_TEXT_BEFORE_TOOL);
        root_seq[n++] = loom_serve_text_grammar_elem_rule_ref(one_tool_body);
        root_seq[n++] = loom_serve_text_grammar_elem_rule_ref(more_calls);
      } else {
        root_seq[n++] = ws_e;
        root_seq[n++] = loom_serve_text_grammar_elem_rule_ref(one_tool_call);
        root_seq[n++] = loom_serve_text_grammar_elem_rule_ref(more_calls);
      }
      status = loom_serve_text_grammar_builder_add_alt(&c.builder, root,
                                                       root_seq, n);
    }
  }

  if (iree_status_is_ok(status)) {
    loom_serve_text_grammar_builder_set_root(&c.builder, root);
    status = loom_serve_text_grammar_builder_build(&c.builder, out_program);
  }
  loom_compiler_deinitialize(&c);
  return status;
}
