// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_GRAMMAR_H_
#define LOOM_SERVE_SERVICE_TEXT_GRAMMAR_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "loom/serve/service/text/vocab_mask.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Resource Bounds
//===----------------------------------------------------------------------===//

#define LOOM_SERVE_TEXT_GRAMMAR_MAX_RULES 4096u
#define LOOM_SERVE_TEXT_GRAMMAR_MAX_ALTS 32768u
#define LOOM_SERVE_TEXT_GRAMMAR_MAX_ELEMS 65536u
#define LOOM_SERVE_TEXT_GRAMMAR_MAX_CHAR_CLASSES 2048u
#define LOOM_SERVE_TEXT_GRAMMAR_MAX_LITERAL_BYTES 262144u
#define LOOM_SERVE_TEXT_GRAMMAR_MAX_STACK_DEPTH 64u
#define LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES 256u

//===----------------------------------------------------------------------===//
// Immutable Grammar Program IR
//===----------------------------------------------------------------------===//

typedef enum loom_serve_text_grammar_elem_kind_e {
  // Exact byte sequence program->literals[value .. value + length).
  LOOM_SERVE_TEXT_GRAMMAR_ELEM_LITERAL = 0,
  // Single byte matching program->char_classes[value].
  LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS = 1,
  // Non-terminal call to rule |value|.
  LOOM_SERVE_TEXT_GRAMMAR_ELEM_RULE_REF = 2,
  // Control/special token (loom_serve_text_grammar_special_token_t in |value|).
  // Matches the token ID in vocab_index if present, else its literal bytes.
  LOOM_SERVE_TEXT_GRAMMAR_ELEM_SPECIAL_TOKEN = 3,
  // Arbitrary thinking tokens until </think> (consumes </think>).
  LOOM_SERVE_TEXT_GRAMMAR_ELEM_THINK_BODY = 4,
  // Arbitrary auto-mode content text until EOS (accepting) or <tool_call>
  // (consumes <tool_call> and continues with the remainder of the rule).
  LOOM_SERVE_TEXT_GRAMMAR_ELEM_AUTO_TEXT_BEFORE_TOOL = 5,
  // RFC 8259 JSON string body (after opening '"') including closing '"'.
  // When |value| has LOOM_SERVE_TEXT_GRAMMAR_JSON_STRING_FORBID_XML_CLOSE set,
  // also forbids literal "</parameter>" (for JSON embedded in Qwen XML).
  LOOM_SERVE_TEXT_GRAMMAR_ELEM_JSON_STRING_BODY = 6,
  // Qwen XML string parameter body (valid UTF-8 without NUL or early
  // "</parameter>", allowing '<') including closing "</parameter>".
  LOOM_SERVE_TEXT_GRAMMAR_ELEM_XML_STRING_BODY = 7,
  // Zero or more bytes matching program->char_classes[value] (Kleene star).
  LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS_STAR = 8,
} loom_serve_text_grammar_elem_kind_t;

typedef enum loom_serve_text_grammar_special_token_e {
  LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_THINK_CLOSE = 0,
  LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_TOOL_OPEN = 1,
  LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_TOOL_CLOSE = 2,
  LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_EOS = 3,
} loom_serve_text_grammar_special_token_t;

typedef struct loom_serve_text_grammar_char_class_t {
  uint32_t words[8];  // 256-bit byte membership bitmap.
} loom_serve_text_grammar_char_class_t;

static inline void loom_serve_text_grammar_char_class_clear(
    loom_serve_text_grammar_char_class_t* cc) {
  for (int i = 0; i < 8; ++i) cc->words[i] = 0u;
}

static inline void loom_serve_text_grammar_char_class_set(
    loom_serve_text_grammar_char_class_t* cc, uint8_t byte) {
  cc->words[byte >> 5] |= (1u << (byte & 31u));
}

static inline void loom_serve_text_grammar_char_class_set_range(
    loom_serve_text_grammar_char_class_t* cc, uint8_t lo, uint8_t hi) {
  for (uint32_t b = lo; b <= hi; ++b) {
    cc->words[b >> 5] |= (1u << (b & 31u));
  }
}

static inline bool loom_serve_text_grammar_char_class_test(
    const loom_serve_text_grammar_char_class_t* cc, uint8_t byte) {
  return (cc->words[byte >> 5] & (1u << (byte & 31u))) != 0u;
}

typedef struct loom_serve_text_grammar_elem_t {
  uint8_t kind;
  uint8_t reserved;
  uint16_t length;
  uint32_t value;
} loom_serve_text_grammar_elem_t;

typedef struct loom_serve_text_grammar_alt_t {
  uint32_t elem_begin;
  uint32_t elem_count;
} loom_serve_text_grammar_alt_t;

typedef struct loom_serve_text_grammar_rule_t {
  uint32_t alt_begin;
  uint32_t alt_count;
} loom_serve_text_grammar_rule_t;

// Immutable compiled grammar program, thread-safe for concurrent reads.
typedef struct loom_serve_text_grammar_program_t {
  iree_allocator_t host_allocator;
  uint32_t root_rule;
  uint32_t rule_count;
  uint32_t alt_count;
  uint32_t elem_count;
  uint32_t char_class_count;
  uint32_t literal_size;
  loom_serve_text_grammar_rule_t* rules;
  loom_serve_text_grammar_alt_t* alts;
  loom_serve_text_grammar_elem_t* elems;
  loom_serve_text_grammar_char_class_t* char_classes;
  uint8_t* literals;
} loom_serve_text_grammar_program_t;

void loom_serve_text_grammar_program_destroy(
    loom_serve_text_grammar_program_t* program);

//===----------------------------------------------------------------------===//
// Grammar Program Builder
//===----------------------------------------------------------------------===//

typedef struct loom_serve_text_grammar_builder_alt_t {
  uint32_t rule_id;
  uint32_t elem_begin;
  uint32_t elem_count;
} loom_serve_text_grammar_builder_alt_t;

typedef struct loom_serve_text_grammar_builder_t {
  iree_allocator_t host_allocator;
  uint32_t root_rule;
  uint32_t rule_count;

  loom_serve_text_grammar_builder_alt_t* alts;
  iree_host_size_t alt_count;
  iree_host_size_t alt_capacity;

  loom_serve_text_grammar_elem_t* elems;
  iree_host_size_t elem_count;
  iree_host_size_t elem_capacity;

  loom_serve_text_grammar_char_class_t* char_classes;
  iree_host_size_t char_class_count;
  iree_host_size_t char_class_capacity;

  uint8_t* literals;
  iree_host_size_t literal_size;
  iree_host_size_t literal_capacity;
} loom_serve_text_grammar_builder_t;

void loom_serve_text_grammar_builder_initialize(
    iree_allocator_t host_allocator,
    loom_serve_text_grammar_builder_t* out_builder);

void loom_serve_text_grammar_builder_deinitialize(
    loom_serve_text_grammar_builder_t* builder);

iree_status_t loom_serve_text_grammar_builder_alloc_rule(
    loom_serve_text_grammar_builder_t* builder, uint32_t* out_rule_id);

void loom_serve_text_grammar_builder_set_root(
    loom_serve_text_grammar_builder_t* builder, uint32_t root_rule);

iree_status_t loom_serve_text_grammar_builder_add_alt(
    loom_serve_text_grammar_builder_t* builder, uint32_t rule_id,
    const loom_serve_text_grammar_elem_t* elems, iree_host_size_t elem_count);

iree_status_t loom_serve_text_grammar_builder_make_literal(
    loom_serve_text_grammar_builder_t* builder, iree_string_view_t bytes,
    loom_serve_text_grammar_elem_t* out_elem);

iree_status_t loom_serve_text_grammar_builder_make_char_class(
    loom_serve_text_grammar_builder_t* builder,
    const loom_serve_text_grammar_char_class_t* cc,
    loom_serve_text_grammar_elem_t* out_elem);

iree_status_t loom_serve_text_grammar_builder_make_char_class_star(
    loom_serve_text_grammar_builder_t* builder,
    const loom_serve_text_grammar_char_class_t* cc,
    loom_serve_text_grammar_elem_t* out_elem);

static inline loom_serve_text_grammar_elem_t
loom_serve_text_grammar_elem_rule_ref(uint32_t rule_id) {
  return (loom_serve_text_grammar_elem_t){
      .kind = LOOM_SERVE_TEXT_GRAMMAR_ELEM_RULE_REF,
      .reserved = 0,
      .length = 0,
      .value = rule_id,
  };
}

static inline loom_serve_text_grammar_elem_t
loom_serve_text_grammar_elem_special(
    loom_serve_text_grammar_special_token_t special) {
  return (loom_serve_text_grammar_elem_t){
      .kind = LOOM_SERVE_TEXT_GRAMMAR_ELEM_SPECIAL_TOKEN,
      .reserved = 0,
      .length = 0,
      .value = (uint32_t)special,
  };
}

// Flag on LOOM_SERVE_TEXT_GRAMMAR_ELEM_JSON_STRING_BODY |value| forbidding
// literal "</parameter>" inside XML-embedded JSON strings.
#define LOOM_SERVE_TEXT_GRAMMAR_JSON_STRING_FORBID_XML_CLOSE 1u

static inline loom_serve_text_grammar_elem_t
loom_serve_text_grammar_elem_opaque(loom_serve_text_grammar_elem_kind_t kind) {
  return (loom_serve_text_grammar_elem_t){
      .kind = (uint8_t)kind,
      .reserved = 0,
      .length = 0,
      .value = 0,
  };
}

static inline loom_serve_text_grammar_elem_t
loom_serve_text_grammar_elem_json_string_body(bool forbid_xml_close) {
  return (loom_serve_text_grammar_elem_t){
      .kind = LOOM_SERVE_TEXT_GRAMMAR_ELEM_JSON_STRING_BODY,
      .reserved = 0,
      .length = 0,
      .value = forbid_xml_close
                   ? LOOM_SERVE_TEXT_GRAMMAR_JSON_STRING_FORBID_XML_CLOSE
                   : 0u,
  };
}

// Validates and compacts the builder into an immutable program.
// The builder remains valid and must still be deinitialized by caller.
iree_status_t loom_serve_text_grammar_builder_build(
    const loom_serve_text_grammar_builder_t* builder,
    loom_serve_text_grammar_program_t** out_program);

//===----------------------------------------------------------------------===//
// Per-Request Mutable Grammar Matcher State
//===----------------------------------------------------------------------===//

typedef struct loom_serve_text_grammar_state_t loom_serve_text_grammar_state_t;

// Creates a matcher state borrowing |program| (which must outlive the state).
iree_status_t loom_serve_text_grammar_state_create(
    const loom_serve_text_grammar_program_t* program,
    iree_allocator_t host_allocator,
    loom_serve_text_grammar_state_t** out_state);

void loom_serve_text_grammar_state_destroy(
    loom_serve_text_grammar_state_t* state);

iree_status_t loom_serve_text_grammar_state_reset(
    loom_serve_text_grammar_state_t* state);

// Returns true if EOS is currently permitted.
bool loom_serve_text_grammar_state_is_accepting(
    const loom_serve_text_grammar_state_t* state);

// Returns true if compute_mask ever had to invoke the zero-deadlock fallback.
bool loom_serve_text_grammar_state_had_deadlock_fallback(
    const loom_serve_text_grammar_state_t* state);

// Computes the allowed-token bitmask for |vocab_index| into |out_mask_u32|
// (must hold at least vocab_index->mask_words uint32_t elements).
// Guarantees |*out_allowed_count| >= 1.
iree_status_t loom_serve_text_grammar_compute_mask(
    loom_serve_text_grammar_state_t* state,
    const loom_serve_text_vocab_index_t* vocab_index, uint32_t* out_mask_u32,
    uint32_t* out_allowed_count);

// Advances |state| by one sampled |token_id|.
iree_status_t loom_serve_text_grammar_advance(
    loom_serve_text_grammar_state_t* state,
    const loom_serve_text_vocab_index_t* vocab_index, int32_t token_id);

// Advances |state| by a single raw byte (byte-only mode, fallback literals for
// special tokens). Returns true if at least one configuration survived.
bool loom_serve_text_grammar_advance_byte(
    loom_serve_text_grammar_state_t* state, uint8_t byte);

// Checks whether the complete raw byte string |text| is accepted by |program|.
iree_status_t loom_serve_text_grammar_matches_bytes(
    const loom_serve_text_grammar_program_t* program, iree_string_view_t text,
    iree_allocator_t host_allocator, bool* out_matches);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_GRAMMAR_H_
