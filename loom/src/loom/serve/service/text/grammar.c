// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/grammar.h"

#include <string.h>

//===----------------------------------------------------------------------===//
// Grammar Program Lifecycle & Builder
//===----------------------------------------------------------------------===//

void loom_serve_text_grammar_program_destroy(
    loom_serve_text_grammar_program_t* program) {
  if (!program) return;
  const iree_allocator_t allocator = program->host_allocator;
  iree_allocator_free(allocator, program->rules);
  iree_allocator_free(allocator, program->alts);
  iree_allocator_free(allocator, program->elems);
  iree_allocator_free(allocator, program->char_classes);
  iree_allocator_free(allocator, program->literals);
  iree_allocator_free(allocator, program);
}

void loom_serve_text_grammar_builder_initialize(
    iree_allocator_t host_allocator,
    loom_serve_text_grammar_builder_t* out_builder) {
  memset(out_builder, 0, sizeof(*out_builder));
  out_builder->host_allocator = host_allocator;
}

void loom_serve_text_grammar_builder_deinitialize(
    loom_serve_text_grammar_builder_t* builder) {
  if (!builder) return;
  const iree_allocator_t allocator = builder->host_allocator;
  iree_allocator_free(allocator, builder->alts);
  iree_allocator_free(allocator, builder->elems);
  iree_allocator_free(allocator, builder->char_classes);
  iree_allocator_free(allocator, builder->literals);
  memset(builder, 0, sizeof(*builder));
}

iree_status_t loom_serve_text_grammar_builder_alloc_rule(
    loom_serve_text_grammar_builder_t* builder, uint32_t* out_rule_id) {
  if (!builder || !out_rule_id) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "null grammar builder argument");
  }
  if (builder->rule_count >= LOOM_SERVE_TEXT_GRAMMAR_MAX_RULES) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "grammar rule count exceeds limit (%u)",
                            LOOM_SERVE_TEXT_GRAMMAR_MAX_RULES);
  }
  *out_rule_id = builder->rule_count++;
  return iree_ok_status();
}

void loom_serve_text_grammar_builder_set_root(
    loom_serve_text_grammar_builder_t* builder, uint32_t root_rule) {
  if (builder) builder->root_rule = root_rule;
}

iree_status_t loom_serve_text_grammar_builder_add_alt(
    loom_serve_text_grammar_builder_t* builder, uint32_t rule_id,
    const loom_serve_text_grammar_elem_t* elems, iree_host_size_t elem_count) {
  if (!builder || rule_id >= builder->rule_count || (elem_count > 0 && !elems)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid grammar alternative argument");
  }
  if (builder->alt_count >= LOOM_SERVE_TEXT_GRAMMAR_MAX_ALTS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "grammar alternative count exceeds limit (%u)",
                            LOOM_SERVE_TEXT_GRAMMAR_MAX_ALTS);
  }
  if (elem_count > UINT16_MAX ||
      builder->elem_count + elem_count > LOOM_SERVE_TEXT_GRAMMAR_MAX_ELEMS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "grammar element count exceeds limit (%u)",
                            LOOM_SERVE_TEXT_GRAMMAR_MAX_ELEMS);
  }
  if (builder->alt_count + 1 > builder->alt_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        builder->host_allocator, builder->alt_count + 1, sizeof(*builder->alts),
        &builder->alt_capacity, (void**)&builder->alts));
  }
  if (elem_count > 0 && builder->elem_count + elem_count > builder->elem_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        builder->host_allocator, builder->elem_count + elem_count,
        sizeof(*builder->elems), &builder->elem_capacity,
        (void**)&builder->elems));
  }
  const uint32_t elem_begin = (uint32_t)builder->elem_count;
  if (elem_count > 0) {
    memcpy(builder->elems + elem_begin, elems, elem_count * sizeof(*elems));
    builder->elem_count += elem_count;
  }
  builder->alts[builder->alt_count++] = (loom_serve_text_grammar_builder_alt_t){
      .rule_id = rule_id,
      .elem_begin = elem_begin,
      .elem_count = (uint32_t)elem_count,
  };
  return iree_ok_status();
}

iree_status_t loom_serve_text_grammar_builder_make_literal(
    loom_serve_text_grammar_builder_t* builder, iree_string_view_t bytes,
    loom_serve_text_grammar_elem_t* out_elem) {
  if (!builder || !out_elem) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "null grammar literal argument");
  }
  if (bytes.size > UINT16_MAX ||
      builder->literal_size + bytes.size >
          LOOM_SERVE_TEXT_GRAMMAR_MAX_LITERAL_BYTES) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "grammar literal storage exceeds limit (%u)",
                            LOOM_SERVE_TEXT_GRAMMAR_MAX_LITERAL_BYTES);
  }
  if (bytes.size == 0) {
    *out_elem = (loom_serve_text_grammar_elem_t){
        .kind = LOOM_SERVE_TEXT_GRAMMAR_ELEM_LITERAL,
        .reserved = 0,
        .length = 0,
        .value = 0,
    };
    return iree_ok_status();
  }
  if (builder->literal_size + bytes.size > builder->literal_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        builder->host_allocator, builder->literal_size + bytes.size, 1,
        &builder->literal_capacity, (void**)&builder->literals));
  }
  const uint32_t offset = (uint32_t)builder->literal_size;
  memcpy(builder->literals + offset, bytes.data, bytes.size);
  builder->literal_size += bytes.size;
  *out_elem = (loom_serve_text_grammar_elem_t){
      .kind = LOOM_SERVE_TEXT_GRAMMAR_ELEM_LITERAL,
      .reserved = 0,
      .length = (uint16_t)bytes.size,
      .value = offset,
  };
  return iree_ok_status();
}

iree_status_t loom_serve_text_grammar_builder_make_char_class(
    loom_serve_text_grammar_builder_t* builder,
    const loom_serve_text_grammar_char_class_t* cc,
    loom_serve_text_grammar_elem_t* out_elem) {
  if (!builder || !cc || !out_elem) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "null grammar char class argument");
  }
  for (iree_host_size_t i = 0; i < builder->char_class_count; ++i) {
    if (memcmp(&builder->char_classes[i], cc, sizeof(*cc)) == 0) {
      *out_elem = (loom_serve_text_grammar_elem_t){
          .kind = LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS,
          .reserved = 0,
          .length = 0,
          .value = (uint32_t)i,
      };
      return iree_ok_status();
    }
  }
  if (builder->char_class_count >= LOOM_SERVE_TEXT_GRAMMAR_MAX_CHAR_CLASSES) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "grammar char class count exceeds limit (%u)",
                            LOOM_SERVE_TEXT_GRAMMAR_MAX_CHAR_CLASSES);
  }
  if (builder->char_class_count + 1 > builder->char_class_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        builder->host_allocator, builder->char_class_count + 1,
        sizeof(*builder->char_classes), &builder->char_class_capacity,
        (void**)&builder->char_classes));
  }
  const uint32_t idx = (uint32_t)builder->char_class_count++;
  builder->char_classes[idx] = *cc;
  *out_elem = (loom_serve_text_grammar_elem_t){
      .kind = LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS,
      .reserved = 0,
      .length = 0,
      .value = idx,
  };
  return iree_ok_status();
}

iree_status_t loom_serve_text_grammar_builder_make_char_class_star(
    loom_serve_text_grammar_builder_t* builder,
    const loom_serve_text_grammar_char_class_t* cc,
    loom_serve_text_grammar_elem_t* out_elem) {
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_builder_make_char_class(builder, cc, out_elem));
  out_elem->kind = LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS_STAR;
  return iree_ok_status();
}

iree_status_t loom_serve_text_grammar_builder_build(
    const loom_serve_text_grammar_builder_t* builder,
    loom_serve_text_grammar_program_t** out_program) {
  if (out_program) *out_program = NULL;
  if (!builder || !out_program) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "null grammar builder/output");
  }
  if (builder->rule_count == 0 || builder->root_rule >= builder->rule_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "grammar has no rules or invalid root rule");
  }

  // Validate all element references.
  for (iree_host_size_t i = 0; i < builder->elem_count; ++i) {
    const loom_serve_text_grammar_elem_t e = builder->elems[i];
    switch (e.kind) {
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_LITERAL:
        if ((iree_host_size_t)e.value + e.length > builder->literal_size) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "grammar literal out of bounds");
        }
        break;
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS:
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS_STAR:
        if (e.value >= builder->char_class_count) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "grammar char class out of bounds");
        }
        break;
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_RULE_REF:
        if (e.value >= builder->rule_count) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "grammar rule reference out of bounds");
        }
        break;
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_SPECIAL_TOKEN:
        if (e.value > LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_EOS) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "invalid grammar special token kind");
        }
        break;
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_JSON_STRING_BODY:
        if (e.value > LOOM_SERVE_TEXT_GRAMMAR_JSON_STRING_FORBID_XML_CLOSE) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "invalid JSON_STRING_BODY flags");
        }
        break;
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_THINK_BODY:
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_AUTO_TEXT_BEFORE_TOOL:
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_XML_STRING_BODY:
        break;
      default:
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "unknown grammar element kind");
    }
  }

  const iree_allocator_t allocator = builder->host_allocator;
  loom_serve_text_grammar_program_t* prog = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, sizeof(*prog), (void**)&prog));
  memset(prog, 0, sizeof(*prog));
  prog->host_allocator = allocator;
  prog->root_rule = builder->root_rule;
  prog->rule_count = builder->rule_count;
  prog->alt_count = (uint32_t)builder->alt_count;
  prog->elem_count = (uint32_t)builder->elem_count;
  prog->char_class_count = (uint32_t)builder->char_class_count;
  prog->literal_size = (uint32_t)builder->literal_size;

  iree_status_t status = iree_allocator_malloc(
      allocator, (iree_host_size_t)prog->rule_count * sizeof(*prog->rules),
      (void**)&prog->rules);
  if (iree_status_is_ok(status) && prog->alt_count > 0) {
    status = iree_allocator_malloc(
        allocator, (iree_host_size_t)prog->alt_count * sizeof(*prog->alts),
        (void**)&prog->alts);
  }
  if (iree_status_is_ok(status) && prog->elem_count > 0) {
    status = iree_allocator_malloc(
        allocator, (iree_host_size_t)prog->elem_count * sizeof(*prog->elems),
        (void**)&prog->elems);
  }
  if (iree_status_is_ok(status) && prog->char_class_count > 0) {
    status = iree_allocator_malloc(
        allocator,
        (iree_host_size_t)prog->char_class_count * sizeof(*prog->char_classes),
        (void**)&prog->char_classes);
  }
  if (iree_status_is_ok(status) && prog->literal_size > 0) {
    status = iree_allocator_malloc(allocator, prog->literal_size,
                                   (void**)&prog->literals);
  }

  uint32_t* write_offsets = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(
        allocator, (iree_host_size_t)prog->rule_count * sizeof(uint32_t),
        (void**)&write_offsets);
  }
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(allocator, write_offsets);
    loom_serve_text_grammar_program_destroy(prog);
    return status;
  }

  // Group alternatives by rule_id preserving declaration order.
  memset(prog->rules, 0,
         (iree_host_size_t)prog->rule_count * sizeof(*prog->rules));
  for (uint32_t i = 0; i < prog->alt_count; ++i) {
    prog->rules[builder->alts[i].rule_id].alt_count++;
  }
  uint32_t cursor = 0;
  for (uint32_t r = 0; r < prog->rule_count; ++r) {
    prog->rules[r].alt_begin = cursor;
    write_offsets[r] = cursor;
    cursor += prog->rules[r].alt_count;
  }
  for (uint32_t i = 0; i < prog->alt_count; ++i) {
    const loom_serve_text_grammar_builder_alt_t a = builder->alts[i];
    const uint32_t dst = write_offsets[a.rule_id]++;
    prog->alts[dst] = (loom_serve_text_grammar_alt_t){
        .elem_begin = a.elem_begin,
        .elem_count = a.elem_count,
    };
  }
  iree_allocator_free(allocator, write_offsets);

  if (prog->elem_count > 0) {
    memcpy(prog->elems, builder->elems,
           (iree_host_size_t)prog->elem_count * sizeof(*prog->elems));
  }
  if (prog->char_class_count > 0) {
    memcpy(prog->char_classes, builder->char_classes,
           (iree_host_size_t)prog->char_class_count *
               sizeof(*prog->char_classes));
  }
  if (prog->literal_size > 0) {
    memcpy(prog->literals, builder->literals, prog->literal_size);
  }

  // Validate compile-time active-state fanout so runtime epsilon closure never
  // silently truncates alternatives or closing delimiters.
  {
    const uint32_t kCap = LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES + 1u;
    uint8_t* nullable = NULL;
    uint32_t* term_fanout = NULL;
    iree_status_t vstatus =
        iree_allocator_malloc(allocator, prog->rule_count, (void**)&nullable);
    if (iree_status_is_ok(vstatus)) {
      vstatus = iree_allocator_malloc(
          allocator, (iree_host_size_t)prog->rule_count * sizeof(uint32_t),
          (void**)&term_fanout);
    }
    if (iree_status_is_ok(vstatus)) {
      memset(nullable, 0, prog->rule_count);
      memset(term_fanout, 0,
             (iree_host_size_t)prog->rule_count * sizeof(uint32_t));
      bool changed = true;
      for (uint32_t iter = 0; iter <= prog->rule_count + 1u && changed; ++iter) {
        changed = false;
        for (uint32_t r = 0; r < prog->rule_count; ++r) {
          const loom_serve_text_grammar_rule_t rule = prog->rules[r];
          uint8_t r_null = 0;
          uint32_t r_terms = 0;
          for (uint32_t a = 0; a < rule.alt_count; ++a) {
            const loom_serve_text_grammar_alt_t alt =
                prog->alts[rule.alt_begin + a];
            uint8_t a_null = 1;
            uint32_t a_terms = 0;
            for (uint32_t k = 0; k < alt.elem_count; ++k) {
              const loom_serve_text_grammar_elem_t e =
                  prog->elems[alt.elem_begin + k];
              if (e.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_LITERAL &&
                  e.length == 0) {
                continue;
              }
              if (e.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS_STAR) {
                if (a_terms < kCap) ++a_terms;
                continue;
              }
              if (e.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_RULE_REF) {
                const uint32_t callee = e.value;
                const uint32_t add = term_fanout[callee];
                a_terms = (a_terms + add >= kCap) ? kCap : (a_terms + add);
                if (!nullable[callee]) {
                  a_null = 0;
                  break;
                }
                continue;
              }
              if (a_terms < kCap) ++a_terms;
              a_null = 0;
              break;
            }
            r_null |= a_null;
            r_terms = (r_terms + a_terms >= kCap) ? kCap : (r_terms + a_terms);
          }
          if (r_null != nullable[r] || r_terms != term_fanout[r]) {
            nullable[r] = r_null;
            term_fanout[r] = r_terms;
            changed = true;
          }
        }
      }
      if (prog->rules[prog->root_rule].alt_count >
              LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES ||
          term_fanout[prog->root_rule] >
              LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES) {
        vstatus = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "grammar active-state fanout exceeds maximum (%u)",
            LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES);
      }
      for (uint32_t r = 0; r < prog->rule_count && iree_status_is_ok(vstatus);
           ++r) {
        if (term_fanout[r] > LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES) {
          vstatus = iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "grammar rule active-state fanout exceeds maximum (%u)",
              LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES);
          break;
        }
        const loom_serve_text_grammar_rule_t rule = prog->rules[r];
        for (uint32_t a = 0; a < rule.alt_count && iree_status_is_ok(vstatus);
             ++a) {
          const loom_serve_text_grammar_alt_t alt =
              prog->alts[rule.alt_begin + a];
          for (uint32_t k = 0; k < alt.elem_count; ++k) {
            uint8_t s_null = 1;
            uint32_t s_terms = 0;
            for (uint32_t j = k; j < alt.elem_count; ++j) {
              const loom_serve_text_grammar_elem_t e =
                  prog->elems[alt.elem_begin + j];
              if (e.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_LITERAL &&
                  e.length == 0) {
                continue;
              }
              if (e.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS_STAR) {
                if (s_terms < kCap) ++s_terms;
                continue;
              }
              if (e.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_RULE_REF) {
                const uint32_t add = term_fanout[e.value];
                s_terms = (s_terms + add >= kCap) ? kCap : (s_terms + add);
                if (!nullable[e.value]) {
                  s_null = 0;
                  break;
                }
                continue;
              }
              if (s_terms < kCap) ++s_terms;
              s_null = 0;
              break;
            }
            if (s_terms + (uint32_t)s_null >
                LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES) {
              vstatus = iree_make_status(
                  IREE_STATUS_INVALID_ARGUMENT,
                  "grammar branch active-state fanout exceeds maximum (%u)",
                  LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES);
              break;
            }
          }
        }
      }
    }
    iree_allocator_free(allocator, term_fanout);
    iree_allocator_free(allocator, nullable);
    if (!iree_status_is_ok(vstatus)) {
      loom_serve_text_grammar_program_destroy(prog);
      return vstatus;
    }
  }

  *out_program = prog;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// PDA Stack & State Representation
//===----------------------------------------------------------------------===//

static inline uint32_t loom_frame_pack(uint32_t alt_id, uint32_t elem_idx) {
  return (alt_id << 16) | (elem_idx & 0xFFFFu);
}

static inline uint32_t loom_frame_alt(uint32_t frame) { return frame >> 16; }
static inline uint32_t loom_frame_elem(uint32_t frame) {
  return frame & 0xFFFFu;
}

typedef struct loom_grammar_stack_t {
  uint32_t hash;
  uint16_t sub_pos;
  uint8_t depth;
  uint8_t reserved;
  uint32_t frames[LOOM_SERVE_TEXT_GRAMMAR_MAX_STACK_DEPTH];
} loom_grammar_stack_t;

static inline void loom_stack_copy(loom_grammar_stack_t* dst,
                                   const loom_grammar_stack_t* src) {
  dst->hash = src->hash;
  dst->sub_pos = src->sub_pos;
  dst->depth = src->depth;
  dst->reserved = 0;
  if (src->depth > 0) {
    memcpy(dst->frames, src->frames, (size_t)src->depth * sizeof(uint32_t));
  }
}

static inline uint32_t loom_stack_compute_hash(const loom_grammar_stack_t* st) {
  uint32_t h = 2166136261u;
  h = (h ^ st->depth) * 16777619u;
  h = (h ^ st->sub_pos) * 16777619u;
  for (uint8_t i = 0; i < st->depth; ++i) {
    const uint32_t f = st->frames[i];
    h = (h ^ (f & 0xFFFFu)) * 16777619u;
    h = (h ^ (f >> 16)) * 16777619u;
  }
  return h;
}

static inline bool loom_stack_equal(const loom_grammar_stack_t* a,
                                    const loom_grammar_stack_t* b) {
  if (a->hash != b->hash || a->depth != b->depth || a->sub_pos != b->sub_pos) {
    return false;
  }
  if (a->depth == 0) return true;
  return memcmp(a->frames, b->frames, (size_t)a->depth * sizeof(uint32_t)) == 0;
}

static inline bool loom_stack_set_insert(loom_grammar_stack_t* set,
                                         uint32_t* count, uint32_t capacity,
                                         const loom_grammar_stack_t* st) {
  const uint32_t n = *count;
  for (uint32_t i = 0; i < n; ++i) {
    if (loom_stack_equal(&set[i], st)) return false;
  }
  if (n >= capacity) return false;
  loom_stack_copy(&set[n], st);
  *count = n + 1;
  return true;
}

// Returns the top element of a non-empty stack (assumes expanded normal form).
static inline loom_serve_text_grammar_elem_t loom_stack_top_elem(
    const loom_serve_text_grammar_program_t* prog,
    const loom_grammar_stack_t* st) {
  const uint32_t f = st->frames[st->depth - 1];
  const loom_serve_text_grammar_alt_t alt = prog->alts[loom_frame_alt(f)];
  return prog->elems[alt.elem_begin + loom_frame_elem(f)];
}

static inline int32_t loom_special_token_id(
    const loom_serve_text_vocab_index_t* vocab, uint32_t special_kind) {
  if (!vocab) return -1;
  switch (special_kind) {
    case LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_THINK_CLOSE:
      return vocab->think_close_token;
    case LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_TOOL_OPEN:
      return vocab->tool_call_open_token;
    case LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_TOOL_CLOSE:
      return vocab->tool_call_close_token;
    case LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_EOS:
      return vocab->eos_token;
    default:
      return -1;
  }
}

static inline iree_string_view_t loom_special_fallback_literal(
    uint32_t special_kind) {
  switch (special_kind) {
    case LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_THINK_CLOSE:
      return IREE_SV("</think>");
    case LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_TOOL_OPEN:
      return IREE_SV("<tool_call>");
    case LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_TOOL_CLOSE:
      return IREE_SV("</tool_call>");
    default:
      return iree_string_view_empty();
  }
}

//===----------------------------------------------------------------------===//
// Mutable State Structure (Reusable Zero-Alloc Scratch Buffers)
//===----------------------------------------------------------------------===//

typedef struct loom_dfs_frame_t {
  uint32_t node_index;
  uint32_t slice_begin;
  uint32_t slice_count;
  int32_t pure_star_idx;  // >= 0 iff slice == expand({slice[pure_star_idx]})
} loom_dfs_frame_t;

struct loom_serve_text_grammar_state_t {
  iree_allocator_t host_allocator;
  const loom_serve_text_grammar_program_t* program;

  bool finished;
  bool had_deadlock_fallback;
  bool deadlock_fallback_pending;
  int32_t deadlock_fallback_token;

  uint32_t active_count;
  loom_grammar_stack_t active[LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES];

  // Reusable scratch buffers for epsilon-closure, byte advancement, and DFS.
  // Kept on the heap-allocated state to keep C stack usage tiny (< 1 KB) on
  // worker threads and under ASan.
  loom_grammar_stack_t work_a[LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES];
  loom_grammar_stack_t work_b[LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES];
  loom_grammar_stack_t to_expand[LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES];
  loom_grammar_stack_t parent_stacks[LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES];
  loom_grammar_stack_t regular_stacks[LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES];
  loom_grammar_stack_t post_stacks[LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES];
  loom_grammar_stack_t seed_stacks[LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES];
  loom_grammar_stack_t
      closure_queue[LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES * 4];
  loom_grammar_stack_t
      closure_visited[LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES * 4];

  // Reusable DFS pool for trie traversal (grows lazily, never shrunk until destroy).
  loom_grammar_stack_t* dfs_pool;
  iree_host_size_t dfs_pool_capacity;
  loom_dfs_frame_t* dfs_stack;
  iree_host_size_t dfs_stack_capacity;

  // Reusable temporary bitmask for kmp > 0 fast-path patching.
  uint32_t* scratch_mask;
  iree_host_size_t scratch_mask_words;
};

//===----------------------------------------------------------------------===//
// Epsilon Closure (Tail-Call Optimizing, Cycle-Safe)
//===----------------------------------------------------------------------===//

static void loom_expand_stacks(loom_serve_text_grammar_state_t* state,
                               const loom_grammar_stack_t* seeds,
                               uint32_t seed_count, loom_grammar_stack_t* out,
                               uint32_t* out_count) {
  const loom_serve_text_grammar_program_t* prog = state->program;
  const uint32_t kQueueCap = LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES * 4;
  uint32_t q_head = 0;
  uint32_t q_tail = 0;
  uint32_t vis_count = 0;

  for (uint32_t i = 0; i < seed_count; ++i) {
    loom_grammar_stack_t st;
    loom_stack_copy(&st, &seeds[i]);
    st.hash = loom_stack_compute_hash(&st);
    if (loom_stack_set_insert(state->closure_visited, &vis_count, kQueueCap,
                              &st)) {
      if (q_tail < kQueueCap) {
        loom_stack_copy(&state->closure_queue[q_tail++], &st);
      }
    }
  }

  while (q_head < q_tail) {
    loom_grammar_stack_t cur;
    loom_stack_copy(&cur, &state->closure_queue[q_head++]);

    if (cur.depth == 0) {
      loom_stack_set_insert(out, out_count,
                            LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES, &cur);
      continue;
    }

    const uint32_t top = cur.frames[cur.depth - 1];
    const uint32_t alt_id = loom_frame_alt(top);
    const uint32_t elem_idx = loom_frame_elem(top);
    const loom_serve_text_grammar_alt_t alt = prog->alts[alt_id];

    // Reached end of current alternative -> pop frame and continue in caller.
    if (elem_idx >= alt.elem_count) {
      cur.depth--;
      cur.sub_pos = 0;
      cur.hash = loom_stack_compute_hash(&cur);
      if (loom_stack_set_insert(state->closure_visited, &vis_count, kQueueCap,
                                &cur) &&
          q_tail < kQueueCap) {
        loom_stack_copy(&state->closure_queue[q_tail++], &cur);
      }
      continue;
    }

    const loom_serve_text_grammar_elem_t elem =
        prog->elems[alt.elem_begin + elem_idx];

    // Empty literal (epsilon) -> advance to next element.
    if (elem.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_LITERAL && elem.length == 0) {
      cur.frames[cur.depth - 1] = loom_frame_pack(alt_id, elem_idx + 1);
      cur.sub_pos = 0;
      cur.hash = loom_stack_compute_hash(&cur);
      if (loom_stack_set_insert(state->closure_visited, &vis_count, kQueueCap,
                                &cur) &&
          q_tail < kQueueCap) {
        loom_stack_copy(&state->closure_queue[q_tail++], &cur);
      }
      continue;
    }

    // Non-terminal call -> expand with tail-call optimization!
    if (elem.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_RULE_REF) {
      const loom_serve_text_grammar_rule_t rule = prog->rules[elem.value];
      const bool is_tail = (elem_idx + 1 >= alt.elem_count);
      loom_grammar_stack_t base;
      loom_stack_copy(&base, &cur);
      base.sub_pos = 0;
      if (is_tail) {
        base.depth--;
      } else {
        base.frames[base.depth - 1] = loom_frame_pack(alt_id, elem_idx + 1);
      }
      if (base.depth >= LOOM_SERVE_TEXT_GRAMMAR_MAX_STACK_DEPTH) {
        continue;  // Bounded recursion depth.
      }
      for (uint32_t a = 0; a < rule.alt_count; ++a) {
        loom_grammar_stack_t next;
        loom_stack_copy(&next, &base);
        next.frames[next.depth++] = loom_frame_pack(rule.alt_begin + a, 0);
        next.sub_pos = 0;
        next.hash = loom_stack_compute_hash(&next);
        if (loom_stack_set_insert(state->closure_visited, &vis_count, kQueueCap,
                                  &next) &&
            q_tail < kQueueCap) {
          loom_stack_copy(&state->closure_queue[q_tail++], &next);
        }
      }
      continue;
    }

    // Kleene star char class: keep cur active for >= 1 byte AND also expand
    // the 0-byte skip continuation.
    if (elem.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS_STAR) {
      loom_stack_set_insert(out, out_count,
                            LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES, &cur);
      loom_grammar_stack_t skip;
      loom_stack_copy(&skip, &cur);
      skip.frames[skip.depth - 1] = loom_frame_pack(alt_id, elem_idx + 1);
      skip.sub_pos = 0;
      skip.hash = loom_stack_compute_hash(&skip);
      if (loom_stack_set_insert(state->closure_visited, &vis_count, kQueueCap,
                                &skip) &&
          q_tail < kQueueCap) {
        loom_stack_copy(&state->closure_queue[q_tail++], &skip);
      }
      continue;
    }

    // Terminal or opaque element -> emit to output set.
    loom_stack_set_insert(out, out_count,
                          LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES, &cur);
  }
}

// Helper: advances a single stack past its current top element and expands.
static void loom_advance_past_top_element(
    loom_serve_text_grammar_state_t* state, const loom_grammar_stack_t* st,
    loom_grammar_stack_t* out, uint32_t* out_count) {
  *out_count = 0;
  if (st->depth == 0) return;
  loom_grammar_stack_t seed;
  loom_stack_copy(&seed, st);
  const uint32_t top = seed.frames[seed.depth - 1];
  seed.frames[seed.depth - 1] =
      loom_frame_pack(loom_frame_alt(top), loom_frame_elem(top) + 1);
  seed.sub_pos = 0;
  seed.hash = loom_stack_compute_hash(&seed);
  loom_expand_stacks(state, &seed, 1, out, out_count);
}

//===----------------------------------------------------------------------===//
// Single-Byte Transition Over an Active Stack Slice
//===----------------------------------------------------------------------===//

// Advances |in[0..in_count)| by one raw byte |byte|, writing the expanded next
// stack set into |out[0..*out_count)|. |out| must not alias |in|.
// If |out_pure_star_idx| is non-NULL, sets it to >= 0 when |out| was generated
// exclusively by a single CHAR_CLASS_STAR stack (enabling O(1) self-looping).
static void loom_advance_slice_byte(
    loom_serve_text_grammar_state_t* state,
    const loom_serve_text_vocab_index_t* vocab,
    const loom_grammar_stack_t* in, uint32_t in_count, uint8_t byte,
    loom_grammar_stack_t* out, uint32_t* out_count,
    int32_t* out_pure_star_idx) {
  const loom_serve_text_grammar_program_t* prog = state->program;
  *out_count = 0;
  if (out_pure_star_idx) *out_pure_star_idx = -1;
  loom_grammar_stack_t* to_expand = state->to_expand;
  uint32_t to_expand_count = 0;
  uint32_t matched_count = 0;
  bool only_matched_star = false;

  for (uint32_t i = 0; i < in_count; ++i) {
    const loom_grammar_stack_t* st = &in[i];
    if (st->depth == 0) continue;
    const uint32_t top = st->frames[st->depth - 1];
    const uint32_t alt_id = loom_frame_alt(top);
    const uint32_t elem_idx = loom_frame_elem(top);
    const loom_serve_text_grammar_alt_t alt = prog->alts[alt_id];
    const loom_serve_text_grammar_elem_t elem =
        prog->elems[alt.elem_begin + elem_idx];

    switch (elem.kind) {
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_LITERAL: {
        if (byte != prog->literals[elem.value + st->sub_pos]) break;
        ++matched_count;
        loom_grammar_stack_t next;
        loom_stack_copy(&next, st);
        if ((uint32_t)st->sub_pos + 1u < elem.length) {
          next.sub_pos = (uint16_t)(st->sub_pos + 1u);
          next.hash = loom_stack_compute_hash(&next);
          loom_stack_set_insert(
              out, out_count, LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES, &next);
        } else {
          next.frames[next.depth - 1] = loom_frame_pack(alt_id, elem_idx + 1);
          next.sub_pos = 0;
          if (to_expand_count < LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES) {
            loom_stack_copy(&to_expand[to_expand_count++], &next);
          }
        }
        break;
      }

      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS: {
        if (!loom_serve_text_grammar_char_class_test(
                &prog->char_classes[elem.value], byte)) {
          break;
        }
        ++matched_count;
        loom_grammar_stack_t next;
        loom_stack_copy(&next, st);
        next.frames[next.depth - 1] = loom_frame_pack(alt_id, elem_idx + 1);
        next.sub_pos = 0;
        if (to_expand_count < LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES) {
          loom_stack_copy(&to_expand[to_expand_count++], &next);
        }
        break;
      }

      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS_STAR: {
        if (!loom_serve_text_grammar_char_class_test(
                &prog->char_classes[elem.value], byte)) {
          break;
        }
        ++matched_count;
        if (matched_count == 1) only_matched_star = true;
        // Stay at CHAR_CLASS_STAR and also expand exit continuation.
        loom_stack_set_insert(out, out_count,
                              LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES, st);
        loom_grammar_stack_t exit_st;
        loom_stack_copy(&exit_st, st);
        exit_st.frames[exit_st.depth - 1] =
            loom_frame_pack(alt_id, elem_idx + 1);
        exit_st.sub_pos = 0;
        if (to_expand_count < LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES) {
          loom_stack_copy(&to_expand[to_expand_count++], &exit_st);
        }
        break;
      }

      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_SPECIAL_TOKEN: {
        // Only consume raw bytes when this control token has no single token ID
        // in vocab (or in byte-only mode where vocab == NULL).
        if (elem.value == LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_EOS) break;
        if (vocab && loom_special_token_id(vocab, elem.value) >= 0) break;
        const iree_string_view_t lit = loom_special_fallback_literal(elem.value);
        if (st->sub_pos >= lit.size ||
            byte != (uint8_t)lit.data[st->sub_pos]) {
          break;
        }
        ++matched_count;
        loom_grammar_stack_t next;
        loom_stack_copy(&next, st);
        if ((iree_host_size_t)st->sub_pos + 1 < lit.size) {
          next.sub_pos = (uint16_t)(st->sub_pos + 1u);
          next.hash = loom_stack_compute_hash(&next);
          loom_stack_set_insert(
              out, out_count, LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES, &next);
        } else {
          next.frames[next.depth - 1] = loom_frame_pack(alt_id, elem_idx + 1);
          next.sub_pos = 0;
          if (to_expand_count < LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES) {
            loom_stack_copy(&to_expand[to_expand_count++], &next);
          }
        }
        break;
      }

      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_JSON_STRING_BODY: {
        const bool forbid_xml_close =
            (elem.value & LOOM_SERVE_TEXT_GRAMMAR_JSON_STRING_FORBID_XML_CLOSE) !=
            0u;
        uint8_t utf8 = (uint8_t)(st->sub_pos & 7u);
        uint8_t esc = (uint8_t)((st->sub_pos >> 3) & 15u);
        uint8_t kmp = (uint8_t)((st->sub_pos >> 7) & 15u);
        if (esc == LOOM_SERVE_TEXT_JSON_ESC_NONE) {
          if (utf8 == LOOM_SERVE_TEXT_UTF8_START) {
            if (byte == '"') {
              ++matched_count;
              loom_grammar_stack_t next;
              loom_stack_copy(&next, st);
              next.frames[next.depth - 1] =
                  loom_frame_pack(alt_id, elem_idx + 1);
              next.sub_pos = 0;
              if (to_expand_count < LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES) {
                loom_stack_copy(&to_expand[to_expand_count++], &next);
              }
              break;
            }
            if (byte == '\\') {
              esc = LOOM_SERVE_TEXT_JSON_ESC_SLASH;
              kmp = 0;
            } else if (byte < 0x20u) {
              break;
            } else {
              utf8 = loom_serve_text_utf8_step(utf8, byte);
              if (utf8 == LOOM_SERVE_TEXT_UTF8_INVALID) break;
              if (utf8 == LOOM_SERVE_TEXT_UTF8_START && forbid_xml_close) {
                static const char kXmlTag[] = "</parameter>";
                if (byte == (uint8_t)kXmlTag[kmp]) {
                  ++kmp;
                  if (kmp == 12u) break;  // Forbid literal "</parameter>"!
                } else {
                  kmp = (byte == '<') ? 1u : 0u;
                }
              } else {
                kmp = 0;
              }
            }
          } else {
            utf8 = loom_serve_text_utf8_step(utf8, byte);
            if (utf8 == LOOM_SERVE_TEXT_UTF8_INVALID) break;
            kmp = 0;
          }
        } else {
          esc = loom_serve_text_json_esc_step(esc, byte);
          if (esc == LOOM_SERVE_TEXT_JSON_ESC_INVALID) break;
          kmp = 0;
        }
        ++matched_count;
        loom_grammar_stack_t next;
        loom_stack_copy(&next, st);
        next.sub_pos =
            (uint16_t)(((uint16_t)kmp << 7) | ((uint16_t)esc << 3) | utf8);
        next.hash = loom_stack_compute_hash(&next);
        loom_stack_set_insert(
            out, out_count, LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES, &next);
        break;
      }

      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_XML_STRING_BODY:
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_THINK_BODY:
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_AUTO_TEXT_BEFORE_TOOL: {
        if (byte == 0u) break;
        const uint8_t prev_utf8 = (uint8_t)(st->sub_pos & 7u);
        uint8_t kmp = (uint8_t)(st->sub_pos >> 3);
        const uint8_t next_utf8 = loom_serve_text_utf8_step(prev_utf8, byte);
        if (next_utf8 == LOOM_SERVE_TEXT_UTF8_INVALID) break;

        const char* tag = NULL;
        uint8_t tag_len = 0;
        bool allow_raw_close = true;
        if (elem.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_XML_STRING_BODY) {
          tag = "</parameter>";
          tag_len = 12;
          allow_raw_close = true;
        } else if (elem.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_THINK_BODY) {
          tag = "</think>";
          tag_len = 8;
          allow_raw_close = (!vocab || vocab->think_close_token < 0);
        } else {
          tag = "<tool_call>";
          tag_len = 11;
          allow_raw_close = (!vocab || vocab->tool_call_open_token < 0);
        }

        if (prev_utf8 == LOOM_SERVE_TEXT_UTF8_START &&
            next_utf8 == LOOM_SERVE_TEXT_UTF8_START) {
          if (byte == (uint8_t)tag[kmp]) {
            ++kmp;
            if (kmp == tag_len) {
              if (!allow_raw_close) break;  // Must use dedicated control token.
              ++matched_count;
              loom_grammar_stack_t next;
              loom_stack_copy(&next, st);
              next.frames[next.depth - 1] =
                  loom_frame_pack(alt_id, elem_idx + 1);
              next.sub_pos = 0;
              if (to_expand_count < LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES) {
                loom_stack_copy(&to_expand[to_expand_count++], &next);
              }
              break;
            }
          } else {
            kmp = (byte == (uint8_t)tag[0]) ? 1u : 0u;
          }
        } else {
          kmp = 0;
        }
        ++matched_count;
        loom_grammar_stack_t next;
        loom_stack_copy(&next, st);
        next.sub_pos = (uint16_t)(((uint16_t)kmp << 3) | next_utf8);
        next.hash = loom_stack_compute_hash(&next);
        loom_stack_set_insert(
            out, out_count, LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES, &next);
        break;
      }

      default:
        break;
    }
  }

  if (to_expand_count > 0) {
    loom_expand_stacks(state, to_expand, to_expand_count, out, out_count);
  }
  if (out_pure_star_idx && matched_count == 1 && only_matched_star &&
      *out_count > 0) {
    *out_pure_star_idx = 0;
  }
}

//===----------------------------------------------------------------------===//
// Allowed-First-Byte Bitmap & Completability Checks for Trie Pruning
//===----------------------------------------------------------------------===//

static inline void loom_bitmap_set_range(uint32_t words[8], uint8_t lo,
                                         uint8_t hi) {
  for (uint32_t b = lo; b <= hi; ++b) {
    words[b >> 5] |= (1u << (b & 31u));
  }
}

static void loom_bitmap_set_utf8_cont(uint32_t words[8], uint8_t utf8_state) {
  switch (utf8_state) {
    case LOOM_SERVE_TEXT_UTF8_CONT_1:
    case LOOM_SERVE_TEXT_UTF8_CONT_2:
    case LOOM_SERVE_TEXT_UTF8_CONT_3:
      loom_bitmap_set_range(words, 0x80u, 0xBFu);
      break;
    case LOOM_SERVE_TEXT_UTF8_E0_CONT:
      loom_bitmap_set_range(words, 0xA0u, 0xBFu);
      break;
    case LOOM_SERVE_TEXT_UTF8_ED_CONT:
      loom_bitmap_set_range(words, 0x80u, 0x9Fu);
      break;
    case LOOM_SERVE_TEXT_UTF8_F0_CONT:
      loom_bitmap_set_range(words, 0x90u, 0xBFu);
      break;
    case LOOM_SERVE_TEXT_UTF8_F4_CONT:
      loom_bitmap_set_range(words, 0x80u, 0x8Fu);
      break;
    default:
      break;
  }
}

static void loom_compute_allowed_first_bytes(
    const loom_serve_text_grammar_program_t* prog,
    const loom_serve_text_vocab_index_t* vocab,
    const loom_grammar_stack_t* stacks, uint32_t count, int32_t skip_index,
    uint32_t words[8]) {
  memset(words, 0, 8 * sizeof(uint32_t));
  for (uint32_t i = 0; i < count; ++i) {
    if ((int32_t)i == skip_index) continue;
    const loom_grammar_stack_t* st = &stacks[i];
    if (st->depth == 0) continue;
    const loom_serve_text_grammar_elem_t elem = loom_stack_top_elem(prog, st);
    switch (elem.kind) {
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_LITERAL: {
        const uint8_t b = prog->literals[elem.value + st->sub_pos];
        words[b >> 5] |= (1u << (b & 31u));
        break;
      }
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS:
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_CHAR_CLASS_STAR: {
        const loom_serve_text_grammar_char_class_t* cc =
            &prog->char_classes[elem.value];
        for (int w = 0; w < 8; ++w) words[w] |= cc->words[w];
        break;
      }
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_SPECIAL_TOKEN: {
        if (elem.value == LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_EOS) break;
        if (vocab && loom_special_token_id(vocab, elem.value) >= 0) break;
        const iree_string_view_t lit = loom_special_fallback_literal(elem.value);
        if (st->sub_pos < lit.size) {
          const uint8_t b = (uint8_t)lit.data[st->sub_pos];
          words[b >> 5] |= (1u << (b & 31u));
        }
        break;
      }
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_JSON_STRING_BODY: {
        const uint8_t utf8 = (uint8_t)(st->sub_pos & 7u);
        const uint8_t esc = (uint8_t)((st->sub_pos >> 3) & 15u);
        switch (esc) {
          case LOOM_SERVE_TEXT_JSON_ESC_SLASH: {
            static const uint8_t kEscChars[] = {'"', '\\', '/', 'b', 'f',
                                                'n', 'r',  't', 'u'};
            for (size_t k = 0; k < sizeof(kEscChars); ++k) {
              const uint8_t b = kEscChars[k];
              words[b >> 5] |= (1u << (b & 31u));
            }
            break;
          }
          case LOOM_SERVE_TEXT_JSON_ESC_U0:
          case LOOM_SERVE_TEXT_JSON_ESC_U1:
          case LOOM_SERVE_TEXT_JSON_ESC_U2:
          case LOOM_SERVE_TEXT_JSON_ESC_U3:
          case LOOM_SERVE_TEXT_JSON_ESC_HI2:
          case LOOM_SERVE_TEXT_JSON_ESC_HI3:
            loom_bitmap_set_range(words, '0', '9');
            loom_bitmap_set_range(words, 'a', 'f');
            loom_bitmap_set_range(words, 'A', 'F');
            break;
          case LOOM_SERVE_TEXT_JSON_ESC_UD:
            loom_bitmap_set_range(words, '0', '9');
            loom_bitmap_set_range(words, 'a', 'b');
            loom_bitmap_set_range(words, 'A', 'B');
            break;
          case LOOM_SERVE_TEXT_JSON_ESC_SURR_BS:
            words['\\' >> 5] |= (1u << ('\\' & 31u));
            break;
          case LOOM_SERVE_TEXT_JSON_ESC_SURR_U:
            words['u' >> 5] |= (1u << ('u' & 31u));
            break;
          case LOOM_SERVE_TEXT_JSON_ESC_SURR_D:
            words['d' >> 5] |= (1u << ('d' & 31u));
            words['D' >> 5] |= (1u << ('D' & 31u));
            break;
          case LOOM_SERVE_TEXT_JSON_ESC_SURR_LO:
            loom_bitmap_set_range(words, 'c', 'f');
            loom_bitmap_set_range(words, 'C', 'F');
            break;
          default:
            if (utf8 == LOOM_SERVE_TEXT_UTF8_START) {
              loom_bitmap_set_range(words, 0x20u, 0x7Fu);
              loom_bitmap_set_range(words, 0xC2u, 0xF4u);
            } else {
              loom_bitmap_set_utf8_cont(words, utf8);
            }
            break;
        }
        break;
      }
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_XML_STRING_BODY:
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_THINK_BODY:
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_AUTO_TEXT_BEFORE_TOOL: {
        const uint8_t utf8 = (uint8_t)(st->sub_pos & 7u);
        if (utf8 == LOOM_SERVE_TEXT_UTF8_START) {
          loom_bitmap_set_range(words, 0x01u, 0x7Fu);
          loom_bitmap_set_range(words, 0xC2u, 0xF4u);
        } else {
          loom_bitmap_set_utf8_cont(words, utf8);
        }
        break;
      }
      default:
        break;
    }
  }
}

// Verifies that at least one stack in |stacks[0..count)| is not stranded in an
// uncompletable UTF-8 or JSON escape continuation state for |vocab|.
static bool loom_slice_has_completable_state(
    const loom_serve_text_grammar_program_t* prog,
    const loom_serve_text_vocab_index_t* vocab,
    const loom_grammar_stack_t* stacks, uint32_t count) {
  for (uint32_t i = 0; i < count; ++i) {
    const loom_grammar_stack_t* st = &stacks[i];
    if (st->depth == 0) return true;
    const loom_serve_text_grammar_elem_t elem = loom_stack_top_elem(prog, st);
    switch (elem.kind) {
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_JSON_STRING_BODY: {
        const uint8_t utf8 = (uint8_t)(st->sub_pos & 7u);
        const uint8_t esc = (uint8_t)((st->sub_pos >> 3) & 15u);
        const bool utf8_ok = (vocab->utf8_completable_json & (1u << utf8)) != 0;
        const bool esc_ok = (vocab->json_esc_completable & (1u << esc)) != 0;
        if (utf8_ok && esc_ok) return true;
        break;
      }
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_XML_STRING_BODY: {
        const uint8_t utf8 = (uint8_t)(st->sub_pos & 7u);
        if (vocab->utf8_completable_xml & (1u << utf8)) return true;
        break;
      }
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_THINK_BODY:
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_AUTO_TEXT_BEFORE_TOOL: {
        const uint8_t utf8 = (uint8_t)(st->sub_pos & 7u);
        if (vocab->utf8_completable_text & (1u << utf8)) return true;
        break;
      }
      default:
        return true;
    }
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Compressed Radix Trie DFS & Subtree Helpers
//===----------------------------------------------------------------------===//

static iree_status_t loom_ensure_dfs_capacity(
    loom_serve_text_grammar_state_t* state, iree_host_size_t pool_needed,
    iree_host_size_t stack_needed) {
  if (pool_needed > state->dfs_pool_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        state->host_allocator, pool_needed, sizeof(*state->dfs_pool),
        &state->dfs_pool_capacity, (void**)&state->dfs_pool));
  }
  if (stack_needed > state->dfs_stack_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        state->host_allocator, stack_needed, sizeof(*state->dfs_stack),
        &state->dfs_stack_capacity, (void**)&state->dfs_stack));
  }
  return iree_ok_status();
}

// Walks |trie| starting at |start_node| after consuming |matched_in_node| bytes
// of |start_node|'s compressed label, marking all tokens accepted from
// |init_stacks[0..init_count)| into |out_mask|.
static iree_status_t loom_trie_walk_from_node(
    loom_serve_text_grammar_state_t* state,
    const loom_serve_text_vocab_index_t* vocab,
    const loom_serve_text_vocab_trie_t* trie, uint32_t start_node,
    uint32_t matched_in_node, const loom_grammar_stack_t* init_stacks,
    uint32_t init_count, uint32_t* out_mask) {
  if (!trie || trie->node_count == 0 || init_count == 0) {
    return iree_ok_status();
  }

  // Advance across any remaining bytes of start_node's compressed label.
  const loom_serve_text_vocab_trie_node_t* sn = &trie->nodes[start_node];
  loom_grammar_stack_t* cur_buf = state->work_a;
  loom_grammar_stack_t* nxt_buf = state->work_b;
  uint32_t cur_count = init_count;
  for (uint32_t i = 0; i < init_count; ++i) {
    loom_stack_copy(&cur_buf[i], &init_stacks[i]);
  }
  int32_t cur_pure_star = -1;
  for (uint32_t k = matched_in_node; k < sn->label_length && cur_count > 0;
       ++k) {
    const uint8_t b = trie->label_bytes[sn->label_offset + k];
    uint32_t nxt_count = 0;
    loom_advance_slice_byte(state, vocab, cur_buf, cur_count, b, nxt_buf,
                            &nxt_count, &cur_pure_star);
    loom_grammar_stack_t* tmp = cur_buf;
    cur_buf = nxt_buf;
    nxt_buf = tmp;
    cur_count = nxt_count;
  }
  if (cur_count == 0) return iree_ok_status();

  if (sn->token_count > 0 &&
      loom_slice_has_completable_state(state->program, vocab, cur_buf,
                                       cur_count)) {
    for (uint32_t t = 0; t < sn->token_count; ++t) {
      loom_serve_text_vocab_mask_set(
          out_mask, vocab->vocab_size,
          (int32_t)trie->token_ids[sn->token_begin + t]);
    }
  }
  if (sn->edge_count == 0) return iree_ok_status();

  // Push root frame onto explicit DFS stack.
  IREE_RETURN_IF_ERROR(loom_ensure_dfs_capacity(state, cur_count, 16));
  for (uint32_t i = 0; i < cur_count; ++i) {
    loom_stack_copy(&state->dfs_pool[i], &cur_buf[i]);
  }
  iree_host_size_t dfs_top = 0;
  state->dfs_stack[dfs_top++] = (loom_dfs_frame_t){
      .node_index = start_node,
      .slice_begin = 0,
      .slice_count = cur_count,
      .pure_star_idx = cur_pure_star,
  };

  while (dfs_top > 0) {
    const loom_dfs_frame_t frame = state->dfs_stack[--dfs_top];
    const loom_serve_text_vocab_trie_node_t* node =
        &trie->nodes[frame.node_index];
    const uint32_t pool_free_at = frame.slice_begin;

    // Copy parent's slice into state->parent_stacks so frame.slice_begin can
    // be immediately reused for children, bounding pool size to O(depth).
    loom_grammar_stack_t* parent_stacks = state->parent_stacks;
    const uint32_t parent_count = frame.slice_count;
    for (uint32_t i = 0; i < parent_count; ++i) {
      loom_stack_copy(&parent_stacks[i],
                      &state->dfs_pool[frame.slice_begin + i]);
    }

    // Compute allowed first bytes for this node's active stack slice.
    uint32_t allowed_bytes[8];
    loom_compute_allowed_first_bytes(state->program, vocab, parent_stacks,
                                     parent_count, -1, allowed_bytes);

    // Precompute pure self-loop bitmap (cc \ other_bytes) when frame is a
    // pure CHAR_CLASS_STAR fixed point!
    uint32_t self_loop_bytes[8] = {0};
    bool has_self_loop = false;
    bool parent_completable = false;
    if (frame.pure_star_idx >= 0) {
      const loom_serve_text_grammar_elem_t star_elem = loom_stack_top_elem(
          state->program, &parent_stacks[frame.pure_star_idx]);
      const loom_serve_text_grammar_char_class_t* star_cc =
          &state->program->char_classes[star_elem.value];
      uint32_t other_bytes[8];
      loom_compute_allowed_first_bytes(state->program, vocab, parent_stacks,
                                       parent_count, frame.pure_star_idx,
                                       other_bytes);
      for (int w = 0; w < 8; ++w) {
        self_loop_bytes[w] = star_cc->words[w] & ~other_bytes[w];
        if (self_loop_bytes[w] != 0u) has_self_loop = true;
      }
      if (has_self_loop) {
        parent_completable = loom_slice_has_completable_state(
            state->program, vocab, parent_stacks, parent_count);
      }
    }

    uint32_t pool_cursor = pool_free_at;

    for (uint32_t e = 0; e < node->edge_count; ++e) {
      const loom_serve_text_vocab_trie_edge_t edge =
          trie->edges[node->edge_begin + e];
      if ((allowed_bytes[edge.byte >> 5] & (1u << (edge.byte & 31u))) == 0u) {
        continue;
      }
      const loom_serve_text_vocab_trie_node_t* child =
          &trie->nodes[edge.child_node];
      const uint8_t* lbl = trie->label_bytes + child->label_offset;

      // Fast-path: skip leading self-loop bytes in 2 CPU instructions/byte!
      uint32_t start_k = 0;
      if (has_self_loop) {
        while (start_k < child->label_length &&
               (self_loop_bytes[lbl[start_k] >> 5] &
                (1u << (lbl[start_k] & 31u))) != 0u) {
          ++start_k;
        }
        if (start_k == child->label_length) {
          // Entire compressed label stayed in the exact same pure-star state!
          if (child->token_count > 0 && parent_completable) {
            for (uint32_t t = 0; t < child->token_count; ++t) {
              loom_serve_text_vocab_mask_set(
                  out_mask, vocab->vocab_size,
                  (int32_t)trie->token_ids[child->token_begin + t]);
            }
          }
          if (child->edge_count > 0) {
            IREE_RETURN_IF_ERROR(loom_ensure_dfs_capacity(
                state, (iree_host_size_t)pool_cursor + parent_count,
                dfs_top + 1));
            for (uint32_t i = 0; i < parent_count; ++i) {
              loom_stack_copy(&state->dfs_pool[pool_cursor + i],
                              &parent_stacks[i]);
            }
            state->dfs_stack[dfs_top++] = (loom_dfs_frame_t){
                .node_index = edge.child_node,
                .slice_begin = pool_cursor,
                .slice_count = parent_count,
                .pure_star_idx = frame.pure_star_idx,
            };
            pool_cursor += parent_count;
          }
          continue;
        }
      }

      // Simulate remaining bytes of child's compressed label byte-by-byte.
      uint32_t child_count = 0;
      int32_t child_pure_star = -1;
      loom_advance_slice_byte(state, vocab, parent_stacks, parent_count,
                              lbl[start_k], state->work_a, &child_count,
                              &child_pure_star);
      loom_grammar_stack_t* src = state->work_a;
      loom_grammar_stack_t* dst = state->work_b;
      for (uint32_t k = start_k + 1; k < child->label_length && child_count > 0;
           ++k) {
        // Check mid-label transition into pure CHAR_CLASS_STAR self-loop!
        if (child_pure_star >= 0) {
          const loom_serve_text_grammar_elem_t se =
              loom_stack_top_elem(state->program, &src[child_pure_star]);
          const loom_serve_text_grammar_char_class_t* scc =
              &state->program->char_classes[se.value];
          uint32_t ob[8];
          loom_compute_allowed_first_bytes(state->program, vocab, src,
                                           child_count, child_pure_star, ob);
          while (k < child->label_length &&
                 loom_serve_text_grammar_char_class_test(scc, lbl[k]) &&
                 (ob[lbl[k] >> 5] & (1u << (lbl[k] & 31u))) == 0u) {
            ++k;
          }
          if (k >= child->label_length) break;
        }
        uint32_t nxt_count = 0;
        loom_advance_slice_byte(state, vocab, src, child_count, lbl[k], dst,
                                &nxt_count, &child_pure_star);
        loom_grammar_stack_t* tmp = src;
        src = dst;
        dst = tmp;
        child_count = nxt_count;
      }
      if (child_count == 0) continue;

      if (child->token_count > 0 &&
          loom_slice_has_completable_state(state->program, vocab, src,
                                           child_count)) {
        for (uint32_t t = 0; t < child->token_count; ++t) {
          loom_serve_text_vocab_mask_set(
              out_mask, vocab->vocab_size,
              (int32_t)trie->token_ids[child->token_begin + t]);
        }
      }

      if (child->edge_count > 0) {
        IREE_RETURN_IF_ERROR(loom_ensure_dfs_capacity(
            state, (iree_host_size_t)pool_cursor + child_count, dfs_top + 1));
        for (uint32_t i = 0; i < child_count; ++i) {
          loom_stack_copy(&state->dfs_pool[pool_cursor + i], &src[i]);
        }
        state->dfs_stack[dfs_top++] = (loom_dfs_frame_t){
            .node_index = edge.child_node,
            .slice_begin = pool_cursor,
            .slice_count = child_count,
            .pure_star_idx = child_pure_star,
        };
        pool_cursor += child_count;
      }
    }
  }
  return iree_ok_status();
}

// Clears all token bits present in |start_node|'s subtree of |trie| from |mask|.
static iree_status_t loom_trie_clear_subtree(
    loom_serve_text_grammar_state_t* state,
    const loom_serve_text_vocab_trie_t* trie, uint32_t start_node,
    iree_host_size_t vocab_size, uint32_t* mask) {
  IREE_RETURN_IF_ERROR(loom_ensure_dfs_capacity(state, 0, 16));
  iree_host_size_t top = 0;
  state->dfs_stack[top++].node_index = start_node;
  while (top > 0) {
    const uint32_t nidx = state->dfs_stack[--top].node_index;
    const loom_serve_text_vocab_trie_node_t* node = &trie->nodes[nidx];
    for (uint32_t t = 0; t < node->token_count; ++t) {
      const uint32_t tid = trie->token_ids[node->token_begin + t];
      if (tid < vocab_size) {
        mask[tid >> 5] &= ~(1u << (tid & 31u));
      }
    }
    if (node->edge_count > 0) {
      IREE_RETURN_IF_ERROR(
          loom_ensure_dfs_capacity(state, 0, top + node->edge_count));
      for (uint32_t e = 0; e < node->edge_count; ++e) {
        state->dfs_stack[top++].node_index =
            trie->edges[node->edge_begin + e].child_node;
      }
    }
  }
  return iree_ok_status();
}

static inline void loom_mask_or(uint32_t* dst, const uint32_t* src,
                                iree_host_size_t words) {
  for (iree_host_size_t w = 0; w < words; ++w) {
    dst[w] |= src[w];
  }
}

static inline uint32_t loom_popcount32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return (uint32_t)__builtin_popcount(x);
#else
  x = x - ((x >> 1) & 0x55555555u);
  x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
  return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
#endif
}

//===----------------------------------------------------------------------===//
// Public State Lifecycle & Matcher Operations
//===----------------------------------------------------------------------===//

iree_status_t loom_serve_text_grammar_state_create(
    const loom_serve_text_grammar_program_t* program,
    iree_allocator_t host_allocator,
    loom_serve_text_grammar_state_t** out_state) {
  if (out_state) *out_state = NULL;
  if (!program || !out_state) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "null grammar program or output state");
  }
  loom_serve_text_grammar_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*state), (void**)&state));
  memset(state, 0, sizeof(*state));
  state->host_allocator = host_allocator;
  state->program = program;
  iree_status_t status = loom_serve_text_grammar_state_reset(state);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_grammar_state_destroy(state);
    return status;
  }
  *out_state = state;
  return iree_ok_status();
}

void loom_serve_text_grammar_state_destroy(
    loom_serve_text_grammar_state_t* state) {
  if (!state) return;
  const iree_allocator_t allocator = state->host_allocator;
  iree_allocator_free(allocator, state->dfs_pool);
  iree_allocator_free(allocator, state->dfs_stack);
  iree_allocator_free(allocator, state->scratch_mask);
  iree_allocator_free(allocator, state);
}

iree_status_t loom_serve_text_grammar_state_reset(
    loom_serve_text_grammar_state_t* state) {
  if (!state) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "null grammar state");
  }
  state->finished = false;
  state->had_deadlock_fallback = false;
  state->deadlock_fallback_pending = false;
  state->deadlock_fallback_token = -1;
  state->active_count = 0;

  const loom_serve_text_grammar_rule_t root =
      state->program->rules[state->program->root_rule];
  loom_grammar_stack_t* seeds = state->seed_stacks;
  uint32_t seed_count = 0;
  for (uint32_t a = 0;
       a < root.alt_count &&
       seed_count < LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES;
       ++a) {
    loom_grammar_stack_t st;
    st.depth = 1;
    st.sub_pos = 0;
    st.reserved = 0;
    st.frames[0] = loom_frame_pack(root.alt_begin + a, 0);
    st.hash = loom_stack_compute_hash(&st);
    loom_stack_copy(&seeds[seed_count++], &st);
  }
  loom_expand_stacks(state, seeds, seed_count, state->active,
                     &state->active_count);
  return iree_ok_status();
}

bool loom_serve_text_grammar_state_is_accepting(
    const loom_serve_text_grammar_state_t* state) {
  if (!state) return false;
  if (state->finished) return true;
  for (uint32_t i = 0; i < state->active_count; ++i) {
    const loom_grammar_stack_t* st = &state->active[i];
    if (st->depth == 0) return true;
    const loom_serve_text_grammar_elem_t elem =
        loom_stack_top_elem(state->program, st);
    if (elem.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_AUTO_TEXT_BEFORE_TOOL &&
        (st->sub_pos & 7u) == LOOM_SERVE_TEXT_UTF8_START) {
      return true;
    }
    if (elem.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_SPECIAL_TOKEN &&
        elem.value == LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_EOS) {
      return true;
    }
  }
  return false;
}

bool loom_serve_text_grammar_state_had_deadlock_fallback(
    const loom_serve_text_grammar_state_t* state) {
  return state ? state->had_deadlock_fallback : false;
}

static iree_status_t loom_ensure_scratch_mask(
    loom_serve_text_grammar_state_t* state, iree_host_size_t mask_words) {
  if (mask_words > state->scratch_mask_words) {
    IREE_RETURN_IF_ERROR(iree_allocator_realloc(
        state->host_allocator, mask_words * sizeof(uint32_t),
        (void**)&state->scratch_mask));
    state->scratch_mask_words = mask_words;
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_grammar_compute_mask(
    loom_serve_text_grammar_state_t* state,
    const loom_serve_text_vocab_index_t* vocab_index, uint32_t* out_mask_u32,
    uint32_t* out_allowed_count) {
  if (!state || !vocab_index || !out_mask_u32 || !out_allowed_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "null compute_mask argument");
  }
  const iree_host_size_t words = vocab_index->mask_words;
  const iree_host_size_t mask_bytes = words * sizeof(uint32_t);
  memset(out_mask_u32, 0, mask_bytes);

  if (state->finished) {
    const int32_t tid = vocab_index->eos_token >= 0 ? vocab_index->eos_token : 0;
    loom_serve_text_vocab_mask_set(out_mask_u32, vocab_index->vocab_size, tid);
    *out_allowed_count = 1u;
    return iree_ok_status();
  }

  loom_grammar_stack_t* regular = state->regular_stacks;
  uint32_t regular_count = 0;

  for (uint32_t i = 0; i < state->active_count; ++i) {
    const loom_grammar_stack_t* st = &state->active[i];
    if (st->depth == 0) {
      if (vocab_index->eos_token >= 0) {
        loom_serve_text_vocab_mask_set(out_mask_u32, vocab_index->vocab_size,
                                       vocab_index->eos_token);
      }
      continue;
    }

    const loom_serve_text_grammar_elem_t elem =
        loom_stack_top_elem(state->program, st);
    switch (elem.kind) {
      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_SPECIAL_TOKEN: {
        const int32_t tid = loom_special_token_id(vocab_index, elem.value);
        if (tid >= 0) {
          loom_serve_text_vocab_mask_set(out_mask_u32, vocab_index->vocab_size,
                                         tid);
        } else if (elem.value != LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_EOS) {
          loom_stack_copy(&regular[regular_count++], st);
        }
        break;
      }

      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_THINK_BODY: {
        const uint8_t utf8 = (uint8_t)(st->sub_pos & 7u);
        const uint8_t kmp = (uint8_t)(st->sub_pos >> 3);
        if (utf8 != LOOM_SERVE_TEXT_UTF8_START) {
          loom_stack_copy(&regular[regular_count++], st);
          break;
        }
        if (vocab_index->think_close_token >= 0) {
          if (kmp == 0) {
            loom_mask_or(out_mask_u32, vocab_index->mask_thinking, words);
          } else {
            IREE_RETURN_IF_ERROR(loom_ensure_scratch_mask(state, words));
            memcpy(state->scratch_mask, vocab_index->mask_thinking, mask_bytes);
            const char* tag = "</think>";
            uint32_t sub_node = 0, matched = 0;
            if (loom_serve_text_vocab_trie_find_prefix(
                    &vocab_index->trie,
                    iree_make_const_byte_span(tag + kmp, 8u - kmp), &sub_node,
                    &matched)) {
              IREE_RETURN_IF_ERROR(loom_trie_clear_subtree(
                  state, &vocab_index->trie, sub_node, vocab_index->vocab_size,
                  state->scratch_mask));
            }
            loom_mask_or(out_mask_u32, state->scratch_mask, words);
          }
        } else {
          loom_grammar_stack_t* post = state->post_stacks;
          uint32_t post_count = 0;
          loom_advance_past_top_element(state, st, post, &post_count);
          IREE_RETURN_IF_ERROR(loom_ensure_scratch_mask(state, words));
          memcpy(state->scratch_mask, vocab_index->mask_thinking, mask_bytes);
          IREE_RETURN_IF_ERROR(loom_trie_walk_from_node(
              state, vocab_index, &vocab_index->think_close_suffix_trie, 0, 0,
              post, post_count, state->scratch_mask));
          if (kmp > 0) {
            const char* tag = "</think>";
            uint32_t sub_node = 0, matched = 0;
            if (loom_serve_text_vocab_trie_find_prefix(
                    &vocab_index->trie,
                    iree_make_const_byte_span(tag + kmp, 8u - kmp), &sub_node,
                    &matched)) {
              IREE_RETURN_IF_ERROR(loom_trie_clear_subtree(
                  state, &vocab_index->trie, sub_node, vocab_index->vocab_size,
                  state->scratch_mask));
              IREE_RETURN_IF_ERROR(loom_trie_walk_from_node(
                  state, vocab_index, &vocab_index->trie, sub_node, matched,
                  post, post_count, state->scratch_mask));
            }
          }
          loom_mask_or(out_mask_u32, state->scratch_mask, words);
        }
        break;
      }

      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_AUTO_TEXT_BEFORE_TOOL: {
        const uint8_t utf8 = (uint8_t)(st->sub_pos & 7u);
        const uint8_t kmp = (uint8_t)(st->sub_pos >> 3);
        if (utf8 != LOOM_SERVE_TEXT_UTF8_START) {
          loom_stack_copy(&regular[regular_count++], st);
          break;
        }
        if (vocab_index->tool_call_open_token >= 0) {
          if (kmp == 0) {
            loom_mask_or(out_mask_u32, vocab_index->mask_auto_text, words);
          } else {
            IREE_RETURN_IF_ERROR(loom_ensure_scratch_mask(state, words));
            memcpy(state->scratch_mask, vocab_index->mask_auto_text, mask_bytes);
            const char* tag = "<tool_call>";
            uint32_t sub_node = 0, matched = 0;
            if (loom_serve_text_vocab_trie_find_prefix(
                    &vocab_index->trie,
                    iree_make_const_byte_span(tag + kmp, 11u - kmp), &sub_node,
                    &matched)) {
              IREE_RETURN_IF_ERROR(loom_trie_clear_subtree(
                  state, &vocab_index->trie, sub_node, vocab_index->vocab_size,
                  state->scratch_mask));
            }
            loom_mask_or(out_mask_u32, state->scratch_mask, words);
          }
        } else {
          loom_grammar_stack_t* post = state->post_stacks;
          uint32_t post_count = 0;
          loom_advance_past_top_element(state, st, post, &post_count);
          IREE_RETURN_IF_ERROR(loom_ensure_scratch_mask(state, words));
          memcpy(state->scratch_mask, vocab_index->mask_auto_text, mask_bytes);
          IREE_RETURN_IF_ERROR(loom_trie_walk_from_node(
              state, vocab_index, &vocab_index->tool_open_suffix_trie, 0, 0,
              post, post_count, state->scratch_mask));
          if (kmp > 0) {
            const char* tag = "<tool_call>";
            uint32_t sub_node = 0, matched = 0;
            if (loom_serve_text_vocab_trie_find_prefix(
                    &vocab_index->trie,
                    iree_make_const_byte_span(tag + kmp, 11u - kmp), &sub_node,
                    &matched)) {
              IREE_RETURN_IF_ERROR(loom_trie_clear_subtree(
                  state, &vocab_index->trie, sub_node, vocab_index->vocab_size,
                  state->scratch_mask));
              IREE_RETURN_IF_ERROR(loom_trie_walk_from_node(
                  state, vocab_index, &vocab_index->trie, sub_node, matched,
                  post, post_count, state->scratch_mask));
            }
          }
          loom_mask_or(out_mask_u32, state->scratch_mask, words);
        }
        break;
      }

      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_JSON_STRING_BODY: {
        const bool forbid_xml_close =
            (elem.value & LOOM_SERVE_TEXT_GRAMMAR_JSON_STRING_FORBID_XML_CLOSE) !=
            0u;
        const uint8_t utf8 = (uint8_t)(st->sub_pos & 7u);
        const uint8_t esc = (uint8_t)((st->sub_pos >> 3) & 15u);
        const uint8_t kmp = (uint8_t)((st->sub_pos >> 7) & 15u);
        if (utf8 != LOOM_SERVE_TEXT_UTF8_START ||
            esc != LOOM_SERVE_TEXT_JSON_ESC_NONE) {
          loom_stack_copy(&regular[regular_count++], st);
          break;
        }
        loom_grammar_stack_t* post = state->post_stacks;
        uint32_t post_count = 0;
        loom_advance_past_top_element(state, st, post, &post_count);
        if (!forbid_xml_close) {
          loom_mask_or(out_mask_u32, vocab_index->mask_json_string_stay, words);
          IREE_RETURN_IF_ERROR(loom_trie_walk_from_node(
              state, vocab_index, &vocab_index->json_close_suffix_trie, 0, 0,
              post, post_count, out_mask_u32));
        } else if (kmp == 0) {
          loom_mask_or(out_mask_u32,
                       vocab_index->mask_json_string_stay_no_xml_close, words);
          IREE_RETURN_IF_ERROR(loom_trie_walk_from_node(
              state, vocab_index,
              &vocab_index->json_close_suffix_no_xml_close_trie, 0, 0, post,
              post_count, out_mask_u32));
        } else {
          IREE_RETURN_IF_ERROR(loom_ensure_scratch_mask(state, words));
          memcpy(state->scratch_mask,
                 vocab_index->mask_json_string_stay_no_xml_close, mask_bytes);
          IREE_RETURN_IF_ERROR(loom_trie_walk_from_node(
              state, vocab_index,
              &vocab_index->json_close_suffix_no_xml_close_trie, 0, 0, post,
              post_count, state->scratch_mask));
          const char* tag = "</parameter>";
          uint32_t sub_node = 0, matched = 0;
          if (loom_serve_text_vocab_trie_find_prefix(
                  &vocab_index->trie,
                  iree_make_const_byte_span(tag + kmp, 12u - kmp), &sub_node,
                  &matched)) {
            IREE_RETURN_IF_ERROR(loom_trie_clear_subtree(
                state, &vocab_index->trie, sub_node, vocab_index->vocab_size,
                state->scratch_mask));
          }
          loom_mask_or(out_mask_u32, state->scratch_mask, words);
        }
        break;
      }

      case LOOM_SERVE_TEXT_GRAMMAR_ELEM_XML_STRING_BODY: {
        const uint8_t utf8 = (uint8_t)(st->sub_pos & 7u);
        const uint8_t kmp = (uint8_t)(st->sub_pos >> 3);
        if (utf8 != LOOM_SERVE_TEXT_UTF8_START) {
          loom_stack_copy(&regular[regular_count++], st);
          break;
        }
        loom_grammar_stack_t* post = state->post_stacks;
        uint32_t post_count = 0;
        loom_advance_past_top_element(state, st, post, &post_count);
        if (kmp == 0) {
          loom_mask_or(out_mask_u32, vocab_index->mask_xml_string_stay, words);
          IREE_RETURN_IF_ERROR(loom_trie_walk_from_node(
              state, vocab_index, &vocab_index->xml_close_suffix_trie, 0, 0,
              post, post_count, out_mask_u32));
        } else {
          IREE_RETURN_IF_ERROR(loom_ensure_scratch_mask(state, words));
          memcpy(state->scratch_mask, vocab_index->mask_xml_string_stay,
                 mask_bytes);
          IREE_RETURN_IF_ERROR(loom_trie_walk_from_node(
              state, vocab_index, &vocab_index->xml_close_suffix_trie, 0, 0,
              post, post_count, state->scratch_mask));
          const char* tag = "</parameter>";
          uint32_t sub_node = 0, matched = 0;
          if (loom_serve_text_vocab_trie_find_prefix(
                  &vocab_index->trie,
                  iree_make_const_byte_span(tag + kmp, 12u - kmp), &sub_node,
                  &matched)) {
            IREE_RETURN_IF_ERROR(loom_trie_clear_subtree(
                state, &vocab_index->trie, sub_node, vocab_index->vocab_size,
                state->scratch_mask));
            IREE_RETURN_IF_ERROR(loom_trie_walk_from_node(
                state, vocab_index, &vocab_index->trie, sub_node, matched, post,
                post_count, state->scratch_mask));
          }
          loom_mask_or(out_mask_u32, state->scratch_mask, words);
        }
        break;
      }

      default:
        loom_stack_copy(&regular[regular_count++], st);
        break;
    }
  }

  if (regular_count > 0) {
    IREE_RETURN_IF_ERROR(loom_trie_walk_from_node(
        state, vocab_index, &vocab_index->trie, 0, 0, regular, regular_count,
        out_mask_u32));
  }

  // Mask off any trailing padding bits beyond vocab_size.
  const uint32_t rem_bits = (uint32_t)(vocab_index->vocab_size & 31u);
  if (rem_bits != 0u) {
    out_mask_u32[words - 1] &= (1u << rem_bits) - 1u;
  }

  uint32_t allowed = 0;
  for (iree_host_size_t w = 0; w < words; ++w) {
    allowed += loom_popcount32(out_mask_u32[w]);
  }
  if (allowed == 0) {
    // Zero-deadlock invariant: never hand an all-zero mask to the sampler.
    state->had_deadlock_fallback = true;
    state->deadlock_fallback_pending = true;
    const int32_t fallback_tid =
        vocab_index->eos_token >= 0 ? vocab_index->eos_token : 0;
    state->deadlock_fallback_token = fallback_tid;
    loom_serve_text_vocab_mask_set(out_mask_u32, vocab_index->vocab_size,
                                   fallback_tid);
    allowed = 1u;
  } else {
    state->deadlock_fallback_pending = false;
  }
  *out_allowed_count = allowed;
  return iree_ok_status();
}

iree_status_t loom_serve_text_grammar_advance(
    loom_serve_text_grammar_state_t* state,
    const loom_serve_text_vocab_index_t* vocab_index, int32_t token_id) {
  if (!state || !vocab_index) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "null grammar advance argument");
  }
  if (token_id < 0 || (iree_host_size_t)token_id >= vocab_index->vocab_size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "token_id %d out of range", token_id);
  }
  const int32_t fallback_eos =
      vocab_index->eos_token >= 0 ? vocab_index->eos_token : 0;
  if (state->finished) {
    if (token_id == fallback_eos) return iree_ok_status();
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "grammar already finished");
  }

  // Pending zero-deadlock fallback token (works consistently even when
  // vocab_index->eos_token < 0 and fallback_token == 0).
  if (state->deadlock_fallback_pending &&
      token_id == state->deadlock_fallback_token) {
    state->finished = true;
    state->active_count = 0;
    state->deadlock_fallback_pending = false;
    return iree_ok_status();
  }

  // EOS transition.
  if (vocab_index->eos_token >= 0 && token_id == vocab_index->eos_token) {
    if (loom_serve_text_grammar_state_is_accepting(state) ||
        state->had_deadlock_fallback) {
      state->finished = true;
      state->active_count = 0;
      state->deadlock_fallback_pending = false;
      return iree_ok_status();
    }
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "EOS token not permitted in current grammar state");
  }

  // Structural control token transition (single dedicated token ID).
  if (vocab_index->token_flags[token_id] &
      LOOM_SERVE_TEXT_VOCAB_TOKEN_STRUCTURAL) {
    loom_grammar_stack_t* seeds = state->seed_stacks;
    uint32_t seed_count = 0;
    for (uint32_t i = 0; i < state->active_count; ++i) {
      const loom_grammar_stack_t* st = &state->active[i];
      if (st->depth == 0) continue;
      const loom_serve_text_grammar_elem_t elem =
          loom_stack_top_elem(state->program, st);
      bool matched = false;
      if (elem.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_SPECIAL_TOKEN &&
          loom_special_token_id(vocab_index, elem.value) == token_id) {
        matched = true;
      } else if (elem.kind == LOOM_SERVE_TEXT_GRAMMAR_ELEM_THINK_BODY &&
                 token_id == vocab_index->think_close_token &&
                 (st->sub_pos & 7u) == LOOM_SERVE_TEXT_UTF8_START) {
        matched = true;
      } else if (elem.kind ==
                     LOOM_SERVE_TEXT_GRAMMAR_ELEM_AUTO_TEXT_BEFORE_TOOL &&
                 token_id == vocab_index->tool_call_open_token &&
                 (st->sub_pos & 7u) == LOOM_SERVE_TEXT_UTF8_START) {
        matched = true;
      }
      if (matched && seed_count < LOOM_SERVE_TEXT_GRAMMAR_MAX_ACTIVE_STATES) {
        loom_grammar_stack_t next;
        loom_stack_copy(&next, st);
        const uint32_t top = next.frames[next.depth - 1];
        next.frames[next.depth - 1] =
            loom_frame_pack(loom_frame_alt(top), loom_frame_elem(top) + 1);
        next.sub_pos = 0;
        loom_stack_copy(&seeds[seed_count++], &next);
      }
    }
    state->active_count = 0;
    if (seed_count > 0) {
      loom_expand_stacks(state, seeds, seed_count, state->active,
                         &state->active_count);
    }
    if (state->active_count == 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "structural token %d rejected by grammar state", token_id);
    }
    state->deadlock_fallback_pending = false;
    return iree_ok_status();
  }

  // Ordinary token: advance byte-by-byte through decoded raw bytes.
  if (!(vocab_index->token_flags[token_id] &
        LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "special token %d not allowed in grammar state",
                            token_id);
  }
  const iree_const_byte_span_t bytes =
      loom_serve_text_vocab_index_token_bytes(vocab_index, token_id);
  if (bytes.data_length == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "empty token %d rejected", token_id);
  }

  loom_grammar_stack_t* cur = state->work_a;
  loom_grammar_stack_t* nxt = state->work_b;
  uint32_t cur_count = state->active_count;
  for (uint32_t i = 0; i < cur_count; ++i) {
    loom_stack_copy(&cur[i], &state->active[i]);
  }
  for (iree_host_size_t b = 0; b < bytes.data_length && cur_count > 0; ++b) {
    uint32_t nxt_count = 0;
    loom_advance_slice_byte(state, vocab_index, cur, cur_count, bytes.data[b],
                            nxt, &nxt_count, NULL);
    loom_grammar_stack_t* tmp = cur;
    cur = nxt;
    nxt = tmp;
    cur_count = nxt_count;
  }
  if (cur_count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "token %d rejected by grammar state", token_id);
  }
  state->active_count = cur_count;
  for (uint32_t i = 0; i < cur_count; ++i) {
    loom_stack_copy(&state->active[i], &cur[i]);
  }
  state->deadlock_fallback_pending = false;
  return iree_ok_status();
}

bool loom_serve_text_grammar_advance_byte(
    loom_serve_text_grammar_state_t* state, uint8_t byte) {
  if (!state || state->finished || state->active_count == 0) return false;
  uint32_t nxt_count = 0;
  loom_advance_slice_byte(state, NULL, state->active, state->active_count, byte,
                          state->work_a, &nxt_count, NULL);
  state->active_count = nxt_count;
  for (uint32_t i = 0; i < nxt_count; ++i) {
    loom_stack_copy(&state->active[i], &state->work_a[i]);
  }
  return nxt_count > 0;
}

iree_status_t loom_serve_text_grammar_matches_bytes(
    const loom_serve_text_grammar_program_t* program, iree_string_view_t text,
    iree_allocator_t host_allocator, bool* out_matches) {
  if (out_matches) *out_matches = false;
  if (!program || !out_matches) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "null grammar matches_bytes argument");
  }
  loom_serve_text_grammar_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_grammar_state_create(program, host_allocator, &state));
  bool ok = true;
  for (iree_host_size_t i = 0; i < text.size; ++i) {
    if (!loom_serve_text_grammar_advance_byte(state, (uint8_t)text.data[i])) {
      ok = false;
      break;
    }
  }
  *out_matches = ok && loom_serve_text_grammar_state_is_accepting(state);
  loom_serve_text_grammar_state_destroy(state);
  return iree_ok_status();
}
