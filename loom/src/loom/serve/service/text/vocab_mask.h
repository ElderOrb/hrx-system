// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_VOCAB_MASK_H_
#define LOOM_SERVE_SERVICE_TEXT_VOCAB_MASK_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/tokenizer/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// RFC 3629 UTF-8 Byte-Level DFA
//===----------------------------------------------------------------------===//

typedef enum loom_serve_text_utf8_state_e {
  LOOM_SERVE_TEXT_UTF8_START = 0,
  LOOM_SERVE_TEXT_UTF8_CONT_1 = 1,   // Expect 1 byte in [0x80..0xBF] -> START.
  LOOM_SERVE_TEXT_UTF8_E0_CONT = 2,  // Expect 1 byte in [0xA0..0xBF] -> CONT_1.
  LOOM_SERVE_TEXT_UTF8_ED_CONT = 3,  // Expect 1 byte in [0x80..0x9F] -> CONT_1.
  LOOM_SERVE_TEXT_UTF8_CONT_2 = 4,   // Expect 1 byte in [0x80..0xBF] -> CONT_1.
  LOOM_SERVE_TEXT_UTF8_F0_CONT = 5,  // Expect 1 byte in [0x90..0xBF] -> CONT_2.
  LOOM_SERVE_TEXT_UTF8_F4_CONT = 6,  // Expect 1 byte in [0x80..0x8F] -> CONT_2.
  LOOM_SERVE_TEXT_UTF8_CONT_3 = 7,   // Expect 1 byte in [0x80..0xBF] -> CONT_2.
  LOOM_SERVE_TEXT_UTF8_STATE_COUNT = 8,
  LOOM_SERVE_TEXT_UTF8_INVALID = 8,
} loom_serve_text_utf8_state_t;

// Advances the exact RFC 3629 UTF-8 byte DFA by one raw byte.
// Returns LOOM_SERVE_TEXT_UTF8_INVALID if |byte| cannot validly continue
// |state|.
static inline uint8_t loom_serve_text_utf8_step(uint8_t state, uint8_t byte) {
  switch (state) {
    case LOOM_SERVE_TEXT_UTF8_START:
      if (byte < 0x80u) return LOOM_SERVE_TEXT_UTF8_START;
      if (byte >= 0xC2u && byte <= 0xDFu) return LOOM_SERVE_TEXT_UTF8_CONT_1;
      if (byte == 0xE0u) return LOOM_SERVE_TEXT_UTF8_E0_CONT;
      if ((byte >= 0xE1u && byte <= 0xECu) ||
          (byte >= 0xEEu && byte <= 0xEFu)) {
        return LOOM_SERVE_TEXT_UTF8_CONT_2;
      }
      if (byte == 0xEDu) return LOOM_SERVE_TEXT_UTF8_ED_CONT;
      if (byte == 0xF0u) return LOOM_SERVE_TEXT_UTF8_F0_CONT;
      if (byte >= 0xF1u && byte <= 0xF3u) return LOOM_SERVE_TEXT_UTF8_CONT_3;
      if (byte == 0xF4u) return LOOM_SERVE_TEXT_UTF8_F4_CONT;
      return LOOM_SERVE_TEXT_UTF8_INVALID;
    case LOOM_SERVE_TEXT_UTF8_CONT_1:
      return (byte >= 0x80u && byte <= 0xBFu) ? LOOM_SERVE_TEXT_UTF8_START
                                              : LOOM_SERVE_TEXT_UTF8_INVALID;
    case LOOM_SERVE_TEXT_UTF8_E0_CONT:
      return (byte >= 0xA0u && byte <= 0xBFu) ? LOOM_SERVE_TEXT_UTF8_CONT_1
                                              : LOOM_SERVE_TEXT_UTF8_INVALID;
    case LOOM_SERVE_TEXT_UTF8_ED_CONT:
      return (byte >= 0x80u && byte <= 0x9Fu) ? LOOM_SERVE_TEXT_UTF8_CONT_1
                                              : LOOM_SERVE_TEXT_UTF8_INVALID;
    case LOOM_SERVE_TEXT_UTF8_CONT_2:
      return (byte >= 0x80u && byte <= 0xBFu) ? LOOM_SERVE_TEXT_UTF8_CONT_1
                                              : LOOM_SERVE_TEXT_UTF8_INVALID;
    case LOOM_SERVE_TEXT_UTF8_F0_CONT:
      return (byte >= 0x90u && byte <= 0xBFu) ? LOOM_SERVE_TEXT_UTF8_CONT_2
                                              : LOOM_SERVE_TEXT_UTF8_INVALID;
    case LOOM_SERVE_TEXT_UTF8_F4_CONT:
      return (byte >= 0x80u && byte <= 0x8Fu) ? LOOM_SERVE_TEXT_UTF8_CONT_2
                                              : LOOM_SERVE_TEXT_UTF8_INVALID;
    case LOOM_SERVE_TEXT_UTF8_CONT_3:
      return (byte >= 0x80u && byte <= 0xBFu) ? LOOM_SERVE_TEXT_UTF8_CONT_2
                                              : LOOM_SERVE_TEXT_UTF8_INVALID;
    default:
      return LOOM_SERVE_TEXT_UTF8_INVALID;
  }
}

//===----------------------------------------------------------------------===//
// RFC 8259 JSON Escape & UTF-16 Surrogate-Pair Byte-Level DFA
//===----------------------------------------------------------------------===//

// Escape sub-states inside JSON_STRING_BODY (states 0..12 fit in 4 bits).
typedef enum loom_serve_text_json_esc_state_e {
  LOOM_SERVE_TEXT_JSON_ESC_NONE = 0,       // Normal string content.
  LOOM_SERVE_TEXT_JSON_ESC_SLASH = 1,      // After '\'.
  LOOM_SERVE_TEXT_JSON_ESC_U0 = 2,         // After "\u" (expect 1st hex).
  LOOM_SERVE_TEXT_JSON_ESC_U1 = 3,         // Non-Dxxx BMP (expect 3 hex).
  LOOM_SERVE_TEXT_JSON_ESC_U2 = 4,         // Expect 2 hex.
  LOOM_SERVE_TEXT_JSON_ESC_U3 = 5,         // Expect 1 hex -> NONE.
  LOOM_SERVE_TEXT_JSON_ESC_UD = 6,         // After "\u[dD]" (0-7 BMP, 8-B hi).
  LOOM_SERVE_TEXT_JSON_ESC_HI2 = 7,        // High surrogate (expect 2 hex).
  LOOM_SERVE_TEXT_JSON_ESC_HI3 = 8,        // High surrogate (expect 1 hex).
  LOOM_SERVE_TEXT_JSON_ESC_SURR_BS = 9,    // Expect '\' starting low surrogate.
  LOOM_SERVE_TEXT_JSON_ESC_SURR_U = 10,    // Expect 'u'.
  LOOM_SERVE_TEXT_JSON_ESC_SURR_D = 11,    // Expect 'd' or 'D'.
  LOOM_SERVE_TEXT_JSON_ESC_SURR_LO = 12,   // Expect [c-fC-F] -> U2.
  LOOM_SERVE_TEXT_JSON_ESC_STATE_COUNT = 13,
  LOOM_SERVE_TEXT_JSON_ESC_INVALID = 13,
} loom_serve_text_json_esc_state_t;

static inline bool loom_serve_text_is_hex_digit(uint8_t b) {
  return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') ||
         (b >= 'A' && b <= 'F');
}

// Advances the JSON escape DFA from |esc| (>= 1) on |byte|.
// Returns LOOM_SERVE_TEXT_JSON_ESC_INVALID on illegal escape or lone surrogate.
static inline uint8_t loom_serve_text_json_esc_step(uint8_t esc, uint8_t byte) {
  switch (esc) {
    case LOOM_SERVE_TEXT_JSON_ESC_SLASH:
      if (byte == 'u') return LOOM_SERVE_TEXT_JSON_ESC_U0;
      if (byte == '"' || byte == '\\' || byte == '/' || byte == 'b' ||
          byte == 'f' || byte == 'n' || byte == 'r' || byte == 't') {
        return LOOM_SERVE_TEXT_JSON_ESC_NONE;
      }
      return LOOM_SERVE_TEXT_JSON_ESC_INVALID;
    case LOOM_SERVE_TEXT_JSON_ESC_U0:
      if (byte == 'd' || byte == 'D') return LOOM_SERVE_TEXT_JSON_ESC_UD;
      return loom_serve_text_is_hex_digit(byte)
                 ? LOOM_SERVE_TEXT_JSON_ESC_U1
                 : LOOM_SERVE_TEXT_JSON_ESC_INVALID;
    case LOOM_SERVE_TEXT_JSON_ESC_U1:
      return loom_serve_text_is_hex_digit(byte)
                 ? LOOM_SERVE_TEXT_JSON_ESC_U2
                 : LOOM_SERVE_TEXT_JSON_ESC_INVALID;
    case LOOM_SERVE_TEXT_JSON_ESC_U2:
      return loom_serve_text_is_hex_digit(byte)
                 ? LOOM_SERVE_TEXT_JSON_ESC_U3
                 : LOOM_SERVE_TEXT_JSON_ESC_INVALID;
    case LOOM_SERVE_TEXT_JSON_ESC_U3:
      return loom_serve_text_is_hex_digit(byte)
                 ? LOOM_SERVE_TEXT_JSON_ESC_NONE
                 : LOOM_SERVE_TEXT_JSON_ESC_INVALID;
    case LOOM_SERVE_TEXT_JSON_ESC_UD:
      if (byte >= '0' && byte <= '7') return LOOM_SERVE_TEXT_JSON_ESC_U2;
      if (byte == '8' || byte == '9' || byte == 'a' || byte == 'A' ||
          byte == 'b' || byte == 'B') {
        return LOOM_SERVE_TEXT_JSON_ESC_HI2;
      }
      return LOOM_SERVE_TEXT_JSON_ESC_INVALID;
    case LOOM_SERVE_TEXT_JSON_ESC_HI2:
      return loom_serve_text_is_hex_digit(byte)
                 ? LOOM_SERVE_TEXT_JSON_ESC_HI3
                 : LOOM_SERVE_TEXT_JSON_ESC_INVALID;
    case LOOM_SERVE_TEXT_JSON_ESC_HI3:
      return loom_serve_text_is_hex_digit(byte)
                 ? LOOM_SERVE_TEXT_JSON_ESC_SURR_BS
                 : LOOM_SERVE_TEXT_JSON_ESC_INVALID;
    case LOOM_SERVE_TEXT_JSON_ESC_SURR_BS:
      return (byte == '\\') ? LOOM_SERVE_TEXT_JSON_ESC_SURR_U
                            : LOOM_SERVE_TEXT_JSON_ESC_INVALID;
    case LOOM_SERVE_TEXT_JSON_ESC_SURR_U:
      return (byte == 'u') ? LOOM_SERVE_TEXT_JSON_ESC_SURR_D
                           : LOOM_SERVE_TEXT_JSON_ESC_INVALID;
    case LOOM_SERVE_TEXT_JSON_ESC_SURR_D:
      return (byte == 'd' || byte == 'D') ? LOOM_SERVE_TEXT_JSON_ESC_SURR_LO
                                          : LOOM_SERVE_TEXT_JSON_ESC_INVALID;
    case LOOM_SERVE_TEXT_JSON_ESC_SURR_LO:
      return ((byte >= 'c' && byte <= 'f') || (byte >= 'C' && byte <= 'F'))
                 ? LOOM_SERVE_TEXT_JSON_ESC_U2
                 : LOOM_SERVE_TEXT_JSON_ESC_INVALID;
    default:
      return LOOM_SERVE_TEXT_JSON_ESC_INVALID;
  }
}

//===----------------------------------------------------------------------===//
// Token Classification Flags
//===----------------------------------------------------------------------===//

enum loom_serve_text_vocab_token_flag_bits_e {
  LOOM_SERVE_TEXT_VOCAB_TOKEN_NONE = 0u,
  // Non-special, non-structural, non-empty token included in the byte trie.
  LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY = 1u << 0,
  // Special, control, unused, out-of-range, or EOS token.
  LOOM_SERVE_TEXT_VOCAB_TOKEN_SPECIAL = 1u << 1,
  // Structural control token (<tool_call>, </tool_call>, <think>, </think>).
  LOOM_SERVE_TEXT_VOCAB_TOKEN_STRUCTURAL = 1u << 2,
  // Ordinary token whose raw bytes are complete valid RFC 3629 UTF-8.
  LOOM_SERVE_TEXT_VOCAB_TOKEN_VALID_UTF8 = 1u << 3,
  // Ordinary token that is complete valid UTF-8 with no '"', '\\', or < 0x20.
  LOOM_SERVE_TEXT_VOCAB_TOKEN_JSON_STRING_SAFE = 1u << 4,
  // Ordinary token that is complete valid UTF-8 with no '<' and no '\0'.
  LOOM_SERVE_TEXT_VOCAB_TOKEN_XML_STRING_SAFE = 1u << 5,
};
typedef uint8_t loom_serve_text_vocab_token_flags_t;

//===----------------------------------------------------------------------===//
// Compressed Radix Byte Trie
//===----------------------------------------------------------------------===//

typedef struct loom_serve_text_vocab_trie_node_t {
  // Byte offset into trie->label_bytes (0 for root).
  uint32_t label_offset;
  // Compressed byte label length (0 for root; >= 1 for non-root nodes).
  uint16_t label_length;
  // Number of outgoing edges (0..256), sorted by edge.byte ascending.
  uint16_t edge_count;
  // First edge index into trie->edges[].
  uint32_t edge_begin;
  // First token index into trie->token_ids[].
  uint32_t token_begin;
  // Number of tokens terminating at this exact byte sequence.
  uint32_t token_count;
} loom_serve_text_vocab_trie_node_t;

typedef struct loom_serve_text_vocab_trie_edge_t {
  uint8_t byte;
  uint8_t reserved[3];
  uint32_t child_node;
} loom_serve_text_vocab_trie_edge_t;

typedef struct loom_serve_text_vocab_trie_t {
  uint32_t node_count;
  uint32_t edge_count;
  uint32_t token_id_count;
  loom_serve_text_vocab_trie_node_t* nodes;
  loom_serve_text_vocab_trie_edge_t* edges;
  uint32_t* token_ids;
  // Borrowed byte slab storing node labels.
  const uint8_t* label_bytes;
} loom_serve_text_vocab_trie_t;

//===----------------------------------------------------------------------===//
// Model-Wide Immutable Vocabulary Index
//===----------------------------------------------------------------------===//

// Immutable model-wide byte-level vocabulary index, thread-safe for concurrent
// reads once built. Built lazily on the first constrained request.
typedef struct loom_serve_text_vocab_index_t {
  iree_allocator_t host_allocator;
  iree_host_size_t vocab_size;
  iree_host_size_t mask_words;

  // Special / structural control token IDs (-1 if absent or >= vocab_size).
  int32_t eos_token;
  int32_t tool_call_open_token;
  int32_t tool_call_close_token;
  int32_t think_open_token;
  int32_t think_close_token;

  // Per-token raw decoded byte table (offsets length = vocab_size + 1).
  uint32_t* token_byte_offsets;
  uint8_t* token_bytes;
  uint32_t token_bytes_size;
  uint8_t* token_flags;

  // Main compressed radix trie over all ordinary non-empty tokens.
  loom_serve_text_vocab_trie_t trie;

  // Fast-path closing-suffix tries (labels point into token_bytes):
  // - Suffixes after the first unescaped '"' for tokens validly closing a JSON
  //   string from (utf8=0, esc=0).
  loom_serve_text_vocab_trie_t json_close_suffix_trie;
  // - Same as json_close_suffix_trie, excluding tokens containing literal
  //   "</parameter>" before the closing '"' (for JSON embedded in Qwen XML).
  loom_serve_text_vocab_trie_t json_close_suffix_no_xml_close_trie;
  // - Suffixes after the first "</parameter>" for tokens validly closing an XML
  //   string parameter from (utf8=0, kmp=0).
  loom_serve_text_vocab_trie_t xml_close_suffix_trie;
  // - Suffixes after "</think>" (populated when think_close_token < 0).
  loom_serve_text_vocab_trie_t think_close_suffix_trie;
  // - Suffixes after "<tool_call>" (populated when tool_call_open_token < 0).
  loom_serve_text_vocab_trie_t tool_open_suffix_trie;

  // Precomputed category bitmasks (each mask_words uint32_t entries):
  // - All valid-start ordinary tokens (excluding completing </think> when
  //   think_close_token >= 0) + think_close_token (if present); excludes EOS
  //   and other special/structural tokens.
  uint32_t* mask_thinking;
  // - All valid-start ordinary tokens (excluding completing <tool_call> when
  //   tool_call_open_token >= 0) + eos_token + tool_call_open_token; excludes
  //   other special/structural tokens.
  uint32_t* mask_auto_text;
  // - Exact category mask: ordinary tokens that are complete valid UTF-8 with
  //   no '"', '\\', or byte < 0x20.
  uint32_t* mask_json_string_safe;
  // - Fast-path superset of mask_json_string_safe: ordinary tokens that stay
  //   inside JSON string from (utf8=0, esc=0) with valid RFC 8259 escapes and
  //   completable UTF-8.
  uint32_t* mask_json_string_stay;
  // - Subset of mask_json_string_stay forbidding literal "</parameter>" (for
  //   JSON embedded inside Qwen XML <parameter=...> values).
  uint32_t* mask_json_string_stay_no_xml_close;
  // - Exact category mask: ordinary tokens that are complete valid UTF-8 with
  //   no '<' and no '\0'.
  uint32_t* mask_xml_string_safe;
  // - Fast-path superset of mask_xml_string_safe: ordinary tokens that stay
  //   inside XML string from (utf8=0, kmp=0) without NUL or completing
  //   "</parameter>", with completable UTF-8.
  uint32_t* mask_xml_string_stay;

  // Bitmasks indicating which UTF-8 continuation states (bits 0..7) can be
  // completed back to START within this vocabulary.
  uint8_t utf8_completable_json;
  uint8_t utf8_completable_xml;
  uint8_t utf8_completable_text;
  // Whether this vocabulary can complete JSON escapes ('\' followed by escape
  // char, 5-bit mask for 0..4 remaining hex digits, and full 13-bit escape DFA
  // state completability mask).
  bool json_escape_completable;
  uint8_t json_hex_completable;
  uint16_t json_esc_completable;
} loom_serve_text_vocab_index_t;

// Builds the model-wide vocabulary index from |tokenizer|.
// |vocab_size| specifies the model's output logit vocabulary size (must be
// >= 1; tokens beyond iree_tokenizer_vocab_capacity are marked SPECIAL).
// |eos_token| is the model's EOS token ID (or -1 to fall back to the
// tokenizer's EOS / "<|im_end|>").
iree_status_t loom_serve_text_vocab_index_create(
    const iree_tokenizer_t* tokenizer, iree_host_size_t vocab_size,
    int32_t eos_token, iree_allocator_t host_allocator,
    loom_serve_text_vocab_index_t** out_index);

// Destroys |index| (safe to call with NULL).
void loom_serve_text_vocab_index_destroy(loom_serve_text_vocab_index_t* index);

// Returns the decoded raw byte span for |token_id|, or empty if out of range.
static inline iree_const_byte_span_t loom_serve_text_vocab_index_token_bytes(
    const loom_serve_text_vocab_index_t* index, int32_t token_id) {
  if (!index || token_id < 0 || (iree_host_size_t)token_id >= index->vocab_size) {
    return iree_const_byte_span_empty();
  }
  const uint32_t begin = index->token_byte_offsets[token_id];
  const uint32_t end = index->token_byte_offsets[token_id + 1];
  return iree_make_const_byte_span(index->token_bytes + begin, end - begin);
}

// Tests whether bit |token_id| is set in |mask|.
static inline bool loom_serve_text_vocab_mask_test(const uint32_t* mask,
                                                   int32_t token_id) {
  if (token_id < 0) return false;
  return (mask[(uint32_t)token_id >> 5] & (1u << ((uint32_t)token_id & 31u))) !=
         0u;
}

// Sets bit |token_id| in |mask| (bounds-checked against |vocab_size|).
static inline void loom_serve_text_vocab_mask_set(uint32_t* mask,
                                                  iree_host_size_t vocab_size,
                                                  int32_t token_id) {
  if (token_id < 0 || (iree_host_size_t)token_id >= vocab_size) return;
  mask[(uint32_t)token_id >> 5] |= (1u << ((uint32_t)token_id & 31u));
}

// Finds the exact node matching |bytes| in |trie|. Returns true if found.
bool loom_serve_text_vocab_trie_find_exact(
    const loom_serve_text_vocab_trie_t* trie, iree_const_byte_span_t bytes,
    uint32_t* out_node_index);

// Finds the shallowest node in |trie| whose path covers |prefix|.
// |out_matched_in_node| receives how many bytes of |node->label| were consumed
// by the tail of |prefix| (so remaining bytes of that node's label start at
// |*out_matched_in_node|). Returns false if no token in |trie| starts with
// |prefix|.
bool loom_serve_text_vocab_trie_find_prefix(
    const loom_serve_text_vocab_trie_t* trie, iree_const_byte_span_t prefix,
    uint32_t* out_node_index, uint32_t* out_matched_in_node);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_VOCAB_MASK_H_
