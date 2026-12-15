// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/vocab_mask.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/byte_level_tables.h"
#include "iree/tokenizer/decoder/byte_level.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/model/bpe.h"
#include "iree/tokenizer/vocab/vocab_builder.h"

namespace {

std::string BytesToString(iree_const_byte_span_t span) {
  return std::string(reinterpret_cast<const char*>(span.data),
                     span.data_length);
}

// Encodes raw bytes to GPT-2 ByteLevel UTF-8 representation.
std::string EncodeByteLevel(const std::string& raw) {
  std::string out;
  for (unsigned char b : raw) {
    const iree_tokenizer_byte_level_utf8_t entry =
        iree_tokenizer_byte_level_utf8[b];
    out.append(reinterpret_cast<const char*>(entry.bytes), entry.length);
  }
  return out;
}

// Builds a ByteLevel BPE tokenizer from raw byte tokens + special/added tokens.
iree_tokenizer_t* BuildByteLevelTokenizer(
    const std::vector<std::string>& raw_tokens,
    const std::vector<std::pair<std::string, bool>>& added_tokens,
    int32_t eos_id) {
  iree_allocator_t allocator = iree_allocator_system();
  iree_tokenizer_vocab_builder_t* vb = nullptr;
  IREE_CHECK_OK(iree_tokenizer_vocab_builder_allocate(
      raw_tokens.size() + added_tokens.size(), allocator, &vb));
  for (const std::string& raw : raw_tokens) {
    std::string bl = EncodeByteLevel(raw);
    IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token(
        vb, iree_make_string_view(bl.data(), bl.size()), 0.0,
        IREE_TOKENIZER_TOKEN_ATTR_NONE));
  }
  for (const auto& entry : added_tokens) {
    iree_tokenizer_token_attr_t attrs =
        entry.second ? IREE_TOKENIZER_TOKEN_ATTR_SPECIAL
                     : IREE_TOKENIZER_TOKEN_ATTR_NONE;
    IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token(
        vb, iree_make_string_view(entry.first.data(), entry.first.size()), 0.0,
        attrs));
  }
  if (eos_id >= 0) {
    IREE_CHECK_OK(iree_tokenizer_vocab_builder_set_special_token(
        vb, IREE_TOKENIZER_SPECIAL_TOKEN_EOS, eos_id));
  }
  iree_tokenizer_vocab_t* vocab = nullptr;
  IREE_CHECK_OK(iree_tokenizer_vocab_builder_build(vb, &vocab));

  iree_tokenizer_model_t* model = nullptr;
  IREE_CHECK_OK(iree_tokenizer_bpe_model_allocate(
      vocab, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT, allocator, &model));
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_CHECK_OK(iree_tokenizer_decoder_byte_level_allocate(allocator, &decoder));

  iree_tokenizer_builder_t tb;
  iree_tokenizer_builder_initialize(allocator, &tb);
  iree_tokenizer_builder_set_vocab(&tb, vocab);
  iree_tokenizer_builder_set_model(&tb, model);
  iree_tokenizer_builder_set_decoder(&tb, decoder);
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_CHECK_OK(iree_tokenizer_builder_build(&tb, &tokenizer));
  iree_tokenizer_builder_deinitialize(&tb);
  return tokenizer;
}

TEST(VocabMaskTest, RejectsInvalidArguments) {
  iree_tokenizer_t* tok = BuildByteLevelTokenizer({"a"}, {{"<|im_end|>", true}}, 1);
  loom_serve_text_vocab_index_t* index = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_vocab_index_create(
                            nullptr, 2, 1, iree_allocator_system(), &index));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_vocab_index_create(
                            tok, 0, 1, iree_allocator_system(), &index));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_vocab_index_create(
                            tok, 2, 1, iree_allocator_system(), nullptr));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_vocab_index_create(
          tok, static_cast<iree_host_size_t>(INT32_MAX) + 1u, 1,
          iree_allocator_system(), &index));
  // Out-of-range eos_token >= vocab_size MUST be rejected.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_vocab_index_create(
                            tok, 2, 2, iree_allocator_system(), &index));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_vocab_index_create(
                            tok, 2, 100, iree_allocator_system(), &index));
  iree_tokenizer_free(tok);
}

TEST(VocabMaskTest, ByteLevelRawBytesAndSplitItalianUtf8) {
  // Raw byte tokens including space (' '->Ġ), newline ('\n'->Ċ),
  // split Italian 'à' (0xC3, 0xA0), merged Italian "città", quotes, backslash,
  // '<', NUL, and Qwen structural + special tokens.
  std::vector<std::string> raw_tokens = {
      " hello",                  // 0: leading space (Ġhello)
      "\n",                      // 1: newline (Ċ)
      std::string("\xC3", 1),    // 2: first byte of 'à' (0xC3 -> 'Ã')
      std::string("\xA0", 1),    // 3: second byte of 'à' (0xA0 -> 'ł')
      "citt\xC3\xA0",            // 4: complete Italian 'città'
      "\"",                      // 5: quote
      "\\",                      // 6: backslash
      "<",                       // 7: less-than
      "a < b",                   // 8: contains '<' but not </parameter>
      "</parameter>",            // 9: XML close tag
      "\",",                     // 10: closes JSON string then ','
      std::string("\x00", 1),    // 11: NUL byte
      "Milano",                  // 12: plain ASCII
      "è",                       // 13: complete 2-byte UTF-8
      "foo\"bar",                // 14: closes JSON string mid-token
  };
  // Added tokens: Qwen style (structural tokens may have special=false).
  std::vector<std::pair<std::string, bool>> added = {
      {"<|im_end|>", true},      // 15: EOS (special)
      {"<|endoftext|>", true},   // 16: other special
      {"<tool_call>", false},    // 17: structural (non-special added!)
      {"</tool_call>", false},   // 18: structural
      {"<think>", false},        // 19: structural
      {"</think>", false},       // 20: structural
  };
  iree_tokenizer_t* tok = BuildByteLevelTokenizer(raw_tokens, added, 15);
  loom_serve_text_vocab_index_t* idx = nullptr;
  IREE_ASSERT_OK(loom_serve_text_vocab_index_create(
      tok, /*vocab_size=*/24, /*eos_token=*/15, iree_allocator_system(), &idx));
  ASSERT_NE(idx, nullptr);

  // Check metadata & special token IDs.
  EXPECT_EQ(idx->vocab_size, 24u);
  EXPECT_EQ(idx->mask_words, 1u);
  EXPECT_EQ(idx->eos_token, 15);
  EXPECT_EQ(idx->tool_call_open_token, 17);
  EXPECT_EQ(idx->tool_call_close_token, 18);
  EXPECT_EQ(idx->think_open_token, 19);
  EXPECT_EQ(idx->think_close_token, 20);

  // Verify exact raw byte extraction (including split UTF-8 bytes 0xC3 and 0xA0!).
  EXPECT_EQ(BytesToString(loom_serve_text_vocab_index_token_bytes(idx, 0)),
            " hello");
  EXPECT_EQ(BytesToString(loom_serve_text_vocab_index_token_bytes(idx, 1)),
            "\n");
  ASSERT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 2).data_length, 1u);
  EXPECT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 2).data[0], 0xC3u);
  ASSERT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 3).data_length, 1u);
  EXPECT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 3).data[0], 0xA0u);
  EXPECT_EQ(BytesToString(loom_serve_text_vocab_index_token_bytes(idx, 4)),
            "citt\xC3\xA0");
  ASSERT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 11).data_length, 1u);
  EXPECT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 11).data[0], 0x00u);

  // Verify special & structural tokens excluded from ordinary byte trie.
  EXPECT_TRUE(idx->token_flags[0] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY);
  EXPECT_TRUE(idx->token_flags[2] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY);
  EXPECT_TRUE(idx->token_flags[3] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY);
  EXPECT_FALSE(idx->token_flags[15] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY);
  EXPECT_FALSE(idx->token_flags[16] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY);
  EXPECT_FALSE(idx->token_flags[17] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY);
  EXPECT_FALSE(idx->token_flags[18] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY);
  EXPECT_FALSE(idx->token_flags[19] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY);
  EXPECT_FALSE(idx->token_flags[20] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY);
  // Out-of-vocab padded slots (21..23) are marked special, never ordinary.
  for (int id = 21; id < 24; ++id) {
    EXPECT_FALSE(idx->token_flags[id] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY);
    EXPECT_TRUE(idx->token_flags[id] & LOOM_SERVE_TEXT_VOCAB_TOKEN_SPECIAL);
  }

  // Verify category bitmasks:
  // 1. mask_thinking: allows ordinary valid-start tokens + think_close (20);
  //    excludes EOS (15), other special (16), <tool_call> (17), </tool_call> (18),
  //    <think> (19), continuation-byte-start (3 = 0xA0), padded slots (21..23).
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_thinking, 0));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_thinking, 1));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_thinking, 2));   // 0xC3 lead (completable by 0xA0!)
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_thinking, 3));  // 0xA0 cont byte!
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_thinking, 4));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_thinking, 20));  // </think>
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_thinking, 15)); // EOS
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_thinking, 16)); // other special
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_thinking, 17)); // <tool_call>
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_thinking, 19)); // <think>

  // 2. mask_auto_text: allows ordinary valid-start + EOS (15) + <tool_call> (17);
  //    excludes </think> (20), </tool_call> (18), <think> (19), other special (16).
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_auto_text, 0));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_auto_text, 4));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_auto_text, 15));  // EOS
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_auto_text, 17));  // <tool_call>
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_auto_text, 16));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_auto_text, 18));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_auto_text, 19));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_auto_text, 20));

  // 3. mask_json_string_safe: complete valid UTF-8, no '"', '\\', or < 0x20.
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 0));   // " hello"
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 1));  // "\n" (< 0x20)
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 2));  // 0xC3 incomplete
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 3));  // 0xA0 cont
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 4));   // "città"
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 5));  // '"'
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 6));  // '\\'
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 7));   // '<' OK in JSON!
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 11)); // NUL
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 12));  // "Milano"
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 13));  // "è"
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 14)); // contains '"'

  // 4. mask_xml_string_safe: complete valid UTF-8, no '<' and no '\0'.
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_safe, 0));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_safe, 1));   // '\n' OK in XML!
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_safe, 2));  // incomplete UTF-8
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_safe, 4));   // "città"
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_safe, 5));   // '"' OK in XML!
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_safe, 6));   // '\\' OK in XML!
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_safe, 7));  // '<'
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_safe, 8));  // "a < b"
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_safe, 9));  // "</parameter>"
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_safe, 11)); // '\0'
  // Meanwhile mask_xml_string_stay ALLOWS '<' and "a < b" and 0xC3 lead,
  // while forbidding "</parameter>" and NUL!
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_stay, 2));   // 0xC3 lead
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_stay, 7));   // '<'
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_stay, 8));   // "a < b"
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_stay, 9));  // closes </parameter>!
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_stay, 11)); // '\0'

  // Verify compressed radix trie lookups (exact & prefix).
  uint32_t node = 0;
  const uint8_t c3 = 0xC3u;
  EXPECT_TRUE(loom_serve_text_vocab_trie_find_exact(
      &idx->trie, iree_make_const_byte_span(&c3, 1), &node));
  EXPECT_EQ(idx->trie.nodes[node].token_count, 1u);
  EXPECT_EQ(idx->trie.token_ids[idx->trie.nodes[node].token_begin], 2u);

  const std::string citta = "citt\xC3\xA0";
  EXPECT_TRUE(loom_serve_text_vocab_trie_find_exact(
      &idx->trie, iree_make_const_byte_span(citta.data(), citta.size()), &node));
  EXPECT_EQ(idx->trie.token_ids[idx->trie.nodes[node].token_begin], 4u);

  // Prefix lookup ending mid-compressed-label ("citt" is prefix of "città").
  uint32_t matched = 0;
  EXPECT_TRUE(loom_serve_text_vocab_trie_find_prefix(
      &idx->trie, iree_make_const_byte_span("citt", 4), &node, &matched));
  EXPECT_EQ(matched, 4u);
  EXPECT_EQ(idx->trie.nodes[node].label_length, 6u);

  // Check JSON closing suffix trie contains suffix "," for token 10 ("\",")
  // and suffix "bar" for token 14 ("foo\"bar") and empty suffix for token 5 ("\"").
  EXPECT_TRUE(loom_serve_text_vocab_trie_find_exact(
      &idx->json_close_suffix_trie, iree_make_const_byte_span(",", 1), &node));
  EXPECT_EQ(idx->json_close_suffix_trie.token_ids
                [idx->json_close_suffix_trie.nodes[node].token_begin],
            10u);
  EXPECT_TRUE(loom_serve_text_vocab_trie_find_exact(
      &idx->json_close_suffix_trie, iree_make_const_byte_span("bar", 3), &node));
  EXPECT_EQ(idx->json_close_suffix_trie.token_ids
                [idx->json_close_suffix_trie.nodes[node].token_begin],
            14u);
  EXPECT_GE(idx->json_close_suffix_trie.nodes[0].token_count, 1u);

  // Check XML closing suffix trie has token 9 ("</parameter>") at root (empty suffix).
  ASSERT_GE(idx->xml_close_suffix_trie.node_count, 1u);
  EXPECT_EQ(idx->xml_close_suffix_trie.nodes[0].token_count, 1u);
  EXPECT_EQ(idx->xml_close_suffix_trie.token_ids[0], 9u);

  loom_serve_text_vocab_index_destroy(idx);
  iree_tokenizer_free(tok);
}

TEST(VocabMaskTest, ByteFallbackTokenizerExtractsRawBytes) {
  const char* hf_json = R"({
    "added_tokens": [
      {"id": 4, "content": "<|im_end|>", "single_word": false, "lstrip": false,
       "rstrip": false, "normalized": false, "special": true}
    ],
    "decoder": {"type": "ByteFallback"},
    "model": {
      "type": "BPE",
      "vocab": {"hello": 0, "<0xC3>": 1, "<0xA0>": 2, "<0x20>": 3, "<|im_end|>": 4},
      "merges": []
    }
  })";
  iree_tokenizer_t* tok = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(hf_json), iree_allocator_system(), &tok));
  loom_serve_text_vocab_index_t* idx = nullptr;
  IREE_ASSERT_OK(loom_serve_text_vocab_index_create(
      tok, 5, 4, iree_allocator_system(), &idx));
  ASSERT_NE(idx, nullptr);

  EXPECT_EQ(BytesToString(loom_serve_text_vocab_index_token_bytes(idx, 0)),
            "hello");
  ASSERT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 1).data_length, 1u);
  EXPECT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 1).data[0], 0xC3u);
  ASSERT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 2).data_length, 1u);
  EXPECT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 2).data[0], 0xA0u);
  ASSERT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 3).data_length, 1u);
  EXPECT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 3).data[0], 0x20u);

  loom_serve_text_vocab_index_destroy(idx);
  iree_tokenizer_free(tok);
}

TEST(VocabMaskTest, InvalidUtf8RawBytesPreservedButExcludedFromUtf8Masks) {
  std::vector<std::string> raw_tokens = {
      "ok",
      std::string("\xFF", 1),        // 1: invalid UTF-8 byte 0xFF
      std::string("\xC0\xAF", 2),    // 2: overlong UTF-8 encoding of '/'
  };
  iree_tokenizer_t* tok =
      BuildByteLevelTokenizer(raw_tokens, {{"<|im_end|>", true}}, 3);
  loom_serve_text_vocab_index_t* idx = nullptr;
  IREE_ASSERT_OK(loom_serve_text_vocab_index_create(
      tok, 4, 3, iree_allocator_system(), &idx));

  // Exact raw bytes are preserved in the table and byte trie.
  ASSERT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 1).data_length, 1u);
  EXPECT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 1).data[0], 0xFFu);
  ASSERT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 2).data_length, 2u);
  EXPECT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 2).data[0], 0xC0u);
  EXPECT_EQ(loom_serve_text_vocab_index_token_bytes(idx, 2).data[1], 0xAFu);

  // Invalid UTF-8 bytes are excluded from all UTF-8 text/string category masks.
  for (int32_t bad : {1, 2}) {
    EXPECT_TRUE(idx->token_flags[bad] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY);
    EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_thinking, bad));
    EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_auto_text, bad));
    EXPECT_FALSE(
        loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, bad));
    EXPECT_FALSE(
        loom_serve_text_vocab_mask_test(idx->mask_json_string_stay, bad));
    EXPECT_FALSE(
        loom_serve_text_vocab_mask_test(idx->mask_xml_string_safe, bad));
    EXPECT_FALSE(
        loom_serve_text_vocab_mask_test(idx->mask_xml_string_stay, bad));
  }
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_thinking, 0));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_json_string_safe, 0));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_xml_string_safe, 0));

  loom_serve_text_vocab_index_destroy(idx);
  iree_tokenizer_free(tok);
}

TEST(VocabMaskTest, ExactFiveBitHexCompletabilityAndNoXmlCloseJsonMask) {
  // Vocab whose only hex-starting token is "00!" (2 hex digits followed by '!'):
  // completes 0, 1, or 2 remaining hex digits (0b00111 = 0x07), NOT 3 or 4!
  std::vector<std::string> raw_tokens = {
      "00!",                // 0: 2 hex digits + '!' (completes need=1 or 2, NOT 3 or 4!)
      "\\u0",               // 1: leaves 3 hex digits remaining (NOT completable!)
      "\\u00",              // 2: leaves 2 hex digits remaining (completable by "00!"!)
      "x < y",              // 3: '<' allowed in XML-embedded JSON string (non-hex start!)
      "</parameter>",       // 4: forbidden in XML-embedded JSON string
      "\\u003c/parameter>", // 5: escaped '<' allowed in XML-embedded JSON string
      "\\uD800",            // 6: lone high surrogate (uncompletable without low)
  };
  iree_tokenizer_t* tok =
      BuildByteLevelTokenizer(raw_tokens, {{"<|im_end|>", true}}, 7);
  loom_serve_text_vocab_index_t* idx = nullptr;
  IREE_ASSERT_OK(loom_serve_text_vocab_index_create(
      tok, 8, 7, iree_allocator_system(), &idx));

  // Bits 0, 1, 2 set (0b00111 = 0x07), bits 3 and 4 clear!
  EXPECT_EQ(idx->json_hex_completable, 0x07u);
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_json_string_stay, 1));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_json_string_stay, 2));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(idx->mask_json_string_stay, 6));

  // Standard JSON allows literal "</parameter>", XML-embedded JSON forbids it!
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(idx->mask_json_string_stay, 4));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(
      idx->mask_json_string_stay_no_xml_close, 4));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(
      idx->mask_json_string_stay_no_xml_close, 3));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(
      idx->mask_json_string_stay_no_xml_close, 5));

  loom_serve_text_vocab_index_destroy(idx);
  iree_tokenizer_free(tok);
}

TEST(VocabMaskTest, Scale248KVocabIndexBuildAndLookupPerformance) {
  // Build a realistic 248,077-token ByteLevel BPE vocabulary (all 256 raw bytes
  // plus diverse ASCII/JSON/XML/Italian multi-byte tokens + Qwen specials).
  constexpr size_t kVocabSize = 248077;
  iree_allocator_t allocator = iree_allocator_system();
  iree_tokenizer_vocab_builder_t* vb = nullptr;
  IREE_ASSERT_OK(
      iree_tokenizer_vocab_builder_allocate(kVocabSize, allocator, &vb));

  // 0..255: all 256 single-byte ByteLevel tokens.
  for (int b = 0; b < 256; ++b) {
    std::string raw(1, static_cast<char>(b));
    std::string bl = EncodeByteLevel(raw);
    IREE_ASSERT_OK(iree_tokenizer_vocab_builder_add_token(
        vb, iree_make_string_view(bl.data(), bl.size()), 0.0,
        IREE_TOKENIZER_TOKEN_ATTR_NONE));
  }
  // 256..248057: realistic multi-byte tokens (2..12 bytes).
  const char* prefixes[] = {" ", "\n", "\"", "{", "}", "[", "]", ",", ":",
                            "<", "</", "a", "e", "i", "o", "citt", "Mil",
                            "fun", "par", "true", "null", "123"};
  for (size_t id = 256; id < 248058; ++id) {
    std::string raw = prefixes[id % (sizeof(prefixes) / sizeof(prefixes[0]))];
    char buf[16];
    int n = snprintf(buf, sizeof(buf), "%zu", id);
    raw.append(buf, static_cast<size_t>(n));
    if ((id & 63) == 0) raw.append("\"");
    if ((id & 255) == 1) raw.append("\xC3\xA0");
    std::string bl = EncodeByteLevel(raw);
    IREE_ASSERT_OK(iree_tokenizer_vocab_builder_add_token(
        vb, iree_make_string_view(bl.data(), bl.size()), 0.0,
        IREE_TOKENIZER_TOKEN_ATTR_NONE));
  }
  // 248058..248076: Qwen-style control/special tokens.
  auto add_tok = [&](const char* text, bool special) {
    IREE_ASSERT_OK(iree_tokenizer_vocab_builder_add_token(
        vb, iree_make_cstring_view(text), 0.0,
        special ? IREE_TOKENIZER_TOKEN_ATTR_SPECIAL
                : IREE_TOKENIZER_TOKEN_ATTR_NONE));
  };
  add_tok("<tool_call>", false);   // 248058
  add_tok("</tool_call>", false);  // 248059
  for (size_t id = 248060; id < 248068; ++id) {
    std::string sp = "<|sp_" + std::to_string(id) + "|>";
    add_tok(sp.c_str(), true);
  }
  add_tok("<think>", false);       // 248068
  add_tok("</think>", false);      // 248069
  for (size_t id = 248070; id < 248076; ++id) {
    std::string sp = "<|sp_" + std::to_string(id) + "|>";
    add_tok(sp.c_str(), true);
  }
  add_tok("<|im_end|>", true);     // 248076
  IREE_ASSERT_OK(iree_tokenizer_vocab_builder_set_special_token(
      vb, IREE_TOKENIZER_SPECIAL_TOKEN_EOS, 248076));

  iree_tokenizer_vocab_t* vocab = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_vocab_builder_build(vb, &vocab));
  iree_tokenizer_model_t* model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
      vocab, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT, allocator, &model));
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(
      iree_tokenizer_decoder_byte_level_allocate(allocator, &decoder));
  iree_tokenizer_builder_t tb;
  iree_tokenizer_builder_initialize(allocator, &tb);
  iree_tokenizer_builder_set_vocab(&tb, vocab);
  iree_tokenizer_builder_set_model(&tb, model);
  iree_tokenizer_builder_set_decoder(&tb, decoder);
  iree_tokenizer_t* tok = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_builder_build(&tb, &tok));
  iree_tokenizer_builder_deinitialize(&tb);

  const auto t0 = std::chrono::steady_clock::now();
  loom_serve_text_vocab_index_t* idx = nullptr;
  IREE_ASSERT_OK(loom_serve_text_vocab_index_create(
      tok, kVocabSize, 248076, allocator, &idx));
  const auto t1 = std::chrono::steady_clock::now();
  const double build_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  fprintf(stderr,
          "[PERF] vocab_index_create(248077): %.2f ms, trie nodes=%u edges=%u\n",
          build_ms, idx->trie.node_count, idx->trie.edge_count);

  EXPECT_EQ(idx->vocab_size, kVocabSize);
  EXPECT_EQ(idx->mask_words, (kVocabSize + 31) / 32);
  EXPECT_EQ(idx->eos_token, 248076);
  EXPECT_EQ(idx->tool_call_open_token, 248058);
  EXPECT_EQ(idx->tool_call_close_token, 248059);
  EXPECT_EQ(idx->think_open_token, 248068);
  EXPECT_EQ(idx->think_close_token, 248069);
  EXPECT_EQ(idx->utf8_completable_json, 0xFFu);
  EXPECT_EQ(idx->utf8_completable_xml, 0xFFu);
  EXPECT_EQ(idx->utf8_completable_text, 0xFFu);
  EXPECT_TRUE(idx->json_escape_completable);
  EXPECT_EQ(idx->json_hex_completable, 0x1Fu);
  EXPECT_EQ(idx->json_esc_completable,
            (1u << LOOM_SERVE_TEXT_JSON_ESC_STATE_COUNT) - 1u);

  loom_serve_text_vocab_index_destroy(idx);
  iree_tokenizer_free(tok);
}

}  // namespace
