// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/grammar.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/byte_level_tables.h"
#include "iree/tokenizer/decoder/byte_level.h"
#include "iree/tokenizer/model/bpe.h"
#include "iree/tokenizer/vocab/vocab_builder.h"
#include "iree/vm/buffer.h"
#include "iree/vm/sync.h"
#include "loom/runtime/program/program.h"
#include "loom/serve/service/text/json_schema.h"
#include "loom/serve/service/text/tool_xml.h"

namespace {

std::string EncodeByteLevel(const std::string& raw) {
  std::string out;
  for (unsigned char b : raw) {
    const iree_tokenizer_byte_level_utf8_t entry =
        iree_tokenizer_byte_level_utf8[b];
    out.append(reinterpret_cast<const char*>(entry.bytes), entry.length);
  }
  return out;
}

struct TestVocab {
  iree_tokenizer_t* tokenizer = nullptr;
  loom_serve_text_vocab_index_t* index = nullptr;
  int32_t eos_id = -1;
  int32_t tool_open_id = -1;
  int32_t tool_close_id = -1;
  int32_t think_close_id = -1;

  void Init(const std::vector<std::string>& extra_bpe,
            bool include_qwen_tokens) {
    iree_allocator_t alloc = iree_allocator_system();
    iree_tokenizer_vocab_builder_t* vb = nullptr;
    IREE_CHECK_OK(iree_tokenizer_vocab_builder_allocate(
        256 + extra_bpe.size() + 8, alloc, &vb));
    for (int b = 0; b < 256; ++b) {
      std::string raw(1, static_cast<char>(b));
      std::string bl = EncodeByteLevel(raw);
      IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token(
          vb, iree_make_string_view(bl.data(), bl.size()), 0.0,
          IREE_TOKENIZER_TOKEN_ATTR_NONE));
    }
    int32_t next_id = 256;
    for (const std::string& raw : extra_bpe) {
      std::string bl = EncodeByteLevel(raw);
      IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token(
          vb, iree_make_string_view(bl.data(), bl.size()), 0.0,
          IREE_TOKENIZER_TOKEN_ATTR_NONE));
      ++next_id;
    }
    if (include_qwen_tokens) {
      tool_open_id = next_id++;
      IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token(
          vb, IREE_SV("<tool_call>"), 0.0, IREE_TOKENIZER_TOKEN_ATTR_NONE));
      tool_close_id = next_id++;
      IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token(
          vb, IREE_SV("</tool_call>"), 0.0, IREE_TOKENIZER_TOKEN_ATTR_NONE));
      IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token(
          vb, IREE_SV("<think>"), 0.0, IREE_TOKENIZER_TOKEN_ATTR_NONE));
      ++next_id;
      think_close_id = next_id++;
      IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token(
          vb, IREE_SV("</think>"), 0.0, IREE_TOKENIZER_TOKEN_ATTR_NONE));
    }
    eos_id = next_id++;
    IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token(
        vb, IREE_SV("<|im_end|>"), 0.0, IREE_TOKENIZER_TOKEN_ATTR_SPECIAL));
    IREE_CHECK_OK(iree_tokenizer_vocab_builder_set_special_token(
        vb, IREE_TOKENIZER_SPECIAL_TOKEN_EOS, eos_id));

    iree_tokenizer_vocab_t* vocab = nullptr;
    IREE_CHECK_OK(iree_tokenizer_vocab_builder_build(vb, &vocab));
    iree_tokenizer_model_t* model = nullptr;
    IREE_CHECK_OK(iree_tokenizer_bpe_model_allocate(
        vocab, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT, alloc, &model));
    iree_tokenizer_decoder_t* decoder = nullptr;
    IREE_CHECK_OK(iree_tokenizer_decoder_byte_level_allocate(alloc, &decoder));
    iree_tokenizer_builder_t tb;
    iree_tokenizer_builder_initialize(alloc, &tb);
    iree_tokenizer_builder_set_vocab(&tb, vocab);
    iree_tokenizer_builder_set_model(&tb, model);
    iree_tokenizer_builder_set_decoder(&tb, decoder);
    IREE_CHECK_OK(iree_tokenizer_builder_build(&tb, &tokenizer));
    iree_tokenizer_builder_deinitialize(&tb);

    IREE_CHECK_OK(loom_serve_text_vocab_index_create(
        tokenizer, static_cast<iree_host_size_t>(next_id), eos_id, alloc,
        &index));
  }

  std::string Decode(const std::vector<int32_t>& tokens) const {
    std::string out(tokens.size() * 64 + 256, '\0');
    iree_host_size_t len = 0;
    iree_tokenizer_token_id_list_t list = {tokens.size(), tokens.data()};
    IREE_CHECK_OK(iree_tokenizer_decode(
        tokenizer, list, IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
        iree_make_mutable_string_view(out.data(), out.size()),
        iree_allocator_system(), &len));
    out.resize(len);
    return out;
  }

  ~TestVocab() {
    loom_serve_text_vocab_index_destroy(index);
    iree_tokenizer_free(tokenizer);
  }
};

// Helper wrapping the production tools.parse_xml VM module for end-to-end XML
// verification of randomized tool-call trajectories.
class ToolXmlParserHarness {
 public:
  ToolXmlParserHarness() {
    IREE_CHECK_OK(iree_vm_environment_allocate(alloc_, &env_));
    IREE_CHECK_OK(iree_vm_ref_types_resolve(
        iree_vm_environment_lookup_ref_type_table(env_, IREE_SV("vm")),
        &types_));
    IREE_CHECK_OK(
        loom_serve_text_tool_xml_module_create(env_, alloc_, &module_));
    IREE_CHECK_OK(
        loom_runtime_program_link(module_, {nullptr, 0}, alloc_, &program_));
    IREE_CHECK_OK(iree_vm_process_lookup_function(
        loom_runtime_program_process(program_), IREE_SV("tools"),
        IREE_SV("parse_xml"), &parse_fn_));
  }

  ~ToolXmlParserHarness() {
    loom_runtime_program_free(program_);
    iree_vm_module_release(module_);
    iree_vm_environment_free(env_);
  }

  iree_status_t Parse(iree_string_view_t schemas, iree_string_view_t xml_text,
                      std::string* out_json) {
    out_json->clear();
    iree_vm_buffer_t* b0 = nullptr;
    iree_vm_buffer_t* b1 = nullptr;
    IREE_CHECK_OK(iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_const_byte_span(schemas.data, schemas.size), 1, alloc_, &b0));
    IREE_CHECK_OK(iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_const_byte_span(xml_text.data, xml_text.size), 1, alloc_,
        &b1));
    iree_vm_variant_t args[] = {
        iree_vm_buffer_variant_from_ptr_move(&types_, &b0),
        iree_vm_buffer_variant_from_ptr_move(&types_, &b1),
        iree_vm_variant_from_i64(0),
    };
    iree_vm_variant_t res = iree_vm_variant_empty();
    iree_status_t status = iree_vm_invoke(
        loom_runtime_program_invocation(program_), parse_fn_,
        iree_vm_variant_span_from_array(args),
        iree_vm_variant_span_from_ptr(&res, 1));
    if (iree_status_is_ok(status)) {
      iree_vm_buffer_t* out_buf = nullptr;
      status = iree_vm_buffer_ptr_from_variant_borrowed(&types_, res, &out_buf);
      iree_const_byte_span_t bytes = iree_const_byte_span_empty();
      if (iree_status_is_ok(status)) {
        status = iree_vm_buffer_map_read(
            out_buf, 0, iree_vm_buffer_length(out_buf), &bytes);
      }
      if (iree_status_is_ok(status)) {
        out_json->assign(reinterpret_cast<const char*>(bytes.data),
                         bytes.data_length);
      }
    }
    iree_vm_variant_reset(&res);
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(args));
    return status;
  }

 private:
  iree_allocator_t alloc_ = iree_allocator_system();
  iree_vm_environment_t* env_ = nullptr;
  iree_vm_ref_types_t types_ = {};
  iree_vm_module_t* module_ = nullptr;
  loom_runtime_program_t* program_ = nullptr;
  iree_vm_function_t parse_fn_ = {};
};

// Collects all set token IDs from a bitmask.
std::vector<int32_t> AllowedTokens(const uint32_t* mask, size_t vocab_size) {
  std::vector<int32_t> out;
  const size_t words = (vocab_size + 31) / 32;
  for (size_t w = 0; w < words; ++w) {
    uint32_t bits = mask[w];
    while (bits != 0) {
      const unsigned bit = static_cast<unsigned>(__builtin_ctz(bits));
      const size_t id = w * 32 + bit;
      if (id < vocab_size) out.push_back(static_cast<int32_t>(id));
      bits &= bits - 1;
    }
  }
  return out;
}

// Runs one mask-guided randomized generation trajectory until EOS.
// Guarantees allowed_count >= 1 and !had_deadlock_fallback at every step!
std::string RunRandomWalk(const loom_serve_text_grammar_program_t* prog,
                          const TestVocab& tv, std::mt19937& rng,
                          bool auto_prefer_tool, size_t max_steps = 400) {
  loom_serve_text_grammar_state_t* st = nullptr;
  IREE_CHECK_OK(loom_serve_text_grammar_state_create(
      prog, iree_allocator_system(), &st));
  std::vector<uint32_t> mask(tv.index->mask_words);
  std::vector<int32_t> generated;
  bool reached_eos = false;
  bool entered_tool = false;
  bool exited_think = false;
  std::string decoded_so_far;

  for (size_t step = 0; step < max_steps; ++step) {
    uint32_t allowed_count = 0;
    IREE_CHECK_OK(loom_serve_text_grammar_compute_mask(st, tv.index,
                                                       mask.data(), &allowed_count));
    EXPECT_GE(allowed_count, 1u) << "Deadlock at step " << step;
    EXPECT_FALSE(loom_serve_text_grammar_state_had_deadlock_fallback(st))
        << "Unexpected deadlock fallback at step " << step;

    std::vector<int32_t> allowed = AllowedTokens(mask.data(), tv.index->vocab_size);
    EXPECT_EQ(allowed.size(), allowed_count);

    // Choose a token with gentle termination pressure so unbounded grammars
    // finish cleanly while still exercising multi-byte BPE, Italian UTF-8,
    // escapes, '<', optional keys, arrays, and parallel calls.
    int32_t chosen = allowed[0];
    const bool eos_ok = loom_serve_text_vocab_mask_test(mask.data(), tv.eos_id);
    const bool tool_open_ok =
        tv.tool_open_id >= 0 &&
        loom_serve_text_vocab_mask_test(mask.data(), tv.tool_open_id);
    const bool think_close_ok =
        tv.think_close_id >= 0 &&
        loom_serve_text_vocab_mask_test(mask.data(), tv.think_close_id);

    // For fallback vocabs lacking single-token </think>, help the random walk
    // emit split "</" + "think>" after a few thinking tokens.
    int32_t fallback_think_step = -1;
    if (tv.think_close_id < 0 && !exited_think && step >= 6) {
      const bool ends_lt_slash =
          decoded_so_far.size() >= 2 &&
          decoded_so_far.compare(decoded_so_far.size() - 2, 2, "</") == 0;
      const char* want = ends_lt_slash ? "think>" : "</";
      for (int32_t id : allowed) {
        iree_const_byte_span_t b =
            loom_serve_text_vocab_index_token_bytes(tv.index, id);
        if (b.data_length == strlen(want) &&
            memcmp(b.data, want, b.data_length) == 0) {
          fallback_think_step = id;
          break;
        }
      }
    }

    if (allowed.size() == 1) {
      chosen = allowed[0];
    } else if (think_close_ok && (step >= 6 || (rng() % 5 == 0))) {
      chosen = tv.think_close_id;
    } else if (fallback_think_step >= 0) {
      chosen = fallback_think_step;
    } else if (auto_prefer_tool && !entered_tool && tool_open_ok &&
               (step >= 8 || (rng() % 4 == 0))) {
      chosen = tv.tool_open_id;
    } else if (eos_ok && (step >= 24 || (!auto_prefer_tool && (rng() % 3 == 0)) ||
                          (entered_tool && (rng() % 2 == 0)) ||
                          (rng() % 4 == 0))) {
      chosen = tv.eos_id;
    } else {
      // Partition into closing/structural vs continuation tokens.
      std::vector<int32_t> finishers;
      std::vector<int32_t> non_ws;
      for (int32_t id : allowed) {
        if (id == tv.eos_id) continue;
        if (id == tv.tool_close_id || id == tv.think_close_id) {
          finishers.push_back(id);
          continue;
        }
        iree_const_byte_span_t b =
            loom_serve_text_vocab_index_token_bytes(tv.index, id);
        if (b.data_length == 0) continue;
        bool all_ws = true;
        bool has_closer = false;
        for (size_t k = 0; k < b.data_length; ++k) {
          uint8_t c = b.data[k];
          if (c != ' ' && c != '\t' && c != '\r' && c != '\n') all_ws = false;
          if (c == '"' || c == '}' || c == ']' || c == '>' || c == ',') {
            has_closer = true;
          }
        }
        std::string s(reinterpret_cast<const char*>(b.data), b.data_length);
        if (has_closer || s == "null" || s == "</parameter>" ||
            s.find("</parameter>") != std::string::npos ||
            s.find("</think>") != std::string::npos ||
            s.find("<tool_call>") != std::string::npos) {
          finishers.push_back(id);
        }
        if (!all_ws) non_ws.push_back(id);
      }

      if (!finishers.empty() && (step >= 18 || (rng() % 3 == 0))) {
        chosen = finishers[rng() % finishers.size()];
      } else if (!non_ws.empty() && (rng() % 4 != 0)) {
        chosen = non_ws[rng() % non_ws.size()];
      } else {
        chosen = allowed[rng() % allowed.size()];
      }
    }

    IREE_CHECK_OK(loom_serve_text_grammar_advance(st, tv.index, chosen));
    if (chosen == tv.tool_open_id) entered_tool = true;
    if (chosen == tv.eos_id) {
      reached_eos = true;
      break;
    }
    generated.push_back(chosen);
    iree_const_byte_span_t cb =
        loom_serve_text_vocab_index_token_bytes(tv.index, chosen);
    decoded_so_far.append(reinterpret_cast<const char*>(cb.data),
                          cb.data_length);
    if (decoded_so_far.find("</think>") != std::string::npos) {
      exited_think = true;
    }
  }

  EXPECT_TRUE(reached_eos) << "Trajectory failed to terminate within max_steps; "
                              "partial="
                           << tv.Decode(generated);
  loom_serve_text_grammar_state_destroy(st);
  return tv.Decode(generated);
}

// Validates that |s| is a single complete strict RFC 8259 JSON value.
bool IsStrictValidJson(const std::string& s) {
  iree_string_view_t sv = iree_make_string_view(s.data(), s.size());
  if (!iree_unicode_utf8_validate(sv)) return false;
  iree_string_view_t cursor = sv;
  iree_string_view_t val = iree_string_view_empty();
  iree_status_t st = iree_json_consume_value(&cursor, &val);
  if (!iree_status_is_ok(st)) {
    iree_status_ignore(st);
    return false;
  }
  while (cursor.size > 0 &&
         (cursor.data[0] == ' ' || cursor.data[0] == '\t' ||
          cursor.data[0] == '\r' || cursor.data[0] == '\n')) {
    cursor.data++;
    cursor.size--;
  }
  return cursor.size == 0;
}

std::string StripThinking(const std::string& text) {
  size_t pos = text.find("</think>");
  EXPECT_NE(pos, std::string::npos) << "Missing </think> in: " << text;
  if (pos == std::string::npos) return text;
  return text.substr(pos + 8);
}

//===----------------------------------------------------------------------===//
// Core Grammar Engine Unit Tests
//===----------------------------------------------------------------------===//

TEST(GrammarCoreTest, AmbiguousPrefixAndTailRecursionDepth) {
  loom_serve_text_grammar_builder_t b;
  loom_serve_text_grammar_builder_initialize(iree_allocator_system(), &b);
  uint32_t root = 0, pfx = 0, rep = 0;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_alloc_rule(&b, &root));
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_alloc_rule(&b, &pfx));
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_alloc_rule(&b, &rep));
  loom_serve_text_grammar_builder_set_root(&b, root);

  loom_serve_text_grammar_elem_t e_ab, e_abc, e_x;
  IREE_ASSERT_OK(
      loom_serve_text_grammar_builder_make_literal(&b, IREE_SV("ab"), &e_ab));
  IREE_ASSERT_OK(
      loom_serve_text_grammar_builder_make_literal(&b, IREE_SV("abc"), &e_abc));
  IREE_ASSERT_OK(
      loom_serve_text_grammar_builder_make_literal(&b, IREE_SV("x"), &e_x));

  loom_serve_text_grammar_elem_t root_seq[] = {
      loom_serve_text_grammar_elem_rule_ref(pfx),
      loom_serve_text_grammar_elem_rule_ref(rep),
  };
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_add_alt(&b, root, root_seq, 2));
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_add_alt(&b, pfx, &e_ab, 1));
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_add_alt(&b, pfx, &e_abc, 1));
  loom_serve_text_grammar_elem_t rep_seq[] = {
      e_x, loom_serve_text_grammar_elem_rule_ref(rep)};
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_add_alt(&b, rep, rep_seq, 2));
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_add_alt(&b, rep, nullptr, 0));

  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_build(&b, &prog));
  loom_serve_text_grammar_builder_deinitialize(&b);

  bool matched = false;
  IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
      prog, IREE_SV("ab"), iree_allocator_system(), &matched));
  EXPECT_TRUE(matched);
  IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
      prog, IREE_SV("abc"), iree_allocator_system(), &matched));
  EXPECT_TRUE(matched);
  std::string long_str = "abc" + std::string(200, 'x');
  IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
      prog, iree_make_string_view(long_str.data(), long_str.size()),
      iree_allocator_system(), &matched));
  EXPECT_TRUE(matched);
  IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
      prog, IREE_SV("abx"), iree_allocator_system(), &matched));
  EXPECT_TRUE(matched);
  IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
      prog, IREE_SV("abd"), iree_allocator_system(), &matched));
  EXPECT_FALSE(matched);

  loom_serve_text_grammar_program_destroy(prog);
}

TEST(GrammarCoreTest, JsonStringBodyHandlesEscapesAndSplitItalianUtf8) {
  loom_serve_text_grammar_builder_t b;
  loom_serve_text_grammar_builder_initialize(iree_allocator_system(), &b);
  uint32_t root = 0;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_alloc_rule(&b, &root));
  loom_serve_text_grammar_builder_set_root(&b, root);
  loom_serve_text_grammar_elem_t q, rbrace;
  IREE_ASSERT_OK(
      loom_serve_text_grammar_builder_make_literal(&b, IREE_SV("\""), &q));
  IREE_ASSERT_OK(
      loom_serve_text_grammar_builder_make_literal(&b, IREE_SV("}"), &rbrace));
  loom_serve_text_grammar_elem_t seq[] = {
      q,
      loom_serve_text_grammar_elem_opaque(
          LOOM_SERVE_TEXT_GRAMMAR_ELEM_JSON_STRING_BODY),
      rbrace};
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_add_alt(&b, root, seq, 3));
  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_build(&b, &prog));
  loom_serve_text_grammar_builder_deinitialize(&b);

  TestVocab tv;
  tv.Init({"\"Milano", "citt\xC3", "\xA0!", "\"}", "\",", "\\n", "\\u00"}, true);

  loom_serve_text_grammar_state_t* st = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_state_create(
      prog, iree_allocator_system(), &st));
  std::vector<uint32_t> mask(tv.index->mask_words);
  uint32_t allowed = 0;

  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv.index, mask.data(),
                                                      &allowed));
  EXPECT_GT(allowed, 0u);
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), '"'));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 256));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), 'a'));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), tv.eos_id));

  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index, 256));
  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv.index, mask.data(),
                                                      &allowed));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 257));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), 258));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 259));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), 260));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 261));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 262));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), '\n'));

  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index, 257));
  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv.index, mask.data(),
                                                      &allowed));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 0xA0));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 258));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), '"'));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), 'a'));

  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index, 258));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index, 259));
  EXPECT_TRUE(loom_serve_text_grammar_state_is_accepting(st));

  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv.index, mask.data(),
                                                      &allowed));
  EXPECT_EQ(allowed, 1u);
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), tv.eos_id));
  EXPECT_FALSE(loom_serve_text_grammar_state_had_deadlock_fallback(st));

  loom_serve_text_grammar_state_destroy(st);
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(GrammarCoreTest, XmlStringBodyAllowsLessThanAndClosesOnEndParameter) {
  loom_serve_text_grammar_builder_t b;
  loom_serve_text_grammar_builder_initialize(iree_allocator_system(), &b);
  uint32_t root = 0;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_alloc_rule(&b, &root));
  loom_serve_text_grammar_builder_set_root(&b, root);
  loom_serve_text_grammar_elem_t end_fn;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_make_literal(
      &b, IREE_SV("</function>"), &end_fn));
  loom_serve_text_grammar_elem_t seq[] = {
      loom_serve_text_grammar_elem_opaque(
          LOOM_SERVE_TEXT_GRAMMAR_ELEM_XML_STRING_BODY),
      end_fn};
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_add_alt(&b, root, seq, 2));
  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_build(&b, &prog));
  loom_serve_text_grammar_builder_deinitialize(&b);

  TestVocab tv;
  tv.Init({"std::vector<int>", "</param", "eter></function>", "eter>BAD",
           "</parameter></function>", "</parameter>BAD"},
          true);

  loom_serve_text_grammar_state_t* st = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_state_create(
      prog, iree_allocator_system(), &st));
  std::vector<uint32_t> mask(tv.index->mask_words);
  uint32_t allowed = 0;

  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv.index, mask.data(),
                                                      &allowed));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 256));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 257));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 260));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), 261));

  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index, 256));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index, 257));

  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv.index, mask.data(),
                                                      &allowed));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 258));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), 259));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 'x'));

  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index, 258));
  EXPECT_TRUE(loom_serve_text_grammar_state_is_accepting(st));

  loom_serve_text_grammar_state_destroy(st);
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(GrammarCoreTest, SpecialTokenFallbackWithoutControlTokenIds) {
  loom_serve_text_grammar_builder_t b;
  loom_serve_text_grammar_builder_initialize(iree_allocator_system(), &b);
  uint32_t root = 0;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_alloc_rule(&b, &root));
  loom_serve_text_grammar_builder_set_root(&b, root);
  loom_serve_text_grammar_elem_t ok_lit;
  IREE_ASSERT_OK(
      loom_serve_text_grammar_builder_make_literal(&b, IREE_SV("ok"), &ok_lit));
  loom_serve_text_grammar_elem_t seq[] = {
      loom_serve_text_grammar_elem_opaque(
          LOOM_SERVE_TEXT_GRAMMAR_ELEM_THINK_BODY),
      loom_serve_text_grammar_elem_special(
          LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_TOOL_OPEN),
      ok_lit,
      loom_serve_text_grammar_elem_special(
          LOOM_SERVE_TEXT_GRAMMAR_SPECIAL_TOOL_CLOSE),
  };
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_add_alt(&b, root, seq, 4));
  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_build(&b, &prog));
  loom_serve_text_grammar_builder_deinitialize(&b);

  TestVocab tv_plain;
  tv_plain.Init({"</", "think>", "<tool", "_call>", "</tool"},
                /*include_qwen_tokens=*/false);
  EXPECT_EQ(tv_plain.index->think_close_token, -1);
  EXPECT_EQ(tv_plain.index->tool_call_open_token, -1);
  EXPECT_EQ(tv_plain.index->tool_call_close_token, -1);

  loom_serve_text_grammar_state_t* st = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_state_create(
      prog, iree_allocator_system(), &st));
  std::vector<uint32_t> mask(tv_plain.index->mask_words);
  uint32_t allowed = 0;

  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_plain.index, 'h'));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_plain.index, 'i'));
  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv_plain.index,
                                                      mask.data(), &allowed));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 256));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), tv_plain.eos_id));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_plain.index, 256));
  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv_plain.index,
                                                      mask.data(), &allowed));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 257));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_plain.index, 257));

  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv_plain.index,
                                                      mask.data(), &allowed));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 258));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), '<'));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), 'a'));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_plain.index, 258));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_plain.index, 259));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_plain.index, 'o'));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_plain.index, 'k'));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_plain.index, 260));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_plain.index, 259));
  EXPECT_TRUE(loom_serve_text_grammar_state_is_accepting(st));

  TestVocab tv_qwen;
  tv_qwen.Init({}, /*include_qwen_tokens=*/true);
  IREE_ASSERT_OK(loom_serve_text_grammar_state_reset(st));
  mask.resize(tv_qwen.index->mask_words);

  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_qwen.index, 'x'));
  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv_qwen.index,
                                                      mask.data(), &allowed));
  EXPECT_TRUE(
      loom_serve_text_vocab_mask_test(mask.data(), tv_qwen.think_close_id));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), tv_qwen.eos_id));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_qwen.index,
                                                 tv_qwen.think_close_id));
  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv_qwen.index,
                                                      mask.data(), &allowed));
  EXPECT_EQ(allowed, 1u);
  EXPECT_TRUE(
      loom_serve_text_vocab_mask_test(mask.data(), tv_qwen.tool_open_id));
  IREE_ASSERT_OK(
      loom_serve_text_grammar_advance(st, tv_qwen.index, tv_qwen.tool_open_id));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_qwen.index, 'o'));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_qwen.index, 'k'));
  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv_qwen.index,
                                                      mask.data(), &allowed));
  EXPECT_EQ(allowed, 1u);
  EXPECT_TRUE(
      loom_serve_text_vocab_mask_test(mask.data(), tv_qwen.tool_close_id));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv_qwen.index,
                                                 tv_qwen.tool_close_id));
  EXPECT_TRUE(loom_serve_text_grammar_state_is_accepting(st));

  loom_serve_text_grammar_state_destroy(st);
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(GrammarCoreTest, ZeroDeadlockFallbackGuarantee) {
  // Grammar requires literal "XYZ", but the vocabulary only has "a" and EOS.
  // compute_mask MUST never return an all-zero mask (allowed_count >= 1) and
  // MUST fall back safely to EOS while setting had_deadlock_fallback() == true.
  loom_serve_text_grammar_builder_t b;
  loom_serve_text_grammar_builder_initialize(iree_allocator_system(), &b);
  uint32_t root = 0;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_alloc_rule(&b, &root));
  loom_serve_text_grammar_builder_set_root(&b, root);
  loom_serve_text_grammar_elem_t xyz;
  IREE_ASSERT_OK(
      loom_serve_text_grammar_builder_make_literal(&b, IREE_SV("XYZ"), &xyz));
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_add_alt(&b, root, &xyz, 1));
  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_build(&b, &prog));
  loom_serve_text_grammar_builder_deinitialize(&b);

  // Build a minimal 2-token vocab {"a", "<|im_end|>"} with no 'X' byte token!
  iree_allocator_t alloc = iree_allocator_system();
  iree_tokenizer_vocab_builder_t* vb = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_vocab_builder_allocate(2, alloc, &vb));
  const std::string bl_a = EncodeByteLevel("a");
  IREE_ASSERT_OK(iree_tokenizer_vocab_builder_add_token(
      vb, iree_make_string_view(bl_a.data(), bl_a.size()), 0.0,
      IREE_TOKENIZER_TOKEN_ATTR_NONE));
  IREE_ASSERT_OK(iree_tokenizer_vocab_builder_add_token(
      vb, IREE_SV("<|im_end|>"), 0.0, IREE_TOKENIZER_TOKEN_ATTR_SPECIAL));
  IREE_ASSERT_OK(iree_tokenizer_vocab_builder_set_special_token(
      vb, IREE_TOKENIZER_SPECIAL_TOKEN_EOS, 1));
  iree_tokenizer_vocab_t* vocab = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_vocab_builder_build(vb, &vocab));
  iree_tokenizer_model_t* model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
      vocab, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT, alloc, &model));
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(alloc, &decoder));
  iree_tokenizer_builder_t tb;
  iree_tokenizer_builder_initialize(alloc, &tb);
  iree_tokenizer_builder_set_vocab(&tb, vocab);
  iree_tokenizer_builder_set_model(&tb, model);
  iree_tokenizer_builder_set_decoder(&tb, decoder);
  iree_tokenizer_t* tok = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_builder_build(&tb, &tok));
  iree_tokenizer_builder_deinitialize(&tb);

  loom_serve_text_vocab_index_t* vidx = nullptr;
  IREE_ASSERT_OK(loom_serve_text_vocab_index_create(tok, 2, 1, alloc, &vidx));

  loom_serve_text_grammar_state_t* st = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_state_create(prog, alloc, &st));
  EXPECT_FALSE(loom_serve_text_grammar_state_had_deadlock_fallback(st));

  std::vector<uint32_t> mask(vidx->mask_words);
  uint32_t allowed = 0;
  IREE_ASSERT_OK(
      loom_serve_text_grammar_compute_mask(st, vidx, mask.data(), &allowed));
  EXPECT_EQ(allowed, 1u);
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 1));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), 0));
  EXPECT_TRUE(loom_serve_text_grammar_state_had_deadlock_fallback(st));

  // Advancing on the fallback EOS token must succeed cleanly.
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, vidx, 1));
  EXPECT_TRUE(loom_serve_text_grammar_state_is_accepting(st));

  loom_serve_text_grammar_state_destroy(st);
  loom_serve_text_vocab_index_destroy(vidx);
  iree_tokenizer_free(tok);
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(GrammarCoreTest, EosAbsentFallbackConsistency) {
  // Vocab without EOS (eos_token == -1): compute_mask fallback token 0 MUST be
  // accepted cleanly by grammar_advance both on deadlock and when finished!
  loom_serve_text_grammar_builder_t b;
  loom_serve_text_grammar_builder_initialize(iree_allocator_system(), &b);
  uint32_t root = 0;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_alloc_rule(&b, &root));
  loom_serve_text_grammar_builder_set_root(&b, root);
  loom_serve_text_grammar_elem_t xyz;
  IREE_ASSERT_OK(
      loom_serve_text_grammar_builder_make_literal(&b, IREE_SV("XYZ"), &xyz));
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_add_alt(&b, root, &xyz, 1));
  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_builder_build(&b, &prog));
  loom_serve_text_grammar_builder_deinitialize(&b);

  iree_allocator_t alloc = iree_allocator_system();
  iree_tokenizer_vocab_builder_t* vb = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_vocab_builder_allocate(1, alloc, &vb));
  const std::string bl_a = EncodeByteLevel("a");
  IREE_ASSERT_OK(iree_tokenizer_vocab_builder_add_token(
      vb, iree_make_string_view(bl_a.data(), bl_a.size()), 0.0,
      IREE_TOKENIZER_TOKEN_ATTR_NONE));
  iree_tokenizer_vocab_t* vocab = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_vocab_builder_build(vb, &vocab));
  iree_tokenizer_model_t* model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
      vocab, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT, alloc, &model));
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(alloc, &decoder));
  iree_tokenizer_builder_t tb;
  iree_tokenizer_builder_initialize(alloc, &tb);
  iree_tokenizer_builder_set_vocab(&tb, vocab);
  iree_tokenizer_builder_set_model(&tb, model);
  iree_tokenizer_builder_set_decoder(&tb, decoder);
  iree_tokenizer_t* tok = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_builder_build(&tb, &tok));
  iree_tokenizer_builder_deinitialize(&tb);

  loom_serve_text_vocab_index_t* vidx = nullptr;
  IREE_ASSERT_OK(loom_serve_text_vocab_index_create(tok, 1, -1, alloc, &vidx));
  ASSERT_EQ(vidx->eos_token, -1);

  loom_serve_text_grammar_state_t* st = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_state_create(prog, alloc, &st));
  std::vector<uint32_t> mask(vidx->mask_words);
  uint32_t allowed = 0;
  IREE_ASSERT_OK(
      loom_serve_text_grammar_compute_mask(st, vidx, mask.data(), &allowed));
  EXPECT_EQ(allowed, 1u);
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 0));
  EXPECT_TRUE(loom_serve_text_grammar_state_had_deadlock_fallback(st));

  // Advancing on the fallback token 0 MUST succeed!
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, vidx, 0));
  EXPECT_TRUE(loom_serve_text_grammar_state_is_accepting(st));
  // Calling compute_mask + advance again in finished state MUST remain consistent!
  IREE_ASSERT_OK(
      loom_serve_text_grammar_compute_mask(st, vidx, mask.data(), &allowed));
  EXPECT_EQ(allowed, 1u);
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), 0));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, vidx, 0));

  loom_serve_text_grammar_state_destroy(st);
  loom_serve_text_vocab_index_destroy(vidx);
  iree_tokenizer_free(tok);
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(GrammarEndToEndTest, XmlEmbeddedJsonAndCrEnumRoundtripThroughToolsParseXml) {
  TestVocab tv;
  tv.Init({"</parameter>", "</param", "eter>", "a < b", "\\u003c/parameter>",
           "foo\r", "\r\n"},
          /*include_qwen_tokens=*/true);

  const std::string tool_schema = R"({
    "$defs": {"Count": {"type": "integer"}},
    "type": "object",
    "properties": {
      "obj": {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
        "additionalProperties": false
      },
      "cr": {"type": "string", "enum": ["foo\r"]},
      "cnt": {"allOf": [{"$ref": "#/$defs/Count"}], "nullable": true}
    },
    "required": ["obj", "cr", "cnt"],
    "additionalProperties": false
  })";
  const loom_serve_text_tool_spec_t tool = {
      IREE_SV("roundtrip"),
      iree_make_string_view(tool_schema.data(), tool_schema.size()),
      true,
  };
  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_qwen_tools(
      &tool, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED, iree_string_view_empty(),
      false, false, true, iree_allocator_system(), &prog));
  loom_serve_text_grammar_state_t* st = nullptr;
  IREE_ASSERT_OK(
      loom_serve_text_grammar_state_create(prog, iree_allocator_system(), &st));

  std::vector<uint32_t> mask(tv.index->mask_words);
  std::vector<int32_t> toks;
  auto step = [&](int32_t tid) {
    uint32_t allowed = 0;
    IREE_CHECK_OK(
        loom_serve_text_grammar_compute_mask(st, tv.index, mask.data(), &allowed));
    ASSERT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), tid))
        << "Token " << tid << " unexpectedly masked out";
    IREE_CHECK_OK(loom_serve_text_grammar_advance(st, tv.index, tid));
    toks.push_back(tid);
  };

  step(tv.tool_open_id);
  const std::string p1 = "\n<function=roundtrip>\n<parameter=obj>\n{\"code\":\"";
  for (unsigned char b : p1) step(b);
  // Check that literal "</parameter>" token (256) is MASKED OUT inside XML JSON string!
  uint32_t allowed = 0;
  IREE_ASSERT_OK(
      loom_serve_text_grammar_compute_mask(st, tv.index, mask.data(), &allowed));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), 256));
  // Feed "a < b" + "\u003c/parameter>" (both allowed!)
  step(259);
  step(' ');
  step(260);
  // Also check split "</param" followed by "eter>" is masked out!
  step(257);
  IREE_ASSERT_OK(
      loom_serve_text_grammar_compute_mask(st, tv.index, mask.data(), &allowed));
  EXPECT_FALSE(loom_serve_text_vocab_mask_test(mask.data(), 258));
  step('X');  // breaks partial tag safely!
  const std::string p2 = "\"}\n</parameter>\n<parameter=cr>\nfoo\r</parameter>\n<parameter=cnt>\n42\n</parameter>\n</function>\n";
  for (unsigned char b : p2) step(b);
  step(tv.tool_close_id);
  EXPECT_TRUE(loom_serve_text_grammar_state_is_accepting(st));

  // Round-trip through production tools.parse_xml VM module!
  const std::string decoded = tv.Decode(toks);
  const std::string decls =
      std::string(R"([{"type":"function","function":{"name":"roundtrip","parameters":)") +
      tool_schema + "}}]";
  ToolXmlParserHarness xml_parser;
  std::string parsed;
  IREE_ASSERT_OK(xml_parser.Parse(
      iree_make_string_view(decls.data(), decls.size()),
      iree_make_string_view(decoded.data(), decoded.size()), &parsed));
  // Verify "cr":"foo\r" was NOT corrupted by \r\n framing strip, "cnt":42 is
  // unquoted integer, and "obj" parsed as nested JSON object!
  EXPECT_NE(parsed.find(R"(\"cr\":\"foo\\r\")"), std::string::npos) << parsed;
  EXPECT_NE(parsed.find(R"(\"cnt\":42)"), std::string::npos) << parsed;
  EXPECT_NE(parsed.find(R"(\"obj\":{\"code\":\"a < b \\u003c/parameter></paramX\"})"),
            std::string::npos)
      << parsed;

  // Also run 30 randomized trajectories on this schema (vocab includes
  // "</parameter>", "</param", "eter>", "a < b", "\u003c/parameter>") and
  // verify EVERY trajectory parses cleanly through tools.parse_xml!
  std::mt19937 rng(424242u);
  for (int r = 0; r < 30; ++r) {
    std::string out = RunRandomWalk(prog, tv, rng, /*auto_prefer_tool=*/false);
    std::string rand_parsed;
    IREE_ASSERT_OK(xml_parser.Parse(
        iree_make_string_view(decls.data(), decls.size()),
        iree_make_string_view(out.data(), out.size()), &rand_parsed))
        << "tools.parse_xml failed on randomized XML-embedded JSON:\n"
        << out;
    EXPECT_NE(rand_parsed.find(R"(\"cr\":\"foo\\r\")"), std::string::npos)
        << rand_parsed;
  }

  loom_serve_text_grammar_state_destroy(st);
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(GrammarCoreTest, TwoHundredOptionalPropertiesComputeMaskAllowsClosing) {
  std::string props;
  for (int i = 0; i < 200; ++i) {
    if (i > 0) props += ",";
    props += "\"p" + std::to_string(i) + "\":{\"type\":\"integer\"}";
  }
  const std::string obj_schema =
      "{\"type\":\"object\",\"properties\":{" + props +
      "},\"additionalProperties\":false}";
  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      iree_make_string_view(obj_schema.data(), obj_schema.size()), false,
      iree_allocator_system(), &prog));
  TestVocab tv;
  tv.Init({}, /*include_qwen_tokens=*/true);
  loom_serve_text_grammar_state_t* st = nullptr;
  IREE_ASSERT_OK(
      loom_serve_text_grammar_state_create(prog, iree_allocator_system(), &st));
  std::vector<uint32_t> mask(tv.index->mask_words);
  uint32_t allowed = 0;
  for (unsigned char b : std::string(R"({"p0":1)")) {
    IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index, b));
  }
  IREE_ASSERT_OK(
      loom_serve_text_grammar_compute_mask(st, tv.index, mask.data(), &allowed));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), '}'));
  EXPECT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), ','));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index, '}'));
  EXPECT_TRUE(loom_serve_text_grammar_state_is_accepting(st));

  loom_serve_text_grammar_state_destroy(st);
  loom_serve_text_grammar_program_destroy(prog);
}

//===----------------------------------------------------------------------===//
// Italian Multi-Byte UTF-8 End-to-End Tests (JSON Schema & Qwen XML Tools)
//===----------------------------------------------------------------------===//

TEST(GrammarEndToEndTest, ItalianAccentedTextSplitBytesInJsonAndXml) {
  const std::string kItalian =
      "Milano, citt\xC3\xA0 pi\xC3\xB9 bella \xE2\x80\x94 \xC3\xA8 "
      "cos\xC3\xAC! Perch\xC3\xA9 s\xC3\xAC, luned\xC3\xAC e gioved\xC3\xAC.";
  TestVocab tv;
  tv.Init({}, /*include_qwen_tokens=*/true);  // Pure single-byte raw tokens!
  // Every multi-byte Italian character is forced to split across 2 or 3
  // separate ByteLevel tokens (e.g. 'à' -> token 0xC3 + token 0xA0)!

  // 1. JSON Schema
  loom_serve_text_grammar_program_t* json_prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"object","properties":{"messaggio":{"type":"string"}},"required":["messaggio"],"additionalProperties":false})"),
      /*allow_thinking=*/false, iree_allocator_system(), &json_prog));
  loom_serve_text_grammar_state_t* st = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_state_create(
      json_prog, iree_allocator_system(), &st));
  std::vector<uint32_t> mask(tv.index->mask_words);
  const std::string target_json = "{\"messaggio\":\"" + kItalian + "\"}";
  std::vector<int32_t> tokens;
  for (unsigned char b : target_json) {
    uint32_t allowed = 0;
    IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv.index,
                                                        mask.data(), &allowed));
    ASSERT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), b))
        << "Byte 0x" << std::hex << static_cast<int>(b) << " rejected";
    IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index, b));
    tokens.push_back(b);
  }
  EXPECT_TRUE(loom_serve_text_grammar_state_is_accepting(st));
  EXPECT_EQ(tv.Decode(tokens), target_json);
  EXPECT_TRUE(IsStrictValidJson(tv.Decode(tokens)));
  loom_serve_text_grammar_state_destroy(st);
  loom_serve_text_grammar_program_destroy(json_prog);

  // 2. Qwen XML Tool Parameter (round-tripped through production tools.parse_xml!)
  const loom_serve_text_tool_spec_t tool = {
      IREE_SV("saluta"),
      IREE_SV(R"({"type":"object","properties":{"testo":{"type":"string"}},"required":["testo"],"additionalProperties":false})"),
      true,
  };
  loom_serve_text_grammar_program_t* xml_prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_qwen_tools(
      &tool, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED, iree_string_view_empty(),
      false, false, true, iree_allocator_system(), &xml_prog));
  IREE_ASSERT_OK(loom_serve_text_grammar_state_create(
      xml_prog, iree_allocator_system(), &st));
  tokens.clear();
  auto feed_tok = [&](int32_t tid) {
    uint32_t allowed = 0;
    IREE_CHECK_OK(loom_serve_text_grammar_compute_mask(st, tv.index,
                                                       mask.data(), &allowed));
    ASSERT_TRUE(loom_serve_text_vocab_mask_test(mask.data(), tid))
        << "Token " << tid << " rejected";
    IREE_CHECK_OK(loom_serve_text_grammar_advance(st, tv.index, tid));
    tokens.push_back(tid);
  };
  feed_tok(tv.tool_open_id);
  const std::string xml_mid = "\n<function=saluta>\n<parameter=testo>\n" +
                              kItalian + "\n</parameter>\n</function>\n";
  for (unsigned char b : xml_mid) feed_tok(b);
  feed_tok(tv.tool_close_id);
  EXPECT_TRUE(loom_serve_text_grammar_state_is_accepting(st));

  const std::string decoded_xml = tv.Decode(tokens);
  ToolXmlParserHarness xml_parser;
  std::string parsed_calls;
  const std::string decls =
      R"([{"type":"function","function":{"name":"saluta","parameters":{"type":"object","properties":{"testo":{"type":"string"}},"required":["testo"]}}}])";
  IREE_ASSERT_OK(xml_parser.Parse(
      iree_make_string_view(decls.data(), decls.size()),
      iree_make_string_view(decoded_xml.data(), decoded_xml.size()),
      &parsed_calls));
  EXPECT_NE(parsed_calls.find("Milano, citt\xC3\xA0"), std::string::npos);
  EXPECT_NE(parsed_calls.find("gioved\xC3\xAC."), std::string::npos);

  loom_serve_text_grammar_state_destroy(st);
  loom_serve_text_grammar_program_destroy(xml_prog);
}

//===----------------------------------------------------------------------===//
// 300+ Randomized Mask-Guided JSON Schema Property Tests
//===----------------------------------------------------------------------===//

struct JsonObjectInspector {
  std::map<std::string, std::pair<iree_json_value_type_t, std::string>> fields;
  bool duplicate = false;
};

iree_status_t VisitInspectObject(void* user_data, iree_string_view_t key,
                                 iree_json_value_type_t type,
                                 iree_string_view_t value) {
  auto* insp = static_cast<JsonObjectInspector*>(user_data);
  std::string k(key.data, key.size);
  if (insp->fields.count(k)) insp->duplicate = true;
  insp->fields[k] = {type, std::string(value.data, value.size)};
  return iree_ok_status();
}

TEST(GrammarRandomizedTest, ThreeHundredJsonSchemaTrajectories) {
  TestVocab tv;
  tv.Init({": ", ",\n  \"", "\"}", "\"]", "citt\xC3", "\xA0", "\xC3\xA8",
           "\\n", "\\\"", "\\u00e0", "celsius", "fahrenheit", "true", "false",
           "null", "Milano", "{\"city\":\"", "42", "-3.5", "IT-2026"},
          /*include_qwen_tokens=*/true);

  struct SchemaCase {
    const char* name;
    const char* schema;
    bool allow_thinking;
    int runs;
  };
  const SchemaCase cases[] = {
      {
          "weather_strict",
          R"({
            "type": "object",
            "properties": {
              "city": {"type": "string"},
              "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
              "temp": {"type": "number"},
              "rain": {"type": "boolean"},
              "note": {"type": ["string", "null"]}
            },
            "required": ["city", "unit", "temp"],
            "additionalProperties": false
          })",
          false,
          60,
      },
      {
          "weather_with_thinking",
          R"({
            "type": "object",
            "properties": {
              "city": {"type": "string"},
              "days": {"type": "integer"}
            },
            "required": ["city", "days"],
            "additionalProperties": false
          })",
          true,
          50,
      },
      {
          "nested_array_prefix_items",
          R"({
            "type": "object",
            "properties": {
              "tag": {"type": "string", "pattern": "^(IT|US)-[0-9]{2}$"},
              "pair": {"type": "array", "prefixItems": [{"type": "string", "minLength": 1, "maxLength": 4}, {"type": "integer"}], "items": false, "minItems": 2},
              "scores": {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3}
            },
            "required": ["tag", "pair", "scores"],
            "additionalProperties": false
          })",
          false,
          60,
      },
      {
          "discriminated_oneof",
          R"({
            "oneOf": [
              {"type": "object", "properties": {"kind": {"const": "ok"}, "count": {"type": "integer"}}, "required": ["kind", "count"], "additionalProperties": false},
              {"type": "object", "properties": {"kind": {"const": "err"}, "msg": {"type": "string"}}, "required": ["kind", "msg"], "additionalProperties": false}
            ]
          })",
          false,
          60,
      },
      {
          "recursive_linked_list",
          R"({
            "$defs": {
              "Node": {
                "type": "object",
                "properties": {
                  "v": {"type": "integer"},
                  "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
                },
                "required": ["v", "next"],
                "additionalProperties": false
              }
            },
            "$ref": "#/$defs/Node"
          })",
          false,
          40,
      },
      {
          "generic_json_object",
          nullptr,  // compile_json_object
          false,
          30,
      },
  };

  std::mt19937 rng(20261215u);
  int total_runs = 0;

  for (const auto& sc : cases) {
    SCOPED_TRACE(sc.name);
    loom_serve_text_grammar_program_t* prog = nullptr;
    if (sc.schema) {
      IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
          iree_make_cstring_view(sc.schema), sc.allow_thinking,
          iree_allocator_system(), &prog));
    } else {
      IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_object(
          sc.allow_thinking, iree_allocator_system(), &prog));
    }

    for (int r = 0; r < sc.runs; ++r) {
      ++total_runs;
      std::string out = RunRandomWalk(prog, tv, rng, /*auto_prefer_tool=*/false);
      std::string body = sc.allow_thinking ? StripThinking(out) : out;
      ASSERT_TRUE(IsStrictValidJson(body)) << "Invalid JSON: " << body;

      // Also verify grammar_matches_bytes agrees!
      bool raw_ok = false;
      IREE_ASSERT_OK(loom_serve_text_grammar_matches_bytes(
          prog, iree_make_string_view(out.data(), out.size()),
          iree_allocator_system(), &raw_ok));
      EXPECT_TRUE(raw_ok) << "matches_bytes disagreed on: " << out;

      // Spot-check schema-specific structural invariants on parsed JSON!
      std::string trimmed = body;
      while (!trimmed.empty() &&
             (trimmed.front() == ' ' || trimmed.front() == '\t' ||
              trimmed.front() == '\r' || trimmed.front() == '\n')) {
        trimmed.erase(trimmed.begin());
      }
      while (!trimmed.empty() &&
             (trimmed.back() == ' ' || trimmed.back() == '\t' ||
              trimmed.back() == '\r' || trimmed.back() == '\n')) {
        trimmed.pop_back();
      }
      ASSERT_FALSE(trimmed.empty());
      EXPECT_EQ(trimmed.front(), '{');
      EXPECT_EQ(trimmed.back(), '}');

      JsonObjectInspector insp;
      IREE_ASSERT_OK(iree_json_enumerate_object_typed(
          iree_make_string_view(trimmed.data(), trimmed.size()),
          VisitInspectObject, &insp));
      if (std::string(sc.name) == "weather_strict") {
        EXPECT_FALSE(insp.duplicate);
        EXPECT_TRUE(insp.fields.count("city"));
        EXPECT_TRUE(insp.fields.count("unit"));
        EXPECT_TRUE(insp.fields.count("temp"));
        EXPECT_EQ(insp.fields["city"].first, IREE_JSON_VALUE_TYPE_STRING);
        EXPECT_EQ(insp.fields["unit"].first, IREE_JSON_VALUE_TYPE_STRING);
        EXPECT_TRUE(insp.fields["unit"].second == "celsius" ||
                    insp.fields["unit"].second == "fahrenheit");
        EXPECT_EQ(insp.fields["temp"].first, IREE_JSON_VALUE_TYPE_NUMBER);
        for (const auto& kv : insp.fields) {
          EXPECT_TRUE(kv.first == "city" || kv.first == "unit" ||
                      kv.first == "temp" || kv.first == "rain" ||
                      kv.first == "note")
              << "Disallowed property: " << kv.first;
        }
      } else if (std::string(sc.name) == "discriminated_oneof") {
        ASSERT_TRUE(insp.fields.count("kind"));
        if (insp.fields["kind"].second == "ok") {
          EXPECT_EQ(insp.fields.size(), 2u);
          EXPECT_EQ(insp.fields["count"].first, IREE_JSON_VALUE_TYPE_NUMBER);
        } else {
          EXPECT_EQ(insp.fields["kind"].second, "err");
          EXPECT_EQ(insp.fields.size(), 2u);
          EXPECT_EQ(insp.fields["msg"].first, IREE_JSON_VALUE_TYPE_STRING);
        }
      }
    }
    loom_serve_text_grammar_program_destroy(prog);
  }
  EXPECT_EQ(total_runs, 300);
}

//===----------------------------------------------------------------------===//
// 250+ Randomized Qwen XML Tool Trajectories (Validated via tools.parse_xml!)
//===----------------------------------------------------------------------===//

struct ParsedToolCall {
  std::string name;
  std::string arguments;
};

iree_status_t VisitParsedFn(void* ud, iree_string_view_t key,
                            iree_json_value_type_t type,
                            iree_string_view_t value) {
  (void)type;
  auto* call = static_cast<ParsedToolCall*>(ud);
  std::string unesc(value.size, '\0');
  iree_host_size_t len = 0;
  IREE_RETURN_IF_ERROR(
      iree_json_unescape_string(value, unesc.size(), unesc.data(), &len));
  unesc.resize(len);
  if (iree_string_view_equal(key, IREE_SV("name"))) {
    call->name = unesc;
  } else if (iree_string_view_equal(key, IREE_SV("arguments"))) {
    call->arguments = unesc;
  }
  return iree_ok_status();
}

iree_status_t VisitParsedCallObj(void* ud, iree_string_view_t key,
                                 iree_json_value_type_t type,
                                 iree_string_view_t value) {
  (void)type;
  if (iree_string_view_equal(key, IREE_SV("function"))) {
    return iree_json_enumerate_object_typed(value, VisitParsedFn, ud);
  }
  return iree_ok_status();
}

iree_status_t VisitParsedCallArray(void* ud, iree_host_size_t index,
                                   iree_json_value_type_t type,
                                   iree_string_view_t value) {
  (void)index;
  (void)type;
  auto* calls = static_cast<std::vector<ParsedToolCall>*>(ud);
  ParsedToolCall c;
  IREE_RETURN_IF_ERROR(
      iree_json_enumerate_object_typed(value, VisitParsedCallObj, &c));
  calls->push_back(std::move(c));
  return iree_ok_status();
}

TEST(GrammarRandomizedTest, TwoHundredFiftyQwenXmlStrictToolTrajectories) {
  // Include realistic BPE merges across XML tags, '<', '</param', Italian UTF-8.
  TestVocab tv_qwen;
  tv_qwen.Init({"<function=", "<parameter=", "</parameter>", "</function>",
                "\n</parameter>\n<parameter=", "</parameter>\n</function>\n",
                "std::vector<int>", "a < b", "</param", "eter>", "citt\xC3",
                "\xA0", "celsius", "fahrenheit", "null", "true", "false", "42"},
               /*include_qwen_tokens=*/true);

  TestVocab tv_fallback;
  tv_fallback.Init({"</", "think>", "<tool", "_call>", "</tool", "<function=",
                    "<parameter=", "</parameter>", "</function>", "a < b",
                    "celsius", "fahrenheit", "null"},
                   /*include_qwen_tokens=*/false);

  const loom_serve_text_tool_spec_t tools[] = {
      {
          IREE_SV("get_weather"),
          IREE_SV(R"({
            "type": "object",
            "properties": {
              "city": {"type": "string"},
              "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
              "days": {"type": "integer"},
              "note": {"type": ["string", "null"]}
            },
            "required": ["city", "unit"],
            "additionalProperties": false
          })"),
          true,
      },
      {
          IREE_SV("run_cpp"),
          IREE_SV(R"({
            "type": "object",
            "properties": {
              "code": {"type": "string"},
              "flags": {"type": "array", "items": {"type": "integer"}, "minItems": 0, "maxItems": 3}
            },
            "required": ["code"],
            "additionalProperties": false
          })"),
          true,
      },
      {
          IREE_SV("ping"),
          IREE_SV(R"({"type":"object","properties":{},"additionalProperties":false})"),
          true,
      },
  };

  const std::string decls_json = R"([
    {"type":"function","function":{"name":"get_weather","parameters":{
      "type":"object","properties":{
        "city":{"type":"string"},
        "unit":{"type":"string","enum":["celsius","fahrenheit"]},
        "days":{"type":"integer"},
        "note":{"type":["string","null"]}
      },"required":["city","unit"],"additionalProperties":false}}},
    {"type":"function","function":{"name":"run_cpp","parameters":{
      "type":"object","properties":{
        "code":{"type":"string"},
        "flags":{"type":"array","items":{"type":"integer"}}
      },"required":["code"],"additionalProperties":false}}},
    {"type":"function","function":{"name":"ping","parameters":{
      "type":"object","properties":{},"additionalProperties":false}}}
  ])";

  ToolXmlParserHarness xml_parser;
  std::mt19937 rng(987654321u);

  struct ToolCase {
    const char* name;
    loom_serve_text_tool_choice_mode_t mode;
    const char* named;
    bool parallel;
    bool thinking;
    bool use_fallback_vocab;
    bool auto_prefer_tool;
    int runs;
  };
  const ToolCase cases[] = {
      {"required_single", LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED, "", false, false, false, false, 60},
      {"required_parallel_think", LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED, "", true, true, false, false, 50},
      {"named_get_weather", LOOM_SERVE_TEXT_TOOL_CHOICE_NAMED, "get_weather", false, false, false, false, 50},
      {"auto_mixed_think", LOOM_SERVE_TEXT_TOOL_CHOICE_AUTO, "", true, true, false, true, 50},
      {"required_fallback_vocab", LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED, "", false, true, true, false, 40},
  };

  int total_runs = 0;
  int auto_plain_text_count = 0;
  int auto_tool_call_count = 0;

  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    loom_serve_text_grammar_program_t* prog = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_compile_qwen_tools(
        tools, 3, tc.mode, iree_make_cstring_view(tc.named), tc.parallel,
        tc.thinking, /*strict_all_tools=*/true, iree_allocator_system(),
        &prog));
    const TestVocab& tv = tc.use_fallback_vocab ? tv_fallback : tv_qwen;

    for (int r = 0; r < tc.runs; ++r) {
      ++total_runs;
      const bool prefer_tool = tc.auto_prefer_tool && ((r % 2) == 0);
      std::string out = RunRandomWalk(prog, tv, rng, prefer_tool);
      std::string body = tc.thinking ? StripThinking(out) : out;

      std::string xml_part = body;
      if (tc.mode == LOOM_SERVE_TEXT_TOOL_CHOICE_AUTO) {
        size_t pos = body.find("<tool_call>");
        if (pos == std::string::npos) {
          ++auto_plain_text_count;
          EXPECT_TRUE(iree_unicode_utf8_validate(
              iree_make_string_view(body.data(), body.size())));
          continue;
        }
        ++auto_tool_call_count;
        xml_part = body.substr(pos);
      }

      std::string parsed_json;
      IREE_ASSERT_OK(xml_parser.Parse(
          iree_make_string_view(decls_json.data(), decls_json.size()),
          iree_make_string_view(xml_part.data(), xml_part.size()),
          &parsed_json))
          << "tools.parse_xml failed on:\n"
          << xml_part;

      std::vector<ParsedToolCall> calls;
      IREE_ASSERT_OK(iree_json_enumerate_array_typed(
          iree_make_string_view(parsed_json.data(), parsed_json.size()),
          VisitParsedCallArray, &calls));
      ASSERT_GE(calls.size(), 1u);
      if (!tc.parallel) {
        EXPECT_EQ(calls.size(), 1u);
      }

      for (const auto& call : calls) {
        if (tc.mode == LOOM_SERVE_TEXT_TOOL_CHOICE_NAMED) {
          EXPECT_EQ(call.name, tc.named);
        }
        ASSERT_TRUE(IsStrictValidJson(call.arguments))
            << "Invalid tool JSON args: " << call.arguments;
        JsonObjectInspector insp;
        IREE_ASSERT_OK(iree_json_enumerate_object_typed(
            iree_make_string_view(call.arguments.data(), call.arguments.size()),
            VisitInspectObject, &insp));
        EXPECT_FALSE(insp.duplicate);

        if (call.name == "get_weather") {
          EXPECT_TRUE(insp.fields.count("city"));
          EXPECT_TRUE(insp.fields.count("unit"));
          EXPECT_EQ(insp.fields["city"].first, IREE_JSON_VALUE_TYPE_STRING);
          EXPECT_EQ(insp.fields["unit"].first, IREE_JSON_VALUE_TYPE_STRING);
          EXPECT_TRUE(insp.fields["unit"].second == "celsius" ||
                      insp.fields["unit"].second == "fahrenheit")
              << "Bad unit: " << insp.fields["unit"].second;
          if (insp.fields.count("days")) {
            EXPECT_EQ(insp.fields["days"].first, IREE_JSON_VALUE_TYPE_NUMBER);
          }
          if (insp.fields.count("note")) {
            EXPECT_TRUE(insp.fields["note"].first ==
                            IREE_JSON_VALUE_TYPE_STRING ||
                        insp.fields["note"].first == IREE_JSON_VALUE_TYPE_NULL);
          }
          for (const auto& kv : insp.fields) {
            EXPECT_TRUE(kv.first == "city" || kv.first == "unit" ||
                        kv.first == "days" || kv.first == "note");
          }
        } else if (call.name == "run_cpp") {
          EXPECT_TRUE(insp.fields.count("code"));
          EXPECT_EQ(insp.fields["code"].first, IREE_JSON_VALUE_TYPE_STRING);
          if (insp.fields.count("flags")) {
            EXPECT_EQ(insp.fields["flags"].first, IREE_JSON_VALUE_TYPE_ARRAY);
          }
          for (const auto& kv : insp.fields) {
            EXPECT_TRUE(kv.first == "code" || kv.first == "flags");
          }
        } else if (call.name == "ping") {
          EXPECT_TRUE(insp.fields.empty());
        } else {
          ADD_FAILURE() << "Unexpected tool name: " << call.name;
        }
      }
    }
    loom_serve_text_grammar_program_destroy(prog);
  }
  EXPECT_EQ(total_runs, 250);
  EXPECT_GT(auto_plain_text_count, 0);
  EXPECT_GT(auto_tool_call_count, 0);
}

TEST(GrammarRandomizedTest, QwenXmlParityWithImplicitStructuralAndRootAllOf) {
  const std::string implicit_params = R"({
    "type":"object",
    "properties":{
      "scores":{"additionalProperties":{"type":"integer"}},
      "tags":{"minItems":1,"maxItems":2},
      "req_obj":{"required":["k"],"properties":{"k":{"type":"integer"}},"additionalProperties":false}
    },
    "required":["scores","tags","req_obj"],
    "additionalProperties":false
  })";
  const std::string allof_params = R"({
    "$defs":{
      "Base":{
        "type":"object",
        "properties":{
          "limit":{"type":"integer"},
          "flag":{"type":"boolean"}
        },
        "required":["limit","flag"],
        "additionalProperties":false
      }
    },
    "allOf":[
      {"$ref":"#/$defs/Base"},
      {
        "type":"object",
        "properties":{
          "meta":{
            "type":"object",
            "properties":{"k":{"type":"string","enum":["ok"]}},
            "required":["k"],
            "additionalProperties":false
          },
          "label":{"type":"string","enum":["42"]}
        },
        "required":["meta","label"],
        "additionalProperties":false
      }
    ]
  })";
  const loom_serve_text_tool_spec_t tools[] = {
      {IREE_SV("implicit_tool"),
       iree_make_string_view(implicit_params.data(), implicit_params.size()),
       true},
      {IREE_SV("allof_tool"),
       iree_make_string_view(allof_params.data(), allof_params.size()), true},
  };
  const std::string decls =
      std::string(
          R"([{"type":"function","function":{"name":"implicit_tool","parameters":)") +
      implicit_params +
      R"(}},{"type":"function","function":{"name":"allof_tool","parameters":)" +
      allof_params + "}}]";

  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_qwen_tools(
      tools, 2, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED, iree_string_view_empty(),
      /*parallel_tool_calls=*/false, /*allow_thinking=*/false,
      /*strict_all_tools=*/true, iree_allocator_system(), &prog));

  TestVocab tv;
  tv.Init({"{\"a\":1}", "[1]", "{\"k\":2}", "42", "true", "false",
           "{\"k\":\"ok\"}", "<function=implicit_tool>",
           "<function=allof_tool>", "</parameter>", "</function>"},
          /*include_qwen_tokens=*/true);

  ToolXmlParserHarness xml_parser;

  // Deterministic check 1: implicit structural params round-trip as raw JSON
  // (not quoted strings!).
  {
    const std::string mid =
        "\n<function=implicit_tool>\n"
        "<parameter=scores>\n{\"a\":1}\n</parameter>\n"
        "<parameter=tags>\n[1]\n</parameter>\n"
        "<parameter=req_obj>\n{\"k\":2}\n</parameter>\n"
        "</function>\n";
    loom_serve_text_grammar_state_t* st = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_state_create(
        prog, iree_allocator_system(), &st));
    IREE_ASSERT_OK(
        loom_serve_text_grammar_advance(st, tv.index, tv.tool_open_id));
    for (unsigned char b : mid) {
      IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index, b));
    }
    IREE_ASSERT_OK(
        loom_serve_text_grammar_advance(st, tv.index, tv.tool_close_id));
    EXPECT_TRUE(loom_serve_text_grammar_state_is_accepting(st));
    loom_serve_text_grammar_state_destroy(st);

    const std::string xml = "<tool_call>" + mid + "</tool_call>";
    std::string parsed;
    IREE_ASSERT_OK(xml_parser.Parse(
        iree_make_string_view(decls.data(), decls.size()),
        iree_make_string_view(xml.data(), xml.size()), &parsed));
    EXPECT_EQ(
        parsed,
        R"([{"type":"function","function":{"name":"implicit_tool","arguments":"{\"scores\":{\"a\":1},\"tags\":[1],\"req_obj\":{\"k\":2}}"}}])");
  }

  // Deterministic check 2: root allOf + $ref params round-trip with exact JSON
  // types (integer, boolean, object) while string enum "42" remains a string!
  {
    const std::string mid =
        "\n<function=allof_tool>\n"
        "<parameter=limit>\n7\n</parameter>\n"
        "<parameter=flag>\ntrue\n</parameter>\n"
        "<parameter=meta>\n{\"k\":\"ok\"}\n</parameter>\n"
        "<parameter=label>\n42\n</parameter>\n"
        "</function>\n";
    loom_serve_text_grammar_state_t* st = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_state_create(
        prog, iree_allocator_system(), &st));
    IREE_ASSERT_OK(
        loom_serve_text_grammar_advance(st, tv.index, tv.tool_open_id));
    for (unsigned char b : mid) {
      IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index, b));
    }
    IREE_ASSERT_OK(
        loom_serve_text_grammar_advance(st, tv.index, tv.tool_close_id));
    EXPECT_TRUE(loom_serve_text_grammar_state_is_accepting(st));
    loom_serve_text_grammar_state_destroy(st);

    const std::string xml = "<tool_call>" + mid + "</tool_call>";
    std::string parsed;
    IREE_ASSERT_OK(xml_parser.Parse(
        iree_make_string_view(decls.data(), decls.size()),
        iree_make_string_view(xml.data(), xml.size()), &parsed));
    EXPECT_EQ(
        parsed,
        R"([{"type":"function","function":{"name":"allof_tool","arguments":"{\"limit\":7,\"flag\":true,\"meta\":{\"k\":\"ok\"},\"label\":\"42\"}"}}])");
  }

  // Randomized grammar -> tools.parse_xml round-trip verifying exact JSON types!
  std::mt19937 rng(987654u);
  int saw_implicit = 0;
  int saw_allof = 0;
  for (int r = 0; r < 30; ++r) {
    std::string out = RunRandomWalk(prog, tv, rng, /*auto_prefer_tool=*/false);
    std::string parsed;
    IREE_ASSERT_OK(xml_parser.Parse(
        iree_make_string_view(decls.data(), decls.size()),
        iree_make_string_view(out.data(), out.size()), &parsed))
        << "tools.parse_xml failed on:\n"
        << out;
    std::vector<ParsedToolCall> calls;
    IREE_ASSERT_OK(iree_json_enumerate_array_typed(
        iree_make_string_view(parsed.data(), parsed.size()),
        VisitParsedCallArray, &calls));
    ASSERT_EQ(calls.size(), 1u);
    JsonObjectInspector insp;
    IREE_ASSERT_OK(iree_json_enumerate_object_typed(
        iree_make_string_view(calls[0].arguments.data(),
                              calls[0].arguments.size()),
        VisitInspectObject, &insp));
    EXPECT_FALSE(insp.duplicate);
    if (calls[0].name == "implicit_tool") {
      ++saw_implicit;
      ASSERT_TRUE(insp.fields.count("scores"));
      EXPECT_EQ(insp.fields["scores"].first, IREE_JSON_VALUE_TYPE_OBJECT)
          << calls[0].arguments;
      ASSERT_TRUE(insp.fields.count("tags"));
      EXPECT_EQ(insp.fields["tags"].first, IREE_JSON_VALUE_TYPE_ARRAY)
          << calls[0].arguments;
      ASSERT_TRUE(insp.fields.count("req_obj"));
      EXPECT_EQ(insp.fields["req_obj"].first, IREE_JSON_VALUE_TYPE_OBJECT)
          << calls[0].arguments;
    } else if (calls[0].name == "allof_tool") {
      ++saw_allof;
      ASSERT_TRUE(insp.fields.count("limit"));
      EXPECT_EQ(insp.fields["limit"].first, IREE_JSON_VALUE_TYPE_NUMBER)
          << calls[0].arguments;
      ASSERT_TRUE(insp.fields.count("flag"));
      EXPECT_TRUE(insp.fields["flag"].first == IREE_JSON_VALUE_TYPE_TRUE ||
                  insp.fields["flag"].first == IREE_JSON_VALUE_TYPE_FALSE)
          << calls[0].arguments;
      ASSERT_TRUE(insp.fields.count("meta"));
      EXPECT_EQ(insp.fields["meta"].first, IREE_JSON_VALUE_TYPE_OBJECT)
          << calls[0].arguments;
      ASSERT_TRUE(insp.fields.count("label"));
      EXPECT_EQ(insp.fields["label"].first, IREE_JSON_VALUE_TYPE_STRING)
          << calls[0].arguments;
      EXPECT_EQ(insp.fields["label"].second, "42");
    } else {
      ADD_FAILURE() << "Unexpected tool name: " << calls[0].name;
    }
  }
  EXPECT_GT(saw_implicit, 0);
  EXPECT_GT(saw_allof, 0);

  loom_serve_text_grammar_program_destroy(prog);
}

TEST(GrammarRandomizedTest, PostJsonClosingMaskTransitionsToEosOnly) {
  TestVocab tv;
  tv.Init({"\n\n", "   ", "\n  ", "{\"a\":1}"}, /*include_qwen_tokens=*/true);

  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false})"),
      /*allow_thinking=*/false, iree_allocator_system(), &prog));
  loom_serve_text_grammar_state_t* st = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_state_create(
      prog, iree_allocator_system(), &st));

  // Feed `{"a":1}` byte-by-byte via single-byte tokens.
  const std::string json = "{\"a\":1}";
  for (unsigned char ch : json) {
    IREE_ASSERT_OK(
        loom_serve_text_grammar_advance(st, tv.index, static_cast<int32_t>(ch)));
  }

  const size_t words = tv.index->mask_words;
  std::vector<uint32_t> mask(words, 0);
  uint32_t allowed = 0;
  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv.index, mask.data(),
                                                      &allowed));
  // Immediately after '}': ONLY EOS and single '\n' are allowed; space, "\n\n",
  // "   ", and "\n  " are all disallowed.
  const int32_t eos = tv.index->eos_token;
  auto bit = [&](int32_t id) {
    return (mask[static_cast<size_t>(id) / 32] >>
            (static_cast<size_t>(id) % 32)) &
           1u;
  };
  EXPECT_EQ(bit(eos), 1u);
  EXPECT_EQ(bit(static_cast<int32_t>('\n')), 1u);
  EXPECT_EQ(bit(static_cast<int32_t>(' ')), 0u);
  EXPECT_EQ(allowed, 2u);

  // After one trailing '\n', mask MUST be strictly EOS-only (allowed == 1).
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, tv.index,
                                                 static_cast<int32_t>('\n')));
  IREE_ASSERT_OK(loom_serve_text_grammar_compute_mask(st, tv.index, mask.data(),
                                                      &allowed));
  EXPECT_EQ(allowed, 1u);
  EXPECT_EQ(bit(eos), 1u);
  EXPECT_EQ(bit(static_cast<int32_t>('\n')), 0u);

  loom_serve_text_grammar_state_destroy(st);
  loom_serve_text_grammar_program_destroy(prog);
}

//===----------------------------------------------------------------------===//
// 248,077-Token Qwen-Scale Bitmask Latency Benchmark
//===----------------------------------------------------------------------===//

TEST(GrammarBenchmarkTest, BitmaskLatency248KVocab) {
  constexpr size_t kVocabSize = 248077;
  iree_allocator_t alloc = iree_allocator_system();
  iree_tokenizer_vocab_builder_t* vb = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_vocab_builder_allocate(kVocabSize, alloc, &vb));

  for (int b = 0; b < 256; ++b) {
    std::string raw(1, static_cast<char>(b));
    std::string bl = EncodeByteLevel(raw);
    IREE_ASSERT_OK(iree_tokenizer_vocab_builder_add_token(
        vb, iree_make_string_view(bl.data(), bl.size()), 0.0,
        IREE_TOKENIZER_TOKEN_ATTR_NONE));
  }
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
    if ((id & 511) == 7) raw.append("</parameter>");
    std::string bl = EncodeByteLevel(raw);
    IREE_ASSERT_OK(iree_tokenizer_vocab_builder_add_token(
        vb, iree_make_string_view(bl.data(), bl.size()), 0.0,
        IREE_TOKENIZER_TOKEN_ATTR_NONE));
  }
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
      vocab, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT, alloc, &model));
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(alloc, &decoder));
  iree_tokenizer_builder_t tb;
  iree_tokenizer_builder_initialize(alloc, &tb);
  iree_tokenizer_builder_set_vocab(&tb, vocab);
  iree_tokenizer_builder_set_model(&tb, model);
  iree_tokenizer_builder_set_decoder(&tb, decoder);
  iree_tokenizer_t* tok = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_builder_build(&tb, &tok));
  iree_tokenizer_builder_deinitialize(&tb);

  loom_serve_text_vocab_index_t* vidx = nullptr;
  IREE_ASSERT_OK(
      loom_serve_text_vocab_index_create(tok, kVocabSize, 248076, alloc, &vidx));

  std::vector<uint32_t> mask(vidx->mask_words);
  auto bench = [&](const char* label, loom_serve_text_grammar_state_t* st,
                   int iters) {
    std::vector<double> us;
    us.reserve(static_cast<size_t>(iters));
    uint32_t allowed = 0;
    // Warmup
    IREE_CHECK_OK(
        loom_serve_text_grammar_compute_mask(st, vidx, mask.data(), &allowed));
    for (int i = 0; i < iters; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      IREE_CHECK_OK(loom_serve_text_grammar_compute_mask(st, vidx, mask.data(),
                                                         &allowed));
      auto t1 = std::chrono::steady_clock::now();
      us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(us.begin(), us.end());
    double p50 = us[us.size() / 2];
    double p95 = us[(us.size() * 95) / 100];
    double max_v = us.back();
    fprintf(stderr,
            "[BENCH 248K] %-28s allowed=%6u  p50=%7.1f us  p95=%7.1f us  max=%7.1f us\n",
            label, allowed, p50, p95, max_v);
    EXPECT_GE(allowed, 1u);
  };

  // 1. JSON Schema grammar with thinking
  loom_serve_text_grammar_program_t* json_prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]},"temp":{"type":"integer"}},"required":["city","unit","temp"],"additionalProperties":false})"),
      /*allow_thinking=*/true, alloc, &json_prog));
  loom_serve_text_grammar_state_t* st = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_state_create(json_prog, alloc, &st));

  bench("THINK_BODY", st, 50);
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, vidx, 248069));  // </think>
  bench("JSON_STRUCT_OPEN_BRACE", st, 50);
  for (char c : std::string("{\"city\":\"")) {
    IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, vidx, (unsigned char)c));
  }
  bench("JSON_STRING_BODY(utf8=0)", st, 50);
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, vidx, 0xC3));  // lead of 'à'
  bench("JSON_STRING_BODY(mid-UTF8)", st, 50);
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, vidx, 0xA0));  // complete 'à'
  for (char c : std::string("\",\"unit\":\"")) {
    IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, vidx, (unsigned char)c));
  }
  bench("JSON_ENUM_STATE", st, 50);
  for (char c : std::string("celsius\",\"temp\":")) {
    IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, vidx, (unsigned char)c));
  }
  bench("JSON_INTEGER_STATE", st, 50);
  loom_serve_text_grammar_state_destroy(st);
  loom_serve_text_grammar_program_destroy(json_prog);

  // 2. Qwen XML strict tools (AUTO + XML_STRING_BODY kmp=0 & kmp=7)
  const loom_serve_text_tool_spec_t tool = {
      IREE_SV("run_code"),
      IREE_SV(R"({"type":"object","properties":{"code":{"type":"string"},"count":{"type":"integer"}},"required":["code"],"additionalProperties":false})"),
      true,
  };
  loom_serve_text_grammar_program_t* xml_prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_qwen_tools(
      &tool, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_AUTO, iree_string_view_empty(),
      true, false, true, alloc, &xml_prog));
  IREE_ASSERT_OK(loom_serve_text_grammar_state_create(xml_prog, alloc, &st));

  bench("AUTO_TEXT_BEFORE_TOOL", st, 50);
  IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, vidx, 248058));  // <tool_call>
  bench("XML_STRUCT_FUNCTION", st, 50);
  for (char c : std::string("\n<function=run_code>\n<parameter=code>\n")) {
    IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, vidx, (unsigned char)c));
  }
  bench("XML_STRING_BODY(kmp=0)", st, 50);
  for (char c : std::string("</param")) {
    IREE_ASSERT_OK(loom_serve_text_grammar_advance(st, vidx, (unsigned char)c));
  }
  bench("XML_STRING_BODY(kmp=7)", st, 50);

  loom_serve_text_grammar_state_destroy(st);
  loom_serve_text_grammar_program_destroy(xml_prog);
  loom_serve_text_vocab_index_destroy(vidx);
  iree_tokenizer_free(tok);
}

}  // namespace
