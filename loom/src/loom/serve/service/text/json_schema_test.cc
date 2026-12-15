// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/json_schema.h"

#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

bool Matches(const loom_serve_text_grammar_program_t* prog,
             const std::string& text) {
  bool matched = false;
  IREE_CHECK_OK(loom_serve_text_grammar_matches_bytes(
      prog, iree_make_string_view(text.data(), text.size()),
      iree_allocator_system(), &matched));
  return matched;
}

TEST(JsonSchemaTest, GenericJsonObjectWithAndWithoutThinking) {
  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_object(
      /*allow_thinking=*/false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "{}"));
  EXPECT_TRUE(Matches(prog, R"({"a": 1, "b": [true, false, null, "città"], "c": {"k": -3.14e+2}})"));
  EXPECT_FALSE(Matches(prog, "[]"));
  EXPECT_FALSE(Matches(prog, "\"hello\""));
  EXPECT_FALSE(Matches(prog, "123"));
  EXPECT_FALSE(Matches(prog, "{\"a\": 1,}"));
  EXPECT_FALSE(Matches(prog, "{\"a\": 01}"));
  loom_serve_text_grammar_program_destroy(prog);

  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_object(
      /*allow_thinking=*/true, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "Thinking about Milano...</think>\n\n{\"city\":\"Milano\"}"));
  EXPECT_TRUE(Matches(prog, "</think>\n{\"ok\":true}"));
  EXPECT_FALSE(Matches(prog, "{\"city\":\"Milano\"}"));
  EXPECT_FALSE(Matches(prog, "Only thoughts without close"));
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(JsonSchemaTest, PrimitivesAndNumbers) {
  loom_serve_text_grammar_program_t* prog = nullptr;

  // Integer
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"integer"})"), false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "0"));
  EXPECT_TRUE(Matches(prog, "-0"));
  EXPECT_TRUE(Matches(prog, "42"));
  EXPECT_TRUE(Matches(prog, "-1234567890"));
  EXPECT_FALSE(Matches(prog, "01"));
  EXPECT_FALSE(Matches(prog, "-01"));
  EXPECT_FALSE(Matches(prog, "3.14"));
  EXPECT_FALSE(Matches(prog, "\"42\""));
  loom_serve_text_grammar_program_destroy(prog);

  // Number
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"number"})"), false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "0"));
  EXPECT_TRUE(Matches(prog, "-0.5"));
  EXPECT_TRUE(Matches(prog, "1.25e-10"));
  EXPECT_TRUE(Matches(prog, "6.022E+23"));
  EXPECT_FALSE(Matches(prog, ".5"));
  EXPECT_FALSE(Matches(prog, "1."));
  EXPECT_FALSE(Matches(prog, "1e"));
  EXPECT_FALSE(Matches(prog, "NaN"));
  loom_serve_text_grammar_program_destroy(prog);

  // Boolean & Null
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"boolean"})"), false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "true"));
  EXPECT_TRUE(Matches(prog, "false"));
  EXPECT_FALSE(Matches(prog, "null"));
  EXPECT_FALSE(Matches(prog, "TRUE"));
  loom_serve_text_grammar_program_destroy(prog);

  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"null"})"), false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "null"));
  EXPECT_FALSE(Matches(prog, "false"));
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(JsonSchemaTest, ObjectsRequiredOptionalAndAdditionalProperties) {
  // Required + optional, strict additionalProperties: false
  const char* schema_strict = R"({
    "type": "object",
    "properties": {
      "opt0": {"type": "string"},
      "req1": {"type": "integer"},
      "opt2": {"type": "boolean"}
    },
    "required": ["req1"],
    "additionalProperties": false
  })";
  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      iree_make_cstring_view(schema_strict), false, iree_allocator_system(),
      &prog));
  EXPECT_TRUE(Matches(prog, R"({"req1": 7})"));
  EXPECT_TRUE(Matches(prog, R"({"opt0": "ciao", "req1": 7})"));
  EXPECT_TRUE(Matches(prog, R"({"req1": 7, "opt2": true})"));
  EXPECT_TRUE(Matches(prog, R"({"opt0": "ciao", "req1": 7, "opt2": false})"));
  EXPECT_FALSE(Matches(prog, R"({})"));
  EXPECT_FALSE(Matches(prog, R"({"opt0": "ciao"})"));
  EXPECT_FALSE(Matches(prog, R"({"req1": 7, "extra": 1})"));
  EXPECT_FALSE(Matches(prog, R"({"req1": 7, "req1": 8})"));
  loom_serve_text_grammar_program_destroy(prog);

  // Empty properties with additionalProperties: false -> {} only
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"object","properties":{},"additionalProperties":false})"),
      false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "{}"));
  EXPECT_TRUE(Matches(prog, "{ \n }"));
  EXPECT_FALSE(Matches(prog, R"({"a":1})"));
  loom_serve_text_grammar_program_destroy(prog);

  // additionalProperties: true
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"object","properties":{"id":{"type":"integer"}},"required":["id"],"additionalProperties":true})"),
      false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, R"({"id":1})"));
  EXPECT_TRUE(Matches(prog, R"({"id":1,"any":"value","nested":[1,2]})"));
  EXPECT_FALSE(Matches(prog, R"({"any":"value"})"));
  loom_serve_text_grammar_program_destroy(prog);

  // additionalProperties: sub-schema (map<string, integer>)
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"object","additionalProperties":{"type":"integer"}})"),
      false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "{}"));
  EXPECT_TRUE(Matches(prog, R"({"a":1,"b":-2})"));
  EXPECT_FALSE(Matches(prog, R"({"a":"not_an_int"})"));
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(JsonSchemaTest, ArraysItemsPrefixItemsAndBounds) {
  loom_serve_text_grammar_program_t* prog = nullptr;

  // Homogeneous with minItems & maxItems
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3})"),
      false, iree_allocator_system(), &prog));
  EXPECT_FALSE(Matches(prog, "[]"));
  EXPECT_TRUE(Matches(prog, "[1]"));
  EXPECT_TRUE(Matches(prog, "[1, 2]"));
  EXPECT_TRUE(Matches(prog, "[1, 2, 3]"));
  EXPECT_FALSE(Matches(prog, "[1, 2, 3, 4]"));
  EXPECT_FALSE(Matches(prog, R"(["x"])"));
  loom_serve_text_grammar_program_destroy(prog);

  // Tuple via prefixItems + items: false
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"array","prefixItems":[{"type":"string"},{"type":"integer"}],"items":false,"minItems":2})"),
      false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, R"(["Milano", 22])"));
  EXPECT_FALSE(Matches(prog, R"(["Milano"])"));
  EXPECT_FALSE(Matches(prog, R"(["Milano", 22, true])"));
  EXPECT_FALSE(Matches(prog, R"([22, "Milano"])"));
  loom_serve_text_grammar_program_destroy(prog);

  // prefixItems + trailing items schema
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"array","prefixItems":[{"type":"string"}],"items":{"type":"boolean"},"minItems":1,"maxItems":3})"),
      false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, R"(["head"])"));
  EXPECT_TRUE(Matches(prog, R"(["head", true])"));
  EXPECT_TRUE(Matches(prog, R"(["head", true, false])"));
  EXPECT_FALSE(Matches(prog, R"(["head", true, false, true])"));
  EXPECT_FALSE(Matches(prog, R"(["head", 123])"));
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(JsonSchemaTest, StringsEnumConstLengthAndPattern) {
  loom_serve_text_grammar_program_t* prog = nullptr;

  // enum + const
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"string","enum":["celsius","fahrenheit"]})"), false,
      iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, R"("celsius")"));
  EXPECT_TRUE(Matches(prog, R"("fahrenheit")"));
  EXPECT_FALSE(Matches(prog, R"("kelvin")"));
  loom_serve_text_grammar_program_destroy(prog);

  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"const":"fixed_value"})"), false, iree_allocator_system(),
      &prog));
  EXPECT_TRUE(Matches(prog, R"("fixed_value")"));
  EXPECT_FALSE(Matches(prog, R"("other")"));
  loom_serve_text_grammar_program_destroy(prog);

  // minLength & maxLength (including Italian multi-byte UTF-8 codepoints!)
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"string","minLength":2,"maxLength":5})"), false,
      iree_allocator_system(), &prog));
  EXPECT_FALSE(Matches(prog, R"("")"));
  EXPECT_FALSE(Matches(prog, R"("a")"));
  EXPECT_TRUE(Matches(prog, R"("è!")"));
  EXPECT_TRUE(Matches(prog, "\"citt\xC3\xA0\""));  // 5 codepoints: c-i-t-t-à!
  EXPECT_FALSE(Matches(prog, R"("abcdef")"));
  loom_serve_text_grammar_program_destroy(prog);

  // Regex pattern: date + character classes + quantifiers + grouping + alternation
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"string","pattern":"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"})"),
      false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, R"("2026-12-15")"));
  EXPECT_FALSE(Matches(prog, R"("26-12-15")"));
  EXPECT_FALSE(Matches(prog, R"("2026/12/15")"));
  loom_serve_text_grammar_program_destroy(prog);

  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"string","pattern":"^(IT|US)-\\d{2,4}-[a-z_]+$"})"),
      false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, R"("IT-42-milano_nord")"));
  EXPECT_TRUE(Matches(prog, R"("US-1234-a")"));
  EXPECT_FALSE(Matches(prog, R"("FR-42-paris")"));
  EXPECT_FALSE(Matches(prog, R"("IT-1-x")"));
  EXPECT_FALSE(Matches(prog, R"("IT-12345-x")"));
  loom_serve_text_grammar_program_destroy(prog);

  // Negated char class [^0-9]+
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"string","pattern":"^[^0-9]+$"})"), false,
      iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "\"citt\xC3\xA0\""));
  EXPECT_FALSE(Matches(prog, R"("abc1")"));
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(JsonSchemaTest, TypeUnionsAnyOfOneOfAndRecursiveDefsRef) {
  loom_serve_text_grammar_program_t* prog = nullptr;

  // Type union ["string", "null"]
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":["string","null"]})"), false, iree_allocator_system(),
      &prog));
  EXPECT_TRUE(Matches(prog, R"("hello")"));
  EXPECT_TRUE(Matches(prog, "null"));
  EXPECT_FALSE(Matches(prog, "123"));
  loom_serve_text_grammar_program_destroy(prog);

  // anyOf / oneOf
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"oneOf":[{"type":"object","properties":{"kind":{"const":"a"},"v":{"type":"integer"}},"required":["kind","v"]},{"type":"object","properties":{"kind":{"const":"b"},"s":{"type":"string"}},"required":["kind","s"]}]})"),
      false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, R"({"kind":"a","v":10})"));
  EXPECT_TRUE(Matches(prog, R"({"kind":"b","s":"ciao"})"));
  EXPECT_FALSE(Matches(prog, R"({"kind":"a","s":"ciao"})"));
  loom_serve_text_grammar_program_destroy(prog);

  // Recursive $defs + $ref (linked list)
  const char* linked_list_schema = R"({
    "$defs": {
      "Node": {
        "type": "object",
        "properties": {
          "val": {"type": "integer"},
          "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
        },
        "required": ["val", "next"],
        "additionalProperties": false
      }
    },
    "$ref": "#/$defs/Node"
  })";
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      iree_make_cstring_view(linked_list_schema), false,
      iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, R"({"val":1,"next":null})"));
  EXPECT_TRUE(Matches(prog, R"({"val":1,"next":{"val":2,"next":{"val":3,"next":null}}})"));
  EXPECT_FALSE(Matches(prog, R"({"val":1})"));
  EXPECT_FALSE(Matches(prog, R"({"val":"bad","next":null})"));
  loom_serve_text_grammar_program_destroy(prog);

  // Legacy "#/definitions/..."
  const char* definitions_schema = R"({
    "definitions": {
      "Item": {"type": "object", "properties": {"x": {"type": "boolean"}}, "required": ["x"]}
    },
    "type": "array",
    "items": {"$ref": "#/definitions/Item"}
  })";
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      iree_make_cstring_view(definitions_schema), false,
      iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, R"([{"x":true},{"x":false}])"));
  EXPECT_FALSE(Matches(prog, R"([{"x":1}])"));
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(JsonSchemaTest, RejectsInvalidSchemas) {
  const char* invalid_schemas[] = {
      "",                                                         // empty
      "{not json",                                                // malformed JSON
      "[]",                                                       // non-object root
      "123",                                                      // non-object root
      R"({"type":"float"})",                                      // unknown type
      R"({"type":123})",                                          // non-string type
      R"({"type":[]})",                                           // empty type array
      R"({"$ref":"#/$defs/Missing"})",                            // missing $ref
      R"({"$ref":"http://example.com/a.json"})",                  // external $ref
      R"({"$defs":{"A":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"})", // unguarded cycle
      R"({"$defs":{"A":{"anyOf":[{"$ref":"#/$defs/B"},{"type":"string"}]},"B":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"})", // indirect unguarded cycle
      R"({"type":"string","minLength":-1})",                      // negative minLength
      R"({"type":"string","minLength":5,"maxLength":2})",         // min > max
      R"({"type":"array","minItems":-1})",                        // negative minItems
      R"({"type":"array","minItems":4,"maxItems":2})",            // min > max
      R"({"enum":[]})",                                           // empty enum
      R"({"enum":"not_array"})",                                  // non-array enum
      R"({"type":"object","properties":[]})",                     // non-object properties
      R"({"type":"object","required":[123]})",                    // non-string required
      R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["missing"],"additionalProperties":false})", // unsatisfiable required
      R"({"type":"string","pattern":"[unclosed"})",               // malformed regex
      R"({"type":"string","pattern":"(unclosed"})",               // malformed regex
      R"({"type":"string","pattern":"a{5,2}"})",                  // invalid quantifier range
      R"({"type":"string","pattern":"*invalid"})",                // dangling quantifier
      R"({"anyOf":[]})",                                          // empty anyOf
      R"({"type":"object","properties":{}} trailing)",            // trailing garbage
  };
  for (const char* s : invalid_schemas) {
    SCOPED_TRACE(s);
    loom_serve_text_grammar_program_t* prog = nullptr;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_grammar_compile_json_schema(
            iree_make_cstring_view(s), false, iree_allocator_system(), &prog));
    EXPECT_EQ(prog, nullptr);
  }
}

TEST(JsonSchemaTest, QwenXmlToolsModesAndStringWithLessThan) {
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
          IREE_SV("run_code"),
          IREE_SV(R"({
            "type": "object",
            "properties": {
              "code": {"type": "string"}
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

  // 1. REQUIRED + parallel_tool_calls=false
  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_qwen_tools(
      tools, 3, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED, iree_string_view_empty(),
      /*parallel_tool_calls=*/false, /*allow_thinking=*/false,
      /*strict_all_tools=*/true, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(
      prog,
      "<tool_call>\n<function=get_weather>\n"
      "<parameter=city>\nMilano, citt\xC3\xA0 bella\n</parameter>\n"
      "<parameter=unit>\ncelsius\n</parameter>\n"
      "<parameter=days>\n3\n</parameter>\n"
      "<parameter=note>\nnull\n</parameter>\n"
      "</function>\n</tool_call>"));
  // XML string body MUST allow '<' such as C++ templates & comparisons!
  EXPECT_TRUE(Matches(
      prog,
      "<tool_call>\n<function=run_code>\n"
      "<parameter=code>\nstd::vector<int> v; if (a < b) return 1;\n</parameter>\n"
      "</function>\n</tool_call>"));
  // Zero-arg tool
  EXPECT_TRUE(Matches(
      prog, "<tool_call>\n<function=ping>\n</function>\n</tool_call>"));
  // Plain text rejected in REQUIRED mode
  EXPECT_FALSE(Matches(prog, "Just answering in plain text."));
  // Invalid enum value rejected
  EXPECT_FALSE(Matches(
      prog,
      "<tool_call>\n<function=get_weather>\n"
      "<parameter=city>\nMilano\n</parameter>\n"
      "<parameter=unit>\nkelvin\n</parameter>\n"
      "</function>\n</tool_call>"));
  // Missing required parameter rejected
  EXPECT_FALSE(Matches(
      prog,
      "<tool_call>\n<function=get_weather>\n"
      "<parameter=city>\nMilano\n</parameter>\n"
      "</function>\n</tool_call>"));
  // Second tool call rejected when parallel_tool_calls=false
  EXPECT_FALSE(Matches(
      prog,
      "<tool_call>\n<function=ping>\n</function>\n</tool_call>\n"
      "<tool_call>\n<function=ping>\n</function>\n</tool_call>"));
  loom_serve_text_grammar_program_destroy(prog);

  // 2. NAMED + parallel_tool_calls=false + allow_thinking=true
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_qwen_tools(
      tools, 3, LOOM_SERVE_TEXT_TOOL_CHOICE_NAMED, IREE_SV("run_code"),
      /*parallel_tool_calls=*/false, /*allow_thinking=*/true,
      /*strict_all_tools=*/true, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(
      prog,
      "Devo eseguire il codice.</think>\n\n"
      "<tool_call>\n<function=run_code>\n"
      "<parameter=code>\nif (x < y && y > 0) {}\n</parameter>\n"
      "</function>\n</tool_call>"));
  // Calling another declared tool is rejected in NAMED mode!
  EXPECT_FALSE(Matches(
      prog,
      "Thoughts.</think>\n\n"
      "<tool_call>\n<function=ping>\n</function>\n</tool_call>"));
  loom_serve_text_grammar_program_destroy(prog);

  // 3. AUTO + parallel_tool_calls=true + allow_thinking=true
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_qwen_tools(
      tools, 3, LOOM_SERVE_TEXT_TOOL_CHOICE_AUTO, iree_string_view_empty(),
      /*parallel_tool_calls=*/true, /*allow_thinking=*/true,
      /*strict_all_tools=*/false, iree_allocator_system(), &prog));
  // Pure text answer allowed after </think>!
  EXPECT_TRUE(Matches(prog, "Ragiono...</think>\n\nCiao da Milano!"));
  // Preamble text + TWO parallel tool calls allowed!
  EXPECT_TRUE(Matches(
      prog,
      "Ragiono...</think>\n\nControllo subito.\n"
      "<tool_call>\n<function=ping>\n</function>\n</tool_call>\n"
      "<tool_call>\n<function=get_weather>\n"
      "<parameter=city>\nRoma\n</parameter>\n"
      "<parameter=unit>\nfahrenheit\n</parameter>\n"
      "</function>\n</tool_call>"));
  // Invalid tool call after <tool_call> rejected!
  EXPECT_FALSE(Matches(
      prog,
      "Ragiono...</think>\n\n"
      "<tool_call>\n<function=unknown_fn>\n</function>\n</tool_call>"));
  loom_serve_text_grammar_program_destroy(prog);

  // 4. Negative validation on tool_choice
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_qwen_tools(
          nullptr, 0, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED,
          iree_string_view_empty(), true, false, true, iree_allocator_system(),
          &prog));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_qwen_tools(
          tools, 3, LOOM_SERVE_TEXT_TOOL_CHOICE_NAMED, IREE_SV("nonexistent"),
          true, false, true, iree_allocator_system(), &prog));
}

TEST(JsonSchemaTest, QwenToolsMixedStrictAndRefAndNullableConstrainedAnyOf) {
  const loom_serve_text_tool_spec_t tools[] = {
      {
          IREE_SV("schedule"),
          IREE_SV(R"({
            "$defs": {
              "Unit": {"type": "string", "enum": ["sec", "min"]}
            },
            "type": "object",
            "properties": {
              "unit": {"$ref": "#/$defs/Unit"},
              "mode": {"anyOf": [{"type": "string", "enum": ["fast", "slow"]}, {"type": "null"}]},
              "limit": {"anyOf": [{"type": "string", "enum": ["auto"]}, {"type": "integer"}]}
            },
            "required": ["unit"],
            "additionalProperties": false
          })"),
          true,
      },
      {
          IREE_SV("freeform"),
          IREE_SV(R"({"type":"object"})"),
          false,
      },
  };

  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_qwen_tools(
      tools, 2, LOOM_SERVE_TEXT_TOOL_CHOICE_AUTO, iree_string_view_empty(),
      /*parallel_tool_calls=*/true, /*allow_thinking=*/false,
      /*strict_all_tools=*/false, iree_allocator_system(), &prog));

  // Strict tool with $ref enum + nullable constrained anyOf + string|int anyOf.
  // Note: for mixed string|integer union, tool_xml.c always quotes non-null
  // values as strings, so XML grammar permits ONLY the string branch ("auto"),
  // NOT "42" (which tool_xml.c would emit as schema-violating string "42").
  EXPECT_TRUE(Matches(
      prog,
      "<tool_call>\n<function=schedule>\n"
      "<parameter=unit>\nsec\n</parameter>\n"
      "<parameter=mode>\nfast\n</parameter>\n"
      "<parameter=limit>\nauto\n</parameter>\n"
      "</function>\n</tool_call>"));
  EXPECT_TRUE(Matches(
      prog,
      "<tool_call>\n<function=schedule>\n"
      "<parameter=unit>\nmin\n</parameter>\n"
      "<parameter=mode>\nnull\n</parameter>\n"
      "<parameter=limit>\nauto\n</parameter>\n"
      "</function>\n</tool_call>"));
  // Mixed string|int union MUST NOT emit 42 in XML (tool_xml quotes it!).
  EXPECT_FALSE(Matches(
      prog,
      "<tool_call>\n<function=schedule>\n"
      "<parameter=unit>\nsec\n</parameter>\n"
      "<parameter=limit>\n42\n</parameter>\n"
      "</function>\n</tool_call>"));
  // Invalid $ref enum value rejected!
  EXPECT_FALSE(Matches(
      prog,
      "<tool_call>\n<function=schedule>\n"
      "<parameter=unit>\nhour\n</parameter>\n"
      "</function>\n</tool_call>"));
  // Invalid anyOf branch value rejected!
  EXPECT_FALSE(Matches(
      prog,
      "<tool_call>\n<function=schedule>\n"
      "<parameter=unit>\nsec\n</parameter>\n"
      "<parameter=mode>\nturbo\n</parameter>\n"
      "</function>\n</tool_call>"));
  EXPECT_FALSE(Matches(
      prog,
      "<tool_call>\n<function=schedule>\n"
      "<parameter=unit>\nsec\n</parameter>\n"
      "<parameter=limit>\nnot_a_number\n</parameter>\n"
      "</function>\n</tool_call>"));

  // Non-strict tool in mixed AUTO mode accepts arbitrary XML parameters.
  EXPECT_TRUE(Matches(
      prog,
      "<tool_call>\n<function=freeform>\n"
      "<parameter=any_key>\nanything < 100\n</parameter>\n"
      "</function>\n</tool_call>"));
  loom_serve_text_grammar_program_destroy(prog);

  // Unresolved $ref in strict XML tool parameter is rejected cleanly.
  const loom_serve_text_tool_spec_t bad_ref_tool = {
      IREE_SV("broken"),
      IREE_SV(R"({"type":"object","properties":{"x":{"$ref":"#/$defs/Nope"}},"required":["x"]})"),
      true,
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_qwen_tools(
          &bad_ref_tool, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED,
          iree_string_view_empty(), false, false, true, iree_allocator_system(),
          &prog));
}

TEST(JsonSchemaTest, ExponentialRefDagCompletesFast) {
  // 30-level binary $ref DAG: D0 -> anyOf[D1, D1], ..., D29 -> string enum.
  // Without memoization, traversing this DAG takes 2^30 (~10^9) steps.
  std::string defs = "\"D30\":{\"type\":\"string\",\"enum\":[\"ok\"]}";
  for (int i = 29; i >= 0; --i) {
    defs += ",\"D" + std::to_string(i) + "\":{\"anyOf\":[{\"$ref\":\"#/$defs/D" +
            std::to_string(i + 1) + "\"},{\"$ref\":\"#/$defs/D" +
            std::to_string(i + 1) + "\"}]}";
  }
  const std::string tool_schema =
      "{\"$defs\":{" + defs +
      "},\"type\":\"object\",\"properties\":{\"x\":{\"$ref\":\"#/$defs/D0\"}},"
      "\"required\":[\"x\"],\"additionalProperties\":false}";
  const loom_serve_text_tool_spec_t tool = {
      IREE_SV("dag_tool"),
      iree_make_string_view(tool_schema.data(), tool_schema.size()),
      true,
  };
  loom_serve_text_grammar_program_t* prog = nullptr;
  iree_status_t st = loom_serve_text_grammar_compile_qwen_tools(
      &tool, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED, iree_string_view_empty(),
      false, false, true, iree_allocator_system(), &prog);
  // Must either compile cleanly with memoization OR reject with INVALID_ARGUMENT,
  // never hang exponentially or return RESOURCE_EXHAUSTED!
  if (iree_status_is_ok(st)) {
    EXPECT_TRUE(Matches(
        prog,
        "<tool_call>\n<function=dag_tool>\n<parameter=x>\nok\n</parameter>\n"
        "</function>\n</tool_call>"));
    EXPECT_FALSE(Matches(
        prog,
        "<tool_call>\n<function=dag_tool>\n<parameter=x>\nbad\n</parameter>\n"
        "</function>\n</tool_call>"));
    loom_serve_text_grammar_program_destroy(prog);
  } else {
    EXPECT_EQ(iree_status_code(st), IREE_STATUS_INVALID_ARGUMENT);
    iree_status_free(st);
  }
}

TEST(JsonSchemaTest, TwoHundredOptionalPropertiesAndFanoutRejection) {
  // 1. 200-optional-property JSON object schema MUST allow closing '}' after
  //    the very first property (no active-state truncation!).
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
  EXPECT_TRUE(Matches(prog, "{}"));
  EXPECT_TRUE(Matches(prog, R"({"p0":1})"));
  EXPECT_TRUE(Matches(prog, R"({"p0":1,"p199":2})"));
  EXPECT_TRUE(Matches(prog, R"({"p199":9})"));
  EXPECT_FALSE(Matches(prog, R"({"p0":1,})"));
  loom_serve_text_grammar_program_destroy(prog);

  // 2. 200-optional-parameter Qwen XML tool schema MUST allow closing
  //    </function> right after p0!
  const loom_serve_text_tool_spec_t big_tool = {
      IREE_SV("big"),
      iree_make_string_view(obj_schema.data(), obj_schema.size()),
      true,
  };
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_qwen_tools(
      &big_tool, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED,
      iree_string_view_empty(), false, false, true, iree_allocator_system(),
      &prog));
  EXPECT_TRUE(Matches(
      prog, "<tool_call>\n<function=big>\n</function>\n</tool_call>"));
  EXPECT_TRUE(Matches(
      prog,
      "<tool_call>\n<function=big>\n<parameter=p0>\n1\n</parameter>\n"
      "</function>\n</tool_call>"));
  EXPECT_TRUE(Matches(
      prog,
      "<tool_call>\n<function=big>\n<parameter=p0>\n1\n</parameter>\n"
      "<parameter=p199>\n2\n</parameter>\n</function>\n</tool_call>"));
  loom_serve_text_grammar_program_destroy(prog);

  // 3. >256 enum / union / tool fanouts fail cleanly with INVALID_ARGUMENT
  //    instead of silently truncating trailing alternatives!
  std::string big_enum = "{\"type\":\"string\",\"enum\":[";
  for (int i = 0; i < 260; ++i) {
    if (i > 0) big_enum += ",";
    big_enum += "\"v" + std::to_string(i) + "\"";
  }
  big_enum += "]}";
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          iree_make_string_view(big_enum.data(), big_enum.size()), false,
          iree_allocator_system(), &prog));

  std::string big_union = "{\"anyOf\":[";
  for (int i = 0; i < 260; ++i) {
    if (i > 0) big_union += ",";
    big_union += "{\"const\":\"u" + std::to_string(i) + "\"}";
  }
  big_union += "]}";
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          iree_make_string_view(big_union.data(), big_union.size()), false,
          iree_allocator_system(), &prog));

  std::vector<std::string> tool_names(260);
  std::vector<loom_serve_text_tool_spec_t> many_tools(260);
  for (int i = 0; i < 260; ++i) {
    tool_names[i] = "fn_" + std::to_string(i);
    many_tools[i] = {
        iree_make_string_view(tool_names[i].data(), tool_names[i].size()),
        IREE_SV(R"({"type":"object","properties":{},"additionalProperties":false})"),
        true,
    };
  }
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_qwen_tools(
          many_tools.data(), many_tools.size(),
          LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED, iree_string_view_empty(), false,
          false, true, iree_allocator_system(), &prog));
}

TEST(JsonSchemaTest, XmlParityForbidsCloseTagInJsonAndFixesNullableAndFraming) {
  // 1. XML-embedded JSON object/array MUST forbid literal "</parameter>"
  //    inside JSON strings, while still allowing "a < b", "\u003c/parameter>",
  //    and "<\/parameter>".
  const loom_serve_text_tool_spec_t tool = {
      IREE_SV("submit"),
      IREE_SV(R"({
        "type": "object",
        "properties": {
          "payload": {
            "type": "object",
            "properties": {
              "text": {"type": "string"},
              "bounded": {"type": "string", "minLength": 1, "maxLength": 20}
            },
            "required": ["text"],
            "additionalProperties": false
          },
          "nullable_enum": {"type": ["string", "null"], "enum": ["a", "b"]},
          "cr_enum": {"type": "string", "enum": ["foo\r", "bar\n"]},
          "implicit_obj": {"properties": {"k": {"type": "integer"}}, "required": ["k"], "additionalProperties": false}
        },
        "required": ["payload"],
        "additionalProperties": false
      })"),
      true,
  };
  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_qwen_tools(
      &tool, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED, iree_string_view_empty(),
      false, false, true, iree_allocator_system(), &prog));

  EXPECT_TRUE(Matches(
      prog,
      "<tool_call>\n<function=submit>\n"
      "<parameter=payload>\n{\"text\":\"a < b and \\u003c/parameter> and <\\/parameter>\"}\n</parameter>\n"
      "<parameter=implicit_obj>\n{\"k\":5}\n</parameter>\n"
      "</function>\n</tool_call>"));
  // Literal </parameter> inside XML-embedded JSON string MUST be rejected!
  EXPECT_FALSE(Matches(
      prog,
      "<tool_call>\n<function=submit>\n"
      "<parameter=payload>\n{\"text\":\"oops </parameter> break\"}\n</parameter>\n"
      "</function>\n</tool_call>"));
  // Implicit object without explicit "type" MUST reject non-JSON plain text!
  EXPECT_FALSE(Matches(
      prog,
      "<tool_call>\n<function=submit>\n"
      "<parameter=payload>\n{\"text\":\"ok\"}\n</parameter>\n"
      "<parameter=implicit_obj>\nnot_json\n</parameter>\n"
      "</function>\n</tool_call>"));
  // type: ["string","null"] + enum: ["a","b"] MUST NOT allow "null"!
  EXPECT_FALSE(Matches(
      prog,
      "<tool_call>\n<function=submit>\n"
      "<parameter=payload>\n{\"text\":\"ok\"}\n</parameter>\n"
      "<parameter=nullable_enum>\nnull\n</parameter>\n"
      "</function>\n</tool_call>"));
  // Enum "foo\r" MUST NOT allow bare trailing '\n' (which tool_xml strips as \r\n)!
  EXPECT_FALSE(Matches(
      prog,
      "<tool_call>\n<function=submit>\n"
      "<parameter=payload>\n{\"text\":\"ok\"}\n</parameter>\n"
      "<parameter=cr_enum>\nfoo\r\n</parameter>\n"
      "</function>\n</tool_call>"));
  // Enum "foo\r" with no trailing '\n' or "\r\n" framing IS allowed!
  EXPECT_TRUE(Matches(
      prog,
      "<tool_call>\n<function=submit>\n"
      "<parameter=payload>\n{\"text\":\"ok\"}\n</parameter>\n"
      "<parameter=cr_enum>\nfoo\r</parameter>\n"
      "</function>\n</tool_call>"));
  loom_serve_text_grammar_program_destroy(prog);

  // XML pattern containing literal '<' (could form </parameter>) rejected!
  const loom_serve_text_tool_spec_t bad_pat_tool = {
      IREE_SV("bad_pat"),
      IREE_SV(R"({"type":"object","properties":{"s":{"type":"string","pattern":"^</parameter>$"}},"required":["s"]})"),
      true,
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_qwen_tools(
          &bad_pat_tool, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED,
          iree_string_view_empty(), false, false, true, iree_allocator_system(),
          &prog));

  // XML pattern with \r uses lossless \n...\r\n framing!
  const loom_serve_text_tool_spec_t cr_pat_tool = {
      IREE_SV("cr_pat"),
      IREE_SV(R"({"type":"object","properties":{"s":{"type":"string","pattern":"^foo\\r$"}},"required":["s"],"additionalProperties":false})"),
      true,
  };
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_qwen_tools(
      &cr_pat_tool, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED,
      iree_string_view_empty(), false, false, true, iree_allocator_system(),
      &prog));
  EXPECT_TRUE(Matches(
      prog,
      "<tool_call>\n<function=cr_pat>\n<parameter=s>\nfoo\r\r\n</parameter>\n"
      "</function>\n</tool_call>"));
  EXPECT_FALSE(Matches(
      prog,
      "<tool_call>\n<function=cr_pat>\n<parameter=s>\nfoo\r\n</parameter>\n"
      "</function>\n</tool_call>"));
  loom_serve_text_grammar_program_destroy(prog);

  // XML parameter name with '\n' and XML enum with NUL '\u0000' rejected!
  const loom_serve_text_tool_spec_t bad_param_name = {
      IREE_SV("fn"),
      IREE_SV(R"({"type":"object","properties":{"a\nb":{"type":"string"}}})"),
      true,
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_qwen_tools(
          &bad_param_name, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED,
          iree_string_view_empty(), false, false, true, iree_allocator_system(),
          &prog));

  const loom_serve_text_tool_spec_t nul_enum_tool = {
      IREE_SV("fn"),
      IREE_SV(R"({"type":"object","properties":{"s":{"type":"string","enum":["a\u0000b"]}}})"),
      true,
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_qwen_tools(
          &nul_enum_tool, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED,
          iree_string_view_empty(), false, false, true, iree_allocator_system(),
          &prog));
}

TEST(JsonSchemaTest, IntegerTruncationLengthCapsAndInvalidArgumentErrors) {
  loom_serve_text_grammar_program_t* prog = nullptr;
  // 64-to-32-bit truncation attacks and maxLength > 256 MUST return INVALID_ARGUMENT!
  const char* bad_bounds[] = {
      R"({"type":"array","items":{"type":"integer"},"minItems":4294967296})",
      R"({"type":"array","items":{"type":"integer"},"maxItems":4294967297})",
      R"({"type":"string","minLength":4294967296})",
      R"({"type":"string","maxLength":500})",
      R"({"type":"string","maxLength":4294967297})",
  };
  for (const char* s : bad_bounds) {
    SCOPED_TRACE(s);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_grammar_compile_json_schema(
            iree_make_cstring_view(s), false, iree_allocator_system(), &prog));
  }

  // Deeply nested JSON (> 128 levels) MUST return INVALID_ARGUMENT (not RESOURCE_EXHAUSTED)!
  std::string deep;
  for (int i = 0; i < 140; ++i) deep += "{\"a\":";
  deep += "1";
  for (int i = 0; i < 140; ++i) deep += "}";
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          iree_make_string_view(deep.data(), deep.size()), false,
          iree_allocator_system(), &prog));

  // > 256 properties and > 256 $defs MUST return INVALID_ARGUMENT (not RESOURCE_EXHAUSTED)!
  std::string many_props = "{\"type\":\"object\",\"properties\":{";
  for (int i = 0; i < 260; ++i) {
    if (i > 0) many_props += ",";
    many_props += "\"k" + std::to_string(i) + "\":{\"type\":\"integer\"}";
  }
  many_props += "}}";
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          iree_make_string_view(many_props.data(), many_props.size()), false,
          iree_allocator_system(), &prog));

  std::string many_defs = "{\"$defs\":{";
  for (int i = 0; i < 260; ++i) {
    if (i > 0) many_defs += ",";
    many_defs += "\"D" + std::to_string(i) + "\":{\"type\":\"integer\"}";
  }
  many_defs += "},\"type\":\"integer\"}";
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          iree_make_string_view(many_defs.data(), many_defs.size()), false,
          iree_allocator_system(), &prog));
}

TEST(JsonSchemaTest, RegexCorrectnessEscapesUnicodeClassesAndAnchors) {
  loom_serve_text_grammar_program_t* prog = nullptr;
  // Unsupported escapes and mid-branch anchors and negated non-ASCII classes rejected.
  const char* invalid_regexes[] = {
      R"({"type":"string","pattern":"\\bword\\b"})",
      R"({"type":"string","pattern":"\\Bfoo"})",
      R"({"type":"string","pattern":"(a)\\1"})",
      R"({"type":"string","pattern":"\\x41"})",
      R"({"type":"string","pattern":"\\u00e0"})",
      R"({"type":"string","pattern":"\\p{L}"})",
      R"({"type":"string","pattern":"[^à]+"})",
      R"({"type":"string","pattern":"a^b"})",
      R"({"type":"string","pattern":"a$b"})",
      R"({"type":"string","pattern":"(a^)b"})",
  };
  for (const char* s : invalid_regexes) {
    SCOPED_TRACE(s);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_grammar_compile_json_schema(
            iree_make_cstring_view(s), false, iree_allocator_system(), &prog));
  }

  // Positive Unicode/Italian character class [a-zàèéìòù]+ MUST work accurately!
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV("{\"type\":\"string\",\"pattern\":\"^[a-z\xC3\xA0\xC3\xA8\xC3\xA9\xC3\xAC\xC3\xB2\xC3\xB9]+$\"}"),
      false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "\"citt\xC3\xA0\""));
  EXPECT_TRUE(Matches(prog, "\"perch\xC3\xA9\""));
  EXPECT_TRUE(Matches(prog, "\"pi\xC3\xB9\""));
  EXPECT_FALSE(Matches(prog, "\"\xC3\xA7\""));  // 'ç' not in class!
  EXPECT_FALSE(Matches(prog, "\"123\""));
  loom_serve_text_grammar_program_destroy(prog);
}

TEST(JsonSchemaTest, AllOfNullableNumericBoundsAdditionalDefaultAndValidation) {
  loom_serve_text_grammar_program_t* prog = nullptr;

  // 1. Single-element allOf (Pydantic v2 style) + merged multi-object allOf.
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({
        "$defs": {
          "Base": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
        },
        "allOf": [
          {"$ref": "#/$defs/Base"},
          {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"], "additionalProperties": false}
        ]
      })"),
      false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, R"({"id":1,"name":"ok"})"));
  EXPECT_FALSE(Matches(prog, R"({"id":1})"));
  EXPECT_FALSE(Matches(prog, R"({"id":1,"name":"ok","extra":true})"));
  loom_serve_text_grammar_program_destroy(prog);

  // Unmergeable allOf rejected cleanly (not silently degraded to {}).
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          IREE_SV(R"({"allOf":[{"type":"string","minLength":2},{"type":"string","pattern":"^a"}]})"),
          false, iree_allocator_system(), &prog));

  // 2. OpenAPI nullable: true in JSON and XML.
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"integer","nullable":true,"minimum":1,"maximum":100})"),
      false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "42"));
  EXPECT_TRUE(Matches(prog, "null"));
  EXPECT_FALSE(Matches(prog, "\"42\""));
  loom_serve_text_grammar_program_destroy(prog);

  // Invalid numeric bounds rejected (including +/-Inf and mixed inclusive/exclusive).
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          IREE_SV(R"({"type":"integer","minimum":"bad"})"), false,
          iree_allocator_system(), &prog));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          IREE_SV(R"({"type":"integer","minimum":10,"maximum":5})"), false,
          iree_allocator_system(), &prog));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          IREE_SV(R"({"type":"number","minimum":1e500})"), false,
          iree_allocator_system(), &prog));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          IREE_SV(R"({"type":"number","maximum":-1e500})"), false,
          iree_allocator_system(), &prog));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          IREE_SV(R"({"type":"number","minimum":5,"exclusiveMaximum":5})"),
          false, iree_allocator_system(), &prog));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          IREE_SV(R"({"type":"number","minimum":6,"exclusiveMaximum":5})"),
          false, iree_allocator_system(), &prog));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          IREE_SV(R"({"type":"number","exclusiveMinimum":5,"maximum":5})"),
          false, iree_allocator_system(), &prog));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_json_schema(
          IREE_SV(R"({"type":"number","exclusiveMinimum":6,"maximum":5})"),
          false, iree_allocator_system(), &prog));
  // Valid mixed inclusive/exclusive bounds succeed.
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"number","minimum":4,"exclusiveMaximum":5})"), false,
      iree_allocator_system(), &prog));
  loom_serve_text_grammar_program_destroy(prog);
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"number","exclusiveMinimum":4,"maximum":5})"), false,
      iree_allocator_system(), &prog));
  loom_serve_text_grammar_program_destroy(prog);

  // 3. Omitted additionalProperties defaults to true (required key absent from
  //    properties is valid!).
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a","b"]})"),
      false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, R"({"a":1,"b":"anything"})"));
  EXPECT_TRUE(Matches(prog, R"({"a":1,"b":2,"c":true})"));
  EXPECT_FALSE(Matches(prog, R"({"a":1})"));
  loom_serve_text_grammar_program_destroy(prog);

  // 4. Lone surrogate \uD800 rejected in JSON strings; valid surrogate pair accepted!
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"string"})"), false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, R"("\u00e0")"));
  EXPECT_TRUE(Matches(prog, R"("\uD83D\uDE00")"));
  EXPECT_FALSE(Matches(prog, R"("\uD800")"));
  EXPECT_FALSE(Matches(prog, R"("\uDC00")"));
  loom_serve_text_grammar_program_destroy(prog);

  // 5. Duplicate tool names, invalid choice_mode, control chars in names/enums,
  //    and non-string typed additionalProperties in Qwen XML tools rejected!
  const loom_serve_text_tool_spec_t dup_tools[] = {
      {IREE_SV("dup"), IREE_SV(R"({"type":"object"})"), true},
      {IREE_SV("dup"), IREE_SV(R"({"type":"object"})"), true},
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_qwen_tools(
          dup_tools, 2, LOOM_SERVE_TEXT_TOOL_CHOICE_AUTO,
          iree_string_view_empty(), true, false, true, iree_allocator_system(),
          &prog));

  const loom_serve_text_tool_spec_t ok_tool = {
      IREE_SV("ok"), IREE_SV(R"({"type":"object"})"), true};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_qwen_tools(
          &ok_tool, 1, static_cast<loom_serve_text_tool_choice_mode_t>(99),
          iree_string_view_empty(), true, false, true, iree_allocator_system(),
          &prog));

  const loom_serve_text_tool_spec_t nl_name_tool = {
      IREE_SV("bad\nname"), IREE_SV(R"({"type":"object"})"), true};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_qwen_tools(
          &nl_name_tool, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED,
          iree_string_view_empty(), false, false, true, iree_allocator_system(),
          &prog));

  const loom_serve_text_tool_spec_t typed_addl_tool = {
      IREE_SV("map_int"),
      IREE_SV(R"({"type":"object","additionalProperties":{"type":"integer"}})"),
      true,
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_compile_qwen_tools(
          &typed_addl_tool, 1, LOOM_SERVE_TEXT_TOOL_CHOICE_REQUIRED,
          iree_string_view_empty(), false, false, true, iree_allocator_system(),
          &prog));
}

TEST(JsonSchemaTest, JsonWrapperBoundsTrailingWhitespaceAndForcesEos) {
  // Both json_object and json_schema (with and without thinking) must bound
  // trailing whitespace to at most a single optional newline before EOS so
  // models cannot loop indefinitely on whitespace after closing '}'.
  loom_serve_text_grammar_program_t* prog = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_object(
      /*allow_thinking=*/false, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "{}"));
  EXPECT_TRUE(Matches(prog, "{}\n"));
  EXPECT_FALSE(Matches(prog, "{} "));
  EXPECT_FALSE(Matches(prog, "{}\n\n"));
  EXPECT_FALSE(Matches(prog, "{}\n\n   "));
  loom_serve_text_grammar_program_destroy(prog);

  IREE_ASSERT_OK(loom_serve_text_grammar_compile_json_schema(
      IREE_SV(R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})"),
      /*allow_thinking=*/true, iree_allocator_system(), &prog));
  EXPECT_TRUE(Matches(prog, "done</think>\n\n{\"ok\":true}"));
  EXPECT_TRUE(Matches(prog, "done</think>\n\n{\"ok\":true}\n"));
  EXPECT_FALSE(Matches(prog, "done</think>\n\n{\"ok\":true}\n\n"));
  EXPECT_FALSE(Matches(prog, "done</think>\n\n{\"ok\":true}   "));
  loom_serve_text_grammar_program_destroy(prog);
}

}  // namespace
