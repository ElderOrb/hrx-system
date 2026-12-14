// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/npu/xdna_offload.h"
#include "loom/serve/service/text/epoch.h"
#include "loom/serve/service/text/heartbeat.h"
#include "loom/serve/service/text/packing.h"
#include "loom/service/text/statistics.h"

namespace {

class Epoch : public loom_serve_text_epoch_t {
 public:
  explicit Epoch(iree_host_size_t capacity) {
    IREE_CHECK_OK(loom_serve_text_epoch_initialize(
        capacity, iree_allocator_system(), this));
  }
  ~Epoch() { loom_serve_text_epoch_deinitialize(this); }
  Epoch(const Epoch&) = delete;
  Epoch& operator=(const Epoch&) = delete;
};

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    const char* existing = std::getenv(name);
    if (existing != nullptr) {
      had_old_ = true;
      old_value_ = existing;
    }
    if (value != nullptr) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }
  ~ScopedEnvVar() {
    if (had_old_) {
      setenv(name_.c_str(), old_value_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_old_ = false;
  std::string old_value_;
};

struct ScheduleStats {
  size_t eligible_epochs = 0;
  size_t eligible_tokens = 0;
  size_t paired_epochs = 0;
  size_t bypass_continuation_tokens = 0;
  size_t bypass_below_min_tokens = 0;
  size_t other_bypass_tokens = 0;
};

ScheduleStats RunLonePromptSchedule(size_t prompt_len, size_t chunk_size,
                                    size_t cont_epochs, size_t pause_tail,
                                    bool suppress,
                                    uint32_t min_tokens = 512) {
  std::vector<int32_t> prompt(prompt_len, 7);
  const loom_serve_text_epoch_options_t options = {
      .model_mode = LOOM_SERVE_TEXT_MODE_GENERATE,
      .context_capacity = 1048576,
      .chunk_size = chunk_size,
      .continuation_epochs = cont_epochs,
      .draft_depth = 15,
      .schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
      .packing_mode = LOOM_SERVICE_TEXT_PACKING_MIXED,
      .token_capacity = chunk_size,
      .span_capacity = 8,
      .npu_suppress_prefill_pairing = suppress,
      .npu_min_tokens = min_tokens,
  };
  Epoch epoch(8);
  ScheduleStats stats;
  size_t pos = 0;
  while (pos < prompt_len) {
    const size_t pause = (pause_tail && pos < prompt_len - pause_tail)
                             ? (prompt_len - pause_tail - pos)
                             : 0;
    const loom_serve_text_epoch_row_t row = {
        .input_tokens = prompt.data() + pos,
        .input_count = prompt_len - pos,
        .input_offset = pos,
        .input_pause = pause,
        .output_count = 256,
        .position = pos,
    };
    const loom_serve_ready_span_t ready = {prompt_len - pos, 1, pause};
    loom_serve_packed_span_t scheduled = {};
    const loom_serve_packing_plan_t plan = loom_serve_pack_spans(
        1, &ready, chunk_size, 8, chunk_size, 0, &scheduled);
    EXPECT_EQ(plan.span_count, 1u);
    loom_serve_text_continuation_t continuation = {};
    loom_serve_text_epoch_prepare(&options, &row, 1, &plan, &scheduled, &epoch,
                                  &continuation);
    EXPECT_EQ(epoch.count, 1u);
    EXPECT_TRUE(epoch.prefill[0]);
    EXPECT_EQ(epoch.proposal_count, 0u);
    EXPECT_EQ(epoch.continued_prefill_count, epoch.continuation_token_count);

    const size_t consumed = epoch.input_count + epoch.continued_prefill_count;
    EXPECT_GT(consumed, 0u);
    EXPECT_LE(pos + consumed, prompt_len);

    if (continuation.span_count > 0) {
      ++stats.paired_epochs;
      EXPECT_EQ(epoch.device_epochs, 2u);
    } else {
      EXPECT_EQ(epoch.device_epochs, 1u);
    }

    const loom_serve_text_npu_eligibility_t eligibility =
        loom_serve_text_classify_npu_epoch(LOOM_NPU_MODE_AUTO,
                                           /*npu_healthy=*/true, &epoch,
                                           &continuation, min_tokens);
    switch (eligibility) {
      case LOOM_NPU_ELIGIBLE:
        ++stats.eligible_epochs;
        stats.eligible_tokens += consumed;
        break;
      case LOOM_NPU_BYPASS_CONTINUATION:
        stats.bypass_continuation_tokens += consumed;
        break;
      case LOOM_NPU_BYPASS_BELOW_MIN_TOKENS:
        stats.bypass_below_min_tokens += consumed;
        break;
      default:
        stats.other_bypass_tokens += consumed;
        break;
    }
    pos += consumed;
  }
  return stats;
}

size_t RunDecodeStepDeviceEpochs(size_t cont_epochs, size_t draft_depth,
                                 bool suppress,
                                 loom_serve_text_npu_eligibility_t* out_class) {
  const size_t width = draft_depth + 1;
  const loom_serve_text_epoch_options_t options = {
      .model_mode = LOOM_SERVE_TEXT_MODE_GENERATE,
      .context_capacity = 1048576,
      .chunk_size = 4096,
      .continuation_epochs = cont_epochs,
      .draft_depth = draft_depth,
      .schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
      .packing_mode = LOOM_SERVICE_TEXT_PACKING_MIXED,
      .token_capacity = 4096,
      .span_capacity = 8,
      .npu_suppress_prefill_pairing = suppress,
      .npu_min_tokens = 512,
  };
  const loom_serve_text_epoch_row_t row = {
      .input_tokens = nullptr,
      .input_count = 0,
      .output_count = 256,
      .position = 4096,
      .token = 42,
  };
  const loom_serve_ready_span_t ready = {width, width, 0};
  loom_serve_packed_span_t scheduled = {};
  const loom_serve_packing_plan_t plan =
      loom_serve_pack_spans(1, &ready, 4096, 8, 4096, 0, &scheduled);
  EXPECT_EQ(plan.span_count, 1u);
  Epoch epoch(8);
  loom_serve_text_continuation_t continuation = {};
  loom_serve_text_epoch_prepare(&options, &row, 1, &plan, &scheduled, &epoch,
                                &continuation);
  if (out_class != nullptr) {
    *out_class = loom_serve_text_classify_npu_epoch(
        LOOM_NPU_MODE_AUTO, /*npu_healthy=*/true, &epoch, &continuation, 512);
  }
  return epoch.device_epochs;
}

loom_serve_text_npu_eligibility_t ClassifyLonePrefill(
    size_t token_count, bool finishing_with_select, uint32_t min_tokens = 512,
    loom_npu_mode_t mode = LOOM_NPU_MODE_AUTO, bool healthy = true,
    size_t cont_epochs = 2, bool suppress = true) {
  const size_t total_input =
      finishing_with_select ? token_count : (token_count + 4096);
  std::vector<int32_t> prompt(total_input, 11);
  const loom_serve_text_epoch_options_t options = {
      .model_mode = LOOM_SERVE_TEXT_MODE_GENERATE,
      .context_capacity = 1048576,
      .chunk_size = token_count,
      .continuation_epochs = cont_epochs,
      .draft_depth = 15,
      .schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
      .packing_mode = LOOM_SERVICE_TEXT_PACKING_MIXED,
      .token_capacity = token_count,
      .span_capacity = 8,
      .npu_suppress_prefill_pairing = suppress,
      .npu_min_tokens = min_tokens,
  };
  const loom_serve_text_epoch_row_t row = {
      .input_tokens = prompt.data(),
      .input_count = total_input,
      .output_count = 256,
      .position = 0,
  };
  const loom_serve_ready_span_t ready = {total_input, 1, 0};
  loom_serve_packed_span_t scheduled = {};
  const loom_serve_packing_plan_t plan = loom_serve_pack_spans(
      1, &ready, token_count, 8, token_count, 0, &scheduled);
  EXPECT_EQ(plan.span_count, 1u);
  EXPECT_EQ(scheduled.token_count, token_count);
  Epoch epoch(8);
  loom_serve_text_continuation_t continuation = {};
  loom_serve_text_epoch_prepare(&options, &row, 1, &plan, &scheduled, &epoch,
                                &continuation);
  if (finishing_with_select) {
    EXPECT_TRUE(iree_any_bit_set(epoch.spans[0].flags,
                                 LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT));
  } else {
    EXPECT_FALSE(iree_any_bit_set(epoch.spans[0].flags,
                                  LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT));
  }
  return loom_serve_text_classify_npu_epoch(mode, healthy, &epoch,
                                            &continuation, min_tokens);
}

loom_serve_text_npu_eligibility_t ClassifyMixedPrefillPlusDecode(
    size_t prefill_tokens, size_t draft_depth = 0,
    size_t* out_device_epochs = nullptr) {
  std::vector<int32_t> prompt(prefill_tokens * 2, 13);
  const size_t decode_width = draft_depth + 1;
  const loom_serve_text_epoch_options_t options = {
      .model_mode = LOOM_SERVE_TEXT_MODE_GENERATE,
      .context_capacity = 1048576,
      .chunk_size = prefill_tokens,
      .continuation_epochs = 2,
      .draft_depth = draft_depth,
      .schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
      .packing_mode = LOOM_SERVICE_TEXT_PACKING_MIXED,
      .token_capacity = prefill_tokens + decode_width,
      .span_capacity = 8,
      .npu_suppress_prefill_pairing = true,
      .npu_min_tokens = 512,
  };
  const loom_serve_ready_span_t ready[] = {
      {prompt.size(), 1, 0},
      {decode_width, decode_width, 0},
  };
  loom_serve_packed_span_t scheduled[2] = {};
  const loom_serve_packing_plan_t plan = loom_serve_pack_spans(
      2, ready, options.token_capacity, 8, prefill_tokens, 0, scheduled);
  EXPECT_EQ(plan.span_count, 2u);
  loom_serve_text_epoch_row_t rows[2] = {};
  for (size_t i = 0; i < plan.span_count; ++i) {
    if (scheduled[i].row_index == 0) {
      rows[i] = {
          .input_tokens = prompt.data(),
          .input_count = prompt.size(),
          .output_count = 256,
          .position = 0,
      };
    } else {
      rows[i] = {
          .input_tokens = nullptr,
          .input_count = 0,
          .output_count = 256,
          .position = 128,
          .token = 99,
      };
    }
  }
  Epoch epoch(8);
  loom_serve_text_continuation_t continuation = {};
  loom_serve_text_epoch_prepare(&options, rows, 2, &plan, scheduled, &epoch,
                                &continuation);
  if (out_device_epochs != nullptr) {
    *out_device_epochs = epoch.device_epochs;
  }
  return loom_serve_text_classify_npu_epoch(
      LOOM_NPU_MODE_AUTO, /*npu_healthy=*/true, &epoch, &continuation, 512);
}

TEST(NpuSchedulerTest,
     LonePrefillSuppressesPairingAcrossAllNineCellsWhileDecodeKeepsPairing) {
  for (size_t prompt : {16384u, 32768u, 65536u}) {
    for (size_t chunk : {2048u, 4096u, 16384u}) {
      SCOPED_TRACE(::testing::Message()
                   << "prompt=" << prompt << " chunk=" << chunk);

      // Suppressed with pause_tail=64: every prefill chunk before the 64-token
      // prefix-cache tail is unpaired and NPU-eligible.
      const auto suppressed_tail =
          RunLonePromptSchedule(prompt, chunk, /*cont_epochs=*/2,
                                /*pause_tail=*/64, /*suppress=*/true);
      EXPECT_EQ(suppressed_tail.eligible_tokens, prompt - 64u);
      EXPECT_EQ(suppressed_tail.bypass_below_min_tokens, 64u);
      EXPECT_EQ(suppressed_tail.bypass_continuation_tokens, 0u);
      EXPECT_EQ(suppressed_tail.other_bypass_tokens, 0u);
      EXPECT_EQ(suppressed_tail.paired_epochs, 0u);

      // Suppressed with pause_tail=0: 100% of prompt tokens are NPU-eligible,
      // including the final chunk carrying SELECT.
      const auto suppressed_no_tail =
          RunLonePromptSchedule(prompt, chunk, /*cont_epochs=*/2,
                                /*pause_tail=*/0, /*suppress=*/true);
      EXPECT_EQ(suppressed_no_tail.eligible_tokens, prompt);
      EXPECT_EQ(suppressed_no_tail.bypass_below_min_tokens, 0u);
      EXPECT_EQ(suppressed_no_tail.bypass_continuation_tokens, 0u);
      EXPECT_EQ(suppressed_no_tail.other_bypass_tokens, 0u);
      EXPECT_EQ(suppressed_no_tail.paired_epochs, 0u);

      // Unsuppressed stock baseline matches Rev 2 scheduler-results.txt:
      // only prompt == chunk avoids pairing; all multi-chunk prompts pair.
      const auto stock_tail =
          RunLonePromptSchedule(prompt, chunk, /*cont_epochs=*/2,
                                /*pause_tail=*/64, /*suppress=*/false);
      if (prompt == chunk) {
        EXPECT_EQ(stock_tail.eligible_tokens, prompt - 64u);
        EXPECT_EQ(stock_tail.bypass_continuation_tokens, 0u);
        EXPECT_EQ(stock_tail.paired_epochs, 0u);
      } else {
        EXPECT_EQ(stock_tail.eligible_tokens, 0u);
        EXPECT_EQ(stock_tail.bypass_continuation_tokens, prompt - 64u);
        EXPECT_EQ(stock_tail.paired_epochs, (prompt / chunk) / 2u);
      }
      EXPECT_EQ(stock_tail.bypass_below_min_tokens, 64u);
      EXPECT_EQ(stock_tail.other_bypass_tokens, 0u);

      const auto stock_no_tail =
          RunLonePromptSchedule(prompt, chunk, /*cont_epochs=*/2,
                                /*pause_tail=*/0, /*suppress=*/false);
      if (prompt == chunk) {
        EXPECT_EQ(stock_no_tail.eligible_tokens, prompt);
        EXPECT_EQ(stock_no_tail.bypass_continuation_tokens, 0u);
        EXPECT_EQ(stock_no_tail.paired_epochs, 0u);
      } else {
        EXPECT_EQ(stock_no_tail.eligible_tokens, 0u);
        EXPECT_EQ(stock_no_tail.bypass_continuation_tokens, prompt);
        EXPECT_EQ(stock_no_tail.paired_epochs, (prompt / chunk) / 2u);
      }
      EXPECT_EQ(stock_no_tail.bypass_below_min_tokens, 0u);
    }
  }

  // Speculative decode keeps continuation_epochs=2 pairing intact even when
  // lone-prefill pairing suppression is enabled.
  loom_serve_text_npu_eligibility_t decode_class = LOOM_NPU_ELIGIBLE;
  EXPECT_EQ(RunDecodeStepDeviceEpochs(/*cont_epochs=*/2, /*draft_depth=*/15,
                                      /*suppress=*/true, &decode_class),
            2u);
  EXPECT_EQ(decode_class, LOOM_NPU_BYPASS_SPECULATIVE);
  EXPECT_EQ(RunDecodeStepDeviceEpochs(/*cont_epochs=*/2, /*draft_depth=*/15,
                                      /*suppress=*/false, &decode_class),
            2u);
  EXPECT_EQ(decode_class, LOOM_NPU_BYPASS_SPECULATIVE);

  // Boundary checks: 511 bypasses; 512 and 513 are eligible; 4096 prefill +
  // 1 decode row bypasses as multi_span.
  EXPECT_EQ(ClassifyLonePrefill(511, /*finishing_with_select=*/true),
            LOOM_NPU_BYPASS_BELOW_MIN_TOKENS);
  EXPECT_EQ(ClassifyLonePrefill(512, /*finishing_with_select=*/true),
            LOOM_NPU_ELIGIBLE);
  EXPECT_EQ(ClassifyLonePrefill(513, /*finishing_with_select=*/true),
            LOOM_NPU_ELIGIBLE);
  EXPECT_EQ(ClassifyLonePrefill(511, /*finishing_with_select=*/false, 512,
                                LOOM_NPU_MODE_AUTO, true, /*cont_epochs=*/1),
            LOOM_NPU_BYPASS_BELOW_MIN_TOKENS);
  EXPECT_EQ(ClassifyLonePrefill(512, /*finishing_with_select=*/false),
            LOOM_NPU_ELIGIBLE);
  EXPECT_EQ(ClassifyLonePrefill(513, /*finishing_with_select=*/false),
            LOOM_NPU_ELIGIBLE);
  EXPECT_EQ(ClassifyMixedPrefillPlusDecode(4096), LOOM_NPU_BYPASS_MULTI_SPAN);
}

TEST(NpuSchedulerTest,
     DefaultMinTokensAndSelectVsDecodeAndShortChunkPreservation) {
  // Zero npu_min_tokens defaults to 512 in both suppression and classification.
  EXPECT_EQ(ClassifyLonePrefill(511, /*finishing_with_select=*/true,
                                /*min_tokens=*/0),
            LOOM_NPU_BYPASS_BELOW_MIN_TOKENS);
  EXPECT_EQ(ClassifyLonePrefill(512, /*finishing_with_select=*/true,
                                /*min_tokens=*/0),
            LOOM_NPU_ELIGIBLE);
  EXPECT_EQ(ClassifyLonePrefill(512, /*finishing_with_select=*/false,
                                /*min_tokens=*/0),
            LOOM_NPU_ELIGIBLE);

  // Custom min_tokens=1024 raises the threshold cleanly.
  EXPECT_EQ(ClassifyLonePrefill(512, /*finishing_with_select=*/true,
                                /*min_tokens=*/1024),
            LOOM_NPU_BYPASS_BELOW_MIN_TOKENS);
  EXPECT_EQ(ClassifyLonePrefill(1024, /*finishing_with_select=*/true,
                                /*min_tokens=*/1024),
            LOOM_NPU_ELIGIBLE);

  // Intermediate prefill chunk strictly below npu_min_tokens must NOT suppress
  // continuation pairing (remains 2 device epochs -> BYPASS_CONTINUATION).
  EXPECT_EQ(ClassifyLonePrefill(511, /*finishing_with_select=*/false,
                                /*min_tokens=*/512, LOOM_NPU_MODE_AUTO, true,
                                /*cont_epochs=*/2, /*suppress=*/true),
            LOOM_NPU_BYPASS_CONTINUATION);

  // Lone ordinary (non-speculative) decode row (input_count == 0,
  // prefill[0] == false) must NEVER be eligible, even with min_tokens == 1.
  const loom_serve_text_epoch_options_t decode_options = {
      .model_mode = LOOM_SERVE_TEXT_MODE_GENERATE,
      .context_capacity = 4096,
      .chunk_size = 512,
      .continuation_epochs = 1,
      .draft_depth = 0,
      .schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
      .packing_mode = LOOM_SERVICE_TEXT_PACKING_MIXED,
      .token_capacity = 512,
      .span_capacity = 4,
      .npu_suppress_prefill_pairing = true,
      .npu_min_tokens = 1,
  };
  const loom_serve_text_epoch_row_t decode_row = {
      .input_tokens = nullptr,
      .input_count = 0,
      .output_count = 8,
      .position = 100,
      .token = 77,
  };
  const loom_serve_ready_span_t decode_ready = {1, 1, 0};
  loom_serve_packed_span_t decode_scheduled = {};
  const loom_serve_packing_plan_t decode_plan =
      loom_serve_pack_spans(1, &decode_ready, 512, 4, 512, 0, &decode_scheduled);
  Epoch decode_epoch(4);
  loom_serve_text_continuation_t decode_cont = {};
  loom_serve_text_epoch_prepare(&decode_options, &decode_row, 1, &decode_plan,
                                &decode_scheduled, &decode_epoch, &decode_cont);
  EXPECT_FALSE(decode_epoch.prefill[0]);
  EXPECT_EQ(loom_serve_text_classify_npu_epoch(LOOM_NPU_MODE_AUTO,
                                               /*npu_healthy=*/true,
                                               &decode_epoch, &decode_cont, 1),
            LOOM_NPU_BYPASS_MIXED);
}

TEST(NpuSchedulerTest, AllBypassReasonsAndNonSuppressionInvariants) {
  // 1. BYPASS_MODE_OFF takes precedence over unhealthy and eligible epochs.
  EXPECT_EQ(ClassifyLonePrefill(4096, /*finishing_with_select=*/false, 512,
                                LOOM_NPU_MODE_OFF, /*healthy=*/false),
            LOOM_NPU_BYPASS_MODE_OFF);
  EXPECT_EQ(ClassifyLonePrefill(4096, /*finishing_with_select=*/false, 512,
                                LOOM_NPU_MODE_OFF, /*healthy=*/true),
            LOOM_NPU_BYPASS_MODE_OFF);

  // 2. BYPASS_MULTI_SPAN (prefill + ordinary decode AND prefill + speculative
  // decode); multi-span cohorts never suppress continuation pairing.
  size_t multi_device_epochs = 0;
  EXPECT_EQ(ClassifyMixedPrefillPlusDecode(4096, /*draft_depth=*/0,
                                           &multi_device_epochs),
            LOOM_NPU_BYPASS_MULTI_SPAN);
  EXPECT_EQ(multi_device_epochs, 2u);
  EXPECT_EQ(ClassifyMixedPrefillPlusDecode(4096, /*draft_depth=*/15,
                                           &multi_device_epochs),
            LOOM_NPU_BYPASS_MULTI_SPAN);
  EXPECT_EQ(multi_device_epochs, 2u);

  // 3. BYPASS_SPECULATIVE even when continuation_epochs == 1.
  loom_serve_text_npu_eligibility_t spec_class = LOOM_NPU_ELIGIBLE;
  EXPECT_EQ(RunDecodeStepDeviceEpochs(/*cont_epochs=*/1, /*draft_depth=*/15,
                                      /*suppress=*/true, &spec_class),
            1u);
  EXPECT_EQ(spec_class, LOOM_NPU_BYPASS_SPECULATIVE);

  // 4. BYPASS_MIXED for lone media prefill, AND media never suppresses pairing.
  std::vector<int32_t> prompt(8192, 5);
  const loom_serve_text_media_input_t media = {};
  const loom_serve_text_epoch_options_t media_options = {
      .model_mode = LOOM_SERVE_TEXT_MODE_GENERATE,
      .context_capacity = 65536,
      .chunk_size = 4096,
      .continuation_epochs = 2,
      .draft_depth = 15,
      .schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
      .packing_mode = LOOM_SERVICE_TEXT_PACKING_MIXED,
      .token_capacity = 4096,
      .span_capacity = 4,
      .npu_suppress_prefill_pairing = true,
      .npu_min_tokens = 512,
  };
  const loom_serve_text_epoch_row_t media_row = {
      .input_tokens = prompt.data(),
      .input_count = prompt.size(),
      .media = &media,
      .output_count = 64,
      .position = 0,
  };
  const loom_serve_ready_span_t media_ready = {prompt.size(), 1, 0};
  loom_serve_packed_span_t media_scheduled = {};
  const loom_serve_packing_plan_t media_plan = loom_serve_pack_spans(
      1, &media_ready, 4096, 4, 4096, 0, &media_scheduled);
  Epoch media_epoch(4);
  loom_serve_text_continuation_t media_cont = {};
  loom_serve_text_epoch_prepare(&media_options, &media_row, 1, &media_plan,
                                &media_scheduled, &media_epoch, &media_cont);
  EXPECT_EQ(media_epoch.device_epochs, 2u);
  EXPECT_EQ(media_cont.span_count, 1u);
  EXPECT_EQ(loom_serve_text_classify_npu_epoch(
                LOOM_NPU_MODE_AUTO, /*npu_healthy=*/true, &media_epoch,
                &media_cont, 512),
            LOOM_NPU_BYPASS_MIXED);

  // 5. BYPASS_CONTINUATION for lone finishing prefill with deferred peer:
  // rows[0].input_count == spans[0].token_count so speculative continuation is
  // retained and classified as BYPASS_CONTINUATION.
  const loom_serve_ready_span_t deferred_ready[] = {{4096, 1, 0}, {16, 16, 0}};
  loom_serve_packed_span_t deferred_scheduled[1] = {};
  const loom_serve_packing_plan_t deferred_plan = loom_serve_pack_spans(
      2, deferred_ready, 4096, 1, 4096, 0, deferred_scheduled);
  ASSERT_EQ(deferred_plan.span_count, 1u);
  ASSERT_TRUE(deferred_plan.deferred);
  const loom_serve_text_epoch_row_t deferred_row = {
      .input_tokens = prompt.data(),
      .input_count = 4096,
      .output_count = 64,
      .position = 0,
  };
  Epoch deferred_epoch(4);
  loom_serve_text_continuation_t deferred_cont = {};
  loom_serve_text_epoch_prepare(&media_options, &deferred_row, 2,
                                &deferred_plan, deferred_scheduled,
                                &deferred_epoch, &deferred_cont);
  EXPECT_EQ(deferred_epoch.device_epochs, 2u);
  EXPECT_EQ(deferred_cont.span_count, 1u);
  EXPECT_EQ(loom_serve_text_classify_npu_epoch(
                LOOM_NPU_MODE_AUTO, /*npu_healthy=*/true, &deferred_epoch,
                &deferred_cont, 512),
            LOOM_NPU_BYPASS_CONTINUATION);

  // 6. BYPASS_UNHEALTHY when mode is AUTO or REQUIRED and healthy == false.
  EXPECT_EQ(ClassifyLonePrefill(4096, /*finishing_with_select=*/false, 512,
                                LOOM_NPU_MODE_AUTO, /*healthy=*/false),
            LOOM_NPU_BYPASS_UNHEALTHY);
  EXPECT_EQ(ClassifyLonePrefill(4096, /*finishing_with_select=*/false, 512,
                                LOOM_NPU_MODE_REQUIRED, /*healthy=*/false),
            LOOM_NPU_BYPASS_UNHEALTHY);

  // 7. LOOM_NPU_MODE_REQUIRED + healthy == true is eligible.
  EXPECT_EQ(ClassifyLonePrefill(4096, /*finishing_with_select=*/false, 512,
                                LOOM_NPU_MODE_REQUIRED, /*healthy=*/true),
            LOOM_NPU_ELIGIBLE);

  // 8. Null / empty epoch safely returns BYPASS_BELOW_MIN_TOKENS.
  EXPECT_EQ(loom_serve_text_classify_npu_epoch(LOOM_NPU_MODE_AUTO, true,
                                               nullptr, nullptr, 512),
            LOOM_NPU_BYPASS_BELOW_MIN_TOKENS);

  // 9. Stable diagnostic names for every eligibility enum value.
  EXPECT_STREQ(loom_serve_text_npu_eligibility_name(LOOM_NPU_ELIGIBLE),
               "eligible");
  EXPECT_STREQ(loom_serve_text_npu_eligibility_name(LOOM_NPU_BYPASS_MODE_OFF),
               "bypass_mode_off");
  EXPECT_STREQ(loom_serve_text_npu_eligibility_name(LOOM_NPU_BYPASS_MIXED),
               "bypass_mixed");
  EXPECT_STREQ(loom_serve_text_npu_eligibility_name(LOOM_NPU_BYPASS_MULTI_SPAN),
               "bypass_multi_span");
  EXPECT_STREQ(
      loom_serve_text_npu_eligibility_name(LOOM_NPU_BYPASS_SPECULATIVE),
      "bypass_speculative");
  EXPECT_STREQ(
      loom_serve_text_npu_eligibility_name(LOOM_NPU_BYPASS_CONTINUATION),
      "bypass_continuation");
  EXPECT_STREQ(
      loom_serve_text_npu_eligibility_name(LOOM_NPU_BYPASS_BELOW_MIN_TOKENS),
      "bypass_below_min_tokens");
  EXPECT_STREQ(loom_serve_text_npu_eligibility_name(LOOM_NPU_BYPASS_UNHEALTHY),
               "bypass_unhealthy");
  EXPECT_STREQ(loom_serve_text_npu_eligibility_name(LOOM_NPU_ELIGIBILITY_COUNT),
               "unknown");

  // Null stats pointers are harmless no-ops.
  loom_serve_text_npu_record_epoch(nullptr, LOOM_NPU_ELIGIBLE, 512);
  loom_serve_text_npu_record_op_tokens(nullptr, LOOM_NPU_OP_GDN_Z, 512);
}

TEST(NpuSchedulerTest, EnvConfigParsingCoversOffAutoRequiredAndOverrides) {
  {
    ScopedEnvVar offload("LOOM_NPU_OFFLOAD", nullptr);
    ScopedEnvVar min_tok("LOOM_NPU_MIN_TOKENS", nullptr);
    ScopedEnvVar suppress("LOOM_NPU_SUPPRESS_PAIRING", nullptr);
    const auto cfg = loom_serve_text_npu_config_from_env();
    EXPECT_EQ(cfg.mode, LOOM_NPU_MODE_OFF);
    EXPECT_FALSE(cfg.suppress_prefill_pairing);
    EXPECT_EQ(cfg.min_tokens, 512u);
  }
  // Gate 2B Step (2): GPU-only baseline with lone-prefill pairing suppressed.
  {
    ScopedEnvVar offload("LOOM_NPU_OFFLOAD", "off");
    ScopedEnvVar min_tok("LOOM_NPU_MIN_TOKENS", nullptr);
    ScopedEnvVar suppress("LOOM_NPU_SUPPRESS_PAIRING", "1");
    const auto cfg = loom_serve_text_npu_config_from_env();
    EXPECT_EQ(cfg.mode, LOOM_NPU_MODE_OFF);
    EXPECT_TRUE(cfg.suppress_prefill_pairing);
    EXPECT_EQ(cfg.min_tokens, 512u);
  }
  // LOOM_NPU_OFFLOAD=auto enables pairing suppression by default.
  {
    ScopedEnvVar offload("LOOM_NPU_OFFLOAD", "auto");
    ScopedEnvVar min_tok("LOOM_NPU_MIN_TOKENS", "1024");
    ScopedEnvVar suppress("LOOM_NPU_SUPPRESS_PAIRING", nullptr);
    const auto cfg = loom_serve_text_npu_config_from_env();
    EXPECT_EQ(cfg.mode, LOOM_NPU_MODE_AUTO);
    EXPECT_TRUE(cfg.suppress_prefill_pairing);
    EXPECT_EQ(cfg.min_tokens, 1024u);
  }
  // Explicit LOOM_NPU_SUPPRESS_PAIRING=0 forces suppression off even in auto.
  {
    ScopedEnvVar offload("LOOM_NPU_OFFLOAD", "AUTO");
    ScopedEnvVar min_tok("LOOM_NPU_MIN_TOKENS", "0");
    ScopedEnvVar suppress("LOOM_NPU_SUPPRESS_PAIRING", "0");
    const auto cfg = loom_serve_text_npu_config_from_env();
    EXPECT_EQ(cfg.mode, LOOM_NPU_MODE_AUTO);
    EXPECT_FALSE(cfg.suppress_prefill_pairing);
    EXPECT_EQ(cfg.min_tokens, 512u);
  }
  // LOOM_NPU_OFFLOAD=required enables suppression by default; malformed min
  // tokens falls back to 512.
  {
    ScopedEnvVar offload("LOOM_NPU_OFFLOAD", "required");
    ScopedEnvVar min_tok("LOOM_NPU_MIN_TOKENS", "not_a_number");
    ScopedEnvVar suppress("LOOM_NPU_SUPPRESS_PAIRING", nullptr);
    const auto cfg = loom_serve_text_npu_config_from_env();
    EXPECT_EQ(cfg.mode, LOOM_NPU_MODE_REQUIRED);
    EXPECT_TRUE(cfg.suppress_prefill_pairing);
    EXPECT_EQ(cfg.min_tokens, 512u);
  }
}

TEST(NpuSchedulerTest, TelemetryAndHeartbeatSampleExposeBypassAndOpCounters) {
  loom_serve_text_heartbeat_t heartbeat;
  loom_serve_text_heartbeat_initialize(&heartbeat);

  // Record every eligibility / bypass reason with distinct values so no field
  // can alias another, plus all 5 per-op offloaded token counters.
  iree_slim_mutex_lock(&heartbeat.mutex);
  auto* npu = &heartbeat.snapshot.npu;
  loom_serve_text_npu_record_epoch(npu, LOOM_NPU_ELIGIBLE, 4096);
  loom_serve_text_npu_record_epoch(npu, LOOM_NPU_ELIGIBLE, 4032);
  loom_serve_text_npu_record_epoch(npu, LOOM_NPU_BYPASS_MODE_OFF, 101);
  loom_serve_text_npu_record_epoch(npu, LOOM_NPU_BYPASS_MIXED, 202);
  loom_serve_text_npu_record_epoch(npu, LOOM_NPU_BYPASS_MULTI_SPAN, 4097);
  loom_serve_text_npu_record_epoch(npu, LOOM_NPU_BYPASS_SPECULATIVE, 16);
  loom_serve_text_npu_record_epoch(npu, LOOM_NPU_BYPASS_CONTINUATION, 8192);
  loom_serve_text_npu_record_epoch(npu, LOOM_NPU_BYPASS_BELOW_MIN_TOKENS, 64);
  loom_serve_text_npu_record_epoch(npu, LOOM_NPU_BYPASS_UNHEALTHY, 2048);

  loom_serve_text_npu_record_op_tokens(npu, LOOM_NPU_OP_GDN_Z, 11111);
  loom_serve_text_npu_record_op_tokens(npu, LOOM_NPU_OP_GDN_OUT_HI, 22222);
  loom_serve_text_npu_record_op_tokens(npu, LOOM_NPU_OP_QSA_Q_HI, 33333);
  loom_serve_text_npu_record_op_tokens(npu, LOOM_NPU_OP_QSA_OUT_HI, 44444);
  loom_serve_text_npu_record_op_tokens(npu, LOOM_NPU_OP_SHARED_FFN, 55555);
  iree_slim_mutex_unlock(&heartbeat.mutex);

  // Verify direct C struct read through heartbeat snapshot.
  const loom_service_text_statistics_t snapshot =
      loom_serve_text_heartbeat_read(&heartbeat);
  EXPECT_EQ(snapshot.npu.eligible_epochs, 2u);
  EXPECT_EQ(snapshot.npu.eligible_tokens, 8128u);
  EXPECT_EQ(snapshot.npu.bypass_mode_off_epochs, 1u);
  EXPECT_EQ(snapshot.npu.bypass_mode_off_tokens, 101u);
  EXPECT_EQ(snapshot.npu.bypass_mixed_epochs, 1u);
  EXPECT_EQ(snapshot.npu.bypass_mixed_tokens, 202u);
  EXPECT_EQ(snapshot.npu.bypass_multi_span_epochs, 1u);
  EXPECT_EQ(snapshot.npu.bypass_multi_span_tokens, 4097u);
  EXPECT_EQ(snapshot.npu.bypass_speculative_epochs, 1u);
  EXPECT_EQ(snapshot.npu.bypass_speculative_tokens, 16u);
  EXPECT_EQ(snapshot.npu.bypass_continuation_epochs, 1u);
  EXPECT_EQ(snapshot.npu.bypass_continuation_tokens, 8192u);
  EXPECT_EQ(snapshot.npu.bypass_below_min_tokens_epochs, 1u);
  EXPECT_EQ(snapshot.npu.bypass_below_min_tokens_tokens, 64u);
  EXPECT_EQ(snapshot.npu.bypass_unhealthy_epochs, 1u);
  EXPECT_EQ(snapshot.npu.bypass_unhealthy_tokens, 2048u);
  EXPECT_EQ(snapshot.npu.offloaded_gdn_z_tokens, 11111u);
  EXPECT_EQ(snapshot.npu.offloaded_gdn_out_hi_tokens, 22222u);
  EXPECT_EQ(snapshot.npu.offloaded_qsa_q_hi_tokens, 33333u);
  EXPECT_EQ(snapshot.npu.offloaded_qsa_out_hi_tokens, 44444u);
  EXPECT_EQ(snapshot.npu.offloaded_shared_ffn_tokens, 55555u);

  // Verify telemetry/heartbeat sample sink (feeds /metrics and observation JSON)
  // in both schema v1 and legacy schema v2 (proposed_tokens == UINT64_MAX).
  const std::map<std::string, std::pair<std::string, uint64_t>> expected = {
      {"npu_eligible_epochs", {"epochs", 2u}},
      {"npu_eligible_tokens", {"tokens", 8128u}},
      {"npu_bypass_mode_off_epochs", {"epochs", 1u}},
      {"npu_bypass_mode_off_tokens", {"tokens", 101u}},
      {"npu_bypass_mixed_epochs", {"epochs", 1u}},
      {"npu_bypass_mixed_tokens", {"tokens", 202u}},
      {"npu_bypass_multi_span_epochs", {"epochs", 1u}},
      {"npu_bypass_multi_span_tokens", {"tokens", 4097u}},
      {"npu_bypass_speculative_epochs", {"epochs", 1u}},
      {"npu_bypass_speculative_tokens", {"tokens", 16u}},
      {"npu_bypass_continuation_epochs", {"epochs", 1u}},
      {"npu_bypass_continuation_tokens", {"tokens", 8192u}},
      {"npu_bypass_below_min_tokens_epochs", {"epochs", 1u}},
      {"npu_bypass_below_min_tokens_tokens", {"tokens", 64u}},
      {"npu_bypass_unhealthy_epochs", {"epochs", 1u}},
      {"npu_bypass_unhealthy_tokens", {"tokens", 2048u}},
      {"npu_offloaded_gdn_z_tokens", {"tokens", 11111u}},
      {"npu_offloaded_gdn_out_hi_tokens", {"tokens", 22222u}},
      {"npu_offloaded_qsa_q_hi_tokens", {"tokens", 33333u}},
      {"npu_offloaded_qsa_out_hi_tokens", {"tokens", 44444u}},
      {"npu_offloaded_shared_ffn_tokens", {"tokens", 55555u}},
  };

  for (bool legacy_draft : {false, true}) {
    SCOPED_TRACE(legacy_draft);
    iree_slim_mutex_lock(&heartbeat.mutex);
    heartbeat.snapshot.draft.proposed_tokens = legacy_draft ? UINT64_MAX : 5u;
    heartbeat.snapshot.draft.accepted_inputs = 3u;
    iree_slim_mutex_unlock(&heartbeat.mutex);

    struct SampleCapture {
      std::map<std::string, std::pair<std::string, uint64_t>> fields;
      uint32_t topic_calls = 0;
      uint32_t version = 0;
      bool saw_draft_proposed = false;
      uint64_t draft_accepted = 0;
    } capture;

    IREE_EXPECT_OK(loom_serve_text_heartbeat_sample(
        &heartbeat,
        {&capture, [](void* self, const loom_runtime_telemetry_topic_t* topic,
                      const uint64_t* values) {
           auto* out = static_cast<SampleCapture*>(self);
           ++out->topic_calls;
           EXPECT_STREQ(topic->name, "text");
           out->version = topic->version;
           for (iree_host_size_t i = 0; i < topic->count; ++i) {
             const std::string name = topic->fields[i].name;
             if (name == "draft_proposed_tokens") {
               out->saw_draft_proposed = true;
             } else if (name == "draft_accepted_inputs") {
               out->draft_accepted = values[i];
             } else if (name.rfind("npu_", 0) == 0) {
               EXPECT_EQ(topic->fields[i].kind, LOOM_RUNTIME_TELEMETRY_COUNTER);
               out->fields[name] = {topic->fields[i].unit, values[i]};
             }
           }
           return iree_ok_status();
         }}));

    EXPECT_EQ(capture.topic_calls, 1u);
    EXPECT_EQ(capture.version, legacy_draft ? 2u : 1u);
    EXPECT_EQ(capture.saw_draft_proposed, !legacy_draft);
    EXPECT_EQ(capture.draft_accepted, 3u);
    EXPECT_EQ(capture.fields, expected);
  }

  loom_serve_text_heartbeat_deinitialize(&heartbeat);
}

}  // namespace
