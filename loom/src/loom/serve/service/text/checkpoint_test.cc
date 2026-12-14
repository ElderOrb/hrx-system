// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/service_test_fixture.h"

#include <array>
#include <cstring>

#include "loom/runtime/device/device.h"
#include "loom/runtime/storage/snapshot.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;

TEST_F(SourceTextServiceTest,
       ActivePrefixPinsPreserveReservationAndIndependentContinuation) {
  for (size_t length : {3u, 4u, 5u, 8u}) {
    SCOPED_TRACE(length);
    auto* source = loom_serve_text_model_row(model_, 0);
    auto* branch = loom_serve_text_model_row(model_, 1);
    bool admitted = false;
    IREE_ASSERT_OK(loom_serve_text_row_try_reserve(
        source, LOOM_SERVE_TEXT_RESERVE_FRESH, nullptr, 64, &admitted));
    ASSERT_TRUE(admitted);
    std::vector<int32_t> tokens(length);
    Oracle prefix;
    for (size_t i = 0; i < length; ++i) {
      tokens[i] = i % 3;
      prefix.Consume(tokens[i]);
    }
    // An intermediate prompt chunk has no selected output token. Its consumed
    // frontier, not a retokenized response, is the shared prefix identity.
    const loom_serve_text_span_t span = {0, length, tokens.data(), 0};
    IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &span));
    const auto before = loom_serve_text_model_pool_usage(model_);
    loom_serve_text_checkpoint_t* endpoint = nullptr;
    IREE_ASSERT_OK(loom_serve_text_row_try_pin(source, &endpoint));
    ASSERT_NE(endpoint, nullptr);
    const auto pinned = loom_serve_text_model_pool_usage(model_);
    EXPECT_EQ(pinned.available + (length % 4 ? 4 : 0), before.available);
    EXPECT_EQ(pinned.pending, before.pending);

    // A second pin before the reserved writer advances must capture the
    // authoritative reader, not the still-uninitialized writer.
    loom_serve_text_checkpoint_t* alias = nullptr;
    IREE_ASSERT_OK(loom_serve_text_row_try_pin(source, &alias));
    ASSERT_NE(alias, nullptr);
    IREE_ASSERT_OK(loom_serve_text_row_try_reserve(
        branch, LOOM_SERVE_TEXT_RESERVE_CHECKPOINT, alias, 32, &admitted));
    ASSERT_TRUE(admitted);
    loom_serve_text_checkpoint_release(alias);

    Oracle source_oracle = prefix;
    Oracle branch_oracle = prefix;
    const int32_t source_token = 0;
    const int32_t branch_token = 2;
    const loom_serve_text_span_t branches[] = {
        {0, 1, &source_token, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
        {1, 1, &branch_token, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
    };
    IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, IREE_ARRAYSIZE(branches),
                                               branches));
    source_oracle.Consume(source_token);
    branch_oracle.Consume(branch_token);
    EXPECT_EQ(loom_serve_text_row_token(source), source_oracle.Predict());
    EXPECT_EQ(loom_serve_text_row_token(branch), branch_oracle.Predict());

    // Releasing the producing request returns unused completion pages. The
    // endpoint owns only its consumed pages, even after its source disappears.
    IREE_ASSERT_OK(loom_serve_text_row_reset(source));
    IREE_ASSERT_OK(loom_serve_text_row_reset(branch));
    const size_t prefix_pages = (length + 3) / 4 * 4;
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available,
              256u - prefix_pages);
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);
    IREE_ASSERT_OK(loom_serve_text_row_try_reserve(
        branch, LOOM_SERVE_TEXT_RESERVE_CHECKPOINT, endpoint, 32, &admitted));
    ASSERT_TRUE(admitted);
    IREE_ASSERT_OK(loom_serve_text_row_prefill(branch, 1, &branch_token));
    EXPECT_EQ(loom_serve_text_row_token(branch), branch_oracle.Predict());
    loom_serve_text_checkpoint_release(endpoint);
    IREE_ASSERT_OK(loom_serve_text_row_reset(branch));
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, 256u);
  }
}

TEST_F(SourceTextServiceTest, ActivePrefixPinDenialPreservesFullPoolRequest) {
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto options = ModelOptions();
  options.pool_capacity = 16;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  auto* source = loom_serve_text_model_row(model_, 0);
  bool admitted = false;
  IREE_ASSERT_OK(loom_serve_text_row_try_reserve(
      source, LOOM_SERVE_TEXT_RESERVE_FRESH, nullptr, 16, &admitted));
  ASSERT_TRUE(admitted);
  const int32_t tokens[] = {0, 1, 2};
  Oracle oracle;
  for (auto token : tokens) {
    oracle.Consume(token);
  }
  const loom_serve_text_span_t first = {0, IREE_ARRAYSIZE(tokens), tokens, 0};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &first));
  const auto before = loom_serve_text_model_pool_usage(model_);
  EXPECT_EQ(before.available, 0u);
  loom_serve_text_checkpoint_t* denied = nullptr;
  IREE_ASSERT_OK(loom_serve_text_row_try_pin(source, &denied));
  EXPECT_EQ(denied, nullptr);
  EXPECT_EQ(loom_serve_text_row_position(source), 3u);
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available,
            before.available);
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, before.pending);

  // Aligning the same request makes the pin possible without a free KV page.
  // The reserved suffix is reused instead of duplicating the full reservation.
  const int32_t token = 1;
  IREE_ASSERT_OK(loom_serve_text_row_prefill(source, 1, &token));
  oracle.Consume(token);
  EXPECT_EQ(loom_serve_text_row_token(source), oracle.Predict());
  loom_serve_text_checkpoint_t* endpoint = nullptr;
  IREE_ASSERT_OK(loom_serve_text_row_try_pin(source, &endpoint));
  ASSERT_NE(endpoint, nullptr);
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, 0u);
  for (size_t i = 4; i < 16; ++i) {
    IREE_ASSERT_OK(loom_serve_text_row_prefill(source, 1, &token));
    oracle.Consume(token);
    EXPECT_EQ(loom_serve_text_row_token(source), oracle.Predict());
  }
  EXPECT_EQ(loom_serve_text_row_position(source), 16u);
  IREE_ASSERT_OK(loom_serve_text_row_reset(source));
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, 12u);
  loom_serve_text_checkpoint_release(endpoint);
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, 16u);
}

TEST_F(SourceTextServiceTest,
       CheckpointCopyAndImportColdCheckpointRoundTrip) {
  std::array<uint8_t, 32> fp1 = {};
  std::array<uint8_t, 32> fp2 = {};
  loom_serve_text_model_storage_fingerprint(model_, fp1.data());
  loom_serve_text_model_storage_fingerprint(model_, fp2.data());
  EXPECT_EQ(fp1, fp2);
  EXPECT_NE(fp1, (std::array<uint8_t, 32>{}));

  for (uint32_t length : {3u, 4u, 5u, 8u}) {
    SCOPED_TRACE(length);
    const iree_host_size_t expected_bytes =
        loom_serve_text_model_snapshot_bytes(model_, length);
    ASSERT_GT(expected_bytes, 0u);

    auto* source = loom_serve_text_model_row(model_, 0);
    auto* branch = loom_serve_text_model_row(model_, 1);
    std::vector<int32_t> tokens(length);
    Oracle prefix;
    for (uint32_t i = 0; i < length; ++i) {
      tokens[i] = static_cast<int32_t>(i % 3);
      prefix.Consume(tokens[i]);
    }
    const loom_serve_text_span_t span = {0, length, tokens.data(), 0};
    IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &span));

    loom_serve_text_checkpoint_t* hot = nullptr;
    IREE_ASSERT_OK(loom_serve_text_row_try_pin(source, &hot));
    ASSERT_NE(hot, nullptr);
    EXPECT_EQ(loom_serve_text_checkpoint_position(hot), length);
    const uint32_t source_position =
        loom_serve_text_checkpoint_source_position(hot);

    const auto usage_before_copy = loom_serve_text_model_pool_usage(model_);
    loom_runtime_snapshot_t* copied =
        reinterpret_cast<loom_runtime_snapshot_t*>(uintptr_t{0x1});
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_checkpoint_submit_copy(hot, &copied, nullptr));
    EXPECT_EQ(copied, nullptr);

    loom_runtime_execution_frontier_t frontier = {};
    IREE_ASSERT_OK(
        loom_serve_text_checkpoint_submit_copy(hot, &copied, &frontier));
    ASSERT_NE(copied, nullptr);
    for (size_t i = 0; i < IREE_ARRAYSIZE(frontier.semaphores); ++i) {
      IREE_ASSERT_OK(loom_runtime_workspace_wait(
          loom_runtime_pool_workspace(storage_owner_), frontier.semaphores[i],
          frontier.values[i]));
    }
    EXPECT_EQ(loom_runtime_snapshot_size(copied), expected_bytes);
    const iree_const_byte_span_t copied_bytes =
        loom_runtime_snapshot_const_data(copied);
    ASSERT_EQ(copied_bytes.data_length, expected_bytes);
    ASSERT_NE(copied_bytes.data, nullptr);

    // Non-destructive: hot checkpoint stays resident and keeps its pool pages.
    EXPECT_EQ(loom_serve_text_checkpoint_suspended_bytes(hot), 0u);
    const auto usage_after_copy = loom_serve_text_model_pool_usage(model_);
    EXPECT_EQ(usage_after_copy.available, usage_before_copy.available);
    EXPECT_EQ(usage_after_copy.pending, usage_before_copy.pending);

    // On elastic backing, copying an already-suspended checkpoint retains its
    // host snapshot without submitting a device transfer and matches the hot
    // copy byte-for-byte.
    if (loom_serve_text_model_memory_statistics(model_).reserved_bytes != 0) {
      IREE_ASSERT_OK(loom_serve_text_checkpoint_suspend(hot));
      EXPECT_EQ(loom_serve_text_checkpoint_suspended_bytes(hot),
                expected_bytes);
      loom_runtime_snapshot_t* suspended_copy = nullptr;
      IREE_ASSERT_OK(loom_serve_text_checkpoint_submit_copy(
          hot, &suspended_copy, &frontier));
      ASSERT_NE(suspended_copy, nullptr);
      EXPECT_EQ(loom_runtime_snapshot_size(suspended_copy), expected_bytes);
      EXPECT_EQ(std::memcmp(
                    loom_runtime_snapshot_const_data(suspended_copy).data,
                    copied_bytes.data, expected_bytes),
                0);
      loom_runtime_snapshot_release(suspended_copy);
    }

    // Clone payload into an independently allocated snapshot (simulating NVMe
    // readback) and destroy all GPU state for the original prefix.
    loom_runtime_snapshot_t* imported_payload = nullptr;
    uint8_t* payload_data = nullptr;
    IREE_ASSERT_OK(loom_runtime_snapshot_allocate(
        expected_bytes, host_allocator_, &imported_payload, &payload_data));
    std::memcpy(payload_data, copied_bytes.data, copied_bytes.data_length);
    loom_runtime_snapshot_release(copied);
    loom_serve_text_checkpoint_release(hot);
    IREE_ASSERT_OK(loom_serve_text_row_reset(source));
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, 256u);
    loom_serve_text_trim_result_t trim = {};
    IREE_ASSERT_OK(loom_serve_text_model_trim(model_, &trim));

    // Validation: mismatched snapshot size, zero position, and context overflow.
    loom_runtime_snapshot_t* wrong_size = nullptr;
    IREE_ASSERT_OK(loom_runtime_snapshot_allocate(
        expected_bytes - 1, host_allocator_, &wrong_size, nullptr));
    loom_serve_text_checkpoint_t* invalid = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_text_model_import_cold_checkpoint(
                              model_, length, source_position, wrong_size,
                              &invalid));
    EXPECT_EQ(invalid, nullptr);
    loom_runtime_snapshot_release(wrong_size);

    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_text_model_import_cold_checkpoint(
                              model_, 0, 0, imported_payload, &invalid));
    EXPECT_EQ(invalid, nullptr);

    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_text_model_import_cold_checkpoint(
                              model_, 97, 97, imported_payload, &invalid));
    EXPECT_EQ(invalid, nullptr);

    // Premature release of an imported cold checkpoint must not free unowned
    // block IDs or alter pool availability, and copying a cold checkpoint must
    // retain its existing host image.
    loom_serve_text_checkpoint_t* ephemeral = nullptr;
    IREE_ASSERT_OK(loom_serve_text_model_import_cold_checkpoint(
        model_, length, source_position, imported_payload, &ephemeral));
    ASSERT_NE(ephemeral, nullptr);
    EXPECT_EQ(loom_serve_text_checkpoint_position(ephemeral), length);
    EXPECT_EQ(loom_serve_text_checkpoint_source_position(ephemeral),
              source_position);
    EXPECT_EQ(loom_serve_text_checkpoint_suspended_bytes(ephemeral),
              expected_bytes);
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, 256u);

    loom_runtime_snapshot_t* cold_copy = nullptr;
    loom_runtime_execution_frontier_t cold_frontier_before = {};
    loom_serve_text_trim_result_t noop_trim = {};
    IREE_ASSERT_OK(loom_serve_text_model_submit_trim(model_, &noop_trim,
                                                     &cold_frontier_before));
    bool trim_complete = false;
    while (!trim_complete) {
      for (size_t i = 0; i < IREE_ARRAYSIZE(cold_frontier_before.semaphores);
           ++i) {
        IREE_ASSERT_OK(loom_runtime_workspace_wait(
            loom_runtime_pool_workspace(storage_owner_),
            cold_frontier_before.semaphores[i],
            cold_frontier_before.values[i]));
      }
      IREE_ASSERT_OK(loom_serve_text_model_complete_trim(
          model_, &noop_trim, &trim_complete, &cold_frontier_before));
    }
    loom_runtime_execution_frontier_t cold_frontier_after = {};
    IREE_ASSERT_OK(loom_serve_text_checkpoint_submit_copy(
        ephemeral, &cold_copy, &cold_frontier_after));
    ASSERT_NE(cold_copy, nullptr);
    EXPECT_EQ(cold_frontier_after.values[0], cold_frontier_before.values[0]);
    EXPECT_EQ(cold_frontier_after.values[1], cold_frontier_before.values[1]);
    EXPECT_EQ(loom_runtime_snapshot_size(cold_copy), expected_bytes);
    EXPECT_EQ(std::memcmp(loom_runtime_snapshot_const_data(cold_copy).data,
                          payload_data, expected_bytes),
              0);
    loom_runtime_snapshot_release(cold_copy);
    loom_serve_text_checkpoint_release(ephemeral);
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, 256u);

    // Capacity denial: checkpoint_capacity is 2, so a 3rd import returns NULL.
    loom_serve_text_checkpoint_t* cold_a = nullptr;
    loom_serve_text_checkpoint_t* cold_b = nullptr;
    loom_serve_text_checkpoint_t* cold_c = nullptr;
    IREE_ASSERT_OK(loom_serve_text_model_import_cold_checkpoint(
        model_, length, source_position, imported_payload, &cold_a));
    IREE_ASSERT_OK(loom_serve_text_model_import_cold_checkpoint(
        model_, length, source_position, imported_payload, &cold_b));
    ASSERT_NE(cold_a, nullptr);
    ASSERT_NE(cold_b, nullptr);
    IREE_ASSERT_OK(loom_serve_text_model_import_cold_checkpoint(
        model_, length, source_position, imported_payload, &cold_c));
    EXPECT_EQ(cold_c, nullptr);

    // Path 1: promote and restore via row_try_reserve(CHECKPOINT).
    Oracle expected_oracle = prefix;
    const int32_t suffix_token = 2;
    expected_oracle.Consume(suffix_token);
    bool admitted = false;
    IREE_ASSERT_OK(loom_serve_text_row_try_reserve(
        branch, LOOM_SERVE_TEXT_RESERVE_CHECKPOINT, cold_a, 32, &admitted));
    ASSERT_TRUE(admitted);
    EXPECT_EQ(loom_serve_text_checkpoint_suspended_bytes(cold_a), 0u);
    IREE_ASSERT_OK(loom_serve_text_row_prefill(branch, 1, &suffix_token));
    EXPECT_EQ(loom_serve_text_row_token(branch), expected_oracle.Predict());
    loom_serve_text_checkpoint_release(cold_a);
    IREE_ASSERT_OK(loom_serve_text_row_reset(branch));
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, 256u);

    // Path 2: promote and restore via row_try_restore (exercises
    // loom_serve_text_checkpoint_try_resume on both fixed and elastic backing).
    bool restored = false;
    IREE_ASSERT_OK(
        loom_serve_text_row_try_restore(branch, cold_b, &restored));
    ASSERT_TRUE(restored);
    EXPECT_EQ(loom_serve_text_checkpoint_suspended_bytes(cold_b), 0u);
    IREE_ASSERT_OK(loom_serve_text_row_prefill(branch, 1, &suffix_token));
    EXPECT_EQ(loom_serve_text_row_token(branch), expected_oracle.Predict());
    loom_serve_text_checkpoint_release(cold_b);
    IREE_ASSERT_OK(loom_serve_text_row_reset(branch));
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, 256u);

    loom_runtime_snapshot_release(imported_payload);
  }

  // Model storage fingerprint stays identical across restarts with different
  // pool_capacity and row_count.
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto resized_options = ModelOptions();
  resized_options.pool_capacity = 128;
  resized_options.row_count = 6;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &resized_options, host_allocator_, &model_));
  std::array<uint8_t, 32> fp_resized = {};
  loom_serve_text_model_storage_fingerprint(model_, fp_resized.data());
  EXPECT_EQ(fp_resized, fp1);
}

TEST_F(SourceTextServiceTest,
       ColdCheckpointSurvivesModelResizeAndRespectsCapacityLimits) {
  // Capture a 9-token (3-block) prefix snapshot, then exercise resize,
  // zero-checkpoint-capacity denial, and try_resume pool-capacity denial on
  // both fixed and elastic backing.
  auto* source = loom_serve_text_model_row(model_, 0);
  const int32_t tokens[] = {0, 1, 2, 1, 0, 2, 1, 2, 0};
  Oracle prefix;
  for (int32_t token : tokens) {
    prefix.Consume(token);
  }
  const loom_serve_text_span_t span = {0, IREE_ARRAYSIZE(tokens), tokens, 0};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &span));
  loom_serve_text_checkpoint_t* hot = nullptr;
  IREE_ASSERT_OK(loom_serve_text_row_try_pin(source, &hot));
  ASSERT_NE(hot, nullptr);
  const uint32_t source_position =
      loom_serve_text_checkpoint_source_position(hot);
  loom_runtime_snapshot_t* snapshot = nullptr;
  loom_runtime_execution_frontier_t frontier = {};
  IREE_ASSERT_OK(
      loom_serve_text_checkpoint_submit_copy(hot, &snapshot, &frontier));
  for (size_t i = 0; i < IREE_ARRAYSIZE(frontier.semaphores); ++i) {
    IREE_ASSERT_OK(loom_runtime_workspace_wait(
        loom_runtime_pool_workspace(storage_owner_), frontier.semaphores[i],
        frontier.values[i]));
  }
  loom_serve_text_checkpoint_release(hot);
  IREE_ASSERT_OK(loom_serve_text_row_reset(source));

  // Import cold checkpoint, then grow model row_count 4 -> 8 while cold.
  loom_serve_text_checkpoint_t* cold = nullptr;
  IREE_ASSERT_OK(loom_serve_text_model_import_cold_checkpoint(
      model_, IREE_ARRAYSIZE(tokens), source_position, snapshot, &cold));
  ASSERT_NE(cold, nullptr);
  loom_serve_text_resize_t* resize = nullptr;
  IREE_ASSERT_OK(loom_serve_text_model_prepare_resize(model_, 8, &resize));
  ASSERT_NE(resize, nullptr);
  IREE_ASSERT_OK(
      loom_serve_text_model_submit_resize(model_, resize, &frontier));
  for (size_t i = 0; i < IREE_ARRAYSIZE(frontier.semaphores); ++i) {
    IREE_ASSERT_OK(loom_runtime_workspace_wait(
        loom_runtime_pool_workspace(storage_owner_), frontier.semaphores[i],
        frontier.values[i]));
  }
  loom_serve_text_model_complete_resize(model_);
  ASSERT_EQ(loom_serve_text_model_row_count(model_), 8u);

  // Restore into a newly created row (index 5) and verify exact continuation.
  auto* grown_row = loom_serve_text_model_row(model_, 5);
  bool restored = false;
  IREE_ASSERT_OK(loom_serve_text_row_try_restore(grown_row, cold, &restored));
  ASSERT_TRUE(restored);
  const int32_t suffix = 2;
  Oracle expected = prefix;
  expected.Consume(suffix);
  IREE_ASSERT_OK(loom_serve_text_row_prefill(grown_row, 1, &suffix));
  EXPECT_EQ(loom_serve_text_row_token(grown_row), expected.Predict());
  loom_serve_text_checkpoint_release(cold);
  IREE_ASSERT_OK(loom_serve_text_row_reset(grown_row));

  // checkpoint_capacity == 0 returns OK with NULL (matching row_submit_pin).
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto zero_cp_options = ModelOptions();
  zero_cp_options.checkpoint_capacity = 0;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &zero_cp_options, host_allocator_, &model_));
  loom_serve_text_checkpoint_t* denied_zero =
      reinterpret_cast<loom_serve_text_checkpoint_t*>(uintptr_t{0x1});
  IREE_ASSERT_OK(loom_serve_text_model_import_cold_checkpoint(
      model_, IREE_ARRAYSIZE(tokens), source_position, snapshot, &denied_zero));
  EXPECT_EQ(denied_zero, nullptr);

  // Pool-capacity denial during try_resume leaves the cold checkpoint intact
  // and leaks zero pages; freeing space lets a subsequent restore succeed.
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto tight_options = ModelOptions();
  tight_options.pool_capacity = 16;  // 4 blocks total.
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &tight_options, host_allocator_, &model_));
  loom_serve_text_checkpoint_t* tight_cold = nullptr;
  IREE_ASSERT_OK(loom_serve_text_model_import_cold_checkpoint(
      model_, IREE_ARRAYSIZE(tokens), source_position, snapshot, &tight_cold));
  ASSERT_NE(tight_cold, nullptr);
  auto* holder = loom_serve_text_model_row(model_, 0);
  auto* target = loom_serve_text_model_row(model_, 1);
  // Occupy 2 of 4 blocks so only 2 remain (< 3 needed for 9-token checkpoint).
  const int32_t filler[] = {0, 1, 2, 0, 1};
  IREE_ASSERT_OK(
      loom_serve_text_row_prefill(holder, IREE_ARRAYSIZE(filler), filler));
  const auto avail_before = loom_serve_text_model_pool_usage(model_).available;
  EXPECT_EQ(avail_before, 8u);
  restored = true;
  IREE_ASSERT_OK(
      loom_serve_text_row_try_restore(target, tight_cold, &restored));
  EXPECT_FALSE(restored);
  EXPECT_EQ(loom_serve_text_checkpoint_suspended_bytes(tight_cold),
            loom_runtime_snapshot_size(snapshot));
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, avail_before);

  IREE_ASSERT_OK(loom_serve_text_row_reset(holder));
  IREE_ASSERT_OK(
      loom_serve_text_row_try_restore(target, tight_cold, &restored));
  ASSERT_TRUE(restored);
  IREE_ASSERT_OK(loom_serve_text_row_prefill(target, 1, &suffix));
  EXPECT_EQ(loom_serve_text_row_token(target), expected.Predict());
  loom_serve_text_checkpoint_release(tight_cold);
  IREE_ASSERT_OK(loom_serve_text_row_reset(target));
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, 16u);
  loom_runtime_snapshot_release(snapshot);
}

}  // namespace
