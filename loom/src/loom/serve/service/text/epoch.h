// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_EPOCH_H_
#define LOOM_SERVE_SERVICE_TEXT_EPOCH_H_

#include "loom/runtime/npu/xdna_offload.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/packing.h"
#include "loom/service/text/schedule.h"
#include "loom/service/text/statistics.h"

#ifdef __cplusplus
extern "C" {
#endif

// Default minimum token threshold for async NPU prefill eligibility and
// lone-prefill continuation-pairing suppression.
#define LOOM_SERVE_TEXT_NPU_DEFAULT_MIN_TOKENS LOOM_NPU_DEFAULT_MIN_TOKENS

// Classification of a prepared text epoch for async NPU prefill offload.
// Precedence order in loom_serve_text_classify_npu_epoch():
//   1. LOOM_NPU_BYPASS_MODE_OFF         (mode == LOOM_NPU_MODE_OFF)
//   2. LOOM_NPU_BYPASS_MULTI_SPAN       (epoch->count > 1, incl. prefill+decode)
//   3. LOOM_NPU_BYPASS_SPECULATIVE      (proposal_count > 0, PROPOSE, or limit)
//   4. LOOM_NPU_BYPASS_MIXED            (non-prefill/decode or media span)
//   5. LOOM_NPU_BYPASS_CONTINUATION     (paired second device epoch present)
//   6. LOOM_NPU_BYPASS_BELOW_MIN_TOKENS (empty or token_count < min_tokens)
//   7. LOOM_NPU_BYPASS_UNHEALTHY        (!npu_healthy)
//   8. LOOM_NPU_ELIGIBLE
typedef enum loom_serve_text_npu_eligibility_e {
  LOOM_NPU_ELIGIBLE = 0,
  LOOM_NPU_BYPASS_MODE_OFF = 1,
  LOOM_NPU_BYPASS_MIXED = 2,
  LOOM_NPU_BYPASS_MULTI_SPAN = 3,
  LOOM_NPU_BYPASS_SPECULATIVE = 4,
  LOOM_NPU_BYPASS_CONTINUATION = 5,
  LOOM_NPU_BYPASS_BELOW_MIN_TOKENS = 6,
  LOOM_NPU_BYPASS_UNHEALTHY = 7,
  LOOM_NPU_ELIGIBILITY_COUNT = 8,
} loom_serve_text_npu_eligibility_t;

// Process-level NPU scheduling configuration parsed from environment variables
// at text service initialization.
typedef struct loom_serve_text_npu_config_t {
  loom_npu_mode_t mode;
  bool suppress_prefill_pairing;
  uint32_t min_tokens;
} loom_serve_text_npu_config_t;

// Immutable model scheduling choices. Admission and output transport credit are
// settled by the caller before preparing an epoch.
typedef struct loom_serve_text_epoch_options_t {
  // Whether known spans end in prediction or independently captured output.
  loom_serve_text_mode_t model_mode;
  // Logical context bound of every resident row.
  iree_host_size_t context_capacity;
  // Maximum known input tokens granted to one row in an epoch.
  iree_host_size_t chunk_size;
  // One or two pre-issued device epochs per host publication boundary.
  iree_host_size_t continuation_epochs;
  // Proposed tokens after the known anchor; zero disables drafting.
  iree_host_size_t draft_depth;
  // Packed, isolated or matched execution of the selected partition.
  loom_service_text_schedule_mode_t schedule_mode;
  // Whether known inputs and verifiers may share a cohort.
  loom_service_text_packing_mode_t packing_mode;
  // Maximum input positions the service can admit in one device epoch.
  iree_host_size_t token_capacity;
  // Maximum distinct rows the service can admit in one device epoch.
  iree_host_size_t span_capacity;
  // Suppress device-fed continuation pairing strictly for eligible lone text
  // prefill chunks with remaining prompt input so they run unpaired for async
  // NPU offload. Zero-initialized defaults to false (stock Loom behavior).
  bool npu_suppress_prefill_pairing;
  // Minimum token count for NPU prefill eligibility and lone-prefill pairing
  // suppression; zero defaults to LOOM_SERVE_TEXT_NPU_DEFAULT_MIN_TOKENS (512).
  uint32_t npu_min_tokens;
} loom_serve_text_epoch_options_t;

// Snapshot of a credited participant at a completed model boundary. Snapshots
// are in packed partition order, not indexed by resident identity. Zero
// input_count identifies decode; a nonzero count is remaining prefill,
// including a one-token prompt tail.
typedef struct loom_serve_text_epoch_row_t {
  // Borrowed input IDs, stable until all cohort spans have been submitted.
  const int32_t* input_tokens;
  // Number of unconsumed known input IDs; zero for decode.
  iree_host_size_t input_count;
  // Absolute first unconsumed input in the request's prepared token array.
  iree_host_size_t input_offset;
  // Unconsumed input IDs before a prefix-checkpoint pause, or zero. A cohort
  // never carries the row past this point; the next turn resumes after it.
  iree_host_size_t input_pause;
  // Borrowed projected request media, or NULL for an ordinary text request.
  const loom_serve_text_media_input_t* media;
  // Remaining client output allowance, including terminal selection.
  iree_host_size_t output_count;
  // Current consumed position in the model's retained state.
  iree_host_size_t position;
  // Selected but unconsumed anchor for a decode row.
  int32_t token;
  // Prefill-only request (POST /v1/contexts): never selects an output token.
  bool prefill_only;
  // Constrained-decoding request (active grammar): excludes this row from
  // speculative drafting and device-fed second-epoch continuation so every
  // selected token passes through host grammar feedback.
  bool constrained;
} loom_serve_text_epoch_row_t;

// One immutable cohort and its completed feedback. The owner retains this
// storage until successful device readiness and response CPU release. Planning
// has no HTTP side effects, allocations, native mutation or synchronization.
// Span anchors borrow the stable allocation containing decode_tokens.
typedef struct loom_serve_text_epoch_t {
  // Allocator owning the reusable host allocation, never used by planning.
  iree_allocator_t host_allocator;
  // Owned backing for retained arrays and temporary continuation planning.
  void* storage;
  // Number of admitted spans; zero when no cohort is retained.
  iree_host_size_t count;
  // Current span in isolated/matched execution.
  iree_host_size_t cursor;
  // First issued epoch identity and host-observed submission time.
  struct {
    // First device epoch identity, including pre-issued continuations.
    uint64_t serial;
    // Host observation timestamp in nanoseconds.
    iree_time_t time;
  } start;
  // Number of verifier spans in the first epoch.
  iree_host_size_t proposal_count;
  // Number of pre-issued model traversals for packed execution.
  iree_host_size_t device_epochs;
  // Input tokens scheduled for the device-fed continuation before acceptance.
  iree_host_size_t continuation_token_count;
  // Known inputs scheduled in the second device epoch.
  iree_host_size_t continued_prefill_count;
  // Total first-epoch input slots, including speculative proposals.
  iree_host_size_t input_count;
  // Retained row associations, known IDs and selection flags.
  loom_serve_text_span_t* spans;
  // Per-span feedback filled only after successful readiness.
  loom_serve_text_result_t* results;
  // Stable anchors for later isolated submissions.
  int32_t* decode_tokens;
  // Consumed positions before submission, used by accounting.
  iree_host_size_t* positions;
  // Total output credit, including the optional second epoch.
  uint32_t* output_limits;
  // Original input phase, independent of length-one span shape.
  bool* prefill;
  // Submission-only storage reused after the native model captures a plan.
  struct {
    // Compact participant snapshots filled by the service before planning.
    loom_serve_text_epoch_row_t* rows;
    // Remaining work indexed by the first cohort's ordinal.
    loom_serve_ready_span_t* ready;
    // Scheduled continuation spans in first-cohort order.
    loom_serve_packed_span_t* scheduled;
    // Following spans retaining the original resident identities.
    loom_serve_text_span_t* spans;
    // Following per-span output limits across both epochs.
    uint32_t* output_limits;
  } planning;
} loom_serve_text_epoch_t;

// Allocates one reusable host block for up to span_capacity spans in a single
// submission. The planner reuses this storage for each admitted cohort.
// Zero-initialized or partially initialized state can be deinitialized.
iree_status_t loom_serve_text_epoch_initialize(
    iree_host_size_t span_capacity, iree_allocator_t host_allocator,
    loom_serve_text_epoch_t* out_epoch);

// All submitted work and response CPU borrowers must have retired first.
void loom_serve_text_epoch_deinitialize(loom_serve_text_epoch_t* epoch);

// Converts an already credited, nonempty packed partition into model inputs.
// The partition, source capacities and compact snapshots are trusted owner
// state. rows has plan->span_count entries in scheduled order, independent of
// row IDs. row_count is the complete resident domain, including unleased rows.
// Caller supplies start identity/time after planning and before submission.
// epoch has capacity for the cohort. continuation borrows epoch's reusable
// planning storage until the native submission captures it. Returns the next
// resident priority after both planned epochs; a first-epoch deferred resident
// retains precedence over rotation within the leased cohort.
iree_host_size_t loom_serve_text_epoch_prepare(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows, iree_host_size_t row_count,
    const loom_serve_packing_plan_t* plan,
    const loom_serve_packed_span_t* scheduled, loom_serve_text_epoch_t* epoch,
    loom_serve_text_continuation_t* continuation);

// Submits a packed cohort or the current isolated span without waiting.
// continuation is required for packed execution and unused for isolated modes.
// The owner consumes successful readiness before advancing the isolated cursor
// or publishing results. Failed submission retains accepted model ownership.
iree_status_t loom_serve_text_epoch_submit(
    loom_serve_text_model_t* model, loom_service_text_schedule_mode_t mode,
    const loom_serve_text_epoch_t* epoch,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_capture_t** out_capture,
    loom_runtime_execution_frontier_t* out_frontier);

// Consumes successful ALL readiness and publishes authoritative model progress
// into results. Isolated execution completes exactly the current span and
// advances cursor; it never synthesizes progress for unsubmitted spans. The
// owner still decides whether to issue another span or stop on cancellation.
iree_status_t loom_serve_text_epoch_complete(
    loom_serve_text_model_t* model, loom_service_text_schedule_mode_t mode,
    loom_serve_text_epoch_t* epoch);

// Parses LOOM_NPU_OFFLOAD ("off"|"auto"|"required", default "off"),
// LOOM_NPU_MIN_TOKENS (positive decimal, default 512), and optional override
// LOOM_NPU_SUPPRESS_PAIRING ("1"|"0", default: mode != LOOM_NPU_MODE_OFF).
loom_serve_text_npu_config_t loom_serve_text_npu_config_from_env(void);

// Classifies a prepared epoch and its optional continuation for async NPU
// prefill eligibility. Zero min_tokens defaults to
// LOOM_SERVE_TEXT_NPU_DEFAULT_MIN_TOKENS (512).
loom_serve_text_npu_eligibility_t loom_serve_text_classify_npu_epoch(
    loom_npu_mode_t mode, bool npu_healthy,
    const loom_serve_text_epoch_t* epoch,
    const loom_serve_text_continuation_t* continuation, uint32_t min_tokens);

// Stable lowercase ASCII name for diagnostics and telemetry.
const char* loom_serve_text_npu_eligibility_name(
    loom_serve_text_npu_eligibility_t eligibility);

// Increments the matching eligibility or bypass epoch/token counters in stats.
void loom_serve_text_npu_record_epoch(
    loom_service_text_npu_statistics_t* stats,
    loom_serve_text_npu_eligibility_t eligibility, uint64_t tokens);

// Increments the matching per-op offloaded token counter in stats.
void loom_serve_text_npu_record_op_tokens(
    loom_service_text_npu_statistics_t* stats, loom_npu_op_t op,
    uint64_t tokens);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_EPOCH_H_
