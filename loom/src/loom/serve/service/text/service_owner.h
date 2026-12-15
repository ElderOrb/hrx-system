// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_SERVICE_OWNER_H_
#define LOOM_SERVE_SERVICE_TEXT_SERVICE_OWNER_H_

#include "iree/base/internal/arena.h"
#include "loom/runtime/execution/wait.h"
#include "loom/runtime/host/readiness.h"
#include "loom/runtime/storage/snapshot.h"
#include "loom/serve/service/text/checkpoint_request.h"
#include "loom/serve/service/text/context_registry.h"
#include "loom/serve/service/text/epoch.h"
#include "loom/serve/service/text/heartbeat.h"
#include "loom/serve/service/text/input_count.h"
#include "loom/serve/service/text/pending_queue.h"
#include "loom/serve/service/text/service.h"
#include "loom/serve/service/text/service_capacity.h"
#include "loom/service/execution_reconfiguration.h"
#include "loom/service/telemetry/tracing.h"

// Device work retained until readiness is consumed by the model owner.
typedef enum loom_serve_text_work_e {
  TEXT_WORK_NONE,
  TEXT_WORK_EPOCH,
  // Accepted epoch allocations precede independent native reclamation.
  TEXT_WORK_EPOCH_ALLOCATIONS,
  TEXT_WORK_CHECKPOINT,
  TEXT_WORK_TRIM,
  TEXT_WORK_RESERVE,
  TEXT_WORK_RETAIN,
  TEXT_WORK_PREFIX,
  TEXT_WORK_PREFIX_DISK_CAPTURE,
  TEXT_WORK_GROW,
} loom_serve_text_work_t;

// Exclusive host/VM borrow; input preparation may overlap an accepted epoch.
typedef enum loom_serve_text_cpu_work_e {
  TEXT_CPU_WORK_NONE,
  TEXT_CPU_WORK_PREPARE,
  TEXT_CPU_WORK_OUTPUT,
  TEXT_CPU_WORK_INPUT_COUNT,
  TEXT_CPU_WORK_GROW,
} loom_serve_text_cpu_work_t;

// Serialized service ownership shared by request admission, device epochs,
// and retirement. CPU jobs borrow only the fields described by their phase.
struct loom_serve_text_service_t {
  // Allocator for the service's host-only storage.
  iree_allocator_t host_allocator;
  // Borrowed model residency and its single host execution owner.
  loom_serve_text_model_t* model;
  // Borrowed optional image computation with independent preparation/residency.
  loom_service_finite_component_t* image;
  // Lazy independent projection owner; text-only requests allocate no window.
  loom_serve_text_media_projector_t* projector;
  // Last receipt in the current finite lookahead window; later arrivals do not
  // postpone a gathered cohort. Zero means no lookahead is pending.
  uint64_t media_preparation_end;
  // Native choice pool and text policy, joined before model retirement.
  loom_service_execution_reconfiguration_t* reconfiguration;
  // Borrowed deployment name, independent of the source policy identity.
  iree_string_view_t name;
  // Number of allocated device/session rows.
  iree_host_size_t row_count;
  // Resident owner ceiling, independent of active epoch size; zero is
  // unbounded.
  iree_host_size_t max_sessions;
  // Cold replacement directory, private to its CPU task until readiness joins.
  loom_serve_text_service_capacity_t growth;
  // Output bound when the client omits one.
  iree_host_size_t default_max_tokens;
  // Immutable model epoch geometry and execution choices.
  loom_serve_text_epoch_options_t scheduling;
  // Async NPU prefill offload policy and current health state.
  struct {
    loom_npu_mode_t mode;
    bool healthy;
  } npu;
  // Rotating admission priority, independent of row or request identity.
  iree_host_size_t cursor;
  // Irreversible admission seal after stop or a terminal service failure.
  bool stopping;
  // Proactor-timed reporting of copied state, independent of model readiness.
  loom_serve_text_heartbeat_t heartbeat;
  // Independent CPU/device publication; only the owner mutates model state.
  loom_runtime_readiness_t readiness;
  // Independent finite CPU borrower, reusable after final release.
  loom_runtime_readiness_task_t cpu_task;
  // Captured device dependency, independent of CPU preparation.
  loom_runtime_execution_wait_t device_wait;
  // Owner's device operation, retained until readiness is consumed.
  struct {
    // Owner-only operation discriminator; NONE means no callback is accepted.
    loom_serve_text_work_t work;
    // Exact work and feedback values captured by submission.
    loom_runtime_execution_frontier_t frontier;
    // Host observation before registering this operation's readiness wait.
    iree_time_t start_time;
    // Accepted epoch through readiness collection; zero for maintenance work.
    IREE_TRACE(iree_section_id_t section;)
  } completion;
  // Exclusive host/VM borrow, cleared only after task process release. Input
  // preparation selects among idle rows and may overlap device epoch work on
  // active rows; the owner leaves all idle completions unchanged until release.
  loom_serve_text_cpu_work_t cpu_work;
  // Retained cohort inputs and feedback through response CPU release.
  loom_serve_text_epoch_t epoch;
  // Independent known-input output bytes retained through response CPU release.
  loom_serve_text_capture_snapshot_t* capture;
  // One delivery receipt retaining validated names through device readiness.
  loom_serve_text_checkpoint_operation_t control;
  // Stateless CPU input queries, independent of generation rows and capacity.
  loom_serve_text_input_count_t input_counts;
  // Single-owner observation; CPU jobs never publish into this stream.
  loom_serve_text_telemetry_t telemetry;
  // Stable queued claims and selected-attempt bookkeeping, not device rows.
  loom_serve_text_pending_queue_t pending;
  // Request policy over the logical pool, not a second block allocator.
  struct {
    // Immutable logical geometry; availability is queried at observation.
    loom_serve_text_pool_usage_t geometry;
    // One maintenance cut, retained through independent release or exclusive
    // relocation. They cannot overlap and share this observation record.
    struct {
      // Retired rows released storage since the last accepted capture.
      bool pending;
      // Host observation time before submitting maintenance.
      iree_time_t start_time;
      // Exclusive relocation result, or the independent release counter origin
      // until collection replaces it with the completed delta.
      loom_serve_text_trim_result_t result;
    } trim;
    // An epoch the pool could not back yet. Waiting is normal while idle
    // workspace is returned; a wait that outlives the deadline sheds a request.
    struct {
      // First refusal of the current wait, or zero when not waiting.
      iree_time_t since;
      // Consecutive refused epoch submissions.
      uint64_t count;
    } wait;
  } pool;
  // Named native endpoints and their immutable host continuation state.
  loom_serve_text_checkpoint_registry_t checkpoints;
  // Named composable context layers backed by pinned prefix cache entries.
  loom_serve_text_context_registry_t contexts;
  // Evictable idle histories, independent of execution rows and explicit pins.
  loom_serve_text_session_cache_t cache;
  // Shared consumed-token frontiers, independent of completed chat histories.
  loom_serve_text_prefix_cache_t prefixes;
  // Next epoch span index to inspect when capturing multiple explicit
  // cache_control breakpoints sequentially after a retired epoch.
  iree_host_size_t prefix_capture_cursor;
  // Persistent NVMe prefix cache store and in-flight write-behind capture.
  struct {
    loom_serve_text_prefix_disk_store_t* store;
    loom_serve_text_prefix_entry_t* capturing_entry;
    loom_serve_text_session_t* capturing_context_session;
    loom_runtime_snapshot_t* capturing_snapshot;
    uint64_t capturing_supersede_id;
  } prefix_disk;
  // Prompt-end prefix capture. Prefill pauses once, `tail` tokens before a
  // replayed prompt's end, so the frontier a client's next turn extends is
  // retained; the rendered generation header lies after it. Zero tail disables
  // the pause. Prompts adding fewer than `minimum` tokens past their reused
  // prefix do not pause.
  struct {
    iree_host_size_t tail;
    iree_host_size_t minimum;
  } prefix_pause;
  // Shared CPU encoding scratch, copied into consumer-owned staged output.
  iree_string_builder_t scratch;
  // Shared validated tool records used after complete source parsing.
  loom_serve_text_tool_calls_t tool_calls;
  // Completion parser/formatter backing reused by all serialized output jobs.
  loom_serve_text_chat_scratch_t completion_scratch;
  // Stable retained records backed by the shared application host block pool.
  iree_arena_allocator_t session_records;
  // Owned directory sharing one model, command set and timeline.
  loom_serve_text_session_t** sessions;
  // Reusable readiness entries, indexed by resident identity, not span ordinal.
  loom_serve_ready_span_t* ready;
  // Reusable host bitmask scratch for constrained spans in the active epoch.
  // Lazily allocated on the first constrained step (zero memory when unused).
  struct {
    uint32_t* masks;
    iree_host_size_t slot_capacity;
    iree_host_size_t mask_words;
  } grammar;
  // Agentic telemetry counters/gauges exported via the "agentic" topic in
  // loom_serve_text_sample(). Protected by heartbeat.mutex for thread-safe
  // Prometheus scrapes.
  struct {
    uint64_t grammar_requests;
    uint64_t grammar_steps;
    uint64_t contexts_active;
    uint64_t cache_breakpoints;
  } agentic;
};

// Whether a CPU or device loan excludes another model-owner operation.
bool loom_serve_text_has_work(const loom_serve_text_service_t* service);

// Registers readiness for the just-submitted frontier without waiting.
iree_status_t loom_serve_text_await_work(loom_serve_text_service_t* service,
                                         loom_serve_text_work_t work);

// Lends the model and phase-specific host payload to one finite CPU job.
void loom_serve_text_schedule_cpu(loom_serve_text_service_t* service,
                                  loom_serve_text_cpu_work_t work,
                                  loom_runtime_cpu_work_fn_t run);

// Publishes owner-only model/session facts to the heartbeat snapshot.
void loom_serve_text_observe(loom_serve_text_service_t* service,
                             const char* phase);

// Plans and starts an asynchronous snapshot copy for NVMe write-behind of an
// already-retired RAM prefix cache entry. When `*out_started` is true,
// `captured->pending` is incremented and `TEXT_WORK_PREFIX_DISK_CAPTURE` is
// armed on `service`. When `out_already_persisted` is non-null, sets it to true
// if a pinned entry is already persisted or queued in the disk store.
iree_status_t loom_serve_text_start_prefix_disk_capture(
    loom_serve_text_service_t* service,
    loom_serve_text_prefix_entry_t* captured, bool* out_started,
    bool* out_already_persisted);

#endif  // LOOM_SERVE_SERVICE_TEXT_SERVICE_OWNER_H_
