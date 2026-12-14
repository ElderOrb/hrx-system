// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_NPU_DRIVER_H_
#define LOOM_SERVE_SERVICE_TEXT_NPU_DRIVER_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/npu/xdna_offload.h"
#include "loom/runtime/program/jit.h"
#include "loom/runtime/program/module.h"
#include "loom/runtime/program/preparation.h"
#include "loom/serve/service/text/stages.h"

#ifdef __cplusplus
extern "C" {
#endif

// Terminal outcome of one async NPU prefill epoch executed on the model-owned
// driver thread.
typedef enum loom_npu_epoch_outcome_e {
  // Stock GPU epoch; the async NPU driver was not invoked.
  LOOM_NPU_OUTCOME_NONE = 0,
  // Async NPU prefill epoch completed cleanly; service may call complete_epoch.
  LOOM_NPU_OUTCOME_OK = 1,
  // Recoverable NPU fault (XRT error or watchdog timeout) while GPU stayed
  // healthy AND loom_npu_drain_and_poison() returned true. Service MUST skip
  // complete_epoch() and call loom_serve_text_model_abort_epoch() instead.
  LOOM_NPU_OUTCOME_RECOVERABLE_FAULT = 2,
  // Unretirable device loss (GPU fence failure OR drain_and_poison() == false).
  // Parameter residency pin MUST NOT be released; service enters fatal
  // shutdown.
  LOOM_NPU_OUTCOME_FATAL_UNRETIRABLE = 3,
} loom_npu_epoch_outcome_t;

// Deterministic fault injection points for CPU abort tests and live Gate 3
// verification.
typedef enum loom_npu_fault_point_e {
  LOOM_NPU_FAULT_POINT_NONE = 0,
  LOOM_NPU_FAULT_POINT_AFTER_KV_APPEND = 1,
  LOOM_NPU_FAULT_POINT_AFTER_GDN_MUTATION = 2,
  LOOM_NPU_FAULT_POINT_AT_FINAL_JOIN = 3,
} loom_npu_fault_point_t;

typedef enum loom_npu_driver_fault_kind_e {
  LOOM_NPU_FAULT_KIND_NONE = 0,
  LOOM_NPU_FAULT_KIND_RECOVERABLE_XRT = 1,
  LOOM_NPU_FAULT_KIND_RECOVERABLE_TIMEOUT = 2,
  LOOM_NPU_FAULT_KIND_UNRETIRABLE_NPU = 3,
  LOOM_NPU_FAULT_KIND_UNRETIRABLE_GPU = 4,
  LOOM_NPU_FAULT_KIND_GPU_SUBMIT_ERROR = 5,
} loom_npu_driver_fault_kind_t;

// Single-source-of-truth default minimum token count for async NPU prefill
// eligibility and lone-prefill continuation-pairing suppression (Task 6).
#define LOOM_NPU_DEFAULT_MIN_TOKENS 512u

// Sync-point marker protocol embedded as 8-byte command.timestamp ops on
// %npu_bridge[((layer * 8) + sync_point) * 8] inside
// @flash_next_npu_prefill_{prefix,suffix,ple_suffix}. The driver slices the
// compiled command program around these markers without recording them into
// any HAL command buffer (zero GPU overhead, strictly wave-ordered).
#define LOOM_NPU_BRIDGE_HEADER_BYTES 4096ull
#define LOOM_NPU_SYNC_SLOTS_PER_LAYER 8u

typedef enum loom_npu_sync_point_e {
  LOOM_NPU_SYNC_NONE = 0,
  // GPU finished producing attention_mixed -> NPU_BRIDGE_OFF_ATTN_IN.
  // Driver waits GPU fence, launches GDN_Z or QSA_Q_HI, then submits ATTN_A.
  LOOM_NPU_SYNC_ATTN_IN_READY = 1,
  // GPU submitted ATTN_A; next CB (ATTN_GATE) consumes NPU_BRIDGE_OFF_ATTN_HI.
  // Driver waits in-flight NPU op, then submits ATTN_GATE.
  LOOM_NPU_SYNC_ATTN_HI_JOIN = 2,
  // GPU finished producing gated/qsa_attn_out -> NPU_BRIDGE_OFF_GATED_IN.
  // Driver waits GPU fence, launches GDN_OUT_HI or QSA_OUT_HI, submits OUT_LO.
  LOOM_NPU_SYNC_GATED_IN_READY = 3,
  // GPU submitted OUT_LO; next CB (HC_FFN) consumes NPU_BRIDGE_OFF_OUT_HI.
  // Driver waits in-flight NPU op, then submits HC_FFN.
  LOOM_NPU_SYNC_OUT_HI_JOIN = 4,
  // GPU finished producing ffn_mixed -> NPU_BRIDGE_OFF_FFN_IN.
  // Driver waits GPU fence, launches SHARED_FFN, submits MOE_ROUTED.
  LOOM_NPU_SYNC_FFN_IN_READY = 5,
  // GPU submitted MOE_ROUTED; next CB (EPILOGUE) consumes SHARED_OUT.
  // Driver waits in-flight NPU op, then submits EPILOGUE.
  LOOM_NPU_SYNC_SHARED_OUT_JOIN = 6,
} loom_npu_sync_point_t;

// Model-owned asynchronous prefill driver executing per-layer split GPU CBs
// overlapped with XDNA2 NPU projections outside submit_epoch().
typedef struct loom_npu_driver_t loom_npu_driver_t;

typedef struct loom_npu_driver_create_params_t {
  iree_hal_device_t* device;
  iree_hal_device_group_t* group;
  iree_hal_queue_t* dispatch;
  loom_runtime_execution_t* execution;
  iree_hal_command_buffer_mode_t command_mode;
  // Borrowed JIT catalog (still alive during TEXT_LOAD_LINK before release).
  loom_runtime_jit_t* jit;
  // Borrowed preparation declarations and compiled model stages.
  const loom_runtime_preparation_t* preparation;
  iree_host_size_t stage_count;
  const loom_serve_text_stage_t* stages;
  // Borrowed stage bindings (same array bound into native_module).
  const loom_runtime_stage_t* stage_bindings;
  // Optional model directory (for auto-discovering
  // <model_dir>/parameter/npu-prefill-manifest.json).
  iree_string_view_t model_directory;
  // Maximum token capacity for wide prefill bridge sizing.
  iree_host_size_t token_capacity;
  iree_allocator_t host_allocator;
} loom_npu_driver_create_params_t;

// Allocates and initializes the model-owned async NPU prefill driver.
// Reads LOOM_NPU_OFFLOAD, LOOM_NPU_MIN_TOKENS, LOOM_NPU_MANIFEST,
// LOOM_NPU_FORCE_SPLIT_GPU, LOOM_NPU_FAULT_INJECT, LOOM_NPU_ENABLE_OPS,
// LOOM_NPU_DISABLE_OPS, LOOM_NPU_BEGIN_LAYER, LOOM_NPU_END_LAYER, and
// LOOM_NPU_TRACE_TIMING.
// - When LOOM_NPU_OFFLOAD=off (and !LOOM_NPU_FORCE_SPLIT_GPU): returns OK with
//   *out_driver = NULL (zero threads, zero bridge memory, zero compile cost).
// - When LOOM_NPU_OFFLOAD=required and initialization fails: returns non-OK.
// - When LOOM_NPU_OFFLOAD=auto and NPU init fails: keeps driver with
//   npu_ctx = NULL (unhealthy -> transparent GPU fallback).
iree_status_t loom_npu_driver_create(
    const loom_npu_driver_create_params_t* params,
    loom_npu_driver_t** out_driver);

// Begins asynchronous retirement (attaches observer, releases bridge buffer
// once no epoch is active).
void loom_npu_driver_retire(loom_npu_driver_t* driver,
                            void (*wake)(void* user_data), void* user_data);

// Synchronous outer-thread wait until any active async epoch retires and
// releases its device buffers.
void loom_npu_driver_await_retirement(loom_npu_driver_t* driver);

// Returns true when no async epoch is currently executing on the driver thread.
bool loom_npu_driver_is_retired(loom_npu_driver_t* driver);

// Stops and joins the driver worker thread, releases recorded split CBs, bridge
// buffer, completion semaphore, and shuts down loom_npu_ctx_t. NULL-safe.
void loom_npu_driver_destroy(loom_npu_driver_t* driver);

// Peak transient workspace bytes required by compiled NPU split stages (0 if
// split stages are not active).
uint64_t loom_npu_driver_workspace_bytes(const loom_npu_driver_t* driver);

// Live configuration & health queries.
loom_npu_mode_t loom_npu_driver_mode(const loom_npu_driver_t* driver);
uint32_t loom_npu_driver_min_tokens(const loom_npu_driver_t* driver);
bool loom_npu_driver_is_healthy(const loom_npu_driver_t* driver);
bool loom_npu_driver_is_quarantined(const loom_npu_driver_t* driver);
bool loom_npu_driver_force_split_gpu(const loom_npu_driver_t* driver);
bool loom_npu_driver_can_offload(const loom_npu_driver_t* driver);
bool loom_npu_driver_epoch_active(const loom_npu_driver_t* driver);
loom_npu_epoch_outcome_t loom_npu_driver_epoch_outcome(
    const loom_npu_driver_t* driver);

// Copies and resets per-op executed NPU token counts for the last completed
// epoch.
void loom_npu_driver_take_op_tokens(loom_npu_driver_t* driver,
                                    uint64_t out_op_tokens[LOOM_NPU_OP_COUNT]);

// Consumes the terminal outcome and diagnostic status from the last async
// epoch after the caller handles completion or abort.
iree_status_t loom_npu_driver_consume_outcome(
    loom_npu_driver_t* driver, loom_npu_epoch_outcome_t* out_outcome);

// Prepares plan capture before synchronously invoking control.epoch_step on the
// serialized owner thread. Returns an interceptor to install on native_module.
void loom_npu_driver_begin_capture(
    loom_npu_driver_t* driver, uint32_t token_count,
    loom_runtime_module_interceptor_t* out_interceptor);

// Aborts an unsubmitted captured plan (e.g. if control.epoch_step failed
// synchronously before submission).
void loom_npu_driver_cancel_capture(loom_npu_driver_t* driver);

// Hands the captured plan to the background driver worker thread without
// waiting and returns the driver's completion frontier immediately.
iree_status_t loom_npu_driver_submit_captured(
    loom_npu_driver_t* driver, loom_runtime_execution_frontier_t* out_frontier);

// Test hooks for deterministic fault injection and context inspection.
void loom_npu_driver_inject_fault_for_test(loom_npu_driver_t* driver,
                                           loom_npu_fault_point_t point,
                                           loom_npu_driver_fault_kind_t kind,
                                           uint32_t delay_ms);
loom_npu_ctx_t* loom_npu_driver_ctx_for_test(loom_npu_driver_t* driver);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_NPU_DRIVER_H_
