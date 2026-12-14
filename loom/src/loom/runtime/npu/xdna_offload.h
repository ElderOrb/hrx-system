// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Async XDNA2 (Strix Halo NPU2) prefill GEMM offload runtime library.
//
// C-compatible public ABI for Loom's async prefill driver (`npu_driver.c`),
// service/model lifecycle, and standalone C++ tests. Zero compile-time XRT
// dependency: loads `libxrt_coreutil.so.2` dynamically at runtime via `dlopen`
// (or runs a deterministic CPU mock backend when `LOOM_NPU_BACKEND=mock`).

#ifndef LOOM_RUNTIME_NPU_XDNA_OFFLOAD_H_
#define LOOM_RUNTIME_NPU_XDNA_OFFLOAD_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle owning the async NPU worker thread, resident layer weights for
// [begin_layer, end_layer), and pre-allocated ping-pong staging BO pool.
typedef struct loom_npu_ctx loom_npu_ctx_t;

// Monotonic non-zero submission ticket returned by `loom_npu_submit`.
typedef uint64_t loom_npu_ticket_t;

typedef enum loom_npu_mode_t {
  LOOM_NPU_MODE_OFF = 0,
  LOOM_NPU_MODE_AUTO = 1,
  LOOM_NPU_MODE_REQUIRED = 2,
} loom_npu_mode_t;

typedef enum loom_npu_op_t {
  LOOM_NPU_OP_GDN_Z = 0,       // [T, 2048] bf16 -> [T, N_z] bf16
  LOOM_NPU_OP_GDN_OUT_HI = 1,  // [T, 4096] bf16 -> [T, N_o] bf16
  LOOM_NPU_OP_QSA_Q_HI = 2,    // [T, 2048] bf16 -> [T, N_q] bf16 (upper heads)
  LOOM_NPU_OP_QSA_OUT_HI = 3,  // [T, 4096] bf16 -> [T, N_o] bf16
  LOOM_NPU_OP_SHARED_FFN = 4,  // [T, 2048] bf16 -> [T, 2048] bf16
  LOOM_NPU_OP_COUNT = 5,
} loom_npu_op_t;

typedef enum loom_npu_fault_kind_t {
  LOOM_NPU_FAULT_NONE = 0,
  // Recoverable XRT error -> healthy=false, drain retires cleanly (true).
  LOOM_NPU_FAULT_RUNTIME_ERROR = 1,
  // Watchdog expiry -> healthy=false, drain retires cleanly (true).
  LOOM_NPU_FAULT_TIMEOUT_RECOVERABLE = 2,
  // Stuck/unretirable DMA -> drain_and_poison quarantines BOs & returns false.
  LOOM_NPU_FAULT_UNRETIRABLE = 3,
} loom_npu_fault_kind_t;

// Initializes an async XDNA2 NPU offload context for layers
// `[begin_layer, end_layer)` from a Task 3 `schema_version: 1` manifest.
//
// - `LOOM_NPU_MODE_OFF`: sets `*out_ctx = NULL` and returns `iree_ok_status()`.
// - `LOOM_NPU_MODE_AUTO`: on invalid manifest/grid/SHA-256, missing XRT, or
//   missing xclbin artifacts, logs a diagnostic, sets `*out_ctx = NULL`, and
//   returns `iree_ok_status()`.
// - `LOOM_NPU_MODE_REQUIRED`: fails loudly with a non-OK status and sets
//   `*out_ctx = NULL`.
iree_status_t loom_npu_init(const char* manifest_path,
                            uint32_t begin_layer,
                            uint32_t end_layer,
                            uint32_t max_tile_tokens,
                            loom_npu_mode_t mode,
                            loom_npu_ctx_t** out_ctx);

// Enqueues an asynchronous NPU offload operation on the dedicated worker thread
// and returns immediately with a monotonic `*out_ticket` (never blocks on XRT).
//
// Callers must keep `input_bf16` and `output_bf16` valid until either
// `loom_npu_wait(ctx, ticket, ...)` completes or `loom_npu_drain_and_poison(ctx)`
// returns `true`. The runtime writes strictly rows `[0 .. tokens)` of
// `output_bf16` and never touches rows past `tokens`.
iree_status_t loom_npu_submit(loom_npu_ctx_t* ctx,
                              loom_npu_op_t op,
                              uint32_t layer,
                              uint32_t tokens,
                              const uint16_t* input_bf16,
                              uint16_t* output_bf16,
                              loom_npu_ticket_t* out_ticket);

// Waits up to `timeout_ms` for `ticket` to complete. On watchdog expiry or
// worker error, marks the context unhealthy atomically and returns a non-OK
// status (`IREE_STATUS_DEADLINE_EXCEEDED` on timeout).
iree_status_t loom_npu_wait(loom_npu_ctx_t* ctx,
                            loom_npu_ticket_t ticket,
                            uint32_t timeout_ms);

// Poisons the context against new work, cancels queued-not-started tickets, and
// waits up to the drain grace period for any in-flight worker/XRT op to retire.
//
// Returns `true` ONLY if every in-flight operation retired cleanly so caller
// buffers can be safely reused/freed. Returns `false` if an in-flight op is
// unretirable, in which case active staging BOs are quarantined (never freed or
// reused) to prevent DMA into freed memory.
bool loom_npu_drain_and_poison(loom_npu_ctx_t* ctx);

// Lock-free health probe. Returns `true` iff `ctx != NULL` and no runtime
// fault, timeout, or poison has occurred.
bool loom_npu_is_healthy(const loom_npu_ctx_t* ctx);

// Returns the active output column width in BF16 elements for `op` (`N_z` for
// `GDN_Z`, `N_o` for `GDN_OUT_HI`/`QSA_OUT_HI`, `N_q` for `QSA_Q_HI`, and
// `2048` when `SHARED_FFN` is enabled since `SHARED_FFN` outputs `[T, 2048]`),
// or `0` if disabled or `ctx == NULL`.
uint32_t loom_npu_op_width(const loom_npu_ctx_t* ctx, loom_npu_op_t op);

// Safely drains (if not already poisoned), joins (or detaches if quarantined)
// the worker thread, and releases non-quarantined resources. Safe with NULL.
void loom_npu_shutdown(loom_npu_ctx_t* ctx);

// Deterministic test hook for Gate 3 fault injection. Injects `fault_kind` on
// the next execution of `(layer, op)` (`LOOM_NPU_FAULT_NONE` clears).
void loom_npu_inject_fault_for_test(loom_npu_ctx_t* ctx,
                                    uint32_t layer,
                                    loom_npu_op_t op,
                                    loom_npu_fault_kind_t fault_kind);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_NPU_XDNA_OFFLOAD_H_
