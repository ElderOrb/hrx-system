// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_SNAPSHOT_H_
#define LOOM_RUNTIME_STORAGE_SNAPSHOT_H_

#include "loom/runtime/execution/execution.h"

#ifdef __cplusplus
extern "C" {
#endif

// Packed host-owned contents in caller-defined logical order. No device
// addresses or physical block identities survive in a completed snapshot.
typedef struct loom_runtime_snapshot_t loom_runtime_snapshot_t;

// A validated range in a caller-owned logical transfer plan. Buffer indices
// address the supplied exported roots, including their retirement tracking.
typedef struct loom_runtime_snapshot_range_t {
  // Root slot in the buffer table.
  iree_host_size_t buffer_index;
  // Byte offset relative to that root view.
  iree_device_size_t offset;
  // Nonzero number of bytes packed at this logical position.
  iree_device_size_t length;
} loom_runtime_snapshot_range_t;

// Enqueues capture of the concatenated ranges after preceding execution work.
// Returns an owned snapshot on successful submission, without waiting. Its
// payload is usable only after the resulting execution frontier succeeds.
// The caller retains source backing and excludes mutation until that frontier
// completes. Failed readiness does not authorize unmapping source backing.
// Metadata and root handles are borrowed only during this call. Accepted queue
// operations retain the payload even if submission fails or the caller releases
// its snapshot reference before completion.
iree_status_t loom_runtime_snapshot_capture(
    loom_runtime_execution_t* execution, iree_host_size_t buffer_count,
    iree_hal_buffer_t* const* buffers, iree_host_size_t range_count,
    const loom_runtime_snapshot_range_t* ranges,
    iree_allocator_t host_allocator, loom_runtime_snapshot_t** out_snapshot);

// Enqueues restore of a completed snapshot into caller-admitted backed ranges
// with the same logical lengths and order used for capture. Physical buffers
// and offsets may differ. Returns without waiting; queued operations retain
// the payload independently of caller ownership. The caller retains target
// backing and orders consumers after the resulting execution frontier.
// Platform/submission failure is terminal, not a partially resumed session.
iree_status_t loom_runtime_snapshot_restore(
    loom_runtime_snapshot_t* snapshot, loom_runtime_execution_t* execution,
    iree_host_size_t buffer_count, iree_hal_buffer_t* const* buffers,
    iree_host_size_t range_count, const loom_runtime_snapshot_range_t* ranges);

// Retained host payload bytes, excluding the small ownership header. Null is
// accepted and reports zero; these bytes are not device pool commitment.
iree_host_size_t loom_runtime_snapshot_size(
    const loom_runtime_snapshot_t* snapshot);

// Borrowed immutable view of the packed host payload bytes. Returns {NULL, 0}
// for NULL or zero-length snapshots.
iree_const_byte_span_t loom_runtime_snapshot_const_data(
    const loom_runtime_snapshot_t* snapshot);

// Allocates an uninitialized host snapshot of |length| bytes with an initial
// reference count of one. Intended for loading externally persisted snapshot
// payloads before restoring them to device memory. If |out_data| is non-NULL,
// receives a writable pointer to the payload (or NULL when |length| is zero).
iree_status_t loom_runtime_snapshot_allocate(
    iree_host_size_t length, iree_allocator_t host_allocator,
    loom_runtime_snapshot_t** out_snapshot, uint8_t** out_data);

// Retains an additional caller reference to |snapshot|. Accepts NULL.
void loom_runtime_snapshot_retain(loom_runtime_snapshot_t* snapshot);

// Releases caller ownership without waiting for queued captures or restores.
// The host payload is freed after its final queue/caller reference. Accepts
// NULL.
void loom_runtime_snapshot_release(loom_runtime_snapshot_t* snapshot);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_STORAGE_SNAPSHOT_H_
