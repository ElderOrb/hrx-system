// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_PREFIX_DISK_STORE_H_
#define LOOM_SERVE_SERVICE_TEXT_PREFIX_DISK_STORE_H_

#include "iree/base/api.h"
#include "loom/runtime/storage/snapshot.h"

#ifdef __cplusplus
extern "C" {
#endif

// SHA-256 digest width in bytes for model fingerprints and media identities.
#define LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES 32
// Default maximum total bytes persisted under a model's cache subdirectory.
#define LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_BYTES \
  ((uint64_t)64ull * 1024ull * 1024ull * 1024ull)
// Default minimum consumed token count required before persisting or matching.
#define LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MIN_TOKENS 2048
// Default minimum additional tokens beyond the longest matching ancestor before
// persisting a descendant prefix.
#define LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MIN_DELTA_TOKENS 1024
// Default upper bound on queued + active asynchronous disk write jobs.
#define LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_PENDING_WRITES 4

typedef struct loom_serve_text_prefix_disk_options_t {
  // Root directory for persistent prefix cache files. An empty view disables
  // disk caching at the caller and is rejected by create().
  iree_string_view_t directory;
  // Maximum total on-disk bytes stored under this model's subdirectory.
  // Zero uses LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_BYTES.
  uint64_t max_bytes;
  // Minimum consumed token count required before persisting or matching.
  // Treated literally as passed (zero allows any positive token count).
  iree_host_size_t min_tokens;
  // Minimum token delta beyond the longest persisted or in-flight ancestor
  // before persisting a descendant (including tail frontiers). Treated
  // literally as passed.
  iree_host_size_t min_delta_tokens;
  // Maximum pending (queued + active) asynchronous write jobs before dropping
  // additional writes. Zero uses
  // LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_PENDING_WRITES.
  iree_host_size_t max_pending_writes;
} loom_serve_text_prefix_disk_options_t;

typedef struct loom_serve_text_prefix_disk_stats_t {
  uint64_t hits;
  uint64_t misses;
  uint64_t writes;
  uint64_t writes_dropped;
  uint64_t evictions;
  uint64_t errors;
  uint64_t read_bytes;
  uint64_t write_bytes;
  uint64_t entry_count;
  uint64_t stored_bytes;
} loom_serve_text_prefix_disk_stats_t;

typedef struct loom_serve_text_prefix_disk_match_t {
  bool found;
  uint64_t entry_id;
  uint32_t position;
  uint32_t source_position;
  bool tail;
  bool pinned;
} loom_serve_text_prefix_disk_match_t;

typedef struct loom_serve_text_prefix_disk_store_t
    loom_serve_text_prefix_disk_store_t;
typedef struct loom_serve_text_prefix_disk_read_t
    loom_serve_text_prefix_disk_read_t;

// Returns the expected snapshot payload byte length for a valid |position|, or
// zero if |position| is invalid for the model.
typedef iree_host_size_t (*loom_serve_text_prefix_disk_expected_bytes_fn_t)(
    void* user_data, uint32_t position);

// Invoked from the background I/O worker thread when an uncancelled async read
// completes. Must be non-blocking and must not reenter the read handle or
// destroy the store.
typedef void (*loom_serve_text_prefix_disk_wake_fn_t)(void* user_data);

// Returns default options with an empty directory.
loom_serve_text_prefix_disk_options_t
loom_serve_text_prefix_disk_options_default(void);

// Creates a persistent prefix disk store scoped to |model_fingerprint| under
// |options->directory|, creating directories as needed, scanning and validating
// existing entries, cleaning stale temporary files and corrupt files, enforcing
// |max_bytes|, and starting the background I/O worker thread.
iree_status_t loom_serve_text_prefix_disk_store_create(
    const loom_serve_text_prefix_disk_options_t* options,
    const uint8_t model_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES],
    loom_serve_text_prefix_disk_expected_bytes_fn_t expected_bytes_fn,
    void* expected_bytes_ctx, iree_allocator_t host_allocator,
    loom_serve_text_prefix_disk_store_t** out_store);

// Stops and joins the background worker thread, discards remaining queued jobs,
// releases retained snapshots, and frees the store. Accepts NULL.
void loom_serve_text_prefix_disk_store_destroy(
    loom_serve_text_prefix_disk_store_t* store);

iree_host_size_t loom_serve_text_prefix_disk_store_min_tokens(
    const loom_serve_text_prefix_disk_store_t* store);

iree_host_size_t loom_serve_text_prefix_disk_store_min_delta_tokens(
    const loom_serve_text_prefix_disk_store_t* store);

// Pure in-memory index lookup for the longest strict token prefix
// (entry.count < token_count and entry.count >= min_tokens) with matching
// ordered media digests. Does not modify hits, misses, or LRU recency.
bool loom_serve_text_prefix_disk_store_find(
    loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens,
    loom_serve_text_prefix_disk_match_t* out_match);

// Increments the miss counter when admission decides no disk entry is usable.
void loom_serve_text_prefix_disk_store_record_miss(
    loom_serve_text_prefix_disk_store_t* store);

// Returns true if a prefix should be persisted given min_tokens, queue depth,
// max_bytes (when expected_bytes_fn is provided), deduplication against live +
// in-flight entries, and min_delta_tokens from the longest persisted or
// in-flight ancestor. If |tail| is true and the longest ancestor is a persisted
// tail entry, writes its entry_id to |*out_supersede_id| (otherwise sets
// |*out_supersede_id| to zero). Pure query; does not mutate store statistics.
bool loom_serve_text_prefix_disk_store_should_persist(
    loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens, bool tail,
    uint64_t* out_supersede_id);

// Same pure eligibility check as should_persist, additionally reporting in
// |*out_dropped| when a policy-eligible write was skipped solely due to write
// queue backpressure or exceeding max_bytes (so the caller can skip device-to-
// host DMA copy and account writes_dropped via record_write_dropped).
bool loom_serve_text_prefix_disk_store_plan_write(
    loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens, bool tail,
    uint64_t* out_supersede_id, bool* out_dropped);

// Variant of plan_write supporting explicit composable-context |pinned| layers.
// When |pinned| is true, min_tokens and min_delta_tokens thresholds are
// bypassed and tail superseding is disabled. When |out_already_persisted| is
// non-null, sets it to true ONLY when returning false because an exact match
// (with pinned=true if |pinned| is requested) already exists on disk or in an
// in-flight write.
bool loom_serve_text_prefix_disk_store_plan_write_pinned(
    loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens, bool tail, bool pinned,
    uint64_t* out_supersede_id, bool* out_dropped, bool* out_already_persisted);

// Increments the writes_dropped counter when the caller skips or aborts a
// policy-eligible write before enqueue_write (e.g., plan_write backpressure,
// oversized snapshot exceeding max_bytes, or pre-transfer host OOM).
void loom_serve_text_prefix_disk_store_record_write_dropped(
    loom_serve_text_prefix_disk_store_t* store);

// Non-blocking enqueue of an asynchronous write. Copies token IDs and media
// digests and retains |snapshot| on acceptance. Returns false without retaining
// |snapshot| on backpressure (incrementing writes_dropped), oversized file
// exceeding max_bytes (incrementing writes_dropped), duplicate live/in-flight
// prefix, invalid arguments, or host OOM (incrementing errors).
bool loom_serve_text_prefix_disk_store_enqueue_write(
    loom_serve_text_prefix_disk_store_t* store, uint32_t position,
    uint32_t source_position, bool tail, uint64_t supersede_id,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    const int32_t* tokens, loom_runtime_snapshot_t* snapshot);

bool loom_serve_text_prefix_disk_store_enqueue_write_pinned(
    loom_serve_text_prefix_disk_store_t* store, uint32_t position,
    uint32_t source_position, bool tail, bool pinned, uint64_t supersede_id,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    const int32_t* tokens, loom_runtime_snapshot_t* snapshot);

// Enqueues a priority asynchronous read for live |entry_id|, pinning its file
// against eviction/unlinking until disk I/O finishes. Returns
// IREE_STATUS_NOT_FOUND if |entry_id| is absent or already removed.
iree_status_t loom_serve_text_prefix_disk_store_enqueue_read(
    loom_serve_text_prefix_disk_store_t* store, uint64_t entry_id,
    loom_serve_text_prefix_disk_wake_fn_t wake_fn, void* wake_ctx,
    loom_serve_text_prefix_disk_read_t** out_read);

// Returns true once the asynchronous read has completed (successfully or with
// error/cancellation).
bool loom_serve_text_prefix_disk_read_is_complete(
    const loom_serve_text_prefix_disk_read_t* read);

// Transfers ownership of the loaded snapshot from a completed read handle.
// Fails with FAILED_PRECONDITION if incomplete or already taken, or returns the
// underlying read failure status (e.g., DATA_LOSS on checksum mismatch).
iree_status_t loom_serve_text_prefix_disk_read_take_snapshot(
    loom_serve_text_prefix_disk_read_t* read,
    loom_runtime_snapshot_t** out_snapshot, uint32_t* out_position,
    uint32_t* out_source_position, bool* out_tail);

iree_status_t loom_serve_text_prefix_disk_read_take_snapshot_pinned(
    loom_serve_text_prefix_disk_read_t* read,
    loom_runtime_snapshot_t** out_snapshot, uint32_t* out_position,
    uint32_t* out_source_position, bool* out_tail, bool* out_pinned);

// Marks |read| cancelled, clears its wake callback (synchronizing with any
// in-progress callback invocation so wake_fn is guaranteed never to run after
// this call returns), releases any untaken snapshot, and releases the caller's
// reference. Accepts NULL.
void loom_serve_text_prefix_disk_read_cancel_and_release(
    loom_serve_text_prefix_disk_read_t* read);

// Deterministic barrier that waits until all queued and active worker jobs have
// completed. Intended for tests.
void loom_serve_text_prefix_disk_store_flush_for_test(
    loom_serve_text_prefix_disk_store_t* store);

// Snapshots current store statistics into |*out_stats|.
void loom_serve_text_prefix_disk_store_stats(
    loom_serve_text_prefix_disk_store_t* store,
    loom_serve_text_prefix_disk_stats_t* out_stats);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_PREFIX_DISK_STORE_H_
