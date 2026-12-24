// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_PREFIX_CACHE_H_
#define LOOM_SERVE_SERVICE_TEXT_PREFIX_CACHE_H_

#include "loom/runtime/storage/snapshot.h"
#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/model.h"

#ifdef __cplusplus
extern "C" {
#endif

// An exact consumed-token and complete ordered-media frontier, independent of
// canonical chat histories. The service owner protects a selected record
// through reservation readiness.
typedef struct loom_serve_text_prefix_entry_t {
  // Owned immutable endpoint; NULL denotes an available record.
  loom_serve_text_checkpoint_t* state;
  // Owned token IDs that produced state, with no selected/unconsumed token.
  int32_t* tokens;
  // Consumed positions and number of IDs in tokens.
  iree_host_size_t count;
  // Exact ordered request media identity contributing to state.
  loom_serve_text_chat_media_identity_t media;
  // Monotonic last successful admission or capture, for cold LRU eviction.
  uint64_t serial;
  // Prepared requests borrowing this immutable record across media work.
  iree_host_size_t pending;
  // Captured at a prompt-end pause rather than a chunk boundary. A later
  // prompt-end capture extending this history may take over its record.
  bool tail;
  // Imported as a cold checkpoint from persistent disk storage; avoids
  // triggering redundant write-behind capture back to disk.
  bool from_disk;
  // Captured at an explicit composable-context cache_control breakpoint.
  // Protected from tail takeover and preferred over unpinned entries during
  // LRU eviction.
  bool pinned;
  // True when every media projection recorded in |media| lies strictly inside
  // [0, count), allowing later requests with appended images after |count| to
  // reuse this prefix safely.
  bool media_complete;
} loom_serve_text_prefix_entry_t;

typedef struct loom_serve_text_prefix_cache_t {
  // Allocator owning records and their compact token copies.
  iree_allocator_t host_allocator;
  // Fixed records mutated only by the serialized service owner.
  loom_serve_text_prefix_entry_t* entries;
  // Configured endpoint bound; zero disables lookup and capture.
  iree_host_size_t capacity;
  // Occupied records, including captures awaiting device readiness.
  iree_host_size_t count;
  // Monotonic recency identity, independent of session/request identity.
  uint64_t serial;
} loom_serve_text_prefix_cache_t;

// Allocates host records only. Native checkpoint capacity is reserved by the
// model configuration. Partial initialization supports reset/deinitialize.
iree_status_t loom_serve_text_prefix_cache_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_prefix_cache_t* out_cache);

// Releases normal completed owners. Failed readiness leaves native handles to
// model destruction; host copies can retire after CPU borrowers relinquish.
void loom_serve_text_prefix_cache_reset(loom_serve_text_prefix_cache_t* cache,
                                        iree_status_code_t terminal_code);
void loom_serve_text_prefix_cache_deinitialize(
    loom_serve_text_prefix_cache_t* cache);

// Finds the longest exact strict token prefix with the same complete ordered
// media identity. At least one known input remains so selection runs normally;
// this never synthesizes a selected pending token. Lookup is cold admission
// work and does not change recency on failed retries.
loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens);

// Like loom_serve_text_prefix_cache_find(), but when |media_spans| are provided
// also allows matching a |media_complete| prefix whose ordered media identity
// is an exact prefix of |chat| and whose projections all lie strictly inside
// [0, entry->count), with all newly appended images starting at >= entry->count.
loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find_for_input(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens,
    const loom_serve_text_media_span_t* media_spans,
    iree_host_size_t media_span_count);

// Records one successful admission using an endpoint, not a lookup attempt.
void loom_serve_text_prefix_cache_touch(loom_serve_text_prefix_cache_t* cache,
                                        loom_serve_text_prefix_entry_t* entry);

// Captures a natural intermediate prefill frontier. A matching ancestor may
// extend into an empty record once count reaches extension_start, unless that
// ancestor already reaches it. The caller derives extension_start from the
// prompt length and maximum scheduled prefill window. Descendants never evict
// an entry; new branches use ordinary LRU. The whole-request media key prevents
// a partial frontier from aliasing differently placed media. The row has
// completed accepted work; its active completion reservation survives capture.
// A new branch in a full table evicts its oldest unprotected entry. Capacity
// denial is ordinary: a zero frontier means no submitted pin. Any frontier must
// retire before lookup, eviction or further model mutation. Failure leaves
// accepted native ownership with the outer model.
//
// A tail capture records a prompt-end frontier that a client's next turn is
// expected to extend. It ignores the chunk-boundary extension window: unless
// an equal frontier is retained, it replaces an unborrowed tail ancestor of the
// same history, else a free record, else the oldest unprotected entry.
iree_status_t loom_serve_text_prefix_cache_submit(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    loom_serve_text_row_t* row, iree_host_size_t count, const int32_t* tokens,
    iree_host_size_t extension_start, bool tail, bool pinned,
    bool media_boundary, iree_host_size_t media_count, bool media_complete,
    const loom_serve_text_prefix_entry_t* protected_entry, bool* out_evicted,
    loom_runtime_execution_frontier_t* out_frontier,
    loom_serve_text_prefix_entry_t** out_entry);

// Returns whether |cache| has an empty slot or an unborrowed evictable slot
// (including |replaceable_entry| when it has no pending borrows) so a cold
// snapshot loaded from disk can be imported.
bool loom_serve_text_prefix_cache_can_import(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* replaceable_entry);

// Imports a cold host snapshot loaded from persistent storage into the RAM
// prefix cache. Prefers an exact existing entry, then an empty slot, then the
// oldest unborrowed slot other than |protected_entry|, and finally replaces
// |protected_entry| itself when it has no pending borrows (only after
// validating snapshot geometry and allocating host metadata). Sets
// |*out_evicted| when an existing RAM slot was evicted to make room. Returns
// OK with NULL |*out_entry| when no RAM slot or native checkpoint slot is
// available.
iree_status_t loom_serve_text_prefix_cache_import_cold(
    loom_serve_text_prefix_cache_t* cache, loom_serve_text_model_t* model,
    const loom_serve_text_chat_t* chat, uint32_t position,
    uint32_t source_position, bool tail, bool pinned, const int32_t* tokens,
    loom_runtime_snapshot_t* snapshot,
    const loom_serve_text_prefix_entry_t* protected_entry, bool* out_evicted,
    loom_serve_text_prefix_entry_t** out_entry);

// Releases one unborrowed endpoint at a successfully retired model boundary.
// The caller schedules physical trim after logical release.
void loom_serve_text_prefix_cache_release(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_entry_t* entry);
bool loom_serve_text_prefix_cache_evict(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry);

// Marks each reference eviction could release for one source retention query.
// The caller clears all model marks after that query, including on failure.
void loom_serve_text_prefix_cache_select_reclaimable(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_PREFIX_CACHE_H_
