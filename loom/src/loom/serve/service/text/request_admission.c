// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/request_admission.h"

#include <string.h>

#include "iree/base/threading/mutex.h"
#include "loom/runtime/storage/snapshot.h"
#include "loom/serve/media/digest.h"
#include "loom/serve/service/text/pending_continuation.h"
#include "loom/serve/service/text/prefix_disk_store.h"
#include "loom/serve/service/text/reservation.h"
#include "loom/serve/service/text/retention.h"

_Static_assert(sizeof(loom_serve_media_digest_t) ==
                   LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES,
               "media digest width must match prefix disk digest width");

static void loom_serve_text_prefix_disk_wake(void* user_data) {
  loom_serve_text_service_t* service = user_data;
  loom_runtime_readiness_notify(&service->readiness);
}

static bool loom_serve_text_prefix_disk_find_for_chat(
    loom_serve_text_service_t* service, const loom_serve_text_chat_t* chat,
    iree_host_size_t token_count, const int32_t* tokens,
    loom_serve_text_prefix_disk_match_t* out_match) {
  memset(out_match, 0, sizeof(*out_match));
  const iree_host_size_t media_count = chat->projections.count;
  if (!media_count) {
    return loom_serve_text_prefix_disk_store_find(
        service->prefix_disk.store, 0, NULL, token_count, tokens, out_match);
  }
  uint8_t stack_digests[16 * LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES];
  uint8_t* heap_digests = NULL;
  uint8_t* digests = stack_digests;
  if (media_count > 16) {
    iree_status_t alloc_status = iree_allocator_malloc_array(
        service->host_allocator, media_count,
        LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES, (void**)&heap_digests);
    if (!iree_status_is_ok(alloc_status)) {
      iree_status_ignore(alloc_status);
      return false;
    }
    digests = heap_digests;
  }
  for (iree_host_size_t i = 0; i < media_count; ++i) {
    memcpy(digests + i * LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES,
           chat->projections.values[i].identity_digest.bytes,
           LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES);
  }
  const bool found = loom_serve_text_prefix_disk_store_find(
      service->prefix_disk.store, media_count, digests, token_count, tokens,
      out_match);
  iree_allocator_free(service->host_allocator, heap_digests);
  return found;
}

// Publication reads only owner-managed entries, never borrowed row/VM state.
void loom_serve_text_pending_observe(loom_serve_text_service_t* service) {
  iree_slim_mutex_lock(&service->heartbeat.mutex);
  service->heartbeat.snapshot.queued_requests =
      service->pending.count + service->input_counts.count;
  service->heartbeat.snapshot.oldest_queued_arrival =
      service->pending.count ? service->pending.values[0]->receipt.arrival_time
                             : 0;
  if (service->input_counts.count) {
    const iree_time_t arrival =
        service->input_counts.requests[0].receipt.arrival_time;
    service->heartbeat.snapshot.oldest_queued_arrival =
        service->pending.count
            ? iree_min(service->heartbeat.snapshot.oldest_queued_arrival,
                       arrival)
            : arrival;
  }
  iree_slim_mutex_unlock(&service->heartbeat.mutex);
}

static void loom_serve_text_pending_remove(loom_serve_text_service_t* service,
                                           iree_host_size_t index) {
  loom_serve_text_pending_queue_remove(&service->pending, index);
  loom_serve_text_pending_observe(service);
}

void loom_serve_text_pending_cancel(loom_serve_text_service_t* service,
                                    iree_host_size_t index) {
  loom_serve_text_pending_queue_cancel(&service->pending, index,
                                       service->projector);
  loom_serve_text_pending_observe(service);
}

void loom_serve_text_pending_cancel_failed(loom_serve_text_service_t* service,
                                           bool* out_progress) {
  const bool candidate_borrowed =
      service->cpu_work == TEXT_CPU_WORK_PREPARE ||
      service->completion.work == TEXT_WORK_RESERVE ||
      service->completion.work == TEXT_WORK_RETAIN;
  if (loom_serve_text_pending_queue_cancel_failed(
          &service->pending,
          candidate_borrowed ? service->pending.prepared.request : NULL,
          service->cpu_work == TEXT_CPU_WORK_PREPARE, service->projector)) {
    *out_progress = true;
    loom_serve_text_pending_observe(service);
  }
}

static void loom_serve_text_record_trim(loom_serve_text_service_t* service) {
  const loom_runtime_storage_statistics_t memory =
      loom_serve_text_model_memory_statistics(service->model);
  const loom_service_text_trim_record_t value = {
      .duration_ns = iree_time_now() - service->pool.trim.start_time,
      .moved_blocks = service->pool.trim.result.moved_blocks,
      .copied_bytes = service->pool.trim.result.copied_bytes,
      .released_bytes = service->pool.trim.result.released_bytes,
      .committed_bytes = memory.committed_bytes};
  loom_service_text_record(service->telemetry.stream, &LOOM_SERVICE_TEXT_TRIM,
                           0, &value, sizeof(value));
}

iree_status_t loom_serve_text_collect_reclaim(
    loom_serve_text_service_t* service, bool* out_progress) {
  if (!loom_serve_text_model_is_reclaiming(service->model)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_model_collect_reclaim(service->model));
  if (!loom_serve_text_model_is_reclaiming(service->model)) {
    service->pool.trim.result.released_bytes =
        loom_serve_text_model_memory_statistics(service->model).released_bytes -
        service->pool.trim.result.released_bytes;
    loom_serve_text_record_trim(service);
    *out_progress = true;
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_submit_reclaim(loom_serve_text_service_t* service,
                                             bool* out_progress) {
  if (!service->pool.trim.pending ||
      loom_serve_text_model_is_reclaiming(service->model)) {
    return iree_ok_status();
  }
  service->pool.trim.start_time = iree_time_now();
  service->pool.trim.result = (loom_serve_text_trim_result_t){
      .released_bytes = loom_serve_text_model_memory_statistics(service->model)
                            .released_bytes};
  IREE_RETURN_IF_ERROR(loom_serve_text_model_submit_reclaim(service->model));
  service->pool.trim.pending = false;
  *out_progress = true;
  if (loom_serve_text_model_is_reclaiming(service->model)) {
    return loom_serve_text_collect_reclaim(service, out_progress);
  }
  service->pool.trim.result.released_bytes = 0;
  loom_serve_text_record_trim(service);
  return iree_ok_status();
}

// Reclaim completed ownership at an epoch boundary or after admission denial.
// Compaction itself admits its temporary destinations and may leave a sparse
// map when moving would exceed the shared physical budget.
iree_status_t loom_serve_text_submit_trim(loom_serve_text_service_t* service) {
  if (loom_serve_text_model_is_reclaiming(service->model) ||
      (!service->pool.trim.pending &&
       !loom_serve_text_model_needs_compaction(service->model))) {
    return iree_ok_status();
  }
  loom_serve_text_observe(service, "trim");
  service->pool.trim.start_time = iree_time_now();
  const loom_runtime_execution_frontier_t previous =
      service->completion.frontier;
  IREE_RETURN_IF_ERROR(loom_serve_text_model_submit_trim(
      service->model, &service->pool.trim.result,
      &service->completion.frontier));
  // The owner already consumed this frontier. Empty maintenance needs no
  // asynchronous wait, callback, or extra scheduler turn to consume it again.
  const loom_runtime_execution_frontier_t next = service->completion.frontier;
  if (previous.semaphores[0] == next.semaphores[0] &&
      previous.semaphores[1] == next.semaphores[1] &&
      previous.values[0] == next.values[0] &&
      previous.values[1] == next.values[1]) {
    return loom_serve_text_complete_trim(service);
  }
  return loom_serve_text_await_work(service, TEXT_WORK_TRIM);
}

iree_status_t loom_serve_text_complete_trim(
    loom_serve_text_service_t* service) {
  loom_serve_text_trim_result_t* result = &service->pool.trim.result;
  bool complete = false;
  IREE_RETURN_IF_ERROR(loom_serve_text_model_complete_trim(
      service->model, result, &complete, &service->completion.frontier));
  if (!complete) {
    return loom_serve_text_await_work(service, TEXT_WORK_TRIM);
  }
  service->pool.trim.pending = false;
  loom_serve_text_record_trim(service);
  return iree_ok_status();
}

static void loom_serve_text_reset_session(loom_serve_text_service_t* service,
                                          loom_serve_text_session_t* session) {
  loom_serve_text_telemetry_session_end(&service->telemetry,
                                        &session->lifetime);
  loom_serve_text_row_reset_retired(session->row);
  loom_serve_text_session_reset_history(session);
  service->pool.trim.pending = true;
  loom_serve_text_chat_completion_deinitialize(&session->completion);
}

bool loom_serve_text_cache_reclaim_pending(void* self) {
  const loom_serve_text_service_t* service = self;
  return service->pool.trim.pending ||
         loom_serve_text_model_is_reclaiming(service->model);
}

static bool loom_serve_text_cache_can_reclaim(
    const loom_serve_text_service_t* service) {
  return !service->stopping && !loom_serve_text_has_work(service) &&
         !service->control.consumer.self;
}

iree_status_t loom_serve_text_cache_forecast(
    void* self, const loom_runtime_residency_forecast_t* request,
    loom_runtime_residency_projection_t* out_projection) {
  loom_serve_text_service_t* service = self;
  *out_projection = (loom_runtime_residency_projection_t){0};
  if (!loom_serve_text_cache_can_reclaim(service)) {
    // No inspection of borrowed model state. Its entire pool charge remains
    // unclassified and therefore protected by the common forecast.
    return iree_ok_status();
  }
  loom_serve_text_prefix_cache_select_reclaimable(
      &service->prefixes, service->pending.prepared.prefix);
  loom_serve_text_session_cache_select_reclaimable(
      &service->cache, service->row_count, service->sessions,
      service->pending.prepared.session, service->pending.prepared.cached);
  const iree_status_t status =
      request ? request->query(request->self, out_projection)
              : loom_serve_text_retention_forecast(service->model, NULL, false,
                                                   out_projection);
  loom_serve_text_retention_clear(service->model);
  return status;
}

bool loom_serve_text_cache_reclaim_request(void* self) {
  loom_serve_text_service_t* service = self;
  if (!loom_serve_text_cache_can_reclaim(service)) {
    return false;
  }
  if (!loom_serve_text_prefix_cache_evict(&service->prefixes,
                                          service->pending.prepared.prefix) &&
      !loom_serve_text_session_cache_evict(
          &service->cache, service->row_count, service->sessions,
          service->pending.prepared.session, service->pending.prepared.cached,
          &service->telemetry)) {
    return false;
  }
  service->pool.trim.pending = true;
  loom_runtime_readiness_notify(&service->readiness);
  return true;
}

typedef enum loom_serve_text_admission_result_e {
  // Shared working-set pressure; preserve this model's admission turn.
  TEXT_ADMISSION_CAPACITY = 0,
  // Request-specific logical state cannot fit; another request may.
  TEXT_ADMISSION_STATE_CAPACITY,
  // Native retirement or an older admission owner can make progress.
  TEXT_ADMISSION_QUEUED,
  // Parameter activation and state reservation have both completed.
  TEXT_ADMISSION_READY,
} loom_serve_text_admission_result_t;

// Native ownership knows the source geometry and exact physical slab union;
// the service only decides which idle histories may yield. Selected history,
// named endpoints and active reservations remain protected on every denial.
static iree_status_t loom_serve_text_reclaim_idle(
    loom_serve_text_service_t* service, loom_serve_text_session_t* selected,
    const loom_serve_text_checkpoint_t* checkpoint, iree_host_size_t retained,
    iree_host_size_t reservation,
    loom_serve_text_admission_result_t* out_result) {
  *out_result = TEXT_ADMISSION_CAPACITY;
  const loom_serve_text_reserve_mode_t mode =
      checkpoint ? LOOM_SERVE_TEXT_RESERVE_CHECKPOINT
      : retained ? LOOM_SERVE_TEXT_RESERVE_CONTINUE
                 : LOOM_SERVE_TEXT_RESERVE_FRESH;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status)) {
    // Sparse backing is already valid for admission. Fitting requests retain
    // their completion credit while maintenance accumulates across the cohort.
    loom_serve_text_reserve_result_t admission;
    loom_runtime_execution_frontier_t frontier;
    loom_serve_text_pending_continuation_t* continuation =
        &service->pending.prepared.request->continuation;
    status = continuation->session
                 ? loom_serve_text_reservation_submit(
                       &continuation->reservation, &admission, &frontier)
                 : loom_serve_text_row_submit_reserve(selected->row, mode,
                                                      checkpoint, reservation,
                                                      &admission, &frontier);
    if (iree_status_is_ok(status) &&
        (admission == LOOM_SERVE_TEXT_RESERVE_CAPACITY ||
         admission == LOOM_SERVE_TEXT_RESERVE_DEFERRED)) {
      // Shared admission owns physical pressure and idle-cache reclamation.
      // No parameter activation or partial state reservation was submitted.
      *out_result = admission == LOOM_SERVE_TEXT_RESERVE_DEFERRED
                        ? TEXT_ADMISSION_QUEUED
                        : TEXT_ADMISSION_CAPACITY;
      status = loom_serve_text_submit_trim(service);
      break;
    }
    *out_result = TEXT_ADMISSION_STATE_CAPACITY;
    if (iree_status_is_ok(status) &&
        admission == LOOM_SERVE_TEXT_RESERVE_ACQUIRED) {
      // The previous frontier was consumed successfully before this call. An
      // unchanged pair needs no new wait.
      const loom_runtime_execution_frontier_t previous =
          service->completion.frontier;
      const bool complete = previous.semaphores[0] == frontier.semaphores[0] &&
                            previous.semaphores[1] == frontier.semaphores[1] &&
                            previous.values[0] == frontier.values[0] &&
                            previous.values[1] == frontier.values[1];
      service->completion.frontier = frontier;
      if (complete) {
        loom_serve_text_row_complete_reserve(selected->row);
        *out_result = TEXT_ADMISSION_READY;
      } else {
        status = loom_serve_text_await_work(service, TEXT_WORK_RESERVE);
        break;
      }
    }
    if (!iree_status_is_ok(status) || *out_result == TEXT_ADMISSION_READY) {
      break;
    }
    // Pending local maintenance contributes to shared reclamation readiness.
    // Submit it before parking, or this request could wait on its own trim.
    status = loom_serve_text_submit_trim(service);
    if (!iree_status_is_ok(status) ||
        service->completion.work != TEXT_WORK_NONE) {
      break;
    }
    if (loom_runtime_residency_cache_is_reclaiming(loom_runtime_residency_cache(
            loom_serve_text_model_residency(service->model)))) {
      *out_result = TEXT_ADMISSION_QUEUED;
      break;
    }
    if (!loom_serve_text_prefix_cache_evict(&service->prefixes,
                                            service->pending.prepared.prefix) &&
        !loom_serve_text_session_cache_evict(
            &service->cache, service->row_count, service->sessions, selected,
            service->pending.prepared.cached, &service->telemetry)) {
      break;
    }
    service->pool.trim.pending = true;
  }
  return status;
}

static iree_status_t loom_serve_text_prepare_admission(void* user_data) {
  loom_serve_text_service_t* service = user_data;
  return loom_serve_text_pending_queue_prepare(
      &service->pending, service->name, service->default_max_tokens,
      service->row_count, service->sessions, &service->pool.geometry);
}

// The owner lends idle rows and the selected request's host storage. A running
// epoch owns active rows and independent transfer buffers; its completion
// remains unconsumed until this job releases the shared model invocation.
static bool loom_serve_text_begin_preparation_at(
    loom_serve_text_service_t* service, iree_host_size_t index) {
  if (!service->pending.count || service->pending.prepared.session) {
    return false;
  }
  loom_serve_text_pending_request_t* pending = service->pending.values[index];
  if (loom_serve_text_media_projector_borrows(service->projector,
                                              pending->media)) {
    return false;
  }
  if (pending->continuation.session) {
    service->pending.prepared.request = pending;
    service->pending.prepared.index = index;
    service->pending.prepared.session = pending->continuation.session;
    service->pending.prepared.cached = pending->continuation.cached;
    service->pending.prepared.prefix = pending->continuation.prefix;
    service->pending.prepared.restored_bytes =
        pending->continuation.restored_bytes;
    return true;
  }
  loom_serve_text_session_t* session = loom_serve_text_session_select(
      service->row_count, service->sessions, pending->name,
      pending->chat.policy && !pending->checkpoint && !pending->context_create
          ? &pending->chat
          : NULL);
  if (!session) {
    return loom_serve_text_service_capacity_begin(service);
  }
  if (session->preparing) {
    return false;
  }
  service->pending.prepared.request = pending;
  service->pending.prepared.index = index;
  service->pending.prepared.session = session;
  service->pending.prepared.cached =
      loom_serve_text_session_cache_find(&service->cache, pending->name);
  const loom_serve_text_input_prefix_t prefix =
      loom_serve_text_pending_queue_prefix(&service->pending, session);
  const bool current =
      session->mode == LOOM_SERVE_TEXT_MODE_ENCODE
          ? pending->input.token_storage &&
                ((!pending->sequence.append && !pending->checkpoint) ||
                 (prefix.completion &&
                  prefix.position == pending->sequence.position))
          : loom_serve_text_input_is_current(&pending->input, &pending->chat,
                                             prefix);
  if (current) {
    return true;
  }
  if (service->completion.work == TEXT_WORK_NONE) {
    loom_serve_text_observe(service, "prepare");
  }
  loom_serve_text_schedule_cpu(service, TEXT_CPU_WORK_PREPARE,
                               loom_serve_text_prepare_admission);
  return true;
}

bool loom_serve_text_begin_preparation(loom_serve_text_service_t* service) {
  return loom_serve_text_begin_preparation_at(
      service, service->pending.admission.cursor);
}

static iree_status_t loom_serve_text_retain_selected(
    loom_serve_text_service_t* service, bool* out_ready) {
  *out_ready = true;
  if (service->pending.prepared.request->continuation.session) {
    return iree_ok_status();
  }
  loom_serve_text_session_t* session = service->pending.prepared.session;
  if (!service->cache.capacity || !session->lifetime.name[0] ||
      !loom_serve_text_session_has_history(session) ||
      iree_string_view_equal(service->pending.prepared.request->name,
                             iree_make_cstring_view(session->lifetime.name))) {
    return iree_ok_status();
  }
  *out_ready = false;
  if (service->cache.count > service->cache.capacity) {
    return iree_ok_status();
  }
  if (service->cache.count == service->cache.capacity &&
      !service->pending.prepared.cached) {
    loom_serve_text_session_cache_entry_t* oldest =
        loom_serve_text_session_cache_oldest(&service->cache, NULL);
    if (!oldest) {
      return iree_ok_status();
    }
    loom_serve_text_session_cache_release(&service->cache, oldest,
                                          &service->telemetry);
    service->pool.trim.pending = true;
  }
  loom_serve_text_observe(service, "retain");
  IREE_RETURN_IF_ERROR(loom_serve_text_session_cache_submit(
      &service->cache, session, &service->pending.prepared.detaching,
      &service->completion.frontier));
  return loom_serve_text_await_work(service, TEXT_WORK_RETAIN);
}

void loom_serve_text_complete_retention(loom_serve_text_service_t* service) {
  loom_serve_text_session_t* session = service->pending.prepared.session;
  loom_serve_text_session_cache_publish(service->pending.prepared.detaching,
                                        session);
  service->pending.prepared.detaching = NULL;
  loom_serve_text_row_reset_retired(session->row);
  loom_serve_text_session_reset_history(session);
  service->pool.trim.pending = true;
}

// Resolves prefix elision before starting the independent image component.
// Image preparation holds logical consumer capacity, not language parameters.
static iree_status_t loom_serve_text_prepare_media(
    loom_serve_text_service_t* service, bool* out_ready,
    bool* out_state_capacity) {
  *out_ready = true;
  *out_state_capacity = false;
  if (service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
    return iree_ok_status();
  }
  loom_serve_text_pending_request_t* pending =
      service->pending.prepared.request;
  if (!pending->continuation.session && !pending->replay_prefix &&
      !pending->input.retained_count && !pending->checkpoint) {
    service->pending.prepared.prefix =
        loom_serve_text_prefix_cache_find_for_input(
            &service->prefixes, &pending->chat, pending->input.count,
            pending->input.tokens, pending->input.media_spans,
            pending->input.media_span_count);
  }
  const bool disk_eligible =
      service->prefix_disk.store != NULL && !pending->continuation.session &&
      !pending->replay_prefix && !pending->input.retained_count &&
      !pending->checkpoint;
  if (!disk_eligible && pending->disk_restore) {
    loom_serve_text_prefix_disk_read_cancel_and_release(pending->disk_restore);
    pending->disk_restore = NULL;
    pending->disk_restore_done = true;
  }
  if (disk_eligible && !pending->disk_restore_done) {
    loom_serve_text_prefix_entry_t* ram_entry =
        service->pending.prepared.prefix;
    const iree_host_size_t ram_count = ram_entry ? ram_entry->count : 0;
    if (!pending->disk_restore) {
      const iree_host_size_t min_delta =
          loom_serve_text_prefix_disk_store_min_delta_tokens(
              service->prefix_disk.store);
      const iree_host_size_t needed_delta = min_delta ? min_delta : 1;
      // Short-circuit hot RAM hits when no strict disk prefix (< input.count)
      // could possibly exceed ram_count by at least min_delta: zero mutex lock
      // and zero disk index scan. Requests carrying explicit cache_control
      // breakpoints still short-circuit when ram_count already covers up to
      // input.count - 1, and otherwise check disk so pinned composable layers
      // below min_delta can be restored.
      const bool has_breakpoints = pending->input.breakpoint_count > 0 ||
                                   pending->context_create != NULL;
      const iree_host_size_t cover_delta = has_breakpoints ? 1 : needed_delta;
      const bool ram_covers =
          ram_count > 0 &&
          (pending->input.count <= ram_count ||
           pending->input.count - ram_count <= cover_delta);
      const bool can_import =
          !ram_covers && loom_serve_text_prefix_cache_can_import(
                             &service->prefixes, ram_entry);
      bool use_disk = false;
      loom_serve_text_prefix_disk_match_t match = {0};
      if (can_import) {
        loom_serve_text_prefix_disk_find_for_chat(
            service, &pending->chat, pending->input.count,
            pending->input.tokens, &match);
        use_disk = match.found && match.position > ram_count &&
                   match.position < pending->input.count &&
                   (ram_count == 0 || match.pinned ||
                    match.position - ram_count >= min_delta);
      }
      if (use_disk) {
        iree_status_t read_status =
            loom_serve_text_prefix_disk_store_enqueue_read(
                service->prefix_disk.store, match.entry_id,
                loom_serve_text_prefix_disk_wake, service,
                &pending->disk_restore);
        if (iree_status_is_ok(read_status)) {
          *out_ready = false;
          return iree_ok_status();
        }
        iree_status_ignore(read_status);
        pending->disk_restore_done = true;
        if (ram_count == 0) {
          loom_serve_text_prefix_disk_store_record_miss(
              service->prefix_disk.store);
        }
      } else {
        if (ram_count == 0) {
          loom_serve_text_prefix_disk_store_record_miss(
              service->prefix_disk.store);
        }
        pending->disk_restore_done = true;
      }
    } else {
      if (!loom_serve_text_prefix_disk_read_is_complete(
              pending->disk_restore)) {
        *out_ready = false;
        return iree_ok_status();
      }
      loom_runtime_snapshot_t* snapshot = NULL;
      uint32_t position = 0;
      uint32_t source_position = 0;
      bool tail = false;
      bool pinned = false;
      iree_status_t read_status =
          loom_serve_text_prefix_disk_read_take_snapshot_pinned(
              pending->disk_restore, &snapshot, &position, &source_position,
              &tail, &pinned);
      loom_serve_text_prefix_disk_read_cancel_and_release(
          pending->disk_restore);
      pending->disk_restore = NULL;
      pending->disk_restore_done = true;
      if (iree_status_is_ok(read_status) && snapshot && position > ram_count &&
          position < pending->input.count) {
        bool evicted = false;
        loom_serve_text_prefix_entry_t* imported = NULL;
        iree_status_t import_status = loom_serve_text_prefix_cache_import_cold(
            &service->prefixes, service->model, &pending->chat, position,
            source_position, tail, pinned, pending->input.tokens, snapshot,
            ram_entry, &evicted, &imported);
        loom_runtime_snapshot_release(snapshot);
        service->pool.trim.pending |= evicted;
        if (iree_status_is_ok(import_status) && imported) {
          service->pending.prepared.prefix = imported;
        } else {
          if (ram_entry && !ram_entry->state) {
            service->pending.prepared.prefix = NULL;
          }
          iree_status_ignore(import_status);
        }
      } else {
        loom_runtime_snapshot_release(snapshot);
        iree_status_ignore(read_status);
      }
    }
  }
  const iree_host_size_t consumed =
      service->pending.prepared.prefix ? service->pending.prepared.prefix->count
                                       : 0;
  if (!pending->media) {
    bool needed = false;
    for (iree_host_size_t i = 0; i < pending->input.media_span_count; ++i) {
      const loom_serve_text_media_span_t* span = &pending->input.media_spans[i];
      needed |=
          (iree_host_size_t)span->input_offset + span->input_count > consumed;
    }
    if (!needed) {
      return iree_ok_status();
    }
    if (!service->image) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "model does not accept image input");
    }
    IREE_RETURN_IF_ERROR(loom_serve_text_media_request_allocate(
        &pending->chat, service->host_allocator, &pending->media));
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_text_media_request_take_status(pending->media));
  *out_ready = loom_serve_text_media_request_bind(pending->media,
                                                  &pending->input, consumed);
  if (*out_ready) {
    return iree_ok_status();
  }
  if (!pending->continuation.session) {
    // Prepared media consumers form a leading contiguous cohort. Reserving
    // past an unprepared request could consume its completion capacity while
    // FIFO/overtake policy prevents the later consumer from releasing it.
    for (iree_host_size_t i = 0; i < service->pending.prepared.index; ++i) {
      if (!service->pending.values[i]->continuation.session) {
        return iree_ok_status();
      }
    }
    // Tokenization may finish alongside an epoch. Protect the native
    // continuation only after that epoch returns the shared model owner.
    if (service->completion.work != TEXT_WORK_NONE) {
      return iree_ok_status();
    }
    bool retained = false;
    IREE_RETURN_IF_ERROR(loom_serve_text_retain_selected(service, &retained));
    if (!retained) {
      *out_state_capacity = service->completion.work == TEXT_WORK_NONE;
      return iree_ok_status();
    }
    if (!pending->input.retained_count && !service->pending.prepared.cached &&
        loom_serve_text_row_position(service->pending.prepared.session->row)) {
      // Not continuing |session|'s resident history (any named session was
      // already retained above). Release its obsolete KV/recurrent state before
      // trimming and admitting image parameters.
      loom_serve_text_reset_session(service, service->pending.prepared.session);
    }
    IREE_RETURN_IF_ERROR(loom_serve_text_submit_trim(service));
    if (service->completion.work != TEXT_WORK_NONE) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_serve_text_pending_continuation_prepare(
        service->pending.prepared.session, service->pending.prepared.cached,
        service->pending.prepared.prefix,
        pending->checkpoint ? pending->checkpoint->state : NULL,
        pending->input.retained_count, pending->reservation,
        &pending->continuation));
    if (!pending->continuation.session) {
      *out_state_capacity = true;
      return iree_ok_status();
    }
    service->pending.prepared.restored_bytes =
        pending->continuation.restored_bytes;
  }
  if (!service->media_preparation_end &&
      loom_serve_text_media_projector_is_collecting(service->projector)) {
    service->media_preparation_end =
        service->pending.values[service->pending.count - 1]->receipt.serial;
  }
  if (!service->projector) {
    loom_service_finite_model_t* model = NULL;
    iree_status_t status =
        loom_service_finite_component_prepare(service->image, &model);
    if (!iree_status_is_ok(status)) {
      // Registration/source preparation is service availability, not a defect
      // in this HTTP payload. Preserve the component's original diagnostic.
      return iree_status_join(
          iree_make_status(IREE_STATUS_UNAVAILABLE,
                           "image component is unavailable"),
          status);
    }
    if (!model) {
      return iree_ok_status();
    }
    iree_host_size_t capacity = 0;
    if (!iree_host_size_checked_mul(service->pending.capacity,
                                    pending->chat.policy->images.maximum_count,
                                    &capacity)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "image queue extent overflow");
    }
    IREE_RETURN_IF_ERROR(loom_serve_text_media_projector_allocate(
        model, capacity, service->readiness.executor,
        service->readiness.proactor, service->readiness.observer,
        service->host_allocator, &service->projector));
  }
  if (service->completion.work == TEXT_WORK_NONE) {
    IREE_RETURN_IF_ERROR(loom_serve_text_submit_trim(service));
    if (service->completion.work != TEXT_WORK_NONE) {
      return iree_ok_status();
    }
  }
  uint64_t consumer_bytes = 0;
  IREE_RETURN_IF_ERROR(loom_serve_text_reservation_memory_footprint(
      &pending->continuation.reservation, &consumer_bytes));
  loom_serve_text_media_projector_offer(service->projector, pending->media,
                                        consumer_bytes);
  return loom_serve_text_media_request_take_status(pending->media);
}

static iree_status_t loom_serve_text_reject_prepared(
    loom_serve_text_service_t* service, iree_status_t status) {
  loom_serve_text_pending_request_t* pending =
      service->pending.prepared.request;
  const iree_host_size_t index = service->pending.prepared.index;
  loom_runtime_residency_cancel_admission(
      loom_serve_text_model_residency(service->model));
  loom_serve_text_media_projector_cancel(service->projector, pending->media);
  status = loom_serve_text_pending_request_reject(
      pending, &service->telemetry, status, service->host_allocator);
  loom_serve_text_pending_remove(service, index);
  return status;
}

iree_status_t loom_serve_text_complete_preparation(
    loom_serve_text_service_t* service, loom_runtime_service_flags_t flags,
    iree_status_t status) {
  loom_serve_text_pending_request_t* pending =
      service->pending.prepared.request;
  const iree_host_size_t index = service->pending.prepared.index;
  const bool cancelled =
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING) ||
      !pending->consumer.vtable->is_open(pending->consumer.self);
  if (!iree_status_is_ok(status)) {
    switch (iree_status_code(status)) {
      case IREE_STATUS_INVALID_ARGUMENT:
      case IREE_STATUS_OUT_OF_RANGE:
      case IREE_STATUS_UNIMPLEMENTED:
      case IREE_STATUS_RESOURCE_EXHAUSTED:
      case IREE_STATUS_NOT_FOUND:
      case IREE_STATUS_FAILED_PRECONDITION:
        break;
      default:
        return status;
    }
    if (cancelled) {
      loom_serve_text_telemetry_diagnose(&service->telemetry,
                                         pending->receipt.serial, status);
      loom_serve_text_pending_cancel(service, index);
      return iree_ok_status();
    }
    return loom_serve_text_reject_prepared(service, status);
  }
  if (cancelled) {
    loom_serve_text_pending_cancel(service, index);
  } else {
    service->pending.prepared.session =
        service->pending.prepared.resolved_session;
    const loom_service_text_admission_record_t value = {
        .row =
            loom_serve_text_row_index(service->pending.prepared.session->row),
        .retained_tokens = pending->input.retained_count,
        .appended_tokens = pending->input.count,
        .reservation_tokens = pending->reservation,
        .max_tokens = pending->chat.max_tokens,
        .prepare_ns = pending->prepare_duration};
    loom_service_text_record(service->telemetry.stream,
                             &LOOM_SERVICE_TEXT_PREPARED,
                             pending->receipt.serial, &value, sizeof(value));
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_admit_request(
    loom_serve_text_service_t* service, loom_runtime_service_flags_t flags) {
  loom_serve_text_pending_request_t* pending =
      service->pending.prepared.request;
  if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING) ||
      !pending->consumer.vtable->is_open(pending->consumer.self)) {
    loom_serve_text_reset_session(service, service->pending.prepared.session);
    loom_serve_text_pending_cancel(service, service->pending.prepared.index);
    return iree_ok_status();
  }
  // Detach obsolete media and disk-restore loans before moving request
  // ownership to the row.
  loom_serve_text_media_projector_cancel(service->projector, pending->media);
  loom_serve_text_prefix_disk_read_cancel_and_release(pending->disk_restore);
  pending->disk_restore = NULL;
  loom_serve_text_prefix_entry_t* hit = service->pending.prepared.prefix;
  bool promoted_pinned = false;
  if (hit) {
    if (!hit->pinned) {
      for (iree_host_size_t i = 0; i < pending->input.breakpoint_count; ++i) {
        if (pending->input.breakpoints[i] == hit->count) {
          hit->pinned = true;
          hit->tail = false;
          promoted_pinned = true;
          break;
        }
      }
    }
    loom_serve_text_prefix_cache_touch(&service->prefixes, hit);
  }
  const bool has_grammar = pending->grammar_state != NULL;
  iree_status_t status = loom_serve_text_pending_queue_admit(
      &service->pending, &service->cache, service->name);
  if (iree_status_is_ok(status) && (has_grammar || promoted_pinned)) {
    iree_slim_mutex_lock(&service->heartbeat.mutex);
    if (has_grammar) {
      ++service->agentic.grammar_requests;
    }
    if (promoted_pinned) {
      ++service->agentic.cache_breakpoints;
    }
    iree_slim_mutex_unlock(&service->heartbeat.mutex);
  }
  loom_serve_text_pending_observe(service);
  if (iree_status_is_ok(status) && promoted_pinned &&
      service->prefix_disk.store &&
      service->completion.work == TEXT_WORK_NONE) {
    bool started_disk_capture = false;
    status = loom_serve_text_start_prefix_disk_capture(
        service, hit, &started_disk_capture, NULL);
  }
  return status;
}

iree_status_t loom_serve_text_complete_reservation(
    loom_serve_text_service_t* service, loom_runtime_service_flags_t flags) {
  loom_serve_text_row_complete_reserve(service->pending.prepared.session->row);
  return loom_serve_text_admit_request(service, flags);
}

iree_status_t loom_serve_text_admit_pending(loom_serve_text_service_t* service,
                                            loom_runtime_service_flags_t flags,
                                            bool allow_preparation) {
  // Cancellation can leave a completed full-cache exchange without its
  // incoming admission. Settle that excess here, never in terminal teardown's
  // host-only pending removal while device ownership may remain unresolved.
  if (!service->pending.prepared.session &&
      service->cache.count > service->cache.capacity) {
    // A media continuation can own the incoming endpoint between selected
    // attempts. Its eventual admission consumes that entry and settles the
    // exchange without evicting the outgoing history.
    bool incoming = false;
    for (iree_host_size_t i = 0; i < service->pending.count; ++i) {
      incoming |= service->pending.values[i]->continuation.cached != NULL;
    }
    loom_serve_text_session_cache_entry_t* oldest =
        incoming ? NULL
                 : loom_serve_text_session_cache_oldest(&service->cache, NULL);
    if (oldest) {
      loom_serve_text_session_cache_release(&service->cache, oldest,
                                            &service->telemetry);
      service->pool.trim.pending = true;
    }
  }
  iree_status_t status = iree_ok_status();
  while (service->pending.count && iree_status_is_ok(status)) {
    if (!service->pending.prepared.session) {
      if (allow_preparation) {
        loom_serve_text_begin_preparation(service);
      }
      if (!service->pending.prepared.session ||
          loom_serve_text_has_work(service)) {
        break;
      }
    }
    loom_serve_text_pending_request_t* pending =
        service->pending.prepared.request;
    loom_serve_text_session_t* session = service->pending.prepared.session;
    if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING) ||
        !pending->consumer.vtable->is_open(pending->consumer.self)) {
      loom_runtime_residency_cancel_admission(
          loom_serve_text_model_residency(service->model));
      loom_serve_text_pending_cancel(service, service->pending.prepared.index);
      continue;
    }
    const iree_host_size_t retained_count = pending->input.retained_count;
    const iree_host_size_t reservation = pending->reservation;
    bool media_ready = true;
    bool state_capacity = false;
    status =
        loom_serve_text_prepare_media(service, &media_ready, &state_capacity);
    if (!iree_status_is_ok(status)) {
      if (iree_status_code(status) == IREE_STATUS_RESOURCE_EXHAUSTED &&
          pending->media) {
        bool reclaimed =
            loom_serve_text_prefix_cache_evict(
                &service->prefixes, service->pending.prepared.prefix) ||
            loom_serve_text_session_cache_evict(
                &service->cache, service->row_count, service->sessions, session,
                service->pending.prepared.cached, &service->telemetry);
        if (reclaimed) {
          // Deinitialize the tentative continuation before trimming so
          // prepared_reservations clears and compaction/unmapping can actually
          // release the evicted cache slabs while keeping prepared.prefix.
          loom_serve_text_pending_continuation_deinitialize(
              &pending->continuation);
        } else if (service->pending.prepared.prefix) {
          loom_serve_text_pending_continuation_deinitialize(
              &pending->continuation);
          if (!service->pending.prepared.prefix->pending) {
            loom_serve_text_prefix_cache_release(
                &service->prefixes, service->pending.prepared.prefix);
          }
          service->pending.prepared.prefix = NULL;
          pending->replay_prefix = true;
          reclaimed = true;
        }
        if (reclaimed) {
          iree_status_ignore(status);
          status = iree_ok_status();
          loom_serve_text_media_projector_cancel(service->projector,
                                                 pending->media);
          loom_serve_text_media_request_free(pending->media);
          pending->media = NULL;
          service->pool.trim.pending = true;
          continue;
        }
      }
      status = loom_serve_text_reject_prepared(service, status);
      continue;
    }
    if (service->completion.work != TEXT_WORK_NONE) {
      break;
    }
    if (service->pending.prepared.index != service->pending.admission.cursor) {
      // Lookahead may reserve a future consumer and gather its images, but it
      // cannot admit text work or spend admission-policy overtaking credit.
      if (state_capacity && service->projector) {
        service->media_preparation_end = 0;
        loom_serve_text_media_projector_start(service->projector);
      }
      memset(&service->pending.prepared, 0, sizeof(service->pending.prepared));
      continue;
    }
    if (!media_ready && !state_capacity) {
      memset(&service->pending.prepared, 0, sizeof(service->pending.prepared));
      if (loom_serve_text_admission_blocked(&service->pending.admission,
                                            service->pending.count)) {
        continue;
      }
      break;
    }
    bool retained = false;
    if (!state_capacity) {
      status = loom_serve_text_retain_selected(service, &retained);
      state_capacity = !retained;
    }
    if (!iree_status_is_ok(status) ||
        service->completion.work != TEXT_WORK_NONE) {
      break;
    }
    const loom_serve_text_checkpoint_t* checkpoint =
        pending->checkpoint ? pending->checkpoint->state : NULL;
    if (!checkpoint && retained_count && service->pending.prepared.cached) {
      checkpoint = service->pending.prepared.cached->endpoint.state;
    }
    if (!checkpoint && !retained_count) {
      if (service->pending.prepared.prefix) {
        checkpoint = service->pending.prepared.prefix->state;
      }
    }
    if (!pending->continuation.session) {
      service->pending.prepared.restored_bytes =
          checkpoint ? loom_serve_text_checkpoint_suspended_bytes(checkpoint)
                     : 0;
    }
    loom_serve_text_admission_result_t admission =
        TEXT_ADMISSION_STATE_CAPACITY;
    if (!state_capacity) {
      status =
          loom_serve_text_reclaim_idle(service, session, checkpoint,
                                       retained_count, reservation, &admission);
    }
    if (!iree_status_is_ok(status) ||
        service->completion.work != TEXT_WORK_NONE) {
      break;
    }
    if (admission == TEXT_ADMISSION_QUEUED) {
      bool active =
          loom_serve_text_media_projector_is_pending(service->projector) ||
          loom_runtime_residency_has_active_work(
              loom_serve_text_model_residency(service->model));
      for (iree_host_size_t i = 0; i < service->row_count; ++i) {
        active |= service->sessions[i]->request.consumer.self != NULL;
      }
      if (!active && pending->media) {
        // All runtime work is idle; the only retained residency output_bytes
        // belong to queued media continuations blocked behind this head-of-queue
        // request. First release any stale pre-media continuation so admission
        // can replan cleanly while keeping the prefix; only if replanning still
        // fails, drop opportunistic prefix sharing or reject with
        // RESOURCE_EXHAUSTED instead of self-deadlocking forever.
        if (service->pending.prepared.prefix) {
          if (pending->continuation.session) {
            loom_serve_text_pending_continuation_deinitialize(
                &pending->continuation);
            service->pool.trim.pending = true;
            status = loom_serve_text_submit_trim(service);
            if (!iree_status_is_ok(status) ||
                service->completion.work != TEXT_WORK_NONE) {
              break;
            }
            continue;
          }
          if (loom_serve_text_prefix_cache_evict(
                  &service->prefixes, service->pending.prepared.prefix) ||
              loom_serve_text_session_cache_evict(
                  &service->cache, service->row_count, service->sessions,
                  session, service->pending.prepared.cached,
                  &service->telemetry)) {
            service->pool.trim.pending = true;
            status = loom_serve_text_submit_trim(service);
            if (!iree_status_is_ok(status) ||
                service->completion.work != TEXT_WORK_NONE) {
              break;
            }
            continue;
          }
          if (!service->pending.prepared.prefix->pending) {
            loom_serve_text_prefix_cache_release(
                &service->prefixes, service->pending.prepared.prefix);
          }
          service->pending.prepared.prefix = NULL;
          pending->replay_prefix = true;
          service->pool.trim.pending = true;
          continue;
        }
        status = loom_serve_text_reject_prepared(
            service,
            iree_make_status(
                IREE_STATUS_RESOURCE_EXHAUSTED,
                "retained state leaves insufficient completion capacity; "
                "release a checkpoint, lower max_tokens, or use elastic backing "
                "with a larger memory budget"));
        continue;
      }
      break;
    }
    if (admission == TEXT_ADMISSION_CAPACITY ||
        admission == TEXT_ADMISSION_STATE_CAPACITY) {
      if (service->pending.prepared.prefix) {
        if (pending->continuation.session) {
          // Retry with a replannable reservation before discarding a valid
          // prefix hit.
          loom_serve_text_pending_continuation_deinitialize(
              &pending->continuation);
          service->pool.trim.pending = true;
          status = loom_serve_text_submit_trim(service);
          if (!iree_status_is_ok(status) ||
              service->completion.work != TEXT_WORK_NONE) {
            break;
          }
          continue;
        }
        // Evict other prefix/session caches and trim their backing slabs before
        // discarding this request's own matched prefix hit.
        if (loom_serve_text_prefix_cache_evict(
                &service->prefixes, service->pending.prepared.prefix) ||
            loom_serve_text_session_cache_evict(
                &service->cache, service->row_count, service->sessions, session,
                service->pending.prepared.cached, &service->telemetry)) {
          service->pool.trim.pending = true;
          status = loom_serve_text_submit_trim(service);
          if (!iree_status_is_ok(status) ||
              service->completion.work != TEXT_WORK_NONE) {
            break;
          }
          continue;
        }
        // Opportunistic sharing must not make an otherwise fitting request
        // impossible. The original full replay tokens remain unchanged.
        if (!service->pending.prepared.prefix->pending) {
          loom_serve_text_prefix_cache_release(
              &service->prefixes, service->pending.prepared.prefix);
        }
        service->pending.prepared.prefix = NULL;
        pending->replay_prefix = true;
        service->pool.trim.pending = true;
        continue;
      }
      if (state_capacity &&
          (loom_serve_text_prefix_cache_evict(&service->prefixes, NULL) ||
           loom_serve_text_session_cache_evict(
               &service->cache, service->row_count, service->sessions, session,
               service->pending.prepared.cached, &service->telemetry))) {
        service->pool.trim.pending = true;
        continue;
      }
      if (state_capacity && service->projector) {
        service->media_preparation_end = 0;
        loom_serve_text_media_projector_start(service->projector);
      }
      bool active =
          loom_serve_text_media_projector_is_pending(service->projector);
      for (iree_host_size_t i = 0; i < service->pending.count; ++i) {
        active |= service->pending.values[i] != pending &&
                  service->pending.values[i]->continuation.session != NULL;
      }
      for (iree_host_size_t i = 0; i < service->row_count; ++i) {
        active |= service->sessions[i]->request.consumer.self != NULL;
      }
      if (active) {
        if (admission == TEXT_ADMISSION_CAPACITY) {
          break;
        }
        const iree_host_size_t previous = service->pending.admission.cursor;
        const bool probe = loom_serve_text_admission_blocked(
            &service->pending.admission, service->pending.count);
        if (previous != service->pending.admission.cursor) {
          loom_runtime_residency_cancel_admission(
              loom_serve_text_model_residency(service->model));
          memset(&service->pending.prepared, 0,
                 sizeof(service->pending.prepared));
        }
        if (probe) {
          continue;
        }
        break;
      }
      status = loom_serve_text_reject_prepared(
          service,
          iree_make_status(
              IREE_STATUS_RESOURCE_EXHAUSTED,
              "retained state leaves insufficient completion capacity; "
              "release a checkpoint, lower max_tokens, or use elastic backing "
              "with a larger memory budget"));
      continue;
    }
    status = loom_serve_text_admit_request(service, flags);
    if (loom_serve_text_has_work(service)) {
      break;
    }
  }
  return status;
}

void loom_serve_text_pending_push(
    loom_serve_text_service_t* service, loom_serve_text_consumer_t consumer,
    iree_string_view_t body, iree_string_view_t name,
    loom_serve_text_checkpoint_entry_t* checkpoint,
    const loom_serve_text_sequence_t* sequence, char* owned_body,
    loom_serve_text_context_create_t* context_create,
    loom_serve_text_receipt_t receipt) {
  loom_serve_text_pending_queue_push(&service->pending, consumer, body, name,
                                     checkpoint, sequence, owned_body,
                                     context_create, receipt);
  loom_serve_text_pending_observe(service);
}

// Lookahead prepares only the already-observed queue window. It never changes
// the admission cursor or spends/replenishes overtaking credit.
iree_status_t loom_serve_text_media_lookahead(
    loom_serve_text_service_t* service, bool* out_progress) {
  if (!service->media_preparation_end || service->pending.prepared.session ||
      service->cpu_work != TEXT_CPU_WORK_NONE ||
      (service->completion.work != TEXT_WORK_NONE &&
       service->completion.work != TEXT_WORK_EPOCH &&
       service->completion.work != TEXT_WORK_EPOCH_ALLOCATIONS)) {
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  bool preparing = false;
  for (iree_host_size_t i = 0;
       i < service->pending.count && iree_status_is_ok(status); ++i) {
    const loom_serve_text_pending_request_t* request =
        service->pending.values[i];
    if (request->receipt.serial > service->media_preparation_end) {
      break;
    }
    if (request->continuation.session) {
      if (service->projector) {
        uint64_t consumer_bytes = 0;
        status = loom_serve_text_reservation_memory_footprint(
            &request->continuation.reservation, &consumer_bytes);
        if (iree_status_is_ok(status)) {
          loom_serve_text_media_projector_offer(service->projector,
                                                request->media, consumer_bytes);
        }
      }
      continue;
    }
    preparing =
        (!request->input.token_storage || request->media ||
         (request->disk_restore && loom_serve_text_prefix_disk_read_is_complete(
                                       request->disk_restore))) &&
        loom_serve_text_begin_preparation_at(service, i);
    *out_progress |= preparing;
    // An earlier text-only, unavailable-row, or capacity-blocked request is
    // a cohort boundary, not a gap for later consumers to reserve across.
    break;
  }
  if (iree_status_is_ok(status) && !preparing && service->projector) {
    service->media_preparation_end = 0;
    *out_progress |= loom_serve_text_media_projector_start(service->projector);
  }
  return status;
}
