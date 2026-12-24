// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/service.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/internal/arena.h"
#include "iree/base/threading/mutex.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/host/clock.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/host/readiness.h"
#include "loom/runtime/storage/snapshot.h"
#include "loom/runtime/telemetry/sample.h"
#include "loom/runtime/wake.h"
#include "loom/serve/media/digest.h"
#include "loom/serve/media/image_codec.h"
#include "loom/serve/service/endpoint.h"
#include "loom/serve/service/text/admission.h"
#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/checkpoint_http.h"
#include "loom/serve/service/text/checkpoint_registry.h"
#include "loom/serve/service/text/checkpoint_request.h"
#include "loom/serve/service/text/consumer.h"
#include "loom/serve/service/text/context_http.h"
#include "loom/serve/service/text/context_registry.h"
#include "loom/serve/service/text/epoch.h"
#include "loom/serve/service/text/grammar.h"
#include "loom/serve/service/text/heartbeat.h"
#include "loom/serve/service/text/http.h"
#include "loom/serve/service/text/input.h"
#include "loom/serve/service/text/input_count.h"
#include "loom/serve/service/text/media_projector.h"
#include "loom/serve/service/text/packing.h"
#include "loom/serve/service/text/pending_continuation.h"
#include "loom/serve/service/text/pending_queue.h"
#include "loom/serve/service/text/pending_request.h"
#include "loom/serve/service/text/prefix_cache.h"
#include "loom/serve/service/text/prefix_disk_store.h"
#include "loom/serve/service/text/reconfiguration.h"
#include "loom/serve/service/text/request_admission.h"
#include "loom/serve/service/text/reservation.h"
#include "loom/serve/service/text/service_owner.h"
#include "loom/serve/service/text/session.h"
#include "loom/serve/service/text/session_cache.h"
#include "loom/serve/service/text/telemetry.h"
#include "loom/serve/service/text/vocab_mask.h"
#include "loom/service/execution_reconfiguration.h"
#include "loom/service/kind.h"
#include "loom/service/telemetry/record.h"
#include "loom/service/telemetry/tracing.h"

_Static_assert(sizeof(loom_serve_media_digest_t) ==
                   LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES,
               "media digest width must match prefix disk digest width");

static iree_host_size_t loom_serve_text_prefix_disk_expected_bytes(
    void* user_data, uint32_t position) {
  return loom_serve_text_model_snapshot_bytes(
      (const loom_serve_text_model_t*)user_data, position);
}

static bool loom_serve_text_has_disk_restore(
    const loom_serve_text_service_t* service) {
  if (!service->prefix_disk.store) {
    return false;
  }
  for (iree_host_size_t i = 0; i < service->pending.count; ++i) {
    if (service->pending.values[i]->disk_restore) {
      return true;
    }
  }
  return false;
}

static iree_status_t loom_serve_text_count_input(void* user_data) {
  loom_serve_text_service_t* service = user_data;
  return loom_serve_text_input_count_run(
      &service->input_counts, loom_serve_text_model_chat_policy(service->model),
      service->name, service->default_max_tokens,
      service->scheduling.context_capacity);
}

// Ready inference has first use of the owner turn; a query can borrow the
// source VM after submission or when no generation can currently progress.
static bool loom_serve_text_begin_input_count(
    loom_serve_text_service_t* service) {
  if (!service->input_counts.count || service->cpu_work != TEXT_CPU_WORK_NONE ||
      (service->completion.work != TEXT_WORK_NONE &&
       service->completion.work != TEXT_WORK_EPOCH &&
       service->completion.work != TEXT_WORK_EPOCH_ALLOCATIONS)) {
    return false;
  }
  loom_serve_text_schedule_cpu(service, TEXT_CPU_WORK_INPUT_COUNT,
                               loom_serve_text_count_input);
  return true;
}

static void loom_serve_text_request_release(
    loom_serve_text_service_t* service, loom_serve_text_session_t* session) {
  service->pool.trim.pending = true;
  loom_serve_text_session_release_request(session);
}

static void loom_serve_text_request_cancel(loom_serve_text_service_t* service,
                                           loom_serve_text_session_t* session) {
  const iree_status_code_t failure_code =
      iree_status_code(service->telemetry.failure);
  loom_serve_text_telemetry_request_end(
      &service->telemetry, session,
      failure_code || session->request.diagnostic.code
          ? LOOM_SERVICE_TELEMETRY_FAILED
          : LOOM_SERVICE_TELEMETRY_CANCELLED);
  const loom_serve_text_consumer_t consumer = session->request.consumer;
  const iree_status_code_t code =
      failure_code ? failure_code : session->request.diagnostic.code;
  loom_serve_text_chat_completion_deinitialize(&session->completion);
  if (session->mode == LOOM_SERVE_TEXT_MODE_ENCODE ||
      session->request.context_create) {
    // A partially committed append or prefill-only context cannot be retried
    // under its old identity.
    loom_serve_text_telemetry_session_end(&service->telemetry,
                                          &session->lifetime);
  }
  loom_serve_text_request_release(service, session);
  consumer.vtable->end(consumer.self, false,
                       code ? code : IREE_STATUS_CANCELLED);
}

static void loom_serve_text_request_finish(loom_serve_text_service_t* service,
                                           loom_serve_text_session_t* session) {
  loom_serve_text_telemetry_request_end(&service->telemetry, session,
                                        session->request.diagnostic.code
                                            ? LOOM_SERVICE_TELEMETRY_FAILED
                                            : LOOM_SERVICE_TELEMETRY_COMPLETED);
  const loom_serve_text_consumer_t consumer = session->request.consumer;
  const iree_status_code_t code = session->request.diagnostic.code;
  if (session->request.context_create) {
    loom_serve_text_telemetry_session_end(&service->telemetry,
                                          &session->lifetime);
    loom_serve_text_row_reset_retired(session->row);
    loom_serve_text_session_reset_history(session);
  }
  loom_serve_text_request_release(service, session);
  consumer.vtable->end(consumer.self, true, code);
}

// The admission owner resolves information the checkpoint handler cannot know:
// live rows, detached history and generation requests borrowing the same name.
static iree_status_t loom_serve_text_submit_checkpoint(
    loom_serve_text_service_t* service) {
  const iree_string_view_t session_name = service->control.request.session;
  loom_serve_text_checkpoint_source_t source = {0};
  if (service->control.request.action ==
      LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN) {
    source.session = loom_serve_text_session_select(
        service->row_count, service->sessions, session_name, NULL);
    if (source.session &&
        !iree_string_view_equal(
            session_name,
            iree_make_cstring_view(source.session->lifetime.name))) {
      source.session = NULL;
    }
    const loom_serve_text_session_cache_entry_t* cached =
        loom_serve_text_session_cache_find(&service->cache, session_name);
    source.cached = cached ? &cached->endpoint : NULL;
    source.busy = source.session && (source.session->request.consumer.self ||
                                     source.session->preparing);
    for (iree_host_size_t i = 0; i < service->pending.count; ++i) {
      source.busy |= iree_string_view_equal(session_name,
                                            service->pending.values[i]->name);
    }
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_request_submit(
      &service->control, &service->checkpoints, source,
      service->control.request.action ==
              LOOM_SERVE_TEXT_CHECKPOINT_ACTION_SUSPEND &&
          loom_serve_text_model_memory_statistics(service->model)
                  .reserved_bytes != 0,
      &service->telemetry, &service->scratch, &service->pool.trim.pending,
      &service->completion.frontier));
  if (!service->control.checkpoint) {
    return iree_ok_status();
  }
  if (service->control.request.action ==
      LOOM_SERVE_TEXT_CHECKPOINT_ACTION_SUSPEND) {
    loom_serve_text_observe(service, "checkpoint_suspend");
  }
  return loom_serve_text_await_work(service, TEXT_WORK_CHECKPOINT);
}

// Queue ownership changes independently of model phases and CPU/device loans.

iree_status_t loom_serve_text_service_try_open(
    loom_serve_text_service_t* service, loom_serve_text_request_t* request,
    loom_serve_text_stream_t** out_stream) {
  *out_stream = NULL;
  if (service->stopping) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "text service is stopping");
  }
  if (service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "known-input sequences do not accept chat requests");
  }
  loom_serve_text_checkpoint_entry_t* checkpoint = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_text_pending_queue_select_request(
      &service->pending, request->session, request->checkpoint,
      service->row_count, service->sessions, &service->checkpoints,
      &checkpoint));
  if (service->pending.count == service->pending.capacity) {
    return iree_ok_status();
  }
  loom_serve_text_consumer_t consumer;
  IREE_RETURN_IF_ERROR(loom_serve_text_stream_allocate(
      service->name, request, service->host_allocator, out_stream, &consumer));
  const loom_serve_text_request_t* input =
      loom_serve_text_stream_request(*out_stream);
  const loom_serve_text_receipt_t receipt =
      loom_serve_text_telemetry_begin(&service->telemetry);
  loom_serve_text_pending_push(service, consumer,
                               iree_string_builder_view(&input->body),
                               input->session, checkpoint, NULL, NULL, NULL,
                               receipt);
  return iree_ok_status();
}

iree_status_t loom_serve_text_service_try_open_checkpoint(
    loom_serve_text_service_t* service,
    const loom_serve_text_checkpoint_request_t* request,
    loom_serve_text_checkpoint_control_t** out_control) {
  *out_control = NULL;
  if (service->stopping) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "text service is stopping");
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_request_validate(request));
  if (service->control.consumer.self) {
    return iree_ok_status();
  }
  loom_serve_text_checkpoint_consumer_t consumer;
  IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_control_allocate(
      request, service->host_allocator, out_control, &consumer));
  service->control = (loom_serve_text_checkpoint_operation_t){
      .consumer = consumer,
      .request = *loom_serve_text_checkpoint_control_request(*out_control),
      .receipt = loom_serve_text_telemetry_begin(&service->telemetry)};
  return iree_ok_status();
}

static bool loom_serve_text_context_id_in_use(
    const loom_serve_text_service_t* service, iree_string_view_t id) {
  if (loom_serve_text_context_registry_find(&service->contexts, id) != NULL) {
    return true;
  }
  for (iree_host_size_t i = 0; i < service->pending.count; ++i) {
    const loom_serve_text_context_create_t* pending_create =
        service->pending.values[i]->context_create;
    if (pending_create &&
        iree_string_view_equal(id, iree_make_cstring_view(pending_create->id))) {
      return true;
    }
  }
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    const loom_serve_text_session_t* active = service->sessions[i];
    if (active->request.consumer.self && active->request.context_create &&
        iree_string_view_equal(
            id, iree_make_cstring_view(active->request.context_create->id))) {
      return true;
    }
  }
  return false;
}

static iree_status_t loom_serve_text_enqueue(
    loom_serve_text_service_t* service,
    loom_serve_http_connection_t* connection,
    const loom_serve_http_request_t* request,
    loom_serve_text_receipt_t receipt) {
  if (iree_string_view_starts_with(request->path,
                                   IREE_SV("/v1/checkpoints/"))) {
    if (service->control.consumer.self) {
      return loom_serve_text_http_reject(
          &service->telemetry, connection, receipt, 503, "Service Unavailable",
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "model control queue is full"),
          service->host_allocator);
    }
    loom_serve_text_checkpoint_request_t input;
    iree_status_t status =
        loom_serve_text_checkpoint_http_parse(request, &input);
    if (!iree_status_is_ok(status)) {
      return loom_serve_text_http_reject(&service->telemetry, connection,
                                         receipt, 400, "Bad Request", status,
                                         service->host_allocator);
    }
    service->control = (loom_serve_text_checkpoint_operation_t){
        .consumer = loom_serve_text_checkpoint_http_consumer(connection),
        .request = input,
        .receipt = receipt};
    return iree_ok_status();
  }
  const bool encodes =
      service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE;
  const bool contexts_endpoint =
      iree_string_view_equal(request->path, IREE_SV("/v1/contexts")) ||
      iree_string_view_starts_with(request->path, IREE_SV("/v1/contexts/"));
  if (contexts_endpoint) {
    if (encodes) {
      return loom_serve_text_http_reject(
          &service->telemetry, connection, receipt, 409, "Conflict",
          iree_make_status(
              IREE_STATUS_FAILED_PRECONDITION,
              "composable contexts are not supported on known-input sequence "
              "models"),
          service->host_allocator);
    }
    loom_serve_text_context_route_t route;
    iree_status_t route_status =
        loom_serve_text_context_http_parse_route(request, &route);
    if (!iree_status_is_ok(route_status)) {
      return loom_serve_text_http_reject(&service->telemetry, connection,
                                         receipt, 400, "Bad Request",
                                         route_status, service->host_allocator);
    }
    if (route.action != LOOM_SERVE_TEXT_CONTEXT_ACTION_CREATE) {
      iree_status_t sync_status = loom_serve_text_context_http_handle_sync(
          &service->contexts, service->name, &route, connection,
          &service->telemetry, receipt, service->host_allocator);
      iree_slim_mutex_lock(&service->heartbeat.mutex);
      service->agentic.contexts_active = service->contexts.count;
      iree_slim_mutex_unlock(&service->heartbeat.mutex);
      return sync_status;
    }
    iree_string_view_t content_type;
    if (!loom_serve_http_request_lookup_header(request, IREE_SV("Content-Type"),
                                               &content_type) ||
        !(iree_string_view_equal_case(content_type,
                                      IREE_SV("application/json")) ||
          iree_string_view_equal_case(
              content_type, IREE_SV("application/json; charset=utf-8")))) {
      return loom_serve_text_http_reject(
          &service->telemetry, connection, receipt, 415,
          "Unsupported Media Type",
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "Content-Type must be application/json"),
          service->host_allocator);
    }
    if (!service->prefixes.capacity) {
      return loom_serve_text_http_reject(
          &service->telemetry, connection, receipt, 409, "Conflict",
          iree_make_status(
              IREE_STATUS_FAILED_PRECONDITION,
              "composable contexts require prefix_cache_capacity > 0"),
          service->host_allocator);
    }
    loom_serve_text_context_create_request_t create_req;
    iree_status_t parse_status = loom_serve_text_context_http_parse_create(
        request->body, service->name, receipt.serial, service->host_allocator,
        &create_req);
    if (!iree_status_is_ok(parse_status)) {
      return loom_serve_text_http_reject(&service->telemetry, connection,
                                         receipt, 400, "Bad Request",
                                         parse_status, service->host_allocator);
    }
    iree_host_size_t inflight_creates = 0;
    for (iree_host_size_t i = 0; i < service->pending.count; ++i) {
      if (service->pending.values[i]->context_create) {
        ++inflight_creates;
      }
    }
    for (iree_host_size_t i = 0; i < service->row_count; ++i) {
      const loom_serve_text_session_t* active = service->sessions[i];
      if (active->request.consumer.self && active->request.context_create) {
        ++inflight_creates;
      }
    }
    const iree_string_view_t initial_id = iree_make_cstring_view(create_req.id);
    if (!create_req.id_generated &&
        loom_serve_text_context_id_in_use(service, initial_id)) {
      return loom_serve_text_http_reject(
          &service->telemetry, connection, receipt, 409, "Conflict",
          iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                           "context '%.*s' already exists",
                           (int)initial_id.size, initial_id.data),
          service->host_allocator);
    }
    if (service->contexts.count + inflight_creates >=
        service->contexts.capacity) {
      return loom_serve_text_http_reject(
          &service->telemetry, connection, receipt, 503, "Service Unavailable",
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "context registry is full"),
          service->host_allocator);
    }
    if (create_req.id_generated &&
        loom_serve_text_context_id_in_use(service, initial_id)) {
      bool resolved = false;
      for (iree_host_size_t attempt = 1;
           attempt <= LOOM_SERVE_TEXT_MAX_CONTEXTS + 1; ++attempt) {
        char candidate[65];
        const int written =
            snprintf(candidate, sizeof(candidate), "ctx-%" PRIu64 "-%zu",
                     receipt.serial, attempt);
        if (written <= 0 || (size_t)written >= sizeof(candidate)) {
          break;
        }
        const iree_string_view_t candidate_view =
            iree_make_string_view(candidate, (iree_host_size_t)written);
        if (!loom_serve_text_context_id_in_use(service, candidate_view)) {
          memcpy(create_req.id, candidate, (size_t)written + 1);
          resolved = true;
          break;
        }
      }
      if (!resolved) {
        return loom_serve_text_http_reject(
            &service->telemetry, connection, receipt, 503,
            "Service Unavailable",
            iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                             "unable to allocate unique context id"),
            service->host_allocator);
      }
    }
    if (service->pending.count == service->pending.capacity) {
      return loom_serve_text_http_reject(
          &service->telemetry, connection, receipt, 503, "Service Unavailable",
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "pending request queue is full"),
          service->host_allocator);
    }
    loom_serve_text_context_create_t* context_create = NULL;
    char* prefill_body = NULL;
    iree_host_size_t prefill_body_size = 0;
    iree_status_t prep_status = loom_serve_text_context_http_prepare_create(
        &service->contexts, &create_req, service->name, service->host_allocator,
        &context_create, &prefill_body, &prefill_body_size);
    if (!iree_status_is_ok(prep_status)) {
      const bool missing = iree_status_is_not_found(prep_status);
      const bool invalid = iree_status_is_invalid_argument(prep_status);
      return loom_serve_text_http_reject(
          &service->telemetry, connection, receipt,
          missing   ? 404
          : invalid ? 400
                    : 503,
          missing   ? "Not Found"
          : invalid ? "Bad Request"
                    : "Service Unavailable",
          prep_status, service->host_allocator);
    }
    loom_serve_text_consumer_t consumer;
    iree_status_t consumer_status =
        loom_serve_text_http_context_consumer_allocate(
            connection, &service->telemetry, receipt, service->host_allocator,
            &consumer);
    if (!iree_status_is_ok(consumer_status)) {
      iree_allocator_free(service->host_allocator, prefill_body);
      loom_serve_text_context_create_free(service->host_allocator,
                                          context_create);
      return loom_serve_text_http_reject(
          &service->telemetry, connection, receipt, 503, "Service Unavailable",
          consumer_status, service->host_allocator);
    }
    loom_serve_text_pending_push(
        service, consumer,
        iree_make_string_view(prefill_body, prefill_body_size),
        iree_string_view_empty(), NULL, NULL, prefill_body, context_create,
        receipt);
    return iree_ok_status();
  }
  const bool input_count = iree_string_view_equal(
      request->path, IREE_SV("/v1/chat/completions/input_tokens"));
  const bool sequence_endpoint =
      iree_string_view_equal(request->path, IREE_SV("/v1/sequences"));
  if (!iree_string_view_equal(request->method, IREE_SV("POST")) ||
      (encodes ? !sequence_endpoint
               : (!input_count &&
                  !iree_string_view_equal(request->path,
                                          IREE_SV("/v1/chat/completions"))))) {
    return loom_serve_text_http_reject(
        &service->telemetry, connection, receipt, 404, "Not Found",
        iree_make_status(
            IREE_STATUS_NOT_FOUND,
            "use the model's declared endpoint or /v1/checkpoints/NAME; "
            "generative models also support /v1/chat/completions/input_tokens"),
        service->host_allocator);
  }
  iree_string_view_t content_type;
  if (!loom_serve_http_request_lookup_header(request, IREE_SV("Content-Type"),
                                             &content_type) ||
      !(iree_string_view_equal_case(content_type,
                                    IREE_SV("application/json")) ||
        iree_string_view_equal_case(
            content_type, IREE_SV("application/json; charset=utf-8")))) {
    return loom_serve_text_http_reject(
        &service->telemetry, connection, receipt, 415, "Unsupported Media Type",
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "Content-Type must be application/json"),
        service->host_allocator);
  }
  if (input_count) {
    iree_status_t status = loom_serve_text_input_count_enqueue(
        &service->input_counts, connection, request, receipt,
        &service->telemetry);
    loom_serve_text_pending_observe(service);
    return status;
  }
  iree_string_view_t name;
  const bool named = loom_serve_http_request_lookup_header(
      request, IREE_SV("X-Loom-Session"), &name);
  loom_serve_text_sequence_t sequence = {0};
  if (encodes) {
    iree_status_t status =
        named ? iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                 "sequences use a body session handle, not "
                                 "X-Loom-Session")
              : loom_serve_text_sequence_parse(request->body, &sequence);
    if (!iree_status_is_ok(status)) {
      return loom_serve_text_http_reject(&service->telemetry, connection,
                                         receipt, 400, "Bad Request", status,
                                         service->host_allocator);
    }
    name = iree_make_cstring_view(sequence.handle);
  }
  iree_string_view_t checkpoint_name;
  if (loom_serve_http_request_lookup_header(
          request, IREE_SV("X-Loom-Checkpoint"), &checkpoint_name) &&
      !checkpoint_name.size) {
    return loom_serve_text_http_reject(
        &service->telemetry, connection, receipt, 400, "Bad Request",
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "X-Loom-Checkpoint requires a nonempty identifier"),
        service->host_allocator);
  }
  if (encodes && sequence.append && checkpoint_name.size) {
    return loom_serve_text_http_reject(
        &service->telemetry, connection, receipt, 400, "Bad Request",
        iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "checkpoint forks create a new sequence; omit session"),
        service->host_allocator);
  }
  loom_serve_text_checkpoint_entry_t* checkpoint = NULL;
  iree_status_t status = loom_serve_text_pending_queue_select_request(
      &service->pending, name, checkpoint_name, service->row_count,
      service->sessions, &service->checkpoints, &checkpoint);
  if (!iree_status_is_ok(status)) {
    const bool missing = iree_status_is_not_found(status);
    const bool conflict = iree_status_is_already_exists(status);
    return loom_serve_text_http_reject(&service->telemetry, connection, receipt,
                                       missing    ? 404
                                       : conflict ? 409
                                                  : 400,
                                       missing    ? "Not Found"
                                       : conflict ? "Conflict"
                                                  : "Bad Request",
                                       status, service->host_allocator);
  }
  if (service->pending.count == service->pending.capacity) {
    return loom_serve_text_http_reject(
        &service->telemetry, connection, receipt, 503, "Service Unavailable",
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                         "pending request queue is full"),
        service->host_allocator);
  }
  char* composed_body = NULL;
  iree_host_size_t composed_body_size = 0;
  if (!encodes) {
    iree_string_view_t context_header = iree_string_view_empty();
    const bool has_context_header = loom_serve_http_request_lookup_header(
        request, IREE_SV("X-Loom-Context"), &context_header);
    iree_status_t compose_status =
        loom_serve_text_context_registry_maybe_compose_chat_request(
            &service->contexts, has_context_header, context_header,
            request->body, service->host_allocator, &composed_body,
            &composed_body_size);
    if (!iree_status_is_ok(compose_status)) {
      const bool missing = iree_status_is_not_found(compose_status);
      const bool invalid = iree_status_is_invalid_argument(compose_status);
      return loom_serve_text_http_reject(
          &service->telemetry, connection, receipt,
          missing   ? 404
          : invalid ? 400
                    : 503,
          missing   ? "Not Found"
          : invalid ? "Bad Request"
                    : "Service Unavailable",
          compose_status, service->host_allocator);
    }
  }
  loom_serve_text_consumer_t consumer;
  status = loom_serve_text_http_consumer_allocate(
      connection, &service->telemetry, receipt, encodes,
      service->host_allocator, &consumer);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(service->host_allocator, composed_body);
    return loom_serve_text_http_reject(&service->telemetry, connection, receipt,
                                       503, "Service Unavailable", status,
                                       service->host_allocator);
  }
  const iree_string_view_t body =
      composed_body ? iree_make_string_view(composed_body, composed_body_size)
                    : request->body;
  loom_serve_text_pending_push(service, consumer, body, name, checkpoint,
                               encodes ? &sequence : NULL, composed_body, NULL,
                               receipt);
  return iree_ok_status();
}

// Reads an optional nonnegative decimal process setting. Absent, empty or
// malformed values keep the default; settings are read once per service.
static iree_host_size_t loom_serve_text_environment_size(
    const char* name, iree_host_size_t default_value) {
  const char* text = getenv(name);
  if (!text || !*text) {
    return default_value;
  }
  char* end = NULL;
  const unsigned long long value = strtoull(text, &end, 10);
  if (*end || text[0] == '-' || value > INT32_MAX) {
    return default_value;
  }
  return (iree_host_size_t)value;
}

static bool loom_serve_text_session_can_capture_prefix(
    const loom_serve_text_session_t* session) {
  return session->request.retained_count == session->request.input.origin ||
         session->history.valid;
}

// Input-relative position where a prompt pauses once so the prefix cache (and
// optional NVMe store) can retain a frontier shared by later turns. Supports
// both full-prompt replay (retained == origin) and live-row continuations
// backed by tracked consumed token history.
static iree_host_size_t loom_serve_text_prefix_tail_pause(
    const loom_serve_text_service_t* service,
    const loom_serve_text_session_t* session) {
  const iree_host_size_t tail = service->prefix_pause.tail;
  if (!tail || !service->prefixes.capacity ||
      service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE ||
      session->request.context_create ||
      !loom_serve_text_session_can_capture_prefix(session)) {
    return 0;
  }
  if (session->request.retained_count == session->request.input.origin) {
    if (session->request.input.count <= 1) {
      return 0;
    }
    const iree_host_size_t total =
        session->request.input.origin + session->request.input.count;
    iree_host_size_t pause = session->request.input.count > tail
                                 ? session->request.input.count - tail
                                 : 0;
    if (session->request.input.media_end >
        session->request.input.origin + pause) {
      if (session->request.input.media_end >= total) {
        return 0;
      }
      pause = session->request.input.media_end - session->request.input.origin;
    }
    if (!pause || pause < service->prefix_pause.minimum ||
        session->request.input.origin + pause <
            service->pool.geometry.block_size) {
      return 0;
    }
    return pause;
  }
  // Live-row continuation: measure growth from the last captured prefix
  // position so conversations growing in small increments still checkpoint to
  // RAM/NVMe. When the new suffix is shorter than |tail| (e.g. a brief follow-
  // up after many small turns), pause right after the pending turn-close token
  // (offset 1) as long as input.count > 1.
  if (session->request.input.count <= 1) {
    return 0;
  }
  const iree_host_size_t total =
      session->request.retained_count + session->request.input.count;
  iree_host_size_t pause = session->request.input.count > tail
                               ? session->request.input.count - tail
                               : 1;
  if (session->request.input.media_end >
      session->request.retained_count + pause) {
    if (session->request.input.media_end >= total) {
      return 0;
    }
    pause = session->request.input.media_end - session->request.retained_count;
  }
  const iree_host_size_t abs_pos = session->request.retained_count + pause;
  if (abs_pos < service->pool.geometry.block_size ||
      abs_pos < session->history.last_prefix_capture ||
      abs_pos - session->history.last_prefix_capture <
          service->prefix_pause.minimum) {
    return 0;
  }
  return pause;
}

// Next unpassed explicit cache_control breakpoint as an input-relative offset,
// or zero if none remains ahead of the current prefill cursor.
static iree_host_size_t loom_serve_text_prefix_breakpoint_pause(
    const loom_serve_text_service_t* service,
    const loom_serve_text_session_t* session) {
  if (!service->prefixes.capacity ||
      service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE ||
      session->request.context_create ||
      !loom_serve_text_session_can_capture_prefix(session) ||
      !session->request.input.breakpoint_count) {
    return 0;
  }
  const iree_host_size_t current =
      session->request.retained_count + session->request.input.offset;
  const iree_host_size_t total =
      session->request.retained_count + session->request.input.count;
  for (iree_host_size_t i = 0; i < session->request.input.breakpoint_count;
       ++i) {
    const iree_host_size_t bp = session->request.input.breakpoints[i];
    if (bp > current && bp > 0 && bp < total) {
      return bp - session->request.retained_count;
    }
  }
  return 0;
}

// Computes the completed media projection count and whether |count| is cleanly
// outside every media span in |session| (allowing prefix reuse when images
// after |count| are appended or retracted).
static void loom_serve_text_session_media_at(
    const loom_serve_text_session_t* session, iree_host_size_t count,
    iree_host_size_t* out_media_count, bool* out_media_complete) {
  const iree_host_size_t origin = session->request.input.media_spans_origin;
  for (iree_host_size_t i = 0; i < session->request.input.media_span_count;
       ++i) {
    const loom_serve_text_media_span_t* span =
        &session->request.input.media_spans[i];
    const iree_host_size_t begin = origin + (iree_host_size_t)span->input_offset;
    const iree_host_size_t end = begin + (iree_host_size_t)span->input_count;
    if (end > count) {
      if (begin < count) {
        *out_media_count = session->request.chat.projections.count;
        *out_media_complete = false;
        return;
      }
      *out_media_count = (iree_host_size_t)span->projection_index;
      *out_media_complete = true;
      return;
    }
  }
  *out_media_count = session->request.chat.projections.count;
  *out_media_complete = count >= session->request.input.media_end;
}

// Absolute token position for an automatic pre-image rollback checkpoint before
// media span |index|, or zero when no valid pre-image position exists.
static iree_host_size_t loom_serve_text_media_pause_position(
    const loom_serve_text_service_t* service,
    const loom_serve_text_session_t* session, iree_host_size_t index) {
  const iree_host_size_t origin = session->request.input.media_spans_origin;
  const loom_serve_text_media_span_t* span =
      &session->request.input.media_spans[index];
  const iree_host_size_t begin = origin + (iree_host_size_t)span->input_offset;
  const iree_host_size_t margin = service->prefix_pause.tail;
  iree_host_size_t pos = begin > margin ? begin - margin : 0;
  iree_host_size_t floor_pos = session->request.retained_count;
  if (index > 0) {
    const loom_serve_text_media_span_t* prev =
        &session->request.input.media_spans[index - 1];
    const iree_host_size_t prev_end = origin +
                                      (iree_host_size_t)prev->input_offset +
                                      (iree_host_size_t)prev->input_count;
    if (prev_end > floor_pos) {
      floor_pos = prev_end;
    }
  }
  if (pos < floor_pos) {
    pos = floor_pos;
  }
  const iree_host_size_t total =
      session->request.retained_count + session->request.input.count;
  if (pos < service->pool.geometry.block_size ||
      pos <= session->request.retained_count || pos > begin || pos >= total) {
    return 0;
  }
  return pos;
}

// Next unpassed pre-image rollback checkpoint as an input-relative offset, or
// zero if none remains ahead of the current prefill cursor.
static iree_host_size_t loom_serve_text_prefix_media_pause(
    const loom_serve_text_service_t* service,
    const loom_serve_text_session_t* session) {
  if (service->prefixes.capacity < 2 || !service->prefix_pause.tail ||
      service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE ||
      session->request.context_create ||
      !loom_serve_text_session_can_capture_prefix(session) ||
      !session->request.input.media_span_count) {
    return 0;
  }
  const iree_host_size_t current =
      session->request.retained_count + session->request.input.offset;
  for (iree_host_size_t i = 0; i < session->request.input.media_span_count;
       ++i) {
    const iree_host_size_t pos =
        loom_serve_text_media_pause_position(service, session, i);
    if (pos > current) {
      return pos - session->request.retained_count;
    }
  }
  return 0;
}

static bool loom_serve_text_is_media_pause(
    const loom_serve_text_service_t* service,
    const loom_serve_text_session_t* session, iree_host_size_t count) {
  if (service->prefixes.capacity < 2 || !service->prefix_pause.tail ||
      !session->request.input.media_span_count) {
    return false;
  }
  for (iree_host_size_t i = 0; i < session->request.input.media_span_count;
       ++i) {
    if (loom_serve_text_media_pause_position(service, session, i) == count) {
      return true;
    }
  }
  return false;
}

// Next unpassed input-relative prefill pause: the earliest of any explicit
// cache_control breakpoint, pre-image rollback pause, and prompt-end tail.
static iree_host_size_t loom_serve_text_prefix_pause(
    const loom_serve_text_service_t* service,
    const loom_serve_text_session_t* session) {
  const iree_host_size_t bp_pause =
      loom_serve_text_prefix_breakpoint_pause(service, session);
  const iree_host_size_t media_pause =
      loom_serve_text_prefix_media_pause(service, session);
  const iree_host_size_t tail_pause =
      loom_serve_text_prefix_tail_pause(service, session);
  const iree_host_size_t next_tail =
      tail_pause > session->request.input.offset ? tail_pause : 0;
  iree_host_size_t best = bp_pause;
  if (media_pause && (!best || media_pause < best)) {
    best = media_pause;
  }
  if (next_tail && (!best || next_tail < best)) {
    best = next_tail;
  }
  return best;
}

// Unconsumed input IDs before the row's next pause, or zero once all passed.
static iree_host_size_t loom_serve_text_prefix_pause_remaining(
    const loom_serve_text_service_t* service,
    const loom_serve_text_session_t* session) {
  const iree_host_size_t pause =
      loom_serve_text_prefix_pause(service, session);
  return pause > session->request.input.offset
             ? pause - session->request.input.offset
             : 0;
}

static bool loom_serve_text_is_cache_breakpoint(
    const loom_serve_text_session_t* session, iree_host_size_t count) {
  for (iree_host_size_t i = 0; i < session->request.input.breakpoint_count;
       ++i) {
    if (session->request.input.breakpoints[i] == count) {
      return true;
    }
  }
  return false;
}

// Delivery owns a published slot and a staging slot. An empty stage permits
// another epoch even while the preceding output is unread. A full stage behind
// a stalled consumer pauses only that row; cancellation waits for retirement.
static iree_status_t loom_serve_text_prepare_ready(
    loom_serve_text_service_t* service, loom_serve_text_session_t* session,
    bool* out_progress, loom_serve_ready_span_t* out_ready) {
  *out_ready = (loom_serve_ready_span_t){0};
  const loom_serve_text_consumer_t consumer = session->request.consumer;
  if (!consumer.self) {
    return iree_ok_status();
  }
  if (!consumer.vtable->is_open(consumer.self)) {
    loom_serve_text_request_cancel(service, session);
    *out_progress = true;
    loom_serve_text_row_reset_retired(session->row);
    loom_serve_text_session_reset_history(session);
    return iree_ok_status();
  }
  bool ready = false;
  bool progress = false;
  iree_status_t status =
      consumer.vtable->publish(consumer.self, &ready, &progress);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_telemetry_diagnose(&service->telemetry,
                                       session->lifetime.serial, status);
    loom_serve_text_request_cancel(service, session);
    *out_progress = true;
    loom_serve_text_row_reset_retired(session->row);
    loom_serve_text_session_reset_history(session);
    return iree_ok_status();
  }
  *out_progress |= progress;
  if (!ready) {
    return iree_ok_status();
  }
  if (session->request.publication.pending &&
      !session->request.publication.recorded) {
    loom_service_telemetry_latency_publish_output(
        &service->telemetry.latency, service->telemetry.stream,
        session->lifetime.serial,
        session->request.start_time - session->request.queue_duration);
    session->request.publication.recorded = true;
  }
  session->request.publication.pending = false;
  if (session->request.phase == LOOM_SERVE_TEXT_REQUEST_FINISHING) {
    loom_serve_text_request_finish(service, session);
    *out_progress = true;
    return iree_ok_status();
  }
  if (session->request.phase == LOOM_SERVE_TEXT_REQUEST_PREFILL) {
    *out_ready = (loom_serve_ready_span_t){
        session->request.input.count - session->request.input.offset, 1,
        loom_serve_text_prefix_pause_remaining(service, session)};
  } else {
    // A final single output cannot amortize drafting. Near the context limit,
    // ordinary decode avoids writing speculative KV beyond allocated capacity.
    const iree_host_size_t width = service->scheduling.draft_depth + 1;
    const bool verify =
        !session->request.grammar_state && service->scheduling.draft_depth &&
        session->request.chat.max_tokens - session->request.output_count > 1 &&
        service->scheduling.context_capacity -
                loom_serve_text_row_position(session->row) >=
            width;
    *out_ready = verify ? (loom_serve_ready_span_t){width, width}
                        : (loom_serve_ready_span_t){1, 1};
  }
  return iree_ok_status();
}

// The rotating first ready row chooses the phase; other rows of that phase
// can still batch together. Explicit request phase matters: a one-token prompt
// tail is not a decode. Credit and cancellation were settled before this
// filter.
static void loom_serve_text_separate_ready(
    const loom_serve_text_service_t* service, loom_serve_ready_span_t* ready) {
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    const iree_host_size_t first = (service->cursor + i) % service->row_count;
    if (!ready[first].token_count) {
      continue;
    }
    const loom_serve_text_request_phase_t phase =
        service->sessions[first]->request.phase;
    for (iree_host_size_t row = 0; row < service->row_count; ++row) {
      if (service->sessions[row]->request.phase != phase) {
        ready[row] = (loom_serve_ready_span_t){0};
      }
    }
    return;
  }
}

// A deferred epoch normally resumes within milliseconds, once the pool returns
// idle workspace. Past this deadline (or on a hard capacity refusal) the
// service sheds a request instead of waiting forever with every row stalled.
#define LOOM_SERVE_TEXT_MEMORY_WAIT_NS (10ll * 1000000000ll)

// Fails the most recently started request in this plan so its reserved
// completion capacity returns to the pool; earlier, longer-running requests
// keep their progress. The model and every other request stay up.
static bool loom_serve_text_shed_newest(
    loom_serve_text_service_t* service, const loom_serve_packing_plan_t* plan,
    const loom_serve_packed_span_t* scheduled) {
  loom_serve_text_session_t* victim = NULL;
  for (iree_host_size_t i = 0; i < plan->span_count; ++i) {
    loom_serve_text_session_t* session =
        service->sessions[scheduled[i].row_index];
    if (!session->request.consumer.self) {
      continue;
    }
    if (!victim || session->request.start_time > victim->request.start_time) {
      victim = session;
    }
  }
  if (!victim) {
    return false;
  }
  iree_status_t reason = iree_make_status(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      "the model's memory is full; this request was stopped so the others "
      "can continue; retry it");
  loom_service_telemetry_diagnostic_capture(reason,
                                            &victim->request.diagnostic);
  loom_serve_text_telemetry_diagnose(&service->telemetry,
                                     victim->lifetime.serial, reason);
  loom_serve_text_row_release_reservation(victim->row);
  loom_serve_text_request_cancel(service, victim);
  loom_serve_text_row_reset_retired(victim->row);
  loom_serve_text_session_reset_history(victim);
  service->pool.trim.pending = true;
  return true;
}

// Fails a single already-admitted session at request scope without stopping
// the service or affecting peer sessions. Non-streaming HTTP requests receive
// an explicit HTTP 503 JSON error via consumer->reject(); streaming requests
// receive an SSE error chunk via consumer->fail() and finish cleanly.
// Caller must have already retired/reset session->row (or release it here if
// reset_row is true).
static void loom_serve_text_fail_admitted_session(
    loom_serve_text_service_t* service, loom_serve_text_session_t* session,
    iree_status_t reason, bool reset_row) {
  if (!session->request.consumer.self) {
    iree_status_ignore(reason);
    if (reset_row) {
      loom_serve_text_row_reset_retired(session->row);
    }
    loom_serve_text_session_reset_history(session);
    return;
  }
  loom_service_telemetry_diagnostic_capture(reason,
                                            &session->request.diagnostic);
  loom_serve_text_telemetry_diagnose(&service->telemetry,
                                     session->lifetime.serial,
                                     iree_status_clone(reason));
  loom_serve_text_chat_completion_deinitialize(&session->completion);
  loom_serve_text_session_reset_history(session);
  const bool streaming = iree_any_bit_set(session->request.chat.flags,
                                          LOOM_SERVE_TEXT_CHAT_FLAG_STREAM);
  if (!streaming) {
    loom_serve_text_telemetry_request_end(&service->telemetry, session,
                                          LOOM_SERVICE_TELEMETRY_FAILED);
    if (reset_row) {
      loom_serve_text_row_reset_retired(session->row);
    }
    const loom_serve_text_consumer_t consumer = session->request.consumer;
    if (session->request.context_create) {
      loom_serve_text_telemetry_session_end(&service->telemetry,
                                            &session->lifetime);
    }
    loom_serve_text_request_release(service, session);
    iree_status_ignore(consumer.vtable->reject(consumer.self, reason));
  } else {
    iree_status_t fail_status = session->request.consumer.vtable->fail(
        session->request.consumer.self, session->request.chat.flags, reason);
    if (iree_status_is_ok(fail_status)) {
      if (reset_row) {
        loom_serve_text_row_reset_retired(session->row);
      }
      session->request.finish_reason = "error";
      session->request.phase = LOOM_SERVE_TEXT_REQUEST_FINISHING;
      service->pool.trim.pending = true;
    } else {
      iree_status_free(fail_status);
      loom_serve_text_request_cancel(service, session);
      if (reset_row) {
        loom_serve_text_row_reset_retired(session->row);
      }
    }
  }
}

static iree_status_t loom_serve_text_submit_epoch(
    loom_serve_text_service_t* service, const loom_serve_packing_plan_t* plan,
    const loom_serve_packed_span_t* scheduled, bool* out_progress) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->name.data, service->name.size);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(
      z0, loom_runtime_telemetry_stream_identity(service->telemetry.stream)
              .ordinal);
  loom_serve_text_epoch_row_t* rows = service->epoch.planning.rows;
  const iree_host_size_t count = plan->span_count;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const iree_host_size_t row = scheduled[i].row_index;
    const loom_serve_text_session_t* session = service->sessions[row];
    const bool prefill =
        session->request.phase == LOOM_SERVE_TEXT_REQUEST_PREFILL;
    const int32_t* tokens =
        iree_vm_buffer_const_data(session->request.input.storage);
    rows[i] = (loom_serve_text_epoch_row_t){
        .input_tokens = prefill ? tokens + session->request.input.origin +
                                      session->request.input.offset
                                : NULL,
        .input_count = prefill ? session->request.input.count -
                                     session->request.input.offset
                               : 0,
        .input_offset =
            session->request.input.origin + session->request.input.offset,
        .input_pause =
            prefill ? loom_serve_text_prefix_pause_remaining(service, session)
                    : 0,
        .media = prefill ? loom_serve_text_media_request_input(
                               session->request.media)
                         : NULL,
        .output_count =
            session->request.chat.max_tokens - session->request.output_count,
        .position = loom_serve_text_row_position(session->row),
        .token = prefill ? 0 : loom_serve_text_row_token(session->row),
        .prefill_only = session->request.context_create != NULL,
        .constrained = session->request.grammar_state != NULL,
    };
  }
  loom_serve_text_continuation_t continuation;
  const iree_host_size_t previous_cursor = service->cursor;
  service->cursor = loom_serve_text_epoch_prepare(
      &service->scheduling, rows, service->row_count, plan, scheduled,
      &service->epoch, &continuation);
  // Compute device logit-mask bitsets for constrained spans that select an
  // output token in this epoch. Unconstrained spans and unselected prefill
  // chunks keep logit_mask == NULL (zero overhead and NPU-eligible).
  for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
    loom_serve_text_span_t* span = &service->epoch.spans[i];
    loom_serve_text_session_t* session = service->sessions[span->row_index];
    if (!session->request.grammar_state ||
        !iree_any_bit_set(span->flags, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT)) {
      continue;
    }
    const loom_serve_text_vocab_index_t* vocab_index = NULL;
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, loom_serve_text_model_acquire_vocab_index(service->model,
                                                      &vocab_index));
    const loom_serve_text_logit_mask_layout_t layout =
        loom_serve_text_model_logit_mask_layout(service->model);
    if (!service->grammar.masks) {
      const iree_host_size_t slots = (iree_host_size_t)layout.slot_capacity;
      const iree_host_size_t words = vocab_index->mask_words;
      iree_host_size_t total_words = 0;
      if (!iree_host_size_checked_mul(slots, words, &total_words)) {
        IREE_RETURN_AND_END_ZONE(
            z0, iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                 "grammar mask scratch buffer overflow"));
      }
      IREE_RETURN_AND_END_ZONE_IF_ERROR(
          z0, iree_allocator_malloc_array(service->host_allocator, total_words,
                                          sizeof(uint32_t),
                                          (void**)&service->grammar.masks));
      service->grammar.slot_capacity = slots;
      service->grammar.mask_words = words;
    }
    if (i >= service->grammar.slot_capacity) {
      IREE_RETURN_AND_END_ZONE(
          z0, iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                               "constrained span index %zu exceeds logit-mask "
                               "slot_capacity %zu",
                               i, service->grammar.slot_capacity));
    }
    uint32_t* mask_ptr =
        service->grammar.masks + i * service->grammar.mask_words;
    uint32_t allowed_count = 0;
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, loom_serve_text_grammar_compute_mask(session->request.grammar_state,
                                                 vocab_index, mask_ptr,
                                                 &allowed_count));
    span->logit_mask = mask_ptr;
    span->logit_mask_allowed_count = allowed_count;
  }
  service->npu.healthy = loom_serve_text_model_npu_is_healthy(service->model);
  const loom_npu_mode_t npu_mode =
      (service->scheduling.schedule_mode == LOOM_SERVICE_TEXT_SCHEDULE_PACKED &&
       service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_GENERATE)
          ? service->npu.mode
          : LOOM_NPU_MODE_OFF;
  const loom_serve_text_npu_eligibility_t npu_eligibility =
      loom_serve_text_classify_npu_epoch(
          npu_mode, service->npu.healthy, &service->epoch, &continuation,
          service->scheduling.npu_min_tokens);
  const uint64_t npu_scheduled_tokens =
      (uint64_t)service->epoch.input_count +
      (uint64_t)service->epoch.continuation_token_count;
  if (npu_mode == LOOM_NPU_MODE_REQUIRED &&
      npu_eligibility == LOOM_NPU_BYPASS_UNHEALTHY) {
    // LOOM_NPU_OFFLOAD=required with post-startup unhealthy NPU: reject ONLY
    // the eligible request(s) at request scope with HTTP 503 without setting
    // service->stopping = true or entering memory-wait retry!
    iree_slim_mutex_lock(&service->heartbeat.mutex);
    loom_serve_text_npu_record_epoch(&service->heartbeat.snapshot.npu,
                                     npu_eligibility, npu_scheduled_tokens);
    iree_slim_mutex_unlock(&service->heartbeat.mutex);
    for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
      loom_serve_text_session_t* session =
          service->sessions[service->epoch.spans[i].row_index];
      loom_serve_text_fail_admitted_session(
          service, session,
          iree_make_status(
              IREE_STATUS_UNAVAILABLE,
              "NPU prefill offload is required but the NPU is unhealthy"),
          /*reset_row=*/true);
    }
    service->epoch.count = 0;
    *out_progress = true;
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }
  loom_serve_text_observe(service, "execute");
  const iree_time_t start = iree_time_now();
  iree_slim_mutex_lock(&service->heartbeat.mutex);
  loom_service_text_statistics_t* state = &service->heartbeat.snapshot;
  service->epoch.start.serial = state->issued_epochs + 1;
  service->epoch.start.time = start;
  state->issued_epochs += service->epoch.device_epochs;
  state->phase_start = start;
  state->epoch_spans = count;
  state->epoch_tokens = service->epoch.input_count;
  iree_slim_mutex_unlock(&service->heartbeat.mutex);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, service->epoch.start.serial);
  loom_serve_text_capture_t* capture = NULL;
  const bool encodes =
      service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE;
  iree_status_t submitted = loom_serve_text_epoch_submit(
      service->model, service->scheduling.schedule_mode, &service->epoch,
      &continuation, encodes ? &capture : NULL, &service->completion.frontier);
  if (iree_status_code(submitted) == IREE_STATUS_UNAVAILABLE) {
    // Nothing was submitted or pinned. Undo this plan's bookkeeping; the next
    // turn plans again from the same rows.
    iree_status_free(submitted);
    service->cursor = previous_cursor;
    iree_slim_mutex_lock(&service->heartbeat.mutex);
    service->heartbeat.snapshot.issued_epochs -= service->epoch.device_epochs;
    iree_slim_mutex_unlock(&service->heartbeat.mutex);
    service->epoch.count = 0;
    const iree_time_t now = iree_time_now();
    if (!service->pool.wait.count) {
      service->pool.wait.since = now;
    }
    ++service->pool.wait.count;
    const bool capacity = loom_serve_text_model_invocation_refusal(
                              service->model) ==
                          LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY;
    if (capacity ||
        now - service->pool.wait.since > LOOM_SERVE_TEXT_MEMORY_WAIT_NS) {
      // Returning memory cannot make room: free one request's reservation.
      *out_progress = loom_serve_text_shed_newest(service, plan, scheduled);
      service->pool.wait.count = 0;
    } else {
      // Memory is being returned; the pool or residency wakes this service.
      // Ask the model to release idle caches meanwhile.
      service->pool.trim.pending = true;
    }
    loom_serve_text_observe(service, "memory_wait");
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, submitted);
  iree_slim_mutex_lock(&service->heartbeat.mutex);
  loom_serve_text_npu_record_epoch(&service->heartbeat.snapshot.npu,
                                   npu_eligibility, npu_scheduled_tokens);
  iree_slim_mutex_unlock(&service->heartbeat.mutex);
  service->pool.wait.count = 0;
  *out_progress = true;
  iree_status_t status = iree_ok_status();
  if (capture) {
    status = loom_serve_text_capture_download(capture, &service->capture,
                                              &service->completion.frontier);
    loom_serve_text_capture_release(capture);
  }
  if (iree_status_is_ok(status)) {
    const bool npu_active =
        loom_serve_text_model_npu_epoch_active(service->model);
    status = loom_serve_text_await_work(
        service, !npu_active && service->pool.trim.pending &&
                         !loom_serve_text_model_is_reclaiming(service->model)
                     ? TEXT_WORK_EPOCH_ALLOCATIONS
                     : TEXT_WORK_EPOCH);
  }
  IREE_RETURN_AND_END_ZONE(z0, status);
}

static void loom_serve_text_publish_epoch(loom_serve_text_service_t* service) {
  loom_serve_text_telemetry_epoch(&service->telemetry, &service->heartbeat,
                                  service->scheduling.schedule_mode,
                                  service->scheduling.packing_mode,
                                  &service->epoch, service->sessions);
  loom_serve_text_observe(service, "output");
  for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
    loom_serve_text_session_t* session =
        service->sessions[service->epoch.spans[i].row_index];
    const bool prefill = service->epoch.prefill[i];
    if (session->history.valid) {
      const loom_serve_text_result_t* res = &service->epoch.results[i];
      if (prefill) {
        const int32_t* tokens =
            iree_vm_buffer_const_data(session->request.input.storage);
        loom_serve_text_session_append_history(
            session, res->known_count,
            tokens + session->request.input.origin +
                session->request.input.offset);
        if (res->consumed_count > res->known_count) {
          const iree_host_size_t extra = res->consumed_count - res->known_count;
          if (extra <= res->output_count) {
            loom_serve_text_session_append_history(session, extra, res->tokens);
          } else {
            loom_serve_text_session_reset_history(session);
          }
        }
      } else if (res->consumed_count > 0) {
        loom_serve_text_session_append_history(
            session, 1, service->epoch.spans[i].token_ids);
        if (res->consumed_count > 1) {
          const iree_host_size_t extra = res->consumed_count - 1;
          if (extra <= res->output_count) {
            loom_serve_text_session_append_history(session, extra, res->tokens);
          } else {
            loom_serve_text_session_reset_history(session);
          }
        }
      }
      if (session->history.valid &&
          session->history.count !=
              loom_serve_text_row_position(session->row)) {
        loom_serve_text_session_reset_history(session);
      }
    }
    if (prefill) {
      session->request.input.offset += service->epoch.results[i].known_count;
      loom_serve_text_media_request_consume(
          session->request.media,
          session->request.input.origin + session->request.input.offset);
      if (session->request.input.offset == session->request.input.count) {
        if (session->mode == LOOM_SERVE_TEXT_MODE_GENERATE &&
            !session->request.context_create) {
          session->request.phase = LOOM_SERVE_TEXT_REQUEST_DECODE;
        }
      }
    }
  }
}

static iree_status_t loom_serve_text_process_output(void* user_data) {
  loom_serve_text_service_t* service = user_data;
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->name.data, service->name.size);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(
      z0, loom_runtime_telemetry_stream_identity(service->telemetry.stream)
              .ordinal);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, service->epoch.start.serial);
  iree_arena_allocator_t arena;
  iree_arena_initialize(loom_runtime_host_block_pool(loom_runtime_device_host(
                            loom_serve_text_model_device(service->model))),
                        &arena);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < service->epoch.count && iree_status_is_ok(status); ++i) {
    const loom_serve_text_result_t* output = &service->epoch.results[i];
    loom_serve_text_session_t* session =
        service->sessions[service->epoch.spans[i].row_index];
    if (session->mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
      const bool final =
          session->request.input.offset == session->request.input.count;
      const loom_serve_text_consumer_t consumer = session->request.consumer;
      status = consumer.vtable->append_sequence(
          consumer.self, iree_make_cstring_view(session->lifetime.name),
          service->epoch.positions[i], output->known_count,
          service->epoch.spans[i].token_ids,
          loom_serve_text_capture_snapshot_span(service->capture, i), final);
      session->request.publication.pending = true;
      if (final) {
        session->request.phase = LOOM_SERVE_TEXT_REQUEST_FINISHING;
        session->request.finish_reason = "stop";
      }
    } else if (output->output_count) {
      status = loom_serve_text_session_append_tokens(
          session, service->name, output->output_count, output->tokens,
          &service->scratch, &service->tool_calls, &service->completion_scratch,
          iree_arena_allocator(&arena));
    }
  }
  iree_arena_deinitialize(&arena);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void loom_serve_text_complete_output(
    loom_serve_text_service_t* service) {
  loom_serve_text_capture_snapshot_release(service->capture);
  service->capture = NULL;
  for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
    loom_serve_text_session_t* session =
        service->sessions[service->epoch.spans[i].row_index];
    if (session->request.diagnostic.code) {
      loom_runtime_telemetry_record_t record = {
          .time_ns = iree_time_now(),
          .request = session->lifetime.serial,
          .event = &LOOM_SERVICE_TELEMETRY_ERROR};
      loom_service_telemetry_diagnostic_t telemetry_payload =
          session->request.diagnostic;
      memcpy(record.data.words, &telemetry_payload, sizeof(telemetry_payload));
      loom_runtime_telemetry_stream_append(service->telemetry.stream, &record);
    }
    if (session->request.phase == LOOM_SERVE_TEXT_REQUEST_FINISHING &&
        !session->request.context_create) {
      loom_serve_text_row_release_reservation(session->row);
      service->pool.trim.pending = true;
    }
  }
  service->epoch.count = 0;
  service->prefix_capture_cursor = 0;
}

// Output processing borrows the VM only after any captured prefix has retired.
static void loom_serve_text_begin_output(loom_serve_text_service_t* service) {
  for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
    loom_serve_text_session_t* session =
        service->sessions[service->epoch.spans[i].row_index];
    if (!session->request.context_create ||
        session->request.input.offset != session->request.input.count) {
      continue;
    }
    if (!session->request.consumer.vtable->is_open(
            session->request.consumer.self)) {
      loom_serve_text_request_cancel(service, session);
      loom_serve_text_row_reset_retired(session->row);
      loom_serve_text_session_reset_history(session);
      continue;
    }
    const loom_serve_text_context_create_t* create =
        session->request.context_create;
    const iree_host_size_t token_count =
        session->request.input.origin + session->request.input.count;
    const iree_string_view_t id = iree_make_cstring_view(create->id);
    const iree_string_view_t parent = iree_make_cstring_view(create->parent);
    const loom_serve_text_context_insert_t insert = {
        .id = id,
        .parent = parent,
        .created_unix_seconds = loom_runtime_clock_now_unix_seconds(),
        .token_count = token_count,
        .persisted = create->persisted,
        .messages_json = iree_make_string_view(create->messages_json,
                                               create->messages_json_size),
        .tools_json = iree_make_string_view(create->tools_json,
                                            create->tools_json_size),
        .has_enable_thinking = create->has_enable_thinking,
        .enable_thinking = create->enable_thinking,
    };
    iree_status_t status =
        loom_serve_text_context_registry_insert(&service->contexts, &insert);
    if (!iree_status_is_ok(status)) {
      loom_serve_text_fail_admitted_session(service, session, status,
                                            /*reset_row=*/true);
      continue;
    }
    iree_slim_mutex_lock(&service->heartbeat.mutex);
    service->agentic.contexts_active = service->contexts.count;
    iree_slim_mutex_unlock(&service->heartbeat.mutex);
    status = session->request.consumer.vtable->complete_context(
        session->request.consumer.self, service->name, id, parent, token_count,
        session->request.retained_count, create->persisted);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(
          loom_serve_text_context_registry_remove(&service->contexts, id));
      iree_slim_mutex_lock(&service->heartbeat.mutex);
      service->agentic.contexts_active = service->contexts.count;
      iree_slim_mutex_unlock(&service->heartbeat.mutex);
      loom_serve_text_fail_admitted_session(service, session, status,
                                            /*reset_row=*/true);
      continue;
    }
    session->request.publication.pending = true;
    session->request.finish_reason = "stop";
    session->request.phase = LOOM_SERVE_TEXT_REQUEST_FINISHING;
    loom_serve_text_chat_completion_deinitialize(&session->completion);
    service->pool.trim.pending = true;
  }
  bool has_output = service->capture != NULL;
  for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
    has_output |= service->epoch.results[i].output_count != 0;
  }
  if (has_output) {
    loom_serve_text_schedule_cpu(service, TEXT_CPU_WORK_OUTPUT,
                                 loom_serve_text_process_output);
  } else {
    service->epoch.count = 0;
    service->prefix_capture_cursor = 0;
  }
}

iree_status_t loom_serve_text_start_prefix_disk_capture(
    loom_serve_text_service_t* service,
    loom_serve_text_prefix_entry_t* captured, bool* out_started,
    bool* out_already_persisted) {
  *out_started = false;
  if (out_already_persisted) {
    *out_already_persisted = false;
  }
  if (!service->prefix_disk.store || !captured || !captured->state ||
      (!captured->pinned && captured->from_disk)) {
    return iree_ok_status();
  }
  const uint8_t* media_digests =
      captured->media.count ? (const uint8_t*)iree_vm_buffer_const_data(
                                  captured->media.storage)
                            : NULL;
  uint64_t supersede_id = 0;
  bool write_dropped = false;
  if (!loom_serve_text_prefix_disk_store_plan_write_pinned(
          service->prefix_disk.store, captured->media.count, media_digests,
          captured->count, captured->tokens, captured->tail, captured->pinned,
          &supersede_id, &write_dropped, out_already_persisted)) {
    if (write_dropped) {
      loom_serve_text_prefix_disk_store_record_write_dropped(
          service->prefix_disk.store);
    }
    return iree_ok_status();
  }
  loom_runtime_snapshot_t* snapshot = NULL;
  loom_runtime_execution_frontier_t frontier = {0};
  iree_status_t copy_status =
      loom_serve_text_checkpoint_submit_copy(captured->state, &snapshot,
                                             &frontier);
  if (!iree_status_is_ok(copy_status)) {
    // Pre-submission host OOM (guaranteed zero queued transfers by
    // loom_serve_text_checkpoint_submit_copy) must not fail active serving;
    // post-submission failures arrive as ABORTED and remain fatal so teardown
    // drains the model timeline.
    if (iree_status_code(copy_status) == IREE_STATUS_RESOURCE_EXHAUSTED) {
      iree_status_ignore(copy_status);
      loom_serve_text_prefix_disk_store_record_write_dropped(
          service->prefix_disk.store);
      return iree_ok_status();
    }
    return copy_status;
  }
  if (!snapshot) {
    return iree_ok_status();
  }
  ++captured->pending;
  service->prefix_disk.capturing_entry = captured;
  service->prefix_disk.capturing_snapshot = snapshot;
  service->prefix_disk.capturing_supersede_id = supersede_id;
  service->completion.frontier = frontier;
  loom_serve_text_observe(service, "prefix_disk_capture");
  iree_status_t status =
      loom_serve_text_await_work(service, TEXT_WORK_PREFIX_DISK_CAPTURE);
  if (iree_status_is_ok(status)) {
    *out_started = true;
  } else {
    --captured->pending;
    service->prefix_disk.capturing_entry = NULL;
    loom_runtime_snapshot_release(service->prefix_disk.capturing_snapshot);
    service->prefix_disk.capturing_snapshot = NULL;
    service->prefix_disk.capturing_supersede_id = 0;
  }
  return status;
}

// Capture prefix frontiers for a retired epoch. Every row retiring on an
// explicit cache_control breakpoint is captured sequentially by resuming from
// `service->prefix_capture_cursor`; ordinary (non-breakpoint) chunk/tail
// capture remains capped at one per epoch and only runs when no explicit
// breakpoint capture ran in the epoch.
static iree_status_t loom_serve_text_capture_prefix(
    loom_serve_text_service_t* service) {
  if (!service->prefixes.capacity ||
      service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
    service->prefix_capture_cursor = service->epoch.count;
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  const iree_host_size_t start = service->prefix_capture_cursor;
  // Pass 0: capture every eligible row retiring on a completed prefill-only
  // context creation or an explicit cache_control breakpoint, resuming from
  // `prefix_capture_cursor`.
  for (iree_host_size_t i = start;
       i < service->epoch.count && iree_status_is_ok(status); ++i) {
    loom_serve_text_session_t* session =
        service->sessions[service->epoch.spans[i].row_index];
    const bool full_input =
        session->request.retained_count == session->request.input.origin;
    const iree_host_size_t count =
        session->request.retained_count + session->request.input.offset;
    const bool context_final =
        session->request.context_create != NULL &&
        session->request.input.offset == session->request.input.count;
    const bool breakpoint =
        !session->request.context_create &&
        loom_serve_text_is_cache_breakpoint(session, count);
    if (!service->epoch.prefill[i] ||
        session->request.phase != LOOM_SERVE_TEXT_REQUEST_PREFILL ||
        (!full_input &&
         (!session->history.valid || session->history.count != count)) ||
        count == 0 ||
        !session->request.consumer.vtable->is_open(
            session->request.consumer.self) ||
        (!context_final && !breakpoint)) {
      continue;
    }
    const int32_t* capture_tokens =
        full_input
            ? (const int32_t*)iree_vm_buffer_const_data(
                  session->request.input.storage)
            : session->history.tokens;
    service->prefix_capture_cursor = i + 1;
    if (context_final) {
      // Prefill-only contexts write no further tokens; release the row's write
      // reservation before pinning so row_submit_pin retains the finalized
      // blocks and recurrent slot directly without attempting a COW fork.
      loom_serve_text_row_release_reservation(session->row);
      service->pool.trim.pending = true;
    }
    iree_host_size_t media_count = 0;
    bool media_complete = false;
    loom_serve_text_session_media_at(session, count, &media_count,
                                     &media_complete);
    bool evicted = false;
    loom_runtime_execution_frontier_t frontier;
    loom_serve_text_prefix_entry_t* captured = NULL;
    status = loom_serve_text_prefix_cache_submit(
        &service->prefixes, &session->request.chat, session->row, count,
        capture_tokens,
        /*extension_start=*/0, /*tail=*/false, /*pinned=*/true,
        /*media_boundary=*/false, media_count, media_complete,
        service->pending.prepared.prefix, &evicted, &frontier, &captured);
    service->pool.trim.pending |= evicted;
    if (iree_status_is_ok(status) && session->history.valid &&
        count > session->history.last_prefix_capture) {
      session->history.last_prefix_capture = count;
    }
    if (iree_status_is_ok(status) && breakpoint && captured) {
      iree_slim_mutex_lock(&service->heartbeat.mutex);
      ++service->agentic.cache_breakpoints;
      iree_slim_mutex_unlock(&service->heartbeat.mutex);
    }
    if (iree_status_is_ok(status) && frontier.semaphores[0]) {
      service->completion.frontier = frontier;
      if (service->prefix_disk.store && captured) {
        ++captured->pending;
        service->prefix_disk.capturing_entry = captured;
        service->prefix_disk.capturing_context_session =
            context_final ? session : NULL;
      }
      loom_serve_text_observe(service, "prefix_capture");
      status = loom_serve_text_await_work(service, TEXT_WORK_PREFIX);
      if (!iree_status_is_ok(status) && service->prefix_disk.capturing_entry) {
        --service->prefix_disk.capturing_entry->pending;
        service->prefix_disk.capturing_entry = NULL;
        service->prefix_disk.capturing_context_session = NULL;
      }
      return status;
    }
    if (iree_status_is_ok(status) && service->prefix_disk.store) {
      loom_serve_text_prefix_entry_t* disk_entry =
          (captured && captured->pinned) ? captured : NULL;
      if (!disk_entry && context_final) {
        loom_serve_text_prefix_entry_t* existing =
            loom_serve_text_prefix_cache_find(
                &service->prefixes, &session->request.chat, count + 1,
                capture_tokens);
        if (existing && existing->count == count && existing->pinned) {
          disk_entry = existing;
        }
      }
      if (disk_entry) {
        // An existing RAM entry was promoted to pinned in place or already
        // matched a pinned entry; schedule or confirm NVMe persistence directly.
        bool started_disk_capture = false;
        bool already_persisted = false;
        status = loom_serve_text_start_prefix_disk_capture(
            service, disk_entry, &started_disk_capture, &already_persisted);
        if (started_disk_capture) {
          service->prefix_disk.capturing_context_session =
              context_final ? session : NULL;
          return status;
        }
        if (!iree_status_is_ok(status)) {
          return status;
        }
        if (already_persisted && context_final) {
          session->request.context_create->persisted = true;
        }
      }
    }
  }
  service->prefix_capture_cursor = service->epoch.count;
  // Pass 1: ordinary non-breakpoint chunk/tail capture, at most one per epoch
  // and only when no explicit breakpoint capture already ran.
  if (start > 0 || !iree_status_is_ok(status)) {
    return status;
  }
  for (iree_host_size_t i = 0;
       i < service->epoch.count && iree_status_is_ok(status); ++i) {
    loom_serve_text_session_t* session =
        service->sessions[service->epoch.spans[i].row_index];
    const bool full_input =
        session->request.retained_count == session->request.input.origin;
    const iree_host_size_t count =
        session->request.retained_count + session->request.input.offset;
    if (!service->epoch.prefill[i] ||
        session->request.phase != LOOM_SERVE_TEXT_REQUEST_PREFILL ||
        session->request.context_create ||
        (!full_input &&
         (!session->history.valid || session->history.count != count)) ||
        count < service->pool.geometry.block_size ||
        !session->request.consumer.vtable->is_open(
            session->request.consumer.self) ||
        loom_serve_text_is_cache_breakpoint(session, count)) {
      continue;
    }
    const int32_t* capture_tokens =
        full_input
            ? (const int32_t*)iree_vm_buffer_const_data(
                  session->request.input.storage)
            : session->history.tokens;
    // A later checkpoint uses spare capacity near the prompt's end without
    // forcing a new epoch boundary or replacing an already useful ancestor.
    const iree_host_size_t window = service->scheduling.chunk_size *
                                    service->scheduling.continuation_epochs;
    const iree_host_size_t input_count =
        session->request.retained_count + session->request.input.count;
    const iree_host_size_t extension_start =
        input_count - iree_min(input_count, window);
    const iree_host_size_t tail_pause =
        loom_serve_text_prefix_tail_pause(service, session);
    const bool tail =
        tail_pause && session->request.input.offset == tail_pause;
    const bool media_boundary =
        !tail && loom_serve_text_is_media_pause(service, session, count);
    iree_host_size_t media_count = 0;
    bool media_complete = false;
    loom_serve_text_session_media_at(session, count, &media_count,
                                     &media_complete);
    bool evicted = false;
    loom_runtime_execution_frontier_t frontier;
    loom_serve_text_prefix_entry_t* captured = NULL;
    status = loom_serve_text_prefix_cache_submit(
        &service->prefixes, &session->request.chat, session->row, count,
        capture_tokens, extension_start, tail, /*pinned=*/false, media_boundary,
        media_count, media_complete, service->pending.prepared.prefix, &evicted,
        &frontier, &captured);
    service->pool.trim.pending |= evicted;
    if (iree_status_is_ok(status) && captured && session->history.valid &&
        count > session->history.last_prefix_capture) {
      session->history.last_prefix_capture = count;
    }
    if (iree_status_is_ok(status) && frontier.semaphores[0]) {
      service->completion.frontier = frontier;
      if (service->prefix_disk.store && captured) {
        ++captured->pending;
        service->prefix_disk.capturing_entry = captured;
      }
      loom_serve_text_observe(service, "prefix_capture");
      status = loom_serve_text_await_work(service, TEXT_WORK_PREFIX);
      if (!iree_status_is_ok(status) && service->prefix_disk.capturing_entry) {
        --service->prefix_disk.capturing_entry->pending;
        service->prefix_disk.capturing_entry = NULL;
      }
      break;
    }
  }
  return status;
}

static iree_status_t loom_serve_text_complete_epoch(
    loom_serve_text_service_t* service, loom_runtime_service_flags_t flags) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->name.data, service->name.size);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(
      z0, loom_runtime_telemetry_stream_identity(service->telemetry.stream)
              .ordinal);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, service->epoch.start.serial);
  const loom_npu_epoch_outcome_t npu_outcome =
      loom_serve_text_model_npu_epoch_outcome(service->model);
  if (npu_outcome == LOOM_NPU_OUTCOME_RECOVERABLE_FAULT) {
    // Dedicated recoverable NPU abort path: NEVER call complete_epoch(),
    // publish_epoch(), or capture_prefix()! Abort resets affected row(s),
    // discards uncommitted partial prefix state, and releases the invocation
    // parameter pin exactly once. Only the affected request fails (HTTP 503);
    // service->stopping stays false and peer/future requests proceed cleanly.
    bool retired = false;
    iree_status_t abort_status =
        loom_serve_text_model_abort_epoch(service->model, &retired);
    if (!iree_status_is_ok(abort_status) || !retired) {
      if (iree_status_is_ok(abort_status)) {
        abort_status = iree_make_status(
            IREE_STATUS_ABORTED,
            "NPU recoverable abort failed to prove device retirement");
      }
      IREE_RETURN_AND_END_ZONE(z0, abort_status);
    }
    service->npu.healthy = loom_serve_text_model_npu_is_healthy(service->model);
    for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
      loom_serve_text_session_t* session =
          service->sessions[service->epoch.spans[i].row_index];
      // abort_epoch() already called loom_serve_text_row_reset_retired() on
      // every affected row (releasing its reservation pin once).
      loom_serve_text_fail_admitted_session(
          service, session,
          iree_make_status(
              IREE_STATUS_UNAVAILABLE,
              "NPU prefill fault aborted this request safely; please retry"),
          /*reset_row=*/false);
    }
    service->epoch.count = 0;
    service->prefix_capture_cursor = 0;
    service->pool.trim.pending = true;
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }
  if (npu_outcome == LOOM_NPU_OUTCOME_OK) {
    uint64_t op_tokens[LOOM_NPU_OP_COUNT] = {0};
    loom_serve_text_model_npu_take_op_tokens(service->model, op_tokens);
    iree_slim_mutex_lock(&service->heartbeat.mutex);
    for (int op = 0; op < LOOM_NPU_OP_COUNT; ++op) {
      if (op_tokens[op] > 0) {
        loom_serve_text_npu_record_op_tokens(&service->heartbeat.snapshot.npu,
                                             (loom_npu_op_t)op, op_tokens[op]);
      }
    }
    iree_slim_mutex_unlock(&service->heartbeat.mutex);
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      loom_serve_text_epoch_complete(
          service->model, service->scheduling.schedule_mode, &service->epoch));
  if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    if (service->scheduling.schedule_mode !=
        LOOM_SERVICE_TEXT_SCHEDULE_PACKED) {
      // Only these isolated spans were submitted; the remainder never ran.
      service->epoch.count = service->epoch.cursor;
    }
    uint64_t completed_grammar_steps = 0;
    for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
      if (service->epoch.spans[i].logit_mask) {
        ++completed_grammar_steps;
      }
    }
    if (completed_grammar_steps > 0) {
      iree_slim_mutex_lock(&service->heartbeat.mutex);
      service->agentic.grammar_steps += completed_grammar_steps;
      iree_slim_mutex_unlock(&service->heartbeat.mutex);
    }
    loom_serve_text_publish_epoch(service);
    service->epoch.count = 0;
    service->prefix_capture_cursor = 0;
    IREE_RETURN_AND_END_ZONE(z0, iree_ok_status());
  }
  if (service->scheduling.schedule_mode != LOOM_SERVICE_TEXT_SCHEDULE_PACKED &&
      service->epoch.cursor < service->epoch.count) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, loom_serve_text_epoch_submit(
                service->model, service->scheduling.schedule_mode,
                &service->epoch, NULL, NULL, &service->completion.frontier));
    const iree_status_t status =
        loom_serve_text_await_work(service, TEXT_WORK_EPOCH);
    IREE_RETURN_AND_END_ZONE(z0, status);
  }
  loom_serve_text_publish_epoch(service);
  // Advance constrained-decoding grammars on the owner thread right after
  // device completion, before any subsequent epoch can plan.
  {
    uint64_t completed_grammar_steps = 0;
    const loom_serve_text_vocab_index_t* vocab_index = NULL;
    for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
      if (!service->epoch.spans[i].logit_mask) {
        continue;
      }
      ++completed_grammar_steps;
      loom_serve_text_session_t* session =
          service->sessions[service->epoch.spans[i].row_index];
      if (!session->request.grammar_state ||
          service->epoch.results[i].output_count == 0) {
        continue;
      }
      if (!vocab_index) {
        IREE_RETURN_AND_END_ZONE_IF_ERROR(
            z0, loom_serve_text_model_acquire_vocab_index(service->model,
                                                          &vocab_index));
      }
      iree_status_t adv_status = loom_serve_text_grammar_advance(
          session->request.grammar_state, vocab_index,
          service->epoch.results[i].tokens[0]);
      if (!iree_status_is_ok(adv_status)) {
        service->epoch.results[i].output_count = 0;
        loom_serve_text_fail_admitted_session(service, session, adv_status,
                                              /*reset_row=*/true);
      }
    }
    if (completed_grammar_steps > 0) {
      iree_slim_mutex_lock(&service->heartbeat.mutex);
      service->agentic.grammar_steps += completed_grammar_steps;
      iree_slim_mutex_unlock(&service->heartbeat.mutex);
    }
  }
  service->prefix_capture_cursor = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0,
                                    loom_serve_text_capture_prefix(service));
  if (service->completion.work == TEXT_WORK_NONE) {
    loom_serve_text_begin_output(service);
  }
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_status_t loom_serve_text_service_initialize(
    loom_serve_text_service_t* service, iree_host_size_t initial_count,
    loom_runtime_telemetry_stream_t* stream) {
  IREE_RETURN_IF_ERROR(loom_serve_text_epoch_initialize(
      service->scheduling.span_capacity, service->host_allocator,
      &service->epoch));
  IREE_RETURN_IF_ERROR(loom_serve_text_telemetry_initialize(
      stream, service->host_allocator, &service->telemetry));
  IREE_RETURN_IF_ERROR(loom_serve_text_input_count_initialize(
      service->pending.capacity, service->host_allocator,
      &service->input_counts));
  IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_registry_initialize(
      loom_serve_text_model_checkpoint_capacity(service->model) -
          (service->cache.capacity ? service->cache.capacity + 1 : 0) -
          service->prefixes.capacity,
      service->host_allocator, &service->checkpoints));
  IREE_RETURN_IF_ERROR(loom_serve_text_context_registry_initialize(
      service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE
          ? 0
          : LOOM_SERVE_TEXT_MAX_CONTEXTS,
      service->host_allocator, &service->contexts));
  IREE_RETURN_IF_ERROR(loom_serve_text_session_cache_initialize(
      service->cache.capacity, service->host_allocator, &service->cache));
  IREE_RETURN_IF_ERROR(loom_serve_text_prefix_cache_initialize(
      service->prefixes.capacity, service->host_allocator, &service->prefixes));
  IREE_RETURN_IF_ERROR(loom_serve_text_pending_queue_initialize(
      service->model, &service->telemetry, service->pending.capacity,
      service->pending.admission.budget, service->host_allocator,
      &service->pending));
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < initial_count && iree_status_is_ok(status);
       ++i) {
    status = iree_arena_allocate(&service->session_records,
                                 sizeof(**service->sessions),
                                 (void**)&service->sessions[i]);
    if (iree_status_is_ok(status)) {
      ++service->row_count;
      status = loom_serve_text_session_initialize(
          service->scheduling.model_mode,
          loom_serve_text_model_tokenizer(service->model),
          service->host_allocator, service->sessions[i]);
      service->sessions[i]->row = loom_serve_text_model_row(service->model, i);
    }
  }
  return status;
}

// Resolves protocol and session lifetimes before the registry snapshots final
// counters. Accepted CPU/device work has relinquished its service payloads;
// failed device readiness leaves model storage pinned for actual retirement.
static void loom_serve_text_stop(loom_serve_text_service_t* service,
                                 iree_status_code_t terminal_code) {
  service->stopping = true;
  loom_runtime_residency_cancel_admission(
      loom_serve_text_model_residency(service->model));
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    loom_serve_text_session_t* session = service->sessions[i];
    if (session->request.consumer.self) {
      // Failed device readiness keeps pins and reserved views until model
      // destruction actually retires accepted work. Normal shutdown is at a
      // completed model boundary and can release unused completion capacity.
      if (terminal_code == IREE_STATUS_OK) {
        loom_serve_text_row_release_reservation(session->row);
      }
      loom_serve_text_request_cancel(service, session);
    }
    loom_serve_text_telemetry_session_end(&service->telemetry,
                                          &session->lifetime);
  }
  while (service->pending.count) {
    loom_serve_text_pending_cancel(service, 0);
  }
  loom_serve_text_input_count_cancel(&service->input_counts, false, true,
                                     &service->telemetry);
  loom_serve_text_checkpoint_request_abort(&service->control,
                                           &service->telemetry);
  loom_serve_text_checkpoint_registry_reset(&service->checkpoints,
                                            terminal_code);
  loom_serve_text_context_registry_reset(&service->contexts);
  iree_slim_mutex_lock(&service->heartbeat.mutex);
  service->agentic.contexts_active = 0;
  iree_slim_mutex_unlock(&service->heartbeat.mutex);
  loom_serve_text_session_cache_reset(&service->cache, &service->telemetry,
                                      terminal_code);
  loom_runtime_snapshot_release(service->prefix_disk.capturing_snapshot);
  service->prefix_disk.capturing_snapshot = NULL;
  service->prefix_disk.capturing_entry = NULL;
  service->prefix_disk.capturing_context_session = NULL;
  service->prefix_disk.capturing_supersede_id = 0;
  service->prefix_capture_cursor = 0;
  loom_serve_text_prefix_cache_reset(&service->prefixes, terminal_code);
  service->pool.trim.pending = false;
  loom_serve_text_observe(
      service, terminal_code == IREE_STATUS_OK ? "stopped" : "failed");
}

bool loom_serve_text_service_prefix_disk_stats(
    const loom_serve_text_service_t* service,
    loom_serve_text_prefix_disk_stats_t* out_stats) {
  if (out_stats) {
    memset(out_stats, 0, sizeof(*out_stats));
  }
  if (!service || !service->prefix_disk.store) {
    return false;
  }
  if (out_stats) {
    loom_serve_text_prefix_disk_store_stats(service->prefix_disk.store,
                                            out_stats);
  }
  return true;
}

void loom_serve_text_service_flush_prefix_disk_for_test(
    loom_serve_text_service_t* service) {
  if (service && service->prefix_disk.store) {
    loom_serve_text_prefix_disk_store_flush_for_test(
        service->prefix_disk.store);
  }
}

void loom_serve_text_service_release_projector(
    loom_serve_text_service_t* service) {
  loom_serve_text_media_projector_free(service->projector);
  service->projector = NULL;
  service->media_preparation_end = 0;
}

void loom_serve_text_service_free(loom_serve_text_service_t* service,
                                  iree_status_code_t terminal_code) {
  if (!service) {
    return;
  }
  loom_serve_text_warmup_set_observer(
      loom_serve_text_model_warmup(service->model), NULL, NULL);
  loom_runtime_residency_set_reclaimer(
      loom_serve_text_model_residency(service->model),
      (loom_runtime_residency_reclaimer_t){0});
  if (!iree_status_is_ok(service->telemetry.failure)) {
    terminal_code = iree_status_code(service->telemetry.failure);
  }
  loom_serve_text_stop(service, terminal_code);
  loom_serve_text_prefix_disk_store_destroy(service->prefix_disk.store);
  service->prefix_disk.store = NULL;
  loom_serve_text_capture_snapshot_release(service->capture);
  loom_serve_text_media_projector_free(service->projector);
  const iree_allocator_t host_allocator = service->host_allocator;
  loom_service_execution_reconfiguration_free(service->reconfiguration);
  loom_serve_text_service_capacity_discard(service);
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    loom_serve_text_session_deinitialize(service->sessions[i]);
  }
  iree_arena_deinitialize(&service->session_records);
  iree_allocator_free(host_allocator, service->sessions);
  iree_allocator_free(host_allocator, service->ready);
  iree_allocator_free(host_allocator, service->grammar.masks);
  loom_runtime_readiness_deinitialize(&service->readiness);
  loom_serve_text_tool_calls_deinitialize(&service->tool_calls);
  loom_serve_text_chat_scratch_deinitialize(&service->completion_scratch);
  iree_string_builder_deinitialize(&service->scratch);
  loom_serve_text_pending_queue_deinitialize(&service->pending);
  loom_serve_text_input_count_deinitialize(&service->input_counts);
  loom_serve_text_checkpoint_registry_deinitialize(&service->checkpoints);
  loom_serve_text_context_registry_deinitialize(&service->contexts);
  loom_serve_text_session_cache_deinitialize(&service->cache);
  loom_serve_text_prefix_cache_deinitialize(&service->prefixes);
  loom_serve_text_epoch_deinitialize(&service->epoch);
  loom_serve_text_heartbeat_deinitialize(&service->heartbeat);
  loom_serve_text_telemetry_deinitialize(&service->telemetry);
  iree_allocator_free_aligned(host_allocator, service);
}

iree_status_t loom_serve_text_service_allocate(
    loom_serve_text_model_t* model,
    const loom_serve_text_service_options_t* options,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_text_service_t** out_service) {
  *out_service = NULL;
  if (options->row_count != loom_serve_text_model_row_count(model)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "initial service capacity must match its model");
  }
  if (options->max_sessions && options->row_count > options->max_sessions) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "initial service capacity exceeds max_sessions");
  }
  const iree_host_size_t draft_depth = loom_serve_text_model_draft_depth(model);
  const loom_serve_text_mode_t model_mode = loom_serve_text_model_mode(model);
  const iree_host_size_t span_capacity =
      loom_serve_text_model_span_capacity(model);
  if (!span_capacity &&
      (options->schedule_mode == LOOM_SERVICE_TEXT_SCHEDULE_PACKED ||
       options->image)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "packed or image submissions require epoch storage");
  }
  if (model_mode == LOOM_SERVE_TEXT_MODE_ENCODE &&
      (options->schedule_mode != LOOM_SERVICE_TEXT_SCHEDULE_PACKED ||
       options->image || options->prefix_cache_capacity ||
       options->continuation_epochs != 1)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "known-input sequences require packed token-only scheduling with one "
        "epoch; "
        "use session cache or explicit checkpoints, not chat prefix caching");
  }
  if ((draft_depth &&
       options->schedule_mode != LOOM_SERVICE_TEXT_SCHEDULE_PACKED) ||
      options->continuation_epochs < 1 || options->continuation_epochs > 2 ||
      (options->continuation_epochs == 2 && !draft_depth)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "drafting requires packed scheduling; two device "
                            "epochs require a nonzero draft depth");
  }
  if (options->session_cache_capacity &&
      options->session_cache_capacity >=
          loom_serve_text_model_checkpoint_capacity(model)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "session cache requires capacity plus one native exchange endpoint");
  }
  const iree_host_size_t session_endpoints =
      options->session_cache_capacity ? options->session_cache_capacity + 1 : 0;
  if (options->prefix_cache_capacity >
      loom_serve_text_model_checkpoint_capacity(model) - session_endpoints) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "prefix cache exceeds remaining native endpoints");
  }
  const iree_host_size_t token_capacity =
      loom_serve_text_model_token_capacity(model);
  iree_host_size_t chunk_size = iree_min(options->chunk_size, token_capacity);
  if (options->schedule_mode != LOOM_SERVICE_TEXT_SCHEDULE_PACKED) {
    chunk_size =
        iree_min(chunk_size, loom_serve_text_model_prefill_capacity(model));
  }
  loom_runtime_host_t* host =
      loom_runtime_device_host(loom_serve_text_model_device(model));
  if (options->preopened_prefix_disk_store &&
      (!options->prefix_cache_capacity ||
       model_mode == LOOM_SERVE_TEXT_MODE_ENCODE)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "preopened prefix disk store requires prefix caching on a generate "
        "model");
  }
  iree_async_proactor_t* proactor = NULL;
  IREE_RETURN_IF_ERROR(iree_async_proactor_pool_get(
      loom_runtime_host_proactor_pool(host), 0, &proactor));
  const loom_serve_text_npu_config_t npu_config =
      loom_serve_text_npu_config_from_env();
  loom_serve_text_service_t* service = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_aligned(
      host_allocator, sizeof(*service), iree_alignof(loom_serve_text_service_t),
      0, (void**)&service));
  *service = (loom_serve_text_service_t){
      .host_allocator = host_allocator,
      .model = model,
      .image = options->image,
      .name = options->name,
      .max_sessions = options->max_sessions,
      .default_max_tokens = options->default_max_tokens,
      .pending = {.capacity = options->pending_capacity,
                  .admission = {.budget = options->admission_overtakes}},
      .cache = {.capacity = options->session_cache_capacity},
      .prefixes = {.capacity = options->prefix_cache_capacity},
      .prefix_pause = {.tail = loom_serve_text_environment_size(
                           "LOOM_SERVE_PREFIX_TAIL", 64),
                       .minimum = loom_serve_text_environment_size(
                           "LOOM_SERVE_PREFIX_TAIL_MIN", 1024)},
      .pool = {.geometry = loom_serve_text_model_pool_usage(model)},
      .scheduling = {
          .model_mode = model_mode,
          .chunk_size = chunk_size,
          .context_capacity = loom_serve_text_model_context_capacity(model),
          .schedule_mode = options->schedule_mode,
          .packing_mode = options->packing_mode,
          .continuation_epochs = options->continuation_epochs,
          .draft_depth = draft_depth,
          .token_capacity = token_capacity,
          .span_capacity = span_capacity ? span_capacity : options->row_count,
          .npu_suppress_prefill_pairing = npu_config.suppress_prefill_pairing,
          .npu_min_tokens = npu_config.min_tokens},
      .npu = {.mode = npu_config.mode,
              .healthy = loom_serve_text_model_npu_is_healthy(model)}};
  loom_serve_text_heartbeat_initialize(&service->heartbeat);
  loom_runtime_readiness_initialize(loom_runtime_host_executor(host), proactor,
                                    &service->readiness);
  iree_string_builder_initialize(host_allocator, &service->scratch);
  loom_serve_text_tool_calls_initialize(host_allocator, &service->tool_calls);
  loom_serve_text_chat_scratch_initialize(host_allocator,
                                          &service->completion_scratch);
  iree_arena_initialize(loom_runtime_host_block_pool(host),
                        &service->session_records);
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, options->row_count, sizeof(*service->sessions),
      (void**)&service->sessions);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, options->row_count,
                                         sizeof(*service->ready),
                                         (void**)&service->ready);
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_serve_text_service_initialize(service, options->row_count, stream);
  }
  if (iree_status_is_ok(status)) {
    status = loom_service_execution_reconfiguration_allocate(
        loom_serve_text_model_execution_update(model),
        options->variant_capacity, host_allocator, &service->reconfiguration);
  }
  if (iree_status_is_ok(status) && !options->preopened_prefix_disk_store &&
      options->prefix_disk.directory.size && options->prefix_cache_capacity &&
      model_mode != LOOM_SERVE_TEXT_MODE_ENCODE) {
    uint8_t model_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES];
    if (options->has_model_fingerprint) {
      memcpy(model_fingerprint, options->model_fingerprint,
             sizeof(model_fingerprint));
    } else {
      loom_serve_text_model_storage_fingerprint(model, model_fingerprint);
    }
    status = loom_serve_text_prefix_disk_store_create(
        &options->prefix_disk, model_fingerprint,
        loom_serve_text_prefix_disk_expected_bytes, model, host_allocator,
        &service->prefix_disk.store);
  }
  if (iree_status_is_ok(status)) {
    if (options->preopened_prefix_disk_store) {
      service->prefix_disk.store = options->preopened_prefix_disk_store;
    }
    loom_serve_text_heartbeat_configure(
        &service->heartbeat, proactor, service->telemetry.stream,
        &service->telemetry.counters, options->heartbeat_interval);
    *out_service = service;
  } else {
    loom_serve_text_service_free(service, iree_status_code(status));
  }
  return status;
}

static void loom_serve_text_set_observer(
    void* self, loom_runtime_wake_callback_t observer) {
  loom_serve_text_service_t* service = self;
  loom_serve_text_warmup_set_observer(
      loom_serve_text_model_warmup(service->model), observer.wake,
      observer.user_data);
  loom_runtime_readiness_set_observer(&service->readiness, observer);
  loom_serve_text_media_projector_set_observer(service->projector, observer);
  loom_service_execution_reconfiguration_set_observer(service->reconfiguration,
                                                      observer);
  loom_runtime_residency_set_reclaimer(
      loom_serve_text_model_residency(service->model),
      observer.wake
          ? (loom_runtime_residency_reclaimer_t){.self = service,
                                                 .request =
                                                     loom_serve_text_cache_reclaim_request,
                                                 .is_pending =
                                                     loom_serve_text_cache_reclaim_pending,
                                                 .forecast =
                                                     loom_serve_text_cache_forecast}
          : (loom_runtime_residency_reclaimer_t){0});
  loom_runtime_timer_set_observer(&service->heartbeat.timer, observer);
}

static bool loom_serve_text_has_requests(void* self) {
  loom_serve_text_service_t* service = self;
  return service->pending.count || service->input_counts.count ||
         service->control.consumer.self ||
         loom_serve_text_heartbeat_read(&service->heartbeat).active_rows;
}

static bool loom_serve_text_is_pending(void* self) {
  loom_serve_text_service_t* service = self;
  return loom_serve_text_has_work(service) ||
         loom_serve_text_has_disk_restore(service) ||
         loom_serve_text_model_is_reclaiming(service->model) ||
         loom_serve_text_warmup_is_pending(
             loom_serve_text_model_warmup(service->model)) ||
         loom_serve_text_media_projector_is_pending(service->projector) ||
         loom_service_finite_component_is_pending(service->image) ||
         loom_service_execution_reconfiguration_pending(
             service->reconfiguration) ||
         loom_serve_text_heartbeat_is_pending(&service->heartbeat);
}

static bool loom_serve_text_is_active(void* self) {
  const loom_serve_text_service_t* service = self;
  if (loom_serve_text_has_work(service) || service->pool.trim.pending ||
      loom_serve_text_model_is_reclaiming(service->model) ||
      loom_serve_text_warmup_is_pending(
          loom_serve_text_model_warmup(service->model)) ||
      loom_serve_text_media_projector_is_pending(service->projector) ||
      service->control.consumer.self) {
    return true;
  }
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    if (service->sessions[i]->request.consumer.self) {
      return true;
    }
  }
  return false;
}

static iree_status_t loom_serve_text_advance_work(
    void* self, loom_runtime_service_flags_t flags, bool* out_progress) {
  loom_serve_text_service_t* service = self;
  *out_progress = false;
  loom_serve_text_pending_cancel_failed(service, out_progress);
  const bool cancelled_counts = loom_serve_text_input_count_cancel(
      &service->input_counts, service->cpu_work == TEXT_CPU_WORK_INPUT_COUNT,
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING),
      &service->telemetry);
  if (cancelled_counts) {
    *out_progress = true;
    loom_serve_text_pending_observe(service);
  }
  // Preparation borrows idle rows while an accepted epoch owns active rows.
  // Start that independent CPU loan before consuming epoch readiness, even if
  // the device has already signaled; collection waits for the shared source
  // invocation to return. Closed unborrowed requests were retired above.
  if ((service->completion.work == TEXT_WORK_EPOCH ||
       service->completion.work == TEXT_WORK_EPOCH_ALLOCATIONS) &&
      service->cpu_work == TEXT_CPU_WORK_NONE &&
      !iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    *out_progress |= loom_serve_text_begin_preparation(service);
    *out_progress |= loom_serve_text_begin_input_count(service);
    if (service->cpu_work != TEXT_CPU_WORK_NONE) {
      return iree_ok_status();
    }
  }
  bool yield_preparation = false;
  if (service->cpu_work != TEXT_CPU_WORK_NONE) {
    iree_status_t status = iree_ok_status();
    if (!loom_runtime_readiness_take(&service->readiness,
                                     &service->cpu_task.result, &status)) {
      return iree_ok_status();
    }
    const loom_serve_text_cpu_work_t work = service->cpu_work;
    service->cpu_work = TEXT_CPU_WORK_NONE;
    *out_progress = true;
    if (work == TEXT_CPU_WORK_PREPARE) {
      status = loom_serve_text_complete_preparation(service, flags, status);
      // Rejected/cancelled input leaves no prepared row. Offer already-ready
      // rows an epoch before another CPU borrower can delay their submission.
      yield_preparation = !service->pending.prepared.session;
    } else if (work == TEXT_CPU_WORK_INPUT_COUNT) {
      status = loom_serve_text_input_count_complete(
          &service->input_counts,
          iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING), status,
          &service->telemetry, &service->scratch);
      loom_serve_text_pending_observe(service);
      yield_preparation = true;
    }
    IREE_RETURN_IF_ERROR(status);
    if (work == TEXT_CPU_WORK_OUTPUT) {
      loom_serve_text_complete_output(service);
    } else if (work == TEXT_CPU_WORK_GROW) {
      if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
        loom_serve_text_service_capacity_discard(service);
      } else {
        IREE_RETURN_IF_ERROR(loom_serve_text_service_capacity_await(service));
      }
      yield_preparation = true;
    }
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_collect_reclaim(service, out_progress));
  if (service->completion.work != TEXT_WORK_NONE) {
    iree_status_t status = iree_ok_status();
    if (!loom_runtime_readiness_take(
            &service->readiness, &service->device_wait.wait.result, &status)) {
      return iree_ok_status();
    }
    const loom_serve_text_work_t work = service->completion.work;
    service->completion.work = TEXT_WORK_NONE;
    if (work != TEXT_WORK_EPOCH_ALLOCATIONS || !iree_status_is_ok(status)) {
      IREE_TRACE_SECTION_LEAVE(service->completion.section);
      IREE_TRACE(service->completion.section = 0);
    }
    *out_progress = true;
    IREE_RETURN_IF_ERROR(status);
    switch (work) {
      case TEXT_WORK_EPOCH_ALLOCATIONS:
        if (!iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
          status = loom_serve_text_submit_reclaim(service, out_progress);
        }
        if (iree_status_is_ok(status)) {
          status = loom_runtime_execution_await(&service->readiness,
                                                &service->completion.frontier,
                                                &service->device_wait);
        }
        if (iree_status_is_ok(status)) {
          service->completion.work = TEXT_WORK_EPOCH;
        } else {
          IREE_TRACE_SECTION_LEAVE(service->completion.section);
          IREE_TRACE(service->completion.section = 0);
        }
        break;
      case TEXT_WORK_EPOCH:
        status = loom_serve_text_complete_epoch(service, flags);
        break;
      case TEXT_WORK_CHECKPOINT:
        status = loom_serve_text_checkpoint_request_complete(
            &service->control, &service->checkpoints,
            iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING),
            &service->telemetry, &service->scratch,
            &service->pool.trim.pending);
        break;
      case TEXT_WORK_TRIM:
        status = loom_serve_text_complete_trim(service);
        break;
      case TEXT_WORK_GROW:
        loom_serve_text_service_capacity_publish(service);
        break;
      case TEXT_WORK_RESERVE:
        status = loom_serve_text_complete_reservation(service, flags);
        break;
      case TEXT_WORK_RETAIN:
        loom_serve_text_complete_retention(service);
        break;
      case TEXT_WORK_PREFIX: {
        const loom_service_text_prefix_record_t record = {
            .readiness_ns = iree_time_now() - service->completion.start_time,
            .capacity = service->prefixes.capacity,
            .endpoints = service->prefixes.count};
        loom_service_text_record(service->telemetry.stream,
                                 &LOOM_SERVICE_TEXT_PREFIX_CAPTURE, 0, &record,
                                 sizeof(record));
        loom_serve_text_prefix_entry_t* captured =
            service->prefix_disk.capturing_entry;
        loom_serve_text_session_t* ctx_session =
            service->prefix_disk.capturing_context_session;
        service->prefix_disk.capturing_entry = NULL;
        service->prefix_disk.capturing_context_session = NULL;
        bool started_disk_capture = false;
        bool already_persisted = false;
        if (!iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING) &&
            captured) {
          status = loom_serve_text_start_prefix_disk_capture(
              service, captured, &started_disk_capture, &already_persisted);
        }
        if (captured) {
          --captured->pending;
        }
        if (started_disk_capture) {
          service->prefix_disk.capturing_context_session = ctx_session;
          break;
        }
        if (!iree_status_is_ok(status)) {
          break;
        }
        if (already_persisted && ctx_session &&
            ctx_session->request.context_create) {
          ctx_session->request.context_create->persisted = true;
        }
        if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
          service->epoch.count = 0;
          service->prefix_capture_cursor = 0;
        } else if (service->epoch.count) {
          if (service->prefix_capture_cursor < service->epoch.count) {
            status = loom_serve_text_capture_prefix(service);
          }
          if (iree_status_is_ok(status) &&
              service->completion.work == TEXT_WORK_NONE) {
            loom_serve_text_begin_output(service);
          }
        }
        break;
      }
      case TEXT_WORK_PREFIX_DISK_CAPTURE: {
        loom_serve_text_prefix_entry_t* captured =
            service->prefix_disk.capturing_entry;
        loom_serve_text_session_t* ctx_session =
            service->prefix_disk.capturing_context_session;
        loom_runtime_snapshot_t* snapshot =
            service->prefix_disk.capturing_snapshot;
        const uint64_t supersede_id =
            service->prefix_disk.capturing_supersede_id;
        service->prefix_disk.capturing_entry = NULL;
        service->prefix_disk.capturing_context_session = NULL;
        service->prefix_disk.capturing_snapshot = NULL;
        service->prefix_disk.capturing_supersede_id = 0;
        if (captured) {
          --captured->pending;
        }
        if (!iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING) &&
            service->prefix_disk.store && captured && captured->state &&
            snapshot) {
          const uint32_t position =
              loom_serve_text_checkpoint_position(captured->state);
          if (position == captured->count) {
            const uint8_t* media_digests =
                captured->media.count
                    ? (const uint8_t*)iree_vm_buffer_const_data(
                          captured->media.storage)
                    : NULL;
            const bool enqueued =
                loom_serve_text_prefix_disk_store_enqueue_write_pinned(
                    service->prefix_disk.store, position,
                    loom_serve_text_checkpoint_source_position(captured->state),
                    captured->tail, captured->pinned, supersede_id,
                    captured->media.count, media_digests, captured->tokens,
                    snapshot);
            if (enqueued && ctx_session &&
                ctx_session->request.context_create) {
              ctx_session->request.context_create->persisted = true;
            }
          }
        }
        loom_runtime_snapshot_release(snapshot);
        if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
          service->epoch.count = 0;
          service->prefix_capture_cursor = 0;
        } else if (service->epoch.count) {
          if (service->prefix_capture_cursor < service->epoch.count) {
            status = loom_serve_text_capture_prefix(service);
          }
          if (iree_status_is_ok(status) &&
              service->completion.work == TEXT_WORK_NONE) {
            loom_serve_text_begin_output(service);
          }
        }
        break;
      }
      case TEXT_WORK_NONE:
        break;
    }
    IREE_RETURN_IF_ERROR(status);
    if (loom_serve_text_has_work(service)) {
      return iree_ok_status();
    }
  }
  if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    if (loom_serve_text_media_projector_is_pending(service->projector)) {
      return iree_ok_status();
    }
    *out_progress |= service->pending.count || service->control.consumer.self;
    for (iree_host_size_t i = 0; i < service->row_count; ++i) {
      *out_progress |= service->sessions[i]->request.consumer.self != NULL;
    }
    loom_serve_text_stop(service, iree_status_code(service->telemetry.failure));
    return iree_ok_status();
  }
  *out_progress |= loom_service_execution_reconfiguration_advance(
      service->reconfiguration, /*quiescent=*/true, /*stopping=*/false);
  // Release/suspend controls can free capacity for a stalled generation queue.
  // They run only after the previous epoch relinquishes its retained views.
  if (service->control.consumer.self &&
      !loom_serve_text_model_is_reclaiming(service->model)) {
    *out_progress = true;
    if (!service->control.consumer.is_open(service->control.consumer.self)) {
      loom_serve_text_checkpoint_request_abort(&service->control,
                                               &service->telemetry);
    } else {
      IREE_RETURN_IF_ERROR(loom_serve_text_submit_checkpoint(service));
    }
    if (loom_serve_text_has_work(service)) {
      return iree_ok_status();
    }
  }
  // Collection may have returned the selected candidate's last loan. Retire it
  // before another reservation without rescanning the unborrowed tails.
  if (service->pending.prepared.session &&
      !service->pending.prepared.request->consumer.vtable->is_open(
          service->pending.prepared.request->consumer.self)) {
    loom_serve_text_pending_cancel(service, service->pending.prepared.index);
    *out_progress = true;
  }
  // Another model may have completed requests or maintenance since the last
  // turn. Retry admission even without a service-local capacity event.
  const iree_host_size_t pending_count = service->pending.count;
  loom_serve_text_observe(service, "admit");
  iree_status_t status =
      loom_serve_text_admit_pending(service, flags, !yield_preparation);
  *out_progress |= pending_count != service->pending.count;
  if (loom_serve_text_has_work(service)) {
    *out_progress = true;
    return status;
  }
  loom_serve_ready_span_t* ready = service->ready;
  memset(ready, 0, service->row_count * sizeof(*ready));
  for (iree_host_size_t i = 0;
       i < service->row_count && iree_status_is_ok(status); ++i) {
    status = loom_serve_text_prepare_ready(service, service->sessions[i],
                                           out_progress, &ready[i]);
  }
  if (iree_status_is_ok(status) && service->pool.trim.pending &&
      !loom_serve_text_model_is_reclaiming(service->model)) {
    service->pool.trim.pending =
        loom_serve_text_model_prepare_reclaim(service->model);
  }
  if (iree_status_is_ok(status) && !loom_serve_text_has_work(service)) {
    if (service->scheduling.packing_mode ==
        LOOM_SERVICE_TEXT_PACKING_SEPARATE) {
      loom_serve_text_separate_ready(service, ready);
    }
    loom_serve_packed_span_t* spans = service->epoch.planning.scheduled;
    iree_host_size_t effective_span_capacity =
        service->scheduling.span_capacity;
    if (loom_serve_text_model_has_logit_mask(service->model)) {
      const loom_serve_text_logit_mask_layout_t layout =
          loom_serve_text_model_logit_mask_layout(service->model);
      if (layout.slot_capacity < effective_span_capacity) {
        for (iree_host_size_t r = 0; r < service->row_count; ++r) {
          if (ready[r].token_count &&
              service->sessions[r]->request.grammar_state) {
            effective_span_capacity = (iree_host_size_t)layout.slot_capacity;
            break;
          }
        }
      }
    }
    const loom_serve_packing_plan_t plan = loom_serve_pack_spans(
        service->row_count, ready, service->scheduling.token_capacity,
        effective_span_capacity, service->scheduling.chunk_size,
        service->cursor, spans);
    if (plan.span_count) {
      status = loom_serve_text_submit_epoch(service, &plan, spans, out_progress);
    } else if (yield_preparation) {
      // With no ready device work, rejection never stalls the remaining FIFO.
      *out_progress |= loom_serve_text_begin_preparation(service);
    }
  }
  if (iree_status_is_ok(status) && !loom_serve_text_has_work(service)) {
    status = loom_serve_text_submit_reclaim(service, out_progress);
  }
  if (!loom_serve_text_has_work(service)) {
    loom_serve_text_observe(service,
                            iree_status_is_ok(status) ? "idle" : "failed");
  }
  if (iree_status_is_ok(status)) {
    *out_progress |= loom_serve_text_begin_input_count(service);
  }
  return status;
}

static iree_status_t loom_serve_text_advance(void* self,
                                             loom_runtime_service_flags_t flags,
                                             bool* out_progress) {
  loom_serve_text_service_t* service = self;
  service->stopping |=
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
  if (service->stopping) {
    flags |= LOOM_RUNTIME_SERVICE_FLAG_STOPPING;
  }
  const bool image_progress = loom_service_finite_component_advance(
      service->image,
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  const bool configuration_progress =
      loom_service_execution_reconfiguration_advance(
          service->reconfiguration, /*quiescent=*/false,
          iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  iree_status_t status = loom_serve_text_heartbeat_advance(
      &service->heartbeat,
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING),
      out_progress);
  loom_serve_text_warmup_t* warmup =
      loom_serve_text_model_warmup(service->model);
  const bool was_loading = loom_serve_text_warmup_is_pending(warmup);
  loom_serve_text_warmup_poll(warmup);
  *out_progress |= was_loading && !loom_serve_text_warmup_is_pending(warmup);
  status = iree_status_join(status, loom_serve_text_warmup_status(warmup));
  if (!iree_status_is_ok(status)) {
    // Retain the cause before STOPPING can retire delivery receipts.
    flags |= LOOM_RUNTIME_SERVICE_FLAG_STOPPING;
    service->stopping = true;
    loom_serve_text_telemetry_fail(&service->telemetry, status);
  }
  bool projection_progress = false;
  iree_status_t projection_status = loom_serve_text_media_projector_advance(
      service->projector, flags, &projection_progress);
  if (!iree_status_is_ok(projection_status)) {
    flags |= LOOM_RUNTIME_SERVICE_FLAG_STOPPING;
    service->stopping = true;
    loom_serve_text_telemetry_fail(&service->telemetry, projection_status);
  }
  status = iree_status_join(status, projection_status);
  bool work_progress = false;
  iree_status_t work_status =
      loom_serve_text_advance_work(self, flags, &work_progress);
  if (iree_status_is_ok(work_status) &&
      !iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    work_status = loom_serve_text_media_lookahead(service, &work_progress);
  }
  // A new model failure needs another owner turn to stop a pending timer.
  *out_progress |= image_progress || projection_progress ||
                   configuration_progress || work_progress ||
                   !iree_status_is_ok(status) ||
                   !iree_status_is_ok(work_status);
  if (!iree_status_is_ok(work_status)) {
    service->stopping = true;
    loom_serve_text_telemetry_fail(&service->telemetry, work_status);
  }
  return iree_status_join(status, work_status);
}

static iree_status_t loom_serve_text_accept(
    void* self, loom_serve_http_connection_t* connection,
    const loom_serve_http_request_t* request,
    loom_runtime_service_flags_t flags) {
  loom_serve_text_service_t* service = self;
  const loom_serve_text_receipt_t receipt =
      loom_serve_text_telemetry_begin(&service->telemetry);
  if (service->stopping ||
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    service->stopping = true;
    return loom_serve_text_http_reject(
        &service->telemetry, connection, receipt, 503, "Service Unavailable",
        iree_make_status(IREE_STATUS_UNAVAILABLE, "text service is stopping"),
        service->host_allocator);
  }
  iree_status_t status =
      loom_serve_text_enqueue(service, connection, request, receipt);
  if (!iree_status_is_ok(status)) {
    service->stopping = true;
    loom_serve_text_telemetry_fail(&service->telemetry, status);
  }
  return status;
}

static iree_status_t loom_serve_text_open(
    void* self, loom_serve_text_request_t* request,
    loom_serve_text_stream_t** out_stream) {
  return loom_serve_text_service_try_open(self, request, out_stream);
}

static iree_status_t loom_serve_text_open_checkpoint(
    void* self, const loom_serve_text_checkpoint_request_t* request,
    loom_serve_text_checkpoint_control_t** out_control) {
  return loom_serve_text_service_try_open_checkpoint(self, request,
                                                     out_control);
}

static iree_status_t loom_serve_text_sample(
    void* self, loom_runtime_telemetry_sample_sink_t sink) {
  loom_serve_text_service_t* service = self;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_heartbeat_sample(&service->heartbeat, sink));
  if (service->scheduling.model_mode != LOOM_SERVE_TEXT_MODE_ENCODE) {
    iree_slim_mutex_lock(&service->heartbeat.mutex);
    const uint64_t agentic_values[] = {
        service->agentic.grammar_requests,
        service->agentic.grammar_steps,
        service->agentic.contexts_active,
        service->agentic.cache_breakpoints,
    };
    iree_slim_mutex_unlock(&service->heartbeat.mutex);
    static const loom_runtime_telemetry_metric_t agentic_fields[] = {
        {"grammar_requests", "requests", LOOM_RUNTIME_TELEMETRY_COUNTER},
        {"grammar_steps", "steps", LOOM_RUNTIME_TELEMETRY_COUNTER},
        {"contexts_active", "contexts", LOOM_RUNTIME_TELEMETRY_GAUGE},
        {"cache_breakpoints", "breakpoints", LOOM_RUNTIME_TELEMETRY_COUNTER},
    };
    _Static_assert(IREE_ARRAYSIZE(agentic_fields) ==
                       IREE_ARRAYSIZE(agentic_values),
                   "one value per agentic field");
    static const loom_runtime_telemetry_topic_t agentic_topic = {
        "agentic", 1, IREE_ARRAYSIZE(agentic_fields), agentic_fields};
    IREE_RETURN_IF_ERROR(sink.emit(sink.self, &agentic_topic, agentic_values));
  }
  if (!service->prefix_disk.store) {
    return iree_ok_status();
  }
  loom_serve_text_prefix_disk_stats_t stats = {0};
  loom_serve_text_prefix_disk_store_stats(service->prefix_disk.store, &stats);
  static const loom_runtime_telemetry_metric_t fields[] = {
      {"prefix_disk_hits", "hits", LOOM_RUNTIME_TELEMETRY_COUNTER},
      {"prefix_disk_misses", "misses", LOOM_RUNTIME_TELEMETRY_COUNTER},
      {"prefix_disk_writes", "writes", LOOM_RUNTIME_TELEMETRY_COUNTER},
      {"prefix_disk_writes_dropped", "writes", LOOM_RUNTIME_TELEMETRY_COUNTER},
      {"prefix_disk_evictions", "evictions", LOOM_RUNTIME_TELEMETRY_COUNTER},
      {"prefix_disk_errors", "errors", LOOM_RUNTIME_TELEMETRY_COUNTER},
      {"prefix_disk_read_bytes", "bytes", LOOM_RUNTIME_TELEMETRY_COUNTER},
      {"prefix_disk_write_bytes", "bytes", LOOM_RUNTIME_TELEMETRY_COUNTER},
      {"prefix_disk_entries", "entries", LOOM_RUNTIME_TELEMETRY_GAUGE},
      {"prefix_disk_bytes", "bytes", LOOM_RUNTIME_TELEMETRY_GAUGE},
  };
  const uint64_t values[] = {
      stats.hits,         stats.misses,         stats.writes,
      stats.writes_dropped, stats.evictions,    stats.errors,
      stats.read_bytes,   stats.write_bytes,    stats.entry_count,
      stats.stored_bytes,
  };
  _Static_assert(IREE_ARRAYSIZE(fields) == IREE_ARRAYSIZE(values),
                 "one value per prefix_disk field");
  static const loom_runtime_telemetry_topic_t topic = {
      "prefix_disk", 1, IREE_ARRAYSIZE(fields), fields};
  return sink.emit(sink.self, &topic, values);
}

static loom_service_snapshot_t loom_serve_text_snapshot(void* self) {
  loom_serve_text_service_t* service = self;
  const loom_service_text_statistics_t state =
      loom_serve_text_heartbeat_read(&service->heartbeat);
  const iree_time_t now = iree_time_now();
  const char* image_phase =
      loom_serve_text_media_projector_phase(service->projector);
  const bool active_control = service->control.consumer.self &&
                              service->completion.work == TEXT_WORK_CHECKPOINT;
  const bool active_count = service->cpu_work == TEXT_CPU_WORK_INPUT_COUNT;
  iree_time_t queued_arrival =
      service->pending.count ? service->pending.values[0]->receipt.arrival_time
                             : IREE_TIME_INFINITE_FUTURE;
  iree_time_t active_arrival = state.active_rows ? state.oldest_active_arrival
                                                 : IREE_TIME_INFINITE_FUTURE;
  if (service->control.consumer.self) {
    if (active_control) {
      active_arrival =
          iree_min(active_arrival, service->control.receipt.arrival_time);
    } else {
      queued_arrival =
          iree_min(queued_arrival, service->control.receipt.arrival_time);
    }
  }
  if (active_count) {
    active_arrival = iree_min(
        active_arrival, service->input_counts.requests[0].receipt.arrival_time);
  }
  if (service->input_counts.count > (iree_host_size_t)active_count) {
    queued_arrival = iree_min(
        queued_arrival,
        service->input_counts.requests[active_count].receipt.arrival_time);
  }
  return (loom_service_snapshot_t){
      .phase = image_phase && !strcmp(state.phase, "idle") ? image_phase
                                                           : state.phase,
      .queued_requests = service->pending.count +
                         (service->control.consumer.self && !active_control) +
                         service->input_counts.count - active_count,
      .active_requests = state.active_rows + active_control + active_count,
      .oldest_queued_age = queued_arrival == IREE_TIME_INFINITE_FUTURE
                               ? 0
                               : now - queued_arrival,
      .oldest_active_age = active_arrival == IREE_TIME_INFINITE_FUTURE
                               ? 0
                               : now - active_arrival};
}

static bool loom_serve_text_request_at(
    void* self, iree_host_size_t index,
    loom_service_request_snapshot_t* out_snapshot) {
  const loom_serve_text_service_t* service = self;
  if (index < service->pending.count) {
    const loom_serve_text_pending_request_t* pending =
        service->pending.values[index];
    *out_snapshot = (loom_service_request_snapshot_t){
        .id = pending->receipt.serial,
        .phase = "queued",
        .arrival_time = pending->receipt.arrival_time,
        .counters = {.requests = 1}};
  } else if (index - service->pending.count < service->row_count) {
    *out_snapshot = loom_serve_text_session_request_snapshot(
        service->sessions[index - service->pending.count]);
  } else if (index - service->pending.count == service->row_count) {
    *out_snapshot = (loom_service_request_snapshot_t){
        .id = service->control.consumer.self ? service->control.receipt.serial
                                             : 0,
        .phase = "control",
        .arrival_time = service->control.receipt.arrival_time,
        .counters = {.requests = 1}};
  } else if (index - service->pending.count - service->row_count - 1 <
             service->input_counts.count) {
    const iree_host_size_t query_index =
        index - service->pending.count - service->row_count - 1;
    const loom_serve_text_input_count_request_t* query =
        &service->input_counts.requests[query_index];
    *out_snapshot = (loom_service_request_snapshot_t){
        .id = query->receipt.serial,
        .phase =
            query_index == 0 && service->cpu_work == TEXT_CPU_WORK_INPUT_COUNT
                ? "count_input"
                : "queued",
        .arrival_time = query->receipt.arrival_time,
        .counters = {.requests = 1}};
  } else {
    return false;
  }
  return true;
}

static bool loom_serve_text_session_at(
    void* self, iree_host_size_t index,
    loom_service_session_snapshot_t* out_snapshot) {
  const loom_serve_text_service_t* service = self;
  return loom_serve_text_session_cache_inspect(
      &service->cache, service->row_count, service->sessions, index,
      out_snapshot);
}

loom_serve_service_t loom_serve_text_service_interface(
    loom_serve_text_service_t* service) {
  static const loom_runtime_service_vtable_t vtable = {
      .set_observer = loom_serve_text_set_observer,
      .has_requests = loom_serve_text_has_requests,
      .is_pending = loom_serve_text_is_pending,
      .is_active = loom_serve_text_is_active,
      .advance = loom_serve_text_advance,
  };
  static const iree_string_view_t modalities[] = {IREE_SVL("text")};
  static const iree_string_view_t image_modalities[] = {IREE_SVL("text"),
                                                        IREE_SVL("image")};
  static const iree_string_view_t token_modalities[] = {IREE_SVL("tokens")};
  static const iree_string_view_t activation_modalities[] = {
      IREE_SVL("activations")};
  const bool encodes =
      service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE;
  const loom_serve_media_image_codec_t* const* codecs = NULL;
  const bool images =
      service->image &&
      loom_serve_text_model_chat_policy(service->model)->images.maximum_count &&
      loom_serve_media_image_codecs(&codecs);
  return (loom_serve_service_t){
      .name = service->name,
      .runtime = {.self = service, .vtable = &vtable},
      .accept = loom_serve_text_accept,
      .try_open_text = encodes ? NULL : loom_serve_text_open,
      .try_open_text_checkpoint = loom_serve_text_open_checkpoint,
      .tokenizer = loom_serve_text_model_tokenizer(service->model),
      .kind = encodes ? LOOM_SERVICE_KIND_SEQUENCE : LOOM_SERVICE_KIND_TEXT,
      .endpoint = loom_serve_service_endpoint(
          encodes ? LOOM_SERVICE_KIND_SEQUENCE : LOOM_SERVICE_KIND_TEXT),
      .capabilities =
          {.input_modalities = {images ? IREE_ARRAYSIZE(image_modalities)
                                       : IREE_ARRAYSIZE(modalities),
                                images    ? image_modalities
                                : encodes ? token_modalities
                                          : modalities},
           .output_modalities = {IREE_ARRAYSIZE(modalities),
                                 encodes ? activation_modalities : modalities},
           .context_length = service->scheduling.context_capacity,
           .max_output_tokens =
               encodes ? 0 : service->scheduling.context_capacity,
           .input_token_count = !encodes,
           .reasoning = encodes
                            ? (loom_serve_reasoning_t){0}
                            : loom_serve_text_model_chat_policy(service->model)
                                  ->reasoning},
      .snapshot = loom_serve_text_snapshot,
      .inspection = {.request_at = loom_serve_text_request_at,
                     .session_at = loom_serve_text_session_at},
      .reconfiguration = loom_service_execution_reconfiguration_interface(
          service->reconfiguration),
      .telemetry = {.stream = service->telemetry.stream,
                    .counters = &service->telemetry.counters,
                    .latency = &service->telemetry.latency,
                    .sample = loom_serve_text_sample}};
}
