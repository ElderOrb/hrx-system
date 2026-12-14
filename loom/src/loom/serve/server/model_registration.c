// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/model_registration.h"

#include <stdlib.h>
#include <string.h>

#if !defined(IREE_PLATFORM_WINDOWS)
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif  // !IREE_PLATFORM_WINDOWS

#include "iree/base/internal/path.h"
#include "loom/model/card.h"
#include "loom/runtime/program/sources.h"
#include "loom/runtime/storage/memory.h"
#include "loom/runtime/wake.h"
#include "loom/serve/service/finite/http.h"
#include "loom/serve/service/image/model.h"
#include "loom/serve/service/image/service.h"
#include "loom/serve/service/recognition/model.h"
#include "loom/serve/service/recognition/service.h"
#include "loom/serve/service/speech/model.h"
#include "loom/serve/service/speech/service.h"
#include "loom/serve/service/speech/voice_load.h"
#include "loom/serve/service/text/cache_policy.h"
#include "loom/serve/service/text/service.h"
#include "loom/service/finite/component.h"
#include "loom/service/finite/decision/protocol.h"
#include "loom/service/finite/embedding/protocol.h"
#include "loom/service/finite/model.h"
#include "loom/service/finite/registration.h"
#include "loom/service/finite/service.h"
#include "loom/util/digest.h"
#include "loomc/source.h"

static loom_serve_registration_parameters_t
loom_serve_registration_prepared_parameters(
    loom_runtime_residency_snapshot_t parameters) {
  return (loom_serve_registration_parameters_t){
      .phase = "ready",
      .prepared = true,
      .deactivatable = parameters.elastic,
      .parameters = parameters};
}

static iree_status_t loom_serve_model_finite_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_service_finite_service_t* service = NULL;
  iree_status_t status = loom_service_finite_registration_prepare(
      self,
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL)
          ? LOOM_SERVICE_FINITE_LOAD_FLAG_CANCEL
          : 0,
      out_complete, &service, out_report);
  if (iree_status_is_ok(status) && *out_complete) {
    *out_service = loom_serve_finite_http_interface(service);
  }
  return status;
}

static iree_status_t loom_serve_model_finite_retire(void* self,
                                                    bool* out_complete) {
  return loom_service_finite_registration_retire(self, out_complete);
}

static void loom_serve_model_finite_destroy(void* self) {
  loom_service_finite_registration_free(self);
}

static loom_serve_registration_parameters_t loom_serve_model_finite_parameters(
    void* self, loom_serve_model_component_t component) {
  return loom_serve_registration_prepared_parameters(
      loom_service_finite_registration_parameters(self));
}

static void loom_serve_model_finite_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_service_finite_registration_set_pinned(self, pinned);
}

static iree_status_t loom_serve_model_finite_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  return loom_service_finite_registration_deactivate(self, out_complete);
}

static iree_status_t loom_serve_model_finite_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  *out_component_status = iree_ok_status();
  return loom_service_finite_registration_activate(self, flags, out_phase);
}

static iree_status_t loom_serve_finite_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  const loom_service_finite_model_options_t model_options = {
      .sources = configuration->sources,
      .asset_directory = configuration->assets,
      .options = configuration->options,
      .specialization_cache = configuration->specialization_cache};
  const loom_service_finite_registration_options_t service_options = {
      .protocol = configuration->kind == LOOM_SERVICE_KIND_EMBEDDING
                      ? loom_service_embedding_protocol()
                      : loom_service_decision_protocol(),
      .name = configuration->name,
      .capacity = configuration->pending_requests,
      .variant_capacity = configuration->variant_capacity,
      .heartbeat_interval = options->heartbeat_interval,
      .stream = stream};
  loom_service_finite_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(loom_service_finite_registration_allocate(
      loom_runtime_device_group_at(options->device_group,
                                   configuration->device_index),
      loom_runtime_device_group_pool_at(options->device_group,
                                        configuration->pool_index),
      &model_options, &service_options, observer, host_allocator,
      &registration));
  *out_registration = (loom_serve_registration_t){
      .self = registration,
      .prepare = loom_serve_model_finite_prepare,
      .retire = loom_serve_model_finite_retire,
      .parameters = loom_serve_model_finite_parameters,
      .set_pinned = loom_serve_model_finite_set_pinned,
      .activate = loom_serve_model_finite_activate,
      .deactivate = loom_serve_model_finite_deactivate,
      .destroy = loom_serve_model_finite_destroy};
  return iree_ok_status();
}

typedef struct loom_serve_image_registration_t {
  // Allocator owning this operation, independent of model allocations.
  iree_allocator_t host_allocator;
  // Borrowed server capabilities and reporting policy.
  const loom_serve_model_registration_options_t* options;
  // Borrowed device resolved at declaration admission, alive through
  // retirement.
  loom_runtime_device_t* device;
  // Borrowed immutable declaration owned by the stable registration slot.
  const loom_serve_model_configuration_t* configuration;
  // Owner scheduling callback, never an inline model operation.
  loom_runtime_wake_callback_t observer;
  // Borrowed registration-wide history, published only by this shared owner.
  loom_runtime_telemetry_stream_t* stream;
  // Owned unstarted/live/terminal source load, consumed before publication.
  loom_serve_image_load_t* load;
  // Owned prepared model, retained through actual consumer retirement.
  loom_serve_image_model_t* model;
  // Owned HTTP service, destroyed after CPU and external borrowers retire.
  loom_serve_image_service_t* service;
  // Explicit warmup, joined before service/model retirement.
  loom_runtime_activation_t* activation;
  // Model consumers have been relinquished with an ownership wake installed.
  bool retiring;
} loom_serve_image_registration_t;

static iree_status_t loom_serve_image_registration_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_serve_image_registration_t* registration = self;
  iree_status_t status = loom_serve_image_load_advance(
      registration->load,
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL)
          ? LOOM_SERVE_IMAGE_LOAD_FLAG_CANCEL
          : 0,
      out_complete);
  if (!*out_complete) {
    return status;
  }
  *out_report = *loom_serve_image_load_report(registration->load);
  if (iree_status_is_ok(status)) {
    registration->model = loom_serve_image_load_take_model(registration->load);
    status = loom_serve_image_load_free(registration->load);
    if (iree_status_is_ok(status)) {
      registration->load = NULL;
    }
  }
  if (iree_status_is_ok(status)) {
    const loom_serve_model_configuration_t* configuration =
        registration->configuration;
    const loom_serve_image_service_options_t service_options = {
        .name = configuration->name,
        .width = configuration->image.width,
        .height = configuration->image.height,
        .pending_capacity = configuration->pending_requests,
        .variant_capacity = configuration->variant_capacity,
        .heartbeat_interval = registration->options->heartbeat_interval};
    status = loom_serve_image_service_allocate(
        loom_runtime_device_host(registration->device),
        loom_serve_image_model_generator(registration->model), &service_options,
        registration->stream, registration->host_allocator,
        &registration->service);
  }
  if (iree_status_is_ok(status)) {
    *out_service = loom_serve_image_service_interface(registration->service);
  }
  return status;
}

static iree_status_t loom_serve_image_registration_retire(void* self,
                                                          bool* out_complete) {
  loom_serve_image_registration_t* registration = self;
  *out_complete = true;
  if (registration->load) {
    IREE_RETURN_IF_ERROR(loom_serve_image_load_free(registration->load));
    registration->load = NULL;
  }
  loom_serve_image_service_free(registration->service);
  registration->service = NULL;
  if (registration->model && !registration->retiring) {
    loom_serve_image_model_retire(registration->model,
                                  registration->observer.wake,
                                  registration->observer.user_data);
    registration->retiring = true;
  }
  if (!loom_serve_image_model_is_retired(registration->model)) {
    *out_complete = false;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_image_model_free_retired(registration->model));
  registration->model = NULL;
  return iree_ok_status();
}

static void loom_serve_image_registration_destroy(void* self) {
  loom_serve_image_registration_t* registration = self;
  iree_allocator_free(registration->host_allocator, registration);
}

static loom_serve_registration_parameters_t
loom_serve_image_registration_parameters(
    void* self, loom_serve_model_component_t component) {
  loom_serve_image_registration_t* registration = self;
  return loom_serve_registration_prepared_parameters(
      loom_serve_image_model_parameters(registration->model));
}

static void loom_serve_image_registration_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_serve_image_registration_t* registration = self;
  loom_serve_image_model_set_pinned(registration->model, pinned);
}

static iree_status_t loom_serve_image_registration_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  loom_serve_image_registration_t* registration = self;
  return loom_serve_image_model_deactivate(registration->model, out_complete);
}

static iree_status_t loom_serve_image_registration_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  *out_component_status = iree_ok_status();
  loom_serve_image_registration_t* registration = self;
  return loom_runtime_activation_poll(
      &registration->activation,
      loom_serve_image_model_residency(registration->model),
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(registration->device)),
      registration->observer.wake, registration->observer.user_data, flags,
      registration->host_allocator, out_phase);
}

static iree_status_t loom_serve_image_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  loom_serve_image_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*registration), (void**)&registration));
  registration->host_allocator = host_allocator;
  registration->options = options;
  registration->device = loom_runtime_device_group_at(
      options->device_group, configuration->device_index);
  loom_runtime_pool_t* pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->pool_index);
  registration->configuration = configuration;
  registration->observer = observer;
  registration->stream = stream;
  const loom_serve_image_model_options_t model_options = {
      .sources = configuration->sources,
      .checkpoint_directory = configuration->image.checkpoint,
      .adapter_path = configuration->image.adapter,
      .options = configuration->options,
      .height = configuration->image.height,
      .width = configuration->image.width,
      .text_tokens = configuration->image.text_tokens,
      .command_quantum = configuration->image.command_quantum,
      .specialization_cache = configuration->specialization_cache};
  iree_status_t status = loom_serve_image_load_allocate(
      registration->device, pool, &model_options, observer.wake,
      observer.user_data, host_allocator, &registration->load);
  if (iree_status_is_ok(status)) {
    *out_registration = (loom_serve_registration_t){
        .self = registration,
        .prepare = loom_serve_image_registration_prepare,
        .retire = loom_serve_image_registration_retire,
        .parameters = loom_serve_image_registration_parameters,
        .set_pinned = loom_serve_image_registration_set_pinned,
        .activate = loom_serve_image_registration_activate,
        .deactivate = loom_serve_image_registration_deactivate,
        .destroy = loom_serve_image_registration_destroy};
  } else {
    iree_allocator_free(host_allocator, registration);
  }
  return status;
}

typedef struct loom_serve_speech_registration_t {
  // Allocator owning this operation, independent of model allocations.
  iree_allocator_t host_allocator;
  // Borrowed server capabilities and reporting policy.
  const loom_serve_model_registration_options_t* options;
  // Borrowed device resolved at declaration admission, alive through
  // retirement.
  loom_runtime_device_t* device;
  // Borrowed immutable declaration owned by the stable registration slot.
  const loom_serve_model_configuration_t* configuration;
  // Owner scheduling callback, never an inline model operation.
  loom_runtime_wake_callback_t observer;
  // Borrowed registration-wide history, published only by this shared owner.
  loom_runtime_telemetry_stream_t* stream;
  // Owned unstarted/live/terminal source load, consumed before publication.
  loom_serve_speech_load_t* load;
  // Owned prepared model, retained through actual consumer retirement.
  loom_serve_speech_model_t* model;
  // Owned HTTP service, destroyed after CPU and external borrowers retire.
  loom_serve_speech_service_t* service;
  // Original card recordings, joined before publication or retirement.
  loom_serve_speech_voice_load_t* voices;
  // Explicit warmup, joined before service/model retirement.
  loom_runtime_activation_t* activation;
  // Model consumers have been relinquished with an ownership wake installed.
  bool retiring;
} loom_serve_speech_registration_t;

static iree_status_t loom_serve_speech_registration_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_serve_speech_registration_t* registration = self;
  const bool cancel =
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL);
  *out_complete = false;
  iree_status_t status = iree_ok_status();
  if (registration->load) {
    bool loaded = false;
    status = loom_serve_speech_load_advance(
        registration->load, cancel ? LOOM_SERVE_SPEECH_LOAD_FLAG_CANCEL : 0,
        &loaded);
    if (!loaded) {
      return status;
    }
    *out_report = *loom_serve_speech_load_report(registration->load);
    if (iree_status_is_ok(status)) {
      registration->model =
          loom_serve_speech_load_take_model(registration->load);
      status = loom_serve_speech_load_free(registration->load);
      if (iree_status_is_ok(status)) {
        registration->load = NULL;
      }
    }
    if (iree_status_is_ok(status)) {
      const loom_serve_model_configuration_t* configuration =
          registration->configuration;
      const loom_serve_speech_service_options_t service_options = {
          .name = configuration->name,
          .pending_capacity = configuration->pending_requests,
          .heartbeat_interval = registration->options->heartbeat_interval};
      status = loom_serve_speech_service_allocate(
          loom_runtime_device_host(registration->device),
          loom_serve_speech_model_generator(registration->model),
          &service_options, registration->stream, registration->host_allocator,
          &registration->service);
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_speech_voice_load_allocate(
          loom_runtime_device_host(registration->device),
          &registration->configuration->sources, registration->service,
          registration->observer, registration->host_allocator,
          &registration->voices);
    }
    if (!iree_status_is_ok(status)) {
      *out_complete = true;
      return status;
    }
  }
  status = loom_serve_speech_voice_load_advance(registration->voices, cancel,
                                                out_complete);
  if (*out_complete) {
    loom_serve_speech_voice_load_free(registration->voices);
    registration->voices = NULL;
    if (iree_status_is_ok(status)) {
      *out_service = loom_serve_speech_service_interface(registration->service);
    }
  }
  return status;
}

static iree_status_t loom_serve_speech_registration_retire(void* self,
                                                           bool* out_complete) {
  loom_serve_speech_registration_t* registration = self;
  *out_complete = true;
  if (registration->load) {
    IREE_RETURN_IF_ERROR(loom_serve_speech_load_free(registration->load));
    registration->load = NULL;
  }
  loom_serve_speech_service_free(registration->service);
  registration->service = NULL;
  if (registration->model && !registration->retiring) {
    loom_serve_speech_model_retire(registration->model,
                                   registration->observer.wake,
                                   registration->observer.user_data);
    registration->retiring = true;
  }
  if (!loom_serve_speech_model_is_retired(registration->model)) {
    *out_complete = false;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_speech_model_free_retired(registration->model));
  registration->model = NULL;
  return iree_ok_status();
}

static void loom_serve_speech_registration_destroy(void* self) {
  loom_serve_speech_registration_t* registration = self;
  iree_allocator_free(registration->host_allocator, registration);
}

static loom_serve_registration_parameters_t
loom_serve_speech_registration_parameters(
    void* self, loom_serve_model_component_t component) {
  loom_serve_speech_registration_t* registration = self;
  return loom_serve_registration_prepared_parameters(
      loom_runtime_residency_snapshot(
          loom_serve_speech_model_residency(registration->model)));
}

static void loom_serve_speech_registration_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_serve_speech_registration_t* registration = self;
  loom_runtime_residency_set_pinned(
      loom_serve_speech_model_residency(registration->model), pinned);
}

static iree_status_t loom_serve_speech_registration_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  loom_serve_speech_registration_t* registration = self;
  return loom_runtime_residency_deactivate(
      loom_serve_speech_model_residency(registration->model), out_complete);
}

static iree_status_t loom_serve_speech_registration_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  *out_component_status = iree_ok_status();
  loom_serve_speech_registration_t* registration = self;
  return loom_runtime_activation_poll(
      &registration->activation,
      loom_serve_speech_model_residency(registration->model),
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(registration->device)),
      registration->observer.wake, registration->observer.user_data, flags,
      registration->host_allocator, out_phase);
}

static iree_status_t loom_serve_speech_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  loom_serve_speech_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*registration), (void**)&registration));
  registration->host_allocator = host_allocator;
  registration->options = options;
  registration->device = loom_runtime_device_group_at(
      options->device_group, configuration->device_index);
  loom_runtime_pool_t* pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->pool_index);
  registration->configuration = configuration;
  registration->observer = observer;
  registration->stream = stream;
  const loom_serve_speech_model_options_t model_options = {
      .sources = configuration->sources,
      .asset_directory = configuration->assets,
      .options = configuration->options};
  iree_status_t status = loom_serve_speech_load_allocate(
      registration->device, pool, &model_options, observer.wake,
      observer.user_data, host_allocator, &registration->load);
  if (iree_status_is_ok(status)) {
    *out_registration = (loom_serve_registration_t){
        .self = registration,
        .prepare = loom_serve_speech_registration_prepare,
        .retire = loom_serve_speech_registration_retire,
        .parameters = loom_serve_speech_registration_parameters,
        .set_pinned = loom_serve_speech_registration_set_pinned,
        .activate = loom_serve_speech_registration_activate,
        .deactivate = loom_serve_speech_registration_deactivate,
        .destroy = loom_serve_speech_registration_destroy};
  } else {
    iree_allocator_free(host_allocator, registration);
  }
  return status;
}

typedef struct loom_serve_recognition_registration_t {
  // Allocator owning this operation, independent of model allocations.
  iree_allocator_t host_allocator;
  // Borrowed device resolved at declaration admission, alive through
  // retirement.
  loom_runtime_device_t* device;
  // Borrowed immutable declaration owned by the stable registration slot.
  const loom_serve_model_configuration_t* configuration;
  // Owner scheduling callback, never an inline model operation.
  loom_runtime_wake_callback_t observer;
  // Borrowed registration-wide history, published only by this shared owner.
  loom_runtime_telemetry_stream_t* stream;
  // Owned unstarted/live/terminal source load, consumed before publication.
  loom_serve_recognition_load_t* load;
  // Owned prepared model, retained through actual consumer retirement.
  loom_serve_recognition_model_t* model;
  // Owned native/HTTP service, destroyed after CPU and external borrowers
  // retire.
  loom_serve_recognition_service_t* service;
  // Explicit warmup, joined before service/model retirement.
  loom_runtime_activation_t* activation;
  // Model consumers have been relinquished with an ownership wake installed.
  bool retiring;
} loom_serve_recognition_registration_t;

static iree_status_t loom_serve_recognition_registration_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_serve_recognition_registration_t* registration = self;
  iree_status_t status = loom_serve_recognition_load_advance(
      registration->load,
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL)
          ? LOOM_SERVE_RECOGNITION_LOAD_FLAG_CANCEL
          : 0,
      out_complete);
  if (!*out_complete) {
    return status;
  }
  *out_report = *loom_serve_recognition_load_report(registration->load);
  if (iree_status_is_ok(status)) {
    registration->model =
        loom_serve_recognition_load_take_model(registration->load);
    status = loom_serve_recognition_load_free(registration->load);
    if (iree_status_is_ok(status)) {
      registration->load = NULL;
    }
  }
  if (iree_status_is_ok(status)) {
    const loom_serve_model_configuration_t* configuration =
        registration->configuration;
    const loom_serve_recognition_service_options_t service_options = {
        .name = configuration->name,
        .kind = configuration->kind,
        .pending_capacity = configuration->pending_requests,
        .request_limit = 64 * 1024,
        .document_limit = 1024 * 1024,
        .decode_frames = 4096,
        .conversion_limit = 8 * 1024 * 1024};
    status = loom_serve_recognition_service_allocate(
        loom_runtime_device_host(registration->device),
        loom_serve_recognition_model_generator(registration->model),
        &service_options, registration->stream, registration->host_allocator,
        &registration->service);
  }
  if (iree_status_is_ok(status)) {
    *out_service =
        loom_serve_recognition_service_interface(registration->service);
  }
  return status;
}

static iree_status_t loom_serve_recognition_registration_retire(
    void* self, bool* out_complete) {
  loom_serve_recognition_registration_t* registration = self;
  *out_complete = true;
  if (registration->load) {
    IREE_RETURN_IF_ERROR(loom_serve_recognition_load_free(registration->load));
    registration->load = NULL;
  }
  loom_serve_recognition_service_free(registration->service);
  registration->service = NULL;
  if (registration->model && !registration->retiring) {
    loom_serve_recognition_model_retire(registration->model,
                                        registration->observer.wake,
                                        registration->observer.user_data);
    registration->retiring = true;
  }
  if (!loom_serve_recognition_model_is_retired(registration->model)) {
    *out_complete = false;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_recognition_model_free_retired(registration->model));
  registration->model = NULL;
  return iree_ok_status();
}

static void loom_serve_recognition_registration_destroy(void* self) {
  loom_serve_recognition_registration_t* registration = self;
  iree_allocator_free(registration->host_allocator, registration);
}

static loom_serve_registration_parameters_t
loom_serve_recognition_registration_parameters(
    void* self, loom_serve_model_component_t component) {
  loom_serve_recognition_registration_t* registration = self;
  return loom_serve_registration_prepared_parameters(
      loom_runtime_residency_snapshot(
          loom_serve_recognition_model_residency(registration->model)));
}

static void loom_serve_recognition_registration_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_serve_recognition_registration_t* registration = self;
  loom_runtime_residency_set_pinned(
      loom_serve_recognition_model_residency(registration->model), pinned);
}

static iree_status_t loom_serve_recognition_registration_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  loom_serve_recognition_registration_t* registration = self;
  return loom_runtime_residency_deactivate(
      loom_serve_recognition_model_residency(registration->model),
      out_complete);
}

static iree_status_t loom_serve_recognition_registration_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  *out_component_status = iree_ok_status();
  loom_serve_recognition_registration_t* registration = self;
  return loom_runtime_activation_poll(
      &registration->activation,
      loom_serve_recognition_model_residency(registration->model),
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(registration->device)),
      registration->observer.wake, registration->observer.user_data, flags,
      registration->host_allocator, out_phase);
}

static iree_status_t loom_serve_recognition_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  loom_serve_recognition_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*registration), (void**)&registration));
  registration->host_allocator = host_allocator;
  registration->device = loom_runtime_device_group_at(
      options->device_group, configuration->device_index);
  loom_runtime_pool_t* pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->pool_index);
  registration->configuration = configuration;
  registration->observer = observer;
  registration->stream = stream;
  const loom_serve_recognition_model_options_t model_options = {
      .sources = configuration->sources,
      .asset_directory = configuration->assets,
      .options = configuration->options};
  iree_status_t status = loom_serve_recognition_load_allocate(
      registration->device, pool, &model_options, observer.wake,
      observer.user_data, host_allocator, &registration->load);
  if (iree_status_is_ok(status)) {
    *out_registration = (loom_serve_registration_t){
        .self = registration,
        .prepare = loom_serve_recognition_registration_prepare,
        .retire = loom_serve_recognition_registration_retire,
        .parameters = loom_serve_recognition_registration_parameters,
        .set_pinned = loom_serve_recognition_registration_set_pinned,
        .activate = loom_serve_recognition_registration_activate,
        .deactivate = loom_serve_recognition_registration_deactivate,
        .destroy = loom_serve_recognition_registration_destroy};
  } else {
    iree_allocator_free(host_allocator, registration);
  }
  return status;
}

typedef struct loom_serve_text_registration_t {
  // Allocator owning this registration and its load operation.
  iree_allocator_t host_allocator;
  // Borrowed server capabilities and reporting policy.
  const loom_serve_model_registration_options_t* options;
  // Borrowed device resolved at declaration admission, alive through
  // retirement.
  loom_runtime_device_t* device;
  // Immutable declaration retained by the stable registry slot.
  const loom_serve_model_configuration_t* configuration;
  // Owner scheduling callback; no destruction occurs on its calling thread.
  loom_runtime_wake_callback_t observer;
  // Registration-wide history retained beyond service retirement.
  loom_runtime_telemetry_stream_t* stream;
  // Owned preparation operation, transferred on every terminal outcome.
  loom_serve_text_load_t* load;
  // Partial or prepared model retained through actual consumer retirement.
  loom_serve_text_model_t* model;
  // Owned dormant/on-demand image model, independent of text residency.
  loom_service_finite_component_t* image;
  // Service borrowing model state until all protocol claims are resolved.
  loom_serve_text_service_t* service;
  // Explicit warmup, joined before service/model retirement.
  loom_runtime_activation_t* activation;
  // Model consumers have relinquished views with an ownership wake installed.
  bool retiring;
} loom_serve_text_registration_t;

static iree_status_t loom_serve_text_registration_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_serve_text_registration_t* registration = self;
  loom_serve_text_load_flags_t load_flags = 0;
  if (iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL)) {
    load_flags |= LOOM_SERVE_TEXT_LOAD_FLAG_CANCEL;
  }
  if (iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_DEMAND)) {
    load_flags |= LOOM_SERVE_TEXT_LOAD_FLAG_DEMAND;
  }
  iree_status_t status = loom_serve_text_load_advance(registration->load,
                                                      load_flags, out_complete);
  if (!*out_complete) {
    return status;
  }
  *out_report = *loom_serve_text_load_report(registration->load);
  registration->model = loom_serve_text_load_take_model(registration->load);
  loom_serve_text_load_free(registration->load);
  registration->load = NULL;
  if (iree_status_is_ok(status)) {
    const loom_serve_model_configuration_t* configuration =
        registration->configuration;
    const loom_serve_text_configuration_t* text = &configuration->text;
    const loom_serve_text_cache_selection_t cache =
        loom_serve_text_model_cache_selection(registration->model);
    loom_serve_text_service_options_t options = {
        .name = configuration->name,
        .image = registration->image,
        .row_count = text->rows,
        .max_sessions = text->max_sessions,
        .variant_capacity = configuration->variant_capacity,
        .chunk_size = text->prefill_capacity,
        .default_max_tokens = text->max_tokens,
        .pending_capacity = configuration->pending_requests,
        .session_cache_capacity = cache.session_capacity,
        .prefix_cache_capacity = cache.prefix_capacity,
        .admission_overtakes = text->admission_overtakes,
        .heartbeat_interval = registration->options->heartbeat_interval,
        .schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
        .packing_mode = LOOM_SERVICE_TEXT_PACKING_MIXED,
        .continuation_epochs = text->continuation_epochs,
        .prefix_disk = loom_serve_text_merge_prefix_disk_options(
            &registration->options->prefix_disk, text)};
    if (options.prefix_disk.directory.size && cache.prefix_capacity &&
        configuration->kind != LOOM_SERVICE_KIND_SEQUENCE) {
      uint8_t storage_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES];
      loom_serve_text_model_storage_fingerprint(registration->model,
                                                storage_fingerprint);
      status = loom_serve_text_compute_model_fingerprint(
          storage_fingerprint, configuration, registration->host_allocator,
          options.model_fingerprint);
      if (iree_status_is_ok(status)) {
        options.has_model_fingerprint = true;
      }
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_text_service_allocate(
          registration->model, &options, registration->stream,
          registration->host_allocator, &registration->service);
    }
  }
  if (iree_status_is_ok(status)) {
    *out_service = loom_serve_text_service_interface(registration->service);
  }
  return status;
}

static iree_status_t loom_serve_text_registration_retire(void* self,
                                                         bool* out_complete) {
  loom_serve_text_registration_t* registration = self;
  *out_complete = true;
  loom_serve_text_service_free(registration->service, IREE_STATUS_OK);
  registration->service = NULL;
  // Join one retirement domain before arming the other so a terminal cleanup
  // error leaves no outstanding callback on the retained registration.
  IREE_RETURN_IF_ERROR(
      loom_service_finite_component_retire(registration->image, out_complete));
  if (!*out_complete) {
    return iree_ok_status();
  }
  loom_service_finite_component_free(registration->image);
  registration->image = NULL;
  if (registration->model && !registration->retiring) {
    loom_serve_text_model_retire(registration->model,
                                 registration->observer.wake,
                                 registration->observer.user_data);
    registration->retiring = true;
  }
  if (!loom_serve_text_model_is_retired(registration->model)) {
    *out_complete = false;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_model_free_retired(registration->model));
  registration->model = NULL;
  return iree_ok_status();
}

static void loom_serve_text_registration_destroy(void* self) {
  loom_serve_text_registration_t* registration = self;
  iree_allocator_free(registration->host_allocator, registration);
}

static loom_serve_registration_parameters_t
loom_serve_text_registration_parameters(
    void* self, loom_serve_model_component_t component) {
  loom_serve_text_registration_t* registration = self;
  if (component == LOOM_SERVE_MODEL_COMPONENT_IMAGE) {
    static const char* const phases[] = {"declared", "preparing", "ready",
                                         "failed",   "releasing", "retired"};
    loom_serve_registration_parameters_t state = {
        .phase =
            phases[loom_service_finite_component_phase(registration->image)],
        .deactivatable = true,
        .status = loom_service_finite_component_status(registration->image),
        .compilation =
            loom_service_finite_component_report(registration->image),
        .preparation_duration_ns =
            loom_service_finite_component_preparation_duration_ns(
                registration->image)};
    state.prepared = loom_service_finite_component_parameters(
        registration->image, &state.parameters);
    return state;
  }
  return loom_serve_registration_prepared_parameters(
      loom_runtime_residency_snapshot(
          loom_serve_text_model_residency(registration->model)));
}

static void loom_serve_text_registration_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_serve_text_registration_t* registration = self;
  if (component == LOOM_SERVE_MODEL_COMPONENT_IMAGE) {
    loom_service_finite_component_set_pinned(registration->image, pinned);
  } else {
    loom_runtime_residency_set_pinned(
        loom_serve_text_model_residency(registration->model), pinned);
  }
}

static iree_status_t loom_serve_text_registration_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  loom_serve_text_registration_t* registration = self;
  if (component == LOOM_SERVE_MODEL_COMPONENT_IMAGE) {
    *out_complete = false;
    if (loom_service_finite_component_is_pending(registration->image)) {
      return iree_ok_status();
    }
    loom_serve_text_service_release_projector(registration->service);
    return loom_service_finite_component_trim(registration->image,
                                              out_complete);
  }
  return loom_serve_text_model_deactivate(registration->model, out_complete);
}

static iree_status_t loom_serve_text_registration_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  loom_serve_text_registration_t* registration = self;
  *out_component_status = iree_ok_status();
  *out_phase = LOOM_RUNTIME_ACTIVATION_COMPLETE;
  loom_runtime_residency_t* residency = NULL;
  if (component == LOOM_SERVE_MODEL_COMPONENT_IMAGE &&
      !registration->activation) {
    if (iree_any_bit_set(flags, LOOM_RUNTIME_ACTIVATION_FLAG_CANCEL)) {
      return iree_ok_status();
    }
    loom_service_finite_model_t* model = NULL;
    *out_component_status =
        loom_service_finite_component_prepare(registration->image, &model);
    if (!iree_status_is_ok(*out_component_status)) {
      return iree_ok_status();
    }
    if (!model) {
      *out_phase = LOOM_RUNTIME_ACTIVATION_WAITING;
      return iree_ok_status();
    }
    residency = loom_service_finite_model_residency(model);
  } else if (component == LOOM_SERVE_MODEL_COMPONENT_PRIMARY) {
    residency = loom_serve_text_model_residency(registration->model);
  }
  // An accepted image activation already owns its residency borrow. Joining
  // cancellation must not reenter component preparation during removal.
  return loom_runtime_activation_poll(
      &registration->activation, residency,
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(registration->device)),
      registration->observer.wake, registration->observer.user_data, flags,
      registration->host_allocator, out_phase);
}

static iree_status_t loom_serve_text_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  const loom_serve_text_configuration_t* text = &configuration->text;
  loom_runtime_pool_t* pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->pool_index);
  loom_runtime_memory_pool_t* memory_pool = loom_runtime_pool_memory(pool);
  const uint64_t cache_limit_bytes =
      memory_pool ? loom_runtime_memory_pool_limit(memory_pool) : 0;
  loom_serve_text_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*registration), (void**)&registration));
  registration->host_allocator = host_allocator;
  registration->options = options;
  registration->device = loom_runtime_device_group_at(
      options->device_group, configuration->device_index);
  registration->configuration = configuration;
  registration->observer = observer;
  registration->stream = stream;
  const loom_serve_text_options_t model_options = {
      .mode = configuration->kind == LOOM_SERVICE_KIND_SEQUENCE
                  ? LOOM_SERVE_TEXT_MODE_ENCODE
                  : LOOM_SERVE_TEXT_MODE_GENERATE,
      .sources = configuration->sources,
      .prefill_capacity = text->prefill_capacity,
      .context_capacity = text->context_capacity,
      .pool_capacity = memory_pool ? 0 : text->context_capacity,
      .cache_limit_bytes = cache_limit_bytes,
      .span_capacity = text->max_sessions ? iree_min(text->max_sessions,
                                                     text->prefill_capacity)
                                          : text->prefill_capacity,
      .draft_depth = text->draft_depth,
      .kernel_sanitizer = {.type = LOOMC_STRUCTURE_TYPE_SANITIZER_OPTIONS,
                           .structure_size = sizeof(loomc_sanitizer_options_t)},
      .weights_path = text->weights,
      .tokenizer_path = text->tokenizer,
      .row_count = text->rows,
      .checkpoint_capacity = text->checkpoint_capacity,
      .cache = {.target_bytes =
                    text->cache_target_bytes == IREE_HOST_SIZE_MAX
                        ? loom_serve_text_cache_default_target(
                              memory_pool
                                  ? loom_runtime_memory_pool_limit(memory_pool)
                                  : 0)
                        : text->cache_target_bytes,
                .session_capacity = text->session_cache_capacity,
                .prefix_capacity = text->prefix_cache_capacity},
      .options = configuration->options};
  iree_status_t status = iree_ok_status();
  if (text->image.contract || text->image.prepare.size) {
    loom_service_finite_model_options_t image_options = {
        .sources = configuration->sources,
        .asset_directory = text->image.assets,
        .options = text->image.options,
        .specialization_cache = text->image.specialization_cache};
    image_options.sources.component = text->image.contract;
    image_options.sources.prepare = text->image.prepare;
    image_options.sources.control = text->image.control;
    status = loom_service_finite_component_allocate(
        registration->device, pool, &image_options, observer, host_allocator,
        &registration->image);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_load_allocate(
        registration->device, pool, &model_options, observer.wake,
        observer.user_data, host_allocator, &registration->load);
  }
  if (iree_status_is_ok(status)) {
    *out_registration = (loom_serve_registration_t){
        .self = registration,
        .prepare = loom_serve_text_registration_prepare,
        .retire = loom_serve_text_registration_retire,
        .parameters = loom_serve_text_registration_parameters,
        .set_pinned = loom_serve_text_registration_set_pinned,
        .activate = loom_serve_text_registration_activate,
        .deactivate = loom_serve_text_registration_deactivate,
        .destroy = loom_serve_text_registration_destroy};
  } else {
    loom_service_finite_component_free(registration->image);
    iree_allocator_free(host_allocator, registration);
  }
  return status;
}

static iree_status_t loom_serve_model_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  static iree_status_t (*const create[])(
      void*, const loom_serve_model_configuration_t*,
      loom_runtime_wake_callback_t, loom_runtime_telemetry_stream_t*,
      iree_allocator_t, loom_serve_registration_t*) = {
      [LOOM_SERVICE_KIND_TEXT] = loom_serve_text_registration_create,
      [LOOM_SERVICE_KIND_SEQUENCE] = loom_serve_text_registration_create,
      [LOOM_SERVICE_KIND_IMAGE] = loom_serve_image_registration_create,
      [LOOM_SERVICE_KIND_EMBEDDING] = loom_serve_finite_registration_create,
      [LOOM_SERVICE_KIND_DECISION] = loom_serve_finite_registration_create,
      [LOOM_SERVICE_KIND_SPEECH] = loom_serve_speech_registration_create,
      [LOOM_SERVICE_KIND_RECOGNITION] =
          loom_serve_recognition_registration_create,
      [LOOM_SERVICE_KIND_ACTIVITY] = loom_serve_recognition_registration_create,
  };
  return create[configuration->kind](self, configuration, observer, stream,
                                     host_allocator, out_registration);
}

static iree_status_t loom_serve_model_registration_query_status(void* self) {
  const loom_serve_model_registration_options_t* options = self;
  const iree_host_size_t pool_count =
      loom_runtime_device_group_pool_count(options->device_group);
  for (iree_host_size_t i = 0; i < pool_count; ++i) {
    loom_runtime_memory_pool_t* pool = loom_runtime_pool_memory(
        loom_runtime_device_group_pool_at(options->device_group, i));
    if (pool) {
      IREE_RETURN_IF_ERROR(loom_runtime_memory_pool_query_status(pool));
    }
  }
  return iree_ok_status();
}

loom_serve_registration_factory_t loom_serve_model_registration_factory(
    const loom_serve_model_registration_options_t* options) {
  return (loom_serve_registration_factory_t){
      .self = (void*)options,
      .kinds =
          (1u << LOOM_SERVICE_KIND_EMBEDDING) |
          (1u << LOOM_SERVICE_KIND_DECISION) | (1u << LOOM_SERVICE_KIND_IMAGE) |
          (1u << LOOM_SERVICE_KIND_SPEECH) |
          (1u << LOOM_SERVICE_KIND_RECOGNITION) |
          (1u << LOOM_SERVICE_KIND_ACTIVITY) |
          (1u << LOOM_SERVICE_KIND_SEQUENCE) | (1u << LOOM_SERVICE_KIND_TEXT),
      .device_names = loom_runtime_device_group_names(options->device_group),
      .pool_count = loom_runtime_device_group_pool_count(options->device_group),
      .pools = loom_runtime_device_group_pool_bindings(options->device_group),
      .resolution_sink =
          loom_runtime_host_compiler_sink(loom_runtime_device_host(
              loom_runtime_device_group_at(options->device_group, 0))),
      .create = loom_serve_model_registration_create,
      .query_status = loom_serve_model_registration_query_status};
}

loom_serve_text_prefix_disk_options_t loom_serve_text_merge_prefix_disk_options(
    const loom_serve_text_prefix_disk_options_t* server_defaults,
    const loom_serve_text_configuration_t* text) {
  loom_serve_text_prefix_disk_options_t merged =
      loom_serve_text_prefix_disk_options_default();
  if (server_defaults &&
      (server_defaults->directory.size || server_defaults->max_bytes ||
       server_defaults->min_tokens || server_defaults->min_delta_tokens ||
       server_defaults->max_pending_writes)) {
    merged = *server_defaults;
    if (merged.max_bytes == 0) {
      merged.max_bytes = LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_BYTES;
    }
    if (merged.max_pending_writes == 0) {
      merged.max_pending_writes =
          LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_PENDING_WRITES;
    }
  }
  if (text) {
    if (text->has_prefix_cache_dir) {
      merged.directory = text->prefix_cache_dir;
    }
    if (text->has_prefix_cache_max_bytes) {
      merged.max_bytes = text->prefix_cache_max_bytes;
    }
    if (text->has_prefix_cache_min_tokens) {
      merged.min_tokens = text->prefix_cache_min_tokens;
    }
    if (text->has_prefix_cache_min_delta_tokens) {
      merged.min_delta_tokens = text->prefix_cache_min_delta_tokens;
    }
  }
  return merged;
}

#define LOOM_SERVE_MODEL_FP_WEIGHT_WINDOW_BYTES ((iree_host_size_t)64 * 1024)

static void loom_fp_update_u64(loom_sha256_state_t* hash, uint64_t value) {
  uint8_t encoded[8];
  iree_unaligned_store_le_u64(encoded, value);
  loom_sha256_update(hash, iree_make_const_byte_span(encoded, sizeof(encoded)));
}

static void loom_fp_update_bytes(loom_sha256_state_t* hash, const void* data,
                                 iree_host_size_t size) {
  loom_fp_update_u64(hash, (uint64_t)size);
  if (size > 0) {
    loom_sha256_update(hash, iree_make_const_byte_span(data, size));
  }
}

static void loom_fp_update_sv(loom_sha256_state_t* hash,
                              iree_string_view_t value) {
  loom_fp_update_bytes(hash, value.data, value.size);
}

static iree_status_t loom_fp_update_source_file(
    loom_sha256_state_t* hash, const loom_runtime_sources_t* sources,
    iree_string_view_t locator, iree_allocator_t host_allocator) {
  if (iree_string_view_is_empty(locator)) {
    loom_fp_update_u64(hash, 0);
    return iree_ok_status();
  }
  loomc_source_t* source = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_sources_open(sources, locator, host_allocator, &source));
  const loomc_byte_span_t bytes = loomc_source_contents(source);
  loom_fp_update_u64(hash, 1);
  loom_fp_update_bytes(hash, bytes.data, bytes.data_length);
  loomc_source_release(source);
  return iree_ok_status();
}

#if !defined(IREE_PLATFORM_WINDOWS)
static iree_status_t loom_fp_pread_all(int fd, uint64_t offset, void* buffer,
                                       iree_host_size_t length) {
  uint8_t* dst = (uint8_t*)buffer;
  iree_host_size_t remaining = length;
  uint64_t pos = offset;
  while (remaining > 0) {
    const ssize_t n = pread(fd, dst, remaining, (off_t)pos);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return iree_make_status(
          iree_status_code_from_errno(errno),
          "failed to read parameter file for model fingerprint");
    }
    if (n == 0) {
      return iree_make_status(
          IREE_STATUS_DATA_LOSS,
          "unexpected EOF reading parameter file for model fingerprint");
    }
    dst += (iree_host_size_t)n;
    remaining -= (iree_host_size_t)n;
    pos += (uint64_t)n;
  }
  return iree_ok_status();
}

static iree_status_t loom_fp_update_parameter_file_resolved(
    loom_sha256_state_t* hash, const char* resolved_path,
    iree_allocator_t host_allocator) {
  int fd = open(resolved_path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return iree_make_status(
        iree_status_code_from_errno(errno),
        "failed to open parameter file '%s' for model fingerprint",
        resolved_path);
  }
  struct stat st;
  if (fstat(fd, &st) != 0) {
    const int saved_errno = errno;
    close(fd);
    return iree_make_status(
        iree_status_code_from_errno(saved_errno),
        "failed to stat parameter file '%s' for model fingerprint",
        resolved_path);
  }
  if (!S_ISREG(st.st_mode) || st.st_size < 0) {
    close(fd);
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "parameter path '%s' is not a regular file", resolved_path);
  }
  const uint64_t file_size = (uint64_t)st.st_size;
  const iree_host_size_t window =
      file_size < LOOM_SERVE_MODEL_FP_WEIGHT_WINDOW_BYTES
          ? (iree_host_size_t)file_size
          : LOOM_SERVE_MODEL_FP_WEIGHT_WINDOW_BYTES;
  loom_sha256_t head_digest = {{0}};
  loom_sha256_t tail_digest = {{0}};
  iree_status_t status = iree_ok_status();
  if (window == 0) {
    loom_sha256_compute(iree_const_byte_span_empty(), &head_digest);
    tail_digest = head_digest;
  } else {
    void* scratch = NULL;
    status = iree_allocator_malloc(host_allocator, window, &scratch);
    if (iree_status_is_ok(status)) {
      status = loom_fp_pread_all(fd, 0, scratch, window);
    }
    if (iree_status_is_ok(status)) {
      loom_sha256_compute(iree_make_const_byte_span(scratch, window),
                          &head_digest);
      if (file_size <= LOOM_SERVE_MODEL_FP_WEIGHT_WINDOW_BYTES) {
        tail_digest = head_digest;
      } else {
        status = loom_fp_pread_all(fd, file_size - window, scratch, window);
        if (iree_status_is_ok(status)) {
          loom_sha256_compute(iree_make_const_byte_span(scratch, window),
                              &tail_digest);
        }
      }
    }
    iree_allocator_free(host_allocator, scratch);
  }
  close(fd);
  if (!iree_status_is_ok(status)) {
    return status;
  }
  iree_string_view_t dirname = iree_string_view_empty();
  iree_string_view_t basename = iree_string_view_empty();
  iree_file_path_split(iree_make_cstring_view(resolved_path), &dirname,
                       &basename);
  loom_fp_update_u64(hash, 1);
  loom_fp_update_sv(hash, basename);
  loom_fp_update_u64(hash, file_size);
  loom_sha256_update(
      hash, iree_make_const_byte_span(head_digest.bytes, sizeof(head_digest)));
  loom_sha256_update(
      hash, iree_make_const_byte_span(tail_digest.bytes, sizeof(tail_digest)));
  return iree_ok_status();
}

static int loom_fp_compare_cstrings(const void* lhs, const void* rhs) {
  const char* const* a = (const char* const*)lhs;
  const char* const* b = (const char* const*)rhs;
  return strcmp(*a, *b);
}

static iree_status_t loom_fp_update_assets_path(
    loom_sha256_state_t* hash, iree_string_view_t base_directory,
    iree_string_view_t locator, iree_allocator_t host_allocator) {
  if (iree_string_view_is_empty(locator)) {
    loom_fp_update_u64(hash, 0);
    return iree_ok_status();
  }
  if (iree_string_view_is_empty(base_directory) &&
      !loom_runtime_path_is_absolute(locator)) {
    // Package-relative asset directory without a filesystem base.
    loom_fp_update_u64(hash, 3);
    loom_fp_update_sv(hash, locator);
    return iree_ok_status();
  }
  char* resolved = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_path_resolve(base_directory, locator,
                                                 host_allocator, &resolved));
  struct stat st;
  if (stat(resolved, &st) != 0) {
    const int saved_errno = errno;
    iree_status_t status = iree_make_status(
        iree_status_code_from_errno(saved_errno),
        "failed to stat asset path '%s' for model fingerprint", resolved);
    iree_allocator_free(host_allocator, resolved);
    return status;
  }
  if (S_ISREG(st.st_mode)) {
    loom_fp_update_u64(hash, 1);
    iree_status_t status =
        loom_fp_update_parameter_file_resolved(hash, resolved, host_allocator);
    iree_allocator_free(host_allocator, resolved);
    return status;
  }
  if (!S_ISDIR(st.st_mode)) {
    iree_allocator_free(host_allocator, resolved);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "asset path is neither regular file nor directory");
  }
  DIR* dir = opendir(resolved);
  if (!dir) {
    const int saved_errno = errno;
    iree_status_t status = iree_make_status(
        iree_status_code_from_errno(saved_errno),
        "failed to open asset directory '%s' for model fingerprint", resolved);
    iree_allocator_free(host_allocator, resolved);
    return status;
  }
  char** names = NULL;
  iree_host_size_t count = 0;
  iree_host_size_t capacity = 0;
  iree_status_t status = iree_ok_status();
  for (;;) {
    errno = 0;
    struct dirent* entry = readdir(dir);
    if (!entry) {
      if (errno != 0) {
        status = iree_make_status(
            iree_status_code_from_errno(errno),
            "failed to read asset directory '%s' for model fingerprint",
            resolved);
      }
      break;
    }
    if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
      continue;
    }
    char* child_path = NULL;
    status = iree_file_path_join(iree_make_cstring_view(resolved),
                                 iree_make_cstring_view(entry->d_name),
                                 host_allocator, &child_path);
    if (!iree_status_is_ok(status)) {
      break;
    }
    struct stat child_st;
    const bool is_reg =
        stat(child_path, &child_st) == 0 && S_ISREG(child_st.st_mode);
    iree_allocator_free(host_allocator, child_path);
    if (!is_reg) {
      continue;
    }
    if (count == capacity) {
      const iree_host_size_t new_capacity = capacity ? capacity * 2 : 16;
      char** grown = NULL;
      status = iree_allocator_malloc_array(host_allocator, new_capacity,
                                           sizeof(*grown), (void**)&grown);
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (count) {
        memcpy(grown, names, count * sizeof(*names));
      }
      iree_allocator_free(host_allocator, names);
      names = grown;
      capacity = new_capacity;
    }
    char* name_copy = NULL;
    const iree_host_size_t name_len = strlen(entry->d_name);
    status = iree_allocator_malloc(host_allocator, name_len + 1,
                                   (void**)&name_copy);
    if (!iree_status_is_ok(status)) {
      break;
    }
    memcpy(name_copy, entry->d_name, name_len + 1);
    names[count++] = name_copy;
  }
  closedir(dir);
  if (iree_status_is_ok(status)) {
    if (count > 1) {
      qsort(names, count, sizeof(*names), loom_fp_compare_cstrings);
    }
    loom_fp_update_u64(hash, 2);
    loom_fp_update_u64(hash, (uint64_t)count);
    for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
      char* child_path = NULL;
      status = iree_file_path_join(iree_make_cstring_view(resolved),
                                   iree_make_cstring_view(names[i]),
                                   host_allocator, &child_path);
      if (iree_status_is_ok(status)) {
        status = loom_fp_update_parameter_file_resolved(hash, child_path,
                                                        host_allocator);
      }
      iree_allocator_free(host_allocator, child_path);
    }
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    iree_allocator_free(host_allocator, names[i]);
  }
  iree_allocator_free(host_allocator, names);
  iree_allocator_free(host_allocator, resolved);
  return status;
}
#else
static iree_status_t loom_fp_update_parameter_file_resolved(
    loom_sha256_state_t* hash, const char* resolved_path,
    iree_allocator_t host_allocator) {
  (void)hash;
  (void)resolved_path;
  (void)host_allocator;
  return iree_make_status(
      IREE_STATUS_UNIMPLEMENTED,
      "persistent prefix disk cache fingerprinting requires POSIX");
}

static iree_status_t loom_fp_update_assets_path(
    loom_sha256_state_t* hash, iree_string_view_t base_directory,
    iree_string_view_t locator, iree_allocator_t host_allocator) {
  (void)hash;
  (void)base_directory;
  (void)locator;
  (void)host_allocator;
  return iree_make_status(
      IREE_STATUS_UNIMPLEMENTED,
      "persistent prefix disk cache fingerprinting requires POSIX");
}
#endif  // !IREE_PLATFORM_WINDOWS

static iree_status_t loom_fp_update_parameter_file(
    loom_sha256_state_t* hash, iree_string_view_t base_directory,
    iree_string_view_t locator, iree_allocator_t host_allocator) {
  if (iree_string_view_is_empty(locator)) {
    loom_fp_update_u64(hash, 0);
    return iree_ok_status();
  }
  char* resolved = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_path_resolve(base_directory, locator,
                                                 host_allocator, &resolved));
  iree_status_t status =
      loom_fp_update_parameter_file_resolved(hash, resolved, host_allocator);
  iree_allocator_free(host_allocator, resolved);
  return status;
}

static iree_status_t loom_fp_update_card_providers(
    loom_sha256_state_t* hash, const loom_runtime_sources_t* sources,
    loom_model_provider_list_t providers, iree_allocator_t host_allocator) {
  loom_fp_update_u64(hash, (uint64_t)providers.count);
  for (iree_host_size_t i = 0; i < providers.count; ++i) {
    const loom_model_provider_t* provider = &providers.values[i];
    IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
        hash, sources, provider->file.path, host_allocator));
    loom_fp_update_sv(hash, provider->file.format);
    loom_fp_update_u64(hash, (uint64_t)provider->options.count);
    for (iree_host_size_t j = 0; j < provider->options.count; ++j) {
      loom_fp_update_sv(hash, provider->options.values[j]);
    }
    loom_fp_update_u64(hash, (uint64_t)provider->data.count);
    for (iree_host_size_t j = 0; j < provider->data.count; ++j) {
      IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
          hash, sources, provider->data.values[j].path, host_allocator));
      loom_fp_update_sv(hash, provider->data.values[j].format);
    }
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_compute_model_fingerprint(
    const uint8_t storage_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES],
    const loom_serve_model_configuration_t* configuration,
    iree_allocator_t host_allocator,
    uint8_t out_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES]) {
  if (!storage_fingerprint || !configuration || !out_fingerprint) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model fingerprint inputs must be non-null");
  }
  const loom_serve_text_configuration_t* text = &configuration->text;
  const loom_runtime_sources_t* sources = &configuration->sources;

  loom_sha256_state_t hash;
  loom_sha256_initialize(&hash);

  // 1. Versioned domain separator.
  loom_fp_update_sv(&hash, IREE_SV("loom.text.model_fingerprint.v1"));

  // 2. Storage geometry fingerprint (KV/recurrent/carry layout).
  loom_sha256_update(
      &hash, iree_make_const_byte_span(
                 storage_fingerprint, LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES));

  // 3. Structural text config fields & deployment options JSON.
  loom_fp_update_u64(&hash, (uint64_t)configuration->kind);
  loom_fp_update_u64(&hash, (uint64_t)text->context_capacity);
  loom_fp_update_u64(&hash, (uint64_t)text->draft_depth);
  loom_fp_update_sv(&hash, configuration->options);

  // 4. Direct program & source provider inputs.
  IREE_RETURN_IF_ERROR(loom_fp_update_source_file(&hash, sources,
                                                  sources->prepare,
                                                  host_allocator));
  IREE_RETURN_IF_ERROR(loom_fp_update_source_file(&hash, sources,
                                                  sources->control,
                                                  host_allocator));
  loom_fp_update_u64(&hash, (uint64_t)sources->count);
  for (iree_host_size_t i = 0; i < sources->count; ++i) {
    IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
        &hash, sources, sources->values[i], host_allocator));
  }

  // 5. Direct tokenizer file.
  IREE_RETURN_IF_ERROR(loom_fp_update_source_file(&hash, sources,
                                                  text->tokenizer,
                                                  host_allocator));

  // 6. Direct weights / parameter file (basename + size + head/tail 64 KiB).
  IREE_RETURN_IF_ERROR(loom_fp_update_parameter_file(
      &hash, sources->base_directory, text->weights, host_allocator));

  // 7. Resolved model card selection (when card-backed).
  if (sources->card) {
    const loom_model_selection_t* selection =
        loom_model_card_selection(sources->card);
    loom_fp_update_u64(&hash, 1);
    loom_fp_update_sv(&hash, selection->kind);
    loom_fp_update_u64(&hash, (uint64_t)selection->version);
    loom_fp_update_sv(&hash, selection->config);
    IREE_RETURN_IF_ERROR(loom_fp_update_card_providers(
        &hash, sources, selection->inputs, host_allocator));
    IREE_RETURN_IF_ERROR(loom_fp_update_card_providers(
        &hash, sources, selection->libraries, host_allocator));
    loom_fp_update_u64(&hash, (uint64_t)selection->tokenizer_count);
    for (iree_host_size_t i = 0; i < selection->tokenizer_count; ++i) {
      const loom_model_tokenizer_t* tok = &selection->tokenizers[i];
      loom_fp_update_sv(&hash, tok->name);
      loom_fp_update_sv(&hash, tok->file.format);
      IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
          &hash, sources, tok->file.path, host_allocator));
    }
    loom_fp_update_u64(&hash, (uint64_t)selection->parameter_count);
    for (iree_host_size_t i = 0; i < selection->parameter_count; ++i) {
      const loom_model_parameter_t* param = &selection->parameters[i];
      loom_fp_update_sv(&hash, param->scope);
      loom_fp_update_u64(&hash, (uint64_t)param->files.count);
      for (iree_host_size_t j = 0; j < param->files.count; ++j) {
        loom_fp_update_sv(&hash, param->files.values[j].format);
        IREE_RETURN_IF_ERROR(loom_fp_update_parameter_file(
            &hash, sources->base_directory, param->files.values[j].path,
            host_allocator));
      }
    }
  } else {
    loom_fp_update_u64(&hash, 0);
  }

  // 8. Optional vision image component.
  const bool has_image =
      text->image.contract != NULL || text->image.prepare.size > 0;
  loom_fp_update_u64(&hash, has_image ? 1 : 0);
  if (has_image) {
    loom_fp_update_sv(&hash, text->image.options);
    if (text->image.contract) {
      loom_fp_update_u64(&hash, 1);
      loom_fp_update_sv(&hash, text->image.contract->name);
      loom_fp_update_sv(&hash, text->image.contract->export_prefix);
      loom_fp_update_u64(&hash, (uint64_t)text->image.contract->version);
      loom_fp_update_sv(&hash, text->image.contract->options);
    } else {
      loom_fp_update_u64(&hash, 0);
    }
    IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
        &hash, sources, text->image.prepare, host_allocator));
    IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
        &hash, sources, text->image.control, host_allocator));
    IREE_RETURN_IF_ERROR(loom_fp_update_assets_path(
        &hash, sources->base_directory, text->image.assets, host_allocator));
  }

  loom_sha256_t digest = {{0}};
  loom_sha256_finalize(&hash, &digest);
  memcpy(out_fingerprint, digest.bytes,
         LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES);
  return iree_ok_status();
}
