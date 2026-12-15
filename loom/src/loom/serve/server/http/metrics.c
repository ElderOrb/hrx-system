// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/http/metrics.h"

#include <inttypes.h>
#include <string.h>

#include "loom/runtime/telemetry/sample.h"
#include "loom/service/kind.h"
#include "loom/service/telemetry/latency.h"
#include "loom/service/telemetry/record.h"

// Prometheus labels preserve UTF-8 and escape only backslash, quote and LF.
// JSON escaping is different for control characters and Unicode separators.
static iree_status_t loom_serve_http_metrics_label(
    iree_string_builder_t* output, iree_string_view_t value) {
  iree_status_t status = iree_string_builder_append_cstring(output, "\"");
  iree_host_size_t start = 0;
  for (iree_host_size_t i = 0; i < value.size && iree_status_is_ok(status);
       ++i) {
    const char* escape = NULL;
    switch (value.data[i]) {
      case '\\':
        escape = "\\\\";
        break;
      case '"':
        escape = "\\\"";
        break;
      case '\n':
        escape = "\\n";
        break;
    }
    if (escape) {
      status = iree_string_builder_append_string(
          output, iree_make_string_view(value.data + start, i - start));
      if (iree_status_is_ok(status)) {
        status = iree_string_builder_append_cstring(output, escape);
      }
      start = i + 1;
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        output, iree_string_view_substr(value, start, IREE_STRING_VIEW_NPOS));
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(output, "\"");
  }
  return status;
}

static iree_status_t loom_serve_http_metrics_identity(
    iree_string_builder_t* output, const loom_serve_registered_model_t* model) {
  const loom_serve_service_t* service = &model->service;
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "model="));
  IREE_RETURN_IF_ERROR(loom_serve_http_metrics_label(output, service->name));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, ",kind="));
  IREE_RETURN_IF_ERROR(loom_serve_http_metrics_label(
      output, iree_make_cstring_view(loom_service_kind_name(service->kind))));
  if (model->incarnation) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, ",incarnation=\"%" PRIu64 "\"", model->incarnation));
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_http_metrics_sample_begin(
    iree_string_builder_t* output, const char* metric,
    const loom_serve_registered_model_t* model, const char* label,
    const char* value) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output, "loom_serve_model_%s{", metric));
  IREE_RETURN_IF_ERROR(loom_serve_http_metrics_identity(output, model));
  if (label) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_format(output, ",%s=", label));
    IREE_RETURN_IF_ERROR(
        loom_serve_http_metrics_label(output, iree_make_cstring_view(value)));
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_http_metrics_sample(
    iree_string_builder_t* output, const char* metric,
    const loom_serve_registered_model_t* model, const char* label,
    const char* label_value, double value) {
  if (!model->service.name.size) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_serve_http_metrics_sample_begin(
      output, metric, model, label, label_value));
  return iree_string_builder_append_format(output, "} %.9g\n", value);
}

static iree_status_t loom_serve_http_metrics_integer(
    iree_string_builder_t* output, const char* metric,
    const loom_serve_registered_model_t* model, const char* component,
    uint64_t value) {
  IREE_RETURN_IF_ERROR(loom_serve_http_metrics_sample_begin(
      output, metric, model, "component", component));
  return iree_string_builder_append_format(output, "} %" PRIu64 "\n", value);
}

#define LOOM_SERVE_HTTP_METRICS_PREFIX_DISK_FIELD_COUNT 10u
#define LOOM_SERVE_HTTP_METRICS_PREFIX_DISK_INLINE_CAPACITY 32u

typedef struct loom_serve_http_metrics_prefix_disk_metric_t {
  const char* topic_field;
  const char* prometheus_name;
  const char* type;
  const char* help;
} loom_serve_http_metrics_prefix_disk_metric_t;

static const loom_serve_http_metrics_prefix_disk_metric_t
    metrics_prefix_disk_fields[LOOM_SERVE_HTTP_METRICS_PREFIX_DISK_FIELD_COUNT] = {
        {"prefix_disk_hits", "prefix_disk_hits_total", "counter",
         "Persistent NVMe prefix cache lookups that restored a cached prefix."},
        {"prefix_disk_misses", "prefix_disk_misses_total", "counter",
         "Persistent NVMe prefix cache lookups with no usable disk entry."},
        {"prefix_disk_writes", "prefix_disk_writes_total", "counter",
         "Persistent NVMe prefix cache entries written to disk."},
        {"prefix_disk_writes_dropped", "prefix_disk_writes_dropped_total",
         "counter",
         "Eligible persistent NVMe prefix cache writes dropped due to "
         "backpressure or capacity."},
        {"prefix_disk_evictions", "prefix_disk_evictions_total", "counter",
         "Persistent NVMe prefix cache entries evicted for disk budget."},
        {"prefix_disk_errors", "prefix_disk_errors_total", "counter",
         "Persistent NVMe prefix cache I/O, corruption, or checksum errors."},
        {"prefix_disk_read_bytes", "prefix_disk_read_bytes_total", "counter",
         "Bytes read from persistent NVMe prefix cache files."},
        {"prefix_disk_write_bytes", "prefix_disk_write_bytes_total", "counter",
         "Bytes written to persistent NVMe prefix cache files."},
        {"prefix_disk_entries", "prefix_disk_entries", "gauge",
         "Live persistent NVMe prefix cache entries currently indexed on "
         "disk."},
        {"prefix_disk_bytes", "prefix_disk_bytes", "gauge",
         "Total bytes currently stored by indexed persistent NVMe prefix cache "
         "entries."},
};

typedef struct loom_serve_http_metrics_prefix_disk_entry_t {
  const loom_serve_registered_model_t* model;
  uint64_t values[LOOM_SERVE_HTTP_METRICS_PREFIX_DISK_FIELD_COUNT];
} loom_serve_http_metrics_prefix_disk_entry_t;

typedef struct loom_serve_http_metrics_prefix_disk_list_t {
  iree_allocator_t allocator;
  iree_host_size_t count;
  iree_host_size_t capacity;
  loom_serve_http_metrics_prefix_disk_entry_t* entries;
  loom_serve_http_metrics_prefix_disk_entry_t
      inline_entries[LOOM_SERVE_HTTP_METRICS_PREFIX_DISK_INLINE_CAPACITY];
} loom_serve_http_metrics_prefix_disk_list_t;

static iree_status_t loom_serve_http_metrics_prefix_disk_capture(
    loom_serve_http_metrics_prefix_disk_list_t* list,
    const loom_serve_registered_model_t* model,
    const loom_runtime_telemetry_topic_t* topic, const uint64_t* values) {
  if (!model->service.name.size || strcmp(topic->name, "prefix_disk") != 0 ||
      topic->version != 1 ||
      topic->count != LOOM_SERVE_HTTP_METRICS_PREFIX_DISK_FIELD_COUNT) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0;
       i < LOOM_SERVE_HTTP_METRICS_PREFIX_DISK_FIELD_COUNT; ++i) {
    if (strcmp(topic->fields[i].name,
               metrics_prefix_disk_fields[i].topic_field) != 0) {
      return iree_ok_status();
    }
  }
  if (list->count > 0 && list->entries[list->count - 1].model == model) {
    memcpy(list->entries[list->count - 1].values, values,
           sizeof(list->entries[0].values));
    return iree_ok_status();
  }
  if (list->count == list->capacity) {
    if (list->capacity > IREE_HOST_SIZE_MAX / 2) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "prefix disk metrics model list overflow");
    }
    const iree_host_size_t new_capacity = list->capacity * 2;
    loom_serve_http_metrics_prefix_disk_entry_t* grown = NULL;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        list->allocator, new_capacity, sizeof(*grown), (void**)&grown));
    memcpy(grown, list->entries, list->count * sizeof(*grown));
    if (list->entries != list->inline_entries) {
      iree_allocator_free(list->allocator, list->entries);
    }
    list->entries = grown;
    list->capacity = new_capacity;
  }
  list->entries[list->count].model = model;
  memcpy(list->entries[list->count].values, values,
         sizeof(list->entries[0].values));
  ++list->count;
  return iree_ok_status();
}

static iree_status_t loom_serve_http_metrics_prefix_disk_write(
    const loom_serve_http_metrics_prefix_disk_list_t* list,
    iree_string_builder_t* output) {
  if (!list->count) {
    return iree_ok_status();
  }
  for (iree_host_size_t j = 0;
       j < LOOM_SERVE_HTTP_METRICS_PREFIX_DISK_FIELD_COUNT; ++j) {
    const loom_serve_http_metrics_prefix_disk_metric_t* field =
        &metrics_prefix_disk_fields[j];
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output,
        "# HELP loom_serve_model_%s %s\n"
        "# TYPE loom_serve_model_%s %s\n",
        field->prometheus_name, field->help, field->prometheus_name,
        field->type));
    for (iree_host_size_t i = 0; i < list->count; ++i) {
      const loom_serve_http_metrics_prefix_disk_entry_t* entry =
          &list->entries[i];
      IREE_RETURN_IF_ERROR(loom_serve_http_metrics_sample_begin(
          output, field->prometheus_name, entry->model, NULL, NULL));
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output, "} %" PRIu64 "\n", entry->values[j]));
    }
  }
  return iree_ok_status();
}

#define LOOM_SERVE_HTTP_METRICS_AGENTIC_FIELD_COUNT 4u
#define LOOM_SERVE_HTTP_METRICS_AGENTIC_INLINE_CAPACITY 32u

static const loom_serve_http_metrics_prefix_disk_metric_t
    metrics_agentic_fields[LOOM_SERVE_HTTP_METRICS_AGENTIC_FIELD_COUNT] = {
        {"grammar_requests", "grammar_requests_total", "counter",
         "Requests admitted with an active constrained-decoding grammar."},
        {"grammar_steps", "grammar_steps_total", "counter",
         "Constrained-decoding grammar logit-mask selection steps executed."},
        {"contexts_active", "contexts_active", "gauge",
         "Named composable contexts currently registered on this model."},
        {"cache_breakpoints", "cache_breakpoints_total", "counter",
         "Explicit cache_control prefix breakpoints captured or promoted."},
};

typedef struct loom_serve_http_metrics_agentic_entry_t {
  const loom_serve_registered_model_t* model;
  uint64_t values[LOOM_SERVE_HTTP_METRICS_AGENTIC_FIELD_COUNT];
} loom_serve_http_metrics_agentic_entry_t;

typedef struct loom_serve_http_metrics_agentic_list_t {
  iree_allocator_t allocator;
  iree_host_size_t count;
  iree_host_size_t capacity;
  loom_serve_http_metrics_agentic_entry_t* entries;
  loom_serve_http_metrics_agentic_entry_t
      inline_entries[LOOM_SERVE_HTTP_METRICS_AGENTIC_INLINE_CAPACITY];
} loom_serve_http_metrics_agentic_list_t;

static iree_status_t loom_serve_http_metrics_agentic_capture(
    loom_serve_http_metrics_agentic_list_t* list,
    const loom_serve_registered_model_t* model,
    const loom_runtime_telemetry_topic_t* topic, const uint64_t* values) {
  if (!model->service.name.size || strcmp(topic->name, "agentic") != 0 ||
      topic->version != 1 ||
      topic->count != LOOM_SERVE_HTTP_METRICS_AGENTIC_FIELD_COUNT) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0;
       i < LOOM_SERVE_HTTP_METRICS_AGENTIC_FIELD_COUNT; ++i) {
    if (strcmp(topic->fields[i].name,
               metrics_agentic_fields[i].topic_field) != 0) {
      return iree_ok_status();
    }
  }
  if (list->count > 0 && list->entries[list->count - 1].model == model) {
    memcpy(list->entries[list->count - 1].values, values,
           sizeof(list->entries[0].values));
    return iree_ok_status();
  }
  if (list->count == list->capacity) {
    if (list->capacity > IREE_HOST_SIZE_MAX / 2) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "agentic metrics model list overflow");
    }
    const iree_host_size_t new_capacity = list->capacity * 2;
    loom_serve_http_metrics_agentic_entry_t* grown = NULL;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        list->allocator, new_capacity, sizeof(*grown), (void**)&grown));
    memcpy(grown, list->entries, list->count * sizeof(*grown));
    if (list->entries != list->inline_entries) {
      iree_allocator_free(list->allocator, list->entries);
    }
    list->entries = grown;
    list->capacity = new_capacity;
  }
  list->entries[list->count].model = model;
  memcpy(list->entries[list->count].values, values,
         sizeof(list->entries[0].values));
  ++list->count;
  return iree_ok_status();
}

static iree_status_t loom_serve_http_metrics_agentic_write(
    const loom_serve_http_metrics_agentic_list_t* list,
    iree_string_builder_t* output) {
  if (!list->count) {
    return iree_ok_status();
  }
  for (iree_host_size_t j = 0;
       j < LOOM_SERVE_HTTP_METRICS_AGENTIC_FIELD_COUNT; ++j) {
    const loom_serve_http_metrics_prefix_disk_metric_t* field =
        &metrics_agentic_fields[j];
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output,
        "# HELP loom_serve_model_%s %s\n"
        "# TYPE loom_serve_model_%s %s\n",
        field->prometheus_name, field->help, field->prometheus_name,
        field->type));
    for (iree_host_size_t i = 0; i < list->count; ++i) {
      const loom_serve_http_metrics_agentic_entry_t* entry = &list->entries[i];
      IREE_RETURN_IF_ERROR(loom_serve_http_metrics_sample_begin(
          output, field->prometheus_name, entry->model, NULL, NULL));
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output, "} %" PRIu64 "\n", entry->values[j]));
    }
  }
  return iree_ok_status();
}

typedef struct loom_serve_http_metrics_extension_t {
  // Borrowed output owned by this scrape.
  iree_string_builder_t* output;
  // Registration borrowed only through its synchronous sampling call.
  const loom_serve_registered_model_t* model;
  // Borrowed list collecting active prefix_disk models during this scrape.
  loom_serve_http_metrics_prefix_disk_list_t* prefix_disk;
  // Borrowed list collecting active agentic metrics during this scrape.
  loom_serve_http_metrics_agentic_list_t* agentic;
} loom_serve_http_metrics_extension_t;

static iree_status_t loom_serve_http_metrics_extension_emit(
    void* self, const loom_runtime_telemetry_topic_t* topic,
    const uint64_t* values) {
  const loom_serve_http_metrics_extension_t* extension = self;
  if (strcmp(topic->name, "prefix_disk") == 0) {
    // Dedicated loom_serve_model_prefix_disk_* families represent this topic
    // in Prometheus without duplicating series under observation{_total}.
    if (extension->prefix_disk) {
      return loom_serve_http_metrics_prefix_disk_capture(
          extension->prefix_disk, extension->model, topic, values);
    }
    return iree_ok_status();
  }
  if (strcmp(topic->name, "agentic") == 0) {
    // Dedicated loom_serve_model_{grammar_*,contexts_active,cache_breakpoints_total}
    // families represent this topic without duplicating under observation{_total}.
    if (extension->agentic) {
      return loom_serve_http_metrics_agentic_capture(
          extension->agentic, extension->model, topic, values);
    }
    return iree_ok_status();
  }
  iree_string_builder_t* output = extension->output;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < topic->count && iree_status_is_ok(status);
       ++i) {
    const loom_runtime_telemetry_metric_t* field = &topic->fields[i];
    status = loom_serve_http_metrics_sample_begin(
        output,
        field->kind == LOOM_RUNTIME_TELEMETRY_COUNTER ? "observation_total"
                                                      : "observation",
        extension->model, "topic", topic->name);
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_format(
          output, ",schema=\"%u\",field=\"%s\",unit=\"%s\"} %" PRIu64 "\n",
          topic->version, field->name, field->unit, values[i]);
    }
  }
  return status;
}

static iree_status_t loom_serve_http_metrics_extensions(
    loom_serve_registry_t* registry, iree_string_builder_t* output) {
  // Two typed families keep metadata unique without discovering field names
  // through a preliminary sample or maintaining an exporter-side schema table.
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output,
      "# HELP loom_serve_model_observation Source-defined current ownership; "
      "unit identifies the value scale.\n"
      "# TYPE loom_serve_model_observation gauge\n"
      "# HELP loom_serve_model_observation_total Source-defined cumulative "
      "work "
      "within this incarnation; unit identifies the value scale.\n"
      "# TYPE loom_serve_model_observation_total counter\n"));
  loom_serve_http_metrics_prefix_disk_list_t prefix_disk = {
      .allocator = output->allocator,
      .count = 0,
      .capacity = LOOM_SERVE_HTTP_METRICS_PREFIX_DISK_INLINE_CAPACITY,
  };
  prefix_disk.entries = prefix_disk.inline_entries;
  loom_serve_http_metrics_agentic_list_t agentic = {
      .allocator = output->allocator,
      .count = 0,
      .capacity = LOOM_SERVE_HTTP_METRICS_AGENTIC_INLINE_CAPACITY,
  };
  agentic.entries = agentic.inline_entries;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < loom_serve_registry_capacity(registry) && iree_status_is_ok(status);
       ++i) {
    const loom_serve_registered_model_t* model =
        loom_serve_registry_at(registry, i);
    if (model->phase != LOOM_SERVE_REGISTRATION_READY ||
        !model->service.telemetry.sample) {
      continue;
    }
    loom_serve_http_metrics_extension_t extension = {output, model,
                                                     &prefix_disk, &agentic};
    status = model->service.telemetry.sample(
        model->service.runtime.self,
        (loom_runtime_telemetry_sample_sink_t){
            &extension, loom_serve_http_metrics_extension_emit});
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_metrics_prefix_disk_write(&prefix_disk, output);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_metrics_agentic_write(&agentic, output);
  }
  if (prefix_disk.entries != prefix_disk.inline_entries) {
    iree_allocator_free(prefix_disk.allocator, prefix_disk.entries);
  }
  if (agentic.entries != agentic.inline_entries) {
    iree_allocator_free(agentic.allocator, agentic.entries);
  }
  return status;
}

static iree_status_t loom_serve_http_metrics_parameters(
    loom_serve_registry_t* registry, iree_string_builder_t* output) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output,
      "# HELP loom_serve_model_parameter_pins Accepted-consumer and explicit-"
      "retention pins, excluding persistent policy.\n"
      "# TYPE loom_serve_model_parameter_pins gauge\n"
      "# HELP loom_serve_model_parameter_admission_waiting Whether new work "
      "is waiting for parameter admission.\n"
      "# TYPE loom_serve_model_parameter_admission_waiting gauge\n"
      "# HELP loom_serve_model_parameter_admission_waits_total Distinct "
      "parameter admission waits, not repeated polls or request count.\n"
      "# TYPE loom_serve_model_parameter_admission_waits_total counter\n"
      "# HELP loom_serve_model_parameter_admission_wait_seconds_total Time "
      "waiting for parameter admission, including cancelled and open waits.\n"
      "# TYPE loom_serve_model_parameter_admission_wait_seconds_total counter\n"
      "# HELP loom_serve_model_parameter_admission_wait_age_seconds Current "
      "parameter admission wait age, or zero when not waiting.\n"
      "# TYPE loom_serve_model_parameter_admission_wait_age_seconds gauge\n"));
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < loom_serve_registry_capacity(registry) && iree_status_is_ok(status);
       ++i) {
    const loom_serve_registered_model_t* model =
        loom_serve_registry_at(registry, i);
    if (model->phase != LOOM_SERVE_REGISTRATION_READY ||
        !model->registration.parameters) {
      continue;
    }
    for (loom_serve_model_component_t component = 0;
         component < LOOM_SERVE_MODEL_COMPONENT_COUNT &&
         iree_status_is_ok(status);
         ++component) {
      if (!loom_serve_registry_has_component(model, component)) {
        continue;
      }
      const loom_serve_registration_parameters_t parameters =
          model->registration.parameters(model->registration.self, component);
      if (!parameters.prepared) {
        continue;
      }
      const loom_runtime_residency_snapshot_t state = parameters.parameters;
      const char* name = loom_serve_model_component_name(component);
      status = loom_serve_http_metrics_integer(output, "parameter_pins", model,
                                               name, state.pin_count);
      if (iree_status_is_ok(status)) {
        status = loom_serve_http_metrics_integer(
            output, "parameter_admission_waiting", model, name,
            state.admission.waiting);
      }
      if (iree_status_is_ok(status)) {
        status = loom_serve_http_metrics_integer(
            output, "parameter_admission_waits_total", model, name,
            state.admission.count);
      }
      if (iree_status_is_ok(status)) {
        status = loom_serve_http_metrics_sample(
            output, "parameter_admission_wait_seconds_total", model,
            "component", name, state.admission.duration_ns / 1e9);
      }
      if (iree_status_is_ok(status)) {
        status = loom_serve_http_metrics_sample(
            output, "parameter_admission_wait_age_seconds", model, "component",
            name, state.admission.age_ns / 1e9);
      }
    }
  }
  return status;
}

typedef struct loom_serve_metrics_counter_field_t {
  // Suffix shared by model and server Prometheus metric names.
  const char* name;
  // Counter units and ownership semantics.
  const char* description;
  // Byte offset of a uint64_t in loom_service_telemetry_counters_t.
  iree_host_size_t offset;
} loom_serve_metrics_counter_field_t;

static const loom_serve_metrics_counter_field_t metrics_counter_fields[] = {
    {"requests", "Requests reaching a model protocol, including rejections.",
     offsetof(loom_service_telemetry_counters_t, requests)},
    {"completed", "Successful responses copied into the HTTP carrier.",
     offsetof(loom_service_telemetry_counters_t, completed)},
    {"rejected", "Protocol, source validation or capacity rejections.",
     offsetof(loom_service_telemetry_counters_t, rejected)},
    {"cancelled", "Requests abandoned by peers or orderly shutdown.",
     offsetof(loom_service_telemetry_counters_t, cancelled)},
    {"failed", "Requests terminated by transport or execution failures.",
     offsetof(loom_service_telemetry_counters_t, failed)},
    {"input_tokens",
     "Tokens in completed model work, including abandoned work.",
     offsetof(loom_service_telemetry_counters_t, input_tokens)},
    {"output_tokens", "Selected model output tokens, including EOS.",
     offsetof(loom_service_telemetry_counters_t, output_tokens)},
    {"batches", "Completed model invocations or cohorts, not HTTP requests.",
     offsetof(loom_service_telemetry_counters_t, batches)},
};

static uint64_t loom_serve_http_metrics_counter_value(
    const loom_service_telemetry_counters_t* counters,
    const loom_serve_metrics_counter_field_t* field) {
  return *(const uint64_t*)((const uint8_t*)counters + field->offset);
}

static iree_status_t loom_serve_http_metrics_counters(
    loom_serve_registry_t* registry, iree_string_builder_t* output) {
  loom_service_telemetry_counters_t total;
  const bool available = loom_serve_registry_counters(registry, &total);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output,
      "# HELP loom_serve_server_counters_available Every model publishes work "
      "counters.\n"
      "# TYPE loom_serve_server_counters_available gauge\n"
      "loom_serve_server_counters_available %d\n",
      available));
  for (iree_host_size_t j = 0; j < IREE_ARRAYSIZE(metrics_counter_fields);
       ++j) {
    const loom_serve_metrics_counter_field_t* field =
        &metrics_counter_fields[j];
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output,
        "# HELP loom_serve_model_%s_total %s\n"
        "# TYPE loom_serve_model_%s_total counter\n",
        field->name, field->description, field->name));
    for (iree_host_size_t i = 0; i < loom_serve_registry_capacity(registry);
         ++i) {
      const loom_serve_registered_model_t* model =
          loom_serve_registry_at(registry, i);
      const loom_serve_service_t* service = &model->service;
      if (!service->telemetry.counters) {
        continue;
      }
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output, "loom_serve_model_%s_total{", field->name));
      IREE_RETURN_IF_ERROR(loom_serve_http_metrics_identity(output, model));
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output, "} %" PRIu64 "\n",
          loom_serve_http_metrics_counter_value(service->telemetry.counters,
                                                field)));
    }
    if (available) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output,
          "# HELP loom_serve_server_%s_total %s\n"
          "# TYPE loom_serve_server_%s_total counter\n"
          "loom_serve_server_%s_total %" PRIu64 "\n",
          field->name, field->description, field->name, field->name,
          loom_serve_http_metrics_counter_value(&total, field)));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_http_metrics_latency_prefix(
    iree_string_builder_t* output, const char* metric, const char* suffix,
    const loom_serve_registered_model_t* model, const char* outcome) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output, "loom_serve_%s_%s_seconds_%s{", model ? "model" : "server",
      metric, suffix));
  if (model) {
    IREE_RETURN_IF_ERROR(loom_serve_http_metrics_identity(output, model));
  }
  if (outcome) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, "%soutcome=\"%s\"", model ? "," : "", outcome));
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_http_metrics_histogram(
    iree_string_builder_t* output, const char* metric,
    const loom_serve_registered_model_t* model, const char* outcome,
    const loom_service_telemetry_latency_histogram_t* histogram) {
  const char* separator = model || outcome ? "," : "";
  uint64_t count = 0;
  for (iree_host_size_t i = 0; i < LOOM_SERVICE_TELEMETRY_LATENCY_BUCKET_COUNT;
       ++i) {
    count += histogram->buckets[i];
    IREE_RETURN_IF_ERROR(loom_serve_http_metrics_latency_prefix(
        output, metric, "bucket", model, outcome));
    if (i + 1 == LOOM_SERVICE_TELEMETRY_LATENCY_BUCKET_COUNT) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output, "%sle=\"+Inf\"} %" PRIu64 "\n", separator, count));
    } else {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output, "%sle=\"%.9g\"} %" PRIu64 "\n", separator,
          loom_service_telemetry_latency_bound_ns(i) / 1e9, count));
    }
  }
  IREE_RETURN_IF_ERROR(loom_serve_http_metrics_latency_prefix(
      output, metric, "count", model, outcome));
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_format(output, "} %" PRIu64 "\n", count));
  IREE_RETURN_IF_ERROR(loom_serve_http_metrics_latency_prefix(
      output, metric, "sum", model, outcome));
  return iree_string_builder_append_format(output, "} %.9g\n",
                                           histogram->sum_ns / 1e9);
}

static iree_status_t loom_serve_http_metrics_latency_values(
    iree_string_builder_t* output, const loom_serve_registered_model_t* model,
    const loom_service_telemetry_latency_t* latency) {
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(latency->outcomes); ++i) {
    IREE_RETURN_IF_ERROR(loom_serve_http_metrics_histogram(
        output, "request_duration", model,
        loom_service_telemetry_outcome_name(
            (loom_service_telemetry_outcome_t)i),
        &latency->outcomes[i]));
  }
  return loom_serve_http_metrics_histogram(output, "first_output", model, NULL,
                                           &latency->first_output);
}

static iree_status_t loom_serve_http_metrics_latency(
    loom_serve_registry_t* registry, iree_string_builder_t* output) {
  loom_service_telemetry_latency_t total;
  const bool available = loom_serve_registry_latency(registry, &total);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output,
      "# HELP loom_serve_server_latency_available Every model publishes "
      "request latency distributions.\n"
      "# TYPE loom_serve_server_latency_available gauge\n"
      "loom_serve_server_latency_available %d\n"
      "# HELP loom_serve_model_request_duration_seconds Model protocol receipt "
      "through terminal owner retirement, not peer receipt.\n"
      "# TYPE loom_serve_model_request_duration_seconds histogram\n"
      "# HELP loom_serve_model_first_output_seconds Model protocol receipt "
      "through first meaningful output accepted by the carrier, not peer "
      "receipt.\n"
      "# TYPE loom_serve_model_first_output_seconds histogram\n",
      available));
  for (iree_host_size_t i = 0; i < loom_serve_registry_capacity(registry);
       ++i) {
    const loom_serve_registered_model_t* model =
        loom_serve_registry_at(registry, i);
    if (model->service.telemetry.latency) {
      IREE_RETURN_IF_ERROR(loom_serve_http_metrics_latency_values(
          output, model, model->service.telemetry.latency));
    }
  }
  if (available) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
        output,
        "# HELP loom_serve_server_request_duration_seconds Model protocol "
        "receipt through terminal owner retirement, including removed "
        "registrations.\n"
        "# TYPE loom_serve_server_request_duration_seconds histogram\n"
        "# HELP loom_serve_server_first_output_seconds Model protocol receipt "
        "through first meaningful output accepted by the carrier, including "
        "removed registrations.\n"
        "# TYPE loom_serve_server_first_output_seconds histogram\n"));
    IREE_RETURN_IF_ERROR(
        loom_serve_http_metrics_latency_values(output, NULL, &total));
  }
  return iree_ok_status();
}

iree_status_t loom_serve_http_metrics_format(loom_serve_registry_t* registry,
                                             iree_string_builder_t* output) {
  for (iree_host_size_t i = 0; i < loom_serve_registry_capacity(registry);
       ++i) {
    loom_serve_registered_model_t* model = loom_serve_registry_at(registry, i);
    model->snapshot = loom_serve_registry_snapshot(model);
  }
  iree_string_builder_reset(output);
  iree_status_t status = iree_string_builder_append_cstring(
      output,
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"
      "Connection: close\r\n\r\n"
      "# HELP loom_serve_model_queued_requests Requests outside the active "
      "invocation or cohort.\n"
      "# TYPE loom_serve_model_queued_requests gauge\n");
  for (iree_host_size_t i = 0;
       i < loom_serve_registry_capacity(registry) && iree_status_is_ok(status);
       ++i) {
    const loom_serve_registered_model_t* model =
        loom_serve_registry_at(registry, i);
    status =
        loom_serve_http_metrics_sample(output, "queued_requests", model, NULL,
                                       NULL, model->snapshot.queued_requests);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(
        output,
        "# HELP loom_serve_model_active_requests Requests owned by the active "
        "invocation or cohort, not hardware utilization.\n"
        "# TYPE loom_serve_model_active_requests gauge\n");
  }
  for (iree_host_size_t i = 0;
       i < loom_serve_registry_capacity(registry) && iree_status_is_ok(status);
       ++i) {
    const loom_serve_registered_model_t* model =
        loom_serve_registry_at(registry, i);
    status =
        loom_serve_http_metrics_sample(output, "active_requests", model, NULL,
                                       NULL, model->snapshot.active_requests);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(
        output,
        "# HELP loom_serve_model_phase Current scheduler ownership phase.\n"
        "# TYPE loom_serve_model_phase gauge\n");
  }
  for (iree_host_size_t i = 0;
       i < loom_serve_registry_capacity(registry) && iree_status_is_ok(status);
       ++i) {
    const loom_serve_registered_model_t* model =
        loom_serve_registry_at(registry, i);
    status = loom_serve_http_metrics_sample(output, "phase", model, "phase",
                                            model->snapshot.phase, 1);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(
        output,
        "# HELP loom_serve_model_oldest_queued_age_seconds Time since the "
        "oldest "
        "queued request was accepted, or zero if empty.\n"
        "# TYPE loom_serve_model_oldest_queued_age_seconds gauge\n");
  }
  for (iree_host_size_t i = 0;
       i < loom_serve_registry_capacity(registry) && iree_status_is_ok(status);
       ++i) {
    const loom_serve_registered_model_t* model =
        loom_serve_registry_at(registry, i);
    status = loom_serve_http_metrics_sample(
        output, "oldest_queued_age_seconds", model, NULL, NULL,
        model->snapshot.oldest_queued_age / 1e9);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(
        output,
        "# HELP loom_serve_model_oldest_active_age_seconds Time since the "
        "oldest "
        "active request was accepted, including prior queue residence, or zero "
        "if empty.\n"
        "# TYPE loom_serve_model_oldest_active_age_seconds gauge\n");
  }
  for (iree_host_size_t i = 0;
       i < loom_serve_registry_capacity(registry) && iree_status_is_ok(status);
       ++i) {
    const loom_serve_registered_model_t* model =
        loom_serve_registry_at(registry, i);
    status = loom_serve_http_metrics_sample(
        output, "oldest_active_age_seconds", model, NULL, NULL,
        model->snapshot.oldest_active_age / 1e9);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(
        output,
        "# HELP loom_serve_model_held_requests Requests held outside model "
        "admission.\n"
        "# TYPE loom_serve_model_held_requests gauge\n"
        "# HELP loom_serve_model_admission_open Whether new requests may enter "
        "the model.\n"
        "# TYPE loom_serve_model_admission_open gauge\n");
  }
  for (iree_host_size_t i = 0;
       i < loom_serve_registry_capacity(registry) && iree_status_is_ok(status);
       ++i) {
    const loom_serve_registered_model_t* model =
        loom_serve_registry_at(registry, i);
    status = loom_serve_http_metrics_sample(output, "held_requests", model,
                                            NULL, NULL, model->held_count);
    if (iree_status_is_ok(status)) {
      status = loom_serve_http_metrics_sample(output, "admission_open", model,
                                              NULL, NULL, !model->closed);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_metrics_parameters(registry, output);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_metrics_counters(registry, output);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_metrics_latency(registry, output);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_metrics_extensions(registry, output);
  }
  return status;
}
