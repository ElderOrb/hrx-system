// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVER_MODEL_REGISTRATION_H_
#define LOOM_SERVE_SERVER_MODEL_REGISTRATION_H_

#include "loom/runtime/device/device.h"
#include "loom/runtime/program/preparation.h"
#include "loom/serve/server/configuration.h"
#include "loom/serve/server/registry.h"
#include "loom/serve/service/text/prefix_disk_store.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_model_registration_options_t {
  // Borrowed application group and host, surviving every registration
  // operation.
  loom_runtime_device_group_t* device_group;
  // Nonnegative periodic observation interval; zero disables periodic samples.
  iree_duration_t heartbeat_interval;
  // Optional server-wide persistent NVMe prefix cache defaults for text models.
  // Empty directory disables disk caching unless overridden per deployment.
  loom_serve_text_prefix_disk_options_t prefix_disk;
} loom_serve_model_registration_options_t;

// The options remain borrowed until the registry is successfully destroyed.
// Source-defined text, image, speech, recognition, and vector adapters share
// the task pool and registration ownership contract. Each declaration supplies
// its resolved device index within this group; no default placement occurs
// here.
loom_serve_registration_factory_t loom_serve_model_registration_factory(
    const loom_serve_model_registration_options_t* options);

// Merges per-deployment text configuration overrides on top of server-wide
// persistent NVMe prefix cache defaults. If server_defaults is all-zero,
// omitted deployment overrides fall back to
// loom_serve_text_prefix_disk_options_default().
loom_serve_text_prefix_disk_options_t loom_serve_text_merge_prefix_disk_options(
    const loom_serve_text_prefix_disk_options_t* server_defaults,
    const loom_serve_text_configuration_t* text);

// Computes a deterministic 32-byte SHA-256 fingerprint scoping persistent NVMe
// prefix cache entries for a prepared text deployment. Covers
// |storage_fingerprint|, structural text configuration fields, deployment
// options JSON, tokenizer/program/source bytes (including card providers and
// uploaded packages), evaluated |preparation| bound parameter sources and
// policy files (when non-NULL, covering weights.loom, shards, draft weights,
// and directory weights), parameter file basename + size + head/tail 64 KiB
// digests, and any optional vision image component.
iree_status_t loom_serve_text_compute_model_fingerprint(
    const uint8_t storage_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES],
    const loom_serve_model_configuration_t* configuration,
    const loom_runtime_preparation_t* preparation,
    iree_allocator_t host_allocator,
    uint8_t out_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES]);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVE_SERVER_MODEL_REGISTRATION_H_
