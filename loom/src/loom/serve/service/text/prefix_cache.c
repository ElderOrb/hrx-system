// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/prefix_cache.h"

#include <string.h>

#include "loom/serve/service/text/retention.h"

iree_status_t loom_serve_text_prefix_cache_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_prefix_cache_t* out_cache) {
  *out_cache = (loom_serve_text_prefix_cache_t){
      .host_allocator = host_allocator, .capacity = capacity};
  if (!capacity) {
    return iree_ok_status();
  }
  return iree_allocator_malloc_array(host_allocator, capacity,
                                     sizeof(*out_cache->entries),
                                     (void**)&out_cache->entries);
}

void loom_serve_text_prefix_cache_reset(loom_serve_text_prefix_cache_t* cache,
                                        iree_status_code_t terminal_code) {
  for (iree_host_size_t i = 0; cache->entries && i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (terminal_code == IREE_STATUS_OK) {
      loom_serve_text_checkpoint_release(entry->state);
    }
    iree_allocator_free(cache->host_allocator, entry->tokens);
    loom_serve_text_chat_media_identity_deinitialize(&entry->media);
    memset(entry, 0, sizeof(*entry));
  }
  cache->count = 0;
}

void loom_serve_text_prefix_cache_deinitialize(
    loom_serve_text_prefix_cache_t* cache) {
  iree_allocator_free(cache->host_allocator, cache->entries);
  memset(cache, 0, sizeof(*cache));
}

loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens) {
  loom_serve_text_prefix_entry_t* selected = NULL;
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (entry->state && entry->count < count &&
        (!selected || entry->count > selected->count) &&
        loom_serve_text_chat_media_identity_equal_chat(&entry->media, chat) &&
        !memcmp(entry->tokens, tokens, entry->count * sizeof(*tokens))) {
      selected = entry;
    }
  }
  return selected;
}

void loom_serve_text_prefix_cache_touch(loom_serve_text_prefix_cache_t* cache,
                                        loom_serve_text_prefix_entry_t* entry) {
  entry->serial = ++cache->serial;
}

void loom_serve_text_prefix_cache_release(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_entry_t* entry) {
  loom_serve_text_checkpoint_release(entry->state);
  iree_allocator_free(cache->host_allocator, entry->tokens);
  loom_serve_text_chat_media_identity_deinitialize(&entry->media);
  memset(entry, 0, sizeof(*entry));
  --cache->count;
}

static bool loom_serve_text_prefix_cache_eligible(
    const loom_serve_text_prefix_entry_t* entry,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  return entry->state && !entry->pending && entry != protected_entry;
}

void loom_serve_text_prefix_cache_select_reclaimable(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    const loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (loom_serve_text_prefix_cache_eligible(entry, protected_entry)) {
      loom_serve_text_retention_add_checkpoint(entry->state);
    }
  }
}

static loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_oldest(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  loom_serve_text_prefix_entry_t* oldest_unpinned = NULL;
  loom_serve_text_prefix_entry_t* oldest_pinned = NULL;
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (!loom_serve_text_prefix_cache_eligible(entry, protected_entry)) {
      continue;
    }
    if (entry->pinned) {
      if (!oldest_pinned || entry->serial < oldest_pinned->serial) {
        oldest_pinned = entry;
      }
    } else {
      if (!oldest_unpinned || entry->serial < oldest_unpinned->serial) {
        oldest_unpinned = entry;
      }
    }
  }
  return oldest_unpinned ? oldest_unpinned : oldest_pinned;
}

bool loom_serve_text_prefix_cache_evict(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  loom_serve_text_prefix_entry_t* entry =
      loom_serve_text_prefix_cache_oldest(cache, protected_entry);
  if (!entry) {
    return false;
  }
  loom_serve_text_prefix_cache_release(cache, entry);
  return true;
}

iree_status_t loom_serve_text_prefix_cache_submit(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    loom_serve_text_row_t* row, iree_host_size_t count, const int32_t* tokens,
    iree_host_size_t extension_start, bool tail, bool pinned,
    const loom_serve_text_prefix_entry_t* protected_entry, bool* out_evicted,
    loom_runtime_execution_frontier_t* out_frontier,
    loom_serve_text_prefix_entry_t** out_entry) {
  *out_evicted = false;
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  if (out_entry) {
    *out_entry = NULL;
  }
  // Include equality when checking ancestors; admission itself is strict.
  loom_serve_text_prefix_entry_t* ancestor =
      loom_serve_text_prefix_cache_find(cache, chat, count + 1, tokens);
  loom_serve_text_prefix_entry_t* entry = NULL;
  if (pinned) {
    if (ancestor && ancestor->count == count) {
      const bool promoted = !ancestor->pinned;
      ancestor->pinned = true;
      ancestor->tail = false;
      loom_serve_text_prefix_cache_touch(cache, ancestor);
      if (promoted && out_entry) {
        *out_entry = ancestor;
      }
      return iree_ok_status();
    }
  } else if (tail) {
    if (ancestor && ancestor->count == count) {
      return iree_ok_status();
    }
    // The previous turn's prompt-end frontier is covered by this one; reusing
    // its record keeps one growing conversation from filling the table.
    // Never overwrite a pinned composable-context breakpoint.
    if (ancestor && ancestor->tail && !ancestor->pinned &&
        loom_serve_text_prefix_cache_eligible(ancestor, protected_entry)) {
      entry = ancestor;
    }
  } else if (ancestor &&
             (cache->count == cache->capacity || count < extension_start ||
              ancestor->count >= extension_start)) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < cache->capacity && !entry; ++i) {
    if (!cache->entries[i].state) {
      entry = &cache->entries[i];
    }
  }
  if (!entry) {
    loom_serve_text_prefix_entry_t* candidate =
        loom_serve_text_prefix_cache_oldest(cache, protected_entry);
    if (candidate && (!candidate->pinned || pinned || !ancestor)) {
      entry = candidate;
    }
  }
  if (!entry) {
    return iree_ok_status();
  }
  int32_t* copy = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_clone(
      cache->host_allocator,
      iree_make_const_byte_span(tokens, count * sizeof(*tokens)),
      (void**)&copy));
  loom_serve_text_chat_media_identity_t media = {0};
  iree_status_t status = loom_serve_text_chat_media_identity_initialize(
      chat, cache->host_allocator, &media);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(cache->host_allocator, copy);
    return status;
  }
  if (entry->state) {
    loom_serve_text_prefix_cache_release(cache, entry);
    *out_evicted = true;
  }
  status = loom_serve_text_row_submit_pin(row, &entry->state, out_frontier);
  if (iree_status_is_ok(status) && entry->state) {
    entry->tokens = copy;
    entry->count = count;
    entry->media = media;
    entry->tail = pinned ? false : tail;
    entry->pinned = pinned;
    entry->from_disk = false;
    loom_serve_text_prefix_cache_touch(cache, entry);
    ++cache->count;
    if (out_entry) {
      *out_entry = entry;
    }
  } else {
    iree_allocator_free(cache->host_allocator, copy);
    loom_serve_text_chat_media_identity_deinitialize(&media);
  }
  return status;
}

bool loom_serve_text_prefix_cache_can_import(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* replaceable_entry) {
  if (!cache->capacity) {
    return false;
  }
  if (cache->count < cache->capacity) {
    return true;
  }
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    const loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (!entry->state ||
        loom_serve_text_prefix_cache_eligible(entry, replaceable_entry)) {
      return true;
    }
  }
  return replaceable_entry && replaceable_entry->state &&
         !replaceable_entry->pending;
}

iree_status_t loom_serve_text_prefix_cache_import_cold(
    loom_serve_text_prefix_cache_t* cache, loom_serve_text_model_t* model,
    const loom_serve_text_chat_t* chat, uint32_t position,
    uint32_t source_position, bool tail, bool pinned, const int32_t* tokens,
    loom_runtime_snapshot_t* snapshot,
    const loom_serve_text_prefix_entry_t* protected_entry, bool* out_evicted,
    loom_serve_text_prefix_entry_t** out_entry) {
  *out_evicted = false;
  *out_entry = NULL;
  if (!cache->capacity || !position || !tokens || !snapshot) {
    return iree_ok_status();
  }
  const iree_host_size_t count = (iree_host_size_t)position;
  if (count > IREE_HOST_SIZE_MAX / sizeof(*tokens)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "cold prefix token count exceeds host address space");
  }
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* existing = &cache->entries[i];
    if (existing->state && existing->count == count &&
        loom_serve_text_chat_media_identity_equal_chat(&existing->media,
                                                       chat) &&
        !memcmp(existing->tokens, tokens, count * sizeof(*tokens))) {
      existing->pinned |= pinned;
      if (existing->pinned) {
        existing->tail = false;
      }
      loom_serve_text_prefix_cache_touch(cache, existing);
      *out_entry = existing;
      return iree_ok_status();
    }
  }
  loom_serve_text_prefix_entry_t* entry = NULL;
  for (iree_host_size_t i = 0; i < cache->capacity && !entry; ++i) {
    if (!cache->entries[i].state) {
      entry = &cache->entries[i];
    }
  }
  if (!entry) {
    entry = loom_serve_text_prefix_cache_oldest(cache, protected_entry);
  }
  if (!entry && protected_entry && protected_entry->state &&
      !protected_entry->pending) {
    for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
      if (&cache->entries[i] == protected_entry) {
        entry = &cache->entries[i];
        break;
      }
    }
  }
  if (!entry) {
    return iree_ok_status();
  }
  // Validate snapshot geometry BEFORE evicting any existing RAM entry (in
  // particular when upgrading |protected_entry| in place).
  const iree_host_size_t expected_bytes =
      loom_serve_text_model_snapshot_bytes(model, position);
  if (position > loom_serve_text_model_context_capacity(model) ||
      !expected_bytes ||
      loom_runtime_snapshot_size(snapshot) != expected_bytes) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "cold prefix snapshot does not match model geometry");
  }
  int32_t* copy = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_clone(
      cache->host_allocator,
      iree_make_const_byte_span(tokens, count * sizeof(*tokens)),
      (void**)&copy));
  loom_serve_text_chat_media_identity_t media = {0};
  iree_status_t status = loom_serve_text_chat_media_identity_initialize(
      chat, cache->host_allocator, &media);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(cache->host_allocator, copy);
    return status;
  }
  if (entry->state) {
    loom_serve_text_prefix_cache_release(cache, entry);
    *out_evicted = true;
  }
  loom_serve_text_checkpoint_t* checkpoint = NULL;
  status = loom_serve_text_model_import_cold_checkpoint(
      model, position, source_position, snapshot, &checkpoint);
  if (iree_status_is_ok(status) && checkpoint) {
    entry->state = checkpoint;
    entry->tokens = copy;
    entry->count = count;
    entry->media = media;
    entry->pending = 0;
    entry->tail = pinned ? false : tail;
    entry->pinned = pinned;
    entry->from_disk = true;
    loom_serve_text_prefix_cache_touch(cache, entry);
    ++cache->count;
    *out_entry = entry;
  } else {
    iree_allocator_free(cache->host_allocator, copy);
    loom_serve_text_chat_media_identity_deinitialize(&media);
  }
  return status;
}
