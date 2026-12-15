// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/vocab_mask.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/byte_level_tables.h"
#include "iree/tokenizer/decoder/byte_fallback.h"
#include "iree/tokenizer/vocab/vocab.h"

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

// Reverse-maps a GPT-2 ByteLevel token string to exact raw bytes.
// Preserves partial multi-byte UTF-8 sequences (e.g. 0xC3, 0xA0) without
// replacing them with U+FFFD, while passing through non-ByteLevel codepoints
// (e.g. literal spaces or CJK in added tokens) as their original UTF-8 bytes.
static iree_host_size_t loom_byte_level_reverse_map(
    iree_string_view_t token_text, uint8_t* out_bytes) {
  iree_host_size_t count = 0;
  iree_host_size_t pos = 0;
  while (pos < token_text.size) {
    const iree_host_size_t prev = pos;
    const uint32_t cp = iree_unicode_utf8_decode(token_text, &pos);
    if (cp >= 0x100u && cp <= 0x143u) {
      out_bytes[count++] =
          iree_tokenizer_byte_level_reverse_mapping[cp - 0x100u];
    } else if (iree_tokenizer_byte_level_is_identity(cp)) {
      out_bytes[count++] = (uint8_t)cp;
    } else {
      const iree_host_size_t span_len = pos - prev;
      memcpy(out_bytes + count, token_text.data + prev, span_len);
      count += span_len;
    }
  }
  return count;
}

// Simulates what ByteLevel decoder emits when decoding a single isolated token
// (used only to confirm whether |tokenizer| uses a ByteLevel decoder).
static iree_host_size_t loom_byte_level_simulate_single_decode(
    iree_string_view_t token_text, uint8_t* out_bytes,
    iree_host_size_t out_capacity) {
  uint8_t pending[4];
  iree_host_size_t pending_count = 0;
  iree_host_size_t written = 0;
  iree_host_size_t pos = 0;
  static const uint8_t kReplacement[3] = {0xEF, 0xBF, 0xBD};

  while (pos < token_text.size) {
    const iree_host_size_t prev = pos;
    const uint32_t cp = iree_unicode_utf8_decode(token_text, &pos);
    bool is_mapped = false;
    uint8_t mapped = 0;
    if (cp >= 0x100u && cp <= 0x143u) {
      mapped = iree_tokenizer_byte_level_reverse_mapping[cp - 0x100u];
      is_mapped = true;
    } else if (iree_tokenizer_byte_level_is_identity(cp)) {
      mapped = (uint8_t)cp;
      is_mapped = true;
    }
    if (is_mapped) {
      pending[pending_count++] = mapped;
      const iree_host_size_t expected =
          iree_unicode_utf8_sequence_length(pending[0]);
      if (pending_count >= expected || pending_count >= 4) {
        if (iree_unicode_utf8_is_valid_sequence(pending, pending_count)) {
          if (written + pending_count > out_capacity) return 0;
          memcpy(out_bytes + written, pending, pending_count);
          written += pending_count;
        } else {
          if (written + pending_count * 3 > out_capacity) return 0;
          for (iree_host_size_t k = 0; k < pending_count; ++k) {
            memcpy(out_bytes + written, kReplacement, 3);
            written += 3;
          }
        }
        pending_count = 0;
      }
    } else {
      if (pending_count > 0) {
        if (written + 3 > out_capacity) return 0;
        memcpy(out_bytes + written, kReplacement, 3);
        written += 3;
        pending_count = 0;
      }
      if (cp == IREE_UNICODE_REPLACEMENT_CHAR) {
        if (written + 3 > out_capacity) return 0;
        memcpy(out_bytes + written, kReplacement, 3);
        written += 3;
      } else {
        const iree_host_size_t span_len = pos - prev;
        if (written + span_len > out_capacity) return 0;
        memcpy(out_bytes + written, token_text.data + prev, span_len);
        written += span_len;
      }
    }
  }
  if (pending_count > 0) {
    if (written + 3 > out_capacity) return 0;
    memcpy(out_bytes + written, kReplacement, 3);
    written += 3;
  }
  return written;
}

// Decodes a single token using reusable decode state storage.
static iree_status_t loom_decode_single_token(
    const iree_tokenizer_t* tokenizer, iree_byte_span_t state_storage,
    int32_t token_id, char* out_buf, iree_host_size_t out_capacity,
    iree_host_size_t* out_length) {
  *out_length = 0;
  iree_tokenizer_decode_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(iree_tokenizer_decode_state_initialize(
      tokenizer, IREE_TOKENIZER_DECODE_FLAG_NONE, state_storage, &state));

  iree_tokenizer_token_id_t id = token_id;
  iree_tokenizer_token_id_list_t list = {1, &id};
  iree_mutable_string_view_t out_view =
      iree_make_mutable_string_view(out_buf, out_capacity);
  iree_host_size_t consumed = 0;
  iree_host_size_t written = 0;
  iree_status_t status = iree_tokenizer_decode_state_feed(
      state, list, out_view, &consumed, &written);
  iree_host_size_t total = written;
  if (iree_status_is_ok(status)) {
    iree_mutable_string_view_t rem =
        iree_make_mutable_string_view(out_buf + total, out_capacity - total);
    iree_host_size_t final_written = 0;
    status = iree_tokenizer_decode_state_finalize(state, rem, &final_written);
    total += final_written;
  }
  iree_tokenizer_decode_state_deinitialize(state);
  if (iree_status_is_ok(status)) {
    *out_length = total;
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Compressed Radix Byte Trie Builder
//===----------------------------------------------------------------------===//

typedef struct loom_trie_entry_t {
  uint32_t byte_offset;
  uint32_t byte_length;
  uint32_t token_id;
} loom_trie_entry_t;

static inline int loom_trie_entry_compare(const loom_trie_entry_t* a,
                                          const loom_trie_entry_t* b,
                                          const uint8_t* slab) {
  const uint32_t min_len =
      a->byte_length < b->byte_length ? a->byte_length : b->byte_length;
  if (min_len > 0) {
    const int cmp =
        memcmp(slab + a->byte_offset, slab + b->byte_offset, min_len);
    if (cmp != 0) return cmp;
  }
  if (a->byte_length != b->byte_length) {
    return a->byte_length < b->byte_length ? -1 : 1;
  }
  if (a->token_id != b->token_id) {
    return a->token_id < b->token_id ? -1 : 1;
  }
  return 0;
}

// Deterministic bottom-up mergesort with insertion-sort base runs.
// Portable pure C11, O(N log N) worst case, thread-safe (no global state).
static void loom_trie_entries_sort(loom_trie_entry_t* entries,
                                   loom_trie_entry_t* scratch,
                                   uint32_t count, const uint8_t* slab) {
  const uint32_t kRun = 16;
  for (uint32_t start = 0; start < count; start += kRun) {
    const uint32_t end = (start + kRun < count) ? (start + kRun) : count;
    for (uint32_t i = start + 1; i < end; ++i) {
      const loom_trie_entry_t key = entries[i];
      uint32_t j = i;
      while (j > start &&
             loom_trie_entry_compare(&entries[j - 1], &key, slab) > 0) {
        entries[j] = entries[j - 1];
        --j;
      }
      entries[j] = key;
    }
  }
  if (count <= kRun) return;

  loom_trie_entry_t* src = entries;
  loom_trie_entry_t* dst = scratch;
  for (uint32_t width = kRun; width < count; width *= 2) {
    for (uint32_t left = 0; left < count; left += 2 * width) {
      const uint32_t mid =
          (left + width < count) ? (left + width) : count;
      const uint32_t right =
          (left + 2 * width < count) ? (left + 2 * width) : count;
      uint32_t i = left;
      uint32_t j = mid;
      uint32_t k = left;
      while (i < mid && j < right) {
        if (loom_trie_entry_compare(&src[i], &src[j], slab) <= 0) {
          dst[k++] = src[i++];
        } else {
          dst[k++] = src[j++];
        }
      }
      while (i < mid) dst[k++] = src[i++];
      while (j < right) dst[k++] = src[j++];
    }
    loom_trie_entry_t* tmp = src;
    src = dst;
    dst = tmp;
  }
  if (src != entries) {
    memcpy(entries, src, (size_t)count * sizeof(*entries));
  }
}

typedef struct loom_trie_work_item_t {
  uint32_t node_index;
  uint32_t lo;
  uint32_t hi;
  uint32_t depth;
} loom_trie_work_item_t;

static void loom_trie_deinitialize(iree_allocator_t allocator,
                                   loom_serve_text_vocab_trie_t* trie) {
  iree_allocator_free(allocator, trie->nodes);
  iree_allocator_free(allocator, trie->edges);
  iree_allocator_free(allocator, trie->token_ids);
  memset(trie, 0, sizeof(*trie));
}

// Builds a compressed radix trie from |entries[0..entry_count)| referencing
// |label_bytes|. |entries| is sorted in place. Empty-length entries terminate
// at root node 0.
static iree_status_t loom_trie_build(iree_allocator_t allocator,
                                     loom_trie_entry_t* entries,
                                     uint32_t entry_count,
                                     const uint8_t* label_bytes,
                                     loom_serve_text_vocab_trie_t* out_trie) {
  memset(out_trie, 0, sizeof(*out_trie));
  out_trie->label_bytes = label_bytes;
  if (entry_count == 0) {
    // Still allocate a single empty root node so callers can assume node 0.
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        allocator, sizeof(*out_trie->nodes), (void**)&out_trie->nodes));
    memset(out_trie->nodes, 0, sizeof(*out_trie->nodes));
    out_trie->node_count = 1;
    return iree_ok_status();
  }

  loom_trie_entry_t* scratch = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      allocator, (iree_host_size_t)entry_count * sizeof(*scratch),
      (void**)&scratch));
  loom_trie_entries_sort(entries, scratch, entry_count, label_bytes);
  iree_allocator_free(allocator, scratch);

  // Estimate capacities (radix trie has at most 2 * N + 1 nodes for distinct
  // strings; grow dynamically if long tokens split across UINT16_MAX labels).
  iree_host_size_t node_cap = (iree_host_size_t)entry_count + 16;
  iree_host_size_t edge_cap = (iree_host_size_t)entry_count + 16;
  iree_host_size_t work_cap = 256;
  loom_trie_work_item_t* work = NULL;
  iree_status_t status = iree_allocator_malloc(
      allocator, node_cap * sizeof(*out_trie->nodes), (void**)&out_trie->nodes);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(
        allocator, edge_cap * sizeof(*out_trie->edges),
        (void**)&out_trie->edges);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(
        allocator, (iree_host_size_t)entry_count * sizeof(*out_trie->token_ids),
        (void**)&out_trie->token_ids);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(allocator, work_cap * sizeof(*work),
                                   (void**)&work);
  }
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(allocator, work);
    loom_trie_deinitialize(allocator, out_trie);
    return status;
  }

  // Initialize root node 0.
  memset(&out_trie->nodes[0], 0, sizeof(out_trie->nodes[0]));
  out_trie->node_count = 1;
  out_trie->edge_count = 0;
  out_trie->token_id_count = 0;

  iree_host_size_t work_count = 0;
  work[work_count++] =
      (loom_trie_work_item_t){.node_index = 0, .lo = 0, .hi = entry_count, .depth = 0};

  while (work_count > 0 && iree_status_is_ok(status)) {
    const loom_trie_work_item_t item = work[--work_count];
    uint32_t lo = item.lo;
    const uint32_t hi = item.hi;
    uint32_t depth = item.depth;

    // For non-root nodes, compute the longest common prefix of [lo, hi) from
    // |depth|, capped at UINT16_MAX.
    if (item.node_index != 0) {
      const loom_trie_entry_t* first = &entries[lo];
      const loom_trie_entry_t* last = &entries[hi - 1];
      const uint32_t rem_first = first->byte_length - depth;
      const uint32_t rem_last = last->byte_length - depth;
      uint32_t max_lcp = rem_first < rem_last ? rem_first : rem_last;
      if (max_lcp > UINT16_MAX) max_lcp = UINT16_MAX;
      const uint8_t* p0 = label_bytes + first->byte_offset + depth;
      const uint8_t* p1 = label_bytes + last->byte_offset + depth;
      uint32_t lcp = 0;
      while (lcp < max_lcp && p0[lcp] == p1[lcp]) {
        ++lcp;
      }
      out_trie->nodes[item.node_index].label_offset = first->byte_offset + depth;
      out_trie->nodes[item.node_index].label_length = (uint16_t)lcp;
      depth += lcp;
    }

    // Emit any tokens terminating at exactly |depth|.
    const uint32_t tok_begin = out_trie->token_id_count;
    while (lo < hi && entries[lo].byte_length == depth) {
      out_trie->token_ids[out_trie->token_id_count++] = entries[lo].token_id;
      ++lo;
    }
    out_trie->nodes[item.node_index].token_begin = tok_begin;
    out_trie->nodes[item.node_index].token_count =
        out_trie->token_id_count - tok_begin;

    if (lo >= hi) {
      continue;
    }

    // Count distinct next bytes at |depth| (at most 256).
    uint32_t child_lo[256];
    uint32_t child_hi[256];
    uint8_t child_byte[256];
    uint32_t child_count = 0;
    uint32_t cursor = lo;
    while (cursor < hi) {
      const uint8_t b = label_bytes[entries[cursor].byte_offset + depth];
      const uint32_t group_start = cursor;
      ++cursor;
      while (cursor < hi &&
             label_bytes[entries[cursor].byte_offset + depth] == b) {
        ++cursor;
      }
      child_byte[child_count] = b;
      child_lo[child_count] = group_start;
      child_hi[child_count] = cursor;
      ++child_count;
    }

    // Reserve child nodes, edges, and work stack entries.
    if (out_trie->node_count + child_count > node_cap) {
      status = iree_allocator_grow_array(
          allocator, out_trie->node_count + child_count,
          sizeof(*out_trie->nodes), &node_cap, (void**)&out_trie->nodes);
    }
    if (iree_status_is_ok(status) &&
        out_trie->edge_count + child_count > edge_cap) {
      status = iree_allocator_grow_array(
          allocator, out_trie->edge_count + child_count,
          sizeof(*out_trie->edges), &edge_cap, (void**)&out_trie->edges);
    }
    if (iree_status_is_ok(status) && work_count + child_count > work_cap) {
      status = iree_allocator_grow_array(allocator, work_count + child_count,
                                         sizeof(*work), &work_cap,
                                         (void**)&work);
    }
    if (!iree_status_is_ok(status)) break;

    const uint32_t edge_begin = out_trie->edge_count;
    out_trie->nodes[item.node_index].edge_begin = edge_begin;
    out_trie->nodes[item.node_index].edge_count = (uint16_t)child_count;
    out_trie->edge_count += child_count;

    // Allocate children and push in reverse order so DFS visits in byte order.
    const uint32_t first_child = out_trie->node_count;
    out_trie->node_count += child_count;
    for (uint32_t c = 0; c < child_count; ++c) {
      const uint32_t child_idx = first_child + c;
      memset(&out_trie->nodes[child_idx], 0, sizeof(out_trie->nodes[child_idx]));
      out_trie->edges[edge_begin + c] = (loom_serve_text_vocab_trie_edge_t){
          .byte = child_byte[c],
          .reserved = {0, 0, 0},
          .child_node = child_idx,
      };
    }
    for (uint32_t c = child_count; c > 0; --c) {
      const uint32_t idx = c - 1;
      work[work_count++] = (loom_trie_work_item_t){
          .node_index = first_child + idx,
          .lo = child_lo[idx],
          .hi = child_hi[idx],
          .depth = depth,
      };
    }
  }

  iree_allocator_free(allocator, work);
  if (!iree_status_is_ok(status)) {
    loom_trie_deinitialize(allocator, out_trie);
  }
  return status;
}

static bool loom_trie_find_edge(const loom_serve_text_vocab_trie_t* trie,
                                uint32_t node_index, uint8_t byte,
                                uint32_t* out_child) {
  const loom_serve_text_vocab_trie_node_t* node = &trie->nodes[node_index];
  uint32_t lo = node->edge_begin;
  uint32_t hi = lo + node->edge_count;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2;
    const uint8_t eb = trie->edges[mid].byte;
    if (eb < byte) {
      lo = mid + 1;
    } else if (eb > byte) {
      hi = mid;
    } else {
      *out_child = trie->edges[mid].child_node;
      return true;
    }
  }
  return false;
}

bool loom_serve_text_vocab_trie_find_exact(
    const loom_serve_text_vocab_trie_t* trie, iree_const_byte_span_t bytes,
    uint32_t* out_node_index) {
  if (!trie || trie->node_count == 0) return false;
  uint32_t node = 0;
  iree_host_size_t pos = 0;
  while (pos < bytes.data_length) {
    uint32_t child = 0;
    if (!loom_trie_find_edge(trie, node, bytes.data[pos], &child)) {
      return false;
    }
    const loom_serve_text_vocab_trie_node_t* cn = &trie->nodes[child];
    if (pos + cn->label_length > bytes.data_length) {
      return false;
    }
    if (memcmp(trie->label_bytes + cn->label_offset, bytes.data + pos,
               cn->label_length) != 0) {
      return false;
    }
    pos += cn->label_length;
    node = child;
  }
  if (out_node_index) *out_node_index = node;
  return true;
}

bool loom_serve_text_vocab_trie_find_prefix(
    const loom_serve_text_vocab_trie_t* trie, iree_const_byte_span_t prefix,
    uint32_t* out_node_index, uint32_t* out_matched_in_node) {
  if (!trie || trie->node_count == 0) return false;
  uint32_t node = 0;
  iree_host_size_t pos = 0;
  if (prefix.data_length == 0) {
    if (out_node_index) *out_node_index = 0;
    if (out_matched_in_node) *out_matched_in_node = 0;
    return true;
  }
  while (pos < prefix.data_length) {
    uint32_t child = 0;
    if (!loom_trie_find_edge(trie, node, prefix.data[pos], &child)) {
      return false;
    }
    const loom_serve_text_vocab_trie_node_t* cn = &trie->nodes[child];
    const iree_host_size_t remaining = prefix.data_length - pos;
    const iree_host_size_t cmp_len =
        remaining < cn->label_length ? remaining : cn->label_length;
    if (memcmp(trie->label_bytes + cn->label_offset, prefix.data + pos,
               cmp_len) != 0) {
      return false;
    }
    pos += cmp_len;
    node = child;
    if (pos == prefix.data_length) {
      if (out_node_index) *out_node_index = node;
      if (out_matched_in_node) *out_matched_in_node = (uint32_t)cmp_len;
      return true;
    }
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Vocabulary Index Creation & Classification
//===----------------------------------------------------------------------===//

typedef struct loom_trie_entry_vec_t {
  loom_trie_entry_t* data;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_trie_entry_vec_t;

static iree_status_t loom_trie_entry_vec_push(iree_allocator_t allocator,
                                              loom_trie_entry_vec_t* vec,
                                              loom_trie_entry_t entry) {
  if (vec->count + 1 > vec->capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        allocator, vec->count + 1, sizeof(*vec->data), &vec->capacity,
        (void**)&vec->data));
  }
  vec->data[vec->count++] = entry;
  return iree_ok_status();
}

static int32_t loom_lookup_control_token(const iree_tokenizer_vocab_t* vocab,
                                         iree_host_size_t vocab_size,
                                         iree_string_view_t text) {
  const int32_t id = iree_tokenizer_vocab_lookup(vocab, text);
  if (id >= 0 && (iree_host_size_t)id < vocab_size) {
    return id;
  }
  return -1;
}

// Computes which UTF-8 DFA states (0..7) can reach START (state 0) via
// ordinary tokens in |index| without violating mode-specific byte restrictions.
// mode: 0 = json (no '"', '\\', < 0x20), 1 = xml (no '\0', '<'), 2 = text (no '\0', '<').
static uint8_t loom_compute_utf8_completability(
    const loom_serve_text_vocab_index_t* index, int mode) {
  uint8_t completable = (1u << LOOM_SERVE_TEXT_UTF8_START);
  bool changed = true;
  while (changed) {
    changed = false;
    for (uint8_t start_state = 1;
         start_state < LOOM_SERVE_TEXT_UTF8_STATE_COUNT; ++start_state) {
      if (completable & (1u << start_state)) continue;
      for (iree_host_size_t id = 0; id < index->vocab_size; ++id) {
        if (!(index->token_flags[id] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY)) {
          continue;
        }
        const uint32_t begin = index->token_byte_offsets[id];
        const uint32_t end = index->token_byte_offsets[id + 1];
        uint8_t st = start_state;
        bool ok = true;
        for (uint32_t p = begin; p < end; ++p) {
          const uint8_t b = index->token_bytes[p];
          if (st == LOOM_SERVE_TEXT_UTF8_START) {
            if (mode == 0 && (b < 0x20u || b == '"' || b == '\\')) {
              ok = false;
              break;
            }
            if ((mode == 1 || mode == 2) && (b == 0u || b == '<')) {
              ok = false;
              break;
            }
          }
          st = loom_serve_text_utf8_step(st, b);
          if (st == LOOM_SERVE_TEXT_UTF8_INVALID) {
            ok = false;
            break;
          }
        }
        if (ok && (completable & (1u << st))) {
          completable |= (1u << start_state);
          changed = true;
          break;
        }
      }
    }
  }
  return completable;
}

// Computes exact completability of:
// - 5-bit json_hex_completable (remaining hex digit counts 0..4),
// - 13-bit json_esc_completable (every JSON escape DFA state 0..12),
// - json_escape_completable (whether esc == SLASH can reach NONE).
static void loom_compute_json_escape_completability(
    loom_serve_text_vocab_index_t* index) {
  // 1. Track which exact remaining hex-digit counts (0..4) can complete to 0.
  uint8_t hex_comp = (1u << 0);  // bit 0 = 0 hex digits left (complete).
  bool changed = true;
  while (changed) {
    changed = false;
    for (int need = 1; need <= 4; ++need) {
      if (hex_comp & (1u << need)) continue;
      for (iree_host_size_t id = 0; id < index->vocab_size; ++id) {
        if (!(index->token_flags[id] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY)) {
          continue;
        }
        const uint32_t begin = index->token_byte_offsets[id];
        const uint32_t end = index->token_byte_offsets[id + 1];
        int rem = need;
        uint8_t utf8 = LOOM_SERVE_TEXT_UTF8_START;
        bool ok = true;
        for (uint32_t p = begin; p < end; ++p) {
          const uint8_t b = index->token_bytes[p];
          if (rem > 0) {
            if (!loom_serve_text_is_hex_digit(b)) {
              ok = false;
              break;
            }
            --rem;
          } else {
            if (utf8 == LOOM_SERVE_TEXT_UTF8_START &&
                (b < 0x20u || b == '"' || b == '\\')) {
              ok = false;
              break;
            }
            utf8 = loom_serve_text_utf8_step(utf8, b);
            if (utf8 == LOOM_SERVE_TEXT_UTF8_INVALID) {
              ok = false;
              break;
            }
          }
        }
        if (ok && (hex_comp & (1u << rem)) &&
            (index->utf8_completable_json & (1u << utf8))) {
          hex_comp |= (1u << need);
          changed = true;
          break;
        }
      }
    }
  }

  // 2. Track exact 13-state escape DFA completability back to ESC_NONE.
  uint16_t esc_comp = (1u << LOOM_SERVE_TEXT_JSON_ESC_NONE);
  changed = true;
  while (changed) {
    changed = false;
    for (uint8_t start_esc = 1;
         start_esc < LOOM_SERVE_TEXT_JSON_ESC_STATE_COUNT; ++start_esc) {
      if (esc_comp & (1u << start_esc)) continue;
      for (iree_host_size_t id = 0; id < index->vocab_size; ++id) {
        if (!(index->token_flags[id] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY)) {
          continue;
        }
        const uint32_t begin = index->token_byte_offsets[id];
        const uint32_t end = index->token_byte_offsets[id + 1];
        uint8_t esc = start_esc;
        uint8_t utf8 = LOOM_SERVE_TEXT_UTF8_START;
        bool ok = true;
        for (uint32_t p = begin; p < end; ++p) {
          const uint8_t b = index->token_bytes[p];
          if (esc != LOOM_SERVE_TEXT_JSON_ESC_NONE) {
            esc = loom_serve_text_json_esc_step(esc, b);
            if (esc == LOOM_SERVE_TEXT_JSON_ESC_INVALID) {
              ok = false;
              break;
            }
          } else {
            if (utf8 == LOOM_SERVE_TEXT_UTF8_START &&
                (b < 0x20u || b == '"' || b == '\\')) {
              ok = false;
              break;
            }
            utf8 = loom_serve_text_utf8_step(utf8, b);
            if (utf8 == LOOM_SERVE_TEXT_UTF8_INVALID) {
              ok = false;
              break;
            }
          }
        }
        if (ok && (esc_comp & (1u << esc)) &&
            (index->utf8_completable_json & (1u << utf8))) {
          esc_comp |= (1u << start_esc);
          changed = true;
          break;
        }
      }
    }
  }
  index->json_hex_completable = hex_comp;
  index->json_esc_completable = esc_comp;
  index->json_escape_completable =
      (esc_comp & (1u << LOOM_SERVE_TEXT_JSON_ESC_SLASH)) != 0;
}

// Simulates scanning |bytes| from (utf8=START, kmp=0) for an ASCII closing tag
// whose first character '<' never recurs inside |tag[1..tag_len-1]|.
// Returns:
//   -1: invalid UTF-8 or NUL byte encountered before completion
//    0: valid prefix staying open; |*out_end_utf8| is final UTF-8 state,
//       |*out_saw_lt| indicates whether '<' appeared
//    1: completed |tag| at byte offset |*out_close_end| (just after tag)
static int loom_scan_tag_body(const uint8_t* bytes, uint32_t length,
                              const char* tag, uint32_t tag_len,
                              uint8_t* out_end_utf8, bool* out_saw_lt,
                              uint32_t* out_close_end) {
  uint8_t utf8 = LOOM_SERVE_TEXT_UTF8_START;
  uint32_t kmp = 0;
  bool saw_lt = false;
  for (uint32_t i = 0; i < length; ++i) {
    const uint8_t b = bytes[i];
    if (b == 0u) return -1;
    if (utf8 == LOOM_SERVE_TEXT_UTF8_START) {
      if (b == '<') saw_lt = true;
      utf8 = loom_serve_text_utf8_step(utf8, b);
      if (utf8 == LOOM_SERVE_TEXT_UTF8_INVALID) return -1;
      if (utf8 == LOOM_SERVE_TEXT_UTF8_START) {
        if (b == (uint8_t)tag[kmp]) {
          ++kmp;
          if (kmp == tag_len) {
            *out_close_end = i + 1;
            return 1;
          }
        } else {
          kmp = (b == (uint8_t)tag[0]) ? 1u : 0u;
        }
      } else {
        kmp = 0;
      }
    } else {
      utf8 = loom_serve_text_utf8_step(utf8, b);
      if (utf8 == LOOM_SERVE_TEXT_UTF8_INVALID) return -1;
      kmp = 0;
    }
  }
  *out_end_utf8 = utf8;
  *out_saw_lt = saw_lt;
  return 0;
}

iree_status_t loom_serve_text_vocab_index_create(
    const iree_tokenizer_t* tokenizer, iree_host_size_t vocab_size,
    int32_t eos_token, iree_allocator_t host_allocator,
    loom_serve_text_vocab_index_t** out_index) {
  if (out_index) *out_index = NULL;
  if (!tokenizer || vocab_size == 0 ||
      vocab_size > (iree_host_size_t)INT32_MAX || !out_index) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "vocab index requires non-null tokenizer, valid vocab_size, and output");
  }
  if (eos_token >= 0 && (iree_host_size_t)eos_token >= vocab_size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "eos_token %d out of range for vocab_size %" PRIhsz,
                            eos_token, vocab_size);
  }
  const iree_tokenizer_vocab_t* vocab = iree_tokenizer_vocab(tokenizer);
  if (!vocab) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tokenizer has no vocabulary");
  }

  loom_serve_text_vocab_index_t* index = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*index), (void**)&index));
  memset(index, 0, sizeof(*index));
  index->host_allocator = host_allocator;
  index->vocab_size = vocab_size;
  index->mask_words = (vocab_size + 31u) / 32u;

  // Resolve special and structural control token IDs.
  if (eos_token >= 0) {
    index->eos_token = eos_token;
  } else {
    const int32_t vocab_eos = iree_tokenizer_vocab_special_ids(vocab).eos;
    if (vocab_eos >= 0 && (iree_host_size_t)vocab_eos < vocab_size) {
      index->eos_token = vocab_eos;
    } else {
      index->eos_token =
          loom_lookup_control_token(vocab, vocab_size, IREE_SV("<|im_end|>"));
    }
  }
  index->tool_call_open_token =
      loom_lookup_control_token(vocab, vocab_size, IREE_SV("<tool_call>"));
  index->tool_call_close_token =
      loom_lookup_control_token(vocab, vocab_size, IREE_SV("</tool_call>"));
  index->think_open_token =
      loom_lookup_control_token(vocab, vocab_size, IREE_SV("<think>"));
  index->think_close_token =
      loom_lookup_control_token(vocab, vocab_size, IREE_SV("</think>"));

  const iree_host_size_t mask_bytes = index->mask_words * sizeof(uint32_t);
  iree_status_t status = iree_allocator_malloc(
      host_allocator, (vocab_size + 1) * sizeof(uint32_t),
      (void**)&index->token_byte_offsets);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, vocab_size,
                                   (void**)&index->token_flags);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, mask_bytes,
                                   (void**)&index->mask_thinking);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, mask_bytes,
                                   (void**)&index->mask_auto_text);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, mask_bytes,
                                   (void**)&index->mask_json_string_safe);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, mask_bytes,
                                   (void**)&index->mask_json_string_stay);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(
        host_allocator, mask_bytes,
        (void**)&index->mask_json_string_stay_no_xml_close);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, mask_bytes,
                                   (void**)&index->mask_xml_string_safe);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, mask_bytes,
                                   (void**)&index->mask_xml_string_stay);
  }

  // Reusable decode state & scratch buffers.
  iree_host_size_t decode_state_size = 0;
  void* decode_state_buf = NULL;
  iree_host_size_t max_tok_len = iree_tokenizer_vocab_max_token_length(vocab);
  if (max_tok_len < 64) max_tok_len = 64;
  const iree_host_size_t work_buf_size = max_tok_len * 4 + 16;
  char* work_buf = NULL;
  uint8_t* sim_buf = NULL;
  if (iree_status_is_ok(status)) {
    status =
        iree_tokenizer_decode_state_calculate_size(tokenizer, &decode_state_size);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, decode_state_size,
                                   &decode_state_buf);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, work_buf_size,
                                   (void**)&work_buf);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, work_buf_size,
                                   (void**)&sim_buf);
  }

  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, sim_buf);
    iree_allocator_free(host_allocator, work_buf);
    iree_allocator_free(host_allocator, decode_state_buf);
    loom_serve_text_vocab_index_destroy(index);
    return status;
  }

  memset(index->token_flags, 0, vocab_size);
  memset(index->mask_thinking, 0, mask_bytes);
  memset(index->mask_auto_text, 0, mask_bytes);
  memset(index->mask_json_string_safe, 0, mask_bytes);
  memset(index->mask_json_string_stay, 0, mask_bytes);
  memset(index->mask_json_string_stay_no_xml_close, 0, mask_bytes);
  memset(index->mask_xml_string_safe, 0, mask_bytes);
  memset(index->mask_xml_string_stay, 0, mask_bytes);

  const iree_host_size_t vocab_capacity = iree_tokenizer_vocab_capacity(vocab);
  const iree_host_size_t scan_limit =
      vocab_capacity < vocab_size ? vocab_capacity : vocab_size;
  const iree_byte_span_t state_span =
      iree_make_byte_span(decode_state_buf, decode_state_size);

  // Detect whether tokenizer uses ByteLevel or ByteFallback decoding.
  bool is_byte_level = false;
  bool is_byte_fallback = false;
  uint32_t bl_probes = 0;
  for (iree_host_size_t id = 0; id < scan_limit && bl_probes < 64; ++id) {
    const iree_tokenizer_token_attr_t attrs =
        iree_tokenizer_vocab_token_attrs(vocab, (int32_t)id);
    if (iree_any_bit_set(attrs, IREE_TOKENIZER_TOKEN_ATTR_SPECIAL |
                                    IREE_TOKENIZER_TOKEN_ATTR_UNUSED |
                                    IREE_TOKENIZER_TOKEN_ATTR_CONTROL)) {
      continue;
    }
    const iree_string_view_t text =
        iree_tokenizer_vocab_token_text(vocab, (int32_t)id);
    bool has_bl_marker = false;
    iree_host_size_t pos = 0;
    while (pos < text.size) {
      const uint32_t cp = iree_unicode_utf8_decode(text, &pos);
      if ((cp >= 0x100u && cp <= 0x143u) ||
          (cp >= 0xA1u && cp <= 0xFFu &&
           iree_tokenizer_byte_level_is_identity(cp))) {
        has_bl_marker = true;
        break;
      }
    }
    if (!has_bl_marker) continue;
    ++bl_probes;

    iree_host_size_t decoded_len = 0;
    iree_status_t probe_status = loom_decode_single_token(
        tokenizer, state_span, (int32_t)id, work_buf, work_buf_size,
        &decoded_len);
    if (iree_status_is_ok(probe_status)) {
      const iree_host_size_t sim_len =
          loom_byte_level_simulate_single_decode(text, sim_buf, work_buf_size);
      if (decoded_len == sim_len &&
          memcmp(work_buf, sim_buf, decoded_len) == 0 &&
          (decoded_len != text.size ||
           memcmp(work_buf, text.data, decoded_len) != 0)) {
        is_byte_level = true;
        break;
      }
    } else {
      iree_status_ignore(probe_status);
    }
  }

  if (!is_byte_level) {
    uint32_t bf_probes = 0;
    for (iree_host_size_t id = 0; id < scan_limit && bf_probes < 64; ++id) {
      const iree_tokenizer_token_attr_t attrs =
          iree_tokenizer_vocab_token_attrs(vocab, (int32_t)id);
      if (iree_any_bit_set(attrs, IREE_TOKENIZER_TOKEN_ATTR_SPECIAL |
                                      IREE_TOKENIZER_TOKEN_ATTR_UNUSED |
                                      IREE_TOKENIZER_TOKEN_ATTR_CONTROL)) {
        continue;
      }
      const iree_string_view_t text =
          iree_tokenizer_vocab_token_text(vocab, (int32_t)id);
      uint8_t byte_val = 0;
      if (!iree_tokenizer_decoder_byte_fallback_parse_byte_token(text,
                                                                 &byte_val)) {
        continue;
      }
      ++bf_probes;
      iree_host_size_t decoded_len = 0;
      iree_status_t probe_status = loom_decode_single_token(
          tokenizer, state_span, (int32_t)id, work_buf, work_buf_size,
          &decoded_len);
      if (iree_status_is_ok(probe_status)) {
        if (byte_val < 0x80u && decoded_len == 1 &&
            (uint8_t)work_buf[0] == byte_val) {
          is_byte_fallback = true;
          break;
        } else if (byte_val >= 0x80u && decoded_len == 3 &&
                   (uint8_t)work_buf[0] == 0xEFu &&
                   (uint8_t)work_buf[1] == 0xBFu &&
                   (uint8_t)work_buf[2] == 0xBDu) {
          is_byte_fallback = true;
          break;
        }
      } else {
        iree_status_ignore(probe_status);
      }
    }
  }

  // Extract raw bytes for all tokens into a single growable slab.
  iree_host_size_t bytes_cap = vocab_size * 6 + 64;
  iree_host_size_t bytes_used = 0;
  status = iree_allocator_malloc(host_allocator, bytes_cap,
                                 (void**)&index->token_bytes);

  for (iree_host_size_t id = 0; id < vocab_size && iree_status_is_ok(status);
       ++id) {
    index->token_byte_offsets[id] = (uint32_t)bytes_used;
    const int32_t tid = (int32_t)id;
    const bool is_structural =
        (tid == index->tool_call_open_token) ||
        (tid == index->tool_call_close_token) ||
        (tid == index->think_open_token) || (tid == index->think_close_token);

    if (id >= vocab_capacity) {
      index->token_flags[id] = LOOM_SERVE_TEXT_VOCAB_TOKEN_SPECIAL;
      continue;
    }
    const iree_tokenizer_token_attr_t attrs =
        iree_tokenizer_vocab_token_attrs(vocab, tid);
    const bool is_unused =
        iree_any_bit_set(attrs, IREE_TOKENIZER_TOKEN_ATTR_UNUSED);
    const bool is_special =
        (tid == index->eos_token) || is_unused ||
        iree_any_bit_set(attrs, IREE_TOKENIZER_TOKEN_ATTR_SPECIAL |
                                    IREE_TOKENIZER_TOKEN_ATTR_CONTROL);

    const iree_string_view_t text = iree_tokenizer_vocab_token_text(vocab, tid);
    const uint8_t* raw_ptr = NULL;
    iree_host_size_t raw_len = 0;

    if (is_structural) {
      index->token_flags[id] = LOOM_SERVE_TEXT_VOCAB_TOKEN_STRUCTURAL;
      raw_ptr = (const uint8_t*)text.data;
      raw_len = text.size;
    } else if (is_special) {
      index->token_flags[id] = LOOM_SERVE_TEXT_VOCAB_TOKEN_SPECIAL;
      if (!is_unused) {
        raw_ptr = (const uint8_t*)text.data;
        raw_len = text.size;
      }
    } else if (text.size > 0) {
      uint8_t bf_byte = 0;
      if (is_byte_level) {
        raw_len = loom_byte_level_reverse_map(text, (uint8_t*)work_buf);
        raw_ptr = (const uint8_t*)work_buf;
      } else if (is_byte_fallback &&
                 iree_tokenizer_decoder_byte_fallback_parse_byte_token(
                     text, &bf_byte)) {
        work_buf[0] = (char)bf_byte;
        raw_ptr = (const uint8_t*)work_buf;
        raw_len = 1;
      } else {
        status = loom_decode_single_token(tokenizer, state_span, tid, work_buf,
                                          work_buf_size, &raw_len);
        raw_ptr = (const uint8_t*)work_buf;
      }
      if (iree_status_is_ok(status) && raw_len > 0) {
        index->token_flags[id] = LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY;
      }
    }

    if (iree_status_is_ok(status) && raw_len > 0) {
      if (bytes_used + raw_len > UINT32_MAX) {
        status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "decoded vocabulary exceeds 4GiB");
        break;
      }
      if (bytes_used + raw_len > bytes_cap) {
        status = iree_allocator_grow_array(host_allocator, bytes_used + raw_len,
                                           1, &bytes_cap,
                                           (void**)&index->token_bytes);
        if (!iree_status_is_ok(status)) break;
      }
      memcpy(index->token_bytes + bytes_used, raw_ptr, raw_len);
      bytes_used += raw_len;
    }
  }
  index->token_byte_offsets[vocab_size] = (uint32_t)bytes_used;
  index->token_bytes_size = (uint32_t)bytes_used;

  iree_allocator_free(host_allocator, sim_buf);
  iree_allocator_free(host_allocator, work_buf);
  iree_allocator_free(host_allocator, decode_state_buf);

  if (!iree_status_is_ok(status)) {
    loom_serve_text_vocab_index_destroy(index);
    return status;
  }

  // Precompute UTF-8 and JSON escape completability across ordinary tokens.
  index->utf8_completable_json = loom_compute_utf8_completability(index, 0);
  index->utf8_completable_xml = loom_compute_utf8_completability(index, 1);
  index->utf8_completable_text = loom_compute_utf8_completability(index, 2);
  loom_compute_json_escape_completability(index);

  // Classify every ordinary token for bitmasks and suffix tries.
  loom_trie_entry_vec_t main_entries = {0};
  loom_trie_entry_vec_t json_close_entries = {0};
  loom_trie_entry_vec_t json_close_no_xml_entries = {0};
  loom_trie_entry_vec_t xml_close_entries = {0};
  loom_trie_entry_vec_t think_close_entries = {0};
  loom_trie_entry_vec_t tool_open_entries = {0};

  for (iree_host_size_t id = 0; id < vocab_size && iree_status_is_ok(status);
       ++id) {
    if (!(index->token_flags[id] & LOOM_SERVE_TEXT_VOCAB_TOKEN_ORDINARY)) {
      continue;
    }
    const uint32_t begin = index->token_byte_offsets[id];
    const uint32_t end = index->token_byte_offsets[id + 1];
    const uint32_t len = end - begin;
    const uint8_t* bytes = index->token_bytes + begin;

    status = loom_trie_entry_vec_push(
        host_allocator, &main_entries,
        (loom_trie_entry_t){.byte_offset = begin, .byte_length = len, .token_id = (uint32_t)id});
    if (!iree_status_is_ok(status)) break;

    // 1. Check complete valid UTF-8 flag.
    {
      uint8_t utf8 = LOOM_SERVE_TEXT_UTF8_START;
      for (uint32_t i = 0; i < len; ++i) {
        utf8 = loom_serve_text_utf8_step(utf8, bytes[i]);
        if (utf8 == LOOM_SERVE_TEXT_UTF8_INVALID) break;
      }
      if (utf8 == LOOM_SERVE_TEXT_UTF8_START) {
        index->token_flags[id] |= LOOM_SERVE_TEXT_VOCAB_TOKEN_VALID_UTF8;
      }
    }

    // 2. JSON string classification from (utf8=0, esc=0, kmp=0).
    {
      static const char kXmlCloseTag[] = "</parameter>";
      uint8_t utf8 = LOOM_SERVE_TEXT_UTF8_START;
      uint8_t esc = LOOM_SERVE_TEXT_JSON_ESC_NONE;
      uint8_t kmp = 0;
      bool saw_backslash = false;
      bool saw_xml_close = false;
      bool invalid = false;
      bool closed = false;
      uint32_t close_after = 0;
      for (uint32_t i = 0; i < len; ++i) {
        const uint8_t b = bytes[i];
        if (esc == LOOM_SERVE_TEXT_JSON_ESC_NONE) {
          if (utf8 == LOOM_SERVE_TEXT_UTF8_START) {
            if (b == '"') {
              closed = true;
              close_after = i + 1;
              break;
            }
            if (b == '\\') {
              saw_backslash = true;
              esc = LOOM_SERVE_TEXT_JSON_ESC_SLASH;
              kmp = 0;
              continue;
            }
            if (b < 0x20u) {
              invalid = true;
              break;
            }
            utf8 = loom_serve_text_utf8_step(utf8, b);
            if (utf8 == LOOM_SERVE_TEXT_UTF8_INVALID) {
              invalid = true;
              break;
            }
            if (utf8 == LOOM_SERVE_TEXT_UTF8_START) {
              if (b == (uint8_t)kXmlCloseTag[kmp]) {
                ++kmp;
                if (kmp == 12u) {
                  saw_xml_close = true;
                  kmp = 0;
                }
              } else {
                kmp = (b == '<') ? 1u : 0u;
              }
            } else {
              kmp = 0;
            }
          } else {
            utf8 = loom_serve_text_utf8_step(utf8, b);
            if (utf8 == LOOM_SERVE_TEXT_UTF8_INVALID) {
              invalid = true;
              break;
            }
            kmp = 0;
          }
        } else {
          esc = loom_serve_text_json_esc_step(esc, b);
          if (esc == LOOM_SERVE_TEXT_JSON_ESC_INVALID) {
            invalid = true;
            break;
          }
          kmp = 0;
        }
      }
      if (closed) {
        const loom_trie_entry_t entry = {.byte_offset = begin + close_after,
                                         .byte_length = len - close_after,
                                         .token_id = (uint32_t)id};
        status = loom_trie_entry_vec_push(host_allocator, &json_close_entries,
                                          entry);
        if (iree_status_is_ok(status) && !saw_xml_close) {
          status = loom_trie_entry_vec_push(
              host_allocator, &json_close_no_xml_entries, entry);
        }
      } else if (!invalid) {
        if (utf8 == LOOM_SERVE_TEXT_UTF8_START &&
            esc == LOOM_SERVE_TEXT_JSON_ESC_NONE && !saw_backslash) {
          index->token_flags[id] |= LOOM_SERVE_TEXT_VOCAB_TOKEN_JSON_STRING_SAFE;
          loom_serve_text_vocab_mask_set(index->mask_json_string_safe,
                                         vocab_size, (int32_t)id);
        }
        const bool utf8_ok = (index->utf8_completable_json & (1u << utf8)) != 0;
        const bool esc_ok = (index->json_esc_completable & (1u << esc)) != 0;
        if (utf8_ok && esc_ok) {
          loom_serve_text_vocab_mask_set(index->mask_json_string_stay,
                                         vocab_size, (int32_t)id);
          if (!saw_xml_close) {
            loom_serve_text_vocab_mask_set(
                index->mask_json_string_stay_no_xml_close, vocab_size,
                (int32_t)id);
          }
        }
      }
    }

    // 3. XML string parameter classification from (utf8=0, kmp=0) for "</parameter>".
    if (iree_status_is_ok(status)) {
      uint8_t end_utf8 = LOOM_SERVE_TEXT_UTF8_START;
      bool saw_lt = false;
      uint32_t close_end = 0;
      const int res = loom_scan_tag_body(bytes, len, "</parameter>", 12,
                                         &end_utf8, &saw_lt, &close_end);
      if (res == 1) {
        status = loom_trie_entry_vec_push(
            host_allocator, &xml_close_entries,
            (loom_trie_entry_t){.byte_offset = begin + close_end,
                                .byte_length = len - close_end,
                                .token_id = (uint32_t)id});
      } else if (res == 0) {
        if (end_utf8 == LOOM_SERVE_TEXT_UTF8_START && !saw_lt) {
          index->token_flags[id] |= LOOM_SERVE_TEXT_VOCAB_TOKEN_XML_STRING_SAFE;
          loom_serve_text_vocab_mask_set(index->mask_xml_string_safe,
                                         vocab_size, (int32_t)id);
        }
        if ((index->utf8_completable_xml & (1u << end_utf8)) != 0) {
          loom_serve_text_vocab_mask_set(index->mask_xml_string_stay,
                                         vocab_size, (int32_t)id);
        }
      }
    }

    // 4. Thinking body classification for "</think>".
    if (iree_status_is_ok(status)) {
      uint8_t end_utf8 = LOOM_SERVE_TEXT_UTF8_START;
      bool saw_lt = false;
      uint32_t close_end = 0;
      const int res = loom_scan_tag_body(bytes, len, "</think>", 8, &end_utf8,
                                         &saw_lt, &close_end);
      if (res == 1) {
        if (index->think_close_token < 0) {
          status = loom_trie_entry_vec_push(
              host_allocator, &think_close_entries,
              (loom_trie_entry_t){.byte_offset = begin + close_end,
                                  .byte_length = len - close_end,
                                  .token_id = (uint32_t)id});
        }
      } else if (res == 0 &&
                 (index->utf8_completable_text & (1u << end_utf8)) != 0) {
        loom_serve_text_vocab_mask_set(index->mask_thinking, vocab_size,
                                       (int32_t)id);
      }
    }

    // 5. Auto free-text classification for "<tool_call>".
    if (iree_status_is_ok(status)) {
      uint8_t end_utf8 = LOOM_SERVE_TEXT_UTF8_START;
      bool saw_lt = false;
      uint32_t close_end = 0;
      const int res = loom_scan_tag_body(bytes, len, "<tool_call>", 11,
                                         &end_utf8, &saw_lt, &close_end);
      if (res == 1) {
        if (index->tool_call_open_token < 0) {
          status = loom_trie_entry_vec_push(
              host_allocator, &tool_open_entries,
              (loom_trie_entry_t){.byte_offset = begin + close_end,
                                  .byte_length = len - close_end,
                                  .token_id = (uint32_t)id});
        }
      } else if (res == 0 &&
                 (index->utf8_completable_text & (1u << end_utf8)) != 0) {
        loom_serve_text_vocab_mask_set(index->mask_auto_text, vocab_size,
                                       (int32_t)id);
      }
    }
  }

  // Add explicit control/EOS bits to category bitmasks.
  if (index->think_close_token >= 0) {
    loom_serve_text_vocab_mask_set(index->mask_thinking, vocab_size,
                                   index->think_close_token);
  }
  if (index->eos_token >= 0) {
    loom_serve_text_vocab_mask_set(index->mask_auto_text, vocab_size,
                                   index->eos_token);
  }
  if (index->tool_call_open_token >= 0) {
    loom_serve_text_vocab_mask_set(index->mask_auto_text, vocab_size,
                                   index->tool_call_open_token);
  }

  // Build compressed radix tries.
  if (iree_status_is_ok(status)) {
    status = loom_trie_build(host_allocator, main_entries.data,
                             (uint32_t)main_entries.count, index->token_bytes,
                             &index->trie);
  }
  if (iree_status_is_ok(status)) {
    status = loom_trie_build(host_allocator, json_close_entries.data,
                             (uint32_t)json_close_entries.count,
                             index->token_bytes,
                             &index->json_close_suffix_trie);
  }
  if (iree_status_is_ok(status)) {
    status = loom_trie_build(host_allocator, json_close_no_xml_entries.data,
                             (uint32_t)json_close_no_xml_entries.count,
                             index->token_bytes,
                             &index->json_close_suffix_no_xml_close_trie);
  }
  if (iree_status_is_ok(status)) {
    status = loom_trie_build(host_allocator, xml_close_entries.data,
                             (uint32_t)xml_close_entries.count,
                             index->token_bytes, &index->xml_close_suffix_trie);
  }
  if (iree_status_is_ok(status)) {
    status = loom_trie_build(host_allocator, think_close_entries.data,
                             (uint32_t)think_close_entries.count,
                             index->token_bytes,
                             &index->think_close_suffix_trie);
  }
  if (iree_status_is_ok(status)) {
    status = loom_trie_build(host_allocator, tool_open_entries.data,
                             (uint32_t)tool_open_entries.count,
                             index->token_bytes, &index->tool_open_suffix_trie);
  }

  iree_allocator_free(host_allocator, main_entries.data);
  iree_allocator_free(host_allocator, json_close_entries.data);
  iree_allocator_free(host_allocator, json_close_no_xml_entries.data);
  iree_allocator_free(host_allocator, xml_close_entries.data);
  iree_allocator_free(host_allocator, think_close_entries.data);
  iree_allocator_free(host_allocator, tool_open_entries.data);

  if (!iree_status_is_ok(status)) {
    loom_serve_text_vocab_index_destroy(index);
    return status;
  }

  *out_index = index;
  return iree_ok_status();
}

void loom_serve_text_vocab_index_destroy(loom_serve_text_vocab_index_t* index) {
  if (!index) return;
  const iree_allocator_t allocator = index->host_allocator;
  loom_trie_deinitialize(allocator, &index->trie);
  loom_trie_deinitialize(allocator, &index->json_close_suffix_trie);
  loom_trie_deinitialize(allocator, &index->json_close_suffix_no_xml_close_trie);
  loom_trie_deinitialize(allocator, &index->xml_close_suffix_trie);
  loom_trie_deinitialize(allocator, &index->think_close_suffix_trie);
  loom_trie_deinitialize(allocator, &index->tool_open_suffix_trie);
  iree_allocator_free(allocator, index->mask_thinking);
  iree_allocator_free(allocator, index->mask_auto_text);
  iree_allocator_free(allocator, index->mask_json_string_safe);
  iree_allocator_free(allocator, index->mask_json_string_stay);
  iree_allocator_free(allocator, index->mask_json_string_stay_no_xml_close);
  iree_allocator_free(allocator, index->mask_xml_string_safe);
  iree_allocator_free(allocator, index->mask_xml_string_stay);
  iree_allocator_free(allocator, index->token_flags);
  iree_allocator_free(allocator, index->token_bytes);
  iree_allocator_free(allocator, index->token_byte_offsets);
  iree_allocator_free(allocator, index);
}
