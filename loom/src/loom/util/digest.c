// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/util/digest.h"

#include <string.h>

#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
#include <cpuid.h>
#include <immintrin.h>
#define LOOM_SHA256_HAVE_X86_SHANI 1
#endif

static const uint32_t loom_sha256_round_constants[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static inline uint32_t loom_sha256_rotate_right(uint32_t value,
                                                uint32_t count) {
  return (value >> count) | (value << (32u - count));
}

static inline uint32_t loom_sha256_load_be_u32(const uint8_t* data) {
  return ((uint32_t)data[0] << 24) | ((uint32_t)data[1] << 16) |
         ((uint32_t)data[2] << 8) | (uint32_t)data[3];
}

static inline void loom_sha256_store_be_u32(uint32_t value, uint8_t* data) {
  data[0] = (uint8_t)(value >> 24);
  data[1] = (uint8_t)(value >> 16);
  data[2] = (uint8_t)(value >> 8);
  data[3] = (uint8_t)value;
}

static void loom_sha256_transform(loom_sha256_state_t* context,
                                  const uint8_t block[64]) {
  uint32_t schedule[64];
  for (uint32_t i = 0; i < 16; ++i) {
    schedule[i] = loom_sha256_load_be_u32(block + i * 4);
  }
  for (uint32_t i = 16; i < 64; ++i) {
    const uint32_t x = schedule[i - 15];
    const uint32_t y = schedule[i - 2];
    const uint32_t sigma0 = loom_sha256_rotate_right(x, 7) ^
                            loom_sha256_rotate_right(x, 18) ^ (x >> 3);
    const uint32_t sigma1 = loom_sha256_rotate_right(y, 17) ^
                            loom_sha256_rotate_right(y, 19) ^ (y >> 10);
    schedule[i] = schedule[i - 16] + sigma0 + schedule[i - 7] + sigma1;
  }

  uint32_t a = context->state[0];
  uint32_t b = context->state[1];
  uint32_t c = context->state[2];
  uint32_t d = context->state[3];
  uint32_t e = context->state[4];
  uint32_t f = context->state[5];
  uint32_t g = context->state[6];
  uint32_t h = context->state[7];
  for (uint32_t i = 0; i < 64; ++i) {
    const uint32_t sum1 = loom_sha256_rotate_right(e, 6) ^
                          loom_sha256_rotate_right(e, 11) ^
                          loom_sha256_rotate_right(e, 25);
    const uint32_t choice = (e & f) ^ (~e & g);
    const uint32_t temporary1 =
        h + sum1 + choice + loom_sha256_round_constants[i] + schedule[i];
    const uint32_t sum0 = loom_sha256_rotate_right(a, 2) ^
                          loom_sha256_rotate_right(a, 13) ^
                          loom_sha256_rotate_right(a, 22);
    const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temporary2 = sum0 + majority;
    h = g;
    g = f;
    f = e;
    e = d + temporary1;
    d = c;
    c = b;
    b = a;
    a = temporary1 + temporary2;
  }
  context->state[0] += a;
  context->state[1] += b;
  context->state[2] += c;
  context->state[3] += d;
  context->state[4] += e;
  context->state[5] += f;
  context->state[6] += g;
  context->state[7] += h;
}

#if defined(LOOM_SHA256_HAVE_X86_SHANI)
static bool loom_sha256_cpu_has_shani(void) {
  static int cached = -1;
  int value = __atomic_load_n(&cached, __ATOMIC_RELAXED);
  if (value >= 0) {
    return value != 0;
  }
  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  bool supported = false;
  if (__get_cpuid_max(0, NULL) >= 7) {
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    const bool has_sse41 = (ecx & (1u << 19)) != 0;
    const bool has_ssse3 = (ecx & (1u << 9)) != 0;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    const bool has_sha = (ebx & (1u << 29)) != 0;
    supported = has_sse41 && has_ssse3 && has_sha;
  }
  __atomic_store_n(&cached, supported ? 1 : 0, __ATOMIC_RELAXED);
  return supported;
}

__attribute__((target("sha,sse4.1"))) static void
loom_sha256_transform_blocks_shani(loom_sha256_state_t* context,
                                   const uint8_t* blocks,
                                   iree_host_size_t block_count) {
  const __m128i shuf_mask =
      _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
  __m128i tmp = _mm_loadu_si128((const __m128i*)&context->state[0]);
  __m128i state1 = _mm_loadu_si128((const __m128i*)&context->state[4]);
  tmp = _mm_shuffle_epi32(tmp, 0xB1);
  state1 = _mm_shuffle_epi32(state1, 0x1B);
  __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
  state1 = _mm_blend_epi16(state1, tmp, 0xF0);

  for (iree_host_size_t b = 0; b < block_count; ++b) {
    const uint8_t* blk = blocks + b * 64;
    const __m128i abef_save = state0;
    const __m128i cdgh_save = state1;

    // Rounds 0-3
    __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(blk + 0)),
                                    shuf_mask);
    __m128i msg = _mm_add_epi32(
        msg0, _mm_loadu_si128((const __m128i*)&loom_sha256_round_constants[0]));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

    // Rounds 4-7
    __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(blk + 16)),
                                    shuf_mask);
    msg = _mm_add_epi32(
        msg1, _mm_loadu_si128((const __m128i*)&loom_sha256_round_constants[4]));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg0 = _mm_sha256msg1_epu32(msg0, msg1);

    // Rounds 8-11
    __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(blk + 32)),
                                    shuf_mask);
    msg = _mm_add_epi32(
        msg2, _mm_loadu_si128((const __m128i*)&loom_sha256_round_constants[8]));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg1 = _mm_sha256msg1_epu32(msg1, msg2);

    // Rounds 12-15
    __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(blk + 48)),
                                    shuf_mask);
    msg = _mm_add_epi32(
        msg3,
        _mm_loadu_si128((const __m128i*)&loom_sha256_round_constants[12]));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    tmp = _mm_alignr_epi8(msg3, msg2, 4);
    msg0 = _mm_add_epi32(msg0, tmp);
    msg0 = _mm_sha256msg2_epu32(msg0, msg3);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg2 = _mm_sha256msg1_epu32(msg2, msg3);

    // Rounds 16-51 (9 groups of 4 rounds)
#define LOOM_SHA256_SHANI_STEP(M0, M1, M2, M3, RC_IDX)                         \
  do {                                                                         \
    msg = _mm_add_epi32(                                                       \
        M0,                                                                    \
        _mm_loadu_si128((const __m128i*)&loom_sha256_round_constants[RC_IDX]));\
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);                       \
    tmp = _mm_alignr_epi8(M0, M3, 4);                                          \
    M1 = _mm_add_epi32(M1, tmp);                                               \
    M1 = _mm_sha256msg2_epu32(M1, M0);                                         \
    msg = _mm_shuffle_epi32(msg, 0x0E);                                        \
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);                       \
    M3 = _mm_sha256msg1_epu32(M3, M0);                                         \
  } while (0)

    LOOM_SHA256_SHANI_STEP(msg0, msg1, msg2, msg3, 16);
    LOOM_SHA256_SHANI_STEP(msg1, msg2, msg3, msg0, 20);
    LOOM_SHA256_SHANI_STEP(msg2, msg3, msg0, msg1, 24);
    LOOM_SHA256_SHANI_STEP(msg3, msg0, msg1, msg2, 28);
    LOOM_SHA256_SHANI_STEP(msg0, msg1, msg2, msg3, 32);
    LOOM_SHA256_SHANI_STEP(msg1, msg2, msg3, msg0, 36);
    LOOM_SHA256_SHANI_STEP(msg2, msg3, msg0, msg1, 40);
    LOOM_SHA256_SHANI_STEP(msg3, msg0, msg1, msg2, 44);
    LOOM_SHA256_SHANI_STEP(msg0, msg1, msg2, msg3, 48);
#undef LOOM_SHA256_SHANI_STEP

    // Rounds 52-55
    msg = _mm_add_epi32(
        msg1,
        _mm_loadu_si128((const __m128i*)&loom_sha256_round_constants[52]));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    tmp = _mm_alignr_epi8(msg1, msg0, 4);
    msg2 = _mm_add_epi32(msg2, tmp);
    msg2 = _mm_sha256msg2_epu32(msg2, msg1);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

    // Rounds 56-59
    msg = _mm_add_epi32(
        msg2,
        _mm_loadu_si128((const __m128i*)&loom_sha256_round_constants[56]));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    tmp = _mm_alignr_epi8(msg2, msg1, 4);
    msg3 = _mm_add_epi32(msg3, tmp);
    msg3 = _mm_sha256msg2_epu32(msg3, msg2);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

    // Rounds 60-63
    msg = _mm_add_epi32(
        msg3,
        _mm_loadu_si128((const __m128i*)&loom_sha256_round_constants[60]));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

    state0 = _mm_add_epi32(state0, abef_save);
    state1 = _mm_add_epi32(state1, cdgh_save);
  }

  tmp = _mm_shuffle_epi32(state0, 0x1B);
  state1 = _mm_shuffle_epi32(state1, 0xB1);
  state0 = _mm_blend_epi16(tmp, state1, 0xF0);
  state1 = _mm_alignr_epi8(state1, tmp, 8);
  _mm_storeu_si128((__m128i*)&context->state[0], state0);
  _mm_storeu_si128((__m128i*)&context->state[4], state1);
}
#endif

static void loom_sha256_transform_blocks(loom_sha256_state_t* context,
                                         const uint8_t* blocks,
                                         iree_host_size_t block_count) {
  if (!block_count) {
    return;
  }
#if defined(LOOM_SHA256_HAVE_X86_SHANI)
  if (loom_sha256_cpu_has_shani()) {
    loom_sha256_transform_blocks_shani(context, blocks, block_count);
    return;
  }
#endif
  for (iree_host_size_t i = 0; i < block_count; ++i) {
    loom_sha256_transform(context, blocks + i * 64);
  }
}

void loom_sha256_initialize(loom_sha256_state_t* out_state) {
  *out_state = (loom_sha256_state_t){
      .state = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu,
                0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
  };
}

void loom_sha256_update(loom_sha256_state_t* context,
                        iree_const_byte_span_t data) {
  context->data_length += data.data_length;
  if (context->block_length > 0 && data.data_length > 0) {
    const iree_host_size_t available =
        sizeof(context->block) - (iree_host_size_t)context->block_length;
    const iree_host_size_t length = iree_min(available, data.data_length);
    memcpy(context->block + context->block_length, data.data, length);
    context->block_length += (uint8_t)length;
    data.data += length;
    data.data_length -= length;
    if (context->block_length == sizeof(context->block)) {
      loom_sha256_transform_blocks(context, context->block, 1);
      context->block_length = 0;
    }
  }
  const iree_host_size_t full_blocks = data.data_length / 64;
  if (full_blocks > 0) {
    loom_sha256_transform_blocks(context, data.data, full_blocks);
    data.data += full_blocks * 64;
    data.data_length -= full_blocks * 64;
  }
  if (data.data_length > 0) {
    memcpy(context->block, data.data, data.data_length);
    context->block_length = (uint8_t)data.data_length;
  }
}

void loom_sha256_finalize(loom_sha256_state_t* context,
                          loom_sha256_t* out_digest) {
  const uint64_t bit_length = context->data_length * 8u;
  context->block[context->block_length++] = 0x80;
  if (context->block_length > 56) {
    memset(context->block + context->block_length, 0,
           sizeof(context->block) - context->block_length);
    loom_sha256_transform_blocks(context, context->block, 1);
    context->block_length = 0;
  }
  memset(context->block + context->block_length, 0, 56 - context->block_length);
  for (uint32_t i = 0; i < 8; ++i) {
    context->block[63 - i] = (uint8_t)(bit_length >> (i * 8));
  }
  loom_sha256_transform_blocks(context, context->block, 1);
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(context->state); ++i) {
    loom_sha256_store_be_u32(context->state[i], out_digest->bytes + i * 4);
  }
}

void loom_sha256_compute(iree_const_byte_span_t data,
                         loom_sha256_t* out_digest) {
  loom_sha256_state_t context;
  loom_sha256_initialize(&context);
  loom_sha256_update(&context, data);
  loom_sha256_finalize(&context, out_digest);
}

bool loom_sha256_equal(const loom_sha256_t* lhs, const loom_sha256_t* rhs) {
  uint8_t difference = 0;
  for (iree_host_size_t i = 0; i < sizeof(lhs->bytes); ++i) {
    difference |= lhs->bytes[i] ^ rhs->bytes[i];
  }
  return difference == 0;
}
