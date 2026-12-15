// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/util/digest.h"

#include <string>

#include "iree/testing/gtest.h"

namespace {

std::string Hex(const loom_sha256_t& digest) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string value(sizeof(digest.bytes) * 2, '0');
  for (iree_host_size_t i = 0; i < sizeof(digest.bytes); ++i) {
    value[i * 2] = kDigits[digest.bytes[i] >> 4];
    value[i * 2 + 1] = kDigits[digest.bytes[i] & 0x0f];
  }
  return value;
}

loom_sha256_t Digest(iree_string_view_t value) {
  loom_sha256_t digest;
  loom_sha256_compute(iree_make_const_byte_span(value.data, value.size),
                      &digest);
  return digest;
}

TEST(DigestTest, StandardVectors) {
  EXPECT_EQ(Hex(Digest(IREE_SV(""))),
            "e3b0c44298fc1c149afbf4c8996fb924"
            "27ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(Hex(Digest(IREE_SV("abc"))),
            "ba7816bf8f01cfea414140de5dae2223"
            "b00361a396177a9cb410ff61f20015ad");
  EXPECT_EQ(Hex(Digest(IREE_SV("abcdbcdecdefdefgefghfghighijhijk"
                               "ijkljklmklmnlmnomnopnopq"))),
            "248d6a61d20638b8e5c026930c3e6039"
            "a33ce45964ff2167f6ecedd419db06c1");
}

TEST(DigestTest, CompleteIdentityComparison) {
  const auto first = Digest(IREE_SV("first"));
  auto second = first;
  EXPECT_TRUE(loom_sha256_equal(&first, &second));
  second.bytes[31] ^= 1;
  EXPECT_FALSE(loom_sha256_equal(&first, &second));
}

TEST(DigestTest, IncrementalInputMatchesCompleteBytes) {
  const auto expected = Digest(IREE_SV("split across digest blocks and calls"));
  loom_sha256_state_t state;
  loom_sha256_initialize(&state);
  for (const auto part : {IREE_SV("split "), IREE_SV("across digest "),
                          IREE_SV("blocks and calls")}) {
    loom_sha256_update(&state, iree_make_const_byte_span(part.data, part.size));
  }
  loom_sha256_t actual;
  loom_sha256_finalize(&state, &actual);
  EXPECT_TRUE(loom_sha256_equal(&expected, &actual));
}

TEST(DigestTest, LongFipsVectorAndUnalignedMultiBlockInputs) {
  // NIST FIPS 180-4 long vector: 1,000,000 repetitions of 'a'.
  std::string million_a(1000000, 'a');
  EXPECT_EQ(Hex(Digest(iree_make_string_view(million_a.data(),
                                             million_a.size()))),
            "cdc76e5c9914fb9281a1c7e284d73e67"
            "f1809a48a497200e046d39ccc7112cd0");

  // Unaligned buffer + varied chunk boundaries across multi-block fast path.
  std::string buf(4096 + 17, '\0');
  for (size_t i = 0; i < buf.size(); ++i) {
    buf[i] = static_cast<char>((i * 131 + 17) & 0xff);
  }
  const iree_const_byte_span_t unaligned =
      iree_make_const_byte_span(buf.data() + 3, 4096 + 11);
  loom_sha256_t oneshot;
  loom_sha256_compute(unaligned, &oneshot);

  loom_sha256_state_t streamed;
  loom_sha256_initialize(&streamed);
  size_t pos = 0;
  const size_t steps[] = {1, 63, 64, 65, 191, 512, 1000};
  size_t step_idx = 0;
  while (pos < unaligned.data_length) {
    const size_t take =
        std::min(steps[step_idx++ % (sizeof(steps) / sizeof(steps[0]))],
                 unaligned.data_length - pos);
    loom_sha256_update(
        &streamed, iree_make_const_byte_span(unaligned.data + pos, take));
    pos += take;
  }
  loom_sha256_t actual;
  loom_sha256_finalize(&streamed, &actual);
  EXPECT_TRUE(loom_sha256_equal(&oneshot, &actual));
}

}  // namespace
