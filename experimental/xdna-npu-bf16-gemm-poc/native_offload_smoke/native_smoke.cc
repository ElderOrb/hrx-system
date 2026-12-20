#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "loom/runtime/npu/xdna_offload.h"

static void PrintStatus(const char* what, iree_status_t st) {
  char buf[1024];
  std::snprintf(buf, sizeof(buf), "%s", "status format failed");
  iree_status_format(st, sizeof(buf), buf, nullptr);
  std::printf("%s: %s\n", what, buf);
  iree_status_ignore(st);
}

static bool ReadFile(const char* path, void* dst, size_t bytes) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  f.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
  return static_cast<size_t>(f.gcount()) == bytes;
}

static size_t FileSize(const char* path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return 0;
  return static_cast<size_t>(f.tellg());
}

static uint16_t F32ToBf16Rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

int main(int argc, char** argv) {
  const char* manifest = argc > 1 ? argv[1] : "npu-prefill-manifest.json";
  uint32_t tokens = argc > 2 ? static_cast<uint32_t>(std::atoi(argv[2])) : 256;
  const char* input_path = argc > 3 ? argv[3] : nullptr;
  const char* output_path = argc > 4 ? argv[4] : nullptr;
  const char* expected_path = argc > 5 ? argv[5] : nullptr;
  int op_index = 0;
  if (const char* op_env = std::getenv("SMOKE_OP")) op_index = std::atoi(op_env);
  uint32_t K = 2048;
  if (const char* k_env = std::getenv("SMOKE_K")) {
    K = static_cast<uint32_t>(std::atoi(k_env));
  }
  uint32_t begin_layer = 0;
  uint32_t end_layer = 1;
  if (const char* b_env = std::getenv("SMOKE_BEGIN")) {
    begin_layer = static_cast<uint32_t>(std::atoi(b_env));
  }
  if (const char* e_env = std::getenv("SMOKE_END")) {
    end_layer = static_cast<uint32_t>(std::atoi(e_env));
  }
  uint32_t smoke_layer = begin_layer;
  if (const char* l_env = std::getenv("SMOKE_LAYER")) {
    smoke_layer = static_cast<uint32_t>(std::atoi(l_env));
  }

  loom_npu_op_t op = static_cast<loom_npu_op_t>(op_index);
  loom_npu_ctx_t* ctx = nullptr;
  iree_status_t st = loom_npu_init(manifest, begin_layer, end_layer, 256,
                                   LOOM_NPU_MODE_REQUIRED, &ctx);
  if (!iree_status_is_ok(st)) {
    PrintStatus("loom_npu_init", st);
    return 1;
  }
  uint32_t width = loom_npu_op_width(ctx, op);
  std::printf("init OK op=%d width=%u healthy=%d\n", op_index, width,
              static_cast<int>(loom_npu_is_healthy(ctx)));
  if (width == 0 || (width % 64u) != 0) {
    std::printf("unexpected width %u\n", width);
    loom_npu_shutdown(ctx);
    return 2;
  }

  std::vector<uint16_t> in;
  if (input_path != nullptr) {
    size_t in_bytes = FileSize(input_path);
    if (in_bytes == 0 || (in_bytes % (static_cast<size_t>(tokens) * 2u)) != 0) {
      std::printf("bad input size %zu for tokens=%u\n", in_bytes, tokens);
      loom_npu_shutdown(ctx);
      return 1;
    }
    K = static_cast<uint32_t>(in_bytes / (static_cast<size_t>(tokens) * 2u));
    in.resize(in_bytes / 2u);
    if (!ReadFile(input_path, in.data(), in_bytes)) {
      std::printf("failed reading input %s\n", input_path);
      loom_npu_shutdown(ctx);
      return 1;
    }
  } else {
    uint16_t in_bits =
        (op == LOOM_NPU_OP_SHARED_FFN) ? 0x3F80u : 0x3D80u;
    if (const char* bits_env = std::getenv("SMOKE_IN_BITS")) {
      in_bits = static_cast<uint16_t>(std::strtoul(bits_env, nullptr, 16));
    }
    in.assign(static_cast<size_t>(tokens) * K, in_bits);
  }
  std::vector<uint16_t> out(static_cast<size_t>(tokens) * width, 0u);
  uint32_t iters = 1;
  if (const char* it_env = std::getenv("SMOKE_ITERS")) {
    iters = static_cast<uint32_t>(std::atoi(it_env));
    if (iters == 0) iters = 1;
  }
  loom_npu_ticket_t ticket = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t it = 0; it < iters; ++it) {
    if (it > 0 && out.size() > 0) std::fill(out.begin(), out.end(), 0);
    st = loom_npu_submit(ctx, op, smoke_layer, tokens, in.data(), out.data(),
                         &ticket);
    if (!iree_status_is_ok(st)) {
      PrintStatus("loom_npu_submit", st);
      loom_npu_shutdown(ctx);
      return 1;
    }
    st = loom_npu_wait(ctx, ticket, 30000);
    if (!iree_status_is_ok(st)) {
      PrintStatus("loom_npu_wait", st);
      loom_npu_shutdown(ctx);
      return 1;
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::printf(
      "wait OK ticket=%llu healthy=%d K=%u N=%u tokens=%u iters=%u "
      "total_ms=%.3f per_ms=%.3f\n",
      static_cast<unsigned long long>(ticket),
      static_cast<int>(loom_npu_is_healthy(ctx)), K, width, tokens, iters,
      elapsed_ms, elapsed_ms / static_cast<double>(iters));

  int rc = 0;
  if (output_path != nullptr) {
    std::ofstream f(output_path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.data()),
            static_cast<std::streamsize>(out.size() * 2u));
    std::printf("wrote %s (%zu bytes)\n", output_path, out.size() * 2u);
  }
  if (expected_path != nullptr) {
    std::vector<float> expected(static_cast<size_t>(tokens) * width, 0.0f);
    if (!ReadFile(expected_path, expected.data(), expected.size() * 4u)) {
      std::printf("failed reading expected %s\n", expected_path);
      loom_npu_shutdown(ctx);
      return 1;
    }
    double atol = 1.0;
    double rtol = 0.03;
    if (const char* a_env = std::getenv("SMOKE_ATOL")) atol = std::atof(a_env);
    if (const char* r_env = std::getenv("SMOKE_RTOL")) rtol = std::atof(r_env);
    size_t bad = 0;
    double max_abs = 0.0;
    double rms = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
      uint32_t bits = static_cast<uint32_t>(out[i]) << 16;
      float actual = 0.0f;
      std::memcpy(&actual, &bits, sizeof(actual));
      double diff = static_cast<double>(actual) - expected[i];
      double ad = std::fabs(diff);
      if (ad > max_abs) max_abs = ad;
      rms += diff * diff;
      double tol = atol + rtol * std::fabs(static_cast<double>(expected[i]));
      if (ad > tol) ++bad;
    }
    rms = std::sqrt(rms / static_cast<double>(out.size()));
    std::printf("verify nonuniform elems=%zu bad=%zu max_abs=%g rms=%g\n",
                out.size(), bad, max_abs, rms);
    if (bad != 0) rc = 3;
  } else {
    const float expected_const =
        static_cast<float>(K) * 0.0625f * 0.0625f;
    uint16_t expected_bits = F32ToBf16Rne(expected_const);
    if (op == LOOM_NPU_OP_SHARED_FFN) expected_bits = 0x4600u;
    if (const char* eb = std::getenv("SMOKE_EXPECT_BITS")) {
      expected_bits = static_cast<uint16_t>(std::strtoul(eb, nullptr, 16));
    }
    size_t bad = 0;
    for (size_t i = 0; i < out.size(); ++i) {
      if (out[i] != expected_bits) ++bad;
    }
    std::printf("verify const elems=%zu bad=%zu expected=0x%04x out0=0x%04x\n",
                out.size(), bad, static_cast<unsigned>(expected_bits),
                out.empty() ? 0u : static_cast<unsigned>(out[0]));
    if (bad != 0) rc = 3;
  }
  loom_npu_shutdown(ctx);
  return rc;
}
