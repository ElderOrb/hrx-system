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

int main(int argc, char** argv) {
  const char* manifest = argc > 1 ? argv[1] : "npu-prefill-manifest.json";
  uint32_t tokens = argc > 2 ? static_cast<uint32_t>(std::atoi(argv[2])) : 256;
  const char* input_path = argc > 3 ? argv[3] : nullptr;
  const char* output_path = argc > 4 ? argv[4] : nullptr;
  const char* expected_path = argc > 5 ? argv[5] : nullptr;

  loom_npu_ctx_t* ctx = nullptr;
  iree_status_t st =
      loom_npu_init(manifest, 0, 1, 256, LOOM_NPU_MODE_REQUIRED, &ctx);
  if (!iree_status_is_ok(st)) {
    PrintStatus("loom_npu_init", st);
    return 1;
  }
  uint32_t width = loom_npu_op_width(ctx, LOOM_NPU_OP_GDN_Z);
  std::printf("init OK width=%u healthy=%d\n", width,
              static_cast<int>(loom_npu_is_healthy(ctx)));
  if (width != 512) {
    std::printf("unexpected width %u\n", width);
    loom_npu_shutdown(ctx);
    return 2;
  }
  const uint32_t K = 2048;
  const uint32_t N = 512;
  std::vector<uint16_t> in(static_cast<size_t>(tokens) * K, 0x3D80u);
  if (input_path != nullptr) {
    if (!ReadFile(input_path, in.data(), in.size() * 2u)) {
      std::printf("failed reading input %s\n", input_path);
      loom_npu_shutdown(ctx);
      return 1;
    }
  }
  std::vector<uint16_t> out(static_cast<size_t>(tokens) * N, 0u);
  loom_npu_ticket_t ticket = 0;
  st = loom_npu_submit(ctx, LOOM_NPU_OP_GDN_Z, 0, tokens, in.data(), out.data(),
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
  std::printf("wait OK ticket=%llu healthy=%d\n",
              static_cast<unsigned long long>(ticket),
              static_cast<int>(loom_npu_is_healthy(ctx)));

  int rc = 0;
  if (output_path != nullptr) {
    std::ofstream f(output_path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.data()),
            static_cast<std::streamsize>(out.size() * 2u));
    std::printf("wrote %s (%zu bytes)\n", output_path, out.size() * 2u);
  }
  if (expected_path != nullptr) {
    std::vector<float> expected(static_cast<size_t>(tokens) * N, 0.0f);
    if (!ReadFile(expected_path, expected.data(), expected.size() * 4u)) {
      std::printf("failed reading expected %s\n", expected_path);
      loom_npu_shutdown(ctx);
      return 1;
    }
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
      double tol = 1.0 + 0.03 * std::fabs(static_cast<double>(expected[i]));
      if (ad > tol) ++bad;
    }
    rms = std::sqrt(rms / static_cast<double>(out.size()));
    std::printf("verify nonuniform elems=%zu bad=%zu max_abs=%g rms=%g\n",
                out.size(), bad, max_abs, rms);
    if (bad != 0) rc = 3;
  } else {
    size_t bad = 0;
    for (size_t i = 0; i < out.size(); ++i) {
      if (out[i] != 0x4100u) ++bad;
    }
    std::printf("verify const elems=%zu bad=%zu out0=0x%04x\n", out.size(), bad,
                out.empty() ? 0u : static_cast<unsigned>(out[0]));
    if (bad != 0) rc = 3;
  }
  loom_npu_shutdown(ctx);
  return rc;
}
