#!/usr/bin/env python3
"""Build non-uniform numpy fixtures + verification .loom for the 32-core
(8 cols x 4 rows, K-block 64) BF16 GEMM kernel gemm_bf16_<K>x512_c32.

Usage:  python make_x32_verify.py <K> <kernel.loom> <outdir>
"""
import os
import sys
import numpy as np

M, N = 256, 512


def to_bf16_bits(x):
    x = x.astype(np.float32)
    u = x.view(np.uint32)
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16).astype(np.uint16)


def from_bf16_bits(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def main():
    K = int(sys.argv[1])
    kernel_path = sys.argv[2]
    outdir = sys.argv[3]
    os.makedirs(outdir, exist_ok=True)

    rng = np.random.default_rng(20261218 + K)
    A = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float32)
    W = rng.uniform(-1.0, 1.0, size=(N, K)).astype(np.float32)
    A_bits = to_bf16_bits(A)
    W_bits = to_bf16_bits(W)
    A_f = from_bf16_bits(A_bits)
    W_f = from_bf16_bits(W_bits)
    expected = (A_f.astype(np.float64) @ W_f.astype(np.float64).T).astype(np.float32)

    kb_count = K // 64
    assert K % 64 == 0
    packed = np.zeros(8 * kb_count * 4096, dtype=np.uint16)
    for n in range(N):
        col, nr = divmod(n, 64)
        nt, n_in = divmod(nr, 8)
        row = W_bits[n]
        for k in range(K):
            kb, kr = divmod(k, 64)
            kt, k_in = divmod(kr, 8)
            off = ((col * kb_count + kb) * 4096) + (kt * 8 + nt) * 64 + n_in * 8 + k_in
            packed[off] = row[k]

    np.save(os.path.join(outdir, "a_bits.npy"), A_bits.astype(np.int16).reshape(M, K))
    np.save(os.path.join(outdir, "b_packed_bits.npy"), packed.astype(np.int16))
    np.save(os.path.join(outdir, "expected.npy"), expected)

    with open(kernel_path, encoding="utf-8") as f:
        src = f.read()
    i = src.index("check.case public")
    head = src[:i]
    name = f"gemm_bf16_{K}x512_c32"
    w_elems = 512 * K
    atol = 0.5 if K <= 2048 else 1.0
    rtol = 0.02 if K <= 2048 else 0.03
    case = f"""check.case public @{name}_case {{
  %a_bits = check.file.read.npy path("a_bits.npy") : tensor<256x{K}xi16>
  %b_bits = check.file.read.npy path("b_packed_bits.npy") : tensor<{w_elems}xi16>
  %a = check.tensor.view %a_bits offset(0) : tensor<256x{K}xi16> -> tensor<256x{K}xbf16>
  %w = check.tensor.view %b_bits offset(0) : tensor<{w_elems}xi16> -> tensor<{w_elems}xbf16>
  %c = check.generate.fill value(-1.0) : tensor<256x512xbf16>
  kernel.launch @{name}(%a, %w, %c) : (tensor<256x{K}xbf16>, tensor<{w_elems}xbf16>, tensor<256x512xbf16>)
  %expected = check.file.read.npy path("expected.npy") : tensor<256x512xf32>
  check.expect.approximate actual(%c) expected(%expected) atol({atol}) rtol({rtol}) nan(same) : tensor<256x512xbf16>, tensor<256x512xf32>
  check.return
}}

check.benchmark<@{name}_case> @{name}_bench
"""
    with open(os.path.join(outdir, f"mma_x32_verify_{K}.loom"), "w",
              encoding="utf-8", newline="\n") as f:
        f.write(head + case)
    print("fixtures+verify written:", outdir, "K=", K,
          "expected range", float(expected.min()), float(expected.max()))


if __name__ == "__main__":
    main()
