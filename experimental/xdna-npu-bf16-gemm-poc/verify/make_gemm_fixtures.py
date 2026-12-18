"""Generate non-uniform numpy fixtures for mma_gemm_verify.loom.

Usage: python make_gemm_fixtures.py [outdir]
Creates a_bits.npy (int16 64x1024), b_packed_bits.npy (int16 1024x64),
expected.npy (float32 64x64) in outdir (default: directory of this file).
"""
import os
import sys

import numpy as np


def to_bf16_bits(x):
    x = x.astype(np.float32)
    u = x.view(np.uint32)
    lsb = (u >> 16) & 1
    rounded = (u + 0x7FFF + lsb) >> 16
    return rounded.astype(np.uint16)


def from_bf16_bits(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def pack_b_tile_major_transposed(b_bits):
    """Pack B[1024, 64] into kernel layout.

    Global layout: [kb=16][kt=8][nt=8][n_in=8][k_in=8], i.e. each 8x8 RHS tile
    is stored transposed within the tile (empirically required by the AIE2P
    RHS fragment). A row-major works without transposition.
    """
    packed = np.zeros(1024 * 64, dtype=np.uint16)
    for k in range(1024):
        kb, kr = divmod(k, 64)
        kt, k_in = divmod(kr, 8)
        for n in range(64):
            nt, n_in = divmod(n, 8)
            off = kb * 4096 + (kt * 8 + nt) * 64 + n_in * 8 + k_in
            packed[off] = b_bits[k, n]
    return packed.reshape(1024, 64)


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    rng = np.random.default_rng(20261218)
    a = rng.uniform(-1.0, 1.0, size=(64, 1024)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(1024, 64)).astype(np.float32)
    a_bits = to_bf16_bits(a)
    b_bits = to_bf16_bits(b)
    a_f = from_bf16_bits(a_bits)
    b_f = from_bf16_bits(b_bits)
    expected = (a_f.astype(np.float64) @ b_f.astype(np.float64)).astype(np.float32)

    os.makedirs(outdir, exist_ok=True)
    np.save(os.path.join(outdir, "a_bits.npy"), a_bits.astype(np.int16).reshape(64, 1024))
    np.save(os.path.join(outdir, "b_packed_bits.npy"), pack_b_tile_major_transposed(b_bits).astype(np.int16))
    np.save(os.path.join(outdir, "expected.npy"), expected)
    print("saved fixtures to", outdir)


if __name__ == "__main__":
    main()
