# Native XDNA BF16 GEMM PoC (Windows)

Experimental proof-of-concept for running BF16 GEMM on the Strix Halo NPU
through Loom's native XDNA target (`libamdf`) on Windows, without XRT/xclbin.

See [NPU-POC-20261218.md](NPU-POC-20261218.md) for the full write-up:
environment, kernel variants and timings, correctness verification, layout
findings, and known limitations of the current native XDNA realization.

Quick summary:

- `mma_gemm_blocked4.loom`: 64x64x1024 BF16 GEMM using native
  `vector.mma` (8x8x8 BFP16EBS8), ~170-183 us per dispatch (~46-49 GFLOP/s)
  on a single compute tile.
- `verify/`: non-uniform numpy fixtures and `mma_gemm_verify.loom` check case
  (`check.file.read.npy` + `check.expect.approximate`).
- `*.result.json`: raw `loom-benchmark --device=xdna` measurements.
