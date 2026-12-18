# Native XDNA BF16 GEMM PoC (Windows)

Experimental proof-of-concept for running BF16 GEMM on the Strix Halo NPU
through Loom's native XDNA target (`libamdf`) on Windows, without XRT/xclbin.

See [NPU-POC-20261218.md](NPU-POC-20261218.md) for the full write-up:
environment, kernel variants and timings, correctness verification, layout
findings, and known limitations of the current native XDNA realization.

Quick summary:

- `mma_gemm_blocked5.loom`: 64x64x1024 BF16 GEMM using native `vector.mma`
  (8x8x8 BFP16EBS8), 1x2 register blocking, unrolled kt loop and
  double-buffered DMA/compute overlap; ~100-125 us per dispatch
  (~67-84 GFLOP/s) on a single compute tile.
- Scaling: K=2048 -> 233.4 us, K=4096 -> 441.8 us (~80 GFLOP/s marginal,
  ~25 us fixed dispatch overhead).
- 2x2 register blocking (4 accumulators) was slower: `mma_gemm_blocked3.loom`
  and `mma_gemm_blocked6.loom` are kept as negative results.
- `verify/`: non-uniform numpy fixtures, `mma_gemm_verify.loom` (blocked4) and
  `mma_gemm_verify5.loom` (blocked5) check cases using `check.file.read.npy`
  and `check.expect.approximate` (max abs error vs f64 reference 0.2555,
  rms 0.0684 from BFP16EBS8 quantization).
- `*.result.json` / `*_r.json`: raw `loom-benchmark --device=xdna` measurements.
