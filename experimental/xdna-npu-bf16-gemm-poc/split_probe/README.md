# Own split-IR probe (no Ciru split sources)

Offline compiler harness and first own split-root source for Qwen4 CROWN
wide prefill (`flash_next_npu_prefill_{prefix,suffix}`).

What works without loading weights:

- `npu_split_probe` opens an `amdgpu` HAL device + Loom compiler host, loads the
  CROWN model source catalog as multi-provider sources, compiles a command root
  with supplied config bindings, and prints parameters and `timestamp`
  sentinels (no parameter files are opened).
- `gen_npu_split.py` generates `npu_split.loom` from the CROWN `program/`
  sources:
  - mirrors `flash_next_body_range` as `flash_next_npu_body_range` with an
    extra `%npu_bridge` binding;
  - for the wide prefill path, copies `ffn_mixed` into the bridge at
    `off_ffn_in` and emits `command.timestamp` sync 5 (`FFN_IN_READY`);
  - replaces GPU `route_cnt` (shared expert gate/up/down) with
    `flash_next_npu_route_only` (route projection + top-k only) while keeping
    the three shared-expert `command.parameter` entries alive via a no-op
    kernel so the parameter table stays identical to the base stage;
  - after `experts_routed_wide` emits sync 6 (`SHARED_OUT_JOIN`) and copies
    the NPU shared output from the bridge back into `%shared`;
  - exposes public roots `flash_next_npu_prefill_prefix` and
    `flash_next_npu_prefill_suffix`.
- Verified with the probe (config: token_count=4096, span_capacity=1,
  context_capacity=1048576, pool_capacity=4096, verification_width=0,
  packet_capacity=4096, mixed_inputs=0, wide_stage=1, dflash=1):
  - `flash_next_npu_prefill_prefix`: 37 commands, 22 params (equal to
    `flash_next_ple_prefix`), 2 timestamp sentinels (layer 0, off 40/48);
  - `flash_next_npu_prefill_suffix`: 1667 commands, 859 params (equal to
    `flash_next_verify_known_suffix`), 78 timestamp sentinels (layers 1..39,
    sync 5/6);
  - all sentinels have `role=REBINDABLE`, `len=8`, bridge root index last
    user binding (`6` prefix / `7` suffix), as expected by
    `loom_npu_match_sync_sentinel`.

Runtime test preparation on `toth` (not yet executed; prod `:9292` holds ~62 GiB
GPU memory, so a second full CROWN model needs explicit approval to unload prod
or a coordinated bench swap):

- `C:\Users\ai\models\npu_split_model`: copy of CROWN model directory with
  `program/npu_split.loom` and modified `model.v615.json` (libraries include
  the new source), `parameter` junction to original weights, and
  `npu-prefill-manifest.json` (shared_ffn only, 120 entries, 251,658,240 B
  weights, sha256 `e7e15c2b...`) + `xclbin/` bundles for
  `gemm_bf16_2048x512_c32` and `gemm_bf16_512x2048_c32`.

Usage of the probe on `toth`:

```powershell
npu_split_probe.exe <model_dir> <sources_list> <root> key=value...
```

where `sources_list` is `sources_vision.txt` (model.json `vision-source`
libraries) plus `program/npu_split.loom`.
