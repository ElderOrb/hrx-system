#!/usr/bin/env python3
"""Generalized 32-core (8 cols x 4 rows) Loom BF16 GEMM kernel generator.

Generates gemm_bf16_<K>x<N>_c32 for:
    C[M=256, N] (bf16) = A[256, K] (bf16, row-major) @ W[N, K]^T (bf16)

Parameters (environment):
    GEMM_K  K (multiple of 64; 128..4096 fit the single-descriptor repeat limit)
    GEMM_N  N (multiple of 512; NP = N / 512 column passes per 32-core grid)

Layouts:
    A[256, K] bf16 row-major.
    W is pre-packed offline into NP column passes x 8 columns x KB_COUNT
    (K/64) K-block records of 4096 bf16 (8 KiB each):
        tile index = ((np*8 + col) * KB_COUNT + kb)
        flat[tile*4096 + (kt*8 + nt)*64 + n_in*8 + k_in]
            = W[np*512 + col*64 + nt*8 + n_in, kb*64 + kt*8 + k_in]
    C[256, N] bf16 row-major.

Architecture: identical to the verified N=512 32-core kernel (8x4 compute
tiles, K-block 64, shared A/W channels with fanout, paired even/odd egress so
only 16 workers issue global copies), with an outer np loop over the NP 512-
column passes in every worker. Each pass re-reads A and produces one
256x512 output slice at row stride N.

Device must be opened with columns=8: --device=xdna://0?columns=8

Status (2026-12-18):
  NP == 1 (N = 512, any K multiple of 64 in [128, 4096]) compiles and is
  verified equivalent to the canonical gen_bf16_gemm_c32.py kernel.
  NP > 1 is WIP and currently REJECTED by the native XDNA target
  (XDNA/051, ingress_a becomes instruction-executing):
    - a nested np loop in ingress_a gives period=KB_COUNT vs
      repetitions=NP*KB_COUNT, so the strided 3D A descriptor fallback
      rejects it;
    - retained-batch fanout_a (all KB_COUNT records acquired once, replayed
      NP times) sets channel->replay.record_count, which requires the global
      source stride to equal the record byte length; row-major A advances
      by KB*2 bytes (128) while a record is 64 rows * KB elements (8192).
  Unblocking N > 512 needs either a compiler extension (periodic strided
  descriptors / strided retained batches), multiple A ingress strands per
  np pass (shim ingress queue limit is 16), or a kernel redesign keeping
  more np passes in the C accumulator (SRAM limits).
"""
import os
import sys

M = 256
K = int(os.environ.get("GEMM_K", "2048"))
N = int(os.environ.get("GEMM_N", "512"))
KB = 64
KB_COUNT = K // KB
COLS = 8
ROWS = 4
M_GROUP = 64
NP = N // (COLS * 64)
OUT_STRIDE = int(os.environ.get("GEMM_OUT_STRIDE", str(N)))
assert K % KB == 0 and KB_COUNT >= 2, "K must be a multiple of 64 and >= 128"
assert N % (COLS * 64) == 0 and NP >= 1, "N must be a multiple of 512"
NAME = f"gemm_bf16_{K}x{N}_c32"


def indent(lines, n=2):
    pad = " " * n
    return [pad + l if l else l for l in lines]


def wrap_np(body_lines, indent_level=2):
    """Wrap body lines in the outer np loop when NP > 1 (or always for np=1
    keep the exact verified single-pass structure)."""
    if NP == 1:
        return body_lines
    head = [
        f"{' ' * indent_level}%c0n = index.constant 0 : index",
        f"{' ' * indent_level}%c1n = index.constant 1 : index",
        f"{' ' * indent_level}%cnp = index.constant {NP} : index",
        f"{' ' * indent_level}scf.for %np = [%c0n to %cnp step %c1n] {{",
    ]
    tail = [f"{' ' * indent_level}}}"]
    return head + indent(body_lines, 2) + tail


def emit_helpers():
    L = []
    L.append(r'''func.def inline @encode_tile(%value: vector<64xbf16>) -> (vector<72xi8>) {
  %schema = encoding.define #encoding.operand<element_format=bfp16ebs8, payload_elements=64, payload_packing=target_fragment, payload_registers=18, rounding=flush_subnormal> : encoding<schema>
  %encoded = vector.encode %value using %schema : vector<64xbf16>, encoding<schema> -> vector<72xi8>
  func.return %encoded : vector<72xi8>
}

func.def inline @mma_encoded(%lhs_encoded: vector<72xi8>, %rhs_encoded: vector<72xi8>, %acc: vector<64xf32>) -> (vector<64xf32>) {
  %m = index.constant 8 : index
  %n = index.constant 8 : index
  %k = index.constant 8 : index
  %schema = encoding.define #encoding.operand<element_format=bfp16ebs8, payload_elements=64, payload_packing=target_fragment, payload_registers=18, rounding=flush_subnormal> : encoding<schema>
  %lhs_fragment = vector.fragment<lhs> %lhs_encoded shape [%m, %k] using {schema = %schema : encoding<schema>} : vector<72xi8>
  %rhs_fragment = vector.fragment<rhs> %rhs_encoded shape [%k, %n] using {schema = %schema : encoding<schema>} : vector<72xi8>
  %init_fragment = vector.fragment<init> %acc shape [%m, %n] : vector<64xf32>
  %product = vector.mma %lhs_fragment, %rhs_fragment, %init_fragment : vector<72xi8>, vector<72xi8>, vector<64xf32>
  func.return %product : vector<64xf32>
}''')

    # ---- ingress_a ----
    body = [
        "  %c0 = index.constant 0 : index",
        "  %c1 = index.constant 1 : index",
        "  %ct = index.constant __KB__ : index",
        "  %cstep = index.constant 128 : index",
        "  scf.for %kb = [%c0 to %ct step %c1] {",
        "    %a_kb = index.mul %kb, %cstep : index",
        "    %a_off_i = index.add %a_base, %a_kb : index",
        "    %a_off = index.cast %a_off_i : index to offset",
        "    %a_ext = buffer.view %a[%a_off] : buffer -> view<8x64x8xbf16, #encoding.layout.strided<strides=[8, __K__, 1]>>",
        "    %a_wr, %a_dst = channel.reserve %a_ch : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)",
        "    %a_cp = kernel.async.copy %a_ext to %a_dst {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<8x64x8xbf16, #encoding.layout.strided<strides=[8, __K__, 1]>> to view<4096xbf16> -> kernel.async.token",
        "    %a_g = kernel.async.group %a_cp : kernel.async.token -> kernel.async.group",
        "    kernel.async.wait %a_g {newer_groups = 0} : kernel.async.group",
        "    channel.publish %a_wr : write<tile<4096x4096xbf16>>".replace("4096x4096xbf16", "4096xbf16"),
        "  }",
    ]
    if False:
        wrapped = wrap_np(body, 2)
        lines = [
            "func.def inline @ingress_a(%a: buffer, %a_ch: channel<tile<4096xbf16>>, %a_base: index) {",
        ] + body + [
            "  func.return",
            "}",
        ]
    else:
        lines = [
            "func.def inline @ingress_a(%a: buffer, %a_ch: channel<tile<4096xbf16>>, %a_base: index) {",
        ] + body + [
            "  func.return",
            "}",
        ]
    L.append("\n".join(lines))

    # ---- ingress_w ----
    # Flat loop over all NP*KB_COUNT records of this column. W is packed
    # column-contiguous: [col][np][kb], so the source offset is linear in i.
    body = [
        "  %c0 = index.constant 0 : index",
        "  %c1 = index.constant 1 : index",
        f"  %ct = index.constant {NP * KB_COUNT} : index",
        "  %c8192 = index.constant 8192 : index",
        "  scf.for %i = [%c0 to %ct step %c1] {",
        "    %ioff = index.mul %i, %c8192 : index",
        "    %w_off_i = index.add %w_base, %ioff : index",
        "    %w_off = index.cast %w_off_i : index to offset",
        "    %w_ext = buffer.view %w[%w_off] : buffer -> view<4096xbf16>",
        "    %w_wr, %w_dst = channel.reserve %w_ch : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)",
        "    %w_cp = kernel.async.copy %w_ext to %w_dst {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<4096xbf16> to view<4096xbf16> -> kernel.async.token",
        "    %w_g = kernel.async.group %w_cp : kernel.async.token -> kernel.async.group",
        "    kernel.async.wait %w_g {newer_groups = 0} : kernel.async.group",
        "    channel.publish %w_wr : write<tile<4096xbf16>>",
        "  }",
    ]
    lines = [
        "func.def inline @ingress_w(%w: buffer, %w_ch: channel<tile<4096xbf16>>, %w_base: index) {",
    ] + body + [
        "  func.return",
        "}",
    ]
    L.append("\n".join(lines))

    # ---- fanout_a ----
    if NP == 1:
        body = [
            "  %c0 = index.constant 0 : index",
            "  %c1 = index.constant 1 : index",
            "  %ct = index.constant __KB__ : index",
            "  scf.for %i = [%c0 to %ct step %c1] {",
            "    %r, %v = channel.acquire %src : channel<tile<4096xbf16>> -> (read<tile<4096xbf16>>, view<4096xbf16>)",
            "    %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7 = channel.fanout %r : read<tile<4096xbf16>> -> (read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>)",
        ]
        for c in range(8):
            body.append(f"    %w{c}, %p{c} = channel.reserve %d{c} : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)")
        for c in range(8):
            body.append(f"    channel.copy %o{c} -> %w{c} : read<tile<4096xbf16>>, write<tile<4096xbf16>>")
        body.append("  }")
        lines = [
            "func.def inline @fanout_a(%src: channel<tile<4096xbf16>>, %d0: channel<tile<4096xbf16>>, %d1: channel<tile<4096xbf16>>, %d2: channel<tile<4096xbf16>>, %d3: channel<tile<4096xbf16>>, %d4: channel<tile<4096xbf16>>, %d5: channel<tile<4096xbf16>>, %d6: channel<tile<4096xbf16>>, %d7: channel<tile<4096xbf16>>) {",
        ] + body + [
            "  func.return",
            "}",
        ]
        L.append("\n".join(lines))
    else:
        # Retained batch: acquire all KB_COUNT A records once, then replay the
        # fanout for each np pass without re-reading global A.
        lines = [
            "func.def inline @fanout_a(%src: channel<tile<4096xbf16>>, %d0: channel<tile<4096xbf16>>, %d1: channel<tile<4096xbf16>>, %d2: channel<tile<4096xbf16>>, %d3: channel<tile<4096xbf16>>, %d4: channel<tile<4096xbf16>>, %d5: channel<tile<4096xbf16>>, %d6: channel<tile<4096xbf16>>, %d7: channel<tile<4096xbf16>>) {",
            "  %c0 = index.constant 0 : index",
            "  %c1 = index.constant 1 : index",
            f"  %cnp = index.constant {NP} : index",
        ]
        for i in range(KB_COUNT):
            lines.append(f"  %r{i}, %p{i} = channel.acquire %src : channel<tile<4096xbf16>> -> (read<tile<4096xbf16>>, view<4096xbf16>)")
        iter_args = ", ".join([f"%h{i} = %r{i} : read<tile<4096xbf16>>" for i in range(KB_COUNT)])
        ret_types = ", ".join(["read<tile<4096xbf16>>"] * KB_COUNT)
        last_names = ", ".join([f"%last{i}" for i in range(KB_COUNT)])
        lines.append(f"  {last_names} = scf.for %np = [%c0 to %cnp step %c1]({iter_args}) -> ({ret_types}) {{")
        fan9 = ", ".join(["read<tile<4096xbf16>>"] * 9)
        for i in range(KB_COUNT):
            outs = ", ".join([f"%k{i}"] + [f"%o{i}_{c}" for c in range(8)])
            lines.append(f"    {outs} = channel.fanout %h{i} : read<tile<4096xbf16>> -> ({fan9})")
            for c in range(8):
                lines.append(f"    %w{i}_{c}, %wp{i}_{c} = channel.reserve %d{c} : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)")
            for c in range(8):
                lines.append(f"    channel.copy %o{i}_{c} -> %w{i}_{c} : read<tile<4096xbf16>>, write<tile<4096xbf16>>")
        lines.append("    scf.yield " + ", ".join([f"%k{i}" for i in range(KB_COUNT)]) + f" : {ret_types}")
        lines.append("  }")
        for i in range(KB_COUNT):
            lines.append(f"  channel.release %last{i} : read<tile<4096xbf16>>")
        lines.append("  func.return")
        lines.append("}")
        L.append("\n".join(lines))

    # ---- fanout_w ----
    body = [
        "  %c0 = index.constant 0 : index",
        "  %c1 = index.constant 1 : index",
        f"  %ct = index.constant {NP * KB_COUNT} : index",
        "  scf.for %i = [%c0 to %ct step %c1] {",
        "    %r, %v = channel.acquire %src : channel<tile<4096xbf16>> -> (read<tile<4096xbf16>>, view<4096xbf16>)",
        "    %o0, %o1, %o2, %o3 = channel.fanout %r : read<tile<4096xbf16>> -> (read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>)",
    ]
    for c in range(4):
        body.append(f"    %w{c}, %p{c} = channel.reserve %d{c} : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)")
    for c in range(4):
        body.append(f"    channel.copy %o{c} -> %w{c} : read<tile<4096xbf16>>, write<tile<4096xbf16>>")
    body.append("  }")
    lines = [
        "func.def inline @fanout_w(%src: channel<tile<4096xbf16>>, %d0: channel<tile<4096xbf16>>, %d1: channel<tile<4096xbf16>>, %d2: channel<tile<4096xbf16>>, %d3: channel<tile<4096xbf16>>) {",
    ] + body + [
        "  func.return",
        "}",
    ]
    L.append("\n".join(lines))

    # ---- compute_odd / compute_even ----
    chunk_bytes = 8 * OUT_STRIDE * 2  # 8 rows * OUT_STRIDE cols * 2 bytes per chunk
    col_pass_bytes = 512 * 2  # 512 columns * 2 bytes per np pass offset in a row
    for is_even in (False, True):
        L.append(emit_compute(is_even, chunk_bytes, col_pass_bytes))
    text = "\n\n".join(L) + "\n"
    return text.replace("__K__", str(K)).replace("__KB__", str(KB_COUNT))


def emit_compute(is_even, chunk_bytes, col_pass_bytes):
    if is_even:
        header = (
            "func.def inline @compute_even(%a_ch: channel<tile<4096xbf16>>, "
            "%w_ch: channel<tile<4096xbf16>>, %c_view: view<4096xf32>, "
            "%o_ch: channel<tile<512xbf16>>, %stage_ch: channel<tile<512xbf16>>, "
            "%odd_ch: channel<tile<512xbf16>>, %o_buf: buffer, "
            "%out_base: index, %odd_base: index) {"
        )
    else:
        header = (
            "func.def inline @compute_odd(%a_ch: channel<tile<4096xbf16>>, "
            "%w_ch: channel<tile<4096xbf16>>, %c_view: view<4096xf32>, "
            "%o_ch: channel<tile<512xbf16>>) {"
        )
    body = []
    # outer np loop bookkeeping computed inside body if NP > 1
    if NP > 1:
        body += [
            "  %c0n = index.constant 0 : index",
            "  %c1n = index.constant 1 : index",
            f"  %cnp = index.constant {NP} : index",
            f"  %cpass = index.constant {col_pass_bytes} : index",
            "  scf.for %np = [%c0n to %cnp step %c1n] {",
        ]
        if is_even:
            body += [
                "  %np_off = index.mul %np, %cpass : index",
                "  %out_base_np = index.add %out_base, %np_off : index",
                "  %odd_base_np = index.add %odd_base, %np_off : index",
            ]
        ind = "  "
    else:
        ind = ""
    B = []
    B += [
        "%c0 = index.constant 0 : index",
        "%c1 = index.constant 1 : index",
        "%c2 = index.constant 2 : index",
        "%c4 = index.constant 4 : index",
        "%c8 = index.constant 8 : index",
        "%c32 = index.constant 32 : index",
        "%c64 = index.constant 64 : index",
        "%c512 = index.constant 512 : index",
        "%c4096 = index.constant 4096 : index",
        f"%cchunk = index.constant {chunk_bytes} : index",
        f"%ckb = index.constant {KB_COUNT} : index",
        "%zero = vector.splatf 0.0 : vector<64xf32>",
        "scf.for %chunk = [%c0 to %c64 step %c1] {",
        "  %zi = index.mul %chunk, %c64 : index",
        "  vector.store %zero, %c_view[%zi] : vector<64xf32>, view<4096xf32>",
        "}",
        "scf.for %kb = [%c0 to %ckb step %c1] {",
        "  %a_read, %a_values = channel.acquire %a_ch : channel<tile<4096xbf16>> -> (read<tile<4096xbf16>>, view<4096xbf16>)",
        "  %w_read, %w_values = channel.acquire %w_ch : channel<tile<4096xbf16>> -> (read<tile<4096xbf16>>, view<4096xbf16>)",
        "  scf.for %mi = [%c0 to %c8 step %c1] {",
        "    %mi512 = index.mul %mi, %c512 : index",
        "    %mi64 = index.mul %mi, %c64 : index",
        "    scf.for %nbg = [%c0 to %c4 step %c1] {",
        "      %ni0 = index.mul %nbg, %c2 : index",
        "      %ni1 = index.add %ni0, %c1 : index",
        "      %ni0_64 = index.mul %ni0, %c64 : index",
        "      %ni1_64 = index.mul %ni1, %c64 : index",
        "      %t0 = index.add %mi512, %ni0_64 : index",
        "      %t1 = index.add %mi512, %ni1_64 : index",
        "      %acc0_initial = vector.load %c_view[%t0] : view<4096xf32> -> vector<64xf32>",
        "      %acc1_initial = vector.load %c_view[%t1] : view<4096xf32> -> vector<64xf32>",
        "      %acc0_final, %acc1_final = scf.for %kt = [%c0 to %c8 step %c1](%acc0 = %acc0_initial : vector<64xf32>, %acc1 = %acc1_initial : vector<64xf32>) -> (vector<64xf32>, vector<64xf32>) unroll {",
        "        %abase = index.mul %kt, %c512 : index",
        "        %ai = index.add %abase, %mi64 : index",
        "        %bi0 = index.add %abase, %ni0_64 : index",
        "        %bi1 = index.add %abase, %ni1_64 : index",
        "        %a = vector.load %a_values[%ai] : view<4096xbf16> -> vector<64xbf16>",
        "        %b0 = vector.load %w_values[%bi0] : view<4096xbf16> -> vector<64xbf16>",
        "        %b1 = vector.load %w_values[%bi1] : view<4096xbf16> -> vector<64xbf16>",
        "        %ae = func.call @encode_tile(%a) : (vector<64xbf16>) -> (vector<72xi8>)",
        "        %b0e = func.call @encode_tile(%b0) : (vector<64xbf16>) -> (vector<72xi8>)",
        "        %b1e = func.call @encode_tile(%b1) : (vector<64xbf16>) -> (vector<72xi8>)",
        "        %n0 = func.call @mma_encoded(%ae, %b0e, %acc0) : (vector<72xi8>, vector<72xi8>, vector<64xf32>) -> (vector<64xf32>)",
        "        %n1 = func.call @mma_encoded(%ae, %b1e, %acc1) : (vector<72xi8>, vector<72xi8>, vector<64xf32>) -> (vector<64xf32>)",
        "        scf.yield %n0, %n1 : vector<64xf32>, vector<64xf32>",
        "      }",
        "      vector.store %acc0_final, %c_view[%t0] : vector<64xf32>, view<4096xf32>",
        "      vector.store %acc1_final, %c_view[%t1] : vector<64xf32>, view<4096xf32>",
        "    }",
        "  }",
        "  channel.release %w_read : read<tile<4096xbf16>>",
        "  channel.release %a_read : read<tile<4096xbf16>>",
        "}",
        "scf.for %mi = [%c0 to %c8 step %c1] {",
        "  %mi512 = index.mul %mi, %c512 : index",
        "  %o_write, %o_dest = channel.reserve %o_ch : channel<tile<512xbf16>> -> (write<tile<512xbf16>>, view<512xbf16>)",
        "  scf.for %ni = [%c0 to %c8 step %c1] {",
        "    %ni64 = index.mul %ni, %c64 : index",
        "    %src = index.add %mi512, %ni64 : index",
        "    %acc = vector.load %c_view[%src] : view<4096xf32> -> vector<64xf32>",
        "    %out_bf = vector.fptrunc %acc : vector<64xf32> to vector<64xbf16>",
        "    vector.store %out_bf, %o_dest[%ni64] : vector<64xbf16>, view<512xbf16>",
        "  }",
        "  channel.publish %o_write : write<tile<512xbf16>>",
    ]
    if is_even:
        if NP > 1:
            ob = "%out_base_np"
            ob2 = "%odd_base_np"
        else:
            ob = "%out_base"
            ob2 = "%odd_base"
        B += [
            "  %or, %ov = channel.acquire %odd_ch : channel<tile<512xbf16>> -> (read<tile<512xbf16>>, view<512xbf16>)",
            "  %sw, %sd = channel.reserve %stage_ch : channel<tile<512xbf16>> -> (write<tile<512xbf16>>, view<512xbf16>)",
            "  scf.for %ci = [%c0 to %c8 step %c1] {",
            "    %ci64 = index.mul %ci, %c64 : index",
            "    %cv = vector.load %ov[%ci64] : view<512xbf16> -> vector<64xbf16>",
            "    vector.store %cv, %sd[%ci64] : vector<64xbf16>, view<512xbf16>",
            "  }",
            "  channel.release %or : read<tile<512xbf16>>",
            "  channel.publish %sw : write<tile<512xbf16>>",
            "  %mi_b = index.mul %mi, %cchunk : index",
            "  %er, %ev = channel.acquire %o_ch : channel<tile<512xbf16>> -> (read<tile<512xbf16>>, view<512xbf16>)",
            f"  %off_i = index.add {ob}, %mi_b : index",
            "  %off = index.cast %off_i : index to offset",
            "  %ext = buffer.view %o_buf[%off] : buffer -> view<8x8x8xbf16, #encoding.layout.strided<strides=[8, N_, 1]>>".replace("N_", str(OUT_STRIDE)),
            "  %cp = kernel.async.copy %ev to %ext {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<512xbf16> to view<8x8x8xbf16, #encoding.layout.strided<strides=[8, N_, 1]>> -> kernel.async.token".replace("N_", str(OUT_STRIDE)),
            "  %g = kernel.async.group %cp : kernel.async.token -> kernel.async.group",
            "  kernel.async.wait %g {newer_groups = 0} : kernel.async.group",
            "  channel.release %er : read<tile<512xbf16>>",
            "  %sr, %sv = channel.acquire %stage_ch : channel<tile<512xbf16>> -> (read<tile<512xbf16>>, view<512xbf16>)",
            f"  %off2_i = index.add {ob2}, %mi_b : index",
            "  %off2 = index.cast %off2_i : index to offset",
            "  %ext2 = buffer.view %o_buf[%off2] : buffer -> view<8x8x8xbf16, #encoding.layout.strided<strides=[8, N_, 1]>>".replace("N_", str(OUT_STRIDE)),
            "  %cp2 = kernel.async.copy %sv to %ext2 {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<512xbf16> to view<8x8x8xbf16, #encoding.layout.strided<strides=[8, N_, 1]>> -> kernel.async.token".replace("N_", str(OUT_STRIDE)),
            "  %g2 = kernel.async.group %cp2 : kernel.async.token -> kernel.async.group",
            "  kernel.async.wait %g2 {newer_groups = 0} : kernel.async.group",
            "  channel.release %sr : read<tile<512xbf16>>",
        ]
    B.append("}")
    if NP > 1:
        body += indent(B, 2)
        body.append("  }")
    else:
        body += indent(B, 2)
    return "\n".join([header] + body + ["  func.return", "}"])


HELPERS = emit_helpers()


def gen():
    L = []
    L.append("aie2p.target<array> @array_target")
    L.append(HELPERS)
    L.append(
        f"pipeline.def<kernel> public retain target(@array_target) @{NAME}() "
        "run(%a_arg: buffer, %w_arg: buffer, %c_arg: buffer) {"
    )
    L.append("  %au, %wu, %cu = buffer.assume.noalias %a_arg, %w_arg, %c_arg : buffer, buffer, buffer")
    L.append(
        "  %a, %w, %c = buffer.assume.alignment %au, %wu, %cu {minimum_alignment = 64} : buffer, buffer, buffer"
    )
    L.append("  %origin = index.constant 0 : offset")
    cap_a = KB_COUNT if NP > 1 else 4
    ash_bytes = cap_a * 8192
    L.append(f"  %ash_bytes = index.constant {ash_bytes} : offset")
    L.append("  %wsh_bytes = index.constant 32768 : offset")
    L.append("  %ab_bytes = index.constant 16384 : offset")
    L.append("  %wb_bytes = index.constant 16384 : offset")
    L.append("  %cb_bytes = index.constant 16384 : offset")
    L.append("  %ob_bytes = index.constant 1024 : offset")
    L.append("  %cap4 = index.constant 4 : index")
    L.append(f"  %cap_a = index.constant {cap_a} : index")
    L.append("  %double = index.constant 2 : index")
    L.append("  %single = index.constant 1 : index")
    for c in range(COLS):
        L.append(f"  %memcol_{c} = pipeline.memory<workgroup>[{c}, 1] : pool")
    for c in range(COLS):
        # For NP>1 with KB_COUNT>32 the shared A buffer fills memory tiles
        # 0..3 completely (512 KiB), so shared W moves to tiles 4..7.
        wtile = (4 + (c % 4)) if (NP > 1 and KB_COUNT > 32) else c
        L.append(f"  %ws_sh_{c} = buffer.alloca<workgroup> pool(%memcol_{wtile}) align(64) %wsh_bytes : buffer")
        L.append(f"  %wv_sh_{c} = buffer.view %ws_sh_{c}[%origin] : buffer -> view<4x4096xbf16>")
        L.append(f"  %wc_sh_{c} = channel.bind<fifo> %wv_sh_{c}, %cap4 : view<4x4096xbf16>, index -> channel<tile<4096xbf16>>")
    for r in range(ROWS):
        L.append(f"  %as_sh_{r} = buffer.alloca<workgroup> pool(%memcol_{r}) align(64) %ash_bytes : buffer")
        L.append(f"  %av_sh_{r} = buffer.view %as_sh_{r}[%origin] : buffer -> view<{cap_a}x4096xbf16>")
        L.append(f"  %ac_sh_{r} = channel.bind<fifo> %av_sh_{r}, %cap_a : view<{cap_a}x4096xbf16>, index -> channel<tile<4096xbf16>>")
    for col in range(COLS):
        for ri in range(ROWS):
            row = ri + 2
            p = f"{col}_{row}"
            L.append(f"  %mem_{p} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            L.append(f"  %as_{p} = buffer.alloca<workgroup> pool(%mem_{p}) align(64) %ab_bytes : buffer")
            L.append(f"  %av_{p} = buffer.view %as_{p}[%origin] : buffer -> view<2x4096xbf16>")
            L.append(f"  %ac_{p} = channel.bind<fifo> %av_{p}, %double : view<2x4096xbf16>, index -> channel<tile<4096xbf16>>")
            L.append(f"  %ws_{p} = buffer.alloca<workgroup> pool(%mem_{p}) align(64) %wb_bytes : buffer")
            L.append(f"  %wv_{p} = buffer.view %ws_{p}[%origin] : buffer -> view<2x4096xbf16>")
            L.append(f"  %wc_{p} = channel.bind<fifo> %wv_{p}, %double : view<2x4096xbf16>, index -> channel<tile<4096xbf16>>")
            L.append(f"  %cs_{p} = buffer.alloca<workgroup> pool(%mem_{p}) align(64) %cb_bytes : buffer")
            L.append(f"  %cv_{p} = buffer.view %cs_{p}[%origin] : buffer -> view<4096xf32>")
            L.append(f"  %os_{p} = buffer.alloca<workgroup> pool(%mem_{p}) align(64) %ob_bytes : buffer")
            L.append(f"  %ov_{p} = buffer.view %os_{p}[%origin] : buffer -> view<1x512xbf16>")
            L.append(f"  %oc_{p} = channel.bind<fifo> %ov_{p}, %single : view<1x512xbf16>, index -> channel<tile<512xbf16>>")
            if (row % 2) == 0:
                L.append(f"  %ss_{p} = buffer.alloca<workgroup> pool(%mem_{p}) align(64) %ob_bytes : buffer")
                L.append(f"  %sv_{p} = buffer.view %ss_{p}[%origin] : buffer -> view<1x512xbf16>")
                L.append(f"  %sc_{p} = channel.bind<fifo> %sv_{p}, %single : view<1x512xbf16>, index -> channel<tile<512xbf16>>")
    for r in range(ROWS):
        row = r + 2
        a_base = r * M_GROUP * K * 2
        L.append(f"  %ab_sh_{r} = index.constant {a_base} : index")
        L.append(f"  pipeline.strand workers([{r}, 2], [1, 1], [1, 1]) {{")
        L.append(f"    func.call @ingress_a(%a, %ac_sh_{r}, %ab_sh_{r}) : (buffer, channel<tile<4096xbf16>>, index)")
        L.append("  }")
        dst = ", ".join([f"%ac_{c}_{row}" for c in range(COLS)])
        typ = ", ".join(["channel<tile<4096xbf16>>"] * COLS)
        L.append(f"  pipeline.strand workers([{r}, 2], [1, 1], [1, 1]) {{")
        L.append(f"    func.call @fanout_a(%ac_sh_{r}, {dst}) : (channel<tile<4096xbf16>>, {typ})")
        L.append("  }")
    for c in range(COLS):
        w_base = c * NP * KB_COUNT * 8192
        L.append(f"  %wb_sh_{c} = index.constant {w_base} : index")
        L.append(f"  pipeline.strand workers([{c}, 2], [1, 1], [1, 1]) {{")
        L.append(f"    func.call @ingress_w(%w, %wc_sh_{c}, %wb_sh_{c}) : (buffer, channel<tile<4096xbf16>>, index)")
        L.append("  }")
        dst = ", ".join([f"%wc_{c}_{ri + 2}" for ri in range(ROWS)])
        typ = ", ".join(["channel<tile<4096xbf16>>"] * ROWS)
        L.append(f"  pipeline.strand workers([{c}, 2], [1, 1], [1, 1]) {{")
        L.append(f"    func.call @fanout_w(%wc_sh_{c}, {dst}) : (channel<tile<4096xbf16>>, {typ})")
        L.append("  }")
    tile_stride = M_GROUP * OUT_STRIDE * 2
    for col in range(COLS):
        for ri in range(ROWS):
            row = ri + 2
            p = f"{col}_{row}"
            out_base = ri * tile_stride + col * 64 * 2
            if (row % 2) == 0:
                odd_p = f"{col}_{row + 1}"
                odd_base = (ri + 1) * tile_stride + col * 64 * 2
                L.append(f"  %ob_{p} = index.constant {out_base} : index")
                L.append(f"  %obp_{p} = index.constant {odd_base} : index")
                L.append(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
                L.append(
                    f"    func.call @compute_even(%ac_{p}, %wc_{p}, %cv_{p}, %oc_{p}, %sc_{p}, %oc_{odd_p}, %c, %ob_{p}, %obp_{p}) : "
                    "(channel<tile<4096xbf16>>, channel<tile<4096xbf16>>, view<4096xf32>, channel<tile<512xbf16>>, "
                    "channel<tile<512xbf16>>, channel<tile<512xbf16>>, buffer, index, index)"
                )
                L.append("  }")
            else:
                L.append(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
                L.append(
                    f"    func.call @compute_odd(%ac_{p}, %wc_{p}, %cv_{p}, %oc_{p}) : "
                    "(channel<tile<4096xbf16>>, channel<tile<4096xbf16>>, view<4096xf32>, channel<tile<512xbf16>>)"
                )
                L.append("  }")
    L.append("}")
    L.append("")
    L.append(f"check.case public @{NAME}_case {{")
    L.append(f"  %a = check.generate.fill value(0.0625) : tensor<256x{K}xbf16>")
    L.append(f"  %w = check.generate.fill value(0.0625) : tensor<{N * K}xbf16>")
    L.append(f"  %c = check.generate.fill value(-1.0) : tensor<256x{N}xbf16>")
    L.append(f"  kernel.launch @{NAME}(%a, %w, %c) : (tensor<256x{K}xbf16>, tensor<{N * K}xbf16>, tensor<256x{N}xbf16>)")
    L.append(f"  %expected = check.generate.fill value({K * 0.0625 * 0.0625}) : tensor<256x{N}xf32>")
    L.append(f"  check.expect.approximate actual(%c) expected(%expected) atol(0.5) rtol(0.02) nan(same) : tensor<256x{N}xbf16>, tensor<256x{N}xf32>")
    L.append("  check.return")
    L.append("}")
    L.append("")
    L.append(f"check.benchmark<@{NAME}_case> @{NAME}_bench")
    return "\n".join(L) + "\n"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), NAME + ".loom")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(gen())
    print("wrote", out)


if __name__ == "__main__":
    main()
