#!/usr/bin/env python3
"""Generate the Ciru-shaped multi-core Loom BF16 GEMM kernel
gemm_bf16_2048x512_c32 (16 compute tiles: 8 cols x 2 rows):

    C[256, 512] (bf16) = A[256, 2048] (bf16, row-major) @ W[512, 2048]^T (bf16)

W is pre-packed offline into 8 columns x 64 K-block records (K-block = 32,
4 KiB each; [kt=4][nt=8][n_in][k_in]):
    flat[((col*64 + kb)*2048) + (kt*8 + nt)*64 + n_in*8 + k_in]
        = W[col*64 + nt*8 + n_in, kb*32 + kt*8 + k_in]

Why 16 compute tiles and K-block 32:
  - Each compute tile holds 128 M rows x 64 N cols in 32 KiB F32 accumulator;
    A local double buffer 2x4096 bf16 (16 KiB), W local double buffer
    2x2048 bf16 (8 KiB), output channel 512 bf16 (1 KiB) => 57 KiB / 64 KiB.
  - XDNA2 shims provide 2 Egress DMA queues per direction; egress queue demand
    is one lifetime per compute worker, so <=16 compute workers fit. With 32
    workers egress overflow (32 > 16 total shim dir1 queues) fails admission.
  - Ingress A: 2 strands (one per 128-row M group, cols 0..1) into shared A
    channels on memory tiles [r,1], fanout to 8 columns (strand at [r,2]).
  - Ingress W: 8 strands (one per column) into shared W channels on memory
    tiles [c,1], fanout to 2 rows (strand at [c,3]).
  - Compute strands on tiles [c, row] (row 2..3): 1x2 register-blocked native
    8x8x8 BFP16EBS8 MMA, unrolled kt (4 steps), f32->bf16 conversion and
    workgroup->global output copy via a local channel slot.
  - Device must be opened with columns=8:
        --device=xdna://0?columns=8
    (default XDNA HAL context is columns=1; ELF header column_count=8 must
    match the admitted context).
"""
import os
import sys

M = 256
N = 512
K = int(os.environ.get("GEMM_K", "2048"))
KB = 32
KB_COUNT = K // KB
ROWS = 2
COLS = 8
M_GROUP = 128
NAME = f"gemm_bf16_{K}x{N}_c32"

HELPERS = r'''
func.def inline @encode_tile(%value: vector<64xbf16>) -> (vector<72xi8>) {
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
}

func.def inline @ingress_a(%a: buffer, %a_ch: channel<tile<4096xbf16>>, %a_base: index) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant __KB__ : index
  %cstep = index.constant 64 : index
  scf.for %kb = [%c0 to %ct step %c1] {
    %a_kb = index.mul %kb, %cstep : index
    %a_off_i = index.add %a_base, %a_kb : index
    %a_off = index.cast %a_off_i : index to offset
    %a_ext = buffer.view %a[%a_off] : buffer -> view<4x128x8xbf16, #encoding.layout.strided<strides=[8, __K__, 1]>>
    %a_wr, %a_dst = channel.reserve %a_ch : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)
    %a_cp = kernel.async.copy %a_ext to %a_dst {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<4x128x8xbf16, #encoding.layout.strided<strides=[8, __K__, 1]>> to view<4096xbf16> -> kernel.async.token
    %a_g = kernel.async.group %a_cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %a_g {newer_groups = 0} : kernel.async.group
    channel.publish %a_wr : write<tile<4096xbf16>>
  }
  func.return
}

func.def inline @ingress_w(%w: buffer, %w_ch: channel<tile<2048xbf16>>, %w_base: index) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant __KB__ : index
  %c4096 = index.constant 4096 : index
  scf.for %kb = [%c0 to %ct step %c1] {
    %w_kb = index.mul %kb, %c4096 : index
    %w_off_i = index.add %w_base, %w_kb : index
    %w_off = index.cast %w_off_i : index to offset
    %w_ext = buffer.view %w[%w_off] : buffer -> view<2048xbf16>
    %w_wr, %w_dst = channel.reserve %w_ch : channel<tile<2048xbf16>> -> (write<tile<2048xbf16>>, view<2048xbf16>)
    %w_cp = kernel.async.copy %w_ext to %w_dst {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<2048xbf16> to view<2048xbf16> -> kernel.async.token
    %w_g = kernel.async.group %w_cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %w_g {newer_groups = 0} : kernel.async.group
    channel.publish %w_wr : write<tile<2048xbf16>>
  }
  func.return
}

func.def inline @fanout_a(%src: channel<tile<4096xbf16>>, %d0: channel<tile<4096xbf16>>, %d1: channel<tile<4096xbf16>>, %d2: channel<tile<4096xbf16>>, %d3: channel<tile<4096xbf16>>, %d4: channel<tile<4096xbf16>>, %d5: channel<tile<4096xbf16>>, %d6: channel<tile<4096xbf16>>, %d7: channel<tile<4096xbf16>>) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant __KB__ : index
  scf.for %i = [%c0 to %ct step %c1] {
    %r, %v = channel.acquire %src : channel<tile<4096xbf16>> -> (read<tile<4096xbf16>>, view<4096xbf16>)
    %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7 = channel.fanout %r : read<tile<4096xbf16>> -> (read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>, read<tile<4096xbf16>>)
    %w0, %p0 = channel.reserve %d0 : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)
    %w1, %p1 = channel.reserve %d1 : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)
    %w2, %p2 = channel.reserve %d2 : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)
    %w3, %p3 = channel.reserve %d3 : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)
    %w4, %p4 = channel.reserve %d4 : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)
    %w5, %p5 = channel.reserve %d5 : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)
    %w6, %p6 = channel.reserve %d6 : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)
    %w7, %p7 = channel.reserve %d7 : channel<tile<4096xbf16>> -> (write<tile<4096xbf16>>, view<4096xbf16>)
    channel.copy %o0 -> %w0 : read<tile<4096xbf16>>, write<tile<4096xbf16>>
    channel.copy %o1 -> %w1 : read<tile<4096xbf16>>, write<tile<4096xbf16>>
    channel.copy %o2 -> %w2 : read<tile<4096xbf16>>, write<tile<4096xbf16>>
    channel.copy %o3 -> %w3 : read<tile<4096xbf16>>, write<tile<4096xbf16>>
    channel.copy %o4 -> %w4 : read<tile<4096xbf16>>, write<tile<4096xbf16>>
    channel.copy %o5 -> %w5 : read<tile<4096xbf16>>, write<tile<4096xbf16>>
    channel.copy %o6 -> %w6 : read<tile<4096xbf16>>, write<tile<4096xbf16>>
    channel.copy %o7 -> %w7 : read<tile<4096xbf16>>, write<tile<4096xbf16>>
  }
  func.return
}

func.def inline @fanout_w(%src: channel<tile<2048xbf16>>, %d0: channel<tile<2048xbf16>>, %d1: channel<tile<2048xbf16>>) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant __KB__ : index
  scf.for %i = [%c0 to %ct step %c1] {
    %r, %v = channel.acquire %src : channel<tile<2048xbf16>> -> (read<tile<2048xbf16>>, view<2048xbf16>)
    %o0, %o1 = channel.fanout %r : read<tile<2048xbf16>> -> (read<tile<2048xbf16>>, read<tile<2048xbf16>>)
    %w0, %p0 = channel.reserve %d0 : channel<tile<2048xbf16>> -> (write<tile<2048xbf16>>, view<2048xbf16>)
    %w1, %p1 = channel.reserve %d1 : channel<tile<2048xbf16>> -> (write<tile<2048xbf16>>, view<2048xbf16>)
    channel.copy %o0 -> %w0 : read<tile<2048xbf16>>, write<tile<2048xbf16>>
    channel.copy %o1 -> %w1 : read<tile<2048xbf16>>, write<tile<2048xbf16>>
  }
  func.return
}

func.def inline @compute_core(%a_ch: channel<tile<4096xbf16>>, %w_ch: channel<tile<2048xbf16>>, %c_view: view<8192xf32>, %o_ch: channel<tile<512xbf16>>, %o_buf: buffer, %out_base: index) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %ckb = index.constant __KB__ : index
  %c64 = index.constant 64 : index
  %c128 = index.constant 128 : index
  %c512 = index.constant 512 : index
  %c1024 = index.constant 1024 : index
  %c8192 = index.constant 8192 : index
  %zero = vector.splatf 0.0 : vector<64xf32>
  scf.for %chunk = [%c0 to %c128 step %c1] {
    %zi = index.mul %chunk, %c64 : index
    vector.store %zero, %c_view[%zi] : vector<64xf32>, view<8192xf32>
  }
  scf.for %kb = [%c0 to %ckb step %c1] {
    %a_read, %a_values = channel.acquire %a_ch : channel<tile<4096xbf16>> -> (read<tile<4096xbf16>>, view<4096xbf16>)
    %w_read, %w_values = channel.acquire %w_ch : channel<tile<2048xbf16>> -> (read<tile<2048xbf16>>, view<2048xbf16>)
    scf.for %mi = [%c0 to %c16 step %c1] {
      %mi64 = index.mul %mi, %c64 : index
      scf.for %nbg = [%c0 to %c4 step %c1] {
        %ni0 = index.mul %nbg, %c2 : index
        %ni1 = index.add %ni0, %c1 : index
        %mi8 = index.mul %mi, %c8 : index
        %t0_linear = index.add %mi8, %ni0 : index
        %t0 = index.mul %t0_linear, %c64 : index
        %t1_linear = index.add %mi8, %ni1 : index
        %t1 = index.mul %t1_linear, %c64 : index
        %ni0_64 = index.mul %ni0, %c64 : index
        %ni1_64 = index.mul %ni1, %c64 : index
        %acc0_initial = vector.load %c_view[%t0] : view<8192xf32> -> vector<64xf32>
        %acc1_initial = vector.load %c_view[%t1] : view<8192xf32> -> vector<64xf32>
        %acc0_final, %acc1_final = scf.for %kt = [%c0 to %c4 step %c1](%acc0 = %acc0_initial : vector<64xf32>, %acc1 = %acc1_initial : vector<64xf32>) -> (vector<64xf32>, vector<64xf32>) unroll {
          %abase = index.mul %kt, %c1024 : index
          %ai = index.add %abase, %mi64 : index
          %bbase = index.mul %kt, %c512 : index
          %bi0 = index.add %bbase, %ni0_64 : index
          %bi1 = index.add %bbase, %ni1_64 : index
          %a = vector.load %a_values[%ai] : view<4096xbf16> -> vector<64xbf16>
          %b0 = vector.load %w_values[%bi0] : view<2048xbf16> -> vector<64xbf16>
          %b1 = vector.load %w_values[%bi1] : view<2048xbf16> -> vector<64xbf16>
          %ae = func.call @encode_tile(%a) : (vector<64xbf16>) -> (vector<72xi8>)
          %b0e = func.call @encode_tile(%b0) : (vector<64xbf16>) -> (vector<72xi8>)
          %b1e = func.call @encode_tile(%b1) : (vector<64xbf16>) -> (vector<72xi8>)
          %n0 = func.call @mma_encoded(%ae, %b0e, %acc0) : (vector<72xi8>, vector<72xi8>, vector<64xf32>) -> (vector<64xf32>)
          %n1 = func.call @mma_encoded(%ae, %b1e, %acc1) : (vector<72xi8>, vector<72xi8>, vector<64xf32>) -> (vector<64xf32>)
          scf.yield %n0, %n1 : vector<64xf32>, vector<64xf32>
        }
        vector.store %acc0_final, %c_view[%t0] : vector<64xf32>, view<8192xf32>
        vector.store %acc1_final, %c_view[%t1] : vector<64xf32>, view<8192xf32>
      }
    }
    channel.release %w_read : read<tile<2048xbf16>>
    channel.release %a_read : read<tile<4096xbf16>>
  }
  scf.for %mi = [%c0 to %c16 step %c1] {
    %o_write, %o_dest = channel.reserve %o_ch : channel<tile<512xbf16>> -> (write<tile<512xbf16>>, view<512xbf16>)
    %mi_c = index.mul %mi, %c512 : index
    scf.for %ni = [%c0 to %c8 step %c1] {
      %ni64 = index.mul %ni, %c64 : index
      %src = index.add %mi_c, %ni64 : index
      %acc = vector.load %c_view[%src] : view<8192xf32> -> vector<64xf32>
      %out_bf = vector.fptrunc %acc : vector<64xf32> to vector<64xbf16>
      vector.store %out_bf, %o_dest[%ni64] : vector<64xbf16>, view<512xbf16>
    }
    channel.publish %o_write : write<tile<512xbf16>>
    %o_read, %o_view = channel.acquire %o_ch : channel<tile<512xbf16>> -> (read<tile<512xbf16>>, view<512xbf16>)
    %mi_b = index.mul %mi, %c8192 : index
    %off_i = index.add %out_base, %mi_b : index
    %off = index.cast %off_i : index to offset
    %ext = buffer.view %o_buf[%off] : buffer -> view<8x8x8xbf16, #encoding.layout.strided<strides=[8, 512, 1]>>
    %cp = kernel.async.copy %o_view to %ext {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<512xbf16> to view<8x8x8xbf16, #encoding.layout.strided<strides=[8, 512, 1]>> -> kernel.async.token
    %g = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %g {newer_groups = 0} : kernel.async.group
    channel.release %o_read : read<tile<512xbf16>>
  }
  func.return
}
'''
HELPERS = HELPERS.replace("__K__", str(K)).replace("__KB__", str(KB_COUNT))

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
    L.append("  %ash_bytes = index.constant 32768 : offset")
    L.append("  %wsh_bytes = index.constant 16384 : offset")
    L.append("  %ab_bytes = index.constant 16384 : offset")
    L.append("  %wb_bytes = index.constant 8192 : offset")
    L.append("  %cb_bytes = index.constant 32768 : offset")
    L.append("  %ob_bytes = index.constant 1024 : offset")
    L.append("  %cap4 = index.constant 4 : index")
    L.append("  %double = index.constant 2 : index")
    L.append("  %single = index.constant 1 : index")
    # memory tiles row 1
    for c in range(COLS):
        L.append(f"  %memcol_{c} = pipeline.memory<workgroup>[{c}, 1] : pool")
    for r in range(ROWS):
        L.append(f"  %as_sh_{r} = buffer.alloca<workgroup> pool(%memcol_{r}) align(64) %ash_bytes : buffer")
        L.append(f"  %av_sh_{r} = buffer.view %as_sh_{r}[%origin] : buffer -> view<4x4096xbf16>")
        L.append(f"  %ac_sh_{r} = channel.bind<fifo> %av_sh_{r}, %cap4 : view<4x4096xbf16>, index -> channel<tile<4096xbf16>>")
    for c in range(COLS):
        L.append(f"  %ws_sh_{c} = buffer.alloca<workgroup> pool(%memcol_{c}) align(64) %wsh_bytes : buffer")
        L.append(f"  %wv_sh_{c} = buffer.view %ws_sh_{c}[%origin] : buffer -> view<4x2048xbf16>")
        L.append(f"  %wc_sh_{c} = channel.bind<fifo> %wv_sh_{c}, %cap4 : view<4x2048xbf16>, index -> channel<tile<2048xbf16>>")
    # compute tiles rows 2..5
    for col in range(COLS):
        for ri in range(ROWS):
            row = ri + 2
            p = f"{col}_{row}"
            L.append(f"  %mem_{p} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            L.append(f"  %as_{p} = buffer.alloca<workgroup> pool(%mem_{p}) align(64) %ab_bytes : buffer")
            L.append(f"  %av_{p} = buffer.view %as_{p}[%origin] : buffer -> view<2x4096xbf16>")
            L.append(f"  %ac_{p} = channel.bind<fifo> %av_{p}, %double : view<2x4096xbf16>, index -> channel<tile<4096xbf16>>")
            L.append(f"  %ws_{p} = buffer.alloca<workgroup> pool(%mem_{p}) align(64) %wb_bytes : buffer")
            L.append(f"  %wv_{p} = buffer.view %ws_{p}[%origin] : buffer -> view<2x2048xbf16>")
            L.append(f"  %wc_{p} = channel.bind<fifo> %wv_{p}, %double : view<2x2048xbf16>, index -> channel<tile<2048xbf16>>")
            L.append(f"  %cs_{p} = buffer.alloca<workgroup> pool(%mem_{p}) align(64) %cb_bytes : buffer")
            L.append(f"  %cv_{p} = buffer.view %cs_{p}[%origin] : buffer -> view<8192xf32>")
            L.append(f"  %os_{p} = buffer.alloca<workgroup> pool(%mem_{p}) align(64) %ob_bytes : buffer")
            L.append(f"  %ov_{p} = buffer.view %os_{p}[%origin] : buffer -> view<1x512xbf16>")
            L.append(f"  %oc_{p} = channel.bind<fifo> %ov_{p}, %single : view<1x512xbf16>, index -> channel<tile<512xbf16>>")
    # ingress + fanout A per row group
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
    # ingress + fanout W per column
    for c in range(COLS):
        w_base = c * KB_COUNT * 4096
        L.append(f"  %wb_sh_{c} = index.constant {w_base} : index")
        L.append(f"  pipeline.strand workers([{c}, 3], [1, 1], [1, 1]) {{")
        L.append(f"    func.call @ingress_w(%w, %wc_sh_{c}, %wb_sh_{c}) : (buffer, channel<tile<2048xbf16>>, index)")
        L.append("  }")
        dst = ", ".join([f"%wc_{c}_{ri + 2}" for ri in range(ROWS)])
        typ = ", ".join(["channel<tile<2048xbf16>>"] * ROWS)
        L.append(f"  pipeline.strand workers([{c}, 3], [1, 1], [1, 1]) {{")
        L.append(f"    func.call @fanout_w(%wc_sh_{c}, {dst}) : (channel<tile<2048xbf16>>, {typ})")
        L.append("  }")
    # compute strands
    for col in range(COLS):
        for ri in range(ROWS):
            row = ri + 2
            p = f"{col}_{row}"
            out_base = ri * M_GROUP * N * 2 + col * 64 * 2
            L.append(f"  %ob_{p} = index.constant {out_base} : index")
            L.append(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            L.append(f"    func.call @compute_core(%ac_{p}, %wc_{p}, %cv_{p}, %oc_{p}, %c, %ob_{p}) : (channel<tile<4096xbf16>>, channel<tile<2048xbf16>>, view<8192xf32>, channel<tile<512xbf16>>, buffer, index)")
            L.append("  }")
    L.append("}")
    L.append("")
    L.append(f"check.case public @{NAME}_case {{")
    L.append(f"  %a = check.generate.fill value(0.0625) : tensor<256x{K}xbf16>")
    L.append(f"  %w = check.generate.fill value(0.0625) : tensor<{8*KB_COUNT*2048}xbf16>")
    L.append("  %c = check.generate.fill value(-1.0) : tensor<256x512xbf16>")
    L.append(f"  kernel.launch @{NAME}(%a, %w, %c) : (tensor<256x{K}xbf16>, tensor<{8*KB_COUNT*2048}xbf16>, tensor<256x512xbf16>)")
    L.append(f"  %expected = check.generate.fill value({K*0.0625*0.0625}) : tensor<256x512xf32>")
    L.append("  check.expect.approximate actual(%c) expected(%expected) atol(0.5) rtol(0.02) nan(same) : tensor<256x512xbf16>, tensor<256x512xf32>")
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
