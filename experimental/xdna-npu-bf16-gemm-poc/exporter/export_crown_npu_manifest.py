#!/usr/bin/env python3
"""Export a CROWN Qwen4 GGUF into the Loom NPU offload manifest format.

Manifest schema: schema_version=1, weight_layout=row_major_nk.
Every entry stores bf16 weights as [rows=N, cols=K] row-major.

Tensor mapping (GGUF dims are (K, N), memory row-major [N, K]):
  gdn_z        <- blk.N.attn_qkv_gate.weight rows [8192 .. 8192+width)  (K=2048)
  gdn_out_hi   <- blk.N.ssm_out.weight         rows [0 .. width)        (K=4096)
  qsa_q_hi     <- blk.N.attn_q.weight          rows [0 .. width)        (K=2048)
  qsa_out_hi   <- blk.N.attn_output.weight     rows [0 .. width)        (K=4096)
  shared_ffn   <- blk.N.ffn_gate_shexp.weight  (K=2048, N=512, rows=512)
                  blk.N.ffn_up_shexp.weight    (K=2048, N=512, rows=512)
                  blk.N.ffn_down_shexp.weight  (K=512,  N=2048, rows=2048)
"""

import argparse
import hashlib
import json
import os
import struct
import sys

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8


class GGUFFile:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self.tensors = {}
        self.alignment = 32
        self._parse_header()

    def _read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("unexpected EOF")
        return b

    def _read_str(self):
        n = struct.unpack("<Q", self._read(8))[0]
        return self._read(n).decode("utf-8", "replace")

    def _read_kv(self):
        key = self._read_str()
        vtype = struct.unpack("<I", self._read(4))[0]
        if vtype in (0, 1, 7):
            val = self._read(1)[0]
        elif vtype in (2, 3):
            val = struct.unpack("<H", self._read(2))[0]
        elif vtype in (4, 5, 6):
            val = struct.unpack("<I", self._read(4))[0]
        elif vtype == 8:
            val = self._read_str()
        elif vtype == 9:
            etype, count = struct.unpack("<IQ", self._read(12))
            if etype in (0, 1, 7):
                raw = self._read(count)
                val = list(raw)
            elif etype in (2, 3):
                val = list(struct.unpack("<" + "H" * count, self._read(2 * count)))
            elif etype in (4, 5, 6):
                val = list(struct.unpack("<" + "I" * count, self._read(4 * count)))
            elif etype == 8:
                val = [self._read_str() for _ in range(count)]
            elif etype in (10, 11, 12):
                val = list(struct.unpack("<" + "Q" * count, self._read(8 * count)))
            else:
                raise ValueError(f"array elem type {etype}")
        elif vtype in (10, 11, 12):
            val = struct.unpack("<Q", self._read(8))[0]
        else:
            raise ValueError(f"kv type {vtype}")
        if key == "general.alignment":
            self.alignment = int(val)

    def _parse_header(self):
        magic = self._read(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF file")
        version, tensor_count, kv_count = struct.unpack("<IQQ", self._read(20))
        self.version = version
        for _ in range(kv_count):
            self._read_kv()
        infos = []
        for _ in range(tensor_count):
            name = self._read_str()
            nd = struct.unpack("<I", self._read(4))[0]
            dims = struct.unpack("<" + "Q" * nd, self._read(8 * nd))
            typ, off = struct.unpack("<IQ", self._read(12))
            infos.append((name, dims, typ, off))
        pos = self.f.tell()
        pad = (-pos) % self.alignment
        self.data_base = pos + pad
        for name, dims, typ, off in infos:
            self.tensors[name] = {
                "dims": dims,
                "type": typ,
                "offset": self.data_base + off,
            }

    def tensor(self, name):
        if name not in self.tensors:
            raise KeyError(name)
        return self.tensors[name]

    def row_bytes(self, name):
        t = self.tensor(name)
        k = t["dims"][0]
        if t["type"] == GGML_TYPE_Q8_0:
            if k % 32 != 0:
                raise ValueError(f"{name}: K={k} not divisible by 32")
            return (k // 32) * 34
        if t["type"] == GGML_TYPE_F32:
            return k * 4
        raise ValueError(f"{name}: unsupported ggml type {t['type']}")

    def read_rows_bf16(self, name, row_start, row_count):
        """Read rows [row_start, row_start+row_count) of a 2D tensor as bf16 LE.

        Returns bytes of length row_count * K * 2 (row-major [rows, K]).
        """
        t = self.tensor(name)
        dims = t["dims"]
        if len(dims) != 2:
            raise ValueError(f"{name}: expected 2D tensor, got {dims}")
        k = int(dims[0])
        n = int(dims[1])
        if row_start < 0 or row_start + row_count > n:
            raise ValueError(
                f"{name}: rows [{row_start},{row_start+row_count}) out of N={n}")
        rb = self.row_bytes(name)
        self.f.seek(t["offset"] + row_start * rb)
        raw = self._read(row_count * rb)

        import numpy as np

        if t["type"] == GGML_TYPE_Q8_0:
            blocks_per_row = k // 32
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(row_count, blocks_per_row, 34)
            scales_u16 = arr[:, :, :2].copy().view("<u2").reshape(row_count, blocks_per_row)
            # float16 -> float32
            scales_f16 = scales_u16.view("<f2").astype(np.float32)
            # scale stored as IEEE half bits
            qs = arr[:, :, 2:].copy().view(np.int8).astype(np.float32)
            vals = qs * scales_f16[:, :, None]
            vals = vals.reshape(row_count, k)
        elif t["type"] == GGML_TYPE_F32:
            vals = np.frombuffer(raw, dtype="<f4").reshape(row_count, k).astype(np.float32)
        else:
            raise ValueError(f"{name}: unsupported ggml type {t['type']}")

        # float32 -> bf16 round-to-nearest-even
        u = vals.astype(np.float32).view(np.uint32)
        lsb = (u >> 16) & np.uint32(1)
        bf = ((u + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)
        return bf.tobytes(), vals


def build_manifest(gguf_path, args):
    g = GGUFFile(gguf_path)
    widths = {
        "gdn_z": args.gdn_z,
        "gdn_out_hi": args.gdn_out,
        "qsa_q_hi": args.qsa_q,
        "qsa_out_hi": args.qsa_out,
        "shared_ffn": args.shared_ffn,
    }
    num_layers = args.num_layers
    layers = list(range(args.begin_layer, args.end_layer))

    out_dir = os.path.dirname(os.path.abspath(args.weights_out))
    os.makedirs(out_dir, exist_ok=True)
    tmp_weights = args.weights_out + ".tmp"
    entries = []
    offset = 0
    hasher = hashlib.sha256()
    smoke_meta = {}

    with open(tmp_weights, "w+b") as wf:
        def add_entry(layer, op, subop, tensor, row_start, rows, cols):
            nonlocal offset
            data, f32 = g.read_rows_bf16(tensor, row_start, rows)
            if len(data) != rows * cols * 2:
                raise ValueError(
                    f"{tensor}: got {len(data)} bytes expected {rows*cols*2}")
            wf.write(data)
            hasher.update(data)
            entries.append({
                "layer": layer,
                "op": op,
                "subop": subop,
                "offset": offset,
                "byte_len": len(data),
                "rows": rows,
                "cols": cols,
                "dtype": "bf16",
            })
            offset += len(data)
            return data, f32

        for layer in layers:
            is_qsa = (layer % 4) == 3
            if not is_qsa:
                if widths["gdn_z"] > 0:
                    add_entry(layer, "gdn_z", "", f"blk.{layer}.attn_qkv_gate.weight",
                              8192, widths["gdn_z"], 2048)
                if widths["gdn_out_hi"] > 0:
                    add_entry(layer, "gdn_out_hi", "",
                              f"blk.{layer}.ssm_out.weight",
                              0, widths["gdn_out_hi"], 4096)
            else:
                if widths["qsa_q_hi"] > 0:
                    # Upper query heads: take the last `width` rows of the
                    # query projection (width=8192 covers all query+gate rows).
                    q_t = g.tensor(f"blk.{layer}.attn_q.weight")
                    q_rows = int(q_t["dims"][1])
                    start = q_rows - widths["qsa_q_hi"]
                    add_entry(layer, "qsa_q_hi", "",
                              f"blk.{layer}.attn_q.weight",
                              start, widths["qsa_q_hi"], 2048)
                if widths["qsa_out_hi"] > 0:
                    # High (upper) slice of the 2048-wide output projection:
                    # rows [2048 - width .. 2048), K=4096.
                    o_t = g.tensor(f"blk.{layer}.attn_output.weight")
                    o_rows = int(o_t["dims"][1])
                    add_entry(layer, "qsa_out_hi", "",
                              f"blk.{layer}.attn_output.weight",
                              o_rows - widths["qsa_out_hi"], widths["qsa_out_hi"],
                              4096)
            if widths["shared_ffn"] == 512:
                add_entry(layer, "shared_ffn", "gate",
                          f"blk.{layer}.ffn_gate_shexp.weight", 0, 512, 2048)
                add_entry(layer, "shared_ffn", "up",
                          f"blk.{layer}.ffn_up_shexp.weight", 0, 512, 2048)
                add_entry(layer, "shared_ffn", "down",
                          f"blk.{layer}.ffn_down_shexp.weight", 0, 2048, 512)

        # Optional verification fixture for GEMM / shared_ffn ops: compute the
        # expected output on CPU from the exact bf16 weights.
        if args.smoke_op:
            import numpy as np

            def read_entry_f32(entry):
                rows, cols = entry["rows"], entry["cols"]
                wf.seek(entry["offset"])
                raw = wf.read(entry["byte_len"])
                if len(raw) != rows * cols * 2:
                    raise ValueError("smoke weight read failed")
                w_bf = np.frombuffer(raw, dtype="<u2").reshape(rows, cols)
                return (w_bf.astype(np.uint32) << 16).view(np.float32).astype(np.float32)

            rng = np.random.default_rng(args.smoke_seed)
            if args.smoke_op == "shared_ffn":
                layer_entries = {}
                for e in entries:
                    if e["layer"] == args.smoke_layer and e["op"] == "shared_ffn":
                        layer_entries[e["subop"]] = e
                if not all(k in layer_entries for k in ("gate", "up", "down")):
                    raise ValueError("shared_ffn smoke entries missing")
                e_gate = layer_entries["gate"]
                e_down = layer_entries["down"]
                cols = e_gate["cols"]
                a_f32 = rng.standard_normal((args.smoke_tokens, cols)).astype(np.float32) * 0.125
                au = a_f32.view(np.uint32)
                alsb = (au >> 16) & np.uint32(1)
                a_bf = ((au + np.uint32(0x7FFF) + alsb) >> 16).astype(np.uint16)
                a_f32_exact = (a_bf.astype(np.uint32) << 16).view(np.float32)
                gate = a_f32_exact @ read_entry_f32(e_gate).T
                up = a_f32_exact @ read_entry_f32(layer_entries["up"]).T
                mid = (gate / (1.0 + np.exp(-gate))) * up
                expected = mid @ read_entry_f32(e_down).T
                os.makedirs(os.path.dirname(os.path.abspath(args.smoke_prefix)), exist_ok=True)
                prefix = args.smoke_prefix
                with open(prefix + "_input_bf16.bin", "wb") as f:
                    f.write(a_bf.tobytes())
                with open(prefix + "_expected_f32.bin", "wb") as f:
                    f.write(expected.astype("<f4").tobytes())
                smoke_meta = {
                    "op": "shared_ffn",
                    "layer": args.smoke_layer,
                    "tokens": args.smoke_tokens,
                    "K": cols,
                    "N": e_down["rows"],
                    "input": prefix + "_input_bf16.bin",
                    "expected": prefix + "_expected_f32.bin",
                    "seed": args.smoke_seed,
                }
            else:
                target = None
                for e in entries:
                    if e["op"] == args.smoke_op and e["layer"] == args.smoke_layer:
                        target = e
                        break
                if target is None:
                    raise ValueError(f"smoke op {args.smoke_op} not found")
                rows, cols = target["rows"], target["cols"]
                w_f32 = read_entry_f32(target)
                a_f32 = rng.standard_normal((args.smoke_tokens, cols)).astype(np.float32) * 0.125
                au = a_f32.view(np.uint32)
                alsb = (au >> 16) & np.uint32(1)
                a_bf = ((au + np.uint32(0x7FFF) + alsb) >> 16).astype(np.uint16)
                a_f32_exact = (a_bf.astype(np.uint32) << 16).view(np.float32)
                expected = a_f32_exact @ w_f32.T
                prefix = args.smoke_prefix
                os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
                with open(prefix + "_input_bf16.bin", "wb") as f:
                    f.write(a_bf.tobytes())
                with open(prefix + "_expected_f32.bin", "wb") as f:
                    f.write(expected.astype("<f4").tobytes())
                smoke_meta = {
                    "op": args.smoke_op,
                    "layer": args.smoke_layer,
                    "subop": args.smoke_subop,
                    "tokens": args.smoke_tokens,
                    "K": cols,
                    "N": rows,
                    "input": prefix + "_input_bf16.bin",
                    "expected": prefix + "_expected_f32.bin",
                    "seed": args.smoke_seed,
                }

    os.replace(tmp_weights, args.weights_out)
    total = offset
    manifest = {
        "schema_version": 1,
        "num_layers": num_layers,
        "weights_file": os.path.basename(args.weights_out),
        "weights_byte_len": total,
        "weights_sha256": hasher.hexdigest(),
        "weight_layout": "row_major_nk",
        "split_config": {
            "gdn_z": widths["gdn_z"],
            "gdn_out_hi": widths["gdn_out_hi"],
            "qsa_q_hi": widths["qsa_q_hi"],
            "qsa_out_hi": widths["qsa_out_hi"],
            "shared_ffn": widths["shared_ffn"],
            "dtypes": {
                op: "bf16"
                for op, w in widths.items() if w > 0
            },
        },
        "entries": entries,
    }
    with open(args.manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {args.manifest_out}: {len(entries)} entries, "
          f"weights {total} bytes sha256={manifest['weights_sha256'][:16]}...")
    if smoke_meta:
        print("smoke:", json.dumps(smoke_meta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--manifest-out", required=True)
    ap.add_argument("--weights-out", required=True)
    ap.add_argument("--num-layers", type=int, default=40)
    ap.add_argument("--begin-layer", type=int, default=0)
    ap.add_argument("--end-layer", type=int, default=None)
    ap.add_argument("--gdn-z", type=int, default=0)
    ap.add_argument("--gdn-out", type=int, default=0)
    ap.add_argument("--qsa-q", type=int, default=0)
    ap.add_argument("--qsa-out", type=int, default=0)
    ap.add_argument("--shared-ffn", type=int, default=0)
    ap.add_argument("--smoke-op", default="")
    ap.add_argument("--smoke-subop", default="")
    ap.add_argument("--smoke-layer", type=int, default=0)
    ap.add_argument("--smoke-tokens", type=int, default=256)
    ap.add_argument("--smoke-seed", type=int, default=20261221)
    ap.add_argument("--smoke-prefix", default="smoke")
    args = ap.parse_args()
    if args.end_layer is None:
        args.end_layer = args.num_layers
    build_manifest(args.gguf, args)


if __name__ == "__main__":
    main()
