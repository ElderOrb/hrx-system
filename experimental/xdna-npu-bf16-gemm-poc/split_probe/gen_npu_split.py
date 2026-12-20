import re

SRC = r"C:\Users\ai\AppData\Local\Temp\opencode\crown-program2"


def read(name):
    with open(SRC + "\\" + name, encoding="utf-8", errors="replace") as f:
        return f.read().replace("\r\n", "\n")


epoch = read("epoch.loom")
ple = read("ple_epoch.loom")
verify = read("verify.loom")
routing = read("dispatch\\routing.loom")

def strip_top_defs(text):
    lines = text.split("\n")
    out = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if re.match(r"^(command|kernel|func|template)\.def\b", s):
            depth = 0
            started = False
            while i < len(lines):
                ln = lines[i]
                # Strip // comments before brace counting.
                code = ln.split("//", 1)[0]
                depth += code.count("{")
                if "{" in code:
                    started = True
                depth -= code.count("}")
                i += 1
                if started and depth <= 0:
                    break
                if not started and "{" not in code and i < len(lines):
                    # Declaration-like line without body; skip it alone.
                    break
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


# Extract epoch header (all decls before the body_range definition), strip duplicate defs.
marker = "command.def public @flash_next_body_range("
start = epoch.index(marker)
header = strip_top_defs(epoch[:start])

# Extract body_range command definition with brace matching.
i = epoch.index("{", start)
depth = 0
end = None
for j in range(i, len(epoch)):
    if epoch[j] == "{":
        depth += 1
    elif epoch[j] == "}":
        depth -= 1
        if depth == 0:
            end = j + 1
            break
body = epoch[start:end]
assert end is not None


def replace_once(text, old, new):
    assert old in text, "missing pattern: " + old[:80]
    return text.replace(old, new, 1)


# Add bridge binding to the body range command.
body = body.replace(
    "command.def public @flash_next_body_range(",
    "command.def public @flash_next_npu_body_range(",
    1,
)
old_sig = (
    "launch(%parameters: buffer, %residual: buffer, %epoch: buffer, "
    "%rows: buffer, %state: buffer, %input_tokens: buffer, %capture: buffer) {"
)
new_sig = (
    "launch(%parameters: buffer, %residual: buffer, %epoch: buffer, "
    "%rows: buffer, %state: buffer, %input_tokens: buffer, %capture: buffer, "
    "%npu_bridge: buffer) {"
)
body = replace_once(body, old_sig, new_sig)

# Insert slot offset constants after the opening of the body.
open_body = (
    "%npu_bridge: buffer) {\n"
)
body = replace_once(
    body,
    open_body,
    open_body
    + "  %npu_slot_stride = index.constant 64 : offset\n"
    + "  %npu_sync5_delta = index.constant 40 : offset\n"
    + "  %npu_sync6_delta = index.constant 48 : offset\n",
)

# Route command -> NPU route-only + copy input + FFN_IN_READY sentinel.
old_route = (
    "      command.launch @flash_next_route_cnt[%workload_count, %layer]"
    "(%parameters, %epoch, %ffn_mixed, %ids, %weights, %shared_gate, "
    "%shared_hidden, %shared, %route_cnt) : [index, index](buffer, buffer, "
    "buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
)
new_route = (
    "      kernel.launch @npu_copy_ffn_in_to_bridge[%workload_count]"
    "(%ffn_mixed, %npu_bridge) : [index](buffer, buffer)\n"
    "      %npu_layer_bytes = index.scale %layer, %npu_slot_stride : index, offset -> offset\n"
    "      %npu_sync5_off = index.add %npu_layer_bytes, %npu_sync5_delta : offset\n"
    "      %npu_slot5 = buffer.view %npu_bridge[%npu_sync5_off] : buffer -> view<1xi64>\n"
    "      command.timestamp %npu_slot5 : view<1xi64>\n"
    "      command.launch @flash_next_npu_route_only[%workload_count, %layer]"
    "(%parameters, %epoch, %ffn_mixed, %ids, %weights, %shared_gate) : "
    "[index, index](buffer, buffer, buffer, buffer, buffer, buffer)"
)
body = replace_once(body, old_route, new_route)

# After routed experts, emit SHARED_OUT_JOIN sentinel and copy NPU shared out.
old_experts = (
    "        command.launch @flash_next_experts_routed_wide"
    "[%workload_count, %layer](%parameters, %epoch, %ffn_mixed, %ids, "
    "%shared_hidden, %shared, %routed_down) : [index, index](buffer, buffer, "
    "buffer, buffer, buffer, buffer, buffer)"
)
new_experts = (
    old_experts
    + "\n"
    + "        %npu_sync6_off = index.add %npu_layer_bytes, %npu_sync6_delta : offset\n"
    + "        %npu_slot6 = buffer.view %npu_bridge[%npu_sync6_off] : buffer -> view<1xi64>\n"
    + "        command.timestamp %npu_slot6 : view<1xi64>\n"
    + "        kernel.launch @npu_copy_shared_out_from_bridge[%workload_count]"
    "(%npu_bridge, %shared) : [index](buffer, buffer)"
)
body = replace_once(body, old_experts, new_experts)

# Declarations needed by copied body + routing + our helpers.
extra_decls = """
command.decl @flash_next_body_range(%outputs_only: i1, %begin: index, %end: index, %stream: i1) launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %rows: buffer, %state: buffer, %input_tokens: buffer, %capture: buffer)
kernel.decl @qwen38_accept_spans() launch(%mixed_inputs: index, %width: index, %token_capacity: index, %packet_capacity: index, %compact_capture: i1, %epoch: buffer, %inputs: buffer, %predictions: buffer, %committed: buffer, %replay: buffer, %results: buffer)
kernel.decl @flash_next_update_presence_verify(%span_count: index) launch(%epoch: buffer, %rows: buffer, %state: buffer, %results: buffer)
command.decl @route_project(%workload_count: index) launch(%span_arg: buffer, %input_arg: buffer, %route_weight_arg: buffer, %shared_weight_arg: buffer, %logits_arg: buffer, %gate_arg: buffer)
kernel.decl @route_top10(%active_rows: index) launch(%span_arg: buffer, %logits_arg: buffer, %ids_arg: buffer, %weights_arg: buffer)
"""

route_only = """
command.def @flash_next_npu_route_only(%workload_count: index, %layer: index) launch(%parameters: buffer, %span: buffer, %input: buffer, %ids: buffer, %weights: buffer, %shared_gate: buffer) {
  %tokens = config.get @flash_next.token_count : index
  %row_bytes = index.constant 1024 : offset
  %bytes = index.scale %tokens, %row_bytes : index, offset -> offset
  %logits = buffer.alloca<global> align(256) %bytes : buffer
  %route_weight = command.parameter %parameters, "blk.{}.ffn_gate_inp.weight"[%layer] : view<256x2048xf32>
  %shared_weight = command.parameter %parameters, "blk.{}.ffn_gate_inp_shexp.weight"[%layer] : view<2048xf32>
  %shared_gate_weight = command.parameter %parameters, "blk.{}.ffn_gate_shexp.weight"[%layer] : view<512x64x34xi8>
  %shared_up_weight = command.parameter %parameters, "blk.{}.ffn_up_shexp.weight"[%layer] : view<512x64x34xi8>
  %shared_down_weight = command.parameter %parameters, "blk.{}.ffn_down_shexp.weight"[%layer] : view<2048x16x34xi8>
  command.launch @route_project[%workload_count](%span, %input, %route_weight, %shared_weight, %logits, %shared_gate) : [index](buffer, buffer, view<256x2048xf32>, view<2048xf32>, buffer, buffer)
  kernel.launch @route_top10[%workload_count](%span, %logits, %ids, %weights) : [index](buffer, buffer, buffer, buffer)
  kernel.launch @npu_keep_shared_weights(%shared_gate_weight, %shared_up_weight, %shared_down_weight) : (view<512x64x34xi8>, view<512x64x34xi8>, view<2048x16x34xi8>)
  command.return
}
"""

helpers = """
kernel.def @npu_keep_shared_weights() {
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
} launch(%gate: view<512x64x34xi8>, %up: view<512x64x34xi8>, %down: view<2048x16x34xi8>) {
  kernel.return
}

kernel.def @npu_copy_ffn_in_to_bridge(%active_rows: index) {
  %rows = index.assume %active_rows [range(%active_rows, 1, 32768)] : index
  %c1 = index.constant 1 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index
} launch(%source: buffer, %bridge: buffer) {
  %tokens = config.get @flash_next.token_count : index
  %row_raw = kernel.workgroup.id<x> : index
  %row = index.assume %row_raw [range(%row_raw, 0, 32767), lt(%row_raw, %tokens)] : index
  %lane_raw = kernel.workitem.id<x> : index
  %lane = index.assume %lane_raw [range(%lane_raw, 0, 255)] : index
  %z_idx = index.constant 0 : index
  %c0 = index.constant 0 : offset
  %c4096 = index.constant 4096 : offset
  %c32768 = index.constant 32768 : offset
  %tok_off = index.scale %tokens, %c32768 : index, offset -> offset
  %bridge_off = index.add %c4096, %tok_off : offset
  %src = buffer.view %source[%c0] : buffer -> view<[%tokens]x256x8xbf16>
  %dst = buffer.view %bridge[%bridge_off] : buffer -> view<[%tokens]x256x8xbf16>
  %v = vector.load %src[%row, %lane, %z_idx] : view<[%tokens]x256x8xbf16> -> vector<8xbf16>
  vector.store %v, %dst[%row, %lane, %z_idx] : vector<8xbf16>, view<[%tokens]x256x8xbf16>
  kernel.return
}

kernel.def @npu_copy_shared_out_from_bridge(%active_rows: index) {
  %rows = index.assume %active_rows [range(%active_rows, 1, 32768)] : index
  %c1 = index.constant 1 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index
} launch(%bridge: buffer, %destination: buffer) {
  %tokens = config.get @flash_next.token_count : index
  %row_raw = kernel.workgroup.id<x> : index
  %row = index.assume %row_raw [range(%row_raw, 0, 32767), lt(%row_raw, %tokens)] : index
  %lane_raw = kernel.workitem.id<x> : index
  %lane = index.assume %lane_raw [range(%lane_raw, 0, 255)] : index
  %z_idx = index.constant 0 : index
  %c0 = index.constant 0 : offset
  %c4096 = index.constant 4096 : offset
  %c36864 = index.constant 36864 : offset
  %tok_off = index.scale %tokens, %c36864 : index, offset -> offset
  %bridge_off = index.add %c4096, %tok_off : offset
  %src = buffer.view %bridge[%bridge_off] : buffer -> view<[%tokens]x256x8xbf16>
  %dst = buffer.view %destination[%c0] : buffer -> view<[%tokens]x256x8xbf16>
  %v = vector.load %src[%row, %lane, %z_idx] : view<[%tokens]x256x8xbf16> -> vector<8xbf16>
  vector.store %v, %dst[%row, %lane, %z_idx] : vector<8xbf16>, view<[%tokens]x256x8xbf16>
  kernel.return
}
"""

roots = """
command.def public @flash_next_npu_prefill_prefix() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %rows: buffer, %state: buffer, %tokens: buffer, %outputs: buffer, %npu_bridge: buffer) {
  %begin = index.constant 0 : index
  %end = index.constant 1 : index
  %stream = scalar.constant true : i1
  %outputs_only = scalar.constant true : i1
  command.launch @flash_next_npu_body_range[%outputs_only, %begin, %end, %stream](%parameters, %residual, %epoch, %rows, %state, %tokens, %residual, %npu_bridge) : [i1, index, index, i1](buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  command.return
}

command.def public @flash_next_npu_prefill_suffix() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %rows: buffer, %state: buffer, %input_tokens: buffer, %committed: buffer, %results: buffer, %npu_bridge: buffer) {
  %mixed_inputs = config.get @runner.qwen38.mixed_inputs : index
  %tokens = config.get @flash_next.token_count : index
  %c1_width = index.constant 1 : index
  %word_bytes = index.constant 4 : offset
  %prediction_bytes = index.scale %tokens, %word_bytes : index, offset -> offset
  %packet_capacity = config.get @qwen38.packet_capacity : index
  %header_bytes = index.constant 12 : offset
  %descriptor_stride = index.constant 24 : offset
  %descriptor_bytes = index.scale %packet_capacity, %descriptor_stride : index, offset -> offset
  %replay_bytes = index.add %header_bytes, %descriptor_bytes : offset
  %predictions = buffer.alloca<global> align(256) %prediction_bytes : buffer
  %replay = buffer.alloca<global> align(256) %replay_bytes : buffer
  %outputs_only = scalar.constant false : i1
  %stream = scalar.constant true : i1
  %split = index.constant 1 : index
  %end = index.constant 40 : index
  command.launch @flash_next_npu_body_range[%outputs_only, %split, %end, %stream](%parameters, %residual, %epoch, %rows, %state, %input_tokens, %residual, %npu_bridge) : [i1, index, index, i1](buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  command.launch @flash_next_output_head(%parameters, %epoch, %rows, %state, %input_tokens, %residual, %predictions) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  %no_compact = scalar.constant false : i1
  kernel.launch @qwen38_accept_spans(%mixed_inputs, %c1_width, %tokens, %packet_capacity, %no_compact, %epoch, %input_tokens, %predictions, %committed, %replay, %results) : (index, index, index, index, i1, buffer, buffer, buffer, buffer, buffer, buffer)
  %pp_spans = func.call readonly @flash_next_span_count(%epoch) : (buffer) -> (index)
  kernel.launch @flash_next_update_presence_verify[%pp_spans](%epoch, %rows, %state, %results) : [index](buffer, buffer, buffer, buffer)
  command.return
}
"""

# Verify decls needed by suffix root exist in header (they are in epoch header).
out = (
    "// Own wide-prefill split roots (shared_ffn offload first).\n\n"
    + header
    + extra_decls
    + route_only
    + helpers
    + "\n"
    + body
    + "\n"
    + roots
)
path = r"D:\Projects.local\.fun\localllm-setup\work\experiments\hrx-loom-qwen4\npu-poc\split_probe\npu_split.loom"
with open(path, "w", encoding="utf-8", newline="\n") as f:
    f.write(out)
print("wrote", path, len(out), "bytes")
