import os
import re
import subprocess
import sys

ROOT = r"C:\src\hrx-system-worktrees\win32-compat"
BUILD = os.path.join(ROOT, "build", "cmake")
SMOKE = os.environ.get("SMOKE_DIR", r"C:\Users\ai\models\npu_smoke")


def parse_ninja():
    with open(os.path.join(BUILD, "build.ninja"), encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    edges = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("build "):
            vars_ = {}
            j = i + 1
            while j < len(lines) and lines[j].startswith("  "):
                m = re.match(r"\s+([A-Z_]+) = (.*)$", lines[j])
                if m:
                    vars_[m.group(1)] = m.group(2)
                j += 1
            edges.append((lines[i], vars_))
            i = j
        else:
            i += 1
    return edges


edges = parse_ninja()


def find_edge(pred):
    for line, vars_ in edges:
        if pred(line):
            return line, vars_
    return None, None


cv_line, cv = find_edge(
    lambda l: "loom_runtime_npu_xdna_offload.dir" in l and "xdna_offload.cc.obj" in l
)
lv_line, lv = find_edge(
    lambda l: l.startswith("build ") and r"loom-serve.exe" in l
)
if cv is None or lv is None:
    print("failed to locate ninja edges", cv is not None, lv is not None)
    sys.exit(1)

compile_cmd = (
    ["cl.exe", "/nologo", "/c", os.path.join(SMOKE, "native_smoke.cc"),
     "/Fo" + os.path.join(SMOKE, "native_smoke.obj")]
    + cv.get("DEFINES", "").split()
    + cv.get("INCLUDES", "").split()
    + cv.get("FLAGS", "").split()
)
print("compiling smoke test...")
r = subprocess.run(compile_cmd, cwd=BUILD, capture_output=True, text=True)
print("cl rc=", r.returncode)
if r.returncode != 0:
    print(r.stdout[-3000:])
    print(r.stderr[-3000:])
    sys.exit(1)

libs = lv.get("LINK_LIBRARIES", "").split()
filtered = []
for tok in libs:
    low = tok.lower()
    if "loom_tools_loom-serve_loom-serve.dir" in low:
        continue
    if "loom-serve-main" in low or "loom-serve_main" in low:
        continue
    filtered.append(tok)

xdna_src = os.environ.get("SMOKE_XDNA_SRC", "").strip()
if xdna_src:
    xdna_obj = os.path.join(SMOKE, "xdna_offload_override.obj")
    compile_x = (
        ["cl.exe", "/nologo", "/c", xdna_src, "/Fo" + xdna_obj]
        + cv.get("DEFINES", "").split()
        + cv.get("INCLUDES", "").split()
        + cv.get("FLAGS", "").split()
    )
    print("compiling xdna override:", xdna_src)
    rx = subprocess.run(compile_x, cwd=BUILD, capture_output=True, text=True)
    print("cl xdna rc=", rx.returncode)
    if rx.returncode != 0:
        print(rx.stdout[-4000:])
        print(rx.stderr[-4000:])
        sys.exit(1)
    replaced = []
    did_replace = False
    for tok in filtered:
        low = tok.strip().strip('"').lower()
        if low.endswith("loom_runtime_npu_xdna_offload.lib") or (
            "xdna_offload" in low and low.endswith(".obj")
        ):
            if not did_replace:
                replaced.append(xdna_obj)
                did_replace = True
        else:
            if "xdna_offload" in low:
                print("  link token (not replaced):", tok)
            replaced.append(tok)
    if not did_replace:
        print("ERROR: no xdna_offload lib/object token found in LINK_LIBRARIES")
        sys.exit(1)
    filtered = replaced
print("libs total=", len(libs), "filtered=", len(filtered))
for tok in libs:
    low = tok.lower()
    if ("loom-serve" in low or "main" in low) and tok in filtered:
        print("  kept suspicious:", tok)
rsp = os.path.join(SMOKE, "link.rsp")
with open(rsp, "w", encoding="utf-8") as f:
    f.write("/nologo\n")
    f.write("/OUT:" + os.path.join(SMOKE, "native_smoke.exe") + "\n")
    f.write(os.path.join(SMOKE, "native_smoke.obj") + "\n")
    f.write(lv.get("LINK_FLAGS", "") + "\n")
    for tok in filtered:
        f.write(tok + "\n")

link_cmd = ["link.exe", "@" + rsp]
print("linking smoke test...")
r = subprocess.run(link_cmd, cwd=BUILD, capture_output=True, text=True)
print("link rc=", r.returncode)
if r.returncode != 0:
    print(r.stdout[-4000:])
    print(r.stderr[-4000:])
    sys.exit(1)
print("built", os.path.join(SMOKE, "native_smoke.exe"))
