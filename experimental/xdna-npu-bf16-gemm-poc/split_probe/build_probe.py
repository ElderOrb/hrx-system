import os
import re
import subprocess
import sys

ROOT = r"C:\src\hrx-system-worktrees\win32-compat"
BUILD = os.path.join(ROOT, "build", "cmake")
DIR = os.environ.get("PROBE_DIR", r"C:\Users\ai\models\npu_split_probe")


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

src = os.path.join(DIR, "npu_split_probe.cc")
obj = os.path.join(DIR, "npu_split_probe.obj")
exe = os.path.join(DIR, "npu_split_probe.exe")
compile_cmd = (
    ["cl.exe", "/nologo", "/c", src, "/Fo" + obj]
    + cv.get("DEFINES", "").split()
    + cv.get("INCLUDES", "").split()
    + ["/I" + os.path.join(ROOT, "loom", "binding", "c", "include")]
    + cv.get("FLAGS", "").split()
)
print("compiling probe...")
r = subprocess.run(compile_cmd, cwd=BUILD, capture_output=True, text=True)
print("cl rc=", r.returncode)
if r.returncode != 0:
    print(r.stdout[-5000:])
    print(r.stderr[-5000:])
    sys.exit(1)

libs = lv.get("LINK_LIBRARIES", "").split()
filtered = []
for tok in libs:
    low = tok.strip().strip('"').lower()
    if "loom_tools_loom-serve_loom-serve.dir" in low:
        continue
    if "loom-serve-main" in low or "loom-serve_main" in low:
        continue
    filtered.append(tok)
print("libs total=", len(libs), "filtered=", len(filtered))
rsp = os.path.join(DIR, "probe_link.rsp")
with open(rsp, "w", encoding="utf-8") as f:
    f.write("/nologo\n")
    f.write("/OUT:" + exe + "\n")
    f.write(obj + "\n")
    f.write(lv.get("LINK_FLAGS", "") + "\n")
    for tok in filtered:
        f.write(tok + "\n")
print("linking probe...")
r = subprocess.run(["link.exe", "@" + rsp], cwd=BUILD, capture_output=True, text=True)
print("link rc=", r.returncode)
if r.returncode != 0:
    print(r.stdout[-5000:])
    print(r.stderr[-5000:])
    sys.exit(1)
print("built", exe)
