#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# Resolve a Python environment with the scientific/test stack (system python3 or uv)
if python3 -c "import pytest, numpy, scipy, matplotlib" >/dev/null 2>&1; then
    PY_RUN=(python3)
elif command -v uv >/dev/null 2>&1; then
    PY_RUN=(uv run --no-project --with pytest --with numpy --with scipy --with matplotlib python3)
else
    echo "ERROR: Python environment missing pytest/numpy/scipy/matplotlib and uv not found"
    exit 1
fi

echo "=== Gate 1: Pinned Dataset Integrity (READ-ONLY) ==="
"${PY_RUN[@]}" scripts/fetch_data.py --verify

echo "=== Gate 2: Build Raw ARM64+NEON Binary & Matched C Baselines ==="
PYTHONPATH=. "${PY_RUN[@]}" silicon/build_evt.py
mkdir -p build
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native -Wall -Wextra -Werror baselines/c/evt_c.c -lm -o build/evt_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/evt_c_simd.c -lm -o build/evt_c_simd
nm -u dist/evt_arm64
codesign -vvv dist/evt_arm64

echo "=== Gate 3: Binary Hygiene, Disassembly Safety & Leak Audit ==="
PYTHONPATH=. "${PY_RUN[@]}" -m pytest -q tests/test_binary_hygiene.py

echo "=== Gate 4: Strict FP64 Parity, ULP, Stress & Deterministic Exit-Code Suite ==="
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. "${PY_RUN[@]}" -m pytest -q tests/test_parity.py

echo "=== Gate 5: Linter & Local CI Hygiene Guard ==="
if command -v ruff >/dev/null 2>&1; then
    ruff check .
elif command -v uvx >/dev/null 2>&1; then
    uvx ruff check .
else
    echo "ERROR: ruff (or uvx ruff) is required for Gate 5 lint"
    exit 1
fi
if [ -d ".github/workflows" ]; then
    echo "ERROR: .github/workflows must not exist (CI Local rule)"
    exit 1
fi

echo "=== Gate 6: Benchmark JSON, Binary Receipt & Visual Consistency Check ==="
python3 - <<'PY'
import hashlib, json, pathlib, struct

b = json.loads(pathlib.Path("data/benchmark_results.json").read_text(encoding="utf-8"))
arm_bin = pathlib.Path("dist/evt_arm64")
actual_sha = hashlib.sha256(arm_bin.read_bytes()).hexdigest()
actual_sz = arm_bin.stat().st_size
assert b["binary"]["sha256"] == actual_sha, (
    f"benchmark_results.json binary sha256 mismatch: {b['binary']['sha256']} != {actual_sha}"
)
assert b["binary"]["total_bytes"] == actual_sz, (
    f"benchmark_results.json binary size mismatch: {b['binary']['total_bytes']} != {actual_sz}"
)
assert 0 < actual_sz <= 65536, f"Binary size exceeds 65,536 B: {actual_sz}"

png = pathlib.Path("assets/evt_benchmark.png")
assert png.exists() and png.stat().st_size > 20000, "Missing or tiny benchmark PNG"
raw_png = png.read_bytes()
assert raw_png[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic"
w, h = struct.unpack(">II", raw_png[16:24])
assert w >= 2000 and h >= 1000, f"Unexpected PNG dimensions: {w}x{h}"

hdr = pathlib.Path("assets/header.jpg")
assert hdr.exists() and hdr.stat().st_size > 20000, "Missing or tiny header JPG"

u = b["ulp_audit"]
assert u["ln_2d"]["max_ulp"] <= 3
assert u["log1p_2d"]["max_ulp"] <= 4
assert u["exp_2d"]["max_ulp"] <= 3

p = b["parity"]
assert p["danish_fixed_oracle_class"] == "A"
assert p["ff_fixed_oracle_class"] == "A"
assert p["arm64_vs_neon_c_oos_class"] == "A"
assert p["arm64_vs_scalar_c_oos_class"] == "A"
assert p["backtest_lr_acerbi_vs_python_class"] in ("A", "B")

print(
    f"  OK binary={actual_sz:,} B sha256={actual_sha[:12]}... | {png.name} ({w}x{h}, {png.stat().st_size:,} B) | "
    f"ULP(ln={u['ln_2d']['max_ulp']}, log1p={u['log1p_2d']['max_ulp']}, exp={u['exp_2d']['max_ulp']}) | "
    f"Oracle={p['danish_fixed_oracle_class']}/{p['ff_fixed_oracle_class']} "
    f"OOS={p['arm64_vs_neon_c_oos_class']}/{p['arm64_vs_scalar_c_oos_class']} "
    f"BT={p['backtest_lr_acerbi_vs_python_class']}"
)
PY

echo "=== ALL 6 GATES PASSED ==="
