"""Binary hygiene, disassembly safety, manifest integrity, and leak audit tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_PATH = REPO_ROOT / "dist" / "evt_arm64"


def test_binary_size_and_macho_hygiene() -> None:
    assert BIN_PATH.exists(), "dist/evt_arm64 missing"
    size = BIN_PATH.stat().st_size
    assert 0 < size <= 65536, f"Binary size {size} exceeds 65,536 B cap"

    # Zero undefined libc/libm symbols
    nm = subprocess.run(["nm", "-u", str(BIN_PATH)], capture_output=True, text=True, timeout=10)
    assert nm.returncode == 0 and nm.stdout.strip() == "", f"Undefined symbols found: {nm.stdout!r}"

    # Valid inline SHA-256 Mach-O code signature
    cs = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], capture_output=True, text=True, timeout=10)
    assert cs.returncode == 0, f"codesign verification failed: {cs.stderr}"


def test_disassembly_neon_and_safety_guards() -> None:
    otool = subprocess.run(
        ["otool", "-tvj", str(BIN_PATH)], capture_output=True, text=True, check=True, timeout=10
    )
    lines = otool.stdout.splitlines()

    # Genuine 128-bit NEON FP64 vector opcodes
    neon_lines = [ln for ln in lines if ".2d" in ln]
    assert len(neon_lines) >= 100, f"Expected >= 100 NEON .2d opcodes, got {len(neon_lines)}"

    # Forbidden NaN-swallowing or unordered FP convergence instructions
    forbidden = re.compile(r"\b(fmaxnm|fminnm|b\.lt|b\.le)\b")
    bad_fp = [ln for ln in lines if forbidden.search(ln)]
    assert not bad_fp, "Forbidden FP instructions found:\n" + "\n".join(bad_fp[:10])

    # Comprehensive Reg-31 / SP / XZR / WZR / WSP misuse scan across entire disassembly:
    # 1. Explicit xzr/wzr/wsp anywhere in disassembly is banned (use movz rd, #0 for zeroing).
    # 2. SP may ONLY appear in canonical stack-frame/load/store/addressing instructions.
    zreg_bad = re.compile(r"\b(xzr|wzr|wsp)\b")
    sp_tok = re.compile(r"\bsp\b")
    valid_sp = re.compile(
        r"\b(sub\s+sp,\s*sp,\s*#|"
        r"add\s+sp,\s*sp,\s*#|"
        r"add\s+x\d+,\s*sp,\s*#|"
        r"(stp|ldp|str|ldr|strb|ldrb|stur|ldur)\s+[^\[]+\[sp(\s*,\s*#-?0x[0-9a-f]+|\s*,\s*#-?\d+)?\]!?)"
    )
    bad_r31: list[str] = []
    for ln in lines:
        if zreg_bad.search(ln):
            bad_r31.append(ln)
        elif sp_tok.search(ln) and not valid_sp.search(ln):
            bad_r31.append(ln)
    assert not bad_r31, "Reg-31 / SP / XZR / WZR / WSP hazards found:\n" + "\n".join(bad_r31[:10])

    # Apple platform register x18 / w18 MUST never be touched
    x18_bad = re.compile(r"\b[xw]18\b")
    bad_x18 = [ln for ln in lines if x18_bad.search(ln)]
    assert not bad_x18, "Reserved platform register x18/w18 used:\n" + "\n".join(bad_x18[:10])

    # Verify hardware timer instructions present
    assert any("CNTVCT_EL0" in ln for ln in lines), "CNTVCT_EL0 timer read missing"
    assert any("CNTFRQ_EL0" in ln for ln in lines), "CNTFRQ_EL0 frequency read missing"

    # Verify TOCTOU-safe output open (0x201 = O_WRONLY|O_CREAT, NEVER 0x601 = O_TRUNC) + ftruncate (201 = 0xc9)
    dis_text = "\n".join(lines)
    assert "#0x601" not in dis_text, "Unsafe O_TRUNC (0x601) found in binary!"
    assert "#0x201" in dis_text, "Expected O_WRONLY|O_CREAT (0x201) in _write_file"
    assert "#0xc9" in dis_text, "Expected SYS_ftruncate (201 = 0xc9) in _write_file"
    # Verify SYS_mmap (197 = 0xc5) -> EXIT_MMAP_FAIL (6) error path is emitted
    assert "#0xc5" in dis_text and "mov\tx0, #0x6" in dis_text, "SYS_mmap -> exit(6) error guard missing"


def test_manifest_pinned_hashes_readonly() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    assert len(files) >= 6, f"Expected >= 6 pinned files, got {len(files)}"
    for req in (
        "data/danish_raw.csv",
        "data/danish_fire.csv",
        "data/danish_fire.bin",
        "data/F-F_Research_Data_Factors_daily_CSV.zip",
        "data/ff_mktrf_daily_1926_2026.csv",
        "data/ff_mktrf_daily.bin",
    ):
        assert req in files, f"Missing required manifest entry: {req}"
    for rel, meta in files.items():
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing pinned file: {rel}"
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        actual_bytes = p.stat().st_size
        assert actual_sha == meta["sha256"] and actual_bytes == meta["bytes"], (
            f"Hash/size mismatch for {rel}: expected {meta['sha256']} ({meta['bytes']} B), "
            f"got {actual_sha} ({actual_bytes} B)"
        )


def test_zero_workflows_and_zero_personal_leaks() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    assert not wf_dir.exists(), ".github/workflows must not exist (CI Local rule)"

    leak_re = re.compile(
        r"/" + r"Users/[A-Za-z0-9_.-]+|"
        + r"/" + r"Volumes/[A-Za-z0-9_.-]+|"
        + r"@gmail\.com|"
        + r"\b(" + r"dulal" + r"m[45]|" + r"mac" + r"mini|" + r"agent" + r"box[23]?)\b|"
        + r"dot" + r"files"
    )
    exts = {".py", ".c", ".h", ".md", ".toml", ".json", ".sh"}
    leaks: list[str] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in exts:
            continue
        if any(part in {".git", "build", "__pycache__", ".pytest_cache", ".venv"} for part in p.parts):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), 1):
            if leak_re.search(line):
                leaks.append(f"{p.relative_to(REPO_ROOT)}:{idx}: {line.strip()[:120]}")
    assert not leaks, "Personal path, machine name, or Gmail leaks found:\n" + "\n".join(leaks)

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "deluair@users.noreply.github.com" in pyproject
