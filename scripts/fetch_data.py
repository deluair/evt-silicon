#!/usr/bin/env python3
"""Fetch, build, and strictly verify pinned real-world EVT benchmark datasets.

Primary Sources (zero synthetic / mock data):
  1. Danish Fire Insurance Losses (2,167 claims, 1980-1990, millions DKK, 1985 prices):
     https://vincentarelbundock.github.io/Rdatasets/csv/evir/danish.csv
     Canonical McNeil (1997) & Embrechts-Kluppelberg-Mikosch (1997) EVT benchmark.
  2. Kenneth R. French Daily US Market Excess Return Factor (Mkt-RF, 1926-2026):
     https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip
     Left-tail daily market loss series L_t = -(Mkt - RF)_t in decimal units.

Default mode is strictly READ-ONLY `--verify`, failing closed on missing, empty, or
mismatched SHA-256 entries in `data/manifest.json`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silicon.protocol import (  # noqa: E402
    FLAG_DECLUSTER,
    FLAG_PROFILE_CI,
    FLAG_ROLLING,
    pack_input,
)

DATA_DIR = REPO_ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"

DANISH_URL = "https://vincentarelbundock.github.io/Rdatasets/csv/evir/danish.csv"
FF_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"

REQUIRED_FILES = (
    "data/danish_raw.csv",
    "data/danish_fire.csv",
    "data/danish_fire.bin",
    "data/F-F_Research_Data_Factors_daily_CSV.zip",
    "data/ff_mktrf_daily_1926_2026.csv",
    "data/ff_mktrf_daily.bin",
)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest() -> None:
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"ERROR: Missing pinned manifest: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise SystemExit("ERROR: Empty or invalid 'files' map in data/manifest.json")
    for req in REQUIRED_FILES:
        if req not in files:
            raise SystemExit(f"ERROR: Required pinned file missing from manifest: {req}")
    for rel, meta in files.items():
        p = REPO_ROOT / rel
        if not p.exists():
            raise SystemExit(f"ERROR: Missing pinned file on disk: {rel}")
        actual_sha = sha256_file(p)
        actual_bytes = p.stat().st_size
        if actual_sha != meta["sha256"] or actual_bytes != meta["bytes"]:
            raise SystemExit(
                f"ERROR: Checksum/size mismatch for {rel}: "
                f"expected {meta['sha256']} ({meta['bytes']} B), "
                f"got {actual_sha} ({actual_bytes} B)"
            )
    print(f"OK: Verified {len(files)} pinned dataset files in {MANIFEST_PATH.relative_to(REPO_ROOT)}")


def build_datasets(download: bool, update_pin: bool) -> None:
    """Build (and optionally download) datasets in an isolated staging dir FIRST.

    When `data/manifest.json` already exists and `--update-pin` is NOT passed, hashes are
    checked against the existing pin BEFORE moving anything into `data/` so pinned files
    are never overwritten on a mismatch.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    danish_raw_dst = DATA_DIR / "danish_raw.csv"
    ff_zip_dst = DATA_DIR / "F-F_Research_Data_Factors_daily_CSV.zip"

    with tempfile.TemporaryDirectory() as td:
        stage = pathlib.Path(td)
        danish_raw = stage / "danish_raw.csv"
        ff_zip = stage / "F-F_Research_Data_Factors_daily_CSV.zip"

        if download or not danish_raw_dst.exists():
            print(f"Downloading {DANISH_URL} ...")
            urllib.request.urlretrieve(DANISH_URL, danish_raw)
        else:
            shutil.copy2(danish_raw_dst, danish_raw)

        if download or not ff_zip_dst.exists():
            print(f"Downloading {FF_URL} ...")
            urllib.request.urlretrieve(FF_URL, ff_zip)
        else:
            shutil.copy2(ff_zip_dst, ff_zip)

        # 1. Parse Danish Fire Insurance Losses (2,167 claims)
        danish_vals: list[float] = []
        with danish_raw.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                val = float(row["dat"])
                if not np.isfinite(val) or val <= 0.0:
                    raise ValueError(f"Invalid Danish Fire value: {val}")
                danish_vals.append(val)
        danish_arr = np.array(danish_vals, dtype=np.float64)
        assert len(danish_arr) == 2167, f"Expected 2,167 Danish claims, got {len(danish_arr)}"

        danish_csv = stage / "danish_fire.csv"
        with danish_csv.open("w", encoding="utf-8", newline="\n") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["claim_id", "loss_mdkk"])
            for i, v in enumerate(danish_vals, 1):
                w.writerow([i, f"{v:.15g}"])

        thresh_q_50 = np.linspace(0.80, 0.98, 50, dtype=np.float64)
        danish_bin_bytes = pack_input(
            danish_arr,
            u_main=10.0,  # Canonical McNeil (1997) threshold (N_u = 109)
            thresh_q=thresh_q_50,
            flags=FLAG_DECLUSTER | FLAG_PROFILE_CI,
            roll_win=0,
            roll_k_exc=0,
            decluster_run=5,
            alpha1=0.99,
            alpha2=0.995,
            eval_xi=0.5,
            eval_beta=7.0,
        )
        danish_bin = stage / "danish_fire.bin"
        danish_bin.write_bytes(danish_bin_bytes)

        # 2. Parse Kenneth French Daily Mkt-RF (1926-2026)
        with zipfile.ZipFile(ff_zip, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if len(csv_names) != 1:
                raise ValueError(f"Expected 1 CSV in ZIP, found {csv_names}")
            raw_text = zf.read(csv_names[0]).decode("utf-8", errors="replace")

        dates: list[str] = []
        mktrf_dec: list[float] = []
        missing_cnt = 0
        for line in raw_text.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and len(parts[0]) == 8 and parts[0].isdigit():
                val_pct = float(parts[1])
                if val_pct <= -99.0:
                    missing_cnt += 1
                    continue
                dates.append(parts[0])
                mktrf_dec.append(val_pct / 100.0)

        losses = -np.array(mktrf_dec, dtype=np.float64)
        assert len(losses) >= 25000, f"Unexpectedly short Ken French series: {len(losses)}"

        ff_csv = stage / "ff_mktrf_daily_1926_2026.csv"
        with ff_csv.open("w", encoding="utf-8", newline="\n") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["date", "mkt_rf_dec", "loss_dec"])
            for d, r, loss in zip(dates, mktrf_dec, losses):
                w.writerow([d, f"{r:.8f}", f"{loss:.8f}"])

        sorted_losses = np.sort(losses)
        u_ff_p90 = float(sorted_losses[int(0.90 * (len(losses) - 1))])

        ff_bin_bytes = pack_input(
            losses,
            u_main=u_ff_p90,
            thresh_q=thresh_q_50,
            flags=FLAG_ROLLING | FLAG_DECLUSTER | FLAG_PROFILE_CI,
            roll_win=1000,
            roll_k_exc=100,
            decluster_run=5,
            alpha1=0.99,
            alpha2=0.995,
            eval_xi=0.2,
            eval_beta=0.0075,
        )
        ff_bin = stage / "ff_mktrf_daily.bin"
        ff_bin.write_bytes(ff_bin_bytes)

        # Compute hashes in staging BEFORE touching pinned files in data/
        staged_map = {
            "data/danish_raw.csv": danish_raw,
            "data/danish_fire.csv": danish_csv,
            "data/danish_fire.bin": danish_bin,
            "data/F-F_Research_Data_Factors_daily_CSV.zip": ff_zip,
            "data/ff_mktrf_daily_1926_2026.csv": ff_csv,
            "data/ff_mktrf_daily.bin": ff_bin,
        }
        new_files: dict[str, dict[str, object]] = {
            rel: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for rel, p in staged_map.items()
        }

        if MANIFEST_PATH.exists() and not update_pin:
            old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("files", {})
            if old != new_files:
                raise SystemExit(
                    "ERROR: Staged dataset hashes differ from pinned data/manifest.json; "
                    "pinned files on disk were NOT modified. Pass --update-pin explicitly to update pins."
                )
            for rel, src in staged_map.items():
                shutil.copy2(src, REPO_ROOT / rel)
            print("OK: Rebuilt datasets match existing pinned data/manifest.json.")
            return

        for rel, src in staged_map.items():
            shutil.copy2(src, REPO_ROOT / rel)

        manifest = {
            "schema_version": 1,
            "datasets": {
                "danish_fire": {
                    "source_url": DANISH_URL,
                    "description": "Danish Fire Insurance Claims (1980-1990, millions DKK, 1985 prices; McNeil 1997)",
                    "n_obs": int(len(danish_arr)),
                    "u_main": 10.0,
                    "n_exc_main": int(np.sum(danish_arr > 10.0)),
                    "min_loss": float(danish_arr.min()),
                    "max_loss": float(danish_arr.max()),
                },
                "ff_mktrf_daily": {
                    "source_url": FF_URL,
                    "description": "Kenneth R. French Daily US Market Excess Return Factor (Mkt-RF); Loss = -(Mkt-RF) in decimal",
                    "n_obs": int(len(losses)),
                    "start_date": dates[0],
                    "end_date": dates[-1],
                    "missing_excluded": int(missing_cnt),
                    "u_main_p90": u_ff_p90,
                    "n_exc_main": int(np.sum(losses > u_ff_p90)),
                    "roll_win": 1000,
                    "roll_k_exc": 100,
                    "n_oos": int(len(losses) - 1000),
                    "max_loss": float(losses.max()),
                    "max_loss_date": dates[int(np.argmax(losses))],
                },
            },
            "files": new_files,
        }
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote pinned manifest to {MANIFEST_PATH.relative_to(REPO_ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch or verify pinned EVT benchmark datasets.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Verify data/manifest.json checksums read-only (DEFAULT if no action flag given).",
    )
    mode.add_argument("--build", action="store_true", help="Build derived CSV/BIN files from local raw files.")
    mode.add_argument("--download", action="store_true", help="Download upstream files and build derived files.")
    ap.add_argument("--update-pin", action="store_true", help="Explicitly allow updating data/manifest.json.")
    args = ap.parse_args()

    if args.update_pin and not (args.build or args.download):
        ap.error("--update-pin requires --build or --download")

    if args.download or args.build:
        build_datasets(download=args.download, update_pin=args.update_pin)
        verify_manifest()
    else:
        verify_manifest()


if __name__ == "__main__":
    main()
