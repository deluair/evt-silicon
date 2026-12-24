#!/usr/bin/env python3
"""Interleaved multi-rep benchmark, shipped-binary ULP audit, and empirical EVT receipt generator.

Writes `data/benchmark_results.json` directly from measured hardware runs on Apple Silicon:
  - Interleaved native trials (rotating execution order every rep after warm-up) across
    `dist/evt_arm64`, `build/evt_c_simd` (NEON-C), and `build/evt_c` (Scalar-C).
  - Independent `scipy.stats.genpareto` benchmark on the exact same workloads.
  - Direct shipped-binary ULP audit of `ln_2d`, `log1p_2d`, and `exp_2d`.
  - Live `CNTFRQ_EL0` recording per binary + subprocess wall-clock cross-checks.
  - Full Danish Fire (McNeil 1997) and 100-year Kenneth French (`1926-2026`) empirical tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy import stats

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.oracle import (  # noqa: E402
    analytical_gpd_eval,
    exact_kupiec_christoffersen_acerbi,
    run_scipy_rolling_benchmark,
    scipy_fit_gpd_exact,
    scipy_gpd_loglik,
)
from silicon.protocol import FLAG_MATH_SELFTEST, pack_input, unpack_output  # noqa: E402

BIN_ARM = REPO_ROOT / "dist" / "evt_arm64"
BIN_SIMD = REPO_ROOT / "build" / "evt_c_simd"
BIN_SCALAR = REPO_ROOT / "build" / "evt_c"


def _cmd_out(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def _count_neon_2d(binary: pathlib.Path) -> int:
    out = _cmd_out(["otool", "-tvj", str(binary)])
    return sum(1 for ln in out.splitlines() if ".2d" in ln)


def _ulp_dist(a: float, b: float) -> int:
    if math.isnan(a) and math.isnan(b):
        return 0
    if a == b:
        return 0
    ia = struct.unpack("<q", struct.pack("<d", a))[0]
    ib = struct.unpack("<q", struct.pack("<d", b))[0]
    if ia < 0:
        ia = -(ia & 0x7FFFFFFFFFFFFFFF)
    if ib < 0:
        ib = -(ib & 0x7FFFFFFFFFFFFFFF)
    return abs(ia - ib)


def _parity_class(err: float) -> str:
    if err < 1e-13:
        return "A"
    if err < 1e-10:
        return "B"
    if err < 1e-6:
        return "C"
    return "FAIL"


def _run_native_timed(binary: pathlib.Path, in_path: pathlib.Path, out_path: pathlib.Path) -> tuple[float, float, int]:
    t0 = time.perf_counter()
    subprocess.run([str(binary), str(in_path), str(out_path)], check=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    o = unpack_output(out_path.read_bytes())
    return o.elapsed_ns / 1e6, wall_ms, o.cntfrq_hz


def _bench_interleaved(
    in_path: pathlib.Path, native_reps: int, warmup: int
) -> dict[str, dict[str, object]]:
    engines = [
        ("arm64", BIN_ARM),
        ("neon_c", BIN_SIMD),
        ("scalar_c", BIN_SCALAR),
    ]
    compute_ms: dict[str, list[float]] = {k: [] for k, _ in engines}
    wall_ms: dict[str, list[float]] = {k: [] for k, _ in engines}
    freqs: dict[str, int] = {}

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        for _ in range(warmup):
            for k, b in engines:
                _run_native_timed(b, in_path, tdp / f"w_{k}.out")

        for rep in range(native_reps):
            # Rotate execution order across every rep to eliminate thermal/scheduling bias
            order = engines[rep % len(engines) :] + engines[: rep % len(engines)]
            for k, b in order:
                c_ms, w_ms, freq = _run_native_timed(b, in_path, tdp / f"r_{k}.out")
                compute_ms[k].append(c_ms)
                wall_ms[k].append(w_ms)
                freqs[k] = freq

    summary: dict[str, dict[str, object]] = {}
    for k, _ in engines:
        vals = compute_ms[k]
        wvals = wall_ms[k]
        summary[k] = {
            "median_ms": float(statistics.median(vals)),
            "mean_ms": float(statistics.mean(vals)),
            "stdev_ms": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
            "min_ms": float(min(vals)),
            "max_ms": float(max(vals)),
            "wall_median_ms": float(statistics.median(wvals)),
            "overhead_median_ms": float(statistics.median([w - c for w, c in zip(wvals, vals)])),
            "cntfrq_hz": int(freqs[k]),
            "reps": len(vals),
            "trials_ms": [round(v, 4) for v in vals],
        }
    return summary


def _measure_shipped_ulp() -> dict[str, dict[str, float | int]]:
    xs = np.concatenate(
        [
            np.geomspace(1e-12, 1e12, 2000),
            np.linspace(0.5, 2.0, 2000),
            -np.geomspace(1e-15, 0.999999, 2000),
            np.geomspace(1e-15, 0.25, 2000),
            np.linspace(-20.0, 20.0, 2000),
            np.array([0.0, 1.0, -0.25, 0.25, -0.5, 0.5, 1e-8, -1e-8, 1e-14, -1e-14, -100.0, 100.0]),
        ]
    )
    with tempfile.TemporaryDirectory() as td:
        inp = pathlib.Path(td) / "ulp.bin"
        out = pathlib.Path(td) / "ulp.out"
        inp.write_bytes(pack_input(xs, flags=FLAG_MATH_SELFTEST))
        subprocess.run([str(BIN_ARM), str(inp), str(out)], check=True)
        st = unpack_output(out.read_bytes()).selftest
        assert st is not None

    stats_map = {
        "ln_2d": {"max_ulp": 0, "max_rel_err": 0.0, "n_tested": 0},
        "log1p_2d": {"max_ulp": 0, "max_rel_err": 0.0, "n_tested": 0},
        "exp_2d": {"max_ulp": 0, "max_rel_err": 0.0, "n_tested": 0},
    }
    for i, x in enumerate(xs):
        xf = float(x)
        if xf > 0.0:
            ref = math.log(xf)
            got = float(st[i, 0])
            rel = abs(got - ref) / max(abs(ref), 1e-300) if ref != 0.0 else abs(got)
            stats_map["ln_2d"]["max_ulp"] = max(int(stats_map["ln_2d"]["max_ulp"]), _ulp_dist(got, ref))
            stats_map["ln_2d"]["max_rel_err"] = max(float(stats_map["ln_2d"]["max_rel_err"]), rel)
            stats_map["ln_2d"]["n_tested"] = int(stats_map["ln_2d"]["n_tested"]) + 1
        if xf > -1.0:
            ref = math.log1p(xf)
            got = float(st[i, 1])
            rel = abs(got - ref) / max(abs(ref), 1e-300) if ref != 0.0 else abs(got)
            stats_map["log1p_2d"]["max_ulp"] = max(int(stats_map["log1p_2d"]["max_ulp"]), _ulp_dist(got, ref))
            stats_map["log1p_2d"]["max_rel_err"] = max(float(stats_map["log1p_2d"]["max_rel_err"]), rel)
            stats_map["log1p_2d"]["n_tested"] = int(stats_map["log1p_2d"]["n_tested"]) + 1
        if -650.0 <= xf <= 650.0:
            ref = math.exp(xf)
            got = float(st[i, 2])
            rel = abs(got - ref) / max(abs(ref), 1e-300)
            stats_map["exp_2d"]["max_ulp"] = max(int(stats_map["exp_2d"]["max_ulp"]), _ulp_dist(got, ref))
            stats_map["exp_2d"]["max_rel_err"] = max(float(stats_map["exp_2d"]["max_rel_err"]), rel)
            stats_map["exp_2d"]["n_tested"] = int(stats_map["exp_2d"]["n_tested"]) + 1
    return stats_map


def main() -> None:
    ap = argparse.ArgumentParser(description="Run evt-silicon interleaved benchmarks & emit JSON receipt.")
    ap.add_argument("--native-reps", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--python-reps", type=int, default=3)
    ap.add_argument("--scipy-ff-reps", type=int, default=1)
    args = ap.parse_args()

    danish_bin = REPO_ROOT / "data" / "danish_fire.bin"
    ff_bin = REPO_ROOT / "data" / "ff_mktrf_daily.bin"

    # 1. Binary metadata receipt
    arm_bytes = BIN_ARM.read_bytes()
    arm_sha = hashlib.sha256(arm_bytes).hexdigest()
    otool_lines = _cmd_out(["otool", "-tvj", str(BIN_ARM)]).splitlines()
    instr_lines = [ln for ln in otool_lines if ln.startswith("0000")]

    # Measure section sizes from size -m or otool -l
    otool_l = _cmd_out(["otool", "-l", str(BIN_ARM)])
    text_sz = const_sz = 0
    cur_sect = ""
    for ln in otool_l.splitlines():
        s = ln.strip()
        if s.startswith("sectname "):
            cur_sect = s.split()[1]
        elif s.startswith("size "):
            val = int(s.split()[1], 16)
            if cur_sect == "__text":
                text_sz = val
            elif cur_sect == "__const":
                const_sz = val

    # 2. Shipped-binary ULP measurement
    print("Measuring shipped dist/evt_arm64 transcendental ULP errors ...")
    ulp_audit = _measure_shipped_ulp()

    # 3. Interleaved native benchmarks on both datasets
    print(f"Benchmarking Danish Fire ({args.native_reps} interleaved reps, {args.warmup} warmups) ...")
    dan_bench = _bench_interleaved(danish_bin, args.native_reps, args.warmup)

    print(f"Benchmarking Ken French 100-yr Rolling ({args.native_reps} interleaved reps, {args.warmup} warmups) ...")
    ff_bench = _bench_interleaved(ff_bin, args.native_reps, args.warmup)

    # 4. Python SciPy benchmark (independent scipy.stats.genpareto.fit)
    dan_csv = (REPO_ROOT / "data" / "danish_fire.csv").read_text(encoding="utf-8").splitlines()[1:]
    x_dan = np.array([float(ln.split(",")[1]) for ln in dan_csv], dtype=np.float64)
    ff_csv = (REPO_ROOT / "data" / "ff_mktrf_daily_1926_2026.csv").read_text(encoding="utf-8").splitlines()[1:]
    ff_dates = [ln.split(",")[0] for ln in ff_csv]
    x_ff = np.array([float(ln.split(",")[2]) for ln in ff_csv], dtype=np.float64)
    u_ff_p90 = float(np.sort(x_ff)[int(0.90 * (len(x_ff) - 1))])
    thresh_q_50 = np.linspace(0.80, 0.98, 50, dtype=np.float64)

    print(f"Benchmarking Python SciPy on Danish Fire ({args.python_reps} reps) ...")
    dan_py_ms: list[float] = []
    for _ in range(args.python_reps):
        t0 = time.perf_counter()
        y_m = x_dan[x_dan > 10.0] - 10.0
        stats.genpareto.fit(y_m, floc=0.0)
        s_all = np.sort(x_dan)
        for q in thresh_q_50:
            uk = float(s_all[int(math.floor(q * (len(x_dan) - 1)))])
            yk = s_all[s_all > uk] - uk
            if len(yk) >= 5:
                stats.genpareto.fit(yk, floc=0.0)
        dan_py_ms.append((time.perf_counter() - t0) * 1000.0)

    print(f"Benchmarking Python SciPy on Ken French full 25,360 rolling windows ({args.scipy_ff_reps} rep(s)) ...", flush=True)
    ff_py_ms: list[float] = []
    ff_py_fits = 0
    for _ in range(args.scipy_ff_reps):
        r = run_scipy_rolling_benchmark(x_ff, u_ff_p90, thresh_q_50, roll_win=1000, roll_k_exc=100)
        ff_py_ms.append(r.elapsed_ms)
        ff_py_fits = r.n_fits
    print(f"  SciPy Ken French ({ff_py_fits:,} fits): median={statistics.median(ff_py_ms):.1f} ms", flush=True)

    # 5. Collect exact outputs for parity & empirical tables
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        outs_dan = {}
        outs_ff = {}
        for k, b in (("arm64", BIN_ARM), ("neon_c", BIN_SIMD), ("scalar_c", BIN_SCALAR)):
            p_d = tdp / f"dan_{k}.out"
            p_f = tdp / f"ff_{k}.out"
            subprocess.run([str(b), str(danish_bin), str(p_d)], check=True)
            subprocess.run([str(b), str(ff_bin), str(p_f)], check=True)
            outs_dan[k] = unpack_output(p_d.read_bytes())
            outs_ff[k] = unpack_output(p_f.read_bytes())

    da = outs_dan["arm64"]
    fa, fs, fc = outs_ff["arm64"], outs_ff["neon_c"], outs_ff["scalar_c"]

    # Parity vs independent SciPy & analytical oracles
    y_dan = x_dan[x_dan > 10.0] - 10.0
    dan_ll_sp = scipy_gpd_loglik(y_dan, 0.5, 7.0)
    dan_ev_ref = analytical_gpd_eval(y_dan, 0.5, 7.0)
    dan_oracle_err = max(abs(da.eval_oracle["ll"] - dan_ll_sp), max(abs(da.eval_oracle[k] - dan_ev_ref[k]) for k in dan_ev_ref))
    xi_sp_d, beta_sp_d, ll_sp_d = scipy_fit_gpd_exact(y_dan)

    y_ff = x_ff[x_ff > u_ff_p90] - u_ff_p90
    ff_ll_sp = scipy_gpd_loglik(y_ff, 0.2, 0.0075)
    ff_ev_ref = analytical_gpd_eval(y_ff, 0.2, 0.0075)
    ff_oracle_rel = max(
        abs(fa.eval_oracle["ll"] - ff_ll_sp) / abs(ff_ll_sp),
        max(abs(fa.eval_oracle[k] - ff_ev_ref[k]) / max(abs(ff_ev_ref[k]), 1e-300) for k in ff_ev_ref),
    )
    xi_sp_f, beta_sp_f, ll_sp_f = scipy_fit_gpd_exact(y_ff)

    oos_losses = x_ff[1000:]
    oos_dates = ff_dates[1000:]
    bt_ref_99 = exact_kupiec_christoffersen_acerbi(oos_losses, fa.oos[:, 2], fa.oos[:, 3], 0.99)
    bt_ref_995 = exact_kupiec_christoffersen_acerbi(oos_losses, fa.oos[:, 4], fa.oos[:, 5], 0.995)
    bt_ref_n99 = exact_kupiec_christoffersen_acerbi(oos_losses, fa.oos[:, 6], fa.oos[:, 7], 0.99)
    bt_err = max(
        max(abs(fa.backtests["evt_alpha1"][k] - bt_ref_99[k]) for k in ("lr_uc", "lr_ind", "lr_cc", "acerbi_z1", "acerbi_z2")),
        max(abs(fa.backtests["evt_alpha2"][k] - bt_ref_995[k]) for k in ("lr_uc", "lr_ind", "lr_cc", "acerbi_z1", "acerbi_z2")),
        max(abs(fa.backtests["norm_alpha1"][k] - bt_ref_n99[k]) for k in ("lr_uc", "lr_ind", "lr_cc", "acerbi_z1", "acerbi_z2")),
    )

    arm_vs_simd_oos = float(np.nanmax(np.abs(fa.oos - fs.oos)))
    arm_vs_scalar_oos = float(np.nanmax(np.abs(fa.oos - fc.oos)))
    arm_vs_simd_th = float(np.nanmax(np.abs(fa.thresholds - fs.thresholds)))
    dan_mle_err = max(abs(da.main_fit["xi"] - xi_sp_d), abs(da.main_fit["beta"] - beta_sp_d), abs(da.main_fit["ll"] - ll_sp_d))
    ff_mle_err = max(abs(fa.main_fit["xi"] - xi_sp_f), abs(fa.main_fit["beta"] - beta_sp_f))

    # Add p-values to backtests for reporting
    bt_out = {}
    for k in ("evt_alpha1", "evt_alpha2", "norm_alpha1", "norm_alpha2"):
        d = dict(fa.backtests[k])
        d["p_uc"] = float(stats.chi2.sf(d["lr_uc"], df=1))
        d["p_ind"] = float(stats.chi2.sf(d["lr_ind"], df=1))
        d["p_cc"] = float(stats.chi2.sf(d["lr_cc"], df=2))
        bt_out[k] = d

    # Compact time series for plotting (every 10th day + top 40 largest loss days so peaks like 1987/2008/2020 are exact!)
    n_oos = len(oos_losses)
    sample_idx = set(range(0, n_oos, 10))
    sample_idx.add(n_oos - 1)
    for top_i in np.argsort(oos_losses)[-40:]:
        sample_idx.add(int(top_i))
    idx_sorted = sorted(sample_idx)

    # Identify top historical stress events in OOS sample
    stress_events = []
    for top_i in np.argsort(oos_losses)[-8:][::-1]:
        ti = int(top_i)
        stress_events.append(
            {
                "date": oos_dates[ti],
                "loss_pct": float(oos_losses[ti] * 100.0),
                "evt_var99_pct": float(fa.oos[ti, 2] * 100.0),
                "evt_es99_pct": float(fa.oos[ti, 3] * 100.0),
                "norm_var99_pct": float(fa.oos[ti, 6] * 100.0),
                "rolling_xi": float(fa.oos[ti, 0]),
            }
        )

    clang_ver = _cmd_out(["clang", "--version"]).splitlines()[0]
    cpu_brand = _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"])
    macos_ver = _cmd_out(["sw_vers", "-productVersion"])

    receipt = {
        "hardware": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "macos_version": macos_ver,
            "clang_version": clang_ver,
            "python_version": platform.python_version(),
        },
        "binary": {
            "path": "dist/evt_arm64",
            "total_bytes": len(arm_bytes),
            "code_bytes": text_sz,
            "rodata_bytes": const_sz,
            "instruction_count": len(instr_lines),
            "neon_2d_opcode_count": _count_neon_2d(BIN_ARM),
            "neon_c_bytes": BIN_SIMD.stat().st_size,
            "neon_c_2d_opcode_count": _count_neon_2d(BIN_SIMD),
            "scalar_c_bytes": BIN_SCALAR.stat().st_size,
            "scalar_c_2d_opcode_count": _count_neon_2d(BIN_SCALAR),
            "sha256": arm_sha,
        },
        "ulp_audit": ulp_audit,
        "workload": {
            "danish_n_obs": int(da.n_obs),
            "danish_u_main": 10.0,
            "danish_n_exc": int(da.n_exc_main),
            "danish_n_thresh": int(da.n_thresh),
            "ff_n_obs": int(fa.n_obs),
            "ff_start_date": ff_dates[0],
            "ff_end_date": ff_dates[-1],
            "ff_oos_start_date": oos_dates[0],
            "ff_oos_end_date": oos_dates[-1],
            "ff_roll_win": 1000,
            "ff_roll_k_exc": 100,
            "ff_n_oos": int(fa.n_oos),
            "ff_n_thresh": int(fa.n_thresh),
            "ff_total_gpd_fits": int(fa.n_oos + fa.n_thresh + 2),
        },
        "benchmarks": {
            "ff_100yr_rolling": {
                **ff_bench,
                "scipy_python": {
                    "median_ms": float(statistics.median(ff_py_ms)),
                    "mean_ms": float(statistics.mean(ff_py_ms)),
                    "stdev_ms": float(statistics.stdev(ff_py_ms)) if len(ff_py_ms) > 1 else 0.0,
                    "min_ms": float(min(ff_py_ms)),
                    "reps": len(ff_py_ms),
                    "n_fits": ff_py_fits,
                },
            },
            "danish_fire": {
                **dan_bench,
                "scipy_python": {
                    "median_ms": float(statistics.median(dan_py_ms)),
                    "mean_ms": float(statistics.mean(dan_py_ms)),
                    "stdev_ms": float(statistics.stdev(dan_py_ms)) if len(dan_py_ms) > 1 else 0.0,
                    "min_ms": float(min(dan_py_ms)),
                    "reps": len(dan_py_ms),
                },
            },
        },
        "parity": {
            "danish_fixed_oracle_max_abs_err": float(dan_oracle_err),
            "danish_fixed_oracle_class": _parity_class(dan_oracle_err),
            "ff_fixed_oracle_max_rel_err": float(ff_oracle_rel),
            "ff_fixed_oracle_class": _parity_class(ff_oracle_rel),
            "danish_mle_vs_scipy_max_abs_err": float(dan_mle_err),
            "danish_mle_vs_scipy_class": _parity_class(dan_mle_err),
            "ff_mle_vs_scipy_max_abs_err": float(ff_mle_err),
            "ff_mle_vs_scipy_class": _parity_class(ff_mle_err),
            "arm64_vs_neon_c_oos_max_abs_err": float(arm_vs_simd_oos),
            "arm64_vs_neon_c_oos_class": _parity_class(arm_vs_simd_oos),
            "arm64_vs_scalar_c_oos_max_abs_err": float(arm_vs_scalar_oos),
            "arm64_vs_scalar_c_oos_class": _parity_class(arm_vs_scalar_oos),
            "arm64_vs_neon_c_thresh_max_abs_err": float(arm_vs_simd_th),
            "arm64_vs_neon_c_thresh_class": _parity_class(arm_vs_simd_th),
            "backtest_lr_acerbi_vs_python_max_abs_err": float(bt_err),
            "backtest_lr_acerbi_vs_python_class": _parity_class(bt_err),
        },
        "danish_results": {
            "main_fit": da.main_fit,
            "decluster": da.decluster,
            "thresh_q": [float(q) for q in thresh_q_50],
            "thresholds": {
                "u": [float(v) for v in da.thresholds[:, 0]],
                "n_exc": [int(v) for v in da.thresholds[:, 1]],
                "mean_excess": [float(v) for v in da.thresholds[:, 2]],
                "se_mean_excess": [float(v) for v in da.thresholds[:, 3]],
                "xi": [float(v) for v in da.thresholds[:, 4]],
                "se_xi": [float(v) for v in da.thresholds[:, 5]],
                "beta_star": [float(v) for v in da.thresholds[:, 8]],
                "se_beta_star": [float(v) for v in da.thresholds[:, 9]],
                "var99": [float(v) for v in da.thresholds[:, 10]],
                "es99": [float(v) for v in da.thresholds[:, 11]],
            },
        },
        "ff_results": {
            "main_fit": fa.main_fit,
            "decluster": fa.decluster,
            "backtests": bt_out,
            "stress_events": stress_events,
            "plot_series": {
                "dates": [oos_dates[i] for i in idx_sorted],
                "loss_pct": [round(float(oos_losses[i] * 100.0), 4) for i in idx_sorted],
                "evt_var99_pct": [round(float(fa.oos[i, 2] * 100.0), 4) for i in idx_sorted],
                "evt_es99_pct": [round(float(fa.oos[i, 3] * 100.0), 4) for i in idx_sorted],
                "norm_var99_pct": [round(float(fa.oos[i, 6] * 100.0), 4) for i in idx_sorted],
                "rolling_xi": [round(float(fa.oos[i, 0]), 4) for i in idx_sorted],
            },
        },
    }

    out_json = REPO_ROOT / "data" / "benchmark_results.json"
    out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    b_ff = receipt["benchmarks"]["ff_100yr_rolling"]
    print(f"\nWrote {out_json.relative_to(REPO_ROOT)}")
    print(
        f"  FF 100yr (25,360 OOS days): ARM64={b_ff['arm64']['median_ms']:.2f} ms | "
        f"NEON-C={b_ff['neon_c']['median_ms']:.2f} ms | "
        f"Scalar-C={b_ff['scalar_c']['median_ms']:.2f} ms | "
        f"SciPy={b_ff['scipy_python']['median_ms']:.1f} ms"
    )
    print(
        f"  ULP audit: ln={ulp_audit['ln_2d']['max_ulp']} ULP, "
        f"log1p={ulp_audit['log1p_2d']['max_ulp']} ULP, "
        f"exp={ulp_audit['exp_2d']['max_ulp']} ULP"
    )


if __name__ == "__main__":
    main()
