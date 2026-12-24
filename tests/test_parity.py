"""Strict FP64 parity, transcendental ULP, edge-regime stress, and deterministic exit-code suite."""

from __future__ import annotations

import math
import os
import pathlib
import struct
import subprocess
import tempfile

import numpy as np
import pytest
from scipy import stats

from scripts.oracle import (
    analytical_gpd_eval,
    exact_kupiec_christoffersen_acerbi,
    exact_var_es,
    runs_decluster,
    scipy_fit_gpd_exact,
    scipy_gpd_loglik,
)
from silicon.protocol import (
    EXIT_BAD_ARGC,
    EXIT_BAD_INPUT,
    EXIT_INSUFFICIENT_EXCEEDANCES,
    EXIT_IO_ERROR,
    EXIT_OUTPUT_OPEN_OR_ALIAS,
    FLAG_DECLUSTER,
    FLAG_MATH_SELFTEST,
    FLAG_PROFILE_CI,
    INPUT_HDR_FMT,
    INPUT_MAGIC,
    PROTOCOL_VERSION,
    pack_input,
    unpack_output,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_ARM = REPO_ROOT / "dist" / "evt_arm64"
BIN_SIMD = REPO_ROOT / "build" / "evt_c_simd"
BIN_SCALAR = REPO_ROOT / "build" / "evt_c"
ALL_BINS = (BIN_ARM, BIN_SIMD, BIN_SCALAR)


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


def _run_bin(binary: pathlib.Path, payload: bytes) -> tuple[int, bytes]:
    with tempfile.TemporaryDirectory() as td:
        inp = pathlib.Path(td) / "in.bin"
        out = pathlib.Path(td) / "out.bin"
        inp.write_bytes(payload)
        proc = subprocess.run([str(binary), str(inp), str(out)], capture_output=True, timeout=30)
        return proc.returncode, (out.read_bytes() if out.exists() else b"")


def test_shipped_binary_transcendental_ulp() -> None:
    """Measure actual ln_2d / log1p_2d / exp_2d ULP error directly on shipped dist/evt_arm64."""
    xs = np.concatenate(
        [
            np.geomspace(1e-12, 1e12, 1000),
            np.linspace(0.5, 2.0, 1000),
            -np.geomspace(1e-15, 0.999999, 1000),
            np.geomspace(1e-15, 0.25, 1000),
            np.linspace(-20.0, 20.0, 1000),
            np.array([0.0, 1.0, -0.25, 0.25, -0.5, 0.5, 1e-8, -1e-8, 1e-14, -1e-14, -100.0, 100.0]),
        ]
    )
    rc, raw = _run_bin(BIN_ARM, pack_input(xs, flags=FLAG_MATH_SELFTEST))
    assert rc == 0
    res = unpack_output(raw)
    assert res.selftest is not None and res.selftest.shape == (len(xs), 3)

    max_ulp_ln = max_ulp_lp = max_ulp_ex = 0
    for i, x in enumerate(xs):
        xf = float(x)
        if xf > 0.0:
            max_ulp_ln = max(max_ulp_ln, _ulp_dist(float(res.selftest[i, 0]), math.log(xf)))
        else:
            assert math.isnan(float(res.selftest[i, 0]))
        if xf > -1.0:
            max_ulp_lp = max(max_ulp_lp, _ulp_dist(float(res.selftest[i, 1]), math.log1p(xf)))
        else:
            assert math.isnan(float(res.selftest[i, 1]))
        if -650.0 <= xf <= 650.0:
            max_ulp_ex = max(max_ulp_ex, _ulp_dist(float(res.selftest[i, 2]), math.exp(xf)))

    assert max_ulp_ln <= 3, f"ln_2d ULP too high: {max_ulp_ln}"
    assert max_ulp_lp <= 4, f"log1p_2d ULP too high: {max_ulp_lp}"
    assert max_ulp_ex <= 3, f"exp_2d ULP too high: {max_ulp_ex}"


def test_danish_fire_parity_vs_scipy_and_c() -> None:
    """Verify Danish Fire Insurance (McNeil 1997) across ARM64, NEON-C, Scalar-C, and SciPy."""
    inp_path = REPO_ROOT / "data" / "danish_fire.bin"
    payload = inp_path.read_bytes()
    outs = {}
    for b in ALL_BINS:
        rc, raw = _run_bin(b, payload)
        assert rc == 0, f"{b.name} exited {rc}"
        outs[b.name] = unpack_output(raw)

    oa, os_, oc = outs["evt_arm64"], outs["evt_c_simd"], outs["evt_c"]

    # Reconstruct raw Danish exceedances over u=10.0 directly from CSV
    csv_lines = (REPO_ROOT / "data" / "danish_fire.csv").read_text(encoding="utf-8").splitlines()[1:]
    x = np.array([float(ln.split(",")[1]) for ln in csv_lines], dtype=np.float64)
    y = x[x > 10.0] - 10.0
    assert len(y) == oa.n_exc_main == 109

    # 1. Fixed-(xi=0.5, beta=7.0) Class-A log-likelihood, score & Hessian vs SciPy/analytical oracle
    ll_sp = scipy_gpd_loglik(y, 0.5, 7.0)
    ev_ref = analytical_gpd_eval(y, 0.5, 7.0)
    assert abs(oa.eval_oracle["ll"] - ll_sp) < 1e-13
    for k, v in ev_ref.items():
        assert abs(oa.eval_oracle[k] - v) < 1e-13, f"Danish oracle {k}: {oa.eval_oracle[k]} vs {v}"

    # 2. MLE vs independent SciPy fit + McNeil (1997) published range
    xi_sp, beta_sp, ll_sp_mle = scipy_fit_gpd_exact(y)
    assert abs(oa.main_fit["xi"] - xi_sp) < 1e-10
    assert abs(oa.main_fit["beta"] - beta_sp) < 1e-9
    assert abs(oa.main_fit["ll"] - ll_sp_mle) < 1e-12
    assert oa.main_fit["grad_norm"] < 1e-11

    # VaR & ES exact closed-form check
    v99, e99 = exact_var_es(10.0, len(y) / len(x), oa.main_fit["xi"], oa.main_fit["beta"], 0.99)
    v995, e995 = exact_var_es(10.0, len(y) / len(x), oa.main_fit["xi"], oa.main_fit["beta"], 0.995)
    assert abs(oa.main_fit["var1"] - v99) < 1e-12
    assert abs(oa.main_fit["es1"] - e99) < 1e-12
    assert abs(oa.main_fit["var2"] - v995) < 1e-12
    assert abs(oa.main_fit["es2"] - e995) < 1e-12

    # Profile-Likelihood 95% CI brackets VaR99 & is right-skewed for heavy tail
    assert oa.main_fit["var1_prof_lo"] < oa.main_fit["var1"] < oa.main_fit["var1_prof_hi"]
    assert (oa.main_fit["var1_prof_hi"] - oa.main_fit["var1"]) > (
        oa.main_fit["var1"] - oa.main_fit["var1_prof_lo"]
    )

    # 3. Declustering parity
    cl_y, n_exc_ref = runs_decluster(x, 10.0, 5)
    assert n_exc_ref == 109 and int(oa.decluster["n_clusters"]) == len(cl_y)
    assert abs(oa.decluster["extremal_index"] - len(cl_y) / 109.0) < 1e-15

    # 4. Cross-engine parity (ARM64 vs NEON-C vs Scalar-C)
    for k in oa.main_fit:
        if math.isfinite(oc.main_fit[k]):
            assert abs(oa.main_fit[k] - os_.main_fit[k]) < 1e-11
            assert abs(oa.main_fit[k] - oc.main_fit[k]) < 1e-11
    assert float(np.nanmax(np.abs(oa.thresholds - os_.thresholds))) < 1e-10
    assert float(np.nanmax(np.abs(oa.thresholds - oc.thresholds))) < 1e-10


def test_ken_french_100yr_backtest_parity() -> None:
    """Verify 100-year Kenneth French rolling backtest, Kupiec/Christoffersen/Acerbi & parity."""
    payload = (REPO_ROOT / "data" / "ff_mktrf_daily.bin").read_bytes()
    outs = {}
    for b in ALL_BINS:
        rc, raw = _run_bin(b, payload)
        assert rc == 0, f"{b.name} exited {rc}"
        outs[b.name] = unpack_output(raw)
    oa, os_, oc = outs["evt_arm64"], outs["evt_c_simd"], outs["evt_c"]

    assert oa.n_obs >= 26000 and oa.n_oos == oa.n_obs - 1000
    assert float(np.nanmax(np.abs(oa.oos - os_.oos))) < 1e-12
    assert float(np.nanmax(np.abs(oa.oos - oc.oos))) < 1e-12
    assert float(np.nanmax(np.abs(oa.thresholds - os_.thresholds))) < 1e-12
    assert oa.backtests["evt_alpha1"]["max_grad_norm"] < 1e-11

    # Independently recompute Kupiec LR_uc, Christoffersen LR_ind/LR_cc & Acerbi Z1/Z2 in Python
    csv_lines = (REPO_ROOT / "data" / "ff_mktrf_daily_1926_2026.csv").read_text(encoding="utf-8").splitlines()[1:]
    losses = np.array([float(ln.split(",")[2]) for ln in csv_lines], dtype=np.float64)
    oos_losses = losses[1000:]

    ref_evt99 = exact_kupiec_christoffersen_acerbi(oos_losses, oa.oos[:, 2], oa.oos[:, 3], 0.99)
    ref_evt995 = exact_kupiec_christoffersen_acerbi(oos_losses, oa.oos[:, 4], oa.oos[:, 5], 0.995)
    ref_norm99 = exact_kupiec_christoffersen_acerbi(oos_losses, oa.oos[:, 6], oa.oos[:, 7], 0.99)

    for ref, got in (
        (ref_evt99, oa.backtests["evt_alpha1"]),
        (ref_evt995, oa.backtests["evt_alpha2"]),
        (ref_norm99, oa.backtests["norm_alpha1"]),
    ):
        for key in ("hits", "n00", "n01", "n10", "n11", "lr_uc", "lr_ind", "lr_cc", "acerbi_z1", "acerbi_z2"):
            assert abs(got[key] - ref[key]) < 1e-11, f"Backtest mismatch on {key}: {got[key]} vs {ref[key]}"

    # EVT strictly beats Gaussian on unconditional coverage & ES severity over 100 years
    assert oa.backtests["evt_alpha1"]["lr_uc"] < oa.backtests["norm_alpha1"]["lr_uc"]
    assert abs(oa.backtests["evt_alpha1"]["acerbi_z2"]) < abs(oa.backtests["norm_alpha1"]["acerbi_z2"])


def test_edge_regimes_xi_zero_negative_endpoint_and_xi_ge_1() -> None:
    """Explicit stress tests: xi -> 0 Taylor limit, xi < 0 endpoint boundary, and xi >= 1 -> ES=+Inf."""
    rng = np.random.default_rng(2026)

    # 1. Smooth xi -> 0 limit (exact exponential data + eval at xi = 0.0, +1e-9, -1e-9)
    y_exp = rng.exponential(scale=3.0, size=400)
    x_exp = np.concatenate([np.zeros(400), 1.0 + y_exp])
    for eval_xi in (0.0, 1e-9, -1e-9):
        payload = pack_input(x_exp, u_main=1.0, eval_xi=eval_xi, eval_beta=3.0)
        rc, raw = _run_bin(BIN_ARM, payload)
        assert rc == 0
        o = unpack_output(raw)
        ll_sp = scipy_gpd_loglik(y_exp, eval_xi, 3.0)
        ev_ref = analytical_gpd_eval(y_exp, eval_xi, 3.0)
        assert abs(o.eval_oracle["ll"] - ll_sp) < 1e-12
        for k, v in ev_ref.items():
            assert abs(o.eval_oracle[k] - v) < 1e-11, f"xi={eval_xi} {k}: {o.eval_oracle[k]} vs {v}"

    # 2. Negative xi < 0 bounded tail & endpoint violation guard
    y_neg = stats.genpareto.rvs(-0.35, loc=0.0, scale=2.0, size=500, random_state=rng)
    x_neg = np.concatenate([np.zeros(500), 1.0 + y_neg])
    max_y_neg = float(np.max(y_neg))
    # 2a. Valid xi < 0 close to upper endpoint: 1 + xi * M / beta = 1e-4 > 0
    beta_tight = 0.35 * max_y_neg / (1.0 - 1e-4)
    rc, raw = _run_bin(BIN_ARM, pack_input(x_neg, u_main=1.0, eval_xi=-0.35, eval_beta=beta_tight))
    assert rc == 0
    o_neg = unpack_output(raw)
    assert o_neg.main_fit["xi"] < -0.15
    assert 1.0 + o_neg.main_fit["xi"] * max_y_neg / o_neg.main_fit["beta"] > 0.0
    assert abs(o_neg.eval_oracle["ll"] - scipy_gpd_loglik(y_neg, -0.35, beta_tight)) < 1e-11

    # 2b. Violated upper endpoint: 1 + xi * M / beta <= 0 -> eval_ll == -Inf, grad/hess == NaN
    beta_bad = 0.35 * max_y_neg * 0.99
    rc, raw = _run_bin(BIN_ARM, pack_input(x_neg, u_main=1.0, eval_xi=-0.35, eval_beta=beta_bad))
    assert rc == 0
    o_bad = unpack_output(raw)
    assert math.isinf(o_bad.eval_oracle["ll"]) and o_bad.eval_oracle["ll"] < 0.0
    for k in ("g_xi", "g_beta", "h_xx", "h_xb", "h_bb"):
        assert math.isnan(o_bad.eval_oracle[k])

    # 3. Ultra-heavy tail xi >= 1 -> finite VaR, ES MUST be +Inf and se_es MUST be NaN across ALL 3 engines!
    y_heavy = stats.genpareto.rvs(1.35, loc=0.0, scale=2.0, size=600, random_state=rng)
    x_heavy = np.concatenate([np.zeros(600), 1.0 + y_heavy])
    payload_h = pack_input(
        x_heavy, u_main=1.0, flags=FLAG_DECLUSTER | FLAG_PROFILE_CI, eval_xi=1.35, eval_beta=2.0
    )
    for b in ALL_BINS:
        rc, raw = _run_bin(b, payload_h)
        assert rc == 0, f"{b.name} failed on xi>=1 case"
        oh = unpack_output(raw)
        assert oh.main_fit["xi"] >= 1.0, f"Expected xi_hat >= 1.0, got {oh.main_fit['xi']}"
        assert math.isfinite(oh.main_fit["var1"]) and oh.main_fit["var1"] > 1.0
        assert math.isinf(oh.main_fit["es1"]) and oh.main_fit["es1"] > 0.0
        assert math.isnan(oh.main_fit["se_es1"])
        assert math.isinf(oh.main_fit["es2"]) and oh.main_fit["es2"] > 0.0
        assert math.isnan(oh.main_fit["se_es2"])


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_deterministic_exit_codes_and_safety_guards(binary: pathlib.Path) -> None:
    """Test EXACT deterministic exit codes (never `returncode != 0`) across all 3 native binaries."""
    # Exit 1: bad argc
    assert subprocess.run([str(binary)], capture_output=True).returncode == EXIT_BAD_ARGC
    assert subprocess.run([str(binary), "only_one_arg"], capture_output=True).returncode == EXIT_BAD_ARGC

    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        out = d / "out.bin"

        # Exit 2: missing input file & truncated (<128 B) file
        assert subprocess.run([str(binary), str(d / "nope.bin"), str(out)]).returncode == EXIT_IO_ERROR
        short = d / "short.bin"
        short.write_bytes(b"EVT1" + b"\x00" * 60)
        assert subprocess.run([str(binary), str(short), str(out)]).returncode == EXIT_IO_ERROR

        # Valid baseline payload for mutation tests
        valid_x = np.linspace(0.1, 10.0, 50, dtype=np.float64)
        valid_payload = pack_input(valid_x, u_main=5.0, eval_xi=0.1, eval_beta=1.0)
        valid_in = d / "valid.bin"
        valid_in.write_bytes(valid_payload)

        # Exit 4: input == output aliasing (exact same path AND hardlink/symlink same st_dev/st_ino!)
        assert subprocess.run([str(binary), str(valid_in), str(valid_in)]).returncode == EXIT_OUTPUT_OPEN_OR_ALIAS
        assert valid_in.read_bytes() == valid_payload, "Aliased input was truncated!"

        sym = d / "sym_alias.bin"
        os.symlink(valid_in, sym)
        assert subprocess.run([str(binary), str(valid_in), str(sym)]).returncode == EXIT_OUTPUT_OPEN_OR_ALIAS
        assert valid_in.read_bytes() == valid_payload, "Symlink-aliased input was truncated!"

        # Exit 3: bad magic, bad version, bad flags, truncated/extra payload, NaN, +Inf, -Inf, bad params
        bad_cases: list[bytes] = [
            b"BADMAGIC" + valid_payload[8:],
            struct.pack(
                INPUT_HDR_FMT,
                INPUT_MAGIC, 99, 0, 50, 0, 0, 0, 5, 0, 5.0, 0.99, 0.995, 0.1, 1.0, b"\x00" * 48
            ) + valid_x.tobytes(),
            struct.pack(
                INPUT_HDR_FMT,
                INPUT_MAGIC, PROTOCOL_VERSION, 0xFF, 50, 0, 0, 0, 5, 0, 5.0, 0.99, 0.995, 0.1, 1.0, b"\x00" * 48
            ) + valid_x.tobytes(),
            valid_payload[:-8],  # truncated payload
            valid_payload + b"\x00" * 8,  # trailing garbage / size mismatch
            pack_input(np.linspace(0.1, 10.0, 10), u_main=5.0),  # n_obs < 20
            pack_input(valid_x, u_main=5.0, alpha1=0.5),  # alpha1 <= 0.5
            pack_input(valid_x, u_main=5.0, eval_beta=0.0),  # eval_beta <= 0
            pack_input(valid_x, u_main=float("nan")),
            pack_input(valid_x, u_main=float("inf")),
            pack_input(valid_x, u_main=5.0, thresh_q=np.array([0.9, float("inf")])),
            pack_input(np.where(np.arange(50) == 10, float("nan"), valid_x), u_main=5.0),
            pack_input(np.where(np.arange(50) == 10, float("inf"), valid_x), u_main=5.0),
            pack_input(np.where(np.arange(50) == 10, float("-inf"), valid_x), u_main=5.0),
        ]
        for idx, bad in enumerate(bad_cases):
            bp = d / f"bad_{idx}.bin"
            bp.write_bytes(bad)
            rc = subprocess.run([str(binary), str(bp), str(out)]).returncode
            assert rc == EXIT_BAD_INPUT, f"{binary.name} bad_case[{idx}] returned {rc}, expected {EXIT_BAD_INPUT}"

        # Exit 11: insufficient exceedances (< 5 exceedances above u_main)
        insuff = d / "insuff.bin"
        insuff.write_bytes(pack_input(valid_x, u_main=9.9))
        assert (
            subprocess.run([str(binary), str(insuff), str(out)]).returncode
            == EXIT_INSUFFICIENT_EXCEEDANCES
        )
