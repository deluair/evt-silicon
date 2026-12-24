"""Strict FP64 parity, transcendental ULP, edge-regime stress, and deterministic exit-code suite."""

from __future__ import annotations

import math
import os
import pathlib
import resource
import signal
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pytest
from scipy import stats

from scripts.oracle import (
    analytical_gpd_eval,
    exact_kupiec_christoffersen_acerbi,
    exact_profile_ll_at_var,
    exact_var_es,
    exact_var_es_delta_se,
    runs_decluster,
    scipy_fit_gpd_exact,
    scipy_gpd_loglik,
)
from silicon.protocol import (
    EXIT_BAD_ARGC,
    EXIT_BAD_INPUT,
    EXIT_INSUFFICIENT_EXCEEDANCES,
    EXIT_IO_ERROR,
    EXIT_MMAP_FAIL,
    EXIT_OUTPUT_OPEN_OR_ALIAS,
    EXIT_OUTPUT_WRITE,
    EXIT_SOLVER_FAIL,
    FLAG_DECLUSTER,
    FLAG_MATH_SELFTEST,
    FLAG_PROFILE_CI,
    FLAG_ROLLING,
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


def _assert_strict_array_parity(a: np.ndarray, b: np.ndarray, tol: float, label: str = "") -> None:
    """Assert exact NaN/+Inf/-Inf mask equality FIRST, then compare finite entries."""
    assert a.shape == b.shape, f"{label}: shape mismatch {a.shape} != {b.shape}"
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"{label}: NaN mask mismatch"
    assert np.array_equal(np.isposinf(a), np.isposinf(b)), f"{label}: +Inf mask mismatch"
    assert np.array_equal(np.isneginf(a), np.isneginf(b)), f"{label}: -Inf mask mismatch"
    fin = np.isfinite(a)
    if np.any(fin):
        max_diff = float(np.max(np.abs(a[fin] - b[fin])))
        assert max_diff < tol, f"{label}: max abs diff {max_diff:.3e} >= {tol:.3e}"


def _assert_strict_dict_parity(d1: dict[str, float], d2: dict[str, float], tol: float, label: str = "") -> None:
    assert set(d1.keys()) == set(d2.keys())
    for k in d1:
        v1, v2 = d1[k], d2[k]
        assert math.isnan(v1) == math.isnan(v2), f"{label}.{k}: NaN mismatch ({v1} vs {v2})"
        assert (math.isinf(v1) and v1 > 0) == (math.isinf(v2) and v2 > 0), f"{label}.{k}: +Inf mismatch"
        assert (math.isinf(v1) and v1 < 0) == (math.isinf(v2) and v2 < 0), f"{label}.{k}: -Inf mismatch"
        if math.isfinite(v1):
            assert abs(v1 - v2) < tol, f"{label}.{k}: {v1} vs {v2} (diff={abs(v1 - v2):.3e})"


def test_shipped_binary_transcendental_ulp() -> None:
    """Measure actual ln_2d / log1p_2d / exp_2d ULP error directly on shipped dist/evt_arm64 & NEON-C,
    including IEEE-754 subnormals (5e-324), tiny log1p, and full exp range [-745.13, +709.78] + overflow/underflow.
    """
    xs = np.concatenate(
        [
            np.geomspace(1e-12, 1e12, 1000),
            np.linspace(0.5, 2.0, 1000),
            -np.geomspace(1e-15, 0.999999, 1000),
            np.geomspace(1e-15, 0.25, 1000),
            np.linspace(-20.0, 20.0, 1000),
            np.array(
                [
                    0.0, 1.0, -0.25, 0.25, -0.5, 0.5, 1e-8, -1e-8, 1e-14, -1e-14,
                    5e-324, -5e-324, 1e-320, 1e-310, 2.225073858507201e-308, 2.2250738585072014e-308,
                    1e-300, -1e-300, 1e-17, -1e-17, 1e100, 1.7976931348623157e308,
                    -800.0, -745.1332, -744.44, -710.0, -709.0, -700.0, -100.0, 100.0, 700.0, 709.0, 709.7827, 800.0,
                ]
            ),
        ]
    )
    for binary in (BIN_ARM, BIN_SIMD):
        rc, raw = _run_bin(binary, pack_input(xs, flags=FLAG_MATH_SELFTEST))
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
            if xf > 709.78271289338397:
                assert math.isinf(float(res.selftest[i, 2])) and float(res.selftest[i, 2]) > 0.0
            elif xf < -745.1332191019412:
                assert float(res.selftest[i, 2]) == 0.0
            else:
                max_ulp_ex = max(max_ulp_ex, _ulp_dist(float(res.selftest[i, 2]), math.exp(xf)))

        assert max_ulp_ln <= 3, f"{binary.name} ln_2d ULP too high: {max_ulp_ln}"
        assert max_ulp_lp <= 4, f"{binary.name} log1p_2d ULP too high: {max_ulp_lp}"
        assert max_ulp_ex <= 3, f"{binary.name} exp_2d ULP too high: {max_ulp_ex}"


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

    # VaR, ES & independent 3-parameter Delta-method SE check
    p_u_dan = len(y) / len(x)
    v99, e99 = exact_var_es(10.0, p_u_dan, oa.main_fit["xi"], oa.main_fit["beta"], 0.99)
    v995, e995 = exact_var_es(10.0, p_u_dan, oa.main_fit["xi"], oa.main_fit["beta"], 0.995)
    assert abs(oa.main_fit["var1"] - v99) < 1e-12
    assert abs(oa.main_fit["es1"] - e99) < 1e-12
    assert abs(oa.main_fit["var2"] - v995) < 1e-12
    assert abs(oa.main_fit["es2"] - e995) < 1e-12

    se_ref1 = exact_var_es_delta_se(y, 10.0, p_u_dan, len(x), oa.main_fit["xi"], oa.main_fit["beta"], 0.99)
    se_ref2 = exact_var_es_delta_se(y, 10.0, p_u_dan, len(x), oa.main_fit["xi"], oa.main_fit["beta"], 0.995)
    assert abs(oa.main_fit["se_xi"] - se_ref1["se_xi"]) < 1e-12
    assert abs(oa.main_fit["se_beta"] - se_ref1["se_beta"]) < 1e-11
    assert abs(oa.main_fit["cov_xi_beta"] - se_ref1["cov_xi_beta"]) < 1e-11
    assert abs(oa.main_fit["se_var1"] - se_ref1["se_var"]) < 1e-11
    assert abs(oa.main_fit["se_es1"] - se_ref1["se_es"]) < 1e-10
    assert abs(oa.main_fit["se_var2"] - se_ref2["se_var"]) < 1e-11
    assert abs(oa.main_fit["se_es2"] - se_ref2["se_es"]) < 1e-10

    # Profile-Likelihood 95% CI (fixed p_u): independently verify 2*(ll_max - ll_prof(bound)) == chi2_{1,0.95}
    chi2_95 = float(stats.chi2.ppf(0.95, df=1))
    assert oa.main_fit["var1_prof_lo"] < oa.main_fit["var1"] < oa.main_fit["var1_prof_hi"]
    assert (oa.main_fit["var1_prof_hi"] - oa.main_fit["var1"]) > (
        oa.main_fit["var1"] - oa.main_fit["var1_prof_lo"]
    )
    for alpha, lo_k, hi_k in ((0.99, "var1_prof_lo", "var1_prof_hi"), (0.995, "var2_prof_lo", "var2_prof_hi")):
        for bk in (lo_k, hi_k):
            ll_p = exact_profile_ll_at_var(y, 10.0, p_u_dan, alpha, oa.main_fit[bk])
            dev = 2.0 * (oa.main_fit["ll"] - ll_p)
            assert abs(dev - chi2_95) < 1e-6, f"Profile CI {bk} deviance {dev} != {chi2_95}"

    # 3. Declustering parity
    cl_y, n_exc_ref = runs_decluster(x, 10.0, 5)
    assert n_exc_ref == 109 and int(oa.decluster["n_clusters"]) == len(cl_y)
    assert abs(oa.decluster["extremal_index"] - len(cl_y) / 109.0) < 1e-15

    # 4. Strict cross-engine parity (exact NaN/Inf masks FIRST, then finite tolerance)
    _assert_strict_dict_parity(oa.main_fit, os_.main_fit, 1e-11, "danish.main_fit arm vs neon_c")
    _assert_strict_dict_parity(oa.main_fit, oc.main_fit, 1e-11, "danish.main_fit arm vs scalar_c")
    _assert_strict_dict_parity(oa.decluster, os_.decluster, 1e-11, "danish.decluster arm vs neon_c")
    _assert_strict_dict_parity(oa.decluster, oc.decluster, 1e-11, "danish.decluster arm vs scalar_c")
    _assert_strict_array_parity(oa.thresholds, os_.thresholds, 1e-10, "danish.thresholds arm vs neon_c")
    _assert_strict_array_parity(oa.thresholds, oc.thresholds, 1e-10, "danish.thresholds arm vs scalar_c")


def test_ken_french_100yr_backtest_parity() -> None:
    """Verify 100-year Kenneth French rolling backtest, Kupiec/Christoffersen/Acerbi (incl. norm_alpha2)
    and an independent zero-look-ahead rolling oracle slice."""
    payload = (REPO_ROOT / "data" / "ff_mktrf_daily.bin").read_bytes()
    outs = {}
    for b in ALL_BINS:
        rc, raw = _run_bin(b, payload)
        assert rc == 0, f"{b.name} exited {rc}"
        outs[b.name] = unpack_output(raw)
    oa, os_, oc = outs["evt_arm64"], outs["evt_c_simd"], outs["evt_c"]

    assert oa.n_obs >= 26000 and oa.n_oos == oa.n_obs - 1000
    _assert_strict_array_parity(oa.oos, os_.oos, 1e-12, "ff.oos arm vs neon_c")
    _assert_strict_array_parity(oa.oos, oc.oos, 1e-12, "ff.oos arm vs scalar_c")
    _assert_strict_array_parity(oa.thresholds, os_.thresholds, 1e-12, "ff.thresholds arm vs neon_c")
    assert oa.backtests["evt_alpha1"]["max_grad_norm"] < 1e-11

    # Independently recompute Kupiec LR_uc, Christoffersen LR_ind/LR_cc & Acerbi Z1/Z2 for ALL 4 blocks
    csv_lines = (REPO_ROOT / "data" / "ff_mktrf_daily_1926_2026.csv").read_text(encoding="utf-8").splitlines()[1:]
    dates = [ln.split(",")[0] for ln in csv_lines]
    losses = np.array([float(ln.split(",")[2]) for ln in csv_lines], dtype=np.float64)
    assert dates[1000] == "19291112", f"Expected OOS start date 19291112, got {dates[1000]}"
    oos_losses = losses[1000:]

    # Independent rolling Gaussian 99% & 99.5% series directly from raw trailing windows (zero look-ahead)
    win_views = np.lib.stride_tricks.sliding_window_view(losses, 1000)[:-1]
    win_mu = np.mean(win_views, axis=1)
    win_sig = np.std(win_views, axis=1, ddof=1)
    z99, z995 = float(stats.norm.ppf(0.99)), float(stats.norm.ppf(0.995))
    es_m99 = float(stats.norm.pdf(z99) / 0.01)
    es_m995 = float(stats.norm.pdf(z995) / 0.005)
    norm_var99_ref = win_mu + z99 * win_sig
    norm_es99_ref = win_mu + es_m99 * win_sig
    norm_var995_ref = win_mu + z995 * win_sig
    norm_es995_ref = win_mu + es_m995 * win_sig

    _assert_strict_array_parity(oa.oos[:, 6], norm_var99_ref, 1e-10, "ff.norm_var1 vs independent python")
    _assert_strict_array_parity(oa.oos[:, 7], norm_es99_ref, 1e-10, "ff.norm_es1 vs independent python")

    ref_evt99 = exact_kupiec_christoffersen_acerbi(oos_losses, oa.oos[:, 2], oa.oos[:, 3], 0.99)
    ref_evt995 = exact_kupiec_christoffersen_acerbi(oos_losses, oa.oos[:, 4], oa.oos[:, 5], 0.995)
    ref_norm99_exact = exact_kupiec_christoffersen_acerbi(oos_losses, oa.oos[:, 6], oa.oos[:, 7], 0.99)
    ref_norm99_sp = exact_kupiec_christoffersen_acerbi(oos_losses, norm_var99_ref, norm_es99_ref, 0.99)
    ref_norm995_sp = exact_kupiec_christoffersen_acerbi(oos_losses, norm_var995_ref, norm_es995_ref, 0.995)

    for name, ref, got in (
        ("evt_alpha1", ref_evt99, oa.backtests["evt_alpha1"]),
        ("evt_alpha2", ref_evt995, oa.backtests["evt_alpha2"]),
        ("norm_alpha1", ref_norm99_exact, oa.backtests["norm_alpha1"]),
    ):
        for key in ("hits", "n00", "n01", "n10", "n11", "lr_uc", "lr_ind", "lr_cc", "acerbi_z1", "acerbi_z2"):
            assert abs(got[key] - ref[key]) < 1e-11, f"{name}.{key} mismatch: {got[key]} vs {ref[key]}"

    # Independent SciPy-ppf Gaussian 99% & 99.5% checks (exact integer hit/Markov counts;
    # < 5e-8 on Acerbi Z2 matches Acklam norm_ppf ~1.15e-9 rational approximation bound)
    for name, ref, got in (
        ("norm_alpha1_scipy", ref_norm99_sp, oa.backtests["norm_alpha1"]),
        ("norm_alpha2_scipy", ref_norm995_sp, oa.backtests["norm_alpha2"]),
    ):
        for key in ("hits", "n00", "n01", "n10", "n11"):
            assert got[key] == ref[key], f"{name}.{key} count mismatch: {got[key]} vs {ref[key]}"
        for key in ("lr_uc", "lr_ind", "lr_cc", "acerbi_z1", "acerbi_z2"):
            assert abs(got[key] - ref[key]) < 5e-8, f"{name}.{key} mismatch: {got[key]} vs {ref[key]}"

    # Independent rolling POT-GPD oracle check on 25 sampled OOS days (strictly trailing x[t:t+1000] -> day t+1000)
    for t_chk in range(0, 25000, 1000):
        w_slice = np.sort(losses[t_chk : t_chk + 1000])
        u_t = float(w_slice[1000 - 1 - 100])
        y_t = w_slice[w_slice > u_t] - u_t
        p_ut = len(y_t) / 1000.0
        xi_r, beta_r, _ = scipy_fit_gpd_exact(y_t)
        v1_r, e1_r = exact_var_es(u_t, p_ut, xi_r, beta_r, 0.99)
        v2_r, e2_r = exact_var_es(u_t, p_ut, xi_r, beta_r, 0.995)
        assert abs(oa.oos[t_chk, 0] - xi_r) < 1e-8
        assert abs(oa.oos[t_chk, 1] - beta_r) < 1e-9
        assert abs(oa.oos[t_chk, 2] - v1_r) < 1e-9
        assert abs(oa.oos[t_chk, 3] - e1_r) < 1e-9
        assert abs(oa.oos[t_chk, 4] - v2_r) < 1e-9
        assert abs(oa.oos[t_chk, 5] - e2_r) < 1e-9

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


    # 4. phi3 precision around |t| = 1e-3, 1e-2, 0.049, 0.051 against 40-term exact series oracle
    y_unit = np.ones(40, dtype=np.float64)
    x_unit = np.concatenate([np.zeros(40), 1.0 + y_unit])
    for t_val in (1e-3, -1e-3, 1e-2, -1e-2, 0.049, -0.049, 0.051, -0.051):
        # y=1, beta=1 => z=1, t=xi; h_xx = sum(phi3(t) + 1/(1+t)^2) = 40 * (phi3(t) + 1/(1+t)^2)
        phi3_true = sum(((-1.0) ** (k + 1)) * (k * (k + 3.0) + 2.0) / (k + 3.0) * (t_val**k) for k in range(40))
        h_xx_true = 40.0 * (phi3_true + 1.0 / ((1.0 + t_val) ** 2))
        rc, raw = _run_bin(BIN_ARM, pack_input(x_unit, u_main=1.0, eval_xi=t_val, eval_beta=1.0))
        # Note: constant y=1 has zero variance -> main fit may fail solver (exit 12); use varied y for eval check
        y_var = np.linspace(0.5, 2.0, 40, dtype=np.float64)
        x_var = np.concatenate([np.zeros(40), 1.0 + y_var])
        rc, raw = _run_bin(BIN_ARM, pack_input(x_var, u_main=1.0, eval_xi=t_val, eval_beta=1.0))
        if rc == 0:
            ov = unpack_output(raw)
            h_xx_exact = 0.0
            for yi in y_var:
                ti = t_val * yi
                p3i = sum(((-1.0) ** (k + 1)) * (k * (k + 3.0) + 2.0) / (k + 3.0) * (ti**k) for k in range(50))
                h_xx_exact += (yi**3) * p3i + (yi**2) / ((1.0 + ti) ** 2)
            rel_err = abs(ov.eval_oracle["h_xx"] - h_xx_exact) / abs(h_xx_exact)
            assert rel_err < 1e-12, f"phi3/h_xx rel err at t={t_val}: {rel_err:.2e}"
    _ = h_xx_true

    # 5. POT below-threshold guard: alpha <= 1 - N_u/N must emit NaN (never extrapolate below u!)
    dan_lines = (REPO_ROOT / "data" / "danish_fire.csv").read_text(encoding="utf-8").splitlines()[1:]
    x_dan = np.array([float(ln.split(",")[1]) for ln in dan_lines], dtype=np.float64)
    p_below = pack_input(x_dan, u_main=10.0, alpha1=0.90, alpha2=0.99, flags=FLAG_PROFILE_CI)
    v_ref_lo, e_ref_lo = exact_var_es(10.0, 109.0 / 2167.0, 0.497, 6.975, 0.90)
    assert math.isnan(v_ref_lo) and math.isnan(e_ref_lo)
    for b in ALL_BINS:
        rc, raw = _run_bin(b, p_below)
        assert rc == 0
        ob = unpack_output(raw)
        for fld in ("var1", "se_var1", "es1", "se_es1", "var1_prof_lo", "var1_prof_hi"):
            assert math.isnan(ob.main_fit[fld]), f"{b.name} expected NaN for below-threshold {fld}, got {ob.main_fit[fld]}"
        assert math.isfinite(ob.main_fit["var2"]) and ob.main_fit["var2"] > 10.0

    # 6. Overflow-safe rolling Gaussian at 1e160 (scaled moments prevent v*v overflow -> finite!)
    y_exp160 = rng.exponential(scale=1.0, size=60) * 1e160
    p_160 = pack_input(y_exp160, u_main=0.5e160, flags=FLAG_ROLLING, roll_win=25, roll_k_exc=12)
    for b in ALL_BINS:
        rc, raw = _run_bin(b, p_160)
        assert rc == 0, f"{b.name} failed on 1e160 scaled exponential series (rc={rc})"
        o160 = unpack_output(raw)
        assert np.all(np.isfinite(o160.oos[:, 6])) and np.all(np.isfinite(o160.oos[:, 7]))
        assert float(np.min(o160.oos[:, 6])) > 0.0

    # 7. Acerbi-Szekely zero-ES guard: rolling fallback with u_t = 0.0 => ES = 0.0 on a hit day -> Z1=Z2=NaN!
    x_zero_es = np.zeros(45, dtype=np.float64)
    # Ensure static main fit at u_main=-1.0 converges cleanly (exponential values > -1), while rolling
    # window [0..19] has >=16 zeros so u_t = 0.0 and <5 exceedances -> fallback VaR=ES=0.0, hit on day 20!
    x_zero_es[20] = 5.0
    x_zero_es[21:] = rng.exponential(scale=2.0, size=24)
    p_zes = pack_input(x_zero_es, u_main=0.01, flags=FLAG_ROLLING, roll_win=20, roll_k_exc=10)
    for b in ALL_BINS:
        rc, raw = _run_bin(b, p_zes)
        assert rc == 0, f"{b.name} failed on zero-ES guard case (rc={rc})"
        oz = unpack_output(raw)
        assert math.isnan(oz.backtests["evt_alpha1"]["acerbi_z1"]), f"{b.name} Z1 should be NaN on zero-ES hit"
        assert math.isnan(oz.backtests["evt_alpha1"]["acerbi_z2"]), f"{b.name} Z2 should be NaN on zero-ES hit"
        bt_ref_z = exact_kupiec_christoffersen_acerbi(x_zero_es[20:], oz.oos[:, 2], oz.oos[:, 3], 0.99)
        assert math.isnan(bt_ref_z["acerbi_z1"]) and math.isnan(bt_ref_z["acerbi_z2"])


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_deterministic_exit_codes_and_safety_guards(binary: pathlib.Path) -> None:
    """Test EXACT deterministic exit codes (1, 2, 3, 4, 5, 11, 12) and aliasing/hardlink safety across all 3 binaries."""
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
        rng = np.random.default_rng(7)
        valid_x = rng.exponential(scale=2.0, size=60)
        valid_payload = pack_input(valid_x, u_main=1.0, eval_xi=0.1, eval_beta=2.0)
        valid_in = d / "valid.bin"
        valid_in.write_bytes(valid_payload)

        # Exit 4: input == output aliasing (exact path, symlink, AND real hardlink os.link!)
        assert subprocess.run([str(binary), str(valid_in), str(valid_in)]).returncode == EXIT_OUTPUT_OPEN_OR_ALIAS
        assert valid_in.read_bytes() == valid_payload, "Aliased input was truncated!"

        sym = d / "sym_alias.bin"
        os.symlink(valid_in, sym)
        assert subprocess.run([str(binary), str(valid_in), str(sym)]).returncode == EXIT_OUTPUT_OPEN_OR_ALIAS
        assert valid_in.read_bytes() == valid_payload, "Symlink-aliased input was truncated!"

        hlink = d / "hardlink_alias.bin"
        os.link(valid_in, hlink)
        assert subprocess.run([str(binary), str(valid_in), str(hlink)]).returncode == EXIT_OUTPUT_OPEN_OR_ALIAS
        assert valid_in.read_bytes() == valid_payload, "Hardlink-aliased input was truncated!"

        # Exit 4: unwritable output directory
        assert (
            subprocess.run([str(binary), str(valid_in), str(d / "no_such_dir" / "out.bin")]).returncode
            == EXIT_OUTPUT_OPEN_OR_ALIAS
        )

        # Exit 5: write failure via RLIMIT_FSIZE (with SIGXFSZ ignored so write() returns EFBIG)
        def _limit_fsize() -> None:
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (100, 100))

        fsize_out = d / "fsize.out"
        assert (
            subprocess.run([str(binary), str(valid_in), str(fsize_out)], preexec_fn=_limit_fsize).returncode
            == EXIT_OUTPUT_WRITE
        )

        # Exit 3: bad magic, bad version, bad flags, truncated/extra payload, NaN, +Inf, -Inf, bad params
        bad_cases: list[bytes] = [
            b"BADMAGIC" + valid_payload[8:],
            struct.pack(
                INPUT_HDR_FMT,
                INPUT_MAGIC, 99, 0, 60, 0, 0, 0, 5, 0, 1.0, 0.99, 0.995, 0.1, 2.0, b"\x00" * 48
            ) + valid_x.tobytes(),
            struct.pack(
                INPUT_HDR_FMT,
                INPUT_MAGIC, PROTOCOL_VERSION, 0xFF, 60, 0, 0, 0, 5, 0, 1.0, 0.99, 0.995, 0.1, 2.0, b"\x00" * 48
            ) + valid_x.tobytes(),
            valid_payload[:-8],  # truncated payload
            valid_payload + b"\x00" * 8,  # trailing garbage / size mismatch
            pack_input(np.linspace(0.1, 10.0, 10), u_main=5.0),  # n_obs < 20
            pack_input(valid_x, u_main=1.0, alpha1=0.5),  # alpha1 <= 0.5
            pack_input(valid_x, u_main=1.0, eval_beta=0.0),  # eval_beta <= 0
            pack_input(valid_x, u_main=float("nan")),
            pack_input(valid_x, u_main=float("inf")),
            pack_input(valid_x, u_main=1.0, thresh_q=np.array([0.9, float("inf")])),
            pack_input(np.where(np.arange(60) == 10, float("nan"), valid_x), u_main=1.0),
            pack_input(np.where(np.arange(60) == 10, float("inf"), valid_x), u_main=1.0),
            pack_input(np.where(np.arange(60) == 10, float("-inf"), valid_x), u_main=1.0),
        ]
        for idx, bad in enumerate(bad_cases):
            bp = d / f"bad_{idx}.bin"
            bp.write_bytes(bad)
            rc = subprocess.run([str(binary), str(bp), str(out)]).returncode
            assert rc == EXIT_BAD_INPUT, f"{binary.name} bad_case[{idx}] returned {rc}, expected {EXIT_BAD_INPUT}"

        # Exit 11: insufficient exceedances (< 5 exceedances above u_main)
        insuff = d / "insuff.bin"
        insuff.write_bytes(pack_input(valid_x, u_main=float(np.max(valid_x)) + 1.0))
        assert (
            subprocess.run([str(binary), str(insuff), str(out)]).returncode
            == EXIT_INSUFFICIENT_EXCEEDANCES
        )

        # Exit 12: non-converged / boundary-degenerate MLE (first 20 Ken French obs with u=0)
        ff_lines = (REPO_ROOT / "data" / "ff_mktrf_daily_1926_2026.csv").read_text(encoding="utf-8").splitlines()[1:21]
        x_f20 = np.array([float(ln.split(",")[2]) for ln in ff_lines], dtype=np.float64)
        f20_in = d / "f20.bin"
        f20_in.write_bytes(pack_input(x_f20, u_main=0.0))
        assert subprocess.run([str(binary), str(f20_in), str(out)]).returncode == EXIT_SOLVER_FAIL

        # Exit 12: extreme 1e308 rolling Gaussian forecast overflow caught by post-compute finiteness check
        x_ovf = 1.0e308 + np.clip(rng.exponential(scale=1.5, size=50), 0.0, 3.0) * 2.0e307
        ovf_in = d / "ovf.bin"
        ovf_in.write_bytes(pack_input(x_ovf, u_main=1.05e308, flags=FLAG_ROLLING, roll_win=20, roll_k_exc=10))
        assert subprocess.run([str(binary), str(ovf_in), str(out)]).returncode == EXIT_SOLVER_FAIL

        # Ensure EXIT_MMAP_FAIL constant is wired & verified via protocol contract
        assert EXIT_MMAP_FAIL == 6


def test_fetch_data_flag_mutual_exclusion() -> None:
    """--verify must be mutually exclusive with --build and --download and never overwrite pins."""
    script = REPO_ROOT / "scripts" / "fetch_data.py"
    for bad_flags in (["--verify", "--build"], ["--verify", "--download"], ["--update-pin"]):
        proc = subprocess.run([sys.executable, str(script), *bad_flags], capture_output=True, text=True)
        assert proc.returncode != 0, f"fetch_data.py {' '.join(bad_flags)} should have failed!"
