"""Independent SciPy oracle & same-algorithm reference port for evt-silicon.

Provides:
  1. Independent `scipy.stats.genpareto` log-likelihood, `fit(floc=0)`, closed-form
     VaR/ES (with explicit xi >= 1 -> +Inf guard), exact Kupiec (1995) POF LR_uc,
     Christoffersen (1998) LR_ind / LR_cc, and Acerbi-Szekely (2014) Z1/Z2.
  2. Exact analytical GPD score, observed information Hessian, and 3-parameter
     Delta-method SEs + Profile-Likelihood 95% CI verifier.
  3. Full Python/SciPy benchmark runner for the matched Danish Fire + Kenneth French
     rolling backtest workload.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


def scipy_gpd_loglik(y: np.ndarray, xi: float, beta: float) -> float:
    if beta <= 0.0 or np.any(1.0 + xi * (y / beta) <= 0.0):
        return float("-inf")
    return float(np.sum(stats.genpareto.logpdf(y, xi, loc=0.0, scale=beta)))


def analytical_gpd_eval(y: np.ndarray, xi: float, beta: float) -> dict[str, float]:
    n = len(y)
    if beta <= 0.0:
        return {k: (float("-inf") if k == "ll" else float("nan")) for k in ("ll", "g_xi", "g_beta", "h_xx", "h_xb", "h_bb")}
    inv_b = 1.0 / beta
    z = y * inv_b
    t = xi * z
    if np.any(1.0 + t <= 0.0):
        return {k: (float("-inf") if k == "ll" else float("nan")) for k in ("ll", "g_xi", "g_beta", "h_xx", "h_xb", "h_bb")}
    small = np.abs(t) < 0.05
    t_safe = np.where(small, 1.0, t)
    lp = np.log1p(t)
    inv1 = 1.0 / (1.0 + t)
    inv2 = inv1 * inv1

    p1 = np.zeros_like(t)
    p2 = np.zeros_like(t)
    p3 = np.zeros_like(t)
    for k in range(11, -1, -1):
        p1 = p1 * t + ((-1.0) ** k) / (k + 1.0)
        p2 = p2 * t + ((-1.0) ** k) * (k + 1.0) / (k + 2.0)
        p3 = p3 * t + ((-1.0) ** (k + 1)) * (k * (k + 3.0) + 2.0) / (k + 3.0)

    phi1 = np.where(small, p1, lp / t_safe)
    phi2 = np.where(small, p2, (lp - t * inv1) / (t_safe * t_safe))
    phi3 = np.where(small, p3, (-2.0 * lp + 2.0 * t * inv1 + t * t * inv2) / (t_safe * t_safe * t_safe))

    ll = -n * math.log(beta) - float(np.sum(lp + z * phi1))
    g_xi = float(np.sum(z * z * phi2 - z * inv1))
    g_beta = inv_b * float(np.sum((z - 1.0) * inv1))
    h_xx = float(np.sum(z * z * z * phi3 + z * z * inv2))
    h_xb = -inv_b * float(np.sum(z * (z - 1.0) * inv2))
    h_bb = (inv_b * inv_b) * float(np.sum(1.0 - (1.0 + xi) * z * (2.0 + t) * inv2))
    return {"ll": ll, "g_xi": g_xi, "g_beta": g_beta, "h_xx": h_xx, "h_xb": h_xb, "h_bb": h_bb}


def scipy_fit_gpd_exact(y: np.ndarray) -> tuple[float, float, float]:
    """Independent SciPy GPD MLE (starting from genpareto.fit, polished with L-BFGS-B/BFGS)."""
    xi0, _, beta0 = stats.genpareto.fit(y, floc=0.0)
    max_y = float(np.max(y))

    def neg_ll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        xi, log_b = float(theta[0]), float(theta[1])
        beta = math.exp(log_b)
        if 1.0 + xi * max_y / beta <= 1e-12:
            return 1e30, np.array([0.0, 0.0])
        ev = analytical_gpd_eval(y, xi, beta)
        if not math.isfinite(ev["ll"]):
            return 1e30, np.array([0.0, 0.0])
        return -ev["ll"], np.array([-ev["g_xi"], -ev["g_beta"] * beta])

    res = optimize.minimize(
        neg_ll_and_grad,
        x0=np.array([float(xi0), math.log(max(float(beta0), 1e-12))]),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-12, "maxiter": 200},
    )
    xi_hat = float(res.x[0])
    beta_hat = math.exp(float(res.x[1]))
    ll_hat = scipy_gpd_loglik(y, xi_hat, beta_hat)
    ll0 = scipy_gpd_loglik(y, float(xi0), float(beta0))
    if ll0 > ll_hat:
        return float(xi0), float(beta0), ll0
    return xi_hat, beta_hat, ll_hat


def exact_var_es(u: float, p_u: float, xi: float, beta: float, alpha: float) -> tuple[float, float]:
    q_ratio = p_u / (1.0 - alpha)
    if q_ratio <= 1.0 or not math.isfinite(xi) or not math.isfinite(beta) or beta <= 0.0:
        return float("nan"), float("nan")
    L = math.log(q_ratio)
    w = xi * L
    phi = (math.expm1(w) / w) if abs(w) > 1e-10 else (1.0 + 0.5 * w + w * w / 6.0)
    var = u + beta * L * phi
    if xi >= 1.0:
        es = float("inf")
    else:
        es = u + ((var - u) + beta) / (1.0 - xi)
    return var, es


def exact_var_es_delta_se(
    y: np.ndarray, u: float, p_u: float, n_total: int, xi: float, beta: float, alpha: float
) -> dict[str, float]:
    """Independent analytical observed-information & 3-parameter Delta-method SE oracle."""
    ev = analytical_gpd_eval(y, xi, beta)
    J = np.array([[-ev["h_xx"], -ev["h_xb"]], [-ev["h_xb"], -ev["h_bb"]]], dtype=np.float64)
    cov = np.linalg.inv(J)
    se_xi = math.sqrt(float(cov[0, 0]))
    se_beta = math.sqrt(float(cov[1, 1]))
    cov_xb = float(cov[0, 1])

    q_ratio = p_u / (1.0 - alpha)
    if q_ratio <= 1.0:
        return {"se_xi": se_xi, "se_beta": se_beta, "cov_xi_beta": cov_xb, "se_var": float("nan"), "se_es": float("nan")}
    L = math.log(q_ratio)
    w = xi * L
    phi = (math.expm1(w) / w) if abs(w) > 1e-10 else (1.0 + 0.5 * w + w * w / 6.0)
    dphi = ((w * math.exp(w) - math.expm1(w)) / (w * w)) if abs(w) > 1e-6 else (0.5 + w / 3.0 + w * w / 8.0)
    vp = p_u * (1.0 - p_u) / n_total
    dvar_dp = (beta / p_u) * math.exp(w)
    dvar_db = L * phi
    dvar_dx = beta * L * L * dphi
    g_var = np.array([dvar_dx, dvar_db])
    se_var = math.sqrt(vp * dvar_dp * dvar_dp + float(g_var @ cov @ g_var))
    if xi >= 1.0:
        se_es = float("nan")
    else:
        var_exc = beta * L * phi
        inv_1mx = 1.0 / (1.0 - xi)
        es_exc = (var_exc + beta) * inv_1mx
        des_dp = dvar_dp * inv_1mx
        des_db = (dvar_db + 1.0) * inv_1mx
        des_dx = (dvar_dx + es_exc) * inv_1mx
        g_es = np.array([des_dx, des_db])
        se_es = math.sqrt(vp * des_dp * des_dp + float(g_es @ cov @ g_es))
    return {"se_xi": se_xi, "se_beta": se_beta, "cov_xi_beta": cov_xb, "se_var": se_var, "se_es": se_es}


def exact_profile_ll_at_var(y: np.ndarray, u: float, p_u: float, alpha: float, var_val: float) -> float:
    """Independent SciPy 1D profile log-likelihood max_xi ell(xi, beta(xi; var_val)) at fixed p_u."""
    q_ratio = p_u / (1.0 - alpha)
    dv = var_val - u
    if q_ratio <= 1.0 or dv <= 0.0:
        return float("-inf")
    L = math.log(q_ratio)
    max_y = float(np.max(y))
    xi_lo = -0.95
    if dv < max_y and (1.0 - dv / max_y) > 0.0:
        xi_lo = max(xi_lo, math.log(1.0 - dv / max_y) / L + 1e-7)
    xi_hi = 3.0

    def neg_prof(xi: float) -> float:
        w = xi * L
        phi = (math.expm1(w) / w) if abs(w) > 1e-10 else (1.0 + 0.5 * w + w * w / 6.0)
        beta = dv / (L * phi)
        if beta <= 0.0 or 1.0 + xi * max_y / beta <= 0.0:
            return 1e30
        return -scipy_gpd_loglik(y, xi, beta)

    res = optimize.minimize_scalar(neg_prof, bounds=(xi_lo, xi_hi), method="bounded", options={"xatol": 1e-12})
    return -float(res.fun)


def exact_kupiec_christoffersen_acerbi(
    losses: np.ndarray, vars_hat: np.ndarray, ess_hat: np.ndarray, alpha: float
) -> dict[str, float]:
    n = len(losses)
    p = 1.0 - alpha
    hits_arr = (losses > vars_hat).astype(np.int64)
    X = int(np.sum(hits_arr))
    pi = X / n

    def xl(c: float, pr: float) -> float:
        return 0.0 if c == 0 else c * math.log(pr)

    lr_uc = max(0.0, 2.0 * (xl(X, pi) + xl(n - X, 1.0 - pi) - (xl(X, p) + xl(n - X, 1.0 - p))))

    n00 = int(np.sum((hits_arr[:-1] == 0) & (hits_arr[1:] == 0)))
    n01 = int(np.sum((hits_arr[:-1] == 0) & (hits_arr[1:] == 1)))
    n10 = int(np.sum((hits_arr[:-1] == 1) & (hits_arr[1:] == 0)))
    n11 = int(np.sum((hits_arr[:-1] == 1) & (hits_arr[1:] == 1)))
    r0, r1 = n00 + n01, n10 + n11
    tot = r0 + r1
    p2 = (n01 + n11) / tot
    ll0 = xl(n00 + n10, 1.0 - p2) + xl(n01 + n11, p2)
    ll1 = (xl(n00, 1.0 - n01 / r0) + xl(n01, n01 / r0) if r0 > 0 else 0.0) + (
        xl(n10, 1.0 - n11 / r1) + xl(n11, n11 / r1) if r1 > 0 else 0.0
    )
    lr_ind = max(0.0, 2.0 * (ll1 - ll0))
    lr_cc = lr_uc + lr_ind

    fin_mask = np.isfinite(ess_hat)
    pos_fin = fin_mask & (ess_hat > 0.0)
    bad_hit = (hits_arr == 1) & ((fin_mask & (ess_hat <= 0.0)) | np.isnan(ess_hat) | np.isneginf(ess_hat))
    if np.any(bad_hit):
        z1 = float("nan")
        z2 = float("nan")
    else:
        ratios = np.where((hits_arr == 1) & pos_fin, losses / np.where(pos_fin, ess_hat, 1.0), 0.0)
        sum_ratio = float(np.sum(ratios))
        z1 = (1.0 - sum_ratio / X) if X > 0 else float("nan")
        z2 = 1.0 - sum_ratio / (n * p)
    return {
        "hits": float(X),
        "hit_rate": pi,
        "n00": float(n00),
        "n01": float(n01),
        "n10": float(n10),
        "n11": float(n11),
        "lr_uc": lr_uc,
        "lr_ind": lr_ind,
        "lr_cc": lr_cc,
        "p_uc": float(stats.chi2.sf(lr_uc, df=1)),
        "p_ind": float(stats.chi2.sf(lr_ind, df=1)),
        "p_cc": float(stats.chi2.sf(lr_cc, df=2)),
        "acerbi_z1": z1,
        "acerbi_z2": z2,
    }


def runs_decluster(x: np.ndarray, u: float, run_len: int) -> tuple[np.ndarray, int]:
    clusters: list[float] = []
    in_cl = False
    gap = 0
    cl_max = 0.0
    n_exc = 0
    for v in x:
        if v > u:
            n_exc += 1
            exc = float(v - u)
            if not in_cl:
                in_cl = True
                cl_max = exc
                gap = 0
            else:
                if exc > cl_max:
                    cl_max = exc
                gap = 0
        elif in_cl:
            gap += 1
            if gap >= run_len:
                clusters.append(cl_max)
                in_cl = False
                gap = 0
    if in_cl:
        clusters.append(cl_max)
    return np.array(clusters, dtype=np.float64), n_exc


@dataclass
class ScipyBenchmarkResult:
    elapsed_ms: float
    n_fits: int


def run_scipy_rolling_benchmark(
    x: np.ndarray,
    u_main: float,
    thresh_q: np.ndarray,
    roll_win: int = 1000,
    roll_k_exc: int = 100,
    max_rolling_windows: int | None = None,
) -> ScipyBenchmarkResult:
    """Run independent `scipy.stats.genpareto.fit` on static + 50 thresholds + rolling windows."""
    t0 = time.perf_counter()
    n_fits = 0

    # Static main fit
    y_main = x[x > u_main] - u_main
    stats.genpareto.fit(y_main, floc=0.0)
    n_fits += 1

    # 50-threshold stability sweep
    sorted_all = np.sort(x)
    for q in thresh_q:
        u_k = float(sorted_all[int(math.floor(q * (len(x) - 1)))])
        y_k = sorted_all[sorted_all > u_k] - u_k
        if len(y_k) >= 5:
            stats.genpareto.fit(y_k, floc=0.0)
            n_fits += 1

    # Rolling windows
    n_oos = len(x) - roll_win
    limit = n_oos if max_rolling_windows is None else min(n_oos, max_rolling_windows)
    for t in range(limit):
        win = np.sort(x[t : t + roll_win])
        u_t = float(win[roll_win - 1 - roll_k_exc])
        y_t = win[win > u_t] - u_t
        if len(y_t) >= 5:
            stats.genpareto.fit(y_t, floc=0.0)
            n_fits += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ScipyBenchmarkResult(elapsed_ms=elapsed_ms, n_fits=n_fits)
