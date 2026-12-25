![evt-silicon header](assets/header.jpg)

# `evt-silicon`

**Extreme Value Theory (EVT) Peaks-over-Threshold (POT) Generalized Pareto Distribution (GPD) Tail-Risk Engine — Grimshaw (1993) Profile MLE + Safeguarded 2D Newton-Raphson Polish, Closed-Form VaR & Expected Shortfall with Delta-Method & Profile-Likelihood 95% CIs, 50-Threshold Stability Sweep, Runs Declustering, and 100-Year Rolling Out-of-Sample Backtesting (Kupiec POF, Christoffersen Independence/Conditional Coverage, Acerbi-Szekely ES) in Raw ARM64+NEON Machine Code.**

`dist/evt_arm64` is a **33,142-byte** standalone macOS ARM64 Mach-O executable emitted directly from raw 32-bit AArch64/NEON instruction words in Python (`silicon/build_evt.py`) — **zero C compiler, zero assembler, zero linker, zero `libc`/`libm` imports** (`nm -u` exits 0 with empty output; direct XNU `svc #0x80` syscalls and inline SHA-256 `LC_CODE_SIGNATURE`).

Across **two canonical primary-source benchmarks** (zero mock data):
1. **Danish Fire Insurance Claims (`n = 2,167`, 1980–1990, McNeil 1997 / Embrechts-Klüppelberg-Mikosch):** Reproduces McNeil's exact $u = 10\text{M DKK}$ GPD MLE ($\hat{\xi} = 0.4970 \pm 0.1363$, $\hat{\beta} = 6.9755$, $\ell = -374.892990$, $\|\nabla_{(\xi,\ln\beta)}\ell\|_2 = 3.60 \times 10^{-14}$), asymmetric fixed-$\hat{p}_u$ Profile-Likelihood 95% CIs (`VaR 99% = 27.29M [23.28M, 33.21M]`, `VaR 99.5% = 40.17M [32.46M, 54.63M]`), `ES 99% = 58.24M`, `ES 99.5% = 83.85M`, runs declustering ($\hat{\theta} = 0.7706$), and a 50-threshold stability & mean-excess sweep (`P80`–`P98`) in **1.14 ms** on Apple M5 Max.
2. **Kenneth R. French Daily US Market Factor `Mkt-RF` (`1926-07-01` to `2026-10-30`, `T = 26,360` trading days):** Runs the full-sample P90 POT fit + Profile-Likelihood CIs + runs declustering ($\hat{\theta} = 0.3931$, 1,030 clusters across 2,620 exceedances) + 50-threshold stability sweep + a **25,360-day rolling out-of-sample daily backtest** (`1929-11-12` to `2026-10-30`, `W = 1,000`-day trailing window, zero look-ahead bias, `25,412` total GPD fits with two-sign Grimshaw search + daily Rolling Gaussian benchmark + Kupiec `LR_uc`, Christoffersen `LR_ind`/`LR_cc`, and Acerbi-Szekely `Z1`/`Z2`) in **142.35 ms** (`178,523 fits/sec`) — a **0.993x statistical tie** (`142.35 ms` vs `141.37 ms`, means `140.84` vs `140.98 ms`) against symmetrically matched strict-IEEE-754 NEON-intrinsics C (`-O3 -mcpu=native`, zero `-ffast-math`), **1.74x faster** than Scalar-C (`247.90 ms`), and **449.6x faster** than independent Python `scipy.stats.genpareto.fit` (`64,000.2 ms`, 25,411 fits-only without declustering/CIs/backtests).

![evt-silicon benchmark](assets/evt_benchmark.png)

---

## Primary-Source Datasets & Provenance

All raw and derived inputs are SHA-256 pinned in `data/manifest.json` and verified read-only by `scripts/fetch_data.py --verify` (Gate 1 of `scripts/verify.sh`; `fetch_data.py` fails closed on missing/mismatched checksums and refuses to overwrite pins unless `--update-pin` is passed explicitly):

| Dataset | Primary Source | Coverage & Observations | Pinned SHA-256 (`data/manifest.json`) |
| :--- | :--- | :--- | :--- |
| **Danish Fire Insurance** (`danish_fire.csv` / `.bin`) | R `evir::danish` via Rdatasets (`vincentarelbundock.github.io/Rdatasets/csv/evir/danish.csv`; McNeil 1997) | `n = 2,167` claims (1980–1990, M DKK, 1985 prices), $u = 10.0$ ($N_u = 109$), max claim `263.25M` | CSV: `e228b804eda9...`<br>BIN (`17,864 B`): `3c1e124ce2de...` |
| **Kenneth French Daily US Market (`Mkt-RF`)** (`ff_mktrf_daily_1926_2026.csv` / `.bin`) | Kenneth R. French Data Library (`F-F_Research_Data_Factors_daily_CSV.zip`, 202610 CRSP) | `T = 26,360` daily returns (`1926-07-01` to `2026-10-30`, 0 missing), loss $L_t = -(\text{Mkt}-\text{RF})_t$, max loss `17.44%` (`1987-10-19`) | ZIP: `22ddbe90cb8a...`<br>CSV: `396c5b0c1fd6...`<br>BIN (`211,408 B`): `c412be1d2b24...` |

---

## Mathematical Specification

### 1. GPD Log-Likelihood, Smooth $|\xi| \to 0$ Limit & Grimshaw (1993) + 2D Newton MLE
For strictly positive exceedances $y_i = x_i - u > 0$ ($i = 1,\dots,n$) with $M = \max_i y_i$, $z_i = y_i / \beta$, and $t_i = \xi z_i$ (enforcing the finite upper-endpoint constraint $1 + t_i > 0$ for $\xi < 0$):

$$\ell(\xi, \beta) = -n \ln \beta - \sum_{i=1}^n \left[\ln(1 + t_i) + z_i \,\phi_1(t_i)\right], \qquad \phi_1(t) = \frac{\ln(1+t)}{t}$$

$$\frac{\partial \ell}{\partial \xi} = \sum_{i=1}^n \left[z_i^2 \,\phi_2(t_i) - \frac{z_i}{1+t_i}\right], \qquad \frac{\partial \ell}{\partial \beta} = \frac{1}{\beta} \sum_{i=1}^n \frac{z_i - 1}{1 + t_i}$$

$$\frac{\partial^2 \ell}{\partial \xi^2} = \sum_{i=1}^n \left[z_i^3 \,\phi_3(t_i) + \frac{z_i^2}{(1+t_i)^2}\right], \quad \frac{\partial^2 \ell}{\partial \xi \partial \beta} = -\frac{1}{\beta}\sum_{i=1}^n \frac{z_i(z_i - 1)}{(1+t_i)^2}, \quad \frac{\partial^2 \ell}{\partial \beta^2} = \frac{1}{\beta^2}\sum_{i=1}^n \left[1 - \frac{(1+\xi)z_i(2+t_i)}{(1+t_i)^2}\right]$$

where $\phi_1(t)$, $\phi_2(t) = \frac{\ln(1+t) - t/(1+t)}{t^2}$, and $\phi_3(t) = \frac{-2\ln(1+t) + 2t/(1+t) + t^2/(1+t)^2}{t^3}$ switch via NEON `bsl.16b` to degree-11 Horner Taylor polynomials for $|t| < 0.05$ (measured max relative error $< 2 \times 10^{-13}$ for $\phi_3$ and $< 6 \times 10^{-15}$ for $\phi_1, \phi_2$ across the entire $t > -1$ domain), eliminating $0/0$ cancellation as $|\xi| \to 0$.

- **Stage 1 (Scale-Invariant Two-Sign Grimshaw 1993 1D Profile Reduction):** Letting $s = (\xi/\beta) M \in (-1, \infty)$ and $\tilde{z}_i = y_i / M \in (0, 1]$, conditional profiling gives $\hat{\xi}(s) = S_L(s) = \frac{1}{n}\sum \ln(1 + s\tilde{z}_i)$ and $\hat{\beta}(s) = M S_L(s)/s$, reducing the 2D MLE to the 1D root equation $h(s) = A(s)(1 + S_L(s)) - 1 = 0$ where $A(s) = \frac{1}{n}\sum (1 + s\tilde{z}_i)^{-1}$. Both signs of $s$ are explored: the heavy-tail branch ($s > 0$, bracketed directly when $d_0 = \frac{1}{2}\overline{\tilde{z}^2} - \overline{\tilde{z}}^2 > 0$ and probed at $\{0.05, 0.25, 1.0, 4.0\}$ otherwise) and the bounded-tail branch ($s \in (-1, 0)$, scanned across all crossings of a 24-point log-clustered grid when $d_0 \le 0$ or when probes $\{-0.98, -0.75, -0.25\}$ dip $\le 0$), keeping the candidate with highest log-likelihood after safeguarded Newton-bisection to $|h(s)| < 10^{-14}$.
- **Stage 2 (Exact 2D Safeguarded Newton-Raphson Polish & Convergence Gate):** Polishes $(\hat{\xi}, \hat{\beta})$ using the exact analytical score and observed information $J = -H$ to scale-invariant gradient norm $\|\nabla_{(\xi, \ln\beta)} \ell\|_2 = \sqrt{(\partial\ell/\partial\xi)^2 + (\beta\,\partial\ell/\partial\beta)^2} < 10^{-12}$, simultaneously yielding $\widehat{\operatorname{Cov}}(\hat{\xi}, \hat{\beta}) = J^{-1}$. Main fits that fail to reach a finite stationary point ($\|\nabla_{(\xi, \ln\beta)} \ell\|_2 > 10^{-6}$, e.g. boundary-degenerate light-tailed small samples with no interior MLE) exit cleanly with code `12` (`EXIT_SOLVER_FAIL`).

### 2. Closed-Form POT $\text{VaR}_\alpha$, $\text{ES}_\alpha$, Delta-Method SEs & Profile-Likelihood CIs
With empirical exceedance probability $\hat{p}_u = N_u / N$, $q_{\text{ratio}} = \hat{p}_u / (1 - \alpha)$, $L = \ln(q_{\text{ratio}})$, and $w = \hat{\xi} L$ (guarded strictly to $q_{\text{ratio}} > 1$, i.e. $\alpha > 1 - \hat{p}_u$; quantiles below the threshold $u$ emit `NaN` rather than extrapolating into the unidentified distribution body):

$$\widehat{\text{VaR}}_\alpha = u + \hat{\beta} L \frac{e^w - 1}{w}, \qquad \widehat{\text{ES}}_\alpha = \begin{cases} u + \dfrac{(\widehat{\text{VaR}}_\alpha - u) + \hat{\beta}}{1 - \hat{\xi}}, & \hat{\xi} < 1 \\ +\infty, & \hat{\xi} \ge 1 \end{cases}$$

When $\hat{\xi} \ge 1$, the first moment of the GPD diverges; all three native engines explicitly emit `+Inf` for $\widehat{\text{ES}}_\alpha$ and `NaN` for $\operatorname{SE}(\widehat{\text{ES}}_\alpha)$ (verified directly in `tests/test_parity.py`). Standard errors use the 3-parameter Delta method combining $\operatorname{Var}(\hat{p}_u) = \hat{p}_u(1-\hat{p}_u)/N$ with $J^{-1}$. Static fits additionally compute asymmetric **Profile-Likelihood 95% CIs** $\{v : 2(\ell_{\max} - \max_\xi \ell(\xi, \beta(\xi; v))) \le \chi^2_{1,0.95}\}$ holding $\hat{p}_u$ fixed (conditioning on the empirical exceedance rate, whereas Delta-method SEs include $\operatorname{Var}(\hat{p}_u)$).

### 3. Rolling Out-of-Sample Backtesting (Zero Look-Ahead Bias)
On each out-of-sample day $t = W, \dots, T-1$ ($W = 1,000$ trailing days, $N_{\text{oos}} = 25,360$), a sorted sliding window maintained in $O(W)$ L1-cache NEON shifts extracts the strict exceedances over $u_t = L_{(W - 1 - 100)}$, fits GPD MLE, and evaluates realized loss $L_t$ against $\widehat{\text{VaR}}_{\alpha,t}$ and $\widehat{\text{ES}}_{\alpha,t}$ for $\alpha \in \{0.99, 0.995\}$ alongside an overflow-safe scaled/median-shifted Rolling Gaussian benchmark (post-compute finiteness checked):
- **Kupiec (1995) POF ($\text{LR}_{\text{uc}} \sim \chi^2_1$):** Tests unconditional exception frequency $\hat{\pi} = X/N_{\text{oos}}$ against $p = 1 - \alpha$.
- **Christoffersen (1998) Independence ($\text{LR}_{\text{ind}} \sim \chi^2_1$) & Conditional Coverage ($\text{LR}_{\text{cc}} = \text{LR}_{\text{uc}} + \text{LR}_{\text{ind}} \sim \chi^2_2$):** Tests first-order Markov clustering across $(n_{00}, n_{01}, n_{10}, n_{11})$.
- **Acerbi-Szekely (2014) ES Point Statistics:** $Z_1 = 1 - \frac{1}{X}\sum_{I_t=1} \frac{L_t}{\widehat{\text{ES}}_{\alpha,t}}$ (conditional on hits) and $Z_2 = 1 - \frac{1}{N_{\text{oos}}(1-\alpha)}\sum_t \frac{L_t I_t}{\widehat{\text{ES}}_{\alpha,t}}$ (unconditional; $\mathbb{E}[Z_1] = \mathbb{E}[Z_2] = 0$ under $H_0$, negative values indicate ES underestimation; reported as point test statistics without analytic p-values since finite-sample critical values require Monte Carlo simulation).
- **Backtest Fallback & Edge Semantics:** Under ordered IEEE-754 comparison (`L_t > VaR_t`), a `NaN` VaR counts as a non-hit; rolling windows with fewer than 5 strict exceedances above $u_t$ fall back to $\widehat{\text{VaR}} = \widehat{\text{ES}} = u_t$; non-converged rolling windows emit `NaN` VaR/ES; any hit with $\widehat{\text{ES}}_{\alpha,t} \le 0$ or `NaN` poisons $Z_1 = Z_2 = \text{NaN}$ rather than contributing a zero ratio.

---

## Verified ARM64+NEON Machine Code (`otool -tvj dist/evt_arm64`)

`dist/evt_arm64` contains **3,860** raw 32-bit instructions: **`15,440 B`** `__text` + **`2,736 B`** `__const` = **`18,176 B`** payload (**`33,142 B`** signed Mach-O file including 16 KiB segment page alignment and inline SHA-256 `LC_CODE_SIGNATURE`; SHA-256 `7af8f7c4d55a...`). It emits **392** genuine 128-bit NEON `.2d` vector opcodes (`fmla.2d`, `fmls.2d`, `fadd.2d`, `fsub.2d`, `fmul.2d`, `fdiv.2d`, `fabs.2d`, `fcmge.2d`, `fcmgt.2d`, `bsl.16b`, `movi.2d`, `sshr.2d`, `shl.2d`, `scvtf.2d`, `frintn.2d`, `fcvtns.2d`, `dup.2d`, `faddp.2d`). Verbatim `otool -tvj` excerpt from `_exp_2d`, `_ln_2d`, `_log1p_2d`, `_lower_bound_f64`, `_gpd_eval_ll_grad_hess`, and hardware timing:

| Address | Raw Hex | Disassembled ARM64+NEON Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x1000028a0` | `4f7f0461` | `sshr.2d v1, v3, #0x1` | Split-$k$ exponent halving ($k_1 = k \gg 1$) for full-range `exp_2d` |
| `0x1000028ec` | `6ee0e425` | `fcmgt.2d v5, v1, v0` | Branchless subnormal mask ($x < 2^{-1022}$) for $2^{54}$ scaling in `ln_2d` |
| `0x10000291c` | `4f4c0464` | `sshr.2d v4, v3, #0x34` | Extract signed IEEE-754 exponent $k$ for `ln_2d` |
| `0x100002948` | `4e61cc43` | `fmla.2d v3, v2, v1` | Degree-19 odd Taylor Horner step (`1 + w*(1/3 + ...)`) |
| `0x100002abc` | `4ee0f8e1` | `fabs.2d v1, v7` | $|t|$ for cancellation-free leaf `log1p_2d` regime blend |
| `0x100002ac8` | `6e601d02` | `bsl.16b v2, v8, v0` | Branch-free select: $s = t/(2+t)$ series vs inline normal `ln(1+t)` |
| `0x100002ad4` | `6e621ce0` | `bsl.16b v0, v7, v2` | Subnormal-safe tiny-$|t| < 10^{-16}$ exact identity ($\ln(1+t) = t$) |
| `0x100002da8` | `9a844063` | `csel x3, x3, x4, mi` | Branchless binary search bound update in `_lower_bound_f64` |
| `0x100002f10` | `6f00e410` | `movi.2d v16, #0000000000000000` | Zero-latency register-rename accumulator zeroing |
| `0x100002f8c` | `6ee0e77d` | `fcmgt.2d v29, v27, v0` | Smooth $|t| < 0.05$ mask for degree-11 GPD `phi1/phi2/phi3` |
| `0x100002f94` | `6e6b1f21` | `bsl.16b v1, v25, v11` | Safe denominator `t_safe = (small ? 1.0 : t)` |
| `0x1000022d0` | `d53be041` | `mrs x1, CNTVCT_EL0` | Hardware virtual timer counter read |
| `0x1000022d4` | `d53be002` | `mrs x2, CNTFRQ_EL0` | Live counter frequency read (`24 MHz` vs `1 GHz` SDK) |

### Shipped-Binary Transcendental ULP Audit (`FLAG_MATH_SELFTEST`, 10,032 points incl. Subnormals & Full `exp` Range)

Measured directly on the shipped `dist/evt_arm64` binary against IEEE-754 `math.log`, `math.log1p`, and `math.exp` across normals `[1e-15, 1e12]`, `(-1, 0)`, `[-0.25, 0.25]`, subnormals down to `5e-324` (`2^-1074`), `DBL_MAX` (`1.7977e308`), and full finite `exp` range `[-745.1332, +709.7827]` (plus exact `+Inf` overflow and `0.0` underflow verified in `tests/test_parity.py`):

| NEON Routine | Points Tested | Max ULP Error | Max Relative Error |
| :--- | ---: | ---: | ---: |
| `_ln_2d` | 7,018 | **2 ULP** | `3.95e-16` |
| `_log1p_2d` | 9,076 | **3 ULP** | `5.07e-16` |
| `_exp_2d` | 9,267 | **2 ULP** | `3.14e-16` |

**Mach-O & Timer Notes:**
- `otool -L dist/evt_arm64` lists `/usr/lib/libSystem.B.dylib` solely because macOS `dyld` mandates it on every Mach-O executable; `nm -u dist/evt_arm64` exits 0 with zero undefined symbols.
- `dist/evt_arm64` (macOS 14.0 `LC_BUILD_VERSION`) reads `CNTFRQ_EL0 = 24,000,000 Hz`, while `clang-21` C baselines read `CNTFRQ_EL0 = 1,000,000,000 Hz`. All three binaries query `CNTFRQ_EL0` dynamically, exclude fixed-header `[0..1023]` packing and allocations from the timed region identically, and convert ticks using overflow-safe `sec * 1e9 + (rem * 1e9) / freq`. Subprocess `time.perf_counter()` wall-clock cross-checks confirm matching `~3.4–3.6 ms` launch + I/O overhead across both clock domains.

---

## Benchmarks & FP64 Parity (Apple M5 Max)

All native benchmarks run **15 interleaved equal-rep trials** (rotating engine order on every rep after **6 warm-up passes**) with **100% matched algorithms** (identical two-sign Grimshaw search, identical 3-regime `|s|` fast-path dispatch, matched normal-domain Even-Odd Split Horner `log1p`, matched 4-wide loops, strict IEEE-754 `-O3 -mcpu=native` with zero `-ffast-math`, identical binary payloads, and identically aligned compute-only `CNTVCT_EL0` timer boundaries excluding allocations and fixed-header packing). Python runs with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`.

### Workload A: Kenneth French 100-Year Rolling Backtest (`25,412` GPD fits: `25,360` rolling + `50` thresholds + main + decluster)

| Engine | Workload Scope | Median (ms) | Mean (ms) | Stdev (ms) | Throughput (fits/s) | Relative to ARM64 | Binary Size | `.2d` Ops | Reps |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NEON-Intrinsics C** (`-O3 -mcpu=native`, strict IEEE-754) | Full (`25,412` fits + decluster + CIs + 4 backtests) | **141.37** | 140.98 | 1.68 | **179,755** | **0.993x (1.01x faster, tie)** | 51,512 B | 949 | 15 |
| **Raw ARM64+NEON** (`dist/evt_arm64`, 0 libc) | Full (`25,412` fits + decluster + CIs + 4 backtests) | 142.35 | **140.84** | 1.81 | 178,523 | 1.000x (baseline) | **33,142 B** | 392 | 15 |
| **Scalar-C** (`-O3 -fno-tree-vectorize -mcpu=native`) | Full (`25,412` fits + decluster + CIs + 4 backtests) | 247.90 | 251.65 | 13.06 | 102,510 | 1.74x slower | 51,336 B | 123 | 15 |
| **Python SciPy** (`scipy.stats.genpareto.fit`) | Fits-only (`25,411` fits, no decluster/VaR/ES/CIs/BT) | 64,000.21 | 64,000.21 | — | 397 | 449.61x slower | — | — | 1 |

### Workload B: Danish Fire Insurance (`n = 2,167`, `u = 10`, `50` thresholds + decluster + Profile-Likelihood CIs)

| Engine | Workload Scope | Median (ms) | Mean (ms) | Stdev (ms) | Relative to ARM64 | Reps |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **NEON-Intrinsics C** (`-O3 -mcpu=native`) | Full (`52` fits + decluster + Profile CIs) | **1.112** | 1.099 | 0.025 | **1.03x faster** | 15 |
| **Raw ARM64+NEON** (`dist/evt_arm64`) | Full (`52` fits + decluster + Profile CIs) | 1.141 | 1.124 | 0.027 | 1.00x (baseline) | 15 |
| **Scalar-C** (`-O3 -fno-tree-vectorize -mcpu=native`) | Full (`52` fits + decluster + Profile CIs) | 1.540 | 1.519 | 0.032 | 1.35x slower | 15 |
| **Python SciPy** (`scipy.stats.genpareto.fit`) | Fits-only (`51` fits, no decluster/CIs) | 113.290 | 113.912 | 1.293 | 99.31x slower | 3 |

### Dynamically Computed FP64 Parity Audit (`data/benchmark_results.json`, Strict NaN/Inf Mask Check First)

| Verification Target | Reference Oracle | Max Error | Parity Class |
| :--- | :--- | ---: | :---: |
| Danish fixed-$(\xi=0.5, \beta=7.0)$ $\ell, \nabla\ell, H$ | Independent `scipy.stats.genpareto.logpdf` + analytical | `5.68e-14` (abs) | **A** (`< 1e-13`) |
| Ken French fixed-$(\xi=0.2, \beta=0.0075)$ $\ell, \nabla\ell, H$ | Independent `scipy.stats.genpareto.logpdf` + analytical | `2.34e-15` (rel) | **A** (`< 1e-13`) |
| Danish GPD MLE $(\hat{\xi}, \hat{\beta}, \ell)$ | Independent SciPy `genpareto.fit` + BFGS polish | `6.22e-15` (abs) | **A** (`< 1e-13`) |
| Ken French GPD MLE $(\hat{\xi}, \hat{\beta}, \ell)$ | Independent SciPy `genpareto.fit` + BFGS polish | `1.09e-11` (abs on $\ell$; `1.99e-13` rel) | **B** (`< 1e-10`) |
| 25,360-Day OOS Series (`202,880` values) | Matched NEON-C / Scalar-C | `2.64e-14` / `3.01e-14` | **A** (`< 1e-13`) |
| 50-Threshold Stability Sweep | Matched NEON-C | `3.00e-15` | **A** (`< 1e-13`) |
| All 4 Backtests (`evt`/`norm` at 99% & 99.5%) LR & Acerbi | Independent Python analytical oracle | `9.09e-13` (abs; `1.94e-15` rel on `468.07`) | **B** (`< 1e-10`) |

---

## Empirical Quantitative Finance & Actuarial Findings

### 1. Danish Fire Insurance (`n = 2,167`, Canonical McNeil 1997 $u = 10\text{M DKK}$, $N_u = 109$)
- **GPD MLE:** $\hat{\xi} = 0.4970 \pm 0.1363$, $\hat{\beta} = 6.9755 \pm 1.1135$, modified scale $\hat{\beta}^* = 2.0056$, $\ell = -374.892990$.
- **Tail Risk & Asymmetry:** `VaR 99% = 27.29M` (symmetric Delta 95% CI `[21.76M, 32.82M]` vs **asymmetric fixed-$\hat{p}_u$ Profile-Likelihood 95% CI `[23.28M, 33.21M]`**), `ES 99% = 58.24M ± 14.98M`; `VaR 99.5% = 40.17M` (**Profile-Likelihood 95% CI `[32.46M, 54.63M]`** — upper tail width `14.46M` is nearly double the lower width `7.71M`), `ES 99.5% = 83.85M ± 27.06M`.
- **Runs Declustering (`r = 5`):** `84` clusters out of `109` exceedances ($\hat{\theta} = 0.7706$), yielding $\hat{\xi}_{\text{decl}} = 0.4877$ and `ES 99% = 58.96M` — modest clustering compared to equities.

### 2. Kenneth French 100-Year US Equity Tail Risk (`1926-07-01` to `2026-10-30`, `25,360` OOS Days)
- **Full-Sample P90 ($u = 1.04\%$, $N_u = 2,620$):** $\hat{\xi} = 0.1767 \pm 0.0223$, $\hat{\beta} = 0.7395\%$, `VaR 99% = 3.13%` (Profile 95% CI `[3.04%, 3.24%]`), `ES 99% = 4.48%`, `VaR 99.5% = 3.95%`, `ES 99.5% = 5.48%`.
- **Strong Volatility Clustering (`r = 5` trading days):** Runs declustering identifies `1,030` clusters from `2,620` exceedances — an **extremal index of $\hat{\theta} = 0.3931$** (`2.54` exceedances per cluster = $1/\hat{\theta}$; **`4.74`-day** mean inclusive cluster span from first to last exceedance) with steeper cluster-maxima tail index $\hat{\xi}_{\text{decl}} = 0.2025$.
- **100-Year Out-of-Sample Backtest (`1929-11-12` to `2026-10-30`, `W = 1,000`, rolling $\hat{\xi}_t \in [-0.2683, +0.5150]$, mean `0.0730`, `0` infinite-ES days; Panel B plots `2,575` sampled days = every 10th day + top 40 losses):**

| Model & Confidence | Hits $X$ (Rate) | Nominal | $(n_{00}, n_{01}, n_{10}, n_{11})$ | Kupiec $\text{LR}_{\text{uc}}$ ($p$) | Christoffersen $\text{LR}_{\text{ind}}$ ($p$) | $\text{LR}_{\text{cc}}$ ($p$) | Acerbi $Z_1$ | Acerbi $Z_2$ |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **Rolling EVT-GPD 99%** | **307** (`1.211%`) | `1.000%` | `(24775, 277, 278, 29)` | **10.64** (`1.1e-3`) | 73.13 (`1.2e-17`) | **83.78** (`6.4e-19`) | **-0.0758** | **-0.3024** |
| **Rolling Gaussian 99%** | 542 (`2.137%`) | `1.000%` | `(24336, 481, 482, 60)` | 249.83 (`2.8e-56`) | 109.95 (`1.0e-25`) | 359.78 (`7.5e-79`) | -0.2881 | -1.7530 |
| **Rolling EVT-GPD 99.5%** | **177** (`0.698%`) | `0.500%` | `(25019, 163, 164, 13)` | **17.77** (`2.5e-5`) | 39.42 (`3.4e-10`) | **57.19** (`3.8e-13`) | **-0.0821** | **-0.5105** |
| **Rolling Gaussian 99.5%** | 405 (`1.597%`) | `0.500%` | `(24589, 365, 366, 39)` | 387.31 (`3.2e-86`) | 80.76 (`2.6e-19`) | 468.07 (`2.3e-102`) | -0.3018 | -3.1578 |

- **Takeaway (Including Honest Backtest Rejection):** Unconditional POT-GPD applied directly to raw daily returns **fails both Kupiec unconditional coverage and Christoffersen conditional coverage** at both confidence levels (`p_uc = 1.1e-3` at 99%, `p_uc = 2.5e-5` at 99.5%; `p_cc = 6.4e-19` at 99%, `p_cc = 3.8e-13` at 99.5%) because slow-moving 1,000-day trailing windows cannot react instantaneously to volatility regime shifts (`n11 = 29` consecutive 99% hits vs `3.7` expected under i.i.d.). Relative to the Rolling Gaussian baseline, POT-GPD still cuts Kupiec $\text{LR}_{\text{uc}}$ by **23.5x** at 99% and **21.8x** at 99.5% and shrinks conditional ES severity underestimation $|Z_1|$ by **3.8x** (`-0.288 -> -0.076`; $Z_1, Z_2$ are reported as point statistics without analytic p-values), confirming that both heavy-tailed GPD modeling AND volatility filtering (GARCH-EVT) are required for passing regulatory backtests.

---

## Reproducing & Running Local Verification

```bash
# Run all 6 hardened local gates (read-only manifest SHA-256 verification, ARM64 + C rebuild,
# disassembly safety/x18/reg-31/TOCTOU/leak audit, FP64 parity + subnormal/full-range ULP +
# xi->0 / xi<0 / xi>=1 / below-threshold / 1e160 / zero-ES stress + exact exit-code suite,
# ruff lint + zero-workflow check, benchmark/README/PNG receipt consistency audit):
./scripts/verify.sh

# Re-run interleaved benchmarks and regenerate assets/evt_benchmark.png:
python3 scripts/benchmark.py --native-reps 15 --warmup 6 --python-reps 3 --scipy-ff-reps 1
python3 scripts/plot_benchmark.py
```

---

## Scope, Limitations & Where We Lose

1. **Unconditional Raw-Return POT-GPD Fails Regulatory Backtests (Volatility Clustering):** Unconditional POT assumes i.i.d. exceedances. As our own empirical backtest demonstrates plainly on 100 years of `Mkt-RF`, raw-return POT-GPD **is rejected** by Kupiec POF ($p = 1.1 \times 10^{-3}$ at 99%, $p = 2.5 \times 10^{-5}$ at 99.5%), Christoffersen independence ($\text{LR}_{\text{ind}} = 73.13$, $p = 1.2 \times 10^{-17}$), and conditional coverage ($\text{LR}_{\text{cc}} = 83.78$, $p = 6.4 \times 10^{-19}$), mirroring strong cluster dependence ($\hat{\theta} = 0.3931$, 4.74-day mean inclusive span). For production financial risk desks, unconditional POT must be combined with **McNeil & Frey (2000) two-stage GARCH-EVT** (filtering returns via AR(1)-GARCH(1,1) first, then applying POT-GPD to standardized i.i.d. innovations $z_t = \epsilon_t / \sigma_t$). Additionally, Acerbi-Szekely $Z_1$ and $Z_2$ are reported without analytic p-values.
2. **Matched Performance Parity vs NEON-C (Both Workloads):** Once both ARM64 and strict-IEEE-754 NEON-C (`-O3 -mcpu=native`, zero `-ffast-math`) share identical 3-regime `|s|` fast-path dispatch, normal-domain Even-Odd Split Horner `log1p`, 4-wide loops, branchless binary search/heapsort, and aligned timer boundaries, Raw ARM64+NEON and NEON-C finish in a **statistical tie (`0.993x` median: `142.35 ms` vs `141.37 ms`; means `140.84` vs `140.98 ms`)** on the 25,412-fit Ken French rolling workload. On the smaller Danish Fire static workload (`1.141 ms` ARM64 vs `1.112 ms` NEON-C), `clang` retains a **1.03x** edge because runtime is dominated by the 40-step Profile-Likelihood CI bisection inside `_gpd_eval_ll_grad_hess`, where `clang` inlines `neon_log1p_2d` directly into the Hessian loop.
3. **Threshold Selection Bias, Fixed-$\hat{p}_u$ Profile CIs & Asymptotic Regularity ($\xi \le -0.5$, $\xi \ge 1$):** POT estimates carry an unavoidable bias–variance tradeoff in threshold $u$ (visualized across 50 thresholds `P80`–`P98` in Panel A). Regular MLE asymptotic normality requires $\xi > -0.5$ (Smith 1985), Profile-Likelihood CIs hold $\hat{p}_u$ fixed, quantiles $\alpha \le 1 - \hat{p}_u$ emit `NaN` (no body extrapolation), and Expected Shortfall is infinite whenever $\xi \ge 1$ (`+Inf` ES and `NaN` `se_es`).
4. **Platform, Bounds, TOCTOU-Safe Output & Deterministic Exit Codes:** `dist/evt_arm64` targets Apple Silicon macOS (Mach-O + direct XNU `svc #0x80` syscalls; C baselines include portable `#if defined(__aarch64__)` guards). All three native binaries open the output file WITHOUT `O_TRUNC` (`O_WRONLY | O_CREAT`), `fstat` the open descriptor (failing closed on error), verify `(st_dev, st_ino)` does not alias the open input, and only then `ftruncate(fd, 0)` on regular files. Problem bounds are capped at `20 <= n_obs <= 100,000`, `n_thresh <= 64`, `roll_win >= 20`, `decluster_run <= 100`. Deterministic exit codes across all three binaries: `1` (bad argc), `2` (I/O or `<128 B` file), `3` (bad magic/version/flags/bounds/size/NaN/`±Inf`/invalid parameter), `4` (output open/fstat failure or `(st_dev, st_ino)` input==output aliasing before any truncation), `5` (truncate/write error), `6` (allocation failure), `11` (`<5` exceedances or zero max exceedance), and `12` (solver non-convergence $\|\nabla_{(\xi,\ln\beta)}\ell\|_2 > 10^{-6}$ or non-finite rolling Gaussian forecast overflow).

---

## References

- Acerbi, C., & Szekely, B. (2014). Back-testing Expected Shortfall. *Risk*, 27(11), 76–81.
- Balkema, A. A., & de Haan, L. (1974). Residual life time at great age. *The Annals of Probability*, 2(5), 792–804.
- Christoffersen, P. F. (1998). Evaluating Interval Forecasts. *International Economic Review*, 39(4), 841–862.
- Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer.
- Embrechts, P., Klüppelberg, C., & Mikosch, T. (1997). *Modelling Extremal Events for Insurance and Finance*. Springer.
- French, K. R. (2026). *Fama/French 3 Factors (Daily)*. Kenneth R. French Data Library, Tuck School of Business at Dartmouth.
- Grimshaw, S. D. (1993). Computing Maximum Likelihood Estimates for the Generalized Pareto Distribution. *Technometrics*, 35(2), 185–191.
- Kupiec, P. H. (1995). Techniques for Verifying the Accuracy of Risk Measurement Models. *The Journal of Derivatives*, 3(2), 73–84.
- McNeil, A. J. (1997). Estimating the Tails of Loss Severity Distributions Using Extreme Value Theory. *ASTIN Bulletin*, 27(1), 117–137.
- McNeil, A. J., & Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach. *Journal of Empirical Finance*, 7(3–4), 271–300.
- Pickands, J. (1975). Statistical Inference Using Extreme Order Statistics. *The Annals of Statistics*, 3(1), 119–131.
- Smith, R. L. (1985). Maximum likelihood estimation in a class of nonregular cases. *Biometrika*, 72(1), 67–90.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (evt-silicon):** **No for general production (`0.993×`, exact statistical tie vs symmetrically matched strict-IEEE-754 NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Virtual tie (`142.35 ms` vs `141.37 ms` median; `140.84` vs `140.98 ms` mean on Apple M5 Max) vs matched NEON-C; the staggering 450× speedup over SciPy comes from Grimshaw 1D profiling + NEON `log1p`/div, which Rust/C captures at 100% parity. Virtually all of the speedup over scalar C (`1.74×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `33,142 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Ken French 100-Yr Rolling EVT (25,412 GPD fits + backtests)`) | `142.35 ms` (`1.000×`) | **`141.37 ms`** (**`0.993×`**, tie) | `247.90 ms` (`1.74×`) | 64,000.2 ms (`449.6×` vs SciPy genpareto.fit) |
| **Binary Footprint & Imports** | **`33,142 B`**, `642` NEON/Q ops (`392` `.2d`), **`0` libc/libm imports** | `51,512 B` (`clang`/LLVM; same backend as `rustc`) | `51,336 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Field | Measured Value (Apple M5 Max, `clang-21 -O3 -mcpu=native`, Strict IEEE-754) |
| :--- | :--- |
| **`arm64_ms`** | `142.35 ms` (15-rep interleaved median; mean `140.84 ms`, min `137.84 ms`, `CNTVCT_EL0`) |
| **`fair_c_ms`** | `141.37 ms` (15-rep interleaved median; mean `140.98 ms`, min `138.04 ms`, `CNTVCT_EL0`) |
| **`live_ratio`** (`fair_c_ms / arm64_ms`) | **`0.993x`** (`0.9931x`, exact statistical tie within 0.7% median / 0.1% mean) |
| **`prior_ratio`** (Apple M5) | `1.019x` (`1.02x`: `153.21 ms / 150.40 ms`) |
| **`handicap_fixed`** | Symmetric: ARM64 branchless `csel`/`csinc`/`fcsel` binary search & heapsort, `movi.2d #0`, 1-branch hot loops, leaf Even-Odd Split Horner `_log1p_2d`; NEON-C `restrict`, `neon_ln_normal_2d` (eliminating dead subnormal check & 4-vector stack spills), matched Even-Odd Split Horner & 4-wide loops |
| **`c_ffast_math_check`** | PASS — zero `-ffast-math` / `-Ofast`; strict IEEE-754 FP64 (`clang -O3 -mcpu=native -Wall -Wextra -Werror`) |
| **`verdict`** | **STATISTICAL TIE (`0.993x`, Class-A FP64 parity `2.64e-14`, ULP `2/3/2`)** — Rust/C with NEON intrinsics matches raw ARM64 machine code on Apple M5 Max |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
