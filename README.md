![evt-silicon header](assets/header.jpg)

# `evt-silicon`

**Extreme Value Theory (EVT) Peaks-over-Threshold (POT) Generalized Pareto Distribution (GPD) Tail-Risk Engine — Grimshaw (1993) Profile MLE + Safeguarded 2D Newton-Raphson Polish, Closed-Form VaR & Expected Shortfall with Delta-Method & Profile-Likelihood 95% CIs, 50-Threshold Stability Sweep, Runs Declustering, and 100-Year Rolling Out-of-Sample Backtesting (Kupiec POF, Christoffersen Independence/Conditional Coverage, Acerbi-Szekely ES) in Raw ARM64+NEON Machine Code.**

`dist/evt_arm64` is a **33,142-byte** standalone macOS ARM64 Mach-O executable emitted directly from raw 32-bit AArch64/NEON instruction words in Python (`silicon/build_evt.py`) — **zero C compiler, zero assembler, zero linker, zero `libc`/`libm` imports** (`nm -u` exits 0 with empty output; direct XNU `svc #0x80` syscalls and inline SHA-256 `LC_CODE_SIGNATURE`).

Across **two canonical primary-source benchmarks** (zero mock data):
1. **Danish Fire Insurance Claims (`n = 2,167`, 1980–1990, McNeil 1997 / Embrechts-Klüppelberg-Mikosch):** Reproduces McNeil's exact $u = 10\text{M DKK}$ GPD MLE ($\hat{\xi} = 0.4970 \pm 0.1363$, $\hat{\beta} = 6.9755$, $\ell = -374.892990$, $\|\nabla\ell\| = 3.60 \times 10^{-14}$), asymmetric Profile-Likelihood 95% CIs (`VaR 99% = 27.29M [23.28M, 33.21M]`, `VaR 99.5% = 40.17M [32.46M, 54.63M]`), `ES 99% = 58.24M`, `ES 99.5% = 83.85M`, runs declustering ($\hat{\theta} = 0.7706$), and a 50-threshold stability & mean-excess sweep (`P80`–`P98`) in **1.20 ms** on Apple M5.
2. **Kenneth R. French Daily US Market Factor `Mkt-RF` (`1926-07-01` to `2026-10-30`, `T = 26,360` trading days):** Runs the full-sample P90 POT fit + Profile-Likelihood CIs + runs declustering ($\hat{\theta} = 0.3931$, 1,030 clusters across 2,620 exceedances) + 50-threshold stability sweep + a **25,360-day rolling out-of-sample daily backtest** (`W = 1,000`-day trailing window, zero look-ahead bias, `25,412` total GPD fits + daily Rolling Gaussian benchmark + Kupiec `LR_uc`, Christoffersen `LR_ind`/`LR_cc`, and Acerbi-Szekely `Z1`/`Z2`) in **111.11 ms** (`228,712 fits/sec`) — **1.09x faster** than explicit NEON-intrinsics C (`120.93 ms`), **1.65x faster** than Scalar-C (`183.75 ms`), and **698.6x faster** than independent Python `scipy.stats.genpareto.fit` (`77,625.9 ms`).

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

where $\phi_1(t)$, $\phi_2(t) = \frac{\ln(1+t) - t/(1+t)}{t^2}$, and $\phi_3(t) = \frac{-2\ln(1+t) + 2t/(1+t) + t^2/(1+t)^2}{t^3}$ switch branchlessly via NEON `bsl.16b` to degree-5 Horner Taylor polynomials for $|t| < 10^{-3}$ (truncation error $< 10^{-18}$), eliminating $0/0$ cancellation as $|\xi| \to 0$.

- **Stage 1 (Scale-Invariant Grimshaw 1993 1D Profile Reduction):** Letting $s = (\xi/\beta) M \in (-1, \infty)$ and $\tilde{z}_i = y_i / M \in (0, 1]$, conditional profiling gives $\hat{\xi}(s) = S_L(s) = \frac{1}{n}\sum \ln(1 + s\tilde{z}_i)$ and $\hat{\beta}(s) = M S_L(s)/s$, reducing the 2D MLE to the 1D root equation $h(s) = A(s)(1 + S_L(s)) - 1 = 0$ where $A(s) = \frac{1}{n}\sum (1 + s\tilde{z}_i)^{-1}$. The sign of $d_0 = \frac{1}{2}\overline{\tilde{z}^2} - \overline{\tilde{z}}^2$ routes directly to the heavy-tail branch ($s > 0$) or the bounded-tail branch ($s \in (-1, 0)$ scanned on a 24-point log-clustered grid), refined by safeguarded Newton-bisection to $|h(s)| < 10^{-14}$.
- **Stage 2 (Exact 2D Safeguarded Newton-Raphson Polish):** Polishes $(\hat{\xi}, \hat{\beta})$ using the exact analytical score and observed information $J = -H$ to $\|\nabla \ell\| < 10^{-12}$, simultaneously yielding $\widehat{\operatorname{Cov}}(\hat{\xi}, \hat{\beta}) = J^{-1}$.

### 2. Closed-Form POT $\text{VaR}_\alpha$, $\text{ES}_\alpha$, Delta-Method & Profile-Likelihood CIs
With empirical exceedance probability $\hat{p}_u = N_u / N$, $L = \ln(\hat{p}_u / (1 - \alpha))$, and $w = \hat{\xi} L$:

$$\widehat{\text{VaR}}_\alpha = u + \hat{\beta} L \frac{e^w - 1}{w}, \qquad \widehat{\text{ES}}_\alpha = \begin{cases} u + \dfrac{(\widehat{\text{VaR}}_\alpha - u) + \hat{\beta}}{1 - \hat{\xi}}, & \hat{\xi} < 1 \\ +\infty, & \hat{\xi} \ge 1 \end{cases}$$

When $\hat{\xi} \ge 1$, the first moment of the GPD diverges; all three native engines explicitly emit `+Inf` for $\widehat{\text{ES}}_\alpha$ and `NaN` for $\operatorname{SE}(\widehat{\text{ES}}_\alpha)$ (verified directly in `tests/test_parity.py`). Standard errors use the 3-parameter Delta method combining $\operatorname{Var}(\hat{p}_u) = \hat{p}_u(1-\hat{p}_u)/N$ with $J^{-1}$, and static fits additionally compute exact asymmetric **Profile-Likelihood 95% CIs** $\{v : 2(\ell_{\max} - \max_\xi \ell(\xi, \beta(\xi; v))) \le \chi^2_{1,0.95}\}$.

### 3. Rolling Out-of-Sample Backtesting (Zero Look-Ahead Bias)
On each out-of-sample day $t = W, \dots, T-1$ ($W = 1,000$ trailing days, $N_{\text{oos}} = 25,360$), a sorted sliding window maintained in $O(W)$ L1-cache NEON shifts extracts the strict exceedances over $u_t = L_{(W - 1 - 100)}$, fits GPD MLE, and evaluates realized loss $L_t$ against $\widehat{\text{VaR}}_{\alpha,t}$ and $\widehat{\text{ES}}_{\alpha,t}$ for $\alpha \in \{0.99, 0.995\}$ alongside a Rolling Gaussian benchmark:
- **Kupiec (1995) POF ($\text{LR}_{\text{uc}} \sim \chi^2_1$):** Tests unconditional exception frequency $\hat{\pi} = X/N_{\text{oos}}$ against $p = 1 - \alpha$.
- **Christoffersen (1998) Independence ($\text{LR}_{\text{ind}} \sim \chi^2_1$) & Conditional Coverage ($\text{LR}_{\text{cc}} = \text{LR}_{\text{uc}} + \text{LR}_{\text{ind}} \sim \chi^2_2$):** Tests first-order Markov clustering across $(n_{00}, n_{01}, n_{10}, n_{11})$.
- **Acerbi-Szekely (2014) ES Tests:** $Z_1 = 1 - \frac{1}{X}\sum_{I_t=1} \frac{L_t}{\widehat{\text{ES}}_{\alpha,t}}$ (conditional on hits) and $Z_2 = 1 - \frac{1}{N_{\text{oos}}(1-\alpha)}\sum_t \frac{L_t I_t}{\widehat{\text{ES}}_{\alpha,t}}$ (unconditional; $\mathbb{E}[Z_1] = \mathbb{E}[Z_2] = 0$ under $H_0$, negative values indicate ES underestimation).

---

## Verified ARM64+NEON Machine Code (`otool -tvj dist/evt_arm64`)

`dist/evt_arm64` contains **3,360** raw 32-bit instructions: **`13,440 B`** `__text` + **`2,272 B`** `__const` = **`15,712 B`** payload (**`33,142 B`** signed Mach-O file including 16 KiB segment page alignment and inline SHA-256 `LC_CODE_SIGNATURE`; SHA-256 `cc955387fc12...`). It emits **265** genuine 128-bit NEON `.2d` vector opcodes (`fmla.2d`, `fmls.2d`, `fadd.2d`, `fsub.2d`, `fmul.2d`, `fdiv.2d`, `fabs.2d`, `fcmge.2d`, `fcmgt.2d`, `bsl.16b`, `sshr.2d`, `shl.2d`, `scvtf.2d`, `frintn.2d`, `fcvtns.2d`, `dup.2d`, `faddp.2d`). Verbatim `otool -tvj` excerpt from `_log1p_2d`, `_gpd_eval_ll_grad_hess`, and hardware timing:

| Address | Raw Hex | Disassembled ARM64+NEON Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x10000251c` | `4f4c0464` | `sshr.2d v4, v3, #0x34` | Extract signed IEEE-754 exponent `k` for `ln_2d` |
| `0x100002544` | `4e61cc43` | `fmla.2d v3, v2, v1` | Degree-19 odd Taylor Horner step (`1 + w*(1/3 + ...)`) |
| `0x100002628` | `4ee0f8e1` | `fabs.2d v1, v7` | `|t|` for cancellation-free `log1p_2d` regime blend |
| `0x100002630` | `6e61e442` | `fcmge.2d v2, v2, v1` | Vector mask `0.25 >= |t|` |
| `0x100002634` | `6e601d02` | `bsl.16b v2, v8, v0` | Branch-free select: `s = t/(2+t)` series vs `ln_2d(1+t)` |
| `0x100002b14` | `6ee0e77d` | `fcmgt.2d v29, v27, v0` | Smooth `|t| < 1e-3` mask for GPD `phi1/phi2/phi3` |
| `0x100002b1c` | `6e6b1f21` | `bsl.16b v1, v25, v11` | Safe denominator `t_safe = (small ? 1.0 : t)` |
| `0x100002b20` | `6e61ff3e` | `fdiv.2d v30, v25, v1` | Vectorized `1 / t_safe` |
| `0x100002050` | `d53be041` | `mrs x1, CNTVCT_EL0` | Hardware virtual timer counter read |
| `0x100002054` | `d53be002` | `mrs x2, CNTFRQ_EL0` | Live counter frequency read (`24 MHz` vs `1 GHz` SDK) |

### Shipped-Binary Transcendental ULP Audit (`FLAG_MATH_SELFTEST`, 10,012 points)

Measured directly on the shipped `dist/evt_arm64` binary against IEEE-754 `math.log`, `math.log1p`, and `math.exp` across `[1e-15, 1e12]`, `(-1, 0)`, `[-0.25, 0.25]`, and `[-100, 100]`:

| NEON Routine | Points Tested | Max ULP Error | Max Relative Error |
| :--- | ---: | ---: | ---: |
| `_ln_2d` | 7,006 | **2 ULP** | `3.95e-16` |
| `_log1p_2d` | 9,061 | **3 ULP** | `4.39e-16` |
| `_exp_2d` | 9,246 | **2 ULP** | `3.14e-16` |

**Mach-O & Timer Notes:**
- `otool -L dist/evt_arm64` lists `/usr/lib/libSystem.B.dylib` solely because macOS `dyld` mandates it on every Mach-O executable; `nm -u dist/evt_arm64` exits 0 with zero undefined symbols.
- `dist/evt_arm64` (macOS 14.0 `LC_BUILD_VERSION`) reads `CNTFRQ_EL0 = 24,000,000 Hz`, while `clang-21` C baselines read `CNTFRQ_EL0 = 1,000,000,000 Hz`. All three binaries query `CNTFRQ_EL0` dynamically and convert ticks using overflow-safe `sec * 1e9 + (rem * 1e9) / freq`. Subprocess `time.perf_counter()` wall-clock cross-checks confirm matching `~3.34–3.49 ms` launch + I/O overhead across both clock domains.

---

## Benchmarks & FP64 Parity (Apple M5)

All native benchmarks run **15 interleaved equal-rep trials** (rotating engine order on every rep after **6 warm-up passes**) with identical Grimshaw + 2D Newton algorithms, identical binary payloads, and compute-only `CNTVCT_EL0` timing (allocations outside timer). Python runs with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`.

### Workload A: Kenneth French 100-Year Rolling Backtest (`25,412` GPD fits: `25,360` rolling + `50` thresholds + main + decluster)

| Engine | Median (ms) | Mean (ms) | Stdev (ms) | Throughput (fits/s) | Relative to ARM64 | Binary Size | `.2d` Ops | Reps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw ARM64+NEON** (`dist/evt_arm64`, 0 libc) | **111.11** | 112.05 | 2.97 | **228,712** | **1.00x (fastest)** | **33,142 B** | 265 | 15 |
| **NEON-Intrinsics C** (`-O3 -mcpu=native`) | 120.93 | 121.37 | 1.47 | 210,134 | 1.09x slower | 51,464 B | 679 | 15 |
| **Scalar-C** (`-O3 -fno-tree-vectorize`) | 183.75 | 184.58 | 2.47 | 138,297 | 1.65x slower | 51,288 B | 97 | 15 |
| **Python SciPy** (`scipy.stats.genpareto.fit`) | 77,625.93 | 77,625.93 | — | 327 | 698.65x slower | — | — | 1 (exact) |

### Workload B: Danish Fire Insurance (`n = 2,167`, `u = 10`, `50` thresholds + decluster + Profile-Likelihood CIs)

| Engine | Median (ms) | Mean (ms) | Stdev (ms) | Relative to ARM64 | Reps |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **NEON-Intrinsics C** (`-O3 -mcpu=native`) | **1.080** | 1.084 | 0.011 | **1.11x faster** | 15 |
| **Raw ARM64+NEON** (`dist/evt_arm64`) | 1.199 | 1.199 | 0.012 | 1.00x (baseline) | 15 |
| **Scalar-C** (`-O3 -fno-tree-vectorize`) | 1.390 | 1.392 | 0.013 | 1.16x slower | 15 |
| **Python SciPy** (`scipy.stats.genpareto.fit`) | 117.899 | 117.317 | 1.111 | 98.29x slower | 3 |

### Dynamically Computed FP64 Parity Audit (`data/benchmark_results.json`)

| Verification Target | Reference Oracle | Max Error | Parity Class |
| :--- | :--- | ---: | :---: |
| Danish fixed-$(\xi=0.5, \beta=7.0)$ $\ell, \nabla\ell, H$ | Independent `scipy.stats.genpareto.logpdf` + analytical | `5.68e-14` (abs) | **A** (`< 1e-13`) |
| Ken French fixed-$(\xi=0.2, \beta=0.0075)$ $\ell, \nabla\ell, H$ | Independent `scipy.stats.genpareto.logpdf` + analytical | `2.34e-15` (rel) | **A** (`< 1e-13`) |
| Danish & Ken French GPD MLE $(\hat{\xi}, \hat{\beta}, \ell)$ | Independent SciPy `genpareto.fit` + BFGS polish | `6.22e-15` / `8.33e-17` | **A** (`< 1e-13`) |
| 25,360-Day OOS Series (`202,880` values) | Matched NEON-C / Scalar-C | `3.66e-14` / `7.15e-14` | **A** (`< 1e-13`) |
| 50-Threshold Stability Sweep | Matched NEON-C | `4.22e-15` | **A** (`< 1e-13`) |
| Kupiec `LR_uc`, Christoffersen `LR_ind`/`LR_cc`, Acerbi `Z1`/`Z2` | Independent Python analytical oracle | `9.09e-13` (abs; `1.94e-15` rel on `468.07`) | **B** (`< 1e-10`) |

---

## Empirical Quantitative Finance & Actuarial Findings

### 1. Danish Fire Insurance (`n = 2,167`, Canonical McNeil 1997 $u = 10\text{M DKK}$, $N_u = 109$)
- **GPD MLE:** $\hat{\xi} = 0.4970 \pm 0.1363$, $\hat{\beta} = 6.9755 \pm 1.1135$, modified scale $\hat{\beta}^* = 2.0056$, $\ell = -374.892990$.
- **Tail Risk & Asymmetry:** `VaR 99% = 27.29M` (symmetric Delta 95% CI `[21.76M, 32.82M]` vs **asymmetric Profile-Likelihood 95% CI `[23.28M, 33.21M]`**), `ES 99% = 58.24M ± 14.98M`; `VaR 99.5% = 40.17M` (**Profile-Likelihood 95% CI `[32.46M, 54.63M]`** — upper tail width `14.46M` is nearly double the lower width `7.71M`), `ES 99.5% = 83.85M ± 27.06M`.
- **Runs Declustering (`r = 5`):** `84` clusters out of `109` exceedances ($\hat{\theta} = 0.7706$), yielding $\hat{\xi}_{\text{decl}} = 0.4877$ and `ES 99% = 58.96M` — modest clustering compared to equities.

### 2. Kenneth French 100-Year US Equity Tail Risk (`1926-07-01` to `2026-10-30`, `25,360` OOS Days)
- **Full-Sample P90 ($u = 1.04\%$, $N_u = 2,620$):** $\hat{\xi} = 0.1767 \pm 0.0223$, $\hat{\beta} = 0.7395\%$, `VaR 99% = 3.13%` (Profile 95% CI `[3.04%, 3.24%]`), `ES 99% = 4.48%`, `VaR 99.5% = 3.95%`, `ES 99.5% = 5.48%`.
- **Strong Volatility Clustering (`r = 5` trading days):** Runs declustering identifies `1,030` clusters from `2,620` exceedances — an **extremal index of $\hat{\theta} = 0.3931$** (average cluster length `2.54` days) with steeper cluster-maxima tail index $\hat{\xi}_{\text{decl}} = 0.2025$.
- **100-Year Out-of-Sample Backtest (`1929-11-11` to `2026-10-30`, `W = 1,000`, rolling $\hat{\xi}_t \in [-0.2683, +0.5150]$, mean `0.0730`, `0` infinite-ES days):**

| Model & Confidence | Hits $X$ (Rate) | Nominal | $(n_{00}, n_{01}, n_{10}, n_{11})$ | Kupiec $\text{LR}_{\text{uc}}$ ($p$) | Christoffersen $\text{LR}_{\text{ind}}$ ($p$) | $\text{LR}_{\text{cc}}$ | Acerbi $Z_1$ | Acerbi $Z_2$ |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **Rolling EVT-GPD 99%** | **307** (`1.211%`) | `1.000%` | `(24775, 277, 278, 29)` | **10.64** (`1.1e-3`) | 73.13 (`1.2e-17`) | **83.78** | **-0.0758** | **-0.3024** |
| **Rolling Gaussian 99%** | 542 (`2.137%`) | `1.000%` | `(24336, 481, 482, 60)` | 249.83 (`2.8e-56`) | 109.95 (`1.0e-25`) | 359.78 | -0.2881 | -1.7530 |
| **Rolling EVT-GPD 99.5%** | **177** (`0.698%`) | `0.500%` | `(25019, 163, 164, 13)` | **17.77** (`2.5e-5`) | 39.42 (`3.4e-10`) | **57.19** | **-0.0821** | **-0.5105** |
| **Rolling Gaussian 99.5%** | 405 (`1.597%`) | `0.500%` | `(24589, 365, 366, 39)` | 387.31 (`3.2e-86`) | 80.76 (`2.6e-19`) | 468.07 | -0.3018 | -3.1578 |

- **Takeaway:** Over a full century of US equity crashes (1929–33 Great Depression, `17.44%` on 1987-10-19 Black Monday, `8.96%` on 2008-12-01 GFC, `12.00%` on 2020-03-16 COVID), POT-GPD cuts Kupiec $\text{LR}_{\text{uc}}$ by **23.5x** at 99% and **21.8x** at 99.5%, and shrinks conditional ES severity error $|Z_1|$ by **3.8x** (`-0.288 -> -0.076`), while Christoffersen's $\text{LR}_{\text{ind}} = 73.13$ cleanly exposes why unconditioned daily returns still exhibit crisis clustering (`n11 = 29` consecutive hits vs `3.7` expected under i.i.d.).

---

## Reproducing & Running Local Verification

```bash
# Run all 6 hardened local gates (read-only manifest SHA-256 verification, ARM64 + C rebuild,
# disassembly safety/x18/reg-31/leak audit, FP64 parity + ULP + xi->0 / xi<0 / xi>=1 stress +
# deterministic exit-code suite, ruff lint + zero-workflow check, benchmark/PNG receipt audit):
./scripts/verify.sh

# Re-run interleaved benchmarks and regenerate assets/evt_benchmark.png:
python3 scripts/benchmark.py --native-reps 15 --warmup 6 --python-reps 3 --scipy-ff-reps 1
python3 scripts/plot_benchmark.py
```

---

## Scope, Limitations & Where We Lose

1. **Raw Daily Returns Violate the i.i.d. Assumption (Volatility Clustering):** Unconditional POT assumes i.i.d. exceedances. As our own empirical backtest proves on 100 years of `Mkt-RF`, daily equity losses exhibit severe volatility clustering ($\hat{\theta} = 0.3931$ under runs declustering; Christoffersen $\text{LR}_{\text{ind}} = 73.13$, $p = 1.2 \times 10^{-17}$). For production financial risk desks, unconditional POT must be extended to the **McNeil & Frey (2000) two-stage GARCH-EVT** architecture (filtering returns via AR(1)-GARCH(1,1) first, then applying POT-GPD to standardized i.i.d. innovations $z_t = \epsilon_t / \sigma_t$).
2. **Where NEON-C Beats Raw ARM64 (Small Static Workload):** On the large 25,360-window rolling backtest, our hoisted register-resident NEON `_profile_eval` beats Apple `clang-21 -O3 -mcpu=native` NEON-C by **1.09x** (`111.11 ms` vs `120.93 ms`). However, on the smaller Danish Fire static workload (`1.199 ms` ARM64 vs `1.080 ms` NEON-C), `clang` wins by **1.11x** because the runtime is dominated by the 40-step Profile-Likelihood CI bisection inside `_gpd_eval_ll_grad_hess` where `clang` inlines `neon_log1p_2d` directly into the Hessian loop.
3. **Threshold Selection Bias & Asymptotic Regularity ($\xi \le -0.5$, $\xi \ge 1$):** POT estimates carry an unavoidable bias–variance tradeoff in threshold $u$ (visualized across 50 thresholds `P80`–`P98` in Panel A). Regular MLE asymptotic normality requires $\xi > -0.5$ (Smith 1985), and Expected Shortfall is infinite whenever $\xi \ge 1$; `evt-silicon` explicitly returns `+Inf` for ES and `NaN` for `se_es` when $\hat{\xi} \ge 1$, and `NaN` for Wald SEs when the observed information matrix is non-SPD.
4. **Platform, Bounds & Deterministic Exit Codes:** `dist/evt_arm64` targets Apple Silicon macOS (Mach-O + direct XNU `svc #0x80` syscalls; C baselines include portable `#if defined(__aarch64__)` guards). Problem bounds are capped at `20 <= n_obs <= 100,000`, `n_thresh <= 64`, `roll_win >= 20`, `decluster_run <= 100`. All three native binaries enforce identical deterministic exit codes: `1` (bad argc), `2` (I/O or `<128 B` file), `3` (bad magic/version/flags/bounds/size/NaN/`±Inf`/invalid parameter), `4` (output open failure or `(st_dev, st_ino)` input==output aliasing before `O_TRUNC`), `5` (write error), `6` (allocation failure), `11` (`<5` exceedances or zero max exceedance), and `12` (solver failure).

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
