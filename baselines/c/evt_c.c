/*
 * evt_c.c -- Matched Scalar-C baseline for evt-silicon (compiled with
 *            -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native -Wall -Wextra -Werror).
 *
 * Exact same EVT POT-GPD algorithm, EVT1/EVTOUT1 binary I/O protocol,
 * deterministic exit codes, (st_dev, st_ino) input==output aliasing guard,
 * and hardware timer boundaries as dist/evt_arm64 and evt_c_simd.c.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define INPUT_HDR_BYTES 128U
#define OUTPUT_HDR_BYTES 1024U
#define THRESH_REC_DOUBLES 14U
#define THRESH_REC_BYTES (THRESH_REC_DOUBLES * 8U)
#define OOS_REC_DOUBLES 8U
#define OOS_REC_BYTES (OOS_REC_DOUBLES * 8U)

#define FLAG_ROLLING (1U << 0)
#define FLAG_DECLUSTER (1U << 1)
#define FLAG_PROFILE_CI (1U << 2)
#define FLAG_MATH_SELFTEST (1U << 3)

#define MAX_N_OBS 100000U
#define MIN_N_OBS 20U
#define MAX_N_THRESH 64U
#define MIN_ROLL_WIN 20U
#define MIN_ROLL_K_EXC 10U
#define MAX_DECLUSTER_RUN 100U

#define EXIT_OK 0
#define EXIT_BAD_ARGC 1
#define EXIT_IO_ERROR 2
#define EXIT_BAD_INPUT 3
#define EXIT_OUTPUT_OPEN_OR_ALIAS 4
#define EXIT_OUTPUT_WRITE 5
#define EXIT_MMAP_FAIL 6
#define EXIT_INSUFFICIENT_EXCEEDANCES 11
#define EXIT_SOLVER_FAIL 12

#define CHI2_1_95_HALF 1.9207294103470620
#define INV_SQRT_2PI 0.39894228040143267794

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t n_obs;
    uint32_t n_thresh;
    uint32_t roll_win;
    uint32_t roll_k_exc;
    uint32_t decluster_run;
    uint32_t reserved;
    double u_main;
    double alpha1;
    double alpha2;
    double eval_xi;
    double eval_beta;
    uint8_t pad[48];
} EvtInputHeader;

typedef struct {
    double ll;
    double g_xi;
    double g_beta;
    double h_xx;
    double h_xb;
    double h_bb;
} GpdEval;

typedef struct {
    double xi;
    double beta;
    double ll;
    double grad_norm;
    double se_xi;
    double se_beta;
    double cov_xi_beta;
} GpdFit;

typedef struct {
    double var;
    double se_var;
    double es;
    double se_es;
} RiskMetrics;

typedef struct {
    double hits;
    double hit_rate;
    double n00;
    double n01;
    double n10;
    double n11;
    double lr_uc;
    double lr_ind;
    double lr_cc;
    double acerbi_z1;
    double acerbi_z2;
    double mean_var;
    double mean_es;
    double n_inf_es;
    double mean_xi;
    double min_xi;
    double max_xi;
    double max_grad_norm;
} BacktestSummary;

static inline int is_finite_bits(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof(b));
    return (b & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ __volatile__("mrs %0, CNTFRQ_EL0" : "=r"(f));
    return f;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t ticks_to_ns(uint64_t ticks, uint64_t freq) {
    uint64_t sec = ticks / freq;
    uint64_t rem = ticks % freq;
    return sec * 1000000000ULL + (rem * 1000000000ULL) / freq;
}

/* Acklam rational approximation for standard normal quantile Phi^{-1}(p), p in (0.5, 1) */
static double norm_ppf(double p) {
    static const double a1 = -3.969683028665376e+01;
    static const double a2 =  2.209460984245205e+02;
    static const double a3 = -2.759285104469687e+02;
    static const double a4 =  1.383577518672690e+02;
    static const double a5 = -3.066479806614716e+01;
    static const double a6 =  2.506628277459239e+00;

    static const double b1 = -5.447609879822406e+01;
    static const double b2 =  1.615858368580409e+02;
    static const double b3 = -1.556989798598866e+02;
    static const double b4 =  6.680131188771972e+01;
    static const double b5 = -1.328068155288572e+01;

    static const double c1 = -7.784894002430293e-03;
    static const double c2 = -3.223964580411365e-01;
    static const double c3 = -2.400758277161838e+00;
    static const double c4 = -2.549732539343734e+00;
    static const double c5 =  4.374664141464968e+00;
    static const double c6 =  2.938163982698783e+00;

    static const double d1 =  7.784695709041462e-03;
    static const double d2 =  3.224671290700398e-01;
    static const double d3 =  2.445134137142996e+00;
    static const double d4 =  3.754408661907416e+00;

    if (p <= 0.97575) {
        double q = p - 0.5;
        double r = q * q;
        double num = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q;
        double den = ((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0;
        return num / den;
    } else {
        double q = sqrt(-2.0 * log(1.0 - p));
        double num = ((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6;
        double den = (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0;
        return -(num / den);
    }
}

static void heapsort_f64(double *a, size_t n) {
    if (n < 2) return;
    size_t start = n / 2;
    size_t end = n;
    while (end > 1) {
        if (start > 0) {
            start--;
        } else {
            end--;
            double tmp = a[end];
            a[end] = a[0];
            a[0] = tmp;
        }
        size_t root = start;
        while (2 * root + 1 < end) {
            size_t child = 2 * root + 1;
            if (child + 1 < end && a[child] < a[child + 1]) {
                child++;
            }
            if (a[root] < a[child]) {
                double tmp = a[root];
                a[root] = a[child];
                a[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    }
}

static size_t lower_bound_f64(const double *a, size_t n, double val) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (a[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static void sliding_window_replace(double *win, size_t w, double old_val, double new_val) {
    if (old_val == new_val) return;
    size_t idx_old = lower_bound_f64(win, w, old_val);
    if (idx_old >= w) idx_old = w - 1;
    if (new_val > old_val) {
        size_t idx_ins = lower_bound_f64(win + idx_old + 1, w - idx_old - 1, new_val) + idx_old;
        for (size_t i = idx_old; i < idx_ins; i++) {
            win[i] = win[i + 1];
        }
        win[idx_ins] = new_val;
    } else {
        size_t idx_ins = lower_bound_f64(win, idx_old, new_val);
        for (size_t i = idx_old; i > idx_ins; i--) {
            win[i] = win[i - 1];
        }
        win[idx_ins] = new_val;
    }
}

static GpdEval gpd_eval_ll_grad_hess(const double *y, size_t n, double xi, double beta) {
    GpdEval out;
    if (beta <= 0.0 || !is_finite_bits(xi) || !is_finite_bits(beta)) {
        out.ll = -INFINITY;
        out.g_xi = NAN;
        out.g_beta = NAN;
        out.h_xx = NAN;
        out.h_xb = NAN;
        out.h_bb = NAN;
        return out;
    }
    double inv_b = 1.0 / beta;
    double sum_ll = 0.0;
    double sum_gx = 0.0;
    double sum_gb = 0.0;
    double sum_hxx = 0.0;
    double sum_hxb = 0.0;
    double sum_hbb = 0.0;

    for (size_t i = 0; i < n; i++) {
        double z = y[i] * inv_b;
        double t = xi * z;
        double one_p_t = 1.0 + t;
        if (one_p_t <= 0.0) {
            out.ll = -INFINITY;
            out.g_xi = NAN;
            out.g_beta = NAN;
            out.h_xx = NAN;
            out.h_xb = NAN;
            out.h_bb = NAN;
            return out;
        }
        double inv1 = 1.0 / one_p_t;
        double inv2 = inv1 * inv1;
        double lp = log1p(t);
        double phi1, phi2, phi3;
        if (fabs(t) < 0.05) {
            phi1 = 1.0 + t * (-0.5 + t * ((1.0 / 3.0) + t * (-0.25 + t * (0.2 + t * ((-1.0 / 6.0)
                + t * ((1.0 / 7.0) + t * (-0.125 + t * ((1.0 / 9.0) + t * (-0.1
                + t * ((1.0 / 11.0) + t * (-1.0 / 12.0)))))))))));
            phi2 = 0.5 + t * ((-2.0 / 3.0) + t * (0.75 + t * (-0.8 + t * ((5.0 / 6.0) + t * ((-6.0 / 7.0)
                + t * (0.875 + t * ((-8.0 / 9.0) + t * (0.9 + t * ((-10.0 / 11.0)
                + t * ((11.0 / 12.0) + t * (-12.0 / 13.0)))))))))));
            phi3 = (-2.0 / 3.0) + t * (1.5 + t * (-2.4 + t * ((10.0 / 3.0) + t * ((-30.0 / 7.0)
                + t * (5.25 + t * ((-56.0 / 9.0) + t * (7.2 + t * ((-90.0 / 11.0)
                + t * ((55.0 / 6.0) + t * ((-132.0 / 13.0) + t * (78.0 / 7.0)))))))))));
        } else {
            double inv_t = 1.0 / t;
            double inv_t2 = inv_t * inv_t;
            phi1 = lp * inv_t;
            phi2 = (lp - t * inv1) * inv_t2;
            phi3 = (-2.0 * lp + 2.0 * t * inv1 + t * t * inv2) * (inv_t2 * inv_t);
        }
        double z2 = z * z;
        sum_ll += lp + z * phi1;
        sum_gx += z2 * phi2 - z * inv1;
        sum_gb += (z - 1.0) * inv1;
        sum_hxx += (z2 * z) * phi3 + z2 * inv2;
        sum_hxb += z * (z - 1.0) * inv2;
        sum_hbb += 1.0 - (1.0 + xi) * z * (2.0 + t) * inv2;
    }

    out.ll = -(double)n * log(beta) - sum_ll;
    out.g_xi = sum_gx;
    out.g_beta = inv_b * sum_gb;
    out.h_xx = sum_hxx;
    out.h_xb = -inv_b * sum_hxb;
    out.h_bb = (inv_b * inv_b) * sum_hbb;
    return out;
}

static void profile_eval(const double *z, size_t n, double s, double *out_h, double *out_hp, double *out_sl) {
    double sum_sl = 0.0, sum_A = 0.0, sum_B = 0.0;
    double sum_Sp = 0.0, sum_Ap = 0.0;
    int small_s = (fabs(s) < 1e-4);
    for (size_t i = 0; i < n; i++) {
        double zi = z[i];
        double sz = s * zi;
        double inv1 = 1.0 / (1.0 + sz);
        double inv2 = inv1 * inv1;
        sum_sl += log1p(sz);
        sum_A += inv1;
        sum_B += inv2;
        if (small_s) {
            sum_Sp += zi * inv1;
            sum_Ap -= zi * inv2;
        }
    }
    double inv_n = 1.0 / (double)n;
    double sl = sum_sl * inv_n;
    double A = sum_A * inv_n;
    double B = sum_B * inv_n;
    *out_sl = sl;
    *out_h = A * (1.0 + sl) - 1.0;
    if (!small_s) {
        *out_hp = ((B - A) * (1.0 + sl) + A * (1.0 - A)) / s;
    } else {
        double Sp = sum_Sp * inv_n;
        double Ap = sum_Ap * inv_n;
        *out_hp = Ap * (1.0 + sl) + A * Sp;
    }
}

static void refine_profile_root(
    const double *z, size_t n, double lo, double hi, double h_lo, double h_hi,
    double *out_s, double *out_sl
) {
    (void)h_hi;
    double s = 0.5 * (lo + hi);
    double h = 0.0, hp = 0.0, sl = 0.0;
    for (int it = 0; it < 40; it++) {
        profile_eval(z, n, s, &h, &hp, &sl);
        if (fabs(h) < 1e-14 || fabs(hi - lo) <= 1e-14 * (1.0 + fabs(s))) {
            *out_s = s;
            *out_sl = sl;
            return;
        }
        if ((h > 0.0) == (h_lo > 0.0)) {
            lo = s;
            h_lo = h;
        } else {
            hi = s;
        }
        if (hp != 0.0 && is_finite_bits(hp)) {
            double s_new = s - h / hp;
            if (s_new > lo && s_new < hi) {
                s = s_new;
                continue;
            }
        }
        s = 0.5 * (lo + hi);
    }
    profile_eval(z, n, s, &h, &hp, &sl);
    *out_s = s;
    *out_sl = sl;
}

static GpdFit gpd_fit_mle(const double *y, double *z_buf, size_t n, double max_y, double y_mean) {
    static const double NEG_GRID[24] = {
        -0.9999999, -0.999999, -0.99999, -0.9999, -0.999, -0.99,
        -0.97, -0.94, -0.90, -0.85, -0.78, -0.70, -0.60, -0.50, -0.40, -0.30,
        -0.20, -0.12, -0.06, -0.02, -0.005, -0.001, -1e-4, -1e-6
    };

    double inv_M = 1.0 / max_y;
    double sum_z2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double zi = y[i] * inv_M;
        z_buf[i] = zi;
        sum_z2 += zi * zi;
    }
    double m1 = y_mean * inv_M;
    double m2 = sum_z2 / (double)n;
    double d0 = 0.5 * m2 - m1 * m1;

    /* Candidate 0: Exponential limit (xi = 0, beta = y_mean) */
    double best_xi = 0.0;
    double best_beta = y_mean;
    GpdEval ev0 = gpd_eval_ll_grad_hess(y, n, 0.0, y_mean);
    double best_ll = ev0.ll;

    /* Helper macro: evaluate Grimshaw candidate root and keep highest log-likelihood */
#define TRY_GRIMSHAW_CAND(RS, RSL) do { \
        if ((RSL) > -1.0) { \
            double _cx = (RSL); \
            double _cb = (fabs(RS) > 1e-12) ? (max_y * (RSL) / (RS)) : y_mean; \
            if (_cb > 0.0 && (1.0 + _cx * max_y / _cb) > 0.0) { \
                GpdEval _evc = gpd_eval_ll_grad_hess(y, n, _cx, _cb); \
                if (_evc.ll > best_ll) { \
                    best_ll = _evc.ll; \
                    best_xi = _cx; \
                    best_beta = _cb; \
                } \
            } \
        } \
    } while (0)

    /* Stage 1A: Positive branch (s > 0) -- always explored regardless of sign(d0) */
    if (d0 > 1e-15) {
        double s = 1.0, h = 0.0, hp = 0.0, sl = 0.0;
        profile_eval(z_buf, n, s, &h, &hp, &sl);
        double root_s = 0.0, root_sl = 0.0;
        int found = 0;
        if (h > 0.0) {
            double lo = s, h_lo = h, hi = s * 4.0;
            for (int k = 0; k < 40; k++) {
                double h_hi, hp_hi, sl_hi;
                profile_eval(z_buf, n, hi, &h_hi, &hp_hi, &sl_hi);
                if (h_hi <= 0.0) {
                    refine_profile_root(z_buf, n, lo, hi, h_lo, h_hi, &root_s, &root_sl);
                    found = 1;
                    break;
                }
                lo = hi;
                h_lo = h_hi;
                hi *= 4.0;
            }
        } else {
            double hi = s, h_hi = h, lo = s * 0.25;
            for (int k = 0; k < 40; k++) {
                double h_lo, hp_lo, sl_lo;
                profile_eval(z_buf, n, lo, &h_lo, &hp_lo, &sl_lo);
                if (h_lo >= 0.0) {
                    refine_profile_root(z_buf, n, lo, hi, h_lo, h_hi, &root_s, &root_sl);
                    found = 1;
                    break;
                }
                hi = lo;
                h_hi = h_lo;
                lo *= 0.25;
            }
        }
        if (found) TRY_GRIMSHAW_CAND(root_s, root_sl);
    } else {
        static const double POS_PROBE[4] = {0.05, 0.25, 1.0, 4.0};
        for (int p = 0; p < 4; p++) {
            double sp = POS_PROBE[p], h = 0.0, hp = 0.0, sl = 0.0;
            profile_eval(z_buf, n, sp, &h, &hp, &sl);
            if (h > 0.0) {
                double lo = sp, h_lo = h, hi = sp * 4.0;
                for (int k = 0; k < 32; k++) {
                    double h_hi, hp_hi, sl_hi;
                    profile_eval(z_buf, n, hi, &h_hi, &hp_hi, &sl_hi);
                    if (h_hi <= 0.0) {
                        double root_s = 0.0, root_sl = 0.0;
                        refine_profile_root(z_buf, n, lo, hi, h_lo, h_hi, &root_s, &root_sl);
                        TRY_GRIMSHAW_CAND(root_s, root_sl);
                        break;
                    }
                    lo = hi;
                    h_lo = h_hi;
                    hi *= 4.0;
                }
                break;
            }
        }
    }

    /* Stage 1B: Negative branch (s < 0) -- always explored (full scan if d0<=0 or probe dips <=0) */
    int do_neg_scan = (d0 <= 1e-15);
    if (!do_neg_scan) {
        static const double NEG_PROBE[3] = {-0.98, -0.75, -0.25};
        for (int p = 0; p < 3; p++) {
            double h = 0.0, hp = 0.0, sl = 0.0;
            profile_eval(z_buf, n, NEG_PROBE[p], &h, &hp, &sl);
            if (h <= 0.0) {
                do_neg_scan = 1;
                break;
            }
        }
    }
    if (do_neg_scan) {
        double prev_s = NEG_GRID[23];
        double prev_h = 0.0, prev_hp = 0.0, prev_sl = 0.0;
        profile_eval(z_buf, n, prev_s, &prev_h, &prev_hp, &prev_sl);
        for (int idx = 22; idx >= 0; idx--) {
            double s = NEG_GRID[idx];
            double h = 0.0, hp = 0.0, sl = 0.0;
            profile_eval(z_buf, n, s, &h, &hp, &sl);
            if (h >= 0.0 && prev_h <= 0.0) {
                double root_s = 0.0, root_sl = 0.0;
                refine_profile_root(z_buf, n, s, prev_s, h, prev_h, &root_s, &root_sl);
                TRY_GRIMSHAW_CAND(root_s, root_sl);
            }
            prev_s = s;
            prev_h = h;
        }
    }
#undef TRY_GRIMSHAW_CAND

    /* Stage 2: Exact 2D Safeguarded Newton-Raphson polish */
    double xi = best_xi;
    double beta = best_beta;
    GpdEval ev = gpd_eval_ll_grad_hess(y, n, xi, beta);
    for (int it = 0; it < 12; it++) {
        double gn = sqrt(ev.g_xi * ev.g_xi + (ev.g_beta * beta) * (ev.g_beta * beta));
        if (gn < 1e-12) break;
        double jxx = -ev.h_xx;
        double jxb = -ev.h_xb;
        double jbb = -ev.h_bb;
        double det = jxx * jbb - jxb * jxb;
        if (det <= 1e-30 || jxx <= 0.0 || jbb <= 0.0) break;
        double dx = (jbb * ev.g_xi - jxb * ev.g_beta) / det;
        double db = (-jxb * ev.g_xi + jxx * ev.g_beta) / det;
        double step = 1.0;
        int improved = 0;
        for (int ls = 0; ls < 12; ls++) {
            double nx = xi + step * dx;
            double nb = beta + step * db;
            if (nb > 0.0 && (1.0 + nx * max_y / nb) > 1e-12) {
                GpdEval nev = gpd_eval_ll_grad_hess(y, n, nx, nb);
                double ngn = sqrt(nev.g_xi * nev.g_xi + (nev.g_beta * nb) * (nev.g_beta * nb));
                if (nev.ll >= ev.ll || (nev.ll >= ev.ll - 1e-11 * (1.0 + fabs(ev.ll)) && ngn < 0.5 * gn)) {
                    xi = nx;
                    beta = nb;
                    ev = nev;
                    improved = 1;
                    break;
                }
            }
            step *= 0.5;
        }
        if (!improved) break;
    }

    GpdFit fit;
    fit.xi = xi;
    fit.beta = beta;
    fit.ll = ev.ll;
    fit.grad_norm = sqrt(ev.g_xi * ev.g_xi + (ev.g_beta * beta) * (ev.g_beta * beta));

    double jxx = -ev.h_xx;
    double jxb = -ev.h_xb;
    double jbb = -ev.h_bb;
    double det = jxx * jbb - jxb * jxb;
    if (det > 1e-30 && jxx > 0.0 && jbb > 0.0) {
        double inv_det = 1.0 / det;
        double v_xx = jbb * inv_det;
        double v_bb = jxx * inv_det;
        double v_xb = -jxb * inv_det;
        fit.se_xi = (v_xx > 0.0) ? sqrt(v_xx) : NAN;
        fit.se_beta = (v_bb > 0.0) ? sqrt(v_bb) : NAN;
        fit.cov_xi_beta = v_xb;
    } else {
        fit.se_xi = NAN;
        fit.se_beta = NAN;
        fit.cov_xi_beta = NAN;
    }
    return fit;
}

static inline double expm1_over_w(double w) {
    if (fabs(w) < 1e-3) {
        return 1.0 + w * (0.5 + w * ((1.0 / 6.0) + w * ((1.0 / 24.0) + w * ((1.0 / 120.0) + w * (1.0 / 720.0)))));
    }
    return (exp(w) - 1.0) / w;
}

static inline double d_expm1_over_w(double w) {
    if (fabs(w) < 1e-3) {
        return 0.5 + w * ((1.0 / 3.0) + w * (0.125 + w * ((1.0 / 30.0) + w * (1.0 / 144.0))));
    }
    double ew = exp(w);
    return (w * ew - ew + 1.0) / (w * w);
}

static RiskMetrics compute_var_es_ci(
    double u, double p_u, size_t n_total, const GpdFit *fit, double alpha
) {
    RiskMetrics rm;
    double q_ratio = p_u / (1.0 - alpha);
    /* Guard: POT only models the tail above threshold u (alpha > 1 - p_u <=> q_ratio > 1.0) */
    if (q_ratio <= 1.0 || !is_finite_bits(fit->xi) || !is_finite_bits(fit->beta) || fit->beta <= 0.0) {
        rm.var = NAN;
        rm.se_var = NAN;
        rm.es = NAN;
        rm.se_es = NAN;
        return rm;
    }
    double L = log(q_ratio);
    double w = fit->xi * L;
    double phi = expm1_over_w(w);
    double dphi = d_expm1_over_w(w);
    double r_xi = exp(w);

    double var_excess = fit->beta * L * phi;
    rm.var = u + var_excess;

    /* 3-parameter Delta method: Var(p_u) = p_u(1-p_u)/N, Cov(xi, beta) = J^{-1} */
    double vp = p_u * (1.0 - p_u) / (double)n_total;
    double dvar_dp = (fit->beta / p_u) * r_xi;
    double dvar_db = L * phi;
    double dvar_dx = fit->beta * L * L * dphi;

    if (is_finite_bits(fit->se_xi) && is_finite_bits(fit->se_beta) && is_finite_bits(fit->cov_xi_beta)) {
        double v_xx = fit->se_xi * fit->se_xi;
        double v_bb = fit->se_beta * fit->se_beta;
        double v_xb = fit->cov_xi_beta;
        double v_var = vp * dvar_dp * dvar_dp
            + v_xx * dvar_dx * dvar_dx
            + v_bb * dvar_db * dvar_db
            + 2.0 * v_xb * dvar_dx * dvar_db;
        rm.se_var = (v_var >= 0.0) ? sqrt(v_var) : NAN;
    } else {
        rm.se_var = NAN;
    }

    /* Explicit finite-mean guard: ES is undefined (+Inf) when xi >= 1 */
    if (fit->xi >= 1.0) {
        rm.es = INFINITY;
        rm.se_es = NAN;
    } else {
        double inv_1mx = 1.0 / (1.0 - fit->xi);
        double es_excess = (var_excess + fit->beta) * inv_1mx;
        rm.es = u + es_excess;
        if (is_finite_bits(fit->se_xi) && is_finite_bits(fit->se_beta) && is_finite_bits(fit->cov_xi_beta)) {
            double v_xx = fit->se_xi * fit->se_xi;
            double v_bb = fit->se_beta * fit->se_beta;
            double v_xb = fit->cov_xi_beta;
            double des_dp = dvar_dp * inv_1mx;
            double des_db = (dvar_db + 1.0) * inv_1mx;
            double des_dx = (dvar_dx + es_excess) * inv_1mx;
            double v_es = vp * des_dp * des_dp
                + v_xx * des_dx * des_dx
                + v_bb * des_db * des_db
                + 2.0 * v_xb * des_dx * des_db;
            rm.se_es = (v_es >= 0.0) ? sqrt(v_es) : NAN;
        } else {
            rm.se_es = NAN;
        }
    }
    return rm;
}

/* Evaluate profile log-likelihood at fixed VaR = v > u via 1D maximization over xi */
static double profile_ll_at_var(
    const double *y, size_t n, double max_y, double u, double L, double v, double xi_init
) {
    double dv = v - u;
    if (dv <= 0.0) return -INFINITY;

    /* Find feasible lower bound on xi where 1 + xi * max_y / beta(xi; v) > 0.
     * Note beta(xi; v) = dv / (L * phi(xi*L)). For xi >= 0 always feasible.
     * For xi < 0, need dv + xi * max_y * L * phi(xi*L) > 0 <=> dv + max_y * (exp(xi*L) - 1) > 0
     * <=> exp(xi*L) > 1 - dv / max_y. */
    double xi_lo = -0.95;
    if (dv < max_y) {
        double ratio = 1.0 - dv / max_y;
        if (ratio > 0.0) {
            double bnd = log(ratio) / L;
            if (bnd + 1e-6 > xi_lo) xi_lo = bnd + 1e-6;
        }
    }
    double xi_hi = (xi_init > 0.5) ? (xi_init + 2.0) : 2.5;
    if (xi_lo >= xi_hi) return -INFINITY;

    /* Safeguarded 1D Newton on f'(xi) = g_xi + g_beta * dbeta/dxi = 0, then golden-section fallback */
    double xi = xi_init;
    if (xi <= xi_lo) xi = 0.5 * (xi_lo + xi_hi);
    if (xi >= xi_hi) xi = 0.5 * (xi_lo + xi_hi);

    double best_ll = -INFINITY;
    for (int it = 0; it < 20; it++) {
        double w = xi * L;
        double phi = expm1_over_w(w);
        double dphi = d_expm1_over_w(w);
        double beta = dv / (L * phi);
        if (beta <= 0.0 || (1.0 + xi * max_y / beta) <= 1e-12) break;
        GpdEval ev = gpd_eval_ll_grad_hess(y, n, xi, beta);
        if (ev.ll > best_ll) best_ll = ev.ll;

        double db_dx = -beta * L * dphi / phi;
        double fp = ev.g_xi + ev.g_beta * db_dx;
        if (fabs(fp) < 1e-10) return best_ll;

        /* Approximate 2nd derivative via chain rule (exact Gauss-Newton + beta'' term) */
        double eps = 1e-5;
        double xi_p = (xi + eps < xi_hi) ? (xi + eps) : (xi - eps);
        double wp = xi_p * L;
        double phip = expm1_over_w(wp);
        double dphip = d_expm1_over_w(wp);
        double betap = dv / (L * phip);
        if (betap <= 0.0 || (1.0 + xi_p * max_y / betap) <= 1e-12) break;
        GpdEval evp = gpd_eval_ll_grad_hess(y, n, xi_p, betap);
        double db_dxp = -betap * L * dphip / phip;
        double fpp_val = evp.g_xi + evp.g_beta * db_dxp;
        double f2 = (fpp_val - fp) / (xi_p - xi);
        if (!is_finite_bits(f2) || f2 >= -1e-14) break;
        double step = -fp / f2;
        if (step > 0.5) step = 0.5;
        if (step < -0.5) step = -0.5;
        double nxt = xi + step;
        if (nxt <= xi_lo) nxt = 0.5 * (xi + xi_lo);
        if (nxt >= xi_hi) nxt = 0.5 * (xi + xi_hi);
        if (fabs(nxt - xi) < 1e-12) return best_ll;
        xi = nxt;
    }

    /* Golden-section polish over [a, b] around xi if Newton did not reach stationarity */
    double a = xi_lo, b = xi_hi;
    const double gr = 0.6180339887498948482;
    double c = b - gr * (b - a);
    double d = a + gr * (b - a);
    double fc, fd;
    {
        double bc = dv / (L * expm1_over_w(c * L));
        fc = (bc > 0.0 && 1.0 + c * max_y / bc > 0.0) ? gpd_eval_ll_grad_hess(y, n, c, bc).ll : -INFINITY;
        double bd = dv / (L * expm1_over_w(d * L));
        fd = (bd > 0.0 && 1.0 + d * max_y / bd > 0.0) ? gpd_eval_ll_grad_hess(y, n, d, bd).ll : -INFINITY;
    }
    for (int it = 0; it < 48; it++) {
        if (fc > fd) {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            double bc = dv / (L * expm1_over_w(c * L));
            fc = (bc > 0.0 && 1.0 + c * max_y / bc > 0.0) ? gpd_eval_ll_grad_hess(y, n, c, bc).ll : -INFINITY;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            double bd = dv / (L * expm1_over_w(d * L));
            fd = (bd > 0.0 && 1.0 + d * max_y / bd > 0.0) ? gpd_eval_ll_grad_hess(y, n, d, bd).ll : -INFINITY;
        }
    }
    double m = 0.5 * (a + b);
    double bm = dv / (L * expm1_over_w(m * L));
    double fm = (bm > 0.0 && 1.0 + m * max_y / bm > 0.0) ? gpd_eval_ll_grad_hess(y, n, m, bm).ll : -INFINITY;
    if (fm > best_ll) best_ll = fm;
    if (fc > best_ll) best_ll = fc;
    if (fd > best_ll) best_ll = fd;
    return best_ll;
}

static void compute_profile_ci_var(
    const double *y, size_t n, double max_y, double u, double p_u,
    const GpdFit *fit, double alpha, double var_hat, double se_var,
    double *out_lo, double *out_hi
) {
    double q_ratio = p_u / (1.0 - alpha);
    if (q_ratio <= 1.0 || !is_finite_bits(var_hat) || var_hat <= u) {
        *out_lo = NAN;
        *out_hi = NAN;
        return;
    }
    double L = log(q_ratio);
    double target = fit->ll - CHI2_1_95_HALF;
    double step_base = (is_finite_bits(se_var) && se_var > 0.0) ? se_var : 0.25 * (var_hat - u);

    /* Lower CI bound in (u, var_hat) */
    double lo = u + 1e-9 * (var_hat - u);
    double hi = var_hat;
    double probe = var_hat - 2.0 * step_base;
    if (probe > lo) {
        if (profile_ll_at_var(y, n, max_y, u, L, probe, fit->xi) < target) {
            lo = probe;
        }
    }
    if (profile_ll_at_var(y, n, max_y, u, L, lo, fit->xi) >= target) {
        *out_lo = lo;
    } else {
        for (int it = 0; it < 40; it++) {
            double mid = 0.5 * (lo + hi);
            double ll_m = profile_ll_at_var(y, n, max_y, u, L, mid, fit->xi);
            if (ll_m < target) lo = mid;
            else hi = mid;
        }
        *out_lo = 0.5 * (lo + hi);
    }

    /* Upper CI bound in (var_hat, +inf) */
    double ulo = var_hat;
    double uhi = var_hat + 2.0 * step_base;
    int bracketed = 0;
    for (int k = 0; k < 24; k++) {
        double ll_h = profile_ll_at_var(y, n, max_y, u, L, uhi, fit->xi);
        if (ll_h < target) {
            bracketed = 1;
            break;
        }
        ulo = uhi;
        uhi = var_hat + (uhi - var_hat) * 2.0;
    }
    if (!bracketed) {
        *out_hi = INFINITY;
    } else {
        for (int it = 0; it < 40; it++) {
            double mid = 0.5 * (ulo + uhi);
            double ll_m = profile_ll_at_var(y, n, max_y, u, L, mid, fit->xi);
            if (ll_m >= target) ulo = mid;
            else uhi = mid;
        }
        *out_hi = 0.5 * (ulo + uhi);
    }
}

static inline double xlogp(double count, double prob) {
    if (count <= 0.0) return 0.0;
    if (prob <= 0.0) return -1e300;
    return count * log(prob);
}

static void finalize_backtest_summary(
    BacktestSummary *bt, size_t n_oos, double alpha,
    double sum_ratio, double sum_var, double sum_es_fin, size_t n_es_fin
) {
    double N = (double)n_oos;
    double p = 1.0 - alpha;
    double X = bt->hits;
    double pi = X / N;
    bt->hit_rate = pi;

    /* Kupiec (1995) POF LR_uc */
    double ll_null = xlogp(X, p) + xlogp(N - X, 1.0 - p);
    double ll_alt = xlogp(X, pi) + xlogp(N - X, 1.0 - pi);
    double lr_uc = 2.0 * (ll_alt - ll_null);
    if (lr_uc < 0.0 && lr_uc > -1e-12) lr_uc = 0.0;
    bt->lr_uc = lr_uc;

    /* Christoffersen (1998) Independence LR_ind & Conditional Coverage LR_cc */
    double n00 = bt->n00, n01 = bt->n01, n10 = bt->n10, n11 = bt->n11;
    double r0 = n00 + n01;
    double r1 = n10 + n11;
    double tot = r0 + r1;
    double lr_ind = 0.0;
    if (tot > 0.0) {
        double p2 = (n01 + n11) / tot;
        double ll0 = xlogp(n00 + n10, 1.0 - p2) + xlogp(n01 + n11, p2);
        double ll1 = 0.0;
        if (r0 > 0.0) {
            double p01 = n01 / r0;
            ll1 += xlogp(n00, 1.0 - p01) + xlogp(n01, p01);
        }
        if (r1 > 0.0) {
            double p11 = n11 / r1;
            ll1 += xlogp(n10, 1.0 - p11) + xlogp(n11, p11);
        }
        lr_ind = 2.0 * (ll1 - ll0);
        if (lr_ind < 0.0 && lr_ind > -1e-12) lr_ind = 0.0;
    }
    bt->lr_ind = lr_ind;
    bt->lr_cc = lr_uc + lr_ind;

    /* Acerbi-Szekely (2014) Z1 (conditional on hits) & Z2 (unconditional) */
    bt->acerbi_z1 = (X > 0.0) ? (1.0 - sum_ratio / X) : NAN;
    bt->acerbi_z2 = 1.0 - sum_ratio / (N * p);

    bt->mean_var = sum_var / N;
    bt->mean_es = (n_es_fin > 0) ? (sum_es_fin / (double)n_es_fin) : INFINITY;
}

static int write_all(const char *path, const uint8_t *buf, size_t len, dev_t in_dev, ino_t in_ino) {
    /* TOCTOU-safe open: open WITHOUT O_TRUNC, fstat open fd, reject alias, then ftruncate */
    int fd = open(path, O_WRONLY | O_CREAT, 0644);
    if (fd < 0) return EXIT_OUTPUT_OPEN_OR_ALIAS;
    struct stat st_out;
    if (fstat(fd, &st_out) != 0) {
        close(fd);
        return EXIT_OUTPUT_OPEN_OR_ALIAS;
    }
    if (st_out.st_dev == in_dev && st_out.st_ino == in_ino) {
        close(fd);
        return EXIT_OUTPUT_OPEN_OR_ALIAS;
    }
    if (S_ISREG(st_out.st_mode)) {
        if (ftruncate(fd, 0) != 0) {
            close(fd);
            return EXIT_OUTPUT_WRITE;
        }
    }
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            close(fd);
            return EXIT_OUTPUT_WRITE;
        }
        off += (size_t)w;
    }
    close(fd);
    return EXIT_OK;
}

int main(int argc, char **argv) {
    if (argc != 3) return EXIT_BAD_ARGC;
    const char *in_path = argv[1];
    const char *out_path = argv[2];

    int fd = open(in_path, O_RDONLY);
    if (fd < 0) return EXIT_IO_ERROR;
    struct stat st_in;
    if (fstat(fd, &st_in) != 0) {
        close(fd);
        return EXIT_IO_ERROR;
    }
    off_t fsize = lseek(fd, 0, SEEK_END);
    if (fsize < (off_t)INPUT_HDR_BYTES) {
        close(fd);
        return EXIT_IO_ERROR;
    }

    /* Input == Output aliasing guard BEFORE any O_TRUNC */
    if (strcmp(in_path, out_path) == 0) {
        close(fd);
        return EXIT_OUTPUT_OPEN_OR_ALIAS;
    }
    struct stat st_out;
    if (stat(out_path, &st_out) == 0) {
        if (st_out.st_dev == st_in.st_dev && st_out.st_ino == st_in.st_ino) {
            close(fd);
            return EXIT_OUTPUT_OPEN_OR_ALIAS;
        }
    }

    void *map = mmap(NULL, (size_t)fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return EXIT_IO_ERROR;

    EvtInputHeader hdr;
    memcpy(&hdr, map, INPUT_HDR_BYTES);
    if (memcmp(hdr.magic, "EVT1\0\0\0\0", 8) != 0 || hdr.version != 1U || (hdr.flags & ~0xFU) != 0U) {
        munmap(map, (size_t)fsize);
        return EXIT_BAD_INPUT;
    }

    /* Math self-test mode (for direct ULP parity comparison) */
    if (hdr.flags & FLAG_MATH_SELFTEST) {
        if (hdr.n_obs < 1U || hdr.n_obs > MAX_N_OBS || hdr.n_thresh != 0U) {
            munmap(map, (size_t)fsize);
            return EXIT_BAD_INPUT;
        }
        size_t expected = (size_t)INPUT_HDR_BYTES + (size_t)hdr.n_obs * 8U;
        if ((size_t)fsize != expected) {
            munmap(map, (size_t)fsize);
            return EXIT_BAD_INPUT;
        }
        const double *x = (const double *)((const uint8_t *)map + INPUT_HDR_BYTES);
        for (size_t i = 0; i < hdr.n_obs; i++) {
            if (!is_finite_bits(x[i])) {
                munmap(map, (size_t)fsize);
                return EXIT_BAD_INPUT;
            }
        }
        size_t out_bytes = OUTPUT_HDR_BYTES + (size_t)hdr.n_obs * 3U * 8U;
        uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
        if (!out_buf) {
            munmap(map, (size_t)fsize);
            return EXIT_MMAP_FAIL;
        }
        double *st_out_arr = (double *)(out_buf + OUTPUT_HDR_BYTES);
        uint64_t t0 = read_cntvct();
        for (size_t i = 0; i < hdr.n_obs; i++) {
            double v = x[i];
            st_out_arr[3 * i + 0] = (v > 0.0) ? log(v) : NAN;
            st_out_arr[3 * i + 1] = (v > -1.0) ? log1p(v) : NAN;
            st_out_arr[3 * i + 2] = exp(v);
        }
        uint64_t t1 = read_cntvct();
        uint64_t freq = read_cntfrq();
        uint64_t ticks = t1 - t0;
        uint64_t ns = ticks_to_ns(ticks, freq);

        memcpy(out_buf, "EVTOUT1\0", 8);
        uint32_t u32s[6] = {1U, hdr.flags, hdr.n_obs, 0U, 0U, 0U};
        memcpy(out_buf + 8, u32s, sizeof(u32s));
        uint64_t u64s[4] = {ticks, freq, ns, 0ULL};
        memcpy(out_buf + 32, u64s, sizeof(u64s));

        int rc = write_all(out_path, out_buf, out_bytes, st_in.st_dev, st_in.st_ino);
        free(out_buf);
        munmap(map, (size_t)fsize);
        return rc;
    }

    /* Normal EVT mode validation */
    if (hdr.n_obs < MIN_N_OBS || hdr.n_obs > MAX_N_OBS || hdr.n_thresh > MAX_N_THRESH) {
        munmap(map, (size_t)fsize);
        return EXIT_BAD_INPUT;
    }
    size_t expected = (size_t)INPUT_HDR_BYTES + ((size_t)hdr.n_thresh + (size_t)hdr.n_obs) * 8U;
    if ((size_t)fsize != expected) {
        munmap(map, (size_t)fsize);
        return EXIT_BAD_INPUT;
    }
    if (hdr.flags & FLAG_ROLLING) {
        if (hdr.roll_win < MIN_ROLL_WIN || hdr.roll_win >= hdr.n_obs ||
            hdr.roll_k_exc < MIN_ROLL_K_EXC || hdr.roll_k_exc >= hdr.roll_win) {
            munmap(map, (size_t)fsize);
            return EXIT_BAD_INPUT;
        }
    }
    if (hdr.flags & FLAG_DECLUSTER) {
        if (hdr.decluster_run < 1U || hdr.decluster_run > MAX_DECLUSTER_RUN) {
            munmap(map, (size_t)fsize);
            return EXIT_BAD_INPUT;
        }
    }
    if (!is_finite_bits(hdr.u_main) || !is_finite_bits(hdr.alpha1) || !is_finite_bits(hdr.alpha2) ||
        !is_finite_bits(hdr.eval_xi) || !is_finite_bits(hdr.eval_beta) ||
        hdr.alpha1 <= 0.5 || hdr.alpha1 >= 1.0 || hdr.alpha2 <= 0.5 || hdr.alpha2 >= 1.0 ||
        hdr.eval_beta <= 0.0) {
        munmap(map, (size_t)fsize);
        return EXIT_BAD_INPUT;
    }

    const double *thresh_q = (const double *)((const uint8_t *)map + INPUT_HDR_BYTES);
    const double *x = thresh_q + hdr.n_thresh;

    for (size_t k = 0; k < hdr.n_thresh; k++) {
        if (!is_finite_bits(thresh_q[k]) || thresh_q[k] <= 0.0 || thresh_q[k] >= 1.0) {
            munmap(map, (size_t)fsize);
            return EXIT_BAD_INPUT;
        }
    }
    for (size_t i = 0; i < hdr.n_obs; i++) {
        if (!is_finite_bits(x[i])) {
            munmap(map, (size_t)fsize);
            return EXIT_BAD_INPUT;
        }
    }

    size_t n_oos = (hdr.flags & FLAG_ROLLING) ? (size_t)(hdr.n_obs - hdr.roll_win) : 0U;
    size_t out_bytes = OUTPUT_HDR_BYTES + (size_t)hdr.n_thresh * THRESH_REC_BYTES + n_oos * OOS_REC_BYTES;
    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    double *y_buf = (double *)malloc((size_t)hdr.n_obs * sizeof(double));
    double *z_buf = (double *)malloc((size_t)hdr.n_obs * sizeof(double));
    double *sorted_all = (double *)malloc((size_t)hdr.n_obs * sizeof(double));
    double *win_sorted = (double *)malloc(((hdr.flags & FLAG_ROLLING) ? (size_t)hdr.roll_win : 1U) * sizeof(double));
    if (!out_buf || !y_buf || !z_buf || !sorted_all || !win_sorted) {
        free(out_buf);
        free(y_buf);
        free(z_buf);
        free(sorted_all);
        free(win_sorted);
        munmap(map, (size_t)fsize);
        return EXIT_MMAP_FAIL;
    }

    /* ======================== COMPUTE REGION (TIMED) ======================== */
    uint64_t t0 = read_cntvct();

    /* Step 1: Static full-sample POT fit at u_main */
    size_t n_exc_main = 0;
    double sum_y = 0.0;
    double max_y = 0.0;
    for (size_t i = 0; i < hdr.n_obs; i++) {
        if (x[i] > hdr.u_main) {
            double exc = x[i] - hdr.u_main;
            y_buf[n_exc_main++] = exc;
            sum_y += exc;
            if (exc > max_y) max_y = exc;
        }
    }
    if (n_exc_main < 5 || max_y <= 0.0) {
        free(out_buf);
        free(y_buf);
        free(z_buf);
        free(sorted_all);
        free(win_sorted);
        munmap(map, (size_t)fsize);
        return EXIT_INSUFFICIENT_EXCEEDANCES;
    }
    double me_main = sum_y / (double)n_exc_main;
    double inv_m_main = 1.0 / max_y;
    double me_s = me_main * inv_m_main;
    double ss_me = 0.0;
    for (size_t i = 0; i < n_exc_main; i++) {
        double d = y_buf[i] * inv_m_main - me_s;
        ss_me += d * d;
    }
    double se_me_main = sqrt(ss_me / ((double)n_exc_main * (double)(n_exc_main - 1))) * max_y;
    double p_u_main = (double)n_exc_main / (double)hdr.n_obs;

    GpdEval ev_oracle = gpd_eval_ll_grad_hess(y_buf, n_exc_main, hdr.eval_xi, hdr.eval_beta);
    GpdFit main_fit = gpd_fit_mle(y_buf, z_buf, n_exc_main, max_y, me_main);
    if (!is_finite_bits(main_fit.xi) || !is_finite_bits(main_fit.beta) || main_fit.beta <= 0.0 ||
        !is_finite_bits(main_fit.ll) || !is_finite_bits(main_fit.grad_norm) || main_fit.grad_norm > 1e-6) {
        free(out_buf);
        free(y_buf);
        free(z_buf);
        free(sorted_all);
        free(win_sorted);
        munmap(map, (size_t)fsize);
        return EXIT_SOLVER_FAIL;
    }

    RiskMetrics rm1 = compute_var_es_ci(hdr.u_main, p_u_main, hdr.n_obs, &main_fit, hdr.alpha1);
    RiskMetrics rm2 = compute_var_es_ci(hdr.u_main, p_u_main, hdr.n_obs, &main_fit, hdr.alpha2);

    double var1_prof_lo = NAN, var1_prof_hi = NAN;
    double var2_prof_lo = NAN, var2_prof_hi = NAN;
    if (hdr.flags & FLAG_PROFILE_CI) {
        compute_profile_ci_var(
            y_buf, n_exc_main, max_y, hdr.u_main, p_u_main, &main_fit,
            hdr.alpha1, rm1.var, rm1.se_var, &var1_prof_lo, &var1_prof_hi
        );
        compute_profile_ci_var(
            y_buf, n_exc_main, max_y, hdr.u_main, p_u_main, &main_fit,
            hdr.alpha2, rm2.var, rm2.se_var, &var2_prof_lo, &var2_prof_hi
        );
    }

    /* Step 2: Runs Declustering at u_main (if enabled) */
    double decl_block[12];
    for (int i = 0; i < 12; i++) decl_block[i] = NAN;
    if (hdr.flags & FLAG_DECLUSTER) {
        size_t n_cl = 0;
        int in_cl = 0;
        uint32_t gap = 0;
        double cl_max = 0.0;
        double cl_sum = 0.0;
        double cl_max_all = 0.0;
        for (size_t i = 0; i < hdr.n_obs; i++) {
            if (x[i] > hdr.u_main) {
                double exc = x[i] - hdr.u_main;
                if (!in_cl) {
                    in_cl = 1;
                    cl_max = exc;
                    gap = 0;
                } else {
                    if (exc > cl_max) cl_max = exc;
                    gap = 0;
                }
            } else if (in_cl) {
                gap++;
                if (gap >= hdr.decluster_run) {
                    y_buf[n_cl++] = cl_max;
                    cl_sum += cl_max;
                    if (cl_max > cl_max_all) cl_max_all = cl_max;
                    in_cl = 0;
                    gap = 0;
                }
            }
        }
        if (in_cl) {
            y_buf[n_cl++] = cl_max;
            cl_sum += cl_max;
            if (cl_max > cl_max_all) cl_max_all = cl_max;
        }
        decl_block[0] = (double)n_cl;
        decl_block[1] = (double)n_cl / (double)n_exc_main;
        double decl_pu = (double)n_cl / (double)hdr.n_obs;
        decl_block[11] = decl_pu;
        if (n_cl >= 5 && cl_max_all > 0.0) {
            GpdFit dfit = gpd_fit_mle(y_buf, z_buf, n_cl, cl_max_all, cl_sum / (double)n_cl);
            if (is_finite_bits(dfit.ll) && is_finite_bits(dfit.grad_norm) && dfit.grad_norm <= 1e-6) {
                RiskMetrics drm1 = compute_var_es_ci(hdr.u_main, decl_pu, hdr.n_obs, &dfit, hdr.alpha1);
                RiskMetrics drm2 = compute_var_es_ci(hdr.u_main, decl_pu, hdr.n_obs, &dfit, hdr.alpha2);
                decl_block[2] = dfit.xi;
                decl_block[3] = dfit.beta;
                decl_block[4] = dfit.ll;
                decl_block[5] = dfit.se_xi;
                decl_block[6] = dfit.se_beta;
                decl_block[7] = drm1.var;
                decl_block[8] = drm1.es;
                decl_block[9] = drm2.var;
                decl_block[10] = drm2.es;
            }
        }
    }

    /* Step 3: Multi-threshold stability & mean-excess sweep */
    double *th_out = (double *)(out_buf + OUTPUT_HDR_BYTES);
    if (hdr.n_thresh > 0) {
        memcpy(sorted_all, x, (size_t)hdr.n_obs * sizeof(double));
        heapsort_f64(sorted_all, hdr.n_obs);
        for (size_t k = 0; k < hdr.n_thresh; k++) {
            double *rec = th_out + k * THRESH_REC_DOUBLES;
            size_t idx = (size_t)floor(thresh_q[k] * (double)(hdr.n_obs - 1U));
            if (idx >= hdr.n_obs) idx = hdr.n_obs - 1U;
            double u_k = sorted_all[idx];
            size_t s_idx = idx + 1;
            while (s_idx < hdr.n_obs && sorted_all[s_idx] <= u_k) s_idx++;
            size_t n_exc_k = hdr.n_obs - s_idx;
            rec[0] = u_k;
            rec[1] = (double)n_exc_k;
            if (n_exc_k >= 5 && (sorted_all[hdr.n_obs - 1] - u_k) > 0.0) {
                double sum_k = 0.0;
                for (size_t j = 0; j < n_exc_k; j++) {
                    double e = sorted_all[s_idx + j] - u_k;
                    y_buf[j] = e;
                    sum_k += e;
                }
                double me_k = sum_k / (double)n_exc_k;
                double max_yk = y_buf[n_exc_k - 1];
                double inv_mk = 1.0 / max_yk;
                double me_ks = me_k * inv_mk;
                double ss_k = 0.0;
                for (size_t j = 0; j < n_exc_k; j++) {
                    double d = y_buf[j] * inv_mk - me_ks;
                    ss_k += d * d;
                }
                double se_me_k = sqrt(ss_k / ((double)n_exc_k * (double)(n_exc_k - 1))) * max_yk;
                rec[2] = me_k;
                rec[3] = se_me_k;
                GpdFit fk = gpd_fit_mle(y_buf, z_buf, n_exc_k, max_yk, me_k);
                if (is_finite_bits(fk.ll) && is_finite_bits(fk.grad_norm) && fk.grad_norm <= 1e-6) {
                    double p_uk = (double)n_exc_k / (double)hdr.n_obs;
                    RiskMetrics rk1 = compute_var_es_ci(u_k, p_uk, hdr.n_obs, &fk, hdr.alpha1);
                    RiskMetrics rk2 = compute_var_es_ci(u_k, p_uk, hdr.n_obs, &fk, hdr.alpha2);

                    double bstar = fk.beta - fk.xi * u_k;
                    double se_bstar = NAN;
                    if (is_finite_bits(fk.se_xi) && is_finite_bits(fk.se_beta) && is_finite_bits(fk.cov_xi_beta)) {
                        double vb = fk.se_beta * fk.se_beta
                            - 2.0 * u_k * fk.cov_xi_beta
                            + u_k * u_k * fk.se_xi * fk.se_xi;
                        se_bstar = (vb >= 0.0) ? sqrt(vb) : NAN;
                    }
                    rec[4] = fk.xi;
                    rec[5] = fk.se_xi;
                    rec[6] = fk.beta;
                    rec[7] = fk.se_beta;
                    rec[8] = bstar;
                    rec[9] = se_bstar;
                    rec[10] = rk1.var;
                    rec[11] = rk1.es;
                    rec[12] = rk2.var;
                    rec[13] = rk2.es;
                } else {
                    for (int j = 4; j < (int)THRESH_REC_DOUBLES; j++) rec[j] = NAN;
                }
            } else {
                for (int j = 2; j < (int)THRESH_REC_DOUBLES; j++) rec[j] = NAN;
            }
        }
    }

    /* Step 4: Rolling Out-of-Sample Daily Backtest (zero look-ahead bias!) */
    BacktestSummary bts[4];
    memset(bts, 0, sizeof(bts));
    if (hdr.flags & FLAG_ROLLING) {
        size_t W = hdr.roll_win;
        size_t k_exc = hdr.roll_k_exc;
        memcpy(win_sorted, x, W * sizeof(double));
        heapsort_f64(win_sorted, W);

        double z1 = norm_ppf(hdr.alpha1);
        double z2 = norm_ppf(hdr.alpha2);
        double es_mult1 = (INV_SQRT_2PI * exp(-0.5 * z1 * z1)) / (1.0 - hdr.alpha1);
        double es_mult2 = (INV_SQRT_2PI * exp(-0.5 * z2 * z2)) / (1.0 - hdr.alpha2);

        double *oos_out = (double *)(out_buf + OUTPUT_HDR_BYTES + (size_t)hdr.n_thresh * THRESH_REC_BYTES);

        int prev_hit[4] = {-1, -1, -1, -1};
        double sum_ratio[4] = {0.0, 0.0, 0.0, 0.0};
        double sum_var[4] = {0.0, 0.0, 0.0, 0.0};
        double sum_es_fin[4] = {0.0, 0.0, 0.0, 0.0};
        size_t n_es_fin[4] = {0, 0, 0, 0};

        double sum_xi = 0.0, min_xi = INFINITY, max_xi = -INFINITY, max_gn = 0.0;

        for (size_t t = 0; t < n_oos; t++) {
            /* 4a. Exact trailing-window threshold & exceedances */
            double u_t = win_sorted[W - 1U - k_exc];
            size_t s_idx = W - k_exc;
            while (s_idx < W && win_sorted[s_idx] <= u_t) s_idx++;
            size_t n_exc_t = W - s_idx;

            double sum_yt = 0.0;
            for (size_t j = 0; j < n_exc_t; j++) {
                double e = win_sorted[s_idx + j] - u_t;
                y_buf[j] = e;
                sum_yt += e;
            }
            double max_yt = (n_exc_t > 0) ? y_buf[n_exc_t - 1] : 0.0;
            double p_ut = (double)n_exc_t / (double)W;

            GpdFit ft;
            RiskMetrics rt1, rt2;
            if (n_exc_t >= 5 && max_yt > 0.0) {
                ft = gpd_fit_mle(y_buf, z_buf, n_exc_t, max_yt, sum_yt / (double)n_exc_t);
                if (is_finite_bits(ft.ll) && is_finite_bits(ft.grad_norm) && ft.grad_norm <= 1e-6) {
                    rt1 = compute_var_es_ci(u_t, p_ut, W, &ft, hdr.alpha1);
                    rt2 = compute_var_es_ci(u_t, p_ut, W, &ft, hdr.alpha2);
                } else {
                    rt1.var = NAN; rt1.es = NAN; rt1.se_var = NAN; rt1.se_es = NAN;
                    rt2.var = NAN; rt2.es = NAN; rt2.se_var = NAN; rt2.se_es = NAN;
                }
            } else {
                ft.xi = 0.0;
                ft.beta = (n_exc_t > 0) ? (sum_yt / (double)n_exc_t) : 1e-6;
                ft.grad_norm = 0.0;
                ft.se_xi = NAN;
                ft.se_beta = NAN;
                ft.cov_xi_beta = NAN;
                rt1.var = u_t;
                rt1.es = u_t;
                rt2.var = u_t;
                rt2.es = u_t;
            }

            sum_xi += ft.xi;
            if (ft.xi < min_xi) min_xi = ft.xi;
            if (ft.xi > max_xi) max_xi = ft.xi;
            if (ft.grad_norm > max_gn) max_gn = ft.grad_norm;

            /* 4b. Overflow-safe scaled & median-shifted Rolling Gaussian benchmark */
            double lo_w = fabs(win_sorted[0]);
            double hi_w = fabs(win_sorted[W - 1U]);
            double scale_w = (lo_w > hi_w) ? lo_w : hi_w;
            double mu_w = 0.0, sig_w = 0.0;
            if (scale_w > 0.0) {
                double inv_sc = 1.0 / scale_w;
                double c_s = win_sorted[W >> 1] * inv_sc;
                double sum_d = 0.0, sum_d2 = 0.0;
                for (size_t j = 0; j < W; j++) {
                    double d = win_sorted[j] * inv_sc - c_s;
                    sum_d += d;
                    sum_d2 += d * d;
                }
                double mu_d = sum_d / (double)W;
                double var_d = (sum_d2 - mu_d * sum_d) / (double)(W - 1U);
                mu_w = (c_s + mu_d) * scale_w;
                sig_w = (var_d > 0.0) ? (sqrt(var_d) * scale_w) : 0.0;
            }

            double n_var1 = mu_w + z1 * sig_w;
            double n_es1 = mu_w + es_mult1 * sig_w;
            double n_var2 = mu_w + z2 * sig_w;
            double n_es2 = mu_w + es_mult2 * sig_w;
            if (!is_finite_bits(n_var1) || !is_finite_bits(n_es1) ||
                !is_finite_bits(n_var2) || !is_finite_bits(n_es2)) {
                free(out_buf);
                free(y_buf);
                free(z_buf);
                free(sorted_all);
                free(win_sorted);
                munmap(map, (size_t)fsize);
                return EXIT_SOLVER_FAIL;
            }

            /* 4c. Out-of-sample evaluation on day W + t */
            double L_day = x[W + t];
            double vars[4] = {rt1.var, rt2.var, n_var1, n_var2};
            double ess[4] = {rt1.es, rt2.es, n_es1, n_es2};

            for (int b = 0; b < 4; b++) {
                int hit = (L_day > vars[b]) ? 1 : 0;
                bts[b].hits += (double)hit;
                if (prev_hit[b] >= 0) {
                    if (prev_hit[b] == 0 && hit == 0) bts[b].n00 += 1.0;
                    else if (prev_hit[b] == 0 && hit == 1) bts[b].n01 += 1.0;
                    else if (prev_hit[b] == 1 && hit == 0) bts[b].n10 += 1.0;
                    else bts[b].n11 += 1.0;
                }
                prev_hit[b] = hit;
                sum_var[b] += vars[b];
                if (is_finite_bits(ess[b])) {
                    sum_es_fin[b] += ess[b];
                    n_es_fin[b]++;
                    if (hit) {
                        if (ess[b] > 0.0) sum_ratio[b] += L_day / ess[b];
                        else sum_ratio[b] = NAN;
                    }
                } else {
                    uint64_t eb;
                    memcpy(&eb, &ess[b], sizeof(eb));
                    if (eb == 0x7FF0000000000000ULL) {
                        bts[b].n_inf_es += 1.0;
                    } else if (hit) {
                        sum_ratio[b] = NAN;
                    }
                }
            }

            /* Store daily OOS record */
            double *orec = oos_out + t * OOS_REC_DOUBLES;
            orec[0] = ft.xi;
            orec[1] = ft.beta;
            orec[2] = rt1.var;
            orec[3] = rt1.es;
            orec[4] = rt2.var;
            orec[5] = rt2.es;
            orec[6] = n_var1;
            orec[7] = n_es1;

            /* 4d. Advance sorted sliding window by 1 day */
            if (t + 1 < n_oos) {
                sliding_window_replace(win_sorted, W, x[t], x[W + t]);
            }
        }

        double alphas[4] = {hdr.alpha1, hdr.alpha2, hdr.alpha1, hdr.alpha2};
        for (int b = 0; b < 4; b++) {
            finalize_backtest_summary(&bts[b], n_oos, alphas[b], sum_ratio[b], sum_var[b], sum_es_fin[b], n_es_fin[b]);
            if (b < 2) {
                bts[b].mean_xi = sum_xi / (double)n_oos;
                bts[b].min_xi = min_xi;
                bts[b].max_xi = max_xi;
                bts[b].max_grad_norm = max_gn;
            }
        }
    }

    uint64_t t1 = read_cntvct();
    /* ======================== END TIMED REGION ======================== */

    uint64_t freq = read_cntfrq();
    uint64_t ticks = t1 - t0;
    uint64_t elapsed_ns = ticks_to_ns(ticks, freq);

    /* Pack fixed 1024-byte output header */
    memcpy(out_buf, "EVTOUT1\0", 8);
    uint32_t u32s[6] = {1U, hdr.flags, hdr.n_obs, hdr.n_thresh, (uint32_t)n_oos, 0U};
    memcpy(out_buf + 8, u32s, sizeof(u32s));
    uint64_t u64s[4] = {ticks, freq, elapsed_ns, (uint64_t)n_exc_main};
    memcpy(out_buf + 32, u64s, sizeof(u64s));

    double eval_arr[6] = {
        ev_oracle.ll, ev_oracle.g_xi, ev_oracle.g_beta,
        ev_oracle.h_xx, ev_oracle.h_xb, ev_oracle.h_bb
    };
    memcpy(out_buf + 64, eval_arr, sizeof(eval_arr));

    double main_arr[24] = {
        p_u_main, me_main, se_me_main,
        main_fit.xi, main_fit.beta, main_fit.beta - main_fit.xi * hdr.u_main,
        main_fit.ll, main_fit.grad_norm,
        main_fit.se_xi, main_fit.se_beta, main_fit.cov_xi_beta,
        rm1.var, rm1.se_var, rm1.es, rm1.se_es,
        rm2.var, rm2.se_var, rm2.es, rm2.se_es,
        var1_prof_lo, var1_prof_hi, var2_prof_lo, var2_prof_hi,
        max_y
    };
    memcpy(out_buf + 112, main_arr, sizeof(main_arr));
    memcpy(out_buf + 304, decl_block, sizeof(decl_block));
    for (int b = 0; b < 4; b++) {
        memcpy(out_buf + 400 + b * 144, &bts[b], sizeof(BacktestSummary));
    }

    int rc = write_all(out_path, out_buf, out_bytes, st_in.st_dev, st_in.st_ino);
    free(out_buf);
    free(y_buf);
    free(z_buf);
    free(sorted_all);
    free(win_sorted);
    munmap(map, (size_t)fsize);
    return rc;
}
