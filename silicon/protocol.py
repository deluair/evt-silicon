"""Binary I/O protocol (`EVT1` / `EVTOUT1`) shared by ARM64, C baselines, and Python oracle."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

INPUT_MAGIC = b"EVT1\x00\x00\x00\x00"
OUTPUT_MAGIC = b"EVTOUT1\x00"
PROTOCOL_VERSION = 1

INPUT_HDR_BYTES = 128
OUTPUT_HDR_BYTES = 1024
THRESH_REC_DOUBLES = 14
THRESH_REC_BYTES = THRESH_REC_DOUBLES * 8  # 112 B
OOS_REC_DOUBLES = 8
OOS_REC_BYTES = OOS_REC_DOUBLES * 8  # 64 B

# Feature flags
FLAG_ROLLING = 1 << 0
FLAG_DECLUSTER = 1 << 1
FLAG_PROFILE_CI = 1 << 2
FLAG_MATH_SELFTEST = 1 << 3

# Hard bounds enforced identically across ARM64, NEON-C, and Scalar-C
MAX_N_OBS = 100_000
MIN_N_OBS = 20
MAX_N_THRESH = 64
MIN_ROLL_WIN = 20
MIN_ROLL_K_EXC = 10
MAX_DECLUSTER_RUN = 100

# Deterministic exit codes
EXIT_OK = 0
EXIT_BAD_ARGC = 1
EXIT_IO_ERROR = 2
EXIT_BAD_INPUT = 3
EXIT_OUTPUT_OPEN_OR_ALIAS = 4
EXIT_OUTPUT_WRITE = 5
EXIT_MMAP_FAIL = 6
EXIT_INSUFFICIENT_EXCEEDANCES = 11
EXIT_SOLVER_FAIL = 12

# Input header struct (128 bytes):
#   8s       magic
#   8I       version, flags, n_obs, n_thresh, roll_win, roll_k_exc, decluster_run, reserved
#   5d       u_main, alpha1, alpha2, eval_xi, eval_beta
#   48s      pad
INPUT_HDR_FMT = "<8s8I5d48s"
assert struct.calcsize(INPUT_HDR_FMT) == INPUT_HDR_BYTES

BACKTEST_BLOCK_DOUBLES = 18
BACKTEST_BLOCK_NAMES = (
    "hits",
    "hit_rate",
    "n00",
    "n01",
    "n10",
    "n11",
    "lr_uc",
    "lr_ind",
    "lr_cc",
    "acerbi_z1",
    "acerbi_z2",
    "mean_var",
    "mean_es",
    "n_inf_es",
    "mean_xi",
    "min_xi",
    "max_xi",
    "max_grad_norm",
)

THRESH_REC_NAMES = (
    "u",
    "n_exc",
    "mean_excess",
    "se_mean_excess",
    "xi",
    "se_xi",
    "beta",
    "se_beta",
    "beta_star",
    "se_beta_star",
    "var1",
    "es1",
    "var2",
    "es2",
)

OOS_REC_NAMES = (
    "xi",
    "beta",
    "var1",
    "es1",
    "var2",
    "es2",
    "norm_var1",
    "norm_es1",
)


def pack_input(
    x: np.ndarray,
    *,
    u_main: float = 0.0,
    thresh_q: np.ndarray | None = None,
    flags: int = 0,
    roll_win: int = 0,
    roll_k_exc: int = 0,
    decluster_run: int = 5,
    alpha1: float = 0.99,
    alpha2: float = 0.995,
    eval_xi: float = 0.25,
    eval_beta: float = 1.0,
) -> bytes:
    x_arr = np.ascontiguousarray(x, dtype="<f8")
    q_arr = (
        np.ascontiguousarray(thresh_q, dtype="<f8")
        if thresh_q is not None and len(thresh_q) > 0
        else np.empty(0, dtype="<f8")
    )
    hdr = struct.pack(
        INPUT_HDR_FMT,
        INPUT_MAGIC,
        PROTOCOL_VERSION,
        int(flags),
        int(x_arr.size),
        int(q_arr.size),
        int(roll_win),
        int(roll_k_exc),
        int(decluster_run),
        0,
        float(u_main),
        float(alpha1),
        float(alpha2),
        float(eval_xi),
        float(eval_beta),
        b"\x00" * 48,
    )
    return hdr + q_arr.tobytes() + x_arr.tobytes()


@dataclass
class EvtOutput:
    version: int
    flags: int
    n_obs: int
    n_thresh: int
    n_oos: int
    ticks: int
    cntfrq_hz: int
    elapsed_ns: int
    n_exc_main: int
    eval_oracle: dict[str, float]
    main_fit: dict[str, float]
    decluster: dict[str, float]
    backtests: dict[str, dict[str, float]]
    thresholds: np.ndarray  # shape (n_thresh, 14)
    oos: np.ndarray  # shape (n_oos, 8)
    selftest: np.ndarray | None = None  # shape (n_obs, 3) when FLAG_MATH_SELFTEST


def unpack_output(raw: bytes) -> EvtOutput:
    if len(raw) < OUTPUT_HDR_BYTES:
        raise ValueError(f"Output too short: {len(raw)} < {OUTPUT_HDR_BYTES}")
    magic = raw[:8]
    if magic != OUTPUT_MAGIC:
        raise ValueError(f"Bad output magic: {magic!r}")
    version, flags, n_obs, n_thresh, n_oos, _res = struct.unpack_from("<6I", raw, 8)
    ticks, cntfrq_hz, elapsed_ns, n_exc_main = struct.unpack_from("<4Q", raw, 32)

    eval_vals = struct.unpack_from("<6d", raw, 64)
    eval_oracle = dict(
        zip(
            ("ll", "g_xi", "g_beta", "h_xx", "h_xb", "h_bb"),
            eval_vals,
        )
    )

    main_keys = (
        "p_u",
        "mean_excess",
        "se_mean_excess",
        "xi",
        "beta",
        "beta_star",
        "ll",
        "grad_norm",
        "se_xi",
        "se_beta",
        "cov_xi_beta",
        "var1",
        "se_var1",
        "es1",
        "se_es1",
        "var2",
        "se_var2",
        "es2",
        "se_es2",
        "var1_prof_lo",
        "var1_prof_hi",
        "var2_prof_lo",
        "var2_prof_hi",
        "max_y",
    )
    main_fit = dict(zip(main_keys, struct.unpack_from("<24d", raw, 112)))

    decl_keys = (
        "n_clusters",
        "extremal_index",
        "xi",
        "beta",
        "ll",
        "se_xi",
        "se_beta",
        "var1",
        "es1",
        "var2",
        "es2",
        "p_u",
    )
    decluster = dict(zip(decl_keys, struct.unpack_from("<12d", raw, 304)))

    bt_names = ("evt_alpha1", "evt_alpha2", "norm_alpha1", "norm_alpha2")
    backtests: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(bt_names):
        vals = struct.unpack_from(f"<{BACKTEST_BLOCK_DOUBLES}d", raw, 400 + idx * 144)
        backtests[name] = dict(zip(BACKTEST_BLOCK_NAMES, vals))

    tail = raw[OUTPUT_HDR_BYTES:]
    if flags & FLAG_MATH_SELFTEST:
        expected = n_obs * 3 * 8
        if len(tail) != expected:
            raise ValueError(f"Selftest tail mismatch: {len(tail)} != {expected}")
        st = np.frombuffer(tail, dtype="<f8").reshape(n_obs, 3).copy()
        return EvtOutput(
            version=version,
            flags=flags,
            n_obs=n_obs,
            n_thresh=0,
            n_oos=0,
            ticks=ticks,
            cntfrq_hz=cntfrq_hz,
            elapsed_ns=elapsed_ns,
            n_exc_main=0,
            eval_oracle=eval_oracle,
            main_fit=main_fit,
            decluster=decluster,
            backtests=backtests,
            thresholds=np.empty((0, THRESH_REC_DOUBLES), dtype=np.float64),
            oos=np.empty((0, OOS_REC_DOUBLES), dtype=np.float64),
            selftest=st,
        )

    th_bytes = n_thresh * THRESH_REC_BYTES
    oos_bytes = n_oos * OOS_REC_BYTES
    if len(tail) != th_bytes + oos_bytes:
        raise ValueError(f"Output payload mismatch: {len(tail)} != {th_bytes + oos_bytes}")
    thresholds = (
        np.frombuffer(tail[:th_bytes], dtype="<f8").reshape(n_thresh, THRESH_REC_DOUBLES).copy()
        if n_thresh > 0
        else np.empty((0, THRESH_REC_DOUBLES), dtype=np.float64)
    )
    oos = (
        np.frombuffer(tail[th_bytes:], dtype="<f8").reshape(n_oos, OOS_REC_DOUBLES).copy()
        if n_oos > 0
        else np.empty((0, OOS_REC_DOUBLES), dtype=np.float64)
    )
    return EvtOutput(
        version=version,
        flags=flags,
        n_obs=n_obs,
        n_thresh=n_thresh,
        n_oos=n_oos,
        ticks=ticks,
        cntfrq_hz=cntfrq_hz,
        elapsed_ns=elapsed_ns,
        n_exc_main=n_exc_main,
        eval_oracle=eval_oracle,
        main_fit=main_fit,
        decluster=decluster,
        backtests=backtests,
        thresholds=thresholds,
        oos=oos,
        selftest=None,
    )
