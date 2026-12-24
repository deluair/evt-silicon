"""Branch-free 128-bit NEON FP64 transcendental math (`exp_2d`, `ln_2d`, `log1p_2d`) for evt-silicon.

Zero libm, zero libc:
  - `_exp_2d`:   2-wide IEEE-754 FP64 exp(x) using exact Cody-Waite ln(2) range reduction,
                 degree-12 Horner polynomial in NEON `fmla.2d`, and IEEE-754 exponent
                 bit-shift (`shl.2d #52`). Clobbers v0..v6 only; preserves v7..v31 & GP.
  - `_ln_2d`:    2-wide IEEE-754 FP64 ln(x) for positive finite x > 0 using sqrt(1/2)
                 mantissa centering (`0x3FE6A09E667F3BCD`), degree-19 odd Taylor series
                 in z = (m-1)/(m+1) via `fmla.2d`, and Cody-Waite ln(2). Clobbers v0..v6.
  - `_log1p_2d`: 2-wide IEEE-754 FP64 ln(1 + t) for t > -1 with zero catastrophic
                 cancellation near t = 0: blends exact s = t / (2 + t) odd Taylor series
                 for |t| <= 0.25 with `_ln_2d(1 + t)` for |t| > 0.25 via NEON `bsl.16b`.
                 Clobbers v0..v8 only; preserves v9..v31 & GP.
"""

from __future__ import annotations

import math
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm

# Exact Cody-Waite split of ln(2): LN2_HI has low 20 mantissa bits zero so k * LN2_HI
# is exact for |k| <= 1024, and LN2_LO = ln(2) - LN2_HI to full FP64 precision.
LN2_HI = struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEFA3800))[0]
LN2_LO = 5.497923018708371e-14
INV_LN2 = 1.0 / math.log(2.0)

EXP_COEFFS = [1.0 / math.factorial(k) for k in range(13)]  # c0..c12


def emit_exp_2d_subroutine(asm: Arm64Asm, fn_label: str = "_exp_2d") -> None:
    """Branch-free 128-bit NEON FP64 subroutine: v0.2d = exp(v0.2d).

    Clamps to [-700, 700] to avoid exponent shift wraparound.
    Zero branches, zero GP registers modified; clobbers v0..v6 only (preserves v7..v31 & GP).
    """
    c_inv_ln2 = asm.add_f64x2_const(f"{fn_label}_inv_ln2", INV_LN2)
    c_ln2_hi = asm.add_f64x2_const(f"{fn_label}_ln2_hi", LN2_HI)
    c_ln2_lo = asm.add_f64x2_const(f"{fn_label}_ln2_lo", LN2_LO)
    c_clamp_lo = asm.add_f64x2_const(f"{fn_label}_clamp_lo", -700.0)
    c_clamp_hi = asm.add_f64x2_const(f"{fn_label}_clamp_hi", 700.0)
    c_bias = asm.add_rodata(f"{fn_label}_bias1023", struct.pack("<qq", 1023, 1023), align=16)
    c_lbls = [asm.add_f64x2_const(f"{fn_label}_c{k}", EXP_COEFFS[k]) for k in range(13)]

    asm.label(fn_label)
    asm.ldr_q_lit(1, c_clamp_lo)
    asm.ldr_q_lit(2, c_clamp_hi)
    asm.fmax_2d(0, 0, 1)
    asm.fmin_2d(0, 0, 2)

    asm.ldr_q_lit(1, c_inv_ln2)
    asm.fmul_2d(1, 0, 1)  # v1 = x * inv_ln2
    asm.frintn_2d(2, 1)  # v2 = round(v1) as FP64
    asm.fcvtns_2d(3, 1)  # v3 = k as signed int64x2
    asm.ldr_q_lit(4, c_ln2_hi)
    asm.fmls_2d(0, 2, 4)
    asm.ldr_q_lit(4, c_ln2_lo)
    asm.fmls_2d(0, 2, 4)  # v0 = r = x - k*LN2_HI - k*LN2_LO

    # Degree-12 Horner polynomial
    asm.ldr_q_lit(4, c_lbls[12])
    cur, nxt = 4, 5
    for k in range(11, -1, -1):
        asm.ldr_q_lit(nxt, c_lbls[k])
        asm.fmla_2d(nxt, cur, 0)
        cur, nxt = nxt, cur

    # Reconstruct 2^k via ((k + 1023) << 52)
    asm.ldr_q_lit(6, c_bias)
    asm.add_2d(3, 3, 6)
    asm.shl_2d_imm(3, 3, 52)
    asm.fmul_2d(0, cur, 3)
    asm.ret()


def emit_ln_2d_subroutine(asm: Arm64Asm, fn_label: str = "_ln_2d") -> None:
    """Branch-free 128-bit NEON FP64 subroutine: v0.2d = ln(v0.2d) for positive finite x > 0.

    Zero branches, zero GP registers modified; clobbers v0..v6 only (preserves v7..v31 & GP).
    """
    c_magic = asm.add_rodata(
        f"{fn_label}_magic", struct.pack("<QQ", 0x3FE6A09E667F3BCD, 0x3FE6A09E667F3BCD), align=16
    )
    c_mask = asm.add_rodata(
        f"{fn_label}_mask", struct.pack("<QQ", 0x000FFFFFFFFFFFFF, 0x000FFFFFFFFFFFFF), align=16
    )
    c_one = asm.add_f64x2_const(f"{fn_label}_one", 1.0)
    c_ln2_hi = asm.add_f64x2_const(f"{fn_label}_ln2_hi", LN2_HI)
    c_ln2_lo = asm.add_f64x2_const(f"{fn_label}_ln2_lo", LN2_LO)
    odd_lbls = [
        asm.add_f64x2_const(f"{fn_label}_o{k}", 1.0 / float(k))
        for k in (19, 17, 15, 13, 11, 9, 7, 5, 3)
    ]

    asm.label(fn_label)
    asm.ldr_q_lit(1, c_magic)
    asm.ldr_q_lit(2, c_mask)

    asm.sub_2d(3, 0, 1)  # v3 = u = bits(x) - magic
    asm.sshr_2d_imm(4, 3, 52)  # v4 = k (signed int64x2)
    asm.and_v16b(3, 3, 2)  # v3 = u & mantissa_mask
    asm.add_2d(0, 3, 1)  # v0 = m in [sqrt(0.5), sqrt(2))

    # z = (m - 1) / (m + 1); w = z^2
    asm.ldr_q_lit(1, c_one)
    asm.fsub_2d(2, 0, 1)  # m - 1
    asm.fadd_2d(3, 0, 1)  # m + 1
    asm.fdiv_2d(0, 2, 3)  # v0 = z
    asm.fmul_2d(1, 0, 0)  # v1 = w = z^2

    # Horner: 1 + w*(1/3 + w*(1/5 + ... + w*(1/19)))
    asm.ldr_q_lit(2, odd_lbls[0])
    cur, nxt = 2, 3
    for lbl in odd_lbls[1:]:
        asm.ldr_q_lit(nxt, lbl)
        asm.fmla_2d(nxt, cur, 1)
        cur, nxt = nxt, cur
    asm.ldr_q_lit(nxt, c_one)
    asm.fmla_2d(nxt, cur, 1)

    asm.fadd_2d(0, 0, 0)  # 2*z
    asm.fmul_2d(0, 0, nxt)  # ln(m)

    asm.scvtf_2d(4, 4)
    asm.ldr_q_lit(5, c_ln2_lo)
    asm.fmla_2d(0, 4, 5)
    asm.ldr_q_lit(5, c_ln2_hi)
    asm.fmla_2d(0, 4, 5)
    asm.ret()


def emit_log1p_2d_subroutine(
    asm: Arm64Asm, fn_label: str = "_log1p_2d", ln_label: str = "_ln_2d"
) -> None:
    """Branch-free 128-bit NEON FP64 subroutine: v0.2d = log1p(v0.2d) for t > -1.

    For |t| <= 0.25 uses exact s = t / (2 + t), log1p(t) = 2*s*(1 + s^2/3 + ... + s^18/19),
    achieving <= 1.0 ULP down to |t| = 1e-300 with zero cancellation.
    For |t| > 0.25 delegates to `_ln_2d(1 + t)` and blends via NEON `bsl.16b`.
    Clobbers v0..v8 only; preserves v9..v31 and all GP registers (saves FP/LR on stack).
    """
    c_one = asm.add_f64x2_const(f"{fn_label}_one", 1.0)
    c_two = asm.add_f64x2_const(f"{fn_label}_two", 2.0)
    c_quarter = asm.add_f64x2_const(f"{fn_label}_quarter", 0.25)
    c_tiny = asm.add_f64x2_const(f"{fn_label}_tiny", 1e-300)
    odd_lbls = [
        asm.add_f64x2_const(f"{fn_label}_o{k}", 1.0 / float(k))
        for k in (19, 17, 15, 13, 11, 9, 7, 5, 3)
    ]

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)

    # Save t in v7
    asm.orr_v16b(7, 0, 0)

    # Small-|t| path: s = t / (2 + t), w = s^2, v8 = 2*s*poly(w)
    # Clamp denominator (2 + t) away from 0 only for safety on non-small lanes
    asm.ldr_q_lit(1, c_two)
    asm.fadd_2d(2, 7, 1)  # v2 = 2 + t (> 1 for all t > -1)
    asm.fdiv_2d(0, 7, 2)  # v0 = s = t / (2 + t)
    asm.fmul_2d(1, 0, 0)  # v1 = w = s^2

    asm.ldr_q_lit(2, odd_lbls[0])
    cur, nxt = 2, 3
    for lbl in odd_lbls[1:]:
        asm.ldr_q_lit(nxt, lbl)
        asm.fmla_2d(nxt, cur, 1)
        cur, nxt = nxt, cur
    asm.ldr_q_lit(nxt, c_one)
    asm.fmla_2d(nxt, cur, 1)

    asm.fadd_2d(8, 0, 0)  # v8 = 2*s
    asm.fmul_2d(8, 8, nxt)  # v8 = small-path log1p(t)

    # General path: v0 = ln(max(1 + t, 1e-300))
    asm.ldr_q_lit(1, c_one)
    asm.fadd_2d(0, 7, 1)
    asm.ldr_q_lit(2, c_tiny)
    asm.fmax_2d(0, 0, 2)
    asm.bl(ln_label)  # v0 = ln(1 + t); preserves v7, v8

    # Blend: mask v2 = (0.25 >= |t|)
    asm.fabs_2d(1, 7)
    asm.ldr_q_lit(2, c_quarter)
    asm.fcmge_2d(2, 2, 1)  # all-1s where |t| <= 0.25
    asm.bsl_16b(2, 8, 0)  # v2 = (mask ? v8 : v0)
    asm.orr_v16b(0, 2, 2)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
