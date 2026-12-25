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

from silicon.arm64 import Arm64Asm

# Exact Cody-Waite split of ln(2): LN2_HI has low 20 mantissa bits zero so k * LN2_HI
# is exact for |k| <= 1024, and LN2_LO = ln(2) - LN2_HI to full FP64 precision.
LN2_HI = struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEFA3800))[0]
LN2_LO = 5.497923018708371e-14
INV_LN2 = 1.0 / math.log(2.0)

EXP_COEFFS = [1.0 / math.factorial(k) for k in range(13)]  # c0..c12


def emit_exp_2d_subroutine(asm: Arm64Asm, fn_label: str = "_exp_2d") -> None:
    """Branch-free 128-bit NEON FP64 subroutine: v0.2d = exp(v0.2d) across full IEEE-754 range.

    Handles exact normals up to ln(DBL_MAX) (~709.7827), IEEE-754 subnormals down to
    ln(2^-1075) (~-745.1332) via split-k scaling 2^k = 2^(k>>1) * 2^(k - (k>>1)),
    exact +Inf overflow, and exact 0.0 underflow.
    Zero branches, zero GP registers modified; clobbers v0..v6 only (preserves v7..v31 & GP).
    """
    c_inv_ln2 = asm.add_f64x2_const(f"{fn_label}_inv_ln2", INV_LN2)
    c_ln2_hi = asm.add_f64x2_const(f"{fn_label}_ln2_hi", LN2_HI)
    c_ln2_lo = asm.add_f64x2_const(f"{fn_label}_ln2_lo", LN2_LO)
    c_udf = asm.add_rodata(
        f"{fn_label}_udf", struct.pack("<QQ", 0xC0874910D52D3052, 0xC0874910D52D3052), align=16
    )  # -745.1332191019412
    c_ovf = asm.add_rodata(
        f"{fn_label}_ovf", struct.pack("<QQ", 0x40862E42FEFA39EF, 0x40862E42FEFA39EF), align=16
    )  # +709.78271289338397
    c_pinf = asm.add_rodata(
        f"{fn_label}_pinf", struct.pack("<QQ", 0x7FF0000000000000, 0x7FF0000000000000), align=16
    )
    c_zero = asm.add_f64x2_const(f"{fn_label}_zero", 0.0)
    c_bias = asm.add_rodata(f"{fn_label}_bias1023", struct.pack("<qq", 1023, 1023), align=16)
    c_lbls = [asm.add_f64x2_const(f"{fn_label}_c{k}", EXP_COEFFS[k]) for k in range(13)]

    asm.label(fn_label)
    asm.orr_v16b(6, 0, 0)  # v6 = original x
    asm.ldr_q_lit(1, c_udf)
    asm.ldr_q_lit(2, c_ovf)
    asm.fmax_2d(0, 0, 1)
    asm.fmin_2d(0, 0, 2)

    asm.ldr_q_lit(1, c_inv_ln2)
    asm.fmul_2d(1, 0, 1)  # v1 = x_c * inv_ln2
    asm.frintn_2d(2, 1)  # v2 = round(v1) as FP64
    asm.fcvtns_2d(3, 1)  # v3 = k as signed int64x2 (in [-1075, +1024])
    asm.ldr_q_lit(4, c_ln2_hi)
    asm.fmls_2d(0, 2, 4)
    asm.ldr_q_lit(4, c_ln2_lo)
    asm.fmls_2d(0, 2, 4)  # v0 = r = x_c - k*LN2_HI - k*LN2_LO

    # Degree-12 Horner polynomial in v4/v5 (preserves v3=k, v6=x_orig)
    asm.ldr_q_lit(4, c_lbls[12])
    cur, nxt = 4, 5
    for k in range(11, -1, -1):
        asm.ldr_q_lit(nxt, c_lbls[k])
        asm.fmla_2d(nxt, cur, 0)
        cur, nxt = nxt, cur

    # Split-k reconstruction: k1 = k >> 1, k2 = k - k1; res = (p * 2^k1) * 2^k2
    asm.sshr_2d_imm(1, 3, 1)  # v1 = k1 in [-538, +512]
    asm.sub_2d(2, 3, 1)  # v2 = k2 in [-537, +512]
    asm.ldr_q_lit(3, c_bias)
    asm.add_2d(1, 1, 3)
    asm.shl_2d_imm(1, 1, 52)  # v1 = 2^k1
    asm.add_2d(2, 2, 3)
    asm.shl_2d_imm(2, 2, 52)  # v2 = 2^k2
    asm.fmul_2d(0, cur, 1)
    asm.fmul_2d(0, 0, 2)

    # Exact overflow (+Inf for x > OVF) and underflow (0.0 for x < UDF) via bsl.16b
    asm.ldr_q_lit(1, c_ovf)
    asm.fcmgt_2d(2, 6, 1)  # mask: x_orig > OVF
    asm.ldr_q_lit(3, c_pinf)
    asm.bsl_16b(2, 3, 0)  # v2 = (x > OVF ? +Inf : res)

    asm.ldr_q_lit(1, c_udf)
    asm.fcmgt_2d(0, 1, 6)  # mask: UDF > x_orig
    asm.ldr_q_lit(3, c_zero)
    asm.bsl_16b(0, 3, 2)  # v0 = (x < UDF ? 0.0 : v2)
    asm.ret()


def emit_ln_2d_subroutine(asm: Arm64Asm, fn_label: str = "_ln_2d") -> None:
    """Branch-free 128-bit NEON FP64 subroutine: v0.2d = ln(v0.2d) for all positive finite x > 0.

    Includes branchless 2^54 subnormal normalization (accurate down to 5e-324 = 2^-1074).
    Zero branches, zero GP registers modified; clobbers v0..v6 only (preserves v7..v31 & GP).
    """
    c_min_norm = asm.add_rodata(
        f"{fn_label}_min_norm", struct.pack("<QQ", 0x0010000000000000, 0x0010000000000000), align=16
    )  # 2^-1022
    c_two54 = asm.add_f64x2_const(f"{fn_label}_two54", float(1 << 54))
    c_neg54 = asm.add_rodata(f"{fn_label}_neg54", struct.pack("<qq", -54, -54), align=16)
    c_izero = asm.add_rodata(f"{fn_label}_izero", struct.pack("<qq", 0, 0), align=16)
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
    # Branchless subnormal normalization: if x < 2^-1022, multiply by 2^54 and set k_adj = -54
    asm.ldr_q_lit(1, c_min_norm)
    asm.fcmgt_2d(5, 1, 0)  # v5 = mask (2^-1022 > x)
    asm.ldr_q_lit(2, c_two54)
    asm.fmul_2d(3, 0, 2)  # v3 = x * 2^54
    asm.orr_v16b(4, 5, 5)
    asm.bsl_16b(4, 3, 0)  # v4 = x_norm
    asm.orr_v16b(0, 4, 4)
    asm.ldr_q_lit(1, c_neg54)
    asm.ldr_q_lit(2, c_izero)
    asm.bsl_16b(5, 1, 2)  # v5 = k_adj (-54 if subnormal else 0)

    asm.ldr_q_lit(1, c_magic)
    asm.ldr_q_lit(2, c_mask)

    asm.sub_2d(3, 0, 1)  # v3 = u = bits(x_norm) - magic
    asm.sshr_2d_imm(4, 3, 52)  # v4 = k_raw (signed int64x2)
    asm.add_2d(4, 4, 5)  # v4 = k = k_raw + k_adj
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
    """Leaf branch-free 128-bit NEON FP64 subroutine: v0.2d = log1p(v0.2d) for t > -1.

    For |t| < 1e-16 returns t directly (0 ULP down to subnormal 5e-324 with zero underflow).
    For 1e-16 <= |t| <= 0.25 uses exact s = t / (2 + t), log1p(t) = 2*s*(1 + s^2/3 + ... + s^18/19).
    For |t| > 0.25 computes normal-domain ln(max(1 + t, 1e-300)) inline (zero bl/stack overhead,
    zero dead subnormal check on >= 1e-300, overlapped fdiv.2d, Even-Odd Split Horner) and blends
    via NEON `bsl.16b`. Clobbers v0..v8 only; preserves v9..v31 and all GP registers.
    """
    _ = ln_label
    c_one = asm.add_f64x2_const(f"{fn_label}_one", 1.0)
    c_two = asm.add_f64x2_const(f"{fn_label}_two", 2.0)
    c_quarter = asm.add_f64x2_const(f"{fn_label}_quarter", 0.25)
    c_1e_16 = asm.add_f64x2_const(f"{fn_label}_1e_16", 1e-16)
    c_tiny = asm.add_f64x2_const(f"{fn_label}_tiny", 1e-300)
    c_magic = asm.add_rodata(
        f"{fn_label}_magic", struct.pack("<QQ", 0x3FE6A09E667F3BCD, 0x3FE6A09E667F3BCD), align=16
    )
    c_mask = asm.add_rodata(
        f"{fn_label}_mask", struct.pack("<QQ", 0x000FFFFFFFFFFFFF, 0x000FFFFFFFFFFFFF), align=16
    )
    c_ln2_hi = asm.add_f64x2_const(f"{fn_label}_ln2_hi", LN2_HI)
    c_ln2_lo = asm.add_f64x2_const(f"{fn_label}_ln2_lo", LN2_LO)
    o_lbl = {
        k: asm.add_f64x2_const(f"{fn_label}_o{k}", 1.0 / float(k))
        for k in (19, 17, 15, 13, 11, 9, 7, 5, 3)
    }

    asm.label(fn_label)
    # Save t in v7 (leaf function: zero stack frame, zero bl)
    asm.orr_v16b(7, 0, 0)

    # Normal-domain mantissa reduction on max(1 + t, 1e-300) (>= 1e-300 > 2^-1022, never subnormal)
    asm.ldr_q_lit(1, c_one)
    asm.fadd_2d(0, 7, 1)
    asm.ldr_q_lit(2, c_tiny)
    asm.fmax_2d(0, 0, 2)
    asm.ldr_q_lit(2, c_magic)
    asm.ldr_q_lit(3, c_mask)
    asm.sub_2d(4, 0, 2)  # u
    asm.sshr_2d_imm(6, 4, 52)  # v6 = k (signed int64)
    asm.and_v16b(4, 4, 3)
    asm.add_2d(0, 4, 2)  # v0 = m
    asm.fsub_2d(2, 0, 1)  # v2 = m - 1
    asm.fadd_2d(3, 0, 1)  # v3 = m + 1
    asm.ldr_q_lit(4, c_two)
    asm.fadd_2d(4, 7, 4)  # v4 = 2 + t

    # Overlap both independent NEON FP64 divides back-to-back
    asm.fdiv_2d(0, 7, 4)  # v0 = s = t / (2 + t)
    asm.fdiv_2d(1, 2, 3)  # v1 = z = (m - 1) / (m + 1)

    # Small-|t| Even-Odd Split Horner (3-reg cyclic rotation v4/v5/v8) -> v8 = small_res
    asm.fmul_2d(2, 0, 0)  # v2 = w_s = s^2
    asm.fmul_2d(3, 2, 2)  # v3 = w_s^2
    asm.ldr_q_lit(4, o_lbl[17])
    asm.ldr_q_lit(5, o_lbl[19])
    ce, co, fr = 4, 5, 8
    for ev_lbl, od_lbl in (
        (o_lbl[13], o_lbl[15]),
        (o_lbl[9], o_lbl[11]),
        (o_lbl[5], o_lbl[7]),
        (c_one, o_lbl[3]),
    ):
        asm.ldr_q_lit(fr, ev_lbl)
        asm.fmla_2d(fr, ce, 3)
        ce, fr = fr, ce
        asm.ldr_q_lit(fr, od_lbl)
        asm.fmla_2d(fr, co, 3)
        co, fr = fr, co
    asm.fmla_2d(ce, co, 2)  # pe + w_s * po
    asm.fadd_2d(0, 0, 0)  # 2*s
    asm.fmul_2d(8, 0, ce)  # v8 = small-path log1p(t)

    # General ln(1 + t) Even-Odd Split Horner (3-reg cyclic rotation v4/v5/v0) -> v0 = gen_res
    asm.fmul_2d(2, 1, 1)  # v2 = w_m = z^2
    asm.fmul_2d(3, 2, 2)  # v3 = w_m^2
    asm.ldr_q_lit(4, o_lbl[17])
    asm.ldr_q_lit(5, o_lbl[19])
    ce, co, fr = 4, 5, 0
    for ev_lbl, od_lbl in (
        (o_lbl[13], o_lbl[15]),
        (o_lbl[9], o_lbl[11]),
        (o_lbl[5], o_lbl[7]),
        (c_one, o_lbl[3]),
    ):
        asm.ldr_q_lit(fr, ev_lbl)
        asm.fmla_2d(fr, ce, 3)
        ce, fr = fr, ce
        asm.ldr_q_lit(fr, od_lbl)
        asm.fmla_2d(fr, co, 3)
        co, fr = fr, co
    asm.fmla_2d(ce, co, 2)  # pe + w_m * po
    asm.fadd_2d(1, 1, 1)  # 2*z
    asm.fmul_2d(0, 1, ce)  # ln(m)
    asm.scvtf_2d(6, 6)
    asm.ldr_q_lit(2, c_ln2_lo)
    asm.fmla_2d(0, 6, 2)
    asm.ldr_q_lit(2, c_ln2_hi)
    asm.fmla_2d(0, 6, 2)  # v0 = ln(1 + t)

    # Blend: mask v2 = (0.25 >= |t|)
    asm.fabs_2d(1, 7)
    asm.ldr_q_lit(2, c_quarter)
    asm.fcmge_2d(2, 2, 1)  # all-1s where |t| <= 0.25
    asm.bsl_16b(2, 8, 0)  # v2 = (mask ? v8 : v0)

    # Tiny-|t| exact identity: for |t| < 1e-16, log1p(t) == t to < 0.5 ULP (subnormal-safe!)
    asm.ldr_q_lit(0, c_1e_16)
    asm.fcmgt_2d(0, 0, 1)  # all-1s where |t| < 1e-16
    asm.bsl_16b(0, 7, 2)  # v0 = (|t| < 1e-16 ? t : v2)
    asm.ret()
