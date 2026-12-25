"""Raw ARM64+NEON numerical subroutines for evt-silicon (zero libc, zero libm).

All routines strictly observe macOS ARM64 ABI conventions:
  - Callee-saved GP registers: x19..x28, FP (x29), LR (x30)
  - Platform register x18: NEVER touched
  - Zero `b.lt` / `b.le` / `fmaxnm` / `fminnm` instructions (ordered FP checks only)
  - Zero Reg-31 / SP / XZR misuse (`movz rd, #0` for zeroing)
"""

from __future__ import annotations

import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm


def _save_callee_d(asm: Arm64Asm, regs: list[int]) -> int:
    """Push pairs of FP64 registers onto SP (16-byte aligned); returns total bytes pushed."""
    n_pairs = (len(regs) + 1) // 2
    total = n_pairs * 16
    if total == 0:
        return 0
    asm.sub_imm(SP, SP, total)
    for i in range(0, len(regs), 2):
        r1 = regs[i]
        r2 = regs[i + 1] if i + 1 < len(regs) else regs[i]
        asm.stp_d(r1, r2, SP, i * 8)
    return total


def _restore_callee_d(asm: Arm64Asm, regs: list[int]) -> None:
    n_pairs = (len(regs) + 1) // 2
    total = n_pairs * 16
    if total == 0:
        return
    for i in range(0, len(regs), 2):
        r1 = regs[i]
        r2 = regs[i + 1] if i + 1 < len(regs) else regs[i]
        if i + 1 < len(regs):
            asm.ldp_d(r1, r2, SP, i * 8)
        else:
            asm.ldr_d(r1, SP, i * 8)
    asm.add_imm(SP, SP, total)


def emit_scalar_math_helpers(asm: Arm64Asm) -> None:
    """Emit scalar wrappers (_exp_d, _ln_d, _log1p_d), _expm1_over_w, _d_expm1_over_w, _norm_ppf, _xlogp."""
    # Scalar tail-call wrappers into 2xFP64 NEON routines
    asm.label("_exp_d")
    asm.dup_2d_elem0(0, 0)
    asm.b("_exp_2d")

    asm.label("_ln_d")
    asm.dup_2d_elem0(0, 0)
    asm.b("_ln_2d")

    asm.label("_log1p_d")
    asm.dup_2d_elem0(0, 0)
    asm.b("_log1p_2d")

    # Shared scalar FP constants
    c_zero = asm.add_f64_const("_k_zero", 0.0)
    c_one = asm.add_f64_const("_k_one", 1.0)
    c_half = asm.add_f64_const("_k_half", 0.5)
    c_1e_3 = asm.add_f64_const("_k_1e_3", 1e-3)
    c_em1_c5 = asm.add_f64_const("_k_em1_c5", 1.0 / 720.0)
    c_em1_c4 = asm.add_f64_const("_k_em1_c4", 1.0 / 120.0)
    c_em1_c3 = asm.add_f64_const("_k_em1_c3", 1.0 / 24.0)
    c_em1_c2 = asm.add_f64_const("_k_em1_c2", 1.0 / 6.0)
    c_dem1_c4 = asm.add_f64_const("_k_dem1_c4", 1.0 / 144.0)
    c_dem1_c3 = asm.add_f64_const("_k_dem1_c3", 1.0 / 30.0)
    c_dem1_c2 = asm.add_f64_const("_k_dem1_c2", 0.125)
    c_dem1_c1 = asm.add_f64_const("_k_dem1_c1", 1.0 / 3.0)
    c_neg1e300 = asm.add_f64_const("_k_neg1e300", -1e300)

    # _expm1_over_w: d0 = w -> d0 = (exp(w) - 1) / w (smooth Taylor for |w| < 1e-3)
    # Clobbers v0..v7. Preserves v8..v31 and all GP.
    asm.label("_expm1_over_w")
    asm.stp_pre(FP, LR, SP, -16)
    asm.fabs_d(1, 0)
    asm.ldr_d_lit(2, c_1e_3)
    asm.fcmp_d(1, 2)
    asm.b_cond("ge", "_em1w_gen")
    asm.ldr_d_lit(1, c_em1_c5)
    asm.ldr_d_lit(2, c_em1_c4)
    asm.fmadd_d(1, 1, 0, 2)
    asm.ldr_d_lit(2, c_em1_c3)
    asm.fmadd_d(1, 1, 0, 2)
    asm.ldr_d_lit(2, c_em1_c2)
    asm.fmadd_d(1, 1, 0, 2)
    asm.ldr_d_lit(2, c_half)
    asm.fmadd_d(1, 1, 0, 2)
    asm.ldr_d_lit(2, c_one)
    asm.fmadd_d(0, 1, 0, 2)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_em1w_gen")
    asm.fmov_d(7, 0)  # d7 = w (preserved across _exp_d!)
    asm.bl("_exp_d")  # d0 = exp(w)
    asm.ldr_d_lit(1, c_one)
    asm.fsub_d(0, 0, 1)
    asm.fdiv_d(0, 0, 7)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _d_expm1_over_w: d0 = w -> d0 = (w*exp(w) - exp(w) + 1) / w^2 (smooth for |w| < 1e-3)
    # Clobbers v0..v7. Preserves v8..v31 and all GP.
    asm.label("_d_expm1_over_w")
    asm.stp_pre(FP, LR, SP, -16)
    asm.fabs_d(1, 0)
    asm.ldr_d_lit(2, c_1e_3)
    asm.fcmp_d(1, 2)
    asm.b_cond("ge", "_dem1w_gen")
    asm.ldr_d_lit(1, c_dem1_c4)
    asm.ldr_d_lit(2, c_dem1_c3)
    asm.fmadd_d(1, 1, 0, 2)
    asm.ldr_d_lit(2, c_dem1_c2)
    asm.fmadd_d(1, 1, 0, 2)
    asm.ldr_d_lit(2, c_dem1_c1)
    asm.fmadd_d(1, 1, 0, 2)
    asm.ldr_d_lit(2, c_half)
    asm.fmadd_d(0, 1, 0, 2)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_dem1w_gen")
    asm.fmov_d(7, 0)  # d7 = w
    asm.bl("_exp_d")  # d0 = ew
    asm.ldr_d_lit(1, c_one)
    asm.fsub_d(2, 7, 1)  # w - 1
    asm.fmadd_d(0, 2, 0, 1)  # (w - 1)*ew + 1
    asm.fmul_d(1, 7, 7)  # w^2
    asm.fdiv_d(0, 0, 1)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _xlogp: d0 = count, d1 = prob -> d0 = (count <= 0 ? 0 : (prob <= 0 ? -1e300 : count*ln(prob)))
    # Clobbers v0..v7. Preserves v8..v31 and all GP.
    asm.label("_xlogp")
    asm.stp_pre(FP, LR, SP, -16)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_xlogp_pos_c")
    asm.ldr_d_lit(0, c_zero)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_xlogp_pos_c")
    asm.fcmp_d_zero(1)
    asm.b_cond("gt", "_xlogp_pos_p")
    asm.ldr_d_lit(0, c_neg1e300)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_xlogp_pos_p")
    asm.fmov_d(7, 0)  # d7 = count
    asm.fmov_d(0, 1)  # d0 = prob
    asm.bl("_ln_d")
    asm.fmul_d(0, 0, 7)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _norm_ppf: Acklam rational approximation for p in (0.5, 1.0)
    # Input: d0 = p -> Output: d0 = Phi^{-1}(p). Clobbers v0..v7. Preserves v8..v31 & GP.
    p_hi_thr = asm.add_f64_const("_np_hi_thr", 0.97575)
    p_neg2 = asm.add_f64_const("_np_neg2", -2.0)
    a_lbls = [
        asm.add_f64_const(f"_np_a{i+1}", v)
        for i, v in enumerate(
            (
                -3.969683028665376e01,
                2.209460984245205e02,
                -2.759285104469687e02,
                1.383577518672690e02,
                -3.066479806614716e01,
                2.506628277459239e00,
            )
        )
    ]
    b_lbls = [
        asm.add_f64_const(f"_np_b{i+1}", v)
        for i, v in enumerate(
            (
                -5.447609879822406e01,
                1.615858368580409e02,
                -1.556989798598866e02,
                6.680131188771972e01,
                -1.328068155288572e01,
            )
        )
    ]
    c_lbls = [
        asm.add_f64_const(f"_np_c{i+1}", v)
        for i, v in enumerate(
            (
                -7.784894002430293e-03,
                -3.223964580411365e-01,
                -2.400758277161838e00,
                -2.549732539343734e00,
                4.374664141464968e00,
                2.938163982698783e00,
            )
        )
    ]
    d_lbls = [
        asm.add_f64_const(f"_np_d{i+1}", v)
        for i, v in enumerate(
            (
                7.784695709041462e-03,
                3.224671290700398e-01,
                2.445134137142996e00,
                3.754408661907416e00,
            )
        )
    ]

    asm.label("_norm_ppf")
    asm.stp_pre(FP, LR, SP, -16)
    asm.ldr_d_lit(1, p_hi_thr)
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_np_tail")

    # Central region: q = p - 0.5, r = q*q
    asm.ldr_d_lit(1, c_half)
    asm.fsub_d(1, 0, 1)  # d1 = q
    asm.fmul_d(2, 1, 1)  # d2 = r
    asm.ldr_d_lit(3, a_lbls[0])
    for lbl in a_lbls[1:]:
        asm.ldr_d_lit(4, lbl)
        asm.fmadd_d(3, 3, 2, 4)
    asm.fmul_d(3, 3, 1)  # num
    asm.ldr_d_lit(5, b_lbls[0])
    for lbl in b_lbls[1:]:
        asm.ldr_d_lit(4, lbl)
        asm.fmadd_d(5, 5, 2, 4)
    asm.ldr_d_lit(4, c_one)
    asm.fmadd_d(5, 5, 2, 4)  # den
    asm.fdiv_d(0, 3, 5)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # Upper tail: q = sqrt(-2 * ln(1 - p))
    asm.label("_np_tail")
    asm.ldr_d_lit(1, c_one)
    asm.fsub_d(0, 1, 0)  # 1 - p
    asm.bl("_ln_d")  # ln(1 - p)
    asm.ldr_d_lit(1, p_neg2)
    asm.fmul_d(0, 0, 1)
    asm.fsqrt_d(1, 0)  # d1 = q
    asm.ldr_d_lit(3, c_lbls[0])
    for lbl in c_lbls[1:]:
        asm.ldr_d_lit(4, lbl)
        asm.fmadd_d(3, 3, 1, 4)
    asm.ldr_d_lit(5, d_lbls[0])
    for lbl in d_lbls[1:]:
        asm.ldr_d_lit(4, lbl)
        asm.fmadd_d(5, 5, 1, 4)
    asm.ldr_d_lit(4, c_one)
    asm.fmadd_d(5, 5, 1, 4)
    asm.fdiv_d(0, 3, 5)
    asm.fneg_d(0, 0)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_sort_and_window_helpers(asm: Arm64Asm) -> None:
    """Emit _heapsort_f64, _lower_bound_f64, and _sliding_window_replace."""
    # _heapsort_f64(x0 = a, x1 = n): in-place ascending heapsort. Clobbers x2..x9, d0..d2.
    asm.label("_heapsort_f64")
    asm.cmp_imm(1, 2)
    asm.b_cond("lo", "_hs_ret")
    asm.lsr_imm(2, 1, 1)  # x2 = start = n / 2
    asm.mov(3, 1)  # x3 = end = n

    asm.label("_hs_outer")
    asm.cmp_imm(3, 1)
    asm.b_cond("ls", "_hs_ret")
    asm.cbz(2, "_hs_extract")
    asm.sub_imm(2, 2, 1)
    asm.b("_hs_sift_init")

    asm.label("_hs_extract")
    asm.sub_imm(3, 3, 1)
    asm.ldr_d_reg_lsl3(0, 0, 3)  # d0 = a[end]
    asm.ldr_d(1, 0, 0)  # d1 = a[0]
    asm.str_d_reg_lsl3(1, 0, 3)  # a[end] = a[0]
    asm.str_d(0, 0, 0)  # a[0] = tmp

    asm.label("_hs_sift_init")
    asm.mov(4, 2)  # x4 = root = start

    asm.label("_hs_sift")
    asm.lsl_imm(5, 4, 1)
    asm.add_imm(5, 5, 1)  # x5 = child = 2*root + 1
    asm.cmp(5, 3)
    asm.b_cond("hs", "_hs_outer")
    asm.ldr_d_reg_lsl3(0, 0, 5)  # d0 = a[child]
    asm.add_imm(6, 5, 1)  # x6 = child + 1
    asm.cmp(6, 3)
    asm.b_cond("hs", "_hs_no_right")
    asm.ldr_d_reg_lsl3(1, 0, 6)  # d1 = a[child + 1]
    asm.fcmp_d(0, 1)
    asm.csel(5, 5, 6, "pl")  # branchless child selection (zero 50/50 mispredict)
    asm.fcsel_d(0, 0, 1, "pl")

    asm.label("_hs_no_right")
    asm.ldr_d_reg_lsl3(2, 0, 4)  # d2 = a[root]
    asm.fcmp_d(2, 0)
    asm.b_cond("ge", "_hs_outer")
    asm.str_d_reg_lsl3(0, 0, 4)  # a[root] = a[child]
    asm.str_d_reg_lsl3(2, 0, 5)  # a[child] = d2
    asm.mov(4, 5)
    asm.b("_hs_sift")

    asm.label("_hs_ret")
    asm.ret()

    # _lower_bound_f64(x0 = a, x1 = n, d0 = val) -> x0 = first idx with a[idx] >= val
    # Branchless csel/csinc single-branch loop (zero 50/50 binary-search branch mispredicts).
    # Clobbers x2..x4, d1. Preserves x1, d0.
    asm.label("_lower_bound_f64")
    asm.movz(2, 0)  # lo = 0
    asm.cbz(1, "_lb_done")
    asm.mov(3, 1)  # hi = n
    asm.label("_lb_loop")
    asm.sub(4, 3, 2)
    asm.lsr_imm(4, 4, 1)
    asm.add(4, 2, 4)  # mid
    asm.ldr_d_reg_lsl3(1, 0, 4)  # d1 = a[mid]
    asm.fcmp_d(1, 0)
    asm.csel(3, 3, 4, "mi")  # if a[mid] < val: keep hi; else hi = mid
    asm.csinc(2, 2, 4, "pl")  # if !(a[mid] < val): keep lo; else lo = mid + 1
    asm.cmp(2, 3)
    asm.b_cond("lo", "_lb_loop")
    asm.label("_lb_done")
    asm.mov(0, 2)
    asm.ret()

    # _sliding_window_replace(x0 = win, x1 = w, d0 = old_val, d1 = new_val)
    # Preserves x19..x28, d8..d15. Clobbers x0..x12, d0..d3.
    asm.label("_sliding_window_replace")
    asm.fcmp_d(0, 1)
    asm.b_cond("eq", "_swr_noop")
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(9, 0)  # x9 = win
    asm.mov(10, 1)  # x10 = w
    asm.fmov_d(2, 0)  # d2 = old_val
    asm.fmov_d(3, 1)  # d3 = new_val

    # idx_old = lower_bound(win, w, old_val)
    asm.bl("_lower_bound_f64")  # x0 = idx_old
    asm.cmp(0, 10)
    asm.b_cond("lo", "_swr_idx_ok")
    asm.sub_imm(0, 10, 1)
    asm.label("_swr_idx_ok")
    asm.mov(11, 0)  # x11 = idx_old

    asm.fcmp_d(3, 2)
    asm.b_cond("ls", "_swr_move_left")

    # new_val > old_val: find idx_ins in win[idx_old+1 .. w-1]
    asm.add_imm(6, 11, 1)  # idx_old + 1
    asm.add(0, 9, 6, shift_lsl=3)  # win + idx_old + 1
    asm.sub(1, 10, 6)  # w - idx_old - 1
    asm.fmov_d(0, 3)  # new_val
    asm.bl("_lower_bound_f64")
    asm.add(12, 0, 11)  # x12 = idx_ins = lb + idx_old

    # Shift left: for i = idx_old .. idx_ins - 1: win[i] = win[i+1]
    # Fast 2-element (16B) NEON single-branch shift loop + 1-element tail
    asm.add(6, 9, 11, shift_lsl=3)  # dst = &win[idx_old]
    asm.sub(7, 12, 11)  # count = idx_ins - idx_old
    asm.cmp_imm(7, 2)
    asm.b_cond("lo", "_swr_sl_tail")
    asm.label("_swr_sl_vec")
    asm.ldur_q(4, 6, 8)  # load win[i+1], win[i+2]
    asm.stur_q(4, 6, 0)  # store to win[i], win[i+1]
    asm.add_imm(6, 6, 16)
    asm.sub_imm(7, 7, 2)
    asm.cmp_imm(7, 2)
    asm.b_cond("hs", "_swr_sl_vec")
    asm.label("_swr_sl_tail")
    asm.cbz(7, "_swr_sl_store")
    asm.ldr_d(4, 6, 8)
    asm.str_d(4, 6, 0)
    asm.label("_swr_sl_store")
    asm.str_d_reg_lsl3(3, 9, 12)  # win[idx_ins] = new_val
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # new_val < old_val: find idx_ins in win[0 .. idx_old-1]
    asm.label("_swr_move_left")
    asm.mov(0, 9)
    asm.mov(1, 11)
    asm.fmov_d(0, 3)
    asm.bl("_lower_bound_f64")
    asm.mov(12, 0)  # x12 = idx_ins

    # Shift right backwards: for i = idx_old down to idx_ins + 1: win[i] = win[i-1]
    asm.sub(7, 11, 12)  # count = idx_old - idx_ins
    asm.add(6, 9, 11, shift_lsl=3)  # ptr = &win[idx_old]
    asm.cmp_imm(7, 2)
    asm.b_cond("lo", "_swr_sr_tail")
    asm.label("_swr_sr_vec")
    asm.sub_imm(6, 6, 16)
    asm.ldur_q(4, 6, 0)  # load win[i-2], win[i-1]
    asm.stur_q(4, 6, 8)  # store to win[i-1], win[i]
    asm.sub_imm(7, 7, 2)
    asm.cmp_imm(7, 2)
    asm.b_cond("hs", "_swr_sr_vec")
    asm.label("_swr_sr_tail")
    asm.cbz(7, "_swr_sr_store")
    asm.sub_imm(6, 6, 8)
    asm.ldr_d(4, 6, 0)
    asm.str_d(4, 6, 8)
    asm.label("_swr_sr_store")
    asm.str_d_reg_lsl3(3, 9, 12)  # win[idx_ins] = new_val
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_swr_noop")
    asm.ret()


def emit_gpd_eval_subroutine(asm: Arm64Asm) -> None:
    """Emit NEON .2d vectorized `_gpd_eval_ll_grad_hess(x0=y, x1=n, d0=xi, d1=beta, x2=out_eval)`.

    Writes 6 doubles at [x2]: ll, g_xi, g_beta, h_xx, h_xb, h_bb.
    Uses branch-free NEON `.2d` log1p + degree-11 Horner Taylor limit for |t| < 0.05
    (max relative error < 2e-13 across phi1/phi2/phi3 over the full t > -1 domain) +
    strict finite upper-endpoint guard (1 + t <= 0 -> ll = -Inf, grad/hess = NaN).
    Preserves x19..x28, d8..d15.
    """
    c_ninf = asm.add_u64_const("_ge_ninf", 0xFFF0000000000000)
    c_nan = asm.add_u64_const("_ge_nan", 0x7FF8000000000000)
    v_one = asm.add_f64x2_const("_ge_one", 1.0)
    v_two = asm.add_f64x2_const("_ge_two", 2.0)
    v_thr = asm.add_f64x2_const("_ge_thr", 0.05)
    v_odd_mask = asm.add_f64x2_const("_ge_odd_mask", 1.0, 0.0)

    # Degree-11 Taylor polynomial constants for phi1, phi2, phi3 (|t| < 0.05), highest power first
    p1_c = [
        asm.add_f64x2_const(f"_ge_p1_{k}", ((-1.0) ** k) / (k + 1.0))
        for k in range(11, -1, -1)
    ]
    p2_c = [
        asm.add_f64x2_const(f"_ge_p2_{k}", ((-1.0) ** k) * (k + 1.0) / (k + 2.0))
        for k in range(11, -1, -1)
    ]
    p3_c = [
        asm.add_f64x2_const(f"_ge_p3_{k}", ((-1.0) ** (k + 1)) * (k * (k + 3.0) + 2.0) / (k + 3.0))
        for k in range(11, -1, -1)
    ]

    asm.label("_gpd_eval_ll_grad_hess")
    asm.stp_pre(FP, LR, SP, -16)
    _save_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])

    # Check beta > 0 and finite(xi), finite(beta)
    asm.movz(10, 0x7FF0, shift=48)
    asm.fmov_x_d(11, 0)
    asm.and_reg(11, 11, 10)
    asm.cmp(11, 10)
    asm.b_cond("eq", "_ge_invalid")
    asm.fmov_x_d(11, 1)
    asm.and_reg(11, 11, 10)
    asm.cmp(11, 10)
    asm.b_cond("eq", "_ge_invalid")
    asm.fcmp_d_zero(1)
    asm.b_cond("ls", "_ge_invalid")

    # Setup scalar/NEON constants in v22..v31 (preserved across _log1p_2d!)
    # v16..v21 = accumulators (ll, gx, gb, hxx, hxb, hbb)
    # v22 = inv_b, v23 = xi, v24 = 1+xi, v25 = 1.0, v26 = 2.0, v27 = 0.05, v28 = beta (lane 0)
    asm.fmov_d(28, 1)  # d28 = beta
    asm.ldr_q_lit(25, v_one)
    asm.fdiv_d(22, 25, 1)  # d22 = 1 / beta
    asm.dup_2d_elem0(22, 22)
    asm.dup_2d_elem0(23, 0)  # v23 = xi
    asm.fadd_2d(24, 25, 23)  # v24 = 1 + xi
    asm.ldr_q_lit(26, v_two)
    asm.ldr_q_lit(27, v_thr)

    asm.movi_2d_zero(16)
    asm.movi_2d_zero(17)
    asm.movi_2d_zero(18)
    asm.movi_2d_zero(19)
    asm.movi_2d_zero(20)
    asm.movi_2d_zero(21)

    # Loop state: x9 = cur ptr, x10 = remaining pairs (n >> 1), x11 = odd_flag (n & 1),
    # x12 = in_odd_iter (0 during pairs, 1 during odd tail), x13 = n, x14 = out_eval_ptr
    asm.mov(9, 0)
    asm.lsr_imm(10, 1, 1)
    asm.movz(12, 1)
    asm.and_reg(11, 1, 12)  # x11 = n & 1
    asm.movz(12, 0)  # x12 = 0 (pair mode)
    asm.mov(13, 1)  # x13 = n
    asm.mov(14, 2)  # x14 = out_eval_ptr

    asm.cbz(10, "_ge_odd_check")
    asm.label("_ge_load_pair")
    asm.ldr_q_post(9, 9, 16)
    asm.sub_imm(10, 10, 1)

    asm.label("_ge_body")
    # v9 = y, v10 = z = y * inv_b, v11 = t = xi * z, v12 = 1 + t
    asm.fmul_2d(10, 9, 22)
    asm.fmul_2d(11, 23, 10)
    asm.fadd_2d(12, 25, 11)

    # Strict endpoint guard: both lanes of v12 must be > 0.0
    asm.fcmp_d_zero(12)
    asm.b_cond("ls", "_ge_invalid")
    asm.umov_x_d1(15, 12)
    asm.fmov_d_x(0, 15)
    asm.fcmp_d_zero(0)
    asm.b_cond("ls", "_ge_invalid")

    # v13 = inv1 = 1 / (1 + t), v14 = inv2 = inv1^2
    asm.fdiv_2d(13, 25, 12)
    asm.fmul_2d(14, 13, 13)

    # v15 = log1p(t) via _log1p_2d (preserves v9..v31 and all GP!)
    asm.orr_v16b(0, 11, 11)
    asm.bl("_log1p_2d")
    asm.orr_v16b(15, 0, 0)

    # Compute small-|t| mask in v29 = (0.05 > |t|), and safe t_inv in v30, v31
    asm.fabs_2d(0, 11)
    asm.fcmgt_2d(29, 27, 0)  # v29 = mask: |t| < 0.05
    asm.orr_v16b(1, 29, 29)
    asm.bsl_16b(1, 25, 11)  # v1 = t_safe = (small ? 1.0 : t)
    asm.fdiv_2d(30, 25, 1)  # v30 = inv_t
    asm.fmul_2d(31, 30, 30)  # v31 = inv_t^2

    # Exact rational formulas for |t| >= 0.05 -> v4=e1, v5=e2, v6=e3
    asm.fmul_2d(3, 11, 13)  # v3 = t * inv1
    asm.fmul_2d(4, 15, 30)  # v4 = e1 = lp * inv_t
    asm.fsub_2d(5, 15, 3)  # lp - t*inv1
    asm.fmul_2d(5, 5, 31)  # v5 = e2 = (lp - t*inv1) * inv_t^2
    asm.fsub_2d(6, 3, 15)  # t*inv1 - lp
    asm.fmul_2d(6, 6, 26)  # 2*(t*inv1 - lp)
    asm.fmul_2d(7, 11, 11)  # t^2
    asm.fmla_2d(6, 7, 14)  # 2*(t*inv1 - lp) + t^2 * inv2
    asm.fmul_2d(7, 31, 30)  # inv_t^3
    asm.fmul_2d(6, 6, 7)  # v6 = e3

    # Skip degree-11 Taylor evaluation whenever neither lane has |t| < 0.05 (bit-identical!)
    asm.fmov_x_d(0, 29)
    asm.umov_x_d1(1, 29)
    asm.orr_reg(0, 0, 1)
    asm.cbz(0, "_ge_phi_ready")

    # Interleaved 3-chain degree-11 Horner for phi1 (v0), phi2 (v1), phi3 (v2) with ping-pong
    asm.ldr_q_lit(0, p1_c[0])
    asm.ldr_q_lit(1, p2_c[0])
    asm.ldr_q_lit(2, p3_c[0])
    c1, c2, c3 = 0, 1, 2
    n1, n2, n3 = 3, 7, 8
    for k_idx in range(1, len(p1_c)):
        asm.ldr_q_lit(n1, p1_c[k_idx])
        asm.ldr_q_lit(n2, p2_c[k_idx])
        asm.ldr_q_lit(n3, p3_c[k_idx])
        asm.fmla_2d(n1, c1, 11)
        asm.fmla_2d(n2, c2, 11)
        asm.fmla_2d(n3, c3, 11)
        c1, n1 = n1, c1
        c2, n2 = n2, c2
        c3, n3 = n3, c3

    asm.orr_v16b(n1, 29, 29)
    asm.bsl_16b(n1, c1, 4)
    asm.orr_v16b(4, n1, n1)  # v4 = phi1
    asm.orr_v16b(n2, 29, 29)
    asm.bsl_16b(n2, c2, 5)
    asm.orr_v16b(5, n2, n2)  # v5 = phi2
    asm.orr_v16b(n3, 29, 29)
    asm.bsl_16b(n3, c3, 6)
    asm.orr_v16b(6, n3, n3)  # v6 = phi3

    asm.label("_ge_phi_ready")

    # Compute 6 lane-wise contributions in v0..v5:
    # c_ll  = lp + z * phi1
    # c_gx  = z^2 * phi2 - z * inv1
    # c_gb  = (z - 1) * inv1
    # c_hxx = z^3 * phi3 + z^2 * inv2
    # c_hxb = z * (z - 1) * inv2
    # c_hbb = 1 - (1 + xi) * z * (2 + t) * inv2
    asm.fmul_2d(7, 10, 10)  # v7 = z^2
    asm.fsub_2d(8, 10, 25)  # v8 = z - 1

    # v0 = c_ll
    asm.orr_v16b(0, 15, 15)
    asm.fmla_2d(0, 10, 4)

    # v1 = c_gx
    asm.fmul_2d(1, 7, 5)
    asm.fmls_2d(1, 10, 13)

    # v2 = c_gb
    asm.fmul_2d(2, 8, 13)

    # v3 = c_hxx
    asm.fmul_2d(3, 7, 14)  # z^2 * inv2
    asm.fmul_2d(4, 7, 10)  # z^3
    asm.fmla_2d(3, 4, 6)

    # v4 = c_hxb
    asm.fmul_2d(4, 10, 8)
    asm.fmul_2d(4, 4, 14)

    # v5 = c_hbb
    asm.fadd_2d(6, 26, 11)  # 2 + t
    asm.fmul_2d(6, 6, 10)  # z*(2 + t)
    asm.fmul_2d(6, 6, 24)  # (1 + xi)*z*(2 + t)
    asm.orr_v16b(5, 25, 25)  # 1.0
    asm.fmls_2d(5, 6, 14)

    # Fast pair accumulation (1 backward branch per pair) with cold out-of-line odd tail
    asm.cbnz(12, "_ge_do_odd_mask")
    asm.fadd_2d(16, 16, 0)
    asm.fadd_2d(17, 17, 1)
    asm.fadd_2d(18, 18, 2)
    asm.fadd_2d(19, 19, 3)
    asm.fadd_2d(20, 20, 4)
    asm.fadd_2d(21, 21, 5)
    asm.cbnz(10, "_ge_load_pair")

    asm.label("_ge_odd_check")
    asm.cbz(11, "_ge_loop_done")
    # Odd final element: load y[n-1] into both lanes of v9, set x12 = 1, clear x11
    asm.ldr_d(9, 9, 0)
    asm.dup_2d_elem0(9, 9)
    asm.movz(12, 1)
    asm.movz(11, 0)
    asm.b("_ge_body")

    asm.label("_ge_do_odd_mask")
    asm.ldr_q_lit(6, v_odd_mask)
    for r in (0, 1, 2, 3, 4, 5):
        asm.fmul_2d(r, r, 6)
    asm.fadd_2d(16, 16, 0)
    asm.fadd_2d(17, 17, 1)
    asm.fadd_2d(18, 18, 2)
    asm.fadd_2d(19, 19, 3)
    asm.fadd_2d(20, 20, 4)
    asm.fadd_2d(21, 21, 5)

    asm.label("_ge_loop_done")
    # Horizontal reductions
    asm.faddp_d(16, 16)  # sum_ll
    asm.faddp_d(17, 17)  # sum_gx
    asm.faddp_d(18, 18)  # sum_gb
    asm.faddp_d(19, 19)  # sum_hxx
    asm.faddp_d(20, 20)  # sum_hxb
    asm.faddp_d(21, 21)  # sum_hbb

    # ll = -n * ln(beta) - sum_ll
    asm.fmov_d(0, 28)  # beta
    asm.bl("_ln_d")  # d0 = ln(beta); preserves v16..v28
    asm.ucvtf_d_x(1, 13)  # d1 = (double)n
    asm.fmul_d(0, 0, 1)
    asm.fadd_d(0, 0, 16)
    asm.fneg_d(0, 0)  # d0 = ll

    # Scale g_beta, h_xb, h_bb by inv_b (d22)
    asm.fmul_d(18, 18, 22)  # g_beta = inv_b * sum_gb
    asm.fmul_d(20, 20, 22)
    asm.fneg_d(20, 20)  # h_xb = -inv_b * sum_hxb
    asm.fmul_d(1, 22, 22)  # inv_b^2
    asm.fmul_d(21, 21, 1)  # h_bb = inv_b^2 * sum_hbb

    asm.str_d(0, 14, 0)
    asm.str_d(17, 14, 8)
    asm.str_d(18, 14, 16)
    asm.str_d(19, 14, 24)
    asm.str_d(20, 14, 32)
    asm.str_d(21, 14, 40)

    _restore_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_ge_invalid")
    asm.ldr_d_lit(0, c_ninf)
    asm.ldr_d_lit(1, c_nan)
    asm.str_d(0, 2, 0)
    for off in (8, 16, 24, 32, 40):
        asm.str_d(1, 2, off)
    _restore_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_profile_eval_and_mle(asm: Arm64Asm) -> None:
    """Emit NEON `_profile_eval`, `_refine_profile_root`, and `_gpd_fit_mle`."""
    v_one = asm.add_f64x2_const("_pe_one", 1.0)
    v_odd_mask = asm.add_f64x2_const("_pe_odd_mask", 1.0, 0.0)
    c_1e_4 = asm.add_f64_const("_pe_1e_4", 1e-4)

    # _profile_eval(x0 = z_ptr, x1 = n, d0 = s) -> d0 = h, d1 = hp, d2 = sl
    # Fast hoisted register-resident NEON `.2d` loop for |s| >= 1e-4 (zero bl/stack/const loads!)
    # Preserves x19..x28, d8..d15.
    c_quarter_pe = asm.add_f64_const("_pe_quarter", 0.25)
    v_two_pe = asm.add_f64x2_const("_pe_two", 2.0)
    v_qtr_pe = asm.add_f64x2_const("_pe_vquarter", 0.25)
    v_tiny_pe = asm.add_f64x2_const("_pe_tiny", 1e-300)
    v_magic_pe = asm.add_rodata(
        "_pe_magic", struct.pack("<QQ", 0x3FE6A09E667F3BCD, 0x3FE6A09E667F3BCD), align=16
    )
    v_mask_pe = asm.add_rodata(
        "_pe_mask", struct.pack("<QQ", 0x000FFFFFFFFFFFFF, 0x000FFFFFFFFFFFFF), align=16
    )
    v_ln2_hi_pe = asm.add_f64x2_const(
        "_pe_ln2_hi", struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEFA3800))[0]
    )
    v_ln2_lo_pe = asm.add_f64x2_const("_pe_ln2_lo", 5.497923018708371e-14)
    pe_odd_lbls = [
        asm.add_f64x2_const(f"_pe_o{k}", 1.0 / float(k))
        for k in (19, 17, 15, 13, 11, 9, 7, 5, 3)
    ]

    asm.label("_profile_eval")
    asm.stp_pre(FP, LR, SP, -16)
    _save_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])

    asm.fmov_d(14, 0)  # d14 = scalar s (saved)
    asm.dup_2d_elem0(19, 0)  # v19 = s.2d
    asm.ldr_q_lit(20, v_one)  # v20 = 1.0.2d
    asm.ldr_q_lit(21, v_two_pe)  # v21 = 2.0.2d
    asm.ldr_q_lit(22, v_qtr_pe)  # v22 = 0.25.2d
    # Hoist all 9 odd Taylor constants 1/19..1/3 into v23..v31!
    for idx, lbl in enumerate(pe_odd_lbls):
        asm.ldr_q_lit(23 + idx, lbl)

    asm.movi_2d_zero(16)  # acc_sl
    asm.movi_2d_zero(17)  # acc_A
    asm.movi_2d_zero(18)  # acc_B

    asm.mov(9, 0)  # cur ptr
    asm.lsr_imm(10, 1, 1)  # pairs
    asm.movz(12, 1)
    asm.and_reg(11, 1, 12)  # odd flag
    asm.movz(12, 0)  # in_odd_iter
    asm.mov(13, 1)  # n

    # Check |s| < 1e-4 (small_s derivative path) vs |s| <= 0.25 (pure hoisted small log1p!) vs general
    asm.fabs_d(1, 14)
    asm.ldr_d_lit(2, c_1e_4)
    asm.fcmp_d(1, 2)
    asm.b_cond("mi", "_pe_small_s_entry")
    asm.ldr_d_lit(2, c_quarter_pe)
    asm.fcmp_d(1, 2)
    asm.b_cond("ls", "_pe_fast_qtr_entry")

    # ---- Hoisted general loop (|s| > 0.25): zero bl, zero stack, hoisted odd coeffs v23..v31 ----
    asm.ldr_q_lit(12, v_magic_pe)
    asm.ldr_q_lit(13, v_mask_pe)
    asm.ldr_q_lit(15, v_ln2_hi_pe)
    asm.cbz(10, "_pe_gen_odd_check")
    asm.label("_pe_gen_load")
    asm.ldr_q_post(9, 9, 16)
    asm.sub_imm(10, 10, 1)

    asm.label("_pe_gen_body")
    # Overlap all 3 NEON FP64 divides (inv1, st, zm) + Even-Odd Split Horner (halves FMA latency!)
    asm.fmul_2d(10, 19, 9)  # v10 = t = s * z
    asm.fadd_2d(11, 20, 10)  # v11 = 1 + t
    asm.ldr_q_lit(1, v_tiny_pe)
    asm.fmax_2d(0, 11, 1)  # max(1 + t, 1e-300)
    asm.sub_2d(3, 0, 12)
    asm.sshr_2d_imm(8, 3, 52)  # v8 = k (signed int64)
    asm.and_v16b(3, 3, 13)
    asm.add_2d(0, 3, 12)  # v0 = m
    asm.fsub_2d(2, 0, 20)  # v2 = m - 1
    asm.fadd_2d(3, 0, 20)  # v3 = m + 1
    asm.fadd_2d(1, 10, 21)  # v1 = 2 + t

    # 3 independent NEON divides issued back-to-back
    asm.fdiv_2d(11, 20, 11)  # v11 = inv1 = 1 / (1 + t)
    asm.fdiv_2d(0, 10, 1)  # v0 = st = t / (2 + t)
    asm.fdiv_2d(1, 2, 3)  # v1 = zm = (m - 1) / (m + 1)

    # Small-|t| Even-Odd Split Horner (ping-pong, zero copy moves!) -> v7 = small_res
    asm.fmul_2d(2, 0, 0)  # v2 = w_s = st^2
    asm.fmul_2d(3, 2, 2)  # v3 = w_s^2
    asm.orr_v16b(4, 24, 24)  # pe = 1/17
    asm.orr_v16b(5, 23, 23)  # po = 1/19
    ce, co, ne, no = 4, 5, 6, 7
    for ev_r, od_r in ((26, 25), (28, 27), (30, 29), (20, 31)):
        asm.orr_v16b(ne, ev_r, ev_r)
        asm.orr_v16b(no, od_r, od_r)
        asm.fmla_2d(ne, ce, 3)
        asm.fmla_2d(no, co, 3)
        ce, ne = ne, ce
        co, no = no, co
    asm.fmla_2d(ce, co, 2)  # poly_s = pe + w_s * po
    asm.fadd_2d(0, 0, 0)  # 2*st
    asm.fmul_2d(7, 0, ce)  # v7 = small_res

    # General ln(1+t) Even-Odd Split Horner (ping-pong, zero copy moves!) -> v0 = ln(1+t)
    asm.fmul_2d(2, 1, 1)  # v2 = w_m = zm^2
    asm.fmul_2d(3, 2, 2)  # v3 = w_m^2
    asm.orr_v16b(4, 24, 24)  # pe = 1/17
    asm.orr_v16b(5, 23, 23)  # po = 1/19
    ce, co, ne, no = 4, 5, 0, 6
    for ev_r, od_r in ((26, 25), (28, 27), (30, 29), (20, 31)):
        asm.orr_v16b(ne, ev_r, ev_r)
        asm.orr_v16b(no, od_r, od_r)
        asm.fmla_2d(ne, ce, 3)
        asm.fmla_2d(no, co, 3)
        ce, ne = ne, ce
        co, no = no, co
    asm.fmla_2d(ce, co, 2)  # poly_m = pe + w_m * po
    asm.fadd_2d(1, 1, 1)  # 2*zm
    asm.fmul_2d(0, 1, ce)  # ln(m)
    asm.scvtf_2d(8, 8)
    asm.ldr_q_lit(5, v_ln2_lo_pe)
    asm.fmla_2d(0, 8, 5)
    asm.fmla_2d(0, 8, 15)  # v0 = ln(1 + t)

    # Blend by (0.25 >= |t|)
    asm.fabs_2d(1, 10)
    asm.fcmge_2d(2, 22, 1)
    asm.bsl_16b(2, 7, 0)  # v2 = log1p(t)
    asm.fmul_2d(1, 11, 11)  # v1 = inv2

    asm.cbnz(12, "_pe_gen_odd_mask")
    asm.fadd_2d(16, 16, 2)
    asm.fadd_2d(17, 17, 11)
    asm.fadd_2d(18, 18, 1)
    asm.cbnz(10, "_pe_gen_load")

    asm.label("_pe_gen_odd_check")
    asm.cbz(11, "_pe_fast_done")
    asm.ldr_d(9, 9, 0)
    asm.dup_2d_elem0(9, 9)
    asm.movz(12, 1)
    asm.movz(11, 0)
    asm.b("_pe_gen_body")

    asm.label("_pe_gen_odd_mask")
    asm.ldr_q_lit(3, v_odd_mask)
    asm.fmul_2d(2, 2, 3)
    asm.fmul_2d(11, 11, 3)
    asm.fmul_2d(1, 1, 3)
    asm.fadd_2d(16, 16, 2)
    asm.fadd_2d(17, 17, 11)
    asm.fadd_2d(18, 18, 1)
    asm.b("_pe_fast_done")

    # ---- Ultra-fast hoisted 4-wide (2x-unrolled) single-branch loop (1e-4 <= |s| <= 0.25) ----
    asm.label("_pe_fast_qtr_entry")
    asm.cmp_imm(10, 2)
    asm.b_cond("lo", "_pe_fast_qtr_rem")
    asm.label("_pe_fast_qtr_check")
    # Process 4 doubles (2 NEON pairs) per iteration with overlapped fdiv.2d & dual Horner chains!
    asm.ldp_q_post(8, 9, 9, 32)  # v8 = z_A, v9 = z_B
    asm.sub_imm(10, 10, 2)
    asm.fmul_2d(10, 19, 8)  # t_A = s * z_A
    asm.fmul_2d(11, 19, 9)  # t_B = s * z_B
    asm.fadd_2d(12, 20, 10)  # 1 + t_A
    asm.fadd_2d(13, 20, 11)  # 1 + t_B
    asm.fadd_2d(0, 10, 21)  # 2 + t_A
    asm.fadd_2d(1, 11, 21)  # 2 + t_B
    # 4 independent NEON FP64 divides overlapped in Apple Silicon FP pipes
    asm.fdiv_2d(12, 20, 12)  # inv1_A
    asm.fdiv_2d(13, 20, 13)  # inv1_B
    asm.fdiv_2d(0, 10, 0)  # st_A
    asm.fdiv_2d(1, 11, 1)  # st_B
    asm.fmul_2d(2, 0, 0)  # w_A = st_A^2
    asm.fmul_2d(3, 1, 1)  # w_B = st_B^2
    asm.orr_v16b(4, 23, 23)
    asm.orr_v16b(6, 23, 23)
    cur_a, nxt_a = 4, 5
    cur_b, nxt_b = 6, 7
    for r_c in range(24, 32):
        asm.orr_v16b(nxt_a, r_c, r_c)
        asm.orr_v16b(nxt_b, r_c, r_c)
        asm.fmla_2d(nxt_a, cur_a, 2)
        asm.fmla_2d(nxt_b, cur_b, 3)
        cur_a, nxt_a = nxt_a, cur_a
        cur_b, nxt_b = nxt_b, cur_b
    asm.orr_v16b(nxt_a, 20, 20)
    asm.orr_v16b(nxt_b, 20, 20)
    asm.fmla_2d(nxt_a, cur_a, 2)
    asm.fmla_2d(nxt_b, cur_b, 3)
    asm.fadd_2d(0, 0, 0)  # 2*st_A
    asm.fadd_2d(1, 1, 1)  # 2*st_B
    asm.fmul_2d(0, 0, nxt_a)  # lp_A
    asm.fmul_2d(1, 1, nxt_b)  # lp_B
    asm.fadd_2d(16, 16, 0)
    asm.fadd_2d(16, 16, 1)
    asm.fadd_2d(17, 17, 12)
    asm.fadd_2d(17, 17, 13)
    asm.fmla_2d(18, 12, 12)
    asm.fmla_2d(18, 13, 13)
    asm.cmp_imm(10, 2)
    asm.b_cond("hs", "_pe_fast_qtr_check")

    asm.label("_pe_fast_qtr_rem")
    asm.cbnz(10, "_pe_fast_qtr_load")
    asm.cbz(11, "_pe_fast_done")
    asm.ldr_d(9, 9, 0)
    asm.dup_2d_elem0(9, 9)
    asm.movz(12, 1)
    asm.movz(11, 0)
    asm.b("_pe_fast_qtr_body")
    asm.label("_pe_fast_qtr_load")
    asm.ldr_q_post(9, 9, 16)
    asm.sub_imm(10, 10, 1)

    asm.label("_pe_fast_qtr_body")
    asm.fmul_2d(10, 19, 9)  # t = s * z
    asm.fadd_2d(11, 20, 10)
    asm.fdiv_2d(11, 20, 11)  # inv1
    asm.fadd_2d(2, 10, 21)  # 2 + t
    asm.fdiv_2d(0, 10, 2)  # st
    asm.fmul_2d(1, 0, 0)  # w
    asm.orr_v16b(2, 23, 23)
    cur, nxt = 2, 3
    for r_c in range(24, 32):
        asm.orr_v16b(nxt, r_c, r_c)
        asm.fmla_2d(nxt, cur, 1)
        cur, nxt = nxt, cur
    asm.orr_v16b(nxt, 20, 20)
    asm.fmla_2d(nxt, cur, 1)
    asm.fadd_2d(2, 0, 0)
    asm.fmul_2d(2, 2, nxt)  # log1p(t)
    asm.fmul_2d(1, 11, 11)  # inv2
    asm.cbz(12, "_pe_qtr_acc")
    asm.ldr_q_lit(3, v_odd_mask)
    asm.fmul_2d(2, 2, 3)
    asm.fmul_2d(11, 11, 3)
    asm.fmul_2d(1, 1, 3)
    asm.label("_pe_qtr_acc")
    asm.fadd_2d(16, 16, 2)
    asm.fadd_2d(17, 17, 11)
    asm.fadd_2d(18, 18, 1)
    asm.cbz(12, "_pe_fast_qtr_rem")

    asm.label("_pe_fast_done")
    asm.faddp_d(16, 16)
    asm.faddp_d(17, 17)
    asm.faddp_d(18, 18)
    asm.ucvtf_d_x(3, 13)
    asm.fdiv_d(3, 20, 3)  # 1/n
    asm.fmul_d(2, 16, 3)  # d2 = sl
    asm.fmul_d(4, 17, 3)  # A
    asm.fmul_d(5, 18, 3)  # B
    asm.fadd_d(6, 20, 2)  # 1 + sl
    asm.fmul_d(0, 4, 6)
    asm.fsub_d(0, 0, 20)  # d0 = h
    asm.fsub_d(1, 5, 4)  # B - A
    asm.fmul_d(1, 1, 6)
    asm.fsub_d(7, 20, 4)  # 1 - A
    asm.fmadd_d(1, 4, 7, 1)
    asm.fdiv_d(1, 1, 14)  # d1 = hp
    asm.b("_pe_ret")

    # ---- Small-|s| (< 1e-4) derivative path (exact Ap, Sp; |s*z| < 1e-4) ----
    asm.label("_pe_small_s_entry")
    asm.movi_2d_zero(12)  # acc_Sp
    asm.movi_2d_zero(13)  # acc_Ap
    asm.label("_pe_sm_check")
    asm.cbnz(10, "_pe_sm_load")
    asm.cbz(11, "_pe_sm_done")
    asm.ldr_d(9, 9, 0)
    asm.dup_2d_elem0(9, 9)
    asm.movz(12, 1)
    asm.movz(11, 0)
    asm.b("_pe_sm_body")
    asm.label("_pe_sm_load")
    asm.ldr_q_post(9, 9, 16)
    asm.sub_imm(10, 10, 1)
    asm.label("_pe_sm_body")
    asm.fmul_2d(10, 19, 9)  # t = s * z
    asm.fadd_2d(11, 20, 10)
    asm.fdiv_2d(11, 20, 11)  # inv1
    asm.fadd_2d(2, 10, 21)
    asm.fdiv_2d(0, 10, 2)
    asm.fmul_2d(1, 0, 0)
    asm.orr_v16b(2, 23, 23)
    cur, nxt = 2, 3
    for r_c in range(24, 32):
        asm.orr_v16b(nxt, r_c, r_c)
        asm.fmla_2d(nxt, cur, 1)
        cur, nxt = nxt, cur
    asm.orr_v16b(nxt, 20, 20)
    asm.fmla_2d(nxt, cur, 1)
    asm.fadd_2d(2, 0, 0)
    asm.fmul_2d(2, 2, nxt)  # log1p(t)
    asm.fmul_2d(1, 11, 11)  # inv2
    asm.cbz(12, "_pe_sm_acc")
    asm.ldr_q_lit(3, v_odd_mask)
    asm.fmul_2d(2, 2, 3)
    asm.fmul_2d(11, 11, 3)
    asm.fmul_2d(1, 1, 3)
    asm.label("_pe_sm_acc")
    asm.fadd_2d(16, 16, 2)
    asm.fadd_2d(17, 17, 11)
    asm.fadd_2d(18, 18, 1)
    asm.fmla_2d(12, 9, 11)
    asm.fmls_2d(13, 9, 1)
    asm.cbz(12, "_pe_sm_check")

    asm.label("_pe_sm_done")
    asm.faddp_d(16, 16)
    asm.faddp_d(17, 17)
    asm.faddp_d(12, 12)
    asm.faddp_d(13, 13)
    asm.ucvtf_d_x(3, 13)  # x13 = n
    asm.fdiv_d(3, 20, 3)
    asm.fmul_d(2, 16, 3)  # sl
    asm.fmul_d(4, 17, 3)  # A
    asm.fmul_d(12, 12, 3)  # Sp
    asm.fmul_d(13, 13, 3)  # Ap
    asm.fadd_d(6, 20, 2)  # 1 + sl
    asm.fmul_d(0, 4, 6)
    asm.fsub_d(0, 0, 20)  # d0 = h
    asm.fmul_d(1, 13, 6)
    asm.fmadd_d(1, 4, 12, 1)  # d1 = hp

    asm.label("_pe_ret")
    _restore_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _refine_profile_root(x0=z, x1=n, d0=lo, d1=hi, d2=h_lo) -> d0=s, d1=sl
    c_1e_14 = asm.add_f64_const("_rpr_1e_14", 1e-14)
    c_half = asm.add_f64_const("_rpr_half", 0.5)
    c_one = asm.add_f64_const("_rpr_one", 1.0)

    asm.label("_refine_profile_root")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    _save_callee_d(asm, [8, 9, 10, 11, 12, 13])

    asm.mov(19, 0)  # z_ptr
    asm.mov(20, 1)  # n
    asm.fmov_d(8, 0)  # lo
    asm.fmov_d(9, 1)  # hi
    asm.fmov_d(10, 2)  # h_lo
    asm.ldr_d_lit(12, c_half)
    asm.fadd_d(11, 8, 9)
    asm.fmul_d(11, 11, 12)  # s = 0.5*(lo + hi)
    asm.movz(21, 40)  # max 40 iters

    asm.label("_rpr_loop")
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.fmov_d(0, 11)
    asm.bl("_profile_eval")  # d0=h, d1=hp, d2=sl
    asm.fmov_d(13, 2)  # save sl

    # Converged if |h| < 1e-14 or |hi - lo| <= 1e-14 * (1 + |s|)
    asm.fabs_d(3, 0)
    asm.ldr_d_lit(4, c_1e_14)
    asm.fcmp_d(3, 4)
    asm.b_cond("mi", "_rpr_done")
    asm.fsub_d(3, 9, 8)
    asm.fabs_d(3, 3)
    asm.fabs_d(5, 11)
    asm.ldr_d_lit(6, c_one)
    asm.fadd_d(5, 5, 6)
    asm.fmul_d(5, 5, 4)
    asm.fcmp_d(3, 5)
    asm.b_cond("ls", "_rpr_done")

    # Update bracket: same sign as h_lo? (h > 0) == (h_lo > 0)
    asm.fcmp_d_zero(0)
    asm.cset(6, "gt")
    asm.fcmp_d_zero(10)
    asm.cset(7, "gt")
    asm.cmp(6, 7)
    asm.b_cond("ne", "_rpr_set_hi")
    asm.fmov_d(8, 11)
    asm.fmov_d(10, 0)
    asm.b("_rpr_step")
    asm.label("_rpr_set_hi")
    asm.fmov_d(9, 11)

    asm.label("_rpr_step")
    # Try safeguarded Newton if hp != 0 and finite
    asm.fcmp_d_zero(1)
    asm.b_cond("eq", "_rpr_bisect")
    asm.movz(6, 0x7FF0, shift=48)
    asm.fmov_x_d(7, 1)
    asm.and_reg(7, 7, 6)
    asm.cmp(7, 6)
    asm.b_cond("eq", "_rpr_bisect")
    asm.fdiv_d(3, 0, 1)
    asm.fsub_d(3, 11, 3)  # s_new = s - h / hp
    asm.fcmp_d(3, 8)
    asm.b_cond("ls", "_rpr_bisect")
    asm.fcmp_d(3, 9)
    asm.b_cond("ge", "_rpr_bisect")
    asm.fmov_d(11, 3)
    asm.b("_rpr_next")

    asm.label("_rpr_bisect")
    asm.fadd_d(11, 8, 9)
    asm.fmul_d(11, 11, 12)

    asm.label("_rpr_next")
    asm.subs_imm(21, 21, 1)
    asm.b_cond("ne", "_rpr_loop")

    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.fmov_d(0, 11)
    asm.bl("_profile_eval")
    asm.fmov_d(13, 2)

    asm.label("_rpr_done")
    asm.fmov_d(0, 11)
    asm.fmov_d(1, 13)
    _restore_callee_d(asm, [8, 9, 10, 11, 12, 13])
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ---------------- _gpd_fit_mle ----------------
    # Input: x0=y_ptr, x1=z_buf, x2=n, d0=max_y, d1=y_mean, x3=out_fit_ptr (7 doubles)
    neg_grid_vals = (
        -0.9999999, -0.999999, -0.99999, -0.9999, -0.999, -0.99,
        -0.97, -0.94, -0.90, -0.85, -0.78, -0.70, -0.60, -0.50, -0.40, -0.30,
        -0.20, -0.12, -0.06, -0.02, -0.005, -0.001, -1e-4, -1e-6,
    )
    neg_grid_lbl = asm.add_rodata(
        "_mle_neg_grid", b"".join(struct.pack("<d", v) for v in neg_grid_vals), align=8
    )
    pos_probe_vals = (0.05, 0.25, 1.0, 4.0)
    pos_probe_lbl = asm.add_rodata(
        "_mle_pos_probe", b"".join(struct.pack("<d", v) for v in pos_probe_vals), align=8
    )
    neg_probe_vals = (-0.98, -0.75, -0.25)
    neg_probe_lbl = asm.add_rodata(
        "_mle_neg_probe", b"".join(struct.pack("<d", v) for v in neg_probe_vals), align=8
    )
    c_1e_15 = asm.add_f64_const("_mle_1e_15", 1e-15)
    c_1e_12 = asm.add_f64_const("_mle_1e_12", 1e-12)
    c_1e_11 = asm.add_f64_const("_mle_1e_11", 1e-11)
    c_1e_30 = asm.add_f64_const("_mle_1e_30", 1e-30)
    c_four = asm.add_f64_const("_mle_four", 4.0)
    c_quarter = asm.add_f64_const("_mle_quarter", 0.25)
    c_neg_one = asm.add_f64_const("_mle_neg_one", -1.0)
    c_nan = asm.add_u64_const("_mle_nan", 0x7FF8000000000000)

    # Stack frame inside _gpd_fit_mle (192 bytes):
    #   [SP+128..175] ev  (6 doubles: ll, g_xi, g_beta, h_xx, h_xb, h_bb)
    #   [SP+48..95]   nev (6 doubles)
    #   [SP+96]       d0 (score at s=0)
    #   [SP+104]      nx / saved prev_s
    #   [SP+112]      nb / saved prev_h
    #   [SP+120]      best_ll
    #   [SP+176]      saved s_cur (during neg grid loop)
    #   [SP+184]      saved h_cur (during neg grid loop)
    asm.label("_gpd_fit_mle")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    _save_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.sub_imm(SP, SP, 192)

    asm.mov(19, 0)  # x19 = y_ptr
    asm.mov(20, 1)  # x20 = z_buf
    asm.mov(21, 2)  # x21 = n
    asm.mov(22, 3)  # x22 = out_fit_ptr
    asm.fmov_d(8, 0)  # d8 = max_y
    asm.fmov_d(9, 1)  # d9 = y_mean

    # Normalize z_buf[i] = y[i] / max_y and accumulate sum_z2 via NEON .2d (1-branch loop)
    asm.ldr_d_lit(0, c_one)
    asm.fdiv_d(10, 0, 8)  # d10 = inv_M
    asm.dup_2d_elem0(2, 10)
    asm.movi_2d_zero(3)  # acc_z2
    asm.mov(4, 19)
    asm.mov(5, 20)
    asm.lsr_imm(6, 21, 1)
    asm.cbz(6, "_mle_norm_tail")
    asm.label("_mle_norm_vec")
    asm.ldr_q_post(0, 4, 16)
    asm.fmul_2d(0, 0, 2)
    asm.str_q_post(0, 5, 16)
    asm.fmla_2d(3, 0, 0)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_mle_norm_vec")

    asm.label("_mle_norm_tail")
    asm.faddp_d(3, 3)  # sum_z2
    asm.movz(7, 1)
    asm.and_reg(6, 21, 7)
    asm.cbz(6, "_mle_norm_done")
    asm.ldr_d(0, 4, 0)
    asm.fmul_d(0, 0, 10)
    asm.str_d(0, 5, 0)
    asm.fmadd_d(3, 0, 0, 3)

    asm.label("_mle_norm_done")
    # d0_score = 0.5*(sum_z2/n) - (y_mean/max_y)^2
    asm.ucvtf_d_x(4, 21)
    asm.fdiv_d(3, 3, 4)  # m2
    asm.ldr_d_lit(5, c_half)
    asm.fmul_d(3, 3, 5)
    asm.fmul_d(4, 9, 10)  # m1
    asm.fmsub_d(11, 4, 4, 3)  # d11 = d0 = 0.5*m2 - m1^2
    asm.str_d(11, SP, 96)

    # Candidate 0: exponential (xi=0, beta=y_mean)
    asm.movi_2d_zero(12)  # d12 = best_xi = 0.0
    asm.fmov_d(13, 9)  # d13 = best_beta = y_mean
    asm.mov(0, 19)
    asm.mov(1, 21)
    asm.fmov_d(0, 12)
    asm.fmov_d(1, 13)
    asm.add_imm(2, SP, 128)
    asm.bl("_gpd_eval_ll_grad_hess")
    asm.ldr_d(14, SP, 128)  # d14 = best_ll
    asm.str_d(14, SP, 120)

    def _emit_check_cand_inline(tag: str) -> None:
        """Evaluate Grimshaw root (d0=root_s, d1=root_sl) and update (d12, d13, [SP+120]) if better."""
        asm.ldr_d_lit(2, c_neg_one)
        asm.fcmp_d(1, 2)
        asm.b_cond("ls", f"_mle_cc_done_{tag}")
        asm.fmov_d(10, 1)  # cand_xi = root_sl
        asm.fabs_d(2, 0)
        asm.ldr_d_lit(3, c_1e_12)
        asm.fcmp_d(2, 3)
        asm.b_cond("ls", f"_mle_cc_bm_{tag}")
        asm.fmul_d(11, 8, 1)  # max_y * root_sl
        asm.fdiv_d(11, 11, 0)  # cand_beta
        asm.b(f"_mle_cc_val_{tag}")
        asm.label(f"_mle_cc_bm_{tag}")
        asm.fmov_d(11, 9)
        asm.label(f"_mle_cc_val_{tag}")
        asm.fcmp_d_zero(11)
        asm.b_cond("ls", f"_mle_cc_done_{tag}")
        asm.fmul_d(2, 10, 8)
        asm.fdiv_d(2, 2, 11)
        asm.ldr_d_lit(3, c_one)
        asm.fadd_d(2, 2, 3)
        asm.fcmp_d_zero(2)
        asm.b_cond("ls", f"_mle_cc_done_{tag}")
        asm.mov(0, 19)
        asm.mov(1, 21)
        asm.fmov_d(0, 10)
        asm.fmov_d(1, 11)
        asm.add_imm(2, SP, 48)
        asm.bl("_gpd_eval_ll_grad_hess")
        asm.ldr_d(0, SP, 48)
        asm.ldr_d(14, SP, 120)
        asm.fcmp_d(0, 14)
        asm.b_cond("ls", f"_mle_cc_done_{tag}")
        asm.fmov_d(12, 10)
        asm.fmov_d(13, 11)
        asm.str_d(0, SP, 120)
        asm.label(f"_mle_cc_done_{tag}")

    # ---- Stage 1A: Positive branch (s > 0) ----
    asm.ldr_d(11, SP, 96)  # d0
    asm.ldr_d_lit(0, c_1e_15)
    asm.fcmp_d(11, 0)
    asm.b_cond("ls", "_mle_pos_probe_entry")

    # d0 > 1e-15: fast walk from s = 1.0
    asm.ldr_d_lit(10, c_one)  # d10 = s = 1.0
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.fmov_d(0, 10)
    asm.bl("_profile_eval")  # d0 = h
    asm.fmov_d(11, 0)  # d11 = h
    asm.movz(23, 40)
    asm.fcmp_d_zero(11)
    asm.b_cond("ls", "_mle_pos_down")

    # Walk upward (hi *= 4)
    asm.ldr_d_lit(15, c_four)
    asm.fmul_d(15, 10, 15)
    asm.label("_mle_pos_up_loop")
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.fmov_d(0, 15)
    asm.bl("_profile_eval")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_mle_pos_up_step")
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.fmov_d(0, 10)
    asm.fmov_d(1, 15)
    asm.fmov_d(2, 11)
    asm.bl("_refine_profile_root")
    _emit_check_cand_inline("pos_up")
    asm.b("_mle_neg_entry")

    asm.label("_mle_pos_up_step")
    asm.fmov_d(10, 15)
    asm.fmov_d(11, 0)
    asm.ldr_d_lit(1, c_four)
    asm.fmul_d(15, 15, 1)
    asm.subs_imm(23, 23, 1)
    asm.b_cond("ne", "_mle_pos_up_loop")
    asm.b("_mle_neg_entry")

    # Walk downward (lo *= 0.25)
    asm.label("_mle_pos_down")
    asm.ldr_d_lit(15, c_quarter)
    asm.fmul_d(15, 10, 15)
    asm.label("_mle_pos_dn_loop")
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.fmov_d(0, 15)
    asm.bl("_profile_eval")
    asm.fcmp_d_zero(0)
    asm.b_cond("mi", "_mle_pos_dn_step")
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.fmov_d(2, 0)
    asm.fmov_d(0, 15)
    asm.fmov_d(1, 10)
    asm.bl("_refine_profile_root")
    _emit_check_cand_inline("pos_dn")
    asm.b("_mle_neg_entry")

    asm.label("_mle_pos_dn_step")
    asm.fmov_d(10, 15)
    asm.fmov_d(11, 0)
    asm.ldr_d_lit(1, c_quarter)
    asm.fmul_d(15, 15, 1)
    asm.subs_imm(23, 23, 1)
    asm.b_cond("ne", "_mle_pos_dn_loop")
    asm.b("_mle_neg_entry")

    # d0 <= 1e-15: probe POS_PROBE[4] = {0.05, 0.25, 1.0, 4.0} for any h > 0
    asm.label("_mle_pos_probe_entry")
    asm.adr(24, pos_probe_lbl)
    asm.movz(23, 0)
    asm.label("_mle_pos_probe_loop")
    asm.cmp_imm(23, 4)
    asm.b_cond("hs", "_mle_neg_entry")
    asm.ldr_d_reg_lsl3(10, 24, 23)  # probe s
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.fmov_d(0, 10)
    asm.bl("_profile_eval")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_mle_pos_probe_hit")
    asm.add_imm(23, 23, 1)
    asm.b("_mle_pos_probe_loop")

    asm.label("_mle_pos_probe_hit")
    asm.fmov_d(11, 0)  # h_lo > 0 at d10 = lo
    asm.movz(23, 32)
    asm.ldr_d_lit(15, c_four)
    asm.fmul_d(15, 10, 15)
    asm.b("_mle_pos_up_loop")

    # ---- Stage 1B: Negative branch (s < 0) ----
    # Always scan NEG_GRID when d0 <= 1e-15; when d0 > 1e-15, probe {-0.98, -0.75, -0.25}
    # and trigger full NEG_GRID scan if any probe has h <= 0.
    asm.label("_mle_neg_entry")
    asm.ldr_d(11, SP, 96)  # d0
    asm.ldr_d_lit(0, c_1e_15)
    asm.fcmp_d(11, 0)
    asm.b_cond("ls", "_mle_neg_scan")

    asm.adr(24, neg_probe_lbl)
    asm.movz(23, 0)
    asm.label("_mle_neg_probe_loop")
    asm.cmp_imm(23, 3)
    asm.b_cond("hs", "_mle_stage2")
    asm.ldr_d_reg_lsl3(10, 24, 23)
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.fmov_d(0, 10)
    asm.bl("_profile_eval")
    asm.fcmp_d_zero(0)
    asm.b_cond("ls", "_mle_neg_scan")
    asm.add_imm(23, 23, 1)
    asm.b("_mle_neg_probe_loop")

    # Full NEG_GRID scan checking ALL local-max crossings (h >= 0 && prev_h <= 0)
    asm.label("_mle_neg_scan")
    asm.adr(24, neg_grid_lbl)
    asm.movz(23, 23)  # idx = 23
    asm.ldr_d_reg_lsl3(10, 24, 23)  # prev_s
    asm.str_d(10, SP, 104)
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.fmov_d(0, 10)
    asm.bl("_profile_eval")
    asm.str_d(0, SP, 112)  # prev_h

    asm.label("_mle_neg_loop")
    asm.cbz(23, "_mle_stage2")
    asm.sub_imm(23, 23, 1)
    asm.ldr_d_reg_lsl3(15, 24, 23)  # s
    asm.str_d(15, SP, 176)
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.fmov_d(0, 15)
    asm.bl("_profile_eval")  # d0 = h
    asm.str_d(0, SP, 184)

    asm.ldr_d(11, SP, 112)  # prev_h
    asm.fcmp_d_zero(0)
    asm.b_cond("mi", "_mle_neg_next")
    asm.fcmp_d_zero(11)
    asm.b_cond("gt", "_mle_neg_next")

    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.fmov_d(2, 0)  # h_lo = h
    asm.ldr_d(0, SP, 176)  # lo = s
    asm.ldr_d(1, SP, 104)  # hi = prev_s
    asm.bl("_refine_profile_root")  # d0 = root_s, d1 = root_sl
    _emit_check_cand_inline("neg")

    asm.label("_mle_neg_next")
    asm.ldr_d(0, SP, 176)
    asm.str_d(0, SP, 104)  # prev_s = s
    asm.ldr_d(0, SP, 184)
    asm.str_d(0, SP, 112)  # prev_h = h
    asm.b("_mle_neg_loop")

    # ---- Stage 2: Exact 2D Safeguarded Newton-Raphson Polish (up to 12 iters) ----
    # d12 = xi, d13 = beta
    asm.label("_mle_stage2")
    asm.mov(0, 19)
    asm.mov(1, 21)
    asm.fmov_d(0, 12)
    asm.fmov_d(1, 13)
    asm.add_imm(2, SP, 128)
    asm.bl("_gpd_eval_ll_grad_hess")

    asm.movz(23, 12)  # outer NR iters
    asm.label("_mle_nr_loop")
    # gn = sqrt(g_xi^2 + (g_beta*beta)^2)
    asm.ldr_d(0, SP, 136)  # g_xi
    asm.ldr_d(1, SP, 144)  # g_beta
    asm.fmul_d(2, 1, 13)
    asm.fmul_d(3, 0, 0)
    asm.fmadd_d(3, 2, 2, 3)
    asm.fsqrt_d(14, 3)  # d14 = gn
    asm.ldr_d_lit(4, c_1e_12)
    asm.fcmp_d(14, 4)
    asm.b_cond("mi", "_mle_finish")

    # J = -H: jxx=-h_xx, jxb=-h_xb, jbb=-h_bb
    asm.ldr_d(2, SP, 152)
    asm.fneg_d(2, 2)  # jxx
    asm.ldr_d(3, SP, 160)
    asm.fneg_d(3, 3)  # jxb
    asm.ldr_d(4, SP, 168)
    asm.fneg_d(4, 4)  # jbb
    asm.fcmp_d_zero(2)
    asm.b_cond("ls", "_mle_finish")
    asm.fcmp_d_zero(4)
    asm.b_cond("ls", "_mle_finish")
    asm.fmul_d(5, 2, 4)
    asm.fmsub_d(5, 3, 3, 5)  # det = jxx*jbb - jxb^2
    asm.ldr_d_lit(6, c_1e_30)
    asm.fcmp_d(5, 6)
    asm.b_cond("ls", "_mle_finish")

    # dx = (jbb*g_xi - jxb*g_beta) / det -> d10
    # db = (-jxb*g_xi + jxx*g_beta) / det -> d11
    asm.fmul_d(6, 4, 0)
    asm.fmsub_d(6, 3, 1, 6)
    asm.fdiv_d(10, 6, 5)
    asm.fmul_d(6, 2, 1)
    asm.fmsub_d(6, 3, 0, 6)
    asm.fdiv_d(11, 6, 5)

    # Backtracking line search (up to 12 halvings)
    asm.ldr_d_lit(15, c_one)  # d15 = step
    asm.movz(24, 12)
    asm.label("_mle_ls_loop")
    asm.fmadd_d(0, 15, 10, 12)  # nx
    asm.fmadd_d(1, 15, 11, 13)  # nb
    asm.fcmp_d_zero(1)
    asm.b_cond("ls", "_mle_ls_halve")
    asm.fmul_d(2, 0, 8)
    asm.fdiv_d(2, 2, 1)
    asm.ldr_d_lit(3, c_one)
    asm.fadd_d(2, 2, 3)
    asm.ldr_d_lit(3, c_1e_12)
    asm.fcmp_d(2, 3)
    asm.b_cond("ls", "_mle_ls_halve")

    # Save nx, nb in [SP+104], [SP+112] and call eval into [SP+48]
    asm.str_d(0, SP, 104)
    asm.str_d(1, SP, 112)
    asm.mov(0, 19)
    asm.mov(1, 21)
    asm.add_imm(2, SP, 48)
    asm.bl("_gpd_eval_ll_grad_hess")

    asm.ldr_d(0, SP, 48)  # nev.ll
    asm.ldr_d(1, SP, 128)  # ev.ll
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_mle_ls_accept")

    # Also accept polish step if nev.ll >= ev.ll - 1e-11*(1 + |ev.ll|) && ngn < 0.5*gn
    asm.fabs_d(2, 1)
    asm.ldr_d_lit(3, c_one)
    asm.fadd_d(2, 2, 3)
    asm.ldr_d_lit(3, c_1e_11)
    asm.fmsub_d(2, 2, 3, 1)  # ev.ll - 1e-11*(1+|ev.ll|)
    asm.fcmp_d(0, 2)
    asm.b_cond("mi", "_mle_ls_halve")

    asm.ldr_d(2, SP, 56)  # nev.g_xi
    asm.ldr_d(3, SP, 64)  # nev.g_beta
    asm.ldr_d(4, SP, 112)  # nb
    asm.fmul_d(3, 3, 4)
    asm.fmul_d(2, 2, 2)
    asm.fmadd_d(2, 3, 3, 2)
    asm.fsqrt_d(2, 2)  # ngn
    asm.ldr_d_lit(3, c_half)
    asm.fmul_d(3, 14, 3)  # 0.5 * gn
    asm.fcmp_d(2, 3)
    asm.b_cond("ge", "_mle_ls_halve")

    asm.label("_mle_ls_accept")
    asm.ldr_d(12, SP, 104)
    asm.ldr_d(13, SP, 112)
    # Copy nev [SP+48..95] -> ev [SP+128..175]
    for off in (0, 16, 32):
        asm.ldr_q(0, SP, 48 + off)
        asm.str_q(0, SP, 128 + off)
    asm.subs_imm(23, 23, 1)
    asm.b_cond("ne", "_mle_nr_loop")
    asm.b("_mle_finish")

    asm.label("_mle_ls_halve")
    asm.ldr_d_lit(2, c_half)
    asm.fmul_d(15, 15, 2)
    asm.subs_imm(24, 24, 1)
    asm.b_cond("ne", "_mle_ls_loop")

    # ---- Finalize GpdFit at [x22] (7 doubles) ----
    asm.label("_mle_finish")
    asm.ldr_d(0, SP, 128)  # ll
    asm.ldr_d(1, SP, 136)  # g_xi
    asm.ldr_d(2, SP, 144)  # g_beta
    asm.fmul_d(2, 2, 13)
    asm.fmul_d(1, 1, 1)
    asm.fmadd_d(1, 2, 2, 1)
    asm.fsqrt_d(1, 1)  # grad_norm

    asm.str_d(12, 22, 0)  # xi
    asm.str_d(13, 22, 8)  # beta
    asm.str_d(0, 22, 16)  # ll
    asm.str_d(1, 22, 24)  # grad_norm

    # Observed information inverse for SEs
    asm.ldr_d(2, SP, 152)
    asm.fneg_d(2, 2)  # jxx
    asm.ldr_d(3, SP, 160)
    asm.fneg_d(3, 3)  # jxb
    asm.ldr_d(4, SP, 168)
    asm.fneg_d(4, 4)  # jbb
    asm.fcmp_d_zero(2)
    asm.b_cond("ls", "_mle_se_nan")
    asm.fcmp_d_zero(4)
    asm.b_cond("ls", "_mle_se_nan")
    asm.fmul_d(5, 2, 4)
    asm.fmsub_d(5, 3, 3, 5)  # det
    asm.ldr_d_lit(6, c_1e_30)
    asm.fcmp_d(5, 6)
    asm.b_cond("ls", "_mle_se_nan")

    asm.ldr_d_lit(6, c_one)
    asm.fdiv_d(6, 6, 5)  # inv_det
    asm.fmul_d(0, 4, 6)  # v_xx
    asm.fmul_d(1, 2, 6)  # v_bb
    asm.fmul_d(7, 3, 6)
    asm.fneg_d(7, 7)  # cov_xb
    asm.fsqrt_d(0, 0)  # se_xi
    asm.fsqrt_d(1, 1)  # se_beta
    asm.str_d(0, 22, 32)
    asm.str_d(1, 22, 40)
    asm.str_d(7, 22, 48)
    asm.b("_mle_ret")

    asm.label("_mle_se_nan")
    asm.ldr_d_lit(0, c_nan)
    asm.str_d(0, 22, 32)
    asm.str_d(0, 22, 40)
    asm.str_d(0, 22, 48)

    asm.label("_mle_ret")
    asm.add_imm(SP, SP, 192)
    _restore_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_var_es_and_profile_ci(asm: Arm64Asm) -> None:
    """Emit `_compute_var_es_ci`, `_profile_ll_at_var`, `_compute_profile_ci_var`, and `_finalize_backtest_summary`."""
    c_one = asm.add_f64_const("_ve_one", 1.0)
    c_two = asm.add_f64_const("_ve_two", 2.0)
    c_half = asm.add_f64_const("_ve_half", 0.5)
    c_zero = asm.add_f64_const("_ve_zero", 0.0)
    c_nan = asm.add_u64_const("_ve_nan", 0x7FF8000000000000)
    c_pinf = asm.add_u64_const("_ve_pinf", 0x7FF0000000000000)
    c_ninf = asm.add_u64_const("_ve_ninf", 0xFFF0000000000000)

    # _compute_var_es_ci(x0=fit_ptr, x1=n_total, d0=u, d1=p_u, d2=alpha, x2=out_rm_ptr)
    # Writes 4 doubles: var, se_var, es, se_es. Explicitly sets es=+Inf, se_es=NaN when xi >= 1.0!
    asm.label("_compute_var_es_ci")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    _save_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.sub_imm(SP, SP, 64)  # scratch [SP+0..55]

    asm.mov(19, 0)  # fit_ptr
    asm.mov(20, 1)  # n_total
    asm.mov(21, 2)  # out_rm_ptr
    asm.fmov_d(8, 0)  # u
    asm.fmov_d(9, 1)  # p_u
    asm.fmov_d(10, 2)  # alpha

    # q_ratio = p_u / (1 - alpha); reject alpha <= 1 - p_u (below-threshold body extrapolation!)
    asm.ldr_d_lit(1, c_one)
    asm.fsub_d(0, 1, 10)  # 1 - alpha
    asm.fdiv_d(0, 9, 0)  # q_ratio
    asm.fcmp_d(0, 1)
    asm.b_cond("ls", "_ve_all_nan")

    asm.ldr_d(11, 19, 0)  # d11 = xi
    asm.ldr_d(12, 19, 8)  # d12 = beta
    asm.fcmp_d_zero(12)
    asm.b_cond("ls", "_ve_all_nan")

    asm.bl("_ln_d")
    asm.fmov_d(13, 0)  # d13 = L = ln(q_ratio)
    asm.fmul_d(14, 11, 13)  # d14 = w = xi * L

    asm.fmov_d(0, 14)
    asm.bl("_expm1_over_w")
    asm.fmov_d(15, 0)  # d15 = phi

    asm.fmov_d(0, 14)
    asm.bl("_d_expm1_over_w")
    asm.str_d(0, SP, 0)  # [SP+0] = dphi

    asm.fmov_d(0, 14)
    asm.bl("_exp_d")
    asm.str_d(0, SP, 8)  # [SP+8] = r_xi = exp(w)

    # var_excess = beta * L * phi; var = u + var_excess
    asm.fmul_d(0, 12, 13)
    asm.fmul_d(0, 0, 15)
    asm.str_d(0, SP, 16)  # [SP+16] = var_excess
    asm.fadd_d(1, 8, 0)
    asm.str_d(1, 21, 0)  # out.var

    # Check if se_xi, se_beta, cov_xi_beta are all finite -> x22 = 1 else 0
    asm.movz(10, 0x7FF0, shift=48)
    asm.movz(22, 0)
    asm.ldr(11, 19, 32)
    asm.and_reg(11, 11, 10)
    asm.cmp(11, 10)
    asm.b_cond("eq", "_ve_no_se")
    asm.ldr(11, 19, 40)
    asm.and_reg(11, 11, 10)
    asm.cmp(11, 10)
    asm.b_cond("eq", "_ve_no_se")
    asm.ldr(11, 19, 48)
    asm.and_reg(11, 11, 10)
    asm.cmp(11, 10)
    asm.b_cond("eq", "_ve_no_se")
    asm.movz(22, 1)

    asm.label("_ve_no_se")
    # Precompute vp, dvar_dp, dvar_db, dvar_dx -> store at [SP+24..48]
    asm.ldr_d_lit(0, c_one)
    asm.fsub_d(0, 0, 9)  # 1 - p_u
    asm.fmul_d(0, 0, 9)
    asm.ucvtf_d_x(1, 20)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, SP, 24)  # [SP+24] = vp

    asm.fdiv_d(1, 12, 9)  # beta / p_u
    asm.ldr_d(2, SP, 8)  # r_xi
    asm.fmul_d(1, 1, 2)
    asm.str_d(1, SP, 32)  # [SP+32] = dvar_dp

    asm.fmul_d(2, 13, 15)
    asm.str_d(2, SP, 40)  # [SP+40] = dvar_db

    asm.fmul_d(3, 12, 13)
    asm.fmul_d(3, 3, 13)
    asm.ldr_d(4, SP, 0)  # dphi
    asm.fmul_d(3, 3, 4)
    asm.str_d(3, SP, 48)  # [SP+48] = dvar_dx

    # se_var
    asm.cbz(22, "_ve_sevar_nan")
    asm.ldr_d(4, 19, 32)
    asm.fmul_d(4, 4, 4)  # v_xx
    asm.ldr_d(5, 19, 40)
    asm.fmul_d(5, 5, 5)  # v_bb
    asm.ldr_d(6, 19, 48)  # v_xb
    # v_var = vp*dp^2 + v_xx*dx^2 + v_bb*db^2 + 2*v_xb*dx*db
    asm.fmul_d(1, 1, 1)
    asm.fmul_d(0, 0, 1)  # vp * dp^2
    asm.fmul_d(7, 3, 3)
    asm.fmadd_d(0, 4, 7, 0)
    asm.fmul_d(7, 2, 2)
    asm.fmadd_d(0, 5, 7, 0)
    asm.fmul_d(7, 3, 2)
    asm.fadd_d(7, 7, 7)
    asm.fmadd_d(0, 6, 7, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("mi", "_ve_sevar_nan")
    asm.fsqrt_d(0, 0)
    asm.str_d(0, 21, 8)
    asm.b("_ve_es")

    asm.label("_ve_sevar_nan")
    asm.ldr_d_lit(0, c_nan)
    asm.str_d(0, 21, 8)

    # ES with explicit xi >= 1.0 guard
    asm.label("_ve_es")
    asm.ldr_d_lit(0, c_one)
    asm.fcmp_d(11, 0)
    asm.b_cond("mi", "_ve_es_finite")
    # xi >= 1.0 -> ES = +Inf, se_es = NaN
    asm.ldr_d_lit(0, c_pinf)
    asm.ldr_d_lit(1, c_nan)
    asm.str_d(0, 21, 16)
    asm.str_d(1, 21, 24)
    asm.b("_ve_ret")

    asm.label("_ve_es_finite")
    asm.fsub_d(1, 0, 11)  # 1 - xi
    asm.fdiv_d(1, 0, 1)  # d1 = inv_1mx
    asm.ldr_d(2, SP, 16)  # var_excess
    asm.fadd_d(2, 2, 12)  # var_excess + beta
    asm.fmul_d(2, 2, 1)  # d2 = es_excess
    asm.fadd_d(3, 8, 2)
    asm.str_d(3, 21, 16)  # out.es

    asm.cbz(22, "_ve_sees_nan")
    asm.ldr_d(3, SP, 32)  # dvar_dp
    asm.fmul_d(3, 3, 1)  # des_dp
    asm.ldr_d(4, SP, 40)  # dvar_db
    asm.fadd_d(4, 4, 0)  # dvar_db + 1
    asm.fmul_d(4, 4, 1)  # des_db
    asm.ldr_d(5, SP, 48)  # dvar_dx
    asm.fadd_d(5, 5, 2)  # dvar_dx + es_excess
    asm.fmul_d(5, 5, 1)  # des_dx

    asm.ldr_d(0, SP, 24)  # vp
    asm.fmul_d(3, 3, 3)
    asm.fmul_d(0, 0, 3)  # vp * des_dp^2
    asm.ldr_d(6, 19, 32)
    asm.fmul_d(6, 6, 6)  # v_xx
    asm.fmul_d(7, 5, 5)
    asm.fmadd_d(0, 6, 7, 0)
    asm.ldr_d(6, 19, 40)
    asm.fmul_d(6, 6, 6)  # v_bb
    asm.fmul_d(7, 4, 4)
    asm.fmadd_d(0, 6, 7, 0)
    asm.ldr_d(6, 19, 48)  # v_xb
    asm.fmul_d(7, 5, 4)
    asm.fadd_d(7, 7, 7)
    asm.fmadd_d(0, 6, 7, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("mi", "_ve_sees_nan")
    asm.fsqrt_d(0, 0)
    asm.str_d(0, 21, 24)
    asm.b("_ve_ret")

    asm.label("_ve_sees_nan")
    asm.ldr_d_lit(0, c_nan)
    asm.str_d(0, 21, 24)
    asm.b("_ve_ret")

    asm.label("_ve_all_nan")
    asm.ldr_d_lit(0, c_nan)
    for off in (0, 8, 16, 24):
        asm.str_d(0, 21, off)

    asm.label("_ve_ret")
    asm.add_imm(SP, SP, 64)
    _restore_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ---------------- _profile_ll_at_var ----------------
    # Input: x0=y_ptr, x1=n, d0=max_y, d1=u, d2=L, d3=v, d4=xi_init -> d0 = ll_prof(v)
    c_neg095 = asm.add_f64_const("_plv_neg095", -0.95)
    c_1e_6 = asm.add_f64_const("_plv_1e_6", 1e-6)
    c_2p5 = asm.add_f64_const("_plv_2p5", 2.5)
    c_gr = asm.add_f64_const("_plv_gr", 0.6180339887498948482)
    c_1e_12 = asm.add_f64_const("_plv_1e_12", 1e-12)
    c_1e_10 = asm.add_f64_const("_plv_1e_10", 1e-10)
    c_1e_5 = asm.add_f64_const("_plv_1e_5", 1e-5)
    c_n1e_14 = asm.add_f64_const("_plv_n1e_14", -1e-14)
    c_n0p5 = asm.add_f64_const("_plv_n0p5", -0.5)

    # Helper _eval_prof_pt: x19=y, x20=n, d8=max_y, d9=dv, d10=L, d0=xi -> d0=ll (or -inf), [SP+0..47]=ev
    asm.label("_profile_ll_at_var")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    _save_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.sub_imm(SP, SP, 160)
    # [SP+112..159] = ev, [SP+48] = xi_lo, [SP+56] = xi_hi, [SP+64] = best_ll,
    # [SP+72] = fp, [SP+80] = xi_p, [SP+88] = fc, [SP+96] = fd

    asm.mov(19, 0)  # y
    asm.mov(20, 1)  # n
    asm.fmov_d(8, 0)  # max_y
    asm.fsub_d(9, 3, 1)  # d9 = dv = v - u
    asm.fmov_d(10, 2)  # d10 = L
    asm.fmov_d(11, 4)  # d11 = xi_init

    asm.fcmp_d_zero(9)
    asm.b_cond("ls", "_plv_ret_ninf")

    # xi_lo = -0.95; if dv < max_y: bnd = ln(1 - dv/max_y)/L + 1e-6; xi_lo = max(xi_lo, bnd)
    asm.ldr_d_lit(12, c_neg095)
    asm.fcmp_d(9, 8)
    asm.b_cond("ge", "_plv_lo_ok")
    asm.fdiv_d(0, 9, 8)
    asm.ldr_d_lit(1, c_one)
    asm.fsub_d(0, 1, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("ls", "_plv_lo_ok")
    asm.bl("_ln_d")
    asm.fdiv_d(0, 0, 10)
    asm.ldr_d_lit(1, c_1e_6)
    asm.fadd_d(0, 0, 1)
    asm.fcmp_d(0, 12)
    asm.b_cond("ls", "_plv_lo_ok")
    asm.fmov_d(12, 0)

    asm.label("_plv_lo_ok")
    asm.str_d(12, SP, 48)  # xi_lo
    # xi_hi = (xi_init > 0.5) ? (xi_init + 2.0) : 2.5
    asm.ldr_d_lit(13, c_2p5)
    asm.ldr_d_lit(0, c_half)
    asm.fcmp_d(11, 0)
    asm.b_cond("ls", "_plv_hi_ok")
    asm.ldr_d_lit(0, c_two)
    asm.fadd_d(13, 11, 0)
    asm.label("_plv_hi_ok")
    asm.str_d(13, SP, 56)  # xi_hi

    asm.fcmp_d(12, 13)
    asm.b_cond("ge", "_plv_ret_ninf")

    # Clamp starting xi into (xi_lo, xi_hi)
    asm.fmov_d(14, 11)  # d14 = xi
    asm.fcmp_d(14, 12)
    asm.b_cond("gt", "_plv_init_hi")
    asm.fadd_d(14, 12, 13)
    asm.ldr_d_lit(0, c_half)
    asm.fmul_d(14, 14, 0)
    asm.label("_plv_init_hi")
    asm.fcmp_d(14, 13)
    asm.b_cond("mi", "_plv_init_ok")
    asm.fadd_d(14, 12, 13)
    asm.ldr_d_lit(0, c_half)
    asm.fmul_d(14, 14, 0)
    asm.label("_plv_init_ok")

    asm.ldr_d_lit(15, c_ninf)
    asm.str_d(15, SP, 64)  # best_ll = -Inf

    # Safeguarded 1D Newton loop (20 iters)
    asm.movz(21, 20)
    asm.label("_plv_nr_loop")
    asm.fmul_d(0, 14, 10)  # w = xi * L
    asm.bl("_expm1_over_w")
    asm.str_d(0, SP, 88)  # phi
    asm.fmul_d(1, 10, 0)
    asm.fdiv_d(1, 9, 1)  # beta = dv / (L * phi)
    asm.str_d(1, SP, 96)  # beta
    asm.fcmp_d_zero(1)
    asm.b_cond("ls", "_plv_golden")
    asm.fmul_d(2, 14, 8)
    asm.fdiv_d(2, 2, 1)
    asm.ldr_d_lit(3, c_one)
    asm.fadd_d(2, 2, 3)
    asm.ldr_d_lit(3, c_1e_12)
    asm.fcmp_d(2, 3)
    asm.b_cond("ls", "_plv_golden")

    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.fmov_d(0, 14)
    asm.ldr_d(1, SP, 96)
    asm.add_imm(2, SP, 112)
    asm.bl("_gpd_eval_ll_grad_hess")
    asm.ldr_d(0, SP, 112)  # ll
    asm.ldr_d(1, SP, 64)  # best_ll
    asm.fcmp_d(0, 1)
    asm.b_cond("ls", "_plv_nr_grad")
    asm.str_d(0, SP, 64)

    asm.label("_plv_nr_grad")
    asm.fmul_d(0, 14, 10)
    asm.bl("_d_expm1_over_w")  # d0 = dphi
    asm.ldr_d(1, SP, 96)  # beta
    asm.ldr_d(2, SP, 88)  # phi
    asm.fmul_d(0, 0, 1)
    asm.fmul_d(0, 0, 10)
    asm.fdiv_d(0, 0, 2)
    asm.fneg_d(0, 0)  # db_dx = -beta*L*dphi/phi
    asm.ldr_d(1, SP, 120)  # g_xi
    asm.ldr_d(2, SP, 128)  # g_beta
    asm.fmadd_d(0, 2, 0, 1)  # fp = g_xi + g_beta*db_dx
    asm.str_d(0, SP, 72)  # save fp
    asm.fabs_d(1, 0)
    asm.ldr_d_lit(2, c_1e_10)
    asm.fcmp_d(1, 2)
    asm.b_cond("mi", "_plv_ret_best")

    # Finite-diff 2nd derivative at xi_p = (xi + 1e-5 < xi_hi) ? xi+1e-5 : xi-1e-5
    asm.ldr_d_lit(1, c_1e_5)
    asm.fadd_d(2, 14, 1)
    asm.ldr_d(3, SP, 56)  # xi_hi
    asm.fcmp_d(2, 3)
    asm.b_cond("mi", "_plv_xip_ok")
    asm.fsub_d(2, 14, 1)
    asm.label("_plv_xip_ok")
    asm.str_d(2, SP, 80)  # xi_p

    asm.fmul_d(0, 2, 10)
    asm.bl("_expm1_over_w")
    asm.str_d(0, SP, 88)  # phip
    asm.fmul_d(1, 10, 0)
    asm.fdiv_d(1, 9, 1)  # betap
    asm.str_d(1, SP, 96)
    asm.fcmp_d_zero(1)
    asm.b_cond("ls", "_plv_golden")
    asm.ldr_d(2, SP, 80)
    asm.fmul_d(3, 2, 8)
    asm.fdiv_d(3, 3, 1)
    asm.ldr_d_lit(4, c_one)
    asm.fadd_d(3, 3, 4)
    asm.ldr_d_lit(4, c_1e_12)
    asm.fcmp_d(3, 4)
    asm.b_cond("ls", "_plv_golden")

    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.ldr_d(0, SP, 80)
    asm.ldr_d(1, SP, 96)
    asm.add_imm(2, SP, 112)
    asm.bl("_gpd_eval_ll_grad_hess")

    asm.ldr_d(0, SP, 80)
    asm.fmul_d(0, 0, 10)
    asm.bl("_d_expm1_over_w")
    asm.ldr_d(1, SP, 96)
    asm.ldr_d(2, SP, 88)
    asm.fmul_d(0, 0, 1)
    asm.fmul_d(0, 0, 10)
    asm.fdiv_d(0, 0, 2)
    asm.fneg_d(0, 0)
    asm.ldr_d(1, SP, 120)
    asm.ldr_d(2, SP, 128)
    asm.fmadd_d(0, 2, 0, 1)  # fpp_val
    asm.ldr_d(1, SP, 72)  # fp
    asm.fsub_d(0, 0, 1)
    asm.ldr_d(2, SP, 80)
    asm.fsub_d(2, 2, 14)  # xi_p - xi
    asm.fdiv_d(0, 0, 2)  # f2

    # Check finite and f2 < -1e-14
    asm.movz(6, 0x7FF0, shift=48)
    asm.fmov_x_d(7, 0)
    asm.and_reg(7, 7, 6)
    asm.cmp(7, 6)
    asm.b_cond("eq", "_plv_golden")
    asm.ldr_d_lit(2, c_n1e_14)
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_plv_golden")

    # step = clamp(-fp / f2, -0.5, 0.5)
    asm.fdiv_d(0, 1, 0)
    asm.fneg_d(0, 0)
    asm.ldr_d_lit(2, c_half)
    asm.fmin_d(0, 0, 2)
    asm.ldr_d_lit(2, c_n0p5)
    asm.fmax_d(0, 0, 2)
    asm.fadd_d(0, 14, 0)  # nxt

    asm.ldr_d(2, SP, 48)  # xi_lo
    asm.fcmp_d(0, 2)
    asm.b_cond("gt", "_plv_chk_hi")
    asm.fadd_d(0, 14, 2)
    asm.ldr_d_lit(3, c_half)
    asm.fmul_d(0, 0, 3)
    asm.label("_plv_chk_hi")
    asm.ldr_d(2, SP, 56)  # xi_hi
    asm.fcmp_d(0, 2)
    asm.b_cond("mi", "_plv_chk_conv")
    asm.fadd_d(0, 14, 2)
    asm.ldr_d_lit(3, c_half)
    asm.fmul_d(0, 0, 3)
    asm.label("_plv_chk_conv")
    asm.fsub_d(2, 0, 14)
    asm.fabs_d(2, 2)
    asm.ldr_d_lit(3, c_1e_12)
    asm.fcmp_d(2, 3)
    asm.b_cond("mi", "_plv_ret_best")
    asm.fmov_d(14, 0)
    asm.subs_imm(21, 21, 1)
    asm.b_cond("ne", "_plv_nr_loop")

    # Golden-section fallback (48 iters) on [xi_lo, xi_hi]
    asm.label("_plv_golden")
    asm.ldr_d(12, SP, 48)  # a = xi_lo
    asm.ldr_d(13, SP, 56)  # b = xi_hi
    asm.ldr_d_lit(11, c_gr)
    # c = b - gr*(b-a) -> d14; d = a + gr*(b-a) -> d15
    asm.fsub_d(0, 13, 12)
    asm.fmul_d(0, 0, 11)
    asm.fsub_d(14, 13, 0)
    asm.fadd_d(15, 12, 0)

    def _emit_eval_xi_inline(xi_reg: int, dst_off: int, tag: str) -> None:
        asm.fmul_d(0, xi_reg, 10)
        asm.bl("_expm1_over_w")
        asm.fmul_d(1, 10, 0)
        asm.fdiv_d(1, 9, 1)  # beta
        asm.fcmp_d_zero(1)
        asm.b_cond("ls", f"_plv_bad_{tag}")
        asm.fmul_d(2, xi_reg, 8)
        asm.fdiv_d(2, 2, 1)
        asm.ldr_d_lit(3, c_one)
        asm.fadd_d(2, 2, 3)
        asm.fcmp_d_zero(2)
        asm.b_cond("ls", f"_plv_bad_{tag}")
        asm.mov(0, 19)
        asm.mov(1, 20)
        asm.fmov_d(0, xi_reg)
        asm.add_imm(2, SP, 112)
        asm.bl("_gpd_eval_ll_grad_hess")
        asm.ldr_d(0, SP, 112)
        asm.str_d(0, SP, dst_off)
        asm.b(f"_plv_ok_{tag}")
        asm.label(f"_plv_bad_{tag}")
        asm.ldr_d_lit(0, c_ninf)
        asm.str_d(0, SP, dst_off)
        asm.label(f"_plv_ok_{tag}")

    _emit_eval_xi_inline(14, 88, "initc")
    _emit_eval_xi_inline(15, 96, "initd")

    asm.movz(21, 48)
    asm.label("_plv_gs_loop")
    asm.ldr_d(0, SP, 88)  # fc
    asm.ldr_d(1, SP, 96)  # fd
    asm.fcmp_d(0, 1)
    asm.b_cond("ls", "_plv_gs_right")
    asm.fmov_d(13, 15)  # b = d
    asm.fmov_d(15, 14)  # d = c
    asm.str_d(0, SP, 96)  # fd = fc
    asm.fsub_d(2, 13, 12)
    asm.fmsub_d(14, 11, 2, 13)  # c = b - gr*(b - a)
    _emit_eval_xi_inline(14, 88, "stepc")
    asm.b("_plv_gs_next")

    asm.label("_plv_gs_right")
    asm.fmov_d(12, 14)  # a = c
    asm.fmov_d(14, 15)  # c = d
    asm.str_d(1, SP, 88)  # fc = fd
    asm.fsub_d(2, 13, 12)
    asm.fmadd_d(15, 11, 2, 12)  # d = a + gr*(b - a)
    _emit_eval_xi_inline(15, 96, "stepd")

    asm.label("_plv_gs_next")
    asm.subs_imm(21, 21, 1)
    asm.b_cond("ne", "_plv_gs_loop")

    asm.fadd_d(14, 12, 13)
    asm.ldr_d_lit(0, c_half)
    asm.fmul_d(14, 14, 0)
    _emit_eval_xi_inline(14, 72, "mid")
    asm.ldr_d(0, SP, 64)  # best_ll
    asm.ldr_d(1, SP, 72)
    asm.fmax_d(0, 0, 1)
    asm.ldr_d(1, SP, 88)
    asm.fmax_d(0, 0, 1)
    asm.ldr_d(1, SP, 96)
    asm.fmax_d(0, 0, 1)
    asm.str_d(0, SP, 64)

    asm.label("_plv_ret_best")
    asm.ldr_d(0, SP, 64)
    asm.b("_plv_exit")

    asm.label("_plv_ret_ninf")
    asm.ldr_d_lit(0, c_ninf)

    asm.label("_plv_exit")
    asm.add_imm(SP, SP, 160)
    _restore_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ---------------- _compute_profile_ci_var ----------------
    # Input: x0=y_ptr, x1=n, x2=fit_ptr, x3=out_pair_ptr ([lo, hi]),
    #        d0=max_y, d1=u, d2=p_u, d3=alpha, d4=var_hat, d5=se_var
    c_chi2_half = asm.add_f64_const("_pci_chi2_half", 1.9207294103470620)
    c_1e_9 = asm.add_f64_const("_pci_1e_9", 1e-9)
    c_quarter = asm.add_f64_const("_pci_quarter", 0.25)

    asm.label("_compute_profile_ci_var")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    _save_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.sub_imm(SP, SP, 48)  # [SP+0]=se_var, [SP+8]=xi_hat, [SP+16]=step_base, [SP+24]=mid

    asm.mov(19, 0)  # y
    asm.mov(20, 1)  # n
    asm.mov(21, 2)  # fit_ptr
    asm.mov(22, 3)  # out_pair_ptr
    asm.fmov_d(8, 0)  # max_y
    asm.fmov_d(9, 1)  # u
    asm.fmov_d(12, 4)  # var_hat
    asm.str_d(5, SP, 0)  # se_var

    # q_ratio = p_u / (1 - alpha) > 1.0 and finite(var_hat) and var_hat > u
    asm.ldr_d_lit(0, c_one)
    asm.fsub_d(1, 0, 3)
    asm.fdiv_d(1, 2, 1)  # q_ratio
    asm.fcmp_d(1, 0)
    asm.b_cond("ls", "_pci_nan")
    asm.movz(6, 0x7FF0, shift=48)
    asm.fmov_x_d(7, 12)
    asm.and_reg(7, 7, 6)
    asm.cmp(7, 6)
    asm.b_cond("eq", "_pci_nan")
    asm.fcmp_d(12, 9)
    asm.b_cond("ls", "_pci_nan")

    asm.fmov_d(0, 1)
    asm.bl("_ln_d")
    asm.fmov_d(10, 0)  # d10 = L
    asm.ldr_d(0, 21, 16)  # fit.ll
    asm.ldr_d_lit(1, c_chi2_half)
    asm.fsub_d(11, 0, 1)  # d11 = target
    asm.ldr_d(0, 21, 0)
    asm.str_d(0, SP, 8)  # xi_hat

    # step_base = (finite(se_var) && se_var > 0) ? se_var : 0.25*(var_hat - u)
    asm.ldr_d(0, SP, 0)
    asm.movz(6, 0x7FF0, shift=48)
    asm.fmov_x_d(7, 0)
    asm.and_reg(7, 7, 6)
    asm.cmp(7, 6)
    asm.b_cond("eq", "_pci_fb_step")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_pci_step_ok")
    asm.label("_pci_fb_step")
    asm.fsub_d(0, 12, 9)
    asm.ldr_d_lit(1, c_quarter)
    asm.fmul_d(0, 0, 1)
    asm.label("_pci_step_ok")
    asm.str_d(0, SP, 16)  # step_base

    # ---- Lower CI bound ----
    asm.fsub_d(0, 12, 9)
    asm.ldr_d_lit(1, c_1e_9)
    asm.fmadd_d(13, 0, 1, 9)  # d13 = lo = u + 1e-9*(var_hat - u)
    asm.fmov_d(14, 12)  # d14 = hi = var_hat
    # probe = var_hat - 2*step_base
    asm.ldr_d(0, SP, 16)
    asm.fadd_d(0, 0, 0)
    asm.fsub_d(15, 12, 0)  # probe
    asm.fcmp_d(15, 13)
    asm.b_cond("ls", "_pci_chk_lo")
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.fmov_d(0, 8)
    asm.fmov_d(1, 9)
    asm.fmov_d(2, 10)
    asm.fmov_d(3, 15)
    asm.ldr_d(4, SP, 8)
    asm.bl("_profile_ll_at_var")
    asm.fcmp_d(0, 11)
    asm.b_cond("ge", "_pci_chk_lo")
    asm.fmov_d(13, 15)

    asm.label("_pci_chk_lo")
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.fmov_d(0, 8)
    asm.fmov_d(1, 9)
    asm.fmov_d(2, 10)
    asm.fmov_d(3, 13)
    asm.ldr_d(4, SP, 8)
    asm.bl("_profile_ll_at_var")
    asm.fcmp_d(0, 11)
    asm.b_cond("mi", "_pci_lo_bisect")
    asm.str_d(13, 22, 0)
    asm.b("_pci_upper")

    asm.label("_pci_lo_bisect")
    asm.movz(23, 40)
    asm.label("_pci_lo_loop")
    asm.fadd_d(15, 13, 14)
    asm.ldr_d_lit(0, c_half)
    asm.fmul_d(15, 15, 0)
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.fmov_d(0, 8)
    asm.fmov_d(1, 9)
    asm.fmov_d(2, 10)
    asm.fmov_d(3, 15)
    asm.ldr_d(4, SP, 8)
    asm.bl("_profile_ll_at_var")
    asm.fcmp_d(0, 11)
    asm.b_cond("ge", "_pci_lo_sethi")
    asm.fmov_d(13, 15)
    asm.b("_pci_lo_next")
    asm.label("_pci_lo_sethi")
    asm.fmov_d(14, 15)
    asm.label("_pci_lo_next")
    asm.subs_imm(23, 23, 1)
    asm.b_cond("ne", "_pci_lo_loop")
    asm.fadd_d(0, 13, 14)
    asm.ldr_d_lit(1, c_half)
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, 22, 0)

    # ---- Upper CI bound ----
    asm.label("_pci_upper")
    asm.fmov_d(13, 12)  # ulo = var_hat
    asm.ldr_d(0, SP, 16)
    asm.fadd_d(0, 0, 0)
    asm.fadd_d(14, 12, 0)  # uhi = var_hat + 2*step_base
    asm.movz(23, 24)
    asm.label("_pci_hi_br")
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.fmov_d(0, 8)
    asm.fmov_d(1, 9)
    asm.fmov_d(2, 10)
    asm.fmov_d(3, 14)
    asm.ldr_d(4, SP, 8)
    asm.bl("_profile_ll_at_var")
    asm.fcmp_d(0, 11)
    asm.b_cond("mi", "_pci_hi_bisect")
    asm.fmov_d(13, 14)
    asm.fsub_d(0, 14, 12)
    asm.fadd_d(0, 0, 0)
    asm.fadd_d(14, 12, 0)
    asm.subs_imm(23, 23, 1)
    asm.b_cond("ne", "_pci_hi_br")
    asm.ldr_d_lit(0, c_pinf)
    asm.str_d(0, 22, 8)
    asm.b("_pci_ret")

    asm.label("_pci_hi_bisect")
    asm.movz(23, 40)
    asm.label("_pci_hi_loop")
    asm.fadd_d(15, 13, 14)
    asm.ldr_d_lit(0, c_half)
    asm.fmul_d(15, 15, 0)
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.fmov_d(0, 8)
    asm.fmov_d(1, 9)
    asm.fmov_d(2, 10)
    asm.fmov_d(3, 15)
    asm.ldr_d(4, SP, 8)
    asm.bl("_profile_ll_at_var")
    asm.fcmp_d(0, 11)
    asm.b_cond("mi", "_pci_hi_sethi")
    asm.fmov_d(13, 15)
    asm.b("_pci_hi_next")
    asm.label("_pci_hi_sethi")
    asm.fmov_d(14, 15)
    asm.label("_pci_hi_next")
    asm.subs_imm(23, 23, 1)
    asm.b_cond("ne", "_pci_hi_loop")
    asm.fadd_d(0, 13, 14)
    asm.ldr_d_lit(1, c_half)
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, 22, 8)
    asm.b("_pci_ret")

    asm.label("_pci_nan")
    asm.ldr_d_lit(0, c_nan)
    asm.str_d(0, 22, 0)
    asm.str_d(0, 22, 8)

    asm.label("_pci_ret")
    asm.add_imm(SP, SP, 48)
    _restore_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ---------------- _finalize_backtest_summary ----------------
    # Input: x0=bt_ptr, x1=n_oos, x2=n_es_fin, d0=alpha, d1=sum_ratio, d2=sum_var, d3=sum_es_fin
    c_n1e_12 = asm.add_f64_const("_fbs_n1e_12", -1e-12)
    asm.label("_finalize_backtest_summary")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    _save_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.sub_imm(SP, SP, 48)
    # [SP+0]=sum_ratio, [SP+8]=sum_var, [SP+16]=sum_es_fin, [SP+24]=lr_uc, [SP+32]=ll0, [SP+40]=ll1

    asm.mov(19, 0)  # bt_ptr
    asm.mov(20, 2)  # n_es_fin
    asm.str_d(1, SP, 0)  # sum_ratio
    asm.str_d(2, SP, 8)  # sum_var
    asm.str_d(3, SP, 16)  # sum_es_fin

    asm.ucvtf_d_x(8, 1)  # d8 = N
    asm.ldr_d_lit(1, c_one)
    asm.fsub_d(9, 1, 0)  # d9 = p = 1 - alpha
    asm.ldr_d(10, 19, 0)  # d10 = X = hits
    asm.fdiv_d(11, 10, 8)  # d11 = pi = X / N
    asm.str_d(11, 19, 8)  # bt->hit_rate

    # Kupiec LR_uc = 2 * (ll_alt - ll_null)
    asm.fmov_d(0, 10)
    asm.fmov_d(1, 9)
    asm.bl("_xlogp")
    asm.fmov_d(12, 0)  # xlogp(X, p)
    asm.fsub_d(0, 8, 10)  # N - X
    asm.ldr_d_lit(1, c_one)
    asm.fsub_d(1, 1, 9)  # 1 - p
    asm.bl("_xlogp")
    asm.fadd_d(12, 12, 0)  # d12 = ll_null

    asm.fmov_d(0, 10)
    asm.fmov_d(1, 11)
    asm.bl("_xlogp")
    asm.fmov_d(13, 0)  # xlogp(X, pi)
    asm.fsub_d(0, 8, 10)  # N - X
    asm.ldr_d_lit(1, c_one)
    asm.fsub_d(1, 1, 11)  # 1 - pi
    asm.bl("_xlogp")
    asm.fadd_d(13, 13, 0)  # d13 = ll_alt

    asm.fsub_d(0, 13, 12)
    asm.fadd_d(0, 0, 0)  # lr_uc
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_fbs_uc_ok")
    asm.ldr_d_lit(1, c_n1e_12)
    asm.fcmp_d(0, 1)
    asm.b_cond("ls", "_fbs_uc_ok")
    asm.ldr_d_lit(0, c_zero)
    asm.label("_fbs_uc_ok")
    asm.str_d(0, 19, 48)  # bt->lr_uc
    asm.str_d(0, SP, 24)  # save lr_uc

    # Christoffersen LR_ind
    asm.ldr_d(12, 19, 16)  # n00
    asm.ldr_d(13, 19, 24)  # n01
    asm.ldr_d(14, 19, 32)  # n10
    asm.ldr_d(15, 19, 40)  # n11
    asm.fadd_d(0, 12, 13)  # r0
    asm.fadd_d(1, 14, 15)  # r1
    asm.fadd_d(2, 0, 1)  # tot
    asm.ldr_d_lit(3, c_zero)
    asm.fcmp_d_zero(2)
    asm.b_cond("ls", "_fbs_ind_store")

    # p2 = (n01 + n11) / tot
    asm.fadd_d(3, 13, 15)  # n01 + n11
    asm.fdiv_d(3, 3, 2)  # p2
    asm.str_d(3, SP, 32)  # temp p2
    # ll0 = xlogp(n00 + n10, 1 - p2) + xlogp(n01 + n11, p2)
    asm.fadd_d(0, 12, 14)
    asm.ldr_d_lit(1, c_one)
    asm.fsub_d(1, 1, 3)
    asm.bl("_xlogp")
    asm.str_d(0, SP, 40)  # temp ll0_a
    asm.fadd_d(0, 13, 15)
    asm.ldr_d(1, SP, 32)  # p2
    asm.bl("_xlogp")
    asm.ldr_d(1, SP, 40)
    asm.fadd_d(0, 0, 1)
    asm.str_d(0, SP, 32)  # [SP+32] = ll0

    asm.ldr_d_lit(0, c_zero)
    asm.str_d(0, SP, 40)  # [SP+40] = ll1 = 0.0

    # Row 0: if r0 > 0: p01 = n01 / r0
    asm.fadd_d(2, 12, 13)  # r0
    asm.fcmp_d_zero(2)
    asm.b_cond("ls", "_fbs_row1")
    asm.fdiv_d(1, 13, 2)  # p01
    asm.fmov_d(0, 13)
    asm.bl("_xlogp")
    asm.ldr_d(1, SP, 40)
    asm.fadd_d(1, 1, 0)
    asm.str_d(1, SP, 40)
    asm.fadd_d(2, 12, 13)
    asm.fdiv_d(1, 13, 2)
    asm.ldr_d_lit(2, c_one)
    asm.fsub_d(1, 2, 1)  # 1 - p01
    asm.fmov_d(0, 12)
    asm.bl("_xlogp")
    asm.ldr_d(1, SP, 40)
    asm.fadd_d(1, 1, 0)
    asm.str_d(1, SP, 40)

    # Row 1: if r1 > 0: p11 = n11 / r1
    asm.label("_fbs_row1")
    asm.fadd_d(2, 14, 15)  # r1
    asm.fcmp_d_zero(2)
    asm.b_cond("ls", "_fbs_ind_fin")
    asm.fdiv_d(1, 15, 2)  # p11
    asm.fmov_d(0, 15)
    asm.bl("_xlogp")
    asm.ldr_d(1, SP, 40)
    asm.fadd_d(1, 1, 0)
    asm.str_d(1, SP, 40)
    asm.fadd_d(2, 14, 15)
    asm.fdiv_d(1, 15, 2)
    asm.ldr_d_lit(2, c_one)
    asm.fsub_d(1, 2, 1)  # 1 - p11
    asm.fmov_d(0, 14)
    asm.bl("_xlogp")
    asm.ldr_d(1, SP, 40)
    asm.fadd_d(1, 1, 0)
    asm.str_d(1, SP, 40)

    asm.label("_fbs_ind_fin")
    asm.ldr_d(0, SP, 40)  # ll1
    asm.ldr_d(1, SP, 32)  # ll0
    asm.fsub_d(3, 0, 1)
    asm.fadd_d(3, 3, 3)  # lr_ind
    asm.fcmp_d_zero(3)
    asm.b_cond("ge", "_fbs_ind_store")
    asm.ldr_d_lit(1, c_n1e_12)
    asm.fcmp_d(3, 1)
    asm.b_cond("ls", "_fbs_ind_store")
    asm.ldr_d_lit(3, c_zero)

    asm.label("_fbs_ind_store")
    asm.str_d(3, 19, 56)  # bt->lr_ind
    asm.ldr_d(0, SP, 24)  # lr_uc
    asm.fadd_d(0, 0, 3)
    asm.str_d(0, 19, 64)  # bt->lr_cc

    # Acerbi-Szekely Z1 & Z2
    asm.ldr_d(0, SP, 0)  # sum_ratio
    asm.ldr_d_lit(1, c_one)
    asm.fcmp_d_zero(10)
    asm.b_cond("ls", "_fbs_z1_nan")
    asm.fdiv_d(2, 0, 10)
    asm.fsub_d(2, 1, 2)
    asm.str_d(2, 19, 72)
    asm.b("_fbs_z2")
    asm.label("_fbs_z1_nan")
    asm.ldr_d_lit(2, c_nan)
    asm.str_d(2, 19, 72)

    asm.label("_fbs_z2")
    asm.fmul_d(2, 8, 9)  # N * p
    asm.fdiv_d(2, 0, 2)
    asm.fsub_d(2, 1, 2)
    asm.str_d(2, 19, 80)  # bt->acerbi_z2

    # mean_var & mean_es
    asm.ldr_d(0, SP, 8)  # sum_var
    asm.fdiv_d(0, 0, 8)
    asm.str_d(0, 19, 88)
    asm.cbz(20, "_fbs_es_inf")
    asm.ldr_d(0, SP, 16)  # sum_es_fin
    asm.ucvtf_d_x(1, 20)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, 19, 96)
    asm.b("_fbs_ret")
    asm.label("_fbs_es_inf")
    asm.ldr_d_lit(0, c_pinf)
    asm.str_d(0, 19, 96)

    asm.label("_fbs_ret")
    asm.add_imm(SP, SP, 48)
    _restore_callee_d(asm, [8, 9, 10, 11, 12, 13, 14, 15])
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
