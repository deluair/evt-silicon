#!/usr/bin/env python3
"""Raw ARM64+NEON Mach-O executable compiler for `dist/evt_arm64`.

Emits a standalone <= 65,536 B Apple Silicon macOS Mach-O executable directly from
raw 32-bit AArch64/NEON instruction words in Python — zero C compiler, zero assembler,
zero linker, zero libc/libm imports (direct XNU `svc #0x80` syscalls + inline SHA-256
`LC_CODE_SIGNATURE`).
"""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silicon.arm64 import SP, Arm64Asm  # noqa: E402
from silicon.evt_kernels import (  # noqa: E402
    emit_gpd_eval_subroutine,
    emit_profile_eval_and_mle,
    emit_scalar_math_helpers,
    emit_sort_and_window_helpers,
    emit_var_es_and_profile_ci,
)
from silicon.macho import emit_macho_arm64  # noqa: E402
from silicon.math_neon import (  # noqa: E402
    emit_exp_2d_subroutine,
    emit_ln_2d_subroutine,
    emit_log1p_2d_subroutine,
)
from silicon.protocol import (  # noqa: E402
    EXIT_BAD_ARGC,
    EXIT_BAD_INPUT,
    EXIT_INSUFFICIENT_EXCEEDANCES,
    EXIT_MMAP_FAIL,
    EXIT_OK,
    EXIT_SOLVER_FAIL,
    INPUT_HDR_BYTES,
    MAX_DECLUSTER_RUN,
    MAX_N_OBS,
    MAX_N_THRESH,
    MIN_N_OBS,
    MIN_ROLL_K_EXC,
    MIN_ROLL_WIN,
    OOS_REC_BYTES,
    OUTPUT_HDR_BYTES,
    THRESH_REC_BYTES,
)
from silicon.runtime_helpers import (  # noqa: E402
    emit_check_not_same_file_subroutine,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_write_file_subroutine,
)


def _emit_check_finite_d(asm: Arm64Asm, d_reg: int, fail_label: str, tmp1: int = 10, tmp2: int = 11) -> None:
    """Branch to fail_label if d_reg is NaN or +/-Inf (IEEE-754 exponent mask 0x7FF0000000000000)."""
    asm.movz(tmp1, 0x7FF0, shift=48)
    asm.fmov_x_d(tmp2, d_reg)
    asm.and_reg(tmp2, tmp2, tmp1)
    asm.cmp(tmp2, tmp1)
    asm.b_cond("eq", fail_label)


def _emit_memcpy_q(asm: Arm64Asm, dst: int, src: int, n_f64: int, tag: str) -> None:
    """Copy n_f64 doubles from [src] to [dst] using NEON 16B pairs + 8B tail. Clobbers x0..x3, v0."""
    asm.mov(0, dst)
    asm.mov(1, src)
    asm.lsr_imm(2, n_f64, 1)
    asm.label(f"_mc_v_{tag}")
    asm.cbz(2, f"_mc_t_{tag}")
    asm.ldr_q_post(0, 1, 16)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(2, 2, 1)
    asm.b(f"_mc_v_{tag}")
    asm.label(f"_mc_t_{tag}")
    asm.movz(3, 1)
    asm.and_reg(2, n_f64, 3)
    asm.cbz(2, f"_mc_d_{tag}")
    asm.ldr_d(0, 1, 0)
    asm.str_d(0, 0, 0)
    asm.label(f"_mc_d_{tag}")


def build_evt_binary(out_path: pathlib.Path | None = None) -> dict:
    asm = Arm64Asm()

    # Constants for _start
    c_zero = asm.add_f64_const("_m_zero", 0.0)
    c_half = asm.add_f64_const("_m_half", 0.5)
    c_one = asm.add_f64_const("_m_one", 1.0)
    c_nhalf = asm.add_f64_const("_m_nhalf", -0.5)
    c_inv_sqrt_2pi = asm.add_f64_const("_m_inv_sqrt_2pi", 0.39894228040143267794)
    c_1e_6 = asm.add_f64_const("_m_1e_6", 1e-6)
    c_nan = asm.add_u64_const("_m_nan", 0x7FF8000000000000)
    c_pinf = asm.add_u64_const("_m_pinf", 0x7FF0000000000000)
    c_ninf = asm.add_u64_const("_m_ninf", 0xFFF0000000000000)
    v_zero = asm.add_f64x2_const("_m_vzero", 0.0)
    in_magic_val = int.from_bytes(b"EVT1\x00\x00\x00\x00", "little")
    out_magic_val = int.from_bytes(b"EVTOUT1\x00", "little")

    # =========================================================================
    # _start: macOS LC_MAIN entry: x0 = argc, x1 = argv
    #
    # Persistent GP register map in _start (NEVER touch x18!):
    #   x19 = input mmap ptr (EvtInputHeader)
    #   x20 = out_buf ptr (EVTOUT1)
    #   x21 = x_ptr (input double x[n_obs])
    #   x22 = y_buf ptr (workspace)
    #   x23 = z_buf ptr (workspace)
    #   x24 = sorted_all / win_sorted workspace ptr
    #   x25 = n_obs
    #   x26 = flags
    #   x27 = out_path ptr (argv[2])
    #   x28 = out_bytes
    #
    # Main stack frame at SP (512 bytes, 16-byte aligned):
    #   [SP+0]       in_path (argv[1])
    #   [SP+8]       n_thresh
    #   [SP+16]      roll_win
    #   [SP+24]      roll_k_exc
    #   [SP+32]      decluster_run
    #   [SP+40]      n_oos
    #   [SP+48]      thresh_q_ptr
    #   [SP+56]      t0 (CNTVCT_EL0)
    #   [SP+64]      n_exc_main
    #   [SP+72]      max_y_main
    #   [SP+80]      me_main
    #   [SP+88]      se_me_main
    #   [SP+96]      p_u_main
    #   [SP+104..151] eval_oracle (6 doubles, 48 B)
    #   [SP+152..207] fit_tmp (7 doubles, 56 B: xi, beta, ll, gn, se_xi, se_beta, cov_xb)
    #   [SP+208..239] rm1_tmp (4 doubles, 32 B: var, se_var, es, se_es)
    #   [SP+240..271] rm2_tmp (4 doubles, 32 B: var, se_var, es, se_es)
    #   [SP+272..287] prof1_pair (2 doubles)
    #   [SP+288..303] prof2_pair (2 doubles)
    #   [SP+304..335] rolling prev_hit[4] (4 x int64)
    #   [SP+336..367] rolling sum_ratio[4] (4 x f64)
    #   [SP+368..399] rolling sum_var[4] (4 x f64)
    #   [SP+400..431] rolling sum_es_fin[4] (4 x f64)
    #   [SP+432..463] rolling n_es_fin[4] (4 x u64)
    #   [SP+464..495] rolling stats: sum_xi, min_xi, max_xi, max_gn
    #   [SP+496..511] scratch (z1, z2 / es_mult1, es_mult2 -> actually let's allocate 560 B!)
    #   [SP+496]     z1
    #   [SP+504]     z2
    #   [SP+512]     es_mult1
    #   [SP+520]     es_mult2
    #   [SP+528]     win_sorted ptr (separate from sorted_all!)
    #   [SP+536..567] vars[4]
    #   [SP+568..599] ess[4]
    #   [SP+600]     t (rolling loop index)
    #   [SP+608]     in_dev (u32 zero-ext from fstat64 on input fd)
    #   [SP+616]     in_ino (u64 from fstat64 on input fd)
    #   [SP+624]     hdr_scratch ptr (1024 B scratch for fixed header packing outside timer)
    # =========================================================================
    asm.label("_start")
    asm.sub_imm(SP, SP, 640)

    # 1. argc must equal 3
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_argc_ok")
    emit_exit(asm, EXIT_BAD_ARGC)

    asm.label("_argc_ok")
    asm.ldr(9, 1, 8)  # argv[1] = in_path
    asm.ldr(27, 1, 16)  # argv[2] = out_path
    asm.str(9, SP, 0)

    # 2. Open input, fstat64 (st_dev, st_ino), lseek >= 128, mmap RO
    asm.mov(0, 9)
    asm.movz(1, INPUT_HDR_BYTES)
    asm.bl("_open_mmap_ro")  # x0=ptr, x1=file_size, x2=in_dev, x3=in_ino
    asm.mov(19, 0)  # x19 = input map ptr
    asm.mov(28, 1)  # temp x28 = file_size
    asm.str(2, SP, 608)  # save in_dev for TOCTOU-safe _write_file
    asm.str(3, SP, 616)  # save in_ino for TOCTOU-safe _write_file

    # 3. Fast early aliasing guard (authoritative fstat64-after-open check also runs in _write_file)
    asm.ldr(0, SP, 0)
    asm.mov(1, 27)
    # x2, x3 already hold in_dev, in_ino!
    asm.bl("_check_not_same_file")

    # 4. Validate header magic, version, flags
    asm.ldr(0, 19, 0)
    asm.mov_imm64(1, in_magic_val)
    asm.cmp(0, 1)
    asm.b_cond("ne", "_err_bad_input")
    asm.ldr_w(0, 19, 8)  # version
    asm.cmp_imm(0, 1)
    asm.b_cond("ne", "_err_bad_input")
    asm.ldr_w(26, 19, 12)  # x26 = flags
    asm.movz(0, 0xF)
    asm.and_reg(1, 26, 0)
    asm.cmp(1, 26)
    asm.b_cond("ne", "_err_bad_input")

    asm.ldr_w(25, 19, 16)  # x25 = n_obs
    asm.ldr_w(2, 19, 20)  # n_thresh
    asm.str(2, SP, 8)
    asm.ldr_w(3, 19, 24)  # roll_win
    asm.str(3, SP, 16)
    asm.ldr_w(4, 19, 28)  # roll_k_exc
    asm.str(4, SP, 24)
    asm.ldr_w(5, 19, 32)  # decluster_run
    asm.str(5, SP, 32)

    # Check FLAG_MATH_SELFTEST (bit 3)
    asm.tbnz(26, 3, "_mode_math_selftest")

    # ---- Normal EVT mode header & payload validation ----
    asm.cmp_imm(25, MIN_N_OBS)
    asm.b_cond("lo", "_err_bad_input")
    asm.mov_imm64(0, MAX_N_OBS)
    asm.cmp(25, 0)
    asm.b_cond("hi", "_err_bad_input")
    asm.cmp_imm(2, MAX_N_THRESH)
    asm.b_cond("hi", "_err_bad_input")

    # Expected file size == 128 + (n_thresh + n_obs) * 8 (overflow-safe)
    asm.add(0, 2, 25)
    asm.lsl_imm(0, 0, 3)
    asm.add_imm(0, 0, INPUT_HDR_BYTES)
    asm.cmp(28, 0)
    asm.b_cond("ne", "_err_bad_input")

    # Rolling flag bounds
    asm.tbz(26, 0, "_chk_decl_flag")
    asm.cmp_imm(3, MIN_ROLL_WIN)
    asm.b_cond("lo", "_err_bad_input")
    asm.cmp(3, 25)
    asm.b_cond("hs", "_err_bad_input")
    asm.cmp_imm(4, MIN_ROLL_K_EXC)
    asm.b_cond("lo", "_err_bad_input")
    asm.cmp(4, 3)
    asm.b_cond("hs", "_err_bad_input")

    asm.label("_chk_decl_flag")
    asm.tbz(26, 1, "_chk_hdr_fp")
    asm.cmp_imm(5, 1)
    asm.b_cond("lo", "_err_bad_input")
    asm.cmp_imm(5, MAX_DECLUSTER_RUN)
    asm.b_cond("hi", "_err_bad_input")

    asm.label("_chk_hdr_fp")
    # Validate u_main, alpha1, alpha2, eval_xi, eval_beta all finite + ranges
    for off in (40, 48, 56, 64, 72):
        asm.ldr_d(0, 19, off)
        _emit_check_finite_d(asm, 0, "_err_bad_input")
    asm.ldr_d_lit(1, c_half)
    asm.ldr_d_lit(2, c_one)
    asm.ldr_d(0, 19, 48)  # alpha1
    asm.fcmp_d(0, 1)
    asm.b_cond("ls", "_err_bad_input")
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_err_bad_input")
    asm.ldr_d(0, 19, 56)  # alpha2
    asm.fcmp_d(0, 1)
    asm.b_cond("ls", "_err_bad_input")
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_err_bad_input")
    asm.ldr_d(0, 19, 72)  # eval_beta > 0
    asm.fcmp_d_zero(0)
    asm.b_cond("ls", "_err_bad_input")

    # Pointers to thresh_q and x
    asm.add_imm(6, 19, INPUT_HDR_BYTES)
    asm.str(6, SP, 48)  # thresh_q_ptr
    asm.ldr(7, SP, 8)  # n_thresh
    asm.add(21, 6, 7, shift_lsl=3)  # x21 = x_ptr

    # Validate all thresh_q[k] finite and in (0, 1)
    asm.mov(8, 6)
    asm.mov(9, 7)
    asm.ldr_d_lit(2, c_one)
    asm.label("_chk_tq_loop")
    asm.cbz(9, "_chk_x_start")
    asm.ldr_d_post(0, 8, 8)
    _emit_check_finite_d(asm, 0, "_err_bad_input")
    asm.fcmp_d_zero(0)
    asm.b_cond("ls", "_err_bad_input")
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_err_bad_input")
    asm.sub_imm(9, 9, 1)
    asm.b("_chk_tq_loop")

    # Validate all x[i] finite (rejects NaN and +/-Inf)
    asm.label("_chk_x_start")
    asm.mov(8, 21)
    asm.mov(9, 25)
    asm.movz(10, 0x7FF0, shift=48)
    asm.label("_chk_x_loop")
    asm.cbz(9, "_alloc_buffers")
    asm.ldr_post(11, 8, 8)
    asm.and_reg(11, 11, 10)
    asm.cmp(11, 10)
    asm.b_cond("eq", "_err_bad_input")
    asm.sub_imm(9, 9, 1)
    asm.b("_chk_x_loop")

    # ---- Allocate output buffer + workspace via SYS_mmap (outside timer!) ----
    asm.label("_alloc_buffers")
    asm.movz(0, 0)
    asm.tbz(26, 0, "_no_oos_sz")
    asm.ldr(1, SP, 16)  # roll_win
    asm.sub(0, 25, 1)  # n_oos = n_obs - roll_win
    asm.label("_no_oos_sz")
    asm.str(0, SP, 40)  # n_oos

    # out_bytes = 1024 + n_thresh * 112 + n_oos * 64
    asm.ldr(1, SP, 8)  # n_thresh
    asm.movz(2, THRESH_REC_BYTES)
    asm.mul(1, 1, 2)
    asm.movz(3, OOS_REC_BYTES)
    asm.mul(2, 0, 3)
    asm.add(1, 1, 2)
    asm.add_imm(28, 1, OUTPUT_HDR_BYTES)  # x28 = out_bytes
    emit_mmap_anon(asm, 28, 20, EXIT_MMAP_FAIL)  # x20 = out_buf

    # Single anonymous mmap for workspace: 4 * n_obs * 8 + 1024 bytes (y_buf, z_buf, sorted_all, win_sorted, hdr_scratch)
    asm.lsl_imm(1, 25, 5)  # 32 * n_obs bytes
    asm.add_imm(1, 1, OUTPUT_HDR_BYTES)  # + 1024 B for hdr_scratch
    emit_mmap_anon(asm, 1, 22, EXIT_MMAP_FAIL)  # x22 = y_buf
    asm.lsl_imm(1, 25, 3)  # n_obs * 8 bytes
    asm.add(23, 22, 1)  # x23 = z_buf
    asm.add(24, 23, 1)  # x24 = sorted_all
    asm.add(2, 24, 1)  # win_sorted
    asm.str(2, SP, 528)
    asm.add(3, 2, 1)  # hdr_scratch (1024 B zeroed)
    asm.str(3, SP, 624)

    # ======================== START COMPUTE TIMER ========================
    asm.isb()
    asm.mrs_cntvct(0)
    asm.str(0, SP, 56)  # t0

    # ---- Step 1: Static full-sample POT fit at u_main ----
    asm.ldr_d(8, 19, 40)  # d8 = u_main
    asm.ldr_d_lit(9, c_zero)  # sum_y
    asm.ldr_d_lit(10, c_zero)  # max_y
    asm.movz(11, 0)  # n_exc_main
    asm.mov(12, 21)  # cur x ptr
    asm.mov(13, 25)  # rem
    asm.mov(14, 22)  # dst y_buf

    asm.label("_s1_scan")
    asm.cbz(13, "_s1_scan_done")
    asm.ldr_d_post(0, 12, 8)
    asm.fcmp_d(0, 8)
    asm.b_cond("ls", "_s1_scan_next")
    asm.fsub_d(1, 0, 8)  # exc
    asm.str_d_post(1, 14, 8)
    asm.add_imm(11, 11, 1)
    asm.fadd_d(9, 9, 1)
    asm.fmax_d(10, 10, 1)
    asm.label("_s1_scan_next")
    asm.sub_imm(13, 13, 1)
    asm.b("_s1_scan")

    asm.label("_s1_scan_done")
    asm.cmp_imm(11, 5)
    asm.b_cond("lo", "_err_insuff_exc")
    asm.fcmp_d_zero(10)
    asm.b_cond("ls", "_err_insuff_exc")
    asm.str(11, SP, 64)  # n_exc_main
    asm.str_d(10, SP, 72)  # max_y_main

    # me_main = sum_y / n_exc_main
    asm.ucvtf_d_x(0, 11)
    asm.fdiv_d(11, 9, 0)  # d11 = me_main
    asm.str_d(11, SP, 80)

    # Overflow-safe se_me_main = sqrt(sum(((y - me)/max_y)^2) / (n*(n-1))) * max_y
    asm.ldr_d_lit(12, c_zero)
    asm.ldr_d_lit(0, c_one)
    asm.ldr_d(1, SP, 72)  # max_y_main
    asm.fdiv_d(13, 0, 1)  # d13 = inv_M
    asm.fmul_d(14, 11, 13)  # d14 = me_s = me_main * inv_M
    asm.mov(13, 22)
    asm.ldr(14, SP, 64)
    asm.label("_s1_ss_loop")
    asm.cbz(14, "_s1_ss_done")
    asm.ldr_d_post(0, 13, 8)
    asm.fmul_d(0, 0, 13)
    asm.fsub_d(0, 0, 14)
    asm.fmadd_d(12, 0, 0, 12)
    asm.sub_imm(14, 14, 1)
    asm.b("_s1_ss_loop")
    asm.label("_s1_ss_done")
    asm.ldr(0, SP, 64)
    asm.sub_imm(1, 0, 1)
    asm.mul(0, 0, 1)
    asm.ucvtf_d_x(1, 0)
    asm.fdiv_d(12, 12, 1)
    asm.fsqrt_d(12, 12)
    asm.ldr_d(1, SP, 72)  # max_y_main
    asm.fmul_d(12, 12, 1)
    asm.str_d(12, SP, 88)  # se_me_main

    # p_u_main = n_exc_main / n_obs
    asm.ldr(0, SP, 64)
    asm.ucvtf_d_x(0, 0)
    asm.ucvtf_d_x(1, 25)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, SP, 96)  # p_u_main

    # Fixed-(eval_xi, eval_beta) oracle evaluation -> [SP+104..151]
    asm.mov(0, 22)
    asm.ldr(1, SP, 64)
    asm.ldr_d(0, 19, 64)  # eval_xi
    asm.ldr_d(1, 19, 72)  # eval_beta
    asm.add_imm(2, SP, 104)
    asm.bl("_gpd_eval_ll_grad_hess")

    # Main GPD MLE -> [SP+152..207]
    asm.mov(0, 22)
    asm.mov(1, 23)
    asm.ldr(2, SP, 64)
    asm.ldr_d(0, SP, 72)  # max_y
    asm.ldr_d(1, SP, 80)  # me_main
    asm.add_imm(3, SP, 152)
    asm.bl("_gpd_fit_mle")

    # Verify finite xi, beta > 0, finite ll, and converged grad_norm <= 1e-6 (exit 12 on failure!)
    asm.ldr_d(0, SP, 152)  # xi
    _emit_check_finite_d(asm, 0, "_err_solver_fail")
    asm.ldr_d(1, SP, 160)  # beta
    _emit_check_finite_d(asm, 1, "_err_solver_fail")
    asm.fcmp_d_zero(1)
    asm.b_cond("ls", "_err_solver_fail")
    asm.ldr_d(2, SP, 168)  # ll
    _emit_check_finite_d(asm, 2, "_err_solver_fail")
    asm.ldr_d(3, SP, 176)  # grad_norm
    _emit_check_finite_d(asm, 3, "_err_solver_fail")
    asm.ldr_d_lit(4, c_1e_6)
    asm.fcmp_d(3, 4)
    asm.b_cond("hi", "_err_solver_fail")

    # VaR/ES + Delta SEs at alpha1 -> [SP+208..239] and alpha2 -> [SP+240..271]
    asm.add_imm(0, SP, 152)
    asm.mov(1, 25)
    asm.add_imm(2, SP, 208)
    asm.ldr_d(0, 19, 40)  # u_main
    asm.ldr_d(1, SP, 96)  # p_u_main
    asm.ldr_d(2, 19, 48)  # alpha1
    asm.bl("_compute_var_es_ci")

    asm.add_imm(0, SP, 152)
    asm.mov(1, 25)
    asm.add_imm(2, SP, 240)
    asm.ldr_d(0, 19, 40)
    asm.ldr_d(1, SP, 96)
    asm.ldr_d(2, 19, 56)  # alpha2
    asm.bl("_compute_var_es_ci")

    # Profile-Likelihood 95% CIs (if FLAG_PROFILE_CI)
    asm.ldr_d_lit(0, c_nan)
    asm.str_d(0, SP, 272)
    asm.str_d(0, SP, 280)
    asm.str_d(0, SP, 288)
    asm.str_d(0, SP, 296)
    asm.tbz(26, 2, "_s1_write_out")

    asm.mov(0, 22)
    asm.ldr(1, SP, 64)
    asm.add_imm(2, SP, 152)
    asm.add_imm(3, SP, 272)
    asm.ldr_d(0, SP, 72)  # max_y
    asm.ldr_d(1, 19, 40)  # u_main
    asm.ldr_d(2, SP, 96)  # p_u_main
    asm.ldr_d(3, 19, 48)  # alpha1
    asm.ldr_d(4, SP, 208)  # var1
    asm.ldr_d(5, SP, 216)  # se_var1
    asm.bl("_compute_profile_ci_var")

    asm.mov(0, 22)
    asm.ldr(1, SP, 64)
    asm.add_imm(2, SP, 152)
    asm.add_imm(3, SP, 288)
    asm.ldr_d(0, SP, 72)
    asm.ldr_d(1, 19, 40)
    asm.ldr_d(2, SP, 96)
    asm.ldr_d(3, 19, 56)  # alpha2
    asm.ldr_d(4, SP, 240)  # var2
    asm.ldr_d(5, SP, 248)  # se_var2
    asm.bl("_compute_profile_ci_var")

    # Store Step 1 results into hdr_scratch [64..303] (copied to out_buf after timer stops!)
    asm.label("_s1_write_out")
    asm.ldr(9, SP, 624)  # hdr_scratch
    for i in range(6):
        asm.ldr_d(0, SP, 104 + i * 8)
        asm.str_d(0, 9, 64 + i * 8)

    asm.ldr_d(0, SP, 96)
    asm.str_d(0, 9, 112)  # p_u
    asm.ldr_d(0, SP, 80)
    asm.str_d(0, 9, 120)  # me
    asm.ldr_d(0, SP, 88)
    asm.str_d(0, 9, 128)  # se_me
    asm.ldr_d(0, SP, 152)  # xi
    asm.ldr_d(1, SP, 160)  # beta
    asm.ldr_d(2, 19, 40)  # u_main
    asm.str_d(0, 9, 136)
    asm.str_d(1, 9, 144)
    asm.fmsub_d(3, 0, 2, 1)  # beta - xi*u_main
    asm.str_d(3, 9, 152)
    for idx, off in enumerate((168, 176, 184, 192, 200)):  # ll, gn, se_xi, se_beta, cov_xb
        asm.ldr_d(0, SP, off)
        asm.str_d(0, 9, 160 + idx * 8)
    for i in range(4):
        asm.ldr_d(0, SP, 208 + i * 8)
        asm.str_d(0, 9, 200 + i * 8)
        asm.ldr_d(0, SP, 240 + i * 8)
        asm.str_d(0, 9, 232 + i * 8)
    for i in range(4):
        asm.ldr_d(0, SP, 272 + i * 8)
        asm.str_d(0, 9, 264 + i * 8)
    asm.ldr_d(0, SP, 72)
    asm.str_d(0, 9, 296)  # max_y

    # ---- Step 2: Runs Declustering at u_main (if FLAG_DECLUSTER) ----
    asm.ldr_d_lit(0, c_nan)
    for i in range(12):
        asm.str_d(0, 9, 304 + i * 8)
    asm.tbz(26, 1, "_step3_thresh")

    asm.ldr_d(8, 19, 40)  # u_main
    asm.ldr(9, SP, 32)  # decluster_run
    asm.movz(10, 0)  # n_cl
    asm.movz(11, 0)  # in_cl
    asm.movz(12, 0)  # gap
    asm.ldr_d_lit(10, c_zero)  # cl_max
    asm.ldr_d_lit(11, c_zero)  # cl_sum
    asm.ldr_d_lit(12, c_zero)  # cl_max_all
    asm.mov(13, 21)  # cur x
    asm.mov(14, 25)  # rem
    asm.mov(15, 22)  # dst y_buf

    asm.label("_s2_loop")
    asm.cbz(14, "_s2_end_loop")
    asm.ldr_d_post(0, 13, 8)
    asm.fcmp_d(0, 8)
    asm.b_cond("ls", "_s2_not_exc")
    asm.fsub_d(1, 0, 8)
    asm.cbnz(11, "_s2_in_cl")
    asm.movz(11, 1)
    asm.fmov_d(10, 1)
    asm.movz(12, 0)
    asm.b("_s2_next")
    asm.label("_s2_in_cl")
    asm.fmax_d(10, 10, 1)
    asm.movz(12, 0)
    asm.b("_s2_next")

    asm.label("_s2_not_exc")
    asm.cbz(11, "_s2_next")
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 9)
    asm.b_cond("lo", "_s2_next")
    asm.str_d_post(10, 15, 8)
    asm.add_imm(10, 10, 1)
    asm.fadd_d(11, 11, 10)
    asm.fmax_d(12, 12, 10)
    asm.movz(11, 0)
    asm.movz(12, 0)

    asm.label("_s2_next")
    asm.sub_imm(14, 14, 1)
    asm.b("_s2_loop")

    asm.label("_s2_end_loop")
    asm.cbz(11, "_s2_fit")
    asm.str_d_post(10, 15, 8)
    asm.add_imm(10, 10, 1)
    asm.fadd_d(11, 11, 10)
    asm.fmax_d(12, 12, 10)

    asm.label("_s2_fit")
    # Store n_cl, extremal_index, decl_pu into hdr_scratch
    asm.ldr(9, SP, 624)
    asm.ucvtf_d_x(0, 10)  # (double)n_cl
    asm.str_d(0, 9, 304)
    asm.ldr(1, SP, 64)  # n_exc_main
    asm.ucvtf_d_x(1, 1)
    asm.fdiv_d(1, 0, 1)
    asm.str_d(1, 9, 312)  # extremal_index
    asm.ucvtf_d_x(2, 25)  # n_obs
    asm.fdiv_d(2, 0, 2)  # decl_pu
    asm.str_d(2, 9, 392)
    asm.str_d(2, SP, 536)  # save decl_pu

    asm.cmp_imm(10, 5)
    asm.b_cond("lo", "_step3_thresh")
    asm.fcmp_d_zero(12)
    asm.b_cond("ls", "_step3_thresh")

    asm.fdiv_d(1, 11, 0)  # cl_mean
    asm.fmov_d(0, 12)  # cl_max_all
    asm.mov(2, 10)  # n_cl
    asm.mov(0, 22)
    asm.mov(1, 23)
    asm.add_imm(3, SP, 152)
    asm.bl("_gpd_fit_mle")

    # Reject unconverged declustered fit (leave NaN)
    asm.ldr_d(0, SP, 168)  # ll
    _emit_check_finite_d(asm, 0, "_step3_thresh")
    asm.ldr_d(1, SP, 176)  # grad_norm
    _emit_check_finite_d(asm, 1, "_step3_thresh")
    asm.ldr_d_lit(2, c_1e_6)
    asm.fcmp_d(1, 2)
    asm.b_cond("hi", "_step3_thresh")

    asm.add_imm(0, SP, 152)
    asm.mov(1, 25)
    asm.add_imm(2, SP, 208)
    asm.ldr_d(0, 19, 40)
    asm.ldr_d(1, SP, 536)
    asm.ldr_d(2, 19, 48)
    asm.bl("_compute_var_es_ci")

    asm.add_imm(0, SP, 152)
    asm.mov(1, 25)
    asm.add_imm(2, SP, 240)
    asm.ldr_d(0, 19, 40)
    asm.ldr_d(1, SP, 536)
    asm.ldr_d(2, 19, 56)
    asm.bl("_compute_var_es_ci")

    asm.ldr(9, SP, 624)
    asm.ldr_d(0, SP, 152)
    asm.str_d(0, 9, 320)  # decl_xi
    asm.ldr_d(0, SP, 160)
    asm.str_d(0, 9, 328)  # decl_beta
    asm.ldr_d(0, SP, 168)
    asm.str_d(0, 9, 336)  # decl_ll
    asm.ldr_d(0, SP, 184)
    asm.str_d(0, 9, 344)  # decl_se_xi
    asm.ldr_d(0, SP, 192)
    asm.str_d(0, 9, 352)  # decl_se_beta
    asm.ldr_d(0, SP, 208)
    asm.str_d(0, 9, 360)  # decl_var1
    asm.ldr_d(0, SP, 224)
    asm.str_d(0, 9, 368)  # decl_es1
    asm.ldr_d(0, SP, 240)
    asm.str_d(0, 9, 376)  # decl_var2
    asm.ldr_d(0, SP, 256)
    asm.str_d(0, 9, 384)  # decl_es2

    # ---- Step 3: Multi-Threshold Stability & Mean-Excess Sweep ----
    asm.label("_step3_thresh")
    asm.ldr(0, SP, 8)  # n_thresh
    asm.cbz(0, "_step4_rolling")

    # Copy x -> sorted_all (x24) and heapsort
    _emit_memcpy_q(asm, 24, 21, 25, "s3")
    asm.mov(0, 24)
    asm.mov(1, 25)
    asm.bl("_heapsort_f64")

    # Loop k = 0 .. n_thresh - 1 (store k at [SP+536], rec_ptr at [SP+544])
    asm.movz(0, 0)
    asm.str(0, SP, 536)
    asm.add_imm(0, 20, OUTPUT_HDR_BYTES)
    asm.str(0, SP, 544)

    asm.label("_s3_loop")
    asm.ldr(9, SP, 536)  # k
    asm.ldr(10, SP, 8)  # n_thresh
    asm.cmp(9, 10)
    asm.b_cond("hs", "_step4_rolling")

    asm.ldr(11, SP, 48)  # thresh_q_ptr
    asm.ldr_d_reg_lsl3(0, 11, 9)  # q_k
    asm.sub_imm(12, 25, 1)  # n_obs - 1
    asm.ucvtf_d_x(1, 12)
    asm.fmul_d(0, 0, 1)
    asm.fcvtms_x_d(12, 0)  # idx = floor(q_k * (n_obs - 1))
    asm.cmp(12, 25)
    asm.b_cond("lo", "_s3_idx_ok")
    asm.sub_imm(12, 25, 1)
    asm.label("_s3_idx_ok")
    asm.ldr_d_reg_lsl3(8, 24, 12)  # d8 = u_k

    # Advance s_idx = idx + 1 past ties (<= u_k)
    asm.add_imm(13, 12, 1)
    asm.label("_s3_skip_ties")
    asm.cmp(13, 25)
    asm.b_cond("hs", "_s3_ties_done")
    asm.ldr_d_reg_lsl3(0, 24, 13)
    asm.fcmp_d(0, 8)
    asm.b_cond("gt", "_s3_ties_done")
    asm.add_imm(13, 13, 1)
    asm.b("_s3_skip_ties")

    asm.label("_s3_ties_done")
    asm.sub(14, 25, 13)  # x14 = n_exc_k
    asm.ldr(15, SP, 544)  # rec_ptr
    asm.str_d(8, 15, 0)  # rec[0] = u_k
    asm.ucvtf_d_x(0, 14)
    asm.str_d(0, 15, 8)  # rec[1] = n_exc_k

    asm.cmp_imm(14, 5)
    asm.b_cond("lo", "_s3_rec_nan")
    asm.sub_imm(1, 25, 1)
    asm.ldr_d_reg_lsl3(9, 24, 1)
    asm.fsub_d(9, 9, 8)  # d9 = max_yk
    asm.fcmp_d_zero(9)
    asm.b_cond("ls", "_s3_rec_nan")

    # Vectorized NEON exceedance extraction: y_buf[j] = sorted_all[s_idx + j] - u_k & sum_k
    asm.add(0, 24, 13, shift_lsl=3)  # src
    asm.mov(1, 22)  # dst y_buf
    asm.dup_2d_elem0(2, 8)  # v2 = u_k.2d
    asm.ldr_q_lit(3, v_zero)  # vsum
    asm.lsr_imm(2, 14, 1)
    asm.label("_s3_ext_vec")
    asm.cbz(2, "_s3_ext_tail")
    asm.ldr_q_post(0, 0, 16)
    asm.fsub_2d(0, 0, 2)
    asm.str_q_post(0, 1, 16)
    asm.fadd_2d(3, 3, 0)
    asm.sub_imm(2, 2, 1)
    asm.b("_s3_ext_vec")
    asm.label("_s3_ext_tail")
    asm.faddp_d(3, 3)  # sum_k
    asm.movz(3, 1)
    asm.and_reg(2, 14, 3)
    asm.cbz(2, "_s3_ext_done")
    asm.ldr_d(0, 0, 0)
    asm.fsub_d(0, 0, 8)
    asm.str_d(0, 1, 0)
    asm.fadd_d(3, 3, 0)

    asm.label("_s3_ext_done")
    asm.ucvtf_d_x(0, 14)
    asm.fdiv_d(10, 3, 0)  # d10 = me_k
    # Overflow-safe se_me_k scaled by inv_Mk = 1 / max_yk
    asm.ldr_d_lit(11, c_zero)
    asm.ldr_d_lit(0, c_one)
    asm.fdiv_d(12, 0, 9)  # d12 = inv_Mk
    asm.fmul_d(13, 10, 12)  # d13 = me_k * inv_Mk
    asm.mov(0, 22)
    asm.mov(1, 14)
    asm.label("_s3_ss_loop")
    asm.cbz(1, "_s3_ss_done")
    asm.ldr_d_post(2, 0, 8)
    asm.fmul_d(2, 2, 12)
    asm.fsub_d(2, 2, 13)
    asm.fmadd_d(11, 2, 2, 11)
    asm.sub_imm(1, 1, 1)
    asm.b("_s3_ss_loop")
    asm.label("_s3_ss_done")
    asm.sub_imm(0, 14, 1)
    asm.mul(0, 0, 14)
    asm.ucvtf_d_x(1, 0)
    asm.fdiv_d(11, 11, 1)
    asm.fsqrt_d(11, 11)
    asm.fmul_d(11, 11, 9)  # d11 = se_me_k
    asm.str_d(10, 15, 16)  # rec[2] = me_k
    asm.str_d(11, 15, 24)  # rec[3] = se_me_k

    # Save u_k, p_uk on stack [SP+552], [SP+560]
    asm.str_d(8, SP, 552)
    asm.ucvtf_d_x(0, 14)
    asm.ucvtf_d_x(1, 25)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, SP, 560)  # p_uk

    # Fit GPD MLE -> [SP+152..207]
    asm.mov(0, 22)
    asm.mov(1, 23)
    asm.mov(2, 14)
    asm.fmov_d(0, 9)  # max_yk
    asm.fmov_d(1, 10)  # me_k
    asm.add_imm(3, SP, 152)
    asm.bl("_gpd_fit_mle")

    # Guard threshold fit convergence: emit NaN for fit/risk fields if unconverged
    asm.ldr(15, SP, 544)
    asm.ldr_d(0, SP, 168)  # ll
    _emit_check_finite_d(asm, 0, "_s3_fit_nan")
    asm.ldr_d(1, SP, 176)  # grad_norm
    _emit_check_finite_d(asm, 1, "_s3_fit_nan")
    asm.ldr_d_lit(2, c_1e_6)
    asm.fcmp_d(1, 2)
    asm.b_cond("hi", "_s3_fit_nan")

    asm.add_imm(0, SP, 152)
    asm.mov(1, 25)
    asm.add_imm(2, SP, 208)
    asm.ldr_d(0, SP, 552)
    asm.ldr_d(1, SP, 560)
    asm.ldr_d(2, 19, 48)  # alpha1
    asm.bl("_compute_var_es_ci")

    asm.add_imm(0, SP, 152)
    asm.mov(1, 25)
    asm.add_imm(2, SP, 240)
    asm.ldr_d(0, SP, 552)
    asm.ldr_d(1, SP, 560)
    asm.ldr_d(2, 19, 56)  # alpha2
    asm.bl("_compute_var_es_ci")

    asm.ldr(15, SP, 544)  # rec_ptr
    asm.ldr_d(0, SP, 152)  # xi
    asm.ldr_d(1, SP, 184)  # se_xi
    asm.ldr_d(2, SP, 160)  # beta
    asm.ldr_d(3, SP, 192)  # se_beta
    asm.ldr_d(4, SP, 200)  # cov_xb
    asm.ldr_d(5, SP, 552)  # u_k
    asm.str_d(0, 15, 32)  # rec[4] = xi
    asm.str_d(1, 15, 40)  # rec[5] = se_xi
    asm.str_d(2, 15, 48)  # rec[6] = beta
    asm.str_d(3, 15, 56)  # rec[7] = se_beta
    asm.fmsub_d(6, 0, 5, 2)  # bstar = beta - xi*u_k
    asm.str_d(6, 15, 64)  # rec[8] = bstar

    # se_bstar = sqrt(se_beta^2 - 2*u_k*cov_xb + u_k^2 * se_xi^2)
    asm.movz(10, 0x7FF0, shift=48)
    for r in (1, 3, 4):
        asm.fmov_x_d(11, r)
        asm.and_reg(11, 11, 10)
        asm.cmp(11, 10)
        asm.b_cond("eq", "_s3_bstar_nan")
    asm.fmul_d(6, 3, 3)  # se_beta^2
    asm.fmul_d(7, 5, 4)
    asm.fadd_d(7, 7, 7)  # 2*u_k*cov_xb
    asm.fsub_d(6, 6, 7)
    asm.fmul_d(7, 5, 1)  # u_k * se_xi
    asm.fmadd_d(6, 7, 7, 6)
    asm.fcmp_d_zero(6)
    asm.b_cond("mi", "_s3_bstar_nan")
    asm.fsqrt_d(6, 6)
    asm.str_d(6, 15, 72)
    asm.b("_s3_store_var")
    asm.label("_s3_bstar_nan")
    asm.ldr_d_lit(6, c_nan)
    asm.str_d(6, 15, 72)

    asm.label("_s3_store_var")
    asm.ldr_d(0, SP, 208)
    asm.str_d(0, 15, 80)  # var1
    asm.ldr_d(0, SP, 224)
    asm.str_d(0, 15, 88)  # es1
    asm.ldr_d(0, SP, 240)
    asm.str_d(0, 15, 96)  # var2
    asm.ldr_d(0, SP, 256)
    asm.str_d(0, 15, 104)  # es2
    asm.b("_s3_next")

    asm.label("_s3_fit_nan")
    asm.ldr_d_lit(0, c_nan)
    for idx in range(4, 14):
        asm.str_d(0, 15, idx * 8)
    asm.b("_s3_next")

    asm.label("_s3_rec_nan")
    asm.ldr_d_lit(0, c_nan)
    for idx in range(2, 14):
        asm.str_d(0, 15, idx * 8)

    asm.label("_s3_next")
    asm.ldr(9, SP, 536)
    asm.add_imm(9, 9, 1)
    asm.str(9, SP, 536)
    asm.ldr(15, SP, 544)
    asm.add_imm(15, 15, THRESH_REC_BYTES)
    asm.str(15, SP, 544)
    asm.b("_s3_loop")

    # ---- Step 4: Rolling Out-of-Sample Daily Tail-Risk Backtest (FLAG_ROLLING) ----
    asm.label("_step4_rolling")
    asm.tbz(26, 0, "_stop_timer")

    # Copy initial window x[0..W-1] -> win_sorted ([SP+528]) and heapsort
    asm.ldr(10, SP, 528)  # win_sorted
    asm.ldr(11, SP, 16)  # W
    _emit_memcpy_q(asm, 10, 21, 11, "s4")
    asm.ldr(0, SP, 528)
    asm.ldr(1, SP, 16)
    asm.bl("_heapsort_f64")

    # Precompute Gaussian z1, z2, es_mult1, es_mult2
    asm.ldr_d(0, 19, 48)  # alpha1
    asm.bl("_norm_ppf")
    asm.str_d(0, SP, 496)  # z1
    asm.fmul_d(0, 0, 0)
    asm.ldr_d_lit(1, c_nhalf)
    asm.fmul_d(0, 0, 1)
    asm.bl("_exp_d")
    asm.ldr_d_lit(1, c_inv_sqrt_2pi)
    asm.fmul_d(0, 0, 1)
    asm.ldr_d_lit(1, c_one)
    asm.ldr_d(2, 19, 48)
    asm.fsub_d(1, 1, 2)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, SP, 512)  # es_mult1

    asm.ldr_d(0, 19, 56)  # alpha2
    asm.bl("_norm_ppf")
    asm.str_d(0, SP, 504)  # z2
    asm.fmul_d(0, 0, 0)
    asm.ldr_d_lit(1, c_nhalf)
    asm.fmul_d(0, 0, 1)
    asm.bl("_exp_d")
    asm.ldr_d_lit(1, c_inv_sqrt_2pi)
    asm.fmul_d(0, 0, 1)
    asm.ldr_d_lit(1, c_one)
    asm.ldr_d(2, 19, 56)
    asm.fsub_d(1, 1, 2)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, SP, 520)  # es_mult2

    # Initialize rolling accumulators on stack
    asm.movn(0, 0)  # -1
    for i in range(4):
        asm.str(0, SP, 304 + i * 8)  # prev_hit[i] = -1
    asm.movz(0, 0)
    for off in range(336, 464, 8):
        asm.str(0, SP, off)
    asm.ldr_d_lit(0, c_zero)
    asm.str_d(0, SP, 464)  # sum_xi
    asm.str_d(0, SP, 488)  # max_gn
    asm.ldr_d_lit(0, c_pinf)
    asm.str_d(0, SP, 472)  # min_xi = +Inf
    asm.ldr_d_lit(0, c_ninf)
    asm.str_d(0, SP, 480)  # max_xi = -Inf

    # Store oos_out_ptr in x24 (sorted_all no longer needed!), rolling day index t at [SP+600]
    asm.ldr(0, SP, 8)  # n_thresh
    asm.movz(1, THRESH_REC_BYTES)
    asm.mul(0, 0, 1)
    asm.add_imm(0, 0, OUTPUT_HDR_BYTES)
    asm.add(24, 20, 0)  # x24 = cur oos_out_ptr
    asm.movz(0, 0)
    asm.str(0, SP, 600)  # t = 0

    asm.label("_s4_loop")
    asm.ldr(9, SP, 600)  # t
    asm.ldr(10, SP, 40)  # n_oos
    asm.cmp(9, 10)
    asm.b_cond("hs", "_s4_finalize")

    # 4a. Trailing-window threshold & NEON exceedance extraction
    asm.ldr(11, SP, 528)  # win_sorted
    asm.ldr(12, SP, 16)  # W
    asm.ldr(13, SP, 24)  # k_exc
    asm.sub(14, 12, 13)  # W - k_exc
    asm.sub_imm(15, 14, 1)  # W - 1 - k_exc
    asm.ldr_d_reg_lsl3(8, 11, 15)  # d8 = u_t

    # Skip ties <= u_t
    asm.label("_s4_ties")
    asm.cmp(14, 12)
    asm.b_cond("hs", "_s4_ties_done")
    asm.ldr_d_reg_lsl3(0, 11, 14)
    asm.fcmp_d(0, 8)
    asm.b_cond("gt", "_s4_ties_done")
    asm.add_imm(14, 14, 1)
    asm.b("_s4_ties")

    asm.label("_s4_ties_done")
    asm.sub(15, 12, 14)  # x15 = n_exc_t
    asm.add(0, 11, 14, shift_lsl=3)  # src = &win_sorted[s_idx]
    asm.mov(1, 22)  # dst = y_buf
    asm.dup_2d_elem0(2, 8)  # u_t.2d
    asm.ldr_q_lit(3, v_zero)  # vsum
    asm.lsr_imm(2, 15, 1)
    asm.label("_s4_ext_vec")
    asm.cbz(2, "_s4_ext_tail")
    asm.ldr_q_post(0, 0, 16)
    asm.fsub_2d(0, 0, 2)
    asm.str_q_post(0, 1, 16)
    asm.fadd_2d(3, 3, 0)
    asm.sub_imm(2, 2, 1)
    asm.b("_s4_ext_vec")
    asm.label("_s4_ext_tail")
    asm.faddp_d(3, 3)  # sum_yt
    asm.movz(3, 1)
    asm.and_reg(2, 15, 3)
    asm.cbz(2, "_s4_ext_done")
    asm.ldr_d(0, 0, 0)
    asm.fsub_d(0, 0, 8)
    asm.str_d(0, 1, 0)
    asm.fadd_d(3, 3, 0)

    asm.label("_s4_ext_done")
    # Save u_t in d8; check n_exc_t >= 5 and max_yt > 0
    asm.cmp_imm(15, 5)
    asm.b_cond("lo", "_s4_fallback")
    asm.sub_imm(0, 15, 1)
    asm.ldr_d_reg_lsl3(9, 22, 0)  # max_yt = y_buf[n_exc_t - 1]
    asm.fcmp_d_zero(9)
    asm.b_cond("ls", "_s4_fallback")

    # Fit GPD MLE -> [SP+152..207]
    asm.ucvtf_d_x(1, 15)
    asm.fdiv_d(1, 3, 1)  # y_mean
    asm.fmov_d(0, 9)  # max_yt
    asm.mov(2, 15)  # n_exc_t
    asm.mov(0, 22)
    asm.mov(1, 23)
    asm.add_imm(3, SP, 152)
    asm.str(15, SP, 536)  # temp save n_exc_t
    asm.str_d(8, SP, 544)  # temp save u_t
    asm.bl("_gpd_fit_mle")

    # Verify rolling fit converged; emit NaN VaR/ES if non-converged (never silent stalled fit)
    asm.ldr_d(0, SP, 168)  # ll
    _emit_check_finite_d(asm, 0, "_s4_fit_unconv")
    asm.ldr_d(1, SP, 176)  # grad_norm
    _emit_check_finite_d(asm, 1, "_s4_fit_unconv")
    asm.ldr_d_lit(2, c_1e_6)
    asm.fcmp_d(1, 2)
    asm.b_cond("hi", "_s4_fit_unconv")

    # p_ut = n_exc_t / W
    asm.ldr(0, SP, 536)
    asm.ldr(1, SP, 16)
    asm.ucvtf_d_x(0, 0)
    asm.ucvtf_d_x(1, 1)
    asm.fdiv_d(9, 0, 1)  # d9 = p_ut

    asm.add_imm(0, SP, 152)
    asm.ldr(1, SP, 16)  # W
    asm.add_imm(2, SP, 208)
    asm.ldr_d(0, SP, 544)  # u_t
    asm.fmov_d(1, 9)  # p_ut
    asm.ldr_d(2, 19, 48)  # alpha1
    asm.bl("_compute_var_es_ci")

    asm.add_imm(0, SP, 152)
    asm.ldr(1, SP, 16)
    asm.add_imm(2, SP, 240)
    asm.ldr_d(0, SP, 544)
    asm.fmov_d(1, 9)
    asm.ldr_d(2, 19, 56)  # alpha2
    asm.bl("_compute_var_es_ci")
    asm.b("_s4_track_xi")

    asm.label("_s4_fit_unconv")
    asm.ldr_d_lit(0, c_nan)
    asm.str_d(0, SP, 208)
    asm.str_d(0, SP, 224)
    asm.str_d(0, SP, 240)
    asm.str_d(0, SP, 256)
    asm.b("_s4_track_xi")

    asm.label("_s4_fallback")
    asm.ldr_d_lit(0, c_zero)
    asm.str_d(0, SP, 152)  # xi = 0
    asm.str_d(0, SP, 176)  # gn = 0
    asm.ldr_d_lit(1, c_1e_6)
    asm.cbz(15, "_s4_fb_b")
    asm.ucvtf_d_x(1, 15)
    asm.fdiv_d(1, 3, 1)
    asm.label("_s4_fb_b")
    asm.str_d(1, SP, 160)  # beta
    asm.str_d(8, SP, 208)  # var1 = u_t
    asm.str_d(8, SP, 224)  # es1 = u_t
    asm.str_d(8, SP, 240)  # var2 = u_t
    asm.str_d(8, SP, 256)  # es2 = u_t

    asm.label("_s4_track_xi")
    asm.ldr_d(0, SP, 152)  # xi
    asm.ldr_d(1, SP, 464)  # sum_xi
    asm.fadd_d(1, 1, 0)
    asm.str_d(1, SP, 464)
    asm.ldr_d(1, SP, 472)  # min_xi
    asm.fmin_d(1, 1, 0)
    asm.str_d(1, SP, 472)
    asm.ldr_d(1, SP, 480)  # max_xi
    asm.fmax_d(1, 1, 0)
    asm.str_d(1, SP, 480)
    asm.ldr_d(0, SP, 176)  # gn
    asm.ldr_d(1, SP, 488)  # max_gn
    asm.fmax_d(1, 1, 0)
    asm.str_d(1, SP, 488)

    # 4b. Overflow-safe scaled & median-shifted 4-wide NEON Gaussian moments over win_sorted[0..W-1]
    asm.ldr(0, SP, 528)  # win_sorted
    asm.ldr(1, SP, 16)  # W
    asm.ldr_d(10, 0, 0)  # lo = win_sorted[0]
    asm.fabs_d(10, 10)
    asm.sub_imm(2, 1, 1)
    asm.ldr_d_reg_lsl3(11, 0, 2)  # hi = win_sorted[W-1]
    asm.fabs_d(11, 11)
    asm.fmax_d(14, 10, 11)  # d14 = scale = max(|lo|, |hi|)
    asm.fcmp_d_zero(14)
    asm.b_cond("gt", "_s4_norm_nonzero")
    asm.ldr_d_lit(8, c_zero)  # mu_w = 0
    asm.ldr_d_lit(9, c_zero)  # sig_w = 0
    asm.b("_s4_sig_ok")

    asm.label("_s4_norm_nonzero")
    asm.ldr_d_lit(2, c_one)
    asm.fdiv_d(10, 2, 14)  # d10 = inv_scale = 1 / scale
    asm.lsr_imm(2, 1, 1)  # W >> 1
    asm.ldr_d_reg_lsl3(11, 0, 2)  # median
    asm.fmul_d(15, 11, 10)  # d15 = c_s = median * inv_scale
    asm.dup_2d_elem0(2, 10)  # v2 = inv_scale.2d
    asm.dup_2d_elem0(3, 15)  # v3 = c_s.2d
    asm.ldr_q_lit(4, v_zero)  # acc_d0
    asm.ldr_q_lit(5, v_zero)  # acc_d1
    asm.ldr_q_lit(6, v_zero)  # acc_d2_0
    asm.ldr_q_lit(7, v_zero)  # acc_d2_1
    asm.lsr_imm(2, 1, 2)  # W / 4
    asm.label("_s4_norm_vec4")
    asm.cbz(2, "_s4_norm_rem")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.fmul_2d(0, 0, 2)
    asm.fmul_2d(1, 1, 2)
    asm.fsub_2d(0, 0, 3)  # d0 in [-2, 2]
    asm.fsub_2d(1, 1, 3)  # d1 in [-2, 2]
    asm.fadd_2d(4, 4, 0)
    asm.fadd_2d(5, 5, 1)
    asm.fmla_2d(6, 0, 0)
    asm.fmla_2d(7, 1, 1)
    asm.sub_imm(2, 2, 1)
    asm.b("_s4_norm_vec4")

    asm.label("_s4_norm_rem")
    asm.fadd_2d(4, 4, 5)
    asm.fadd_2d(6, 6, 7)
    asm.faddp_d(4, 4)  # sum_d
    asm.faddp_d(6, 6)  # sum_d2
    asm.movz(3, 3)
    asm.and_reg(2, 1, 3)  # W & 3
    asm.label("_s4_norm_tail")
    asm.cbz(2, "_s4_norm_calc")
    asm.ldr_d_post(0, 0, 8)
    asm.fmul_d(0, 0, 10)
    asm.fsub_d(0, 0, 15)
    asm.fadd_d(4, 4, 0)
    asm.fmadd_d(6, 0, 0, 6)
    asm.sub_imm(2, 2, 1)
    asm.b("_s4_norm_tail")

    asm.label("_s4_norm_calc")
    asm.ucvtf_d_x(0, 1)  # W
    asm.fdiv_d(0, 4, 0)  # d0 = mu_d
    asm.fmsub_d(6, 0, 4, 6)  # sum_d2 - mu_d * sum_d
    asm.fadd_d(8, 15, 0)
    asm.fmul_d(8, 8, 14)  # d8 = mu_w = (c_s + mu_d) * scale
    asm.sub_imm(2, 1, 1)
    asm.ucvtf_d_x(0, 2)  # W - 1
    asm.fdiv_d(6, 6, 0)  # var_d
    asm.ldr_d_lit(9, c_zero)
    asm.fcmp_d_zero(6)
    asm.b_cond("ls", "_s4_sig_ok")
    asm.fsqrt_d(9, 6)
    asm.fmul_d(9, 9, 14)  # d9 = sig_w = sqrt(var_d) * scale
    asm.label("_s4_sig_ok")

    # Store vars[0..3] at [SP+536..567] and ess[0..3] at [SP+568..599]
    asm.ldr_d(0, SP, 208)  # evt var1
    asm.str_d(0, SP, 536)
    asm.ldr_d(0, SP, 240)  # evt var2
    asm.str_d(0, SP, 544)
    asm.ldr_d(0, SP, 496)  # z1
    asm.fmadd_d(10, 0, 9, 8)  # d10 = norm_var1
    _emit_check_finite_d(asm, 10, "_err_solver_fail")
    asm.str_d(10, SP, 552)
    asm.ldr_d(0, SP, 504)  # z2
    asm.fmadd_d(11, 0, 9, 8)  # norm_var2
    _emit_check_finite_d(asm, 11, "_err_solver_fail")
    asm.str_d(11, SP, 560)

    asm.ldr_d(0, SP, 224)  # evt es1
    asm.str_d(0, SP, 568)
    asm.ldr_d(0, SP, 256)  # evt es2
    asm.str_d(0, SP, 576)
    asm.ldr_d(0, SP, 512)  # es_mult1
    asm.fmadd_d(12, 0, 9, 8)  # d12 = norm_es1
    _emit_check_finite_d(asm, 12, "_err_solver_fail")
    asm.str_d(12, SP, 584)
    asm.ldr_d(0, SP, 520)  # es_mult2
    asm.fmadd_d(13, 0, 9, 8)  # norm_es2
    _emit_check_finite_d(asm, 13, "_err_solver_fail")
    asm.str_d(13, SP, 592)

    # 4c. Out-of-sample evaluation on day W + t (L_day = x[W + t])
    asm.ldr(0, SP, 600)  # t
    asm.ldr(1, SP, 16)  # W
    asm.add(2, 0, 1)  # W + t
    asm.ldr_d_reg_lsl3(8, 21, 2)  # d8 = L_day

    # Update all 4 backtest blocks b = 0..3 inside hdr_scratch + 400
    asm.movz(9, 0)  # b = 0
    asm.ldr(10, SP, 624)
    asm.add_imm(10, 10, 400)  # cur bt_ptr in hdr_scratch
    asm.ldr_d_lit(14, c_one)
    asm.movz(15, 0x7FF0, shift=48)

    asm.label("_s4_bt_loop")
    asm.cmp_imm(9, 4)
    asm.b_cond("hs", "_s4_write_oos")

    asm.add_imm(0, SP, 536)
    asm.ldr_d_reg_lsl3(1, 0, 9)  # var_b
    asm.add_imm(0, SP, 568)
    asm.ldr_d_reg_lsl3(2, 0, 9)  # es_b

    # hit = (L_day > var_b) ? 1 : 0  (ordered FP comparison: NaN VaR -> hit = 0)
    asm.fcmp_d(8, 1)
    asm.cset(11, "gt")  # x11 = hit
    asm.cbz(11, "_s4_bt_nohit")
    asm.ldr_d(0, 10, 0)  # bt->hits
    asm.fadd_d(0, 0, 14)
    asm.str_d(0, 10, 0)

    asm.label("_s4_bt_nohit")
    # Markov transitions using prev_hit[b]
    asm.add_imm(0, SP, 304)
    asm.ldr_reg_lsl3(12, 0, 9)  # prev_hit[b]
    asm.str_reg_lsl3(11, 0, 9)  # prev_hit[b] = hit
    asm.tbnz(12, 63, "_s4_bt_sumvar")  # skip on t == 0 (prev_hit == -1)
    asm.lsl_imm(12, 12, 1)
    asm.add(12, 12, 11)
    asm.add_imm(13, 10, 16)
    asm.ldr_d_reg_lsl3(0, 13, 12)
    asm.fadd_d(0, 0, 14)
    asm.str_d_reg_lsl3(0, 13, 12)

    asm.label("_s4_bt_sumvar")
    asm.add_imm(0, SP, 368)
    asm.ldr_d_reg_lsl3(3, 0, 9)
    asm.fadd_d(3, 3, 1)
    asm.str_d_reg_lsl3(3, 0, 9)  # sum_var[b] += var_b

    # Check if es_b is finite
    asm.fmov_x_d(12, 2)
    asm.and_reg(13, 12, 15)
    asm.cmp(13, 15)
    asm.b_cond("eq", "_s4_bt_nonfin_es")

    asm.add_imm(0, SP, 400)
    asm.ldr_d_reg_lsl3(3, 0, 9)
    asm.fadd_d(3, 3, 2)
    asm.str_d_reg_lsl3(3, 0, 9)  # sum_es_fin[b] += es_b
    asm.add_imm(0, SP, 432)
    asm.ldr_reg_lsl3(12, 0, 9)
    asm.add_imm(12, 12, 1)
    asm.str_reg_lsl3(12, 0, 9)  # n_es_fin[b]++

    asm.cbz(11, "_s4_bt_next")
    # Acerbi-Szekely guard: if hit && es_b <= 0.0, poison sum_ratio[b] = NaN (never silently 0!)
    asm.fcmp_d_zero(2)
    asm.b_cond("ls", "_s4_bt_poison_ratio")
    asm.fdiv_d(3, 8, 2)  # L_day / es_b
    asm.add_imm(0, SP, 336)
    asm.ldr_d_reg_lsl3(4, 0, 9)
    asm.fadd_d(4, 4, 3)
    asm.str_d_reg_lsl3(4, 0, 9)
    asm.b("_s4_bt_next")

    asm.label("_s4_bt_nonfin_es")
    # Distinguish +Inf (infinite GPD mean when xi >= 1: L/+Inf = 0) vs NaN/-Inf (poison ratio)
    asm.cmp(12, 15)  # exact 0x7FF0000000000000 == +Inf
    asm.b_cond("ne", "_s4_bt_nonfin_not_pinf")
    asm.ldr_d(0, 10, 104)  # bt->n_inf_es
    asm.fadd_d(0, 0, 14)
    asm.str_d(0, 10, 104)
    asm.b("_s4_bt_next")

    asm.label("_s4_bt_nonfin_not_pinf")
    asm.cbz(11, "_s4_bt_next")
    asm.label("_s4_bt_poison_ratio")
    asm.ldr_d_lit(4, c_nan)
    asm.add_imm(0, SP, 336)
    asm.str_d_reg_lsl3(4, 0, 9)

    asm.label("_s4_bt_next")
    asm.add_imm(9, 9, 1)
    asm.add_imm(10, 10, 144)
    asm.b("_s4_bt_loop")

    # Store 8-double daily OOS record at [x24] and advance x24 += 64
    asm.label("_s4_write_oos")
    asm.ldr_d(0, SP, 152)  # xi
    asm.ldr_d(1, SP, 160)  # beta
    asm.stp_d(0, 1, 24, 0)
    asm.ldr_d(0, SP, 536)  # var1
    asm.ldr_d(1, SP, 568)  # es1
    asm.stp_d(0, 1, 24, 16)
    asm.ldr_d(0, SP, 544)  # var2
    asm.ldr_d(1, SP, 576)  # es2
    asm.stp_d(0, 1, 24, 32)
    asm.ldr_d(0, SP, 552)  # norm_var1
    asm.ldr_d(1, SP, 584)  # norm_es1
    asm.stp_d(0, 1, 24, 48)
    asm.add_imm(24, 24, OOS_REC_BYTES)

    # 4d. Advance sorted sliding window if t + 1 < n_oos
    asm.ldr(9, SP, 600)  # t
    asm.add_imm(10, 9, 1)  # t + 1
    asm.str(10, SP, 600)
    asm.ldr(11, SP, 40)  # n_oos
    asm.cmp(10, 11)
    asm.b_cond("hs", "_s4_finalize")

    asm.ldr(0, SP, 528)  # win_sorted
    asm.ldr(1, SP, 16)  # W
    asm.ldr_d_reg_lsl3(0, 21, 9)  # old_val = x[t]
    asm.add(2, 9, 1)
    asm.ldr_d_reg_lsl3(1, 21, 2)  # new_val = x[W + t]
    asm.bl("_sliding_window_replace")
    asm.b("_s4_loop")

    # Finalize all 4 backtest summary blocks in hdr_scratch
    asm.label("_s4_finalize")
    for b, alpha_off in ((0, 48), (1, 56), (2, 48), (3, 56)):
        asm.ldr(0, SP, 624)
        asm.add_imm(0, 0, 400 + b * 144)
        asm.ldr(1, SP, 40)  # n_oos
        asm.ldr(2, SP, 432 + b * 8)  # n_es_fin[b]
        asm.ldr_d(0, 19, alpha_off)  # alpha
        asm.ldr_d(1, SP, 336 + b * 8)  # sum_ratio[b]
        asm.ldr_d(2, SP, 368 + b * 8)  # sum_var[b]
        asm.ldr_d(3, SP, 400 + b * 8)  # sum_es_fin[b]
        asm.bl("_finalize_backtest_summary")
        if b < 2:
            asm.ldr(9, SP, 624)
            asm.ldr_d(0, SP, 464)  # sum_xi
            asm.ldr(1, SP, 40)
            asm.ucvtf_d_x(1, 1)
            asm.fdiv_d(0, 0, 1)  # mean_xi
            asm.str_d(0, 9, 400 + b * 144 + 112)
            asm.ldr_d(0, SP, 472)  # min_xi
            asm.str_d(0, 9, 400 + b * 144 + 120)
            asm.ldr_d(0, SP, 480)  # max_xi
            asm.str_d(0, 9, 400 + b * 144 + 128)
            asm.ldr_d(0, SP, 488)  # max_gn
            asm.str_d(0, 9, 400 + b * 144 + 136)

    # ======================== STOP COMPUTE TIMER ========================
    asm.label("_stop_timer")
    asm.isb()
    asm.mrs_cntvct(1)
    asm.mrs_cntfrq(2)
    asm.ldr(0, SP, 56)  # t0
    asm.sub(3, 1, 0)  # ticks = t1 - t0

    # Overflow-safe ns conversion: sec = ticks / freq; rem = ticks % freq; ns = sec*1e9 + (rem*1e9)/freq
    asm.udiv(4, 3, 2)  # sec
    asm.msub(5, 4, 2, 3)  # rem
    asm.mov_imm64(6, 1_000_000_000)
    asm.mul(7, 5, 6)  # rem * 1e9
    asm.udiv(7, 7, 2)  # (rem * 1e9) / freq
    asm.madd(8, 4, 6, 7)  # elapsed_ns

    # Pack fixed EVTOUT1 header [0..1023] strictly OUTSIDE compute timer (matching C baselines!)
    asm.mov_imm64(0, out_magic_val)
    asm.str(0, 20, 0)
    asm.movz(0, 1)
    asm.str_w(0, 20, 8)  # version
    asm.str_w(26, 20, 12)  # flags
    asm.str_w(25, 20, 16)  # n_obs
    asm.ldr(0, SP, 8)
    asm.str_w(0, 20, 20)  # n_thresh
    asm.ldr(0, SP, 40)
    asm.str_w(0, 20, 24)  # n_oos
    asm.movz(0, 0)
    asm.str_w(0, 20, 28)
    asm.str(3, 20, 32)  # ticks
    asm.str(2, 20, 40)  # cntfrq_hz
    asm.str(8, 20, 48)  # elapsed_ns
    asm.ldr(0, SP, 64)
    asm.str(0, 20, 56)  # n_exc_main

    # Copy hdr_scratch[64..1023] -> out_buf[64..1023] in normal EVT mode
    asm.tbnz(26, 3, "_do_write_out")
    asm.add_imm(4, 20, 64)
    asm.ldr(5, SP, 624)
    asm.add_imm(5, 5, 64)
    asm.movz(6, 120)  # (1024 - 64) / 8 = 120 doubles
    _emit_memcpy_q(asm, 4, 5, 6, "hdr_pack")

    # TOCTOU-safe write output file (verifying open fd (st_dev, st_ino) before ftruncate) and exit 0
    asm.label("_do_write_out")
    asm.mov(0, 27)
    asm.mov(1, 20)
    asm.mov(2, 28)
    asm.ldr(3, SP, 608)  # in_dev
    asm.ldr(4, SP, 616)  # in_ino
    asm.bl("_write_file")
    emit_exit(asm, EXIT_OK)

    # =========================================================================
    # Math Self-Test Mode (FLAG_MATH_SELFTEST, bit 3):
    # Evaluates shipped NEON _ln_2d, _log1p_2d, _exp_2d directly on x[0..n_obs-1]
    # =========================================================================
    asm.label("_mode_math_selftest")
    asm.cmp_imm(25, 1)
    asm.b_cond("lo", "_err_bad_input")
    asm.mov_imm64(0, MAX_N_OBS)
    asm.cmp(25, 0)
    asm.b_cond("hi", "_err_bad_input")
    asm.ldr(0, SP, 8)  # n_thresh must be 0
    asm.cbnz(0, "_err_bad_input")
    asm.lsl_imm(0, 25, 3)
    asm.add_imm(0, 0, INPUT_HDR_BYTES)
    asm.cmp(28, 0)
    asm.b_cond("ne", "_err_bad_input")

    asm.add_imm(21, 19, INPUT_HDR_BYTES)
    # Check finiteness of all x[i]
    asm.mov(8, 21)
    asm.mov(9, 25)
    asm.movz(10, 0x7FF0, shift=48)
    asm.label("_st_chk_fin")
    asm.cbz(9, "_st_alloc")
    asm.ldr_post(11, 8, 8)
    asm.and_reg(11, 11, 10)
    asm.cmp(11, 10)
    asm.b_cond("eq", "_err_bad_input")
    asm.sub_imm(9, 9, 1)
    asm.b("_st_chk_fin")

    asm.label("_st_alloc")
    asm.movz(0, 24)
    asm.mul(28, 25, 0)
    asm.add_imm(28, 28, OUTPUT_HDR_BYTES)
    emit_mmap_anon(asm, 28, 20, EXIT_MMAP_FAIL)

    asm.isb()
    asm.mrs_cntvct(0)
    asm.str(0, SP, 56)

    asm.mov(12, 21)  # src x
    asm.add_imm(13, 20, OUTPUT_HDR_BYTES)  # dst
    asm.mov(14, 25)  # rem
    asm.ldr_d_lit(10, c_one)
    asm.fneg_d(10, 10)  # d10 = -1.0
    asm.ldr_d_lit(11, c_nan)

    asm.label("_st_loop")
    asm.cbz(14, "_st_done")
    asm.ldr_d_post(9, 12, 8)  # d9 = v (preserved across _ln_d, _log1p_d, _exp_d!)

    # ln(v) if v > 0 else NaN
    asm.fcmp_d_zero(9)
    asm.b_cond("ls", "_st_ln_nan")
    asm.fmov_d(0, 9)
    asm.bl("_ln_d")
    asm.str_d(0, 13, 0)
    asm.b("_st_lp")
    asm.label("_st_ln_nan")
    asm.str_d(11, 13, 0)

    # log1p(v) if v > -1.0 else NaN
    asm.label("_st_lp")
    asm.fcmp_d(9, 10)
    asm.b_cond("ls", "_st_lp_nan")
    asm.fmov_d(0, 9)
    asm.bl("_log1p_d")
    asm.str_d(0, 13, 8)
    asm.b("_st_exp")
    asm.label("_st_lp_nan")
    asm.str_d(11, 13, 8)

    # exp(v)
    asm.label("_st_exp")
    asm.fmov_d(0, 9)
    asm.bl("_exp_d")
    asm.str_d(0, 13, 16)

    asm.add_imm(13, 13, 24)
    asm.sub_imm(14, 14, 1)
    asm.b("_st_loop")

    asm.label("_st_done")
    asm.movz(0, 0)
    asm.str(0, SP, 40)  # n_oos = 0
    asm.str(0, SP, 64)  # n_exc_main = 0
    asm.b("_stop_timer")

    # ---- Deterministic Error Exits ----
    asm.label("_err_bad_input")
    emit_exit(asm, EXIT_BAD_INPUT)

    asm.label("_err_insuff_exc")
    emit_exit(asm, EXIT_INSUFFICIENT_EXCEEDANCES)

    asm.label("_err_solver_fail")
    emit_exit(asm, EXIT_SOLVER_FAIL)

    # =========================================================================
    # Emit All Subroutines
    # =========================================================================
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_check_not_same_file_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_exp_2d_subroutine(asm)
    emit_ln_2d_subroutine(asm)
    emit_log1p_2d_subroutine(asm)
    emit_scalar_math_helpers(asm)
    emit_sort_and_window_helpers(asm)
    emit_gpd_eval_subroutine(asm)
    emit_profile_eval_and_mle(asm)
    emit_var_es_and_profile_ci(asm)

    machine_bytes, code_len = asm.assemble()
    target = out_path or (REPO_ROOT / "dist" / "evt_arm64")
    meta = emit_macho_arm64(machine_bytes, code_len, target, identifier="evt_arm64")
    return meta


def main() -> None:
    meta = build_evt_binary()
    print(
        f"Built {meta['binary']}: {meta['total_bytes']:,} B "
        f"({meta['instruction_count']:,} instructions, {meta['code_bytes']:,} B __text, "
        f"{meta['rodata_bytes']:,} B __const, sha256={meta['sha256'][:12]}...)"
    )


if __name__ == "__main__":
    main()
