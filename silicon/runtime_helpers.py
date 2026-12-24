"""Reusable raw ARM64 machine-code runtime routines (zero libc, zero printf, zero libm).

All OS interaction uses direct XNU kernel traps (`svc #0x80`):
  - SYS_exit (1), SYS_read (3), SYS_write (4), SYS_open (5), SYS_close (6),
    SYS_munmap (73), SYS_mmap (197)
"""

from __future__ import annotations

from silicon.arm64 import FP, LR, SP, Arm64Asm

# macOS arm64 XNU BSD syscall numbers (passed in X16 before `svc #0x80`)
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_LSEEK = 199
SYS_FTRUNCATE = 201
SYS_STAT64 = 338
SYS_FSTAT64 = 339

# mmap & open flags on macOS arm64
PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000
O_WRONLY_CREAT = 0x201
O_WRONLY_CREAT_TRUNC = 0x601
S_IFMT = 0xF000
S_IFREG = 0x8000
FILE_MODE_644 = 0o644
SEEK_END = 2


def emit_exit(asm: Arm64Asm, code: int = 0) -> None:
    asm.movz(0, code)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)


def emit_write_literal(asm: Arm64Asm, label: str, text: bytes) -> None:
    """Emit raw SYS_write(1, text, len(text)) using rodata literal."""
    asm.add_rodata(label, text, align=4)
    asm.movz(0, 1)
    asm.adr(1, label)
    asm.mov_imm64(2, len(text))
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)


def emit_mmap_anon(asm: Arm64Asm, size_reg: int, dst_reg: int, err_code: int = 6) -> None:
    """Allocate anonymous RW virtual memory directly from XNU via SYS_mmap (no malloc!).

    Clobbers x0-x5, x16. On XNU syscall error (carry flag set), exits with `err_code`
    so errno is never interpreted as a valid pointer. Result pointer placed in dst_reg.
    """
    asm.movz(0, 0)  # addr = NULL
    if size_reg != 1:
        asm.mov(1, size_reg)  # len
    asm.movz(2, PROT_READ | PROT_WRITE)  # prot = PROT_READ | PROT_WRITE
    asm.movz(3, MAP_PRIVATE | MAP_ANON)  # flags = MAP_PRIVATE | MAP_ANON
    asm.movn(4, 0)  # fd = -1
    asm.movz(5, 0)  # offset = 0
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_lbl = f"_mmap_anon_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, err_code)
    asm.label(ok_lbl)
    if dst_reg != 0:
        asm.mov(dst_reg, 0)


def emit_open_and_mmap_ro(asm: Arm64Asm, path_ptr_reg: int, map_len: int, dst_ptr_reg: int) -> None:
    """Open file O_RDONLY and map `map_len` bytes read-only via raw XNU open + mmap.

    Clobbers x0-x5, x16, x17. On failure exits with code 2.
    """
    if path_ptr_reg != 0:
        asm.mov(0, path_ptr_reg)
    asm.movz(1, 0)  # O_RDONLY
    asm.movz(2, 0)  # mode = 0
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    # macOS carry flag indicates syscall error
    ok_lbl = f"_open_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, 2)
    asm.label(ok_lbl)
    asm.mov(17, 0)  # save fd in x17

    asm.movz(0, 0)  # addr = NULL
    asm.mov_imm64(1, map_len)  # len
    asm.movz(2, PROT_READ)  # prot = PROT_READ
    asm.movz(3, MAP_PRIVATE)  # flags = MAP_PRIVATE
    asm.mov(4, 17)  # fd
    asm.movz(5, 0)  # offset = 0
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    mmap_ok = f"_mmap_ok_{asm.pc_offset}"
    asm.b_cond("cc", mmap_ok)
    emit_exit(asm, 3)
    asm.label(mmap_ok)
    if dst_ptr_reg != 0:
        asm.mov(dst_ptr_reg, 0)
    # Close fd (mapping stays valid)
    asm.mov(0, 17)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)


def emit_print_f64_subroutine(asm: Arm64Asm, fn_label: str = "_print_f64") -> None:
    """Emit standalone raw ARM64 subroutine printing D0 as `[-]INT.FFFFFFFFF` (9 decimals) to stdout.

    Zero libc, zero snprintf! Uses pure ARM64 fcvtns + udiv/msub + SYS_write.
    Preserves callee-saved registers x19-x28 and FP/LR; clobbers x0-x16, d0-d3.
    """
    scale_lbl = f"{fn_label}_scale1e9"
    half_lbl = f"{fn_label}_half"
    asm.add_f64_const(scale_lbl, 1_000_000_000.0)
    asm.add_f64_const(half_lbl, 0.5)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)  # 64-byte stack string buffer at SP

    # Handle sign: if d0 < 0, set x9 = 1 and negate d0
    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    non_neg = f"{fn_label}_nonneg"
    asm.b_cond("ge", non_neg)
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label(non_neg)

    # Scaled integer = floor(d0 * 1e9 + 0.5)
    asm.ldr_d_lit(1, scale_lbl)
    asm.ldr_d_lit(2, half_lbl)
    asm.fmadd_d(0, 0, 1, 2)  # d0 = d0 * 1e9 + 0.5
    asm.fcvtzs_x_d(10, 0)  # x10 = rounded scaled uint64

    # Split into int_part (x11) and frac_part (x12) via udiv by 1_000_000_000
    asm.mov_imm64(13, 1_000_000_000)
    asm.udiv(11, 10, 13)  # x11 = int_part
    asm.msub(12, 11, 13, 10)  # x12 = frac_part (0..999999999)

    # Write backwards from SP + 63
    asm.add_imm(14, SP, 63)  # x14 = cursor (end of buffer)
    asm.movz(15, 10)  # divisor 10

    # Emit exactly 9 fractional digits
    asm.movz(8, 9)
    frac_loop = f"{fn_label}_frac_loop"
    asm.label(frac_loop)
    asm.udiv(6, 12, 15)  # q = frac / 10
    asm.msub(7, 6, 15, 12)  # r = frac - q * 10
    asm.add_imm(7, 7, 48)  # ASCII '0' + r
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", frac_loop)

    # Decimal point '.' (ASCII 46)
    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    # Emit integer digits (at least one '0')
    int_loop = f"{fn_label}_int_loop"
    asm.label(int_loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, int_loop)

    # Optional minus sign '-' (ASCII 45)
    no_minus = f"{fn_label}_no_minus"
    asm.cbz(9, no_minus)
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label(no_minus)

    # SYS_write(1, x14, (SP + 63) - x14)
    asm.add_imm(2, SP, 63)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_u64_subroutine(asm: Arm64Asm, fn_label: str = "_print_u64") -> None:
    """Emit standalone raw ARM64 subroutine printing unsigned X0 in decimal to stdout."""
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.mov(11, 0)
    asm.add_imm(14, SP, 31)
    asm.movz(15, 10)
    loop = f"{fn_label}_loop"
    asm.label(loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, loop)
    asm.add_imm(2, SP, 31)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_newline(asm: Arm64Asm, lbl: str | None = None) -> None:
    name = lbl or f"_nl_{asm.pc_offset}"
    emit_write_literal(asm, name, b"\n")


def emit_open_lseek_mmap_ro_subroutine(asm: Arm64Asm, fn_label: str = "_open_mmap_ro") -> None:
    """Open file O_RDONLY, fstat64 for (st_dev, st_ino), measure size via lseek, and mmap RO.

    Input:  x0 = path_ptr, x1 = min_size
    Output: x0 = mmap_ptr, x1 = file_size, x2 = st_dev (u32 zero-ext), x3 = st_ino (u64)
    Preserves x19-x28, FP, LR. Exits with code 2 on open/fstat/lseek/size/mmap failure.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 160)  # [SP+0..15] scratch, [SP+16..159] struct stat64 (144 B)
    asm.mov(9, 1)  # x9 = min_size

    # fd = open(path, O_RDONLY, 0)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 2)
    asm.label(ok_open)
    asm.mov(10, 0)  # x10 = fd

    # fstat64(fd, SP + 16) to capture (st_dev, st_ino)
    asm.mov(0, 10)
    asm.add_imm(1, SP, 16)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.b_cond("cc", ok_fstat)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_fstat)
    asm.ldr_w(13, SP, 16)  # x13 = st_dev (offset 0, 4 B)
    asm.ldr(14, SP, 24)    # x14 = st_ino (offset 8, 8 B)
    asm.str(13, SP, 0)
    asm.str(14, SP, 8)

    # file_size = lseek(fd, 0, SEEK_END)
    asm.mov(0, 10)
    asm.movz(1, 0)
    asm.movz(2, SEEK_END)
    asm.movz(16, SYS_LSEEK)
    asm.svc(0x80)
    ok_lseek = f"{fn_label}_lseek_ok"
    asm.b_cond("cc", ok_lseek)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_lseek)
    asm.mov(11, 0)  # x11 = file_size

    # Verify file_size >= min_size (and > 0)
    ok_size = f"{fn_label}_size_ok"
    asm.cmp(11, 9)
    asm.b_cond("hs", ok_size)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_size)

    # ptr = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
    asm.movz(0, 0)
    asm.mov(1, 11)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 10)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_mmap = f"{fn_label}_mmap_ok"
    asm.b_cond("cc", ok_mmap)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_mmap)
    asm.mov(12, 0)  # x12 = mmap_ptr

    # close(fd)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    asm.mov(0, 12)
    asm.mov(1, 11)
    asm.ldr(2, SP, 0)
    asm.ldr(3, SP, 8)
    asm.add_imm(SP, SP, 160)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_check_not_same_file_subroutine(asm: Arm64Asm, fn_label: str = "_check_not_same_file") -> None:
    """Exit with code 4 if out_path equals in_path or resolves to the same (st_dev, st_ino).

    Input:  x0 = in_path, x1 = out_path, x2 = in_dev (u32 zero-ext), x3 = in_ino (u64)
    Preserves x19-x28, FP, LR. Prevents O_TRUNC from destroying the input dataset.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 160)  # [SP+0]=in_dev, [SP+8]=in_ino, [SP+16..159]=stat64 (144 B)
    asm.str(2, SP, 0)
    asm.str(3, SP, 8)

    # 1. Exact path string check
    asm.mov(9, 0)
    asm.mov(10, 1)
    cmp_loop = f"{fn_label}_cmp_loop"
    not_eq_str = f"{fn_label}_not_eq_str"
    same_file = f"{fn_label}_same"
    ok_lbl = f"{fn_label}_ok"

    asm.label(cmp_loop)
    asm.ldrb(11, 9, 0)
    asm.ldrb(12, 10, 0)
    asm.cmp(11, 12)
    asm.b_cond("ne", not_eq_str)
    asm.cbz(11, same_file)
    asm.add_imm(9, 9, 1)
    asm.add_imm(10, 10, 1)
    asm.b(cmp_loop)

    # 2. stat64(out_path, SP + 16): if destination exists and matches (st_dev, st_ino), reject
    asm.label(not_eq_str)
    asm.mov(0, 1)
    asm.add_imm(1, SP, 16)
    asm.movz(16, SYS_STAT64)
    asm.svc(0x80)
    asm.b_cond("cs", ok_lbl)  # ENOENT or stat error -> cannot alias existing open input

    asm.ldr_w(9, SP, 16)   # out_dev
    asm.ldr(10, SP, 24)    # out_ino
    asm.ldr(11, SP, 0)     # in_dev
    asm.ldr(12, SP, 8)     # in_ino
    asm.cmp(9, 11)
    asm.b_cond("ne", ok_lbl)
    asm.cmp(10, 12)
    asm.b_cond("ne", ok_lbl)

    asm.label(same_file)
    emit_exit(asm, 4)

    asm.label(ok_lbl)
    asm.add_imm(SP, SP, 160)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_write_file_subroutine(asm: Arm64Asm, fn_label: str = "_write_file") -> None:
    """TOCTOU-safe output write: open(O_WRONLY|O_CREAT) without O_TRUNC, fstat64, verify
    (st_dev, st_ino) != (in_dev, in_ino), ftruncate(fd, 0) for regular files, then write all.

    Input:  x0 = path_ptr, x1 = buf_ptr, x2 = total_len, x3 = in_dev (u32), x4 = in_ino (u64)
    Preserves x19-x28, FP, LR. Exits with code 4 on open/fstat/alias error, 5 on truncate/write error.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 176)  # [SP+0]=in_dev, [SP+8]=in_ino, [SP+16..159]=stat64 (144 B)
    asm.mov(9, 1)  # x9 = cur_ptr
    asm.mov(10, 2)  # x10 = rem
    asm.str(3, SP, 0)
    asm.str(4, SP, 8)

    # 1. Open WITHOUT O_TRUNC: fd = open(path, O_WRONLY|O_CREAT, 0o644)
    asm.movz(1, O_WRONLY_CREAT)
    asm.movz(2, FILE_MODE_644)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 4)
    asm.label(ok_open)
    asm.mov(11, 0)  # x11 = fd

    # 2. fstat64(fd, SP + 16) -- fail closed with exit 4 on error
    asm.mov(0, 11)
    asm.add_imm(1, SP, 16)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.b_cond("cc", ok_fstat)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 4)
    asm.label(ok_fstat)

    # 3. Reject if open output fd aliases the input inode (st_dev, st_ino) BEFORE any truncation
    not_alias = f"{fn_label}_not_alias"
    asm.ldr_w(12, SP, 16)  # out_dev (offset 0, 4 B)
    asm.ldr(13, SP, 24)    # out_ino (offset 8, 8 B)
    asm.ldr(14, SP, 0)     # in_dev
    asm.ldr(15, SP, 8)     # in_ino
    asm.cmp(12, 14)
    asm.b_cond("ne", not_alias)
    asm.cmp(13, 15)
    asm.b_cond("ne", not_alias)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 4)

    # 4. Safe ftruncate(fd, 0) when S_ISREG(st_mode)
    asm.label(not_alias)
    skip_trunc = f"{fn_label}_skip_trunc"
    asm.ldr_w(12, SP, 20)  # st_mode in low 16 bits at offset 4
    asm.movz(13, S_IFMT)
    asm.and_reg(12, 12, 13)
    asm.movz(13, S_IFREG)
    asm.cmp(12, 13)
    asm.b_cond("ne", skip_trunc)
    asm.mov(0, 11)
    asm.movz(1, 0)
    asm.movz(16, SYS_FTRUNCATE)
    asm.svc(0x80)
    asm.b_cond("cc", skip_trunc)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)

    # 5. Partial-write-safe write loop
    asm.label(skip_trunc)
    loop_lbl = f"{fn_label}_loop"
    done_lbl = f"{fn_label}_done"
    asm.label(loop_lbl)
    asm.cbz(10, done_lbl)
    asm.mov(0, 11)
    asm.mov(1, 9)
    asm.mov(2, 10)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    ok_w = f"{fn_label}_w_ok"
    asm.b_cond("cc", ok_w)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)
    asm.label(ok_w)
    asm.cbnz(0, f"{fn_label}_w_nonzero")
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)
    asm.label(f"{fn_label}_w_nonzero")
    asm.add(9, 9, 0)
    asm.sub(10, 10, 0)
    asm.b(loop_lbl)

    asm.label(done_lbl)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 176)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
