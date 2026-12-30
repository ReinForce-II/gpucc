#pragma once
#include "common.cuh"

// ============================================================
// GPU x86-64 + SSE2 Machine Code Encoder (SysV AMD64 ABI)
// ============================================================
// Clean, exact, PIE-compatible x86-64 instruction encoder running in CUDA __device__ code.

enum X64Reg : uint8_t {
    RAX = 0, RCX = 1, RDX = 2, RBX = 3,
    RSP = 4, RBP = 5, RSI = 6, RDI = 7,
    R8  = 8, R9  = 9, R10 = 10, R11 = 11,
    R12 = 12, R13 = 13, R14 = 14, R15 = 15
};

// The sub-opcode byte of a final IR_XMEM normally holds an IrOpcode.
// Narrow compares and memory immediates have no standalone IR spelling.
// Their immediate, when present, occupies the high half of imm (low=disp).
enum XMemOp : uint8_t {
    XM_CMP8 = 0xe0, XM_CMP16, XM_CMPI8, XM_CMPI16, XM_CMPI32, XM_CMPI64,
    XM_TEST8, XM_TEST16, XM_TEST32, XM_TEST64,
    XM_STORE8, XM_STORE16, XM_STORE32, XM_STORE64
};

enum X64Xmm : uint8_t {
    XMM0 = 0, XMM1 = 1, XMM2 = 2, XMM3 = 3,
    XMM4 = 4, XMM5 = 5, XMM6 = 6, XMM7 = 7,
    XMM8 = 8, XMM9 = 9, XMM10 = 10, XMM11 = 11,
    XMM12 = 12, XMM13 = 13, XMM14 = 14, XMM15 = 15
};

// x86-64 condition codes (for jcc / setcc)
enum X64CC : uint8_t {
    CC_O  = 0x0, CC_NO = 0x1,
    CC_B  = 0x2, CC_AE = 0x3, // unsigned <, >=
    CC_E  = 0x4, CC_NE = 0x5, // ==, !=
    CC_BE = 0x6, CC_A  = 0x7, // unsigned <=, >
    CC_S  = 0x8, CC_NS = 0x9,
    CC_P  = 0xA, CC_NP = 0xB,
    CC_L  = 0xC, CC_GE = 0xD, // signed <, >=
    CC_LE = 0xE, CC_G  = 0xF  // signed <=, >
};

// ELF64 x86-64 relocation types
enum ElfRelocType : uint8_t {
    R_X86_64_NONE      = 0,
    R_X86_64_64        = 1,
    R_X86_64_PC32      = 2,
    R_X86_64_PLT32     = 4,
    R_X86_64_GOTPCREL  = 9,
    R_X86_64_32        = 10,
    R_X86_64_32S       = 11,
    R_X86_64_REX_GOTPCRELX = 42
};

// Target kind for relocation (symbol vs rodata/data/bss section offset)
enum RelocTargetKind : uint8_t {
    REL_SYM    = 0, // sym_id is TU symbol index
    REL_RODATA = 1, // sym_id is byte offset inside TU's .rodata
    REL_DATA   = 2, // sym_id is byte offset inside TU's .data
    REL_BSS    = 3  // sym_id is byte offset inside TU's .bss
};

struct RelocRec {
    uint32_t offset;      // byte offset within function code (or .data / custom section)
    uint32_t target_id;   // sym_id or section offset
    int32_t  addend;
    uint8_t  type;        // ElfRelocType
    uint8_t  target_kind; // RelocTargetKind
    uint8_t  src_sec;     // 0/.data=default, >=5 = custom section index (section - 5)
    uint8_t  pad;
};

struct X64Asm {
    uint8_t*  buf;
    uint32_t  pos;
    uint32_t  cap;
    RelocRec* relocs;
    uint32_t  num_relocs;
    uint32_t  max_relocs;
    bool      overflow;

    __host__ __device__ __forceinline__ void emit8(uint8_t b) {
        if (pos < cap) buf[pos] = b;
        else overflow = true;
        pos++;
    }
    __device__ __forceinline__ void set_next_seg(uint8_t seg) {
        if (seg == 1) emit8(0x65);
        else if (seg == 2) emit8(0x64);
    }
    __host__ __device__ __forceinline__ void emit16(uint16_t v) {
        emit8((uint8_t)(v & 0xFF));
        emit8((uint8_t)((v >> 8) & 0xFF));
    }
    __host__ __device__ __forceinline__ void emit32(uint32_t v) {
        emit8((uint8_t)(v & 0xFF));
        emit8((uint8_t)((v >> 8) & 0xFF));
        emit8((uint8_t)((v >> 16) & 0xFF));
        emit8((uint8_t)((v >> 24) & 0xFF));
    }
    __device__ __forceinline__ void emit64(uint64_t v) {
        emit32((uint32_t)(v & 0xFFFFFFFFULL));
        emit32((uint32_t)(v >> 32));
    }
    __device__ __forceinline__ void patch32(uint32_t at, uint32_t v) {
        if (at + 4 <= cap) {
            buf[at]     = (uint8_t)(v & 0xFF);
            buf[at + 1] = (uint8_t)((v >> 8) & 0xFF);
            buf[at + 2] = (uint8_t)((v >> 16) & 0xFF);
            buf[at + 3] = (uint8_t)((v >> 24) & 0xFF);
        }
    }
    __device__ __forceinline__ bool try_get_single_imm(uint32_t, int64_t&) const { return false; }
    __device__ __forceinline__ bool try_pop_rax_load(uint32_t) { return false; }
    __device__ __forceinline__ void add_reloc(uint32_t off, uint32_t target_id, int32_t addend, uint8_t type, uint8_t tkind) {
        if (num_relocs < max_relocs) {
            relocs[num_relocs] = {off, target_id, addend, type, tkind};
        } else {
            overflow = true;
        }
        num_relocs++;
    }

    __host__ __device__ __forceinline__ void rex(bool w, uint8_t r, uint8_t x, uint8_t b) {
        uint8_t v = 0x40 | (w ? 8 : 0) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3);
        if (v != 0x40) emit8(v);
    }
    __host__ __device__ __forceinline__ void rex_force(bool w, uint8_t r, uint8_t x, uint8_t b) {
        uint8_t v = 0x40 | (w ? 8 : 0) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3);
        emit8(v);
    }
    __host__ __device__ __forceinline__ void modrm(uint8_t mod, uint8_t reg, uint8_t rm) {
        emit8((uint8_t)((mod << 6) | ((reg & 7) << 3) | (rm & 7)));
    }
    __host__ __device__ __forceinline__ void sib(uint8_t scale, uint8_t idx, uint8_t base) {
        emit8((uint8_t)((scale << 6) | ((idx & 7) << 3) | (base & 7)));
    }

    // RSP as the SIB index means no index (R12 uses the same low bits with REX.X).
    __host__ __device__ __forceinline__ void emit_mem_disp(uint8_t reg_field, uint8_t base, int32_t disp,
                                                            uint8_t index = RSP, uint8_t scale = 0) {
        bool has_sib = index != RSP || (base & 7) == 4;
        // Mod 00 with RBP/R13 would drop the base, so use a zero disp8 instead.
        uint8_t mod = (disp == 0 && (base & 7) != 5) ? 0 : (disp >= -128 && disp <= 127 ? 1 : 2);
        modrm(mod, reg_field, has_sib ? 4 : base);
        if (has_sib) sib(scale, index, base);
        if (mod == 1) emit8((uint8_t)disp);
        if (mod == 2) emit32((uint32_t)disp);
    }

    // ---- Basic control / stack ----
    __device__ __forceinline__ void nop() { emit8(0x90); }
    __host__ __device__ __forceinline__ void ud2() { emit8(0x0F); emit8(0x0B); }
    __device__ __forceinline__ void asm_barrier() {}
    __device__ __forceinline__ void inline_asm(uint32_t, uint32_t) {}
    __device__ __forceinline__ void clabel(uint32_t, uint32_t, uint32_t = 0) {}
    __device__ __forceinline__ void ret() { emit8(0xC3); }
    __device__ __forceinline__ void leave() { emit8(0xC9); }
    __device__ __forceinline__ void push(uint8_t r) { if (r >= 8) emit8(0x41); emit8(0x50 + (r & 7)); }
    __device__ __forceinline__ void pop(uint8_t r)  { if (r >= 8) emit8(0x41); emit8(0x58 + (r & 7)); }

    // ---- Data movement ----
    __device__ __forceinline__ void mov_rr64(uint8_t dst, uint8_t src) {
        rex(true, src, 0, dst); emit8(0x89); modrm(3, src, dst);
    }
    __device__ __forceinline__ void mov_rr32(uint8_t dst, uint8_t src) {
        rex(false, src, 0, dst); emit8(0x89); modrm(3, src, dst);
    }
    __device__ __forceinline__ void mov_ri64(uint8_t dst, uint64_t imm) {
        if (imm == 0) {
            // xor r32, r32 (zero-extends to 64-bit!)
            rex(false, dst, 0, dst); emit8(0x31); modrm(3, dst, dst);
        } else if (imm <= 0x7FFFFFFFULL) {
            // mov r32, imm32 (zero-extends!)
            rex(false, 0, 0, dst); emit8(0xB8 + (dst & 7)); emit32((uint32_t)imm);
        } else if ((int64_t)imm >= -2147483648LL && (int64_t)imm <= 2147483647LL) {
            // mov r/m64, sign-ext imm32
            rex(true, 0, 0, dst); emit8(0xC7); modrm(3, 0, dst); emit32((uint32_t)(int32_t)imm);
        } else {
            rex(true, 0, 0, dst); emit8(0xB8 + (dst & 7)); emit64(imm);
        }
    }
    __device__ __forceinline__ void mov_ri32(uint8_t dst, uint32_t imm) {
        if (imm == 0) { rex(false, dst, 0, dst); emit8(0x31); modrm(3, dst, dst); }
        else { rex(false, 0, 0, dst); emit8(0xB8 + (dst & 7)); emit32(imm); }
    }

    // Loads from [base + disp]
    __device__ __forceinline__ void mov_rm64(uint8_t dst, uint8_t base, int32_t disp) {
        rex(true, dst, 0, base); emit8(0x8B); emit_mem_disp(dst, base, disp);
    }
    __device__ __forceinline__ void mov_rm32(uint8_t dst, uint8_t base, int32_t disp) {
        rex(false, dst, 0, base); emit8(0x8B); emit_mem_disp(dst, base, disp);
    }
    __device__ __forceinline__ void movsxd_rm(uint8_t dst, uint8_t base, int32_t disp) {
        rex(true, dst, 0, base); emit8(0x63); emit_mem_disp(dst, base, disp);
    }
    __device__ __forceinline__ void movsx_rm8(uint8_t dst, uint8_t base, int32_t disp) {
        rex(true, dst, 0, base); emit8(0x0F); emit8(0xBE); emit_mem_disp(dst, base, disp);
    }
    __device__ __forceinline__ void movzx_rm8(uint8_t dst, uint8_t base, int32_t disp) {
        rex(false, dst, 0, base); emit8(0x0F); emit8(0xB6); emit_mem_disp(dst, base, disp);
    }
    __device__ __forceinline__ void movsx_rm16(uint8_t dst, uint8_t base, int32_t disp) {
        rex(true, dst, 0, base); emit8(0x0F); emit8(0xBF); emit_mem_disp(dst, base, disp);
    }
    __device__ __forceinline__ void movzx_rm16(uint8_t dst, uint8_t base, int32_t disp) {
        rex(false, dst, 0, base); emit8(0x0F); emit8(0xB7); emit_mem_disp(dst, base, disp);
    }

    // Stores to [base + disp]
    __device__ __forceinline__ void mov_mr64(uint8_t base, int32_t disp, uint8_t src) {
        rex(true, src, 0, base); emit8(0x89); emit_mem_disp(src, base, disp);
    }
    __device__ __forceinline__ void mov_mr32(uint8_t base, int32_t disp, uint8_t src) {
        rex(false, src, 0, base); emit8(0x89); emit_mem_disp(src, base, disp);
    }
    __device__ __forceinline__ void mov_mr16(uint8_t base, int32_t disp, uint8_t src) {
        emit8(0x66); rex(false, src, 0, base); emit8(0x89); emit_mem_disp(src, base, disp);
    }
    __device__ __forceinline__ void mov_mr8(uint8_t base, int32_t disp, uint8_t src) {
        if (src >= 4 || base >= 8) rex_force(false, src, 0, base);
        emit8(0x88); emit_mem_disp(src, base, disp);
    }

    // Register sign/zero extensions
    __device__ __forceinline__ void movsx_rr8(uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src); emit8(0x0F); emit8(0xBE); modrm(3, dst, src);
    }
    __device__ __forceinline__ void movzx_rr8(uint8_t dst, uint8_t src) {
        if (src >= 4 || dst >= 8) rex_force(false, dst, 0, src);
        emit8(0x0F); emit8(0xB6); modrm(3, dst, src);
    }
    __device__ __forceinline__ void movsx_rr16(uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src); emit8(0x0F); emit8(0xBF); modrm(3, dst, src);
    }
    __device__ __forceinline__ void movzx_rr16(uint8_t dst, uint8_t src) {
        rex(false, dst, 0, src); emit8(0x0F); emit8(0xB7); modrm(3, dst, src);
    }
    __device__ __forceinline__ void movsxd_rr(uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src); emit8(0x63); modrm(3, dst, src);
    }

    // LEA
    __device__ __forceinline__ void lea(uint8_t dst, uint8_t base, int32_t disp, uint32_t = 0) {
        rex(true, dst, 0, base); emit8(0x8D); emit_mem_disp(dst, base, disp);
    }
    // RIP-relative LEA (for local symbols / .rodata / .data / .bss)
    __device__ __forceinline__ void lea_rip_reloc(uint8_t dst, uint32_t target_id, int32_t addend, uint8_t tkind) {
        rex(true, dst, 0, 0); emit8(0x8D); modrm(0, dst, 5);
        add_reloc(pos, target_id, addend - 4, R_X86_64_PC32, tkind);
        emit32(0);
    }
    // RIP-relative GOT load (PIE-safe address of external symbol!)
    __device__ __forceinline__ void mov_rip_got(uint8_t dst, uint32_t sym_id) {
        rex(true, dst, 0, 0); emit8(0x8B); modrm(0, dst, 5);
        add_reloc(pos, sym_id, -4, R_X86_64_GOTPCREL, REL_SYM);
        emit32(0);
    }
    // -mcmodel=kernel absolute sign-extended 32-bit symbol address: `movq $sym, %dst` (R_X86_64_32S)
    __device__ __forceinline__ void mov_sym_32s(uint8_t dst, uint32_t sym_id) {
        rex(true, 0, 0, dst); emit8(0xC7); modrm(3, 0, dst);
        add_reloc(pos, sym_id, 0, R_X86_64_32S, REL_SYM);
        emit32(0);
    }

    // ---- Integer ALU (64-bit & 32-bit) ----
    __host__ __device__ __forceinline__ void alu_rr64(uint8_t op, uint8_t dst, uint8_t src) {
        rex(true, src, 0, dst); emit8(op); modrm(3, src, dst);
    }
    __host__ __device__ __forceinline__ void alu_rr32(uint8_t op, uint8_t dst, uint8_t src) {
        rex(false, src, 0, dst); emit8(op); modrm(3, src, dst);
    }
    __host__ __device__ __forceinline__ void alu_ri64(uint8_t ext, uint8_t dst, int32_t imm) {
        rex(true, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { emit8(0x83); modrm(3, ext, dst); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x81); modrm(3, ext, dst); emit32((uint32_t)imm); }
    }
    __host__ __device__ __forceinline__ void alu_ri32(uint8_t ext, uint8_t dst, int32_t imm) {
        rex(false, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { emit8(0x83); modrm(3, ext, dst); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x81); modrm(3, ext, dst); emit32((uint32_t)imm); }
    }

    __device__ __forceinline__ void add_rr64(uint8_t d, uint8_t s) { alu_rr64(0x01, d, s); }
    __device__ __forceinline__ void sub_rr64(uint8_t d, uint8_t s) { alu_rr64(0x29, d, s); }
    __device__ __forceinline__ void and_rr64(uint8_t d, uint8_t s) { alu_rr64(0x21, d, s); }
    __device__ __forceinline__ void or_rr64(uint8_t d, uint8_t s)  { alu_rr64(0x09, d, s); }
    __device__ __forceinline__ void xor_rr64(uint8_t d, uint8_t s) { alu_rr64(0x31, d, s); }
    __device__ __forceinline__ void cmp_rr64(uint8_t d, uint8_t s) { alu_rr64(0x39, d, s); }
    __device__ __forceinline__ void test_rr64(uint8_t d, uint8_t s){ alu_rr64(0x85, d, s); }

    __device__ __forceinline__ void add_rr32(uint8_t d, uint8_t s) { alu_rr32(0x01, d, s); }
    __device__ __forceinline__ void sub_rr32(uint8_t d, uint8_t s) { alu_rr32(0x29, d, s); }
    __device__ __forceinline__ void and_rr32(uint8_t d, uint8_t s) { alu_rr32(0x21, d, s); }
    __device__ __forceinline__ void or_rr32(uint8_t d, uint8_t s)  { alu_rr32(0x09, d, s); }
    __device__ __forceinline__ void xor_rr32(uint8_t d, uint8_t s) { alu_rr32(0x31, d, s); }
    __device__ __forceinline__ void cmp_rr32(uint8_t d, uint8_t s) { alu_rr32(0x39, d, s); }
    __device__ __forceinline__ void test_rr32(uint8_t d, uint8_t s){ alu_rr32(0x85, d, s); }

    __device__ __forceinline__ void add_ri64(uint8_t d, int32_t imm) { alu_ri64(0, d, imm); }
    __device__ __forceinline__ void or_ri64(uint8_t d, int32_t imm)  { alu_ri64(1, d, imm); }
    __device__ __forceinline__ void and_ri64(uint8_t d, int32_t imm) { alu_ri64(4, d, imm); }
    __device__ __forceinline__ void sub_ri64(uint8_t d, int32_t imm) { alu_ri64(5, d, imm); }
    __device__ __forceinline__ void xor_ri64(uint8_t d, int32_t imm) { alu_ri64(6, d, imm); }
    __device__ __forceinline__ void cmp_ri64(uint8_t d, int32_t imm) { alu_ri64(7, d, imm); }
    __device__ __forceinline__ void add_ri32(uint8_t d, int32_t imm) { alu_ri32(0, d, imm); }
    __device__ __forceinline__ void or_ri32(uint8_t d, int32_t imm)  { alu_ri32(1, d, imm); }
    __device__ __forceinline__ void and_ri32(uint8_t d, int32_t imm) { alu_ri32(4, d, imm); }
    __device__ __forceinline__ void sub_ri32(uint8_t d, int32_t imm) { alu_ri32(5, d, imm); }
    __device__ __forceinline__ void xor_ri32(uint8_t d, int32_t imm) { alu_ri32(6, d, imm); }
    __device__ __forceinline__ void cmp_ri32(uint8_t d, int32_t imm) { alu_ri32(7, d, imm); }

    __device__ __forceinline__ void imul_rr64(uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src); emit8(0x0F); emit8(0xAF); modrm(3, dst, src);
    }
    __device__ __forceinline__ void imul_rr32(uint8_t dst, uint8_t src) {
        rex(false, dst, 0, src); emit8(0x0F); emit8(0xAF); modrm(3, dst, src);
    }
    __device__ __forceinline__ void imul_rri64(uint8_t dst, uint8_t src, int32_t imm) {
        rex(true, dst, 0, src);
        if (imm >= -128 && imm <= 127) { emit8(0x6B); modrm(3, dst, src); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x69); modrm(3, dst, src); emit32((uint32_t)imm); }
    }

    __device__ __forceinline__ void cqo() { emit8(0x48); emit8(0x99); }
    __device__ __forceinline__ void cdq() { emit8(0x99); }
    __device__ __forceinline__ void idiv64(uint8_t r) { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 7, r); }
    __device__ __forceinline__ void div64(uint8_t r)  { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 6, r); }
    __device__ __forceinline__ void mul64(uint8_t r)  { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 4, r); }
    __device__ __forceinline__ void idiv32(uint8_t r) { rex(false, 0, 0, r); emit8(0xF7); modrm(3, 7, r); }
    __device__ __forceinline__ void div32(uint8_t r)  { rex(false, 0, 0, r); emit8(0xF7); modrm(3, 6, r); }
    __device__ __forceinline__ void neg64(uint8_t r)  { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 3, r); }
    __device__ __forceinline__ void not64(uint8_t r)  { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 2, r); }
    __device__ __forceinline__ void neg32(uint8_t r)  { rex(false, 0, 0, r); emit8(0xF7); modrm(3, 3, r); }
    __device__ __forceinline__ void not32(uint8_t r)  { rex(false, 0, 0, r); emit8(0xF7); modrm(3, 2, r); }

    // Shifts by CL or imm8
    __device__ __forceinline__ void shift_cl64(uint8_t ext, uint8_t d) { rex(true, 0, 0, d); emit8(0xD3); modrm(3, ext, d); }
    __device__ __forceinline__ void shift_cl32(uint8_t ext, uint8_t d) { rex(false, 0, 0, d); emit8(0xD3); modrm(3, ext, d); }
    __host__ __device__ __forceinline__ void shift_i64(uint8_t ext, uint8_t d, uint8_t imm) { rex(true, 0, 0, d); emit8(0xC1); modrm(3, ext, d); emit8(imm); }
    __host__ __device__ __forceinline__ void shift_i32(uint8_t ext, uint8_t d, uint8_t imm) { rex(false, 0, 0, d); emit8(0xC1); modrm(3, ext, d); emit8(imm); }
    __device__ __forceinline__ void shl_cl64(uint8_t d) { shift_cl64(4, d); }
    __device__ __forceinline__ void shr_cl64(uint8_t d) { shift_cl64(5, d); }
    __device__ __forceinline__ void sar_cl64(uint8_t d) { shift_cl64(7, d); }
    __device__ __forceinline__ void shl_cl32(uint8_t d) { shift_cl32(4, d); }
    __device__ __forceinline__ void shr_cl32(uint8_t d) { shift_cl32(5, d); }
    __device__ __forceinline__ void sar_cl32(uint8_t d) { shift_cl32(7, d); }
    __device__ __forceinline__ void shl_i64(uint8_t d, uint8_t i) { shift_i64(4, d, i); }
    __device__ __forceinline__ void shr_i64(uint8_t d, uint8_t i) { shift_i64(5, d, i); }
    __device__ __forceinline__ void sar_i64(uint8_t d, uint8_t i) { shift_i64(7, d, i); }

    // Shared by GPU lowering and the host assemblers. Opcode and Op are dependent
    // because gpu_ir.cuh defines IrOpcode and IrOp after including this encoder.
    template <typename Opcode, typename Op>
    __host__ __device__ __forceinline__ void emit_extended_ir(const Op& o) {
        int32_t d = (int32_t)o.imm;
        switch (o.op) {
            case Opcode::IR_ADC_RR64: alu_rr64(0x11, o.r1, o.r2); return;
            case Opcode::IR_ADC_RR32: alu_rr32(0x11, o.r1, o.r2); return;
            case Opcode::IR_ADC_RI64: alu_ri64(2, o.r1, d); return;
            case Opcode::IR_ADC_RI32: alu_ri32(2, o.r1, d); return;
            case Opcode::IR_TEST_RI32: case Opcode::IR_TEST_RI64: {
                // Only ZF is observed. A low-byte mask needs no imm32.
                bool byte=(uint32_t)d<=255;
                if (byte && o.r1>=4) rex_force(false,0,0,o.r1);
                else rex(o.op==Opcode::IR_TEST_RI64 && !byte,0,0,o.r1);
                if (o.r1==RAX) emit8(byte ? 0xA8 : 0xA9);
                else { emit8(byte ? 0xF6 : 0xF7); modrm(3,0,o.r1); }
                if (byte) emit8((uint8_t)d); else emit32((uint32_t)d);
                return;
            }
            case Opcode::IR_SHL_I32: shift_i32(4, o.r1, o.r2); return;
            case Opcode::IR_SHR_I32: shift_i32(5, o.r1, o.r2); return;
            case Opcode::IR_SAR_I32: shift_i32(7, o.r1, o.r2); return;
            case Opcode::IR_ROL_I64:  shift_i64(0, o.r1, o.r2); return;
            case Opcode::IR_CMOV64: case Opcode::IR_CMOV32:
                rex(o.op == Opcode::IR_CMOV64, o.r1, 0, o.r2);
                emit8(0x0F); emit8(0x40 | (o.aux & 15)); modrm(3, o.r1, o.r2);
                return;
            case Opcode::IR_TZCNT32: case Opcode::IR_TZCNT64:
            case Opcode::IR_LZCNT32: case Opcode::IR_LZCNT64:
                emit8(0xF3);
                rex(o.op == Opcode::IR_TZCNT64 || o.op == Opcode::IR_LZCNT64, o.r1, 0, o.r2);
                emit8(0x0F); emit8(o.op == Opcode::IR_TZCNT32 || o.op == Opcode::IR_TZCNT64 ? 0xBC : 0xBD);
                modrm(3, o.r1, o.r2); return;
            case Opcode::IR_MOVDQU_XM: case Opcode::IR_MOVDQU_MX: {
                bool read=o.op==Opcode::IR_MOVDQU_XM;
                uint8_t x=read ? o.r1 : o.r2, base=read ? o.r2 : o.r1;
                emit8(0xf3); rex(false,x,0,base); emit8(0x0f); emit8(read ? 0x6f : 0x7f);
                emit_mem_disp(x,base,d); return;
            }
            case Opcode::IR_PSHUFLW: case Opcode::IR_PSHUFD:
                sse_rr(o.op==Opcode::IR_PSHUFLW ? 0xf2 : 0x66,0x70,o.r1,o.r2);
                emit8((uint8_t)d); return;
            case Opcode::IR_PSUBUSW: sse_rr(0x66,0xd9,o.r1,o.r2); return;
            case Opcode::IR_PSADBW: sse_rr(0x66,0xf6,o.r1,o.r2); return;
            case Opcode::IR_PMADDWD: sse_rr(0x66,0xf5,o.r1,o.r2); return;
            case Opcode::IR_PUNPCKLBW: sse_rr(0x66,0x60,o.r1,o.r2); return;
            case Opcode::IR_PUNPCKHBW: sse_rr(0x66,0x68,o.r1,o.r2); return;
            case Opcode::IR_PADDW: sse_rr(0x66,0xfd,o.r1,o.r2); return;
            case Opcode::IR_PADDD: sse_rr(0x66,0xfe,o.r1,o.r2); return;
            case Opcode::IR_PADDQ: sse_rr(0x66,0xd4,o.r1,o.r2); return;
            case Opcode::IR_SIMD_RR: case Opcode::IR_SIMD_MEM: {
                uint8_t prefix=(uint8_t)(o.aux>>8), opcode=(uint8_t)o.aux;
                if (o.op==Opcode::IR_SIMD_RR) {
                    sse_rr(prefix,opcode,o.r1,o.r2);
                    if (opcode==0x70 || opcode==0xc6) emit8((uint8_t)d);
                } else {
                    unsigned tag=(o.aux>>16)&31;
                    uint8_t index=tag ? tag-1 : RSP;
                    if (prefix) emit8(prefix);
                    rex(false,o.r1,index,o.r2); emit8(0x0f); emit8(opcode);
                    emit_mem_disp(o.r1,o.r2,d,index,(o.aux>>21)&3);
                }
                return;
            }
            case Opcode::IR_XMEM: break;
            default: ud2(); return;
        }

        uint8_t tag = (o.aux >> 8) & 31;
        uint8_t index = tag ? tag - 1 : RSP;
        uint8_t scale = tag ? (o.aux >> 13) & 3 : 0;
        uint8_t sub = (uint8_t)o.aux;
        if (sub >= XM_CMPI8 && sub <= XM_STORE64) {
            bool compare = sub < XM_TEST8, test = !compare && sub < XM_STORE8;
            uint8_t width = sub - (compare ? XM_CMPI8 : test ? XM_TEST8 : XM_STORE8);
            int32_t value = (int32_t)(o.imm >> 32);
            bool short_imm = compare && width && value == (int8_t)value;
            if (width == 1) emit8(0x66);
            rex(width == 3, 0, index, o.r2);
            if (test) emit8(width ? 0xF7 : 0xF6);
            else if (compare) emit8(!width ? 0x80 : short_imm ? 0x83 : 0x81);
            else emit8(width ? 0xC7 : 0xC6);
            emit_mem_disp(compare ? 7 : 0, o.r2, d, index, scale);
            if (!width || short_imm) emit8((uint8_t)value);
            else if (width == 1) emit16((uint16_t)value);
            else emit32((uint32_t)value);
            return;
        }

        // XMEM always places the data register in ModR/M.reg, even on stores.
        // For ALU ops use the reg <- r/m direction (including CMP reg - mem).
        bool wide;
        uint16_t opcode;
        switch ((uint8_t)o.aux) {
            case Opcode::IR_LEA:        wide = true;  opcode = 0x8D; break;
            case Opcode::IR_MOV_RM64:   wide = true;  opcode = 0x8B; break;
            case Opcode::IR_MOV_RM32:   wide = false; opcode = 0x8B; break;
            case Opcode::IR_MOV_MR64:   wide = true;  opcode = 0x89; break;
            case Opcode::IR_MOV_MR32:   wide = false; opcode = 0x89; break;
            case Opcode::IR_MOV_MR16:   emit8(0x66); wide = false; opcode = 0x89; break;
            case Opcode::IR_MOV_MR8:    wide = false; opcode = 0x88; break;
            case Opcode::IR_MOVSXD_RM:  wide = true;  opcode = 0x63; break;
            case Opcode::IR_MOVSX_RM8:  wide = true;  opcode = 0x0FBE; break;
            case Opcode::IR_MOVSX_RM16: wide = true;  opcode = 0x0FBF; break;
            case Opcode::IR_MOVZX_RM8:  wide = false; opcode = 0x0FB6; break;
            case Opcode::IR_MOVZX_RM16: wide = false; opcode = 0x0FB7; break;
            case Opcode::IR_ADD_RR64:   wide = true;  opcode = 0x03; break;
            case Opcode::IR_ADD_RR32:   wide = false; opcode = 0x03; break;
            case Opcode::IR_ADC_RR64:   wide = true;  opcode = 0x13; break;
            case Opcode::IR_ADC_RR32:   wide = false; opcode = 0x13; break;
            case Opcode::IR_SUB_RR64:   wide = true;  opcode = 0x2B; break;
            case Opcode::IR_SUB_RR32:   wide = false; opcode = 0x2B; break;
            case Opcode::IR_AND_RR64:   wide = true;  opcode = 0x23; break;
            case Opcode::IR_AND_RR32:   wide = false; opcode = 0x23; break;
            case Opcode::IR_OR_RR64:    wide = true;  opcode = 0x0B; break;
            case Opcode::IR_OR_RR32:    wide = false; opcode = 0x0B; break;
            case Opcode::IR_XOR_RR64:   wide = true;  opcode = 0x33; break;
            case Opcode::IR_XOR_RR32:   wide = false; opcode = 0x33; break;
            case Opcode::IR_CMP_RR64:   wide = true;  opcode = 0x3B; break;
            case Opcode::IR_CMP_RR32:   wide = false; opcode = 0x3B; break;
            case Opcode::IR_IMUL_RR64:  wide = true;  opcode = 0x0FAF; break;
            case Opcode::IR_IMUL_RR32:  wide = false; opcode = 0x0FAF; break;
            case XM_CMP8:               wide = false; opcode = 0x3A; break;
            case XM_CMP16: emit8(0x66); wide = false; opcode = 0x3B; break;
            default: ud2(); return;
        }
        if ((sub == XM_CMP8 || sub == Opcode::IR_MOV_MR8) && o.r1 >= 4) rex_force(false, o.r1, index, o.r2);
        else rex(wide, o.r1, index, o.r2);
        if (opcode > 0xFF) emit8((uint8_t)(opcode >> 8));
        emit8((uint8_t)opcode);
        emit_mem_disp(o.r1, o.r2, d, index, scale);
    }

    // SetCC + zero extend to RAX/dst
    __device__ __forceinline__ void setcc(uint8_t cc, uint8_t dst) {
        if (dst >= 4) rex_force(false, 0, 0, dst);
        emit8(0x0F); emit8(0x90 + cc); modrm(3, 0, dst);
        movzx_rr8(dst, dst);
    }

    // ---- Branches & Calls ----
    // Returns patch offset of the 32-bit displacement
    __device__ __forceinline__ uint32_t jmp_rel32(int32_t disp = 0) {
        emit8(0xE9); uint32_t at = pos; emit32((uint32_t)disp); return at;
    }
    __device__ __forceinline__ uint32_t jcc_rel32(uint8_t cc, int32_t disp = 0) {
        emit8(0x0F); emit8(0x80 + cc); uint32_t at = pos; emit32((uint32_t)disp); return at;
    }
    __device__ __forceinline__ void patch_branch(uint32_t disp_at, uint32_t target_pos) {
        int32_t rel = (int32_t)target_pos - (int32_t)(disp_at + 4);
        patch32(disp_at, (uint32_t)rel);
    }
    __device__ __forceinline__ void call_sym(uint32_t sym_id, bool tail=false) {
        emit8(tail ? 0xE9 : 0xE8);
        add_reloc(pos, sym_id, -4, R_X86_64_PLT32, REL_SYM);
        emit32(0);
    }
    __device__ __forceinline__ void call_r64(uint8_t r) {
        rex(false, 0, 0, r); emit8(0xFF); modrm(3, 2, r);
    }

    // Block memory copy / fill (uses RDI, RSI, RCX)
    __device__ __forceinline__ void rep_movsb() { emit8(0xF3); emit8(0xA4); }
    __device__ __forceinline__ void rep_stosb() { emit8(0xF3); emit8(0xAA); }

    // Bit builtins
    __device__ __forceinline__ void bswap32(uint8_t r) { rex(false, 0, 0, r); emit8(0x0F); emit8(0xC8 + (r & 7)); }
    __device__ __forceinline__ void bswap64(uint8_t r) { rex(true,  0, 0, r); emit8(0x0F); emit8(0xC8 + (r & 7)); }
    __device__ __forceinline__ void bsr32(uint8_t d, uint8_t s) { rex(false, d, 0, s); emit8(0x0F); emit8(0xBD); modrm(3, d, s); }
    __device__ __forceinline__ void bsr64(uint8_t d, uint8_t s) { rex(true,  d, 0, s); emit8(0x0F); emit8(0xBD); modrm(3, d, s); }
    __device__ __forceinline__ void bsf32(uint8_t d, uint8_t s) { rex(false, d, 0, s); emit8(0x0F); emit8(0xBC); modrm(3, d, s); }
    __device__ __forceinline__ void bsf64(uint8_t d, uint8_t s) { rex(true,  d, 0, s); emit8(0x0F); emit8(0xBC); modrm(3, d, s); }
    __device__ __forceinline__ void popcnt32(uint8_t d, uint8_t s) { emit8(0xF3); rex(false, d, 0, s); emit8(0x0F); emit8(0xB8); modrm(3, d, s); }
    __device__ __forceinline__ void popcnt64(uint8_t d, uint8_t s) { emit8(0xF3); rex(true,  d, 0, s); emit8(0x0F); emit8(0xB8); modrm(3, d, s); }

    // ---- SSE2 Scalar Floating Point (float = 0xF3, double = 0xF2) ----
    __host__ __device__ __forceinline__ void sse_rr(uint8_t pfx, uint8_t op, uint8_t dst, uint8_t src) {
        if (pfx) emit8(pfx);
        rex(false, dst, 0, src); emit8(0x0F); emit8(op); modrm(3, dst, src);
    }
    __device__ __forceinline__ void movsd_rr(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x10, d, s); }
    __device__ __forceinline__ void movss_rr(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x10, d, s); }
    __device__ __forceinline__ void movsd_xm(uint8_t d, uint8_t base, int32_t disp) {
        emit8(0xF2); rex(false, d, 0, base); emit8(0x0F); emit8(0x10); emit_mem_disp(d, base, disp);
    }
    __device__ __forceinline__ void movsd_mx(uint8_t base, int32_t disp, uint8_t s) {
        emit8(0xF2); rex(false, s, 0, base); emit8(0x0F); emit8(0x11); emit_mem_disp(s, base, disp);
    }
    __device__ __forceinline__ void movss_xm(uint8_t d, uint8_t base, int32_t disp) {
        emit8(0xF3); rex(false, d, 0, base); emit8(0x0F); emit8(0x10); emit_mem_disp(d, base, disp);
    }
    __device__ __forceinline__ void movss_mx(uint8_t base, int32_t disp, uint8_t s) {
        emit8(0xF3); rex(false, s, 0, base); emit8(0x0F); emit8(0x11); emit_mem_disp(s, base, disp);
    }
    __device__ __forceinline__ void movq_xr(uint8_t xd, uint8_t rs) {
        emit8(0x66); rex(true, xd, 0, rs); emit8(0x0F); emit8(0x6E); modrm(3, xd, rs);
    }
    __device__ __forceinline__ void movq_rx(uint8_t rd, uint8_t xs) {
        emit8(0x66); rex(true, xs, 0, rd); emit8(0x0F); emit8(0x7E); modrm(3, xs, rd);
    }
    __device__ __forceinline__ void movd_xr(uint8_t xd, uint8_t rs) {
        emit8(0x66); rex(false, xd, 0, rs); emit8(0x0F); emit8(0x6E); modrm(3, xd, rs);
    }
    __device__ __forceinline__ void movd_rx(uint8_t rd, uint8_t xs) {
        emit8(0x66); rex(false, xs, 0, rd); emit8(0x0F); emit8(0x7E); modrm(3, xs, rd);
    }
    __device__ __forceinline__ void addsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x58, d, s); }
    __device__ __forceinline__ void subsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5C, d, s); }
    __device__ __forceinline__ void mulsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x59, d, s); }
    __device__ __forceinline__ void divsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5E, d, s); }
    __device__ __forceinline__ void addss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x58, d, s); }
    __device__ __forceinline__ void subss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5C, d, s); }
    __device__ __forceinline__ void mulss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x59, d, s); }
    __device__ __forceinline__ void divss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5E, d, s); }
    __device__ __forceinline__ void ucomisd(uint8_t d, uint8_t s) { sse_rr(0x66, 0x2E, d, s); }
    __device__ __forceinline__ void ucomiss(uint8_t d, uint8_t s) { sse_rr(0x00, 0x2E, d, s); }
    __device__ __forceinline__ void pxor_xx(uint8_t d, uint8_t s) { sse_rr(0x66, 0xEF, d, s); }
    __device__ __forceinline__ void cvtss2sd(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5A, d, s); }
    __device__ __forceinline__ void cvtsd2ss(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5A, d, s); }
    __device__ __forceinline__ void cvtsi2sd64(uint8_t xd, uint8_t rs) {
        emit8(0xF2); rex(true, xd, 0, rs); emit8(0x0F); emit8(0x2A); modrm(3, xd, rs);
    }
    __device__ __forceinline__ void cvtsi2ss64(uint8_t xd, uint8_t rs) {
        emit8(0xF3); rex(true, xd, 0, rs); emit8(0x0F); emit8(0x2A); modrm(3, xd, rs);
    }
    __device__ __forceinline__ void cvttsd2si64(uint8_t rd, uint8_t xs) {
        emit8(0xF2); rex(true, rd, 0, xs); emit8(0x0F); emit8(0x2C); modrm(3, rd, xs);
    }
    __device__ __forceinline__ void cvttss2si64(uint8_t rd, uint8_t xs) {
        emit8(0xF3); rex(true, rd, 0, xs); emit8(0x0F); emit8(0x2C); modrm(3, rd, xs);
    }
    __device__ __forceinline__ void raw_bytes(const uint8_t* b, uint8_t n) {
        for (uint8_t i = 0; i < n; i++) emit8(b[i]);
    }
};
