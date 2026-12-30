#pragma once
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"

enum IrOpcode : uint8_t {
    IR_NOP = 0,
    IR_UD2,
    IR_RET,
    IR_LEAVE,
    IR_PUSH,
    IR_POP,
    IR_MOV_RR64,
    IR_MOV_RR32,
    IR_MOV_RI64,
    IR_MOV_RI32,
    IR_MOV_RM64,
    IR_MOV_RM32,
    IR_MOVSXD_RM,
    IR_MOVSX_RM8,
    IR_MOVZX_RM8,
    IR_MOVSX_RM16,
    IR_MOVZX_RM16,
    IR_MOV_MR64,
    IR_MOV_MR32,
    IR_MOV_MR16,
    IR_MOV_MR8,
    IR_MOVSX_RR8,
    IR_MOVZX_RR8,
    IR_MOVSX_RR16,
    IR_MOVZX_RR16,
    IR_MOVSXD_RR,
    IR_LEA,
    IR_LEA_RIP_RELOC,
    IR_MOV_RIP_GOT,
    IR_MOV_SYM_32S,
    IR_ADD_RR64, IR_SUB_RR64, IR_AND_RR64, IR_OR_RR64, IR_XOR_RR64, IR_CMP_RR64, IR_TEST_RR64,
    IR_ADD_RR32, IR_SUB_RR32, IR_AND_RR32, IR_OR_RR32, IR_XOR_RR32, IR_CMP_RR32, IR_TEST_RR32,
    IR_ADD_RI64, IR_OR_RI64,  IR_AND_RI64, IR_SUB_RI64, IR_XOR_RI64, IR_CMP_RI64,
    IR_ADD_RI32, IR_OR_RI32,  IR_AND_RI32, IR_SUB_RI32, IR_XOR_RI32, IR_CMP_RI32,
    IR_IMUL_RR64, IR_IMUL_RR32, IR_IMUL_RRI64,
    IR_CQO, IR_CDQ, IR_IDIV64, IR_DIV64, IR_MUL64, IR_IDIV32, IR_DIV32,
    IR_NEG64, IR_NOT64, IR_NEG32, IR_NOT32,
    IR_SHL_CL64, IR_SHR_CL64, IR_SAR_CL64,
    IR_SHL_CL32, IR_SHR_CL32, IR_SAR_CL32,
    IR_SHL_I64,  IR_SHR_I64,  IR_SAR_I64,
    IR_SETCC,
    IR_JMP,          // target_ir_idx in imm
    IR_JCC,          // r1 = cc, target_ir_idx in imm
    IR_CASE,         // dense dispatch: imm = target, aux = index, r1 = last entry
    IR_CALL_SYM,     // imm = sym_id; r1 = 1 for final-image SysV tail jump
    IR_CALL_R64,     // r1 = reg
    IR_REP_MOVSB,
    IR_REP_STOSB,
    IR_BSWAP32, IR_BSWAP64, IR_BSR32, IR_BSR64, IR_BSF32, IR_BSF64, IR_POPCNT32, IR_POPCNT64,
    // SSE2 scalar FP
    IR_MOVSD_RR, IR_MOVSS_RR,
    IR_MOVSD_XM, IR_MOVSD_MX, IR_MOVSS_XM, IR_MOVSS_MX,
    IR_MOVQ_XR,  IR_MOVQ_RX,  IR_MOVD_XR,  IR_MOVD_RX,
    IR_ADDSD, IR_SUBSD, IR_MULSD, IR_DIVSD,
    IR_ADDSS, IR_SUBSS, IR_MULSS, IR_DIVSS,
    IR_UCOMISD, IR_UCOMISS, IR_PXOR_XX,
    IR_CVTSS2SD, IR_CVTSD2SS,
    IR_CVTSI2SD64, IR_CVTSI2SS64, IR_CVTTSD2SI64, IR_CVTTSS2SI64,
    // Frame placeholder (patched with aligned frame size!)
    IR_PROLOGUE_SUB_RSP,
    // Inline assembly & symbolic C labels for asm goto
    IR_ASM_BARRIER,
    IR_INLINE_ASM,   // imm = ((uint64_t)len << 32) | off in env.asm_text
    IR_CLABEL,       // imm = ((uint64_t)len << 32) | off in ts.d_src
    IR_RAW_BYTES,    // r1 = len (1..8), imm = packed LE machine bytes (Tier-1 GPU inline asm!)
    // Extended forms selected only by Arch D -O2.
    IR_XMEM, // r1=data, r2=base, imm=disp32; aux=opcode | (index+1)<<8 | log2(scale)<<13
    IR_ADC_RR64, IR_ADC_RR32, IR_ADC_RI64, IR_ADC_RI32,
    IR_ROL_I64, IR_CMOV64, IR_CMOV32,
    IR_SHL_I32, IR_SHR_I32, IR_SAR_I32,
    IR_MOVDQU_XM, IR_MOVDQU_MX, IR_PSUBUSW, IR_PSHUFLW, IR_PSHUFD,
    IR_PSADBW, IR_PMADDWD, IR_PUNPCKLBW, IR_PUNPCKHBW, IR_PADDW, IR_PADDD, IR_PADDQ,
    IR_TEST_RI32, IR_TEST_RI64,
    // Final SSE2 forms. aux[15:0] = mandatory prefix | 0F opcode;
    // r1 = ModRM.reg (XMM), r2 = XMM or base. For memory, aux[20:16]
    // is index+1 (zero for none), [22:21] scale, imm the signed disp32.
    IR_SIMD_RR, IR_SIMD_MEM,
    IR_TZCNT32, IR_TZCNT64, IR_LZCNT32, IR_LZCNT64,
    IR_DISPATCH // final-image indirect jump; imm = first IR_CASE of shared table
};

// The dispatcher is position independent, including across ELF section moves.
// lea table(%rip),%rcx; movslq (%rcx,%rax,4),%rax; add %rcx,%rax; jmp *%rax.
constexpr unsigned TABLE_PREFIX = 16;
__host__ __device__ constexpr uint8_t table_prefix_byte(unsigned i) {
    constexpr uint8_t bytes[TABLE_PREFIX]={0x48,0x8d,0x0d,9,0,0,0, 0x48,0x63,0x04,0x81,
                                           0x48,0x01,0xc8, 0xff,0xe0};
    return bytes[i];
}

__host__ __device__ inline bool ir_edge(uint8_t k) {
    return k==IR_JMP || k==IR_JCC || k==IR_CASE;
}

static_assert((int)IR_DISPATCH < (int)XM_CMP8, "XMEM opcode ranges overlap");

struct alignas(16) IrOp {
    uint8_t  op;
    uint8_t  r1;      // dst / base / cc / tkind
    uint8_t  r2;      // src / aux
    uint8_t  flags;   // bit 0 = is_branch_target
    uint32_t aux;     // addend or secondary field
    uint64_t imm;     // imm64, disp32, target IR idx, or sym_id
};

// MOV_MR64/MOV_RM64 staging an integer argument, whose lifetime is
// private even when a later declaration reuses the same displacement.
constexpr uint32_t O2_ARG_SLOT = 1u << 31;
// Direct lvalue read, never a dereference through a qualified pointer.
constexpr uint32_t O2_LITERAL_READ = 1u << 30;

struct IrFuncMeta {
    uint32_t ir_off;
    uint32_t ir_len;
    uint8_t  used_callee_mask; // bit 0=RBX, 1=R12, 2=R13, 3=R14, 4=R15
    int32_t  callee_save_base; // negative rbp offset where callee-saved regs are stored
};

static_assert(sizeof(IrOp) == 16);

// Small images live in shared memory. A fixed worker pool handles larger jobs.
constexpr uint32_t OPT_OPS = 1024;
size_t gpu_opt_scratch_bytes(uint32_t count);
void gpu_optimize_int(const FuncJob*, IrFuncMeta*, IrOp*, const TuEnv*, uint32_t* optimized,
                      uint32_t count, void* scratch);
