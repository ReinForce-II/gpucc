#pragma once

// Only full D1 jobs own this much contiguous space. No sharing or split jobs in O2.
__device__ __forceinline__ uint32_t full_ir_capacity(uint32_t tok_len) {
    uint64_t need = 6ull * tok_len + 1536u;
    return need < 512u * 1024u ? (uint32_t)need : 512u * 1024u;
}

struct O2Budget { uint32_t sites, growth, shared_base; };

__device__ inline bool o2_setjmp(const IrOp& o, const TuEnv& env) {
    if (o.op != IR_CALL_SYM || o.imm >= env.num_syms) return false;
    uint64_t h = env.syms[o.imm].name_hash;
    return h == fnv1a_hash("setjmp",6) || h == fnv1a_hash("_setjmp",7) ||
           h == fnv1a_hash("sigsetjmp",9) || h == fnv1a_hash("__sigsetjmp",11);
}

__device__ inline bool o2_frame(const IrOp* p, uint32_t n) {
    return n >= 5 && p[0].op == IR_PUSH && p[0].r1 == RBP &&
           p[1].op == IR_MOV_RR64 && p[1].r1 == RBP && p[1].r2 == RSP &&
           p[2].op == IR_PROLOGUE_SUB_RSP && !(p[2].imm & 15) &&
           p[n-2].op == IR_LEAVE && p[n-1].op == IR_RET;
}

__device__ inline bool o2_scalar(const TypeRec& t) {
    return (ty_is_int(t) || t.kind == TY_PTR) && (t.size == 1 || t.size == 2 || t.size == 4 || t.size == 8);
}

// D1 passes a complete MEMORY-class aggregate in consecutive stack
// eightbytes without consuming any GP argument registers. Restrict the
// extension to full eightbytes and a fixed, statically described layout.
struct O2Args {
    unsigned regs=0, words=0, fp=0, single=0; // FP masks use parameter order
    __device__ unsigned bytes() const { return ((words+1)&~1u)*8; }
    __device__ bool classify(const TypeRec& ft, const TuEnv& e, bool memory) {
        if (ft.members_count>(memory ? 12u : 8u)) return false;
        bool block=false;
        for (unsigned i=0;i<ft.members_count;++i) {
            const FuncParamRec& a=e.params[ft.members_start+i];
            if (!a.name_len || a.type_id>=e.num_types) return false;
            const TypeRec& t=e.types[a.type_id];
            if (o2_scalar(t)) {
                if (regs<6) ++regs; else ++words;
            } else if (!(e.compile_flags&CF_KERNEL_MODEL) && (t.kind==TY_F32 || t.kind==TY_F64)) {
                fp|=1u<<i;
                if (t.kind==TY_F32) single|=1u<<i;
            } else if (memory && ty_is_agg(t) && t.size>16 && t.size<=64 && !(t.size&7) && t.align<=8) {
                words+=t.size/8;
                block=true;
            } else return false;
        }
        return fp ? !words && __popc(fp)<=8 : !words || (block && words<=12);
    }
};

__device__ inline bool o2_stack_word(const IrOp* p, unsigned off, unsigned frame) {
    return p[0].op==IR_MOV_RM64 && p[0].r1==RAX && p[0].r2==RBP &&
           (int64_t)p[0].imm<=-8 && (int64_t)p[0].imm>=-(int64_t)frame &&
           p[1].op==IR_MOV_MR64 && p[1].r1==RSP && p[1].r2==RAX && p[1].imm==off;
}

// Recognize a complete nested SysV call as an indivisible stack operation.
// Unknown stack adjustments, indirect calls and returns-twice stay out of line.
__device__ inline unsigned o2_nested_call(const IrOp* p, unsigned n, unsigned i, const TuEnv& e, unsigned self) {
    if (i+5>=n-2 || p[i].op!=IR_MOV_RR64 || p[i].r1!=R11 || p[i].r2!=RSP ||
        p[i+1].op!=IR_SUB_RI64 || p[i+1].r1!=RSP || p[i+1].imm!=16 ||
        p[i+2].op!=IR_AND_RI64 || p[i+2].r1!=RSP || p[i+2].imm!=(uint64_t)-16 ||
        p[i+3].op!=IR_MOV_MR64 || p[i+3].r1!=RSP || p[i+3].r2!=R11 || p[i+3].imm) return 0;
    unsigned k=i+4;
    unsigned bytes=0;
    if (p[k].op==IR_SUB_RI64 && p[k].r1==RSP) {
        if (!p[k].imm || p[k].imm>96 || (p[k].imm&15)) return 0;
        bytes=p[k++].imm;
        unsigned off=0;
        while (off<bytes && k+1<n-2 && o2_stack_word(p+k,off,p[2].imm)) { k+=2; off+=8; }
        if (((off+15)&~15u)!=bytes) return 0;
    }
    for (unsigned end=k+8; k+1<n-2 && k<end; ++k) {
        const IrOp& a=p[k];
        if (a.op==IR_CALL_SYM) {
            if (a.imm==self || a.imm>=e.num_syms || o2_setjmp(a,e)) return 0;
            if (bytes && (p[k+1].op!=IR_ADD_RI64 || p[k+1].r1!=RSP || p[k+1].imm!=bytes)) return 0;
            unsigned restore=k+1+!!bytes;
            if (restore>=n-2 || p[restore].op!=IR_MOV_RM64 || p[restore].r1!=RSP ||
                p[restore].r2!=RSP || p[restore].imm) return 0;
            for (unsigned j=i;j<=restore;++j) if (p[j].flags&0x30) return 0;
            return restore;
        }
        if (a.op==IR_MOV_RI32 && a.r1==RAX && !a.imm) continue;
        if (a.op!=IR_MOV_RM64 || a.r2!=RBP || a.r1==RSP || a.r1==RBP ||
            (int64_t)a.imm> -8 || (int64_t)a.imm< -(int64_t)p[2].imm) return 0;
    }
    return 0;
}

__device__ inline bool o2_inline_candidate(const FuncJob& j, const TuEnv& e, const IrOp* p,
                                            uint32_t n, bool expand) {
    const bool kernel = (e.compile_flags & CF_KERNEL_MODEL) != 0;
    const bool hint = (j.func_flags & (1u | 128u)) != 0;
    const unsigned limit = expand ? (hint ? 2560u : 192u) : kernel ? (hint ? 384u : 0u) : (hint ? 1152u : 160u);
    if (j.error_code || (j.func_flags & 32u) || j.sym_id >= e.num_syms || j.type_id >= e.num_types ||
        n > limit || !o2_frame(p,n) || p[2].imm > (expand ? 3072u : kernel ? 512u : 1536u)) return false;
    const SymRec& s = e.syms[j.sym_id];
    if (s.kind != SYM_FUNC || !s.is_defined || s.linkage != LINK_STATIC || s.section != SEC_TEXT ||
        s.is_alias || s.is_weak || s.no_inline || s.keep_out_of_line || s.asm_name_len) return false;
    const TypeRec& ft = e.types[j.type_id];
    if (ft.kind!=TY_FUNC || ft.is_variadic || ft.base>=e.num_types) return false;
    const TypeRec& rt=e.types[ft.base];
    bool sret=expand && ty_is_agg(rt) && rt.size>16 && rt.size<=32 && ft.members_count;
    O2Args args;
    if (!args.classify(ft,e,expand && hint && !sret && !kernel)) return false;
    if (expand && !sret && n>(args.words ? 1536u : 256u)) return false;
    bool fp_ret=!kernel && (rt.kind==TY_F32 || rt.kind==TY_F64);
    if ((sret && args.fp) || args.regs+(unsigned)sret>6 ||
        (!sret && !fp_ret && rt.kind!=TY_VOID && !o2_scalar(rt))) return false;
    if (sret && (n<8 || p[3].op!=IR_MOV_MR64 || p[3].r1!=RBP || p[3].r2!=RDI)) return false;
    unsigned next_word=0;
    int depth = 0, expressions = 0;
    for (uint32_t i=3; i<n-2; ++i) {
        const IrOp& o = p[i];
        uint8_t k = o.op;
        if (o.flags & 0x30) return false;
        if (expand && k==IR_MOV_RR64 && o.r2==RSP) {
            unsigned end=o2_nested_call(p,n,i,e,j.sym_id);
            if (!end) return false;
            i=end;
            continue;
        }
        if (k == IR_JMP || k == IR_JCC) {
            if (o.imm < 3 || o.imm > n-2) return false;
            continue;
        }
        if (k == IR_XMEM) {
            if (o.r1 == RSP || o.r1 == RBP || o.r2 == RSP || o.r2 == RBP || (o.aux >> 8)) return false;
            continue;
        }
        // Inlining is confined to one TU. These addresses carry symbol or
        // section offsets, not frame displacements or instruction indices.
        if (k == IR_LEA_RIP_RELOC || k == IR_MOV_RIP_GOT || k == IR_MOV_SYM_32S) {
            if (o.r1 == RSP || o.r1 == RBP) return false;
            continue;
        }
        if (k == IR_ASM_BARRIER) continue;
        if (k == IR_INLINE_ASM) {
            if (!(o.aux & O2_STRAIGHT_ASM) || (o.aux & O2_CALLEE_REGS)) return false;
            continue;
        }
        // Scalar XMM register numbers 4 and 5 are not RSP/RBP. Check
        // only the GP operands, and admit D1 expression saves in pairs.
        if (!kernel && k==IR_SUB_RI64 && o.r1==RSP && o.imm==8) {
            const IrOp& save=p[i+1];
            if (save.op!=IR_MOVSD_MX || save.r1!=RSP || save.r2 || save.imm || (save.flags&0x30)) return false;
            ++expressions; ++i;
            continue;
        }
        if (!kernel && k>=IR_MOVSD_RR && k<=IR_CVTTSS2SI64) {
            if (k==IR_MOVSD_XM && o.r2==RSP && o.r1==1 && !o.imm) {
                const IrOp& pop=p[i+1];
                if (!expressions || pop.op!=IR_ADD_RI64 || pop.r1!=RSP || pop.imm!=8 || (pop.flags&0x30)) return false;
                --expressions; ++i;
            } else if (k>=IR_MOVSD_XM && k<=IR_MOVSS_MX) {
                unsigned base=(k==IR_MOVSD_XM || k==IR_MOVSS_XM) ? o.r2:o.r1;
                int64_t width=(k==IR_MOVSD_XM || k==IR_MOVSD_MX)?8:4;
                if (base==RSP || (base==RBP && ((int64_t)o.imm < -(int64_t)p[2].imm || (int64_t)o.imm > -width)))
                    return false;
            } else if (k==IR_MOVQ_XR || k==IR_MOVD_XR || k==IR_CVTSI2SD64 || k==IR_CVTSI2SS64) {
                if (o.r2==RSP || o.r2==RBP) return false;
            } else if (k==IR_MOVQ_RX || k==IR_MOVD_RX || k==IR_CVTTSD2SI64 || k==IR_CVTTSS2SI64) {
                if (o.r1==RSP || o.r1==RBP) return false;
            }
            continue;
        }
        bool load = k >= IR_MOV_RM64 && k <= IR_MOVZX_RM16;
        bool store = k >= IR_MOV_MR64 && k <= IR_MOV_MR8;
        if (load || store || k == IR_LEA) {
            uint8_t base = store ? o.r1 : o.r2, reg = store ? o.r2 : o.r1;
            // Compound assignments read back the lvalue they just pushed.
            // This operation addresses the expression stack, not the frame.
            if (k == IR_MOV_RM64 && base == RSP && !o.imm && i>3 && p[i-1].op==IR_PUSH &&
                reg==p[i-1].r1) continue;
            if (reg == RSP || reg == RBP || base == RSP) return false;
            if (base == RBP) {
                int64_t d = (int64_t)o.imm;
                uint32_t width = k == IR_LEA ? o.aux : k == IR_MOV_RM64 || k == IR_MOV_MR64 ? 8 :
                    k == IR_MOV_RM32 || k == IR_MOV_MR32 || k == IR_MOVSXD_RM ? 4 :
                    k == IR_MOV_MR16 || k == IR_MOVSX_RM16 || k == IR_MOVZX_RM16 ? 2 : 1;
                if (d>=16 && k==IR_MOV_RM64 && reg==R10 && next_word<args.words &&
                    d==16+8*next_word && (p[i+1].op==IR_MOV_MR64 || p[i+1].op==IR_MOV_MR32) &&
                    p[i+1].r1==RBP && p[i+1].r2==R10) {
                    ++next_word;
                    continue;
                }
                if (!width || d < -(int64_t)p[2].imm || d > -(int64_t)width) return false;
                if (k == IR_LEA && reg != R11 && !expand) {
                    // Only an immediately consumed address, never an escaping frame pointer.
                    const IrOp& next = p[i+1];
                    if (next.op < IR_MOV_RM64 || next.op > IR_MOVZX_RM16 ||
                        next.r2 != reg || next.r1 != reg || next.imm) return false;
                }
            }
            continue;
        }
        if ((k != IR_SETCC && (o.r1 == RBP || o.r1 == RSP)) ||
            (!(k >= IR_SHL_I64 && k <= IR_SAR_I64) && (o.r2 == RBP || o.r2 == RSP))) return false;
        if (k == IR_PUSH) ++depth;
        else if (k == IR_POP) { if (--depth < 0) return false; }
        else if (!(k == IR_NOP || (k >= IR_MOV_RR64 && k <= IR_MOV_RI32) ||
                   (k >= IR_MOVSX_RR8 && k <= IR_MOVSXD_RR) ||
                   (k >= IR_ADD_RR64 && k <= IR_SETCC) || (k >= IR_BSWAP32 && k <= IR_POPCNT64) ||
                   (k >= IR_ADC_RR64 && k <= IR_ADC_RI32) || (k >= IR_TZCNT32 && k <= IR_LZCNT64))) return false;
    }
    return depth==0 && !expressions && next_word==args.words;
}

// Preserve argument evaluation and loads. Only the verified dynamic alignment,
// call and restore are replaced. A target on the first instruction is legal.
__device__ inline bool o2_call_window(const IrOp* p, uint32_t n, uint32_t c, const O2Args& layout,
                                      uint32_t sret_size, uint32_t& start) {
    const uint8_t gp[] = {RDI, RSI, RDX, RCX, R8, R9};
    unsigned words=layout.words, argc=layout.regs+__popc(layout.fp)+!!sret_size;
    uint32_t args = argc;
    if (!argc && c && p[c-1].op == IR_MOV_RI32 && p[c-1].r1 == RAX && !p[c-1].imm) args = 1;
    unsigned extra=!!words, bytes=((words+1)&~1u)*8;
    if (c < 7+args+extra+2*words || c+1+extra >= n) return false;
    start = c-args-4-extra-2*words;
    const IrOp* a = p+start;
    if (a[0].op != IR_MOV_RR64 || a[0].r1 != R11 || a[0].r2 != RSP ||
        a[1].op != IR_SUB_RI64 || a[1].r1 != RSP || a[1].imm != 16 ||
        a[2].op != IR_AND_RI64 || a[2].r1 != RSP || a[2].imm != (uint64_t)-16 ||
        a[3].op != IR_MOV_MR64 || a[3].r1 != RSP || a[3].r2 != R11 || a[3].imm) return false;
    if (words) {
        if (a[4].op!=IR_SUB_RI64 || a[4].r1!=RSP || a[4].imm!=bytes ||
            p[c+1].op!=IR_ADD_RI64 || p[c+1].r1!=RSP || p[c+1].imm!=bytes) return false;
        for (unsigned i=0;i<words;++i) if (!o2_stack_word(a+5+2*i,i*8,p[2].imm)) return false;
    }
    const IrOp& restore=p[c+1+extra];
    if (restore.op!=IR_MOV_RM64 || restore.r1!=RSP || restore.r2!=RSP || restore.imm) return false;
    unsigned g=0,x=0;
    for (uint32_t i=0; i<argc; ++i) {
        const IrOp& arg = p[c-args+i];
        if (arg.r2!=RBP || (int64_t)arg.imm>=0) return false;
        if (layout.fp&(1u<<i)) {
            bool single=layout.single&(1u<<i);
            if (arg.r1!=x++ || arg.op!=(single?IR_MOVSS_XM:IR_MOVSD_XM)) return false;
            continue;
        }
        if (g>=6 || arg.r1!=gp[g++]) return false;
        if (sret_size && !i) {
            if (arg.op!=IR_LEA || arg.aux!=sret_size) return false;
        } else if (arg.op!=IR_MOV_RM64) return false;
    }
    for (uint32_t i=start; i<=c+1+extra; ++i) if (p[i].flags & 0x30) return false;
    return true;
}

__device__ inline bool o2_imm(uint8_t k) { return k == IR_MOV_RI64 || k == IR_MOV_RI32; }
__device__ inline bool o2_cmp(uint8_t k) {
    return k == IR_CMP_RR64 || k == IR_CMP_RR32 || k == IR_CMP_RI64 || k == IR_CMP_RI32 ||
           k == IR_TEST_RR64 || k == IR_TEST_RR32;
}
