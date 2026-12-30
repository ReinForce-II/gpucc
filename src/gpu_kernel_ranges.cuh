#pragma once

// D1, after inlining but before static reachability. Specialize a switch
// edge only if *every* possible invocation excludes its key. Keep indices
// stable: no relocation, jump or instruction outside the dead arm moves.
namespace kernel_ranges {

struct Guard {
    unsigned job, argc, arg, value, branch, first, last;
    bool indirect;
};

__device__ inline bool load32(const IrOp& x, unsigned base) {
    return (x.op==IR_MOV_RM32 || x.op==IR_MOVSXD_RM) && x.r1==RAX && x.r2==base && !x.flags;
}

__device__ inline bool cast32(const IrOp& x) {
    return (x.op==IR_MOV_RR32 || x.op==IR_MOVSXD_RR) && x.r1==RAX && x.r2==RAX;
}

__device__ inline bool overlap(int a, unsigned len, int b, unsigned size) {
    return (int64_t)a+len>b && (int64_t)b+size>a;
}

__device__ inline unsigned store_size(uint8_t k) {
    return k==IR_MOV_MR64 ? 8 : k==IR_MOV_MR32 ? 4 : k==IR_MOV_MR16 ? 2 : k==IR_MOV_MR8 ? 1 : 0;
}

__device__ inline bool entered(const IrOp* p, unsigned n, unsigned lo, unsigned hi) {
    for (unsigned i=3;i<n;++i)
        if (ir_edge(p[i].op) && p[i].imm>=lo && p[i].imm<=hi) return true;
    return false;
}

// A previous iteration must not have published the address to an intervening
// call. Track the sole private pointer spill and RAX. Expression pushes may
// carry an address; allow pops only to RCX, and treat RCX as always tainted.
// No tainted RAX crosses a branch or a call. D1 call windows reload their
// arguments from separate slots, and can't inspect the expression stack.
__device__ inline bool nocapture(const IrOp* p, unsigned n, unsigned body, int slot,
                                 const TuEnv& e, unsigned self) {
    bool ptr=false;
    for (unsigned i=body;i<n-2;++i) {
        const IrOp& x=p[i];
        unsigned k=x.op, d=x.r1, s=x.r2;
        if (k==IR_MOV_RR64 && d==R11 && s==RSP) {
            unsigned end=o2_nested_call(p,n,i,e,self);
            if (ptr || !end || entered(p,n,i+1,end)) return false;
            for (unsigned j=i+4;j<end-1;++j) {
                const IrOp& a=p[j];
                if (a.op==IR_MOV_RI32) continue;
                if (a.op!=IR_MOV_RM64 || overlap((int)a.imm,8,slot,8)) return false;
            }
            i=end;
        } else if (k>=IR_MOV_RM64 && k<=IR_MOVZX_RM16) {
            if (s!=RBP && s!=RAX) return false;
            bool from_slot=s==RBP && overlap((int)x.imm,k==IR_MOV_RM64 ? 8 : 4,slot,8);
            if (from_slot && (k!=IR_MOV_RM64 || (int)x.imm!=slot)) return false;
            if (d==RAX) ptr=from_slot;
            else if (d!=RDI || from_slot || s!=RBP || x.aux!=O2_ARG_SLOT) return false;
        } else if (store_size(k)) {
            if (d!=RBP && d!=RCX) return false;
            if (s==RAX) {
                if (ptr) return false;
            } else {
                // A nested inline frame re-spilling its freshly loaded arg.
                if (s!=RDI || p[i-1].op!=IR_MOV_RM64 || p[i-1].r1!=RDI || entered(p,n,i,i)) return false;
            }
        } else if (k==IR_LEA || o2_imm(k) || k==IR_XOR_RR32) {
            if (d!=RAX || (k==IR_LEA && s!=RBP) || (k==IR_XOR_RR32 && s!=RAX)) return false;
            ptr=false;
        } else if ((k==IR_PUSH && d==RAX) || (k==IR_POP && d==RCX) || (k==IR_ADD_RI64 && d==RAX)) {
            // Stack saves and field displacements preserve provenance.
            continue;
        } else if (k==IR_JMP || k==IR_JCC) {
            if (ptr) return false;
        } else if (k==IR_SETCC && s==RAX) {
            ptr=false;
        } else if (!(cast32(x) || o2_cmp(k) || k==IR_NOP || k==IR_ASM_BARRIER)) return false;
    }
    return true;
}

// The first edge of a compare dispatcher. D1 jumps over the arms with the
// key in EAX. Require a single entry to the dispatch, and to the arm through
// that edge only, including no fallthrough from the preceding instruction.
__device__ inline bool guard(const IrOp* p, unsigned n, const TuEnv& e, const FuncJob& job,
                             unsigned argc, unsigned b, Guard& g) {
    unsigned body=3+argc;
    if (p[b].r1!=CC_E || p[b-1].op!=IR_CMP_RI32 || p[b-1].r1!=RAX ||
        p[b].imm<body+2 || p[b].imm>=b-1 || p[b-2].op!=IR_JMP) return false;
    unsigned first=(unsigned)p[b].imm, jump=first-1;
    if (p[jump].op!=IR_JMP || p[jump].imm!=b-1) return false;
    unsigned last=first;
    bool call=false;
    while (last<b-1 && !ir_edge(p[last].op)) {
        call|=p[last].op==IR_CALL_SYM;
        ++last;
    }
    if (!call || last>=b-1 || p[last].op!=IR_JMP) return false;
    unsigned key=jump-1;
    if (cast32(p[key]) && key>body) --key;
    bool indirect=load32(p[key],RAX) && !p[key].imm;
    if (indirect) {
        if (key!=body+1 || p[body].op!=IR_MOV_RM64 || p[body].r1!=RAX || p[body].r2!=RBP) return false;
        --key;
    } else if (!load32(p[key],RBP)) return false;

    int slot=(int)p[key].imm;
    unsigned arg=0, width=indirect ? 8 : 4;
    while (arg<argc && p[3+arg].imm!=p[key].imm) ++arg;
    if (arg==argc || p[3+arg].op!=(indirect ? IR_MOV_MR64 : IR_MOV_MR32)) return false;
    for (unsigned i=body;i<n-2;++i) {
        const IrOp& x=p[i];
        if (ir_edge(x.op)) {
            unsigned t=(unsigned)x.imm;
            if (t<body || t>=n || (t>key && t<=jump) || (indirect && t==key) ||
                (t>=first && t<=last && i!=b) || (t==b-1 && i!=jump) || t==b) return false;
        }
        if (x.op==IR_LEA && x.r2==RBP && (!x.aux || overlap((int)x.imm,x.aux,slot,width))) return false;
        if (x.r1==RBP && store_size(x.op) && overlap((int)x.imm,store_size(x.op),slot,width)) return false;
    }
    if (indirect && !nocapture(p,n,body,slot,e,job.sym_id)) return false;
    g.arg=arg; g.argc=argc; g.value=(unsigned)p[b-1].imm; g.indirect=indirect;
    g.first=first; g.last=last; g.branch=b;
    return true;
}

// Match the loop header's 32-bit inequality. Both direct compare-immediate
// and the unoptimized save/load/compare form are emitted for integer keys.
__device__ inline unsigned loop_test(const IrOp* p, unsigned h, unsigned end, int slot, unsigned value) {
    if (h+3>end || !load32(p[h],RBP) || (int)p[h].imm!=slot) return 0;
    unsigned j=h+1;
    if (p[j].op==IR_PUSH && p[j].r1==RAX) {
        if (h+8>end || !o2_imm(p[j+1].op) || p[j+1].r1!=RAX || (unsigned)p[j+1].imm!=value ||
            p[j+2].op!=IR_POP || p[j+2].r1!=RCX || p[j+3].op!=IR_CMP_RR32 ||
            p[j+3].r1!=RCX || p[j+3].r2!=RAX) return 0;
        j+=4;
    } else if (p[j].op==IR_CMP_RI32 && p[j].r1==RAX && (unsigned)p[j].imm==value) ++j;
    else if (!value && p[j].op==IR_TEST_RR64 && p[j].r1==RAX && p[j].r2==RAX) return j+1;
    else return 0;
    if (j+3>end || p[j].op!=IR_SETCC || p[j].r1!=CC_NE || p[j].r2!=RAX || p[j+1].op!=IR_TEST_RR64 ||
        p[j+1].r1!=RAX || p[j+1].r2!=RAX) return 0;
    return j+2;
}

// Bind the selected GP argument to its private D1 staging store. Admit only
// straight-line, read-only expressions for any subsequent arguments.
__device__ inline bool excludes(const IrOp* p, unsigned n, unsigned c, const Guard& g, const TuEnv& e) {
    O2Args layout;
    layout.regs=g.argc;
    unsigned start;
    if (n>16384 || !o2_frame(p,n) || !o2_call_window(p,n,c,layout,0,start)) return false;
    const IrOp& arg=p[c-g.argc+g.arg];
    if (arg.aux!=O2_ARG_SLOT) return false;
    unsigned def=start;
    do {
        if (def<=4 || start-def>=32) return false;
        const IrOp& x=p[--def];
        if (x.flags || (x.r1!=RAX && x.op!=IR_MOV_MR64)) return false;
        if (x.op==IR_MOV_MR64) {
            if (x.r1!=RBP || x.r2!=RAX || x.aux!=O2_ARG_SLOT) return false;
            if (x.imm==arg.imm) break;
            if (overlap((int)x.imm,8,(int)arg.imm,8)) return false;
        } else if (!(o2_imm(x.op) || cast32(x) || x.op==IR_LEA || x.op==IR_ADD_RI64 ||
                     (x.op>=IR_MOV_RM64 && x.op<=IR_MOVZX_RM16))) return false;
    } while (true);
    unsigned src=def-1;
    if (!g.indirect && cast32(p[src])) --src;
    const IrOp& a=p[src];
    if (a.r1!=RAX || a.flags) return false;
    unsigned h=0, test=0;
    if (g.indirect) {
        if (def+1<start && !(o2_imm(p[def+1].op) || (p[def+1].r2==RBP &&
            (p[def+1].op==IR_LEA || (p[def+1].op>=IR_MOV_RM64 && p[def+1].op<=IR_MOVZX_RM16))))) return false;
        // No second argument can reuse the private staging cell.
        for (unsigned i=def+1;i<start;++i) {
            const IrOp& x=p[i];
            if (x.r2==RBP && (x.op==IR_LEA || (x.op>=IR_MOV_RM64 && x.op<=IR_MOVZX_RM16)) &&
                overlap((int)x.imm,x.op==IR_LEA ? x.aux : 8,(int)arg.imm,8)) return false;
        }
        if (a.op!=IR_LEA || a.r2!=RBP || a.aux<4 || (int64_t)a.imm>-(int64_t)a.aux ||
            (int64_t)a.imm<-(int64_t)p[2].imm || c+3>=n || p[c+2].op!=IR_JMP || p[c+2].imm>=src) return false;
        h=(unsigned)p[c+2].imm;
        test=loop_test(p,h,src,(int)a.imm,g.value);
        if (!test || p[test].op!=IR_JCC || p[test].r1!=CC_E || p[test].imm!=c+3) return false;
    } else if (!o2_imm(a.op) || (unsigned)a.imm==g.value) return false;

    for (unsigned i=3;i<n-2;++i) {
        const IrOp& x=p[i];
        if (x.op==IR_CASE || x.op==IR_CALL_R64 || x.op>=IR_REP_MOVSB || o2_setjmp(x,e)) return false;
        if (ir_edge(x.op)) {
            // No bypass into argument construction, or into the dominated
            // body. Once the loop exits the object may escape (e.g. cleanup)
            // but there must be no path back from that suffix.
            if (x.imm>=n || (x.imm>src && x.imm<=c)) return false;
            if (g.indirect && ((i>c+2 && x.imm<=c+2) ||
                (x.imm>h && x.imm<=c+2 && (x.imm<=test || i<=test || i>=c || x.imm>src)))) return false;
        }
        if (!g.indirect || i>=c) continue;
        // Until this call the only derived pointer to the automatic object
        // is the argument itself. LEA's aux covers the whole containing
        // object, not merely the field, including possible union aliases.
        if (x.op==IR_MOV_RR64 && (x.r2==RBP || (x.r2==RSP && x.r1!=R11))) return false;
        if (x.op==IR_LEA && x.r2==RBP && i!=src &&
            (!x.aux || overlap((int)x.imm,x.aux,(int)a.imm,a.aux))) return false;
        if (i>test && x.r1==RBP && store_size(x.op) &&
            overlap((int)x.imm,store_size(x.op),(int)a.imm,4)) return false;
    }
    return true;
}

// A symbol can escape without a CALL: e.g. an initializer, alias, asm name
// override, or literal symbol reference in instantiated inline/file asm.
__device__ inline bool escapes(const TuEnv& e, unsigned sid) {
    const SymRec& s=e.syms[sid];
    const char* name=tu_str_ptr(e,e.wave_src,s.name_off);
    for (unsigned i=threadIdx.x;i<e.num_data_relocs;i+=blockDim.x) {
        const RelocRec& r=e.data_relocs[i];
        if (r.target_kind==REL_SYM && r.target_id==sid) return true;
    }
    for (unsigned i=threadIdx.x;i<e.num_syms;i+=blockDim.x) {
        const SymRec& t=e.syms[i];
        if ((i!=sid && t.kind==SYM_FUNC && t.name_hash==s.name_hash) ||
            (t.is_alias && dev_streq(tu_str_ptr(e,e.wave_src,t.alias_off),t.alias_len,name,s.name_len)) ||
            (t.asm_name_len && dev_streq(tu_str_ptr(e,e.wave_src,t.asm_name_off),t.asm_name_len,name,s.name_len))) return true;
    }
    for (unsigned i=threadIdx.x;i<e.asm_text_used;i+=blockDim.x) {
        const char* a=e.asm_text+i;
        unsigned len=e.asm_text_used-i;
        if (*a==name[0] && len>=s.name_len && dev_streq(a,s.name_len,name,s.name_len)) return true;
        // Don't infer privacy across explicit GAS name concatenation.
        if (*a=='\\' && len>1 && (a[1]=='(' || a[1]=='@')) return true;
        if (*a=='.' && len>=9 && dev_streq_cstr(a,9,".altmacro")) return true;
    }
    return false;
}

constexpr unsigned max_guards=32;

__device__ inline void collect(const TuEnv& e, const FuncJob& job, unsigned id, const IrOp* p,
                               unsigned n, Guard* guards, unsigned* count) {
    if (job.error_code || !(job.func_flags&1u) || (job.func_flags&32u) || job.sym_id>=e.num_syms ||
        job.type_id>=e.num_types || n>512 || !o2_frame(p,n)) return;
    const SymRec& s=e.syms[job.sym_id];
    if (s.kind!=SYM_FUNC || !s.is_defined || s.linkage!=LINK_STATIC || s.section!=SEC_TEXT ||
        s.is_alias || s.is_weak || s.keep_out_of_line || s.asm_name_len || !s.name_len ||
        s.is_inline_asm || (s.is_referenced&2u)) return;
    const TypeRec& ft=e.types[job.type_id];
    unsigned argc=ft.members_count;
    if (ft.kind!=TY_FUNC || ft.is_variadic || ft.base!=TID_VOID || !argc || argc>6 || n<argc+10) return;
    const uint8_t gp[]={RDI,RSI,RDX,RCX,R8,R9};
    for (unsigned i=0;i<argc;++i) {
        const IrOp& x=p[3+i];
        if (!o2_scalar(e.types[e.params[ft.members_start+i].type_id]) ||
            (x.op!=IR_MOV_MR32 && x.op!=IR_MOV_MR64) || x.r1!=RBP || x.r2!=gp[i] || x.flags) return;
    }
    for (unsigned i=3+argc;i<n-2;++i) {
        const IrOp& x=p[i];
        if (x.flags || x.op==IR_CASE || x.op==IR_CALL_R64 || x.op>=IR_REP_MOVSB ||
            (x.op==IR_MOV_RR64 && x.r2==RBP) || o2_setjmp(x,e)) return;
    }
    for (unsigned i=3+argc;i<n-2;++i) {
        Guard g;
        if (p[i].op!=IR_JCC || !guard(p,n,e,job,argc,i,g)) continue;
        g.job=id;
        unsigned slot=atomicAdd(count,1u);
        if (slot<max_guards) guards[slot]=g;
    }
}

} // namespace kernel_ranges

__global__ void k_kernel_ranges(const TuDesc* tus, const TuEnv* envs, const FuncJob* jobs,
                                const IrFuncMeta* metas, IrOp* arena) {
    using namespace kernel_ranges;
    const TuDesc& tu=tus[blockIdx.x];
    const TuEnv& e=envs[blockIdx.x];
    if (tu.error_code || !tu.func_count || e.num_syms>e.max_syms ||
        e.num_data_relocs>e.max_data_relocs || e.asm_text_used>e.asm_text_cap) return;
    __shared__ Guard guards[max_guards];
    __shared__ unsigned count;
    if (!threadIdx.x) count=0;
    __syncthreads();
    unsigned end=tu.func_start+tu.func_count;
    for (unsigned id=tu.func_start+threadIdx.x;id<end;id+=blockDim.x) {
        const IrFuncMeta& m=metas[id];
        if (m.ir_len) collect(e,jobs[id],id,arena+m.ir_off,m.ir_len,guards,&count);
    }
    __syncthreads();
    if (count>max_guards) return;

    // All workers read the original IR. Delay every rewrite until all
    // callers and address uses have been checked, even for adjacent arms.
    unsigned dead=0;
    for (unsigned k=0;k<count;++k) {
        const Guard& g=guards[k];
        unsigned sid=jobs[g.job].sym_id;
        bool reject=escapes(e,sid), seen=false;
        for (unsigned id=tu.func_start+threadIdx.x;!reject && id<end;id+=blockDim.x) {
            const IrFuncMeta& m=metas[id];
            if (!m.ir_len) continue;
            const IrOp* p=arena+m.ir_off;
            unsigned calls=0;
            for (unsigned i=0;i<m.ir_len;++i) {
                const IrOp& x=p[i];
                if (x.imm!=sid) continue;
                if (x.op==IR_CALL_SYM) {
                    seen=true;
                    if (++calls<=16 && id!=g.job && !jobs[id].error_code &&
                        excludes(p,m.ir_len,i,g,e)) continue;
                } else if (x.op!=IR_MOV_RIP_GOT && x.op!=IR_MOV_SYM_32S &&
                           !(x.op==IR_LEA_RIP_RELOC && x.r2==REL_SYM)) continue;
                reject=true;
                break;
            }
        }
        int any=__syncthreads_or(seen);
        if (!__syncthreads_or(reject) && any) dead|=1u<<k;
    }
    if (!threadIdx.x) for (unsigned k=0;k<count;++k) if (dead&(1u<<k)) {
        const Guard& g=guards[k];
        IrOp* p=arena+metas[g.job].ir_off;
        p[g.branch]={};
        for (unsigned i=g.first;i<=g.last;++i) p[i]={};
    }
}
