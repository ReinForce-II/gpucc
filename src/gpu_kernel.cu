#include "gpu_ir_defs.cuh"
#include "gpu_ir_calls.cuh"
#include "gpu_kernel_annotations.cuh"
#include "gpu_kernel_ranges.cuh"
#include "gpu_kernel_const.cuh"

namespace {
// Resolve names in declaration and assembly text, not just IR operands.
__device__ int lookup(const TuEnv& e,const char* text,unsigned n) {
    return tu_find_sym_ro(e,e.wave_src,e.sym_hash,fnv1a_hash(text,n),text,n);
}

// Find GNU error attributes on prototypes. This is an inlining hint only:
// an actual call to an error function must never be treated as a no-op.
__global__ void diagnostic_prototypes(TokenStreamSoA ts,const TuDesc* tus,TuEnv* envs) {
    const TuDesc& t=tus[blockIdx.x];
    TuEnv& e=envs[blockIdx.x];
    unsigned end=t.tok_start+t.tok_count;
    for (unsigned i=t.tok_start+threadIdx.x;i+4<end;i+=blockDim.x) {
        if (ts.d_kind[i]!=TK_IDENT || (ts.d_val[i]!=fnv1a_hash("__error__",9) &&
            ts.d_val[i]!=fnv1a_hash("error",5)) || ts.d_kind[i+1]!=TK_LPAREN ||
            ts.d_kind[i+2]!=TK_STR || ts.d_kind[i+3]!=TK_RPAREN) continue;
        unsigned lo=i;
        while (lo>t.tok_start && i-lo<64 && ts.d_kind[lo-1]!=TK_SEMI &&
               ts.d_kind[lo-1]!=TK_RBRACE && ts.d_kind[lo-1]!=TK_LBRACE) --lo;
        for (unsigned j=lo;j+1<end && j<i+64 && ts.d_kind[j]!=TK_SEMI;++j) {
            if (ts.d_kind[j]!=TK_IDENT || ts.d_kind[j+1]!=TK_LPAREN) continue;
            int sid=lookup(e,ts.d_src+ts.d_off[j],ts.d_len[j]);
            if (sid>=0 && e.syms[sid].kind==SYM_FUNC && !e.syms[sid].is_defined)
                e.syms[sid].diagnostic_depth=1;
        }
    }
}

// Publish small private wrappers bottom up. Helpers with other (unknown)
// dependencies remain out of line. Staging writes are disjoint from IR.
__global__ void diagnostic_wrappers(const TuDesc* tus,TuEnv* envs,FuncJob* jobs,
                                     const IrFuncMeta* meta,const IrOp* arena) {
    const TuDesc& t=tus[blockIdx.x];
    TuEnv& e=envs[blockIdx.x];
    unsigned end=t.func_start+t.func_count;
    for (unsigned depth=2;depth<=5;++depth) {
        for (unsigned id=t.func_start+threadIdx.x;id<end;id+=blockDim.x) {
            FuncJob& j=jobs[id];
            const IrFuncMeta& m=meta[id];
            if (j.sym_id>=e.num_syms || !(j.func_flags&1u) || j.error_code ||
                m.ir_len>256 || e.syms[j.sym_id].diagnostic_depth) continue;
            unsigned level=0;
            for (unsigned i=0;i<m.ir_len;++i) {
                const IrOp& o=arena[m.ir_off+i];
                if (o.op!=IR_CALL_SYM) continue;
                if (o.imm>=e.num_syms || !e.syms[o.imm].diagnostic_depth) { level=0; break; }
                level=max(level,(unsigned)e.syms[o.imm].diagnostic_depth);
            }
            if (level+1==depth) j.func_flags|=1u<<30;
        }
        __syncthreads();
        for (unsigned id=t.func_start+threadIdx.x;id<end;id+=blockDim.x) {
            FuncJob& j=jobs[id];
            if (j.func_flags&(1u<<30)) {
                j.func_flags&=~(1u<<30);
                e.syms[j.sym_id].diagnostic_depth=depth;
            }
        }
        __syncthreads();
    }
}

// An argument that is never read in a private scalar callee cannot keep
// an entire operation table alive. Only remove address materialization,
// never a read (including a volatile one) or a side-effecting expression.
__device__ bool unused_param(const TuEnv& e,const FuncJob& j,const IrOp* p,unsigned n,
                             unsigned arg,unsigned argc) {
    const uint8_t gp[]={RDI,RSI,RDX,RCX,R8,R9};
    if (j.error_code || j.type_id>=e.num_types || n>256 || n<argc+5 || !o2_frame(p,n)) return false;
    const TypeRec& ft=e.types[j.type_id];
    if (ft.kind!=TY_FUNC || ft.is_variadic || ft.members_count!=argc || ty_is_agg(e.types[ft.base])) return false;
    for (unsigned k=0;k<argc;k++) {
        const IrOp& a=p[3+k];
        if (!o2_scalar(e.types[e.params[ft.members_start+k].type_id]) ||
            a.op!=IR_MOV_MR64 || a.r1!=RBP || a.r2!=gp[k]) return false;
    }
    int slot=(int)p[3+arg].imm;
    for (unsigned i=3+argc;i<n-2;++i) {
        const IrOp& x=p[i];
        if (x.op==IR_LEA || x.op>=IR_REP_MOVSB || x.op==IR_CALL_R64 || x.flags) return false;
        if (x.op>=IR_MOV_RM64 && x.op<=IR_MOVZX_RM16 && x.r2==RBP &&
            kernel_ranges::overlap((int)x.imm,8,slot,8)) return false;
        if (x.op==IR_MOV_RR64 && x.r2==RBP) return false;
        // D1 reads parameters exclusively through their homes. Reject
        // direct uses of the incoming register before the next call.
        if (x.r1==gp[arg] || x.r2==gp[arg]) return false;
    }
    return true;
}

__device__ bool symbol_address(const IrOp& o) {
    return o.op==IR_MOV_SYM_32S || (o.op==IR_LEA_RIP_RELOC && o.r2==REL_SYM);
}

__global__ void private_arguments(const TuDesc* tus,const TuEnv* envs,const FuncJob* jobs,
                                  const IrFuncMeta* meta,IrOp* arena) {
    const TuDesc& t=tus[blockIdx.x];
    const TuEnv& e=envs[blockIdx.x];
    unsigned end=t.func_start+t.func_count;
    for (unsigned id=t.func_start+threadIdx.x;id<end;id+=blockDim.x) {
        const IrFuncMeta& m=meta[id];
        if (jobs[id].error_code || m.ir_len<=256) continue;
        IrOp* p=arena+m.ir_off;
        for (unsigned i=3;i+8<m.ir_len;++i) {
            IrOp& a=p[i];
            const IrOp& b=p[i+1];
            if (!symbol_address(a) || a.r1!=RAX || a.flags || b.op!=IR_MOV_MR64 ||
                b.r1!=RBP || b.r2!=RAX || b.aux!=O2_ARG_SLOT) continue;
            unsigned c=i+6;
            while (c<i+12 && c<m.ir_len && p[c].op==IR_MOV_RM64) ++c;
            if (c==i+6 || c+1>=m.ir_len || p[c].op!=IR_CALL_SYM || p[c].imm>=e.num_syms) continue;
            const SymRec& s=e.syms[p[c].imm];
            if (s.linkage!=LINK_STATIC || s.no_inline || s.is_weak || s.is_alias) continue;
            O2Args args;
            unsigned start;
            args.regs=c-i-6;
            if (!o2_call_window(p,m.ir_len,c,args,0,start) || start!=i+2 ||
                p[c-1].imm!=b.imm || p[c-1].aux!=O2_ARG_SLOT || kernel_ranges::entered(p,m.ir_len,i+1,c)) continue;
            for (unsigned k=t.func_start;k<end;++k) if (jobs[k].sym_id==p[c].imm) {
                if (unused_param(e,jobs[k],arena+meta[k].ir_off,meta[k].ir_len,args.regs-1,args.regs))
                    a={IR_MOV_RI64,RAX,0,0,0,0};
                break;
            }
        }
    }
}

// GCC lowers a call through a known function address (including statement
// expressions) to a direct branch. This matters for static-call patch sites:
// objtool needs a relocation to the trampoline, not an indirect thunk.
__device__ void simplify_addresses(IrOp* p,unsigned n,const TuEnv& e) {
    for (unsigned i=0;i<n;++i) {
        IrOp& a=p[i];
        if (!symbol_address(a) || a.imm>=e.num_syms || a.flags&0x30) continue;
        for (unsigned k=i+1;k<n && k<=i+5;++k) {
            IrOp& b=p[k];
            if (b.op==IR_NOP) continue;
            if (symbol_address(b) || o2_imm(b.op)) {
                if (b.r1!=a.r1) continue;
                a.op=IR_NOP;
            } else if (b.op==IR_CALL_R64 && b.r1==a.r1 && !a.aux && e.syms[a.imm].kind==SYM_FUNC &&
                       a.r1==R10 && !kernel_ranges::entered(p,n,i+1,k)) {
                b={IR_CALL_SYM,0,0,b.flags,0,a.imm};
                a.op=IR_NOP;
            }
            break;
        }
    }
}

enum Use : unsigned {
    Ordinary=1, Init=2, NoInstr=4, Ref=8, MemInit=16, Exit=32, MemExit=64, Used=127
};

__device__ unsigned section_use(const TuEnv& e,unsigned section) {
    if (section<SEC_FIRST_CUSTOM || section-SEC_FIRST_CUSTOM>=e.num_custom_secs) return Ordinary;
    const CustomSecRec& c=e.custom_secs[section-SEC_FIRST_CUSTOM];
    const char* name=tu_str_ptr(e,e.wave_src,c.name_off);
    if (c.name_len>=6 && dev_streq_cstr(name,6,".init.")) return Init;
    if (c.name_len>=9 && dev_streq_cstr(name,9,".meminit.")) return MemInit;
    if (c.name_len>=6 && dev_streq_cstr(name,6,".exit.")) return Exit;
    if (c.name_len>=9 && dev_streq_cstr(name,9,".memexit.")) return MemExit;
    if (c.name_len>=5 && dev_streq_cstr(name,5,".ref.")) return Ref;
    if (dev_streq_cstr(name,c.name_len,".noinstr.text") ||
        dev_streq_cstr(name,c.name_len,".cpuidle.text") ||
        dev_streq_cstr(name,c.name_len,".entry.text") ||
        (c.name_len>=13 && dev_streq_cstr(name,13,".text..__x86."))) return NoInstr;
    return Ordinary;
}

// A non-inlined helper executes in its own section. Fixed definitions break
// propagation; an external inline body may require noinstr but never expires.
__device__ bool inherits_section(const FuncJob& j,const SymRec& fn) {
    if (fn.section!=SEC_TEXT || fn.keep_out_of_line) return false;
    return fn.linkage==LINK_STATIC || (fn.linkage==LINK_GLOBAL && (j.func_flags&(1u<<26)) &&
        !fn.no_inline && !fn.is_weak && !fn.is_alias && !fn.asm_name_len);
}

__device__ unsigned destination(unsigned u) {
    if (u&NoInstr) return NoInstr;
    if ((u&Ordinary) || ((u&(Init|MemInit)) && (u&(Exit|MemExit)))) return 0;
    // __ref callers explicitly guard use of discardable code. A shared
    // helper must remain resident even if all its other callers are __init.
    if (u&Ref) return Ref;
    if (u&MemInit) return MemInit;
    if (u&MemExit) return MemExit;
    return u;
}

__device__ unsigned named_section(TuEnv& e,const char* name,bool code) {
    unsigned len=dev_strlen(name);
    for (unsigned i=0;i<e.num_custom_secs;++i) {
        const auto& c=e.custom_secs[i];
        if (dev_streq(tu_str_ptr(e,e.wave_src,c.name_off),c.name_len,name,len)) return SEC_FIRST_CUSTOM+i;
    }
    if (e.num_custom_secs>=e.max_custom_secs || len>=e.synth_cap-e.synth_used) return 0;
    unsigned start=e.synth_used;
    for (unsigned i=0;i<=len;++i) e.synth_names[start+i]=name[i];
    e.synth_used+=len+1;
    return tu_get_or_add_custom_sec(e,e.wave_src,start|0x80000000u,len,code,true,false,16);
}

// Data relocation offsets are still in original TU staging coordinates,
// including for custom sections. Only private default data may disappear.
__device__ unsigned data_owner(const TuEnv& e,unsigned off) {
    for (unsigned i=e.num_syms;i-->0;) {
        const SymRec& s=e.syms[i];
        if (s.kind==SYM_VAR && s.is_defined && s.section==SEC_DATA && !s.is_alias &&
            s.type_id<e.num_types && (uint64_t)s.val<=off && off-s.val<e.types[s.type_id].size+s.flex_bytes) return i;
    }
    return UINT32_MAX;
}

__device__ bool mark(unsigned* state,unsigned count,unsigned id,unsigned mode) {
    if (id>=count || !mode) return false;
    return (atomicOr(state+id,mode)&mode)!=mode;
}

__device__ bool mark_target(const TuEnv& e,unsigned* state,unsigned kind,unsigned target,unsigned mode) {
    if (kind==REL_DATA) target=data_owner(e,target);
    else if (kind!=REL_SYM) return false;
    return mark(state,e.num_syms,target,mode);
}

__device__ void asm_roots(const TuEnv& e,unsigned* state,const char* text,unsigned len) {
    for (unsigned i=0;i<len;) {
        if (!is_ident_start_ch(text[i])) { ++i; continue; }
        unsigned start=i++;
        while (i<len && is_ident_cont_ch(text[i])) ++i;
        int id=lookup(e,text+start,i-start);
        if (id>=0) mark(state,e.num_syms,id,Ordinary);
    }
}

// A constant-false do/while between a statement and __builtin_unreachable
// still produces a test in functions with opaque asm. Fold only when the
// definitions and flags die at the trap, with no incoming edge to the test.
// Never infer that a UD2 *inside* asm is fatal: WARN can resume after it.
__device__ void fold_trap_edges(IrOp* p,unsigned n) {
    for (unsigned i=3;i<n;++i) {
        if (p[i].op!=IR_UD2) continue;
        auto prev=[&](unsigned k) {
            while (k && p[k-1].op==IR_NOP) --k;
            return k ? k-1 : n;
        };
        unsigned j=prev(i);
        if (j==n || p[j].op!=IR_JCC || p[j].r1!=CC_NE) continue;
        unsigned t=prev(j);
        if (t==n || (p[t].op!=IR_TEST_RR64 && p[t].op!=IR_TEST_RR32) || p[t].r1!=p[t].r2) continue;
        unsigned m=prev(t);
        if (m==n || !o2_imm(p[m].op) || p[m].imm || p[m].r1!=p[t].r1 ||
            kernel_ranges::entered(p,n,m+1,j)) continue;
        p[m].op=p[t].op=p[j].op=IR_NOP;
    }
}

// For private noreturn inference accept only straight-line asm. Numeric
// labels and out-of-line metadata do not introduce exits. Treat unidentified
// instructions, raw machine code and unmatched sections conservatively.
__device__ bool closed_asm(const char* s,unsigned n) {
    bool metadata=false;
    for (unsigned i=0;i<n;) {
        unsigned end=i;
        while (end<n && s[end]!='\n' && s[end]!=';') ++end;
        while (i<end && is_space_ch(s[i])) ++i;
        unsigned start=i;
        while (i<end && is_digit_ch(s[i])) ++i;
        if (i>start && i<end && s[i]==':') {
            ++i;
            while (i<end && is_space_ch(s[i])) ++i;
            start=i;
        }
        while (i<end && !is_space_ch(s[i])) ++i;
        auto is=[&](const char* word) { return dev_streq_cstr(s+start,i-start,word); };
        if (i==start || s[start]=='#') { i=end+1; continue; }
        if (is(".pushsection") && !metadata) metadata=true;
        else if (is(".popsection") && metadata) metadata=false;
        else if (metadata) {
            if (!is(".long") && !is(".word") && !is(".org")) return false;
        } else if (!is("nop") && !is("ud2") && !is("incl") && !is("decl") &&
                   !is("addl") && !is("subl")) return false;
        i=end+1;
    }
    return !metadata;
}

// Calls across translation units use declaration attributes only. For a
// private function we can also prove non-return from the final machine CFG.
// Keep this bit separate from both lifetime bytes in the per-symbol map.
constexpr unsigned NeverReturns=1u<<16;

__device__ bool ends_call(const IrOp& a,unsigned ns,unsigned* state) {
    return a.op==IR_CALL_SYM && (a.r1 ||
           (a.imm<ns && (atomicOr(state+(unsigned)a.imm,0u)&NeverReturns)));
}

// Compute the minimum incoming depth, not a lexical nesting count: an early
// return may end a region on just one arm of a conditional. UINT32_MAX means
// unreached, 1 means depth zero, 0 conservatively absorbs underflow. The
// D3 byte-offset map is free until lowering and has one word per IR op.
__device__ void instrumentation_depth(const TuEnv& e,const IrOp* p,unsigned n,
                                       unsigned* depth,unsigned* state) {
    if (!n) return;
    depth[0]=1;
    for (unsigned i=1;i<n;++i) depth[i]=UINT32_MAX;
    bool again;
    do {
        again=false;
        for (unsigned i=0;i<n;++i) {
            unsigned level=depth[i];
            if (level==UINT32_MAX) continue;
            const IrOp& a=p[i];
            auto edge=[&](uint64_t to) {
                if (to<n && level<depth[to]) {
                    depth[to]=level;
                    again|=to<=i;
                }
            };
            if (a.op==IR_INLINE_ASM) {
                const char* s=e.asm_text+(unsigned)a.imm;
                unsigned len=a.imm>>32;
                if (level) level=max(0,(int)level+instrumentation_delta(s,len));
                // asm goto uses .Lclbl_<sym>[_i<inline-id>]_<C label>.
                for (unsigned k=0;k+7<len;++k) {
                    if (s[k]!='.' || !dev_streq_cstr(s+k,7,".Lclbl_")) continue;
                    k+=7;
                    while (k<len && is_digit_ch(s[k])) ++k;
                    if (k==len || s[k]!='_') continue;
                    unsigned start=++k;
                    while (k<len && is_ident_cont_ch(s[k])) ++k;
                    for (unsigned j=0;j<n;++j) {
                        const IrOp& l=p[j];
                        if (l.op!=IR_CLABEL) continue;
                        unsigned name=start;
                        if (l.aux) {
                            if (name==k || s[name++]!='i') continue;
                            unsigned id=0;
                            while (name<k && is_digit_ch(s[name])) id=10*id+s[name++]-'0';
                            if (id!=l.aux || name==k || s[name++]!='_') continue;
                        }
                        if (dev_streq(s+name,k-name,tu_str_ptr(e,e.wave_src,(unsigned)l.imm),l.imm>>32)) edge(j);
                    }
                }
            }
            if (ir_edge(a.op) || a.op==IR_DISPATCH) edge(a.imm);
            if (a.op!=IR_JMP && a.op!=IR_DISPATCH && a.op!=IR_RET && a.op!=IR_UD2 &&
                !(a.op==IR_CASE && a.r1) && !ends_call(a,e.num_syms,state)) edge(i+1);
        }
    } while (again);
}

// Closed-world reachability within *one* compilation unit. In particular,
// unrelated top-level assembler does not make every private function a root.
// Propagate lifetimes along actual data and code relocations to a fixed point.
__global__ void kernel_closure(const TuDesc* tus,TuEnv* envs,FuncJob* jobs,IrFuncMeta* meta,
                              IrOp* arena,unsigned* scratch,unsigned stride,unsigned* ir_scratch) {
    const TuDesc& t=tus[blockIdx.x];
    TuEnv& e=envs[blockIdx.x];
    unsigned* state=scratch+(size_t)blockIdx.x*stride;
    unsigned lane=threadIdx.x, step=blockDim.x, end=t.func_start+t.func_count, ns=e.num_syms;
    if (t.error_code || ns>stride || e.num_data_relocs>e.max_data_relocs ||
        e.asm_text_used>e.asm_text_cap || e.num_custom_secs>e.max_custom_secs) return;
    unsigned nr=e.num_data_relocs;
    unsigned* owners=nr<=stride-ns ? state+ns : nullptr;
    // Only a multi-TU non-O2 wave can share IR via ICF. Kbuild also uses
    // single-file -O0 overrides, which still require valid CFGs for objtool.
    bool private_ir=(e.compile_flags&CF_OPT_O2) || gridDim.x==1;
    __shared__ unsigned requested;
    if (!lane) requested=0;
    for (unsigned i=lane;i<ns;i+=step) {
        const SymRec& s=e.syms[i];
        unsigned u=0;
        if ((s.kind==SYM_FUNC || s.kind==SYM_VAR) && s.is_defined &&
            (s.linkage!=LINK_STATIC || s.is_alias || s.is_weak || s.asm_name_len || s.keep_out_of_line ||
             (s.is_referenced&2u) || (s.kind==SYM_VAR && s.section!=SEC_DATA))) u=section_use(e,s.section);
        if (s.kind==SYM_FUNC && s.no_return) u|=NeverReturns;
        state[i]=u;
    }
    __syncthreads();
    for (unsigned i=lane;i<ns;i+=step) {
        const SymRec& s=e.syms[i];
        if (s.is_alias && s.alias_len) {
            int id=lookup(e,tu_str_ptr(e,e.wave_src,s.alias_off),s.alias_len);
            if (id>=0) mark(state,ns,id,Ordinary);
        }
    }
    for (unsigned i=lane;i<e.num_top_asms;i+=step)
        asm_roots(e,state,e.asm_text+e.top_asm_offs[i],e.top_asm_lens[i]);
    for (unsigned id=t.func_start+lane;id<end;id+=step) {
        const auto& m=meta[id];
        if (!m.ir_len || (jobs[id].func_flags&16u)) continue;
        if (jobs[id].func_flags&32u) mark(state,ns,jobs[id].sym_id,section_use(e,e.syms[jobs[id].sym_id].section));
        IrOp* p=arena+m.ir_off;
        simplify_addresses(p,m.ir_len,e);
        if (private_ir) fold_trap_edges(p,m.ir_len);
    }
    __syncthreads();
    // Inline asm, spilled expression stacks and frame epilogues can keep
    // a function out of the generic CFG optimizer. Analyze the final IR
    // including asm goto edges before deriving any more relocation roots.
    // Each private job owns the matching slice of the byte-offset map.
    if (private_ir) {
        bool more;
        do {
            bool added=false;
            for (unsigned id=t.func_start+lane;id<end;id+=step) {
                const auto& j=jobs[id];
                const auto& m=meta[id];
                if (!m.ir_len || j.error_code || (j.func_flags&16u) || j.sym_id>=ns) continue;
                const IrOp* p=arena+m.ir_off;
                unsigned* depth=ir_scratch+m.ir_off;
                instrumentation_depth(e,p,m.ir_len,depth,state);
                const SymRec& s=e.syms[j.sym_id];
                if (s.linkage!=LINK_STATIC || s.is_alias || s.is_weak || s.asm_name_len) continue;
                bool terminal=true;
                for (unsigned i=0;i<m.ir_len;++i) {
                    const IrOp& a=p[i];
                    if (depth[i]!=UINT32_MAX && (a.op==IR_RET || a.op==IR_RAW_BYTES ||
                        (a.op==IR_INLINE_ASM && !closed_asm(e.asm_text+(unsigned)a.imm,a.imm>>32)) ||
                        (a.op==IR_CALL_SYM && a.r1))) {
                        terminal=false;
                        break;
                    }
                }
                if (terminal) added|=mark(state,ns,j.sym_id,NeverReturns);
            }
            more=__syncthreads_or(added);
        } while (more);
    }
    for (unsigned id=t.func_start+lane;id<end;id+=step) {
        const auto& m=meta[id];
        if (!m.ir_len || jobs[id].error_code || jobs[id].sym_id>=ns || (jobs[id].func_flags&16u)) continue;
        IrOp* p=arena+m.ir_off;
        if (private_ir) {
            const unsigned* depth=ir_scratch+m.ir_off;
            for (unsigned i=0;i<m.ir_len;++i) if (depth[i]==UINT32_MAX) p[i]={};
        }
        for (unsigned i=0;i<m.ir_len;++i) if (p[i].op==IR_INLINE_ASM)
            asm_roots(e,state,e.asm_text+(unsigned)p[i].imm,p[i].imm>>32);
    }
    for (unsigned i=lane;i<nr;i+=step) {
        const RelocRec& r=e.data_relocs[i];
        unsigned sid=r.src_sec<SEC_FIRST_CUSTOM ? data_owner(e,r.offset) : UINT32_MAX;
        if (owners) owners[i]=sid;
        if (sid>=ns) mark_target(e,state,r.target_kind,r.target_id,section_use(e,r.src_sec));
    }
    __syncthreads();
    bool changed;
    do {
        bool added=false;
        for (unsigned id=t.func_start+lane;id<end;id+=step) {
            const FuncJob& j=jobs[id];
            if ((j.func_flags&16u) || j.sym_id>=ns) continue;
            unsigned bits=atomicOr(state+j.sym_id,0u);
            unsigned u=bits&Used;
            if (!u) continue;
            const SymRec& fn=e.syms[j.sym_id];
            if (!inherits_section(j,fn)) u=section_use(e,fn.section);
            else if (fn.linkage!=LINK_STATIC) u=Ordinary|(u&NoInstr);
            // The second byte records the effective contexts already scanned.
            u&=~(bits>>8);
            if (!u) continue;
            atomicOr(state+j.sym_id,u<<8);
            const IrFuncMeta& m=meta[id];
            const IrOp* p=arena+m.ir_off;
            unsigned* depth=ir_scratch+m.ir_off;
            if ((u&NoInstr) && !private_ir) instrumentation_depth(e,p,m.ir_len,depth,state);
            for (unsigned i=0;i<m.ir_len;++i) {
                const IrOp& a=p[i];
                if (a.op==IR_CALL_SYM) {
                    bool instrumented=(u&NoInstr) && depth[i]!=UINT32_MAX && depth[i]>1;
                    added|=mark(state,ns,a.imm,instrumented ? Ordinary : u);
                } else if (a.op==IR_MOV_RIP_GOT || a.op==IR_MOV_SYM_32S || a.op==IR_LEA_RIP_RELOC)
                    added|=mark_target(e,state,a.op==IR_LEA_RIP_RELOC?a.r2:(unsigned)REL_SYM,a.imm,Ordinary);
            }
        }
        for (unsigned i=lane;i<nr;i+=step) {
            const RelocRec& r=e.data_relocs[i];
            if (r.src_sec>=SEC_FIRST_CUSTOM) continue;
            unsigned sid=owners ? owners[i] : data_owner(e,r.offset);
            if (sid<ns && (atomicOr(state+sid,0u)&Used))
                added|=mark_target(e,state,r.target_kind,r.target_id,Ordinary);
        }
        changed=__syncthreads_or(added);
    } while (changed);

    __shared__ uint8_t sections[Used+1];
    unsigned need=0;
    for (unsigned id=t.func_start+lane;id<end;id+=step) {
        const FuncJob& j=jobs[id];
        if ((j.func_flags&16u) || j.sym_id>=ns || !inherits_section(j,e.syms[j.sym_id])) continue;
        need|=destination(state[j.sym_id]&Used);
    }
    if (need) atomicOr(&requested,need);
    __syncthreads();
    if (!lane) {
        if (requested&Init) sections[Init]=named_section(e,".init.text",true);
        if (requested&MemInit) sections[MemInit]=named_section(e,".meminit.text",true);
        if (requested&Exit) sections[Exit]=named_section(e,".exit.text",true);
        if (requested&MemExit) sections[MemExit]=named_section(e,".memexit.text",true);
        if (requested&Ref) sections[Ref]=named_section(e,".ref.text",true);
        if (requested&NoInstr) sections[NoInstr]=named_section(e,".noinstr.text",true);
        unsigned keep=0;
        for (unsigned i=0;i<nr;++i) {
            const RelocRec r=e.data_relocs[i];
            if (r.src_sec<SEC_FIRST_CUSTOM) {
                unsigned sid=owners ? owners[i] : data_owner(e,r.offset);
                if (sid<ns && !(state[sid]&Used)) continue;
            }
            if (keep!=i) e.data_relocs[keep]=r;
            ++keep;
        }
        e.num_data_relocs=keep;
    }
    __syncthreads();
    for (unsigned id=t.func_start+lane;id<end;id+=step) {
        FuncJob& j=jobs[id];
        if ((j.func_flags&16u) || j.sym_id>=ns) continue;
        SymRec& fn=e.syms[j.sym_id];
        if (!inherits_section(j,fn)) continue;
        unsigned u=state[j.sym_id]&Used;
        if (!u) {
            j.func_flags|=16u;
            meta[id].ir_len=0;
            fn.linkage=LINK_LOCAL;
            fn.is_defined=0;
        } else {
            unsigned dst=destination(u);
            if (dst && sections[dst]) fn.section=sections[dst];
        }
    }
    for (unsigned i=lane;i<ns;i+=step) {
        SymRec& s=e.syms[i];
        if (s.kind==SYM_VAR && s.linkage==LINK_STATIC && s.is_defined &&
            s.section==SEC_DATA && !(state[i]&Used)) { s.linkage=LINK_LOCAL; s.is_defined=0; }
    }
}

// Initialized const records may contain relocations. Keep their contiguous
// backing allocation until the final GAS writer packs the read-only section.
__global__ void readonly_tables(TuEnv* envs) {
    TuEnv& e=envs[blockIdx.x];
    if (threadIdx.x || e.num_syms>e.max_syms || e.num_custom_secs>=e.max_custom_secs ||
        e.num_data_relocs>e.max_data_relocs) return;
    for (unsigned i=0;i<e.num_data_relocs;++i) if (e.data_relocs[i].target_kind==REL_DATA) return;
    unsigned sec=0;
    for (unsigned i=0;i<e.num_syms && e.num_cdata_items<e.max_cdata_items;++i) {
        SymRec& s=e.syms[i];
        if (!s.readonly_record || !s.is_defined || s.is_alias || s.section!=SEC_DATA ||
            s.linkage!=LINK_STATIC || s.type_id>=e.num_types) continue;
        unsigned size=e.types[s.type_id].size+s.flex_bytes, align=e.types[s.type_id].align;
        if (!size || size+s.val>e.data_size || s.val<0) continue;
        if (!sec) sec=named_section(e,".rodata.gpucc",false);
        if (!sec) return;
        // Preserve any explicit over-alignment evident in the storage layout.
        while (align && align<4096 && !(s.val&(2*align-1))) align*=2;
        CustomSecRec& c=e.custom_secs[sec-SEC_FIRST_CUSTOM];
        c.align=max(c.align,align);
        s.section=sec;
        e.cdata_items[e.num_cdata_items++]={i,(unsigned)s.val,size,align,0,(uint8_t)(sec-SEC_FIRST_CUSTOM),{}};
        for (unsigned k=0;k<e.num_data_relocs;++k) {
            RelocRec& r=e.data_relocs[k];
            if (r.src_sec<SEC_FIRST_CUSTOM && r.offset>=s.val && r.offset<s.val+size) r.src_sec=sec;
        }
    }
}
} // namespace

void gpu_kernel_prepare(TokenStreamSoA ts,const TuDesc* tus,TuEnv* envs,FuncJob* jobs,
                        IrFuncMeta* meta,IrOp* arena,unsigned count) {
    diagnostic_prototypes<<<count,256>>>(ts,tus,envs);
    diagnostic_wrappers<<<count,128>>>(tus,envs,jobs,meta,arena);
    kernel_const::specialize_calls<<<count,128>>>(tus,envs,jobs,meta,arena);
    k_kernel_ranges<<<count,128>>>(tus,envs,jobs,meta,arena);
    private_arguments<<<count,128>>>(tus,envs,jobs,meta,arena);
}

void gpu_kernel_finish(const TuDesc* tus,TuEnv* envs,FuncJob* jobs,IrFuncMeta* meta,
                       IrOp* arena,unsigned count,unsigned* scratch,unsigned stride,unsigned* ir_scratch) {
    kernel_closure<<<count,128>>>(tus,envs,jobs,meta,arena,scratch,stride,ir_scratch);
    readonly_tables<<<count,1>>>(envs);
}
