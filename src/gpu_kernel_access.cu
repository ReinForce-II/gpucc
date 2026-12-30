#include "gpu_ir_defs.cuh"
#include "gpu_ir_calls.cuh"
#include "gpu_kernel_annotations.cuh"

namespace {
// D1 makes a boolean join even when only one predecessor has executed
// STAC. Objtool follows both successors of every conditional, so encode the
// known continuation on each constant edge, including its RAX and flags.
__device__ bool tested(const IrOp& a) {
    return (a.op==IR_TEST_RR64 || a.op==IR_TEST_RR32) && a.r1==RAX && a.r2==RAX;
}
__device__ bool equality(const IrOp& a) { return a.r1==CC_E || a.r1==CC_NE; }
__device__ bool predicate(const IrOp& a) {
    return a.op==IR_SETCC && a.r2==RAX && equality(a);
}
__device__ bool entered(const IrOp* p,unsigned n,unsigned first,unsigned last) {
    for (unsigned i=3;i<n;++i)
        if (ir_edge(p[i].op) && p[i].imm>=first && p[i].imm<=last) return true;
    return false;
}
__device__ void thread_result(IrOp* p,unsigned& n,unsigned cap) {
    for (unsigned i=3;i+1<n;++i) {
        if (!o2_imm(p[i].op) || p[i].r1!=RAX || p[i].imm>1) continue;
        bool value=p[i].imm;
        unsigned edge=i+1;
        while (edge+1<n && tested(p[edge]) && predicate(p[edge+1])) {
            value^=p[edge+1].r1==CC_E;
            edge+=2;
        }
        if (edge>=n || p[edge].op!=IR_JMP || p[edge].imm>=n) continue;
        unsigned j=p[edge].imm;
        while (j+1<n && tested(p[j]) && predicate(p[j+1])) {
            value^=p[j+1].r1==CC_E;
            j+=2;
        }
        if (j+1>=n || !tested(p[j]) || p[j+1].op!=IR_JCC || !equality(p[j+1]) ||
            entered(p,n,i+1,edge)) continue;
        unsigned next=(value^(p[j+1].r1==CC_E)) ? p[j+1].imm : j+2;
        IrOp test=p[j];
        if (edge==i+1) {
            // A plain int return has no SETcc pair to reuse. Open one
            // slot to preserve the flags delivered to the chosen arm.
            if (n>=cap) continue;
            for (unsigned k=3;k<n;++k) if (ir_edge(p[k].op) && p[k].imm>=edge) ++p[k].imm;
            for (unsigned k=n;k>edge;--k) p[k]=p[k-1];
            ++n;
            if (next>=edge) ++next;
            if (j>=edge) ++j;
            ++edge;
        }
        p[i].imm=value;
        p[i+1]=test;
        for (unsigned k=i+2;k<edge;++k) p[k]={};
        unsigned join=p[edge].imm;
        p[edge].imm=next;
        // No labels or side effects in the TEST/SETcc chain. Remove it
        // only after redirecting its last predecessor, never a fallthrough.
        if (join>3 && p[join-1].op==IR_JMP && !entered(p,n,join,j+1))
            for (unsigned k=join;k<=j+1;++k) p[k]={};
    }
}

__device__ bool access_op(const TuEnv& e,const IrOp& a,const char* name) {
    if (a.op!=IR_INLINE_ASM) return false;
    const char* s=e.asm_text+(unsigned)a.imm;
    unsigned len=a.imm>>32;
    for (unsigned i=0;i+4<=len;++i) {
        if (s[i]==name[0] && (!i || !is_ident_cont_ch(s[i-1])) &&
            (i+4==len || !is_ident_cont_ch(s[i+4])) && dev_streq_cstr(s+i,4,name)) return true;
    }
    return false;
}

__device__ bool isolated(const TuEnv& e,unsigned sec) {
    if (sec<SEC_FIRST_CUSTOM || sec-SEC_FIRST_CUSTOM>=e.num_custom_secs) return false;
    const CustomSecRec& c=e.custom_secs[sec-SEC_FIRST_CUSTOM];
    return dev_streq_cstr(tu_str_ptr(e,e.wave_src,c.name_off),c.name_len,".noinstr.text");
}

// Copy an asm-goto's symbolic C labels into the caller's private namespace.
// Numeric local labels (1b/1f) are self-relative and need no adjustment.
__device__ unsigned decimal(char* out,unsigned x) {
    unsigned n=0;
    do { out[n++]='0'+x%10; x/=10; } while (x);
    for (unsigned k=0;k<n/2;++k) { char a=out[k]; out[k]=out[n-1-k]; out[n-1-k]=a; }
    return n;
}
__device__ unsigned relocate(const char* s,unsigned len,unsigned from,unsigned to,unsigned site,char* out) {
    unsigned used=0;
    for (unsigned i=0;i<len;) {
        if (i+7<len && s[i]=='.' && dev_streq_cstr(s+i,7,".Lclbl_")) {
            unsigned j=i+7,id=0;
            while (j<len && is_digit_ch(s[j])) id=id*10+s[j++]-'0';
            if (id!=from || j>=len || s[j]!='_') return UINT32_MAX;
            char prefix[32]=".Lclbl_";
            unsigned n=7+decimal(prefix+7,to);
            prefix[n++]='_'; prefix[n++]='i'; n+=decimal(prefix+n,site);
            if (out) for (unsigned k=0;k<n;++k) out[used+k]=prefix[k];
            used+=n;
            i=j;
        } else {
            if (out) out[used]=s[i];
            ++used; ++i;
        }
    }
    return used;
}

__device__ bool frame_load(const IrOp& a) {
    return (a.op==IR_LEA || (a.op>=IR_MOV_RM64 && a.op<=IR_MOVZX_RM16)) && a.r2==RBP;
}
__device__ bool frame_store(const IrOp& a) {
    return a.op>=IR_MOV_MR64 && a.op<=IR_MOV_MR8 && a.r1==RBP;
}

// Recognize a last argument with a single literal definition adjacent to
// the verified D1 argument window. Do not propagate through an escaped or
// overwritten parameter home, including partial stores via another width.
struct Argument {
    int home=0;
    unsigned target=UINT32_MAX;
    bool bit=false;

    __device__ bool bind(const TuEnv& e, const IrOp* p,unsigned n,unsigned start,unsigned c,
                         const IrOp* q,unsigned end,unsigned argc) {
        if (!argc || start<5 || end<=2+argc || p[start-1].op!=IR_MOV_MR64 ||
            p[start-1].r1!=RBP || p[start-1].r2!=RAX || p[start-1].imm!=p[c-1].imm) return false;
        const IrOp& save=q[2+argc];
        if (!frame_store(save) || save.r2!=p[c-1].r1 || (int64_t)save.imm>=0) return false;
        unsigned i=start-2;
        bool invert=false;
        while (i>=5 && predicate(p[i]) && tested(p[i-1])) { invert^=p[i].r1==CC_E; i-=2; }
        if (p[i].r1!=RAX || entered(p,n,i+1,start)) return false;
        if (p[i].op==IR_MOV_SYM_32S && i==start-2 && !p[i].aux && p[i].imm<e.num_syms &&
            e.syms[p[i].imm].kind==SYM_FUNC && save.op==IR_MOV_MR64) target=p[i].imm;
        else if (o2_imm(p[i].op) && p[i].imm<=1) bit=p[i].imm^invert;
        else return false;
        for (unsigned j=3;j<end;++j) {
            const IrOp& a=q[j];
            if ((frame_store(a) && j!=argc+2) || (a.op==IR_LEA && a.r2==RBP)) {
                unsigned len=a.op==IR_LEA ? a.aux : 8;
                if (!len || ((int64_t)a.imm<(int64_t)save.imm+8 && (int64_t)a.imm+len>(int64_t)save.imm)) return false;
            }
            if (ir_edge(a.op) && a.imm<=2+argc) return false;
        }
        home=(int)save.imm;
        return true;
    }

    // An indirect D1 call pushes its pointer, evaluates the arguments,
    // pops it to a private slot and reloads it into R10 after alignment.
    __device__ bool direct(const IrOp* q,unsigned end,unsigned call) const {
        if (!home || target==UINT32_MAX || call<12 || q[call].r1!=R10 ||
            q[call-1].op!=IR_MOV_RM64 || q[call-1].r1!=R10 || q[call-1].r2!=RBP) return false;
        unsigned i=call-1;
        // D1 may set AL even for an indirect call with GP arguments.
        if (q[i-1].op==IR_MOV_RI32 && q[i-1].r1==RAX && !q[i-1].imm) --i;
        while (i>9 && q[i-1].op==IR_MOV_RM64 && q[i-1].r2==RBP && q[i-1].r1!=R10) --i;
        if (i<11 || q[i-1].op!=IR_MOV_MR64 || q[i-1].r1!=RSP || q[i-1].r2!=R11 ||
            q[i-2].op!=IR_AND_RI64 || q[i-2].r1!=RSP || q[i-3].op!=IR_SUB_RI64 || q[i-3].r1!=RSP ||
            q[i-4].op!=IR_MOV_RR64 || q[i-4].r1!=R11 || q[i-4].r2!=RSP ||
            q[i-5].op!=IR_MOV_MR64 || q[i-5].r1!=RBP || q[i-5].r2!=RAX || q[i-5].imm!=q[call-1].imm ||
            q[i-6].op!=IR_POP || q[i-6].r1!=RAX) return false;
        for (unsigned k=i-7;k>3;--k) {
            const IrOp& a=q[k];
            if (a.op==IR_PUSH) return a.r1==RAX && q[k-1].op==IR_MOV_RM64 && q[k-1].r1==RAX &&
                q[k-1].r2==RBP && (int)q[k-1].imm==home && !entered(q,end,k,call);
            if (!frame_load(a) && !frame_store(a) && !o2_imm(a.op)) return false;
        }
        return false;
    }
};

// These contexts cannot use the normal out-of-line ABI: calls between
// STAC and CLAC, and calls from noinstr to a wrapper with an otherwise
// dynamic parameter. Copy only private functions with exact scalar windows.
__device__ bool splice(TuEnv& e,unsigned caller,IrOp* p,unsigned& n,unsigned cap,unsigned c,
                        const FuncJob& job,const IrOp* q,unsigned count,unsigned site,bool specialize) {
    if (job.error_code || job.type_id>=e.num_types || count>1536 || !o2_frame(q,count) ||
        q[2].imm>2048 || p[2].imm+q[2].imm>4096) return false;
    const TypeRec& ft=e.types[job.type_id];
    O2Args args;
    unsigned start;
    if (ft.kind!=TY_FUNC || ft.is_variadic || ft.base>=e.num_types ||
        (ft.base!=TID_VOID && !o2_scalar(e.types[ft.base])) || !args.classify(ft,e,false) || args.fp ||
        !o2_call_window(p,n,c,args,0,start) || entered(p,n,start+1,c+1)) return false;
    unsigned end=count-2, body=end-3, dest=c-4;
    // The six alignment/call instructions are already owned by this site.
    // Pad short expansions in place rather than shifting the tail twice.
    unsigned growth=body>6 ? body-6 : 0;
    if (growth>cap-n) return false;
    Argument arg;
    // A private helper which opens or closes an instrumentation region
    // must execute in the caller's CFG. A machine return would otherwise
    // terminate the annotation's scope before its matching boundary.
    if (specialize && !args.regs) {
        int delta=0;
        for (unsigned i=3;i<end;++i) if (q[i].op==IR_INLINE_ASM)
            delta+=instrumentation_delta(e.asm_text+(unsigned)q[i].imm,q[i].imm>>32);
        if (!delta) return false;
        specialize=false;
    }
    if (specialize && !arg.bind(e,p,n,start,c,q,end,args.regs)) return false;
    unsigned bytes=0, direct=0, branch=0;
    bool take=false;
    for (unsigned i=3;i<end;++i) {
        const IrOp& a=q[i];
        if (ir_edge(a.op) && (a.imm<3 || a.imm>end)) return false;
        if ((frame_load(a) || frame_store(a)) && ((int64_t)a.imm>=0 || (int64_t)a.imm<-(int64_t)q[2].imm)) return false;
        if (a.op==IR_CALL_SYM && (a.imm==caller || a.imm==job.sym_id || o2_setjmp(a,e))) return false;
        if (a.op==IR_RAW_BYTES || a.op==IR_RET || a.op==IR_LEAVE || a.op==IR_PROLOGUE_SUB_RSP ||
            (a.op==IR_SUB_RR64 && a.r1==RSP) || (a.op==IR_CLABEL && a.aux) ||
            (a.op==IR_MOV_RR64 && (a.r2==RBP || (a.r2==RSP && a.r1!=R11))) ||
            (a.op==IR_XMEM && (a.r2==RBP || (a.aux>>8)))) return false;
        if (a.op==IR_INLINE_ASM) {
            const char* s=e.asm_text+(unsigned)a.imm;
            unsigned len=a.imm>>32;
            bool labels=false;
            for (unsigned j=0;j<len;++j) {
                if (s[j]=='%' && j+4<=len && (s[j+1]=='r' || s[j+1]=='e') &&
                    (s[j+2]=='b' || s[j+2]=='s') && s[j+3]=='p') return false;
                if (s[j]=='.' && j+7<=len && dev_streq_cstr(s+j,7,".Lclbl_")) labels=true;
            }
            if (labels) {
                unsigned size=relocate(s,len,job.sym_id,caller,site,nullptr);
                if (size==UINT32_MAX || size>=e.asm_text_cap-bytes) return false;
                bytes+=size+1;
            }
        }
        if (a.op==IR_CALL_R64) {
            if (direct || !arg.direct(q,end,i)) return false;
            direct=i;
        }
        if (arg.home && arg.target==UINT32_MAX && a.r1==RAX && a.r2==RBP &&
            (int)a.imm==arg.home && (a.op==IR_MOVZX_RM8 ||
             (a.op==IR_MOV_RM64 && q[2+args.regs].op==IR_MOV_MR64) ||
             (a.op==IR_MOV_RM32 && q[2+args.regs].op<=IR_MOV_MR32))) {
            unsigned j=i+1;
            bool value=arg.bit;
            while (j+1<end && tested(q[j]) && predicate(q[j+1])) {
                value^=q[j+1].r1==CC_E; j+=2;
            }
            if (j+1<end && tested(q[j]) && q[j+1].op==IR_JCC && equality(q[j+1]) && !entered(q,end,i+1,j+1)) {
                branch=j+1;
                take=value^(q[branch].r1==CC_E);
            }
        }
    }
    if (specialize && !direct && !branch) return false;
    unsigned text=0;
    if (bytes) {
        text=tu_alloc_asm_text(e,bytes);
        if (text==UINT32_MAX) return false;
    }
    unsigned frame=p[2].imm;
    for (unsigned i=3;i<n;++i) if (ir_edge(p[i].op) && p[i].imm>=c+2) p[i].imm+=growth;
    for (unsigned i=start;i<dest;++i) p[i]=p[i+4];
    if (growth) for (unsigned i=n;i>c+2;--i) p[i-1+growth]=p[i-1];
    for (unsigned i=dest+body;i<c+2;++i) p[i]={};
    for (unsigned i=3;i<end;++i) {
        IrOp a=q[i];
        if (frame_load(a) || frame_store(a)) a.imm-=frame;
        if (i==direct) a={IR_CALL_SYM,0,0,0,0,arg.target};
        if (i==branch) a.op=take ? IR_JMP : IR_NOP;
        if (ir_edge(a.op)) a.imm+=dest-3;
        if (a.op==IR_CLABEL) a.aux=site;
        if (a.op==IR_INLINE_ASM && bytes) {
            const char* s=e.asm_text+(unsigned)a.imm;
            unsigned len=a.imm>>32;
            for (unsigned j=0;j+7<=len;++j) if (s[j]=='.' && dev_streq_cstr(s+j,7,".Lclbl_")) {
                unsigned size=relocate(s,len,job.sym_id,caller,site,e.asm_text+text);
                e.asm_text[text+size]=0;
                a.imm=((uint64_t)size<<32)|text;
                text+=size+1;
                break;
            }
        }
        p[dest+i-3]=a;
    }
    p[2].imm+=q[2].imm;
    n+=growth;
    return true;
}

// Candidates are immutable during expansion. In particular, a function
// opening a user-access window cannot be both a source and a destination.
__global__ void expand_regions(const TuDesc* tus,TuEnv* envs,FuncJob* jobs,IrFuncMeta* meta,
                               IrOp* arena,unsigned* scratch,unsigned stride,unsigned capacity) {
    const TuDesc& t=tus[blockIdx.x];
    TuEnv& e=envs[blockIdx.x];
    unsigned* map=scratch+(size_t)blockIdx.x*stride;
    unsigned end=t.func_start+t.func_count;
    if (e.num_syms>stride) return;
    for (unsigned i=threadIdx.x;i<e.num_syms;i+=blockDim.x) map[i]=UINT32_MAX;
    __syncthreads();
    for (unsigned id=t.func_start+threadIdx.x;id<end;id+=blockDim.x) {
        const FuncJob& j=jobs[id];
        const IrFuncMeta& m=meta[id];
        if (j.sym_id>=e.num_syms) continue;
        const SymRec& s=e.syms[j.sym_id];
        bool candidate=!j.error_code && (j.func_flags&1u) && s.linkage==LINK_STATIC &&
            s.is_defined && s.section==SEC_TEXT && !s.keep_out_of_line && !s.asm_name_len &&
            !s.is_weak && !s.is_alias && !s.no_inline && m.ir_len && m.ir_len<=1536 &&
            (uint64_t)m.ir_off+m.ir_len<=capacity;
        if (candidate) for (unsigned i=0;i<m.ir_len;++i)
            if (access_op(e,arena[m.ir_off+i],"stac")) { candidate=false; break; }
        if (atomicCAS(map+j.sym_id,UINT32_MAX,candidate?id:UINT32_MAX-1)!=UINT32_MAX)
            atomicExch(map+j.sym_id,UINT32_MAX-1);
    }
    __syncthreads();
    for (unsigned id=t.func_start+threadIdx.x;id<end;id+=blockDim.x) {
        const FuncJob& j=jobs[id];
        IrFuncMeta& m=meta[id];
        unsigned n=m.ir_len,cap=full_ir_capacity(j.tok_len);
        if (j.error_code || j.sym_id>=e.num_syms || map[j.sym_id]==id || !n || n>cap ||
            (uint64_t)m.ir_off+cap>capacity) continue;
        IrOp* p=arena+m.ir_off;
        if (!o2_frame(p,n)) continue;
        bool noinstr=isolated(e,e.syms[j.sym_id].section),active=false,opened=false;
        unsigned site=0;
        for (unsigned i=3;i<n && site<32;++i) {
            if (p[i].op==IR_INLINE_ASM) {
                if (access_op(e,p[i],"stac")) opened=active=true;
                if (access_op(e,p[i],"clac")) active=false;
            }
            if ((!active && !noinstr) || p[i].op!=IR_CALL_SYM || p[i].imm>=e.num_syms) continue;
            unsigned k=map[p[i].imm];
            if (k>=end || k==id) continue;
            if (splice(e,j.sym_id,p,n,cap,i,jobs[k],arena+meta[k].ir_off,meta[k].ir_len,
                       0x40000000u+site,!active)) {
                ++site;
                i-=5; // revisit nested calls in the copied body
            }
        }
        if (opened) thread_result(p,n,cap);
        m.ir_len=n;
    }
}
} // namespace

void gpu_kernel_access(const TuDesc* tus,TuEnv* envs,FuncJob* jobs,IrFuncMeta* meta,IrOp* arena,
                       unsigned count,unsigned* scratch,unsigned stride,unsigned capacity) {
    expand_regions<<<count,128>>>(tus,envs,jobs,meta,arena,scratch,stride,capacity);
}
