#pragma once

// Partial evaluation of private integer wrappers around GNU error attributes.
// D1 still has the exact call windows. Keep argument evaluation in place,
// and give up if any selected path reaches a diagnostic or an external effect.
namespace kernel_const {
struct Value {
    uint64_t bits;
    int node;                       // -1 unknown, 0 literal, >0 residual expression
};
constexpr Value unknown={0,-1};
struct Recipe {
    IrOp ops[12];
    int parent[12], count;
    __device__ Value append(int link, uint8_t op, uint64_t imm=0) {
        if (link<0 || count==12) return unknown;
        parent[count]=link;
        if (op==IR_SHR_I64) ops[count++]={op,RAX,(uint8_t)imm,0,0,0};
        else ops[count++]={op,RAX,0,0,0,imm};
        return {0,count};
    }
    __device__ Value extend(Value v,uint8_t op) {
        if (op==IR_MOV_RR64 || v.node<0) return v;
        if (v.node) return append(v.node,op);
        switch (op) {
        case IR_MOVZX_RR8:  v.bits=(uint8_t)v.bits; break;
        case IR_MOVSX_RR8:  v.bits=(int8_t)v.bits; break;
        case IR_MOVZX_RR16: v.bits=(uint16_t)v.bits; break;
        case IR_MOVSX_RR16: v.bits=(int16_t)v.bits; break;
        case IR_MOV_RR32:   v.bits=(uint32_t)v.bits; break;
        case IR_MOVSXD_RR:  v.bits=(int32_t)v.bits; break;
        default: return unknown;
        }
        return v;
    }
    __device__ Value binary(unsigned k,Value a,Value b) {
        if (a.node<0 || b.node<0) return unknown;
        bool word=k>=IR_ADD_RR32;
        unsigned op=k-(word?IR_ADD_RR32:IR_ADD_RR64);
        if (op>4) return unknown;
        if (a.node || b.node) {
            if (b.node) { if (op==1 || a.node) return unknown; Value t=a; a=b; b=t; }
            if (!word && (uint64_t)(int64_t)(int32_t)b.bits!=b.bits) return unknown;
            const uint8_t ri[]={IR_ADD_RI64,IR_SUB_RI64,IR_AND_RI64,IR_OR_RI64,IR_XOR_RI64};
            return append(a.node,ri[op]+(word?IR_ADD_RI32-IR_ADD_RI64:0),
                          (uint64_t)(int64_t)(int32_t)b.bits);
        }
        uint64_t x=a.bits,y=b.bits;
        uint64_t r=op==0 ? x+y : op==1 ? x-y : op==2 ? x&y : op==3 ? x|y : x^y;
        return {word?(uint32_t)r:r,0};
    }
    __device__ bool emit(Value v,IrOp* p,unsigned begin,unsigned end) const {
        if (v.node<0) return false;
        unsigned n=0;
        for (int i=v.node;i;i=parent[i-1]) ++n;
        if (n>end-begin) return false;
        if (!n) p[begin++]={IR_MOV_RI64,RAX,0,0,0,v.bits};
        else {
            unsigned pos=begin+n;
            for (int i=v.node;i;i=parent[i-1]) p[--pos]=ops[i-1];
            begin+=n;
        }
        while (begin<end) p[begin++]={};
        return true;
    }
};

// Small direct-mapped cache of aligned frame words. A collision evicts the
// old value; a partial store records only the bytes it actually defined.
struct State {
    Value reg[16], stack[12], slot[16];
    int offset[16];
    unsigned bytes[16], depth;
    bool compared, equal, below, less;
    __device__ void clear() {
        for (unsigned i=0;i<16;++i) { reg[i]=unknown; bytes[i]=0; }
        depth=0; compared=false;
    }
    __device__ int condition(unsigned cc) const {
        if (!compared) return -1;
        bool take;
        switch (cc&~1u) {
        case CC_E:  take=equal; break;
        case CC_B:  take=below; break;
        case CC_BE: take=below || equal; break;
        case CC_L:  take=less; break;
        case CC_LE: take=less || equal; break;
        default: return -1;
        }
        return take^(cc&1u);
    }
    __device__ bool step(const IrOp& a,Recipe& r,bool pure) {
        unsigned k=a.op,d=a.r1,s=a.r2;
        if (k==IR_NOP) return true;
        if (d>=16 || a.flags) return false;
        // SETcc has a condition in r1, not a register. The recorder's
        // instruction includes the zero-extension of the byte result.
        if (k==IR_SETCC) {
            if (s>=16 || s==RSP || s==RBP) return false;
            int take=condition(d);
            reg[s]=take<0 ? unknown : Value{(uint64_t)take,0};
            return true;
        }
        if (d==RSP) return false;
        if (k>=IR_SHL_CL64 && k<=IR_SAR_I64) {
            if (d==RBP) return false;
            bool imm=k>=IR_SHL_I64, word=!imm && k>=IR_SHL_CL32;
            compared=false;
            if (reg[d].node || (!imm && reg[RCX].node)) reg[d]=unknown;
            else {
                unsigned count=(imm?s:reg[RCX].bits)&(word?31:63);
                unsigned op=k-(imm?IR_SHL_I64:word?IR_SHL_CL32:IR_SHL_CL64);
                uint64_t x=word?(uint32_t)reg[d].bits:reg[d].bits;
                if (op==0) x<<=count;
                else if (op==1) x>>=count;
                else x=word ? (int32_t)x>>count : (int64_t)x>>count;
                reg[d].bits=word?(uint32_t)x:x;
            }
            return true;
        }
        if (s>=16) return false;
        if (k==IR_PUSH) {
            if (depth==12 || d==RBP) return false;
            stack[depth++]=reg[d]; return true;
        }
        if (k>=IR_MOV_RM64 && k<=IR_MOV_MR8) {
            bool put=k>=IR_MOV_MR64;
            int off=(int)a.imm;
            if ((put?d:s)!=RBP || (put?s:d)==RBP || off>=0 || (off&7)) return false;
            unsigned i=((unsigned)off>>3)&15;
            if (put) {
                bytes[i]=kernel_ranges::store_size(k); offset[i]=off; slot[i]=reg[s];
            } else {
                const uint8_t size[]={8,4,4,1,1,2,2};
                const uint8_t cast[]={IR_MOV_RR64,IR_MOV_RR32,IR_MOVSXD_RR,IR_MOVSX_RR8,
                                      IR_MOVZX_RR8,IR_MOVSX_RR16,IR_MOVZX_RR16};
                if (bytes[i]<size[k-IR_MOV_RM64] || offset[i]!=off) {
                    if (pure) return false;
                    reg[d]=unknown;
                } else reg[d]=r.extend(slot[i],cast[k-IR_MOV_RM64]);
            }
            return true;
        }
        if (d==RBP) return false;
        if (k==IR_POP) {
            if (!depth) return false;
            reg[d]=stack[--depth];
        } else if (o2_imm(k)) {
            reg[d]={k==IR_MOV_RI32?(uint32_t)a.imm:a.imm,0};
            if (!reg[d].bits) compared=false;
        } else if (k==IR_MOV_RR64 || k==IR_MOV_RR32 || (k>=IR_MOVSX_RR8 && k<=IR_MOVSXD_RR)) {
            if (s==RBP || s==RSP) return false;
            reg[d]=r.extend(reg[s],k);
        } else if (o2_cmp(k)) {
            bool imm=k==IR_CMP_RI64 || k==IR_CMP_RI32;
            bool word=k==IR_CMP_RR32 || k==IR_CMP_RI32 || k==IR_TEST_RR32;
            compared=!reg[d].node && (imm || !reg[s].node);
            if (compared) {
                uint64_t x=reg[d].bits, y=imm?(uint64_t)(int64_t)(int32_t)a.imm:reg[s].bits;
                if (word) { x=(uint32_t)x; y=(uint32_t)y; }
                if (k==IR_TEST_RR64 || k==IR_TEST_RR32) { x&=y; y=0; }
                equal=x==y; below=x<y;
                less=word ? (int32_t)x<(int32_t)y : (int64_t)x<(int64_t)y;
            }
        } else if (k>=IR_ADD_RR64 && k<=IR_XOR_RR32) {
            compared=false;
            if (s==d && (k==IR_XOR_RR32 || k==IR_XOR_RR64)) reg[d]={0,0};
            else reg[d]=r.binary(k,reg[d],reg[s]);
        } else if (k>=IR_ADD_RI64 && k<=IR_XOR_RI32) {
            const uint8_t rr[]={IR_ADD_RR64,IR_OR_RR64,IR_AND_RR64,IR_SUB_RR64,IR_XOR_RR64};
            bool word=k>=IR_ADD_RI32;
            unsigned op=rr[k-(word?IR_ADD_RI32:IR_ADD_RI64)]+(word?IR_ADD_RR32-IR_ADD_RR64:0);
            compared=false; reg[d]=r.binary(op,reg[d],{(uint64_t)(int64_t)(int32_t)a.imm,0});
        } else if (k>=IR_NEG64 && k<=IR_NOT32) {
            bool neg=k==IR_NEG64 || k==IR_NEG32;
            if (neg) compared=false;
            if (reg[d].node) reg[d]=r.append(reg[d].node,k);
            else {
                uint64_t x=neg?-reg[d].bits:~reg[d].bits;
                reg[d].bits=k>=IR_NEG32?(uint32_t)x:x;
            }
        } else if (k==IR_DIV64) {
            Value x=reg[RAX],y=reg[d];
            if (reg[RDX].node || reg[RDX].bits || y.node || !y.bits) return false;
            if (!x.node) { reg[RAX]={x.bits/y.bits,0}; reg[RDX]={x.bits%y.bits,0}; }
            else {
                if (y.bits&(y.bits-1)) return false;
                reg[RAX]=y.bits==1 ? x : r.append(x.node,IR_SHR_I64,__ffsll(y.bits)-1);
                reg[RDX]=unknown;
            }
            compared=false;
        } else if (k>=IR_IMUL_RR64 && k<=IR_IMUL_RRI64) {
            Value x=reg[d],y=reg[s]; compared=false;
            if (k==IR_IMUL_RRI64) { x=reg[s]; y={(uint64_t)(int64_t)(int32_t)a.imm,0}; }
            if (!x.node && !y.node) {
                uint64_t product=x.bits*y.bits;
                reg[d]={k==IR_IMUL_RR32?(uint32_t)product:product,0};
            } else if (k==IR_IMUL_RR32) reg[d]=unknown;
            else {
                if (y.node) { Value t=y;y=x;x=t; }
                if (y.node || (uint64_t)(int64_t)(int32_t)y.bits!=y.bits) return false;
                reg[d]=r.append(x.node,IR_IMUL_RRI64,y.bits);
            }
        } else return false;
        return true;
    }
};

struct Unit {
    const TuEnv& e;
    const FuncJob* jobs;
    const IrFuncMeta* meta;
    IrOp* arena;
    unsigned begin,end;

    // Follow only descending, private, non-variadic scalar calls. In a
    // callee every selected instruction must be modeled, even if the result
    // is later discarded. Unsupported paths leave the original call intact.
    template<int Depth>
    __device__ __noinline__ Value evaluate(const IrOp* caller,unsigned n,unsigned c,unsigned start,
                                          State& outer,Recipe& recipe,unsigned parent) const {
        unsigned sid=caller[c].imm;
        if (sid>=e.num_syms) return unknown;
        unsigned level=e.syms[sid].diagnostic_depth;
        if (level<2 || level>=parent) return unknown;
        unsigned id=begin;
        while (id<end && jobs[id].sym_id!=sid) ++id;
        if (id==end) return unknown;
        const auto& j=jobs[id];
        const IrOp* p=arena+meta[id].ir_off;
        unsigned m=meta[id].ir_len;
        if (!o2_inline_candidate(j,e,p,m,true)) return unknown;
        const auto& ft=e.types[j.type_id];
        O2Args layout;
        unsigned first;
        if (!ty_is_int(e.types[ft.base]) || !layout.classify(ft,e,false) || !layout.regs ||
            !o2_call_window(caller,n,c,layout,0,first) || first!=start) return unknown;
        State state;
        state.clear();
        for (unsigned k=c-layout.regs;k<c;++k) {
            const IrOp& arg=caller[k];
            if ((arg.imm&7) || arg.aux!=O2_ARG_SLOT) return unknown;
            unsigned h=(arg.imm>>3)&15;
            Value v=outer.bytes[h]==8 && outer.offset[h]==(int)arg.imm ? outer.slot[h] : Value{0,-1};
            if (Depth==0 && v.node<0) {
                v=recipe.append(0,IR_MOV_RM64,arg.imm);
                if (v.node<=0) return unknown;
                recipe.ops[v.node-1].r2=RBP;
            }
            state.reg[arg.r1]=v;
        }
        for (unsigned i=3;i<m-2;++i) {
            const auto& a=p[i];
            if (a.op==IR_JMP || a.op==IR_JCC) {
                if (a.imm<=i || a.imm>m-2) return unknown;
                if (a.op==IR_JCC) {
                    int take=state.condition(a.r1);
                    if (take<0) return unknown;
                    if (!take) continue;
                }
                i=(unsigned)a.imm-1;
            } else if (a.op==IR_MOV_RR64 && a.r2==RSP) {
                if constexpr (Depth<3) {
                    unsigned last=o2_nested_call(p,m,i,e,sid);
                    if (!last || p[last-1].op!=IR_CALL_SYM) return unknown;
                    Value result=evaluate<Depth+1>(p,m,last-1,i,state,recipe,level);
                    if (result.node<0) return unknown;
                    for (auto& v:state.reg) v=unknown;
                    state.compared=false; state.reg[RAX]=result;
                    i=last;
                } else return unknown;
            } else {
                if (a.op>=IR_MOV_MR64 && a.op<=IR_MOV_MR8 && i>=3+layout.regs &&
                    a.aux!=O2_ARG_SLOT) return unknown;
                if (!state.step(a,recipe,true)) return unknown;
            }
        }
        return state.depth ? Value{0,-1} : state.reg[RAX];
    }

    __device__ void specialize(IrOp* p,unsigned n,unsigned sid,unsigned level) const {
        // Mark all joins, including targets of backward edges. Never use a
        // fallthrough value after an alternate entry or an opaque effect.
        for (unsigned i=3;i<n;++i) if (ir_edge(p[i].op) && p[i].imm<n) p[p[i].imm].flags|=1;
        State state;
        state.clear();
        Recipe recipe;
        for (unsigned i=3;i<n-2;++i) {
            IrOp& a=p[i];
            if (a.flags&1) { state.clear(); a.flags&=~1; }
            recipe.count=0;
            if (a.op==IR_JCC && a.imm>i && a.imm<n) {
                int take=state.condition(a.r1);
                if (take<0) { state.clear(); continue; }
                unsigned target=a.imm;
                if (!take) { a={}; continue; }
                if (target-i<=128 && !kernel_ranges::entered(p,n,i+1,target-1)) {
                    bool closed=true;
                    for (unsigned j=i+1;j<target;++j)
                        closed &= p[j].op!=IR_CLABEL && p[j].op!=IR_INLINE_ASM && p[j].op!=IR_RAW_BYTES;
                    if (closed) {
                        for (unsigned j=i;j<target;++j) {
                            IrOp old=p[j]; p[j]={};
                            if (ir_edge(old.op) && old.imm<n && !kernel_ranges::entered(p,n,old.imm,old.imm))
                                p[old.imm].flags&=~1;
                        }
                        i=target-1;
                        continue;
                    }
                }
            }
            if (a.op==IR_MOV_RR64 && a.r2==RSP) {
                unsigned last=o2_nested_call(p,n,i,e,sid);
                if (last && p[last-1].op==IR_CALL_SYM && !kernel_ranges::entered(p,n,i+1,last)) {
                    Value result=evaluate<0>(p,n,last-1,i,state,recipe,level);
                    if (recipe.emit(result,p,i,last+1)) {
                        for (auto& v:state.reg) v=unknown;
                        state.compared=false; state.reg[RAX]=result.node ? Value{0,-1} : result;
                        i=last;
                        continue;
                    }
                }
            }
            if (!state.step(a,recipe,false)) state.clear();
        }
        for (unsigned i=0;i<n;++i) p[i].flags&=~1;
    }
};

__global__ void specialize_calls(const TuDesc* tus,const TuEnv* envs,const FuncJob* jobs,
                                 const IrFuncMeta* meta,IrOp* arena) {
    const TuDesc& t=tus[blockIdx.x];
    const TuEnv& e=envs[blockIdx.x];
    if (t.error_code || e.num_syms>e.max_syms) return;
    Unit unit{e,jobs,meta,arena,t.func_start,t.func_start+t.func_count};
    // Read only immutable lower levels. No two threads can inspect and
    // mutate the same wrapper in the same round.
    for (unsigned depth=6;depth>1;--depth) {
        for (unsigned id=unit.begin+threadIdx.x;id<unit.end;id+=blockDim.x) {
            const auto& j=jobs[id];
            if (j.error_code || j.sym_id>=e.num_syms || !meta[id].ir_len) continue;
            unsigned level=e.syms[j.sym_id].diagnostic_depth;
            if ((level?level:6)!=depth) continue;
            IrOp* p=arena+meta[id].ir_off;
            unsigned n=meta[id].ir_len;
            if (!o2_frame(p,n)) continue;
            for (unsigned i=3;i<n;++i) if (p[i].op==IR_CALL_SYM && p[i].imm<e.num_syms &&
                                           e.syms[p[i].imm].diagnostic_depth) {
                unit.specialize(p,n,j.sym_id,depth);
                break;
            }
        }
        __syncthreads();
    }
}
} // namespace kernel_const
