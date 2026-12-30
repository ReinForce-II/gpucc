#pragma once

// SSE2 selection for the Arch D optimizer. This header uses the enclosing
// warp workspace and is included only by gpu_opt.cu.

// D1 uses eight-byte expression spills even for single precision. Inside a
// basic block, promote balanced pairs from the inside out. XMM8..15 are
// neither argument registers nor D1 temporaries. A call, an observed stack
// pointer or live arithmetic flags keep the original stack transaction.
__device__ __noinline__ void float_stack(Function& f) {
    for (unsigned b=lane_id(); b<f.blocks; b+=32) {
        unsigned first=max(3u,(unsigned)f.ws->begin[b]);
        unsigned end=f.ws->begin[b+1];
        for (unsigned i=first+2;i+1<end;++i) {
            IrOp& get=f.p[i]; IrOp& up=f.p[i+1];
            if (get.op!=IR_MOVSD_XM || get.r2!=RSP || get.imm || up.op!=IR_ADD_RI64 ||
                up.r1!=RSP || up.imm!=8 || (f.live[i+1]&flags)) continue;
            unsigned used=0,depth=0;
            for (unsigned j=i; j>first+1 && i-j<512;) {
                IrOp& put=f.p[--j]; uint8_t k=put.op;
                if (k==IR_NOP) continue;
                if (k==IR_POP && put.r1!=RSP) { ++depth; continue; }
                if (k==IR_PUSH && put.r1!=RSP && depth) { --depth; continue; }
                if (k==IR_MOVSD_MX && put.r1==RSP && !put.imm && !depth) {
                    IrOp& down=f.p[j-1];
                    if (down.op!=IR_SUB_RI64 || down.r1!=RSP || down.imm!=8 || (f.live[j-1]&flags)) break;
                    unsigned free=0xff00u & ~used;
                    if (!free) break;
                    uint8_t tmp=__ffs(free)-1;
                    down.op=up.op=IR_NOP;
                    put={IR_MOVSD_RR,tmp,put.r2,put.flags,0,0};
                    get={IR_MOVSD_RR,get.r1,tmp,get.flags,0,0};
                    break;
                }
                if (k==IR_CALL_SYM || k==IR_CALL_R64 || k==IR_ASM_BARRIER ||
                    ((effect(put).use|effect(put).def)&gp(RSP))) break;
                if (k==IR_MOVSD_RR) used|=gp(put.r1)|gp(put.r2);
            }
        }
    }
    __syncwarp();
}

// A direct assignment can leave its destination pointer on the expression
// stack while the RHS performs a call. If that pointer is consumed only by
// the final scalar store, the ABI wrapper will align itself at either depth.
// Remove the pair before alignment and before classifying escaping slots.
__device__ __noinline__ bool result_slots(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        IrOp* p=f.p;
        unsigned end=f.ws->begin[b+1];
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]);i+9<end;++i) {
            const IrOp& a=p[i];
            if (a.op!=IR_LEA || a.r2!=RBP || a.r1==R11 || (gp(a.r1)&stack) ||
                (a.aux!=8 && a.aux!=4) || (int64_t)a.imm>-(int64_t)a.aux) continue;
            if (p[i+1].op!=IR_PUSH || p[i+1].r1!=a.r1 || (f.live[i+1]&gp(a.r1))) continue;
            unsigned j=i+2;
            auto opaque=[&](unsigned k) {
                return ((effect(p[k]).use|effect(p[k]).def)&gp(RSP))!=0;
            };
            while (j<end && j-i<=128 && !opaque(j)) ++j;
            if (j+7>=end || p[j].op!=IR_MOV_RR64 || p[j].r1!=R11 || p[j].r2!=RSP ||
                p[j+1].op!=IR_SUB_RI64 || p[j+1].r1!=RSP || p[j+1].imm!=16 ||
                p[j+2].op!=IR_AND_RI64 || p[j+2].r1!=RSP || p[j+2].imm!=(uint64_t)-16 ||
                p[j+3].op!=IR_MOV_MR64 || p[j+3].r1!=RSP || p[j+3].r2!=R11 || p[j+3].imm ||
                (f.live[j+3]&gp(R11))) continue;
            j+=4;
            while (j<end && j-i<=160 && !opaque(j)) ++j;
            if (j+3>=end || p[j].op!=IR_CALL_SYM || p[j+1].op!=IR_MOV_RM64 ||
                p[j+1].r1!=RSP || p[j+1].r2!=RSP || p[j+1].imm) continue;
            j+=2;
            if (p[j].op!=IR_POP || (gp(p[j].r1)&stack) || !sse_store(p[j+1].op) ||
                p[j+1].r1!=p[j].r1 || p[j+1].imm || mem_width(p[j+1].op)!=a.aux ||
                (f.live[j+1]&gp(p[j].r1))) continue;
            p[j+1].r1=RBP; p[j+1].imm=a.imm;
            p[i].op=p[i+1].op=p[j].op=IR_NOP;
            i=j+1; changed=true;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Remove GP -> XMM -> GP round trips while both values are available.
// Keep the XMM definition for subsequent users, including a live-out.
__device__ __noinline__ bool bypass_transfers(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        unsigned stop=f.ws->begin[b+1];
        for (unsigned i=f.ws->begin[b];i<stop;++i) {
            const IrOp& a=f.p[i];
            if (a.op!=IR_MOVQ_XR || (gp(a.r2)&stack)) continue;
            for (unsigned j=i+1;j<stop && j-i<128;++j) {
                IrOp& x=f.p[j];
                if (x.op==IR_MOVQ_RX && x.r2==a.r1) {
                    x.op=x.r1==a.r2 ? IR_NOP:IR_MOV_RR64;
                    x.r2=a.r2; changed=true;
                }
                if ((effect(x).def&gp(a.r2)) || (fp_effect(x).def&(gp(a.r1)*65537u))) break;
            }
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Give each exact, address-private eight-byte scalar a persistent XMM home.
// The original private cell is its spill slot on call edges. Reserve both
// halves of every transaction before changing any access; a branch target,
// another reference to the slot or a competing spill bounds each window.
__device__ __noinline__ bool promote_doubles(Function& f,unsigned cap) {
    unsigned lane=lane_id(),used=0;
    unsigned* slots=f.ws->busy;
    for (unsigned i=3+lane;i<f.n-2;i+=32) {
        const IrOp& o=f.p[i];
        if (o.op==IR_CALL_R64 || o.op==IR_CALL_SYM) continue;
        Effect e=fp_effect(o);
        used|=e.use|e.def;
    }
    used=warp_union(used);
    unsigned free=0xff00u&~(used|(used>>16));
    for (unsigned base=0;base<cap && free;base+=64) {
        Mask candidates=0;
        for (unsigned s=lane;s<64;s+=32) {
            unsigned m=slots[base+s];
            if (m==512u || m==520u) candidates|=gp(s);
        }
        candidates=warp_union(candidates);
        if (!candidates) continue;
        if (!f.analyze(false,candidates,false,base)) return false;
        Mask written=0,read=0,across=0;
        Mask* holes=f.ws->propagate_mask;
        for (unsigned i=3+lane;i<f.n-2;i+=32) {
            const IrOp& o=f.p[i];
            holes[i]=0;
            if (o.op==IR_CALL_R64 || o.op==IR_CALL_SYM) across|=f.live[i];
            int d=(int32_t)o.imm;
            unsigned s=(-1-d)/8-base;
            if (d>=0 || (d&7) || s>=64) continue;
            if ((o.op==IR_MOV_MR64 || o.op==IR_MOVSD_MX) && o.r1==RBP) written|=gp(s);
            if ((o.op==IR_MOV_RM64 || o.op==IR_MOVSD_XM) && o.r2==RBP) read|=gp(s);
        }
        candidates&=warp_union(written)&warp_union(read)&~f.live[0];
        across=warp_union(across)&candidates;
        Mask unsafe=0;
        __syncwarp();
        if (across) {
            for (unsigned b=lane;b<f.blocks;b+=32) {
                unsigned first=max(3u,(unsigned)f.ws->begin[b]);
                unsigned stop=min(f.n-2,(unsigned)f.ws->begin[b+1]);
                for (unsigned i=first;i<stop;++i) {
                    if (f.p[i].op!=IR_CALL_R64 && f.p[i].op!=IR_CALL_SYM) continue;
                    for (Mask mask=across&f.live[i];mask;mask&=mask-1) {
                        unsigned s=__ffsll(mask)-1;
                        for (int dir=-1;dir<=1;dir+=2) {
                            bool found=false;
                            for (unsigned step=1;step<=64;++step) {
                                unsigned j=i+dir*(int)step;
                                if (j<first || j>=stop) break;
                                const IrOp& p=f.p[j];
                                if (p.op==IR_NOP && !holes[j]) {
                                    holes[j]=(s+1)|(dir>0?128u:0u); found=true; break;
                                }
                                if (p.op==IR_CALL_R64 || p.op==IR_CALL_SYM ||
                                    ((effect(p).use&gp(RBP)) && (int32_t)p.imm==-8*(int)(base+s+1))) break;
                            }
                            if (!found) unsafe|=gp(s);
                        }
                    }
                }
            }
            candidates&=~warp_union(unsafe);
        }
        // A lifetime entirely between calls costs no extra instructions.
        for (unsigned s=lane;s<64;s+=32) {
            if (!(candidates&gp(s))) continue;
            Mask peers=candidates&~across;
            unsigned rank=__popcll(peers&(gp(s)-1)),available=free;
            if (across&gp(s)) rank=__popcll(peers)+__popcll(candidates&across&(gp(s)-1));
            while (rank-- && available) available&=available-1;
            if (available) slots[base+s]=0x400u+__ffs(available)-1;
        }
        for (unsigned k=__popcll(candidates);free && k;--k) free&=free-1;
        __syncwarp();
        for (unsigned i=3+lane;i<f.n-2;i+=32) {
            IrOp& o=f.p[i];
            unsigned tag=holes[i];
            if (!tag && (o.imm<-(uint64_t)(8*cap) || (o.imm&7))) continue;
            unsigned s=tag ? base+(tag&127)-1 : (-o.imm-1)/8;
            if (s-base>=64 || slots[s]<0x400) continue;
            uint8_t tmp=slots[s]&15;
            if (tag) {
                uint64_t off=-8ull*(s+1);
                o=(tag&128) ? IrOp{IR_MOVSD_XM,tmp,RBP,o.flags,0,off} : IrOp{IR_MOVSD_MX,RBP,tmp,o.flags,0,off};
            } else if (o.r2==RBP && (o.op==IR_MOVSD_XM || o.op==IR_MOV_RM64))
                o={(uint8_t)(sse_load(o.op)?IR_MOVSD_RR:IR_MOVQ_RX),o.r1,tmp,o.flags,0,0};
            else if (o.r1==RBP && (o.op==IR_MOVSD_MX || o.op==IR_MOV_MR64))
                o={(uint8_t)(sse_store(o.op)?IR_MOVSD_RR:IR_MOVQ_XR),tmp,o.r2,o.flags,0,0};
        }
        __syncwarp();
    }
    for (unsigned s=lane;s<cap;s+=32) if (slots[s]&~511u) slots[s]=256u;
    __syncwarp();
    return true;
}

// Local scalar copy propagation. Use only the low halves actually consumed
// by later scalar operations; in particular, a double-width expression save
// followed by a single-precision arithmetic use need not copy the high word.
__device__ __noinline__ bool scalar_copies(Function& f) {
    if (!f.analyze(false,0,false,0,true)) return false;
    for (unsigned b=lane_id(); b<f.blocks; b+=32) {
        unsigned begin=f.ws->begin[b],end=f.ws->begin[b+1];
        for (unsigned pass=0;pass<6;++pass) {
            bool changed=false;
            unsigned demand=f.live[end-1];
            for (unsigned i=end;i-->begin;) {
                IrOp& o=f.p[i];
                f.live[i]=demand;
                Effect e=fp_effect(o);
                if (o.op==IR_MOVSD_RR || o.op==IR_MOVSS_RR) {
                    if (!(demand&e.def) || o.r1==o.r2) { o.op=IR_NOP; continue; }
                    if (!(demand&e.def&0xffff0000u)) { o.op=IR_MOVSS_RR; e=fp_effect(o); }
                }
                demand=(demand&~e.def)|e.use;
            }
            for (unsigned i=begin;i<end;++i) {
                IrOp& c=f.p[i];
                if (c.op!=IR_MOVSS_RR && c.op!=IR_MOVSD_RR) continue;
                unsigned dest=gp(c.r1)*65537u, src=gp(c.r2)*65537u;
                unsigned bits=c.op==IR_MOVSS_RR ? 0xffffu : 0xffffffffu;
                // Redirect an entire producer chain (load, then two-address
                // arithmetic) only if every intermediate is private.
                if (!(f.live[i]&src) && !(f.live[i]&dest&~bits)) {
                    unsigned start=i;
                    for (unsigned j=i;j>begin && i-j<192;) {
                        IrOp& a=f.p[--j];
                        Effect e=fp_effect(a);
                        if ((e.use|e.def)&dest) break;
                        if (!((e.use|e.def)&src)) continue;
                        if (a.r1!=c.r2 || !(e.def&src) || (bits&src&~e.def)) break;
                        if (!(e.use&src)) { start=j; break; }
                        if ((e.use&src&~bits)!=0) break;
                        if (a.op<IR_ADDSD || a.op>IR_DIVSS || a.r2==c.r2) break;
                    }
                    if (start<i) {
                        for (unsigned j=start;j<i;++j) if (fp_effect(f.p[j]).def&src) {
                            // A zero idiom names its destination twice.
                            if (f.p[j].op==IR_PXOR_XX) f.p[j].r2=c.r1;
                            f.p[j].r1=c.r1;
                        }
                        c.op=IR_NOP; changed=true; continue;
                    }
                }
                // Forward to right operands and stores. Extend the source
                // interval so a later coalescing decision sees the new use.
                for (unsigned j=i+1;j<end && j-i<192;++j) {
                    IrOp& a=f.p[j]; Effect e=fp_effect(a);
                    if (e.use&dest) {
                        if (a.r2!=c.r1 || (e.use&dest&~bits) || (e.def&dest) ||
                            (!sse_store(a.op) && !to_gp(a.op) && a.op!=IR_MOVSS_RR &&
                             a.op!=IR_MOVSD_RR && !(a.op>=IR_ADDSD && a.op<=IR_DIVSS))) break;
                        a.r2=c.r2;
                        for (unsigned t=i;t<j;++t) f.live[t]|=src&bits;
                        changed=true;
                    }
                    if (e.def&(src|dest)) break;
                }
            }
            if (!changed) break;
        }
    }
    __syncwarp();
    return true;
}

// Packed moves use the same effective address layout as IR_XMEM, shifted
// one byte to leave space for the mandatory SSE prefix.
__device__ inline IrOp vec_mem(unsigned op,uint8_t x,uint8_t base,uint64_t off,unsigned addr=0) {
    return {IR_SIMD_MEM,x,base,0,op|(addr<<16),off};
}
__device__ inline IrOp vec_rr(unsigned op,uint8_t x,uint8_t y,unsigned control=0) {
    return {IR_SIMD_RR,x,y,0,op,control};
}

// Superword-level parallelism. Decode two independent, store-rooted
// straight-line scalar DAGs. Nodes are matched by value number and operand
// order (never reassociate, commute floating inputs or speculate a load).
struct FpLane {
    static constexpr unsigned limit=12;
    uint64_t mem[limit+1];
    unsigned node[limit+1];
    unsigned count, root, width, gp_defs, xmm_defs;
    uint64_t output;
    static constexpr uint64_t bad=~0ull;
    __device__ bool parse(const IrOp* p,unsigned first,unsigned stop,unsigned old_defs) {
        uint64_t addr[16];
        uint8_t xid[16]={};
        for (unsigned i=0;i<16;++i) addr[i]=(old_defs&gp(i)) ? bad:i;
        count=gp_defs=xmm_defs=0;
        width=mem_width(p[stop].op);
        for (unsigned i=first;i<=stop;++i) {
            const IrOp& o=p[i]; uint8_t k=o.op;
            if (k==IR_NOP) continue;
            unsigned a=o.r1,b=o.r2;
            if (k==IR_LEA || (k==IR_XMEM && (uint8_t)o.aux==IR_LEA)) {
                if (stack&gp(a)) return false;
                uint64_t v=addr[b];
                if (v==bad || !signed32((uint64_t)(int64_t)(int32_t)(v>>32)+o.imm)) return false;
                if (k==IR_XMEM && index_tag(o)) {
                    unsigned idx=index_tag(o)-1;
                    if (addr[idx]!=idx || (v&0xff00) || (gp(idx)&stack)) return false;
                    v|=o.aux&0x7f00u;
                }
                gp_defs|=gp(a);
                addr[a]=v+(o.imm<<32);
                continue;
            }
            if (i==stop || sse_load(k)) {
                if (mem_width(k)!=width) return false;
                uint64_t v=addr[i==stop?a:b];
                if (v==bad || !signed32((uint64_t)(int64_t)(int32_t)(v>>32)+o.imm)) return false;
                v+=o.imm<<32;
                if (i==stop) {
                    output=v; root=xid[b];
                    return root!=0;
                }
                if (count==limit) return false;
                ++count; mem[count]=v; node[count]=0;
                xid[a]=count;
            } else if (k==IR_MOVSS_RR || k==IR_MOVSD_RR) {
                if (!xid[b] || (width==8 && k==IR_MOVSS_RR)) return false;
                xid[a]=xid[b];
            } else if (k>=IR_ADDSD && k<=IR_DIVSS) {
                // The unused high pair of a packed float is +0. A division
                // there would spuriously raise invalid, even for finite inputs.
                if (count==limit || !xid[a] || !xid[b] || k==IR_DIVSS || (k>=IR_ADDSS)!=(width==4)) return false;
                node[++count]=k | (xid[a]<<8) | (xid[b]<<16);
                xid[a]=count;
            } else return false;
            xmm_defs|=fp_effect(o).def;
        }
        return false;
    }
};

__device__ inline bool same_stream(uint64_t x,uint64_t y) { return (uint32_t)x==(uint32_t)y; }
__device__ inline int64_t distance_bytes(uint64_t x,uint64_t y) {
    return (int64_t)(int32_t)(x>>32)-(int32_t)(y>>32);
}
__device__ inline bool local_stream(uint64_t x) { return (uint32_t)x==RBP && (int32_t)(x>>32)<0; }
// With a common base, the low address bits are fixed modulo the
// smaller scale. Different fields cannot overlap even at an unknown index.
__device__ inline bool distinct_fields(uint64_t x,uint64_t y,unsigned w) {
    if ((uint8_t)x!=(uint8_t)y) return false;
    unsigned a=(x&0x1f00u) ? 1u<<((x>>13)&3):16;
    unsigned b=(y&0x1f00u) ? 1u<<((y>>13)&3):16;
    unsigned period=min(a,b),d=distance_bytes(x,y)&(period-1);
    return d>=w && period-d>=w;
}
__device__ inline IrOp pair_access(uint64_t a,unsigned width,uint8_t x,bool write) {
    unsigned k=width==4 ? (write?0x66d6:0xf37e) : (write?0xf37f:0xf36f);
    return vec_mem(k,x,(uint8_t)a,(uint64_t)(int64_t)(int32_t)(a>>32),(a>>8)&127u);
}

struct PairPlan {
    IrOp ops[32];
    unsigned n,free;
    __device__ uint8_t take() {
        int i=__ffs(free)-1;
        if (i<0) return 16;
        free^=1u<<i;
        return i;
    }
    __device__ bool emit(IrOp o) {
        if (n>=32) return false;
        ops[n++]=o;
        return true;
    }
    // Adjacent complementary expressions over the same private inputs can
    // compute both full vectors. Blend the two low lanes with scalar moves;
    // unlike sign-bit toggling, this preserves NaN signs and payloads.
    // Neither add nor subtract is speculative: all four results are used.
    __device__ bool complement(const Function& f,const FpLane& x,const FpLane& y,
                               unsigned& pos,unsigned end,unsigned& length) {
        unsigned w=x.width,add=w==4?IR_ADDSS:IR_ADDSD,sub=w==4?IR_SUBSS:IR_SUBSD;
        if (x.count!=3 || x.root!=3 || y.count!=3 || y.root!=3) return false;
        unsigned a=x.node[3]&255,b=y.node[3]&255;
        if (!((a==add && b==sub) || (a==sub && b==add)) ||
            !same_stream(x.output,y.output) || distance_bytes(y.output,x.output)!=w ||
            local_stream(x.output) || n<6) return false;
        for (unsigned j=1;j<=2;++j)
            if (x.node[j] || y.node[j] || !local_stream(x.mem[j]) || !local_stream(y.mem[j])) return false;
        unsigned begin=pos+1,defs=x.gp_defs|y.gp_defs,extra=0,fp=x.xmm_defs|y.xmm_defs;
        uint64_t dst=0;
        for (unsigned lane=0;lane<2;++lane) {
            unsigned i=begin;
            while (i<end && i-pos<384 && !sse_store(f.p[i].op)) {
                extra+=f.p[i].op!=IR_NOP;
                ++i;
            }
            if (i>=end || i-pos>=384) return false;
            FpLane t;
            const FpLane& orig=lane ? y:x;
            if (!t.parse(f.p,begin,i,defs) || t.width!=w || t.count!=3 || t.root!=3 ||
                t.node[1] || t.node[2] || t.node[3]!=(lane?x:y).node[3] ||
                t.mem[1]!=orig.mem[1] || t.mem[2]!=orig.mem[2]) return false;
            if (!lane) dst=t.output;
            else if (!same_stream(dst,t.output) || distance_bytes(t.output,dst)!=w) return false;
            fp|=t.xmm_defs; defs|=t.gp_defs;
            ++extra; begin=i+1;
        }
        if ((fp&f.live[begin-1]) || (defs&f.ws->busy[begin-1]) || n+2>=length+extra) return false;
        // Replace the isolated mixed root and its store. Reuse the two
        // independent scratch registers already reserved by build().
        uint8_t u=ops[n-6].r1,t=ops[n-5].r1,lhs=ops[n-4].r1,rhs=ops[n-4].r2;
        IrOp st=ops[n-1];
        unsigned prefix=w==4?0:0x6600,mov=w==4?0xf310:0xf210;
        n-=6;
        emit(vec_rr(0x28,u,lhs));
        emit(vec_rr(prefix|(a==add?0x58:0x5c),lhs,rhs));
        emit(vec_rr(prefix|(b==add?0x58:0x5c),u,rhs));
        emit(vec_rr(0x28,t,u));
        emit(vec_rr(mov,u,lhs));
        emit(vec_rr(mov,lhs,t));
        st.r1=u; emit(st); emit(pair_access(dst,w,lhs,true));
        pos=begin-1; length+=extra;
        return true;
    }
    __device__ bool build(const FpLane& x,const FpLane& y,unsigned live,bool private_frame) {
        if (x.width!=y.width || x.count!=y.count || x.root!=y.root ||
            ((x.xmm_defs|y.xmm_defs)&live)) return false;
        unsigned w=x.width;
        bool adjacent=same_stream(y.output,x.output) && distance_bytes(y.output,x.output)==w;
        if (!adjacent && !(private_frame && local_stream(x.output) && local_stream(y.output))) return false;
        for (unsigned i=1;i<=x.count;++i) {
            if ((!x.node[i])!=(!y.node[i])) return false;
            if (x.node[i]) {
                if ((x.node[i]>>8)!=(y.node[i]>>8)) return false;
                if (x.node[i]!=y.node[i] && (i!=x.root || i!=x.count)) return false;
            } else {
                // Only reads in lane one move across the first store.
                uint64_t a=y.mem[i],d=x.output;
                if (same_stream(a,d)) {
                    int64_t delta=distance_bytes(a,d);
                    if (delta>-(int)w && delta<(int)w) return false;
                } else if (!distinct_fields(a,d,w) && !(private_frame && local_stream(a)!=local_stream(d))) return false;
            }
        }
        n=0; free=0xffffu&~(live|(live>>16));
        uint8_t reg[FpLane::limit+1],shared[FpLane::limit+1]={},shuffle[FpLane::limit+1];
        constexpr uint8_t opcode[]={0x58,0x5c,0x59,0x5e};
        for (unsigned i=1;i<=x.count;++i) {
            unsigned v=x.node[i];
            if (!v) {
                uint8_t r=take();
                if (r==16) return false;
                reg[i]=r;
                uint64_t a=x.mem[i],b=y.mem[i];
                if (!same_stream(a,b)) return false;
                int64_t diff=distance_bytes(b,a);
                // Two adjacent scalar broadcasts can share a single
                // exact-width load. Keep its raw value separate from
                // the destructive arithmetic and swizzle each use.
                if (shared[i]) {
                    if (!emit(vec_rr(0x6670,r,shared[i]-1,shuffle[i]))) return false;
                    continue;
                }
                if (diff==0 || diff==(int)w || diff==-(int)w) {
                    uint64_t lo=diff<0 ? b:a;
                    uint8_t raw=0;
                    for (unsigned j=i+1;j<=x.count;++j) {
                        if (x.node[j] || shared[j] || !same_stream(x.mem[j],lo) || !same_stream(y.mem[j],lo)) continue;
                        int64_t l=distance_bytes(x.mem[j],lo),h=distance_bytes(y.mem[j],lo);
                        if ((l && l!=w) || (h && h!=w) || (!diff && !l && !h)) continue;
                        if (!raw && !diff) {
                            uint8_t t=take();
                            if (t==16 || !emit(pair_access(lo,w,t,false)) ||
                                !emit(vec_rr(0x6670,r,t,w==4?0xe0:0x44))) return false;
                            raw=t+1;
                        }
                        // A right operand which is only read remains raw.
                        if (!raw && diff>0) {
                            bool killed=false;
                            for (unsigned m=i+1;m<j;++m) killed|=((x.node[m]>>8)&255)==i;
                            if (!killed) raw=r+1;
                        }
                        if (!raw) continue;
                        shared[j]=raw;
                        shuffle[j]=w==4 ? 0xe0+(l?1:0)+(h?4:0) : 0x44+(l?10:0)+(h?160:0);
                        if (diff) break;
                    }
                    if (raw && !diff) continue;
                }
                if (diff==(int)w || diff==-(int)w) {
                    if (!emit(pair_access(diff>0?a:b,w,r,false))) return false;
                    if (diff<0 && !emit(vec_rr(0x6670,r,r,w==4?0xe1:0x4e))) return false;
                } else if (local_stream(a) && private_frame) {
                    if (!emit(vec_mem(w==4?0xf310:0xf210,r,RBP,(int64_t)(int32_t)(a>>32)))) return false;
                    if (!diff) {
                        if (!emit(vec_rr(0x6670,r,r,w==4?0xe0:0x44))) return false;
                    } else {
                        uint8_t s=take();
                        if (s==16 || !emit(vec_mem(w==4?0xf310:0xf210,s,RBP,(int64_t)(int32_t)(b>>32))) ||
                            !emit(vec_rr(w==4?0x14:0x6614,r,s))) return false;
                        free|=gp(s);
                    }
                } else if (!diff) {
                    if (!emit(vec_mem(w==4?0xf310:0xf210,r,a,(int64_t)(int32_t)(a>>32),(a>>8)&127)) ||
                        !emit(vec_rr(0x6670,r,r,w==4?0xe0:0x44))) return false;
                } else return false;
                continue;
            }
            unsigned lhs=(v>>8)&255, rhs=v>>16;
            uint8_t a=reg[lhs],b=reg[rhs];
            bool reuse=lhs==x.root;
            for (unsigned j=i+1;j<=x.count;++j)
                reuse|=((x.node[j]>>8)&255)==lhs || (x.node[j]>>16)==lhs;
            if (reuse) {
                a=take();
                if (a==16 || !emit(vec_rr(0x28,a,reg[lhs]))) return false;
            }
            unsigned k=opcode[(v-IR_ADDSD)&3];
            if (v==y.node[i]) {
                if (!emit(vec_rr(k|(w==8?0x6600:0),a,b))) return false;
            } else {
                // Different root operators: isolate the second inputs rather
                // than evaluate both operators on both lanes (FP exceptions).
                uint8_t u=take(),t=take();
                unsigned sw=w==4?0xe1:0x4e, scalar=w==4?0xf300:0xf200;
                if (u==16 || t==16 || !emit(vec_rr(0x6670,u,a,sw)) || !emit(vec_rr(0x6670,t,b,sw)) ||
                    !emit(vec_rr(scalar|k,a,b)) || !emit(vec_rr(scalar|opcode[(y.node[i]-IR_ADDSD)&3],u,t)) ||
                    !emit(vec_rr(w==4?0x14:0x6614,a,u))) return false;
            }
            reg[i]=a;
        }
        uint8_t r=reg[x.root];
        if (adjacent) return emit(pair_access(x.output,w,r,true));
        unsigned st=w==4?0xf311:0xf211;
        return emit(vec_mem(st,r,RBP,(int64_t)(int32_t)(x.output>>32))) &&
               emit(vec_rr(0x6670,r,r,w==4?0xe1:0x4e)) &&
               emit(vec_mem(st,r,RBP,(int64_t)(int32_t)(y.output>>32)));
    }
};

// A packed store can hide multiple scalar temporaries. Give each closed
// eight-byte home one XMM register across all edges of a leaf function.
// A GP access, partial write or wider overlap excludes the entire home.
__device__ __noinline__ void color_pairs(Function& f) {
    unsigned* map=f.ws->busy;
    unsigned cap=f.slot_cap(),lane=lane_id();
    for (unsigned j=lane;j<cap;j+=32) map[j]=0;
    __syncwarp();
    unsigned used=f.fp_result;
    for (unsigned i=3+lane;i<f.n-2;i+=32) {
        const IrOp& o=f.p[i];
        Effect e=fp_effect(o);
        used|=e.use|e.def;
        if (!(effect(o).use&gp(RBP))) continue;
        int d=(int32_t)o.imm;
        if (d>=0) continue;
        unsigned s=(-1-d)/8, bytes=8,mode=8;
        if (o.op==IR_SIMD_MEM) {
            unsigned op=(uint16_t)o.aux;
            if (op==0x66d6 && !(d&7)) mode=1;
            else if ((op==0xf37e || op==0xf210) && !(d&7)) mode=2;
            else if (op==0xf310 && !(d&3)) mode=4;
            bytes=op==0xf36f || op==0xf37f ? 16 : (op==0xf310 || op==0xf311 ? 4 : 8);
        } else if (sse_load(o.op)) {
            bytes=mem_width(o.op);
            if (!(d&(bytes-1))) mode=bytes==8 ? 2:4;
        } else if (sse_store(o.op) || store(o.op) || load(o.op)) bytes=mem_width(o.op);
        if (s<cap) atomicOr(map+s,mode);
        for (unsigned j=8-(d&7);j<bytes;j+=8) {
            unsigned other=(-1-d-j)/8;
            if (other<cap) atomicOr(map+other,8u);
        }
    }
    used=warp_union(used);
    unsigned free=0xffffu&~(used|(used>>16));
    __syncwarp();
    for (unsigned base=0;base<cap;base+=32) {
        unsigned s=base+lane,m=map[s];
        unsigned eligible=__ballot_sync(warp,(m&9)==1 && (m&6));
        unsigned rank=__popc(eligible & ((1u<<lane)-1));
        unsigned avail=free;
        for (unsigned i=0;i<rank && avail;++i) avail&=avail-1;
        map[s]=(eligible&(1u<<lane)) && avail ? __ffs(avail) : 0;
        for (unsigned i=__popc(eligible);i && free;--i) free&=free-1;
    }
    __syncwarp();
    for (unsigned i=3+lane;i<f.n-2;i+=32) {
        IrOp& o=f.p[i];
        if (!(effect(o).use&gp(RBP))) continue;
        int d=(int32_t)o.imm;
        if (d>=0 || (-1-d)/8>=cap || !map[(-1-d)/8]) continue;
        uint8_t home=map[(-1-d)/8]-1;
        uint8_t flags=o.flags;
        if (o.op==IR_SIMD_MEM && (uint16_t)o.aux==0x66d6)
            o=vec_rr(0xf37e,home,o.r1); // MOVQ clears the two high lanes
        else if (o.op==IR_MOVSS_XM || (o.op==IR_SIMD_MEM && (uint16_t)o.aux==0xf310))
            o=vec_rr(0x6670,o.r1,home,0xa8+((d&4)!=0));
        else o=vec_rr(0x28,o.r1,home);
        o.flags=flags;
    }
    __syncwarp();
}

// MOVQ clears bits 127:64. Only treat it as a full copy if those bits
// are already zero. Keep this proof local: a backedge may carry arbitrary
// high lanes, and packed FP arithmetic observes them even for a pair.
__device__ inline void upper_zeros(IrOp& o,unsigned& high) {
    unsigned dst=gp(o.r1),src=gp(o.r2);
    bool zero=o.op==IR_MOVD_XR || o.op==IR_MOVQ_XR || sse_load(o.op) ||
              (o.op==IR_PXOR_XX && o.r1==o.r2);
    if (o.op==IR_SIMD_MEM) {
        uint16_t k=o.aux;
        zero=k==0xf37e || k==0xf310 || k==0xf210;
    }
    if (o.op==IR_SIMD_RR) {
        if (o.aux==0xf37e && (high&src)) o.aux=0x28;
        if (o.aux==0x28 && dst==src) { o.op=IR_NOP; return; }
        zero=o.aux==0xf37e || (o.aux==0x28 && (high&src)) ||
             (o.aux==0x6670 && (o.imm&0xf0)==0xe0 && (high&src)) ||
             ((o.aux==0x58 || o.aux==0x59) && (high&dst) && (high&src)) ||
             ((o.aux==0xf358 || o.aux==0xf359 || o.aux==0xf35c || o.aux==0xf310) && (high&dst));
    }
    high&=~(fp_effect(o).def&65535u);
    if (zero) high|=dst;
}

// Rename a closed producer chain into the register chosen for its final
// value. Exclude partial, implicit and scalar operations. Walking backward
// updates the demand before inspecting the next copy, including new uses.
__device__ inline void pair_producers(Function& f,unsigned begin,unsigned end) {
    unsigned live=f.live[end-1];
    for (unsigned i=end;i-->begin;) {
        IrOp& c=f.p[i];
        if (c.op==IR_SIMD_RR && c.aux==0x28) {
            unsigned dst=gp(c.r1)*65537u,src=gp(c.r2)*65537u;
            if (!(live&dst) || dst==src) { c.op=IR_NOP; continue; }
            if (!(live&src)) for (unsigned j=i;j>begin && i-j<160;) {
                IrOp& a=f.p[--j];
                Effect e=fp_effect(a);
                if ((e.use|e.def)&dst) break;
                if (!((e.use|e.def)&src)) continue;
                if ((e.def&src)!=src || a.r1!=c.r2 || (a.op!=IR_SIMD_MEM && a.op!=IR_SIMD_RR)) break;
                if (e.use&src) continue;
                for (unsigned t=j;t<i;++t) {
                    IrOp& v=f.p[t];
                    if (!(fp_effect(v).def&src)) continue;
                    if (v.op==IR_SIMD_RR && v.r2==c.r2) v.r2=c.r1;
                    v.r1=c.r1;
                }
                c.op=IR_NOP; break;
            }
        }
        Effect e=fp_effect(c);
        live=e.use|(live&~e.def);
    }
}

// A full register copy can feed several right operands. Stop at a changed
// source, a partial destination definition or a live-out; never rename an
// implicit call argument or the left operand of a two-address operation.
__device__ __noinline__ void pair_copies(Function& f) {
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        unsigned begin=f.ws->begin[b],end=f.ws->begin[b+1],high=0;
        for (unsigned i=begin;i<end;++i) upper_zeros(f.p[i],high);
        for (unsigned i=begin;i<end;++i) {
            IrOp& c=f.p[i];
            if (c.op!=IR_SIMD_RR || c.aux!=0x28) continue;
            unsigned dst=gp(c.r1)*65537u,src=gp(c.r2)*65537u;
            if (dst==src) { c.op=IR_NOP; continue; }
            bool drop=false;
            for (unsigned j=i+1;j<end && j-i<384;++j) {
                IrOp& o=f.p[j]; Effect e=fp_effect(o);
                if (e.use&dst) {
                    if ((e.def&dst) || o.op==IR_CALL_SYM || o.op==IR_CALL_R64 || o.op==IR_RET) break;
                    if (o.op==IR_SIMD_MEM && o.r1==c.r1) o.r1=c.r2;
                    else if (o.r2==c.r1 && !((o.op==IR_UCOMISD || o.op==IR_UCOMISS) && o.r1==c.r1)) o.r2=c.r2;
                    else break;
                }
                if (!(f.live[j]&dst) || (e.def&dst)==dst) { drop=true; break; }
                if (e.def&(src|dst)) break;
            }
            if (drop) c.op=IR_NOP;
        }
        pair_producers(f,begin,end);
    }
    __syncwarp();
}

// A repeated pair load need not wait for the store buffer. Look through
// arithmetic and non-overlapping members of the same stream only. No
// propagation past an unknown memory writer or a changed address register.
__device__ __noinline__ bool forward_pairs(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        unsigned begin=f.ws->begin[b];
        for (unsigned i=begin;i<f.ws->begin[b+1];++i) {
            IrOp& rd=f.p[i];
            unsigned k=(uint16_t)rd.aux;
            if (rd.op!=IR_SIMD_MEM || (k!=0xf37e && k!=0xf36f)) continue;
            unsigned w=k==0xf37e?8:16;
            Mask addr=effect(rd).use;
            unsigned changed_x=0;
            for (unsigned j=i;j>begin && i-j<160;) {
                const IrOp& a=f.p[--j];
                if (a.op==IR_NOP) continue;
                if (effect(a).def&addr) break;
                if (a.op==IR_SIMD_MEM) {
                    unsigned op=(uint16_t)a.aux;
                    bool store=op==0x66d6 || op==0xf37f || op==0xf311 || op==0xf211;
                    bool same=(a.aux>>16)==(rd.aux>>16) && a.r2==rd.r2;
                    if (same && a.imm==rd.imm && (op==k || op==(w==8?0x66d6:0xf37f)) &&
                        !(changed_x&(gp(a.r1)*65537u))) {
                        uint8_t flags=rd.flags;
                        rd=vec_rr(w==8?0xf37e:0x28,rd.r1,a.r1);
                        rd.flags=flags; changed=true; break;
                    }
                    int64_t d=(int64_t)(int32_t)a.imm-(int32_t)rd.imm;
                    if (store && (!same || (d<(int)w && d>-(op==0xf37f?16:8)))) break;
                } else if (store(a.op) || sse_store(a.op) || a.op==IR_CALL_SYM || a.op==IR_CALL_R64 ||
                    a.op==IR_REP_MOVSB || a.op==IR_REP_STOSB || a.op==IR_ASM_BARRIER || a.op==IR_PUSH ||
                    a.op==IR_MOVDQU_MX || (a.op==IR_XMEM && (store((uint8_t)a.aux) || (uint8_t)a.aux>=XM_STORE8))) break;
                changed_x|=fp_effect(a).def;
            }
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// A pair is transactional: find two consecutive complete expressions,
// check live-outs and memory order, then replace only if the plan is smaller.
__device__ __noinline__ bool pack_pairs(Function& f) {
    bool escaped=false,any=false;
    for (unsigned i=lane_id()+3;i<f.n-2;i+=32) {
        const IrOp& o=f.p[i];
        f.ws->busy[i]=f.live[i]&physical;
        any|=sse_store(o.op);
        if (!(effect(o).use&gp(RBP))) continue;
        bool rd=(load(o.op) || sse_load(o.op)) && o.r2==RBP;
        bool wr=(store(o.op) || sse_store(o.op)) && o.r1==RBP && (!store(o.op) || o.r2!=RBP);
        bool alu=o.op==IR_XMEM && o.r2==RBP && !index_tag(o) && (uint8_t)o.aux!=IR_LEA && o.r1!=RBP;
        escaped|=!rd && !wr && !alu;
    }
    if (!__any_sync(warp,any)) return true;
    escaped=__any_sync(warp,escaped);
    if (!f.analyze(false,0,false,0,true)) return false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        unsigned end=min(f.n-2,(unsigned)f.ws->begin[b+1]);
        unsigned start=max(3u,(unsigned)f.ws->begin[b]);
        unsigned mid=end,n=0,prior=0;
        for (unsigned i=start;i<end;++i) {
            const IrOp& o=f.p[i]; uint8_t k=o.op;
            if (k==IR_NOP) continue;
            if (!(sse_load(k) || sse_store(k) || k==IR_MOVSS_RR || k==IR_MOVSD_RR ||
                (k>=IR_ADDSD && k<=IR_DIVSS) || k==IR_LEA || (k==IR_XMEM && (uint8_t)o.aux==IR_LEA))) {
                start=i+1;mid=end;n=0;continue;
            }
            ++n;
            if (!sse_store(k)) continue;
            if (mid<end) {
                FpLane x,y;
                PairPlan plan;
                // First try the complete DAG including address generation.
                // A leading live-out pointer update can instead stay in place.
                bool match=false;
                if (n<=72 && i-start<768) for (;;) {
                    if (x.parse(f.p,start,mid,0) && y.parse(f.p,mid+1,i,x.gp_defs) &&
                        !((x.gp_defs|y.gp_defs)&f.ws->busy[i]) && plan.build(x,y,f.live[i],!escaped) &&
                        ((!escaped && plan.complement(f,x,y,i,end,n)) || plan.n<n)) {
                        match=true; break;
                    }
                    while (start<mid && f.p[start].op==IR_NOP) ++start;
                    if (start>=mid || (f.p[start].op!=IR_LEA && f.p[start].op!=IR_XMEM)) break;
                    ++start; --n; --prior;
                }
                if (match) {
                    for (unsigned j=start;j<=i;++j) {
                        uint8_t flags=f.p[j].flags;
                        if (j-start<plan.n) f.p[j]=plan.ops[j-start]; else f.p[j].op=IR_NOP;
                        f.p[j].flags=flags;
                    }
                    start=i+1;mid=end;n=0;continue;
                }
                start=mid+1; n-=prior;
            }
            mid=i;prior=n;
        }
    }
    __syncwarp();
    forward_pairs(f);
    if (!escaped && !f.has_call) {
        color_pairs(f);
        if (!f.analyze(false,0,false,0,true)) return false;
        pair_copies(f);
    }
    return f.analyze(false);
}

// Strip-mine a closed, zero-based induction. Prove address expressions by
// interpreting the selected GP IR, not by matching a particular instruction
// listing. All streams advance by exactly one element and the only store is
// last. Only the induction and an optional integer reduction can escape.
struct VectorLoop {
    IrOp* code;
    unsigned count, available;
    unsigned width, iv, last;
    // Stream address: low byte is the invariant base, next byte is
    // log2(stride)+1 (zero denotes a uniform), high word the displacement.
    uint64_t address[16];
    uint8_t values[32]; // GP / XMM scalar value -> vector register + 1
    uint64_t streams[8];
    uint8_t load_kind[7],home[7];
    unsigned original; // unmodified input registers in this iteration
    unsigned inputs;
    bool uniform,fill;
    static constexpr uint64_t invalid=~0ull, counter=0xfe;
    // The physical mask excludes loop-carried XMM values and ABI live-outs.
    // Keep broadcasts in the preheader. They may use the trip-count scratch
    // before the loop materializes its rounded limit, never inside the loop.
    IrOp setup[20];
    unsigned setup_n,free,pinned;
    uint8_t temp,acc,reduce,aggregate,mode,dot_value;
    unsigned raw_u8,raw_s8,raw_s16,raw_u16,raw_u32,raw_s32,extended;
    unsigned pointers,strides,referenced;
    static constexpr uint8_t carry=17, invariant=32;
    __device__ uint8_t take() {
        if (!free) return 16;
        unsigned r=__ffs(free)-1;
        free&=free-1;
        return r;
    }
    __device__ bool init(IrOp o) {
        if (setup_n==20) return false;
        if (o.op==IR_SIMD_MEM || o.op==IR_SIMD_RR) pinned|=gp(o.r1);
        setup[setup_n++]=o; return true;
    }
    __device__ uint8_t splat(uint8_t src,uint64_t val=0) {
        if (src<invariant) return src;
        uint8_t r=take();
        if (r==16 || !width) return 0;
        if (src>=invariant+16) {
            if (!init(vec_rr(0x6670,r,src-invariant-16,width==4?0:0x44))) return 0;
        } else {
            uint8_t g=src-invariant;
            bool literal=g==RSP;
            if (literal) {
                if (width==1) val=(uint8_t)val*0x01010101u;
                if (width==2) val=(uint16_t)val*0x00010001u;
                if (!init({(uint8_t)(width==8?IR_MOV_RI64:IR_MOV_RI32),temp,0,0,0,val})) return 0;
                g=temp;
            }
            if (!init({(uint8_t)(width==8?IR_MOVQ_XR:IR_MOVD_XR),r,g,0,0,0}) ||
                (!literal && width==1 && !init(vec_rr(0x6660,r,r))) ||
                (!literal && width<=2 && !init(vec_rr(0x6661,r,r))) ||
                !init(vec_rr(0x6670,r,r,width==8?0x44:0))) return 0;
        }
        return r+1;
    }
    // SSE2 has PMULLW, but no four-lane PMULLD. Compute even and odd
    // unsigned products separately; the low halves are sign-independent.
    __device__ bool product(uint8_t dst,uint8_t rhs,bool signed_dot) {
        if (signed_dot) {
            mode=2;
            return emit(vec_rr(0x66f5,dst,rhs)); // PMADDWD: two products per dword
        }
        if (width==2) return emit(vec_rr(0x66d5,dst,rhs));
        uint8_t x=take(),y=take();
        if (width!=4 || x==16 || y==16) return false;
        // A reduction or broadcast chosen later lives across the entire
        // loop, including these shuffles. Reserve both until publication.
        return  emit(vec_rr(0x6670,x,dst,0xb1)) && emit(vec_rr(0x6670,y,rhs,0xb1)) &&
                emit(vec_rr(0x66f4,dst,rhs)) && emit(vec_rr(0x66f4,x,y)) &&
                emit(vec_rr(0x6670,dst,dst,0x88)) && emit(vec_rr(0x6670,x,x,0x88)) &&
                emit(vec_rr(0x6662,dst,x));
    }
    // PMADDWD overflows only for two simultaneous (-32768)*(-32768)
    // products. INT_MIN itself is outside the true pair-sum range. Flip
    // that one sign mask to get the exact 33-bit sum before PADDQ.
    __device__ bool wide_product(uint8_t dst,uint8_t rhs) {
        uint8_t limit=take(),exception=take(),sign=take(),high=take();
        if (high==16 || !init({IR_MOV_RI32,temp,0,0,0,0x80000000u}) ||
            !init({IR_MOVD_XR,limit,temp,0,0,0}) || !init(vec_rr(0x6670,limit,limit,0))) return false;
        return emit(vec_rr(0x66f5,dst,rhs)) && emit(vec_rr(0x28,exception,limit)) &&
               emit(vec_rr(0x6676,exception,dst)) && emit(vec_rr(0x66ef,sign,sign)) &&
               emit(vec_rr(0x6666,sign,dst)) && emit(vec_rr(0x66ef,sign,exception)) &&
               emit(vec_rr(0x28,high,dst)) && emit(vec_rr(0x6662,dst,sign)) &&
               emit(vec_rr(0x666a,high,sign)) && emit(vec_rr(0x66d4,dst,high));
    }
    // Widen *before* reducing. A narrow packed add followed by extension
    // would lose carries. Unpack both halves with zero or the sign mask.
    __device__ bool widen_sum(uint8_t d,bool sign) {
        if (width==2 && sign) {
            uint8_t ones=splat(invariant+RSP,1);
            return ones && emit(vec_rr(0x66f5,d,ones-1));
        }
        uint8_t ext=take(),high=take();
        if (ext==16 || high==16) return false;
        unsigned lo=width==2?0x6661:0x6662;
        if (sign) {
            if (!emit(vec_rr(0x66ef,ext,ext)) || !emit(vec_rr(0x6666,ext,d))) return false;
        } else if (!init(vec_rr(0x66ef,ext,ext))) return false;
        return emit(vec_rr(0x28,high,d)) && emit(vec_rr(lo,d,ext)) &&
               emit(vec_rr(lo+8,high,ext)) && emit(vec_rr(reduction_op(),d,high));
    }
    // Reduce only wrapping integer addition and bitwise operators. A
    // reduction must consume its sole prior value exactly once, last.
    __device__ bool reduction(uint8_t k,uint8_t a,uint8_t b) {
        if ((a==carry)==(b==carry)) return false;
        uint8_t v=a==carry?b:a;
        if (!v || v>16) return false;
        bool plus=k==IR_ADD_RR32 || k==IR_ADD_RR64;
        if (mode==1) {
            if (!plus || dot_value!=v) return false;
        } else if (width==1 && plus && (raw_u8&gp(v-1))) mode=1;
        else if (mode==3) {
            if (k!=IR_ADD_RR64 || dot_value!=v) return false;
        } else if (mode==2) {
            if (k!=IR_ADD_RR32 || dot_value!=v) return false;
        } else if (width==2 && k==IR_ADD_RR32 && ((raw_s16|raw_u16)&gp(v-1))) {
            if (!widen_sum(v-1,raw_s16&gp(v-1))) return false;
        } else if (width==4 && k==IR_ADD_RR64 && ((raw_s32|raw_u32)&gp(v-1))) {
            if (!widen_sum(v-1,raw_s32&gp(v-1))) return false;
        } else if (width!=(k>=IR_ADD_RR32?4:8)) return false;
        aggregate=take();
        unsigned identity=k==IR_AND_RR32 || k==IR_AND_RR64 ? 0x6676:0x66ef;
        if (aggregate==16 || !init(vec_rr(identity,aggregate,aggregate))) return false;
        if (mode==1) {
            uint8_t zero=take();
            if (zero==16 || !init(vec_rr(0x66ef,zero,zero)) || !emit(vec_rr(0x66f6,v-1,zero))) return false;
        }
        reduce=k;
        return emit(vec_rr(reduction_op(),aggregate,v-1));
    }
    __device__ unsigned reduction_op() const {
        if (reduce==IR_XOR_RR32 || reduce==IR_XOR_RR64) return 0x66ef;
        if (reduce==IR_OR_RR32 || reduce==IR_OR_RR64) return 0x66eb;
        if (reduce==IR_AND_RR32 || reduce==IR_AND_RR64) return 0x66db;
        return reduce==IR_ADD_RR32?0x66fe:0x66d4;
    }
    __device__ bool finish_reduction() {
        bool dword=reduce>=IR_ADD_RR32;
        uint8_t t=take();
        return t<16 && emit(vec_rr(0x6670,t,aggregate,0x4e)) && emit(vec_rr(reduction_op(),aggregate,t)) &&
               (!dword || mode==1 || (emit(vec_rr(0x6670,t,aggregate,0xb1)) && emit(vec_rr(reduction_op(),aggregate,t)))) &&
               emit({(uint8_t)(dword?IR_MOVD_RX:IR_MOVQ_RX),temp,aggregate,0,0,0}) &&
               emit({reduce,acc,temp,0,0,0});
    }


    __device__ bool emit(IrOp o) {
        if (count==available) return false;
        if (o.op==IR_SIMD_RR) original&=~gp(o.r1);
        code[count++]=o;
        return true;
    }
    __device__ uint64_t addr(const IrOp& o, unsigned base) const {
        uint64_t v=address[base];
        unsigned index=o.op==IR_XMEM ? index_tag(o) : 0;
        if (v==counter && index && !(o.aux&0x6000u)) {
            v=address[index-1];
            index=base+1;
        }
        if (v==invalid || v==counter) return invalid;
        if (index) {
            if (address[index-1]!=counter || (v&0xff00)) return invalid;
            v|=((((o.aux>>13)&3)+1u)<<8);
        }
        if (!signed32((uint64_t)(int64_t)(int32_t)(v>>32)+o.imm)) return invalid;
        return v+(o.imm<<32);
    }
    __device__ bool memory(const IrOp& o,uint8_t k,bool fp,bool write) {
        unsigned bytes=mem_width(k),r=write && o.op!=IR_XMEM ? o.r2 : o.r1;
        unsigned base=write && o.op!=IR_XMEM ? o.r1 : o.r2;
        uint64_t a=addr(o,base);
        unsigned scale=(a>>8)&255;
        bool pointer=(a&255)<16 && (pointers&gp(a));
        if (pointer) {
            if (scale || (1u<<((strides>>((a&15)*2))&3))!=bytes) return false;
            referenced|=gp(a);
        }
        if (a==invalid || ((a&255)==RSP) || ((a&255)==RBP && scale) ||
            (width && bytes!=width) || (scale ? (1u<<(scale-1))!=bytes : (!pointer && (write || (a&255)!=RBP)))) return false;
        width=bytes;
        unsigned sib=scale ? (iv+1)|((scale-1)<<5) : 0;
        uint64_t d=(uint64_t)(int64_t)(int32_t)(a>>32);
        uint8_t& v=values[(fp?16:0)+r];
        if (write) {
            if (!v || v>16 || !(scale || pointer)) return false;
            streams[inputs]=a;
            return emit(vec_mem(0xf37f,v-1,a,d,sib));
        }
        // No writes precede the terminal store. Reuse an identical load
        // only while its original value and extension are still available.
        if (scale || pointer) for (unsigned i=0;i<inputs;++i) {
            if (streams[i]!=a || load_kind[i]!=k || !(original&gp(home[i]))) continue;
            v=home[i]+1;
            if (!fp) address[r]=invalid;
            return true;
        }
        if (!free || inputs>=7) return false;
        uint8_t x=take();
        if (k==IR_MOV_RM32) raw_u32|=gp(x);
        if (k==IR_MOVSXD_RM) raw_s32|=gp(x);
        if (k==IR_MOVZX_RM8) raw_u8|=gp(x);
        if (k==IR_MOVSX_RM8) raw_s8|=gp(x);
        if (k==IR_MOVSX_RM16) raw_s16|=gp(x);
        if (k==IR_MOVZX_RM16) raw_u16|=gp(x);
        v=x+1;
        if (!fp) address[r]=invalid;
        if (scale || pointer) {
            original|=gp(x); home[inputs]=x; load_kind[inputs]=k;
            streams[inputs++]=a;
            return emit(vec_mem(0xf36f,x,a,d,sib));
        }
        // A stack broadcast is legal only for a non-escaping local.
        uniform=true;
        return (int32_t)d<=-(int)bytes && (bytes==4 || bytes==8) &&
               init(vec_mem(bytes==4?0xf310:0xf210,x,RBP,d)) && init(vec_rr(0x6670,x,x,bytes==4?0:0x44));
    }
    // The same value may be a loop invariant or feed multiple scalar uses.
    // Never destroy its home when selecting two-address SSE2 operations.
    __device__ uint8_t writable(unsigned x,uint8_t v) {
        bool shared=pinned&gp(v-1);
        for (unsigned i=0;i<32;++i) shared|=i!=x && values[i]==v;
        if (!shared) return v;
        uint8_t t=take();
        if (t==16 || !emit(vec_rr(0x28,t,v-1))) return 0;
        return t+1;
    }
    __device__ bool shift_lanes(const IrOp& o) {
        unsigned k=o.op,x=o.r1;
        uint8_t v=values[x];
        if (v<1 || v>16 || !o.r2 || o.r2>=width*8 || width<4) return false;
        bool wide=shift(k), left=k==IR_SHL_I64 || k==IR_SHL_I32;
        bool sign=k==IR_SAR_I64 || k==IR_SAR_I32;
        // PSRAQ is not available in SSE2. A widened logical shift is
        // valid only on a proven zero-extended source.
        if ((width==8 && (!wide || sign)) ||
            (width==4 && wide && !left && !((raw_u32|raw_s32)&gp(v-1)))) return false;
        bool sign_fill=wide ? !!(raw_s32&gp(v-1)):sign;
        unsigned op=left ? 0x66f2 : sign_fill ? 0x66e2:0x66d2;
        uint8_t count_reg=take(), d=writable(x,v);
        if (!d || count_reg==16 || !init({IR_MOV_RI32,temp,0,0,0,o.r2}) ||
            !init({IR_MOVD_XR,count_reg,temp,0,0,0})) return false;
        values[x]=d; address[x]=invalid; raw_u32&=~gp(d-1); raw_s32&=~gp(d-1);
        return emit(vec_rr(op+(width==8),d-1,count_reg));
    }
    // PCMPEQ/PCMPGT produce all bits set. Keep exactly one bit per
    // element, then PSADBW sums each half without byte/word overflow.
    // Narrow promoted operands must agree on the sign of the extension.
    __device__ bool predicate(const IrOp& c,const IrOp& set) {
        if ((reduce!=IR_ADD_RR32 && reduce!=IR_ADD_RR64) || set.r2==acc) return false;
        unsigned cc=set.r1;
        bool equal=cc==CC_E || cc==CC_NE;
        bool ordered=cc==CC_L || cc==CC_LE || cc==CC_G || cc==CC_GE;
        bool below=cc==CC_B || cc==CC_BE || cc==CC_A || cc==CC_AE;
        if (!equal && !ordered && !below) return false;
        uint8_t a=0,b=0;
        bool bias=below;
        if (c.op==IR_XMEM) {
            unsigned k=(uint8_t)c.aux;
            bool literal=k>=XM_CMPI8 && k<=XM_CMPI32;
            unsigned size=literal ? k-XM_CMPI8 : k==XM_CMP8 ? 0 : k==XM_CMP16 ? 1 : k==IR_CMP_RR32 ? 2:3;
            if (size==3 || (!literal && !equal)) return false;
            IrOp m=c; m.r1=RSP; m.imm=(uint64_t)(int64_t)(int32_t)c.imm;
            if (!memory(m,size==0?IR_MOVZX_RM8:size==1?IR_MOVZX_RM16:IR_MOV_RM32,false,false)) return false;
            a=values[RSP];
            b=literal ? splat(invariant+RSP,c.imm>>32):values[c.r1];
        } else {
            if (!width || width>4 || c.op!=IR_CMP_RR32) return false;
            a=values[c.r1]; b=values[c.r2];
            if (width<4) {
                auto promoted=[&](unsigned g,uint8_t v) {
                    if (v>=invariant && (extended&gp(g))) return 1;
                    if (!v || v>16) return 0;
                    unsigned bit=gp(v-1);
                    return (width==1?raw_u8:raw_u16)&bit ? 1 : (width==1?raw_s8:raw_s16)&bit ? 2 : 0;
                };
                int form=promoted(c.r1,a);
                if (!form || form!=promoted(c.r2,b)) return false;
                bias=form==1 || below;
            }
        }
        if (!a || !b || a==carry || b==carry) return false;
        bool invert=cc==CC_NE || cc==CC_LE || cc==CC_GE || cc==CC_BE || cc==CC_AE;
        bool byte_order=!equal && bias && width==1;
        bool swap=(equal || byte_order) ? (a>=invariant || (pinned&gp(a-1))) : cc==CC_L || cc==CC_GE || cc==CC_B || cc==CC_AE;
        if (swap) { uint8_t t=a; a=b; b=t; }
        a=splat(a); b=splat(b);
        if (!a || !b) return false;
        auto local=[&](uint8_t& x) {
            if (!(pinned&gp(x-1))) return true;
            uint8_t tmp=take();
            if (tmp==16 || !emit(vec_rr(0x28,tmp,x-1))) return false;
            x=tmp+1; return true;
        };
        if (!local(a)) return false;
        if (byte_order) {
            // min(a,b)==b is a>=b and max(a,b)==b is a<=b. Invert
            // for a strict inequality. This needs no extra sign vector.
            bool minimum=(cc==CC_GE || cc==CC_L || cc==CC_AE || cc==CC_B)!=swap;
            invert=cc==CC_L || cc==CC_G || cc==CC_B || cc==CC_A;
            equal=true;
            if (!emit(vec_rr(minimum ? 0x66da:0x66de,a-1,b-1))) return false;
        } else if (bias && !equal) {
            // Toggle the sign bit to compare unsigned lanes via PCMPGT.
            uint8_t sign=splat(invariant+RSP,1u<<(width*8-1));
            if (!sign || !local(b) || !emit(vec_rr(0x66ef,a-1,sign-1)) ||
                (a!=b && !emit(vec_rr(0x66ef,b-1,sign-1)))) return false;
        }
        uint8_t one=splat(invariant+RSP,1);
        unsigned op=(equal ? 0x6674 : 0x6664)+__ffs(width)-1;
        if (!one || !emit(vec_rr(op,a-1,b-1)) || !emit(vec_rr(invert ? 0x66df:0x66db,a-1,one-1))) return false;
        values[set.r2]=a;
        mode=1; dot_value=a;
        return true;
    }
    // C's integer promotions turn byte/word min and max into a signed
    // dword compare, then a diamond that reloads the selected element.
    // Require that both loads already executed, with unchanged addresses.
    // The scalar diamond remains intact for short or overlapping inputs.
    __device__ bool extremum(const IrOp* p) {
        const IrOp& a=p[0]; const IrOp& b=p[1];
        const IrOp& cmp=p[2]; const IrOp& edge=p[3];
        const IrOp& yes=p[4]; const IrOp& no=p[6];
        if (a.op!=IR_XMEM || b.op!=IR_XMEM || cmp.op!=IR_CMP_RR32 || edge.op!=IR_JCC ||
            cmp.r1!=a.r1 || cmp.r2!=b.r1 || a.r1==b.r1 || yes.r1!=no.r1) return false;
        uint8_t k=a.aux;
        if ((k!=IR_MOVZX_RM8 && k!=IR_MOVSX_RM16) || k!=(uint8_t)b.aux ||
            ((effect(a).use|effect(b).use)&(gp(a.r1)|gp(b.r1)))) return false;
        auto same=[](const IrOp& x,const IrOp& y) {
            return x.op==y.op && x.r2==y.r2 && x.aux==y.aux && x.imm==y.imm;
        };
        bool swap=same(a,no) && same(b,yes);
        if (!swap && !(same(a,yes) && same(b,no))) return false;
        bool less=edge.r1==CC_L || edge.r1==CC_LE;
        if (!less && edge.r1!=CC_G && edge.r1!=CC_GE) return false;
        if (!memory(a,k,false,false) || !memory(b,k,false,false)) return false;
        uint8_t x=values[a.r1], y=values[b.r1];
        unsigned op=k==IR_MOVZX_RM8 ? 0x66da : 0x66ea;
        values[yes.r1]=x; address[yes.r1]=invalid;
        return emit(vec_rr(op+(less!=swap ? 4:0),x-1,y-1));
    }
    __device__ bool lower(const IrOp& o,bool final,bool penultimate,bool wide_dot) {
        uint8_t k=o.op==IR_XMEM ? (uint8_t)o.aux:o.op;
        // Immediate stores carry their signed payload in the high dword.
        // Materialize a broadcast only for a single terminal write.
        if (o.op==IR_XMEM && k>=XM_STORE8 && k<=XM_STORE64) {
            if (!final || reduce || inputs) return false;
            width=1u<<(k-XM_STORE8);
            uint64_t literal=(uint64_t)(int64_t)(int32_t)(o.imm>>32);
            values[RSP]=splat(invariant+RSP,literal);
            IrOp dst=o; dst.r1=RSP; dst.imm=(uint64_t)(int64_t)(int32_t)o.imm;
            uint8_t kind=width==8 ? IR_MOV_MR64 : width==4 ? IR_MOV_MR32 : width==2 ? IR_MOV_MR16 : IR_MOV_MR8;
            fill=true;
            return memory(dst,kind,false,true);
        }
        if (store(k) || sse_store(k)) {
            if (!final) return false;
            uint8_t& src=values[(sse_store(k)?16:0)+(o.op==IR_XMEM ? o.r1:o.r2)];
            if (!inputs && src>=invariant) {
                width=mem_width(k);
                src=splat(src);
                fill=true;
            }
            return memory(o,k,sse_store(k),true);
        }
        if (final && !reduce) return false;
        if (load(k) || sse_load(k)) return memory(o,k,sse_load(k),false);
        unsigned x=o.r1,y=o.r2;
        if (o.op==IR_ADD_RI64 && (pointers&gp(x))) {
            address[x]+=o.imm<<32;
            return true;
        }
        if (shift(k) || (k>=IR_SHL_I32 && k<=IR_SAR_I32)) return shift_lanes(o);
        if (k==IR_LEA) {
            address[x]=addr(o,y); values[x]=0;
            return address[x]!=invalid;
        }
        // Convert an ALU memory operand into a vector load and the same
        // binary operation. Use a separate value number, not a GP alias.
        unsigned rhs=0;
        if (o.op==IR_XMEM) {
            if (!rr(k) || cmp(k)) return false;
            IrOp m=o; m.r1=RSP;
            if (!memory(m,k>=IR_ADD_RR32?IR_MOV_RM32:IR_MOV_RM64,false,false)) return false;
            rhs=values[RSP]; values[RSP]=0;
        }
        if (copy(k) || k==IR_MOVSXD_RR) {
            uint64_t v=address[y];
            if (k!=IR_MOV_RR64 && v!=counter && (v!=invalid || !width || width>4 || values[y]==carry)) return false;
            if (v==counter && k!=IR_MOV_RR64 && k!=last) return false;
            if (k!=IR_MOV_RR64 && values[y] && values[y]<=16) {
                original&=~gp(values[y]-1);
                raw_s32&=~gp(values[y]-1);
                raw_u32&=~gp(values[y]-1);
                if (penultimate && width==4 && reduce==IR_ADD_RR64 && x==acc) {
                    if (k==IR_MOVSXD_RR) raw_s32|=gp(values[y]-1);
                    else raw_u32|=gp(values[y]-1);
                }
            }
            address[x]=v; values[x]=values[y];
            return true;
        }
        if (k==IR_MOVSS_RR || k==IR_MOVSD_RR) {
            if (k==IR_MOVSS_RR && width!=4) return false;
            values[16+x]=values[16+y];
            return values[16+x]!=0;
        }
        if (!width) return false;
        uint8_t krr=k;
        bool multiply=mul(k);
        unsigned op=0;
        if (k>=IR_ADDSD && k<=IR_DIVSS) {
            if (width!=(k>=IR_ADDSS?4:8)) return false;
            constexpr uint8_t arith[]={0x58,0x5c,0x59,0x5e};
            op=(width==8 ? 0x6600 : 0)|arith[(k-IR_ADDSD)&3];
            x+=16; y+=16;
        } else {
            if (ri(k) && !cmp(k)) {
                constexpr uint8_t order[]={0,3,2,1,4};
                krr=k>=IR_ADD_RI32?IR_ADD_RR32+order[k-IR_ADD_RI32]:IR_ADD_RR64+order[k-IR_ADD_RI64];
                rhs=splat(invariant+RSP,(uint64_t)(int64_t)(int32_t)o.imm);
                if (!rhs) return false;
            }
            if (multiply) {
                if (width>4) return false;
            } else {
                if (!rr(krr) || cmp(krr) || (width>4 && krr>=IR_ADD_RR32)) return false;
                unsigned z=krr>=IR_ADD_RR32 ? krr-IR_ADD_RR32 : krr-IR_ADD_RR64;
                constexpr unsigned ops[]={0x66fc,0x66f8,0x66db,0x66eb,0x66ef};
                op=ops[z];
                if (z<2) op=width==8 ? (z ? 0x66fb : 0x66d4) : op+__ffs(width)-1;
            }
            address[x]=invalid;
        }
        uint8_t v=values[x], w=rhs ? rhs:values[y];
        if (final) return reduce && k==reduce && x==acc && reduction(k,v,w);
        if (v==carry || w==carry) return false;
        v=splat(v); w=splat(w);
        if (!v || !w) return false;
        values[x]=writable(x,v);
        if (!values[x]) return false;
        uint8_t d=values[x]-1;
        raw_u32&=~gp(d); raw_s32&=~gp(d);
        bool dot=multiply && width==2 && reduce==IR_ADD_RR32 && penultimate &&
                 (raw_s16&gp(v-1)) && (raw_s16&gp(w-1));
        bool full=wide_dot && width==2 && (raw_s16&gp(v-1)) && (raw_s16&gp(w-1));
        raw_u8&=~gp(d); raw_s8&=~gp(d); raw_s16&=~gp(d); raw_u16&=~gp(d);
        if (full) { dot_value=d+1; mode=3; return wide_product(d,w-1); }
        if (dot) dot_value=d+1;
        return multiply ? product(d,w-1,dot) : emit(vec_rr(op,d,w-1));
    }
};

// Append the original scalar loop unchanged. A possible forward dependence
// shorter than a vector goes there *before* the first wide access. Identical
// streams and backward overlap are safe because all lanes read before writing.
__device__ __noinline__ unsigned vector_loop(Function& f,IrOp* p,unsigned n,unsigned end,
                                            bool private_frame) {
    unsigned h=p[end].imm;
    if (h<1 || h+3>end || end-h>64 || end+1>=n || f.n<=n || (f.ws->busy[end]>>16)) return n;
    const IrOp& inc=p[end-2]; IrOp cmp=p[end-1];
    bool wide=inc.op==IR_ADD_RI64, sign=p[end].r1==CC_L || p[end].r1==CC_LE;
    bool inclusive=p[end].r1==CC_LE || p[end].r1==CC_BE;
    if ((!wide && inc.op!=IR_ADD_RI32) || inc.imm!=1 || (!sign && !inclusive && p[end].r1!=CC_B) ||
        inc.r1!=cmp.r1 || (gp(inc.r1)&stack)) return n;
    bool fixed=cmp.op==(wide?IR_CMP_RI64:IR_CMP_RI32);
    if (inclusive) {
        if (!fixed || cmp.imm>=0x7fffffff) return n;
        ++cmp.imm;
    }
    unsigned init=h-1;
    bool bottom=!fixed && h>=2 && p[init].op==IR_JMP && !p[init].flags && p[init].imm==end-1;
    if (fixed) {
        if (cmp.imm<2 || cmp.imm>0x7fffffffu) return n;
    } else {
        if (cmp.op!=(wide?IR_CMP_RR64:IR_CMP_RR32) || cmp.r1==cmp.r2 || (gp(cmp.r2)&stack)) return n;
        if (bottom) init--;
        else {
            if (h<3) return n;
            const IrOp& guard=p[h-2]; const IrOp& skip=p[h-1];
            if (guard.flags || skip.flags || skip.op!=IR_JCC || skip.imm!=end+1) return n;
            bool direct=guard.op==cmp.op && guard.r1==cmp.r1 && guard.r2==cmp.r2 && skip.r1==(sign?CC_GE:CC_AE);
            bool zero=guard.op==(wide?IR_TEST_RR64:IR_TEST_RR32) && guard.r1==cmp.r2 && guard.r2==cmp.r2 &&
                      (sign?skip.r1==CC_LE:(skip.r1==CC_E || skip.r1==CC_BE));
            if (!direct && !zero) return n;
            init-=2;
        }
    }
    if (!imm(p[init].op) || p[init].r1!=inc.r1 || p[init].imm) return n;
    // The only permitted internal targets are the false and join arms
    // of the final min/max diamond. Each edge is verified before emission.
    bool select=end-h>=10 && p[end-7].op==IR_JCC && p[end-7].imm==end-4 &&
                p[end-5].op==IR_JMP && p[end-5].imm==end-3;
    unsigned defs=0,used=0,fp_defs=0;
    for (unsigned i=h;i<=end;++i) {
        if (i!=h && p[i].flags && !(bottom && i==end-1) &&
            !(select && (i==end-4 || i==end-3))) return n;
        used|=f.ws->busy[i];
        if (i<end-2) {
            defs|=effect(p[i]).def;
            fp_defs|=fp_effect(p[i]).def;
        }
    }
    const IrOp& update=p[end-3];
    uint8_t k=update.op==IR_XMEM ? (uint8_t)update.aux:update.op;
    bool reduction=k==IR_ADD_RR32 || k==IR_ADD_RR64 || k==IR_XOR_RR32 || k==IR_XOR_RR64 ||
                   k==IR_OR_RR32 || k==IR_OR_RR64 || k==IR_AND_RR32 || k==IR_AND_RR64;
    Mask recurrence=reduction ? gp(update.r1):0;
    // Recover affine pointer recurrences independently of the induction
    // counter. Every definition must be the one positive stride update;
    // all accesses through it must have exactly that element width.
    unsigned candidates=0,other=0,steps=0;
    for (unsigned i=h;i<end-2;++i) {
        const IrOp& a=p[i]; unsigned set=effect(a).def&physical;
        if (a.op==IR_ADD_RI64 && a.imm && a.imm<=8 && !(a.imm&(a.imm-1))) {
            other|=set&candidates;
            candidates|=set;
            steps|=(__ffs((unsigned)a.imm)-1u)<<(a.r1*2);
        } else other|=set;
    }
    unsigned pointers=candidates&~(other|stack|recurrence);
    if ((defs&(stack|gp(inc.r1)|(fixed?0:gp(cmp.r2))|(f.ws->busy[end]&~(recurrence|pointers)))&physical) ||
        (fp_defs&f.live[end])) return n;
    unsigned temp=caller&~used;
    if (!temp) return n;
    uint8_t t=__ffs(temp)-1;
    VectorLoop v{};
    v.temp=t; v.pointers=pointers; v.strides=steps;
    v.free=0xffffu&~(f.live[end]|(f.live[end]>>16));
    v.code=f.p; v.available=f.n-n; v.iv=inc.r1;
    v.last=wide?IR_NOP:sign?IR_MOVSXD_RR:IR_MOV_RR32;
    for (unsigned i=0;i<16;++i) {
        v.address[i]=(defs&~pointers)&gp(i) ? VectorLoop::invalid:i;
        if (!((defs|stack)&gp(i))) v.values[i]=VectorLoop::invariant+i;
        if (!(fp_defs&(gp(i)*65537u))) v.values[i+16]=VectorLoop::invariant+16+i;
    }
    v.address[v.iv]=VectorLoop::counter;
    v.values[v.iv]=0;
    if (reduction) {
        v.reduce=k; v.acc=update.r1;
        v.values[v.acc]=VectorLoop::carry;
    }
    for (unsigned i=h;i<end-2;++i) {
        const IrOp& o=p[i];
        if (select && i+10==end) {
            if (!v.extremum(p+i)) return n;
            i+=6;
        } else if (imm(o.op) && i+1<end-3 && p[i+1].r2==o.r1 &&
            ((v.width==4 && p[i+1].op==IR_MOVD_XR) || (v.width==8 && p[i+1].op==IR_MOVQ_XR))) {
            v.address[o.r1]=VectorLoop::invalid;
            v.values[o.r1]=0;
            unsigned dest=p[++i].r1+16;
            v.values[dest]=v.splat(VectorLoop::invariant+RSP,o.op==IR_MOV_RI32?(uint32_t)o.imm:o.imm);
            if (!v.values[dest]) return n;
        } else if (reduction && i+5==end && p[i+1].op==IR_SETCC) {
            if (!v.predicate(o,p[i+1])) return n;
            ++i;
        } else if (reduction && i+6==end && ((o.op==IR_MOVZX_RR8 && v.width==1) ||
                    (o.op==IR_MOVZX_RR16 && v.width==2)) && p[i+1].op==IR_CMP_RR32 &&
                   v.values[o.r2]>=VectorLoop::invariant) {
            v.values[o.r1]=v.values[o.r2]; v.extended|=gp(o.r1);
        } else {
            // A signed product, optional save of the accumulator, exact
            // sign extension, then its only use by the final addition.
            bool dot=k==IR_ADD_RR64 && o.op==IR_IMUL_RR32 && (i+5==end ||
                (i+6==end && p[i+1].op==IR_MOV_RR64 && p[i+1].r2==v.acc && p[i+1].r1!=o.r1)) &&
                p[end-4].op==IR_MOVSXD_RR && p[end-4].r2==o.r1;
            if (!v.lower(o,i==end-3,i==end-4,dot)) return n;
        }
    }
    if (v.referenced!=pointers) return n;
    if ((v.uniform && !private_frame) || !v.width || (!v.inputs && !v.fill)) return n;
    unsigned lanes=16/v.width;
    if (fixed && cmp.imm<lanes) return n;
    unsigned size=v.count;
    if (bottom && (!v.emit(cmp) || !v.emit({IR_JCC,(uint8_t)(sign?CC_GE:CC_AE),0,0,0,0}))) return n;
    uint64_t dst=v.streams[v.inputs];
    // On a tight IR budget use the smaller conservative distance test:
    // identical pointers then take the scalar path as well.
    bool exact_alias=v.available>=v.count+v.setup_n+5*v.inputs+__popc(pointers)+8;
    for (unsigned i=0;!reduction && i<v.inputs;++i) {
        uint64_t src=v.streams[i];
        bool done=false;
        for (unsigned j=0;j<i;++j) done|=v.streams[j]==src;
        if (done) continue;
        int64_t delta=(int64_t)(int32_t)(dst>>32)-(int32_t)(src>>32);
        if ((uint8_t)src==(uint8_t)dst) {
            if (delta>0 && delta<16) return n;
            continue;
        }
        if (!signed32(delta) || !v.emit({IR_LEA,t,(uint8_t)dst,0,0,(uint64_t)delta}) ||
            !v.emit({IR_SUB_RR64,t,(uint8_t)src,0,0,0}) ||
            (exact_alias && !v.emit({IR_SUB_RI64,t,0,0,0,1})) ||
            !v.emit({IR_CMP_RI64,t,0,0,0,16u-exact_alias}) ||
            !v.emit({IR_JCC,CC_B,0,0,0,0})) return n;
    }
    for (unsigned i=0;i<v.setup_n;++i) if (!v.emit(v.setup[i])) return n;
    if (fixed) {
        if (!v.emit({IR_MOV_RI32,t,0,0,0,cmp.imm & -(uint64_t)lanes})) return n;
    } else if (!v.emit({(uint8_t)(wide?IR_MOV_RR64:IR_MOV_RR32),t,cmp.r2,0,0,0}) ||
               !v.emit({(uint8_t)(wide?IR_AND_RI64:IR_AND_RI32),t,0,0,0,-(uint64_t)lanes}) ||
               !v.emit({IR_JCC,CC_E,0,0,0,0})) return n;
    unsigned prefix=v.count-size, body=h+prefix;
    for (unsigned m=pointers;m;m&=m-1)
        if (!v.emit({IR_ADD_RI64,(uint8_t)(__ffs(m)-1),0,0,0,16})) return n;
    if (!v.emit({inc.op,inc.r1,0,0,0,lanes}) ||
        !v.emit({(uint8_t)(wide?IR_SUB_RI64:IR_SUB_RI32),t,0,0,0,lanes}) ||
        !v.emit({IR_JCC,CC_NE,0,0,0,body}) || (reduction && !v.finish_reduction()) ||
        !v.emit(cmp) || !v.emit({IR_JCC,CC_E,0,0,0,0})) return n;
    // Nothing is published until the complete guard, body and latch fit.
    unsigned growth=v.count;
    for (unsigned i=n;i-->0;) {
        IrOp o=p[i];
        if (branch(o.op) && o.imm>=h) o.imm+=growth;
        p[i<h?i:i+growth]=o;
    }
    if (bottom) p[h-1].op=IR_NOP;
    for (unsigned i=0;i<prefix;++i) {
        IrOp o=v.code[size+i];
        if (o.op==IR_JCC) o.imm=bottom && i==1 ? end+growth+1 : h+growth;
        p[h+i]=o;
    }
    for (unsigned i=0;i<size;++i) p[body+i]=v.code[i];
    p[body].flags=1;
    for (unsigned i=prefix+size;i<growth;++i) p[h+i]=v.code[i];
    p[h+growth-1].imm=end+growth+1;
    p[end+growth+1].flags=1;
    return n+growth;
}

// A store to a[i] followed on the next trip by a read of a[i-1] is
// not an independent stream. Hoist only its first load (after the trip
// guard), carry the value in a GP, and leave every other access in order.
// In particular, x may alias any element of a, even with a displacement.
__device__ __noinline__ unsigned forward_recurrence(Function& f,IrOp* p,unsigned n,unsigned end) {
    unsigned h=p[end].imm;
    if (h<3 || end<h+5 || end-h>24 || n+2>f.n || end+1>=n) return n;
    IrOp inc=p[end-2],limit=p[end-1],out=p[end-3];
    bool wide=inc.op==IR_ADD_RI64, sign=p[end].r1==CC_L;
    if ((!wide && inc.op!=IR_ADD_RI32) || inc.imm!=1 || (!sign && p[end].r1!=CC_B) ||
        limit.op!=(wide?IR_CMP_RR64:IR_CMP_RR32) || limit.r1!=inc.r1 || limit.r1==limit.r2 ||
        out.op!=IR_XMEM || ((uint8_t)out.aux!=IR_MOV_MR32 && (uint8_t)out.aux!=IR_MOV_MR64)) return n;
    const IrOp& init=p[h-3]; const IrOp& test=p[h-2]; const IrOp& skip=p[h-1];
    if (!imm(init.op) || init.r1!=inc.r1 || init.imm!=1 || test.flags || skip.flags ||
        test.op!=(wide?IR_CMP_RI64:IR_CMP_RI32) || test.r1!=limit.r2 || test.imm!=1 ||
        skip.op!=IR_JCC || skip.r1!=(sign?CC_LE:CC_BE) || skip.imm!=end+1) return n;
    unsigned bytes=mem_width((uint8_t)out.aux);
    if (!index_tag(out) || (1u<<((out.aux>>13)&3))!=bytes || (gp(out.r2)&stack) ||
        out.r2==inc.r1 || (f.ws->busy[end]>>16)) return n;
    unsigned cur=gp(inc.r1),prev=0,read=0,used=0;
    for (unsigned i=h;i<=end;++i) {
        const IrOp& a=p[i];
        if (i!=h && a.flags) return n;
        used|=f.ws->busy[i];
        if (i>=end-3) continue;
        unsigned def=effect(a).def&physical;
        if (def&(stack|gp(inc.r1)|gp(limit.r2)|gp(out.r2))) return n;
        bool current=false,prior=false;
        if (a.op==IR_MOV_RR64 || (!wide && a.op==(sign?IR_MOVSXD_RR:IR_MOV_RR32))) {
            current=cur&gp(a.r2); prior=prev&gp(a.r2);
        } else if ((a.op==IR_SUB_RI64 || (!wide && a.op==IR_SUB_RI32)) && a.imm==1) {
            prior=cur&gp(a.r1);
        } else if (a.op==IR_LEA && a.imm==~0ull) {
            prior=cur&gp(a.r2);
        } else if (a.op==IR_XMEM) {
            uint8_t k=a.aux;
            if (!load(k) && !(rr(k) && !cmp(k))) return n;
            if (a.r2==out.r2 && a.imm==out.imm && index_tag(a) && (prev&gp(index_tag(a)-1)) &&
                !((a.aux^out.aux)&0x6000u) && (k==(bytes==4?IR_MOV_RM32:IR_MOV_RM64) ||
                (rr(k) && (k>=IR_ADD_RR32)==(bytes==4)))) read=i;
        } else if (!(rr(a.op) || mul(a.op))) return n;
        cur=(cur&~def)|(current?def:0); prev=(prev&~def)|(prior?def:0);
    }
    unsigned spare=caller&~used;
    if (!spare || !read || !(cur&gp(index_tag(out)-1))) return n;
    for (unsigned i=0;i<n;++i) if (i!=end && branch(p[i].op) && p[i].imm==h) return n;
    uint8_t t=__ffs(spare)-1;
    IrOp& get=p[read];
    get.op=load((uint8_t)get.aux) ? (bytes==4 ? IR_MOV_RR32:IR_MOV_RR64) : (uint8_t)get.aux;
    get.r2=t;get.aux=0;
    for (unsigned i=n;i-->0;) {
        IrOp o=p[i];
        if (branch(o.op) && o.imm>=h) o.imm+=1+(o.imm>=end-2);
        p[i+(i>=h)+(i>=end-2)]=o;
    }
    p[h]={(uint8_t)(bytes==4?IR_MOV_RM32:IR_MOV_RM64),t,out.r2,0,0,out.imm};
    p[end-1]={(uint8_t)(bytes==4?IR_MOV_RR32:IR_MOV_RR64),t,out.r1,0,0,0};
    return n+2;
}

// D1 uses REP MOVSB only for aggregate assignment, a literal initializer
// or a hidden result. These are whole objects (exact self-assignment is
// allowed), not a general overlapping byte loop. REP STOSB initializes a
// local to zero. Neither form exposes the final strings registers here.
__device__ unsigned expand_object(Function& f,IrOp* p,unsigned n,unsigned i) {
    const IrOp& len=p[i-1];
    if (p[i].flags || !imm(len.op) || len.r1!=RCX || len.imm<16 || len.imm>128 ||
        (f.ws->busy[i]&(1u<<17))) return n;
    unsigned bytes=len.imm,chunks=(bytes+15)/16;
    bool copy=p[i].op==IR_REP_MOVSB;
    unsigned size=copy?2*chunks:chunks+1,extra=size-2;
    unsigned free=0xffffu&~(f.live[i]|(f.live[i]>>16));
    if (!free || n+extra>f.n) return n;
    uint8_t reg=__ffs(free)-1;
    unsigned flags=len.flags;
    for (unsigned j=n;j-->0;) {
        IrOp o=p[j];
        if (branch(o.op) && o.imm>i) o.imm+=extra;
        p[j+(j>i?extra:0)]=o;
    }
    unsigned pos=i-1;
    if (!copy) p[pos++]=vec_rr(0x66ef,reg,reg);
    for (unsigned j=0;j<chunks;++j) {
        // Right-align the final chunk. All bytes are part of the object,
        // even at a guard page, and repeated stores write identical data.
        unsigned off=min(16*j,bytes-16);
        if (copy) p[pos++]=vec_mem(0xf36f,reg,RSI,off);
        p[pos++]=vec_mem(0xf37f,reg,RDI,off);
    }
    p[i-1].flags=flags;
    return n+extra;
}

// The post-publish image shares the original warp scratch. Descending
// backedges leave all not-yet-visited indices and their liveness intact.
__device__ __noinline__ bool vector_loops(Function& f,IrOp* p,unsigned& n) {
    if (f.has_asm) return false;
    unsigned lane=lane_id();
    bool escaped=false,possible=false;
    for (unsigned i=lane;i<n;i+=32) {
        const IrOp& o=p[i];
        possible|=o.op==IR_REP_MOVSB || o.op==IR_REP_STOSB;
        if (o.op==IR_JCC && o.imm<i && i-o.imm<=64 && i>=2 &&
            (p[i-2].op==IR_ADD_RI32 || p[i-2].op==IR_ADD_RI64)) possible=true;
        if (i>=3 && (effect(o).use&gp(RBP))) {
            bool read=(load(o.op) || sse_load(o.op)) && o.r2==RBP;
            bool write=(store(o.op) || sse_store(o.op)) && o.r1==RBP && (!store(o.op) || o.r2!=RBP);
            escaped|=o.op!=IR_LEAVE && !read && !write;
        }
    }
    if (!__any_sync(warp,possible)) return false;
    escaped=__any_sync(warp,escaped);
    if (f.has_fp || f.has_call || f.fp_result) {
        Function image=f;
        image.p=p; image.n=n;
        if (!image.analyze(true,0,false,0,true)) return false;
    } else {
        for (unsigned i=lane;i<n;i+=32) f.live[i]=0;
        __syncwarp();
    }
    unsigned total=n;
    if (!lane) for (unsigned i=n;i-->1;) {
        if (p[i].op==IR_REP_MOVSB || p[i].op==IR_REP_STOSB) {
            total=expand_object(f,p,total,i);
            continue;
        }
        if (p[i].op!=IR_JCC || p[i].imm>=i) continue;
        unsigned head=p[i].imm;
        unsigned next=vector_loop(f,p,total,i,!escaped);
        if (next==total) next=forward_recurrence(f,p,total,i);
        if (next>total) { total=next; i=head; }
    }
    __syncwarp();
    total=__shfl_sync(warp,total,0);
    bool changed=total!=n;
    n=total;
    return changed;
}

// A private scalar whose entire lifetime is confined to one block need
// not make a round trip through a four-byte slot. Do this *after* SLP:
// early promotion would obscure adjacent members of a vector. Do not
// turn a clearing memory MOVSS into a partial write if bits 63:32 matter.
__device__ __noinline__ bool single_intervals(Function& f) {
    unsigned lane=lane_id(),cap=2*f.slot_cap();
    auto* owners=f.ws->busy;
    bool any=false;
    for (unsigned i=3+lane;i<f.n-2;i+=32)
        any|=f.p[i].op==IR_MOVSS_MX && f.p[i].r1==RBP;
    if (!__any_sync(warp,any)) return true;
    if (!f.analyze(false,0,false,0,true)) return false;
    for (unsigned i=lane;i<cap;i+=32) owners[i]=0;
    __syncwarp();
    bool escaped=false;
    for (unsigned i=3+lane;i<f.n-2;i+=32) {
        const IrOp& o=f.p[i];
        if (!(effect(o).use&gp(RBP))) continue;
        bool st=store(o.op) || sse_store(o.op), vec=o.op==IR_SIMD_MEM;
        if (st ? o.r1!=RBP || (store(o.op) && o.r2==RBP) :
            o.r2!=RBP || !(load(o.op) || sse_load(o.op) || (vec && !(o.aux>>16)) ||
                (o.op==IR_XMEM && !index_tag(o) && (uint8_t)o.aux!=IR_LEA && o.r1!=RBP))) {
            escaped=true;
            continue;
        }
        int d=(int32_t)o.imm;
        if (d>=0) continue;
        unsigned s=(-1-d)/4;
        if (!(d&3) && s<cap && (o.op==IR_MOVSS_MX || (o.op==IR_MOVSS_XM && !(f.live[i]&gp(o.r1+16))))) {
            unsigned owner=f.ws->block[i]+1;
            unsigned old=atomicCAS(owners+s,0u,owner);
            if (old && old!=owner) atomicExch(owners+s,~0u);
        } else {
            unsigned w=vec?16:o.op==IR_XMEM?8:mem_width(o.op);
            unsigned low=(0u-(unsigned)d)>w ? (0u-(unsigned)d-w)/4 : 0;
            for (unsigned j=low;j<=s && j<cap;++j) atomicExch(owners+j,~0u);
        }
    }
    if (__any_sync(warp,escaped)) return f.analyze(false);
    __syncwarp();
    bool changed=false;
    for (unsigned b=lane;b<f.blocks;b+=32) {
        unsigned begin=max(3u,(unsigned)f.ws->begin[b]);
        unsigned end=min(f.n-2,(unsigned)f.ws->begin[b+1]);
        for (unsigned i=begin;i<end;++i) {
            IrOp& st=f.p[i];
            if (st.op!=IR_MOVSS_MX || st.r1!=RBP) continue;
            if ((int32_t)st.imm>=0) continue;
            unsigned s=(-1-(int32_t)st.imm)/4;
            if (s>=cap || owners[s]!=b+1) continue;
            // A read before the first definition might observe the previous
            // trip around a self-loop. Keep its last writer in memory.
            bool carried=false;
            for (unsigned j=begin;j<i;++j) {
                const IrOp& get=f.p[j];
                if (get.op==IR_MOVSS_XM && get.r2==RBP && get.imm==st.imm) { carried=true; break; }
            }
            unsigned first=end,last=0,used=f.live[i];
            for (unsigned j=i+1;j<end;++j) {
                const IrOp& o=f.p[j];
                if (o.op==IR_MOVSS_MX && o.r1==RBP && o.imm==st.imm) break;
                if (o.op==IR_MOVSS_XM && o.r2==RBP && o.imm==st.imm) {
                    first=min(first,j); last=j;
                }
            }
            if (!last || carried) continue;
            for (unsigned j=i+1;j<=last;++j) {
                Effect e=fp_effect(f.p[j]); used|=e.use|e.def;
            }
            unsigned free=0xff00u&~(used|(used>>16));
            if (!free) continue;
            uint8_t tmp=__ffs(free)-1;
            for (unsigned j=i;j<last;++j) f.live[j]|=gp(tmp);
            for (unsigned j=first;j<=last;++j) {
                IrOp& get=f.p[j];
                if (get.op==IR_MOVSS_XM && get.r2==RBP && get.imm==st.imm)
                    get={IR_MOVSS_RR,get.r1,tmp,get.flags,0,0};
            }
            st={IR_MOVSS_RR,tmp,st.r2,st.flags,0,0};
            changed=true;
        }
    }
    __syncwarp();
    if (__any_sync(warp,changed) && !scalar_copies(f)) return false;
    return f.analyze(false);
}
