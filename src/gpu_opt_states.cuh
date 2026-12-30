// Specialize a switch edge, not the shared dispatcher. Only RAX may be
// changed by the selector; the real table also clobbers RCX and EFLAGS.
// The full 64-bit table index must be proven, even after a 32-bit check.
__device__ unsigned state_case(const Function& f, const Mask* entry, unsigned at,
                               uint8_t reg, uint64_t value, bool low) {
    const IrOp* p=f.p;
    bool known=reg==RAX;
    for (unsigned step=0;step<8;++step) {
        at=f.skip(at);
        if (at>=f.n) break;
        const IrOp& o=p[at++];
        if (o.op==IR_JMP) { at=o.imm; continue; }
        if (o.r1!=RAX) break;
        if ((copy(o.op) || ext(o.op)) && o.r2==(known ? RAX : reg)) {
            if (!fold(o.op,value,0)) break;
            low&=o.op==IR_MOV_RR64;
            known=true;
            continue;
        }
        if (!known) break;
        if (o.op==IR_SUB_RI32 || o.op==IR_SUB_RI64 || o.op==IR_ADD_RI32 || o.op==IR_ADD_RI64) {
            low&=!writes32(o.op);
            fold(o.op,value,(uint64_t)(int64_t)(int32_t)o.imm);
            continue;
        }
        if (low || (o.op!=IR_CMP_RI32 && o.op!=IR_CMP_RI64) || o.imm>INT32_MAX || value>o.imm) break;
        unsigned guard=f.skip(at);
        if (guard>=f.n || p[guard].op!=IR_JCC || p[guard].r1!=CC_A) break;
        unsigned table=f.skip(guard+1);
        if (value>=f.n-table || p[table].op!=IR_CASE || p[table].aux) break;
        unsigned index=table+(unsigned)value;
        if (p[index].op!=IR_CASE || p[index].aux!=value) break;
        if (entry[f.ws->block[p[index].imm]]&(gp(RAX)|gp(RCX)|flags)) break;
        return index;
    }
    return f.n;
}

// A unique incoming table edge also proves a value, even without an
// assignment in the case body. Invert only a copy plus optional bias,
// stopping at side entries. The original register's high half is unknown.
__device__ bool case_input(const IrOp* p, unsigned at, uint8_t& reg, uint32_t& value) {
    value=p[at].aux;
    if (value>at) return false;
    at-=value;
    if (p[at].op!=IR_CASE || p[at].aux) return false;
    auto prev=[&]() -> uint8_t {
        while (at && !p[at].flags) if (p[--at].op!=IR_NOP) return p[at].op;
        return IR_NOP;
    };
    if (prev()!=IR_JCC || p[at].r1!=CC_A) return false;
    uint8_t k=prev();
    if ((k!=IR_CMP_RI32 && k!=IR_CMP_RI64) || p[at].r1!=RAX || value>p[at].imm) return false;
    k=prev();
    if (k==IR_SUB_RI32 || k==IR_SUB_RI64 || k==IR_ADD_RI32 || k==IR_ADD_RI64) {
        if (p[at].r1!=RAX) return false;
        uint32_t bias=p[at].imm;
        value+=k==IR_SUB_RI32 || k==IR_SUB_RI64 ? bias : 0u-bias;
        k=prev();
    }
    if (!copy(k) || p[at].r1!=RAX) return false;
    reg=p[at].r2;
    return !(gp(reg)&(stack|gp(RAX)|gp(RCX)));
}

// Fold only a single word test for a partial fact. compare_route can
// follow a chain that includes a later, full-width comparison.
__device__ unsigned word_route(const Function& f, unsigned at, uint32_t x) {
    const IrOp& op=f.p[at];
    if (op.op!=IR_CMP_RI32 && !(op.op==IR_TEST_RR32 && op.r1==op.r2)) return at;
    unsigned j=f.skip(at+1);
    if (j>=f.n || f.p[j].op!=IR_JCC || (f.live[j]&flags)) return at;
    uint32_t y=op.op==IR_TEST_RR32 ? 0 : (uint32_t)op.imm;
    const IrOp& branch=f.p[j];
    bool take;
    switch (branch.r1&~1) {
        case CC_B:  take=x<y; break;
        case CC_E:  take=x==y; break;
        case CC_BE: take=x<=y; break;
        case CC_L:  take=(int32_t)x<(int32_t)y; break;
        case CC_LE: take=(int32_t)x<=(int32_t)y; break;
        default: return at;
    }
    return take!=(branch.r1&1) ? branch.imm : j+1;
}

// Replay the latch on the proven edge only, retaining each unknown
// guard, its side exit, and all loads in order.
struct StatePath {
    uint16_t index[12];
    unsigned count;
    bool invert;

    __device__ unsigned route(const Function& f, const Mask* entry, unsigned at,
                              uint8_t reg, uint64_t value, bool low) {
        const IrOp* p=f.p;
        count=0; invert=false;
        for (unsigned step=0;step<20 && count<12;++step) {
            at=f.skip(at);
            if (at>=f.n) break;
            const IrOp& o=p[at];
            uint8_t k=o.op;
            if (k==IR_JMP) { at=o.imm; continue; }
            if (o.r1==RAX) {
                unsigned dest=state_case(f,entry,at,reg,value,low);
                if (dest!=f.n) return dest;
            }
            if (cmp(k) && o.r1==reg) {
                unsigned next=low ? word_route(f,at,value) : compare_route(f,at,at,reg,value,false);
                if (next!=at) { at=next; continue; }
            }
            if (k==IR_JCC) {
                unsigned dest=state_case(f,entry,o.imm,reg,value,low);
                if (dest!=f.n) {
                    index[count++]=at;
                    invert=true;
                    return dest;
                }
            } else if (!(copy(k) || ext(k) || rr(k) || ri(k) || load(k) || k==IR_XMEM ||
                         k==IR_LEA || k==IR_LEA_RIP_RELOC) || (effect(o).def&gp(reg))) break;
            index[count++]=at++;
        }
        return f.n;
    }

    // Find reaching literals across guards, stores and other unrelated
    // work. Only a unique predecessor can extend the proof; an assignment
    // is usable only if no intervening definition killed it on this edge.
    __device__ unsigned follow(const Function& f, const Mask* entry, const unsigned* pred,
                               unsigned b, unsigned jump) {
        const IrOp* p=f.p;
        const IrOp& edge=p[jump];
        if (edge.op!=IR_JMP && edge.op!=IR_JCC) return f.n;
        unsigned to=f.ws->block[edge.imm];
        if (edge.op==IR_JCC) {
            if (pred[to]!=UINT32_MAX) return f.n;
            unsigned fall=f.skip(jump+1);
            if (fall>=f.n || p[fall].op==IR_CASE) return f.n;
        }
        Mask possible=entry[to]&physical&~stack;
        unsigned i=jump, left=48;
        for (unsigned depth=0;depth<12 && possible;++depth) {
            while (i>f.ws->begin[b]) {
                const IrOp& o=p[--i];
                if (o.op==IR_NOP) continue;
                if (!left || o.op==IR_CALL_SYM || o.op==IR_CALL_R64) return f.n;
                --left;
                if (imm(o.op) && (possible&gp(o.r1))) {
                    uint64_t value=o.op==IR_MOV_RI32 ? (uint32_t)o.imm : o.imm;
                    unsigned dest=route(f,entry,edge.imm,o.r1,value,false);
                    if (dest!=f.n) return dest;
                }
                possible&=~effect(o).def;
            }
            if (!b || pred[b]-1>=f.blocks) break;
            unsigned from=pred[b]-1;
            i=f.ws->begin[from+1];
            if (p[i-1].op==IR_CASE) {
                uint8_t reg;
                uint32_t value;
                if (f.ws->block[p[i-1].imm]==b && case_input(p,i-1,reg,value) && (possible&gp(reg)))
                    return route(f,entry,edge.imm,reg,value,true);
                break;
            }
            b=from;
        }
        return f.n;
    }
};

// For a dynamic selector, shorten the fetch chain before the final image
// replicates it. Use the old cursor for a post-increment load, not the
// result of the increment. The store still precedes the load even when
// their addresses alias; neither access is widened, elided or speculated.
__device__ __noinline__ bool shorten_state_loads(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        Function block=f;
        block.n=min(f.n-2,(unsigned)f.ws->begin[b+1]);
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]);i<block.n;++i) {
            IrOp& a=f.p[i];
            if (!copy(a.op) && a.op!=IR_ADD_RI64 && a.op!=IR_SUB_RI64) continue;
            unsigned j=block.next(i);
            if (j==block.n) break;
            IrOp& put=f.p[j];
            if (copy(a.op)) {
                if (ext(put.op) && put.r1==a.r1 && put.r2==a.r1 && !(gp(a.r1)&stack)) {
                    a.op=put.op; put.op=IR_NOP; changed=true;
                }
                continue;
            }
            if (put.op!=IR_MOV_MR64 || put.r2!=a.r1 || put.r1==a.r1 || (gp(a.r1)&stack) ||
                (f.live[i]&flags)) continue;
            unsigned t=block.next(j);
            if (t==block.n) break;
            IrOp& get=f.p[t];
            if (!load(get.op) || get.r2!=a.r1 || (get.r1!=a.r1 && (f.live[t]&gp(a.r1)))) continue;
            Mask spare=caller&~(f.live[i]|gp(a.r1)|gp(put.r1));
            uint64_t delta=(uint64_t)(int64_t)(int32_t)a.imm;
            if (a.op==IR_SUB_RI64) delta=-delta;
            uint64_t disp=(uint64_t)(int64_t)(int32_t)get.imm+delta;
            if (!spare || !signed32(delta) || !signed32(disp)) continue;
            uint8_t next=__ffsll(spare)-1;
            a={IR_LEA,next,a.r1,a.flags,0,delta};
            put.r2=next; get.imm=disp;
            changed=true;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

constexpr unsigned discard_jump=1u<<16;

// Sparse switches often jump over all the arms to a closed test chain,
// then back to the last arm on a miss. Put both edges on fallthrough:
//   jmp T; A; D; T: cmp/je ...; jmp D  ->  cmp/je ...; D; A
// All three runs must end in unconditional transfers. Interior labels
// move with their instructions, including any direct entry to the final
// jump. Also place single-entry biased tables at their selector; leave
// shared dispatchers available for per-predecessor threading later.
__device__ __noinline__ bool order_dispatches(const Function& f, const unsigned* pred,
                                             const Mask* start, const Mask* plan, unsigned n) {
    unsigned* order=f.ws->busy;
    unsigned lane=lane_id(), limit=0;
    for (unsigned i=lane;i<n;i+=32) order[i]=i;
    // A descriptor above 16 bits is an edge rewrite, not a plain copy.
    auto original=[&](unsigned i) { return plan[i]<f.n ? f.p+plan[i] : nullptr; };
    auto is_jump=[&](unsigned i) { return original(i) && original(i)->op==IR_JMP; };
    auto target=[&](unsigned i) -> unsigned { return start[f.ws->block[original(i)->imm]]; };
    __syncwarp();
    bool changed=false;
    for (unsigned base=0;base+1<f.blocks;base+=32) {
        unsigned b=base+lane, jump=0, test=0, split=0, end=0;
        if (b+1<f.blocks && start[b+1]>start[b]) {
            jump=start[b+1]-1;
            if (is_jump(jump)) test=target(jump);
        }
        if (test>jump+1 && test+3<n && is_jump(test-1) && original(test)) {
            const IrOp& key=*original(test);
            unsigned t=test;
            if (key.op==IR_CMP_RI32 || key.op==IR_CMP_RI64) {
                while (t+1<n && t-test<24 && original(t) && original(t)->op==key.op &&
                       original(t)->r1==key.r1 && original(t+1) && original(t+1)->op==IR_JCC) t+=2;
                if (t-test>=4 && t<n && is_jump(t)) {
                    end=t+1;
                    unsigned miss=target(t);
                    split=miss>jump && miss<test && is_jump(miss-1) ? miss : test;
                }
            } else if ((key.op==IR_SUB_RI32 || key.op==IR_SUB_RI64 ||
                        key.op==IR_ADD_RI32 || key.op==IR_ADD_RI64) && key.r1==RAX &&
                       pred[f.ws->block[original(jump)->imm]]==b+1) {
                const IrOp* check=original(test+1);
                const IrOp* guard=original(test+2);
                if (check && (check->op==IR_CMP_RI32 || check->op==IR_CMP_RI64) && check->r1==RAX &&
                    guard && guard->op==IR_JCC && guard->r1==CC_A) {
                    t=test+3;
                    while (t<n && original(t) && original(t)->op==IR_CASE) {
                        if (original(t)->r1) { end=t+1; split=test; break; }
                        ++t;
                    }
                }
            }
        }
        // Reserve disjoint intervals in program order, including nested
        // switches. No lane writes a map entry another lane can own.
        if (!__any_sync(warp,end!=0)) continue;
        unsigned edge=max(limit,end);
        for (unsigned step=1;step<32;step*=2) {
            unsigned left=__shfl_up_sync(warp,edge,step);
            if (lane>=step) edge=max(edge,left);
        }
        unsigned prev=__shfl_up_sync(warp,edge,1);
        unsigned first=lane ? prev : limit;
        limit=__shfl_sync(warp,edge,31);
        unsigned claims=__ballot_sync(warp,end && jump>=first);
        changed|=claims!=0;
        for (;claims;claims&=claims-1) {
            int owner=__ffs(claims)-1;
            unsigned j=__shfl_sync(warp,jump,owner), d=__shfl_sync(warp,split,owner);
            unsigned t=__shfl_sync(warp,test,owner), e=__shfl_sync(warp,end,owner);
            for (unsigned i=j+lane;i<e;i+=32) {
                unsigned to=i==j ? j : i<d ? e-d+i : i<t ? j+1+(e-t)+(i-d) : j+1+(i-t);
                // Leave a NOP at the old jump entry so a side edge to it
                // reaches the identical path without any special remap.
                order[i]=to | ((i==j || (d!=t && i+1==e)) ? discard_jump : 0u);
            }
        }
    }
    __syncwarp();
    return changed;
}

__device__ __noinline__ bool optimize_states(Function& f) {
    const Mask* entry=entry_masks(f);
    Mask* start=f.ws->gen;
    Mask* plan=f.ws->propagate_mask;
    constexpr unsigned direct=1u<<16, flip=1u<<17;
    const unsigned* pred=predecessors(f);
    unsigned lane=lane_id(), total=0, used=0;
    for (unsigned i=lane;i<f.n-2;i+=32) used+=f.p[i].op!=IR_NOP;
    for (int d=16;d;d/=2) used+=__shfl_xor_sync(warp,used,d);
    // Admit whole traces in program order. A late expensive edge must not
    // discard earlier opportunities, nor consume the pinned epilogue.
    unsigned budget=min(min(768u,used/5),min(f.n-2-used,f.ws->max_blocks-f.blocks));
    bool found=false;
    // Compact into the holes left by coloring. A plan entry identifies
    // its original instruction; the input stays immutable until the whole
    // warp has checked capacity and resolved all old block destinations.
    for (unsigned base=0;base<f.blocks;base+=32) {
        unsigned b=base+lane, lo=0, end=0, size=0, dest=f.n;
        StatePath path;
        path.count=0; path.invert=false;
        bool conditional=false;
        if (b<f.blocks) {
            lo=f.ws->begin[b];
            end=min(f.n-2,(unsigned)f.ws->begin[b+1]);
            if (lo<end) {
                conditional=f.p[end-1].op==IR_JCC;
                dest=path.follow(f,entry,pred,b,end-1);
            }
            for (unsigned i=lo;i<end;++i) size+=f.p[i].op!=IR_NOP;
        }
        unsigned extra=dest==f.n || !path.count ? 0 : path.count+conditional;
        unsigned need=extra;
        for (unsigned step=1;step<32;step*=2) {
            unsigned left=__shfl_up_sync(warp,need,step);
            if (lane>=step) need+=left;
        }
        if (need>budget && extra) { dest=f.n; extra=0; }
        budget-=min(budget,__shfl_sync(warp,need,31));
        unsigned sum=size+extra;
        for (unsigned step=1;step<32;step*=2) {
            unsigned left=__shfl_up_sync(warp,sum,step);
            if (lane>=step) sum+=left;
        }
        unsigned out=total+sum-size-extra;
        total+=__shfl_sync(warp,sum,31);
        if (b>=f.blocks) continue;
        start[b]=out;
        for (unsigned i=lo;i<end;++i) if (f.p[i].op!=IR_NOP) plan[out++]=i;
        if (dest!=f.n) {
            found=true;
            if (conditional && !path.count) {
                plan[out-1]|=Mask(dest+1)<<32;  // retarget the taken arm only
                continue;
            }
            // Keep a conditional's original fallthrough out of the clone.
            if (conditional) plan[out-1]|=flip;
            else --out;
            for (unsigned t=0;t<path.count;++t)
                plan[out++]=path.index[t] | ((path.invert && t+1==path.count) ? flip : 0);
            plan[out]=dest|direct;
        }
    }
    bool threaded=__any_sync(warp,found);
    __syncwarp();
    // The order map borrows busy[], whose private slot widths are still
    // consumed by frame_candidate. The second CFG input bank is dead now.
    auto* widths=reinterpret_cast<unsigned*>(f.ws->in[1]);
    for (unsigned i=lane;i<f.slot_cap();i+=32) widths[i]=f.ws->busy[i];
    __syncwarp();
    bool moved=order_dispatches(f,pred,start,plan,total);
    auto restore=[&]() {
        __syncwarp();
        for (unsigned i=lane;i<f.slot_cap();i+=32) f.ws->busy[i]=widths[i];
        __syncwarp();
    };
    // Only unthreaded plans have no clones that could observe these edits.
    bool shortened=!threaded && shorten_state_loads(f);
    if (!threaded && !moved) { restore(); return shortened; }
    const unsigned* order=f.ws->busy;
    // Every new edge names an existing block head (including the old
    // fallthrough of an inverted guard). Keep the epilogue at n-2,n-1.
    for (unsigned i=lane;i<total;i+=32) {
        Mask desc=plan[i];
        unsigned source=desc&65535;
        IrOp o=f.p[source];
        if (desc>>32) o.imm=f.p[(desc>>32)-1].imm;
        if (desc&direct) o={IR_JMP,0,0,0,0,o.imm};
        if (desc&flip) { o.r1^=1; o.imm=source+1; }
        if (branch(o.op) && o.imm<f.n-2) {
            unsigned to=start[f.ws->block[o.imm]];
            o.imm=to==total ? f.n-2 : (order[to]&~discard_jump);
        }
        // Liveness is rebuilt immediately after publication. Borrow its
        // storage and the consumed plan word for the two halves of IrOp.
        memcpy(plan+i,&o,sizeof(Mask));
        f.live[i]=o.imm;
    }
    __syncwarp();
    for (unsigned i=lane;i<f.n-2;i+=32) {
        IrOp o{};
        unsigned slot=i<total ? order[i] : i;
        if (i<total && !(slot&discard_jump)) {
            memcpy(&o,plan+i,sizeof(Mask));
            o.imm=f.live[i];
        }
        f.p[slot&~discard_jump]=o;
    }
    restore();
    return true;
}
