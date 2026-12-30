// A contiguous copy can end with a conditional field. Split the paths at
// the first load only when the predicate is independent of the transfers.
// A short input follows the original narrow path: never speculatively load
// the last byte, even when the destination has room for the entire word.
__device__ bool conditional_copy(Function& f,unsigned lo,unsigned stop,unsigned i,
                                 unsigned count,const unsigned* at) {
    if (count!=3 || stop==f.n || f.p[stop-1].op!=IR_JCC || f.p[stop].flags) return false;
    unsigned first=i;
    while (first>lo && f.p[first-1].op==IR_NOP) --first;
    if (first==lo) return false;
    IrOp rd=f.p[--first];
    bool indexed=rd.op==IR_XMEM && (uint8_t)rd.aux==IR_MOVZX_RM8;
    if ((!indexed && rd.op!=IR_MOVZX_RM8) || (effect(rd).use&(stack|gp(rd.r1)))) return false;
    IrOp wr=f.p[i];
    if (wr.r2!=rd.r1) return false;
    unsigned j=i;
    for (unsigned t=1;t<count;++t) {
        unsigned k=f.next(j);
        if (k>=at[t] || f.next(k)!=at[t]) return false;
        const IrOp& r=f.p[k];
        if (r.op!=rd.op || r.r1!=rd.r1 || r.r2!=rd.r2 || (indexed && r.aux!=rd.aux) ||
            r.imm!=rd.imm+t || f.p[at[t]].r2!=rd.r1) return false;
        j=at[t];
    }
    unsigned cond=f.next(j);
    if (cond>=stop-1 || f.next(cond)!=stop-1) return false;
    IrOp check=f.p[cond],edge=f.p[stop-1];
    if (!cmp(check.op) || (effect(check).use&gp(rd.r1)) || (f.live[stop-1]&(gp(rd.r1)|flags))) return false;
    unsigned tail=f.next(stop-1);
    if (tail>=f.n) return false;
    IrOp orig=rd;
    if (ext(f.p[tail].op)) {
        // Two copies of the same extended index, no intervening write to
        // its source. The second copy and its destination both die here.
        unsigned before=first;
        while (before>lo && f.p[before-1].op==IR_NOP) --before;
        if (before==lo) return false;
        IrOp a=f.p[before-1],b=f.p[tail];
        if (a.op!=b.op || a.r2!=b.r2 || a.r1==a.r2 || rd.r1==b.r2 ||
            b.r1!=rd.r1 || !(effect(rd).use&gp(a.r1))) return false;
        if (orig.r2==a.r1) orig.r2=b.r1;
        if (indexed && index_tag(orig)==a.r1+1u) orig.aux=(orig.aux&~0x1f00u)|((b.r1+1u)<<8);
        tail=f.next(tail);
        if (tail>=f.n) return false;
    }
    IrOp last=f.p[tail];
    if (last.op!=rd.op || last.r1!=rd.r1 || last.r2!=orig.r2 || (indexed && last.aux!=orig.aux) ||
        last.imm!=rd.imm+count) return false;
    unsigned put=f.next(tail);
    if (put>=f.n || put-first<10 || f.p[put].op!=wr.op || f.p[put].r1!=RBP ||
        f.p[put].r2!=rd.r1 || f.p[put].imm!=wr.imm+count ||
        (f.live[put]&(gp(rd.r1)|flags)) || edge.imm!=put+1) return false;
    if (indexed) rd.aux=(rd.aux&~255u)|IR_MOV_RM32; else rd.op=IR_MOV_RM32;
    wr.op=IR_MOV_MR32;
    // This interval has no other entry. Keep the leading target bit until
    // the warp has finished claiming its disjoint intervals.
    IrOp slow=f.p[first];
    check.flags=slow.flags; slow.flags=rd.flags=0;
    edge.imm=first+5;
    for (unsigned k=first;k<=put;++k) f.p[k].op=IR_NOP;
    f.p[first]=check; f.p[first+1]=edge; f.p[first+2]=rd; f.p[first+3]=wr;
    f.p[first+4]={IR_JMP,0,0,0,0,put+1};
    for (unsigned t=0;t<count;++t) {
        IrOp r=slow,w=wr; r.imm+=t; w.imm+=t; w.op=IR_MOV_MR8;
        f.p[first+5+2*t]=r; f.p[first+6+2*t]=w;
    }
    return true;
}

// Coalesce adjacent load/store pairs out of one unescaped frame cell. The
// loads themselves prove the exact extent: even on the short path we never
// read padding or store past the end. f.n stops at the next target or the
// end of the single fallthrough block following stop.
__device__ unsigned unpack_fields(Function& f,unsigned lo,unsigned stop,unsigned i) {
    IrOp rd=f.p[i];
    unsigned put=f.next(i);
    if (put>=stop) return i;
    IrOp wr=f.p[put];
    bool sib=wr.op==IR_XMEM;
    if (!store(sib ? (uint8_t)wr.aux : wr.op)) return i;
    uint8_t base=sib ? wr.r2 : wr.r1;
    unsigned tag=sib ? index_tag(wr) : 0, mode=sib ? wr.aux&~255u : 0;
    Mask address=gp(base)|(tag ? gp(tag-1) : 0);
    if (address&stack) return i;

    unsigned room=8-(rd.imm&7), bytes=0, fields=0, best=0, last=i;
    unsigned cond=0, prefix=0;
    Mask temps=0;
    for (unsigned at=i;at<f.n;) {
        const IrOp& r=f.p[at];
        if (!load(r.op) || r.r2!=RBP || (gp(r.r1)&(stack|address)) ||
            (int32_t)r.imm!=(int64_t)(int32_t)rd.imm+bytes) break;
        unsigned width=mem_width(r.op);
        if (bytes+width>room || (int64_t)(int32_t)wr.imm+bytes+width-1>0x7fffffff) break;
        if (at!=i) put=f.next(at);
        if (put>=f.n) break;
        const IrOp& w=f.p[put];
        uint8_t k=sib ? (uint8_t)w.aux : w.op;
        if (!store(k) || mem_width(k)!=width || (int32_t)w.imm!=(int64_t)(int32_t)wr.imm+bytes ||
            (sib ? w.op!=IR_XMEM || w.r1!=r.r1 || w.r2!=base || (w.aux&~255u)!=mode :
                   w.r1!=base || w.r2!=r.r1)) break;
        bytes+=width;
        ++fields;
        temps|=gp(r.r1);
        if (cond) {
            // One guarded field, with only NOPs up to the join. Split only
            // when it completes a word, not when it adds a separate store.
            if (!(bytes&(bytes-1)) && !(temps&f.live[put]) && f.next(put)==f.n &&
                put+1-i>=5+2*__popc(prefix)) { best=bytes; last=put; }
            break;
        }
        if (fields>__popc(bytes) && !(temps&f.live[put])) { best=bytes; last=put; }
        if (bytes==room) break;
        at=f.next(put);
        if (at>=stop) break;
        if (!cmp(f.p[at].op)) continue;
        if (fields<2 || stop==f.n || f.next(at)!=stop-1 || f.p[stop-1].op!=IR_JCC ||
            f.p[stop-1].imm!=f.n || (temps&(effect(f.p[at]).use|f.live[stop-1]))) break;
        cond=at; prefix=bytes;
        at=f.next(stop-1);
        if (at==f.n) break;
        const IrOp& b=f.p[at];
        if (ext(b.op) || b.op==IR_MOV_RR32) {
            // A repeated promotion may choose another physical register.
            // Neither the source nor the other SIB component may change.
            unsigned j=i;
            while (j>lo && f.p[j-1].op==IR_NOP) --j;
            if (j==lo) break;
            const IrOp& a=f.p[j-1];
            if (a.op!=b.op || a.r2!=b.r2 || a.r1==a.r2 || !(address&gp(a.r1)) ||
                (gp(b.r2)&(stack|temps)) || (gp(b.r1)&(stack|(address&~gp(a.r1))))) break;
            if (base==a.r1) base=b.r1;
            if (tag==a.r1+1u) mode=(mode&~0x1f00u)|((b.r1+1u)<<8);
            address|=gp(b.r1);
            temps|=gp(b.r1);
            at=f.next(at);
        }
    }
    if (!best) return i;
    unsigned out=i;
    auto transfer=[&](unsigned n) {
        for (unsigned offset=0;offset<n;) {
            unsigned size=1u<<(31-__clz(n-offset));
            uint8_t get=size==8 ? IR_MOV_RM64 : size==4 ? IR_MOV_RM32 : size==2 ? IR_MOVZX_RM16 : IR_MOVZX_RM8;
            uint8_t set=size==8 ? IR_MOV_MR64 : size==4 ? IR_MOV_MR32 : size==2 ? IR_MOV_MR16 : IR_MOV_MR8;
            IrOp r=rd,w=wr;
            r.op=get; r.flags=out==i ? rd.flags : 0; r.imm+=offset;
            if (sib) w.aux=(w.aux&~255u)|set; else w.op=set;
            w.imm=(uint64_t)((int64_t)(int32_t)wr.imm+offset);
            f.p[out++]=r; f.p[out++]=w;
            offset+=size;
        }
    };
    if (last>=stop) {
        // All transfers preserve flags. Both paths still see the same CMP
        // inputs and outputs, and use the original extended address.
        IrOp check=f.p[cond],edge=f.p[stop-1];
        check.flags=rd.flags; edge.imm=i+5;
        f.p[out++]=check; f.p[out++]=edge;
        transfer(best);
        f.p[out++]={IR_JMP,0,0,0,0,f.n};
        transfer(prefix);
    } else transfer(best);
    while (out<=last) f.p[out++].op=IR_NOP;
    return last;
}

// Collect a complete little-endian initializer before considering promotion.
// The stores must be contiguous in both address and execution order.
__device__ bool field_literal(Function& f,unsigned i,unsigned stop) {
    IrOp& a=f.p[i];
    unsigned bytes=0,value=0,j=i;
    for (;;) {
        const IrOp& o=f.p[j];
        if (o.op!=IR_XMEM || o.r2!=RBP || (o.aux!=XM_STORE8 && o.aux!=XM_STORE16) ||
            (uint32_t)o.imm!=(uint32_t)a.imm+bytes) return false;
        unsigned width=o.aux==XM_STORE8 ? 1 : 2;
        value|=((o.imm>>32)&(width==1 ? 255u : 65535u))<<(8*bytes);
        bytes+=width;
        if (bytes>=4) break;
        j=f.next(j);
        if (j>=stop) return false;
    }
    if (bytes!=4) return false;
    a.aux=XM_STORE32; a.imm=((uint64_t)value<<32)|(uint32_t)a.imm;
    while (j>i) f.p[j--].op=IR_NOP;
    return true;
}

// Four zero-extended bytes scaled by signed word constants and summed
// modulo 2^32. Match a closed reduction in any field order; no reassociation
// of live intermediate results, flags or external memory accesses. PMADDWD
// cannot hit its signed overflow case with a byte on one side.
__device__ __noinline__ unsigned field_dot(Function& f,unsigned i,uint8_t home) {
    unsigned j=i,seen=0,scales=0;
    uint8_t acc=RSP;
    Mask defs=0;
    uint64_t weights=0;
    for (unsigned t=0;t<4;++t) {
        if (j>=f.n) return i;
        IrOp a=f.p[j];
        if (a.op!=IR_MOVZX_RM8 || a.r2!=first_var || a.r1==acc) return i;
        unsigned pos=a.imm&3;
        if (seen&(1u<<pos)) return i;
        seen|=1u<<pos;
        defs|=gp(a.r1);
        j=f.next(j);
        if (j>=f.n) return i;
        IrOp m=f.p[j];
        int scale=1;
        uint8_t term=a.r1;
        if (m.op==IR_IMUL_RRI64 || (m.op==IR_XMEM && (uint8_t)m.aux==IR_LEA &&
            !m.imm && index_tag(m)==a.r1+1u)) {
            if (m.r2!=a.r1 || m.r1==acc || (gp(m.r1)&stack)) return i;
            scale=m.op==IR_IMUL_RRI64 ? (int32_t)m.imm : 1+(1<<((m.aux>>13)&3));
            if (scale!=(int16_t)scale) return i;
            term=m.r1; defs|=gp(term); ++scales;
            j=f.next(j);
        }
        weights|=(uint64_t)(uint16_t)scale<<(16*pos);
        if (!t) { acc=term; continue; }
        if (j>=f.n) return i;
        IrOp sum=f.p[j];
        if (sum.op!=IR_ADD_RR32 || (gp(sum.r1)|gp(sum.r2))!=(gp(acc)|gp(term))) return i;
        acc=sum.r1;
        if (t!=3) j=f.next(j);
    }
    // Nine packed instructions replace at least nine scalar operations
    // plus the shifts and extensions needed to extract the upper bytes.
    if (scales<2 || (f.live[j]&(flags|(defs&~gp(acc))))) return i;
    IrOp* p=f.p+i;
    p[0]={IR_MOVD_XR,XMM0,home,p[0].flags,0,0};
    p[1]={IR_PXOR_XX,XMM1,XMM1,0,0,0};
    p[2]={IR_PUNPCKLBW,XMM0,XMM1,0,0,0};
    p[3]={IR_MOV_RI64,acc,0,0,0,weights};
    p[4]={IR_MOVQ_XR,XMM1,acc,0,0,0};
    p[5]={IR_PMADDWD,XMM0,XMM1,0,0,0};
    p[6]={IR_PSHUFD,XMM1,XMM0,0,0,0x55};
    p[7]={IR_PADDD,XMM0,XMM1,0,0,0};
    p[8]={IR_MOVD_RX,acc,XMM0,0,0,0};
    for (unsigned t=i+9;t<=j;++t) f.p[t].op=IR_NOP;
    return j;
}

__device__ inline unsigned field_extra(const IrOp& o) {
    if (!load(o.op) || o.r2!=first_var || !(o.imm&3)) return 0;
    // A logical shift alone zero extends a field ending at the top bit.
    return ((o.op==IR_MOVZX_RM8 || o.op==IR_MOVZX_RM16) && (o.imm&3)+mem_width(o.op)==4) ? 1 : 2;
}

// Project one private word into the ordinary CFG solver. Keep the original
// displacement and immediate so even a failed analysis can be undone in place.
// Only the projected loads and stores use first_var after physical coloring.
__device__ __noinline__ void color_fields(Function& f,int disp,bool simd,unsigned score) {
    const Mask word=gp(first_var);
    unsigned lane=lane_id();
    for (unsigned i=lane+3;i<f.n-2;i+=32) {
        IrOp& o=f.p[i];
        if ((uint32_t)o.imm-(uint32_t)disp>=4) continue;
        if (load(o.op) && o.r2==RBP) o.r2=first_var;
        else if (o.op==IR_MOV_MR32 && o.r1==RBP) { o.op=IR_MOV_RR32; o.r1=first_var; }
        else if (o.op==IR_XMEM && o.r2==RBP && o.aux==XM_STORE32) { o.op=IR_MOV_RI32; o.r1=first_var; }
    }
    __syncwarp();
    bool ok=f.analyze();
    Mask blocked=0,used=0;
    if (ok) {
        ok=!(f.live[0]&word);
        for (unsigned b=lane;b<f.blocks;b+=32) {
            unsigned lo=max(3u,(unsigned)f.ws->begin[b]);
            unsigned end=min(f.n-2,(unsigned)f.ws->begin[b+1]);
            unsigned size=0;
            for (unsigned i=lo;i<end;++i) {
                const IrOp& o=f.p[i];
                if (o.op==IR_NOP) continue;
                Mask live=f.live[i],defs=effect(o).def;
                used|=defs;
                if (defs&word) {
                    blocked|=live;
                    // Zero immediates emit XOR, unlike a literal store.
                    if (o.op==IR_MOV_RI32 && !(o.imm>>32) && (live&flags)) ok=false;
                }
                // A full reload into the home itself is an identity. All
                // definitions of the home zero the upper half.
                if ((live&word) && !(o.op==IR_MOV_RM32 && o.r2==first_var)) blocked|=defs;
                unsigned extra=field_extra(o);
                if (extra && (live&flags)) ok=false;
                size+=1+extra;
            }
            if (lo+size>end && size) ok=false;
        }
    }
    Mask free=allocatable&~warp_union(blocked);
    Mask cheap=free&(caller|warp_union(used));
    if (!__all_sync(warp,ok) || !free || (!cheap && score<16)) {
        for (unsigned i=lane+3;i<f.n-2;i+=32) {
            IrOp& o=f.p[i];
            if (load(o.op) && o.r2==first_var) o.r2=RBP;
            else if (o.op==IR_MOV_RR32 && o.r1==first_var) { o.op=IR_MOV_MR32; o.r1=RBP; }
            else if (o.op==IR_MOV_RI32 && o.r1==first_var) { o.op=IR_XMEM; o.r1=0; }
        }
        __syncwarp();
        return;
    }
    uint8_t home=__ffsll(cheap ? cheap : free)-1;
    for (unsigned b=lane;b<f.blocks;b+=32) {
        unsigned lo=max(3u,(unsigned)f.ws->begin[b]);
        Function part=f;
        part.n=min(f.n-2,(unsigned)f.ws->begin[b+1]);
        bool expand=false;
        for (unsigned i=lo;i<part.n;++i) {
            IrOp& o=f.p[i];
            if (o.op==IR_MOV_RR32 && o.r1==first_var) {
                o={IR_MOV_RR32,home,o.r2,o.flags,0,0};
            } else if (o.op==IR_MOV_RI32 && o.r1==first_var) {
                o={IR_MOV_RI32,home,0,o.flags,0,o.imm>>32};
            } else if (load(o.op) && o.r2==first_var) {
                if (simd && o.op==IR_MOVZX_RM8) {
                    unsigned last=field_dot(part,i,home);
                    if (last!=i) { i=last; continue; }
                }
                unsigned extra=field_extra(o);
                unsigned j=part.next(i);
                if (j<part.n) {
                    IrOp& m=f.p[j];
                    // Restoring the high field to its original bit position
                    // is just a mask. Do not replace observable shift flags.
                    if (extra==1 && m.op==IR_SHL_I32 && m.r1==o.r1 &&
                        m.r2==8*(o.imm&3) && !(f.live[j]&flags)) {
                        o={IR_MOV_RR32,o.r1,home,o.flags,0,0};
                        m={IR_AND_RI32,m.r1,0,0,0,0xffffffffu<<m.r2};
                        continue;
                    }
                    bool sib=m.op==IR_XMEM;
                    uint8_t k=sib ? (uint8_t)m.aux : m.op;
                    if (store(k) && mem_width(k)<=mem_width(o.op) &&
                        (sib ? m.r1==o.r1 && m.r2!=o.r1 && index_tag(m)!=o.r1+1u :
                               m.r2==o.r1 && m.r1!=o.r1) && !(f.live[j]&gp(o.r1))) {
                        // A truncating store needs neither extension nor a
                        // temporary at all if the field starts at bit zero.
                        if (!extra) {
                            if (sib) m.r1=home; else m.r2=home;
                            o.op=IR_NOP;
                            continue;
                        }
                        extra=1;
                    }
                }
                if (extra) { o.aux=extra; expand=true; }
                else if (o.r1==home && o.op==IR_MOV_RM32) o.op=IR_NOP;
                else o={reload_op(o.op),o.r1,home,o.flags,0,0};
            }
        }
        if (!expand) continue;
        // Preserve the sole entry and all instruction order. Compact then
        // expand backwards, using only holes inside this basic block.
        uint8_t target=f.p[lo].flags;
        unsigned count=lo,out=lo;
        for (unsigned i=lo;i<part.n;++i) if (f.p[i].op!=IR_NOP) {
            const IrOp& a=f.p[i];
            out+=1+(load(a.op) && a.r2==first_var ? a.aux : 0);
            f.p[count++]=f.p[i];
        }
        for (unsigned i=out;i<part.n;++i) f.p[i].op=IR_NOP;
        while (count>lo) {
            IrOp o=f.p[--count]; o.flags=0;
            if (load(o.op) && o.r2==first_var) {
                unsigned extra=o.aux;
                if (extra==2) f.p[--out]={reload_op(o.op),o.r1,o.r1,0,0,0};
                f.p[--out]={IR_SHR_I32,o.r1,(uint8_t)(8*(o.imm&3)),0,0,0};
                o={IR_MOV_RR32,o.r1,home,0,0,0};
            }
            f.p[--out]=o;
        }
        f.p[lo].flags=target;
    }
    __syncwarp();
}

// Escape bits come from the complete frame scan in pack_fields. Recheck
// the actual widths *after* packing: admit only whole definitions and
// contained scalar reads. A crossing access disqualifies both cells.
__device__ __noinline__ bool promote_fields(Function& f,unsigned* map) {
    unsigned cap=f.slot_cap(),lane=lane_id();
    bool unsafe=false,xmm_busy=f.has_fp || f.fp_result;
    for (unsigned i=lane+3;i<f.n-2;i+=32) {
        const IrOp& o=f.p[i];
        Effect e=effect(o);
        xmm_busy|=(o.op>=IR_MOVDQU_XM && o.op<=IR_PADDQ) || o.op==IR_SIMD_RR || o.op==IR_SIMD_MEM;
        if (((e.use|e.def)&gp(RSP)) && o.op!=IR_CALL_SYM &&
            !((o.op==IR_PUSH || o.op==IR_POP || o.op==IR_CALL_R64) && !(gp(o.r1)&stack))) unsafe=true;
        int d=(int32_t)o.imm;
        if (!(e.use&gp(RBP)) || d>=0 || o.op==IR_LEA) continue;
        unsigned s=(-1-d)/8,pos=d&7;
        bool literal=o.op==IR_XMEM && o.aux==XM_STORE32 && !o.r1;
        unsigned width=o.op==IR_XMEM ? (literal ? 4 : 8) : mem_width(o.op);
        if (pos+width>8 && s && s-1<cap) atomicOr(map+s-1,2u);
        if (s>=cap) continue;
        if (!pos && (literal || o.op==IR_MOV_MR32)) {
            atomicOr(map+s,4u);
            atomicAdd(map+s,3u<<4);
        } else if (load(o.op) && pos+width<=4 && !(gp(o.r1)&stack)) {
            if (width<4) atomicOr(map+s,8u);
            // Favor whole and low-field uses over multi-instruction extracts.
            unsigned benefit=!pos ? 3 : pos+width==4 ? 2 : 1;
            atomicAdd(map+s,benefit<<4);
        } else atomicOr(map+s,2u);
    }
    if (__any_sync(warp,unsafe)) return false;
    bool integer_only=!__any_sync(warp,xmm_busy);
    __syncwarp();
    // Keep late recoloring bounded. Each winning word gets fresh liveness,
    // including any new GP home and any edges introduced by packing.
    bool analyzed=false;
    for (unsigned pass=0;pass<2;++pass) {
        unsigned best=0;
        for (unsigned s=lane;s<cap;s+=32) {
            unsigned cost=map[s];
            if ((cost&14)==12 && (cost>>4)>=9) best=max(best,((cost>>4)<<10)|(1023-s));
        }
        for (unsigned step=16;step;step/=2) best=max(best,__shfl_xor_sync(warp,best,step));
        if (!best) break;
        unsigned slot=1023-(best&1023);
        if (!lane) map[slot]=0;
        color_fields(f,-8*(int)(slot+1),integer_only,best>>10);
        analyzed=true;
    }
    // Even an unsuccessful projection used the caller's live masks.
    return analyzed;
}

// A dword assembled in memory from adjacent byte fields is expensive to
// forward to a whole-object read. Accumulate the fields in a dead GP and
// publish once. Keep every external load (including its width) in order.
// Only private, aligned words with a real whole-word access are candidates.
__device__ __noinline__ bool pack_fields(Function& f) {
    unsigned cap=f.slot_cap(),lane=lane_id();
    unsigned* map=f.ws->busy+cap;
    for (unsigned s=lane;s<cap;s+=32) map[s]=0;
    __syncwarp();
    bool unsafe=false,partial=false;
    for (unsigned i=3+lane;i<f.n-2;i+=32) {
        const IrOp& o=f.p[i];
        Effect e=effect(o);
        if (e.def&gp(RBP)) unsafe=true;
        if (!(e.use&gp(RBP))) continue;
        int d=(int32_t)o.imm;
        if (o.op==IR_LEA && o.r2==RBP) {
            if (d>=0) continue;
            if (!o.aux || d+(int64_t)o.aux>0) { unsafe=true; continue; }
            unsigned hi=min(cap,(unsigned)((-(int64_t)d+7)/8));
            for (unsigned s=(-(int64_t)d-o.aux)/8;s<hi;++s) atomicOr(map+s,2u);
        } else if ((store(o.op) || sse_store(o.op)) ? o.r1!=RBP || (store(o.op) && o.r2==RBP) :
                   (o.r2!=RBP || (!load(o.op) && !sse_load(o.op) &&
                    !(o.op==IR_XMEM && !index_tag(o) && o.r1!=RBP && (uint8_t)o.aux!=IR_LEA)))) {
            unsafe=true;
        } else if (d<0 && (-1-d)/8<cap) {
            if (!(d&7) && (o.op==IR_MOV_RM32 || o.op==IR_MOV_MR32)) atomicOr(map+(-1-d)/8,1u);
            partial|=o.op==IR_MOV_MR8 || (load(o.op) && mem_width(o.op)<8);
        }
    }
    if (__any_sync(warp,unsafe) || !__any_sync(warp,partial)) return false;
    __syncwarp();
    // Assign each region without a side entry to one lane. This also
    // gives the lane exclusive access to a guarded trailing field.
    for (unsigned b=lane;b<f.blocks;b+=32) f.ws->pass[b]=f.p[f.ws->begin[b]].flags;
    __syncwarp();
    bool changed=false;
    for (unsigned head=lane;head<f.blocks;head+=32) {
        if (head && !f.ws->pass[head]) continue;
        unsigned end=head+1;
        while (end<f.blocks && !f.ws->pass[end]) ++end;
        for (unsigned b=head;b<end;++b) {
            unsigned lo=max(3u,(unsigned)f.ws->begin[b]);
            unsigned stop=min(f.n-2,(unsigned)f.ws->begin[b+1]);
            Function trace=f;
            trace.n=b+1<end ? min(f.n-2,(unsigned)f.ws->begin[b+2]) : stop;
            for (unsigned i=lo;i<stop;++i) {
                IrOp first=f.p[i];
                int d=(int32_t)first.imm;
                if (d>=0 || (-1-d)/8>=cap) continue;
                if (first.op==IR_XMEM && !(d&7) && first.r2==RBP && !(map[(-1-d)/8]&2) &&
                    (first.aux==XM_STORE8 || first.aux==XM_STORE16)) {
                    changed|=field_literal(trace,i,stop);
                    continue;
                }
                if (load(first.op) && first.r2==RBP && mem_width(first.op)<8 && !(map[(-1-d)/8]&2)) {
                    unsigned last=unpack_fields(trace,lo,stop,i);
                    if (last==i) continue;
                    changed=true;
                    if (last>=stop) { b=end; break; }
                    i=last; lo=last+1;
                    continue;
                }
                if (first.op!=IR_MOV_MR8 || first.r1!=RBP || (d&7) || map[(-1-d)/8]!=1) continue;
                unsigned at[4],count=0;
                Mask free=caller;
                for (unsigned j=i;j<stop && j-i<112 && count<4;++j) {
                    const IrOp& o=f.p[j];
                    if (o.op==IR_NOP) continue;
                    Effect e=effect(o);
                    if (branch(o.op) || o.op==IR_CALL_SYM || o.op==IR_CALL_R64 || o.op==IR_ASM_BARRIER) break;
                    free&=~(e.use|e.def|f.live[j]);
                    if (o.op==IR_MOV_MR8 && o.r1==RBP && o.imm==first.imm+count) {
                        if ((f.live[j]&flags) || (count && (f.live[j]&gp(o.r2)))) break;
                        at[count++]=j;
                    } else if (e.use&gp(RBP)) {
                        // Only untouched bytes may still be read in this window.
                        int64_t off=(int32_t)o.imm;
                        if (off<d+4 && off+8>d && !(o.op==IR_MOVZX_RM8 && off>=d+(int)count)) break;
                    }
                }
                if (count<3) continue;
                if (b+1<end && conditional_copy(trace,lo,stop,i,count,at)) { changed=true; b=end; break; }
                if (!free) continue;
                uint8_t acc=__ffsll(free)-1;
                // Compact only the closed window, then expand backwards into
                // its own holes. There need not be space after the last store.
                unsigned last=at[count-1],cleared=0,total=0,field=0;
                for (unsigned j=i;j<=last;++j) {
                    const IrOp& o=f.p[j];
                    if (o.op==IR_NOP) continue;
                    if (j!=at[field]) { ++total; continue; }
                    unsigned a=j;
                    while (a>lo && f.p[a-1].op==IR_NOP) --a;
                    if (a>lo) {
                        const IrOp& prev=f.p[a-1];
                        if (prev.r1==o.r2 && (prev.op==IR_MOVZX_RM8 || prev.op==IR_MOVZX_RR8 ||
                            (prev.op==IR_XMEM && (uint8_t)prev.aux==IR_MOVZX_RM8))) cleared|=1u<<field;
                    }
                    total+=field ? 3-((cleared>>field)&1):1;
                    ++field;
                }
                total+=count==3?4:1;
                if (total>last+1-i) continue;
                unsigned out=i;
                field=0;
                for (unsigned j=i;j<=last;++j) {
                    if (f.p[j].op==IR_NOP) continue;
                    if (j==at[field]) at[field++]=out;
                    f.p[out++]=f.p[j];
                }
                for (unsigned j=out;j<=last;++j) f.p[j].op=IR_NOP;
                unsigned j=i+total;
                uint8_t high=f.p[out-1].r2;
                f.p[--j]={IR_MOV_MR32,RBP,acc,0,0,first.imm};
                if (count==3) {
                    f.p[--j]={IR_OR_RR32,acc,high,0,0,0};
                    f.p[--j]={IR_SHL_I32,high,24,0,0,0};
                    f.p[--j]={IR_MOVZX_RM8,high,RBP,0,0,first.imm+3};
                }
                while (out>i) {
                    IrOp o=f.p[--out];
                    if (out!=at[field-1]) { f.p[--j]=o; continue; }
                    unsigned t=--field;
                    uint8_t v=o.r2;
                    if (!t) f.p[--j]={(uint8_t)(cleared&1?IR_MOV_RR32:IR_MOVZX_RR8),acc,v,0,0,0};
                    else {
                        f.p[--j]={IR_OR_RR32,acc,v,0,0,0};
                        f.p[--j]={IR_SHL_I32,v,(uint8_t)(8*t),0,0,0};
                        if (!(cleared&(1u<<t))) f.p[--j]={IR_MOVZX_RR8,v,v,0,0,0};
                    }
                }
                i=last;
                lo=last+1;
                changed=true;
            }
        }
    }
    __syncwarp();
    bool packed=__any_sync(warp,changed);
    return promote_fields(f,map) || packed;
}

// Late scalar selection for packed fields. Work on physical registers after
// memory operands have been selected. No access is widened, moved or removed.

__device__ inline bool small_transfer(uint8_t k) {
    return k==IR_MOV_MR8 || k==IR_MOV_MR16 || k==XM_STORE8 || k==XM_STORE16 ||
           k==IR_MOVZX_RM8 || k==IR_MOVSX_RM8 || k==IR_MOVZX_RM16 || k==IR_MOVSX_RM16;
}

// Pull a single-use 64-bit sum into the base + index + displacement of
// a field access. In particular, never move an offset across an extension
// or treat a wrapping 32-bit index update as pointer arithmetic.
__device__ bool field_address(Function& f, unsigned lo, unsigned i) {
    IrOp& m=f.p[i];
    bool sib=m.op==IR_XMEM;
    uint8_t k=sib ? (uint8_t)m.aux : m.op;
    bool literal=k==XM_STORE8 || k==XM_STORE16;
    bool reversed=!sib && store(k);
    uint8_t base=reversed ? m.r1 : m.r2, data=reversed ? m.r2 : m.r1;
    unsigned tag=sib ? index_tag(m) : 0;
    if ((stack&gp(base)) || (!literal && (stack&gp(data))) ||
        (tag && (tag==base+1u || (gp(tag-1)&stack)))) return false;
    if ((!load(k) || data!=base) && (f.live[i]&gp(base))) return false;
    if (store(k) && data==base) return false;

    unsigned mode=sib ? m.aux&~255u : 0;
    int64_t d=(int32_t)m.imm;
    Mask written=0;
    bool folded=false;
    for (unsigned j=i;j>lo && i-j<64;) {
        IrOp& a=f.p[--j];
        if (a.op==IR_NOP) continue;
        if (a.op==IR_CALL_SYM || a.op==IR_CALL_R64 || a.op==IR_ASM_BARRIER) break;
        Effect e=effect(a);
        if (e.def&gp(base)) {
            if (a.r1!=base || (f.live[j]&flags)) break;
            if (a.op==IR_ADD_RI64 || a.op==IR_SUB_RI64) {
                int64_t off=(int32_t)a.imm;
                int64_t sum=d+(a.op==IR_ADD_RI64 ? off : -off);
                if (!signed32(sum)) break;
                d=sum;
            } else if (a.op==IR_ADD_RR64 && !mode && a.r2!=base &&
                       !(gp(a.r2)&(stack|written))) {
                mode=(a.r2+1u)<<8;
            } else break;
            a.op=IR_NOP;
            folded=true;
        } else if (e.use&gp(base)) break;
        written|=e.def;
    }
    if (!folded) return false;
    uint64_t disp=literal ? (m.imm&0xffffffff00000000ull)|(uint32_t)d : (uint64_t)d;
    if (mode) m={IR_XMEM,data,base,m.flags,mode|k,disp};
    else m.imm=disp;
    return true;
}

// Use one otherwise untouched caller-saved register to share an extended
// index across field accesses, even if the first load overwrites its own
// address. Recompute the local suffix after folding: a SIB source can now
// live longer, but the live-out of the block is unchanged.
__device__ bool share_field_index(Function& f, unsigned lo, unsigned end) {
    Mask live=f.live[end-1], spare=caller&~live;
    for (unsigned i=end;i>lo;) {
        Effect e=effect(f.p[--i]);
        f.live[i]=live;
        live=e.use|(live&~e.def);
        spare&=~(e.use|e.def);
    }
    if (!spare) return false;
    uint8_t temp=__ffsll(spare)-1;
    auto redirect=[&](IrOp& m, uint8_t old) {
        if (m.r2==old) m.r2=temp;
        else m.aux=(m.aux&~0x1f00u)|((temp+1u)<<8);
    };
    unsigned seed=end, access=end;
    bool changed=false;
    for (unsigned i=lo;i<end;++i) {
        IrOp& a=f.p[i];
        if (a.op==IR_NOP) continue;
        if (seed<end && (effect(a).def&gp(f.p[seed].r2))) seed=end;
        if ((!ext(a.op) && a.op!=IR_MOV_RR32) || a.r1==a.r2 ||
            ((gp(a.r1)|gp(a.r2))&stack)) continue;
        unsigned j=i+1;
        for (;j<end && j-i<48;++j) {
            Effect e=effect(f.p[j]);
            if (((e.use|e.def)&gp(a.r1)) || (e.def&gp(a.r2))) break;
        }
        if (j>=end || j-i>=48) continue;
        IrOp& m=f.p[j];
        uint8_t k=m.aux;
        if (m.op!=IR_XMEM || !small_transfer(k) || !index_tag(m) ||
            ((m.r2==a.r1)==(index_tag(m)==a.r1+1u)) ||
            ((gp(m.r2)|gp(index_tag(m)-1))&stack) || (store(k) && m.r1==a.r1) ||
            ((f.live[j]&gp(a.r1)) && !(effect(m).def&gp(a.r1)))) continue;
        if (seed<end && f.p[seed].op==a.op && f.p[seed].r2==a.r2) {
            IrOp& first=f.p[seed];
            if (first.r1!=temp) {
                redirect(f.p[access],first.r1);
                first.r1=temp;
            }
            redirect(m,a.r1);
            a.op=IR_NOP;
            changed=true;
        } else {
            seed=i;
            access=j;
        }
        if (effect(m).def&gp(a.r2)) seed=end;
        i=j;
    }
    return changed;
}

// Common character-class tests recompute the same promoted key on the
// second arm. Require a complete definition from an untouched register;
// compare and Jcc are the only instructions between the two chains.
__device__ bool share_keys(Function& f,unsigned lo) {
    bool changed=false;
    for (unsigned i=lo;i<f.n;++i) {
        IrOp a=f.p[i];
        if (!ext(a.op) || a.r1==a.r2 || ((gp(a.r1)|gp(a.r2))&stack)) continue;
        unsigned j=f.next(i);
        if (j>=f.n || f.p[j].r1!=a.r1 || !ri(f.p[j].op) || cmp(f.p[j].op)) continue;
        unsigned c=f.next(j), cut=c;
        if (c<f.n && ext(f.p[c].op) && f.p[c].r1==a.r1 && f.p[c].r2==a.r1) c=f.next(c);
        if (c>=f.n || f.p[c].op!=IR_CMP_RI32 || f.p[c].r1!=a.r1) continue;
        unsigned edge=f.next(c);
        if (edge>=f.n || f.p[edge].op!=IR_JCC) continue;
        unsigned b=f.next(edge);
        if (b>=f.n || f.p[b].op!=a.op || f.p[b].r1!=a.r1 || f.p[b].r2!=a.r2) continue;
        unsigned op=f.next(b);
        if (op>=f.n || f.p[op].op!=f.p[j].op || f.p[op].r1!=a.r1 || f.p[op].imm!=f.p[j].imm) continue;
        unsigned end=f.next(op);
        if (cut!=c) {
            if (end>=f.n || f.p[end].op!=f.p[cut].op || f.p[end].r1!=a.r1 || f.p[end].r2!=a.r1) continue;
            end=f.next(end);
        }
        if (end>=f.n || f.p[end].op!=IR_CMP_RI32 || f.p[end].r1!=a.r1) continue;
        for (unsigned k=b;k<end;++k) f.p[k].op=IR_NOP;
        changed=true;
    }
    return changed;
}

// Two bounds guarding the same fallthrough path can share one unsigned
// check. Work in a monotone 32-bit key space, with a 33rd bit for the
// exclusive endpoint. Subtraction modulo 2^32 removes the sign bias too.
__device__ bool field_ranges(Function& f, unsigned lo) {
    bool changed=false;
    for (unsigned i=lo;i<f.n;++i) {
        IrOp& a=f.p[i];
        if (a.op!=IR_CMP_RI32 || (gp(a.r1)&stack)) continue;
        unsigned j=f.next(i);
        if (j==f.n || f.p[j].op!=IR_JCC || (f.live[j]&flags)) continue;
        unsigned u=f.next(j);
        if (u==f.n) break;
        unsigned c=u;
        if (ext(f.p[u].op)) {
            // The second promotion repeats the first exactly. A target
            // between them would have started a separate region.
            unsigned v=i;
            while (v>lo && f.p[v-1].op==IR_NOP) --v;
            if (v==lo || f.p[u].r1!=a.r1 || f.p[v-1].op!=f.p[u].op ||
                f.p[v-1].r1!=a.r1 || f.p[v-1].r2!=f.p[u].r2) continue;
            c=f.next(u);
        }
        if (c==f.n || f.p[c].op!=a.op || f.p[c].r1!=a.r1) continue;
        unsigned t=f.next(c);
        if (t==f.n || f.p[t].op!=IR_JCC || f.p[t].imm!=f.p[j].imm || (f.live[t]&flags)) continue;

        // The even condition of each relational pair rejects low values.
        bool reversed=f.p[j].r1&1;
        uint8_t low=f.p[reversed?t:j].r1, high=f.p[reversed?j:t].r1;
        bool sign=low==CC_L || low==CC_LE;
        if (sign ? (high!=CC_G && high!=CC_GE) :
                   ((low!=CC_B && low!=CC_BE) || (high!=CC_A && high!=CC_AE))) continue;
        uint32_t bias=sign ? 0x80000000u : 0;
        uint64_t start=(uint32_t)f.p[reversed?c:i].imm^bias;
        uint64_t stop=(uint32_t)f.p[reversed?i:c].imm^bias;
        start+=low==CC_LE || low==CC_BE;
        stop+=high==CC_G || high==CC_A;
        if (stop<=start) continue;
        uint32_t base=(uint32_t)start^bias;
        if (base) {
            Mask available=(caller|gp(a.r1))&~f.live[t];
            if (!available) continue;
            uint8_t dst=(available&gp(a.r1)) ? a.r1 : __ffsll(available)-1;
            a={IR_LEA,dst,a.r1,a.flags,0,(uint64_t)(int64_t)(int32_t)(0u-base)};
            f.p[c].r1=dst;
        } else a.op=IR_NOP;
        f.p[j].op=IR_NOP;
        if (u!=c) f.p[u].op=IR_NOP;
        f.p[c].imm=(uint64_t)(int64_t)(int32_t)(stop-start-1);
        f.p[t].r1=CC_A;
        changed=true;
        i=t;
    }
    return changed;
}

// Within a straight-line fallthrough, identical promotions share a
// register. No reaching definition can cross a branch target or a call.
__device__ bool repeated_extension(Function& f,unsigned first) {
    bool changed=false;
    unsigned saved=0;
    IrOp last{};
    for (unsigned i=first;i<f.n;++i) {
        IrOp& a=f.p[i];
        if (a.op==IR_NOP) continue;
        if (saved && a.op==last.op && a.r1==last.r1 && a.r2==last.r2) {
            a.op=IR_NOP; changed=true; continue;
        }
        if (effect(a).def&saved) saved=0;
        if (ext(a.op) && a.r1!=a.r2) {
            last=a; saved=gp(a.r1)|gp(a.r2);
        }
    }
    return changed;
}

// Lower equality chains in a 64-element interval to a bounds check and
// a scalar bit set. Both scratch registers and EFLAGS must be dead on
// both exits. Normalizing modulo 2^32 handles negative switch keys too.
__device__ bool equality_set(Function& f,unsigned first) {
    bool changed=false;
    for (unsigned i=first;i<f.n;++i) {
        IrOp a=f.p[i];
        if (a.op!=IR_CMP_RI32 || (gp(a.r1)&stack)) continue;
        unsigned j=i,stop=0,tests=0;
        uint64_t bits=0,exit=0;
        int64_t base=(int32_t)a.imm,limit=base;
        while (j<f.n && j-i<384) {
            const IrOp& k=f.p[j];
            if (k.op!=a.op || k.r1!=a.r1) break;
            unsigned edge=f.next(j);
            if (edge>=f.n) break;
            const IrOp& e=f.p[edge];
            if (e.op!=IR_JCC || e.r1!=CC_E || (tests && e.imm!=exit) || (f.live[edge]&flags)) break;
            int64_t key=(int32_t)k.imm;
            if (key-base>63 || limit-key>63) break;
            if (key<base) { bits<<=base-key; base=key; }
            if (key>limit) limit=key;
            bits|=1ull<<(key-base);
            exit=e.imm; ++tests; stop=edge;
            j=f.next(edge);
        }
        if (tests<5 || stop+1>=f.n || (f.live[stop]&gp(RCX))) continue;
        unsigned spare=caller&~(f.live[stop]|gp(RCX));
        if (!spare) continue;
        uint8_t r=__ffs(spare)-1;
        for (unsigned t=i;t<=stop;++t) f.p[t].op=IR_NOP;
        f.p[i]={IR_LEA,RCX,a.r1,a.flags,0,(uint64_t)(int64_t)(int32_t)(0u-(uint32_t)base)};
        f.p[i+1]={IR_CMP_RI32,RCX,0,0,0,(uint64_t)(limit-base)};
        f.p[i+2]={IR_JCC,CC_A,0,0,0,stop+1};
        f.p[i+3]={IR_MOV_RI64,r,0,0,0,bits};
        f.p[i+4]={IR_SHR_CL64,r,0,0,0,0};
        f.p[i+5]={IR_TEST_RI32,r,0,0,0,1};
        f.p[i+6]={IR_JCC,CC_NE,0,0,0,exit};
        changed=true; i=stop;
    }
    return changed;
}

__device__ __noinline__ bool compact_sets(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) f.ws->pass[b]=f.p[f.ws->begin[b]].flags;
    __syncwarp();
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        if (b && !f.ws->pass[b]) continue;
        unsigned end=b+1;
        while (end<f.blocks && !f.ws->pass[end]) ++end;
        if (end-b<5) continue;
        Function region=f;
        region.n=min(f.n-2,(unsigned)f.ws->begin[end]);
        changed|=equality_set(region,max(3u,(unsigned)f.ws->begin[b]));
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

__device__ __noinline__ bool optimize_bytes(Function& f) {
    bool changed=false;
    unsigned lane=lane_id();
    for (unsigned b=lane;b<f.blocks;b+=32) {
        unsigned first=f.ws->begin[b], lo=max(3u,first);
        unsigned end=min(f.n-2,(unsigned)f.ws->begin[b+1]);
        f.ws->pass[b]=f.p[first].flags;
        unsigned indices=0, fields=0;
        for (unsigned i=lo;i<end;++i) {
            IrOp& a=f.p[i];
            if (a.op==IR_NOP) continue;
            if (a.op==IR_IMUL_RRI64 && !(f.live[i]&flags) && !((gp(a.r1)|gp(a.r2))&stack)) {
                // x * (1 + 2^k), including promoted component weights.
                unsigned scale=(uint32_t)a.imm-1;
                if (scale && scale<=8 && !(scale&(scale-1))) {
                    unsigned mode=((a.r2+1u)<<8)|((__ffs(scale)-1u)<<13);
                    a={IR_XMEM,a.r1,a.r2,a.flags,IR_LEA|mode,0};
                    changed=true;
                }
            } else if (ext(a.op) || a.op==IR_MOV_RR32) {
                ++indices;
                // A post-increment needs the extended old value only in
                // the copied address. The update itself reads only the low 32 bits.
                if (a.op!=IR_MOVSXD_RR || a.r1!=a.r2 || (gp(a.r1)&stack)) continue;
                unsigned j=i+1;
                while (j<end && f.p[j].op==IR_NOP) ++j;
                if (j==end || f.p[j].op!=IR_MOV_RR64 || f.p[j].r2!=a.r1 ||
                    f.p[j].r1==a.r1 || (gp(f.p[j].r1)&stack)) continue;
                unsigned k=j+1;
                while (k<end && f.p[k].op==IR_NOP) ++k;
                if (k==end || f.p[k].r1!=a.r1 ||
                    (f.p[k].op!=IR_ADD_RI32 && f.p[k].op!=IR_SUB_RI32)) continue;
                f.p[j].op=a.op;
                a.op=IR_NOP;
                changed=true;
            } else if (small_transfer(a.op==IR_XMEM ? (uint8_t)a.aux : a.op)) {
                changed|=field_address(f,lo,i);
                fields+=a.op==IR_XMEM && index_tag(a);
            }
        }
        if (fields>=2 && indices>=2) changed|=share_field_index(f,lo,end);
    }
    __syncwarp();
    // Give each maximal run without an interior target to one lane. The
    // start bitmap was snapshotted above so adjacent runs cannot race.
    for (unsigned b=lane;b<f.blocks;b+=32) {
        if (b && !f.ws->pass[b]) continue;
        unsigned next=b+1;
        while (next<f.blocks && !f.ws->pass[next]) ++next;
        if (next==b+1) continue;
        Function region=f;
        region.n=min(f.n-2,(unsigned)f.ws->begin[next]);
        unsigned lo=max(3u,(unsigned)f.ws->begin[b]);
        changed|=share_keys(region,lo);
        changed|=field_ranges(region,lo);
        changed|=repeated_extension(region,lo);
    }
    __syncwarp();
    return __any_sync(warp,changed);
}
