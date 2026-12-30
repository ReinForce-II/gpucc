#pragma once
#include "gpu_ir_calls.cuh"

// Warp memmove: read a whole tile before writing any overlapping destination.
__device__ inline void o2_move(IrOp* p, unsigned dst, unsigned src, unsigned count) {
    if (src==dst) return;
    unsigned lane=threadIdx.x&31;
    for (unsigned base=0; base<count; base+=32) {
        unsigned k=base+lane, i=dst<src ? k : count-1-k;
        IrOp op;
        if (k<count) op=p[src+i];
        __syncwarp();
        if (k<count) p[dst+i]=op;
        __syncwarp();
    }
}

__device__ void o2_inline_calls(FuncJob& j, IrFuncMeta& fm, IrOp* arena, uint32_t cap, bool expand,
        const FuncJob* jobs, const IrFuncMeta* meta, const uint32_t* map, uint32_t max_syms,
        O2Budget& budget, const TuEnv& e) {
    constexpr unsigned all=0xffffffffu;
    unsigned lane=threadIdx.x&31;
    IrOp* p=arena+fm.ir_off;
    uint32_t n=fm.ir_len;
    O2Budget used=budget;
    // Call count alone penalizes wrappers around several tiny loads. Limit
    // their cumulative IR expansion and reserve the tighter kernel stack cap.
    const bool kernel = (e.compile_flags & CF_KERNEL_MODEL) != 0;
    const unsigned max_sites = kernel ? 32u : 64u, max_growth = kernel ? 2048u : 8192u;
    const unsigned max_frame = kernel ? 2048u : 8192u;
    if (j.error_code || n>cap || !o2_frame(p,n) || p[2].imm>max_frame || used.sites>=max_sites) return;
    bool label=false, text=false, unsafe=false, calls=false;
    for (unsigned i=3+lane; i<n; i+=32) {
        IrOp op=p[i];
        label|=op.op==IR_CLABEL;
        text|=op.op==IR_INLINE_ASM;
        calls|=op.op==IR_CALL_SYM;
        unsafe|=op.op==IR_RAW_BYTES || o2_setjmp(op,e) || (op.op==IR_SUB_RR64 && op.r1==RSP);
    }
    // Plain C goto edges have already been patched to IR indices. A textual
    // asm-goto may have additional predecessors we cannot relocate here.
    if (!__any_sync(all,calls) || __any_sync(all,unsafe) ||
        (__any_sync(all,label) && __any_sync(all,text))) return;
    unsigned cursor=3;
    while (cursor+1<n && used.sites<max_sites) {
        unsigned at=cursor+lane;
        bool valid=at+1<n && p[at].op==IR_CALL_SYM && p[at].imm<max_syms && p[at].imm!=j.sym_id;
        unsigned id=valid?map[p[at].imm]:UINT32_MAX;
        unsigned candidates=__ballot_sync(all,id<UINT32_MAX-1);
        if (!candidates) { cursor+=32; continue; }
        unsigned first=__ffs(candidates)-1;
        unsigned c=cursor+first;
        cursor=c+1;
        id=__shfl_sync(all,id,first);
        if (jobs[id].tu_id!=j.tu_id) continue;
        const IrOp* q=arena+meta[id].ir_off;
        unsigned end=meta[id].ir_len-2;
        if (q[end-1].op==IR_JMP && q[end-1].imm==end) --end;
        unsigned body=end-3, frame=(uint32_t)p[2].imm, start;
        // Non-escaping leaf frames from disjoint sites need not sum to
        // an unbounded stack allocation. Keep the initial sites separate
        // for coloring, then reserve a common high-water region.
        const TypeRec& ft=e.types[jobs[id].type_id];
        const TypeRec& rt=e.types[ft.base];
        unsigned sret_size=ty_is_agg(rt) ? rt.size : 0;
        bool share=!expand && !kernel && frame>=6144;
        if (share && used.shared_base) frame=used.shared_base;
        O2Args args;
        if (!args.classify(ft,e,expand && !sret_size)) continue;
        unsigned extra=!!args.words, removed=6+2*extra;
        unsigned growth=body>removed ? body-removed : 0;
        if (growth>cap-n || used.growth+growth>max_growth || frame+args.bytes()+q[2].imm>max_frame ||
            !o2_call_window(p,n,c,args,sret_size,start)) continue;
        unsigned after=c+2+extra, dest=c-4-extra;
        bool incoming=false;
        if (expand) for (unsigned i=3+lane; i<end; i+=32)
            incoming|=q[i].op==IR_CALL_SYM && q[i].imm==j.sym_id;
        for (unsigned i=lane; i<n; i+=32) if (ir_edge(p[i].op))
            incoming|=p[i].imm>=n || (p[i].imm>start && p[i].imm<after);
        if (__any_sync(all,incoming)) continue;
        for (unsigned i=lane; i<n; i+=32)
            if (ir_edge(p[i].op) && p[i].imm>=after) p[i].imm=p[i].imm-removed+body;
        __syncwarp();
        // The argument copy is private to this site. Preserve evaluation
        // order and all by-value stores, but replace outgoing [rsp+off]
        // and incoming [rbp+16+off] with the same aligned caller subframe.
        frame+=args.bytes();
        o2_move(p,start,start+4+extra,dest-start);
        if (lane<args.words) {
            IrOp& put=p[start+2*lane+1];
            put.r1=RBP; put.imm-=frame;
        }
        __syncwarp();
        o2_move(p,dest+body,after,n-after);
        for (unsigned i=lane; i<body; i+=32) {
            IrOp op = q[i+3];
            if (((op.op==IR_LEA || (op.op>=IR_MOV_RM64 && op.op<=IR_MOVZX_RM16) ||
                  op.op==IR_MOVSS_XM || op.op==IR_MOVSD_XM) && op.r2==RBP) ||
                (((op.op>=IR_MOV_MR64 && op.op<=IR_MOV_MR8) || op.op==IR_MOVSS_MX || op.op==IR_MOVSD_MX) && op.r1==RBP)) {
                if ((int64_t)op.imm>=16) op.imm-=16;
                op.imm-=frame;
            }
            if (op.op == IR_JMP || op.op == IR_JCC) {
                // Both LEAVE and its elided final jump map to the continuation.
                op.imm = dest + (op.imm < end ? (uint32_t)op.imm - 3 : body);
            }
            p[dest+i] = op;
        }
        if (share) used.shared_base=frame;
        if (!lane && p[2].imm<frame+q[2].imm) p[2].imm=frame+q[2].imm;
        __syncwarp();
        n=n-removed+body;
        cursor=dest+body;
        ++used.sites;
        used.growth+=growth;
    }
    if (!lane) { fm.ir_len=n; budget=used; }
}

// D1 has exact expression boundaries, before statement labels or external
// predecessors can enter the IR. Fold pure integer expressions (including
// casts, sizeof-derived arithmetic and forward-only ?: diamonds). A later
// whole-function pass cannot assume that a C label has no incoming edge.
__device__ __noinline__ bool X64IrRec::constant_condition(uint32_t begin, bool& value) const {
    if (overflow || pos <= begin || pos-begin > 256) return false;
    // Check even skipped arms: do not discard labels, memory or relocations.
    for (uint32_t i=begin; i<pos; ++i) {
        const IrOp& o = ops[i];
        uint8_t k = o.op;
        if (o.flags || !(k == IR_NOP || (k >= IR_PUSH && k <= IR_MOV_RI32) || k == IR_MOVSXD_RR ||
                         (k >= IR_NEG64 && k <= IR_NOT32) ||
                         (k >= IR_ADD_RR64 && k <= IR_IMUL_RRI64) || (k >= IR_SETCC && k <= IR_JCC))) return false;
        if ((k == IR_JMP || k == IR_JCC) && (o.imm <= i || o.imm > pos)) return false;
    }
    uint64_t reg[3] = {}, stack[16]; // RAX, RCX, RDX
    unsigned known = 0, depth = 0;
    bool compared = false, equal = false, below = false, less = false;
    for (uint32_t i=begin; i<pos;) {
        const IrOp& o = ops[i++];
        uint8_t k = o.op, d = o.r1, s = o.r2;
        if (k == IR_NOP) continue;
        if (k == IR_JMP) { i = (uint32_t)o.imm; continue; }
        if (k == IR_SETCC || k == IR_JCC) {
            if (!compared) return false;
            bool take;
            switch (d & ~1u) {
                case CC_E: take = equal; break;
                case CC_B: take = below; break;
                case CC_BE: take = below || equal; break;
                case CC_L: take = less; break;
                case CC_LE: take = less || equal; break;
                default: return false;
            }
            take ^= (d & 1u) != 0;
            if (k == IR_JCC) { if (take) i = (uint32_t)o.imm; }
            else {
                if (s > 2) return false;
                reg[s] = take; known |= 1u<<s;
            }
            continue;
        }
        if (d > 2 || s > 2) return false;
        if (k == IR_PUSH) {
            if (depth == 16 || !(known & (1u<<d))) return false;
            stack[depth++] = reg[d]; continue;
        }
        if (k == IR_POP) {
            if (!depth) return false;
            reg[d] = stack[--depth];
        } else if (k >= IR_NEG64 && k <= IR_NOT32) {
            if (!(known & (1u<<d))) return false;
            if (k == IR_NEG32 || k == IR_NEG64) { reg[d] = 0ull-reg[d]; compared = false; }
            else reg[d] = ~reg[d];
            if (k == IR_NEG32 || k == IR_NOT32) reg[d] = (uint32_t)reg[d];
        } else if (o2_imm(k)) {
            reg[d] = k == IR_MOV_RI32 ? (uint32_t)o.imm : o.imm;
            if (!reg[d]) compared = false; // xor-zero idiom
        } else if (k == IR_MOV_RR64 || k == IR_MOV_RR32 || k == IR_MOVSXD_RR) {
            if (!(known & (1u<<s))) return false;
            reg[d] = k == IR_MOV_RR64 ? reg[s] : k == IR_MOV_RR32 ? (uint32_t)reg[s] : (uint64_t)(int64_t)(int32_t)reg[s];
        } else {
            bool ri = (k >= IR_ADD_RI64 && k <= IR_CMP_RI32) || k == IR_IMUL_RRI64;
            bool narrow = (k >= IR_ADD_RR32 && k <= IR_TEST_RR32) ||
                          (k >= IR_ADD_RI32 && k <= IR_CMP_RI32) || k == IR_IMUL_RR32;
            uint8_t lhs = k == IR_IMUL_RRI64 ? s : d;
            if (!(known & (1u<<lhs)) || (!ri && !(known & (1u<<s)))) return false;
            uint64_t x = reg[lhs], y = ri ? (uint64_t)(int64_t)(int32_t)o.imm : reg[s];
            if (narrow) { x = (uint32_t)x; y = (uint32_t)y; }
            compared = o2_cmp(k);
            if (compared) {
                if (k == IR_TEST_RR64 || k == IR_TEST_RR32) { x &= y; y = 0; }
                equal = x == y; below = x < y;
                less = narrow ? (int32_t)x < (int32_t)y : (int64_t)x < (int64_t)y;
                continue;
            }
            switch (k) {
                case IR_ADD_RR64: case IR_ADD_RR32: case IR_ADD_RI64: case IR_ADD_RI32: x += y; break;
                case IR_SUB_RR64: case IR_SUB_RR32: case IR_SUB_RI64: case IR_SUB_RI32: x -= y; break;
                case IR_AND_RR64: case IR_AND_RR32: case IR_AND_RI64: case IR_AND_RI32: x &= y; break;
                case IR_OR_RR64: case IR_OR_RR32: case IR_OR_RI64: case IR_OR_RI32: x |= y; break;
                case IR_XOR_RR64: case IR_XOR_RR32: case IR_XOR_RI64: case IR_XOR_RI32: x ^= y; break;
                case IR_IMUL_RR64: case IR_IMUL_RR32: case IR_IMUL_RRI64: x *= y; break;
                default: return false;
            }
            reg[d] = narrow ? (uint32_t)x : x;
        }
        known |= 1u<<d;
    }
    if (depth || !(known & (1u<<RAX))) return false;
    value = reg[RAX] != 0;
    return true;
}
