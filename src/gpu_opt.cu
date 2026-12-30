#include "gpu_ir_defs.cuh"

// Warp-cooperative scalar and vector optimization. Small jobs stay in shared memory;
// larger jobs borrow bounded scratch. Only publish a completely colored image.
namespace {
using Mask = uint64_t;
constexpr Mask flags = 1ull << 63;
constexpr Mask physical = 0xffff;
constexpr Mask vars = ~(physical | flags);
constexpr uint8_t first_var = 16, stack_base = 55;
__host__ __device__ constexpr Mask gp(unsigned r) { return 1ull << (r & 63); }
constexpr Mask abi_args = gp(RDI)|gp(RSI)|gp(RDX)|gp(RCX)|gp(R8)|gp(R9)|gp(RAX);
constexpr Mask caller = abi_args|gp(R10)|gp(R11);
constexpr Mask stack = gp(RSP)|gp(RBP);
constexpr Mask allocatable = caller|O2_CALLEE_REGS;

__device__ inline bool load(uint8_t k) { return k >= IR_MOV_RM64 && k <= IR_MOVZX_RM16; }
__device__ inline bool store(uint8_t k) { return k >= IR_MOV_MR64 && k <= IR_MOV_MR8; }
__device__ inline bool branch(uint8_t k) { return ir_edge(k); }
__device__ inline bool imm(uint8_t k) { return k == IR_MOV_RI32 || k == IR_MOV_RI64; }
__device__ inline bool copy(uint8_t k) { return k == IR_MOV_RR64 || k == IR_MOV_RR32; }
__device__ inline bool ext(uint8_t k) { return k >= IR_MOVSX_RR8 && k <= IR_MOVSXD_RR; }
__device__ inline bool test(uint8_t k) { return k == IR_TEST_RR32 || k == IR_TEST_RR64; }
__device__ inline bool cmp(uint8_t k) {
    return test(k) || k == IR_CMP_RR64 || k == IR_CMP_RR32 || k == IR_CMP_RI64 || k == IR_CMP_RI32;
}
__device__ inline bool rr(uint8_t k) { return k >= IR_ADD_RR64 && k <= IR_TEST_RR32; }
__device__ inline bool ri(uint8_t k) { return k >= IR_ADD_RI64 && k <= IR_CMP_RI32; }
__device__ inline bool shift(uint8_t k) { return k >= IR_SHL_I64 && k <= IR_SAR_I64; }
__device__ inline bool mul(uint8_t k) { return k == IR_IMUL_RR64 || k == IR_IMUL_RR32; }
__device__ inline bool commutes(uint8_t k) {
    return mul(k) || (rr(k) && k != IR_SUB_RR64 && k != IR_SUB_RR32 && !cmp(k));
}
__device__ inline bool writes32(uint8_t k) {
    return k == IR_MOV_RR32 || k == IR_MOV_RI32 || k == IR_MOV_RM32 || k == IR_MOVZX_RM8 ||
           k == IR_MOVZX_RM16 || k == IR_MOVZX_RR8 || k == IR_MOVZX_RR16 ||
           (k >= IR_ADD_RR32 && k <= IR_XOR_RR32) || (k >= IR_ADD_RI32 && k < IR_CMP_RI32) ||
           k == IR_IMUL_RR32 || k == IR_NEG32 || k == IR_NOT32 || k == IR_BSWAP32 ||
           k == IR_ADC_RR32 || k == IR_ADC_RI32 || k == IR_POPCNT32 || k == IR_TZCNT32 || k == IR_LZCNT32 ||
           (k>=IR_SHL_I32 && k<=IR_SAR_I32);
}
__device__ inline bool sse_load(uint8_t k) { return k==IR_MOVSD_XM || k==IR_MOVSS_XM; }
__device__ inline bool sse_store(uint8_t k) { return k==IR_MOVSD_MX || k==IR_MOVSS_MX; }
__device__ inline bool from_gp(uint8_t k) {
    return k==IR_MOVQ_XR || k==IR_MOVD_XR || k==IR_CVTSI2SD64 || k==IR_CVTSI2SS64;
}
__device__ inline bool to_gp(uint8_t k) {
    return k==IR_MOVQ_RX || k==IR_MOVD_RX || k==IR_CVTTSD2SI64 || k==IR_CVTTSS2SI64;
}
__device__ inline bool has_a(uint8_t k) {
    return k == IR_PUSH || k == IR_POP || (k >= IR_MOV_RR64 && k <= IR_IMUL_RRI64) ||
           (k >= IR_IDIV64 && k <= IR_SAR_I64) || k == IR_CALL_R64 ||
           (k >= IR_BSWAP32 && k <= IR_POPCNT64) || sse_store(k) || to_gp(k) || k >= IR_XMEM;
}
__device__ inline bool has_b(uint8_t k) {
    return copy(k) || load(k) || store(k) || ext(k) || k == IR_LEA || rr(k) || mul(k) ||
           k == IR_IMUL_RRI64 || k == IR_SETCC || (k >= IR_BSR32 && k <= IR_POPCNT64) ||
           k == IR_XMEM || k == IR_ADC_RR64 || k == IR_ADC_RR32 || k == IR_CMOV64 || k == IR_CMOV32 ||
           sse_load(k) || from_gp(k) || k >= IR_TZCNT32;
}
struct Effect { Mask use, def; };
// Keep the virtual SIB index above the encoding fields until coloring.
__device__ inline unsigned index_tag(const IrOp& o) {
    return (o.aux>>16) ? o.aux>>16 : (o.aux>>8)&31;
}
__device__ inline Effect effect(const IrOp& o) {
    uint8_t k = o.op;
    Mask a = gp(o.r1), b = gp(o.r2);
    if (copy(k) || ext(k) || load(k) || k == IR_LEA) return {b,a};
    if (store(k)) return {a|b,0};
    if (imm(k)) return {0,a | (o.imm ? 0 : flags)};
    if (rr(k) || ri(k) || mul(k)) return {a | (ri(k) ? 0 : b),flags | (cmp(k) ? 0 : a)};
    if (k == IR_XMEM) {
        uint8_t m = (uint8_t)o.aux;
        Mask addr = b;
        unsigned idx = index_tag(o);
        if (idx) addr |= gp(idx-1);
        if (m>=XM_STORE8) return {addr,0};
        if (m>=XM_CMPI8) return {addr,flags};
        if (m>=XM_CMP8) return {addr|a,flags};
        if (store(m)) return {addr|a,0};
        if (load(m) || m == IR_LEA) return {addr,a};
        return {addr|a|((m == IR_ADC_RR64 || m == IR_ADC_RR32) ? flags : 0), flags|(cmp(m) ? 0 : a)};
    }
    if (k == IR_SETCC) return {flags,b};
    if (k == IR_JCC) return {flags,0};
    if (k == IR_CASE) return {gp(RAX),gp(RCX)|flags};
    if (k == IR_JMP || k == IR_NOP) return {0,0};
    if (k == IR_RET) return {gp(RAX)|gp(RSP),0};
    if (k == IR_PUSH) return {a|gp(RSP),gp(RSP)};
    if (k == IR_POP) return {gp(RSP),a|gp(RSP)};
    if (k == IR_LEAVE) return {gp(RBP),stack};
    if (k == IR_PROLOGUE_SUB_RSP) return {gp(RSP),gp(RSP)|flags};
    if (k == IR_CALL_SYM || k == IR_CALL_R64) return {(k==IR_CALL_SYM && o.aux ? (o.aux&physical) : abi_args)|gp(RSP)|(k == IR_CALL_R64 ? a : 0),caller|flags};
    if (k == IR_LEA_RIP_RELOC || k == IR_MOV_RIP_GOT || k == IR_MOV_SYM_32S) return {0,a};
    if (k==IR_TEST_RI32 || k==IR_TEST_RI64) return {a,flags};
    if (k == IR_IMUL_RRI64 || k == IR_POPCNT32 || k == IR_POPCNT64 || k >= IR_TZCNT32) return {b,a|flags};
    if (k >= IR_BSR32 && k <= IR_BSF64) return {a|b,a|flags};
    if (k == IR_CDQ || k == IR_CQO) return {gp(RAX),gp(RDX)};
    if (k >= IR_IDIV64 && k <= IR_DIV32) return {gp(RAX)|gp(RDX)|a,gp(RAX)|gp(RDX)|flags};
    if (k == IR_NEG32 || k == IR_NEG64) return {a,a|flags};
    if (k>=IR_SHL_I32 && k<=IR_SAR_I32) return {a,a|flags};
    if (k == IR_NOT32 || k == IR_NOT64 || k == IR_BSWAP32 || k == IR_BSWAP64) return {a,a};
    if (shift(k)) return {a,a|((o.r2&63) ? flags : 0)};
    if (k >= IR_SHL_CL64 && k <= IR_SAR_CL32) return {a|gp(RCX),a}; // zero count preserves flags
    if (k == IR_ROL_I64) return {a|flags,a|flags};
    if (k == IR_CMOV64 || k == IR_CMOV32) return {a|b|flags,a};
    if (k == IR_ADC_RR64 || k == IR_ADC_RR32) return {a|b|flags,a|flags};
    if (k == IR_ADC_RI64 || k == IR_ADC_RI32) return {a|flags,a|flags};
    // GP effects and flags are independent of the XMM register namespace.
    if (k==IR_SIMD_RR) return {};
    if (k==IR_SIMD_MEM) {
        unsigned tag=(o.aux>>16)&31;
        return {b|(tag ? gp(tag-1) : 0),0};
    }
    if (k==IR_MOVDQU_XM) return {b,0};
    if (k==IR_MOVDQU_MX) return {a,0};
    if (k>=IR_PSUBUSW && k<=IR_PADDQ) return {0,0};
    if (sse_load(k) || from_gp(k)) return {b,0};
    if (sse_store(k)) return {a,0};
    if (to_gp(k)) return {0,a};
    if (k==IR_UCOMISD || k==IR_UCOMISS) return {0,flags};
    if (k>=IR_MOVSD_RR && k<=IR_CVTTSS2SI64) return {0,0};
    if (k==IR_REP_MOVSB) {
        Mask both=gp(RDI)|gp(RSI)|gp(RCX);
        return {both,both};
    }
    if (k==IR_REP_STOSB) return {gp(RAX)|gp(RDI)|gp(RCX),gp(RDI)|gp(RCX)};
    if (k == IR_ASM_BARRIER) return {caller|flags,0};
    if (k == IR_INLINE_ASM) return {(o.aux & physical)|flags,(o.aux & physical)|flags};
    return {physical|flags,physical|flags};
}

// SysV consumers of 32-bit arguments and results cannot observe the
// upper half. Reuse the CFG solver with a separate upper-half demand:
// 32-bit operations still kill the whole GP, but do not read high bits.
__device__ inline Mask high_inputs(const IrOp& o, Mask read, bool narrow_result) {
    uint8_t k=o.op;
    if ((k>=IR_ADD_RR32 && k<=IR_TEST_RR32) || (k>=IR_ADD_RI32 && k<=IR_CMP_RI32) ||
        (k>=IR_SHL_I32 && k<=IR_SAR_I32) ||
        k==IR_NEG32 || k==IR_NOT32 || k==IR_IMUL_RR32 || k==IR_BSWAP32 ||
        k==IR_MOV_RR32 || ext(k) || k==IR_CMOV32 || k==IR_ADC_RR32 || k==IR_ADC_RI32 ||
        (k>=IR_SHL_CL32 && k<=IR_SAR_CL32) || k==IR_IDIV32 || k==IR_DIV32 ||
        k==IR_POPCNT32 || k==IR_LZCNT32 || k==IR_TZCNT32 || k==IR_CDQ) return 0;
    if (k==IR_MOV_MR32 || k==IR_MOV_MR16 || k==IR_MOV_MR8) return gp(o.r1);
    if (k==IR_XMEM && (uint8_t)o.aux>=IR_ADD_RR32 && (uint8_t)o.aux<=IR_CMP_RR32 &&
        o.r1!=o.r2 && index_tag(o)!=o.r1+1u) return read&~gp(o.r1);
    if (k>=IR_SHL_CL64 && k<=IR_SAR_CL64) return gp(o.r1);
    if (k==IR_CALL_SYM) return read&~Mask(o.aux>>16);
    if (k==IR_RET && narrow_result) return read&~gp(RAX);
    return read;
}

__device__ inline bool pure(uint8_t k) {
    return copy(k) || imm(k) || ext(k) || rr(k) || ri(k) || mul(k) || k == IR_IMUL_RRI64 ||
           (k >= IR_NEG64 && k <= IR_SETCC) || k == IR_ROL_I64 || k == IR_CMOV64 || k == IR_CMOV32;
}

constexpr uint32_t warp  = 0xffffffffu;
constexpr unsigned small_blocks=192;
constexpr unsigned large_ops=65504, large_blocks=8192;

// A lane group owns a complete CFG. The storage lifetime spans retries, but
// code and all per-pass state are initialized from scratch on every attempt.
template<unsigned Ops, unsigned Blocks> struct Workspace {
    IrOp code[Ops];
    Mask live[Ops], propagate_mask[Ops];
    uint32_t targets[Ops/32];
    uint16_t begin[Blocks+1], block[Ops];
    Mask gen[Blocks], pass[Blocks], in[2][Blocks+1];
    uint32_t successor[Blocks];
    uint32_t busy[Ops];
};
using Small = Workspace<OPT_OPS,small_blocks>;
using Large = Workspace<large_ops,large_blocks>;

// Even global-memory workers have a private CTA. Keep the instruction
// cuts and the hot coloring tables on chip. Larger CFGs use the very same
// solver with the worker's global arrays when the shared cache is too small.
template<unsigned Ops> struct Control {
    uint32_t heads[Ops/32], readers[32];
    Mask edges[64], pref[64];
    uint8_t color[64];
};
constexpr unsigned fast_blocks=256;
struct FastFlow {
    Mask gen[fast_blocks], pass[fast_blocks], in[fast_blocks+1];
    uint32_t successor[fast_blocks];
};

struct WarpState {
    Mask *propagate_mask, *gen, *pass, *in[2], *edges, *pref;
    uint32_t *targets, *busy, *heads, *readers, *successor;
    FastFlow* fast;
    IrOp* hot=nullptr;
    unsigned hot_bytes=0;
    uint16_t *begin, *block;
    uint8_t *color;
    unsigned max_blocks;
    bool block_overflow=false;
    template<unsigned N, unsigned B>
    __device__ WarpState(Workspace<N,B>& w, Control<N>& c, FastFlow* cache)
        : propagate_mask(w.propagate_mask), gen(w.gen), pass(w.pass), in{w.in[0],w.in[1]},
          edges(c.edges), pref(c.pref), targets(w.targets), busy(w.busy), heads(c.heads),
          readers(c.readers), successor(w.successor), fast(cache), begin(w.begin),
          block(w.block), color(c.color), max_blocks(B) {}
};

__device__ inline unsigned lane_id() { return threadIdx.x & 31u; }
__device__ inline Mask warp_union(Mask bits) {
    for (int delta=16; delta; delta>>=1) bits|=__shfl_xor_sync(warp,bits,delta);
    return bits;
}


// The load's own conversion must survive promotion, even when the slot
// was initialized by a wider store (e.g. an inlined short parameter).
__device__ inline uint8_t reload_op(uint8_t k) {
    switch (k) {
    case IR_MOV_RM64:   return IR_MOV_RR64;
    case IR_MOV_RM32:   return IR_MOV_RR32;
    case IR_MOVSXD_RM:  return IR_MOVSXD_RR;
    case IR_MOVSX_RM8:  return IR_MOVSX_RR8;
    case IR_MOVSX_RM16: return IR_MOVSX_RR16;
    case IR_MOVZX_RM8:  return IR_MOVZX_RR8;
    default:            return IR_MOVZX_RR16;
    }
}

// Two independently live halves of each scalar XMM value. A register
// MOVSS preserves bits 63:32; a memory MOVSS clears them. Caller arguments
// can occupy XMM0..7 and ABI returns can use XMM0 and XMM1.
__device__ inline Effect fp_effect(const IrOp& o) {
    unsigned k=o.op;
    if (k==IR_CALL_SYM || k==IR_CALL_R64) return {0x00ff00ffu,0xffffffffu};
    if (k==IR_RET) return {0x00030003u,0};
    unsigned a=gp(o.r1), b=gp(o.r2), aa=a*65537u, bb=b*65537u;
    if (k==IR_SIMD_MEM) {
        unsigned op=(uint16_t)o.aux;
        if (op==0xf311) return {a,0};
        if (op==0x66d6 || op==0xf37f || op==0xf211) return {aa,0};
        return {0,aa};
    }
    if (k==IR_SIMD_RR) {
        if (o.aux==0x28 || o.aux==0x6670 || o.aux==0xf37e) return {bb,aa};
        return {aa|bb,aa};
    }
    if (k<IR_MOVSD_RR || k>IR_CVTTSS2SI64) return {};
    if (sse_load(k)) return {0,aa};
    if (sse_store(k)) return {k==IR_MOVSD_MX ? bb:b,0};
    if (to_gp(k)) return {k==IR_MOVQ_RX || k==IR_CVTTSD2SI64 ? bb:b,0};
    if (from_gp(k)) return {0,k==IR_CVTSI2SS64 ? a:aa};
    if (k==IR_PXOR_XX) return {a==b ? 0u : (aa|bb),aa};
    if (k==IR_UCOMISD || k==IR_UCOMISS) return {k==IR_UCOMISD ? aa|bb:a|b,0};
    if (k==IR_MOVSD_RR) return {bb,aa};
    if (k==IR_MOVSS_RR) return {b,a};
    if (k==IR_CVTSS2SD) return {b,aa};
    if (k==IR_CVTSD2SS) return {bb,a};
    return k>=IR_ADDSS ? Effect{a|b,a} : Effect{aa|bb,aa};
}

struct Function {
    IrOp* p;
    Mask* live;
    uint32_t n;
    bool has_call, has_asm, has_dispatch, has_fp;
    unsigned fp_result;
    Mask narrow_slots;
    Mask spills;
    unsigned max_slots;
    const IrOp* original;

    __device__ uint32_t next(uint32_t i) const {
        while (++i<n && !p[i].flags) if (p[i].op != IR_NOP) return i;
        return n;
    }
    __device__ uint32_t skip(uint32_t i) const {
        while (i<n && p[i].op == IR_NOP) ++i;
        return i;
    }
    WarpState* ws;
    unsigned blocks;
    // Late coloring is non-destructive: project one bank of independent
    // frame slots onto virtual registers only while computing liveness and
    // interference. A slot that cannot be colored retains its actual memory
    // instructions. Each successful bank precolors the next one.
    unsigned bank;
    Mask bank_slots;
    uint16_t return_regs;
    bool narrow_result;
    int frame_home;
    __device__ unsigned slot_cap() const { return ws->max_blocks==small_blocks ? 256u : 1024u; }
    __device__ IrOp projected(const IrOp& mem) const {
        if (!bank_slots) return mem;
        int d=(int32_t)mem.imm;
        if (d>=0 || (d&7)) return mem;
        unsigned off=((unsigned)(-1-d)>>3)-bank;
        if (off>=47 || !(bank_slots&gp(off))) return mem;
        uint8_t v=first_var+off;
        if (mem.r1==RBP && store(mem.op)) {
            uint8_t k=mem.op==IR_MOV_MR64 ? IR_MOV_RR64 : mem.op==IR_MOV_MR32 ? IR_MOV_RR32 :
                      mem.op==IR_MOV_MR16 ? IR_MOVZX_RR16 : IR_MOVZX_RR8;
            return {k,v,mem.r2,mem.flags,0,0};
        }
        if (mem.r2!=RBP) return mem;
        uint8_t k=mem.op;
        if (k==IR_XMEM && !index_tag(mem) && rr((uint8_t)mem.aux)) k=mem.aux;
        else if (load(k)) k=reload_op(k);
        else return mem;
        return {k,mem.r1,v,mem.flags,0,0};
    }

    // At most 32 groups of whole warp tiles, including in the largest CFG.
    __device__ unsigned group_shift() const { return max(5,32-__clz((blocks-1)>>5)); }

    __device__ bool partition() {
        unsigned lane=lane_id();
        for (unsigned t=lane; t<(n+31)/32; t+=32) ws->targets[t]=0;
        __syncwarp();
        bool invalid=false;
        for (uint32_t i=lane; i<n; i+=32) if (branch(p[i].op)) {
            if (p[i].imm>=n) { invalid=true; continue; }
            uint32_t t=p[i].imm;
            atomicOr(&ws->targets[t/32],1u<<(t&31));
        }
        if (__any_sync(warp,invalid)) return false;
        __syncwarp();
        unsigned count=0;
        for (unsigned tile=0; tile<n; tile+=32) {
            unsigned i=tile+lane;
            bool target=(ws->targets[tile/32]>>lane)&1;
            bool head=i<n && (!i || target || branch(p[i-1].op));
            uint32_t heads=__ballot_sync(warp,head);
            if (!lane) ws->heads[tile/32]=heads;
            if (count+__popc(heads)>ws->max_blocks) {
                ws->block_overflow=true;
                return false;
            }
            if (i<n) {
                p[i].flags=target;
                unsigned rank=count+__popc(heads & (warp>>(31-lane)))-1;
                if (head) ws->begin[rank]=i;
                ws->block[i]=rank;
            }
            count+=__popc(heads);
        }
        if (!lane) ws->begin[count]=n;
        blocks=count;
        ws->readers[lane]=0;
        __syncwarp();
        // A partition owns its successors until the next CFG edit. The
        // sentinel (blocks) contributes zero, even on a terminal CASE.
        uint32_t* links=ws->fast && blocks<=fast_blocks ? ws->fast->successor : ws->successor;
        unsigned shift=group_shift();
        for (unsigned b=lane;b<blocks;b+=32) {
            const IrOp& end=p[ws->begin[b+1]-1];
            unsigned taken=branch(end.op) ? ws->block[end.imm] : blocks;
            unsigned fall=end.op==IR_JMP || (end.op==IR_CASE && end.r1) ? blocks : b+1;
            links[b]=taken|(fall<<16);
            if (blocks>32 && taken<blocks) atomicOr(ws->readers+(taken>>shift),1u<<(b>>shift));
        }
        __syncwarp();
        return true;
    }

    // Each 32-instruction tile computes its suffix transfer by associative
    // composition (G,P) o (g,p) = (G | (P & g), P & p). A leader cuts
    // propagation. Accumulate tiles in reverse order for long blocks.
    __device__ __noinline__ bool analyze(bool rebuild=true, Mask upper=0, bool high_only=false, unsigned base=0, bool floating=false) {
        if (rebuild && !partition()) return false;
        const unsigned lane=lane_id();
        FastFlow* cache=blocks<=fast_blocks ? ws->fast : nullptr;
        Mask* gen=cache ? cache->gen : ws->gen;
        Mask* pass=cache ? cache->pass : ws->pass;
        Mask* entry=cache ? cache->in : ws->in[0];
        const uint32_t* links=cache ? cache->successor : ws->successor;
        const bool linear=blocks==1 && !branch(p[n-1].op);
        Mask tail_g=0, tail_p=~0ull;
        unsigned limit=blocks;
        for (int tile=(n-1)&~31u; tile>=0; tile-=32) {
            unsigned i=tile+lane;
            unsigned heads=ws->heads[tile/32];
            unsigned later=(heads>>lane)>>1;
            Effect e{};
            if (i<n) {
                const IrOp& o=p[i];
                if (floating) {
                    e=fp_effect(o);
                    if (o.op==IR_RET) e.use=fp_result;
                } else if (!upper) {
                    e=effect(projected(o));
                    if (o.op==IR_RET) e.use=gp(RSP)|return_regs;
                    if (high_only) e.use=high_inputs(o,e.use,narrow_result)|(e.use&flags);
                }
                else {
                    int32_t d=(int32_t)o.imm;
                    if (d<0 && !(d&7) && (-1-d)/8-base<64) {
                        Mask bit=upper&gp((-1-d)/8-base);
                        if (o.r2==RBP && (o.op==IR_MOV_RM64 || o.op==IR_MOVSD_XM)) e.use=bit;
                        if (o.r1==RBP && (o.op==IR_MOV_MR64 || o.op==IR_MOVSD_MX)) e.def=bit;
                    }
                }
            }
            Mask g=e.use, through=~e.def;
            if (lane==31) { g|=through&tail_g; through&=tail_p; }
            // Stop at the next head. If no head follows, an out-of-range
            // shuffle returns self; composing a transfer with itself is exact.
            unsigned remaining=__ffs(later)-1u;
            #pragma unroll
            for (unsigned step=1; step<32; step*=2) {
                Mask sg=__shfl_down_sync(warp,g,step);
                Mask sp=__shfl_down_sync(warp,through,step);
                if (step<=remaining) { g|=through&sg; through&=sp; }
            }
            if (!linear && ((heads>>lane)&1)) {
                unsigned b=limit-1-__popc(later);
                gen[b]=g; pass[b]=through;
                if (blocks>32) entry[b]=g;
            }
            limit-=__popc(heads);
            Mask succ_g=__shfl_down_sync(warp,g,1);
            Mask succ_p=__shfl_down_sync(warp,through,1);
            if (i<n) {
                live[i]=(later&1) ? 0 : (lane==31 ? tail_g : succ_g);
                if (!linear) ws->propagate_mask[i]=(later&1) ? ~0ull : (lane==31 ? tail_p : succ_p);
            }
            tail_g=__shfl_sync(warp,g,0); tail_p=__shfl_sync(warp,through,0);
            if (heads&1) { tail_g=0; tail_p=~0ull; }
        }
        if (!lane && blocks>32) entry[blocks]=0;
        __syncwarp();
        if (linear) return true;

        Mask out=0;
        if (blocks<=32) {
            // One register pair per block. Both successors read the same
            // iteration, including self edges and the last lane of a full warp.
            unsigned pair=lane<blocks ? links[lane] : 0;
            unsigned taken=pair&65535, fall=pair>>16;
            Mask g=lane<blocks ? gen[lane] : 0, through=lane<blocks ? pass[lane] : 0;
            Mask in=g;
            for (unsigned round=0; ; ++round) {
                Mask a=__shfl_sync(warp,in,taken&31);
                Mask b=__shfl_sync(warp,in,fall&31);
                out=(taken<blocks ? a : 0) | (fall<blocks ? b : 0);
                Mask next=g|(through&out);
                if (__all_sync(warp,next==in)) break;
                if (round>=blocks) return false;
                in=next;
            }
        } else {
            // Sweep backward. A tile reads a snapshot, closes all intra-tile
            // fallthroughs, then publishes together. A changed group wakes
            // only branch readers and the preceding fallthrough group.
            unsigned shift=group_shift(), width=1u<<shift;
            unsigned pending=warp>>(31-((blocks-1)>>shift));
            for (unsigned round=0; pending; ++round) {
                if (round>=min(blocks+1,1024u)) return false;
                unsigned again=0;
                while (pending) {
                    unsigned group=31-__clz(pending), bit=1u<<group;
                    pending^=bit;
                    unsigned start=group<<shift;
                    bool changed=false;
                    for (int tile=(min(blocks,start+width)-1)&~31u;tile>=(int)start;tile-=32) {
                        unsigned b=tile+lane;
                        Mask g=0, through=0, old=0;
                        if (b<blocks) {
                            unsigned pair=links[b];
                            old=entry[b]; through=pass[b];
                            g=gen[b]|(through&entry[pair&65535]);
                            if ((pair>>16)==blocks) through=0;
                            if (lane==31) g|=through&entry[b+1];
                        }
                        #pragma unroll
                        for (unsigned d=1;d<32;d*=2) {
                            Mask sg=__shfl_down_sync(warp,g,d);
                            Mask sp=__shfl_down_sync(warp,through,d);
                            g|=through&sg; through&=sp;
                        }
                        __syncwarp();
                        if (g!=old) { entry[b]=g; changed=true; }
                        __syncwarp();
                    }
                    if (__any_sync(warp,changed)) {
                        unsigned readers=ws->readers[group]|(bit>>1);
                        pending|=readers&(bit-1);
                        again|=readers&~(bit-1);
                    }
                }
                pending=again;
            }
            // Live-out is the full successor union, not the live-through
            // subset: even values defined by the last op are observable.
            for (unsigned b=lane;b<blocks;b+=32) {
                unsigned pair=links[b];
                gen[b]=entry[pair&65535]|entry[pair>>16];
            }
            __syncwarp();
        }
        unsigned count=0;
        for (unsigned base=0;base<n;base+=32) {
            unsigned i=base+lane, heads=ws->heads[base/32];
            unsigned b=count+__popc(heads&(warp>>(31-lane)))-1;
            count+=__popc(heads);
            Mask demand=blocks<=32 ? __shfl_sync(warp,out,b) : gen[b];
            if (i<n) live[i]|=ws->propagate_mask[i]&demand;
        }
        __syncwarp();
        return true;
    }
    __device__ bool prepare(const TuEnv& env);
    __device__ bool promote();
    __device__ bool propagate(uint32_t first, uint32_t stop);
    __device__ bool simplify(bool& simplified);
    __device__ bool combine(uint32_t first, bool allocated);
    __device__ bool allocate(IrFuncMeta& fm);
    __device__ void finish(IrFuncMeta& fm, bool canary);
};

// A numeric local label and non-executable metadata around a single GP load
// do not introduce a branch. Keep the original text and the faulting load;
// only allow compiler-private, non-addressable values to survive it.
__device__ bool single_load_asm(const IrOp& o, const TuEnv& env) {
    uint32_t off = (uint32_t)o.imm, len = (uint32_t)(o.imm>>32);
    if (len > 512 || (uint64_t)off+len > env.asm_text_used || (o.aux & ~caller)) return false;
    const char* p = env.asm_text+off;
    uint32_t i=0;
    auto space = [&]() { while (i<len && (p[i]==' ' || p[i]=='\t' || p[i]=='\n' || p[i]==';')) ++i; };
    auto take = [&](const char* s) {
        uint32_t j=i;
        while (*s) if (j>=len || p[j++]!=*s++) return false;
        i=j; return true;
    };
    auto label = [&]() {
        space();
        if (i<len && p[i]>='0' && p[i]<='9') { ++i; if (!take(":")) return false; }
        space(); return true;
    };
    auto gp64 = [&]() -> int {
        if (take("%rax")) return RAX;
        if (take("%rcx")) return RCX;
        if (take("%rdx")) return RDX;
        if (take("%rsi")) return RSI;
        if (take("%rdi")) return RDI;
        if (take("%r8")) return R8;
        if (take("%r9")) return R9;
        if (take("%r10")) return R10;
        if (take("%r11")) return R11;
        return -1;
    };
    if (!label() || !take("mov")) return false;
    take("q"); space();
    if (!take("(")) return false;
    int base=gp64();
    if (base<0 || !take(")")) return false;
    space(); if (!take(",")) return false;
    space(); int dst=gp64();
    if (dst<0 || !label()) return false;
    if ((o.aux&(gp(base)|gp(dst)))!=(gp(base)|gp(dst))) return false;
    if (i==len) return true;
    if (!take(".pushsection")) return false;
    space(); if (!take("\"")) return false;
    while (i<len && (p[i]=='_' || p[i]=='.' || (p[i]>='a' && p[i]<='z'))) ++i;
    if (!take("\",\"a\"")) return false;
    space();
    while (i<len && (take(".balign ") || take(".long "))) {
        while (i<len && p[i]!='\n' && p[i]!=';') {
            char c = p[i++];
            if (!((c>='0' && c<='9') || c=='b' || c=='f' || c==' ' || c=='-' || c=='+' ||
                  c=='(' || c==')' || c=='.' || c=='\t' || c=='|' || c=='<' || c=='x')) return false;
        }
        space();
    }
    if (!take(".popsection")) return false;
    space(); return i==len;
}

__device__ bool Function::prepare(const TuEnv& env) {
    if (n<5 || p[0].op != IR_PUSH || p[0].r1 != RBP || p[1].op != IR_MOV_RR64 ||
        p[1].r1 != RBP || p[1].r2 != RSP || p[2].op != IR_PROLOGUE_SUB_RSP ||
        p[n-2].op != IR_LEAVE || p[n-1].op != IR_RET) return false;
    bool labels=false, illegal=false;
    for (uint32_t i=3+lane_id(); i<n-2; i+=32) {
        IrOp& o=p[i]; uint8_t k=o.op;
        has_dispatch|=k==IR_CASE;
        has_fp|=k>=IR_MOVSD_RR && k<=IR_CVTTSS2SI64;
        illegal|=(o.flags & 0x30) || k==IR_RAW_BYTES || k==IR_UD2 || k==IR_RET || k==IR_LEAVE ||
                 k==IR_PROLOGUE_SUB_RSP;
        if (k==IR_CLABEL) { labels=true; o.op=IR_NOP; continue; }
        illegal|=branch(k) && (o.imm<3 || o.imm>=n-1);
        if (k==IR_CALL_R64 || k==IR_CALL_SYM) {
            has_call=true;
            if (k==IR_CALL_SYM) {
                if (o.imm>=env.num_syms) { illegal=true; continue; }
                uint64_t h=env.syms[o.imm].name_hash;
                illegal|=h==fnv1a_hash("setjmp",6) || h==fnv1a_hash("_setjmp",7) ||
                         h==fnv1a_hash("__sigsetjmp",11) || h==fnv1a_hash("sigsetjmp",9);
                // A known scalar signature fixes the argument registers. The
                // unprototyped and variadic cases keep the full ABI mask.
                uint32_t tid=env.syms[o.imm].type_id;
                if (tid<env.num_types) {
                    const TypeRec& ft=env.types[tid];
                    if (ft.kind==TY_FUNC && !ft.is_variadic && ft.members_count && ft.members_count<=6 &&
                        ft.base<env.num_types && !ty_is_agg(env.types[ft.base])) {
                        const uint8_t args[]={RDI,RSI,RDX,RCX,R8,R9};
                        // The two SysV argument banks advance independently.
                        // RSP is always read: it also distinguishes a known
                        // all-XMM prototype from an unknown signature (zero).
                        unsigned mask=gp(RSP),ngp=0;
                        for (unsigned a=0; a<ft.members_count; ++a) {
                            const TypeRec& type=env.types[env.params[ft.members_start+a].type_id];
                            if (type.kind==TY_F32 || type.kind==TY_F64) continue;
                            if ((!ty_is_int(type) && type.kind!=TY_PTR) || type.size>8) { mask=0; break; }
                            unsigned reg=args[ngp++];
                            mask|=1u<<reg;
                            if (type.size==4) mask|=1u<<(16+reg);
                        }
                        o.aux=mask;
                    }
                }
            }
        }
        if (k==IR_INLINE_ASM) {
            illegal|=!(o.aux&O2_STRAIGHT_ASM) && !single_load_asm(o,env);
            has_asm=true;
        }
        illegal|=(k==IR_MOV_RR64 && o.r2==RBP) || (k==IR_SUB_RR64 && o.r1==RSP);
        illegal|=(has_a(k) && (gp(o.r1)&O2_CALLEE_REGS)) || (has_b(k) && (gp(o.r2)&O2_CALLEE_REGS));
    }
    has_call=__any_sync(warp,has_call);
    has_asm=__any_sync(warp,has_asm);
    has_dispatch=__any_sync(warp,has_dispatch);
    has_fp=__any_sync(warp,has_fp) && !(env.compile_flags&CF_KERNEL_MODEL);
    __syncwarp();
    if (__any_sync(warp,illegal || (labels && has_asm))) return false;
    return true;
}

// Staging slots for evaluated arguments have exactly one consumer. A later
// lexical scope may take the address of the same byte range, but cannot
// observe this lifetime. Match both markers in one basic block, so nested
// expressions, branching arguments and unmatched memcpy spills stay intact.
__device__ __noinline__ bool forward_arguments(Function& f) {
    unsigned lane=lane_id();
    bool marked=false;
    for (unsigned i=3+lane; i<f.n-2; i+=32)
        marked|=f.p[i].op==IR_MOV_MR64 && f.p[i].aux==O2_ARG_SLOT;
    if (!__any_sync(warp,marked)) return true;
    if (!f.analyze(false)) return false;
    for (unsigned b=lane; b<f.blocks; b+=32) {
        unsigned stop=f.ws->begin[b+1];
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]); i<stop; ++i) {
            IrOp& a=f.p[i];
            if (a.op!=IR_MOV_MR64 || a.r1!=RBP || a.aux!=O2_ARG_SLOT) continue;
            Mask free=caller&~f.live[i], same=gp(a.r2);
            for (unsigned j=i+1; j<stop && j-i<=192 && (free|same); ++j) {
                IrOp& o=f.p[j];
                if (o.op==IR_NOP) continue;
                if (o.op==IR_INLINE_ASM || o.op==IR_ASM_BARRIER) break;
                if ((int32_t)o.imm==(int32_t)a.imm && ((o.r2==RBP && (load(o.op) || o.op==IR_LEA)) ||
                    (o.r1==RBP && store(o.op)))) {
                    if (o.op!=IR_MOV_RM64 || o.aux!=O2_ARG_SLOT) break;
                    if (free&gp(o.r1)) free=gp(o.r1);
                    uint8_t r=__ffsll(same ? same : free)-1;
                    a={(uint8_t)(same?IR_NOP:IR_MOV_RR64),r,a.r2,a.flags,0,0};
                    o={(uint8_t)(r==o.r1?IR_NOP:IR_MOV_RR64),o.r1,r,o.flags,0,0};
                    for (unsigned t=i; t<j; ++t) f.live[t]|=gp(r);
                    break;
                }
                Effect e=effect(o);
                free&=~(e.use|e.def); same&=~e.def;
            }
        }
    }
    __syncwarp();
    return true;
}

__device__ inline unsigned mem_width(uint8_t k) {
    if (k==IR_MOV_RM64 || k==IR_MOV_MR64 || k==IR_MOVSD_XM || k==IR_MOVSD_MX) return 8;
    if (k==IR_MOV_MR16 || k==IR_MOVZX_RM16 || k==IR_MOVSX_RM16) return 2;
    if (k==IR_MOV_MR8 || k==IR_MOVZX_RM8 || k==IR_MOVSX_RM8) return 1;
    return 4;
}

// A frame address can have several short-lived register copies.
// Try the entire closed use chain before rewriting any one dereference. Keep
// the original escape classification until all access widths are rescanned.
__device__ __noinline__ bool expose_fields(Function& f, bool allocated=false) {
    bool changed=false;
    for (unsigned b=lane_id(); b<f.blocks; b+=32) {
        unsigned stop=f.ws->begin[b+1];
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]); i<stop; ++i) {
            IrOp& base=f.p[i];
            if (base.op!=IR_LEA || base.r2!=RBP || base.r1==R11 || (stack&gp(base.r1)) ||
                !base.aux || base.aux>4096 || (int64_t)base.imm>-(int64_t)base.aux) continue;
            unsigned end=0;
            Mask aliases=gp(base.r1);
            int64_t off=0;
            for (unsigned j=i+1; j<stop && j-i<=192; ++j) {
                const IrOp& o=f.p[j];
                if (o.op==IR_NOP) continue;
                if (branch(o.op) || o.op==IR_CALL_SYM || o.op==IR_CALL_R64 ||
                    o.op==IR_INLINE_ASM || o.op==IR_ASM_BARRIER) break;
                Effect e=effect(o);
                if (e.use&aliases) {
                    if (o.op==IR_MOV_RR64 && !(gp(o.r1)&stack)) { aliases|=gp(o.r1); continue; }
                    if ((o.op==IR_ADD_RI64 || o.op==IR_SUB_RI64) && aliases==gp(o.r1) && !(f.live[j]&flags)) {
                        off+=o.op==IR_ADD_RI64 ? (int32_t)o.imm : -(int64_t)(int32_t)o.imm;
                        continue;
                    }
                    bool alu=allocated && o.op==IR_XMEM && !index_tag(o) && rr((uint8_t)o.aux) && !(gp(o.r1)&aliases);
                    bool rd=(load(o.op)||sse_load(o.op)||alu) && (gp(o.r2)&aliases);
                    bool wr=(sse_store(o.op) || (store(o.op) && !(gp(o.r2)&aliases))) && (gp(o.r1)&aliases);
                    if (!rd && !wr) break;
                    int64_t addr=off+(int32_t)o.imm;
                    unsigned width=alu ? ((uint8_t)o.aux>=IR_ADD_RR32 ? 4 : 8) : mem_width(o.op);
                    if (addr<0 || addr+width>base.aux) break;
                    if (!(aliases&~e.def&f.live[j])) { end=j; break; }
                }
                aliases&=~e.def;
                if (!aliases) break;
            }
            if (!end) continue;
            aliases=gp(base.r1);
            uint64_t disp=base.imm;
            for (unsigned j=i+1; j<=end; ++j) {
                IrOp& o=f.p[j];
                Effect e=effect(o);
                if (e.use&aliases) {
                    if (o.op==IR_MOV_RR64) { aliases|=gp(o.r1); o.op=IR_NOP; continue; }
                    if (o.op==IR_ADD_RI64 || o.op==IR_SUB_RI64) {
                        disp+=o.op==IR_ADD_RI64 ? o.imm : -o.imm; o.op=IR_NOP; continue;
                    }
                    if (load(o.op) || sse_load(o.op) || o.op==IR_XMEM) o.r2=RBP; else o.r1=RBP;
                    o.imm+=disp;
                }
                aliases&=~e.def;
            }
            base.op=IR_NOP; changed=true;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Different lifetimes can reuse an aligned home at different widths.
// A 32-bit write is promotable iff no later read observes stale high bits
// before the next full definition, on either successor of any branch.
__device__ bool separate_halves(Function& f, unsigned cap) {
    unsigned lane=lane_id();
    unsigned* widths=f.ws->busy;
    for (unsigned base=0; base<cap; base+=64) {
        Mask mixed=0;
        for (unsigned s=lane; s<64 && base+s<cap; s+=32)
            if (widths[base+s]==12) mixed|=gp(s);
        mixed=warp_union(mixed);
        if (!mixed) continue;
        if (!f.analyze(false,mixed,false,base)) return false;
        Mask unsafe=0;
        for (unsigned i=3+lane; i<f.n-2; i+=32) {
            const IrOp& o=f.p[i];
            int d=(int32_t)o.imm;
            if (o.op!=IR_MOV_MR32 || o.r1!=RBP || d>=0 || (d&7)) continue;
            unsigned s=(-1-d)/8-base;
            if (s<64) unsafe|=f.live[i]&gp(s);
        }
        mixed&=~warp_union(unsafe);
        for (unsigned s=lane; s<64; s+=32) if (mixed&gp(s)) widths[base+s]=8;
        __syncwarp();
    }
    return true;
}

// Estimate pressure benefits from the innermost backedge covering each
// block. A switch table is not a loop. Favor short cycles, not broad
// regions with unrelated exits. Reuse gen only after a completed solve.
__device__ __noinline__ unsigned* loop_weights(Function& f) {
    unsigned lane=lane_id();
    unsigned* weight=reinterpret_cast<unsigned*>(f.ws->gen);
    for (unsigned b=lane;b<f.blocks;b+=32) weight[b]=1;
    __syncwarp();
    for (unsigned b=lane;b<f.blocks;b+=32) {
        unsigned end=f.ws->begin[b+1]-1;
        const IrOp& back=f.p[end];
        if ((back.op!=IR_JMP && back.op!=IR_JCC) || back.imm>=end) continue;
        unsigned head=f.ws->block[back.imm];
        if (b-head>256) continue;
        unsigned w=b-head<8 ? 32 : b-head<32 ? 8 : 2;
        for (unsigned t=head;t<=b;++t) atomicMax(weight+t,w);
        // Do not let a long side path dominate the high-frequency latch.
        // Follow forward shortcuts only if the resulting trace really does
        // reach the backedge. This is a priority hint, not a CFG rewrite.
        if (b-head<8 || f.has_dispatch) continue;
        for (unsigned pass=0;pass<2;++pass) {
            unsigned t=head, hops=0;
            while (t<b && ++hops<=24) {
                const IrOp& o=f.p[f.ws->begin[t+1]-1];
                if (pass) atomicMax(weight+t,32u);
                if (o.op==IR_JMP || o.op==IR_JCC) {
                    unsigned dst=f.ws->block[o.imm];
                    if (dst>t && dst<=b) { t=dst; continue; }
                    if (o.op==IR_JMP) break;
                }
                ++t;
            }
            if (t!=b) break;
            if (pass) atomicMax(weight+b,32u);
        }
    }
    __syncwarp();
    return weight;
}

__device__ inline bool signed32(uint64_t x) { return (uint64_t)(int64_t)(int32_t)x==x; }
#include "gpu_opt_vec.cuh"

__device__ bool align_calls(Function& f);

// Slot identity is the exact byte range, not just the frame displacement.
// OR the widths of all accesses; bit 8 marks overlap, volatile or escape.
__device__ bool Function::promote() {
    unsigned cap=slot_cap();
    unsigned lane=lane_id();
    if (!partition() || !forward_arguments(*this) || !analyze(false)) return false;
    if (has_fp && !has_asm) {
        float_stack(*this);
        if (has_call) {
            if (result_slots(*this) && !analyze(false)) return false;
            // Open spill/restore holes on each side of a call before XMM
            // coloring, rather than after the opportunity has passed.
            if (align_calls(*this) && !analyze(false)) return false;
        }
    }
    expose_fields(*this);
    for (unsigned b=lane; b<blocks; b+=32) {
        for (unsigned i=max(3u,(unsigned)ws->begin[b]); i+1<ws->begin[b+1]; ++i) {
            IrOp& a=p[i]; IrOp& m=p[i+1];
            if (a.op==IR_PUSH && m.op==IR_MOV_RM64 && m.r2==RSP && !m.imm &&
                a.r1==m.r1 && a.r1!=RSP) m.op=IR_NOP;
        }
    }
    __syncwarp();
    // Bottom-up slot selection never changes storage for a spilled range.
    unsigned* widths=ws->busy;
    unsigned* first=widths+cap;
    unsigned* assigned=first+cap;
    unsigned* refs=assigned+cap;
    for (unsigned i=lane; i<cap; i+=32) {
        widths[i]=0; first[i]=n; assigned[i]=0; refs[i]=0;
    }
    __syncwarp();
    bool invalid=false;
    for (unsigned i=3+lane; i<n-2; i+=32) {
        IrOp& o = p[i]; uint8_t k=o.op;
        if (!((store(k)||sse_store(k)) ? o.r1==RBP : (load(k)||sse_load(k)||k==IR_LEA) && o.r2==RBP)) continue;
        int64_t d = (int32_t)o.imm;
        if (d>=0) continue;
        uint32_t bytes=k==IR_LEA ? o.aux : mem_width(k);
        if (!bytes || d+bytes>0) { invalid=true; continue; }
        unsigned hi=(uint32_t)(-d-1)/8, lo=(uint32_t)(-d-bytes)/8;
        if (lo>=cap) continue;
        if (has_fp && !has_asm && !(d&7) && (k==IR_MOVSD_XM || k==IR_MOVSD_MX)) {
            atomicOr(widths+lo,512u);
        } else if ((d&7) || k==IR_LEA || sse_load(k) || sse_store(k) || hi!=lo) {
            for (unsigned s=lo; s<=hi && s<cap; ++s) atomicOr(widths+s,256u);
        } else {
            atomicOr(widths+lo,bytes);
            if (store(k)) atomicOr(assigned+lo,bytes);
            atomicMin(first+lo,i);
            atomicAdd(refs+lo,1u);
        }
    }
    __syncwarp();
    if (__any_sync(warp,invalid)) return false;
    if (has_fp && !has_asm && !promote_doubles(*this,cap)) return false;
    // All stores must fully define every byte that can be read. This is
    // distinct from the mixed dword/qword partial-write case below.
    for (unsigned s=lane; s<cap; s+=32) {
        unsigned writes=assigned[s];
        if ((writes==8 || writes==4) && widths[s]<2*writes) widths[s]=writes;
        assigned[s]=0;
    }
    __syncwarp();
    if (!separate_halves(*this,cap)) return false;
    // Keep width information intact for block-local reload forwarding.
    // Rank by use count only if the candidate set exceeds the mask size.
    unsigned candidates=0;
    for (unsigned s=lane; s<cap; s+=32) {
        if (widths[s]>8 || __popc(widths[s])!=1) refs[s]=0;
        candidates+=refs[s]!=0;
    }
    auto total=[](unsigned v) {
#if __CUDA_ARCH__ >= 800
        return __reduce_add_sync(warp,v);
#else
        for (unsigned d=16;d;d>>=1) v+=__shfl_xor_sync(warp,v,d);
        return v;
#endif
    };
    candidates=total(candidates);
    __syncwarp();
    if (max_slots && candidates>max_slots) {
        // Select from the same loop-weighted costs used by coloring; raw
        // counts remain intact for proving that a store has no other users.
        unsigned* scores=refs;
        if (n>OPT_OPS && !has_dispatch) {
            unsigned* weights=loop_weights(*this);
            scores=reinterpret_cast<unsigned*>(ws->propagate_mask);
            for (unsigned s=lane;s<cap;s+=32) scores[s]=0;
            __syncwarp();
            // One-block, one-use staging slots can be forwarded before
            // coloring. Reserve the limited global names for real ranges.
            unsigned* remote=scores+cap;
            for (unsigned s=lane;s<cap;s+=32) remote[s]=0;
            __syncwarp();
            for (unsigned i=lane+3;i<n-2;i+=32) {
                const IrOp& o=p[i];
                if (load(o.op) ? o.r2!=RBP : !store(o.op) || o.r1!=RBP) continue;
                if (o.imm<-(uint64_t)(8*cap) || (o.imm&7)) continue;
                unsigned s=(-o.imm-1)/8;
                if (!refs[s]) continue;
                atomicAdd(scores+s,weights[ws->block[i]]);
                if (ws->block[i]!=ws->block[first[s]]) atomicOr(remote+s,1u);
            }
            __syncwarp();
            for (unsigned s=lane;s<cap;s+=32) {
                if (!remote[s]) scores[s]=1+(scores[s]>>4);
                if (!refs[s]) scores[s]=0;
            }
            __syncwarp();
        }
        // Select the exact Kth score with warp sums instead of ranking
        // every slot against the whole frame. A reference weighs at most
        // 32; break ties at the cutoff in increasing displacement order.
        unsigned cut=0;
        for (unsigned bit=1u<<(31-__clz(n*32));bit;bit>>=1) {
            unsigned probe=cut|bit, above=0;
            for (unsigned s=lane;s<cap;s+=32) above+=scores[s]>=probe;
            if (total(above)>=max_slots) cut=probe;
        }
        unsigned above=0;
        for (unsigned s=lane;s<cap;s+=32) above+=scores[s]>cut;
        unsigned rank=total(above);
        for (unsigned base=0;base<cap;base+=32) {
            unsigned s=base+lane, score=scores[s];
            unsigned equal=__ballot_sync(warp,score==cut);
            if (score<cut || (score==cut && rank+__popc(equal&((1u<<lane)-1))>=max_slots)) first[s]=n;
            rank+=__popc(equal);
        }
        __syncwarp();
    }
    if (n>OPT_OPS && max_slots && candidates) {
        // Number only the winning homes, still in original first-use order.
        // A sparse frame need not re-read the entire IR to find these <=39.
        unsigned* keys=reinterpret_cast<unsigned*>(ws->propagate_mask);
        unsigned count=0;
        for (unsigned base=0;base<cap;base+=32) {
            unsigned s=base+lane;
            bool keep=refs[s] && first[s]<n;
            unsigned set=__ballot_sync(warp,keep);
            if (keep) keys[count+__popc(set&((1u<<lane)-1))]=first[s]*cap+s;
            count+=__popc(set);
        }
        __syncwarp();
        unsigned a=lane<count ? keys[lane] : ~0u;
        unsigned b=lane+32<count ? keys[lane+32] : ~0u;
        unsigned va=first_var, vb=first_var;
        for (unsigned t=0;t<count;++t) {
            unsigned key=__shfl_sync(warp,t<32 ? a : b,t&31);
            va+=key<a; vb+=key<b;
        }
        auto assign=[&](unsigned key,unsigned v) {
            if (key==~0u || (spills&gp(v))) return;
            unsigned s=key&(cap-1);
            assigned[s]=v;
            if (widths[s]<8) narrow_slots|=gp(v);
        };
        assign(a,va); assign(b,vb);
    } else if (max_slots && candidates) {
        unsigned next_var=first_var;
        for (unsigned base=3; base<n-2 && next_var<stack_base; base+=32) {
            unsigned i=base+lane, slot=cap;
            if (i<n-2) {
                int32_t d=(int32_t)p[i].imm;
                if (d<0 && d>=-(int)(8*cap)) slot=(-d-1)/8;
            }
            unsigned width=slot<cap?widths[slot]:0;
            bool claim=slot<cap && first[slot]==i && width<=8 && __popc(width)==1;
            unsigned ballot=__ballot_sync(warp,claim);
            unsigned v=next_var+__popc(ballot&((1u<<lane)-1));
            if (claim && v<stack_base && !(spills&gp(v))) {
                assigned[slot]=v;
                if (width<8) narrow_slots|=gp(v);
            }
            next_var+=__popc(ballot);
        }
    }
    narrow_slots=warp_union(narrow_slots);
    __syncwarp();
    // Last-use counts drive the coloring order only under pressure. The
    // expression-stack temporaries have no natural spill location.
    for (unsigned s=lane; s<cap; s+=32)
        if (assigned[s]) first[assigned[s]]=refs[s];
    __syncwarp();
    for (unsigned i=3+lane; i<n-2; i+=32) {
        IrOp& o=p[i]; uint8_t k=o.op;
        if (!(store(k) ? o.r1 == RBP : load(k) && o.r2 == RBP)) continue;
        int64_t d=(int32_t)o.imm;
        if (d>=0 || d<-(int64_t)(cap*8)) continue;
        uint32_t s=(uint32_t)(-d-1)/8;
        uint8_t v=assigned[s];
        if (!v) continue;
        uint8_t op=IR_MOV_RR64;
        if (store(k)) {
            if (k == IR_MOV_MR32) op=IR_MOV_RR32;
            else if (widths[s] == 1) op=IR_MOVZX_RR8;
            else if (widths[s] == 2) op=IR_MOVZX_RR16;
            o={op,v,o.r2,o.flags,0,o.imm};
        } else {
            if (widths[s]!=mem_width(k) || k==IR_MOVSXD_RM || k==IR_MOVSX_RM8 || k==IR_MOVSX_RM16)
                op=reload_op(k);
            o={op,o.r1,v,o.flags,0,o.imm};
        }
    }
    __syncwarp();
    // Each block owns its expression stack. A push that crosses the block
    // boundary stays real, paired inner temporaries become virtual registers.
    for (unsigned b=lane; b<blocks; b+=32) {
        uint32_t pushed[8]; unsigned depth=0;
        for (unsigned i=max(3u,(unsigned)ws->begin[b]); i<ws->begin[b+1]; ++i) {
            IrOp& o=p[i]; uint8_t k=o.op;
            if (o.flags) depth=0;
            if (k == IR_PUSH && o.r1 != RSP && o.r1 != RBP) {
                if (depth==8) depth=0;
                pushed[depth++]=i;
            } else if (k == IR_POP && o.r1 != RSP && o.r1 != RBP && depth) {
                IrOp& a=p[pushed[--depth]];
                uint8_t v=stack_base+depth;
                a={IR_MOV_RR64,v,a.r1,a.flags,0,0};
                o={IR_MOV_RR64,o.r1,v,o.flags,0,0};
            } else if (branch(k) || k == IR_CALL_SYM || k == IR_CALL_R64 || k == IR_INLINE_ASM ||
                       k == IR_ASM_BARRIER || (has_a(k) && o.r1==RSP) || (has_b(k) && o.r2==RSP)) depth=0;
        }
    }
    __syncwarp();
    return true;
}

__device__ inline uint8_t immediate_op(uint8_t k, uint64_t x) {
    if ((k < IR_ADD_RR32 || k > IR_CMP_RR32) && !signed32(x)) return IR_NOP;
    switch (k) {
        case IR_ADD_RR64: return IR_ADD_RI64; case IR_ADD_RR32: return IR_ADD_RI32;
        case IR_SUB_RR64: return IR_SUB_RI64; case IR_SUB_RR32: return IR_SUB_RI32;
        case IR_AND_RR64: return IR_AND_RI64; case IR_AND_RR32: return IR_AND_RI32;
        case IR_OR_RR64: return IR_OR_RI64; case IR_OR_RR32: return IR_OR_RI32;
        case IR_XOR_RR64: return IR_XOR_RI64; case IR_XOR_RR32: return IR_XOR_RI32;
        case IR_CMP_RR64: return IR_CMP_RI64; case IR_CMP_RR32: return IR_CMP_RI32;
        case IR_IMUL_RR64: return IR_IMUL_RRI64;
        default: return IR_NOP;
    }
}

__device__ bool fold(uint8_t k, uint64_t& x, uint64_t y) {
    switch (k) {
        case IR_ADD_RI64: case IR_ADD_RI32: x+=y; break;
        case IR_IMUL_RRI64: x*=(uint64_t)(int64_t)(int32_t)y; break;
        case IR_SUB_RI64: case IR_SUB_RI32: x-=y; break;
        case IR_AND_RI64: case IR_AND_RI32: x&=y; break;
        case IR_OR_RI64: case IR_OR_RI32: x|=y; break;
        case IR_XOR_RI64: case IR_XOR_RI32: x^=y; break;
        case IR_SHL_I64: x<<=y&63; break;
        case IR_SHR_I64: x>>=y&63; break;
        case IR_SAR_I64: x=(int64_t)x>>(y&63); break;
        case IR_NEG64: case IR_NEG32: x=0ull-x; break;
        case IR_NOT64: case IR_NOT32: x=~x; break;
        case IR_MOVSXD_RR: x=(uint64_t)(int64_t)(int32_t)x; break;
        case IR_MOVZX_RR8: x=(uint8_t)x; break;
        case IR_MOVZX_RR16: x=(uint16_t)x; break;
        case IR_MOVSX_RR8: x=(uint64_t)(int64_t)(int8_t)x; break;
        case IR_MOVSX_RR16: x=(uint64_t)(int64_t)(int16_t)x; break;
        case IR_MOV_RR64: case IR_MOV_RR32: break;
        default: return false;
    }
    if (writes32(k)) x=(uint32_t)x;
    return true;
}

// Only a relational consumer with dead outgoing flags can have its
// operands swapped. Signed and unsigned predicates have different codes.
__device__ inline int exchange_cc(unsigned cc) {
    if (cc==CC_E || cc==CC_NE) return cc;
    if (cc==CC_L || cc==CC_GE || cc==CC_LE || cc==CC_G) return cc^3;
    if (cc==CC_B || cc==CC_AE || cc==CC_BE || cc==CC_A) return cc^5;
    return -1;
}

// Track one preferred representative per copy. Invalidate all dependent
// copies on a write. Only rewrite source fields, never an implicit operand.
__device__ __noinline__ bool Function::propagate(uint32_t first, uint32_t stop) {
    uint8_t source[63]; uint64_t value[63];
    Mask aliases=0, known=0, zero=narrow_slots;
    bool changed=false;
    for (uint32_t i=first; i<stop; ++i) {
        IrOp& o=p[i]; uint8_t k=o.op;
        if (k==IR_NOP) continue;
        if (branch(k) || k==IR_CALL_SYM || k==IR_CALL_R64 || k==IR_INLINE_ASM || k==IR_ASM_BARRIER) {
            known=aliases=0; zero=narrow_slots; continue;
        }
        bool replace_a=cmp(k) || store(k) || sse_store(k) || k==IR_PUSH || (k==IR_XMEM && store((uint8_t)o.aux));
        if (replace_a && (aliases&gp(o.r1))) { o.r1=source[o.r1]; changed=true; }
        if (has_b(k) && k != IR_SETCC && (aliases&gp(o.r2))) { o.r2=source[o.r2]; changed=true; }
        if (k==IR_XMEM && index_tag(o) && (aliases&gp(index_tag(o)-1))) {
            uint32_t r=source[index_tag(o)-1];
            o.aux=(o.aux&0xe0ffu)|((r+1)<<(o.aux>>16 ? 16 : 8));
            changed=true;
        }
        uint8_t a=o.r1, b=o.r2;
        if (k==IR_XMEM && index_tag(o) && (known&gp(index_tag(o)-1))) {
            uint64_t off=o.imm+(value[index_tag(o)-1]<<((o.aux>>13)&3));
            if (signed32(off)) {
                o.imm=off; o.aux&=255u;
                if (load(o.aux)) o.op=k=o.aux;
                else if (o.aux==IR_LEA && b!=RBP) { o.op=k=IR_LEA; o.aux=0; }
                changed=true;
            }
        }
        if (k==IR_LEA && !o.imm && !(gp(b)&stack) && !o.aux) {
            o.op=k=IR_MOV_RR64; changed=true;
        }
        Mask am=gp(a), bm=gp(b);
        if (k==IR_MOV_RR32 && (zero&bm)) { o.op=k=IR_MOV_RR64; changed=true; }
        if (k==IR_MOV_RR64 && (a==b || ((aliases&am) && source[a]==b))) {
            o.op=IR_NOP; changed=true; continue;
        }
        if (k==IR_IMUL_RR32 && (known&bm) && !(live[i]&flags)) {
            uint32_t v=value[b];
            if (v && !(v&(v-1))) {
                o={v==1 ? IR_MOV_RR32 : IR_SHL_I32,a,(uint8_t)(v==1 ? a : __ffs(v)-1),o.flags,0,0};
                k=o.op; changed=true;
            }
        }
        // Low 32 bits of a product are independent of the sign and high
        // halves. Keep the zero extension explicit until demand analysis.
        if (k==IR_IMUL_RR32 && (known&bm) && !(live[i]&flags) && i>first &&
            copy(p[i-1].op) && p[i-1].r1==a && !o.flags) {
            // A preceding dword copy can be absorbed too: only the low half
            // of the scaled value is consumed by the new zero extension.
            IrOp& prev=p[i-1];
            prev={IR_IMUL_RRI64,a,prev.r2,prev.flags,0,(uint64_t)(int64_t)(int32_t)value[b]};
            o={IR_MOV_RR32,a,a,0,0,0}; k=o.op;
            known&=~am; zero&=~am;
        }
        if (k==IR_IMUL_RR32 && (known&bm) && !(live[i]&flags) && i+1<stop && p[i+1].op==IR_NOP) {
            uint64_t mult=(uint64_t)(int64_t)(int32_t)value[b];
            o={IR_IMUL_RRI64,a,a,o.flags,0,mult}; k=o.op;
            p[i+1]={IR_MOV_RR32,a,a,0,0,0}; changed=true;
        }
        if ((k==IR_CMP_RR32 || k==IR_CMP_RR64) && (known&am) && !(known&bm) &&
            (k==IR_CMP_RR32 || signed32(value[a]))) {
            unsigned j=next(i);
            if (j<stop && (p[j].op==IR_JCC || p[j].op==IR_SETCC) && !(live[j]&flags)) {
                int cc=exchange_cc(p[j].r1);
                if (cc>=0) {
                    p[j].r1=cc;
                    o={k==IR_CMP_RR32 ? IR_CMP_RI32 : IR_CMP_RI64,b,0,o.flags,0,
                        (uint64_t)(int64_t)(int32_t)value[a]};
                    changed=true; continue;
                }
            }
        }
        if ((rr(k)||k==IR_IMUL_RR64) && (known&bm)) {
            uint64_t v=value[b];
            uint8_t op=immediate_op(k,v);
            if (op) {
                o={op,a,(uint8_t)(op==IR_IMUL_RRI64 ? a : 0),o.flags,0,(uint64_t)(int64_t)(int32_t)v};
                k=op; changed=true;
            }
        }
        if (k>=IR_SHL_CL64 && k<=IR_SAR_CL64 && (known&gp(RCX))) {
            o.r2=(uint8_t)(value[RCX]&63); o.op=k=IR_SHL_I64+(k-IR_SHL_CL64); changed=true;
        }
        if (k>=IR_SHL_CL32 && k<=IR_SAR_CL32 && (known&gp(RCX)) && (value[RCX]&31)) {
            o.r2=(uint8_t)(value[RCX]&31); o.op=k=IR_SHL_I32+(k-IR_SHL_CL32); changed=true;
        }
        if ((k==IR_DIV32 || k==IR_DIV64) && (known&am) && !(live[i]&flags) && i>first) {
            uint64_t v=k==IR_DIV32 ? (uint32_t)value[a] : value[a];
            uint32_t prev=i-1;
            while (prev>first && p[prev].op==IR_NOP && !p[prev].flags) --prev;
            IrOp& high=p[prev];
            if (v && !(v&(v-1)) && high.r1==RDX && a!=RDX &&
                ((imm(high.op) && !high.imm) || (high.op==IR_XOR_RR32 && high.r2==RDX))) {
                if (!(live[i]&gp(RDX))) {
                    high={k==IR_DIV32 ? (uint8_t)IR_MOV_RR32 : (uint8_t)IR_NOP,RAX,RAX,high.flags,0,0};
                    o={IR_SHR_I64,RAX,(uint8_t)(__ffsll(v)-1),0,0,0};
                    changed=true; aliases=known=0; zero=narrow_slots; continue;
                }
                if (!(live[i]&gp(RAX)) && signed32(v-1)) {
                    high={IR_MOV_RR64,RDX,RAX,high.flags,0,0};
                    o={IR_AND_RI64,RDX,0,0,0,v-1};
                    changed=true; aliases=known=0; zero=narrow_slots; continue;
                }
            }
        }
        bool from_b=copy(k)||ext(k)||k==IR_IMUL_RRI64;
        uint8_t input=from_b ? o.r2 : a;
        if (pure(k) && (known&gp(input)) && !(live[i]&flags)) {
            uint64_t x=value[input];
            if (fold(k,x,shift(k) ? o.r2 : o.imm)) {
                o={IR_MOV_RI64,a,0,o.flags,0,x}; k=o.op; changed=true;
            }
        }
        Effect e=effect(o);
        Mask kill=e.def&~flags;
        if (!kill) continue;
        aliases &= ~kill; known &= ~kill; zero &= ~kill;
        for (Mask m=aliases; m; m&=m-1) {
            uint8_t r=__ffsll(m)-1;
            if (gp(source[r])&kill) aliases &= ~gp(r);
        }
        if (imm(k)) {
            value[a]=o.imm; known|=am;
            if (o.imm<=UINT32_MAX) zero|=am;
        } else if (k==IR_MOV_RR64 && a!=b && !((am|bm)&stack)) {
            source[a]=b; aliases|=am;
            if (known&bm) { value[a]=value[b]; known|=am; }
            if (zero&bm) zero|=am;
        } else if (k==IR_XOR_RR32 && a==b) {
            known|=am; value[a]=0; zero|=am;
        } else if (k==IR_SETCC) zero|=bm;
        if (writes32(k)) zero|=am;
    }
    return changed;
}

// This pass can extend live ranges. Run before, not inside, the rewrites
// which require fresh last-use information.
__device__ bool fold_offsets(Function& f, unsigned lo, unsigned hi) {
    bool changed=false;
    IrOp* p=f.p;
    for (unsigned i=lo; i<hi; ++i) {
        IrOp& a=p[i]; uint8_t k=a.op;
        if (k!=IR_MOV_RR64) continue;
        unsigned j=f.next(i);
        while (j<hi && j-i<24 && !(effect(p[j]).def&(gp(a.r1)|gp(a.r2))) &&
               p[j].op!=IR_INLINE_ASM && p[j].op!=IR_ASM_BARRIER && p[j].op!=IR_CALL_SYM &&
               p[j].op!=IR_CALL_R64) j=f.next(j);
        if (j>=hi) continue;
        IrOp& b=p[j]; uint8_t m=b.op; Mask d=gp(a.r1);
        // Keep an adjusted pointer as base + signed displacement until the
        // base is overwritten. Do not move a load or store past anything.
        if ((m==IR_ADD_RI64 || m==IR_SUB_RI64) && b.r1==a.r1 &&
            a.r1!=a.r2 && !((d|gp(a.r2))&stack) && !(f.live[j]&flags)) {
            uint64_t offset=m==IR_ADD_RI64 ? b.imm : 0-b.imm;
            if (signed32(offset)) {
                Mask addresses=d;
                for (uint32_t u=j+1; u<hi && u-i<=48; ++u) {
                    IrOp& o=p[u];
                    if (o.op==IR_CALL_SYM || o.op==IR_CALL_R64 || o.op==IR_ASM_BARRIER || o.op==IR_INLINE_ASM) break;
                    bool ld=(load(o.op)||sse_load(o.op)||o.op==IR_XMEM) && (addresses&gp(o.r2));
                    bool st=(store(o.op)||sse_store(o.op)) && (addresses&gp(o.r1));
                    if ((ld||st) && signed32(o.imm+offset)) {
                        if (ld) o.r2=a.r2; else o.r1=a.r2;
                        o.imm+=offset; changed=true;
                    }
                    Effect e=effect(o);
                    bool alias=o.op==IR_MOV_RR64 && (addresses&gp(o.r2));
                    addresses&=~e.def;
                    if (alias) addresses|=gp(o.r1);
                    if (!addresses || (e.def&gp(a.r2))) break;
                }
            }
        }
    }
    return changed;
}

// Only the low word of a GP value matters if every use up to its next
// definition consumes at most 32 bits. Exit liveness and unknown consumers
// require all 64 bits. Preserve every memory access and its width.
__device__ bool trim_extensions(Function& f, unsigned lo, unsigned hi, bool selected=false) {
    Mask wide=f.live[hi-1];
    bool changed=false;
    for (unsigned i=hi; i-->lo;) {
        IrOp& o=f.p[i]; uint8_t k=o.op;
        if (k==IR_NOP) continue;
        Mask a=gp(o.r1), b=gp(o.r2);
        bool low=!(wide&a);
        // Low halves of modular arithmetic are independent of high input
        // bits. A 32-bit destination also provides the otherwise separate
        // zero extension. Keep the full instruction for every flags user.
        if (selected && low && !(f.live[i]&flags) && !(a&stack)) {
            if (k>=IR_ADD_RR64 && k<=IR_XOR_RR64) o.op=k+IR_ADD_RR32-IR_ADD_RR64;
            else if (k>=IR_ADD_RI64 && k<=IR_XOR_RI64) o.op=k+IR_ADD_RI32-IR_ADD_RI64;
            else if (k==IR_IMUL_RR64) o.op=IR_IMUL_RR32;
            else if (k==IR_NEG64 || k==IR_NOT64) o.op=k+IR_NEG32-IR_NEG64;
            else if (k==IR_SHL_I64 && o.r2 && o.r2<32) o.op=IR_SHL_I32;
            changed|=o.op!=k;
        }
        if (low && (k==IR_MOVSXD_RR || k==IR_MOV_RR32) && !((a|b)&stack)) {
            o.op=o.r1==o.r2 ? IR_NOP : IR_MOV_RR64;
            changed=true;
        } else if (low && k==IR_MOVSXD_RM) {
            o.op=IR_MOV_RM32; changed=true;
        }
        Effect e=effect(o);
        Mask read=high_inputs(o,e.use,f.narrow_result);
        if (k==IR_MOV_RR32 || (k==IR_MOV_RR64 && low)) read=0;
        wide=(wide&~e.def)|read;
    }
    return changed;
}

// Combine boolean materialization chains and branch-over-jump diamonds.
__device__ inline bool zero_cc(uint8_t cc) { return cc==CC_E || cc==CC_NE; }

// Private frame slots may be shared between disjoint inlined bodies. Keep
// a block-local value cache, invalidated on every write, even if the slot
// could not be promoted. A narrower read may use only bytes written by
// the last matching store. x86 places the low bytes at the lowest address.
__device__ __noinline__ bool forward_constants(Function& f, unsigned lo, unsigned end) {
    unsigned cap=f.slot_cap();
    const unsigned* widths=f.ws->busy;
    unsigned cached[16];
    unsigned valid=0;
    bool changed=false;
    for (unsigned i=lo; i<end; ++i) {
        IrOp& o=f.p[i];
        if (o.op==IR_INLINE_ASM || o.op==IR_ASM_BARRIER) valid=0;
        if ((load(o.op) ? o.r2!=RBP : !store(o.op) || o.r1!=RBP) || (o.imm&7) ||
            o.imm<-(uint64_t)(8*cap)) continue;
        unsigned s=(-o.imm-1)/8;
        if (widths[s]&256u) continue;
        unsigned key=s%16;
        if (store(o.op)) {
            valid&=~(1u<<key);
            for (unsigned j=i; j>lo && i-j<32;) {
                const IrOp& a=f.p[--j];
                if (!(effect(a).def&gp(o.r2))) continue;
                if (imm(a.op) && a.imm<65536) {
                    cached[key]=(s<<20)|(mem_width(o.op)<<16)|unsigned(a.imm);
                    valid|=1u<<key;
                }
                break;
            }
        } else if ((valid&(1u<<key)) && (cached[key]>>20)==s &&
                   ((cached[key]>>16)&15)>=mem_width(o.op)) {
            uint64_t v=cached[key]&65535;
            if (o.op==IR_MOVZX_RM8) v=(uint8_t)v;
            if (o.op==IR_MOVSX_RM8) v=(int64_t)(int8_t)v;
            if (o.op==IR_MOVSX_RM16) v=(int64_t)(int16_t)v;
            if (!v && (f.live[i]&flags)) continue;
            o={IR_MOV_RI64,o.r1,0,o.flags,0,v};
            changed=true;
        }
    }
    return changed;
}

// Find private homes and virtual locals whose definitions all agree. A
// constant is usable only on paths that definitely crossed an initializer.
// Propagate the complementary fact (may be uninitialized) over CFG edges.
__device__ __noinline__ bool uniform_locals(Function& f, bool addresses=false) {
    unsigned lane=lane_id(), cap=f.slot_cap(), limit=cap+stack_base;
    unsigned* values=reinterpret_cast<unsigned*>(f.ws->propagate_mask);
    unsigned* bit=values+limit;
    for (unsigned s=lane; s<limit; s+=32) values[s]=0;
    __syncwarp();
    auto key=[&](const IrOp& o) {
        if ((o.imm&7) || o.imm<-(uint64_t)(8*cap)) return limit;
        unsigned s=(-o.imm-1)/8;
        unsigned bytes=f.ws->busy[s];
        if ((bytes!=8 && bytes!=4) || mem_width(o.op)>bytes) return limit;
        return s;
    };
    auto dest=[&](const IrOp& o) {
        if (store(o.op) && o.r1==RBP) return key(o);
        Mask d=effect(o).def&vars;
        if (!d) return limit;
        return min(limit,cap+unsigned(__ffsll(d)-1));
    };
    for (unsigned i=lane+3; i<f.n-2; i+=32) {
        const IrOp& o=f.p[i];
        unsigned s=dest(o);
        if (s==limit) continue;
        unsigned v=~0u;
        if (!addresses && s>=cap && imm(o.op) && o.imm<65536) v=1+unsigned(o.imm);
        if (s<cap && mem_width(o.op)==f.ws->busy[s]) {
            unsigned start=f.ws->begin[f.ws->block[i]];
            uint8_t source=o.r2;
            for (unsigned j=i; j>start && i-j<96;) {
                const IrOp& a=f.p[--j];
                if (!(effect(a).def&gp(source))) continue;
                if (!addresses && imm(a.op) && a.imm<65536) v=1+unsigned(a.imm);
                if (addresses && o.op==IR_MOV_MR64) {
                    if (a.op==IR_MOV_RR64) { source=a.r2; continue; }
                    if (a.op==IR_LEA && a.r1!=R11 && a.r2==RBP && a.aux) v=j+1;
                }
                break;
            }
        }
        unsigned old=atomicCAS(values+s,0u,v);
        if (old && old!=v) atomicExch(values+s,~0u);
    }
    __syncwarp();
    unsigned count=0;
    for (unsigned base=0; base<limit; base+=32) {
        unsigned s=base+lane;
        unsigned set=__ballot_sync(warp,s<limit && values[s] && values[s]!=~0u);
        unsigned r=count+__popc(set&((1u<<lane)-1));
        if (s<limit) bit[s]=(r<32 && (set>>lane&1)) ? (1u<<r) : 0;
        count+=__popc(set);
    }
    if (!count) return false;
    __syncwarp();
    auto* incoming=reinterpret_cast<unsigned*>(f.ws->in[0]);
    auto* defined=reinterpret_cast<unsigned*>(f.ws->in[1]);
    for (unsigned b=lane; b<f.blocks; b+=32) {
        incoming[b]=b ? 0 : ~0u;
        unsigned mask=0;
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]);i<f.ws->begin[b+1];++i) {
            unsigned s=dest(f.p[i]);
            if (s<limit) mask|=bit[s];
        }
        defined[b]=mask;
    }
    __syncwarp();
    for (unsigned it=0;;++it) {
        bool more=false;
        for (unsigned b=lane; b<f.blocks; b+=32) {
            unsigned out=atomicAdd(incoming+b,0u)&~defined[b];
            if (!out) continue;
            const IrOp& last=f.p[f.ws->begin[b+1]-1];
            if (branch(last.op)) more|=(out&~atomicOr(incoming+f.ws->block[last.imm],out))!=0;
            if (b+1<f.blocks && last.op!=IR_JMP && !(last.op==IR_CASE && last.r1))
                more|=(out&~atomicOr(incoming+b+1,out))!=0;
        }
        if (!__any_sync(warp,more)) break;
        if (it==63) return false;
    }
    __syncwarp();
    bool changed=false;
    for (unsigned b=lane; b<f.blocks; b+=32) {
        unsigned valid=~incoming[b];
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]);i<f.ws->begin[b+1];++i) {
            IrOp& o=f.p[i];
            unsigned s=limit, d=dest(o);
            if (load(o.op) && o.r2==RBP) s=key(o);
            else if ((copy(o.op) || ext(o.op)) && o.r2>=first_var && o.r2<stack_base) s=cap+o.r2;
            if (s<limit && (valid&bit[s])) {
                uint64_t v=values[s]-1;
                if (addresses) {
                    // Initializer indices name immutable LEAs. Copies through
                    // private address homes do not make the object escape.
                    if (o.op==IR_MOV_RM64 && o.r1!=R11 && !(stack&gp(o.r1))) {
                        const IrOp& a=f.p[v];
                        o={IR_LEA,o.r1,RBP,o.flags,a.aux,a.imm}; changed=true;
                    }
                } else if (fold(load(o.op) ? reload_op(o.op) : o.op,v,0) && (v || !(f.live[i]&flags))) {
                    o={IR_MOV_RI64,o.r1,0,o.flags,0,v}; changed=true;
                }
            }
            if (d<limit) valid|=bit[d];
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Follow a particular incoming constant through a comparison tree. Other
// predecessors may still need the original tests. Only thread this edge
// when neither the known register nor flags are observable at the exit.
__device__ uint32_t compare_route(const Function& f, unsigned i, unsigned t, uint8_t reg,
                                  uint64_t val, bool drop_value) {
    const IrOp* p=f.p;
    bool tested=false;
    for (int hop=0; hop<24 && t<f.n; ++hop) {
        const IrOp& o=p[t];
        if (o.op==IR_JMP) { t=f.skip(o.imm); continue; }
        if (o.r1!=reg) break;
        bool z=test(o.op) && o.r2==reg;
        if (!z && o.op!=IR_CMP_RI32 && o.op!=IR_CMP_RI64) break;
        uint32_t j=f.skip(t+1);
        if (j>=f.n || p[j].op!=IR_JCC) break;
        bool small=o.op==IR_TEST_RR32 || o.op==IR_CMP_RI32;
        uint64_t x=small ? (uint32_t)val : val, y=z ? 0 : small ? (uint32_t)o.imm : o.imm;
        int64_t sx=small ? (int32_t)x : (int64_t)x, sy=small ? (int32_t)y : (int64_t)y;
        bool take;
        switch (p[j].r1&~1) {
            case CC_B: take=x<y; break;
            case CC_E: take=x==y; break;
            case CC_BE: take=x<=y; break;
            case CC_L: take=sx<sy; break;
            case CC_LE: take=sx<=sy; break;
            default:return i;
        }
        tested=true;
        t=f.skip(take!=(p[j].r1&1u) ? p[j].imm : j+1);
    }
    if (!tested || t>=f.n) return i;
    Effect e=effect(p[t]);
    if (p[t].op==IR_RET) e.use=gp(RSP)|f.return_regs;
    Mask needed=flags|(drop_value ? gp(reg) : 0);
    return ((e.use | (f.live[t]&~e.def)) & needed) ? i : t;
}
__device__ inline unsigned constant_edge(const Function& f, unsigned i) {
    if (i>=f.n || !imm(f.p[i].op)) return i;
    const IrOp& o=f.p[i];
    return compare_route(f,i,f.skip(i+1),o.r1,o.op==IR_MOV_RI32 ? (uint32_t)o.imm : o.imm,true);
}

// An unconditional jump into a switch commonly follows the controlling
// expression's definition and some unrelated argument moves. A local
// reaching definition also suffices for a compare inside this block.
__device__ inline uint32_t known_edge(const Function& f, unsigned i) {
    const IrOp* p=f.p;
    uint32_t start=p[i].op==IR_JMP ? f.skip(p[i].imm) : i;
    if (start>=f.n || !cmp(p[start].op)) return i;
    uint8_t r=p[start].r1;
    unsigned lo=f.ws->begin[f.ws->block[i]];
    for (unsigned j=i; j>lo && i-j<48;) {
        const IrOp& a=p[--j];
        if (branch(a.op) || a.op==IR_INLINE_ASM || a.op==IR_ASM_BARRIER) break;
        if (!(effect(a).def&gp(r))) continue;
        if (!imm(a.op)) break;
        return compare_route(f,i,start,r,a.op==IR_MOV_RI32 ? (uint32_t)a.imm : a.imm,false);
    }
    return i;
}


// Threading through a switch may leave a mutually reachable but dead
// subgraph. Enqueue each block once, following both sides of every guard.
__device__ __noinline__ bool prune_unreachable(Function& f) {
    unsigned lane=lane_id();
    unsigned* seen=reinterpret_cast<unsigned*>(f.ws->in[0]);
    unsigned* queue=reinterpret_cast<unsigned*>(f.ws->in[1]);
    unsigned* tail=queue+f.blocks;
    for (unsigned b=lane;b<f.blocks;b+=32) seen[b]=b==0;
    if (!lane) { queue[0]=0; *tail=1; }
    __syncwarp();
    for (unsigned first=0; ; ) {
        unsigned end=min(first+32,*tail);
        if (first==end) break;
        __syncwarp();
        if (first+lane<end) {
            unsigned b=queue[first+lane];
            auto visit=[&](unsigned dest) {
                if (!atomicExch(seen+dest,1u)) queue[atomicAdd(tail,1u)]=dest;
            };
            const IrOp& o=f.p[f.ws->begin[b+1]-1];
            if (branch(o.op)) visit(f.ws->block[o.imm]);
            if (b+1<f.blocks && o.op!=IR_JMP && !(o.op==IR_CASE && o.r1)) visit(b+1);
        }
        first=end;
        __syncwarp();
    }
    bool changed=false;
    for (unsigned b=lane;b<f.blocks;b+=32) if (!seen[b]) {
        for (unsigned i=f.ws->begin[b]; i<f.ws->begin[b+1] && i<f.n-2; ++i) {
            changed|=f.p[i].op!=IR_NOP;
            f.p[i].op=IR_NOP;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}
__device__ __noinline__ bool Function::simplify(bool& simplified) {
    bool changed=false;
    unsigned lane=lane_id();
    bool has_setcc=false, has_edge=false;
    // A dead pure definition contributes no value on either CFG successor.
    // Each lane updates only its own instruction, then a block owner collapses
    // SETcc chains. Branch threading uses the resulting immutable snapshot.
    for (uint32_t i=3+lane; i<n-2; i+=32) {
        IrOp& o=p[i]; uint8_t k=o.op;
        if (k==IR_NOP) continue;
        has_setcc|=k==IR_SETCC;
        has_edge|=branch(k);
        if ((pure(k) || (k==IR_LEA && o.r1!=R11)) && !(effect(o).def & (live[i]|stack))) { o.op=IR_NOP; changed=true; continue; }
        if (!(live[i]&flags) && ((!o.imm && (k==IR_ADD_RI64 || k==IR_SUB_RI64 || k==IR_XOR_RI64 || k==IR_OR_RI64)) ||
            (k==IR_AND_RI64 && o.imm==~0ull))) {
            o.op=IR_NOP; changed=true; continue;
        }
        if (!(live[i]&flags) && ((!o.imm && (k==IR_ADD_RI32 || k==IR_SUB_RI32 || k==IR_XOR_RI32 || k==IR_OR_RI32)) ||
            (k==IR_AND_RI32 && (uint32_t)o.imm==UINT32_MAX))) {
            o.op=IR_MOV_RR32; o.r2=o.r1; changed=true; continue;
        }
        if ((k==IR_CMP_RI64 || k==IR_CMP_RI32) && !o.imm) {
            o.op=k==IR_CMP_RI64 ? IR_TEST_RR64 : IR_TEST_RR32; o.r2=o.r1; changed=true;
        }
    }
    __syncwarp();
    if (__any_sync(warp,has_setcc)) for (unsigned b=lane; b<blocks; b+=32) {
        Function region=*this;
        region.n=ws->begin[b+1];
        for (uint32_t i=ws->begin[b]; i<region.n; ++i) {
            const IrOp& o=p[i];
            if (o.op!=IR_SETCC) continue;
            uint32_t t=region.next(i);
            if (t==region.n || !test(p[t].op) || p[t].r1!=o.r2 || p[t].r2!=o.r2) continue;
            uint32_t j=region.next(t);
            if (j==region.n || !zero_cc(p[j].r1) || (live[j]&flags)) continue;
            if (p[j].op==IR_SETCC ? p[j].r2!=o.r2 : (p[j].op!=IR_JCC || (live[j]&gp(o.r2)))) continue;
            p[j].r1=o.r1^(p[j].r1==CC_E); p[i].op=p[t].op=IR_NOP; changed=true;
        }
    }
    __syncwarp();
    // No compare can route to a different destination without a branch.
    if (!__any_sync(warp,has_edge)) {
        simplified=__any_sync(warp,changed);
        return true;
    }
    // Branch proposals read the same snapshot. Commit after voting, so two
    // lanes can never observe each other's partially updated destinations.
    bool threaded=false, redirected=false;
    for (unsigned base=0; base<n; base+=32) {
        unsigned i=base+lane;
        uint8_t k=i<n ? p[i].op : (uint8_t)IR_NOP;
        unsigned dst=n;
        unsigned route=(k==IR_JMP || cmp(k)) ? known_edge(*this,i) : i;
        if (route!=i) {
            dst=route; threaded=true;
        } else if (branch(k)) {
            dst=constant_edge(*this,skip(p[i].imm));
            for (int hop=0; hop<8 && dst<n && p[dst].op==IR_JMP; ++hop) dst=skip(p[dst].imm);
        } else if (imm(k)) {
            unsigned target=constant_edge(*this,i);
            if (target!=i) { dst=target; threaded=true; }
        }
        bool fall=k!=IR_CASE && dst<n && skip(i+1)==dst;
        __syncwarp();
        if (dst<n && (dst!=p[i].imm || fall || !branch(k))) {
            redirected=true;
            if (fall) p[i].op=IR_NOP;
            else if (branch(k)) p[i].imm=dst;
            else p[i]={IR_JMP,0,0,p[i].flags,0,dst};
            changed=true;
        }
        __syncwarp();
    }
    simplified=__any_sync(warp,changed);
    if (__any_sync(warp,redirected) && !partition()) return false;
    if (!has_asm && __any_sync(warp,threaded) && prune_unreachable(*this)) {
        simplified=true;
        if (!partition()) return false;
    }
    changed=false;
    // Only the CFG edits spanning two blocks need ordered commits. Their
    // candidates are block terminators, not a serial scan of all instructions.
    if (!lane) for (uint32_t b=0; b<blocks; ++b) {
        uint32_t i=ws->begin[b+1]-1;
        IrOp& o=p[i];
        if (o.op==IR_JMP) {
            for (uint32_t j=i+1; j<n-2 && !p[j].flags; ++j) {
                if (p[j].op==IR_INLINE_ASM || p[j].op==IR_ASM_BARRIER) break;
                if (p[j].op!=IR_NOP) { p[j].op=IR_NOP; changed=true; }
            }
        } else if (o.op==IR_JCC) {
            uint32_t j=next(i);
            if (j<n && p[j].op==IR_MOV_RR64 && skip(j+1)==o.imm &&
                !((gp(p[j].r1)|gp(p[j].r2))&stack)) {
                o={IR_CMOV64,p[j].r1,p[j].r2,o.flags,(uint32_t)(o.r1^1),0};
                p[j].op=IR_NOP; changed=true;
            } else if (j<n && p[j].op==IR_JMP && skip(j+1)==o.imm) {
                o.imm=p[j].imm; o.r1^=1; p[j].op=IR_NOP; changed=true;
            }
        }
    }
    __syncwarp();
    // Keep the already rebuilt partition if no ordered commit touched it.
    if (__any_sync(warp,changed)) {
        simplified=true;
        return partition();
    }
    return true;
}

// A slot can conflict with every register somewhere in a function, yet
// have many separate short, closed lifetimes. Keep the projected slot
// live bits until these intervals have been considered as well.
__device__ __noinline__ void split_spills(Function& f, Mask failed) {
    unsigned lane=lane_id();
    for (unsigned i=lane; i<f.n; i+=32) {
        Mask alive=f.live[i];
        for (Mask m=alive&vars&~failed; m; m&=m-1) alive|=gp(f.ws->color[__ffsll(m)-1]);
        f.live[i]=alive;
    }
    __syncwarp();
    // Use the virtual live-in of the taken successor, not the union at
    // the conditional. A spill can stay in a GP across a guard only when
    // its original stack value is dead on the side exit.
    Mask* entry=f.ws->gen;
    for (unsigned b=lane;b<f.blocks;b+=32) {
        unsigned head=f.ws->begin[b];
        Effect e=effect(f.projected(f.p[head]));
        entry[b]=e.use|(f.live[head]&~e.def);
    }
    __syncwarp();
    for (unsigned b=lane; b<f.blocks; b+=32) {
        unsigned first=f.ws->begin[b];
        if (b && !f.p[first].flags && f.p[first-1].op==IR_JCC) continue;
        unsigned end=f.ws->begin[b+1];
        while (end<f.n && !f.p[end].flags && f.p[end-1].op==IR_JCC)
            end=f.ws->begin[f.ws->block[end]+1];
        for (unsigned i=max(3u,first); i<end; ++i) {
            IrOp a=f.projected(f.p[i]);
            if (a.r1<first_var || !copy(a.op) || !(failed&gp(a.r1))) continue;
            Mask m=gp(a.r1), free=allocatable&~f.live[i], same=gp(a.r2)&~stack;
            unsigned j=i;
            while (j+1<end && (free|same) && (f.live[j]&m)) {
                const IrOp& u=f.p[++j];
                if (u.op==IR_JCC && (entry[f.ws->block[u.imm]]&m)) break;
                if (!(f.live[j]&m)) break;
                Mask defs=effect(u).def;
                free&=~defs; same&=~defs;
            }
            if ((!free && !same) || (f.live[j]&m)) continue;
            uint8_t slot=a.r1;
            // Upper liveness already excluded observable wider reloads.
            uint8_t r=__ffsll(same ? same : free)-1;
            if (same) f.p[i].op=IR_NOP;
            else { a.r1=r; f.p[i]=a; }
            for (unsigned t=i+1; t<=j; ++t) {
                IrOp o=f.projected(f.p[t]);
                if (o.r2==slot && o.op!=f.p[t].op) { o.r2=r; f.p[t]=o; }
                f.live[t-1]|=gp(r);
            }
        }
    }
    __syncwarp();
}

// Transpose two 32x32 bit matrices in registers. Swap row and column
// index bits one at a time; the two halves never exchange bits.
__device__ __forceinline__ Mask transpose_columns(Mask rows) {
    #pragma unroll
    for (unsigned d=1;d<32;d*=2) {
        Mask low=~Mask(0)/((Mask(1)<<d)+1);
        Mask send=(lane_id()&d) ? rows : rows>>d;
        Mask swap=(send^__shfl_xor_sync(warp,send,d))&low;
        rows^=(lane_id()&d) ? swap : swap<<d;
    }
    return rows;
}

// Keep short hot values ahead of cold invariants that occupy a register
// across most of the function. Length is measured on the live CFG, not
// the syntactic distance between first and last reference.
__device__ __noinline__ void rank_ranges(Function& f) {
    unsigned lane=lane_id();
    unsigned* weight=loop_weights(f);
    unsigned* cost=f.ws->busy+f.slot_cap();
    unsigned span0=0, span1=0;
    cost[lane]=cost[lane+32]=0;
    __syncwarp();
    for (unsigned base=3; base<f.n-2; base+=32) {
        unsigned i=base+lane;
        Mask alive=0;
        if (i<f.n-2 && f.p[i].op!=IR_NOP) {
            Effect e=effect(f.p[i]);
            unsigned w=weight[f.ws->block[i]];
            for (Mask m=(e.use|e.def)&vars;m;m&=m-1) atomicAdd(cost+__ffsll(m)-1,w);
            if (!f.has_dispatch) alive=f.live[i]&vars;
        }
        if (!f.has_dispatch) {
            Mask column=transpose_columns(alive);
            span0+=__popc((uint32_t)column);
            span1+=__popc(column>>32);
        }
    }
    __syncwarp();
    // A dispatch loop has many mutually exclusive arms. Its frame-wide
    // invariants are hot even though every arm contributes to their span.
    if (!f.has_dispatch) {
        cost[lane]=cost[lane]*128/(32+min(span0,192u));
        cost[lane+32]=cost[lane+32]*128/(32+min(span1,192u));
    }
    __syncwarp();
}

// Color whole live ranges. Physical operands are precolored, including the
// implicit multiply/divide and CL operands. Prefer call-clobbered registers
// and original argument registers over a callee-save pair.
// Each lane contributes independent interference edges to shared bitsets.
// Score two candidate registers per lane; ties use the lowest virtual ID.
__device__ inline void merge_bits(Mask* row, Mask bits) {
    atomicOr(reinterpret_cast<unsigned long long*>(row),(unsigned long long)bits);
}
__device__ __noinline__ bool Function::allocate(IrFuncMeta& fm) {
    unsigned lane=lane_id();
    if (!bank_slots && n>OPT_OPS && max_slots==stack_base-first_var) rank_ranges(*this);
    Mask incoming=live[0]&vars;
    if (!bank_slots && incoming) return false;
    Mask* edges=ws->edges;
    Mask* preference=ws->pref;
    uint8_t* assigned=ws->color;
    edges[lane]=edges[lane+32]=preference[lane]=preference[lane+32]=0;
    __syncwarp();
    Mask todo=0;
    for (uint32_t i=lane; i<n; i+=32) {
        IrOp o=projected(p[i]);
        if (o.op==IR_NOP) continue;
        Effect e=effect(o);
        Mask def=e.def&~flags, use=e.use&~flags;
        todo|=(def|use)&vars;
        Mask out=live[i]&~flags;
        if (o.op==IR_MOV_RR64) {
            merge_bits(preference+o.r1,gp(o.r2));
            merge_bits(preference+o.r2,gp(o.r1));
            out&=~gp(o.r2);
        }
        // Record the directed row once per definition, not an atomic for
        // every live virtual at every instruction. Transpose once below.
        if (out && ((def|out)&vars))
            for (Mask m=def; m; m&=m-1) merge_bits(edges+__ffsll(m)-1,out);
    }
    todo=warp_union(todo)&~incoming;
    __syncwarp();
    Mask saved=0, a=edges[lane], b=edges[lane+32];
    Mask from_low=transpose_columns((a&0xffffffffull)|(b<<32));
    Mask from_high=transpose_columns((a>>32)|(b&0xffffffff00000000ull));
    a|=from_low; b|=from_high;
    Mask pa=preference[lane], pb=preference[lane+32];
    Mask failed=incoming;
    unsigned cap=slot_cap();
    const unsigned* cost=ws->busy+cap;
    auto weight=[&](unsigned r) {
        if (bank_slots && r>=first_var && bank+r-first_var<cap)
            return min(16383u,ws->busy[2*cap+bank+r-first_var]);
        if (!bank_slots && max_slots==stack_base-first_var)
            return r>=stack_base ? 16384u : min(16383u,cost[r]);
        return 0u;
    };
    unsigned w0=weight(lane), w1=weight(lane+32);
    while (todo) {
        auto score=[&](Mask neighbors, unsigned r) {
            unsigned priority=64*__popcll(neighbors&allocatable)+__popcll(neighbors&todo);
            priority+=(r<32 ? w0 : w1)*1024;
            return (todo&gp(r)) ? (priority*64+63-r) : 0u;
        };
        unsigned rank=max(score(a,lane),score(b,lane+32));
#if __CUDA_ARCH__ >= 800
        rank=__reduce_max_sync(warp,rank);
#else
        for (int step=16; step; step/=2) rank=max(rank,__shfl_xor_sync(warp,rank,step));
#endif
        unsigned best=63-(rank&63);
        Mask blocked=__shfl_sync(warp,best<32?a:b,best&31);
        Mask preferred=__shfl_sync(warp,best<32?pa:pb,best&31);
        Mask available=allocatable&~blocked;
        if (!available) {
            failed|=gp(best);
            todo&=~gp(best);
            continue;
        }
        Mask choices=available&caller;
        if (!choices) choices=available;
        if (choices&preferred) choices&=preferred;
        int color=__ffsll(choices)-1;
        if (lane==(best&31)) assigned[best]=color;
        saved|=gp(color)&O2_CALLEE_REGS;
        todo&=~gp(best);
        if (blocked&gp(lane)) a|=gp(color);
        if (blocked&gp(lane+32)) b|=gp(color);
        if (preferred&gp(lane)) pa|=gp(color);
        if (preferred&gp(lane+32)) pb|=gp(color);
    }
    if (failed && !bank_slots) { spills|=failed; return false; }
    __syncwarp();
    for (uint32_t i=3+lane; i<n-2; i+=32) {
        IrOp o=projected(p[i]);
        if (bank_slots) {
            if (o.op==p[i].op) continue;
            if (o.r1>=first_var && !(live[i]&gp(o.r1))) { p[i].op=IR_NOP; continue; }
            if (failed&(gp(o.r1)|gp(o.r2))) continue;
        }
        if (has_a(o.op) && o.r1>=16) o.r1=assigned[o.r1];
        if (has_b(o.op) && o.r2>=16) o.r2=assigned[o.r2];
        if (o.op==IR_XMEM && (o.aux>>16)) {
            uint8_t index=(o.aux>>16)-1;
            if (index>=16) index=assigned[index];
            o.aux=(o.aux&0xffffu)|((uint32_t)(index+1)<<8);
        }
        if (o.op==IR_MOV_RR64 && o.r1==o.r2) o.op=IR_NOP;
        p[i]=o;
    }
    __syncwarp();
    narrow_slots=0;
    if (bank_slots && failed) split_spills(*this,failed);
    fm.used_callee_mask|=(uint8_t)(((saved>>RBX)&1u)|((saved>>12)<<1));
    return true;
}

__device__ inline bool arithmetic(uint8_t k) {
    return (rr(k) || ri(k) || mul(k) || shift(k) || k==IR_NEG32 || k==IR_NEG64 ||
            k==IR_NOT32 || k==IR_NOT64 || (k>=IR_ADC_RR64 && k<=IR_ADC_RI32)) && !cmp(k);
}

// Turn scaled pointer arithmetic into one address, then fold its sole
// use into a memory operand. Keep the access itself at its original point.
__device__ bool address(Function& f, uint32_t i, uint32_t j, uint32_t t, bool allocated) {
    IrOp* p=f.p; Mask* live=f.live;
    IrOp& a=p[i]; IrOp& b=p[j];
    uint8_t tmp=a.r1, index=0, base=0; unsigned scale=0;
    uint32_t last=j;
    if (a.op==IR_MOV_RR64 && b.op==IR_SHL_I64 && b.r1==tmp && b.r2<=3 &&
        t<f.n && p[t].op==IR_ADD_RR64 && p[t].r1==tmp && p[t].r2!=tmp) {
        index=a.r2; scale=b.r2; base=p[t].r2; last=t;
    } else if (a.op==IR_IMUL_RRI64 && a.imm<=8 && a.imm && !(a.imm&(a.imm-1)) &&
               b.op==IR_ADD_RR64 && b.r1==tmp && b.r2!=tmp) {
        index=a.r2; scale=__ffsll(a.imm)-1; base=b.r2;
    } else if (a.op==IR_XMEM && (a.aux&255)==IR_LEA) {
        unsigned idx=index_tag(a);
        if (!idx) return false;
        Mask pair=gp(idx-1)|gp(a.r2);
        if ((pair&gp(tmp)) && (j>=f.n || !load(p[j].op) || p[j].r2!=tmp)) return false;
        for (uint32_t u=j; u<f.n && u<i+48; u=f.next(u)) {
            IrOp& mem=p[u];
            Effect e=effect(mem);
            if (branch(mem.op) || mem.op==IR_ASM_BARRIER || mem.op==IR_INLINE_ASM ||
                mem.op==IR_CALL_SYM || mem.op==IR_CALL_R64) break;
            if (e.use&gp(tmp)) {
                bool ld=load(mem.op) && mem.r2==tmp;
                bool st=(mem.op==IR_MOV_MR64 || mem.op==IR_MOV_MR32) && mem.r1==tmp && mem.r2!=tmp;
                if ((!ld && !st) || ((live[u]&gp(tmp)) && !(e.def&gp(tmp))) || !signed32(a.imm+mem.imm)) break;
                mem={IR_XMEM,ld?mem.r1:mem.r2,a.r2,0,(a.aux&~255u)|mem.op,a.imm+mem.imm};
                a.op=IR_NOP; return true;
            }
            if (e.def&(pair|gp(tmp))) break;
        }
        return false;
    } else return false;
    if ((live[last]&flags) || ((gp(index)|gp(base)|gp(tmp))&stack)) return false;
    uint32_t idx=(uint32_t)(index+1)<<(allocated?8:16);
    a.op=b.op=IR_NOP;
    p[last]={IR_XMEM,tmp,base,0,IR_LEA|idx|(scale<<13),0};
    return true;
}

// Reuse the flags of the loop update or copy its comparison down into a
// spare slot. Initial entry still executes the original zero-trip guard.
__device__ bool rotate_loop(Function& f, uint32_t i) {
    IrOp* p=f.p;
    if (p[i].op!=IR_JMP || p[i].imm>=i || p[i].flags) return false;
    uint32_t h=f.skip(p[i].imm);
    if (h>=i || !cmp(p[h].op)) return false;
    uint32_t j=f.next(h);
    if (j>=i || p[j].op!=IR_JCC || f.skip(p[j].imm)!=f.skip(i+1)) return false;
    uint32_t body=f.skip(j+1);
    if (body>=i) return false;
    uint32_t prev=i-1;
    while (prev>body && p[prev].op==IR_NOP && !p[prev].flags) --prev;
    IrOp& update=p[prev];
    bool same=test(p[h].op) && p[h].r1==p[h].r2 && p[h].r1==update.r1 && zero_cc(p[j].r1) &&
              (p[h].op==IR_TEST_RR64 || writes32(update.op)) && !(f.live[j]&flags) &&
              (update.op==IR_ADD_RI64 || update.op==IR_SUB_RI64 || update.op==IR_ADD_RI32 ||
               update.op==IR_SUB_RI32 || (shift(update.op) && (update.r2&63)));
    if (!same) {
        if (i<=body+1 || p[i-1].flags) return false;
        // An update at the very end of the body may hide a usable hole
        // before it. Slide the straight-line suffix without crossing an edge.
        uint32_t hole=i-1;
        while (hole>body && i-hole<=48 && p[hole].op!=IR_NOP && !p[hole].flags && !branch(p[hole].op)) --hole;
        if (p[hole].op!=IR_NOP || p[hole].flags) return false;
        for (uint32_t j=hole;j<i-1;++j) p[j]=p[j+1];
        p[i-1]=p[h]; p[i-1].flags=0;
    }
    p[i]={IR_JCC,(uint8_t)(p[j].r1^1),0,0,0,body}; p[body].flags=1;
    return true;
}

__device__ __noinline__ bool Function::combine(uint32_t first, bool allocated) {
    bool changed=false;
    for (uint32_t i=first; i<n; ++i) {
        IrOp& a=p[i]; uint8_t k=a.op;
        if (k==IR_NOP || branch(k)) continue;
        uint32_t j=next(i);
        if (j>=n) continue;
        IrOp& b=p[j]; uint8_t m=b.op;
        uint32_t t=next(j);
        // A full-width multiplier between a load and IMUL is independent
        // of the load as long as it does not supply the address.
        if (allocated && (k==IR_MOV_RM64 || k==IR_MOV_RM32) && imm(m) &&
            b.r1!=a.r1 && b.r1!=a.r2 && t<n && p[t].r1==b.r1 && p[t].r2==a.r1 &&
            p[t].op==(k==IR_MOV_RM64 ? IR_IMUL_RR64 : IR_IMUL_RR32) && !(live[t]&gp(a.r1))) {
            p[t]={IR_XMEM,b.r1,a.r2,0,p[t].op,a.imm};
            a.op=IR_NOP; changed=true; i=t; continue;
        }
        // An address may have been folded before the shifted index was
        // exposed. Canonicalize both permutations of base + scaled index.
        if (allocated && k==IR_MOV_RR64 && m==IR_SHL_I64 && b.r1==a.r1 && b.r2<=3 &&
            a.r1!=a.r2 && !((gp(a.r1)|gp(a.r2))&stack) && t<n && p[t].op==IR_XMEM &&
            !(live[j]&flags) && !(p[t].aux>>13) && index_tag(p[t])) {
            IrOp& mem=p[t];
            uint8_t idx=index_tag(mem)-1;
            uint8_t base=idx==a.r1 ? mem.r2 : idx;
            uint8_t op=mem.aux;
            if ((idx==a.r1 || mem.r2==a.r1) && base!=a.r1 &&
                (load(op) || op==IR_LEA || mem.r1!=a.r1) &&
                (!(live[t]&gp(a.r1)) || (effect(mem).def&gp(a.r1)))) {
                mem.r2=base;
                mem.aux=op|((a.r2+1u)<<8)|(unsigned(b.r2)<<13);
                a.op=b.op=IR_NOP; changed=true; i=t; continue;
            }
        }
        if (allocated && k==IR_SHL_I64 && a.r2<=3 && m==IR_ADD_RR64 && b.r1!=b.r2 &&
            (b.r1==a.r1 || (b.r2==a.r1 && !(live[j]&gp(a.r1)))) &&
            !((gp(b.r1)|gp(b.r2))&stack) && !(live[j]&flags)) {
            uint8_t base=b.r1==a.r1 ? b.r2 : b.r1;
            a={IR_XMEM,b.r1,base,a.flags,IR_LEA|((a.r1+1u)<<8)|(unsigned(a.r2)<<13),0};
            b.op=IR_NOP; changed=true; i=j; continue;
        }
        if (allocated && k==IR_XMEM && (uint8_t)a.aux==IR_LEA && b.r1==a.r1 &&
            (m==IR_ADD_RI64 || m==IR_SUB_RI64) && !(live[j]&flags)) {
            uint64_t off=a.imm+(m==IR_ADD_RI64 ? b.imm : -b.imm);
            if (signed32(off)) { a.imm=off; b.op=IR_NOP; changed=true; i=j; continue; }
        }
        if (allocated && k==IR_LEA && m==IR_MOV_RR32 && b.r2==a.r1 && b.r1==a.r1 &&
            t<n && p[t].op==IR_MOV_RR64 && p[t].r1==a.r2 && p[t].r2==a.r1 &&
            a.r1!=a.r2 && !((gp(a.r1)|gp(a.r2))&stack)) {
            unsigned u=next(t);
            if (u<n && test(p[u].op) && p[u].r1==a.r1 && p[u].r2==a.r1 &&
                !(live[u]&gp(a.r1))) {
                a={IR_ADD_RI32,a.r2,0,a.flags,0,a.imm};
                b.op=p[t].op=IR_NOP;
                p[u].r1=p[u].r2=a.r1;
                changed=true; i=u; continue;
            }
        }
        // A saved pre-increment base may survive until after the actual
        // update. Keep the read in order, addressing it from the new base.
        if (allocated && k==IR_MOV_RR64 && (m==IR_ADD_RI64 || m==IR_SUB_RI64) &&
            b.r1==a.r2 && a.r1!=a.r2 && !((gp(a.r1)|gp(a.r2))&stack) &&
            t<n && load(p[t].op) && p[t].r2==a.r1 &&
            (p[t].r1==a.r1 || !(live[t]&gp(a.r1)))) {
            uint64_t off=p[t].imm+(m==IR_ADD_RI64 ? -b.imm : b.imm);
            if (signed32(off)) {
                p[t].r2=a.r2; p[t].imm=off;
                a.op=IR_NOP; changed=true; i=t; continue;
            }
        }
        // A post-incremented pointer is often copied twice: once for the
        // result address, once to compute the replacement. Preserve the
        // original load, folding the old base into its displacement.
        if (k==IR_MOV_RR64 && m==IR_MOV_RR64 && b.r2==a.r2 && a.r1!=b.r1 &&
            a.r1!=a.r2 && b.r1!=a.r2 && !((gp(a.r1)|gp(b.r1)|gp(a.r2))&stack) &&
            t<n && p[t].op==IR_ADD_RI64 && p[t].r1==a.r1) {
            unsigned u=next(t), v=u<n ? next(u) : n;
            if (u<n && p[u].op==IR_MOV_RR64 && p[u].r1==a.r2 && p[u].r2==a.r1 &&
                !(live[u]&gp(a.r1))) {
                p[t].r1=a.r2;
                a.op=p[u].op=IR_NOP; changed=true; i=u; continue;
            }
            if (v<n && p[u].op==IR_MOV_RR64 && p[u].r1==a.r2 && p[u].r2==a.r1 &&
                load(p[v].op) && p[v].r2==b.r1 && signed32(p[v].imm-p[t].imm) &&
                !(live[v]&(gp(a.r1)|gp(b.r1))&~gp(p[v].r1))) {
                p[t].r1=p[v].r2=a.r2; p[v].imm-=p[t].imm;
                a.op=b.op=p[u].op=IR_NOP; changed=true; i=v; continue;
            }
        }
        // All x86 variable-count shifts mask the count themselves. Don't
        // remove a mask if its other bits or zero-count flags escape.
        if ((k==IR_AND_RI32 || k==IR_AND_RI64) && a.r1==RCX &&
            m>=IR_SHL_CL64 && m<=IR_SAR_CL32 && b.r1!=RCX &&
            (a.imm&(m<=IR_SAR_CL64 ? 63 : 31))==(m<=IR_SAR_CL64 ? 63 : 31) &&
            !(live[j]&(gp(RCX)|flags))) {
            a.op=IR_NOP; changed=true; continue;
        }
        uint8_t narrow=k==IR_XMEM ? (uint8_t)a.aux : k;
        // Extension chains preserve only the low bits consumed by the
        // final conversion. Never narrow an actual memory access.
        if (allocated && m>=IR_MOVSX_RR8 && m<=IR_MOVZX_RR16 && b.r2==a.r1 &&
            (b.r1==a.r1 || !(live[j]&gp(a.r1))) && !((gp(a.r1)|gp(b.r1))&stack)) {
            bool byte=m<=IR_MOVZX_RR8;
            if ((ext(k) && (byte || k>=IR_MOVSX_RR16)) || k==IR_MOV_RR32) {
                b.r2=a.r2; a.op=IR_NOP; i=j; changed=true; continue;
            }
            if ((byte && (narrow==IR_MOVSX_RM8 || narrow==IR_MOVZX_RM8)) ||
                (!byte && (narrow==IR_MOVSX_RM16 || narrow==IR_MOVZX_RM16))) {
                unsigned form=IR_MOVSX_RM8+(m-IR_MOVSX_RR8);
                if (k==IR_XMEM) a.aux=(a.aux&~255u)|form;
                else a.op=form;
                a.r1=b.r1; b.op=IR_NOP; i=j; changed=true; continue;
            }
        }
        if ((k==IR_ADD_RI32 || k==IR_SUB_RI32) && (m==IR_ADD_RI32 || m==IR_SUB_RI32) &&
            a.r1==b.r1 && !(live[j]&flags) && !(gp(a.r1)&stack)) {
            uint32_t sum=(k==IR_ADD_RI32 ? a.imm : -a.imm)+(m==IR_ADD_RI32 ? b.imm : -b.imm);
            a.op=IR_ADD_RI32; a.imm=(uint64_t)(int64_t)(int32_t)sum;
            b.op=IR_NOP; changed=true; i=j; continue;
        }
        if ((narrow==IR_MOVZX_RM8 || narrow==IR_MOVZX_RR8 || narrow==IR_MOVZX_RM16 || narrow==IR_MOVZX_RR16) &&
            (m==IR_MOVZX_RR16 || (m==IR_MOVZX_RR8 && (narrow==IR_MOVZX_RM8 || narrow==IR_MOVZX_RR8))) &&
            b.r2==a.r1) {
            b.op=IR_MOV_RR64; changed=true; i=j; continue;
        }
        if (a.r1==b.r1 && !(gp(a.r1)&stack) && !(live[j]&flags) &&
            (m==IR_ADD_RI64 || m==IR_SUB_RI64)) {
            uint64_t delta=m==IR_ADD_RI64 ? b.imm : -b.imm;
            if ((k==IR_ADD_RI64 || k==IR_SUB_RI64) && signed32(delta+(k==IR_ADD_RI64 ? a.imm : -a.imm))) {
                a.imm=delta+(k==IR_ADD_RI64 ? a.imm : -a.imm); a.op=IR_ADD_RI64;
                b.op=IR_NOP; changed=true; i=j; continue;
            }
            if (allocated && k==IR_MOV_RR64 && !(gp(a.r2)&stack) && a.r1!=R11 && signed32(delta)) {
                a.op=IR_LEA; a.imm=delta; a.aux=0;
                b.op=IR_NOP; changed=true; i=j; continue;
            }
        }
        if (allocated && k==IR_LEA && a.r1!=R11 && a.r1!=a.r2 &&
            signed32(a.imm+b.imm) && !((gp(a.r1)|gp(a.r2))&stack)) {
            bool ld=(load(m) || sse_load(m) || m==IR_XMEM) && b.r2==a.r1 &&
                    !(m==IR_XMEM && (index_tag(b)==a.r1+1u ||
                      (b.r1==a.r1 && !load((uint8_t)b.aux) && (uint8_t)b.aux!=IR_LEA)));
            bool st=(store(m) || sse_store(m)) && b.r1==a.r1 && (!store(m) || b.r2!=a.r1);
            if ((ld || st) && (!(live[j]&gp(a.r1)) || (effect(b).def&gp(a.r1)))) {
                if (ld) b.r2=a.r2; else b.r1=a.r2;
                b.imm+=a.imm; a.op=IR_NOP; changed=true; i=j; continue;
            }
        }
        if (allocated && k==IR_LEA && a.r1!=R11 && b.r1==a.r1 && !(live[j]&flags) &&
            (m==IR_ADD_RI64 || m==IR_SUB_RI64)) {
            uint64_t d=a.imm+(m==IR_ADD_RI64 ? b.imm : -b.imm);
            if (signed32(d)) { a.imm=d; b.op=IR_NOP; changed=true; i=j; continue; }
        }
        if (ext(k) && m==k && b.r1==a.r1 && b.r2==a.r1) {
            b.op=IR_NOP; i=j; changed=true; continue;
        }
        if ((k==IR_NOT64 || k==IR_NOT32) && test(m) && b.r1==a.r1 && b.r2==a.r1 &&
            (m==IR_TEST_RR64 || k==IR_NOT32) && t<n && p[t].op==IR_JCC &&
            zero_cc(p[t].r1) && !(live[t]&flags)) {
            a.op=k==IR_NOT64 ? IR_XOR_RI64 : IR_XOR_RI32; a.imm=~0ull;
            b.op=IR_NOP; changed=true; i=t; continue;
        }
        if (imm(k) && commutes(m) && a.r1==b.r1 && b.r2!=a.r1 && !(gp(a.r1)&stack)) {
            if (m==IR_IMUL_RR32 && !(live[j]&flags)) {
                a={IR_IMUL_RRI64,a.r1,b.r2,a.flags,0,(uint64_t)(int64_t)(int32_t)a.imm};
                b={IR_MOV_RR32,b.r1,b.r1,b.flags,0,0};
                changed=true; i=j; continue;
            }
            uint8_t op=immediate_op(m,a.imm);
            if (op) {
                uint64_t c=(uint64_t)(int64_t)(int32_t)a.imm;
                a={IR_MOV_RR64,a.r1,b.r2,a.flags,0,0};
                b={op,b.r1,(uint8_t)(op==IR_IMUL_RRI64 ? b.r1 : 0),b.flags,0,c};
                changed=true; i=j; continue;
            }
        }
        // A mask that clears bit 31 makes sign extension redundant.
        if (((k==IR_AND_RI32 || k==IR_AND_RI64) && a.imm<=INT32_MAX || k==IR_MOVZX_RM8 ||
             k==IR_MOVZX_RM16 || k==IR_MOVZX_RR8 || k==IR_MOVZX_RR16) &&
            m==IR_MOVSXD_RR && b.r2==a.r1) {
            b.op=IR_MOV_RR64; changed=true; i=j; continue;
        }
        if (k==IR_MOV_RR64 && a.r1==b.r1 && m==IR_AND_RI32 &&
            (b.imm==255 || b.imm==65535) && !(live[j]&flags)) {
            a.op=b.imm==255 ? IR_MOVZX_RR8 : IR_MOVZX_RR16;
            b.op=IR_NOP; i=j; changed=true; continue;
        }
        if ((k==IR_MOVZX_RR8 || k==IR_MOVZX_RR16) && (m==IR_MOV_MR8 || (m==IR_MOV_MR16 && k==IR_MOVZX_RR16)) &&
            b.r2==a.r1 && b.r1!=a.r1 && !(live[j]&gp(a.r1))) {
            b.r2=a.r2; a.op=IR_NOP; i=j; changed=true; continue;
        }
        Mask d=gp(a.r1);
        if (k==IR_MOV_RR64 && m==IR_LEA && b.r1==a.r1 && b.r2==a.r1 &&
            !((d|gp(a.r2))&stack)) {
            b.r2=a.r2; a.op=IR_NOP; changed=true; i=j; continue;
        }
        // If the update is copied back, consume the updated base directly
        // instead of extending a temporary through the following dereference.
        if (k==IR_MOV_RR64 && (m==IR_ADD_RI64 || m==IR_SUB_RI64) && b.r1==a.r1 &&
            a.r1!=a.r2 && !((d|gp(a.r2))&stack) && t<n && p[t].op==IR_MOV_RR64 &&
            p[t].r1==a.r2 && p[t].r2==a.r1) {
            unsigned u=next(t);
            if (u<n && load(p[u].op) && p[u].r2==a.r1 && (p[u].r1==a.r1 || !(live[u]&d))) {
                b.r1=p[u].r2=a.r2;
                a.op=p[t].op=IR_NOP; changed=true; i=u; continue;
            }
        }
        if (k==IR_ADD_RR64 && a.r1!=a.r2 && !((d|gp(a.r2))&stack) && load(m) &&
            b.r2==a.r1 && (b.r1==a.r1 || !(live[j]&d)) && !(live[i]&flags)) {
            b.aux=m|((uint32_t)(a.r2+1)<<(allocated ? 8 : 16)); b.op=IR_XMEM;
            a.op=IR_NOP; changed=true; i=j; continue;
        }
        if (allocated && (k==IR_MOV_RM32 || (k==IR_XMEM && (uint8_t)a.aux==IR_MOV_RM32)) &&
            m==IR_MOVSXD_RR && b.r2==a.r1 && (b.r1==a.r1 || !(live[j]&d))) {
            if (k==IR_XMEM) a.aux=(a.aux&~255u)|IR_MOVSXD_RM;
            else a.op=IR_MOVSXD_RM;
            a.r1=b.r1; b.op=IR_NOP; i=j; changed=true; continue;
        }
        if (k==IR_MOVSXD_RM && (m==IR_MOVSXD_RR || m==IR_MOV_RR32) &&
            b.r2==a.r1 && (b.r1==a.r1 || !(live[j]&d))) {
            if (m==IR_MOV_RR32) a.op=IR_MOV_RM32;
            a.r1=b.r1; b.op=IR_NOP; changed=true; i=j; continue;
        }
        if ((k==IR_MOVSXD_RR || k==IR_MOV_RR32 ||
             ((k==IR_MOVSX_RR16 || k==IR_MOVZX_RR16) && m!=IR_MOV_MR32) ||
             ((k==IR_MOVSX_RR8 || k==IR_MOVZX_RR8) && m==IR_MOV_MR8)) && !(d&stack) &&
            (m==IR_MOV_MR32 || m==IR_MOV_MR16 || m==IR_MOV_MR8) &&
            b.r2==a.r1 && b.r1!=a.r1 && !(live[j]&d)) {
            b.r2=a.r2; a.op=IR_NOP; changed=true; i=j; continue;
        }
        // A sign extension consumed only by a 32-bit operation is redundant.
        if (k==IR_MOVSXD_RR && !(d&stack) && b.r1==a.r1 &&
            ((m>=IR_ADD_RR32 && m<=IR_TEST_RR32) || (m>=IR_ADD_RI32 && m<=IR_CMP_RI32) ||
              m==IR_NEG32 || m==IR_NOT32 || m==IR_MOV_RR32 || m==IR_IMUL_RR32 ||
              (test(m) && b.r2==a.r1 && t<n && p[t].op==IR_JCC && zero_cc(p[t].r1) && !(live[t]&flags))) &&
            (!cmp(m) || !(live[j]&d))) {
            if (m==IR_TEST_RR64) b.op=IR_TEST_RR32;
            if (cmp(m)) {
                b.r1=a.r2;
                if (rr(m) && b.r2==a.r1) b.r2=a.r2;
                a.op=IR_NOP;
            } else if (m!=IR_MOV_RR32 || b.r2==a.r1) a.op=IR_MOV_RR64;
            else continue;
            i=j; changed=true; continue;
        }
        if (k==IR_MOV_RR64 && m==IR_ADD_RI64 && a.r1==b.r1 && t<n && p[t].op==IR_XMEM &&
            p[t].r2==a.r1 && !(live[j]&flags) && a.r1!=a.r2 && !(d&stack) && !(gp(a.r2)&stack)) {
            // Sink a constant base adjustment into every displacement, without
            // moving loads or breaking a carry dependency between them.
            unsigned end=t;
            while (end<n && p[end].op==IR_XMEM && p[end].r2==a.r1 && !index_tag(p[end]) &&
                   p[end].r1!=a.r1 && p[end].r1!=a.r2 && signed32(b.imm+p[end].imm)) {
                if (!(live[end]&d)) {
                    for (unsigned z=t; z<=end; ++z) if (p[z].op==IR_XMEM) {
                        p[z].r2=a.r2; p[z].imm+=b.imm;
                    }
                    a.op=b.op=IR_NOP; i=end; changed=true; break;
                }
                end=next(end);
            }
            if (a.op==IR_NOP) continue;
        }
        if (k==IR_MOVSXD_RR && m==IR_MOV_RR32 && b.r2==a.r1 && (!(live[j]&d) || b.r1==a.r1)) {
            b.r2=a.r2; a.op=IR_NOP; i=j; changed=true; continue;
        }
        if (k==IR_MOV_RR64 && t<n && b.r1==a.r1 && p[t].op==IR_MOV_RR32 &&
            p[t].r2==a.r1 && p[t].r1==a.r2 && !(live[t]&(d|flags)) && !(gp(a.r2)&stack) &&
            (m==IR_ADD_RI64 || m==IR_SUB_RI64)) {
            b.op=m==IR_ADD_RI64 ? IR_ADD_RI32 : IR_SUB_RI32; b.r1=a.r2;
            a.op=p[t].op=IR_NOP; i=t; changed=true; continue;
        }
        if (k==IR_MOV_RR64 && t < n && b.r1==a.r1 && p[t].op==IR_MOV_RR64 &&
            p[t].r2==a.r1 && p[t].r1==a.r2 && !(gp(a.r2)&stack) &&
            (m==IR_ADD_RI64 || m==IR_SUB_RI64 || m==IR_ADD_RI32 || m==IR_SUB_RI32) && (live[t]&d)) {
            uint32_t z=next(t);
            if (z<n && cmp(p[z].op) && p[z].r1==a.r1 && !(live[z]&d)) {
                p[z].r1=a.r2; if (rr(p[z].op) && p[z].r2==a.r1) p[z].r2=a.r2;
                b.r1=a.r2; a.op=p[t].op=IR_NOP; i=z; changed=true; continue;
            }
        }
        if (commutes(k) && m==IR_MOV_RR64 && b.r1==a.r2 && b.r2==a.r1 && !(live[j]&d) &&
            a.r1!=a.r2 && !((gp(a.r2)|d)&stack)) {
            uint8_t tmp=a.r2; a.r2=a.r1; a.r1=tmp; b.op=IR_NOP; i=j; changed=true; continue;
        }
        if (k==IR_MOV_RM64 && m==IR_CMP_RR64 && b.r1==a.r1 && b.r2!=a.r1 &&
            t<n && p[t].op==IR_JCC && zero_cc(p[t].r1) && !(live[t]&(flags|d))) {
            // Equality is invariant to swapping the compare operands.
            a={IR_XMEM,b.r2,a.r2,a.flags,IR_CMP_RR64,a.imm};
            b.op=IR_NOP; changed=true; i=t; continue;
        }
        // Pull the shift into a constant factor modulo 2^64. Neither
        // the shifted input nor the overflow flags may have a second use.
        if (((imm(k) && m==IR_SHL_I64) || (k==IR_SHL_I64 && imm(m))) &&
            t<n && p[t].op==IR_IMUL_RR64 && a.r1!=b.r1 &&
            ((gp(a.r1)|gp(b.r1))==(gp(p[t].r1)|gp(p[t].r2))) &&
            !(live[t]&(flags|gp(p[t].r2))) && !((gp(a.r1)|gp(b.r1))&stack)) {
            IrOp& factor=imm(k) ? a : b;
            IrOp& sh=imm(k) ? b : a;
            factor.imm<<=sh.r2&63;
            factor.op=IR_MOV_RI64;
            sh.op=IR_NOP; changed=true; i=t; continue;
        }
        if (address(*this,i,j,t,allocated)) { changed=true; i=j; continue; }
        // Collapse a result copy into a single-destination definition. These
        // forms read all their inputs before touching the destination.
        if ((m==IR_MOV_RR64 || (m==IR_MOV_RR32 && writes32(k))) && b.r2==a.r1 &&
            !(live[j]&d) && !(d&stack) && !(gp(b.r1)&stack) &&
            (load(k) || ext(k) || copy(k) || imm(k) || k==IR_IMUL_RRI64 || k==IR_LEA ||
             (k==IR_XMEM && ((uint8_t)a.aux==IR_LEA || load((uint8_t)a.aux)))) &&
            !(k==IR_LEA && a.r1==R11)) {
            a.r1=b.r1; b.op=IR_NOP; i=j; changed=true; continue;
        }
        if (k==IR_MOV_RR64 && !(d&stack) && a.r1 != a.r2 && t<n &&
            (arithmetic(m) || (m==IR_XMEM && arithmetic((uint8_t)b.aux))) && b.r1==a.r1 &&
            (p[t].op==IR_MOV_RR64 || (p[t].op==IR_MOV_RR32 && writes32(m))) &&
            p[t].r2==a.r1 && !(live[t]&d)) {
            uint8_t dst=p[t].r1;
            if (dst==a.r2 && !(gp(dst)&stack)) {
                if (m==IR_XMEM && index_tag(b)) continue;
                if (has_b(m) && b.r2==a.r1) b.r2=dst;
                b.r1=dst; a.op=p[t].op=IR_NOP; changed=true; i=t; continue;
            }
            if (commutes(m) && b.r2==dst && !(gp(dst)&stack)) {
                b.r1=dst; b.r2=a.r2; a.op=p[t].op=IR_NOP; changed=true; i=t; continue;
            }
        }
        if (k==IR_MOV_RR64 && a.r1!=a.r2 && !(d&stack) && !(gp(a.r2)&stack) &&
            m==IR_XMEM && !index_tag(b) && arithmetic((uint8_t)b.aux) && b.r1==a.r1) {
            // Coalesce an entire two-address chain (e.g. add/adc on one accumulator).
            uint32_t end=j;
            while (end<n && p[end].r1==a.r1 && (arithmetic(p[end].op) ||
                   (p[end].op==IR_XMEM && !index_tag(p[end]) && arithmetic((uint8_t)p[end].aux))) &&
                   (!has_b(p[end].op) || (p[end].r2!=a.r1 && p[end].r2!=a.r2))) end=next(end);
            if (end<n && p[end].op==IR_MOV_RR64 && p[end].r1==a.r2 && p[end].r2==a.r1 && !(live[end]&d)) {
                for (uint32_t l=j; l<end; ++l) if (p[l].op!=IR_NOP) p[l].r1=a.r2;
                a.op=p[end].op=IR_NOP; i=end; changed=true; continue;
            }
        }
        if (k==IR_ADD_RI64 && load(m) && b.r2==a.r1 && !(live[i]&flags) &&
            (b.r1==a.r1 || !(live[j]&d)) && signed32(a.imm+b.imm) && !(d&stack)) {
            b.imm+=a.imm; a.op=IR_NOP; changed=true; i=j; continue;
        }
        if (k==IR_MOV_RR64 && m==IR_ADD_RI64 && b.r1==a.r1 && t<n && load(p[t].op) &&
            p[t].r2==a.r1 && !(live[j]&flags) && (p[t].r1==a.r1 || !(live[t]&d)) &&
            signed32(b.imm+p[t].imm) && !(d&stack)) {
            p[t].imm+=b.imm; p[t].r2=a.r2; a.op=b.op=IR_NOP; changed=true; i=t; continue;
        }
        if (k==IR_MOV_RR64 && m==IR_ADD_RR64 && b.r1==a.r1 && !((gp(a.r1)|gp(a.r2))&stack) && !(live[j]&flags) &&
            a.r1!=b.r2 && allocated && b.r2!=RSP) {
            b={IR_XMEM,a.r1,a.r2,0,IR_LEA|((uint32_t)(b.r2+1)<<8),0};
            a.op=IR_NOP; changed=true; i=j; continue;
        }
        if ((k==IR_MOV_RM64 || k==IR_MOV_RM32 || (k==IR_XMEM && (a.aux&255)==IR_MOV_RM64)) &&
            commutes(m) && !mul(m) && b.r1==a.r1 && b.r2!=a.r1 && !(live[j]&gp(b.r2)) &&
            ((m>=IR_ADD_RR32)==(k==IR_MOV_RM32))) {
            a={IR_XMEM,b.r2,a.r2,a.flags,(k==IR_XMEM ? a.aux&~255u : 0u)|m,a.imm};
            b={IR_MOV_RR64,b.r1,b.r2,0,0,0}; changed=true; i=j; continue;
        }
        if ((k==IR_MOV_RM64 || k==IR_MOV_RM32 || (k==IR_XMEM && (a.aux&255)==IR_MOV_RM64)) &&
            rr(m) && !test(m) && b.r1!=a.r1 && b.r2==a.r1 && !(live[j]&d) &&
            ((m>=IR_ADD_RR32)==(k==IR_MOV_RM32))) {
            a={IR_XMEM,b.r1,a.r2,a.flags,(k==IR_XMEM ? a.aux&~255u : 0u)|m,a.imm};
            b.op=IR_NOP; changed=true; i=j; continue;
        }
        if (k==IR_IMUL_RRI64 && a.imm && !(a.imm&(a.imm-1)) && !(live[i]&flags) && a.r1!=a.r2 &&
            i+1<j && !p[i+1].flags) {
            p[i+1]={IR_SHL_I64,a.r1,(uint8_t)(__ffsll(a.imm)-1),0,0,0};
            a.op=IR_MOV_RR64; changed=true; ++i; continue;
        }
        if (k==IR_IMUL_RRI64 && a.imm && !(a.imm&(a.imm-1)) && a.r1==a.r2 && !(live[i]&flags)) {
            a.op=IR_SHL_I64; a.r2=__ffsll(a.imm)-1; changed=true;
        }
        if (test(m) && b.r1==a.r1 && b.r2==a.r1 && t<n && p[t].op==IR_JCC &&
            (p[t].r1==CC_E || p[t].r1==CC_NE) && !(live[t]&flags) &&
            ((arithmetic(k) && !mul(k) && k!=IR_NOT32 && k!=IR_NOT64 && (!shift(k) || (a.r2&63))) ||
             (k==IR_XMEM && arithmetic((uint8_t)a.aux))) &&
            (m==IR_TEST_RR64 || writes32(k))) {
            b.op=IR_NOP; changed=true; i=t; continue;
        }
        if (k==IR_MOV_RR64 && m==IR_SHR_I64 && b.r1==a.r1 && b.r2>0 && b.r2<64 &&
            t<n && !((d|gp(a.r2))&stack) && !(live[j]&flags)) {
            // (x >> k) | (x << (64-k)) -- only if neither intermediate escapes.
            unsigned u=t;
            bool saved=p[t].op==IR_MOV_RR64 && p[t].r2==a.r1;
            if (saved) u=next(t);
            unsigned v=u<n ? next(u) : n, w=v<n ? next(v) : n;
            uint8_t r=saved?p[t].r1:a.r1;
            if (w<n && p[u].op==IR_MOV_RR64 && p[u].r2==a.r2 && r!=p[u].r1 &&
                a.r2!=a.r1 && r!=a.r2 && p[v].op==IR_SHL_I64 && p[v].r1==p[u].r1 &&
                p[v].r2+b.r2==64 && p[w].op==IR_OR_RR64 && p[w].r1==p[u].r1 && p[w].r2==r &&
                !(live[w]&(flags|gp(r)|(a.r1==p[w].r1 ? 0 : d)))) {
                a.op=b.op=p[w].op=IR_NOP; if (saved) p[t].op=IR_NOP;
                p[v].op=IR_ROL_I64; i=w; changed=true; continue;
            }
        }
        if (k==IR_MOV_RR32 && m==IR_MOV_RR32 && a.r1==b.r2 && a.r1!=b.r1 && !(live[j]&d)) {
            b.r2=a.r2; a.op=IR_NOP; changed=true; i=j; continue;
        }
    }
    return changed;
}

__device__ void Function::finish(IrFuncMeta& fm, bool canary) {
    bool frame=has_call||has_asm;
    // Only the surviving frame references and actually clobbered saved
    // registers need space. Keep the original extent for escaped addresses.
    unsigned size=has_asm ? (unsigned)p[2].imm : 0;
    Mask defs=0;
    for (uint32_t i=3+lane_id(); i<n-2; i+=32) {
        const IrOp& o=p[i];
        Effect e=effect(o);
        defs|=e.def;
        frame|=((e.use|e.def)&stack)!=0;
        if (!(e.use&gp(RBP))) continue;
        if (o.op==IR_LEA || (o.op==IR_XMEM && (index_tag(o) || (uint8_t)o.aux==IR_LEA)))
            size=p[2].imm;
        else if ((int32_t)o.imm<0) size=max(size,0u-(uint32_t)o.imm);
    }
    for (int d=16; d; d/=2) size=max(size,__shfl_xor_sync(warp,size,d));
    defs=warp_union(defs)&O2_CALLEE_REGS;
    fm.used_callee_mask=(uint8_t)(((defs>>RBX)&1u)|((defs>>12)<<1));
    frame=__any_sync(warp,frame||defs);
    // Metadata is private to each lane. Later cooperative relocation must
    // use an identical layout, even though only lane zero writes the code.
    // GAS emits the canary at -8(%rbp), even when D2 promoted every local.
    // Keep the saves below it and the return address of nested calls below both.
    unsigned base=canary && !size ? 8u : (size+7u)&~7u;
    fm.callee_save_base=-(int32_t)(base+8);
    if (lane_id()) return;
    if (!frame) p[0].op=p[1].op=p[2].op=p[n-2].op=IR_NOP;
    else p[2].imm=(base+8u*__popc(fm.used_callee_mask)+15u)&~15u;
}

// A fixed SysV frame is 16-byte aligned. Remove dynamic call padding only
// when no temporary pushes or explicit RSP manipulation can affect it.
__device__ bool align_calls(Function& f) {
    IrOp* p=f.p;
    unsigned lane=lane_id();
    bool variable=false;
    // A block can start with a pending expression push. Propagate its stack
    // parity. The call wrapper and stack arguments occupy multiples of 16;
    // their own alignment operation and restore cancel as a pair.
    auto* parity=reinterpret_cast<unsigned*>(f.ws->in[0]);
    auto* queue=reinterpret_cast<unsigned*>(f.ws->in[1]);
    for (unsigned b=lane; b<f.blocks; b+=32) {
        unsigned delta=0;
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]); i+2<f.n && i<f.ws->begin[b+1]; ++i) {
            const IrOp& o=p[i];
            if (o.op==IR_PUSH || o.op==IR_POP) delta^=1;
            else if (has_a(o.op) && o.r1==RSP && (effect(o).def&gp(RSP))) {
                if ((o.op==IR_SUB_RI64 || o.op==IR_ADD_RI64) && !(o.imm&7)) delta^=(o.imm>>3)&1;
                else if (!(o.op==IR_AND_RI64 && o.imm==(uint64_t)-16) &&
                         !(o.op==IR_MOV_RM64 && o.r2==RSP && !o.imm)) variable=true;
            }
        }
        f.ws->gen[b]=delta;
        parity[b]=b ? 0 : 1;
    }
    if (__any_sync(warp,variable)) return false;
    __syncwarp();
    // Every (block, parity) can enter the frontier only once. Process
    // exact hop layers so the original depth bound and ambiguous paths
    // retain their wrappers. The second input bank holds 2*(blocks+1) words.
    const unsigned* links=f.ws->fast && f.blocks<=fast_blocks ? f.ws->fast->successor : f.ws->successor;
    if (!lane) queue[0]=0;
    __syncwarp();
    unsigned first=0, tail=1;
    for (unsigned step=0; first<tail; ++step) {
        if (step>min(1024u,f.blocks)) return false;
        unsigned end=tail;
        for (unsigned base=first;base<end;base+=32) {
            unsigned pair=0, odd=0;
            bool active=base+lane<end;
            if (active) {
                unsigned item=queue[base+lane], b=item>>1;
                pair=links[b];
                odd=(item&1)^unsigned(f.ws->gen[b]);
            }
            #pragma unroll
            for (unsigned shift=0;shift<=16;shift+=16) {
                unsigned dest=(pair>>shift)&65535, bit=1u<<odd;
                bool add=active && dest<f.blocks && !(atomicOr(parity+dest,bit)&bit);
                unsigned mask=__ballot_sync(warp,add);
                if (add) queue[tail+__popc(mask&((1u<<lane)-1))]=2*dest+odd;
                tail+=__popc(mask);
            }
        }
        first=end;
        __syncwarp();
    }
    bool changed=false;
    for (unsigned b=lane; b<f.blocks; b+=32) {
        if (parity[b]!=1 && parity[b]!=2) continue;
        bool odd=parity[b]==2;
        unsigned end=f.ws->begin[b+1];
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]); i+5<end; ++i) {
            if (p[i].op==IR_PUSH || p[i].op==IR_POP ||
                ((p[i].op==IR_ADD_RI64 || p[i].op==IR_SUB_RI64) && p[i].r1==RSP && (p[i].imm&8))) odd=!odd;
            if (p[i].op!=IR_MOV_RR64 || p[i].r1!=R11 || p[i].r2!=RSP ||
                p[i+1].op!=IR_SUB_RI64 || p[i+1].r1!=RSP || p[i+1].imm!=16 ||
                p[i+2].op!=IR_AND_RI64 || p[i+2].r1!=RSP || p[i+2].imm!=(uint64_t)-16 ||
                p[i+3].op!=IR_MOV_MR64 || p[i+3].r1!=RSP || p[i+3].r2!=R11 || p[i+3].imm ||
                (f.live[i+3]&(gp(R11)|flags))) continue;
            unsigned j=i+4;
            bool stacked=p[j].op==IR_SUB_RI64 && p[j].r1==RSP && p[j].imm &&
                         !(p[j].imm&15) && p[j].imm<=INT32_MAX;
            unsigned bytes=stacked ? p[j++].imm : 0;
            for (; j<end; ++j) {
                uint8_t k=p[j].op;
                if (k==IR_CALL_SYM || k==IR_CALL_R64) break;
                if (stacked && k==IR_MOV_MR64 && p[j].r1==RSP && p[j].r2!=RSP && p[j].imm<=bytes-8) continue;
                Effect e=effect(p[j]);
                if (((e.use|e.def)&gp(RSP)) || k==IR_ASM_BARRIER || k==IR_INLINE_ASM) break;
            }
            unsigned restore=j+1+(unsigned)stacked;
            if (restore>=end || (p[j].op!=IR_CALL_SYM && p[j].op!=IR_CALL_R64) ||
                (stacked && (p[j+1].op!=IR_ADD_RI64 || p[j+1].r1!=RSP || p[j+1].imm!=bytes)) ||
                p[restore].op!=IR_MOV_RM64 || p[restore].r1!=RSP || p[restore].r2!=RSP || p[restore].imm) continue;
            for (unsigned z=i;z<i+4;++z) p[z].op=IR_NOP;
            if (odd && stacked) {
                p[i+4].imm+=8; p[j+1].imm+=8;
            } else if (odd) {
                p[i]={IR_SUB_RI64,RSP,0,p[i].flags,0,8};
                p[restore]={IR_LEA,RSP,RSP,0,0,8};
                changed=true; i=restore; continue;
            }
            p[restore].op=IR_NOP; changed=true; i=restore;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// If-convert tiny register-only diamonds on a loop backedge. Each candidate
// lies within one fallthrough block and the compare immediately before it.
// Arithmetic is speculative only for non-trapping, independent GP updates;
// neither memory nor flags may escape the region.
__device__ bool select_updates(Function& f) {
    unsigned lane=lane_id();
    IrOp* p=f.p;
    unsigned pick=f.n;
    for (unsigned b=lane; b+1<f.blocks; b+=32) {
        unsigned j=f.ws->begin[b+1]-1;
        if (p[j].op!=IR_JCC || p[j].imm<=j || p[j].flags) continue;
        unsigned join=p[j].imm;
        unsigned x=f.next(j);
        if (x>=join) continue;
        unsigned y=f.next(x);
        if (y>=join || f.skip(y+1)!=f.skip(join) || (f.live[y]&flags)) continue;
        unsigned c=j-1;
        while (c && p[c].op==IR_NOP && !p[c].flags) --c;
        if (!cmp(p[c].op) || y-c<6) continue;
        const IrOp& a=p[x]; const IrOp& d=p[y];
        bool lea=d.op==IR_XMEM && (uint8_t)d.aux==IR_LEA;
        if (!rr(a.op) || cmp(a.op) || (!lea && (!rr(d.op) || cmp(d.op))) || a.r1==d.r1 ||
            (effect(d).use&gp(a.r1)) || ((effect(a).use|effect(d).use|gp(d.r1))&stack)) continue;
        unsigned last=f.ws->begin[f.ws->block[join]+1]-1;
        if (!branch(p[last].op) || p[last].imm>c || p[last].imm+64<c) continue;
        if (__popcll(caller&~(f.live[c]|effect(p[c]).use|gp(a.r1)|gp(a.r2)|gp(d.r1)|gp(d.r2)))<2) continue;
        pick=min(pick,j);
    }
    for (unsigned step=16;step;step>>=1) pick=min(pick,__shfl_xor_sync(warp,pick,step));
    if (pick==f.n) return false;
    unsigned c=pick-1;
    while (c && p[c].op==IR_NOP && !p[c].flags) --c;
    unsigned x=f.next(pick), y=f.next(x);
    IrOp cmp_op=p[c], a=p[x], b=p[y];
    uint32_t cc=p[pick].r1^1u;
    Mask free=caller&~(f.live[c]|effect(cmp_op).use|gp(a.r1)|gp(a.r2)|gp(b.r1)|gp(b.r2));
    uint8_t r=__ffsll(free)-1, s=__ffsll(free&(free-1))-1;
    bool sets=(a.op==IR_SUB_RR64 || a.op==IR_SUB_RR32) &&
              cmp_op.op==(a.op==IR_SUB_RR64 ? IR_CMP_RR64 : IR_CMP_RR32) &&
              cmp_op.r1==a.r1 && cmp_op.r2==a.r2;
    // Place the flag-producing subtraction last, or retain the original CMP.
    __syncwarp();
    for (unsigned i=c+lane; i<=y; i+=32) p[i].op=IR_NOP;
    __syncwarp();
    if (!lane) {
        unsigned w=c;
        p[w++]={IR_MOV_RR64,r,a.r1,cmp_op.flags,0,0};
        if (b.op==IR_XMEM) { IrOp sum=b; sum.r1=s; p[w++]=sum; }
        else if (b.op==IR_ADD_RR64) p[w++]={IR_XMEM,s,b.r1,0,IR_LEA|((uint32_t)(b.r2+1)<<8),0};
        else {
            p[w++]={IR_MOV_RR64,s,b.r1,0,0,0};
            p[w++]={b.op,s,b.r2,0,0,0};
        }
        p[w++]={a.op,r,a.r2,0,0,0};
        if (!sets) { cmp_op.flags=0; p[w++]=cmp_op; }
        p[w++]={IR_CMOV64,a.r1,r,0,cc,0};
        p[w++]={IR_CMOV64,b.r1,s,0,cc,0};
    }
    __syncwarp();
    return true;
}

// Reload forwarding for non-escaping frame slots left in memory by coloring.
// Each replacement is dominated by a store and confined to the same block.
// A store can disappear only if all references are accounted for, or if it
// is overwritten before the next edge. Use a free register across the whole
// interval; never reuse flags, or infer aliasing from a pointer's value.
__device__ __noinline__ bool forward_slots(Function& f) {
    unsigned lane=lane_id();
    bool changed=false;
    unsigned cap=f.slot_cap();
    const unsigned* widths=f.ws->busy;
    const unsigned* refs=widths+3*cap;
    for (unsigned b=lane; b<f.blocks; b+=32) {
        unsigned end=f.ws->begin[b+1];
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]); i<end; ++i) {
            IrOp& a=f.p[i];
            if (!store(a.op) || a.r1!=RBP || !a.imm || a.imm<(uint64_t)-(int)(8*cap) || (a.imm&7)) continue;
            unsigned slot=(-a.imm-1)/8;
            if (widths[slot]!=8 && widths[slot]!=4) continue;
            unsigned count=1, last=i;
            bool overwritten=false;
            for (unsigned j=i+1; j<end && j-i<=96; ++j) {
                const IrOp& o=f.p[j];
                if (o.op==IR_CALL_SYM || o.op==IR_CALL_R64 || o.op==IR_ASM_BARRIER || o.op==IR_INLINE_ASM) break;
                if (o.imm!=a.imm) continue;
                if (store(o.op) && o.r1==RBP) { overwritten=true; break; }
                if (load(o.op) && o.r2==RBP) { last=j; ++count; }
                if (o.op==IR_XMEM && o.r2==RBP) break;
            }
            bool dead=overwritten || refs[slot]==count;
            if (last==i) {
                if (dead) { a.op=IR_NOP; changed=true; }
                continue;
            }
            Mask free=caller&~f.live[i], same=gp(a.r2)&~stack;
            for (unsigned j=i+1; j<last; ++j) {
                Effect e=effect(f.p[j]);
                same&=~e.def; free&=~(e.use|e.def);
            }
            if (!same && (!dead || !free)) continue;
            uint8_t r=__ffsll(same ? same : free)-1;
            for (unsigned j=i+1; j<=last; ++j) {
                IrOp& o=f.p[j];
                if (!load(o.op) || o.r2!=RBP || o.imm!=a.imm) continue;
                o.op=reload_op(o.op);
                o.r2=r;
            }
            for (unsigned j=i; j<last; ++j) f.live[j]|=gp(r);
            if (dead) {
                if (same) a.op=IR_NOP;
                else { a.op=IR_MOV_RR64; a.r1=r; }
            }
            changed=true;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// An inlined pointer parameter can be spilled through several private
// slots before its fields are finally read. Rematerialize its exact LEA
// at each dominated reload. The object itself may be aliased: only the
// slot carrying the pointer must be private and have one access width.
__device__ __noinline__ bool remat_addresses(Function& f, unsigned lo, unsigned hi) {
    bool changed=false;
    const unsigned cap=f.slot_cap();
    for (unsigned i=lo;i<hi;++i) {
        const IrOp& a=f.p[i];
        if (a.op!=IR_MOV_MR64 || a.r1!=RBP || (a.imm&7) || a.imm<-(uint64_t)(8*cap) ||
            f.ws->busy[(-a.imm-1)/8]!=8) continue;
        uint8_t reg=a.r2;
        for (unsigned t=i;t>lo && i-t<160;) {
            const IrOp& def=f.p[--t];
            if (def.op==IR_INLINE_ASM || def.op==IR_ASM_BARRIER) break;
            if (!(effect(def).def&gp(reg))) continue;
            if (def.op==IR_MOV_RR64) { reg=def.r2; continue; }
            if (def.op!=IR_LEA || def.r2!=RBP || def.r1==R11 || !def.aux) break;
            for (unsigned j=i+1;j<hi && j-i<=256;++j) {
                IrOp& u=f.p[j];
                if (u.op==IR_INLINE_ASM || u.op==IR_ASM_BARRIER) break;
                if (u.imm!=a.imm) continue;
                if ((store(u.op) && u.r1==RBP) || (u.op==IR_XMEM && u.r2==RBP)) break;
                if (u.op==IR_MOV_RM64 && u.r2==RBP && u.r1!=R11 && !(gp(u.r1)&stack)) {
                    u={IR_LEA,u.r1,RBP,u.flags,def.aux,def.imm};
                    changed=true;
                }
            }
            break;
        }
    }
    return changed;
}

// Extend a private frame value through a straight-line trace. An exit may
// leave the trace after any compare; the store stays in memory for those
// paths. No interior target or register definition may enter the interval.
__device__ __noinline__ bool trace_reloads(Function& f) {
    unsigned cap=f.slot_cap();
    bool changed=false;
    for (unsigned b=lane_id(); b<f.blocks; b+=32) {
        unsigned first=f.ws->begin[b];
        if (b && !f.p[first].flags && f.p[first-1].op==IR_JCC) continue;
        unsigned end=f.ws->begin[b+1];
        while (end<f.n && f.p[end-1].op==IR_JCC && !f.p[end].flags)
            end=f.ws->begin[f.ws->block[end]+1];
        for (unsigned i=max(first,3u); i<end; ++i) {
            IrOp& o=f.p[i];
            bool wr=o.op==IR_MOV_MR64 || o.op==IR_MOV_MR32;
            if (!(wr ? o.r1==RBP : (o.op==IR_MOV_RM64 || o.op==IR_MOV_RM32) && o.r2==RBP) ||
                (o.imm&7) || o.imm<-(uint64_t)(8*cap) || f.ws->busy[(-o.imm-1)/8]!=mem_width(o.op)) continue;
            uint8_t src=wr ? o.r2 : o.r1;
            Mask same=gp(src)&~stack, free=caller&~(f.live[i]|gp(src));
            if (i+1>=end || f.p[i+1].op!=IR_NOP) free=0;
            unsigned last=i, count=0;
            Mask choices=0;
            for (unsigned j=i+1; j<end && j-i<=192 && (free|same); ++j) {
                const IrOp& x=f.p[j];
                if (x.op==IR_NOP) continue;
                if (x.op==IR_INLINE_ASM || x.op==IR_ASM_BARRIER || x.op==IR_CALL_SYM || x.op==IR_CALL_R64) break;
                if (x.imm==o.imm) {
                    if (store(x.op) && x.r1==RBP) break;
                    if (x.r2==RBP && (load(x.op) || (x.op==IR_XMEM && !index_tag(x) && rr((uint8_t)x.aux)))) {
                        ++count;
                        if (same || count>1) { choices=same ? same : free; last=j; }
                    }
                }
                Effect e=effect(x);
                same&=~e.def;
                free&=~(e.use|e.def);
            }
            if (!choices) continue;
            uint8_t r=__ffsll(choices)-1;
            if (r!=src) f.p[i+1]={IR_MOV_RR64,r,src,0,0,0};
            for (unsigned j=i+1; j<=last; ++j) {
                IrOp& x=f.p[j];
                f.live[j-1]|=gp(r);
                if (x.imm!=o.imm || x.r2!=RBP) continue;
                if (load(x.op)) x={reload_op(x.op),x.r1,r,x.flags,0,0};
                else if (x.op==IR_XMEM && !index_tag(x) && rr((uint8_t)x.aux))
                    x={(uint8_t)x.aux,x.r1,r,x.flags,0,0};
            }
            changed=true;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Track equivalence only along the single fall-through edge. Any other
// predecessor starts a new region, and a clobber kills the cached value.
// Reuse already loaded nonescaping spills without delaying memory reads.
__device__ __noinline__ bool cache_private(Function& f) {
    unsigned lane=lane_id(),cap=f.slot_cap();
    bool changed=false;
    for (unsigned b=lane;b<f.blocks;b+=32) {
        unsigned lo=f.ws->begin[b];
        if (b && !f.p[lo].flags && f.p[lo-1].op==IR_JCC) continue;
        unsigned last=b;
        while (last+1<f.blocks) {
            unsigned next=f.ws->begin[last+1];
            if (f.p[next].flags || f.p[next-1].op!=IR_JCC) break;
            ++last;
        }
        unsigned hi=min(f.n-2,(unsigned)f.ws->begin[last+1]);
        unsigned held[16];
        unsigned valid=0;
        for (unsigned i=max(3u,lo);i<hi;++i) {
            IrOp& o=f.p[i];
            if (o.op==IR_NOP) continue;
            if (o.op==IR_INLINE_ASM || o.op==IR_ASM_BARRIER) { valid=0; continue; }
            bool st=(o.op==IR_MOV_MR64 || o.op==IR_MOV_MR32) && o.r1==RBP;
            bool ld=(o.op==IR_MOV_RM64 || o.op==IR_MOV_RM32 || o.op==IR_MOVSXD_RM) && o.r2==RBP;
            unsigned slot=cap;
            if ((st||ld) && !(o.imm&7) && o.imm>=-(uint64_t)(8*cap)) {
                unsigned s=(-o.imm-1)/8;
                if (f.ws->busy[s]==mem_width(o.op)) slot=s;
            }
            unsigned key=slot&15;
            if (ld && slot<cap && (valid&(1u<<key)) && (held[key]>>4)==slot) {
                uint8_t r=held[key]&15;
                o={reload_op(o.op),o.r1,r,o.flags,0,0};
                changed=true;
            }
            Mask kill=effect(o).def&physical;
            if (kill) for (unsigned m=valid;m;m&=m-1) {
                unsigned t=__ffs(m)-1;
                if (kill&gp(held[t]&15)) valid&=~(1u<<t);
            }
            if ((store(o.op) && o.r1==RBP) || (o.op==IR_XMEM && o.r2==RBP && store((uint8_t)o.aux))) {
                if (o.imm>=-(uint64_t)(8*cap)) valid&=~(1u<<(((-o.imm-1)/8)&15));
            }
            if (slot<cap && !(gp(st?o.r2:o.r1)&stack)) {
                held[key]=(slot<<4)|(st?o.r2:o.r1);
                valid|=1u<<key;
            }
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Forward frame-object addresses through joins and backedges. Each entry
// is unreachable (0), an exact (negative offset, remaining extent), or
// unknown. Joins can only widen, including when a backedge first arrives.
// Reuse transfer scratch after liveness; don't mutate IR until convergence.
__device__ __noinline__ bool field_addresses(Function& f) {
    unsigned lane=lane_id();
    if (f.has_asm || f.blocks>(f.ws->max_blocks==small_blocks ? OPT_OPS : large_ops)/8) return false;
    bool any=false;
    for (unsigned i=lane+3; i<f.n-2; i+=32) {
        const IrOp& o=f.p[i];
        any|=o.op==IR_LEA && o.r2==RBP && o.aux;
    }
    if (!__any_sync(warp,any)) return false;
    constexpr unsigned unknown=~0u;
    unsigned* entry=reinterpret_cast<unsigned*>(f.ws->propagate_mask);
    for (unsigned i=lane; i<16*f.blocks; i+=32) entry[i]=i<16 ? unknown : 0;
    __syncwarp();
    bool apply=false;
    for (unsigned iter=0; iter<64; ++iter) {
        bool changed=false;
        for (unsigned b=lane; b<f.blocks; b+=32) {
            unsigned addr[16];
            // Each source transfers a complete vector before the next round.
            // Atomic reads also allow same-round forwarding between lanes.
            bool reached=true;
            for (unsigned r=0;r<16;++r) {
                addr[r]=atomicAdd(entry+16*b+r,0u);
                reached&=addr[r]!=0;
            }
            if (!reached) continue;
            unsigned end=f.ws->begin[b+1];
            for (unsigned i=max(3u,(unsigned)f.ws->begin[b]); i<end; ++i) {
                IrOp& o=f.p[i]; uint8_t k=o.op;
                if (k==IR_NOP) continue;
                Effect e=effect(o);
                if (apply) {
                    bool wr=store(k) || sse_store(k);
                    bool alu=k==IR_XMEM && !index_tag(o) && rr((uint8_t)o.aux);
                    if (wr || load(k) || sse_load(k) || alu) {
                        uint8_t& base=wr ? o.r1 : o.r2;
                        unsigned a=addr[base];
                        unsigned bytes=alu ? ((uint8_t)o.aux>=IR_ADD_RR32 ? 4 : 8) : mem_width(k);
                        if (a!=unknown && o.imm<(a&65535) && o.imm+bytes<=(a&65535)) {
                            base=RBP; o.imm-=a>>16; changed=true;
                        }
                    }
                }
                unsigned value=unknown;
                if (k==IR_LEA && o.r2==RBP && o.aux && o.aux<65536 &&
                    -o.imm<65535 && -o.imm>=o.aux) value=(unsigned(-o.imm)<<16)|o.aux;
                else if (k==IR_MOV_RR64) value=addr[o.r2];
                else if (k==IR_LEA || k==IR_ADD_RI64 || k==IR_SUB_RI64) {
                    unsigned a=addr[k==IR_LEA ? o.r2 : o.r1];
                    uint64_t off=k==IR_SUB_RI64 ? -o.imm : o.imm;
                    if (a!=unknown && off<(a&65535)) value=a-unsigned(off)*65537u;
                }
                for (Mask m=e.def&physical; m; m&=m-1) addr[__ffsll(m)-1]=value;
            }
            if (apply) continue;
            auto merge=[&](unsigned to) {
                for (unsigned r=0;r<16;++r) {
                    unsigned* d=entry+16*to+r;
                    unsigned v=addr[r];
                    unsigned old=atomicCAS(d,0u,v);
                    if (old==0) changed=true;
                    else if (old!=v && old!=unknown) { atomicExch(d,unknown); changed=true; }
                }
            };
            const IrOp& last=f.p[end-1];
            if (branch(last.op)) merge(f.ws->block[last.imm]);
            if (b+1<f.blocks && last.op!=IR_JMP && !(last.op==IR_CASE && last.r1)) merge(b+1);
        }
        __syncwarp();
        if (apply) return __any_sync(warp,changed);
        apply=!__any_sync(warp,changed);
    }
    return false;
}

// Only previously address-taken slots need another escape check. Reclaim
// them after temporary coloring, when inlined pointer parameters disappear.
__device__ __noinline__ bool reclassify_frame(Function& f) {
    unsigned cap=f.slot_cap(), lane=lane_id();
    unsigned* width=f.ws->busy;
    unsigned* now=width+3*cap;
    for (unsigned s=lane; s<cap; s+=32) now[s]=0;
    __syncwarp();
    bool unknown=false;
    for (unsigned i=lane+3; i<f.n-2; i+=32) {
        const IrOp& o=f.p[i];
        uint8_t k=o.op;
        if ((store(k)||sse_store(k)) ? o.r1!=RBP :
            (o.r2!=RBP || !(load(k)||sse_load(k)||k==IR_LEA||k==IR_XMEM))) continue;
        int64_t d=(int32_t)o.imm;
        if (d>=0) continue;
        unsigned bytes=k==IR_LEA ? o.aux : mem_width(k);
        if (k==IR_XMEM) {
            if (index_tag(o) || !rr((uint8_t)o.aux)) { unknown=true; continue; }
            bytes=(uint8_t)o.aux>=IR_ADD_RR32 ? 4 : 8;
        }
        if (!bytes || d+bytes>0) { unknown=true; continue; }
        unsigned lo=(-d-bytes)/8, hi=(-d-1)/8;
        bool eligible=!(d&7) && k!=IR_LEA && !sse_load(k) && !sse_store(k);
        unsigned mark=eligible ? bytes : 256u;
        // A pointer used for a field or assignment may only disappear
        // after GP coloring. Retry XMM promotion for newly private doubles.
        // Do not recycle an earlier spill or an ALU memory operand.
        if (f.has_fp && !f.has_asm && !(d&7) &&
            ((k==IR_MOVSD_XM && o.r1<8) || (k==IR_MOVSD_MX && o.r2<8))) mark=512u;
        if (k==IR_XMEM) mark|=1024u;
        for (unsigned s=lo; s<=hi && s<cap; ++s) atomicOr(now+s,mark);
    }
    if (__any_sync(warp,unknown)) return false;
    __syncwarp();
    bool retry=false;
    for (unsigned s=lane; s<cap; s+=32) if (width[s]&256u) {
        unsigned m=now[s];
        if (m==512u || m==520u) retry=true;
        else m=(m&512u) ? 256u : m&1023u;
        width[s]=m;
    }
    __syncwarp();
    return __any_sync(warp,retry);
}

// A second opportunity for slots that were not among the hottest whole
// ranges. Reuse the same interference solver, including all precolors and
// caller-clobbers. Don't make a failed speculative rename visible.
__device__ __noinline__ bool color_frame(Function& f, IrFuncMeta& fm) {
    unsigned lane=lane_id(), cap=f.slot_cap();
    unsigned limit=min(cap,(unsigned)min(f.p[2].imm/8,(uint64_t)cap));
    unsigned* width=f.ws->busy;
    unsigned* count=width+2*cap;
    const unsigned* weights=f.has_dispatch ? nullptr : loop_weights(f);
    for (unsigned s=lane; s<limit; s+=32) count[s]=0;
    __syncwarp();
    for (unsigned i=lane+3; i<f.n-2; i+=32) {
        const IrOp& o=f.p[i];
        int d=(int32_t)o.imm;
        if (d>=0 || (d&7) || d<-(int)(8*limit)) continue;
        unsigned s=(-1-d)/8;
        unsigned weight=weights ? weights[f.ws->block[i]] : 1;
        if ((load(o.op) && o.r2==RBP) || (store(o.op) && o.r1==RBP)) atomicAdd(count+s,weight);
        if (o.op==IR_XMEM && o.r2==RBP) {
            if (index_tag(o) || !rr((uint8_t)o.aux)) atomicOr(width+s,256u);
            else atomicAdd(count+s,weight);
        }
    }
    __syncwarp();
    bool any=false;
    for (unsigned base=0; base<limit; base+=47) {
        Mask m=0;
        for (unsigned t=lane; t<47 && base+t<limit; t+=32) {
            unsigned s=base+t;
            if (width[s]<=8 && __popc(width[s])==1 && count[s]) m|=gp(t);
        }
        m=warp_union(m);
        if (!m) continue;
        f.bank=base; f.bank_slots=m;
        if (!f.analyze(false) || !f.allocate(fm)) return false;
        any=true;
    }
    f.bank_slots=0;
    return !any || f.analyze(false);
}

// Both frame locals and parser temporaries reuse names in unrelated blocks.
// Precolor a closed interval with a locally idle volatile register so a single
// constrained use doesn't tie that name to a callee-save across the CFG.
__device__ __noinline__ bool color_temporaries(Function& f) {
    bool changed=false;
    constexpr Mask temps=vars;
    for (unsigned b=lane_id(); b<f.blocks; b+=32) {
        unsigned end=f.ws->begin[b+1];
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]); i<end; ++i) {
            IrOp& a=f.p[i];
            if (a.op==IR_NOP || (!has_a(a.op) && a.op!=IR_SETCC)) continue;
            Effect start=effect(a);
            Mask m=start.def&temps;
            if (!m || (start.use&m) || !(f.live[i]&m)) continue;
            Mask free=caller&~(f.live[i]|start.def);
            unsigned j=i;
            while (j+1<end && free && (f.live[j]&m)) {
                Effect e=effect(f.p[++j]);
                free&=~e.def;
            }
            if (!free || (f.live[j]&m)) continue;
            // Liveness at the defining instruction already includes any
            // physical input read later without a fresh definition.
            uint8_t r=__ffsll(m)-1;
            if (a.op==IR_MOV_RR64 && (free&gp(a.r2))) free=gp(a.r2);
            uint8_t c=__ffsll(free)-1;
            for (unsigned t=i; t<=j; ++t) {
                IrOp& o=f.p[t];
                if (has_a(o.op) && o.r1==r) o.r1=c;
                if (has_b(o.op) && o.r2==r) o.r2=c;
                if (o.op==IR_XMEM && (o.aux>>16)==r+1u) o.aux=(o.aux&65535u)|((c+1u)<<16);
                if (o.op==IR_MOV_RR64 && o.r1==o.r2) o.op=IR_NOP;
                if (t<j) f.live[t]=(f.live[t]&~m)|gp(c);
            }
            changed=true;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Sink a result register through a closed two-address expression. A
// destination may be an input of the first op, but must otherwise be idle;
// no implicit operands or live-out values can be renamed this way.
__device__ __noinline__ bool coalesce_chain(Function& f, unsigned first, unsigned end) {
    bool changed=false;
    for (unsigned i=first; i<end; ++i) {
        IrOp& a=f.p[i];
        if (!(copy(a.op) || ext(a.op) || imm(a.op) || load(a.op) || a.op==IR_LEA || a.op==IR_IMUL_RRI64 ||
              (a.op==IR_XMEM && ((uint8_t)a.aux==IR_LEA || load((uint8_t)a.aux))))) continue;
        uint8_t tmp=a.r1;
        if ((gp(tmp)&stack) || (tmp==R11 && a.op==IR_LEA)) continue;
        Mask busy=stack|gp(tmp);
        uint8_t last=a.op;
        for (unsigned j=i+1; j<end && j-i<=64; ++j) {
            IrOp& op=f.p[j];
            if (op.op==IR_NOP) continue;
            if ((op.op==IR_MOV_RR64 || (op.op==IR_MOV_RR32 && writes32(last))) && op.r2==tmp &&
                !(busy&gp(op.r1)) && !(f.live[j]&gp(tmp))) {
                a.r1=op.r1;
                for (unsigned t=i+1; t<j; ++t) {
                    IrOp& z=f.p[t];
                    if (z.op!=IR_NOP && z.r1==tmp && arithmetic(z.op)) z.r1=op.r1;
                }
                op.op=IR_NOP; i=j; changed=true; break;
            }
            if (branch(op.op) || op.op==IR_INLINE_ASM || op.op==IR_ASM_BARRIER ||
                op.op==IR_CALL_SYM || op.op==IR_CALL_R64) break;
            Effect e=effect(op);
            if ((e.use|e.def)&gp(tmp)) {
                if (!arithmetic(op.op) || op.r1!=tmp || (has_b(op.op) && op.r2==tmp)) break;
                last=op.op;
            }
            busy|=e.use|e.def;
        }
    }
    return changed;
}

// Guarded versions for integer mode arguments of large internal functions.
// Callers only supply profitability hints; a wrong or incomplete hint cannot
// change semantics. Each selected value is rechecked at the ABI entry.
constexpr unsigned mode_args=12, max_versions=4;
using Tuple = unsigned long long;
struct Modes {
    Tuple sites[max_versions];
    unsigned arity;
    unsigned mask;
};

__device__ inline unsigned mode_hash(unsigned tu, unsigned sym, unsigned size) {
    return (tu*0x9e3779b9u + sym*0x85ebca6bu)%size;
}

__global__ void index_modes(const FuncJob* jobs, const IrFuncMeta* meta, const TuEnv* envs,
                            unsigned count, Modes* hints, unsigned* table) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const FuncJob& j=jobs[i];
    const TuEnv& env=envs[j.tu_id];
    const unsigned n=meta[i].ir_len;
    if (j.error_code || !n || (env.compile_flags&CF_KERNEL_MODEL) || j.type_id>=env.num_types ||
        j.sym_id>=env.num_syms || (j.func_flags&(32u|512u))) return;
    const SymRec& s=env.syms[j.sym_id];
    const TypeRec& ft=env.types[j.type_id];
    if (!s.is_defined || s.linkage!=LINK_STATIC || s.is_weak || s.is_alias || s.no_inline ||
        s.keep_out_of_line || s.asm_name_len || s.section!=SEC_TEXT || ft.kind!=TY_FUNC ||
        !ft.members_count || ft.members_count>mode_args || ft.is_variadic || ft.base>=env.num_types ||
        ty_is_agg(env.types[ft.base])) return;
    unsigned mask=0;
    for (unsigned a=0; a<ft.members_count; ++a) {
        const TypeRec& t=env.types[env.params[ft.members_start+a].type_id];
        if (!(ty_is_int(t) || t.kind==TY_PTR) || t.size>8 || t.addr_space) return;
        if (t.size==4) mask|=1u<<a;
    }
    if (!mask) return;
    hints[i].arity=ft.members_count;
    hints[i].mask=mask;
    unsigned size=count*2, pos=mode_hash(j.tu_id,j.sym_id,size);
    while (atomicCAS(table+pos,0u,i+1)) if (++pos==size) pos=0;
}

__device__ inline void suggest(Tuple* best, Tuple tuple) {
    if (!tuple) return;
    // Prefer the most complete tuples; ties have a stable value ordering.
    unsigned known=0;
    for (unsigned a=0; a<mode_args; ++a) known+=((tuple>>(4*a))&15)!=0;
    Tuple key=(Tuple(known)<<48) | (tuple^0xffffffffffffull);
    for (unsigned i=0; i<max_versions; ++i) {
        Tuple old=atomicMax(best+i,key);
        if (!old || old==key) return;
        if (old<key) key=old;
    }
}
__device__ inline Tuple modes_of(Tuple key) {
    return key ? (~key&0xffffffffffffull) : 0;
}

// Look back only through the compiler's own argument staging. A second
// pass can forward one layer of wrappers with unchanged formal parameters.
__global__ void collect_modes(const FuncJob* jobs, const IrFuncMeta* meta, const IrOp* arena,
                              unsigned count, const unsigned* table, Modes* hints, const Modes* prev) {
    unsigned id=blockIdx.x;
    const FuncJob& j=jobs[id];
    if (j.error_code || (j.func_flags&512u) || (prev && !prev[id].sites[0])) return;
    unsigned n=meta[id].ir_len;
    if (n<8) return;
    const IrOp* p=arena+meta[id].ir_off;
    for (unsigned c=lane_id()+3; c<n; c+=32) {
        if (p[c].op!=IR_CALL_SYM) continue;
        unsigned sym=p[c].imm, size=count*2, pos=mode_hash(j.tu_id,sym,size);
        while (table[pos]) {
            unsigned k=table[pos]-1;
            if (jobs[k].sym_id==sym && jobs[k].tu_id==j.tu_id) break;
            if (++pos==size) pos=0;
        }
        if (!table[pos]) continue;
        Modes& out=hints[table[pos]-1];
        unsigned args=out.arity, regs=min(args,6u), stacked=args-regs;
        if (c<regs+2*stacked+4) continue;
        Tuple tuple=0, forward=0;
        for (unsigned a=0; a<args; ++a) {
            if (!(out.mask&(1u<<a))) continue;
            const IrOp& load=p[a<6 ? c-regs+a : c-regs-2*(args-a)];
            if (load.op!=IR_MOV_RM64 || load.r2!=RBP || load.aux!=O2_ARG_SLOT) continue;
            unsigned start=c-regs-2*stacked;
            for (unsigned t=start; t>4 && start-t<256;) {
                const IrOp& store=p[--t];
                if (store.op!=IR_MOV_MR64 || store.r1!=RBP || store.imm!=load.imm) continue;
                unsigned v=t-1;
                while (v>3 && (ext(p[v].op)||copy(p[v].op)) && p[v].r1==RAX && p[v].r2==RAX) --v;
                if (imm(p[v].op) && p[v].imm<15) tuple|=(p[v].imm+1)<<(4*a);
                else if ((p[v].op==IR_MOV_RM32 || p[v].op==IR_MOVSXD_RM) && p[v].r2==RBP) {
                    // Follow a local initialized by a literal (including a
                    // selected conditional arm). Entry guards check the hint.
                    if (prev && p[v].imm>=-(8ull*mode_args) && !(p[v].imm&7))
                        forward|=(-p[v].imm/8)<<(4*a);
                    else for (unsigned u=v; u>4 && v-u<96;) {
                        const IrOp& def=p[--u];
                        if (def.op!=IR_MOV_MR32 || def.r1!=RBP || def.imm!=p[v].imm) continue;
                        unsigned q=u-1;
                        while (q>3 && (ext(p[q].op) || copy(p[q].op) || p[q].op==IR_NOP)) --q;
                        if (imm(p[q].op) && p[q].imm<15) tuple|=(p[q].imm+1)<<(4*a);
                        break;
                    }
                }
                break;
            }
        }
        if (!prev) suggest(out.sites,tuple);
        else if (forward) for (unsigned k=0; k<max_versions && prev[id].sites[k]; ++k) {
            Tuple input=modes_of(prev[id].sites[k]), copy=tuple;
            for (unsigned a=0; a<args; ++a) {
                unsigned arg=(forward>>(4*a))&15;
                if (arg) copy|=((input>>(4*(arg-1)))&15)<<(4*a);
            }
            suggest(out.sites,copy);
        }
    }
}

// Verify the ABI binding instead of inferring it from a frame offset. The
// only definition must be the entry store, with no alternate entry, frame
// escape, overlapping access, or volatile marker anywhere in the job.
__device__ __noinline__ Tuple immutable_modes(const IrOp* p, unsigned n, const Modes& h) {
    unsigned lane=lane_id(), home=3+lane+(lane>6 ? lane-6 : 0)+(lane>=6);
    bool arg=lane<h.arity && (h.mask&(1u<<lane));
    const uint8_t gpregs[]={RDI,RSI,RDX,RCX,R8,R9};
    if (arg) {
        const IrOp& a=p[home];
        arg=a.op==IR_MOV_MR32 && a.r1==RBP && a.r2==(lane<6 ? gpregs[lane] : R10) &&
            a.imm==0ull-8*(lane+1);
        if (lane>=6) {
            const IrOp& prev=p[home-1];
            arg=arg && prev.op==IR_MOV_RM64 && prev.r1==R10 && prev.r2==RBP && prev.imm==16+8*(lane-6);
        }
    }
    unsigned reads=0, limit=3+h.arity+(h.arity>6 ? h.arity-6 : 0);
    bool unsafe=false;
    for (unsigned i=lane+3; i<n-2; i+=32) {
        const IrOp& o=p[i];
        unsafe|=o.op==IR_INLINE_ASM || o.op==IR_ASM_BARRIER || o.op==IR_RAW_BYTES ||
                (branch(o.op) && o.imm<limit) || (i<limit && branch(o.op));
    }
    if (__any_sync(warp,unsafe)) return 0;
    if (arg) {
        int d=-8*(int)(lane+1);
        for (unsigned i=3; i<n-2; ++i) {
            const IrOp& o=p[i];
            if (i==home) continue;
            bool rd=(load(o.op) || sse_load(o.op) || o.op==IR_LEA || o.op==IR_XMEM) && o.r2==RBP;
            bool wr=(store(o.op) || sse_store(o.op)) && o.r1==RBP;
            if (!rd && !wr) continue;
            int64_t x=(int32_t)o.imm;
            if (x>=d+4 || x+(o.op==IR_LEA ? o.aux : 8u)<=d) continue;
            if (x!=d || (o.op!=IR_MOV_RM32 && o.op!=IR_MOVSXD_RM)) { reads=0; break; }
            ++reads;
        }
    }
    return warp_union(reads ? 15ull<<(4*lane) : 0);
}

__device__ __noinline__ bool substitute_modes(Function& f, Tuple values) {
    if (!f.analyze()) return false;
    for (unsigned i=3+lane_id(); i<f.n-2; i+=32) {
        IrOp& o=f.p[i];
        if ((o.op!=IR_MOV_RM32 && o.op!=IR_MOVSXD_RM) || o.r2!=RBP || (o.imm&7) ||
            o.imm<-(8ull*mode_args)) continue;
        unsigned code=(values>>(4*(-o.imm/8-1)))&15;
        if (code && (code!=1 || !(f.live[i]&flags))) o={IR_MOV_RI32,o.r1,0,o.flags,0,code-1u};
    }
    __syncwarp();
    return true;
}


// Character loads are usually promoted before the compare. Only a known
// zero-extended peer may participate in a narrower equality comparison.
__device__ inline unsigned unsigned_bits(const IrOp& o) {
    uint8_t k=o.op==IR_XMEM ? (uint8_t)o.aux : o.op;
    if (k==IR_MOVZX_RM8 || k==IR_MOVZX_RR8) return 8;
    if (k==IR_MOVZX_RM16 || k==IR_MOVZX_RR16) return 16;
    if (imm(k) || k==IR_AND_RI32 || k==IR_AND_RI64)
        return o.imm<=255 ? 8 : o.imm<=65535 ? 16 : 64;
    return 64;
}

// If both operands fit the load width, comparison in that width
// preserves ordering. Zero-extended narrow values need an unsigned CC
// even when the original comparison was signed after integer promotion.
__device__ inline bool narrow_cc(IrOp& use, unsigned bits, bool sign, uint64_t value) {
    unsigned cc=use.r1;
    if (exchange_cc(cc)<0) return false;
    if (sign) {
        unsigned shift=64-bits;
        return ((int64_t)(value<<shift)>>shift)==(int64_t)value;
    }
    if ((value>>bits)!=0) return false;
    if (cc==CC_L || cc==CC_GE) use.r1=cc-CC_L+CC_B;
    if (cc==CC_LE || cc==CC_G) use.r1=cc-CC_LE+CC_BE;
    return true;
}

// Final instruction selection: preserve the position, width and number of
// memory accesses. Keep CMP operands ordered except for equality, and do
// not fold an immediate zero that was also defining live flags with XOR.
__device__ __noinline__ void memory_operands(Function& f) {
    unsigned lane=lane_id();
    Mask byte=f.live[0], word=byte;
    for (unsigned i=lane; i<f.n; i+=32) {
        const IrOp& o=f.p[i];
        Mask defs=effect(o).def;
        unsigned bits=unsigned_bits(o);
        if (bits>8) byte|=defs;
        if (bits>16) word|=defs;
    }
    byte=~warp_union(byte); word=~warp_union(word);
    __syncwarp();
    for (unsigned b=lane; b<f.blocks; b+=32) {
        unsigned hi=min(f.n-2,(unsigned)f.ws->begin[b+1]);
        Mask u8=byte, u16=word;
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]); i<hi; ++i) {
            IrOp& a=f.p[i];
            if (a.op==IR_NOP) continue;
            Mask defs=effect(a).def;
            uint8_t k=a.op==IR_XMEM ? (uint8_t)a.aux : a.op;
            unsigned bits=unsigned_bits(a);
            if (bits>8) u8&=~defs; else u8|=defs;
            if (bits>16) u16&=~defs; else u16|=defs;
            if ((a.op==IR_AND_RI32 || a.op==IR_AND_RI64) && (a.imm==255 || a.imm==65535) &&
                !(f.live[i]&flags) && !(gp(a.r1)&stack)) {
                a.op=a.imm==255 ? IR_MOVZX_RR8 : IR_MOVZX_RR16; a.r2=a.r1;
            }
            if (!load(k) && !imm(k) && !copy(a.op)) continue;
            unsigned j=i+1;
            while (j<hi && f.p[j].op==IR_NOP) ++j;
            if (j==hi) break;
            IrOp& m=f.p[j];
            Mask d=gp(a.r1);
            if (copy(a.op) && a.r1!=a.r2 && !(d&stack) && !(f.live[j]&d) &&
                (m.op==IR_AND_RI32 || m.op==IR_AND_RI64) && a.r1==m.r1) {
                unsigned t=j+1;
                while (t<hi && f.p[t].op==IR_NOP) ++t;
                if (t<hi && (f.p[t].op==IR_JCC || f.p[t].op==IR_SETCC) &&
                    zero_cc(f.p[t].r1) && !(f.live[t]&flags)) {
                    bool low=a.op==IR_MOV_RR32 || m.op==IR_AND_RI32;
                    m.op=low ? IR_TEST_RI32 : IR_TEST_RI64;
                    m.r1=a.r2; a.op=IR_NOP;
                }
                continue;
            }
            if (copy(a.op)) continue;
            if (imm(k)) {
                uint8_t op=m.op==IR_XMEM ? (uint8_t)m.aux : m.op;
                if (!store(op) || (f.live[j]&d) || (!a.imm && (f.live[i]&flags))) continue;
                uint8_t base=m.op==IR_XMEM ? m.r2 : m.r1;
                if ((m.op==IR_XMEM ? m.r1 : m.r2)!=a.r1 || base==a.r1 ||
                    (m.op==IR_XMEM && index_tag(m)==a.r1+1u)) continue;
                uint64_t value=k==IR_MOV_RI32 ? (uint32_t)a.imm : a.imm;
                if (op==IR_MOV_MR64 && !signed32(value)) continue;
                unsigned code=XM_STORE64-(op-IR_MOV_MR64);
                unsigned addr=m.op==IR_XMEM ? m.aux&~255u : 0;
                m={IR_XMEM,0,base,m.flags,addr|code,(value<<32)|(uint32_t)m.imm};
                a.op=IR_NOP;
                continue;
            }
            if ((f.live[j]&d) || (d&stack)) continue;
            unsigned addr=a.op==IR_XMEM ? a.aux&~255u : 0;
            if (mul(m.op) && m.r2==a.r1 && m.r1!=a.r1 &&
                ((m.op==IR_IMUL_RR32 && k==IR_MOV_RM32) || (m.op==IR_IMUL_RR64 && k==IR_MOV_RM64))) {
                a={IR_XMEM,m.r1,a.r2,a.flags,addr|m.op,a.imm};
                m.op=IR_NOP; u8&=~gp(a.r1); u16&=~gp(a.r1); continue;
            }
            if (!cmp(m.op) && m.op!=IR_AND_RI32 && m.op!=IR_AND_RI64) continue;
            unsigned t=j+1;
            while (t<hi && f.p[t].op==IR_NOP) ++t;
            bool predicate=t<hi && (f.p[t].op==IR_JCC || f.p[t].op==IR_SETCC) && !(f.live[t]&flags);
            bool eq=predicate && zero_cc(f.p[t].r1);
            bool sign=k==IR_MOVSXD_RM || k==IR_MOVSX_RM16 || k==IR_MOVSX_RM8;
            unsigned size=k==IR_MOV_RM64 ? 3 : (k==IR_MOV_RM32 || k==IR_MOVSXD_RM) ? 2 :
                (k==IR_MOVZX_RM16 || k==IR_MOVSX_RM16) ? 1 : (k==IR_MOVZX_RM8 || k==IR_MOVSX_RM8) ? 0 : 4;
            if (size==4) continue;
            // Fold (load & mask) == 0 without narrowing the actual read.
            // For a sign-extended operand any selected high bit also
            // selects the source sign bit. Only the zero flag may escape.
            if (eq && (m.op==IR_AND_RI32 || m.op==IR_AND_RI64) && m.r1==a.r1) {
                uint64_t mask=m.op==IR_AND_RI32 ? (uint32_t)m.imm : (uint64_t)(int64_t)(int32_t)m.imm;
                unsigned bits=8u<<size;
                if (bits<64 && sign && (mask>>bits)) mask|=1ull<<(bits-1);
                if (size==3 && !signed32(mask)) continue;
                a={IR_XMEM,0,a.r2,a.flags,addr|(XM_TEST8+size),(mask<<32)|(uint32_t)a.imm};
                m.op=IR_NOP; continue;
            }
            if (!cmp(m.op)) continue;
            bool is32=m.op==IR_CMP_RR32 || m.op==IR_CMP_RI32 || m.op==IR_TEST_RR32;
            if (size==3 && is32) continue;
            bool same=size==3 || (size==2 && is32);
            if ((test(m.op) && m.r1==a.r1 && m.r2==a.r1 && predicate) ||
                ((m.op==IR_CMP_RI32 || m.op==IR_CMP_RI64) && m.r1==a.r1)) {
                uint64_t value=test(m.op) ? 0 : m.imm;
                if (is32) value=sign ? (uint64_t)(int64_t)(int32_t)value : (uint32_t)value;
                if (!same && (!predicate || !narrow_cc(f.p[t],8u<<size,sign,value))) continue;
                a={IR_XMEM,0,a.r2,a.flags,addr|(XM_CMPI8+size),(value<<32)|(uint32_t)a.imm};
                m.op=IR_NOP;
            } else if (eq && (m.op==IR_CMP_RR32 || m.op==IR_CMP_RR64) && m.r1!=m.r2 &&
                       (m.r1==a.r1 || m.r2==a.r1)) {
                uint8_t peer=m.r1==a.r1 ? m.r2 : m.r1;
                if (!same && (sign || !((size==0 ? u8 : size==1 ? u16 : 0)&gp(peer)))) continue;
                unsigned code=size==0 ? (unsigned)XM_CMP8 : size==1 ? (unsigned)XM_CMP16 :
                              size==2 ? (unsigned)IR_CMP_RR32 : (unsigned)IR_CMP_RR64;
                a={IR_XMEM,peer,a.r2,a.flags,addr|code,a.imm};
                m.op=IR_NOP;
            }
        }
    }
    __syncwarp();
}

// Once all uses of a private slot have folded, its initializers are dead
// even if differently sized accesses prevented whole-slot promotion.
__device__ __noinline__ bool remove_unread(Function& f) {
    unsigned cap=f.slot_cap(), lane=lane_id();
    unsigned* read=f.ws->busy+2*cap;
    for (unsigned s=lane; s<cap; s+=32) read[s]=0;
    __syncwarp();
    for (unsigned i=3+lane; i<f.n-2; i+=32) {
        const IrOp& o=f.p[i];
        if (o.r2==RBP && (load(o.op)||o.op==IR_XMEM) && o.imm>=-(uint64_t)(8*cap))
            atomicOr(read+((-o.imm-1)/8),1u);
    }
    __syncwarp();
    bool changed=false;
    for (unsigned i=3+lane; i<f.n-2; i+=32) {
        IrOp& o=f.p[i];
        if (o.r1!=RBP || !store(o.op) || (o.imm&7) || o.imm<-(uint64_t)(8*cap)) continue;
        unsigned s=(-o.imm-1)/8;
        if (!read[s] && !(f.ws->busy[s]&256u)) { o.op=IR_NOP; changed=true; }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// A pending expression can span e.g. a conditional operator. Restrict the
// lifetime to a closed CFG interval: no side entries, no side exits, no
// stack observations. Both arms must leave the chosen GP untouched.
__device__ __noinline__ bool join_stack(Function& f) {
    unsigned lane=lane_id();
    bool pending=false;
    for (unsigned i=lane+3;i<f.n-2;i+=32) pending|=f.p[i].op==IR_PUSH;
    if (!__any_sync(warp,pending) || f.has_asm) return false;
    unsigned* lo=reinterpret_cast<unsigned*>(f.ws->propagate_mask);
    unsigned* hi=lo+f.n;
    for (unsigned i=lane; i<f.n; i+=32) { lo[i]=f.n; hi[i]=0; }
    __syncwarp();
    for (unsigned i=lane; i<f.n; i+=32) if (branch(f.p[i].op)) {
        atomicMin(lo+f.p[i].imm,i); atomicMax(hi+f.p[i].imm,i);
    }
    __syncwarp();
    // A push or pop is a hard stop. Candidates in a round are disjoint,
    // and an outer pair can then include the already rewritten inner one.
    bool changed=false;
    for (unsigned round=0; round<4; ++round) {
        for (unsigned t=lane;t<(f.n+31)/32;t+=32) f.ws->targets[t]=0;
        __syncwarp();
        bool found=false;
        for (unsigned i=lane+3; i<f.n-2; i+=32) {
            const IrOp& a=f.p[i];
            if (a.op!=IR_PUSH || (gp(a.r1)&stack)) continue;
            Mask free=caller&~f.live[i], same=gp(a.r1);
            unsigned last=0;
            for (unsigned j=i+1;j<f.n-2 && j-i<=1024 && (free|same);++j) {
                const IrOp& o=f.p[j];
                if (lo[j]<=i) break;
                last=max(last,hi[j]);
                if (o.op==IR_POP && !(gp(o.r1)&stack)) {
                    if (last>j) break;
                    if (free&gp(o.r1)) free=gp(o.r1);
                    unsigned reg=__ffsll(same ? same : free)-1;
                    // Only this candidate reads the live mask of this push.
                    f.live[i]=(j<<8)|reg;
                    atomicOr(f.ws->targets+i/32,1u<<(i&31));
                    found=true; break;
                }
                if (branch(o.op)) {
                    if (o.imm<=i) break;
                    last=max(last,unsigned(o.imm));
                }
                Effect e=effect(o);
                if ((e.use|e.def)&gp(RSP)) break;
                free&=~(e.use|e.def); same&=~e.def;
            }
        }
        __syncwarp();
        if (!__any_sync(warp,found)) break;
        for (unsigned i=lane+3;i<f.n-2;i+=32) if (f.ws->targets[i/32]&(1u<<(i&31))) {
            unsigned j=f.live[i]>>8; uint8_t r=f.live[i];
            IrOp& a=f.p[i]; IrOp& b=f.p[j];
            a={(uint8_t)(a.r1==r?IR_NOP:IR_MOV_RR64),r,a.r1,a.flags,0,0};
            b={(uint8_t)(b.r1==r?IR_NOP:IR_MOV_RR64),b.r1,r,b.flags,0,0};
        }
        __syncwarp();
        changed=true;
    }
    return changed;
}

// Inline expansion and branch pruning can join a push and pop that used
// to span blocks. Use only an idle caller-clobbered GP, never cross an RSP
// observation, and reserve it over the complete interval for nested pairs.
__device__ __noinline__ bool late_stack(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id(); b<f.blocks; b+=32) {
        unsigned stop=f.ws->begin[b+1];
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]); i<stop; ++i) {
            IrOp& a=f.p[i];
            if (a.op!=IR_PUSH || (gp(a.r1)&stack)) continue;
            Mask free=caller&~f.live[i], same=gp(a.r1);
            for (unsigned j=i+1; j<stop && j-i<1024 && (free|same); ++j) {
                IrOp& o=f.p[j];
                if (o.op==IR_POP && !(gp(o.r1)&stack)) {
                    if (free&gp(o.r1)) free=gp(o.r1);
                    uint8_t reg=__ffsll(same ? same : free)-1;
                    a={(uint8_t)(same?IR_NOP:IR_MOV_RR64),reg,a.r1,a.flags,0,0};
                    o={IR_MOV_RR64,o.r1,reg,o.flags,0,0};
                    for (unsigned k=i; k<j; ++k) f.live[k]|=gp(reg);
                    changed=true; break;
                }
                Effect e=effect(o);
                if (((e.use|e.def)&gp(RSP)) || o.op==IR_INLINE_ASM || o.op==IR_ASM_BARRIER) break;
                free&=~(e.use|e.def); same&=~e.def;
            }
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// A read-only private spill can be rematerialized at POP instead of
// travelling through the expression stack. Never delay external memory.
__device__ __noinline__ bool reload_pop(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id(); b<f.blocks; b+=32) {
        unsigned end=f.ws->begin[b+1];
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]); i<end; ++i) {
            IrOp& o=f.p[i];
            if (o.op!=IR_MOV_RM64 || o.r2!=RBP || (o.imm&7) || o.imm<-(uint64_t)(8*f.slot_cap()) ||
                f.ws->busy[(-o.imm-1)/8]!=8) continue;
            unsigned at=f.next(i);
            if (at>=end || f.p[at].op!=IR_PUSH || f.p[at].r1!=o.r1 || (f.live[at]&gp(o.r1))) continue;
            for (unsigned j=at+1; j<end && j-at<=1024; ++j) {
                IrOp& p=f.p[j];
                if (p.op==IR_POP && !(gp(p.r1)&stack)) {
                    p={IR_MOV_RM64,p.r1,RBP,p.flags,0,o.imm};
                    o.op=f.p[at].op=IR_NOP;
                    changed=true; break;
                }
                Effect e=effect(p);
                if (((e.use|e.def)&gp(RSP)) || p.op==IR_INLINE_ASM || p.op==IR_ASM_BARRIER ||
                    (p.imm==o.imm && ((store(p.op) && p.r1==RBP) || (p.op==IR_XMEM && p.r2==RBP)))) break;
            }
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// If both sides of a diamond only select a register, let CMOV read
// the original comparison. A subtract guarded by its own borrow can
// use the subtract's flags instead. Require one predecessor per arm:
// a jump from another block must never enter a partly rewritten choice.
__device__ __noinline__ bool select_diamonds(Function& f) {
    auto* refs=f.ws->propagate_mask;
    unsigned lane=lane_id();
    IrOp* p=f.p;
    for (unsigned i=lane; i<f.n; i+=32) refs[i]=0;
    __syncwarp();
    for (unsigned i=lane; i<f.n; i+=32)
        if (branch(p[i].op)) atomicAdd(reinterpret_cast<unsigned long long*>(refs+f.skip(p[i].imm)),1ull);
    __syncwarp();
    bool changed=false;
    if (!lane) for (unsigned b=1; b+2<f.blocks; ++b) {
        unsigned i=f.ws->begin[b]-1;
        IrOp& j=p[i];
        if (j.op!=IR_JCC || j.imm<=i || j.flags) continue;
        unsigned left=f.next(i), alt=f.skip(j.imm);
        if (left>=alt || refs[alt]!=1) continue;
        unsigned tail=f.next(left);
        if (tail>=alt || p[tail].op!=IR_JMP || f.skip(tail+1)!=alt ||
            f.skip(alt+1)!=f.skip(p[tail].imm)) continue;
        IrOp& a=p[left]; IrOp& z=p[alt];
        if (a.r1!=z.r1 || (gp(a.r1)&stack)) continue;
        if (copy(a.op) && z.op==a.op && a.r1!=z.r2 && !((gp(a.r2)|gp(z.r2))&stack)) {
            z={(uint8_t)(a.op==IR_MOV_RR64?IR_CMOV64:IR_CMOV32),a.r1,z.r2,0,j.r1,0};
            j.op=p[tail].op=IR_NOP;
        } else if ((a.op==IR_SUB_RR32 || a.op==IR_SUB_RR64) && imm(z.op) && !z.imm &&
                   (j.r1==CC_B || j.r1==CC_BE) && !(f.live[alt]&flags)) {
            unsigned t=i-1;
            while (t && p[t].op==IR_NOP && !p[t].flags) --t;
            IrOp& c=p[t];
            if (c.op!=(a.op==IR_SUB_RR32 ? IR_CMP_RR32 : IR_CMP_RR64) || c.r1!=a.r1 || c.r2!=a.r2) continue;
            Mask avail=caller&~(f.live[alt]|gp(c.r1)|gp(c.r2));
            if (!avail) continue;
            uint8_t tmp=__ffsll(avail)-1;
            c={IR_MOV_RI32,tmp,0,c.flags,0,0};
            z={IR_CMOV64,a.r1,tmp,0,CC_B,0};
            j.op=p[tail].op=IR_NOP;
        } else continue;
        changed=true;
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Sweep a block backwards from its exact live-out. Removing only the
// final copy per iteration leaves the root of long address chains looking
// escaped, even after every indirect field access has been rewritten.
__device__ __noinline__ bool sweep_unused(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        unsigned lo=max(3u,(unsigned)f.ws->begin[b]);
        unsigned end=min(f.n-2,(unsigned)f.ws->begin[b+1]);
        if (lo>=end) continue;
        Mask need=f.live[end-1];
        for (unsigned i=end;i-->lo;) {
            IrOp& o=f.p[i];
            if (o.op==IR_NOP) continue;
            Effect e=effect(o);
            // R11 is also an ordinary allocation color. Only the parser's
            // original R11 frame marker identifies a volatile object.
            bool marker=o.r1==R11 && (!f.original || (f.original[i].op==IR_LEA && f.original[i].r1==R11));
            bool removable=pure(o.op) || (o.op==IR_LEA && !marker) ||
                           (o.op==IR_XMEM && (uint8_t)o.aux==IR_LEA);
            if ((removable && !(e.def&(need|stack))) || (o.op==IR_MOV_RR64 && o.r1==o.r2)) {
                o.op=IR_NOP; changed=true; continue;
            }
            need=e.use|(need&~e.def);
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Recognize a split bit scan: test the low word, otherwise scan the
// high word and add its bit offset. Both arms must be pure and private.
// BSF leaves the zero case undefined, so preserve the high arm's fallback.
__device__ __noinline__ bool join_scans(Function& f) {
    unsigned lane=lane_id();
    IrOp* p=f.p;
    unsigned scans=0;
    for (unsigned i=lane+3;i<f.n-2;i+=32) scans+=p[i].op==IR_BSF32;
    if (!__any_sync(warp,scans)) return false;
    auto* refs=reinterpret_cast<unsigned*>(f.ws->in[0]);
    for (unsigned b=lane;b<f.blocks;b+=32) refs[b]=0;
    __syncwarp();
    for (unsigned b=lane;b<f.blocks;b+=32) {
        const IrOp& last=p[f.ws->begin[b+1]-1];
        if (branch(last.op)) atomicAdd(refs+f.ws->block[last.imm],1u);
    }
    __syncwarp();
    bool changed=false;
    for (unsigned phase=0;phase<4;++phase) {
        __syncwarp();
        for (unsigned b=4*lane+phase;b+3<f.blocks;b+=128) {
            unsigned j=f.ws->begin[b+1]-1, tail=f.ws->begin[b+2]-1;
            if (p[j].op!=IR_JCC || p[j].r1!=CC_NE || refs[b+1] || p[tail].op!=IR_JMP) continue;
            // A removed arm suffix leaves an untargeted block of NOPs
            // between the unconditional jump and the other arm.
            unsigned alt=p[j].imm, other=f.ws->block[alt];
            if (other==b+3) {
                if (refs[b+2] || f.skip(tail+1)<alt || other+1>=f.blocks) continue;
            } else if (other!=b+2) continue;
            unsigned end=f.ws->begin[other+1];
            if (refs[other]!=1 || p[tail].imm!=end || end-j>192) continue;
            auto prev=[&](unsigned i) {
                unsigned start=f.ws->begin[b];
                while (i>start) if (p[--i].op!=IR_NOP) return i;
                return f.n;
            };
            unsigned test_at=prev(j);
            if (test_at==f.n || !test(p[test_at].op) || p[test_at].r1!=p[test_at].r2) continue;
            unsigned lo=prev(test_at);
            if (lo==f.n || p[lo].op!=IR_MOV_RR32 || p[lo].r1!=p[test_at].r1) continue;
            uint8_t src=p[lo].r2;
            unsigned h=prev(lo);
            if (h==f.n) continue;
            Mask low=gp(p[lo].r1);
            if (copy(p[h].op) && p[h].r2==src && p[h].r1!=src) {
                low|=gp(p[h].r1);
                h=prev(h);
                if (h==f.n) continue;
            }
            unsigned sh=copy(p[h].op) ? prev(h) : h;
            if (sh==f.n || p[sh].op!=IR_SHR_I64 || p[sh].r2!=32) continue;
            unsigned first=prev(sh);
            if (first==f.n || p[first].op!=IR_MOV_RR64 || p[sh].r1==src ||
                (h!=sh && (p[h].r2!=p[sh].r1 || p[h].r1==src))) continue;
            // Either half can be the saved copy. If the original is
            // shifted in place, scan its value before saving the low word.
            if (p[first].r1==src && p[first].r2==p[sh].r1) {
                low|=gp(src); src=p[first].r2;
            } else if (p[first].r1!=p[sh].r1 || p[first].r2!=src) continue;
            uint8_t high=p[h].r1;
            if (low&gp(high)) continue;
            Mask touched=gp(p[sh].r1)|gp(high)|low|flags;
            auto arm=[&](unsigned start,unsigned stop,Mask copies,bool upper) -> int {
                Mask zeros=0;
                int result=-1;
                unsigned step=0;
                for (unsigned i=start; i<stop; ++i) {
                    const IrOp& o=p[i];
                    if (o.op==IR_NOP) continue;
                    Mask d=gp(o.r1);
                    touched|=d;
                    if (!step && copy(o.op) && (copies&gp(o.r2))) { copies|=d; zeros&=~d; }
                    else if (!step && imm(o.op) && !o.imm) { zeros|=d; copies&=~d; }
                    else if (!step && o.op==IR_BSF32 && (copies&gp(o.r2))) {
                        result=o.r1; zeros&=~d; step=1;
                    } else if (step==1 && o.op==IR_CMOV32 && o.r1==result && (zeros&gp(o.r2)) && o.aux==CC_E) step=2;
                    else if (step==2 && upper && o.op==IR_ADD_RI32 && o.r1==result && o.imm==32) step=3;
                    else if (step>=2 && copy(o.op) && o.r1==result && o.r2==result) continue;
                    else return -1;
                }
                return step==2u+upper ? result : -1;
            };
            int dst=arm(j+1,tail,gp(high),true);
            if (dst<0 || arm(alt,end,low,false)!=dst || (touched&stack)) continue;
            Mask out=f.live[tail]|f.live[end-1];
            if (out&touched&~gp(dst)) continue;
            Mask free=caller&~(out|gp(dst)|gp(src));
            if (!free) continue;
            uint8_t tmp=__ffsll(free)-1;
            uint8_t target=p[first].flags;
            for (unsigned i=first;i<end;++i) p[i].op=IR_NOP;
            p[first]={IR_BSF64,(uint8_t)dst,src,target,0,0};
            p[first+1]={IR_MOV_RI32,tmp,0,0,0,32};
            p[first+2]={IR_CMOV32,(uint8_t)dst,tmp,0,CC_E,0};
            changed=true;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// An index is often saved only to recompute the same address for a later
// store. Save the completed address instead. The base must be a private
// stack value and the original index cannot be observed in between.
__device__ __noinline__ bool reuse_address(Function& f, unsigned lo, unsigned end) {
    bool changed=false;
    for (unsigned i=lo; i<end; ++i) {
        IrOp& save=f.p[i];
        if (save.op!=IR_MOV_RR64 || save.r1==save.r2 || ((gp(save.r1)|gp(save.r2))&stack)) continue;
        unsigned j=f.next(i), k=j<end ? f.next(j) : end;
        if (k>=end) continue;
        IrOp& shift=f.p[j]; IrOp& add=f.p[k];
        if (shift.op!=IR_SHL_I64 || shift.r1!=save.r2 || add.op!=IR_XMEM || add.aux!=IR_ADD_RR64 ||
            add.r2!=RBP || add.r1!=save.r2 || (add.imm&7) || add.imm<-(uint64_t)(8*f.slot_cap()) ||
            f.ws->busy[(-add.imm-1)/8]!=8) continue;
        unsigned last=k;
        for (unsigned u=f.next(k);u<end && u-i<192;u=f.next(u)) {
            IrOp& o=f.p[u];
            if (o.op==IR_CALL_SYM || o.op==IR_CALL_R64 || o.op==IR_ASM_BARRIER || o.op==IR_INLINE_ASM ||
                (store(o.op) && o.r1==RBP && o.imm==add.imm)) break;
            Effect e=effect(o);
            if (!((e.use|e.def)&gp(save.r1))) continue;
            unsigned s=u;
            if (o.op==IR_MOV_RR64 && o.r2==save.r1 && !(f.live[u]&gp(save.r1))) s=f.next(u);
            if (s>=end || f.p[s].op!=IR_SHL_I64 || f.p[s].r1!=o.r1 || f.p[s].r2!=shift.r2) break;
            unsigned t=f.next(s);
            if (t>=end || f.p[t].op!=IR_XMEM || f.p[t].aux!=add.aux || f.p[t].imm!=add.imm ||
                f.p[t].r1!=o.r1 || f.p[t].r2!=RBP || (f.live[t]&flags)) break;
            last=t;
            f.p[s].op=f.p[t].op=IR_NOP;
            break;
        }
        if (last==k) continue;
        IrOp temp=save;
        save=shift; save.flags=temp.flags;
        shift=add; add=temp; add.flags=0;
        changed=true; i=k;
    }
    return changed;
}

// Snapshot taken-edge demands before editing a fallthrough trace. The
// solver's block scratch may already have been reused by another pass.
__device__ const Mask* entry_masks(Function& f) {
    Mask* in=f.ws->pass;
    for (unsigned b=lane_id(); b<f.blocks; b+=32) {
        unsigned i=f.ws->begin[b];
        Effect e=effect(f.p[i]);
        if (f.p[i].op==IR_RET) e.use=gp(RSP)|f.return_regs;
        in[b]=e.use|(f.live[i]&~e.def);
    }
    __syncwarp();
    return in;
}

// Two materialized predicates combined only for a branch can instead
// branch on each original comparison. The skipped test must have no side
// effects, and neither its output flags nor any temporary may escape.
__device__ __noinline__ bool branch_predicates(Function& f, bool plain) {
    const Mask* entry=entry_masks(f);
    bool changed=false;
    for (unsigned b=lane_id(); b<f.blocks; b+=32) {
        unsigned end=f.ws->begin[b+1], lo=max(3u,(unsigned)f.ws->begin[b]);
        unsigned j=end-1;
        IrOp& jump=f.p[j];
        if (jump.op!=IR_JCC || !zero_cc(jump.r1) || (f.live[j]&flags)) continue;
        auto previous=[&](unsigned i) {
            while (i>lo && f.p[i-1].op==IR_NOP) --i;
            return i>lo ? i-1 : f.n;
        };
        unsigned m=previous(j);
        if (m==f.n) continue;
        const IrOp& op=f.p[m];
        bool both=op.op==IR_AND_RR32 || op.op==IR_AND_RR64;
        if (both ? jump.r1!=CC_E : ((op.op!=IR_OR_RR32 && op.op!=IR_OR_RR64) || jump.r1!=CC_NE)) continue;
        unsigned z=previous(m);
        if (z==f.n || f.p[z].op!=IR_SETCC) continue;
        unsigned c=previous(z);
        if (c==f.n) continue;
        const IrOp& comparison=f.p[c];
        if (!cmp(comparison.op)) {
            if (comparison.op!=IR_XMEM || !cmp((uint8_t)comparison.aux)) continue;
            if (!plain && (comparison.r2!=RBP || index_tag(comparison) || (comparison.imm&7) ||
                comparison.imm<-(uint64_t)(8*f.slot_cap()) ||
                (f.ws->busy[(-comparison.imm-1)/8]&256u))) continue;
        }
        unsigned a=previous(c);
        while (a!=f.n && c-a<=64 && f.p[a].op!=IR_SETCC) a=previous(a);
        if (a==f.n || f.p[a].op!=IR_SETCC) continue;
        uint8_t x=f.p[a].r2, y=f.p[z].r2;
        unsigned save=a;
        Mask pred=gp(x), defs=pred|gp(y);
        bool safe=true;
        for (unsigned i=a+1;i<c;++i) {
            const IrOp& move=f.p[i];
            uint8_t k=move.op;
            if (k==IR_NOP) continue;
            Effect e=effect(move);
            defs|=e.def;
            if (e.use&pred) {
                if (!copy(k) || save!=a || move.r2!=x) { safe=false; break; }
                pred|=gp(move.r1); save=i;
            } else {
                if (!(pure(k) || k==IR_LEA || (k==IR_XMEM && (uint8_t)move.aux==IR_LEA) ||
                      (plain && (load(k) || (k==IR_XMEM && load((uint8_t)move.aux)))))) { safe=false; break; }
                pred&=~e.def;
            }
        }
        uint8_t r=save==a ? x : f.p[save].r1;
        if (!safe || !(pred&gp(r)) || r==y || (gp(r)|gp(y))!=(gp(op.r1)|gp(op.r2)) ||
            (defs&(stack|entry[f.ws->block[jump.imm]])) || ((pred|gp(y))&f.live[j]) ||
            (pred&effect(comparison).use)) continue;
        jump.r1=f.p[z].r1^both;
        f.p[a]={IR_JCC,(uint8_t)(f.p[a].r1^both),0,f.p[a].flags,0,jump.imm};
        if (a!=save) f.p[save].op=IR_NOP;
        f.p[z].op=f.p[m].op=IR_NOP;
        changed=true;
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Width of a plain memory RHS, including loads already selected as
// arithmetic operands. Indexed addresses do not have a fixed field offset.
__device__ inline unsigned field_read(const IrOp& o) {
    if (load(o.op)) return mem_width(o.op);
    if (o.op!=IR_XMEM || index_tag(o)) return 0;
    uint8_t k=o.aux;
    return rr(k) && !test(k) ? (k>=IR_ADD_RR32 ? 4u : 8u) : 0;
}

__device__ unsigned* predecessors(Function& f, unsigned* second=nullptr) {
    unsigned lane=lane_id();
    auto* pred=reinterpret_cast<unsigned*>(f.ws->in[0]);
    for (unsigned b=lane;b<f.blocks;b+=32) {
        pred[b]=0;
        if (second) second[b]=0;
    }
    __syncwarp();
    for (unsigned b=lane;b<f.blocks;b+=32) {
        const IrOp& last=f.p[f.ws->begin[b+1]-1];
        auto add=[&](unsigned to) {
            if (!atomicCAS(pred+to,0u,b+1)) return;
            if (!second || atomicCAS(second+to,0u,b+1)) atomicExch(pred+to,UINT32_MAX);
        };
        if (branch(last.op)) add(f.ws->block[last.imm]);
        if (last.op!=IR_JMP && !(last.op==IR_CASE && last.r1) && b+1<f.blocks) add(b+1);
    }
    __syncwarp();
    return pred;
}

// Trace the value tested by each guard back through copies on its unique
// incoming path. Nonzero in a low word proves nonzero in the whole GP,
// but the converse fails (and the reverse is true for zero). A branch
// proposal can only remove an edge; commit after all paths were read.
__device__ __noinline__ bool implied_guards(Function& f) {
    unsigned lane=lane_id();
    unsigned* pred=predecessors(f);
    unsigned* action=reinterpret_cast<unsigned*>(f.ws->in[1]);
    bool changed=false;
    for (unsigned b=lane;b<f.blocks;b+=32) {
        action[b]=0;
        unsigned j=f.ws->begin[b+1]-1;
        const IrOp& edge=f.p[j];
        if (edge.op!=IR_JCC || !zero_cc(edge.r1) || (f.live[j]&flags)) continue;
        unsigned i=j, start=f.ws->begin[b];
        while (i>start && f.p[i-1].op==IR_NOP) --i;
        if (i==start) continue;
        const IrOp& t=f.p[--i];
        if (!test(t.op) || t.r1!=t.r2) continue;
        uint8_t reg=t.r1;
        bool wide=t.op==IR_TEST_RR64;
        unsigned block=b, cc=0;
        for (unsigned step=0; step<128; ++step) {
            if (i==start) {
                if (!block || !pred[block] || pred[block]>block) break;
                cc=0;
                unsigned to=block;
                block=pred[block]-1;
                start=f.ws->begin[block]; i=f.ws->begin[block+1];
                const IrOp& br=f.p[i-1];
                if (br.op==IR_JCC && zero_cc(br.r1)) {
                    cc=br.r1^(f.ws->block[br.imm]!=to);
                    --i; continue;
                }
            }
            const IrOp& o=f.p[--i];
            if (o.op==IR_NOP) continue;
            if (cc) {
                if (test(o.op) && o.r1==reg && o.r2==reg) {
                    bool zero=cc==CC_E, before=o.op==IR_TEST_RR64;
                    if (wide==before || before==zero) {
                        action[b]=(zero==(edge.r1==CC_E)) ? 1 : 2;
                        changed=true; break;
                    }
                }
                cc=0;
            }
            if (!(effect(o).def&gp(reg))) continue;
            if (copy(o.op) || o.op==IR_MOVSXD_RR) {
                if (o.op!=IR_MOV_RR64) wide=false;
                reg=o.r2;
            } else break;
        }
    }
    __syncwarp();
    if (!__any_sync(warp,changed)) return false;
    for (unsigned b=lane;b<f.blocks;b+=32) if (action[b]) {
        unsigned j=f.ws->begin[b+1]-1;
        f.p[j].op=action[b]==1 ? IR_JMP : IR_NOP;
    }
    __syncwarp();
    return true;
}

// A spilled address is cheaper to regenerate than to reload on a dependent
// load chain. Recover a base and an optional scaled index only if both
// still hold their original values on every path to the use.
__device__ Mask saved_address(const Function& f, unsigned i, uint8_t src, Mask valid) {
    unsigned start=f.ws->begin[f.ws->block[i]];
    auto previous=[&]() {
        while (i>start) if (f.p[--i].op!=IR_NOP) return true;
        return false;
    };
    if (!previous()) return 0;
    const IrOp& op=f.p[i];
    if (op.r1!=src) return 0;
    valid&=~gp(src);
    unsigned base=op.r2, index=0, scale=0;
    if (op.op==IR_XMEM && (uint8_t)op.aux==IR_LEA && !op.imm) {
        index=index_tag(op); scale=(op.aux>>13)&3;
        if (!index) return 0;
    } else if (op.op==IR_ADD_RR64 && previous()) {
        const IrOp& save=f.p[i];
        if (save.op!=IR_MOV_RR64) return 0;
        if (save.r2==src) index=save.r1+1;
        else if (save.r1==src) index=save.r2+1;
        else return 0;
    } else return 0;
    if ((gp(base)|gp(index-1))&~valid) return 0;
    return (base+1u)|(index<<8)|(scale<<13);
}

// Transfer a private value through a taken edge, fallthrough, or a guarded
// region whose two paths have the same reaching store. At a join, reject
// side entries and kill every register modified on the optional path.
__device__ __noinline__ bool edge_reloads(Function& f) {
    if (f.blocks<2 || f.has_asm) return false;
    unsigned lane=lane_id(), cap=f.slot_cap();
    auto* second=reinterpret_cast<unsigned*>(f.ws->in[1]);
    const unsigned* pred=predecessors(f,second);
    Mask* proposal=f.ws->propagate_mask;
    bool any=false;
    for (unsigned i=lane+3;i<f.n-2;i+=32) {
        const IrOp& m=f.p[i];
        proposal[i]=0;
        if (m.r2!=RBP || (m.imm&7) || m.imm<-(uint64_t)(8*cap)) continue;
        unsigned bytes=field_read(m);
        if (bytes<4 || f.ws->busy[(-m.imm-1)/8]!=bytes) continue;
        unsigned b=f.ws->block[i], pos=i;
        Mask valid=allocatable;
        for (unsigned budget=384; budget && valid; --budget) {
            if (pos==f.ws->begin[b]) {
                if (!b || !pred[b] || pred[b]>b) break;
                unsigned parent=pred[b]-1;
                if (second[b]) {
                    unsigned other=second[b]-1;
                    unsigned fork=min(parent,other), arm=max(parent,other);
                    if (arm>=b || fork+1!=arm || pred[arm]!=fork+1 || second[arm] ||
                        f.p[f.ws->begin[arm]-1].op!=IR_JCC) break;
                    unsigned end=f.ws->begin[arm+1];
                    for (unsigned t=f.ws->begin[arm];t<end;++t) {
                        const IrOp& o=f.p[t];
                        if (o.op==IR_NOP) continue;
                        if (store(o.op) && o.r1==RBP && o.imm==m.imm) { valid=0; break; }
                        valid&=~effect(o).def;
                    }
                    if (!valid) break;
                    parent=fork;
                }
                b=parent;
                pos=f.ws->begin[b+1];
            }
            const IrOp& a=f.p[--pos];
            if (a.op==IR_NOP) continue;
            if (a.imm==m.imm) {
                bool write=store(a.op) && a.r1==RBP;
                bool read=load(a.op) && a.r2==RBP;
                if (write || read) {
                    uint8_t src=write ? a.r2 : a.r1;
                    if ((valid&gp(src)) && mem_width(a.op)==bytes) {
                        proposal[i]=1u+src;
                        any=true; break;
                    }
                    if (write) {
                        if (m.op==IR_MOV_RM64 && a.op==IR_MOV_MR64) {
                            proposal[i]=saved_address(f,pos,src,valid);
                            any|=proposal[i]!=0;
                        }
                        break;
                    }
                }
            }
            valid&=~effect(a).def;
        }
    }
    __syncwarp();
    if (!__any_sync(warp,any)) return false;
    for (unsigned i=lane+3;i<f.n-2;i+=32) if (proposal[i]) {
        IrOp& o=f.p[i];
        uint8_t k=o.op==IR_XMEM ? (uint8_t)o.aux : reload_op(o.op);
        uint32_t addr=(uint32_t)proposal[i]&~255u;
        uint8_t src=(uint8_t)(proposal[i]-1);
        o={addr ? (uint8_t)IR_XMEM : k,o.r1,src,o.flags,addr ? addr|IR_LEA : 0u,0};
    }
    __syncwarp();
    return true;
}

// Keep values, not pointers, across a fall-through trace. Elide only
// repeated ordinary reads; retain every store. Unknown writes, even byte
// stores through another base, can alias any cached field.
__device__ __noinline__ bool reuse_fields(Function& f, bool after_ra) {
    bool changed=false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        unsigned first=f.ws->begin[b];
        if (b && !f.p[first].flags && f.p[first-1].op==IR_JCC) continue;
        unsigned end=f.ws->begin[b+1];
        while (end<f.n && f.p[end-1].op==IR_JCC && !f.p[end].flags)
            end=f.ws->begin[f.ws->block[end]+1];
        for (unsigned i=max(3u,first);i<end;++i) {
            const IrOp& m=f.p[i];
            bool wr=m.op==IR_MOV_MR64 || m.op==IR_MOV_MR32;
            if (!wr && m.op!=IR_MOV_RM64 && m.op!=IR_MOV_RM32) continue;
            uint8_t base=wr ? m.r1 : m.r2, src=wr ? m.r2 : m.r1;
            if ((gp(base)|gp(src))&stack || (!wr && base==src)) continue;
            unsigned bytes=mem_width(m.op);
            int64_t off=(int32_t)m.imm;
            Mask same=gp(src), free=after_ra && i+1<end && f.p[i+1].op==IR_NOP ?
                caller&~(f.live[i]|gp(src)|gp(base)) : 0;
            unsigned last=i;
            Mask choice=0;
            for (unsigned j=i+1;j<end && j-i<=192 && (same|free);++j) {
                const IrOp& o=f.p[j]; uint8_t k=o.op;
                if (k==IR_NOP) continue;
                if (k==IR_CALL_SYM || k==IR_CALL_R64 || k==IR_INLINE_ASM || k==IR_ASM_BARRIER ||
                    k==IR_PUSH || k==IR_POP || k==IR_REP_MOVSB || k==IR_REP_STOSB) break;
                if (store(k) || sse_store(k)) {
                    int64_t d=(int32_t)o.imm;
                    if (o.r1!=base || (d<off+bytes && off<d+mem_width(k))) break;
                }
                if (k==IR_XMEM && (store((uint8_t)o.aux) || (uint8_t)o.aux>=XM_STORE8)) break;
                unsigned read=field_read(o);
                if (read && read<=bytes && o.r2==base && o.imm==m.imm) {
                    choice=same ? same : free;
                    last=j;
                }
                Effect e=effect(o);
                if (e.def&gp(base)) break;
                same&=~e.def;
                free&=~(e.use|e.def);
            }
            if (!choice) continue;
            uint8_t saved=__ffsll(choice)-1;
            if (src!=saved) f.p[i+1]={IR_MOV_RR64,saved,src,0,0,0};
            for (unsigned j=i+1;j<=last;++j) {
                IrOp& o=f.p[j];
                f.live[j-1]|=gp(saved);
                unsigned read=field_read(o);
                if (read && read<=bytes && o.r2==base && o.imm==m.imm) {
                    uint8_t op=o.op==IR_XMEM ? (uint8_t)o.aux : reload_op(o.op);
                    o={op,o.r1,saved,o.flags,0,0};
                }
            }
            changed=true;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// For nonpowers d use a fixed point reciprocal with s=floor(log2 d).
// Round up when m*d - 2^(32+s) <= 2^s: even UINT32_MAX contributes
// less than 1/d error. Otherwise the floor multiplier misses by < 2^s;
// use m*(n+1), whose bias covers that error without reaching the next
// quotient. The increment and the product both fit uint64_t.
__device__ __noinline__ bool reduce_div(Function& f, unsigned first, unsigned end) {
    bool changed=false;
    for (unsigned i=first+2;i<end;++i) {
        const IrOp& op=f.p[i];
        if (op.op!=IR_DIV32 || (f.live[i]&flags) || op.r1==RDX || op.r1==RAX) continue;
        unsigned h=i-1;
        while (h>first && f.p[h].op==IR_NOP) --h;
        const IrOp& high=f.p[h];
        if (high.r1!=RDX || !((imm(high.op) && !high.imm) ||
            (high.op==IR_XOR_RR32 && high.r2==RDX))) continue;
        unsigned c=h;
        while (c>first && h-c<64) {
            const IrOp& o=f.p[--c];
            if ((effect(o).def&gp(op.r1)) || o.op==IR_ASM_BARRIER || o.op==IR_INLINE_ASM) break;
        }
        if (!imm(f.p[c].op) || f.p[c].r1!=op.r1) continue;
        unsigned d=f.p[c].imm;
        if (!d || !(d&(d-1))) continue;
        unsigned s=31-__clz(d);
        uint64_t unit=1ull<<(32+s), m=(unit+d-1)/d;
        bool down=m*d-unit>(1ull<<s);
        m-=down;
        bool rem=f.live[i]&gp(RDX);
        if (rem && (down || (f.live[i]&gp(RAX)))) continue;
        unsigned lo=h, hi=i+1, size=(rem ? 6 : 4)+down;
        // Reclaim the divisor setup and dividend move, not just padding.
        // Otherwise leave both intact and consume EAX at the high clear.
        uint8_t input=RAX;
        unsigned a=f.next(c);
        if (!(f.live[i]&gp(op.r1))) {
            if (a==h) lo=c;
            else if (a<h && copy(f.p[a].op) && f.p[a].r1==RAX &&
                     f.p[a].r2!=op.r1 && f.next(a)==h) {
                input=f.p[a].r2; lo=c;
            }
        }
        while (lo>first && hi-lo<size && f.p[lo-1].op==IR_NOP) --lo;
        while (hi<end && hi-lo<size && f.p[hi].op==IR_NOP) ++hi;
        bool result_copy=rem && hi-lo==size-1 && hi<end && copy(f.p[hi].op) &&
                         f.p[hi].r2==RDX && f.p[hi].r1==RAX && !(f.live[hi]&(gp(RDX)|flags));
        if (result_copy) ++hi;
        if (hi-lo<size) continue;
        uint8_t target=f.p[lo].flags;
        for (unsigned j=lo;j<hi;++j) f.p[j].op=IR_NOP;
        uint8_t dividend=rem ? RDX : RAX, mult=rem ? RAX : RDX;
        f.p[lo++]={IR_MOV_RR32,dividend,input,target,0,0};
        f.p[lo++]={IR_MOV_RI32,mult,0,0,0,m};
        f.p[lo++]={IR_IMUL_RR64,RAX,RDX,0,0,0};
        if (down) f.p[lo++]={IR_ADD_RR64,RAX,RDX,0,0,0};
        f.p[lo++]={IR_SHR_I64,RAX,(uint8_t)(32+s),0,0,0};
        if (rem) {
            unsigned factor=result_copy ? 0u-d : d;
            f.p[lo++]={IR_IMUL_RRI64,RAX,RAX,0,0,(uint64_t)(int64_t)(int32_t)factor};
            if (result_copy) f.p[lo]={IR_ADD_RR32,RAX,RDX,0,0,0};
            else f.p[lo]={IR_SUB_RR32,RDX,RAX,0,0,0};
        }
        i=hi-1; changed=true;
    }
    return changed;
}

// The entry sequence often copies each qword of a by-value argument
// from the incoming stack area to a second private home. After scalar
// replacement, read an immutable field in place instead. Neither address
// may be exposed; saves and alternate definitions invalidate the proof.
__device__ __noinline__ bool incoming_fields(Function& f) {
    unsigned lane=lane_id(), end=min((unsigned)f.ws->begin[1],36u);
    unsigned i=lane+3, cap=f.slot_cap();
    int dst=0, src=0;
    if (i+1<end) {
        const IrOp& a=f.p[i]; const IrOp& m=f.p[i+1];
        if (a.op==IR_MOV_RM64 && a.r2==RBP && a.imm>=16 && a.imm<65536 && !(a.imm&7) &&
            m.op==IR_MOV_MR64 && m.r1==RBP && m.r2==a.r1 && !(f.live[i+1]&gp(a.r1)) &&
            m.imm>=-(uint64_t)(8*cap) && !(m.imm&7) && f.ws->busy[(-m.imm-1)/8]==8) {
            dst=(int)m.imm; src=(int)a.imm;
        }
    }
    if (!__any_sync(warp,dst!=0)) return false;
    bool unsafe=false;
    for (unsigned j=lane+3;j<f.n-2;j+=32) {
        const IrOp& o=f.p[j];
        if (!(effect(o).use&gp(RBP))) continue;
        if (o.op==IR_LEA) unsafe|=o.r2!=RBP || !o.aux || (int64_t)o.imm>-(int64_t)o.aux;
        else if (store(o.op) || sse_store(o.op)) unsafe|=o.r1!=RBP || (int64_t)o.imm>=0;
        else if (o.op==IR_XMEM) unsafe|=o.r2!=RBP || index_tag(o) || !rr((uint8_t)o.aux);
        else unsafe|=!(load(o.op) || sse_load(o.op));
    }
    if (__any_sync(warp,unsafe)) return false;
    if (dst) for (unsigned j=3;j<f.n-2;++j) {
        const IrOp& o=f.p[j];
        if ((int)o.imm!=dst || j==i+1) continue;
        if ((store(o.op) && o.r1==RBP) || (j<i && o.r2==RBP && (load(o.op) || o.op==IR_XMEM))) {
            dst=0; break;
        }
    }
    unsigned selected=__ballot_sync(warp,dst!=0);
    if (!selected) return false;
    __syncwarp();
    for (unsigned j=3;j<f.n-2;j+=32) {
        unsigned t=j+lane;
        IrOp o{};
        if (t<f.n-2) o=f.p[t];
        if ((t<=34 && (selected&(1u<<(t-3)))) ||
            (t>3 && t<=35 && (selected&(1u<<(t-4))))) o.op=IR_NOP;
        for (unsigned m=selected;m;m&=m-1) {
            unsigned k=__ffs(m)-1;
            int from=__shfl_sync(warp,dst,k), to=__shfl_sync(warp,src,k);
            if (o.r2==RBP && (load(o.op) || o.op==IR_XMEM) && (int)o.imm==from) o.imm=to;
        }
        if (t<f.n-2) f.p[t]=o;
    }
    __syncwarp();
    return true;
}

// A fixed parser scratch register often outlives a single expression.
// Retarget its entire closed range into the final copy destination, even
// through address uses and two-address ops. Never rename implicit operands.
__device__ __noinline__ bool retarget_copies(Function& f) {
    bool changed=false;
    const Mask* entry=entry_masks(f);
    for (unsigned b=lane_id(); b<f.blocks; b+=32) {
        unsigned first=f.ws->begin[b];
        if (b && !f.p[first].flags && f.p[first-1].op==IR_JCC) continue;
        unsigned lo=max(3u,first), end=f.ws->begin[b+1];
        while (end<f.n && !f.p[end].flags && f.p[end-1].op==IR_JCC)
            end=f.ws->begin[f.ws->block[end]+1];
        for (unsigned j=end;j-->lo;) {
            IrOp& move=f.p[j];
            if (move.op!=IR_MOV_RR64 || move.r1==move.r2) continue;
            uint8_t src=move.r2, dst=move.r1;
            Mask from=gp(src), to=gp(dst);
            if ((from&f.live[j]) || ((from|to)&stack)) continue;
            unsigned i=j;
            while (i>lo && j-i<96) {
                const IrOp& op=f.p[--i];
                uint8_t k=op.op;
                if (k==IR_NOP) continue;
                if (k==IR_JCC && (entry[f.ws->block[op.imm]]&(from|to))) break;
                Effect e=effect(op);
                if (k==IR_CALL_SYM || k==IR_CALL_R64 || k==IR_INLINE_ASM || k==IR_ASM_BARRIER ||
                    (e.def&to)) break;
                if ((e.use|e.def)&from) {
                    if (!(copy(k) || imm(k) || load(k) || store(k) || ext(k) ||
                        k==IR_LEA_RIP_RELOC || k==IR_MOV_RIP_GOT || k==IR_MOV_SYM_32S ||
                        (k==IR_LEA && src!=R11 && dst!=R11) || rr(k) || ri(k) || mul(k) ||
                        k==IR_IMUL_RRI64 || k==IR_XMEM || shift(k) ||
                        (k>=IR_SHL_I32 && k<=IR_SAR_I32) || k==IR_NEG32 || k==IR_NEG64 ||
                        k==IR_NOT32 || k==IR_NOT64 || k==IR_CMOV32 || k==IR_CMOV64 ||
                        (k>=IR_SHL_CL64 && k<=IR_SAR_CL32 && src!=RCX))) break;
                    // A load through its own destination (or a conversion
                    // in place) still reads all its inputs before the write.
                    bool independent=load(k) || copy(k) || ext(k) || k==IR_LEA || k==IR_IMUL_RRI64 ||
                        (k==IR_XMEM && (load((uint8_t)op.aux) || (uint8_t)op.aux==IR_LEA));
                    if ((e.def&from) && (independent || !(e.use&from))) {
                        // Inputs of the first definition are read before
                        // overwriting dst; all later mentions are renamed.
                        f.p[i].r1=dst;
                        for (unsigned t=i+1;t<j;++t) {
                            IrOp& use=f.p[t];
                            Effect part=effect(use);
                            if (!((part.def|part.use)&from)) continue;
                            if (use.r1==src) use.r1=dst;
                            if (has_b(use.op) && use.r2==src) use.r2=dst;
                            if (use.op==IR_XMEM && index_tag(use)==src+1u)
                                use.aux=(use.aux&~0x1f00u)|((dst+1u)<<8);
                        }
                        move.op=IR_NOP; changed=true;
                        // Earlier candidates see the same live-out set.
                        j=i;
                        break;
                    }
                }
                if (e.use&to) break;
            }
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Sink an address update to the next update of that base. The old
// memory operations stay in place, with the same effective addresses.
// Refuse any observation as data or index, including an implicit use.
__device__ __noinline__ bool sink_updates(Function& f, unsigned lo, unsigned end) {
    bool changed=false;
    for (unsigned i=lo;i<end;++i) {
        IrOp& a=f.p[i];
        if ((a.op!=IR_ADD_RI64 && a.op!=IR_SUB_RI64) || (f.live[i]&flags) || (gp(a.r1)&stack)) continue;
        uint8_t reg=a.r1;
        uint64_t delta=a.op==IR_ADD_RI64 ? a.imm : -a.imm;
        for (unsigned j=i+1;j<end && j-i<=128;++j) {
            IrOp& o=f.p[j];
            uint8_t k=o.op;
            if (k==IR_NOP) continue;
            if (k==IR_CALL_SYM || k==IR_CALL_R64 || k==IR_ASM_BARRIER || k==IR_INLINE_ASM || branch(k)) break;
            if ((k==IR_ADD_RI64 || k==IR_SUB_RI64) && o.r1==reg && !(f.live[j]&flags)) {
                uint64_t sum=delta+(k==IR_ADD_RI64 ? o.imm : -o.imm);
                if (!signed32(sum)) break;
                for (unsigned u=i+1;u<j;++u)
                    if (effect(f.p[u]).use&gp(reg)) f.p[u].imm+=delta;
                a.op=IR_NOP;
                o.op=IR_ADD_RI64; o.imm=sum;
                changed=true; break;
            }
            Effect e=effect(o);
            if (e.def&gp(reg)) break;
            if (!(e.use&gp(reg))) continue;
            if (!signed32(o.imm+delta)) break;
            bool base=(load(k) || sse_load(k) || k==IR_LEA) && o.r2==reg;
            if (k==IR_XMEM && o.r2==reg && index_tag(o)!=reg+1u && o.r1!=reg) base=true;
            if (store(k) && o.r1==reg && o.r2!=reg) base=true;
            if (sse_store(k) && o.r1==reg) base=true;
            if (!base) break;
        }
    }
    return changed;
}


// After physical coloring, turn an explicit extension + 64-bit shift into
// a 32-bit shift. Upper demand is solved over the entire CFG. Counts 0 and
// >=32 have different masking/flag semantics and stay in their original form.
__device__ bool narrow_shifts(Function& f, unsigned lo, unsigned hi) {
    bool changed=false;
    for (unsigned i=lo;i<hi;++i) {
        IrOp& m=f.p[i];
        bool sign=m.op==IR_MOVSXD_RR;
        if ((!sign && m.op!=IR_MOV_RR32) || ((gp(m.r1)|gp(m.r2))&stack)) continue;
        unsigned j=f.next(i);
        if (j>=hi) continue;
        IrOp& op=f.p[j];
        if (!shift(op.op) || op.r1!=m.r1 || !op.r2 || op.r2>=32 || (f.live[j]&flags)) continue;
        if (op.op==IR_SHL_I64) {
            if (f.live[j]&gp(op.r1)) continue;
        } else if (sign) {
            if (op.op!=IR_SAR_I64 || (f.live[j]&gp(op.r1))) continue;
        } else op.op=IR_SHR_I64;
        op.op=IR_SHL_I32+(op.op-IR_SHL_I64);
        m.op=m.r1==m.r2 ? IR_NOP : IR_MOV_RR64;
        changed=true;
    }
    return changed;
}

// Track an upper bound on significant bits of each physical register.
// Unknown values are 64-bit; no narrowing is inferred from an ABI name.
__device__ __noinline__ Mask known_widths(Function& f, unsigned first, unsigned end, Mask in) {
    uint8_t width[16];
    unsigned valid=in>>48;
    for (unsigned m=valid;m;m&=m-1) {
        unsigned r=__ffs(m)-1;
        width[r]=(in&gp(r)) ? 8 : (in&gp(16+r)) ? 16 : (in&gp(32+r)) ? 31 : 32;
    }
    for (unsigned i=first;i<end;++i) {
        IrOp& o=f.p[i];
        if (o.op==IR_NOP) continue;
        Effect e=effect(o);
        unsigned def=e.def&physical;
        if (!def) continue;
        unsigned a=o.r1, b=o.r2, k=o.op;
        if (k==IR_SETCC) { width[b]=1; valid|=gp(b); continue; }
        unsigned d=a<16 && (valid&gp(a)) ? width[a] : 64;
        unsigned s=b<16 && (valid&gp(b)) ? width[b] : 64;
        valid&=~def;
        if (a>=16 || def!=gp(a) || (stack&def)) continue;
        unsigned bits=64;
        if (copy(k) || ext(k)) {
            if ((k==IR_MOVSXD_RR && s<32) || (k==IR_MOV_RR32 && s<=32) ||
                (k==IR_MOVZX_RR8 && s<=8) || (k==IR_MOVZX_RR16 && s<=16)) {
                o.op=a==b ? IR_NOP : IR_MOV_RR64; k=IR_MOV_RR64;
            }
            if (k==IR_MOV_RR64) bits=s;
            else if (k==IR_MOV_RR32) bits=min(s,32u);
            else if (k==IR_MOVZX_RR8) bits=8;
            else if (k==IR_MOVZX_RR16) bits=16;
        } else if (imm(k)) bits=64-__clzll(o.imm);
        else if (k==IR_AND_RI32 || k==IR_AND_RI64) {
            uint64_t mask=k==IR_AND_RI32 ? (uint32_t)o.imm : o.imm;
            bits=min(d,(unsigned)(64-__clzll(mask)));
            if (d<64 && !(~mask&((1ull<<d)-1)) && !(f.live[i]&flags)) {
                o.op=IR_NOP;
            }
        } else if (k==IR_AND_RR32 || k==IR_AND_RR64) {
            bits=min(min(d,s),k==IR_AND_RR32 ? 32u : 64u);
        } else if (k==IR_OR_RR32 || k==IR_XOR_RR32 || k==IR_OR_RR64 || k==IR_XOR_RR64) {
            bits=min(max(d,s),writes32(k) ? 32u : 64u);
        } else if (k==IR_ADD_RR32 || k==IR_ADD_RR64) {
            bits=min(1+max(d,s),k==IR_ADD_RR32 ? 32u : 64u);
        } else if (k==IR_ADD_RI32 || k==IR_ADD_RI64) {
            unsigned rhs=64-__clzll(k==IR_ADD_RI32 ? (uint32_t)o.imm : (uint64_t)(int64_t)(int32_t)o.imm);
            bits=min(1+max(d,rhs),k==IR_ADD_RI32 ? 32u : 64u);
        } else if (k==IR_SHR_I64 || k==IR_SHR_I32) {
            if (k==IR_SHR_I32) d=min(d,32u);
            bits=d-min(d,b&(k==IR_SHR_I32 ? 31u : 63u));
        } else if (k==IR_SHL_I64 || k==IR_SHL_I32) bits=min(d+b,k==IR_SHL_I32?32u:64u);
        else {
            unsigned m=k==IR_XMEM ? (uint8_t)o.aux : k;
            if (m==IR_MOVZX_RM8) bits=8;
            else if (m==IR_MOVZX_RM16) bits=16;
            else if (writes32(m) && !(k==IR_XMEM && !load(m) && !rr(m))) bits=32;
        }
        if (bits<64) { valid|=gp(a); width[a]=bits; }
    }
    Mask out=0;
    for (unsigned m=valid;m;m&=m-1) {
        unsigned r=__ffs(m)-1;
        unsigned bits=width[r];
        if (bits<=32) out|=gp(r+48);
        if (bits<=31) out|=gp(r+32);
        if (bits<=16) out|=gp(r+16);
        if (bits<=8) out|=gp(r);
    }
    return out;
}

// A block's first visit records only facts independent of its inputs.
// Intersect these summaries over every predecessor, including backedges.
// Four nested masks encode unsigned bounds of 8, 16, 31 and 32 bits.
__device__ __noinline__ void joined_widths(Function& f) {
    unsigned lane=lane_id();
    auto* in=reinterpret_cast<unsigned long long*>(f.ws->in[0]);
    for (unsigned b=lane;b<f.blocks;b+=32) in[b]=b ? ~0ull : 0;
    __syncwarp();
    for (unsigned b=lane;b<f.blocks;b+=32) {
        unsigned lo=max(3u,(unsigned)f.ws->begin[b]), hi=f.ws->begin[b+1];
        Mask out=0;
        if (lo<hi) {
            narrow_shifts(f,lo,hi);
            trim_extensions(f,lo,hi,true);
            out=known_widths(f,lo,hi,0);
        }
        const IrOp& last=f.p[hi-1];
        if (branch(last.op)) atomicAnd(in+f.ws->block[last.imm],(unsigned long long)out);
        if (b+1<f.blocks && last.op!=IR_JMP && !(last.op==IR_CASE && last.r1))
            atomicAnd(in+b+1,(unsigned long long)out);
    }
    __syncwarp();
    for (unsigned b=lane;b<f.blocks;b+=32) {
        if (!in[b] || in[b]==~0ull) continue;
        unsigned lo=max(3u,(unsigned)f.ws->begin[b]), hi=f.ws->begin[b+1];
        for (unsigned i=lo;i<hi;++i) {
            uint8_t k=f.p[i].op;
            if (k==IR_MOV_RR32 || ext(k) || k==IR_AND_RI32 || k==IR_AND_RI64) {
                known_widths(f,lo,hi,in[b]);
                break;
            }
        }
    }
    __syncwarp();
}


// Recognize a one-hot multiply/shift index by its complete truth table,
// not by a particular multiplier. x & -x has just 33 possible results.
// A zero input is defined by entry zero, unlike __builtin_ctz(0).
__device__ __noinline__ bool bit_index(Function& f, unsigned first, unsigned stop,
                                       const uint8_t* data, unsigned count) {
    IrOp* p=f.p;
    const IrOp& base=p[first];
    if (first+13>=stop || base.r1!=RAX) return false;
    unsigned i=first+1;
    auto take=[&](uint8_t k, uint8_t d, uint8_t s=0) {
        if (i>=stop || p[i].op!=k || p[i].r1!=d || p[i].r2!=s) return false;
        ++i; return true;
    };
    uint8_t addr=p[i].r1;
    if (addr<stack_base || !take(IR_MOV_RR64,addr,RAX)) return false;
    const IrOp input=p[i++];
    if (input.r1!=RAX) return false;
    // Both operands read exactly the same low dword. Other lifetimes
    // can use any width, provided this isn't a volatile or escaped home.
    if (input.op==IR_MOV_RM32 && input.r2==RBP) {
        int d=(int)input.imm;
        if (d>=0 || (d&7) || d<-(int)(8*f.slot_cap()) || (f.ws->busy[(-d-1)/8]&256u)) return false;
    } else if (!copy(input.op) || input.r2<first_var || input.r2>=stack_base) return false;
    uint8_t arg=p[i].r1;
    if (arg<stack_base || arg==addr || !take(IR_MOV_RR64,arg,RAX) ||
        p[i].imm!=input.imm || !take(input.op,RAX,input.r2)) return false;
    take(IR_MOVSXD_RR,RAX,RAX);
    if (!take(IR_NEG32,RAX)) return false;
    take(IR_MOVSXD_RR,RAX,RAX);
    if (!take(IR_MOV_RR64,RCX,arg) || !take(IR_AND_RR32,RAX,RCX) ||
        !take(IR_IMUL_RRI64,RAX,RAX)) return false;
    unsigned multiplier=p[i-1].imm;
    if (!take(IR_MOV_RR32,RAX,RAX)) return false;
    take(IR_MOV_RR32,RAX,RAX);
    if (!take(IR_SHR_I64,RAX,27) || !take(IR_IMUL_RRI64,RAX,RAX) || p[i-1].imm!=4 ||
        !take(IR_MOV_RR64,RCX,addr) || !take(IR_ADD_RR64,RAX,RCX) ||
        !take(IR_MOV_RM32,RAX,RAX) || p[i-1].imm || p[i-1].aux!=O2_LITERAL_READ ||
        (f.live[i-1]&(gp(addr)|gp(arg)|gp(RCX)|flags)) || count!=32) return false;
    uint32_t zero;
    memcpy(&zero,data,4);
    for (unsigned bit=0;bit<32;++bit) {
        uint32_t val;
        memcpy(&val,data+4*((multiplier<<bit)>>27),4);
        if (val!=bit) return false;
    }
    uint8_t target=base.flags;
    for (unsigned j=first;j<i;++j) p[j].op=IR_NOP;
    p[first]=input; p[first].flags=target;
    p[first+1]={IR_MOV_RI32,RCX,0,0,0,zero};
    p[first+2]={IR_BSF32,RAX,RAX,0,0,0};
    p[first+3]={IR_CMOV32,RAX,RCX,0,CC_E,0};
    return true;
}

// D1 marks direct reads but keeps lvalue materialization intact for '&'.
// Only consume the bytes once all TU and local initializers have finished.
__device__ __noinline__ bool fold_literals(Function& f, const TuEnv& env) {
    bool changed=false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        unsigned stop=f.ws->begin[b+1];
        for (unsigned i=f.ws->begin[b];i+1<stop;++i) {
            IrOp& a=f.p[i];
            if (a.op!=IR_LEA_RIP_RELOC || a.r2!=REL_SYM || a.aux || a.imm>=env.num_syms) continue;
            const SymRec& s=env.syms[a.imm];
            if (!s.literal_data || s.kind!=SYM_VAR || !s.is_defined || s.section!=SEC_DATA ||
                s.linkage!=LINK_STATIC || s.is_weak || s.is_alias || s.asm_name_len || s.val<0) continue;
            const TypeRec& t=env.types[s.type_id];
            if ((uint64_t)s.val+t.size>env.data_cap) continue;
            const uint8_t* data=env.data+s.val;
            if (t.kind==TY_ARRAY) {
                if (t.base==TID_U32 && t.size==128) changed|=bit_index(f,i,stop,data,t.array_len);
                continue;
            }
            IrOp& m=f.p[i+1];
            if (m.aux!=O2_LITERAL_READ || m.imm || m.r2!=a.r1 || m.r1!=a.r1 ||
                (m.op!=IR_MOV_RM32 && m.op!=IR_MOVSXD_RM && m.op!=IR_MOV_RM64) ||
                mem_width(m.op)!=t.size) continue;
            uint64_t v=0;
            memcpy(&v,data,t.size);
            if (!v && (f.live[i+1]&flags)) continue;
            if (m.op==IR_MOVSXD_RM) v=(uint64_t)(int64_t)(int32_t)v;
            a={IR_MOV_RI64,m.r1,0,a.flags,0,v};
            m.op=IR_NOP; changed=true;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// With a statically known stack depth, RBP is a sixth preserved register.
// Score the remaining private scalar homes before publish reuses the width
// map. Every reference must have an exact register counterpart, including
// ALU operands folded into memory late in instruction selection.
__device__ __noinline__ int frame_candidate(Function& f) {
    unsigned lane=lane_id(), cap=f.slot_cap();
    unsigned size=min(cap,(unsigned)(f.p[2].imm/8));
    if (!size || f.has_asm) return 0;
    unsigned* cost=f.ws->busy+cap;
    unsigned* weight=loop_weights(f);
    for (unsigned i=lane;i<size;i+=32) cost[i]=0;
    __syncwarp();
    for (unsigned i=lane+3;i<f.n-2;i+=32) {
        const IrOp& o=f.p[i];
        if (!(effect(o).use&gp(RBP))) continue;
        int d=(int32_t)o.imm;
        if (d>=0 || d<-(int)(size*8)) continue;
        unsigned s=(-1-d)/8;
        unsigned w=f.ws->busy[s];
        if (w!=4 && w!=8) continue;
        bool st=store(o.op);
        bool ok=(st || load(o.op)) && mem_width(o.op)==w;
        if (o.op==IR_XMEM && !index_tag(o)) {
            uint8_t k=o.aux;
            ok=(rr(k) && (k>=IR_ADD_RR32 ? 4 : 8)==w) ||
                (k==XM_CMPI32 && w==4) || (k==XM_CMPI64 && w==8);
        }
        if ((d&7) || !ok) atomicOr(cost+s,1u<<31);
        else {
            atomicAdd(cost+s,weight[f.ws->block[i]]);
            atomicOr(cost+s,st ? 1u<<30 : 1u<<29);
        }
    }
    __syncwarp();
    unsigned best=0;
    for (unsigned s=lane;s<size;s+=32) {
        if ((cost[s]>>29)!=3) continue;
        unsigned count=cost[s]&((1u<<29)-1);
        if (count>=4) best=max(best,(count<<10)|(1023-s));
    }
    for (int step=16;step;step/=2) best=max(best,__shfl_xor_sync(warp,best,step));
    return best ? -8*(1024-int(best&1023)) : 0;
}

// An inlined function can leave kilobytes of unused space between
// scalar spills. Preserve the full frame prefix down to the deepest
// addressable object; move only whole 16-byte cells below that boundary.
// Positive ABI offsets and packed immediate/disp32 pairs stay intact.
__device__ __noinline__ void pack_frame(Function& f) {
    unsigned cap=f.slot_cap()/2, lane=lane_id();
    if (f.has_asm || f.p[2].imm<=128) return;
    unsigned* map=f.ws->busy+f.slot_cap();
    for (unsigned s=lane;s<cap;s+=32) map[s]=0;
    __syncwarp();
    bool unsafe=false;
    unsigned fixed=0;
    for (unsigned i=lane+3;i<f.n-2;i+=32) {
        const IrOp& o=f.p[i];
        if (!(effect(o).use&gp(RBP))) continue;
        if (o.op==IR_LEA && o.r2==RBP && o.aux && o.imm>=-(uint64_t)(cap*16) && -o.imm>=o.aux) {
            fixed=max(fixed,(unsigned(-o.imm)+15u)/16u);
            continue;
        }
        bool st=store(o.op) || sse_store(o.op);
        if (st ? o.r1!=RBP || (store(o.op) && o.r2==RBP) :
            (o.r2!=RBP || !(load(o.op) || sse_load(o.op) || o.op==IR_XMEM))) { unsafe=true; continue; }
        if (o.op==IR_XMEM && (index_tag(o) || (uint8_t)o.aux==IR_LEA || o.r1==RBP)) { unsafe=true; continue; }
        int off=(int32_t)o.imm;
        if (off>=0) continue;
        if (off<-(int)(cap*16)) { unsafe=true; continue; }
        unsigned s=(-off-1)/16;
        atomicOr(map+s,1u);
        // x86 scalar memory operands use at most eight bytes.
        if ((off&15)>8 && s) atomicOr(map+s-1,1u);
    }
    if (__any_sync(warp,unsafe)) return;
    for (unsigned d=16;d;d/=2) fixed=max(fixed,__shfl_xor_sync(warp,fixed,d));
    __syncwarp();
    unsigned below=0;
    for (unsigned base=0;base<cap;base+=32) {
        unsigned s=base+lane;
        unsigned mask=__ballot_sync(warp,s<fixed || map[s]);
        map[s]=16*(s-below-__popc(mask&((1u<<lane)-1)));
        below+=__popc(mask);
    }
    __syncwarp();
    if (f.frame_home) f.frame_home+=map[(-1-f.frame_home)/16];
    for (unsigned i=lane+3;i<f.n-2;i+=32) {
        IrOp& o=f.p[i];
        int off=(int32_t)o.imm;
        if (off>=0 || !(effect(o).use&gp(RBP))) continue;
        off+=map[(-off-1)/16];
        o.imm=o.op==IR_XMEM ? (o.imm&0xffffffff00000000ull)|(uint32_t)off : (uint64_t)(int64_t)off;
    }
    if (!lane && fixed) f.p[2].imm=16*below;
    __syncwarp();
}

// Materialize a spilled base independently of its index. The load can
// issue before the preceding multiply/shift, and the scale fits x86 SIB.
__device__ __noinline__ bool scaled_base(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        Function region=f;
        region.n=f.ws->begin[b+1];
        for (unsigned i=max(3u,(unsigned)f.ws->begin[b]);i<region.n;++i) {
            IrOp& sh=f.p[i];
            if (sh.op==IR_IMUL_RRI64 && sh.imm && sh.imm<=72 && !((gp(sh.r1)|gp(sh.r2))&stack)) {
                // A record stride (1+2^k)*2^s fits two LEAs, including
                // the addition of the array base. No high-half truncation.
                unsigned scale=__ffs((unsigned)sh.imm)-1, odd=sh.imm>>scale;
                if (scale>3 || (odd!=3 && odd!=5 && odd!=9)) continue;
                unsigned j=region.next(i);
                if (j==region.n || (f.live[j]&flags)) continue;
                IrOp& sum=f.p[j];
                if (sum.op!=IR_ADD_RR64 || sum.r1==sum.r2 || (sh.r1!=sum.r1 && sh.r1!=sum.r2)) continue;
                uint8_t base=sh.r1==sum.r1 ? sum.r2 : sum.r1;
                if ((gp(base)&stack) || (sh.r1!=sum.r1 && (f.live[j]&gp(sh.r1)))) continue;
                unsigned sib=IR_LEA|((sh.r2+1u)<<8)|((__ffs(odd-1)-1u)<<13);
                sh={IR_XMEM,sh.r1,sh.r2,sh.flags,sib,0};
                sum={IR_XMEM,sum.r1,base,0,IR_LEA|((sh.r1+1u)<<8)|(scale<<13),0};
                changed=true; i=j; continue;
            }
            if (sh.op!=IR_SHL_I64 || sh.r2>3 || (gp(sh.r1)&stack)) continue;
            unsigned j=region.next(i);
            if (j==region.n) continue;
            IrOp& sum=f.p[j];
            if (sum.op!=IR_XMEM || sum.aux!=IR_ADD_RR64 || sum.r1!=sh.r1 || sum.r2!=RBP ||
                (f.live[j]&flags)) continue;
            Mask tmp=caller&~(f.live[j]|gp(sh.r1));
            if (!tmp) continue;
            unsigned t=region.next(j);
            uint8_t base=__ffsll(tmp)-1, idx=sh.r1;
            unsigned sib=((idx+1u)<<8)|((unsigned)sh.r2<<13);
            sh={IR_MOV_RM64,base,RBP,sh.flags,0,sum.imm};
            if (t<region.n && load(f.p[t].op) && f.p[t].r2==idx &&
                (f.p[t].r1==idx || !(f.live[t]&gp(idx)))) {
                IrOp& m=f.p[t];
                m.aux=sib|m.op; m.op=IR_XMEM; m.r2=base; sum.op=IR_NOP;
            } else sum={IR_XMEM,idx,base,0,sib|IR_LEA,0};
            changed=true; i=j;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Final copies also feed indexed addresses and selected memory compares.
// Track physical equivalence classes along a unique fallthrough, splitting
// a register from its class on every (including implicit) definition.
__device__ __noinline__ bool trace_copies(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        unsigned first=f.ws->begin[b];
        if (b && !f.p[first].flags && f.p[first-1].op==IR_JCC) continue;
        unsigned end=f.ws->begin[b+1];
        while (end<f.n && !f.p[end].flags && f.p[end-1].op==IR_JCC)
            end=f.ws->begin[f.ws->block[end]+1];
        unsigned same[16];
        for (unsigned r=0;r<16;++r) same[r]=1u<<r;
        for (unsigned i=max(3u,first);i<end;++i) {
            IrOp& o=f.p[i];
            uint8_t k=o.op;
            if (k==IR_NOP) continue;
            if (k==IR_ASM_BARRIER || k==IR_INLINE_ASM) {
                for (unsigned r=0;r<16;++r) same[r]=1u<<r;
                continue;
            }
            auto canonical=[&](uint8_t r) -> uint8_t {
                if (f.live[i]&gp(r)) return r;
                unsigned available=same[r]&f.live[i];
                if (!available) return r;
                changed=true;
                return __ffs(available)-1;
            };
            if (k==IR_MOV_RR64 && (same[o.r1]&gp(o.r2))) {
                o.op=IR_NOP; changed=true; continue;
            }
            if (store(k) || sse_store(k) || cmp(k) || k==IR_PUSH ||
                (k==IR_XMEM && (store((uint8_t)o.aux) || cmp((uint8_t)o.aux) ||
                                  (uint8_t)o.aux==XM_CMP8 || (uint8_t)o.aux==XM_CMP16)))
                o.r1=canonical(o.r1);
            if (has_b(k) && k!=IR_SETCC) o.r2=canonical(o.r2);
            if (k==IR_XMEM && index_tag(o))
                o.aux=(o.aux&~0x1f00u)|((canonical(index_tag(o)-1)+1u)<<8);
            unsigned kill=effect(o).def&physical;
            for (unsigned m=kill;m;m&=m-1) {
                unsigned r=__ffs(m)-1;
                unsigned old=same[r];
                for (unsigned group=old&~kill;group;group&=group-1) same[__ffs(group)-1]=old&~kill;
                same[r]=1u<<r;
            }
            if (k==IR_MOV_RR64 && !((gp(o.r1)|gp(o.r2))&stack)) {
                unsigned next=same[o.r2]|gp(o.r1);
                for (unsigned m=next;m;m&=m-1) same[__ffs(m)-1]=next;
            }
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// Fold a single-use address at the consumer, even when a load or a
// relocation separates the arithmetic from that consumer. Never move the
// access itself. Only extend inputs not overwritten in the interval.
__device__ __noinline__ bool select_addresses(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id(); b<f.blocks; b+=32) {
        unsigned lo=max(3u,(unsigned)f.ws->begin[b]), end=f.ws->begin[b+1];
        for (unsigned i=lo+1;i<end;++i) {
            IrOp& m=f.p[i];
            bool sib=m.op==IR_XMEM;
            bool write=store(m.op);
            if (!sib && !write && !load(m.op)) continue;
            uint8_t base=write ? m.r1 : m.r2;
            uint8_t data=write ? m.r2 : m.r1;
            unsigned idx=sib ? index_tag(m) : 0;
            if ((stack&gp(base)) || (idx && (stack&gp(idx-1)))) continue;
            uint8_t sub=sib ? (uint8_t)m.aux : m.op;
            Mask addr=gp(base)|(idx ? gp(idx-1) : 0);
            if (idx && (base+1u==idx || (m.aux&0x6000u))) continue;
            if (!load(sub) && sub!=IR_LEA && sub<XM_CMPI8) addr&=~gp(data);
            addr&=~(f.live[i]&~effect(m).def);
            Mask modified=0;
            for (unsigned j=i;j>lo && i-j<64 && addr;) {
                IrOp& a=f.p[--j];
                if (a.op==IR_NOP) continue;
                if (a.op==IR_CALL_SYM || a.op==IR_CALL_R64 || a.op==IR_ASM_BARRIER || a.op==IR_INLINE_ASM) break;
                Effect e=effect(a);
                if (addr&e.def) {
                    // Address of *ptr++: if a copy only preserves the old
                    // base, reference it from the incremented register.
                    if (a.op==IR_MOV_RR64 && !idx && a.r1==base && a.r2!=base &&
                        !(gp(a.r2)&stack) && (!sib || sub<XM_CMPI8)) {
                        unsigned u=f.next(j);
                        if (u<i && (f.p[u].op==IR_ADD_RI64 || f.p[u].op==IR_SUB_RI64) && f.p[u].r1==a.r2) {
                            uint64_t d=m.imm+(f.p[u].op==IR_ADD_RI64 ? -f.p[u].imm : f.p[u].imm);
                            bool intact=signed32(d);
                            for (unsigned z=u+1;z<i && intact;++z) intact=!(effect(f.p[z]).def&gp(a.r2));
                            if (intact) {
                                if (write) m.r1=a.r2; else m.r2=a.r2;
                                m.imm=d; a.op=IR_NOP; changed=true; break;
                            }
                        }
                    }
                    if (write && mem_width(sub)<4) break;
                    unsigned mode=0;
                    uint8_t root=base;
                    if (idx && a.op==IR_SHL_I64 && a.r2 && a.r2<=3 && !(f.live[j]&flags)) {
                        root=base==a.r1 ? idx-1 : base;
                        mode=((a.r1+1u)<<8)|(unsigned(a.r2)<<13);
                    } else if (!idx && a.op==IR_XMEM && (uint8_t)a.aux==IR_LEA && index_tag(a) &&
                               !a.imm && !(e.use&(modified|stack))) {
                        root=a.r2; mode=a.aux&~255u;
                    }
                    if (mode) {
                        m={IR_XMEM,data,root,m.flags,mode|sub,m.imm};
                        a.op=IR_NOP; changed=true; break;
                    }
                }
                modified|=e.def;
                addr&=~(e.use|e.def);
            }
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// If both comparisons are the very same register operation, the taken
// edge already supplies every flag. Retarget that edge only; other entries
// to the second comparison still execute it. Do not bypass a memory read.
__device__ __noinline__ bool reuse_compare(Function& f) {
    unsigned lane=lane_id();
    bool changed=false;
    for (unsigned base=0;base<f.blocks;base+=32) {
        unsigned b=base+lane, j=0, next=f.n;
        if (b<f.blocks) {
            j=f.ws->begin[b+1]-1;
            const IrOp& br=f.p[j];
            if (br.op==IR_JCC && !br.flags && br.imm>j) {
                unsigned prev=j, start=f.ws->begin[b];
                while (prev>start && f.p[prev-1].op==IR_NOP) --prev;
                unsigned t=f.skip(br.imm);
                if (prev>start && t<f.n) {
                    const IrOp& a=f.p[prev-1]; const IrOp& c=f.p[t];
                    if (cmp(a.op) && c.op==a.op && c.r1==a.r1 &&
                        (ri(c.op) ? a.imm==c.imm : a.r2==c.r2)) {
                        unsigned u=f.skip(t+1);
                        if (u<f.n && f.p[u].op==IR_JCC) next=u;
                    }
                }
            }
        }
        __syncwarp();
        if (next<f.n) { f.p[j].imm=next; changed=true; }
        __syncwarp();
    }
    return __any_sync(warp,changed);
}

// For x ^ (x-1), the entire value depends only on the lowest set bit.
// Prove a masked multiply/shift computes a grouped bit index on all 64
// inputs. Zero produces the same mask as bit 63 and needs a BSF fixup.
__device__ __noinline__ bool grouped_bit_index(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        Function r=f;
        r.n=f.ws->begin[b+1];
        for (unsigned i=f.ws->begin[b];i+6<r.n;++i) {
            const IrOp a=r.p[i];
            if (a.op!=IR_LEA || a.imm!=UINT64_MAX || a.r1==a.r2 || ((gp(a.r1)|gp(a.r2))&stack)) continue;
            unsigned pos[7]={i};
            for (int j=1;j<7;++j) pos[j]=pos[j-1]<r.n ? r.next(pos[j-1]) : r.n;
            if (pos[6]>=r.n) continue;
            const IrOp x=r.p[pos[1]], mask=r.p[pos[2]], bit=r.p[pos[3]];
            const IrOp mult=r.p[pos[4]], mulop=r.p[pos[5]], shr=r.p[pos[6]];
            uint8_t dst=a.r1, src=a.r2;
            if (x.op!=IR_XOR_RR64 || x.r1!=dst || x.r2!=src || mask.op!=IR_MOV_RI64 || mask.r1!=src ||
                bit.op!=IR_AND_RR64 || bit.r1!=src || bit.r2!=dst || mult.op!=IR_MOV_RI64 || mult.r1!=dst ||
                mulop.op!=IR_IMUL_RR64 || mulop.r1!=dst || mulop.r2!=src || shr.op!=IR_SHR_I64 ||
                shr.r1!=dst || shr.r2>=64 || (r.live[pos[6]]&(gp(src)|flags))) continue;
            uint64_t zero=(mask.imm*mult.imm)>>shr.r2;
            unsigned scale=0;
            while (scale<6 && (63u>>scale)>zero) ++scale;
            if (scale>=6 || (63u>>scale)!=zero) continue;
            bool matches=true;
            for (unsigned j=0;j<63 && matches;++j) {
                uint64_t low=(2ull<<j)-1;
                matches=(((low&mask.imm)*mult.imm)>>shr.r2)==(j>>scale);
            }
            if (!matches) continue;
            r.p[i]={IR_BSF64,dst,src,a.flags,0,0};
            r.p[pos[1]]={IR_MOV_RI32,src,0,0,0,63};
            r.p[pos[2]]={IR_CMOV32,dst,src,0,CC_E,0};
            for (int j=3;j<7;++j) r.p[pos[j]].op=IR_NOP;
            if (scale) r.p[pos[3]]={IR_SHR_I64,dst,(uint8_t)scale,0,0,0};
            i=pos[6]; changed=true;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// On the unique nonzero fallthrough of a 64-bit comparison, BSF has a
// defined 0..63 result. No zero-case fixup or dword extension is needed.
__device__ __noinline__ bool guarded_scans(Function& f) {
    bool changed=false;
    for (unsigned phase=0; phase<2; ++phase) {
        __syncwarp();
        for (unsigned b=2*lane_id()+phase; b<f.blocks; b+=64) {
            unsigned j=f.ws->begin[b+1]-1;
            if (f.p[j].op!=IR_JCC || f.p[j].r1!=CC_E || j+1>=f.n || f.p[j+1].flags) continue;
            unsigned t=j, lo=f.ws->begin[b];
            while (t>lo && f.p[t-1].op==IR_NOP) --t;
            if (t==lo) continue;
            unsigned test_at=t-1;
            const IrOp& move=f.p[test_at];
            if (move.op==IR_MOV_RR64) {
                while (test_at>lo && f.p[test_at-1].op==IR_NOP) --test_at;
                if (test_at==lo || f.p[test_at-1].r1!=move.r2) continue;
                --test_at;
            }
            const IrOp& cond=f.p[test_at];
            uint8_t k=cond.op==IR_XMEM ? (uint8_t)cond.aux : cond.op;
            if (!(k==IR_XOR_RR64 || k==IR_SUB_RR64 || k==IR_AND_RR64 || k==IR_OR_RR64 ||
                  (k==IR_TEST_RR64 && cond.op==k && cond.r1==cond.r2) || (k==IR_CMP_RI64 && !cond.imm))) continue;
            unsigned i=f.next(j);
            if (i==f.n || f.p[i].op!=IR_BSF64 || f.p[i].r2!=move.r1) continue;
            unsigned a=f.next(i), c=a<f.n ? f.next(a) : f.n;
            if (c>=f.n || f.p[a].op!=IR_MOV_RI32 || !f.p[a].imm || f.p[a].r1==f.p[i].r1 ||
                f.p[c].op!=IR_CMOV32 || f.p[c].aux!=CC_E || f.p[c].r2!=f.p[a].r1 ||
                f.p[c].r1!=f.p[i].r1 || (f.live[c]&gp(f.p[a].r1))) continue;
            f.p[a].op=f.p[c].op=IR_NOP;
            changed=true;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// A 16-byte transfer is safe even with overlapping ranges when both
// scalar reads precede both stores. Do not widen interleaved transfers.
__device__ __noinline__ void pair_transfers(Function& f) {
    bool fp=false;
    for (unsigned i=lane_id();i<f.n;i+=32)
        fp|=f.p[i].op>=IR_MOVSD_RR && f.p[i].op<=IR_CVTTSS2SI64;
    if (__any_sync(warp,fp)) return;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        Function r=f;
        r.n=f.ws->begin[b+1];
        for (unsigned i=f.ws->begin[b];i<r.n;++i) {
            IrOp& a=r.p[i];
            if (a.op!=IR_MOV_RM64 || a.r1==a.r2) continue;
            unsigned j=r.next(i), k=j<r.n ? r.next(j) : r.n, t=k<r.n ? r.next(k) : r.n;
            if (t>=r.n) continue;
            IrOp& hi=r.p[j]; IrOp& put=r.p[k]; IrOp& last=r.p[t];
            if (hi.op!=a.op || hi.r2!=a.r2 || hi.imm!=a.imm+8 || hi.r1==a.r1 ||
                put.op!=IR_MOV_MR64 || last.op!=put.op || put.r1!=last.r1 || put.imm+8!=last.imm ||
                put.r2!=a.r1 || last.r2!=hi.r1) continue;
            Mask temps=gp(a.r1)|gp(hi.r1);
            if ((temps&(r.live[t]|gp(put.r1))) || ((temps|gp(a.r2)|gp(put.r1))&stack)) continue;
            a.op=IR_MOVDQU_XM; a.r1=XMM0;
            put.op=IR_MOVDQU_MX; put.r2=XMM0;
            hi.op=last.op=IR_NOP; i=t;
        }
    }
    __syncwarp();
}


// Coloring and frame selection can expose short arithmetic chains after
// the last expression pass. Only a ZF consumer can reuse arithmetic flags;
// signed comparisons and carry chains still need their own test.
__device__ __noinline__ bool select_final(Function& f) {
    bool changed=false;
    for (unsigned b=lane_id();b<f.blocks;b+=32) {
        unsigned lo=max(3u,(unsigned)f.ws->begin[b]);
        Function r=f;
        r.n=min(f.n-2,(unsigned)f.ws->begin[b+1]);
        for (unsigned i=lo;i<r.n;++i) {
            IrOp& a=f.p[i];
            if (a.op==IR_NOP) continue;
            unsigned j=r.next(i);
            if (j==r.n) break;
            IrOp& m=f.p[j];
            if (test(m.op) && m.r1==m.r2 && m.r1==a.r1) {
                unsigned t=r.next(j);
                uint8_t k=a.op==IR_XMEM ? (uint8_t)a.aux : a.op;
                bool alu=(rr(k) || ri(k)) && !cmp(k);
                if (alu && (m.op==IR_TEST_RR64 || writes32(k)) && t<r.n &&
                    (f.p[t].op==IR_JCC || f.p[t].op==IR_SETCC) && zero_cc(f.p[t].r1) &&
                    !(f.live[t]&flags)) {
                    m.op=IR_NOP; changed=true; continue;
                }
            }
            if (a.op!=IR_MOV_RR64 || a.r1==a.r2 || ((gp(a.r1)|gp(a.r2))&stack)) continue;
            if (cmp(m.op) && !(f.live[j]&gp(a.r1)) &&
                (m.r1==a.r1 || (rr(m.op) && m.r2==a.r1))) {
                if (m.r1==a.r1) m.r1=a.r2;
                if (rr(m.op) && m.r2==a.r1) m.r2=a.r2;
                a.op=IR_NOP; changed=true; continue;
            }
            if (m.r1!=a.r1 || (f.live[j]&flags)) continue;
            if ((m.op==IR_ADD_RI64 || m.op==IR_SUB_RI64) && a.r1!=R11) {
                uint64_t d=m.op==IR_ADD_RI64 ? m.imm : -m.imm;
                if (!signed32(d)) continue;
                a={IR_LEA,a.r1,a.r2,a.flags,0,d};
            } else if (m.op==IR_ADD_RR64 && m.r2!=a.r1 && !(gp(m.r2)&stack)) {
                a={IR_XMEM,a.r1,a.r2,a.flags,IR_LEA|((m.r2+1u)<<8),0};
            } else continue;
            m.op=IR_NOP; changed=true;
        }
    }
    __syncwarp();
    return __any_sync(warp,changed);
}

// For private values used exclusively as complementary shift counts,
// store their negation. The machine shift masks off multiples of its
// width. Reject the entire home if one definition or use is unsuitable.
__device__ __noinline__ bool complement_counts(Function& f) {
    unsigned lane=lane_id(), cap=f.slot_cap();
    unsigned* cost=f.ws->busy+cap;
    IrOp* p=f.p;
    bool variable=false;
    for (unsigned i=lane;i<f.n;i+=32)
        variable|=p[i].op>=IR_SHL_CL64 && p[i].op<=IR_SAR_CL32;
    if (!__any_sync(warp,variable)) return false;
    for (unsigned i=lane;i<cap;i+=32) cost[i]=0;
    __syncwarp();
    // One proposal per original instruction. Validate against an immutable
    // image before inserting NEG and shifting the store by one slot.
    Mask* proposal=f.ws->propagate_mask;
    for (unsigned i=3+lane;i<f.n-2;i+=32) {
        proposal[i]=0;
        const IrOp& a=p[i];
        if (!a.imm || a.imm<-(uint64_t)(8*cap) || (a.imm&7) || !(effect(a).use&gp(RBP))) continue;
        unsigned s=(-a.imm-1)/8;
        if (f.ws->busy[s]!=4) continue;
        if (a.op==IR_MOV_MR32 && a.r1==RBP && i+1<f.n-2 && p[i+1].op==IR_NOP &&
            !p[i+1].flags && !(gp(a.r2)&stack) && !(f.live[i]&(gp(a.r2)|flags))) {
            proposal[i]=1;
            atomicAdd(cost+s,1u<<16);
            continue;
        }
        auto valid_shift=[&](unsigned sub,unsigned t,unsigned end,uint64_t constant) {
            return t<end && !(f.live[sub]&flags) && p[t].op>=IR_SHL_CL64 && p[t].op<=IR_SAR_CL32 &&
                   p[t].r1!=RCX && !(f.live[t]&gp(RCX)) &&
                   !(constant&(p[t].op<=IR_SAR_CL64 ? 63 : 31));
        };
        if (a.op==IR_XMEM && a.aux==IR_SUB_RR32 && a.r2==RBP && a.r1==RCX) {
            // Coloring can fold the load into the subtraction itself.
            unsigned b=f.ws->block[i], lo=f.ws->begin[b], j=i;
            while (j>lo && p[j-1].op==IR_NOP) --j;
            if (j>lo && imm(p[j-1].op) && p[j-1].r1==RCX && p[j-1].imm &&
                valid_shift(i,f.next(i),f.ws->begin[b+1],p[j-1].imm)) proposal[i]=j-1;
        } else if (a.op==IR_MOV_RM32 && a.r2==RBP && !(gp(a.r1)&(stack|gp(RCX)))) {
            Function r=f; r.n=f.ws->begin[f.ws->block[i]+1];
            // A second shift may share the count in its source register.
            // Keep that load when both users are rewritten, rather than
            // introducing another memory operation at the second use.
            Mask first=0;
            unsigned steps=0;
            for (unsigned j=r.next(i);j<r.n && steps++<20;j=r.next(j)) {
                if (imm(p[j].op) && p[j].r1==RCX && p[j].imm) {
                    unsigned sub=r.next(j), t=sub<r.n ? r.next(sub) : r.n;
                    if (valid_shift(sub,t,r.n,p[j].imm) && p[t].r1!=a.r1 &&
                        p[sub].op==IR_SUB_RR32 && p[sub].r1==RCX && p[sub].r2==a.r1) {
                        Mask pair=(Mask(sub)<<16)|j;
                        if (!(f.live[sub]&gp(a.r1))) { proposal[i]=(first<<32)|pair; break; }
                        if (first) break;
                        first=pair; j=t;
                        continue;
                    }
                }
                if (first && copy(p[j].op) && p[j].r1==a.r1 && p[j].r2==a.r1) continue;
                Effect e=effect(p[j]);
                if ((e.use|e.def)&gp(a.r1) || (e.use&gp(RBP)) || branch(p[j].op)) break;
            }
        }
        if (proposal[i]) atomicAdd(cost+s,1u);
        else atomicOr(cost+s,1u<<31);
    }
    __syncwarp();
    bool changed=false;
    for (unsigned i=3+lane;i<f.n-2;i+=32) {
        Mask plan=proposal[i];
        if (!plan) continue;
        IrOp& a=p[i];
        unsigned n=cost[(-a.imm-1)/8], defs=n>>16;
        if (!defs || (n&65535)<2*defs) continue;
        if (plan==1) {
            p[i+1]=a; p[i+1].flags=0;
            a={IR_NEG32,a.r2,0,a.flags,0,0};
        } else if (a.op==IR_XMEM) {
            p[plan].op=IR_NOP;
            a={IR_MOV_RM32,RCX,RBP,0,0,a.imm};
        } else if (plan>>32) {
            for (unsigned k=0;k<2;++k,plan>>=32) {
                p[plan&65535]={IR_MOV_RR32,RCX,a.r1,0,0,0};
                p[(plan>>16)&65535].op=IR_NOP;
            }
        } else {
            p[plan&65535]={IR_MOV_RM32,RCX,RBP,0,0,a.imm};
            a.op=p[plan>>16].op=IR_NOP;
        }
        changed=true;
    }
    __syncwarp();
    return __any_sync(warp,changed);
}


#include "gpu_opt_bytes.cuh"
#include "gpu_opt_states.cuh"

// A macro-expanded expression can put thousands of instructions in a
// single basic block. Distribute only block-local scans over disjoint
// intervals, keeping the real CFG, live-out at every cut and allocation
// intact. Shift cuts between passes to expose patterns at the seams.
// The suffix scratch is idle between liveness solves; no new allocation.
struct LocalRanges {
    const uint16_t* start;
    unsigned count;

    __device__ LocalRanges(Function& f, bool tile, unsigned pass)
        : start(f.ws->begin), count(f.blocks) {
        if (!tile || f.n<=OPT_OPS) return;
        constexpr unsigned width=128;
        unsigned lane=lane_id(), offset=(pass&1) ? width/2 : 0;
        uint16_t* cuts=reinterpret_cast<uint16_t*>(f.ws->propagate_mask);
        unsigned used=0;
        for (unsigned base=0; base<count; base+=32) {
            unsigned b=base+lane;
            unsigned first=b<count ? start[b] : f.n;
            unsigned len=b<count ? start[b+1]-first : 0;
            unsigned parts=len>2*width ? (len+offset+width-1)/width : unsigned(len!=0);
            unsigned sum=parts;
            for (int d=1; d<32; d*=2) {
                unsigned prev=__shfl_up_sync(warp,sum,d);
                if (lane>=d) sum+=prev;
            }
            for (unsigned j=0; j<parts; ++j)
                cuts[used+sum-parts+j]=first+(j ? j*width-offset : 0);
            used+=__shfl_sync(warp,sum,31);
        }
        if (!lane) cuts[used]=f.n;
        __syncwarp();
        start=cuts;
        count=used;
    }
};

// A macro expansion can leave thousands of holes after the first round.
// Pack only the private retry image, preserving every instruction in order.
// The rank of a deleted branch target denotes the next surviving instruction.
__device__ __noinline__ bool compact_working_ir(Function& f) {
    const unsigned lane=lane_id();
    unsigned count=0;
    bool invalid=false;
    auto* rank=reinterpret_cast<uint16_t*>(f.ws->propagate_mask);
    for (unsigned base=0;base<f.n;base+=32) {
        unsigned i=base+lane;
        if (i<f.n && branch(f.p[i].op) && f.p[i].imm>=f.n) invalid=true;
        unsigned kept=__ballot_sync(warp,i<f.n && f.p[i].op!=IR_NOP);
        if (i<f.n) rank[i]=count+__popc(kept&((1u<<lane)-1u));
        count+=__popc(kept);
    }
    // Leave sparse edits alone. partition() rejects malformed edges before
    // the next solve; never use one as an index here.
    if (__any_sync(warp,invalid) || count*4>f.n*3) return false;
    __syncwarp();
    IrOp* dst=count*sizeof(IrOp)<=f.ws->hot_bytes ? f.ws->hot : f.p;
    // Each tile reads before overwriting its own (or an earlier) tile.
    for (unsigned base=0;base<f.n;base+=32) {
        unsigned i=base+lane;
        IrOp o{};
        if (i<f.n) o=f.p[i];
        if (i<f.n && branch(o.op)) o.imm=rank[o.imm];
        __syncwarp();
        if (i<f.n && o.op!=IR_NOP) dst[rank[i]]=o;
        __syncwarp();
    }
    f.p=dst;
    f.n=count;
    if (count*(sizeof(IrOp)+sizeof(Mask))<=f.ws->hot_bytes)
        f.live=reinterpret_cast<Mask*>(dst+count);
    // The original parser indices no longer apply. Keep all R11 address
    // sentinels when removing dead copies from a packed image.
    f.original=nullptr;
    return true;
}

// Only a block's ordered transfers share state. The lanes own disjoint
// regions and votes control whether another dataflow solve is necessary.
__device__ bool optimize(Function& f, IrFuncMeta& fm, const TuEnv& env, Tuple modes) {
    unsigned lane=lane_id();
    if (!f.prepare(env) || (modes && !substitute_modes(f,modes)) || !f.promote() || !f.analyze(false))
        return false;
    // Uninitialized values on infeasible CFG paths cannot be given arbitrary
    // precolors. Keep those slots in memory, without penalizing the others.
    Mask incoming=f.live[0]&vars;
    if (incoming) {
        for (unsigned i=3+lane; i<f.n-2; i+=32) {
            IrOp& o=f.p[i];
            if ((effect(o).def|effect(o).use)&incoming) {
                IrOp orig=f.original[i];
                if (load(orig.op) || store(orig.op)) {
                    orig.flags=o.flags;
                    // The direct offset may come from a field address, not
                    // from the original load/store's own displacement.
                    if (load(orig.op)) orig.r2=RBP; else orig.r1=RBP;
                    orig.imm=o.imm;
                    o=orig;
                }
            }
        }
        __syncwarp();
        if (!f.analyze(false)) return false;
    }
    if (fold_literals(f,env) && !f.analyze(false)) return false;
    if (f.n>OPT_OPS && !f.has_asm && forward_slots(f) && !f.analyze(false)) return false;
    if (f.has_call && !f.has_fp && !f.has_asm && align_calls(f) && !f.analyze(false)) return false;
    for (int phase=0; phase<2; ++phase) {
        for (int pass=0; pass<8; ++pass) {
            if (!phase && (pass==1 || pass==4) && !f.has_asm && f.blocks>1 &&
                uniform_locals(f) && !f.analyze(false)) return false;
            if (env.plain_memory && !f.has_asm && (pass==1 || pass==4) &&
                reuse_fields(f,phase!=0) && !f.analyze(false)) return false;
            bool local=false;
            LocalRanges scans(f,env.compile_flags&CF_KBUILD,pass);
            for (unsigned b=lane; b<scans.count; b+=32) {
                Function part=f;
                uint32_t first=max(3u,unsigned(scans.start[b]));
                uint32_t stop=min(f.n-2,unsigned(scans.start[b+1]));
                part.n=stop; // bound next() as well as the explicit loops
                if (first<stop) {
                    if (phase && pass<4 && !f.has_asm) local|=reuse_address(part,first,stop);
                    local|=coalesce_chain(part,first,stop);
                    local|=trim_extensions(part,first,stop);
                    if (pass<4) local|=forward_constants(part,first,stop);
                    local|=part.propagate(first,stop);
                    if (!phase && pass<3) local|=remat_addresses(part,first,stop);
                    local|=fold_offsets(part,first,stop);
                    if (phase) local|=sink_updates(part,first,stop);
                }
            }
            __syncwarp();
            bool dirty=__any_sync(warp,local), changed=false;
            if (phase && pass==1 && f.blocks>1 && !f.has_asm && implied_guards(f)) {
                if (!f.partition()) return false;
                prune_unreachable(f);
                if (!f.analyze()) return false;
                changed=true; dirty=false;
            }
            if (phase && (pass==0 || pass==3)) dirty|=cache_private(f);
            if ((!phase && pass<3) || (phase && pass==1)) dirty|=remove_unread(f);
            if (dirty && !f.analyze(false)) return false;
            changed|=dirty;
            bool simplified=false;
            if (!f.simplify(simplified) || (simplified && !f.analyze(false))) return false;
            if (phase && pass<5) {
                if (select_diamonds(f)) {
                    simplified=true;
                    if (!f.analyze()) return false;
                }
                if (reload_pop(f) || late_stack(f)) {
                    simplified=true;
                    if (!f.analyze(false)) return false;
                }
            }
            local=false;
            LocalRanges pairs(f,env.compile_flags&CF_KBUILD,pass);
            for (unsigned b=lane; b<pairs.count; b+=32) {
                Function part=f;
                uint32_t first=max(3u,unsigned(pairs.start[b]));
                part.n=min(f.n-2,unsigned(pairs.start[b+1]));
                if (first<part.n) local|=part.combine(first,phase==1);
            }
            __syncwarp();
            bool combined=__any_sync(warp,local);
            if (phase && !combined) {
                bool rotated=false;
                if (!lane) for (unsigned b=0; b<f.blocks && !rotated; ++b)
                    rotated=rotate_loop(f,f.ws->begin[b+1]-1);
                __syncwarp();
                combined=__any_sync(warp,rotated);
            }
            if (!combined && !simplified && !changed) break;
            if ((env.compile_flags&CF_KBUILD) && f.n>OPT_OPS && (pass==0 || pass==2) && !f.has_fp)
                combined|=compact_working_ir(f);
            if (combined && !f.analyze()) return false;
        }
        if (!phase && color_temporaries(f) && !f.analyze(false)) return false;
        if (!phase && (!f.allocate(fm) || !f.analyze(false))) return false;
        if (!phase && join_stack(f) && !f.analyze(false)) return false;
        if (!phase && late_stack(f) && !f.analyze(false)) return false;
        if (!phase && forward_slots(f) && !f.analyze(false)) return false;
        if (!phase) {
            if (!f.has_asm && f.blocks>1 && uniform_locals(f,true)) {
                remove_unread(f);
                if (!f.analyze(false)) return false;
            }
            for (unsigned depth=0; depth<3; ++depth) {
                bool reloaded=false;
                for (unsigned b=lane; b<f.blocks; b+=32)
                    reloaded|=remat_addresses(f,max(3u,(unsigned)f.ws->begin[b]),f.ws->begin[b+1]);
                __syncwarp();
                bool again=__any_sync(warp,reloaded);
                if (again) remove_unread(f);
                if (again && !f.analyze(false)) return false;
                bool fields=expose_fields(f,true);
                if (fields && !f.analyze(false)) return false;
                if (!again) break;
            }
            if (field_addresses(f) && !f.analyze(false)) return false;
            for (unsigned step=0; step<4 && sweep_unused(f); ++step)
                if (!f.analyze(false)) return false;
            if (reclassify_frame(f) && (!promote_doubles(f,f.slot_cap()) || !f.analyze(false))) return false;
        }
        if (!phase && !color_frame(f,fm)) return false;
        if (!phase && !f.has_asm && trace_reloads(f) && !f.analyze(false)) return false;
        if (!phase && edge_reloads(f) && !f.analyze(false)) return false;
    }
    bool divided=false;
    for (unsigned b=lane;b<f.blocks;b+=32)
        divided|=reduce_div(f,max(3u,(unsigned)f.ws->begin[b]),min(f.n-2,(unsigned)f.ws->begin[b+1]));
    __syncwarp();
    if (__any_sync(warp,divided) && !f.analyze(false)) return false;
    if (!f.has_asm && join_scans(f) && !f.analyze()) return false;
    if (!f.analyze(false,0,true)) return false;
    joined_widths(f);
    if (!f.analyze(false)) return false;
    // Re-solve after upper-demand trimming: newly exposed 64-bit copies
    // can close ranges which were partial writes before narrowing.
    if (retarget_copies(f)) {
        if (!f.analyze(false)) return false;
        if (sweep_unused(f) && !f.analyze(false)) return false;
    }
    // Coalescing has shortened both the precolored ranges and the frame
    // lifetimes. Retry the remaining private banks before selecting memory
    // immediates, which do not have a virtual-register representation.
    if (f.n>OPT_OPS && !f.has_asm && !color_frame(f,fm)) return false;
    if (f.n>OPT_OPS && edge_reloads(f)) {
        remove_unread(f);
        if (!f.analyze(false)) return false;
    }
    if (!f.has_asm && incoming_fields(f) && !f.analyze(false)) return false;
    if (branch_predicates(f,env.plain_memory && !f.has_asm) && !f.analyze()) return false;
    if (!f.has_asm && reuse_compare(f)) {
        if (!f.partition()) return false;
        prune_unreachable(f);
        if (!f.analyze()) return false;
    }
    if (!f.has_asm && f.n>OPT_OPS && complement_counts(f) && !f.analyze(false)) return false;
    if (scaled_base(f) && !f.analyze(false)) return false;
    if (select_addresses(f) && !f.analyze(false)) return false;
    if (select_updates(f) && !f.analyze()) return false;
    memory_operands(f);
    // Final memory folding can kill the old compare register on a default
    // edge. The dispatcher must consult the live-in of the actual target.
    if (!f.analyze(false)) return false;
    if (f.has_fp && !f.has_asm && bypass_transfers(f) && !f.analyze(false)) return false;
    if (trace_copies(f)) {
        if (!f.analyze(false)) return false;
        if (sweep_unused(f) && !f.analyze(false)) return false;
    }
    if (!f.has_asm && select_final(f) && !f.analyze(false)) return false;
    if (!f.has_asm && grouped_bit_index(f) && !f.analyze(false)) return false;
    if (!f.has_asm && guarded_scans(f) && !f.analyze(false)) return false;
    if (!f.has_asm && !(env.compile_flags&CF_KERNEL_MODEL)) {
        if (optimize_bytes(f) && !f.analyze()) return false;
        if (f.blocks>5 && compact_sets(f) && !f.analyze()) return false;
        if (env.plain_memory && pack_fields(f) && !f.analyze()) return false;
        if (f.has_dispatch && optimize_states(f) && !f.analyze()) return false;
        if (f.has_fp && (!scalar_copies(f) || !f.analyze(false))) return false;
        if (env.plain_memory) pair_transfers(f);
    }
    if (!(env.compile_flags&CF_KERNEL_MODEL)) f.frame_home=frame_candidate(f);
    if (!(env.compile_flags&CF_KERNEL_MODEL)) pack_frame(f);
    if (f.has_fp && !f.has_asm && env.plain_memory && (!pack_pairs(f) || !single_intervals(f))) return false;
    f.finish(fm,(env.compile_flags&CF_STACK_GUARD)!=0);
    __syncwarp();
    return f.partition();
}

// Compact live IR directly into the arena. For a conditional loop with
// a terminating side exit, keep the update on the fallthrough path and
// move the cold region after RET. No instruction is duplicated or dropped.
__device__ unsigned publish(Function& f, IrOp* dst) {
    unsigned lane=lane_id();
    uint16_t* remap=f.ws->block;
    IrOp* p=f.p;
    if (f.n>=16384) {
        // No spare remap bits for cold-block tags in a 16-bit index.
        // A targeted NOP maps to the next surviving instruction. Merge all
        // such labels at the compact index, just like the incoming edges.
        uint32_t* targets=f.ws->targets;
        for (unsigned t=lane; t<(f.n+31)/32; t+=32) targets[t]=0;
        __syncwarp();
        unsigned count=0;
        for (unsigned base=0; base<f.n; base+=32) {
            unsigned i=base+lane;
            unsigned mask=__ballot_sync(warp,i<f.n && p[i].op!=IR_NOP);
            if (i<f.n) {
                unsigned pos=count+__popc(mask&((1u<<lane)-1));
                remap[i]=pos;
                if (p[i].flags&1u) atomicOr(&targets[pos/32],1u<<(pos&31));
            }
            count+=__popc(mask);
        }
        __syncwarp();
        for (unsigned i=lane; i<f.n; i+=32) {
            IrOp o=p[i];
            if (o.op==IR_NOP) continue;
            unsigned pos=remap[i];
            if (branch(o.op)) o.imm=remap[o.imm];
            o.flags=(targets[pos/32]>>(pos&31))&1;
            if (o.op==IR_CALL_SYM) o.aux=0;
            if (o.flags) {
                Effect e=effect(o);
                f.ws->propagate_mask[pos]=e.use|(f.live[i]&~e.def);
            }
            dst[pos]=o;
        }
        return count;
    }
    unsigned score=0;
    if (!f.has_asm) for (unsigned b=lane; b<f.blocks; b+=32) {
        uint32_t tail=f.ws->begin[b];
        uint32_t end=f.ws->begin[b+1]-1;
        if (p[end].op!=IR_JCC || p[end].imm>=tail || tail==0) continue;
        uint32_t j=tail-1;
        while (j && p[j].op==IR_NOP) --j;
        if (p[j].op!=IR_JMP || (p[j].imm>=p[end].imm && p[j].imm<=end)) continue;
        unsigned block=f.ws->block[p[end].imm];
        uint32_t branch_at=f.ws->begin[block+1]-1;
        if (branch_at>=j || p[branch_at].op!=IR_JCC || p[branch_at].imm!=tail) continue;
        score=max(score,((tail-branch_at)<<16)|branch_at);
    }
    for (int d=16; d; d/=2) score=max(score,__shfl_xor_sync(warp,score,d));
    unsigned best=score ? (score&65535u) : f.n;
    unsigned cold=best<f.n ? f.skip(best+1) : f.n;
    unsigned stop=best<f.n ? (uint32_t)p[best].imm : f.n;
    __syncwarp();
    // A guard that only returns zero is another self-contained cold block.
    // Encode the partition and edge direction in the high remap bits while
    // the warp computes compact offsets for both streams.
    constexpr unsigned cold_bit=1u<<15, flip_bit=1u<<14;
    for (unsigned t=lane; t<(f.n+31)/32; t+=32) f.ws->targets[t]=0;
    for (unsigned i=lane; i<f.n; i+=32)
        remap[i]=(i>=cold && i<stop ? cold_bit : 0u) | (i==best ? flip_bit : 0u);
    __syncwarp();
    if (!f.has_asm) for (unsigned i=lane; i<f.n; i+=32) {
        if (p[i].op!=IR_JCC || p[i].imm<=i || (i>=best && i<stop)) continue;
        unsigned z=f.skip(i+1);
        if (z>=f.n || !imm(p[z].op) || p[z].r1!=RAX || p[z].imm) continue;
        unsigned j=f.skip(z+1);
        if (j>=f.n || p[j].op!=IR_JMP || f.skip(j+1)!=f.skip(p[i].imm) ||
            p[f.skip(p[j].imm)].op!=IR_RET || (i<best && j>=best)) continue;
        remap[i]=flip_bit; remap[z]=remap[j]=cold_bit;
    }
    __syncwarp();
    for (unsigned i=lane; i<f.n; i+=32) if (branch(p[i].op)) {
        unsigned t=f.skip((remap[i]&flip_bit)?i+1:p[i].imm);
        atomicOr(&f.ws->targets[t/32],1u<<(t&31));
    }
    __syncwarp();
    unsigned count=0, moved=0;
    for (unsigned base=0; base<f.n; base+=32) {
        unsigned i=base+lane;
        bool valid=i<f.n && p[i].op!=IR_NOP;
        bool slow=i<f.n && (remap[i]&cold_bit);
        unsigned hot_bits=__ballot_sync(warp,valid && !slow);
        unsigned cold_bits=__ballot_sync(warp,valid && slow);
        if (i<f.n) remap[i]|=(slow?moved:count)+__popc((slow?cold_bits:hot_bits)&((1u<<lane)-1));
        count+=__popc(hot_bits); moved+=__popc(cold_bits);
    }
    __syncwarp();
    for (uint32_t i=lane; i<f.n; i+=32) {
        IrOp op=p[i];
        if (op.op==IR_NOP) continue;
        auto mapped=[&](unsigned x) { return (remap[x]&0x3fffu)+((remap[x]&cold_bit)?count:0); };
        if (op.op==IR_JMP && p[f.skip(op.imm)].op==IR_RET) op.op=IR_RET;
        if (remap[i]&flip_bit) { op.r1^=1; op.imm=mapped(f.skip(i+1)); }
        else if (branch(op.op)) op.imm=mapped(f.skip(op.imm));
        op.flags=(f.ws->targets[i/32]>>(i&31))&1;
        if (op.op==IR_CALL_SYM) op.aux=0;
        dst[mapped(i)]=op;
        Effect e=effect(op);
        f.ws->busy[mapped(i)]=(uint32_t)((e.use|e.def|f.live[i])&physical) | ((f.live[i]&flags)?65536u:0u);
        if ((op.op==IR_REP_MOVSB || op.op==IR_REP_STOSB) && (e.def&f.live[i]))
            f.ws->busy[mapped(i)]|=1u<<17; // preserve post-copy pointers/count
        if (op.flags) f.ws->propagate_mask[mapped(i)]=e.use|(f.live[i]&~e.def);
    }
    return count+moved;
}

// Strip-mine short counted loops in groups of four. Lanes inspect candidate
// backedges concurrently; the winner is emitted by instruction rank. Memory
// operations stay in source order, with a scalar path for every short tail.
// Index loops require an unsigned, zero-based induction. Pointer scans
// compensate the induction variables on each early exit before rejoining.
struct Group {
    unsigned head, end, body, exit, stride;
    uint8_t iv, limit, ptr, tmp;
    bool scan, wide;
};

__device__ bool group_loop(const IrOp* p, const uint32_t* busy, unsigned n, unsigned end, Group& g) {
    if (p[end].op!=IR_JCC || p[end].imm>=end || end+1>=n) return false;
    unsigned h=p[end].imm;
    if (h<2 || end-h<3 || end-h>10 || p[h-1].op!=IR_JCC || p[h-1].imm!=end+1) return false;
    g.head=h; g.end=end;
    g.scan=p[end].r1==CC_NE;
    g.stride=0; g.exit=n; g.ptr=0;
    if (g.scan) {
        // Zero-trip check followed by a down-counter loop with compare and break.
        const IrOp& dec=p[end-1]; const IrOp& inc=p[end-2];
        if (p[h-1].r1!=CC_E || (dec.op!=IR_SUB_RI64 && dec.op!=IR_SUB_RI32) || dec.imm!=1 ||
            inc.op!=IR_ADD_RI64 || !inc.imm || inc.imm>4096 || inc.r1==dec.r1 ||
            p[end-3].op!=IR_JCC || p[end-3].imm<=end || end-h<4) return false;
        g.iv=dec.r1; g.wide=dec.op==IR_SUB_RI64; g.limit=g.iv;
        g.ptr=inc.r1; g.stride=inc.imm; g.exit=p[end-3].imm;
        g.body=end-2-h;
        if (g.body>4 || !zero_cc(p[end-3].r1)) return false;
    } else {
        const IrOp& cmp=p[end-1]; const IrOp& inc=p[end-2];
        if (h<3 || p[end].r1!=CC_B || (cmp.op!=IR_CMP_RR32 && cmp.op!=IR_CMP_RR64) ||
            cmp.r1==cmp.r2) return false;
        // Constant propagation can rewrite (0 >= limit) into a zero
        // test. TEST clears CF, so JE and JBE have the same meaning.
        const IrOp& guard=p[h-2];
        bool direct=p[h-1].r1==CC_AE && guard.op==cmp.op && guard.r1==cmp.r1 && guard.r2==cmp.r2;
        bool zero=(p[h-1].r1==CC_E || p[h-1].r1==CC_BE) &&
            guard.op==(cmp.op==IR_CMP_RR32 ? IR_TEST_RR32 : IR_TEST_RR64) &&
            guard.r1==cmp.r2 && guard.r2==cmp.r2;
        if ((!direct && !zero) ||
            inc.op!=(cmp.op==IR_CMP_RR32 ? IR_ADD_RI32 : IR_ADD_RI64) ||
            inc.r1!=cmp.r1 || inc.imm!=1 || !imm(p[h-3].op) || p[h-3].imm ||
            p[h-3].r1!=cmp.r1 || p[h-2].flags || p[h-1].flags) return false;
        g.iv=cmp.r1; g.limit=cmp.r2; g.wide=cmp.op==IR_CMP_RR64; g.body=end-2-h;
    }
    Mask induction=gp(g.iv)|gp(g.limit)|(g.scan?gp(g.ptr):0);
    if (induction&stack) return false;
    // Only enter through the original guard. Preserve live flags at every
    // join by refusing candidates whose exits consume the induction flags.
    uint32_t occupied=0;
    for (unsigned i=h; i<=end; ++i) {
        if (i!=h && p[i].flags) return false;
        occupied|=busy[i];
    }
    if ((busy[end]>>16) || (g.scan && (busy[end-3]>>16))) return false;
    unsigned memory=0;
    bool defined_flags=false;
    for (unsigned i=h; i<h+g.body; ++i) {
        const IrOp& o=p[i]; Effect e=effect(o);
        if ((e.def&induction) || ((e.use&flags) && !defined_flags)) return false;
        if (e.def&flags) defined_flags=true;
        if (g.scan && i==end-3) continue;
        if (o.op==IR_XMEM) {
            if ((uint8_t)o.aux>=XM_CMPI8) return false; // packed immediate, not a signed displacement
            if (g.scan) {
                if (o.r2!=g.ptr || index_tag(o) || (gp(o.r1)&induction)) return false;
            } else if (index_tag(o)!=g.iv+1u || o.r2==g.iv || o.r1==g.iv) return false;
            if (!signed32(o.imm+3ull*(g.scan ? g.stride : 1u<<((o.aux>>13)&3)))) return false;
            ++memory;
        } else if (g.scan && load(o.op) && o.r2==g.ptr && signed32(o.imm+3ull*g.stride)) {
            ++memory;
        } else if (!rr(o.op) && !ri(o.op) && !copy(o.op) && !ext(o.op)) return false;
        else if (e.use&induction) return false;
    }
    if (!memory) return false;
    Mask free_regs=caller&~occupied&~induction;
    if (!free_regs) return false;
    g.tmp=__ffsll(free_regs)-1;
    return true;
}

__device__ unsigned unroll(Function& f, IrOp* dst, unsigned n) {
    unsigned lane=lane_id();
    if (__any_sync(warp,f.has_asm) || f.n<n+12) return n;
    unsigned best=n;
    for (unsigned i=lane; i<n; i+=32) {
        Group g;
        if (group_loop(dst,f.ws->busy,n,i,g)) best=min(best,i);
    }
    for (int s=16;s;s>>=1) best=min(best,__shfl_xor_sync(warp,best,s));
    if (best==n) return n;
    Group g;
    if (!group_loop(dst,f.ws->busy,n,best,g)) return n;
    constexpr unsigned factor=4;
    unsigned h=g.head, body=h+3, latch=body+factor*g.body;
    unsigned scalar=latch+(g.scan?6:5), growth=scalar-h;
    unsigned fixups=n+growth, total=fixups+(g.scan ? 3*(factor-1) : 0);
    if (total>f.n) return n;
    // Reuse the original private image; no second arena and no overlapping
    // writes. The original backedge stays within the scalar remainder loop.
    for (unsigned i=lane;i<n;i+=32) f.p[i]=dst[i];
    __syncwarp();
    for (unsigned i=lane;i<n;i+=32) {
        IrOp o=f.p[i];
        if (branch(o.op) && o.imm>=h) o.imm+=growth;
        dst[i<h?i:i+growth]=o;
    }
    for (unsigned k=lane; k<factor*g.body; k+=32) {
        unsigned rep=k/g.body;
        IrOp o=f.p[h+k%g.body];
        o.flags=k==0;
        if (o.op==IR_JCC) o.imm=rep ? fixups+3*(rep-1) : g.exit+growth;
        else if (o.op==IR_XMEM || load(o.op)) o.imm+=rep*(g.scan ? g.stride : 1u<<((o.aux>>13)&3));
        dst[body+k]=o;
    }
    uint8_t mov=g.wide ? IR_MOV_RR64 : IR_MOV_RR32;
    uint8_t sub=g.wide ? IR_SUB_RI64 : IR_SUB_RI32;
    if (!lane) {
        dst[h]={mov,g.tmp,g.limit,0,0,0};
        dst[h+1]={(uint8_t)(g.wide ? IR_AND_RI64 : IR_AND_RI32),g.tmp,0,0,0,(uint64_t)-factor};
        dst[h+2]={IR_JCC,CC_E,0,0,0,scalar};
        if (g.scan) dst[latch++]={IR_ADD_RI64,g.ptr,0,0,0,g.stride*factor};
        uint8_t update=g.scan ? sub : (g.wide ? IR_ADD_RI64 : IR_ADD_RI32);
        dst[latch++]={update,g.iv,0,0,0,factor};
        dst[latch++]={sub,g.tmp,0,0,0,factor};
        dst[latch++]={IR_JCC,CC_NE,0,0,0,body};
        if (g.scan) dst[latch++]={(uint8_t)(g.wide?IR_TEST_RR64:IR_TEST_RR32),g.iv,g.iv,0,0,0};
        else dst[latch++]=f.p[g.end-1];
        dst[latch]={IR_JCC,CC_E,0,0,0,g.end+1+growth};
    }
    if (g.scan && lane>0 && lane<factor) {
        unsigned target=fixups+3*(lane-1);
        dst[target]={IR_ADD_RI64,g.ptr,0,1,0,g.stride*lane};
        dst[target+1]={sub,g.iv,0,0,0,lane};
        dst[target+2]={IR_JMP,0,0,0,0,g.exit+growth};
    }
    __syncwarp();
    return total;
}

// Reuse the unused tail of a worker's own image. Only publish variants
// smaller than the generic function; the entire result fits its original
// IR footprint, with an unconditional fallback on a guard miss.
__device__ __noinline__ void prepend_version(IrOp* dst, IrFuncMeta& fm, IrOp* version,
                                            const IrFuncMeta& vm, Tuple key, unsigned frame) {
    unsigned lane=lane_id(), prefix=0;
    for (unsigned a=0; a<mode_args; ++a) if ((key>>(4*a))&15) prefix+=2+(a>=6);
    unsigned add=prefix+vm.ir_len;
    for (unsigned t=0; t<fm.ir_len; t+=32) {
        unsigned i=fm.ir_len-1-t-lane;
        IrOp o{};
        if (i<fm.ir_len) o=dst[i];
        __syncwarp();
        if (i<fm.ir_len) {
            if (branch(o.op)) o.imm+=add;
            if (o.op==IR_PROLOGUE_SUB_RSP) o.imm=frame+48;
            if (!i) o.flags|=1;
            dst[add+i]=o;
        }
        __syncwarp();
    }
    for (unsigned i=lane; i<vm.ir_len; i+=32) {
        IrOp o=version[i];
        if (branch(o.op)) o.imm+=prefix;
        if (o.op==IR_PROLOGUE_SUB_RSP) o.imm=frame+48;
        dst[prefix+i]=o;
    }
    if (!lane) {
        unsigned i=0;
        const uint8_t regs[]={RDI,RSI,RDX,RCX,R8,R9};
        for (unsigned a=0; a<mode_args; ++a) {
            unsigned code=(key>>(4*a))&15;
            if (!code) continue;
            if (a>=6) dst[i++]={IR_MOV_RM32,R11,RSP,0,0,8+8*(a-6)};
            uint8_t reg=a>=6 ? R11 : regs[a];
            dst[i++]={IR_CMP_RI32,reg,0,0,0,code-1};
            dst[i++]={IR_JCC,CC_NE,0,0,0,add};
        }
    }
    __syncwarp();
    fm.used_callee_mask|=vm.used_callee_mask;
    if (fm.callee_save_base) fm.callee_save_base=-(int32_t)(frame+8);
    fm.ir_len+=add;
}

// Put a dense dispatcher next to its selector instead of jumping over
// the full switch body on every iteration. Rotate only a closed interval;
// all other predecessors (including case fallthroughs) keep their targets.
__device__ __noinline__ unsigned layout_switch(Function& f, IrOp* p, unsigned n) {
    if (f.has_asm || n<14) return 0;
    unsigned lane=lane_id(), jump=n;
    auto compare=[&](unsigned i) {
        return i+(p[i].op==IR_MOV_RR32 && p[i].r1==RAX && p[i].r2==RAX);
    };
    for (unsigned i=lane; i<n; i+=32) {
        if (!i || p[i].op!=IR_JMP || p[i].imm<i+3 || p[i].imm+2>=n) continue;
        unsigned start=p[i].imm, t=compare(start);
        if (t+2>=n || (p[t].op!=IR_CMP_RI32 && p[t].op!=IR_CMP_RI64) || p[t].r1!=RAX || p[t].imm>512 ||
            p[t+1].op!=IR_JCC || p[t+1].r1!=CC_A || p[t+2].op!=IR_CASE || p[t+2].aux ||
            t+2+p[t].imm>=n || !p[t+2+p[t].imm].r1 || p[t+2+p[t].imm].op!=IR_CASE ||
            !(p[start-1].op==IR_JMP || p[start-1].op==IR_RET || (p[start-1].op==IR_CASE && p[start-1].r1))) continue;
        jump=i; break;
    }
    for (int d=16; d; d/=2) jump=min(jump,__shfl_xor_sync(warp,jump,d));
    if (jump==n) return 0;
    unsigned start=p[jump].imm, test=compare(start), end=test+3+p[test].imm;
    // A proven mask can bound the table itself. Pad holes with the default
    // edge only when dispatch clobbers are dead on that edge too.
    unsigned extra=0, skip=0, miss=p[test+1].imm;
    IrOp key=p[jump-1];
    uint64_t bound=key.op==IR_AND_RI32 || key.op==IR_AND_RI64 ? key.imm :
                   key.op==IR_MOVZX_RM8 || key.op==IR_MOVZX_RR8 ? 255ull : UINT64_MAX;
    if (!p[jump].flags && key.r1==RAX && bound<=p[test].imm+96 && bound>=p[test].imm &&
        n+(unsigned)(bound-p[test].imm)<=f.n &&
        !(f.ws->propagate_mask[miss]&(gp(RAX)|gp(RCX)|flags))) {
        bool other=false;
        for (unsigned i=lane; i<n; i+=32)
            other|=i!=jump && branch(p[i].op) && p[i].imm>=start && p[i].imm<end;
        if (!__any_sync(warp,other)) { skip=test-start+2; extra=bound-p[test].imm; }
    }
    unsigned size=end-start+extra-skip;
    auto mapped=[&](unsigned i) {
        if (i<=jump) return i;
        if (i<start) return i-1+size;
        if (i<end) return jump+i-start-skip;
        return i-1+extra-skip;
    };
    for (unsigned i=lane; i<n; i+=32) {
        if (i==jump || (i>=start && i<start+skip)) continue;
        IrOp op=p[i];
        if (branch(op.op)) op.imm=mapped(op.imm);
        if (extra && i==end-1) op.r1=0;
        f.p[mapped(i)]=op;
    }
    for (unsigned i=lane; i<extra; i+=32)
        f.p[jump+size-extra+i]={IR_CASE,(uint8_t)(i+1==extra),0,0,end-test-2+i,mapped(miss)};
    __syncwarp();
    unsigned result=n-1+extra-skip;
    for (unsigned i=lane; i<result; i+=32) p[i]=f.p[i];
    __syncwarp();
    return result;
}

// Several consecutive guarded pointer updates can use displacements from
// the original bases. Keep every load on its original control path: even a
// one-byte speculative read across a mismatch could fault. Restore the two
// running addresses on the cold edges; the last iteration updates them once.
__device__ __noinline__ unsigned group_updates(Function& f, IrOp* p, unsigned n) {
    if (f.has_asm || f.n>=16384 || n<15) return n;
    unsigned lane=lane_id(), best=0;
    for (unsigned pos=lane; pos+15<=n; pos+=32) {
        const IrOp& a=p[pos]; const IrOp& x=p[pos+1];
        const IrOp& b=p[pos+2]; const IrOp& y=p[pos+3]; const IrOp& out=p[pos+4];
        if (a.op!=IR_ADD_RI64 || b.op!=a.op || a.r1==b.r1 || !a.imm || !b.imm ||
            a.imm>4096 || b.imm>4096 || x.r2!=a.r1 || y.r2!=b.r1 || x.r1!=y.r1 ||
            x.r1==a.r1 || x.r1==b.r1 || ((gp(a.r1)|gp(b.r1)|gp(x.r1))&stack) ||
            !load(x.op) || x.imm || y.imm || y.op!=IR_XMEM || index_tag(y) ||
            !((x.op==IR_MOVZX_RM8 && y.aux==XM_CMP8) || (x.op==IR_MOVZX_RM16 && y.aux==XM_CMP16) ||
              (x.op==IR_MOV_RM32 && y.aux==IR_CMP_RR32) || (x.op==IR_MOV_RM64 && y.aux==IR_CMP_RR64)) ||
            out.op!=IR_JCC || !zero_cc(out.r1)) continue;
        unsigned count=0;
        while (count<16 && pos+5*(count+1)<=n && n+count<=f.n) {
            unsigned i=pos+count*5;
            bool match=!(f.ws->busy[i+4]>>16);
            for (unsigned j=0; j<5; ++j) {
                IrOp v=p[i+j], u=p[pos+j];
                if ((v.flags && (count||j)) || v.op!=u.op || v.r1!=u.r1 || v.r2!=u.r2 ||
                    v.imm!=u.imm || v.aux!=u.aux) match=false;
            }
            if (!match) break;
            ++count;
        }
        if (count>=3) best=max(best,(count<<16)|(65535-pos));
    }
    for (int d=16; d; d/=2) best=max(best,__shfl_xor_sync(warp,best,d));
    if (!best) return n;
    unsigned pos=65535-(best&65535), count=best>>16, removed=2*(count-1);
    unsigned limit=pos+5*count, tail=n-removed;
    IrOp a=p[pos], x=p[pos+1], b=p[pos+2], y=p[pos+3], out=p[pos+4];
    __syncwarp();
    // The region has no interior targets, so all external edges use one
    // monotonic boundary adjustment, including case-table entries.
    for (unsigned i=lane; i<n; i+=32)
        if (branch(p[i].op) && p[i].imm>=limit) p[i].imm-=removed;
    if (out.imm>=limit) out.imm-=removed;
    __syncwarp();
    for (unsigned t=limit; t<n; t+=32) {
        unsigned i=t+lane;
        IrOp o{};
        if (i<n) o=p[i];
        __syncwarp();
        if (i<n) p[i-removed]=o;
        __syncwarp();
    }
    if (lane<count) {
        unsigned j=pos+3*lane, cold=tail+3*lane;
        a.imm*=lane+1; b.imm*=lane+1;
        if (lane+1==count) {
            a.flags=0;
            p[j++]=a; p[j++]=b;
        } else {
            x.flags=!lane && a.flags; x.imm=a.imm; y.imm=b.imm;
            a.flags=1;
            p[cold]=a; p[cold+1]=b; p[cold+2]={IR_JMP,0,0,0,0,out.imm};
            out.imm=cold;
        }
        p[j]=x; p[j+1]=y; p[j+2]=out;
    }
    __syncwarp();
    return n+count-1;
}

// Recognize a complete group of byte loads feeding two prefix sums. For
// x += byte[i], y += x, a vector contributes sum(bytes) to x and
// 16*old_x + dot(bytes, 16..1) to y. Split the weights into (8..1)
// for both halves and 8*sum(low). The dot product is at most 34680.
__device__ bool byte_prefix(const IrOp* p, const uint32_t* busy, unsigned h,
                            uint8_t& x, uint8_t& y, uint8_t& tmp) {
    const IrOp& first=p[h];
    if (first.op!=IR_MOVZX_RM8 || !signed32(first.imm) || !signed32(first.imm+15) || (busy[h+47]>>16)) return false;
    uint8_t a=0,b=0;
    Mask written=0;
    for (unsigned t=0;t<16;++t) {
        unsigned i=h+3*t;
        const IrOp& v=p[i]; const IrOp& add=p[i+1]; const IrOp& sum=p[i+2];
        if ((t && v.flags) || add.flags || sum.flags || v.op!=first.op || v.r2!=first.r2 ||
            v.imm!=first.imm+t || add.op!=IR_ADD_RR64 || add.r1!=v.r1 ||
            sum.op!=IR_XMEM || (uint8_t)sum.aux!=IR_LEA || (sum.aux>>13) || !index_tag(sum) || sum.imm)
            return false;
        uint8_t idx=index_tag(sum)-1;
        if (idx!=v.r1 && sum.r2!=v.r1) return false;
        uint8_t second=idx==v.r1 ? sum.r2 : idx;
        if (!t) { x=a=add.r2; y=b=second; }
        if (a==b || add.r2!=a || second!=b || v.r1==a || v.r1==b || v.r1==sum.r1) return false;
        a=v.r1; b=sum.r1;
        written|=gp(a)|gp(b);
    }
    Mask scratch=written&~(gp(x)|gp(y));
    if (a!=x || b!=y || !scratch || (written&(stack|gp(first.r2))) || (gp(first.r2)&stack) ||
        (scratch&busy[h+48])) return false;
    tmp=__ffsll(scratch)-1;
    return true;
}

__device__ __noinline__ bool pack_prefixes(Function& f, IrOp* p, unsigned n) {
    unsigned lane=lane_id(), start=0;
    while (start+48<n) {
        unsigned h=n;
        uint8_t x=0,y=0,t=0;
        for (unsigned i=start+lane;i+48<n;i+=32) {
            if (byte_prefix(p,f.ws->busy,i,x,y,t)) { h=i; break; }
        }
        for (int d=16;d;d/=2) h=min(h,__shfl_xor_sync(warp,h,d));
        if (h==n) break;
        if (lane==((h-start)&31)) {
            unsigned j=h;
            auto emit=[&](uint8_t k,uint8_t a,uint8_t b,uint64_t v=0) {
                p[j++]={k,a,b,0,0,v};
            };
            auto accumulate=[&](uint8_t index) {
                p[j++]={IR_XMEM,y,y,0,IR_LEA|((index+1u)<<8)|(3u<<13),0};
            };
            p[h].op=IR_MOVDQU_XM; p[h].r1=XMM0; ++j;
            emit(IR_PXOR_XX,XMM1,XMM1);
            emit(IR_PSHUFD,XMM2,XMM0,0xe4);
            emit(IR_PSADBW,XMM2,XMM1);
            emit(IR_PSHUFD,XMM3,XMM0,0xe4);
            emit(IR_PUNPCKLBW,XMM0,XMM1);
            emit(IR_PUNPCKHBW,XMM3,XMM1);
            emit(IR_PADDW,XMM0,XMM3);
            emit(IR_MOV_RI64,t,0,0x0102030405060708ull);
            emit(IR_MOVQ_XR,XMM3,t);
            emit(IR_PUNPCKLBW,XMM3,XMM1);
            emit(IR_PMADDWD,XMM0,XMM3);
            emit(IR_MOVD_RX,t,XMM2);
            accumulate(x); accumulate(x); accumulate(t);
            emit(IR_PSHUFD,XMM3,XMM2,0x4e);
            emit(IR_PADDQ,XMM2,XMM3);
            emit(IR_MOVD_RX,t,XMM2);
            emit(IR_ADD_RR64,x,t);
            emit(IR_PSHUFD,XMM1,XMM0,0x4e);
            emit(IR_PADDD,XMM0,XMM1);
            emit(IR_PSHUFD,XMM1,XMM0,0xb1);
            emit(IR_PADDD,XMM0,XMM1);
            emit(IR_MOVD_RX,t,XMM0);
            emit(IR_ADD_RR64,y,t);
            while (j<h+48) p[j++].op=IR_NOP;
        }
        __syncwarp();
        start=h+48;
    }
    return start!=0;
}

// Reverse counted update: *--ptr = max(0, *ptr - delta), with a
// zero-extended word and an unsigned dword subtraction. Keep at least one
// scalar iteration: its register and flag outputs remain exactly as before.
__device__ inline bool saturating_loop(const IrOp* p) {
    const IrOp& step=p[0]; const IrOp& rd=p[1]; const IrOp& z=p[2];
    const IrOp& sub=p[3]; const IrOp& sel=p[4]; const IrOp& wr=p[5];
    const IrOp& count=p[6];
    if (step.op!=IR_ADD_RI64 || (int32_t)step.imm!=-2 || rd.op!=IR_MOVZX_RM16 || rd.imm ||
        rd.r2!=step.r1 || !imm(z.op) || z.imm || sub.op!=IR_SUB_RR32 || sub.r1!=rd.r1 ||
        (sel.op!=IR_CMOV64 && sel.op!=IR_CMOV32) || sel.aux!=CC_B || sel.r1!=rd.r1 || sel.r2!=z.r1 ||
        wr.op!=IR_MOV_MR16 || wr.r1!=step.r1 || wr.r2!=rd.r1 || wr.imm ||
        count.op!=IR_ADD_RI32 || (int32_t)count.imm!=-1 || p[7].op!=IR_JCC || p[7].r1!=CC_NE)
        return false;
    for (unsigned k=1;k<8;++k) if (p[k].flags) return false;
    Mask regs=gp(step.r1)|gp(rd.r1)|gp(z.r1)|gp(sub.r2)|gp(count.r1);
    return !(regs&stack) && __popcll(regs)==5;
}

__device__ __noinline__ bool pack_words(Function& f, IrOp* p, unsigned n) {
    constexpr unsigned growth=14;
    if (n<8 || n+growth>f.n) return false;
    unsigned lane=lane_id(), extra=0;
    uint16_t* offsets=f.ws->block;
    for (unsigned base=0;base<n;base+=32) {
        unsigned i=base+lane;
        bool found=i+8<=n && p[i+7].imm==i && saturating_loop(p+i);
        unsigned starts=__ballot_sync(warp,found);
        if (i<n) offsets[i]=extra+growth*__popc(starts&((1u<<lane)-1));
        extra+=growth*__popc(starts);
        if (n+extra>f.n) return false;
    }
    if (!extra) return false;
    __syncwarp();
    for (unsigned i=lane;i<n;i+=32) {
        unsigned dst=i+offsets[i];
        IrOp o=p[i];
        if (i+1<n && offsets[i]!=offsets[i+1]) {
            uint8_t ptr=o.r1, delta=p[i+3].r2, count=p[i+6].r1;
            unsigned scalar=dst+growth, body=dst+7;
            IrOp* q=f.p+dst;
            q[0]={IR_CMP_RI32,count,0,o.flags,0,8};
            q[1]={IR_JCC,CC_BE,0,0,0,scalar};
            // A larger delta cannot be broadcast by truncating to 16 bits.
            q[2]={IR_CMP_RI32,delta,0,0,0,65535};
            q[3]={IR_JCC,CC_A,0,0,0,scalar};
            q[4]={IR_MOVD_XR,XMM0,delta,0,0,0};
            q[5]={IR_PSHUFLW,XMM0,XMM0,0,0,0};
            q[6]={IR_PSHUFD,XMM0,XMM0,0,0,0};
            q[7]={IR_MOVDQU_XM,XMM1,ptr,1,0,(uint64_t)-16};
            q[8]={IR_PSUBUSW,XMM1,XMM0,0,0,0};
            q[9]={IR_MOVDQU_MX,ptr,XMM1,0,0,(uint64_t)-16};
            q[10]={IR_SUB_RI64,ptr,0,0,0,16};
            q[11]={IR_SUB_RI32,count,0,0,0,8};
            q[12]={IR_CMP_RI32,count,0,0,0,8};
            q[13]={IR_JCC,CC_A,0,0,0,body};
            dst=scalar;
        }
        if (branch(o.op)) {
            unsigned t=o.imm;
            o.imm=t+offsets[t];
            if (t+7==i && offsets[t]!=offsets[t+1]) o.imm+=growth;
        }
        f.p[dst]=o;
    }
    __syncwarp();
    for (unsigned i=lane;i<n+extra;i+=32) p[i]=f.p[i];
    __syncwarp();
    return true;
}

// Interleaved qword copies can carry a dependence inside the next pair.
// Version the loop on the unsigned pointer distance, once at entry. A
// forward overlap below 16 bytes retains the exact scalar load/store order.
__device__ unsigned copy_group(const IrOp* p, unsigned n, unsigned h, const unsigned* busy) {
    if (h+8>=n || !p[h].flags || p[h].op!=IR_MOV_RM64 || p[h].imm) return 0;
    uint8_t src=p[h].r2, dst=p[h+1].r1, tmp=p[h].r1;
    if (src==dst || src==tmp || dst==tmp || ((gp(src)|gp(dst)|gp(tmp))&stack)) return 0;
    unsigned i=h;
    while (i+1<n && i-h<16 && p[i].op==IR_MOV_RM64 && p[i].r1==tmp && p[i].r2==src &&
           p[i+1].op==IR_MOV_MR64 && p[i+1].r1==dst && p[i+1].r2==tmp &&
           p[i].imm==4*(i-h) && p[i+1].imm==p[i].imm) i+=2;
    unsigned span=i-h;
    if (!span || span%4 || i+4>=n) return 0;
    for (unsigned j=h+1;j<=i+3;++j) if (p[j].flags) return 0;
    if (p[i].op!=IR_ADD_RI64 || p[i+1].op!=IR_ADD_RI64 || p[i].imm!=4*span || p[i+1].imm!=4*span ||
        (gp(p[i].r1)|gp(p[i+1].r1))!=(gp(src)|gp(dst)) || p[i+2].op!=IR_CMP_RR64 ||
        p[i+2].r1==tmp || p[i+2].r2==tmp || p[i+3].op!=IR_JCC || p[i+3].imm!=h ||
        (busy[i+3]&gp(tmp))) return 0;
    return span;
}

__device__ __noinline__ unsigned pack_copies(Function& f, IrOp* p, unsigned n) {
    unsigned lane=lane_id(), extra=0;
    uint16_t* offsets=f.ws->block;
    for (unsigned base=0;base<n;base+=32) {
        unsigned i=base+lane;
        unsigned span=i<n ? copy_group(p,n,i,f.ws->busy) : 0;
        unsigned size=span ? 9+span/2 : 0, sum=size;
        for (int d=1;d<=16;d*=2) {
            unsigned left=__shfl_up_sync(warp,sum,d);
            if (lane>=d) sum+=left;
        }
        if (i<n) offsets[i]=extra+sum-size;
        extra+=__shfl_sync(warp,sum,31);
        if (n+extra>f.n) return 0;
    }
    if (!extra) return 0;
    __syncwarp();
    for (unsigned i=lane;i<n;i+=32) {
        unsigned pos=i+offsets[i];
        IrOp op=p[i];
        if (i+1<n && offsets[i+1]!=offsets[i]) {
            unsigned size=offsets[i+1]-offsets[i], span=(size-9)*2;
            uint8_t tmp=op.r1, src=op.r2, dst=p[i+1].r1;
            IrOp* q=f.p+pos;
            q[0]={IR_MOV_RR64,tmp,dst,1,0,0};
            q[1]={IR_SUB_RR64,tmp,src,0,0,0};
            q[2]={IR_CMP_RI64,tmp,0,0,0,16};
            q[3]={IR_JCC,CC_B,0,0,0,pos+size};
            for (unsigned j=0;j<span/2;j+=2) {
                q[4+j]={IR_MOVDQU_XM,XMM0,src,(uint8_t)(!j),0,8*j};
                q[5+j]={IR_MOVDQU_MX,dst,XMM0,0,0,8*j};
            }
            for (unsigned j=0;j<4;++j) q[size-5+j]=p[i+span+j];
            q[size-2].imm=pos+4;
            q[size-1]={IR_JMP,0,0,0,0,pos+size+span+4};
            pos+=size;
        }
        if (branch(op.op)) {
            unsigned t=op.imm;
            // The scalar latch must bypass the distance check on re-entry.
            op.imm=t+offsets[t];
            if (op.op==IR_JCC && t<i && offsets[t+1]!=offsets[t] &&
                i-t==2u*(offsets[t+1]-offsets[t]-9)+3) op.imm+=offsets[t+1]-offsets[t];
        }
        f.p[pos]=op;
    }
    __syncwarp();
    for (unsigned i=lane;i<n+extra;i+=32) p[i]=f.p[i];
    __syncwarp();
    return extra;
}

// XMM temporaries are private to each selected region. Do not introduce
// vector state in a kernel, or combine possibly qualified memory accesses.
__device__ bool pack_integer(Function& f, IrOp* p, unsigned& n) {
    if (n<8 || f.has_asm || f.has_fp) return false;
    bool scalar=false;
    for (unsigned i=lane_id();i<n;i+=32)
        scalar|=p[i].op>=IR_MOVSD_RR && p[i].op<=IR_CVTTSS2SI64;
    if (__any_sync(warp,scalar)) return false;
    bool sums=pack_prefixes(f,p,n);
    unsigned added=pack_copies(f,p,n);
    if (added) { n+=added; return true; }
    if (pack_words(f,p,n)) {
        n+=f.ws->block[n-1];
        return true;
    }
    return sums;
}


__device__ __noinline__ bool compile_image(Function& f, IrFuncMeta& fm, const TuEnv& env,
                                          const IrOp* input, IrOp* output, Tuple modes) {
    unsigned lane=lane_id();
    Mask spills=0;
    WarpState* ws=f.ws;
    uint16_t return_regs=f.return_regs;
    unsigned fp_result=f.fp_result;
    bool narrow_result=f.narrow_result;
    IrOp* code=f.p;
    Mask* live=f.live;
    // Retain successful virtual homes when a spill changes the interference
    // graph: retry with the union rather than dropping directly to four.
    for (unsigned attempt=0; attempt<6; ++attempt) {
        f=Function{code,live,fm.ir_len};
        f.return_regs=return_regs;
        f.fp_result=fp_result;
        f.narrow_result=narrow_result;
        f.ws=ws;
        f.original=input;
        f.max_slots=attempt<4 ? stack_base-first_var : attempt==4 ? 4 : 0;
        f.spills=attempt<4 ? spills : 0;
        for (unsigned i=lane; i<fm.ir_len; i+=32) code[i]=input[i];
        __syncwarp();
        if (!optimize(f,fm,env,modes)) {
            if (!f.spills) return false;
            if (attempt<3 && !(f.spills&~spills&((1ull<<stack_base)-1))) attempt=3;
            spills=f.spills;
            __syncwarp();
            continue;
        }
        fm.ir_len=publish(f,output);
        __syncwarp();
        unsigned dispatch=layout_switch(f,output,fm.ir_len);
        if (dispatch) fm.ir_len=dispatch;
        else if (f.n<16384 && !(env.plain_memory && !(env.compile_flags&CF_KERNEL_MODEL) &&
                                  (vector_loops(f,output,fm.ir_len) || pack_integer(f,output,fm.ir_len)))) {
            unsigned grouped=group_updates(f,output,fm.ir_len);
            fm.ir_len=grouped!=fm.ir_len ? grouped : unroll(f,output,fm.ir_len);
        }
        __syncwarp();
        return true;
    }
    return false;
}

// In a fixed frame with no escaping stack address or stack arguments,
// the callee can return directly to our caller. Copy the exact epilogue
// before the transfer, retaining its old entry for any non-tail returns.
__device__ __noinline__ unsigned tail_calls(const IrOp* body, IrOp* dst, unsigned n, unsigned exit,
                                         unsigned suffix, unsigned capacity, unsigned* map,
                                         const TuEnv& env) {
    unsigned lane=lane_id();
    auto eligible=[&](unsigned i) {
        if (body[i].op!=IR_CALL_SYM || i+1>=n) return false;
        const IrOp& next=body[i+1];
        if (i+1!=exit && !(next.op==IR_JMP && next.imm==exit)) return false;
        const SymRec& sym=env.syms[body[i].imm];
        if (sym.no_inline || sym.type_id>=env.num_types) return false;
        const TypeRec& ft=env.types[sym.type_id];
        if (ft.kind!=TY_FUNC || ft.is_variadic || ft.base>=env.num_types || ft.members_count>6 || ty_is_agg(env.types[ft.base])) return false;
        for (unsigned a=0;a<ft.members_count;++a) {
            const TypeRec& t=env.types[env.params[ft.members_start+a].type_id];
            if ((!ty_is_int(t) && t.kind!=TY_PTR) || t.size>8) return false;
        }
        return true;
    };
    bool found=false, shared=false, other=false;
    for (unsigned i=lane;i<n;i+=32) {
        bool tail=eligible(i);
        found|=tail;
        shared|=branch(body[i].op) && body[i].imm>=exit && body[i].imm<=exit+suffix;
        other|=(!tail && body[i].op==IR_CALL_SYM) || body[i].op==IR_CALL_R64;
    }
    if (!__any_sync(warp,found)) return 0;
    shared=__any_sync(warp,shared);
    other=__any_sync(warp,other);
    // A frameless forwarding thunk needs neither the alignment adjustment
    // nor the shared RET. The only stack references are the two adjustments.
    if (!other && !shared && suffix==1 && body[0].op==IR_SUB_RI64 && body[0].r1==RSP &&
        body[0].imm==8 && exit+2==n && eligible(exit-1)) {
        bool use=false;
        for (unsigned i=lane+1;i<exit;i+=32)
            use|=body[i].op!=IR_CALL_SYM && ((effect(body[i]).use|effect(body[i]).def)&gp(RSP));
        if (!__any_sync(warp,use)) {
            for (unsigned i=lane+1;i<exit;i+=32) {
                IrOp o=body[i];
                if (branch(o.op)) --o.imm;
                if (o.op==IR_CALL_SYM) o.r1=1;
                dst[i-1]=o;
            }
            __syncwarp();
            return exit-1;
        }
    }
    unsigned stop=!shared && exit+suffix+1==n && eligible(exit-1) ? exit : n;
    unsigned extra=0;
    for (unsigned base=0;base<stop;base+=32) {
        unsigned i=base+lane;
        unsigned tails=__ballot_sync(warp,i<stop && eligible(i));
        if (i<stop) map[i]=i+extra+suffix*__popc(tails&((1u<<lane)-1));
        extra+=suffix*__popc(tails);
    }
    if (stop+extra>capacity || extra>min(24u,8u+n/6)) return 0;
    __syncwarp();
    for (unsigned i=lane;i<stop;i+=32) {
        unsigned to=map[i];
        IrOp o=body[i];
        if (branch(o.op)) o.imm=map[o.imm];
        if (eligible(i)) {
            for (unsigned s=0;s<suffix;++s) dst[to++]=body[exit+s];
            o.r1=1;
        }
        dst[to]=o;
    }
    __syncwarp();
    return stop+extra;
}

// A fixed SysV frame does not need a frame pointer for addressing. Use
// contiguous pushes for the saved registers, preserving 16-byte alignment
// at calls and the original alignment of every local. Only user-space
// leaves with no RSP observations may use the 128-byte red zone.
__device__ __noinline__ void compact_frame(IrOp* p, IrOp* tmp, IrFuncMeta& fm, unsigned capacity,
                                          unsigned* depth, int home, const TuEnv& env) {
    unsigned n=fm.ir_len, lane=lane_id();
    if (n<5 || p[2].op!=IR_PROLOGUE_SUB_RSP) return;
    unsigned exit=n, saved=__popc(fm.used_callee_mask);
    bool unsafe=false, calls=false, adjusted=false, exposed=false;
    for (unsigned i=lane+3;i<n;i+=32) {
        const IrOp& o=p[i];
        depth[i]=0;
        if (o.op==IR_LEAVE) { exit=i; continue; }
        if (o.op==IR_RET) { unsafe|=p[i-1].op!=IR_LEAVE; continue; }
        if (o.op==IR_CALL_SYM || o.op==IR_CALL_R64) {
            calls=true; unsafe|=o.op==IR_CALL_R64 && (gp(o.r1)&stack); continue;
        }
        if (o.op==IR_INLINE_ASM || o.op==IR_ASM_BARRIER) { unsafe=true; continue; }
        Effect e=effect(o);
        unsafe|=(e.def&gp(RBP))!=0;
        if ((e.use|e.def)&gp(RSP)) {
            adjusted=true;
            if (o.op==IR_PUSH && !(gp(o.r1)&stack)) depth[i]=8;
            else if (o.op==IR_POP && !(gp(o.r1)&stack)) depth[i]=0u-8;
            else if (o.r1==RSP && o.imm<=1048576 && !(o.imm&7) &&
                     (o.op==IR_ADD_RI64 || o.op==IR_SUB_RI64 || (o.op==IR_LEA && o.r2==RSP)))
                depth[i]=o.op==IR_SUB_RI64 ? (unsigned)o.imm : 0u-(unsigned)o.imm;
            else if (!(store(o.op) && o.r1==RSP && !(gp(o.r2)&stack))) unsafe=true;
        }
        if (!(e.use&gp(RBP))) continue;
        exposed|=o.op==IR_LEA || (o.op==IR_XMEM && (uint8_t)o.aux==IR_LEA);
        // A broadcast may now need the memory representation of a GP home.
        if (o.op==IR_SIMD_MEM && (int32_t)o.imm==home) home=0;
        bool write=store(o.op) || sse_store(o.op);
        bool read=load(o.op) || sse_load(o.op) || o.op==IR_LEA || o.op==IR_XMEM ||
                  (o.op==IR_SIMD_MEM && !(o.aux>>16));
        unsafe|=write ? (o.r1!=RBP || (store(o.op) && o.r2==RBP)) :
                (!read || o.r2!=RBP || (o.op==IR_XMEM && (index_tag(o)==RBP+1 || o.r1==RBP)));
    }
    if (__any_sync(warp,unsafe)) return;
    for (int d=16;d;d/=2) exit=min(exit,__shfl_xor_sync(warp,exit,d));
    if (exit>=n-1) return;
    if (__any_sync(warp,!home)) home=0;
    calls=__any_sync(warp,calls);
    exposed=__any_sync(warp,exposed);
    // Prefix sums alone don't prove the depth on a taken edge. Require
    // all branch endpoints and the epilogue to agree with the linear scan.
    bool dynamic=__any_sync(warp,adjusted);
    if (dynamic) {
        unsigned sum=0;
        for (unsigned start=3; start<n; start+=32) {
            unsigned i=start+lane, change=i<n ? depth[i] : 0;
            unsigned prefix=change;
            for (unsigned step=1;step<32;step*=2) {
                unsigned left=__shfl_up_sync(warp,prefix,step);
                if (lane>=step) prefix+=left;
            }
            if (i<n) { depth[i]=sum+prefix-change; unsafe|=depth[i]>1048576; }
            sum+=__shfl_sync(warp,prefix,31);
        }
        __syncwarp();
        for (unsigned i=lane+3;i<n;i+=32)
            if (branch(p[i].op)) unsafe|=depth[i]!=depth[p[i].imm];
        if (__any_sync(warp,unsafe || depth[exit])) return;
    }
    unsigned base=-fm.callee_save_base-8;
    bool keep=!home && base>128;
    saved+=home!=0;
    unsigned bias=(saved&1) ? 0 : 8;
    bool red=!calls && !dynamic && base+bias<=128;
    unsigned sub=keep ? unsigned(p[2].imm)-8*saved : red ? 0 : ((base+8*saved+7)&~15u)+8-8*saved;
    unsigned prefix=saved+2*keep+!!sub, suffix=saved+(keep || sub);
    unsigned total=n-4+prefix+suffix;
    if (total>capacity) return;
    auto map=[&](unsigned x) { return x-3+prefix+(x>exit ? suffix-1 : 0); };
    for (unsigned i=lane+3;i<n;i+=32) if (i!=exit) {
        IrOp o=p[i];
        if (branch(o.op)) o.imm=map(o.imm);
        if (!keep && (effect(o).use&gp(RBP))) {
            int offset=(int32_t)o.imm;
            if (home && offset==home) {
                if (store(o.op)) o={o.op==IR_MOV_MR64 ? IR_MOV_RR64 : IR_MOV_RR32,RBP,o.r2,o.flags,0,0};
                else if (load(o.op)) o={reload_op(o.op),o.r1,RBP,o.flags,0,0};
                else if ((uint8_t)o.aux>=XM_CMPI8)
                    o={(uint8_t)o.aux==XM_CMPI32 ? IR_CMP_RI32 : IR_CMP_RI64,RBP,0,o.flags,0,
                       (uint64_t)(int64_t)(int32_t)(o.imm>>32)};
                else o={(uint8_t)o.aux,o.r1,RBP,o.flags,0,0};
            } else {
                if (store(o.op) || sse_store(o.op)) o.r1=RSP; else o.r2=RSP;
                unsigned disp=offset+(offset>=0 ? 8*saved+sub-8 : red ? 0u-bias : sub);
                if (dynamic) disp+=depth[i];
                o.imm=o.op==IR_XMEM ? (o.imm&0xffffffff00000000ull)|disp : (uint64_t)(int64_t)(int32_t)disp;
            }
        }
        tmp[map(i)]=o;
    }
    if (!lane) {
        unsigned head=0, tail=map(exit)+suffix;
        if (keep) {
            tmp[head++]=p[0]; tmp[head++]=p[1];
            tmp[--tail]=p[exit];
            if (sub) tmp[head++]={IR_SUB_RI64,RSP,0,0,0,sub};
        } else if (home) {
            tmp[head++]={IR_PUSH,RBP,0,0,0,0};
            tmp[--tail]={IR_POP,RBP,0,0,0,0};
        }
        for (unsigned r=0;r<5;++r) if (fm.used_callee_mask&(1u<<r)) {
            uint8_t reg=r ? 11+r : RBX;
            tmp[head++]={IR_PUSH,reg,0,0,0,0};
            tmp[--tail]={IR_POP,reg,0,0,0,0};
        }
        if (!keep && sub) {
            tmp[head++]={IR_SUB_RI64,RSP,0,0,0,sub};
            tmp[--tail]={IR_ADD_RI64,RSP,0,0,0,sub};
        }
    }
    __syncwarp();
    unsigned tails=0;
    if (calls && !dynamic && !keep && !exposed && exit>3)
        tails=tail_calls(tmp,p,total,map(exit),suffix,capacity,depth,env);
    if (tails) total=tails;
    else for (unsigned i=lane;i<total;i+=32) p[i]=tmp[i];
    __syncwarp();
    fm.ir_len=total;
    fm.used_callee_mask=0;
    fm.callee_save_base=0;
}

// Thread repeatedly executed switch headers into their incoming jumps.
// A separate indirect branch PC retains the predecessor's prediction
// history. Only the short selector is duplicated, never the jump table.
// Run on the final image: no register, frame, or stack decisions remain.
struct DispatchTrace {
    uint16_t index[16];
    unsigned size, inverted;
    __device__ bool follow(const IrOp* p, unsigned at, unsigned n) {
        size=0; inverted=0;
        unsigned jumps=0, guards=0;
        while (at<n && size<16) {
            const IrOp& op=p[at];
            if (op.op==IR_JMP) {
                if (++jumps>2) return false;
                at=op.imm;
                continue;
            }
            if (op.op==IR_CASE) {
                if (op.aux || size<1 || at+9>=n || p[at+9].op!=IR_CASE || p[at+9].aux!=9) return false;
                index[size++]=at;
                return true;
            }
            if (op.op==IR_RET || op.op==IR_LEAVE || op.op==IR_PROLOGUE_SUB_RSP ||
                op.op==IR_CALL_SYM || op.op==IR_CALL_R64 || op.op==IR_INLINE_ASM || op.op==IR_ASM_BARRIER)
                return false;
            index[size++]=at;
            if (op.op==IR_JCC) {
                // The loop bound, an optional accounting path, and the
                // table bound are independent guards. Keep every exit.
                if (++guards>3) return false;
                if (op.imm>at+1 && op.imm<=at+16 && at+1<n && p[at+1].op!=IR_CASE) {
                    inverted|=1u<<(size-1); at=op.imm;
                    continue;
                }
            }
            ++at;
        }
        return false;
    }
};

__device__ __noinline__ void thread_switch(IrOp* p, IrOp* image, IrFuncMeta& fm,
                                           unsigned capacity, uint16_t* offset) {
    unsigned n=fm.ir_len, lane=lane_id(), extra=0, sites=0;
    if (n<64 || n>=capacity) return;
    for (unsigned base=0;base<n;base+=32) {
        unsigned i=base+lane;
        DispatchTrace path;
        bool use=i<n && p[i].op==IR_JMP && path.follow(p,p[i].imm,n);
        unsigned growth=use ? path.size-1 : 0;
        unsigned sum=growth;
        for (unsigned d=1;d<32;d*=2) {
            unsigned left=__shfl_up_sync(warp,sum,d);
            if (lane>=d) sum+=left;
        }
        if (i<n) offset[i]=extra+sum-growth;
        sites+=__popc(__ballot_sync(warp,use));
        extra+=__shfl_sync(warp,sum,31);
        if (n+extra>capacity || extra>min(n/3,1536u)) return;
    }
    if (sites<4) return;
    __syncwarp();
    auto mapped=[&](unsigned i){return i+offset[i];};
    for (unsigned i=lane;i<n;i+=32) {
        unsigned j=mapped(i);
        IrOp o=p[i];
        // An inverted guard makes the old fallthrough a direct target.
        if ((i && p[i-1].op==IR_JCC) || (o.op==IR_CASE && !o.aux)) o.flags|=1;
        if ((i+1<n ? offset[i+1] : extra)==offset[i]) {
            if (branch(o.op)) o.imm=mapped(o.imm);
            image[j]=o;
            continue;
        }
        DispatchTrace path;
        path.follow(p,o.imm,n);
        for (unsigned t=0;t<path.size;++t) {
            unsigned from=path.index[t];
            IrOp q=p[from];
            q.flags=t ? 0 : o.flags;
            if (q.op==IR_CASE) { q.op=IR_DISPATCH; q.imm=mapped(from); }
            if (q.op==IR_JCC) {
                if (path.inverted&(1u<<t)) { q.r1^=1; q.imm=from+1; }
                q.imm=mapped(q.imm);
            }
            image[j+t]=q;
        }
    }
    __syncwarp();
    for (unsigned i=lane;i<n+extra;i+=32) p[i]=image[i];
    __syncwarp();
    fm.ir_len=n+extra;
}

// Rotate a short multi-exit loop so its last test is the backedge.
//   H; jcc exit; work; jmp H; exit  ->  jmp H; work; H; j!cc work; exit
// No test or load is duplicated, including on zero-trip paths. A second
// unconditional transfer rules out overlap between two lanes' intervals.
__device__ __noinline__ void close_loops(IrOp* p, IrOp* image, unsigned n, unsigned* map) {
    unsigned lane=lane_id();
    if (n<6) return;
    constexpr unsigned flip=1u<<31;
    for (unsigned i=lane;i<n;i+=32) map[i]=i;
    __syncwarp();
    bool changed=false;
    for (unsigned i=lane;i+1<n;i+=32) {
        if (p[i].op!=IR_JMP || p[i].imm+3>=i || i-p[i].imm>48) continue;
        unsigned h=p[i].imm, test=i;
        bool closed=true;
        for (unsigned j=h;j<i;++j) {
            uint8_t k=p[j].op;
            if (k==IR_JMP || k==IR_CASE || k==IR_DISPATCH || k==IR_RET || k==IR_LEAVE ||
                k==IR_CALL_SYM || k==IR_CALL_R64) { closed=false; break; }
            if (k==IR_JCC) test=j;
        }
        if (!closed || test+1>=i || p[test].imm!=i+1) continue;
        map[i]=h;
        for (unsigned j=h;j<=test;++j) map[j]=j+(i-test);
        for (unsigned j=test+1;j<i;++j) map[j]=h+j-test;
        map[test]|=flip;
        changed=true;
    }
    __syncwarp();
    if (!__any_sync(warp,changed)) return;
    for (unsigned i=lane;i<n;i+=32) {
        IrOp o=p[i];
        if (map[i]&flip) { o.r1^=1; o.imm=i+1; }
        if (i && (map[i-1]&flip)) o.flags|=1;
        if (branch(o.op) || o.op==IR_DISPATCH) o.imm=map[o.imm]&~flip;
        image[map[i]&~flip]=o;
    }
    __syncwarp();
    for (unsigned i=lane;i<n;i+=32) p[i]=image[i];
    __syncwarp();
}

// A sparse switch often jumps across every case to a closed sequence
// of tests. Put the tests at the original jump and keep all side entries
// (including a loop that re-enters one of the intermediate tests).
__device__ __noinline__ void place_tests(IrOp* p, IrOp* image, IrFuncMeta& fm) {
    unsigned lane=lane_id(), n=fm.ir_len, best=0;
    for (unsigned i=lane;i<n;i+=32) {
        if (p[i].op!=IR_JMP || p[i].imm<=i+2 || p[i].imm+4>=n) continue;
        unsigned start=p[i].imm, t=start;
        if (p[start-1].op!=IR_JMP && p[start-1].op!=IR_RET) continue;
        while (t+1<n && t<start+24 && cmp(p[t].op) && p[t+1].op==IR_JCC) t+=2;
        if (t>=n || p[t].op!=IR_JMP || t-start<4) continue;
        best=max(best,((t-start)<<16)|i);
    }
    for (int d=16;d;d/=2) best=max(best,__shfl_xor_sync(warp,best,d));
    if (!best) return;
    unsigned jump=best&65535, start=p[jump].imm, size=(best>>16)+1;
    auto remap=[&](unsigned i) {
        if (i<=jump) return i;
        if (i<start) return i+size-1;
        if (i<start+size) return jump+i-start;
        return i-1;
    };
    for (unsigned i=lane;i<n;i+=32) if (i!=jump) {
        IrOp o=p[i];
        if (branch(o.op) || o.op==IR_DISPATCH) o.imm=remap(o.imm);
        image[remap(i)]=o;
    }
    __syncwarp();
    for (unsigned i=lane;i<n-1;i+=32) p[i]=image[i];
    __syncwarp();
    fm.ir_len=n-1;
}

// Keep a forward guard's short error arm out of the fallthrough stream.
// Each selected arm ends at an unconditional transfer and contains no
// other control flow. External entries keep their original destinations.
__device__ __noinline__ void outline_guards(IrOp* p, IrOp* image, unsigned n, unsigned* map) {
    unsigned lane=lane_id();
    if (n<12 || (p[n-1].op!=IR_RET && p[n-1].op!=IR_JMP)) return;
    constexpr unsigned cold=1u<<31, reverse=1u<<30;
    for (unsigned i=lane;i<n;i+=32) map[i]=0;
    __syncwarp();
    bool found=false;
    for (unsigned i=lane;i<n;i+=32) {
        const IrOp& br=p[i];
        if (br.op!=IR_JCC || br.imm<=i+2 || br.imm>i+25 || br.imm>=n) continue;
        unsigned stop=br.imm-1;
        const IrOp& last=p[stop];
        if (last.op!=IR_RET && (last.op!=IR_JMP || last.imm<=stop)) continue;
        bool closed=true, calls=false;
        for (unsigned j=i+1;j<stop;++j) {
            uint8_t k=p[j].op;
            if (branch(k) || k==IR_RET || k==IR_DISPATCH) { closed=false; break; }
            calls|=k==IR_CALL_SYM || k==IR_CALL_R64;
        }
        if (!closed) continue;
        if (last.op==IR_JMP && !calls) {
            uint8_t dest=p[last.imm].op;
            if (dest!=IR_POP && dest!=IR_RET && dest!=IR_LEAVE &&
                !(dest==IR_ADD_RI64 && p[last.imm].r1==RSP)) continue;
        }
        map[i]=reverse;
        for (unsigned j=i+1;j<=stop;++j) map[j]=cold;
        found=true;
    }
    __syncwarp();
    // A jump over a short call arm is the common fast-path layout of a
    // conditional expression. Move that arm too, rotating the old skip to
    // its end. Any other incoming edge to the skip still goes to the join.
    constexpr unsigned skip=1u<<29, arm=1u<<28;
    for (unsigned i=lane;i<n;i+=32) {
        if (p[i].op!=IR_JMP || map[i] || p[i].imm<=i+1 || p[i].imm>i+20 || p[i].imm>=n) continue;
        unsigned end=p[i].imm;
        bool calls=false;
        for (unsigned j=i+1;j<end;++j) {
            uint8_t k=p[j].op;
            if (branch(k) || k==IR_RET || k==IR_DISPATCH) { calls=false; break; }
            calls|=k==IR_CALL_R64 || (k==IR_CALL_SYM && !p[j].r1);
        }
        if (!calls) continue;
        map[i]=cold|skip;
        for (unsigned j=i+1;j<end;++j) map[j]=cold|arm;
        found=true;
    }
    __syncwarp();
    if (!__any_sync(warp,found)) return;
    unsigned moved=0;
    for (unsigned t=0;t<n;t+=32) {
        unsigned i=t+lane;
        unsigned bits=__ballot_sync(warp,i<n && (map[i]&cold));
        unsigned rank=moved+__popc(bits&((1u<<lane)-1));
        if (i<n) map[i]|=(map[i]&cold) ? rank : i-rank;
        moved+=__popc(bits);
    }
    __syncwarp();
    auto position=[&](unsigned i) {
        unsigned pos=map[i]&65535;
        if (!(map[i]&cold)) return pos;
        pos+=n-moved;
        if (map[i]&skip) pos+=p[i].imm-i-1;
        return (map[i]&arm) ? pos-1 : pos;
    };
    for (unsigned i=lane;i<n;i+=32) {
        IrOp o=p[i];
        if (map[i]&reverse) { o.r1^=1; o.imm=i+1; }
        if (branch(o.op) || o.op==IR_DISPATCH) o.imm=position(o.imm);
        image[position(i)]=o;
    }
    __syncwarp();
    for (unsigned i=lane;i<n;i+=32) p[i]=image[i];
    __syncwarp();
}

template<unsigned N, unsigned B>
__device__ void optimize_job(unsigned id, const FuncJob* jobs, IrFuncMeta* meta, IrOp* arena,
                             const TuEnv* envs, uint32_t* status, Workspace<N,B>& w,
                             Control<N>& control, FastFlow* cache, const Modes* hints, unsigned* overflow,
                             IrOp* hot=nullptr, unsigned bytes=0) {
    const FuncJob& job=jobs[id];
    const TuEnv& env=envs[job.tu_id];
    if (job.type_id>=env.num_types) return;
    const TypeRec& ft=env.types[job.type_id];
    if (ft.kind!=TY_FUNC || ft.is_variadic || ft.base>=env.num_types) return;
    const TypeRec& rt=env.types[ft.base];
    bool aggregate=ty_is_agg(rt);
    if (!aggregate && (!(ty_is_int(rt) || rt.kind==TY_PTR || rt.kind==TY_VOID || rt.kind==TY_F32 || rt.kind==TY_F64) || rt.size>8)) return;
    unsigned lane=lane_id();
    WarpState ws(w,control,cache);
    ws.hot=hot; ws.hot_bytes=bytes;
    IrFuncMeta fm=meta[id];
    IrOp* ops=arena+fm.ir_off;
    unsigned n=fm.ir_len;
    IrOp* image=n*sizeof(IrOp)<=bytes ? hot : w.code;
    Mask* live=n*(sizeof(IrOp)+sizeof(Mask))<=bytes ? reinterpret_cast<Mask*>(hot+n) : w.live;
    Function f{image,live,n};
    f.return_regs=(rt.kind==TY_VOID || rt.kind==TY_F32 || rt.kind==TY_F64) ? 0 : aggregate && rt.size<=16 ? gp(RAX)|gp(RDX) : gp(RAX);
    f.narrow_result=ty_is_int(rt) && rt.size==4;
    f.fp_result=rt.kind==TY_F32 ? 1 : rt.kind==TY_F64 ? 0x10001u : aggregate ? 0x30003u : 0;
    f.ws=&ws;
    Tuple eligible=0;
    if constexpr (N==large_ops) {
        if (n<=N/3 && hints[id].sites[0] && (job.func_flags&(1u|128u))) {
            eligible=immutable_modes(ops,n,hints[id]);
            if (eligible) {
                for (unsigned i=lane; i<n; i+=32) w.code[n+i]=ops[i];
                __syncwarp();
            }
        }
    }
    if (!compile_image(f,fm,env,ops,ops,0)) {
        // A short switch or predicate tree can overflow the shared CFG
        // before exhausting the instruction array. The input is still
        // immutable here; enqueue it once on the existing large workers.
        if constexpr (N==OPT_OPS)
            if (!lane && ws.block_overflow) overflow[1+atomicAdd(overflow,1u)]=id;
        return;
    }
    bool dispatch=f.has_dispatch && !f.has_asm;
    bool versioned=eligible && fm.ir_len>=5 && ops[2].op==IR_PROLOGUE_SUB_RSP;
    if (!(env.compile_flags&CF_KERNEL_MODEL)) compact_frame(ops,w.code,fm,n,w.busy,f.frame_home,env);
    if constexpr (N==large_ops) {
        if (versioned) {
            // Compact versions own their save/restore sequences, so RBP can
            // cache a different spill in each body. Never mix a compact frame
            // with metadata-based saves: the emitter sees one mask per job.
            bool compact=!fm.callee_save_base;
            unsigned base_size=fm.ir_len;
            IrOp* original=w.code+n;
            IrOp* variant=original+n;
            for (unsigned h=0; h<max_versions && hints[id].sites[h]; ++h) {
                Tuple values=modes_of(hints[id].sites[h])&eligible;
                if (!values) continue;
                bool repeat=false;
                for (unsigned k=0; k<h; ++k) repeat|=values==(modes_of(hints[id].sites[k])&eligible);
                if (repeat) continue;
                IrFuncMeta vm=meta[id];
                // A packed body may have moved to a smaller shared region.
                // Each new version starts with the full original capacity.
                f.p=image; f.live=live;
                if (!compile_image(f,vm,env,original,variant,values)) continue;
                if (vm.ir_len<5 || variant[2].op!=IR_PROLOGUE_SUB_RSP ||
                    vm.ir_len*10>=base_size*9 || fm.ir_len+vm.ir_len+3*mode_args>n) continue;
                if (compact) {
                    compact_frame(variant,w.code,vm,n,w.busy,f.frame_home,env);
                    if (vm.callee_save_base || fm.ir_len+vm.ir_len+3*mode_args>n) continue;
                }
                prepend_version(ops,fm,variant,vm,values,original[2].imm);
            }
        }
    }
    if (!(env.compile_flags&CF_KERNEL_MODEL)) {
        if (dispatch) thread_switch(ops,w.code,fm,n,w.block);
        if (!f.has_asm) {
            outline_guards(ops,w.code,fm.ir_len,w.busy);
            place_tests(ops,w.code,fm);
            close_loops(ops,w.code,fm.ir_len,w.busy);
        }
    }
    if (!lane) { meta[id]=fm; status[id]=1; }
}

__global__ void k_optimize_int(const FuncJob* jobs, IrFuncMeta* meta, IrOp* arena,
                               const TuEnv* envs, uint32_t* status, uint32_t* queue) {
    __shared__ Small ws;
    __shared__ Control<OPT_OPS> control;
    unsigned id=blockIdx.x;
    unsigned n=meta[id].ir_len;
    if (!lane_id()) status[id]=0;
    if (!n || jobs[id].error_code || (jobs[id].func_flags&512u)) return;
    // An early array can push every following scalar outside the small
    // slot map even though the function fits the small IR workspace.
    if (n>OPT_OPS || (n>=5 && arena[meta[id].ir_off+2].op==IR_PROLOGUE_SUB_RSP &&
                       arena[meta[id].ir_off+2].imm>256u*8)) {
        if (!lane_id() && n<=large_ops) queue[1+atomicAdd(queue,1u)]=id;
        return;
    }
    optimize_job(id,jobs,meta,arena,envs,status,ws,control,nullptr,nullptr,queue);
}

// Bound storage independently of the number of translation units. The queue
// is consumed on the same stream without reading job counts back to the CPU.
__global__ void k_optimize_large(const FuncJob* jobs, IrFuncMeta* meta, IrOp* arena,
                                 const TuEnv* envs, uint32_t* status, const uint32_t* queue, Large* state,
                                 const Modes* hints, unsigned bytes) {
    extern __shared__ IrOp hot[];
    __shared__ Control<large_ops> control;
    __shared__ FastFlow cache;
    for (unsigned i=blockIdx.x; i<queue[0]; i+=gridDim.x) {
        optimize_job(queue[1+i],jobs,meta,arena,envs,status,state[blockIdx.x],control,&cache,hints,nullptr,hot,bytes);
        __syncwarp();
    }
}
} // namespace

size_t gpu_opt_scratch_bytes(uint32_t count) {
    return sizeof(Large)*min(count,32u)+sizeof(Modes)*count*2+sizeof(uint32_t)*(3*count+1);
}

void gpu_optimize_int(const FuncJob* jobs, IrFuncMeta* meta, IrOp* arena, const TuEnv* envs,
                      uint32_t* status, uint32_t count, void* scratch) {
    unsigned workers=min(count,32u);
    Large* state=static_cast<Large*>(scratch);
    Modes* hints=reinterpret_cast<Modes*>(state+workers);
    Modes* prev=hints+count;
    unsigned* table=reinterpret_cast<unsigned*>(prev+count);
    unsigned* queue=table+2*count;
    cudaMemsetAsync(hints,0,sizeof(Modes)*count);
    cudaMemsetAsync(table,0,sizeof(unsigned)*(2*count+1));
    index_modes<<<(count+127)/128,128>>>(jobs,meta,envs,count,hints,table);
    collect_modes<<<count,32>>>(jobs,meta,arena,count,table,hints,nullptr);
    cudaMemcpyAsync(prev,hints,sizeof(Modes)*count,cudaMemcpyDeviceToDevice);
    collect_modes<<<count,32>>>(jobs,meta,arena,count,table,hints,prev);
    k_optimize_int<<<count,32>>>(jobs,meta,arena,envs,status,queue);
    // One persistent CTA per large worker. Keep the frequently rescanned
    // instruction stream on chip when it fits. The immutable input and
    // saved versions remain disjoint from this retryable working copy.
    static unsigned hot_bytes=[] {
        int dev, limit;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev));
        cudaFuncAttributes attr{};
        CUDA_CHECK(cudaFuncGetAttributes(&attr,k_optimize_large));
        int bytes=max(0,limit-int(attr.sharedSizeBytes)) & ~1023;
        if (bytes) CUDA_CHECK(cudaFuncSetAttribute(k_optimize_large,
            cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
        return unsigned(bytes);
    }();
    k_optimize_large<<<workers,32,hot_bytes>>>(jobs,meta,arena,envs,status,queue,state,hints,hot_bytes);
}
