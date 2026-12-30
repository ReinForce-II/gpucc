#pragma once

// Daemon-only Phase 3A checkpoints. Keys are the actual preprocessed bytes,
// not header paths or macro fingerprints. No cache address survives restoration:
// each TU owns its pools, deferred queues, hash chains and pack stack.
namespace decl_cache {
using U = uint32_t;
constexpr U slots = 48;
struct Entry {
    U tokens, bytes, flags, job_cap, jobs, nf, ns;
    U nt, ny, np, nfield, nc, ni, nr, ro, rw, synth, text, bss;
    U top, has_asm, offsets[64], lengths[64];
    uint8_t pack, depth, stack[8];
    char key[2 << 20];
    TypeRec types[16384];
    SymRec syms[12288];
    FieldRec fields[8192];
    FuncParamRec params[4096];
    int32_t shash[TU_SYM_HASH_CAP], thash[TU_SYM_HASH_CAP];
    FuncJob job[6144];
    DeferredFuncDecl funcs[8192];
    DeferredStructDef records[2048];
    CustomSecRec sections[MAX_CUSTOM_SECS_TU];
    CustomDataItem items[1024];
    RelocRec relocs[1024];
    uint8_t rodata[65536], data[65536];
    char names[32768], assembly[65536];
};
struct Plan {
    U cut, chunks, bytes, hit, write;
};
struct Pool {
    Plan plan[slots];
    U next;
    Entry entries[slots];
};

template<class T, size_t N>
__device__ inline bool fits(const T (&)[N], U n) { return n <= N; }

// A cut is a top-level declaration boundary, never a byte offset guessed
// from an include. Use a common target across differently sized files.
static __global__ void cuts(TokenStreamSoA ts, const TuDesc* tus, const U* giants, Pool* pool) {
    U g = blockIdx.x;
    const TuDesc& td = tus[giants[g]];
    U n = td.tok_count, start = td.tok_start;
    U goal = n >= 224000 ? 180224 : n >= 96000 ? 65536 : 16384;
    U p = find_safe_tu_cut_warp(ts, start + goal, start, start+n, threadIdx.x);
    while (p < start+n && ts.d_kind[p-1] != TK_SEMI)
        p = find_safe_tu_cut_warp(ts, p+1, start, start+n, threadIdx.x);
    if (threadIdx.x != 0) return;
    Plan a{};
    if (!td.error_code && p+1 < start+n) {
        a.bytes = ts.d_off[p] - td.pp_off;
        if (a.bytes && a.bytes <= sizeof(Entry::key) && a.bytes < td.pp_len) {
            a.cut = p-start;
            a.chunks = min(GIANT_W-1, max(1u, (U)((uint64_t)a.cut*GIANT_W/n)));
        }
    }
    pool->plan[g] = a;
}

static __global__ void match(TokenStreamSoA ts, const TuDesc* tus, const U* giants,
                             U flags, U job_cap, Pool* pool) {
    U g = blockIdx.y, i = blockIdx.x;
    Plan& a = pool->plan[g];
    const Entry& e = pool->entries[i];
    if (!a.cut || e.tokens != a.cut || e.bytes != a.bytes || e.flags != flags || e.job_cap != job_cap) return;
    const char* p = ts.d_src + tus[giants[g]].pp_off;
    // Reject almost all misses before streaming both full prefixes.
    U probe = (uint64_t)threadIdx.x*a.bytes/blockDim.x;
    if (__syncthreads_or(p[probe] != e.key[probe])) return;
    bool same = true;
    for (U j=threadIdx.x; j<a.bytes; j+=blockDim.x) same &= p[j] == e.key[j];
    if (__syncthreads_and(same) && !threadIdx.x) atomicMax(&a.hit, i+1);
}

template<class T>
__device__ inline void copy(T* dst, const T* src, U n) {
    for (U i=threadIdx.x; i<n; i+=blockDim.x) dst[i] = src[i];
}

// All reads of old slots finish before any miss can evict a slot. The
// cached indices are relative to the prefix, including deferred tasks.
static __global__ void restore(const TuDesc* tus, const U* giants, Pool* pool, TuEnv* envs,
                               FuncJob* jobs, U cap, U* counts, DeferredFuncDecl* funcs,
                               DeferredStructDef* records, U* bumps) {
    U g = blockIdx.x, tu = giants[g], lane = threadIdx.x;
    Plan& a = pool->plan[g];
    if (!a.cut || !a.hit) return;
    const Entry& e = pool->entries[a.hit-1];
    TuEnv& v = envs[tu];
    const TuDesc& td = tus[tu];
    U byte = td.pp_off, tok = td.tok_start;
    if (e.nt > v.max_types || e.ny > v.max_syms || e.np > v.max_params || e.nfield > v.max_fields) {
        if (!lane) a.hit = 0;
        return;
    }
    __shared__ U fs, rs;
    if (!lane) {
        fs = atomicAdd(bumps+9, e.nf);
        rs = atomicAdd(bumps+10, e.ns);
        atomicAdd(bumps+30, 1u);
        atomicAdd(bumps+31, e.tokens);
        counts[tu] = e.jobs;
        v.num_types=e.nt; v.num_syms=e.ny; v.num_params=e.np; v.num_fields=e.nfield;
        v.num_custom_secs=e.nc; v.num_cdata_items=e.ni; v.num_data_relocs=e.nr;
        v.rodata_size=e.ro; v.data_size=e.rw; v.bss_size=e.bss;
        v.synth_used=e.synth; v.asm_text_used=e.text;
        v.num_top_asms=e.top; v.has_real_asm=e.has_asm;
        v.pack_align=e.pack; v.pack_sp=e.depth;
    }
    __syncthreads();
    auto name = [byte](U& off, U len) { if (len && !(off & 0x80000000u)) off += byte; };
    for (U i=lane; i<e.ny; i+=blockDim.x) {
        SymRec s=e.syms[i];
        name(s.name_off,s.name_len); name(s.alias_off,s.alias_len); name(s.asm_name_off,s.asm_name_len);
        if (s.kind == SYM_FUNC && s.type_id == UINT32_MAX) s.val += fs;
        v.syms[i]=s;
    }
    for (U i=lane; i<e.nt; i+=blockDim.x) {
        TypeRec t=e.types[i];
        if ((t.kind==TY_STRUCT || t.kind==TY_UNION) && t.base) t.base += rs;
        v.types[i]=t;
    }
    for (U i=lane; i<e.nfield; i+=blockDim.x) {
        FieldRec f=e.fields[i]; name(f.name_off,f.name_len); v.fields[i]=f;
    }
    for (U i=lane; i<e.np; i+=blockDim.x) {
        FuncParamRec p=e.params[i]; name(p.name_off,p.name_len); v.params[i]=p;
    }
    for (U i=lane; i<e.nc; i+=blockDim.x) {
        CustomSecRec s=e.sections[i]; name(s.name_off,s.name_len); v.custom_secs[i]=s;
    }
    for (U i=lane; i<e.jobs; i+=blockDim.x) {
        FuncJob j=e.job[i]; j.tu_id=tu; j.body_start+=tok; j.body_end+=tok;
        jobs[(size_t)tu*cap+i]=j;
    }
    for (U i=lane; i<e.nf; i+=blockDim.x) {
        DeferredFuncDecl d=e.funcs[i]; d.tu_id=tu; d.start_pos+=tok; d.end_pos+=tok;
        if (d.body_e!=UINT32_MAX) d.body_e+=tok;
        funcs[fs+i]=d;
    }
    for (U i=lane; i<e.ns; i+=blockDim.x) {
        DeferredStructDef d=e.records[i]; d.tu_id=tu; d.lbrace+=tok; d.rbrace+=tok;
        records[rs+i]=d;
    }
    copy(v.sym_hash,e.shash,TU_SYM_HASH_CAP); copy(v.tag_hash,e.thash,TU_SYM_HASH_CAP);
    copy(v.cdata_items,e.items,e.ni); copy(v.data_relocs,e.relocs,e.nr);
    copy(v.rodata,e.rodata,e.ro); copy(v.data,e.data,e.rw);
    copy(v.synth_names,e.names,e.synth); copy(v.asm_text,e.assembly,e.text);
    copy(v.top_asm_offs,e.offsets,e.top); copy(v.top_asm_lens,e.lengths,e.top);
    copy(v.pack_stk,e.stack,8);
}

// Allocate at most one slot per giant, with at most 'slots' active giants.
// The key copy and the table capture never race a reader (same stream).
static __global__ void reserve(Pool* pool) {
    Plan& a = pool->plan[blockIdx.x];
    if (a.cut && !a.hit) {
        U i = atomicAdd(&pool->next, 1u) % slots;
        pool->entries[i].tokens = 0;
        a.write = i+1;
    }
}
static __global__ void keys(TokenStreamSoA ts, const TuDesc* tus, const U* giants, Pool* pool) {
    U g=blockIdx.y;
    const Plan& a=pool->plan[g];
    if (!a.write) return;
    const char* p = ts.d_src + tus[giants[g]].pp_off;
    auto& key = pool->entries[a.write-1].key;
    for (U i=blockIdx.x*blockDim.x+threadIdx.x; i<a.bytes; i+=blockDim.x*gridDim.x) key[i]=p[i];
}

// The parser owns this warp exclusively. Save at a drained batch boundary,
// before the suffix can complete tags, redeclare prototypes or add references.
static __device__ __noinline__ void save(Entry& e, const Plan& a, const TuDesc& td, const TuEnv& v,
        const FuncJob* jobs, U nj, U cap, const DeferredFuncDecl* funcs,
        const DeferredStructDef* records, U max_funcs, U max_records) {
    U lane=threadIdx.x, byte=td.pp_off, tok=td.tok_start;
    if (td.error_code || nj >= cap || (cap>4096 && nj >= cap-4096) || !fits(e.job,nj) ||
        v.num_types >= v.max_types || v.num_syms >= v.max_syms || v.num_fields >= v.max_fields ||
        v.num_params >= v.max_params || !fits(e.types,v.num_types) || !fits(e.syms,v.num_syms) ||
        !fits(e.fields,v.num_fields) || !fits(e.params,v.num_params) || !fits(e.sections,v.num_custom_secs) ||
        !fits(e.items,v.num_cdata_items) || !fits(e.relocs,v.num_data_relocs) ||
        !fits(e.rodata,v.rodata_size) || !fits(e.data,v.data_size) || !fits(e.names,v.synth_used) ||
        !fits(e.assembly,v.asm_text_used) || !fits(e.offsets,v.num_top_asms)) return;
    bool ok=true;
    auto name = [&](U& off, U len) {
        if (len && !(off & 0x80000000u)) {
            off-=byte;
            if (off>a.bytes || len>a.bytes-off) ok=false;
        }
    };
    // Only unresolved sym/type owners refer into the wave's deferred arenas.
    // Compact those records into slot-local queues; omit skipped chunk padding.
    U nf=0, ns=0;
    for (U b=0; b<v.num_syms; b+=32) {
        U i=b+lane;
        SymRec s{};
        if (i<v.num_syms) s=v.syms[i];
        bool pending=s.kind==SYM_FUNC && s.type_id==UINT32_MAX;
        U mask=__ballot_sync(0xffffffffu,pending);
        U next=nf+__popc(mask);
        if (!fits(e.funcs,next)) return;
        if (pending) {
            U j=nf+__popc(mask & ((1u<<lane)-1));
            if ((uint64_t)s.val >= max_funcs) ok=false;
            else {
                DeferredFuncDecl d=funcs[(U)s.val];
                if (d.skip || d.sym_id!=i || d.tu_id!=td.tu_id) ok=false;
                d.start_pos-=tok; d.end_pos-=tok;
                if (d.body_e!=UINT32_MAX) d.body_e-=tok;
                if (d.start_pos>=a.cut || d.end_pos>a.cut || (d.is_def && d.body_e>=a.cut)) ok=false;
                e.funcs[j]=d; s.val=j;
            }
        }
        nf=next;
        if (i<v.num_syms) {
            name(s.name_off,s.name_len); name(s.alias_off,s.alias_len); name(s.asm_name_off,s.asm_name_len);
            if (s.body_start || s.body_end) ok=false;
            e.syms[i]=s;
        }
    }
    for (U b=0; b<v.num_types; b+=32) {
        U i=b+lane;
        TypeRec t{};
        if (i<v.num_types) t=v.types[i];
        bool pending=(t.kind==TY_STRUCT || t.kind==TY_UNION) && t.base;
        U mask=__ballot_sync(0xffffffffu,pending);
        U next=ns+__popc(mask);
        if (!fits(e.records,next)) return;
        if (pending) {
            U j=ns+__popc(mask & ((1u<<lane)-1));
            if (t.base>max_records) ok=false;
            else {
                DeferredStructDef d=records[t.base-1];
                if (d.tid!=i || d.tu_id!=td.tu_id || d.done || d.parsed) ok=false;
                d.lbrace-=tok; d.rbrace-=tok;
                if (d.lbrace>=a.cut || d.rbrace>=a.cut) ok=false;
                e.records[j]=d; t.base=j+1;
            }
        }
        ns=next;
        if (i<v.num_types) e.types[i]=t;
    }
    // Each hit must fit its own share of the next wave's global queue budgets.
    if (nf>a.cut/12 || ns>a.cut/16+16) return;
    for (U i=lane; i<v.num_fields; i+=32) {
        FieldRec f=v.fields[i]; name(f.name_off,f.name_len); e.fields[i]=f;
    }
    for (U i=lane; i<v.num_params; i+=32) {
        FuncParamRec p=v.params[i]; name(p.name_off,p.name_len); e.params[i]=p;
    }
    for (U i=lane; i<v.num_custom_secs; i+=32) {
        CustomSecRec s=v.custom_secs[i]; name(s.name_off,s.name_len); e.sections[i]=s;
    }
    for (U i=lane; i<nj; i+=32) {
        FuncJob j=jobs[i]; j.body_start-=tok; j.body_end-=tok;
        if (j.body_start>=a.cut || j.body_end>=a.cut) ok=false;
        e.job[i]=j;
    }
    if (!__all_sync(0xffffffffu,ok)) return;
    copy(e.shash,v.sym_hash,TU_SYM_HASH_CAP); copy(e.thash,v.tag_hash,TU_SYM_HASH_CAP);
    copy(e.items,v.cdata_items,v.num_cdata_items); copy(e.relocs,v.data_relocs,v.num_data_relocs);
    copy(e.rodata,v.rodata,v.rodata_size); copy(e.data,v.data,v.data_size);
    copy(e.names,v.synth_names,v.synth_used); copy(e.assembly,v.asm_text,v.asm_text_used);
    copy(e.offsets,v.top_asm_offs,v.num_top_asms); copy(e.lengths,v.top_asm_lens,v.num_top_asms);
    copy(e.stack,v.pack_stk,8);
    if (!lane) {
        e.bytes=a.bytes; e.flags=v.compile_flags; e.job_cap=cap; e.jobs=nj; e.nf=nf; e.ns=ns;
        e.nt=v.num_types; e.ny=v.num_syms; e.nfield=v.num_fields; e.np=v.num_params;
        e.nc=v.num_custom_secs; e.ni=v.num_cdata_items; e.nr=v.num_data_relocs;
        e.ro=v.rodata_size; e.rw=v.data_size; e.bss=v.bss_size; e.synth=v.synth_used; e.text=v.asm_text_used;
        e.top=v.num_top_asms; e.has_asm=v.has_real_asm; e.pack=v.pack_align; e.depth=v.pack_sp;
        e.tokens=a.cut;
    }
}
} // namespace decl_cache
