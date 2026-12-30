#include "host_asm_emit.hpp"
#include <cub/block/block_scan.cuh>

namespace {

// One producer on the Arch D stream. Only the vectors in TuAsmInput leave it.
template<bool Pinned>
struct Buffer {
    uint8_t* ptr = nullptr;
    size_t capacity = 0;

    void release() {
        if (!ptr) return;
        if constexpr (Pinned) CUDA_CHECK(cudaFreeHost(ptr));
        else CUDA_CHECK(cudaFree(ptr));
        ptr = nullptr;
        capacity = 0;
    }

    uint8_t* ensure(size_t bytes) {
        if (bytes > capacity) {
            release();
            // Round allocations, not transfers, to amortize growth across waves.
            size_t page = bytes < (1u << 20) ? 65536u : (1u << 20);
            capacity = (bytes + page - 1) & ~(page - 1);
            if constexpr (Pinned) CUDA_CHECK(cudaMallocHost(&ptr, capacity));
            else CUDA_CHECK(cudaMalloc(&ptr, capacity));
        }
        return ptr;
    }
};

Buffer<false> device_plan, device_pack;
Buffer<true> host_plan, host_pack;

// Ranges are relative to a TU's payload. Align each start for wide transactions.
template<class T>
struct Slice {
    size_t offset;
    uint32_t count;

    __device__ void place(size_t& end, uint32_t n) {
        offset = end;
        count = n;
        end += (size_t(n) * sizeof(T) + 15) & ~size_t(15);
    }

    __device__ void gather(uint8_t* base, const T* src, unsigned i, unsigned stride) const {
        size_t bytes = size_t(count) * sizeof(T);
        uint8_t* dst = base + offset;
        size_t wide = (uintptr_t(src) & 15) ? 0 : bytes / 16;
        for (size_t k = i; k < wide; k += stride)
            reinterpret_cast<uint4*>(dst)[k] = reinterpret_cast<const uint4*>(src)[k];
        for (size_t k = wide * 16 + i; k < bytes; k += stride)
            dst[k] = reinterpret_cast<const uint8_t*>(src)[k];
    }

    void unpack(std::vector<T>& out, const uint8_t* base) const {
        const T* p = reinterpret_cast<const T*>(base + offset);
        out.assign(p, p + count);
    }
};

struct TuPlan {
    size_t base;
    uint32_t flags, bss_size, pp_off, pp_len, func_start, func_count;
    int32_t error_code;
    Slice<host_asm::GasSymbol> syms;
    Slice<uint8_t> rodata, data;
    Slice<RelocRec> relocs;
    Slice<char> synth, assembly;
    Slice<CustomSecRec> sections;
    Slice<CustomDataItem> items;
    Slice<uint2> top;
    Slice<IrOp> ops;
};

// Shared layout in device and pinned storage: descriptors, wave size, then
// TU-relative function offsets in the compact job order, not parse order.
struct Plan {
    TuPlan* tus;
    unsigned long long* bytes;
    uint32_t* offsets;

    Plan(uint8_t* p, uint32_t n) : tus(reinterpret_cast<TuPlan*>(p)),
        bytes(reinterpret_cast<unsigned long long*>(tus + n)),
        offsets(reinterpret_cast<uint32_t*>(bytes + 1)) {}
};

constexpr unsigned block_size = 256;

__global__ void plan_wave(const TuDesc* tus, const TuEnv* envs, const IrFuncMeta* meta, Plan plan) {
    const unsigned t = blockIdx.x;
    const TuDesc& td = tus[t];
    using Scan = cub::BlockScan<uint32_t, block_size>;
    __shared__ Scan::TempStorage storage;
    uint32_t total_ops = 0;
    for (uint32_t first = 0; first < td.func_count; first += block_size) {
        uint32_t j = first + threadIdx.x;
        uint32_t id = td.func_start + j;
        uint32_t len = j < td.func_count ? meta[id].ir_len : 0;
        uint32_t off, sum;
        Scan(storage).ExclusiveSum(len, off, sum);
        if (j < td.func_count) plan.offsets[id] = total_ops + off;
        total_ops += sum;
        __syncthreads();
    }
    if (threadIdx.x != 0) return;

    const TuEnv& e = envs[t];
    TuPlan& p = plan.tus[t];
    p.flags = e.compile_flags;
    p.bss_size = e.bss_size;
    p.pp_off = td.pp_off;
    p.pp_len = td.pp_len;
    p.error_code = td.error_code;
    p.func_start = td.func_count ? td.func_start : 0;
    p.func_count = td.func_count;
    size_t n = 0;
    p.syms.place(n, min(e.num_syms, e.max_syms));
    p.rodata.place(n, min(e.rodata_size, e.rodata_cap));
    p.data.place(n, min(e.data_size, e.data_cap));
    p.relocs.place(n, min(e.num_data_relocs, e.max_data_relocs));
    p.synth.place(n, min(e.synth_used, e.synth_cap));
    p.sections.place(n, min(e.num_custom_secs, e.max_custom_secs));
    p.items.place(n, min(e.num_cdata_items, e.max_cdata_items));
    p.assembly.place(n, min(e.asm_text_used, e.asm_text_cap));
    p.top.place(n, min(e.num_top_asms, 64u));
    p.ops.place(n, total_ops);
    // Reservation order is immaterial: descriptors and result vectors stay TU-indexed.
    p.base = atomicAdd(plan.bytes, static_cast<unsigned long long>(n));
}

__global__ void gather_sections(const TuEnv* envs, const TuPlan* plans, uint8_t* pack) {
    const TuPlan& p = plans[blockIdx.x];
    const TuEnv& e = envs[blockIdx.x];
    uint8_t* base = pack + p.base;
    unsigned i = blockIdx.y * blockDim.x + threadIdx.x;
    unsigned stride = gridDim.y * blockDim.x;
    auto* syms = reinterpret_cast<host_asm::GasSymbol*>(base + p.syms.offset);
    for (unsigned j = i; j < p.syms.count; j += stride)
        syms[j] = host_asm::GasSymbol::project(e.syms[j], e.types, min(e.num_types, e.max_types));
    p.rodata.gather(base, e.rodata, i, stride);
    p.data.gather(base, e.data, i, stride);
    p.relocs.gather(base, e.data_relocs, i, stride);
    p.synth.gather(base, e.synth_names, i, stride);
    p.sections.gather(base, e.custom_secs, i, stride);
    p.items.gather(base, e.cdata_items, i, stride);
    p.assembly.gather(base, e.asm_text, i, stride);
    if (i < p.top.count)
        reinterpret_cast<uint2*>(base + p.top.offset)[i] = make_uint2(e.top_asm_offs[i], e.top_asm_lens[i]);
}

__global__ void gather_ir(const FuncJob* jobs, const IrFuncMeta* meta, const IrOp* arena,
                          Plan plan, uint8_t* pack) {
    const unsigned id = blockIdx.x;
    const IrFuncMeta& m = meta[id];
    if (!m.ir_len) return;
    const TuPlan& p = plan.tus[jobs[id].tu_id];
    IrOp* dst = reinterpret_cast<IrOp*>(pack + p.base + p.ops.offset) + plan.offsets[id];
    for (unsigned i = threadIdx.x; i < m.ir_len; i += blockDim.x)
        dst[i] = arena[m.ir_off + i];
}

} // namespace

void gpu_gas_pack_release() {
    device_plan.release();
    device_pack.release();
    host_plan.release();
    host_pack.release();
}

void gpu_pack_full_gas(const TokenStreamSoA& ts, const TuDesc* d_tus, const TuEnv* d_envs,
                       const FuncJob* d_jobs, const IrFuncMeta* d_meta, const IrOp* d_ir_arena,
                       uint32_t num_tus, uint32_t total_funcs, const char* borrowed_pp,
                       std::vector<host_asm::TuAsmInput>& inputs) {
    inputs.resize(num_tus);
    if (!num_tus) return;

    // All TUs use full GAS, so jobs, metadata and preprocessed bytes are already
    // dense. Transfer those directly instead of repacking them in VRAM.
    size_t plan_bytes = sizeof(TuPlan) * num_tus + sizeof(unsigned long long) + sizeof(uint32_t) * total_funcs;
    size_t job_bytes = sizeof(FuncJob) * total_funcs, meta_bytes = sizeof(IrFuncMeta) * total_funcs;
    Plan d(device_plan.ensure(plan_bytes), num_tus);
    Plan h(host_plan.ensure(plan_bytes + job_bytes + meta_bytes), num_tus);
    FuncJob* jobs = reinterpret_cast<FuncJob*>(h.offsets + total_funcs);
    IrFuncMeta* metas = reinterpret_cast<IrFuncMeta*>(jobs + total_funcs);
    CUDA_CHECK(cudaMemsetAsync(d.bytes, 0, sizeof(*d.bytes)));
    plan_wave<<<num_tus, block_size>>>(d_tus, d_envs, d_meta, d);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(h.tus, d.tus, plan_bytes, cudaMemcpyDeviceToHost));
    if (total_funcs) {
        CUDA_CHECK(cudaMemcpyAsync(jobs, d_jobs, job_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyAsync(metas, d_meta, meta_bytes, cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaStreamSynchronize(0));

    size_t bytes = *h.bytes;
    size_t source_bytes = borrowed_pp ? 0 : ts.src_size;
    uint8_t* packed = host_pack.ensure(std::max<size_t>(1, bytes + source_bytes));
    char* source = reinterpret_cast<char*>(packed + bytes);
    if (bytes) {
        uint8_t* dst = device_pack.ensure(bytes);
        unsigned stripes = (3u * gpu_dev_info().sm_count + num_tus - 1) / num_tus;
        gather_sections<<<dim3(num_tus, stripes), block_size>>>(d_envs, d.tus, dst);
        CUDA_CHECK(cudaGetLastError());
        if (total_funcs) {
            gather_ir<<<total_funcs, 128>>>(d_jobs, d_meta, d_ir_arena, d, dst);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaMemcpyAsync(packed, dst, bytes, cudaMemcpyDeviceToHost));
    }
    if (source_bytes) CUDA_CHECK(cudaMemcpyAsync(source, ts.d_src, source_bytes, cudaMemcpyDeviceToHost));

    // Keep the dense metadata while the compact payload is in flight.
    // The daemon owns any borrowed CPU input until the reply completes.
    for (uint32_t t = 0; t < num_tus; ++t) {
        const TuPlan& p = h.tus[t];
        auto& out = inputs[t];
        out.tu_id = t;
        out.compile_flags = p.flags;
        out.bss_size = p.bss_size;
        out.pp_off = p.pp_off;
        out.pch_src = nullptr;
        out.error_code = p.error_code;
        if (borrowed_pp) {
            out.borrowed_src = borrowed_pp + p.pp_off;
            out.borrowed_len = p.pp_len;
        } else out.src_slice.reserve(size_t(p.pp_len) + 16);
        uint32_t first = p.func_start, end = first + p.func_count;
        out.jobs.assign(jobs + first, jobs + end);
        for (const auto& job : out.jobs)
            if (job.error_code && !(job.func_flags & 16u)) out.error_code = job.error_code;
        out.metas.assign(metas + first, metas + end);
        out.func_op_offs.assign(h.offsets + first, h.offsets + end);
    }
    CUDA_CHECK(cudaStreamSynchronize(0));
    for (uint32_t t = 0; t < num_tus; ++t) {
        const TuPlan& p = h.tus[t];
        auto& out = inputs[t];
        const uint8_t* base = packed + p.base;
        if (!borrowed_pp) {
            out.src_slice.assign(source + p.pp_off, source + p.pp_off + p.pp_len);
            out.src_slice.resize(size_t(p.pp_len) + 16, 0);
        }
        p.syms.unpack(out.syms, base);
        p.rodata.unpack(out.rodata, base);
        p.data.unpack(out.data, base);
        p.relocs.unpack(out.data_relocs, base);
        p.synth.unpack(out.synth_names, base);
        p.sections.unpack(out.custom_secs, base);
        p.items.unpack(out.cdata_items, base);
        p.assembly.unpack(out.asm_text, base);
        p.ops.unpack(out.all_ops, base);
        const uint2* top = reinterpret_cast<const uint2*>(base + p.top.offset);
        out.top_asms.clear();
        out.top_asms.reserve(p.top.count);
        for (uint32_t i = 0; i < p.top.count; ++i) out.top_asms.emplace_back(top[i].x, top[i].y);
    }
}
