#include "compiler_api.hpp"
#include "gpu_preprocess.cuh"
#include "gpu_lexer.cuh"
#include "gpu_struct_index.cuh"

static void lex_and_index(
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts, CompileProfile& prof, bool tr)
{
    prof.total_pp_bytes = ts.src_size;
    run_gpu_data_parallel_lexer(ts, d_tus, num_tus, prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms);
    if (tr) { fprintf(stderr, "[TRACE] Lex done (dfa=%.2fms tok=%.2fms tokens=%u)\n", prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, ts.total_tokens); fflush(stderr); }
    run_gpu_structural_indexer(ts, d_tus, num_tus, prof.gpu_struct_idx_ms);
    prof.total_tokens = ts.total_tokens;
    if (tr) { fprintf(stderr, "[TRACE] Idx done (%.2fms)\n", prof.gpu_struct_idx_ms); fflush(stderr); }
}

void gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    const int8_t* d_tu_pch_id)
{
    bool tr = (getenv("GPUCC_TRACE") != nullptr);
    if (tr) { fprintf(stderr, "[TRACE] PP start (tus=%u)\n", num_tus); fflush(stderr); }
    run_gpu_preprocessor(vfs, d_tus, num_tus, ts, prof.gpu_preprocess_ms, false, d_tu_pch_id);
    if (tr) { fprintf(stderr, "[TRACE] PP done (%.2fms, pp_bytes=%u)\n", prof.gpu_preprocess_ms, ts.src_size); fflush(stderr); }
    lex_and_index(d_tus, num_tus, ts, prof, tr);
}

void gpu_run_preprocessed(
    const char* host_src, uint32_t size,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts, CompileProfile& prof)
{
    // Each TU ends in exactly one NUL (TK_EOF), including the last.
    // Keep the normal PP buffer's device headroom outside the lexed range.
    if ((size_t)size + 64u > ts.src_cap) {
        if (ts.d_src) CUDA_CHECK(cudaFree(ts.d_src));
        ts.src_cap = std::min<size_t>(UINT32_MAX, (size_t)size + (size >> 3) + 65536u);
        CUDA_CHECK(cudaMalloc(&ts.d_src, ts.src_cap));
    }
    ts.src_size = size;
    // The lexer uses the same stream and synchronizes before returning.
    CUDA_CHECK(cudaMemcpyAsync(ts.d_src, host_src, size, cudaMemcpyHostToDevice));
    prof.gpu_preprocess_ms = 0.0;
    lex_and_index(d_tus, num_tus, ts, prof, getenv("GPUCC_TRACE") != nullptr);
}

void gpu_run_frontend_pchs(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    TokenStreamSoA& pch_ts,
    double& out_ms)
{
    CompileProfile prof{};
    run_gpu_preprocessor(vfs, d_pch_tus, num_pchs, pch_ts, prof.gpu_preprocess_ms, true, nullptr);
    lex_and_index(d_pch_tus, num_pchs, pch_ts, prof, false);
    out_ms = prof.gpu_preprocess_ms + prof.gpu_lex_dfa_ms + prof.gpu_lex_tok_ms + prof.gpu_struct_idx_ms;
}

void gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    double& out_ms)
{
    out_ms = 0.0;
    uint32_t K = (uint32_t)synth_pch_fids.size();
    if (K == 0) return;
    std::vector<TuDesc> h_ptus(K);
    for (uint32_t k = 0; k < K; k++) {
        memset(&h_ptus[k], 0, sizeof(TuDesc));
        h_ptus[k].tu_id = k;
        h_ptus[k].vfs_file_id = synth_pch_fids[k];
    }
    TuDesc* d_ptus = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptus, sizeof(TuDesc) * K));
    CUDA_CHECK(cudaMemcpy(d_ptus, h_ptus.data(), sizeof(TuDesc) * K, cudaMemcpyHostToDevice));
    run_gpu_pp_refresh_pch_states(vfs, d_ptus, K, out_ms);
    cudaFree(d_ptus);
}

void gpu_frontend_invalidate_pp_cache() {
    pp_invalidate_cache();
}

void gpu_frontend_release_cache() {
    pp_release_cache();
    lex_release_cache();
    idx_release_cache();
}
