CC := gcc
NVCC := nvcc
GPU_ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | sed 's/^/sm_/' | grep -E '^sm_[0-9]+$$' || echo sm_75)
NVCC_FLAGS := -O2 --ptxas-options=-O1 -arch=$(GPU_ARCH) -std=c++17

OBJS := build/frontend.o build/arch_abc.o build/arch_d.o build/gpu_opt.o build/gpu_kernel.o build/gpu_kernel_access.o build/host_asm_emit.o build/gpu_gas_pack.o build/main.o

all: build/gpucc build/gpucc-client

build:
	mkdir -p build

build/gpucc-client: src/gpucc_client.c | build
	$(CC) -O2 -Wall -Wextra $< -o $@

build/frontend.o: src/frontend.cu src/common.cuh src/compiler_api.hpp src/gpu_preprocess.cuh src/gpu_lexer.cuh src/gpu_struct_index.cuh | build
	$(NVCC) -O3 --ptxas-options=-O3 -arch=$(GPU_ARCH) -std=c++17 -c $< -o $@

build/arch_abc.o: src/arch_abc.cu src/common.cuh src/compiler_api.hpp src/gpu_x86_enc.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_func_codegen.cuh src/gpu_elf.cuh | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/arch_d.o: src/arch_d.cu src/common.cuh src/compiler_api.hpp src/gpu_x86_enc.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_decl_cache.cuh src/gpu_func_codegen.cuh src/gpu_ir.cuh src/gpu_ir_defs.cuh src/gpu_ir_o2.cuh src/gpu_ir_calls.cuh src/gpu_parse_lean.cuh src/gpu_elf.cuh src/host_asm_emit.hpp src/host_mini_x86_asm.hpp src/host_elf_merge.hpp | build
	$(NVCC) -O3 -Xcompiler -O3,-mavx2 --ptxas-options=-O2 -arch=$(GPU_ARCH) -std=c++17 -c $< -o $@

build/gpu_opt.o: src/gpu_opt.cu src/gpu_opt_vec.cuh src/gpu_opt_bytes.cuh src/gpu_opt_states.cuh src/common.cuh src/gpu_ir_defs.cuh src/gpu_types.cuh src/gpu_x86_enc.cuh | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/gpu_kernel.o: src/gpu_kernel.cu src/gpu_kernel_const.cuh src/gpu_kernel_ranges.cuh src/gpu_ir_calls.cuh src/gpu_kernel_annotations.cuh src/common.cuh src/gpu_ir_defs.cuh src/gpu_types.cuh src/gpu_x86_enc.cuh | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/gpu_kernel_access.o: src/gpu_kernel_access.cu src/gpu_ir_calls.cuh src/gpu_kernel_annotations.cuh src/common.cuh src/gpu_ir_defs.cuh src/gpu_types.cuh src/gpu_x86_enc.cuh | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/host_asm_emit.o: src/host_asm_emit.cu src/host_asm_emit.hpp src/host_mini_x86_asm.hpp src/host_elf_merge.hpp src/common.cuh src/gpu_ir_defs.cuh src/gpu_types.cuh src/gpu_x86_enc.cuh | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/gpu_gas_pack.o: src/gpu_gas_pack.cu src/host_asm_emit.hpp src/host_mini_x86_asm.hpp src/common.cuh src/gpu_ir_defs.cuh src/gpu_types.cuh src/gpu_x86_enc.cuh | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/main.o: src/main.cu src/common.cuh src/compiler_api.hpp src/host_vfs.hpp src/kbuild_queue.hpp | build
	$(NVCC) -O3 -Xcompiler -O3,-mavx2 --ptxas-options=-O1 -arch=$(GPU_ARCH) -std=c++17 -c $< -o $@

build/gpucc: $(OBJS)
	$(NVCC) $(NVCC_FLAGS) $(OBJS) -o $@

test: all
	@echo "==> Running C99 torture suite (Arch D)..."
	./build/gpucc tests/c99_torture.c -lm -o build/test_c99_torture && ./build/test_c99_torture
	@echo "==> Running kernel features test suite..."
	./build/gpucc -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features && ./build/test_kernel_features
	@echo "==> Running inline asm torture suite..."
	./build/gpucc tests/asm_torture.c -o build/test_asm_torture && ./build/test_asm_torture
	@echo "==> All test suites passed!"

test-o2: all
	./build/gpucc --arch=D -O2 tests/c99_torture.c -lm -o build/test_c99_torture_o2 && ./build/test_c99_torture_o2
	./build/gpucc --arch=D -O2 -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features_o2 && ./build/test_kernel_features_o2
	./build/gpucc --arch=D -O2 tests/asm_torture.c -o build/test_asm_torture_o2 && ./build/test_asm_torture_o2
	./build/gpucc --arch=D -O2 tests/opt_o2.c -o build/test_opt_o2 && ./build/test_opt_o2
	./build/gpucc --arch=D -O2 tests/opt_packed.c -o build/test_opt_packed && ./build/test_opt_packed
	./build/gpucc --arch=D -O2 tests/opt_simd.c -o build/test_opt_simd && ./build/test_opt_simd
	./build/gpucc --arch=D --kbuild -O2 -mcmodel=kernel -mno-sse -c tests/kernel_inline.c -o build/test_kernel_inline.o
	$(CC) -no-pie build/test_kernel_inline.o -o build/test_kernel_inline && ./build/test_kernel_inline
	./build/gpucc --arch=D --kbuild -O2 -mcmodel=kernel -mno-sse -DNEGATIVE=1 -c tests/kernel_inline.c -o build/test_kernel_bad.o
	nm -u build/test_kernel_bad.o | grep -w invalid_mask
	python3 -B tests/kbuild_parallel.py

clean:
	rm -f build/*.o build/gpucc build/gpucc-client build/test_*

.PHONY: all test test-o2 clean
