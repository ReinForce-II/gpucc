# Architecture

The compiler runs on an NVIDIA GPU and targets x86-64 Linux. A **translation unit (TU)** is one C input with its included declarations. A **wave** is a group of TUs admitted to the GPU together. A function is the scheduling unit for much of Arch D, not a separate process or object file.

## Two ways into the compiler

| | Native compiler | Default parallel Kbuild adapter |
|---|---|---|
| Input | C files, include paths, macros and forced includes | One already-preprocessed C file per Make job |
| Preprocessing | Host discovers files; GPU expands directives and macros | GCC preprocesses with the job's original include and define context |
| Grouping | The driver splits one input list into waves | The daemon groups compatible requests from different Make jobs |
| Reuse | Validated file snapshots and optional shared header state | Exact preprocessed declaration prefixes for eligible large inputs |
| Output | GPU ELF64 objects, optionally merged with host-assembled code | One assembly unit per TU, assembled by the originating job |

Both paths use the GPU lexer, structural index and declaration machinery. The [Kbuild driver](../scripts/gpucc-kbuild.py) is responsible for choosing the correct tool for each target; it does not send host tools or separate boot images through the ordinary kernel C pipeline.

## Frontend and shared state

### Native source

1. [The host VFS](../src/host_vfs.hpp) discovers reachable headers, recognizes include guards and deduplicates files. The uploaded file data can serve multiple waves.
2. [The GPU preprocessor](../src/gpu_preprocess.cuh) indexes directives, builds shared macro data and expands each TU with its own state. For Arch D requests with at least 16 inputs, the driver can select common header prefixes for Multi-PCH. A TU gets private state derived from the matching precompiled header, not another TU's mutable symbol table.
3. A resident daemon can also reuse a validated file snapshot across requests. These checks include compiler options and file and directory metadata. [Daemon mode](daemon.md) describes when to expect a miss.

### Preprocessed Kbuild input

The daemon reads the individual files into a staging buffer and keeps TU boundaries. It preserves packing directives and masks other pragma lines before tokenization. [`gpu_run_preprocessed`](../src/frontend.cu) starts at lexing, so a Kbuild batch does not run the native preprocessor again.

For eligible large TUs, [declaration checkpoints](../src/gpu_decl_cache.cuh) reuse work up to a complete top-level declaration. A hit requires compatible flags and capacity, matching token and byte counts, and equality of the **entire prefix**. A path or hash match alone is insufficient. Restore rebases offsets, symbol and type data, queued work and packing state into the receiving TU. The suffix is parsed normally. An unsafe boundary or nonmatching prefix takes the regular declaration path.

### Common token stream

The [DFA lexer](../src/gpu_lexer.cuh) represents each chunk's effect on nine lexical states as a composable transformation. A parallel prefix scan determines the initial state of every chunk, including chunks inside comments or strings. Tokenization produces a structure-of-arrays stream. The [brace indexer](../src/gpu_struct_index.cuh) pairs braces by TU and depth so declaration analysis can skip a body and schedule it independently.

## Backend selection

| Option | Unit of work | Code generation |
|---|---|---|
| `--arch=A` | One CUDA thread per TU | Direct |
| `--arch=B` | One block per TU | Direct |
| `--arch=C` | Function jobs | Direct |
| `--arch=D` (default) | Function jobs and cooperative warps | IR, optimization, register allocation and lowering |

[A, B and C](../src/arch_abc.cu) are alternative scheduling designs. [Arch D](../src/arch_d.cu) is required for `-O2` and `--kbuild`. The latter also requires `-c`. Kernel ABI selection and the optimization level are independent. On the native path `-O2` defines `__OPTIMIZE__` and omits the kernel model’s default `__NO_INLINE__` definition. The [Kbuild adapter](linux-kernel.md#toolchain-boundaries) intentionally uses a different preprocessing policy.

## Arch D pipeline

### Declarations and reachability

[Declaration analysis](../src/gpu_decl_pass.cuh) builds the [type and symbol pools](../src/gpu_types.cuh), data initializers, section information and function jobs. A reachability walk can avoid parsing unreferenced private functions. Later analysis of the emitted IR accounts for calls and address references that remain after inlining.

### Parsing and inlining

[The function parser](../src/gpu_func_codegen.cuh) records compact, 16-byte [IR operations](../src/gpu_ir_defs.cuh). The default path can split large switch bodies or share identical work across TUs where eligible. `-O2` uses the full parser with private IR storage for each function. It disables those sharing and splitting strategies so one caller can grow without changing another function.

[Call analysis](../src/gpu_ir_calls.cuh) and [IR transformations](../src/gpu_ir_o2.cuh) work with already evaluated arguments. Bounded, bottom-up inlining checks the call sequence, frame layout, control flow, attributes and available space. Calls that cannot be expanded safely remain calls. Keeping an addressable definition is independent of optimizing a direct call to it.

### Optimization and allocation

The default [IR pass](../src/gpu_ir.cuh) simplifies local instruction sequences and promotes frequently used frame slots using loop weights. The [O2 optimizer](../src/gpu_opt.cu) additionally uses warp-cooperative control-flow analysis, register and flag liveness, interference analysis and register assignment. Small jobs use warp-local working space. Larger jobs and eligible overflows use a separate worker queue; a failed speculative transformation does not replace the original IR.

- [Byte operations](../src/gpu_opt_bytes.cuh) combine eligible adjacent transfers without assuming that overlapping inputs are independent.
- [SSE2 selection](../src/gpu_opt_vec.cuh) handles eligible scalar and packed operations, including loop bodies with a scalar remainder. This is not a promise that every loop vectorizes.
- [Switch specialization](../src/gpu_opt_states.cuh) uses proven incoming values rather than changing the shared dispatcher for all callers.
- Inline assembly constrains optimization. Recognized straight-line templates carry a register mask; unknown effects prevent transformations that need stronger guarantees.

Kbuild adds [kernel-specific analysis](../src/gpu_kernel.cu) for private wrappers, [constant expressions](../src/gpu_kernel_const.cuh), [value ranges](../src/gpu_kernel_ranges.cuh), [user-access control flow](../src/gpu_kernel_access.cu) and [instrumentation annotations](../src/gpu_kernel_annotations.cuh). Kernel code generation must preserve references, section boundaries and assembly labels that a standalone application may not use.

### Object emission

**Native:** [x86-64 lowering](../src/gpu_x86_enc.cuh) encodes instructions and relocations; [the ELF writer](../src/gpu_elf.cuh) builds relocatable objects. Functions requiring host assembly can use the [in-process assembler](../src/host_mini_x86_asm.hpp) or GNU `as`. The [ELF merger](../src/host_elf_merge.hpp) combines those fragments with the GPU object. Native output can be individual objects or a GNU archive. For an executable, the driver runs the host `cc` after compilation.

**Parallel Kbuild:** the non-PCH Kbuild path bypasses the normal machine-code and ELF stages. [GPU packing](../src/gpu_gas_pack.cu) transfers the IR, data and symbol information needed by the [assembly emitter](../src/host_asm_emit.cu). Top-level assembly, inline labels and generated code share one assembler namespace per TU. The client runs GNU `as`, and the adapter publishes that job's outputs after success.

## Where to start reading

- [Driver](../src/main.cu) and [compiler API](../src/compiler_api.hpp): option parsing, wave scheduling, timing boundaries and result ownership.
- [Client](../src/gpucc_client.c) and [Kbuild queue](../src/kbuild_queue.hpp): request framing, compatibility, backpressure and replies.
- [Tests](../README.md#regression-tests): observable behavior at IR, ABI and request boundaries. See [measurements](benchmarks.md) for the difference between a wave time and full build time.
