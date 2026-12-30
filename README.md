<p align="center">
  <img src="assets/banner.png" alt="gpucc — compiling C at shader speed" width="100%">
</p>

<p align="center">
  <strong>An experimental C99 / GNU-C compiler with an x86-64 backend that runs on an NVIDIA GPU.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
</p>

<p align="center">
  <a href="docs/architecture.md">Architecture</a> &middot;
  <a href="docs/benchmarks.md">Benchmarks</a> &middot;
  <a href="docs/linux-kernel.md">Building Linux</a> &middot;
  <a href="docs/daemon.md">Daemon Mode</a>
</p>

---

**`gpucc`** uses CUDA to compile C to x86-64. Its native pipeline preprocesses, tokenizes and parses C on the GPU, then optimizes the IR, allocates registers and emits ELF64 objects. The host handles files, assembly that needs host support, and linking. The [Linux Kbuild adapter](docs/linux-kernel.md) uses GCC preprocessing and GNU `as` around the GPU compiler.

### What It Compiles

- **Applications and libraries:** SQLite, the C sources of FFmpeg, zlib, Lua, zstd and mbedTLS. See [benchmarks](docs/benchmarks.md) for workloads and verification methods.
- **Linux:** build a kernel image and modules through Kbuild, or run the [older QEMU boot demo](demo/README.md).

> [!WARNING]
> This is a research compiler, not a production replacement for GCC or Clang. Language coverage and diagnostics are incomplete.

---

## Quickstart

**Requirements:** x86-64 Linux, an NVIDIA GPU, the CUDA Toolkit (`nvcc`), Make, GCC and GNU binutils. The parallel Kbuild tests also need Python 3.

```bash
# Build the compiler and client. The Makefile detects the GPU architecture.
make -j"$(nproc)"

# Compile an existing C program with the default backend.
./build/gpucc hello.c -o hello

# Optimize for runtime speed on Arch D.
./build/gpucc --arch=D -O2 hello.c -o hello-opt

# Compile multiple translation units with per-stage profiling.
mkdir -p build/objs
./build/gpucc --profile --outdir build/objs -Iinclude src/*.c
```

Arch D is the default. `-O2` enables IR inlining, register allocation based on liveness, and SSE2 vectorization of eligible loops. It can increase compilation time and GPU memory use. `-O0` and `-O1` both select the default, compile-speed-oriented path. The last of these three options wins. Other backends reject `-O2`.

For repeated builds, see [Daemon Mode](docs/daemon.md).

### Regression Tests

- `make test` runs the default C99, kernel language feature and inline assembly suites.
- `make test-o2` reruns those suites with Arch D `-O2` and checks optimizer edge cases, packed operations, SIMD, kernel inlining and parallel Kbuild requests. The Kbuild tests use temporary inputs and a private daemon; they do not need a Linux source tree.

---

## How It Works

```mermaid
flowchart LR
    VFS["Host VFS<br/>(1x H2D copy)"] --> PP["GPU Preprocessor<br/>+ Multi-PCH"]
    PP --> LEX["9-State DFA<br/>Monoid Lexer"]
    LEX --> IDX["Radix-Sort<br/>Brace Indexer"]
    IDX --> DECL["GPU Decl Pass<br/>+ Dead-Code BFS"]
    DECL --> CG["GPU Parse → IR<br/>→ RegAlloc → x86-64"]
    CG --> ELF["Parallel GPU<br/>ELF64 Emitter"]
```

- **9-State DFA Monoid Lexing**: C lexical states are packed into a 64-bit finite transformation monoid and resolved across raw source bytes via parallel prefix scan, followed by shared-memory coalesced tokenization.
- **Parallel Structural Indexing**: Brace nesting depth is computed via prefix sum and matched with a radix sort, giving every thread $O(1)$ `{` ↔ `}` jumps to skip function bodies during declaration analysis.
- **Automatic Multi-PCH in VRAM**: Common header closures (like Linux kernel headers) are preprocessed and declaration-parsed once and cloned across translation units on GPU.
- **Function parallelism**: GPU workers process independent functions. The default path can split large switch statements across workers. With `-O2`, each function owns its IR while a warp cooperates on optimization and register allocation.

For the full pipeline breakdown and the four explored GPU architectures (`--arch=A|B|C|D`), see [docs/architecture.md](docs/architecture.md).

---

## Building Linux

The [Kbuild adapter](scripts/gpucc-kbuild.py) groups compatible C compilations for the GPU. Each Make job gets its own diagnostics, dependency file and object. See the [Linux build guide](docs/linux-kernel.md) for setup, toolchain boundaries and limitations.

**Fastest measured full build** (single run, fresh output directory):

| Kernel | Configuration | Targets | Make jobs | GPU-compiled C objects | Modules | Wall time |
|---|---|---|---:|---:|---:|---:|
| Linux 6.18.71 | x86-64 defconfig | `bzImage modules` | 64 | 2,890 | 9 | **56.58 s** |

Timing excludes configuration and includes linking and image compression. This is a build result, not a boot test. The [QEMU demo](demo/README.md) booted a different kernel, Linux 6.12.6.

---

## Current Limitations

- **Optimization levels:** gpucc levels are not equivalent to GCC levels. `-O2` is available only on Arch D.
- **Diagnostics:** some invalid programs lack precise source locations or recovery.
- **Assembly and linking:** the native path can use host assembly for complex inline assembly. Kbuild uses GNU `as` for the entire translation unit. Linking runs on the host.
- **CUDA only:** the compiler requires an NVIDIA GPU.

---

## Roadmap

- [ ] **Full C99 compliance**. Close remaining edge cases in preprocessor, types, and ABI lowering
- [ ] **Broader C standards**. Fuller C11, C17, and C23 support
- [ ] **Optimizer coverage**. Extend inlining and vectorization to more control-flow and memory-access patterns
- [ ] **GPU-native linking**. Move symbol resolution and ELF linking onto the GPU alongside compilation
- [ ] **Debug symbols**. DWARF (`-g`) emission for `gdb` / profiling
- [ ] **Better diagnostics**. Source-mapped error messages, warnings, and recovery
- [ ] **Wider GPU support & tuning**. Optimize across more NVIDIA architectures, and explore AMD GPU support (HIP / ROCm)
- [ ] **Expanded test suite**. Broader C conformance tests, fuzzing, and automated regression checks
- [ ] **C++ support**. Exploratory frontend/IR work for a practical C++ subset

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — GPU frontend/backend pipeline, Multi-PCH, and repository layout
- [docs/benchmarks.md](docs/benchmarks.md) — Detailed compile-time, per-stage, and generated-binary benchmarks
- [docs/linux-kernel.md](docs/linux-kernel.md) — Parallel Kbuild for Linux 6.18.71 and the Linux 6.12.6 QEMU demo
- [docs/daemon.md](docs/daemon.md) — Resident GPU daemon & zero-CUDA `gpucc-client`

## License

[MIT](LICENSE)
