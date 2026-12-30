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

**gpucc compiles C on the GPU and produces x86-64 code for the CPU.** It targets C99 with selected GNU extensions. The default backend, Arch D, builds an intermediate representation (IR) and optimizes it on the GPU. The native path can emit ELF64 objects directly. The [Linux adapter](docs/linux-kernel.md) instead accepts GCC-preprocessed input and uses GNU `as` to assemble each translation unit.

> [!WARNING]
> gpucc is experimental. Check compiler diagnostics and run the resulting program against a reference before relying on its output. Some unsupported compiler flags are ignored.

## Quickstart

Use x86-64 Linux with an NVIDIA GPU, the CUDA Toolkit (`nvcc`), Make, GCC and GNU binutils. Run these examples from the repository root. They use sources already in the repository.

```sh
make -j"$(nproc)"
./build/gpucc tests/c99_torture.c -lm -o build/c99
./build/c99

./build/gpucc --arch=D -O2 --profile tests/opt_simd.c -o build/opt-simd
./build/opt-simd
```

The Makefile detects the GPU architecture when building the compiler. That is separate from `gpucc -O2`, which changes the **generated x86-64 code**. The driver invokes the host `cc` to link executables.

### Choose an optimization level

| Option | Behavior |
|---|---|
| No optimization flag, `-O0` or `-O1` | Favor compilation speed. Arch D still applies local simplifications and loop-weighted register allocation. |
| `-O2` | Favor runtime speed. Arch D can inline small functions, analyze control flow and register liveness, combine memory operations and vectorize eligible loops with SSE2. This may use more compilation time and GPU memory. |

The last of these flags wins. `-O2` requires Arch D, which is selected by default. These levels do not promise GCC-equivalent optimization. The [architecture guide](docs/architecture.md) explains which code is eligible and when the optimizer leaves it alone.

### Objects, archives and repeated builds

Use `-c -o` for a single object and `--outdir` for a directory of objects. Duplicate source basenames get an input-index prefix in the output directory.

```sh
./build/gpucc -O2 -c tests/opt_packed.c -o build/packed.o
./build/gpucc -O2 --outdir build/objects tests/opt_packed.c tests/opt_simd.c
```

For a project, put one source path per line in `sources.txt`. Paths are relative to the invocation directory, not the list file. Pass flags separately. For example, with a list of library sources:

```sh
./build/gpucc -O2 -Iinclude --batch-size 32 --emit-archive build/libproject.a @sources.txt
```

- `--batch-size` limits translation units (TUs) per GPU wave **within one invocation**. Reduce it if a large input set exhausts memory.
- `--profile` reports compiler stages. It does not measure the linked program or the entire build. See [interpreting measurements](docs/benchmarks.md).
- [Daemon mode](docs/daemon.md) reuses the CUDA context and eligible input state across invocations. It accepts the same optimization flags.

## Regression tests

| Target | Coverage |
|---|---|
| `make test` | C99, kernel language extensions and GNU inline assembly on the default path. |
| `make test-o2` | Those suites under `-O2`, plus [IR and call boundaries](tests/opt_o2.c), [packed operations](tests/opt_packed.c), [SIMD and overlap](tests/opt_simd.c), [kernel inlining](tests/kernel_inline.c) and [parallel Kbuild requests](tests/kbuild_parallel.py). |

The parallel test needs Python 3. It uses temporary inputs and a private daemon, not a kernel tree. The kernel inlining test also checks that an invalid argument leaves a diagnostic symbol unresolved. Neither suite boots a kernel.

## Building Linux

The [Kbuild guide](docs/linux-kernel.md) covers fresh and incremental builds with [`scripts/gpucc-kbuild.py`](scripts/gpucc-kbuild.py). Compatible Make jobs share GPU work, but each job assembles and publishes its own object. The adapter does not retry failed kernel C compilations with GCC.

**Fastest measured complete build: 56.58 s** for Linux 6.18.71 x86-64 `defconfig`, including the boot image and modules. This is a single [end-to-end measurement](docs/benchmarks.md#linux-full-build), not a boot result. The [QEMU demonstration](demo/README.md) uses Linux 6.12.6 and a different build procedure.

## How it works

```mermaid
flowchart LR
    C["C sources and headers"] --> PP["GPU preprocessor"]
    K["Kbuild C job"] --> CPP["GCC preprocessor"]
    PP --> FE["GPU lexer, index and declarations"]
    CPP --> FE
    FE --> D["Arch D: parse, optimize and allocate registers"]
    D --> ELF["Native: GPU x86-64 and ELF"]
    D --> GAS["Kbuild: assembly per TU"]
    ELF --> OBJ["Object files"]
    GAS --> AS["GNU as"] --> OBJ
```

The diagram shows the usual paths. Native functions with complex inline assembly may also need host assembly and an object merge. The native compiler has been used with SQLite, FFmpeg C sources, zlib, Lua, zstd and mbedTLS. Those workloads exercise different paths from a complete Kbuild run.

## Documentation

- [Architecture](docs/architecture.md) — native and preprocessed input, Arch D passes, output paths and source map.
- [Daemon mode](docs/daemon.md) — client lifecycle, cache validity, batching and troubleshooting.
- [Building Linux](docs/linux-kernel.md) — toolchain responsibilities, diagnostics, incremental builds and the earlier boot demo.
- [Benchmarks](docs/benchmarks.md) — measurement boundaries, batch statistics and generated-code comparisons.

## Current limitations

Language support and diagnostics are incomplete. Arch A, B and C are experimental backends, not substitutes for Arch D in Kbuild. CUDA is required, and assembling some code and linking executables still require host tools. Read the [Kbuild compatibility notes](docs/linux-kernel.md#toolchain-boundaries) before using kernel compile-time checks as evidence of correctness.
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

## License

[MIT](LICENSE)
