# Building Linux with gpucc

## Linux 6.18.71, x86-64 defconfig

Use an unmodified Linux source tree and a fresh output directory for each compiler and preprocessing mode. Install the usual x86-64 kernel build prerequisites in addition to the [gpucc requirements](../README.md#quickstart). The adapter also needs Python 3, GCC and GNU binutils.

Run from the gpucc repository. Set `LINUX` to the absolute path of the kernel source tree and `OUT` to a short, absolute output path. Kbuild uses a Unix socket inside `OUT`. Set `JOBS` to a positive integer to override the default parallelism.

```sh
(
    set -eu
    : "${LINUX:?Set LINUX to the kernel source directory}"
    : "${OUT:?Set OUT to a fresh output directory}"
    jobs=${JOBS:-$(nproc)}
    make -j"$jobs"
    mkdir -p "$OUT"
    export GPUCC_KBUILD_SOCK="$OUT/gpucc.sock"
    cc="$PWD/scripts/gpucc-kbuild.py"
    trap 'if [ -S "$GPUCC_KBUILD_SOCK" ]; then ./build/gpucc-client --daemon-sock "$GPUCC_KBUILD_SOCK" --daemon-stop; fi' EXIT
    make -C "$LINUX" O="$OUT" CC="$cc" defconfig
    make -C "$LINUX" O="$OUT" CC="$cc" -j"$jobs" bzImage modules
)
```

For an incremental build, reuse `OUT` and the same `CC` and skip `defconfig`. The client starts the daemon on demand. The exit trap stops only the daemon for this output directory. Stop it before replacing the compiler.

The [full build result](../README.md#building-linux) measures the last Make invocation only. It includes daemon startup, preprocessing, compilation, assembly, linking and image packaging. It excludes building gpucc, generating the configuration and stopping the daemon. The reported time is the shortest complete run, not a sum of the fastest individual stages.

### Parallel builds and diagnostics

Set `GPUCC_KBUILD_AUDIT` to a private file to record each object, source, toolchain role and exit status. Audit records and dependency files may contain local paths; do not publish them as benchmark data.

The default adapter batches compatible preprocessed C jobs when make runs in
parallel. Each job still waits for its own assembler and publishes its object
only on success. A single incremental request does not wait to fill a batch.
Set `GPUCC_KBUILD_STATS` to a CSV path **before starting the daemon** for
one row per batch: TU count, input bytes, then queue wait, input read, lex
and index, declarations, IR generation, optimization, packing and transfer,
and total service time in milliseconds. The total excludes GCC preprocessing,
queue wait, assembly and the final write. Native CPP and `GPUCC_KEEP_ASM` use
the ordinary single-job path.

### Toolchain boundaries

- Kernel and module C (including generated C): GCC preprocessing and dependency
  files, Arch D code generation on the GPU, GNU as for the complete assembly
  unit. A failed gpucc compile fails the target. There is no GCC C fallback.
- GCC handles configuration probes, host tools, hand-written assembly and
  dedicated boot, decompressor, EFI stub, real-mode, purgatory and vDSO images.
  Kbuild's compiler identity reflects the GCC probe toolchain. Use the audit,
  not that version banner, to establish object provenance.
- The adapter uses the kernel's documented `-U__OPTIMIZE__` preprocessing path
  for compilers without GCC's compile-time assertion elimination. This disables
  the kernel's conditional `__compiletime_assert` checks, not gpucc `-O2`.
  The optional native preprocessor is not the validated path.
- For faster preprocessing the adapter omits GCC's macro expansion backtraces
  on kernel and module C by default. Errors still fail the target. Pass
  `KCFLAGS=-ftrack-macro-expansion=2` to make for detailed macro diagnostics.
- Build outputs are `$OUT/vmlinux`, `$OUT/arch/x86/boot/bzImage` and the modules
  listed in `$OUT/modules.order`. A successful build does not establish boot
  compatibility. The QEMU result below is for a different kernel.

## Booting Linux 6.12.6 Compiled on GPU

`gpucc` compiles **100% of the C translation units** in both a minimal uniprocessor (695 C files) and an expanded SMP (1,648 C files, 1.46M LOC) Linux 6.12.6 `x86_64` kernel, links `vmlinux`, and boots cleanly in QEMU.

---

## Kernel Features Implemented on GPU

- **Kernel ABI & Code Model**: `-mcmodel=kernel` (`R_X86_64_32S`), `-mno-sse` / `-mno-mmx` / `-mno-red-zone`, `-funsigned-char`, `-nostdinc`, `-include`, and `%gs:` / `%fs:` per-CPU segment addressing.
- **ELF Sections & Linkage**: `__attribute__((section("...")))` (including concatenated string literals like `".initcall" "6" ".init"`), custom section flags, `__attribute__((weak))`, `__attribute__((alias("...")))`, and native GPU `EXPORT_SYMBOL` emission.
- **C11 & GNU Extensions**: `_Generic`, `__auto_type`, `__int128` / `cmpxchg16b`, `#pragma pack`, `__builtin_constant_p`, `__builtin_types_compatible_p`, `__builtin_choose_expr`, `__builtin_expect`, bit-manipulation builtins, compile-time dead-branch elimination, `__attribute__((cleanup(fn)))` (for Linux 6.12 `guard()` / `scoped_guard()`), and flexible-array-member initializers.
- **GNU Extended Inline Assembly**: `asm`, `asm volatile`, `asm goto` (with `%l[label]` targets), full constraint/modifier support (`+`, `=@cc*`, tied operands, `%b0`/`%w0`/`%k0`/`%q0`/`%c0`/`%P0`), local explicit register variables, and GPU-side constant-propagating inlining for macros like `static_cpu_has`, `get_user`/`put_user`, `alternative`, and `BUILD_BUG_ON`.

---

## Exact Accounting

- **C translation units**: **100%** (`1,648 / 1,648` for SMP; `695 / 695` for UP) are compiled by `gpucc` with **0 GCC C objects**.
- **Hand-written `.S` assembly**: The kernel's hand-written `.S` assembly files and the outer 16-bit real-mode `bzImage` setup/decompressor wrapper are assembled/built by Kbuild around the `gpucc`-compiled `vmlinux`.
- **Inline-asm hybrid merge**: ~92% of kernel functions emit x86-64 machine code and ELF64 directly on the GPU. The remaining ~8% containing complex directive/label inline `asm` (e.g., `.altinstructions`, `__ex_table`, `.static_call.text`) are compacted on GPU into tiny slices, assembled in-process on the host via `src/host_mini_x86_asm.hpp` (no external assembler processes for those functions), and merged into the GPU ELF64 `.o` in memory (`src/host_elf_merge.hpp`).

---

## QEMU boot verification for Linux 6.12.6

The expanded SMP configuration booted with two virtual CPUs. The guest detected PCI and VirtIO devices, brought up networking, passed a loopback ping check, and verified a file in tmpfs. This check covers the older configuration only.

---

## Native batch example for Linux 6.12.6

This is the native compiler path, not the Kbuild command measured above. Set `K` to the prepared kernel tree and `OBJDIR` to the object output directory. Supply the C source list in `linux_cfiles.txt`.

```bash
./build/gpucc --profile --batch-size 600 --outdir "$OBJDIR" \
  -mcmodel=kernel -mno-sse -mno-red-zone -funsigned-char -nostdinc \
  -I"$K/arch/x86/include" -I"$K/arch/x86/include/generated" -I"$K/include" \
  -I"$K/arch/x86/include/uapi" -I"$K/arch/x86/include/generated/uapi" \
  -I"$K/include/uapi" -I"$K/include/generated/uapi" \
  -include "$K/include/linux/compiler-version.h" \
  -include "$K/include/linux/kconfig.h" \
  -include "$K/include/linux/compiler_types.h" \
  -include "$K/include/generated/utsversion.h" \
  -D__KERNEL__ -D__GNUC__=13 -D__GNUC_MINOR__=3 -D__GNUC_PATCHLEVEL__=0 \
  '-DKBUILD_MODFILE="linux/vmlinux"' '-DKBUILD_BASENAME="vmlinux"' '-DKBUILD_MODNAME="vmlinux"' \
  @linux_cfiles.txt
```

See [demo/README.md](../demo/README.md) for the side-by-side `gcc` vs. `gpucc` + QEMU race scripts.
