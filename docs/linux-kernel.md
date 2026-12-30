# Building Linux with gpucc

Use [`scripts/gpucc-kbuild.py`](../scripts/gpucc-kbuild.py) as Kbuild's `CC` for **Linux 6.18.71, x86-64 defconfig**. This path builds a boot image and modules. A separate [Linux 6.12.6 demonstration](#earlier-qemu-demonstration) tested booting a different configuration.

## Fresh build

Start at the gpucc repository root. In addition to the [compiler prerequisites](../README.md#quickstart), install Python 3 and the normal build prerequisites for your kernel configuration. GNU `as` and GCC must be available to the adapter. Use an unmodified kernel tree and a distinct, empty output directory for each compiler and preprocessing mode.

| Variable | Set before running the example |
|---|---|
| `LINUX` | Absolute path to the kernel sources. |
| `OUT` | Short, absolute output path for this build only. The daemon socket must fit in a Unix socket address. |
| `JOBS` | Optional positive Make job count. The example defaults to the number of available processors. This is not the number of TUs per GPU batch. |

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

The client starts the daemon on demand. The subshell stops it on exit. The build products are `vmlinux`, `arch/x86/boot/bzImage` and the modules identified by `modules.order` under `OUT`. The [measurement guide](benchmarks.md#linux-full-build) explains what was timed.

### Incremental builds

Reuse the same output directory, adapter and preprocessing settings. Repeat the build block **without the `defconfig` step** to keep the existing configuration. The Make dependency files include the adapter and compiler binaries. Stop an existing daemon before replacing those binaries. Do not reuse a single socket for two independent output trees.

The adapter preprocesses each kernel C input in a private directory. It publishes the dependency file and object only after successful compilation and assembly. A failed compile returns a failure to Make rather than silently using a GCC-generated object. The [parallel regression test](../tests/kbuild_parallel.py) checks colliding basenames, different flags, repeated declarations and failed jobs without requiring a kernel checkout.

## Toolchain boundaries

| Work | Tool |
|---|---|
| Kernel and module C, including generated C | GCC preprocessing and dependency generation; Arch D parsing, optimization and code generation; GNU `as` for the complete assembly unit. |
| Toolchain probes, offset generation, host programs and handwritten assembly | Conventional host or GCC toolchain. The GCC version in Kbuild's compiler banner reflects its probes, not the origin of every object. |
| Boot and decompressor code, EFI stub, real-mode image, purgatory and dedicated vDSO builds | GCC toolchain. Kernel-side glue for these images can still be a gpucc input. |
| Object checks, linking, symbol tables, modules and image compression | Standard Kbuild tools. |

The adapter supplies `--arch=D --kbuild -c` and passes through the target's optimization and ABI options. It does not force every TU to `-O2`. The backend handles kernel-specific options such as return and indirect-branch thunks, branch protection, patchable entries and stack protection. Assembly for a TU stays together so section directives, local labels and relocations can refer to one another.

**Compile-time assertion caveat:** the default preprocessor uses `-U__OPTIMIZE__` to select the kernel path for compilers without GCC's compile-time assertion elimination. This disables conditional `__compiletime_assert` checks. It does **not** turn off gpucc's `-O2` code generation. A successful build is not evidence that those checks ran or that the kernel boots.

## Parallel builds and diagnostics

These controls are optional. Set them before the build, using absolute paths for output files because Kbuild changes working directories. Give each measured run fresh log files. Keep audit records, dependency files and retained assembly private.

| Setting | Effect |
|---|---|
| `GPUCC_KBUILD_SOCK` | Explicit socket for the adapter. The example sets it inside the subshell. Use this same socket for manual shutdown. |
| `GPUCC_KBUILD_CPP=gcc` | Default. Produces preprocessed input and enables [compatible request batching](daemon.md#two-kinds-of-batching) unless assembly retention is enabled. |
| `GPUCC_KBUILD_CPP=native` | Experimental gpucc preprocessing, with GCC still used for requested dependencies. Uses the ordinary client path. Not the measured full build. |
| `GPUCC_KBUILD_AUDIT` | Append a JSON record for each classified job, including role, compiler, preprocessing mode, source, output, working directory and exit status. For object provenance, inspect successful `core` records. |
| `GPUCC_KBUILD_STATS` | Set before starting the daemon. Append one [CSV row per preprocessed batch](benchmarks.md#batch-statistics). |
| `GPUCC_KEEP_ASM=1` | Keep assembly for inspection. This bypasses the preprocessed batch path; unset it to measure the normal path. |

For macro errors the adapter normally suppresses GCC's expansion backtrace, not the error itself. Set `KCFLAGS=-ftrack-macro-expansion=2` for a diagnostic build. If an object fails, check that job's preprocessing, gpucc and assembler diagnostics before looking at the final link.

## Earlier QEMU demonstration

The [demo scripts](../demo/README.md) use Linux 6.12.6. They compile a prepared list of C sources with the native path, then use a separate link and boot procedure. The uniprocessor configuration included 695 C files and the expanded SMP configuration included 1,648. The SMP guest booted with two virtual CPUs and exercised PCI, VirtIO, loopback networking and tmpfs. Those checks do not apply to the newer defconfig image.

### Native kernel support

- The kernel code model, disabled red zone, unsigned plain `char`, per-CPU segment addressing and explicit include environment affect C lowering and the ABI.
- Section attributes, weak and alias symbols, inline assembly constraints, `asm goto` and GNU C extensions support kernel headers and inline helpers.
- The native path can combine GPU-emitted ELF with assembled fragments. Do not use its object emission profile to describe the Kbuild adapter's full assembly path.

### Native batch example

Set `K` to the prepared kernel tree and `OBJDIR` to the object output directory. Supply the C source list in `linux_cfiles.txt`, one source path per line. The correct forced headers and flags depend on the prepared configuration.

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
