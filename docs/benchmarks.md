# Measuring gpucc

## Linux full build

The fastest complete run built **Linux 6.18.71, x86-64 `defconfig`**, with `-j64` in **56.58 seconds**. The targets were `bzImage modules`. All figures below come from that single run. This is the minimum observed wall time, not a median, a portable job-count recommendation or a comparison with another compiler.

The run used a fresh output directory and a new daemon with the [default Kbuild adapter](linux-kernel.md#toolchain-boundaries). It measured the whole toolchain, including host preprocessing, assembly and linking, not just GPU kernels. The audit covered 2,890 kernel and module C objects. The build produced `vmlinux`, the compressed boot image and nine modules. No boot was attempted for this configuration.

| Portion of the same build | Elapsed time |
|---|---:|
| Make startup through the `vmlinux.a` archive | 33.85 s |
| After the archive through Make exit | 22.73 s |

The total is elapsed time from a monotonic clock. The archive boundary is an estimate from the output timestamp. The second interval includes object checks, linking, module work, symbol generation, compression and packaging. It is not all GPU compilation.

### Repeating the measurement

1. Follow the [fresh build procedure](linux-kernel.md#fresh-build). Set `JOBS=64` to match this sample. Keep the kernel release, configuration, adapter and targets fixed. Use a new output directory and socket for every independent run.
2. Use the default GCC preprocessing path. Unset `GPUCC_KEEP_ASM`. Set `GPUCC_KBUILD_AUDIT` and `GPUCC_KBUILD_STATS` to private, distinct output files before starting the daemon if you need the coverage and batch breakdown below.
3. Time only the final Make invocation for `bzImage modules`. Include automatic daemon startup and wait for Make to finish. Do not include the compiler build, `defconfig`, post-build inspection or daemon shutdown. A fresh output directory does not imply a cold operating-system file cache.
4. Check the exit status, image and module files. Count distinct successful `core` output paths, not all compiler invocations: probes, assembly and separate images have their own roles. Do not equate a built image with a boot test.

## Batch statistics

The measured run sent **2,890 TUs in 205 batches**, averaging 14.10 TUs per batch. 164 batches reached the 16-job limit. Make job count, batch width and GPU occupancy are different quantities.

The [daemon](daemon.md) appends a headerless CSV record for each preprocessed Kbuild batch. Columns are listed in file order. Duration columns are in milliseconds.

| Column | Meaning |
|---:|---|
| 1 | TU count |
| 2 | Input buffer size in bytes |
| 3 | Wait from the **first** request's arrival until batch processing starts |
| 4 | Read and stage input |
| 5 | Lexer and structural index |
| 6 | Declaration analysis |
| 7 | Parse to IR, including inlining work |
| 8 | Optimization and register allocation |
| 9 | Compact assembly packing and device-to-host transfer |
| 10 | Elapsed batch service time, excluding queue wait |

Column 10 summed to **31.32 s**. Within those batches, declaration analysis accounted for 9.06 s and optimization and allocation for 11.72 s. Service time includes work not listed separately in columns 4–9. It excludes the GCC preprocessing step, client-side assembly and publication of the final object. Batch service overlaps other Make jobs; **do not add it to wall time**. Column 3 is neither a per-TU wait distribution nor time spent executing on the GPU.

## Native compiler profiling

For a standalone compile, add `--profile`. Here the input is a repository regression test; compiling it is not a kernel build or a runtime benchmark.

```sh
./build/gpucc --arch=D -O2 --profile -c tests/opt_packed.c -o build/profile.o
```

The header identifies the backend, TU and wave counts and active modes such as `[O2]`, `[Daemon]` and `[Multi-PCH]`. On Arch D, compare `ParseIR` and `OptRA` separately from `Lower` and `ELF`. `GPU_Total` sums selected pipeline stages. `Wall_Total` covers the compiler's internal interval, not process startup, IPC and final executable linking. Measure the invoking process for user-visible latency. Separate cold runs from requests to an already running daemon.

## Generated code and other workloads

To compare **program execution** rather than compilation, build the same input with and without `-O2`, link it with the same libraries, and verify results against a reference before timing. Keep the input and timing loop fixed. Do not use compile profiles to infer the speed of the generated binary.

The repository also has [source acquisition](../scripts/fetch_benchmarks.sh), [compile-time](../scripts/bench.py) and [generated-code](../scripts/bench_runtime.py) scripts for separate workloads such as zlib, Lua, zstd, mbedTLS and SQLite. They are not the harness for the result above. The older Linux workload assumes prepared trees and external boot helpers. The runtime script's native Arch D mode does not pass `-O2`. The [QEMU demo](../demo/README.md) uses a different kernel version and build boundary.
