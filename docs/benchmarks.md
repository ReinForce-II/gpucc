# Measuring gpucc

## Linux full build

The fastest complete build of **Linux 6.18.71, x86-64 `defconfig`** took **56.58 seconds** for `bzImage modules` with `-j64`. All measurements below describe that one run. This is the minimum observed wall time, not a median or a recommendation to use 64 jobs on every system.

### Hardware and toolchain

| Component | Configuration |
|---|---|
| Host CPU | Intel Core Ultra 7 265K, 20 logical CPUs available to Make |
| GPU | One NVIDIA GeForce RTX 4090, compute capability 8.9 |
| Compiler | gpucc Arch D, CUDA Toolkit 13.0 |
| Host tools | GCC 13.3.0 for preprocessing and companion targets; GNU assembler 2.42 |

The [default Kbuild adapter](linux-kernel.md#toolchain-boundaries) ran with a fresh output directory and a new daemon. Of the 2,890 C objects compiled by gpucc, 2,868 belonged to the kernel and 22 to modules. The build produced `vmlinux` (89.59 MiB), `bzImage` (20.24 MiB) and nine modules. This configuration was not boot-tested.

### Where the build time went

The timer covered the entire Make invocation, including host preprocessing, assembly, linking and image packaging. The archive `vmlinux.a` was ready after 33.85 s. The remaining **22.73 s (40.2%)** included the relocatable link, object checks, module work, symbol generation and compression.

| Build interval | Elapsed (s) | Share of wall time |
|---|---:|---:|
| Make start to first kernel or module C object | 3.13 | 5.5% |
| First to last C object before `vmlinux.a` | 30.50 | 53.9% |
| Last pre-archive C object to `vmlinux.a` | 0.22 | 0.4% |
| Relocatable link and object checks through `vmlinux.o` | 8.50 | 15.0% |
| MODPOST through `Module.symvers` | 0.37 | 0.7% |
| Module and generated code through `version-timestamp.o` | 1.19 | 2.1% |
| First temporary link and kallsyms pass | 3.91 | 6.9% |
| Second temporary link and kallsyms pass | 3.85 | 6.8% |
| Final link and processing through `vmlinux` | 1.61 | 2.8% |
| Binary extraction | 0.22 | 0.4% |
| Gzip compression | 2.98 | 5.3% |
| Final image packaging through Make exit | 0.11 | 0.2% |

Wall time was measured with a monotonic clock. The intervals are estimates from output file timestamps, not timers around individual tools. Parallel work can overlap within each interval. The main C interval spans 2,878 pre-archive objects; another 12 C objects finished after the archive. Rounding can affect totals.

### Repeating the measurement

1. Follow the [fresh build procedure](linux-kernel.md#fresh-build). Set `JOBS=64` to match this sample. Keep the kernel release, configuration, adapter and targets fixed. Use a new output directory and socket for every independent run.
2. Use the default GCC preprocessing path. Unset `GPUCC_KEEP_ASM`. Set `GPUCC_KBUILD_AUDIT` and `GPUCC_KBUILD_STATS` to private, distinct output files before starting the daemon if you need the coverage and batch breakdown below.
3. Time only the final Make invocation for `bzImage modules`. Include automatic daemon startup and wait for Make to finish. Do not include the compiler build, `defconfig`, post-build inspection or daemon shutdown. A fresh output directory does not imply a cold operating-system file cache.
4. Check the exit status, image and module files. Count distinct successful `core` output paths, not all compiler invocations: probes, assembly and separate images have their own roles. Do not equate a built image with a boot test.

## Batch statistics

The [daemon](daemon.md) processed 7.74 GiB of preprocessed input in 205 batches, averaging 14.10 translation units (TUs) per batch. **164 batches were full**: 80% of batches and 90.8% of TUs. The 16-TU limit concerns the request queue, not GPU occupancy or Make parallelism.

### Service time by stage

The daemon spent 31.32 s servicing batches. Declaration analysis and optimization with register allocation accounted for **66.3% of service time**. This is not a percentage of end-to-end build time.

| CSV column | Stage | Sum (s) | Share of service | Median per batch (ms) | P95 per batch (ms) |
|---|---|---:|---:|---:|---:|
| 4 | Input reading and staging | 2.623 | 8.4% | 12.48 | 21.52 |
| 5 | Lexing and structural indexing | 0.505 | 1.6% | 1.90 | 6.02 |
| 6 | Declaration analysis | 9.059 | 28.9% | 38.55 | 79.47 |
| 7 | IR generation and inlining | 3.917 | 12.5% | 15.07 | 45.84 |
| 8 | Optimization and register allocation | 11.719 | 37.4% | 48.08 | 135.02 |
| 9 | Assembly packing and device-to-host transfer | 0.829 | 2.6% | 3.60 | 11.57 |
| Residual | Other service time | 2.667 | 8.5% | 11.36 | 24.65 |
| 10 | Total service | 31.318 | 100.0% | 137.91 | 285.33 |

`GPUCC_KBUILD_STATS` appends one headerless CSV row per batch. Columns 1 and 2 are TU count and input buffer bytes. Column 3 is queue wait. Columns 4–10 are durations in milliseconds. The residual is column 10 minus the sum of columns 4–9; it is not a separate CSV field. Percentiles use the 205 batch observations with equal weight and the exclusive quantile method. Stage percentiles are not additive.

### Waiting and throughput

- **Queue wait:** the first request in each batch waited a median of 314.53 ms and a P95 of 626.29 ms before service began. This includes time behind earlier work. It is neither a per-TU latency distribution nor GPU execution time.
- **Daemon throughput:** 92.28 TUs/s, dividing the TU count by summed service time. This excludes queue wait, GCC preprocessing, client-side assembly and publication of the final object.
- **Whole-build rate:** 51.08 gpucc C objects/s, dividing the same count by the full Make wall time. Batch service overlaps other jobs and is already inside that interval. Do not add it to the build time.

## Native compiler profiling

For a standalone compile, add `--profile`. Here the input is a repository regression test; compiling it is not a kernel build or a runtime benchmark.

```sh
./build/gpucc --arch=D -O2 --profile -c tests/opt_packed.c -o build/profile.o
```

The header identifies the backend, TU and wave counts and active modes such as `[O2]`, `[Daemon]` and `[Multi-PCH]`. On Arch D, compare `ParseIR` and `OptRA` separately from `Lower` and `ELF`. `GPU_Total` sums selected pipeline stages. `Wall_Total` covers the compiler's internal interval, not process startup, IPC and final executable linking. Measure the invoking process for user-visible latency. Separate cold runs from requests to an already running daemon.

## Generated code and other workloads

To compare **program execution** rather than compilation, build the same input with and without `-O2`, link it with the same libraries, and verify results against a reference before timing. Keep the input and timing loop fixed. Do not use compile profiles to infer the speed of the generated binary.

The repository also has [source acquisition](../scripts/fetch_benchmarks.sh), [compile-time](../scripts/bench.py) and [generated-code](../scripts/bench_runtime.py) scripts for separate workloads such as zlib, Lua, zstd, mbedTLS and SQLite. They are not the harness for the result above. The older Linux workload assumes prepared trees and external boot helpers. The runtime script's native Arch D mode does not pass `-O2`. The [QEMU demo](../demo/README.md) uses a different kernel version and build boundary.
