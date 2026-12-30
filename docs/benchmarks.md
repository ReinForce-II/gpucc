# Measuring gpucc

[Linux build](#linux-full-build) · [Batch throughput](#batch-statistics) · [Linux functions](#linux-object-benchmarks) · [Other projects](#other-c-projects) · [Native throughput](#native-stage-throughput)

## Linux full build

**Linux 6.18.71, x86-64 `defconfig`:** gpucc `-j64` finished `bzImage modules` in 56.58 s, versus 145.19 s for GCC `-j22`. That is **2.57× the build throughput** at these job counts, not a same-parallelism comparison. The gpucc result was the fastest observed full build, not a median. The GCC result is one run at 22 jobs, not its best across job counts.

### Hardware and toolchain

| Component | Configuration |
|---|---|
| Host CPU | Intel Core Ultra 7 265K, 20 logical CPUs available to Make |
| GPU | One NVIDIA GeForce RTX 4090, compute capability 8.9 |
| Compiler | gpucc Arch D, CUDA Toolkit 13.0 |
| Host tools | GCC 13.3.0 for preprocessing and companion targets; GNU assembler 2.42 |

### Build time and output size

Each build used a fresh output directory, a byte-identical configuration and the same Make targets. The [Kbuild adapter](linux-kernel.md#toolchain-boundaries) started a new daemon. Of the 2,890 C objects compiled by gpucc, 2,868 belonged to the kernel and 22 to modules. GCC still handled preprocessing, probes, host tools, assembly inputs and separate images. These are the standard optimized builds: both command sets specified `-O2` alone for 2,886 of those objects. Four had later overrides (two `-Os`, one `-O3` and one `-O0`); gpucc does not implement GCC's full set of optimization levels.

| Metric | GCC `-j22` | gpucc `-j64` |
|---|---:|---:|
| Make wall time (s) | 145.19 | 56.58 |
| Main C interval (s) | 124.98 | 30.50 |
| Start through `vmlinux.a` (s) | 127.91 | 33.85 |
| After `vmlinux.a` (s) | 17.29 | 22.73 |
| Core C objects per wall second | 19.90 | 51.08 |
| `vmlinux` (MiB) | 49.97 | 89.59 |
| `bzImage` (MiB) | 13.60 | 20.24 |
| Nine modules combined (KiB) | 193.12 | 288.95 |

The gpucc build reached `vmlinux.a` sooner but spent **5.44 s longer** after it. Its compressed boot image was **49% larger**. Neither image was boot-tested. The function timings below measure code from the object files, not kernel or system performance.

**Why there is no full `-O0` time:** with `KCFLAGS=-O0` both builds stopped during preparation of `arch/x86/kernel/asm-offsets.s`. This probe uses GCC in both configurations. An x86 WARN inline assembly operand failed with `impossible constraint in ‘asm’`. Neither attempt produced an image; time to failure is not build time.

### Where the gpucc build time went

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

1. Follow the [fresh build procedure](linux-kernel.md#fresh-build). Set `JOBS=64` to match the gpucc sample. For the GCC comparison use `CC=gcc` and `-j22` without the adapter. Keep the kernel release, configuration and targets fixed. Use a new output directory per run and a new socket for each gpucc daemon.
2. For gpucc, use the default GCC preprocessing path. Unset `GPUCC_KEEP_ASM`. Set `GPUCC_KBUILD_AUDIT` and `GPUCC_KBUILD_STATS` to private, distinct output files before starting the daemon if you need the coverage and batch breakdown below.
3. Time only the final Make invocation for `bzImage modules`. Include automatic daemon startup and wait for Make to finish. Do not include the compiler build, `defconfig`, post-build inspection or daemon shutdown. A fresh output directory does not imply a cold operating-system file cache.
4. Check the exit status, image and module files. Count distinct successful `core` output paths, not all compiler invocations: probes, assembly and separate images have their own roles. Do not equate a built image with a boot test.

## Batch statistics

In the `-j64` build the [daemon](daemon.md) processed 7.74 GiB of preprocessed input in 205 batches, averaging 14.10 translation units (TUs) per batch. **164 batches were full**: 80% of batches and 90.8% of TUs. The 16-TU limit concerns the request queue, not GPU occupancy or Make parallelism.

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

The first request in each batch waited a median of 314.53 ms and a P95 of 626.29 ms before service began. This includes time behind earlier work. It is neither a per-TU latency distribution nor GPU execution time.

All four rates use the **same 8,310,235,020 input bytes** (CSV column 2, summed over 205 batches). This is the preprocessed buffer, including a final newline if needed and one NUL per TU. Rates use decimal GB and MB. Divide total bytes by total time, not by the median batch duration.

| Timed interval | Time (s) | Effective input rate | Completion rate |
|---|---:|---:|---:|
| Input reading and staging (column 4) | 2.6233 | 3.17 GB/s | — |
| Lexing and structural indexing (column 5) | 0.5047 | 16.46 GB/s | — |
| Daemon service (column 10) | 31.3182 | 265.35 MB/s | 92.28 TUs/s |
| Complete Make invocation | 56.5791 | 146.88 MB/s | 51.08 gpucc C objects/s |

These measure useful input processed, **not** device memory, disk or PCIe bandwidth. Service excludes queue wait, GCC preprocessing, client-side assembly and object publication. It overlaps other build work; do not add it to Make wall time. Kbuild records lexing and indexing together and sends assembly to GNU `as`, so it has no GPU ELF emission rate.

## Linux object benchmarks

### Compiling eight objects

These separate measurements compare both optimization levels without requiring a complete `-O0` kernel. **gpucc `-O0` selects its default optimizations**; it does not turn off all optimization. The levels describe the flags each compiler received, not identical internal passes.

| Eight concurrent compiles | GCC | gpucc |
|---|---:|---:|
| `-O0`, ms | 298.01 | 125.31 |
| `-O2`, ms | 685.58 | 137.26 |

The inputs were `string`, `bitmap`, `find_bit`, `rbtree`, `interval_tree`, `csum-partial_64`, `iov_iter` and `int_sqrt`. The driver replayed their recorded Kbuild C commands against prepared headers, changing the compiler, output paths and optimization level. Times are median wall milliseconds to finish the whole group, including preprocessing and assembly but not Make, objtool or linking. Each configuration had one warm-up and eight measured groups in rotating order. gpucc reused a daemon.

At `-O0` only, both compilers used a private header for `string`, `bitmap` and `iov_iter`. It declared the WARN flags as an enum constant instead of an automatic variable. Comparing preprocessed text confirmed this declaration was the only change. The source tree and full builds did not use that workaround.

### Running the generated code

The `-O2` columns use objects from the **actual full builds**, not the separate compilation replay. The `-O0` columns use the last measured eight-object groups. Values are median **ns per operation**. Both ratio columns divide gpucc time by GCC time at the same level before rounding; **below 1 means gpucc took less time**.

| Operation | GCC -O0 | gpucc -O0 | GCC -O2 | gpucc -O2 | Ratio -O0 | Ratio -O2 |
|---|---:|---:|---:|---:|---:|---:|
| `memcmp`, equal 4 KiB | 408.813 | 308.798 | 94.078 | 94.713 | 0.755 | 1.007 |
| `memchr_inv`, zero 4 KiB | 209.521 | 187.032 | 76.126 | 50.327 | 0.893 | 0.661 |
| `strlen`, 64 B | 20.112 | 18.651 | 17.263 | 17.631 | 0.927 | 1.021 |
| `__bitmap_and`, 4,096 bits | 76.403 | 64.230 | 18.691 | 10.079 | 0.841 | 0.539 |
| `_find_next_zero_bit`, bit 13 to 4,095 | 42.736 | 49.431 | 19.625 | 19.698 | 1.157 | 1.004 |
| `rb_first` + `rb_next`, 1,023 nodes | 3542.250 | 2981.363 | 2204.885 | 2336.045 | 0.842 | 1.059 |
| `interval_tree_iter_first`, one point | 20.037 | 14.346 | 8.123 | 8.303 | 0.716 | 1.022 |
| `ip_compute_csum`, 1,500 B | 53.823 | 145.085 | 21.200 | 21.753 | 2.696 | 1.026 |
| `csum_partial`, 40 B | 3.126 | 7.788 | 1.166 | 1.370 | 2.491 | 1.175 |
| `iov_iter_alignment`, 32 segments | 78.025 | 46.580 | 32.665 | 24.674 | 0.597 | 0.755 |
| `int_sqrt`, 64-bit input | 128.606 | 139.806 | 76.860 | 17.306 | 1.087 | 0.225 |
| Geometric mean of time ratios | — | — | — | — | 1.043 | 0.796 |

At `-O2`, four of eleven paths were faster with gpucc. The large `int_sqrt` and bitmap gains outweighed smaller losses in this equally weighted mean. At `-O0`, both checksum paths took more than twice as long with gpucc. These weights do not reflect execution frequencies in a running kernel.

A user-space harness extracted the functions, their local dependencies and the common return thunk. It supplied a user-space stack guard and aborted on guard failure. It checked the linked bytes against the inputs after relocation (83 symbols, 269 relative references). Each configuration passed **8,484 checks** before timing. All four shared one call site on one pinned logical CPU. GCC `-O2` calibrated the iteration count to at least 550 µs per batch. The harness warmed up with all 24 orders and measured each order twice using `CLOCK_MONOTONIC_RAW`. A tree walk counts as one operation; point lookups and square roots cycle through 512 inputs.

## Other C projects

These **16 native projects** use the same machine and compiler versions, but not Kbuild. Compile times measure C source to object files. Execution times measure the linked CPU programs. The compiler binaries used for these comparisons did not include the extra counter output used for the stage rates.

### Compiling the projects

Times are **wall milliseconds**. GCC compiled one file per process with up to 22 concurrent jobs. Standalone gpucc compiled each project in one Arch D invocation including CUDA startup. Each standalone column is one clean object build per project, with compiler order rotated across projects. The two warm columns are different: one gpucc client request to an existing daemon, median of five builds after one warm-up per project and level. Each build used a new output directory. Timings exclude linking, test drivers and source acquisition.

| Project | TUs | GCC -O0 | gpucc -O0 | Warm -O0 | GCC -O2 | gpucc -O2 | Warm -O2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| zlib 1.3.1 | 15 | 128.0 | 758.6 | 37.9 | 247.7 | 791.2 | 202.7 |
| Lua 5.4.7 | 33 | 170.4 | 641.0 | 39.3 | 732.3 | 1012.1 | 368.9 |
| Zstd 1.5.6 | 32 | 879.0 | 693.7 | 58.4 | 3914.1 | 1830.0 | 1163.4 |
| SQLite 3.47.2 | 2 | 2251.8 | 771.5 | 77.8 | 14425.6 | 1977.1 | 1393.8 |
| LZ4 1.10.0 | 5 | 463.6 | 671.8 | 28.1 | 1367.1 | 1055.6 | 457.7 |
| cJSON 1.7.18 | 2 | 80.4 | 660.2 | 26.7 | 317.7 | 717.0 | 102.9 |
| bzip2 1.0.8 | 7 | 53.4 | 651.1 | 31.3 | 532.5 | 1132.3 | 514.4 |
| LibYAML 0.2.5 | 8 | 221.1 | 664.2 | 44.7 | 613.7 | 1230.3 | 520.1 |
| http-parser 2.9.4 | 1 | 69.2 | 596.4 | 28.6 | 317.3 | 846.0 | 297.2 |
| utf8proc 2.10.0 | 1 | 196.4 | 683.9 | 34.7 | 377.9 | 690.4 | 55.4 |
| KissFFT 131.1.0 | 5 | 34.1 | 673.4 | 27.2 | 97.0 | 661.6 | 74.5 |
| LMDB 0.9.31 | 2 | 238.7 | 641.7 | 33.7 | 1110.4 | 798.6 | 188.0 |
| libsais 2.8.3 | 4 | 224.7 | 647.3 | 24.1 | 1090.7 | 876.1 | 243.5 |
| cmark 0.31.1 | 19 | 117.2 | 667.7 | 41.7 | 515.0 | 776.2 | 163.4 |
| QOI (7de6fca1a285) | 1 | 23.0 | 576.0 | 17.8 | 60.9 | 641.2 | 47.8 |
| Duktape 2.7.0 | 1 | 1138.2 | 794.5 | 59.4 | 6272.1 | 1268.3 | 605.2 |
| Sum | 138 | 6289.0 | 10793.0 | 611.4 | 31992.1 | 16303.8 | 6398.8 |

The sum weights large builds heavily. At `-O2`, standalone gpucc took **16.30 s** in total versus **31.99 s** for GCC, but was faster on only **6 of 16** projects. SQLite alone accounted for 14.43 s of GCC's total. At `-O0`, the standalone totals were **10.79 s** for gpucc and **6.29 s** for GCC. Summing warm medians is not a timer for a single build.

All four configurations used the same C99 source lists and project definitions. Zstd excludes legacy sources and disables assembly. SQLite uses the shell and amalgamation with thread safety enabled and loadable extensions disabled. Lua excludes `luac.c`. LibYAML uses POSIX.1-2008 declarations. For libsais both compilers were given the same restrict, little-endian and prefetch feature definitions. QOI is identified by the header's SHA-256 prefix.

### Running the programs

The table shows median **wall milliseconds per process**, including startup, input, output and result checks. Ratios are gpucc / GCC elapsed time at the indicated level. Smaller is faster. The geometric mean weights each workload once, so projects with several workloads contribute more than once.

| Workload | GCC -O0 | gpucc -O0 | GCC -O2 | gpucc -O2 | Ratio -O0 | Ratio -O2 |
|---|---:|---:|---:|---:|---:|---:|
| cJSON: 12,000 parse/print cycles | 15.16 | 20.82 | 9.87 | 11.48 | 1.374 | 1.164 |
| LZ4: pattern, 8 passes | 30.34 | 65.12 | 12.72 | 12.20 | 2.146 | 0.959 |
| LZ4: source, 8 passes | 152.46 | 303.04 | 68.95 | 75.36 | 1.988 | 1.093 |
| zlib: pattern, level 6 | 49.37 | 43.11 | 16.88 | 18.77 | 0.873 | 1.112 |
| zlib: source, level 6 | 195.29 | 185.92 | 109.32 | 108.44 | 0.952 | 0.992 |
| Zstd: pattern, 4 passes | 34.05 | 80.88 | 12.79 | 13.14 | 2.376 | 1.027 |
| Zstd: source, 4 passes | 198.05 | 464.22 | 64.23 | 70.99 | 2.344 | 1.105 |
| Lua: recursive Fibonacci(30) | 67.85 | 152.17 | 34.88 | 33.85 | 2.243 | 0.971 |
| Lua: sort 75,000 integers | 32.72 | 53.79 | 19.91 | 22.42 | 1.644 | 1.126 |
| SQLite: insert and group 10,000 rows | 31.84 | 53.36 | 13.48 | 14.98 | 1.676 | 1.112 |
| SQLite: index and join 40,000 rows | 53.45 | 78.73 | 24.69 | 29.21 | 1.473 | 1.183 |
| bzip2: text round trip, level 9 | 22.98 | 34.20 | 14.77 | 18.81 | 1.488 | 1.274 |
| LibYAML: 55,000 scalar events | 10.64 | 27.91 | 6.94 | 7.97 | 2.623 | 1.149 |
| http-parser: 85,000 requests | 34.90 | 64.04 | 22.26 | 19.53 | 1.835 | 0.877 |
| utf8proc: NFC and NFKC case folding | 55.13 | 81.55 | 25.13 | 26.08 | 1.479 | 1.038 |
| KissFFT: 192 forward/inverse pairs | 38.74 | 71.93 | 9.97 | 12.99 | 1.857 | 1.303 |
| LMDB: 32,768 inserts and lookups | 19.09 | 24.97 | 12.60 | 15.09 | 1.308 | 1.198 |
| libsais: suffix array and BWT | 22.81 | 19.49 | 10.95 | 10.95 | 0.854 | 1.000 |
| cmark: Markdown to HTML | 15.81 | 20.09 | 9.66 | 10.61 | 1.271 | 1.099 |
| QOI: 1024 × 768 RGBA round trip | 13.15 | 40.33 | 7.89 | 8.15 | 3.067 | 1.033 |
| Duktape: trial division, sort and JSON | 48.95 | 151.55 | 20.82 | 25.76 | 3.096 | 1.237 |
| Geometric mean of time ratios | — | — | — | — | 1.696 | 1.092 |

Across these workloads, gpucc programs took **69.6% more time at `-O0`** and **9.2% more at `-O2`** than GCC programs by geometric mean. Optimizing helped all 21 gpucc workloads. Near-ties such as libsais at `-O2` are not evidence of a meaningful advantage.

- The harness linked the standalone objects with the same drivers and libraries for each compiler. It checked all 84 workload/configuration pairs before timing, including decompression round trips, SQL integrity checks, FFT error bounds and reference output comparisons.
- Each run used the same pinned logical CPU. After one warm-up, each workload ran 12 times per configuration, with shuffled workload order and balanced compiler order. All 1,008 measured runs returned success and matched their workload's expected output. These are not deployment latency estimates.
- LZ4, zlib and Zstd compressed and decompressed either a 4 MiB synthetic pattern or a 4 MiB source corpus on every pass. Zstd used level 3. SQLite used in-memory databases. LMDB used a fresh directory, `MDB_NOSYNC` and an aborted transaction; this does not measure durable writes.

## Native stage throughput

These independent measurements use the same GPU as the kernel build. Each native Arch D request compiled one wave with `--batch-size 32` and `--profile`. For each project and level the daemon processed one warm-up and **12 measured requests**. The table reports median rates, not peak hardware bandwidth.

| Stage | Numerator / time | Zstd -O0 | Zstd -O2 | SQLite -O0 | SQLite -O2 |
|---|---|---:|---:|---:|---:|
| DFA scan and chunk starts | PP bytes / `DFA` | 71.31 GB/s | 71.31 GB/s | 62.34 GB/s | 61.25 GB/s |
| Tokenization and classification | Tokens / `Tok` | 3.33 Gtoken/s | 3.16 Gtoken/s | 4.41 Gtoken/s | 4.63 Gtoken/s |
| Structural indexing | Tokens / `Idx` | 1.97 Gtoken/s | 1.81 Gtoken/s | 3.81 Gtoken/s | 4.26 Gtoken/s |
| GPU ELF64 layout and emission | ELF bytes / `ELF` | 15.97 GB/s | 10.22 GB/s | 15.45 GB/s | 11.39 GB/s |
| Device-to-host output | ELF bytes / `D2H` | 4.62 GB/s | 4.44 GB/s | 5.52 GB/s | 5.39 GB/s |

One Gtoken is one billion tokens. Each rate uses that request's count and duration. The first four stages use CUDA events; `D2H` uses host elapsed time, including output buffer preparation. These rates are not additive.

| Native input | TUs | Preprocessed bytes | Tokens | Median ELF bytes -O0 | Median ELF bytes -O2 |
|---|---:|---:|---:|---:|---:|
| Zstd 1.5.6 library | 32 | 2,774,797 | 521,410 | 1,464,592 | 1,083,024 |
| SQLite 3.47.2 amalgamation and shell | 2 | 3,575,049 | 834,585 | 3,377,616 | 2,308,176 |

The measurement build printed the existing counters before rounding. Standard `--profile` rounds durations to 0.01 ms, significant for short stages. Its `PP` size uses MiB despite the `MB` label, and `Code` counts text only. The ELF byte counts matched the summed object sizes. All 48 object sets were linked and smoke-tested.

## Native compiler profiling

For a standalone compile, add `--profile`. Here the input is a repository regression test; compiling it is not a kernel build or a runtime benchmark.

```sh
./build/gpucc --arch=D -O2 --profile -c tests/opt_packed.c -o build/profile.o
```

The header identifies the backend, TU and wave counts and active modes such as `[O2]`, `[Daemon]` and `[Multi-PCH]`. On Arch D, compare `ParseIR` and `OptRA` separately from `Lower` and `ELF`. `GPU_Total` sums selected pipeline stages. `Wall_Total` covers the compiler's internal interval, not process startup, IPC and final executable linking. Measure the invoking process for user-visible latency. Separate cold runs from requests to an already running daemon.

## Related benchmarks

The repository also has [source acquisition](../scripts/fetch_benchmarks.sh), [compile-time](../scripts/bench.py) and [generated-code](../scripts/bench_runtime.py) scripts for separate workloads such as zlib, Lua, zstd, mbedTLS and SQLite. They are not the harness for the tables above. The older Linux workload assumes prepared trees and external boot helpers. The runtime script's native Arch D mode does not pass `-O2`. The [QEMU demo](../demo/README.md) uses a different kernel version and build boundary.
