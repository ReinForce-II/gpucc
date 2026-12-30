# Resident daemon and client

Use the daemon to avoid initializing CUDA for every compiler invocation. The small [`gpucc-client`](../src/gpucc_client.c) program does not link against CUDA. It sends a working directory, arguments and selected settings over a local Unix socket. The daemon runs the compiler and returns output, diagnostics and status. It is not a cache of finished objects.

## First request and shutdown

Build the compiler and client as described in the [quickstart](../README.md#quickstart). Run the following from the repository root. Choose a short socket path in a directory private to this build. Only use a daemon you trust: a request can read and write files as the daemon user.

```sh
(
    set -eu
    export GPUCC_DAEMON_SOCK="$PWD/build/example.sock"
    trap 'if [ -S "$GPUCC_DAEMON_SOCK" ]; then ./build/gpucc-client --daemon-stop; fi' EXIT
    ./build/gpucc-client -c tests/opt_packed.c -o build/default.o
    ./build/gpucc-client -O2 --profile -c tests/opt_packed.c -o build/optimized.o
    ./build/gpucc --client -O2 -c tests/opt_simd.c -o build/simd.o
)
```

The first client starts the daemon if needed. Later requests use the same socket. The example stops that daemon on exit. To keep it running, use a dedicated socket and stop it explicitly before replacing the binaries or changing startup settings.

For a foreground server, run `./build/gpucc --daemon --daemon-sock "$SOCK"` in one terminal. In another, use `./build/gpucc-client --daemon-sock "$SOCK"` with normal compiler arguments, then `./build/gpucc-client --daemon-sock "$SOCK" --daemon-stop`. Set `SOCK` to the **same absolute path** in both terminals.

## Choosing the socket

| Entry point | Selection |
|---|---|
| `gpucc-client`, `gpucc --client`, `gpucc --daemon` and `gpucc --daemon-stop` | Explicit `--daemon-sock`, then `GPUCC_DAEMON_SOCK`, then the per-user default. |
| `GPUCC_DAEMON=1` | Routes an ordinary `gpucc` invocation through the client path. It does not select a socket. |
| [Kbuild adapter](linux-kernel.md) | Uses `GPUCC_KBUILD_SOCK` or its per-user default and passes that choice explicitly to the client. Set this variable separately from `GPUCC_DAEMON_SOCK`. |

The thin client normally starts the sibling `gpucc` executable. `GPUCC_DAEMON_BIN` overrides the executable it starts, not the binary behind a socket that is already active.

## What gets reused

- **Across requests:** CUDA context, device pools and staging buffers. The client supplies its current directory so relative source and output names belong to that request.
- **Native input:** the last VFS snapshot requires a matching request key and unchanged tracked files and directories. The key covers the input list, working directory, compile flags, language mode, includes, macros and forced headers. Arch D can separately reuse matching Multi-PCH state. Switching `-O2` changes the compilation environment.
- **Preprocessed Kbuild input:** eligible large inputs may reuse [declaration checkpoints](architecture.md#preprocessed-kbuild-input). These compare the actual prefix and restore private TU state. This is not the native PCH cache.

## Two kinds of batching

`--batch-size N` limits TUs per wave in **one native invocation** (default 96). Ordinary requests from different clients are not merged. For a multi-file project, submit multiple sources or a file list in the same invocation.

The [Kbuild queue](../src/kbuild_queue.hpp) instead coalesces **separate preprocessed jobs**. The working directory, forwarded environment and argument list must match except for the final object and input paths. A batch contains at most 16 jobs. Adding jobs is also limited by the staging capacity, capped at 96 MiB. A larger single input can run alone.

A lone request does not deliberately wait for a batch. Once several compatible requests are available, the queue may collect more until 2 ms after the first arrival. This is not a latency bound: a request may already have waited behind earlier GPU work. An ordinary compile or a stop request separates batches. Each Kbuild client assembles its own response.

## Settings and troubleshooting

| When to set | Controls |
|---|---|
| Before daemon startup | `GPUCC_INCLUDE_DIR` overrides the built-in header location. `GPUCC_KBUILD_STATS` selects an append-only batch statistics file. Restart to change the process environment or statistics destination. |
| On a native request | `GPUCC_NO_PCH=1` disables automatic Multi-PCH. `GPUCC_MAX_PCHS` sets the anchor cap (0–32). `GPUCC_NO_INPROC_ASM=1` disables in-process assembly. |
| On a diagnostic request | `--profile` reports native compilation stages. `GPUCC_TRACE=1` adds tracing. `GPUCC_KEEP_ASM=1` requests retained assembly and disables the adapter's preprocessed batch path. Unset presence-based switches to turn them off. |

If a request fails to connect, check the socket path, directory permissions and which client started the server. If a Kbuild batch log stays empty, verify that the statistics variable was set **before** startup and that neither native preprocessing nor retained assembly is selected. See [the statistics format](benchmarks.md#batch-statistics). Keep traces and audit files private: they can contain paths and build details.
