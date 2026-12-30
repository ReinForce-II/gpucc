#!/usr/bin/env -S python3 -S
"""Kbuild CC for x86-64. Run make with CC=/absolute/path/to/gpucc-kbuild.py.

GPUCC_KBUILD_SOCK selects the gpucc-client socket. Restart the daemon when
replacing gpucc. GPUCC_KBUILD_CPP=native uses gpucc preprocessing (default:
gcc -E -P); use a separate O= directory for each mode. GPUCC_KBUILD_AUDIT
optionally names a JSON Lines file of object/probe invocations.
"""

import os
import sys


# Keep version queries, CPP and link steps out of the object driver.
args = sys.argv[1:]
if ('-c' not in args and '-S' not in args) or any(a in args for a in ('-E', '-M', '-MM')):
    os.execvp('gcc', ['gcc', *args])


def options():
    # Preserve argv boundaries (especially quoted KBUILD_MODNAME definitions).
    it = iter(args)
    for a in it:
        if a in ('-o', '-I', '-D', '-U', '-x', '-include', '-imacros', '-isystem',
                 '-iquote', '-idirafter', '-MF', '-MT', '-MQ', '--param',
                 '-Xassembler', '-Xpreprocessor', '-isysroot', '-B'):
            yield a, next(it)
        elif a.startswith(('-I', '-D', '-U', '-o')):
            yield a[:2], a[2:]
        elif a.startswith('-') and a != '-':
            yield a, None
        else:
            yield '', a


def classify(src, out, opts):
    obj = os.path.relpath(out)
    if (src == '/dev/null' or out == '/dev/null' or
            (src == '-' and (obj.startswith('.tmp_') or
                             (os.path.basename(obj).startswith('tmp.') and
                              os.path.dirname(os.path.abspath(out)) == os.getenv('TMPDIR', '/tmp')))) or
            obj == 'scripts/mod/empty.o'):
        return 'probe'
    if src.endswith(('.s', '.S')) or dict(opts).get('-x', '').startswith('assembler'):
        return 'assembly'
    if '-S' in args:
        if obj == 'kernel/bounds.s' or obj.endswith('-offsets.s'):
            return 'probe'
        sys.exit('gpucc-kbuild: unsupported C assembly output: ' + out)
    macros = {v.partition('=')[0] for k, v in opts if k == '-D'}
    if 'MODULE' in macros:
        return 'core'
    if '__KERNEL__' not in macros and obj.startswith(('scripts/', 'arch/x86/tools/', 'tools/')):
        return 'host'
    # Only the separate images. startup/*.pi.o inputs, realmode/init.o,
    # vDSO kernel glue and generated vdso-image-*.c all belong to vmlinux.
    if (os.path.dirname(obj) == 'arch/x86/boot' or
            obj.startswith(('arch/x86/boot/compressed/', 'drivers/firmware/efi/libstub/',
                            'arch/x86/realmode/rm/', 'arch/x86/purgatory/')) or
            (obj.startswith('arch/x86/entry/vdso/') and 'BUILD_VDSO' in macros)):
        return 'dedicated'
    return 'core'


class ToolError(Exception):
    """A completed tool failed; keep its status and original stderr."""


def run(argv, stdin=None):
    # Start CPP before importing the helpers for dependency publication,
    # private-directory cleanup and optional audit records. No shell or pipe:
    # the original make job still waits for each stage in order.
    actions = close_fds
    if stdin is not None:
        actions = [*close_fds, (os.POSIX_SPAWN_OPEN, 0, stdin, os.O_RDONLY, 0)]
    pid = os.posix_spawnp(argv[0], argv, os.environ, file_actions=actions,
                          setsigdef=(signal.SIGPIPE, signal.SIGXFSZ))
    try:
        if role == 'core':
            import shutil
        if audit:
            import json
    finally:
        _, status = os.waitpid(pid, 0)
    if status:
        raise ToolError(argv[0], os.waitstatus_to_exitcode(status))


def native_flags(opts, tmp):
    flags = []
    undefs = {'__OPTIMIZE__'}
    for k, v in opts:
        if k == '-U':
            undefs.add(v)
        elif k == '-D':
            undefs.discard(v.partition('=')[0].partition('(')[0])
            flags.extend((k, v))
        elif k in ('-I', '-isystem', '-imacros', '-include'):
            flags.extend((k, v))
    # gpucc applies all -D before forced includes, but has no CLI -U.
    if undefs:
        header = os.path.join(tmp, 'undef.h')
        with open(header, 'w') as f:
            f.writelines('#undef ' + name + '\n' for name in sorted(undefs))
        flags[:0] = ['-include', header]
    return flags


def compile_core(src, out, opts, tmp, mode):
    adapter = os.path.realpath(__file__)
    build = os.path.join(os.path.dirname(os.path.dirname(adapter)), 'build')
    client = os.path.join(build, 'gpucc-client')
    daemon = os.path.realpath(os.getenv('GPUCC_DAEMON_BIN') or os.path.join(build, 'gpucc'))
    sock = os.getenv('GPUCC_KBUILD_SOCK') or f'/tmp/gpucc_daemon_{os.getuid()}.sock'
    flags = [k for k, v in opts if k.startswith(('-m', '-f', '-O', '-std=')) or k == '-nostdinc']
    # fixdep consumes and unlinks the public .d as soon as a recipe ends.
    # Produce the complete file privately, just like the object, so another
    # recipe cannot remove it between preprocessing and assembly.
    private_dep = os.path.join(tmp, 'dependencies.d')
    dep = None
    # compiler_types.h explicitly supports -U__OPTIMIZE__ for compilers
    # without GCC's compiletime_assert DCE. This affects CPP, not gpucc -O2.
    cpp = ['gcc', '-E', '-P', '-U__OPTIMIZE__']
    if mode == 'gcc':
        # The .i cannot carry expansion stacks. Skip per-token backtraces
        # for every kernel header; an explicit Kbuild flag below wins.
        cpp.append('-ftrack-macro-expansion=0')
    for k, v in opts:
        if k.startswith(('-Wp,-MMD,', '-Wp,-MD,')):
            option, _, dep = k.rpartition(',')
            cpp.append(f'{option},{private_dep}')
        elif k == '-MF':
            dep = v
            cpp.extend((k, private_dep))
        elif k not in ('-c', '-o'):
            if k:
                cpp.append(k)
            if v is not None:
                cpp.append(v)
    if dep in ('-', os.devnull):
        sys.exit('gpucc-kbuild: dependency output must be a file')
    if dep and not any(k in ('-MT', '-MQ') or k.startswith('-Wp,-MT,') for k, v in opts):
        cpp.extend(('-MT', out))

    if mode == 'gcc':
        source = os.path.join(tmp, os.path.splitext(os.path.basename(src))[0] + '.i')
        run([*cpp, '-o', source])
    elif mode == 'native':
        source = src
        if src == '-':
            source = os.path.join(tmp, 'stdin.c')
            with open(source, 'wb') as f:
                f.write(sys.stdin.buffer.read())
        if dep:
            run([*cpp, '-o', os.devnull], stdin=source if src == '-' else None)
        flags += native_flags(opts, tmp)
    else:
        sys.exit('gpucc-kbuild: GPUCC_KBUILD_CPP must be gcc or native')

    # Keep one make job per target. Only gcc -E -P output can skip the
    # gpucc preprocessor; native mode still needs its headers and macros.
    # gpucc-client coalesces compatible requests and execs as for *this* TU.
    obj = os.path.join(tmp, os.path.basename(out))
    if mode == 'gcc' and 'GPUCC_KEEP_ASM' not in os.environ:
        flags.append('--kbuild-pp')
        source = os.path.abspath(source)
    run([client, '--daemon-sock', sock, '--arch=D', '--kbuild',
         *flags, '-c', '-o', obj, source])
    if dep:
        # fixdep skips the first prerequisite of each subsequent rule.
        import shutil
        gcc = os.path.realpath(shutil.which('gcc'))
        with open(private_dep, 'r+') as f:
            f.seek(0, os.SEEK_END)
            print(f'{out}: {src} {adapter} {client} {daemon} {gcc} /usr/bin/as', file=f)
        os.replace(private_dep, dep)
    os.replace(obj, out)


opts = list(options())
sources = [v for k, v in opts if not k]
if len(sources) != 1:
    sys.exit('gpucc-kbuild: expected one input: ' + repr(sources))
src = sources[0]
out = dict(opts).get('-o', os.path.splitext(os.path.basename(src))[0] + '.o')
role = classify(src, out, opts)
audit = os.getenv('GPUCC_KBUILD_AUDIT')
if role != 'core' and not audit:
    os.execvp('gcc', ['gcc', *args])

import signal

# Like subprocess.run(close_fds=True), do not pass unrelated make jobserver
# descriptors to the preprocessor or to a newly started daemon.
with os.scandir('/proc/self/fd') as descriptors:
    close_fds = [(os.POSIX_SPAWN_CLOSE, fd) for fd in (int(d.name) for d in descriptors)
                 if fd > 2 and os.get_inheritable(fd)]

mode = os.getenv('GPUCC_KBUILD_CPP', 'gcc')
rc = 1
try:
    if role == 'core':
        tmp = os.path.join(os.path.dirname(out), '.gpucc-' + os.urandom(12).hex())
        os.mkdir(tmp, 0o700)
        try:
            compile_core(src, out, opts, tmp, mode)
        finally:
            import shutil
            shutil.rmtree(tmp)
    else:
        run(['gcc', *args])
    rc = 0
except ToolError as e:
    tool, rc = e.args
    if role == 'core':
        print(f'gpucc-kbuild: {tool} failed for {src} -> {out}', file=sys.stderr)
except OSError as e:
    print('gpucc-kbuild:', out, e, file=sys.stderr)
finally:
    if audit:
        import json
        record = dict(cwd=os.getcwd(), role=role, source=src, output=out, status=rc,
                      compiler='gpucc' if role == 'core' else 'gcc',
                      cpp=mode if role == 'core' else 'gcc')
        with open(audit, 'a') as f:
            f.write(json.dumps(record) + '\n')
sys.exit(rc)
