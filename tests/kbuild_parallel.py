"""Check per-target Kbuild semantics with one daemon and colliding basenames."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CC = ROOT / 'scripts/gpucc-kbuild.py'
CLIENT = ROOT / 'build/gpucc-client'


def declaration_waves(work, sock, run):
    # 2,200 declarations of 16 tokens each put even a single .i on the
    # giant-TU path. The inline body sits inside the shared token sequence.
    rows = [f'typedef struct {{ unsigned char tag; word_t data[{1 + j % 2}]; }} row_{j};\n'
            for j in range(2200)]
    rows.insert(800, 'static inline unsigned stride(unsigned x) {\n'
                      '    return x * sizeof(row_512) + (sample_t)x;\n'
                      '}\n')
    header = ''.join(rows)
    source = work / 'shared.i'
    objects, declarations, checks = [], [], []
    # Repeat the exact prefix, change plain-char semantics, swap typedefs
    # without moving tokens, then shift both the type IDs and token offsets.
    cases = [
        # swapped, pack, extra types, unsigned char
        (False, 1, 0, False),
        (False, 1, 0, False),
        (False, 1, 0, True),
        (True, 1, 0, True),
        (True, 2, 17, False),
        (False, 2, 41, True),
        (True, 2, 17, False),
        (False, 1, 0, False),
    ]
    for i, (swapped, pack, extra, unsigned) in enumerate(cases):
        first, second = ('other_t', 'word_t') if swapped else ('word_t', 'other_t')
        prefix = ''.join(f'typedef struct {{ int a; }} pad_{j};\n' for j in range(extra))
        label = f'{i}{9-i}'
        bias = 211 + 31 * i
        source.write_text(
            prefix + f'typedef unsigned int {first};\n'
            f'typedef unsigned short {second};\n'
            'typedef char sample_t;\n'
            f'#pragma pack(push, {pack})\n' + header +
            '#pragma pack(pop)\n'
            'struct plain { unsigned char tag; word_t data; };\n'
            f'typedef row_2199 last_{i};\n'
            f'unsigned wave_{i}(unsigned x) {{\n'
            f'    const char *s = "#line {label}";\n'
            f'    return stride(x) + 17 * sizeof(last_{i}) + 53 * sizeof(struct plain)\n'
            f'        + 101 * sizeof(other_t) + s[6 + (x & 1u)] + {bias}u;\n'
            '}\n')
        # Wait for each reply before replacing the input: distinct daemon
        # waves, even if the queue normally coalesces compatible requests.
        obj = work / f'wave_{i}.o'
        run([CLIENT, '--daemon-sock', sock, '--arch=D', '--kbuild', '-O2', '-mno-sse',
             '-fno-pie', '-funsigned-char' if unsigned else '-fsigned-char',
             '--kbuild-pp', '-c', '-o', obj, source], check=True)
        objects.append(obj)
        declarations.append(f'unsigned wave_{i}(unsigned);\n')
        # SysV: the packed tag occupies one alignment unit before the array;
        # after pop the naturally aligned tag and word occupy two words.
        word, other = (2, 4) if swapped else (4, 2)
        layout = 17 * (pack + 2 * word) + 53 * (2 * word) + 101 * other
        for x in (35, 254):
            sample = x if unsigned or x < 128 else x - 256
            expected = x * (pack + word) + sample + layout + ord(label[x & 1]) + bias
            checks.append(f'if (wave_{i}({x}u) != {expected}u) return {32+i};\n')
    return objects, ''.join(declarations), ''.join(checks)


def test(work):
    sock = work / 'cc.sock'
    env = dict(os.environ, GPUCC_KBUILD_SOCK=str(sock), GPUCC_KBUILD_CPP='gcc')
    env.pop('GPUCC_KEEP_ASM', None)
    env.pop('GPUCC_KBUILD_AUDIT', None)
    env.pop('GPUCC_KBUILD_STATS', None)
    env.pop('GPUCC_DAEMON_BIN', None)

    def run(args, **kwargs):
        return subprocess.run(args, cwd=work, env=env, text=True, timeout=60, **kwargs)

    def build(i):
        directory = work / str(i)
        directory.mkdir()
        source = directory / 'same.c'
        obj = directory / 'same.o'
        dep = directory / 'same.d'
        source.write_text(
            '#pragma GCC visibility push(hidden)\n'
            '_Pragma("GCC diagnostic push")\n'
            '#pragma GCC diagnostic ignored "-Wmissing-prototypes"\n'
            '#pragma pack(push, 1)\n'
            'struct pair { unsigned char first; unsigned second; };\n'
            '#pragma pack(pop)\n'
            'static unsigned helper(unsigned x) { return x * FACTOR + sizeof(struct pair); }\n'
            f'unsigned entry_{i}(unsigned x) {{ return helper(x); }}\n'
            '#pragma GCC diagnostic pop\n'
            '#pragma GCC visibility pop\n')
        args = [CC, '-O0' if i % 5 == 1 else '-O2', '-mno-sse', '-fno-pie',
                f'-DFACTOR={i+101}', f'-Wp,-MMD,{dep}', '-c', '-o', obj, source]
        run(args, check=True)
        assert str(source) in dep.read_text() and str(CC) in dep.read_text()
        if i in (2, 7):
            good = obj.read_bytes()
            deps = dep.read_bytes()
            marker = f'broken_instruction_{i}'
            (directory / 'bad.h').write_text(f'void bad(void) {{ asm volatile ("{marker}"); }}\n')
            source.write_text('#include "bad.h"\n')
            result = run(args, capture_output=True)
            assert result.returncode and marker in result.stderr, result.stderr
            assert obj.read_bytes() == good and dep.read_bytes() == deps
            # A bad expansion must not publish the private .d. Explicit
            # macro tracing still points to the definition, not just its use.
            source.write_text('#define JOIN_BAD(a,b) a##b\n#define BAD JOIN_BAD(.,!)\nint value = BAD;\n')
            trace = ['-ftrack-macro-expansion=2'] if i == 7 else []
            result = run([CC, *trace, *args[1:]], capture_output=True)
            assert result.returncode and (not trace or 'JOIN_BAD' in result.stderr), result.stderr
            assert obj.read_bytes() == good and dep.read_bytes() == deps
        return obj

    try:
        with ThreadPoolExecutor(max_workers=12) as pool:
            objects = list(pool.map(build, range(24)))
        waves, declarations, checks = declaration_waves(work, sock, run)
        # An ordinary client on the same socket must not consume a Kbuild
        # reply, nor see the preceding wave's preprocessed input.
        driver = work / 'check.c'
        driver.write_text(''.join(f'unsigned entry_{i}(unsigned);\n' for i in range(len(objects))) +
                          declarations + 'int main(void) { unsigned x = 0xf0000035u;\n' +
                          ''.join(f'if (entry_{i}(x) != x * {101+i}u + 5) return {i+1};\n'
                                  for i in range(len(objects))) + checks + 'return 0; }\n')
        run([CLIENT, '--daemon-sock', sock, '--arch=D', '-c', driver, '-o', 'check.o'], check=True)
        run(['gcc', '-no-pie', 'check.o', *objects, *waves, '-o', 'check'], check=True)
        run([work / 'check'], check=True)
    finally:
        if sock.is_socket():
            run([CLIENT, '--daemon-sock', sock, '--daemon-stop'], check=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='gpucc-kb-') as tmp:
        test(Path(tmp))
