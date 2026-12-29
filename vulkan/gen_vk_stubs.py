#!/usr/bin/env python3
"""gen_vk_stubs.py — generate ds4_vk_stubs.c from ds4_gpu.h + ds4_gpu_mgpu.h.

Every function declared in the GPU contract gets a definition. Functions in
REAL (implemented in ds4_vulkan.c) are skipped. The preprocessor guard
structure of the headers is preserved so declarations that are inactive in
the Vulkan build (Apple/ROCm-only) never get duplicate definitions, and
vice versa.

Usage: gen_vk_stubs.py ds4_gpu.h ds4_gpu_mgpu.h REAL_FUNCS.txt > ds4_vk_stubs.c
"""

import re
import sys


def decls_from(path):
    """Yield (text, guard_stack_snapshot) for each function declaration."""
    with open(path) as f:
        lines = f.readlines()

    # Strip the file-level include-guard wrapper: the first #ifndef GUARD,
    # the following #define GUARD, and the final matching #endif. Everything
    # in between is the real header content (and the generated file includes
    # the header itself, so re-emitting the wrapper would compile everything
    # out).
    # Strip the file-level include-guard wrapper: the first #ifndef GUARD,
    # the following #define GUARD, and the final matching #endif. Everything
    # in between is the real header content (and the generated file includes
    # the header itself, so re-emitting the wrapper would compile everything
    # out). The guard may be preceded by a comment block, so scan the first
    # few lines for it.
    head = ''.join(lines[:40])
    m = re.search(
        r'#\s*ifndef\s+(DS4_GPU_[A-Z_]+)\b\s*\n\s*#\s*define\s+DS4_GPU_[A-Z_]+\b',
        head)
    if m:
        # remove the #ifndef line and the #define line
        guard_line = head[:m.start()].count('\n')
        lines = lines[:guard_line] + lines[guard_line + 2:]
        # pop the file-guard's trailing #endif (exactly one; the last line
        # of both headers is the file-guard #endif)
        if lines and re.match(r'\s*#\s*endif\b', lines[-1]):
            lines.pop()

    guards = []          # stack of (cond, emitted_else)
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]

        m = re.match(r'\s*#\s*(if|ifdef|ifndef|else|elif|endif)\b(.*)', line)
        if m:
            kind = m.group(1)
            if kind == 'if' or kind == 'ifdef' or kind == 'ifndef':
                guards.append((line.rstrip(), False))
                out.append((line, 'guards', None))
            elif kind == 'elif':
                guards[-1] = (line.rstrip(), False)
                out.append((line, 'guards', None))
            elif kind == 'else':
                guards[-1] = (guards[-1][0], True)
                out.append((line, 'guards', None))
            else:  # endif
                if guards:
                    guards.pop()
                out.append((line, 'guards', None))
            i += 1
            continue

        # Function declaration start: return type + ds4_gpu_*name(
        m = re.match(
            r'^(?P<ret>[A-Za-z_][A-Za-z0-9_ \t\*]*?)(?P<name>ds4_gpu_[a-zA-Z0-9_]+)\s*\(',
            line)
        if not m or 'typedef' in line or 'static inline' in line or \
           re.match(r'^\s*\*', line):
            i += 1
            continue
        # Exclude definitions (functions that already have a body: { ... })
        # and prototypes that end with ';' on the same line without '(' body.
        text = line
        j = i + 1
        while j < len(lines) and ');' not in text:
            # stop if we hit the body of a definition
            if re.search(r'\)\s*\{', text):
                break
            text += lines[j]
            j += 1
        if re.search(r'\)\s*\{', text):
            i = j
            continue
        if not text.rstrip().endswith(');'):
            print(f"warning: could not parse declaration at line {i+1}: {line!r}",
                  file=sys.stderr)
            i += 1
            continue
        i = j
        out.append((text.strip(), 'decl', list(guards)))

    return out


def param_names(text):
    """Extract parameter names from a declaration body."""
    body = text[text.index('(') + 1: text.rindex(')')].strip()
    if not body or body == 'void':
        return []
    names = []
    depth = 0
    parts = []
    cur = ''
    for ch in body:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if ch == ',' and depth == 0:
            parts.append(cur)
            cur = ''
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    for p in parts:
        p = p.strip()
        # name = last identifier, but skip function-pointer names (*fn)
        ids = re.findall(r'[A-Za-z_][A-Za-z0-9_]*', p)
        if not ids:
            continue
        name = ids[-1]
        # exclude type keywords
        if name in ('const', 'struct', 'unsigned', 'signed', 'int', 'void'):
            continue
        names.append(name)
    return names


def ret_style(text):
    ret = text.split('(')[0].strip()
    if ret.startswith('int'):
        return 'return 0;'
    if ret.startswith('void'):
        return ''
    if ret.startswith('ds4_gpu_tensor *') or ret.startswith('float *'):
        return 'return NULL;'
    if ret.startswith('uint64_t'):
        return 'return 0;'
    if ret.startswith('uint32_t'):
        return 'return 0;'
    if ret.startswith('float'):
        return 'return 0.0f;'
    if ret.startswith('bool'):
        return 'return 0;'
    print(f"warning: unknown return style: {ret!r}", file=sys.stderr)
    return 'return 0;'


def main():
    real = set()
    if len(sys.argv) > 3:
        with open(sys.argv[3]) as f:
            real = set(l.strip() for l in f if l.strip())

    print("/* Generated by vulkan/gen_vk_stubs.py — do not edit. */")
    print("/* Compile-time stubs for GPU-contract functions not yet")
    print(" * implemented by the Vulkan backend. Each stub fails loudly")
    print(" * (one-time warning) and returns the safe failure value.")
    print(" * Real implementations live in ds4_vulkan.c. */")
    print('#include <stdio.h>')
    print('#include <stdint.h>')
    print('#include "ds4_gpu.h"')
    print('#include "ds4_gpu_mgpu.h"')
    print()
    print('static void ds4_vk_stub_warn(const char *name) {')
    print('    static char warned[256];')
    print('    static const char *seen[256];')
    print('    static int n_seen;')
    print('    for (int i = 0; i < n_seen; i++)')
    print('        if (seen[i] == name) return;')
    print('    if (n_seen < 256) seen[n_seen++] = name;')
    print('    fprintf(stderr, "ds4: Vulkan backend: %s() not implemented yet\\n", name);')
    print('    (void)warned;')
    print('}')
    print()

    for path in sys.argv[1:3]:
        emitted = set()
        for text, kind, guard_state in decls_from(path):
            if kind == 'guards':
                print(text.rstrip())
                continue
            m = re.match(r'.*?(ds4_gpu_[a-zA-Z0-9_]+)\s*\(', text)
            name = m.group(1)
            if name in real or name in emitted:
                continue
            emitted.add(name)
            # turn the prototype into a definition: drop the trailing ';'
            body_text = text.rstrip()
            if body_text.endswith(';'):
                body_text = body_text[:-1]
            # re-emit the guard stack so declarations that were inside
            # #ifdef blocks land in the same block
            print()
            print(f'/* {name}: not yet implemented (stub) */')
            print(body_text)
            print('{')
            for p in param_names(text):
                print(f'    (void){p};')
            print(f'    ds4_vk_stub_warn("{name}");')
            style = ret_style(text)
            if style:
                print(f'    {style}')
            print('}')


if __name__ == '__main__':
    main()
