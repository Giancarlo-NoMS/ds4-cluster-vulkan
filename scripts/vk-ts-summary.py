#!/usr/bin/env python3
"""Resume o último bloco 'vk ts histogram' de um log ds4.

Uso: scripts/vk-ts-summary.py LOG [--top N]
Saída: tabela ordenada por ms, soma dos kernels e % da soma.
"""
import re
import sys
from collections import defaultdict


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    top = 20
    if "--top" in sys.argv:
        top = int(sys.argv[sys.argv.index("--top") + 1])

    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    starts = [
        i for i, l in enumerate(lines)
        if "vk ts histogram" in l
    ]
    if not starts:
        print(f"{path}: nenhum 'vk ts histogram' encontrado", file=sys.stderr)
        return 1

    # O engine imprime o histograma em blocos e zera o pool de timestamps
    # periodicamente; o primeiro bloco (2 kernels matvec/rms do warm-up de
    # carga) não pertence ao run.  Soma todos os blocos a partir do segundo.
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    row = re.compile(
        r"^\s+\S+\s+(\S+)\s+\[path \d+\]\s+(\d+)\s+x\s+([\d.]+)\s+us\s+([\d.]+)\s+ms"
    )
    total = 0.0
    in_block = False
    for idx, line in enumerate(lines):
        if "vk ts histogram" in line:
            in_block = idx != starts[0]
            continue
        if not in_block:
            continue
        m = row.match(line)
        if not m:
            if line.strip() and "vk " not in line:
                in_block = False
            continue
        name, count, us, ms = m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4))
        acc[name][0] += count
        acc[name][1] += ms
        total += ms

    print(f"# {path}")
    print(f"# kernels no run: {len(acc)}; soma dos histogramas: {total:.1f} ms")
    print(f"{'kernel':40s} {'n':>6s} {'us/call':>12s} {'ms':>10s} {'%':>6s}")
    for name, (count, ms) in sorted(acc.items(), key=lambda kv: -kv[1][1])[:top]:
        us = (ms * 1000.0 / count) if count else 0.0
        pct = (ms / total * 100.0) if total else 0.0
        print(f"{name:40s} {count:6.0f} {us:12.1f} {ms:10.2f} {pct:5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
