#!/usr/bin/env python3
"""Compare DS4_QWEN_TP_ROUTE_DUMP files and report the first differing
router-logit call with per-element bit detail.

Usage: compare-route-dump.py leader.dump worker.dump
"""
import struct
import sys

MAGIC = 0x44524F55
HDR = struct.Struct("<IIIIQ")  # magic, call, layer, n_tokens, digest


def read_records(path):
    with open(path, "rb") as fh:
        data = fh.read()
    off = 0
    recs = []
    while off + HDR.size <= len(data):
        magic, call, layer, n, digest = HDR.unpack_from(data, off)
        if magic != MAGIC:
            print(f"{path}: bad magic at offset {off}", file=sys.stderr)
            break
        off += HDR.size
        nfloats = n * 512
        if off + nfloats * 4 > len(data):
            break
        vals = struct.unpack_from(f"<{nfloats}f", data, off)
        off += nfloats * 4
        recs.append((call, layer, n, digest, vals))
    return recs


def bits(f):
    return struct.unpack("<I", struct.pack("<f", f))[0]


def topk(vals_off):
    idx = sorted(range(len(vals_off)), key=lambda e: (-vals_off[e], e))
    return idx[:10]


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ra = read_records(sys.argv[1])
    rb = read_records(sys.argv[2])
    print(f"leader records={len(ra)} worker records={len(rb)}")
    n = min(len(ra), len(rb))
    for i in range(n):
        ca, la, na, da, va = ra[i]
        cb, lb, nb, db, vb = rb[i]
        assert ca == cb and la == lb and na == nb, (i, ca, cb, la, lb)
        if va == vb:
            continue
        print(f"FIRST LOGIT DIVERGENCE call={ca} layer={la} tokens={na} "
              f"digest L={da:016x} W={db:016x}")
        diffs = [(j, va[j], vb[j]) for j in range(len(va)) if
                 bits(va[j]) != bits(vb[j])]
        print(f"differing elements: {len(diffs)} / {len(va)}")
        for j, x, y in diffs[:12]:
            tok, exp = divmod(j, 512)
            tk = topk(va[tok * 512:(tok + 1) * 512])
            tkw = topk(vb[tok * 512:(tok + 1) * 512])
            print(f"  tok={tok} expert={exp}: L={x!r} ({bits(x):08x}) "
                  f"W={y!r} ({bits(y):08x}) "
                  f"L_topk={'Y' if exp in tk else 'n'} "
                  f"W_topk={'Y' if exp in tkw else 'n'}")
        return
    print("no logit divergence in the common prefix")


if __name__ == "__main__":
    main()
