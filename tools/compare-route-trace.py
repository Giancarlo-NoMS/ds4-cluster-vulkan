#!/usr/bin/env python3
"""Compare two DS4_QWEN_TP_ROUTE_TRACE logs and locate the first route
divergence (COMMON-RISK fast-RDMA/route-digest flake).

Usage: compare-route-trace.py leader.log worker.log [--ids N]
"""
import re
import sys
from collections import defaultdict

ROUTE_RE = re.compile(
    r"ds4-route rank=(?P<rank>\d+) call=(?P<call>\d+) layer=(?P<layer>\d+) "
    r"tok=(?P<tok>\d+) logits=(?P<logits>[0-9a-f]{16}) "
    r"ids=(?P<ids>[0-9a-f]{16}) wbits=(?P<wbits>[0-9a-f]{16}) "
    r"margin=(?P<margin>[0-9.eE+-]+) digest=(?P<digest>[0-9a-f]{16}) "
    r"ok=(?P<ok>\d+)")
IDS_RE = re.compile(r"ds4-route-ids call=(?P<call>\d+) tok=(?P<tok>\d+) ids=(?P<ids>.*)$")


def load(path):
    routes = {}
    ids = defaultdict(dict)
    with open(path, errors="replace") as fh:
        for line in fh:
            m = ROUTE_RE.search(line)
            if m:
                routes[int(m.group("call"))] = m.groupdict()
                continue
            m = IDS_RE.search(line)
            if m:
                ids[int(m.group("call"))][int(m.group("tok"))] = m.group("ids").strip()
    return routes, ids


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    la, wa = sys.argv[1], sys.argv[2]
    ids_n = 4
    if "--ids" in sys.argv:
        ids_n = int(sys.argv[sys.argv.index("--ids") + 1])
    ra, ia = load(la)
    rb, ib = load(wa)
    calls = sorted(set(ra) | set(rb))
    print(f"leader calls={len(ra)} worker calls={len(rb)} common={len(set(ra)&set(rb))}")
    first = None
    for c in calls:
        a, b = ra.get(c), rb.get(c)
        if not a:
            print(f"call {c}: missing on leader (worker layer={b['layer']})")
            first = first or c
            break
        if not b:
            print(f"call {c}: missing on worker (leader layer={a['layer']})")
            first = first or c
            break
        diffs = [k for k in ("layer", "tok", "logits", "ids", "wbits", "digest", "ok")
                 if a[k] != b[k]]
        if diffs:
            first = c
            print(f"FIRST DIVERGENCE call={c} layer={a['layer']}/{b['layer']} "
                  f"tok={a['tok']}/{b['tok']} fields={diffs}")
            for k in diffs:
                print(f"  {k}: leader={a[k]} worker={b[k]}")
            print(f"  margin: leader={a['margin']} worker={b['margin']}")
            break
    if first is None:
        print("no divergence in the common trace prefix")
        return
    # Show ids for the divergence call (and the previous call for context).
    for c in (first - 1, first):
        for tok in range(min(ids_n, max(len(ia.get(c, {})), len(ib.get(c, {}))))):
            sa = ia.get(c, {}).get(tok, "<none>")
            sb = ib.get(c, {}).get(tok, "<none>")
            mark = "  " if sa == sb else "**"
            print(f"{mark} call={c} tok={tok}\n     L: {sa}\n     W: {sb}")


if __name__ == "__main__":
    main()
