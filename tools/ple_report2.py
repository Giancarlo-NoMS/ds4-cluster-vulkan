#!/usr/bin/env python3
"""Final table generator for the Qwen PLE resident campaign (2026-09-18)."""
import csv, glob, hashlib, os, re, statistics as st, sys, json

A = sys.argv[1] if len(sys.argv) > 1 else "docs/audits/artifacts/qwen-ple-resident-20260918"
FILTER = sys.argv[2] if len(sys.argv) > 2 else ""

def rows_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def md5(path):
    h = hashlib.md5()
    try:
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
    except OSError:
        return "-"
    return h.hexdigest()[:12]

def mean(xs): return st.mean(xs) if xs else float("nan")
def med(xs):
    xs = sorted(xs); n = len(xs)
    if not n: return float("nan")
    return xs[n//2] if n % 2 else 0.5*(xs[n//2-1]+xs[n//2])

def ple_stats(path):
    out = None
    try:
        for line in open(path, errors="replace"):
            m = re.search(r"PLE stats rows=(\d+) logical_bytes=(\d+) resident_rows=(\d+) pread_ops=(\d+) pread_bytes=(\d+)", line)
            if m:
                out = dict(zip(("rows","logical","res_rows","preads","pread_bytes"), map(int, m.groups())))
    except OSError:
        pass
    return out

def mtp_cycles(path):
    out = []
    try:
        for line in open(path, errors="replace"):
            m = re.search(r"qwen-mtp-cycle: cycle=(\d+) n=(\d+) m=(\d+) A=(\d+) c=(\d+) tier=(\w+) draft_ms=([\d.]+) verify_ms=([\d.]+) repair_ms=([\d.]+) total_ms=([\d.]+)", line)
            if m:
                out.append(dict(zip(("cycle","n","m","A","c","tier","draft","verify","repair","total"), m.groups())))
    except OSError:
        pass
    return out

def cli_gen_tps(path):
    try:
        for line in open(path, errors="replace"):
            m = re.search(r"generation: ([\d.]+) t/s", line)
            if m:
                return float(m.group(1))
    except OSError:
        pass
    return None

def vf_pleprep(path):
    out = []
    try:
        for line in open(path, errors="replace"):
            m = re.search(r"qwen profile vf_pleprep\s+(\d+)\s+([\d.]+) ms\s+([\d.]+) ms", line)
            if m:
                out.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    except OSError:
        pass
    return out

def io_stage(path):
    out = []
    try:
        for line in open(path, errors="replace"):
            m = re.search(r"qwen ple io #\d+ tokens=(\d+) rows=(\d+) .*path=(\w+) stage_ms=([\d.]+) write_ms=([\d.]+)", line)
            if m:
                out.append((int(m.group(1)), int(m.group(2)), m.group(3), float(m.group(4)), float(m.group(5))))
    except OSError:
        pass
    return out

def ple_host(path):
    out = []
    try:
        for line in open(path, errors="replace"):
            m = re.search(r"qwen ple host predecessor=([\d.]+) us key_index=([\d.]+) us row_lookup=([\d.]+) us address_write=([\d.]+) us prepare=([\d.]+) us", line)
            if m:
                out.append([float(x) for x in m.groups()])
    except OSError:
        pass
    return out

glob_filter = lambda pat: [p for p in sorted(glob.glob(os.path.join(A, pat))) if FILTER in os.path.basename(p)]

print("## MTP-OFF cells (ds4-bench, ctx=512, gen=64)")
print()
print("| cell | prefill t/s | gen t/s | steady t/s | steady ms/tok | PLE rows | PLE preads | resident rows | stdout md5 |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
groups = {"streaming": [], "resident": []}
for p in glob_filter("mtpoff-ctx512-*.csv"):
    rr = rows_csv(p)
    if not rr: continue
    r = rr[-1]
    name = os.path.basename(p)[:-4]
    log = os.path.join(A, name + ".log")
    stt = ple_stats(log)
    steady = float(r["gen_steady_tps"])
    mode = "streaming" if "streaming" in name else ("resident" if "resident" in name else "?")
    groups.setdefault(mode, []).append(steady)
    print("| %s | %s | %s | %.3f | %.2f | %s | %s | %s | %s |" % (
        name, r["prefill_tps"], r["gen_tps"], steady, 1000.0/steady,
        stt and stt["rows"], stt and stt["preads"], stt and stt["res_rows"], md5(os.path.join(A, name+".stdout"))))
print()
for mode in ("streaming", "resident"):
    xs = groups.get(mode, [])
    if xs:
        print("**%s steady t/s**: mean %.3f  median %.3f  N=%d  ms/tok=%.2f" % (mode, mean(xs), med(xs), len(xs), 1000.0/mean(xs)))
if groups.get("streaming") and groups.get("resident"):
    sm, rm = mean(groups["streaming"]), mean(groups["resident"])
    print()
    print("**gain**: %+.3f t/s (%+.2f%%)  recovery %+.2f ms/token" % (rm-sm, 100.0*(rm-sm)/sm, 1000.0/sm - 1000.0/rm))

print()
print("## MTP-OFF profiled decomposition")
print()
for p in glob_filter("mtpoff-ctx512-*-prof-*.log"):
    name = os.path.basename(p)[:-4]
    hv = ple_host(p)
    io = io_stage(p)
    vf = vf_pleprep(p)
    if not hv and not io: continue
    cols = list(zip(*hv)) if hv else [[]]*5
    tot_stage = sum(x[3] for x in io)
    pre_rows = sum(x[1] for x in io if x[0] > 1)
    print("- **%s**: prepare median=%.1f us (hash pred+key=%.1f us, row_lookup=%.1f us, addr_write=%.1f us); io stage total=%.1f ms over %d rows (prefill %.1f ms); vf_pleprep samples=%d avg=%.4f ms" % (
        name, med(cols[4]), med(cols[0])+med(cols[1]), med(cols[2]), med(cols[3]),
        tot_stage, sum(x[1] for x in io), sum(x[3] for x in io if x[0] > 1),
        sum(x[0] for x in vf), vf and med([x[2] for x in vf])))

print()
print("## MTP-ON cells (promoted policy, K=1, draft=2, ctx=4096, n=128)")
print()
print("| cell | gen t/s | cycles | E[c] | mean cycle ms | draft ms | verify ms | repair ms | stdout md5 |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
groups = {"streaming": [], "resident": []}
for p in glob_filter("mtpon-*-r*.log"):
    name = os.path.basename(p)[:-4]
    if not any(("mtpon" in name) for _ in [0]): continue
    cyc = mtp_cycles(p)
    g = cli_gen_tps(p)
    if g is None: continue
    mode = "streaming" if "streaming" in name else ("resident" if "resident" in name else "?")
    cs = [int(c["c"]) for c in cyc]
    tot = [float(c["total"]) for c in cyc]
    dr = [float(c["draft"]) for c in cyc]
    ve = [float(c["verify"]) for c in cyc]
    rp = [float(c["repair"]) for c in cyc]
    groups.setdefault(mode, []).append((g, mean(tot) if tot else float("nan"), mean(ve) if ve else float("nan")))
    print("| %s | %.2f | %d | %.4f | %s | %s | %s | %s | %s |" % (
        name, g, len(cyc), (mean(cs) if cs else float("nan")),
        ("%.2f" % mean(tot)) if tot else "-", ("%.2f" % mean(dr)) if dr else "-",
        ("%.2f" % mean(ve)) if ve else "-", ("%.2f" % mean(rp)) if rp else "-",
        md5(os.path.join(A, name+".stdout"))))
print()
for mode in ("streaming", "resident"):
    xs = groups.get(mode, [])
    if xs:
        print("**%s**: gen t/s mean %.3f (N=%d)  mean cycle %.2f ms" % (mode, mean([x[0] for x in xs]), len(xs), mean([x[1] for x in xs])))
if groups.get("streaming") and groups.get("resident"):
    sm, rm = mean([x[0] for x in groups["streaming"]]), mean([x[0] for x in groups["resident"]])
    print()
    print("**gain**: %+.3f t/s (%+.2f%%)" % (rm-sm, 100.0*(rm-sm)/sm))
