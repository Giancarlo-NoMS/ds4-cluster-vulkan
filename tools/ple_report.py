#!/usr/bin/env python3
"""Summarize the Qwen PLE resident campaign artifacts."""
import csv, glob, hashlib, os, re, sys

A = sys.argv[1] if len(sys.argv) > 1 else "docs/audits/artifacts/qwen-ple-resident-20260918"

def csv_row(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None

def md5(path):
    if not os.path.exists(path):
        return "-"
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:12]

def ple_stats(path):
    if not os.path.exists(path):
        return None
    out = None
    for line in open(path, errors="replace"):
        m = re.search(r"PLE stats rows=(\d+) logical_bytes=(\d+) resident_rows=(\d+) pread_ops=(\d+) pread_bytes=(\d+)", line)
        if m:
            out = dict(zip(("rows", "logical", "res_rows", "preads", "pread_bytes"), map(int, m.groups())))
    return out

def ple_host(path):
    vals = []
    if not os.path.exists(path):
        return vals
    for line in open(path, errors="replace"):
        m = re.search(r"qwen ple host predecessor=([\d.]+) us key_index=([\d.]+) us row_lookup=([\d.]+) us address_write=([\d.]+) us prepare=([\d.]+) us", line)
        if m:
            vals.append(tuple(float(x) for x in m.groups()))
    return vals

def med(xs):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])

def mtp_cycles(path):
    cyc = []
    if not os.path.exists(path):
        return cyc
    for line in open(path, errors="replace"):
        m = re.search(r"qwen-mtp-cycle: cycle=(\d+) n=(\d+) m=(\d+) A=(\d+) c=(\d+) tier=(\w+) draft_ms=([\d.]+) verify_ms=([\d.]+) repair_ms=([\d.]+) total_ms=([\d.]+)", line)
        if m:
            cyc.append(dict(zip(("cycle", "n", "m", "A", "c", "tier", "draft", "verify", "repair", "total"), m.groups())))
    return cyc

def vf_pleprep(path):
    vals = []
    if not os.path.exists(path):
        return vals
    for line in open(path, errors="replace"):
        m = re.search(r"qwen profile (vf_pleprep)\s+(\d+)\s+([\d.]+) ms\s+([\d.]+) ms", line)
        if m:
            vals.append((int(m.group(2)), float(m.group(3)), float(m.group(4))))
    return vals

print("== ds4-bench cells ==")
print("name,cells,prefill_tps,gen_tps,steady_tps,first_ms,md5,rows,preads,res_rows")
for path in sorted(glob.glob(os.path.join(A, "mtpoff-*.csv"))):
    name = os.path.basename(path)[:-4]
    r = csv_row(path)
    st = ple_stats(os.path.join(A, name + ".log"))
    if r:
        print("%s,prefill=%s,gen=%s,steady=%s,first=%s,%s,%s,%s,%s" % (
            name, r["prefill_tps"], r["gen_tps"], r["gen_steady_tps"],
            r["gen_first_ms"], md5(os.path.join(A, name + ".stdout")),
            st and st["rows"], st and st["preads"], st and st["res_rows"]))
    else:
        print(name + ",(no csv)")

print("\n== MTP-ON cells ==")
print("name,gen_tps,cycles,E[c],mean_cycle_ms,mean_draft,mean_verify,mean_repair,md5,rows,preads,res_rows")
for path in sorted(glob.glob(os.path.join(A, "mtpon-*.log"))):
    name = os.path.basename(path)[:-4]
    cyc = mtp_cycles(path)
    gen_tps = "-"
    try:
        for line in open(path, errors="replace"):
            m = re.search(r"generation: ([\d.]+) t/s", line)
            if m:
                gen_tps = m.group(1)
    except OSError:
        pass
    if cyc:
        cs = [int(c["c"]) for c in cyc]
        tot = [float(c["total"]) for c in cyc]
        dr = [float(c["draft"]) for c in cyc]
        ve = [float(c["verify"]) for c in cyc]
        re_ = [float(c["repair"]) for c in cyc]
        print("%s,%s,%d,%.4f,%.2f,%.2f,%.2f,%.2f,%s" % (
            name, gen_tps, len(cyc), sum(cs) / len(cs), med(tot), med(dr), med(ve), med(re_),
            md5(os.path.join(A, name + ".stdout"))))
    else:
        st = ple_stats(path)
        print("%s,%s,-,-,-,-,-,-,%s,%s,%s" % (name, gen_tps,
              md5(os.path.join(A, name + ".stdout")), st and st["rows"],
              st and st["preads"], st and st["res_rows"]))

print("\n== PLE host breakdown (median us) ==")
for path in sorted(glob.glob(os.path.join(A, "*.log"))):
    vals = ple_host(path)
    if not vals:
        continue
    cols = list(zip(*vals))
    print(os.path.basename(path), "samples=%d" % len(vals),
          "pred=%.2f key=%.2f lookup=%.2f addr_write=%.2f prepare=%.2f" % tuple(med(c) for c in cols))

print("\n== vf_pleprep (median) ==")
for path in sorted(glob.glob(os.path.join(A, "*.log"))):
    vals = vf_pleprep(path)
    if vals:
        counts, tot, avg = zip(*vals)
        print(os.path.basename(path), "samples=%d" % sum(counts), "avg=%.4f ms" % med(avg))
