#!/usr/bin/env python3
"""Phase 8 supplementary coding-fixture report.

Reads the EP pair artifacts produced by scripts/run_mtp_ep_coding_sweep.sh and
prints the per-cell metrics requested for the MTP-positive diagnostic:
tok/s, proposed/accepted tokens, acceptance depth histogram, emitted/verify,
verify cycles, gates/output, draft/repair/verify/total ms and OFF/ON output
parity.
"""
import glob
import os
import re
import sys

ART = sys.argv[1] if len(sys.argv) > 1 else \
    "docs/handoffs/artifacts/qwen-mtp-phase8-20260917"
CELLS = ["coding-off", "coding-k1", "coding-k2", "coding-k3", "coding-k4"]

CYCLE_RE = re.compile(
    r"qwen-mtp-ep-cycle: cycle=(\d+) n=(\d+) m=(\d+) A=(\d+) c=(\d+) "
    r"pending=(\d+) pending_valid=(\d) draft_ms=([0-9.]+) verify_ms=([0-9.]+) "
    r"repair_ms=([0-9.]+) commit_ms=([0-9.]+) total_ms=([0-9.]+)")
GATE_RE = re.compile(r"qwen-mtp-ep: cycle=(\d+) gates_this_cycle=(\d+)")
CLI_ON_RE = re.compile(r"qwen-mtp-cli-on: ntok=(\d+)((?: -?\d+)*)")
CLI_OFF_RE = re.compile(r"qwen-mtp-cli-off: token=(-?\d+)")
GEN_RE = re.compile(r"prefill: ([0-9.]+) t/s, generation: ([0-9.]+) t/s")
STOP_RE = re.compile(
    r"generation stop reason=(\S+) token=(\S+) generated=(\d+) think=(\S+)")
GEN_N_RE = re.compile(r"generated=(\d+)")


def read(path):
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def stdout_text(label):
    path = os.path.join(ART, f"{label}-leader.stdout")
    data = open(path, "rb").read()
    m = re.search(rb"\([0-9]+ lines\)\n", data)
    start = m.end() if m else 0
    end = data.find(b"\nvk-test-guard", start)
    return data[start:end].strip()


def parse_cell(label):
    log = read(os.path.join(ART, f"{label}-leader.log"))
    cycles = []
    for m in CYCLE_RE.finditer(log):
        cycles.append({
            "cycle": int(m.group(1)), "n": int(m.group(2)),
            "m": int(m.group(3)), "A": int(m.group(4)), "c": int(m.group(5)),
            "draft_ms": float(m.group(8)), "verify_ms": float(m.group(9)),
            "repair_ms": float(m.group(10)), "commit_ms": float(m.group(11)),
            "total_ms": float(m.group(12)),
        })
    gates = {}
    for m in GATE_RE.finditer(log):
        gates[int(m.group(1))] = int(m.group(2))
    on_tokens = []
    for m in CLI_ON_RE.finditer(log):
        on_tokens.extend(int(x) for x in m.group(2).split())
    off_tokens = [int(m.group(1)) for m in CLI_OFF_RE.finditer(log)]
    gm = GEN_RE.search(log)
    sm = STOP_RE.search(log)
    return {
        "cycles": cycles, "gates": gates,
        "tokens": on_tokens if on_tokens else off_tokens,
        "on": bool(on_tokens),
        "tps": float(gm.group(2)) if gm else None,
        "prefill_tps": float(gm.group(1)) if gm else None,
        "stop": sm.groups() if sm else None,
        "stdout": stdout_text(label),
    }


def fmt_ms(v):
    return f"{v:.2f}"


def main():
    cells = {c: parse_cell(c) for c in CELLS}
    off = cells["coding-off"]
    off_tokens = off["tokens"]

    print("# Phase 8 supplementary coding fixture — EP MTP sweep")
    print()
    print(f"prompt: `{os.path.join(ART, 'prompt-ipv4.txt')}` "
          f"(N=256, temp=0, seed=42, EP pct=50)")
    print()
    header = ("| cell | tok/s | proposed | accepted | acc/verify | "
              "emitted/verify | verify cycles | gates/output | draft ms | "
              "repair ms | verify ms | total ms/output |")
    print(header)
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in CELLS:
        d = cells[c]
        cyc = d["cycles"]
        ncyc = len(cyc)
        gen = int(d["stop"][2]) if d["stop"] else len(d["tokens"])
        proposed = sum(x["m"] - 1 for x in cyc)
        accepted = sum(x["A"] for x in cyc)
        emitted = sum(x["c"] for x in cyc) if cyc else gen
        gsum = sum(d["gates"].values())
        draft = sum(x["draft_ms"] for x in cyc)
        repair = sum(x["repair_ms"] for x in cyc)
        verify = sum(x["verify_ms"] for x in cyc)
        total = sum(x["total_ms"] for x in cyc)
        acc_v = accepted / ncyc if ncyc else 0.0
        emit_v = emitted / ncyc if ncyc else 0.0
        gates_out = gsum / gen if gen else 0.0
        ms_out = total / gen if gen else (1000.0 / d["tps"] if d["tps"] else 0)
        print(f"| {c} | {d['tps']:.2f} | {proposed} | {accepted} | "
              f"{acc_v:.3f} | {emit_v:.3f} | {ncyc} | {gates_out:.1f} | "
              f"{fmt_ms(draft)} | {fmt_ms(repair)} | {fmt_ms(verify)} | "
              f"{fmt_ms(ms_out)} |")

    print()
    print("## Acceptance depth histogram (A = accepted proposals per verify)")
    depth = max((max((x["A"] for x in cells[c]["cycles"]), default=0)
                 for c in CELLS), default=0)
    print("| cell | " + " | ".join(f"A={i}" for i in range(depth + 1)) + " |")
    print("|---" * (depth + 2) + "|")
    for c in CELLS:
        hist = [0] * (depth + 1)
        for x in cells[c]["cycles"]:
            if x["A"] <= depth:
                hist[x["A"]] += 1
        print(f"| {c} | " + " | ".join(str(h) for h in hist) + " |")

    print()
    print("## Output / stop parity versus MTP OFF")
    for c in CELLS:
        d = cells[c]
        same = d["tokens"] == off_tokens
        same_text = d["stdout"] == off["stdout"]
        print(f"- `{c}`: tokens_equal={same} text_equal={same_text} "
              f"stop={d['stop']}")

    print()
    print("## Per-cycle detail (cycle, n, m, A, c, draft/verify/repair/commit/total ms)")
    for c in CELLS:
        if not cells[c]["cycles"]:
            continue
        print()
        print(f"### {c}")
        print("| cycle | n | m | A | c | draft | verify | repair | commit | total |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for x in cells[c]["cycles"]:
            print(f"| {x['cycle']} | {x['n']} | {x['m']} | {x['A']} | "
                  f"{x['c']} | {x['draft_ms']:.1f} | {x['verify_ms']:.1f} | "
                  f"{x['repair_ms']:.1f} | {x['commit_ms']:.1f} | "
                  f"{x['total_ms']:.1f} |")


if __name__ == "__main__":
    main()
