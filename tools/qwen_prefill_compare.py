#!/usr/bin/env python3
"""Compare DS4 Qwen prefill stage profiles against llama.cpp Vulkan op timings.

Inputs
------
  --ds4-profile LOG     ds4-bench log produced with DS4_QWEN_GPU_PROFILE=1
                        (contains "qwen GPU coarse profile" sections and
                        "qwen profile batch pos=... n=<chunk>" lines).
  --llama-profile LOG   llama.cpp log produced with GGML_VK_PERF_LOGGER=1
                        (contains "Vulkan Timings:" sections and
                        "Total time: <us> us." lines).
  --ds4-chunk N         tokens per DS4 prefill chunk (default 128).
  --llama-ubatch M      tokens per llama.cpp MUL_MAT graph (default 512).

What it does
------------
* Takes the last prefill profile section of each log (the steady-state one).
* Normalizes both sides to per-128-token cost and prints the raw normalized
  tables, then a workload-mapped table with effective GMAC/s and the DS4 gap.
* The workload map is the Qwen3.8-Flash-Next (qwen4exp) single-node profile:
  48 layers, 36 GDN + 12 QSA, 512 experts top-10, HC rank 320, n_embd 2560.

No GPU access, no dependencies beyond the standard library.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

DS4_STAGE_RE = re.compile(
    r"qwen GPU stage\s+(\S+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)%"
)
DS4_TOTAL_RE = re.compile(r"qwen GPU stage TOTAL closed=\d+\s+GPU_ms=([0-9.]+)")
DS4_BATCH_RE = re.compile(r"qwen profile batch pos=\d+ n=(\d+)")
LLAMA_OP_RE = re.compile(
    r"^(?P<op>.+?):\s+"
    r"(?P<count>\d+)\s+x\s+(?P<us>[0-9.]+)\s+us"
    r"(?:\s+=\s+(?P<total_us>[0-9.]+)\s+us)?"
)
LLAMA_TOTAL_RE = re.compile(r"^Total time:\s+([0-9.eE+-]+)\s+us\.")


def parse_ds4(path: str) -> tuple[dict[str, float], float, int]:
    """Return (stage -> GPU ms in one chunk, chunk GPU ms total, chunk tokens)."""
    with open(path, "r", errors="replace") as fh:
        lines = fh.readlines()

    sections: list[tuple[dict[str, float], float, int]] = []
    stages: dict[str, float] = {}
    total = None
    chunk = None
    for line in lines:
        m = DS4_BATCH_RE.search(line)
        if m:
            chunk = int(m.group(1))
        m = DS4_STAGE_RE.search(line)
        if m:
            stages[m.group(1)] = float(m.group(3))
        m = DS4_TOTAL_RE.search(line)
        if m:
            total = float(m.group(1))
            if chunk is not None and stages and chunk > 1:
                sections.append((stages, total, chunk))
            stages, total, chunk = {}, None, None
    if not sections:
        raise SystemExit(f"no complete DS4 prefill profile section in {path}")
    # median-cost prefill chunk: representative of the steady-state average
    sections.sort(key=lambda s: s[1])
    return sections[len(sections) // 2]


def parse_llama(path: str) -> tuple[dict[str, tuple[int, float]], float, int]:
    """Return (op key -> (count, total us) for one graph, graph total us, ubatch).

    llama.cpp perf logger prints one "Vulkan Timings:" block per submitted
    graph; the ubatch size is the second dimension of the MUL_MAT shapes.
    We keep the last complete block.
    """
    with open(path, "r", errors="replace") as fh:
        lines = fh.readlines()

    blocks: list[tuple[dict[str, tuple[int, float]], float]] = []
    ops: dict[str, tuple[int, float]] = {}
    total = None
    for line in lines:
        line = line.rstrip("\n")
        if line.startswith("----------------"):
            if ops and total is not None:
                blocks.append((ops, total))
            ops, total = {}, None
            continue
        m = LLAMA_TOTAL_RE.match(line)
        if m:
            total = float(m.group(1))
            continue
        m = LLAMA_OP_RE.match(line)
        if m:
            key = m.group("op").strip()
            count = int(m.group("count"))
            total_us = float(m.group("total_us") or m.group("us"))
            ops[key] = (count, total_us)
    if ops and total is not None:
        blocks.append((ops, total))
    if not blocks:
        raise SystemExit(f"no complete llama.cpp timing block in {path}")

    ops, total = blocks[-1]
    # ubatch = second dim of the most common MUL_MAT entry
    ubatch = 0
    for key in ops:
        m = re.search(r"\bm=\d+ n=(\d+) k=\d+", key)
        if m and "MUL_MAT" in key:
            ubatch = int(m.group(1))
            break
    return ops, total, ubatch


# ---------------------------------------------------------------------------
# Workload map (per token MACs, already summed over the model)
# ---------------------------------------------------------------------------

N_LAYERS = 48
N_GDN = 36
N_QSA = 12
N_EMBD = 2560


def gdn_qkv_macs() -> float:
    return N_GDN * 10240 * 2560


def gdn_z_macs() -> float:
    return N_GDN * 6144 * 2560


def gdn_ssm_out_macs() -> float:
    return N_GDN * 2560 * 6144


def qsa_proj_macs() -> float:
    # Q [24 heads x (query 256 + gate 256)] + K/V (2 heads x 256 each)
    return N_QSA * (12288 + 512 + 512) * 2560


def moe_gate_up_macs() -> float:
    return N_LAYERS * 10 * 2 * 640 * 2560


def moe_down_macs() -> float:
    return N_LAYERS * 10 * 2560 * 640


def router_macs() -> float:
    return N_LAYERS * 512 * 2560


def shared_gate_up_macs() -> float:
    return N_LAYERS * 2 * 640 * 2560


def shared_down_macs() -> float:
    return N_LAYERS * 2560 * 640


def hc_down_macs() -> float:
    return (N_LAYERS * 2) * 10240 * 320


def hc_up_macs() -> float:
    return (N_LAYERS * 2) * 320 * 10240


MAP = [
    # label, ds4 regex, llama regex, macs/token
    ("GDN qkv", r"batch_gdn_qkv_projection",
     r"MUL_MAT q[56]_K m=10240", gdn_qkv_macs()),
    ("GDN z (gate)", r"batch_gdn_control_attn_gate$",
     r"MUL_MAT q[56]_K m=6144", gdn_z_macs()),
    ("GDN ssm_out", r"batch_gdn_ssm_out$",
     r"MUL_MAT q6_K m=2560 n=\d+ k=6144", gdn_ssm_out_macs()),
    ("QSA q/k/v proj", r"batch_qsa_batched_proj$",
     r"MUL_MAT q[56]_K m=12288", qsa_proj_macs()),
    ("MoE gate/up", r"batch_moe_gate_up$",
     r"MUL_MAT_ID iq[23]_[a-z0-9_]+ m=640", moe_gate_up_macs()),
    ("MoE down", r"batch_moe_down_matmul$",
     r"MUL_MAT_ID iq4_nl m=2560", moe_down_macs()),
    ("Router", r"batch_moe_router_projection$",
     r"MUL_MAT f32 m=512", router_macs()),
    ("Shared gate/up", r"batch_moe_shared_gate_up$",
     r"MUL_MAT q[56]_K m=640", shared_gate_up_macs()),
    ("Shared down", r"batch_moe_shared_down$",
     r"MUL_MAT q8_0 m=2560 n=\d+ k=640", shared_down_macs()),
]


def match_ms(stages: dict[str, float], regex: str) -> tuple[float, list[str]]:
    rx = re.compile(regex)
    ms = 0.0
    names = []
    for name, value in stages.items():
        if rx.search(name):
            ms += value
            names.append(name)
    return ms, names


def match_llama(ops: dict[str, float], regex: str) -> float:
    rx = re.compile(regex)
    total = 0.0
    for key, value in ops.items():
        if rx.search(key):
            total += value
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds4-profile", required=True)
    ap.add_argument("--llama-profile", required=True)
    ap.add_argument("--ds4-chunk", type=int, default=128)
    ap.add_argument("--llama-ubatch", type=int, default=512)
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args()

    ds4_stages, ds4_gpu_ms, ds4_chunk = parse_ds4(args.ds4_profile)
    llama_ops, llama_total_us, llama_ub = parse_llama(args.llama_profile)

    # normalize everything to one 128-token unit
    ds4_norm = {k: v * 128.0 / ds4_chunk for k, v in ds4_stages.items()}
    llama_norm = {k: total / 1000.0 * 128.0 / llama_ub for k, (_, total) in llama_ops.items()}

    print(f"# DS4 chunk={ds4_chunk} GPU={ds4_gpu_ms:.1f} ms/chunk "
          f"-> {ds4_gpu_ms * 1000.0 / (ds4_chunk * 1000.0):.2f} ms/token")
    print(f"# llama.cpp ubatch={llama_ub} graph={llama_total_us/1000.0:.3f} ms "
          f"-> {llama_total_us / (llama_ub * 1000.0):.2f} ms/token")
    print(f"# normalized to per-128-token; ratio = DS4/llama (higher = worse)\n")

    print("## Workload-mapped comparison\n")
    print("| workload | DS4 ms/128tok | llama ms/128tok | ratio | DS4 GMAC/s | llama GMAC/s |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, ds4_rx, llama_rx, macs in MAP:
        ds4_ms, _ = match_ms(ds4_norm, ds4_rx)
        llama_ms = match_llama(llama_norm, llama_rx)
        if ds4_ms <= 0 or llama_ms <= 0:
            print(f"| {label} | {ds4_ms:.1f} | {llama_ms:.1f} | n/a | | |")
            continue
        ratio = ds4_ms / llama_ms
        ds4_g = (macs * 128 / (ds4_ms / 1000.0)) / 1e9
        llama_g = (macs * 128 / (llama_ms / 1000.0)) / 1e9
        print(f"| {label} | {ds4_ms:.1f} | {llama_ms:.2f} | {ratio:.1f}x | "
              f"{ds4_g:.0f} | {llama_g:.0f} |")

    print("\n## Raw DS4 stages (per 128 tokens, top %d)\n" % args.top)
    print("| stage | ms |")
    print("|---|---:|")
    for k, v in sorted(ds4_norm.items(), key=lambda kv: -kv[1])[: args.top]:
        print(f"| {k} | {v:.1f} |")

    print("\n## Raw llama.cpp ops (per 128 tokens, top %d)\n" % args.top)
    print("| op | ms |")
    print("|---|---:|")
    for k, v in sorted(llama_norm.items(), key=lambda kv: -kv[1])[: args.top]:
        print(f"| `{k}` | {v:.2f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
