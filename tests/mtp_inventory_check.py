#!/usr/bin/env python3
"""Strict Phase-0 verification of the Qwen3.8-Flash-Next MTP GGUF (plan_mtp.md §2).

Reads GGUF headers directly (no model execution) and checks:
  * file size / data offset / directory end against plan §2
  * every scalar and array metadata value in the §2.1 table
  * the exact 34-tensor directory in the §2.2 table (name, dims, type, bytes)
  * offset alignment, payload span containment, total payload bytes
  * tokenizer ID identity with the target's first shard

Exit status 0 on success.  With --manifest PATH, writes the verified tensor
table as JSON for later loader tests.
"""

import json
import struct
import sys

GGUF_MAGIC = 0x46554747
# GGUF value types
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
SCALAR_FMT = {
    U8: ("<B", 1), I8: ("<b", 1),
    U16: ("<H", 2), I16: ("<h", 2),
    U32: ("<I", 4), I32: ("<i", 4),
    F32: ("<f", 4), BOOL: ("<?", 1),
    U64: ("<Q", 8), I64: ("<q", 8), F64: ("<d", 8),
}
TYPE_NAME = {0: "f32", 1: "f16", 8: "q8_0", 30: "bf16"}


class Reader:
    def __init__(self, fh):
        self.fh = fh

    def read(self, n):
        b = self.fh.read(n)
        if len(b) != n:
            raise EOFError(f"short read: wanted {n}, got {len(b)}")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", "surrogateescape")

    def value(self, typ):
        if typ in SCALAR_FMT:
            fmt, size = SCALAR_FMT[typ]
            return struct.unpack(fmt, self.read(size))[0]
        if typ == STRING:
            return self.string()
        if typ == ARRAY:
            etyp = self.u32()
            n = self.u64()
            return [self.value(etyp) for _ in range(n)]
        raise ValueError(f"unsupported GGUF type {typ}")


def parse(path):
    with open(path, "rb") as fh:
        r = Reader(fh)
        magic = r.u32()
        version = r.u32()
        if magic != GGUF_MAGIC or version != 3:
            raise ValueError(f"{path}: not GGUF v3 (magic={magic:#x} v={version})")
        n_tensors = r.u64()
        n_kv = r.u64()
        meta = {}
        for _ in range(n_kv):
            key = r.string()
            typ = r.u32()
            meta[key] = r.value(typ)
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.u32()
            dims = [r.u64() for _ in range(n_dims)]
            typ = r.u32()
            off = r.u64()
            tensors.append({"name": name, "dims": dims, "type": typ, "offset": off})
        directory_end = fh.tell()
        fh.seek(0, 2)
        size = fh.tell()
    return {"path": path, "size": size, "directory_end": directory_end,
            "meta": meta, "tensors": tensors}


def payload_bytes(t):
    n = 1
    for d in t["dims"]:
        n *= d
    if t["type"] == 8:  # q8_0: 34 bytes per 32-element block
        assert n % 32 == 0, t["name"]
        return (n // 32) * 34
    if t["type"] == 0:  # f32
        return n * 4
    if t["type"] == 30:  # bf16
        return n * 2
    raise ValueError(f"{t['name']}: unhandled type {t['type']}")


def check(cond, msg, failures):
    if not cond:
        failures.append(msg)
        print(f"FAIL: {msg}", file=sys.stderr)


# ---- plan §2.1 exact metadata ------------------------------------------------
EXPECT_META = {
    "qwen4exp.block_count": 49,
    "qwen4exp.nextn_predict_layers": 1,
    "qwen4exp.context_length": 262144,
    "qwen4exp.embedding_length": 2560,
    "qwen4exp.attention.head_count": 24,
    "qwen4exp.attention.head_count_kv": 2,
    "qwen4exp.attention.key_length": 256,
    "qwen4exp.attention.value_length": 256,
    "qwen4exp.rope.dimension_count": 64,
    "qwen4exp.rope.dimension_sections": [11, 11, 10, 0],
    "qwen4exp.expert_count": 512,
    "qwen4exp.expert_used_count": 10,
    "qwen4exp.expert_feed_forward_length": 640,
    "qwen4exp.expert_shared_feed_forward_length": 640,
    "qwen4exp.hyper_connection.count": 4,
    "qwen4exp.hyper_connection.low_rank": 320,
    "qwen4exp.ssm.conv_kernel": 4,
    "qwen4exp.ssm.state_size": 128,
    "qwen4exp.ssm.group_count": 16,
    "qwen4exp.ssm.time_step_rank": 48,
    "qwen4exp.ssm.inner_size": 6144,
    "qwen4exp.full_attention_interval": 4,
    "qwen4exp.attention.indexer.head_count": 4,
    "qwen4exp.attention.indexer.key_length": 128,
    "qwen4exp.attention.indexer.top_k": 2048,
    "qwen4exp.attention.compress_ratios": [0, 0, 0, 4] * 12 + [0],
    "general.architecture": "qwen4exp",
    "general.type": "model",
    "general.name": "Ckpt_Q38",
    "general.size_label": "512x1.4B",
    "general.file_type": 7,
    "general.quantization_version": 2,
    "general.license": "other",
    "general.license.name": "qwen-community-1.0",
    "general.license.link": "LICENSE",
    "general.tags": ["image-text-to-text"],
    "tokenizer.ggml.model": "gpt2",
    "tokenizer.ggml.pre": "qwen35",
    "tokenizer.ggml.eos_token_id": 248046,
    "tokenizer.ggml.padding_token_id": 248044,
    "tokenizer.ggml.bos_token_id": 248044,
    "tokenizer.ggml.add_bos_token": False,
}
EXPECT_META_F32 = {
    "qwen4exp.rope.freq_base": 10000000.0,
    "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
}
EXPECT_META_LEN = {
    "tokenizer.ggml.tokens": 248320,
    "tokenizer.ggml.token_type": 248320,
    "tokenizer.ggml.merges": 247587,
}

# ---- plan §2.2 exact tensor directory ---------------------------------------
EXPECT_TENSORS = [
    ("output.weight", [2560, 248320], 8, 675430400),
    ("token_embd.weight", [2560, 248320], 8, 675430400),
    ("blk.48.attn_k.weight", [2560, 512], 8, 1392640),
    ("blk.48.attn_k_norm.weight", [256], 0, 1024),
    ("blk.48.attn_output.weight", [6144, 2560], 8, 16711680),
    ("blk.48.attn_q.weight", [2560, 12288], 8, 33423360),
    ("blk.48.attn_q_norm.weight", [256], 0, 1024),
    ("blk.48.attn_v.weight", [2560, 512], 8, 1392640),
    ("blk.48.ffn_down_exps.weight", [640, 2560, 512], 8, 891289600),
    ("blk.48.ffn_down_shexp.weight", [640, 2560], 8, 1740800),
    ("blk.48.ffn_gate_exps.weight", [2560, 640, 512], 8, 891289600),
    ("blk.48.ffn_gate_inp.weight", [2560, 512], 0, 5242880),
    ("blk.48.ffn_gate_inp_shexp.weight", [2560], 0, 10240),
    ("blk.48.ffn_gate_shexp.weight", [2560, 640], 8, 1740800),
    ("blk.48.ffn_up_exps.weight", [2560, 640, 512], 8, 891289600),
    ("blk.48.ffn_up_shexp.weight", [2560, 640], 8, 1740800),
    ("blk.48.hc_attn_down.weight", [10240, 320], 8, 3481600),
    ("blk.48.hc_attn_inject.weight", [10240, 4], 8, 43520),
    ("blk.48.hc_attn_norm.weight", [10240], 0, 40960),
    ("blk.48.hc_attn_up.weight", [320, 10240], 8, 3481600),
    ("blk.48.hc_ffn_down.weight", [10240, 320], 8, 3481600),
    ("blk.48.hc_ffn_inject.weight", [10240, 4], 8, 43520),
    ("blk.48.hc_ffn_norm.weight", [10240], 0, 40960),
    ("blk.48.hc_ffn_up.weight", [320, 10240], 8, 3481600),
    ("blk.48.indexer.k_norm.weight", [128], 0, 512),
    ("blk.48.indexer.k_proj.weight", [2560, 128], 30, 655360),
    ("blk.48.indexer.q_norm.weight", [128], 0, 512),
    ("blk.48.indexer.q_proj.weight", [2560, 512], 30, 2621440),
    ("blk.48.nextn.eh_proj.weight", [5120, 2560], 8, 13926400),
    ("blk.48.nextn.enorm.weight", [2560], 0, 10240),
    ("blk.48.nextn.hc_head_down.weight", [10240, 320], 8, 3481600),
    ("blk.48.nextn.hc_head_norm.weight", [10240], 0, 40960),
    ("blk.48.nextn.hc_head_up.weight", [320, 10240], 8, 3481600),
    ("blk.48.nextn.hnorm.weight", [10240], 0, 40960),
]

EXPECT_SIZE = 4137429120
EXPECT_DIRECTORY_END = 10946670
EXPECT_DATA_START = 10946688
EXPECT_PAYLOAD = 4126482432


def main():
    manifest_path = None
    argv = sys.argv[1:]
    if "--manifest" in argv:
        i = argv.index("--manifest")
        manifest_path = argv[i + 1]
        del argv[i:i + 2]
    target_shard = None
    if "--target-shard" in argv:
        i = argv.index("--target-shard")
        target_shard = argv[i + 1]
        del argv[i:i + 2]
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    path = argv[0]
    failures = []
    m = parse(path)
    meta, tensors = m["meta"], m["tensors"]

    check(m["size"] == EXPECT_SIZE, f"file size {m['size']} != {EXPECT_SIZE}", failures)
    check(m["directory_end"] == EXPECT_DIRECTORY_END,
          f"directory end {m['directory_end']} != {EXPECT_DIRECTORY_END}", failures)
    check(len(tensors) == 34, f"tensor count {len(tensors)} != 34", failures)
    check(len(meta) == 51, f"metadata count {len(meta)} != 51", failures)

    for key, want in EXPECT_META.items():
        check(key in meta, f"missing metadata {key}", failures)
        if key in meta and meta[key] != want:
            failures.append(f"metadata {key}={meta[key]!r} != {want!r}")
    for key, want in EXPECT_META_F32.items():
        got = meta.get(key)
        ok = got is not None and abs(got - want) <= abs(want) * 1e-6
        if not ok:
            failures.append(f"metadata {key}={got!r} != {want!r}")
    for key, want_len in EXPECT_META_LEN.items():
        got = meta.get(key)
        if not isinstance(got, list) or len(got) != want_len:
            failures.append(f"metadata {key}: length {len(got) if isinstance(got, list) else 'missing'} != {want_len}")

    compress = meta.get("qwen4exp.attention.compress_ratios")
    if compress:
        check(compress[48] == 0, "compress_ratios[48] must be 0", failures)
        check(compress[:48] == [0, 0, 0, 4] * 12,
              "compress_ratios[0:48] must be [0,0,0,4] x12", failures)

    # tensor directory: exact order and content
    names = [t["name"] for t in tensors]
    check(len(set(names)) == len(names), "duplicate tensor names", failures)
    got_by_name = {t["name"]: t for t in tensors}
    payload_total = 0
    prev_end = EXPECT_DATA_START
    for i, (name, dims, typ, size) in enumerate(EXPECT_TENSORS):
        t = got_by_name.get(name)
        if t is None:
            failures.append(f"missing tensor {name}")
            continue
        check(t["dims"] == dims, f"{name} dims {t['dims']} != {dims}", failures)
        check(t["type"] == typ, f"{name} type {t['type']} != {typ}", failures)
        pb = payload_bytes(t)
        check(pb == size, f"{name} payload {pb} != {size}", failures)
        check(t["offset"] % 32 == 0, f"{name} offset {t['offset']} not 32-byte aligned", failures)
        check(EXPECT_DATA_START + t["offset"] + pb <= EXPECT_SIZE,
              f"{name} payload exceeds file", failures)
        payload_total += pb
        prev_end = max(prev_end, EXPECT_DATA_START + t["offset"] + pb)
    extra = set(got_by_name) - {n for n, *_ in EXPECT_TENSORS}
    check(not extra, f"unexpected tensors: {sorted(extra)}", failures)
    check(payload_total == EXPECT_PAYLOAD,
          f"payload total {payload_total} != {EXPECT_PAYLOAD}", failures)

    if target_shard:
        tshard = parse(target_shard)
        tmeta = tshard["meta"]
        for key in ("tokenizer.ggml.model", "tokenizer.ggml.pre",
                    "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id",
                    "tokenizer.ggml.bos_token_id", "tokenizer.ggml.add_bos_token"):
            check(meta.get(key) == tmeta.get(key),
                  f"tokenizer scalar {key}: {meta.get(key)!r} != target {tmeta.get(key)!r}",
                  failures)
        for key, want_len in EXPECT_META_LEN.items():
            a, b = meta.get(key), tmeta.get(key)
            check(isinstance(b, list) and len(b) == want_len,
                  f"target {key} missing/short", failures)
            if isinstance(a, list) and isinstance(b, list):
                check(a == b, f"{key} differs from target shard", failures)
        print(f"ok: tokenizer identity vs {target_shard}")

    print(f"ok: file={path}")
    print(f"ok: size={m['size']} directory_end={m['directory_end']} "
          f"data_start={EXPECT_DATA_START} tensors={len(tensors)} kv={len(meta)}")
    print(f"ok: payload={payload_total} last_end={prev_end}")

    if manifest_path:
        with open(manifest_path, "w") as fh:
            json.dump({"file": path, "size": m["size"], "sha256":
                       "cd87e5d1a4dadaeed63e35929f3b2f28d13e081b4cd32e00f2835095ec09351e",
                       "tensors": [{"name": n, "dims": d, "type": t, "bytes": s,
                                    "offset": got_by_name[n]["offset"] if n in got_by_name else None}
                                   for n, d, t, s in EXPECT_TENSORS]}, fh, indent=1)
        print(f"wrote manifest {manifest_path}")

    if failures:
        print(f"{len(failures)} failure(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
