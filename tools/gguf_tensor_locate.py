#!/usr/bin/env python3
"""Minimal GGUF header parser: locate one tensor's file offset/size per shard."""
import struct, sys, glob, os

def read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', 'replace')

def skip_val(f, t):
    # types: 0 u8,1 i8,2 u16,3 i16,4 u32,5 i32,6 f32,7 bool,8 str,9 arr,10 u64,11 i64,12 f64
    sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if t in sizes:
        f.read(sizes[t])
    elif t == 8:
        read_str(f)
    elif t == 9:
        it = struct.unpack('<I', f.read(4))[0]
        n = struct.unpack('<Q', f.read(8))[0]
        for _ in range(n):
            skip_val(f, it)
    else:
        raise ValueError(f'unknown kv type {t}')

def parse(path):
    with open(path, 'rb') as f:
        magic = f.read(4)
        assert magic == b'GGUF', magic
        ver = struct.unpack('<I', f.read(4))[0]
        n_tensors = struct.unpack('<Q', f.read(8))[0]
        n_kv = struct.unpack('<Q', f.read(8))[0]
        for _ in range(n_kv):
            read_str(f)
            t = struct.unpack('<I', f.read(4))[0]
            skip_val(f, t)
        res = []
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack('<I', f.read(4))[0]
            dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
            ttype = struct.unpack('<I', f.read(4))[0]
            off = struct.unpack('<Q', f.read(8))[0]
            res.append((name, dims, ttype, off))
        return ver, res

if __name__ == '__main__':
    for p in sorted(sys.argv[1:]):
        ver, tensors = parse(p)
        print(f'== {os.path.basename(p)} ver={ver} tensors={len(tensors)}')
        for name, dims, ttype, off in tensors:
            if 'per_layer_token_embd' in name:
                print(f'   {name} dims={dims} type={ttype} offset={off} size={os.path.getsize(p)}')
