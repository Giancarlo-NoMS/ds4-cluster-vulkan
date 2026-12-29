/* Qwen rank-pack contract for integral TP (AUDIT-2026-09-14 A7/P2).
 *
 * In expert-TP every rank owns half of the intermediate domain of EVERY
 * expert (gate/up rows [0,320)/[320,640), down K halved 640->320), so the
 * EP loader — which maps contiguous runs of whole experts — cannot express
 * the layout: the down halves are 180-byte slices interleaved across pages.
 * Rank-packs are compact per-rank files written once from the GGUF parts
 * WITHOUT dequantizing/requantizing the weights, plus a strict manifest.
 *
 * This module is pure CPU with no GPU/transport/model deps (only libc), so
 * islands run anywhere.  DeepSeek never includes it.  It is not consulted
 * by any execution path yet — scaffolding whose validator gates P2.
 *
 * Layout facts encoded here (frozen Qwen profile):
 *   IQ4_NL block = 18 bytes over 32 values (2 B scale + 16 B nibbles).
 *   Expert down row: K=640 -> 20 blocks = 360 B; local half = 10 blocks
 *   = 180 B, padded to the pack alignment (64 -> stride 192).
 *   Gate/up rows are copied verbatim (no requantize); the manifest records
 *   both src and dst strides so `original_stride == local_stride` is never
 *   silently presumed.
 */
#ifndef DS4_QWEN_PACK_H
#define DS4_QWEN_PACK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define DS4_QWEN_PACK_ABI_V1 1u
#define DS4_QWEN_PACK_MAGIC "DS4QPACK1"
#define DS4_QWEN_PACK_MAX_ENTRIES 192u
#define DS4_QWEN_PACK_ALIGN_DEFAULT 64u
/* Text-manifest layout revision.  v2 adds per-entry `type` and the header
 * `layout_version`/`origin_id` fields; v1 files remain parseable (missing
 * optional fields default to 0/"-"). */
#define DS4_QWEN_PACK_LAYOUT_V1 1u
#define DS4_QWEN_PACK_LAYOUT_V2 2u

/* Blob kinds.  GATE/UP are the two row-halves of the expert intermediate
 * domain (separate tensors, or the gate/up sections of a fused tensor);
 * DOWN is the K-halved down projection; VERBATIM covers future
 * GDN/QSA/vocab shards with explicit dims. */
enum {
    DS4_QWEN_PACK_KIND_EXPERT_GATE = 1,
    DS4_QWEN_PACK_KIND_EXPERT_DOWN = 2,
    DS4_QWEN_PACK_KIND_VERBATIM = 3,
    DS4_QWEN_PACK_KIND_EXPERT_UP = 4,
};

/* Quant facts (frozen profile; kept as named constants, not magic). */
#define DS4_QWEN_PACK_IQ4_NL_BLOCK_VALUES 32u
#define DS4_QWEN_PACK_IQ4_NL_BLOCK_BYTES 18u
#define DS4_QWEN_PACK_EXPERT_FF 640u
#define DS4_QWEN_PACK_EXPERT_FF_HALF 320u

typedef struct {
    uint32_t kind;             /* one of the KIND values above */
    uint32_t layer_begin;      /* inclusive source layer */
    uint32_t layer_end;        /* exclusive source layer */
    uint32_t expert_begin;     /* inclusive global expert id */
    uint32_t expert_end;       /* exclusive */
    /* Row domain (GATE/UP: owned rows [src_base+row_begin,
     * src_base+row_begin+local_rows) of src_rows source rows, where src_base
     * selects the gate (0) or up (dim1/2) section of a fused tensor and
     * row_begin is section-relative; DOWN/VERBATIM: src_base and row_begin
     * are 0 and every output row is owned.  Rank ownership is rank-implied
     * (rank 0 = low half, rank 1 = high half); the packer asserts it, the
     * loader relies on it. */
    uint64_t src_rows;         /* source rows per expert (tensor dim1) */
    uint64_t src_base;         /* section base rows (fused-up = dim1/2) */
    uint64_t row_begin;        /* first owned row within the section */
    uint64_t global_rows;      /* rows of the owned section (info) */
    uint64_t src_row_bytes;    /* source stride (informational, unpadded) */
    uint64_t local_rows;       /* rows present locally per expert */
    uint64_t local_row_bytes;  /* destination stride (post-align) */
    uint64_t k_blocks_global;  /* K-domain blocks per row (down kind) */
    uint64_t k_blocks_local;   /* owned K blocks per row (down kind) */
    uint64_t file_offset;      /* byte offset of this blob in the pack */
    uint64_t file_bytes;       /* blob length in bytes */
    uint64_t fnv;              /* FNV-1a64 over the blob bytes */
    uint32_t type;             /* GGUF tensor type (R06: DS4_TENSOR_* value;
                                * 0 = legacy/untyped manifest) */
} ds4_qwen_pack_entry;

typedef struct {
    char magic[16];            /* DS4QPACK1 */
    uint32_t abi;              /* 1 */
    uint32_t rank;
    uint32_t world;            /* 2 */
    char mode[16];             /* expert_tp */
    char origin_desc[128];     /* caller-supplied origin tag, no newline */
    uint64_t origin_bytes;     /* multipart GGUF total, 0 if unknown */
    uint64_t origin_fnv;       /* FNV over origin identity string, 0 if n/a */
    uint32_t align;            /* entry-start alignment */
    uint32_t layout_version;   /* DS4_QWEN_PACK_LAYOUT_* (0 = v1 legacy) */
    char origin_id[96];        /* content identity of the source generation;
                                * 64-hex sha256 over the per-part hashes, or
                                * "-" when absent (R06) */
    uint32_t entry_count;
    ds4_qwen_pack_entry entries[DS4_QWEN_PACK_MAX_ENTRIES];
} ds4_qwen_pack_manifest;

/* FNV-1a64 over bytes (checksums only, not security). */
uint64_t ds4_qwen_pack_fnv(const void *data, uint64_t len);

/* Layout: gate/up verbatim halves.  rank 0 owns rows [0,320), rank 1
 * [320,640) of every expert in [expert_begin, expert_end).  row_bytes is
 * the measured GGUF row stride; the pack copies it unchanged.  Fills kind
 * (GATE), layer/expert ranges, rows and byte counts; row_begin follows the
 * rank-implied half; offset/fnv are set by the writer.  The UP twin below
 * differs only in kind. */
bool ds4_qwen_pack_expert_gate_up_layout(uint32_t rank, uint32_t expert_begin,
                                          uint32_t expert_end,
                                          uint64_t row_bytes,
                                          ds4_qwen_pack_entry *out);
bool ds4_qwen_pack_expert_up_layout(uint32_t rank, uint32_t expert_begin,
                                     uint32_t expert_end, uint64_t row_bytes,
                                     ds4_qwen_pack_entry *out);
/* Generic row-half layout for GATE/UP (fused sections included): blob =
 * section rows [row_begin,row_begin+local_rows), where the section is
 * [src_base,src_base+section_rows) of src_rows source rows.  Plain tensors:
 * src_base=0, section_rows=src_rows.  Fused-up: src_base=dim1/2. */
bool ds4_qwen_pack_expert_rows_layout(uint32_t kind, uint32_t layer,
                                       uint32_t expert_begin,
                                       uint32_t expert_end, uint64_t src_rows,
                                       uint64_t src_base, uint64_t row_begin,
                                       uint64_t local_rows,
                                       uint64_t section_rows,
                                       uint64_t row_bytes,
                                       ds4_qwen_pack_entry *out);

/* Layout: down K-halves.  Each of global_rows output rows holds
 * k_blocks_global IQ4_NL blocks (20 for K=640); the rank owns
 * k_blocks_global/2 contiguous blocks.  local_row_bytes becomes
 * align_up(blocks_local*18, align).  Requires even block counts. */
bool ds4_qwen_pack_expert_down_layout(uint32_t rank, uint32_t layer,
                                       uint32_t expert_begin,
                                       uint32_t expert_end,
                                       uint64_t global_rows,
                                       uint64_t k_blocks_global,
                                       uint32_t align,
                                       ds4_qwen_pack_entry *out);

/* Structural validation only (no I/O): magic/abi/rank/world/mode, entry
 * bounds against data_bytes, pairwise non-overlap, offset alignment,
 * row math (bytes == experts*rows*stride), down block math. */
bool ds4_qwen_pack_manifest_validate(const ds4_qwen_pack_manifest *m,
                                     uint64_t data_bytes,
                                     uint32_t expect_rank,
                                     uint32_t expect_world);

/* Application-level validation (R04, required before inference): the
 * manifest must describe exactly one GATE + one UP + one DOWN entry per
 * layer in [0,n_layers), with full expert coverage [0,n_experts), the
 * rank-implied owned half (row_begin == rank*expert_ff/2, local_rows ==
 * expert_ff/2 for gate/up; k_blocks_local == k_blocks_global/2 for down),
 * no duplicate (kind,layer) pairs, and the expected geometry (row bytes,
 * down rows and K blocks).  Types, when present (!= 0), are matched
 * against the engine's expectations (gate/up must equal gate_type/up_type;
 * down must equal down_type).  The real model mixes IQ2_XS (740-B gate
 * rows) and IQ3_XXS (980-B) layers, so per-layer overrides take
 * precedence when non-zero.  This is what removes the bind abort: the
 * consumer fails loudly instead of trusting rank-implied ownership. */
typedef struct {
    uint32_t n_layers;         /* expected layer count (e.g. 48) */
    uint32_t n_experts;        /* expected expert count (e.g. 512) */
    uint64_t expert_ff;        /* full gate/up rows per expert (640) */
    uint64_t gate_row_bytes;   /* default gate/up row stride (740) */
    uint64_t down_rows;        /* down output rows per expert (2560) */
    uint64_t down_k_blocks;    /* down K blocks global (20) */
    uint64_t down_row_bytes;   /* down local row stride (192) */
    uint64_t align;            /* required entry alignment (64) */
    uint32_t gate_type;        /* default gate/up GGUF type (17) */
    uint32_t up_type;
    uint32_t down_type;        /* down GGUF type (20) */
    /* Per-layer overrides (0 = use the default above).  The real model
     * has IQ3_XXS layers with 980-B gate rows among IQ2_XS 740-B ones. */
    uint16_t layer_gate_row_b[64];
    uint16_t layer_up_row_b[64];
    uint16_t layer_gate_type[64];
    uint16_t layer_up_type[64];
} ds4_qwen_pack_app_expect;

bool ds4_qwen_pack_manifest_validate_application(
        const ds4_qwen_pack_manifest *m,
        const ds4_qwen_pack_app_expect *e);

/* Strict sidecar parse (key=value, [entryN] sections, '#' comments). */
bool ds4_qwen_pack_manifest_parse(const char *path,
                                  ds4_qwen_pack_manifest *out);
bool ds4_qwen_pack_manifest_write(const char *path,
                                  const ds4_qwen_pack_manifest *m);

/* Expected manifest path for a pack data path ("<data>.manifest"). */
void ds4_qwen_pack_manifest_path(const char *data_path, char *out,
                                 size_t out_len);

/* Generation-pointer resolution (R05).  The publisher writes immutable
 * generation files <base>.r<rank>.<gen> + <base>.r<rank>.<gen>.manifest
 * and publishes a single atomic pointer <base>.r<rank>.current
 * containing the generation id.  This resolver reads only that small
 * file and fills the two paths.  Returns false when no pointer exists
 * (legacy packs: caller falls back to <base>.r<rank> + .manifest). */
bool ds4_qwen_pack_resolve_current(const char *base_path, uint32_t rank,
                                   char *data_path, size_t data_len,
                                   char *manifest_path, size_t man_len);

/* Streaming writer: blobs appended in order, manifest sealed on commit.
 * Files start as tmp_path (+".manifest.tmp") and are renamed atomically. */
typedef struct ds4_qwen_pack_writer ds4_qwen_pack_writer;
bool ds4_qwen_pack_writer_begin(ds4_qwen_pack_writer **out,
                                const char *tmp_data_path,
                                const ds4_qwen_pack_manifest *header);
bool ds4_qwen_pack_writer_append(ds4_qwen_pack_writer *w,
                                 const ds4_qwen_pack_entry *tpl,
                                 const void *data, uint64_t len);
bool ds4_qwen_pack_writer_commit(ds4_qwen_pack_writer **w,
                                 const char *final_data_path,
                                 const char *manifest_path);
void ds4_qwen_pack_writer_abort(ds4_qwen_pack_writer **w);

/* Full verification: parse sidecar, structural validate, recompute every
 * entry FNV over the data file. */
bool ds4_qwen_pack_verify_files(const char *manifest_path,
                                const char *data_path,
                                uint32_t expect_rank, uint32_t expect_world);

/* --- runtime loader (P2.4): mmap pack + per-(layer,kind) lookup ---
 *
 * Maps the pack read-only and indexes entries so kernels can resolve an
 * expert body with local strides.  Byte math: blob holds experts in order;
 * for row kinds, expert e's section starts at e*local_rows*stride and the
 * owned row r sits at (r - row_begin)*stride; for down kinds every output
 * row is present and the owned K-blocks start at k_blocks_local*18*(rank
 * half), which the caller supplies via rank.  No execution path uses this
 * yet; the K=320 kernels and their islands consume it next. */
typedef struct ds4_qwen_pack_loader ds4_qwen_pack_loader;

bool ds4_qwen_pack_loader_open(const char *manifest_path,
                               const char *data_path,
                               uint32_t expect_rank, uint32_t expect_world,
                               bool verify_fnv,
                               ds4_qwen_pack_loader **out);
/* R04 variant: also runs the application-level validator.  Production
 * consumers (the engine TP path) must use this. */
bool ds4_qwen_pack_loader_open_ex(const char *manifest_path,
                                  const char *data_path,
                                  uint32_t expect_rank,
                                  uint32_t expect_world,
                                  bool verify_fnv,
                                  const ds4_qwen_pack_app_expect *app,
                                  ds4_qwen_pack_loader **out);
void ds4_qwen_pack_loader_close(ds4_qwen_pack_loader *l);

/* Entry index by (kind, layer): returns entry_count on miss. */
uint32_t ds4_qwen_pack_loader_find(const ds4_qwen_pack_loader *l,
                                   uint32_t kind, uint32_t layer);
const ds4_qwen_pack_entry *ds4_qwen_pack_loader_entry(
        const ds4_qwen_pack_loader *l, uint32_t index);
/* Absolute byte offset of an expert's first owned byte within the pack. */
bool ds4_qwen_pack_loader_expert_offset(const ds4_qwen_pack_loader *l,
                                        uint32_t index, uint32_t expert,
                                        uint64_t *offset_out);

/* Pack map base + size (P04: consumers need the host pointer/size to
 * register the pack with the GPU address table).  The map stays owned by
 * the loader; the caller must not unmap it. */
const void *ds4_qwen_pack_loader_map(const ds4_qwen_pack_loader *l);
uint64_t ds4_qwen_pack_loader_bytes(const ds4_qwen_pack_loader *l);
const ds4_qwen_pack_manifest *ds4_qwen_pack_loader_manifest(
        const ds4_qwen_pack_loader *l);

#endif /* DS4_QWEN_PACK_H */
