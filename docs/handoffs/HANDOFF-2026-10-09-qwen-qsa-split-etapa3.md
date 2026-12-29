# HANDOFF — Qwen #3 etapa 3: split QSA 12/24 por heads no prefill (2026-10-09)

Campanha #3 (etapa 3) do
[AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8, na sequência do
[PLAN-2026-10-08-qwen-heads-split.md](PLAN-2026-10-08-qwen-heads-split.md)
(etapas 1 e 2 = [stage1.txt](../audits/artifacts/qwen-gdn-split-20261008/stage1.txt)
e [stage2.txt](../audits/artifacts/qwen-gdn-split2-20261009/stage2.txt)).

**Artefato principal**: [qsa.txt](../audits/artifacts/qwen-qsa-split-20261009/qsa.txt)
(runs em `docs/audits/artifacts/qwen-qsa-split-20261009/`).

## Objetivo

Particionar o caminho QSA (full attention a cada 4 camadas) por heads
50/50: cada rank computa 12 das 24 query heads e a janela de K
correspondente da output projection, mantendo o indexer/seleção global e
um gate ATTN por camada/chunk.

## Desenho implementado

- **Partição contígua 12/12**: rank 0 = query heads 0–11 → KV head 0;
  rank 1 = 12–23 → KV head 1 (GQA 12:1).
- **KV cache full-width e replicado**: as projeções K/V e o indexer
  continuam replicados e idênticos nos dois ranks; a janela só muda as
  query heads locais e o mapeamento local→KV global.  Decode e fallback
  token-wise **não mudam**.
- **Shaders** `vk_qwen_attention_indexed_online_batch{,_h4}.comp`: novos
  campos `q_head_offset`/`kv_group` no push constant;
  `kv_head = (q_head_offset + head) / kv_group` (0 = replicado).  O
  caminho WMMA opt-in fica fora da janela.
- **Host** `ds4_gpu_qwen_attention_indexed_online_batch_tensor`: aceita
  `n_head` local (12) com `n_head_kv=2` + offset/grupo; strides compactos.
- **ds4.c** (`qwen_vulkan_full_attention_batch_device`, env
  `DS4_QWEN_DENSE_QSA_SPLIT=1`, grafo ordered-batch, `attn_output` Q8_0,
  transporte uniforme): `attn_q` em **row-window de 6144 linhas** via
  `qwen_vulkan_gdn_project_rows_compact` (novo helper batched),
  `split_q_gate`/norm/RoPE com `n_head=12`, atenção com a janela,
  `f16_round`/`sigmoid` na janela, output em **K-slice Q8_0 compacto**
  (`ds4_gpu_matmul_q8_0_kslice_compact_batch_tensor`, k_off 0/3072) +
  `qwen_vulkan_attn_output_tp_exchange` (slot ATTN já validado).

## Qualificação

- **Oráculo novo `tests/test_qsa_head_window`** (`make test-qsa-head-window`):
  janela (offset 0/12, kv_group 12) vs caminho replicado 24-head —
  **bit-exato `0,000e+00`** nos kernels H4 e scalar; erro vs oráculo CPU
  só o arredondamento BF16 (9,1e-04).  `test_qsa_head_ownership`
  (decode 12Q + 1 KV local, split-K raw) segue **PASS**.
- **E2E no par 50/50** (prompt 979 tok, ctx 2048): prefill
  **14,63 → 15,12 t/s (+3,7%)**, geração neutra.
- **Perfil W por M64**: `batch_qsa_proj_attn_q` 200,2→80,8 ms (−60%),
  QSA total 294,8→166,6 (−43%).  A output projection só cai 11%
  (`kslice_tiled` 2×32 limitado por banda de peso ~139 GB/s vs ~235 GB/s
  do toktile) — kslice com geometria toktile recuperaria ~25 ms/M64.
- **Trajetória**: prompt curto **OFF×ON 16/16 idênticos drift 0,000**;
  longo ON×ON e OFF×OFF 16/16, OFF×ON 1ª divergência no step 1 em
  near-tie (m=0,14, drift pré 0,205) — mesma classe aceita das etapas 1/2.
- **Flake**: a COMMON-RISK do fast-RDMA (audit §6) atingiu ~50% dos runs
  **nos dois braços** (ON 2/4 falhas, OFF 2/4) — não agrava além do
  baseline do dia.

## Estado / promoção

- **Opt-in** `DS4_QWEN_DENSE_QSA_SPLIT=1` (default off), como o prefill
  do GDN: ganho real e mecanismo bit-exato, mas a promoção a default fica
  condicionada à resolução da flake de transporte (§6).
- Binário da campanha `42cc1b9e18636036` (L+W, reprodutível).
- **Nada commitado.**

## Pendências

1. **QSA decode M=1** (~7 ms/token W): falta `kv_head_base`/`n_kv_groups`
   no kernel split-K raw (`vk_qwen_attention_indexed_tiled_raw_splitk`)
   e o mesmo plumbing de projeção/atenção/output no caminho M=1; o
   mecanismo já está provado pela ilha `test_qsa_head_ownership`.
2. **kslice toktile** da output QSA (~25 ms/M64 W).
3. Requalificar o prefill do GDN (etapa 2) após a flake e promover o
   conjunto (T3).

## Como reproduzir

```bash
# oráculos locais
make -j16 test-qsa-head-window test-qsa-head-ownership
# E2E no par (Xorg, admissão real)
VK_QUEUE_ALLOW_DESKTOP=1 scripts/vk-queue.sh --detach \
  docs/audits/artifacts/qwen-qsa-split-20261009/queue-ab.queue
```
