# HANDOFF — 2026-09-14 — TP-integral P2 packer streaming (DeepSeek intacto)

Status: **`tools/qwen_tp_pack` funcional em CPU; execução inalterada; DeepSeek v4 TP-EP intacto.** Fecha P2.1; continua §143.41 (pack-contract).

## 1. Garantia DeepSeek

- Ferramenta nova só-libc (`tools/qwen_tp_pack.c` + `ds4_qwen_pack.c`); nenhum linkage com engine/GPU/transporte; zero chamadores na execução.
- `git diff -U0 ds4_tp.c ds4_tp.h ds4.c | grep -E "^[+-].*(cuda_tp_ep|metal_graph_cuda|dist_session|deepseek4)"` → vazio.
- Em arquivos existentes: `Makefile` aditivo, `ds4_qwen_pack.*` (contrato), docs. Nenhum default/gate/kernel.

## 2. O que foi feito

- **Descoberta GGUF:** header v3 + diretório por preads limitados (32 MiB), índice multipart (duplicata aborta), `general.alignment`, `data_start` único pós-diretório. **Bug real corrigido:** `data_start` por-tensor punha bytes do diretório no pack (achado via hexdump `blk.0.ffn_down` no offset 0).
- **Tipos:** F32/F16/Q8_0/Q5_K/Q6_K/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ4_NL/BF16; resto aborta. Camadas por `blk.N.ffn_down_exps.weight` contíguas; fused preferido com aviso; experts concordantes; tudo halvável; tamanhos anti-overflow; `--list` planeja sem escrever (rank 0).
- **Cópia:** gate/up verbatim por metades (fused vira GATE+UP com `src_base`); down 10 blocos/linha, stride 192 zerado. Teto residente 1 GiB/blob (real 240 MiB). Origem: Σ tamanhos + FNV(tamanho, n_tensors, 64 KiB) por parte.
- **Contrato:** entrada +layer_begin/end, `src_base`, row_begin; kind UP=4; cap 192; `rows_layout` genérico; validador por kind. Ilha do manifesto atualizada.
- **Ilha `tests/test_qwen_pack_tool`:** GGUF sintético 2-shard, `--list`/r0/r1, verify, mismatch FAIL, 6 entradas, bytes exatos, rejeições. **PASS.**

Arquivos: `tools/qwen_tp_pack.c`, `tests/test_qwen_pack_tool.c`, `ds4_qwen_pack.h/.c`, `tests/test_qwen_pack_manifest.c`, `Makefile`, `plan_qwen.md` §143.42, `docs/AGENT.md`, este handoff.

## 3. Validação

- pack-tool, pack-manifest, heads, Q5, Q6 — 5× PASS; `test_qwen4exp_state` RC=0; objetos Vulkan OK. Sem GPU/modelo real.

## 4. Próximos

Pack real (3 partes → 2 packs, verify, GB/tempo) → kernels K=320 + ilhas sem rede → par EP-controle (P2 decisão) → P3 GDN-24. Sem default novo; sem HC fundido (A6).
