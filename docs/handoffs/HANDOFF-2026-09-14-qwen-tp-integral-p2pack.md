# HANDOFF — 2026-09-14 — TP-integral P2 pack-contract (DeepSeek intacto)

Status: **contrato de rank-packs travado em CPU puro; execução inalterada; DeepSeek v4 TP-EP intacto.** Continua §143.40 (P2-scaffold).

## 1. Garantia DeepSeek

- Módulo novo `ds4_qwen_pack.h/.c` (só libc: stdio/stdlib/string/stdint) + ilha nova; zero chamadores na execução.
- `git diff -U0 ds4_tp.c ds4_tp.h ds4.c | grep -E "^[+-].*(cuda_tp_ep|metal_graph_cuda|dist_session|deepseek4)"` → vazio.
- Mudanças em arquivos existentes nesta entrega: `Makefile` (2 alvos aditivos + 2 `.PHONY`), docs e manifesto. Nenhum default, gate ou kernel tocado.

## 2. O que foi feito (A7/P2.1–2.3, formato)

- **Manifesto `DS4QPACK1` abi 1:** rank/world, `mode=expert_tp`, origem multipart (desc+bytes+fnv), alinhamento explícito (64), até 16 blobs com kind, range de experts, rows global/local, strides src+dst, blocos-K global/local, offset/bytes/FNV-1a64.
- **Layouts perfil congelado:** gate/up verbatim 640→320 rows por expert de todos os 512 (stride preservado, nunca presumido); down IQ4_NL 20→10 blocos por linha (360→180 B, stride 192); cheque de overflow u64 em todas as multiplicações.
- **Regras:** sem dequantizar/requantizar; PLE fora da arena por construção; writer tmp + rename atômico (dados + sidecar); validador estrito + `verify_files` com FNV por streaming (sem residency total).
- **Ilha `tests/test_qwen_pack_manifest.c`:** matemática (360→180→192; 512×2560×192=251658240), round-trip PASS, corrupção/overlap/magic/rank/layouts inválidos FAIL. **PASS** (CPU, /tmp, sem GPU/modelo).

Arquivos: `ds4_qwen_pack.h`, `ds4_qwen_pack.c`, `tests/test_qwen_pack_manifest.c`, `Makefile`, `plan_qwen.md` §143.41, `docs/AGENT.md`, este handoff.

## 3. Validação

- `test_qwen_pack_manifest` PASS (novo); `test_qwen_heads_partition`, `test_q5_kslice`, `test_q6_kslice` PASS; `test_qwen4exp_state` RC=0; `ds4_tp.o/ds4.o/ds4_qwen4exp.o` compilam sem erros.

## 4. Próximos

Packer de streaming GGUF→pack sobre o writer acima (sem RAM de modelo+cópia) + kernels selected/grouped K=320 + ilhas dos dois shards sem rede e par com EP-controle (P2 decisão). Depois P3 GDN-24 + estado owned. Sem promoção de default; sem HC fundido (A6).
