# HANDOFF — 2026-09-14 — Execução AUDIT TP-integral 25GbE: P0/P1 fundação (DeepSeek intacto)

Status: **P0 contrato + P1 base implementados, defaults inalterados, DeepSeek v4 TP-EP bit-idêntico.** P2–P5 ficam com gates, sem kernel de produção trocado.

Binário validado: `33e71895702563c0` (build 14/09 pós-mudança). Ilhas Q5/Q6: **PASS**.

## 1. Garantia DeepSeek (exigência do usuário)

- Nenhum hunk toca `cuda_tp_ep`, `metal_graph_*`, `ds4_distributed.*`, `ds4_tp_gate/batch/big_exchange` (row path), ou o schedule DeepSeek/GLM.
- Bits novos de hello só para `model_family == QWEN4_EXP`; DeepSeek nunca seta → handshake bit-idêntico.
- `ds4_engine_tp_gate_schedule`: só comentário; valores inalterados.
- Prova: `git diff -U0 ds4_tp.c ds4_tp.h ds4.c | grep -E "^[+-].*(cuda_tp_ep|metal_graph_cuda|dist_session|deepseek)"` → vazio.

## 2. O que foi feito (auditoria §7–§8, P0/P1)

- **A8/P0 contrato:** `DS4_TP_HELLO_QWEN_SHARED_SPLIT` (1u<<4) + rejeição de assimetria; parsing unificado `ds4_tp_qwen_{attn,gdn,shared}_requested()` (fim da duplicação env entre `ds4_tp.c` e `ds4.c`); `run_with_monitor.sh` com 3 partes GGUF (bytes+sha256), total, Q6 SPV e config efetiva.
- **A4/P1 transporte (base):** `ds4_tp_qwen_fast_limits()`, `ds4_tp_gate_header_bytes()` (header exato, sem estimativa 64), `ds4_tp_qwen_fragments_for_rows()`; guard denso usa os mesmos valores do fast path e reporta frags; `ds4_qwen_collective_desc` + `format` logado atrás de `DS4_QWEN_TP_EP_TRACE` nos exchanges ATTN/GDN (fio inalterado).
- **A3/P1.7 QSA:** comentário cap-16 corrigido (auto-cap TP é 64); default segue token-wise; hatch `DS4_QWEN_TP_QSA_BATCHED_ALLOW=1` + `DS4_QWEN_QSA_BATCHED=1` para A/B cap 64 (ilhas, nunca default silencioso).
- **Allowlist:** `DS4_QWEN_TP_GDN_SPLIT`, `DS4_QWEN_TP_SHARED_SPLIT`, `DS4_QWEN_TP_QSA_BATCHED_ALLOW`.
- **Docs:** `plan_qwen.md` §143.39, `docs/AGENT.md` (P0/P1 foundation).

Arquivos: `ds4_tp.h`, `ds4_tp.c`, `ds4.c`, `run_with_monitor.sh`, `plan_qwen.md`, `docs/AGENT.md`, este handoff.

## 3. Validação

- `make build/vulkan/obj/ds4.o build/vulkan/obj/ds4_tp.o` + link `ds4` → OK (só warnings pré-existentes).
- `./tests/test_q5_kslice` → PASS (`cksum_check=PASS`); `./tests/test_q6_kslice` → PASS.
- Sem run GPU pesado nesta entrega (ilhas leves apenas); par/single aguardam P0 matriz.

## 4. Próximos (ordem da auditoria, com gates)

1. P0: matriz causal 5× intercalada mesmo build + perfil completo (HC/projeções/recorrência/QSA/MoE/head/peer).
2. P1: fechar fragmentação P1.3 + fallback simétrico + rede isolada + QSA A/B cap 64.
3. P2: packs + expert-TP vs EP (adotar só se vencer mesmo denso/schedule).
4. P3: GDN 24 value heads (Q/K replicados primeiro); P4: QSA 12+1 por rank + vocab; P5: HC condicional; P6: qualificação ≥10% decode, prefill ≤−2%.
5. Sincronizar binário com o worker (backup antes) antes do próximo par.

Não promover ATTN/GDN a default; não fundir ATTN/GDN+FFN através do HC (A6); não propor `FAST_MAX_ROWS=128` sem fragmentação.
