# HANDOFF — 2026-09-14 — TP-integral P2-scaffold + P1-observabilidade (DeepSeek intacto)

Status: **andaime sem mudar execução; defaults = produção; DeepSeek v4 TP-EP bit-idêntico.** Continua §143.39 (P0/P1 fundação).

## 1. Garantia DeepSeek

- `git diff -U0 ds4_tp.c ds4_tp.h ds4.c ds4_qwen4exp.h ds4_qwen4exp.c | grep -E "^[+-].*(cuda_tp_ep|metal_graph_cuda|dist_session|deepseek4)"` → vazio.
- Bits novos de hello Qwen-gated (DeepSeek fica 0); contadores big-gate só com `model_family == QWEN`; partições sem chamadores na execução; `tp_bind` rejeita modos só em `ds4_engine_is_qwen4exp`.

## 2. O que foi feito

- **Modos §7.1:** `DS4_QWEN_EXPERT_MODE=ep|tp`, `DS4_QWEN_DENSE_MODE=replicated|heads`, `DS4_QWEN_HC_MODE` + bits `EXPERT_TP/DENSE_HEADS/HC_DISTRIBUTED` + 3 mismatch aborts. `ds4_engine_tp_bind` valida soletração e rejeita não-default (P2/P3/P4/P5 pendentes) — par aborta junto, nunca fallback silencioso.
- **Partições (puras):** `ds4_qwen_gdn_head_partition_contiguous`, `ds4_qwen_gdn_value_mask_grouped`, `ds4_qwen_qsa_head_partition` em `ds4_qwen4exp.h/.c`. Regras da auditoria: 24 contíguos + Q/K replicado (Q/K-contíguo documentado como errado), mapa módulo-16, 12Q+1KV, pares Q8_K, 12 blocos/rank.
- **Ilha:** `tests/test_qwen_heads_partition.c` + alvo `test-qwen-heads-partition` (padrão `test-qwen4exp-state`, CPU, sem GPU/modelo): cobertura, disjunção, sets exatos, Q/K por rank, alinhamento.
- **P1 obs:** `ds4_tp_qwen_big_gate_stats{,_get}` + incrementos nos 3 retornos do big-gate (só Qwen) + dump no `ds4_tp_free` atrás de TRACE. Decisões de transporte inalteradas.
- **Allowlist + manifesto:** 3 envs novos; `effective_expert/dense/hc_mode`.

Arquivos: `ds4_tp.h/.c`, `ds4.c`, `ds4_qwen4exp.h/.c`, `tests/test_qwen_heads_partition.c`, `Makefile`, `plan_qwen.md` §143.40, `docs/AGENT.md`, `run_with_monitor.sh`, este handoff.

## 3. Validação

- `tests/test_qwen_heads_partition` → PASS (novo).
- `tests/test_q5_kslice`, `tests/test_q6_kslice` → PASS; `test_qwen4exp_state` RC=0; build Vulkan OK.
- Sem run GPU pesado (ilhas leves apenas).

## 4. Próximos

P0 matriz 5× + perfil; P1.7 QSA A/B; P2 packs + kernels TP-expert (decisão no mesmo denso); P3 GDN-24 com estado local via particionador; P4/P5/P6. Não promover splits a default; não fundir via HC (A6); sem `FAST_MAX_ROWS=128` sem fragmentação.
