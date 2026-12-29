# Prompt de retomada — Qwen EP fronteira distribuída, continuação em 2026-09-18

Copie o bloco abaixo como primeira mensagem do agente amanhã.

---

Retome a campanha de scaling do Qwen (ds4) exatamente de onde paramos
(sessão de 16–17/09/2026). Leia primeiro, nesta ordem:

1. `docs/handoffs/SESSION_STATE-2026-09-17-qwen-boundary-latency.md`
2. `docs/handoffs/HANDOFF-2026-09-17-qwen-distributed-boundary-latency.md`
3. `docs/handoffs/HANDOFF-2026-09-16-qsa-head-ownership-island.md`
4. `docs/handoffs/HANDOFF-2026-09-16-e4c1-compact-ssm-out-island.md`
5. `docs/audits/REFERENCE-2026-09-15-qwen-scaling-ep-25gbe.md`
6. `plan_qwen.md` §§143.55–143.63

**Estado congelado:** produção EP (`DS4_QWEN_EXPERT_MODE=ep`), shared split
ON, vocab split ON, QSA/GDN dense OFF, TP-expert FROZEN, RDMA fast 64/4,
GTT-only. Binário **`1836a0f29f1b29bb...`** nos DOIS ranks (backups
`ds4.1836a0f2.bak` nos dois). Discos/pools limpos; nada rodando.

**Descoberta central da sessão passada (usar como base):** a fronteira
distribuída custa **~56 µs p50 (195 µs p95)** por gate, não 120–170 µs — os
números antigos vinham de perfil perturbativo e de contar o tail do produtor
GPU (T4→T5 ≈ 1,22 ms/gate, trabalho real). Ablação `NO_NETWORK` confirmou:
−2,4 ms/token (48 gates). Referência externa: NCCL 2 nós RoCE 16 KB ≈ 40 µs.

**Tarefa de hoje — Phase 1b: dividir os 56 µs do transporte.** No branch do
fast ring de `ds4_tp_big_gate_exchange` (ds4_tp.c), adicionar marcas T8/T9/T10
+ sub-fases (post_send begin/return, CQ completion, recv/copy-out do peer,
release signal), atrás de `DS4_QWEN_GATE_AUDIT` (sem printf no hot path).
Re-rodar o template do v67 (N=8; depois N=32) e refazer a tabela do
orçamento com p50/p95 por fase. Depois ranquear candidatos por µs/gate
removível — `<10` parar, `10–20` só se barato, `≥20` forte, `≥40` prioridade
— e implementar **UM** candidato atrás de rollback explícito, validando:
microbench focado, A/B na mesma sessão, EP story2k, decode N=128/256,
regressão de prefill, logits/trajetória, sampling, dmesg.

**Não fazer:** reabrir TP-expert; reabrir dense TP (QSA/GDN) sem orçamento
novo; mudar defaults sem evidência; mexer no DeepSeek.

**Protocolo obrigatório:** `scripts/vk-session-snapshot.sh` antes de qualquer
teste Vulkan; drenar pools (`drain_local.sh 62000`, `drain_worker.sh 44000`);
sincronizar o binário no worker ANTES do snapshot; dmesg pós-run; um processo
residente por vez (`/tmp/ds4.lock`). Armadilhas e comandos exatos estão na §4
e §5 do SESSION_STATE.
