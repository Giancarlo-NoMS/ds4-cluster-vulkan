# SESSION STATE — 2026-09-17 — Qwen EP: ilhas densas fechadas + fronteira distribuída medida

> **SUPERSEDED (mesmo dia, sessão #2):** o estado congelado atual está em
> `SESSION_STATE-2026-09-17-qwen-fast-ring-staging.md` (staging WC
> promovido, binário `412b5f7a…`). Este arquivo fica como histórico da
> medição da fronteira e das ilhas densas.

Workspace: `/home/terminator/ds4`. Worker: `root@10.10.10.2`, `/home/giancarlo/ds4`.
Data: 2026-09-17 (UTC-3). Sessão encerrada com os dois nós limpos e drenados.

## 0. Estado congelado de produção (não mudou nesta sessão)

```
expert mode        = EP (DS4_QWEN_EXPERT_MODE=ep)
shared split       = ON/default (promovido em 16/09)
vocab split        = ON/default (promovido em 16/09)
QSA dense split    = OFF
GDN dense split    = OFF (knob opt-in DS4_QWEN_DENSE_GDN_SPLIT, default off)
TP-expert          = FROZEN (não reabrir)
RDMA fast path     = FAST_MAX_ROWS=64 FAST_RING=4
memory policy      = GTT-only (DS4_VK_MEM_NO_DEVICE_LOCAL=1 nos scripts)
prefill            = replicado (sem gate denso adicional)
```

Binário em produção: **`1836a0f29f1b29bbabae...`** nos DOIS ranks.
Backups de rollback criados nesta sessão: `ds4.1836a0f2.bak` no líder e no
worker (o anterior é `bc9e9c063e5d6306`, com a relaxação de guarda do
splitk QSA; o worker mantém `ds4.01be2e13...`/`ds4.fbbe171b.bak` etc.).

## 1. O que foi entregue nesta sessão

### 1.1 E4c.1 fechado (compact local ssm_out)
Handoff: `HANDOFF-2026-09-16-e4c1-compact-ssm-out-island.md`.
Resultado: o kslice atual já roda a meia-K em velocidade plena (0,093 ms vs
0,177 full); o compacto empata (0,092). O E4c morreu pelo custo da redução,
não pela representação. Ilha `tests/test_q6_compact_ssm_out.c`.

### 1.2 QSA head-ownership island — NO-GO
Handoff: `HANDOFF-2026-09-16-qsa-head-ownership-island.md`.
Ilha `tests/test_qsa_head_ownership.c` (PASS; ownership **bit-exato** com o
splitk de produção 24Q/2KV vs 12Q/1KV). Economia local **+2,91 ms/token**
(12 camadas); atenção local escala mal (−27%, não −50%); gate real de 12
reconstruções +1,48 ms → líquido +1,43 ms (~2,1%) → **NO-GO**.
Guarda do splitk relaxada para `n_head % n_head_kv == 0` (produção (24,2)
byte-idêntica).

### 1.3 E4d — fronteira distribuída medida (correção central)
Handoff: `HANDOFF-2026-09-17-qwen-distributed-boundary-latency.md`.
- **O gate custa ~56 µs p50 (195 µs p95)**, não 120–170 µs. Os valores
  antigos vinham de perfil perturbativo (`GPU_PROFILE` inflando o wall por
  token) e de contar o tail do produtor GPU (T4→T5 ≈ 1,22 ms/gate, trabalho
  real) como fronteira.
- **Ablação `DS4_TP_AUDIT_NO_NETWORK=1`**: −2,4 ms/token (48 gates × ~50 µs)
  — confirmação independente.
- Perturbação do audit: +1,4% (dentro do limite de 2%).
- Orçamento: engine record 2 µs (overlap); serviço T4→T11 1296 µs, dos quais
  1220 = pace do GPU e 56 = transporte (staging 1–2 µs + verbs/CQ/peer +
  release); merge 2 µs. O GPU espera o **peer**, não o add (merge-into-HC
  tem teto ≤5 µs).
- Referência externa: NCCL 2 nós RoCE, all_reduce 16 KB ≈ **40 µs**
  (GDR off, host-staged) — o ds4 está a ~1,4×, não é anômalo.
- **Phase 1 (audit) corrigida**: no path async o `audit_finish` imprimia e
  freeava antes do service thread terminar (T4–T11 perdidos). Agora há
  finalize diferido (`transport_done` + `g_tp_audit_parked` +
  `ds4_vk_tp_audit_flush_ready`), tudo atrás de `DS4_QWEN_GATE_AUDIT`.

**Orçamentos densos corrigidos (com 56 µs/gate):** QSA 12 gates → +2,24
ms/token líquidos (~3,6%); GDN 36 gates → ~+3,2 ms/token. TP denso segue
FECHADO; reabrir só com orçamento claramente positivo.

## 2. Artefatos desta sessão

Em `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/`:

| artefato | conteúdo |
|---|---|
| `v66-gate-audit-r1*` | primeiro audit (T4–T11 perdidos, achado do bug) |
| `v67-gate-audit-r1*` | audit corrigido: 1824 linhas/rank, orçamento causal |
| `v67-audit-off-r1*` | controle de perturbação (16,36 t/s) |
| `v68-nonet-r1*` | ablação no-network (16,80 t/s; −2,4 ms/token) |
| `v67-audit-summary.txt`, `v68-ablation-summary.txt` | resumos |
| `qsa-island.log`, `qsa-isa/` | ilha QSA + ISA |
| `e4c1-island*.log`, `e4c1-isa/` | ilha E4c.1 + ISA |
| `v63-e4c-*`, `v64-e4c-dense*` | A/B do GDN denso (regressiva) |
| `v65-qsa-gate-*` | gate real no par (attn_output split) |

Plan: §§143.61 (E4c.1), 143.62 (QSA), 143.63 (E4d).
Ilhas no tree: `tests/test_q6_compact_ssm_out.c`,
`tests/test_qsa_head_ownership.c` (targets `make test-q6-compact-ssm-out`,
`make test-qsa-head-ownership`).

## 3. Próxima tarefa (amanhã) — sub-instrumentar o fast ring

**Objetivo:** dividir os **56 µs** do transporte (p95 195 µs) em fases e
então atacar a maior, com teto medido ≥20 µs/gate.

Onde: `ds4_tp_big_gate_exchange` (ds4_tp.c) no branch do **fast ring** —
hoje só T7 (prepare) e T11 (remote ready) são marcados; T8/T9/T10 existem
apenas no branch legacy/TCP.

Marcas a adicionar (gated por `DS4_QWEN_GATE_AUDIT`, sem printf no hot
path — o audit já imprime depois):
- T8 post_send begin; T9 post_send return (custo do verbs);
- T9b CQ completion (poll/wait até o send completar);
- T10 recv/CQ do peer + copy-out (slab → scratch);
- T11 release signal (vkSignalSemaphore) — hoje o T11 é posto antes.

Depois:
1. Rodar o mesmo template do v67 (ver §4) e refazer a tabela do orçamento.
2. Ranquear candidatos com **µs removíveis medidos**:
   `<10 → parar; 10–20 só se barato; ≥20 forte; ≥40 prioridade`.
3. Escolher **UM** candidato, implementar atrás de rollback explícito e
   validar: microbench focado, A/B na mesma sessão, EP story2k completo,
   decode N=128/256, regressão de prefill, trajetória/logits, sampling,
   dmesg.
4. **Não reabrir TP denso** (QSA/GDN) sem orçamento novo.

## 4. Comandos e protocolo

Snapshot pré-vio obrigatório antes de QUALQUER teste Vulkan:
```bash
cd /home/terminator/ds4
ART=docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912
bash scripts/vk-session-snapshot.sh $ART/<label>-snap-before-leader.txt "<label>"
```

Drenar pools antes de rodada pesada (o `GPUReclaim` não drena sozinho):
```bash
bash $ART/drain_local.sh 62000
bash $ART/drain_worker.sh 44000
```

Audit (template do v67):
```bash
tpenv="DS4_VK_MEM_NO_DEVICE_LOCAL=1 DS4_QWEN_EXPERT_MODE=ep \
  DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4 \
  DS4_QWEN_GATE_AUDIT=1 DS4_QWEN_GATE_GPU_TS=1"
PCT=50 CTX=4096 N=8 TPENV="$tpenv" TPENV_WORKER="$tpenv" \
  "$ART/run_with_monitor.sh" <label> /tmp/story2k.txt
# story2k.txt se faltar: head -c 9060 tests/long_context_story_prompt.txt > /tmp/story2k.txt
```

Parser do audit (linhas `qwen-gate-audit`): filtrar `rows=1` (decode),
intervalos T4→T5 (pace GPU), T5→T11 (transporte) e a soma ×48.

Ablação de infraestrutura (resultado inválido por construção, uso só
diagnóstico): `DS4_TP_AUDIT_NO_NETWORK=1`.

## 5. Armadilhas conhecidas (não repetir)

1. **Sincronizar o binário no worker ANTES do snapshot/rodada** (o v65
   rodou com o worker atrás; o handoff registra, mas não repetir).
2. Em bash, `local a="$1" b="$2" label="...${a}..."` falha com `set -u`;
   usar `local` separados.
3. `DS4_QWEN_PROFILE=1` + `DS4_QWEN_GPU_PROFILE=1` juntos inflam o wall por
   token (readback do query pool); `GPU_PROFILE` sozinho só emite a tabela
   no teardown.
4. `DS4_QWEN_PROFILE_SPLIT=1` quebra o prefill EP em batch — não usar.
5. O audit imprime na thread do engine; o print atrasa o *próximo* gate
   (perturbação medida +1,4%, aceitável). Não usar o wall do audit como
   autoridade de throughput.
6. Os últimos records do audit podem não ser impressos (flush no próximo
   gate) — normal.
7. Não rodar dois processos residentes de modelo ao mesmo tempo; lock
   `/tmp/ds4.lock`.
8. `make ds4` non-Vulkan continua quebrado pré-sessão (não reabrir).

## 6. Restrições permanentes

DeepSeek intocado (grep de guarda `cuda_tp_ep|metal_graph_cuda|dist_session|deepseek4`
vazio a cada rodada); sem defaults novos sem evidência; não reabrir
TP-expert; não reabrir dense TP; não commitar (worktree + handoffs);
protocolo de snapshot/drenagem/dmesg sempre.
