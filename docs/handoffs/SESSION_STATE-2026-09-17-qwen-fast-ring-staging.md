# SESSION STATE — 2026-09-17 #2 — Qwen E4d.1: staging WC promovido

Workspace: `/home/terminator/ds4`. Worker: `root@10.10.10.2`,
`/home/giancarlo/ds4`. Data: 2026-09-17 (UTC-3), sessão #2 (continuação
da sessão "boundary-latency", cujo SESSION_STATE fica como histórico).
Sessão encerrada com os dois nós limpos e drenados, sem processo residente.

## 0. Estado congelado de produção (MUDOU nesta sessão)

```
expert mode        = EP (DS4_QWEN_EXPERT_MODE=ep)
shared split       = ON/default (promovido em 16/09)
vocab split        = ON/default (promovido em 16/09)
QSA dense split    = OFF
GDN dense split    = OFF (DS4_QWEN_DENSE_GDN_SPLIT, default off)
TP-expert          = FROZEN (não reabrir)
RDMA fast path     = FAST_MAX_ROWS=64 FAST_RING=4
memory policy      = GTT-only (DS4_VK_MEM_NO_DEVICE_LOCAL=1 nos scripts)
staging tx         = WC streaming ON/default (rollback DS4_TP_WC_STAGE=0)
prefill            = replicado (sem gate denso adicional)
```

Binário em produção: **`412b5f7afc02bde6cf7e4e28d4faad7875d4e698bd269a4bd4c45d9150c148b3`**
nos DOIS ranks. Backups criados nesta sessão: `ds4.412b5f7a.bak` no
líder e no worker; o anterior `ds4.1836a0f2.bak` (audit repair) segue
preservado nos dois. O binário da fase de medição (pré-promoção) é
`abf385e1abda27ef…` — não é backup formal, foi substituído.

## 1. O que foi entregue nesta sessão

### 1.1 Phase 1b — sub-instrumentação do fast ring (concluída)

`tp_rdma_qwen_fast_gate_exchange` (ds4_tp.c) agora expõe, atrás de
`DS4_QWEN_GATE_AUDIT` (nenhum printf novo no hot path):

- T7A entrada, T7B recv-ring, T7C staging tx;
- T8 post begin, T9 post return, T9B send CQ;
- T10 recv CQ do peer, T10B copy-out, T10C fim do print do audit;
- T11A release signal (`vkSignalSemaphore`).

Record amarrado por TLS à thread de serviço (`g_tp_audit_tls`),
`service_done` movido para depois do release; `ds4_gpu_tp_audit_mark_at`
para timestamps exatos do poll. Parser:
`docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/parse_gate_subphase.py`.

**Orçamento (v70, p50, 288 gates rows=1):** staging tx **24 µs** (43% do
transporte; p95 31); verbs post ~0; send CQ 7; copy-out 6; release 4;
peer recv 2 (líder) / 48 (worker); **print do audit 14 (líder) / 20
(worker) µs**; transporte T5→T11 56 (líder) / 94 (worker). Causa do
staging: parcial do GPU em GTT **write-combined**, `memcpy` lê a
~0,43 GB/s.

### 1.2 Candidato WC staging (implementado, validado e promovido)

`tp_stage_copy_tx()` usa MOVNTDQA (`_mm_stream_load_si128`) no payload do
fast gate; cópia byte-idêntica, fallback sem SSE4.1, rollback
`DS4_TP_WC_STAGE=0/false/off/no`. A/B focado no mesmo binário (audit,
N=8): tx stage **24 → 1 µs p50**; transporte líder 55 → 33, worker
82 → 57; serviço T4→T11 −36 µs. A/B produção (audit OFF, story2k):
**prefill +7,9%** (N=128 e N=256) e **geração +2,3% (N=128) a +2,7%
(N=256)**, mediana pareada. `temp=1` byte-idêntico. Promovido a default;
v79 default 63,72/15,25 vs v80 rollback 59,27/14,73 com mesmo stdout.

### 1.3 Alerta de fidelidade

Greedy N=256: 1 outlier em 5 runs de **controle** (md5 ca1c9548…,
divergiu no início), 0/3 no braço WC e 0/6 em N=128. Flake pré-existente
do par (sem erro de transporte nos logs); investigar só se repetir. Não
promover nada que dependa de assumir trajetória perfeita em N≈256 sem
checar esse ponto.

### 1.4 Continuação: rx/asymmetry fechado e orçamento QSA atualizado

- **rx/asymmetry = skew de chegada.** Join por seq dos 1441 gates do v81:
  worker recv 43 µs p50 vs líder 3 µs, mas ciclos T4→T11 balanceados
  (1274 líder / 1270 worker); o worker chega ~40 µs antes. Restante do
  transporte <10 µs por peça (copy-out 6, send CQ ~5, release 4, wire
  3,3) + print do audit (14–22, diagnóstico). Sem candidato ≥20 µs.
- **QSA gate A/B refeito** (v82/v83, `DS4_QWEN_PROFILE=1`, N=64, 3 pares):
  delta do split caiu de ~0,93 (v65) para ~0,42 ms/token; gate bruto
  ~1,02 ms/12 gates; net full-ownership previsto **+1,89 ms (~3,0%)**.
  GDN segue NO-GO. Produto com o default novo: prefill ~1,22× single,
  geração ~1,01×.

### 1.5 Decisão QSA full-ownership: NO-GO definitivo; TP denso FECHADO

A recomendação condicionava o teste integrado de 1 camada a net ≥ 2,5
ms/token. O orçamento medido deu **+1,89 ms/token**, abaixo do critério;
pela regra "parar antes da integração ampla quando o ideal não prevê
ganho claro", o teste **não foi construído**. A ilha usou caches
compactos de 256 elementos; o cache real `[ctx][2][256]` intercalado
exigiria kernel de atenção com stride/offset de KV head (ou espelho
compacto) — custo ausente nos 2,913 e que só reduz o net. GDN também
fecha (~+0,32 ms com o transporte novo). **TP denso (QSA e GDN) fechado
em definitivo nesta arquitetura.**

### 1.6 Baseline oficial pré-MTP congelado e medido

Ver `docs/handoffs/BASELINE-2026-09-17-pre-mtp.md`:

- **Freeze:** binário `412b5f7a…` nos dois ranks + backup
  `ds4.pre-mtp-baseline.bak`; fontes hasheadas em `FREEZE.txt`.
- **Matriz 28 runs** (goldens + 2 rodadas 2k + 2 rodadas 8k-gen + profile),
  todas no binário congelado: prefill EP/single **1,195–1,220×**, geração
  **1,007–1,021×**; TTFT_est EP 31,7 s (2k) / 133,6 s (8k) vs single
  38,6 / 159,7 s; p50/p95 2k EP 65,45/74,73 ms; 8k EP 65,64/73,11 ms;
  worker ~18 GiB livres / 26 GiB GTT.
- **Fidelidade:** md5 por modo idêntico nas 2 rodadas de cada célula;
  **EOS:** story 8k puro dá `eog` imediato (usar `prompt-8k-gen.txt`),
  `think-repeat-guard` é o guard de thinking determinístico.
- **Goldens:** 8 stdouts fixos + md5 em `baseline-pre-mtp-20260917/goldens/`.

### 1.7 Resquícios de runs anteriores (checado a pedido)

No worker havia **29 processos `dmesg -w` órfãos** (PPID 1) acumulados
um por run do `run_with_monitor.sh`; locks `/tmp/ds4.lock` stale nos dois
nós; worker com MemAvailable 22,5 GB (abaixo do piso 38 GB) e GPUReclaim
24 GB. Limpeza feita: `pkill -x dmesg` no worker, locks removidos,
drenagem local/worker. O `run_with_monitor.sh` agora reaper o `dmesg -w`
remoto ao final (evita recorrência). O `ggml-rpc.service` do usuário
(LLaMA.cpp, 10.10.10.2:50052) é intencional e não conflita — não matar.

## 2. Artefatos desta sessão

Em `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/`:

| artefato | conteúdo |
|---|---|
| `v69-gate-subphase-r1*` | 1ª passada T8/T9/T9B/T10/T10B/T11A |
| `v70-gate-subphase-r2*` | passada fina T7A/T7B/T7C (orçamento de 24 µs) |
| `v71-gate-wc-off-r1*` / `v72-gate-wc-on-r1*` | A/B WC com gate audit (24→1 µs) |
| `v73/v74-wc-ab-n128-*` | A/B produção N=128, 3 pares |
| `v75/v76-wc-ab-n256-*` | A/B produção N=256 |
| `v77/v78-wc-temp1-*` | sampling temp=1 control vs WC |
| `v79-default-n128-r1*` / `v80-rollback-n128-r1*` | default promovido vs rollback |
| `v79-phase1b-summary.txt` | resumo numérico consolidado |
| `parse_gate_subphase.py` | parser das sub-fases |

Plan: §143.64. Handoff: `HANDOFF-2026-09-17-qwen-fast-ring-staging.md`.

## 3. Próxima tarefa (amanhã) — MTP sobre o baseline pré-MTP

**Concluído nesta sessão (ver §1.4–1.6):** rx/asymmetry = skew (sem
candidato); QSA full-ownership net +1,89 ms < 2,5 ms → **NO-GO
definitivo**; GDN NO-GO; **TP denso fechado**. Baseline pré-MTP
congelado (`412b5f7a`, backup `ds4.pre-mtp-baseline.bak`) e medido em 28
runs (single vs EP, ~2k e ~8k, N=128/256): prefill 1,195–1,220×,
geração 1,007–1,021×, TTFT/p50/p95/memória/EOS e 8 goldens de stdout.

**Tarefa: MTP.** Implementar/ligar o MTP sobre este baseline congelado,
sempre comparando contra as MESMAS células do baseline
(`baseline-pre-mtp-20260917/`):

1. Freeze atual é a referência; qualquer mudança de MTP deve ter rollback
   explícito e rodar com o mesmo binário base quando possível.
2. Matriz mínima: single e EP × {2k, 8k-gen} × N={128,256}, greedy
   temp 0/seed 42, com os prompts fixos e goldens da baseline; reportar
   prefill, gen, TTFT_est, p50/p95, memória e EOS.
3. Fidelidade: comparar stdout/md5 contra os goldens pré-MTP (ou documentar
   a divergência esperada do MTP com logits/trajetória).
4. Protocolo de snapshot/drenagem/um processo por vez; o monitor agora
   reaper o `dmesg -w` remoto ao final.
5. **Não** reabrir transporte nem TP denso.

**Não fazer:** reabrir TP-expert; reabrir dense TP sem orçamento medido
novo; mexer no DeepSeek; mudar defaults sem evidência.

## 4. Comandos e protocolo

Snapshot pré-vio obrigatório antes de QUALQUER teste Vulkan:
```bash
cd /home/terminator/ds4
ART=docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912
bash scripts/vk-session-snapshot.sh $ART/<label>-snap-before-leader.txt "<label>"
```

Drenar pools antes de rodada pesada:
```bash
bash $ART/drain_local.sh 62000
bash $ART/drain_worker.sh 44000
```

Build Vulkan canônico (NÃO usar `make ds4` puro; o alvo é `make vulkan`):
```bash
make -j16 vulkan
# binário resultante: ./ds4
```

Sincronizar no worker ANTES do snapshot:
```bash
scp ds4 root@10.10.10.2:/home/giancarlo/ds4/ds4.new
ssh root@10.10.10.2 'cd /home/giancarlo/ds4 && mv ds4.new ds4 && chmod +x ds4'
```

Audit (template v70) — N=8 e depois N=32:
```bash
tpenv="DS4_VK_MEM_NO_DEVICE_LOCAL=1 DS4_QWEN_EXPERT_MODE=ep \
  DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4 \
  DS4_QWEN_GATE_AUDIT=1 DS4_QWEN_GATE_GPU_TS=1"
PCT=50 CTX=4096 N=8 TPENV="$tpenv" TPENV_WORKER="$tpenv" \
  "$ART/run_with_monitor.sh" <label> /tmp/story2k.txt
# story2k.txt se faltar: head -c 9060 tests/long_context_story_prompt.txt > /tmp/story2k.txt
```

Parser do orçamento (rows=1, p50/p95/p99 por sub-fase):
```bash
python3 $ART/parse_gate_subphase.py $ART/<label>-leader.log $ART/<label>-worker.log
```

A/B de produção (sem audit; rollback do WC):
```bash
base="DS4_VK_MEM_NO_DEVICE_LOCAL=1 DS4_QWEN_EXPERT_MODE=ep \
  DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4"
# braço WC (default): TPENV="$base"
# braço control (rollback): TPENV="$base DS4_TP_WC_STAGE=0"
PCT=50 CTX=4096 N=128 TPENV="$base" TPENV_WORKER="$base" \
  "$ART/run_with_monitor.sh" <label> /tmp/story2k.txt
```

## 5. Armadilhas conhecidas (não repetir)

1. Sincronizar o binário no worker ANTES do snapshot/rodada.
2. `make ds4` puro (sem `-DDS4_VULKAN_BUILD`) quebra em ds4.c; usar
   `make vulkan` (que faz `-B` e passa `VULKAN_CFLAGS`).
3. Em bash com `set -u`, `local a="$1" b="$2" label="...$a..."` falha;
   usar `local` separados.
4. `DS4_QWEN_PROFILE=1` + `DS4_QWEN_GPU_PROFILE=1` juntos inflam o wall;
   `GPU_PROFILE` sozinho só emite a tabela no teardown.
5. `DS4_QWEN_PROFILE_SPLIT=1` quebra o prefill EP em batch.
6. O audit imprime na thread do engine e, com `DS4_QWEN_GATE_AUDIT=1`, o
   print `qwen-gate-transport` também roda na service thread (~600 B no
   stderr, 14 µs líder / 20 µs worker) e **está dentro da janela exposta
   T5→T11** — descontar T10B→T10C antes de atribuir custo ao transporte.
7. Os últimos records do audit podem não ser impressos (flush no próximo
   gate) — normal.
8. Não rodar dois processos residentes ao mesmo tempo; lock `/tmp/ds4.lock`.
9. `DS4_TP_WC_STAGE` é lido uma vez por processo (cache); para A/B em
   sessões separadas, setar na linha de comando do par.
10. `DS4_QWEN_GATE_AUDIT` liga também o print de transporte por gate
    (logs de ~2 MB); para throughput, rodar com audit OFF.

## 6. Restrições permanentes

DeepSeek intocado (grep de guarda
`cuda_tp_ep|metal_graph_cuda|dist_session|deepseek4` vazio a cada rodada);
sem defaults novos sem evidência; não reabrir TP-expert; não reabrir dense
TP sem orçamento medido novo; não commitar (worktree + handoffs);
protocolo de snapshot/drenagem/dmesg sempre; um processo residente por vez.
