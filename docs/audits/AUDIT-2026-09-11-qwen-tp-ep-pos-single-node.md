# AUDIT — Qwen3.8-Flash-Next TP-EP após as otimizações single-node (11/09/2026)

Status: **auditoria concluída.** Uma correção de produção no CLI Qwen
(caminho greedy), um bug de determinismo do QSA batched identificado e um
incidente de nó registrado. Nenhuma alteração no caminho TP.

Binários:

| uso | SHA-256 | observação |
|---|---|---|
| matriz ENSO inicial | `73088db28586fa8c34c0937519a43819b08a507fb2e9ebc394e79d024f5b2c53` | build single-node de 11/09, sem o fix do CLI |
| estado atual | `7bdc49225d9b715600827aec4b9107025d36f0e339a95787a13cab4526e417c5` | + fix do caminho greedy do CLI Qwen (§2.3/§11); idêntico nos dois ranks |

Modelo `Qwen3.8-Flash-Next-UD-Q2_K_XL` (hashes do reference lock), Vulkan,
RDMA estrito (`rocep1s0f0`, GID 4, porta 50052), `--raw`, `--temp 0
--seed 42`. Artefatos: `docs/handoffs/artifacts/qwen-tp-ep-audit-20260911/`.

---

## 1. Veredito executivo

**No workload saturado, o TP-EP atual é uma regressão contra o single-node
honesto.** Medido no binário atual, prompt de 2012 tokens, ctx 4096, N=32,
RDMA estrito:

| config | prefill t/s | generation t/s |
|---|---:|---:|
| world=1 (CLI corrigido) | 24,95 | **14,85** |
| world=1 (bench steady) | 25,04 | **14,86** |
| TP-EP p50/p50, QSA batched on | falha por desync (3 de ~5 tentativas) | — |
| TP-EP p50/p50, `DS4_QWEN_QSA_BATCHED=0` | 18,53 / 18,57 | **12,50 / 12,25** |
| TP-EP p75/p25, `DS4_QWEN_QSA_BATCHED=0` | 15,81 | **8,98** |

Ou seja: **12,4 t/s contra 14,85 t/s (−16%) no p50; 8,98 no p75**. A
expectativa de 14-15 t/s do single-node é a correta; o TP está abaixo dela.

O "+22%" medido na primeira matriz (ENSO, harness antigo) era artefato de
workload/harness: o prompt de 21 tokens gera ~11,1-11,5 t/s mesmo no caminho
honesto, e o CLI tinha um bug que media 10,95. Comparar TP×world nesse
workload não diz nada sobre o regime saturado. **Os números acima substituem
o veredito da primeira versão desta auditoria.**

Causas, em ordem de impacto:

1. **Serialização host↔GPU por camada**: o TP força readback dos 512 logits
   do router no host a cada camada (o single-node usa top-k no device). O
   trace mede 1,435 ms/camada (p50) e 1,803 ms (p75) no decode; no prefill,
   11,35 ms/camada em rows=16. O fio RDMA não é o gargalo (fast gate:
   0,005 ms/gate).
2. **Gate de prefill sem fast path**: rows=16/5 pagam header/status TCP por
   camada (2,3-5,4 ms); o fast gate só cobre payload de 1 row.
3. **QSA batched quebra o lockstep dos ranks** (novo, B10): a rota top-10 é
   a mesma, mas os pesos de rota divergem em 1 ULP após algumas centenas de
   chunks; o digest do gate detecta e aborta. Com `DS4_QWEN_QSA_BATCHED=0`
   o prefill longo completa de forma determinística (18,5 t/s com 2012
   tokens) e não mostrou desvantagem de prefill no cap de 16 rows.
4. **Incidente de nó**: na primeira tentativa de prefill longo o nó 2 travou
   silenciosamente (sem oops/OOM/GPU fault no journal); não reproduziu após
   o reboot em 6+ execuções com monitor de memória (MemAvailable nunca
   abaixo de 19,4 GiB). Fica registrado como risco de GPU/driver.

O p75/p25 dos comandos canônicos do §143.15.1 está errado para o estado
atual: é regressivo em decode nos dois workloads.

---

## 2. Metodologia e integridade

- Snapshot obrigatório via `scripts/vk-session-snapshot.sh` antes de cada
  bloco Vulkan; `dmesg` antes/depois no nó 1 (deltas vazios em todos os
  blocos exceto o incidente do nó 2, que não gerou log).
- Ordem de subida: coordenador primeiro (escuta em `10.10.10.1:50052`),
  depois o worker. A ordem inversa falha na janela de retry
  (`tp-rdma-run1-FAILED-race-*`). O `ggml-rpc-server` pré-existente em
  `10.10.10.2:50052` é outro serviço.
- Sem overrides de otimização, exceto `DS4_QWEN_QSA_BATCHED=0` onde
  indicado. Monitor de memória do worker a cada 2 s via SSH durante os
  testes longos.
- Todos os runs limpos terminaram `exit=0`, sem NaN/fallback; o worker
  sobreviveu a todos os runs pós-reboot.

### 2.1 Matriz ENSO (binário 73088db2, harness antigo, N=32)

| config | ctx | prefill t/s | generation t/s |
|---|---:|---:|---:|
| world=1 run1-5 | 4096 | 11,48–11,91 (p50 11,74) | 10,85–11,05 (p50 10,95) |
| world=1 | 32768 | 11,24 | 10,98 |
| TP-EP RDMA p50 run1-4 | 4096 | 12,69–14,22 (p50 13,93) | 13,16–13,89 (p50 13,37) |
| TP-EP RDMA p50 | 32768 | 13,52 | 13,52 |
| TP-EP RDMA p75 run1/run3 | 4096 | 15,55/15,96 | **10,74/10,73** |
| TP-EP RDMA p75 | 32768 | 12,55 | **10,03** |

### 2.2 Decomposição por camada (`DS4_QWEN_TP_EP_TRACE=1`, N=4, c4096)

Decode M=1, médias por camada (144 amostras):

| rank | router | host_route | expert | exchange | total |
|---|---:|---:|---:|---:|---:|
| p50 líder | **1,435 ms** | 0,021 ms | 0,023 ms | 0,005 ms | 1,483 ms |
| p50 worker | **1,334 ms** | 0,021 ms | 0,020 ms | 0,003 ms | 1,378 ms |
| p75 líder | **1,803 ms** | 0,022 ms | 0,027 ms | 0,005 ms | 1,858 ms |
| p75 worker | **1,774 ms** | 0,022 ms | 0,036 ms | 0,011 ms | 1,843 ms |

Prefill agrupado, mediana por camada excluindo a camada 0 (47 amostras):

| rank | rows | router_submit | router_read | host_route | selected | exchange_call | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| p50 líder | 16 | 11,347 ms | 0,098 ms | 0,332 ms | 0,034 ms | 4,135 ms | 15,867 ms |
| p50 worker | 16 | 10,768 ms | 0,011 ms | 0,325 ms | 0,026 ms | 4,868 ms | 15,938 ms |
| p75 líder | 16 | 11,366 ms | 0,018 ms | 0,329 ms | 0,034 ms | 5,437 ms | 17,093 ms |
| p50 líder | 5 | 3,948 ms | 0,022 ms | 0,107 ms | 0,021 ms | 2,322 ms | 6,467 ms |
| p50 worker | 5 | 3,939 ms | 0,011 ms | 0,106 ms | 0,024 ms | 2,347 ms | 6,424 ms |

### 2.3 Harness, baseline honesto e bug do CLI greedy (corrigido)

Os laços de geração do CLI (`run_sampled_generation` e chat) declaravam
`have_greedy_next` e nunca o setavam; com o Qwen forçado ao caminho de
sessão, cada token greedy a `--temp 0` chamava `ds4_session_sample` →
`qwen_vulkan_executor_read_logits` (1 MB de logits + sampling no host; se o
output argmax fundido estivesse ativo, re-executaria o output head).
**Correção Qwen-only**: inicializar `greedy_next` do device argmax antes do
laço e após cada eval quando `greedy_argmax && ds4_engine_is_qwen4exp`.
Texto ENSO gerado byte-idêntico entre os binários. Depois do fix:

| workload | bench (steady) | CLI |
|---|---:|---:|
| ENSO 16 tokens (ctx16) | 11,14 t/s | 11,40–11,50 t/s |
| story truncado 2012 tokens (ctx2000/4096) | **14,86 t/s** | **14,85 t/s** |

O prompt curto é genuinamente ~11,1 t/s; o saturado é 14,85. Medições de
ganho percentual precisam declarar o workload.

### 2.4 Bug de determinismo do QSA batched (B10)

Com o caminho QSA batched ligado (default), o prefill longo **deriva entre
os ranks**:

- No primeiro desync reproduzível (`seq=864`, chunk 18), e no trace com
  QSA on, a primeira divergência de digest ocorreu no gate index 5586
  (chunk 116, layer 18):
  - IDs top-10 **idênticos**: `86,66,94,474,76,89,408,25,301,366`;
  - digest líder `23c5491847dc94cc` vs worker `31d51e0f83e70201` — ou seja,
    os **pesos de rota** diferem em bits (deriva de ULP), não a seleção.
- A posição da divergência varia entre execuções (864 numa, 5586 em outra),
  indicando não-determinismo dependente de escalonamento no caminho batched.
- Com `DS4_QWEN_QSA_BATCHED=0`, **três prefill completos de 2012 tokens**
  (N=4, N=32 ×2) e o p75 terminaram sem desync.
- Não há medição limpa do batched-on no mesmo workload (as tentativas
  falharam por desync); o token-wise a 2012 tokens rodou a 18,5 t/s e não
  mostrou desvantagem de prefill no cap de 16 rows. Desligá-lo no TP é a
  correção imediata de determinismo, não uma otimização comprovada.

O digest de rota exige igualdade bit-exata dos pesos. Como o contrato da
§143.5 aceita tolerância numérica e exige apenas que os IDs coincidam,
existem duas correções complementares: (a) curto prazo, desligar o QSA
batched quando `ds4_gpu_tp_is_active()` (e reavaliar o cap); (b) corrigir a
determinismo do caminho batched (provável dependência de ordem de
workgroup/redução; os shaders QSA não usam `atomicAdd`, então a suspeita é
barreira/`nobarrier` ou ordenação de redução).

### 2.5 Incidente do prefill longo (nó 2)

- 15:14:35–15:14:46: primeiro prefill TP de 2012 tokens; o worker parou de
  responder no enlace (ARP INCOMPLETE) e a máquina travou. O journal do
  boot anterior termina no meio de eventos normais de systemd/SSH, **sem
  oops, OOM, GPU fault ou panic**. O log do worker estava em `/tmp`
  (tmpfs) e foi perdido no reboot.
- Hipótese: wedge de GPU/driver numa máquina UMA (padrão já visto em
  29/08 e 06/09), não OOM.
- Após o reboot: 6+ execuções de TP (70/1024/2012 tokens, QSA on/off,
  p50/p75) com monitor de memória de 2 s; `MemAvailable` do worker nunca
  caiu abaixo de 19,4 GiB; sem SSH_FAIL e sem crashes.
- O líder, no incidente, ficou **pendurado 29 min após a falha do gate** em
  vez de encerrar; nos desyncs com o worker vivo ele saiu limpo (`rc=1`).
  Documentado como B9 (falha ambígua com peer morto).

---

## 3. Teto arquitetural e o gap atual

O v1 particiona **somente os routed experts**; GDN, QSA, HC, shared, PLE,
router e output rodam inteiros nos dois ranks. Com o perfil de 11/09
(routed M=1 ~16,2 ms de ~62 ms/token, ~26%), o teto do EP-only é **~1,15×**
(17 t/s sobre 14,85). O TP atual entrega **0,84×** (12,4 t/s). O gap de
~4,6 ms/token é a serialização por camada (router readback + flush +
`exchange_call` do prefill), não o compute dos experts.

O DeepSeek chega a ~50% porque lá os experts são o termo dominante (E=72,56
GiB vs S=8,19 GiB). **O caminho para 1,4–1,6× no Qwen é dividir o denso**
(§10), mas só depois que o TP base ao menos empate com o single-node: P0/P1
primeiro, senão a divisão do denso adiciona mais sincronizações e piora.

---

## 4. Mapa do caminho TP

| ponto | single-node | TP-EP atual | referência |
|---|---|---|---|
| router (M=1) | logits no device + select no device | readback dos 512 logits + top-k no host | `ds4.c:56125`, `ds4.c:56722` |
| router (prefill) | `ds4_gpu_matmul_f32_rows4_tensor` + select no device | `ds4_gpu_matmul_f32_tensor` escalar + readback + top-k/remap no host | `ds4.c:61114`, `ds4.c:61225` |
| selected chain | `ds4_gpu_qwen_moe_selected_batch_tensor` | mesma função, BDA local compacta + ids locais | `ds4_vulkan.c:5475` |
| troca | — | partial F32 `[rows][2560]` por camada (big gate) | `ds4.c:61042` |
| merge | — | decode assíncrono; grouped síncrono | `ds4.c:60864` / `ds4.c:61042` |
| shared | `qwen_vulkan_moe_shared_batch` | mesma função; roda depois do merge | `ds4.c:57842` |
| BDA/shards | tabela completa 512 | span por rank + tabela `owned`; remoto = sentinel | `ds4.c:8247`, `ds4.c:56289` |
| cap de prefill | autotune 128 (c4096) | fixo em 16 rows | `ds4.c:54503` |
| QSA prefill | batched por default | batched default, mas não-determinístico; usar off no TP | `ds4.c:62772` |

---

## 5. Backlog de retrabalho (priorizado)

### P0 — Destravar o TP contra o single-node (maior ganho)
1. **Router/select ownership-aware no device**: remover o desvio
   `if (tp_ep ...)` (`ds4.c:56722`) e `keep_logits_device && !tp_is_active`
   (`ds4.c:56125`); adicionar `expert_base`/`expert_count` ao select
   (`vk_qwen_router_select*.comp`) com remap local e sentinel (já tratado
   por `expert_valid`/rowlist); no grouped, reusar
   `ds4_gpu_qwen_moe_batch_tensor` com ownership. Digest device-side (8 B)
   ou política do §143.6.
2. **Fast gate do prefill**: generalizar o ring para tamanho fixo por sessão
   (hoje `bytes == tp->vec_bytes`, `ds4_tp.c:3080`), cortando os 2,3-5,4 ms
   de header/status por camada em rows=16/5.
3. **QSA batched no TP**: gate `!ds4_gpu_tp_is_active()` em
   `qwen_vulkan_qsa_batched_enabled` (`ds4.c:62772`) como correção imediata;
   investigar a causa da deriva e reabilitar quando determinístico.
**Gate:** prefill longo 2012 tokens sem desync e TP p50 ≥ world=1 (14,85)
em c4096, com logits/estado e stream greedy.

### P1 — Merge assíncrono no grouped e overlap do shared
`qwen_vulkan_moe_tp_exchange_batch` fecha o CB por camada (o decode já tem
`DS4_QWEN_ASYNC_MERGE`, `ds4.c:60849`); o shared pode rodar entre publish e
wait e somar uma vez após o reduce (§143.5, cuidado com `device_combine` em
`ds4.c:56243`/`ds4.c:57461`).

### P2 — Cap de prefill do TP
Hoje fixo em 16 rows (`ds4.c:54503`); subir com valor espelhado no hello
(B5) e reavaliar com o QSA batched desligado. Atenção ao alinhamento de 16
do QSA (`ds4.c:62772`).

### P3 — Documentação/config de split
Trocar os comandos canônicos do §143.15.1 de p75 para **p50**. p75 é
regressivo em decode nos dois workloads (10,7 ENSO; 8,98 story2k).

### P4 — Itens menores
`ds4_gpu_matmul_f32_rows4_tensor` no bridge enquanto P0 não substitui
(`ds4.c:61225`); telemetria `DS4_QWEN_MOE_ANALYSIS` no TP; buffers host do
top-k reutilizados (`ds4.c:61203+`).

---

## 6. Bugs e riscos

- **B9 — falha ambígua com peer morto deixa o líder pendurado.** No
  incidente, após a falha do gate, o líder ficou 29 min sem encerrar. Nos
  desyncs com o worker vivo, saiu limpo. Adicionar deadline no abort ou
  matar o processo quando `ds4_tp_failed()` e o peer sumiu.
- **B10 — QSA batched não-determinístico entre ranks** (§2.4). Correção
  imediata: desligar no TP; definitiva: achar a ordem não determinística.
- **B1 — gate/up fundido rejeitado** (`ds4.c:57342`, `ds4.c:61133`).
- **B2 — partial de slot remoto não zerado** no fallback selected.
- **B3 — diagnósticos perigosos** (`DS4_TP_AUDIT_NO_NETWORK`,
  `DS4_QWEN_EMPTY_GATE`) sem trava além do aviso.
- **B4 — digest no host vs select no device** (mover junto com P0).
- **B5 — cap/percent não entram no hello**; override divergente não é
  detectado.
- **B6 — p75 como default da documentação** (P3).
- **B7 — MTP/lifecycle abertos**: `--mtp`/`--dspark` recusados; PREPARED/
  DECISION/ACK, save/load/rebuild, matriz de falhas e de contexto pendentes.

---

## 7. Não-regressão do DeepSeek

Nenhuma linha do caminho DeepSeek foi alterada. A única mudança de produção
foi o CLI Qwen (`ds4_cli.c`, gated por `ds4_engine_is_qwen4exp`), que não
toca transporte nem grafo. O fast gate do Qwen é selecionado por
`DS4_TP_MODEL_FAMILY_QWEN4_EXP` (`ds4_tp.c:2208`). Repetir o smoke DeepSeek
p65/p35 (`86/86` row gates RDMA, `exit=0`) em qualquer promoção de P0–P4.

---

## 8. Retomada recomendada

1. P0.1 + P0.2 (router no device + fast gate do prefill) e P0.3 (QSA
   batched off no TP) na mesma sessão, com gates de ilha.
2. Medir a matriz saturada (story 2000, N=32, p50) e exigir TP ≥ 14,85.
3. Se o gate passar, avaliar P1/P2 e só então abrir o v2 de divisão do
   denso (§10). MTP/lifecycle do §143.8 continua bloqueado até o contrato.

Comandos: harness `run_tp_rep3.sh` (usa `PFILE=` para prompt longo e
`TPENV=` para rollbacks). Rollbacks: `DS4_QWEN_QSA_BATCHED=0`,
`--transport tcp`, `DS4_QWEN_TP_EP_BATCH=0`, `DS4_QWEN_ASYNC_MERGE=0`,
`DS4_QWEN_RDMA_FAST_GATE=0`.

---

## 9. Artefatos

`docs/handoffs/artifacts/qwen-tp-ep-audit-20260911/`:

- `snapshot-00..04-*.txt`, `snapshot-03-after-audit.txt` — estado da sessão;
- `dmesg-before/after-*` — deltas no nó 1;
- `measurements.csv`; `world1-run{1..5}.log`, `world1-c32768-run1.log`;
- `world1-clifix-*.log`, `world1-bench-*.csv/log` — CLI corrigido × bench;
- `tp-rdma-*`, `tp-trace-p50/p75-*` — matriz ENSO (binário 73088db2);
- `tp-p50-story2k-leader.log` — incidente (worker log perdido no tmpfs);
- `tp-trace-story2k-*` — desync com digests;
- `tp-qsaoff-story2k-*`, `tp-p50-story2k-qsaoff{,2}-*`,
  `tp-p75-story2k-qsaoff-*` — prefill saturado determinístico com QSA off;
- `worker-mem-monitor-*.log` — memória do worker durante os testes;
- `run_tp_rep2.sh`, `run_tp_rep3.sh` — harness (usar o rep3).

---

## 10. Adendo — divisão do denso (v2, autorizada pelo usuário)

Só faz sentido depois de P0: hoje o TP perde 16% para o single-node por
sincronização; adicionar reduções do denso antes disso piora. Números de
memória: dos 73,44 GiB de tensores, 26,82 GiB são PLE host-only; o arena
tem 46,62 GiB, dos quais ~42,9 GiB são routed experts e ~3,7 GiB são o
denso replicado (confere com o arena p50 de 25,16 GiB). **Dividir o denso é
para compute, não para memória.**

| componente | split | comunicação | risco |
|---|---|---|---|
| output head (48×) | vocab 124160/rank + argmax local | 8 B/token | baixo; corta ~1,27 GiB de Q4_K e ~3,4 ms/token |
| QSA (12 camadas) | Q heads 12/12; KV heads 1/1 pelo GQA | `attn_output` row-shard → 1 reduce/camada | médio (e resolver B10 antes) |
| GDN (36 camadas) | value heads 24/24 | `ssm_out` row-shard → 1 reduce/camada | médio; estado cai à metade por rank |
| shared expert (48×) | colunas 320/320 + down row-shard | 1 reduce/camada | baixo; já previsto no §143 |
| HC (48×) | streams 2/2 ou hidden 1280/1280 | reduce por camada no norm/down | alto; por último |
| PLE | replicado (tabela file-backed) | — | compute pequeno |

Custo novo: +1 a +2 reduções de 10 KB por camada. Com P0/P1 o exchange fica
na ordem de microssegundos + fio; o teto estimado é 1,4–1,6× se as reduções
ficarem escondidas. Worker de 48 GiB: manter p50/p50 como ponto de partida;
nunca p75 no worker.

---

## 11. Adendo — bug do CLI greedy (corrigido)

- **Sintoma:** world=1 de 10,95 t/s (ENSO, harness antigo) abaixo do
  `ds4-bench` (14,76-15,50 steady).
- **Causa:** `have_greedy_next` morto em `ds4_cli.c`; com Qwen no caminho de
  sessão, cada token greedy chamava `ds4_session_sample` →
  `qwen_vulkan_executor_read_logits`.
- **Fix:** usar `ds4_session_argmax` (device argmax, sem readback) quando
  `greedy_argmax && ds4_engine_is_qwen4exp(engine)`; inicialização antes do
  laço e após cada eval. Outros backends inalterados.
- **Evidência:** texto ENSO byte-idêntico; CLI story2k 14,85 vs bench 14,86;
  CLI ENSO 11,4-11,5 vs bench ENSO ctx16 11,14.

---

## 12. Adendo — P0.1 implementado: ownership-aware device select (11/09 noite)

**Status: promovido como default do TP; validado em ilha e no par.** O modo
estrito antigo continua por `DS4_QWEN_TP_EXACT_ROUTE_DIGEST=1`.

### 12.1 O que mudou

- shaders `vk_qwen_router_select{,_parallel}.comp`: ganharam
  `expert_base`/`expert_count`; com `expert_count != 0` o top-k grava ids
  locais e usa `expert_count` como sentinel dos experts remotos, zerando o
  peso correspondente. `expert_count == 0` mantém o contrato global
  (single-node) bit a bit.
- `ds4_gpu_qwen_router_select_owned_tensor()` +
  `expert_base`/`expert_count` em `ds4_gpu_qwen_moe_batch_tensor()`.
- M=1: `qwen_vulkan_moe_router` mantém os logits no device e
  `qwen_vulkan_moe_experts` usa o select ownership-aware (sem readback e sem
  top-k no host) no TP.
- Prefill agrupado: o bridge host (`qwen_vulkan_moe_batch_tp`) deixa de ser o
  default; o TP chama `ds4_gpu_qwen_moe_batch_tensor` com ownership. O bridge
  antigo fica no modo exato.
- Política de digest registrada: com o select no device não há rota no host;
  o default usa digest 0 nas duas pontas e
  `DS4_QWEN_TP_EXACT_ROUTE_DIGEST=1` restaura o check por gate via o bridge
  antigo. `tp_gate_header_matches` só rejeita mismatch (um lado zero e o
  outro não).
- `qwen_vulkan_qsa_batched_enabled` retorna `false` quando TP está ativo
  (B10); o modo exato também roda token-wise.

### 12.2 Evidência

Ilhas (paridade Vulkan):

| gate | resultado |
|---|---|
| `DS4_VK_QWEN_ROUTER_BATCH_ONLY=1` (select global) | 34 checks, 0 falhas |
| `DS4_VK_QWEN_MOE_BATCH_ONLY=1` (chain global) | 15480 checks, 0 falhas |
| `DS4_VK_QWEN_ROUTER_OWNED_ONLY=1` (remap local/sentinel/peso 0) | 28 checks, 0 falhas |

Single-node: texto ENSO byte-idêntico ao binário anterior (caminho global
inalterado).

Par TP, story 2012 tokens, ctx4096, N=32, RDMA estrito:

| modo | prefill t/s | generation t/s |
|---|---:|---:|
| bridge host (exato) | 18,55 | 12,75 |
| **device select (default)** | **20,07 / 22,43** | **13,87 / 14,23** |
| host route antes do P0.1 | 18,53 / 18,57 | 12,50 / 12,25 |

ENSO N=32: exato 13,74 vs device 14,98 t/s, **texto byte-idêntico**.

O gap para o single-node honesto (14,85) caiu de 16% para ~4-7%. O restante
é o wait do gate/merge por camada (stream-ordered), que o trace não
decompõe em custo puro.

### 12.3 Incidente do cap 128 (P4 bloqueado)

`DS4_QWEN_VULKAN_PREFILL_CHUNK=128` nos dois ranks disparou
`VK_ERROR_DEVICE_LOST` no worker, com ring `gfx_0.0.0` timeout e reset
automático no `dmesg` (sem OOM; 19,4 GiB livres). Causa provável: com o QSA
token-wise (B10) um chunk de 128 rows multiplica os dispatches de QSA por
128 dentro do command buffer; o single-node evita isso com o QSA batched e
com `qwen_large_batch_seg` (desligado no TP). **Manter o cap 16 no TP** até
o QSA batched voltar a ser determinístico ou o TP ganhar segmentação
própria; P4 fica bloqueado por B10, não por memória.

### 12.4 Próximos passos após P0.1

1. Reduzir o wait por camada: medir o gate trace com o device select e
   decidir se vale um merge mais tardio/overlap do shared (P1).
2. P0.2 (fast gate do prefill) continua válido; hoje o prefill ainda paga
   header/status TCP em rows=16.
3. P4 volta a ser considerado só com QSA batched determinístico.
4. Repetir o smoke DeepSeek p65/p35 antes de qualquer sessão que toque o
   transporte (nada do caminho DeepSeek foi alterado).

---

## 13. Adendo — P0.2 (fast gate do prefill) promovido; P1a (merge assíncrono no grouped) rejeitado

### 13.1 P0.2 — fast gate para payloads de prefill

O fast gate Qwen deixou de exigir `bytes == vec_bytes`: a mensagem passa a
ser `header + payload` de qualquer tamanho até o limite do ring, com um
stride fixo negociado pelo número de rows
(`DS4_QWEN_RDMA_FAST_MAX_ROWS`, default 16) e teto de 1 MiB
(`r->fast_max_msg`; o NIC reporta `max_msg_sz` de 1 GiB e `max_sge` 30).
O receive ring pré-posta o tamanho máximo por slot e valida o `byte_len`
exato de cada gate quando sua completion é consumida
(`qwen_fast_recv_len[]`), em vez de comparar todo completion com o tamanho
do gate atual. Payload acima do stride cai no caminho legado.

Evidência (story 70 tokens, p50, RDMA):

| métrica | resultado |
|---|---|
| gates no trace | 192 × rows=16 + 48 × rows=6 + 48 × rows=1 |
| fast gates (`skipping TCP header`) | **288/288**, round 0,03–0,16 ms |
| desync / length mismatch / fallback | 0 |
| story2k N=32 (merge síncrono) | prefill 18,56 / 20,06; generation **14,11 / 14,37** |

Comparação com o baseline validado (device select sem exchange → bug
corrigido; host-route com exchange 12,50/12,25): o caminho completo dá
**+13–17%** de geração, e o gap para o single-node honesto (14,85) caiu
para **~3%**.

**Bug corrigido durante o P0.2:** o caminho grouped do device select havia
ficado sem a chamada de exchange (o bridge antigo a fazia). O prefill
agrupado rodava só com experts locais. O exchange foi restaurado
(`qwen_vulkan_moe_tp_exchange_batch` chamado após o chain local, com digest
0 na política default) e o witness ENSO exato × default voltou a ser
**byte-idêntico**.

### 13.2 P1a — merge assíncrono no grouped: REJEITADO

A mesma política `DS4_QWEN_ASYNC_MERGE` do M=1 foi estendida ao grouped
(CB do merge fica aberto para gravar shared + próxima camada enquanto o fio
está em voo). No primeiro prefill longo de teste o worker travou aos
**640/2012 tokens** (31,8%): o líder abortou com
`Qwen TP-EP routed batch exchange failed at layer 0 (rows=16)` e o nó 2
parou de responder (ping 100%, SSH sem rota). O `dmesg` do nó 1 está limpo;
o journal do worker (boot -1) deve ser lido no próximo boot.

Decisão: **reverter o async no grouped** e manter o merge síncrono, que
completou 2/2 prefills de 2012 tokens nas mesmas condições. O async do M=1
(validado) permanece. P1b (shared executando durante o fio) **não foi
tentado** e fica bloqueado até a causa do hang de GPU no prefill longo do
TP ser isolada (a suspeita continua sendo command buffer grande/ring
timeout no amdgpu, como no incidente do cap 128).

Binário estável desta sessão: `c946c556c2091c4b` (device select + QSA
token-wise + fast gate do prefill + merge síncrono; cap 16). O worker
precisa de reboot físico; o smoke DeepSeek p65/p35 já havia passado com o
binário `d7645829ab5a52ea` (21,79 t/s de geração, rc=0).

### 13.3 Próxima retomada

1. Recuperar o nó 2, ler o journal do boot anterior e procurar
   `amdgpu`/`gpuvm` no instante do hang (17:12–17:15 de 11/09).
2. Re-sincronizar o binário estável `c946c556…` no worker e repetir o
   story2k N=32 para confirmar 14,1–14,4 t/s e estabilidade.
3. Só então avaliar P1b com telemetria de `ring timeout` e, idealmente,
   com o prefill segmentado (o `qwen_large_batch_seg` está desligado no TP).

### 13.4 Terceiro hang e endurecimento do harness (17:27)

Após o reboot, a verificação do binário estável rodou o story2k uma vez
(prefill 19,69 / generation 11,30, EOG em 5 tokens) e caiu no **relançamento
imediato**: o worker tinha acabado de sair (`tp worker: leader finished` às
17:26:53) e o run 2 subiu às 17:27:12; o nó travou antes do SSH do worker
responder (último `MemAvailable` monitorado 19,5 GiB; 6 falhas de SSH em
seguida). Novamente **sem nenhuma mensagem de kernel** no journal do boot
anterior. O nó 1 ficou limpo.

Hipótese agora mais forte para este hang: **relançamento durante o dreno de
memória do Vulkan/TTM** (o AGENT.md proíbe explicitamente iniciar run pesado
enquanto a memória do anterior drena). O harness `run_tp_rep3.sh` passou a
esperar piso de memória nos dois nós (`MemAvailable` ≥ 60 GiB no líder e
≥ 38 GiB no worker) antes de subir o par.

Estado dos três hangs de 11/09:

| # | config | quando | kernel log |
|---|---|---|---|
| 1 | bridge host, QSA batched ON, cap 16 | chunk 2 de 2012 tokens (15:14) | nenhum |
| 2 | device select, QSA off, fast prefill, **async merge** | 640/2012 tokens (17:06) | nenhum |
| 3 | device select, QSA off, fast prefill, merge síncrono | entre runs / relaunch (17:27) | nenhum |

O ponto comum dos três é o worker de 48 GiB sob prefill longo de TP; o #3
não foi durante o compute. Enquanto isso, o single-node no líder rodou o
mesmo prompt de 2012 tokens várias vezes sem incidente. Recomendação:
power-cycle completo do nó 2, checar temperaturas/firmware do amdgpu e
retomar com prefills curtos (70/256 tokens) e piso de memória entre runs;
não repetir o prefill de 2012 tokens no TP até a causa ser isolada.

### 13.5 Power-cycle + escalada de prefills: o segundo ciclo longo trava

Após o power-cycle completo do nó 2, a escalada com o binário estável
`c946c556…` e os pisos de memória do harness deu:

| run | prompt | prefill t/s | generation t/s | worker |
|---|---|---:|---:|---|
| ENSO (21) | n=8 | 15,07 | 16,40 | ok |
| story70 | n=4 | 17,79 | 15,98 | ok |
| story1k | n=8 | 19,71 | 13,81 | ok |
| story2k #1 | n=32 | 20,04 | **14,20** | ok |
| story2k #2 | n=32 | — | — | **hang no chunk 12** |

A falha do segundo ciclo longo tem assinatura diferente dos hangs
anteriores: o **fast gate expirou em seq 529** (chunk 12, ~176 tokens):
`timeout waiting Qwen fast RDMA gate seq 529`, `RDMA Qwen fast gate seq 529
failed — TCP fallback`, e o worker já não respondia. O monitor de memória
mostrava o estado normal de carga (28,2 GB usados, 19,0 GB disponíveis) e o
piso de 38 GiB tinha sido respeitado — então **não é o dreno do relançamento
desta vez**: o GPU do worker travou em pleno prefill, cada vez mais cedo com
a carga acumulada do boot.

Padrão do dia no worker (todos sem log de kernel):
1. primeiro prefill longo após boot limpo: passa;
2. segundo prefill longo no mesmo boot: trava (chunk 2, chunk 640, chunk 12
   conforme a configuração).

Hipóteses para a próxima sessão (em ordem):
1. **estado/leak de TTM/GTT no worker** após um ciclo pesado — registrar
   `mem_info_gtt_used`/`mem_info_vram_used` antes/depois de cada run e
   comparar com o `MemAvailable`;
2. **termal/energético** do SoC do worker sob carga sustentada — monitorar
   `gpu_busy_percent`, temperatura e clocks;
3. **fast gate** vs caminho legado: repetir o segundo ciclo com
   `DS4_QWEN_RDMA_FAST_GATE=0` para isolar (o hang de 15:14, antes do fast
   gate, sugere que o problema não é o framing, mas vale confirmar);
4. stream de `dmesg -w` do worker para o líder durante o segundo ciclo,
   porque o journal do boot que trava não registra nada.

Enquanto o ponto 1–4 não fechar, o TP-EP Qwen fica **funcional para um
ciclo por boot** (14,20 t/s no story2k, ~4% atrás do single-node 14,85),
mas não é produção.

### 13.6 Pós-ajustes da máquina: TP-EP estável e promovível

O usuário fez ajustes no worker e a matriz completa passou, incluindo o
segundo ciclo longo que travava. Evidência (binário `c946c556…`, RDMA
estrito, p50/p50, cap 16):

| run | prefill t/s | generation t/s | stop |
|---|---:|---:|---|
| ENSO 21 tok, N=8 | 14,61 | 16,06 | limit |
| story 70 tok, N=4 | 17,57 | 18,01 | limit |
| story 1024 tok, N=8 | 19,55 | 16,65 | limit |
| story2k #1, N=32 | 19,99 | 14,31 | eog(5) |
| story2k #2, N=32 | 20,42 | 14,51 | eog(5) |
| story2k #3, N=32 | 20,01 | 14,43 | eog(5) |
| story2k #4, N=32 | 20,00 | 14,40 | eog(5) |
| story2k #5, N=32 | 20,03 | 14,12 | eog(5) |

- **5/5 ciclos longos** completaram; o worker ficou online; zero `SSH_FAIL`.
- Instrumentação durante os runs: **GTT pico 25,7 GiB → 60,9 MB ao final**
  (sem leak), VRAM máx 505 MB, `gpu_busy` máx 89 %, temp máx 62 °C,
  `dmesg -w` ao vivo sem um único fault de `amdgpu`/`gpuvm`.
- Geração ENSO N=128 (steady, 128 tokens): **TP 14,69 t/s** contra
  **single-node 12,30 t/s** → **+19%** no regime curto/médio.
- Story2k saturado: TP mediana 14,40 contra single-node 14,85 → **~3% atrás**
  (o denso replicado domina; o prefill token-wise do QSA-B10 custa ~20% no
  prefill: 20 vs 25).
- Witness: ENSO exato × device **byte-idêntico**; RDMA × TCP N=128
  **byte-idêntico**.

Resumo da evolução do TP-EP nesta auditoria: 12,4 t/s (0,84×) → **14,40/14,69
t/s** (0,97× no saturado, 1,19× no ENSO). O gate de promoção formal
(`>= 14,85` no story2k) ainda não fechou por ~3%, mas o TP agora é ganho
líquido no regime curto e paridade funcional no saturado, com a estabilidade
observada 5/5. P1a (async no grouped) permanece rejeitado; P1b segue em
avaliação; P4 (cap) bloqueado por B10.

### 13.7 Reteste do merge assíncrono (P1a) — aprovado; a conclusão anterior estava errada

A conclusão de que o async era "o gatilho do hang" **não se sustenta**: dos
três hangs, dois não usavam esse caminho e a máquina estava instável. Com os
ajustes do usuário, o async foi reaplicado (`f07b8198…`) e retestado com a
mesma instrumentação:

| run | prefill t/s | generation t/s |
|---|---:|---:|
| story2k #1 | 20,87 | 14,47 |
| story2k #2 | 20,41 | 14,24 |
| story2k #3 | 20,41 | 14,46 |
| story2k #4 | 20,44 | 14,23 |
| story2k #5 | 20,42 | 14,00 |
| ENSO N=128 | 15,26 | **14,99** |

- **5/5 ciclos longos + ENSO N=128**, worker online, zero `SSH_FAIL`, nenhum
  fault novo de `amdgpu`/`gpuvm` no `dmesg -w`.
- Desempenho: geração 14,00–14,47 (mediana 14,24) vs 14,12–14,51 (mediana
  14,40) do merge síncrono — **empate dentro do ruído**. O async fica
  promovido (é o default do M=1 e agora também do grouped), com
  `DS4_QWEN_ASYNC_MERGE=0` como rollback.
- Correção registrada: o hang de 11/09 foi **instabilidade da máquina**, não
  uma propriedade do framing async. Os hangs #1 e #3 nunca passaram por ele.

---

## 14. Prontidão para a divisão do denso (v2)

Com o TP base estável, o orçamento para a v2 fica explícito:

- **Custo atual por token (story2k):** world=1 67,3 ms; TP 69,4 ms
  (14,40 t/s). O EP corta ~8,1 ms de routed e adiciona ~10,2 ms de espera
  GPU-side (≈0,21 ms/camada). O trace de §14.1 mostra que o host já é
  desprezível (~0,01 ms/camada); o resíduo é a dependência da partial do
  peer/merge. Cada redução extra por camada custa ~0,05–0,2 ms/camada
  (fast gate 0,03–0,16 ms de round) se for **combinada e não serializada**.
- **Regra de desenho v2:** **uma única redução combinada por camada** para
  os parciais do denso (QSA + GDN + shared no mesmo payload), não uma por
  componente. Com 2560 floats por parcial, três parciais = ~30 KB/gate, que
  o fast gate carrega num SEND (teto de 1 MiB) e a redução local soma na
  ordem fixa dos ranks.
- **Output head:** split por vocabulário (124160/rank) + argmax local +
  8 bytes/token no coordenador — sem redução por camada e sem tocar o gate
  FFN; é o item de melhor custo/benefício da v2 (~3,4 ms/token).
- **Candidatos por custo crescente:** output head (sem gate novo) →
  shared expert (1 parcial, já previsto no §143) → QSA/GDN (parcial
  combinado) → HC (por último; exige reduce no norm/down).
- **Requisito de entrada:** o gate de promoção do v1 (`>= 14,85` no story2k)
  ainda não fechou (~3%); com o async empatado, o caminho para fechar é o
  prefill (QSA batched determinístico/B10) e P1b (shared durante o fio).
  A v2 começa pelo output head, que não depende disso.

Resumo da sessão: TP-EP Qwen saiu de 0,84× para **0,97× no saturado e 1,19×
no ENSO**, estável em 5/5 ciclos longos com GTT limpo e sem faults; a trilha
para a divisão do denso está definida e orçada.

### 14.1 Trace direto do decode (M=1) com o binário final

`DS4_QWEN_TP_EP_TRACE=1`, ENSO N=4, p50/p50, RDMA (144 amostras de camada,
mediana por camada):

| rank | router | host_route | expert | exchange | total host |
|---|---:|---:|---:|---:|---:|
| líder | 0,001 ms | 0,000 ms | 0,006 ms | 0,002 ms | **0,009 ms** |
| worker | 0,001 ms | 0,000 ms | 0,007 ms | 0,003 ms | **0,012 ms** |

O custo host por camada é agora **~0,01 ms** (0,5 ms/token), contra 1,4 ms
no início da auditoria. Os ~10 ms/token que separam o TP do single-node
(0,97× no saturado) são **GPU-side**: a espera da partial do peer/merge e
as fronteiras de command buffer — exatamente o orçamento que a v2 do denso
consome com a redução combinada por camada. O fast gate cobre de 1 a 16
rows com round de 0,03–0,16 ms, então cada redução adicional cabe no
orçamento se for combinada e não serializada.

Prontidão para a divisão do denso: **fechada**. Base estável (5/5 + 5/5),
host overhead desprezível, transporte validado (RDMA×TCP byte-idêntico),
orçamento e ordem de implementação definidos no §14.

---

## 15. v2 — plano de implementação do output head com split de vocabulário

Primeiro item da divisão do denso (não usa gate novo). Reconhecimento
concluído nesta sessão; a implementação fica para a próxima.

### 15.1 Contrato

- Tensor `output.weight` Q4_K `[n_embd=2560, n_vocab=248320]`.
- Rank 0 calcula as linhas `[0, 124160)`, rank 1 `[124160, 248320)`
  (row = token de vocabulário).
- Cada rank faz o **argmax local**; o worker envia a metade de logits ao
  coordenador (reuso do `vocab_split` do DeepSeek) e o coordenador faz o
  argmax global — mesma semântica greedy do single-node.
- Ganho esperado: matvec do output head pela metade (~3,4 → 1,7 ms/token) e
  ~0,64 GiB a menos de arena por rank; custo: 0,5 MB/token na control socket
  (só no caminho greedy, aceitável).

### 15.2 Pontos de código

- identidade: `ds4_tp.c:3850` já força `vocab_split=0` para Qwen; passar a
  `=1` sob `DS4_QWEN_TP_VOCAB_SPLIT=1` (opt-in, hello valida).
- troca: `ds4_tp_send_logits_half`/`recv_logits_half` (`ds4_tp.c:3653`) e os
  call sites `ds4.c:79829` (recv no líder) e `ds4.c:81607/81688`
  (send no worker) — reutilizar o mesmo protocolo.
- model-map: estender `qwen4exp_model_map_sharded_spans` (`ds4.c:8247`) para
  fatiar `w->output` por `rank` (uma faixa contígua de `vhalf` linhas).
- executor M=1: `qwen_vulkan_executor_eval_token` (~64858) — substituir o
  matvec cheio por um view do output com `abs_offset += rank*vhalf*row_bytes`
  e `dim[1]=vhalf`; argmax local em `vhalf`; publicar/consumir a metade.
- executor batch/prefill: `eval_batch` (~65475) só materializa a última
  linha; manter o split também lá (o output head de prefill já é barato).
- `qwen_vulkan_executor_read_logits`/`ds4_session_sample`: com
  `vocab_split=1` o líder passa a ter a metade do worker via a troca, então
  o vetor completo continua disponível para sampling; validar o caminho
  `DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1`.

### 15.3 Gates

1. Ilha: view de meia-matriz + argmax local contra as linhas completas
   (bit-idêntico por faixa).
2. Par: ENSO e story2k com `DS4_QWEN_TP_VOCAB_SPLIT=1` — stream greedy
   **byte-idêntico** ao caminho replicado; RDMA e TCP.
3. Medir o ganho no trace (output stage) e a estabilidade 5/5.
4. Rollback: `DS4_QWEN_TP_VOCAB_SPLIT=0` (default), que mantém a identidade
   e o executor atuais intactos.

### 15.4 Estado

Nada foi alterado no código nesta rodada; o default segue `vocab_split=0`.
A sessão entrega o plano com os pontos exatos e a ordem de implementação
(output head → shared → QSA/GDN → HC).

### 15.5 Implementação (11/09/2026, opt-in) — status

O output head com split de vocabulário foi implementado atrás de
`DS4_QWEN_TP_VOCAB_SPLIT=1` (default 0, byte-idêntico ao v1). Duas revisões
do plano original, decididas em conjunto:

1. **Greedy troca 8 bytes, nunca half-logits.** Cada rank faz o argmax local
da sua metade; o worker envia `{índice global, valor}` e o coordenador funde
com `ds4_tp_argmax_merge_half()` (empate → rank 0 = menor índice, idêntico
ao argmax cheio). O half-logits só cruza o fio quando o sampling/logprobs/
save realmente pede o vetor: o líder envia `DS4_TP_FRAME_LOGITS_REQUEST` e o
worker responde com o frame `DS4_TP_FRAME_LOGITS` já existente.
2. **Arena recalculada.** `output.weight` Q4_K `[2560,248320]` =
   341,0 MiB; a metade é 170,5 MiB. Medido no par: 25,16 →
   **24,99 GiB/rank** (delta ~174 MiB/rank; o 0,64 GiB do §15.1 estava
   ~2× errado).

Evidência: gate de ilha `DS4_VK_QWEN_OUTPUT_SPLIT_ONLY=1` 30/30
(meia-matriz bit-idêntica + merge de argmax com empate exato); ENSO N=32
split=0 × split=1 com **stdout byte-idêntico** (`cmp`); story2k 2012 tok
split=1 fechou `rc=0` (prefill 18,94 / gen 14,49 t/s; binário
`8a1b37b8…`, RDMA p50/p50).

Bloqueio dos gates restantes: o nó 2 degradou (NIC mlx5 com
RX/TX timeout e quedas de SSH com a máquina de pé; hang no registro do
slab RDMA depois de `connected`, antes de qualquer código do split;
resets anteriores com `clocksource: Watchdog remote CPU` e sem oops).
Os gates pendentes (5 reps story2k, cross-check TCP, binário final
`7b3ac605…`, smoke DeepSeek) e a reprodução estão no handoff
[HANDOFF-2026-09-11-qwen-tp-v2-output-split.md](../handoffs/HANDOFF-2026-09-11-qwen-tp-v2-output-split.md).
Próximo item da v2: shared expert com uma única redução combinada por
camada (§14).
