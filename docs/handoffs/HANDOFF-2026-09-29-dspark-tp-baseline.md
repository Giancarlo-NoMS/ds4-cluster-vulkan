# HANDOFF — DSpark baseline em TP/EP (DeepSeek V4 Flash Preview, 2026-09-29)

**Status**: campanha de medição concluída (29 runs, 28 OK + 1 abortado por
queda do worker).  Nada promovido, nada commitado; `ds4` de produção
`028e002e9edbdb8a` intacto nos dois ranks (verificado byte-idêntico após a
build diagnóstica).  Sem tuning, sem mudança de produção.

**Artefatos**: `docs/audits/artifacts/dspark-tp-baseline-20260929/`
(status por run, logs, dumps, `analysis.txt`, `dspark-baseline-rows.json`,
`analyze_dspark.py`, `PATCH-dspark-tp-diag.diff`,
`FAULT-2026-09-29-worker-drop-f32k-dspark.md`).

---

## 0. Veredito

1. **Com o binário atual, DSpark não inicializa em TP.**  O gate
   `support_tp_allowed` (ds4.c:88740, snapshot `c7f80f7` de 2026-09-28)
   só permite `--mtp` no líder TP para o preditor Qwen; para DeepSeek o
   bloco inteiro de carga do support model é **pulado em silêncio**.
   Run `dc-current-dspark` (binário `028e002e…`, TP, `--mtp … --dspark`):
   `dspark_detected=0`, sem banner de commits, sem stats — decode comum.
   Não há erro, aviso nem fallback: é fatal silencioso.
2. **Reabilitando o gate com um patch de 1 linha**, o runtime DSpark
   completo funciona no par: support model detectado (`stages=3 block=5
   markov_rank=256 tensores=81 missing=0 invalid=0 metadata_errors=0`),
   propostas, verificação TP (frames VERIFY), commits replay-safe e
   telemetria — **zero resets/faults** nos 28 runs válidos.
3. **O DSpark replay-safe é estruturalmente mais lento que o decode
   comum**: o default atual re-decodifica cada token aceito pelo caminho
   exato (`saved=0` por construção), então o custo extra **nunca** é
   compensado.  Medido: **+28% a +213%** no wall dependendo de
   prompt/limiar/contexto (pong 2048: 13,73 → 9,90 t/s; promessi 8192:
   11,85 → 5,31 t/s; blocos fixos de 5: 4,05–4,93 t/s).
4. **Gargalo dominante: o verifier batch.**  300–704 ms por bloco
   verificado (2–5 linhas no caminho de prefill, 43 camadas + gates TP),
   contra 73–88 ms de um token de decode comum.  Depois dele: o drafter
   (7–61 ms/ciclo) e o replay (6,6–54,9 ms/token).  Overhead de
   scheduling/orquestração puro: **<1%** do wall especulativo.
5. **Acceptance baixo/instável**: 58,8% (pong, limiar 0,7), 71,4%
   (promessi 8K, 0,7), **0%** (promessi 1K, 0,7 — gate de confiança zera
   todas as propostas), 26–45% com blocos fixos de 5.  Tokens aceitos por
   verificação: 1,17–3,33.
6. **Trajetória**: todos os braços replay-safe (default, `--dspark-confidence
   0`, `--dspark-confidence 0.3`) reproduzem **stdout byte-idêntico** ao
   decode comum (4/4 dumps `--dump-logprobs` = base; 12/12 runs safe =
   `same`).  Os braços de commit direto divergem (documentado no README e
   confirmado aqui).
7. **F32K DSpark não foi medido**: o worker 10.10.10.2 saiu da rede no
   meio do prefill do run F32K DSpark (layer 5, 51%).  O líder ficou
   saudável (sem fault, GTT 61,4 GiB de pico); a falha é do worker
   (mesma classe do incidente de 2026-08-25).  Detalhes em
   `FAULT-2026-09-29-worker-drop-f32k-dspark.md`.

---

## 1. Setup

- **Cluster**: líder 96 GB (GTT 88 GiB, Xorg vivo), worker 46 GB (GTT
  42 GiB), ambos Radeon 780M/RADV, RDMA (`rocep1s0f0`, gid 4), split
  expert **65/35**, `--prefill-chunk 1024` no F8192/F32768.
- **Binário de produção**: `ds4`=`028e002e9edbdb8a` (líder+worker),
  o mesmo da campanha C1 (`HANDOFF-2026-09-29-deepseek-decode-c1-final.md`).
- **Build diagnóstica**: `ds4-dspark-tp-diag`=`2a92a06be3fde395`; único
  diff (1 linha) em `PATCH-dspark-tp-diag.diff`:

```c
-        (opt->tp.role == DS4_TP_LEADER && qwen_target);
+        (opt->tp.role == DS4_TP_LEADER && (qwen_target || opt->dspark));
```

  A build foi feita, o binário de produção foi restaurado e conferido
  byte-idêntico (`cmp` + sha256); a patched build fica só no diretório
  de artefatos e em `/root/ds4-cluster/ds4-dspark-tp-diag` no worker.
  **Isto é um diagnóstico, não uma promoção**: qualquer reabilitação
  definitiva do DSpark TP precisa ser uma decisão explícita (item §5).
- **Harness**: `dspark-tp-run.sh` (derivado do `tp-cm-run.sh`):
  - TP/EP sempre; worker nunca recebe `--mtp` (support model residente só
    no líder, como na topologia histórica);
  - **stdout do líder/worker separado do stderr** (a trajetória gerada é
    comparável byte-a-byte; o ruído do backend fica no stderr);
  - braços: `base`, `base-dump` (`--dump-logprobs`), `dspark`,
    `dspark-c0` (`--dspark-confidence 0`), `dspark-c03`
    (`--dspark-confidence 0.3`), `dspark-direct`
    (`DS4_DSPARK_DIRECT_COMMIT=1`), `dspark-c0-direct`, `dspark-strict`;
  - status por run com hashes dos dois ranks, banners de init/commit,
    linha de stats, `DS4_TP_PROFILE`, exit codes e delta de ring reset;
  - `verdict=OK` só com líder e worker exit 0 e `ring_delta=0` nos dois.
- **Filas** (via `scripts/vk-queue.sh --detach`): `queue-dc-current`,
  `queue-dc-smoke`, `queue-dc-pong2048`, `queue-dc-matrix` (20 labels),
  `queue-dc-final` (`state-dc-*` correspondentes).
- **Prompts determinísticos**: `pong-htmljs.txt` (código, o prompt das
  campanhas DSpark de 2026-08-19/20) e `promessi-tp{1024,8192,32768}.txt`
  (prosa, corpus C1).  Greedy `--temp 0 --seed 42`.
- **Contabilidade** (verificada: fecha com o wall em todos os runs):
  `wall_decode ≈ target_ms + propose_ms + spec_total_ms`; `target_ms` é
  cronometrado antes do drafter, `propose_ms` cobre só o drafter e
  `spec_total_ms` cobre snapshot+verify+replay+orquestração do ciclo.

---

## 2. E2E — decode comum vs DSpark (mesmo prompt/ctx, TP 65/35)

| prompt (tokens) | ctx | gen | base t/s | dspark 0.7 | Δ | c0 (5 fixos) | direct | c0-direct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pong (9) | 2048 | 128 | **13,73** (r2 13,67) | 9,90 | −27,9% | 4,86 | 8,68 | 5,29 |
| pong (9) | 8192 | 128 | **13,70** | 10,03 | −26,8% | 4,93 | — | 5,48 |
| promessi (1016) | 2048 | 64 | **13,21** | 11,04 | −16,4% | 4,23 | — | — |
| promessi (8028) | 8192 | 64 | **11,85** | 5,31 | −55,2% | 4,05 | — | — |
| promessi (32112) | 32768 | 64 | **11,31** | *abortado* | — | — | — | — |

- `dspark-c03` (limiar 0,3) no pong 2048: 6,98 t/s (pior que o default
  0,7 e que o direct): em modo replay-safe, baixar o limiar só aumenta
  verify/replay sem economia.
- Os números de geração são medidos só no decode (o prefill não é
  afetado); a variância run-a-run do par (documentada em ~±2–11%) não
  muda nenhuma conclusão, todas as diferenças são ≥16%.
- O F32K base mediu prefill 39,42 t/s (abaixo dos 49,19 históricos do
  c5k — variância de staging do par, não regressão de código); a
  comparação DSpark×base no F32K ficou pendente pela queda do worker.

---

## 3. Acceptance, rejeições e fallback

| run | ciclos | propostos | aceitos | acc% | acc/verify | verificações | no_draft | sched_skips | draft_len_hist | accepted_len_hist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| pong2048 dspark | 109 | 17 | 10 | 58,8 | 2,00 | 5 (full=5) | 102 | 81 | 2:5,3:1,4:1 | 0:104,2:5 |
| pong2048 c0 | 60 | 230 | 60 | 26,1 | 2,73 | 22 (4+18) | 14 | 14 | 5:46 | 0:38,1:4,2:9,3:2,4:3,5:4 |
| pong2048 c03 | 80 | 64 | 39 | 60,9 | 3,00 | 13 (7+6) | 63 | 49 | 2:2,3:5,4:5,5:5 | 0:67,2:6,3:2,4:4,5:1 |
| pong2048 direct | 91 | 38 | 28 | 73,7 | 2,33 | 12 (9+3) | 77 | 59 | 2:9,3:2,4:1,5:2 | 0:79,1:1,2:7,3:3,4:1 |
| pong2048 c0-direct | 46 | 190 | 73 | 38,4 | 3,17 | 23 (6+17) | 8 | 8 | 5:38 | 0:23,1:2,2:8,3:3,4:4,5:6 |
| prom1024 dspark | 55 | **0** | 0 | — | — | 0 | 55 | 47 | none | 0:55 |
| prom1024 c0 | 41 | 140 | 14 | 10,0 | 1,17 | 12 (0+12) | 13 | 13 | 5:28 | 0:29,1:10,2:2 |
| prom8192 dspark | 25 | 42 | 30 | 71,4 | 3,33 | 9 (7+2) | 13 | 9 | 2:2,3:5,4:2,5:3 | 0:16,2:2,3:3,4:3,5:1 |
| prom8192 c0 | 19 | 80 | 36 | 45,0 | 3,00 | 12 (2+10) | 3 | 3 | 5:16 | 0:7,1:4,3:2,4:4,5:2 |

- **Rejeições**: `rejected_mid=0` em todos os runs; as rejeições aparecem
  como `miss_first` (2–24) — o primeiro draft já não bate e nenhum verify
  é disparado.
- **Fallback**: no modo replay-safe, `replay_fallbacks` incrementa 1 por
  ciclo com bloco aceito (todos os blocos passam pelo replay); direct=0.
  `verifier_unavailable=0` e `errors=0` em todos os runs.
- **O gate de confiança 0,7 é o teto de tudo em prosa**: no prom1024
  `propose=377 ms` e `prop_logits=0`/`prop_markov=0` — o
  `sigmoid(confidence0) >= 0.7` falha em 55/55 ciclos.  No pong só 7/109
  ciclos chegam a gerar draft.  Com confiança 0 o drafter é forçado ao
  caminho de probe (lê 5×129280 logits para a CPU + markov na CPU:
  `prop_logits=1160 ms`), o que **encarece** o drafter e não melhora o
  saldo.

---

## 4. Decomposição de tempo (ms por token gerado)

`target` = decodes-alvo (1º token de cada ciclo + os tokens do tail);
`propose` = drafter; `verify` = batch; `replay` = re-decode exato dos
aceitos; `snap` = fronteira; `spec` = ciclo especulativo completo;
`extra` = propose+spec (trabalho adicionado); `saved` só existe no direct.

| run | wall | target | propose | verify | replay | snap | spec | extra | saved | net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pong2048 base | 72,8 | 72,8 | — | — | — | — | — | — | — | — |
| pong2048 dspark | 101,0 | 72,6 | 9,5 | 11,7 | 6,6 | 0,2 | 18,7 | **28,2** | 0 | −28,2 |
| pong2048 c0 | 205,8 | 43,1 | 22,5 | 99,6 | 39,3 | 0,6 | 140,1 | **162,6** | 0 | −162,6 |
| pong2048 c03 | 143,3 | 55,0 | 12,9 | 47,4 | 25,9 | 1,0 | 75,2 | **88,1** | 0 | −88,1 |
| pong2048 direct | 115,2 | 62,8 | 12,3 | 34,6 | 4,9 | 0,4 | 40,0 | **52,3** | 13,5 | −38,8 |
| pong2048 c0-direct | 189,0 | 35,4 | 18,8 | 105,1 | 28,3 | 0,8 | 134,8 | **153,7** | 20,1 | −133,6 |
| prom1024 base | 75,7 | 75,7 | — | — | — | — | — | — | — | — |
| prom1024 dspark | 90,6 | 84,4 | 5,9 | 0 | 0 | 0 | 0 | **5,9** | 0 | −5,9 |
| prom1024 c0 | 236,4 | 65,1 | 28,3 | 120,4 | 20,8 | 1,0 | 142,9 | **171,3** | 0 | −171,3 |
| prom8192 base | 84,4 | 84,4 | — | — | — | — | — | — | — | — |
| prom8192 dspark | 188,3 | 48,7 | 15,6 | 77,8 | 45,0 | 0,7 | 123,9 | **139,5** | 0 | −139,5 |
| prom8192 c0 | 246,9 | 40,4 | 18,0 | 132,0 | 54,9 | 0,8 | 188,3 | **206,3** | 0 | −206,3 |

**Custos unitários**:

- **Verifier**: 300 ms/bloco (pong2048 dspark, 2,0 aceitos), 579 ms (c0,
  2,7), 369 ms (direct, 2,33), 553 ms (prom8192 dspark, 3,33), 704 ms
  (prom8192 c0, 3,0), 642 ms (prom1024 c0, 1,17).  `verify_layer` é
  97–99% disso; `verify_upload` 33–114 ms por run.
  Em contexto longo o verify cresce (553 ms/bloco a 8K) e fica **1,5×**
  o custo por linha do decode comum (3,33 aceitos × 84,4 ms = 281 ms de
  trabalho útil para 553 ms gastos).
- **Drafter por ciclo**: 6,9 ms (prom1024, só cadeia+conf0 sem draft),
  11,1 ms (pong dspark), 20,7 ms (c03), 40,0 ms (prom8192 dspark),
  48,1–60,8 ms (c0, caminho probe).
- **Replay**: 39,3–54,9 ms/token no c0 e prom8192 (≈ custo do decode
  exato), 6,6–13 ms/token no default (poucos aceitos).
- **Scheduling/orquestração**: `spec − (verify+replay+snap)` = 17 ms
  (pong dspark), 75 ms (c0), 30 ms (prom8192 dspark) em runs inteiros —
  **0,4–0,7%** do wall especulativo.  Os `scheduler_skips` (81/109 no
  pong) economizam drafter, mas a política padrão não usa timing
  (`DS4_DSPARK_SCHEDULER_MAX_MS_PER_ACCEPT_MILLI=0`), então não há custo
  de medição; o "overhead de scheduling" não é um gargalo.

**TP/gates** (`DS4_TP_PROFILE=1`, pong ctx 2048, gen 64):

| braço | gates | bytes | gate wall líder | gate wall worker | líder ms/token | logits n |
|---|---:|---:|---:|---:|---:|---:|
| base | 5461 | 95,1 MB | 140,2 ms | 767,3 ms | 2,2 | 63 |
| dspark | 5762 | 103,6 MB | 553,9 ms | 1051,4 ms | **8,7** | 54 |
| c0 | 6063 | 138,8 MB | 894,9 ms | 2263,3 ms | **14,0** | 25 |

- O número de gates não explode porque no replay-safe o replay **substitui**
  os decodes-alvo (o total segue ~86 gates por token gerado); o que cresce
  é o **tempo exposto no gate durante o verify**: +414 ms no líder
  (+6,5 ms/token) no dspark, porque as 43 camadas do batch não têm
  compute local para sobrepor.  O worker espera muito mais (2263 ms no
  c0) — assimetria de shard 65/35.
- A troca de logits (`ds4-tp-prof-logits`) é ~0,05–0,07 ms por decode e
  não cresce com DSpark (o replay substitui o decode comum).

---

## 5. Memória, resets e trajetória

- **GTT (líder)**: base 55,4–56,2 GiB de pico; DSpark 61,0–62,0 GiB
  (+5,6–5,8 GiB = support model 5,58 GiB + buffers), F32K abortado com
  61,4 GiB de pico.  Teto desktop da fila: 82 GiB → folga confortável.
- **Plano do líder DSpark**: `63,20 GiB` (ctx 2048) / `62,19 GiB`
  (ctx 8192): target 55,25 + support 5,58 + graph 1,01–1,99 + spec/DSpark
  0,11–0,17 + KV 0,19–0,21.  Worker inalterado (`35,0–36,0 GiB`).
- **Resets/faults**: **28/28 runs `verdict=OK` com `ring_delta=0` nos dois
  ranks** e dmesg sem `ring gfx_0.0.0 timeout`/`GPU fault`/`page fault`.
  O único aviso `amdgpu: VM memory stats … non-zero when fini` é benigno
  (aparece no exit de todo processo, inclusive nos runs OK).
  A run F32K DSpark abortou por **queda da máquina worker** (rede), sem
  fault no líder — ver §0.7 e o FAULT anexo.
- **Trajetória**: 4/4 `base-dump` reproduzem o stdout do base
  (`dump_text + "\n" == stdout`); 12/12 runs safe (dspark/c0/c03) com
  stdout **byte-idêntico** ao base do mesmo prompt/ctx; 3/3 runs direct
  divergem.  Repetições A/B do mesmo braço idênticas (base r1=r2 13,73/13,67;
  c0 r1=r2 4,86/4,87).

---

## 6. Gargalo dominante (cadeia de causalidade)

1. **Commit model**: no default replay-safe, `saved=0` — todo token
   aceito é re-decodificado pelo caminho exato.  O DSpark só pode
   *adicionar* custo; não existe cenário em que supere o decode comum.
2. **Verifier batch**: 300–704 ms por bloco de 2–5 linhas, 4–8× um token
   comum; é o maior termo do `extra` em todos os braços com propostas
   (11,7 → 132,0 ms/token).  O caminho é o de prefill (B=2–5) com uma
   gate por camada e sem overlap.
3. **Baixo aproveitamento**: 1,17–3,33 aceitos por verificação; no
   prom1024 as propostas nem existem (confiança 0,7).  Mesmo com blocos
   fixos de 5 no código (pong c0), a taxa é 26,1%.
4. **Drafter**: 7–61 ms por ciclo, dominado por `prop_chain` (3 estágios)
   e `prop_logits`; em contexto 8K o `prop_cache`/cadeia crescem.
5. **Replay**: em modo safe, +6,6–54,9 ms/token (re-decode dos aceitos).
6. **Gates TP**: +6,5–11,8 ms/token de exposição no líder (verify); não é
   a causa primária, mas amplifica o item 2.

Referência histórica: a campanha de 2026-08-20 já media verifier
+ snapshot > trabalho economizado com ~2,1 aceitos/verificação; o quadro
não mudou — o que mudou é que agora temos a decomposição por token e a
prova de que o modo safe é um teto estrutural.

---

## 7. Estrutural vs portável para o DSpark 0731

### Estrutural (não depende do checkpoint; precisa de decisão antes do port)

1. **Modelo de commit** (o item decisivo): replay-safe nunca ganha;
   direct commit ganha pouco e diverge a trajetória.  O caminho para
   performance exige commits batch com um verify numericamente alinhado
   ao decode (a divergência batch×decode foi a causa raiz dos artefatos
   multilíngues de 2026-08-24 e **segue não resolvida**).  Portar o 0731
   sem decidir isso reproduz uma configuração de perda garantida.
2. **Custo do verify**: kernels M=2–5 no caminho de prefill, 43 camadas,
   uma gate por camada, sem overlap de compute.  Precisa de um verify
   dedicado (linhas pequenas) ou de um teto de aceitação muito maior.
3. **Calibração da confiança**: o limiar 0,7 (Vulkan) zera propostas em
   prosa e deixa 6% dos ciclos no código; o head de confiança/markov
   atual não paga o verify.
4. **Scheduler**: heurístico e sem timing por padrão; hoje esconde parte
   do drafter, mas não muda o saldo.
5. **Memória**: +5,6 GiB no líder, ok em 62 GiB; com 96+96 o orçamento
   fica ainda mais folgado.

### Portável (reusa-se no 0731 com pouca ou nenhuma mudança)

1. **Gate de reabilitação TP**: o patch de 1 linha (ou equivalente) e o
   conceito de leader-only support model; decidir e documentar.
2. **Loader/binder do support model**: detecção por metadata
   (`dspark.block_size`, `markov_rank`, `noise_token_id`,
   `target_layer_ids`), validação de layout (81 tensores/3 estágios no
   support preview; F32/F16/Q8_0/Q2_K/IQ2_XXS), `missing=0 invalid=0`.
   O mesmo validador aceita o GGUF 0731 se o layout bater — **verificar
   `target_layer_ids` e a tabela de tensores do 0731 antes de assumir**.
3. **Protocolo TP de verificação** (frames VERIFY/VERIFY_STEP/VERIFY_COMMIT
   + replay lockstep no worker, `ds4_session_tp_spec_cycle`): agnóstico de
   checkpoint e já testado em Vulkan/RDMA.
4. **Instrumentação**: stats (propose/verify/replay/snapshot/confiança) e
   o harness A/B de TP (`dspark-tp-run.sh`) — reutilizáveis direto para
   o baseline 0731.
5. **Caminho de cache/atenção não-causal do support model** e o bypass de
   sharding no Vulkan (`ds4_vulkan.c:842`: o support map não é TP-sharded)
   — independentes do checkpoint.
6. **Contabilidade**: `wall ≈ target + propose + spec` já validada; serve
   de gate econômico para qualquer promoção futura.

### Observações de compatibilidade

- O support local é `gguf/DeepSeek-V4-Flash-DSpark-support.gguf` (o
  correto para o preview q2 em uso).  O `download_model.sh ds4f-dspark`
  aponta hoje para `…-DSpark-support-0731.gguf` — para o 0731 será
  preciso baixá-lo separadamente e revalidar o par (o README exige
  checkpoint idêntico).
- O `support_tp_allowed` é o **único** bloqueio de runtime encontrado;
  com ele, init/estatística/verify/commit rodam de ponta a ponta.

---

## 8. Reprodutibilidade

```sh
A=docs/audits/artifacts/dspark-tp-baseline-20260929
# 1) build diagnóstica (1 linha) e binário de produção preservado
#    PATCH-dspark-tp-diag.diff; hash 2a92a06be3fde395
# 2) fila (Xorg vivo; guard 82 GiB)
scripts/vk-queue.sh --detach --state $A/state-dc-matrix $A/queue-dc-matrix.queue
# 3) análise
python3 $A/analyze_dspark.py $A --json $A/dspark-baseline-rows.json
```

- `state-dc-*/` : `.guard` (snapshot/memlog/GTT peak), `.done/.fail`,
  `queue.log`.
- `status-*.txt` : um por run (contrato de veredito).
- `tp-*-leader.stdout` / `.stderr` e `tp-*-worker.*`: trajetória e logs.
- `dc-*.json`: dumps de logprobs dos braços `base-dump`.
- `dspark-baseline-rows.json` / `analysis.txt`: tabela consolidada.

## 9. Pendências (não executadas)

1. Repetir `dc-prom32768-dspark` (e rodar `dc-pong2048-strict`,
   `dc-pong2048-dspark-r2`) **quando o worker voltar** — labels .fail/
   não-rodados em `state-dc-final`; a fila retoma com
   `VK_QUEUE_FORCE=1` ou apagando os `.fail`.
2. Não promover a build diagnóstica como está: a reabilitação do DSpark
   TP deve ser explícita (e idealmente antes, resolver o modelo de commit
   do §7.1).
3. Nada foi commitado — regra do repositório.
