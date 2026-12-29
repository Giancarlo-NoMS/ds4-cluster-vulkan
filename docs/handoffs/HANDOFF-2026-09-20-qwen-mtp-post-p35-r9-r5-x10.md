# HANDOFF — Qwen MTP pós-P3.5: R9 budget/época, R5 device, §10 estendida (2026-09-20)

Continuação dos handoffs `...-r9-hysteresis.md` e `...-r9-calibration.md`.
Fechados nesta rodada: gate por orçamento de geração, época por
request/turno (alternância EOG comprovada), R5 (sigmoid do shared scalar em
device + buffers persistentes), §10 estendida (14 células EP com AUTO=1) e
revalidação do histograma m_e.  Diário no IMPLEMENTATION; tabelas completas
em `artifacts/qwen-mtp-post-p35-r9/SUMMARY.md`.

## 1. Estado a confiar (fim da sessão)

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4` | `afa843a5eeb59931` |
| `ds4.c` | `7084bac9d767c8f0` |
| `ds4.h` | `196f9b69073e240a` |
| `ds4_cli.c` | `7dbd17043232f6e2` |
| `ds4_vulkan.c` | `27e2c427dc3932e6` |
| `ds4_gpu.h` | `75dee1115ef27309` |
| `tests/test_qwen_mtp_session` | `226ead132469f730` |
| `vulkan/vk_pipeline.c` | `ccc691f9cde3a5de` (inalterado) |
| `vulkan/vk_pipeline.h` | `c8a1caaf7451d796` (inalterado) |
| `vulkan/shaders/vk_mtp_moe_reduce.comp` | `f909d801c4a08fde` |
| `.../spv/vk_mtp_moe_reduce.spv.h` | `3eb9be9b731aea5e` |

Estado anterior (calibração): `ds4 d23b5e15933646df`, `ds4.c e0c468eb1d92e78d`.
Rebuilds `make -j16` rc=0 (`/tmp/r9budget-build.log`, `/tmp/r9r5-build.log`).

## 2. R9 — gate por orçamento + época por request

- `DS4_QWEN_MTP_AUTO_MIN_TOKENS` (default 0 = desligado) + orçamento por
  sessão (`ds4_session_set_qwen_mtp_gen_budget`, setado pelo CLI antes do
  `sync`): `-n` abaixo do break-even cai no OFF puro **antes** do prime.
- Validação EP 2k128:

| célula | decisão | prime ms | corpo |
|---|---|---:|---|
| `n=8` `MIN_TOKENS=64` | `FALLBACK(budget) 8<64` | **0** | `acbf28aaa0c3` |
| `n=8` OFF puro | — | 0 | `acbf28aaa0c3` |
| `n=128` `MIN_TOKENS=64` | política normal (71 ciclos) | 355,3 | `cad717e7e931` |

- `ds4_session_qwen_mtp_new_epoch` reinicia só o estado de lucratividade por
  request/turno (frontier transacional intacto).
- Alternância EOG real (REPL local, `r9epoch-enso-coding`): turno 1 (enso)
  `FALLBACK@15 streak=3`, resumo `cycles=15 k0=40 fallback=1`; turno 2
  (coding) **nova época**: `cycle=1 cum_eff=0`, resumo `cycles=35
  fallback=0` — o fallback sticky não atravessou a época.

## 3. R5 — sigmoid em device + buffers persistentes

- `vk_mtp_moe_reduce.comp`: recebe o logit cru do shared (`sg`) e aplica
  `sigmoid` in place; o host não lê mais `shared_scalar` nem monta/uploads o
  gate.  Pesos roteados ficam no device (`moe_sel_w`) quando o router device
  está ativo; o readback de pesos some.
- `host_router`/`host_sel`/`host_weight`/`host_expert` viraram scratch
  persistente (sem malloc por passo).
- A/B EP 2k128 `MOE_DEVICE=1`: `draft_ms` 8,460 (`r9r5-moe`) e 8,508
  (`r9r5-moe-router`) vs 8,421–8,465 antes; `id_mismatch=0`,
  `weight_max=1,5e-08`; goldens `cad717e7e931` intactos.  Neutro a K=1.
- `tests/test_qwen_mtp_session` continua `ok` (fases ple/conv/head-exact/
  share-exact/m2 pass=1, K sweep ok).

## 4. §10 estendida (14 células, EP, AUTO=1, CONFIRM=3)

| célula | gen t/s | E[c] | AUTO | corpo md5 |
|---|---:|---:|---|---|
| coding-128 | 18,98 | 1,938 | keep | `967af8117f87` |
| coding-256 | 18,40 | 1,905 | fallback@118 | `1a0400f46680` |
| instruction-128 | 18,09 | 1,866 | keep | `c3a8e6eb9809` |
| instruction-256 | 16,61 | 1,862 | fallback@31 | `1557de56f504` |
| enso-128 | 15,61 | 1,650 | fallback@22 | `c2674de0927d` |
| enso-256 | 15,73 | 1,650 | fallback@22 | `86afc8da6ab2` |
| es-128 | 15,71 | 1,643 | fallback@16 | `3750c82a2604` |
| 2k-128 | 16,18 | 1,797 | keep | `cad717e7e931` |
| 2k-256 | 15,90 | 1,804 | fallback@53 | `d84a117f4594` |
| 8k-128 | 15,55 | — | gate(prompt) | `74f8374bc8b6` |
| 8k-256 | 15,62 | — | gate(prompt) | `74f8374bc8b6` |
| repeat-128 | 18,74 | 1,908 | keep | `c16030ee528a` |
| repeat-256 | 18,72 | 1,899 | keep | `571acfede8d6` |
| longcoding-128 | 17,25 | 1,838 | keep | `e2d0df472920` |

8/14 batem goldens históricos; os novos ficam registrados no
`analyze_x10.py`.  PT/ES desligam cedo (shortlist/língua); repetição/cópia
é o melhor caso (E[c]≈1,9); o horizonte longo desliga quando o contexto
encarece (coding-256 @118, instruction-256 @31).

## 5. P5/R3 — histograma m_e e A/B do routed MoE

`DS4_QWEN_MTP_EXPERT_HIST=1` single-node (o caminho EP não passa pelo ponto
instrumentado; 0 registros nos runs EP), 2k N=128: 1056 grupos,
`mean_distinct=16,894` (uniforme 19,805), **m=1 14560, m=2 3280, m≥3 0**,
880 grupos (83,3 %) com overlap, `max_m=2`.  Mantém a justificativa do
P4.3b.

A/B EP 2k128 com `DS4_QWEN_GPU_PROFILE=1` (primeira tabela, 48 layers):

| rota | `batch_moe` | down | gate/up | verify ms | ciclo ms | gen t/s |
|---|---:|---:|---:|---:|---:|---:|
| F2 v2 grouped (default) | 592,0 (55,6 %) | 186,3 (17,5 %) | 166,6 (15,7 %) | 98,55 | 110,88 | 16,06 |
| `ROWLISTS=0` (selected rows4) | 913,0 (66,1 %) | 389,9 (28,2 %) | 270,9 (19,6 %) | 97,00 | 109,39 | 16,29 |
| `IQ3_ROWS4=0` (pair IQ3) | 618,6 (56,8 %) | 186,2 (17,1 %) | 201,0 (18,5 %) | 99,22 | 111,58 | 15,97 |

Corpos `cad717e7e931` nas três rotas.  **Achado:** o F2 grouped já corta
~35 % do GPU do `batch_moe` e ~52 % do down vs selected-rows4, mas o ciclo
integral é o mesmo (110,9 vs 109,4 ms, geração no ruído) — no EP o MoE não
está no caminho crítico (espera exposta do R2 domina).  A hipótese de
3–6 ms/ciclo do down pair não se confirma; **não há kernel novo a fazer**.
O pair IQ3 é levemente pior que o rows4 default (201 vs 167).

## 6. R4 — PLE: breakdown e prefetch do `first_token`

Instrumentação nova (`DS4_QWEN_PLE_IO_PROFILE` agora imprime
`hash_ms`/`read_ms`): na banda de decode (32 rows) o custo é **latência de
armazenamento** — hash 0,001 ms, write 0,001 ms, read 8,4–9,6 ms; fadvise
vs pread é neutro (A/B `=0` mantém ~8,3 ms).

Overlap implementado e **promovido**: prefetch (thread) dos 16 rows do
`first_token` durante o draft, só page cache, com join antes do verify.
`DS4_QWEN_PLE_PREFETCH=0` desliga.  A/B local pareado (2k):

| métrica | sem | com | delta |
|---|---:|---:|---:|
| read_ms decode | 6,65 | ~0,5 | ≈ −6 ms |
| verify_ms | 109,11 | 102,07 | **−6,5 %** |
| total_ms | 119,14 | 111,97 | **−6,0 %** |
| geração | 14,10 t/s | 14,99 t/s | **+6,3 %** |
| stdout | `6f58ba7b5fa9` | `6f58ba7b5fa9` | idêntico |

EP: read 2,9 → 0,9 ms (mean); r2/r3 golden `cad717e7e931` (r1 = outlier de
não-determinismo EP).  Artefatos: `r4ple-*`, `r4pf-*`, `r4pf.log`.

## 7. Incidente do worker

Durante a primeira passagem da célula `x10-2k-256` o worker caiu (classe de
hard-hang documentada).  O worker foi reiniciado pelo operador; o job
travado foi encerrado e a retomada (`/tmp/s10ext2.sh`) completou as 6
células pendentes (2k-256, 8k-128/256, repeat-128/256, longcoding-128) sem
outra falha.  Nenhum artefato das células já concluídas foi perdido.

## 8. Decisões

| item | decisão |
|---|---|
| gate por orçamento | **implementado opt-in** (`MIN_TOKENS`, default 0; calibração EP: coding −87 ms, 2k −101 ms, enso −239 ms no break-even) |
| época por request | **promovida** (comportamento default) |
| R5 device sigmoid/persistentes | **promovido** (neutro, exactness intacta) |
| §10 estendida | **executada**; goldens novos registrados |
| R4 PLE prefetch | **promovido** (default ON, `=0` desliga; A/B local −6 % de ciclo) |
| P5/R3 | **medido e fechado**: F2 grouped default revalidado (ciclo neutro vs rows4); sem kernel novo |
| R8 estendido | **medido e implementado**: `HEAD_EXTRA` (opt-in) une IDs à shortlist; enso compacto+18 IDs = 17,00 t/s vs 16,58 do full, corpo idêntico; união observada = 34 IDs |
| R4b prefetch do draft | **dispensado por medição** (o prefetch do first token já deixa os 32 rows em <1 ms) |
| §8.2 WMMA prime | **fechado como não aplicável**: prime cache-only host-bound (296 ms host vs 12,6 ms GPU; teto WMMA ≤7 ms) |

## 9. Reprodutibilidade

- R9 budget/época: `/tmp/r9budget.sh` → `r9budget-*`; `/tmp/r9local.sh` →
  `r9epoch-enso-coding.*`, `r9local-mtptest.log`.
- R5: `/tmp/r9r5.sh` → `r9r5-moe*`.
- §10: `/tmp/s10ext.sh` + `/tmp/s10ext2.sh` → `s10ext.log`, `x10-*`,
  `analyze_x10.py`.
- P5: `/tmp/r9hist.sh` (EP, sem registros) e `/tmp/r9hist-local.sh` →
  `r9hist-local-2k.log` (`expert-hist ...`); A/B `/tmp/r9p5.sh` →
  `r9p5.log`, células `p5-{default,rows4,iq3pair}-*` com
  `DS4_QWEN_GPU_PROFILE=1`.
- R4: `/tmp/r4ple.sh` (local, profile/IO/read-profile), `/tmp/r4pf-ep.sh`
  e `/tmp/r4pf-ep2.sh` (EP), `/tmp/r4-test.sh` (MTP session test);
  células `r4ple-*`, `r4pf-*`.
- Builds: `/tmp/r9budget-build.log`, `/tmp/r9r5-build.log`.

## 10. Pendências

Nenhum item da lista original permanece aberto: R2, R1, R6, R5, R8, R9,
R4, P5/R3, §8.2, §8.4 e §10 estão fechados (promovidos, medidos ou
fechados por medição).  Follow-ups opcionais:

1. Shortlist por corpus/tarefa: montar a união por workload (a união
   global observada tem 34 IDs) e revalidar o head compacto por fixture
   com goldens.
2. Perfil de produção do prime: se TTFT voltar a pesar, atacar o custo
   host/dispatch (296 ms/prompt 2k) em vez de WMMA.
3. Prefetch PLE do token draft só se um workload mostrar `read_ms`
   residual > 1 ms com o prefetch default.
