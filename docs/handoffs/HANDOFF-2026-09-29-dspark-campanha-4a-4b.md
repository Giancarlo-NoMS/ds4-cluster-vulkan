# HANDOFF — campanha 4A/4B/4C (+U01/U02/U03) do audit pós-etapas0-3

Data: 2026-09-29 (sessão contínua).  Execução do
[AUDIT-2026-09-29-dspark-pos-etapas0-3-coopmat.md](
../audits/AUDIT-2026-09-29-dspark-pos-etapas0-3-coopmat.md).
**Binário final `ds4`=`767ccbafbbccabec`** (líder + worker sincronizados;
vs. `c23f5dff6c984f79` só muda o dump taggeado de 4B, inerte sem
`DS4_DSPARK_AB_DUMP`).  Linhagem: `08c45972a825c036` (4A perfil) →
`089a57e42820507c` (U03) → `c23f5dff6c984f79` (U01/U02) →
`767ccbafbbccabec` (4B dumps).  Microbench de 4C:
`fd7cb23304233851`.  Nada commitado.  Artefatos em
`docs/audits/artifacts/dspark-rework-20260929/` (`parse_ts.py`,
`ab_dump_diff.py`, `ts-phases-*`, `m30-island.txt`, `ab-first-diff.txt`,
`ab-dump/`, logs `tp/`, filas `queue-*`/`state-*`).

## 1. Etapa 4A — evidências (feito)

- **Parser corrigido** (`parse_ts.py`): soma a coluna de **total**, não a
  média.  Reproduz exatamente a tabela do audit no log prof5:
  4377,38 ms no total (antes 727,58 ms), `groups` 836,26 ms (19,10%),
  `toktile` 675,17 (15,42%), `matvec_q8_0` 392,08 (8,96%), MoE pair tile
  390,86 + sum6 379,20 + pair 301,55 (24,5%), `kslice` 290,60 (6,64%),
  `f16_wide` 221,08 (5,05%), `f16_smalln` 209,28 (4,78%),
  `attn_prefill` 54,82 (1,25%).
- **Marcadores de fase sem fechar o CB**: `DS4_TS_STAGE_PUSH/POP`
  (`ds4.c`, usa a pilha de stage do TS) em `dspark_seed`, `dspark_propose`,
  `dspark_verify`, `dspark_replay`.  O histograma `DS4_VK_TS` agora
  identifica fase e rank.
- **Perfil final por fase (c0, GEN=32, leader)** — total 3880 ms:

| fase | ms | % | dispatches |
|---|---:|---:|---:|
| `dspark_verify` | 1433,2 | 36,9% | 45 643 |
| `dspark_replay` | 1339,2 | 34,5% | 58 245 |
| `dspark_seed` | 520,5 | 13,4% | 58 245 |
| `unspecified` (prefill/decodes fora do ciclo) | 401,2 | 10,3% | 52 449 |
| `dspark_propose` | 185,9 | 4,8% | 38 513 |

  Worker: `dspark_verify` 1134,6 ms (o worker não roda propose/replay).
- **Kernels dentro do verify (leader)**: `qwen_q8_0_toktile` 561,9 ms
  (39,2%), MoE pair tile 310,0 + sum6 165,6 (33,2%), `f16_smalln` 192,7
  (13,4%), `rms_norm_f16` 107,6 (7,5%), `attn_prefill` 50,7 (3,5%).
  O worker segue a mesma ordem (toktile 45%, MoE 23%, f16 16%).
- Tabelas completas: `ts-phases-leader.txt`, `ts-phases-worker.txt`.

## 2. Etapa 4B — estado (feito)

- **U01 (cópias ordenadas na GPU)**: novo `metal_graph_state_copy` usa
  `ds4_gpu_tensor_copy_device` (vkCmdCopyBuffer no CB corrente, ordenado
  pelo barrier por dispatch) com fallback host.  Aplicado às capturas de
  prefixo, snapshot, restore e commit parcial.  Resultado medido:
  **direct V/verify 323 → 263 ms** (o capture deixou de custar ~60 ms) e
  **direct 9,83 → 11,20/11,35 t/s**; `direct_partial=9`, `replay=0`,
  trajetória determinística 2/2 (42c92842).  Safe V/verify 258 ms.
- **Dumps taggeados batch/seq** (`DS4_DSPARK_AB_DUMP=1`): o verify grava
  `<name>-<il>_pos<P>_batch_n<N>` e o replay `..._seq_n<M>`, sem colisão
  (antes o dump batched em pos=P era sobrescrito pela linha 0 do replay).
  Ferramenta `ab_dump_diff.py` pareia a linha r do batch (pos=P) com o
  decode sequencial em pos=P+r.
- **Primeira diferença localizada** (`ab-first-diff.txt`, 3 blocos:
  pos=10 B=2 parcial, pos=14/20 B=5 full-match):

| camada | attn_norm | q_lora_norm | hc_attn_post | ffn_norm | hc_ffn_post |
|---:|---:|---:|---:|---:|---:|
| 0 | **0** | **0** | 1,7e-05 | 3,7e-05 | 5,4e-05 |
| 1 | 4,3e-06 | 3,2e-06 | 5,2e-05 | 1,6e-04 | 4,8e-05 |
| 5 | 1,9e-04 | 1,2e-04 | 1,8e-03 | 2,7e-03 | 1,8e-03 |
| 10 | 5,8e-03 | 5,1e-04 | 3,3e-03 | 6,3e-03 | 3,4e-03 |
| 20 | 2,5e-02 | 1,7e-03 | 4,3e-02 | 1,5e-02 | 5,4e-02 |
| 30 | 7,0e-02 | 2,6e-03 | 3,2e-01 | 8,6e-02 | 3,3e-01 |
| 42 | 2,0e-02 | 6,8e-03 | 1,2e+00 | 1,4e-01 | 1,5e+00 |

  **A primeira diferença é a saída da atenção no layer 0**
  (`hc_attn_post`, ~1e-5); as entradas da atenção (`attn_norm`,
  `q_lora`, `q_lora_norm`) são **bit-idênticas** no layer 0.  A partir do
  layer 1 a entrada já carrega a diferença (~4e-6) e ela cresce ~exponencial
  com a profundidade até ~0,8–1,5 no hidden do layer 42 — consistente com
  o `maxdiff` 0,36–0,44 dos logits no A/B.
  Ressalva: os dumps intermediários de MoE/shared (`ffn_moe_gate_clamped`,
  `weighted_swiglu`, `ffn_shexp`) aparecem com diferenças grandes (até ~40)
  que **não são comparáveis linha a linha** (ordem de slots do router /
  estágio); como `ffn_out = shared + routed` e `ffn_out` concorda em ~1e-4
  no layer 0, a localização usa os tensores de fronteira de camada
  (detalhe em `ab-first-diff.txt`).
- **Diagnóstico**: é **ordem de redução** — a atenção batched (prefill
  common/tiled no verify) vs o flash M=1 (split+reduce no decode).  Não há
  salto estrutural, máscara, posição, cache stale ou ownership errado.
  Consequência: o commit direct **não é bit-equivalente ao decode por
  construção**; o safe replay segue como oráculo e promover o direct exige
  aceitar essa divergência documentada (ou rodar a atenção por linha no
  verify, que é um trabalho de kernel à parte).
- **A/B batch×decode** (`DS4_DSPARK_VERIFY_AB=1`, c0 safe, 2 runs):
  blocos full-match com `argmax=MATCH` (batch == seq), `maxdiff` 0,36–0,44,
  `l2` 21–30; nenhuma linha `A/B MID`.  `DS4_DSPARK_VERIFY_TOPS_CHECK=1`:
  **26/26 rows GPU == CPU**.
- **Custo do support sem especulação**: `dspark-strict` 13,26 t/s vs base
  13,69 t/s — dentro da dispersão run-a-run da base (13,24–13,84);
  overhead de captura de hidden não isolado.

## 3. Etapa 4C — SIMD/coopmat (medido; coopmat rejeitado)

- **Varredura RR do SIMD pequeno** (direct, c0, B=5, 14 verifies/braço):

| RR | V/verify | t/s |
|---:|---:|---:|
| 2 | 266,6 ms | 11,01 |
| 3 (default) | **262,0 ms** | **11,19** |
| 4 | 266,7 ms | 11,09 |
| 5 | 265,8 ms | 11,15 |
| 8 | 270,1 ms | 10,98 |

  Platô de ±1,5% → o toktile small-n **não** é limitado por tráfego de
  ativações/registradores; é latency/occupancy-bound.  U02 encerrado como
  resultado negativo.
- **Ilha coopmat M30** (`tests/test_vk_microbench.c`, shader novo
  `vk_matvec_q8_0_coopmat_tile.comp`: dequant Q8 por tile de 128 K em LDS
  + WMMA 16×16×16 com acumulador f32, x f16 padded a 16 linhas) contra o
  SIMD small-n de produção nas matrizes reais, B=2..6:

| shape | speedup (simd/cm) | rel cm | rel simd |
|---|---:|---:|---:|
| q_a 4096→1024 | 0,63–0,83× | 9e-04–2e-03 | 4e-07–7e-07 |
| q_b 1024→32768 | 0,70–0,79× | 1,7e-03–2e-03 | 2,5e-06 |
| kv 4096→512 | 0,54–0,67× | 1,8e-03–7,1e-03 | 5e-07–7,7e-06 |
| out_b 8192→4096 | 0,70–0,78× | 5,2e-03 | 1,6e-06–3,8e-06 |
| out_a ×8 strided | 0,57–0,69× | 2,6e-04–1,5e-03 | 5e-07–1,8e-06 |
| head shard 4096→64640 | 0,62–0,71× | 3e-04–5,6e-03 | 4e-07–4,6e-06 |

  **O coopmat perde em todos os casos** (1,2–1,85× mais lento que o SIMD),
  incluindo o strided e o head shard.  A precisão f16 é a esperada
  (~1e-3), mas não compensa.  Causas: N útil de B/16 (12,5–37,5% do
  fragmento), barreiras por K-tile serializando dequant e WMMA, e grid
  pequeno (64 WGs no q_a).  **A condição do audit para 4D ("custo integral
  menor que small-n") não é atendida**; o SIMD small-n segue como
  referência e o caminho de prefill coopmat continua fora de B<16.
- Artefato: `m30-island.txt`.  O resto do verify está no mesmo regime:
  dense Q8 39%, MoE 33%, f16 13% — sem kernel matricial novo, o piso do
  verify continua ~262 ms.

## 3b. Etapa 4D — não iniciada

Sem kernel vencedor na ilha, a integração opt-in não se aplica.  O que
resta para o break-even do direct (V ≤ ~187 ms/verify) é aceitação
(+29%) e/ou seed fusion, não coopmat.

## 4. Etapa 4E — scheduler (U03 feito) e drafter/seed

- **U03**: o reset do backoff deixou de ser "aceitou draft"; agora usa o
  **lucro medido da janela** (`saved − extra`) com margem
  (`DS4_DSPARK_SCHEDULER_PROFIT_MARGIN_MILLI`, default 50 ms) e histerese.
  O bypass é imediato (1 janela) no safe, onde `saved==0` é estrutural, e
  exige 3 janelas no direct.  A mensagem de bypass reporta os valores
  medidos (não assume replay-safe).
- **Escala do `saved` (U03)**: o crédito por draft aceito passou a usar o
  **menor target eval observado no run** (`dspark_target_eval_min_ms`), não
  o último (que absorve a cauda do proposer/verify e inflava o crédito).
- Validação: safe com bypass default 11,15 t/s (era 6,8–7,0 sem bypass;
  51 ciclos, 12 aceitos, trajetória **idêntica à base** 8c4ab5e4); direct
  com guard 10,97/11,29 t/s e `autobypass=1` (3 janelas); direct sem guard
  11,18 t/s.  O guard não prejudica o início do direct e converge quando o
  saldo é negativo.
- **U04/U05 pendentes** (alinhamento do drafter, confiança, seed fusion);
  a fase `dspark_propose` caiu para 4,8% do run, então o foco segue no
  verify (dense Q8 + MoE) e na captura/commit.

## 5. Números de decisão

Curva V(B) final (safe, c0, FORCE_B; média por chamada de verify) com o
histograma real de B oferecido, conforme a ressalva 2.2 do audit:

| FORCE_B | chamadas verify | V/chamada | draft_len_hist |
|---:|---:|---:|---|
| 1 | 20 | 142,4 ms | 1:29 |
| 2 | 17 | 195,2 ms | 2:26 |
| 3 | 15 | 224,8 ms | 3:22 |
| 4 | 12 | 250,8 ms | 3:1, 4:20 |
| 5 | 13 | 265,8 ms | 3:1, 4:1, 5:18 |

Os braços 1–3 tiveram B constante; 4/5 têm um bloco menor cada.  FORCE_B
é limite superior (encurta a oferta do proposer), não construção de lote.

- Base (Pong, ctx 2048, TP 65/35): **13,69–13,84 t/s**.
- Safe com bypass: 11,15 t/s em 64 tokens (−19% no run curto; −3,8% em
  1024 tokens, trajetória idêntica).
- Direct (A03 PREFIX, U01): **11,20–11,35 t/s**, V/verify 263 ms,
  `net_saved` −150 ms do empate (no trace direct de 64 tokens).
  Break-even do contrato direct: V ≤ ~187 ms/verify (ou +29% de
  aceitação) — o verify está a ~40% disso.
- O verify é 37% do run; o replay 34%; o seed 13%.  Sem eliminar replay
  (direct) ou baratear dense+MoE, não há aceleração global.

## 6. Ferramentas, envs e reprodução

**Perfil por fase (4A)**
- `python3 parse_ts.py LOG [--by-stage] [--top N] [--tsv OUT]`: soma a
  coluna de total do `DS4_VK_TS` (a análise antiga somava médias).
- O tag de fase vem de `DS4_TS_STAGE_PUSH/POP` em `ds4.c`
  (`dspark_seed/propose/verify/replay`); inerte sem `DS4_VK_TS`.
- Comando: par c0 com `DS4_VK_TS=1 DS4_VK_TS_SHAPE=1` (leader e worker)
  e `DS4_DSPARK_SCHEDULER_BREAK_EVEN_WINDOW=0` para manter o verify
  ativo.  Filas: `queue-4a-4b.queue`/`state-4a-4b` (perfil),
  `queue-vb-pair.queue`/`state-vb-pair` (curva V(B)).

**Dumps taggeados (4B)**
- `DS4_DSPARK_AB_DUMP=1` + `DS4_METAL_GRAPH_DUMP_PREFIX/NAME/POS` no
  leader: o verify grava `..._batch_n<N>` e o replay `..._seq_n<M>`.
- `python3 ab_dump_diff.py DIR [--tol 1e-6]`: pareia linha r do batch
  (pos=P) com o seq em pos=P+r; imprime a tabela por tensor e a primeira
  divergência acima da tolerância.
- Fila: `queue-abdump.queue`/`state-abdump` (blocos em pos 10–24).
  Os 11 610 dumps brutos (629 MB) foram podados para 270 arquivos/19 MB
  (layer 0 + tabela completa em `ab-first-diff.txt`).

**Ilha coopmat (4C)**
- `make tests/test_vk_microbench`; rodar
  `DS4_MB_M30_ONLY=1 ./tests/test_vk_microbench` (opcional
  `DS4_MB_M30_SHAPES=N` limita às N primeiras shapes; 4 = sem strided/head).
- Shader `vulkan/shaders/vk_matvec_q8_0_coopmat_tile.comp`; arm M30 em
  `tests/test_vk_microbench.c`.  Resultado em `m30-island.txt`.
- Bug do harness (corrigido): o buffer de pesos era `out*row_bytes` mas o
  loop dispatcha `ng` grupos → GPUVM fault no shape strided; fix é
  `ng*out*row_bytes`.  Sem impacto em produção (`ds4` não usa o shader).

**Scheduler (4E-U03)**
- `DS4_DSPARK_SCHEDULER_PROFIT_MARGIN_MILLI` (default 50),
  `DS4_DSPARK_SCHED_DEBUG=1`, `DS4_DSPARK_SPEC_LOG=1`.
- Filas: `queue-u03.queue`/`state-u03` e `queue-u03b.queue`/`state-u03b`.

**Validação do binário final** (smoke pós-4B, `queue-4b-smoke.queue`):
`test-tp-verify-protocol` ALL OK; safe c0 7,05 t/s / V 259,7 ms (traj
`8c4ab5e4`, idêntica à base) e direct c0 11,08 t/s / V 263,1 ms
(`direct_partial=9`, `replay=0`, traj `42c92842`), sem regressão vs
`c23f5dff6c984f79`.

## 7. Próximos passos concretos

1. **4C**: ilha coopmat **feita e rejeitada** (1,2–1,85× mais lenta que o
   SIMD small-n em B=2..6, inclusive strided/head).  Não promover.
2. **4B**: primeira diferença **localizada** (layer 0, saída da atenção,
   ordem de redução).  Decidir se o direct pode ser promovido com
   tolerância documentada ou se o verify passa a usar a atenção por linha;
   o safe replay permanece o oráculo.
3. **4E**: U04 (taps/posição/confiança) e U05 (seed+drafts, 5 slots) — o
   caminho que resta para fechar o break-even do direct (V ≤ ~187 ms ou
   +29% de aceitação).
4. **U06**: medir a multiplicidade real de experts por rank antes de
   qualquer tile novo no MoE.
5. Revalidar a suíte completa `test_vulkan_parity` em contexto fresco
   (o GPUVM fault segue sem causa isolada).
