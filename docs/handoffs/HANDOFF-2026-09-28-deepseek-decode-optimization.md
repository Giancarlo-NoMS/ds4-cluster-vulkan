# HANDOFF — execução do plano de decode M=1 (AUDIT-2026-09-28-deepseek-decode-optimization)

Data de início: 2026-09-28 (fim do dia), sessão contínua.
Plano: [AUDIT-2026-09-28-deepseek-decode-optimization.md](../audits/AUDIT-2026-09-28-deepseek-decode-optimization.md).
Artefatos: `docs/audits/artifacts/deepseek-decode-opt-20260928/`.

Ordem pedida pelo usuário: **RMSNorm → HC/F16 → o resto** (dense Q8, gates TP,
atenção/indexer, MoE Q8_K/Q4). Baseline a bater: decode TP-EP 65/35
10,6–10,8 tok/s (líder ~77,3 ms/token de kernels; single-node 117,8 ms/token).

Estado inicial do binário (WIP pós-P0-1/P0-2, nada commitado):

| arquivo | sha256(16) |
|---|---|
| `ds4` | `f9f55f10917d9072` |
| `ds4.c` | `fa8f0689466ffcf0` |
| `ds4_tp.c` | `8809e8b75a32521f` |
| `ds4_vulkan.c` | `9e52b3cf0f485a32` |

Perfil de decode do líder (TS do run `aud-tp-f1024-decode32`, binário
`c3ec602a`, por token):

```
vk_rms_norm_spv                131 x  96.52 us   12.64 ms
matvec_q8_0                    130 x  90.55 us   11.77 ms
vk_matvec_f16_spv              254 x  42.64 us   10.83 ms
vk_moe_pair_swiglu_ot3_spv      43 x 237.43 us   10.21 ms
vk_matvec_q8_0_kslice_spv       86 x 104.03 us    8.95 ms
vk_matvec_q8_0_groups_spv       43 x 157.15 us    6.76 ms
vk_moe_sum6_spv                 43 x 134.73 us    5.79 ms
vk_flash_attn_split_spv         43 x 114.94 us    4.94 ms
vk_shared_gate_up_swiglu_spv    43 x  79.55 us    3.42 ms
vk_flash_attn_reduce_spv        43 x  19.52 us    0.84 ms
```

Os 131 `vk_rms_norm_spv` = 3/layer (attn_norm 4096, q_rank_norm 1024,
ffn_norm 4096) + 2 do head. Todos com `rows=1` → uma única wave de 32 lanes
por dispatch. 96,5 us médios por dispatch é a mediana agregada pelo TS; o
M18 abaixo mede a latência isolada real para separar kernel de overhead de
submissão/gap.

## Campanha 1 — RMSNorm M=1 (FEITA; qualificação single-node e par)

### 1.5 A/B no par TP-EP 65/35 (arm `tp-q8k-all`, F1024 ctx 2048 gen 32,
binário `7b737acbb0be9290` nos dois ranks)

| braço | prefill t/s | generation t/s |
|---|---:|---:|
| OFF (RMS+F16 wide off) | 73,94 / 73,14 | 11,08 / 11,09 |
| ON (ambos wide) | 73,01 / 73,40 | **13,34 / 13,26** |

**+20,1% no decode do par** (90,3 → 75,0 ms/token, −15,3 ms/token).  O
ganho é maior que no single (+14% combinado) porque o líder é o caminho
crítico e o RMSNorm/HC são replicados nos dois ranks: os ~15 ms/token
retirados do líder aparecem direto no wall.  Prefill neutro.

Trajetória (dump-logprobs, 16 tokens): OFF `'ass unto, e pensar più seri
amente a quel che val esse la pena`; ON `' opera e pensar più seri amente a
quello che val ea la pena` → **11/16**, 1ª divergência no step 0 (frontier:
OFF `'ass` 32,46 × `'` 32,11 margem 0,35; ON `'` 32,41 × `'ass` 31,86) e
reconvergência em `e pensar più seri amente`.  ON determinístico 2/2
byte-idêntico; piso same-arm OFF×OFF em medição (`queue-tp-floor`) porque o
par tem atratores múltiplos pré-existentes (RESUME 2026-09-28).

Frontier single-node: argmax idêntico, top32 30/32, rms 0,56 (classe
aceita do P0-2: 28–32/32, rms 0,34–0,64).  f16 wide: top20 drift max
0,66/média 0,079 e trajetória **16/16** idêntica ao braço narrow.

## Campanha 1b — matvec f16/HC wide M=1 (FEITA)

### 1.1 M18: microbench isolado das geometrias (medido)

`tests/test_vk_microbench.c` M18 (`DS4_MB_M18_ONLY=1`).  Cadeia = 131
`vk_dispatch` com barreira num CB, dividido por 131 = custo GPU amortizado
por dispatch (o isolado inclui submit+wait ~30–45 us).

| shape | narrow (32 lanes) | wide (256 lanes) | ganho |
|---|---:|---:|---:|
| n=4096 rows=1 | 61,1 us | 8,7 us | 7,0× |
| n=1024 rows=1 | 15,6 us | 3,1 us | 5,1× |
| n=512 rows=1 | 8,7 us | 2,2 us | 3,9× |
| n=16384 rows=1 | 248 us | 32 us | 7,8× |
| n=4096 rows=1024 | 573 us | 353 us | 1,6× |
| n=4096 rows=2048 | 1145 us | 694 us | 1,6× |
| n=1024 rows=1024 | 134 us | 83,8 us | 1,6× |
| n=256 rows=1 | 13,7 us | 5,0 us | 2,7× |
| n=128 rows=1 | 8,6 us | 5,0 us | 1,7× |
| n=128 rows=1024 | 15,1 us | 19,9 us | 0,76× (narrow fica) |

Mecanismo: a narrow tem `n/32` iterações **dependentes** por lane (load →
FMA → load); n=4096 = 128 iterações seriais ≈ 56 us.  A wide faz `n/256`
(16) e reduz com 2 estágios + 2 barreiras.  `maxrel` narrow×wide:
0 (n=4096/1024), ≤3,4e-07 (n=512/16384/rows>1).

### 1.2 Produção

`rms_norm_common` escolhe `vk_rms_norm_wide` quando `n >= 256` e a família
é DeepSeek V4 (`ds4_gpu_set_wide_rms_norm`, chamado em
`metal_graph_alloc_raw_cap`); o caminho HC 2560 do Qwen mantém a seleção
própria.  Kill switch `DS4_VK_RMS_WIDE=0`.

### 1.3 A/B single-node (ABBA, arm `single-q8k-prod`, F1024 ctx 2048 gen 32)

| braço | prefill t/s | generation t/s |
|---|---:|---:|
| narrow (OFF) | 52,60 / 52,73 | 8,54 / 8,62 |
| wide (ON) | 52,79 / 52,45 | **9,47 / 9,49** |

Decode **+10,6%**; prefill neutro (52,7 vs 52,6).  TS por token (single):

| kernel | OFF ms | ON ms |
|---|---:|---:|
| matvec_q8_0 (dense) | 38,42 | 37,85 |
| moe pair | 14,00 | 14,32 |
| q8 groups (output_a) | 13,80 | 13,41 |
| **rms_norm** | **12,62** | **1,67** |
| matvec f16 (HC) | 10,76 | 10,64 |
| flash_attn_split | 8,86 | 9,03 |
| moe sum6 | 8,03 | 8,09 |
| shared gate/up | 6,97 | 6,79 |
| **soma TS** | **116,7** | **105,0** |

### 1.4 Qualificação numérica

- `DS4_VK_ALLOW_FULL_PARITY=1 tests/test_vulkan_parity` → **2321 checks, 0
  falhas** (o teste `test_rms_norm` ganhou um braço wide explícito).
- Frontier F1024 (dump JSON, gen 16): argmax idêntico (83101 `'ass`),
  top32 30/32, rms 0,56, max_abs 2,97 — classe aceita do P0-2
  (top32 28–32/32, rms 0,34–0,64).
- Determinismo: `w1-traj16` × `w1-traj16-r2` **byte-idênticos**.
- Trajetória via `--dump-logprobs` (em andamento na fila `queue-f16-wide`).

Artefatos: `docs/audits/artifacts/deepseek-decode-opt-20260928/`
(`queue-rms-wide.queue`, `state-wide/`, `ts_summary.py`).
Binário com a campanha: `ds4`=`7b737acbb0be9290` (inclui a campanha 1b).

## Campanha 1b — matvec f16/HC wide M=1 (em andamento)

M19 mede a mesma patologia na `vk_matvec_f16` (1 wave/linha, in/128
iterações seriais).  Cadeia de 131 dispatches:

| shape | narrow | wide (256 lanes) | ganho |
|---|---:|---:|---:|
| 16384→24 (HC attn/ffn) | 33,1 us | 12,3 us | 2,7× |
| 16384→4 (output head) | 29,7 us | 5,1 us | 5,8× |
| 4096→256 (router) | 38,9 us | 24,9 us | 1,6× |
| 4096→64 | 15,0 us | 7,9 us | 1,9× |
| 1024→512 | 19,9 us | 12,7 us | 1,6× |

Kernel `vk_matvec_f16_wide.comp` (256 lanes/linha, 1024 K/iteração, redução
em 2 estágios+LDS), selecionado em `ds4_gpu_matmul_f16_tensor` para
`n_tok==1` + família DeepSeek (`ds4_gpu_set_wide_f16_mv`), kill
`DS4_VK_F16_WIDE=0`.  A/B e trajetória na fila `queue-f16-wide`.


### 1.6 A/B single-node do f16 wide (arm `single-q8k-prod`)

| braço | prefill t/s | generation t/s |
|---|---:|---:|
| OFF | 52,41 / 52,58 | 9,50 / 9,50 |
| ON | 52,52 / 52,41 | **9,78 / 9,85** |

**+3,3%** no decode single-node.  TS: `vk_matvec_f16_spv` 10,64 ms →\n`vk_matvec_f16_wide_spv` 6,79 ms (1024×1 = 2,99 ms e 512×1 = 1,43 ms são\nbandwidth-bound a ~118 GB/s; 24×1 HC 0,77 ms; 256×1 router 1,57 ms).\nEOF
A=docs/audits/artifacts/deepseek-decode-opt-20260928; scripts/vk-queue.sh --status --state "$A/state-tpfloor" "$A/queue-tp-floor.queue" 2>&1 | tail -3

## Campanha 2 — dense Q8 M=1 (medido: no roofline; RR em teste)

### 2.1 M20: shapes reais com regiões de peso rotativas (anti-cache)

Roofline medida: **M5 stream READ 1 GiB = 109,2 GB/s** (o M20 original
repetia a mesma região de 8,9 MB e media L3: refeito com 4 regiões
rotativas, cada dispatch lê uma região diferente).

| shape (in→out) | bytes | produção m0 | GB/s | m1 (uvec4) |
|---|---:|---:|---:|---:|
| 4096→1024 (q_a) | 4,46 MB | 44,5 us | 100,2 | 86,9 GB/s |
| 4096→512 (kv) | 2,23 MB | 25,4 us | 87,6 | 71,8 GB/s |
| 1024→32768 (q_b) | 35,65 MB | 319,4 us | 111,6 | 99,7 GB/s |
| 512→4096 | 2,23 MB | 45,0 us | 49,5 | 53,0 GB/s |
| 2048→4096 (shared down) | 8,91 MB | 96,9 us | 92,0 | 91,5 GB/s |
| 4096→129280 (head) | 562,6 MB | 5 009 us | 112,3 | 107,6 GB/s |

`DS4_VK_Q8_LOAD_MODE=1` (janelas uvec4) é **sempre mais lento** que o modo
0 escalar — não promover.  Bytes dense Q8 do single-node ≈ 4,30 GB/token
(q_a 192 + kv 96 + q_b 1533 + out_b 766 + shared down 383 + output_a 766 +
head 562 MB); medido 51,9 ms nos buckets → **83 GB/s efetivos, ~76% da
roofline**.  Os dois que ficam abaixo: `groups` (output_a, 319 us/call =
56 GB/s) e o bucket 4096×1.

### 2.2 Variantes RR (RR linhas por wave, bit-exatas por linha) — REJEITADAS

`vk_matvec_q8_0_groups_rr.comp` e `vk_matvec_q8_0_kslice_rr.comp` (RR por
constante de especialização; mesma árvore por linha = bit-exato).  M22 com
regiões rotativas:

| kernel | RR=1 (produção) | RR=2 | RR=4 | RR=8 |
|---|---:|---:|---:|---:|
| groups GD=4096 rank=512 | 166,8 us / 106,9 GB/s | 164,6 / 108,3 | 206,1 / 86,5 | 237,0 / 75,2 |
| kslice k_cnt=1024 out=4096 | 48,4 us / 184 GB/s | 45,3 / 196,6 | 52,9 / 168,5 | 88,1 / 101,2 |

O ganho é nulo (RR=2) e as geometrias maiores pioram por pressão de
VGPR/occupancy.  Os kernels de produção já estão **na roofline** em
isolamento; os 319 us/call vistos no perfil in-situ do `groups` são
contexto (DRAM saturada pelos kernels vizinhos), não geometria.

### 2.3 Conclusão da campanha 2

Com `rank=1024` (out_a: 8 grupos × 1024 linhas × 4352 B) e `out_b`
(8192→4096), os bytes dense Q8 do single-node são ≈ **5,8 GB/token** e os
buckets medidos somam 51,9 ms → **112 GB/s efetivos**, acima da roofline
medida (109,2 GB/s).  Não há teto removível no dense Q8 M=1: o kernel lê
exatamente os bytes de peso e o modelo já está limitado por DRAM.  O teto
de 4–6 ms estimado pela auditoria não se confirma por medição.  Único
achado: `DS4_VK_Q8_LOAD_MODE=1` é sempre mais lento (não promover) e a
atribuição in-situ de um kernel pode exceder o tempo isolado em ~2× quando
a DRAM está saturada pelo token inteiro.

### 2.4 F4096 c1024 no par (contexto longo)

| braço | prefill t/s | generation t/s |
|---|---:|---:|
| OFF | 72,19 | 10,30 |
| ON | 72,33 | **12,24** |

**+18,8%** no decode de contexto longo (F4096 c1024), prefill neutro.  O
ganho das campanhas 1/1b não depende do regime de contexto.

## Campanha 5 — MoE M=1 (medida: Q8_K com tiles T=8 NÃO é viável em M=1)

O caminho Q8_K dos experts exige `n_tokens >= 2` e usa tiles TILE_M=8
(pair) e TILE_M=4 (down).  Em M=1 cada tile tem 1 entrada válida: o kernel
decodifica o peso uma vez mas executa o dot das 8 lanes do tile (7/8
desperdiçado).  O M14 com `DS4_MB_NT=1` **despeja núcleo** antes de medir o
par (o caminho de tile não é seguro com 1 token); com NT=2/8 valida e mede.
Portanto: habilitar Q8_K em M=1 com os kernels atuais não é viável (crash +
trabalho 8×); um kernel dedicado M=1 (Q8_K sem tile, dp4a, uma wave por
(experto, linha)) fica como item para a migração Q4_K, quando o decoder Q4_K
for escrito — como o próprio audit recomenda.

Estado do bucket MoE no single-node: pair 14,4 ms + sum6 8,1 ms = 22,5 ms
para ~1,68 GB de pesos (IQ2_XXS gate/up + Q2_K down, 6 experts × 43
layers) → **75 GB/s**, ~31% abaixo da roofline de 109 GB/s.  O teto local
realista é ~7 ms/token (single), mas exige kernel novo; a variante de tile
existente não entrega.  **(Superado em 2026-09-29: o kernel M=1 dedicado
foi escrito e medido — bit-exato porém neutro; o teto real do padrão de
acesso é 92 GB/s, não 109.  Ver §5.5.)**

## Campanha 3 — bolhas entre gates TP (medida; decomposição fina pendente)

Com as campanhas 1/1b o líder ficou ~15 ms/token mais rápido, então a
fração de bolha no wall cresceu.  Run `tp-gates` (par 65/35, F1024, 32
tokens, `DS4_TP_PROFILE=1` + `DS4_QWEN_GATE_AUDIT=1` +
`DS4_QWEN_GATE_GPU_TS=1`):

| rank | gates row (decode) | soma | média | ms/token |
|---|---:|---:|---:|---:|
| líder | 2666 | 93,7 ms | 35 us | **3,02** |
| worker | 2666 | 311,9 ms | 117 us | **10,06** (espera) |

Wall 77,4 ms/token (12,92 t/s); kernels do líder ≈ 62 ms + gates 3 ms +
service idle ~5 ms ⇒ ~7 ms/token de bolha residual dentro dos CBs (era
10,9 ms com 91 ms de wall na auditoria).  **A instrumentação de fases
T0..T20 do gate existe mas só está ligada nos caminhos Qwen**
(`ds4_gpu_tp_audit_begin` é chamado em ds4.c 63k–69k); o caminho DeepSeek
não a chama.  Ligar os hooks nos dois sítios de gate do DeepSeek
(`ds4_gpu_tp_gate_encode` em 26706/28205) é o próximo passo para separar
GPU-produtor × exposto × merge; sem essa decomposição não há como testar
reorganização de CBs com segurança (o audit já registrava o risco alto de
deadlock/stale merge nessa mudança).

## Campanha 4 — atenção M=1 (medida; sem mudança)

Buckets do decode single-node (TS shape, ctx 1024): `flash_attn_split`
9,3 ms (43 chamadas: 21 × 360 us para 64×13 e 43 × 68 us para 64×5) +
`flash_attn_reduce` 1,7 ms.  No par, a atenção é row-split e cai para
~5,8 ms no líder.  A shape é 64 heads × (128 raw + ~256 comp) com 1
query; o kernel é latency-bound e o caminho coopmat (WMMA) exige n_q≥16,
não se aplica a M=1.  Sem kernel novo (flash-attention M=1 com outra
geometria) não há ganho seguro; a seleção/top-k e o threshold são
semanticamente sensíveis (o audit pede corpus antes de tocar).  Fica
medido e documentado como o próximo alvo de kernel dedicado.

## Resumo do dia (binário `7b737acbb0be9290`, líder+worker sincronizados)

| cenário | antes | depois | ganho |
|---|---:|---:|---:|
| TP par 65/35 F1024 decode | 11,08 t/s | **13,34 t/s** | **+20,4%** |
| TP par 65/35 F4096 c1024 decode | 10,30 t/s | **12,24 t/s** | **+18,8%** |
| single F1024 decode | 8,54 t/s | 9,85 t/s | +15,3% (RMS 10,6 + f16 3,3) |
| single/par prefill | — | — | neutro |

Causa: `vk_rms_norm_wide` (256 lanes/row, −10,9 ms/token de kernels no
líder) + `vk_matvec_f16_wide` (HC/router, −3,9 ms/token).  Ambos default
ON só na família DeepSeek V4, com kill switches `DS4_VK_RMS_WIDE=0` e
`DS4_VK_F16_WIDE=0`.  Gates: parity **2324/0**, determinismo 2/2, frontier
na classe aceita (top32 30/32, rms 0,56; f16 top20 drift 0,66 máx),
trajetória single 12/16 e par 11/16 com 1ª divergência em knife-edge
(0,35) e reconvergência; piso same-arm OFF×OFF = 16/16 determinístico.

Campanhas 2 (dense Q8) e 5 (MoE Q8_K M=1) foram **medidas e fechadas sem
mudança de produção**: o dense Q8 já roda a 112 GB/s (> roofline de
109 GB/s) e o caminho Q8_K de tiles não é seguro em M=1 (core dump no M14
NT=1) além de desperdiçar 7/8 das lanes.  Campanhas 3 e 4 ficam com a
medição registrada e um passo único cada (hooks de fase do gate no
DeepSeek; kernel flash-attention M=1 dedicado).

### Corpus de qualificação numérica (par TP, 3 prompts, 16 tokens)

| prompt | OFF×ON | 1ª div. | margem no step da div. |
|---|---:|---:|---:|
| corA (4210 tok) | 8/16 | 8 | 0,51 |
| corB (4211 tok) | 15/16 | 15 | 0,26 |
| corC (2810 tok) | 3/16 | 3 | **0,01** (empate exato) |

Piso same-arm no caso pior (corC): **OFF r1×r2 = 13/16** (1ª div. 8) e
**ON r1×r2 = 3/16** — o prompt é flaky nos dois braços (o RESUME já
registrava isso para o corC na campanha P0-2), então a divergência OFF×ON
não é atribuível de forma limpa.  No F1024 (mesmo prompt das medições de
t/s) o piso same-arm é determinístico (OFF×OFF 16/16, ON×ON 16/16) e a
divergência OFF×ON é no step 0 com margem 0,35 e reconvergência.  Classe
numérica = a aceita do P0-2/Q8K (flips em knife-edge); nenhum logit
absurdo, nenhum NaN, determinismo 2/2 nos prompts não-flaky.

## Campanha 3 — bolhas/submission entre gates TP (DECOMPOSTA; sem ganho removível)

### 3.1 Instrumentação ligada ao decode DeepSeek (inerte por default)

- `ds4.c`: helper `metal_graph_tp_decode_row_gate()` envolvendo os dois
  `ds4_gpu_tp_gate_encode` do decode (ATTN em ~26725, FFN em ~28224):
  `ds4_gpu_tp_audit_begin` → encode → `ds4_gpu_tp_audit_arm_merge_begin` →
  `ds4_gpu_tp_audit_finish`.  Tudo dentro de
  `#if defined(DS4_VULKAN_BUILD) && !defined(DS4_NO_GPU)`; sem
  `DS4_QWEN_GATE_AUDIT`/`DS4_QWEN_GATE_GPU_TS` as funções retornam no
  primeiro teste de env (custo ~4 chamadas/gate).
- `ds4_vulkan.c`/`vk_pipeline.c`: no decode o **merge não tem dispatch
  próprio** — ele divide o command buffer com o produtor do gate seguinte.
  Por isso o `MERGE_BEGIN` é armado (`ds4_gpu_tp_audit_arm_merge_begin`) e
  gravado no primeiro CB do consumidor (`ds4_vk_begin_cb` →
  `ds4_vk_gate_ts_mark_merge_begin_if_armed`).  O leitor
  `ds4_vk_gate_ts_read_ex` passou a exigir só `PRODUCER_END`+`MERGE_BEGIN`
  (o `MERGE_END` explícito não existe nesse caminho; o Qwen continua com os
  quatro pontos).
- **Baixa perturbação**: `DS4_QWEN_GATE_AUDIT_QUIET=1` suprime o fprintf
  gigante por gate e `DS4_QWEN_GATE_AUDIT_CSV=<path>` grava uma linha
  compacta por gate (buffered, escrita adiada até os timestamps de GPU
  ficarem legíveis).  Medido: quiet+CSV **13,25/13,25 t/s** vs sem audit
  **13,27 t/s** (~0,15%).
- **Correção de cobertura**: o engine grava o token inteiro (~86 gates,
  ~16 us/gate) muito antes do service thread, que é limitado pelo
  GPU/transporte; o parque de records era 64 e descartava os ~22 últimos
  gates de cada token (313 de 1376 gates perdidos, sempre layers 32..42).
  Parque elevado para 256 → **cobertura 2582/2582 (100%)**.

### 3.2 Decomposição causal (par TP 65/35, F1024, gen 32, líder, 30 tokens)

Período do token ~75,5 ms (13,25 t/s).  Por token:

| componente | ms/token | nota |
|---|---:|---|
| **GPU idle real (exposed)** | **13,24** (12,83 steady) | 17% do token |
| — ATTN | 6,47 | serviço 0,83 + release→GPU 5,65 |
| — FFN | 6,77 | serviço 1,03 + release→GPU 5,74 |
| serviço pós-arrival (transporte+release) | 1,86 | transporte p50 5 us/gate; release p50 4 us |
| release→GPU start | 11,38 | p50 126 us/gate |
| fim/submit de CB (host) | 0,06 | T0-T1 + T2-T3, ~0,3 us/gate |
| gravação do engine (T0-T20) | 2,36 | burst de ~16 us/gate; o engine grava o token e bloqueia no readback |
| espera do service pelos batches | ~72 | arrival wait; o service não é gargalo |

Por gate: exposed p50 **140 us** (ATTN) / **134 us** (FFN); p95 210/339 us.
Worker: exposed 30,3 ms/token (35% da janela) — espera o release do líder.

**Leitura**: o idle é dominado pela *latência de observação do release*
(~126 us/gate): o sinal de host (`vkSignalSemaphore`, 4 us) acorda o wait
de timeline do batch consumidor no kernel, que só então o submete ao GPU.
Como são 86 gates seriais, isso vira ~11 ms/token.

### 3.3 Candidato testado e rejeitado (diagnóstico, revertido)

`DS4_VK_GATE_SERIALIZE=1` no kick: o engine espera o release no host antes
de submeter e dispensa o wait do GPU (mesmo mecanismo que o teste
discriminante já existente do `ds4_vk_submit_cb`).

| braço | com audit | sem audit |
|---|---:|---:|
| base | 13,16 | 13,31 / 13,19 |
| serialize | 13,22 / 13,12 | 13,37 / 13,36 |

- O idle de GPU some (o engine passa a ser o pacer, ~850 us/gate de espera
  de release), mas o **wall não melhora** (+0,4–0,9%, dentro do ruído
  ±0,5%): a latência de observação do release apenas muda de lado
  (acordar o host 4,5 us + `vkQueueSubmit` 64 us).
- Trajetória byte-idêntica (16/16, md5 do dump igual) — a mudança de
  sincronização é numericamente transparente nesse prompt.
- **Revertido** por decisão de risco/benefício: mudança de protocolo de
  timeline/visibilidade das escritas RDMA sem ganho material comprovável
  (o audit classifica esse tipo de mudança como risco alto de deadlock,
  stale merge ou colisão de valores).  O binário final volta a
  `a4e877522ff9d627` (só o wiring do audit, inerte).

### 3.4 Veredito da campanha

O teto removível por reorganização de command buffers/submission medido é
**≈ 0 ms/token**: os ~13 ms/token de GPU idle são reais, mas são a soma de
86 × ~126 us de latência de observação do release, um custo do caminho
wait/wake do timeline semaphore neste driver/kernel, não de batching ou de
gravação de comandos.  Reduzir isso exigiria um release observado pelo
device (o caminho de flag CPU→GPU já foi rejeitado como não confiável no
histórico) ou menos gates (a dependência ATTN→FFN é real).  Encerrada sem
promover otimização; a instrumentação fica para re-medição após mudança de
driver ou de protocolo.

## Campanha 4 — atenção decode M=1 (MEDIDA; kernel MH promovido)

### 4.1 Diagnóstico (M23, shapes reais, cadeia amortizada)

Produção (`vk_flash_attn_split` grid (64, ceil(n_keys/32)) + reduce):

| n_keys | split | reduce | split+reduce |
|---:|---:|---:|---:|
| 136 (ratio 128) | 82 us | 46 us | 123 us |
| 384 (ratio 4, ctx 1024) | 176 us | 51 us | 216 us |
| 1024 (ratio 4, ctx 4096) | 426 us | 51 us | 467–484 us |

Varredura de heads com n_keys=384: 64 heads 179 us, 32 heads 71 us,
16 heads 57 us, 8 heads 53,5 us.  Buffers rotativos × warm: idênticos →
**não é DRAM**, é banda de L2 (~280 GB/s efetivos) porque cada uma das 64
heads relê as mesmas linhas de K/V (49 MB por chamada para 768 KB únicos).
O reduce é um custo fixo (~46–51 us/chamada, independente de n_keys).

### 4.2 Bug latente encontrado e corrigido

O laço de blocos do split usava passo fixo 32 (`ic0 += 32`), então qualquer
grid_y < ceil(n_keys/32) **descartava blocos** (cada split processava só o
primeiro bloco).  A grade de produção sempre foi ceil(n_keys/32), então
nunca apareceu; corrigido para `ic0 += gl_NumWorkGroups.y` (comportamento
idêntico na grade de produção, correto para qualquer grade).  Foi o que
produziu o falso "splits=1 é 3,5× mais rápido" da primeira medição (media
90 us porque só fazia 32 chaves) e a falha de 2,2e-2 na parity.

### 4.3 Kernel MH (MH heads/WG, K/V compartilhado) — PROMOVIDO

`vk_flash_attn_split_mh.comp`: MH heads por workgroup, cada chunk de K/V é
carregado **uma vez por lane** e reusado nos MH dots; mesma ordem de
blocos, mesmo dot, mesmo subgroupAdd, mesmo softmax online e mesmo sink
por head (contrato numérico inalterado).

| shape | MH=1 (produção) | MH=2 | MH=4 | MH=8 |
|---|---:|---:|---:|---:|
| n_keys=384 | 216,9 us | **178,0 (−18%)** | 183,0 (−16%) | 219,2 (~0%) |
| n_keys=1024 | 387,3 us | **269,0 (−30,5%)** | 292,6 (−24%) | 371,2 (−4%) |

O ganho cresce com o contexto (mais tráfego de K/V para compartilhar).
MH=8 estoura VGPR (192 + spill de 16 KB de scratch) e não ganha.

### 4.4 Validação

- Parity in-tree com dois braços novos contra o MESMO oráculo CPU:
  `DS4_VK_ATTN_DECODE_SPLITS=1` e `DS4_VK_ATTN_DECODE_MH=2` →
  **2330 checks, 0 falhas**.
- Microbench MH=2/4/8 vs base: maxdiff **6,7e-08** (1 ULP) em 30 604 de
  32 768 elementos.
- E2E no par TP 65/35, 16 tokens com `--dump-logprobs`: trajetória
  **byte-idêntica** (md5 `a308f5e5…` igual nos braços produção, MH=2 e
  default promovido; 16/16 tokens, drift de top-k = 0).
- 9 runs da campanha + 6 da promoção: `verdict=OK`, zero ring resets.
- Binário promovido `ds4`=`7729f9e9719b2ca6` (líder+worker).

### 4.5 E2E e decisão

| cenário (par TP 65/35) | produção (MH=1) | MH=2 / default |
|---|---:|---:|
| F1024 decode | 13,23 / 13,22 / 12,80 t/s | 13,19 / 13,42 / 13,31 t/s |
| F4096 c1024 decode | 12,35 / 12,36 t/s | **12,70 / 12,62 t/s** |

Médias: F1024 produção 13,08 vs MH 13,31 (**+1,7%**); F4096 12,36 vs 12,66
(**+2,5%**).

A atenção é ~7,7% do wall no curto (5,8 ms/token no líder), então um kernel
18–30% mais rápido rende ~1% E2E no curto (dentro do ruído ±0,5%) e 2,8%
no F4096, onde a fatia é maior.  **Promovido MH=2 como default** com kill
switch `DS4_VK_ATTN_DECODE_MH=0` (=1 também volta ao kernel de produção;
4/8 ficam como experimento).  O cap de splits `DS4_VK_ATTN_DECODE_SPLITS`
ficou como diagnóstico (splits=4 dá −12% no n_keys=1024, mas o MH é o
lever maior e o default de produção é ótimo em n_keys=384).

**Indexer**: não foi tocado nesta campanha (o audit estima ~1,45 ms/token
no trace TP em ctx 4096); a seleção/top-k/máscaras/threshold seguem
exatamente os do caminho de produção.

## Campanha 5 — indexer/top-k em contexto longo (FEITA; score multi-linha PROMOVIDO)

### 5.1 Perfil por contexto (M26, cadeia amortizada, razão 4)

| n_comp | ctx | score_one | topk_total | total |
|---:|---:|---:|---:|---:|
| 512 | 2K | 35,7 us | 15,6 us | 51,3 us |
| 1024 | 4K | 64,4 | 19,9 | 84,2 |
| 2048 | 8K | 122,0 | 23,4 | 145,4 |
| 4096 | 16K | 233,5 | 29,9 | 263,3 |
| 8192 | 32K | 466,3 | 42,0 | 508,3 |
| 16384 | 64K | 915,6 | 75,1 | 990,6 |

O indexer só ativa com `n_comp > 1024` (threshold), então: inativo em
2K/4K; ~145 us/camada em 8K; ~508 em 32K; ~991 em 64K (21 camadas de
razão 4 → 3,0 / 10,7 / 20,8 ms/token).  **score_one domina (85–92%) e
cresce linear**; o top-k (bitônico + merges) é sub-linear e pequeno.

### 5.2 Causa e fix (COMMON-Q2-Q4)

O score_one de produção usa 1 WG de 128 threads por linha e **relê o q
inteiro (64 heads × 128 = 32 KB) em cada linha** → banda de L2
(~560 GB/s efetivos em n_comp=16384).  Kernel novo
`vk_indexer_score_rows.comp`: R linhas por WG (1 wave), q carregado 1×
por head e reusado em R dots, linhas em LDS.  M27:

| n_comp | produção | R=4 | R=8 |
|---:|---:|---:|---:|
| 512 | 35,7 us | 35,8 (+1%) | 42,4 (+19%) |
| 1024 | 63,7 | **50,3 (−21%)** | 53,3 (−16%) |
| 2048 | 120,9 | 83,5 (−31%) | **84,1 (−30%)** |
| 4096 | 234,1 | 140,1 (−40%) | **135,2 (−42%)** |
| 8192 | 459,2 | 253,5 (−45%) | **239,8 (−48%)** |
| 16384 | 921,4 | 475,0 (−48%) | **461,8 (−50%)** |

Numérica: mesma expressão por head e mesma ordem de acumulação; diferença
de 1 ULP (8,9e-08).  **Promovido com R adaptativo** (4 até n_comp 4096, 8
acima), default ON, kill `DS4_VK_INDEXER_ROWS=0` (=1 idem; 2..16 força).

E2E (par 65/35): F1024 inalterado (13,27 t/s; indexer inativo), F8192
dumps **byte-idênticos** (trajetória 16/16), F32K c1024 **8,56 → 8,82 t/s
(+3,0%)** com o score_one in-situ 440 → 228 us/chamada (−48%).  11 runs,
`verdict=OK`, zero ring resets.  Binário `a1849603089cfbb2` (promoção).

### 5.3 Achado grande para contexto longo: atenção indexada M=1 (5b) — PROMOVIDO 2026-09-29

Com a seleção indexada ativa (ctx ≥ 8K), 21 camadas chamam o kernel de
**prefill** de atenção com `n_q=1` (grid (1, n_head)) e medem
**1,59 ms/chamada = 33,4 ms/token** — 31% do wall em 8K, **idêntico em
32K** (o conjunto é raw 128 + 512 selecionadas, independente do contexto).

Fix: gather das linhas selecionadas em ordem ascendente
(`vk_gather_rows_f32.comp`, o sort já roda antes) para um scratch
contíguo + o caminho rápido `flash_attn_split_mh`+reduce sobre
raw+comp compactado.  **Default ON**, kill switch `DS4_VK_ATTN_IDX_M1=0`.
Guardas: só comp cache f32 (Linux) e `top_k <= n_comp` (o flash lê
exatamente `top_k` linhas, sem pular ids inválidos como o denso).

**Perf (par 65/35, gen 16):**

| cenário | produção | novo | ganho |
|---|---:|---:|---:|
| F8192, E2E ABBA sem dump | 9,11 / 9,18 t/s | **12,20 / 12,27** | **+33,8%** |
| F8192 com o default promovido (1 run) | — | 12,09 | — |
| F32K, E2E ABBA sem dump | 9,66 / 9,68 t/s | **11,76 / 11,77** | **+21,8%** |
| F32K, kernels de atenção (TS) | 33,5 dense + 2,9 flash | **8,2 + 0,8** | −27,9 ms/token |
| F8192, kernels de atenção (TS) | 33,5 + 2,5 + 0,4 | **7,8 + 0,8** | −27,8 ms/token |

**Qualificação numérica (5b-1/5b-2/5b-3):**

- **Origem causal** (dumps por camada no 1º decode, pos 8028;
  `dump_diff.py`): camadas 0–1 e os **inputs** (Qcur/KVnorm) da camada 2
  bit-idênticos; a divergência nasce na **camada 2 (1ª indexada)** com
  4,29e-06 — pura ordem de redução do softmax split-K.  O gather do kernel
  é bit-exato vs gather CPU e a paridade kernel×denso é 3,65e-07.
- **Drift E2E F8192** (dumps-logprobs, ABBA): OFF×OFF (mesmo braço,
  2 runs) **1,324**; ON×ON **0,000 (bit-idêntico 2/2)**; OFF×ON
  1,026–1,551 — o caminho novo cai num atrator estável **dentro da
  dispersão do próprio par** (a produção varia run-a-run).
- **F32K** (4 runs): trajetória 16/16 em todas as comparações;
  OFF×OFF = **2,865**, ON×ON = **2,067**, OFF×ON = **2,218–3,016** — todas
  as diferenças caem dentro da dispersão do próprio par; o caminho novo
  difere da produção **menos** do que a produção difere de si mesma.
- **Corpus F4211** (4396 tok): 15/16, 1ª divergência no step 15 com
  **margem 0,05** (near-tie exato), drift pré-divergência 0,333 — classe
  aceita.
- **Paridade full: 2348 checks, 0 falhas** com o default promovido; teste
  novo `test_attn_idx_m1_production` (64 heads, comp f32, top_k 512,
  ring) cobre o caminho no fluxo padrão.  `novo-vs-denso=3,65e-07`,
  `novo-vs-gather-cpu=0`, `mask-vs-denso=0`.
- **Determinismo**: 2/2 dumps idênticos no F8192 (ON), o mesmo par em que
  a produção varia.
- **Tentativa descartada**: forçar 1 split no caminho indexado
  (`DS4_VK_ATTN_IDX_M1_SPLITS=N`) reduz a diferença da 1ª camada 5×
  (8,3e-07) mas o flash vai de 180 us para **944 us/chamada** — o split
  é o paralelismo da shape; default permanece a grade de produção.

**Lição de infra**: `DS4_METAL_GRAPH_DUMP_*` via `EXTRA_ENV` do harness
atinge os dois ranks e o `/tmp` do worker é tmpfs; dump de prefill sem
POS gerou ~19 GB/máquina → zram → OOM do worker (exit 137) e líder
pendurado com 57 GB de GTT.  Correções: `NAME`/`POS` aceitam lista, dump
recusado no rank worker (opt-in `DS4_METAL_GRAPH_DUMP_WORKER=1`),
`LEADER_EXTRA_ENV`/`WORKER_EXTRA_ENV` no harness, dumps sempre em disco e
com POS explícito.

Binário promovido `ds4`=`026e75a38ddd0fa8` (líder+worker); artefatos em
`queue-c5d..c5j`/`state-c5*` (dumps em `dumps/`, `dump_diff.py`).

### 5.4 Reprofile com todos os wins (TP 65/35, líder, F1024)

60,0 ms/token de kernels vs wall de 75,4 ms (13,27 t/s):

| kernel | ms/token | leitura |
|---|---:|---|
| matvec_q8_0 coopmat + kslice + groups | 27,3 | roofline (~111 GB/s) |
| MoE pair + sum6 | 14,9 | 78/86 GB/s = 85%/93% do teto do padrão (ver §5.5) |
| matvec_f16_wide | 6,7 | quase roofline |
| flash_attn_split_mh + reduce | 4,6 | MH=2 |
| shared gate/up | 3,4 | roofline |
| rms_norm_wide | 1,6 | |
| resto | ~1,5 | |
| gates/idle/host (campanha 3) | ~15,4 | driver |

F8192 com todos os wins: 70,7 ms/token de kernels (atenção 7,8 com 5b;
35,9 sem).  **Conclusão do passo 6**: o único alvo C1 COMMON-Q2-Q4
remanescente com teto ≥1 ms/token era o MoE M=1 — **medido e fechado em
§5.5** (85–93% do teto real do padrão de acesso); o resto está na
roofline de DRAM ou foi otimizado (RMS/F16/atenção/indexer) e os ~15 ms
de idle são do driver (timeline wait).

### 5.5 MoE M=1 — MEDIDO E FECHADO (2026-09-29; sem mudança de produção)

O plano antigo (campanha 5, §228) recomendava um kernel M=1 dedicado
(Q8_K sem tiles + dp4a) para recuperar os ~4 ms de "teto" do bucket MoE.
O kernel foi escrito e medido; o resultado é **neutro**, e a causa está
no próprio M=1:

- **Kernel novo `vk_moe_pair_swiglu_ot3_q8k_m1.comp`**: IQ2_XXS gate/up ×
  Q8_K com `dotPacked4x8`, sem tiles (TILE_M=1 por construção), mesma
  grade/PC de 112 B do par de produção (o host pode reusar `pair_args_t`).
  **Bit-exato vs o oráculo CPU Q8_K (`max_rel=0`)** no microbench M28.

| M28 (6 experts, 1 token, isolado) | ms | vs produção |
|---|---:|---:|
| par FP32 (produção, OT-3) | 0,38–0,45 | — |
| par Q8_K M=1 (novo) | 0,41–0,43 | 0,94–1,09× (neutro) |
| sum6 FP32 | 0,235 | — |
| sum6 Q8_K + quantize | 0,235 | 1,00× |
| par/sum6 variante AB (uvec4) | — | 0,94× / 0,82× (pior) |

- **Por que o Q8_K não ganha no M=1**: `iq2_pack_signed` custa ~20 ops por
  4 pesos, ≈ o custo total do caminho FP32 (~5 ops/peso).  No prefill o
  pack é amortizado pelo tile: M14 a NT=64 mede **T=4 1,64× / T=8 1,88×**
  no par; a partir de T=2 o dot passa a dominar e o dp4a compensa.  Em
  M=1 não há tokens para amortizar.
- **Teto real do padrão de acesso** (probe M29, `vk_mb_moe_read.comp`,
  leitura pura dos mesmos bytes, sem decode): **92 GB/s** — não os
  109 GB/s contíguos.  In-situ (F8192, líder) o par roda a
  726 MB/9,3 ms = **78 GB/s (85% do teto)** e o sum6 a
  453 MB/5,3 ms = **86 GB/s (93%)**.  Headroom real ≈ **1,6 ms/token**
  (1,2 no par + 0,4 no sum6), e só se o decode fosse grátis — a
  leitura pura leva 0,28 ms vs 0,38 ms do par.
- **Instrumentação**: M28 (`DS4_MB_M28_ONLY=1 DS4_MB_NT=1
  tests/test_vk_microbench`) mede os quatro caminhos e valida o kernel
  novo (com `DS4_MB_NT` controla o M14); M29 é o probe de banda pura.
  Corrigido um bug do harness M14: `vtok={0,1,17,NT-1}` estourava a heap
  para NT<18 (era o "descore com NT=1" registrado na campanha 5), agora
  limitado a NT.
- **Veredito**: alvo fechado por medição; nenhuma troca de kernel ou
  geometria entrega ganho material.  O caminho restante seria mudar o
  layout dos pesos (pré-dequantização residente, inviável no orçamento
  de memória) ou a migração Q4_K com um formato novo — a decisão que já
  estava adiada.  **Produção intocada**: `ds4`=`026e75a38ddd0fa8`; os
  dois kernels protótipo vivem só no microbench.

### 5.6 Estado final da campanha (2026-09-29)

Binário `ds4`=`026e75a38ddd0fa8` (líder + worker 10.10.10.2), parity
**2348/0**, `test_vulkan_parity`=`b447fc86c4a32a75`,
`test_vk_microbench`=`f9ad279f09f90773`.  Promoções do dia: atenção
indexada M=1 (§5.3) e nada mais; MoE M=1 fechado por medição (§5.5).
C1 do decode DeepSeek fechado: F8192 +33,8%, F32K +21,8% e o único alvo
restante está em 85–93% do teto do padrão.  Nada commitado.
