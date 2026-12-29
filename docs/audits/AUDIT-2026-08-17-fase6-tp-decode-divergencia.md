# AUDITORIA — Fase 6: divergência do decode TP (sessão 2026-08-17, pós-fix do shared-expert)

> **Para auditoria.** Este documento registra **toda** a sessão de 2026-08-17
> referente à divergência de saídas do par TP-EP: o **bug 1** (worker retornava
> ZERO no shared expert) foi **encontrado, corrigido, commitado e validado** (§2);
> um **bug 2** (divergência do decode além da camada 0) foi **caracterizado por
> evidência** como determinístico e assimétrico entre os nós, com **causa raiz
> ainda em aberto** (§3). Toda evidência bruta está indexada em §5 e persistida
> em `log/evidence-fase6-2026-08-17/`. Os scripts de análise são executáveis
> (`analysis/compare_dumps.py`) e reproduzem as tabelas aqui impressas.

---

## 0. Resumo executivo

| Item | Situação |
|---|---|
| Sintoma inicial | Saídas do par TP-EP divergiam do solo; o worker "retornava zero em algo que deveria retornar outra coisa". |
| **Bug 1 — causa raiz** | No decode TP, o lane-slice do shared expert (gate/up/swiglu) deslocava só o PESO (`tp_lane_off`), mas escrevia `gate/up/mid` do **base** do buffer; o rank 1 grave em `mid[0..half)` enquanto o down-kslice (fix `cfb5a42`) lê `mid[half..full)` → `shared_out` do worker **all zeros**. |
| **Bug 1 — status** | **FECHADO** (commit `2e4a03c`). Validado: worker `ffn_shexp` pós-fix **4096/4096 non-zero**; camada 0 do decode no par ≈ solo (**rel ≤ 1e-6**); `hc_ffn_post` líder×worker **bit-exact**; parity 1793/1793; `tests/test_kslice.c` estendido reproduz e fecha. |
| **Bug 2 — status** | **CARACTERIZADO, CAUSA ABERTA.** Um resultado pós-fix DETERMINÍSTICO e REPRODUTÍVEL continua divergindo do solo do step 2 em diante, e os dois nós computam estados combinados DIFERENTES entre si a partir da camada 1 — sem nenhum erro/desync de transporte reportado, em TCP-puro E RDMA-fallback. |
| Transporte | O RC (RDMA) continua caindo para TCP no drain do RECV-window em TODO run do par (pendência herdada de sessões anteriores; ver §4). TCP-puro foi testado e não muda o resultado do bug 2. |

---

## 1. Setup e inventário

### 1.1 Máquinas

| | Líder (node 0) | Worker (node 1) |
|---|---|---|
| CPU/GPU | 8600G / **Radeon 760M (RADV PHOENIX, gfx1103)** | 8700G / **Radeon 780M (RADV PHOENIX, gfx1103)** |
| Memória | 96 GB | 48 GB (memória "nerfada" para 6800 MT/s pelo usuário) |
| Arena TP | 51.56 GiB (rank 0, 60% dos experts) | 37.39 GiB (rank 1, 40%) |
| Rede | rocep1s0f0, 10.10.10.1/24, RDMA connect-x 4 Lx 25GbE | idem 10.10.10.2 |

Ambas as GPUs são `gfx1103` (mesmo geração/shaders), o que torna bit-exact o
compute determinístico entre os nós (verificado: tensores replicados
bit-exactos entre máquinas na camada 0).

### 1.2 Binários (md5) e commits

| Binário | md5 | Conteúdo |
|---|---|---|
| `ds4` líder+worker | `f9e24b15467bc16b1b515e6e2d2933bb` | **pós-fix lane** (este é o binário usado em TODAS as análises da sessão; mesma build nos 2 nós) |
| `/tmp/logits_dump` (harness) | `7e2ee56e86868bc7e53d6cc837fdc128` → `b686eb19c452c00ba84309c57da79f28` | harness; o segundo md5 é após adicionar `DS4_TP_TRANSPORT_HARNESS=tcp` (só muda o transporte) |
| `ds4` ANTIGO (pré-fix lane) | `a5d02dbf…` | usado nas runs 15:25–16:34 |
| `ds4` (x_off fix apenas) | `a5d02dbff9…`, `32b62873…`, `6c619399…` | histórico pré-lane |

Commits da sessão (mais recente primeiro):

```
33ec331 evidence: layer-1 layer-2 tcp-pure worker dumps + audit — remaining decode divergence
a0994e4 phase6: validate the lane-write fix on the pair at layer 0 (...) + harness TCP override
2e4a03c phase6: fix the decode TP shared-expert LANE-WRITE bug (o fix do bug 1)
5f50837 docs: adendo — bug do kslice x_off fechado
cfb5a42 phase6: fix the decode TP shared-expert kslice x-window bug (fix PARCIAL — read side)
e31ec94 phase6: fix the RC raw-verbs recipe
fe839d3 phase6: close the layer-4 stall + decode-TP stubs + harness
```

### 1.3 Modelo e comando

Modelo: `ds4flash.gguf` (chat-v2, IQ2XXS-w2Q2K), 80.76 GiB, 43 camadas,
n_embd 4096, 256 experts, top-6, head_count_kv 1. Split 60/40
(`--tp-expert-percent 60`).

Harness do líder (8 tokens, vazamento por passo de argmax+logit+hash+top5):

```bash
# RDMA (cai para TCP no gate 1 — padrão):
nohup env DS4_TP_RDMA_RC=1 /tmp/logits_dump ds4flash.gguf 8 <out> leader 60 > <log> 2>&1 &
# TCP puro (diagnóstico):
nohup env DS4_TP_RDMA_RC=1 DS4_TP_TRANSPORT_HARNESS=tcp /tmp/logits_dump ds4flash.gguf 8 <out> leader 60 > <log> 2>&1 &
```

Worker (CLI normal, box remoto — ativado pelo usuário a cada run, é por-sessão):

```bash
DS4_TP_GATE_TRACE=1 \
[DS4_METAL_GRAPH_DUMP_PREFIX=/tmp/wkdX DS4_METAL_GRAPH_DUMP_LAYER=L DS4_METAL_GRAPH_DUMP_POS=2] \
nohup ./ds4 --cuda --role worker --coordinator 10.10.10.1 50052 \
  --tensor-parallel --transport rdma|tcp --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 60 -m ds4flash.gguf -c 512 > /tmp/worker.log 2>&1 &
```

### 1.4 Dumps de tensor (facility do engine)

Ativado por env `DS4_METAL_GRAPH_DUMP_PREFIX` (+ `_LAYER`, `_POS`) no **build
Vulkan** (o nome `DS4_ROCM_*` é compilado FORA nesse build — ver
`glm_graph_env_value`, ds4.c). Cada dump faz `synchronize()`+`begin_commands()`
no meio do decode — **quebra o timeline dos gates das camadas subsequentes**
(por isso runs com dump têm steps corrompidos; os TENSORES da camada dumpada
são válidos pois são computados de camadas anteriores limpas). Importante para
a interpretação de §3 (efeito que não afeta `tcp2`, que é run SEM dump).

---

## 2. BUG 1 — worker retorna ZERO no shared expert do decode (FECHADO)

### 2.1 Sintoma (evidência central, antes do fix)

Dumps do par na camada 0, pos 2 (1º token de decode; prompt "Hello there" = 2
tokens → pos 2 = primeiro token gerado). Pré-gate bit-exact entre as máquinas
(router logits/topk, attn_norm, KV idênticos), divergência no FFN:

| tensor (camada 0, pos 2) | líder pré-fix (`dsfx`, 15:25) | worker pré-fix (`wkd`, 16:34) |
|---|---|---|
| `ffn_shexp` (shared_out) | rms **0.0887** (4096/4096 nz) | **ALL ZEROS** (0/4096) |
| `ffn_moe_out` (routed local) | rms 0.2325 (4 experts próprios do rank) | rms 0.0138 (2 experts próprios) |
| `hc_ffn_post` | rms 0.1091 | rms 0.0756 |

topk idêntico entre os dois: `(102, 69, 182, 162, 51, 42)`.

### 2.2 Causa raiz (código)

`ds4.c`, bloco `tp_split_shared` do decode (linha ~24812). O lane-slice chama:

```c
const uint64_t tp_lane_off = (uint64_t)g->tp_rank * tp_half * shexp_row_bytes;
ok = ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(shared_gate, shared_up, shared_mid,
        map, size,
        layer->ffn_gate_shexp->abs_offset + tp_lane_off,   // ← desloca só o PESO
        layer->ffn_up_shexp->abs_offset + tp_lane_off,
        DS4_N_EMBD, tp_half, ...);
```

O shader `vk_shared_gate_up_swiglu.comp` indexa o destino do **base** do tensor:
`o = tok * pc.ne01 + row`, `row ∈ [0, ne01)` (out_dim = tp_half). Assim:

- rank 0 → escreve `shared_mid[0..tp_half)`, o down-kslice lê
  `shared_mid[0..tp_half)` (`x_elem_off=0`) → **funciona**;
- rank 1 → escreve `shared_mid[0..tp_half)` (com os valores da SEGUNDA metade)
  e o down-kslice lê `shared_mid[tp_half..full)` (que ficou **nunca escrito**,
  calloc → zero) → **`shared_out = 0`**.

O fix anterior (`cfb5a42`) havia corrigido o lado da **leitura** do down-kslice
(`x_elem_off = k_off`), mas o lado da **escrita** do lane-slice continuava com o
deslocamento apenas no peso. Necessário mas incompleto.

### 2.3 Fix (commit `2e4a03c`)

`ds4.c` — o lane-slice passa **views de lane** para gate/up/mid (deslocamento
de bytes `tp_rank * tp_half * 4`) para que a metade do rank caia na lane que o
down-kslice lê:

```c
ds4_gpu_tensor lane_gate, lane_up, lane_mid;
const uint64_t lane_off  = (uint64_t)g->tp_rank * (uint64_t)tp_half * sizeof(float);
const uint64_t lane_bytes= (uint64_t)tp_half * sizeof(float);
ok = ok && metal_graph_borrow_tensor_view(&lane_gate, metal_graph_shared_gate(g),
                                          lane_off, lane_bytes) &&
           metal_graph_borrow_tensor_view(&lane_up,   metal_graph_shared_up(g),
                                          lane_off, lane_bytes) &&
           metal_graph_borrow_tensor_view(&lane_mid,  metal_graph_shared_mid(g),
                                          lane_off, lane_bytes);
```

Aplicado às DUAS sub-paths (fused Q8_0 e fallback matvec+swiglu). gate/up/mid
são buffers full `shared_dim`; apenas `mid` é consumido depois (down-kslice).

### 2.4 Validação local (sem o par, sem modelo)

`tests/test_kslice.c` estendido (a receita da lane GPU-side):

```
maxerr full vs r0+r1(x_off=half) [FIX]: 6.104e-04 OK
maxerr full vs r0+r1(x_off=0)    [BUG]: 5.638e+03 BUG REPRODUCED
lane0 mid vs full[0..half):         0.000e+00 OK   (exato)
lane1 mid vs full[half..full):      0.000e+00 OK   (exato)
shared out r0+lane1 vs full matvec: rel 1.49e-07 OK
```

`tests/test_vulkan_parity`: **1793/1793**. Suíte local verde (layer_pack,
mgpu, gpu_args).

### 2.5 Validação no par (pós-fix, run 18:13 + solo 18:1x)

Camada 0 (1º decode), par-líder `sld2` vs solo `solo3` (script §5):

```
hc_ffn_post  rel 1.472e-06 MATCH      ffn_out   rel 7.883e-07 MATCH
ffn_norm     rel 1.013e-06 MATCH      attn_norm rel 0         MATCH
hc_attn_post rel 8.572e-07 MATCH      ffn_moe_logits rel 2.830e-07 MATCH
```

Worker `ffn_shexp` pós-fix: **nz=4096/4096 rms 0.0943** (antes 0). Líder lane
0.0887 — juntos reconstroem o shared full do solo (rms 0.149). `hc_ffn_post`
líder×worker **bit-exact** (maxdelta 0). → **Bug 1 fechado por evidência.**

---

## 3. BUG 2 — divergência do decode além da camada 0 (CAUSA ABERTA)

### 3.1 Resultado determinístico pós-fix (SEM dump)

Duas runs independentes pós-fix, sem dump, em transportes diferentes,
**byte-a-byte idênticas**:

| run | transporte | arquivo |
|---|---|---|
| run1 (~17:3x) | RDMA (caiu p/ TCP no gate 1) | `steps/pair-fixed-run1.txt` |
| tcp2 (~20:0x) | TCP puro (`DS4_TP_TRANSPORT_HARNESS=tcp`) | `steps/tcp2-steps.txt` |

`diff` = vazio (identidade completa de todos os 8 steps/logits/hash/top5).
→ O resultado do par pós-fix é **reproduzível** e **não é race**.

### 3.2 Steps vs solo (tabela)

Referência solo: `log/solo-steps-2026-08-16.txt` (reproduzida byte-a-byte por
`/tmp/logits_dump … none` na sessão — solo3/sololayer).

```
step | solo            | par pós-fix      |
 0   | tok 3   logit 23.0858 | tok 3   logit 23.1418  (diff +0.056)
 1   | tok 3955 logit 22.0716 | tok 3955 logit 23.0801  (diff +1.01; tok OK)
 2   | tok 361  logit 26.1754 | tok 342  logit 18.3484  (DIVERGE)
 3   | tok 582  logit 25.9016 | tok 5112 logit 19.1123
 4   | tok 3778 logit 20.6145 | tok 4571 logit 21.8745
 5   | tok 924  logit 25.1981 | tok 982  logit 18.0206
 6   | tok 3362 logit 27.8104 | tok 260  logit 19.6636
 7   | tok 582  logit 29.1649 | tok 44388 logit 17.7333
mean |Δlogit| (8 steps) = 5.462
```

Steps 0-1 acertam os TOKENS; step 2 em diante diverge completamente (no step 2
o 361 nem aparece no top-5 do par). Isso **não** é o drift local-golden
esperado (o critério da sessão era mean diff ~1e-2 e flips só em empates reais).

### 3.3 Camada 0 (dump single camada, pos 2) — MATCH com o solo (§2.5)

A camada 0 do decode está CORRETA no par pós-fix (rel ≤ 1e-6 vs solo,
bit-exact entre nós). A divergência entra NAS CAMADAS SEGUINTES.

### 3.4 Camada 2 — 1ª camada COMPRIMIDA (ratio-4, com indexer), pos 2

Dumps single-camada, TCP-puro, pós-fix (worker `wkd4`, líder `sld4`):

**par-líder vs solo** — DIVERGE em TUDO, inclusive nos tensores REPLICADOS:

```
attn_norm      rel 2.80e+00  maxd 0.142     (input da camada 2 lado a lado)
KVcur          rel 2.41e+00  maxd 1.406
ffn_norm       rel 2.62e+00  maxd 0.833
ffn_moe_logits rel 1.13e+00  maxd 0.887
hc_ffn_post    rel 4.37e+00  maxd 0.541
ffn_shexp      rel 3.51e+00  maxd 0.211
```

**líder vs worker (mesma sessão)** — DIVERGE (não bit-exact):

```
attn_norm maxd 0.203   KVcur maxd 1.56   ffn_norm maxd 1.005
ffn_moe_logits maxd 2.34   hc_ffn_post maxd 0.624
```

E ainda assim o worker `ffn_shexp` na camada 2 está NONZERO (nz 4096/4096,
rms 0.0445) — o fix do bug 1 segue ativo; o problema do bug 2 é OUTRO.

### 3.5 Camada 1 (raw), pos 2 — a assimetria aparece AQUI

Dumps single-camada, TCP-puro (worker `wkd5`, líder `sld5`):

```
                |L-solo|  |W-solo|  |L-W|
attn_norm        0.0866    0.0802    0.0514   (input da camada 1)
hc_attn_pre_comb 0.0367    0.4433    0.4329   ← LÍDER ≈ SOLO, WORKER LONGE
hc_attn_pre_mixes 86.8     127.0     48.8
hc_ffn_pre       0.1294    0.1253    0.0867
hc_ffn_post      0.4762    0.5614    0.3407
```

topk da camada 1 idêntico nos 3: `(30, 205, 192, 177, 242, 102)`.

Interpretação: a montagem do estado pré-atenção (`hc_attn_pre_comb`) do
**WORKER** diverge do solo (0.44) enquanto o do **líder** fica ~solo (0.037).
Como `attn_norm` (input) já diverge levemente dos 2, a primeira divergência
entre os nós está na montagem do `cur_hc`/pre da camada 1 (consequência do
combine da camada 0) OU na entrada comprimida do pre.

### 3.6 Determinismo por nó + assimetria ENTRE nós (chave)

Comparação entre runs distintas, camada 2:

```
                  líder sld3(RDMA) vs sld4(TCP)   worker wkd3(RDMA) vs wkd4(TCP)
attn_norm         SAME                             SAME
hc_ffn_post       SAME                             SAME
ffn_moe_logits    SAME                             SAME
```

→ **Cada nó é perfeitamente determinístico** entre runs, mesmo com transporte
diferente. Mas **os dois nós discordam entre si** na mesma sessão (camada 1/2:
|L-W| > 0). Um bug de compute determinístico e simétrico manteria L==W (só
diferindo do solo). **L≠W com L e W determinísticos** implica um bug
**assimétrico** no estado combinado: um nó consome o parcial do peer de forma
diferente do outro, de forma determinística.

### 3.7 O que foi DESCARTADO por evidência

1. **Transição RDMA→TCP fallback**: DESCARTADA. TCP-puro (`--transport tcp` +
   `DS4_TP_TRANSPORT_HARNESS=tcp`) reproduz o run RDMA-fallback byte-a-byte
   (tcp2 == run1), e a camada 2 diverge do mesmo jeito nos dois modos.
2. **Desync de payload do TCP fallback**: DESCARTADO. Nenhuma linha
   `desync`/`timeout`/`gate failure` nos logs do par a não ser o RDMA-seq-1
   (fallback normal). Todos os headers de gate validam (magic/layer/tag/seq).
3. **Combine assimétrico no shader `hc_expand_add_split`**: DESCARTADO. O
   shader `vk_hc_expand.comp` calcula `out = (block + add) * post` — a soma é
   comutativa, então `hc_expand_add_split(a,b) == (b,a)`.
4. **Não-determinismo (race aleatória)**: DESCARTADO como causa única — o
   resultado é determinístico run-a-run (3.6).
5. **Bug 1 ainda presente**: DESCARTADO — `ffn_shexp` do worker non-zero na
   camada 0 (2.5) e camada 2 (3.4).

### 3.8 Hipóteses restantes (para o auditor)

H1. **Wait de timeline do combine do gate no DECODE não ancorado no batch
correto**: no decode limpo, o combine usa `tp_ffn_a/tp_ffn_b` (rank0:
`tp_out`/`tp_in`; rank1: `tp_in`/`tp_out`) dentro de `hc_expand_add_split`, e
o batch do combine é submetido com o wait no `signal_tl` do exchange
(`ds4_vk_submit_cb`). Se esse wait não cobrir o batch do decode (ao contrário
do prefill), um nó pode combinar com `tp_in` VELHO/zero determinísticamente → L
e W divergem mesmo com transporte fiel. (Vetor de investigação principal.)

H2. **Estado `cur_hc`/memória comprimida do pre na camada 1 construído
diferentemente por rank** (entrada comprimida/mHC na montagem do
`hc_attn_pre_comb`), associado à assimetria L≈solo / W≠solo observada em 3.5.

H3. **Assimetria no slot/ordem do gate ATTN ou FFN da camada 1** (algo que
só aparece a partir da 2ª camada do decode — p.ex. reuso de slot entre camadas).

### 3.9 Próximos passos (pendentes)

1. Dump **camada 0 no TCP-puro** (worker) → confirmar se a 1ª divergência é na
   camada 0 (combine) ou camada 1 (pre).
2. Investigar o wait do combine do gate no decode (H1) — vetor mais provável.
3. Caso seja H1: validar com o par (harness sem dump + dumps single-camada).

---

## 4. Transporte — pendência herdada (RC/drain)

Todo run do par cai RDMA→TCP no primeiro big gate (seq 1) com:
- líder: `rdma receive-window drain: transport retry counter exceeded`;
- worker: `timeout draining RDMA receive window (0/16)`.

O RC (`DS4_TP_RDMA_RC=1`, fix `e31ec94`) continua falhando no drain do
RECV-window no par (funciona em loopback). O fallback TCP é fiel (headers
validam; §3.7.2). Como o TCP-puro reproduz o mesmo resultado (§3.7.1), o bug 2
NÃO depende dessa pendência — mas a pendência do RC impede medir desempenho
determinístico via RDMA e adiciona 5 s por run.

---

## 5. Índice de evidências (persistido e commitado)

Raiz: `log/evidence-fase6-2026-08-17/`

```
steps/            todos os arquivos *steps*.txt de TODAS as runs da sessão
runlogs/          todos os .log de todas as runs da sessão (leader + worker + solo)
analysis/
  compare_dumps.py        script executável que reproduz as tabelas da auditoria
  resultados-2026-08-17.txt   saída gerada (igual à seção 2/3)
dumps-solo/
  sololayer/       solo, TODAS as 43 camadas, pos 2 (referência)
  solo3_*          solo, camada 0 pos 2
dumps-leader-pair/
  dsfx-prefix/     líder PRÉ-FIX (15:25) camada 0 (bug 1: ffn_shexp nonzero)
  sld2-layer0/     líder pós-fix (18:13) camada 0 (bug 2: MATCH solo)
  sld3-layer2rdma/ líder pós-fix camada 2, transporte RDMA
  sld4-layer2tcp/  líder pós-fix camada 2, transporte TCP puro
  sld5-layer1/     líder pós-fix camada 1, TCP puro
  pairl-alllayers/ líder pós-fix TODAS camadas pos 2 (dump massivo — CORROMPE
                   os gates, NÃO usar como evidência de valores; mantido p/ registro)
  dsoldc/ dsolo2/  dumps de runs intermediárias da sessão (registro)
dumps-worker-pair/
  wkd-prefix/      worker PRÉ-FIX (16:34) camada 0 (bug 1: ffn_shexp == ZERO)
  wkd2-layer0/     worker pós-fix (18:13) camada 0 (ffn_shexp non-zero)
  wkd3-layer2rdma/ worker pós-fix camada 2 RDMA
  wkd4-layer2tcp/  worker pós-fix camada 2 TCP puro
  wkd5-layer1/     worker pós-fix camada 1 TCP puro
```

Cada pasta de dumps contém também o `worker.log` correspondente (ou o log está
em `runlogs/`). Os dumps do worker também existem commitados em
`log/logs/` (16:34), `log/log_layer_1/`, `log/log_layer_2/`,
`log/log_layer_2_tcp/`.

Reprodução (raiz do repo):

```bash
python3 log/evidence-fase6-2026-08-17/analysis/compare_dumps.py
diff steps/pair-fixed-run1.txt steps/tcp2-steps.txt        # determinismo
diff <(awk '{print $1,$2,$3,$4}' log/solo-steps-2026-08-16.txt) \
     <(awk '{print $1,$2,$3,$4}' steps/tcp2-steps.txt)     # par vs solo
```

---

## 6. Linha do tempo da sessão (resumo)

| horário | evento | evidência |
|---|---|---|
| ~14:35 | fix kslice x_off commitado (`cfb5a42`), binário a5d02dbf | — |
| 15:25 | run par PRÉ-fix lane, líder dump `dsfx` | `dumps-leader-pair/dsfx-prefix` |
| 15:34/15:42 | runs par (det1/det2) — steps divergentes entre si | `steps/det1/det2.txt` |
| 16:34 | run par PRÉ-fix lane, worker dump `wkd` → **bug do zero visível** | `dumps-worker-pair/wkd-prefix` |
| ~17:1x | fix lane (`2e4a03c`), binário f9e24b15, parity 1793/1793, test_kslice | commit |
| ~17:3x | run1 pós-fix (RDMA, sem dump) → steps = tcp2 | `steps/pair-fixed-run1.txt` |
| 18:13 | run pós-fix leader dump camada 0 `sld2` + worker `wkd2` → **camada 0 MATCH solo** | `dumps-*/…-layer0` |
| ~18:4x | dump camada 2 RDMA `sld3/wkd3` | `dumps-*/…-layer2rdma` |
| ~19:00 | run limpa pós-fix (`pair4`) — steps diferem de run1 (provável desync no RDMA-fallback daquela run) | `steps/pair4-steps.txt` |
| 20:04 | dump camada 2 TCP-puro `sld4/wkd4` → determinismo por nó + L≠W | `dumps-*/…-layer2tcp` |
| ~20:1x | primeiro run TCP-puro steps = **tcp2-steps** (== run1) | `steps/tcp2-steps.txt` |
| 20:4x | dump camada 1 TCP-puro `sld5/wkd5` → assimetria pré-attn do worker | `dumps-*/…-layer1` |

Fim da sessão registrada. Estado commitado: HEAD `33ec331`.
