# AUDIT — Qwen3.8-Flash-Next prefill: DS4 vs llama.cpp (single node)

- Data: **12 de setembro de 2026**
- Host: `ai-terminator`, Ryzen 7 8700G, Radeon 780M (RADV PHOENIX, Mesa 26.1.3),
  DDR5, kernel `7.1.2-3-cachyos`
- Modelo: `Qwen3.8-Flash-Next-UD-Q2_K_XL-00001..00003-of-00003.gguf`
  (73,44 GiB, 176,94 B parâmetros, 48 camadas)
- DS4: árvore atual (handoffs de 10–11/09 promovidos; executor Vulkan Qwen)
- llama.cpp: `llama.cpp/build` `b10774-159b74142` (master com `qwen4exp`)
- Escopo: **prefill single-node**. Decode foi medido apenas para controle.
- Artefatos: [`docs/audits/artifacts/qwen-prefill-20260912/`](artifacts/qwen-prefill-20260912/)

> **Checkpoint de retomada:** o estado final da sessão (defaults promovidos,
> números, candidatos rejeitados e backlog priorizado) está em
> [SESSION_STATE-2026-09-12-qwen-prefill.md](../handoffs/SESSION_STATE-2026-09-12-qwen-prefill.md).

> **TL;DR — o prefill do DS4 está 3,4× a 5,7× atrás do llama.cpp no mesmo
> prompt e mesma GPU, e o gap não é mais batch: é estrutura de kernel.**
> No mesmo tamanho de batch (M=128) o llama.cpp gasta 1.151,6 ms de GPU para
> 128 tokens; o DS4 gasta 4.428,6 ms. As projeções densas (GDN qkv/z,
> ssm_out, QSA q/k/v, router, shared) somam ~2,6 s do chunk e rodam a
> **11–32× menos MAC/s** que o GEMM tiled do llama.cpp no mesmo M. O MoE
> roteado está apenas 1,7–3,4× atrás no mesmo M (o resto do gap aparente
> vem da amortização de ubatch 512, bloqueada pelo cap de chunk 128 e pelo
> fault P1 de continuação pós-2048).

> **Atualização — P0 implementado e promovido (12/09, mesma sessão):** o
> GEMM token-tiled de Q5_K/Q6_K × Q8_K foi implementado, validado
> bit-exato e virou default. Prefill story ctx2048: **24,88 → 35,79 t/s
> (+43,9%)**; `batch_gdn_qkv_projection` 769→181 ms, `z` 462→107 ms,
> `ssm_out` 307→131 ms; chunk GPU ~4,43→~2,99 s. Trajetória byte-idêntica
> story/security × 128/512/2048/8192, decode inalterado (15,4–15,5 t/s),
> zero fault. Handoff:
> [HANDOFF-2026-09-12-qwen-q5q6-toktile-gemm.md](../handoffs/HANDOFF-2026-09-12-qwen-q5q6-toktile-gemm.md).
> O próximo alvo é o **MoE roteado** (1.724 ms, 57,7% do chunk).
>
> **Atualização — P1 investigado (12/09, mesma sessão):** o MoE roteado é
> 57,7% do chunk (gate/up IQ2 748 ms + down IQ4 764 ms + router/shared).
> Um candidato grouped IQ4 de 16 linhas/WG com peso decodificado em LDS é
> bit-exato mas **3,3× mais lento** (ocupação por LDS) e fica rejeitado em
> opt-in. O `FULLCHUNK=1024` rende +11,8% em ctx4096 (39,84 vs 35,63 t/s),
> mas no chunk 1024 o gargalo vira o **host** (loop por-token da QSA) e o
> fault P1 pós-2048 continua aberto. Alvos seguintes: atenção QSA batched
> (~17 ms/camada vs ~0,6 ms do llama), loop host QSA, staging MoE com LDS
> pequeno, router F32 e HC. Detalhes:
> [HANDOFF-2026-09-12-qwen-moe-prefill-investigation.md](../handoffs/HANDOFF-2026-09-12-qwen-moe-prefill-investigation.md).
>
> **Atualização — backlog #1 (router F32) implementado e promovido
> (12/09, mesma sessão).**  GEMM F32 token-tiled (4*R linhas × TM tokens
> por workgroup, tile de ativação em LDS) com a mesma aritmética do rows4:
> o `batch_moe_router_projection` cai de 83,45 para **23,87 ms/chunk**
> (3,5×) e a autoridade story ctx2048 sobe de 37,38 para **37,86 t/s**
> (+1,3%); decode inalterado (15,55 t/s).  Matriz de trajetória
> story/security byte-idêntica; ilha `max_diff=0` em 48 geometrias
> (M=16..512).  Handoff:
> [HANDOFF-2026-09-12-qwen-router-f32-toktile.md](../handoffs/HANDOFF-2026-09-12-qwen-router-f32-toktile.md).
>
> **Atualização — backlog #2 (HC Q8_0) implementado e promovido
> (12/09, mesma sessão).**  GEMM Q8_0 token-tiled (RR linhas × TR tokens
> por wave, decode dos pesos hoistado para o load) com geometria por
> forma: `(5,12)` para contração (HC down `[10240→320]`) e `(3,16)` para
> expansão (HC up `[320→10240]` e shared down `[640→2560]`).  Os três
> matmuls caem de 94,06 + 116,86 + 21,51 para **63,55 + 95,62 + 16,21
> ms/chunk** (−57,1 ms); a autoridade story ctx2048 sobe de 37,53/37,61
> (rollback) para **38,46/38,51 t/s** (+1,5–2,5%) com decode inalterado
> (15,45).  Matriz story/security byte-idêntica; ilha `max_diff=0` nas 8
> geometrias × 3 shapes × M=128..512.  Handoff:
> [HANDOFF-2026-09-12-qwen-hc-q8-toktile.md](../handoffs/HANDOFF-2026-09-12-qwen-hc-q8-toktile.md).

---

## 1. Resultado direto (mesmo prompt, mesma GPU)

Prompt story (`tests/long_context_story_prompt.txt`), 32 tokens greedy,
temperatura 0, seed 42. DS4 com o chunk de produção (128) e alternativas
_fullchunk_ experimentais; llama.cpp com `-ngl 999`.

| configuração | tokens de prompt | prefill t/s | decode steady t/s |
|---|---:|---:|---:|
| DS4 default (chunk 128) | 2048 | **24,88** | 15,57 |
| DS4 `FULLCHUNK=1 CHUNK=512` | 2048 | 26,66 | 15,50 |
| DS4 `FULLCHUNK=1 CHUNK=1024` | 2048 | **27,90** | 15,48 |
| DS4 default (chunk 128) | 4096 | **26,07** | 15,46 |
| DS4 `FULLCHUNK=1 CHUNK=1024` | 4096 | **29,56** | 15,42 |
| llama.cpp `-ub 128`, `-b 2048` | 2089 | **83,3** | 17,0 |
| llama.cpp `-ub 512`, `-b 4096` | 2089 | **140,6** | 16,8 |

Prefill sintético `llama-bench` (mesmo modelo, `-ngl 999`, `-r 1`):

| teste | ubatch | t/s |
|---|---:|---:|
| pp128 | 128 | 107,07 |
| pp512 | 128 | 119,59 |
| pp2048 | 128 | 120,27 |
| pp128 | 512 | 113,16 |
| pp512 | 512 | 171,45 |
| pp2048 | 512 | **179,20** |

**Gap operacional no mesmo prompt:** 140,6/24,88 = **5,65×** (ub512) e
83,3/24,88 = **3,35×** (ub128). No sintético pp2048: 179,2/25,2 = **7,1×**.
O decode está praticamente empatado (15,5 vs 16,8–17,0 t/s).

O gap em batch grande é real mas pequeno com os kernels atuais: o
`FULLCHUNK=1024` rende +12% em ctx2048 (27,90 vs 24,88) e +13% em ctx4096
(29,56 vs 26,07) — com 4 lotes sequenciais de 1024 linhas e zero fault.
Em 07/09 o mesmo fullchunk rendia +96% (14,05 → 27,52 t/s) porque os
kernels de M=128 eram piores; as promoções de 09–11/09 (rows4, tiled,
shared token-tiled, QSA split-K) consumiram quase todo o ganho de batch.
O que sobrou é kernel.

## 2. Protocolo e reprodutibilidade

Máquina limpa antes da campanha (processo `ds4` da sessão anterior
encerrado; `dmesg` sem fault/reset; `GTT used` 162 MiB em repouso).
Todo dispatch usou `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`;
nenhum fault de GPU ocorreu em toda a campanha (contador `amdgpu` de
fault/reset/timeout permaneceu 0).

```bash
# baseline DS4 (autoridade)
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m <shard1> \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32 --csv <csv>

# large batch (diagnóstico, quarantined)
DS4_BENCH_FIXED_TOKEN_ID=54767 \
DS4_QWEN_EXPERIMENTAL_FULLCHUNK=1 DS4_QWEN_FULLCHUNK_CHUNK=1024 \
  ./ds4-bench ... --ctx-start 4096 --ctx-max 4096 --gen-tokens 32 --csv <csv>

# llama.cpp
LD_LIBRARY_PATH=llama.cpp/build/bin llama.cpp/build/bin/llama-bench \
  -m <shard1> -ngl 999 -p 128,512,2048 -n 0 -b 2048 -ub 128,512 -r 1 -o md
LD_LIBRARY_PATH=llama.cpp/build/bin llama.cpp/build/bin/llama-cli \
  -m <shard1> -c 4096 -ngl 999 -f <prompt ~2089 tok> -n 32 \
  --temp 0 --seed 42 -b 4096 -ub 512 --no-display-prompt -st
```

O prompt para o `llama-cli` foi gerado por busca binária em bytes a partir
do story, de modo a ter ~2048 tokens no vocabulário do próprio GGUF
(`artifacts/.../story-2048-prompt.txt`; a versão operacional tem 2089
tokens por causa do template). Perfis:

```bash
# DS4: timestamps GPU por estágio (overhead de timestamp ~1%)
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  ./ds4-bench ... --gen-tokens 8

# llama.cpp: logger Vulkan por operação
GGML_VK_PERF_LOGGER=1 llama.cpp/build/bin/llama-bench \
  -m <shard1> -ngl 999 -p 128 -n 0 -b 128 -ub 128 -r 1
GGML_VK_PERF_LOGGER=1 llama.cpp/build/bin/llama-bench \
  -m <shard1> -ngl 999 -p 2048 -n 0 -b 2048 -ub 512 -r 1
```

## 3. Perfil DS4 — chunk de produção (M=128)

Seção mediana dos 16 chunks de 128, `DS4_QWEN_GPU_PROFILE=1` (GPU ms por
chunk; os sub-estágios estão aninhados e não somam no topo):

| estágio (topo) | GPU ms | % |
|---|---:|---:|
| `batch_moe` (roteado + shared + router) | 1717,2 | 38,8% |
| `batch_attn_gdn` (qkv/z/ssm_out/recorrência) | 1651,8 | 37,3% |
| `batch_attn_qsa` (projeções + atenção + indexer) | 790,9 | 17,9% |
| `batch_hc_attn` + `batch_hc_ffn` | 244,9 | 5,5% |
| outros (embed/PLE/output) | ~24 | 0,5% |
| **TOTAL GPU do chunk** | **4428,6** | 100% |

Sub-estágios dominantes (ms/chunk):

| estágio | ms |
|---|---:|
| `batch_moe_gate_up` (IQ2/IQ3) | 779,4 |
| `batch_gdn_qkv_projection` (Q5/Q6) | 769,3 |
| `batch_moe_down_matmul` (IQ4_NL) | 761,0 |
| `batch_gdn_control_attn_gate` (z, Q5/Q6) | 462,4 |
| `batch_qsa_batched_proj` (q+k+v) | 426,4 |
| `batch_gdn_ssm_out` (Q6, já INT8-WMMA) | 307,1 |
| `batch_qsa_batched_attention` | 178,0 |
| `batch_hc_attn` / `batch_hc_ffn` | 122,4 / 122,5 |
| `batch_gdn_recurrence` | 101,8 |
| `batch_moe_router_projection` (F32) | 83,4 |
| `batch_moe_shared_total` | 76,3 |
| `batch_hc_attn_q8_down` | 46,4 |

Tempo de parede: o primeiro chunk custa 7,3 s (pipeline/cache), os chunks
seguintes ~4,46–4,67 s de parede contra ~4,22–4,62 s de GPU somada —
**≥99% de ocupação de GPU no steady-state** (o chunk mediano tem 4.428,6 ms
de GPU para 4.464,9 ms de parede). O prefill do DS4 não está
perdendo tempo em host, sync ou alocação: perde nos kernels.

## 4. Perfil llama.cpp — por operação

`GGML_VK_PERF_LOGGER=1`. Valores por grafo de 128 tokens (ub128) e
normalizados para 128 tokens no ub512.

| operação | ms/128 tok (ub128) | ms/128 tok (ub512) |
|---|---:|---:|
| `MUL_MAT_ID iq2_xs` (MoE gate/up) | 438,8 | 197,3 |
| `MUL_MAT_ID iq4_nl` (MoE down) | 223,0 | 104,1 |
| `MUL_MAT f32 m=4 k=10240` (HC inject) | 75,0 | 20,1 |
| `MUL` | 62,7 | 60,8 |
| `MUL_MAT q5_K m=10240 k=2560` (GDN qkv) | 34,9 | 31,0 |
| `MUL_MAT q6_K m=2560 k=6144` (ssm_out) | 27,2 | 23,1 |
| `GATED_DELTA_NET` | 23,6 | 43,5 (ctx maior) |
| `MUL_MAT q5_K m=6144 k=2560` (GDN z) | 20,7 | 18,7 |
| `MUL_MAT q8_0` HC (320↔10240) | 40,5 | 34,8 |
| `ADD` / `REPEAT` / `MULTI_ADD` / `CONCAT` | 16,6/14,0/13,7/6,2 | 16,6/13,9/13,3/13,6 |
| `MUL_MAT_ID iq3_xxs` | 17,3 | 6,3 |
| `SIGMOID` | 13,0 | 12,0 |
| `RMS_NORM` (todas) | ~17 | ~15 |
| `MUL_MAT q5_K m=12288 k=2560` (QSA qkv) | 13,4 | 13,0 |
| `MUL_MAT q5_K m=640 k=2560` (shared g/u) | 9,7 | 6,3 |
| `SSM_CONV_SILU` | 8,8 | 7,8 |
| `MUL_MAT q5_K m=2560 k=6144` (QSA out) | 8,0 | 6,7 |
| `FLASH_ATTN_EXT` | 1,4 (ctx 256) | ~3–7,5 (ctx 2048) |
| `MUL_MAT f32 m=512 k=2560` (router) | 6,6 | 3,3 |
| `MUL_MAT q8_0 m=2560 k=640` (shared down) | 3,2 | 2,5 |
| `TOP_K` + `ARGSORT` | ~2,3 | ~2,3 |
| **Total do grafo** | **1151,6** | **719,2** |

O llama.cpp usa **GEMMs 2D tiled** (`mul_mm.comp`): tiles de workgroup na
ordem de 128×128 a 128×256 com estágio em LDS, cada bloco de peso lido uma
vez por tile e reutilizado por todo o eixo de tokens. A 780M aparece com
**7,5 TFLOPS** no `q5_K m=10240` — ~90% do pico FP16 empacotado do chip. O
MoE usa `MUL_MAT_ID` com ativações q8_1 (`mul_mmq.comp`), ~1,0–2,0 TFLOPS.

## 5. Gap por workload (M=128 dos dois lados)

Tabela gerada por [`tools/qwen_prefill_compare.py`](../../tools/qwen_prefill_compare.py)
(`--llama-ubatch 128`). MACs/token derivados do perfil real do Qwen4Exp.

| workload | DS4 ms/128tok | llama ms/128tok | ratio | DS4 GMAC/s | llama GMAC/s |
|---|---:|---:|---:|---:|---:|
| GDN qkv | 769,3 | 36,0 | **21,4×** | 157 | 3355 |
| GDN z (gate) | 462,4 | 21,3 | **21,7×** | 157 | 3403 |
| GDN ssm_out | 307,1 | 27,2 | **11,3×** | 236 | 2661 |
| QSA q/k/v proj | 426,4 | 13,4 | **31,8×** | 123 | 3901 |
| Router (F32) | 83,4 | 6,6 | **12,6×** | 97 | 1221 |
| Shared gate/up | 51,3 | 10,0 | **5,1×** | 393 | 2019 |
| Shared down | 21,5 | 3,2 | **6,8×** | 468 | 3169 |
| MoE gate/up (IQ2/IQ3) | 779,4 | 456,1 | **1,7×** | 258 | 441 |
| MoE down (IQ4_NL) | 761,0 | 223,0 | **3,4×** | 132 | 451 |

No ubatch 512 o llama.cpp ainda melhora: MoE gate/up 197,3 ms e down
104,1 ms; MoE down fica **7,3×** mais rápido que o DS4 por 128 tokens.
Também por 128 tokens, `GDN qkv` fica 24× e `QSA proj` 33×.

Leitura: as **projeções densas custam ~2,4 s dos 4,43 s do chunk (55%) e
estão 11–32× atrás por causa da geometria do kernel**, não do batch. O MoE,
no mesmo M, está muito mais próximo; a diferença que aparece no número
operacional vem de o llama.cpp processar 512 tokens por ubatch.

## 6. Causa raiz

### 6.1 O kernel denso do DS4 é um matvec, não um GEMM

Os kernels de produção (`vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.comp`
& cia.) têm geometria **4 linhas × 16 tokens por workgroup** (Wave32). Cada
bloco de peso é relido a cada grupo de 4 linhas: em M=128 são 8 releituras
do peso por chunk, e a ativação é compartilhada apenas 4×. O llama.cpp
processa um tile de 128 (tokens) × 64–256 (saída) por workgroup, com o peso
decodificado para LDS uma vez e reutilizado por 128 linhas. A diferença de
reuso de peso é o fator dominante dos 11–32×.

Os kernels token-tiled promovidos em 10–11/09 (rows4) melhoraram o reuso de
ativação, mas continuam sendo matvecs: o `rows4` ainda paga
`n_tok/16` leituras do peso. O próprio handoff conclui que o próximo passo é
um "true GEMM" e que ele "needs the Q6_K/Q5_K integer-activation repack
work".

### 6.2 O WMMA existente tem a geometria errada

O único caminho coopmat de produção (`vk_qwen_int8_wmma_fused_q6_k_q8_k.comp`,
ssm_out Q6_K) usa **um tile 16×16 por workgroup de 32 lanes**, com arrays
`partial`/`weighted` em LDS e barreiras por grupo de escala. O resultado
medido é 236 GMAC/s contra 3.140 GMAC/s do `q6_K` do llama.cpp — **13×**.
A tentativa de estender o mesmo desenho para o GDN qkv (handoff 07/09) deu
0,687× o kernel de produção e foi rejeitada. Ou seja: a infraestrutura
WMMA existe, mas **o tile pequeno + epílogo de correção por grupo
inviolável engolem o ganho**. Um GEMM tiled de verdade (tile de 64–256,
staging em LDS, reuso de peso por muitas linhas) é o que falta — e não
"ligar WMMA" no desenho atual.

### 6.3 O MoE está perto no mesmo M; longe no batch de produção

No M=128, o `IQ2_XS` do DS4 faz 258 GMAC/s contra 441 do llama.cpp (1,7×);
o `IQ4_NL` faz 132 contra 451 (3,4×). A diferença operacional completa
(gate/up 3,9× e down 7,3×) aparece porque o llama.cpp roda 512 tokens por
ubatch: o mesmo peso é usado por 4× mais tokens. O corpo de expert é
~1,87 MB (947 KB gate/up IQ2_XS + 922 KB down IQ4_NL), então aumentar o
batch é o lever natural para o MoE — mas o DS4 ainda não pode.

### 6.4 O chunk está travado em 128

`DS4_QWEN_VULKAN_PREFILL_CHUNK` aceita 1..128; o autotune só considera
{128, 64, 32, 16, 8, 4, 1}. O `DS4_QWEN_EXPERIMENTAL_FULLCHUNK=1` (512 até
2048, com segmentação física de 4 camadas por command buffer) está
quarentenado por um **GPUVM fault conhecido (P1)**: qualquer lote seguinte
a um lote de 2048 linhas morre com write em VA fixo
(`docs/handoffs/HANDOFF-2026-09-07-qwen-largebatch-fullchunk-stability.md`).
Na campanha de hoje, **FC512 (4 lotes) e FC1024 (2 e 4 lotes) completaram
limpos**, com zero fault: com os kernels atuais o ganho é +7–13% (ctx2048
e ctx4096), não os +96% de 07/09.

### 6.5 Atenção/indexer da QSA

No perfil fresco, `batch_qsa_batched_attention` custa ~178–203 ms/chunk e o
indexer/select mais ~110 ms. O `FLASH_ATTN_EXT` do llama.cpp no mesmo
contexto custa ~7,5 ms por 128 tokens. É o quarto item da lista de ataque,
atrás dos densos e do MoE, mas some outros ~280 ms/chunk (~6%).

## 7. Onde atacar (projeção a partir do per-op medido)

> **Resultado da implementação (12/09):** P0 foi iniciado e a família Q5_K/Q6_K
> dos densos já está promovida (ver bloco no topo).  O alvo restante dominante
> passou a ser o MoE roteado.

Projeção superior do chunk M=128 substituindo cada família pela eficiência
do llama.cpp **no mesmo M=128** (coluna "ganho"):

| alvo | hoje ms/chunk | alvo ms/chunk | ganho |
|---|---:|---:|---:|
| GDN qkv + z + ssm_out | 1538,8 | 82,8 | −1456 |
| QSA q/k/v proj | 426,4 | 13,4 | −413 |
| MoE gate/up + down | 1540,4 | 679,1 | −861 |
| HC (attn+ffn+down) | ~300 | ~146 | −154 |
| QSA atenção + indexer/select | ~288 | ~10 | −278 |
| Router | 83,4 | 6,6 | −77 |
| Shared gate/up + down | 72,8 | 12,9 | −60 |
| GDN recorrência + conv | ~140 | ~35 | −105 |
| Outros | ~40 | ~20 | −20 |
| **TOTAL** | **4428,6** | **~1006** | **−3423 (4,4×)** |

Ou seja:

- **P0 — GEMM tiled para os densos** (GDN qkv/z/ssm_out, QSA q/k/v, router,
  shared, HC): sozinho leva o chunk de 4,43 s para ~2,27 s ⇒ **~56 t/s** em
  M=128. É o maior ganho isolado e cobre ~2,4 s do chunk.
- **P1 — GEMM tiled para o MoE roteado** (IQ2_XS/IQ3_XXS gate/up, IQ4_NL
  down) com rowlists já existentes: chunk → ~1,40 s ⇒ **~91 t/s** em
  M=128.
- **P2b — atenção/indexer QSA batched e recorrência**: chunk → ~1,01 s ⇒
  **~127 t/s** em M=128, acima do próprio llama.cpp em ub128 (105,7 t/s),
  porque o DS4 já funde HC/PLE/elementwise que o llama.cpp paga em
  `MUL`/`ADD`/`SIGMOID`/`REPEAT` (~150 ms/128 tok no grafo dele).
- **P2 — batch/ubatch maior**: com kernels que amortizam peso, M=512–1024
  deve render mais 1,3–1,5× (llama.cpp: 179 vs 120 t/s no pp2048). Para
  isso: promover um cap maior (512/1024 são seguros na medição de hoje) e
  resolver o P1 de continuação pós-2048 para destravar 2048.

### Forma concreta do P0/P1

O caminho de menor risco é portar a **estrutura** do `mul_mm.comp` /
`mul_mmq.comp` do llama.cpp (MIT) para o backend Vulkan do DS4 —
não o arquivo inteiro, mas o desenho: tile 2D de workgroup (M_tile 64–128 ×
N_tile 64–256), staging de ativação e peso em LDS, K em blocos, `v_dot4`/
coopmat para o produto. O contrato numérico do DS4 (dot inteiro por grupo
de 32/16 + correção FP32 por bloco + ordem de redução) **pode ser mantido**
dentro do tile, exatamente como o kernel rows4 mantém a bit-exatidão ao
mudar de geometria. O custo está no epílogo, que o tile grande amortiza:
com 128 linhas por tile, a correção por grupo é paga 1× para 32× mais
saídas que no desenho rows4.

Alternativas a medir no mesmo A/B:
1. `v_dot4` int8 com ativação Q8_K (contrato atual, bit-exato);
2. dequant para F16 + FMA empacotado no estilo `mul_mm` (muda numérica;
   exigiria decisão de produto, como já ocorreu com o IQ4 nativo);
3. coopmat int8 com tile ≥64 linhas (corrige o desenho de 1 tile/WG que
   falhou em 07/09).

## 8. Ferramenta nova

[`tools/qwen_prefill_compare.py`](../../tools/qwen_prefill_compare.py):
faz o parse do perfil coarse do DS4 e do `GGML_VK_PERF_LOGGER` do
llama.cpp, normaliza para 128 tokens, casa workloads do Qwen4Exp e emite
GMAC/s e razão DS4/llama. Uso:

```bash
python3 tools/qwen_prefill_compare.py \
  --ds4-profile docs/.../ds4-prof-fresh.log \
  --llama-profile docs/.../llama-bench-pp128ub128-prof.log \
  --llama-ubatch 128
```

Saídas usadas neste relatório:
`docs/audits/artifacts/qwen-prefill-20260912/prefill-compare-ub128.md` e
`.../prefill-compare.md`.

## 9. Riscos e controles

- **Numérico**: um GEMM que dequantiza para F16 muda os logits. O caminho
  bit-exato (int8 dot + correção FP32) deve ser o default; variantes F16
  ficam atrás de flag e passam pelo mesmo gate de trajetória greedy/byte
  já usado nas campanhas anteriores.
- **Memória**: o repack de pesos para GEMM (B transposto/decodificado) é a
  maior conta nova: o cache Q6 atual de 36 matrizes custa 578 MiB; Q5_K
  qkv+z+QSA+shared pode chegar a ~2–3 GiB adicionais. O gate de memória do
  autotune já contabiliza os caches WMMA existentes e deve ser estendido.
- **P1 de fullchunk**: não foi reproduzido nesta campanha (evitamos
  predecessor de 2048). FC512/FC1024 estão limpos, mas o fault de
  continuação pós-2048 continua sem root cause; não promover 2048 antes
  de corrigi-lo.
- **Regressão de decode**: todos os alvos são prefill-only
  (`n_tokens >= limiar`); os gates de decode M=1 continuam obrigatórios.

## 10. Artefatos

Em `docs/audits/artifacts/qwen-prefill-20260912/`:

- `ds4-fixed-authority.{csv,log}` — autoridade 24,88 t/s.
- `ds4-fc512.{csv,log}`, `ds4-fc1024.{csv,log}` — fullchunk 512/1024.
- `ds4-fc1024-ctx4096.{csv,log}`, `ds4-cap128-ctx4096.csv` — ctx4096.
- `ds4-prof-fresh.{csv,log}` — perfil GPU por estágio (16 chunks + decode).
- `llama-bench-pp.md` — sweep sintético pp128/512/2048 × ub128/512.
- `llama-bench-pp128ub128-prof.log` e `llama-bench-pp2048-prof.log` —
  per-op ub128/ub512.
- `llama-cli-story-ctx4096-ub{512,128}.log` — operacional 83,3/140,6 t/s.
- `prefill-compare*.md` — tabelas geradas pela ferramenta.
- `island-*.log` — microbench de kernels (Q5/Q6 GDN, IQ2 grouped).
- `session-before.txt`, `dmesg-*` — preflight/pós-run.
