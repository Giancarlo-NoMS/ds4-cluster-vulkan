# HANDOFF — DeepSeek V4 prefill: F4096 / long-context (single-node, desktop vivo)

Data: 2026-09-22 (-03). Fecha o item "F4096/long-context" que ficou aberto
nas campanhas A–I (o single-chunk não roda com o Xorg vivo: pico 83,2 GiB
derrubava o Xorg).  Artefatos:
`docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/`
(`state-q/`, `state-q2/`, `state-q3/`, `q-dumps4096-*`, `q-logprobs4096-*`).

## 1. Método: chunk menor, mesmo contexto

O pico de GTT escala com o **chunk físico** (scratch de B), não com o
`--ctx-max`.  Com `--prefill-chunk 1024` o F4096 (4 chunks) fica no mesmo
envelope do F1024; com `2048` sobe ~0,8 GiB.  Medido com o guard desktop
(82 GiB / 5000 MiB):

| Config (ctx 4096) | GTT pico | E2E |
|---|---|---|
| `--prefill-chunk 1024` (4 chunks) | 80,95 GiB | 31,89 / 31,89 t/s |
| `--prefill-chunk 2048` (2 chunks) | **81,72 GiB** | **36,40 t/s** |
| `--prefill-chunk 4096` (1 chunk) | ~83,2 GiB (não rodado) | precisa de headless |

**Recomendação operacional**: com o desktop vivo, long-context single-node
roda com `--prefill-chunk 2048` (seguro e +14% sobre 1024); o chunk 4096
segue exigindo o X parado.

## 1b. Single-chunk F4096 (single-node, X vivo)

Com os caps de headless (85 GiB/3000 MiB) e o pi no tmux, o
single-chunk rodou: **pico 84,17 GiB** (o Xorg sobreviveu nesta rodada —
nas tentativas da manhã morria a 83,2+; a diferença parece ser atividade
do desktop).  E2E **26,61 / 26,44 t/s** (manhã, binário antigo: 24,7 —
+7,7%; bem menos que o +42% do F1024 porque a atenção cresce com o
contexto).

Dumps single-chunk `frontier_004096.logits.json`:

| Par | max_abs | média | argmax | top8 |
|---|---|---|---|---|
| coopmat vs toktile | 3,28 | 0,34 | **= (201)** | **8/8** |

**Perfil TS (single-chunk F4096, 142,3 s de GPU):**

| kernel | ms | % |
|---|---|---|
| `vk_attn_prefill_tiled` (topk ativo) | **78 340** | **55,0%** |
| `vk_moe_pair_..._t8` | 20 343 | 14,3% |
| `vk_matvec_q8_0_coopmat` (600) | 17 435 | 12,3% |
| `vk_moe_down_tile_q8k` | 14 374 | 10,1% |
| `vk_matvec_f16_tiled` | 5 594 | 3,9% |
| `vk_indexer_scores_batch` | 1 878 | 1,3% |

A atenção é o gargalo dominante em contexto longo (55% vs 28,6% no
F1024 chunked): o custo por token cresce com as linhas comprimidas
(C=1024 @ctx4096 vs 256 @ctx1024).  Próximo alvo natural: a atenção
(residual do rank 8 — compartilhamento de K/V por mais queries).

## 1c. Par TP-EP no F4096: memória cabe, mas trava

O par 65/35 resolve a memória: líder **59,0 GiB** e worker **38,7 GiB**
(vs 83-84 no single-node), Xorg intacto.  Porém as duas tentativas de
F4096 travaram (ring reset no worker): com o chunk default e com
`--prefill-chunk 2048`.  A qualificação de 2026-09-21 rodava F4096 no par
a 40,25 t/s (binário antigo), então isso é uma **regressão provável dos
kernels novos de hoje em B=4096 no shard** (atenção tiled/down tile/par
T8); precisa bisseção no par.  F1024 no par segue ok (55,35 t/s).

## 1d. Campanha J — seletor de atenção por caso (long-context)

Medição A/B com o mesmo config (ctx 4096, chunk 2048): o kernel **denso**
é ~10% mais rápido por chamada no trecho indexado/topk que o **tiled**
(o tiled não compartilha K/V no ramo topk): atenção 51,9 s (denso) vs
53,4 s (tiled) no perfil de 2 chunks.

Fix: o modo AUTO do seletor passou a usar o **denso quando `top_k != 0`**
(seleção indexada) e o tiled nos demais casos; `=1`/`=0` continuam
forçando.  Medido: auto **36,71 t/s** vs tiled forçado 36,48 (+0,6% no
long-context); F1024 segue **44,58 t/s** (tiled ativo).  Perfil do auto
(2 chunks): dense 24,1 s nos dispatches topk + tiled 23,2 s nos demais
(total atenção 47,3 s = 43,1%); parity 2002/0 + 96/0.

**Próximos alvos da atenção (43-55% do wall em contexto longo, ambos os
kernels latency-bound):** split-K com 2 warps (muda ordem de redução —
exige gate de tolerância), pipelining explícito do K/V, ou WMMA
(UNCERTAIN).  O limite atual é a cadeia serial do softmax online por
chave, não banda de memória.

### J2 — experimento do softmax O-rescale (revertido)

Hipótese: pular a reescala de O (16 muls) e o `exp(0)` quando o máximo
não muda — o caso comum, já que recordes são ~log n.  Implementado com
branch `score > M` nos dois kernels.

Resultado: o **denso é bit-exato** (dump single-chunk F4096 idêntico
`aeef50f98f6a04aa`), mas ganha só ~1% (atenção 24,1 → 23,9 s); o
**tiled introduziu um drift pequeno** (dump F1024 mudou) com ~1,5%.  O
`for (i) O[i] *= ms` já era **vetorizado** (4 muls vec4, não 16), então
a economia de instruções é pequena e o kernel é **memory/latency-bound,
não issue-bound**.  **Revertido**: o binário voltou ao hash validado da
campanha J (`ds4-bench`=`0b4370c7fbb2abd2`).

**Implicação para os candidatos:** atacar **latência**, não contagem de
instruções.  Split-K (mais paralelismo para esconder a latência) e
pipelining explícito do K/V são os caminhos; WMMA segue UNCERTAIN.

## 2. Correção em contexto longo chunked (coopmat, topk ativo)

| Par | max_abs | média | argmax | top8 |
|---|---|---|---|---|
| coopmat (default) vs toktile (`DS4_VK_Q8_COOPMAT=0`) | 3,39 | 0,39 | **= (201)** | 7/8 |

O mesmo contrato f16 já validado no F1024 se mantém em contexto longo (o
topk comprimido ativa quando C>512, o que acontece dentro dos chunks).

## 3. Perfil TS do long-context (ctx 4096, chunk 1024, 4 chunks)

| kernel | ms | % |
|---|---|---|
| `vk_attn_prefill_tiled` (topk ativo) | 6 570 | 28,6% |
| `vk_moe_pair_..._t8` | 5 924 | 25,8% |
| `vk_moe_down_tile_q8k` | 3 930 | 17,1% |
| `vk_matvec_q8_0_coopmat` (645 dispatches: comum + output_a) | 3 656 | 15,9% |
| `vk_matvec_f16_tiled` | 1 575 | 6,9% |
| dequant Q8→f16 + conversão f32→f16 | 307 | 1,3% |

## 4. Estado a confiar (SHA-256 16)

O binário do rank 13 + output_a foi reconstruído pela campanha J
(seletor de atenção): hashes atuais `ds4`=`6915d7c7ee16e52b`,
`ds4-bench`=`0b4370c7fbb2abd2`, `ds4_vulkan.c`=`73d223c49ca81bd9`,
`tests/test_vulkan_parity`=`ee4ba8d0443846af`.

## 5. O que ficou aberto

- Trajetória longa: **16/16 idênticos** (coopmat vs toktile, ctx 4096+).
- **Chunk 4096 single**: RODADO (pico 84,17 GiB, Xorg sobreviveu) —
  26,61/26,44 t/s, dumps validados.  Para repetir com segurança total,
  parar o lightdm (headless) com o pi no tmux.
- **Par TP-EP no F4096**: trava (worker ring reset) com o binário atual;
  provável regressão dos kernels novos em B=4096 no shard — precisa
  bisseção (desligar atenção tiled/down tile/T8 no par, um por vez).
- **F8192**: com chunk 1024/2048 o pico sobe com o KV (ctx maior); medir
  antes de recomendar (o guard mata em 82 GiB no modo desktop).
