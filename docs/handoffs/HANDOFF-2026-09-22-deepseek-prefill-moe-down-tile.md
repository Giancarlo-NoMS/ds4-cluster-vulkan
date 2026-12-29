# HANDOFF — DeepSeek V4 prefill: Campanha E (rank 2, down Q8_K agrupado)

Data: 2026-09-22 (-03). Prompt de origem:
`docs/handoffs/PROMPT-2026-09-22-deepseek-prefill-next-phase.md` (§7, rank 2).
Escopo: single-node Vulkan (validação TP-EP no fim). Artefatos:
`docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/`
(`state-e/`, `state-e-fp32/`, `state-e-routes*/`, `e-dumps-*`, `e-logprobs-*`).

> Nota: o binário desta campanha foi reconstruído pelas campanhas F e G
> (par T8 e atenção tiled).  Os hashes abaixo são os do build da época; o
> estado atual a confiar está no `RESUME.md` e no handoff da campanha G.

## 1. Resultado

O down roteado Q2_K×Q8_K deixou de decodificar a linha de peso uma vez por
`(token, slot)` e passou a usar os **tiles expert-major TILE_M=4** que o par
já construía: um parcial fp32 por entrada + combine determinístico em ordem
de slot (`vk_moe_sum6_rowlist` modo 1). Bit-contract Q8_K preservado (mesma
aritmética inteira por entrada); só a ordem da redução float muda.

| Métrica (F1024, 1 chunk fresco) | denso | tile | ganho |
|---|---|---|---|
| kernel down (43 camadas) | 6 757,5 ms | 4 199,1 ms | **1,61×** |
| + combine determinístico | — | 50,1 ms | |
| estágio down total | 21,1% do wall | 14,4% | |
| soma dos histogramas TS | 32 061,7 ms | 29 557,3 ms | −2 504 ms |
| **E2E prefill (2 reps)** | 32,01 / 31,98 t/s | **34,64 / 34,68 t/s** | **+8,3%** |

Referências: FP32 denso 27,95 t/s; baseline pré-E 31,6 t/s (o default
single-node sai de ~31,6 para ~34,7 t/s, +9,7%). O down denso também
recebeu um ajuste bit-exato de geometria (NR0 4→8, 16 rows/WG):
167,1 → 157,2 ms (+1,2% E2E), mantido como fallback.

## 2. Implementação

- `vulkan/shaders/vk_moe_down_tile_q8k.comp` (novo): lê os descritores
  `tile_expert`/`tile_entry0`/`tile_count` do `vk_moe_tile_build`, decodifica
  cada bloco Q2_K uma vez por tile e computa o dot inteiro por entrada
  (mesmo lane→(ix,iq,ir,is), mesmo `dotPacked4x8`, mesmo
  `subgroupClusteredAdd(8)`), gravando `partial[entry][row]`. Grid
  `(ceil(out_dim/16), ntiles)`, 64 threads (NR0=8 × NSG=2).
- `ds4_vulkan.c` (ramo Q8K): aloca o scratch `[n_pairs][out_dim]` sob
  demanda, dispara o tile e o combine (`vk_moe_sum6_rowlist` modo 1, que
  soma em ordem de slot via `entry_of` e aplica o addend). Kill switch
  `DS4_VK_MOE_Q8K_DOWN_TILE=0` volta o sum6 denso.
- `vk_moe_sum6_q8k.comp`: NR0 4→8 (bit-exato) como fallback.

## 3. Contrato numérico medido

Dumps de fronteira F1024 (`frontier_001024.logits.json`):

| Par | max_abs | média | argmax | top8 |
|---|---|---|---|---|
| FP32 vs Q8K denso | 2,10 | 0,296 | = | 8/8 |
| FP32 vs Q8K tile | 5,02 | 0,696 | = | 8/8 |
| **Q8K denso vs Q8K tile** | 5,76 | 0,720 | **= (7117)** | **8/8** |

Estabilidade de rotas (`DS4_VK_ROUTE_HIST=1`, 43 camadas × 256 experts):

| Par | atribuições (token,slot) que mudaram |
|---|---|
| Q8K denso vs FP32 (desvio já promovido) | 4 072 |
| **Q8K tile vs Q8K denso (novo)** | **4 005** |
| Q8K denso vs denso (run anterior) | **0** (determinismo) |

O modelo é *knife-edge* nessa precisão: qualquer perturbação (~1e-7 do tile,
ou ~0,5% do Q8K) flipa ~4 000 empates de roteamento. O tile não introduz uma
classe nova de instabilidade — fica na mesma ordem do desvio Q8K-vs-FP32 já
aceito. Trajetória greedy 16 tokens temp 0 (`--dump-logprobs`): **16/16
tokens idênticos** entre tile e denso.

## 4. Gates

| Gate | Resultado |
|---|---|
| `DS4_VK_ALLOW_FULL_PARITY=1 tests/test_vulkan_parity` (tile ON) | 2002 checks, 0 falhas |
| `DS4_VK_MOE_ONLY=1 tests/test_vulkan_parity` | 96 checks, 0 falhas |
| `DS4_MB_M14_ONLY=1 DS4_MB_NT=1024 tests/test_vk_microbench` | sum6 denso 1,817e-04; pair T4 1,66×; coopmat ok |
| dumps/determinismo/trajetória | acima |

## 5. Estado a confiar (SHA-256 16)

| Arquivo | Hash |
|---|---|
| `ds4` | `b50676b241f960ef` |
| `ds4-bench` | `b12d2bf4a9128fd5` |
| `ds4.c` | `66fdfea9b8ad642a` |
| `ds4_vulkan.c` | `47d48dbb25db69e0` |
| `vk_moe_down_tile_q8k.comp` | `8670182c902653ec` |
| `vk_moe_down_tile_q8k.spv` | `6de1eb03a11cb1ab` |
| `vk_moe_sum6_q8k.comp` (NR0=8) | `bbe3530609e940d5` |
| `tests/test_vulkan_parity` | `c337feff6d5ace83` |
| `tests/test_vk_microbench` | `4904e0f87bc20b0c` |

Kill switches: `DS4_VK_MOE_Q8K_DOWN_TILE=0` (down denso),
`DS4_VK_MOE_Q8K=0` (par FP32). Binário sincronizado no worker
(10.10.10.2, `/root/ds4-cluster/ds4`, mesmo hash).

## 6. O que ficou aberto

- F4096 do caminho novo (headless; `queue-*-headless.queue`).
- Par TILE_M=8: os acumuladores `sumg/sumu[8][8]` estouram registradores;
  TILE_M=4 é o teto prático sem spill (não tentado).
- Tiny-row dedicado: tiles parciais desperdiçam ~2% das lanes no F1024 —
  abaixo do custo de um kernel extra.
- Validação TP-EP do shard com o tile: **52,31 t/s** no par 65/35 RDMA F1024
  Q8K (`/tmp/tp-run.sh tp-e-q8k-f1024 65 1 1024 timing`, worker
  10.10.10.2 com o mesmo binário `84c1774e42a4a8af`), contra 47,21 t/s da
  qualificação anterior (binário denso) — **+10,8%**, sem page-fault GPUVM
  e com o worker drenando (GTT pós-run ~54 MiB). O caminho FP32 do par não
  foi tocado por esta campanha.
