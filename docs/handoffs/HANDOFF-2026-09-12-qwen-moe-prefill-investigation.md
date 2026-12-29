# HANDOFF — 2026-09-12b — Qwen prefill P1: investigação do MoE e large batch

Status: **investigação encerrada, nenhuma promoção nova.**  O P0 (token-tiled
Q5/Q6) está promovido; este handoff registra o que foi medido no caminho do
MoE roteado e do batch grande, incluindo um candidato rejeitado.

## 1. Onde o tempo está agora (story ctx2048, chunk 128, default)

Perfil coarse GPU (ms por chunk de 128), após o P0:

| estágio | ms | % |
|---|---:|---:|
| `batch_moe` (roteado + shared + router) | 1723.7 | 57.7% |
| `batch_attn_qsa` (proj + atenção + indexer) | 459.6 | 15.4% |
| `batch_attn_gdn` | 531.2 | 17.8% |
| `batch_hc_attn` + `batch_hc_ffn` | 247.4 | 8.3% |
| TOTAL do chunk | ~2986 | 100% |

Sub-estágios: `moe_gate_up` 781.9 (IQ2_XS 748.1 em 47 camadas),
`moe_down_matmul` 764.3 (IQ4_NL), router 83.7, shared 76.5; `gdn_ssm_out`
131.1; `qsa_batched_attention` 203.5; `qsa_batched_proj` 183.9.

## 2. Batch grande (FULLCHUNK) com o P0

Medições com `DS4_QWEN_EXPERIMENTAL_FULLCHUNK=1 DS4_QWEN_FULLCHUNK_CHUNK=1024`
(segmentação de 4 camadas por CB, sem fault):

| cenário | chunk 128 | chunk 1024 |
|---|---:|---:|
| story ctx2048 | 35.79 t/s | 37.09 t/s (+3.6%) |
| story ctx4096 | 35.63 t/s | **39.84 t/s (+11.8%)** |

O ganho é menor do que a amortização de peso do MoE sugere porque, no chunk
1024, **o gargalo passa a ser o host**: o total de parede por chunk de 1024
tokens é ~23,3 s enquanto os estágios GPU somam ~1,8 s; o perfil coarse de
GPU estoura o pool de timestamps (`pairs=65535, unavailable=1`) e o
histograma `DS4_VK_TS` fica incompleto. O suspeito principal é o loop
por-token da QSA (seleção + atenção ordernada gravadas por token no host,
12288 visitas por chunk de 1024), coerente com `vk submit gaps` de dezenas
de ms.  O FC1024 não deve ser promovido antes de (a) corrigir esse caminho
host e (b) resolver o fault P1 de continuação pós-2048 (inalterado).

## 3. Candidato rejeitado: grouped IQ4_NL R16

`vulkan/shaders/vk_qwen_moe_grouped_iq4_nl_r16.comp` cobre 16 linhas de
saída por workgroup (4 por cluster), decodifica o slice 16×K do expert para
LDS uma vez e roda o loop de entradas sem barreiras por bloco.  Opt-in por
`DS4_QWEN_MOE_IQ4_ROWS16=1`.

- **Correto**: trajetória ctx128 byte-idêntica; `down_slots`/`partials` no
  mesmo layout; zero fault.
- **Rejeitado por performance**: `batch_moe_down_matmul` 764 → **2547 ms**
  (3,3× mais lento); prefill 35.8 → 24.3 t/s no perfil.  Causa provável: o
  slice decodificado (16×20×8 uints = 16 KB + acc/d ≈ 20 KB de LDS) derruba
  a ocupação por CU, e o trabalho serial por WG cresce 4×.  O kernel
  production usa ~1 KB de LDS e ocupa muitas WGs; para m≈2,5 entradas por
  expert a latência de dispatch é o trade-off dominante.

Conclusão: o grouped IQ4 de produção (por bloco, 4 linhas) continua sendo o
melhor desenho para o regime de poucas linhas por expert.  Um redesenho
precisa manter LDS pequeno (sem decodificar K inteiro) e ainda assim
amortizar a barreira — por exemplo, staging por bloco com 8–16 linhas e
barreiras a cada 2+ blocos.

## 3.1 WMMA no denso Q5: barreira-reduzido v2 (medido, não promovido)

A pedido da sessão, o caminho WMMA Q5 existente
(`vk_qwen_int8_wmma_fused_q5_k_q8_k.comp`) foi reescrito como v2
(`..._v2.comp`, opt-in `DS4_QWEN_WMMA_Q5_V2=1`): em vez de guardar cada
parcial K=16 em `partial` e acumular em `group_dot` com ~32 barreiras por
bloco, a v2 mantém os dois K=16 no acumulador coopmat (soma inteira exata),
guarda uma tile int32 por grupo em LDS e aplica a árvore exata
`((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7))` no epílogo — 3 barreiras por bloco.

Ilha `tests/test_qwen_int8_wmma_q5` (K=2560, N=10240), candidato v2 vs
produção (que agora é o token-tiled dot4 do P0):

| M | produção p50 ms | WMMA v2 p50 ms | razão | correção |
|---:|---:|---:|---:|---|
| 16 | 0.727 | 2.617 | 0.28× | max_abs 0 vs prod e vs CPU |
| 32 | 1.467 | 5.187 | 0.28× | 0 |
| 64 | 2.599 | 9.989 | 0.26× | 0 |
| 128 | 4.941 | 19.529 | **0.25×** | 0 |

A v2 é **bit-exata** (a árvore DPP `v_add_f32_dpp quad_perm[1,0,3,2]` →
`quad_perm:[2,3,0,1]` → `row_half_mirror` foi confirmada na captura ACO do
kernel de produção e replicada), mas continua 4× mais lenta que o dot4
token-tiled.  Causa: o epílogo do WMMA precisa de ~64 cargas globais de
metadados (`scale`/`minv`/`d`/`dmin`) por lane por bloco para 8 saídas,
enquanto o toktile hoista o decode do peso e o xsum e os reusa por 32
tokens.  Conclusão: para o contrato Q5 afim exato, o WMMA de 16×16 tiles
não paga; o dot4 com reuso de token é o desenho certo.  A v2 fica como
variante opt-in validada (prova da árvore) e o default segue o toktile.

## 4. Leitura do MoE de produção

- Grid do down: `(out_dim/4, 512 experts)` = 327.680 WGs por camada; cada WG
  cobre 4 linhas, ~2,5 entradas (top-10 em M=128) e paga 20 blocos × 2
  barreiras.  O gargalo é dispatch/latência, não FLOP nem DRAM: o corpo de
  expert (~1,87 MB) é lido uma vez por camada pelos WGs agrupados
  (~45 GB por chunk de 128 em 47 camadas → piso de ~450 ms a 100 GB/s, e o
  estágio mede 1540 ms).
- Gate/up: 160 WGs por expert (mid=640/4) + o híbrido decode-reuse para
  experts com m ≥ 16 (quase nenhum em M=128, todos em M≥512).
- Próximos passos concretos, em ordem:
  1. **QSA atenção batched** (203 ms por chunk; ~17 ms/camada contra
     ~0,6 ms/camada do `FLASH_ATTN_EXT` do llama.cpp no mesmo ctx).
  2. **QSA host loop** para destravar o chunk grande (item 2).
  3. **Staging MoE com LDS pequeno** para reduzir barreiras sem perder
     ocupação (item 3).
  4. Router F32 (83,7 ms; 12,6× atrás no mesmo M) e HC (247 ms).

## 5. Controles e artefatos

- `DS4_QWEN_MOE_IQ4_ROWS16=0` desliga o candidato R16 (default é off).
- Logs: `docs/audits/artifacts/qwen-prefill-20260912/`:
  `ds4-toktile-fc1024-ctx{2048,4096}.{csv,log}`,
  `ds4-fc1024-ts*.log` (histograma e gaps de submit),
  `ds4-iq4r16-prof.{csv,log}`, `smoke-iq4r16-ctx128.log`,
  `ds4-toktile56-prof.log` (perfil de referência do P0).
- Nenhum fault de GPU em toda a campanha; máquina deixada limpa.
