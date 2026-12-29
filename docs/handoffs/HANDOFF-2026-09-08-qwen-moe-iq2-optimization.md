# HANDOFF-2026-09-08 — Qwen routed-MoE IQ2_XS gate/up

Data: 2026-09-08  
Device: AMD Radeon 780M / RADV, GFX1103, Wave32  
Escopo: Qwen Vulkan prefill single-node

## 1. Decisão executiva

O IQ3_XXS rows4 foi promovido para o caminho normal de produção. O caminho
antigo continua disponível somente para diagnóstico/referência por
`DS4_QWEN_MOE_IQ3_ROWS4=0` (o nome antigo
`DS4_QWEN_EXPERIMENTAL_MOE_IQ3_ROWS4` continua aceito como alias quando o
nome novo não é definido).

O primeiro candidato current-format para IQ2_XS — aumentar o chunk interno do
shader agrupado de `MAXM=32` para `MAXM=64` — foi rejeitado antes de qualquer
integração. Nos tamanhos que chegaram a completar, o ganho foi somente
1,012–1,017x, abaixo do gate de 1,10x; em `M_e=48` houve ring timeout/reset
GFX1103. O shader candidato foi removido/revertido. Nenhuma mudança de modelo,
artifact, formato IQ2 ou caminho de execução foi integrada.

## 2. Autoridade de produção após a Fase A

Ambos os lados mantiveram:

- `DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1`;
- QSA batching default (`16 <= M <= 128`, múltiplos de 16; fallback antigo
  para decode/tails/hybrid);
- IQ2_XS agrupado F2 v2 atual;
- IQ4_NL down e shared/router sem alterações.

O default agora seleciona IQ3_XXS gate/up rows4 somente para o contrato IQ3
validado. Não há repack, cache residente, conversão de GGUF ou mudança de
decode.

O A/B de cinco pares da campanha anterior continua sendo a autoridade de
performance do mesmo código IQ3 rows4, agora sem opt-in:

| configuração | prefill médio | throughput médio | GPU médio |
|---|---:|---:|---:|
| IQ3 pair-rowlist (referência) | 5972,488 ms | 21,4316 tok/s | 5807,565 ms |
| IQ3 rows4 (novo default) | 5834,110 ms | 21,9399 tok/s | 5666,264 ms |

Ganho incremental: `+2,371879%` throughput e `-2,433054%` GPU. Em relação ao
baseline direto sem ssm_out WMMA/QSA batching (6582,190 ms, 19,4464 tok/s,
6410,421 ms), o ganho medido acumulado é `+12,822521%` throughput e
`-11,608546%` GPU.

## 3. Resultado da regressão de productionização IQ3

Os testes foram executados com Vulkan, `rc=0`, ssm_out WMMA ligado e QSA
batching ligado. Os logits foram comparados diretamente nos JSONs.

| workload | rows4 default | pair-rowlist forçado | `max_abs` / RMS | argmax |
|---|---:|---:|---:|---:|
| N=128, primeiro batch | 5662,642 ms GPU | 5802,146 ms GPU | 0 / 0 | 8029 / 8029 |
| N=240, batch M=128 | 5680,893 ms GPU | 5810,148 ms GPU | 0 / 0 | 8029 / 8029 |
| N=240, batch restante | 5560,330 ms GPU | 5689,678 ms GPU | 0 / 0 | 8029 / 8029 |
| greedy N=128, `-n8` | 5664,452 ms GPU | 5805,644 ms GPU | 0 / 0 | 8029 / 8029 |

A continuação gulosa foi idêntica nos dois logs: `generated=8` e texto
`need answer user's message. User`.
As repetições do novo default são determinísticas; a diferença histórica do
controle F32 não reapareceu como divergência de trajetória. Os snapshots de
kernel log não mostram GPUVM page fault, ring timeout, reset, device lost ou
ENOMEM novos na matriz de regressão. As mensagens antigas de
`VM memory stats ... when fini` são contabilização de teardown e não fault.

## 4. Decomposição IQ2_XS atual

No primeiro batch M=128 do novo default:

| estágio | chamadas | GPU ms | % GPU total |
|---|---:|---:|---:|
| routed MoE total | 48 | 2624,966 | 46,36% |
| gate/up total | 48 | 952,508 | 16,82% |
| **IQ2_XS gate/up** | **47** | **918,761** | **16,22%** |
| IQ3_XXS gate/up | 1 | 33,743 | 0,60% |
| IQ4_NL down | 48 | 814,430 | 14,38% |
| shared expert total | 48 | 568,286 | 10,04% |
| router | 48 | 281,830 | 4,98% |
| total GPU | — | 5662,642 | 100% |

O IQ2 é 96,46% do gate/up routed e permanece o maior consumidor individual.
Não foi adicionado timestamp por expert; fazê-lo mudaria o command stream.
O range agregado é, portanto, a autoridade de GPU time, e o microbench abaixo
é usado para caracterizar a escala por `M_e`.

## 5. Geometria e contrato matemático

As 47 camadas IQ2 usam, por expert:

```text
gate/up: [M_e, 2560] x [2560, 640]
weights: IQ2_XS, 74 bytes por bloco de 256 valores
activation: Q8_K, 292 bytes por bloco de 256 valores
output: FP32 [token][slot][640]
experts: 512, top-10, physical batch M=128
```

O rowlist é expert-major: `entries[e] = {token, slot, expert, 0}` e
`offsets[e:e+1]` delimitam as linhas do expert. As linhas são indiretas, não
contíguas por expert no input.

O shader atual é `vk_qwen_moe_grouped_iq2_xs`:

- local size 32, quatro linhas por workgroup (cluster de oito lanes);
- itera em blocos K de 256 e faz staging de um fragmento gate+up em ~2 KiB de
  LDS;
- lê a ativação Q8_K diretamente da memória global por entry;
- reutiliza o fragmento de peso dentro do chunk de entries (`MAXM=32`);
- reconstrói IQ2XS grid/sign/scales, executa `dotPacked4x8EXT`, reduz no
  subgrupo de oito lanes e aplica
  `f16(weight_d) * q8_d * float(block_sum)`, em ordem crescente de bloco,
  seguido de `* 0.125`.

Esse é o mesmo contrato de produção, sem quantização adicional ou
reassociação deliberada de FP32.

## 6. Distribuição real de `M_e`

Leitura de rowlist para o batch físico M=128 (48 camadas, 24576 invocações de
expert, 61440 linhas roteadas):

| bucket `M_e` | invocações | % invocações | linhas | % linhas |
|---|---:|---:|---:|---:|
| 0 | 19368 | 78,809% | 0 | 0% |
| 1–3 | 2523 | 10,266% | 4070 | 6,624% |
| 4–7 | 912 | 3,711% | 4784 | 7,786% |
| 8–15 | 717 | 2,917% | 7820 | 12,728% |
| 16–31 | 533 | 2,169% | 11820 | 19,238% |
| 32–63 | 324 | 1,318% | 13938 | 22,686% |
| 64+ | 199 | 0,810% | 19008 | 30,938% |

Assim, `M_e >= 16` cobre 72,861% das linhas (não 4,3% das invocações). Para
as 47 camadas IQ2 são 60160 linhas; a fração é a mesma dentro do erro de uma
camada IQ3. O GPU time por bucket não é diretamente separável sem alterar o
stream; a cobertura de tempo abaixo é explicitamente uma estimativa baseada no
microbench, não uma medição de estágio.

## 7. Microbench por `M_e` do kernel atual

`tests/test_qwen_vk_microbench` recebeu o modo
`DS4_QWEN_IQ2_GROUPED_ME_BENCH_ONLY=1`. Ele usa exatamente K=2560, N=640,
IQ2_XS/Q8_K, rowlist real e um expert sintético com o número indicado de
entries; não preenche/pad artificialmente um workload roteado. Foram feitas 5
warmups e 51 amostras limpas, com timestamps Vulkan por dispatch.

| `M_e` | p50 GPU ms | p95 GPU ms | GB/s efetivo* |
|---:|---:|---:|---:|
| 1 | 0,026490 | 0,049013 | 35,867 |
| 2 | 0,044044 | 0,044444 | 21,639 |
| 4 | 0,080994 | 0,082156 | 11,839 |
| 8 | 0,157259 | 0,157499 | 6,172 |
| 16 | 0,307584 | 0,307905 | 3,231 |
| 24 | 0,457750 | 0,458150 | 2,222 |
| 32 | 0,608837 | 0,609718 | 1,709 |
| 48 | 0,911131 | 0,911572 | 1,193 |
| 64 | 1,211502 | 1,212945 | 0,936 |
| 96 | 1,816772 | 1,817894 | 0,676 |
| 128 | 2,418515 | 2,419998 | 0,546 |

\*Inclui os 947200 bytes gate+up e a ativação Q8_K da forma usada pelo
probe; é uma métrica de escala, não bandwidth físico isolado.

O custo é praticamente linear em rows após o pequeno custo fixo. Isso é
compatível com o fragmento de peso já sendo reutilizado por chunk; aumentar
apenas o número de entries por chunk não transforma a operação em uma GEMM
densa.

## 8. ACO/ISA do caminho atual

Captura final RADV/ACO do pipeline real
`QWEN_MOE_GROUPED_IQ2_XS_ME_PROFILE`:

| recurso | valor |
|---|---:|
| subgroup | Wave32 |
| SGPR / VGPR | 108 / 64 |
| LDS | 2048 B/workgroup |
| scratch / spills | 0 / 0 |
| subgroups por SIMD | 16 |
| código | 11572 B |
| instruções | 1987 |
| VMEM / SMEM | 118 / 10 |
| VALU / SALU / VOPD | 1080 / 204 / 29 |

O assembly mostra `v_dot4_i32_iu8`, bitfield extracts (`v_bfe_u32`),
permutations (`v_perm_b32`) e a sequência de LDS usada para o fragmento de
peso. Não há `v_wmma_*`; este ramo não é WMMA.

## 9. Candidato current-format e threshold sweep

O candidato isolado foi uma especialização do mesmo shader com `MAXM=64`,
mantendo IQ2 bytes, Q8_K, layout, decode e redução. A ideia era reduzir
barreiras/init de chunks para os experts grandes, sem trocar formato.

Cobertura de linhas estimada para um scheduler híbrido (limiar `T`, caminho
especializado para `M_e >= T`):

| T | % linhas cobertas | % invocações totais |
|---:|---:|---:|
| 8 | 85,59% | 7,21% |
| 16 | 72,86% | 4,30% |
| 32 | 53,62% | 2,13% |
| 64 | 30,94% | 0,81% |

Uma extrapolação row-proportional daria cobertura alta para T=16, mas não é
autoridade: o custo contém decode/controle por linha e o range real mistura
todos os experts. Pelo microbench, um candidato teria de reduzir pelo menos
~3,7% do total para obter 1,3x no IQ2, e ~5,4% para 1,5x; não há sinal disso.

### Resultado do hard gate

No probe exploratório, antes do primeiro tamanho que falhou:

| `M_e` | base p50 | `MAXM=64` p50 | razão |
|---:|---:|---:|---:|
| 1 | 0,026370 | 0,025929 | 1,0170x |
| 2 | 0,044244 | 0,043723 | 1,0119x |
| 4 | 0,082236 | 0,081234 | 1,0123x |
| 8 | 0,157379 | 0,155415 | 1,0126x |
| 16 | 0,307584 | 0,303737 | 1,0127x |
| 24 | 0,457790 | 0,452059 | 1,0127x |
| 32 | 0,608115 | 0,600381 | 1,0129x |

Esses números são apenas diagnóstico: a mesma execução posteriormente falhou
em `M_e=48`, logo o processo inteiro é inválido como evidência de performance.
O candidato causou `ring gfx_0.0.0 timeout`, coredump e reset em 15:33:20. O
shader foi imediatamente revertido para `MAXM=32`; nenhuma variante MAXM64 foi
retida ou chamada pelo modelo.

Portanto, mesmo desconsiderando o reset, o maior ganho observado (1,017x) fica
abaixo do hard stop de 1,10x. Não houve integração híbrida, criação de flag,
repack, A/B de modelo ou cinco-pares para esse candidato.

## 10. Gate numérico e validade

O perfil limpo do caminho atual completou `rc=0`, todos os 11 tamanhos,
outputs finitos e sem delta de kernel log após o último run. A tentativa
MAXM64 não é autoridade numérica/performance por causa do reset; os outputs
M=1..32 que chegaram a ser comparados tinham `max_abs=0`, mas isso não supera
o requisito de estabilidade.

Como o candidato morreu no microbench, os gates de selected IDs, gate/up real,
SwiGLU, camada, logits e greedy não foram executados — corretamente, para não
integrar uma variante perdedora/fault-prone.

## 11. Perfil ACO/recursos do candidato

Não existe uma captura ACO candidata considerada autoridade: a variante foi
rejeitada no primeiro hard gate e removida após o reset. A captura ACO
persistida neste handoff é somente a do pipeline atual; o dump de tentativa,
se necessário para investigação do driver, não deve ser usado para promoção.

## 12. Perfil GPU da autoridade final

Após a promoção IQ3, no N=128 default, os controles de regressão ficaram:

| estágio | GPU ms |
| total | 5662,642 |
| routed MoE | 2624,966 |
| IQ2 gate/up | 918,761 |
| IQ3 gate/up | 33,743 |
| IQ4 down | 814,430 |
| router | 281,830 |
| shared total | 568,286 |
| QSA batched total | 759,904 |
| GDN ssm_out | 306,986 |
| GDN ssm_out WMMA body | 304,465 |

O número IQ2 segue reconciliado com os 47 calls e 16,22% do total. Não existe
delta pós-integração porque o candidato não passou.

## 13. Performance A/B do modelo IQ2

Não executado por decisão de hard stop. O controle novo para qualquer futura
A/B já está definido: ssm_out WMMA ON + QSA batching ON + IQ3 rows4 default.
O candidato MAXM64 não foi integrado, não tem flag de runtime e não pode ser
comparado em cinco pares.

## 14. Ganhos incremental e acumulado

O ganho IQ3 já congelado permanece `+2,371879%` incremental sobre a autoridade
pré-IQ3 e `+12,822521%` acumulado de throughput sobre o baseline direto antigo
(medição de cinco pares da campanha anterior). O IQ2 current-format não
adiciona ganho medido; sua contribuição nesta campanha é zero.

## 15. Custo de memória/load-time

IQ3 rows4: zero bytes residentes adicionais, zero repack/load conversion e
zero alteração do GGUF. O benchmark IQ2 usa apenas pesos/ativação sintéticos
temporários; não criou cache nem mudou memória do modelo. O candidato rejeitado
não deixou artefato residente.

## 16. Diagnóstico do gargalo

O gargalo IQ2 é decode/VALU + trabalho de dot por linha, com peso já amortizado
por fragmento nos chunks atuais. ACO confirma 1080 VALU contra 118 VMEM, sem
spills, e o tempo cresce quase linearmente com `M_e`. A distribuição mostra
muitas linhas em experts grandes, mas não há benefício suficiente em aumentar
somente o chunk; o reset em M=48 também torna essa direção insegura no
compilador/driver atual.

## 17. Decisão de promoção/rejeição

- IQ3 rows4: **PROMOVIDO** como default Qwen prefill, com fallback explícito.
- IQ2 `MAXM=64`/large-M current-format: **REJEITADO**; abaixo de 1,10x e
  fault/reset.
- IQ2 grouped `MAXM=32`: **MANTIDO** como autoridade de produção.
- Nenhuma mudança de qualidade, formato, artifact ou decode.

## 18. Única próxima recomendação

Executar uma campanha separada de representação/layout específica para
GFX1103 no IQ2_XS (comparar IQ2_XS atual contra um tile packed simples/Q4-like
ou layout inteiro amigável a dot4), com gate de reconstrução, logits,
continuação gulosa e qualidade explícita; não reutilizar nem reabrir o
`MAXM=64` rejeitado neste handoff.

Artefatos: `docs/handoffs/artifacts/qwen-moe-iq2-optimization-20260908/`.
