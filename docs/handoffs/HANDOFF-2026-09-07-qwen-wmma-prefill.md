# HANDOFF — 2026-09-07 — Qwen single-node RDNA3 WMMA prefill

## Estado e veredito

O runtime Radeon 780M/RADV atual suporta e executa corretamente a instrução
RDNA3 WMMA para `FP16 x FP16 -> FP32`, no escopo de subgroup. O microbench
isolado passou correção, e a captura final ACO contém
`v_wmma_f32_16x16x16_f16`.

Um único caminho real de prefill foi integrado como experimento opt-in:

```text
shared expert down: Q8_0 [out=2560][in=640]
              -> FP16 [640][2560] transposto
              -> FP16 activation [tokens][640]
              -> WMMA FP16 x FP16 -> FP32
```

Ele foi rejeitado para promoção. O kernel isolado é mais rápido, mas a
conversão F32→FP16 e a dequantização Q8_0 não compensam o custo no modelo; mais
importante, uma diferença de apenas ~`2.9e-4` no primeiro layer acumula até
`max_abs=2.0063` nos logits e muda o argmax. O default continua sendo o
caminho Q8_0/FMA existente; o knob WMMA permanece desligado.

Assim, o resultado correto desta campanha é: **WMMA funciona no hardware e no
compilador, mas ainda não existe uma promoção WMMA aceitável para este artefato
Qwen**. Não há fundamento para declarar 27–28 t/s.

## 1. Escopo e regra de validade

Escopo efetivamente usado: Qwen3.8-Flash-Next, uma Radeon 780M, prefill
single-node. Não foram alterados TP-EP, RDMA, DeepSeek, kernels de decode,
formato IQ4_NL/Q4_0, quantização do modelo, artefato GGUF ou MTP.

Cada execução de autoridade teve snapshot do kernel antes e depois. Uma
execução só foi tratada como evidência de performance quando tinha:

```text
rc=0
output/correção PASS
delta page fault=0
delta ring gfx timeout=0
delta GPU reset=0
delta ENOMEM/VK_ERROR_DEVICE_LOST/command-submission=0
GPU-only executor ativo
workload completo
```

Os contadores absolutos ainda mostram mensagens antigas (`ring=1`, `reset=1`,
e duas ocorrências no grupo ENOMEM/device-lost/command-submission); eles eram
iguais antes e depois. A autoridade é o delta, sempre zero nos runs limpos.

Os snapshots estão em `artifacts/qwen-wmma-20260907/`. O contador Btrfs
`corruption_errs=174` também permaneceu inalterado antes/depois dos perfis;
isso é um risco secundário de armazenamento que continua documentado no
handoff P1 e não deve ser confundido com uma validação positiva do throughput.

## 2. GPU, driver e artefato

Fonte: [runtime-identity.txt](artifacts/qwen-wmma-20260907/runtime-identity.txt).

| Item | Valor |
|---|---|
| GPU | AMD Radeon 780M Graphics (RADV PHOENIX) |
| vendor/device | `0x1002 / 0x15bf` |
| tipo | integrated GPU |
| Vulkan instance | 1.4.350 |
| device API | 1.4.348 |
| driver | RADV, Mesa `26.1.3-arch3.1` |
| kernel | Linux `7.1.2-3-cachyos` |
| modelo | Qwen3.8-Flash-Next UD-Q2_K_XL, 3 shards, 73.45 GiB no arquivo |
| modelo carregado na arena | 46.62 GiB |
| prompt | `ds4-p1-logs/prefill_prompt.txt`, 57,391 bytes |
| clocks observados via sysfs após os runs | SCLK 3200 MHz, MCLK 4000 MHz |

O último par A/B não teve telemetria de clock por amostra; os clocks acima são
estado observado no dispositivo, não uma média de toda a execução.

## 3. Propriedades cooperative-matrix do runtime atual

O probe chama `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` no dispositivo
real. Foram expostas 14 propriedades, todas `M=N=K=16`, escopo
`SUBGROUP(3)`:

| índice | A | B | C/accumulator | result | saturating |
|---:|---|---|---|---|---:|
| 0 | UINT8 | UINT8 | UINT32 | UINT32 | 0 |
| 1 | UINT8 | UINT8 | SINT32 | SINT32 | 0 |
| 2 | UINT8 | UINT8 | SINT32 | SINT32 | 1 |
| 3 | UINT8 | SINT8 | UINT32 | UINT32 | 0 |
| 4 | UINT8 | SINT8 | SINT32 | SINT32 | 0 |
| 5 | UINT8 | SINT8 | SINT32 | SINT32 | 1 |
| 6 | SINT8 | UINT8 | UINT32 | UINT32 | 0 |
| 7 | SINT8 | UINT8 | SINT32 | SINT32 | 0 |
| 8 | SINT8 | UINT8 | SINT32 | SINT32 | 1 |
| 9 | SINT8 | SINT8 | UINT32 | UINT32 | 0 |
| 10 | SINT8 | SINT8 | SINT32 | SINT32 | 0 |
| 11 | SINT8 | SINT8 | SINT32 | SINT32 | 1 |
| 12 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | 0 |
| 13 | FLOAT16 | FLOAT16 | FLOAT32 | FLOAT32 | 0 |

A propriedade usada é a de índice 13. O dump completo está em
[microbench-final-current.log](artifacts/qwen-wmma-20260907/microbench-final-current.log).

## 4. Microbench seguro

Foram isolados dois shaders com a mesma geometria row-major e buffers
padded:

* FMA: 32 lanes, tiles 16×16 em LDS FP32, FMA escalar, acumulação FP32.
* WMMA: `coopmat<float16_t, subgroup, 16,16>` para A/B e acumulador/result
  FP32.
* A, B e C são alocações persistentes; o host zera padding, faz um submit por
  amostra e espera o submit antes da leitura.
* O probe calcula referência CPU analítica para matrizes conhecidas, compara
  FMA e WMMA antes de aceitar a medição e executa cinco repetições.
* Foram usados M `16,17,32,33,64,65,128,129,256,257,512,1024`, além de
  `M=128,N=2560,K=640`, `M=128,N=10240,K=2560` e
  `M=128,N=2560,K=10240`.

O harness não abre o modelo e não toca decode, TP, RDMA ou DeepSeek.

## 5. Correção do FMA e WMMA

Todos os 15 shapes passaram a referência CPU com a tolerância escalada
`2e-4 * (1 + abs(reference))`. Nos shapes hidden, o erro WMMA representativo
foi `max_abs=2.86102295e-4`, `max_rel=1.14440918e-5` e RMS aproximadamente
`2.7e-5`; FMA teve erro zero contra a referência construída.

O caso mais próximo do alvo real, `M=128,N=2560,K=640`, passou com
`max_abs=8.39233398e-5` e RMS aproximadamente `6.80e-6`. O resultado final do
harness foi `WMMA_RESULT PASS shapes=15 max_m=1024 reps=5`.

O log atual é [microbench-final-current.log](artifacts/qwen-wmma-20260907/microbench-final-current.log).

## 6. Performance FMA versus WMMA

Medições abaixo são cinco repetições limpas do harness sintético; não são
throughput do modelo inteiro.

| caso | M×N×K | utilização por padding | FMA p50 (ms) | WMMA p50 (ms) | speedup |
|---|---:|---:|---:|---:|---:|
| hidden | 16×2560×2560 | 100% | 0.534 | 0.173 | 3.08× |
| hidden | 128×2560×2560 | 100% | 3.628 | 1.914 | 1.90× |
| hidden | 256×2560×2560 | 100% | 7.188 | 4.472 | 1.61× |
| hidden | 512×2560×2560 | 100% | 14.354 | 9.387 | 1.53× |
| hidden | 1024×2560×2560 | 100% | 28.656 | 19.233 | 1.49× |
| shared down | 128×2560×640 | 100% | 0.941 | 0.259 | 3.63× |
| shared gate/up | 128×10240×2560 | 100% | 14.477 | 9.307 | 1.56× |
| shared down-like | 128×2560×10240 | 100% | 14.571 | 10.698 | 1.36× |

Nos shapes de borda a utilização caiu para 53.12% em M=17, 68.75% em M=33,
81.25% em M=65, 89.58% em M=129 e 94.49% em M=257; os resultados passaram,
mas mostram o custo do padding.

## 7. ACO ISA final e recursos

A captura foi feita com `DS4_VK_DUMP_DIR` absoluto depois de o pipeline ser
executado no runtime. O artefato é
[qwen_wmma_coopmat...Assembly.txt](artifacts/qwen-wmma-20260907/isa-m16/qwen_wmma_coopmat_0000000000000000_exec0.Assembly.txt).

Evidência decisiva, linha 192:

```text
v_wmma_f32_16x16x16_f16 v[0:7], v[48:55], v[56:63], v[0:7]
```

Não foi usada a presença de `CooperativeMatrix` no GLSL/SPIR-V como prova.

| recurso ACO | FMA | WMMA |
|---|---:|---:|
| SGPR | 108 | 108 |
| VGPR | 64 | 64 |
| spill SGPR/VGPR | 0 / 0 | 0 / 0 |
| LDS | 2048 B | 0 B |
| scratch | 0 B | 0 B |
| wave | 32 | 32 |
| subgroups/SIMD reportados pelo ACO | 16 | 16 |
| instruções | 829 | 296 |
| VMEM | 24 | 26 |
| VALU | 445 | 167 |
| SALU | 21 | 54 |
| VOPD | 8 | 4 |

Os stats completos estão em
[qwen_wmma_coopmat...stats.txt](artifacts/qwen-wmma-20260907/isa-m16/qwen_wmma_coopmat_0000000000000000_exec0.stats.txt)
e [qwen_wmma_fma...stats.txt](artifacts/qwen-wmma-20260907/isa-m16/qwen_wmma_fma_0000000000000000_exec0.stats.txt).
`subgroups/SIMD=16` é a ocupação máxima reportada pela captura ACO; não foi
obtido um contador de ocupação independente do runtime.

## 8. Perfil Qwen pós-fix, baixa perturbação

O perfil usou `DS4_QWEN_PROFILE=1` e contagem de dispatches, sem
`DS4_VK_TS=1`. Portanto, tempos por estágio abaixo são tempo de gravação no
host e não tempo de execução GPU; eles servem para ranking e volume de
dispatches, não para somar milissegundos de GPU.

| prompt lógico | prefill válido do baseline | lotes físicos | observação |
|---:|---:|---:|---|
| 128 | 13.71 t/s | 1×128 | 38,949 dispatches / 33,957 barreiras |
| 512 | 14.42 t/s | 4×128 | estável; 8.36–9.81 s por lote host-profile |
| 2048 | 13.99 t/s | 16×128 | estável; segmentação é mecanismo de segurança |

No N=128, o primeiro lote completou em 9,314.04 ms no relógio do host, com
38,949 dispatches e 33,957 barreiras. O ranking de gravação foi:

| estágio | ocorrências | host ms | dispatches |
|---|---:|---:|---:|
| batch attention QSA | 12 | 18.90 | 36,864 |
| QSA projections | 1,536 | 6.80 | 16,896 |
| QSA indexer | 1,536 | 4.32 | 9,216 |
| QSA select | 1,536 | 3.85 | 3,072 |
| QSA out | 1,536 | 1.92 | 4,608 |
| QSA scorer/attention | 1,536 | 0.96 | 3,072 |
| batch MoE | 48 | 0.41 | 768 |
| batch GDN | 36 | 0.25 | 431 |
| HC attention | 48 | 0.18 | 384 |
| HC FFN | 48 | 0.14 | 384 |

Os perfis estão em [qwen-profile-n128.log](artifacts/qwen-wmma-20260907/qwen-profile-n128.log),
[qwen-profile-n512.log](artifacts/qwen-wmma-20260907/qwen-profile-n512.log) e
[qwen-profile-n2048.log](artifacts/qwen-wmma-20260907/qwen-profile-n2048.log).

Conclusão do perfil: o grafo é dominado por QSA/dispatch/barreira e tráfego
quantizado; substituir uma projeção shared-down não pode gerar quase 100% de
ganho no modelo inteiro.

## 9. Ranking dos candidatos WMMA

| ranking | candidato | geometria/risco | decisão |
|---:|---|---|---|
| 1 | QSA projection/indexer/scorer | maior volume de dispatches, mas o executor atual faz a atenção full token a token (`M=1`); BF16 não é a propriedade WMMA disponível | não é o primeiro alvo WMMA seguro |
| 2 | GDN `ssm_out` Q6_K×Q8_K | GEMM batched grande em 36 camadas, mas exige dequantização e alimenta estado recorrente | candidato futuro, exige preservação numérica |
| 3 | HC Q8 projections | batch regular, porém dimensões estreitas e conversão F32/quantizada | candidato secundário |
| 4 | shared expert down Q8_0 | `M=128,K=640,N=2560`, alinhado, materialização simples e sem epílogo fundido | escolhido e rejeitado após A/B |
| 5 | routed IQ2/IQ3/IQ4 | quantizações não são operandos nativos WMMA; row count por expert é irregular | explicitamente adiado |

O ranking combina custo medido, geometria, complexidade de conversão e
probabilidade de ocupar WMMA. Não usa TFLOP/s isolado como critério de
promoção.

## 10. Primeiro alvo real escolhido

Foi escolhido `blk.*.ffn_down_shexp.weight`, Q8_0, com dims GGUF
`640x2560`: na convenção do executor é a matriz `[out=2560][in=640]` do
shared expert. O alvo foi selecionado porque é um GEMM batched limpo, tem
`M=128` na unidade física promovida, `K/N` múltiplos de 16 e não envolve
experts roteados.

Ele é, contudo, apenas uma projeção por camada, entre 48 camadas, e o perfil
mostra que não domina o modelo. O alvo foi adequado para provar a integração,
não para presumir um ganho de modelo.

## 11. Arquitetura do kernel integrado

O caminho experimental, chamado apenas por `qwen_vulkan_moe_shared_batch`, é:

1. manter o `qwen_q8_reconstruct` existente em F32;
2. dequantizar cada Q8_0 block corretamente e transpor
   `[out_dim][in_dim]` para FP16 row-major `[in_dim][out_dim]`;
3. converter a ativação F32 do lote para FP16 numa staging allocation;
4. executar `FP16 [M][K] × FP16 [K][N] -> FP32 [M][N]` com WMMA;
5. continuar usando o epílogo/output sem fusões não relacionadas.

Os pesos FP16 ficam cacheados por camada durante a sessão: 48×640×2560×2 =
157,286,400 bytes (150 MiB). A alocação entrou no memory-admission gate; o
seletor também falha fechado para `n_layer > DS4_MAX_LAYER`. O materializador
não reinterpreta bits compactados como INT4/INT8.

O API requer `M`, `N` e `K` múltiplos de 16, exige `n_tokens >= 2` e só é
chamado pelo prefill batched. Decode M=1 continua no caminho anterior.

## 12. Sweep de threshold

O knob é `DS4_QWEN_EXPERIMENTAL_WMMA_SHARED_DOWN=1`; o threshold padrão é 128,
aceitando 16..4096. O sweep foi feito em N=128, com cinco processos
independentes, todos limpos no dmesg:

| threshold | WMMA no lote de 128 | padding | dispatches/barreiras | prefill observado |
|---:|---:|---:|---:|---:|
| 16 | 100% | 0 | 39,045 / 34,053 | 13.37 t/s |
| 32 | 100% | 0 | 39,045 / 34,053 | 13.28 t/s |
| 64 | 100% | 0 | 39,045 / 34,053 | 12.88 t/s |
| 128 | 100% | 0 | 39,045 / 34,053 | 13.37 t/s |
| 256 | 0% | 0 | 38,949 / 33,957 | 13.21 t/s |

Os logs individuais estão em `artifacts/qwen-wmma-20260907/threshold-*-n128-final.*`.
Os 96 dispatches/barreiras extras quando WMMA está ativo são dois dispatches
adicionais por camada: dequantização do peso na primeira utilização e
conversão F32→FP16 da ativação. O resultado do sweep é diagnóstico, não
autoridade de throughput do candidato, porque o caminho WMMA falha a paridade
de logits.

## 13. A/B do kernel real

O microbench dedicado reproduz o contrato Q8_0 exato do alvo:

| componente, M=128 N=2560 K=640 | p50 |
|---|---:|
| baseline Q8_0/FMA | 0.597 ms |
| dequantização + transposição Q8→FP16 | 0.604 ms |
| conversão input F32→FP16 | 0.072 ms |
| WMMA quente | 0.293 ms |
| dequant + input conversion + WMMA | 0.807 ms |

O baseline alcançou 702.75 GFLOP/s e o kernel WMMA 1,430.51 GFLOP/s, speedup
do kernel quente de 2.036×. O caminho completo teve razão
`baseline/full=0.739×`, isto é, ficou aproximadamente 35% mais lento.

O resultado passou correção em cinco repetições:

```text
dequant_transpose max_abs=0                 PASS
FMA               max_abs=0                 PASS
WMMA              max_abs=4.29153442e-06   rms=1.50342263e-06 PASS
WMMA_VS_FMA       max_abs=4.29153442e-06   PASS
```

Log da repetição no build final: [q8-microbench-final.log](artifacts/qwen-wmma-20260907/q8-microbench-final.log).

Amortização: em regime quente, a economia é cerca de
`0.597 - (0.072+0.293) = 0.232 ms` por camada, ou ~11.1 ms em 48 camadas,
contra ~29.0 ms de dequantização fria por sessão. O lote do modelo leva cerca
de 9.3 s. Portanto o teto quente desse alvo já seria muito menor que 1%; a
primeira passagem é negativa.

## 14. A/B do modelo inteiro

Foram executados cinco pares intercalados no mesmo host e build final,
baseline/WMMA, N=128, sem timestamps por dispatch:

| par | baseline t/s | WMMA t/s |
|---:|---:|---:|
| 1 | 12.86 | 13.09 |
| 2 | 13.34 | 12.90 |
| 3 | 13.25 | 13.29 |
| 4 | 13.21 | 13.18 |
| 5 | 12.84 | 12.91 |
| média ± DP | 13.100 ± 0.209 | 13.074 ± 0.152 |

Resultado bruto WMMA/base: aproximadamente `-0.2%`, sem ganho reproduzível.
O WMMA terminou em 39,045 dispatches e o baseline em 38,949. Esses números
de WMMA são informativos de diagnóstico, não throughput promovível, pois o
critério de correção falhou. Os artefatos são
`ab-pair-{1..5}-{baseline,wmma}-n128-final.*`.

Uma sessão WMMA N=512 completou `13.23, 14.48, 15.18, 15.26 t/s` em lotes
físicos de 128, enquanto o perfil baseline N=512 terminou em 14.42 t/s; isso
não é comparação pareada e não contradiz a média de cinco pares. A variação
normal e o custo de load/estado dominam esse delta.

## 15. Correção e paridade Qwen

O materializador Q8 e o kernel WMMA são corretos no teste isolado, mas a
precisão de operandos não preserva a trajetória numérica do executor atual.
No build final, ambos os processos completaram com `rc=0`, sem NaN observado e
sem falha do dispositivo, porém os logits foram:

```text
baseline argmax=48889 logit=15.3323584
WMMA     argmax=19556 logit=15.3442936
elements=248320
max_abs=2.00631284
max_rel=12876.12159   (métrica dominada por logits próximos de zero)
rms=0.2705272345
```

O baseline repetido produziu exatamente os mesmos logits, descartando
nondeterminismo do baseline. O diagnóstico controlado apenas no primeiro
layer mediu diferença direta de aproximadamente `2.868e-4`; esse pequeno erro
é introduzido principalmente por F32→FP16 e se amplifica nas 48 camadas.
Esse diagnóstico não foi usado como medição de performance e foi removido do
código final.

Consequentemente, a exigência de output dentro da tolerância, logits parity e
greedy parity **falha**. Não houve alteração de decode para mascarar o
problema; decode continua usando os kernels existentes.

Logs e dumps finais:

* [qwen-parity-baseline-n128-final-build.log](artifacts/qwen-wmma-20260907/qwen-parity-baseline-n128-final-build.log)
* [qwen-parity-wmma-n128-final-build.log](artifacts/qwen-wmma-20260907/qwen-parity-wmma-n128-final-build.log)
* `logits-baseline-final-n128/frontier_000128.logits.json`
* `logits-wmma-final-n128/frontier_000128.logits.json`

## 16. Validade dos logs de GPU

| grupo | rc | delta fault | delta ring | delta reset | delta ENOMEM/lost/submission |
|---|---:|---:|---:|---:|---:|
| microbench sintético final | 0 | 0 | 0 | 0 | 0 |
| Q8 alvo isolado final | 0 | 0 | 0 | 0 | 0 |
| perfil N=128/512/2048 baseline | 0 | 0 | 0 | 0 | 0 |
| threshold 16/32/64/128/256 | 0 | 0 | 0 | 0 | 0 |
| cinco pares baseline | 0 | 0 | 0 | 0 | 0 |
| cinco pares WMMA | 0 | 0 | 0 | 0 | 0 |
| paridade baseline final | 0 | 0 | 0 | 0 | 0 |
| paridade WMMA final | 0 | 0 | 0 | 0 | 0 |

Isso prova que o candidato não provocou o crash/OOM/ring reset anterior; não
prova que a saída WMMA seja aceitável. A execução WMMA do modelo é, portanto,
saudável do ponto de vista do driver, mas reprovada pelo gate de correção.

O que aconteceu com os antigos 27–28 t/s está no handoff P1:

* `p1_single2048` registrou 28.18 t/s, mas o kernel registrou page fault e
  depois `ring gfx timeout`/reset;
* `p1_seg4single` registrou 27.56 t/s com a mesma sequência de fault/timeout;
* `p1_fix1`/outros CSVs registraram ~27.37 t/s mesmo terminando com `rc=0`.

O bug de lifecycle deixava referências VA de tensores temporários pendentes;
o ring podia abortar/resetar trabalho e o processo ainda parecia concluído.
Esses números eram trabalho GPU incompleto, não uma execução duas vezes mais
rápida. Depois do fix, o executor drena os tensores aposentados e a
segmentação física segura lotes grandes; ela evita colapso, mas não remove a
computação. A autoridade limpa atual é aproximadamente 13.7–14.4 t/s.

## 17. Decisão de promoção

**WMMA do shared-down: REJEITADO para default.**

Motivos independentes:

1. o full-model A/B não mostrou ganho (`13.100` versus `13.074 t/s`);
2. o caminho completo Q8→FP16→WMMA é mais lento no microbench frio;
3. a conversão F32→FP16 causa drift que muda o greedy argmax;
4. o target adiciona 96 dispatches/barreiras por lote físico e 150 MiB de
   cache FP16 residente;
5. a validação do driver foi limpa, então o resultado não pode ser atribuído
   a crash, CPU fallback ou GPU fault.

O knob continua opt-in e não é default:

```text
DS4_QWEN_EXPERIMENTAL_WMMA_SHARED_DOWN=1
```

Sem o knob, não há mudança no caminho de produção. Não foi promovida nenhuma
outra matriz WMMA nesta campanha.

## 18. Segurança da fonte e prioridade atualizada

### Classificação das mudanças

| classificação | arquivos/funções |
|---|---|
| QWEN_ONLY | `ds4.c`: seletor, threshold, scratch, admission extra e chamada em `qwen_vulkan_moe_shared_batch`; shaders `vk_qwen_*`; testes Qwen WMMA |
| SHARED_VULKAN | `ds4_gpu.h` e `ds4_vulkan.c`: wrappers genéricos opt-in para dequantização Q8_0 e WMMA; alvos isolados no Makefile |
| DEEPSEEK_PATH | **0**: nenhuma chamada DeepSeek, TP-EP, RDMA ou decode foi alterada |

O worktree já estava muito sujo de campanhas anteriores; não foi usado
`git reset`, `git checkout` ou `git clean`. O build final passou
`make vulkan -j2`, `make tests/test_qwen_wmma -j2` e
`make tests/test_qwen_wmma_q8 -j2`, com apenas warnings antigos de compilação.

| prioridade | foco | evidência atual | estado |
|---:|---|---|---|
| 1 | QSA batching/graph dispatch | 36,864 de 38,949 dispatches no lote N=128 | maior oportunidade estrutural; não é WMMA-ready com M=1 atual |
| 2 | GDN `ssm_out` batched | 36 camadas e GEMM Q6_K×Q8_K | precisa rota que preserve precisão recorrente |
| 3 | HC Q8 batched projections | geometrias regulares, mas pouca massa por output | avaliar só após gate numérico |
| 4 | shared-down WMMA | kernel 2.04× quente, modelo −0.2% e parity fail | desligado/rejeitado |
| 5 | routed-MoE WMMA | IQ2/IQ3/IQ4 irregulares | fora deste primeiro alvo e adiado |

## 19. Única recomendação seguinte

**Manter o shared-down WMMA desligado e priorizar a redução de dispatches e
barreiras do QSA batched; só reabrir WMMA depois que existir uma rota de
operandos que preserve a paridade numérica do modelo.**
