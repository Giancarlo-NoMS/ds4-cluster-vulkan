# HANDOFF — 2026-09-07 — Qwen INT8-WMMA prefill, segunda campanha

## Estado e veredito

O suporte integer cooperative-matrix do runtime atual foi reconsultado e
funciona na Radeon 780M. A captura final RADV/ACO do caminho Q8-native contém
duas instruções `v_wmma_i32_16x16x16_iu8` por corpo de loop, com o modificador
`neg_lo` usado pelo lowering de operandos assinados. As parciais INT32 são
exatas em relação à referência inteira para todos os shapes testados, e o
microbench Q8-native é mais rápido que o kernel Q8/FMA de produção em M=128 e
nos dois shapes HC reais.

Um único caminho real de prefill foi integrado experimentalmente: somente
`hc_attn_down`, Q8_0 `[out=320][in=10240]`, com M físico igual a 128. Ele
preserva Q8_0 até a multiplicação, usa repack persistente de bytes INT8 e
aplica os scales por bloco em FP32. Mesmo assim, a integração é **REJEITADA
para promoção**:

* o primeiro layer tem diferença pequena (`max_abs=1.068e-4`), mas os logits
  finais divergem (`max_abs=0.947` em N=128; `0.745` em N=512);
* o argmax do primeiro frontier permanece igual, mas a continuação greedy de
  oito tokens muda;
* a redução do estágio HC é aproximadamente 20%, porém o modelo inteiro cai
  somente 0,35–0,52% no GPU profile, e o primeiro uso paga cerca de 1,36 s de
  repack. O CSV de N=512, que inclui esse custo, fica 13,95 t/s contra 14,49
  t/s do baseline.

Portanto, o resultado desta campanha é: **RDNA3 integer WMMA está provado e é
útil como microkernel, mas não há promoção Qwen aceitável**. O knob
`DS4_QWEN_EXPERIMENTAL_INT8_WMMA_HC_DOWN` continua desligado por default. A
campanha anterior FP16 `shared-down` permanece rejeitada e não foi afinada.

## 1. Escopo e regra de validade

Escopo efetivamente usado: Qwen3.8-Flash-Next, uma Radeon 780M, Vulkan
single-node, somente prefill. Não foram alterados TP-EP, RDMA, DeepSeek,
decode, MTP, o artefato GGUF, o formato de quantização ou qualquer conversão
IQ4_NL→Q4_0.

Cada execução de autoridade teve snapshot de `dmesg -T` antes e depois. O
critério usado foi:

```text
rc=0
workload completo
saída/logits presentes e sem NaN
executor Vulkan, sem fallback CPU
delta AMDGPU GPUVM page fault = 0
delta ring gfx timeout = 0
delta GPU reset = 0
delta VK_ERROR_DEVICE_LOST = 0
delta command-submission ENOMEM = 0
```

Os runs limpos desta campanha incluem o microbench INT8 final, os baselines e
candidatos Qwen N=128/N=512, o sweep de thresholds e os testes greedy. Todos
tiveram `rc=0` e delta vazio para os padrões acima. O `dmesg` absoluto ainda
contém mensagens históricas anteriores à campanha, incluindo um timeout/reset
em `10:23:52` e ENOMEM de submissão em `10:54:10`; elas não apareceram nos
snapshots pós-run e não foram usadas como evidência de performance.

O perfil GPU usa poucas queries de timestamp nas fronteiras de estágio. Os
marcadores do kernel alvo são aninhados em `batch_hc_attn`; o relatório exclui
intervalos aninhados do `TOTAL`, evitando dupla contagem. O perfil host
`DS4_QWEN_PROFILE` continua sendo apenas diagnóstico de gravação/dispatch, não
autoridade de tempo GPU.

## 2. GPU, driver e artefato

Fonte primária do probe: [runtime-props.log](artifacts/qwen-int8-wmma-20260907/runtime-props.log).
Identidade atual revalidada em 2026-09-07 17:54 BRT:

| item | valor |
|---|---|
| GPU | AMD Radeon 780M Graphics (RADV PHOENIX) |
| vendor/device | `0x1002 / 0x15bf` |
| tipo | integrated GPU |
| Vulkan instance | `1.4.350` |
| device API | `1.4.348` |
| driver | RADV, Mesa `26.1.3-arch3.1` |
| kernel | Linux `7.1.2-3-cachyos` |
| modelo | `/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf` e dois shards irmãos |
| pipeline subgroup | 32 |
| device subgroup | 64 |

## 3. Capacidades cooperative-matrix integer do runtime

`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` foi chamado no dispositivo
real, não em um mock nem apenas no SPIR-V. Foram expostas 14 propriedades,
todas `M=N=K=16`, `SUBGROUP(3)`:

| índice | A | B | accumulator/result | saturating |
|---:|---|---|---|---:|
| 0 | UINT8 | UINT8 | UINT32 / UINT32 | 0 |
| 1 | UINT8 | UINT8 | SINT32 / SINT32 | 0 |
| 2 | UINT8 | UINT8 | SINT32 / SINT32 | 1 |
| 3 | UINT8 | SINT8 | UINT32 / UINT32 | 0 |
| 4 | UINT8 | SINT8 | SINT32 / SINT32 | 0 |
| 5 | UINT8 | SINT8 | SINT32 / SINT32 | 1 |
| 6 | SINT8 | UINT8 | UINT32 / UINT32 | 0 |
| 7 | SINT8 | UINT8 | SINT32 / SINT32 | 0 |
| 8 | SINT8 | UINT8 | SINT32 / SINT32 | 1 |
| 9 | SINT8 | SINT8 | UINT32 / UINT32 | 0 |
| 10 | SINT8 | SINT8 | SINT32 / SINT32 | 0 |
| 11 | SINT8 | SINT8 | SINT32 / SINT32 | 1 |
| 12 | FLOAT16 | FLOAT16 | FLOAT16 / FLOAT16 | 0 |
| 13 | FLOAT16 | FLOAT16 | FLOAT32 / FLOAT32 | 0 |

O candidato usa a semântica assinada INT8→INT32. O ACO atual representa essa
variante integer no ISA capturado como `iu8` com `neg_lo`; a validação de
parciais assinadas elimina a possibilidade de o shader estar apenas tratando
os bytes como UINT8.

## 4. Contrato matemático Q8_0 existente

O bloco GGUF Q8_0 tem 34 bytes:

```text
uint16_t d;       // binary16
int8_t   qs[32];  // 32 valores assinados
```

Para uma saída `(m,n)`, o contrato inteiro por bloco de K=32 é:

```text
dot_b = sum(l=0..31, a_q[m,b,l] * w_q[n,b,l])   // INT32 exato
y[m,n] = sum(b, float(dot_b) * f16(a_d[m,b]) * f16(w_d[n,b]))
```

O kernel Q8/FMA de produção reconstrói os valores e acumula a forma
quantizada em F32. Ele é a autoridade semântica do executor, inclusive para a
ordem de redução. A expressão acima é matematicamente equivalente, mas a
posição das multiplicações por scale e a reassociação de somas F32 podem
produzir bits diferentes.

## 5. Microbench seguro e isolado

O teste novo é [test_qwen_int8_wmma.c](../../tests/test_qwen_int8_wmma.c),
compilado pelo alvo `tests/test_qwen_int8_wmma`. Ele não abre o executor Qwen,
não toca decode e não depende de TP/RDMA/DeepSeek.

Foram comparados:

1. kernel Q8_0/FMA atual;
2. rota FP16-WMMA anterior, somente como controle de referência;
3. rota INT8-WMMA flat, com ativação INT8 plana;
4. rota INT8-WMMA fused Q8-native, que é a rota relevante desta campanha.

Todas as alocações Vulkan são persistentes por shape. O harness faz warm-up,
submits separados, espera o submit antes da leitura e executa cinco repetições
intercaladas por componente. Começou em M=16 e foi até M=256; também testou
`hc_down` e `hc_up` nas dimensões Qwen reais. O run final foi
[microbench-q8-native-m256-final.log](artifacts/qwen-int8-wmma-20260907/microbench-q8-native-m256-final.log).

O shader Q8-native mantém a ativação em blocos Q8_0 canônicos. Como o stride de
34 bytes não é diretamente amigável a `coopMatLoad`, cada tile A 16×16 é
copiado para LDS. O peso é um repack persistente INT8 transposto; os scales de
peso continuam binary16. Não existe tensor FP16 materializado.

## 6. Mapeamento Q8_0→INT8-WMMA

Cada bloco Q8_0 de K=32 vira exatamente duas operações cooperativas K=16:

```text
qs[0:15]  × W[0:15]  -> INT32 partial_0
qs[16:31] × W[16:31] -> INT32 partial_1
partial = partial_0 + partial_1
term = float(partial) * float(a_scale) * float(b_scale)
acc_F32 += term
```

O shader [vk_qwen_int8_wmma_fused_q8.comp](../../vulkan/shaders/vk_qwen_int8_wmma_fused_q8.comp)
guarda o tile INT32 em `shared block_dot[256]`, aplica os scales por bloco e
acumula em `float acc[8]` antes de escrever F32. Assim a rota fused faz uma
única dispatch para o produto, sem buffer global de parciais e sem uma segunda
dispatch de epílogo.

O caminho de referência separado
([vk_qwen_int8_wmma.comp](../../vulkan/shaders/vk_qwen_int8_wmma.comp) +
[vk_qwen_int8_wmma_epilogue.comp](../../vulkan/shaders/vk_qwen_int8_wmma_epilogue.comp))
foi mantido para decompor custo. Ele não é o caminho integrado final.

## 7. Repack persistente

O repack de cada linha Q8_0 `[N][K/32]` produz:

```text
B_int8[K][Np]       // peso transposto, signed int8
B_scale_f16[N][K/32]
```

Para `hc_attn_down`, `K=10240`, `N=320`, `K/32=320`, `Np=320`:

| componente | bytes por camada |
|---|---:|
| Q8_0 original | 3,481,600 |
| B INT8 transposto | 3,276,800 |
| scales FP16 | 204,800 |
| residente repacked total | 3,481,600 |

O executor monta 48 entradas, uma por camada: `159.38 MiB` residentes. O
repack não é parte do GGUF e não é materialização FP16. Os logs reais deram
`1,355.460 ms` acumulados para 48 entradas em N=128 e `1,364.066 ms` em N=512,
aproximadamente 28 ms por entrada.

No profile N=128 o kernel alvo economiza `46.562 - 22.368 = 24.194 ms` por
lote físico de 128 tokens. Portanto, somente para amortizar o primeiro repack
seriam necessários aproximadamente 56 lotes de 128 tokens, ou 7.2k tokens de
trabalho equivalente, sem contar a falha de paridade numérica. O custo de
repack é um dos motivos pelos quais o primeiro uso não representa um ganho
real.

## 8. Correção do microkernel

O teste compara o candidato com o kernel Q8/FMA de produção, além da referência
CPU. A gate do harness usa o limite F32 já usado no caminho Qwen, com termo de
rounding explícito proporcional ao L1 dos termos de bloco; os valores brutos
continuam sempre reportados. A comparação mais forte é a parcial INT32 exata.

No run final, todos os sete shapes passaram: `M=16,32,64,128,256` com
`N=2560,K=640`, mais `hc_down M=128,N=320,K=10240` e
`hc_up M=128,N=10240,K=320`.

Para o shape real escolhido:

| comparação HC down M128 | max abs | max rel | RMS | resultado |
|---|---:|---:|---:|---|
| Q8/FMA vs referência | 0.375 | 0.0116222 | 0.0151679 | PASS |
| INT8-WMMA fused Q8 vs referência | 0.09375 | 0.00324980 | 0.00686313 | PASS |
| INT8-WMMA fused Q8 vs Q8/FMA | 0.34375 | 0.0122416 | 0.0151179 | PASS |
| parciais INT32 por bloco | delta 0 | — | — | PASS exato, 320 blocos |

Para HC up, o caminho Q8-native também passou com
`max_abs=0.0078125`, `max_rel=0.0130902`, `RMS=0.000567270` contra a
referência e `max_abs=0.009765625`, `RMS=0.000879662` contra Q8/FMA; as 10
parciais por saída foram exatas.

Isso prova a matemática inteira e a ausência de erro de layout, mas não prova
paridade bit a bit do epílogo F32 do executor.

## 9. Performance do microbench

As medições abaixo são cinco repetições do run final. Latências estão em
`min/p50/max` ms. GFLOP/s é throughput efetivo calculado como `2*M*N*K` para
permitir comparação; não é uma alegação de throughput FP32 do WMMA.

| shape | Q8/FMA ms | INT8 Q8-native ms | Q8 GFLOP/s | candidate GFLOP/s | speedup | padding/utilização |
|---|---:|---:|---:|---:|---:|---|
| shared M16, N2560, K640 | 0.186/0.187/0.216 | 0.063/0.066/0.812 | 279.87 | 790.77 | 2.825× | 0%, 100% |
| shared M32, N2560, K640 | 0.161/0.168/0.170 | 0.100/0.106/0.108 | 625.26 | 992.21 | 1.587× | 0%, 100% |
| shared M64, N2560, K640 | 0.277/0.280/0.338 | 0.152/0.153/0.167 | 748.09 | 1373.71 | 1.836× | 0%, 100% |
| shared M128, N2560, K640 | 0.473/0.495/0.506 | 0.249/0.250/0.252 | 848.09 | 1680.79 | 1.982× | 0%, 100% |
| shared M256, N2560, K640 | 0.910/0.924/0.960 | 0.439/0.444/0.455 | 907.46 | 1889.34 | 2.082× | 0%, 100% |
| HC down M128, N320, K10240 | 1.015/1.026/1.119 | 0.528/0.532/0.758 | 817.89 | 1578.24 | 1.930× | 0%, 100% |
| HC up M128, N10240, K320 | 1.252/1.256/1.329 | 0.536/0.540/0.565 | 667.63 | 1554.75 | 2.329× | 0%, 100% |

Todos os M/N/K usados são múltiplos de 16. Não houve overhead de padding nos
shapes reportados; o limite estrutural é a ocupação fixa 16×16, não um shape
irregular.

Para decompor o custo, o controle flat de HC down deu, em p50, INT8 producer
`0.957 ms`, epílogo de scale `0.936 ms`, duas dispatches `1.818 ms` e fused
flat `0.367 ms`. HC up deu `0.848 + 0.623 = 1.440 ms`, fused flat `0.462 ms`.
Esses controles usam ativação INT8 plana e não substituem o número
Q8-native; o número relevante de produção é `0.532 ms` para HC down, que inclui
o acesso à ativação Q8 canônica e o scale epílogo dentro da mesma dispatch.

A rota FP16 anterior aparece somente como controle hot no mesmo harness. Ela
não inclui o custo sistêmico de materializar a ativação em todos os limites,
usa conversão F32→FP16 e já foi rejeitada por drift de modelo. Não é usada para
selecionar ou promover este candidato.

## 10. ISA final ACO e recursos

A captura final foi feita executando o pipeline no RADV atual com
`DS4_VK_CAPTURE_INTERNAL_REPS=1` e foi copiada para
[isa-int8-q8-native-m16](artifacts/qwen-int8-wmma-20260907/isa-int8-q8-native-m16/).
O arquivo de stats é
[qwen_int8_wmma_fused_q8...stats.txt](artifacts/qwen-int8-wmma-20260907/isa-int8-q8-native-m16/qwen_int8_wmma_fused_q8_0000000000000000_exec0.stats.txt).

Evidência decisiva no assembly final, linhas 569 e 583:

```text
v_wmma_i32_16x16x16_iu8 v[16:23], v[75:78], v[44:47], 0 neg_lo:[1,1,0]
v_wmma_i32_16x16x16_iu8 v[16:23], v[12:15], v[56:59], v[16:23] neg_lo:[1,1,0]
```

O shader fonte usa `coopmat<int8_t>` e o resultado parcial foi comparado como
INT32 assinado. Portanto, a presença de `iu8` é o encoding do lowering ACO
atual, não uma reinterpretação silenciosa do Q8 como UINT8.

| recurso ACO | INT8 Q8-native |
|---|---:|
| SGPR | 108 |
| VGPR | 80 |
| spill SGPR/VGPR | 0 / 0 |
| LDS | 2048 B |
| scratch | 0 B |
| wave | 32 |
| subgroups/SIMD reportados | 12 |
| instruções | 735 |
| latência estimada | 6675 ciclos |
| inverse throughput | 3100 ciclos |
| VMEM clauses / instruções | 8 / 88 |
| SMEM clauses / instruções | 0 / 0 |
| VALU | 323 |
| SALU | 153 |
| VOPD | 5 |

`subgroups/SIMD=12` é a estimativa máxima reportada pelos stats ACO; não há um
contador de ocupação independente neste probe. Não há spill nem scratch.

## 11. Perfil Qwen GPU de baixa perturbação

Foi usado `DS4_QWEN_PROFILE=1`, `DS4_QWEN_GPU_PROFILE=1`,
`DS4_VK_COUNT_DISPATCHES=1` e `env -u DS4_VK_TS`. O último detalhe é
necessário porque o runtime atual habilita timestamps de dispatch pela presença
da variável, portanto `DS4_VK_TS=0` não desliga essa instrumentação.

O baseline limpo N=128 é [qwen-baseline-n128-v4.log](artifacts/qwen-int8-wmma-20260907/qwen-baseline-n128-v4.log).
O perfil GPU agregado é:

| estágio | GPU ms | % total GPU | ocorrências | dispatches host | família/quantização atual |
|---|---:|---:|---:|---:|---|
| routed MoE | 2777.141 | 43.28% | 48 | 768 | IQ2_XS/IQ3_XXS/IQ4_NL, irregular por expert |
| GDN | 2439.503 | 38.02% | 36 | 431 | Q5_K/Q6_K/Q8_K + recorrência |
| QSA projection/indexer/scorer/attention | 918.261 | 14.31% | 12 | 36,864 | Q5/Q6/BF16, projeções internas efetivamente M=1 |
| HC attention | 127.543 | 1.99% | 48 | 384 | Q8_0, duas projeções batched M=128 |
| HC FFN | 127.446 | 1.99% | 48 | 384 | Q8_0, duas projeções batched M=128 |
| PLE | 10.452 | 0.16% | 1 | 9 | mistura IQ4_NL/Q8 |
| HC combine FFN | 5.101 | 0.08% | 48 | 48 | F32/elementwise |
| HC combine attention | 4.940 | 0.08% | 48 | 48 | F32/elementwise |
| logits | 3.408 | 0.05% | 1 | 4 | output |
| output HC | 2.595 | 0.04% | 1 | 7 | F32 |
| embed | 0.090 | 0.00% | 1 | 2 | embedding |
| **total** | **6416.481** | **100%** | — | — | outer intervals |

O profile maior seguro N=512 foi executado como quatro lotes físicos de 128.
As médias dos quatro intervalos, baseline e candidato, foram:

| caso | total GPU ms/lote | HC attention GPU ms | down Q8/FMA ou INT8-WMMA ms |
|---|---:|---:|---:|
| baseline | 6828.660 | 126.298 | 45.794 |
| candidato | 6804.632 | 102.245 | 23.146 |
| diferença | -0.3519% | -19.0448% | -49.4560% |

Artefatos: [qwen-baseline-n512-v2.log](artifacts/qwen-int8-wmma-20260907/qwen-baseline-n512-v2.log)
e [qwen-candidate-n512-v2.log](artifacts/qwen-int8-wmma-20260907/qwen-candidate-n512-v2.log).

O perfil invalida a interpretação antiga baseada em dispatch count: QSA tem
36,864 dispatches host no agregado, mas 918 ms GPU; HC attention tem 384
dispatches e 127.5 ms GPU. O ranking abaixo usa GPU ms e geometria, não a
quantidade de registros do host.

## 12. Ranking por custo GPU e adequação

| ranking | candidato | evidência GPU N128 | geometria/quantização | decisão nesta campanha |
|---:|---|---:|---|---|
| 1 | routed MoE | 2777.141 ms / 43.28% | IQ2/IQ3/IQ4, rows por expert irregulares | não usar como primeiro INT8 Q8 target |
| 2 | GDN | 2439.503 ms / 38.02% | Q5/Q6/Q8_K e estado recorrente | não é o contrato Q8_0 limpo desta campanha |
| 3 | QSA | 918.261 ms / 14.31% | muitas projeções M=1; Q5/Q6/BF16 | WMMA só depois de criar M>1 |
| 4 | HC attention | 127.543 ms / 1.99% | Q8_0, M=128, K/N regulares | único alvo real selecionado: `hc_attn_down` |
| 5 | HC FFN | 127.446 ms / 1.99% | Q8_0, M=128, K/N regulares | mantido como fallback; não integrar segundo alvo |
| 6 | PLE/combine/output | <10.5 ms cada | pequeno ou elementwise | sem retorno suficiente |

`hc_attn_down` foi escolhido porque é uma matriz Q8_0 densa, batched e alinhada
(`M=128,N=320,K=10240`), com alta probabilidade de reutilizar o repack. Não foi
escolhido por ser o maior estágio absoluto: os estágios maiores não satisfazem
o caminho Q8-native simples, e QSA ainda não cria M suficiente.

## 13. Primeiro alvo real e arquitetura integrada

O alvo único integrado é `hc_attn_down` dentro de
`qwen_vulkan_hc_mix_batch`. A seleção exige simultaneamente:

```text
DS4_QWEN_EXPERIMENTAL_INT8_WMMA_HC_DOWN=1
n_tokens >= threshold
n_tokens >= 16 e múltiplo de 16
down.type == Q8_0
down = [n_hc*n_embd][hc_low_rank] = [10240][320]
```

O default do threshold experimental é 128, limitado pelo parser a 16..4096.
O caminho é:

```text
HC norm F32
    -> quantização device-side para Q8_0 canônico
    -> B Q8_0 repacked como INT8[K][N] persistente
    -> duas WMMA INT8 K=16 por bloco Q8 K=32
    -> INT32 parcial em LDS
    -> scales de ativação/peso em FP32
    -> batch_hc_low_gpu F32
    -> epílogo HC existente
```

O restante do HC, inclusive `hc_attn_up`, continua no kernel Q8/FMA existente.
O caminho integrado não reutiliza o FP16 `shared-down`, não muda decode e não
altera o formato GGUF. A API rejeita M menor que 16, M desalinhado, K não
múltiplo de 32 ou N não múltiplo de 16.

## 14. Sweep de threshold

O workload foi N=128, logo cada chamada alvo tem M=128, oito tiles de linha,
20 tiles de coluna (`N=320`) e 320 blocos Q8 (`K=10240`). Não há linhas
preenchidas nem padding neste workload.

| threshold | chamadas alvo WMMA | percentual do trabalho alvo | CSV t/s | interpretação |
|---:|---:|---:|---:|---|
| 16 | 48/48 | 100% | 11.73 | seleciona candidato; primeiro uso paga repack |
| 32 | 48/48 | 100% | 11.68 | seleciona candidato; primeiro uso paga repack |
| 64 | 48/48 | 100% | 11.72 | seleciona candidato; primeiro uso paga repack |
| 128 | 48/48 | 100% | 11.77 | seleciona candidato; primeiro uso paga repack |
| 256 | 0/48 | 0% | 13.38 | fallback Q8/FMA, sem repack |

Os CSVs e logs estão em [threshold-16-n128.log](artifacts/qwen-int8-wmma-20260907/threshold-16-n128.log),
[threshold-32-n128.log](artifacts/qwen-int8-wmma-20260907/threshold-32-n128.log),
[threshold-64-n128.log](artifacts/qwen-int8-wmma-20260907/threshold-64-n128.log) e
[threshold-256-n128.log](artifacts/qwen-int8-wmma-20260907/threshold-256-n128.log).
Esses t/s são smoke/correção e seleção, não autoridade de performance quente,
porque cada processo foi iniciado sem o cache repacked residente.

## 15. A/B GPU do alvo real

Os marcadores adicionais medem somente a dispatch do down dentro das 48
camadas. O intervalo `batch_hc_attn` mede o estágio inteiro e não é aninhado no
total; o intervalo `batch_hc_attn_q8_down` ou
`batch_hc_attn_int8_wmma` mede o kernel escolhido.

### N=128

| caso | total GPU ms | HC attention GPU ms | kernel down GPU ms | total GPU delta |
|---|---:|---:|---:|---:|
| baseline Q8/FMA | 6416.481 | 127.543 | 46.562 | — |
| INT8-WMMA Q8-native | 6383.284 | 101.567 | 22.368 | -0.5174% |

O kernel down cai 51.96% e o estágio HC cai 20.37%, mas o ganho de modelo GPU
é somente 0.5174% porque o alvo representa 1.99% do tempo GPU.

### N=512, quatro lotes físicos

| caso | total GPU ms médio | HC attention médio | kernel down médio |
|---|---:|---:|---:|
| baseline | 6828.660 | 126.298 | 45.794 |
| candidato | 6804.632 | 102.245 | 23.146 |
| ganho | 0.3519% | 19.0448% | 49.4560% |

Os runs completos tiveram `rc=0`, workloads completos, logits presentes e
delta de kernel log vazio. O primeiro lote candidato de N=512 acumulou o
repack; os três lotes seguintes foram hot e não repackaram os pesos.

## 16. Gate numérica Qwen

O diagnóstico de primeiro layer foi executado separadamente, com readback e
sem ser usado para medir performance. Em `M=128,K=10240,N=320`:

```text
Qwen INT8-WMMA first-layer hc_attn_down check
max_abs=0.000106811523
max_rel=0.00172390677
rms=0.00000718294754
nonfinite=0
```

Esse valor é menor que o drift observado na campanha FP16 anterior, mas ainda
é uma reassociação de F32 por layer. O teste de logits completo N=128 comparou
248,320 elementos:

| frontier | baseline argmax/logit | candidato argmax/logit | max abs | RMS |
|---:|---|---|---:|---:|
| 128 | 48889 / 15.3323584 | 48889 / 15.3191319 | 0.94736338 | 0.187000118 |
| 512 | 48889 / 15.9663372 | 48889 / 15.9585562 | 0.74518872 | 0.142261916 |

O max-rel é dominado por logits próximos de zero (`13243` em N=128 e `3020`
em N=512), portanto o critério principal é o max-abs/RMS bruto e a igualdade
greedy. Mesmo ignorando o max-rel, `max_abs` e RMS estão muitas ordens acima de
uma paridade de saída aceitável; não foi aplicado um relaxamento para declarar
sucesso.

Não houve NaN. A comparação greedy, usando o mesmo decode existente depois do
prefill, foi:

```text
baseline : silicon bridge silicon throughput gradient silicon silicon forest
candidato: silicon silicon gradient silicon bridge silicon. Kernel
```

Logo a gate de logits/greedy **falha**. O fato de o primeiro argmax ser igual
não é suficiente: a continuação divergente mostra que o estado acumulado não é
intercambiável com o baseline.

Artefatos de logits: [baseline N128](artifacts/qwen-int8-wmma-20260907/logits-baseline-n128-v4/frontier_000128.logits.json),
[candidate N128](artifacts/qwen-int8-wmma-20260907/logits-candidate-n128-v4/frontier_000128.logits.json),
[baseline N512](artifacts/qwen-int8-wmma-20260907/logits-baseline-n512-v2/frontier_000512.logits.json) e
[candidate N512](artifacts/qwen-int8-wmma-20260907/logits-candidate-n512-v2/frontier_000512.logits.json).

## 17. A/B full-model e motivo para não fazer cinco pares

Foi feita uma comparação diagnóstica limpa por tamanho, mas não foi iniciado o
protocolo de cinco pares intercalados. A ordem exigida é primeiro passar a gate
numérica e somente depois gastar cinco pares de performance. Como a gate falhou
em logits e greedy, cinco pares não poderiam promover o caminho e seriam
evidência de throughput de um estado semanticamente diferente.

Os CSVs diagnósticos, ainda assim, mostram o custo sistêmico:

| caso | N=128 t/s | N=512 t/s | observação |
|---|---:|---:|---|
| baseline | 13.23 | 14.49 | cache normal, sem repack INT8 |
| candidato | 11.77 | 13.95 | inclui repack frio de ~1.36 s |

Nos três lotes hot depois do primeiro em N=512, o host profile somou
25,720.58 ms no baseline e 25,741.99 ms no candidato, diferença de +0.0832%
para o candidato, dentro da variação e sem ganho observável. No GPU, há o
ganho pequeno já mostrado, mas não um ganho full-model reproduzível elegível
para promoção.

## 18. Validade de kernel log e estabilidade

| grupo de autoridade | rc | workload | delta GPUVM/timeout/reset/ENOMEM/device-lost |
|---|---:|---|---|
| propriedades cooperative-matrix | 0 | dump completo | vazio |
| microbench Q8-native M16..256 + HC | 0 | completo, sem NaN, PASS | vazio |
| Qwen baseline/candidate N128 | 0 | logits completos | vazio |
| Qwen baseline/candidate N512 | 0 | quatro lotes físicos completos | vazio |
| threshold 16/32/64/256 | 0 | seleção e prefill completos | vazio |
| greedy baseline/candidate N128 | 0 | prefill + 8 decode tokens | vazio |

O run com `DS4_QWEN_INT8_WMMA_FIRST_LAYER_CHECK=1` foi tratado apenas como
diagnóstico porque força readback e fecha/reabre command buffers; seu tempo
GPU não entra nas tabelas de performance. Nenhum dos runs usados nas tabelas
acima teve `VK_ERROR_DEVICE_LOST`, fallback CPU, NaN ou workload incompleto.

## 19. Decisão de promoção e classificação das alterações

### Decisão

* **Microkernel INT8 Q8-native:** aceito como infraestrutura experimental:
  ACO emite WMMA integer, parciais são exatas e o kernel é até 2.33× mais
  rápido no HC up e 1.93× no HC down, hot.
* **Integração Qwen `hc_attn_down`:** rejeitada; falha logits/greedy e não
  produz ganho full-model válido.
* **Default:** permanece no Q8/FMA de produção; o knob experimental continua
  off.
* **Cinco pares full-model:** não executados após a falha da gate numérica.
* **FP16 shared-down da campanha anterior:** continua rejeitado e não foi
  alterado/tunado nesta campanha.

### Arquivos/funções desta campanha

| classificação | alterações isoladas |
|---|---|
| QWEN_ONLY | `tests/test_qwen_int8_wmma.c`; shaders `vk_qwen_int8_wmma*.comp` e SPIR-V gerado; alvo Makefile; guardas e seleção em `ds4.c`; cache Q8 e API chamada somente pelo executor Qwen |
| SHARED_VULKAN, uso Qwen-only | `ds4_vulkan.c`, `ds4_gpu.h`, `vulkan/vk_pipeline.c`, `vulkan/vk_pipeline.h`, `vulkan/vk_setup.c` para API/cache e timestamps coarse; nenhum chamador DeepSeek foi conectado |
| DEEPSEEK_PATH | `0` nesta campanha |

Os arquivos listados acima convivem com um worktree já sujo de campanhas
anteriores; não foi feito reset, checkout, clean ou refactor amplo.

O build final foi validado com `make -B vulkan -j2` e
`make tests/test_qwen_int8_wmma`; ambos concluíram com sucesso. Os warnings
restantes são preexistentes/diagnósticos do build e não alteraram o resultado
dos testes.

## 20. Tabela de prioridade atual

| item | evidência atual | status |
|---|---|---|
| baseline Qwen pós-fix | ~13.23 t/s N128; ~14.49 t/s N512, limpo | autoridade |
| antigo 27–28 t/s large-batch | GPUVM/ring reset e trabalho incompleto | inválido, nunca usar |
| FP16 shared-down WMMA | hot kernel rápido, mas materialização e drift final | rejeitado |
| INT8 Q8-native WMMA isolado | parciais exatas; 1.93× HC down e 2.33× HC up | infraestrutura experimental |
| HC `hc_attn_down` real | kernel -49..52%, modelo GPU -0.35..0.52%, logits/greedy divergentes | rejeitado, knob off |
| routed MoE | 43.28% GPU, mas IQ2/IQ3/IQ4 irregular | não iniciar aqui |
| GDN | 38.02% GPU, Q5/Q6/Q8_K + recorrência | não iniciar aqui |
| QSA | 14.31% GPU agregado e muitas operações M=1 | próximo ramo arquitetural |

## 21. Única recomendação seguinte

Fazer uma campanha separada exclusivamente de **batching do QSA no prefill**:
transformar as projeções causalmente independentes `x0*W, x1*W, ...` em
`X[M,K]*W[K,N]`, primeiro criando M≥16/32, e só então reavaliar WMMA com o
mesmo profile GPU coarse e a mesma gate de logits. Não alterar este candidato
INT8, decode, quantização, TP-EP ou DeepSeek enquanto essa reestruturação não
for medida.
