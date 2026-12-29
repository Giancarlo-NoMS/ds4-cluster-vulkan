# HANDOFF — Qwen WMMA: estágio dominante

Data: 2026-09-07
Escopo: Qwen Vulkan, nó único, prefill
Campanha: terceira campanha de WMMA prefill

## Veredito executivo

O primeiro alvo de alto valor foi integrado como caminho experimental
opt-in: `GDN ssm_out`, com pesos `Q6_K`, ativação `Q8_K` e WMMA inteiro
`INT8 × INT8 -> INT32`. O caminho preserva as escalas Q6 no domínio inteiro,
não materializa a matriz em FP16 e deixa o decode no kernel de produção.

O resultado pós-reboot é válido e positivo em N=128:

- o kernel-alvo caiu de `746.657 ms` para `306.589 ms` no profile GPU
  (`2.435x`); a faixa interna marcada somente para o WMMA mediu
  `304.060 ms` (`2.456x`);
- o GPU total caiu de `6420.054 ms` para `5987.188 ms`, ou `-6.742%`;
- cinco pares intercalados deram `13.316 tok/s` médios no baseline e
  `13.928 tok/s` no candidato, ganho de `+4.595%`;
- a saída selecionada foi exatamente igual ao caminho de produção em todos
  os 36 `ssm_out` no diagnóstico, nos logits finais N=128 e na continuação
  greedy de 8 tokens;
- todas as execuções de autoridade terminaram com `rc=0` e delta zero nos
  contadores de falha de GPU.

Decisão: **promover como caminho experimental opt-in, não como default ainda**.
O ganho de modelo é reproduzível e entra na faixa “forte” (3–8%), mas o
cache inteiro residente custa `577.97 MiB` e a evidência de modelo desta
campanha foi deliberadamente limitada a N=128 após o reset gráfico. O
fallback de produção continua sendo o default.

O resultado histórico de `27–28 tok/s` continua excluído: aquelas execuções
tinham GPUVM fault/ring reset e executaram trabalho incompleto.

## 1. Escopo, validade e incidente gráfico

Foi usada uma regra de validade conjunta: retorno zero, workload completo,
sem NaN, sem fallback CPU, sem `VK_ERROR_DEVICE_LOST`, sem page fault GPUVM,
timeout de ring, reset, ou `ENOMEM` de submissão. Cada execução de autoridade
teve snapshot de kernel antes/depois. A auditoria automatizada dos artefatos
pós-reboot retornou:

```text
authority_fault_delta=0
```

Os artefatos estão em [qwen-wmma-dominant-stage-20260907](artifacts/qwen-wmma-dominant-stage-20260907/).

O incidente da tela preta não é usado como desempenho:

- às `10:23:52`, o boot anterior registrou `ring gfx_0.0.0 timeout`, com
  `ds4` PID 9239, coredump AMDGPU, reset do ring e dispositivo marcado como
  `wedged`;
- às `10:54:10`, houve duas mensagens `Not enough memory for command
  submission!`; em seguida o Xorg abortou em `libgallium`/`amdgpu_drv.so`.
  Isso explica melhor a tela preta com artefatos do que um OOM clássico do
  processo, embora o log não permita atribuir causalidade ao último comando;
- o reboot posterior registrou `system reset pin BP_SYS_RST_L was tripped`.
  Não havia fault de compute correspondente após esse reboot;
- qualquer execução sem saída persistida daquele período foi descartada.

BTRFS foi explicitamente ignorado e não participa do diagnóstico nem do
veredito.

## 2. GPU e runtime atuais

| item | valor |
|---|---|
| GPU | AMD Radeon 780M Graphics (RADV PHOENIX), integrada |
| PCI vendor/device | `0x1002 / 0x15bf` |
| Vulkan instance | `1.4.350` |
| device API | `1.4.348` |
| driver | RADV, Mesa `26.1.3-arch3.1` |
| kernel | Linux `7.1.2-3-cachyos`, x86_64 |
| subgroup físico | 64 |
| pipeline subgroup | 32 |
| modelo | Qwen3.8-Flash-Next UD Q2_K_XL, três shards GGUF |

## 3. Capacidades cooperative-matrix reconsultadas

`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` foi consultada no runtime
atual. Foram expostas 14 propriedades; todas são `M=N=K=16` e escopo
`SUBGROUP`:

| # | A | B | acumulador C | resultado | saturação |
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

O dump completo, incluindo `rc=0` e snapshots, está em
[current-runtime-final/coopmat.log](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/current-runtime-final/coopmat.log).

## 4. Profile GPU de baixa perturbação

O profile de autoridade usou somente ranges agregados por estágio, sem
timestamp por dispatch. `DS4_VK_COUNT_DISPATCHES=1` foi usado apenas para
contagem. O profile também confirma `pairs=1168`, `unavailable=0` no baseline,
com total GPU de `6420.054 ms`.

### 4.1 Routed MoE

| range | chamadas/camadas | GPU ms | % total | geometria e caminho atual |
|---|---:|---:|---:|---|
| MoE total | 48 | 2780.394 | 43.31% | intervalo externo; trabalho agrupado F2 v2 |
| gate + up roteado | 48 | 1108.225 | 17.26% | M por especialista variável; IQ2_XS/IQ3_XXS/IQ4_NL; rowlist |
| down roteado | 48 | 814.191 | 12.68% | M por especialista variável; IQ2_XS/IQ3_XXS/IQ4_NL; scatter/reduce associado |
| shared expert total | 48 | 567.996 | 8.85% | range aninhado no MoE; pesos Q5_K/Q6_K/Q8_0 |
| shared gate + up | 48 | 543.145 | 8.46% | batch denso, M=128 nesta medição, mas range aninhado |
| router | 48 | 281.898 | 4.39% | gate F32 residente; top-10 de 512 especialistas |
| SwiGLU | 48 | 4.881 | 0.08% | pós gate/up |
| quantização de entrada | 48 | 1.139 | 0.02% | ativação para os caminhos Q8 |
| quantização intermediária | 48 | 2.046 | 0.03% | ativação entre projeções |

Os componentes somam aproximadamente o range externo: gate/up + down + router
+ shared + SwiGLU + quantizações = `2780.376 ms`. Gather/rowlist e scatter
não receberam ranges próprios nesta instrumentação de baixa perturbação;
ficam incluídos nos ranges de projeção/redução, e não são artificialmente
declarados como custo zero.

Apesar de o MoE ser o maior estágio bruto, ele não é um único GEMM regular:
as linhas por especialista variam, muitos especialistas ficam abaixo de
`M=16`, os formatos são IQ e há rowlist, ponderação e scatter. Um adaptador
INT8-WMMA para esse conjunto teria risco alto e não foi forçado.

### 4.2 GDN

| range | chamadas/camadas | GPU ms | % total | geometria e caminho atual |
|---|---:|---:|---:|---|
| GDN total | 36 | 2437.036 | 37.96% | intervalo externo; batch prefill |
| QKV/frontend projection | 36 | 782.393 | 12.19% | projeção Q5_K/Q8_K rows4; M=128; regular por tensor |
| `ssm_out` | 36 | 746.657 | 11.63% | Q6_K x Q8_K; M=128, K=6144, N=2560; regular |
| control projections | 36 | 473.667 | 7.38% | três projeções agregadas, Q5_K/Q6_K x Q8_K; M=128 |
| recurrence/state update | 36 | 343.336 | 5.35% | F32, causal; não é GEMM substituível nesta campanha |
| convolution | 36 | 89.950 | 1.40% | conv causal F32 |
| entrada quantizada | 36 | 1.018 | 0.02% | Q8_K preparation |
| coefficients | 36 | 0.002 | 0.00% | coefficients/epilogue |

QKV + `ssm_out` + control + recurrence + convolution + quantização/coefficient
reconcilia `2437.036 ms` dentro do arredondamento. Todos os três blocos de
projeção recebem M=128 nesta medição e reutilizam pesos residentes; `ssm_out`
foi o único substituído.

Profile baseline completo: [stage-profile/baseline.log](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/stage-profile/baseline.log).

## 5. Ranking interno de alvos

A posição abaixo considera GPU ms, potencial de aceleração, fração com
`M>=16`, regularidade e risco do adaptador, nesta ordem composta. A coluna
“GPU ms bruto” não é suficiente para vencer: QSA, por exemplo, é grande como
range externo, mas suas projeções atuais são efetivamente M=1.

| posição | operação | GPU ms bruto | M/regularidade | compatibilidade | decisão |
|---:|---|---:|---|---|---|
| 1 | GDN `ssm_out` | 746.657 | M=128; K/N fixos; regular | Q6_K -> tile INT8, Q8_K já existente | **selecionado** |
| 2 | GDN QKV | 782.393 | M=128; regular por projeção | Q5_K/Q8_K, porém contrato agregado e integração maior | não selecionado |
| 3 | shared gate/up | 543.145 | M=128; denso | Q5_K/Q6_K; range aninhado no MoE | não selecionado |
| 4 | GDN control | 473.667 | M=128; três matrizes | formatos mistos e três semânticas | não selecionado |
| 5 | MoE gate/up + down | 1922.416 | M variável por especialista | IQ2/IQ3/IQ4, rowlist/scatter | risco alto; não forçar |
| 6 | QSA projections | 923.583 como range | efetivo M=1 | WMMA não utiliza a geometria atual | requer mudança arquitetural |

`ssm_out` não foi escolhido por ser o caminho mais fácil apenas: ele combina
`11.63%` do GPU total, 36 usos por prefill, uma forma uniforme e um contrato
Q6/Q8 que pode ser preservado exatamente.

## 6. Contrato numérico de produção

O kernel de produção é
[vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w.comp](../../vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w.comp:20).

Layout relevante:

- Q6_K: bloco de 210 bytes = `ql[128]`, `qh[64]`, `scales[16]` signed
  (`int8`) e `d` FP16;
- Q8_K: bloco de 292 bytes = `d` F32, 256 bytes signed e `bsums[16]`;
- cada escala Q6 governa exatamente 16 valores;
- no kernel Wave32, cada grupo cobre 32 valores, processa quatro bytes por
  vez e usa `subgroupClusteredAdd(total, 8)` para formar a linha;
- as escalas Q6 são aplicadas ao dot inteiro antes de qualquer conversão para
  float;
- o termo de bloco é multiplicado por `f16_to_f32(d_w) * d_x` e somado em F32
  na ordem crescente dos blocos K.

O contrato matemático equivalente é:

```text
weighted_b = sum(g=0..15,
                 int32(scale[g]) *
                 sum(j=0..15, int32(q6[g*16+j]) * int32(q8[g*16+j])))

block_term = f32(f16(d_w)) * f32(d_x) * f32(weighted_b)
y[m,n] = sum(block=0..K/256-1, block_term)
```

A diferença crítica em relação ao experimento FP16 rejeitado é que não há
`F32 -> FP16` da ativação nem materialização FP16 do peso, e não há
reassociação F32 entre grupos com escalas diferentes.

## 7. Teste de epílogo numérico no harness HC

O HC-down foi usado somente como testbed numérico; ele não foi otimizado nem
escolhido novamente. O experimento comparou o epílogo WMMA rápido anterior
com o epílogo “compatível” K=16 e com a produção Q8/FMA.

- HC-down, candidato rápido contra produção: `max_abs=0.34375`,
  `max_rel=0.0122416`, `RMS=0.0151179`;
- HC-down, epílogo compatível: `max_abs=0.4375`, portanto pior;
- shared-down: rápido `max_abs≈0.0117`, compatível `≈0.0195`, também pior;
- no modelo completo, o HC compatível divergiu até `max_abs=16.09`,
  `RMS=2.33` e mudou o argmax.

Conclusão: “partial INT32 exato” sozinho não define paridade. O agrupamento
de escala e soma precisa ser parte do contrato do formato. Isso rejeita o HC
como alvo desta campanha e motivou o epílogo específico Q6 abaixo.

## 8. Mapeamento Q6_K -> INT8-WMMA

Shader: [vk_qwen_int8_wmma_fused_q6_k_q8_k.comp](../../vulkan/shaders/vk_qwen_int8_wmma_fused_q6_k_q8_k.comp:1).

Para cada matriz `Q6_K [K=6144][N=2560]`:

1. o payload Q6 é decodificado uma vez, durante preparação, para um tile
   persistente signed `int8 [K][Np]`, com `Np` alinhado a 16;
2. as escalas são mantidas separadas em `int8 [N][K/256][16]`;
3. os `d` Q6 são mantidos separados em FP16 `uint16 [N][K/256]`;
4. para cada bloco Q6 de K=256, a ativação Q8_K de 16 tokens é carregada em
   LDS uma vez;
5. para cada um dos 16 grupos Q6 de K=16, ocorre um
   `16x16x16 INT8 WMMA`, gerando partial INT32 exato;
6. cada partial é multiplicado pela sua escala Q6 em INT32 e os 16 grupos
   são somados em INT32;
7. somente depois ocorre `d_w * d_x * float(weighted_b)`, com acumulação F32
   na ordem dos blocos.

O shader usa workgroup de 32 invocações, LDS para o tile Q8 e arrays shared
   para partial/weighted. K, N e M são múltiplos de 16 no alvo; a utilização
   é 100% e não há padding de linhas em N=128.

## 9. Microbench do formato e decomposição de custo

O harness [test_qwen_int8_wmma_q6.c](../../tests/test_qwen_int8_wmma_q6.c:1)
usa a forma real `K=6144, N=2560`, compara CPU/reference, kernel de produção
e candidato, e faz cinco repetições intercaladas por M. Os tempos abaixo são
host submit/wait do microbench; o profile por timestamp GPU da aplicação,
na seção 14, é a autoridade para o estágio do modelo.

| M | produção p50 ms | INT8-WMMA p50 ms | speedup | taxa efetiva 2MNK (prod/cand) |
|---:|---:|---:|---:|---:|
| 16 | 2.999 | 1.749 | 1.714x | 167.8 / 287.7 GF/s |
| 32 | 5.519 | 2.491 | 2.216x | 182.4 / 404.1 GF/s |
| 64 | 10.695 | 4.705 | 2.273x | 188.2 / 427.9 GF/s |
| 128 | 21.052 | 8.839 | 2.382x | 191.3 / 455.3 GF/s |

Todos os casos apresentaram:

```text
production_vs_cpu: max_abs=0 max_rel=0 rms=0
candidate_vs_cpu:  max_abs=0 max_rel=0 rms=0
candidate_vs_production: max_abs=0 max_rel=0 rms=0
```

O teste Q6 foi dimensionado até M=128, que é o batch físico real promovido;
M=256 não foi inventado como resultado. O caminho de seleção é determinístico
e trata threshold 256 como fallback para o batch N=128.

Preparação e memória:

- fonte Q6 por matriz: `12.30 MiB`;
- representação persistente inteira por matriz: `16.05 MiB`;
- 36 matrizes GDN: `577.97 MiB` residentes;
- soma medida dos 36 `pack_ms`: `4717.351 ms`, intervalo individual
  `129.785–140.900 ms`;
- o cold isolado do microbench foi `2933.505 ms`, incluindo inicialização do
  primeiro pipeline/primeiro cache, e não é custo de prefill steady-state;
- não existe cópia FP16 completa dos pesos;
- a ativação Q8_K já é a preparação existente do executor, sem conversão
  adicional para FP16.

O cache inteiro é maior que o cache FP16 de aproximadamente 150 MiB do
experimento anterior; portanto, ele não é “grátis”. O admission check aceitou
`arena=46.62 GiB + headroom=8.00 GiB + reserve=2.01 GiB + cache=0.56 GiB`,
planejado `57.19 GiB`, margem `4.00 GiB` e `MemAvailable≈89 GiB`. Por isso a
seleção continua opt-in.

Resultados detalhados: [final-validation-q6/microbench.log](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/final-validation-q6/microbench.log).

## 10. ISA ACO final e recursos

Foi feita captura final com o pipeline efetivamente usado, não apenas do
SPIR-V. A evidência decisiva é a linha 559 de
[Assembly.txt](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/final-isa/isa-q6/qwen_int8_wmma_fused_q6_k_q8_k_0000000000000000_exec0.Assembly.txt:559):

```text
v_wmma_i32_16x16x16_iu8 v[40:47], v[32:35], v[48:51], 0 neg_lo:[1,1,0]
```

É uma instrução WMMA inteira estática no loop de grupo; `neg_lo` é a
codificação ACO usada para preservar a semântica signed do shader `int8`.
Não é apenas um opcode cooperative-matrix no SPIR-V.

Recursos ACO em [stats.txt](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/final-isa/isa-q6/qwen_int8_wmma_fused_q6_k_q8_k_0000000000000000_exec0.stats.txt:1):

| recurso | valor |
|---|---:|
| wave/subgroup | Wave32 |
| SGPR | 108 |
| VGPR | 80 |
| spill SGPR/VGPR | 0 / 0 |
| LDS | 6144 bytes |
| scratch | 0 |
| subgroups por SIMD | 5, estimativa ACO |
| código | 4584 bytes |
| VALU | 464 |
| SALU | 133 |
| VMEM | 64 |
| SMEM | 0 |
| VOPD | 14 |

O assembly mostra `global_load_b128` para Q8, loads globais de bytes/u16 para
tile inteiro, e loads/stores LDS nos partials. Não há materialização FP16 de
operandos.

## 11. Integração no Qwen

O caminho é explicitamente pré-fill-only:

- variável: `DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1`;
- threshold: `DS4_QWEN_EXPERIMENTAL_INT8_WMMA_THRESHOLD`, default `128`,
  aceitando `16..4096`;
- guardas: `n_tokens >= threshold`, `n_tokens >= 16`, múltiplo de 16,
  tipo `Q6_K`, tensor 2-D, `K=6144`, `N=2560`;
- cache: chaveado por mapa do modelo, offset e dimensões; preparado no
  `engine_open`, sem dispatch de repack no prefill cronometrado;
- dispatch: `N/16` por `M/16`, com output F32;
- se o env estiver ausente, o threshold não for atingido, a forma não for a
  exata ou `M=1` de decode, permanece o kernel Q6/Q8 de produção.

Pontos de integração: [guardas Qwen](../../ds4.c:53113),
[selector Q6 no executor](../../ds4.c:57538),
[cache e dispatch](../../ds4_vulkan.c:6578),
[shader](../../vulkan/shaders/vk_qwen_int8_wmma_fused_q6_k_q8_k.comp:1).

### Sweep de threshold/seleção

O sweep lógico no batch físico N=128 foi:

| threshold | seleção em N=128 | utilização/padding |
|---:|---|---|
| 16 | WMMA | 100%, zero padding |
| 32 | WMMA | 100%, zero padding |
| 64 | WMMA | 100%, zero padding |
| 128 | WMMA — valor usado na autoridade | 100%, zero padding |
| 256 | fallback de produção | não aplicável |

Não foi feita uma alegação de benchmark M=256: o batch físico atual é 128 e
o teste final Q6 foi dimensionado a M=128.

## 12. Correção numérica no modelo

A sequência de gate foi satisfeita:

1. microkernel: produção, reference e candidato foram iguais nos quatro M;
2. selected-stage: os 36 `ssm_out` passaram `max_abs=0`, `RMS=0`,
   `max_nonfinite=0` no diagnóstico [q6-all-layers-check.log](artifacts/qwen-wmma-dominant-stage-20260907/q6-all-layers-check.log);
3. logits N=128: `248320` elementos, `max_abs=0`, `max_rel=0`, `RMS=0`,
   argmax baseline/candidato `48889`, logit `15.3323584` nos dois;
4. sem NaN ou corrupção de estado;
5. decode posterior não foi substituído por WMMA e a saída greedy permaneceu
   igual.

Os JSON de logits são [baseline](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/qwen-baseline-n128-logits/frontier_000128.logits.json)
e [candidato](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/qwen-candidate-n128-logits/frontier_000128.logits.json).

## 13. Greedy e não-regressão de decode

Com o mesmo prompt, seed e build, a continuação de 8 tokens foi idêntica:

```text
silicon bridge silicon throughput gradient silicon silicon forest
```

Baseline e candidato retornaram `rc=0`; ambos ficaram no caminho decode M=1
de produção. Evidência: [baseline-show.log](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/greedy8/baseline-show.log)
e [candidate-show.log](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/greedy8/candidate-show.log).

## 14. A/B de desempenho do modelo

### 14.1 GPU-stage profile

O profile instrumentado é uma execução baseline e uma candidata, cada uma
com ranges GPU coarse. A faixa extra `batch_gdn_ssm_out_int8_wmma` é interna
ao range externo e existe só para separar o kernel candidato.

| métrica | baseline | candidato | delta |
|---|---:|---:|---:|
| GPU total | 6420.054 ms | 5987.188 ms | `-432.866 ms / -6.742%` |
| MoE total | 2780.394 ms | 2782.053 ms | `+1.659 ms / +0.060%` |
| GDN total | 2437.036 ms | 2001.177 ms | `-435.859 ms / -17.885%` |
| GDN `ssm_out` externo | 746.657 ms | 306.589 ms | `-440.068 ms / -58.96%` |
| WMMA interno | — | 304.060 ms | `2.456x` contra o baseline externo |

O candidato fez 1204 pairs contra 1168 no baseline porque o marker interno
adiciona 36 ranges; ele não é um novo trabalho do modelo. O perfil completo
do candidato está em [stage-profile/candidate.log](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/stage-profile/candidate.log).

### 14.2 Cinco pares intercalados de prefill

Os processos foram executados em sequência intercalada baseline/candidato,
mesmo modelo, prompt, seed e build, sem timestamps por dispatch:

| par | baseline tok/s | candidato tok/s | delta |
|---:|---:|---:|---:|
| 1 | 13.57 | 13.93 | +2.65% |
| 2 | 13.37 | 13.76 | +2.92% |
| 3 | 13.37 | 14.09 | +5.39% |
| 4 | 12.91 | 13.94 | +7.98% |
| 5 | 13.36 | 13.92 | +4.19% |

| resumo | baseline | candidato |
|---|---:|---:|
| min | 12.91 | 13.76 |
| p50 | 13.370 | 13.930 |
| max | 13.57 | 14.09 |
| média | 13.316 | 13.928 |
| desvio padrão | 0.218 | 0.105 |

Ganho da média: `+4.595%`; ganho de p50: aproximadamente `+4.19%`.
Todos os dez processos tiveram `rc=0`, workload `128/128` completo e delta
de log de GPU zero. Os CSV estão em [post-reboot/ab5](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/ab5/).

O custo de repack foi medido antes do prefill e não foi colocado no timer de
prefill: aproximadamente `4.717 s` cumulativos para as 36 entradas no
processo candidato. Os A/B medem o steady-state depois dessa preparação.

Não se reutilizam aqui N=512 e outros números de campanhas anteriores: eles
foram obtidos com estado/runtime diferente, e alguns estão ligados aos runs
que tiveram falha de GPU. A autoridade deste handoff é N=128 pós-reboot, com
segmentação física existente em 128 preservada.

## 15. Kernel-log validity e estabilidade

Snapshots antes/depois foram arquivados para:

- [microbench Q6](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/final-validation-q6/);
- [profile GPU](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/stage-profile/);
- [A/B de cinco pares](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/ab5/);
- [greedy](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/greedy8/);
- [ISA final](artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/final-isa/).

Para cada par before/after, a diferença foi filtrada por `amdgpu`, GPUVM,
page fault, ring timeout, reset, `ENOMEM`, `DEVICE_LOST` e `wedged`; nenhum
match novo apareceu. As mensagens antigas presentes no snapshot não foram
contadas como delta.

## 16. Arquivos e segurança de escopo

Classificação das mudanças relevantes desta campanha:

| classificação | arquivos/funções |
|---|---|
| QWEN_ONLY | guardas/threshold/seleção em `ds4.c`; `qwen_vulkan_int8_wmma_gdn_ssm_out_*`; integração no executor GDN |
| QWEN_ONLY | `ds4_vk_qwen_int8_wmma_q6_cache_*` e `ds4_gpu_qwen_int8_wmma_q6_k_q8_k_*` em `ds4_vulkan.c` |
| QWEN_ONLY | `vulkan/shaders/vk_qwen_int8_wmma_fused_q6_k_q8_k.comp`, SPIR-V gerado e `tests/test_qwen_int8_wmma_q6.c` |
| SHARED_VULKAN | declarações/cache API em `ds4_gpu.h`, pipeline/timestamp coarse em `vulkan/vk_pipeline.c/.h`, regras de build no `Makefile`; usados aqui somente pelo chamador Qwen |
| DEEPSEEK_PATH | `0` |

Também foi corrigida a allowlist de diagnóstico para reconhecer
`DS4_QWEN_GPU_PROFILE`; isso não altera kernel ou seleção. Não houve mudança
de decode, TP-EP, RDMA, DeepSeek, artefato GGUF, Q4_0 ou MTP.

## 17. Decisão de promoção/rejeição

### Promovido experimentalmente

`GDN ssm_out Q6_K x Q8_K -> INT8-WMMA -> INT32 -> escala F32`, sob
`DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1`.

Motivos:

- ISA final prova WMMA inteiro real;
- microkernel é `1.71–2.38x` mais rápido nos M testados;
- selected-stage GPU é `2.435x` mais rápido;
- full-model prefill é `+4.595%` em cinco pares;
- paridade numérica é exata nos pontos medidos;
- não houve fault, reset, fallback CPU, NaN ou regressão greedy/decode.

### Mantidos como rejeitados/controle

- shared-expert-down FP16 WMMA: rejeitado por materialização/conversão e
  drift acumulado;
- HC-down INT8-WMMA: rejeitado como alvo por peso de somente ~2% do modelo e
  epílogo compatível que ainda divergiu;
- MoE IQ2/IQ3/IQ4: não integrado por irregularidade, rowlist e M variável;
- QSA: não reescrito nesta campanha, pois o executor atual produz M=1.

O default permanece no caminho de produção até haver uma rodada de soak com
mais contextos e uma política explícita para o custo de `577.97 MiB`.

## 18. Tabela de prioridade atualizada

| prioridade | estágio/alvo | autoridade | estado |
|---:|---|---:|---|
| 1 | GDN `ssm_out` Q6_K/Q8_K INT8-WMMA | 11.63% GPU; +4.595% modelo | experimental opt-in promovido |
| 2 | routed MoE gate/up/down | 43.31% GPU externo | maior custo, mas IQ/rowlist/M variável |
| 3 | QSA projections | 14.39% GPU externo | M=1; requer batching arquitetural |
| 4 | GDN QKV | 12.19% GPU | candidato futuro, ainda não integrado |
| 5 | GDN control | 7.38% GPU | múltiplas projeções, sem alvo único |
| 6 | shared gate/up | 8.46% aninhado | menor impacto e fora do foco desta campanha |
| 7 | recurrence/state | 5.35% GPU | preservar semântica recorrente; não tocar |

## Única recomendação seguinte

Executar uma campanha separada de **QSA prefill batching**: transformar as
projeções token-a-token M=1 em matrizes causais independentes com M>=16/32,
medir novamente o GPU profile e só então avaliar WMMA; não alterar o caminho
Q6 promovido nem o decode nessa próxima etapa.
