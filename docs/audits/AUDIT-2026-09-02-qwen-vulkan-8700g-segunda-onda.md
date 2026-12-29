# Auditoria de segunda onda — Qwen3.8/4Exp Vulkan no Ryzen 7 8700G

**Data:** 02/09/2026

**Escopo:** estado posterior à implementação de
`AUDIT-2026-09-02-qwen-vulkan-pos-plan.md`, nova baseline, limite físico e
próxima onda de otimizações de decode e prefill

**Máquina:** Ryzen 7 8700G, Radeon 780M/RADV PHOENIX, DDR5-8000 dual-channel

**Modelo:** `Qwen3.8-Flash-Next-UD-Q2_K_XL`, 3 shards, 73,45 GiB

**Objetivo informado:** 20–25 tok/s de geração; situação observada: ~10 tok/s

**Binário medido:** SHA-256
`80450a1a421bbbad73779342dd63c4f6f94c2f6ed7d317a4948ba255d439236d`

## 1. Veredito executivo

A implementação da auditoria anterior produziu ganho real, mas não mudou a
classe do problema. O prompt representativo solicitado pelo usuário, com
`ctx=32768`, `temp=0`, `seed=42`, 23 tokens de entrada e 48 tokens gerados,
mediu:

| métrica | situação atual |
|---|---:|
| prefill | **10,71 tok/s** |
| geração | **10,16 tok/s** |
| tempo GPU do token perfilado em posição 25 | **93,4 ms** |
| tempo total do token perfilado | **96,75 ms** |
| dispatches/barreiras por token | **2.254 / 1.882** |

O número observado pelo usuário está, portanto, reproduzido. O perfil também
mostra por que as mudanças recentes não poderiam dobrar o throughput:

- o novo `OpSDot` reduziu o kernel IQ2 selecionado de aproximadamente 16,74
  para 15,85 ms, economia de apenas **0,89 ms por token**;
- a tentativa de MoE fundido foi adicionada ao decode, mas o decode medido
  continua executando os kernels separados `selected_rows4`; o fallback é
  silencioso e a mensagem de ativação vista no processo pertence ao prefill;
- o shader MoE fundido IQ2 ainda faz multiplicações escalares e seu SPIR-V não
  contém `OpSDot`;
- o prefill de 128 tokens ainda executa a recorrência GDN e sua projeção
  `ssm_out` **uma vez por token**, apesar de existir um shader de recorrência
  em lote;
- as 12 camadas QSA continuam sendo chamadas token a token no executor de
  batch;
- a implementação local de `MOE_ROWLISTS` apenas muda a ordem de GEMVs e cria
  tráfego temporário; ela não é o grouped GEMM do fork Strix Halo e sua
  regressão anterior é coerente com o código.

Chegar a **20 tok/s** significa reduzir o token para 50 ms: é um objetivo
agressivo, mas defensável se houver refatoração conjunta de MoE, GDN e do
layout/quantização dos pesos. Chegar a **25 tok/s** significa 40 ms. A soma
estimada dos pesos ativos por token já é cerca de 4,36 GB; a 108–110 GB/s
medidos, apenas ler esses pesos custa aproximadamente 39,6–40,4 ms. Logo,
**25 tok/s não é um objetivo realista para o formato atual**, antes mesmo de
contabilizar dequantização, estado GDN, KV, sincronização e amostragem.

Conclusão prática:

1. **15–18 tok/s** é o intervalo provável para uma implementação muito melhor
   sem alterar o mix de quantização/layout do artefato.
2. **20 tok/s** exige também reduzir bytes ativos — sobretudo router F32, GDN
   Q5/Q6 e possivelmente HC Q8 — ou obter reuso que hoje não existe.
3. **25 tok/s** deve ser tratado como meta estendida: novo artefato misto e/ou
   MTP/especulação com break-even comprovado, não mais flags de shader.

## 2. Baseline atual e protocolo

### 2.1 Identidade do ambiente

| item | valor |
|---|---|
| commit Git | `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b` + worktree não limpa |
| binário `ds4` | `80450a1a...236d` |
| kernel | `7.1.2-3-cachyos` |
| Vulkan | 1.4.350 |
| dispositivo | AMD Radeon 780M Graphics, RADV PHOENIX, device `0x15bf` |
| Mesa/RADV | `26.1.3-arch3.1` |
| subgroup físico / pipelines | 64 / Wave32 |
| capacidades | cooperative matrix e integer dot 4×8 disponíveis |
| stream READ/COPY do microbench anterior | 108–110 / 96–98 GB/s |
| chunk escolhido automaticamente | 128 (`MemAvailable` ~14,9 GiB) |

O hash do binário é a identidade primária: como a árvore contém mudanças ainda
não commitadas, o hash do commit isolado não reproduz o executável.

### 2.2 Execução limpa do prompt representativo

Prompt:

```text
Explique resumidamente o que é o sistema ENSO, El Niño, La Niña e neutralidade.
```

Condições relevantes:

- ambiente limpo com `env -i` e allowlist mínima;
- `DS4_DESKTOP_FRIENDLY=0`;
- nenhum enable de otimização Qwen;
- `-c 32768 --think --temp 0 --seed 42 -n 48`;
- política impressa pelo programa:
  `prefill=auto_chunk/default`, rowlists/output tiled/argmax em quarentena e
  DP4/rows4/router em seleção automática por capacidade.

Resultado: `prefill: 10.71 t/s, generation: 10.16 t/s`, saída em português
coerente, sem fallback global, `DEVICE_LOST` ou fault GPUVM. Log temporário:
`/tmp/qwen-8700g-current-clean-20260902.log`, SHA-256
`e8d003a4b9a6cc1ee247d05bba1bf0316f9c1969473ed83a8c5e169c6822d8ed`.

### 2.3 Perfil de um token atual

O perfil na posição 25, ainda próxima o bastante para a atenção não dominar,
produziu:

| estágio | ms GPU | % do token GPU | dispatches |
|---|---:|---:|---:|
| MoE | 38,00 | 40,7% | 768 |
| GDN | 30,85 | 33,1% | 358 |
| HC FFN | 5,79 | 6,2% | 384 |
| HC attention | 5,74 | 6,2% | 384 |
| QSA projections | 4,89 | 5,2% | 132 |
| logits | 4,48 | 4,8% | 4 |
| QSA output | 1,78 | 1,9% | 36 |
| QSA attention/indexer/select | 1,12 | 1,2% | 120 |
| PLE, combine, output HC, embed | 0,63 | 0,7% | 67 |
| **soma GPU** | **93,4** | **100%** | **2.254** |

Kernels dominantes:

| kernel | chamadas | tempo total |
|---|---:|---:|
| IQ2_XS×Q8_K selected rows4 | 94 | 15,85 ms |
| IQ4_NL×Q8_0 selected rows4 | 48 | 13,21 ms |
| GDN Q5_K×Q8_K DP4 rows4 | 70 | 12,58 ms |
| GDN `ssm_out` Q6_K×Q8_K DP4 rows4 | 36 | 8,03 ms |
| GDN recurrence decode | 36 | 7,18 ms |
| shared expert gate/up Q5 | 47 | 4,47 ms |
| output head Q4_K×Q8_K | 1 | 4,45 ms |
| QSA Q5 projections | 12 | 3,23 ms |
| HC Q8_0 | 192 | 6,32 ms |
| router F32 | 96 | 2,54 ms |

O log é `/tmp/qwen-8700g-current-profile-20260902.log`, SHA-256
`6b9237bdee5c1604e0ecac7687091dd450991e86d2203d60989c84912fe00052`.
Os 11,68 tok/s impressos nessa execução de somente quatro tokens não devem ser
usados como throughput estável; a execução de 48 tokens é a baseline E2E.

### 2.4 Sweep de prefill/contexto atual

`ds4-bench`, chunk fixado em 128, quatro tokens de geração por fronteira:

| contexto | prefill tok/s | geração total tok/s | geração steady tok/s |
|---:|---:|---:|---:|
| 128 | 11,97 | 8,76 | 10,19 |
| 256 | 11,65 | 9,47 | 9,93 |
| 384 | 11,21 | 9,33 | 9,56 |
| 512 | 10,83 | 8,89 | 9,28 |
| 640 | 10,46 | 8,83 | 9,04 |
| 768 | 10,14 | 8,60 | 8,81 |
| 896 | 9,83 | 8,39 | 8,58 |
| 1.024 | 9,56 | 8,16 | 8,34 |

O prefill perde cerca de 20% entre as fronteiras 128 e 1.024. Os números de
geração desse sweep têm apenas três tokens steady e incluem a materialização
do espelho host de KV do harness; servem para a curva de profundidade, não para
substituir os 10,16 tok/s da execução direta.

Artefatos temporários:

- log: `/tmp/qwen-8700g-current-prefill-sweep-20260902.log`, SHA-256
  `7cc3687f...5d55da`;
- CSV: `/tmp/qwen-8700g-current-prefill-sweep-20260902.csv`, SHA-256
  `50922799...458e`.

### 2.5 Perfil do prefill N=128

O lote de 128 tokens levou 10.655,62 ms, ou 11,95 tok/s, com **52.402
dispatches e 47.410 barreiras**:

| estágio | tempo | participação | dispatches |
|---|---:|---:|---:|
| batch MoE | 5.568,21 ms | 52,7% | 576 |
| batch GDN | 3.632,43 ms | 34,3% | 14.075 |
| QSA projections | 618,42 ms | 5,8% | 16.896 |
| QSA output | 226,37 ms | 2,1% | 4.608 |
| QSA attention | 177,07 ms | 1,7% | 3.072 |
| dois HC | 252,98 ms | 2,4% | 768 |
| restante | 180,14 ms | 1,7% | — |

Os contadores revelam o problema estrutural:

- `vk_gdn_recurrence_decode`: `36 × 128 = 4.608` dispatches;
- `ssm_out` Q6_K: também 4.608 dispatches;
- QSA é chamada 1.536 vezes (`12 × 128`), desdobrando-se em dezenas de
  milhares de dispatches;
- o MoE “fundido” faz 47 GEMVs grandes de 58,56 ms; ele processa os pares
  token/slot, mas não reutiliza tiles de pesos como grouped GEMM.

Log: `/tmp/qwen-8700g-current-prefill-profile-20260902.log`, SHA-256
`56b4d58ba6cad8b7e8d0525fe482e0805d7cd72726367d2926a89c434f07fab2`.

## 3. O que a implementação anterior realmente entregou

### 3.1 Acertos que devem permanecer

- O caminho normal agora funciona sem uma linha de `DS4_QWEN_VULKAN_*=1`.
- O chunk automático selecionou 128 de forma coerente com a memória livre.
- DP4, rows4, router paralelo e `ssm_out` Q6×Q8 estão ativos por capacidade.
- Rowlists, output tiled e output argmax regressivos estão em quarentena.
- O SPIR-V atual de
  `vk_matvec_iq2_xs_q8_k_selected_rows4.spv`, SHA-256 `5a4ff3e9...403ee`,
  contém duas instruções `OpSDot`.
- A saída do prompt representativo é coerente e o executor continua
  device-resident.

Isso resolve o problema de produto “tudo vira opt-in”. As próximas mudanças
devem respeitar a mesma regra: uma única rota de produção, com fallback de
diagnóstico opt-out e prazo para remoção.

### 3.2 O MoE fundido não está no decode medido

`qwen_vulkan_moe_experts()` tenta `ds4_gpu_qwen_moe_fused_gate_up_tensor()` e
`ds4_gpu_qwen_moe_down_reduce_tensor()`, mas, se qualquer uma retornar zero,
segue para gate/up/down separados. O perfil atual contém 94 dispatches IQ2 e
48 IQ4 `selected_rows4`, além de SwiGLU e weighted sum, e **nenhum shader
fundido no decode**.

Há dois problemas de engenharia:

1. O seletor não informa por que a rota fundida foi recusada: contrato,
   endereço, stride, capacidade, pipeline ou dispatch ficam indistinguíveis.
2. A mensagem `fused ... active` é impressa dentro do wrapper quando uma
   chamada de prefill funciona; ela não garante que o decode posterior usa a
   mesma rota.

Antes de retunar o shader, o wrapper precisa retornar um enum de causa e
publicar contadores `attempted/selected/fallback` por shape. Uma otimização que
não alcança o hot path não pode ser declarada concluída.

### 3.3 O shader fundido IQ2 não recebeu integer dot

O source `vk_qwen_moe_fused_gate_up_iq2_xs.comp` ainda:

- expande cada valor IQ2;
- multiplica `signed_g * sx_q[value]` e `signed_u * sx_q[value]` escalarmente;
- faz reduções clusterizadas depois dos loops;
- usa vários arrays compartilhados para quatro linhas.

Seu SPIR-V não declara `DotProductInput4x8BitPacked` e não contém `OpSDot`.
Portanto, promover esse shader como está pode trocar menos dispatches por mais
ALU/LDS e repetir a regressão vista no primeiro teste de fusão.

### 3.4 O “prefill GDN” existe, mas está deliberadamente bypassado

Existe `vk_gdn_recurrence_prefill.comp`, que percorre tokens em ordem causal em
um único dispatch por layer. Contudo, `qwen_vulkan_gdn_recurrence_batch()`
itera `for token` e chama o shader de decode e `ssm_out` para cada linha. O
comentário justifica a escolha por uma diferença de ordem F32 amplificada nas
48 camadas.

Preservar correção foi a decisão certa. O erro é aceitar essa solução como
estado final. Decode e prefill devem compartilhar a mesma rotina GLSL de
recorrência e a mesma ordem de instruções; o prefill deve apenas envolver essa
rotina em um loop causal. Assim, a equivalência deixa de depender de duas
implementações manualmente sincronizadas.

### 3.5 A QSA de batch ainda é um loop de decode

No ramo full-attention do executor em batch, `qwen_vulkan_full_attention_device`
é chamado dentro de `for (t = 0; t < n_tokens; t++)`. Isso explica exatamente
os 1.536 grupos de QSA e os 16.896 dispatches de projeção em N=128. O gargalo
de prefill não será resolvido por aumentar o chunk: hoje, um chunk maior apenas
grava mais trabalho escalar no mesmo command buffer.

### 3.6 A rowlist local não implementa o algoritmo do Strix Halo

A implementação local:

- usa dois micro-dispatches para count/scan e scatter;
- armazena cada entrada como `u32x4` de 16 bytes, mais `entry_of`;
- lança uma workgroup por linha de saída e por entrada;
- grava gate e up em buffers F32 separados;
- grava down em `down_slots` e também em `partials`;
- faz um segundo passe para voltar a token/slot e somar pesos.

A rowlist do fork Strix Halo cria uma entrada compacta
`(token << 16) | slot` em um único scratch e é consumida por um **MUL_MAT_ID
tiled/grouped**, que reutiliza o tile do expert para várias linhas. A rowlist
não é a otimização; ela apenas viabiliza o grouped GEMM. Copiar o prepass sem
copiar o consumidor explica por que o A/B local caiu de 4,21 para 2,89 tok/s.

## 4. O que é transferível do fork Strix Halo

Referência inspecionada:
[Nathanw1014/strix-halo-llamacpp](https://github.com/Nathanw1014/strix-halo-llamacpp),
incluindo `BRANCHES.md`, issue 2 e sources das branches
`vulkan-mmid-rowlists`, `vulkan-concat-transpose`,
`vulkan-mmid-scale-epilogue`, `vulkan-fuse-silu-mul` e `feat/fa-p-hoist`.

### 4.1 Diferença de hardware

| característica | Ryzen 7 8700G | Strix Halo da referência |
|---|---:|---:|
| GPU | Radeon 780M, RDNA 3 | Radeon 8060S, RDNA 3.5 |
| CUs | 12 | 40 |
| memória | DDR5-8000, 2 canais | LPDDR5x-8000, 256-bit |
| banda teórica | 128 GB/s | 256 GB/s |
| banda local medida | 108–110 GB/s READ | não transplantar diretamente |
| TDP da plataforma | 65 W default | 120 W |

A 8700G já entrega cerca de 85% da banda teórica no microbench READ. O alvo
principal não é descobrir uma flag de memória, mas fazer os kernels úteis se
aproximarem desse número. IQ2/IQ4 selecionados estão em apenas ~28–34 GB/s,
enquanto HC Q8 chega perto de 106 GB/s e o output head a ~80 GB/s.

### 4.2 Lições confirmadas pelo fork

| mudança no fork | resultado publicado | aplicação correta no DS4 |
|---|---:|---|
| rowlists + grouped `MUL_MAT_ID` | +8–11% | redesenhar o consumidor; não reativar a rowlist local |
| BM64 | +1,3% | candidato apenas depois de grouped GEMM funcional |
| SMALLN isolado | ~0% | seleção por shape, não flag recomendada |
| TILE16 | -3,8% | não copiar |
| packed INT naquele MMID | -8,5% | não supor que INT sempre vence coopmat em RDNA 3.5 |
| scale no epílogo MMID | +4% | aplicar route weight no epílogo do down |
| `silu(x)*y` fundido | +0,76% E2E | fusão simples e segura, depois dos grandes gargalos |
| concat transpose 32×32 em LDS | operação 12,4×; prefill maior | produzir/consumir layout coalescido no GDN/QSA |
| KV dequant/transpose uma vez | até ~2,6× em prefill profundo | válido para QSA profunda; pouco efeito no decode curto |
| hoist de fragmento P em FA | ganho cresce com profundidade | revisar loops invariantes da atenção, após batch real |
| flags de performance no branch combinado | default-on, `=0` opt-out | mesma política desejada no DS4 |

Também há uma advertência decisiva na issue 2: uma versão caiu de 20,88 para
17,73–18,30 tok/s, com GPU de 99% para ~75%; desligar todas as flags de shader
não mudou o resultado. A suspeita foi sincronização/agendamento CPU–GPU. Logo,
o DS4 precisa medir intervalos ociosos entre submissões além do tempo interno
dos shaders.

## 5. Orçamento de memória e viabilidade da meta

### 5.1 Estimativa de pesos ativos por token

Estimativa construída a partir das dimensões e tipos reais do fixture GGUF.
Ela considera cada peso ativo lido uma vez e não inclui estado, KV, buffers
temporários ou custo de dequantização.

| conjunto | bytes ativos aproximados/token | observação |
|---|---:|---|
| routed MoE (10 experts × 48) | 0,897 GB | gate+up IQ2_XS e down IQ4_NL |
| routers F32 | 0,252 GB | `512×2560×4×48` |
| shared experts | 0,192 GB | gate/up Q5/Q6 e down Q8_0 |
| GDN projections | 1,508 GB | QKV/gate Q5/Q6 e `ssm_out` Q6 |
| GDN alpha/beta F32 | 0,035 GB | duas projeções 2560→48 × 36 |
| dois HC por layer | 0,668 GB | down/up Q8_0 × 2 × 48 |
| QSA nas 12 layers | ~0,454 GB | Q/gate, K, V, output e indexer |
| output head | 0,358 GB | Q4_K 2560→248320 |
| **total mínimo aproximado** | **4,36 GB** | PLE e tráfego não-peso ainda fora |

Com 110 GB/s, `4,36 / 110 = 39,6 ms`. Com a banda teórica de 128 GB/s, o piso
seria 34,1 ms. Em ambos os casos, 40 ms/token não deixa orçamento prático para
o restante do grafo.

### 5.2 Orçamento por estágio

Uma meta honesta para o artefato atual é:

| estágio | atual | alvo após shaders/grafo | economia necessária |
|---|---:|---:|---:|
| MoE | 38,0 ms | 20–23 ms | 15–18 ms |
| GDN | 30,9 ms | 18–21 ms | 10–13 ms |
| HC total | 11,5 ms | 8–9 ms | 2,5–3,5 ms |
| QSA total | 7,8 ms | 5–6 ms | 1,8–2,8 ms |
| output | 4,5 ms | 3,8–4,2 ms | 0,3–0,7 ms |
| demais | 0,7 ms | 0,5 ms | ~0,2 ms |
| **total** | **93,4 ms** | **55–63,7 ms** | **29,7–38,4 ms** |

Isso projeta aproximadamente 15,7–18,2 tok/s. Para cruzar 20 tok/s, o plano
precisa economizar mais 5–14 ms reduzindo bytes de pesos ou usando uma técnica
que gere mais de um token útil por passagem.

## 6. Backlog técnico recomendado

### P0 — tornar seleção e medição inequívocas

Antes de novos shaders:

1. Substituir retorno booleano de seleção por `enum ds4_vk_path_result`, com
   causas como `SELECTED`, `UNSUPPORTED_TYPE`, `BAD_SHAPE`, `BAD_SPAN`,
   `NO_CAPABILITY`, `PIPELINE_MISSING`, `DISPATCH_FAILED`.
2. Manter contadores por família e shape: tentativas, ativações e fallback.
3. Imprimir uma única tabela **depois do primeiro token completo**, não quando
   algum wrapper é chamado pela primeira vez.
4. Fazer o profiler registrar `selected_path_id` junto de cada kernel.
5. Medir p50/p95 de 32 tokens após quatro de warm-up, cinco repetições
   intercaladas, clocks/temperatura e GPU busy.
6. Registrar o tempo entre `end_commands` e o próximo `begin_commands` para
   detectar o padrão de idle da issue 2 do Strix.

Critério de saída: o relatório precisa provar que cada otimização pretendida
foi usada no hot path e por quantos layers. Nenhum novo enable público.

### P1 — MoE decode especializado, com packed dot de verdade

Maior retorno provável na geração.

#### P1.1 Gate+up IQ2 fundido v2

Reescrever o shader fundido para:

- especializar em `hidden=2560`, `ff=640`, `top_k=10`, bloco IQ2=256 e Wave32;
- desempacotar quatro valores assinados em um `uint` e usar
  `dotPacked4x8EXT` tanto para gate quanto para up;
- carregar a ativação Q8_K uma vez por tile e reutilizá-la entre gate/up;
- produzir SwiGLU diretamente, sem buffers globais gate/up;
- eliminar arrays LDS por linha quando shuffle/broadcast de subgroup for mais
  barato;
- usar offsets relativos de 32 bits a partir do base do expert sempre que o
  span permitir, evitando aritmética BDA de 64 bits no loop interno;
- compilar uma variante fixa para IQ2_XS e outra para IQ3_XXS, sem branches de
  formato no hot loop.

O gate de implementação deve exigir `spirv-dis` com `OpSDot` no **shader
fundido**, e não apenas no fallback `selected_rows4`.

#### P1.2 Down IQ4 fundido v2

O down atual continua sendo 13,21 ms. Projetar um kernel que:

- desempacote os valores IQ4_NL em grupos de quatro `int8` e use integer dot
  com Q8_0;
- processe quatro ou oito linhas de saída por workgroup, conforme ocupação;
- acumule os dez slots e aplique o route weight no epílogo;
- escreva apenas o vetor final `[2560]`, sem `partials[10][2560]`;
- preserve ordem determinística de soma dos slots para paridade.

Uma fusão gate→down em um único shader gigante não é recomendada de início:
ela exigiria manter os 640 valores intermediários de dez experts, pressionaria
VGPR/LDS e derrubaria ocupação na GPU de 12 CUs. O desenho inicial deve ter
duas fases: `gate+up+SwiGLU+quantize-mid` e `down+route-reduce`.

#### P1.3 Layout de execução dos experts

O GGUF armazena gate e up em regiões separadas. Criar opcionalmente, no
conversor ou em sidecar versionado, um layout intercalado por tile:

```text
[expert][out_tile][input_block][gate block][up block]
```

Isso mantém o mesmo número de bits dos pesos, melhora localidade da leitura
pareada e remove duas sequências BDA independentes. Não expandir os 512 experts
para F16/Q8: o modelo já ocupa 73,45 GiB e não há margem de RAM.

Gate de desempenho: **MoE ≤25 ms** como primeira entrega; **≤22 ms** como alvo
de fechamento, sem divergência em logits/rotas.

### P2 — GDN recurrence v2 para gfx1103

O shader atual lança 256 threads, mas somente as primeiras 128 processam uma
dimensão de valor. Pior: cada uma dessas 128 lanes percorre Q e K inteiros para
recalcular `q_ss`, `k_ss`, `sqrt` e inversos. Como três value heads compartilham
um qk head, o mesmo trabalho é repetido ainda mais.

#### P2.1 Normalização Q/K uma vez

- Calcular `q_inv` e `k_inv` uma vez para cada um dos 16 qk heads.
- Usar redução Wave32/64 determinística e publicar 32 escalares.
- Reutilizar o resultado nos 48 value heads.
- Preferencialmente produzir Q/K já normalizados no epílogo da convolução ou
  em um prepass único de 16 workgroups.

Esse é um desperdício inequívoco e deve ser o primeiro shader GDN novo.

#### P2.2 Estado em tile LDS de 128×32

Proposta específica para `key_dim=value_dim=128`:

- uma workgroup Wave32 possui 32 colunas de valor;
- carrega um tile `state[128][32]` de 16 KiB para LDS, com lanes contíguas;
- calcula prediction e a projeção de Q sobre o estado decaído;
- calcula `delta`;
- atualiza e grava o tile uma única vez;
- quatro workgroups cobrem cada value head; 192 workgroups por layer dão
  paralelismo suficiente para 12 CUs.

O estado atual é lido três vezes e escrito duas. A identidade:

```text
S_d = decay * S
delta = beta * (v - K^T S_d)
S' = S_d + K * delta
q^T S' = q^T S_d + (q^T K) * delta
```

permite formar a saída sem um terceiro read global de `S'`. Guardar o tile em
16 KiB de LDS reduz o tráfego global ideal para uma leitura e uma escrita do
estado. Validar primeiro a variante 32-colunas; testar 16/64 apenas no harness,
promovendo uma vencedora fixa para gfx1103.

#### P2.3 Um source comum para decode e prefill

Extrair a atualização de um token para um include GLSL único. O decode chama
uma vez; o prefill percorre N tokens dentro do mesmo shader. A ordem de FMA,
redução, sigmoid e RMS deve ser idêntica. Depois:

- substituir 4.608 dispatches de recorrência por 36 em N=128;
- executar `ssm_out` uma vez por layer com `n_tokens=128`, usando o kernel
  tiled, em vez de 4.608 GEMVs;
- comparar estado completo, saída de cada layer e logits, não só token final.

Essa mudança deve ser o maior ganho imediato de **prefill**.

#### P2.4 Projeções GDN multi-output

QKV, z/gate, alpha e beta consomem a mesma entrada, mas os pesos somam mais de
1,5 GB ativos por token. Fundir apenas dispatches não remove esse tráfego.
Portanto:

- um shader multi-output só deve ser mantido se aumentar ocupação ou reduzir
  rereads da ativação sem derrubar a taxa dos pesos;
- especializar faixas de linhas e compartilhar a ativação Q8_K em LDS;
- aplicar bias/coeficientes no epílogo;
- não esperar ganho de dezenas de milissegundos dessa fusão isolada.

Gate de desempenho: recorrência 7,18→**≤4 ms**; GDN completo 30,85→**≤22 ms**
sem trocar os pesos. Alvo final ≤20 ms após a fase de quantização mista.

### P3 — grouped MoE de prefill, não “rowlist GEMV”

Redesenhar do zero e deixar a implementação atual em quarentena até a nova
rota estar pronta:

1. O router produz `counts[512]`.
2. Um único dispatch faz prefix sum, inicializa cursores e espalha uma entrada
   compacta de 32 bits `(token, slot)` por expert.
3. O consumidor lança tiles por expert e por conjunto de linhas compactas.
4. Um tile de peso gate/up é lido uma vez e reutilizado entre 8/16/32 linhas,
   conforme o número real de linhas do expert.
5. SwiGLU e quantização do mid ficam no epílogo do gate/up.
6. Down consome a lista compacta, aplica route scale no epílogo e acumula
   diretamente por token quando a ordem determinística permitir.

Se `rows_per_expert <= 1`, usar o kernel direto de decode. Para lotes médios,
usar grouped integer-dot. Cooperative matrix F16 só entra quando o custo de
dequantizar A é amortizado e o A/B mostrar ganho; o fork mostrou que packed INT
e tile menor podem piorar em outra geometria AMD.

Gate: superar o caminho batch atual em N=32/64/128/256 e profundidades
0/1k/8k, sem regressão em nenhuma forma. Só então substituir e remover a
rowlist antiga.

### P4 — QSA realmente batched e atenção profunda

Primeiro resolver o executor:

- projetar Q/gate, K, V e indexer para todas as linhas do chunk;
- aplicar norm/RoPE/pack em kernels por rows;
- gravar KV em faixas contíguas;
- executar seleção e atenção causal por bloco, sem chamar a função de decode
  128 vezes;
- produzir o layout já esperado pelo consumidor, evitando concat/transpose
  de-coalescido.

Depois aplicar os padrões do Strix Halo para contexto profundo:

- dequantizar/contiguizar KV uma vez para scratch transposto por tile;
- manter P em layout query-major;
- tirar cargas invariantes do loop de tiles de V;
- fixar Wave32 somente onde a redução de `head_dim=256` ganhar no gfx1103;
- separar kernels de decode e prefill, pois a melhor geometria é diferente.

No contexto curto atual, a atenção propriamente dita custa só 0,54 ms; otimizar
FA antes de remover as projeções token-a-token atacaria o lugar errado. No
prefill N=128, projeções e output QSA custam 844,79 ms, contra 177,07 ms da
atenção.

### P5 — HC e shared expert: fundir o grafo, não perseguir o matvec

Os matvecs HC Q8 já movimentam cerca de 668 MB em 6,32 ms, aproximadamente
106 GB/s. Há pouco espaço no kernel de pesos. O restante dos 11,53 ms vem de
RMS, projeções F32, reconstruções e muitas fronteiras.

Prioridades:

- fundir RMSNorm com o epílogo/entrada do primeiro Q8 matvec quando a ordem
  numérica permitir;
- processar os quatro streams HC no mesmo tile;
- fundir SiLU/scale e inject/reduce;
- evitar reconstruir Q8→F32 quando o próximo consumidor aceita Q8;
- no shared expert, fundir gate+up+SwiGLU e down/scale/combine sem materializar
  gate/up separados.

Não declarar vitória por reduzir dispatches se o estágio E2E não cair. Meta
realista para os dois HC: 8–9 ms.

### P6 — artefato de pesos específico para a 780M

Esta fase é necessária para ultrapassar aproximadamente 18 tok/s.

#### P6.1 Router F32

O router lê ~252 MB/token e já custa 2,54 ms. Avaliar uma cópia Q8_0/Q8_K no
artefato de execução:

- medir concordância top-10 e distribuição de margens em corpus amplo;
- comparar logits/NLL e sequência autoregressiva longa;
- considerar top-M aproximado com correção F32 somente das linhas candidatas,
  desde que haja bound seguro para não perder candidato;
- descartar a mudança se a rota divergir além do gate definido.

Economia potencial de bytes: ~185 MB/token.

#### P6.2 GDN Q5/Q6

Converter seletivamente QKV/gate e `ssm_out` para Q4_K ou outro formato que o
DP4 do gfx1103 processe bem pode economizar aproximadamente 0,34 GB/token. A
recorrência acumula erro, portanto o gate deve incluir:

- estado por layer e por posição;
- NLL teacher-forced;
- prompts longos e reset/rewind;
- não apenas igualdade do primeiro token.

#### P6.3 HC Q8

Q8→Q6 nos pesos HC economizaria aproximadamente 23% dos 668 MB ativos. O
matvec atual, porém, já está perto do teto de memória; o novo Q6 precisa manter
throughput alto o bastante para o menor volume vencer o custo de unpack.

#### P6.4 Sidecar de execução

Não alterar o GGUF original in-place. Gerar um sidecar versionado por:

```text
model hash + layout version + quant recipe + target GPU family
```

O loader seleciona automaticamente o sidecar válido e cai no GGUF original se
o hash não casar. Isso permite intercalar gate/up, alinhar tiles e mudar tipos
sem uma floresta de flags.

### P7 — submissão, driver e operação do 8700G

- Pré-gravar o grafo de decode de shape fixo em command buffers reutilizáveis,
  atualizando posição/endereços por buffer de parâmetros ou indirect dispatch.
- Reduzir as 1.882 barreiras por dependência de recurso, não por remoção global.
- Medir GPU busy e gaps de queue; 2.254 dispatches podem ser aceitáveis em um
  command buffer contínuo, mas são perigosos se algum helper forçar submit.
- Fazer A/B isolado com Mesa/RADV mais novo via `VK_DRIVER_FILES` e
  `LD_LIBRARY_PATH`, sem substituir o driver do sistema. Não atribuir 2× ao
  driver: procurar regressões/correções de poucos por cento.
- Manter `DS4_DESKTOP_FRIENDLY=0` somente para benchmark deliberado; registrar
  frequência sustentada da 780M e temperatura.
- CPU e GPU compartilham o envelope de 65 W e a DDR. Afinidade e menos threads
  host podem ajudar clocks/latência, mas offload CPU pesado compete por banda.
- IOMMU off só deve existir como A/B consciente de segurança; o fork mostra
  ganhos pequenos/variáveis e ele não resolve o gargalo atual.

### P8 — MTP/especulação como meta estendida

O checkpoint original pode ter MTP, mas o caminho textual GGUF atual o omite,
como já registrado em `plan_qwen.md`. Além disso, os experimentos DSpark deste
repositório mostram que draft/verify sem break-even pode ser mais lento.

MTP só entra depois de:

- exportar e carregar os tensores corretos;
- implementar snapshot/rollback completo de GDN, PLE e QSA;
- verificar mais de um token por passagem de maneira realmente batched;
- demonstrar `tokens_aceitos / (tempo_draft + tempo_verify)` superior ao decode
  base;
- medir contenção de DDR5 entre proposer e target.

Não contar MTP para fechar a meta de latência base. Ele é a rota plausível para
transformar um target de 17–20 passagens/s em 20–25 tokens úteis/s.

## 7. Ordem de implementação recomendada

| fase | entrega | impacto esperado | condição de avanço |
|---|---|---|---|
| 0 | telemetria de seleção/fallback + baseline p50/p95 | evita otimização fantasma | manifest prova o path por layer |
| 1A | GDN norm once + recurrence LDS/algebra | -3 a -6 ms decode | estado/logits aprovados |
| 1B | MoE fused IQ2/IQ4 DP4 realmente ativo | -8 a -15 ms decode inicialmente | SPIR-V + perfil de alcance |
| 2 | GDN prefill causal em um dispatch + `ssm_out` batched | grande ganho de prefill | equivalência por linha/layer |
| 3 | QSA batched | -dispatches e +prefill | N=32–256 vence |
| 4 | grouped MoE prefill | reduzir 5,57 s do lote | vence todas as formas |
| 5 | HC/shared fusion | -2 a -4 ms decode | estágio E2E, não microbench isolado |
| 6 | sidecar e quantização mista | cruzar 18–20 tok/s | NLL/rotas/long-context |
| 7 | FA profundo, Mesa e graph replay | curva de contexto/p95 | sem regressão curta |
| 8 | MTP | 20–25 tokens úteis/s | break-even positivo |

As fases 1A e 1B são independentes e podem ser desenvolvidas na mesma janela,
mas cada uma deve chegar à rota de produção ou ser removida.

## 8. Política definitiva contra opt-ins permanentes

Uma mudança de performance pode existir em três estados:

1. **Experimento interno:** somente em branch/harness ou prefixo
   `DS4_QWEN_EXPERIMENTAL_*`; nunca recomendado como comando normal.
2. **Produção:** seleção automática por modelo, shape e capability; ligada sem
   variável. Pode ter `DS4_QWEN_DISABLE_*` temporário para diagnóstico.
3. **Descartada:** código, pipeline, SPIR-V, warm-up e flag removidos.

Regras adicionais:

- Nenhum quarto estado “experimental recomendado indefinidamente”.
- Toda experiência recebe prazo de decisão na mesma fase de implementação.
- `DISABLE_*` não é API estável: deve ser removido após duas versões sem
  regressão, salvo fallback de portabilidade comprovadamente necessário.
- Autotune só escolhe entre variantes já aprovadas; não ativa código sem gate
  de correção.
- Uma variável por kernel não é arquitetura. O seletor deve ser uma tabela
  interna por `model fingerprint × GPU family × shape`.
- Se a melhor variante depende do driver, persistir o resultado do autotune em
  cache versionado e validar novamente quando `driverUUID` mudar.

## 9. Gates obrigatórios

### 9.1 Correção

- paridade com oracle CPU por shader e por layer;
- comparação de estado GDN completo após 1, 2, 16, 128 e 512 tokens;
- top-10 ids, pesos e margens do router;
- logits com `max_abs`, RMS e top-k agreement;
- sequência greedy ≥128 tokens em prompts PT/EN/código/matemática;
- reset, rewind, checkpoint e continuação longa;
- ausência de NaN, `DEVICE_LOST`, GPUVM fault e fallback oculto.

### 9.2 Performance

- prompt ENSO desta auditoria, `ctx=32768`, ≥4 warm-up + 32 medidos;
- `Hello` curto somente como smoke, não como número principal;
- prefill N=32/64/128/256 e sweep em profundidade 0/1k/8k/32k;
- cinco repetições intercaladas, publicar p50/p95;
- estágio alvo melhora ≥10% ou E2E ≥3%; regressão de outro estágio <2%;
- registrar dispatches, barreiras, bytes, GB/s, clocks e path escolhido;
- comparar default limpo com default limpo — nunca “baseline sem flags” contra
  “otimizado com seis flags”.

### 9.3 Promoção ou remoção

Uma variante só fecha quando:

- está ativa por default no hardware elegível;
- o log pós-token comprova o alcance;
- o comando normal não precisa de env;
- a documentação aponta o A/B e os hashes;
- o fallback antigo foi mantido apenas por portabilidade ou removido;
- experiências derrotadas tiveram código, SPIR-V e flags apagados.

## 10. Comandos de referência para a próxima rodada

Baseline normal, sem enables:

```bash
env -i PATH="$PATH" HOME="$HOME" \
  DS4_DESKTOP_FRIENDLY=0 \
  ./ds4 --vulkan \
    -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
    -c 32768 --think --temp 0 --seed 42 \
    -p "Explique resumidamente o que é o sistema ENSO, El Niño, La Niña e neutralidade." \
    -n 48
```

Perfil é uma execução separada, nunca o número de throughput publicado:

```bash
env -i PATH="$PATH" HOME="$HOME" \
  DS4_DESKTOP_FRIENDLY=0 \
  DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 \
  ./ds4 --vulkan \
    -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
    -c 32768 --think --temp 0 --seed 42 \
    -p "Explique resumidamente o que é o sistema ENSO, El Niño, La Niña e neutralidade." \
    -n 4
```

O comando de usuário final deve continuar sendo o primeiro. Flags experimentais
só pertencem a scripts A/B versionados e devem produzir uma decisão: promover
ou apagar.

## 11. Fontes externas

- [Strix Halo llama.cpp toolbox — README](https://github.com/Nathanw1014/strix-halo-llamacpp/blob/master/README.md)
- [Branches, resultados e flags do fork](https://github.com/Nathanw1014/strix-halo-llamacpp/blob/master/BRANCHES.md)
- [Source da rowlist compacta no commit `ffe5cb4`](https://github.com/Nathanw1014/strix-halo-llamacpp/blob/ffe5cb4a9e144a16a94a28f88d02c52f6133261f/ggml/src/ggml-vulkan/vulkan-shaders/mmid_row_lists.comp)
- [Issue 2 — regressão de decode por possível agendamento/sincronização](https://github.com/Nathanw1014/strix-halo-llamacpp/issues/2)
- [Especificações oficiais do Ryzen 7 8700G](https://www.amd.com/en/products/processors/desktops/ryzen/8000-series/amd-ryzen-7-8700g.html)
- [Especificações oficiais da plataforma Ryzen AI Halo](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html)

## 12. Conclusão

O estado atual é saudável como base — ~10 tok/s, default automático e sem as
flags regressivas —, mas ainda é uma coleção de GEMVs e loops de decode gravados
em lote. O próximo salto não virá de `AUTOTUNE=1`, de mais flags ou de trocar
um tile isolado. Ele exige:

1. fazer o MoE fundido chegar ao decode e usar packed dot de verdade;
2. remover o trabalho redundante e o tráfego do estado GDN;
3. transformar GDN/QSA/MoE de prefill em operações realmente batched;
4. fundir o grafo HC/shared onde os pesos já estão no teto de banda;
5. reduzir bytes ativos com um artefato específico para a 780M.

Com essas mudanças, 18 tok/s é um alvo técnico forte e 20 tok/s é possível,
mas depende da fase de pesos/layout. Vinte e cinco tok/s não deve ser prometido
para o GGUF atual: ele coincide praticamente com o roofline de leitura da
DDR5-8000 e requer redução adicional de bytes ou mais de um token aceito por
passagem.
