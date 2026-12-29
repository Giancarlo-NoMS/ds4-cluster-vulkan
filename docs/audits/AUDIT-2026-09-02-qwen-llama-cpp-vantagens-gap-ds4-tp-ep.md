# Auditoria: o que o `llama.cpp` Vulkan faz melhor e o que falta ao DS4

Data: 2026-09-02  
Escopo: Qwen3.8-Flash-Next UD-Q2_K_XL, Ryzen 7 8700G, Radeon 780M
(GFX1103/RADV), DDR5-8000  
Documento-base: [rerun DS4 versus llama.cpp](AUDIT-2026-09-02-qwen-llama-cpp-vulkan-vs-ds4-rerun.md)  
Natureza: auditoria de código e dos perfis existentes; nenhuma otimização foi
implementada nesta etapa

## 1. Veredito executivo

O `llama.cpp` não está à frente por uma única opção secreta. A vantagem vem de
quatro decisões combinadas:

1. kernels de matvec quantizado muito mais eficientes, especialmente em
   `MUL_MAT_ID`/MoE;
2. um caminho realmente matricial para MoE de prefill, em vez de repetir o
   matvec de decode para cada `(token, slot)`;
3. uma decomposição do GDN que expõe muito mais paralelismo e mantém o estado
   recorrente em registradores durante um lote;
4. um executor que conhece dependências, escolhe variantes por arquitetura e
   forma fusões, em lugar de inserir uma barreira global antes de quase todo
   dispatch.

No decode, o maior achado é quantitativo e de alta confiança: apenas os dois
matvecs dos experts roteados custam cerca de **29,59 ms/token no DS4** e
**10,53 ms/token no `llama.cpp`**. A diferença de **19,06 ms** explica cerca de
61% do intervalo entre os tempos GPU medidos das duas engines. Somando o shared
expert, a família MoE local explica aproximadamente **22,3 ms** de oportunidade.

O segundo achado é uma correção necessária à leitura do relatório anterior:
os **2,5 ms de `GATED_DELTA_NET` do `llama.cpp` não são comparáveis aos 27,5 ms
do estágio `attn_gdn` do DS4**. No `llama.cpp`, as projeções QKV/Z,
alpha/beta, `ssm_out`, normalizações e convolução aparecem em operações
separadas. A comparação normalizada encontra cerca de 13,45 ms para as grandes
projeções GDN no `llama.cpp`, contra 20,68 ms no DS4; a recorrência propriamente
dita difere por aproximadamente 1,24 ms. O problema GDN existe, mas não é uma
diferença de 10 vezes no decode.

O requisito de **compatibilidade TP-EP é inegociável** e muda a forma de portar
essas ideias. O DS4 não deve copiar o grafo monolítico do `llama.cpp`. Deve
portar as técnicas de kernel e planejamento para uma camada local que respeite
um contrato explícito de ownership, produção de partials e fences de transporte.
Hoje há ainda uma lacuna funcional: o caminho Qwen rejeita qualquer `tp.role`
em `ds4.c:70345-70351`; portanto, o contrato TP-EP Qwen precisa ser criado antes
de cristalizar os novos ABIs de MoE e do executor. O mesmo vale para o futuro
MTP em GGUF separado: os novos ABIs de estado precisam nascer transacionais,
mesmo que a implementação completa de TP-EP e MTP venha depois do trabalho de
desempenho.

Prioridade recomendada:

| ordem | frente | motivo |
|---:|---|---|
| P0 | seams TP-EP/MTP + medição comparável | evita refazer os ABIs, sem desviar agora para implementar o cluster |
| P1 | matvec/MoE de decode | maior diferença medida: ~22,3 ms incluindo shared gate/up |
| P2 | grouped MoE de prefill | maior estágio do prefill: 2,663 s no lote de 75 tokens |
| P3 | GDN recorrente column-sharded + estado persistente no prefill | diferença estrutural e enorme no lote |
| P4 | família única de matvec ajustada por GFX1103 | recupera ~7--10 ms em GDN/QSA/head e reduz duplicação |
| P5 | executor com hazards/fusões e nós externos TP | remove barreiras desnecessárias sem quebrar transporte |
| P6 | HC e QSA batched | ganhos menores, mas necessários depois dos gargalos principais |
| P7 | TP-EP Qwen completo | deve ser a primeira frente funcional após a paridade local |
| P8 | MTP e integração MTP sobre TP-EP | usa a base distribuída e transacional já estabilizada |

Uma meta honesta para o artefato atual é primeiro chegar a **15,5--16,5 t/s**,
isto é, paridade com o `llama.cpp`. **20 t/s** exige no máximo 50 ms/token e
provavelmente também redução de bytes ativos. **25 t/s** exige 40 ms/token,
abaixo do piso de aproximadamente 42,8 ms para ler 4,36 GB a 101,9 GB/s; não é
meta realista para um token por passagem com o layout/quantização atual.

**Ordem pós-desempenho recomendada:** TP-EP Qwen primeiro, MTP depois. Durante
P1--P6 devem ser implementadas apenas as interfaces que evitam retrabalho:
partição explícita, nós de fence externa e `begin/commit/rollback` de estado.

## 2. Evidência e limites da comparação

### 2.1 Identidades auditadas

| componente | identidade |
|---|---|
| DS4 | commit `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b`, worktree com mudanças locais |
| binário DS4 | SHA-256 `d286a41f42c0f5ed7a4cc1e146a8ee1892dd84747ed66a7fb8c186101be3163f` |
| `llama.cpp` | commit `159b741427337a2e9a58b08121001545d66b5825` |
| `llama-cli` | SHA-256 `5c04648f5fb6ff68a9dcc6fde33ec9672c0b457ceea8a3e035be5f26e7d0fd6c` |
| Vulkan | 1.4.350; RADV PHOENIX, Mesa 26.1.3; Radeon 780M integrada |

O checkout do `llama.cpp` tem um script de benchmark não rastreado, mas o
código auditado corresponde ao `HEAD` acima e o binário tem identidade própria.

### 2.2 Resultado fim a fim

| engine | prefill | geração | tempo E2E por token de geração |
|---|---:|---:|---:|
| DS4, p50 de 5 runs | 13,91 t/s | 10,22 t/s | 97,85 ms |
| `llama.cpp` | 33,6 t/s | 16,3 t/s | 61,35 ms |
| razão DS4/llama | 41,4% | 62,7% | -- |

Nos perfis com timestamps, os três tokens steady-state do `llama.cpp` mediram
61,530, 59,601 e 60,305 ms, média **60,479 ms**. O DS4 ficou em
aproximadamente **91,6--92,0 ms GPU/token**. A diferença GPU observada é,
portanto, aproximadamente **31,3 ms/token**. O perfil do `llama.cpp` reduz o
throughput fim a fim e não deve substituir o run limpo; serve apenas para a
decomposição interna.

### 2.3 Regra para interpretar a tabela seguinte

O logger do `llama.cpp` atribui tempo a uma operação lógica do grafo, não
publica o número físico de `vkCmdDispatch`. Assim:

- tempos de mesma forma, tipo e contagem podem ser comparados;
- contagens lógicas do `llama.cpp` não podem ser comparadas diretamente aos
  2.254 dispatches informados pelo DS4;
- os deltas da tabela são **não aditivos**, porque o `llama.cpp` também paga
  `GET_ROWS`, `CPY`, views e outros nós que o perfil do DS4 agrupa de outro modo.

### 2.4 Comparação normalizada do decode

Valores do `llama.cpp` são a média dos três tokens steady-state do perfil.

| trabalho lógico comparável | DS4 | `llama.cpp` | diferença DS4 | confiança |
|---|---:|---:|---:|---|
| MoE gate/up IQ2_XS + IQ3_XXS, 96 ops | 16,14 ms | 5,57 ms | **+10,57 ms; 2,90x** | alta |
| MoE down IQ4_NL, 48 ops | 13,45 ms | 4,97 ms | **+8,48 ms; 2,71x** | alta |
| MoE roteado subtotal | **29,59 ms** | **10,53 ms** | **+19,06 ms; 2,81x** | alta |
| shared gate+up+SwiGLU, 48 layers | 4,66 ms | ~1,41 ms | **~+3,25 ms; 3,3x** | média; `GLU` é agregado |
| GDN QKV/Z Q5_K + `ssm_out` Q6_K | 20,68 ms | 13,45 ms | **+7,23 ms; 1,54x** | alta |
| GDN recorrência | 3,74 ms | 2,50 ms | +1,24 ms | média; limites de fusão diferentes |
| GDN conv/SILU | 1,50 ms | 0,29 ms | +1,21 ms | média |
| QSA projeção Q5_K principal | 3,25 ms | 2,30 ms | +0,95 ms | alta |
| QSA saída Q5_K | 1,76 ms | 1,20 ms | +0,56 ms | alta |
| output Q4_K 248.320x2.560 | 4,45 ms | 3,00 ms | +1,45 ms | alta |

Os tempos do `llama.cpp` que fundamentam a tabela são, por token:

- IQ2_XS roteado: 5,541 / 5,403 / 5,373 ms;
- IQ3_XXS roteado: 0,129 / 0,130 / 0,130 ms;
- IQ4_NL roteado: 5,116 / 4,938 / 4,845 ms;
- shared Q5_K `640x2560`, 94 projeções: 1,314 / 1,220 / 1,211 ms;
  o layer Q6 acrescenta ~0,029 ms e a metade atribuível das 96 operações
  `GLU` acrescenta aproximadamente 0,132 ms;
- GDN Q5_K `10240x2560` + `6144x2560` e Q6_K `2560x6144`:
  média combinada 13,455 ms;
- `GATED_DELTA_NET`: 2,492 / 2,487 / 2,530 ms;
- `SSM_CONV_SILU`: 0,331 / 0,228 / 0,322 ms;
- output Q4_K: 3,001 / 2,999 / 3,003 ms.

## 3. Correção de atribuição: o GDN não é 27,5 contra 2,5 ms

O grafo Qwen do `llama.cpp` constrói separadamente:

- QKV e Z em `qwen4exp.cpp:443-456`;
- beta e alpha em `qwen4exp.cpp:867-885`;
- convolução e SiLU em `qwen4exp.cpp:887-907`;
- L2 de Q/K em `qwen4exp.cpp:936-945`;
- recorrência em `qwen4exp.cpp:952`;
- RMS/gate de saída em `qwen4exp.cpp:954-959`;
- projeção `ssm_out` em `qwen4exp.cpp:962-963`.

O rótulo `GATED_DELTA_NET` cobre o núcleo recorrente, enquanto o estágio
`attn_gdn` do DS4 cobre toda a cadeia. A conclusão correta é:

1. as projeções densas do DS4 são cerca de 7,2 ms mais lentas;
2. a recorrência ainda é aproximadamente 1,2 ms mais lenta no decode;
3. a convolução custa mais aproximadamente 1,2 ms;
4. a recorrência passa a ser um problema muito maior no **prefill**, por causa
   da movimentação repetida do estado, descrita na seção 6.

Não se deve orientar uma refatoração com base no delta falso de 25 ms. Isso
levaria a otimizar o shader recorrente enquanto o MoE e os matvecs densos, que
explicam a maior parte do déficit, permaneceriam intactos.

## 4. Achado P1: a principal vantagem está nos matvecs MoE de decode

### 4.1 O que o `llama.cpp` faz melhor

O shader genérico de matvec do `llama.cpp` tem uma família parametrizada por
`BLOCK_SIZE`, `NUM_ROWS` e `NUM_COLS`
(`vulkan-shaders/mul_mat_vec_base.glsl:89-92`). Para GFX1103:

- o backend escolhe explicitamente quatro rows para RDNA3 em
  `ggml-vulkan.cpp:5292-5297`;
- a ativação é carregada em vetores e as contribuições ficam em registradores
  (`mul_mat_vec.comp:45-114`);
- o loop K é desenrolado em blocos de 4 e depois 2
  (`mul_mat_vec.comp:160-240`);
- a redução acontece no final, preferencialmente com operações de subgroup
  (`mul_mat_vec_base.glsl:93-128`).

No caminho `MUL_MAT_ID`, o id do expert é resolvido uma vez por workgroup e o
offset da matriz é derivado uma vez em `mul_mat_vec_base.glsl:47-86`. A escala
do roteador pode ser aplicada no epílogo do próprio matvec
(`mul_mat_vec_base.glsl:104-115`). O executor reconhece a sequência
`MUL_MAT_ID + MUL` como `MUL_MAT_ID_MUL`
(`ggml-vulkan.cpp:17730-17734`).

Para a Radeon 780M, o código também tenta quantizar a ativação para Q8_1 e usar
integer dot quando K >= 2048 (`ggml-vulkan.cpp:9550-9597` e
`ggml-vulkan.cpp:10586-10612`). Isso vale inclusive para projeções Q5_K; o nome
`MUL_MAT_VEC` do perfil descreve o nó lógico, não prova que o shader interno
usou ativação F32.

### 4.2 O que o DS4 faz hoje

Os shaders selecionados do DS4 colocam a ativação e partes do peso em LDS a
cada bloco e executam duas barreiras de workgroup por bloco:

- IQ2_XS: `vk_matvec_iq2_xs_q8_k_selected_rows4.comp:91-170`;
- IQ4_NL: `vk_matvec_iq4_nl_q8_0_selected_rows4.comp:72-115`;
- Q5_K denso: `vk_matvec_q5_k_q8_k_dp4_rows4.comp:63-118`.

Além disso, quando a arena está fragmentada, IQ2/IQ4 consulta a tabela BDA do
expert dentro do loop de blocos
(`vk_matvec_iq2_xs_q8_k_selected_rows4.comp:98-104` e
`vk_matvec_iq4_nl_q8_0_selected_rows4.comp:78-84`). No `llama.cpp`, o offset do
expert é estável durante todo o workgroup.

O uso de LDS não é intrinsecamente errado, mas a medição mostra que, nessas
formas curtas e com quatro rows, as barreiras e a ocupação perdida custam mais
do que o reuso obtido. O resultado efetivo é apenas ~28--34 GB/s nos kernels
IQ2/IQ4 do DS4, enquanto o `llama.cpp` entrega 556--573 GFLOP/s no IQ2 e
307--324 GFLOP/s no IQ4 nessa mesma GPU.

### 4.3 Refatoração indicada

Criar uma família comum `matvec_quant_gfx11` com especializações de compilação,
não shaders independentes copiados:

- `quant_type`: IQ2_XS, IQ3_XXS, IQ4_NL, Q4_K, Q5_K, Q6_K;
- `activation_type`: F32, Q8_0, Q8_K/Q8_1;
- `rows_per_wg`: 1, 2, 4 e, apenas quando medido, 8;
- `cols_per_wg`: 1 para decode e opções matriciais para batch;
- redução por Wave32/subgroup;
- caminho sem LDS da ativação para K=640/2560;
- base/stride do expert calculados antes do loop K;
- escala/bias opcionais apenas como epílogo interno selecionado pelo grafo.

O primeiro protótipo deve reproduzir a estratégia register-heavy do
`llama.cpp`, não tentar fundir gate+up novamente. A própria evidência do DS4 em
`ds4_vulkan.c:3889-3895` diz que o gate+up fundido perdeu no decode e no lote.
Fusão e eficiência do loop K são problemas diferentes.

Metas por token no 8700G:

| kernel | atual | gate para promoção | referência llama |
|---|---:|---:|---:|
| IQ2_XS+IQ3 gate/up | 16,14 ms | <= 7,0 ms | 5,57 ms |
| IQ4_NL down | 13,45 ms | <= 6,0 ms | 4,97 ms |
| shared gate/up+SwiGLU | 4,66 ms | <= 1,8 ms | ~1,41 ms |
| routed subtotal | 29,59 ms | <= 13,0 ms | 10,53 ms |

Esses gates deixam alguma margem para a arquitetura simples do DS4 e, ainda
assim, recuperam a maior parte da diferença real.

## 5. Achado P2: o prefill do `llama.cpp` é matricial por expert

No lote de 75 tokens do DS4:

- `batch_moe`: 2.662,56 ms, 50,6% do tempo GPU;
- IQ2/IQ3 gate/up: 1.171,00 ms;
- IQ4 down: 980,34 ms;
- shared gate/up: 321,71 ms.

O caminho default do DS4 ainda usa buffers
`[token][slot][expert_mid_dim]` e
`[token][slot][out_dim]` (`ds4_vulkan.c:3795-3803`). Isso executa kernels de
matvec selecionado para todos os pares, mas não transforma os tokens que
atingem o mesmo expert em uma pequena multiplicação matriz-matriz.

O `llama.cpp`, para batch maior que o limite do caminho vetorial:

1. conta o uso por expert;
2. compacta/hoista ids de linha quando cabem em 16 bits
   (`ggml-vulkan.cpp:10216-10222`);
3. reutiliza scratch previamente alocado
   (`ggml-vulkan.cpp:10365-10398`);
4. quantiza a ativação para Q8_1 quando há integer dot
   (`ggml-vulkan.cpp:10504-10517`);
5. chama um `ggml_vk_matmul_id` matricial por expert
   (`ggml-vulkan.cpp:10531-10539`).

Nos chunks do perfil do `llama.cpp`, os experts roteados consumiram cerca de:

| batch | IQ2+IQ3+IQ4 | custo por token do chunk |
|---:|---:|---:|
| 42 | 592,1 ms | 14,1 ms/token |
| 28 | 340,4 ms | 12,2 ms/token |

No DS4, apenas IQ2+IQ3+IQ4 consumiram 2.151,3 ms para 75 tokens, ou
**28,7 ms/token**, aproximadamente duas vezes o custo normalizado do chunk 42.

### 5.1 Por que reativar `MOE_ROWLISTS` não resolve

O rowlist Qwen atual está corretamente quarentenado após regredir MoE de 97
para 312 ms (`ds4_vulkan.c:3610-3613`). Ele agrupa entradas, mas continua
despachando uma saída por par/row:

- gate/up usa grid `expert_mid_dim x n_pairs`
  (`ds4_vulkan.c:3727-3728`);
- down usa grid `out_dim x n_pairs` e materializa
  `n_pairs * out_dim * sizeof(float)` de scratch
  (`ds4_vulkan.c:3744-3755`, `3784-3791`).

Isso é rowlist, não grouped GEMM. A solução nova pode reutilizar a fase de
count/scan, mas precisa mudar o consumidor:

- compactar `(token, slot)` por expert;
- empacotar uma tile de ativações do mesmo expert;
- quantizar cada ativação uma vez;
- executar uma tile MxK por KxN, com M adaptado ao número de hits do expert;
- aplicar `SwiGLU` e o peso do roteador no epílogo quando numericamente seguro;
- acumular diretamente um partial por token, evitando `n_pairs*out_dim` quando
  possível.

As tiles devem ser selecionadas automaticamente para M=1/2/4/8/16/32. Não se
deve criar mais uma flag de usuário. Se M=1, a rota cai naturalmente no kernel
de decode vencedor; se M>=2, usa MMVQ/coopmat somente quando o microbench da
forma real vencer.

## 6. Achado P3: o layout do GDN do `llama.cpp` é estruturalmente superior

### 6.1 Decode: muito mais paralelismo do núcleo recorrente

O DS4 lança um workgroup de 256 threads por value head. Apenas as primeiras
`value_dim` lanes processam colunas e cada lane percorre as 128 linhas do
estado (`vk_gdn_recurrence_common.glsl:36-50`, `110-130`). São apenas 48
workgroups longos para a recorrência do modelo.

O shader do `llama.cpp` particiona por `(head, sequência, grupo de colunas)`.
Cada lane guarda `ROWS_PER_LANE` elementos da coluna em registradores
(`gated_delta_net.comp:95-114`), faz as reduções por subgroup
(`gated_delta_net.comp:65-92`) e grava o estado uma única vez no final
(`gated_delta_net.comp:184-188`). Essa decomposição expõe ordens de magnitude
mais workgroups menores para os 12 CUs da 780M.

No DS4, cada elemento do estado é lido no primeiro loop, lido novamente no
segundo e então escrito (`vk_gdn_recurrence_common.glsl:116-127`). A otimização
2R+1W melhorou o caminho anterior, mas o estado ainda não vive em registradores
através da atualização completa.

Refatoração indicada:

- transpor ou fornecer uma view column-major do estado recorrente;
- workgroup por `(head, column_tile)`;
- cada lane segura uma pequena shard das linhas em VGPRs;
- previsão, update e `q^T S'` usam essa shard sem segunda leitura global;
- um kernel separado faz RMS/gate de saída por head.

Separar a normalização parece contraintuitivo, mas remove a dependência global
entre todas as colunas que hoje força o kernel monolítico por head. O custo de
um dispatch leve pode ser menor do que a falta de ocupação do núcleo inteiro;
isso deve ser decidido por timestamps, não por preferência estética.

### 6.2 Prefill: o DS4 ainda relê o estado por token

O shader batched atual apenas envolve a mesma rotina de decode num loop:

```glsl
for (uint token = 0u; token < pc.n_tokens; ++token) {
    gdn_update_one_token(token);
}
```

Isso está em `vk_gdn_recurrence_prefill.comp:45-48`. Como
`gdn_update_one_token` faz 2R+1W do estado, o lote recarrega e regrava o estado
a cada token. No perfil de 75 tokens, somente `vk_gdn_recurrence_prefill`
consumiu **288,32 ms**.

O `llama.cpp` carrega `s_shard` antes do loop de tokens, atualiza-o em
registradores em `gated_delta_net.comp:121-182` e grava apenas o estado final
quando `K==1`. Nos chunks 42 e 28, todo `GATED_DELTA_NET` das 36 camadas custou
7,63 e 5,43 ms, respectivamente. Mesmo reconhecendo diferenças de fronteira e
snapshot, o contraste é grande demais para ser ruído de medição.

O novo prefill GDN deve, portanto:

1. carregar a shard do estado uma vez;
2. iterar causalmente pelos T tokens em registradores;
3. emitir a saída de cada token;
4. salvar somente o estado final, salvo quando rollback/MTP pedir snapshots;
5. preservar o mesmo resultado de continuação autoregressiva.

Essa mudança é mais importante para prefill do que tentar reduzir novamente o
número já pequeno de dispatches GDN.

### 6.3 Convolução

O `llama.cpp` reconhece e funde `SSM_CONV + SILU`
(`ggml-vulkan.cpp:17761-17773`), medindo ~0,29 ms no decode. O DS4 mede
~1,50 ms. Um kernel conv+SiLU com ring-state contíguo é um alvo independente e
de baixo risco após a nova recorrência.

## 7. Achado P4: o DS4 precisa de seleção por forma, não de opt-ins

O `llama.cpp` tem uma política interna de seleção baseada em:

- fabricante e arquitetura;
- tipo quantizado;
- K, N e número de rows;
- suporte a integer dot, subgroup e cooperative matrix;
- custo de quantizar a ativação.

Exemplos concretos são a seleção RDNA3 de quatro rows
(`ggml-vulkan.cpp:5274-5307`) e a decisão MMVQ por fabricante/forma
(`ggml-vulkan.cpp:9550-9597`). O usuário não precisa escolher manualmente a
implementação de cada multiplicação.

No DS4, as experiências produziram vários caminhos e variáveis de ambiente,
mas o próprio perfil já prova quais famílias perderam. A política desejada é:

- uma rota de produção automática por
  `(GPU family, quant, M, N, K, alignment, TP ownership mode)`;
- micro-autotune apenas para alternativas matematicamente equivalentes;
- cache persistente da decisão por fingerprint do dispositivo e versão do
  shader;
- `DISABLE_*` temporário para diagnóstico, não `ENABLE_*` para obter o caminho
  rápido normal;
- variante derrotada removida ou mantida somente no harness, com data e razão.

Especificamente, `MOE_ROWLISTS`, `OUTPUT_TILED` e `OUTPUT_ARGMAX` não devem
voltar ao default sem uma implementação nova que vença paridade e desempenho.
Ligar as versões atuais não é uma etapa do plano.

## 8. Achado P5: o executor do `llama.cpp` conhece hazards e fusões

O DS4 ainda insere uma barreira global
`ALL_COMMANDS -> ALL_COMMANDS` antes de cada dispatch normal
(`vulkan/vk_pipeline.c:587-600`, `661-671`). As exceções dependem do caller
marcar manualmente o próximo dispatch como independente
(`vulkan/vk_pipeline.c:540-542`, `684-710`). O resultado medido é:

- decode: 2.254 dispatches / 1.882 barreiras por token;
- prefill 75: 23.566 dispatches / 20.482 barreiras.

O `llama.cpp` registra leituras e escritas pendentes, detecta sobreposição de
buffer/range e sincroniza apenas quando existe RAW/WAR/WAW real
(`ggml-vulkan.cpp:15701-15787`). Também:

- reordena o grafo respeitando dependências e padrões de fusão
  (`ggml-vulkan.cpp:18011-18130`);
- forma `MULTI_ADD`, `MUL_MAT_ADD`, `MUL_MAT_ID_MUL`, `RMS_NORM_MUL`,
  `SSM_CONV_SILU` e fusões top-k (`ggml-vulkan.cpp:17702-17790`);
- agrupa submissions por custo e quantidade de nós para sobrepor construção de
  command buffers e GPU (`ggml-vulkan.cpp:17619-17637`).

O DS4 não precisa importar GGML ou C++. Precisa de um IR pequeno em C:

```text
node = op + pipeline_variant + grid + push_constants
       + read_ranges[] + write_ranges[]
       + ownership(rank/base/count) + external_fence
```

O planner pode então:

1. inserir buffer barriers apenas nos hazards reais;
2. manter dispatches independentes adjacentes;
3. reconhecer epílogos/fusões aprovados;
4. capturar/repetir ilhas estáveis de decode;
5. impedir reordenação através de um nó de rede TP.

Remover barreiras globalmente por flag é incorreto. A unidade de decisão deve
ser o range de buffer, e uma borda TP deve ser uma dependência explícita.

## 9. Achado P6: HC e QSA

### 9.1 Hyper-connections

O DS4 gasta ~11,68 ms/token nos dois estágios HC e registra 384 dispatches em
cada um. O grafo do `llama.cpp` expressa HC como RMSNorm, projeções low-rank,
SiLU, sigmoid, multiplicação, redução e injeção
(`qwen4exp.cpp:264-333`). O executor pode então aplicar `RMS_NORM_MUL` e
`MULTI_ADD` automaticamente.

Depois de MoE/GDN, devem ser avaliadas duas fusões específicas:

- grouped RMSNorm + scale + projeção down;
- redução dos streams + injeção, sem materializar intermediários completos.

Elas precisam manter pontos de corte TP explícitos. Shared expert e residual
remoto não podem ser somados definitivamente antes de chegar o partial do peer.

### 9.2 QSA no prefill

O executor batched do DS4 chama o caminho de atenção full uma vez por token em
`ds4.c:61137-61155`. Para 75 tokens e 12 layers QSA isso gera 900 invocações:

- 9.900 dispatches de `qsa_proj`;
- 5.400 de `qsa_indexer`;
- 1.800 de `qsa_attention`;
- 2.700 de `qsa_out`;
- 1.800 de `qsa_select`.

O `llama.cpp` mantém a dimensão de tokens no grafo e executa
`FLASH_ATTN_EXT` batched. O DS4 deve criar uma API QSA batch verdadeira, com
projeções MxK, atualização contígua de KV/indexer e atenção por bloco.

Não se deve concluir que o `llama.cpp` é dez vezes mais rápido em toda QSA a
partir dos 0,16 ms rotulados como `FLASH_ATTN_EXT` no decode: parte do custo
está em `GET_ROWS`, `CPY`, top-k e preparação de cache. O achado comprovado é a
serialização por token no prefill do DS4, não uma razão exata do estágio QSA.

## 10. TP-EP: contrato obrigatório para todas as otimizações

### 10.1 Estado atual

O DS4 já tem uma arquitetura TP-EP funcional para outras famílias:

- model map mantém layers completos e somente o intervalo contíguo de experts
  pertencente ao rank (`ds4.c:7987-8020`);
- o slab expõe views por layer/gate e callbacks de exchange
  (`ds4.c:71646-71717`);
- a política estabelecida replica o router, calcula
  `owned intersect selected` e troca um único partial F32 de 16 KiB por gate,
  nunca pesos (`docs/plan.md:697-723`);
- há testes de que a soma dos partials 50/50 e 60/40 reproduz world=1
  (`tests/test_vulkan_parity.c:7045-7052`, `7894-7922`).

O executor Qwen, porém, retorna erro quando `tp.role != NONE`
(`ds4.c:70345-70351`). Seu contrato MoE atual recebe o total de experts e
tabelas BDA completas, mas não recebe rank/base/count
(`ds4_vulkan.c:3967-4041`). O rowlist Qwen também fixa `n_owned` ao total em
`ds4_vulkan.c:3672-3714` e `3760-3780`.

Logo, compatibilidade TP-EP Qwen não é algo que se possa "validar depois"; há
um ABI ausente.

### 10.2 ABI local recomendado

Todo operador MoE novo deve receber uma descrição de partição explícita:

```c
struct ds4_expert_partition {
    uint32_t global_count;
    uint32_t first_global;
    uint32_t local_count;
    uint32_t rank;
};
```

O formato concreto pode mudar, mas as invariantes não:

- ids do router permanecem globais;
- o kernel testa ownership antes de tocar pesos;
- o endereço local usa `global_id - first_global`;
- zero experts selecionados localmente é sucesso e produz partial zero;
- a ordem de acumulação local é determinística;
- a saída local é `[token][n_embd]` F32 pronta para exchange/reduce;
- pesos nunca atravessam a rede no hot path.

Para grouped prefill, a fase count/compact deve filtrar ownership **antes** de
formar as tiles. Cada entrada compacta precisa preservar `(token, slot,
global_expert, local_expert)` ou uma codificação equivalente. O rank não deve
alocar scratch proporcional aos experts remotos.

### 10.3 Nós externos no planner

O IR sugerido deve modelar explicitamente:

```text
ROUTER_REPLICATED
LOCAL_EXPERTS(partition)
TP_PUBLISH_PARTIAL(layer, gate, seq)
TP_WAIT_PEER(layer, gate, seq)
TP_REDUCE
SHARED/HC_CONTINUE
```

`TP_WAIT_PEER` é uma fence externa: o otimizador não pode mover um consumidor
para antes dela. Ao mesmo tempo, o wait deve ser colocado o mais tarde
possível, permitindo executar shared expert, preparação HC ou outro trabalho
independente enquanto o peer calcula/transfere o partial.

### 10.4 O que pode e não pode ser fundido sob TP-EP

| transformação | TP-EP | condição |
|---|---|---|
| novo loop K / rows4 / Q8_1 / subgroup | segura | puramente local ao expert owned |
| gate+up+SwiGLU local | segura | saída permanece local |
| down + peso do router | segura | produz partial local determinístico |
| grouped GEMM por expert | segura | compactação filtra ownership e rebasa ids |
| router top-k | segura | router replicado e seleção idêntica nos ranks |
| routed + shared final | condicional | shared não pode ser contado em ambos os partials |
| HC combine antes do peer | insegura | consome resultado global ainda incompleto |
| buscar peso de expert remoto | rejeitada | viola o protocolo e custa muito mais que partial F32 |
| reordenar através de `TP_WAIT` | insegura | quebra dependência externa |

### 10.5 Validação TP-EP obrigatória

Durante as fases de desempenho, cada mudança de MoE/planner deve passar pelo
teste sintético de partição e soma de partials, mesmo que o executor Qwen ainda
não abra uma sessão de cluster. Depois da Fase 6, a promoção TP-EP requer também
os testes reais TCP/RDMA:

1. world=1 versus `rank0_partial + rank1_partial` em 50/50, 60/40 e 65/35;
2. seleções com todos os slots locais, todos remotos e mistura local/remota;
3. batches 1, 2, 4, 28, 42, 75 e 128;
4. ids na fronteira `first_global-1`, `first_global` e
   `first_global+local_count-1`;
5. execução real TCP e RDMA, com a mesma sequência greedy de world=1;
6. contagem de bytes na rede: apenas partials/controle, zero bytes de peso;
7. telemetria separada `T_local`, `T_publish`, `T_wire`, `T_wait` e
   `T_reduce`;
8. falha/timeout de worker sem reutilizar partial ou flag da sequência anterior.

## 11. MTP futuro: desenho compatível com TP-EP

### 11.1 Ordem recomendada

Depois que o executor local alcançar aproximadamente a faixa do `llama.cpp`, a
ordem adequada é:

1. **TP-EP Qwen base**, sem MTP;
2. API transacional e harness de verificação multi-token;
3. **MTP single-coordinator** usando o GGUF separado;
4. validação e promoção de **MTP + TP-EP** como uma única configuração.

TP-EP vem primeiro porque é a camada inferior. Ele define quais pesos e
estados pertencem a cada rank, onde o grafo precisa parar para trocar partials
e qual processo tem autoridade sobre logits/sampling. MTP acrescenta por cima
proposta, verificação de vários tokens e rollback. Fazer MTP sobre a sessão
single-node atual faria essas três partes dependerem de pressupostos que deixam
de valer quando o modelo base for particionado.

Isso não impede desenvolver agora um teste da API transacional. O que não deve
acontecer é promover um MTP de produção antes de o protocolo TP-EP Qwen estar
estável.

### 11.2 Colocação recomendada do GGUF MTP

Na primeira implementação, o modelo draft/MTP separado deve rodar **somente no
coordenador**:

- evita replicar o arquivo e a memória do draft em todos os ranks;
- evita um segundo protocolo de expert parallelism dentro do próprio draft;
- produz uma única sequência autoritativa de candidatos;
- transmite ao worker apenas o cabeçalho da proposta e os token ids;
- mantém o modelo base como único componente TP-EP.

Se um futuro GGUF MTP for grande demais para o coordenador, sua própria
partição pode ser avaliada depois. Ela não deve contaminar o ABI inicial.

### 11.3 Fluxo MTP sobre a base TP-EP

```text
coordenador: draft GGUF -> proposta [t0..tK)
                         -> broadcast(proposal_id, posição, tokens)

todos os ranks: begin_speculation(K)
                -> base Qwen verifica o mesmo batch causal
                -> cada layer MoE calcula somente experts owned
                -> exchange/reduce dos partials TP por layer

coordenador: reúne logits autoritativos -> decide accepted_count/replacement
             -> broadcast(commit record)

todos os ranks: commit(prefix aceito) ou rollback(sufixo rejeitado)
```

A decisão de aceitação nunca pode ser tomada independentemente pelo worker.
Diferenças mínimas de floating point poderiam fazer os ranks aceitarem
comprimentos distintos e corromper GDN/KV silenciosamente. O coordenador decide
e envia um registro com `session_id`, `epoch`, `proposal_id`, posição inicial,
quantidade aceita e token de substituição quando houver.

### 11.4 Estado que precisa ser transacional

O checkpoint não pode cobrir apenas KV. Para Qwen3.8-Flash-Next ele inclui:

- posição/token history da sessão;
- estado recorrente GDN;
- ring da convolução GDN;
- cache K/V da full attention;
- cache/indexer e metadados de blocos QSA;
- estado PLE que dependa do prefixo;
- sequência dos gates TP e buffers/flags de partials;
- estado do sampler/RNG quando a política não for greedy.

O novo GDN column-sharded deve suportar dois modos sem duplicar o algoritmo:

- decode/prefill normal: grava apenas o estado final;
- speculative verify K: produz snapshots endereçáveis por prefixo aceito ou
  mantém undo suficiente para restaurá-lo.

O shader do `llama.cpp` já mostra a ideia ao gravar slots intermediários quando
`K > 1` (`gated_delta_net.comp:173-181`). O DS4 pode adotar o conceito, mas o
layout precisa ser propriedade da API de sessão, não de uma flag de shader.

Para QSA, os K candidatos podem ser escritos numa região provisória do cache.
`commit(n)` apenas avança a posição lógica até o prefixo aceito; `rollback`
invalida a cauda. Isso é preferível a copiar todo o KV a cada tentativa.

### 11.5 Batching e rede

O verifier deve processar os K candidatos como batch causal nas projeções,
MoE e QSA, preservando a ordem recorrente dentro do GDN. Em TP-EP, cada layer
troca um partial `[K][n_embd]`, não K mensagens pequenas por expert. O planner
precisa continuar colocando `TP_WAIT` o mais tarde possível.

O protocolo não deve:

- enviar pesos do GGUF base ou do draft;
- rodar o draft separadamente em cada rank;
- confirmar estado no worker antes do registro de commit do coordenador;
- reutilizar buffers de uma proposta até todos os ranks aposentarem seu
  `proposal_id`;
- assumir que todos os K tokens serão aceitos.

### 11.6 Critério de ganho MTP

MTP só deve entrar no default quando o ganho fim a fim, já incluindo draft,
verificação TP, rede e rollback, for positivo:

```text
effective_tps = tokens_confirmados /
                (T_draft + T_verify_base_tp + T_network + T_commit_rollback)
```

Publicar média de tokens aceitos por rodada, distribuição de
`accepted_count`, custo de rejeição e throughput com o mesmo prompt. Otimizar a
base primeiro é essencial: reduz `T_verify_base_tp` e revela o verdadeiro
break-even do GGUF MTP, em vez de usar especulação para esconder kernels
ineficientes.

## 12. Roadmap de implementação

### Fase 0 — seams futuros e instrumentação

- adicionar `expert_partition` às APIs Qwen sem ainda habilitar uma sessão de
  cluster incompleta;
- definir `begin_speculation`, `commit_prefix` e `rollback` para que GDN/QSA
  novos não assumam commit imediato;
- manter a rejeição de `tp.role` até sessão, model-map sharded e exchange Qwen
  estarem todos implementados;
- instrumentar `vkCmdDispatch` também no `llama.cpp` de benchmark, para obter
  contagem física comparável;
- publicar por token: tempo GPU, dispatches, barriers e bytes estimados por
  família, além dos tempos TP quando ativos.

Saída: nenhuma promessa de ganho; base confiável e ABI definitivo.

### Fase 1 — matvec local de decode

- protótipo IQ2_XS sem LDS/barreiras por bloco, expert base hoisted;
- aplicar a mesma infraestrutura a IQ4_NL;
- manter gate e up separados inicialmente;
- comparar F32, Q8_K e Q8_1 para Q5_K shared/denso;
- promover automaticamente apenas a variante vencedora.

Gate: routed <=13 ms, shared gate/up+SwiGLU <=1,8 ms, paridade world=1 e
sum-of-ranks.

### Fase 2 — grouped MoE prefill ownership-aware

- count/prefix/compact local;
- tile selector por número de hits do expert;
- MMVQ Q8_1 ou coopmat quando vencer na forma real;
- epílogo down*router-weight para evitar partial por slot;
- scratch dimensionado por hits locais, não por `tokens*slots*out_dim`.

Gate: IQ2+IQ3+IQ4 <=16 ms/token em chunk 42 e <=18 ms/token em chunk 75;
nenhuma regressão no rank com menos experts.

### Fase 3 — GDN column-sharded

- core recorrente separado de gated RMS;
- estado em registradores no decode;
- estado persistente por todo o loop de prefill;
- conv+SiLU fundido;
- snapshots opcionais somente para rollback/MTP.

Gate decode: recorrência <=2,7 ms e conv <=0,5 ms.  
Gate prefill 75: recorrência <=20 ms nas 36 camadas, mantendo estado final e
continuação autoregressiva equivalentes.

### Fase 4 — executor/hazards

- IR C com ranges lidos/escritos;
- barreiras buffer-scoped;
- fusões por padrão conhecido;
- nós/fences TP externos;
- cache/replay da ilha de decode por shape.

Gate: reduzir substancialmente 1.882 barreiras sem mudar checksums, tokens ou
ordem dos gates TP. Não estabelecer percentual antes de medir o custo isolado.

### Fase 5 — QSA e HC

- QSA batch sem loop C por token;
- GEMM das projeções e update contíguo de cache/indexer;
- fusões HC aprovadas pelo planner;
- sobrepor shared/HC independente com exchange TP quando o protocolo permitir.

### Fase 6 — TP-EP Qwen após a paridade local

- model-map sharded por expert ownership;
- sessão líder/worker Qwen e protocolo de gates;
- router replicado e partial F32 por token/lote;
- estado denso com ownership definido e logits autoritativos no coordenador;
- TCP primeiro para depuração, RDMA após paridade.

Gate: world=1, TCP e RDMA geram a mesma sequência e o TP-EP supera world=1 no
par real sem aumentar bytes de rede além do contrato.

### Fase 7 — MTP

- carregar o GGUF draft separado apenas no coordenador;
- proposta versionada e broadcast de tokens;
- verificação multi-token pela base TP-EP;
- commit/rollback distribuído de GDN/QSA/PLE/KV;
- medição de break-even e falhas entre proposta e commit.

Gate: MTP+TP-EP reproduz o contrato de sampling escolhido, não dessincroniza
ranks após rejeições e entrega ganho E2E positivo em prompts curtos e longos.

## 13. Gates de correção e desempenho

Uma otimização só entra no default se passar todos os níveis:

### 13.1 Correção local

- teste sintético por kernel contra referência CPU;
- `max_abs`, RMS e erro relativo iguais ou melhores que os gates atuais;
- checksum do estado GDN após cada camada;
- saída por token do prefill e estado final;
- continuação decode após chunks 1/28/42/75/128;
- stream greedy idêntico para `Hello` e prompt ENSO, pelo menos 128 tokens;
- zero fallback, `DEVICE_LOST`, GPUVM fault ou NaN.

### 13.2 Correção distribuída

- soma dos ranks versus world=1;
- TCP versus RDMA;
- 50/50, 60/40 e 65/35;
- troca de prompt/segunda rodada sem partial stale;
- timeout e reconexão não podem avançar estado GDN/KV apenas em um rank.

### 13.3 Desempenho

- warm-up >=4 tokens e >=32 tokens medidos;
- cinco repetições limpas, publicar p50 e p95;
- throughput E2E sem profiler; timestamps em execução separada;
- mesmos tokens de prompt e saída;
- temperatura/clocks/GPU busy e `MemAvailable` registrados;
- comparar tanto world=1 quanto TP-EP real.

### 13.4 Correção MTP

- `accepted_count` forçado em todos os valores de 0 a K;
- estado após commit igual à execução base token-a-token do mesmo prefixo;
- rejeição no primeiro, no meio e no último candidato;
- token de substituição seguido de nova rodada;
- falha do worker antes e depois do registro de commit;
- nenhuma reutilização de `proposal_id`/epoch após timeout;
- MTP desligado mantém stream e desempenho base sem overhead material;
- MTP world=1 e MTP+TP-EP obedecem à mesma política de aceitação/sampling.

## 14. O que não priorizar agora

1. **Router top-k:** o seletor do DS4 custa ~0,35 ms contra ~0,23 ms do
   `TOPK_MOE` do `llama.cpp`. Há ganho possível, mas é pequeno.
2. **Novo argmax/output tiled:** as versões anteriores não venceram ou
   divergiram. O head atual perde ~1,45 ms para o `llama.cpp`, não 20 ms.
3. **Outra fusão gate+up monolítica:** a tentativa medida perdeu. Primeiro
   corrigir o loop K e a política de rows.
4. **Mais uma rowlist vetorial:** agrupar índices sem formar GEMM já foi
   testado e perdeu.
5. **Flag global sem barreiras:** perigosamente incorreta para hazards locais e
   incompatível com fences TP.
6. **Copiar GGML inteiro:** adicionaria complexidade/C++ e não resolveria o
   contrato distribuído próprio do DS4.
7. **MTP antes da paridade:** especulação multiplica complexidade de rollback
   de GDN/QSA e TP. Só faz sentido depois de aproximar o custo base do
   `llama.cpp`.

## 15. Orçamento esperado e conclusão

Os intervalos abaixo são metas de engenharia, não ganhos somáveis garantidos:

| marco | tempo GPU/E2E esperado | throughput aproximado |
|---|---:|---:|
| atual DS4 | 91,6--92,0 ms GPU; 97,9 ms E2E | 10,22 t/s |
| MoE local corrigido | 68--74 ms GPU | 13,0--14,5 t/s |
| matvec denso + GDN + conv | 60--66 ms GPU | 14,5--16,0 t/s |
| planner/HC/QSA refinados | ~58--64 ms E2E | **15,5--17,2 t/s** |
| alvo 20 t/s | <=50 ms E2E | requer também menos bytes ativos |
| alvo 25 t/s | <=40 ms E2E | abaixo do roofline medido do artefato atual |

O caminho mais curto para fechar a diferença não é habilitar mais flags. É
substituir o miolo dos matvecs IQ2/IQ4/Q5/Q6, transformar o prefill MoE em
grouped GEMM, reorganizar o GDN por coluna e dar ao executor conhecimento de
hazards. Essas técnicas do `llama.cpp` são portáveis.

O que **não** é portável é a suposição de um único processo dono de todos os
experts. No DS4, cada uma dessas mudanças deve operar abaixo do contrato TP-EP:
router replicado, expert ownership explícito, partial local F32, exchange tardio
e redução determinística. Feito assim, o mesmo trabalho que aproxima world=1
de 16 t/s também reduz o tempo de compute de cada rank e preserva a vantagem
estratégica que o `llama.cpp` não oferece.

## 16. Fontes locais consultadas

- `docs/audits/AUDIT-2026-09-02-qwen-llama-cpp-vulkan-vs-ds4-rerun.md`
- `/tmp/ds4-qwen-current-profile-rerun-20260902.log`
- `/tmp/llama-qwen-enso-vkprof-20260902.log`
- `ds4.c`, especialmente Qwen batch, GDN e abertura/TP
- `ds4_vulkan.c`, especialmente MoE Qwen e TP-EP existente
- `vulkan/vk_pipeline.c`
- `vulkan/shaders/vk_matvec_*_rows4.comp`
- `vulkan/shaders/vk_gdn_recurrence_{common,prefill}.*`
- `/home/terminator/llama.cpp/src/models/qwen4exp.cpp`
- `/home/terminator/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp`
- `/home/terminator/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp`
- `/home/terminator/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl`
- `/home/terminator/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp`
- `/home/terminator/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/topk_moe.comp`
