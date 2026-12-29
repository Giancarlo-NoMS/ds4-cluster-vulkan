# Auditoria do TP Qwen e guia de retomada — 13/09/2026

## 1. Decisão recomendada

Manter `DS4_QWEN_TP_ATTN_SPLIT=0` e `DS4_QWEN_TP_VOCAB_SPLIT=0` como referência operacional. Retomar o desenvolvimento por **contrato numérico, validação e localização da divergência**, antes de introduzir um pipeline de gates. Depois, implementar **uma redução ATTN por camada e chunk de prefill**, preservando inicialmente o QSA token-wise. GDN e HC continuam posteriores a esses marcos.

A regressão de desempenho é real nos artefatos, mas a explicação anterior está incompleta. Há dois achados que mudam a direção:

1. O split troca **Q5_K × Q8_K por Q5_K × F32**. O teste e o microbenchmark não usam o baseline de produção. Não está demonstrado que o compute de produção cai pela metade, nem que a diferença numérica se limita à reassociação da soma.
2. O perfil cobre **7.481 projeções**, não as 24.144 do prefill completo. Os 4.260,896 ms adicionais correspondem a **0,5696 ms por projeção medida**, e não a 0,18 ms por gate. Esse intervalo inclui compute, espera e fronteiras de submissão; não é uma medição isolada de RDMA.

A divergência observada é um bloqueador de promoção. Sua causa raiz continua aberta: não há evidência suficiente para atribuí-la ao ring, ao vocab split ou ao estado do prefill especificamente neste experimento ATTN.

## 2. Escopo, método e limites

Auditoria do checkout local, com leitura de `ds4.c`, `ds4_vulkan.c`, `ds4_tp.c`, `vulkan/vk_setup.c`, `vulkan/vk_pipeline.c`, dos shaders Q5_K, dos testes e dos registros `v6-attn-*`. Foram consultados o [handoff ATTN](../handoffs/HANDOFF-2026-09-13-qwen-tp-attn-split.md), [plan_qwen.md](../../plan_qwen.md), especialmente §§143.29–143.34, e a [auditoria anterior, §14](AUDIT-2026-09-11-qwen-tp-ep-pos-single-node.md#14-prontidão-para-a-divisão-do-denso-v2).

Foram recalculados hashes e somas dos logs, executado o binário existente de `test_q5_kslice` na geometria 6144→2560 e executado o teste existente de gates com callback local. Não houve nova campanha de inferência em dois nós, rebuild, deploy ou alteração na implementação. A auditoria entrega este documento; propostas abaixo ainda não foram implementadas.

O worktree contém muitas alterações anteriores, inclusive arquivos não rastreados. Portanto, o HEAD `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b` não identifica sozinho o código auditado. O binário local `ds4` tem SHA-256 `493efcd5722c8c747d6688afa759eff2795c46e1b18e6b6fcd6c73565271858d`, compatível com o handoff. A identidade atual do worker não foi verificada nesta auditoria.

Classificação usada: **confirmado** = observado diretamente no código ou nos artefatos; **hipótese** = mecanismo plausível sem reprodução causal; **proposta** = trabalho recomendado. Linhas citadas correspondem ao snapshot local desta data.

## 3. Achados prioritários

### A1 — Alta: o split não preserva o operador de produção

**Confirmado.** Em `ds4.c:64885`, o opt-in chama `ds4_gpu_matmul_q5_k_kslice_tensor` diretamente sobre `attn_gated_gpu`, F32. O fallback, em `ds4.c:64915`, chama `qwen_vulkan_gdn_matvec_tensor`.

Apesar do nome GDN, esse helper também atende o QSA. Em `ds4.c:58377`, Q5_K sempre seleciona `q8_k_weight`; em seguida quantiza a ativação com `ds4_gpu_qwen_quantize_q8_k_tensor` e executa a família `ds4_gpu_matmul_q5_k_q8_k_tensor` quando não usa WMMA. O shader novo declara ativação `vec4` F32 e faz dequantização e acumulação em ponto flutuante.

| Caminho | Operação efetiva |
|---|---|
| Base QSA | quantização Q8_K de x + produto Q5_K × Q8_K |
| Split ATTN atual | produto Q5_K × F32 por janela + soma dos ranks |
| Full do microbenchmark | produto Q5_K × F32 cheio |

Consequências:

- `510ab98e…` repetível não prova equivalência com `956b2bb2…`. Além de reassociação, há mudança de quantização da ativação.
- A frase “o shader não é o gargalo” não foi demonstrada contra o kernel utilizado pelo executor. O benchmark compara dois caminhos F32.
- Esse split divide apenas a contração de saída; Q/K/V, indexador e atenção continuam replicados. Não se pode contabilizar economia de metade do QSA inteiro ou de metade do KV/estado.

**Retomada:** implementar uma janela K da família **Q5_K × Q8_K**, reutilizando o layout, as escalas, os termos de correção e a aritmética da família promovida. Quantizar inicialmente o vetor completo de forma idêntica nos ranks e fatiar somente blocos completos; 3072 é múltiplo de 256. Validar antes de tentar economizar a quantização. Uma variante F32 pode permanecer como experimento aritmético separado, com referência própria, sem servir de baseline TP.

Para GDN aplica-se a mesma regra: `ssm_out` utiliza Q6_K × Q8_K por default no helper auditado. Um kslice Q6_K que apenas consuma F32 repetiria esta mudança de contrato.

### A2 — Alta: o teste Q5_K é diagnóstico, não um gate de correção

**Confirmado em `tests/test_q5_kslice.c`.** O programa:

- imprime `okf/okw/oka/okb`, mas termina com `return 0` mesmo se um despacho falhar;
- lê somente oito elementos e imprime parte deles, sem comparar todos os resultados ou testar valores não finitos;
- não verifica retornos de várias alocações, readbacks e submissões;
- chama `q5_row_dot` uma vez por linha: a função cobre **um único bloco de 256 elementos**, não a dimensão K inteira;
- extrai o sinal de F32 em `f32_to_f16` com `(u >> 16) & 1`, em vez do bit 31. Na execução local, um `dmin` gerado a partir de valor positivo aparece como `-0.0100021`.

A execução desta auditoria, sem rebuild, produziu:

```text
TEST_Q5_IN=6144 TEST_Q5_OUT=2560 tests/test_q5_kslice
ok=1 1 1 1
full0=-11284.8066 win0=-11284.8066 a0+b0=-11284.8037
full5=-4457.1416 win5=-4457.1416
bench: full=0.4370 ms; kslice-half=0.2258 ms; 2×half=0.4516 ms
exit=0
```

Isso confirma execução e os valores impressos nessa ilha. Não certifica todas as linhas, a referência CPU, nem equivalência com Q8_K. O benchmark usa 200 repetições em ordem fixa, sem distribuição de amostras; as chamadas dentro dos loops também não têm retorno verificado.

**Retomada:** teste com falha efetiva, referência CPU da linha inteira, conversão F16 correta, comparação de todas as 2560 saídas, rejeição de NaN/Inf, sementes e padrões de cancelamento, janelas nas bordas e offsets. Separar igualdade da janela cheia contra o mesmo operador de tolerância para a soma dos parciais. O teste integrado deve incluir quantização Q8_K e o kernel base real.

### A3 — Alta: denominador e cobertura do perfil foram interpretados incorretamente

**Confirmado por recontagem dos logs.** Para base `v6-attn-base-story2k-prof` e split válido `v6-attn-split-story2k-prof2`:

| Estágio | Contagem base/split | Base ms | Split ms |
|---|---:|---:|---:|
| `batch_qsa_out` | 7.481 / 7.481 | 805,496 | 5.066,392 |
| `batch_attn_qsa` | 116 / 116 | 4.045,581 | 8.308,159 |
| `batch_qsa_proj` | 7.482 / 7.482 | 2.610,197 | 2.637,105 |
| `batch_attn_gdn` | 351 / 351 | 2.619,838 | 2.620,232 |
| `batch_moe` | 467 / 467 | 5.088,176 | 5.049,673 |

Cada estágio aparece em dez resumos. Todos os três logs de perfil, incluindo o run divergente, registram `Qwen coarse GPU timestamp capacity exhausted; remaining stages untimed`.

Em `vulkan/vk_pipeline.c:659`, há teto de 65.536 pares por processo. O marcador desliga ao esgotar o pool, sem reaproveitá-lo por chunk. Portanto, esses totais são de um prefixo do prefill; não incluem todo o contexto nem comprovam comportamento do decode. Os intervalos pais e filhos são inclusivos: não somar `batch_attn_qsa` a `batch_qsa_out` como custos independentes.

```text
base por projeção medida  = 805,496 / 7481  = 0,107672 ms
split por projeção medida = 5066,392 / 7481 = 0,677235 ms
delta por projeção        = 4260,896 / 7481 = 0,569563 ms
```

O delta de +529% está correto para o intervalo registrado. A decomposição “compute pela metade + gate de 0,18 ms” não está. `batch_qsa_out` começa antes de sigmoid/projeção, atravessa o kick e termina na continuação; inclui tempo sem trabalho útil entre timestamps. O custo F32-half sintético de 0,2258 ms tampouco pode ser comparado diretamente com esse intervalo real de 0,1077 ms para estimar ganho: dados, despacho e regime diferem.

**Retomada:** registrar cobertura, posição/chunk e quantidade de gates; medir separadamente projeção base Q8_K, projeção split Q8_K, producer submit, chegada ao serviço, cópias, transporte, release, início de merge e consumo. Reutilizar pools somente após conclusão GPU ou amostrar janelas declaradas de início/meio/fim/decode.

### A4 — Alta: há um defeito de validade no próprio profiler

**Confirmado por inspeção estática.** `ds4_qwen_gpu_stage_init`, em `vulkan/vk_pipeline.c:695`, cria o pool com `flags=0`; `ds4_vk_qwen_gpu_stage_mark`, em `:732`, escreve timestamps sem reset prévio das queries. Não foi encontrada chamada de reset do pool nos fontes C/H Vulkan pesquisados.

O uso de timestamp exige queries indisponíveis (`VUID-vkCmdWriteTimestamp2-None-03864`); criar o pool sem inicialização não substitui reset. A especificação documenta a inicialização explícita e a exceção para criação com `VK_QUERY_POOL_CREATE_RESET_BIT_KHR`, que este código não utiliza. Fontes: [vkCmdWriteTimestamp2](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdWriteTimestamp2.html) e [Queries](https://docs.vulkan.org/spec/latest/chapters/queries.html).

É um defeito a corrigir antes de tratar o perfil como instrumento de validação. **Não está provado que ele causou a saída `!`**. A regressão sem profiler continua válida. Os totais acima são uma recontagem dos valores registrados, não uma certificação retroativa da validade das chamadas Vulkan.

**Retomada:** reset ordenado antes do primeiro uso e antes do reaproveitamento, capacidade suficiente/amostragem, e execução pequena com validation layers para verificar o instrumento. Separar essa correção do experimento numérico e da correção do transporte.

### A5 — Alta: o problema do ring é mistura de protocolos, não de tamanhos

**Confirmado.** `tp_rdma_qwen_fast_gate_exchange`, em `ds4_tp.c:2734`, posta buffers com stride máximo e valida o tamanho exato recebido por gate. Ele suporta payloads diferentes, como 1 e 64 rows, **dentro do mesmo framing fast**.

A falha estrutural é alternar fast e legacy/bulk no mesmo QP com receives fast já postados. `ds4_tp_big_gate_exchange`, em `:3165`, decide o caminho a cada payload; o caminho bulk não drena/reconstitui o ring fast. Receives antecipados passam a disputar mensagens do outro protocolo. O timeout 7/14 registrado no primeiro ENSO split é compatível com esse mecanismo. All-fast e legacy uniforme evitam essa transição específica.

O guard em `ds4.c:64244` é uma contenção parcial, não uma negociação de capacidade:

- olha `FAST_MAX_ROWS` e `vulkan_batch_cap`, mas não o tamanho do ring, espaço disponível no slab, teto da mensagem ou transporte efetivamente negociado;
- `FAST_MAX_ROWS=64` com ring default 8 passa pelo guard, mas exige cerca de 5 MiB de receive ring; a região do slab para 48 camadas × 8 rows × 10240 bytes tem 3,75 MiB. O fast helper retorna falha, podendo provocar fallback;
- `FAST_MAX_ROWS=128` não permite um payload de 128×10240 bytes dentro do teto de 1 MiB. O limite efetivo é 102 rows para esse vetor e o header atual;
- flags e parsers locais duplicam a política de transporte, permitindo discrepância entre configuração pedida e capacidade real.

Há risco além do opt-in ATTN: com defaults, uma conexão pode ir de prefill bulk a decode fast e depois receber novo prefill bulk. Ativação/desativação de sessão em `ds4_tp.c:2365` não reinicializa o ring. **Essa sequência é um risco estático identificado; não foi reproduzida aqui.** Por isso a regra deve valer pela vida da conexão/QP, e não apenas por sessão lógica ou componente.

**Retomada:** escolher e negociar um framing uniforme para a conexão, com capacidade efetiva validada antes do primeiro SEND. Alternativamente, implementar transição explícita, simétrica, com drenagem/recriação do QP e testes próprios. Se a forma prevista não couber, selecionar legacy desde o início ou rejeitar a configuração. Não promover somente `MAX_ROWS=64/RING=4` como solução geral.

### A6 — Alta: identidade do par não descreve o novo schedule

**Confirmado.** `ds4_engine_tp_gate_schedule`, em `ds4.c:77085`, ainda anuncia apenas um gate FFN por camada para Qwen, independentemente de ATTN split. A identidade do worker em `ds4_tp.c:3874` negocia `vocab_split`, mas não o opt-in ATTN nem a combinação efetiva chunk/capacidade/framing.

Além disso, o callback big-gate perde o `gate` explícito: o header de `ds4_tp_big_gate_exchange` usa tag fixa `0xB16`. Ele valida sessão, epoch, operação, camada, sequência e digest, mas não o papel ATTN/FFN, posição/token, formato aritmético ou conteúdo dos tensores. ATTN define digest/proposal como zero; no MoE promovido o digest de rota também pode ser zero.

Isso explica por que **“nenhum erro de gate” não comprova integridade numérica**. Flags assimétricas podem passar pelo hello e falhar somente durante a execução; erros de conteúdo com metadados válidos não são detectados.

**Retomada:** contrato versionado do schedule e configuração efetiva no hello; header/trace com papel, token inicial, rows, bytes, geração do buffer e operação. Divergência de configuração deve falhar antes da inferência. Checksums de conteúdo são ferramenta diagnóstica adicional, não substituto do contrato.

### A7 — Alta: o contrato de visibilidade CPU/GPU precisa de prova explícita

**Confirmado como lacuna no caminho auditado; hipótese quanto à corrida observada.** O serviço espera o producer em `ds4_vulkan.c:1656`, lê o parcial pelo ponteiro host, recebe/copia o peer e sinaliza a timeline em `:1727`. No fast path, o `memcpy(in, ...)` está em `ds4_tp.c:2900`.

O kick não registra barreira explícita de saída GPU→HOST_READ antes do sinal de chegada. O peer escrito pelo serviço não passa pelo mecanismo `ds4_vk_note_host_write`; a barreira normal do próximo despacho cobre estágios de device, enquanto a barreira HOST_WRITE é emitida apenas quando `g_host_dirty` foi marcado. A continuação pode já ter sido submetida antes desse `memcpy`.

Memória HOST_COHERENT elimina necessidades de flush/invalidate em condições específicas, mas não dispensa a demonstração das dependências. A garantia implícita de host writes na submissão cobre escritas anteriores ao submit; a especificação diferencia ordenação de execução e disponibilidade/visibilidade. Fonte normativa: [Synchronization and Cache Control](https://docs.vulkan.org/spec/latest/chapters/synchronization.html), seções de memory dependencies, memory domains, semáforos e host write ordering.

**Experimento prioritário:** testar barreiras explícitas no producer para leitura host e no consumer para escritas host, com o wait de release preservado. Registrar essas barreiras no thread que constrói o command buffer; não transformar `g_host_dirty` em sinal assíncrono entre threads. Comparar checksum GPU do producer, checksum CPU enviado, checksum CPU recebido e checksum GPU consumido. O primeiro ponto que divergir distingue transporte, visibilidade e cálculo.

Outra hipótese próxima: `ds4_gpu_tensor_read/write/copy` (`ds4_vulkan.c:2149` em diante) só sincroniza quando há command buffer **ativo com trabalho**. Depois de um kick assíncrono pode haver GPU pendente sem esse estado. Mapear chamadas e escritas diretas que cruzem essa janela, inclusive logits/vocab. Não há, nesta auditoria, um call site desse tipo provado como causador do run ATTN.

Não atribuir a falha ao `free(peer)` do helper apenas pela aparência: views têm `owner=0` e liberar a view não libera o buffer base (`ds4_vulkan.c:2067`). Sob a cadeia atual de waits, o próximo producer é posterior ao merge anterior; o buffer único explica serialização, mas não demonstra por si só reutilização prematura.

### A8 — Média: observabilidade contém mensagens contraditórias

Em `v6-attn-split-story2k-prof2-leader.log:201`, ATTN_SPLIT, FAST_MAX_ROWS e FAST_RING aparecem como flags desconhecidas “ignored”; em `:251`, o split está ativo. A allowlist em `ds4.c:52996` não acompanha os novos controles.

O helper do QSA batched também anuncia possibilidade de diagnóstico com `DS4_QWEN_QSA_BATCHED=1`, mas retorna false por TP antes de ler essa flag (`ds4.c:63400`). Não usar essa mensagem como prova de que o override funciona. Atualizar mensagens, allowlist e manifest de configuração efetiva junto com a negociação.

## 4. O que os experimentos realmente demonstram

Artefatos em [v4-20260912](../handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/). Hashes dos stdout foram recalculados nesta auditoria.

| story2k | Prefill t/s | Geração t/s | SHA-256 stdout, prefixo |
|---|---:|---:|---|
| base r1, sem perfil | 49,25 | 15,60 | `956b2bb2` |
| split r1, sem perfil | 35,78 | 14,58 | `510ab98e` |
| split r2, sem perfil | 35,70 | 14,69 | `510ab98e` |
| split r3, sem perfil | 35,65 | 14,75 | `510ab98e` |
| base prof | 47,13 | 15,38 | `956b2bb2` |
| split prof | 36,79 | 13,51 | `94a2c865` — saída inválida |
| split prof2 | 35,67 | 14,68 | `510ab98e` |

Medianas dos três splits sem perfil: 35,70 e 14,69 t/s; contra uma amostra base, quedas de **27,5% e 5,8%**. O tamanho exato do efeito pede A/B intercalado; sua direção já é consistente. Excluir o run inválido de qualquer estimativa de desempenho útil.

O log divergente termina com `think-repeat-guard token=0 text="!" generated=16 think=high` e exit 0. Isso mostra por que exit code sozinho não é gate de correção. A linha não é um dump do estado do prefill nem identifica a camada inicial defeituosa. A evidência de input do head diferente no seq 1 pertence ao experimento **vocab** de §143.32; deve ser reproduzida no ATTN antes de concluir “não é readback, o estado já sai errado do prefill”.

O agrupamento “1/5” junta três runs sem profiler e dois com profiler. Descrever precisamente como **uma falha em dois runs com perfil; nenhuma em três sem perfil**, sem estimar uma taxa universal nem afirmar identidade causal com vocab. O padrão sensível a timing torna corrida plausível; profiler inválido, divergência anterior e outros defeitos continuam candidatos.

ENSO tem hash `fe531f40…` no base, all-fast, legacy e guard. Isso é evidência útil de smoke; 32 tokens de texto iguais não certificam todas as projeções ou o contrato numérico em contexto longo.

## 5. Desenho recomendado para o prefill

### 5.1 Agregar antes de construir um pipeline

O executor batch já percorre camada→tokens (`ds4.c:66213`). Para cada token, ele calcula QSA e copia `qwen_block_gpu` para a linha correspondente de `batch_gdn_block_out_gpu`. O HC de atenção só consome esse batch depois do loop (`:66278`). A saída projetada do token t não alimenta Q/K/V do token t+1 nessa mesma camada; preservar a ordem causal das escritas KV é suficiente para manter o QSA token-wise existente.

Proposta de primeira versão:

1. Separar cálculo do parcial e redução no helper token-wise. Usar a aritmética Q8_K validada em A1.
2. Calcular o parcial do token e copiá-lo para sua linha do batch, sem gate ATTN dentro do loop. Um scratch temporário único de projeção pode continuar a ser reutilizado, com as dependências device entre cálculo e cópia.
3. Após todos os tokens da camada, fazer um big-gate ATTN com `rows=n_tokens`, peer batch dedicado e soma sobre `n_tokens × n_embd`.
4. Executar HC combine somente depois dessa soma. Tratar cauda, erro, segmentação e encerramento com o mesmo contrato de vida útil.

```text
Atual:    [QSA(t) → parcial(t) → gate → merge → cópia] × M → HC batch
Proposto: [QSA(t) → parcial(t) → cópia da linha] × M → gate batch → merge batch → HC batch
```

Para 2012 tokens, chunk64 e 12 camadas QSA:

| Item | Atual | Proposto |
|---|---:|---:|
| chunks | 32 (31×64 + 28) | 32 |
| gates ATTN no prefill | 24.144 | 384 |
| bytes de parcial por direção, somados | 247.234.560 | 247.234.560 |
| payload ATTN máximo | 10 KiB | 640 KiB |
| gates FFN existentes | 1.536 | 1.536 |

Isso reduz cerca de 63× a quantidade de trocas ATTN, preservando o volume útil. Não é previsão de 63× em throughput. O peer batch64 requer 640 KiB; dimensionar pelo cap real e validar admissão. A cauda de 28 rows também precisa caber no framing negociado.

Esse passo **não depende de reativar o QSA batched B10** e evita alterar o scheduler de dependências enquanto se valida o benefício do split correto.

### 5.2 Por que um ring isolado não resolve

`ds4_gpu_tp_big_gate_wait(seq)` é atualmente um no-op (`ds4_vulkan.c:1991`): a espera é acoplada ao próximo submit/kick. `gate_take_wait()` em `vulkan/vk_setup.c:1059` consome um único grupo pendente; ambos os caminhos de submit aplicam `ALL_COMMANDS` ao wait.

Portanto, colocar QSA(t+1) no command buffer após o kick de t ainda o deixa atrás do release de t, mesmo usando outro buffer. Remover esse wait permite ao sinal GPU ultrapassar o valor de release no mesmo semáforo, reabrindo a classe histórica de colisões de timeline.

Se a redução por chunk ainda justificar pipeline, desenhar explicitamente producer e release em timelines separadas, dependências por requisição/slot e aposentadoria por consumo. Requisito de slot:

```text
livre → GPU produz → serviço lê/envia → peer pronto → GPU mescla/consome → livre
```

SEND completo autoriza reutilização da fonte de transporte, mas não prova que o consumer GPU terminou de ler o peer. Ring de RDMA, fila de serviço e ring de parciais GPU são recursos distintos e precisam de créditos próprios. Só ampliar buffers não implementa esse contrato.

## 6. Decode e revisão da regra “uma redução por camada”

No decode de uma única sequência, a entrada da próxima etapa depende da soma ATTN atual:

```text
parcial ATTN → redução ATTN → HC/residual → norm/roteamento/FFN → redução FFN → próxima camada
```

“Tirar o gate da critical path” só é possível na medida em que exista trabalho independente real. Gravar comandos na CPU enquanto o serviço trabalha reduz custo host; não elimina a dependência GPU. Medir o ganho de compute contra troca, merge, cópias, submissão e desequilíbrio do par. Se a desigualdade não fechar, manter projeção replicada no decode é uma escolha válida, mesmo promovendo o split no prefill.

O §14 da auditoria de 11/09 propunha QSA/GDN/shared “no mesmo payload”. A afirmação precisa ser restringida pelo grafo: **o FFN/shared da mesma camada depende do resultado combinado da atenção**, e QSA e GDN são tipos alternados de camada. Não é possível esperar o parcial FFN para reduzir a atenção que é necessária para produzi-lo. Já routed e shared podem compartilhar uma redução quando seus parciais estão disponíveis no mesmo boundary, como no trabalho anterior de shared split.

Orçamento correto: redução por **boundary de dependência**, amortizada sobre os tokens disponíveis. ATTN split nas 12 camadas QSA acrescenta 12 gates às 48 trocas FFN no decode; portar atenção para as 36 camadas GDN levaria a 48 gates de atenção + 48 FFN, antes de considerar HC. Uma redução total por camada exigiria uma reformulação maior do grafo, não apenas empacotamento de payload.

## 7. Sequência de retomada e critérios de saída

### Etapa 0 — Congelar a referência e tornar os resultados verificáveis

Criar manifest por run: hashes dos binários/fontes relevantes/SPIR-V e modelo, tokens de entrada, seed, modo greedy/sampling, env efetivo dos dois ranks, cap real, schedule, framing, ring, driver e limites de memória. Preservar os artefatos atuais como históricos. Corrigir A2/A4/A8 em mudanças separadas. Não reconstruir silenciosamente uma referência usando o worktree sem registrar seu conteúdo.

Saída: testes realmente reprovam erros; profiler pequeno passa pelas verificações de validade e informa cobertura; cada execução consegue demonstrar qual caminho foi ativado.

### Etapa 1 — Fechar aritmética e transporte de forma isolada

Construir ilha Q5_K × Q8_K full versus duas janelas usando **a mesma ativação quantizada**, com pesos/inputs reais capturados em boundaries seguros. Comparar todos os elementos, erro absoluto/relativo e ULP com regra numérica definida antes da medição. Reassociação tolerada não autoriza troca silenciosa de representação.

Adicionar ao teste de transporte padrões distintos por `(seq, layer, role, token, row, rank)` e validar todos os bytes. Cobrir payloads 1/16/28/64, wraps repetidos do ring e assimetria de chegada. Verificar cap/teto/slab e mismatch no hello. Cobrir fast→bulk solicitado, novo prefill após decode na mesma conexão, cancelamento e falha de um rank; o resultado aceitável é conclusão correta ou erro bilateral controlado.

Saída: contrato numérico aprovado; formato do transporte negociado e transições inválidas recusadas sem desync.

### Etapa 2 — Localizar e corrigir a primeira divergência

Começar no ATTN atual congelado, com vocab/shared explicitamente desligados, distinguindo profiler ligado/desligado. Trace em memória, com escrita em arquivo após drain, e identificadores completos; evitar `printf` por gate.

Registrar nos pontos pertinentes:

| Ponto | O que permite decidir |
|---|---|
| input HC/QSA e ativação Q8_K | divergência anterior à projeção |
| parcial na GPU e fonte lida pelo serviço | cálculo versus GPU→CPU |
| fonte enviada e destino recebido | transporte e correspondência do payload |
| peer visto pela GPU e soma final | CPU→GPU, wait e vida útil |
| residual pós-HC, IDs/pesos do router | primeira propagação para o FFN |
| input do output head e logits/argmax | prefill/estado versus head/readback |

Checksums dos parciais rank0/rank1 **não devem ser iguais**, pois calculam janelas diferentes. Comparar cada papel/rank com sua própria referência; comparar fonte de um rank com peer recebido no outro. Somas e residual replicados devem respeitar o contrato entre ranks.

Incluir sequência, epoch/operação, token/chunk/camada, endereço ou ID do buffer, geração do slot, arrival/release/wait/retire e estado de erro. Checksums GPU devem ser ordenados no próprio fluxo; readback síncrono em cada camada pode mascarar o defeito. Bissectar checkpoints por camada e depois por operador.

Prioridades de bisseção: profiler válido; publicação CPU/GPU de A7; acesso host com GPU pendente; framing uniforme; depois comparação com world=1 e outros caminhos aritméticos. Repetir o vocab split separadamente após localizar o ATTN, para demonstrar se compartilham a causa. `ASYNC_MERGE=0` muda o momento do wait host, mas ainda pode submeter o consumer antes da chegada dos dados: não elimina sozinho A7.

Saída: primeira divergência localizada, correção mínima e teste que falha sem ela. Depois exigir repetibilidade nos runs com e sem instrumentos. Como patamar prático, 30 processos completos por configuração crítica com zero falhas, além de teste de conexão persistente; isso não prova ausência de corrida. Estatisticamente, zero em 30 ainda é compatível com taxa de falha de aproximadamente 9,5% no limite unilateral de 95% para tentativas independentes. Para sustentar menos de 1% sob esse modelo seriam necessários cerca de 299 runs sem falha, ou evidência mais forte de reprodução determinística e correção do mecanismo.

### Etapa 3 — Redução ATTN por chunk

Implementar §5.1 usando o operador validado, primeiro com transporte uniforme e sem pipeline adicional. Testar chunks 1/16/32/64, caudas e mais de um chunk; usar QSA token-wise. Verificar contagem esperada de gates, todas as linhas do merge, memória e saída determinística. Separar controle de prefill do controle de decode para poder promover só o que trouxer ganho.

Saída: correção preservada, redução da contagem confirmada e ganho frente ao mesmo binário com split off.

### Etapa 4 — Medir benefício e decidir se pipeline/decode merecem trabalho

Usar A/B intercalado, mesmos tokens forçados para comparações internas e mesmo orçamento de geração; pelo menos cinco pares válidos como triagem de desempenho. Registrar mediana e dispersão, TTFT/prefill e latência de decode separadamente. Profiler desligado para throughput; perfil válido/amostrado para decomposição. Comparar também world=1 atual, sem reutilizar taxas de binários históricos.

Critério proposto de promoção: ganho que exceda a dispersão de A/B, idealmente ≥5% na fase alvo, sem regressão relevante na outra fase se o controle for global, sem mudança aritmética não aprovada, sem divergência e sem fallback não planejado. Limiares são proposta desta auditoria, não requisito já existente do projeto.

Somente então avaliar microbatches/ring com scheduler explícito. No decode, não promover se compute economizado não pagar o boundary. Para GDN, separar primeiro split de `ssm_out` com estado replicado e depois eventual particionamento por value heads, validando mapeamento, recorrência, convolução, cache e restore. HC fica por último, com suas reduções de normalização tratadas como dependências próprias.

## 8. Verificação local e reprodução da leitura de evidências

O teste existente `tests/test_tp_decode_gates` foi executado com `DS4_TEST_N_GATES=64 DS4_TEST_N_EMBD=2560`. Obteve 64/64 combines esperados, 64 callbacks e timeline host/device/esperada = 194. Usa callback local com atraso de 10 ms, sem RDMA e sem o executor Qwen. O binário já existente anuncia 65 pipelines, enquanto o `ds4` atual anuncia 182: esse sucesso é apenas smoke do artefato executado, não validação de rebuild do código atual. Houve um aviso de push-constant com palavra zero; não foi erro fatal nem prova sobre o caminho Qwen.

Comandos locais de recontagem, sem executar inferência remota:

```bash
ART=docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912
sha256sum "$ART"/v6-attn-*-leader.stdout
for f in "$ART"/v6-attn-*-story2k-prof*-leader.log; do
  awk '
    /qwen GPU stage / && ($5 == "batch_qsa_out" ||
      $5 == "batch_attn_qsa" || $5 == "batch_qsa_proj" ||
      $5 == "batch_attn_gdn" || $5 == "batch_moe") {
        n[$5] += $6; t[$5] += $7; w[$5]++
    }
    /capacity exhausted/ { exhausted++ }
    END {
      print FILENAME
      for (s in n)
        printf "%s windows=%d count=%d ms=%.3f\n", s,w[s],n[s],t[s]
      print "capacity_exhausted=" exhausted
    }' "$f"
done
```

Hashes do snapshot auditado:

```text
c422fa24e4258f74c41769497ae6a3777e6b2e57a49e138fb77fe9335d72e46e  ds4.c
e88839cce7bc349fc1f7b274917ffc1be297dfeaba0d3e12a6325cb2800d68f9  ds4_vulkan.c
c3cee9b77bbb9852ea2a662d8b40c9b6492b00ff198a6251902d08d40791b26a  ds4_tp.c
dccf5cde8d3e86f996fe8e15a68c1c16b408189d8425bd868569aa40406bbb40  vulkan/vk_setup.c
5d50cd9f4c519167ca23abcbe2c61ecc52aab107bb745cd083680fd859062421  vulkan/vk_pipeline.c
3b1b17f10dfbdedc24b9a0c9ae2fb69454ed4e902a3fabe1796a5498d3b253b3  tests/test_q5_kslice.c
6cadc1029ca28b8b212e8e7226ab9df707ac200f418d0e057002d891e98f990e  tests/test_q5_kslice
28370d37932bcca5aa621eeb9defb93177cb39ffce2ca410e88fcfe0ce31ebf8  tests/test_tp_decode_gates
```

## 9. Handoff para a próxima implementação

Primeira entrega: **operador Q5_K × Q8_K fatiado e testes confiáveis, profiler válido e trace da primeira divergência**. Resolver o contrato de transporte junto com a reprodução da corrida. Segunda entrega: **ATTN por chunk no prefill**, sem ampliar inicialmente o scheduler. Terceira: decidir decode/GDN/HC a partir do custo medido de cada boundary.

Esta auditoria revisa explicitamente as conclusões “aritmética fecha”, “compute cai 2×”, “0,18 ms/gate”, “uma classe de payload por sessão” e a interpretação causal do run divergente em §143.34. Os logs históricos permanecem úteis; suas inferências precisam das correções acima para orientar o próximo desenvolvimento.
