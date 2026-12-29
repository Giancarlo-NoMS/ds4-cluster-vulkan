# Auditoria da implementação DSpark/Vulkan

**Data:** 2026-08-20  
**Escopo:** estado do worktree após `HANDOFF-2026-08-19-dspark-vulkan-ativacao`  
**Hardware de destino:** cluster com 2 nós/APUs Ryzen 7 8700G (Radeon 780M); auditoria dinâmica executada no nó temporário Ryzen 5 8600G (Radeon 760M)  
**Veredito inicial:** **não liberar o DSpark no Vulkan/TP-EP no estado auditado**  
**Estado após as correções de 2026-08-20:** integração estável e com alta
aceitação no cluster; desempenho ainda experimental, protegido pelo scheduler
econômico enquanto as otimizações SMALLN são validadas no par 2×8700G.

## 1. Resumo executivo

A implementação possui uma causa direta e determinística para a taxa de aceitação zero e mais de um caminho independente capaz de produzir comportamento indefinido ou falha de GPU.

O defeito principal de correção está no carregamento do modelo de suporte: a arena Vulkan criada para o GGUF DSpark é preenchida com bytes do **GGUF base**, porque o descritor de arquivo ativo ainda pertence ao modelo base quando a arena é criada. A associação posterior do descritor correto não reconstitui a arena. Consequentemente, a rede DSpark executada na GPU usa pesos sem relação com seus metadados, enquanto partes CPU do proposer usam o mapeamento correto do modelo de suporte. Isso explica diretamente `proposal0=0`, confiança inválida e `accepted=0`.

O mecanismo mais concreto para os crashes é outro: a arena do modelo de suporte é dividida em blocos brutos de aproximadamente 4 GiB, sem respeitar os limites dos tensores. Nos dois GGUFs DSpark examinados, `mtp.2.ffn_down_exps.weight` atravessa exatamente essa divisão. O endereço Vulkan é resolvido somente para o bloco que contém o início do tensor; o shader continua a aritmética como se o armazenamento fosse contíguo, mas o próximo bloco tem outro endereço virtual. O acesso a experts localizados depois da fronteira pode, portanto, sair da alocação Vulkan. A seleção variável de experts torna a manifestação aparentemente aleatória.

Há ainda dois defeitos de sincronização/lifetime:

- as cópias Vulkan de tensores são `memcpy`/`memmove` no host depois de um submit **sem espera**, quebrando a ordem da fila usada para capturar os hidden states do DSpark;
- um tensor temporário de `stage0` pode ser destruído enquanto o command buffer que o referencia ainda está aberto.

Esses problemas são suficientes para invalidar qualquer conclusão positiva baseada nos testes atuais. O harness passou (`1868 checks, 0 failures` na Radeon 760M), mas não exercita dois modelos no mesmo processo, o carregamento real do GGUF de suporte, a fronteira de 4 GiB, o lifetime com command buffer aberto nem a cadeia completa do proposer.

### Relação entre sintomas e achados

| Sintoma | Causa primária encontrada | Confiança |
|---|---|---:|
| `proposal0=0`, confiança imprópria, 0% de aceitação | Arena de suporte preenchida a partir do FD do GGUF base | Alta/determinística |
| GPUVM fault aparentemente aleatório | Tensor real cruza duas alocações, mas o shader recebe só o endereço da primeira | Alta; acesso inválido demonstrável pela disposição real do GGUF |
| Resultados variáveis entre execuções | Cópia host não ordenada em relação à fila Vulkan | Alta para a race; contribuição exata ao crash não isolada |
| Crash em prompts/prefills maiores | Destruição de tensor temporário antes do submit/wait do command buffer | Alta quando o caminho temporário é acionado |
| Aparente validação dos novos stubs | Testes sintéticos não representam os tipos, tamanho, carregamento e fluxo reais | Alta |

## 2. Método e evidências examinadas

Foram examinados:

- `docs/plan.md`, o handoff de 2026-08-19 e a auditoria anterior de ativação Q4_K/MoE;
- o artigo em `docs/dspark.pdf`, especialmente a formação dos hidden states, o backbone paralelo, a cabeça Markov e a confiança;
- o diff local de `ds4.c`, `ds4_vulkan.c`, `vulkan/ds4_vk_stubs.c`, shaders e testes;
- o gerenciador de memória/arena Vulkan e a submissão de command buffers;
- os dois GGUFs de suporte disponíveis, incluindo metadados, tipos, offsets e tamanhos de todos os tensores;
- os logs/coredump registrados no handoff;
- o harness Vulkan atual na Radeon 760M.

Não foi repetida a inferência pesada que já provocou GPUVM fault. O replay não é necessário para demonstrar os erros de endereço, lifetime e carregamento abaixo, e acrescentaria risco de novo reset do driver. A validação dinâmica foi limitada ao harness sintético existente.

## 3. Achados

### F-01 — Crítico — A arena DSpark é copiada do arquivo do modelo base

**Evidência.** A inicialização faz, nesta ordem:

1. instala `e->model.fd` como FD Vulkan ativo em `ds4.c:58019`;
2. cria a arena do suporte com `ds4_gpu_set_model_map_range(e->mtp_model.map, ...)` em `ds4.c:58253-58257`;
3. somente depois instala `e->mtp_model.fd` para o mapa de suporte em `ds4.c:58296`.

No backend:

- `ds4_gpu_set_model_fd_for_map()` ignora `model_map` e apenas troca um único FD global (`ds4_vulkan.c:1576-1579`);
- `ds4_gpu_set_model_map_range()` ignora a faixa e `max_tensor_bytes`, chamando a criação genérica de arena (`ds4_vulkan.c:1589-1599`);
- `vulkan/vk_mem.c` mantém um único conjunto global `g_model_fd/g_model_dev/g_model_ino` (`vulkan/vk_mem.c:205-223`);
- a decisão de usar `pread()` compara o FD atual com `dev/ino` obtidos desse mesmo FD, não com o arquivo ao qual `model_map` pertence (`vulkan/vk_mem.c:459-469`);
- uma arena já criada é retornada de forma idempotente e não é recarregada quando o FD muda (`vulkan/vk_mem.c:337-344`).

Como o GGUF base é muito maior que os 5,58 GiB de payload do suporte, os `pread()` de offsets do suporte têm sucesso e copiam os primeiros 5,58 GiB do **arquivo base**. Não há falha de I/O que force um fallback ou revele a troca.

**Impacto.** Todos os pesos do backbone DSpark vistos pelos shaders são lixo semântico. Em paralelo, a cabeça Markov e a lógica de confiança consultam o `mmap` correto do modelo de suporte no lado CPU. O proposer mistura, portanto, duas redes diferentes. Esse defeito sozinho torna a taxa de aceitação zero esperada e impede usar os resultados atuais para avaliar a qualidade do algoritmo.

**Recomendação.** A identidade do arquivo deve pertencer à arena/mapeamento, não a um singleton global. O FD do suporte precisa ser associado ao respectivo `model_map` **antes** de qualquer criação/cópia. Adicionar um teste de regressão que carregue base e suporte simultaneamente e compare amostras ou checksum da arena com o arquivo correto. Trocar apenas a ordem das duas chamadas reduz o sintoma imediato, mas não corrige o contrato global frágil para múltiplos mapas.

### F-02 — Crítico — Um tensor real atravessa duas alocações Vulkan não contíguas

**Evidência.** O caminho base registra spans calculados a partir dos tensores (`ds4_gpu_set_model_map_spans`, por exemplo em `ds4.c:58212`), justamente para evitar cortar um tensor entre alocações. O suporte usa `ds4_gpu_set_model_map_range()` (`ds4.c:58253`), e o backend ignora `max_tensor_bytes` e divide a faixa em chunks genéricos.

Os logs mostram a fronteira do suporte em `4.294.967.292` bytes (`0xfffffffc`). A leitura independente dos dois GGUFs disponíveis encontrou a mesma disposição relevante:

| Propriedade | Valor |
|---|---:|
| Tamanho do arquivo | 5.989.114.272 bytes |
| Início dos dados de tensores | 5.440 |
| Número de tensores | 81 |
| Tensor que cruza o chunk | `mtp.2.ffn_down_exps.weight` |
| Intervalo absoluto | `[4.077.256.800, 4.781.899.872)` |
| Tamanho | 704.643.072 bytes |
| Tipo real | Q2_K (`ggml_type=10`) |
| Dimensões | `[2048, 4096, 256]` |

A fronteira cai dentro desse tensor: depois de 79 experts completos e 262.044 bytes do expert 79 (numeração começando em zero). Logo, dados do fim do expert 79 e dos experts 80–255 não pertencem à mesma alocação do endereço-base do tensor.

`ds4_vk_addr_of()` resolve o ponteiro inicial para um único span (`ds4_vulkan.c:965-981`; tradução de arena em `vulkan/vk_mem.c:601-648`). Os shaders recebem esse BDA e fazem aritmética linear por linha/expert. A segunda alocação não é garantida — e nos logs não é — contígua no espaço de endereços do dispositivo. Ao selecionar os experts afetados, o shader sai do buffer associado ao primeiro endereço.

**Impacto.** Acesso Vulkan inválido com possibilidade direta de GPUVM fault. A seleção dinâmica dos experts explica por que a falha não ocorre no mesmo ponto lógico em todas as execuções. F-01 ainda contamina a própria seleção de experts, aumentando a variabilidade.

O coredump não identifica inequivocamente qual shader causou cada fault observado, portanto não se afirma que todo crash registrado veio dessa instrução específica. O que está demonstrado é que o modelo real inevitavelmente oferece a um shader um tensor cujo contrato de memória está quebrado; trata-se do mecanismo concreto mais forte encontrado.

**Recomendação.** Registrar o suporte por spans em limites de tensor, como já é feito para o modelo base, e falhar na inicialização se qualquer tensor não couber inteiramente em um span. O teste precisa usar o layout/tamanho do GGUF real ou uma arena sintética com tensor atravessando a fronteira máxima de alocação.

### F-03 — Alto — `tensor_copy` e `tensor_write` quebram a ordem da fila Vulkan

**Evidência.** `ds4_gpu_tensor_write()` e `ds4_gpu_tensor_copy()` chamam `ds4_vk_submit_cb(false)` e em seguida executam `memcpy`/`memmove` no mapeamento host (`ds4_vulkan.c:1088-1097` e `ds4_vulkan.c:1112-1123`). `false` submete, mas não espera a conclusão da fila (`vulkan/vk_setup.c:975-1007`). A conversão f32→f16 segue o mesmo padrão (`ds4_vulkan.c:1126-1156`).

O fluxo DSpark grava hidden states com um dispatch de `ds4_gpu_hc_weighted_sum_tensor()` e imediatamente copia a última linha por `ds4_gpu_tensor_copy()`, inclusive nos caminhos de captura de prefill e sufixo verificado (`ds4.c:27387-27397`, `ds4.c:27448-27465` e `ds4.c:27560-27570`). O host pode ler a origem antes de o shader terminar ou sobrescrever um destino que ainda está em uso pela fila.

O problema também aparece dentro do proposer: os caminhos de setup fazem matmul/norm/embed/repeat na GPU e depois usam `ds4_gpu_tensor_copy()` para formar `dspark_stage_input_hc` (`ds4.c:31848-31860` e `ds4.c:31953-31965`). A primeira cópia submete o command buffer, mas começa o `memmove` antes de essa submission terminar. Assim, mesmo após corrigir o arquivo da arena, a entrada do primeiro estágio ainda pode ser formada com dados anteriores/incompletos.

Esse não é o equivalente Vulkan de uma cópia ordenada no mesmo stream. Memória host-visible/coherent resolve visibilidade após sincronização; não cria, por si só, uma dependência de execução entre CPU e fila.

**Impacto.** Hidden state stale, parcialmente atualizado ou pertencente à iteração anterior; propostas instáveis e dependentes de timing. A 780M do 8700G pode mudar a janela da race em relação à 760M atual, mas não elimina o erro. A race também dificulta atribuir os crashes aos novos shaders.

**Recomendação.** Implementar cópia como comando Vulkan no mesmo command buffer/fila, com as barreiras adequadas, ou aguardar explicitamente a conclusão antes do acesso host. Criar um teste de cadeia sem waits incidentais: dispatch que produz padrão → cópia → dispatch consumidor → leitura validada, repetido sob carga.

### F-04 — Alto — Tensor temporário de `stage0` pode ser destruído ainda em uso

**Evidência.** O buffer persistente `g->dspark_stage0_packed` é dimensionado para apenas `block_size + 1` linhas (`ds4.c:16030-16033`). Em `metal_graph_eval_dspark_stage0_batch()`, lotes maiores alocam um tensor temporário (`ds4.c:31611-31637`). Quando `commands_open=true`, pack e matmul apenas gravam comandos; mesmo assim, o tensor temporário é liberado antes de o chamador encerrar/submeter o command buffer (`ds4.c:31638-31660`).

O caminho de seed a partir do prefill chama essa função com command buffer aberto e só o fecha depois de outras operações (`ds4.c:32299` em diante). No Vulkan, `ds4_gpu_tensor_free()` destrói e libera imediatamente o buffer/memória (`ds4_vulkan.c:1008-1028`). O backend já possui uma fila de retirement para outros recursos, mas ela não é usada aqui.

**Impacto.** Use-after-free de recurso Vulkan. O problema é condicionado a `packed_bytes` exceder o buffer persistente — tipicamente captura com mais de seis linhas no modelo de bloco 5 — e, por isso, pode não aparecer no prompt mínimo `pong`, mas é relevante para prompts normais/prefills maiores. Pode causar dados incorretos, reutilização prematura de memória ou GPUVM fault.

**Recomendação.** Manter o tensor vivo até a conclusão da submission/fence, usando o mecanismo de retirement existente, ou dimensionar/reusar armazenamento persistente suficiente. Adicionar teste de lote maior que `block_size+1` com command buffer explicitamente aberto.

### F-05 — Alto — O novo caminho Q4_K não corresponde a nenhum GGUF DSpark disponível

**Evidência.** O comentário e os testes novos descrevem o backbone de suporte como Q4_K. Porém ambos os arquivos reais analisados usam, nas três camadas MoE:

- gate/up: IQ2_XXS (`ggml_type=16`);
- down: Q2_K (`ggml_type=10`).

O dispatcher existente já aceita exatamente a combinação 16/10 (`ds4_vulkan.c:4458` em diante). O novo `ds4_vk_routed_moe_q4k_impl()` só é chamado quando gate **e** down têm tipo 12/Q4_K (`ds4_vulkan.c:4461-4470`) e, portanto, é código morto para os GGUFs fornecidos.

**Impacto.** A implementação Q4_K não desbloqueia o MoE do DSpark real e seus testes não validam o caminho implantado. A correlação temporal “os crashes começaram após os stubs” não implica que o shader Q4_K causou o fault: a remoção de outros stubs permitiu que a execução avançasse, enquanto o Q4_K não é despachado para este modelo.

**Recomendação.** Confirmar formalmente quais variantes de GGUF serão suportadas. Para os arquivos atuais, remover o Q4_K do caminho crítico ou mantê-lo como funcionalidade separada, com modelo/fixture próprio e sem apresentá-lo como paridade do DSpark atual.

### F-06 — Alto — Os testes dão cobertura aparente, mas não cobrem os defeitos de produção

**Evidência dinâmica.** O harness atual foi executado com acesso à Radeon 760M e terminou com:

```text
1868 checks, 0 failures
```

Mesmo assim, o próprio run emitiu o aviso genérico de qword zero que o handoff correlaciona ao crash, mostrando que esse aviso não equivale a falha.

**Lacunas principais.**

- só há um `model_map` por vez; não existe base + suporte com FDs distintos;
- o teste não cria a arena pelo fluxo real de inicialização nem valida a origem dos bytes;
- nenhum tensor cruza uma fronteira de alocação de aproximadamente 4 GiB;
- não há execução da cadeia completa DSpark (captura → projeção → 3 estágios → Markov/confiança → verificação);
- não há teste DSpark em TP-EP com o suporte somente no líder;
- o teste chamado de Q4_K “real” usa 8 experts e pesos Q4_K/Q4_K, não os 256 experts IQ2_XXS/Q2_K dos GGUFs reais;
- esse teste valida apenas o tensor intermediário `mid` (`tests/test_vulkan_parity.c:5914-5920`) e não lê/compara `out`, deixando a etapa down sem oráculo;
- o pack sintético usa dimensões pequenas e não exercita o tensor temporário com command buffer aberto.

**Impacto.** `0 failures` valida kernels isolados em fixtures pequenas, mas não constitui evidência de correção da integração DSpark. O resultado é compatível com todos os defeitos F-01 a F-04.

**Recomendação.** Antes de novo E2E pesado, exigir testes de carregamento multi-modelo, integridade de arena, fronteira de chunk, ordenação producer/copy/consumer e lifetime. Depois, validar cada estágio contra CPU com os pesos reais e somente então ativar proposer/verificador completo.

### F-07 — Médio — O toggle de bisect não isola o caminho que falhou

**Evidência.** `DS4_VK_DISABLE_DSPARK_KERNELS` desliga apenas os três kernels adicionados nesta sessão: Q4_K MoE, atenção não causal e pack (`ds4_vulkan.c:4261-4272`). Ele não desliga:

- criação/cópia da arena do suporte;
- captura dos target hidden states;
- as cópias host não ordenadas;
- buffers e seed de `stage0`;
- o MoE IQ2_XXS/Q2_K realmente usado;
- as cabeças CPU Markov/confiança.

Além disso, a parte Q4_K do toggle nunca é acionada pelos GGUFs atuais.

**Impacto.** Interpretar “toggle ligado/desligado” como separação entre “novos kernels” e “engine DSpark” é incorreto. Um crash antes do primeiro proposer pode continuar relacionado à captura/carregamento DSpark; a ausência de crash pode ser apenas alteração de timing ou interrupção anterior do fluxo.

**Recomendação.** Separar chaves diagnósticas por fase: carregar arena, capturar hidden, pack, atenção, cada estágio, MoE e proposer. Registrar nome do pipeline e fase, não apenas o handle.

### F-08 — Médio — O detector de qword zero em push constants produz falsos positivos

**Evidência.** `vulkan/vk_pipeline.c:486-512` interpreta cada qword dos primeiros 64 bytes de push constants como se fosse um ponteiro de dispositivo. As structs, entretanto, misturam endereços opcionais, dimensões, offsets, flags, floats e padding. Zero é legítimo em vários desses campos. O aviso registra o handle do pipeline, sem nome estável do shader ou schema da struct.

O harness aprovado emitiu o mesmo tipo de aviso e completou todos os 1868 checks. Logo, a presença do log perto de um crash não demonstra que uma raiz BDA estava nula.

**Impacto.** Ruído diagnóstico e risco de perseguir o campo errado. A interpretação do handoff de que o qword no offset 8 causou o GPUVM fault não é sustentada por essa instrumentação.

**Recomendação.** Validar apenas campos conhecidos como BDA, com metadados por pipeline, e imprimir nome do shader/campo. Campos opcionais devem ser aceitos explicitamente.

### F-09 — Médio — O orçamento de startup omite memória do DSpark

**Evidência.** O cálculo de memória soma `e->startup_model_span_bytes`, que representa os spans do modelo base (`ds4.c:37196-37242`). A arena do suporte (~5,58 GiB de payload), os buffers de hidden states capturados e os buffers do proposer não entram nesse total.

Para uma capacidade de prefill de 4096 e três hidden states de 4096 floats, só a captura f32 corresponde a aproximadamente 192 MiB, além dos demais tensores; a arena do suporte é o componente omitido dominante.

**Impacto.** O log de “planned GPU memory” é otimista. No cluster pretendido, o suporte/DSpark fica no líder, portanto a assimetria de memória entre líder e follower precisa constar do planejamento. Isso pode reduzir a margem disponível para contexto e tornar o nó líder o limitante.

**Recomendação.** Incluir arena de suporte, captura e workspaces no orçamento, separados por rank. Aplicar os mesmos gates de RAM livre já definidos em `plan.md` usando o pico real do líder.

### F-10 — Baixo — Validações de dimensão/overflow dos novos kernels são incompletas

**Evidência.** No wrapper do pack (`ds4_vulkan.c:5738-5745`), algumas multiplicações ocorrem antes da verificação de overflow; a expressão testada também pode transbordar antes da comparação. No shader `vulkan/shaders/vk_pack_slot_rows.comp`, `width * n_rows * n_slots` usa 32 bits, sem o wrapper limitar o produto a `UINT32_MAX`.

No wrapper Q4_K, strides de 64 bits são reduzidos para `uint32_t` sem teste e as dimensões são verificadas por múltiplos de 32, embora o bloco Q4_K use `QK_K=256`.

**Impacto.** Não explica os modelos/dimensões atuais, mas deixa o contrato inseguro para entradas grandes ou variantes futuras e reduz a utilidade dos checks como barreira de segurança.

**Recomendação.** Fazer multiplicações verificadas passo a passo, validar limites de todos os casts e alinhar requisitos de dimensão ao formato quantizado real.

### F-11 — Baixo no cluster atual / Alto se `multi_tier` for habilitado — Cache de suporte continua stub no Vulkan

**Evidência.** O ramo `engine_install_dspark_support_cache()` exige sucesso de `ds4_gpu_register_support_map()` (`ds4.c:56959`). A implementação Vulkan ainda é um stub que emite warning e retorna zero (`vulkan/ds4_vk_stubs.c:134-156`), de modo que o ramo falha antes de instalar qualquer tensor de suporte. `ds4_gpu_device_cache_support_tensors()` também continua stub.

**Impacto.** Isso não é o TP-EP de dois processos/nós definido em `plan.md`; o próprio plano distingue as APIs `multi_tier` da divisão TP de dois nós. Portanto não explica os crashes do líder atual. Entretanto, qualquer configuração Vulkan que entre em `e->multi_tier` com DSpark falhará deterministicamente, apesar de a detecção/planejamento do suporte existir.

**Recomendação.** Rejeitar essa combinação cedo com mensagem explícita enquanto ela não for suportada, ou implementar e testar o registro/cache. Não deixar um retorno de stub definir silenciosamente a semântica do caminho.

## 4. Relevância do 8600G atual e do cluster 2×8700G

A diferença 760M/780M não altera nenhum dos defeitos de correção: associação de FD, fronteira de alocação, ordenação e lifetime são bugs independentes do número de CUs. Ela pode mudar frequência/timing e, assim, a taxa aparente de reprodução das races.

O desenho em cluster é diretamente relevante por três motivos:

1. o GGUF base é sharded entre os ranks, mas o suporte DSpark é carregado no líder; o singleton de FD passa a associar uma arena global de suporte ao shard base ativo naquele processo;
2. o líder passa a ter ~5,58 GiB adicionais de arena mais workspaces/captura não refletidos pelo orçamento atual;
3. os novos testes Q4_K incluem lógica de faixa TP de experts que não é executada pelo formato real 16/10; a paridade precisa ser validada especificamente no fluxo TP-EP usado em produção.

Portanto, a Radeon 760M é adequada para testes pequenos de correção, mas um resultado sem crash nela não libera a 780M. A progressão recomendada é validar primeiro single-node/single-rank com os pesos corretos e depois o líder/follower 2×8700G.

## 5. Ordem recomendada de correção e gates

### P0 — Conter

- manter DSpark desabilitado por padrão no Vulkan/TP-EP;
- não usar a taxa de aceitação atual como indicador do algoritmo ou do checkpoint;
- não repetir E2E pesado até corrigir F-01, F-02 e F-04.

### P1 — Corrigir integridade e segurança de memória

1. tornar a associação FD↔map/arena explícita e criar a arena do suporte a partir do arquivo correto;
2. registrar spans do suporte em limites de tensor e rejeitar qualquer tensor dividido;
3. ordenar cópias Vulkan na fila ou esperar antes do acesso host;
4. aposentar temporários somente após fence/submission concluída.

### P2 — Fechar cobertura antes do E2E

Exigir os seguintes gates, todos sem warning de validação Vulkan/GPUVM:

- base e suporte simultâneos; amostras de arena iguais ao GGUF de origem;
- fixture com tensor maior/posicionado através do limite de chunk, provando que ele fica inteiro em um span;
- producer GPU → copy → consumer GPU repetido, sem stale data;
- `stage0` com mais de seis linhas e command buffer aberto;
- paridade CPU/GPU de cada um dos três estágios com tipos reais 16/10 e experts selecionados antes/depois da antiga fronteira;
- validação de `mid` **e** `out`;
- proposer single-rank com distribuição de `proposal0` não degenerada, confiança finita e alguma aceitação;
- só depois, TP-EP 2 ranks, verificando memória do líder e equivalência dos tokens/propostas ao single-rank.

### P3 — Limpar diagnóstico e escopo

- corrigir/remover alegações de Q4_K como formato do checkpoint atual;
- substituir o detector genérico de qword zero por validação tipada por pipeline;
- dividir o toggle de DSpark por fase;
- contabilizar a memória DSpark no planejamento de startup por rank.

## 6. Conclusão

Os dois sintomas relatados não apontam para uma única falha nos stubs. A aceitação zero é explicada de forma suficiente pelo carregamento do arquivo errado na arena de suporte. Os crashes têm um caminho determinístico de endereço inválido no tensor `mtp.2.ffn_down_exps.weight`, além de um use-after-free condicionado ao tamanho do prefill e uma race de cópia presente no fluxo comum.

Os stubs de atenção/pack provavelmente permitiram que a execução avançasse até caminhos antes inalcançáveis; isso explica a coincidência temporal sem atribuir o GPUVM fault ao novo Q4_K, que não é usado pelos modelos fornecidos. A implementação deve ser tratada como experimental e bloqueada até os quatro gates P1 e os testes de integração P2 estarem verdes.

## Apêndice A — Identidade dos GGUFs de suporte inspecionados

Os dois arquivos têm o mesmo tamanho, número de tensores, tipos e offsets relevantes, mas conteúdo global diferente:

| Arquivo | SHA-256 |
|---|---|
| `gguf/DeepSeek-V4-Flash-DSpark-support.gguf` | `8b3adf5942bec22ae2ea867cd7079cf13530ba83ffcffaf00f5de48664a1a34e` |
| `/home/terminator/ai_models/Deepseek-v4-U2-GGUF/DeepSeek-V4-Flash-DSpark-support-0731.gguf` | `7e319924541db3f7a163ed7e11d7532a70d48228ab59d36cb81e1d4511885360` |

## Apêndice B — Auditoria pós-correções no cluster (run de 2026-08-20 14:27)

Após a correção de F-01 a F-04, o log `dspark-fixed.log` mudou o diagnóstico
substancialmente: o proposer deixou de ser degenerado, produziu blocos de um e
dois tokens, e o alvo aceitou 6 de 8 drafts propostos (75%). Isso confirma que o
GGUF Preview e seu suporte DSpark correspondente estão semanticamente ativos.
O run terminou, porém, durante a quinta verificação executada:

```text
ds4-tp: timeout waiting for bulk RDMA round (0/2 recvs, send=1)
ds4-tp: RDMA batch gate seq 216 failed — TCP fallback, RDMA disabled for the session
ds4: TP gate exchange failed (layer 0 gate 1 seq 216)
```

### F-12 — Crítico — O dreno da janela RDMA perde o crédito do primeiro bloco

O gate em lote pré-postava os receives do primeiro round e, em seguida, drenava
a janela de receives do decode. Os dois tipos de completion compartilham a
mesma CQ. Se o peer chegasse primeiro, o dreno consumia também as completions
marcadas como `BULK` e incrementava `bulk_recv_done`. Só depois disso
`tp_rdma_big_gate_exchange()` capturava seu `recv_anchor`. A completion já
consumida passava a fazer parte da âncora, em vez de satisfazer o round atual;
o código esperava então uma segunda cópia que nunca seria enviada. O sintoma
resultante é exatamente `0/N recvs, send=1` apesar de o payload ter chegado.

**Correção implementada.** A âncora monotônica é capturada antes do pre-post e
do dreno e passada explicitamente para o exchange, tanto no batch gate do
verificador quanto no big gate de prefill. O teste `test_tp_rdma_bulk` ganhou um
atraso determinístico no rank 0 depois do pre-post, forçando a completion BULK
a ser consumida pelo dreno. Três rounds RDMA de 2 MiB passaram com a correção.

### F-13 — Alto — Aceitação parcial TP descartava o trabalho do verificador

O líder já capturava frontiers intermediários do compressor, mas o worker não.
Por isso toda aceitação parcial no TP restaurava o snapshot anterior e
reexecutava cada token aceito pelo decode normal em ambos os ranks. No run
anterior de bloco fixo, esse replay custou aproximadamente 4,14 s e fez o ganho
líquido ficar ainda mais negativo.

**Correção implementada.** O protocolo TP foi elevado de v8 para v9 e o frame
`VERIFY_COMMIT` agora distingue `FULL`, `PREFIX` e `REPLAY`. Ambos os ranks
capturam os mesmos frontiers intermediários e podem confirmar diretamente o
prefixo aceito. A troca de versão é deliberadamente incompatível: um binário
v8 interpretaria o novo modo `PREFIX` como commit completo e corromperia o
estado. Portanto líder e worker precisam obrigatoriamente usar esta mesma
build.

### F-14 — Médio — Bloco de um token é sempre deficitário

Com confiança 0,7, duas das cinco verificações úteis do log tinham comprimento
1. Aceitar esse único draft ainda exige avaliá-lo no alvo para produzir os
logits da continuação. Logo, comparado ao decode normal, a avaliação do alvo
permanece e todo o custo do proposer é adicional; não existe avaliação que
possa ser economizada. O caminho em lote também introduzia diferença numérica
no frontier sem possibilidade de ganho.

**Correção implementada.** Prefixos de confiança de comprimento 1 são tratados
como `no-draft`. O scheduler adaptativo pode então pausar novas tentativas em
trechos de baixo rendimento. Blocos de comprimento 2–5 continuam elegíveis.

### F-15 — Baixo — `saved/net_saved` ficava incorreto com scheduler desligado

O acumulador de tempo-alvo economizado estava dentro do retorno antecipado do
scheduler. Assim, um run diagnóstico com `DS4_DSPARK_SCHEDULER=0` reportava
`saved=0` mesmo tendo commits diretos. A telemetria foi separada da decisão do
scheduler; desligar a política não desliga mais a contabilização.

### F-16 — Baixo — Log diagnóstico podia partir UTF-8 entre tokens no CLI

No arquivo `execucao`, a resposta terminou com dois `U+FFFD` separados por
linhas de `DS4_DSPARK_SPEC_LOG`. O byte-level BPE pode dividir um emoji entre
dois tokens. O CLI escrevia imediatamente a primeira metade em stdout; uma
linha de stderr entrava no meio; a segunda metade chegava depois. O terminal
recebia duas sequências UTF-8 inválidas e as mostrava como `�`, embora os tokens
e o estado do modelo estivessem corretos.

**Correção implementada.** O `token_printer` agora retém até quatro bytes de
uma cauda UTF-8 incompleta e só escreve o code point completo. Logs podem
continuar aparecendo entre tokens, mas não dentro de um caractere multibyte.
Para capturas legíveis, stdout e stderr ainda devem ser separados
(`2>dspark.log`).

### Interpretação de desempenho do run

O proposer consumiu 811 ms em 11 ciclos (~74 ms/ciclo). Excluindo o timeout de
20 s, as quatro verificações concluídas ainda somaram aproximadamente 690 ms,
enquanto o decode normal medido no mesmo run ficou próximo de 112 ms/token.
Portanto a aceitação percentual de 75% não é suficiente: os blocos eram curtos
e a métrica relevante é quantos tokens-alvo são avançados por
`T_proposer + T_verify`. A próxima execução no par deve validar primeiro a
estabilidade do protocolo v9 e depois registrar a distribuição de blocos,
`direct_partial`, `verify_layer` e `net_saved`; taxa de aceitação isolada não é
um gate de performance.

### F-17 — Médio — Verificador TP desfazia o lote no MoE de cada camada

O arquivo `execucao` confirmou estabilidade, mas não ganho: 8,49 t/s contra
aproximadamente 9,7 t/s no controle sem DSpark. Na implementação Vulkan do
verificador, `metal_graph_encode_layer_ffn_batch()` recebia o bloco inteiro,
mas o ramo `tp_split_batch_moe` criava quatro views por linha e chamava
`ds4_gpu_routed_moe_one_tensor()` uma vez para cada token. Assim, um bloco de
2–5 tokens voltava a pagar repetidamente a abertura dos despachos MoE de
decode, antes de fazer um único batch gate TP.

**Correção implementada.** No Vulkan, o ramo agora chama
`ds4_gpu_routed_moe_batch_tensor()` uma vez para todas as linhas e grava os
parciais diretamente no slab TP da camada. O kernel em lote já aplica a mesma
faixa contígua de experts do rank; o batch gate e a soma em ordem canônica não
mudaram. `DS4_VK_TP_VERIFY_SCALAR_MOE=1` restaura o caminho por linha para A/B.
A paridade local passou em 1.881 checks, inclusive a soma dos dois ranks com
split 60/40. O ganho de tempo ainda precisa ser medido no cluster 2×APU, pois
esse teste não inclui RDMA nem as 61 camadas do modelo real.

### F-18 — Baixo — Bypass do scheduler era contabilizado como `no-draft`

Cada token deliberadamente pulado pelo backoff aparecia primeiro como
`DSpark scheduler skip` e depois como `DSpark spec skip no-draft`. Esses
bypasses também incrementavam `cycles`, `no_draft` e o bucket zero do
histograma. Por isso o grande número de linhas `skip no-draft` em `execucao`
superestimava fortemente quantas vezes o proposer realmente havia sido
executado sem formar um bloco. Das 79 linhas desse tipo, 64 eram bypasses do
scheduler; restam 15 tentativas reais sem bloco, contra quatro blocos úteis de
comprimento 2. No run anterior, quatro sucessos em dez tentativas pareciam
melhores, mas dois eram blocos de comprimento 1, sem economia possível. O
rendimento de blocos potencialmente úteis ficou, portanto, praticamente igual:
2/10 (20%) antes e 4/19 (21%) em `execucao`.

**Correção implementada.** A marca `dspark_sched_skipped_cycle` agora é
consumida antes da contabilidade de tentativa. O log usa
`DSpark spec bypass scheduler`; `scheduler_skips` continua contando o backoff,
enquanto `cycles`, `no_draft` e `accepted_len_hist=0` passam a representar
somente tentativas reais. O tempo de manutenção do ring/cache permanece em
`propose_ms`/`spec_total`, portanto a correção não oculta overhead.

### F-19 — Alto — Backoff após commit aceito zerava o cache do suporte

No run `dspark-fixed.log` das 15:14, os dois blocos propostos tinham comprimento
3 e foram integralmente aceitos. Depois do segundo commit, a captura target
válida cobria `[51,55)`, mas a fronteira KV do suporte ainda terminava em 52:
o proposer havia materializado apenas sua linha de entrada, enquanto as linhas
aceitas existiam na captura produzida pelo verificador. Como o scheduler entrou
em backoff imediatamente, tentou manter o ring diretamente em `pos=55`.
`metal_graph_dspark_ring_maintain()` rejeitou o salto 52→55 e o chamador zerou
o cache. Da tentativa seguinte (`pos=59`) até o final, o log repetiu
`cache_len=0 stage_block=failed stage_chain=failed`; 55 de 57 tentativas reais
ficaram sem draft. Os 9,51 t/s do run medem, portanto, duas verificações e uma
longa execução quase sem DSpark, não operação especulativa sustentada.

**Correção implementada.** Antes de manter o ring durante um bypass, o
scheduler agora verifica se existe uma captura batida cujo fim coincide com a
posição atual. Nesse caso materializa, para cada estágio, as linhas target
aceitas no cache do suporte e só então acrescenta a linha corrente. Isso usa o
mesmo caminho de seed que uma tentativa normal já usava e cobre commits
completos e parciais. Os contadores finais
`scheduler_cache_reseeds`/`scheduler_cache_resets` foram adicionados; o gate do
próximo run é pelo menos um reseed quando commit e backoff coincidirem e zero
resets.

### Medição do run das 15:14

- geração: 9,51 t/s (controle sem DSpark próximo de 9,7 t/s);
- drafts: 6 propostos, 6 aceitos, dois blocos completos de comprimento 3;
- verifier: 966,9 ms; tempo-alvo estimado economizado: 597,7 ms;
- proposer total, incluindo manutenção/bypasses: 750,4 ms;
- ganho líquido contabilizado: `net_saved=-1157,9 ms`.

Mesmo sem o F-19, os dois blocos observados ainda eram deficitários: cada
verificação custou ~483 ms para economizar ~299 ms de avaliações-alvo. O batch
MoE reduziu a regressão global, mas não tornou esse caminho lucrativo. Uma
medição de produção deve omitir `DS4_DSPARK_PROBE=1`: o probe separa o setup
stage0, desativa a fusão do hidden final, executa uma atenção não causal extra
e emite uma linha extensa por tentativa. `DS4_DSPARK_STATS=1` sozinho mantém a
telemetria necessária sem selecionar esse caminho diagnóstico.

### F-20 — Alto — Matmuls Vulkan não reutilizavam pesos nos microbatches DSpark

O run completo posterior provou que correção e desempenho eram problemas
separados. Ele terminou sem erro de verifier/TP, aceitou 48/54 drafts (88,89%)
e fez commits diretos, mas caiu de aproximadamente 9,7 t/s no controle para
7,22 t/s. A atribuição foi inequívoca:

```text
verify=9084.545 ms  verify_layer=8959.730 ms
propose=3800.626 ms saved=5002.631 ms net_saved=-8187.413 ms
draft_len_hist=2:20,3:3,5:1
```

O verifier gastou em média 378,5 ms por bloco verificado. Quase todo esse tempo
ficou nas camadas, não em upload, snapshot, head, readback ou RDMA. Apesar disso,
`vk_matvec_q8_0_tiled` e `vk_matvec_f16_tiled` só eram selecionados para
`n_tok >= 32`. Para os blocos reais de 2–5 tokens, o backend voltava ao matvec
`(row, token)`: cada token relia todos os pesos da projeção. É precisamente a
geometria ruim que implementações Strix-Halo recentes tratam como SMALLN.

**Correção implementada.** Foram adicionados:

- `vk_matvec_q8_0_smalln.comp`;
- `vk_matvec_f16_smalln.comp`;
- seleção automática para `2 <= n_tok <= 8`, com tile de duas linhas por oito
  tokens e 16 acumuladores por lane;
- rollbacks estreitos `DS4_VK_Q8_SMALLN=0` e
  `DS4_VK_F16_SMALLN=0`; os switches históricos `*_TILED=0` continuam sendo
  rollbacks amplos;
- A/B bit-exato no harness e microbenchmark isolado com
  `DS4_VK_MICROBENCH_SMALLN_ONLY=1`.

Na Radeon 760M/RADV PHOENIX temporária, a projeção Q8 `1024x32768` ficou 1,61x,
2,11x, 2,93x e 3,75x mais rápida para N=2/3/5/8. Uma projeção F16
`4096x512` ficou 1,21x, 1,20x, 1,46x e 2,04x mais rápida. O harness completo
passou em **1900 checks, zero falhas**, incluindo igualdade bit a bit entre
SMALLN e baseline.

### F-21 — Médio — Scheduler conhecia aceitação, mas ignorava break-even no Vulkan

O scheduler já reagia a blocos curtos e ausência de draft, porém seus limites
de tempo e de custo/economia tinham fallback zero. Assim, mesmo depois de medir
que `propose + verify` excedia amplamente os decodes-alvo evitados, continuava
sondando em intervalos curtos pelo restante da geração. Aceitação alta não
corrige essa inequação.

**Correção implementada.** No build Vulkan, a política econômica agora:

1. acumula quatro tentativas reais;
2. compara `extra_ms` com `saved_ms` usando razão de break-even 1,0;
3. se negativa, pausa 32 ciclos/token e volta a sondar depois;
4. publica `scheduler_economic_pauses` nas estatísticas.

Isso limita regressão em prompts/contextos onde o verifier ainda não amortiza
o proposer, sem desligar permanentemente o DSpark. Os defaults são apenas do
Vulkan; Metal/CUDA/ROCm preservam a política original. Para reprodução
timing-independent, `DS4_DSPARK_SCHEDULER_TIMING=0` desliga a decisão. Os knobs
`DS4_DSPARK_SCHEDULER_BREAK_EVEN_WINDOW`,
`DS4_DSPARK_SCHEDULER_MAX_EXTRA_SAVED_RATIO_MILLI` e
`DS4_DSPARK_SCHEDULER_UNPROFITABLE_SKIP` permitem A/B.

### Comparação com o DS4 original e com o fork Strix Halo

O DS4 original otimizou a semântica geral por avaliação target em lote,
argmax/head fundido e commit direto do frontier; seu próprio código ainda
descreve o verifier como a primeira versão de produção, não como o microbatch
manual final N=2/N=4. O QA oficial também trata DSpark como caminho que precisa
de medição explícita de `verify_layer`/`net_saved`; suporte funcional não é
garantia de ganho em todo backend.

O `master` atual de
[`Nathanw1014/strix-halo-llamacpp`](https://github.com/Nathanw1014/strix-halo-llamacpp)
não contém uma implementação DSpark localizável; a afirmação anterior sobre
uma branch `strix-halo-fullstack` não foi confirmada na árvore atual e fica
retirada. O repositório é útil como catálogo de otimizações Vulkan/llama.cpp,
não como implementação compatível a copiar para o backend manual do DS4.

Os resultados publicados no
[`README`](https://github.com/Nathanw1014/strix-halo-llamacpp/blob/master/README.md)
e o histórico técnico em
[`BRANCHES.md`](https://github.com/Nathanw1014/strix-halo-llamacpp/blob/master/BRANCHES.md)
reforçam quatro decisões para este trabalho:

- wave32 e reutilização de pesos em tiles são ganhos reais para Q8; foi a
  direção já usada nos SMALLN do DS4;
- rowlists removem trabalho MoE desperdiçado e costumam superar simples ajustes
  de tile/inteiros, coerente com o ROWLIST v2 daqui;
- padding LDS/CoopMat tem ganho forte em matmul grande, mas não se transfere
  automaticamente ao matvec escalar N=2--3;
- Flash Attention com dequantização/organização de K/V uma única vez e reuso
  entre queries é a pista nova mais aderente ao verifier de contexto longo.

Não é seguro copiar SPIR-V/ggml diretamente. A primeira adaptação comprovada é
SMALLN para N=2–8; atenção N pequeno já usa aqui uma wave32 por
`(query, head)`, portanto não havia o mesmo gate mínimo de 64 linhas observado
em algumas rotas ggml. O princípio mais importante do fork é priorizar remoção
de trabalho/tráfego repetido; knobs sobre kernels bandwidth-bound tendem a
produzir ganhos marginais ou regressões.

### F-22 — Alto — Markov+argmax continuava fora da GPU no Vulkan

O aviso
`ds4_gpu_dspark_markov_argmax_tensor() not implemented yet` tinha impacto
direto. A implementação entrava no stub e, para cada posição do draft, fazia
readback de uma linha inteira de 128.000 logits (~500 KiB), percorria no CPU a
matriz Q8_0 `W2` de aproximadamente 33 MiB e calculava o argmax. Além da
latência, esse scan competia pela mesma DDR5 usada pela iGPU. A taxa de
aceitação podia continuar correta, mas o caminho anulava boa parte da vantagem
de manter o proposer na GPU.

**Correção implementada.** `vk_dspark_markov_argmax.comp` funde:

- dot Q8_0 × Q8_0 de rank 256 (`d1*d2*sum(q1*q2)`);
- soma com os logits residentes;
- redução argmax determinística, escolhendo o menor token em empate;
- readback de somente 8 bytes com token/chave de validade.

Cada wave32 processa uma linha do vocabulário, com quatro lanes por bloco Q8_0
e oito valores por lane. O scratch persistente é aposentado de forma ordenada
quando cresce. `DS4_VK_DSPARK_MARKOV=0` é o rollback e
`DS4_VK_DSPARK_MARKOV_GROUPS` permite ajuste de 32 a 8192 grupos.

Na Radeon 760M, a geometria real `128000x256` encontrou o melhor ponto em
2048 grupos: **0,476 ms**, leitura efetiva de **73,1 GB/s**. A primeira
geometria experimental levava ~2,8–3,3 ms; a versão final ficou ~6,1× mais
rápida. O harness cobre vocabulário com cauda, oráculo CPU independente,
empate, limites e rollback.

### F-23 — Médio — RMSNorm e RoPE do q-path usavam dois dispatches

O proponente executava RMSNorm por cabeça e RoPE parcial como dois kernels,
com uma barreira e uma passagem global intermediária. O mesmo wrapper também
é usado pela preparação Q do modelo-alvo. Foi adicionado
`vk_head_rms_norm_rope.comp`: uma wave32 por `(token,head)`, normalização
armazenada em LDS para preservar a fronteira de arredondamento f32 do caminho
anterior e RoPE YaRN adjacente no mesmo dispatch. O bloco de suporte passou a
usar diretamente o wrapper fundido. `DS4_VK_HEAD_NORM_ROPE=0` restaura os dois
dispatches.

Na geometria real de 64 heads, dimensão 512 e 128 dimensões rotativas, a fusão
foi 1,17×, 1,21× e 1,09× mais rápida para N=1/3/5. O ganho absoluto é pequeno
(~0,006–0,010 ms por chamada), portanto esta é uma limpeza de cadeia, não a
solução principal do desempenho.

### F-24 — Alto — MoE ainda usava geometria de decode nos blocos de 3–8 linhas

Os GGUFs reais esclarecem o alvo: o suporte preview contém 6 tensores
IQ2_XXS, 3 Q2_K e 31 Q8_0. Portanto, seus três blocos MoE usam o mesmo caminho
IQ2_XXS/Q2_K do modelo principal; os kernels Q4_K são compatibilidade adicional,
não o caminho quente deste arquivo. Para N pequeno, o shader normal ainda
abria workgroups por `(linha,slot)`, inclusive slots não pertencentes ao rank,
e não agrupava as linhas por expert.

**Correção implementada.** O modo ROWLIST foi separado:

- modo 1 mantém o caminho completo prefill, cuja projeção down reordena somas
  dentro da tolerância documentada;
- modo 2 agrupa apenas gate/up, que é bit-exato, e conserva o `sum6` original;
- modo 2 passa a ser automático para N=3–8; N=2 permanece no baseline;
- `DS4_VK_MOE_SMALLN_ROWLIST=0` é o rollback estreito;
  `DS4_VK_MOE_ROWLISTS=0|1|2` continua tendo precedência explícita.

No microbenchmark real `4096→2048→2048`, seis slots e 32 experts, o modo
bit-exato economizou 0,5–3,8% com seleções disjuntas e 3,8–9,0% com experts
repetidos em N=2/3/5. O modo completo chegou a 5,6–14,3%, mas não foi adotado
no verifier por alterar a ordem da redução. Em geometria real
`4096→2048→4096`, a saída do modo 2 foi comparada com `memcmp` e ficou
**bit a bit idêntica**; a suíte completa terminou em **1916 checks, zero
falhas**, incluindo TP-EP 60/40.

A primeira execução com o default novo expôs ainda um bug de capacidade no
scratch persistente: um uso anterior com quatro experts alocava
`counts/offsets` pequenos, e o uso posterior com 256 experts não os fazia
crescer. Todos os cinco buffers ROWLIST agora registram capacidade, alocam o
novo buffer antes da troca e aposentam o antigo pela timeline Vulkan. A
regressão que executa 4→256 experts passou em 1916/1916; além do overflow, isso
fecha o lifetime de crescimento com command buffer potencialmente em voo.

### Trilha futura — PCTree (`2608.02123v1.pdf`)

O paper *From Chains to Trees: Parent-Conditioned Drafting for
Semi-Autoregressive Speculative Decoding* é diretamente compatível com a
cabeça Markov já treinada: expande filhos separadamente por parent, reutiliza
os mesmos logits do backbone e não exige retreinamento nem pass adicional do
backbone. Contudo, ele exige top-k Markov batched, seleção de árvore,
`retrieve indices`, máscara de atenção ancestral e verificação target em
árvore — recursos que o verifier linear atual não possui.

O custo publicado também impede tratá-lo como correção imediata. No H20 BF16,
com `k=4, N=32`, Markov+árvore subiu de 0,65 para 3,52 ms/rodada em B=7 e de
1,09 para 5,24 ms em B=16; o ganho veio de reduzir o número de rodadas por
uma aceitação média maior. Neste cluster, a verificação linear de apenas 2–5
tokens ainda custa centenas de milissegundos e atravessa gates TP/RDMA. Levar
32 nós aumentaria justamente o trabalho dominante. PCTree deve ser reavaliado
somente depois de o DSpark linear ficar `net_saved > 0`, com kernels e gates
eficientes até N=32; então `k=2` e orçamento pequeno devem ser os primeiros
pontos, pois o próprio paper mostra saturação rápida e ótimo dependente do
hardware.

### Medição pós F-22/F-24 no cluster — `dspark-next.log`

O primeiro run completo no par, já com Markov Vulkan fundido, RMSNorm+RoPE
fundido e ROWLIST v2 automático, manteve **exatamente as mesmas decisões
especulativas** de `dspark-smalln.log`: 24 ciclos, 21 drafts propostos, 19
aceitos, 90,48% de aceitação, oito `full`, um `partial`, 15 ciclos sem draft e
os mesmos histogramas (`draft=2:6,3:3`; `accepted=0:15,1:1,2:6,3:2`). Isso faz
deste par um A/B especialmente útil para medir custo, sem a aceitação mascarar
o resultado.

| Métrica | `dspark-smalln.log` | `dspark-next.log` | Variação |
|---|---:|---:|---:|
| Prefill | 10,11 t/s | 10,13 t/s | +0,20% |
| Geração | 9,07 t/s | **9,17 t/s** | **+1,10%** |
| `propose` | 1130,831 ms | 1092,953 ms | -3,35% |
| `prop_chain` | 634,762 ms | 611,656 ms | -3,64% |
| `prop_markov` | 78,062 ms | 64,546 ms | **-17,31%** |
| `snapshot` | 57,016 ms | 32,551 ms | -42,91% |
| `verify` | 2792,637 ms | 2761,626 ms | -1,11% |
| `verify_layer` | 2776,312 ms | 2744,427 ms | -1,15% |
| `spec_total` | 2855,574 ms | 2798,180 ms | **-2,01%** |
| `target` | 24211,832 ms | 23993,047 ms | -0,90% |
| `saved` | 1973,487 ms | 1977,667 ms | +0,21% |
| `net_saved` | -2012,918 ms | **-1913,465 ms** | +99,453 ms; perda 4,94% menor |

O run foi funcionalmente limpo: `errors=0`, `replay_fallbacks=0`,
`verifier_unavailable=0` e `scheduler_cache_resets=0`. Os marcadores confirmam
que todos os novos caminhos entraram: `fused Vulkan head RMSNorm + RoPE`,
`f16 SMALLN tiled`, `Q8_0 SMALLN tiled`, `MoE ROWLISTS v2 pair-only bit-exact`
e `Vulkan DSpark fused Q8_0 Markov argmax` com 2048 grupos Wave32.

O ganho interno é real, mas ainda não torna a especulação rentável. Houve nove
blocos verificados (`full + partial`), com média de 2,11 drafts aceitos por
bloco. O verifier ainda custa 306,85 ms/bloco, dos quais 304,94 ms estão nas
camadas, enquanto a economia target é só 219,74 ms/bloco. Portanto,
**`verify + snapshot` sozinho já excede a economia**, antes de cobrar os
1092,953 ms do proponente. Contra o controle aproximado informado de ~9,7 t/s
sem DSpark, 9,17 t/s ainda é ~5,5% mais lento.

O delta global de +0,10 t/s deve ser tratado como indicativo até três repetições
intercaladas DSpark on/off, pois o próprio `target` variou -0,90%. O corte de
17,31% no Markov e de 2,01% no agregado especulativo, com decisões idênticas,
é evidência mais forte. A queda de `snapshot` também pode conter variação de
sincronização e precisa de repetição.

O gargalo prioritário passa a ser `verify_layer` (99,4% de `verify`), seguido
por `prop_chain` (55,96% de `propose`) e `prop_logits` (148,810 ms). Markov
agora soma somente 64,546 ms no run e deixou de ser o primeiro alvo. Dois
avisos de stub permanecem no log. O antigo
`ds4_gpu_set_streaming_expert_cache_budget()` é chamado pela inicialização
genérica, mas não tem efeito nesta execução sem `--ssd-streaming`; aparece
também nos controles anteriores e não é DSpark. Já
`ds4_gpu_matmul_f16_pair_compressor_store_tensor()` tem fallback correto e
não invalida o run; ele deve ser implementado apenas se timestamps mostrarem
que o compressor target é material dentro de `verify_layer`.

### Retomada — atribuição diagnóstica do verifier

A medição anterior só permitia inferir nove verificações a partir de
`full + partial` e misturava todas as geometrias no agregado
`verify_layer=2744,427 ms`. O código agora registra as chamadas que realmente
entraram no verifier por N, com contagem, tempo total/médio e componentes
`upload/layer/head/read`. Isso evita atribuir custo a drafts que falharam no
primeiro logit e nem chegaram ao batch target.

O modo opt-in `DS4_DSPARK_VERIFY_PROFILE=1` também passou a emitir wall time de
`setup`, de cada camada e da cabeça no primeiro verifier. A última camada é
fechada antes da cabeça, o que remove a ambiguidade anterior. Em conjunto com
`DS4_VK_TS=1` e `DS4_TP_GATE_TRACE=1` nos dois ranks, o próximo log poderá
separar kernel, espera de chegada, troca/rodada RDMA e sincronização por camada
e por `rows=N`. Nenhum desses modos deve ser usado para throughput.

A build Vulkan terminou com apenas os warnings preexistentes e a suíte local
na Radeon 760M repetiu **1916 checks, zero falhas**. A conclusão do A/B de
throughput anterior não é alterada; o run intrusivo que fecha a atribuição da
build diagnóstica está documentado abaixo.

### Perfil executado no par misto — `log/log_dspark/`

Essa pendência foi fechada com a build SHA-256
`374ddea0b089236b8fd0e483c981f79cdf032a5878c10e0ac8dbd5f19b24f95f`.
O líder foi executado com `DS4_VK_TS=1`, `DS4_TP_GATE_TRACE=1`,
`DS4_DSPARK_VERIFY_PROFILE=1` e `DS4_DSPARK_STATS=1`; o worker recebeu os
três modos diagnósticos correspondentes. Evidência:

- `log/log_dspark/dspark-next.log`: líder Ryzen 5 8600G / Radeon 760M,
  96 GB, memória informada temporariamente em DDR5-7200;
- `log/log_dspark/worker_new.log`: worker Ryzen 7 8700G / Radeon 780M,
  48 GB.

Portanto, este run não ocorreu ainda no destino homogêneo 2×8700G. A máquina
mais lenta também é o coordenador que carrega 5,58 GiB de suporte DSpark e
possui 65% dos experts do target. O worker de 48 GB impede simplesmente trocar
os papéis com um shard target grande: ele não teria margem para o suporte. Com
apenas 35% o suporte provavelmente caberia, mas os 65% continuariam na 760M e
o caminho crítico do target não melhoraria.

#### Validade funcional e limite da métrica global

O run preservou exatamente 24 ciclos, 21 propostas, 19 drafts aceitos,
90,48%, oito blocos `full`, um `partial` e histogramas
`draft=2:6,3:3`/`accepted=0:15,1:1,2:6,3:2`. Terminou com `errors=0`,
`replay_fallbacks=0`, `verifier_unavailable=0` e sem fallback RDMA. Isso valida
o perfil funcionalmente.

A geração reportada caiu para 8,97 t/s, mas não constitui A/B: timestamps
impressos para cada grupo de dispatch, trace de 387 gates por rank e quebra de
command buffers por camada no primeiro verifier alteram o caminho. Comparar
essa taxa ou `net_saved=-2092,174 ms` à medição não instrumentada seria
incorreto. A evidência válida é a atribuição interna entre os dois ranks e
entre kernels do mesmo run.

#### Custo real por N

As novas linhas `DSpark verify-by-len` confirmaram seis chamadas N=2 e três
N=3:

| N | Blocos | `verify` total | Média | `layer` total | `layer` média | `upload` | `read` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 6 | 1724,286 ms | 287,381 ms | 1714,376 ms | 285,729 ms | 9,859 ms | 0,788 ms |
| 3 | 3 | 1133,230 ms | 377,743 ms | 1126,357 ms | 375,452 ms | 6,842 ms | 0,377 ms |

N=3 custa 31,4% mais por bloco, mas custa 125,91 ms por linha contra
143,69 ms em N=2: amortização 12,4% melhor. Assim, o problema não é o
scheduler ter escolhido N=3; é o custo absoluto de cada batch target.

#### Wall time sincronizado versus GPU de cada rank

O primeiro verifier perfilado foi N=3. A soma das 43 camadas foi 381,484 ms no
líder e 360,599 ms no worker; cabeça 12,361 e 8,111 ms, respectivamente. A
camada 0 do líder foi um outlier de 29,766 ms por trace/primeira troca de
23,1 ms. Não se deve concluir pela proximidade dos wall times que as GPUs têm
o mesmo custo: cada camada contém um gate, então o rank rápido espera o lento.

Para evitar a distorção adicional do profile por camada, os oito verifiers
regulares restantes foram segmentados por grupos completos de 43 gates e seus
blocos de timestamp:

| N | Líder 760M — GPU | Worker 780M — GPU | Líder/worker |
|---:|---:|---:|---:|
| 2, média de 6 | 193,600 ms | 146,752 ms | 1,319× |
| 3, média de 2 | 240,220 ms | 182,740 ms | 1,315× |

O líder é inequivocamente o caminho crítico, mas **não custa 2,8× no verifier
inteiro**. O worker chega mais cedo aos gates e registra `exchange` entre
52,9 e 123,2 ms por verifier enquanto aguarda o líder; isso é o efeito da
assimetria, não tráfego RDMA lento.

#### Ranking de kernels no líder

Médias dos verifiers regulares:

| Família | N=2 | N=3 | Participação aproximada |
|---|---:|---:|---:|
| Q8 SMALLN | 63,570 ms | 70,530 ms | |
| Q8 grouped | 30,197 ms | 45,385 ms | **Q8 total 48,3%** |
| MoE pair/ROWLIST | 26,307 ms | 35,160 ms | |
| MoE `sum6` | 14,207 ms | 21,060 ms | **MoE total 20,9--23,4%** |
| F16 SMALLN + F16x16 | 22,803 ms | 27,510 ms | 11--12% |
| Atenção | 19,142 ms | 22,215 ms | ~10% |
| RMSNorm e restantes | ~18 ms | ~18 ms | ~8--9% |

`vk_matvec_q8_0_smalln` executa 302 vezes em N=2: sete projeções em cada uma
das 43 camadas e uma cabeça. `vk_matvec_q8_0_groups` executa uma vez por
camada. A família Q8 densa/replicada é, portanto, o próximo alvo de shader;
balancear experts não a reduz.

A razão de aproximadamente 2,8× observada no primeiro profile aparece no
`vk_moe_sum6_spv`: 20,95 ms no líder contra 7,50 ms no worker. Ela é explicada
pela composição do shard e do hardware. O líder possui 166 experts e o worker
90, aproximadamente 65/35 = 1,86× de domínio; a 760M possui 8 CUs e a 780M
12. Se a fase é compute-bound, `(65/35) × (12/8) = 2,79×`. DDR5-7200 no
líder pode aproximar kernels limitados por banda — Q8 denso ficou apenas
~1,2× mais lento —, mas não compensa CUs nem número de experts. Logo, 2,8×
nesse kernel é plausível e não aponta por si só para bug.

#### Gates/RDMA não são dominantes

Nos verifiers regulares N=2 do líder, `exchange` somou em média ~32,18 ms e a
rodada RDMA ~18,79 ms, ou ~0,437 ms por camada. Em N=3, foram ~32,25 e
~20,79 ms, ou ~0,484 ms por camada. `sync=0` e `ok=1` permaneceram em todos os
gates. `arrival` representa kernels pré-gate já incluídos nos timestamps e não
pode ser somado outra vez.

Em N=2, os kernels cobrem ~67,8% dos 285,729 ms de `verify_layer`, o exchange
do líder ~11,3% e sobra ~20,9% em submits/barreiras/host e overhead dos modos
diagnósticos. Em N=3, as parcelas são ~64,0%, ~8,6% e ~27,4%. A sobra maior de
N=3 merece otimização futura de dispatch/barreiras, mas esses percentuais não
devem ser projetados literalmente para a build sem logging.

#### Limite de memória e único rebalanceamento viável

Os mapeamentos observados foram 55,25 GiB no rank 0 a 65% e 33,71 GiB no
rank 1 a 35%. Por interpolação, há ~8,58 GiB replicados e ~71,80 GiB de experts
distribuíveis. Com o contexto/buffers observado de 1,03 GiB, o worker teria:

| Split | Modelo no worker | Total planejado |
|---:|---:|---:|
| 65/35 | 33,71 GiB | 34,74 GiB observado |
| 55/45 | 40,89 GiB | ~41,92 GiB |
| 54/46 | 41,61 GiB | ~42,64 GiB |
| 50/50 | 44,48 GiB | ~45,51 GiB |

Antes do teste real de memória, 54/46 era o A/B projetado e 55/45 o recuo caso
o limite Vulkan real fosse menor que a RAM nominal. 50/50 deixa folga
insuficiente para driver/SO/alocações e já falhou no fit gate anterior. Em
54/46, a razão
teórica MoE cai de 2,79× para 1,76×. Como MoE é somente 21--23% da GPU e o
líder continua mais lento no Q8 replicado, a projeção é modesta: economia de
~6,9 ms por N=2 e ~9,5 ms por N=3, aproximadamente 2,4--2,5% de
`verify_layer`.

#### Classificação final dos stubs e decisão

Os únicos avisos continuam sendo o cache de streaming, inativo sem
`--ssd-streaming`, e `matmul_f16_pair_compressor_store`. O segundo é chamado
no decode escalar; o batch verifier usa `ds4_gpu_matmul_f16_tensor` em outro
caminho. Portanto, implementar o stub não ataca o custo medido. Uma fusão F16
pair realmente batched pode ser estudada depois, mas toda a família F16 soma
apenas 11--12%.

Essa era a recomendação projetada antes do run 55/45. O resultado real abaixo
mostrou que a margem do worker é menor e substitui 54/46 por 55/45 apenas para
contexto curto. Para código, a prioridade continua Q8 grouped SMALLN e Q8
SMALLN; não RDMA, Markov nem os stubs.

### Validação do rebalanceamento 55/45 — contexto 1024

O líder `dspark-next.log` e o worker `worker55_45.log` foram executados com
140/116 experts e `-c 1024`. O líder mapeou 47,88 GiB do target e planejou
53,66 GiB incluindo suporte/workspaces; o worker mapeou 41,08 GiB e planejou
41,18 GiB. O worker registrou `MemAvailable 44 GiB, arena 41 GiB` e avisou que
essa arena apertada pode provocar reclaim constante do `kswapd`.

`DS4_DSPARK_VERIFY_PROFILE=0` não desligou o modo: `ds4.c` testa somente
`getenv(...) != NULL`, então o primeiro verifier voltou a ser quebrado por
camada nos dois ranks. O procedimento correto é deixar a variável ausente. Os
resultados abaixo excluem esse primeiro bloco; timestamps e gate trace ainda
tornam a taxa global apenas diagnóstica.

O run terminou limpo: 344 gates batch por rank, todos `ok=1`, `sync=0`, sem
erro, replay ou verifier indisponível. A sequência especulativa não foi igual à
de 65/35: 25 ciclos, 20 drafts, 18 aceitos, sete `full`, um `partial`, quatro
N=2 e quatro N=3. Logo, 9,01 t/s e os agregados `verify/net_saved` não são A/B.

#### GPU e equilíbrio dos ranks

| N | 65/35 líder | 65/35 worker | 55/45 líder | 55/45 worker | Razão líder/worker |
|---:|---:|---:|---:|---:|---:|
| 2 | 193,600 ms | 146,752 ms | 187,827 ms | 147,630 ms | 1,319× → 1,272× |
| 3 | 240,220 ms | 182,740 ms | 234,287 ms | 191,237 ms | 1,315× → 1,225× |

No líder, o GPU total caiu 2,98% em N=2 e 2,47% em N=3. A decomposição confirma
causalidade:

| Família do líder | 65/35 N=2 | 55/45 N=2 | Delta | 65/35 N=3 | 55/45 N=3 | Delta |
|---|---:|---:|---:|---:|---:|---:|
| Q8 | 93,767 ms | 94,280 ms | +0,55% | 115,915 ms | 116,023 ms | +0,09% |
| MoE | 40,513 ms | 35,765 ms | -11,72% | 56,220 ms | 48,107 ms | -14,43% |

No worker, MoE subiu 21,2% em N=2 e 32,0% em N=3 ao receber 26 experts
adicionais. Mesmo assim, ele permanece 18--21% abaixo do líder no GPU total.
A diferença absoluta entre ranks caiu ~14% em N=2 e ~25% em N=3.

O `exchange` do worker caiu de 78,70 para 71,98 ms em N=2 e de 120,05 para
92,43 ms em N=3. As rodadas RDMA continuaram da mesma ordem; todos os gates
passaram. Isso confirma que o rebalanceamento reduz espera pelo líder, enquanto
o fio não é gargalo.

#### Decisão de memória

O mapeamento real permite extrapolar ~0,72 GiB por ponto percentual adicional
no worker. 54/46 exigiria ~41,80 GiB de modelo e ~41,90 GiB totais mesmo em
`-c 1024`, contra apenas 44 GiB disponíveis antes do run. Ele não oferece
margem operacional aceitável e não deve ser tentado.

Em 55/45, restaurar `-c 32768` acrescentaria aproximadamente 0,93 GiB e levaria
o total a ~42,11 GiB. Assim, 55/45 fica classificado como teto para teste curto,
não configuração aprovada para contexto alto. A projeção anterior sugeria
56/44 (~41,39 GiB), mas o usuário confirmou que esse ponto também é
virtualmente impraticável com a configuração real do worker. A diferença para
55/45 é apenas ~0,74 GiB e não cria margem operacional robusta para
SO/driver/reclaim.

Conclusão corrigida: o experimento de split serviu para atribuir MoE, mas não é
a rota para rentabilizar o DSpark. 55/45 reduziu apenas ~2,5% do GPU do líder e
exige sacrificar o contexto de produção. Usar um split que comporte 32768 com
margem (65/35 permanece a referência medida) e concentrar o A/B seguinte no
código do verifier.

### Q8 grouped SMALLN implementado após o perfil

O maior alvo unitário imediatamente adaptável era o `out_a` Q8 group-blocked
do attention output: uma chamada por cada uma das 43 camadas e 30,197 ms por
verifier N=2 / 45,385 ms por N=3 no líder. O baseline lançava uma wave por
`(row, token, group)` e relia os mesmos 34 MiB de pesos para cada token.

Foi adicionado `vk_matvec_q8_0_groups_smalln.comp`, default para N=2--8. Cada
wave mantém 2 rows × até 8 tokens em registradores, carrega cada bloco Q8 uma
vez e compartilha as ativações entre as duas linhas. A ordem de `ib`, a soma
por lane e a árvore `subgroupAdd` permanecem iguais ao baseline. O rollback é
`DS4_VK_Q8_GROUPS_SMALLN=0`; ele não afeta o Q8 SMALLN comum nem o tile de
prefill N≥32.

Microbenchmark na Radeon 760M, geometria DSpark real
`n_groups=8`, `rank=1024`, `group_dim=4096`, pesos 34,0 MiB:

| N | Baseline | grouped SMALLN | Speedup | Redução |
|---:|---:|---:|---:|---:|
| 2 | 0,745 ms | 0,437 ms | 1,70× | 41,3% |
| 3 | 1,119 ms | 0,477 ms | 2,35× | 57,4% |
| 5 | 1,793 ms | 0,599 ms | 2,99× | 66,6% |
| 8 | 2,866 ms | 0,876 ms | 3,27× | 69,4% |

O baseline do microbench acompanha o cluster: `0,745×43 ≈ 32,0 ms` contra
30,197 ms observados em N=2 e `1,119×43 ≈ 48,1 ms` contra 45,385 ms em N=3.
Aplicando somente a razão medida, a projeção é:

- N=2: 30,197→~17,7 ms, economia ~12,5 ms por verifier e ~4,4% de
  `verify_layer`;
- N=3: 45,385→~19,3 ms, economia ~26,0 ms e ~6,9% de `verify_layer`;
- na sequência de seis N=2 + três N=3 do perfil: ~153 ms a menos.

Essa projeção não é resultado de cluster e não pode ser somada rigidamente ao
run não instrumentado. Como ordem de grandeza, reduziria o custo especulativo
em ~5,5% e moveria `net_saved` de -1913 ms para perto de -1760 ms: melhora
material, ainda insuficiente sozinha para break-even.

A suíte Vulkan passou **1920/1920**. O teste força N=3 pelo caminho novo,
repete com o rollback e exige `memcmp` idêntico tanto no tensor low quanto na
projeção final. Build local:
`ds4=68fd6ef8acbded71d4f89284302f952b7ab0294dc94324fb225ba4f5782c0907`.

#### Próximo alvo derivado do fork Strix Halo

Eliminar uma barreira entre `q_a` e `kv` é possível porque as projeções leem a
mesma entrada e escrevem saídas disjuntas, mas é ganho de submit: os pesos
continuam sendo lidos. A próxima hipótese de maior impacto é atenção de
contexto longo com K/V dequantizado/organizado uma vez por bloco de verifier e
reutilizado pelas N queries, equivalente conceitual à família
`flash-attn-dequant-once` descrita no fork. Antes de implementar, o profile deve
separar scan/dequant K, aplicação de P e V para confirmar tráfego repetido no
shader atual.

### Transferência do Q8 grouped e classificação das pausas percebidas

O A/B seguinte foi feito sem os três modos intrusivos. Os arquivos retidos são
`dspark-fixed_q8_groups_0.log`, com
`DS4_VK_Q8_GROUPS_SMALLN=0`, e `dspark-fixed_q8_groups_1.log`, com o default e
o marcador `Q8_0 groups SMALLN tiled`. Ambos usam 65/35, contexto 32768 e o
mesmo prompt:

| Variante | Prefill | Geração |
|---|---:|---:|
| Rollback | 10,15 t/s | 9,02 t/s |
| Grouped SMALLN | 10,14 t/s | **9,21 t/s** |

O ganho observado é 2,1% na geração, com prefill invariável. Isso é coerente
com a atuação exclusiva no verifier SMALLN. O usuário repetiu a medição e
relatou direção consistente e diferença perceptível, porém os nomes foram
sobrescritos e só um par permanece disponível. Os logs também não guardam o
resumo DSpark; não há como provar sequência idêntica de drafts. O resultado é
positivo, mas não recebe intervalo de confiança.

As pausas curtas percebidas durante a geração não aparecem como um segundo
gargalo nos traces. No `log/log_dspark/dspark-next.log`, o maior intervalo
entre linhas consecutivas de gate do líder foi 78 ms, sem intervalo próximo de
1 s, erro, replay ou fallback. A CLI imprime o token imediatamente antes do
eval normal, mas no ramo especulativo chama
`ds4_session_eval_speculative_argmax()` inteiro e só depois percorre/imprime o
bloco retornado. Target, proponente e verifier somam tipicamente ~0,4--0,6 s
antes de a saída chegar em rajada. Esse tempo já integra a taxa global; a
cadência é visível, não um custo oculto adicional. Como os logs de throughput
capturam apenas `stderr`, falta timestamp de `stdout` para medir a cauda. A
investigação fica em prioridade baixa, reabrindo apenas para pausas
reproduzíveis acima de 1 s.

### Atenção MLA: segunda leitura K/V eliminada

A inspeção do `vk_attn_prefill.comp` confirmou um caso mais estreito que o
`flash-attn-dequant-once` do fork, mas imediatamente explorável e sem mudança
de layout. Cada wave carrega uma linha latente MLA para o produto QK, aplica o
arredondamento f16 compatível e guarda 16 elementos por lane em `krow`. Como
essa mesma linha também é V, o baseline repetia exatamente a leitura e o
arredondamento durante o update online-softmax. O default agora reutiliza
`krow` no acúmulo de V.

Uma specialization constant de ID 0 preserva o caminho antigo: valor default
1 ativa o reuso e valor 0 força o reload. O host seleciona o rollback com
`DS4_VK_ATTN_DEQUANT_ONCE=0`. A pipeline default continua usando a
especialização embutida e já pertence ao prewarm de startup, evitando uma
compilação lazy no primeiro verifier. O marcador é:

```text
ds4: attention K/V dequant-once enabled (shared MLA row)
```

Microbenchmark na Radeon 760M com 64 heads, dimensão 512, 128 linhas raw e 64
linhas comprimidas:

| N | Reload | Reuso | Speedup | Redução |
|---:|---:|---:|---:|---:|
| 2 | 0,506 ms | 0,310 ms | 1,63× | 38,8% |
| 3 | 0,667 ms | 0,408 ms | 1,63× | 38,8% |

No perfil anterior, toda a família de atenção custava 19,142 ms por verifier
N=2 e 22,215 ms por N=3 no líder. Transferir a razão sintética projetaria
~7,4/~8,6 ms poupados por bloco, aproximadamente 2,3--2,6% de
`verify_layer`, e ~70 ms na sequência medida de seis N=2 + três N=3. É uma
projeção; o A/B no par deve manter Q8 grouped ligado e comparar apenas
`DS4_VK_ATTN_DEQUANT_ONCE`.

A suíte Vulkan final passou **2039/2039**. Todos os casos do harness de atenção
agora executam default e rollback e exigem `memcmp`; foram adicionadas
geometrias DSpark N=2/N=3 com ring raw 128, cache comprimido f32 64 e oito
heads de dimensão 512. O ganho não compartilha uma linha entre queries: ele
elimina a duplicação K-versus-V dentro de cada query. Reuso transversal entre
N queries exigiria outro desenho de workgroup/LDS e permanece hipótese futura.
Build candidata:
`ds4=ca8623a04c887f5eb3964650106e89169fb653dd1981d9b83773057c68fff42a`.

### Viabilidade de dGPU PCIe como executor auxiliar

A proposta de combinar DSpark e experts quentes numa dGPU é tecnicamente
coerente, desde que os pesos fiquem residentes na VRAM. O suporte ocupa 5,58
GiB, os workspaces atuais ~0,40 GiB e o drafter também usa a embedding do
modelo base. Por isso 8 GB deixa margem insuficiente; 12 GB é piso de prova e
16 GB+ permite um cache de experts mais útil.

O teto de ganho é material, mas não resolve sozinho. No A/B controlado,
`propose=1092,953 ms` e `net_saved=-1913,465 ms`: eliminar hipoteticamente todo
o proponente ainda deixaria ~-820 ms. O MoE do líder somou aproximadamente
`6×40,513 + 3×56,220 = 411,7 ms` na mesma carga. Uma dGPU real recuperaria
somente uma fração desses 1505 ms e pagaria handoff/sincronização; Q8 e atenção
continuam necessários.

O balanço PCIe é favorável para compute remoto esparso. A fronteira do DSpark
é a captura de três hidden states do target por token e um retorno de poucos
tokens/confiança. A fronteira MoE é uma ativação 4096-wide e uma parcial
4096-wide por camada/token. Isso são dezenas de KiB, enquanto os pesos de cada
expert permanecem locais. A latência de 43 handoffs sequenciais por verifier é
mais preocupante que throughput do link. Um cache deve substituir primeiro
experts quentes pertencentes ao líder, sem transformar o protocolo distribuído
em world=3 e mantendo uma ordem fixa de acumulação.

Na implementação atual isso não é configurável:

- `ds4_vk_pick_physical_device()` pontua a integrada primeiro e cria apenas um
  `VkDevice` global;
- `ds4_gpu_set_current_device()` e a variante fenced retornam sucesso sem
  trocar device;
- os contratos genéricos
  `ds4_gpu_device_cache_tensors()`/`_support_tensors()` existem, assim como
  `DS4_DSPARK_EXEC_TIER`, mas são stubs no backend Vulkan;
- o allocator escolhe `HOST_VISIBLE|HOST_COHERENT`, preferindo
  `DEVICE_LOCAL` quando ambos coexistem na UMA. Para dGPU é necessário um heap
  puramente `DEVICE_LOCAL`, staging e cópia inicial; manter a arena atual faria
  o dispositivo consumir pesos de memória host pela PCIe;
- o TP-EP de rede foi construído para dois ranks.

Assim, a primeira fase recomendada é um executor local apenas para o DSpark,
com contexto Vulkan/VRAM próprio e handoff explícito das capturas. Isso mede o
ganho máximo do proponente sem tocar nos 43 gates. A segunda fase depende de
um histograma `(layer, expert)` para calcular hit rate por GiB e só então
adiciona o cache MoE. O root tree observado já contém a ConnectX-4 Lx em
`01:00.x` e o NVMe em `02:00.0`; a placa-mãe/bifurcação deve ser verificada
antes de comprar hardware para não degradar o RDMA.

### Fechamento do A/B de atenção e implicação econômica

O candidato com K/V dequant-once foi executado no par e permaneceu em
**9,2 t/s**. O microbench de -38,8% continua válido e a paridade bit-exata
autoriza manter o caminho default, mas não há ganho E2E atribuível. O resultado
é compatível com o teto de ~70 ms projetado sobre uma família que valia ~10%
do GPU time do verifier.

A conclusão mais importante é independente desse A/B. No run controlado,
`propose + spec_total = 1092,953 + 2798,180 = 3891,133 ms`, contra
`saved=1977,667 ms`: custo/benefício 1,968x e déficit de 1913,466 ms. Cada
draft aceito economizou ~104,09 ms. Seriam necessários ~4,15 aceites por cada
um dos nove blocos para empatar mantendo os custos; houve 2,11. Mesmo aceitação
perfeita dos 21 drafts propostos daria ~2186 ms, abaixo do custo de
verifier/snapshot antes do proposer. Portanto o gargalo não é baixa aceitação,
mas a economia negativa da verificação SMALLN N=2/N=3 neste target TP.

### Classificação do MTP legado

O arquivo local `DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf` foi inspecionado:
3,55 GiB, uma stage, 32 tensores e 6,61 B parâmetros lógicos; o suporte DSpark
atual tem 5,58 GiB, três stages, 81 tensores e 19,85 B parâmetros lógicos. O
MTP reduz footprint, mas é autoregressivo e repete o forward de suporte para
drafts adicionais.

Ele não pode ser comparado no cluster atual sem implementação: o carregamento
em `ds4.c` fecha explicitamente o suporte MTP legado quando `opt->tp.role !=
DS4_TP_NONE`, e `ds4_session_eval_speculative_argmax()` retorna ao decode
normal porque o verifier MTP não é TP-mirrored. Mesmo um MTP de custo zero
herdaria o verifier N=2 de ~287 ms, superior ao trabalho target poupado por
dois drafts. Decisão: verifier primeiro; MTP somente como A/B futuro depois de
N=2 cair para ~150--180 ms, ou em configuração single-GPU/dGPU.

O roadmap completo está em
`docs/studies/STUDY-2026-08-20-dspark-roadmap-break-even.md`.
