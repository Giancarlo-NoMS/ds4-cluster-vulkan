# Referência de desenvolvimento: scaling Qwen com EP em dois nós de 25 GbE

Data: 15/09/2026. Escopo: Qwen3.8-Flash-Next-UD-Q2_K_XL, backend Vulkan, primário 8700G/96 GB e secundário 8700G/48 GB. O upgrade do secundário não é premissa. Autoridade: pedido do usuário para acelerar **prefill e geração da mesma requisição** com os dois nós; meta corrigida nesta sessão para **1,2×–1,5× sobre single-node**, com margem de desenvolvimento.

**Este documento substitui a direção de implementação dos handoffs TP anteriores e os critérios históricos de +10% ou mínimo obrigatório de 1,5×.** Preserva os artefatos e a história, mas corrige suas conclusões. Não declara que a meta já foi alcançada.

## 1. Decisão de engenharia

**Seguir com EP nos experts roteados como linha principal de scaling. Manter TP-expert congelado.** Aproveitar os kernels e a infraestrutura que já produziram ganho, eliminar custos expostos de sincronização e avaliar divisão de blocos densos completos em cima do EP, mediante orçamento medido. Não transformar a escolha do modo dos experts em obrigação de replicar para sempre GDN/QSA/HC.

O produto desejado é um par mais rápido que o melhor single-node comparável, em prefill e geração. Não é obrigatório chamá-lo de “TP puro”. O resultado pode ser **EP nos experts + TP seletivo no denso**, sem packs TP-expert e sem mudar o modelo ou sua quantização para fabricar ganho.

O experimento TP-expert foi justificável para testar balanceamento e distribuição do cálculo. Os resultados atuais não justificam continuar investindo nele antes das oportunidades do EP. Contudo, a explicação posterior “TP-expert serve apenas para falta de memória” está incorreta neste caso: EP já divide os pesos dos experts, e a arena de pesos TP-expert atual é até um pouco maior (§5).

**Problema crítico encontrado nesta revisão:** a flag experimental `DS4_QWEN_TP_GDN_SPLIT=1` pode fazer o prefill calcular `ssm_out` inteiro em ambos os ranks e somar as duas cópias. O diagnóstico CPU e os logs históricos confirmam o contrato incorreto (§4.1). Portanto, o P3 não sustenta uma conclusão de correção ponta a ponta nem a afirmação de que o custo de rede inviabiliza dividir o denso. O EP de referência usa a flag desligada.

## 2. Vocabulário que deve aparecer nos próximos relatórios

| Termo | Significado nesta implementação | O que não implica |
|---|---|---|
| Par Qwen / infraestrutura TP-EP | Dois ranks, transporte, service thread, gates e reduções | Não identifica como os experts são particionados |
| EP nos experts | Cada rank guarda e calcula experts completos de seu conjunto; em 50/50 são 256 dos 512 IDs globais por rank | Não obriga o denso a ser replicado |
| TP-expert | Cada rank calcula metade da dimensão intermediária de cada expert selecionado; usa packs compactos | Não representa TP de todo o modelo e não é necessariamente mais econômico que EP |
| Denso replicado | Cada rank executa o bloco inteiro com o mesmo estado de entrada | Essa duplicação não acelera o bloco |
| TP de bloco denso | Dividir projeções/heads/estado compatíveis, reconstruindo o resultado antes do consumidor que precisa dele | Não exige trocar EP por TP-expert |
| Shared split | Particionar o expert compartilhado e somar seu parcial junto ao MoE roteado | É independente do particionamento dos experts roteados |
| Scaling por requisição | Reduzir o tempo de prefill e o tempo por token de uma requisição | Não equivale a throughput agregado de duas requisições independentes |

No EP 50/50, usar IDs de código **[0,256)** e **[256,512)**, não misturar contagem humana 1–512 com offsets. A seleção global continua top-10: cada rank calcula somente os IDs que possui, preservando os pesos de rota. Esta implementação mantém a entrada replicada e troca parciais de saída; não presumir o mesmo all-to-all de tokens de outros frameworks MoE.

A separação entre paralelismo de experts, tensorial e de outros blocos é conceitualmente normal; a documentação do [Megatron Core](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html) distingue essas estratégias. Seus resultados de treinamento em GPUs NVIDIA não predizem o desempenho deste Qwen quantizado nas APUs. Todas as decisões de desempenho abaixo usam evidência local ou hipóteses explicitamente rotuladas.

## 3. O que os resultados realmente demonstram

### 3.1 Medidas reconstruídas dos logs

Recalculei as medianas dos arquivos `*-leader.log`, em vez de misturar médias, extremos e controles antigos. [Script](artifacts/qwen-scaling-20260915/summarize_evidence.py) e [resultado com hashes dos arquivos](artifacts/qwen-scaling-20260915/evidence-summary.json).

| Campanha | Configuração | Prefill t/s | Geração t/s | Amostragem / ressalva |
|---|---|---:|---:|---|
| v19 | Single | 52,42 | 15,11 | Uma referência antiga; política de memória anterior |
| v33 | EP | **44,85** | **14,47** | Mediana de 5; QSA anterior à promoção batched |
| v33 | TP-expert rows4 | **37,47** | **14,78** | Mediana de 5; terminou em EOG com 27 tokens |
| v41 | EP, QSA batched | **58,30** | **14,46** | Mediana de 5; 32 tokens gerados |
| v41 | TP-expert, QSA batched | **51,30** | **14,48** | Mediana de 5; EOG com 29 tokens |
| v43 | EP após P3, GDN split desligado | **58,58** | **14,63** | Uma rodada local preservada |
| Pós-P3 | Single | **52,65** | **14,91** | Valor do handoff; log bruto correspondente não localizado nesta revisão |

Fontes: [v33](../handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/v33-matrix-summary.txt), [v41](../handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/v41-matrix-summary.txt), [v43 EP](../handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/v43-ep-post-p3-r1-leader.log), [single pós-P3 reportado](../handoffs/HANDOFF-2026-09-15-qwen-tp-p3-gdn24.md), [v19 single](../handoffs/artifacts/qwen-tp-integral-p0/v19-single-r1.log).

Conclusões proporcionais à evidência:

- O EP é claramente superior ao TP-expert no prefill observado: v41 TP/EP = **0,880×**, cerca de 12% abaixo.
- No decode v41 as medianas diferem apenas **0,14%**. Isso não estabelece vencedor; as trajetórias e o número de tokens também diferem. As afirmações “TP supera EP no decode” ou “EP é melhor em tudo” excedem essa evidência.
- Contra o single pós-P3 informado, o EP v43 está em **1,113× no prefill** e **0,981× na geração**. O “+11,7%” do handoff não é a razão de 58,58/52,65; ela é **+11,26%**. A conclusão qualitativa de ganho de prefill permanece.
- A matriz v41 intercala EP/TP, **não single/EP**. Falta uma matriz atualizada com single contemporâneo para qualificar scaling e sua variação.
- `N=32` foi limite solicitado, não garantia de 32 tokens em todas as variantes. v33 TP gerou 27 e v41 TP gerou 29. Tempo total de processo inclui carregamento e não deve substituir a comparação das fases.
- Não há medida qualificada de p95 de latência por token nesta matriz. O p95 de cinco valores de throughput não responde à mesma pergunta.

### 3.2 O ganho aproveitável e os falsos pontos de partida

A requalificação do **QSA batched no par** foi a mudança decisiva recente: EP passou de aproximadamente 44,9 para 58,3 t/s, eliminando uma restrição do escalonamento anterior. Isso beneficia o EP sem TP-expert. Preservar esse trabalho e ampliar a validação de caudas/contextos; o ganho em um prompt não prova cobertura universal.

O TP-expert inicial de 17,08/10,68 t/s sofria de kernel down kslice ineficiente. O rows4 corrigiu grande parte dessa perda; o router toktile e QSA batched melhoraram mais. Portanto, o resultado inicial não provou que TP-expert fosse intrinsecamente inviável. Já o resultado mais recente, com as melhorias, basta para **priorizar EP agora**.

As correções da auditoria anterior — Q8_0 intermediário, router device, substituição dos pesos na arena, harness/parser e kernels strided — foram implementadas segundo handoff e fontes. Não repetir a antiga proposta F32 como se ainda fosse a cadeia corrente. Também não concluir que todas as pendências de transporte/origem foram fechadas: o próprio [handoff da revisão](../handoffs/HANDOFF-2026-09-14-qwen-tp-integral-revisao-p0p2.md) mantém readiness/origem cross-rank pendentes.

## 4. Correções obrigatórias na interpretação dos handoffs

### 4.1 Crítico: GDN split duplica a projeção no prefill

Fluxo no snapshot de `ds4.c` auditado:

1. `qwen_vulkan_gdn_value_heads_for_rank`, linha 60523, só retorna 24 heads para `n_tokens<=1`, sessão ativa e modo expert TP. Para M=64 retorna **48 heads, offset 0**, em ambos os ranks.
2. `qwen_vulkan_tp_gdn_split_enabled`, linha 65499, habilita o caminho de **prefill** para M≥2 com a flag ligada e transporte/scratch válidos. **Não exige expert TP.**
3. `qwen_vulkan_gdn_recurrence_batch`, linhas 61123–61139, chama o kslice e depois o exchange quando esse predicado é verdadeiro.
4. O kslice usa os heads retornados no passo 1: `k_off=0`, `k_cnt=6144`. Cada rank contrai **a linha inteira**, não sua metade.
5. `qwen_vulkan_gdn_ssm_out_tp_exchange`, linhas 65622–65685, soma `partial_out + peer` sem escala compensatória. Assim, para a mesma entrada, reconstrói **2× o resultado**, em vez do resultado completo.

O [probe CPU](artifacts/qwen-scaling-20260915/reproduce_gdn_contract.py) extrai as três helpers atuais do fonte e captura o contrato de dispatch com stubs. Confirma M=64, flag=1, K=[0,6144) nos dois ranks, tanto em EP quanto TP. Para W=x=1, a soma sintética produz 12288, referência 6144. [Log completo](artifacts/qwen-scaling-20260915/gdn-contract-probe.log). Não executa shader, modelo ou rede: demonstra a seleção de janelas; a soma efetiva foi conferida por leitura do exchange.

Há corroboração direta nos logs da execução histórica: [líder v42c, linha 232](../handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/v42c-gdn-split-1-r1-leader.log) e [worker, linha 229](../handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/v42c-gdn-split-1-r1-worker.log) imprimem ambos `48/48 value heads` e `window 0..6144 of 6144, per-chunk reduction`.

**Impacto:**

- A queda de prefill split=1 tem uma diferença concreta de código: projeção completa via kslice **mais uma redução**, contra projeção normal sem redução em split=0. Não são ramos idênticos ponta a ponta. O custo exato ainda requer perfil; não é correto descartá-la como simples artefato de sessão.
- O decode split=1 parte de um estado/prefixo produzido por prefill incorreto. O ganho de ~2% não isola o desempenho de um GDN correto.
- Determinismo de stdout e ausência de faults não provam correção matemática. Esta falha pode ser perfeitamente determinística.
- A afirmação de que `GDN_SPLIT` é inerte em EP está errada **no prefill**. Com flag=0, não há evidência deste defeito no EP de referência.

**Encaminhamento:** manter a flag explicitamente em 0 no caminho de scaling; antes de reutilizar qualquer split GDN, separar a decisão de ownership da recorrência da decisão de K-window/collective. Se prefill fica replicado, deve executar a projeção completa **sem somar duas cópias**. Se mantiver o split da projeção no prefill, usar metades disjuntas de K e soma única. Testar matriz EP/TP × M=1/64/caudas × flag 0/1 com reconstrução por camada e transição prefill→decode. Não dividir por dois como remendo genérico: em decode os parciais verdadeiros já somam corretamente.

### 4.2 P3 não entregou a divisão completa estimada de GDN

O prompt de retomada pedia QKV, controles, recorrência e ssm_out, estimando poupar ~10 ms de ~21 ms. No código atual:

- QKV e Z/alpha/beta continuam com projeções completas, `ds4.c:60181–60208`.
- A recorrência decode reduz os value heads; a compatibilidade 24/16 levou a três despachos de oito heads por rank.
- A projeção ssm_out usa meia janela em decode e adiciona a redução.
- No prefill os heads ficam completos, com o defeito descrito acima.

Logo, “o GDN dividido não acelerou, portanto o gargalo não é o GDN” não decorre do experimento. O bloco completo não foi dividido. A redução de ~3,1 ms no ssm_out e ~1,4 ms na recorrência são estimativas/relatos a requalificar; não autorização para descartar os ~11,5 ms de QKV+controle que continuaram replicados.

### 4.3 Não agrupar reduções de camadas dependentes

O handoff P3 recomenda “gate agrupado de 2–4 camadas”, “coletivo único por token” e fusão com o MoE. Isso **não é uma otimização válida por simples adiamento das somas** neste grafo. A próxima normalização, o router e o bloco seguinte dependem do resultado completo anterior (§6).

É possível reduzir overhead de submissões, comunicar fragmentos de uma mesma saída, sobrepor trabalho independente ou estudar um novo particionamento do grafo. Nenhuma dessas opções permite alimentar RMSNorm/SwiGLU/router/recorrência com um parcial como se fosse o total. Retirar o experimento de “somar só a cada N camadas” da fila atual.

### 4.4 O custo de exchange não distingue por si só EP de TP-expert

Com splits densos desligados, **ambos usam uma redução FFN por camada**, com parcial [M,2560]. O TP-expert chama a mesma `qwen_vulkan_moe_tp_exchange_batch`, `ds4.c:58052`; EP também a usa. O P3 acrescenta gates **densos**, uma decisão separada.

Portanto, “TP-expert é mais lento porque comunica por camada, EP não” é falso. O EP também comunica. As diferenças a medir são eficiência dos kernels nas formas locais, número de slots visitados, balanceamento, redução local, escalonamento e espera do peer. Os dois ranks TP visitam todos os dez experts com metade do miolo; EP visita em média cinco completos, com variação por token/camada.

### 4.5 Perfis não sustentam ainda um teto causal de rede

O relatório P3 diz que o perfil v42prof faltou por não exportar `DS4_QWEN_PROFILE=1`. Os arquivos preservados não contêm o relatório de estágios. Não usar valores dessa tentativa como atribuição medida de tempo à rede.

Nos perfis anteriores há escopos aninhados: `batch_gdn_m1_control` inclui `control_gate`, HC inclui seus down/up e `batch_moe_tp_expert` envolve a cadeia e sua fronteira. **Não somar pais e filhos nem interpretar `%sum` como fração exclusiva do token.** Um intervalo de timestamp que atravessa submissões/esperas pode incluir ociosidade. `arrival_wait` inclui espera pelo produtor local; não equivale ao tempo de transmissão.

O código já tem merge assíncrono e timeline: `ds4_vulkan.c:2016`, `ds4_gpu_tp_big_gate_wait`, apenas retorna 1; a dependência real vai no submit seguinte. “Remover o wait dessa função” não elimina a espera da GPU. Aproveitar a instrumentação T0–T19 e medir tempo exposto, sem inventar novamente um transporte assíncrono já existente.

### 4.6 A configuração “efetiva” ainda é incompleta

`ds4.c:78801` só imprime `Qwen TP effective:` quando TP-expert está ativo. **EP não ganha essa linha.** No TP, `dense_mode=replicated` é literal e não revela o GDN experimental por fase. O manifesto v41 EP registra `requested_tp_qsa_allow=0`, embora o caminho batched esteja ativo, porque mistura defaults do wrapper com os do engine.

Exigir um registro resolvido para **single e ambos os ranks EP**: expert ownership, shared/vocab, GDN/QSA por fase, chunk real e caudas, fast_rows/ring/bytes, transporte realmente usado, política de memória, kernel selecionado e sampling. Um campo solicitado não substitui esse registro.

### 4.7 Handoffs de retomada contraditórios

O prompt `PROMPT-2026-09-15-retomada-qwen-tp-p3-gdn.md` ainda manda implementar P3 e depois P4/P5, partindo de `8f0756bb`; o handoff posterior congela a linha em `b53ada3a`. O session state de 14/09 também conserva snapshots antigos. A ordem antiga de leitura pode recolocar o agente em trabalho abandonado.

Ler **esta referência primeiro**. Os documentos antigos passam a servir de histórico técnico. “Correções R01–R12 aplicadas” também não significa que todas as pendências foram resolvidas: a própria tabela de correções não fecha R09 e registra readiness pendente.

## 5. Hardware, memória e comunicação

### 5.1 EP já resolve a distribuição dos pesos neste hardware

Dados dos logs v41:

| Modo | Pesos na arena por rank, aproximadamente | Interpretação |
|---|---:|---|
| Single | 46,62 GiB | Conjunto de tensores selecionados para execução, não tamanho bruto do GGUF |
| EP 50/50 | 25,16 GiB | Experts completos locais + denso/shared/outros replicados |
| TP-expert | 3,70 + 22,16 = **25,86 GiB** | Arena comum sem experts + pack importado |

O modelo multipart em disco tem ~73,45 GiB; não confundir bytes de arquivo com pesos efetivamente selecionados. O pack de 22,16 GiB **não é a memória total do rank**. O down TP inclui 12 B de padding por linha; 48×512×2560×12 corresponde a **0,703125 GiB por rank**, coerente com a diferença aproximada de arena. Não há vantagem de capacidade demonstrada para esse TP-expert sobre EP 50/50.

Fontes: [EP worker, admissão e arena](../handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/v41-matrix-ep-1-worker.log), [TP leader, arena comum e pack importado](../handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/v41-matrix-tp-1-leader.log), [single instrumentado](../handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/v34-single-profile.log).

Os 48 GB permitem o EP medido: o log do worker registra `planned=35.97 GiB`, margem de 4 GiB e `MemAvailable=44.47 GiB` antes da execução. É estimativa de admissão, não medição de pico nem licença para aumentar contexto indefinidamente. Manter orçamento de pesos, scratch, estado/cache, transporte, cache de kernels e margem do sistema, sem contar a mesma reserva duas vezes.

As duas APUs têm o mesmo modelo; **96/48 GB não impõe trabalho 2:1**. Começar 50/50 e só alterar ownership com medidas de duração/rotas por rank. Mais capacidade de RAM não implica o dobro de banda ou compute. Frequências de memória, clocks, temperatura e pressão de sistema devem acompanhar o benchmark; o upgrade futuro pode ajudar capacidade, sem promessa automática de scaling.

O flake de RAM resolvido por VDD permanece encerrado. O incidente de carveout/driver de v20 é outro assunto: preservar a configuração de memória já qualificada e comparar single/par com política equivalente. `DS4_VK_MEM_NO_DEVICE_LOCAL=1` é configuração explícita dos scripts de campanha, não presumir promoção universal no código. Não remover o override apenas para recuperar um número antigo.

### 5.2 25 GbE não significa 25 GB/s, nem duas placas significam 50 Gb/s

Tratar a conexão medida entre os dois nós como **um enlace de 25 Gb/s por direção**, salvo evidência de múltiplos caminhos efetivamente usados. Uma placa em cada ponta não soma as velocidades. Pico bruto de 25 Gb/s = 3,125 GB/s; overheads reduzem a taxa útil. Não presumir GPU-direct: o código usa buffers visíveis ao host, cópias/staging e service thread.

Para o parcial FP32 de largura 2560:

| M | Payload por rank/gate | Situação |
|---|---:|---|
| 1 | 10.240 B | Decode: latência tende a importar mais que bytes |
| 64 | 655.360 B = 640 KiB | Configuração da campanha |
| 96 | 983.040 B = 960 KiB | Cabe nominalmente em 1 MiB incluindo um header pequeno; validar contrato real |
| 128 | 1.310.720 B = 1,25 MiB | Excede o fast-message de 1 MiB |

Com 48 gates FFN/token, a serialização **ideal só do payload por direção** é ~0,157 ms/token em 25 Gb/s. Somando 36 gates GDN e 12 QSA, ~0,315 ms/token. Isso não estima a latência real: faltam chegada dos ranks, cópias, filas, headers, CQ, timelines, merge e submissões. A rede pode ser um gargalo de **latência exposta**, sem estar saturada por bytes.

Os helpers de contagem de fragmentos não implementam por si só fragmentação wire. Não liberar chunk128 apenas aumentando `FAST_MAX_ROWS`. Para M96, checar tamanho com `sizeof(header)`, ring/slab, ambos os peers e caudas, antes do A/B.

## 6. Dependências que o plano deve respeitar

Fluxo simplificado, preservando a dependência entre os blocos:

```mermaid
flowchart TD
    A[Estado residual replicado] --> B[HC e normalização para atenção]
    B --> C[GDN ou QSA]
    C --> D[Reconstruir saída densa se particionada]
    D --> E[HC combine de atenção]
    E --> F[HC e normalização para FFN]
    F --> G[Router e experts EP locais]
    F --> H[Shared expert]
    G --> I[Reconstruir saída FFN]
    H --> I
    I --> J[HC combine FFN]
    J --> K[Próxima camada]
```

O diagrama mostra dependências matemáticas; a posição física do shared depende do schedule. No modo shared split, ele é somado ao parcial **antes** da redução FFN. No modo replicado atual, é adicionado após ela. Seu input é o mesmo do MoE, portanto há trabalho independente candidato a overlap.

**Fusão permitida:** routed parcial + shared parcial, pois ambos dependem da mesma entrada FFN e seus resultados são somados antes do consumidor.

**Fusão não permitida por simples adiamento:** resultado GDN/QSA + FFN da mesma camada. O router e os experts dependem do HC/normalização que consome a saída densa **já reconstruída**. O mesmo vale para somar FFNs apenas a cada N camadas. Em geral `F(a+b) != F(a)+F(b)` para normalização, gating e seleção de experts.

O [desenho original do Megatron](https://research.nvidia.com/labs/adlr/MegatronLM/) explora a continuidade entre projeções de entrada e saída para evitar comunicação no meio do MLP e dentro da atenção por heads; ainda reconstrói as saídas nos pontos necessários. A aplicação aqui exige respeitar também as dependências HC e GDN específicas do código.

## 7. Orçamento para 1,2×–1,5×

Usando provisoriamente o single pós-P3 informado (52,65/14,91) e EP v43 (58,58/14,63):

| Objetivo | Prefill t/s | Geração t/s | Latência de geração | Economia necessária contra EP v43 |
|---|---:|---:|---:|---:|
| Superar single nas duas fases | >52,65 | >14,91 | <67,07 ms/token | >1,28 ms/token no decode |
| Alvo inicial **1,2×** | **63,18** | **17,892** | **55,89 ms/token** | **12,46 ms/token**; +7,85% prefill |
| Alvo ambicioso **1,5×** | **78,975** | **22,365** | **44,71 ms/token** | **23,64 ms/token**; +34,82% prefill |

São metas recalculáveis, não previsões nem números fixos de aceite. Recalcular os quocientes com o melhor single contemporâneo após cada mudança comum. Melhorar um kernel nos dois modos é útil, mas não autoriza comparar o novo par com um single deliberadamente antigo.

Modelo de custo para uma região paralelizável:

`T_par = C_replicado + max(C_rank0, C_rank1) + G_exposto + outros custos`.

Sob divisão ideal por dois de uma fração f do single, `T_par/T_single = 1 - f/2 + overhead/T_single`. Mesmo com overhead zero, 1,2× exige f≥1/3; 1,5× exige f≥2/3. Isso explica por que apenas otimizar uma pequena projeção ou só cortar comunicação pode não bastar. Não somar ganhos de ilhas como se todos aparecessem integralmente no tempo final.

### 7.1 O denso ainda merece atenção

Medianas históricas de sete tokens instrumentados por arquivo, recalculadas no [sumário](artifacts/qwen-scaling-20260915/evidence-summary.json):

| Região | Single v34, ms | EP v28, ms | Leitura limitada |
|---|---:|---:|---|
| GDN QKV | 7,425 | 7,346 | Continua inteiro |
| GDN controle | 4,075 | 4,049 | Inclui Z/gate; não somar control_gate de novo |
| GDN recorrência | 2,820 | 2,802 | Estado ainda replicado no EP |
| GDN ssm_out | 6,159 | 6,102 | Projeção inteira no controle |
| HC atenção + HC FFN | 7,858 | 7,894 | Dois escopos; não somar down/up filhos |
| Experts roteados gate+up+down | 16,983 | 10,665 | Economia real, menor que metade perfeita |
| Shared total | 2,793 | 2,938 | Candidato a redução sem gate adicional |
| Logits | 3,536 | 3,522 | Candidato de custo pequeno por token |

Esses arquivos têm builds/instrumentação anteriores à v41 e não são uma matriz causal atual; servem para ordenar hipóteses. GDN soma ~20,5 ms, **cerca de um terço sozinho** dos ~63,2 ms do resumo GPU single. Somando HC e QSA, o denso é bem mais que um terço. A descrição “GDN/QSA/HC juntos = ~1/3” subestima a fração replicada.

Para um GDN completo com Q/K replicados, não assumir economia de metade dos 21 ms: Q/K têm 4096 das 10240 saídas QKV; dividir somente V reduz cerca de 30% do trabalho dessa projeção. Em um cenário ideal baseado nesses estágios, poupar QKV ~2,2 ms, Z ~2 ms, recorrência ~1,4 ms e ssm_out ~3,1 ms daria **~8,7 ms antes de comunicação e perdas de eficiência**. É hipótese de orçamento a medir, não promessa. Ajuda a mostrar por que alcançar 1,2× no decode provavelmente exigirá uma combinação de melhorias.

## 8. Plano detalhado de continuidade

### E0 — Fixar a referência e impedir conclusões com matemática errada

**Entregas antes de novos splits:**

1. Manter `EXPERT_MODE=ep`, `GDN_SPLIT=0`, `ATTN_SPLIT=0`, `SHARED_SPLIT=0`, `VOCAB_SPLIT=0` na referência. Preservar QSA batched, fast64/ring4 e política GTT-only da campanha. Usar a mesma configuração nos dois ranks. O baseline é intencionalmente explícito, não dependente de defaults de scripts antigos.
2. Corrigir a falha de contrato GDN ou colocar rejeição explícita das combinações inválidas antes de permitir seu uso. Isso é correção de segurança do caminho experimental, não retomada da otimização TP-expert.
3. Completar o manifesto efetivo do EP/single (§4.6). Rotular separadamente identidade dos artefatos, configuração solicitada, resolvida e caminhos observados.
4. Preservar um snapshot do baseline e seus hashes. Não sobrescrever resultados antigos com scripts de mesmo label; HEAD sozinho não identifica este worktree.
5. Matriz single/EP de pelo menos cinco pares intercalados, equilibrando a ordem entre rodadas, com binário e política de memória iguais. Guardar warmup separadamente. Comparar também cada modo na melhor configuração válida quando o tuning de chunk divergir; distinguir A/B causal de desempenho do produto.

**Saída:** tabela por workload com speedups de prefill/decode, dispersão, p95 de tempo por token, TTFT, tokens realmente processados/gerados, memória e status numérico. Nenhum objetivo é declarado cumprido só pelo story2k.

### E1 — Perfil causal do EP atual, com custo exposto por rank

Usar `DS4_QWEN_PROFILE=1` + `DS4_QWEN_GPU_PROFILE=1` em uma campanha curta separada dos benchmarks de aceite; verificar que os relatórios foram emitidos. Reutilizar T0–T19/contadores existentes e melhorar somente lacunas de observabilidade.

Medir por token/chunk/camada e rank:

- Tempo de kernels locais por região, com escopos sem dupla contagem.
- Experts selecionados locais, distribuição 0–10, linhas por expert no prefill, tempo máximo entre ranks; distinguir desequilíbrio de trabalho e espera de rede.
- Submit do produtor, chegada da GPU, service thread, cópia para staging, envio/recepção, espera do peer, sinalização, merge e início efetivo do consumidor.
- Gates FFN/densos, bytes úteis, fast/bulk/TCP, retries e mudanças de caminho; clocks/temperaturas e pressão de memória.

Tempos absolutos de hosts diferentes não podem ser subtraídos sem sincronização/calibração. Usar intervalos locais e IDs de sessão/layer/seq para correlação. Rodada sem rede que zera o peer é **diagnóstico inválido para inferência**; só usar como controle de infraestrutura com entradas fixas e nunca como score de modelo correto.

**Critério de saída:** explicar o tempo do EP com orçamento de compute, desequilíbrio e overhead exposto. Se a rede exposta for somente ~2 ms/token, zerá-la não cobre os ~12,5 ms necessários a 1,2×; não continuar perseguindo 12 ms numa rubrica de 2 ms.

### E2 — Ganhos com a redução FFN existente

**E2a. Shared split já implementado.** Requalificar `DS4_QWEN_TP_SHARED_SPLIT=1` em **EP**, primeiro na cadeia de camada completa e depois em prefill/decode. Confirmar que routed+shared entram uma vez no mesmo parcial e que não há double-count depois do gate. Usar os kernels atuais, quantização e escala equivalentes. A ilha antiga não encerra a questão de qualidade: houve EOG precoce numa trajetória; classificar com logits/estado, não “é só greedy”.

Alternativa se split perder eficiência: antecipar o cálculo independente do shared para aproveitar espera de comunicação, com dependências e buffers próprios. O schedule atual continua o shared após a redução. A timeline no início de um submit pode bloquear também trabalho independente, portanto mover linhas de C não garante overlap GPU. Desenhar a submissão correta e medir; não adicionar fila assíncrona complexa sem orçamento.

**E2b. EP local e balanceamento.** Manter router/top-10 em device e kernels rows4/grouped. Verificar se slots remotos sentinela ainda custam dispatch, quantização ou redução material; otimizar compactação de slots ativos somente se o custo observado justificar. Preservar IDs globais, pesos e cobertura exata dos dez experts. Primeiro testar o ownership existente em poucos percentuais próximos de 50/50, se o perfil mostrar skew sistemático; não escolher 67/33 por RAM.

Se houver desequilíbrio persistente por distribuição de experts, avaliar mapeamento estático por frequência medida em vários prompts, mantendo cada expert em exatamente um rank. Isso requer mudar loader/tabelas que hoje assumem faixas contíguas e revalidar memória; não tratar como simples flag. Replicação de experts quentes ou roteamento dinâmico ficam depois, condicionados a evidência de ganho que pague complexidade e RAM.

**Aceite da etapa:** ganho repetível no EP completo sem regressão da outra fase além do ruído medido. Não promover variantes que ganham só na ilha.

### E3 — Prefill: aumentar trabalho útil por fronteira

1. Preservar QSA batched e a organização por expert já existente. Medir M=32 e M=64; adicionar M=96 somente após validar buffers, alinhamento, contrato de transporte e caudas. `96×2560×4=983040 B` é uma opção antes de introduzir fragmentação de M128.
2. Separar chunk lógico de cálculo, tile do kernel e fragmento de transporte. Um chunk maior pode aumentar reutilização dos pesos mesmo que a saída precise ser fragmentada; a latência de cada fragmento deve entrar no orçamento.
3. Se o ganho potencial de M≥128 justificar, implementar **fragmentação real**, não só seu contador: identidade por fragmento, tamanho exato, offsets, reassembly, conclusão do tensor somente após todos os fragmentos, limites coerentes entre peers e testes de timeout/desconexão. Não misturar protocolos no mesmo receive ring sem transição explícita.
4. Medir o custo de caudas e a curva por tamanho de prompt. Mudanças de chunk precisam de equivalência de estado GDN/cache QSA e logits; não atribuir toda divergência à redução MoE.
5. Se rows por expert continuarem pequenos, preferir kernels eficientes nessas formas. “Grouped” no nome não prova reutilização de pesos; capturar geometria e tempo real. Não reabrir WMMA/dequantização temporária já rejeitada sem perfil que mostre nova distribuição de M por expert.

**Meta de curto prazo:** o ganho adicional de prefill requerido para 1,2× é ~8% sobre o EP v43 informado. É um objetivo mais próximo que trocar o modo de experts e recuperar primeiro os 12% perdidos no TP-expert.

### E4 — Decode: reduzir overhead, depois distribuir blocos completos em EP

**E4a. Transporte e submissões.** Reutilizar fast RDMA e async merge. Atacar apenas os componentes expostos de E1: cópias desnecessárias, espera de service thread, custo de submit/merge e desequilíbrio de chegada. CPU affinity da service thread já existe como diagnóstico (`DS4_TP_SERVICE_CPU`); só adotar se melhorar o caminho crítico. Reduzir logs no hot path e fazer captura em memória. Não remover timeline ou validação de mensagens para aparentar ganho.

**E4b. Head de vocabulário.** Há implementação opt-in que divide o head e troca argmax; requalificá-la em EP com o hardware estável atual. É uma oportunidade de reduzir parte dos ~3,5 ms/token do head com uma fronteira por token. Para sampling geral/logprobs, o protocolo pode pedir logits completos e o custo muda; medir e validar ambos. Greedy rápido não deve ser anunciado como aceleração universal do sampling. Manter desligado se reaparecer divergência de estado ou se o ganho líquido não justificar.

**E4c. GDN completo por value heads sobre EP.** Esta é uma hipótese distinta de retomar TP-expert. Só iniciar após E1 e correção de §4.1, com orçamento positivo:

- Separar a escolha do particionamento denso da escolha do modo dos experts. A limitação atual `expert_tp_requested()` na helper é política de implementação, não necessidade matemática.
- Q/K completos em ambos os ranks; produzir apenas V/Z/alpha/beta dos heads possuídos. Não cortar Q/K em duas metades cegamente: mapear cada value head ao Q/K correto. Verificar layouts reais dos pesos e conv, inclusive Q/K compartilhados.
- Particionar também a atualização de estado e saída da recorrência. Preferir kernel com offset global explícito que aceite 24 heads corretamente, se os três despachos atuais de oito forem custo material.
- Contrair somente os blocos locais de ssm_out, preservando Q8_K, e reconstruir uma vez antes do HC combine. As metades são 3072 elementos, alinhadas aos blocos de 256.
- Escolher explicitamente a política de prefill: inicialmente continuar o prefill EP replicado e **sem gate denso adicional**; a divisão só no decode deve usar estado corretamente inicializado pelo prefill e validar o primeiro token. Para acelerar também o prefill com GDN, qualificar uma política separada que particione o bloco completo.
- Estabelecer o estado de sessão: ownership consistente ao longo do decode, checkpoint/reset/reuse e proibição de fallback para estado completo parcialmente obsoleto. Não trocar a política no meio da sessão sem reconstruir o estado necessário.
- Comparar `C_full` com `max(C_half_rank0,C_half_rank1)+G_exposto` do bloco, em formas reais. Testar projeções, recorrência, ssm_out e integração de uma camada antes de ligar 36 camadas.

**E4d. QSA por heads, se houver orçamento.** Dividir projeções de Q/gate, atenção e contração de saída, com propriedade correta de KV, seleção/indexer e cache; compartilhar/replicar apenas o que o GQA exigir. Uma redução antes do HC combine, não outra por head/token interno. Começar nas doze camadas QSA quando o perfil justificar. Dividir só `attn_output` já mostrou baixa economia por gate; não repetir como se fosse TP completo do QSA.

**E4e. HC somente depois.** Tem normalização e mistura dependentes do residual; particionar sem um desenho completo pode introduzir várias coletivas pequenas. Priorizar melhoria local/fusão de kernels e reuso antes de adicionar gates. Aplicar melhorias comuns também ao single de comparação. HC TP não é pré-requisito para chamar o par de escalável.

**Critério de abandono por candidato:** uma ilha representa os ranks e o gate real? Se mesmo o orçamento ideal medido não prevê ganho líquido, parar antes da integração ampla. Após duas iterações direcionadas sem melhoria além da dispersão, registrar a evidência e repriorizar; não continuar apenas por ser a próxima letra P3/P4/P5.

## 9. Quando reabrir TP-expert

**Não reabrir agora.** Manter código, packs e rollback preservados, sem regenerações/campanhas por rotina. O congelamento não proíbe reaproveitar um primitivo correto num experimento EP; a mudança deve ter escopo e hipótese próprios.

Reconsiderar somente se houver uma destas evidências:

1. Perfil EP atual mostra desequilíbrio de experts dominante no decode e difícil de resolver com ownership/kernel local, com economia potencial maior que o custo extra dos kernels TP e redução local.
2. Uma ilha TP-expert com mesmos inputs/rotas/quantização, formas reais e kernels equivalentes demonstra economia suficiente no caminho crítico. Incluir o máximo entre ranks e a mesma coletiva FFN; não aceitar ganho relativo ao antigo kslice escalar como prova contra EP atual.
3. Surge necessidade concreta de capacidade/contexto que EP não atende e TP atende **com orçamento total**, não comparando 22,16 GiB de pack contra 25,16 GiB de arena EP. Hoje os logs não mostram essa vantagem.
4. Evidência aponta política EP no prefill/TP-expert no decode com ganho substancial que pague manter ambos os layouts ou recarregá-los. Não fazer essa alternância agora: com os dois conjuntos de experts residentes, o worker de 48 GB teria sério problema de orçamento, e recarga destruiria latência.

Uma reabertura deve comparar com EP e single atuais, usando prefixo fixo e comprimentos iguais. O objetivo permanece 1,2×–1,5× nas duas fases do produto, sem compensar prefill pior com capacidade que o usuário não pediu. Até surgir nova evidência, esforço principal vai para E0–E4.

## 10. Validação e critérios de promoção

### Correção

- Referência por operador, camada e sequência de tokens fixa; entrada idêntica e rotas comparáveis. Preservar os contratos Q8_K/Q8_0 e os tipos mistos do modelo.
- Medir erros absolutos/relativos, não-finitos, logits, margens top-1/top-2, decisões de rota e estado/cache ao longo dos tokens. Tolerâncias devem vir do contrato do operador, não ser ampliadas para fazer o teste passar.
- Greedy divergente após muitas camadas pode decorrer de reassociação, mas não é automaticamente inocente. EOG precoce, repetição e mudança sistemática de qualidade exigem diagnóstico; uma ilha de matmul não absolve toda a integração.
- Repetição com stdout igual qualifica determinismo daquela configuração; não substitui comparação com referência correta. O bug de §4.1 ilustra precisamente essa distinção.
- Testar prompt longo, curto, código/instrução e contexto reutilizado. Para splits de estado, incluir transição prefill→decode, caudas, reset e retomada.

### Desempenho

- Primeira meta: superar single em **ambas** as fases de forma repetível. Alvo inicial de produto: **≥1,2× em cada fase** nos workloads prioritários; perseguir até ~1,5× conforme orçamento. Não exigir 1,2× isoladamente de cada commit útil.
- Matriz intercalada single/EP, ao menos cinco pares; ampliar se a variação impedir decisão. Relatar todos os runs válidos e falhas, sem escolher os melhores. Preferir mediana dos quocientes pareados e mostrar as medianas absolutas.
- Separar benchmark de qualidade livre de benchmark com tokens fixos. Fixar comprimento de decode maior que o smoke32 — por exemplo 128–256 tokens quando o orçamento operacional permitir — e relatar a latência por posição; N32 sozinho é sensível a warmup e poucas amostras.
- Registrar TTFT, prefill, decode, p50/p95 de latência por token, pico de memória, quantidade real de tokens e EOS. Carga fria/tempo de carregamento em tabela separada. Não somar t/s dos ranks.
- Contextos iniciais de avaliação: curto, ~2k e ~8k, sujeitos à admissão de memória do worker. Acrescentar contexto longo usado pelo usuário somente dentro do orçamento; não concluir capacidade por extrapolação de c4096.
- Mesmo prompt/tokenização/template, sampling, quantização, política de cache e memória, firmware/clocks e versão de kernels. Otimização comum deve atualizar também o single.
- Não promover regressão de qualidade ou piora material de p95 para ganhar média. Usar +5% em p95 como limite provisório de regressão a investigar; medir p95 de latência real, não percentil de throughput das rodadas.

### Operação das campanhas futuras

Continuam válidos snapshot pré-Vulkan, ausência de execução pesada concorrente, orçamento por nó e dmesg pós-run. Monitorar a disponibilidade após drenagem TTM; não usar `SKIP_MEM_GATE` como solução de performance. As drenagens e limites absolutos dos scripts são procedimentos da configuração registrada, não valores universais. A flake de VDD não é tarefa pendente.

## 11. Ordem de trabalho para o próximo agente

1. Ler esta referência e fixar o baseline **EP**, GDN experimental desligado, meta 1,2×–1,5× em prefill e decode.
2. Tratar o contrato GDN incorreto e o manifesto EP como achados concretos; não apresentar v42 split=1 como prova de modelo correto.
3. Produzir matriz single/EP contemporânea e perfil do EP atual; escolher os próximos alvos pelo tempo exposto.
4. Priorizar shared/EP local, prefill64→96 se qualificado, transporte/submissões e head do vocabulário conforme E1. São hipóteses independentes, não um pacote de flags para ativar de uma vez.
5. Se ainda necessário e com orçamento favorável, implementar GDN completo por heads **sobre EP**, preservando o prefill replicado inicialmente. QSA/HC vêm depois de uma decisão de custo, não automaticamente.
6. Manter TP-expert congelado até satisfazer os critérios de §9. Não implementar redução entre várias camadas dependentes.
7. Cada handoff deve dizer modo de experts, política densa por fase, baseline comparável, ganho líquido medido, qualidade, memória e motivo para continuar/parar. “TP ficou mais rápido” sem esses campos é insuficiente.

## 12. Proveniência e limites desta revisão

Binário local auditado: `b53ada3a25833be50d816081e367f227ab120517a08c763f93a16c4492463cec`. Fonte `ds4.c`: `7bc3c433f2589102b715e063420f7b8b525ebb4fc2e95c63fc3d6b25bfa9a9aa`. Worktree contém muitas alterações anteriores; não atribuir tudo ao último agente. Linhas de código neste documento referem-se a esse snapshot.

Esta revisão leu fontes, planos, handoffs e logs locais; recalculou estatísticas e executou **apenas um diagnóstico CPU pequeno**, com helpers extraídas e backend simulado. Não recompilou o engine, não executou GPU/modelo, não acessou o worker, não alterou fontes de produção, flags ou binários. O probe prova o contrato selecionado e os logs corroboram as janelas históricas; uma regressão GPU de integração ainda deve acompanhar a correção futura.

Documentos de origem principais:

- [Plano Qwen, histórico até §§143.49–143.54](../../plan_qwen.md).
- [Handoff P3 e congelamento](../handoffs/HANDOFF-2026-09-15-qwen-tp-p3-gdn24.md), [prompt antigo de retomada](../handoffs/PROMPT-2026-09-15-retomada-qwen-tp-p3-gdn.md), [session state antigo](../handoffs/SESSION_STATE-2026-09-14-qwen-tp-integral.md).
- [Correções da revisão P0–P2](../handoffs/HANDOFF-2026-09-14-qwen-tp-integral-revisao-p0p2.md), [primeiras execuções e override](../handoffs/HANDOFF-2026-09-14-qwen-tp-crash-override-first-run.md).
- [Shared split e seus resultados históricos](../handoffs/HANDOFF-2026-09-13-qwen-tp-shared-split.md), [head de vocabulário](../handoffs/HANDOFF-2026-09-11-qwen-tp-v2-output-split.md).
- [Auditoria original](AUDIT-2026-09-14-qwen-tp-integral-25gbe.md), [revisão P0–P2 anterior](AUDIT-2026-09-14-qwen-tp-integral-revisao-p0-p2.md), [incidente de memória do driver](AUDIT-2026-09-14-v20-driver-crash-arena-copy.md).

Há evidência suficiente para escolher EP como direção de investimento e rejeitar as conclusões incorretas listadas. Ainda não há evidência suficiente para prometer 1,2× ou 1,5× no hardware atual; as etapas acima tornam essa decisão mensurável sem continuar implementando TP-expert por inércia.
