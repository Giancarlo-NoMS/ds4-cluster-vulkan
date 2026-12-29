# Plano extra atualizado — dSpark exato e caminho para break-even

**Data:** 2026-08-25

**Objetivo:** tornar o dSpark não deficitário no par atual, preservando
correção greedy, estabilidade e contexto 32768. O alvo mínimo é empatar com TP
puro em single-stream; a meta útil é superar o TP puro em pelo menos 3%.

**Hardware de referência:**

- leader: Ryzen 7 8700G / Radeon 780M / 96 GB;
- worker: Ryzen 7 8700G / Radeon 780M / 48 GB, DDR5 limitada a 7200;
- TP-EP 70/30, porque 65/35 foi recusado pelo preflight do worker;
- Mellanox 25 GbE/RDMA;
- modelo alvo shardado nos dois ranks;
- suporte dSpark residente somente no coordinator.

Este documento substitui a prioridade anterior de começar por piso N=4/5.
Shared Expert TP e as fusões SMALLN continuam válidos, mas passam a ser
otimizações posteriores à correção do commit batch.

## 1. Decisão executiva

O estado atual separa dois caminhos:

| Caminho | Estado | Papel |
|---|---|---|
| replay seguro | funcional e padrão | oracle de correção e fallback |
| direct commit legado | opera, mas não é certificado | diagnóstico de desempenho |
| commit batch exato | ainda inexistente como modo promovido | pré-condição para break-even |

No replay seguro, todo draft confirmado é executado novamente pelo decode
normal. Portanto:

~~~text
tempo_dSpark_seguro =
    tempo_target
  + proposer
  + verifier_batch
  + rollback/replay/coordenação
~~~

Nesse regime, saved=0 por construção. Otimizar proposer e verifier pode
aproximar o dSpark do TP puro, mas não pode torná-lo mais rápido em
single-stream enquanto todos os tokens forem decodificados novamente.

O caminho de desempenho precisa manter o estado produzido pelo verifier batch,
mas somente depois que esse estado e suas decisões forem equivalentes ao decode
greedy ordinário. Corrigir essa equivalência é agora o primeiro problema
algorítmico.

As decisões atualizadas são:

| Diretiva | Decisão atual | Prioridade |
|---|---|---:|
| paridade batch versus decode e commit exato | obrigatória | 0 |
| build e baseline reproduzíveis | obrigatórios | 0 |
| telemetria N × contexto × módulo | aprovada | 1 |
| Shared Expert TP 50/50 | aprovada após paridade | 2 |
| GateUp SMALLN e Down K-slice | aprovados após profile | 2 |
| fusão MLA q_a + attn_kv | aprovada com ganho esperado pequeno | 3 |
| piso fixo N=4/5 | não promover | — |
| escolha econômica de N, inclusive N=0 | aprovada | 3 |
| gate barato antes do proposer | aprovada | 3 |
| proposer no worker | suspenso por memória | — |
| multi-sessão, dGPU ou proposer menor | expansão condicional | 4 |

## 2. Evidência atual e orçamento de break-even

### 2.1 Rodadas E11–E13

| Rodada | Modo | Prefill | Geração | Resultado econômico |
|---|---|---:|---:|---|
| E12 | TP sem dSpark | 11,60 tok/s | 10,72 tok/s | referência atual |
| E11 | dSpark replay seguro | 11,43 tok/s | 6,98 tok/s | saved=0; net=-14925,844 ms |
| E13 | dSpark direct commit | 11,43 tok/s | 6,77 tok/s | saved=8133,167; net=-11111,211 ms |

Essas rodadas provaram operação RDMA sem erro, mas ainda não são o A/B final:
E12 não usou os mesmos parâmetros de amostragem e nenhuma delas registrou seed
fixa. Elas servem para dimensionar o problema, não para declarar uma regressão
percentual definitiva.

### 2.2 O replay seguro não é candidato de performance

E11 confirma correção operacional do fluxo conservador:

~~~text
proposed=72
batch_agreed=46
sequential_confirmed=46
rejected_mid=0
errors=0
saved=0
commit=replay-safe
~~~

Esse modo deve permanecer como baseline funcional, teste de protocolo e
fallback. Ele não deve ser usado para decidir se o dSpark cruzou break-even.

### 2.3 Quanto o caminho direto precisa melhorar

Na E13:

~~~text
proposed=108
accepted_draft=85
accept_rate=78,70%
saved=8133,167 ms
net_saved=-11111,211 ms
~~~

O custo especulativo inferido é:

~~~text
extra = saved - net_saved
      = 8133,167 - (-11111,211)
      = 19244,378 ms
~~~

Com a mesma aceitação, o custo extra precisa cair para no máximo 8133 ms. Isso
exige remover aproximadamente 57,7% do trabalho especulativo atual.

Eliminar todo o proposer da E13 economizaria somente 2874 ms. Shared Expert TP
e as fusões estreitas também não fecham sozinhos uma lacuna de 11111 ms.
O plano precisa combinar:

1. commit batch exato, para que saved tenha significado;
2. redução ampla do verifier, não apenas de uma subfase;
3. admissão econômica para evitar tentativas ruins;
4. proposer mais barato ou sobreposto, se ainda faltar margem.

### 2.4 N=4/5 não é a primeira solução

E11 verificou 23 blocos, com N médio 3,13:

~~~text
verify_layer por bloco = 6992,061 / 23 = 304,0 ms
verify_layer por row   = 6992,061 / 72 = 97,1 ms
~~~

E13 verificou 29 blocos, dos quais 16 tinham N=4/5, com N médio 3,72:

~~~text
verify_layer por bloco = 14012,358 / 29 = 483,2 ms
verify_layer por row   = 14012,358 / 108 = 129,7 ms
~~~

Mesmo com aceitação de 78,7%, a E13 ficou abaixo da E11 e do target. Não há
evidência atual de que aumentar N amortize o verifier. Um piso N=4 só pode
voltar como candidato depois que a curva medida mostrar custo marginal
positivo.

### 2.5 Proveniência da referência

Os números acima vêm diretamente de:

- `leader-e11.log` e `/tmp/e11.out`;
- `leader-e12.log` e `/tmp/e12.out`;
- `leader-e13.log` e `/tmp/e13.out`;
- `docs/audits/AUDIT-2026-08-25-dspark-recuperacao-funcional.md`;
- `docs/handoffs/HANDOFF-2026-08-25-worker-reset.md`;
- `logs/cluster/20260825T174226Z-tp-tcp-control-leader-70-p50052/`.

Como `/tmp` é volátil, a próxima campanha deve copiar stdout, stderr e
metadados para um bundle persistente antes de qualquer limpeza ou reboot.

## 3. Estado do código relevante

O worktree atual já contém:

1. replay seguro por token e protocolo TP VERIFY_STEP;
2. direct commit legado sob DS4_DSPARK_DIRECT_COMMIT=1;
3. supressão de propostas N=1;
4. estatísticas separadas de batch_agreed e sequential_confirmed;
5. preflight de memória por rank;
6. objetos Vulkan privados e geração agrupada dos shaders obrigatórios;
7. dual Q8 para attn_q_b + indexer.attn_q_b;
8. split TP do Shared Expert no decode de um token;
9. batch gate TP dos routed experts no verifier.

Continuam pendentes:

1. divergências batch/decode no meio de blocos;
2. commit batch promovível e exato;
3. build integral a partir somente do Git;
4. telemetria estável por ciclo, posição, N e módulo;
5. Shared Expert TP dentro do verifier batch;
6. Vulkan ds4_gpu_matmul_q8_0_kslice_rows_tensor, que ainda é stub;
7. GateUp SMALLN realmente tiled;
8. fusão q_a + attn_kv; o dual existente é q_b + indexer_q e não a substitui;
9. scheduler baseado em custo marginal;
10. campanha determinística curta e longa no par.

Os shaders propostos anteriormente ainda não existem:

~~~text
vulkan/shaders/vk_shared_gate_up_swiglu_smalln.comp
vulkan/shaders/vk_matvec_q8_0_kslice_smalln.comp
vulkan/shaders/vk_matvec_q8_0_pair_smalln.comp
~~~

Não adicionar novas famílias antes de fechar o empacotamento dos arquivos
obrigatórios atuais.

## 4. Ordem de execução

| Marco | Entrega | Gate para avançar |
|---|---|---|
| M0 | checkout reproduzível e baseline controlado | mesmo hash e três pares intercalados |
| M1 | paridade batch/decode e commit batch exato | zero divergência greedy/estado no corpus |
| M2 | matriz econômica N × contexto × módulo | teto de ganho suficiente para justificar kernels |
| M3 | verifier SMALLN/TP otimizado | queda ampla de verify_layer e paridade preservada |
| M4 | admissão, escolha de N e proposer | net_saved próximo de zero ou positivo |
| M5 | campanha funcional/performance final | mediana dSpark ≥ target |
| M6 | decisão de expansão ou parada | ganho ≥3% ou no-go documentado |

M1 é a maior incerteza. M3 não deve alterar a ordem de redução ou o estado
batch antes de existir uma referência executável de paridade em M1.

## 5. M0 — build e baseline reproduzíveis

### 5.1 Empacotamento

Antes de criar shaders adicionais:

1. versionar ds4_workload.h;
2. versionar as três fontes obrigatórias atuais;
3. versionar seus SPIR-V e headers gerados;
4. versionar a documentação do gerador;
5. construir em checkout limpo;
6. registrar compilador, flags e hashes;
7. copiar o mesmo binário pronto para o worker.
8. arquivar cada stdout/stderr no bundle persistente da campanha.

Recompilar separadamente nos dois nós não satisfaz o requisito de mesmo
artefato. A campanha deve comparar SHA-256 do executável realmente iniciado.

### 5.2 Configuração controlada

Usar:

~~~text
TP routed split: 70/30
Shared split: replicado até M3
transport: RDMA
ctx: 32768
temperature: 0
seed: 42
support: coordinator apenas
DDR worker: 7200
~~~

Registrar antes e depois:

- hashes dos binários;
- driver, kernel e dispositivo Vulkan;
- GTT, pages_limit e MemAvailable;
- clocks, temperatura e frequência DDR;
- processos concorrentes;
- journal/dmesg relevante;
- stdout e stderr dos dois ranks.

### 5.3 Séries intercaladas

Executar no mínimo três repetições intercaladas de cada comparação:

1. target TP versus dSpark replay seguro;
2. target TP versus direct commit legado, somente como diagnóstico;
3. target TP versus strict/passivo, apenas se ainda tiver semântica separada.

Alternar a ordem de execução entre repetições para reduzir viés térmico e de
cache. Quando o commit batch exato existir, ele substitui o direct commit como
candidato de performance; o modo legado permanece apenas diagnóstico.

Usar o mesmo prompt e limite de saída. Acrescentar:

- prompt curto;
- prompt acima de 600 tokens;
- prompt acima de 1300 tokens;
- ao menos 256 tokens de saída.

Não exportar variáveis de profiling durante throughput, nem com valor zero.

**Gate M0:** três pares reproduzíveis, mesmo hash nos ranks e ausência de
reset, OOM, fallback ou divergência de configuração.

## 6. M1 — tornar o commit batch exato

### 6.1 Invariante

O objetivo não é tornar os tensores bit a bit iguais em toda operação. O
objetivo de produção é mais forte onde importa:

1. cada posição aceita deve ter o mesmo top-1 do decode sequencial;
2. o KV/frontier/captura comprometido deve produzir a mesma continuação futura;
3. EOS, accepted_cap e rejeição parcial devem manter os ranks sincronizados;
4. a sequência greedy final deve ser idêntica ao target ordinário.

Direct commit não pode ser promovido apenas porque um output curto parece
limpo.

### 6.2 Diagnóstico por posição

Executar replay seguro com DS4_DSPARK_VERIFY_AB=1 e adicionar, se necessário,
uma linha estável:

~~~text
cycle,pos,N,row,batch_top,sequential_top,max_abs,max_rel,
first_bad_layer,first_bad_stage
~~~

Comparar todas as posições do bloco, não somente a última. Separar:

- logits batch versus logits sequenciais;
- raw KV escrito em cada camada;
- compressed KV/frontier;
- hidden state na entrada e saída de atenção e FFN;
- output head.

Evitar dumps que introduzam synchronize entre gates e possam mascarar corridas.
Um dump serve para localizar valores depois que a divergência foi reproduzida
sem instrumentação intrusiva.

### 6.3 Busca da primeira divergência

Ordem recomendada:

1. N=2, prompt curto, TCP;
2. N=2, RDMA;
3. N=3, 4 e 5;
4. contexto acima de 600 e 1300;
5. continuidade longa após um bloco aceito.

Para cada falha, localizar a primeira camada e o primeiro estágio:

~~~text
embed/HC
attention q_a/kv/q_b
raw/compressed KV
attention output
FFN shared
FFN routed
HC expand
output head
~~~

Preservar a ordem numérica do decode sempre que um novo kernel SMALLN for
introduzido. Uma otimização que muda top-1 não pode ser usada no commit exato.

### 6.4 Protocolo TP

Cobrir no teste sem GPU:

- continue/stop;
- índice fora de ordem;
- EOS;
- accepted_cap;
- desconexão antes e depois do commit;
- ação inválida;
- full commit e partial rollback;
- identidade de frontier nos dois ranks.

O VERIFY_STEP permanece no replay seguro. O modo exato poderá usar um commit
por bloco somente depois que leader e worker mantiverem o mesmo estado batch.

### 6.5 Promoção

DS4_DSPARK_DIRECT_COMMIT=1 continua sendo legado e diagnóstico. Um modo de
produção só pode substituir o replay seguro quando:

- zero mismatch de top-1 por posição;
- zero divergência de continuação após commit;
- três repetições por prompt;
- TCP e RDMA passam;
- prompts curtos, 600+ e 1300+ passam;
- texto final é idêntico ao target com temperature 0 e seed fixa.

**Gate M1:** commit batch exato demonstrado. Se a paridade só puder ser obtida
reexecutando todos os decodes, o single-stream não possui caminho de aceleração
no desenho atual e deve seguir diretamente para M6.

## 7. M2 — matriz econômica atual

### 7.1 Telemetria por ciclo

Adicionar DS4_DSPARK_CYCLE_STATS=1:

~~~text
cycle,ctx_live,admitted,N,accepted,commit_kind,
propose_ms,markov_ms,snapshot_ms,
verify_layer_ms,verify_head_ms,replay_ms,
saved_ms,net_ms,conf0,conf1,conf2,conf3,conf4
~~~

Adicionar sobrevivência por posição:

~~~text
proposed_at[1..5]
batch_agreed_through[1..5]
sequential_agreed_through[1..5]
rejected_at[1..5]
~~~

No modo replay seguro, saved deve continuar zero. A conta de break-even só
vale para o commit batch exato.

### 7.2 Atribuição por módulo

Medir wall/GPU por:

~~~text
attn_q_a
attn_kv
attn_q_b
indexer_q
attention
shared_gate
shared_up
shared_down
routed_gate_up
routed_down
Q8_grouped
HC
output_head
TP_gate
~~~

O dual Q8 atual já funde q_b + indexer_q. Recalcular os 302 dispatches do plano
antigo antes de projetar ganhos de q_a + attn_kv.

### 7.3 Curva N × contexto

Implementar knobs diagnósticos:

~~~text
DS4_DSPARK_FIXED_VERIFY_ROWS=2..5
DS4_DSPARK_MAX_VERIFY_ROWS=2..5
~~~

Medir N=2, 3, 4 e 5 em:

- contexto curto;
- aproximadamente 4k;
- aproximadamente 16k.

Para cada ponto:

~~~text
E_saved(N,ctx) =
    D(ctx) * sum_j P(accepted >= j | admitted)

E_cost(N,ctx) =
    E_propose_allocated
  + Tmarkov_extra(N)
  + Tverify(N,ctx)
  + Tsnapshot(N,ctx)

E_net = E_saved - E_cost
~~~

Não usar Tverify/N como decisão. Registrar custo marginal de cada posição.

### 7.4 Gate econômico antes de implementar

Somar o teto teórico dos módulos candidatos. Para justificar M3, as
otimizações selecionadas precisam explicar uma redução plausível de pelo menos
40% do custo especulativo, deixando o restante para scheduler/proposer.

Se Shared TP + fusões estreitas projetarem menos de 15% do custo total, elas
podem ser implementadas como melhorias gerais, mas não devem ser apresentadas
como caminho de break-even.

**Gate M2:** profile atual, não herdado, e orçamento de ganho por módulo.

## 8. M3 — reduzir amplamente o verifier

### 8.1 Gate+Up+SwiGLU SMALLN

Criar:

~~~text
vulkan/shaders/vk_shared_gate_up_swiglu_smalln.comp
~~~

Requisitos:

- N=2..8;
- pesos Gate e Up lidos por tile de tokens;
- ativação reutilizada entre as duas projeções;
- acumuladores separados;
- clamp e SwiGLU antes da escrita;
- offsets deslocáveis por rank;
- layout compacto N × out_dim_local;
- ordem de redução compatível com o gate M1.

Comparar uma e duas linhas intermediárias por wave. Escolher pela 780M real.

Rollback:

~~~text
DS4_VK_SHARED_GATE_UP_SMALLN=0
~~~

### 8.2 Down K-slice SMALLN

Implementar a API Vulkan hoje stub:

~~~text
ds4_gpu_matmul_q8_0_kslice_rows_tensor
~~~

Criar:

~~~text
vulkan/shaders/vk_matvec_q8_0_kslice_smalln.comp
~~~

Contrato:

- input compacto N × k_cnt;
- stride completo nos rows de Wdown;
- pesos começam em k_off/32;
- metade correta do rank 1;
- output N × embd;
- N=2..8.

### 8.3 Shared Expert TP no verifier

Manter routed experts em 70/30. Dividir apenas a dimensão intermediária do
Shared Expert em 50/50:

~~~text
half = shared_dim / 2
k0 = rank * half

mid_rank = SwiGLU(
    Wgate[k0:k0+half] @ x,
    Wup[k0:k0+half] @ x)

shared_partial_rank =
    Wdown[:,k0:k0+half] @ mid_rank

local_partial =
    routed_owned_rank + shared_partial_rank

FFN = gate_batch_existente(local_rank0, local_rank1)
~~~

Não dividir a dimensão de contração de Gate/Up antes do SwiGLU. Cortar linhas
de saída de Gate/Up e a dimensão K correspondente de Down.

Não adicionar gates. A parcial Shared deve pegar carona no gate batch FFN já
existente.

Feature de bring-up:

~~~text
DS4_VK_TP_VERIFY_SHARED=0|1
~~~

Negociar a feature nos dois ranks e falhar cedo em configuração assimétrica.

Gates locais:

- leitura Gate/Up/Down Shared por rank próxima da metade;
- subfase Shared pelo menos 25% menor;
- verify_layer pelo menos 5% menor;
- mesmo top-1 e continuação do gate M1.

### 8.4 Fusão MLA q_a + attn_kv

Criar um par SMALLN separado do dual existente:

~~~text
vulkan/shaders/vk_matvec_q8_0_pair_smalln.comp
~~~

O kernel deve fundir somente q_a + attn_kv, que leem a mesma ativação.
attn_q_b continua depois do RMSNorm de q_a. O dual q_b + indexer_q existente
permanece independente.

Rollback:

~~~text
DS4_VK_QKV_PAIR_SMALLN=0
~~~

Se o ganho em verify_layer ficar abaixo de 1–2%, manter opt-in e parar fusões
maiores dessa família.

### 8.5 Componentes que o plano antigo não cobria

Shared TP e q_a+kv provavelmente não bastam. O profile M2 deve escolher também
entre:

- routed MoE para N=2;
- Q8 grouped;
- compactação de rows por expert;
- atenção SMALLN;
- caminhos HC usados somente pelo batch;
- output head;
- barreiras e command buffers;
- espera assimétrica entre ranks.

Atacar por bytes e tempo medidos. Não otimizar apenas contagem de dispatch.

### 8.6 Testes

Estender:

- tests/test_kslice.c para N=2,3,4,5,8;
- tests/test_vulkan_parity.c;
- tests/test_vk_microbench.c;
- testes de top-1 e continuação do M1.

Exigir:

- valores finitos;
- rank 1 usando a metade correta;
- reconstrução Shared dentro da tolerância;
- top-1 idêntico;
- sequência final idêntica;
- rollback funcional.

**Gate M3:** redução acumulada de verify_layer compatível com o orçamento M2,
sem perder o commit exato. Uma soma de ganhos abaixo de 25% no verifier não
fecha o déficit atual e deve antecipar a decisão M6.

## 9. M4 — scheduler e proposer

### 9.1 Gate antes do proposer

E11 teve no_draft=178 e E13 no_draft=133. Parte desses ciclos já foi evitada
pelo scheduler, mas o proposer ainda custou cerca de 2,9 s na E13.

Usar sinais baratos já disponíveis no target:

- margem top-1/top-2;
- entropia aproximada;
- histórico recente de aceitação;
- posição/contexto;
- domínio ou tipo de token.

O gate deve permitir N=0 antes de executar o backbone do suporte.

### 9.2 Escolha econômica de N

Separar:

~~~text
admission_threshold
extension_threshold
max_verify_rows
~~~

min_verify_rows permanece zero em produção. Um piso maior existe apenas para
experimentos de curva.

Escolher a próxima posição somente quando:

~~~text
D(ctx) * P(aceitar posição j | prefixo aceito)
>
Tproposal_marginal(j) + Tverify_marginal(j)
~~~

Não forçar N=4 por confiança0 positiva. E13 já mostrou alta aceitação com
N=4/5 sem break-even.

### 9.3 Proposer

Profile por estágio:

~~~text
prop_chain
prop_logits
prop_setup/cache
prop_markov
~~~

Priorizar chain e logits. Meta inicial:

- proposer 35–45% menor;
- queda de aceitação inferior a 5% relativa;
- melhora real de net_saved.

Mesmo eliminar todo o proposer da E13 não fecha o déficit; ele só vira
prioridade principal depois que M3 aproximar o verifier do orçamento.

### 9.4 Offload

O suporte continua somente no leader. Carregá-lo no worker de 48 GB não possui
a margem padrão de 8 GiB na configuração atual.

Não promover proposer no worker sem:

- preflight por rank;
- pelo menos 8 GiB de margem;
- ausência de reclaim/kswapd;
- trace provando GPU ociosa;
- ganho maior que o custo de sincronização.

**Gate M4:** net_saved próximo de zero ou positivo no commit exato, sem
aumentar divergências ou rejeições.

## 10. M5 — validação final

### 10.1 Ordem dos A/B

Usar o mesmo binário e mudar um único recurso:

1. target TP;
2. replay seguro;
3. commit batch exato sem otimizações;
4. GateUp SMALLN;
5. Shared Expert TP;
6. q_a+kv;
7. demais módulos selecionados no M2;
8. scheduler econômico;
9. proposer otimizado;
10. conjunto final.

O direct commit legado pode aparecer como diagnóstico, nunca como candidato de
produção.

### 10.2 Matriz

| Eixo | Valores |
|---|---|
| transporte | RDMA principal; TCP smoke e diagnóstico |
| routed split | 70/30 |
| Shared TP | off / 50-50 |
| N fixo | 2, 3, 4, 5 |
| contexto vivo | curto, 600+, 1300+, 4k, 16k |
| scheduler | off, atual, econômico |
| saída | pelo menos 256 tokens |
| repetição | três pares intercalados |

### 10.3 Correção

Bloqueadores:

- qualquer top-1 diferente do target;
- continuação diferente após commit;
- saída vazia, repetição ou artefato multilíngue;
- NaN/Inf;
- erro de gate, fallback inesperado ou cache reset;
- configuração TP assimétrica;
- OOM, GPUVM fault, reset ou device lost;
- hash diferente entre ranks.

### 10.4 Performance

Critério mínimo:

~~~text
net_saved >= 0
mediana dSpark >= mediana target
direção favorável em pelo menos 2 de 3 pares
~~~

Meta útil:

~~~text
ganho de geração >= 3%
sem regressão de prefill, estabilidade ou contexto 32768
~~~

Relatar:

- t/s target, replay seguro e commit exato;
- propose, verify, saved e net_saved;
- distribuição de N;
- aceitação por posição;
- custo por módulo;
- espera de cada rank e gate RDMA;
- memória e temperatura.

## 11. M6 — critérios de parada e expansão

Parar o caminho single-stream atual quando ocorrer um destes casos:

1. M1 não consegue produzir commit batch exato sem replay;
2. o teto teórico de M2 não explica redução próxima do déficit;
3. M3 reduz menos de 25% do verifier;
4. depois de M3+M4, o melhor E2E continua mais de 3% abaixo do target;
5. estabilidade do worker depende de margem de memória ou clocks não
   reproduzíveis.

Se M1 passar mas o custo continuar negativo, ampliar o escopo nesta ordem:

1. batching multi-sessão, regime natural do dSpark;
2. proposer menor com aceitação medida;
3. dGPU dedicada ao proposer/verifier;
4. suporte MTP alternativo depois de implementar TP correto;
5. speculative chaining somente após o caminho linear ser exato;
6. proposer no worker apenas com upgrade de RAM ou gate de memória satisfeito.

CPU offload não é prioridade: CPU e iGPU disputam a mesma DDR. Mais ranks e
PCTree também permanecem posteriores ao break-even linear.

Se nenhuma expansão estiver disponível, manter:

- TP puro como default de performance;
- replay seguro como modo funcional/diagnóstico;
- direct commit legado opt-in e explicitamente não certificado.

## 12. Arquivos previstos

| Arquivo | Mudança |
|---|---|
| ds4.c | A/B por posição, localização de divergência, commit exato, telemetria, Shared TP batch e scheduler |
| ds4.h | opções econômicas e diagnósticas |
| ds4_cli.c | parsing, validação e log de startup |
| ds4_gpu.h | APIs SMALLN e K-slice compacto |
| ds4_vulkan.c | kernels SMALLN, dispatch, rollback e warm-up |
| vulkan/ds4_vk_stubs.c | remover stub K-slice rows |
| ds4_tp.h / ds4_tp.c | identidade de feature e commit batch exato |
| vk_shared_gate_up_swiglu_smalln.comp | Gate+Up+SwiGLU N=2..8 |
| vk_matvec_q8_0_kslice_smalln.comp | Down K-slice com input compacto |
| vk_matvec_q8_0_pair_smalln.comp | q_a + attn_kv |
| tests/test_tp_verify_protocol.c | EOS, cap, ordem, desconexão e commit |
| tests/test_kslice.c | Shared batch N=2..8 |
| tests/test_vulkan_parity.c | paridade dos kernels e estado batch |
| tests/test_vk_microbench.c | atribuição e A/B por N |
| Makefile | empacotamento e dependências dos shaders |

## 13. Resultado esperado

Ao fim do plano deve existir uma resposta objetiva para quatro perguntas:

1. o estado batch pode ser comprometido mantendo a sequência greedy exata?
2. qual combinação reduz pelo menos 57,7% do custo especulativo observado?
3. há alguma faixa de N/contexto com net_saved positivo?
4. o single-stream 2×780M é produto viável ou deve permanecer opt-in?

O plano termina com uma destas decisões:

- promover dSpark exato e não deficitário;
- ampliar para multi-sessão/dGPU/proposer alternativo;
- manter TP puro como default e documentar o no-go econômico.
