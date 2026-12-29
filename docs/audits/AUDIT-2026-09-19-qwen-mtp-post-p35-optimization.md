# Qwen MTP após P3.5: auditoria de otimização

Data da auditoria: 2026-09-19, conforme o ambiente da sessão. Os nomes dos
handoffs e artefatos rotulados 2026-09-20 foram preservados.

**O ganho atual não demonstra um limite do MTP. Demonstra o limite de um
executor otimizado principalmente para duas linhas, com diferenças importantes
entre single-node e EP e um predictor ainda parcialmente controlado pela CPU.**
Há trabalho concreto para melhorar esse resultado. Um salto para 1,5× exige
reduzir substancialmente o verifier ou tornar K≥2 economicamente viável;
ajustes de aceitação, AUTO e head do predictor, isoladamente, não bastam.

**WMMA cabe na investigação**, principalmente no prime batelado e, como
experimento separado, na atenção do predictor agrupando heads GQA. Não há
evidência de que habilitar os kernels WMMA existentes no verifier M=2 produza
ganho. A seção 8 especifica onde testar, a refatoração necessária e os contratos
numéricos diferentes de target e predictor.

## 1. Escopo e autoridade

Revisão de `plan_mtp.md`, do
[handoff final P3.4/P3.5](../handoffs/HANDOFF-2026-09-20-qwen-mtp-p34-p35.md),
handoffs intermediários, fontes atuais do executor/predictor/Vulkan, shaders,
runners, logs arquivados, ds4/Metal e checkout local do llama.cpp.
**Não executei nova inferência GPU/EP e não modifiquei runtime, pesos ou defaults.**
Os resultados de desempenho abaixo são reanálises de medições existentes;
economias propostas são hipóteses com critérios de validação, não ganhos medidos.

O worktree contém muitas alterações anteriores. Referências de código e hashes
referem-se ao estado local auditado, não somente ao commit Git.

| Arquivo atual | SHA-256, prefixo |
|---|---|
| `ds4` | `2fda7e66672d85e6` |
| `ds4.c` | `d4e8ee1d1b3cbb73` |
| `ds4_vulkan.c` | `2563d3f7ed7e995b` |
| `ds4.h` | `4fab0d90daa99232` |
| `ds4_cli.c` | `520d1148d0d8330a` |

A matriz EP P3.4 usou `b5bca3b36a098a11…`, anterior ao AUTO final.
Não apresento aquela matriz como medição de AUTO no binário atual.
Os logs finais single-node de AUTO são **`p35v3-*`**; `p35-*-auto-r*`
inclui políticas anteriores e não deve ser misturado com a versão final.

Entregáveis verificáveis:

- [Script de reanálise](artifacts/qwen-mtp-post-p35/recheck.py), Python sem dependências.
- [Resultados completos e hashes dos inputs](artifacts/qwen-mtp-post-p35/recheck.json).
- O script valida a partição dos tempos GPU em cada relatório e reproduz um
  contraexemplo sintético da política AUTO, identificado como sintético.

```bash
python3 docs/audits/artifacts/qwen-mtp-post-p35/recheck.py > /tmp/mtp-post-p35.json
```

As principais melhorias anteriores estão presentes e devem ser preservadas:
OFF sem prime, prime/repair cache-only, bancos de estado sem replay,
TM=2 em várias projeções, shared batelado single-node, head compacto,
redução MoE do predictor em GPU e uma troca FFN por camada no EP.
Esta auditoria não recomenda reimplementar esses marcos.

## 2. Correções necessárias na interpretação do handoff

### 2.1 O breakdown soma ranges aninhados e atribui operações às famílias erradas

`vf_head_mv` está **dentro de** `vf_head`. Somá-los duplica aproximadamente
5,3 ms. Além disso, `vf_dense1` inclui o frontend GDN, e `vf_attn` inclui
recorrência/ssm_out GDN e projeções QSA: não são, respectivamente, somente HC
e somente atenção QSA.

Reanálise de `p35-gputs-{coding,2k,8k}.log`, em
`docs/handoffs/artifacts/qwen-mtp-p01-20260920/`. Médias por relatório de verify,
excluindo relatórios de prefill; ranges superiores mutuamente exclusivos:

| Range GPU | coding | 2k | 8k |
|---|---:|---:|---:|
| `vf_moe` | 43,506 | 43,644 | 43,597 |
| `vf_dense1` | 21,527 | 21,532 | 21,453 |
| `vf_attn` | 19,277 | 22,137 | 23,162 |
| `vf_dense2` | 5,594 | 5,585 | 5,575 |
| `vf_head`, incluindo `vf_head_mv` | 5,297 | 5,309 | 5,350 |
| `vf_ple` | 0,685 | 0,685 | 0,674 |
| demais ranges superiores | 0,211 | 0,213 | 0,218 |
| **TOTAL GPU, ms** | **96,099** | **99,105** | **100,029** |
| relatórios de verify | 68 | 22 | 12 |

O script original `qwen-mtp-p35-20260920/analyze_gpu_profile.py` também soma
todos os ranges, incluindo filhos, em `table_ms`. Seus percentuais não são
uma partição do tempo total. O script desta auditoria mantém filhos separados
e verifica a soma dos pais contra `TOTAL GPU_ms`, tolerando só arredondamento.

Leitura mais útil dos filhos, no coding, **sem adicioná-los à tabela acima**:

| Operações | GPU ms/banda, aproximadamente | Implicação |
|---|---:|---|
| GDN QKV + control + ssm_out | 9,97 + 5,49 + 5,87 = **21,32** | bloco importante omitido da conclusão do handoff |
| GDN recurrence | **4,22** | dependência temporal real; preservar bancos/prefixos |
| HC down/up/norm/low/tail | **11,11** | não os 27 ms atribuídos a HC |
| routed down IQ4 | **17,5** | maior folha individual; o pair gate/up não a otimiza |
| routed gate/up IQ2/IQ3 | **16,1** | oportunidade depende de reuse e custo de dispatch |
| routed router | **4,65** | não confundir com tempo da seleção isolada |
| QSA projection prepass | **5,92** | projeções distintas de atenção/seleção |
| QSA attention | **0,42 / 2,66 / 2,70** | coding / 2k / 8k |
| QSA selector | **0,22 / 0,79 / 1,93** | cresce com contexto; não é zero |

`batch_gdn_control_attn_gate*` é filho de control; `batch_hc_attn_q8_down`
é filho de HC down; `batch_qsa_consumer` é filho de attention. Não somar.
Algumas projeções diferidas não estão completamente cobertas pelos marcadores
locais `batch_qsa_out`; seus ~0,06 ms não representam todo o output projection.

### 2.2 Os dados não isolam causalidade de contexto nem transporte

- Coding tem **94 tokens de prompt**, não 4k de contexto ocupado; 4096 é a
  capacidade configurada. Os outros prompts têm 2025 e 8024 tokens.
- São workloads diferentes, não o mesmo prompt medido em vários comprimentos.
  Não é válido atribuir toda diferença de aceitação ao comprimento.
- O profile é **single-node**. O tempo host não atribuído não comprova espera
  EP/RDMA. Há recording, execução GPU, espera, readbacks, I/O e instrumentação.
- O ciclo EP completo cresce de **105,56 para 121,01 ms**, ~14,6%; não permanece
  em 105–110 ms. Parte é cold start diluído em só 14 ciclos no 8k.
- Sem o primeiro ciclo, os drafts EP são **4,61 / 8,92 / 9,03 ms**. Logo, o
  aumento 2k→8k do draft médio integral é sobretudo sensível ao cold start;
  ainda falta um profile próprio do predictor para explicar o custo longo.
- No AUTO final single-node, `-n128` produziu **38 tokens em 2k e 20 em 8k**,
  por EOG. No EP P3.4 foram 128 e 22. Não são 128 tokens efetivos em todos os casos.

### 2.3 Prime menor não significa custo amortizado

O EP 2k ganha só 1,018× em geração, mas paga **+1,659 s de TTFT**.
A economia de decode é aproximadamente 1,135 ms/token: extrapolando essas
taxas constantes, a escala para amortizar esse delta de TTFT é **~1462 tokens**.
É uma aproximação, pois a taxa de geração também inclui o primeiro ciclo.
Usando apenas o delta de prefill (+1,454 s), sem essa sobreposição,
o cruzamento estimado de tempo total fica em **~1281 tokens**.
A execução observada emitiu 128; as taxas podem mudar em saídas maiores.

Usando `prefill_s + generated / generation_tps`, o tempo de processamento
da requisição 2k é aproximadamente **39,76 s OFF / 41,07 s ON**.
No coding é 10,07 / 9,01 s; no 8k, 134,74 / 141,71 s. Excluem carga do
modelo e usam taxas arredondadas; não somar TTFT novamente à geração, pois
isso contaria o primeiro ciclo duas vezes.

`prime_ms`/`prime_steps` são contadores acumulados: incluem chamadas de repair
durante a geração. Não são um cronômetro exclusivo de prime inicial; por
exemplo, coding registra 155 passos para prompt de 94. Instrumentar startup
e repair separadamente. P3.4 foi uma melhoria real; a declaração de que prime
deixou de ser bloqueador de produto é ampla demais.

## 3. Quanto falta para um ganho material

Definições: K = número de drafts; M = K+1 linhas verificadas;
E[c] = tokens efetivamente emitidos por ciclo; C = custo total do ciclo;
T₀ = custo por token do OFF puro.

```text
speedup de decode ≈ E[c] × T₀ / C
C máximo para speedup S = E[c] × T₀ / S
K novo só melhora se C_novo / E[c]_novo < C_atual / E[c]_atual
```

EP P3.4, incluindo o primeiro ciclo e terminal truncado. As campanhas citadas
usam geração greedy (`temp=0`, seed 42); não são evidência de ganho ou
equivalência de distribuição em sampling estocástico:

| Workload | OFF t/s | ON t/s | E[c] | C ms | Ganho |
|---|---:|---:|---:|---:|---:|
| coding | 15,91 | 18,37 | 1,939 | 105,56 | 1,155× |
| 2k | 15,84 | 16,13 | 1,803 | 111,74 | 1,018× |
| 8k | 15,33 | 12,98 | 1,571 | 121,01 | 0,847× |

O ganho histórico de 1,191× do P5 usava OFF com
`DS4_MTP_SPEC_DISABLE=1`, anterior à correção do teacher forcing no OFF.
O controle puro mais recente sustenta ~15,5% nesse coding; não trato aquele
19,1% como limite físico nem como comparação final limpa.

Orçamento de **redução de C**, em ms, mantendo a aceitação e o OFF medidos:

| Workload | para 1,30× | para 1,50× | para 2,00× |
|---|---:|---:|---:|
| coding | **11,79** | **24,29** | **44,61** |
| 2k | 24,19 | 35,87 | 54,84 |
| 8k | 42,16 | 52,68 | 69,76 |

Para coding, aceitação perfeita E[c]=2 com C fixo daria **1,191×**.
Zerar todos os custos fora do verifier, mantendo E[c], daria apenas
**1,245×**. São limites condicionais otimistas, não previsões: eliminam até
overheads obrigatórios. Demonstram por que só melhorar o predictor ou AUTO
não entrega 1,5×. No 8k, esse segundo limite ainda seria **0,956×**.

Se uma otimização também acelera o OFF, recalcular T₀. Publicar tanto o
ganho absoluto quanto a relação com o **melhor OFF contemporâneo**; não
reivindicar vantagem MTP usando um OFF deliberadamente desatualizado.

## 4. Verifier: achados e mudanças propostas

### R1 — Unificar a execução pequena por modo e tamanho — REFATORAÇÃO

**Evidência:** em `ds4_vulkan.c`, seletores Q8 HC, Q5×Q8_K,
Q6×Q8_K, Q6×F32 e Q4 head exigem `n_tok == 2` para os kernels dedicados
(linhas ~3074, 3651, 3894, 4203, 4333). Funções de alto nível também limitam
TM=2. A banda é layer-major, mas M≥3 perde reutilização nas projeções.

O sweep histórico P5 mostra E[c]=2,612 / 3,048 / 3,556 para K=2/3/4;
verify cresce para 182,23 / 235,03 / 293,29 ms. Isso mede o executor antigo
nessas formas. Bancos, repair e kernels também diferem da configuração final.
**Não é uma rejeição definitiva de K≥2 nem um sweep comparável pós-P3.5.**

Implementação proposta:

1. Criar plano de execução resolvido uma vez por shape/mode/quantização,
   com kernel efetivo, strides, buffers e eligibility explícitos.
2. Primeiro, compor TM=2 + tail M=1 para M=3 e pares para M=4/5 nas operações
   independentes. Comparar com kernel TM=3/4 nativo quando reuse justificar.
3. Manter recorrência GDN, máscaras causais e captura de bancos na ordem
   temporal; só as projeções independentes podem ser partidas livremente.
4. Head, HC, QKV, control, ssm_out, shared e QSA devem expor a mesma política
   small-M em single e EP. Não depender de combinações silenciosas de envs.
5. Qualificar cada M e cada prefixo aceito antes do novo sweep de K.

Critério econômico: com E[c]=2,612 **histórico**, K=2 precisaria de
C<142,2 ms para superar o coding K=1 atual, ou C<109,5 ms para 1,5× contra
15,91 t/s. São alvos para dimensionamento, não aceitação futura garantida.
TM=2+tail pode corrigir o degrau e ainda não alcançar esses custos.

### R2 — Completar head/shared EP — REFATORAÇÃO LOCALIZADA

**Evidência:** `qwen_vulkan_executor_eval_verify_band`, `ds4.c:75170`, entra
primeiro em `qwen_vulkan_moe_verify_rows` quando TP está ativo. Essa função
(`ds4.c:64560`) chama o MoE completo por linha e só depois faz a troca única.
O shared batelado de `pol->share` fica no ramo single-node.

No head (`ds4.c:75472`), single usa
`qwen_vulkan_gdn_matvec_head_tm2_tensor`; EP percorre linhas e chama
`qwen_vulkan_gdn_matvec_tensor(..., 1, ...)`, mesmo sob `full-exact`.

Passos:

1. Separar produtor routed local e shared local/split do transporte;
   aplicar shared batelado à partição negociada no EP, preservando a ordem
   de combinação e exatamente uma troca FFN por camada.
2. Executar TM=2 no head de vocabulário parcial. Usar scratch
   `[M, vocab_local]` ou stride explícito: o buffer atual tem stride de
   vocabulário completo, portanto não basta trocar o nome da função.
3. Fazer argmax local com desempate por ID e merge global idênticos;
   retornar pares `(id, valor)` sem readback do vocabulário completo.
4. Medir separadamente GPU local, espera peer e transporte. Não transferir
   os 43,5 ms do profile single para EP como orçamento de economia.

**Lacuna adicional de configuração:** o manifesto EP P3.4 não inclui
`DS4_QWEN_Q6_F32_TM2=1`; o runner single inclui. O seletor exige opt-in e
os logs EP não anunciam esse caminho. Fazer A/B dessa flag no EP após
qualificação, antes de atribuir a diferença restante ao hardware.

### R3 — Revisitar routed MoE com outra hipótese — REFATORAÇÃO DE KERNELS

O experimento union/pair foi realmente neutro/negativo: +1,5 ms/ciclo no
[handoff](../handoffs/HANDOFF-2026-09-19-qwen-mtp-state-banks-pairbatch.md).
Não recomendo promovê-lo nem repeti-lo sem mudar a hipótese.

Mas `qwen_vulkan_moe_routed_pair_batch` (`ds4.c:64353`) otimiza **gate/up**;
o próprio código mantém **down M=1 por linha**. O down IQ4 custa ~17,5 ms
por banda no profile atual. A conclusão de que experts repetidos estavam
em L2 é uma explicação plausível do resultado, não uma medição de tráfego
ou prova de que todo batching é inútil.

Próximos experimentos delimitados:

- IQ4 down com duas ativações diferentes do mesmo expert e a mesma
  ordem de blocos/reduções por token; preservar índices token/slot.
- Gate/up fundidos em um produtor selected/pair, reduzindo launches e
  reutilizando ativação, em vez de acrescentar mais dispatches ao union.
- Lista de trabalho que combina experts exclusivos e repetidos sem lançar
  muitos grupos sentinela vazios; medir custo integral do scheduler.
- Capturar histograma de m_e por expert e custo por família no **EP real**.
  O histograma single não determina reuse dentro de cada rank.

Gate: usar ativações/seleções capturadas, comparar ambos com caches em
condições equivalentes, incluir union/quantização/scatter/barreiras e exigir
ganho no ciclo. Se o teto ideal do componente não fecha orçamento relevante,
não investir em outro kernel complexo. Evitar cache expandido de todos os
experts sem orçamento explícito de memória e medida de tráfego.

### R4 — PLE fora do caminho crítico — REFATORAÇÃO CONDICIONAL

`vf_ple` (~0,7 ms GPU) não cobre o preparo host. O primeiro profile coding
tem `vf_prep=8,30 ms`, quase todo `vf_pleprep`; os dois ranges são aninhados.
`qwen_vulkan_ple_prepare_batch` é síncrono antes de `begin_commands`
(`ds4.c:74753`). Experimentos de sidecar descomprimido, fadvise e mais
threads já foram negativos: não repeti-los como se fossem ideias novas.

A nova hipótese é sobreposição **de leitura/preparo**, com slots imutáveis
por ciclo: iniciar o que já é conhecido para b durante o draft e preparar
o restante quando os candidatos existirem. Separar chaves que dependem
do prefixo/candidatos; não publicar metadados antes do commit. Medir hit,
cancelamento e tempo exposto. Só implementar se tracing mostrar parcela
significativa não escondida; não prometer eliminar todo o preparo, pois
as linhas dos drafts dependem dos drafts.

## 5. Predictor: o caminho device ainda está incompleto

### R5 — Draft inteiramente em GPU até o ID — REFATORAÇÃO

`mtp_gpu_moe` (`ds4.c:69767`) ainda faz:

1. Router GPU → leitura de logits → top-10/softmax na CPU.
2. Loop de dez experts com gate/up/SwiGLU/down separados.
3. Submit → leitura do scalar shared → sigmoid CPU → upload de pesos.
4. Redução GPU; depois o draft lê logits do head e faz argmax CPU
   (`qwen_mtp_session_draft_ex`, `ds4.c:70936`).

`DS4_QWEN_MTP_MOE_DEVICE=1` elimina as dez leituras de outputs, mas não
essas fronteiras. Com head compacto ainda são 49.197 floats (~192 KiB)
de logits lidos por proposta. Há também alocações host a cada passo.

Plano: buffers persistentes; router/top-k/softmax device com a semântica
específica do predictor; kernels selected Q8 por endereços de expert;
sigmoid/redução GPU; argmax compacto GPU com mapeamento para ID global.
Não reutilizar cegamente o router do target: normalização e desempate
precisam corresponder ao contrato do predictor. O primeiro marco pode
ser só argmax e scalar device, medindo cada submit removido.

Ganhos do predictor têm teto baixo no coding (~4,61 ms steady no EP),
mas se multiplicam com K e são mais relevantes no contexto longo.
O objetivo arquitetural é um fluxo sem decisões CPU internas por draft;
o ganho deve ser medido, não inferido só de bytes de readback.

### R6 — Atenção/selector próprios do predictor — REFATORAÇÃO

`mtp_gpu_qsa` (`ds4.c:69622`) usa cache F32, o selector model raw-cell e
`ds4_gpu_qwen_attention_indexed_tensor`. Este seleciona
`vk_qwen_attention_indexed.comp`: o próprio shader se descreve como
ponte de correção. Há uma wave por head, loops sobre células e softmax,
sem o caminho compact/gather/GQA usado nas variantes otimizadas do target.

O selector recalcula mean-pool, norma e RoPE das chaves de todos os blocos
em cada proposta (`ds4_vulkan.c:10620`, `vk_qwen_qsa_select.comp`).

Passos, em ordem:

1. Adicionar ranges de predictor: projeções, score, top-k, gather, consumer,
   FFN, head e submits; medir no mesmo prefixo em 128/2k/8k.
2. Consumer GQA/tiled que compartilhe K/V entre heads, primeiro mantendo
   F32 e a lista/ordem atual como referência. Comparar com WMMA da seção 8.
3. Cachear transformação dos blocos completos do indexer; recalcular só
   o bloco aberto. Invalidar desde o bloco atingido por repair/rollback.
   Não cachear scores, que dependem da query nova.
4. Mudanças F16/BF16 ou aproximação do predictor constituem outro candidato:
   avaliar erro, aceitação por posição, E[c] e throughput com target intacto.

O profile do **target** não serve para descartar o selector/consumer do
**predictor**. Ainda não há medição suficiente para dizer qual deles domina
os ~9 ms steady de draft longo.

### R7 — Batelar prime cache-only — REFATORAÇÃO, prioridade de TTFT

P3.4 tornou esta tarefa mais simples do que o plano anterior sugeria.
`mtp_gpu_prime_step` (`ds4.c:69920`) recebe residual **do target** e token,
produz K/V/index_raw, sem consumir atenção ou output do passo anterior.
Com residuais e tokens disponíveis, essas linhas são independentes.
Não é necessário construir um transformer predictor batelado completo
com MoE e atenção para batelar este prime.

Criar `prime_cache_rows` por chunk: embedding/enorm/hnorm → eh_proj →
HC mix → K/V/index projection → norma/RoPE/scatter por posição. Preservar
o deslocamento residual-token e a carry na fronteira de chunks.
Manter repair pequeno especializado; usar batch no prime longo.

Duas oportunidades complementares: a projeção W_h é repetida por quatro
streams HC e pode compartilhar pesos; o mixer atual calcula inject que
o prime cache-only não consome. Remover esse output morto é ajuste local,
mas não substitui o batch. WMMA deve ser um backend opcional dessa API,
comparado com batch exato, não sua única implementação.

### R8 — Tratar shortlist como política de qualidade — REFATORAÇÃO LOCALIZADA

`qwen_mtp_head_compact_prepare` (`ds4.c:70863`) interpreta TOPK=47149 como
**IDs 0..47148**, mais os últimos 2048 IDs do vocabulário. Não são os 47 mil
tokens mais prováveis nem uma lista escolhida por frequência ou pelo prompt.

Essa economia é válida para propostas, com target intacto, mas cria exclusão
estrutural de tokens. Medir por idioma/tarefa: cobertura dos próximos tokens
do target, argmax do predictor completo fora da lista, aceitação compacta
versus completa, posição do primeiro erro recursivo. Não atribuir toda
perda de E[c] à profundidade/qualidade intrínseca do modelo antes desse teste.

Se houver perdas relevantes, usar IDs escolhidos offline em corpus separado,
união com tokens do prompt e especiais, ou shortlist adaptada à tarefa.
Contabilizar montagem/upload e não selecionar com conhecimento dos tokens
futuros do benchmark. Requantizar esse head pode ser uma melhoria posterior;
não é o principal orçamento para ganhar 24 ms/ciclo no coding.

## 6. AUTO evita alguns custos, mas não demonstra ganho nem limite de regressão

Achados em `ds4.c:70235`, `70469–70570`, `70621`:

- A janela efetiva é **12**, embora comentário/handoff digam 8.
- O contrafactual OFF é estimado como `verify_ms / M × 1,25`. Otimizar
  somente verify reduz essa estimativa mesmo que o custo OFF não mude.
  O fator não é transportável automaticamente entre kernels/modos/K.
- A regra `trend` não exige que a janela seja pior que OFF: basta estar
  10% acima da média cumulativa. Pode desligar um MTP ainda lucrativo.
- O script reproduz isso com V=80 ms, c=2, ciclos C=84 ms e depois C=98 ms:
  no ciclo 42 há fallback com **cum=43,88, janela=48,42, target=50 ms/token**.
  É um contraexemplo sintético da regra, não uma regressão observada em GPU.
- `qwen_mtp_session_reset` não limpa `auto_fallback`, gate ou histórico AUTO.
  Definir se a política é por objeto ou por nova sequência; hoje um prompt
  longo seguido de reset/novo prompt pode herdar fallback permanente.
- O gate de prompt >4096 cobre workloads lucrativos e deficitários
  indistintamente. É uma regra conservadora de desligamento, não adaptação
  capaz de tornar contexto longo mais rápido.
- A validação final reportada é single-node e curta. Não sustenta afirmar
  um limite universal de ~2% de perda nem que AUTO já foi validado no EP.

**R9 — REFATORAÇÃO DA POLÍTICA:** separar estado de lucratividade do estado
transacional; reset por época/seq; estimador OFF calibrado por hardware,
modo, contexto e tier; margem/histerese em relação ao contrafactual e não
somente tendência interna; contabilizar startup na decisão de produto.
Não inserir sondas M=1/M=2 sem antes qualificar as transições: o próprio
handoff registra diferenças em near ties. Forçar sequências de alternância
nos testes, inclusive EOG e rollback, e comparar continuação longa.

Enquanto isso, manter AUTO como mitigação opcional. Corrigir suas falsas
decisões pode recuperar desempenho perdido, mas não substitui R1–R7.

## 7. Lições concretas de ds4/Metal e llama.cpp

| Referência local inspecionada | O que aproveitar | Limite da comparação |
|---|---|---|
| `ds4.c:36958`, `metal_graph_eval_mtp_draft_from_hc` | projeção dos streams em batch e argmax device; readback de ID quando só ID é pedido | DeepSeek tem outro bloco, cache e normalização; não copiar semântica HC para Qwen |
| `ds4.c:38647`, `metal_graph_verify_suffix_tops_impl` | suffix layer-major, prefix capture e uma troca por camada | o Qwen já incorporou parte dessa arquitetura |
| `ds4_metal.m:40676`, `use_tiny_pair_mv` | classe de kernels para bandas até cinco tokens; gate/up juntos | ali pair é fusão gate/up, não prova de reuse de expert entre dois tokens |
| llama.cpp `common/speculative.cpp:1510–1558` | catch-up com batch de tokens e hidden states deslocados, não um decode por token | graph completo; o prime cache-only Qwen pode ser ainda mais enxuto |
| llama.cpp `src/models/qwen35moe.cpp:676–707` | MoE/shared/sigmoid representados no grafo, sem sigmoid host imposto pelo builder | Qwen3.5 não é este Qwen4Exp; placement real depende do backend |

Checkout local llama.cpp: `159b741427337a2e9a58b08121001545d66b5825`.
Estas são referências arquiteturais, não um benchmark comparativo nem uma
afirmação de que aquele engine obteria 2× neste modelo/hardware.

## 8. Onde WMMA cabe — e qual implementação investigar

O repositório já contém WMMA real, inclusive INT8 para projeções quantizadas.
O [dump de capacidades arquivado](../handoffs/artifacts/qwen-wmma-dominant-stage-20260907/post-reboot/current-runtime-final/coopmat.log)
expõe cooperative matrices 16×16×16, INT8/INT32 e FP16 com acumulador FP32.
Revalidar a capacidade no driver usado na campanha; não assumir suporte FP32
de entrada ou BF16 nativo a partir de suporte a acumulador FP32.

### 8.1 Classificação dos candidatos

| Local | Geometria aproveitável | Prioridade e mudança necessária |
|---|---|---|
| **Prime cache-only** | dezenas/centenas de linhas independentes; W_h também compartilha pesos entre 4 streams | **alta para TTFT; R7 + backend WMMA** |
| **Atenção do predictor** | 24 query heads / 2 KV heads: 12 queries compartilham K/V por grupo, mesmo com um token | **experimento prioritário após profile R6; novo kernel GQA/selected** |
| Projeções densas do verifier M=2..5 | poucas linhas compartilham a matriz | A/B contra TM=2+tail; WMMA é candidato, não escolha automática |
| Routed MoE do verifier | m_e≤M, frequentemente 1 ou 2 por expert | baixa prioridade para WMMA convencional; scheduler e kernels exatos pequenos primeiro |
| Head/MoE do predictor durante draft | M=1; passos de draft são recursivos | baixa prioridade para matriz convencional; device scheduling e argmax primeiro |
| Várias requisições simultâneas | linhas de sequências diferentes podem compartilhar pesos/expert | possível, mas **refatoração arquitetural de scheduler/serving**, fora da primeira etapa |

M=2 utiliza 2/16 das linhas de um tile convencional; M=3..5, 3/16..5/16.
Isso não prova derrota: throughput matricial, mapeamento transposto e custo
de decode podem compensar. Mas tile grande e head com muitas colunas não
criam linhas independentes inexistentes. Dez experts distintos têm dez
matrizes distintas; não equivalem a M=10 multiplicando a mesma matriz.
Da mesma forma, não se pode juntar propostas recursivas do predictor antes
de seus tokens/hidden states existirem.

O threshold IQ4 WMMA atual é **m_e≥8**, em `ds4_vulkan.c:6131`; o default
16 do handoff antigo foi reduzido depois. Uma banda K≤4 tem M≤5 e não
atinge esse threshold. Reduzi-lo por env não constitui especialização
MTP nem garante que o ramo usado pelo verifier chegue ao produtor WMMA.

### 8.2 Prime: o experimento mais direto

Depois da API R7, testar M=16/32/64/128 e tails reais, em eh_proj, HC e
K/V. Comparar **prime inteiro**, incluindo pack, cache de pesos, upload e
scatter, e depois TTFT. Não calcular head nem MoE no prime para preencher
tiles: P3.4 demonstrou que esse trabalho é desnecessário.

Há uma distinção numérica essencial: as projeções Q8_0 atuais do predictor
usam **ativação F32**; o shader
`vk_qwen_int8_wmma_fused_q8.comp` usa ativação **Q8_0 quantizada**.
Reutilizá-lo não é substituição bit-exact. FP16 WMMA também arredonda dados.
Separar dois marcos: batch com contrato atual, e predictor WMMA aproximado
com avaliação de aceitação. O target permanece exato nos dois casos.

### 8.3 Atenção: preencher o tile com heads GQA

O predictor usa H=24, Hkv=2, D=256. Para cada KV, as 12 queries de heads
distintos usam a mesma lista selected. Mapear essas queries nas linhas do
tile WMMA permite ocupação útil de 12/16 mesmo em M=1. Em verify M=2,
seleções/causalidade podem diferir por token: preservar máscara por linha,
ou usar tiles por token; uma união sem máscara altera a atenção.

**REFATORAÇÃO DE KERNEL:** gather dos selected K/V com reuse entre heads,
QK e PV em tiles, softmax estável, orçamento explícito de LDS/VGPR e saída
por head. Comparar primeiro com consumer GQA F32 e com o bridge atual do
predictor. FP16 Q/K/V/probabilidades podem alterar o draft: medir aceitação
e throughput, incluindo repair. Não promover a mesma mudança no target
com base apenas nessa validação do predictor.

Não reutilizar automaticamente `vk_qwen_attention_wmma_dense.comp`.
O [experimento arquivado](../handoffs/HANDOFF-2026-09-12-qwen-attention-wmma-dense.md)
foi **1,34× mais lento**, com 256 VGPR, ~27 KiB LDS e uma subgroup/SIMD.
Ele agrupa tokens por query head, é dense e limitado ao prefixo ≤2051;
o candidato acima agrupa heads que compartilham KV e precisa suportar
selected sparse. A hipótese só é nova se corrigir geometria/ocupação e
custo de staging — trocar o switch do kernel negativo não atende isso.

### 8.4 Verifier: preservar o contrato inteiro onde for possível

Nas projeções Q5/Q6/IQ4 com ativação já quantizada, INT8×INT8→INT32 pode
preservar dots inteiros, escalas por bloco e epílogo F32. Ainda é necessário
preservar ordem de acumulação, correção affine e quantização de ativação;
INT32 exato no tile não garante output final bit-exact.

Existem referências positivas no prefill, como Q6 ssm_out e IQ4 transient.
Elas não medem M=2. Para M=2..5 comparar: kernel atual, TM=2+tail, tile
especializado e WMMA; mesmos bytes, shapes e resíduos, com todos os custos
de preparação. Onde WMMA requer nova precisão do target, tratar como
mudança do contrato numérico, não otimização automaticamente qualificável.

**Gate WMMA:** ISA final com `v_wmma_*`, tempo GPU integral menor, ausência
de spill/ocupação destrutiva, memória aceitável, paridade exigida para target
ou aceitação preservada para predictor, e ganho no ciclo/TTFT relevante.
Não usar FLOPS teóricos ou tempo de matmul com pesos pré-convertidos como
evidência suficiente de ganho de produto.

## 9. Sequência recomendada de implementação

Os limiares a seguir são metas propostas para a próxima campanha, não
requisitos já satisfeitos nem promessa de speedup.

| Ordem | Entrega | Tipo | Evidência para avançar |
|---|---|---|---|
| P0 | corrigir árvore do profiler, manifests de tier/flags, counters startup/repair e logs por shape | ajuste local de instrumentação | GPU soma ao TOTAL; OFF puro e configuração reproduzíveis |
| P1 | qualificar Q6_F32_TM2 EP, head EP batelado, shared EP batelado | local + **R2** | paridade por rank/prefixo e redução medida do ciclo EP |
| P2a | router/shared scalar/argmax device, buffers persistentes | **R5** | menos submits/readbacks; tokens greedy target iguais; menor draft completo |
| P2b | prime cache-only em batch; então A/B WMMA do prime | **R7** | alvo: ≥2× no prime longo, TTFT menor sem perder aceitação; comparar tails/chunks |
| P3 | small-M uniforme M=2..5 e novo sweep K | **R1** | M≥3 realmente usa kernels novos; C/E[c] menor que K=1 |
| P4 | profile predictor, GQA consumer e cache de indexer; WMMA GQA como candidato | **R6** | reduzir draft longo com custo/aceitação completos |
| P5 | IQ4 down pair e gate/up fused com scheduler enxuto | **R3** | ganho integral, não apenas leaf; preservar o caminho negativo como controle |
| P6 | shortlist por cobertura e política de lucratividade | **R8/R9** | melhora em corpus reservado; AUTO não desliga casos lucrativos de teste |
| Condicional | sobrepor PLE; otimizar espera EP só se tracing atribuir custo | **R4 / transporte** | tempo exposto relevante e ganho wall mensurável |

P2b pode anteceder P2a quando a prioridade de produto for TTFT. R6 deve
começar pela instrumentação logo em P0; sua implementação depende do que
essa medição mostrar. WMMA não deve atrasar os consertos de dispatch EP.

**Marco de ganho moderado:** ≥1,30× de decode em coding, reproduzível,
contra OFF puro atual, e melhora de tempo total em saídas que o produto usa.
**Marco ambicioso:** ≥1,50× em coding exige fechar o orçamento da seção 3
ou demonstrar outra combinação de K/E[c]/C. Se P1/P2 só entregarem poucos
ms, o trabalho necessário é R1/R3/R6, não declarar 20% como teto.

## 10. Campanha de validação e critérios de encerramento

1. **Paridade por transformação:** capturar inputs reais de camadas; M=2..5;
   todos os prefixos, aceitação/rejeição/EOG, fronteiras de chunk e contexto;
   GDN/conv/PLE/KV/R/argmax e continuação depois do commit. EP deve provar
   equivalência em ambos os ranks e manter 48 gates por ciclo, zero no draft.
2. **Predictor:** distinguir transformações exatas e aproximadas. Para estas,
   guardar erro numérico, top-ID/margem e curva de aceitação por profundidade;
   um draft diferente pode ser válido, mas só é útil se reduz C/E[c].
3. **Desempenho:** pelo menos cinco pares alternados OFF/ON para triagem
   comparável, expandindo amostra se variância impedir conclusão; mesmos
   pesos, prompt, clocks/estado térmico, backend, split e limites. Separar
   coleta de profiling da autoridade sem profiling e registrar stdout/logging.
4. **Matriz:** coding curto e coding longo, prosa/instrução em idiomas
   diferentes, repetição/copiar, 128/2k/8k de contexto realmente ocupado;
   saídas curtas e longas. Registrar tokens reais e EOG; não forçar ignorar
   stop para fazer a célula de produto parecer melhor. Usar prefixos fixos
   teacher-forced separadamente para comparar custo por shape.
5. **Contabilidade:** T₀, D(K), V(M), repair, commit, preparo host, espera
   device/peer, C, E[c], TTFT, total request, cold/warm e percentis.
   Publicar também Σms/Σtokens; não usar média de razões de ciclos.
6. **Reprodutibilidade:** hash de binário/fontes/SPIR-V e modelo, kernels
   efetivos por família/M/rank, flags, manifests e dados brutos com parser.
   Um nome `full-exact` não comprova quais caminhos foram executados.
7. **Promoção:** aprovação funcional mais melhora integral na métrica alvo;
   regressões em outras classes precisam de dispatch/política demonstrados,
   não apenas de um gate conservador que desliga toda classe de contexto.

O caminho de maior probabilidade é fechar as lacunas EP e de device execution,
batelar o prime e completar a família small-M. O maior salto continua dependendo
do custo do verifier. WMMA merece experimentos dirigidos ao prime e ao reuse
GQA; seus resultados devem competir com kernels especializados e ser julgados
pelo tempo total, não pela presença da instrução matricial.
