# Auditoria pós-plano — Qwen3.8/4Exp Vulkan

Data: 2026-09-02

Escopo: `plan_qwen.md`, executor Qwen Vulkan, shaders, testes, scripts e
artefatos de medição produzidos em 2026-09-02.

Natureza: auditoria de código e das evidências existentes; nenhum caminho de
execução foi alterado nesta etapa.

## Veredito executivo

Houve ganho real e uma parte importante do antigo conjunto de flags já foi
promovida para o caminho padrão. O binário atual mediu aproximadamente
`10,65–10,68 tok/s` no decode curto, com `~93,8 ms` somados nos estágios GPU e
`~95,5 ms` de espera da submissão no token perfilado.
Portanto, o trabalho não foi inútil.

O fechamento registrado no fim de `plan_qwen.md`, porém, é mais otimista que o
código e que as medições permitem afirmar:

1. O novo MoE fundido está no caminho de **batch/prefill**, mas não no caminho
   de **decode token a token**. O decode continua usando gate e up separados,
   SwiGLU separado, down separado e redução separada. MoE é o maior estágio do
   token (`~38,9 ms`, ou `~41%`).
2. O shader IQ2_XS chamado de `rows4` não implementa integer dot packed. O
   próprio shader deixa esse inner loop como trabalho futuro. IQ2 responde por
   `~16,7 ms` no perfil de decode.
3. A fase GDN não implementou a projeção multi-output descrita no plano. QKV,
   z, alpha e beta ainda são quatro chamadas consecutivas. GDN responde por
   `~30,9 ms`, ou `~33%` do token.
4. `PREFILL_AUTOTUNE` não é autotune de desempenho: é um seletor do maior chunk
   que cabe na estimativa de memória. O padrão ainda é apenas quatro tokens.
5. `MOE_ROWLISTS`, `OUTPUT_TILED` e `OUTPUT_ARGMAX` são experimentos rejeitados,
   divergentes ou inócuos no executor real. Eles não deveriam fazer parte de
   uma receita de “ligar tudo”.
6. A campanha final não cumpriu integralmente os critérios de baseline definidos
   no próprio plano: faltam artefato versionado, p50/p95, clocks/telemetria,
   inspeção de ISA/ocupação e uma execução controlada fora da política de baixa
   prioridade do desktop.

Em resumo: o problema principal não é simplesmente “há muitas flags”. O maior
problema é que o plano declarou concluídas otimizações que não chegaram ao hot
path de decode ou que ainda não contêm o mecanismo otimizado prometido.

## Resposta direta sobre o comando sugerido

```bash
env \
  DS4_QWEN_VULKAN_PREFILL_AUTOTUNE=1 \
  DS4_QWEN_VULKAN_GDN_Q6_Q8=1 \
  ./ds4 --vulkan -m MODELO -c 32768 --think --seed 42
```

Esse comando pode melhorar a ingestão do prompt, mas praticamente não trata o
decode que hoje custa cerca de 94–96 ms/token:

- `PREFILL_AUTOTUNE=1` troca o chunk inicial de 4 pelo maior entre
  `128/64/32/16/8/4/1` que passe na estimativa de memória. Não mede tempos e não
  compara alternativas (`ds4.c:53473-53564`).
- `GDN_Q6_Q8=1` só habilita a projeção Q6_K×Q8_K quando `n_tokens >= 2`, portanto
  atua no prefill, não no decode N=1 (`ds4.c:56401-56410`).
- `GDN_Q6_Q8_OUTPUT` é outra otimização, do `ssm_out`, e já está habilitada por
  padrão quando as dimensões permitem (`ds4.c:56413-56427`).

Adicionar as outras três flags não significa “forçar todas as otimizações”:

| Flag | Efeito real | Evidência | Decisão recomendada |
|---|---|---|---|
| `MOE_ROWLISTS=1` | Ativa uma variante expert-major somente com o valor exato `1` | Regressão de prefill de `4,21` para `2,89 tok/s`; MoE de aproximadamente `97` para `312 ms` | Retirar da interface de usuário; manter apenas em teste de desenvolvimento ou remover |
| `OUTPUT_TILED=1` | Só é elegível com `n_tokens >= 8` | O executor calcula apenas o último output, chamando o head com N=1; logo a flag é um no-op na inferência real. No microbench N=8 ela também regrediu (`35,870 ms` para `107,994/236,138 ms`) | Remover/quarentenar |
| `OUTPUT_ARGMAX=1` | Evita materializar logits F32 no greedy | Passou o fixture sintético, mas divergiu na geração autoregressiva e não reduziu o tempo do head (`~4,51 ms` contra `~4,48 ms`) | Quarentenar como diagnóstico até resolver a equivalência; não recomendar |

Não deve existir uma receita pública de “enable all”: esses experimentos não
são independentes, não são todos corretos e alguns nem alcançam o caminho que
o usuário está executando.

## O que já virou padrão de fato

O excesso aparente de variáveis mistura switches históricos, escapes de
diagnóstico, filtros de teste, traces e experimentos. Foram encontrados 92
nomes `DS4_QWEN_*` entre núcleo, scripts e testes, mas muitos já não são opt-in
de produção.

No início do backend Vulkan, o executor, matvec bridge, GDN bridge e PLE são
ativados incondicionalmente (`ds4.c:70089-70102`). Com o executor ativo, também
entram automaticamente:

- router MoE, HC, QSA e seleção QSA (`ds4.c:54057-54088`);
- experts MoE, shared expert, device router e device combine
  (`ds4.c:55003-55035`);
- modo de cache QSA `kv-bf16` (`ds4.c:52631-52668`);
- DP4 quando a GPU declara integer-dot4 (`ds4_vulkan.c:214-223`);
- variantes rows4 quando a capacidade de subgrupo necessária existe
  (`ds4_vulkan.c:225-231`);
- router paralelo em Wave32 (`ds4_vulkan.c:233-242`);
- GDN `ssm_out` Q6_K×Q8_K (`ds4.c:56413-56427`);
- MoE fused gate/up e fused down dentro do helper de **batch**
  (`ds4_vulkan.c:3720-3775`);
- elisões de barreira consideradas seguras, com `=0` como escape.

Para esses casos, variáveis antigas como `...EXECUTOR=1`, `...QSA=1`,
`...QSA_SELECT=1`, `...MOE_EXPERTS=1` e `...MOE_DEVICE_ROUTER=1` são resíduos
de compatibilidade/teste. Scripts e testes ainda as exportam, alimentando a
impressão incorreta de que são necessárias.

## Estado medido do hot path

O perfil final disponível em `/tmp/qwen-final-profile-current-20260902.log`
registra cerca de `93,8 ms` somados por estágio GPU, `95,5 ms` de espera da
submissão e `10,65 tok/s`. O smoke limpo registra `10,68 tok/s`. A composição
aproximada é:

| Estágio | Tempo/token | Fração |
|---|---:|---:|
| MoE roteado + shared | `38,86 ms` | `41,4%` |
| GDN | `30,91 ms` | `33,0%` |
| HC FFN | `5,76 ms` | `6,1%` |
| HC attention | `5,72 ms` | `6,1%` |
| QSA projections | `4,89 ms` | `5,2%` |
| output/logits | `4,47 ms` | `4,8%` |
| QSA restante e demais estágios | `~3,2 ms` | `~3,4%` |

Os kernels individuais mais caros confirmam o mesmo diagnóstico:

| Kernel/família | Chamadas | Total aproximado |
|---|---:|---:|
| IQ2_XS selected rows4 (gate/up MoE) | 94 | `16,74 ms` |
| IQ4_NL selected rows4 (down MoE) | 48 | `13,20 ms` |
| Q5_K DP4 rows4 | 70 | `12,57 ms` |
| Q6_K DP4 rows4 | 36 | `8,05 ms` |
| recorrência GDN | 36 | `7,23 ms` |
| shared gate/up Q5 | 47 | `4,46 ms` |
| output head Q4_K | 1 | `~4,45 ms` |

Há `2254` dispatches e `1882` barreiras por token no perfil atual. A remoção
de barreiras reduziu a contagem em 16,5%, mas o A/B registrado mediu
`10,67 tok/s` no default e `10,76 tok/s` no controle conservador. Portanto,
essa alteração pode ser mantida por correção/equivalência, mas não pode ser
contabilizada como ganho demonstrado de throughput.

### O número “40% do esperado”

O repositório não contém uma baseline comparável que prove qual deve ser o
throughput esperado nesta GPU, modelo, quantização e política de potência.
Assim, não é possível validar a porcentagem em si nesta auditoria.

Se `10,7 tok/s` representam 40% do alvo, o alvo é aproximadamente
`26,7 tok/s`, ou `37,5 ms/token`. Isso exige eliminar cerca de 60% da latência
atual. Nenhuma flag isolada produzirá esse resultado; seria necessário melhorar
simultaneamente MoE, GDN e HC, além de reduzir tráfego e launches.

O sweep disponível mede leitura sequencial em aproximadamente `110 GB/s`, mas
IQ2 e IQ4 selected usam somente cerca de `20–24 GB/s`. Já o output head opera
em torno de `78 GB/s`. Isso indica bastante espaço nos kernels MoE, enquanto o
head está bem mais próximo de seu teto de memória e não é o primeiro alvo.

## Divergência crítica entre plano e implementação

### 1. MoE fundido não está no decode

O caminho token chama `qwen_moe_tensor()` a partir de
`qwen_vulkan_executor_eval_token()` (`ds4.c:60674`). Esse helper chega a
`qwen_vulkan_moe_experts()` (`ds4.c:58953`), que despacha gate e up
separadamente, depois SwiGLU, quantização, down e weighted sum
(`ds4.c:55478-55535`).

O helper que escolhe fused gate/up e fused down por padrão é
`ds4_gpu_qwen_moe_selected_batch_tensor()`
(`ds4_vulkan.c:3636-3783`). Ele é alcançado por
`ds4_gpu_qwen_moe_batch_tensor()` no caminho `qwen_vulkan_moe_batch()`, isto é,
no lote de prefill, não no loop normal de decode.

O histograma fecha a prova: no lote inicial aparecem os shaders fundidos; nos
tokens seguintes aparecem 94 chamadas IQ2 selected, 48 IQ4 selected, SwiGLU e
weighted sum legados.

Isso não significa que basta conectar o kernel fundido atual ao decode. Na
amostra N=1 disponível, a soma dos tiles fundidos ficou em aproximadamente
`39,2 ms`, contra cerca de `30,4 ms` da cadeia selected legada. O caminho
fundido precisa ser retunado para N=1 e promovido apenas por shape quando vencer
o A/B. A conclusão correta é “P2 parcial”, não “P2 concluído”.

### 2. IQ2 rows4 não é packed-dot

`vk_matvec_iq2_xs_q8_k_selected_rows4.comp` agrupa quatro outputs por wave,
mas seu inner loop ainda faz dequantização/multiplicação escalar. Diferentemente
dos shaders IQ3/IQ4, ele não usa `GL_EXT_integer_dot_product` nem
`dotPacked4x8EXT`; o comentário no shader registra o packed-dot como follow-up.

O mesmo vale para o shader IQ2 fused. Portanto “rows4” descreve o agrupamento
de linhas, não a utilização de DP4. Como gate/up IQ2 é o kernel isolado mais
caro do decode, essa é a lacuna de implementação com maior prioridade.

### 3. GDN multi-output não foi implementado

O plano propôs quantizar uma vez e despachar QKV/z/alpha/beta em uma única
família multi-output/BDA. O código reaproveita a ativação quantizada e remove
algumas barreiras, mas ainda chama quatro projeções consecutivas
(`ds4.c:57523-57537` no token e `ds4.c:57645-57656` no batch).

Isso melhora em relação a requantizar quatro vezes, mas não entrega o objetivo
de diminuir launches e reler a mesma ativação uma única vez. O perfil ainda
atribui cerca de 31 ms ao GDN.

### 4. Prefill continua parcialmente serial por token

O chunk maior não transforma todo o grafo em batch real. Dentro das camadas de
full attention, o executor ainda percorre os tokens do lote e chama o caminho
QSA por token (`ds4.c:60850-60866`). O seletor de chunk reduz overhead e ajuda
os trechos já batched, mas não resolve o teto arquitetural do prefill.

### 5. Head tiled nunca recebe N >= 8 no executor

O caminho de batch guarda somente `last_output` e chama o output head como um
matvec de um token (`ds4.c:60906-60928`); o token path também usa N=1
(`ds4.c:60710-60715`). O gate do shader tiled exige N>=8
(`ds4_vulkan.c:2548-2563`). Logo, o microbench exercitou uma forma que o
executor não produz.

## Rastreabilidade de `plan_qwen.md`

| Fase | Declaração final | Estado encontrado | Veredito |
|---|---|---|---|
| P0 — baseline/roofline | Fechada | Há profiler, sweep e logs, mas não há baseline versionada/CSV, p50/p95, clocks, ISA ou ocupação | Parcial |
| P1 — K-quants/output | Fechada | Q4/Q5/Q6 DP4 e rows4 estão ativos; output tiled e argmax foram corretamente rejeitados. Falta confirmar ISA gerada | Majoritariamente entregue |
| P2 — MoE fused/expert-major | Fechada | Fusão existe apenas no batch; decode continua legado; IQ2 packed-dot não existe; rowlists regride | Parcial e fechamento incorreto |
| P3 — GDN fused/multi-output | Fechada | Reuso de quantização e Q6×Q8 existem; quatro projeções permanecem separadas; variante de prefill ainda opt-in | Parcial |
| P4 — cooperative matrix | Fechada | Não implementada após análise/rejeição para os shapes atuais | Decisão aceitável, mas não entrega de otimização |
| P5 — QSA/indexer/long context | Fechada | QSA device-resident e cache BF16 existem; no contexto curto atenção é pequena; prefill QSA ainda serializa tokens | Parcial |
| P6 — hazards/barreiras | Fechada | Equivalência curta passou e a contagem caiu; A/B não demonstrou ganho de throughput | Correção fechada, ganho não provado |

O arquivo é um diário cronológico de mais de seis mil linhas, com snapshots
históricos e conclusões posteriores misturados. Ele não deve ser usado como
especificação do estado atual sem uma matriz de rastreabilidade como esta.

## Problemas de configuração e manutenção

### Semântica booleana inconsistente

As variáveis não compartilham um parser:

- `MOE_ROWLISTS` aceita apenas a string exata `1`;
- `OUTPUT_ARGMAX` também exige `1`;
- `OUTPUT_TILED=false` ativa o experimento, porque apenas o primeiro caractere
  `0` desliga;
- `PREFILL_AUTOTUNE=false` ativa o seletor, porque só a string exata `0`
  desliga;
- outros switches aceitam `0`, `false` e `off`;
- alguns escapes no-barrier interpretam valores desconhecidos como disable.

Isso torna A/Bs pouco reprodutíveis e permite ativação acidental. Deve existir
um único parser com `true/false`, `1/0`, `on/off`, erro explícito para valor
desconhecido e distinção entre “não definido” e override.

### Drift entre produção, testes e scripts

`tests/test_qwen4exp_vulkan_session.c` ainda exige flags de executor/QSA/select
que a produção ativa automaticamente. `scripts/qwen_profile.sh` também exporta
switches legados, e a documentação do profiler repete essa receita. Esse drift
mascara regressões de defaults: os testes provam “funciona quando forçado”, não
necessariamente “o comando simples escolhe a política correta”.

### Política de prioridade não controlada na medição final

O padrão aplica `nice=10`, I/O idle e pede prioridade global Vulkan baixa para
preservar o desktop (`ds4.c:52323-52344` e `vulkan/vk_setup.c:523-592`). Os logs
finais confirmam a fila low-priority. Essa é uma escolha legítima para uso
interativo, mas a baseline de desempenho deveria usar
`DS4_DESKTOP_FRIENDLY=0`, como a própria documentação do profiler orienta, e
comparar os dois modos.

Não há evidência suficiente para atribuir o déficit de 60% apenas à prioridade
da fila. Ela é uma variável não controlada, não uma causa já provada.

O ambiente completo também não foi preservado no log. Os perfis finais mostram
`prefill_cap=32`, embora o default no código seja 4, e não mostram a mensagem
do seletor automático. Isso é compatível com um
`DS4_QWEN_VULKAN_PREFILL_CHUNK=32` herdado, mas o valor não aparece no artefato.
Logo, nem o arquivo chamado de “clean” constitui prova reproduzível do comando
sem flags. A baseline nova deve registrar um manifest explícito do ambiente e
executar também com `env -i` mais uma allowlist mínima.

## Backlog de otimização recomendado

### P0 — corrigir a medição antes de novas conclusões

1. Criar uma baseline versionada com hash do binário, modelo/quantização,
   kernel, Mesa/RADV, frequência/potência, temperatura e política QSA.
2. Medir desktop-friendly e `DS4_DESKTOP_FRIENDLY=0` separadamente.
3. Usar no mínimo 4 tokens de warm-up e 32 medidos, publicando p50/p95 de
   token e tempo por estágio. O plano pedia 4+16; 32 reduz mais o ruído.
4. Medir pelo menos contexto curto, prompt representativo e contexto longo. O
   perfil atual não sustenta conclusões sobre QSA em 32k.
5. Guardar profiler/histograma, contadores de dispatch/barreira e SHA dos logs
   dentro de `docs/measurements/`, não apenas em `/tmp`.

### P1 — MoE decode, maior retorno provável

1. Implementar packed integer dot real para IQ2_XS selected e fused. Verificar
   o SPIR-V/ISA, não apenas a presença da extensão no fonte.
2. Retunar gate+up/SwiGLU fundido e down+weighted-reduce para N=1. Possíveis
   escolhas devem ser selecionadas por shape; o legado permanece para N=1 se
   ainda vencer.
3. Investigar baixa utilização efetiva (`~20–24 GB/s`) nos selected kernels:
   ocupação, registradores, divergência do decode IQ2/IQ4, padrão de loads e
   barreiras dentro do workgroup.
4. Só então unificar token e batch em uma API comum. Não conectar cegamente os
   kernels batch atuais ao decode.
5. Abandonar o rowlist atual. Se expert-major voltar, deve ser um novo desenho
   híbrido ativado somente quando o número de linhas por expert amortizar a
   construção das listas.

Uma melhoria de 2x apenas no IQ2 pouparia no máximo cerca de `8,4 ms`; 2x no
IQ4, cerca de `6,6 ms`. São ganhos relevantes, mas ainda insuficientes para um
alvo de 37,5 ms/token.

### P2 — GDN

1. Implementar de fato uma projeção multi-output para QKV/z/alpha/beta, com
   uma ativação quantizada e uma política de tile adequada às quatro matrizes.
2. Perfilar a recorrência (`~7,2 ms`) com contadores de ocupação e tráfego de
   estado; testar tiles por head e fusão de coefficients→recurrence ou
   recurrence→ssm_out somente quando a precisão permitir.
3. Fechar a validação de `GDN_Q6_Q8` de prefill com sequência autoregressiva,
   teacher-forced e métrica de qualidade. Depois tomar uma decisão binária:
   promover por capacidade/shape ou remover. Não deixá-la indefinidamente como
   experimento recomendado ao usuário.
4. Preservar `GDN_Q6_Q8_OUTPUT` como default com escape de diagnóstico, pois é
   uma otimização distinta já integrada.

### P3 — HC/shared expert

O shared gate/up Q5 ainda usa aritmética escalar no shader. Quantizar a
ativação uma vez para Q8_K e criar um tile pareado Q5/Q6 com DP4 pode atacar os
`~4,46 ms` desse kernel. É um alvo separado dos dois ramos HC.

HC attention e HC FFN somam `~11,5 ms`; seus maiores custos são os matvecs
Q8_0 (`~6,3 ms` combinados) e RMSNorm (`~3,5 ms`). Deve-se investigar reuso de
norm/quantização e fusões dentro de cada ramo, sem presumir que o tile Q5 do
shared expert se aplica ao HC. Toda promoção precisa manter o mesmo gate de
qualidade usado para MoE/GDN.

### P4 — prefill verdadeiro

1. Tornar a seleção automática de chunk a política padrão, inicialmente com
   um limite conservador e fallback em falha de alocação. O override numérico
   continua útil para testes.
2. Renomear internamente “autotune” para `auto_chunk` enquanto ele apenas estima
   memória; autotune de verdade teria de cronometrar ou consultar uma tabela
   por dispositivo/shape.
3. Transformar o full-attention/QSA em batch de queries e atualizações de cache,
   eliminando o loop por token dentro do chunk.
4. Só reavaliar tiled/coopmat depois de o executor produzir shapes N>1 reais
   para esses kernels.

### P5 — output head, baixa prioridade atual

O head consome cerca de 4,5 ms e já alcança uma fração muito maior da banda de
memória que MoE. Manter o matvec atual. O argmax fundido só deve voltar depois
de explicar a divergência autoregressiva e demonstrar ganho E2E; economizar o
buffer F32 sem ganhar tempo não justifica risco semântico.

## Política de flags proposta

O comando normal deve ser simplesmente:

```bash
./ds4 --vulkan -m MODELO -c 32768 --think --seed 42
```

A seleção de kernel deve depender de capacidade do dispositivo, tipo do tensor,
shape e evidência de desempenho. A política recomendada é:

| Classe | Tratamento |
|---|---|
| Caminho validado | Default automático; permitir somente `DS4_QWEN_DISABLE_*` ou um override de diagnóstico documentado |
| Alternativa de qualidade/memória | Opção explícita de alto nível, por exemplo modo QSA, com semântica estável |
| Experimento ainda em decisão | Namespace de desenvolvimento/teste; não aparecer em comando de usuário |
| Experimento rejeitado/divergente | Remover do runtime normal ou compilar apenas no harness |
| Trace/check/profile | Namespace `DS4_QWEN_DEBUG_*`/`DS4_QWEN_TEST_*`; nunca misturar com otimizações |

Mudanças concretas:

1. Promover `PREFILL_AUTOTUNE` após um A/B do default 4 versus auto e um teste
   de fallback de memória.
2. Manter `GDN_Q6_Q8` experimental somente até o próximo gate de qualidade;
   depois promover ou apagar.
3. Remover/quarentenar `MOE_ROWLISTS`, `OUTPUT_TILED` e `OUTPUT_ARGMAX`.
4. Parar de exportar flags legadas de executor/QSA/MoE nos scripts normais e
   ajustar os testes para validar o default sem ambiente.
5. Imprimir no startup uma única linha de “Qwen Vulkan policy” com os caminhos
   realmente escolhidos e o motivo: device capability, shape, default ou
   override. Avisar sobre toda variável desconhecida ou obsoleta.
6. Não criar uma flag nova para cada kernel. Usar uma enumeração interna de
   variantes e um único override developer-only quando um A/B for necessário.

## Gates para considerar uma otimização concluída

Uma fase só deveria voltar a ser marcada como fechada quando satisfizer todos
os itens aplicáveis:

- **correção:** paridade sintética, finitude e ausência de erro Vulkan;
- **sequência:** comparação greedy em vários prompts e por mais de 8 tokens;
- **qualidade:** teacher-forced/logits ou NLL quando mudar quantização/ordem;
- **desempenho:** p50/p95 E2E e por estágio, com warm-up e A/B intercalado;
- **alcance:** prova no histograma de que o kernel novo aparece no hot path que
  se pretendia otimizar;
- **implementação:** inspeção SPIR-V/ISA para alegações de packed dot/WMMA;
- **promoção:** default automático quando vence; remoção quando perde ou
  diverge; opt-in temporário com prazo e responsável somente quando a decisão
  ainda depende de um gate bem definido.

Um critério prático é exigir ganho E2E reproduzível de pelo menos 3%, ou ganho
de estágio de pelo menos 10% sem regressão E2E, antes da promoção. Alterações de
correção ou memória podem ter critérios próprios, mas não devem ser anunciadas
como ganho de throughput sem medição.

## Apêndice — inventário das 92 variáveis

O inventário abaixo foi extraído mecanicamente de `ds4.c`, `ds4_vulkan.c`,
`ds4_qwen4exp.c`, headers, `vulkan/`, `tests/` e `scripts/`. A classificação é
por papel atual; não implica que cada nome deva continuar existindo.

### Infraestrutura de perfil/harness (10)

```text
DS4_QWEN_INCLUDE_TENSOR
DS4_QWEN_MICROBENCH_SWEEP
DS4_QWEN_MODEL
DS4_QWEN_PROFILE
DS4_QWEN_PROFILE_MAX_STAGES
DS4_QWEN_PROFILE_SPLIT
DS4_QWEN_PROFILE_STACK_MAX
DS4_QWEN_STAGE_STACK_MAX
DS4_QWEN_TRACE_LAYER
DS4_QWEN_TRACE_PREFIX
```

Esses nomes não são otimizações. Devem ficar documentados como ferramentas e,
quando possível, fora da interface do binário de produção.

### Defaults automáticos, escapes e enables históricos (29)

```text
DS4_QWEN_VULKAN_D3_NOBARRIER
DS4_QWEN_VULKAN_DP4
DS4_QWEN_VULKAN_EXECUTOR
DS4_QWEN_VULKAN_GDN_CONV_COEFF_NOBARRIER
DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT
DS4_QWEN_VULKAN_HC
DS4_QWEN_VULKAN_HC_REDUCE_INJECT_NOBARRIER
DS4_QWEN_VULKAN_IQ2_ROWS4
DS4_QWEN_VULKAN_IQ3_ROWS4
DS4_QWEN_VULKAN_IQ4_ROWS4
DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER
DS4_QWEN_VULKAN_MOE_EXPERTS
DS4_QWEN_VULKAN_MOE_FUSED_DOWN
DS4_QWEN_VULKAN_MOE_FUSED_GATE_UP
DS4_QWEN_VULKAN_MOE_ROUTER
DS4_QWEN_VULKAN_MOE_ROUTER_Q8_NOBARRIER
DS4_QWEN_VULKAN_MOE_SHARED
DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE
DS4_QWEN_VULKAN_MOE_SHARED_GATE_UP_NOBARRIER
DS4_QWEN_VULKAN_MOE_SHARED_QK_FUSED
DS4_QWEN_VULKAN_MOE_SHARED_ROUTED_ROUTER_NOBARRIER
DS4_QWEN_VULKAN_MOE_SHARED_ROUTER_GATE_NOBARRIER
DS4_QWEN_VULKAN_Q5_ROWS4
DS4_QWEN_VULKAN_Q6_F32_ROWS4
DS4_QWEN_VULKAN_Q6_ROWS4
DS4_QWEN_VULKAN_QSA
DS4_QWEN_VULKAN_QSA_PROJ_NOBARRIER
DS4_QWEN_VULKAN_QSA_SELECT
DS4_QWEN_VULKAN_ROUTER_PARALLEL
```

Na maioria, ausência significa caminho moderno ativo e `=0` é escape. Os
enables históricos (`EXECUTOR`, `HC`, `QSA`, `QSA_SELECT`, router/experts/shared)
devem ser depreciados; a produção já não depende deles.

### Escolhas, alternativas legadas e experimentos (20)

```text
DS4_QWEN_VULKAN_GDN_Q6_Q8
DS4_QWEN_VULKAN_MATVEC_DENSE
DS4_QWEN_VULKAN_MATVEC_Q8
DS4_QWEN_VULKAN_MOE_ROWLISTS
DS4_QWEN_VULKAN_OUTPUT_ARGMAX
DS4_QWEN_VULKAN_OUTPUT_TILED
DS4_QWEN_VULKAN_PREFILL_AUTOTUNE
DS4_QWEN_VULKAN_PREFILL_CHUNK
DS4_QWEN_VULKAN_QSA_CACHE_BF16
DS4_QWEN_VULKAN_QSA_CACHE_F16
DS4_QWEN_VULKAN_QSA_HOT_WINDOW
DS4_QWEN_VULKAN_QSA_INDEX_BF16
DS4_QWEN_VULKAN_QSA_INDEX_F16
DS4_QWEN_VULKAN_QSA_KV_F16
DS4_QWEN_VULKAN_QSA_KV_HYBRID
DS4_QWEN_VULKAN_QSA_K_BF16
DS4_QWEN_VULKAN_QSA_K_F16
DS4_QWEN_VULKAN_QSA_MODE
DS4_QWEN_VULKAN_QSA_V_BF16
DS4_QWEN_VULKAN_QSA_V_F16
```

`QSA_MODE` e um override de chunk são escolhas legítimas de alto nível. Os
aliases de cache QSA devem convergir para `QSA_MODE`. `GDN_Q6_Q8` precisa da
decisão promover/remover; rowlists/output foram rejeitados. `MATVEC_DENSE` e
`MATVEC_Q8` devem permanecer somente como referência/A-B se ainda tiverem uso.

### Diagnóstico, fault isolation e checks (33)

```text
DS4_QWEN_GDN_PREFILL_DEBUG
DS4_QWEN_HC_BATCH_DEBUG
DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS
DS4_QWEN_VULKAN_EXECUTOR_TOKEN_ONLY
DS4_QWEN_VULKAN_GDN_TRACE
DS4_QWEN_VULKAN_HC_READ_AFTER_UP
DS4_QWEN_VULKAN_HC_REF_CHECK
DS4_QWEN_VULKAN_HC_SPLIT
DS4_QWEN_VULKAN_HC_STAGE_CHECK
DS4_QWEN_VULKAN_INPUT_CHECK
DS4_QWEN_VULKAN_MATVEC_CHECK
DS4_QWEN_VULKAN_MODEL_CHECK
DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK
DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_HOST_ROUTE
DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_NO_READBACK
DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_STAGE_CHECK
DS4_QWEN_VULKAN_MOE_EXPERTS_CHECK
DS4_QWEN_VULKAN_MOE_EXPERTS_CHECK_ALL
DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER
DS4_QWEN_VULKAN_MOE_EXPERTS_NO_IQ3
DS4_QWEN_VULKAN_MOE_ROUTER_CHECK
DS4_QWEN_VULKAN_MOE_SHARED_CHECK
DS4_QWEN_VULKAN_MOE_SHARED_CHECK_LAYER
DS4_QWEN_VULKAN_MOE_SHARED_MAX_LAYER
DS4_QWEN_VULKAN_MOE_SHARED_STRICT
DS4_QWEN_VULKAN_MOE_SHARED_TRACE
DS4_QWEN_VULKAN_PROFILE
DS4_QWEN_VULKAN_QSA_CHECK
DS4_QWEN_VULKAN_QSA_MEMORY_TRACE
DS4_QWEN_VULKAN_QSA_TRACE
DS4_QWEN_VULKAN_STATE_TRACE
DS4_QWEN_VULKAN_UP_DIRECT_CHECK
DS4_QWEN_VULKAN_UP_PROBE
```

Essas variáveis não devem aparecer em receitas de performance. A recomendação
é renomeá-las gradualmente para namespaces explícitos de debug/teste e compilar
checks caros somente em builds de desenvolvimento.

## Conclusão

O código atual está melhor que o ponto de partida e já automatiza muitas
decisões. A recomendação de executar com uma pilha de flags é, em grande parte,
drift de testes/documentação — e, em parte, exposição indevida de protótipos.

O próximo ciclo não deve criar mais opt-ins. Deve:

1. produzir uma baseline controlada;
2. implementar o packed-dot IQ2 que ficou faltando;
3. retunar e realmente integrar MoE fused no decode apenas onde ele vencer;
4. completar GDN multi-output/recurrence;
5. tornar o chunk automático o default;
6. excluir da interface normal os caminhos já rejeitados.

Sem essas mudanças, continuar ajustando flags tende a melhorar apenas prefill
ou microbenchmarks que o executor real não usa, enquanto os aproximadamente
70 ms combinados de MoE+GDN permanecem praticamente intactos.
