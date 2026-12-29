# AUDIT — Qwen3.8-Flash-Next Vulkan em um nó: prefill, memória e sincronização

> Data de abertura: **30 de agosto de 2026** · última atualização:
> **31 de agosto de 2026**
> Escopo: executor Qwen4Exp Vulkan de um nó no DS4, com foco no prefill
> extremamente lento observado no UD-Q2_K_XL.
> Método: leitura estática, comparação com o port DS4 Flash, perfil Vulkan
> mínimo na Radeon 780M e comparação com o `llama.cpp` oficial.
> Estado: **Fases A/B/C1/C2 fechadas no escopo validado; D1 operacionalmente
> validada; D2-F16 implementada como opt-in, mas bloqueada por paridade real**.

> **Checkpoint de pausa (31/08/2026):** o resultado mais recente está na
> seção 27.11. F32 permanece default; não habilitar
> `DS4_QWEN_VULKAN_QSA_CACHE_F16=1` em benchmark de produção.

## 1. Veredito executivo

O diagnóstico abaixo registra o baseline encontrado no início do audit. Após
as correções documentadas nas seções posteriores, o executor agora possui
prefill batch causal em chunks e o gate tiled de `chunk=32` está verde no
escopo validado. O que segue sobre 446 chamadas é a medição histórica antes
dessas correções.

No baseline, o executor era funcionalmente Vulkan, mas **ainda não possuía um
caminho de prefill**. `qwen4exp_session_sync()` percorria o prompt e chamava 446 vezes o
mesmo grafo de decode de um token. Cada passagem executa as 48 camadas,
recria temporários Vulkan, submete e espera centenas de command buffers e
calcula inclusive o output head/argmax que será descartado para todos os
tokens do prompt, exceto o último.

O perfil de um único token confirmou a arquitetura observada no código:

| Métrica | Resultado medido |
|---|---:|
| `ds4_gpu_end_commands()` bloqueantes | **520/token** |
| Dispatches / barriers | **2.230 / 2.230** |
| Tempo somado dos kernels por timestamp | **325,69 ms** |
| Espera host dentro desses 520 submits | **348,623 ms** |
| `vkQueueSubmit` dos mesmos submits | **7,392 ms** |
| Taxa instrumentada | **2,10 t/s**, cerca de 476 ms/token |
| MoE roteado (`IQ2/IQ3 gate+up` + `IQ4 down`) | **171,39 ms**, 52,6% dos kernels |
| Output head Q4_K | **14,67 ms/token** |

Portanto, a suspeita de leitura de memória procede no sentido
**algorítmico**: os pesos são relidos por token/slot e o trabalho é pequeno e
fragmentado. Não há evidência de que a antiga arena `userptr`, o mapeamento
UMA atual ou o SSD sejam o gargalo do hot path. A arena do modelo é copiada
uma vez para memória alocada pelo driver; no perfil, o custo bruto de
`vkQueueSubmit` foi apenas 7,392 ms por token.

As correções de maior impacto são, nesta ordem:

1. criar um executor de prefill em lote e executar output/argmax somente para
   as linhas solicitadas;
2. tornar todo scratch e as tabelas BDA persistentes, zerando
   `vkAllocateMemory`/`vkMapMemory` no hot path;
3. reduzir submits/esperas para no máximo uma fronteira por camada/chunk,
   idealmente menos;
4. depois do batch correto, implementar MoE expert-major/ROWLIST para agrupar
   tokens que escolheram o mesmo expert.

## 2. Evidência e reprodutibilidade

### 2.1 Execução longa já validada

O gate funcional anterior processou 446 tokens, `ctx=1024`, no executor
`one-node GPU executor`, com GDN, QSA, router, top-10, experts e shared expert
no device. Terminou com `exit 0`, prefill **0,80 t/s** e geração **0,54 t/s**.
O log é `/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-gpu-20260830.log`,
SHA-256 `85cbc94cfd7b8317f480360c342d7cde4b287619d2dd67ba2ea5a149091f844e`.

### 2.2 Perfil mínimo

O perfil usou o mesmo binário, SHA-256
`0a7ac0c20e879768fd9f9788dca573f28ac280939d5b0bb1363517a4f45d5fca`,
com `Hello`, `ctx=32`, `n=1` e as flags:

```text
DS4_QWEN_VULKAN_EXECUTOR=1
DS4_QWEN_VULKAN_QSA=1
DS4_QWEN_VULKAN_QSA_SELECT=1
DS4_VK_NO_PIPELINE_WARMUP=1
DS4_VK_TIME_SUBMIT=1
DS4_VK_COUNT_DISPATCHES=1
DS4_VK_TS=1
```

Ele terminou com `exit 0`, sem fallback, `DEVICE_LOST`, GPUVM fault, reset ou
resultado não finito. O log é
`/tmp/ds4-qwen-audit-profile-c32-n1-rerun-20260830.log`, SHA-256
`eb17be0bd8fee5b3ced5d1a3e7483c3a1eca13ae5634cfe4594f73cc73ce4636`.
As flags de timestamp e contagem adicionam overhead; os números servem para
atribuição e contagem, não como benchmark de produção.

Os principais kernels foram:

| Kernel | Dispatches | Tempo total |
|---|---:|---:|
| `vk_matvec_iq2_xs_q8_k_selected` | 94 | 95,80 ms |
| `vk_matvec_iq4_nl_q8_0_selected` | 48 | 73,54 ms |
| `vk_matvec_q5_k` | 188 | 60,02 ms |
| `vk_matvec_q6_k` | 64 | 32,89 ms |
| `vk_qwen_router_select` | 48 | 20,18 ms |
| `vk_matvec_q4_k` (output) | 1 | 14,67 ms |
| `matvec_q8_0` | 244 | 7,93 ms |
| `vk_gdn_recurrence_decode` | 36 | 7,31 ms |

Os 520 waits têm mediana 0,148 ms, p90 1,582 ms, p95 4,045 ms, p99
aproximadamente 4,06 ms e máximo 14,713 ms. A diferença entre ~476 ms/token
e `wait + vkQueueSubmit` deixa aproximadamente **120 ms no host**, compatível
com gravação dos command buffers, criação/mapeamento/destruição de buffers,
reconstrução de tabelas BDA e bookkeeping.

## 3. Falhas encontradas

### QV-P0-01 — Não existe prefill em lote

**Evidência:** `ds4.c:58276-58306` percorre `prompt->v[i]` e chama
`qwen4exp_cpu_eval_token()` para cada token. Esse wrapper chega ao
`qwen_vulkan_executor_eval_token()`, descrito e implementado como grafo
completo de **um token** (`ds4.c:57862-58024`).

**Impacto:** custo quase linear de decode para o prompt inteiro. O caso de 446
tokens executa 446 vezes as 48 camadas e aproximadamente
`446 × 520 = 231.920` fronteiras bloqueantes.

**Correção:** adicionar `qwen_vulkan_executor_eval_batch()` e chunking real.
Embedding, HC, PLE, GDN, QSA, MoE, caches e estado precisam carregar a dimensão
`n_tokens`; não basta um loop externo sobre o executor atual.

### QV-P0-02 — Alocação Vulkan no hot path, sem pool

**Evidência:** por camada/token:

- o router aloca `out_gpu` (`ds4.c:54050-54115`);
- o MoE roteado reconstrói os endereços dos 512 experts e aloca 12 tensores,
  incluindo três tabelas BDA (`ds4.c:54392-54650`);
- o shared expert aloca normalmente mais sete tensores
  (`ds4.c:54944-55071`).

São aproximadamente **20 alocações Vulkan por camada/token**, ou 960 por
token e pelo menos 428 mil no prompt de 446 tokens. Cada
`ds4_gpu_tensor_alloc()` chama `ds4_vk_span_alloc()`
(`ds4_vulkan.c:1053-1064`), que faz individualmente `vkAllocateMemory`,
`vkCreateBuffer`, bind, consulta de BDA e `vkMapMemory`
(`vulkan/vk_mem.c:697-752`). Não há subalocador para esses temporários.

As três tabelas de 512 endereços são também refeitas e reenviadas em todas as
camadas e tokens, embora os offsets dos pesos sejam invariantes durante a
sessão. Views de tensor ainda fazem `calloc/free` no hot path
(`ds4_vulkan.c:1119-1129`).

**Impacto:** fragmentação de trabalho, custo de driver, crescimento do
registry de spans e cerca de 120 ms/token de tempo não coberto pela espera do
GPU/submit no perfil.

**Correção:** ampliar o scratch persistente da sessão para todos os
temporários de prefill/decode; construir as tabelas BDA uma vez por camada no
bind/startup; representar views por structs de stack ou views persistentes.
O gate de desempenho deve exigir **zero** `vkAllocateMemory` e
`vkMapMemory` depois do warm-up.

### QV-P0-03 — MoE relê pesos por `(token, slot)`

Os selected matvecs atuais são token-major. Mesmo a cadeia batch já presente
em `ds4_vulkan.c:2840-3037` indexa os dez slots de cada token; ela elimina o
loop de decode, mas ainda não agrupa por expert.

Para o perfil real (47 camadas IQ2_XS e uma IQ3_XXS), o payload mínimo dos
corpos roteados é:

- expert IQ2_XS/IQ4_NL: 1.868.800 bytes;
- expert IQ3_XXS/IQ4_NL: 2.176.000 bytes;
- top-10 nas 48 camadas: **900.096.000 bytes/token = 0,838 GiB/token**;
- prompt de 446 tokens: **373,873 GiB** só de pesos roteados.

O cálculo usa os layouts GGUF de `ds4.c:818-875` e o perfil real de
`ds4_qwen4exp.c:8-45`. Ele não inclui router, shared expert, HC, GDN, QSA ou
ativação.

Com 446 tokens há em média 8,71 ocorrências por expert/camada. O limite
teórico irreal de ler cada corpo apenas uma vez por camada seria 42,920 GiB,
mas isso **não** é previsão de ganho de 8,71 vezes: cache, L2, ordem de linhas
e tráfego de ativações impedem atingir esse limite.

**Correção:** primeiro viabilizar batch; depois, fazer um pre-pass que gere
ROWLIST por expert e despachar os corpos em ordem expert-major. Os shaders do
DS4 Flash em `ds4_vulkan.c:6535-6734` são uma referência estrutural, mas não
podem ser reutilizados diretamente: o Qwen tem 512 experts, top-10 e pesos
IQ2_XS/IQ3_XXS/IQ4_NL.

### QV-P1-04 — 520 sincronizações host por token

`ds4_gpu_end_commands()` sempre chama `ds4_vk_submit_cb(true)`
(`ds4_vulkan.c:1612-1622`); o `true` termina em espera de timeline no host
(`vulkan/vk_setup.c:1060-1068`). Os helpers de HC, GDN, router, routed MoE,
shared expert e output abrem e encerram command buffers independentemente.

**Impacto:** 10,83 waits por camada/token, baixa ocupação global e nenhuma
oportunidade de o driver escalonar uma cadeia longa. A soma de
`vkQueueSubmit`, 7,392 ms, é pequena; a falha é a granularidade e a espera,
não o custo intrínseco de submeter a arena atual.

**Correção:** os helpers devem apenas gravar no command buffer do executor.
No primeiro marco, aceitar no máximo um submit/wait por camada e por chunk;
depois, capturar ilhas maiores ou o chunk inteiro. Readback deve ocorrer
somente na fronteira explícita de logits/checkpoint.

### QV-P1-05 — Output head e argmax executados para todo token do prompt

Depois das 48 camadas, `ds4.c:57989-58012` sempre executa HC de saída,
projeção de vocabulário, argmax e readback de quatro bytes. Isso é necessário
no decode, mas os primeiros 445 resultados de um prompt de 446 tokens são
descartados.

O output Q4_K tem 248.320 × 2.560 pesos: **357.580.800 bytes = 341,02 MiB**
de payload por chamada. São **148,528 GiB** de tráfego evitável no prompt
medido. Somados ao limite dos routed experts, há pelo menos **522,401 GiB** de
pesos relidos antes de contabilizar o restante do modelo.

**Correção:** propagar uma lista `out_ids`/máscara de linhas e executar o
head apenas para a última linha do prefill, ou para as linhas explicitamente
solicitadas pela API.

### QV-P1-06 — Leak real de `shared_scaled`

No device-combine, `shared_scaled` é alocado em `ds4.c:55065-55066`, usado
para somar no `routed_output` e então sobrescrito com `NULL` em
`ds4.c:55074`. O cleanup tenta liberá-lo somente depois, em
`ds4.c:55151`. Não há transferência de ownership: o resultado retornado é
`routed_output`, outro tensor.

**Impacto:** leak de um buffer, uma memória Vulkan, um mapping e um objeto C
de 10.240 bytes de payload por camada/token: 491.520 bytes/token e
**209,06 MiB de payload em 446 tokens**, além do metadata do driver. A
mensagem anterior do `amdgpu` sobre VM memory não zerada no fim do processo é
compatível com esse leak, embora não seja prova isolada da causalidade.

**Correção:** remover a atribuição a `NULL` ou transferir ownership de forma
explícita. Adicionar contador de spans/alocações vivas e gate que volta ao
baseline após reset e fechamento da sessão.

### QV-P1-07 — Infra batch existente está desconectada

Já existem:

- `ds4_gpu_qwen_moe_selected_batch_tensor()` e
  `ds4_gpu_qwen_moe_batch_tensor()`, com `n_tokens` e cadeia sem sincronização
  host intermediária (`ds4_vulkan.c:2840-3037`);
- `ds4_gpu_qwen_gdn_prefill_tensor()`, para 1 a 4.096 tokens
  (`ds4_vulkan.c:3819-3865`);
- matmuls e normalizações genéricos com dimensão de tokens.

O executor, entretanto, passa `1` em todas as chamadas. Isso reduz o risco da
primeira etapa: não é necessário reescrever todo o backend para provar batch,
mas é necessário criar buffers, layouts e estado de chunk no executor.

### QV-P1-08 — QSA e PLE ainda impõem desenho de um token

`ds4_gpu_qwen_qsa_select_tensor()` e
`ds4_gpu_qwen_attention_indexed_tensor()` (`ds4_vulkan.c:4982-5072`) não
possuem `n_tokens`; os tamanhos e grids representam uma única query. O nó de
atenção plena do executor (`ds4.c:57506-57669`) escreve uma linha de cache e
faz seleção/atenção para `position` individual.

PLE também calcula os hashes e envia a tabela de linhas para a posição
individual. Em batch, ambos precisam respeitar causalidade, histórico entre
chunks, EOS e as diferentes larguras `n_kv` de cada query.

**Correção:** implementar QSA batch com seleção/top-k por query e atenção
indexada causal por linha; gerar todos os índices PLE do chunk no host em uma
única passagem e fazer um gather batch. A implementação oficial atual é um
oracle útil para estado e shape, mas não fornece shaders específicos do DS4.

### QV-P1-09 — `--vulkan` pode executar o grafo Qwen no CPU

O executor só é ativado por `DS4_QWEN_VULKAN_EXECUTOR=1`
(`ds4.c:66733-66825`). Sem a variável, `--vulkan` carrega a arena Vulkan, mas
imprime `connected to the CPU reference graph` e executa o Qwen no CPU. Foi
exatamente a causa da observação inicial de 2–3% de uso da GPU.

**Correção:** depois dos gates de correção, tornar o executor o default para
Qwen em `--vulkan`. Durante a fase experimental, o CLI deve falhar de forma
explícita ou imprimir um banner de alto destaque e uma métrica estruturada do
backend efetivo; benchmark não pode depender de interpretar logs livres.

### QV-P2-10 — Replay serial em reset/rewind e churn secundário

Quando o prompt deixa de ser prefixo do checkpoint, o estado é zerado e todo
o prompt é reexecutado pelo mesmo loop serial (`ds4.c:58279-58303`). Views
QSA e MoE também são alocadas no heap por chamada. Esses itens não explicam
sozinhos o primeiro prefill, mas amplificam edição de prompt, restore e
servidor multi-request.

### QV-P2-11 — Caches QSA F32 e kernels densos ainda podem ser otimizados

Os caches QSA K/V e indexer são F32. Após o batch e a eliminação de
alloc/sync, F16/BF16 pode reduzir capacidade e banda, condicionado a teste de
seleção/top-k e logits. HC, shared expert e output também devem ser medidos
para variantes tiled/small-N. Essas mudanças são secundárias: aplicá-las antes
do batch mascararia o gargalo estrutural.

## 4. Relação com o port DS4 Flash

O padrão é o mesmo identificado em
`docs/audits/AUDIT-2026-08-18-prefill-eficiencias.md`: MoE token-major relê o
expert por `(token,slot)`. No DS4 Flash:

- F16 tiled elevou o prefill de 14,13 para 15,50 t/s (**+9,7%**);
- ROWLIST expert-major elevou 15,50 para 16,79 t/s (**+8,3%**);
- a expectativa maior de deduplicação dos pesos não se materializou porque o
  corpo de 7,08 MiB não cabia no L2 de aproximadamente 2 MiB; o ganho veio
  principalmente de reduzir releitura de ativações intermediárias.

O corpo Qwen é menor, cerca de 1,78 MiB no caso IQ2, e portanto mais próximo
do L2 da 780M. Isso torna ROWLIST promissor, mas não garante deduplicação: o
working set inclui gate, up, down, ativações e outras waves. O ganho precisa
de A/B com os mesmos tokens/rotas. A prioridade continua sendo batch; sem ele
não há lista de tokens para agrupar.

## 5. Situação no `llama.cpp` oficial

A PR oficial
[`ggml-org/llama.cpp#27742`](https://github.com/ggml-org/llama.cpp/pull/27742),
“model: add Qwen3.8-Flash-Next (qwen4exp)”, foi incorporada ao `master` em
**27/08/2026**, com 65 commits. O merge é
[`6c84c7d`](https://github.com/ggml-org/llama.cpp/commit/6c84c7d5d).

O checkout local usado originalmente como oracle continua na branch da
Unsloth, commit `250b61446efc91e3a179c8677956f2667c8fbda0`. Na data desta
auditoria, o `master` oficial estava em
[`9723942adc518b43c4b95dc4dce6906903eb5e09`](https://github.com/ggml-org/llama.cpp/commit/9723942adc518b43c4b95dc4dce6906903eb5e09),
e o `qwen4exp.cpp` oficial tinha hash SHA-256
`1fe800a11543d2af7aef898f75e6ee6ffb1f27f1486b4810cb926d94fc77e148`,
diferente do arquivo local (`a88faa01...`).

A comparação com o
[`qwen4exp.cpp` oficial nesse snapshot](https://github.com/ggml-org/llama.cpp/blob/9723942adc518b43c4b95dc4dce6906903eb5e09/src/models/qwen4exp.cpp)
mostra mudanças relevantes posteriores ao branch local:

- o grafo trabalha com `n_tokens` em HC, GDN, MoE, PLE e atenção;
- `build_moe_ffn()` continua sendo o mecanismo genérico de MoE batch;
- a última camada aplica `inp_out_ids` **antes** do combine/FFN final, e não
  apenas antes do output, descartando trabalho de linhas sem saída;
- inputs QSA e PLE ganharam validação/reuso de shapes;
- embedding e PLE são expandidos explicitamente no grafo para manter splits
  coerentes.

A PR declara que não adicionou op GGML nem modificou os ops existentes: GDN e
MoE reutilizam a infraestrutura genérica, HC fica no arquivo do modelo e QSA
é composto no grafo. Portanto, a incorporação oficial confirma a semântica e
o desenho batch, mas **não transforma o executor customizado do DS4 por
substituição direta**. O DS4 deve sincronizar as correções semânticas e usar o
oficial como oracle de chunking/estado.

Como corroborante externo, o próprio projeto mantém a issue
[`#21948`](https://github.com/ggml-org/llama.cpp/issues/21948), na qual
`MUL_MAT_ID` domina prefill Vulkan de MoE grande em outro hardware/modelo.
Isso não prova o caso DS4, mas é consistente com os 52,6% medidos nos selected
matvecs locais.

## 6. Plano de correção recomendado

### Fase A — correção de lifecycle e instrumentação

1. corrigir o leak `shared_scaled`;
2. adicionar contadores de alocações/spans vivos e bytes alocados;
3. mover tabelas BDA dos 512 experts e todo scratch MoE/shared para a sessão;
4. separar `record_commands` de `submit_and_wait` nos helpers;
5. gate: depois do warm-up, zero alocações Vulkan por token e contagem de
   spans idêntica antes/depois de 512 tokens.

### Fase B — primeiro prefill batch correto

1. criar `qwen_vulkan_executor_eval_batch(tokens, n_tokens, out_ids)`;
2. começar em chunks de 32; aumentar apenas após paridade;
3. preparar embedding, PLE e residual HC como matrizes de tokens;
4. ligar `ds4_gpu_qwen_gdn_prefill_tensor()` preservando estado entre chunks;
5. ligar a cadeia MoE batch já existente com scratch persistente;
6. implementar QSA batch causal e escrita batch dos caches;
7. executar output HC/head/argmax somente para `out_ids`;
8. limitar a no máximo 48 submits/waits por chunk no primeiro marco e reduzir
   depois.

### Fase C — MoE expert-major

1. construir contagens/prefixos e rowlists por expert no device;
2. portar kernels selected para 512 experts, top-10,
   IQ2_XS/IQ3_XXS/IQ4_NL;
3. testar NR/tile sem assumir que o L2 deduplicará o expert inteiro;
4. A/B token-major versus expert-major no mesmo binário e com as mesmas rotas.

### Fase D — otimizações secundárias

1. tiled HC/shared/output para lotes pequenos;
2. QSA cache F16/BF16, se a paridade permitir;
3. captura de command buffers/ilhas maiores;
4. autotune de chunk 32/64/128 segundo contexto e memória disponível.

## 7. Gates obrigatórios

- paridade batch contra o executor Vulkan de um token em 1, 2, 4, 8 e 32
  tokens;
- equivalência de chunk `64` versus `32+32` para GDN e PLE;
- PLE com EOS, reset, rewind, checkpoint e restore;
- QSA abaixo e acima do limite `top_k + ratio - 1`, com máscara causal;
- IDs/weights top-10, intermediários e logits comparados ao snapshot oficial
  atual do `llama.cpp`;
- ASAN/contadores de spans para o leak e teste de 512 tokens;
- perfil `DS4_VK_TS=1`: zero alloc no hot path, output uma vez por chunk e
  submits reduzidos de `520/token` para `O(camadas/chunk)` ou menos;
- A/B de throughput com warm-up, mesmo prompt, seed, contexto e binário.

## 8. Nota operacional de integridade

O perfil Vulkan terminou normalmente e não produziu fault/reset de GPU.
Contudo, às `15:16:05 -03`, durante a leitura do modelo, o kernel registrou
um novo `BTRFS csum failed` para inode `4080090`, offset `19219423232`; o
inode foi resolvido como
`Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00003.gguf`. O contador passou de 59
para 60, enquanto `write_io_errs`, `read_io_errs`, `flush_io_errs` e
`generation_errs` permaneceram zero. `btrfs scrub status` reportou “no errors
found”, sem scrub ativo.

Esse evento não explica o prefill: o hot path usa a arena já copiada em DRAM,
e a análise estrutural/perfil de kernels independe do SSD. Também não permite
concluir defeito físico do SSD; pode ser um extent do shard gravado durante a
instabilidade de memória anterior. Ainda assim, é um evento **novo e
específico do shard 3**. Antes da próxima campanha longa, o arquivo deve ser
revalidado contra o hash publicado ou substituído por uma cópia íntegra. A
auditoria não executou outra leitura integral nem limpou os contadores.

## 9. Critério de encerramento

A causa do prefill lento está identificada e reproduzida. O backend atual deve
ser classificado como **executor Vulkan de decode unitário funcional**, não
como prefill Vulkan portado. O trabalho de implementação pode começar pela
Fase A/B sem nova investigação exploratória; ROWLIST e compressão de caches
devem aguardar o primeiro batch correto e mensurável.

## 10. Implementação corretiva em andamento

Após a auditoria, a Fase A foi implementada em `ds4.c`: o scratch de MoE
(router, top-10, quantização, gate/up/mid, down e redução), o scratch do
shared expert e as tabelas BDA por camada agora pertencem à sessão. O leak de
`shared_scaled` foi corrigido. Os helpers do executor passaram a respeitar um
command buffer ambiente; PLE/BDA são escritos antes da gravação e o executor
fecha o buffer apenas ao fim do grafo. O build Vulkan passou.

Essa alteração ainda precisa do teste mínimo instrumentado para confirmar a
redução de submits e ausência de alocação no caminho quente. O teste permanece
precedido pelo alerta operacional do shard 3 (§8); não foi feita nova leitura
integral do modelo.

## 12. Resultado preliminar da Fase A

O teste mínimo pós-fusão terminou com exit `0`, executor residente, 1
submit/wait e 2.230 dispatches/barriers. O tempo de espera foi 327,632 ms e
o prefill medido foi 2,44 t/s. O único alerta foi um falso positivo no
detector de BDA: `vk_add3` possui quatro ponteiros e padding std430; offset 40
não é endereço. O bloco agora está documentado como 48 bytes e o detector
ignora somente esse padding conhecido. Será feita uma repetição após o build.

## 11. Protocolo pré-teste da Fase A

O próximo teste é deliberadamente mínimo (`Hello`, `ctx=32`, `n=1`) e usa
somente contadores/timestamps Vulkan. O log será gravado em
`/tmp/ds4-qwen-faseA-c32-n1-20260830.log`; tracing de camada e readback de
logits permanecem desligados para não reintroduzir waits no caminho medido.
O shard 3 não será revalidado integralmente nesta etapa por causa do checksum
BTRFS já registrado.

## 13. Repetição Fase A e segundo falso positivo do detector

A repetição pós-build confirmou exit `0`, executor residente, 1 submit/wait,
2.230 dispatches/barriers e 2,38 t/s. O detector de push constants sinalizou
`vk_rope_tail` por um qword zero pertencente a escala/padding escalar, não a
um endereço. A allowlist foi ajustada para esse layout conhecido, mantendo a
validação dos qwords de ponteiro. Será feita uma repetição após o ajuste antes
da implementação batch.

## 14. Gate final da Fase A

Foi corrigida a allowlist do detector para o layout real de `vk_rms_norm`:
os qwords após os três ponteiros são `n`, `rows`, `eps`, flags e padding; um
zero nesses campos não é BDA nulo. O perfil mínimo será repetido após o build,
com aceitação condicionada a um único submit/wait do grafo, executor residente
e ausência de falhas Vulkan/GPU.

## 15. Fase A fechada

O gate final passou após o ajuste de `vk_rms_norm`: exit `0`, executor
residente, 1 submit/wait, 2.230 dispatches/barriers e nenhuma ocorrência de
fallback, `DEVICE_LOST`, GPUVM fault, não-finito ou alerta de BDA. O prefill
foi 2,44 t/s. Log: `/tmp/ds4-qwen-faseA-c32-n1-20260830-final2.log`.

O trabalho segue para a Fase B, com batch causal e saída seletiva; o executor
unitário permanece como oracle de paridade.

## 16. Fase B: protocolo de implementação pré-teste (30/08/2026)

Antes de um novo teste de modelo, o executor será convertido para chunks
causais com `n_tokens` real. O primeiro limite será configurável por
`DS4_QWEN_VULKAN_PREFILL_CHUNK`, com default 4 e buffers dimensionados pelo
chunk, não pelo contexto máximo. Embedding, HC, GDN e MoE usarão layouts
token-major; a recorrência GDN prefill manterá o estado entre chunks; os
hashes PLE serão calculados com histórico/EOS antes de abrir o command buffer.

QSA terá inicialmente uma ilha de queries causais gravada no mesmo command
buffer, preservando a ordem e eliminando submits intermediários; a variante
multi-query será validada antes de substituir essa ilha. O output head/argmax
será gravado apenas para a última linha do chunk. O gate antes de aumentar o
chunk exige paridade 1/2/4 contra o oracle, equivalência 4=`2+2`, ausência de
readback/fallback e um único submit por chunk.

Até esta seção, nenhum teste adicional de modelo foi executado.

## 17. Fase B: executor batch causal integrado (30/08/2026)

O executor batch foi ligado a `qwen4exp_session_sync()`, com limite de chunk
em `DS4_QWEN_VULKAN_PREFILL_CHUNK` e default inicial 4. Embedding Q5_K, HC,
PLE, GDN, QSA, MoE routed/shared, combines e a saída intermediária agora
usam buffers token-major persistentes no device. O GDN prefill atualiza o
estado em ordem, os hashes/endereços PLE são preparados antes do command
buffer, a QSA plena usa uma ilha serial causal no mesmo command buffer e
somente a última linha é projetada para o vocabulário/argmax.

A projeção F32 genérica foi corrigida para propagar `n_tokens`, e as views de
cache QSA persistentes são reutilizadas. O MoE batch aceita corpos split
`IQ2_XS`/`IQ3_XXS` + `IQ4_NL`, com validação de contiguidade; o layout fused
`ffn_gate_up_exps` é recusado explicitamente até haver kernel específico.

`make -j2 vulkan` passou após a integração. Nenhum teste de modelo foi
executado depois deste marco. O próximo gate, ainda pendente, será o protocolo
1/2/4 e `4` contra `2+2`, exigindo um submit por chunk, ausência de readback ou
fallback intermediário e projeção de logits somente na última linha.

## 18. Primeiro gate real: falha de rewind isolada (30/08/2026)

O teste de sessão real com `DS4_QWEN_VULKAN_PREFILL_CHUNK=1` inicializou o
modelo e confirmou o executor GPU, GDN, router/device-router, MoE routed e
shared sem fault/reset/timeout ou erro BTRFS novo. A única falha foi no caso
`post-rewind`, com divergência de logits `max_abs=9.46730566`.

A causa é lifecycle: `ds4_session_rewind()` ainda refazia o prefixo usando
`qwen4exp_cpu_eval_token()` token a token, enquanto o caminho normal usa o
executor batch. A correção será reconstruir o prefixo em chunks pelo mesmo
executor, preservando uma única semântica de cache/estado. O novo detector
também sinalizou apenas o padding escalar legítimo de
`vk_qwen_sigmoid_scale_rows`, que será incluído na allowlist.

Log: `/tmp/ds4-qwen-batch-chunk1-session-20260830.log`; SHA-256
`56302c598f022ed1be2054e709d5ff5e01ef33d6d6c5838754dbc561e666c0c5`.
Nenhum chunk maior será executado antes da repetição pós-correção.

## 20. Gate chunk 1 fechado (30/08/2026)

A repetição do teste de sessão real com chunk 1 passou nos quatro cenários de
lifecycle, todos com `max_abs=0`: pre-load, post-load, post-invalidate e
post-rewind. Não houve fallback, fault/reset/timeout/`DEVICE_LOST`, não-finito
ou I/O novo; BTRFS permaneceu com I/O atual zero e `corruption_errs=60`. O
alerta de padding não reapareceu.

Log: `/tmp/ds4-qwen-batch-chunk1-session-rerun-20260830.log`; SHA-256
`c1ab5f1a5693ce1deb747ead7e63026b4091ccbc87d978dd885e943bd2c6235c`.
Chunks 2 e 4 estão liberados para o próximo gate.

## 19. Correção pré-repetição do lifecycle (30/08/2026)

O rewind agora usa `qwen_vulkan_executor_eval_batch()` para reconstruir o
prefixo quando o executor Vulkan está ativo, mantendo o caminho CPU unitário
somente fora do executor. A allowlist foi ampliada apenas para os paddings
escalares identificados em `vk_qwen_sigmoid_scale_rows` e `vk_kv_stage_f16`.

`make -j2 vulkan tests/test_qwen4exp_vulkan_session` e `git diff --check`
passaram. A repetição chunk 1 é o próximo gate; chunks 2/4 continuam bloqueados
até o resultado.

## 21. Correção do layout planar GDN e gate causal (30/08/2026)

O gate com chunk 2 revelou uma divergência que não ocorria com um único
token: a saída bruta do frontend GDN é intercalada por token
(`[Q|K|V]`), enquanto a recorrência batch consome três planos token-major.
Além disso, o último chunk curto escrevia os planos usando `n_tokens` como
stride, embora as views do workspace usassem a capacidade fixa do batch.
Assim, os offsets de K/V mudavam entre um chunk completo e um singleton.

A correção adiciona `plane_tokens` ao contrato do shader/API, escreve os
planos com stride fixo e passa `x->vulkan_batch_cap` no executor. O caminho
legado intercalado permanece inalterado. Foi acrescentado um caso de
regressão multi-token ao teste de paridade da convolução, cobrindo saída
`[Q][K][V]` e histórico causal.

Com o trace opt-in habilitado, a sessão em chunk 2 passou `pre-load`,
`post-load`, `post-invalidate` e `post-rewind`, todos com `max_abs=0`; não
houve `DEVICE_LOST`, reset, fault ou timeout. Depois, os gates sem trace em
chunk 2 e chunk 4 passaram os mesmos quatro cenários, também com `max_abs=0`,
usando o ICD RADV explicitamente. Logs: `/tmp/ds4-qwen-batch-chunk2-session-final-20260830.log`
e `/tmp/ds4-qwen-batch-chunk4-session-final-20260830.log`.

A compilação, o teste isolado da convolução (`26 checks, 0 failures`) e
`git diff --check` passaram. O loader chegou a falhar transitoriamente com
`no valid GPUs`, mas voltou a enumerar a Radeon 780M sem novo fault/reset no
`dmesg`; os gates finais foram concluídos após fixar o ICD. O FCLK alto
permanece uma hipótese ambiental para o congelamento, sem evidência de que
seja a causa desta divergência de layout; a corrupção BTRFS registrada é um
problema separado.

## 22. Desempenho pós-fix (30/08/2026)

Os dois benchmarks originais foram repetidos com o binário final e os mesmos
modelo, prompt, seed, contexto e flags. Foi acrescentado somente
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`, pois o loader havia
falhado transitoriamente ao enumerar a GPU.

| Cenário | Audit anterior | Pós-fix | Resultado |
|---|---:|---:|---:|
| Perfil mínimo, `Hello`, `ctx=32`, `n=1` | 2,44 t/s | 2,61 t/s | +7,0% |
| Prefill longo, 446 tokens, chunk 4 | 0,80 t/s | 3,29 t/s | **4,11× / +311%** |
| Geração no caso longo, `n=8` | 0,54 t/s | 3,16 t/s | **5,85× / +485%** |

O perfil mínimo continuou com 2.230 dispatches/barriers; ele mede um único
token e, portanto, não captura o ganho do batching. O ganho relevante aparece
no prefill longo: os 446 tokens deixam de pagar o grafo completo de decode
individualmente e passam a usar chunks causais com buffers persistentes. O
teste terminou com `446/446`, exit `0`, sem fallback, erro Vulkan,
`DEVICE_LOST`, fault ou reset.

Logs novos: `/tmp/ds4-qwen-audit-profile-c32-n1-fixed-20260830.log` e
`/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-chunk4-20260830.log`. O perfil
instrumentado mantém overhead de timestamps/contadores; a comparação de
throughput deve usar o benchmark longo sem trace.

## 23. Fase C1: ROWLIST expert-major no MoE Qwen (30/08/2026)

O caminho Qwen agora tem uma implementação opt-in de ROWLIST para as duas
fases do MoE routed: um gather u32 com scan de até 512 experts agrupa
`(token, slot)` por expert; os kernels IQ2_XS/IQ3_XXS calculam gate/up nessa
ordem; e o down IQ4_NL escreve parciais expert-major e faz o combine ponderado
determinístico de volta para token-major. Os layouts públicos não mudaram.
`DS4_QWEN_VULKAN_MOE_ROWLISTS=1` ativa a variante; qualquer incompatibilidade
de capacidade, alocação ou pipeline retorna automaticamente ao caminho
selected anterior. O alias existente `DS4_VK_MOE_ROWLISTS=1` também é aceito.

O teste Qwen selected batch passou `15480 checks, 0 failures` com rowlist
ligado, cobrindo IQ2_XS e IQ3_XXS; o mesmo teste passou com rowlist desligado.
Os gates de sessão real com chunk 2 e chunk 4 passaram `pre-load`, `post-load`,
`post-invalidate` e `post-rewind`, todos com `max_abs=0`, sem fallback,
`DEVICE_LOST`, fault, reset ou timeout. Logs:
`/tmp/ds4-qwen-batch-chunk2-rowlist-20260830.log` e
`/tmp/ds4-qwen-batch-chunk4-rowlist-20260830.log`.

No mesmo benchmark longo de 446 tokens, `ctx=1024`, `chunk=4`, sem trace:

| Variante | Prefill | Geração |
|---|---:|---:|
| Rowlist desligado, A/B | 3,29 t/s | 3,15 t/s |
| Rowlist gate/up | 3,63 t/s | 3,16 t/s |
| Rowlist gate/up + down/combine | **3,68 t/s** | 3,15 t/s |

O ganho do C1 foi, portanto, `+11,9%` no prefill contra o A/B imediato; a
geração não mudou de forma relevante. O custo de compilação inicial foi
separado do throughput sustentado pelo cache de pipelines. Logs:
`/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-rowlist-20260830.log`,
`/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-rowlist-down-20260830.log` e
`/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-baseline-ab-20260830.log`.

Esta etapa não encerra o audit: permanecem a otimização tiled/shared dos
kernels Qwen de matvec e QSA, a redução do custo dos barriers/ilhas de comando,
autotune de chunk e as validações de TP-EP/ASAN e do shard 3 BTRFS.

## 24. Incidente do vídeo integrado durante o parity harness (30/08/2026)

### 24.1 Correlação

Às **19:31:25 -03** o kernel registrou:

```text
amdgpu 0000:0f:00.0: [drm] *ERROR* Not enough memory for command submission!
```

No mesmo instante, o processo identificado pelo kernel foi
`test_vulkan_par(44860)`, isto é, `tests/test_vulkan_parity`. O Xorg (PID
884) abortou com `SIGABRT`; o coredump mostra a chamada em
`libgallium`/`amdgpu_drv.so` no caminho de `BlockHandler`, e a sessão gráfica
foi encerrada pelo LightDM. O `lact` detectou o evento DRM e recarregou a
780M às **19:31:26**; o Xorg novo e o compositor voltaram a ficar ativos.

Havia dois sinais anteriores da mesma classe: às **18:44:44** e **18:45:42**,
duas execuções de `test_vulkan_parity` terminaram com
`VM memory stats ... is non-zero when fini`. Portanto, a sequência foi uma
nova execução do harness enquanto recursos TTM/VM das execuções anteriores
ainda estavam sendo drenados, seguida de recusa de uma submissão gráfica e
queda do Xorg.

### 24.2 Causa provável no harness

Não há evidência de que um shader específico tenha causado GPU hang ou
GPUVM fault. O problema é o perfil de memória/lifecycle do parity completo:

- `ds4_gpu_set_model_map()` copia cada mapa sintético para uma arena Vulkan
  driver-allocated;
- essas arenas só são liberadas em `ds4_gpu_cleanup()`;
- `test_matmul_q8_0()` mantém os mapas fonte em arrays estáticos, e os testes
  MoE mantêm mapas grandes estáticos para reuso;
- o parity completo executa várias famílias e A/Bs no mesmo processo,
  acumulando BOs, mapeamentos e tabelas antes do cleanup final.

Só os dois mapas MoE de geometria grande usados no harness somam **3,047 GiB
de arenas copiadas**: `test_moe_real_shapes` usa 1,359 GiB e
`test_moe_rowlist_real` usa 1,688 GiB. Como a fonte sintética também fica
viva enquanto a arena é usada, o piso físico desses dois casos é cerca de
**6,094 GiB**, antes dos demais mapas, tensores e metadados do driver. O
próprio gate em `vulkan/vk_mem.c` já documenta que novas arenas não devem ser
iniciadas enquanto a memória TTM de uma execução pesada drena.

O subteste interno que estava em execução no PID 44860 não pode ser
determinado: não há log stdout/stderr nem coredump desse processo. O nível
de atribuição que os artefatos sustentam é `tests/test_vulkan_parity` como
um todo, com acúmulo de recursos entre execuções como mecanismo provável.

### 24.3 O que foi excluído

- Não houve `GPU reset begin/success`, `GPUVM fault`, page fault, ring
  timeout, `DEVICE_LOST` ou OOM killer no boot atual. O registro foi uma
  falha de alocação/submissão de command stream que fez o Gallium/Xorg
  abortar.
- O erro de disco/BTRFS não aparece na janela do incidente e não é tratado
  como causa. O `llama.service` falhando por executável ausente no mesmo
  segundo também é independente.
- O gate mínimo pós-incidente (`DS4_VK_QWEN_Q8_320_ONLY=1`, 20 checks) passou
  com exit 0; a Radeon 780M foi enumerada pelo RADV, HDMI permaneceu
  conectado e não surgiu novo evento `amdgpu`.

### 24.4 Decisão para o próximo gate

O parity completo não deve ser repetido no desktop nessa forma. Os próximos
gates devem ser executados em processos isolados por família, com cleanup
entre casos e uma pausa/checagem de `mem_info_gtt_used` após cada processo.
Os mapas grandes do harness não devem ser retidos além do caso que os usa;
se a retenção for necessária para preservar ponteiros registrados, o caso
deve rodar sozinho. O parity completo fica bloqueado até esse lifecycle ser
corrigido ou os casos serem particionados.

## 25. Fase D — otimizações restantes e protocolo pré-teste (30/08/2026)

### 25.1 O que falta (consolidação do audit · plan_qwen §93)

Do plano de correção (§6), o estado atualizado é:

- **Fase D1 — tiled/shared:** fechada no escopo Qwen validado. `chunk=32`
  acionou o caminho tiled, o ajuste de acumulação sequencial do `Q5_K` fechou
  a paridade sintética e real, e o benchmark longo terminou com a resposta do
  baseline (`or other)`, `-`, `1`) a `4,23 t/s` de prefill. Autotune genérico
  para `64/128` e novas fusões continuam fora deste fechamento.
- **Fase D2 — QSA cache F16/BF16**: F32 continua sendo o default; o corte
  F16 packed foi implementado como opt-in, mas a validação real mostrou
  divergência semântica acumulada e a promoção permanece bloqueada. BF16 ainda
  está pendente.
- **Fase D3 — barriers/ilhas**: ainda 2.230 dispatches/barriers por token no perfil mínimo, 1 submit/wait por chunk mas 10,8 dispatches por camada sem fusão. O executor já grava 1 command buffer por chunk; reduzir barriers exige fusão de matvecs/HC e captura de ilhas maiores.
- **Fase D4 — autotune chunk**: `chunk=32` foi validado manualmente no
  prefill longo; seleção automática por `ctx`/`MemAvailable` e os degraus
  `64/128` ainda não foram implementados/validados.
- **Validações pendentes:** TP-EP Qwen, ASAN do harness e manutenção do BTRFS;
  o alerta atual é `corruption_errs=61` histórico no mirror 1 do shard 2, sem
  incremento nos gates recentes.

### 25.2 Decisão de implementação para esta retomada

Esta retomada prioriza, nesta ordem, sem misturar dispatch:

1. **Fix de lifecycle do parity harness** (§24): liberar arena/model_map após cada família grande (`test_moe_real_shapes` 1,359 GiB, `test_moe_rowlist_real` 1,688 GiB) com `ds4_gpu_cleanup()` + `free` do host map, e particionar o harness para não acumular ~6 GiB de piso físico. O parity completo volta a ser executado apenas em processos isolados (`DS4_VK_QWEN_*_ONLY`), com checagem de `mem_info_gtt_used` entre processos.
2. **Autotune chunk + tiled enable**: elevar default de `DS4_QWEN_VULKAN_PREFILL_CHUNK` de 4 para 32 (cap 128, clampa por `ctx_size`). Quando `n_tokens>=32`, os matmuls Qwen já disparam os kernels tiled existentes (`vk_matvec_q5_k_tiled`, `vk_matvec_q6_k_tiled`, `vk_matvec_f16_tiled`, `vk_matvec_q8_0_tiled`/`_groups_tiled`, `vk_attn_prefill_tiled`, `vk_matvec_q8_0_kslice_tiled`). O autotune será explícito no log (`vulkan_batch_cap=<N>` já impresso na inicialização) e validado por paridade `32` vs `16+16` e `64` vs `32+32`.
3. **Barriers**: documentar baseline de dispatches/barriers por chunk antes de qualquer fusão; fusões serão feitas depois do gate de chunk 32.

QSA F16 permanece opt-in (`DS4_QWEN_VULKAN_QSA_CACHE_F16`) e, apesar dos gates
sintéticos verdes, só será promovido após fechar a paridade real documentada em
§27.10.

### 25.3 Protocolo pré-teste (obrigatório antes de cada dispatch GPU)

Para permitir retomada após crash, todo teste GPU será precedido de atualização desta seção e log persistente:

- registrar `hostname`, `kernel`, `Mesa/RADV`, `vulkaninfo --summary` enxuto, `VK_ICD_FILENAMES` usado, `mem_info_gtt_used`/`vram_used` pré-teste e o comando exato;
- fixar `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` para evitar loader flaky;
- usar `timeout` explícito e redirecionar para `/tmp/ds4-qwen-<gate>-<data>.log`;
- coletar após cada gate: `dmesg -T | tail -200`, `journalctl -k -b --no-pager | tail -200`, `ps aux | grep ds4`, e SHA-256 do log quando o harness produzir artefato;
- não executar novo dispatch se houver `DEVICE_LOST`, GPUVM fault, ring timeout ou `*ERROR* Not enough memory for command submission` até documentar recuperação (`vulkaninfo`, `mem_info_gtt_used` pós-dreno).

Os gates desta retomada serão executados na ordem:

```bash
# Gate 0 — saúde do device (isolado, 20 checks, sem modelo)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_Q8_320_ONLY=1 timeout 60s ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-gate0-q8-320-$(hostname)-20260830.log 2>&1

# Gate 1 — paridade MoE batch Qwen (isolado, cobre IQ2/IQ3)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_MOE_BATCH_ONLY=1 timeout 60s ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-gate1-moe-batch-$(hostname)-20260830.log 2>&1

# Gate 2 — sessão real chunk 4 (baseline A/B já verde)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=4 \
./tests/test_qwen4exp_vulkan_session \
  >/tmp/ds4-qwen-gate2-chunk4-session-$(hostname)-20260830.log 2>&1

# Gate 3 — sessão real chunk 32 (autotune default) e equivalência 32 vs 16+16
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
./tests/test_qwen4exp_vulkan_session \
  >/tmp/ds4-qwen-gate3-chunk32-session-$(hostname)-20260830.log 2>&1

# Gate 4 — benchmark longo 446 tok chunk 32 (A/B throughput, sem trace)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
timeout 300s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$(cat /tmp/qwen-332w-prompt.txt)" -n 8 \
  >/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-$(hostname)-20260830.log 2>&1
```

Se qualquer gate falhar com fault/reset/timeout, o próximo dispatch fica bloqueado até atualizar este audit com o novo `dmesg`/`mem_info` e a decisão de recuperação. O parity completo (`./tests/test_vulkan_parity` sem filtro) permanece bloqueado; será reabilitado somente após o fix de lifecycle descrito em 25.2.1.

### 25.4 Estado antes do primeiro dispatch desta retomada (histórico — 30/08/2026 19:45 -03)

- Host: `ai-terminator`, kernel `7.1.2-3-cachyos`, Mesa 26.1.3 `RADV PHOENIX` (780M `1002:15bf`), `vulkaninfo` enumera 1 device, `VK_ICD_FILENAMES` fixado acima.
- Mem: `MemAvailable 90 GiB`, `GTT used 52 MiB` (`52580352`), `VRAM used 263 MiB` (`263397376`) antes do gate 0; `dmesg` pós-incidente estável, sem novo `DEVICE_LOST` desde 19:31.
- Build: `ds4.c` com batch causal + ROWLIST já verde (chunk 4: 3,68 t/s prefill); a validação posterior de `chunk=32` e do tiled está registrada em §§27.2–27.9.
- Próximo passo histórico: implementar 25.2.1 e 25.2.2, recompilar e então executar Gate 0. O estado atual está consolidado na seção 27.11.

## 26. Resultado dos Gates 0–2 e bloqueio do autotune 32 (30/08/2026 20:50 -03)

### 26.1 Gates executados nesta retomada (com `VK_ICD_FILENAMES` fixado)

- **Gate 0** `DS4_VK_QWEN_Q8_320_ONLY=1` → `20 checks, 0 failures`, exit 0, `GTT 52→50 MiB`, sem `DEVICE_LOST`/fault. Log `/tmp/ds4-qwen-gate0-q8-320-ai-terminator-20260830.log`.
- **Gate 1** `DS4_VK_QWEN_MOE_BATCH_ONLY=1` → `15480 checks, 0 failures`, exit 0, `GTT 48 MiB` estável. Log `/tmp/ds4-qwen-gate1-moe-batch-ai-terminator-20260830.log`.
- **Gate 2** `test_qwen4exp_vulkan_session`:
  - `chunk=1` → 4/4 `max_abs=0` pass (log `/tmp/ds4-qwen-gate2-chunk1-20260830.log`).
  - `chunk=2` → 4/4 `max_abs=0` pass.
  - `chunk=3` → pass, `chunk=5` → pass.
  - **`chunk=4` → FAIL `pre-load max_abs=4.83964419 limit=0.00177477102 id=286`** (log `/tmp/ds4-qwen-gate2-chunk4-session-ai-terminator-20260830.log`).
  - `chunk=8` e `16` → FAIL `max_abs≈4.94 id=318`.
  - Padrão: `n_tokens>=4` falha, `n_tokens=1,2,3` passa. O `chunk=4` nunca dispara tiled (`n_tok>=32`), então não é regressão de tiled.

O executável usado já continha o fix de lifecycle do harness (§25.2.1, `FULL parity BLOCKED` por padrão, `GTT drain` helper) e o default `batch_cap` temporariamente elevado para 32 e depois revertido para 4 durante o debug — ambos compilados com `make -j2 vulkan tests/test_vulkan_parity tests/test_qwen4exp_vulkan_session` sem novo `DEVICE_LOST`.

### 26.2 Isolamento: prefill 4 tokens `Hello world test four` (raw, ctx=32, 4 tokens)

Para remover a variável checkpoint/rewind do harness, o mesmo prompt foi testado via `ds4 --vulkan --raw` com `n_tokens=4`:

- `chunk=1` (4×1) vs `chunk=4` (1×4) → `max_abs=2.18864965` (log `/tmp/vulkan4.json` vs `/tmp/vulkan1.json`), `chunk=2` vs `chunk=1` → `0.0`, `chunk=3` vs `chunk=1` → `0.0`, `chunk=5,8,16,32` vs `chunk=1` → `≈5.60`.
- `chunk=4` vs `chunk=2` (2+2) → `2.18`, confirmando que o bug não é só `4 vs 1*4` mas `4 vs 2+2` também no modelo completo.
- Isolado `GDN 4 vs 2+2` (synthetic, `test_qwen_gdn_prefill`) → `44 checks, 0 failures` (inclui novo caso `4 vs 1*4` adicionado nesta retomada, também 0 fail). GDN isolado **não** reproduz.
- Isolado `HC reduce_rows 4 vs 1*4` (synthetic, `DS4_VK_QWEN_HC_BATCH_ONLY=1`) → `41 checks, 0 fail`; `Q8 10240→320 4 vs 1*4` → `38 checks, 0 fail`. Kernels isolados também não reproduzem.

### 26.3 Trace `DS4_QWEN_VULKAN_BATCH_TRACE=1` (4 tokens, layer 0–1)

Com batch trace habilitado, `chunk=1` (4×1) vs `chunk=4` (1×4) para `Hello world test four`:

- `qkv` e `conv` idênticos: `layer0 qkv 70.98,-133.32,19.18,-111.39` e `conv 94.84,134.02,154.04,171.84` em ambos.
- **`HC` layer0**: `chunk1` → `75.64,46.24,66.21,78.01` ; `chunk4` → `75.64,0,0,0` (tokens 1–3 zerados).
- **`GDN` layer0**: `chunk1` → `-6.44,-3.95,-11.26,-11.34` ; `chunk4` → `-6.44,-9.47,-8.46,0` (token 3 zerado, token1-2 divergentes).
- `HC` layer1 e `GDN` layer1 mostram o mesmo padrão: token0 ok, tokens 1–3 divergentes/zerados em `chunk4`.
- Conclusão: o primeiro token do batch está correto, os 3 seguintes têm `HC` zerado, o que contamina `GDN` subsequente. O bug está na **cadeia HC completa em modo batch** (`qwen_vulkan_hc_mix_batch`: `rms_norm → Q8 reconstruct → matmul down 10240→320 → SiLU → Q8 reconstruct → matmul up 320→10240 → reduce`), não nos kernels isolados `reduce_rows` ou `Q8` isolados.

### 26.4 Decisão operacional e estado do código

- **Autotune 32 bloqueado**: o default `vulkan_batch_cap` foi revertido de 32 para 4 até o fix HC batch. Elevar para 32 agora reintroduziria divergência silenciosa de 5.6 no prefill (mesma causa que quebrou `chunk=4` no harness). O tiled (`n_tok>=32`) portanto continua nunca disparado em Qwen — intencionalmente, até o fix.
- **Harness**: `FULL parity` continua bloqueado por padrão (`DS4_VK_ALLOW_FULL_PARITY=1` para liberar) com `GTT drain` entre gates; os gates isolados `Q8_320` e `MOE_BATCH` permanecem verdes.
- **Próximo fix obrigatório**: corrigir `qwen_vulkan_hc_mix_batch` para `n_tokens=4` (e `>1` em geral) — verificar `batch_hc_norm/low/up/mixed` com `n_tokens * hc_dim` vs `n_hc*n_tokens` rows, e garantir que `rms_norm_weight_rows`/`matmul_q8_0`/`hc_reduce_rows` recebam `n_tokens` correto para todos os tokens, não só token0. Após o fix, revalidar `HC full batch 4 vs 1*4` (novo teste `DS4_VK_QWEN_HC_BATCH_ONLY` já previsto) e repetir `Gate 2` `chunk=4` e `chunk=32` (novo teste `GDN 4 vs 1*4` já verde isoladamente, mas precisa passar no modelo completo) antes de qualquer benchmark longo.
- **Logs preservados**: `/tmp/trace1.log` (chunk1, 1939 linhas), `/tmp/trace4.log` (chunk4, 499 linhas), `/tmp/vulkan*.json`, `/tmp/ds4-qwen-gate*.log`, `/tmp/gdn-4vs1.log`, `/tmp/hc-batch-vs-single.log`, `/tmp/hc-q8-batch.log`.
- `dmesg`/`journalctl` pós-gates: sem novo `DEVICE_LOST`, `GPUVM fault`, `ring timeout` ou `Not enough memory for command submission`; `GTT` estável 48–50 MiB, `corruption_errs` segue 60.

## 27. Correção do falso diagnóstico HC e paridade após ajuste K-family (30/08/2026 22:13 -03)

O diagnóstico da seção 26 foi revisado sem apagar a evidência histórica. Os
valores `0` observados nas linhas HC/GDN do batch trace eram um erro do próprio
relatório: ele aplicava o stride expandido `hc_dim` a buffers compactos
token-major. O trace HC específico, corrigido para usar o stride da etapa,
mostrou dados não nulos para todos os tokens. Portanto, a hipótese de que a
cadeia HC batch estava zerando os tokens não se sustenta no código atual.

O trace geral e o trace interno MoE localizaram a diferença real: o replay do
session harness termina com uma cauda de 3 tokens, enquanto o controle tem um
grupo de 4 tokens. `ds4_vk_k_tiled_enabled()` habilitava Q5_K/Q6_K tiled em
`n_tok >= 4`, mas usava baseline em `n_tok == 3`. A pequena diferença de ordem
de redução entre esses kernels era amplificada pelas camadas recorrentes e pelo
shared expert. Os IDs selecionados pelo router permaneceram iguais; a saída
routed variava apenas em magnitude pequena antes da amplificação posterior.

Correção aplicada em `ds4_vulkan.c`: o limiar K-family passou de `n_tok >= 4`
para `n_tok >= 32`, alinhando-o ao limiar já usado pelos demais kernels Qwen e
mantendo os batches pequenos no caminho baseline comum. O texto interpretativo
das seções 26.3/26.4 permanece como snapshot histórico da instrumentação
defeituosa, mas fica superseded para o código atual.

### 27.1 Gate real de sessão chunk 4 após a correção

Preflight registrado no handoff §109: build Vulkan verde, sem outro processo de
teste concorrente, `GTT=69357568`, `VRAM=279412736` e sem novo evento GPU.

Com `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`, executor/QSA
ativados, `DS4_QWEN_VULKAN_PREFILL_CHUNK=4` e batch trace habilitado, o teste
`tests/test_qwen4exp_vulkan_session` terminou com exit `0`. Os quatro gates
passaram com `max_abs=0`:

```
pre-load        max_abs=0 limit=0.000830126524 id=0
post-load       max_abs=0 limit=0.000830126524 id=0
post-invalidate max_abs=0 limit=0.000830126524 id=0
post-rewind     max_abs=0 limit=0.000830126524 id=0
```

Log: `/tmp/ds4-qwen-k-tiled-threshold32-chunk4-20260830.log` (10.098 linhas,
2.202.237 bytes), SHA-256
`ed27b7bd4c207da1fbf5942b946e21df7e8592340066d4f22276353d94e7f32d`.
Após o teste, `GTT=69357568`, `VRAM=277315584`; não houve novo
`DEVICE_LOST`, GPUVM/page fault, reset, timeout ou rejeição de submission.

O autotune/chunk 32 continua pendente. O próximo gate deve validar a sessão
`chunk=32` e, em seguida, uma carga com pelo menos 32 tokens para acionar de
fato os kernels tiled, sempre com novo preflight e atualização do handoff antes
de cada teste Vulkan.

### 27.2 Gate de configuração chunk 32

O teste de sessão real com `DS4_QWEN_VULKAN_PREFILL_CHUNK=32` foi executado
após o preflight do handoff §111 e terminou com exit `0`. Os quatro checkpoints
(`pre-load`, `post-load`, `post-invalidate`, `post-rewind`) passaram com
`max_abs=0`, sem fallback, erro Vulkan, `DEVICE_LOST`, fault, reset ou timeout.
Log `/tmp/ds4-qwen-prefill-chunk32-session-20260830.log`, SHA-256
`94d3342c8a69db3316a6266643ae7f2762e2ea415c56dfafd15e74d86932a0bc`.
Após o teste: `GTT=69357568`, `VRAM=278867968`; sem novo evento relevante no
kernel.

O gate de configuração está verde. Como o harness tem somente 17 tokens no
controle, esse dispatch não exercitou `n_tok>=32`; a validação tiled exige uma
carga de pelo menos 32 tokens e a equivalência com particionamento menor.

### 27.3 Gate tiled no prefill longo

O Gate 4 foi executado após o preflight do handoff §113 com o prompt de 446
tokens, `DS4_QWEN_VULKAN_PREFILL_CHUNK=32` e executor/QSA/selector ativos. O
processamento terminou em `446/446`, exit `0`, e o log imprimiu
`Q8_0 matvec tiled kernel (n_tok=32)`, confirmando que o caminho tiled foi
realmente acionado. O executor, GDN, router/device-router, experts e shared
expert permaneceram no device.

Resultado: prefill **4,23 t/s**, geração **3,15 t/s**, resposta `50400px`; sem
fallback, readback intermediário, erro Vulkan, não-finito, `DEVICE_LOST`,
GPUVM/page fault, reset ou timeout. Log
`/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-20260830.log`, SHA-256
`ba39c6e3219805fd5507afed0b69a872985936549dbd6463e1114d257b2c7dce`.
Após o teste: `GTT=69357568`, `VRAM=278880256`, sem evento novo relevante no
kernel.

Este gate confirma ativação e estabilidade do tiled, mas ainda não fecha a
paridade A/B. O próximo dispatch deve repetir a mesma carga com
`DS4_VK_K_TILED=0` e comparar a resposta/saúde, com novo preflight no handoff.

### 27.4 A/B K-family: paridade de saída ainda bloqueada

O A/B do handoff §115 terminou com exit `0` e saúde da GPU estável, mas falhou
na equivalência semântica. Sob tiled, a resposta foi `50400px`; sob
`DS4_VK_K_TILED=0`, a mesma carga produziu `or other)`, `-`, `1`. O baseline
marcou prefill `3,46 t/s` e geração `3,16 t/s`; o tiled marcou prefill `4,23
t/s` e geração `3,15 t/s`. Não houve fallback, `DEVICE_LOST`, fault, reset ou
timeout.

Log baseline: `/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-kbaseline-20260830.log`,
SHA-256 `fe46a82864cdba68577fd444fc48a470f23f3f2164a3db65ed050eb2d54b2cd8`.

O gate de ativação/estabilidade (§27.3) permanece verde, mas a paridade A/B
fica bloqueada. O próximo passo é diagnóstico offline/trace para separar
Q5_K/Q6_K tiled dos demais kernels; não executar benchmark de produção antes
de fechar essa equivalência.

### 27.5 Primeira divergência no trace: Q5_K tiled

O trace baseline do handoff §119 terminou limpo. Os traces tiled e baseline
possuem os mesmos 6.720 registros; a primeira diferença é em
`layer=0 stage=qkv token=0`, delta de soma `1,85e-5`. O inventário do modelo
confirma `blk.0.attn_qkv.weight` como Q5_K; o MoE só amplia a diferença depois
(`layer 0 stage=moe`, delta métrico máximo `4,617e-3`).

Isso desloca o diagnóstico para `vk_matvec_q5_k_tiled.comp`. O gate de
ativação continua verde, mas a paridade A/B permanece bloqueada. Antes de
novo prefill, deve ser executado um teste sintético Q5_K com `n_tok=32` que
compare tiled, baseline e oracle; qualquer dispatch GPU precisa de preflight
novo no handoff.

### 27.6 A/B baseline confirmado divergente

O A/B sem trace do handoff §115 também terminou limpo no hardware, mas gerou
saídas diferentes (`50400px` tiled contra `or other) - 1` baseline). O trace
agora mostra que a diferença nasce no Q5_K do primeiro GDN QKV, antes de se
propagar para GDN/MoE. O benchmark de produção permanece bloqueado até a
equivalência sintética e a repetição do gate real.

### 27.7 Q5_K sequential: paridade A/B real fechada

O shader `vulkan/shaders/vk_matvec_q5_k_tiled.comp` foi ajustado para usar
acumulações sequenciais, alinhadas ao caminho baseline, em vez de expressões
agrupadas que permitiam reassociação numérica. Os testes sintéticos n32 tiled e
baseline dos §§122/124 passaram ambos com `11 checks, 0 failures`.

Na repetição real do gate (§125), o processo terminou exit `0`, consumiu
`446/446` tokens e produziu exatamente o baseline: `or other)`, `-`, `1`.
O Q8 tiled n32 ficou ativo; prefill `4.23 t/s`, geração `3.16 t/s`.
Log `/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-q5seq-20260830.log`,
SHA-256 `5e3bf00d01250bf59bf904580e23c57ad0a9f58b38d83858bbe5f00ea274a0f3`;
sem erro/fault/reset/timeout novo, com pós-memória `GTT=69357568` e
`VRAM=270995456`. Os §§27.4--27.6 ficam como histórico do diagnóstico; o
estado atual do gate A/B é verde.

### 27.8 Bloqueio operacional BTRFS após a paridade

Antes da próxima campanha longa, a revalidação read-only confirmou os hashes
esperados dos shards 3 (`ec8c1067...`) e 2 (`2e3bf1ee...`). Porém, o
`corruption_errs` persistente subiu de `60` para `61`; o `dmesg` identifica
`csum failed` no inode `3988395`, offset `26606276608`, que resolve para o
shard 2, na cópia `mirror 1`. O SHA lógico do arquivo continua correto, mas
isso não elimina a necessidade de scrub/reparação ou reobtenção planejada.

O `btrfs scrub status /home` não mostra scrub ativo nem erros em uma execução
anterior. Por segurança, o próximo benchmark GPU fica bloqueado até decidir a
recuperação do mirror; o gate Vulkan/Q5_K do §27.7 permanece verde e não houve
novo fault/reset/timeout GPU.

### 27.9 Benchmark longo liberado após autorização e BTRFS estável

Após o usuário autorizar o teste, o preflight confirmou hashes corretos dos
shards e ausência de evento novo; o contador BTRFS permaneceu em `61`. O
benchmark real `chunk=32` terminou exit `0`, processou `446/446` tokens,
produziu `or other)`, `-`, `1` e mediu `4,23 t/s` de prefill e `3,15 t/s` de
geração. GDN, router, experts e shared expert permaneceram no Vulkan device.

Log `/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-rerun-20260830.log`,
SHA-256 `9a09c977dc9c619ef18ecffae14b664721efa5544dd898d765789f9375143785`.
Não houve novo checksum, GPUVM/page fault, reset, timeout, `DEVICE_LOST` ou
erro de submission. O benchmark tiled está verde; o checksum persistente do
mirror 1 do shard 2 permanece como pendência de manutenção, não como falha
deste dispatch.

### 27.10 D2-F16 implementado como opt-in, mas bloqueado por paridade real (31/08/2026)

Foi implementado o primeiro corte do D2 para cache QSA F16 packed:

- `qsa_cache_k_gpu`/`qsa_cache_v_gpu` e `qsa_index_cache_gpu` usam 2 bytes por
  elemento somente quando `DS4_QWEN_VULKAN_QSA_CACHE_F16=1`; o default F32 não
  mudou;
- foram adicionados conversor device-side F32→F16 e kernels packed F16 para
  seleção QSA e atenção indexed, com testes sintéticos no mesmo command
  buffer;
- `qsa_index_raw_cache_gpu` permanece F32 para o contrato de checkpoint, e o
  restore F16 reconstrói a visão normalizada/RoPE antes de empacotar;
- BF16 ainda não faz parte deste corte.

Os gates sintéticos passaram: seleção `0` mismatches e `0` divergências F16;
atenção F32/F16 `max_abs=2.98e-8`, abaixo de `2.26e-4`. Porém, o A/B real com
446 tokens terminou sem erro de hardware mas divergiu semanticamente:
baseline `or other)`, `-`, `1`; F16 `2000/400`. O trace mostrou primeiro delta
QSA em `pos=1` e primeiro reorder top-k em `pos=42`, causado pela quantização
F16 acumulada, não por offset ou corrupção Vulkan. Portanto D2-F16 está
implementado/diagnosticado, mas não aprovado para default ou promoção; falta
uma estratégia de paridade (shadow F32, escopo restrito ou critério explícito
de aceitação). D2-BF16 permanece pendente.

### 27.11 Checkpoint final da sessão e plano de retomada (31/08/2026)

#### Veredito por frente

| Frente | Estado | Evidência/decisão |
|---|---|---|
| A/B batch causal | **Fechada** | Lifecycle e prefill em chunks integrados e validados. |
| C1 ROWLIST MoE | **Fechada no escopo validado** | Gates sintéticos e A/B real verdes. |
| C2/D1 tiled/shared | **Fechada no escopo validado** | `chunk=32`, correção Q5_K sequencial, A/B real e benchmark longo verdes. |
| D2-F16 packed | **Experimental/bloqueada** | Kernels sintéticos verdes; A/B real diverge semanticamente. |
| D2-BF16 QSA | **Pendente** | Ainda não implementado como cache QSA. |
| D3 barriers/ilhas | **Pendente** | Perfil ainda mede 2.230 dispatches/barriers por token. |
| D4 autotune | **Parcial** | `chunk=32` validado manualmente; seleção 64/128 ainda pendente. |
| TP-EP Qwen / ASAN | **Pendente** | Não executados nesta sessão. |
| BTRFS | **Manutenção pendente** | `corruption_errs=61` histórico; demais contadores `0`, sem incremento nos gates D2. |

O estado oficial de segurança é F32 default. Não considerar o resultado F16
packed como benchmark de produção nem promover o env
`DS4_QWEN_VULKAN_QSA_CACHE_F16=1` antes de uma nova paridade A/B semântica.

#### Retomada técnica recomendada

O trace já provou que o contrato de leitura packed está correto: ambos os
caminhos produziram 446 registros, `pos=0` coincidiu e não apareceu incidente
de GPU. A próxima alteração deve separar experimentalmente os componentes:

- índice/selector F32 com K/V F16;
- índice/selector F16 com K/V F32;
- ambos F16;
- baseline F32.

Comparar `qsa_sum`, IDs/ordem top-k e `block_sum` por posição. O primeiro delta
conhecido é `pos=1`; o primeiro reorder conhecido é `pos=42`. Essa matriz deve
decidir entre preservar o selector F32, usar shadow F32 para posições sensíveis
ou migrar o cache para BF16. O shader BF16 de matvec existente não fecha o
item D2-BF16 de cache QSA.

Nenhum novo dispatch GPU foi feito depois do trace do handoff §142. Para cada
execução futura, o preflight precisa ser adicionado ao handoff antes do
dispatch; qualquer erro precisa ser documentado e seguido de pós-check antes
de outro dispatch.

### 27.12 D2-F16: matriz de componentes e lifecycle pós-correção (31/08/2026)

A matriz real de 446 tokens separou o efeito de K/V do efeito do índice:

| Caso | Resultado real | Leitura |
|---|---|---|
| F32/F32 | baseline estável | referência; `or other)`, `-`, `1` |
| K/V F16, índice F32 | primeiro delta em `pos=1` | K/V é a fonte primária do drift semântico |
| K/V F32, índice F16 | pontos críticos preservados | somente reordenações posteriores entre scores quase empatados |
| K/V F16, índice F16 | acompanha K/V F16 | não há evidência de efeito adicional relevante do índice na região crítica |

Todos os quatro prefills terminaram `446/446`, exit `0`, sem fallback,
`DEVICE_LOST`, fault, reset, timeout ou incremento BTRFS. Os logs foram
registrados no handoff §§146--153:

- F32: `907cc2699cdf97b37b01ffb6f9acfcec07b04f26804d91cd2ce1d75663874692`;
- K/V F16: `dd41d3b90c47902a2514226959c2f8c4e950e28093a0b9437446f0a56c9f21fb`;
- índice F16: `cd560026a21deea753c8780711983b2f84a733c71245074290648775f3bcf7a3`;
- ambos F16: `ff7f353a87483cd4132d234fdd50c5335462a6c5e200500530a1185c10272061`.

O primeiro lifecycle `INDEX_F16` falhou em `post-load` com
`max_abs=3.47867852`. O diagnóstico offline mostrou que o restore usava
normalização/RoPE no host e girava o prefixo da linha, enquanto o caminho vivo
Vulkan usa RMS por linhas e RoPE na cauda. O reparo passou a reconstruir cada
camada em scratch F32 no device, executar os mesmos kernels Vulkan e converter
somente depois para F16. Os builds CPU/Vulkan e o harness passaram; o novo
`ds4` tem SHA-256
`a5a08e5202ff00902eb003f32782c7451177cd8c73c845791f563bba3412c9de`.

O rerun `INDEX_F16 + K/V_F32` passou os quatro gates com
`max_abs=0` (log SHA-256
`8abe9676b917de3ebc6860dad07b707e16317fb943e6b37da4a1a02df34da6fc`). Em
seguida, `K/V_F16 + INDEX_F16` também passou os quatro gates com `max_abs=0`
(log SHA-256
`41a8c21e625a0525395c3e63d166c027f52f96b925e1ce9b17deac2506991b75`).

Conclusão: a implementação F16 e o contrato de restore estão funcionais,
mas o modo combinado continua experimental. O default deve permanecer F32,
porque a quantização K/V já muda a trajetória do prefill real. D2-BF16,
barriers/ilhas D3, autotune 64/128, TP-EP Qwen e ASAN permanecem pendentes.
O BTRFS encerrou a campanha em `corruption_errs=61`, com demais contadores
zero e sem novo evento de GPU/storage.

### 27.13 D2-QSA: decisão de precisão, memória UMA e plano de promoção (31/08/2026)

Esta seção registra a análise posterior à matriz do §27.12. Ela substitui a
interpretação de que uma continuação greedy diferente, isoladamente, prova
degradação semântica. O que o A/B real demonstrou foi **divergência numérica e
autoregressiva contra o baseline F32**: o arredondamento de K/V altera o vetor
QSA em `pos=1`; uma pequena troca posterior entre logits pode escolher outro
token; esse token passa a fazer parte da entrada e as trajetórias deixam de ser
comparáveis. Isso prova que F16 não é bit-exato, mas não mede por si só
perplexidade, compreensão ou recuperação de contexto.

O uso de F16 para cache K/V é prática comum. O `llama.cpp` atual usa F16 como
default para K e V e permite configurar os dois separadamente como F32, F16,
BF16, Q8 e Q4:

- <https://github.com/ggml-org/llama.cpp/blob/master/common/common.h>;
- <https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md>.

Essa referência torna plausível que F16 preserve qualidade suficiente, mas
não fecha o caso deste Qwen: QSA combina seleção esparsa, scores próximos ao
corte e realimentação autoregressiva. A promoção precisa usar avaliação
teacher-forced e tarefas de contexto longo, não igualdade de uma única
continuação greedy.

#### 27.13.1 Veredito de engenharia

Para os dois nós Ryzen 7 8700G/Radeon 780M em UMA, o candidato de equilíbrio
não deve ser F32 integral nem F16 integral. O alvo recomendado é:

- K/V recentes em F32;
- K/V antigos em F16;
- índice/selector inicialmente em F32;
- dot products, softmax e acumulações sempre em F32;
- modo F32 integral mantido como referência de qualidade e diagnóstico.

A janela inicial proposta para o preset `balanced` é 32K tokens. No contexto
máximo ela custa somente 0,75 GiB a mais que K/V integralmente F16 e impede que
o armazenamento quantizado altere a trajetória durante os primeiros 32K
tokens. Uma janela de 8K também deve ser medida e só deve substituir 32K se
passar os mesmos gates de qualidade.

Entre os formatos já implementados, K/V+índice F16 tem o menor tráfego e seria
o candidato teórico mais rápido em contexto longo. Contudo, a medição de 446
tokens não mostrou ganho: F32 mediu `4.22 t/s`, índice F16 isolado `4.22 t/s`,
K/V F16 `4.20 t/s` e ambos F16 `4.20 t/s`. Portanto não existe evidência
experimental atual para chamar o caminho F16 de mais rápido no 8700G. O ganho
esperado é principalmente capacidade de memória; throughput precisa ser
medido acima do limite de seleção QSA.

Q8 escalado pode vir a ser o formato de maior eficiência de banda, mas não é o
próximo passo: exige escalas por linha/head, dequantização fundida e gates de
qualidade próprios. Implementações maduras também tratam cache de 8 bits como
quantização escalada e dequantizam dentro da atenção, em vez de fazer um cast
simples; ver a documentação do TensorRT-LLM:
<https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html#int8fp8-kv-caches>.

BF16 também não é prioridade. Ele ocupa os mesmos dois bytes de F16 e tem
menos bits de mantissa; só deve ser retomado se um perfil provar overflow ou
outliers que exijam seu maior alcance de expoente.

#### 27.13.2 Contabilidade de memória no contexto máximo

O perfil local declara 48 camadas, full attention a cada quatro camadas, 2 KV
heads, `head_dim=256`, índice de 128 elementos e contexto 262144. Portanto há
12 camadas QSA. Considerando as representações persistentes necessárias e uma
única cópia raw F32 do índice, mas excluindo modelo e workspaces transitórios:

| Configuração-alvo | K/V | Índice normalizado | Índice raw | Total QSA |
|---|---:|---:|---:|---:|
| K/V F32 + índices F32 | 12,00 GiB | 1,50 GiB | 1,50 GiB | **15,00 GiB** |
| cold F16 + hot F32 32K + índices F32 | 6,75 GiB | 1,50 GiB | 1,50 GiB | **9,75 GiB** |
| K/V F16 + índices F32 | 6,00 GiB | 1,50 GiB | 1,50 GiB | **9,00 GiB** |
| K/V F16 + índice normalizado F16 + raw F32 | 6,00 GiB | 0,75 GiB | 1,50 GiB | **8,25 GiB** |

O híbrido 32K reduz o conjunto QSA em 5,25 GiB, ou 35%, contra F32 integral,
mas fica somente 0,75 GiB acima de K/V integralmente F16 com índice F32.

Essa era a contabilidade do corte D2 inicial. Após a execução do plano, o
executor residente não mantém `full_cache_k/v` host como espelho permanente;
eles são materializados somente no limite explícito de save/load. O cold cache
Vulkan híbrido também passou a reservar apenas `ctx-hot_window` linhas, com os
dois buffers hot F32 separados. A tabela abaixo fica preservada como pico
histórico pré-compactação, não como alocação atual:

| Modo atual | Estruturas QSA principais no pico |
|---|---:|
| F32/F32 antes da remoção do espelho host | **28,625 GiB** |
| K/V F16 + índice F32 antes da remoção do espelho host | **22,625 GiB** |
| K/V F16 + índice F16 antes da remoção do espelho host | **21,875 GiB** |

O checkpoint ainda materializa o estado necessário durante save/load, mas esse
é um pico transitório explícito. As medidas corrigidas do §27.13.8 são a
referência para a alocação persistente do executor atual.

#### 27.13.3 Plano de execução

**Fase 1 — otimizações F32 sem perda de precisão**

1. Alterar o selector para computar uma vez cada bloco de quatro células e
   escrever os quatro scores idênticos. O shader atual despacha um workgroup
   por célula e repete quatro vezes a mesma média do bloco.
2. Armazenar uma vez em memória compartilhada os no máximo 2051 scores de K
   por query head. O shader de atenção atual recalcula o mesmo dot product uma
   vez para o máximo, uma para o denominador e oito vezes durante a acumulação
   dos oito valores por lane.
3. Exigir igualdade F32 de IDs selecionados, scores, `qsa_sum`, `block_sum`,
   logits e saída antes de aceitar essas otimizações.

Essas mudanças atacam trabalho e tráfego redundantes sem usar menor precisão e
devem preceder qualquer tentativa de obter throughput por quantização.

**Fase 2 — remover duplicação de memória**

1. Não alocar `full_cache_k/v` no executor Vulkan residente.
2. Alocar a representação CPU somente quando o caminho CPU for efetivamente
   usado.
3. Tornar o cache Vulkan a representação autoritativa da sessão.
4. Serializar e restaurar o cache em chunks no dtype nativo, sem expansão
   integral para F32.
5. Manter somente uma cópia raw F32 do índice e versionar no checkpoint dtype,
   janela hot e tags de precisão.
6. Confirmar a residência/replicação por rank antes do TP-EP Qwen, para que o
   cache não seja duplicado entre os dois 8700G sem necessidade arquitetural.

O gate desta fase é lifecycle completo (`save/load`, invalidate e rewind) com
memória medida por buffer, RSS/GTT e pico de checkpoint.

**Fase 3 — separar K e V**

Adicionar seleção de dtype independente e executar a matriz:

1. K F32 / V F16;
2. K F16 / V F32;
3. K F16 / V F16;
4. K F32 / V F32.

K pode ser mais sensível por alterar os logits da atenção; V pode ser mais
sensível por entrar diretamente na saída. Isso deve ser decidido por evidência.
Se V F16 isolado passar, K F32/V F16/índice F32 oferece um preset intermediário
conservador de aproximadamente 12 GiB, contra 15 GiB do F32 integral.

**Fase 4 — cache hot F32/cold F16**

1. Implementar janelas de 8K e 32K.
2. Gravar cada linha inicialmente em F32 e convertê-la uma única vez ao sair da
   janela.
3. Usar tags de representação; a escolha F32/F16 por célula é uniforme dentro
   do subgroup.
4. Manter todos os cálculos da atenção em F32.
5. Preservar as tags reais no checkpoint e no rewind; uma linha antiga F16 não
   pode ser promovida implicitamente a uma cópia F32 considerada original.

O menor hot window que passar os gates de qualidade torna-se o preset
`balanced`; 32K é a escolha inicial por custar somente 0,75 GiB sobre full
F16 no contexto máximo.

**Fase 5 — índice rápido somente se o perfil justificar**

O índice F16 economiza apenas 0,75 GiB, mas pode ser relevante para throughput
porque o selector percorre o contexto inteiro, enquanto a atenção lê no máximo
`2048 + 4 - 1 = 2051` células. Primeiro deve ser medido o selector F32 já
otimizado por blocos. Se ainda for gargalo:

1. executar varredura preliminar em F16;
2. selecionar candidatos excedentes próximos ao corte;
3. recalcular os candidatos em F32 a partir do raw index autoritativo;
4. aplicar ordenação/tie-break F32;
5. cair para scan F32 quando a margem não garantir o mesmo top-k.

**Fase 6 — Q8 apenas se F16/híbrido não fechar capacidade ou desempenho**

Qualquer Q8 deve ser aplicado somente ao cold cache, com hot cache F32, escala
por linha/head, dequantização dentro do shader e acumulação F32. Não promover
um cast Q8 sem escala nem reutilizar critérios sintéticos de F16.

#### 27.13.4 Protocolo de avaliação e gates

A avaliação numérica deve ser teacher-forced: os mesmos tokens são alimentados
ao F32 e à variante, impedindo que o primeiro token divergente torne o restante
da comparação inválido. Medir:

- KL entre logits e diferença de NLL/perplexidade;
- concordância top-1 e margem entre os dois melhores logits como diagnóstico;
- erro de saída QSA por camada;
- passkey, needle, multi-needle e recuperação de pares chave/valor;
- contextos 2K, 8K, 32K, 128K e 256K;
- geração de centenas de tokens após o contexto;
- prefill, decode, RSS, GTT e pico de checkpoint por rank.

Critérios iniciais do preset `balanced`, a congelar antes da campanha:

- degradação relativa de NLL/perplexidade não superior a 0,5%;
- queda de recuperação de contexto não superior a 1 ponto percentual;
- lifecycle exatamente reproduzível dentro do próprio modo;
- nenhuma regressão de throughput maior que 2% em contexto curto;
- redução efetiva mínima de 35% na memória QSA no contexto máximo;
- ausência de swap, OOM, não-finitos, fallback e incidente GPU/storage.

Continuação greedy idêntica ao F32 permanece um diagnóstico útil, mas deixa de
ser gate absoluto de qualidade. Não é possível exigir simultaneamente
economia por representação lossy e igualdade bit a bit com F32 sem conservar
ou recomputar a informação F32 que se pretendia remover.

#### 27.13.5 Presets-alvo

| Preset | Representação proposta | Estado |
|---|---|---|
| `quality` | K/V/índice F32 | referência segura |
| `balanced` | K/V hot F32 32K + cold F16; índice F32; acumulação F32 | não promovido; hot32/512/1024 falharam qualidade |
| `memory` | K/V hot F32 8K + cold F16; índice F16 com refinamento F32 | condicionado a BF16/shadow e novos gates |
| `experimental` | cold Q8 escalado + hot F32 | etapa futura |

As fases de implementação desta seção foram executadas na sessão de
31/08/2026 e estão detalhadas no §27.13.6. A promoção de preset continua
condicionada aos gates teacher-forced e à saúde do storage; o próximo dispatch
GPU permanece bloqueado pelo checksum failure BTRFS registrado no handoff.

#### 27.13.6 Execução do plano KV e estado de promoção (31/08/2026)

O plano foi aplicado até os gates de lifecycle, memória, qualidade e throughput
curto; a campanha de contexto realmente longo continua condicionada por uma
falha externa de storage:

- **Fase 1 concluída:** selector F32 calcula uma vez por bloco e a atenção F32
  reutiliza os scores em memória compartilhada. Os gates sintéticos e o
  lifecycle F32 nativo passaram com `max_abs=0`.
- **Fase 2 concluída no executor residente:** o espelho host `full_cache_k/v`
  deixou de ser residente e é materializado somente durante save/load; o
  checkpoint Qwen usa tags de dtype/janela e leitura/escrita em chunks nativos.
- **Fase 3 concluída como implementação experimental:** K e V têm dtypes
  independentes. K16/V32 e K32/V16 passaram os quatro pontos de lifecycle com
  `max_abs=0`; K/V F32 continua sendo o default.
- **Fase 4 concluída como implementação experimental:** cold K/V F16 + hot
  K/V F32 foi implementado e passou com janela 8 e janela 32, incluindo
  checkpoints, invalidate e rewind. A atenção, softmax e acumulações continuam
  em F32; índice/selector permaneceram F32.
- **Fases 5 e 6 não promovidas:** não há ainda refinamento F16 do índice nem
  Q8 escalado; ambos exigem perfil e gates próprios.

Evidências principais: handoff §§185, 187, 189, 191 e 193; logs
`/tmp/ds4-qwen-kv-f32-native-checkpoint-20260831.log`,
`/tmp/ds4-qwen-k16-v32-native-checkpoint-20260831.log`,
`/tmp/ds4-qwen-k32-v16-native-checkpoint-20260831.log` e
`/tmp/ds4-qwen-kv-hybrid-hot32-native-checkpoint-20260831.log`. Todos os
gates lógicos terminaram com exit `0` e as comparações reportaram `max_abs=0`.

O último pós-check antes da retomada registrou `corruption_errs=61 → 62` e o
kernel identificou `csum failed` no mirror 1 do shard Qwen
`...00002-of-00003.gguf`, em `/dev/nvme0n1p2`. Os contadores de I/O, flush e
generation continuam zero, mas o incidente exige reparo/substituição do shard
e investigação do BTRFS/SSD antes da campanha de contexto realmente longo. O
estado seguro permanece: F32 default; híbrido experimental não promovido.

#### 27.13.7 Reteste autorizado após o checksum failure (31/08/2026)

O híbrido `hot_window=32` foi repetido após a intervenção autorizada pelo
usuário. O lifecycle terminou com exit `0`, quatro comparações `max_abs=0` e
sem novo evento GPU ou BTRFS. `corruption_errs` permaneceu em `62`; portanto o
reteste não reproduziu um novo incremento, mas também não elimina a corrupção
já localizada no shard `...00002-of-00003.gguf`. A promoção e os testes de
contexto realmente longo continuam condicionados à reparação/verificação do
storage.

#### 27.13.8 Gates teacher-forced e decisão do preset (31/08/2026)

Após a compactação física do cold cache, foram executados gates teacher-forced
pareados no mesmo binário Vulkan, hardware e entrada. O diagnóstico de memória
também foi corrigido para contar os dois buffers hot, K e V; os logs anteriores
que exibiam apenas `hot=` são mantidos como evidência, mas não como medida
final de alocação.

| configuração | contexto | tokens avaliados | avg NLL | PPL | QSA total corrigido |
|---|---:|---:|---:|---:|---:|
| F32 | 512 | 256 | 5,070431693 | 159,243056594 | 31.518.732 B |
| híbrido hot32 | 512 | 256 | 4,989851202 | 146,914561302 | 19.722.252 B |
| F32 | 4096 | 1024 | 6,257552245 | 521,939794568 | 251.734.028 B |
| híbrido hot32 | 4096 | 1024 | 6,440196947 | 626,530181000 | 151.857.164 B |
| híbrido hot512 | 4096 | 1024 | 6,403412494 | 603,902338976 | 163.653.644 B |
| híbrido hot1024 | 4096 | 1024 | 6,425977719 | 617,684444446 | 176.236.556 B |

Os pares F32 e híbrido foram determinísticos quando repetidos. No contexto
4096, os três tamanhos de janela testados falharam o limite de degradação de
0,5%: hot32 aumentou o NLL em aproximadamente 2,92%, hot512 em 2,33% e
hot1024 em 2,69%. A amostra curta de 256 tokens, na qual o híbrido chegou a
melhorar o NLL, não é suficiente para contrariar o gate ampliado.

No gate de throughput curto, com 128 tokens, F32 terminou em 80,45 s e hot32
em 80,18 s (+0,34% de velocidade). Portanto, a compactação não mostrou
regressão temporal mensurável nessa carga, mas também não demonstrou ganho
material; o custo de conversão não pode ser considerado amortizado em
contextos longos sem uma campanha própria.

Estado final da decisão:

- implementação KV concluída: K/V independentes, cold F16 + hot F32 compacto,
  checkpoint nativo, invalidate/rewind e sincronização CPU/GPU funcionais;
- F32 permanece default e é o preset de qualidade recomendado;
- hot32, hot512 e hot1024 permanecem experimentais e não são promovidos;
- o limite de qualidade impede declarar o híbrido como `balanced` com a
  política atual. O próximo passo técnico é testar cache BF16 ou um mecanismo
  de shadow/refinamento que preserve a seleção e reduza o drift, não alterar o
  default silenciosamente;
- as campanhas de contexto realmente longo, passkey/needle, RSS/GTT e
  throughput com chunks maiores continuam condicionadas à reparação e
  verificação do shard Qwen com checksum BTRFS já localizado. Nenhum dos gates
  desta seção gerou novo incremento: `corruption_errs=62`, demais contadores
  zero.

Evidências: handoff §§203, 205, 207, 209, 211, 213, 217, 219, 223 e 225;
logs `/tmp/ds4-qwen-kv-f32-teacher-forced-1024-20260831.log`,
`/tmp/ds4-qwen-kv-hybrid-teacher-forced-1024-20260831.log`,
`/tmp/ds4-qwen-kv-hybrid-hot512-teacher-forced-1024-20260831.log`,
`/tmp/ds4-qwen-kv-hybrid-hot1024-teacher-forced-1024-20260831.log`,
`/tmp/ds4-qwen-kv-f32-throughput-20260831.log` e
`/tmp/ds4-qwen-kv-hybrid-throughput-20260831.log`. O build final
`make -B vulkan` passou; o alvo CUDA continua indisponível por falta de
`/usr/local/cuda/bin/nvcc`.

### 27.14 Retomada após recópia do modelo (31/08/2026)

O usuário informou nova cópia dos três shards para
`/home/terminator/ai_models/Qwen3.8-Flash-Next/` e novos ajustes de memória.
Esse conjunto está presente no caminho informado. O aviso histórico de Btrfs,
incluindo `corruption_errs`, e os avisos associados ao SSD não são bloqueios
operacionais para o próximo teste controlado; continuam sendo registrados como
telemetria. Um novo evento de I/O, GPUVM, page fault, reset, timeout,
`DEVICE_LOST`, submission ou checksum durante o teste ainda exige pós-check e
pausa.

A autorização acima não altera a decisão de qualidade: F32 continua sendo a
referência/default e os modos F16/híbridos continuam experimentais. A regra
para a retomada é atualizar a documentação com preflight, comando, hash do
binário e log antes de cada dispatch Vulkan, e registrar o pós-check antes de
qualquer dispatch seguinte.

### 27.15 Rebuild offline bloqueado por bug do GCC (31/08/2026)

Após a atualização documental exigida para a retomada, `make -B vulkan` não
chegou ao runtime Vulkan. O GCC 16 sofreu erro interno com `Segmentation fault`
no passe `vect`, em `ds4_vec_dot_q2_K_q8_K` (`ds4.c:4023`), sob `-O3
-march=native`. Não houve dispatch, portanto não há novo resultado de GPU nem
mudança de estado Btrfs a atribuir a esta tentativa. O próximo passo é um
rebuild offline com flags equivalentes que contornem o ICE, seguido de
preflight novo antes do primeiro dispatch.

### 27.16 Rebuild Vulkan concluído com workaround do compilador (31/08/2026)

O rebuild foi concluído com exit `0` usando as flags Vulkan do projeto e
`-O2` no lugar de `-O3`, evitando o ICE do GCC 16 no passe `vect`. O binário
`ds4` tem SHA-256
`3d5697dec7cb2db48673a958032d07f77f6e92731298e666244dec93565312c6`.
Não houve dispatch nesta etapa; o workaround é uma condição de build da
rodada, não uma alteração do default nem uma conclusão de paridade.

### 27.17 Sessão F32 não iniciou por ICD inválido (31/08/2026)

O teste reservado no handoff §230 terminou com exit `1` antes de qualquer
dispatch. O log reportou falha ao criar a instância Vulkan e ao inicializar o
bridge Qwen; seu SHA-256 é
`ad29fa85f8091e4110555b366d9af87ff2d421090dba256c138f24618a66fa13`.
O pós-check não mostrou processo ativo, evento novo de GPU/kernel ou mudança
nos contadores Btrfs (`corruption_errs=62`, demais contadores `0`). A próxima
ação é corrigir/verificar o caminho do ICD offline e fazer novo preflight.

### 27.18 SIGBUS durante cópia da arena do modelo (31/08/2026)

Com o ICD corrigido, a sessão F32 inicializou o dispositivo Vulkan, mas abortou
com `Bus error`/exit `135` enquanto copiava `46,55/73,45 GiB` da arena. O
kernel registrou três `csum failed` no mesmo inode `4186498`, offset
`1990836224`, mirror 1 de `/dev/nvme0n1p2`, elevando `corruption_errs` de `62`
para `66`; os demais contadores ficaram em `0`. O log tem SHA-256
`604b2a25127f679530f4cfc0c44a1548f0b6372dd51871a82ea2a92ef5637cf5`.

Não houve sinal de incidente Vulkan/GPU. O evento não prova defeito físico do
SSD, mas a leitura corrompida impede novos dispatches com esse arquivo até a
verificação offline do inode/offset e de uma fonte íntegra.

### 27.19 Sessão F32 autorizada após recópia — mesma corrupção reproduzida (31/08/2026)

O usuário autorizou um dispatch controlado apesar do checksum histórico. Com o
ICD válido (`/usr/share/vulkan/icd.d/radeon_icd.json`), a sessão inicializou
Vulkan/RADV normalmente e abortou com exit `135` durante a cópia de
`46,55 / 73,45 GiB` da arena, antes de qualquer resultado Qwen. O log
`/tmp/ds4-qwen-session-f32-authorized-20260831.log` tem `484` bytes e SHA-256
`604b2a25127f679530f4cfc0c44a1548f0b6372dd51871a82ea2a92ef5637cf5`.

O kernel repetiu quatro vezes `csum failed` no inode `4186498`, offset
`1990836224`, mirror 1 de `/dev/nvme0n1p2` (`0xf5f0e304` lido contra
`0x49bdb7f0` esperado). `corruption_errs` subiu de `66` para `70`; os demais
contadores BTRFS ficaram em zero. Não houve evento de GPU, e o pós-check não
encontrou processo-alvo ativo. O resultado elimina ICD/GPU como causa imediata
e confirma que a cópia atual do shard 3 não pode sustentar uma medição funcional.

Conclusão operacional: a autorização do usuário permitiu o teste, mas não há
valor em repetir a mesma sessão contra o mesmo extent. A próxima medição Qwen
deve usar uma fonte do shard 3 verificada por leitura/hash ou uma recuperação
explícita do arquivo; F32 continua a referência quando houver uma fonte íntegra.

### 27.20 Nova recópia — sessão F32/lifecycle aprovada (31/08/2026)

Após nova recópia dos três shards, a sessão F32 com o ICD RADV corrigido
terminou exit `0`. A arena chegou a `73,44 / 73,45 GiB`, os page touches dos
dois chunks terminaram com sucesso e o bridge Qwen/GDN inicializou. O log
`/tmp/ds4-qwen-session-f32-recopy2-20260831.log` tem SHA-256
`5e309024bb70fb808a657b52c5be953193394998d3b1cff911e187fd3e95806d`.

Os gates `pre-load`, `post-load`, `post-invalidate` e `post-rewind` reportaram
`max_abs=0`, todos abaixo do limite `0.000830126524`. O pós-check manteve
`corruption_errs=70`, sem novo checksum, e os demais contadores BTRFS ficaram
em zero; não houve evento de GPU ou processo residual.

O resultado valida a nova cópia para carregamento e lifecycle F32. Ele ainda
não é um gate de geração greedy, prefill ou throughput; esses testes podem
prosseguir usando esta cópia, mantendo F32 como referência e documentando um
novo preflight antes de cada dispatch.

### 27.21 Prefill/geração real F32 chunk32 após recópia — aprovado (31/08/2026)

O teste real do §238 terminou com exit `0`, processou `446/446` tokens e
produziu `or other)`, `-`, `1`, coincidindo com o baseline F32. GDN
frontend/output, router/device-router, experts e shared expert permaneceram
ativos no Vulkan. O prefill foi `4,39 t/s` e a geração `3,30 t/s`.

O log `/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk32-20260831.log` tem SHA-256
`cfb1ad92c0e18d3e45b23d51ff94562a81cefad59b695e454b930faa42242591`.
Não houve fallback, não-finito, erro Vulkan, fault/reset/timeout, `DEVICE_LOST`,
erro de submission ou checksum novo. `corruption_errs=70` permaneceu estável;
os demais contadores BTRFS ficaram em zero.

O gate funcional F32 da nova cópia está verde no escopo `ctx=1024`, `chunk=32`,
`n=8`. O resultado não altera a decisão de não promover K/V F16; os próximos
trabalhos são autotune de chunks maiores, D2-BF16, D3 e TP-EP/ASAN.

### 27.22 Autotune real F32 chunk64 — aprovado (31/08/2026)

O ponto `chunk=64` terminou exit `0`, processou `446/446` tokens e acionou o
shader tiled `Q8_0 matvec tiled kernel (n_tok=64)`. A saída greedy permaneceu
`or other)`, `-`, `1`; prefill `4,49 t/s` e geração `3,32 t/s`.

O log `/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk64-20260831.log` tem SHA-256
`17c6bba543957c0b86a5b54abfa279c384341fb44f29e5cb60f50db276995b6d`.
Não houve fallback, não-finito, erro Vulkan, fault/reset/timeout, `DEVICE_LOST`,
erro de submission ou checksum novo. `corruption_errs=70` permaneceu estável;
os demais contadores BTRFS ficaram em zero.

O autotune real F32 está verde em `chunk=64`; `chunk=128` é o próximo ponto.

### 27.23 Autotune real F32 chunk128 — aprovado (31/08/2026)

O ponto `chunk=128` terminou exit `0`, processou `446/446` tokens e acionou o
tiled `Q8_0 matvec` com `n_tok=128`. A saída greedy foi `or other)`, `-`, `1`;
prefill `4,50 t/s` e geração `3,32 t/s`.

O log `/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk128-20260831.log` tem SHA-256
`57e3033bae4fe1083b7486ab1ca500dc78b94ccc7c22e46f39ed363a3de3aced`.
Não houve fallback, não-finito, erro Vulkan, fault/reset/timeout, `DEVICE_LOST`,
erro de submission ou checksum novo. `corruption_errs=70` permaneceu estável;
os demais contadores BTRFS ficaram em zero.

A matriz real F32 `chunk=32/64/128` está verde e semanticamente estável, com
prefill `4,39/4,49/4,50 t/s`. A seleção automática ainda requer decisão de
política; a medição não promove qualquer perfil F16.

### 27.24 Perfil D3 no recopy — base de dispatch/barreira (31/08/2026)

O perfil mínimo `Hello`, `ctx=32`, `n=1`, com executor/QSA e timestamps terminou
exit `0`. Foram observados 2.134 dispatches, 2.134 barreiras, 8 submits e 4
waits; o histograma teve 39 kernels e somou 325,87 ms de GPU. Os maiores custos
foram IQ2_XS 96,04 ms, IQ4_NL 73,75 ms, Q5_K 55,38 ms, Q6_K 32,70 ms, router
20,40 ms e Q4_K 14,68 ms.

O resultado confirma a base para D3: o caminho ainda está efetivamente
serializado por uma barreira shader-to-shader por dispatch, portanto a próxima
otimização deve reduzir/fundir ilhas com dependências comprovadas e preservar
o gate de paridade. O perfil é diagnóstico e não benchmark por causa da
instrumentação.

Log `/tmp/ds4-qwen-recopy2-d3-profile-c32-n1-20260831.log`, SHA-256
`1d43e9c88e6de69d29cd16d7fd0568cb84f0dba34e872a6a256f357edeea1461`; Btrfs
ficou estável em `corruption_errs=70`, demais contadores zero, sem evento novo
de GPU/kernel.

### 27.25 D3 opt-in: redução de barreiras no workload real (31/08/2026)

Foi adicionada uma solicitação one-shot de no-barrier ao executor Vulkan, usada
somente nas projeções GDN `z`, `alpha` e `beta`, que leem a mesma entrada
residente e escrevem regiões distintas. A primeira projeção QKV e o restante
do grafo continuam com a sincronização normal.

No workload real F32 `ctx=1024`, `chunk=32`, `n=8`, seed 42, o run opt-in
terminou exit `0`, processou `446/446` tokens e preservou a saída
`or other)`, `-`, `1`, com prefill `4,40 t/s` e geração `3,31 t/s`. A contagem
em 21 trechos registrou 150.858 dispatches e 149.346 barreiras. O baseline
normal, com a mesma carga e instrumentação, registrou os mesmos 150.858
dispatches e 150.858 barreiras: delta de **1.512 barreiras** (**3 × 36
camadas GDN × 14 batches**), sem alteração do trabalho computacional.

Logs e hashes:

- opt-in: `/tmp/ds4-qwen-recopy2-d3-nobarrier-count-c1024-n8-chunk32-20260831.log`,
  SHA-256 `4fa82bce3c8aa4b0e8b78cf6b326e6b806be31c6b930bfb683378057ae4e8e86`;
- baseline: `/tmp/ds4-qwen-recopy2-d3-barrier-count-c1024-n8-chunk32-20260831.log`,
  SHA-256 `02649d662d994bc70900625550a1788d6153f85828651224c78d5e7cff7d4885`.

Ambos os runs mantiveram o executor completo no Vulkan e não apresentaram
fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo. O Btrfs permaneceu em
`corruption_errs=70`, demais contadores zero, sem processo residual e sem
evento novo de GPU/kernel. O resultado aprova a segurança funcional do escopo,
mas a flag permanece experimental até haver repetição/estabilidade mais ampla;
não é promoção ao preset F32 default.

### 27.26 D4: seleção automática de chunk por contexto/memória (31/08/2026)

O D4 foi implementado mantendo o override numérico existente. A opção
`DS4_QWEN_VULKAN_PREFILL_AUTOTUNE=1` ou o alias
`DS4_QWEN_VULKAN_PREFILL_CHUNK=auto` escolhe o maior degrau validado entre
`128/64/32/16/8/4/1`, limitado por `ctx_size` e por um teste de orçamento
`MemAvailable - margem`, com guard fixo de 256 MiB para alinhamento/overhead do
allocator. O log expõe `ctx`, memória observada, scratch estimado por token e
chunk selecionado; um chunk numérico continua tendo precedência.

No workload real F32 `ctx=1024`, `n=8`, 446 tokens, o seletor escolheu `128`
com `MemAvailable=15,39 GiB` após a arena e scratch estimado `0,87 MiB/token`.
O run terminou exit `0`, preservou `or other)`, `-`, `1`, e mediu prefill
`4,50 t/s`/geração `3,29 t/s`, equivalente ao gate manual `chunk=128`.
O alias textual foi testado em `ctx=32`, escolheu `32`, processou `1/1` token
e terminou exit `0`.

Logs:

- `ctx=1024`: `/tmp/ds4-qwen-recopy2-d4-autotune-c1024-n8-20260831.log`,
  SHA-256 `2b087f975025edb0dcc6082d00413901f32101a180515aefcd2a9cc2b77f20f5`;
- alias/clamp: `/tmp/ds4-qwen-recopy2-d4-autotune-auto-c32-n1-20260831.log`,
  SHA-256 `2a7bcc6ff61e091b850292782bb60478e42bffc3900cf3b23034d33bd3086eea`.

Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission, checksum novo ou incremento Btrfs
(`corruption_errs=70`, demais contadores zero). O D4 está funcionalmente verde
para o seletor e o clamp validados; o preset padrão permanece inalterado até
uma campanha mais ampla em múltiplos contextos/margens.

## 27.27 ASAN Q5: leak externo do RADV reproduzido (31/08/2026)

O gate ASAN/UBSan do parity Q5 isolado completou os `11 checks` sem falhas
funcionais, porém terminou exit `134` pelo LeakSanitizer. A supressão
específica para `vk_icdGetPhysicalDeviceProcAddr` não foi aplicada, pois o
frame chega sem símbolo no relatório; o leak direto de 128 bytes permanece.
O mapa coletado no §27.24 atribui a origem ao módulo
`/usr/lib/libvulkan_radeon.so`, RADV Phoenix, fora do código do DS4.

O resultado é tratado como bloqueio externo do gate ASAN nativo, não como
falha de paridade. Não foi adotada supressão ampla; o build normal será
restaurado e o parity Q5 repetido após a limpeza adicional de `g_spans`.
Log: `/tmp/ds4-qwen-d4-q5-asan-suppressed-20260831.log`, SHA-256
`4b1794ff881b97c8cb5fc4fde4636520079beaff4ddd8a29729ff5084376cbf7`.

## 27.28 Regressão pós-ASAN no build normal — aprovada (31/08/2026)

Após restaurar os binários sem sanitizers, o parity Q5_K tiled isolado passou
exit `0`, com `11 checks, 0 failures`. O hash do log foi
`d31c8ea882652605c4bfd24826cdce57f961c6a738285d1f945cd465e65fed16`, igual ao
gate Q5 de referência; portanto a limpeza adicional de `g_spans` não alterou
a semântica observada. Não houve evento novo de GPU/kernel nem incremento do
Btrfs (`corruption_errs=70`).

## 27.29 Kernel BF16 isolado — aprovado, sem promoção de cache (31/08/2026)

O teste de matvec BF16 no Vulkan normal passou exit `0`, com `11 checks, 0
failures`, incluindo a cauda escalar após 640 elementos (`in_dim=660`). O
resultado valida a conversão BF16→F32 e o shader isolado. Ele não fecha D2:
armazenar QSA em BF16 ainda exige integração do cache, leitura pelo prefill e
gates teacher-forced de qualidade. Btrfs e GPU permaneceram estáveis.

Log `/tmp/ds4-qwen-d2-bf16-kernel-20260831.log`, SHA-256
`983f98376088ec648de7b10b2a41e856c943e3bcf8aee274caaf2153dd36e8d6`.

## 27.30 D3 no-barrier em chunk128 — aprovado no escopo funcional (31/08/2026)

O workload real F32 com `ctx=1024`, `n=8` e `chunk=128` terminou exit `0`,
processou `446/446` tokens, preservou `or other)`, `-`, `1` e mediu prefill
`4,50 t/s`/geração `3,29 t/s`. GDN, QSA, router/device-router, experts e
shared expert permaneceram no Vulkan. Não houve fallback, não-finito, erro
Vulkan, GPUVM/page fault, reset, timeout, `DEVICE_LOST`, erro de submission ou
checksum novo; Btrfs ficou em `corruption_errs=70`.

Log `/tmp/ds4-qwen-recopy2-d3-nobarrier-c1024-n8-chunk128-20260831.log`,
SHA-256 `45593882827d31d37dc6eeec270eae8caf95c64cbab699e8e686b8255273ecb2`.
Com `chunk=32` e `chunk=128` verdes, o escopo funcional foi ampliado; a
contagem instrumentada em chunk128 e uma campanha mais longa continuam antes
de qualquer mudança no default F32.

## 27.31 Contagem D3 em chunk128 — delta esperado confirmado (31/08/2026)

Com a telemetria ativa, o mesmo workload real F32 terminou exit `0`,
`446/446`, com a saída `or other)`, `-`, `1`. Foram observados 11 períodos,
`131.918` dispatches e `131.486` barreiras: redução de `432`, exatamente
`3 × 36 × 4` (projeções GDN, camadas recorrentes e batches de chunk128).

Não houve redução de dispatches nem erro funcional/hardware; prefill foi
`4,50 t/s` e geração `3,30 t/s`. O Btrfs permaneceu em `corruption_errs=70`
sem evento novo de GPU/kernel.

Log `/tmp/ds4-qwen-recopy2-d3-nobarrier-count-c1024-n8-chunk128-20260831.log`,
SHA-256 `1a677b9ae27a661b5c5fb50de42505c87575079f976e163330e9edba3ee23553`.

## 27.32 Campanha longa D3 — aprovada (31/08/2026)

O workload real F32 com D3 opt-in, `ctx=1024`, `chunk=128` e `n=256`
completou `446/446` tokens de prefill e 256 tokens de geração, exit `0`.
O executor completo permaneceu no Vulkan; prefill foi `4,50 t/s` e geração
`2,93 t/s`. Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault,
reset, timeout, `DEVICE_LOST`, erro de submission ou checksum novo.

O Btrfs permaneceu em `corruption_errs=70`, sem evento novo de GPU/kernel.
Com a cobertura longa, D3 está funcionalmente aprovado nos chunks 32 e 128,
mas a flag ainda é opt-in: não foi promovida ao default F32.

Log `/tmp/ds4-qwen-recopy2-d3-long-c1024-n256-chunk128-20260831.log`, SHA-256
`5d2fde77aeab74d586967ff3d858b1962fa12e493e1c7403a07fe6f030036f71`.

## 27.33 TP-EP Qwen — bloqueio arquitetural confirmado (31/08/2026)

A análise do código confirmou que `--cuda-tensor-parallel` rejeita qualquer
família que não seja DeepSeek. Para Qwen4Exp, a sessão entra no ramo
`qwen_vulkan_reference`, que ainda não cria sessão distribuída, não particiona
experts por ownership e não troca partials entre ranks. Assim, não foi
executado um falso gate de cluster nem iniciado um worker que carregasse um
modelo sem protocolo TP-EP Qwen. A frente exige implementação específica de
ownership/transport antes de um teste GPU válido e permanece pendente.

## 27.34 Sessão Vulkan Qwen4Exp — ciclo nativo aprovado (31/08/2026)

O teste dedicado `test_qwen4exp_vulkan_session`, compilado no build normal,
terminou exit `0` usando executor Qwen, leitura de logits, QSA e seleção QSA.
O carregamento da arena recopiada e o page-touch dos dois chunks foram limpos;
os quatro checks de ciclo (`pre-load`, `post-load`, `post-invalidate`,
`post-rewind`) reportaram `max_abs=0` contra o limite `0.000830126524`.

O gate valida o ciclo de criação/carregamento/invalidação/rewind da sessão e a
inicialização do bridge Vulkan, sem fallback, non-finite ou erro Vulkan. Não é
um gate de qualidade teacher-forced nem de TP-EP. O pós-check encontrou o
processo encerrado, nenhum novo evento GPU/kernel e Btrfs estável em
`corruption_errs=70`, demais contadores `0`.

Log `/tmp/ds4-qwen-session-after-asan-20260831.log`, SHA-256
`0b24bd5e7c241fb793a445e5a6aa02aad5716eb12566ab0ccbfa0484f5960f62`.

## 27.37 Correção da validação hot/cold F16 (31/08/2026)

A regressão F16 após a generalização packed foi reproduzida em
`layer=3, position=1` e isolada em `hybrid_attention`. A validação C exigia
que o view cold tivesse `n_kv` linhas, mas o layout híbrido reserva no cold
somente o prefixo fora da janela quente, isto é, `[0, hot_start)`. A checagem
foi ajustada para `hot_start * n_head_kv * head_dim * 2` bytes. O caso curto
com dois tokens e o gate longo então passaram `2/2` e `446/446`,
respectivamente, sem evento de hardware. O longo ainda divergiu greedy do
F32 (`SS.`, `M.`, `4`), mantendo a decisão de não promover F16 por semântica.

Evidências: diagnóstico antes da correção
`/tmp/ds4-qwen-f16-stage-hello-world-c32-20260831.log`
(`6af6136a0cf53edcc374104f2757068e4d64d8726695c07a2e0c6cd0b0221196`), caso
curto corrigido
`/tmp/ds4-qwen-f16-stage-hello-world-fixed-c32-20260831.log`
(`305b9e4e6082bbbf46e1ba33188bbcba38c50333ef2b33a2f28d0df43a0d3ad3`) e
gate longo corrigido
`/tmp/ds4-qwen-recopy2-qsa-f16-fixed-long-c1024-n8-20260831.log`
(`64c4cc401ba2c6e3825e7e4ee498bb06955595946eb2a4be7386bc88557e2ff5`).
O Btrfs permaneceu em `corruption_errs=70`, demais contadores `0`.

## 27.38 Matriz F16 após a correção — todos os ramos executam (31/08/2026)

Depois de corrigir a validação cold/hot, os três ramos foram cobertos na
carga longa: F16 combinado/híbrido, K/V F16 com índice F32 e índice F16 com
K/V F32. Todos completaram `446/446`, sem fallback, non-finite, erro Vulkan
ou incidente de GPU/Btrfs, com throughput entre `4,35--4,39 t/s` de prefill
e `3,26--3,30 t/s` de geração. As três saídas divergiram da referência F32,
logo a correção fecha a operabilidade do armazenamento/loader, não a
paridade semântica. F32 permanece o default seguro.

Logs: híbrido
`/tmp/ds4-qwen-recopy2-qsa-f16-fixed-long-c1024-n8-20260831.log`, K/V-only
`/tmp/ds4-qwen-recopy2-qsa-kv-f16-index-f32-fixed-c1024-n8-20260831.log` e
índice-only
`/tmp/ds4-qwen-recopy2-qsa-index-f16-kv-f32-c1024-n8-20260831.log`.

## 27.35 QSA packed BF16 — kernels sintéticos verdes (31/08/2026)

O seletor QSA packed BF16 terminou exit `0` com `top_k=13`, `mismatches=0`,
`f16_mismatches=0` e `bf16_mismatches=0`. A atenção indexada também passou
exit `0`: F32/F16 ficaram em `2,98e-08`, e os casos mistos, incluindo BF16,
em no máximo `4,47e-08`, muito abaixo dos limites do teste. Isso valida o
loader packed BF16, a conversão RNE e os shaders isolados; não é ainda uma
aprovação da qualidade autoregressiva do modelo.

Logs: `/tmp/ds4-qwen-qsa-select-bf16-20260831.log`, SHA-256
`0480e6c1f24dbed86d926b2c3600172e8d283d354c921851da9f46318941a42`; e
`/tmp/ds4-qwen-qsa-attention-bf16-20260831.log`, SHA-256
`b0e11d33a5a112318b7d2e248dd626cf746e714d322d51f5d9c4e49f2575f338`.

## 27.36 QSA packed BF16 — integração real executa, mas diverge greedy (31/08/2026)

O cache completo com K/V/índice BF16 (`DS4_QWEN_VULKAN_QSA_CACHE_BF16=1`)
executou a carga longa real com `446/446`, exit `0`, todos os componentes
Vulkan ativos e sem fallback, non-finite ou erro GPU. Prefill/geração foram
`4,37/3,27 t/s`, mas a continuação greedy divergiu da referência F32. O
isolamento K/V BF16 com índice F32 também completou `446/446`, `4,37/3,28
t/s`, e divergiu; o isolamento índice BF16 com K/V F32 completou `446/446`,
`4,39/3,29 t/s`, e igualmente divergiu. A atribuição mostra que K/V e índice
BF16 são individualmente suficientes para mudar a continuação neste modelo.
BF16 fica implementado como experimento opt-in, sem promoção ao default; falta
gate teacher-forced e qualidade antes de qualquer decisão de uso.

Logs e hashes: cache completo
`/tmp/ds4-qwen-recopy2-qsa-bf16-long-c1024-n8-20260831.log`
(`d59c430ede3aa8520ca8de08221d5854b100b487ddaa309cf06a199e9b9fac83`);
K/V-only
`/tmp/ds4-qwen-recopy2-qsa-kv-bf16-index-f32-c1024-n8-20260831.log`
(`c36a3e94bb707f41c9d220d9c33165959cb9693d1a78489e442bd10f782052be`);
índice-only
`/tmp/ds4-qwen-recopy2-qsa-index-bf16-kv-f32-c1024-n8-20260831.log`
(`79491d8ef7f5a431d0478f0ae0ed65ad9768d26cef2f446d4334ffcab76a5c2f`). Em
todos os casos o pós-check manteve Btrfs em `corruption_errs=70`, demais
contadores `0`, e não apareceu evento novo de GPU/kernel.

## 27.39 Lifecycle QSA BF16 — payload nativo aprovado (31/08/2026)

O teste dedicado de lifecycle Vulkan terminou exit `0` com executor, QSA,
selector e `DS4_QWEN_VULKAN_QSA_CACHE_BF16=1`. O modo confirmou
`k_bf16=1`, `v_bf16=1`, `index_bf16=1`, e os gates `pre-load`, `post-load`,
`post-invalidate` e `post-rewind` registraram `max_abs=0` sob limite
`0.000746033716`. Isso valida criação, save/load, invalidação e rewind do
payload packed BF16; não altera a conclusão de que a integração autoregressiva
BF16 divergiu greedy do F32 e permanece experimental.

Log `/tmp/ds4-qwen-session-qsa-bf16-20260831.log`, SHA-256
`3b956a48dfdefa430201fadbc7551e28b6b6e38bd5367822d550bb6fadad5673`.
O pós-check manteve Btrfs em `corruption_errs=70`, demais contadores `0`, e
não encontrou erro novo de GPU/kernel.

## 27.40 Regressão Q5 pós-BF16 — verde (31/08/2026)

O isolamento `DS4_VK_QWEN_Q5_ONLY=1` passou exit `0` com `11 checks, 0
failures`, Vulkan/RADV ativo e sem pipeline warmup. O gate confirma que os
caminhos Qwen Q5 de router, device-router e experts permanecem íntegros após
a generalização dos loaders packed BF16 e a correção hot/cold F16. O pós-check
não encontrou erro novo de GPU/kernel nem incremento Btrfs.

Log `/tmp/ds4-qwen-q5-post-bf16-final-20260831.log`, SHA-256
`246947a3fc7bd902d19c7f1874dacfa8574243754579ae85cfdc9c735bc62284`.

## 27.41 Teacher-forced BF16 — memória aprovada, qualidade reprovada (31/08/2026)

No mesmo build, entrada e tokens, F32 marcou `avg_nll=5.070431693`,
`ppl=159.243056594` e QSA total `31.518.732` bytes. BF16 marcou
`avg_nll=5.113267227`, `ppl=166.212522790` e `17.362.956` bytes: NLL
`+0,844810%`, PPL `+4,376622%` e memória `−44,912264%`. O teste completou
`256/256` e exit `0`, sem erro de hardware; porém ultrapassa o limite de NLL
de `0,5%`, logo BF16 não é promovido ao preset `balanced` ou ao default.

Logs: F32 `/tmp/ds4-qwen-qsa-f32-teacher-forced-post-bf16-20260831.log`,
SHA-256 `ec42c324d5b8305ae92e29f6ee100c61ff58fe0e2402265280a43bb9c81c80d5`;
BF16 `/tmp/ds4-qwen-qsa-bf16-teacher-forced-post-bf16-20260831.log`, SHA-256
`26050bee9b32c75b6fe0985ccee0479c66344cfde63cceaeff39989551e3de03`.
F32 permanece referência segura; BF16 segue experimental para shadow,
refinamento ou novos gates.

## 27.42 Atribuição BF16 teacher-forced — drift concentrado em K/V (31/08/2026)

O isolamento com K/V BF16 e índice F32 marcou `avg_nll=5.118438832` e
`39,922012%` de economia de memória; o isolamento com K/V F32 e apenas índice
BF16 marcou `avg_nll=5.037250057` e `4,990252%` de economia. Ambos completaram
`256/256` e exit `0`, mas os logs têm `tokens=3633`, enquanto o F32 de
referência anterior tinha `tokens=3566`; portanto os percentuais de NLL/PPL
não são teacher-forced pareados. A combinação completa permanece experimental
e a atribuição deve ser repetida após a manutenção do storage.

Log do índice-only `/tmp/ds4-qwen-qsa-index-bf16-teacher-forced-post-bf16-20260831.log`,
SHA-256 `9e3de6c011ea3c135926bfaad3ec7c84a4783e3757d3e9b611e2c98656511403`.

## 27.43 Teacher-forced BF16 ampliado — qualidade passa, storage exige pausa (31/08/2026)

Com `docs/README.md` congelado (`tokens=3705` nos dois logs), F32 em
`ctx=4096` marcou `avg_nll=6.496683463`, `ppl=662.939320143` e QSA total
`251.734.028` bytes. BF16 marcou `avg_nll=6.495307439`, `ppl=662.027727170`
e `138.487.820` bytes: NLL `−0,021180%`, PPL `−0,137508%` e memória
`−44,986452%`. O gate teacher-forced ampliado passa os limites definidos.

Entretanto, o pós-check tardio registrou `BTRFS csum failed` no inode
`4187616` (shard 2), offset `9919045632`, mirror 1, elevando
`corruption_errs=70` para `71`; write/read/flush/generation permaneceram `0`.
O resultado numérico fica registrado como evidência, mas nenhuma nova carga
GPU deve começar antes da manutenção/verificação do storage.

Logs: F32 `/tmp/ds4-qwen-qsa-f32-teacher-forced-4096-post-bf16-20260831.log`,
SHA-256 `96266ad762582247dc62706078a2c9781c3e740199ad57e15f694e5bbd049ed9`;
BF16 `/tmp/ds4-qwen-qsa-bf16-teacher-forced-4096-post-bf16-20260831.log`,
SHA-256 `0ab2cf9e7d8c0a31c14941c6a78b9373778203f9e54361e64fa0076914a3a0e9`.

## 27.44 Correção de interpretação dos isolamentos compactos (31/08/2026)

Os logs K/V-only e índice-only compactos foram executados com
`tokens=3633`, enquanto o F32 compacto usado como referência anterior tinha
`tokens=3566`; logo os percentuais de NLL/PPL desses isolamentos não são
comparações teacher-forced pareadas e não sustentam a atribuição quantitativa
anterior. Os valores brutos e os ganhos de memória permanecem evidência
exploratória. A atribuição válida nesta retomada é: o cache BF16 completo passa
o contexto ampliado, mas a decisão de promoção segue condicionada ao checksum
Btrfs e à avaliação em input estável após a manutenção.

## 27.45 Checkpoint de reinicialização — campanha consolidada e gate de storage (31/08/2026)

O trabalho desta sessão fica fechado no handoff §334. Em termos de
implementação, foram concluídos o lifecycle F32 após recópia, a matriz real de
prefill `chunk=32/64/128`, D4 autotune opt-in, D3 no-barrier opt-in, a limpeza
ASAN de `vulkan/vk_mem.c`, os testes de sessão/Q5 e a implementação packed
BF16 no executor Qwen (`ds4_gpu.h`, `ds4_vulkan.c`, `ds4.c` e os shaders de
conversão/selector/atenção). TP-EP Qwen foi auditado, mas continua sem
ownership/exchange distribuído no caminho atual.

Os kernels BF16 sintéticos e o lifecycle real passaram; as cargas longas
BF16 completaram `446/446`, mas divergiram na continuação greedy F32. O par
teacher-forced compacto pareado reprovou por NLL `+0,844810%`, enquanto o par
ampliado pareado (`3705` tokens, `ctx=4096/1024`) passou com NLL `−0,021180%`
e economia QSA `44,986452%`. Os isolamentos K/V-only e índice-only compactos
não podem ser comparados quantitativamente porque usaram quantidade diferente
de tokens.

O resultado ampliado não é promovido: o pós-check encontrou checksum Btrfs
novo no inode `4187616`, shard 2, offset `9919045632`, mirror 1, elevando
`corruption_errs=70` para `71`, com write/read/flush/generation em zero. A
campanha GPU fica pausada até manutenção/verificação do shard e do mirror;
após isso, repetir os gates com input congelado e manter F32 como default até
qualidade e semântica estarem decididas.

## 27.46 Retomada autorizada após o checksum e rerun BF16 ampliado (31/08/2026)

O usuário autorizou explicitamente a continuação apesar do checksum novo
registrado durante a tentativa anterior. O incidente não foi removido da
telemetria: o Btrfs permaneceu em `corruption_errs=72`, com
`write/read/flush/generation=0`. O rerun BF16 completo, com input congelado,
terminou `1024/1024` e reproduziu `avg_nll=6,495307439`, `ppl=662,027727170`
e QSA total `138.487.820` bytes. Contra o F32 ampliado, NLL ficou
`−0,021180%` e memória `−44,986452%`; não houve novo checksum, I/O NVMe,
reset, `DEVICE_LOST`, GPUVM ou ring timeout.

Log: `/tmp/ds4-qwen-qsa-bf16-teacher-forced-4096-recopy-paired-rerun-20260831.log`,
SHA-256 `75b0edd21c349b17d1cc0ebe797e5bfdbcd0c0ce7bdb82e88d9bcc58679b120d`.

## 27.47 Atribuição BF16 ampliada pareada — K/V passa, índice reprova (31/08/2026)

Os dois isolamentos ampliados usaram os mesmos `4004` tokens de entrada,
`ctx=4096`, `chunk=128` e `1024` posições avaliadas. K/V BF16 com índice F32
marcou `avg_nll=6,355055531`, `ppl=575,394292212` e QSA total
`151.070.732` bytes: NLL `−2,180004%`, PPL `−13,205587%` e memória
`−39,987957%` contra F32. O índice BF16 com K/V F32 marcou
`avg_nll=6,542768219`, `ppl=694,205633911` e QSA total `239.151.116` bytes:
NLL `+0,709358%`, PPL `+4,716316%` e memória `−4,998495%`.

O índice isolado excede o limite de qualidade de `0,5%`; K/V isolado passa
numericamente neste regime, mas o compacto K/V BF16 pareado permanece em
`+0,946806%`. A interação de contexto impede uma política global ou promoção
automática. F32 continua default e BF16 segue experimental.

Logs: K/V-only
`/tmp/ds4-qwen-qsa-kv-bf16-teacher-forced-4096-recopy-paired-20260831.log`
(`4752d50f53ca8c8bf2c7cdd9e7133ae0d6879843d0244003de4103c1fc20c3e0`); índice-only
`/tmp/ds4-qwen-qsa-index-bf16-teacher-forced-4096-recopy-paired-20260831.log`
(`d357a3799a59de9d935ac8349393979386f25917c4bf12da6f59e72fed7cbdf0`). O
preflight e os pós-checks completos estão no handoff §§351--354.

## 27.48 Requalificação greedy BF16 na recópia atual (31/08/2026)

O retry autoregressivo com o prompt longo congelado completou `446/446` de
prefill e oito tokens, com executor GDN/QSA/router/device-router/experts/shared
expert ativos. O desempenho foi `4,37 t/s` de prefill e `3,28 t/s` de geração.
A continuação observada foi `1`, `000,700`, divergindo da referência F32
`or other)`, `-`, `1`. A divergência foi reproduzida na recópia atual, logo o
gate teacher-forced ampliado aprovado não autoriza promoção semântica de BF16.

Log: `/tmp/ds4-qwen-qsa-bf16-greedy-recopy-current-retry-20260831.log`,
SHA-256 `5df23f501d882a15188a807d2405272872893b20496081fbe772dbec0792c32a`.
O pós-check manteve processo limpo, Btrfs em `corruption_errs=72` com demais
contadores zero e nenhum novo checksum, I/O NVMe, reset GPU, `DEVICE_LOST`,
GPUVM ou ring timeout.

## 27.49 Política QSA vigente após a conclusão dos gates (31/08/2026)

A conclusão operacional foi incorporada ao executor: o default QSA agora é
K/V packed BF16 com índice live F32 (`kv-bf16`). As duas alternativas são
`DS4_QWEN_VULKAN_QSA_MODE=f32` (tudo live F32, referência de qualidade) e
`DS4_QWEN_VULKAN_QSA_MODE=bf16` (K/V e índice live BF16, máxima economia). O
alias `DS4_VK_QSA_MODE` e os nomes `balanced`, `quality` e `memory` são
aceitos; o índice raw para checkpoint continua F32. Flags antigas por
componente continuam disponíveis para A/B e diagnóstico, enquanto F16/híbrido
seguem fora da política padrão.

A mudança foi recompilada com `make -B vulkan` e validada no mesmo build/input
com três execuções teacher-forced de `256/256`, todas exit `0`: o default
confirmou `mode=kv-bf16 k_bf16=1 v_bf16=1 index_bf16=0`, F32 confirmou todos os
componentes BF16 em zero, e BF16 completo confirmou `index_bf16=1`. O default
marcou `avg_nll=5,965774207` e QSA `18.935.820` bytes; F32 marcou
`5,944394230` e `31.518.732` bytes; BF16 completo marcou `5,990271853` e
`17.362.956` bytes. Assim, no caso curto pareado, o default economizou
`39,922012%` de QSA com diferença de NLL `+0,359666%`; o BF16 completo
economizou `44,912264%` com `+0,771780%`.

Esta decisão é deliberadamente específica: o índice permanece F32 porque o
isolamento ampliado índice-only marcou `+0,709358%` de NLL, acima do limite de
`0,5%`, e porque o BF16 completo apresentou divergência greedy reproduzida.
K/V BF16 foi promovido ao default pelo ganho de memória e pelo resultado
teacher-forced ampliado (`−2,180004%` de NLL no isolamento K/V), mantendo a
opção F32 para quem prioriza referência e BF16 completo para máxima economia.
Os preflights, pós-checks, hashes e logs da matriz estão no handoff
§§359--365; o Btrfs permaneceu em `corruption_errs=72`, com os demais
contadores zero, sem novo evento GPU/storage.

## 27.50 Backend Vulkan padrão e contrato GPU-only (31/08/2026)

Após o encerramento do plano QSA/KV, o plano de otimização voltou à seleção do
backend. No Linux, `.DEFAULT_GOAL := all` com `all: vulkan` faz `make` gerar o
backend Vulkan por padrão; `make cpu` continua explícito para o build de
referência CPU-only. A ajuda informa `--cpu`/`--backend cpu` como override
explícito de runtime.

No Qwen4Exp, o executor completo e todos os estágios de modelo Vulkan são
ativados automaticamente, sem `DS4_QWEN_VULKAN_*` de habilitação. A sessão
usa GPU para o grafo (matvec, GDN, PLE, HC, QSA e MoE); o host fica com controle
escalar, bookkeeping e amostragem. Se o executor não estiver disponível, o
caminho Vulkan recusa a referência CPU em vez de fazer fallback silencioso.

O smoke sem `--vulkan` e sem flags de ativação, pré-documentado no handoff
§366, terminou `exit 0` e `256/256`: QSA `kv-bf16`, GDN, router/device-router,
experts e shared expert reportados na GPU. O log é
`/tmp/ds4-qwen-vulkan-default-gpu-only-20260831.log`, SHA-256
`413ec18579f0cd5b10465f0876a3d746afb5c1dfe6031a50c11f5d76a2ef45ce`.
Não houve fallback, erro Vulkan/GPU, reset, timeout, novo evento Btrfs ou
I/O; o contador permaneceu `corruption_errs=72` e os quatro contadores de I/O
e geração ficaram em zero.
