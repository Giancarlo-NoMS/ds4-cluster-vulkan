# AUDIT-2026-08-25 — Recuperação funcional do dSpark após o fix de contexto longo

## Escopo e conclusão

Este documento consolida os audits e handoffs de 20–24/08, confronta-os com o
código no `HEAD c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b` e define o menor caminho para
entregar o dSpark funcional à próxima etapa do plano. A meta aqui não é obter
ganho de desempenho: é recuperar correção, reprodutibilidade e operação no par
de máquinas, aceitando que a primeira versão continue deficitária.

Uma reauditoria do worktree em 25/08 encontrou implementação posterior ao texto
original deste documento. O estado atualizado é:

- o bug de contexto longo e o `use-after-free` criado por sua correção continuam
  tratados;
- no modo padrão, o batch agora é apenas diagnóstico: o frontier é restaurado e
  cada draft é confirmado pelo `argmax` sequencial corrente antes de ser
  comprometido;
- o TP ganhou decisão por token (`VERIFY_STEP` continuar/parar), de modo que o
  worker espelha somente o prefixo confirmado pelo leader;
- há preflight de memória antes do mapeamento pesado e política _best effort_ de
  baixa prioridade de CPU, I/O e fila Vulkan;
- o build Vulkan agora usa um namespace privado de objetos, assinatura de flags,
  dependências de headers e uma receita agrupada para gerar SPIR-V;
- existe um teste CPU-only do frame `VERIFY_STEP`, e o gate Vulkan passou a ser
  fail-closed: compilação é permitida, mas qualquer dispatch exige
  `VULKAN_ALLOW_GPU=1` explícito;
- essas mudanças são coerentes por inspeção e compilam quando todos os arquivos
  pretendidos são injetados num checkout limpo, mas ainda não foram certificadas
  com o modelo real nem em uma campanha leader/worker da versão atual;
- o checkout composto apenas pelo Git continua sem compilar: além das três
  famílias de shader, `ds4_workload.h` também é obrigatório e não rastreado;
- a contabilidade de memória melhorou, mas ainda usa estimativas para contexto e
  não mede separadamente todos os buffers dSpark/frontier/captura.

Portanto, o algoritmo de aceitação P0-B e a contenção de build P0-A estão
implementados no worktree. O repositório ainda não está pronto para handoff
funcional: os arquivos gerados continuam não rastreados no `HEAD`, a validação
real no par não ocorreu e o gate de memória segue estimativo.

Nenhum teste desta reauditoria carregou o modelo real ou realizou dispatch
Vulkan. O ambiente atual não expõe `/dev/dri`, e há relato de perda da sessão
gráfica após um teste anterior. A máquina leader tampouco comporta o modelo
completo mais o modelo de suporte do dSpark; esse modo deve ser recusado pelo
preflight, não tratado como teste pendente.

## Topologia válida a partir de agora

| Nó | CPU/GPU | Memória | Papel inicial recomendado |
|---|---|---:|---|
| leader | Ryzen 7 8700G / Radeon 780M | 96 GB nominais (~91 GiB) | coordenador, shard maior e modelo de suporte |
| worker | Ryzen 7 8700G / Radeon 780M | 48 GB nominais | shard menor do modelo alvo |

As GPUs agora são equivalentes. A única assimetria material é a memória
compartilhada pela APU, pelo sistema e pelos modelos. Isso muda a leitura dos
benchmarks antigos — eles não servem mais para comparar 760M contra 780M — mas
não elimina a restrição que determinou o particionamento.

Os arquivos usados nos testes anteriores têm aproximadamente:

- modelo alvo completo: 86.720.111.488 bytes, ou 80,76 GiB;
- modelo de suporte: 5.989.114.272 bytes, ou 5,58 GiB;
- somente alvo + suporte: 86,34 GiB, antes de KV, scratch, buffers Vulkan,
  memória do processo, kernel e demais serviços.

Assim, `single + --dspark` no leader é proibido. A configuração mínima válida é
TP, com o alvo dividido e o suporte residente somente no coordenador. O baseline
de recuperação deve continuar em 65/35: a evidência anterior mede cerca de
55,25 GiB do alvo no leader e 33,71 GiB no worker; neste último, `ctx=32768`
deixou aproximadamente 10,3 GiB disponíveis após o bind. Uma divisão 55/45 já
foi estimada em ~42,1 GiB planejados no worker e não oferece margem adequada em
48 GB. 50/50 também não é uma opção.

Uma futura tentativa em 60/40 pode explorar melhor as GPUs iguais, mas somente
depois de corrigido o contador de memória e criado um gate pré-alocação por nó.
Extrapolando sobre E5 o aumento do shard do worker de 35% para 40%, restariam
apenas ~6,7 GiB livres, abaixo até do aviso atual de 8 GiB; por isso 60/40 não é
baseline de recuperação.

## O que foi feito

### 1. Correção da degeneração em contexto longo

O problema que originou esta sequência estava em
`ds4_gpu_embed_tokens_hc_tensor()`. O tensor temporário `rows` era uma view que
reutilizava a saída da operação. Acima de aproximadamente 440 tokens, a
combinação de alias e visibilidade no RADV podia corromper a ativação, levando a
repetição (`YouYou...`) ou saída vazia. A view foi substituída por scratch
separado no backend Vulkan.

Essa correção revelou um segundo defeito: o scratch podia ser liberado enquanto
o command buffer assíncrono ainda o referenciava. O backend passou a colocar
essas alocações em uma fila de _retire_ e só drená-las após o avanço da timeline
Vulkan. Isso resolveu o `use-after-free` específico do dSpark.

Também foram refeitas as correções de suporte que haviam regredido durante as
tentativas:

- abrir o descritor do modelo de suporte antes da cópia para a arena;
- respeitar fronteiras de tensor para que o corte de 4 GiB não atravesse um
  tensor de 704 MiB;
- ordenar corretamente leitura, escrita e cópia de tensores;
- manter vivo até o retire o buffer empacotado do stage 0;
- desviar o MoE do suporte do shard TP do alvo e suspender temporariamente a
  cadeia TP enquanto o suporte é executado.

### 2. Contenção dos artefatos do verificador

O commit direto do estado do verificador em batch produziu artefatos
multilíngues esparsos. O padrão foi alterado para rollback do frontier e replay
dos tokens aceitos pelas rotinas de decode de um token. O comportamento antigo
ficou somente sob `DS4_DSPARK_DIRECT_COMMIT=1`.

As propostas de tamanho 1 também foram suprimidas. Em E6, o batch `n=1` e o
caminho sequencial discordaram em 14 de 14 ciclos de produção, com diferenças
de logits grandes. O guard foi movido para antes do probe de confiança, e o
`argmax` artificial deixou de contaminar a estatística.

Essa contenção foi importante e continua válida, mas não encerra o problema. O
teste E9, já sem propostas `n=1`, registrou divergências A/B no meio de blocos,
por exemplo:

- posição 48, índice 4: batch 3688, sequencial 74718;
- posição 67, índice 1: batch 76175, sequencial 28788;
- posição 98, índice 1: batch 98470, sequencial 17036.

Esse diagnóstico descreve E9/E11 e o código anterior à alteração atual. No
worktree re-auditado, `commit_drafts` continua sendo calculado para telemetria,
mas não autoriza o commit no modo padrão. O fluxo agora é:

1. medir a concordância do batch;
2. restaurar o frontier do verificador;
3. comparar cada draft, em ordem, com o `argmax` sequencial corrente;
4. executar o token confirmado pelo decode ordinário e atualizar os logits;
5. parar na primeira discordância, EOS ou limite de `accepted_cap`;
6. no TP, anunciar cada passo ao worker antes do decode correspondente.

As estatísticas distinguem `proposed`, `batch_agreed`,
`sequentially_confirmed` e `rejected_mid`; o replay conservador mantém
`saved=0`. Há uma ressalva de nomenclatura: `batch_agreed` inclui o primeiro
draft, que já foi confirmado pelos logits correntes antes do batch.

Por inspeção, `row_tops` deixou de ter autoridade no modo conservador. O teste
`tests/test_tp_verify_protocol` agora cobre, sem GPU, os frames de continuar,
parar, índices sequenciais e rejeição local de ação inválida; foi executado em
TCP loopback e passou. Ainda faltam os casos de EOS/cap na máquina de decisão e
uma execução real do par com a versão atual. `DS4_DSPARK_DIRECT_COMMIT=1` deve
continuar desligado.

### 3. Correções de transporte e estatística

A corrida do gate RDMA de batch/big foi corrigida capturando a âncora
`bulk_recv_done` antes do pre-post/drain. E5 completou 209 ciclos sem falha de
transporte. O caminho TCP permanece o primeiro gate por ser mais simples de
diagnosticar; RDMA deve ser validado somente depois dele com a mesma carga.

As estatísticas também passaram a distinguir o modo conservador: replay não
contabiliza economia de decode e, portanto, `saved=0`. Foram tratados ainda
guards, leaks, fallbacks e identidades do KV usadas pelos testes.

### 4. Contenções que devem continuar desligadas

- cache de atenção comprimido em F16 no Linux/Vulkan: corrompe contexto longo;
- commit direto do estado do batch: produz divergência greedy/artefatos;
- propostas `n=1`: continuam suprimidas até existir paridade real;
- variáveis de profiling: não devem ser exportadas nem com valor `0`, pois
  alguns caminhos testam apenas a presença da variável.

## Auditoria do código atual

### P0-A — build reproduzível corrigido no worktree; empacotamento ainda pendente

`ds4_vulkan.c` inclui e usa os seguintes headers:

- `vulkan/shaders/spv/vk_matvec_q8_0_dual.spv.h`;
- `vulkan/shaders/spv/vk_matvec_q8_0_dual_tiled.spv.h`;
- `vulkan/shaders/spv/vk_pack_slot_rows.spv.h`.

Os três `.comp`, seus três `.spv` e seus três `.spv.h` existem no diretório de
trabalho, mas estão fora do Git. A implementação atual também inclui o novo
`ds4_workload.h`, igualmente não rastreado. Logo há dez arquivos obrigatórios
para o build atual fora do repositório; `vulkan/shaders/README.md`, que documenta
a geração, é o décimo primeiro arquivo relevante não rastreado.

Uma simulação feita a partir de `git archive HEAD` mais apenas o diff dos
arquivos rastreados falha primeiro com:

```text
No rule to make target 'ds4_workload.h', needed by 'ds4.o'.
```

Depois de injetar somente esse header, a geração falha por ausência de
`vulkan/shaders/vk_matvec_q8_0_dual.comp`. Isso impede reproduzir o binário e
assegurar que leader e worker executam exatamente a mesma versão.

O `ds4` local usado como referência pelo audit original tinha SHA-256
`a79c5796862e57b387366f686aaf3e4ab4e3301b5a505fe9ffc741a88d50726b`, mas esse
hash identifica apenas o artefato do diretório de trabalho; ele não pode ser
reconstruído a partir do `HEAD` enquanto os shaders obrigatórios não forem
resolvidos.

Há outras sete famílias de shaders não rastreadas (21 arquivos entre fonte,
SPIR-V e header) originadas nas tentativas de otimização. Elas não devem ser
incluídas em massa. Primeiro devem entrar os dez arquivos obrigatórios, junto da
regra de geração usada. As famílias não conectadas devem ser revisadas e
descartadas ou documentadas separadamente.

A geração dos três shaders obrigatórios foi reproduzida com
`glslangValidator 16.3.0`; os hashes dos seis `.spv/.spv.h` regenerados
coincidiram com o worktree. O `Makefile` foi corrigido nesta rodada:

- um alvo agrupado possui os seis artefatos e chama `gen_spv.sh` uma única vez,
  inclusive com `make -j`;
- os objetos do gate vivem em `build/vulkan/obj/`, separados dos objetos
  CPU/CUDA;
- um stamp registra `CC` e `VULKAN_CFLAGS`, forçando recompilação quando o
  backend muda;
- os testes do gate linkam explicitamente esses objetos privados;
- o golden longo é obrigatório por padrão e a execução de GPU exige
  `VULKAN_ALLOW_GPU=1`.

`make -B -j4 vulkan-shaders` executou com sucesso e emitiu uma única chamada
ao gerador. Um checkout prospectivo com `git archive HEAD` mais os arquivos
pretendidos compilou e linkou `tests/test_tp_verify_protocol` com `make -B
-j1`, sem depender de objetos anteriores. O checkout composto apenas pelo Git
continua falhando enquanto os dez arquivos obrigatórios e a documentação não
forem adicionados ao controle de versão; isso é a pendência de empacotamento,
não mais uma falha da regra de build no worktree.

### P0-B — replay seguro implementado, validação funcional do par pendente

O modo padrão agora implementa a alternativa de menor risco proposta pelo
audit: dSpark é proponente, o decode sequencial do alvo é o oráculo e a
revalidação para na primeira divergência. O modo de commit direto continua
isolado por `DS4_DSPARK_DIRECT_COMMIT=1`.

No TP, `DS4_TP_FRAME_VERIFY_STEP` (`type=18`) carrega a decisão por token. O
leader restaura o frontier, envia continuar com o índice esperado, executa o
token, recebe a metade do vocabulário quando aplicável e repete; ao rejeitar,
envia parar. O worker restaura o mesmo frontier e executa somente os índices
anunciados. Os caminhos de erro ainda enviam o controle antigo de commit zero
para liberar um worker que esteja aguardando.

O estado é coerente por inspeção, inclusive nos limites de EOS e
`accepted_cap`, mas não está certificado. O teste
`tests/test_tp_verify_protocol` cobre o framing de continuar/parar, índices
sequenciais e rejeição local de ação inválida sem GPU. Ainda faltam casos de
índice fora de ordem, EOS, cap, erro/desconexão e uma execução TCP seguida de
RDMA no par real. E11 antecede essa implementação.

### P0-C — gate de memória implementado parcialmente

O worktree agora mantém `startup_model_span_bytes`,
`startup_support_span_bytes`, `startup_tp_bytes`, `startup_graph_bytes` e
`startup_spec_bytes`, além do papel TP. O total de startup soma shard alvo,
suporte, estimativa de contexto bruto/comprimido e scratch, graph scratch por
tier, snapshots/frontiers e buffers de verificação dSpark, slab TP, caches de
streaming e reservas. O worker não carrega suporte.
`MemAvailable` vem de `/proc/meminfo`, a margem padrão tem mínimo de 8 GiB e o
preflight roda antes do mapeamento/bind pesado do modelo. Em insuficiência, o
modo `single + --dspark` recebe diagnóstico explícito.

Isso corrige a omissão grosseira observada em E11, mas ainda não fecha o
requisito de contabilidade:

- contexto e scratch são estimativas, não bytes observados dos alocadores;
- a conta dos buffers dSpark, capturas/frontiers e estruturas de sessão ainda é
  conservadora e não está reconciliada com cada alocador real;
- pequenos buffers TP auxiliares não entram no total;
- a margem de 8 GiB absorve parte dessas omissões, mas não prova exatidão;
- o teste CPU-only agora cobre limiar exato, um byte acima, `MemAvailable`
  desconhecido e overflow; ainda faltam testes do preflight por rank, parsing
  da margem, override e recusa de `single + --dspark`;
- `DS4_VK_SKIP_MEM_GATE=1` desativa a proteção e deve permanecer proibido na
  campanha funcional.

É necessário instrumentar ou reconciliar a estimativa com os bytes realmente
alocados por rank e adicionar testes determinísticos do preflight completo antes
de considerar P0-C concluído.

### P1 — mensagens melhoraram; execução do gate ainda pendente

`tests/test_vulkan_parity` agora imprime separadamente `d_sb`, `d_s2`, `d_si`,
`d_bi` e `d_12`, corrigindo a mensagem ambígua do audit original. A fonte
compila e linka com o namespace Vulkan privado, mas não foi executada nesta
reauditoria porque faz dispatch Vulkan real.

O novo alvo `vulkan-functional-gate` agrega os testes desejados e agora é
fail-closed para evitar execução acidental:

- a compilação usa os shaders agrupados e objetos privados descritos em P0-A;
- `VULKAN_ALLOW_GPU` precisa ser explicitamente `1` antes de qualquer teste que
  faça dispatch;
- o golden longo é obrigatório, salvo `VULKAN_REQUIRE_GOLDEN=0` explícito;
- a compilação ainda emite warnings, incluindo `memcpy` com
  `sizeof` de ponteiro e avisos de possível ponteiro pendente.

Mesmo assim, os testes de GPU só devem ser executados depois de confirmar
device, driver e sessão gráfica saudáveis, fora da sessão desktop quando
possível.

### P1 — política desktop reduz contenção, não contém falhas de GPU

`ds4_workload.h` aplica `nice=10` e classe I/O idle antes da criação das threads.
Na criação do device, o backend tenta prioridade global Vulkan baixa via
`VK_KHR_global_priority`/`VK_EXT_global_priority` e refaz a criação sem a
extensão quando o driver rejeita o pedido. A implementação é razoável por
inspeção, mas não foi exercitada nesta reauditoria.

Essas medidas preservam responsividade sob carga; elas não impedem shader
inválido, endereço de device incorreto, `GPUVM fault` ou `VK_ERROR_DEVICE_LOST`.
O comentário do teste TP foi corrigido: ele faz dispatch real e pode afetar a
GPU usada pelo desktop.

### P1 — otimizações documentadas não estão todas conectadas

O log atual ainda informa fallbacks/stubs em operações como Markov argmax do
dSpark, head RMS/rope, algumas saídas F16 e compressores. Há shaders não
rastreados correspondentes a parte dessas tentativas, mas o código rastreado
não os conecta todos.

Isso explica parte do déficit, porém não é bloqueador da recuperação. Ligar
essas otimizações agora misturaria correção e desempenho novamente. Cada uma
deve voltar somente depois do baseline exato, isolada por perfil e com teste de
paridade próprio.

## Evidência preservada

### Execução distribuída mais recente

`leader-e11.log` já identifica a Radeon 780M no leader e registra o caminho
conservador, TP 65/35, RDMA e `ctx=32768`:

- prefill: 11,81 tok/s;
- geração: 7,75 tok/s;
- 222 ciclos, 30 tokens propostos e 25 aceitos;
- aceitação de 83,33%, 7 blocos completos e 1 parcial;
- `direct=0`, `replay=8`, `errors=0`, `verifier_unavailable=0`;
- 212 ciclos sem draft e 163 skips do scheduler;
- `saved=0` e `net_saved=-9201,890 ms`.

Isso demonstra que o caminho conservador anterior terminava, usava propostas
de 2–5 tokens e era deficitário, como esperado. E11 antecede o replay por token
e o frame `VERIFY_STEP`; portanto não valida a implementação atual. O stdout
correspondente não foi preservado, de modo que também não certifica qualidade
textual na topologia nova. E5 havia preservado saída limpa e zero falhas de
transporte, mas ainda pertencia à comparação entre GPUs diferentes. A taxa
anterior de TP sem dSpark (~10,06 tok/s) e a de dSpark E5 (~6,84 tok/s) são
referências históricas, não um novo baseline de desempenho.

### Verificações registradas pelo audit original, sem modelo real

Na Radeon 780M local:

| Gate | Resultado | Observação |
|---|---|---|
| `tests/test_vulkan_parity` | PASS, 1876 checks, 0 falhas | `n=1/decode=7,45e-08`; batch `n=2` linha 0/decode=`0,00784633` |
| `tests/test_tp_rdma_bulk` | PASS | 3 rodadas de 2 MiB via RDMA |
| `tests/test_vk_tp` | PASS parcial esperado | gate de rows em TCP loopback; batch/big omitidos por artefato de GPU compartilhada |
| build de `git archive HEAD` | FAIL esperado | header `vk_matvec_q8_0_dual.spv.h` ausente |

Esses testes verificam backend e transporte sintéticos. Eles não substituem o
gate com o modelo shardado no par e não autorizam carregar alvo completo mais
suporte no leader.

### Reauditoria do worktree atual em 25/08

| Verificação | Resultado | Observação |
|---|---|---|
| checkout limpo com apenas o diff rastreado | **FAIL** | falta `ds4_workload.h`; depois dele, falta a fonte do primeiro shader obrigatório |
| checkout prospectivo com os 11 arquivos pretendidos | **PASS parcial** | `make -B -j1` compilou e linkou `tests/test_tp_verify_protocol`; há warnings e não houve dispatch Vulkan |
| regeneração dos três shaders obrigatórios | **PASS** | `glslangValidator 16.3.0`; hashes dos seis `.spv/.spv.h` coincidem |
| `make -B -j4 vulkan-shaders` | **PASS** | uma única chamada a `gen_spv.sh`; não inicializa GPU |
| compilação/link dos alvos Vulkan privados | **PASS** | `test_tp_verify_protocol`, `test_tp_rdma_bulk`, `test_vulkan_parity` e `test_vk_tp` usam `build/vulkan/obj`; sem execução de dispatch |
| `make VULKAN_ALLOW_GPU=0 vulkan-functional-gate` | **PASS (recusa esperada)** | compilou os alvos e recusou antes de qualquer teste/dispatch GPU |
| `tests/test_tp_verify_protocol` | **PASS** | TCP loopback, continue/parar/índices e ação inválida; `ALL OK (TCP, no GPU)` |
| `tests/test_tp_rdma_bulk 3` | **PASS** | três rodadas de 2 MiB por rank, RDMA multi-round, `ALL OK`; não inicializa GPU |
| `tests/test_engine_mgpu_placement` | **PASS** | 105/105 checks; planner e limiar de memória CPU-only, sem GPU |
| `git diff --check` | **PASS** | nenhuma quebra de whitespace no diff rastreado |
| `tests/test_vulkan_parity` atual | **NÃO EXECUTADO** | requer dispatch Vulkan; `/dev/dri` indisponível |
| `tests/test_vk_tp` atual | **NÃO EXECUTADO** | requer dispatch Vulkan e não é seguro tratar como teste puramente sintético |
| TP+dSpark real com `VERIFY_STEP` | **NÃO EXECUTADO** | exige o par, o mesmo binário e GPU recuperada |

O worker foi acessado como `root` após a credencial correta ser indicada. Foi
criado o checkout persistente e isolado `/root/ds4-cluster`, sem alteração de
checkout de produção. O host confirmou `AMD Radeon 780M Graphics (RADV
PHOENIX)`, `/dev/dri/card1`/`renderD128`, kernel `7.2.0-1-cachyos` e cerca de
44,2 GiB de `MemAvailable` antes dos testes.

Os testes do cluster foram:

| Teste | Resultado | Evidência persistente |
|---|---|---|
| `tests/test_tp_verify_protocol` | **PASS** | TCP loopback, `ALL OK (TCP, no GPU)` |
| `tests/test_vulkan_parity` | **PASS** | 1876 checks, 0 failures; `logs/20260825T165938Z-parity/` |
| `tests/test_vk_tp` | **PASS parcial seguro** | device 780M, row gates verdes, `ALL OK`; batch/big não forçados por stall de GPU compartilhada; `logs/20260825T170021Z-vk-tp/` |
| `tests/test_tp_rdma_bulk 3` | **PASS** | 3 rodadas RDMA de 2 MiB; `logs/20260825T170115Z-rdma/` |

O harness `scripts/cluster_gpu_logged_test.sh` salva contexto pré/pós, hash
dos executáveis, stdout/stderr, memória, DRM, processos e kernel, com timeout
e core dump habilitado. Ele foi instalado no checkout persistente do worker.

O teste com modelo foi deliberadamente **pausado**. Após o reboot do worker em
25/08 às 14:07, a verificação mostrou:

- `mem_info_gtt_total=24784580608` bytes = **23,082 GiB**;
- `ttm.pages_limit=6050923` páginas = **23,082 GiB**;
- `MemAvailable=46556324 kB` (~44,4 GiB), que não altera o teto GTT;
- `mem_info_gtt_used=60264448` bytes, sem carga relevante;
- o valor antigo esperado, `ttm.pages_limit=11010048`, corresponde a **42,000
  GiB**.

Na rechecagem após o ajuste, às 14:14, o worker confirmou:

- `mem_info_gtt_total=45097156608` bytes = **42,000 GiB**;
- `ttm.pages_limit=11010048` páginas = **42,000 GiB**;
- `mem_info_gtt_used=60264448` bytes (~57 MiB);
- `MemAvailable=46522900 kB` (~44,4 GiB).

Portanto, os 42 GiB agora estão disponíveis para a iGPU. O scan pós-reboot
mostra apenas o warning conhecido de `REG_WAIT` no HDMI, sem `GPUVM fault`,
reset ou `VK_ERROR_DEVICE_LOST`. Nenhum GGUF foi carregado; a execução do
modelo continua aguardando a próxima autorização explícita.

Na retomada posterior, o checkout persistente e os logs sobreviveram ao reboot,
o CLI Vulkan foi recompilado e não ficou nenhum processo dSpark/teste rodando.
Os hashes do worker são:

```text
ds4                         d14375734eb52a52e28f5e99dc9551c073259e4396066b7b5d878d250feea0b2
test_vulkan_parity          cb1d696bc2619e04eb2a1cb29682c798b9c4193cd2a3f4b4ba07d3126830c877
test_vk_tp                  c3743e589d04afb51e85ead842d2955c0f902283497844466a7d8fc808ef1dfd
test_tp_rdma_bulk           8f8b909b142d50259e0142331c2f8586edbc396681937b753b5f158b82e2adb1
test_tp_verify_protocol     e224cf7ea646fe16804085aaf33295d6a88699667f56a077ec77ed108d3b748a
```

O modelo real ainda não foi iniciado: o líder `10.10.10.1` recusou SSH como
`root` e `terminator`, enquanto o ambiente local não expõe `/dev/dri`. Não foi
deixado worker esperando conexão nem iniciado modelo single no nó de 48 GB.

A tentativa de dry-run do Make revelou que uma receita contendo `$(MAKE)` pode
ser executada pelo modo `-n`; o sub-make chegou a iniciar `ds4_test`, que
encerrou imediatamente com `no Vulkan physical devices found`. Não houve
dispatch, modelo carregado ou GPUVM fault. O gate foi deixado fail-closed para
que uma execução normal sem `VULKAN_ALLOW_GPU=1` também recuse qualquer teste de
GPU antes da primeira chamada.

A evidência local de falha disponível registra `GPUVM protection fault` no
endereço `0x80104b640000`, seguido de `VK_ERROR_DEVICE_LOST`. Ela não isola a
causa nem demonstra que a versão atual contém o defeito, mas basta para impedir
novos testes de GPU nesta sessão. A retomada deve começar por saúde do device e
um gate mínimo fora da sessão gráfica, nunca pelo modelo completo.

## Plano mínimo de recuperação

### Etapa 0 — congelar o baseline seguro

Até concluir as etapas seguintes:

- manter 65/35 e `ctx=32768`;
- manter cache comprimido F16 desligado;
- manter propostas `n=1` desligadas;
- não definir `DS4_DSPARK_DIRECT_COMMIT`;
- habilitar apenas `DS4_DSPARK_STATS=1` na primeira passagem;
- não promover nenhum shader/fast path novo.

### Etapa 1 — tornar o build reproduzível

**Status: regra corrigida no worktree; empacotamento pendente.** A regeneração é
determinística, os objetos do gate são isolados e a assinatura de flags é
registrada. Os arquivos obrigatórios continuam fora do Git.

1. Versionar `ds4_workload.h`, as três fontes `.comp`, seus seis artefatos
   gerados e a documentação de geração.
2. Substituir as múltiplas receitas do gerador por alvo agrupado ou _stamp_. **Feito**
   no `Makefile`; o gerador foi chamado uma vez no build paralelo.
3. Isolar objetos Vulkan por diretório/nome e assinatura de flags. **Feito** em
   `build/vulkan/obj/` com stamp de `CC`/`VULKAN_CFLAGS`.
4. Documentar e fixar versão e flags do compilador SPIR-V. **Documentado** em
   `vulkan/shaders/README.md` (`glslangValidator 16.3.0` e flags verificadas);
   mudança de versão ainda exige nova comparação de hashes.
5. Construir e linkar a partir de checkout limpo.
6. Registrar hash do binário e implantar exatamente esse arquivo nos dois nós.
7. Revisar separadamente as sete famílias de shader abandonadas; não incorporá-
   las por acidente.

### Etapa 2 — fazer o sequencial decidir a aceitação

**Status: implementação e framing básico validados; par/greedy pendentes.** Os
itens 1–7 existem no worktree, inclusive decisão TP por token. O framing
`VERIFY_STEP` passou no teste CPU-only TCP; falta provar a máquina de estados
completa e a equivalência greedy em execução.

1. Manter o batch apenas como probe.
2. Restaurar o frontier antes de qualquer commit.
3. Revalidar drafts sequencialmente, comparando o próximo draft com o `argmax`
   do alvo após cada token.
4. Parar na primeira divergência e emitir somente o prefixo confirmado.
5. Espelhar a decisão no worker com um protocolo TP por token, inicialmente.
6. Tratar EOS e limites de `accepted_cap` antes de anunciar cada continuação.
7. Medir `proposed`, `batch_agreed`, `sequentially_confirmed` e `rejected_mid` de
   forma separada; replay continua com `saved=0`.

O critério desta etapa não é velocidade: para uma semente e um prompt fixos, a
sequência comprometida pelo dSpark deve ser a mesma do alvo em decode ordinário.
Ampliar antes do gate real os testes sem GPU para índices fora de ordem, EOS,
`accepted_cap`, erro e desconexão.

### Etapa 3 — corrigir o gate de memória

**Status: parcial, com cobertura de buffers e limiar ampliada.** Suporte, shard, slab TP,
contexto estimado, graph scratch, buffers spec/dSpark e margem já participam do
preflight por rank antes das alocações de sessão. Ainda é necessário medir ou
reconciliar os bytes com os alocadores reais e testar o preflight completo por
rank. O modo single deve ser demonstravelmente recusado nesta máquina. Só
depois disso vale testar uma divisão diferente de 65/35.

### Etapa 4 — integrar os gates sintéticos

**Status: parcial e fail-closed.** `vulkan-functional-gate` foi corrigido para
usar o build privado, incluir o teste CPU-only, exigir o golden por padrão e
recusar dispatch sem `VULKAN_ALLOW_GPU=1`. A execução dos gates Vulkan ainda está
pendente por falta de `/dev/dri` e por segurança da sessão.

O alvo agora garante, a partir de checkout limpo com os arquivos empacotados:

1. compile backend, shaders e todos os testes usados;
2. rode o framing CPU-only e `test_vulkan_parity` com mensagens de divergência corrigidas;
3. rode `test_tp_rdma_bulk`;
4. rode `test_vk_tp` apenas em GPU dedicada/recuperada, nunca como teste seguro
   para a sessão gráfica ativa;
5. exija o golden de contexto longo de `ds4_test` por padrão, no modelo alvo
   sozinho e sem inicializar dSpark.

Antes do primeiro item que faz dispatch, o executor deve fornecer
`VULKAN_ALLOW_GPU=1` somente após a checagem de saúde do dispositivo.

### Etapa 5 — gate real somente no par shardado

**Status: não iniciada para o worktree atual.** E11 e os gates históricos não
exercitam `VERIFY_STEP` nem certificam o replay por token.

Executar primeiro em TCP e depois em RDMA, sempre com o mesmo binário:

1. TP alvo sem dSpark, para estabelecer a saída oracle e o baseline da nova
   dupla 780M/780M;
2. TP + dSpark estrito e conservador, em prompt curto;
3. repetir com prompts acima de 600 e de 1300 tokens, que cruzam a região do bug
   original;
4. usar temperatura zero, seed fixa e pelo menos 256 tokens de saída;
5. repetir cada caso ao menos três vezes;
6. preservar stdout e stderr dos dois nós, configuração, hashes e memória antes
   e depois do bind;
7. só então repetir a matriz em RDMA.

Abortar a campanha na primeira ocorrência de OOM/GPUVM, erro de timeline,
falha de gate TP, saída vazia, repetição degenerada, artefato multilíngue ou
diferença entre o prefixo confirmado e o oracle sequencial.

### Pendências priorizadas após a reauditoria

1. **P0 — empacotamento residual:** versionar os dez arquivos obrigatórios e a
   documentação; a geração concorrente e o reuso de objetos já foram corrigidos.
2. **P0 — protocolo:** o framing sem GPU passou; faltam EOS/cap, desconexão e a
   execução TCP/RDMA do par com o mesmo binário.
3. **P0 — memória:** completar/reconciliar a conta de buffers e testar o
   preflight por rank, inclusive a recusa de `single + --dspark`.
4. **P0 — operação:** obter credencial SSH autorizada e recuperar/validar a GPU
   fora da sessão gráfica; só então executar TCP e RDMA no par com o mesmo hash.
5. **P1 — gate:** executar a matriz em GPU dedicada e revisar warnings de
   compilação; golden e stale objects já têm proteção no Makefile.
6. **P1 — evidência:** preservar stdout, stderr, hashes, memória e sequência
   oracle de todas as rodadas atuais.

## Critérios de saída para a próxima parte do plano

O dSpark pode ser considerado “funcional, ainda que deficitário” quando todos
os itens abaixo forem verdadeiros:

- checkout limpo compila sem depender de arquivos locais não rastreados;
- leader e worker usam o mesmo hash de binário;
- gates Vulkan, TCP e RDMA passam;
- inicialização recusa configurações sem memória e nunca tenta modelo completo
  mais suporte no leader;
- TP 65/35 completa três rodadas TCP e três RDMA, curtas e longas, sem erros;
- todo token marcado como aceito foi confirmado pelo greedy sequencial;
- não há saída vazia, loop de repetição ou artefato multilíngue nos prompts
  longos;
- `direct=0`, não há propostas `n=1`, `saved=0` no modo conservador e o déficit
  de desempenho está explicitamente aceito;
- logs de ambos os nós e a saída textual ficam anexados ao audit.

Não é critério desta fase superar TP puro. É preferível um dSpark exato e lento
que sirva de baseline a um fast path rápido cuja sequência não pode ser
explicada.

## Depois da recuperação

Com o baseline funcional, a ordem recomendada é:

1. refazer os benchmarks de TP puro e dSpark na dupla homogênea 780M/780M;
2. testar partições guiadas pela nova contabilidade, começando por uma única
   alternativa conservadora a 65/35;
3. localizar a primeira divergência batch/decode por camada e por posição,
   começando nos caminhos HC/atenção usados somente pelo batch;
4. religar uma otimização por vez, com paridade e perfil antes/depois;
5. reavaliar commit direto somente após uma campanha sem divergência MID;
6. deixar PCTree/chaining para depois da correção do verificador linear e de um
   custo líquido próximo de zero.

A antiga ideia de deslocar o proponente para o worker por ele possuir a GPU mais
forte perdeu a justificativa: as GPUs agora são iguais e o worker é justamente o
nó com menor margem de memória. Qualquer redistribuição futura deve ser decidida
por memória medida e tempo por estágio, não pela topologia antiga.

## Atualização operacional — 2026-08-25, tentativa TCP após o reboot

A checagem pós-reboot confirmou no worker, antes da carga, GTT de
`45097156608` bytes (42 GiB), `ttm/pages_limit=11010048` e aproximadamente
44,4 GiB de `MemAvailable`. O líder local expõe 88 GiB de GTT. O preflight
recusou corretamente 65/35 no worker (`39.01 GiB + margem 8.00 GiB` acima de
44,39 GiB); para respeitar a margem sem desativar o gate, a tentativa prática
usou 70/30.

O controle TCP foi iniciado na porta 50052 com o mesmo binário nos dois nós,
contexto 32768, temperatura zero, seed 42 e dois tokens. O worker continuou
sem `--mtp`/`--dspark`; o suporte dSpark não foi enviado a ele. O líder
carregou o shard, conectou o worker e registrou `70/30 expert split, tcp
transport`. Antes de completar o prompt, o worker perdeu a rota/SSH e ficou
inacessível. O líder foi interrompido manualmente, com `exit_code=130`; não
houve execução dSpark nem resultado textual para certificar.

Bundle local persistido:
`logs/cluster/20260825T174226Z-tp-tcp-control-leader-70-p50052/`.
Bundle remoto persistido:
`/root/ds4-cluster/logs/cluster/*tp-tcp-control-worker-70-p50052/`.
O bundle remoto não tinha `context-post.txt`, sinal compatível com reboot
abrupto. No líder não apareceu, nessa janela, reset/fault/OOM/ring timeout de
amdgpu; o único evento novo foi o `VM memory stats ... ds4 ... when fini`
após a interrupção manual. A causa ainda está em aberto e deve ser auditada
no journal do boot anterior do worker antes de qualquer nova carga.

Handoff detalhado: `docs/handoffs/HANDOFF-2026-08-25-worker-reset.md`.

## Referência E12 — TP RDMA sem dSpark, 2026-08-25

Depois da recuperação do worker e da redução da memória DDR5 para
DDR5-7200, foi executado um controle com a mesma topologia TP 70/30 e RDMA,
mas sem `--dspark`. O modelo de suporte continuou indicado por `--mtp`, porém
não foi carregado como suporte residente porque o runtime dSpark estava
desativado. Os logs preservados são:

- stdout: `/tmp/e12.out`;
- stderr: `leader-e12.log`.

Comando E12:

```sh
DS4_TP_RDMA_RC=1 ./ds4 --cuda \
  --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 70 \
  -m ds4flash.gguf \
  --mtp /home/terminator/ds4/gguf/DeepSeek-V4-Flash-DSpark-support.gguf \
  -c 32768 -p "faca um jogo pong html js" -n 256 \
  > /tmp/e12.out 2> leader-e12.log
```

A E11 correspondente, com dSpark conservador habilitado, foi:

```sh
DS4_TP_RDMA_RC=1 DS4_DSPARK_STATS=1 ./ds4 --cuda \
  --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 70 \
  -m ds4flash.gguf \
  --mtp /home/terminator/ds4/gguf/DeepSeek-V4-Flash-DSpark-support.gguf \
  --dspark --temp 0 \
  -c 32768 -p "faca um jogo pong html js" -n 256 \
  > /tmp/e11.out 2> leader-e11.log
```

| rodada | runtime | memória planejada no leader | MemAvailable após bind | prefill | geração |
|---|---|---:|---:|---:|---:|
| E11 | dSpark conservador, replay seguro | 70,03 GiB | 25.107 MiB | 11,43 tok/s | 6,98 tok/s |
| E12 | TP sem dSpark | 64,24 GiB | 29.925 MiB | 11,60 tok/s | 10,72 tok/s |

As duas rodadas negociaram RDMA com sucesso, registraram `transport=rdma` e
`worker connected`, sem fallback ou mensagem de erro no log do leader. A E12
é aproximadamente **53,6% mais rápida na geração** que a E11, enquanto o
prefill varia somente 1,5%. A diferença é compatível com o custo do dSpark:
na E11, o log registra 72 propostas, 46 confirmações sequenciais, 17
replays, `saved=0` e `net_saved=-14925,844 ms`.

A E12 é referência de throughput, não um oracle textual determinístico: ela
não usou `--temp 0` nem `--seed`, enquanto a E11 usou `--temp 0`. As duas
saídas são coerentes e sem repetição degenerada, mas terminam no meio do HTML
por causa do limite de geração (`-n 256`); isso não indica falha do RDMA.

Esta referência não substitui uma comparação A/B com os mesmos parâmetros de
amostragem e binário bit a bit idêntico nos dois nós. Ela estabelece, porém,
que na configuração recuperada o TP RDMA sem dSpark alcança 10,72 tok/s,
contra 6,98 tok/s no modo dSpark conservador.

## Referência E13 — TP RDMA com `DS4_DSPARK_DIRECT_COMMIT=1`

Foi executada uma terceira rodada com o commit direto legado habilitado, para
medir o caminho não conservador. Os logs preservados são:

- stdout: `/tmp/e13.out`;
- stderr: `leader-e13.log`.

Comando E13:

```sh
DS4_TP_RDMA_RC=1 DS4_DSPARK_STATS=1 DS4_DSPARK_DIRECT_COMMIT=1 ./ds4 --cuda \
  --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 70 \
  -m ds4flash.gguf \
  --mtp /home/terminator/ds4/gguf/DeepSeek-V4-Flash-DSpark-support.gguf \
  --dspark --temp 0 \
  -c 32768 -p "faca um jogo pong html js" -n 256 \
  > /tmp/e13.out 2> leader-e13.log
```

O RDMA completou a rodada: `worker connected, transport=rdma`, sem fallback,
`errors=0` e `verifier_unavailable=0`. O direct commit registrou:

```text
cycles=162 first_tokens=162 proposed=108 batch_agreed=85
sequential_confirmed=12 rejected_mid=0 accepted_draft=85
accept_rate=78.70% full=19 partial=7 direct_full=19
direct_partial=0 replay_fallbacks=0 miss_first=3 errors=0
saved=8133.167 net_saved=-11111.211 commit=direct
```

O resultado de throughput foi inferior aos dois controles:

| rodada | modo | prefill | geração |
|---|---|---:|---:|
| E12 | TP sem dSpark | 11,60 tok/s | 10,72 tok/s |
| E11 | dSpark conservador | 11,43 tok/s | 6,98 tok/s |
| E13 | dSpark direct commit | 11,43 tok/s | 6,77 tok/s |

Apesar de contabilizar `saved=8133,167 ms`, a verificação batch consumiu
`verify_layer=14012,486 ms`, deixando `net_saved=-11111,211 ms`. Portanto, nesta
rodada o direct commit não foi mais rápido: ficou cerca de 3% abaixo do modo
conservador e 37% abaixo do TP sem dSpark.

`sequential_confirmed=12` não representa uma comparação completa dos 85 tokens
aceitos. No modo direto, a validação sequencial é desviada; esse contador mede
somente tokens que passaram pelo caminho de replay/fallback. Da mesma forma,
`rejected_mid=0` não certifica paridade greedy. A saída visível em
`/tmp/e13.out` não apresentou repetição degenerada ou mistura multilíngue, mas
continua sendo uma amostra curta e truncada pelo limite de geração. Como não
foi usado `--seed`, a diferença visível em relação à E11 não isola sozinha a
causa no direct commit.

E13 confirma que o caminho legado opera no par RDMA, mas não fornece evidência
de correção nem vantagem de desempenho nesta configuração. O modo conservador
continua sendo o baseline funcional; `DS4_DSPARK_DIRECT_COMMIT=1` deve ficar
restrito a diagnósticos e benchmarks experimentais.

## Documentos de origem

- `docs/audits/AUDIT-2026-08-23-vulkan-long-context-degeneration.md`;
- `docs/audits/AUDIT-2026-08-24-dspark-vulkan-retire-artifacts.md`;
- `docs/audits/AUDIT-2026-08-24-dspark-artefatos-causa-raiz.md`;
- `docs/audits/AUDIT-2026-08-24b-dspark-pos-fix-contexto.md`;
- `docs/handoffs/HANDOFF-2026-08-24-dspark-artifacts.md`;
- `docs/handoffs/HANDOFF-2026-08-24b-dspark-n1-paridade-local.md`;
- `docs/audits/AUDIT-2026-08-20-dspark-vulkan-implementacao.md`;
- `docs/handoffs/HANDOFF-2026-08-20-dspark-vulkan-smalln-otimizacoes.md`;
- `docs/studies/STUDY-2026-08-20-dspark-roadmap-break-even.md`.
